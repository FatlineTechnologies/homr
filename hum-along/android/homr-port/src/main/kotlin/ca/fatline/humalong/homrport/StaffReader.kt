// SPDX-License-Identifier: AGPL-3.0-only
// Decoding and part steps ported from homr 0.7.1 (https://github.com/liebharc/homr), changed and added to for hymns by Fatline, 2026.
// Under the AGPL-3.0 with homr's app permission, unlike the app's own code: see LICENSE beside this module's build file.
package ca.fatline.humalong.homrport

import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.floor
import kotlin.math.hypot

/** The five tokens fed back into the decoder each step (homr doesn't feed back the position). */
class DecoderTokens(val rhythm: Int, val pitch: Int, val lift: Int, val articulation: Int, val slur: Int) {
    constructor(rhythm: Int, nonote: Int) : this(rhythm, nonote, nonote, nonote, nonote)
}

/**
 * What one decoder step gives back: the logits of each output (index → score, as the vocabulary
 * orders them) and, when the model has them, the attention point (x, y) on the 1280 × 256 staff image.
 */
class DecoderOutput(
    val rhythms: FloatArray, val pitchs: FloatArray, val lifts: FloatArray,
    val positions: FloatArray, val articulations: FloatArray, val slurs: FloatArray,
    val attention: FloatArray? = null,
)

/**
 * homr's transformer, as the reader needs it (the Core ML models on the iPhone; ONNX or TFLite
 * on Android): the encoder reads a staff image once, then the decoder is stepped a symbol at a
 * time. Implementations are platform code (phase 2).
 */
interface StaffModel {
    /** `input`: 256 × 1280 floats, row-major, as `StaffReader.normalize` makes them. Starts a new staff. */
    fun encode(input: FloatArray)

    /** One decoder step at sequence position `pos` for the staff last passed to `encode`. */
    fun step(pos: Int, tokens: DecoderTokens): DecoderOutput
}

/** Index of the largest value (the first one wins a tie), as `argmaxLastAxis`. */
fun argmax(values: FloatArray): Int {
    var b = 0
    for (i in 1 until values.size) if (values[i] > values[b]) b = i
    return b
}

/** Softmax of the logits, as `softmaxLastAxis`. */
fun softmax(values: FloatArray): FloatArray {
    val m = values.maxOrNull() ?: 0f
    val e = FloatArray(values.size) { exp(values[it] - m) }
    var total = 0f
    for (v in e) total += v
    return FloatArray(e.size) { e[it] / total }
}

/**
 * Staff image → symbols: homr's transformer (encoder, then greedy decoding) behind `StaffModel`,
 * and then the hymn logic that turns each staff's symbols into the four parts.
 */
class StaffReader(val model: StaffModel, val vocab: Vocabulary) {
    /** `pixels`: 256 rows × 1280 grey, row-major, as homr's `prepare_staff_image` makes it. */
    fun read(pixels: ByteArray): List<StaffSymbol> {
        require(pixels.size == WIDTH * HEIGHT) { "staff image must be 1280 × 256" }
        model.encode(normalize(pixels))
        val symbols = mutableListOf<StaffSymbol>()
        var tokens = DecoderTokens(vocab.bos, vocab.nonote)
        for (pos in 0 until vocab.max_seq_len) {
            val out = model.step(pos, tokens)
            val (symbol, next) = decode(out)
            if (next.rhythm == vocab.eos) break
            symbols.add(symbol)
            tokens = next
        }
        return symbols
    }

    /** One staff from the page reader. */
    fun read(staff: StaffImage): List<StaffSymbol> = read(staff.pixels)

    /** Greedy: the highest logit of each output, as homr does. */
    private fun decode(out: DecoderOutput): Pair<StaffSymbol, DecoderTokens> {
        val r = argmax(out.rhythms)
        val p = argmax(out.pitchs)
        val l = argmax(out.lifts)
        val pos = argmax(out.positions)
        val a = argmax(out.articulations)
        val s = argmax(out.slurs)
        var x = Float.NaN
        var y = Float.NaN
        out.attention?.let { if (it.size >= 2) { x = it[0]; y = it[1] } }
        val probs = softmax(out.lifts)
        val symbol = StaffSymbol(
            rhythm = vocab.rhythm[r], pitch = vocab.pitch[p], lift = vocab.lift[l],
            articulation = vocab.articulation[a], slur = vocab.slur[s], position = vocab.position[pos], x = x, y = y,
            liftOdds = vocab.lift.zip(probs.toList()).toMap(),
        )
        return symbol to DecoderTokens(r, p, l, a, s)
    }

    /**
     * A whole hymn: its staves (from the page reader, any order) → soprano, alto, tenor and
     * bass, one line each, systems joined end to end in time. Hymn layouts:
     * a grand staff (both hands in one staff image); a treble and a bass staff (the bass
     * staff's voices become the lower ones); a lone treble staff (a duet: soprano and alto);
     * or a lone bass staff (tenor and bass only).
     *
     * Key: `keyName` from the hymn's pitch code ("E♭") if there is one; otherwise the key
     * signature homr read most often across the staves (it misreads one now and then).
     * `shapes`: the shape check, which moves notes the reader put a step or two off their
     * noteheads (needs the key, and the noteheads the page reader found).
     */
    fun readHymn(staves: List<StaffImage>, keyName: String? = null, shapes: ShapeCheck? = null): Melody.Parts {
        val symbols = mutableMapOf<Int, List<StaffSymbol>>()
        for (staff in staves) symbols[staff.index] = read(staff)
        return parts(staves, symbols, keyName, shapes = shapes)
    }

    /** One line of music: its notes and when its barlines come, timed from the line's start. */
    class Line(var notes: List<Melody.Note>, var bars: List<Rational>)

    /** One line's length in beats, part by part. */
    class LineBeats(val system: Int, val kinds: String, val beats: List<Double>)

    companion object {
        const val WIDTH = 1280
        const val HEIGHT = 256
        const val cacheCount = 32

        /** homr's ConvertToArray: x / 255, then (x − 0.7931) / 0.1738. */
        fun normalize(pixels: ByteArray): FloatArray =
            FloatArray(pixels.size) { (pixels[it].u().toFloat() / 255 - 0.7931f) / 0.1738f }

        private fun List<StaffSymbol>.dup(): MutableList<StaffSymbol> = mapTo(mutableListOf()) { it.copy() }

        private fun isCut(s: StaffSymbol) = s.rhythm.contains("barline") || s.rhythm.startsWith("repeat")

        /** Symbol indices grouped as `Melody.chords` does (a `chord` token joins the next symbol to the group before). */
        private fun chordIndices(symbols: List<StaffSymbol>, range: IntRange = symbols.indices): List<List<Int>> {
            val groups = mutableListOf<MutableList<Int>>()
            var joining = false
            for (i in range) {
                if (symbols[i].rhythm == "chord") { joining = true; continue }
                if (joining && groups.isNotEmpty()) groups.last().add(i) else groups.add(mutableListOf(i))
                joining = false
            }
            return groups
        }

        /**
         * Hymns for Worship has no C clefs: a C clef is a misread one, faint or cut at the photo's
         * edge. Where the staff is alone in its line right under a lone treble staff, it is that
         * line's bass staff (201's and 555's read as alto clefs); elsewhere it is left as read
         * (427's bottom treble staff, cut by the photo, read as a tenor clef). A grand staff is a
         * hymn's treble and bass, so a C clef on its upper staff is a treble clef and on its lower
         * a bass clef (the old book's 468, Dec 8 2026: the treble read as an alto clef, and the
         * melody came out a seventh low).
         */
        fun hymnClefs(staves: List<StaffImage>, symbols: Map<Int, List<StaffSymbol>>): Map<Int, List<StaffSymbol>> {
            val out = symbols.toMutableMap()
            for (s in staves) {
                if (!s.isGrandStaff) continue
                val read = symbols[s.index] ?: continue
                if (read.any { it.rhythm.startsWith("clef_C") }) out[s.index] = fromCClefs(read, upperIsTreble = true, staff = s)
            }
            val systems = staves.groupBy { it.system }.toSortedMap().values.toList()
            fun lone(s: List<StaffImage>) = s.size == 1 && !s[0].isGrandStaff
            fun clef(s: StaffImage): String? = symbols[s.index]?.firstOrNull { it.rhythm.startsWith("clef_") }?.rhythm
            for ((upper, lower) in systems.zip(systems.drop(1))) {
                if (!(lone(upper) && lone(lower))) continue
                val read = symbols[lower[0].index]
                if (clef(upper[0]) == "clef_G2" && clef(lower[0])?.startsWith("clef_C") == true && read != null) {
                    out[lower[0].index] = bassForCClefs(read)
                }
            }
            return out
        }

        /**
         * Whole notes read for hollow half notes: on 555 a line of 3/4 came out with bars of five
         * beats (whole note and quarter), the bass under it in step at three. In a bar longer than
         * the hymn's usual bar (`commonBar`, from every staff's barlines) the whole notes become
         * dotted halves or halves, whichever makes the bar exactly that long.
         *
         * `codeBeats`: the pitch code's beat count. Where the usual bar can't be one the code allows
         * (`codeBar`'s quarter, half, dotted quarter or dotted half beats), each of those is tried
         * and the one leaving the most bars whole is kept, if it leaves as many as the usual bar
         * does: on 102 (Dec 11 2026, "D♭-2c-DO", 6/4) homr read tied and hollow halves as
         * quarters, most bars came to five beats, and only a bar of six let the hollow ones grow.
         */
        fun fittedBars(staves: List<StaffImage>, symbols: Map<Int, List<StaffSymbol>>, codeBeats: Int? = null): Map<Int, List<StaffSymbol>> {
            val bars = staves.mapNotNull { s -> symbols[s.index]?.let { Melody.barlines(it, s.isGrandStaff) } }
            val common = commonBar(bars) ?: innerBar(bars, codeBeats) ?: return symbols
            fun fitted(bar: Rational): Map<Int, List<StaffSymbol>> {
                val out = symbols.toMutableMap()
                for (s in staves) {
                    val read = symbols[s.index] ?: continue
                    val inked = fitBarsByInk(fitWholeNotes(read, s.isGrandStaff, bar), s, bar)
                    val long = fitLongBars(inked, s, bar)
                    out[s.index] = fitLeftoverBars(fitShortBars(long, s, bar), s, bar)
                }
                return out
            }
            // How many barline-to-barline bars come out `bar` long.
            fun whole(out: Map<Int, List<StaffSymbol>>, bar: Rational): Int =
                staves.fold(0) { n, s ->
                    val read = out[s.index] ?: return@fold n
                    val ends = Melody.barlines(read, s.isGrandStaff)
                    n + ends.zip(ends.drop(1)).count { (a, b) -> b - a == bar }
                }
            val usual = fitted(common)
            val beats = codeBeats ?: return usual
            if (beats <= 0) return usual
            val allowed = listOf(Rational(beats, 4), Rational(beats, 2), Rational(3 * beats, 8), Rational(3 * beats, 4))
            if (allowed.contains(common)) return usual
            // A tie goes to the code: the usual bar is one it rules out.
            var best: Pair<Map<Int, List<StaffSymbol>>, Int>? = null
            for (bar in allowed) {
                val out = fitted(bar)
                val n = whole(out, bar)
                if (n > (best?.second ?: -1)) best = out to n
            }
            val b = best ?: return usual
            if (b.second < whole(usual, common) || b.second <= 0) return usual
            return b.first
        }

        /** Each bar's length from the line's start or the barline before it; null when the barlines don't pair with `cuts`. */
        private fun barLengths(symbols: List<StaffSymbol>, grandStaff: Boolean, cuts: List<Int>): List<Rational>? {
            val ends = Melody.barlines(symbols, grandStaff)
            if (ends.size != cuts.size) return null
            return ends.indices.map { ends[it] - (if (it == 0) Rational(0) else ends[it - 1]) }
        }

        /**
         * The rhythm check: a note's length from its ink (`StaffImage.Notehead.inkLength`: hollow or filled, stem, flags
         * or beams, dot), as the shapes check its pitch. In a bar between two barlines that isn't the hymn's bar, the
         * notes whose ink says another length than the reader read take the ink's: all of them, if that makes the bar
         * whole, else the one note (or one chord's notes) whose change alone does, if only one does. A chord changes only
         * as a whole. Bars that add up stay as read: the ink misses a thin flag or finds a stray dot now and then (on 30
         * of Trevor's photos it agreed with the reader on 80% of notes, most of the rest its misses), and only a bar that
         * doesn't add up says the reader went wrong. Near the Cross (484): dotted quarters read as quarters.
         */
        fun fitBarsByInk(symbols: List<StaffSymbol>, staff: StaffImage, bar: Rational): List<StaffSymbol> {
            val grandStaff = staff.isGrandStaff
            if (staff.noteheads.isEmpty()) return symbols
            var out: List<StaffSymbol> = symbols.dup()
            val cuts = out.indices.filter { isCut(out[it]) }
            var now = barLengths(out, grandStaff, cuts) ?: return symbols
            val bass = !grandStaff && symbols.firstOrNull { it.rhythm.startsWith("clef_") }?.rhythm?.startsWith("clef_F") == true
            // The ink's rhythm for a note, if its notehead (on its half, across from it, on its line or space) says
            // another length than the reader's.
            fun inked(p: StaffSymbol): String? {
                val read = (if (p.rhythm.startsWith("note")) Melody.duration(p.rhythm) else null) ?: return null
                val length = inkLength(p, staff, bass) ?: return null
                if (length == read) return null
                // Never take flags away: a flag the ink missed (thin, or on a stem two voices share) is its commonest
                // mistake; one the reader saw is almost always there (618's sixteenths).
                fun undotted(r: Rational, dotted: Boolean) = if (dotted) r * Rational(2, 3) else r
                val readBase = undotted(read, p.rhythm.contains("."))
                val inkBase = undotted(length, inkRhythms[length]?.contains(".") == true)
                if (readBase <= Rational(1, 8) && inkBase > readBase) return null
                return inkRhythms[length]
            }
            for (k in 1 until cuts.size) {
                if (now[k] == bar) continue
                // The bar's notes the ink would change, by chord. A chord changes only if the ink reads every one of its
                // notes, all the same length (in these hymns a chord's voices move together): one head misread (an
                // accidental beside it looks like a hollow head) would otherwise split the chord and cut the tune's note short.
                val groups = chordIndices(out, (cuts[k - 1] + 1) until cuts[k]).mapNotNull { c ->
                    val lengths = c.map { inkLength(out[it], staff, bass) }
                    if (lengths[0] == null || lengths.any { it != lengths[0] }) return@mapNotNull null
                    c.mapNotNull { i -> inked(out[i])?.let { i to it } }.ifEmpty { null }
                }
                if (groups.isEmpty()) continue
                fun applied(changes: List<Pair<Int, String>>) = out.dup().also { for ((i, r) in changes) it[i].rhythm = r }
                val all = applied(groups.flatten())
                val l = barLengths(all, grandStaff, cuts)
                if (l != null && l[k] == bar) { out = all; now = l; continue }
                val fits = groups.mapNotNull { g ->
                    val t = applied(g)
                    barLengths(t, grandStaff, cuts)?.takeIf { it[k] == bar }?.let { t to it }
                }
                if (fits.size == 1) { out = fits[0].first; now = fits[0].second }
            }
            return out
        }

        /**
         * The rhythm check's second pass (Dec 14 2026), for the bars nothing else made whole. A chord may take the ink's
         * length though some of its heads' ink couldn't be read (`fitBarsByInk` asks for every one), and an eighth may
         * lose a flag the ink doesn't see. First only chords where two heads or more could be read and all agree; if those
         * don't do it, also ones where one could, or three or more agree against another. The fewest such chords (up to
         * three) that make the bar whole change, if only one choice of that many does. Left alone: a line's last bar
         * (hymnals split a bar between lines) and two neighbours that make one bar together (a double barline or repeat
         * inside a bar).
         */
        fun fitLeftoverBars(symbols: List<StaffSymbol>, staff: StaffImage, bar: Rational): List<StaffSymbol> {
            val grandStaff = staff.isGrandStaff
            if (staff.noteheads.isEmpty()) return symbols
            var out: List<StaffSymbol> = symbols.dup()
            val cuts = out.indices.filter { isCut(out[it]) }
            if (cuts.size <= 2) return symbols
            var now = barLengths(out, grandStaff, cuts) ?: return symbols
            val bass = bassStaff(staff, out)
            class Change(val notes: List<Int>, val to: String, val unflags: Boolean)
            for (k in 1 until cuts.size - 1) {
                if (now[k] == bar || now[k] <= Rational(0)) continue
                if (now[k] + now[k - 1] == bar || now[k] + now[k + 1] == bar) continue
                val chords = chordIndices(out, (cuts[k - 1] + 1) until cuts[k])
                for (sure in listOf(true, false)) {
                    if (now[k] == bar) continue
                    // Per chord, the notes to change and the rhythm they take.
                    val changes = chords.mapNotNull { c ->
                        val notes = c.filter { out[it].rhythm.startsWith("note") }
                        val read = notes.mapNotNull { i -> inkLength(out[i], staff, bass)?.let { i to it } }
                        val votes = read.groupingBy { it.second }.eachCount()
                        val (ink, most) = votes.entries.maxByOrNull { it.value } ?: return@mapNotNull null
                        val to = inkRhythms[ink] ?: return@mapNotNull null
                        if (!(if (sure) most >= 2 && most == read.size else most == read.size || most >= 3)) return@mapNotNull null
                        // A note whose own ink isn't known is shortened only with a known one read the same: alone it may
                        // be a voice held over the others (dec8's 1944, a dotted half).
                        val known = read.filter { it.second == ink }.map { out[it.first].rhythm }.toSet()
                        fun length(i: Int) = Melody.duration(out[i].rhythm)
                        val change = notes.filter { i ->
                            val length = length(i)
                            out[i].rhythm != to && length != null && (length < ink || out[i].rhythm in known)
                        }
                        // One head alone can't say a half is filled in: the hollow test misses some.
                        if (most < 2 && change.any { length(it)!! >= Rational(1, 2) } && ink < Rational(1, 2)) return@mapNotNull null
                        // Nor take flags off in two chords at once (1944's beamed eighths, a beam missed).
                        val unflags = most < 2 && ink > Rational(1, 8) && change.any { length(it)!! <= Rational(1, 8) }
                        if (change.isEmpty()) null else Change(change, to, unflags)
                    }
                    for (size in 1..minOf(3, changes.size)) {
                        val fits = mutableListOf<Pair<List<StaffSymbol>, List<Rational>>>()
                        fun pick(from: Int, picks: List<Int>) {
                            if (picks.size == size) {
                                if (size > 1 && picks.any { changes[it].unflags }) return
                                val t = out.dup()
                                for (p in picks) for (i in changes[p].notes) t[i].rhythm = changes[p].to
                                barLengths(t, grandStaff, cuts)?.takeIf { it[k] == bar }?.let { fits.add(t to it) }
                                return
                            }
                            for (p in from..changes.size - (size - picks.size)) pick(p + 1, picks + p)
                        }
                        pick(0, emptyList())
                        if (fits.isEmpty()) continue
                        if (fits.size == 1) { out = fits[0].first; now = fits[0].second }
                        break
                    }
                }
            }
            return out
        }

        /** The reader's rhythm for each length the ink can give. */
        val inkRhythms: Map<Rational, String> = mapOf(
            Rational(1) to "note_1", Rational(3, 4) to "note_2.", Rational(1, 2) to "note_2", Rational(3, 8) to "note_4.",
            Rational(1, 4) to "note_4", Rational(3, 16) to "note_8.", Rational(1, 8) to "note_8", Rational(3, 32) to "note_16.",
            Rational(1, 16) to "note_16",
        )

        /**
         * The ink's length for a note: its notehead's, the one across from it on its half of the staff and on its line or
         * space (null if there isn't just one, or its ink doesn't tell).
         */
        fun inkLength(p: StaffSymbol, staff: StaffImage, bassStaff: Boolean): Rational? {
            if (!p.rhythm.startsWith("note")) return null
            val step = Melody.step(p.pitch) ?: return null
            val at = staff.pagePoint(p.x.toDouble(), p.y.toDouble()) ?: return null
            val lower = staff.isGrandStaff && p.position.startsWith("lower")
            return staff.noteheads.filter {
                it.lower == lower && abs(it.page.x - at.x) < it.unit && ShapeCheck.step(it, if (staff.isGrandStaff) lower else bassStaff) == step
            }.singleOrNull()?.inkLength
        }

        /**
         * Notes read too short: on a 172 phone scan a quarter-note chord read as sixteenths, and a
         * hollow half-note chord as quarters, so the bars came up short and the melody fell behind
         * the bass (Dec 7 2026). In a bar between two barlines shorter than the hymn's bar, one
         * chord's notes of one length take a longer one (sixteenths eighths or quarters, eighths
         * quarters; quarters halves and dotted quarters dotted halves only if their noteheads look
         * hollow), if exactly one such change makes the bar whole.
         */
        fun fitShortBars(symbols: List<StaffSymbol>, staff: StaffImage, bar: Rational): List<StaffSymbol> {
            val grandStaff = staff.isGrandStaff
            var out = symbols.dup()
            fun barCuts(s: List<StaffSymbol>) = s.indices.filter { isCut(s[it]) }
            var cuts = barCuts(out)
            fun lengths(s: List<StaffSymbol>): List<Rational>? {
                val ends = Melody.barlines(s, grandStaff)
                if (ends.size != cuts.size) return null
                return ends.indices.map { ends[it] - (if (it == 0) Rational(0) else ends[it - 1]) }
            }
            var now = lengths(out) ?: return symbols
            val units = staff.noteheads.map { it.unit }.sorted()
            val unit = if (units.isEmpty()) null else units[units.size / 2]
            val longer = mapOf(
                "note_16" to listOf("note_8", "note_4"), "note_16." to listOf("note_8", "note_4"), "note_8." to listOf("note_4."),
                "note_8" to listOf("note_4"), "note_4" to listOf("note_2"), "note_4." to listOf("note_2."),
            )
            val needsHollow = setOf("note_4", "note_4.")
            // The noteheads on the staff across from the notes (the reader's point for a note can sit
            // a space or more off its head), on their half of a grand staff: all of them hollow.
            fun hollow(notes: List<StaffSymbol>): Boolean {
                val heads = notes.flatMap { s ->
                    val at = staff.pagePoint(s.x.toDouble(), s.y.toDouble()) ?: return@flatMap emptyList()
                    staff.noteheads.filter {
                        it.lower == (grandStaff && s.position.startsWith("lower")) && abs(it.page.x - at.x) < it.unit && it.position in -2..12
                    }
                }
                return heads.isNotEmpty() && heads.all { it.looksHollow }
            }
            for (k in 1 until cuts.size) {
                if (!(now[k] < bar)) continue
                // The bar's chords, as `Melody.chords` groups them, by index.
                val groups = chordIndices(out, (cuts[k - 1] + 1) until cuts[k])
                val fits = mutableListOf<List<StaffSymbol>>()
                for ((g, group) in groups.withIndex()) {
                    for (from in LinkedHashSet(group.map { out[it].rhythm })) {
                        val targets = longer[from] ?: continue
                        // An eighth after a dotted quarter is the pair's own (on 172's line 2 bass the
                        // short bar's misread eighth was the FA-flag quarter after it).
                        if (from == "note_8" && g > 0 &&
                            groups[g - 1].all { !out[it].rhythm.startsWith("note") || out[it].rhythm == "note_4." } &&
                            groups[g - 1].any { out[it].rhythm == "note_4." }) continue
                        val these = group.filter { out[it].rhythm == from }
                        if (needsHollow.contains(from) && !hollow(these.map { out[it] })) continue
                        for (to in targets) {
                            val t = out.dup()
                            for (i in these) t[i].rhythm = to
                            val l = lengths(t)
                            if (l != null && l[k] == bar) fits.add(t)
                        }
                    }
                }
                // A chord that is two: on a 387 phone scan the melody's G, slurred from the note
                // before, was read in one chord with the next beat's alto and bass, and the melody's F
                // over them was lost, so the bar came up a beat short (Dec 7 2026). The voice whose
                // notes stand furthest left of the rest of the chord, more than 1.5 staff spaces,
                // becomes a chord of its own, and gets a rest in the chord after it, where
                // `ShapeCheck.notesForRests` then looks for its note.
                if (unit != null) {
                    for ((g, group) in groups.withIndex()) {
                        val t = splitChord(group, if (g > 0) groups[g - 1] else null, out, staff, unit) ?: continue
                        val l = lengths(t)
                        if (l != null && l[k] == bar) fits.add(t)
                    }
                }
                if (fits.size == 1) {
                    val l = lengths(fits[0])
                    if (l != null) { out = fits[0].dup(); now = l; cuts = barCuts(out) }
                }
            }
            return out
        }

        /**
         * `fitShortBars`' chord split: `group` (indices into `symbols`, as `Melody.chords` groups
         * them; `previous`, the chord before it in the bar) as two chords, or null if no one voice
         * stands apart. The voice that moves shares its half of the staff with another voice of the
         * chord (whose note `ShapeCheck.notesForRests` goes by), and its notehead stands clear of
         * both chords: on 1772, where the bar runs off the photo, a bass note read far left of its
         * chord had its head under the chord before.
         */
        fun splitChord(group: List<Int>, previous: List<Int>?, symbols: List<StaffSymbol>, staff: StaffImage, unit: Double): List<StaffSymbol>? {
            val members = group.filter { symbols[it].rhythm.startsWith("note") || symbols[it].rhythm.startsWith("rest") }
            if (members.map { symbols[it].position }.toSet().size < 2) return null
            val lo = group.minOrNull() ?: return null
            val hi = group.maxOrNull() ?: return null
            val join = (lo..hi).firstOrNull { symbols[it].rhythm == "chord" }?.let { symbols[it] } ?: return null
            fun pageX(i: Int): Double? = staff.pagePoint(symbols[i].x.toDouble(), symbols[i].y.toDouble())?.x
            fun median(v: List<Double>): Double? = if (v.isEmpty()) null else v.sorted()[v.size / 2]
            class Best(val mine: List<Int>, val others: List<Int>, val gap: Double)
            var best: Best? = null
            for (voice in LinkedHashSet(members.map { symbols[it].position })) {
                val mine = members.filter { symbols[it].position == voice }
                val others = members.filter { symbols[it].position != voice }
                fun half(i: Int) = !staff.isGrandStaff || symbols[i].position.startsWith("lower")
                if (!mine.all { symbols[it].rhythm.startsWith("note") } || mine.map { symbols[it].rhythm }.toSet().size != 1) continue
                if (!others.any { half(it) == half(mine[0]) && symbols[it].rhythm.startsWith("note") }) continue
                val right = mine.mapNotNull { pageX(it) }.maxOrNull() ?: continue
                val middle = median(others.mapNotNull { pageX(it) }) ?: continue
                if (best == null || middle - right > best.gap) best = Best(mine, others, middle - right)
            }
            // Its notehead too (the reader's x for a treble and a bass note of one chord can sit apart).
            val b = best ?: return null
            if (b.gap <= 1.5 * unit) return null
            val x = median(b.others.map { symbols[it].x.toDouble() }) ?: return null
            val right = b.mine.mapNotNull { pageX(it) }.maxOrNull() ?: return null
            val middle = median(b.others.mapNotNull { pageX(it) }) ?: return null
            val lower = staff.isGrandStaff && symbols[b.mine[0]].position.startsWith("lower")
            val head = staff.noteheads.filter { it.lower == lower && abs(it.page.x - right) < 1.5 * unit }
                .minByOrNull { abs(it.page.x - right) } ?: return null
            if (middle - head.page.x <= 1.5 * unit) return null
            if (previous != null) {
                val before = median(previous.filter { symbols[it].rhythm.startsWith("note") }.mapNotNull { pageX(it) })
                if (before != null && head.page.x - before < 1.5 * unit) return null
            }
            val rest = symbols[b.mine[0]].copy()
            rest.rhythm = "rest" + rest.rhythm.drop("note".length)
            rest.pitch = "_"; rest.lift = "_"; rest.liftOdds = null; rest.slur = "_"
            rest.x = x.toFloat()
            fun chord(items: List<StaffSymbol>): List<StaffSymbol> =
                items.withIndex().flatMap { (i, s) -> if (i == 0) listOf(s.copy()) else listOf(join.copy(), s.copy()) }
            return symbols.subList(0, lo).map { it.copy() } + chord(b.mine.map { symbols[it] }) +
                chord(b.others.map { symbols[it] } + rest) + symbols.subList(hi + 1, symbols.size).map { it.copy() }
        }

        /**
         * Rests the page doesn't have: on a 172 phone scan line 4's bass read a dotted-half and a
         * half rest inside chords of notes, and both bars came out long (Dec 8 2026). In a bar
         * between two barlines longer than the hymn's bar, a rest in a chord with a note goes if it is the one rest whose
         * going makes the bar whole, or short by what `fitShortBars` then makes up (on 172 a
         * notelength misread in the same bar: a dotted quarter as a dotted eighth, a quarter as an
         * eighth).
         */
        fun fitLongBars(symbols: List<StaffSymbol>, staff: StaffImage, bar: Rational): List<StaffSymbol> {
            val grandStaff = staff.isGrandStaff
            var out = symbols.dup()
            fun barCuts(s: List<StaffSymbol>) = s.indices.filter { isCut(s[it]) }
            var cuts = barCuts(out)
            fun lengths(s: List<StaffSymbol>): List<Rational>? {
                val ends = Melody.barlines(s, grandStaff)
                if (ends.size != cuts.size) return null
                return ends.indices.map { ends[it] - (if (it == 0) Rational(0) else ends[it - 1]) }
            }
            var now = lengths(out) ?: return symbols
            // All the noteheads across from the notes, on their half of a grand staff, filled in.
            fun filled(notes: List<StaffSymbol>): Boolean {
                val heads = notes.flatMap { s ->
                    val at = staff.pagePoint(s.x.toDouble(), s.y.toDouble()) ?: return@flatMap emptyList()
                    staff.noteheads.filter {
                        it.lower == (grandStaff && s.position.startsWith("lower")) && abs(it.page.x - at.x) < it.unit && it.position in -2..12
                    }
                }
                return heads.isNotEmpty() && heads.all { !it.looksHollow }
            }
            // Removes the rest at `i` with the chord token that joins it to its chord; false if it has none and `needsChord`.
            fun without(t: MutableList<StaffSymbol>, i: Int, needsChord: Boolean): Boolean {
                if (i > 0 && t[i - 1].rhythm == "chord") { t.removeAt(i); t.removeAt(i - 1) }
                else if (i + 1 < t.size && t[i + 1].rhythm == "chord") { t.removeAt(i + 1); t.removeAt(i) }
                else if (!needsChord) t.removeAt(i)
                else return false
                return true
            }
            for (k in 1 until cuts.size) {
                if (!(bar < now[k])) continue
                val fits = mutableListOf<List<StaffSymbol>>()
                // Only a rest in a chord with a note: on 1872 a lone eighth rest was the bass's pickup
                // note, its bar long because the barline after it was missed.
                val groups = chordIndices(out, (cuts[k - 1] + 1) until cuts[k])
                val inChords = groups.filter { g -> g.any { out[it].rhythm.startsWith("note") } }
                    .flatten().filter { out[it].rhythm.startsWith("rest") }
                for (i in inChords) {
                    val t = out.dup()
                    // With the chord token that joins it to its chord.
                    without(t, i, needsChord = false)
                    val l = lengths(t) ?: continue
                    if (l[k] == bar) { fits.add(t); continue }
                    if (l[k] < bar) {
                        val f = fitShortBars(t, staff, bar)
                        val m = lengths(f)
                        if (m != null && m[k] == bar) fits.add(f)
                    }
                }
                // Halves whose noteheads are filled in are quarters (244's chorus: a quarter chord
                // read as a half, with a half rest beside it): one chord's, if that alone makes the
                // bar whole, with or without a rest of its chord.
                if (fits.isEmpty()) {
                    val shorter = listOf("note_2" to "note_4", "note_2." to "note_4.")
                    for (group in groups) {
                        for ((from, to) in shorter) {
                            val these = group.filter { out[it].rhythm == from }
                            if (these.isEmpty() || !filled(these.map { out[it] })) continue
                            val t = out.dup()
                            for (i in these) t[i].rhythm = to
                            val l = lengths(t)
                            if (l != null && l[k] == bar) { fits.add(t); continue }
                            for (r in group) {
                                if (!t[r].rhythm.startsWith("rest")) continue
                                val u = t.dup()
                                // The chord token before the rest, or after it; a rest with neither stays.
                                val joined = if (r > 0 && u[r - 1].rhythm == "chord") { u.removeAt(r); u.removeAt(r - 1); true }
                                else if (r + 1 < u.size && u[r + 1].rhythm == "chord") { u.removeAt(r + 1); u.removeAt(r); true }
                                else false
                                if (!joined) continue
                                val m = lengths(u)
                                if (m != null && m[k] == bar) fits.add(u)
                            }
                        }
                    }
                }
                if (fits.size == 1) {
                    val l = lengths(fits[0])
                    if (l != null) { out = fits[0].dup(); now = l; cuts = barCuts(out) }
                }
            }
            return out
        }

        fun fitWholeNotes(symbols: List<StaffSymbol>, grandStaff: Boolean, bar: Rational): List<StaffSymbol> {
            var out = symbols.dup()
            val cuts = out.indices.filter { isCut(out[it]) }
            fun lengths(s: List<StaffSymbol>): List<Rational>? {
                val ends = Melody.barlines(s, grandStaff)
                if (ends.size != cuts.size) return null
                return ends.indices.map { ends[it] - (if (it == 0) Rational(0) else ends[it - 1]) }
            }
            var now = lengths(out) ?: return symbols
            for (k in cuts.indices) {
                if (!(bar < now[k])) continue
                val range = (if (k == 0) 0 else cuts[k - 1] + 1) until cuts[k]
                if (!range.any { out[it].rhythm.startsWith("note_1") }) continue
                for (shorter in listOf("note_2.", "note_2")) {
                    val t = out.dup()
                    for (i in range) if (t[i].rhythm == "note_1" || t[i].rhythm == "note_1.") t[i].rhythm = shorter
                    val l = lengths(t)
                    if (l != null && l[k] == bar) { out = t; now = l; break }
                }
            }
            return out
        }

        /**
         * A staff read with a C clef, as a bass staff: its notes were read against the C clef, so
         * they move down to where they sit in a bass clef (alto clef's bottom line is F3, tenor
         * clef's D3, bass clef's G2), spelled in the staff's key.
         */
        fun bassForCClefs(symbols: List<StaffSymbol>): List<StaffSymbol> = fromCClefs(symbols, upperIsTreble = false)

        /**
         * C clefs read as the clefs a hymn has. `upperIsTreble`: on a grand staff the upper staff's
         * C clef is a treble clef, its notes moving up (alto clef's bottom line is F3, tenor clef's
         * D3, treble clef's E4); otherwise every C clef is a bass clef.
         *
         * `staff`: where the page reader's noteheads say, note by note, whether a note was read
         * against the C clef (its head sits where the move puts it, not where it was read) or
         * against the clef that is there (506 in the dotted-header book, Dec 11 2026: a small
         * treble clef read as an alto clef, the first chord read against it and the rest against
         * the treble clef; the alto's low notes kept the median under the treble staff, so every
         * note moved up and the melody came out a seventh high).
         */
        fun fromCClefs(symbols: List<StaffSymbol>, upperIsTreble: Boolean, staff: StaffImage? = null): List<StaffSymbol> {
            // A grand staff's second clef (joined by "chord") is its lower staff's.
            val shift = linkedMapOf<String, Int>()
            var half = "upper"
            var key = 0
            val out = symbols.dup()
            for ((i, s) in symbols.withIndex()) {
                if (!s.rhythm.startsWith("clef_")) continue
                if (i > 0 && symbols[i - 1].rhythm == "chord") half = "lower"
                val treble = upperIsTreble && half == "upper"
                val delta = (if (treble) mapOf("clef_C3" to 6, "clef_C4" to 8) else mapOf("clef_C3" to -6, "clef_C4" to -4))[s.rhythm]
                if (delta != null) {
                    shift[half] = delta
                    out[i].rhythm = if (treble) "clef_G2" else "clef_F4"
                }
            }
            val clefDelta = LinkedHashMap(shift)
            // On a grand staff the reader's notes sometimes follow the clef it read and sometimes the
            // treble or bass clef that is there: 468's treble notes came out around middle C (as an
            // alto clef puts them), 1948's on the treble staff although it read an alto clef too.
            // Notes that already sit on the staff they belong to stay.
            if (upperIsTreble) {
                for (h in shift.keys.toList()) {
                    val steps = symbols.filter { it.rhythm.startsWith("note") && (if (it.position.startsWith("lower")) "lower" else "upper") == h }
                        .mapNotNull { Melody.step(it.pitch) }.sorted()
                    if (steps.isEmpty()) continue
                    val median = steps[steps.size / 2]
                    // Treble staff's middle line B4 (34) or bass staff's D3 (22), against middle C (28).
                    if (if (h == "upper") median >= 31 else median <= 25) shift[h] = 0
                }
            }
            if (shift.isEmpty()) return out
            symbols.asSequence().mapNotNull { s ->
                if (s.rhythm.startsWith("keySignature_")) s.rhythm.drop("keySignature_".length).toIntOrNull() else null
            }.firstOrNull()?.let { key = it }
            val alters = Melody.keyAlters(key)
            val letters = "CDEFGAB"
            // The noteheads across from a note, as steps on its half of the staff.
            fun heads(p: StaffSymbol): Set<Int> {
                if (staff == null) return emptySet()
                val at = staff.pagePoint(p.x.toDouble(), p.y.toDouble()) ?: return emptySet()
                val lower = if (staff.isGrandStaff) p.position.startsWith("lower") else !upperIsTreble
                return staff.noteheads.filter { it.lower == (staff.isGrandStaff && lower) && abs(it.page.x - at.x) < it.unit }
                    .map { ShapeCheck.step(it, lower) }.toSet()
            }
            fun verdict(p: StaffSymbol, full: Int): Int? {
                val step = Melody.step(p.pitch) ?: return null
                val here = heads(p)
                if (here.contains(step + full) && !here.contains(step)) return full
                if (here.contains(step) && !here.contains(step + full)) return 0
                return null
            }
            fun side(p: StaffSymbol) = if (p.position.startsWith("lower")) "lower" else "upper"
            // Where the heads speak for at least three notes of a half, most of them set that half's
            // move for the notes they don't speak for (in place of the median's), except the notes
            // before the first they speak for: those take its verdict, as the reader goes wrong from
            // the clef it misread (435: its first chords around G3, a sixth low, then the treble staff;
            // 506: its first chord only).
            val follow = mutableMapOf<Int, Int>()
            val first = mutableMapOf<String, Int>()
            for (i in out.indices) {
                if (!out[i].rhythm.startsWith("note")) continue
                val full = clefDelta[side(out[i])] ?: continue
                if (full == 0) continue
                val v = verdict(out[i], full) ?: continue
                follow[i] = v
                if (first[side(out[i])] == null) first[side(out[i])] = v
            }
            for ((h, full) in clefDelta) {
                if (full == 0) continue
                val votes = out.indices.filter { out[it].rhythm.startsWith("note") && side(out[it]) == h }.mapNotNull { follow[it] }
                if (votes.size >= 3) shift[h] = if (votes.count { it == 0 } * 2 >= votes.size) 0 else full
            }
            val seen = mutableSetOf<String>()
            for (i in out.indices) {
                if (!out[i].rhythm.startsWith("note")) continue
                val h = side(out[i])
                if (follow[i] != null) seen.add(h) else if (!seen.contains(h)) first[h]?.let { follow[i] = it }
            }
            for (i in out.indices) {
                if (!out[i].rhythm.startsWith("note")) continue
                val p = out[i]
                val clefShift = shift[side(p)] ?: continue
                val step = Melody.step(p.pitch) ?: continue
                val delta = follow[i] ?: clefShift
                if (delta == 0) continue
                val old = p.pitch.firstOrNull()?.let { alters[it] }
                val moved = step + delta
                val letter = letters[Math.floorMod(moved, 7)]
                out[i].pitch = "$letter${floor(moved / 7.0).toInt()}"
                // An accidental the key gave the old letter is the key's: give the new letter its own.
                if (p.lift == "_" || Melody.liftAlter[p.lift] == old) {
                    val a = alters[letter] ?: 0
                    out[i].lift = if (a < 0) "b" else if (a > 0) "#" else "_"
                    out[i].liftOdds = null
                }
            }
            return out
        }

        /**
         * `readHymn` after the reading: `symbols` holds each staff's, by `StaffImage.index`.
         */
        fun parts(staves: List<StaffImage>, symbols: Map<Int, List<StaffSymbol>>, keyName: String? = null,
                  codeBeats: Int? = null, shapes: ShapeCheck? = null): Melody.Parts {
            var syms = hymnClefs(staves, symbols)
            val signature = Melody.commonKey(staves.map { syms.getValue(it.index) })
            val key = keyName?.let { Melody.codeFifths(it, signature) } ?: shapeKey(staves, syms, shapes) ?: signature
            if (shapes != null && key != null) {
                val next = syms.toMutableMap()
                for (staff in staves) {
                    val read = syms[staff.index] ?: continue
                    val bass = bassStaff(staff, read)
                    next[staff.index] = shapes.notesForMissedHeads(
                        shapes.notesForRests(withoutHeadlessEnd(read, staff), staff, bass, key), staff, bass, key)
                }
                syms = next
            }
            syms = fittedBars(staves, syms, codeBeats)
            // Again, for the rests a chord split left (`splitChord`).
            if (shapes != null && key != null) {
                val next = syms.toMutableMap()
                for (staff in staves) {
                    val read = syms[staff.index] ?: continue
                    next[staff.index] = shapes.notesForRests(read, staff, bassStaff(staff, read), key)
                }
                syms = next
            }
            val all = mutableListOf<Melody.Note>()
            var offset = Rational(0)
            val lines = mutableListOf<Line>()
            val systems = pairedSystems(staves, syms)
            for (system in systems) {
                val notes = mutableListOf<Melody.Note>()
                var bars: List<Rational>? = null
                for (staff in system.sortedBy { it.staffInSystem }) {
                    if (bars == null) bars = Melody.barlines(syms.getValue(staff.index), staff.isGrandStaff)
                    val n = Melody.notes(syms.getValue(staff.index), staff.isGrandStaff, staff.index, key).toMutableList()
                    val bassStaff = bassStaff(staff, syms.getValue(staff.index))
                    if (bassStaff) for (note in n) note.position = note.position.replace("upper", "lower")
                    if (shapes != null && key != null) shapes.correct(n, staff, bassStaff, key)
                    notes += n
                }
                lines.add(Line(notes, bars ?: emptyList()))
            }
            alignStaves(lines, systems, syms)
            evenLineEnds(lines) { note ->
                val staff = staves.firstOrNull { it.index == note.staff }
                val at = staff?.pagePoint(note.x.toDouble(), note.y.toDouble())
                if (staff == null || at == null) return@evenLineEnds false
                val lower = staff.isGrandStaff && !note.isUpperStaff
                val heads = staff.noteheads.filter {
                    it.lower == lower && abs(it.page.x - at.x) < it.unit && abs(it.page.y - at.y) < 2 * it.unit && it.position in -2..12
                }
                heads.isNotEmpty() && heads.all { it.looksHollow }
            }
            for (line in lines) {
                val notes = line.notes.map { it.copy(start = it.start + offset) }
                offset = notes.maxOfOrNull { it.start + it.duration } ?: offset
                all += notes
            }
            val parts = Melody.parts(all)
            parts.fifths = key
            return parts
        }

        /**
         * The key from the shape notes, for a hymn with no pitch code: homr misreads key signatures
         * on Trevor's photos (A♭'s four flats as one sharp on 423, Dec 10 2026), but the noteheads'
         * shapes and places give the keynote's letter, and homr's reads settle sharps or flats
         * (`Melody.shapeKey`). On the 148 coded photos: key 142 right this way, 125 by homr's read
         * alone (Dec 10 2026). Null on a round-note page or a poor photo: too few heads, or under
         * `minKeynoteShare` of them agreeing (the 8 wrong letters had 0.27–0.43; 0.45 scored best).
         */
        fun shapeKey(staves: List<StaffImage>, symbols: Map<Int, List<StaffSymbol>>, shapes: ShapeCheck?): Int? {
            if (shapes == null) return null
            val k = shapes.keynote(staves.map { it to bassStaff(it, symbols[it.index] ?: emptyList()) }) ?: return null
            if (k.heads < minKeynoteHeads || k.share < minKeynoteShare) return null
            val homr = staves.flatMap { s ->
                (symbols[s.index] ?: emptyList()).mapNotNull { sym ->
                    if (sym.rhythm.startsWith("keySignature_")) sym.rhythm.drop("keySignature_".length).toIntOrNull() else null
                }
            }
            return Melody.shapeKey(k.letter, homr)
        }

        const val minKeynoteHeads = 20
        const val minKeynoteShare = 0.45

        /**
         * A separate bass staff (second in its system, or alone in bass clef, as a crop can leave
         * it) holds the tenor and bass, never the melody.
         */
        fun bassStaff(staff: StaffImage, symbols: List<StaffSymbol>): Boolean =
            !staff.isGrandStaff && (staff.staffInSystem > 0 || Melody.isBassClef(symbols))

        /**
         * Each line's length in quarter-note beats, part by part (soprano, alto, tenor, bass), from
         * the whole hymn's parts: parts drifting out of step show as different lengths.
         */
        fun lineBeats(parts: Melody.Parts, staves: List<StaffImage>, symbols: Map<Int, List<StaffSymbol>>): List<LineBeats> =
            pairedSystems(staves, symbols).map { these ->
                val ids = these.map { it.index }.toSet()
                val lines = listOf(parts.soprano, parts.alto, parts.tenor, parts.bass).map { p -> p.filter { it.staff in ids } }
                val start = lines.flatten().map { it.start }.minOrNull() ?: Rational(0)
                val beats = lines.map { n -> ((n.maxOfOrNull { it.start + it.duration } ?: start) - start).double * 4 }
                LineBeats(these[0].system, these.joinToString("") { if (it.isGrandStaff) "G" else "S" }, beats)
            }

        /**
         * The hymn's meter from its barlines: the bar length most bars have, and the pickup (how far
         * into the first line its first barline comes, if that's less than a bar).
         * `codeBeats`: the pitch code's beat count, used only when the barlines alone don't settle
         * the bar (`codeBar`).
         */
        fun meter(staves: List<StaffImage>, symbols: Map<Int, List<StaffSymbol>>, codeBeats: Int? = null): Meter? {
            val syms = fittedBars(staves, hymnClefs(staves, symbols), codeBeats)
            val bars = pairedSystems(staves, syms).mapNotNull { system ->
                system.minByOrNull { it.staffInSystem }?.let { Melody.barlines(syms.getValue(it.index), it.isGrandStaff) }
            }
            // With no barline found at all there's no pickup to go by: no meter (the app then guesses).
            val bar = commonBar(bars) ?: codeBeats?.let { beats ->
                if (bars.any { it.isNotEmpty() }) codeBar(beats, bars, timeUnit(staves, syms)) else null
            } ?: return null
            val first = bars.firstOrNull()?.firstOrNull() ?: bar
            return Meter(bar.double * 4, if (first < bar) first.double * 4 else 0.0)
        }

        /**
         * The bottom number of the printed time signature (4 in 3/4, 8 in 6/8), the one homr read
         * most often; homr reads only the bottom number.
         */
        fun timeUnit(staves: List<StaffImage>, symbols: Map<Int, List<StaffSymbol>>): Int? {
            val counts = linkedMapOf<Int, Int>()
            for (s in staves) {
                for (sym in symbols[s.index] ?: emptyList()) {
                    if (!sym.rhythm.startsWith("timeSignature/")) continue
                    sym.rhythm.drop("timeSignature/".length).toIntOrNull()?.let { counts[it] = (counts[it] ?: 0) + 1 }
                }
            }
            return counts.entries.maxByOrNull { it.value }?.key
        }

        /**
         * The bar from the pitch code's beat count when the barlines alone don't settle it. A code's
         * beats are the beats a song leader conducts, not the time signature's top number: Psalms,
         * Hymns and Spiritual Songs prints "G-2-DO" at the foot of 447 (6/4, two dotted halves) and
         * "C-2-SOL" under 449 (6/8, two dotted quarters); "A-3-SOL" under 474 is 9/8. So a beat can
         * be a quarter, a half, a dotted quarter or a dotted half (Trevor, Dec 10 2026). Of those,
         * the bar length the most barline-to-barline bars have (at least two, and more than any
         * other); with none, the time signature's bottom number decides: 8 a dotted quarter, 2 a
         * half, else a quarter.
         */
        fun codeBar(beats: Int, bars: List<List<Rational>>, unit: Int?): Rational? {
            if (beats <= 0) return null
            val quarter = Rational(beats, 4)
            val half = Rational(beats, 2)
            val dottedQuarter = Rational(3 * beats, 8)
            val dottedHalf = Rational(3 * beats, 4)
            val counts = linkedMapOf<Rational, Int>()
            for (line in bars) for ((a, b) in line.zip(line.drop(1))) if (a < b) counts[b - a] = (counts[b - a] ?: 0) + 1
            val ranked = listOf(quarter, half, dottedQuarter, dottedHalf).map { it to (counts[it] ?: 0) }.sortedByDescending { it.second }
            if (ranked[0].second >= 2 && ranked[0].second > ranked[1].second) return ranked[0].first
            return when (unit) {
                8 -> dottedQuarter
                2 -> half
                else -> quarter
            }
        }

        /**
         * A line whose treble and bass staffs come out different lengths, where one staff's bars
         * are all whole and the other's are not: the other takes its timing from it, chord by chord,
         * matched by where they sit on the page (a hymn's parts move together). On a 244 phone scan
         * the bass read a quarter as a half rest, a dotted half as a dotted quarter and a tied half
         * as a quarter, and three of its five lines came out short; on line 4 the treble read one
         * chord twice (Dec 8 2026). Times between matched chords are stretched to fit; a chord
         * matched to the same one as the chord before it (read twice) goes.
         */
        fun alignStaves(lines: MutableList<Line>, systems: List<List<StaffImage>>, symbols: Map<Int, List<StaffSymbol>>) {
            if (lines.size != systems.size) return
            val bar = commonBar(systems.mapNotNull { s -> s.firstOrNull()?.let { f -> symbols[f.index]?.let { Melody.barlines(it, false) } } }) ?: return
            for (k in lines.indices) {
                val pair = systems[k].sortedBy { it.staffInSystem }
                if (pair.size != 2 || pair.any { it.isGrandStaff }) continue
                val next = systems[(k + 1) % systems.size].firstOrNull() ?: continue
                val nextSymbols = symbols[next.index] ?: continue
                val opening = Melody.barlines(nextSymbols, next.isGrandStaff).firstOrNull() ?: continue
                // A staff's bars: the first no longer than a bar (a pickup), the middle ones whole,
                // the last whole or making a whole bar with the next line's first.
                fun whole(s: StaffImage): Boolean {
                    val read = symbols[s.index] ?: return false
                    val ends = Melody.barlines(read, false)
                    if (ends.isEmpty()) return false
                    val lengths = ends.indices.map { ends[it] - (if (it == 0) Rational(0) else ends[it - 1]) }
                    if (bar < lengths[0]) return false
                    if (lengths.size >= 3 && lengths.subList(1, lengths.size - 1).any { it != bar }) return false
                    if (lengths.size >= 2) {
                        val last = lengths.last()
                        if (last != bar) {
                            val w = (last + opening) / bar
                            if (!(last < bar) || w.den != 1 || w.num < 1) return false
                        }
                    }
                    return true
                }
                val notes = lines[k].notes
                fun end(s: StaffImage): Rational? = notes.filter { it.staff == s.index }.map { it.start + it.duration }.maxOrNull()
                val e0 = end(pair[0]) ?: continue
                val e1 = end(pair[1]) ?: continue
                if (e0 == e1) continue
                val w0 = whole(pair[0])
                val w1 = whole(pair[1])
                if (w0 == w1) continue
                val (ref, other) = if (w0) pair[0] to pair[1] else pair[1] to pair[0]
                // Chords: start and where they sit across the page.
                class Chord(val start: Rational, val x: Double)
                fun chords(s: StaffImage): List<Chord> {
                    val mine = notes.filter { it.staff == s.index }
                    return mine.map { it.start }.toSet().sorted().mapNotNull { t ->
                        val xs = mine.filter { it.start == t && it.y.isFinite() }
                            .mapNotNull { s.pagePoint(it.x.toDouble(), it.y.toDouble())?.x }.sorted()
                        if (xs.isEmpty()) null else Chord(t, xs[xs.size / 2])
                    }
                }
                val units = (ref.noteheads + other.noteheads).map { it.unit }.sorted()
                if (units.isEmpty()) continue
                val unit = units[units.size / 2]
                val r = chords(ref)
                val o = chords(other)
                if (r.isEmpty() || o.isEmpty()) continue
                class Anchor(val o: Rational, val r: Rational)
                val anchors = mutableListOf<Anchor>()
                var from = 0
                for (c in o) {
                    val near = r.indices.drop(from).filter { abs(r[it].x - c.x) < 1.2 * unit }
                    val i = near.minByOrNull { abs(r[it].x - c.x) } ?: continue
                    val last = anchors.lastOrNull()
                    if (last != null && (!(last.r <= r[i].start) || !(last.o < c.start))) continue
                    anchors.add(Anchor(c.start, r[i].start))
                    from = i
                }
                if (!(anchors.size * 4 >= o.size * 3 && anchors.size * 4 >= r.size * 3)) continue
                // The line's ends too: the last chords must match (otherwise the matching went astray:
                // on 1867 a treble line came out half a beat shorter and no nearer the bass).
                val lastO = o.last()
                val lastR = r.last()
                val a = anchors.last()
                if (a.o != lastO.start || a.r != lastR.start) continue
                val oe = end(other) ?: continue
                val re = end(ref) ?: continue
                anchors.add(Anchor(oe, re))
                fun map(t: Rational): Rational {
                    val first = anchors.first()
                    val last = anchors.last()
                    if (t < first.o || t == first.o) return first.r + (t - first.o)
                    if (last.o < t || last.o == t) return last.r + (t - last.o)
                    for ((p, q) in anchors.zip(anchors.drop(1))) {
                        if (!(t < p.o) && !(q.o < t)) return p.r + (t - p.o) * (q.r - p.r) / (q.o - p.o)
                    }
                    return t
                }
                val out = mutableListOf<Melody.Note>()
                for (n0 in notes) {
                    val n = n0.copy()
                    if (n.staff == other.index) {
                        val s = map(n.start)
                        val e = map(n.start + n.duration)
                        if (!(Rational(0) < e - s)) continue  // read twice
                        n.start = s; n.duration = e - s
                    }
                    out.add(n)
                }
                lines[k].notes = out
            }
        }

        /**
         * A staff's symbols without a last chord the page reader found no notehead behind: homr
         * now and then reads the closing barline's ink as a chord (618's first line, Dec 11 2026:
         * a note with no pitch, an F2 and an F1 on the line's end barline). It made the bass run on
         * past the melody, so the line's real last chord wasn't the last to be evened
         * (`evenLineEnds`), and its whole notes, quarters on the page, stood.
         */
        fun withoutHeadlessEnd(symbols: List<StaffSymbol>, staff: StaffImage): List<StaffSymbol> {
            if (staff.noteheads.isEmpty()) return symbols
            val groups = chordIndices(symbols)
            val noteGroups = groups.filter { g -> g.any { symbols[it].rhythm.startsWith("note") } }
            if (noteGroups.size <= 1) return symbols
            val last = noteGroups.last()
            if (symbols.drop(last.last() + 1).any { it.rhythm.startsWith("note") || it.rhythm.startsWith("rest") }) return symbols
            if (!last.all { symbols[it].rhythm.startsWith("note") }) return symbols
            val headless = last.all { i ->
                val at = staff.pagePoint(symbols[i].x.toDouble(), symbols[i].y.toDouble()) ?: return@all true
                staff.noteheads.none { abs(it.page.x - at.x) < it.unit }
            }
            if (!headless) return symbols
            // The chord, and the chord marks joining it.
            val range = last.first()..last.last()
            return symbols.filterIndexed { i, _ -> i !in range }
        }

        /**
         * homr now and then reads a line's last chord with two lengths, so the parts end the line
         * out of step (a 107 scan: melody and alto dotted halves, tenor and bass dotted quarters,
         * where all four are dotted quarters; Dec 6 2026). A bar the line's end breaks makes a whole
         * bar with the next line's first notes (the last line's with the first line's pickup):
         * where exactly one of the two lengths does that, the whole chord takes it.
         *
         * Before that, a lone note of one length among two or more of the other takes theirs (172's
         * line 2 alto, a half read as a whole under the melody's half, which fitted trivially as the
         * next line opens on a whole bar); and where neither or both fit, quarters whose noteheads
         * look hollow (`hollow`) take a half (172's line 4 bass, Dec 8 2026).
         */
        fun evenLineEnds(lines: MutableList<Line>, hollow: (Melody.Note) -> Boolean = { false }) {
            val bar = commonBar(lines.map { it.bars }) ?: return
            for (k in lines.indices) {
                val notes = lines[k].notes
                val last = notes.maxOfOrNull { it.start } ?: continue
                val opening = lines[(k + 1) % lines.size].bars.firstOrNull() ?: continue
                val chord = notes.indices.filter { notes[it].start == last }
                val lengths = chord.map { notes[it].duration }.toSet()
                if (lengths.size != 2) continue
                val barStart = lines[k].bars.filter { it <= last }.maxOrNull() ?: Rational(0)
                val fitting = lengths.filter { d ->
                    val piece = last + d - barStart
                    val whole = (piece + opening) / bar
                    !(bar < piece) && whole.den == 1 && whole.num >= 1
                }
                // A lone note of one length among two or more of the other first: a whole bar fits
                // trivially when the next line opens on one (172's line 2 alto whole).
                val by = chord.groupBy { notes[it].duration }
                var d: Rational? = null
                val lone = by.entries.firstOrNull { it.value.size == 1 }
                val other = lone?.let { l -> by.entries.firstOrNull { it.key != l.key } }
                if (other != null && other.value.size >= 2) {
                    d = other.key
                } else if (fitting.size == 1) {
                    d = fitting.first()
                }
                if (d == null) {
                    val short = lengths.min()
                    val long = lengths.max()
                    if (long == short + short && (short == Rational(1, 4) || short == Rational(3, 8)) &&
                        by.getValue(short).all { hollow(notes[it]) }) {
                        d = long
                    }
                }
                if (d == null) continue
                for (i in chord) lines[k].notes[i].duration = d
            }
        }

        /**
         * Where no length is common enough for `commonBar`: without each line's last bar, which the line's end often
         * breaks, the length most of the others have, if at least three do and the pitch code's beats allow it (the 2059
         * photo's 4½: three of its four inner bars).
         */
        fun innerBar(bars: List<List<Rational>>, beats: Int?): Rational? {
            if (beats == null || beats <= 0) return null
            val counts = linkedMapOf<Rational, Int>()
            for (line in bars) for ((a, b) in line.zip(line.drop(1)).dropLast(1)) if (a < b) counts[b - a] = (counts[b - a] ?: 0) + 1
            val best = counts.entries.maxByOrNull { it.value } ?: return null
            val allowed = listOf(Rational(beats, 4), Rational(beats, 2), Rational(3 * beats, 8), Rational(3 * beats, 4))
            return best.key.takeIf { best.value >= 3 && best.value * 2 > counts.values.sum() && it in allowed }
        }

        /** The bar length most bars have (barline to barline within a line), if most agree. */
        fun commonBar(bars: List<List<Rational>>): Rational? {
            val counts = linkedMapOf<Rational, Int>()
            for (line in bars) for ((a, b) in line.zip(line.drop(1))) if (a < b) counts[b - a] = (counts[b - a] ?: 0) + 1
            val total = counts.values.sum()
            val best = counts.entries.maxByOrNull { it.value } ?: return null
            if (best.value * 2 > total) return best.key
            // No length most bars agree on (387 on the phone: misread lengths gave line 1 bars of
            // 7 and 6, and a staff found twice inside line 4 bars of 2 and 3). Each line's first
            // bar counts too, as it is usually whole, and the most common length must clearly lead
            // the next (half again as many bars).
            val all = LinkedHashMap(counts)
            for (line in bars) {
                val first = line.firstOrNull()
                if (first != null && first > Rational(0)) all[first] = (all[first] ?: 0) + 1
            }
            val ranked = all.entries.sortedByDescending { it.value }
            val top = ranked.firstOrNull() ?: return null
            if (!(ranked.size < 2 || top.value * 2 >= ranked[1].value * 3)) return null
            return top.key
        }

        /**
         * Lone staffs that are the back of the page showing through: one nearly touching another
         * staff (middle lines under 7 line spacings apart, where real staffs leave room for the
         * words: 7.7 at the least on Trevor's photos, show-through 5.8 to 6.1) with more notes than
         * it. On 525 one sat under a bass staff and read as its stems; on 200 one sat under a
         * treble staff, read as a C clef and was paired with the treble in place of the bass.
         */
        fun throughThePage(staves: List<StaffImage>, notes: (StaffImage) -> Int?): List<Int> {
            // The middle line's height and the line spacing, from the noteheads (position 5 is the
            // middle line; each position is half a spacing).
            class Middle(val y: Double, val unit: Double)
            fun middle(s: StaffImage): Middle? {
                if (s.isGrandStaff || s.noteheads.isEmpty()) return null
                val ys = s.noteheads.map { it.page.y + (it.position - 5) * it.unit / 2 }.sorted()
                val units = s.noteheads.map { it.unit }.sorted()
                return Middle(ys[ys.size / 2], units[units.size / 2])
            }
            val placed = staves.mapNotNull { s -> middle(s)?.let { s to it } }.sortedBy { it.second.y }
            val out = mutableListOf<Int>()
            for ((a, b) in placed.zip(placed.drop(1))) {
                if (!(b.second.y - a.second.y < 7 * minOf(a.second.unit, b.second.unit))) continue
                val na = notes(a.first) ?: 0
                val nb = notes(b.first) ?: 0
                if (na == nb) continue
                // Only if it is the paler one, clearly: on a phone scan of 512, line 1's bass and
                // line 2's treble sat this close, and line 2's treble (as dark, fewer notes) went.
                val (thin, other) = if (na < nb) a.first to b.first else b.first to a.first
                if (2 * ink(thin) >= 3 * ink(other)) out.add(thin.index)
            }
            return out
        }

        /**
         * Lone staffs printed too pale to be the page's own: the back of the page showing through,
         * found between two grand staffs, where `throughThePage` doesn't look (phone scans of 216
         * and 420, which read as a line of their own and left the parts lines apart).
         */
        fun faint(staves: List<StaffImage>): List<Int> {
            val inks = staves.map { it to ink(it) }
            val sorted = inks.map { it.second }.sorted()
            if (sorted.isEmpty()) return emptyList()
            val median = sorted[sorted.size / 2]
            return inks.filter { (s, v) -> !s.isGrandStaff && v > 100 && v > 2 * median }.map { it.first.index }
        }

        /**
         * How dark a staff's print is: the 1st percentile of the band where its lines sit (rows 96
         * to 160 of the staff image; above and below, the lines next to it can reach in). The
         * page's own lone staffs are 63 or darker on every photo; the back of the page showing
         * through is 122 to 155.
         */
        fun ink(s: StaffImage): Int {
            val counts = IntArray(256)
            val rows = 96 until 160
            for (r in rows) {
                val row = r * StaffImage.WIDTH
                for (c in 0 until StaffImage.WIDTH) counts[s.pixels[row + c].u()] += 1
            }
            val total = rows.count() * StaffImage.WIDTH
            var seen = 0
            for (v in 0 until 256) {
                seen += counts[v]
                if (seen * 100 >= total) return v
            }
            return 255
        }

        /**
         * The staves by system, top to bottom. A lone treble staff followed by a lone bass staff is
         * one system: when the page reader finds no brace or barline joining them (172 with a hand
         * on the page), each came out a system of its own and the tenor and bass played a line late.
         */
        fun pairedSystems(allStaves: List<StaffImage>, allSymbols: Map<Int, List<StaffSymbol>>): List<List<StaffImage>> {
            // A staff with no notes is left out: on 172 the print showing through from the page's
            // back, between the chorus's treble and bass staffs, read as a staff of whole rests and
            // kept them apart. (A part resting a whole line has nothing to hum either.)
            fun notes(s: StaffImage): Int? = allSymbols[s.index]?.count { it.rhythm.startsWith("note") }
            val showThrough = (throughThePage(allStaves, ::notes) + faint(allStaves)).toSet()
            val staves = allStaves.filter { s -> s.index !in showThrough && (notes(s) ?: 1) > 0 }
            val symbols = hymnClefs(staves, allSymbols)
            val systems = staves.groupBy { it.system }.toSortedMap().values
                .map { it.sortedBy { s -> s.staffInSystem } }.toMutableList()
            fun lone(s: List<StaffImage>) = s.size == 1 && !s[0].isGrandStaff
            var i = 0
            while (i + 1 < systems.size) {
                val upper = systems[i]
                val lower = systems[i + 1]
                if (lone(upper) && lone(lower) && !Melody.isBassClef(symbols[upper[0].index] ?: emptyList()) &&
                    Melody.isBassClef(symbols[lower[0].index] ?: emptyList())) {
                    val bass = lower[0].copy(system = upper[0].system, staffInSystem = upper[0].staffInSystem + 1)
                    systems[i] = listOf(upper[0], bass)
                    systems.removeAt(i + 1)
                }
                i += 1
            }
            return systems
        }
    }
}
