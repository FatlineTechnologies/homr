// SPDX-License-Identifier: AGPL-3.0-only
// Timing ported from homr 0.7.1 (https://github.com/liebharc/homr), changed and added to for hymns by Fatline, 2026.
// Under the AGPL-3.0 with homr's app permission, unlike the app's own code: see LICENSE beside this module's build file.
package ca.fatline.humalong.homrport

import kotlin.math.abs

/**
 * One symbol homr's decoder reads from a staff, as homr's `EncodedSymbol` holds it.
 * `x`, `y`: where on the 1280 × 256 staff image the decoder was looking (its attention).
 */
data class StaffSymbol(
    var rhythm: String,
    var pitch: String,
    var lift: String,
    var articulation: String,
    var slur: String,
    var position: String,
    var x: Float,
    var y: Float,
    /** The decoder's probability for each lift (`_`, `#`, `b`, `N`, …), when read by StaffReader. */
    var liftOdds: Map<String, Float>? = null,
)

/**
 * homr's symbols → timed notes → the four hymn parts.
 * Timing follows homr's MusicXML writer (`music_xml_generator.py`: chord grouping and its
 * GroupClock); the parts follow `scripts/compare-omr.py` (soprano = top note of the treble
 * staff, alto = its bottom note, tenor and bass likewise on the bass staff).
 */
object Melody {
    /** A note or rest. Times are in whole notes from the start of the staff. */
    data class Note(
        var midi: Int?,            // null: a rest
        var start: Rational,
        var duration: Rational,
        var position: String,      // homr's voice: upper, upper2, lower, lower2
        var x: Float,              // where on the staff image (decoder attention);
        var y: Float = Float.NaN,  //   StaffImage.pagePoint maps it to the photo
        var staff: Int = 0,        // StaffImage.index of the staff it was read from
        var step: Int? = null,     // letter and octave as written: octave × 7 + C D E F G A B (0–6)
        var unpitched: Boolean = false,  // a note homr gave a rhythm but no pitch (midi is null, yet not a rest)
        var slur: String = ".",    // homr's slur mark: slurStart, slurStop, slurStart_slurStop or none
    ) {
        /** A tie from this note: homr reads ties as slurs, so a slur to the same pitch. */
        fun tied(next: Note): Boolean =
            slur.startsWith("slurStart") && next.slur.endsWith("slurStop") && midi != null && midi == next.midi

        val isUpperStaff: Boolean get() = !position.startsWith("lower")
    }

    class Parts(
        var soprano: MutableList<Note> = mutableListOf(),
        var alto: MutableList<Note> = mutableListOf(),
        var tenor: MutableList<Note> = mutableListOf(),
        var bass: MutableList<Note> = mutableListOf(),
        /** The key the notes were read in (fifths), when there was one. */
        var fifths: Int? = null,
    )

    // MARK: Symbols → notes

    /**
     * Duration of a rhythm token such as `note_8.` or `rest_4` (Humdrum kern), in whole notes.
     * Grace notes (`G`) take no time. As homr's `kern_to_symbol_duration`.
     */
    fun duration(rhythm: String): Rational? {
        if (!(rhythm.startsWith("note") || rhythm.startsWith("rest")) || !rhythm.contains("_")) return null
        val cut = rhythm.indexOf('_')
        val kern = listOf(rhythm.substring(0, cut), rhythm.substring(cut + 1)).lastOrNull { it.isNotEmpty() } ?: return null
        if (kern.endsWith("m")) return Rational(1) // multi-measure rest: one bar here
        val digits = kern.takeWhile { it.isDigit() }
        val base = digits.toIntOrNull() ?: 4
        val dots = kern.count { it == '.' }
        if (kern.contains('G')) return Rational(0)
        if (base == 0) return Rational(1)
        var d: Rational
        if (base and (base - 1) == 0) {
            d = Rational(1, base)
        } else {                      // tuplet, e.g. 12 = eighth triplet
            var normal = 1
            while (normal * 2 <= base) normal *= 2
            d = Rational(1, normal) * Rational(normal, base)
        }
        var add = d / Rational(2)
        repeat(dots) { d = d + add; add = add / Rational(2) }
        return d
    }

    private val steps = mapOf('C' to 0, 'D' to 2, 'E' to 4, 'F' to 5, 'G' to 7, 'A' to 9, 'B' to 11)
    val liftAlter: Map<String, Int> = mapOf("#" to 1, "##" to 2, "b" to -1, "bb" to -2, "N" to 0)
    private const val LETTERS = "CDEFGAB"

    /**
     * MIDI number of a pitch token (`A4`) with homr's lift (`#`, `b`, `N`, `_` = none).
     * `alter` (in semitones) overrides the lift, e.g. from the key signature.
     */
    fun midi(pitch: String, lift: String, alter: Int? = null): Int? {
        val letter = pitch.firstOrNull() ?: return null
        val octave = pitch.drop(1).toIntOrNull() ?: return null
        val step = steps[letter] ?: return null
        return (octave + 1) * 12 + step + (alter ?: liftAlter[lift] ?: 0)
    }

    /** Letter and octave of a pitch token (`A4`) as one number, octave × 7 + C D E F G A B (0–6). */
    fun step(pitch: String): Int? {
        val letter = pitch.firstOrNull() ?: return null
        val octave = pitch.drop(1).toIntOrNull() ?: return null
        val i = LETTERS.indexOf(letter)
        if (i < 0) return null
        return octave * 7 + i
    }

    /** MIDI number of a step (as `step(pitch)`) in a key (fifths), taking the key signature. */
    fun midi(step: Int, fifths: Int): Int {
        val octave = if (step >= 0) step / 7 else (step - 6) / 7
        val i = step - octave * 7
        val letter = LETTERS[i]
        return (octave + 1) * 12 + intArrayOf(0, 2, 4, 5, 7, 9, 11)[i] + (keyAlters(fifths)[letter] ?: 0)
    }

    /**
     * How to spell notes homr gives without an accidental (lift `_`). homr's lift usually
     * includes the key signature already (a B in F major comes as `B4 b`), but it misses some.
     */
    class Spelling(val rawValue: Int) {
        fun contains(other: Spelling) = rawValue and other.rawValue == other.rawValue
        operator fun plus(other: Spelling) = Spelling(rawValue or other.rawValue)
        operator fun minus(other: Spelling) = Spelling(rawValue and other.rawValue.inv())
        override fun equals(other: Any?) = other is Spelling && other.rawValue == rawValue
        override fun hashCode() = rawValue

        companion object {
            /** A note with no lift takes the key signature. */
            val keySignature = Spelling(1)
            /** ...or an accidental earlier in the bar on the same line or space. */
            val barAccidentals = Spelling(2)
            /**
             * A note with no lift takes the key signature only if the decoder gave the key's
             * accidental at least `unsureThreshold` (homr's `_` is usually a real natural:
             * hymn 618's B naturals come with P(b) = 0.000, its missed flats with 0.2–0.4).
             */
            val keyWhenUnsure = Spelling(4)
            val all = Spelling(3)
            /**
             * The best on the answer key (Nov 23 2026): 427 +1 note, 663 +2, 618 unchanged.
             * Plain `.keySignature` lost 618's B naturals; `.barAccidentals` cost 427 notes.
             */
            val standard = Spelling(4)
        }
    }
    const val unsureThreshold: Float = 0.2f

    /** Semitones the key signature gives each letter: `fifths` < 0 flats (B E A D G C F), > 0 sharps. */
    fun keyAlters(fifths: Int): Map<Char, Int> {
        val order = if (fifths < 0) "BEADGCF" else "FCGDAEB"
        val out = mutableMapOf<Char, Int>()
        for (letter in order.take(minOf(abs(fifths), 7))) out[letter] = if (fifths < 0) -1 else 1
        return out
    }

    private val majorKeys = mapOf(
        "C" to 0, "G" to 1, "D" to 2, "A" to 3, "E" to 4, "B" to 5, "F#" to 6, "C#" to 7,
        "F" to -1, "Bb" to -2, "Eb" to -3, "Ab" to -4, "Db" to -5, "Gb" to -6, "Cb" to -7,
    )

    /** Key signature (in fifths) of a major key by its name, as a pitch code gives it ("E♭" → −3). */
    fun fifths(keyName: String): Int? = majorKeys[keyName.replace("♭", "b").replace("♯", "#")]

    /**
     * The key to read with, in fifths: the pitch code's, except where the code was misread in a
     * way the key signature shows. Text recognition reads the printed "E♭" as "B" (116 in Hymns
     * for Worship, Dec 9 2026: "B-4-DO" over three flats). B's five sharps and E♭'s three flats
     * are too far apart for a key signature misread, so the signature wins then. So does a key
     * signature of the code's letter's other key, seven fifths away: the code's flat or sharp
     * was lost or made up (120, Dec 11 2026: a faint "A♭-4-SOL↓" read as "A" over four flats;
     * on no other of the 148 coded photos is homr's key signature seven fifths off the code).
     */
    fun codeFifths(keyName: String, signature: Int?): Int? {
        val code = fifths(keyName) ?: return null
        if (code == 5 && signature == -3) return -3
        if (signature != null && abs(signature - code) == 7) return signature
        return code
    }

    /** True if the staff's first clef is a bass (F) clef. */
    fun isBassClef(symbols: List<StaffSymbol>): Boolean =
        symbols.firstOrNull { it.rhythm.startsWith("clef_") }?.rhythm?.startsWith("clef_F") ?: false

    /**
     * The key (fifths) for a keynote letter (C D E F G A B = 0–6) the shape notes voted for, when
     * there's no pitch code. Two keys share each letter, one in sharps and one in flats (A and
     * A♭, E and E♭): `reads`, the key signatures homr read off the staves, choose the one read
     * most where any names a key of that letter (homr gets the count wrong far more often than
     * the key: 423's A♭ read as 1 and −2); else the one hymnals use most.
     */
    fun shapeKey(letter: Int, reads: List<Int>): Int {
        val natural = intArrayOf(0, 2, 4, -1, 1, 3, 5)[letter]
        val keys = listOf(natural, natural - 7, natural + 7).filter { it in -7..7 }
        val hits = linkedMapOf<Int, Int>()
        for (r in reads) if (r in keys) hits[r] = (hits[r] ?: 0) + 1
        val best = hits.entries.maxWithOrNull(compareBy<Map.Entry<Int, Int>>({ it.value }).thenBy { -abs(it.key) })
        if (best != null) return best.key
        // None names one, but every read is in flats (or every one in sharps): homr miscounts
        // more than it mistakes flats for sharps (435's D♭ read as 1 and 3 flats). A read of none,
        // or of both kinds, says nothing: three flat keys were read with sharps or naturals.
        val first = reads.firstOrNull()
        if (first != null && first != 0 && reads.all { (it < 0) == (first < 0) && it != 0 }) {
            val side = keys.filter { it != 0 && (it < 0) == (first < 0) }
            if (side.size == 1) return side[0]
        }
        return commonKeys[letter]
    }

    /** The key of each keynote letter hymnals use most: C, D, E♭, F, G, A♭, B♭. */
    val commonKeys = listOf(0, 2, -3, -1, 1, -4, -2)

    private fun keySignatureOf(s: StaffSymbol): Int? =
        if (s.rhythm.startsWith("keySignature_")) s.rhythm.drop("keySignature_".length).toIntOrNull() else null

    /** The key signature homr read most often across a hymn's staves (in fifths), if any. */
    fun commonKey(staves: List<List<StaffSymbol>>): Int? {
        val count = linkedMapOf<Int, Int>()
        val first = linkedMapOf<Int, Int>()
        for ((i, symbols) in staves.withIndex()) {
            for (s in symbols) {
                val k = keySignatureOf(s) ?: continue
                count[k] = (count[k] ?: 0) + 1
                first[k] = first[k] ?: i
            }
        }
        return count.entries.maxWithOrNull(compareBy<Map.Entry<Int, Int>>({ it.value }).thenByDescending { first.getValue(it.key) })?.key
    }

    /**
     * The staff's notes and rests with their start times. On a single (not grand) staff homr
     * keeps only the upper voices, so pass `grandStaff = false` for those. `key` (fifths)
     * replaces the key signatures homr read on this staff, e.g. the hymn's common key.
     */
    fun notes(symbols: List<StaffSymbol>, grandStaff: Boolean, staff: Int = 0,
              key: Int? = null, spelling: Spelling = Spelling.standard): List<Note> {
        // A key signature misread: the decoder's odds for each note's flat or sharp follow the key
        // it read, so with the wrong one they never reach `unsureThreshold`. On 622 (second
        // songbook) it read one sharp, then none, for four flats, and every E♭, A♭, B♭ and D♭
        // came out natural (Dec 7 2026). If the staff's key signature as read isn't the given
        // key, a note with no lift takes the given key's signature, and so does one whose lift is
        // only the misread key's (622's F♯s, from the one sharp it read).
        var spell = spelling
        var syms = symbols
        val read = symbols.asSequence().mapNotNull { keySignatureOf(it) }.firstOrNull()
        if (key != null && read != null && read != key) {
            spell = (spell - Spelling.keyWhenUnsure) + Spelling.keySignature
            val wrong = keyAlters(read)
            val right = keyAlters(key)
            syms = symbols.map { it.copy() }
            for (i in syms.indices) {
                if (!syms[i].rhythm.startsWith("note")) continue
                val letter = syms[i].pitch.firstOrNull() ?: continue
                val a = liftAlter[syms[i].lift] ?: continue
                if (a == 0 || wrong[letter] != a || right[letter] == a) continue
                syms[i].lift = "_"
            }
        }
        return timed(syms, grandStaff, staff, key, spell).first
    }

    /** When each barline on the staff comes, timed as `notes` times the notes. */
    fun barlines(symbols: List<StaffSymbol>, grandStaff: Boolean): List<Rational> =
        timed(symbols, grandStaff).second

    private fun timed(symbols: List<StaffSymbol>, grandStaff: Boolean, staff: Int = 0,
                      key: Int? = null, spelling: Spelling = Spelling.standard): Pair<List<Note>, List<Rational>> {
        val kept = if (grandStaff) symbols else symbols.filter { !it.position.startsWith("lower") }
        val out = mutableListOf<Note>()
        val bars = mutableListOf<Rational>()
        var clock = GroupClock()
        var measureStart = Rational(0)
        val lastIn = linkedMapOf<String, MutableList<Int>>()  // voice position -> its latest group's notes in `out`
        val chordEnds = mutableListOf<List<Rational>>()       // per `out` note: when each note of its chord ends
        var keyAlter = keyAlters(key ?: 0)
        val barAlter = mutableMapOf<String, Int>()            // "B4" -> semitones, from accidentals earlier in the bar
        fun alter(s: StaffSymbol): Int? {
            liftAlter[s.lift]?.let { a ->
                if (spelling.contains(Spelling.barAccidentals)) barAlter[s.pitch] = a
                return a
            }
            if (spelling.contains(Spelling.barAccidentals)) barAlter[s.pitch]?.let { return it }
            if (spelling.contains(Spelling.keySignature)) s.pitch.firstOrNull()?.let { return keyAlter[it] ?: 0 }
            if (spelling.contains(Spelling.keyWhenUnsure)) {
                val letter = s.pitch.firstOrNull()
                val a = letter?.let { keyAlter[it] }
                val odds = s.liftOdds
                if (a != null && odds != null && (odds[if (a < 0) "b" else "#"] ?: 0f) >= unsureThreshold) return a
            }
            return null
        }
        for (group in chords(kept)) {
            if (key == null) {
                val k = group.asSequence().mapNotNull { keySignatureOf(it) }.firstOrNull()
                if (k != null) keyAlter = keyAlters(k)
            }
            val timed = group.mapNotNull { s ->
                val d = duration(s.rhythm)
                if (d != null && d > Rational(0)) s to d else null
            }
            if (timed.isNotEmpty()) {
                // A slur's second note comes in as its first ends. On 387's "Thee" the soprano's
                // F slurs down to E♭ while the tenor's D♭ slurs to C, and the tenor's quarter,
                // sharing a stem with the bass's half, was read as a half: the chord waited for it
                // and the E♭ came a beat late (Dec 7 2026). If a note of this chord ends a slur and
                // a slur in the chord before ends now, a voice still held here ends now too: in
                // each position the clock would wait on, the held note a half or whole step from the
                // new one (the other half of its slur) is cut to end now. Not one on the same note:
                // on 1865 a tenor F held under a tie was cut, and the line lost a beat.
                val at = measureStart + clock.time
                val slurEndsNow = lastIn.values.flatten().any { out[it].slur.startsWith("slurStart") && out[it].start + out[it].duration == at }
                if (slurEndsNow && timed.any { it.first.slur.endsWith("slurStop") }) {
                    for (p in LinkedHashSet(timed.map { it.first.position })) {
                        if (!((clock.voiceFree[p] ?: Rational(0)) > clock.time)) continue
                        val new = timed.filter { it.first.position == p }.mapNotNull { (s, _) ->
                            if (s.rhythm.startsWith("note")) midi(s.pitch, s.lift, alter(s)) else null
                        }
                        val held = (lastIn[p] ?: mutableListOf()).filter { out[it].midi != null && out[it].start + out[it].duration > at }
                        val partner = held.mapNotNull { i -> new.minOfOrNull { abs(it - out[i].midi!!) }?.let { i to it } }
                            .filter { it.second in 1..2 }.minByOrNull { it.second }
                        val i = partner?.first ?: continue
                        val oldEnd = out[i].start + out[i].duration - measureStart
                        out[i].duration = at - out[i].start
                        val k = clock.sounding.indexOf(oldEnd)
                        if (k >= 0) clock.sounding.removeAt(k)
                        clock.voiceFree[p] = clock.time  // the other voice held here doesn't hold this one up
                    }
                }
                clock.waitForVoices(timed)
                // A voice falling silent with no rest printed, while a note of its own chord still
                // sounds, is a misread length: on 525 the soprano's half note read as a quarter
                // while the tenor and bass under it read as halves, and the soprano went quiet
                // for a beat. Hold the note on to where its voice comes back in, if at least half
                // its chord is held that long (on 495 the one long note, a tenor quarter read as
                // dotted, was the misread one).
                val now = measureStart + clock.time
                for (i in LinkedHashSet(timed.flatMap { lastIn[it.first.position] ?: emptyList() })) {
                    if (out[i].midi == null) continue
                    val held = chordEnds[i].count { it >= now }
                    if (out[i].start + out[i].duration < now && held * 2 >= chordEnds[i].size) out[i].duration = now - out[i].start
                }
                val ends = timed.map { now + it.second }
                for (p in LinkedHashSet(timed.map { it.first.position })) lastIn[p] = mutableListOf()
                for ((s, d) in timed) {
                    lastIn.getOrPut(s.position) { mutableListOf() }.add(out.size)
                    chordEnds.add(ends)
                    val m = if (s.rhythm.startsWith("rest")) null else midi(s.pitch, s.lift, alter(s))
                    out.add(Note(midi = m, start = measureStart + clock.time, duration = d, position = s.position,
                                 x = s.x, y = s.y, staff = staff, step = if (m == null) null else step(s.pitch),
                                 unpitched = m == null && !s.rhythm.startsWith("rest"), slur = s.slur))
                }
                clock.advance(timed)
            }
            // A barline or repeat ends the measure: homr starts a new clock there.
            if (group.any { it.rhythm.contains("barline") || it.rhythm.startsWith("repeat") }) {
                measureStart = measureStart + clock.end
                bars.add(measureStart)
                clock = GroupClock()
                barAlter.clear()
            }
        }
        return out to bars
    }

    /** homr's `sort_token_chords`: a `chord` token joins the next symbol to the previous group. */
    fun chords(symbols: List<StaffSymbol>): List<List<StaffSymbol>> {
        val groups = mutableListOf<MutableList<StaffSymbol>>()
        var joining = false
        for (s in symbols) {
            if (s.rhythm == "chord") { joining = true; continue }
            if (joining && groups.isNotEmpty()) groups.last().add(s) else groups.add(mutableListOf(s))
            joining = false
        }
        return groups
    }

    /**
     * homr's GroupClock: a group starts when the earliest still-sounding note ends, but not
     * before the earlier notes of its own voices have ended.
     */
    class GroupClock {
        var time = Rational(0)
        val sounding = mutableListOf<Rational>()
        val voiceFree = linkedMapOf<String, Rational>()

        /** When everything started so far has ended. */
        val end: Rational get() = (listOf(time) + sounding + voiceFree.values).max()

        fun waitForVoices(timed: List<Pair<StaffSymbol, Rational>>) {
            val free = timed.maxOfOrNull { voiceFree[it.first.position] ?: Rational(0) } ?: Rational(0)
            if (free > time) time = free
            sounding.removeAll { it <= time }
        }

        fun advance(timed: List<Pair<StaffSymbol, Rational>>) {
            val shortest = linkedMapOf<String, Rational>()
            for ((s, d) in timed) shortest[s.position] = minOf(d, shortest[s.position] ?: d)
            for ((p, d) in shortest) voiceFree[p] = time + d
            sounding.addAll(timed.map { time + it.second })
            sounding.filter { it > time }.minOrNull()?.let { time = it }
            sounding.removeAll { it <= time }
        }
    }

    // MARK: Notes → parts

    /**
     * Splits a staff's notes into the four hymn parts, as `scripts/compare-omr.py` does: at
     * each moment, four different pitches are ordered high to low; otherwise the top and
     * bottom note of the treble staff are soprano and alto, of the bass staff tenor and bass.
     * A single note (unison, or one voice resting) counts for both parts of its staff.
     */
    fun parts(notes: List<Note>): Parts {
        val p = Parts()
        val starts = notes.map { it.start }.toSet().sorted()
        for (t in starts) {
            val now = notes.filter { it.start == t }
            val seen = mutableSetOf<Int>()
            val pitched = now.filter { n -> n.midi?.let { seen.add(it) } ?: false }.sortedByDescending { it.midi!! }
            if (pitched.size == 4) {
                p.soprano.add(pitched[0]); p.alto.add(pitched[1]); p.tenor.add(pitched[2]); p.bass.add(pitched[3])
                continue
            }
            for (upper in listOf(true, false)) {
                val staff = now.filter { it.isUpperStaff == upper }
                val first = staff.firstOrNull() ?: continue
                val sorted = staff.filter { it.midi != null }.sortedBy { it.midi!! }
                val hi = sorted.lastOrNull() ?: first
                val lo = sorted.firstOrNull() ?: first
                if (upper) { p.soprano.add(hi); p.alto.add(lo) } else { p.tenor.add(hi); p.bass.add(lo) }
            }
        }
        return p
    }
}
