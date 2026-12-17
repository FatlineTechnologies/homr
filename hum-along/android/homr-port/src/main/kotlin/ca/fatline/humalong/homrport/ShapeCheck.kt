// SPDX-License-Identifier: AGPL-3.0-only
// Fatline's own work, 2026. It edits homr's symbols throughout, so it is given out with them.
// Under the AGPL-3.0 with homr's app permission, unlike the app's own code: see LICENSE beside this module's build file.
package ca.fatline.humalong.homrport

import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.double
import kotlinx.serialization.json.float
import kotlinx.serialization.json.int
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import java.io.InputStream
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.exp
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * The shape check: Hymns for Worship prints seven-shape notes, so every notehead's shape
 * tells its scale degree (DO a triangle, RE a half-moon, MI a diamond, FA a flag, SOL round,
 * LA square, TI a cone). homr's note reader was trained on round notes and now and then puts
 * a note a step off (it reads the triangle DO a step low most of all). Where a note's notehead
 * sits a step or two from where the reader put it, and the notehead's shape agrees with where
 * it sits, the note moves there.
 *
 * Noteheads come from the page reader (`StaffImage.noteheads`); the classifier is HOG features
 * and an RBF support vector machine trained on Trevor's photos (`scripts/train-shapes.py`,
 * `shapes.json`, bundled here as a resource). Left out on a photo it never saw, it named 97–98% of noteheads.
 */
class ShapeCheck(json: String) {
    private class SvmPair(val a: Int, val b: Int, val rho: Double, val alpha: DoubleArray, val sv: IntArray)

    private val gamma: Double
    private val classes: List<Int>
    private val supportVectors: List<FloatArray>
    private val pairs: List<SvmPair>

    constructor(stream: InputStream) : this(stream.readBytes().toString(Charsets.UTF_8))

    init {
        val root: JsonObject = Json.parseToJsonElement(json).jsonObject
        gamma = root.getValue("gamma").jsonPrimitive.double
        classes = root.getValue("classes").jsonArray.map { it.jsonPrimitive.int }
        supportVectors = root.getValue("support_vectors").jsonArray.map { row ->
            val a = row.jsonArray
            FloatArray(a.size) { a[it].jsonPrimitive.float }
        }
        pairs = root.getValue("pairs").jsonArray.map { p ->
            val o = p.jsonObject
            val alpha: JsonArray = o.getValue("alpha").jsonArray
            val sv: JsonArray = o.getValue("sv").jsonArray
            SvmPair(o.getValue("a").jsonPrimitive.int, o.getValue("b").jsonPrimitive.int, o.getValue("rho").jsonPrimitive.double,
                DoubleArray(alpha.size) { alpha[it].jsonPrimitive.double }, IntArray(sv.size) { sv[it].jsonPrimitive.int })
        }
    }

    // MARK: Reading a shape

    /** The scale degree (0 = DO … 6 = TI) of a notehead's 32 × 32 picture. */
    fun degree(crop: ByteArray): Int? {
        if (crop.size != 32 * 32) return null
        val x = hog(crop)
        val kernel = DoubleArray(supportVectors.size) { k ->
            val sv = supportVectors[k]
            var d = 0f
            for (i in x.indices) { val t = sv[i] - x[i]; d += t * t }
            exp(-gamma * d.toDouble())
        }
        val votes = linkedMapOf<Int, Int>()
        for (p in pairs) {
            var sum = -p.rho
            for (j in p.alpha.indices) sum += p.alpha[j] * kernel[p.sv[j]]
            val winner = if (sum > 0) p.a else p.b
            votes[winner] = (votes[winner] ?: 0) + 1
        }
        val best = votes.values.maxOrNull() ?: 0
        return classes.firstOrNull { votes[it] == best }
    }

    companion object {
        val syllables = listOf("DO", "RE", "MI", "FA", "SOL", "LA", "TI")

        /**
         * How far across from where the reader put a note its notehead may be, in staff spaces.
         * The reader's point lands up to about 1.2 off (544's bass); on the answer key 1.5 fixed
         * one note more than 1 and 2 made two wrong moves (scripts/score-parts.py, Dec 3 2026).
         */
        const val reach = 1.5

        /** The copy bundled with the module (`shapes.json`). Without it the keys read are wrong far more often, so it must be there. */
        val bundled: ShapeCheck by lazy {
            checkNotNull(ShapeCheck::class.java.getResourceAsStream("/shapes.json")) { "shapes.json is not in this build" }.use { ShapeCheck(it) }
        }

        /**
         * Histograms of oriented gradients: 4 × 4 cells of 8 px, 9 unsigned bins (shared between
         * the two nearest), blocks of 2 × 2 cells, L2-Hys. As `hog` in scripts/train-shapes.py.
         */
        fun hog(crop: ByteArray): FloatArray {
            val lo = crop.minOf { it.u() }.toFloat()
            val hi = crop.maxOf { it.u() }.toFloat()
            val span = max(hi - lo, 1f)
            val c = FloatArray(crop.size) { (crop[it].u().toFloat() - lo) / span }
            val cells = FloatArray(4 * 4 * 9)
            val pi = Math.PI.toFloat()
            for (y in 0 until 32) {
                for (x in 0 until 32) {
                    val gx = if (x in 1..30) c[y * 32 + x + 1] - c[y * 32 + x - 1] else 0f
                    val gy = if (y in 1..30) c[(y + 1) * 32 + x] - c[(y - 1) * 32 + x] else 0f
                    val mag = sqrt(gx * gx + gy * gy)
                    var angle = atan2(gy, gx) * 180f / pi + 180f
                    angle %= 180f
                    val b = angle / 20f - 0.5f
                    val f = floor(b)
                    val w1 = b - f
                    val b0 = ((f.toInt() % 9) + 9) % 9
                    val b1 = (b0 + 1) % 9
                    val cell = ((y / 8) * 4 + x / 8) * 9
                    cells[cell + b0] += mag * (1 - w1)
                    cells[cell + b1] += mag * w1
                }
            }
            val out = FloatArray(9 * 36)
            var at = 0
            for (by in 0 until 3) {
                for (bx in 0 until 3) {
                    val v = FloatArray(36)
                    var n = 0
                    for (cy in by until by + 2) for (cx in bx until bx + 2) {
                        val from = ((cy * 4) + cx) * 9
                        for (k in 0 until 9) v[n++] = cells[from + k]
                    }
                    var sumSq = 0f
                    for (e in v) sumSq += e * e
                    var norm = sqrt(sumSq + 1e-6f)
                    for (k in v.indices) v[k] = min(v[k] / norm, 0.2f)
                    sumSq = 0f
                    for (e in v) sumSq += e * e
                    norm = sqrt(sumSq + 1e-6f)
                    for (k in v.indices) out[at++] = v[k] / norm
                }
            }
            return out
        }

        // MARK: Correcting notes

        /** The step (as `Melody.step(pitch)`) of a notehead: treble clef's bottom line is E4, bass clef's G2. */
        fun step(head: StaffImage.Notehead, bass: Boolean): Int {
            val bottomLine = if (bass) 18 else 30  // G2 or E4
            return bottomLine + head.position - 1
        }

        /** The tonic's letter (C D E F G A B = 0–6) of a major key with this many fifths. */
        fun tonic(fifths: Int): Int = Math.floorMod(fifths * 4, 7)

        private fun stepDegree(step: Int, tonic: Int): Int = ((step - tonic) % 7 + 7) % 7

        private fun chordGroups(symbols: List<StaffSymbol>): List<List<Int>> {
            val groups = mutableListOf<MutableList<Int>>()
            var joining = false
            for ((i, s) in symbols.withIndex()) {
                if (s.rhythm == "chord") { joining = true; continue }
                if (joining && groups.isNotEmpty()) groups.last().add(i) else groups.add(mutableListOf(i))
                joining = false
            }
            return groups
        }

        /** homr's "chord" token, joining the symbol after it to the one before. */
        private fun chordMark(like: StaffSymbol): StaffSymbol =
            like.copy(rhythm = "chord", pitch = ".", lift = ".", position = ".", slur = ".", articulation = ".", liftOdds = null)

        private fun pitchToken(s: Int): String {
            val letter = "CDEFGAB"[Math.floorMod(s, 7)]
            return "$letter${if (s >= 0) s / 7 else (s - 6) / 7}"
        }
    }

    /**
     * The keynote's letter (C D E F G A B = 0–6) the noteheads vote for: each head's shape is
     * its scale degree and its line or space its letter, so the two give the keynote. With
     * the share of heads that agree. `staves`: each staff and whether it's a separate bass staff.
     */
    class Keynote(val letter: Int, val share: Double, val heads: Int)

    fun keynote(staves: List<Pair<StaffImage, Boolean>>): Keynote? {
        val votes = IntArray(7)
        for ((staff, bassStaff) in staves) {
            for (head in staff.noteheads) {
                if (head.position !in -2..12) continue
                val d = degree(head.crop) ?: continue
                val letter = Math.floorMod(step(head, head.lower || bassStaff), 7)
                votes[Math.floorMod(letter - d, 7)] += 1
            }
        }
        val total = votes.sum()
        if (total == 0) return null
        val best = votes.indices.maxByOrNull { votes[it] } ?: return null
        return Keynote(best, votes[best].toDouble() / total, total)
    }

    /**
     * Moves the notes of one staff onto their noteheads where shape and staff position agree.
     * `bassStaff`: a separate staff in bass clef. Returns how many notes moved.
     *
     * A chord's notes on one side of the staff move together, the upper voice staying above
     * the lower: on 472 in the old book (Dec 8 2026) the reader put the first chord a third low,
     * E4 over B3 for G4 over D4, and the soprano alone took the nearest head with the right
     * shape, the alto's D4.
     */
    fun correct(notes: MutableList<Melody.Note>, staff: StaffImage, bassStaff: Boolean, fifths: Int): Int {
        if (staff.noteheads.isEmpty()) return 0
        val tonic = tonic(fifths)
        var moved = 0
        for (i in notes.indices) {
            if (notes[i].unpitched && pitch(notes[i], notes, staff, bassStaff, fifths, tonic)) moved += 1
        }
        // Each note: where the reader put it, and the noteheads across from it.
        class Seen(val written: Int, val steps: List<Int>, val here: List<StaffImage.Notehead>)
        val seen = linkedMapOf<Int, Seen>()
        val chords = linkedMapOf<String, MutableList<Int>>()
        for (i in notes.indices) {
            val n = notes[i]
            if (n.midi == null || n.unpitched) continue
            val written = n.step ?: continue
            val at = staff.pagePoint(n.x.toDouble(), n.y.toDouble()) ?: continue
            val bass = !n.isUpperStaff || bassStaff
            val here = staff.noteheads.filter { (it.lower || bassStaff) == bass && abs(it.page.x - at.x) < reach * it.unit }
            seen[i] = Seen(written, here.map { step(it, bass) }, here)
            chords.getOrPut("${n.start.double} $bass") { mutableListOf() }.add(i)
        }
        fun agrees(i: Int, k: Int): Boolean {
            val shape = degree(seen.getValue(i).here[k].crop) ?: return false
            return shape == stepDegree(seen.getValue(i).steps[k], tonic)
        }
        for (chord in chords.values) {
            // A notehead right where the reader put the note: nothing to do.
            val free = chord.filter { !seen.getValue(it).steps.contains(seen.getValue(it).written) }
                .sortedByDescending { seen.getValue(it).written }
            if (free.isEmpty() || free.size > 4) continue
            // The chord's noteheads, wherever across from it the reader put each of its notes
            // (152: the alto's C4 sat out of the alto's reach but in the soprano's), with the
            // shape that agrees with where they sit.
            val heads = mutableSetOf<Int>()
            for (i in chord) for (k in seen.getValue(i).steps.indices) if (agrees(i, k)) heads.add(seen.getValue(i).steps[k])
            val kept = chord.filter { !free.contains(it) }.map { seen.getValue(it).written }
            // Each free note stays or moves a step or two onto one of them. The best: most notes
            // on a head, then the least moved; never past another note of the chord, never onto
            // another note (152: the soprano's E♭4, its own head missed, would have taken the C4
            // the alto was read a step under; 472: E4 over B3, both a third low, is G4 over D4).
            val options: List<List<Int>> = free.map { i ->
                val w = seen.getValue(i).written
                listOf(w) + heads.filter { abs(it - w) <= 2 && !kept.contains(it) }.sorted()
            }
            var best: List<Int>? = null
            var bestOn = -1
            var bestDist = Int.MIN_VALUE
            fun search(k: Int, picked: List<Int>) {
                if (k == free.size) {
                    val on = free.zip(picked).count { (i, p) -> p != seen.getValue(i).written }
                    val dist = -free.zip(picked).sumOf { (i, p) -> abs(p - seen.getValue(i).written) }
                    if (on > bestOn || (on == bestOn && dist > bestDist)) { bestOn = on; bestDist = dist; best = picked }
                    return
                }
                val i = free[k]
                for (o in options[k]) {
                    val moving = o != seen.getValue(i).written
                    if (k > 0 && seen.getValue(free[k - 1]).written > seen.getValue(i).written && o > picked[k - 1]) continue
                    if (moving && (picked.contains(o) || kept.contains(o))) continue
                    if (moving && free.drop(k + 1).any { seen.getValue(it).written == o }) continue
                    if (!moving && free.zip(picked).any { (j, p) -> p == o && p != seen.getValue(j).written }) continue
                    search(k + 1, picked + o)
                }
            }
            search(0, emptyList())
            val target = linkedMapOf<Int, Int>()
            for ((i, p) in free.zip(best ?: emptyList())) target[i] = p
            for ((i, t) in target) {
                if (t == seen.getValue(i).written) continue
                notes[i].step = t
                notes[i].midi = Melody.midi(t, fifths)
                moved += 1
            }
        }
        return moved
    }

    /**
     * A rest homr read for a note: on a 387 phone scan the soprano's first note, a half-note
     * MI over the alto's, came out as an eighth rest, and the melody began on the alto's note
     * (Dec 7 2026). Where a rest shares its chord with a note of the other voice on its staff
     * (or half of a grand staff), and beside that note sits a notehead no note of the chord is
     * on, on the rest's side (above for the upper voice, below for the lower), whose shape
     * agrees with where it sits, the rest becomes that note, as long as its neighbour (if the
     * rest is no longer). Run on the symbols, before the timing, so the voice's next notes keep their place.
     */
    fun notesForRests(symbols: List<StaffSymbol>, staff: StaffImage, bassStaff: Boolean, fifths: Int): List<StaffSymbol> {
        if (staff.noteheads.isEmpty()) return symbols
        val tonic = tonic(fifths)
        val alters = Melody.keyAlters(fifths)
        val out = symbols.map { it.copy() }.toMutableList()
        for (group in chordGroups(symbols)) {
            for (r in group) {
                if (!symbols[r].rhythm.startsWith("rest")) continue
                val rest = symbols[r]
                val bass = bassStaff || rest.position.startsWith("lower")
                val half = group.filter { (bassStaff || symbols[it].position.startsWith("lower")) == bass }
                val partners = half.filter { symbols[it].rhythm.startsWith("note") && symbols[it].position != rest.position }
                val steps = half.mapNotNull { Melody.step(symbols[it].pitch) }
                // A rest longer than its neighbour is a voice falling silent for a while (on 1866
                // a half rest over the alto's eighths, with a notehead of the next chord nearby).
                val p = partners.firstOrNull() ?: continue
                val lowest = steps.minOrNull() ?: continue
                val highest = steps.maxOrNull() ?: continue
                val restLength = Melody.duration(rest.rhythm) ?: continue
                val noteLength = Melody.duration(symbols[p].rhythm) ?: continue
                if (noteLength < restLength) continue
                val at = staff.pagePoint(symbols[p].x.toDouble(), symbols[p].y.toDouble()) ?: continue
                val above = !rest.position.endsWith("2")
                // Beside the neighbour, or beside the rest itself (the reader can put a note of a
                // chord a couple of spaces off: `StaffReader.splitChord`'s rest sits with the chord).
                val own = staff.pagePoint(rest.x.toDouble(), rest.y.toDouble())
                val heads = staff.noteheads.filter { h ->
                    val s = step(h, bass)
                    val near = abs(h.page.x - at.x) < reach * h.unit || (own != null && abs(h.page.x - own.x) < reach * h.unit)
                    (h.lower || bassStaff) == bass && near && h.position in -2..12 && (if (above) s > highest else s < lowest)
                }
                val target = if (above) highest else lowest
                val head = heads.minByOrNull { abs(step(it, bass) - target) } ?: continue
                val shape = degree(head.crop) ?: continue
                val s = step(head, bass)
                if (shape != stepDegree(s, tonic)) continue
                val letter = "CDEFGAB"[Math.floorMod(s, 7)]
                out[r].rhythm = symbols[p].rhythm
                out[r].pitch = "$letter${if (s >= 0) s / 7 else (s - 6) / 7}"
                out[r].lift = alters[letter]?.let { if (it < 0) "b" else "#" } ?: "N"
                out[r].x = symbols[p].x
                out[r].liftOdds = null
            }
        }
        return out
    }

    /**
     * Notes homr skipped where the page reader found their noteheads, in the dotted-header
     * book's tight first bars (Dec 10 2026), only where each head's shape agrees with where it
     * sits in the key:
     * - the soprano over a lone note on the treble half: on 250 homr read the first chord's
     *   E4 and missed the C5 above it on the same stem, so the melody began on the alto;
     * - a whole first chord between the clef and homr's first note: on 243 and 425 it took the
     *   pickup, set close to the time signature, for part of it, and the melody began a note
     *   late (476: its pickup half note, the soprano's DO on E flat touching the alto's LA). The
     *   chord goes in as a half note if its top head is hollow, else a quarter; every
     *   voice moves along with it, so the parts stay together.
     * Run on the symbols, before the timing (with `notesForRests`).
     */
    fun notesForMissedHeads(symbols: List<StaffSymbol>, staff: StaffImage, bassStaff: Boolean, fifths: Int): List<StaffSymbol> {
        if (staff.noteheads.isEmpty() || bassStaff) return symbols
        val tonic = tonic(fifths)
        val alters = Melody.keyAlters(fifths)
        fun agrees(h: StaffImage.Notehead): Boolean {
            if (h.position !in -2..12) return false
            val shape = degree(h.crop) ?: return false
            return shape == stepDegree(step(h, h.lower), tonic)
        }
        fun note(h: StaffImage.Notehead, like: StaffSymbol, rhythm: String, position: String): StaffSymbol {
            val s = step(h, h.lower)
            val letter = "CDEFGAB"[Math.floorMod(s, 7)]
            val n = like.copy(
                rhythm = rhythm,
                pitch = "$letter${if (s >= 0) s / 7 else (s - 6) / 7}",
                lift = alters[letter]?.let { if (it < 0) "b" else "#" } ?: "N",
                position = position, liftOdds = null, articulation = "_", slur = "_",
            )
            // Where the head is, so the later checks (`correct`) look at it, not at `like`'s.
            staff.staffPoint(h.page)?.let { n.x = it.x.toFloat(); n.y = it.y.toFloat() }
            return n
        }
        val groups = chordGroups(symbols)
        fun isNote(i: Int) = symbols[i].rhythm.startsWith("note")
        fun upper(i: Int) = symbols[i].position.startsWith("upper")
        class Added(val after: Int, val symbol: StaffSymbol)
        val added = mutableListOf<Added>()

        // The same where homr put the lone note on a line or space with no head (the 2130 photo's D4 read as B3, its A4
        // missed), or the page reader missed the lone note's head (1866's G4 under an E5 with a stem of its own): the top
        // one of the heads right there, if every one agrees with its shape, its stem goes up, and it is too far above
        // the note to be the note itself misplaced. With whether it has a stem of its own.
        fun sopranoOverMisplaced(at: Point, s0: Int): Pair<StaffImage.Notehead, Boolean>? {
            val column = staff.noteheads.filter { !it.lower && it.position in -2..12 && abs(it.page.x - at.x) < it.unit }
                .sortedBy { it.position }
            val top = column.lastOrNull() ?: return null
            if (column.size > 2 || top.stem != 1 || !column.all { agrees(it) } || step(top, false) !in (s0 + 4)..(s0 + 9)) return null
            // With two heads the lower one is the note's own: a third or more under the top one.
            if (column.size == 2 && (top.position - column[0].position < 2 || abs(step(column[0], false) - s0) > 2)) return null
            return top to (column.size == 1 || column[0].stem == -1)
        }

        // A soprano as long as the note under it; on a stem of its own it can be held while the
        // alto moves (1866's quarters over the alto's eighths): the ink's length, if longer.
        fun soprano(head: StaffImage.Notehead, over: StaffSymbol, ownStem: Boolean): StaffSymbol {
            var rhythm = over.rhythm
            val ink = head.inkLength
            val read = Melody.duration(rhythm)
            if (ownStem && ink != null && read != null && ink > read) rhythm = StaffReader.inkRhythms[ink] ?: rhythm
            return note(head, over, rhythm, "upper")
        }

        // The soprano over a lone treble note, on its stem (within 0.7 of a space across), a
        // third to a tenth above it.
        for (group in groups) {
            val treble = group.filter { isNote(it) && upper(it) }
            if (treble.size != 1) continue
            val i = treble[0]
            val s0 = Melody.step(symbols[i].pitch) ?: continue
            val at = staff.pagePoint(symbols[i].x.toDouble(), symbols[i].y.toDouble()) ?: continue
            // The note's own head (homr's place can be a space off: 250's E4), then the heads on its stem.
            val own = staff.noteheads.filter { !it.lower && step(it, false) == s0 && abs(it.page.x - at.x) < reach * it.unit }
                .minByOrNull { abs(it.page.x - at.x) }
            if (own == null) {
                sopranoOverMisplaced(at, s0)?.let { (head, ownStem) -> added.add(Added(group.last(), soprano(head, symbols[i], ownStem))) }
                continue
            }
            val above = staff.noteheads.filter { h ->
                !h.lower && abs(h.page.x - own.page.x) < 0.5 * h.unit && step(h, false) in (s0 + 2)..(s0 + 9) &&
                    // Not the beam's end at the top of the note's own stem (439's "devo-", an A flat an octave up):
                    // a head on a stem going up has that stem above it, not below.
                    !(own.stem == 1 && h.stem == -1)
            }
            val head = above.minByOrNull { step(it, false) } ?: continue
            if (!agrees(head)) continue
            added.add(Added(group.last(), soprano(head, symbols[i], own.stem == -1)))
        }

        fun withAdded(base: List<StaffSymbol>): MutableList<StaffSymbol> {
            val out = base.toMutableList()
            // Each added soprano, from the back so the indices hold.
            for (a in added.sortedByDescending { it.after }) out.addAll(a.after + 1, listOf(chordMark(a.symbol), a.symbol))
            return out
        }

        // A first chord homr skipped: heads more than a space past the clef and before its first
        // note, closest to that note, a head on each half of a grand staff, all agreeing.
        val clef = symbols.firstOrNull { it.rhythm.startsWith("clef") }
        val firstGroup = groups.firstOrNull { g -> g.any { isNote(it) } }
        val clefAt = clef?.let { staff.pagePoint(it.x.toDouble(), it.y.toDouble()) }
        if (clef != null && firstGroup != null && clefAt != null) {
            // From its treble notes: homr can put a bass note of the chord far off (425's, before
            // the time signature).
            val treble = firstGroup.filter { isNote(it) && upper(it) }
            val firstX = (if (treble.isEmpty()) firstGroup.filter { isNote(it) } else treble)
                .mapNotNull { staff.pagePoint(symbols[it].x.toDouble(), symbols[it].y.toDouble())?.x }.minOrNull()
            if (firstX != null) {
                val before = staff.noteheads.filter { h ->
                    h.page.x > clefAt.x + 2 * h.unit && h.page.x < firstX - 1.2 * h.unit && h.position in -2..12
                }
                val last = before.maxByOrNull { it.page.x }
                if (last != null) {
                    val chord = before.filter { abs(it.page.x - last.page.x) < 0.7 * it.unit }
                    val top = chord.filter { !it.lower }.maxByOrNull { step(it, false) }
                    // Both halves of a grand staff; on a staff of its own, soprano and alto (477 in
                    // the dotted-header book: one stray head over its fourth line's first note).
                    val complete = if (staff.isGrandStaff) chord.any { it.lower } else chord.size >= 2
                    // The top head (the melody's first note) agrees, and every other one, or all
                    // but one of three or more: a hollow head cut by ledger lines can read as
                    // another shape (476's pickup: the alto's hollow LA square on middle C).
                    val disagree = chord.count { !agrees(it) }
                    // The top head's stem goes up, as a soprano's does: the key signature's last sharp
                    // (the 2059 photo, an A5) and a flat (1874's E5) passed for heads, with none.
                    if (top != null && complete && top.stem == 1 && agrees(top) && (disagree == 0 || (disagree == 1 && chord.size >= 3))) {
                        val rhythm = if (top.looksHollow) "note_2" else "note_4"
                        val like = symbols[firstGroup.first { isNote(it) }]
                        val heads = chord.sortedWith(
                            compareByDescending<StaffImage.Notehead> { if (it.lower) 0 else 1 }.thenByDescending { step(it, it.lower) })
                        val notes = heads.map { note(it, like, rhythm, if (it.lower) "lower" else "upper") }
                        val out = withAdded(symbols)
                        val chordSymbols = mutableListOf<StaffSymbol>()
                        for ((k, n) in notes.withIndex()) {
                            if (k > 0) chordSymbols.add(chordMark(n))
                            chordSymbols.add(n)
                        }
                        out.addAll(firstGroup.first(), chordSymbols)
                        return out
                    }
                }
            }
        }
        return withAdded(symbols)
    }

    /**
     * A note homr gave a rhythm but no pitch (544's tenor sixteenths above the bass): it takes
     * the notehead nearest where the reader looked, among those across from it that no other
     * note of its chord sits on, if that notehead's shape agrees with where it sits. Left
     * unpitched, the part splitter gives its part the other chord note's pitch.
     */
    private fun pitch(note: Melody.Note, notes: List<Melody.Note>, staff: StaffImage, bassStaff: Boolean, fifths: Int, tonic: Int): Boolean {
        if (!note.y.isFinite()) return false
        val at = staff.pagePoint(note.x.toDouble(), note.y.toDouble()) ?: return false
        val bass = !note.isUpperStaff || bassStaff
        val taken = mutableSetOf<Int>()
        for (other in notes) {
            if (other.start == note.start && !other.unpitched && (!other.isUpperStaff || bassStaff) == bass) other.step?.let { taken.add(it) }
        }
        val here = staff.noteheads.filter {
            (it.lower || bassStaff) == bass && abs(it.page.x - at.x) < reach * it.unit && !taken.contains(step(it, bass))
        }
        val head = here.minByOrNull { abs(it.page.y - at.y) } ?: return false
        if (abs(head.page.y - at.y) >= 2 * head.unit) return false
        val shape = degree(head.crop) ?: return false
        val s = step(head, bass)
        if (shape != stepDegree(s, tonic)) return false
        note.step = s
        note.midi = Melody.midi(s, fifths)
        note.unpitched = false
        return true
    }
}
