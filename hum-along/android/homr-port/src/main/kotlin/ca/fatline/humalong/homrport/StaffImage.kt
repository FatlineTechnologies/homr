// SPDX-License-Identifier: AGPL-3.0-only
// Ported from homr 0.7.1 (https://github.com/liebharc/homr) and changed by Fatline, 2026.
// Under the AGPL-3.0 with homr's app permission, unlike the app's own code: see LICENSE beside this module's build file.
package ca.fatline.humalong.homrport

/** An unsigned byte as an Int. */
internal fun Byte.u(): Int = toInt() and 0xFF

/**
 * One staff, straightened and cropped, ready for the note reader: exactly what homr's
 * `prepare_staff_image` hands its transformer. The page reader makes these from a
 * photo; `StaffReader` reads the notes off them.
 */
data class StaffImage(
    /** 256 rows × 1280 columns of grayscale, row-major (0 = black, 255 = white). */
    val pixels: ByteArray,
    /** System (treble + bass pair in a hymn) and staff number, both counted top to bottom. */
    val system: Int,
    val index: Int,
    /** Index of this staff within its system (0 = top). */
    val staffInSystem: Int,
    val isGrandStaff: Boolean,
    /**
     * Where the staff image sits on the photo the reader was given: a coarse grid of photo
     * points. `grid[r][c]` is the photo point of staff-image point
     * (c × width / (columns − 1), r × height / (rows − 1)). Interpolate between them.
     */
    val grid: List<List<Point>>,
    val noteheads: List<Notehead> = emptyList(),
) {
    /**
     * A notehead the page reader found on this staff, for the shape check (`ShapeCheck`).
     */
    class Notehead(
        /** Centre and staff line spacing, in photo points (as `grid`). */
        val page: Point,
        val unit: Double,
        /** On the bass half of a grand staff. */
        val lower: Boolean,
        /** Staff position: 1 = bottom line, 2 = the space above it, ... */
        val position: Int,
        /** 32 × 32 grayscale picture of it, row-major. */
        val crop: ByteArray,
        /**
         * Its length from the ink (the page reader's find_noteheads), for the rhythm check (`StaffReader.fitBarsByInk`):
         * a stem up (1), down (-1) or none (0); the flags or beams on that stem; a dot after it.
         */
        val stem: Int = 0,
        val flags: Int = 0,
        val dotted: Boolean = false,
    ) {
        /**
         * Its length from the ink, in whole notes: hollow without a stem a whole note, with one a half; filled with a
         * stem a quarter, halved for each flag or beam; half again with a dot. Null for a filled head without a stem
         * (a head that isn't one, or a stem missed).
         */
        val inkLength: Rational?
            get() {
                val d = when {
                    looksHollow -> if (stem == 0) Rational(1) else Rational(1, 2)
                    stem == 0 || flags !in 0..2 -> return null
                    else -> Rational(1, 4 shl flags)
                }
                return if (dotted) d * Rational(3, 2) else d
            }

        /**
         * Light inside (a half or whole note): the mean of four patches around the middle,
         * above and below where a staff line through it would run, on the picture's own scale.
         * On Trevor's photos 97% of half and whole notes are over 0.4, but so are 8% of filled
         * ones (FA's flag fills half its box; lyrics found as noteheads), so this only settles
         * which note of a short bar was misread (`StaffReader.fitShortBars`).
         */
        val looksHollow: Boolean by lazy(LazyThreadSafetyMode.NONE) { hollow() }

        private fun hollow(): Boolean {
            if (crop.size != 32 * 32) return false
            val lo = crop.minOf { it.u() }
            val hi = crop.maxOf { it.u() }
            var sum = 0
            for (r in intArrayOf(10, 11, 12, 13, 18, 19, 20, 21)) {
                for (c in intArrayOf(11, 12, 13, 14, 17, 18, 19, 20)) sum += crop[r * 32 + c].u() - lo
            }
            return sum.toDouble() / 64 / maxOf(hi - lo, 1).toDouble() > 0.4
        }
    }

    /**
     * The staff-image point of a photo point: `pagePoint` turned round (Newton's method).
     * Null off the grid.
     */
    fun staffPoint(page: Point): Point? {
        // From the nearest grid point: the grid steps over a grand staff's words. Short of the edge: the slope is measured a pixel on.
        var x = WIDTH / 2.0
        var y = HEIGHT / 2.0
        var near = Double.POSITIVE_INFINITY
        for ((r, row) in grid.withIndex()) {
            for ((c, p) in row.withIndex()) {
                val d = Math.hypot(p.x - page.x, p.y - page.y)
                if (d < near) {
                    near = d
                    x = minOf((c * WIDTH).toDouble() / maxOf(row.size - 1, 1), WIDTH - 1.0)
                    y = minOf((r * HEIGHT).toDouble() / maxOf(grid.size - 1, 1), HEIGHT - 1.0)
                }
            }
        }
        for (iteration in 0 until 20) {
            val p = pagePoint(x, y) ?: return null
            val px = pagePoint(x + 1, y) ?: return null
            val py = pagePoint(x, y + 1) ?: return null
            val a = px.x - p.x
            val b = py.x - p.x
            val c = px.y - p.y
            val d = py.y - p.y
            val det = a * d - b * c
            if (Math.abs(det) <= 1e-9) return null
            val ex = page.x - p.x
            val ey = page.y - p.y
            x += (d * ex - b * ey) / det
            y += (a * ey - c * ex) / det
            if (Math.abs(ex) < 0.05 && Math.abs(ey) < 0.05) break
        }
        if (x !in -64.0..(WIDTH + 64.0) || y !in -64.0..(HEIGHT + 64.0)) return null
        return Point(x, y)
    }

    /** The photo point of a staff-image point, by bilinear interpolation on `grid`. */
    fun pagePoint(x: Double, y: Double): Point? {
        val rows = grid.size
        val cols = grid.firstOrNull()?.size ?: 0
        if (rows < 2 || cols < 2) return null
        val gx = minOf(maxOf(x / WIDTH * (cols - 1), 0.0), (cols - 1).toDouble())
        val gy = minOf(maxOf(y / HEIGHT * (rows - 1), 0.0), (rows - 1).toDouble())
        val c0 = minOf(gx.toInt(), cols - 2)
        val r0 = minOf(gy.toInt(), rows - 2)
        val fx = gx - c0
        val fy = gy - r0
        fun lerp(a: Point, b: Point, t: Double) = Point(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t)
        val top = lerp(grid[r0][c0], grid[r0][c0 + 1], fx)
        val bottom = lerp(grid[r0 + 1][c0], grid[r0 + 1][c0 + 1], fx)
        return lerp(top, bottom, fy)
    }

    companion object {
        const val WIDTH = 1280
        const val HEIGHT = 256
    }
}
