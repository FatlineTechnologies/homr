import Foundation

/// One staff, straightened and cropped, ready for the note reader: exactly what homr's
/// `prepare_staff_image` hands its transformer. The page reader (`Reader/`) makes these from a
/// photo; `StaffReader` reads the notes off them.
struct StaffImage {
    static let width = 1280
    static let height = 256

    /// 256 rows × 1280 columns of grayscale, row-major (0 = black, 255 = white).
    var pixels: [UInt8]
    /// System (treble + bass pair in a hymn) and staff number, both counted top to bottom.
    var system: Int
    var index: Int
    /// Index of this staff within its system (0 = top).
    var staffInSystem: Int
    var isGrandStaff: Bool

    /// Where the staff image sits on the photo the reader was given: a coarse grid of photo
    /// points. `grid[r][c]` is the photo point of staff-image point
    /// (c × width / (columns − 1), r × height / (rows − 1)). Interpolate between them.
    var grid: [[CGPoint]]

    /// A notehead the page reader found on this staff (Reader/homr/reader.cpp find_noteheads),
    /// for the shape check (`ShapeCheck`).
    struct Notehead {
        /// Centre and staff line spacing, in photo points (as `grid`).
        var page: CGPoint
        var unit: Double
        /// On the bass half of a grand staff.
        var lower: Bool
        /// Staff position: 1 = bottom line, 2 = the space above it, ...
        var position: Int
        /// 32 × 32 grayscale picture of it, row-major.
        var crop: [UInt8]
        /// Its length from the ink (the page reader's find_noteheads), for the rhythm check
        /// (`StaffReader.fitBarsByInk`): a stem up (1), down (-1) or none (0); the flags or
        /// beams on that stem; a dot after it.
        var stem = 0
        var flags = 0
        var dotted = false

        /// Its length from the ink, in whole notes: hollow without a stem a whole note, with one
        /// a half; filled with a stem a quarter, halved for each flag or beam; half again with a
        /// dot. Nil for a filled head without a stem (a head that isn't one, or a stem missed).
        var inkLength: Rational? {
            var d: Rational
            if looksHollow { d = stem == 0 ? Rational(1) : Rational(1, 2) }
            else {
                guard stem != 0, (0...2).contains(flags) else { return nil }
                d = Rational(1, 4 << flags)
            }
            return dotted ? d * Rational(3, 2) : d
        }

        /// Light inside (a half or whole note): the mean of four patches around the middle,
        /// above and below where a staff line through it would run, on the picture's own scale.
        /// On Trevor's photos 97% of half and whole notes are over 0.4, but so are 8% of filled
        /// ones (FA's flag fills half its box; lyrics found as noteheads), so this only settles
        /// which note of a short bar was misread (`StaffReader.fitShortBars`).
        var looksHollow: Bool {
            guard crop.count == 32 * 32, let lo = crop.min(), let hi = crop.max() else { return false }
            var sum = 0
            for r in [10, 11, 12, 13, 18, 19, 20, 21] {
                for c in [11, 12, 13, 14, 17, 18, 19, 20] { sum += Int(crop[r * 32 + c]) - Int(lo) }
            }
            return Double(sum) / 64 / Double(max(Int(hi) - Int(lo), 1)) > 0.4
        }
    }
    var noteheads: [Notehead] = []

    /// `pixels` with the noteheads drawn round (Reader/homr/reader.cpp), for shape notes: see
    /// `StaffReader.symbols`.
    var roundPixels: [UInt8]? = nil

    /// The staff-image point of a photo point: `pagePoint` turned round (Newton's method). Nil off the grid.
    func staffPoint(page: CGPoint) -> CGPoint? {
        // From the nearest grid point: the grid steps over a grand staff's words. Short of the edge: the slope is measured a pixel on.
        var x = Double(Self.width) / 2, y = Double(Self.height) / 2, near = Double.infinity
        for (r, row) in grid.enumerated() {
            for (c, p) in row.enumerated() {
                let d = hypot(p.x - page.x, p.y - page.y)
                if d < near { near = d; x = min(Double(c * Self.width) / Double(max(row.count - 1, 1)), Double(Self.width - 1)); y = min(Double(r * Self.height) / Double(max(grid.count - 1, 1)), Double(Self.height - 1)) }
            }
        }
        for _ in 0..<20 {
            guard let p = pagePoint(x: x, y: y), let px = pagePoint(x: x + 1, y: y), let py = pagePoint(x: x, y: y + 1) else { return nil }
            let a = px.x - p.x, b = py.x - p.x, c = px.y - p.y, d = py.y - p.y
            let det = a * d - b * c
            guard abs(det) > 1e-9 else { return nil }
            let ex = page.x - p.x, ey = page.y - p.y
            x += (d * ex - b * ey) / det
            y += (a * ey - c * ex) / det
            if abs(ex) < 0.05 && abs(ey) < 0.05 { break }
        }
        guard (-64...Double(Self.width) + 64).contains(x), (-64...Double(Self.height) + 64).contains(y) else { return nil }
        return CGPoint(x: x, y: y)
    }

    /// The photo point of a staff-image point, by bilinear interpolation on `grid`.
    func pagePoint(x: Double, y: Double) -> CGPoint? {
        let rows = grid.count, cols = grid.first?.count ?? 0
        guard rows >= 2, cols >= 2 else { return nil }
        let gx = min(max(x / Double(Self.width) * Double(cols - 1), 0), Double(cols - 1))
        let gy = min(max(y / Double(Self.height) * Double(rows - 1), 0), Double(rows - 1))
        let c0 = min(Int(gx), cols - 2), r0 = min(Int(gy), rows - 2)
        let fx = gx - Double(c0), fy = gy - Double(r0)
        func lerp(_ a: CGPoint, _ b: CGPoint, _ t: Double) -> CGPoint {
            CGPoint(x: a.x + (b.x - a.x) * t, y: a.y + (b.y - a.y) * t)
        }
        let top = lerp(grid[r0][c0], grid[r0][c0 + 1], fx)
        let bottom = lerp(grid[r0 + 1][c0], grid[r0 + 1][c0 + 1], fx)
        return lerp(top, bottom, fy)
    }
}
