import Foundation

/// The shape check: Hymns for Worship prints seven-shape notes, so every notehead's shape
/// tells its scale degree (DO a triangle, RE a half-moon, MI a diamond, FA a flag, SOL round,
/// LA square, TI a cone). homr's note reader was trained on round notes and now and then puts
/// a note a step off (it reads the triangle DO a step low most of all). Where a note's notehead
/// sits a step or two from where the reader put it, and the notehead's shape agrees with where
/// it sits, the note moves there.
///
/// Noteheads come from the page reader (`StaffImage.noteheads`); the classifier is HOG features
/// and an RBF support vector machine trained on Trevor's photos (`scripts/train-shapes.py`,
/// App/Shapes/shapes.json). Left out on a photo it never saw, it named 97–98% of noteheads.
struct ShapeCheck {
    static let syllables = ["DO", "RE", "MI", "FA", "SOL", "LA", "TI"]
    /// How far across from where the reader put a note its notehead may be, in staff spaces.
    /// The reader's point lands up to about 1.2 off (544's bass); on the answer key 1.5 fixed
    /// one note more than 1 and 2 made two wrong moves (scripts/score-parts.py, Dec 3 2026).
    static let reach = 1.5

    private struct File: Decodable {
        struct Pair: Decodable { var a: Int, b: Int, rho: Double, alpha: [Double], sv: [Int] }
        var gamma: Double
        var classes: [Int]
        var support_vectors: [[Float]]
        var pairs: [Pair]
    }
    private let file: File

    init(contentsOf url: URL) throws {
        file = try JSONDecoder().decode(File.self, from: Data(contentsOf: url))
    }

    /// The copy in the app, if it's there.
    static let bundled: ShapeCheck? = Bundle.main.url(forResource: "shapes", withExtension: "json")
        .flatMap { try? ShapeCheck(contentsOf: $0) }

    // MARK: Reading a shape

    /// The scale degree (0 = DO … 6 = TI) of a notehead's 32 × 32 picture.
    func degree(_ crop: [UInt8]) -> Int? {
        guard crop.count == 32 * 32 else { return nil }
        let x = Self.hog(crop)
        let kernel = file.support_vectors.map { sv -> Double in
            var d: Float = 0
            for i in 0..<x.count { let t = sv[i] - x[i]; d += t * t }
            return exp(-file.gamma * Double(d))
        }
        var votes: [Int: Int] = [:]
        for p in file.pairs {
            var sum = -p.rho
            for (a, i) in zip(p.alpha, p.sv) { sum += a * kernel[i] }
            votes[sum > 0 ? p.a : p.b, default: 0] += 1
        }
        let best = votes.values.max() ?? 0
        return file.classes.first { votes[$0] == best }
    }

    /// Histograms of oriented gradients: 4 × 4 cells of 8 px, 9 unsigned bins (shared between
    /// the two nearest), blocks of 2 × 2 cells, L2-Hys. As `hog` in scripts/train-shapes.py.
    static func hog(_ crop: [UInt8]) -> [Float] {
        let lo = Float(crop.min()!), hi = Float(crop.max()!), span = max(hi - lo, 1)
        let c = crop.map { (Float($0) - lo) / span }
        var cells = [Float](repeating: 0, count: 4 * 4 * 9)
        for y in 0..<32 {
            for x in 0..<32 {
                let gx: Float = x > 0 && x < 31 ? c[y * 32 + x + 1] - c[y * 32 + x - 1] : 0
                let gy: Float = y > 0 && y < 31 ? c[(y + 1) * 32 + x] - c[(y - 1) * 32 + x] : 0
                let mag = (gx * gx + gy * gy).squareRoot()
                var angle = atan2(gy, gx) * 180 / .pi + 180
                angle = angle.truncatingRemainder(dividingBy: 180)
                let b = angle / 20 - 0.5, f = b.rounded(.down), w1 = b - f
                let b0 = ((Int(f) % 9) + 9) % 9, b1 = (b0 + 1) % 9
                let cell = ((y / 8) * 4 + x / 8) * 9
                cells[cell + b0] += mag * (1 - w1)
                cells[cell + b1] += mag * w1
            }
        }
        var out: [Float] = []
        for by in 0..<3 {
            for bx in 0..<3 {
                var v: [Float] = []
                for cy in by..<by + 2 { for cx in bx..<bx + 2 { v += cells[((cy * 4) + cx) * 9 ..< ((cy * 4) + cx) * 9 + 9] } }
                var n = (v.reduce(0) { $0 + $1 * $1 } + 1e-6).squareRoot()
                v = v.map { min($0 / n, 0.2) }
                n = (v.reduce(0) { $0 + $1 * $1 } + 1e-6).squareRoot()
                out += v.map { $0 / n }
            }
        }
        return out
    }

    // MARK: Correcting notes

    /// The step (as `Melody.step(pitch:)`) of a notehead: treble clef's bottom line is E4,
    /// bass clef's G2.
    static func step(_ head: StaffImage.Notehead, bass: Bool) -> Int {
        let bottomLine = bass ? 18 : 30  // G2 or E4
        return bottomLine + head.position - 1
    }

    /// The keynote's letter (C D E F G A B = 0–6) the noteheads vote for: each head's shape is
    /// its scale degree and its line or space its letter, so the two give the keynote. With
    /// the share of heads that agree. `staves`: each staff and whether it's a separate bass staff.
    func keynote(_ staves: [(staff: StaffImage, bassStaff: Bool)]) -> (letter: Int, share: Double, heads: Int)? {
        var votes = [Int](repeating: 0, count: 7)
        for (staff, bassStaff) in staves {
            for head in staff.noteheads where (-2...12).contains(head.position) {
                guard let d = degree(head.crop) else { continue }
                let letter = ((Self.step(head, bass: head.lower || bassStaff) % 7) + 7) % 7
                votes[((letter - d) % 7 + 7) % 7] += 1
            }
        }
        let total = votes.reduce(0, +)
        guard total > 0, let best = votes.indices.max(by: { votes[$0] < votes[$1] }) else { return nil }
        return (best, Double(votes[best]) / Double(total), total)
    }

    /// The staffs with each hollow head that has another place (`Notehead.other`) put there, where its
    /// shape agrees with that place in the key and not with the one it has: held notes read a step off
    /// (542's and 465's LA square over the alto's flag, Dec 27 2026).
    func settled(_ staves: [StaffImage], fifths: Int) -> [StaffImage] {
        let tonic = Self.tonic(fifths: fifths)
        return staves.map { staff in
            guard staff.noteheads.contains(where: { $0.other != 0 }) else { return staff }
            let bass = !staff.isGrandStaff && staff.staffInSystem > 0
            var staff = staff
            for i in staff.noteheads.indices where staff.noteheads[i].other != 0 {
                let head = staff.noteheads[i]
                var moved = head
                let by = head.other.signum()
                moved.position += by
                moved.crop = head.otherCrop
                moved.page.y -= Double(by) * head.unit / 2
                func agrees(_ h: StaffImage.Notehead) -> Bool {
                    degree(h.crop) == ((Self.step(h, bass: h.lower || bass) - tonic) % 7 + 7) % 7
                }
                guard !agrees(head), agrees(moved) else { continue }
                // Moved away from a head a step behind it, which has to be right where it is.
                if abs(head.other) == 2 {
                    guard let behind = staff.noteheads.first(where: { $0.lower == head.lower && $0.position == head.position - by
                        && abs($0.page.x - head.page.x) < 0.4 * head.unit }), agrees(behind) else { continue }
                }
                staff.noteheads[i] = moved
            }
            return staff
        }
    }

    /// The tonic's letter (C D E F G A B = 0–6) of a major key with this many fifths.
    static func tonic(fifths: Int) -> Int { ((fifths * 4) % 7 + 7) % 7 }

    /// How well a reading of a treble staff (or a grand staff's upper half) agrees with the tune as
    /// printed, 0 to 1. Printed: the top notehead of each column, of those whose shape agrees with
    /// where they sit (`keynote`: DO's letter, C = 0). Read: the top note of each chord. A pair on
    /// one step, across from each other, counts; two thirds for the pitch and a third for the
    /// length, where the ink tells it. `first`: 2 with the first note on the first printed head, 1
    /// off it, 0 read without a pitch. `begins`: how far
    /// across that first note is, in staff spaces. Nil with too few noteheads to go by.
    func agreement(_ symbols: [StaffSymbol], on staff: StaffImage, keynote: Int) -> (share: Double, first: Int, begins: Double)? {
        struct Mark { var x: Double, step: Int?, length: Rational? }
        var printed: [Mark] = []
        let sure = staff.noteheads.filter { h in
            guard !h.lower, (-2...12).contains(h.position), let d = degree(h.crop) else { return false }
            return d == ((Self.step(h, bass: false) - keynote) % 7 + 7) % 7
        }
        guard let unit = sure.first?.unit else { return nil }
        for h in sure.sorted(by: { $0.page.x < $1.page.x }) {
            // Not the soprano's and alto's heads side by side: the limits this is held against (`StaffReader.agrees`) were set
            // while most went unfound. Counted, they kept the worse reading of a line (1961's second, the melody's held B flat
            // lost: Jan 1 2027).
            func pair(_ a: StaffImage.Notehead, _ b: StaffImage.Notehead) -> Bool {
                a.second == 2 && a.stem == 1 && !b.lower && b.stem == -1 && b.position == a.position - 1 && (0..<1.6 * unit).contains(b.page.x - a.page.x)
            }
            if staff.noteheads.contains(where: { pair($0, h) || (!$0.lower && pair(h, $0)) }) { continue }
            let m = Mark(x: h.page.x, step: Self.step(h, bass: false), length: h.inkLength)
            if let last = printed.last, m.x - last.x < 0.8 * unit {
                if m.step! > last.step! { printed[printed.count - 1] = m }
            } else { printed.append(m) }
        }
        guard printed.count >= 4 else { return nil }
        var tune: [Mark] = []
        var joining = false
        for s in symbols {
            if s.rhythm == "chord" { joining = true; continue }
            defer { joining = false }
            guard s.rhythm.hasPrefix("note"), !s.position.hasPrefix("lower"),
                  let at = staff.pagePoint(x: Double(s.x), y: Double(s.y)) else { continue }
            // A note read without a pitch counts too, as one that agrees with nothing,
            // and over its chord: it may be the melody's (92's first, Dec 22 2026).
            let m = Mark(x: at.x, step: Melody.step(pitch: s.pitch), length: Melody.duration(of: s.rhythm))
            if joining, let last = tune.last, abs(m.x - last.x) < 2 * unit {
                if m.step ?? .max > last.step ?? .max { tune[tune.count - 1] = m }
            } else { tune.append(m) }
        }
        func pair(_ t: Mark, _ p: Mark) -> Double {
            guard t.step == p.step, abs(t.x - p.x) < Self.reach * unit else { return 0 }
            return p.length == nil || p.length == t.length ? 1 : 2.0 / 3
        }
        // The best pairing in order, as for the longest common run.
        var best = [Double](repeating: 0, count: printed.count + 1)
        for t in tune {
            var diagonal = 0.0
            for (j, p) in printed.enumerated() {
                let above = best[j + 1]
                best[j + 1] = max(above, best[j], diagonal + pair(t, p))
                diagonal = above
            }
        }
        return (2 * best[printed.count] / Double(tune.count + printed.count), tune.first.map { $0.step == nil ? 0 : pair($0, printed[0]) > 0 ? 2 : 1 } ?? 0,
                tune.first.map { $0.x / unit } ?? .infinity)
    }

    /// Moves the notes of one staff onto their noteheads where shape and staff position agree.
    /// `bassStaff`: a separate staff in bass clef. Returns how many notes moved.
    ///
    /// A chord's notes on one side of the staff move together, the upper voice staying above
    /// the lower: on 472 in the old book (Dec 8 2026) the reader put the first chord a third low,
    /// E4 over B3 for G4 over D4, and the soprano alone took the nearest head with the right
    /// shape, the alto's D4.
    @discardableResult
    func correct(_ notes: inout [Melody.Note], on staff: StaffImage, bassStaff: Bool, fifths: Int) -> Int {
        guard !staff.noteheads.isEmpty else { return 0 }
        let tonic = Self.tonic(fifths: fifths)
        var moved = 0
        for i in notes.indices where notes[i].unpitched {
            if pitch(&notes[i], among: notes, on: staff, bassStaff: bassStaff, fifths: fifths, tonic: tonic) { moved += 1 }
        }
        // Each note: where the reader put it, and the noteheads across from it.
        struct Seen { var written: Int, steps: [Int], here: [StaffImage.Notehead] }
        var seen: [Int: Seen] = [:]
        var chords: [String: [Int]] = [:]
        for i in notes.indices {
            guard notes[i].midi != nil, !notes[i].unpitched, let written = notes[i].step,
                  let at = staff.pagePoint(x: Double(notes[i].x), y: Double(notes[i].y)) else { continue }
            let bass = !notes[i].isUpperStaff || bassStaff
            let here = staff.noteheads.filter { ($0.lower || bassStaff) == bass && abs($0.page.x - at.x) < Self.reach * $0.unit }
            seen[i] = Seen(written: written, steps: here.map { Self.step($0, bass: bass) }, here: here)
            chords["\(notes[i].start.double) \(bass)", default: []].append(i)
        }
        func agrees(_ i: Int, _ k: Int) -> Bool {
            guard let shape = degree(seen[i]!.here[k].crop) else { return false }
            return shape == ((seen[i]!.steps[k] - tonic) % 7 + 7) % 7
        }
        // Tied from a note that is on its notehead: it's the same note, though its own head went
        // unfound (83's soprano A flat, held beside the alto's G, went down to it: Dec 22 2026).
        func held(_ i: Int) -> Bool {
            notes[i].slur.hasSuffix("slurStop") && notes.indices.contains { j in
                notes[j].tied(to: notes[i]) && notes[j].step == notes[i].step && notes[j].isUpperStaff == notes[i].isUpperStaff
                    && notes[j].start + notes[j].duration == notes[i].start && seen[j].map { $0.steps.contains($0.written) } == true
            }
        }
        // Its own head just to the right, past a printed sharp or flat that passes for heads (468's G sharp,
        // moved onto its sharp sign: Dec 27 2026).
        func pastAccidental(_ i: Int) -> Bool {
            guard let at = staff.pagePoint(x: Double(notes[i].x), y: Double(notes[i].y)) else { return false }
            let bass = !notes[i].isUpperStaff || bassStaff
            return staff.noteheads.contains { h in
                let s = Self.step(h, bass: bass)
                guard (h.lower || bassStaff) == bass, s == seen[i]!.written, h.stem != 0 || h.looksHollow,
                      h.page.x > at.x, h.page.x - at.x < 2.5 * h.unit, degree(h.crop) == ((s - tonic) % 7 + 7) % 7 else { return false }
                // Not the next chord's.
                return !notes.contains { n in
                    n.start != notes[i].start && n.step == s
                        && staff.pagePoint(x: Double(n.x), y: Double(n.y)).map { abs($0.x - h.page.x) < h.page.x - at.x } == true
                }
            }
        }
        // A natural sign beside the head on `t`: its two corners pass for heads, a step over and under it (117's).
        func signed(_ i: Int, _ t: Int) -> Bool {
            guard let head = seen[i]!.here.first(where: { Self.step($0, bass: !notes[i].isUpperStaff || bassStaff) == t && $0.stem != 0 }) else { return false }
            return [1, -1].allSatisfy { by in staff.noteheads.contains {
                $0.lower == head.lower && $0.stem == 0 && $0.position == head.position + by && (0.5 ... 2.2).contains((head.page.x - $0.page.x) / head.unit)
            } }
        }
        for chord in chords.values {
            // A notehead right where the reader put the note: nothing to do.
            // But of two notes read on one step with a single head there, one belongs to a head beside
            // it (470's F and E side by side, both read E: Dec 27 2026).
            let doubled = chord.first { i in
                let w = seen[i]!.written
                return !held(i) && chord.contains { $0 != i && seen[$0]!.written == w } && seen[i]!.steps.filter { $0 == w }.count == 1
                    && seen[i]!.steps.indices.contains { k in seen[i]!.steps[k] == w + 1 && agrees(i, k) }
            }
            let free = chord.filter { $0 == doubled || !seen[$0]!.steps.contains(seen[$0]!.written) && !held($0) && !pastAccidental($0) }
                .sorted { seen[$0]!.written > seen[$1]!.written }
            guard !free.isEmpty, free.count <= 4 else { continue }
            // The chord's noteheads, wherever across from it the reader put each of its notes
            // (152: the alto's C4 sat out of the alto's reach but in the soprano's), with the
            // shape that agrees with where they sit.
            var heads = Set<Int>()
            for i in chord { for k in seen[i]!.steps.indices where agrees(i, k) { heads.insert(seen[i]!.steps[k]) } }
            let kept = chord.filter { !free.contains($0) }.map { seen[$0]!.written }
            // Each free note stays or moves a step or two onto one of them. The best: most notes
            // on a head, then the least moved; never past another note of the chord, never onto
            // another note (152: the soprano's E♭4, its own head missed, would have taken the C4
            // the alto was read a step under; 472: E4 over B3, both a third low, is G4 over D4).
            let options: [[Int]] = free.map { i in
                let w = seen[i]!.written
                return [w] + heads.filter { abs($0 - w) <= 2 && !kept.contains($0) }.sorted()
            }
            // Between equals, the one that puts the top note on a head: homr often reads three notes
            // where two are printed (Rock of Ages: A4, F4 and D4 for G4 over E4), and the two heads
            // went to the lower two, the melody left a step off (Dec 22 2026).
            var best: [Int]?, bestScore = (-1, Int.min, -1)
            func search(_ k: Int, _ picked: [Int]) {
                if k == free.count {
                    let on = zip(free, picked).filter { i, p in p != seen[i]!.written }.count
                    let score = (on, -zip(free, picked).map { i, p in abs(p - seen[i]!.written) }.reduce(0, +),
                                 picked[0] != seen[free[0]]!.written ? 1 : 0)
                    if score > bestScore { bestScore = score; best = picked }
                    return
                }
                let i = free[k]
                for o in options[k] {
                    let moving = o != seen[i]!.written
                    if k > 0, seen[free[k - 1]]!.written > seen[i]!.written, o > picked[k - 1] { continue }
                    if moving, picked.contains(o) || kept.contains(o) { continue }
                    if moving, free[(k + 1)...].contains(where: { seen[$0]!.written == o }) { continue }
                    if !moving, zip(free, picked).contains(where: { j, p in p == o && p != seen[j]!.written }) { continue }
                    search(k + 1, picked + [o])
                }
            }
            search(0, [])
            var target: [Int: Int] = [:]
            for (i, p) in zip(free, best ?? []) { target[i] = p }
            for (i, t) in target where t != seen[i]!.written {
                // Read natural against the key, it saw the sign, and stays natural where the note goes (117's D, read a B).
                let plain = notes[i].midi == Melody.plain(step: seen[i]!.written)
                let natural = plain && notes[i].midi != Melody.midi(step: seen[i]!.written, fifths: fifths) && (notes[i].sureNatural || signed(i, t))
                notes[i].sureNatural = natural
                notes[i].step = t
                notes[i].midi = natural ? Melody.plain(step: t) : Melody.midi(step: t, fifths: fifths)
                if plain { notes[i].unsaid = !natural }
                moved += 1
            }
        }
        return moved
    }

    /// The tenor and the bass where two noteheads are printed one over the other, each shape agreeing with where it sits: the
    /// chord read there is those two. homr often gave the bass alone, and the tenor sang along with it (117's A flat over E flat),
    /// or a note too many on top, the next chord's, and the tenor took that (117's B flat, read E flat, B flat and E flat).
    /// Run after `correct`. Returns how many notes were added, moved or dropped.
    @discardableResult
    func tenorAndBass(_ notes: inout [Melody.Note], on staff: StaffImage, bassStaff: Bool, fifths: Int) -> Int {
        let tonic = Self.tonic(fifths: fifths)
        let low = staff.noteheads.filter { ($0.lower || bassStaff) && (-2...14).contains($0.position) }
        guard !low.isEmpty else { return 0 }
        let sure = low.filter { degree($0.crop) == ((Self.step($0, bass: true) - tonic) % 7 + 7) % 7 }
        func page(_ i: Int) -> CGPoint? { staff.pagePoint(x: Double(notes[i].x), y: Double(notes[i].y)) }
        func heads(_ i: Int, _ among: [StaffImage.Notehead]) -> [StaffImage.Notehead] {
            guard let at = page(i) else { return [] }
            return among.filter { Self.step($0, bass: true) == notes[i].step && abs($0.page.x - at.x) < Self.reach * $0.unit }
        }
        var chords: [Rational: [Int]] = [:]
        for i in notes.indices where bassStaff || !notes[i].isUpperStaff { chords[notes[i].start, default: []].append(i) }
        var changed = 0, added: [Int: [Melody.Note]] = [:], dropped = Set<Int>()
        for chord in chords.values {
            let pitched = chord.filter { notes[$0].midi != nil && !notes[$0].unpitched }
            // Where the chord stands: by a note of it that is on a sure head.
            guard let (anchor, head) = pitched.compactMap({ i in heads(i, sure).first.map { (i, $0) } }).first else { continue }
            var column = sure.filter { abs($0.page.x - head.page.x) < 0.6 * $0.unit }.sorted { $0.position > $1.position }
            // A stem up under two heads with theirs down: the foot of their flag (1953's, a third head under A over F).
            if column.count == 3, column.map(\.stem) == [-1, -1, 1] { column.removeLast() }
            // Only one of the two found: a third note over it, on no head, is still one too many (117's B flat again).
            if column.count == 1, column[0].stem != 0, pitched.count == 3 {
                let three = pitched.sorted { (notes[$0].step ?? 0) > (notes[$1].step ?? 0) }
                if notes[three[1]].step == Self.step(column[0], bass: true), heads(three[0], low).isEmpty {
                    dropped.insert(three[0])
                    changed += 1
                }
                continue
            }
            guard column.count == 2, column[0].position - column[1].position >= 2 else { continue }
            // Two on a stem, or a stem each, the tenor's up and the bass's down, or two whole notes: a rest under a lone note, or the
            // tail of its flag, can pass for a head.
            let stems = column.map(\.stem)
            // (An open triangle's stem down begins at its foot, under its middle, and goes unseen: 1953's held B flats.)
            guard stems == [1, 1] || stems == [-1, -1] || stems == [1, -1] || ((stems == [0, 0] || stems == [0, -1]) && column.allSatisfy(\.looksHollow)) else { continue }
            let printed = column.map { Self.step($0, bass: true) }
            let missing = printed.filter { s in !pitched.contains { notes[$0].step == s } }
            // (Any head at all where it was read keeps a note: a shape can be misnamed.)
            var extra = pitched.filter { !printed.contains(notes[$0].step ?? .min) && heads($0, low).isEmpty }
            guard pitched.count - extra.count + missing.count == 2 else { continue }
            for s in missing {
                let h = column[printed.firstIndex(of: s)!]
                var n = notes[extra.first ?? anchor]
                n.step = s
                n.midi = Melody.midi(step: s, fifths: fifths)
                if let at = staff.staffPoint(page: h.page) { n.x = Float(at.x); n.y = Float(at.y) }
                n.slur = "."
                if extra.isEmpty { added[anchor, default: []].append(n) } else { notes[extra.removeFirst()] = n }
                changed += 1
            }
            dropped.formUnion(extra)
            changed += extra.count
        }
        notes = notes.indices.flatMap { (dropped.contains($0) ? [] : [notes[$0]]) + (added[$0] ?? []) }
        return changed
    }

    /// The alto where two noteheads are printed one over the other in the treble, each shape agreeing with where it sits, and the
    /// melody is on the upper one: it takes the lower one, if what was read for it is on no head at all (117's F under D flat, read
    /// C) or if nothing was read, and a third note on no head goes. The melody is never touched. Run after `correct`. Returns how many
    /// notes were moved, added or dropped.
    @discardableResult
    func alto(_ notes: inout [Melody.Note], on staff: StaffImage, fifths: Int) -> Int {
        let tonic = Self.tonic(fifths: fifths)
        let high = staff.noteheads.filter { !$0.lower && (-4...12).contains($0.position) }
        let sure = high.filter { degree($0.crop) == ((Self.step($0, bass: false) - tonic) % 7 + 7) % 7 }
        guard !sure.isEmpty else { return 0 }
        var chords: [Rational: [Int]] = [:]
        for i in notes.indices where notes[i].isUpperStaff { chords[notes[i].start, default: []].append(i) }
        var changed = 0, added: [Int: Melody.Note] = [:], dropped = Set<Int>()
        for chord in chords.values {
            let pitched = chord.filter { notes[$0].midi != nil && !notes[$0].unpitched }.sorted { (notes[$0].step ?? 0) > (notes[$1].step ?? 0) }
            // Two heads side by side, the soprano's and the alto's a step under it, and a third note read on neither: the
            // soprano's flag, read as a high note over them, was hummed as the melody (1953's F, read D5: Jan 1 2027).
            if pitched.count == 3, chord.count == 3,
               let head = sure.first(where: { h in h.second == 2 && h.stem == 1 && pitched.contains { i in
                   notes[i].step == Self.step(h, bass: false)
                       && staff.pagePoint(x: Double(notes[i].x), y: Double(notes[i].y)).map { abs($0.x - h.page.x) < Self.reach * h.unit } == true } }) {
                let step = Self.step(head, bass: false)
                // Not a note on a head of its own over or under the pair, on the same stems.
                let stray = pitched.filter { i in
                    notes[i].step != step && notes[i].step != step - 1
                        && !sure.contains { Self.step($0, bass: false) == notes[i].step && $0.stem != 0 && abs($0.page.x - head.page.x) < 0.6 * $0.unit }
                }
                let alto = pitched.first { notes[$0].step == step - 1 }
                guard stray.count == (alto == nil ? 2 : 1) else { continue }
                // With the alto misread too, the lower of the two is its.
                if alto == nil {
                    let low = stray.last!
                    notes[low].step = step - 1
                    notes[low].midi = Melody.midi(step: step - 1, fifths: fifths)
                    notes[low].slur = "."
                }
                dropped.insert(stray.first!)
                changed += 1
                continue
            }
            guard (1...3).contains(pitched.count), pitched.count == chord.count, let top = pitched.first,
                  let at = staff.pagePoint(x: Double(notes[top].x), y: Double(notes[top].y)),
                  let head = sure.first(where: { Self.step($0, bass: false) == notes[top].step && abs($0.page.x - at.x) < Self.reach * $0.unit }) else { continue }
            // One head with two stems, the alto on the soprano's own note, or a head beside it a step down: read on no head
            // at all, mostly a step or two low, the alto goes where the stems say (Dec 31 2026).
            if head.second != 0, pitched.count == 2, let low = pitched.last {
                let step = Self.step(head, bass: false) - (head.second == 1 ? 0 : 1)
                guard notes[low].step != step, let own = staff.pagePoint(x: Double(notes[low].x), y: Double(notes[low].y)),
                      !high.contains(where: { Self.step($0, bass: false) == notes[low].step && abs($0.page.x - own.x) < Self.reach * $0.unit }) else { continue }
                notes[low].step = step
                notes[low].midi = head.second == 1 ? notes[top].midi : Melody.midi(step: step, fifths: fifths)
                notes[low].slur = "."
                if head.second == 1 {
                    notes[low].x = notes[top].x; notes[low].y = notes[top].y
                    if low > top { notes.swapAt(low, top) }  // the later of two alike is the soprano (`Melody.parts`)
                }
                changed += 1
                continue
            }
            let column = high.filter { abs($0.page.x - head.page.x) < 0.6 * $0.unit }.sorted { $0.position > $1.position }
            let stems = column.map(\.stem)
            guard column.count == 2, column.allSatisfy({ c in sure.contains { $0.page == c.page } }), Self.step(column[0], bass: false) == notes[top].step,
                  column[0].position - column[1].position >= 2, stems == [1, 1] || stems == [-1, -1] || stems == [1, -1] else { continue }
            let step = Self.step(column[1], bass: false)
            // Any head at all where it was read keeps a note: a shape can be misnamed.
            let stray = pitched.dropFirst().filter { i in
                guard notes[i].step != step, let own = staff.pagePoint(x: Double(notes[i].x), y: Double(notes[i].y)) else { return false }
                return !high.contains { Self.step($0, bass: false) == notes[i].step && abs($0.page.x - own.x) < Self.reach * $0.unit }
            }
            if pitched.count == 3 {
                guard stray.count == 1, pitched.dropFirst().contains(where: { notes[$0].step == step }) else { continue }
                dropped.formUnion(stray)
                changed += 1
                continue
            }
            guard stray.count == pitched.count - 1 else { continue }
            var n = notes[pitched.last!]
            n.step = step
            n.midi = Melody.midi(step: step, fifths: fifths)
            n.slur = "."
            if let p = staff.staffPoint(page: column[1].page) { n.x = Float(p.x); n.y = Float(p.y) }
            if pitched.count == 2 { notes[pitched[1]] = n } else { added[top] = n }
            changed += 1
        }
        notes = notes.indices.flatMap { (dropped.contains($0) ? [] : [notes[$0]]) + (added[$0].map { [$0] } ?? []) }
        return changed
    }

    /// The lower voice, on a stem of its own, held while the upper one moves on alone over it: with no rest printed it lasts until
    /// it moves again (117's D under F and G, read as short as the F, and the alto sang the G). Within a bar.
    @discardableResult
    func holdUnder(_ notes: inout [Melody.Note], on staff: StaffImage, bassStaff: Bool) -> Int {
        var held = 0
        for upper in [true, false] {
            let lower = !upper || bassStaff
            func head(_ i: Int) -> StaffImage.Notehead? {  // its own
                guard let at = staff.pagePoint(x: Double(notes[i].x), y: Double(notes[i].y)) else { return nil }
                return staff.noteheads.filter { ($0.lower || bassStaff) == lower && Self.step($0, bass: lower) == notes[i].step
                    && abs($0.page.x - at.x) < Self.reach * $0.unit }.min { abs($0.page.x - at.x) < abs($1.page.x - at.x) }
            }
            func stem(_ i: Int) -> Int? { head(i)?.stem }
            func alone(_ i: Int) -> Bool {
                guard let at = staff.pagePoint(x: Double(notes[i].x), y: Double(notes[i].y)) else { return false }
                return staff.noteheads.filter { ($0.lower || bassStaff) == lower && (-4...14).contains($0.position) && $0.stem != 0
                    && abs($0.page.x - at.x) < $0.unit }.count == 1
            }
            let mine = notes.indices.filter { notes[$0].isUpperStaff == upper }
            let starts = Dictionary(grouping: mine) { notes[$0].start }
            for (_, pair) in starts where pair.count == 2 {
                // On the same note the later one is the soprano (`Melody.parts`).
                let two = pair.sorted { (notes[$0].step ?? .min, $0) > (notes[$1].step ?? .min, $1) }, top = two[0], low = two[1]
                guard notes[top].midi != nil, notes[low].midi != nil, notes[top].duration == notes[low].duration,
                      // On stems of their own: two heads, or one with both.
                      notes[top].step == notes[low].step ? head(low)?.second == 1 : stem(top) == 1 && stem(low) == -1 else { continue }
                while let next = starts[notes[low].start + notes[low].duration], next.count == 1, let n = next.first,
                      notes[n].midi != nil, notes[n].bar == notes[low].bar, (notes[n].step ?? .min) > (notes[low].step ?? .max), stem(n) == 1, alone(n) {
                    notes[low].duration = notes[low].duration + notes[n].duration
                    held += 1
                }
            }
        }
        return held
    }

    /// A rest homr read for a note: on a 387 phone scan the soprano's first note, a half-note
    /// MI over the alto's, came out as an eighth rest, and the melody began on the alto's note
    /// (Dec 7 2026). Where a rest shares its chord with a note of the other voice on its staff
    /// (or half of a grand staff), and beside that note sits a notehead no note of the chord is
    /// on, on the rest's side (above for the upper voice, below for the lower), whose shape
    /// agrees with where it sits, the rest becomes that note, as long as its neighbour (if the
    /// rest is no longer). Run on
    /// the symbols, before the timing, so the voice's next notes keep their place.
    func notesForRests(_ symbols: [StaffSymbol], on staff: StaffImage, bassStaff: Bool, fifths: Int) -> [StaffSymbol] {
        guard !staff.noteheads.isEmpty else { return symbols }
        let tonic = Self.tonic(fifths: fifths), alters = Melody.keyAlters(fifths: fifths)
        var out = symbols
        // Chord groups as `Melody.chords`, by index.
        var groups: [[Int]] = []
        var joining = false
        for (i, s) in symbols.enumerated() {
            if s.rhythm == "chord" { joining = true; continue }
            if joining, !groups.isEmpty { groups[groups.count - 1].append(i) } else { groups.append([i]) }
            joining = false
        }
        for group in groups {
            for r in group where symbols[r].rhythm.hasPrefix("rest") {
                let rest = symbols[r]
                let bass = bassStaff || rest.position.hasPrefix("lower")
                let half = group.filter { (bassStaff || symbols[$0].position.hasPrefix("lower")) == bass }
                let partners = half.filter { symbols[$0].rhythm.hasPrefix("note") && symbols[$0].position != rest.position }
                let steps = half.compactMap { Melody.step(pitch: symbols[$0].pitch) }
                // A rest longer than its neighbour is a voice falling silent for a while (on 1866
                // a half rest over the alto's eighths, with a notehead of the next chord nearby).
                guard let p = partners.first, let lowest = steps.min(), let highest = steps.max(),
                      let restLength = Melody.duration(of: rest.rhythm), let noteLength = Melody.duration(of: symbols[p].rhythm),
                      !(noteLength < restLength),
                      let at = staff.pagePoint(x: Double(symbols[p].x), y: Double(symbols[p].y)) else { continue }
                let above = !rest.position.hasSuffix("2")
                // Beside the neighbour, or beside the rest itself (the reader can put a note of a
                // chord a couple of spaces off: `StaffReader.splitChord`'s rest sits with the chord).
                let own = staff.pagePoint(x: Double(rest.x), y: Double(rest.y))
                let heads = staff.noteheads.filter { h in
                    let s = Self.step(h, bass: bass)
                    let near = abs(h.page.x - at.x) < Self.reach * h.unit || own.map { abs(h.page.x - $0.x) < Self.reach * h.unit } == true
                    return (h.lower || bassStaff) == bass && near
                        && (-2...12).contains(h.position) && (above ? s > highest : s < lowest)
                }
                guard let head = heads.min(by: { abs(Self.step($0, bass: bass) - (above ? highest : lowest))
                                                 < abs(Self.step($1, bass: bass) - (above ? highest : lowest)) }),
                      let shape = degree(head.crop) else { continue }
                let s = Self.step(head, bass: bass)
                guard shape == ((s - tonic) % 7 + 7) % 7 else { continue }
                let letter = Array("CDEFGAB")[((s % 7) + 7) % 7]
                out[r].rhythm = symbols[p].rhythm
                out[r].pitch = "\(letter)\(s >= 0 ? s / 7 : (s - 6) / 7)"
                out[r].lift = alters[letter].map { $0 < 0 ? "b" : "#" } ?? "N"
                out[r].x = symbols[p].x
                out[r].liftOdds = nil
            }
        }
        return out
    }

    /// The tenor's note read into the treble an octave up, over the one note printed there (81's held F,
    /// sung as an A for six beats: Dec 27 2026): it takes the printed note, the soprano's and the alto's.
    func withoutTenorsCopy(_ symbols: [StaffSymbol], on staff: StaffImage, fifths: Int) -> [StaffSymbol] {
        guard staff.isGrandStaff, !staff.noteheads.isEmpty else { return symbols }
        let tonic = Self.tonic(fifths: fifths)
        var out = symbols, groups: [[Int]] = [], joining = false
        for (i, s) in symbols.enumerated() {
            if s.rhythm == "chord" { joining = true; continue }
            if joining, !groups.isEmpty { groups[groups.count - 1].append(i) } else { groups.append([i]) }
            joining = false
        }
        for group in groups {
            let notes = group.filter { symbols[$0].rhythm.hasPrefix("note") }
            let step = { (i: Int) in Melody.step(pitch: symbols[i].pitch) }
            let upper = notes.filter { symbols[$0].position.hasPrefix("upper") }
            guard upper.count == 2, let a = step(upper[0]), let b = step(upper[1]),
                  abs(a - b) >= 2 else { continue }  // (two a step apart stand side by side, and one head may be missed)
            let (top, low) = a > b ? (upper[0], upper[1]) : (upper[1], upper[0])
            guard notes.contains(where: { symbols[$0].position.hasPrefix("lower") && step($0) == max(a, b) - 7 }),
                  let at = staff.pagePoint(x: Double(symbols[low].x), y: Double(symbols[low].y)) else { continue }
            // (A slur under the note passes for a head too, but its shape doesn't agree with its place.)
            let here = staff.noteheads.filter { h in
                let s = Self.step(h, bass: false)
                return !h.lower && (-2...12).contains(h.position) && abs(h.page.x - at.x) < Self.reach * h.unit
                    && (abs(s - max(a, b)) < 2 || degree(h.crop) == ((s - tonic) % 7 + 7) % 7)
            }
            guard !here.isEmpty, here.allSatisfy({ Self.step($0, bass: false) == min(a, b) }) else { continue }
            out[top].pitch = symbols[low].pitch
            out[top].lift = symbols[low].lift
            out[top].liftOdds = symbols[low].liftOdds
        }
        return out
    }

    /// Two noteheads stacked on one stem going up (or two whole notes, one over the other) on the
    /// treble half are the soprano and the alto, and the chord homr read there must have both. It
    /// often gives one note for the two, the alto (127's F4 over D4 at a phrase's end, read D4) or
    /// one between them (428's A4 over F sharp, read G4), and the melody hummed it (Dec 22 2026).
    /// The missing one goes in as long as the one read. `notesForMissedHeads` does the same for a
    /// lone treble note, but homr can also put the tenor's note with the treble's (127's B flat).
    /// Run on the symbols, before the timing, ahead of `notesForMissedHeads`.
    func notesForPairs(_ symbols: [StaffSymbol], on staff: StaffImage, bassStaff: Bool, fifths: Int) -> [StaffSymbol] {
        guard !staff.noteheads.isEmpty, !bassStaff else { return symbols }
        let tonic = Self.tonic(fifths: fifths), alters = Melody.keyAlters(fifths: fifths)
        func agrees(_ h: StaffImage.Notehead) -> Bool {
            degree(h.crop) == ((Self.step(h, bass: false) - tonic) % 7 + 7) % 7
        }
        func put(_ s: StaffSymbol, on h: StaffImage.Notehead) -> StaffSymbol {
            let step = Self.step(h, bass: false)
            let letter = Array("CDEFGAB")[((step % 7) + 7) % 7]
            var n = s
            n.pitch = "\(letter)\(step >= 0 ? step / 7 : (step - 6) / 7)"
            n.lift = alters[letter].map { $0 < 0 ? "b" : "#" } ?? "N"
            n.liftOdds = nil
            if let at = staff.staffPoint(page: h.page) { n.x = Float(at.x); n.y = Float(at.y) }
            return n
        }
        var groups: [[Int]] = []
        var joining = false
        for (i, s) in symbols.enumerated() {
            if s.rhythm == "chord" { joining = true; continue }
            if joining, !groups.isEmpty { groups[groups.count - 1].append(i) } else { groups.append([i]) }
            joining = false
        }
        struct Read { var index: Int, group: Int, step: Int, x: Double }
        let read: [Read] = groups.enumerated().flatMap { g, group in
            group.compactMap { i in
                guard symbols[i].rhythm.hasPrefix("note"), symbols[i].position.hasPrefix("upper"),
                      let step = Melody.step(pitch: symbols[i].pitch),
                      let at = staff.pagePoint(x: Double(symbols[i].x), y: Double(symbols[i].y)) else { return nil }
                return Read(index: i, group: g, step: step, x: at.x)
            }
        }
        var out = symbols
        var added: [(after: Int, symbol: StaffSymbol)] = [], done = Set<Int>()
        let treble = staff.noteheads.filter { !$0.lower && (-2...12).contains($0.position) }
        for top in treble {
            let column = treble.filter { abs($0.page.x - top.page.x) < 0.4 * top.unit }
            guard column.count == 2, let low = column.first(where: { $0.position < top.position }),
                  (2...7).contains(top.position - low.position), top.stem == low.stem,
                  top.stem == 1 || (top.stem == 0 && top.looksHollow && low.looksHollow) else { continue }
            let t = Self.step(top, bass: false), l = Self.step(low, bass: false)
            // The chord read nearest across with a note about there.
            guard let near = read.filter({ (l - 1...t + 1).contains($0.step) }).min(by: { abs($0.x - top.page.x) < abs($1.x - top.page.x) }),
                  abs(near.x - top.page.x) < 1.2 * top.unit, !done.contains(near.group) else { continue }
            let here = read.filter { $0.group == near.group && $0.step >= l - 1 }.sorted { $0.step > $1.step }
            guard let highest = here.first, highest.step < t else { continue }
            // Without its shape agreeing, the top head made things worse (1995's, 13 pages of 116).
            guard agrees(top) else { continue }
            // Stemless: only where homr read whole notes (436's accidental flat passed for two
            // heads).
            guard top.stem == 1 || ["note_1", "note_1."].contains(symbols[highest.index].rhythm) else { continue }
            // A tie's end above a head passes for another (469's B flat, held over the bar): under
            // a slur, only the note the chord before had on top (236's F, tied over its C).
            if symbols[highest.index].slur.hasPrefix("slur") {
                let before = read.filter { $0.group < near.group }
                guard let last = before.map(\.group).max(), before.filter({ $0.group == last }).map(\.step).max() == t else { continue }
            }
            if here.count >= 2 {
                // homr's two, both under: a step or two low (`correct` moves the rest).
                guard here.count == 2 else { continue }
                out[here[0].index] = put(symbols[here[0].index], on: top)
                out[here[1].index] = put(symbols[here[1].index], on: low)
            } else {
                out[highest.index] = put(symbols[highest.index], on: top)
                var alto = put(symbols[highest.index], on: low)
                alto.slur = "_"; alto.articulation = "_"
                added.append((groups[near.group].last!, alto))
            }
            done.insert(near.group)
        }
        for a in added.sorted(by: { $0.after > $1.after }) {
            out.insert(contentsOf: [Self.chordMark(like: a.symbol), a.symbol], at: a.after + 1)
        }
        return out
    }

    /// Notes homr skipped where the page reader found their noteheads, in the dotted-header
    /// book's tight first bars (Dec 10 2026), only where each head's shape agrees with where it
    /// sits in the key:
    /// - the soprano over a lone note on the treble half: on 250 homr read the first chord's
    ///   E4 and missed the C5 above it on the same stem, so the melody began on the alto;
    /// - a whole first chord between the clef and homr's first note: on 243 and 425 it took the
    ///   pickup, set close to the time signature, for part of it, and the melody began a note
    ///   late (476: its pickup half note, the soprano's DO on E flat touching the alto's LA). The
    ///   chord goes in as a half note if its top head is hollow, else a quarter; every
    ///   voice moves along with it, so the parts stay together.
    /// Run on the symbols, before the timing (with `notesForRests`).
    func notesForMissedHeads(_ symbols: [StaffSymbol], on staff: StaffImage, bassStaff: Bool, fifths: Int) -> [StaffSymbol] {
        guard !staff.noteheads.isEmpty, !bassStaff else { return symbols }
        let tonic = Self.tonic(fifths: fifths), alters = Melody.keyAlters(fifths: fifths)
        func agrees(_ h: StaffImage.Notehead) -> Bool {
            guard (-2...12).contains(h.position), let shape = degree(h.crop) else { return false }
            return shape == ((Self.step(h, bass: h.lower) - tonic) % 7 + 7) % 7
        }
        func note(_ h: StaffImage.Notehead, like s: StaffSymbol, rhythm: String, position: String) -> StaffSymbol {
            let step = Self.step(h, bass: h.lower)
            let letter = Array("CDEFGAB")[((step % 7) + 7) % 7]
            var n = s
            n.rhythm = rhythm
            n.pitch = "\(letter)\(step >= 0 ? step / 7 : (step - 6) / 7)"
            n.lift = alters[letter].map { $0 < 0 ? "b" : "#" } ?? "N"
            n.position = position
            n.liftOdds = nil
            n.articulation = "_"
            n.slur = "_"
            // Where the head is, so the later checks (`correct`) look at it, not at `s`'s.
            if let at = staff.staffPoint(page: h.page) { n.x = Float(at.x); n.y = Float(at.y) }
            return n
        }
        var groups: [[Int]] = []
        var joining = false
        for (i, s) in symbols.enumerated() {
            if s.rhythm == "chord" { joining = true; continue }
            if joining, !groups.isEmpty { groups[groups.count - 1].append(i) } else { groups.append([i]) }
            joining = false
        }
        let isNote = { (i: Int) in symbols[i].rhythm.hasPrefix("note") }
        let upper = { (i: Int) in symbols[i].position.hasPrefix("upper") }
        var added: [(after: Int, symbol: StaffSymbol)] = []

        // The same where homr put the lone note on a line or space with no head (the 2130 photo's
        // D4 read as B3, its A4 missed), or the page reader missed the lone note's head (1866's G4
        // under an E5 with a stem of its own): the top one of the heads right there, if every one
        // agrees with its shape, its stem goes up, and it is too far above the note to be the
        // note itself misplaced.
        func sopranoOverMisplaced(at: CGPoint, step s0: Int) -> (head: StaffImage.Notehead, ownStem: Bool)? {
            let column = staff.noteheads.filter { !$0.lower && (-2...12).contains($0.position) && abs($0.page.x - at.x) < $0.unit }
                .sorted { $0.position < $1.position }
            guard let top = column.last, column.count <= 2, top.stem == 1, column.allSatisfy(agrees),
                  (s0 + 4...s0 + 9).contains(Self.step(top, bass: false)) else { return nil }
            // With two heads the lower one is the note's own: a third or more under the top one.
            if column.count == 2, top.position - column[0].position < 2 || abs(Self.step(column[0], bass: false) - s0) > 2 { return nil }
            return (top, column.count == 1 || column[0].stem == -1)
        }

        // A soprano as long as the note under it; on a stem of its own it can be held while the
        // alto moves (1866's quarters over the alto's eighths): the ink's length, if longer.
        func soprano(_ head: StaffImage.Notehead, over s: StaffSymbol, ownStem: Bool) -> StaffSymbol {
            var rhythm = s.rhythm
            if ownStem, let ink = head.inkLength, let read = Melody.duration(of: rhythm), ink > read,
               let r = StaffReader.inkRhythms[ink] { rhythm = r }
            var n = note(head, like: s, rhythm: rhythm, position: "upper")
            // Over a tied note the soprano is held too, if the next one is the same (236's last F).
            n.slur = s.slur
            return n
        }

        // The soprano over a lone treble note, on its stem (within 0.7 of a space across), a
        // third to a tenth above it.
        for group in groups {
            let treble = group.filter { isNote($0) && upper($0) }
            guard treble.count == 1, let i = treble.first, let s0 = Melody.step(pitch: symbols[i].pitch),
                  let at = staff.pagePoint(x: Double(symbols[i].x), y: Double(symbols[i].y)) else { continue }
            // The note's own head (homr's place can be a space off: 250's E4), then the heads on
            // its stem.
            func head(near x: Double) -> StaffImage.Notehead? {
                staff.noteheads.filter { !$0.lower && Self.step($0, bass: false) == s0 && abs($0.page.x - x) < Self.reach * $0.unit }
                    .min { abs($0.page.x - x) < abs($1.page.x - x) }
            }
            // Or across from the chord's lower notes, where homr put this one far off (465's E under an A).
            let below = group.filter { isNote($0) && !upper($0) }
                .compactMap { staff.pagePoint(x: Double(symbols[$0].x), y: Double(symbols[$0].y))?.x }.max()
            guard let own = head(near: at.x) ?? below.flatMap({ head(near: $0) }), abs(own.page.x - at.x) < 2 * own.unit else {
                if let (head, ownStem) = sopranoOverMisplaced(at: at, step: s0) {
                    added.append((group.last!, soprano(head, over: symbols[i], ownStem: ownStem)))
                }
                continue
            }
            let above = staff.noteheads.filter { h in
                !h.lower && abs(h.page.x - own.page.x) < 0.5 * h.unit && (s0 + 2...s0 + 9).contains(Self.step(h, bass: false))
                    // Not the beam's end at the top of the note's own stem (439's "devo-", an A flat
                    // an octave up): a head on a stem going up has that stem above it, not below.
                    && !(own.stem == 1 && h.stem == -1)
            }
            guard let head = above.min(by: { Self.step($0, bass: false) < Self.step($1, bass: false) }), agrees(head) else { continue }
            added.append((group.last!, soprano(head, over: symbols[i], ownStem: own.stem == -1)))
        }

        // A first chord homr skipped: heads more than a space past the clef and before its first
        // note, closest to that note, a head on each half of a grand staff, all agreeing.
        if let clef = symbols.first(where: { $0.rhythm.hasPrefix("clef") }),
           let firstGroup = groups.first(where: { $0.contains(where: isNote) }),
           let clefAt = staff.pagePoint(x: Double(clef.x), y: Double(clef.y)) {
            // From its treble notes: homr can put a bass note of the chord far off (425's, before
            // the time signature).
            let treble = firstGroup.filter { isNote($0) && upper($0) }
            let firstX = (treble.isEmpty ? firstGroup.filter(isNote) : treble)
                .compactMap { staff.pagePoint(x: Double(symbols[$0].x), y: Double(symbols[$0].y))?.x }.min()
            if let firstX {
                let before = staff.noteheads.filter { h in
                    h.page.x > clefAt.x + 2 * h.unit && h.page.x < firstX - 1.2 * h.unit && (-2...12).contains(h.position)
                }
                if let last = before.max(by: { $0.page.x < $1.page.x }) {
                    let chord = before.filter { abs($0.page.x - last.page.x) < 0.7 * $0.unit }
                    let top = chord.filter { !$0.lower }.max { Self.step($0, bass: false) < Self.step($1, bass: false) }
                    // Both halves of a grand staff; on a staff of its own, soprano and alto (477 in
                    // the dotted-header book: one stray head over its fourth line's first note).
                    let complete = staff.isGrandStaff ? chord.contains(where: \.lower) : chord.count >= 2
                    // The top head (the melody's first note) agrees, and every other one, or all
                    // but one of three or more: a hollow head cut by ledger lines can read as
                    // another shape (476's pickup: the alto's hollow LA square on middle C).
                    let disagree = chord.filter { !agrees($0) }.count
                    // The top head's stem goes up, as a soprano's does: the key signature's last sharp
                    // (the 2059 photo, an A5) and a flat (1874's E5) passed for heads, with none.
                    if let top, complete, top.stem == 1, agrees(top), disagree == 0 || (disagree == 1 && chord.count >= 3) {
                        let rhythm = top.looksHollow ? "note_2" : "note_4"
                        let like = symbols[firstGroup.first(where: isNote)!]
                        let heads = chord.sorted { ($0.lower ? 0 : 1, Self.step($0, bass: $0.lower)) > ($1.lower ? 0 : 1, Self.step($1, bass: $1.lower)) }
                        let notes = heads.map { note($0, like: like, rhythm: rhythm, position: $0.lower ? "lower" : "upper") }
                        var out = symbols
                        // Each added soprano, from the back so the indices hold.
                        for a in added.sorted(by: { $0.after > $1.after }) {
                            out.insert(contentsOf: [Self.chordMark(like: a.symbol), a.symbol], at: a.after + 1)
                        }
                        var chordSymbols: [StaffSymbol] = []
                        for (k, n) in notes.enumerated() {
                            if k > 0 { chordSymbols.append(Self.chordMark(like: n)) }
                            chordSymbols.append(n)
                        }
                        out.insert(contentsOf: chordSymbols, at: firstGroup.first!)
                        return out
                    }
                }
            }
        }
        var out = symbols
        for a in added.sorted(by: { $0.after > $1.after }) {
            out.insert(contentsOf: [Self.chordMark(like: a.symbol), a.symbol], at: a.after + 1)
        }
        return out
    }

    /// Notes homr gave to a grand staff's lower half though their head stands in the upper one: the melody's high F
    /// was the tenor's, and the tune had a hole (478 in the second songbook). Only from C5 up, where no tenor goes.
    static func highNotesUp(_ symbols: [StaffSymbol], on staff: StaffImage) -> [StaffSymbol] {
        guard staff.isGrandStaff else { return symbols }
        var out = symbols
        for (i, s) in symbols.enumerated() where s.rhythm.hasPrefix("note") && s.position.hasPrefix("lower") {
            guard let step = Melody.step(pitch: s.pitch), step >= 35, let at = staff.pagePoint(x: Double(s.x), y: Double(s.y)),
                  staff.noteheads.contains(where: { !$0.lower && abs($0.page.x - at.x) < 1.5 * $0.unit && step == Self.step($0, bass: false) }) else { continue }
            out[i].position = s.position.replacingOccurrences(of: "lower", with: "upper")
        }
        return out
    }

    /// Whole chords homr skipped, whose noteheads the page reader found: the held chord at a line's end (294, 422,
    /// 276), or one of two alike beside each other (518's and 468's first two). Each cost its beats, and
    /// all that followed came early. The chords read are laid beside the columns of heads, in order, by where they
    /// stand and by their notes; a column left over, with heads in both halves of a grand staff (two at least on a
    /// staff of its own) whose shapes agree with their places, goes in with the length its ink has.
    func chordsForMissedColumns(_ symbols: [StaffSymbol], on staff: StaffImage, bassStaff: Bool, fifths: Int) -> [StaffSymbol] {
        guard staff.isGrandStaff, !staff.noteheads.isEmpty else { return symbols }
        let tonic = Self.tonic(fifths: fifths), alters = Melody.keyAlters(fifths: fifths)
        func low(_ h: StaffImage.Notehead) -> Bool { staff.isGrandStaff ? h.lower : bassStaff }
        func step(_ h: StaffImage.Notehead) -> Int { Self.step(h, bass: low(h)) }
        struct Chord { let from: Int, x: Double, steps: Set<Int> }
        var chords: [Chord] = [], cuts: [(at: Int, x: Double)] = [], group: [Int] = [], joining = false
        func close() {
            let notes = group.filter { symbols[$0].rhythm.hasPrefix("note") }
            let xs = notes.compactMap { staff.pagePoint(x: Double(symbols[$0].x), y: Double(symbols[$0].y)).map { Double($0.x) } }.sorted()
            if !xs.isEmpty { chords.append(Chord(from: group[0], x: xs[xs.count / 2], steps: Set(notes.compactMap { Melody.step(pitch: symbols[$0].pitch) }))) }
            group = []
        }
        for (i, s) in symbols.enumerated() {
            if s.rhythm == "chord" { joining = true; continue }
            if !joining { close() }
            joining = false
            if s.rhythm.contains("barline") || s.rhythm.hasPrefix("repeat"), let at = staff.pagePoint(x: Double(s.x), y: Double(s.y)) { cuts.append((i, at.x)) }
            else { group.append(i) }
        }
        close()
        guard chords.count > 1, let clef = symbols.first(where: { $0.rhythm.hasPrefix("clef") }),
              let start = staff.pagePoint(x: Double(clef.x), y: Double(clef.y)) else { return symbols }

        // The heads that are surely notes, by the columns they stand in.
        let heads = staff.noteheads.filter { h in
            guard (-2...12).contains(h.position), h.page.x > start.x + 2 * h.unit, h.stem != 0 || h.looksHollow, let shape = degree(h.crop) else { return false }
            return shape == ((step(h) - tonic) % 7 + 7) % 7
        }.sorted { $0.page.x < $1.page.x }
        var columns: [[StaffImage.Notehead]] = []
        for h in heads {
            // Two whole notes alike stand side by side: the soprano and the alto on one note (108's G).
            let twin = h.stem == 0 && columns.last?.contains { $0.stem == 0 && $0.lower == h.lower && $0.position == h.position && h.page.x - $0.page.x < 1.8 * h.unit } == true
            if let first = columns.last?.first, twin || h.page.x - first.page.x < 0.8 * h.unit { columns[columns.count - 1].append(h) } else { columns.append([h]) }
        }
        // An eighth's flag taken for a head: past the stem's end, its own stem pointing back (478's "Take").
        var flagged: Set<Int> = []
        for (k, c) in columns.enumerated() {
            columns[k] = c.filter { f in
                let beside = c.filter { $0.lower == f.lower && $0.stem == -f.stem && f.stem != 0 && ($0.position - f.position) * f.stem >= 4 }
                return beside.count < 2 || beside.count + 1 < c.filter { $0.lower == f.lower }.count
            }
            if columns[k].count < c.count { flagged.insert(k) }
        }
        func x(_ c: [StaffImage.Notehead]) -> Double { c.reduce(0) { $0 + $1.page.x } / Double(c.count) }
        // All four voices, with stems or (whole notes) none of them.
        func whole(_ c: [StaffImage.Notehead]) -> Bool {
            let lower = c.filter(\.lower).sorted { $0.position < $1.position }, upper = c.filter { !$0.lower }.sorted { $0.position < $1.position }
            // (One stem may be missed: 83's last B flat. A third head on the treble's stem: 95's.)
            let bare = c.filter { $0.stem == 0 }.count
            guard lower.count == 2, (2...3).contains(upper.count), bare <= 1 || bare == c.count else { return false }
            // The outer voices' stems never point in while the inner ones' point out: the sharps of a key signature do.
            return [lower, upper].allSatisfy { !($0[0].stem == 1 && $0[1].stem == -1) }
        }
        guard !columns.isEmpty, let unit = heads.map(\.unit).sorted().dropFirst(heads.count / 2).first else { return symbols }

        // The chords beside the columns, in order.
        func pair(_ a: Chord, _ c: [StaffImage.Notehead]) -> Double {
            let d = abs(a.x - x(c)) / unit
            guard d < 6 else { return 1e6 }
            return d * 0.3 + 2 * (1 - Double(c.filter { a.steps.contains(step($0)) }.count) / Double(c.count))
        }
        let skipped = 1.6
        func alone(_ c: [StaffImage.Notehead]) -> Double { whole(c) ? 1.6 : 0.4 }
        var table = Array(repeating: Array(repeating: 0.0, count: columns.count + 1), count: chords.count + 1)
        for i in 0 ... chords.count {
            for j in 0 ... columns.count where i + j > 0 {
                var best = Double.greatestFiniteMagnitude
                if i > 0 { best = table[i - 1][j] + skipped }
                if j > 0 { best = min(best, table[i][j - 1] + alone(columns[j - 1])) }
                if i > 0, j > 0 { best = min(best, table[i - 1][j - 1] + pair(chords[i - 1], columns[j - 1])) }
                table[i][j] = best
            }
        }
        var i = chords.count, j = columns.count, missed: [(column: Int, after: Int)] = []  // after: chords before it
        var paired: [Int: Int] = [:]
        while i > 0 || j > 0 {
            if i > 0, j > 0, table[i][j] == table[i - 1][j - 1] + pair(chords[i - 1], columns[j - 1]) { i -= 1; j -= 1; paired[i] = j }
            else if j > 0, table[i][j] == table[i][j - 1] + alone(columns[j - 1]) { j -= 1; if whole(columns[j]) { missed.append((j, i)) } }
            else { i -= 1 }
        }
        var out = symbols
        // A chord read far from its own heads is put on them.
        for (i, j) in paired where whole(columns[j]) && abs(chords[i].x - x(columns[j])) > unit && columns[j].allSatisfy({ chords[i].steps.contains(step($0)) }) {
            for k in chords[i].from ..< (i + 1 < chords.count ? chords[i + 1].from : symbols.count) where symbols[k].rhythm.hasPrefix("note") {
                guard let own = columns[j].first(where: { step($0) == Melody.step(pitch: symbols[k].pitch) }), let p = staff.staffPoint(page: own.page) else { continue }
                out[k].x = Float(p.x); out[k].y = Float(p.y)
            }
        }
        for (c, after) in missed {  // from the back, so the places hold
            let column = columns[c], at = x(column)
            // Not one that a chord with no heads of its own may stand for.
            if [after - 1, after].contains(where: { chords.indices.contains($0) && paired[$0] == nil && abs(chords[$0].x - at) < 3 * unit }) { continue }
            let lengths = column.compactMap(\.inkLength)
            guard let ink = lengths.max(by: { a, b in lengths.filter { $0 == a }.count < lengths.filter { $0 == b }.count }), var rhythm = StaffReader.inkRhythms[ink] else { continue }
            if flagged.contains(c), rhythm == "note_4" { rhythm = "note_8" }  // its flag was there, as a head
            let floor = after > 0 ? chords[after - 1].from : 0, end = after < chords.count ? chords[after].from : symbols.count
            var place = cuts.first { $0.at > floor && $0.at < end && $0.x > at }?.at ?? end
            while place == symbols.count, place > 0, cuts.contains(where: { $0.at == place - 1 && $0.x > at }) { place -= 1 }
            let like = symbols[after < chords.count ? chords[after].from : chords[after - 1].from]
            var new: [StaffSymbol] = []
            for h in column.sorted(by: { (low($0) ? 0 : 1, step($0)) > (low($1) ? 0 : 1, step($1)) }) {
                let letter = Array("CDEFGAB")[((step(h) % 7) + 7) % 7]
                var n = like
                n.rhythm = rhythm; n.pitch = "\(letter)\(step(h) >= 0 ? step(h) / 7 : (step(h) - 6) / 7)"
                n.lift = alters[letter].map { $0 < 0 ? "b" : "#" } ?? "N"
                n.position = staff.isGrandStaff && h.lower ? "lower" : "upper"
                n.liftOdds = nil; n.rhythmOdds = 0.3; n.articulation = "_"; n.slur = "_"
                if let p = staff.staffPoint(page: h.page) { n.x = Float(p.x); n.y = Float(p.y) }
                if !new.isEmpty { new.append(Self.chordMark(like: n)) }
                new.append(n)
            }
            if ProcessInfo.processInfo.environment["HC_COLUMNS"] != nil { print("  missed chord: staff \(staff.index) x \(Int(at)) \(new.filter { $0.rhythm != "chord" }.map(\.pitch)) \(rhythm)") }
            // With a chord missed after it, the chord before was stretched to fill the bar: its ink says how long it is
            // (83's D flat, two beats read as four).
            if after > 0, let j = paired[after - 1], missed.filter({ $0.after == after }).count == 1 {
                let from = chords[after - 1].from, stop = cuts.first { $0.at > from && $0.at < place }?.at ?? place
                let held = (from ..< stop).filter { symbols[$0].rhythm.hasPrefix("note") }
                let inks = columns[j].filter { !$0.lower }.compactMap(\.inkLength)
                if inks.count == 2, inks[0] == inks[1], let to = StaffReader.inkRhythms[inks[0]], !held.isEmpty,
                   held.allSatisfy({ Melody.duration(of: symbols[$0].rhythm) == inks[0] + ink }) {
                    for k in held { out[k].rhythm = to }
                    place = stop  // before the barline that closed the full bar
                }
            }
            out.insert(contentsOf: new, at: place)
        }
        return out
    }

    /// A chord homr read without its treble or its bass, though the noteheads stand there (384's G over E, 506's and
    /// 108's last), or with one note on no head where two heads stand (236's held F over C, read D): the heads go in.
    /// And a lone rest where a single notehead stands (499's C sharp, on a staff of its own).
    func notesForEmptyHalves(_ symbols: [StaffSymbol], on staff: StaffImage, bassStaff: Bool, fifths: Int) -> [StaffSymbol] {
        guard !staff.noteheads.isEmpty else { return symbols }
        let tonic = Self.tonic(fifths: fifths), alters = Melody.keyAlters(fifths: fifths)
        var groups: [[Int]] = [], joining = false
        for (i, s) in symbols.enumerated() {
            if s.rhythm == "chord" { joining = true; continue }
            if joining, !groups.isEmpty { groups[groups.count - 1].append(i) } else { groups.append([i]) }
            joining = false
        }
        let timed = { (i: Int) in symbols[i].rhythm.hasPrefix("note") || symbols[i].rhythm.hasPrefix("rest") }
        let pageX = { (i: Int) in staff.pagePoint(x: Double(symbols[i].x), y: Double(symbols[i].y)).map { Double($0.x) } }
        func middle(_ g: [Int]) -> Double? {
            let notes = g.filter { symbols[$0].rhythm.hasPrefix("note") }
            let xs = (notes.isEmpty ? g.filter(timed) : notes).compactMap(pageX).sorted()
            return xs.isEmpty ? nil : xs[xs.count / 2]
        }
        let chords = groups.filter { $0.contains(where: timed) }.compactMap { g in middle(g).map { (group: g, x: $0) } }
        let printed = symbols.filter { $0.rhythm.hasPrefix("note") }.count  // (few: words read as a staff, 424)
        // The heads whose shapes agree with their places, each with the chord it stands nearest.
        var beside: [Int: [StaffImage.Notehead]] = [:]
        func sure(_ h: StaffImage.Notehead) -> Bool { h.stem != 0 || h.looksHollow }
        for h in staff.noteheads where (-2...12).contains(h.position) {
            guard let k = chords.indices.min(by: { abs(chords[$0].x - h.page.x) < abs(chords[$1].x - h.page.x) }),
                  abs(chords[k].x - h.page.x) < Self.reach * h.unit,
                  degree(h.crop) == ((Self.step(h, bass: h.lower || bassStaff) - tonic) % 7 + 7) % 7 else { continue }
            beside[k, default: []].append(h)
        }
        var out = symbols, added: [(after: Int, notes: [StaffSymbol])] = []
        for (k, c) in chords.enumerated() {
            guard let here = beside[k] else { continue }
            func put(_ s: StaffSymbol, on h: StaffImage.Notehead, _ rhythm: String) -> StaffSymbol {
                let step = Self.step(h, bass: h.lower || bassStaff), letter = Array("CDEFGAB")[((step % 7) + 7) % 7]
                var n = s
                n.rhythm = rhythm
                n.pitch = "\(letter)\(step >= 0 ? step / 7 : (step - 6) / 7)"
                n.lift = alters[letter].map { $0 < 0 ? "b" : "#" } ?? "N"
                n.position = staff.isGrandStaff && h.lower ? "lower" : "upper"
                n.liftOdds = nil; n.rhythmOdds = 0.3; n.articulation = "_"; n.slur = s.rhythm.hasPrefix("note") ? s.slur : "_"
                if let at = staff.staffPoint(page: h.page) { n.x = Float(at.x); n.y = Float(at.y) }
                return n
            }
            let notes = c.group.filter { symbols[$0].rhythm.hasPrefix("note") }
            if notes.isEmpty {
                // (Not the line's last: a rest by the end barline and the fold, whose ink can pass for a head. 117's, held as a chord.)
                guard !staff.isGrandStaff, printed >= 6, k < chords.count - 1, c.group.filter(timed).count == 1, let r = c.group.first(where: timed), here.count == 1, sure(here[0]),
                      let ink = here[0].inkLength, let rhythm = StaffReader.inkRhythms[ink] else { continue }
                out[r] = put(symbols[r], on: here[0], rhythm)
                continue
            }
            guard staff.isGrandStaff else { continue }
            for lower in [false, true] {
                let heads = here.filter { $0.lower == lower }.sorted { $0.position > $1.position }
                let own = c.group.filter { timed($0) && symbols[$0].position.hasPrefix("lower") == lower }
                let pitched = own.filter { symbols[$0].rhythm.hasPrefix("note") && Melody.step(pitch: symbols[$0].pitch) != nil }
                guard heads.count == 2, heads.contains(where: sure), (heads[0].stem == 0) == (heads[1].stem == 0), notes.count > pitched.count else { continue }
                let steps = Set(heads.map { Self.step($0, bass: lower) })
                // Two heads and one note on neither, or no note.
                // Not another chord's heads: it has the notes and no heads. The reader puts a chord a little off, or a bass
                // note as far back as three chords before (500's B flat, beside a chord with that chord's own heads).
                func theirs(_ o: Int) -> Bool {
                    guard abs(chords[o].x - c.x) < 6 * heads[0].unit else { return false }
                    let read = Set(chords[o].group.filter { symbols[$0].rhythm.hasPrefix("note") && symbols[$0].position.hasPrefix("lower") == lower }
                        .compactMap { Melody.step(pitch: symbols[$0].pitch) })
                    let has = Set((beside[o] ?? []).filter { $0.lower == lower }.map { Self.step($0, bass: lower) })
                    return !read.isDisjoint(with: steps) && read.isDisjoint(with: has)
                }
                guard !chords.indices.contains(where: { $0 != k && theirs($0) }) else { continue }
                guard pitched.count <= 1, pitched.allSatisfy({ !steps.contains(Melody.step(pitch: symbols[$0].pitch)!) }) else { continue }
                let other = notes.filter { !own.contains($0) }
                guard let like = pitched.first ?? own.first(where: { symbols[$0].rhythm.hasPrefix("note") }) ?? other.first else { continue }
                // As long as the rest of the chord, unless the ink says otherwise and is sure.
                let rhythm = symbols[like].rhythm
                let new = heads.map { put(symbols[like], on: $0, rhythm) }
                if let first = own.first(where: { symbols[$0].rhythm.hasPrefix("note") }) ?? own.first {
                    out[first] = new[0]
                    added.append((first, [Self.chordMark(like: new[1]), new[1]]))
                } else if let last = c.group.last {
                    added.append((last, new.flatMap { [Self.chordMark(like: $0), $0] }))
                }
            }
        }
        for a in added.sorted(by: { $0.after > $1.after }) { out.insert(contentsOf: a.notes, at: a.after + 1) }
        return out
    }

    /// A soprano note held too long over the one after it, which was then never hummed (256, 477, 517): where the next
    /// note's own stem goes up it is the soprano's, and what it sings over ends there. (The alto moving under a held
    /// soprano has its stem down.)
    func letGo(_ notes: inout [Melody.Note], on staff: StaffImage) {
        guard !staff.noteheads.isEmpty else { return }
        func stems(_ n: Melody.Note) -> [Int] {
            guard let at = staff.pagePoint(x: Double(n.x), y: Double(n.y)), let step = n.step else { return [] }
            return staff.noteheads.filter { !$0.lower && Self.step($0, bass: false) == step && abs($0.page.x - at.x) < Self.reach * $0.unit }.map(\.stem)
        }
        for i in notes.indices where notes[i].staff == staff.index && notes[i].midi != nil && notes[i].isUpperStaff {
            let s = stems(notes[i])
            guard s.contains(1), !s.contains(-1),
                  !notes.contains(where: { $0.staff == staff.index && $0.start == notes[i].start && $0.isUpperStaff && $0.midi != nil && stems($0).contains(-1) }) else { continue }
            // Nor one read twice: the next chord's note stands on the same head (97's G).
            guard let here = staff.pagePoint(x: Double(notes[i].x), y: Double(notes[i].y))?.x,
                  !notes.contains(where: { n in
                      n.staff == staff.index && n.isUpperStaff && n.start > notes[i].start && n.step == notes[i].step
                          && staff.pagePoint(x: Double(n.x), y: Double(n.y)).map { abs($0.x - here) < staff.noteheads[0].unit } == true
                  }) else { continue }
            for j in notes.indices where notes[j].staff == staff.index && notes[j].isUpperStaff && notes[j].midi != nil && notes[j].start < notes[i].start
                && notes[i].start < notes[j].start + notes[j].duration && !stems(notes[j]).contains(-1) {
                // Its own head, not one of the chord it sings over (97's G, read again beside the held chord).
                guard let a = staff.pagePoint(x: Double(notes[i].x), y: Double(notes[i].y))?.x, let b = staff.pagePoint(x: Double(notes[j].x), y: Double(notes[j].y))?.x,
                      staff.noteheads.contains(where: { !$0.lower && $0.stem == 1 && Self.step($0, bass: false) == notes[i].step
                          && abs($0.page.x - a) < Self.reach * $0.unit && abs($0.page.x - a) < abs($0.page.x - b) }) else { continue }
                notes[j].duration = notes[i].start - notes[j].start
            }
        }
    }

    /// homr's "chord" token, joining the symbol after it to the one before.
    private static func chordMark(like s: StaffSymbol) -> StaffSymbol {
        var c = s
        c.rhythm = "chord"; c.pitch = "."; c.lift = "."; c.position = "."; c.slur = "."; c.articulation = "."
        c.liftOdds = nil
        return c
    }

    /// A note homr gave a rhythm but no pitch (544's tenor sixteenths above the bass): it takes
    /// the notehead nearest where the reader looked, among those across from it that no other
    /// note of its chord sits on, if that notehead's shape agrees with where it sits. Left
    /// unpitched, the part splitter gives its part the other chord note's pitch.
    private func pitch(_ note: inout Melody.Note, among notes: [Melody.Note], on staff: StaffImage,
                       bassStaff: Bool, fifths: Int, tonic: Int) -> Bool {
        guard note.y.isFinite, let at = staff.pagePoint(x: Double(note.x), y: Double(note.y)) else { return false }
        let bass = !note.isUpperStaff || bassStaff
        var taken = Set<Int>()
        for other in notes where other.start == note.start && !other.unpitched {
            if (!other.isUpperStaff || bassStaff) == bass, let s = other.step { taken.insert(s) }
        }
        let here = staff.noteheads.filter {
            ($0.lower || bassStaff) == bass && abs($0.page.x - at.x) < Self.reach * $0.unit
                && !taken.contains(Self.step($0, bass: bass))
        }
        guard let head = here.min(by: { abs($0.page.y - at.y) < abs($1.page.y - at.y) }),
              abs(head.page.y - at.y) < 2 * head.unit,
              let shape = degree(head.crop) else { return false }
        let s = Self.step(head, bass: bass)
        guard shape == ((s - tonic) % 7 + 7) % 7 else { return false }
        note.step = s
        note.midi = Melody.midi(step: s, fifths: fifths)
        note.unpitched = false
        return true
    }
}
