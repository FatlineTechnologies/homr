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

    /// The tonic's letter (C D E F G A B = 0–6) of a major key with this many fifths.
    static func tonic(fifths: Int) -> Int { ((fifths * 4) % 7 + 7) % 7 }

    /// Moves the notes of one staff onto their noteheads where shape and staff position agree.
    /// `bassStaff`: a separate staff in bass clef. Returns how many notes moved.
    @discardableResult
    func correct(_ notes: inout [Melody.Note], on staff: StaffImage, bassStaff: Bool, fifths: Int) -> Int {
        guard !staff.noteheads.isEmpty else { return 0 }
        let tonic = Self.tonic(fifths: fifths)
        var moved = 0
        for i in notes.indices where notes[i].unpitched {
            if pitch(&notes[i], among: notes, on: staff, bassStaff: bassStaff, fifths: fifths, tonic: tonic) { moved += 1 }
        }
        for i in notes.indices {
            guard notes[i].midi != nil, !notes[i].unpitched, let written = notes[i].step,
                  let at = staff.pagePoint(x: Double(notes[i].x), y: Double(notes[i].y)) else { continue }
            let bass = !notes[i].isUpperStaff || bassStaff
            let here = staff.noteheads.filter { ($0.lower || bassStaff) == bass && abs($0.page.x - at.x) < Self.reach * $0.unit }
            let steps = here.map { Self.step($0, bass: bass) }
            // A notehead right where the reader put the note: nothing to do.
            guard !steps.contains(written) else { continue }
            // Noteheads another note of the same chord sits on are that note's (a missed head
            // would otherwise send the melody onto the alto's).
            var taken = Set<Int>()
            for j in notes.indices where j != i && notes[j].start == notes[i].start {
                let otherBass = !notes[j].isUpperStaff || bassStaff
                if otherBass == bass, let s = notes[j].step { taken.insert(s) }
            }
            var best: Int?
            for (k, s) in steps.enumerated() where abs(s - written) <= 2 && !taken.contains(s) {
                if best == nil || abs(s - written) < abs(steps[best!] - written) { best = k }
            }
            guard let k = best, let shape = degree(here[k].crop),
                  shape == ((steps[k] - tonic) % 7 + 7) % 7 else { continue }
            notes[i].step = steps[k]
            notes[i].midi = Melody.midi(step: steps[k], fifths: fifths)
            moved += 1
        }
        return moved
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
