import Foundation

/// homr's symbols → timed notes → the four hymn parts.
/// Timing follows homr's MusicXML writer (`music_xml_generator.py`: chord grouping and its
/// GroupClock); the parts follow `scripts/compare-omr.py` (soprano = top note of the treble
/// staff, alto = its bottom note, tenor and bass likewise on the bass staff).
enum Melody {
    /// A note or rest. Times are in whole notes from the start of the staff.
    struct Note: Equatable {
        var midi: Int?           // nil: a rest
        var start: Rational
        var duration: Rational
        var position: String     // homr's voice: upper, upper2, lower, lower2
        var x: Float             // where on the staff image (decoder attention);
        var y: Float = .nan      //   StaffImage.pagePoint maps it to the photo
        var staff: Int = 0       // StaffImage.index of the staff it was read from
        var isUpperStaff: Bool { !position.hasPrefix("lower") }
    }

    struct Parts { var soprano: [Note] = [], alto: [Note] = [], tenor: [Note] = [], bass: [Note] = [] }

    // MARK: Symbols → notes

    /// Duration of a rhythm token such as `note_8.` or `rest_4` (Humdrum kern), in whole notes.
    /// Grace notes (`G`) take no time. As homr's `kern_to_symbol_duration`.
    static func duration(of rhythm: String) -> Rational? {
        guard rhythm.hasPrefix("note") || rhythm.hasPrefix("rest"),
              let kern = rhythm.split(separator: "_", maxSplits: 1).last.map(String.init), rhythm.contains("_")
        else { return nil }
        if kern.hasSuffix("m") { return Rational(1) } // multi-measure rest: one bar here
        let digits = kern.prefix { $0.isNumber }
        let base = Int(digits) ?? 4
        let dots = kern.filter { $0 == "." }.count
        if kern.contains("G") { return Rational(0) }
        if base == 0 { return Rational(1) }
        var d: Rational
        if base & (base - 1) == 0 {
            d = Rational(1, base)
        } else {                      // tuplet, e.g. 12 = eighth triplet
            var normal = 1
            while normal * 2 <= base { normal *= 2 }
            d = Rational(1, normal) * Rational(normal, base)
        }
        var add = d / Rational(2)
        for _ in 0..<dots { d = d + add; add = add / Rational(2) }
        return d
    }

    /// MIDI number of a pitch token (`A4`) with homr's lift (`#`, `b`, `N`, `_` = none). homr's
    /// lift already includes the key signature.
    static func midi(pitch: String, lift: String) -> Int? {
        guard let letter = pitch.first, let octave = Int(pitch.dropFirst()) else { return nil }
        let steps: [Character: Int] = ["C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11]
        guard let step = steps[letter] else { return nil }
        let alter = ["#": 1, "##": 2, "b": -1, "bb": -2][lift] ?? 0
        return (octave + 1) * 12 + step + alter
    }

    /// The staff's notes and rests with their start times. On a single (not grand) staff homr
    /// keeps only the upper voices, so pass `grandStaff: false` for those.
    static func notes(_ symbols: [StaffSymbol], grandStaff: Bool, staff: Int = 0) -> [Note] {
        let kept = grandStaff ? symbols : symbols.filter { !$0.position.hasPrefix("lower") }
        var out: [Note] = []
        var clock = GroupClock()
        var measureStart = Rational(0)
        for group in chords(kept) {
            let timed = group.compactMap { s -> (StaffSymbol, Rational)? in
                guard let d = duration(of: s.rhythm), d > Rational(0) else { return nil }
                return (s, d)
            }
            if !timed.isEmpty {
                clock.waitForVoices(timed)
                for (s, d) in timed {
                    let m = s.rhythm.hasPrefix("rest") ? nil : midi(pitch: s.pitch, lift: s.lift)
                    out.append(Note(midi: m, start: measureStart + clock.time, duration: d, position: s.position,
                                    x: s.x, y: s.y, staff: staff))
                }
                clock.advance(timed)
            }
            // A barline or repeat ends the measure: homr starts a new clock there.
            if group.contains(where: { $0.rhythm.contains("barline") || $0.rhythm.hasPrefix("repeat") }) {
                measureStart = measureStart + clock.end
                clock = GroupClock()
            }
        }
        return out
    }

    /// homr's `sort_token_chords`: a `chord` token joins the next symbol to the previous group.
    static func chords(_ symbols: [StaffSymbol]) -> [[StaffSymbol]] {
        var groups: [[StaffSymbol]] = []
        var joining = false
        for s in symbols {
            if s.rhythm == "chord" { joining = true; continue }
            if joining, !groups.isEmpty { groups[groups.count - 1].append(s) } else { groups.append([s]) }
            joining = false
        }
        return groups
    }

    /// homr's GroupClock: a group starts when the earliest still-sounding note ends, but not
    /// before the earlier notes of its own voices have ended.
    struct GroupClock {
        var time = Rational(0)
        var sounding: [Rational] = []
        var voiceFree: [String: Rational] = [:]

        /// When everything started so far has ended.
        var end: Rational { ([time] + sounding + Array(voiceFree.values)).max()! }

        mutating func waitForVoices(_ timed: [(StaffSymbol, Rational)]) {
            let free = timed.map { voiceFree[$0.0.position] ?? Rational(0) }.max() ?? Rational(0)
            if free > time { time = free }
            sounding.removeAll { $0 <= time }
        }

        mutating func advance(_ timed: [(StaffSymbol, Rational)]) {
            var shortest: [String: Rational] = [:]
            for (s, d) in timed { shortest[s.position] = min(d, shortest[s.position] ?? d) }
            for (p, d) in shortest { voiceFree[p] = time + d }
            sounding.append(contentsOf: timed.map { time + $0.1 })
            if let next = sounding.filter({ $0 > time }).min() { time = next }
            sounding.removeAll { $0 <= time }
        }
    }

    // MARK: Notes → parts

    /// Splits a staff's notes into the four hymn parts, as `scripts/compare-omr.py` does: at
    /// each moment, four different pitches are ordered high to low; otherwise the top and
    /// bottom note of the treble staff are soprano and alto, of the bass staff tenor and bass.
    /// A single note (unison, or one voice resting) counts for both parts of its staff.
    static func parts(_ notes: [Note]) -> Parts {
        var p = Parts()
        let starts = Set(notes.map(\.start)).sorted()
        for t in starts {
            let now = notes.filter { $0.start == t }
            var seen = Set<Int>()
            let pitched = now.filter { n in n.midi.map { seen.insert($0).inserted } ?? false }
                .sorted { $0.midi! > $1.midi! }
            if pitched.count == 4 {
                p.soprano.append(pitched[0]); p.alto.append(pitched[1]); p.tenor.append(pitched[2]); p.bass.append(pitched[3])
                continue
            }
            for upper in [true, false] {
                let staff = now.filter { $0.isUpperStaff == upper }
                guard let first = staff.first else { continue }
                let sorted = staff.filter { $0.midi != nil }.sorted { $0.midi! < $1.midi! }
                let hi = sorted.last ?? first, lo = sorted.first ?? first
                if upper { p.soprano.append(hi); p.alto.append(lo) } else { p.tenor.append(hi); p.bass.append(lo) }
            }
        }
        return p
    }
}

/// An exact fraction, for note times (triplets don't fit in binary floating point).
struct Rational: Comparable, Hashable, CustomStringConvertible {
    let num: Int, den: Int
    init(_ n: Int, _ d: Int = 1) {
        precondition(d != 0)
        let g = Rational.gcd(abs(n), abs(d))
        let s = d < 0 ? -1 : 1
        num = s * n / max(g, 1); den = s * d / max(g, 1)
    }
    static func gcd(_ a: Int, _ b: Int) -> Int { b == 0 ? a : gcd(b, a % b) }
    static func + (a: Rational, b: Rational) -> Rational { Rational(a.num * b.den + b.num * a.den, a.den * b.den) }
    static func - (a: Rational, b: Rational) -> Rational { Rational(a.num * b.den - b.num * a.den, a.den * b.den) }
    static func * (a: Rational, b: Rational) -> Rational { Rational(a.num * b.num, a.den * b.den) }
    static func / (a: Rational, b: Rational) -> Rational { Rational(a.num * b.den, a.den * b.num) }
    static func < (a: Rational, b: Rational) -> Bool { a.num * b.den < b.num * a.den }
    var double: Double { Double(num) / Double(den) }
    var description: String { den == 1 ? "\(num)" : "\(num)/\(den)" }
}
