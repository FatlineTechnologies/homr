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
        var step: Int? = nil     // letter and octave as written: octave × 7 + C D E F G A B (0–6)
        var unpitched = false    // a note homr gave a rhythm but no pitch (midi is nil, yet not a rest)
        var slur = "."           // homr's slur mark: slurStart, slurStop, slurStart_slurStop or none
        var bar = 0              // barlines before it on its staff; once the bars are fitted, its bar in `Parts.bars`
        var chord = 0            // which of its staff's chords it was read in
        var rhythmOdds: Float = 1  // as its symbol's
        var unsaid = false       // homr gave it no accidental: the key's was put in
        var sureNatural = false  // natural against the key, and surely so (`naturalThreshold`)
        // For the sheet music (`ScoreBuilder`); nothing hummed goes by them but the hold.
        var fermata = false        // printed over it; once the parts are made, on both staffs' chord
        var page: CGPoint? = nil   // the middle of its notehead on the photo (`StaffReader.parts`)
        /// A tie from this note: homr reads ties as slurs, so a slur to the same pitch.
        func tied(to next: Note) -> Bool {
            slur.hasPrefix("slurStart") && next.slur.hasSuffix("slurStop") && midi != nil && midi == next.midi
        }
        var isUpperStaff: Bool { !position.hasPrefix("lower") }
    }

    struct Parts {
        var soprano: [Note] = [], alto: [Note] = [], tenor: [Note] = [], bass: [Note] = []
        /// The key the notes were read in (fifths), when there was one.
        var fifths: Int? = nil
        /// The bars the notes stand in, when the hymn's bar is known (`BarFitter`).
        var bars: [BarFitter.Bar] = []
    }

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

    /// MIDI number of a pitch token (`A4`) with homr's lift (`#`, `b`, `N`, `_` = none).
    /// `alter` (in semitones) overrides the lift, e.g. from the key signature.
    static func midi(pitch: String, lift: String, alter: Int? = nil) -> Int? {
        guard let letter = pitch.first, let octave = Int(pitch.dropFirst()) else { return nil }
        let steps: [Character: Int] = ["C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11]
        guard let step = steps[letter] else { return nil }
        return (octave + 1) * 12 + step + (alter ?? liftAlter[lift] ?? 0)
    }
    static let liftAlter: [String: Int] = ["#": 1, "##": 2, "b": -1, "bb": -2, "N": 0]

    /// Letter and octave of a pitch token (`A4`) as one number, octave × 7 + C D E F G A B (0–6).
    static func step(pitch: String) -> Int? {
        guard let letter = pitch.first, let octave = Int(pitch.dropFirst()),
              let i = Array("CDEFGAB").firstIndex(of: letter) else { return nil }
        return octave * 7 + i
    }

    /// MIDI number of a step (as `step(pitch:)`) in a key (fifths), taking the key signature.
    static func midi(step: Int, fifths: Int) -> Int {
        let octave = step >= 0 ? step / 7 : (step - 6) / 7, i = step - octave * 7
        let letter = Array("CDEFGAB")[i]
        return (octave + 1) * 12 + [0, 2, 4, 5, 7, 9, 11][i] + (keyAlters(fifths: fifths)[letter] ?? 0)
    }

    /// How to spell notes homr gives without an accidental (lift `_`). homr's lift usually
    /// includes the key signature already (a B in F major comes as `B4 b`), but it misses some.
    struct Spelling: OptionSet {
        let rawValue: Int
        /// A note with no lift takes the key signature.
        static let keySignature = Spelling(rawValue: 1)
        /// ...or an accidental earlier in the bar on the same line or space.
        static let barAccidentals = Spelling(rawValue: 2)
        /// A note with no lift takes the key signature only if the decoder gave the key's
        /// accidental at least `unsureThreshold` (homr's `_` is usually a real natural:
        /// hymn 618's B naturals come with P(b) = 0.000, its missed flats with 0.2–0.4; on 116
        /// book photos every printed natural was under 0.005 and 424's missed B flat had 0.08,
        /// so 0.05, not the 0.2 it was: Dec 22 2026).
        static let keyWhenUnsure = Spelling(rawValue: 4)
        static let all: Spelling = [.keySignature, .barAccidentals]
        /// The best on the answer key (Nov 23 2026): 427 +1 note, 663 +2, 618 unchanged.
        /// Plain `.keySignature` lost 618's B naturals; `.barAccidentals` cost 427 notes.
        static let standard: Spelling = [.keyWhenUnsure]
    }
    static let unsureThreshold: Float = 0.05
    /// Below this the natural is surely printed: on 217 book photos the 15 bars where one was had under 0.0097, and the ones
    /// with none 0.0115 and up (Dec 31 2026).
    static let naturalThreshold: Float = 0.01

    private static func surelyNatural(_ s: StaffSymbol, _ keyAlter: [Character: Int]) -> Bool {
        guard let letter = s.pitch.first, let a = keyAlter[letter], let odds = s.liftOdds else { return false }
        return (odds[a < 0 ? "b" : "#"] ?? 0) < naturalThreshold
    }

    /// The pitch of a line or space without the key signature.
    static func plain(step: Int) -> Int { midi(step: step, fifths: 0) }

    /// A printed natural lasts to the barline: a note after it on its line or space, where homr gave no accidental and the key's
    /// was put in, is natural too (117's second D in the bar). A flat or sharp homr read itself stands.
    static func carryNaturals(_ notes: inout [Note]) {
        for i in notes.indices where notes[i].unsaid {
            guard let step = notes[i].step, notes[i].midi != nil, notes[i].midi != plain(step: step),
                  let before = notes.filter({ $0.staff == notes[i].staff && $0.bar == notes[i].bar && $0.isUpperStaff == notes[i].isUpperStaff
                      && !$0.unsaid && $0.step == step && $0.midi != nil && $0.start < notes[i].start }).max(by: { $0.start < $1.start }),
                  before.sureNatural, before.midi == plain(step: step) else { continue }
            notes[i].midi = before.midi
        }
    }

    /// Semitones the key signature gives each letter: `fifths` < 0 flats (B E A D G C F), > 0 sharps.
    static func keyAlters(fifths: Int) -> [Character: Int] {
        let order: [Character] = fifths < 0 ? ["B", "E", "A", "D", "G", "C", "F"] : ["F", "C", "G", "D", "A", "E", "B"]
        var out: [Character: Int] = [:]
        for letter in order.prefix(min(abs(fifths), 7)) { out[letter] = fifths < 0 ? -1 : 1 }
        return out
    }

    /// Key signature (in fifths) of a major key by its name, as a pitch code gives it ("E♭" → −3).
    static func fifths(keyName: String) -> Int? {
        let name = keyName.replacingOccurrences(of: "♭", with: "b").replacingOccurrences(of: "♯", with: "#")
        return ["C": 0, "G": 1, "D": 2, "A": 3, "E": 4, "B": 5, "F#": 6, "C#": 7,
                "F": -1, "Bb": -2, "Eb": -3, "Ab": -4, "Db": -5, "Gb": -6, "Cb": -7][name]
    }

    /// The key to read with, in fifths: the pitch code's, except where the code was misread in a
    /// way the key signature shows. Text recognition reads the printed "E♭" as "B" (116 in Hymns
    /// for Worship, Dec 9 2026: "B-4-DO" over three flats). B's five sharps and E♭'s three flats
    /// are too far apart for a key signature misread, so the signature wins then. So does a key
    /// signature of the code's letter's other key, seven fifths away: the code's flat or sharp
    /// was lost or made up (120, Dec 11 2026: a faint "A♭-4-SOL↓" read as "A" over four flats;
    /// on no other of the 148 coded photos is homr's key signature seven fifths off the code).
    ///
    /// `shapes`: the key the shape notes show, given only when they are sure of it
    /// (`StaffReader.shapeKey(sure:)`). If its keynote is another letter than the code's, the
    /// code's letter was misread: 251's "D♭-4-DO" as "C-4-DO" (Dec 22 2026), the whole hymn hummed
    /// in the wrong key with D, E, A and B natural in it.
    static func codeFifths(keyName: String, signature: Int?, shapes: Int? = nil) -> Int? {
        guard let code = fifths(keyName: keyName) else { return nil }
        if let shapes, ShapeCheck.tonic(fifths: shapes) != ShapeCheck.tonic(fifths: code) { return shapes }
        if code == 5 && signature == -3 { return -3 }
        if let signature, abs(signature - code) == 7 { return signature }
        return code
    }

    /// True if the staff's first clef is a bass (F) clef.
    static func isBassClef(_ symbols: [StaffSymbol]) -> Bool {
        symbols.first { $0.rhythm.hasPrefix("clef_") }?.rhythm.hasPrefix("clef_F") ?? false
    }

    /// The key (fifths) for a keynote letter (C D E F G A B = 0–6) the shape notes voted for, when
    /// there's no pitch code. Two keys share each letter, one in sharps and one in flats (A and
    /// A♭, E and E♭): `reads`, the key signatures homr read off the staves, choose the one read
    /// most where any names a key of that letter (homr gets the count wrong far more often than
    /// the key: 423's A♭ read as 1 and −2); else the one hymnals use most.
    static func shapeKey(letter: Int, reads: [Int]) -> Int {
        let natural = [0, 2, 4, -1, 1, 3, 5][letter]
        let keys = [natural, natural - 7, natural + 7].filter { (-7...7).contains($0) }
        var hits: [Int: Int] = [:]
        for r in reads where keys.contains(r) { hits[r, default: 0] += 1 }
        if let best = hits.max(by: { $0.value != $1.value ? $0.value < $1.value : abs($0.key) > abs($1.key) }) { return best.key }
        // None names one, but every read is in flats (or every one in sharps): homr miscounts
        // more than it mistakes flats for sharps (435's D♭ read as 1 and 3 flats). A read of none,
        // or of both kinds, says nothing: three flat keys were read with sharps or naturals.
        if let first = reads.first, first != 0, reads.allSatisfy({ ($0 < 0) == (first < 0) && $0 != 0 }) {
            let side = keys.filter { $0 != 0 && ($0 < 0) == (first < 0) }
            if side.count == 1 { return side[0] }
        }
        return Self.commonKeys[letter]
    }

    /// The key of each keynote letter hymnals use most: C, D, E♭, F, G, A♭, B♭.
    static let commonKeys = [0, 2, -3, -1, 1, -4, -2]

    /// The key signature homr read most often across a hymn's staves (in fifths), if any.
    static func commonKey(_ staves: [[StaffSymbol]]) -> Int? {
        var count: [Int: Int] = [:], first: [Int: Int] = [:]
        for (i, symbols) in staves.enumerated() {
            for s in symbols where s.rhythm.hasPrefix("keySignature_") {
                if let k = Int(s.rhythm.dropFirst("keySignature_".count)) {
                    count[k, default: 0] += 1; first[k] = first[k] ?? i
                }
            }
        }
        return count.max { a, b in a.value != b.value ? a.value < b.value : first[a.key]! > first[b.key]! }?.key
    }

    /// The staff's notes and rests with their start times. On a single (not grand) staff homr
    /// keeps only the upper voices, so pass `grandStaff: false` for those. `key` (fifths)
    /// replaces the key signatures homr read on this staff, e.g. the hymn's common key.
    static func notes(_ symbols: [StaffSymbol], grandStaff: Bool, staff: Int = 0,
                      key: Int? = nil, spelling: Spelling = .standard) -> [Note] {
        // A key signature misread: the decoder's odds for each note's flat or sharp follow the key
        // it read, so with the wrong one they never reach `unsureThreshold`. On 622 (second
        // songbook) it read one sharp, then none, for four flats, and every E♭, A♭, B♭ and D♭
        // came out natural (Dec 7 2026). If the staff's key signature as read isn't the given
        // key, a note with no lift takes the given key's signature, and so does one whose lift is
        // only the misread key's (622's F♯s, from the one sharp it read).
        var spelling = spelling, symbols = symbols
        if let key, let read = symbols.lazy.compactMap({ s in
            s.rhythm.hasPrefix("keySignature_") ? Int(s.rhythm.dropFirst("keySignature_".count)) : nil }).first, read != key {
            spelling.remove(.keyWhenUnsure)
            spelling.insert(.keySignature)
            let wrong = keyAlters(fifths: read), right = keyAlters(fifths: key)
            for i in symbols.indices where symbols[i].rhythm.hasPrefix("note") {
                guard let letter = symbols[i].pitch.first, let a = liftAlter[symbols[i].lift], a != 0,
                      wrong[letter] == a, right[letter] != a else { continue }
                symbols[i].lift = "_"
            }
        }
        return timed(symbols, grandStaff: grandStaff, staff: staff, key: key, spelling: spelling).notes
    }

    /// When each barline on the staff comes, timed as `notes` times the notes.
    static func barlines(_ symbols: [StaffSymbol], grandStaff: Bool) -> [Rational] {
        timed(symbols, grandStaff: grandStaff).bars
    }

    /// The barlines and repeats themselves, one for each of `barlines`.
    static func barMarks(_ symbols: [StaffSymbol], grandStaff: Bool) -> [StaffSymbol] {
        chords(grandStaff ? symbols : symbols.filter { !$0.position.hasPrefix("lower") })
            .compactMap { $0.first { $0.rhythm.contains("barline") || $0.rhythm.hasPrefix("repeat") } }
    }

    private static func timed(_ symbols: [StaffSymbol], grandStaff: Bool, staff: Int = 0,
                              key: Int? = nil, spelling: Spelling = .standard) -> (notes: [Note], bars: [Rational]) {
        let kept = grandStaff ? symbols : symbols.filter { !$0.position.hasPrefix("lower") }
        var out: [Note] = []
        var bars: [Rational] = []
        var clock = GroupClock()
        var measureStart = Rational(0)
        var lastIn: [String: [Int]] = [:]   // voice position -> its latest group's notes in `out`
        var chordEnds: [[Rational]] = []  // per `out` note: when each note of its chord ends
        var keyAlter = keyAlters(fifths: key ?? 0)
        var barAlter: [String: Int] = [:]   // "B4" -> semitones, from accidentals earlier in the bar
        func alter(_ s: StaffSymbol) -> Int? {
            if let a = liftAlter[s.lift] {
                if spelling.contains(.barAccidentals) { barAlter[s.pitch] = a }
                return a
            }
            if spelling.contains(.barAccidentals), let a = barAlter[s.pitch] { return a }
            if spelling.contains(.keySignature), let letter = s.pitch.first { return keyAlter[letter] ?? 0 }
            if spelling.contains(.keyWhenUnsure), let letter = s.pitch.first, let a = keyAlter[letter], let odds = s.liftOdds,
               (odds[a < 0 ? "b" : "#"] ?? 0) >= unsureThreshold { return a }
            return nil
        }
        for (chord, group) in chords(kept).enumerated() {
            if key == nil, let k = group.lazy.compactMap({ s in
                s.rhythm.hasPrefix("keySignature_") ? Int(s.rhythm.dropFirst("keySignature_".count)) : nil }).first {
                keyAlter = keyAlters(fifths: k)
            }
            let timed = group.compactMap { s -> (StaffSymbol, Rational)? in
                guard let d = duration(of: s.rhythm), d > Rational(0) else { return nil }
                return (s, d)
            }
            if !timed.isEmpty {
                // A slur's second note comes in as its first ends. On 387's "Thee" the soprano's
                // F slurs down to E♭ while the tenor's D♭ slurs to C, and the tenor's quarter,
                // sharing a stem with the bass's half, was read as a half: the chord waited for it
                // and the E♭ came a beat late (Dec 7 2026). If a note of this chord ends a slur and
                // a slur in the chord before ends now, a voice still held here ends now too: in
                // each position the clock would wait on, the held note a half or whole step from the
                // new one (the other half of its slur) is cut to end now. Not one on the same note:
                // on 1865 a tenor F held under a tie was cut, and the line lost a beat.
                let at = measureStart + clock.time
                let slurEndsNow = lastIn.values.joined().contains { out[$0].slur.hasPrefix("slurStart") && out[$0].start + out[$0].duration == at }
                if slurEndsNow, timed.contains(where: { $0.0.slur.hasSuffix("slurStop") }) {
                    for p in Set(timed.map(\.0.position)) where (clock.voiceFree[p] ?? Rational(0)) > clock.time {
                        let new = timed.filter { $0.0.position == p }.compactMap { s, _ in
                            s.rhythm.hasPrefix("note") ? midi(pitch: s.pitch, lift: s.lift, alter: alter(s)) : nil
                        }
                        let held = (lastIn[p] ?? []).filter { out[$0].midi != nil && out[$0].start + out[$0].duration > at }
                        let partner = held.compactMap { i in new.map { abs($0 - out[i].midi!) }.min().map { (i, $0) } }
                            .filter { (1...2).contains($0.1) }.min { $0.1 < $1.1 }
                        guard let (i, _) = partner else { continue }
                        let oldEnd = out[i].start + out[i].duration - measureStart
                        out[i].duration = at - out[i].start
                        if let k = clock.sounding.firstIndex(of: oldEnd) { clock.sounding.remove(at: k) }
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
                let now = measureStart + clock.time
                for i in Set(timed.flatMap { lastIn[$0.0.position] ?? [] }) where out[i].midi != nil {
                    let held = chordEnds[i].filter { $0 >= now }.count
                    if out[i].start + out[i].duration < now, held * 2 >= chordEnds[i].count { out[i].duration = now - out[i].start }
                }
                let ends = timed.map { now + $0.1 }
                for p in Set(timed.map(\.0.position)) { lastIn[p] = [] }
                for (s, d) in timed {
                    lastIn[s.position, default: []].append(out.count)
                    chordEnds.append(ends)
                    let alter = alter(s)
                    let m = s.rhythm.hasPrefix("rest") ? nil : midi(pitch: s.pitch, lift: s.lift, alter: alter)
                    out.append(Note(midi: m, start: measureStart + clock.time, duration: d, position: s.position,
                                    x: s.x, y: s.y, staff: staff, step: m == nil ? nil : step(pitch: s.pitch),
                                    unpitched: m == nil && !s.rhythm.hasPrefix("rest"), slur: s.slur,
                                    bar: bars.count, chord: chord, rhythmOdds: s.rhythmOdds ?? 1,
                                    unsaid: liftAlter[s.lift] == nil && alter != nil,
                                    sureNatural: m != nil && alter == nil && surelyNatural(s, keyAlter),
                                    fermata: s.articulation.contains("fermata")))
                }
                clock.advance(timed)
            }
            // A barline or repeat ends the measure: homr starts a new clock there.
            if group.contains(where: { $0.rhythm.contains("barline") || $0.rhythm.hasPrefix("repeat") }) {
                measureStart = measureStart + clock.end
                bars.append(measureStart)
                clock = GroupClock()
                barAlter = [:]
            }
        }
        return (out, bars)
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

/// A hymn's bar length and pickup in quarter-note beats, from where the music reader found the
/// barlines. The pitch code's beat count can't give these: it doesn't say which note gets the beat.
struct Meter: Codable, Equatable {
    var bar: Double
    var pickup: Double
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
