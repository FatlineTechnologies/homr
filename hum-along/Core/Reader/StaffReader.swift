import CoreML
import Foundation

/// One symbol homr's decoder reads from a staff, as homr's `EncodedSymbol` holds it.
/// `x`, `y`: where on the 1280 × 256 staff image the decoder was looking (its attention).
struct StaffSymbol: Codable, Equatable {
    var rhythm: String
    var pitch: String
    var lift: String
    var articulation: String
    var slur: String
    var position: String
    var x: Float
    var y: Float
    /// The decoder's probability for each lift (`_`, `#`, `b`, `N`, …), when read by StaffReader.
    var liftOdds: [String: Float]? = nil
    /// The decoder's probability for the rhythm it chose: a length it wasn't sure of is changed sooner (`BarFitter`).
    var rhythmOdds: Float? = nil
}

/// Staff image → symbols: homr's transformer (encoder, then greedy decoding) on Core ML.
/// Models from `scripts/to-coreml.py`: `encoder-kv` (the encoder plus every cross-attention
/// key and value for the staff) and `decoder-step` (one symbol a step, caches kept as state).
final class StaffReader {
    static let width = 1280, height = 256
    static let cacheCount = 32

    let encoder: MLModel
    let vocab: Vocabulary
    /// The decoder, once for each staff that can be read at the same time, each with its own state.
    private final class Lane {
        let step: MLModel
        lazy var state: MLState = step.makeState()
        init(_ step: MLModel) { self.step = step }
    }
    private var idle: [Lane]
    private let free: DispatchSemaphore, lock = NSLock()
    /// How many staffs can be read at the same time.
    let lanes: Int
    /// Times each step, when set.
    var laps: Laps?

    /// `encoder`: encoder-kv. `steps`: decoder-step, loaded once for each staff to read at the same time.
    init(encoder: MLModel, steps: [MLModel], vocab: Vocabulary) {
        self.encoder = encoder; self.vocab = vocab
        idle = steps.map(Lane.init); lanes = steps.count
        free = DispatchSemaphore(value: steps.count)
    }
    convenience init(encoder: MLModel, step: MLModel, vocab: Vocabulary) { self.init(encoder: encoder, steps: [step], vocab: vocab) }

    /// From compiled models (`.mlmodelc`) and `homr-vocab.json` in one folder, e.g. the app bundle.
    /// Both on the CPU, as the accuracy score reads. The encoder on the Neural Engine took 1.3 s a staff on the iPhone 11 Pro Max
    /// against 0.1 s on its CPU, and saved only 0.03 s on a 13 Pro Max (Dec 25 2026).
    convenience init(directory: URL, encoderUnits: MLComputeUnits = .cpuOnly,
                     decoderUnits: MLComputeUnits = .cpuOnly, lanes: Int = 1) throws {
        func load(_ name: String, _ units: MLComputeUnits) throws -> MLModel {
            let config = MLModelConfiguration()
            config.computeUnits = units
            return try MLModel(contentsOf: directory.appendingPathComponent("\(name).mlmodelc"), configuration: config)
        }
        try self.init(encoder: load("encoder-kv", encoderUnits), steps: (0..<max(lanes, 1)).map { _ in try load("decoder-step", decoderUnits) },
                      vocab: Vocabulary(contentsOf: directory.appendingPathComponent("homr-vocab.json")))
    }

    /// `pixels`: 256 rows × 1280 grey, row-major, as homr's `prepare_staff_image` makes it.
    func read(pixels: [UInt8]) throws -> [StaffSymbol] {
        precondition(pixels.count == Self.width * Self.height, "staff image must be 1280 × 256")

        // homr's ConvertToArray: x / 255, then (x − 0.7931) / 0.1738.
        let input = try MLMultiArray(shape: [1, 1, 256, 1280], dataType: .float16)
        input.withUnsafeMutableBufferPointer(ofType: Float16.self) { p, _ in
            for i in 0..<pixels.count { p[i] = Float16((Float(pixels[i]) / 255 - 0.7931) / 0.1738) }
        }
        let begun = Date()
        let encoded = try encoder.prediction(from: MLDictionaryFeatureProvider(dictionary: ["input": input]))
        let ready = Date()
        laps?.add("staff seen", ready.timeIntervalSince(begun))

        free.wait()
        let lane = lock.withLock { idle.removeLast() }
        defer { lock.withLock { idle.append(lane) }; free.signal() }

        // The staff's cross-attention keys and values go into the step model's state. One state
        // for each loaded model's lifetime: making a second one for the same model crashes Core ML on
        // the CPU (macOS 26). Reusing it is safe: this overwrites every cross-attention cache,
        // each step writes its own self-attention slot, and the mask hides the slots after it.
        let state = lane.state
        for j in 0..<Self.cacheCount where j % 4 >= 2 {
            guard let src = encoded.featureValue(for: "cache_out\(j)")?.multiArrayValue else { throw ReaderError.missing("cache_out\(j)") }
            state.withMultiArray(for: "cache\(j)") { dst in copyCache(src, into: dst) }
        }

        var symbols: [StaffSymbol] = []
        var tokens = Tokens(rhythm: vocab.bos, nonote: vocab.nonote)
        for pos in 0..<vocab.max_seq_len {
            var input = try tokens.features()
            input["pos"] = try int32Array([1], Int32(pos))
            let out = try lane.step.prediction(from: MLDictionaryFeatureProvider(dictionary: input), using: state)
            let (symbol, next) = try decode(out)
            if next.rhythm == vocab.eos { break }
            symbols.append(symbol)
            tokens = next
        }
        laps?.add("symbols read", Date().timeIntervalSince(ready), times: symbols.count + 1)
        return symbols
    }

    /// Greedy: the highest logit of each output, as homr does.
    private func decode(_ out: MLFeatureProvider) throws -> (StaffSymbol, Tokens) {
        func argmax(_ name: String) throws -> Int {
            guard let a = out.featureValue(for: name)?.multiArrayValue else { throw ReaderError.missing(name) }
            return argmaxLastAxis(a)
        }
        let r = try argmax("out_rhythms"), p = try argmax("out_pitchs"), l = try argmax("out_lifts")
        let pos = try argmax("out_positions"), a = try argmax("out_articulations"), s = try argmax("out_slurs")
        var x = Float.nan, y = Float.nan
        if let att = out.featureValue(for: "attention")?.multiArrayValue, att.count >= 2 {
            x = att[0].floatValue; y = att[1].floatValue
        }
        var symbol = StaffSymbol(rhythm: vocab.rhythm[r], pitch: vocab.pitch[p], lift: vocab.lift[l],
                                 articulation: vocab.articulation[a], slur: vocab.slur[s],
                                 position: vocab.position[pos], x: x, y: y)
        if let lifts = out.featureValue(for: "out_lifts")?.multiArrayValue {
            let probs = softmaxLastAxis(lifts)
            symbol.liftOdds = Dictionary(uniqueKeysWithValues: zip(vocab.lift, probs))
        }
        if let rhythms = out.featureValue(for: "out_rhythms")?.multiArrayValue { symbol.rhythmOdds = softmaxLastAxis(rhythms)[r] }
        return (symbol, Tokens(rhythm: r, pitch: p, lift: l, articulation: a, slur: s))
    }

    /// The five tokens fed back into the decoder each step (homr doesn't feed back the position).
    private struct Tokens {
        var rhythm: Int, pitch: Int, lift: Int, articulation: Int, slur: Int
        init(rhythm: Int, nonote: Int) {
            self.rhythm = rhythm; pitch = nonote; lift = nonote; articulation = nonote; slur = nonote
        }
        init(rhythm: Int, pitch: Int, lift: Int, articulation: Int, slur: Int) {
            self.rhythm = rhythm; self.pitch = pitch; self.lift = lift; self.articulation = articulation; self.slur = slur
        }
        func features() throws -> [String: Any] {
            ["rhythms": try int32Array([1, 1], Int32(rhythm)), "pitchs": try int32Array([1, 1], Int32(pitch)),
             "lifts": try int32Array([1, 1], Int32(lift)), "articulations": try int32Array([1, 1], Int32(articulation)),
             "slurs": try int32Array([1, 1], Int32(slur))]
        }
    }
}

extension StaffReader {
    /// One staff from the page reader.
    func read(_ staff: StaffImage) throws -> [StaffSymbol] { try read(pixels: staff.pixels) }

    /// Every staff's symbols, by `StaffImage.index`. On a shape-note page (the noteheads' shapes
    /// agree on a keynote, as `shapeKey` asks) a staff may be read twice: as printed, and with its
    /// noteheads drawn round (`StaffImage.roundPixels`). homr learned on round notes: of the same
    /// 37 hymns printed both ways it read the first bars right on 62 of 74 pages in round notes
    /// and 34 of 74 in shape notes. But a head drawn wrong is a note read wrong, and on the book
    /// photos each way won on some pages (Dec 22 2026), so each staff keeps the reading that
    /// agrees better with its noteheads as printed (`ShapeCheck.agreement`). A staff whose printed
    /// reading already agrees isn't read again, and a first note is never given up for a worse or
    /// a later one (92's first chord, read as the bass's). `read`: a staff's symbols, printed or round.
    /// `lanes`: how many staffs `read` can take at the same time, each on a thread of its own. No staff's reading depends on
    /// another's, so it only saves time.
    static func symbols(_ staves: [StaffImage], shapes: ShapeCheck?, lanes: Int = 1,
                        read: (StaffImage, _ round: Bool) throws -> [StaffSymbol]) throws -> [Int: [StaffSymbol]] {
        var out: [Int: [StaffSymbol]] = [:]
        for (s, r) in zip(staves, try sideBySide(staves, lanes: lanes) { try read($0, false) }) { out[s.index] = r }
        guard let shapes, let k = shapes.keynote(staves.map { ($0, bassStaff($0, out[$0.index]!)) }),
              k.heads >= minKeynoteHeads, k.share >= minKeynoteShare else { return out }
        let doubted = staves.compactMap { s -> (staff: StaffImage, printed: (share: Double, first: Int, begins: Double))? in
            guard s.roundPixels != nil, !bassStaff(s, out[s.index]!),
                  let printed = shapes.agreement(out[s.index]!, on: s, keynote: k.letter), printed.share < agrees else { return nil }
            return (s, printed)
        }
        for ((s, printed), round) in zip(doubted, try sideBySide(doubted, lanes: lanes) { try read($0.staff, true) }) {
            if let a = shapes.agreement(round, on: s, keynote: k.letter), a.share > max(printed.share + roundMargin, roundLeast),
               a.first >= printed.first, a.begins < printed.begins + 2 { out[s.index] = round }
        }
        return out
    }

    /// `work` done on each of `items`, up to `lanes` at a time; the results in the items' order. The first error is thrown.
    private static func sideBySide<A, B>(_ items: [A], lanes: Int, _ work: (A) throws -> B) throws -> [B] {
        guard lanes > 1, items.count > 1 else { return try items.map(work) }
        var done = [Swift.Result<B, Error>?](repeating: nil, count: items.count), next = 0
        let lock = NSLock()
        DispatchQueue.concurrentPerform(iterations: min(lanes, items.count)) { _ in
            while let i = lock.withLock({ () -> Int? in defer { next += 1 }; return next < items.count ? next : nil }) {
                let result = Swift.Result { try autoreleasepool { try work(items[i]) } }
                lock.withLock { done[i] = result }
            }
        }
        return try done.map { try $0!.get() }
    }

    /// Read again under `agrees`; the round reading taken if it's `roundMargin` better and at least
    /// `roundLeast`. Of 0.8 to 0.97, 0.02 to 0.12 and 0.6 to 0.8, these did best on the book photos
    /// and the test sheets together (Dec 22 2026). `var` for hymn-check to try others.
    static var agrees = 0.8, roundMargin = 0.02, roundLeast = 0.6

    /// One staff, as `symbols` asks for it.
    func read(_ staff: StaffImage, round: Bool) throws -> [StaffSymbol] {
        try read(pixels: round ? staff.roundPixels ?? staff.pixels : staff.pixels)
    }

    /// Hymns for Worship has no C clefs: a C clef is a misread one, faint or cut at the photo's
    /// edge. Where the staff is alone in its line right under a lone treble staff, it is that
    /// line's bass staff (201's and 555's read as alto clefs); elsewhere it is left as read
    /// (427's bottom treble staff, cut by the photo, read as a tenor clef). A grand staff is a
    /// hymn's treble and bass, so a C clef on its upper staff is a treble clef and on its lower
    /// a bass clef (the old book's 468, Dec 8 2026: the treble read as an alto clef, and the
    /// melody came out a seventh low).
    static func hymnClefs(_ staves: [StaffImage], symbols: [Int: [StaffSymbol]]) -> [Int: [StaffSymbol]] {
        var out = symbols
        for s in staves where s.isGrandStaff {
            if let read = symbols[s.index], read.contains(where: { $0.rhythm.hasPrefix("clef_C") }) {
                out[s.index] = fromCClefs(read, upperIsTreble: true, on: s)
            }
        }
        let systems = Dictionary(grouping: staves, by: \.system).sorted { $0.key < $1.key }.map(\.value)
        func lone(_ s: [StaffImage]) -> Bool { s.count == 1 && !s[0].isGrandStaff }
        func clef(_ s: StaffImage) -> String? { symbols[s.index]?.first { $0.rhythm.hasPrefix("clef_") }?.rhythm }
        for (upper, lower) in zip(systems, systems.dropFirst()) where lone(upper) && lone(lower) {
            if clef(upper[0]) == "clef_G2", clef(lower[0])?.hasPrefix("clef_C") == true, let read = symbols[lower[0].index] {
                out[lower[0].index] = bassForCClefs(read)
            }
        }
        return out
    }

    /// Whole notes read for hollow half notes: on 555 a line of 3/4 came out with bars of five
    /// beats (whole note and quarter), the bass under it in step at three. In a bar longer than
    /// the hymn's usual bar (`commonBar`, from every staff's barlines) the whole notes become
    /// dotted halves or halves, whichever makes the bar exactly that long.
    ///
    /// `codeBeats`: the pitch code's beat count. Where the usual bar can't be one the code allows
    /// (`codeBar`'s quarter, half, dotted quarter or dotted half beats), each of those is tried
    /// and the one leaving the most bars whole is kept, if it leaves as many as the usual bar
    /// does: on 102 (Dec 11 2026, "D♭-2c-DO", 6/4) homr read tied and hollow halves as
    /// quarters, most bars came to five beats, and only a bar of six let the hollow ones grow.
    static func fittedBars(_ staves: [StaffImage], symbols: [Int: [StaffSymbol]], codeBeats: Int? = nil) -> [Int: [StaffSymbol]] {
        let bars = staves.compactMap { s in symbols[s.index].map { Melody.barlines($0, grandStaff: s.isGrandStaff) } }
        let change = fitsBars ? newMetre(staves, symbols: symbols) : nil
        guard let common = change?.after ?? commonBar(bars) ?? innerBar(bars, beats: codeBeats) else { return symbols }
        func fitted(_ usual: Rational) -> [Int: [StaffSymbol]] {
            var out = symbols
            for s in staves {
                if let read = symbols[s.index] {
                    var bar = usual
                    if let change {
                        // A line the bar changes inside has two: only `BarFitter` can tell which of them a bar should have.
                        if s.system == change.system, change.x.isFinite { continue }
                        if s.system < change.system { bar = change.before }
                    }
                    let inked = fitBarsByInk(fitWholeNotes(read, grandStaff: s.isGrandStaff, bar: bar), on: s, bar: bar)
                    let long = fitLongBars(inked, on: s, bar: bar)
                    out[s.index] = fitLeftoverBars(fitShortBars(long, on: s, bar: bar), on: s, bar: bar)
                }
            }
            return out
        }
        // How many barline-to-barline bars come out `bar` long.
        func whole(_ out: [Int: [StaffSymbol]], _ bar: Rational) -> Int {
            staves.reduce(0) { n, s in
                guard let read = out[s.index] else { return n }
                let ends = Melody.barlines(read, grandStaff: s.isGrandStaff)
                return n + zip(ends, ends.dropFirst()).filter { $1 - $0 == bar }.count
            }
        }
        let usual = fitted(common)
        guard change == nil, let beats = codeBeats, beats > 0 else { return usual }
        guard !codeAllows(common, beats: beats) else { return usual }
        let allowed = codeBars(beats)
        // A tie goes to the code: the usual bar is one it rules out.
        var best: (out: [Int: [StaffSymbol]], whole: Int)?
        for bar in allowed {
            let out = fitted(bar), n = whole(out, bar)
            if n > (best?.whole ?? -1) { best = (out, n) }
        }
        guard let best, best.whole >= whole(usual, common), best.whole > 0 else { return usual }
        return best.out
    }

    /// The rhythm check: a note's length from its ink (`StaffImage.Notehead.inkLength`: hollow
    /// or filled, stem, flags or beams, dot), as the shapes check its pitch. In a bar between two
    /// barlines that isn't the hymn's bar, the notes whose ink says another length than the reader
    /// read take the ink's: all of them, if that makes the bar whole, else the one note (or one
    /// chord's notes) whose change alone does, if only one does. A chord changes only as a whole. Bars that add up stay as read: the
    /// ink misses a thin flag or finds a stray dot now and then (on 30 of Trevor's photos it agreed
    /// with the reader on 80% of notes, most of the rest its misses), and only a bar that doesn't
    /// add up says the reader went wrong. Near the Cross (484): dotted quarters read as quarters.
    static func fitBarsByInk(_ symbols: [StaffSymbol], on staff: StaffImage, bar: Rational) -> [StaffSymbol] {
        let grandStaff = staff.isGrandStaff
        guard !staff.noteheads.isEmpty else { return symbols }
        var out = symbols
        let cuts = out.indices.filter { out[$0].rhythm.contains("barline") || out[$0].rhythm.hasPrefix("repeat") }
        func lengths(_ s: [StaffSymbol]) -> [Rational]? {
            let ends = Melody.barlines(s, grandStaff: grandStaff)
            guard ends.count == cuts.count else { return nil }
            return ends.indices.map { ends[$0] - ($0 == 0 ? Rational(0) : ends[$0 - 1]) }
        }
        guard var now = lengths(out) else { return symbols }
        let bassStaff = !grandStaff && symbols.first { $0.rhythm.hasPrefix("clef_") }?.rhythm.hasPrefix("clef_F") == true
        let rhythms: [Rational: String] = [Rational(1): "note_1", Rational(3, 4): "note_2.", Rational(1, 2): "note_2",
                                           Rational(3, 8): "note_4.", Rational(1, 4): "note_4", Rational(3, 16): "note_8.",
                                           Rational(1, 8): "note_8", Rational(3, 32): "note_16.", Rational(1, 16): "note_16"]
        // The ink's rhythm for a note, if its notehead (on its half, across from it, on its line or
        // space) says another length than the reader's.
        func inked(_ p: StaffSymbol) -> String? {
            guard p.rhythm.hasPrefix("note"), let read = Melody.duration(of: p.rhythm), let length = inkLength(p),
                  length != read else { return nil }
            // Never take flags away: a flag the ink missed (thin, or on a stem two voices share) is
            // its commonest mistake; one the reader saw is almost always there (618's sixteenths).
            func undotted(_ r: Rational, _ dotted: Bool) -> Rational { dotted ? r * Rational(2, 3) : r }
            let readBase = undotted(read, p.rhythm.contains(".")), inkBase = undotted(length, rhythms[length]?.contains(".") == true)
            if readBase <= Rational(1, 8), inkBase > readBase { return nil }
            return rhythms[length]
        }
        func inkLength(_ p: StaffSymbol) -> Rational? {
            guard p.rhythm.hasPrefix("note"), let step = Melody.step(pitch: p.pitch),
                  let at = staff.pagePoint(x: Double(p.x), y: Double(p.y)) else { return nil }
            let lower = grandStaff && p.position.hasPrefix("lower")
            let heads = staff.noteheads.filter { $0.lower == lower && abs($0.page.x - at.x) < $0.unit
                && ShapeCheck.step($0, bass: grandStaff ? lower : bassStaff) == step }
            return heads.count == 1 ? heads[0].inkLength : nil
        }
        for k in cuts.indices.dropFirst() where now[k] != bar {
            // The bar's notes the ink would change, by chord.
            // A chord changes only if the ink reads every one of its notes, all the same length (in
            // these hymns a chord's voices move together): one head misread (an accidental beside it
            // looks like a hollow head) would otherwise split the chord and cut the tune's note short.
            var chords: [[Int]] = []
            var joining = false
            for i in cuts[k - 1] + 1 ..< cuts[k] {
                if out[i].rhythm == "chord" { joining = true; continue }
                if joining, !chords.isEmpty { chords[chords.count - 1].append(i) } else { chords.append([i]) }
                joining = false
            }
            let groups: [[(Int, String)]] = chords.compactMap { c in
                let lengths = c.map { inkLength(out[$0]) }
                guard let first = lengths.first ?? nil, lengths.allSatisfy({ $0 == first }) else { return nil }
                let change = c.compactMap { i in inked(out[i]).map { (i, $0) } }
                return change.isEmpty ? nil : change
            }
            guard !groups.isEmpty else { continue }
            func applied(_ changes: [(Int, String)]) -> [StaffSymbol] {
                var t = out
                for (i, r) in changes { t[i].rhythm = r }
                return t
            }
            let all = applied(groups.flatMap { $0 })
            if let l = lengths(all), l[k] == bar { out = all; now = l; continue }
            let fits = groups.compactMap { g -> ([StaffSymbol], [Rational])? in
                let t = applied(g)
                guard let l = lengths(t), l[k] == bar else { return nil }
                return (t, l)
            }
            if fits.count == 1 { out = fits[0].0; now = fits[0].1 }
        }
        return out
    }

    /// The rhythm check's second pass (Dec 14 2026), for the bars nothing else made whole. A chord
    /// may take the ink's length though some of its heads' ink couldn't be read (`fitBarsByInk`
    /// asks for every one), and an eighth may lose a flag the ink doesn't see. First only chords
    /// where two heads or more could be read and all agree; if those don't do it, also ones where
    /// one could, or three or more agree against another. The fewest such chords (up to three)
    /// that make the bar whole change, if only one choice of that many does. Left alone: a line's
    /// last bar (hymnals split a bar between lines) and two neighbours that make one bar together
    /// (a double barline or repeat inside a bar).
    static func fitLeftoverBars(_ symbols: [StaffSymbol], on staff: StaffImage, bar: Rational) -> [StaffSymbol] {
        let grandStaff = staff.isGrandStaff
        guard !staff.noteheads.isEmpty else { return symbols }
        var out = symbols
        let cuts = out.indices.filter { out[$0].rhythm.contains("barline") || out[$0].rhythm.hasPrefix("repeat") }
        func lengths(_ s: [StaffSymbol]) -> [Rational]? {
            let ends = Melody.barlines(s, grandStaff: grandStaff)
            guard ends.count == cuts.count else { return nil }
            return ends.indices.map { ends[$0] - ($0 == 0 ? Rational(0) : ends[$0 - 1]) }
        }
        guard cuts.count > 2, var now = lengths(out) else { return symbols }
        let bass = bassStaff(staff, symbols)
        for k in 1 ..< cuts.count - 1 where now[k] != bar && now[k] > Rational(0) {
            if now[k] + now[k - 1] == bar || now[k] + now[k + 1] == bar { continue }
            var chords: [[Int]] = []
            var joining = false
            for i in cuts[k - 1] + 1 ..< cuts[k] {
                if out[i].rhythm == "chord" { joining = true; continue }
                if joining, !chords.isEmpty { chords[chords.count - 1].append(i) } else { chords.append([i]) }
                joining = false
            }
            for sure in [true, false] where now[k] != bar {
                // Per chord, the notes to change and the rhythm they take.
                let changes: [(notes: [Int], to: String, unflags: Bool)] = chords.compactMap { c in
                    let notes = c.filter { out[$0].rhythm.hasPrefix("note") }
                    let read = notes.compactMap { i in inkLength(of: out[i], on: staff, bassStaff: bass).map { (i, $0) } }
                    let votes = Dictionary(grouping: read.map(\.1)) { $0 }.mapValues(\.count)
                    guard let most = votes.values.max(), let ink = votes.first(where: { $0.value == most })?.key, let to = inkRhythms[ink],
                          sure ? most >= 2 && most == read.count : most == read.count || most >= 3 else { return nil }
                    // A note whose own ink isn't known is shortened only with a known one read the
                    // same: alone it may be a voice held over the others (dec8's 1944, a dotted half).
                    let known = Set(read.filter { $0.1 == ink }.map { out[$0.0].rhythm })
                    let change = notes.filter { i in
                        guard out[i].rhythm != to, let length = Melody.duration(of: out[i].rhythm) else { return false }
                        return length < ink || known.contains(out[i].rhythm)
                    }
                    // One head alone can't say a half is filled in: the hollow test misses some.
                    if most < 2, change.contains(where: { Melody.duration(of: out[$0].rhythm)! >= Rational(1, 2) }), ink < Rational(1, 2) { return nil }
                    // Nor take flags off in two chords at once (1944's beamed eighths, a beam missed).
                    let unflags = most < 2 && ink > Rational(1, 8) && change.contains { Melody.duration(of: out[$0].rhythm)! <= Rational(1, 8) }
                    return change.isEmpty ? nil : (change, to, unflags)
                }
                func applied(_ picks: [Int]) -> [StaffSymbol] {
                    var t = out
                    for p in picks { for i in changes[p].notes { t[i].rhythm = changes[p].to } }
                    return t
                }
                let n = changes.count
                for size in 1 ... 3 where size <= n {
                    var fits: [([StaffSymbol], [Rational])] = []
                    func pick(_ from: Int, _ picks: [Int]) {
                        if picks.count == size {
                            if size > 1, picks.contains(where: { changes[$0].unflags }) { return }
                            let t = applied(picks)
                            if let l = lengths(t), l[k] == bar { fits.append((t, l)) }
                            return
                        }
                        for p in from ..< n where n - p >= size - picks.count { pick(p + 1, picks + [p]) }
                    }
                    pick(0, [])
                    if fits.isEmpty { continue }
                    if fits.count == 1 { out = fits[0].0; now = fits[0].1 }
                    break
                }
            }
        }
        return out
    }

    /// The reader's rhythm for each length the ink can give.
    static let inkRhythms: [Rational: String] = [
        Rational(1): "note_1", Rational(3, 4): "note_2.", Rational(1, 2): "note_2", Rational(3, 8): "note_4.", Rational(1, 4): "note_4",
        Rational(3, 16): "note_8.", Rational(1, 8): "note_8", Rational(3, 32): "note_16.", Rational(1, 16): "note_16"]

    /// The ink's length for a note: its notehead's, the one across from it on its half of the
    /// staff and on its line or space (nil if there isn't just one, or its ink doesn't tell).
    static func inkLength(of p: StaffSymbol, on staff: StaffImage, bassStaff: Bool) -> Rational? {
        guard p.rhythm.hasPrefix("note"), let step = Melody.step(pitch: p.pitch),
              let at = staff.pagePoint(x: Double(p.x), y: Double(p.y)) else { return nil }
        let lower = staff.isGrandStaff && p.position.hasPrefix("lower")
        let heads = staff.noteheads.filter { $0.lower == lower && abs($0.page.x - at.x) < $0.unit
            && ShapeCheck.step($0, bass: staff.isGrandStaff ? lower : bassStaff) == step }
        return heads.count == 1 ? heads[0].inkLength : nil
    }

    /// Notes read too short: on a 172 phone scan a quarter-note chord read as sixteenths, and a
    /// hollow half-note chord as quarters, so the bars came up short and the melody fell behind
    /// the bass (Dec 7 2026). In a bar between two barlines shorter than the hymn's bar, one
    /// chord's notes of one length take a longer one (sixteenths eighths or quarters, eighths
    /// quarters; quarters halves and dotted quarters dotted halves only if their noteheads look
    /// hollow), if exactly one such change makes the bar whole.
    static func fitShortBars(_ symbols: [StaffSymbol], on staff: StaffImage, bar: Rational) -> [StaffSymbol] {
        let grandStaff = staff.isGrandStaff
        var out = symbols
        func barCuts(_ s: [StaffSymbol]) -> [Int] {
            s.indices.filter { s[$0].rhythm.contains("barline") || s[$0].rhythm.hasPrefix("repeat") }
        }
        var cuts = barCuts(out)
        func lengths(_ s: [StaffSymbol]) -> [Rational]? {
            let ends = Melody.barlines(s, grandStaff: grandStaff)
            guard ends.count == cuts.count else { return nil }
            return ends.indices.map { ends[$0] - ($0 == 0 ? Rational(0) : ends[$0 - 1]) }
        }
        guard var now = lengths(out) else { return symbols }
        let units = staff.noteheads.map(\.unit).sorted()
        let unit = units.isEmpty ? nil : units[units.count / 2]
        let longer: [String: [String]] = ["note_16": ["note_8", "note_4"], "note_16.": ["note_8", "note_4"], "note_8.": ["note_4."],
                                          "note_8": ["note_4"], "note_4": ["note_2"], "note_4.": ["note_2."]]
        let needsHollow: Set<String> = ["note_4", "note_4."]
        // The noteheads on the staff across from the notes (the reader's point for a note can sit
        // a space or more off its head), on their half of a grand staff: all of them hollow.
        func hollow(_ notes: [StaffSymbol]) -> Bool {
            let heads = notes.flatMap { s -> [StaffImage.Notehead] in
                guard let at = staff.pagePoint(x: Double(s.x), y: Double(s.y)) else { return [] }
                return staff.noteheads.filter { $0.lower == (grandStaff && s.position.hasPrefix("lower"))
                    && abs($0.page.x - at.x) < $0.unit && (-2...12).contains($0.position) }
            }
            return !heads.isEmpty && heads.allSatisfy(\.looksHollow)
        }
        for k in cuts.indices.dropFirst() where now[k] < bar {
            // The bar's chords, as `Melody.chords` groups them, by index.
            var groups: [[Int]] = []
            var joining = false
            for i in cuts[k - 1] + 1 ..< cuts[k] {
                if out[i].rhythm == "chord" { joining = true; continue }
                if joining, !groups.isEmpty { groups[groups.count - 1].append(i) } else { groups.append([i]) }
                joining = false
            }
            var fits: [[StaffSymbol]] = []
            for (g, group) in groups.enumerated() {
                for from in Set(group.map { out[$0].rhythm }) {
                    guard let targets = longer[from] else { continue }
                    // An eighth after a dotted quarter is the pair's own (on 172's line 2 bass the
                    // short bar's misread eighth was the FA-flag quarter after it).
                    if from == "note_8", g > 0, groups[g - 1].allSatisfy({ !out[$0].rhythm.hasPrefix("note") || out[$0].rhythm == "note_4." }),
                       groups[g - 1].contains(where: { out[$0].rhythm == "note_4." }) { continue }
                    let these = group.filter { out[$0].rhythm == from }
                    if needsHollow.contains(from), !hollow(these.map { out[$0] }) { continue }
                    for to in targets {
                        var t = out
                        for i in these { t[i].rhythm = to }
                        if let l = lengths(t), l[k] == bar { fits.append(t) }
                    }
                }
            }
            // A chord that is two: on a 387 phone scan the melody's G, slurred from the note
            // before, was read in one chord with the next beat's alto and bass, and the melody's F
            // over them was lost, so the bar came up a beat short (Dec 7 2026). The voice whose
            // notes stand furthest left of the rest of the chord, more than 1.5 staff spaces,
            // becomes a chord of its own, and gets a rest in the chord after it, where
            // `ShapeCheck.notesForRests` then looks for its note.
            if let unit {
                for (g, group) in groups.enumerated() {
                    if let t = splitChord(group, after: g > 0 ? groups[g - 1] : nil, in: out, on: staff, unit: unit),
                       let l = lengths(t), l[k] == bar { fits.append(t) }
                }
            }
            if fits.count == 1, let l = lengths(fits[0]) { out = fits[0]; now = l; cuts = barCuts(out) }
        }
        return out
    }

    /// `fitShortBars`' chord split: `group` (indices into `symbols`, as `Melody.chords` groups
    /// them; `previous`, the chord before it in the bar) as two chords, or nil if no one voice
    /// stands apart. The voice that moves shares its half of the staff with another voice of the
    /// chord (whose note `ShapeCheck.notesForRests` goes by), and its notehead stands clear of
    /// both chords: on 1772, where the bar runs off the photo, a bass note read far left of its
    /// chord had its head under the chord before.
    static func splitChord(_ group: [Int], after previous: [Int]?, in symbols: [StaffSymbol], on staff: StaffImage,
                           unit: Double) -> [StaffSymbol]? {
        let members = group.filter { symbols[$0].rhythm.hasPrefix("note") || symbols[$0].rhythm.hasPrefix("rest") }
        guard Set(members.map { symbols[$0].position }).count >= 2, let lo = group.min(), let hi = group.max(),
              let join = (lo...hi).first(where: { symbols[$0].rhythm == "chord" }).map({ symbols[$0] }) else { return nil }
        func pageX(_ i: Int) -> Double? { staff.pagePoint(x: Double(symbols[i].x), y: Double(symbols[i].y)).map { Double($0.x) } }
        func median(_ v: [Double]) -> Double? { v.isEmpty ? nil : v.sorted()[v.count / 2] }
        var best: (mine: [Int], others: [Int], gap: Double)?
        for voice in Set(members.map { symbols[$0].position }) {
            let mine = members.filter { symbols[$0].position == voice }, others = members.filter { symbols[$0].position != voice }
            func half(_ i: Int) -> Bool { !staff.isGrandStaff || symbols[i].position.hasPrefix("lower") }
            guard mine.allSatisfy({ symbols[$0].rhythm.hasPrefix("note") }), Set(mine.map { symbols[$0].rhythm }).count == 1,
                  others.contains(where: { half($0) == half(mine[0]) && symbols[$0].rhythm.hasPrefix("note") }),
                  let right = mine.compactMap(pageX).max(), let middle = median(others.compactMap(pageX)) else { continue }
            if best == nil || middle - right > best!.gap { best = (mine, others, middle - right) }
        }
        // Its notehead too (the reader's x for a treble and a bass note of one chord can sit apart).
        guard let b = best, b.gap > 1.5 * unit, let x = median(b.others.map { Double(symbols[$0].x) }),
              let right = b.mine.compactMap(pageX).max(), let middle = median(b.others.compactMap(pageX)) else { return nil }
        let lower = staff.isGrandStaff && symbols[b.mine[0]].position.hasPrefix("lower")
        guard let head = staff.noteheads.filter({ $0.lower == lower && abs($0.page.x - right) < 1.5 * unit })
                .min(by: { abs($0.page.x - right) < abs($1.page.x - right) }),
              middle - head.page.x > 1.5 * unit else { return nil }
        if let previous, let before = median(previous.filter { symbols[$0].rhythm.hasPrefix("note") }.compactMap(pageX)),
           head.page.x - before < 1.5 * unit { return nil }
        var rest = symbols[b.mine[0]]
        rest.rhythm = "rest" + rest.rhythm.dropFirst("note".count)
        rest.pitch = "_"; rest.lift = "_"; rest.liftOdds = nil; rest.slur = "_"
        rest.x = Float(x)
        func chord(_ items: [StaffSymbol]) -> [StaffSymbol] {
            items.enumerated().flatMap { $0.offset == 0 ? [$0.element] : [join, $0.element] }
        }
        return Array(symbols[..<lo]) + chord(b.mine.map { symbols[$0] }) + chord(b.others.map { symbols[$0] } + [rest])
            + Array(symbols[(hi + 1)...])
    }

    /// Rests the page doesn't have: on a 172 phone scan line 4's bass read a dotted-half and a
    /// half rest inside chords of notes, and both bars came out long (Dec 8 2026). In a bar
    /// between two barlines longer than the hymn's bar, a rest in a chord with a note goes if it is the one rest whose
    /// going makes the bar whole, or short by what `fitShortBars` then makes up (on 172 a
    /// notelength misread in the same bar: a dotted quarter as a dotted eighth, a quarter as an
    /// eighth).
    static func fitLongBars(_ symbols: [StaffSymbol], on staff: StaffImage, bar: Rational) -> [StaffSymbol] {
        let grandStaff = staff.isGrandStaff
        var out = symbols
        func barCuts(_ s: [StaffSymbol]) -> [Int] {
            s.indices.filter { s[$0].rhythm.contains("barline") || s[$0].rhythm.hasPrefix("repeat") }
        }
        var cuts = barCuts(out)
        func lengths(_ s: [StaffSymbol]) -> [Rational]? {
            let ends = Melody.barlines(s, grandStaff: grandStaff)
            guard ends.count == cuts.count else { return nil }
            return ends.indices.map { ends[$0] - ($0 == 0 ? Rational(0) : ends[$0 - 1]) }
        }
        guard var now = lengths(out) else { return symbols }
        // All the noteheads across from the notes, on their half of a grand staff, filled in.
        func filled(_ notes: [StaffSymbol]) -> Bool {
            let heads = notes.flatMap { s -> [StaffImage.Notehead] in
                guard let at = staff.pagePoint(x: Double(s.x), y: Double(s.y)) else { return [] }
                return staff.noteheads.filter { $0.lower == (grandStaff && s.position.hasPrefix("lower"))
                    && abs($0.page.x - at.x) < $0.unit && (-2...12).contains($0.position) }
            }
            return !heads.isEmpty && heads.allSatisfy { !$0.looksHollow }
        }
        for k in cuts.indices.dropFirst() where bar < now[k] {
            var fits: [[StaffSymbol]] = []
            // Only a rest in a chord with a note: on 1872 a lone eighth rest was the bass's pickup
            // note, its bar long because the barline after it was missed.
            var groups: [[Int]] = []
            var joining = false
            for i in cuts[k - 1] + 1 ..< cuts[k] {
                if out[i].rhythm == "chord" { joining = true; continue }
                if joining, !groups.isEmpty { groups[groups.count - 1].append(i) } else { groups.append([i]) }
                joining = false
            }
            let inChords = groups.filter { g in g.contains { out[$0].rhythm.hasPrefix("note") } }
                .flatMap { $0 }.filter { out[$0].rhythm.hasPrefix("rest") }
            for i in inChords {
                var t = out
                // With the chord token that joins it to its chord.
                if i > 0, t[i - 1].rhythm == "chord" { t.removeSubrange(i - 1 ... i) }
                else if i + 1 < t.count, t[i + 1].rhythm == "chord" { t.removeSubrange(i ... i + 1) }
                else { t.remove(at: i) }
                guard let l = lengths(t) else { continue }
                if l[k] == bar { fits.append(t); continue }
                if l[k] < bar {
                    let f = fitShortBars(t, on: staff, bar: bar)
                    if let m = lengths(f), m[k] == bar { fits.append(f) }
                }
            }
            // Halves whose noteheads are filled in are quarters (244's chorus: a quarter chord
            // read as a half, with a half rest beside it): one chord's, if that alone makes the
            // bar whole, with or without a rest of its chord.
            if fits.isEmpty {
                let shorter = ["note_2": "note_4", "note_2.": "note_4."]
                for group in groups {
                    for (from, to) in shorter {
                        let these = group.filter { out[$0].rhythm == from }
                        guard !these.isEmpty, filled(these.map { out[$0] }) else { continue }
                        var t = out
                        for i in these { t[i].rhythm = to }
                        if let l = lengths(t), l[k] == bar { fits.append(t); continue }
                        for r in group where t[r].rhythm.hasPrefix("rest") {
                            var u = t
                            if r > 0, u[r - 1].rhythm == "chord" { u.removeSubrange(r - 1 ... r) }
                            else if r + 1 < u.count, u[r + 1].rhythm == "chord" { u.removeSubrange(r ... r + 1) }
                            else { continue }
                            if let l = lengths(u), l[k] == bar { fits.append(u) }
                        }
                    }
                }
            }
            if fits.count == 1, let l = lengths(fits[0]) { out = fits[0]; now = l; cuts = barCuts(out) }
        }
        return out
    }

    static func fitWholeNotes(_ symbols: [StaffSymbol], grandStaff: Bool, bar: Rational) -> [StaffSymbol] {
        var out = symbols
        let cuts = out.indices.filter { out[$0].rhythm.contains("barline") || out[$0].rhythm.hasPrefix("repeat") }
        func lengths(_ s: [StaffSymbol]) -> [Rational]? {
            let ends = Melody.barlines(s, grandStaff: grandStaff)
            guard ends.count == cuts.count else { return nil }
            return ends.indices.map { ends[$0] - ($0 == 0 ? Rational(0) : ends[$0 - 1]) }
        }
        guard var now = lengths(out) else { return symbols }
        for k in cuts.indices where bar < now[k] {
            let range = (k == 0 ? 0 : cuts[k - 1] + 1) ..< cuts[k]
            guard range.contains(where: { out[$0].rhythm.hasPrefix("note_1") }) else { continue }
            for shorter in ["note_2.", "note_2"] {
                var t = out
                for i in range where t[i].rhythm == "note_1" || t[i].rhythm == "note_1." {
                    t[i].rhythm = shorter
                }
                if let l = lengths(t), l[k] == bar { out = t; now = l; break }
            }
        }
        return out
    }

    /// A staff read with a C clef, as a bass staff: its notes were read against the C clef, so
    /// they move down to where they sit in a bass clef (alto clef's bottom line is F3, tenor
    /// clef's D3, bass clef's G2), spelled in the staff's key.
    static func bassForCClefs(_ symbols: [StaffSymbol]) -> [StaffSymbol] {
        fromCClefs(symbols, upperIsTreble: false)
    }

    /// C clefs read as the clefs a hymn has. `upperIsTreble`: on a grand staff the upper staff's
    /// C clef is a treble clef, its notes moving up (alto clef's bottom line is F3, tenor clef's
    /// D3, treble clef's E4); otherwise every C clef is a bass clef.
    ///
    /// `staff`: where the page reader's noteheads say, note by note, whether a note was read
    /// against the C clef (its head sits where the move puts it, not where it was read) or
    /// against the clef that is there (506 in the dotted-header book, Dec 11 2026: a small
    /// treble clef read as an alto clef, the first chord read against it and the rest against
    /// the treble clef; the alto's low notes kept the median under the treble staff, so every
    /// note moved up and the melody came out a seventh high).
    static func fromCClefs(_ symbols: [StaffSymbol], upperIsTreble: Bool, on staff: StaffImage? = nil) -> [StaffSymbol] {
        // A grand staff's second clef (joined by "chord") is its lower staff's.
        var shift: [String: Int] = [:], half = "upper", key = 0
        var out = symbols
        for (i, s) in symbols.enumerated() where s.rhythm.hasPrefix("clef_") {
            if i > 0, symbols[i - 1].rhythm == "chord" { half = "lower" }
            let treble = upperIsTreble && half == "upper"
            let delta = (treble ? ["clef_C3": 6, "clef_C4": 8] : ["clef_C3": -6, "clef_C4": -4])[s.rhythm]
            if let delta {
                shift[half] = delta
                out[i].rhythm = treble ? "clef_G2" : "clef_F4"
            }
        }
        let clefDelta = shift
        // On a grand staff the reader's notes sometimes follow the clef it read and sometimes the
        // treble or bass clef that is there: 468's treble notes came out around middle C (as an
        // alto clef puts them), 1948's on the treble staff although it read an alto clef too.
        // Notes that already sit on the staff they belong to stay.
        if upperIsTreble {
            for half in Array(shift.keys) {
                let steps = symbols.filter { $0.rhythm.hasPrefix("note") && ($0.position.hasPrefix("lower") ? "lower" : "upper") == half }
                    .compactMap { Melody.step(pitch: $0.pitch) }.sorted()
                guard !steps.isEmpty else { continue }
                let median = steps[steps.count / 2]
                // Treble staff's middle line B4 (34) or bass staff's D3 (22), against middle C (28).
                if half == "upper" ? median >= 31 : median <= 25 { shift[half] = 0 }
            }
        }
        guard !shift.isEmpty else { return out }
        if let k = symbols.lazy.compactMap({ s in
            s.rhythm.hasPrefix("keySignature_") ? Int(s.rhythm.dropFirst("keySignature_".count)) : nil }).first { key = k }
        let alters = Melody.keyAlters(fifths: key)
        let letters: [Character] = ["C", "D", "E", "F", "G", "A", "B"]
        // The noteheads across from a note, as steps on its half of the staff.
        func heads(_ p: StaffSymbol) -> Set<Int> {
            guard let staff, let at = staff.pagePoint(x: Double(p.x), y: Double(p.y)) else { return [] }
            let lower = staff.isGrandStaff ? p.position.hasPrefix("lower") : !upperIsTreble
            return Set(staff.noteheads.filter { $0.lower == (staff.isGrandStaff && lower) && abs($0.page.x - at.x) < $0.unit }
                .map { ShapeCheck.step($0, bass: lower) })
        }
        func verdict(_ p: StaffSymbol, _ full: Int) -> Int? {
            guard let step = Melody.step(pitch: p.pitch) else { return nil }
            let here = heads(p)
            if here.contains(step + full) && !here.contains(step) { return full }
            if here.contains(step) && !here.contains(step + full) { return 0 }
            return nil
        }
        func side(_ p: StaffSymbol) -> String { p.position.hasPrefix("lower") ? "lower" : "upper" }
        // Where the heads speak for at least three notes of a half, most of them set that half's
        // move for the notes they don't speak for (in place of the median's), except the notes
        // before the first they speak for: those take its verdict, as the reader goes wrong from
        // the clef it misread (435: its first chords around G3, a sixth low, then the treble staff;
        // 506: its first chord only).
        var follow: [Int: Int] = [:], first: [String: Int] = [:]
        for i in out.indices where out[i].rhythm.hasPrefix("note") {
            guard let full = clefDelta[side(out[i])], full != 0, let v = verdict(out[i], full) else { continue }
            follow[i] = v
            if first[side(out[i])] == nil { first[side(out[i])] = v }
        }
        for (h, full) in clefDelta where full != 0 {
            let votes = out.indices.filter { out[$0].rhythm.hasPrefix("note") && side(out[$0]) == h }.compactMap { follow[$0] }
            if votes.count >= 3 { shift[h] = votes.filter { $0 == 0 }.count * 2 >= votes.count ? 0 : full }
        }
        var seen: Set<String> = []
        for i in out.indices where out[i].rhythm.hasPrefix("note") {
            let h = side(out[i])
            if follow[i] != nil { seen.insert(h) } else if !seen.contains(h), let v = first[h] { follow[i] = v }
        }
        for i in out.indices where out[i].rhythm.hasPrefix("note") {
            let p = out[i]
            guard let clefShift = shift[side(p)], let step = Melody.step(pitch: p.pitch) else { continue }
            let delta = follow[i] ?? clefShift
            guard delta != 0 else { continue }
            let old = p.pitch.first.flatMap { alters[$0] }
            let moved = step + delta, letter = letters[((moved % 7) + 7) % 7]
            out[i].pitch = "\(letter)\(Int((Double(moved) / 7).rounded(.down)))"
            // An accidental the key gave the old letter is the key's: give the new letter its own.
            if p.lift == "_" || Melody.liftAlter[p.lift] == old {
                let a = alters[letter] ?? 0
                out[i].lift = a < 0 ? "b" : a > 0 ? "#" : "_"
                out[i].liftOdds = nil
            }
        }
        return out
    }

    /// A whole hymn: its staves (from the page reader, any order) → soprano, alto, tenor and
    /// bass, one line each, systems joined end to end in time. Hymn layouts:
    /// a grand staff (both hands in one staff image); a treble and a bass staff (the bass
    /// staff's voices become the lower ones); a lone treble staff (a duet: soprano and alto);
    /// or a lone bass staff (tenor and bass only).
    ///
    /// Key: `keyName` from the hymn's pitch code ("E♭") if there is one; otherwise the key
    /// signature homr read most often across the staves (it misreads one now and then).
    /// `shapes`: the shape check, which moves notes the reader put a step or two off their
    /// noteheads (needs the key, and the noteheads the page reader found).
    func readHymn(_ staves: [StaffImage], keyName: String? = nil, shapes: ShapeCheck? = nil) throws -> Melody.Parts {
        let symbols = try Self.symbols(staves, shapes: shapes, lanes: lanes) { try read($0, round: $1) }
        return Self.parts(staves, symbols: symbols, keyName: keyName, shapes: shapes)
    }

    /// The symbols as `parts` gives them to `fittedBars`: hymn clefs, and the notes the shapes find
    /// for missed heads and rests; with the key.
    static func checkedSymbols(_ staves: [StaffImage], symbols: [Int: [StaffSymbol]], keyName: String? = nil,
                               shapes: ShapeCheck? = nil) -> (symbols: [Int: [StaffSymbol]], key: Int?) {
        let staves = trebleOnTop(staves, symbols: symbols)
        var symbols = hymnClefs(staves, symbols: symbols)
        let signature = Melody.commonKey(staves.map { symbols[$0.index]! })
        let key = keyName.flatMap { Melody.codeFifths(keyName: $0, signature: signature,
                                                               shapes: shapeKey(staves, symbols: symbols, shapes: shapes, sure: true)) }
            ?? shapeKey(staves, symbols: symbols, shapes: shapes) ?? signature
        if let shapes, let key {
            for staff in shapes.settled(staves, fifths: key) {
                guard let read = symbols[staff.index] else { continue }
                let bass = Self.bassStaff(staff, read)
                var fixed = shapes.notesForRests(Self.withoutHeadlessEnd(Self.joinedHalves(Self.withoutNextPage(read), on: staff), on: staff), on: staff, bassStaff: bass, fifths: key)
                fixed = shapes.withoutTenorsCopy(fixed, on: staff, fifths: key)
                fixed = shapes.notesForPairs(fixed, on: staff, bassStaff: bass, fifths: key)
                fixed = shapes.notesForMissedHeads(fixed, on: staff, bassStaff: bass, fifths: key)
                fixed = shapes.notesForEmptyHalves(fixed, on: staff, bassStaff: bass, fifths: key)
                symbols[staff.index] = shapes.chordsForMissedColumns(ShapeCheck.highNotesUp(fixed, on: staff), on: staff, bassStaff: bass, fifths: key)
            }
        }
        return (symbols, key)
    }

    /// `readHymn` after the reading: `symbols` holds each staff's, by `StaffImage.index`.
    static func parts(_ staves: [StaffImage], symbols: [Int: [StaffSymbol]], keyName: String? = nil,
                      codeBeats: Int? = nil, shapes: ShapeCheck? = nil) -> Melody.Parts {
        let checked = checkedSymbols(staves, symbols: symbols, keyName: keyName, shapes: shapes)
        var symbols = checked.symbols
        let key = checked.key
        var staves = trebleOnTop(staves, symbols: symbols)
        if let shapes, let key { staves = shapes.settled(staves, fifths: key) }
        symbols = fittedBars(staves, symbols: symbols, codeBeats: codeBeats)
        // Again, for the rests a chord split left (`splitChord`).
        if let shapes, let key {
            for staff in staves {
                guard let read = symbols[staff.index] else { continue }
                symbols[staff.index] = shapes.notesForRests(read, on: staff, bassStaff: Self.bassStaff(staff, read), fifths: key)
            }
        }
        var all: [Melody.Note] = []
        var offset = Rational(0)
        var lines: [Line] = []
        let systems = pairedSystems(staves, symbols: symbols)
        for system in systems {
            var notes: [Melody.Note] = []
            var bars: [Rational]?
            for staff in system.sorted(by: { $0.staffInSystem < $1.staffInSystem }) {
                if bars == nil { bars = Melody.barlines(symbols[staff.index]!, grandStaff: staff.isGrandStaff) }
                var n = Melody.notes(symbols[staff.index]!, grandStaff: staff.isGrandStaff, staff: staff.index, key: key)
                let bassStaff = Self.bassStaff(staff, symbols[staff.index]!)
                if bassStaff {
                    for i in n.indices { n[i].position = n[i].position.replacingOccurrences(of: "upper", with: "lower") }
                }
                if let shapes, let key {
                    shapes.correct(&n, on: staff, bassStaff: bassStaff, fifths: key)
                    if staff.isGrandStaff || bassStaff { shapes.tenorAndBass(&n, on: staff, bassStaff: bassStaff, fifths: key) }
                }
                Melody.carryNaturals(&n)
                notes += n
            }
            lines.append(Line(notes: notes, bars: bars ?? []))
        }
        alignStaves(&lines, systems: systems, symbols: symbols)
        evenLineEnds(&lines) { note in
            guard let staff = staves.first(where: { $0.index == note.staff }),
                  let at = staff.pagePoint(x: Double(note.x), y: Double(note.y)) else { return false }
            let lower = staff.isGrandStaff && !note.isUpperStaff
            let heads = staff.noteheads.filter { $0.lower == lower && abs($0.page.x - at.x) < $0.unit
                && abs($0.page.y - at.y) < 2 * $0.unit && (-2...12).contains($0.position) }
            return !heads.isEmpty && heads.allSatisfy(\.looksHollow)
        }
        var bars: [BarFitter.Bar] = []
        if fitsBars, let bar = hymnBar(staves, symbols: symbols, codeBeats: codeBeats) {
            // One staff rests through the pickup: that it is one is no misreading.
            let first = withoutPickupRest(lines[0].notes, bar: bar), ledIn = first.count < lines[0].notes.count
            lines[0].notes = first
            bars = BarFitter(staves, symbols: symbols, bar: bar, change: newMetre(staves, symbols: symbols)).fit(&lines, systems: systems, ledIn: ledIn)
        }
        for line in lines {
            let notes = bars.isEmpty ? line.notes.map { n in var n = n; n.start = n.start + offset; return n }
                : line.notes.filter { $0.duration > Rational(0) }
            offset = notes.map { $0.start + $0.duration }.max() ?? offset
            all += notes
        }
        if let shapes, let key {
            for staff in staves where !Self.bassStaff(staff, symbols[staff.index] ?? []) {
                shapes.letGo(&all, on: staff)
                // After the beat is found: an alto put in before it could change which length the fitter believed.
                var own = all.filter { $0.staff == staff.index }
                if shapes.alto(&own, on: staff, fifths: key) > 0 { all = all.filter { $0.staff != staff.index } + own }
            }
        }
        if let shapes {
            for staff in staves {
                var own = all.filter { $0.staff == staff.index }
                if shapes.holdUnder(&own, on: staff, bassStaff: Self.bassStaff(staff, symbols[staff.index] ?? [])) > 0 {
                    all = all.filter { $0.staff != staff.index } + own
                }
            }
        }
        tieChords(&all)
        // For the sheet music: where each note stands on the photo, and the holds.
        for i in all.indices { all[i].page = staves.first { $0.index == all[i].staff }.flatMap { place(all[i], on: $0) } }
        fermatas(&all)
        var parts = Melody.parts(all)
        parts.fifths = key
        parts.bars = bars
        return parts
    }

    /// homr marks a tie on one note of a chord, the outer curve's: where the same two notes stand on the staff again as the
    /// tied one goes on, both are held (117's line ends, where the alto and the bass sang theirs twice).
    static func tieChords(_ notes: inout [Melody.Note]) {
        struct Place: Hashable { let staff: Int, upper: Bool, start: Rational }
        var chords: [Place: [Int]] = [:]
        for i in notes.indices { chords[Place(staff: notes[i].staff, upper: notes[i].isUpperStaff, start: notes[i].start), default: []].append(i) }
        for (place, now) in chords where now.count == 2 {
            let end = notes[now[0]].start + notes[now[0]].duration
            guard notes[now[1]].start + notes[now[1]].duration == end,
                  let next = chords[Place(staff: place.staff, upper: place.upper, start: end)], next.count == 2,
                  let one = now.first(where: { a in next.contains { notes[a].tied(to: notes[$0]) } }),
                  let other = now.first(where: { $0 != one }), let midi = notes[other].midi, midi != notes[one].midi,
                  let again = next.first(where: { notes[$0].midi == midi }) else { continue }
            if !notes[other].slur.hasPrefix("slurStart") { notes[other].slur = notes[other].slur.hasSuffix("slurStop") ? "slurStart_slurStop" : "slurStart" }
            if !notes[again].slur.hasSuffix("slurStop") { notes[again].slur = notes[again].slur.hasPrefix("slurStart") ? "slurStart_slurStop" : "slurStop" }
        }
    }

    /// The middle of a note on the photo: its notehead's (across from it, on its line or space), or where the reader looked.
    private static func place(_ n: Melody.Note, on staff: StaffImage) -> CGPoint? {
        guard let at = staff.pagePoint(x: Double(n.x), y: Double(n.y)) else { return nil }
        guard let step = n.step else { return at }
        let lower = !n.isUpperStaff
        let heads = staff.noteheads.filter { $0.lower == (staff.isGrandStaff && lower) && abs($0.page.x - at.x) < 1.5 * $0.unit
            && ShapeCheck.step($0, bass: lower) == step }
        return heads.min { abs($0.page.x - at.x) < abs($1.page.x - at.x) }?.page ?? at
    }

    /// A hold is printed over the upper staff and under the lower one, over one note of the chord: where both staffs have
    /// it, the whole chord is held, else no note of it (a mark read as one).
    private static func fermatas(_ notes: inout [Melody.Note]) {
        var chords: [Rational: [Int]] = [:]
        for i in notes.indices { chords[notes[i].start, default: []].append(i) }
        for chord in chords.values {
            let held = Set(chord.filter { notes[$0].fermata }.map { notes[$0].isUpperStaff }).count == 2
            for i in chord { notes[i].fermata = held }
        }
    }

    /// Whether `parts` puts the notes on the beat (`BarFitter`). `var` for hymn-check to compare.
    static var fitsBars = true

    /// The bars hymns have.
    private static let metres = [Rational(1, 2), Rational(3, 4), Rational(1), Rational(3, 2), Rational(9, 8)]

    /// The hymn's bar for `BarFitter`: what most bars agree on, else the pitch code's, else, with no
    /// code, the bar most inner bars have or that most lengths are whole ones of.
    static func hymnBar(_ staves: [StaffImage], symbols: [Int: [StaffSymbol]], codeBeats: Int?) -> Rational? {
        let bars = topBarlines(staves, symbols: symbols).map(\.ends)
        if let c = newMetre(staves, symbols: symbols) { return c.after }
        if let b = commonBar(bars), codeAllows(b, beats: codeBeats) { return b }
        if let codeBeats, bars.contains(where: { !$0.isEmpty }),
           let b = codeBar(codeBeats, bars: bars, unit: timeUnit(staves, symbols: symbols)) { return b }
        guard codeBeats == nil else { return nil }
        return innerBar(bars, allowed: metres) ?? sharedBar(bars)
    }

    /// When the barlines come on each system's top staff.
    private static func topBarlines(_ staves: [StaffImage], symbols: [Int: [StaffSymbol]]) -> [(system: Int, ends: [Rational])] {
        pairedSystems(staves, symbols: symbols).compactMap { system in
            system.min { $0.staffInSystem < $1.staffInSystem }.map { ($0.system, Melody.barlines(symbols[$0.index] ?? [], grandStaff: $0.isGrandStaff)) }
        }
    }

    /// The bar that most lengths are whole ones of, a line's last with the next line's first, where
    /// barlines were missed. At least three must be, and half again as many as for any other.
    static func sharedBar(_ bars: [[Rational]]) -> Rational? {
        let lines = bars.filter { !$0.isEmpty }
        var lengths: [Rational] = []
        for (i, line) in lines.enumerated() {
            let between = zip(line, line.dropFirst()).map { $1 - $0 }
            lengths += between.dropLast() + [between.last ?? Rational(0)]
            if i + 1 < lines.count { lengths.append((between.last ?? line[0]) + lines[i + 1][0]) }
        }
        lengths = lengths.filter { $0 > Rational(0) }
        let counts = metres.dropFirst().map { bar in (bar, lengths.filter { ($0 / bar).den == 1 }.count) }
        let ranked = counts.enumerated().sorted { ($1.element.1, $0.offset) < ($0.element.1, $1.offset) }.map(\.element)
        return ranked[0].1 >= 3 && ranked[0].1 * 2 >= ranked[1].1 * 3 ? ranked[0].0 : nil
    }

    /// Where a time signature stands inside a line, after a barline and with notes on both sides of
    /// it, the hymn goes on in another bar (Sweet Will of God: the verse in 4/4, the chorus in 3/4).
    /// homr reads only the signature's bottom number, so each side's bar is the length most of its
    /// own bars have. Nil where there is no such place, or more than one, or the sides don't tell two
    /// bars apart. As Android's `newMetre`.
    static func newMetre(_ staves: [StaffImage], symbols: [Int: [StaffSymbol]]) -> BarFitter.Change? {
        func notes(_ s: ArraySlice<StaffSymbol>) -> Bool { s.contains { $0.rhythm.hasPrefix("note") } }
        func cut(_ s: StaffSymbol) -> Bool { s.rhythm.contains("barline") || s.rhythm.hasPrefix("repeat") }
        var places: [(system: Int, x: Double, bars: Int)] = []
        for staff in staves {
            let read = symbols[staff.index] ?? []
            let at = read.indices.filter { i in
                read[i].rhythm.hasPrefix("timeSignature/") && notes(read[..<i]) && notes(read[i...]) && read[..<i].contains(where: cut)
            }
            guard at.count == 1, let x = staff.pagePoint(x: Double(read[at[0]].x), y: Double(read[at[0]].y)).map({ Double($0.x) }),
                  !places.contains(where: { $0.system == staff.system }) else { continue }
            places.append((staff.system, x, Melody.barlines(Array(read[..<at[0]]), grandStaff: staff.isGrandStaff).count))
        }
        guard places.count == 1, let place = places.first else { return newMetreOnALine(staves, symbols: symbols) }
        let lines = topBarlines(staves, symbols: symbols)
        // The length most bars have; a line's first counts, but not the hymn's, which may be a pickup.
        func most(_ all: [[Rational]]) -> Rational? {
            var counts: [Rational: Int] = [:]
            for ends in all { for (a, b) in zip(ends, ends.dropFirst()) where metres.contains(b - a) { counts[b - a, default: 0] += 1 } }
            let ranked = counts.sorted { $0.value > $1.value }
            guard let top = ranked.first, top.value >= 2, ranked.count < 2 || top.value > ranked[1].value else { return nil }
            return top.key
        }
        guard let before = most(lines.enumerated().filter { $0.element.system <= place.system }.map { i, l in
                  (i > 0 ? [Rational(0)] : []) + (l.system == place.system ? Array(l.ends.prefix(place.bars)) : l.ends) }),
              let after = most(lines.filter { $0.system >= place.system }.map { l in
                  l.system == place.system ? Array(l.ends.dropFirst(place.bars)) : [Rational(0)] + l.ends }),
              before != after else { return nil }
        return BarFitter.Change(system: place.system, x: place.x, before: before, after: after)
    }

    /// The same where the new signature opens a line, as Sweet Will of God's chorus does in both of
    /// Trevor's books: homr sees a signature at the start of a line after the first, and most bars
    /// before it have one length and most from it on another, three at least on either side (a
    /// line's last bar with the next line's first counts as one).
    private static func newMetreOnALine(_ staves: [StaffImage], symbols: [Int: [StaffSymbol]]) -> BarFitter.Change? {
        let lines = topBarlines(staves, symbols: symbols)
        func most(_ part: ArraySlice<(system: Int, ends: [Rational])>, opens: Bool) -> (bar: Rational, count: Int)? {
            let part = part.filter { !$0.ends.isEmpty }
            var bars: [[Rational]] = []  // what each bar may be: its length, or either half of a join and the two together
            for (i, line) in part.enumerated() {
                let own = line.ends.indices.map { line.ends[$0] - ($0 == 0 ? Rational(0) : line.ends[$0 - 1]) }
                if i == 0, !opens { bars.append([own[0]]) }
                bars += own.dropFirst().dropLast().map { [$0] }
                if i + 1 < part.count { bars.append([own.last!, part[i + 1].ends[0], own.last! + part[i + 1].ends[0]]) } else if own.count > 1 { bars.append([own.last!]) }
            }
            let best = metres.map { m in (m, bars.filter { $0.contains(m) }.count) }.enumerated().max { ($0.element.1, -$0.offset) < ($1.element.1, -$1.offset) }!.element
            return best.1 >= 3 && best.1 * 2 > bars.count ? best : nil
        }
        var best: (change: BarFitter.Change, count: Int)?
        for k in lines.indices.dropFirst() {
            let shown = staves.contains { s in
                s.system == lines[k].system && (symbols[s.index] ?? []).prefix { !$0.rhythm.hasPrefix("note") && !$0.rhythm.hasPrefix("rest") }
                    .contains { $0.rhythm.hasPrefix("timeSignature/") }
            }
            guard shown, let before = most(lines[..<k], opens: true), let after = most(lines[k...], opens: false), before.bar != after.bar,
                  before.count + after.count > best?.count ?? 0 else { continue }
            best = (BarFitter.Change(system: lines[k].system, x: -.infinity, before: before.bar, after: after.bar), before.count + after.count)
        }
        return best?.change
    }

    /// A hymn's first line without the whole rest of one staff's opening bar where the other staff's
    /// notes come to less than a bar: that bar is the pickup, and a rest centred in it lasts no
    /// longer than the pickup does.
    private static func withoutPickupRest(_ notes: [Melody.Note], bar: Rational) -> [Melody.Note] {
        for lower in [false, true] {
            let resting = notes.filter { $0.bar == 0 && $0.isUpperStaff != lower }, singing = notes.filter { $0.bar == 0 && $0.isUpperStaff == lower }
            guard !resting.isEmpty, resting.allSatisfy({ $0.midi == nil && !$0.unpitched }), resting.contains(where: { $0.duration >= Rational(1) }) else { continue }
            var seen: Set<Int> = [], sung = Rational(0)
            for n in singing where n.midi != nil && seen.insert(n.chord).inserted { sung = sung + n.duration }
            if sung > Rational(0), sung < bar { return notes.filter { !($0.bar == 0 && $0.isUpperStaff != lower) } }
        }
        return notes
    }

    /// The key from the shape notes, for a hymn with no pitch code: homr misreads key signatures
    /// on Trevor's photos (A♭'s four flats as one sharp on 423, Dec 10 2026), but the noteheads'
    /// shapes and places give the keynote's letter, and homr's reads settle sharps or flats
    /// (`Melody.shapeKey`). On the 148 coded photos: key 142 right this way, 125 by homr's read
    /// alone (Dec 10 2026). Nil on a round-note page or a poor photo: too few heads, or under
    /// `minKeynoteShare` of them agreeing (the 8 wrong letters had 0.27–0.43; 0.45 scored best).
    /// `sure`: only a vote clear enough to overrule the pitch code. On the 173 coded photos the
    /// shapes named another letter five times: right with 246 and 219 heads agreeing on 0.71 and
    /// 0.77 (251, 116), wrong with 0.41, 0.41 and 5 heads (Dec 22 2026).
    static func shapeKey(_ staves: [StaffImage], symbols: [Int: [StaffSymbol]], shapes: ShapeCheck?, sure: Bool = false) -> Int? {
        guard let shapes,
              let k = shapes.keynote(staves.map { ($0, bassStaff($0, symbols[$0.index] ?? [])) }),
              k.heads >= (sure ? 60 : minKeynoteHeads), k.share >= (sure ? 0.6 : minKeynoteShare) else { return nil }
        let homr = staves.flatMap { s in (symbols[s.index] ?? []).compactMap { sym in
            sym.rhythm.hasPrefix("keySignature_") ? Int(sym.rhythm.dropFirst("keySignature_".count)) : nil } }
        return Melody.shapeKey(letter: k.letter, reads: homr)
    }
    static let minKeynoteHeads = 20, minKeynoteShare = 0.45

    /// No system has a bass staff over a treble one: the upper is words read as a staff, and the lower is the line's
    /// treble (460's second line, all of it given to the tenor and bass: Dec 27 2026).
    static func trebleOnTop(_ staves: [StaffImage], symbols: [Int: [StaffSymbol]]) -> [StaffImage] {
        func clef(_ s: StaffImage) -> String { symbols[s.index]?.first { $0.rhythm.hasPrefix("clef_") }?.rhythm ?? "" }
        var out = staves
        for (i, s) in staves.enumerated() where !s.isGrandStaff && s.staffInSystem == 1 && clef(s) == "clef_G2" {
            let above = staves.first { $0.system == s.system && $0.staffInSystem == 0 && !$0.isGrandStaff }
            if let above, clef(above).hasPrefix("clef_F") { out[i].staffInSystem = 0 }
        }
        return out
    }

    /// A separate bass staff (second in its system, or alone in bass clef, as a crop can leave
    /// it) holds the tenor and bass, never the melody.
    static func bassStaff(_ staff: StaffImage, _ symbols: [StaffSymbol]) -> Bool {
        !staff.isGrandStaff && (staff.staffInSystem > 0 || Melody.isBassClef(symbols))
    }

    /// Each line's length in quarter-note beats, part by part (soprano, alto, tenor, bass), from
    /// the whole hymn's parts: parts drifting out of step show as different lengths.
    static func lineBeats(_ parts: Melody.Parts, _ staves: [StaffImage],
                          symbols: [Int: [StaffSymbol]]) -> [(system: Int, kinds: String, beats: [Double])] {
        pairedSystems(staves, symbols: symbols).map { these in
            let ids = Set(these.map(\.index))
            let lines = [parts.soprano, parts.alto, parts.tenor, parts.bass].map { $0.filter { ids.contains($0.staff) } }
            let start = lines.joined().map(\.start).min() ?? Rational(0)
            let beats = lines.map { n in ((n.map { $0.start + $0.duration }.max() ?? start) - start).double * 4 }
            return (these[0].system, these.map { $0.isGrandStaff ? "G" : "S" }.joined(), beats)
        }
    }

    /// The hymn's meter from its barlines: the bar length most bars have, and the pickup (how far
    /// into the first line its first barline comes, if that's less than a bar).
    /// `codeBeats`: the pitch code's beat count, used only when the barlines alone don't settle
    /// the bar (`codeBar`).
    static func meter(_ staves: [StaffImage], symbols: [Int: [StaffSymbol]], codeBeats: Int? = nil) -> Meter? {
        let symbols = fittedBars(staves, symbols: hymnClefs(staves, symbols: symbols), codeBeats: codeBeats)
        let bars = pairedSystems(staves, symbols: symbols).compactMap { system in
            system.min(by: { $0.staffInSystem < $1.staffInSystem })
                .map { Melody.barlines(symbols[$0.index]!, grandStaff: $0.isGrandStaff) }
        }
        // With no barline found at all there's no pickup to go by: no meter (the app then guesses).
        guard let bar = commonBar(bars).flatMap({ codeAllows($0, beats: codeBeats) ? $0 : nil }) ?? codeBeats.flatMap({ beats in bars.contains { !$0.isEmpty }
            ? codeBar(beats, bars: bars, unit: timeUnit(staves, symbols: symbols)) : nil })
        else { return nil }
        let first = bars.first?.first ?? bar
        return Meter(bar: bar.double * 4, pickup: first < bar ? first.double * 4 : 0)
    }

    /// The meter of the bars the notes were fitted to, so that the count-in and the first bars go by
    /// the notes hummed: the bar the hymn begins in, and its pickup. Nil where none were fitted.
    static func meter(_ parts: Melody.Parts, _ staves: [StaffImage], symbols: [Int: [StaffSymbol]], codeBeats: Int? = nil) -> Meter? {
        guard let first = parts.bars.first else { return nil }
        let fixed = fittedBars(staves, symbols: hymnClefs(staves, symbols: symbols), codeBeats: codeBeats)
        guard let bar = newMetre(staves, symbols: fixed)?.before ?? hymnBar(staves, symbols: fixed, codeBeats: codeBeats) else { return nil }
        return Meter(bar: bar.double * 4, pickup: first.length < bar ? first.length.double * 4 : 0)
    }

    /// The bottom number of the printed time signature (4 in 3/4, 8 in 6/8), the one homr read
    /// most often; homr reads only the bottom number.
    static func timeUnit(_ staves: [StaffImage], symbols: [Int: [StaffSymbol]]) -> Int? {
        var counts: [Int: Int] = [:]
        for s in staves {
            for sym in symbols[s.index] ?? [] where sym.rhythm.hasPrefix("timeSignature/") {
                if let n = Int(sym.rhythm.dropFirst("timeSignature/".count)) { counts[n, default: 0] += 1 }
            }
        }
        return counts.max { $0.value < $1.value }?.key
    }

    /// The bars a pitch code's beat count can stand for (see `codeBar`).
    private static func codeBars(_ beats: Int) -> [Rational] {
        [Rational(beats, 4), Rational(beats, 2), Rational(3 * beats, 8), Rational(3 * beats, 4)]
    }

    /// Whether the code's beats can make this bar. Halves read as quarters can leave most bars of
    /// a hymn in three a wrong length they agree on (201's "C-3-SOL" in fours: Dec 22 2026).
    private static func codeAllows(_ bar: Rational, beats: Int?) -> Bool {
        guard let beats, beats > 0 else { return true }
        return codeBars(beats).contains(bar)
    }

    /// The bar from the pitch code's beat count when the barlines alone don't settle it. A code's
    /// beats are the beats a song leader conducts, not the time signature's top number: Psalms,
    /// Hymns and Spiritual Songs prints "G-2-DO" at the foot of 447 (6/4, two dotted halves) and
    /// "C-2-SOL" under 449 (6/8, two dotted quarters); "A-3-SOL" under 474 is 9/8. So a beat can
    /// be a quarter, a half, a dotted quarter or a dotted half (Trevor, Dec 10 2026). Of those,
    /// the bar length the most barline-to-barline bars have (at least two, and more than any
    /// other); with none, the time signature's bottom number decides: 8 a dotted quarter, 2 a
    /// half, else a quarter.
    static func codeBar(_ beats: Int, bars: [[Rational]], unit: Int?) -> Rational? {
        guard beats > 0 else { return nil }
        let quarter = Rational(beats, 4), half = Rational(beats, 2)
        let dottedQuarter = Rational(3 * beats, 8), dottedHalf = Rational(3 * beats, 4)
        var counts: [Rational: Int] = [:]
        for line in bars {
            for (a, b) in zip(line, line.dropFirst()) where a < b { counts[b - a, default: 0] += 1 }
        }
        let ranked = [quarter, half, dottedQuarter, dottedHalf].map { ($0, counts[$0] ?? 0) }.sorted { $0.1 > $1.1 }
        if ranked[0].1 >= 2, ranked[0].1 > ranked[1].1 { return ranked[0].0 }
        switch unit {
        case 8: return dottedQuarter
        case 2: return half
        default: return quarter
        }
    }

    /// A line whose treble and bass staffs come out different lengths, where one staff's bars
    /// are all whole and the other's are not: the other takes its timing from it, chord by chord,
    /// matched by where they sit on the page (a hymn's parts move together). On a 244 phone scan
    /// the bass read a quarter as a half rest, a dotted half as a dotted quarter and a tied half
    /// as a quarter, and three of its five lines came out short; on line 4 the treble read one
    /// chord twice (Dec 8 2026). Times between matched chords are stretched to fit; a chord
    /// matched to the same one as the chord before it (read twice) goes.
    static func alignStaves(_ lines: inout [Line], systems: [[StaffImage]], symbols: [Int: [StaffSymbol]]) {
        guard lines.count == systems.count,
              let bar = commonBar(systems.compactMap { $0.first.flatMap { symbols[$0.index] }.map { Melody.barlines($0, grandStaff: false) } })
        else { return }
        for k in lines.indices {
            let pair = systems[k].sorted { $0.staffInSystem < $1.staffInSystem }
            guard pair.count == 2, !pair.contains(where: \.isGrandStaff),
                  let next = systems[(k + 1) % systems.count].first, let nextSymbols = symbols[next.index],
                  let opening = Melody.barlines(nextSymbols, grandStaff: next.isGrandStaff).first else { continue }
            // A staff's bars: the first no longer than a bar (a pickup), the middle ones whole,
            // the last whole or making a whole bar with the next line's first.
            func whole(_ s: StaffImage) -> Bool {
                guard let read = symbols[s.index] else { return false }
                let ends = Melody.barlines(read, grandStaff: false)
                guard !ends.isEmpty else { return false }
                let lengths = ends.indices.map { ends[$0] - ($0 == 0 ? Rational(0) : ends[$0 - 1]) }
                if bar < lengths[0] { return false }
                if lengths.count >= 3, lengths[1 ..< lengths.count - 1].contains(where: { $0 != bar }) { return false }
                if lengths.count >= 2, let last = lengths.last, last != bar {
                    let w = (last + opening) / bar
                    if !(last < bar) || w.den != 1 || w.num < 1 { return false }
                }
                return true
            }
            let notes = lines[k].notes
            func end(_ s: StaffImage) -> Rational? { notes.filter { $0.staff == s.index }.map { $0.start + $0.duration }.max() }
            guard let e0 = end(pair[0]), let e1 = end(pair[1]), e0 != e1 else { continue }
            let w0 = whole(pair[0]), w1 = whole(pair[1])
            guard w0 != w1 else { continue }
            let (ref, other) = w0 ? (pair[0], pair[1]) : (pair[1], pair[0])
            // Chords: start and where they sit across the page.
            func chords(_ s: StaffImage) -> [(start: Rational, x: Double)] {
                let mine = notes.filter { $0.staff == s.index }
                return Set(mine.map(\.start)).sorted().compactMap { t in
                    let xs = mine.filter { $0.start == t && $0.y.isFinite }
                        .compactMap { s.pagePoint(x: Double($0.x), y: Double($0.y)).map { Double($0.x) } }.sorted()
                    return xs.isEmpty ? nil : (t, xs[xs.count / 2])
                }
            }
            let units = (ref.noteheads + other.noteheads).map(\.unit).sorted()
            guard !units.isEmpty else { continue }
            let unit = units[units.count / 2]
            let r = chords(ref), o = chords(other)
            guard !r.isEmpty, !o.isEmpty else { continue }
            var anchors: [(o: Rational, r: Rational)] = []
            var from = 0
            for c in o {
                let near = r.indices.dropFirst(from).filter { abs(r[$0].x - c.x) < 1.2 * unit }
                guard let i = near.min(by: { abs(r[$0].x - c.x) < abs(r[$1].x - c.x) }) else { continue }
                if let last = anchors.last, !(last.r <= r[i].start) || !(last.o < c.start) { continue }
                anchors.append((c.start, r[i].start))
                from = i
            }
            guard anchors.count * 4 >= o.count * 3, anchors.count * 4 >= r.count * 3 else { continue }
            // The line's ends too: the last chords must match (otherwise the matching went astray:
            // on 1867 a treble line came out half a beat shorter and no nearer the bass).
            guard let lastO = o.last, let lastR = r.last, let a = anchors.last, a.o == lastO.start, a.r == lastR.start,
                  let oe = end(other), let re = end(ref) else { continue }
            anchors.append((oe, re))
            func map(_ t: Rational) -> Rational {
                guard let first = anchors.first, let last = anchors.last else { return t }
                if t < first.o || t == first.o { return first.r + (t - first.o) }
                if last.o < t || last.o == t { return last.r + (t - last.o) }
                for (a, b) in zip(anchors, anchors.dropFirst()) where !(t < a.o) && !(b.o < t) {
                    return a.r + (t - a.o) * (b.r - a.r) / (b.o - a.o)
                }
                return t
            }
            var out: [Melody.Note] = []
            for var n in notes {
                if n.staff == other.index {
                    let s = map(n.start), e = map(n.start + n.duration)
                    guard Rational(0) < e - s else { continue }  // read twice
                    n.start = s; n.duration = e - s
                }
                out.append(n)
            }
            lines[k].notes = out
        }
    }

    /// A chord homr read in two, some of its bass notes first and then all of it at the same place (87, a held chord
    /// under a slur), made one again: two chords never stand on one spot.
    static func joinedHalves(_ symbols: [StaffSymbol], on staff: StaffImage) -> [StaffSymbol] {
        guard staff.isGrandStaff, let unit = staff.noteheads.first?.unit else { return symbols }
        var out: [StaffSymbol] = [], before = 0..<0, start = 0, i = 0
        func lower(_ s: StaffSymbol) -> Bool { s.position.hasPrefix("lower") }
        func x(_ g: ArraySlice<StaffSymbol>) -> Double? {
            let v = g.filter { $0.rhythm.hasPrefix("note") }.compactMap { staff.pagePoint(x: Double($0.x), y: Double($0.y)).map { Double($0.x) } }.sorted()
            return v.isEmpty ? nil : v[v.count / 2]
        }
        while i < symbols.count {
            var j = i + 1
            while j < symbols.count, symbols[j].rhythm == "chord" || symbols[j - 1].rhythm == "chord" { j += 1 }
            let group = symbols[i ..< j], notes = group.filter { $0.rhythm.hasPrefix("note") }
            start = out.count
            if !before.isEmpty, !notes.isEmpty, notes.contains(where: { !lower($0) }) {
                let half = out[before].filter { $0.rhythm != "chord" }
                if half.allSatisfy({ $0.rhythm.hasPrefix("note") && lower($0) }), let a = x(out[before]), let b = x(group), abs(a - b) < unit * 0.35,
                   half.allSatisfy({ h in notes.contains { $0.pitch == h.pitch } }) {
                    out.removeSubrange(before); start = out.count  // what it had is in the whole chord
                }
            }
            out += group
            before = notes.isEmpty ? 0..<0 : start ..< out.count
            i = j
        }
        return out
    }

    /// A line that ran on into the opposite page (a phone scan of 267): cut before that page's treble clef.
    static func withoutNextPage(_ symbols: [StaffSymbol]) -> [StaffSymbol] {
        guard symbols.first(where: { $0.rhythm.hasPrefix("clef") })?.rhythm == "clef_G2",
              let cut = symbols.indices.first(where: { i in
                  symbols[i].rhythm == "clef_G2" && symbols[..<i].filter { $0.rhythm.hasPrefix("note") }.count >= 8
                      && symbols[..<i].last { $0.rhythm != "chord" }.map { $0.rhythm.contains("barline") } == true
              }) else { return symbols }
        return Array(symbols[..<cut])
    }

    /// A staff's symbols without a last chord the page reader found no notehead behind: homr
    /// now and then reads the closing barline's ink as a chord (618's first line, Dec 11 2026:
    /// a note with no pitch, an F2 and an F1 on the line's end barline). It made the bass run on
    /// past the melody, so the line's real last chord wasn't the last to be evened
    /// (`evenLineEnds`), and its whole notes, quarters on the page, stood.
    static func withoutHeadlessEnd(_ symbols: [StaffSymbol], on staff: StaffImage, again: Int = 0) -> [StaffSymbol] {
        guard !staff.noteheads.isEmpty else { return symbols }
        var groups: [[Int]] = []
        var joining = false
        for (i, s) in symbols.enumerated() {
            if s.rhythm == "chord" { joining = true; continue }
            if joining, !groups.isEmpty { groups[groups.count - 1].append(i) } else { groups.append([i]) }
            joining = false
        }
        let noteGroups = groups.filter { $0.contains { symbols[$0].rhythm.hasPrefix("note") } }
        guard noteGroups.count > 1, let last = noteGroups.last,
              !symbols[(last.last! + 1)...].contains(where: { $0.rhythm.hasPrefix("note") || $0.rhythm.hasPrefix("rest") }),
              last.allSatisfy({ symbols[$0].rhythm.hasPrefix("note") }) else { return symbols }
        // The same chord again, held over from the one before, is no barline's ink: its heads are lost in the fold's shadow (117's
        // first line; another's third lost both of its tied chords).
        func pitches(_ g: [Int]) -> [String]? {
            let own = g.filter { symbols[$0].rhythm.hasPrefix("note") }.map { symbols[$0].pitch }
            return own.contains { Melody.step(pitch: $0) == nil } ? nil : own.sorted()
        }
        if let held = pitches(last), held.count > 1, held == pitches(noteGroups[noteGroups.count - 2]) { return symbols }
        // Alone after a barline, a head must be on or next to one of its notes' lines or spaces, if a
        // little further off: there is always some ink in the margin (133's second line, a chord past
        // its double bar).
        let alone = symbols[noteGroups[noteGroups.count - 2].last! ..< last.first!].contains { $0.rhythm.contains("barline") || $0.rhythm.hasPrefix("repeat") }
        let bass = bassStaff(staff, symbols)
        let headed = last.filter { i in
            guard let at = staff.pagePoint(x: Double(symbols[i].x), y: Double(symbols[i].y)) else { return false }
            let lower = staff.isGrandStaff && symbols[i].position.hasPrefix("lower")
            return staff.noteheads.contains { h in
                guard alone, let step = Melody.step(pitch: symbols[i].pitch) else { return abs(h.page.x - at.x) < h.unit }
                return abs(h.page.x - at.x) < 2 * h.unit && h.lower == lower && abs(ShapeCheck.step(h, bass: staff.isGrandStaff ? lower : bass) - step) <= 1
            }
        }
        // One of several notes read far to the left of the rest may be over another chord's head.
        guard headed.isEmpty || headed.count * 3 < last.count, !(again > 0 && alone) else { return symbols }
        // The chord, and the chord marks joining it; then the one before in its bar, if it is no better.
        let kept = symbols.enumerated().filter { i, _ in !(last.first!...last.last!).contains(i) }.map(\.element)
        return alone ? kept : withoutHeadlessEnd(kept, on: staff, again: again + 1)
    }

    /// One line of music: its notes and when its barlines come, timed from the line's start.
    struct Line { var notes: [Melody.Note], bars: [Rational] }

    /// homr now and then reads a line's last chord with two lengths, so the parts end the line
    /// out of step (a 107 scan: melody and alto dotted halves, tenor and bass dotted quarters,
    /// where all four are dotted quarters; Dec 6 2026). A bar the line's end breaks makes a whole
    /// bar with the next line's first notes (the last line's with the first line's pickup):
    /// where exactly one of the two lengths does that, the whole chord takes it.
    ///
    /// Before that, a lone note of one length among two or more of the other takes theirs (172's
    /// line 2 alto, a half read as a whole under the melody's half, which fitted trivially as the
    /// next line opens on a whole bar); and where neither or both fit, quarters whose noteheads
    /// look hollow (`hollow`) take a half (172's line 4 bass, Dec 8 2026).
    static func evenLineEnds(_ lines: inout [Line], hollow: (Melody.Note) -> Bool = { _ in false }) {
        guard let bar = commonBar(lines.map(\.bars)) else { return }
        for k in lines.indices {
            let notes = lines[k].notes
            guard let last = notes.map(\.start).max(),
                  let opening = lines[(k + 1) % lines.count].bars.first else { continue }
            let chord = notes.indices.filter { notes[$0].start == last }
            let lengths = Set(chord.map { notes[$0].duration })
            guard lengths.count == 2 else { continue }
            let barStart = lines[k].bars.filter { $0 <= last }.max() ?? Rational(0)
            let fitting = lengths.filter { d in
                let piece = last + d - barStart
                let whole = (piece + opening) / bar
                return !(bar < piece) && whole.den == 1 && whole.num >= 1
            }
            // A lone note of one length among two or more of the other first: a whole bar fits
            // trivially when the next line opens on one (172's line 2 alto whole).
            let by = Dictionary(grouping: chord, by: { notes[$0].duration })
            var d: Rational?
            if let lone = by.first(where: { $0.value.count == 1 }), let other = by.first(where: { $0.key != lone.key }),
               other.value.count >= 2 {
                d = other.key
            } else if fitting.count == 1 {
                d = fitting.first
            }
            if d == nil {
                if let short = lengths.min(), let long = lengths.max(), long == short + short,
                          short == Rational(1, 4) || short == Rational(3, 8),
                          by[short]!.allSatisfy({ hollow(notes[$0]) }) {
                    d = long
                }
            }
            guard let d else { continue }
            for i in chord { lines[k].notes[i].duration = d }
        }
    }

    /// The bar length most bars have (barline to barline within a line), if most agree.
    static func commonBar(_ bars: [[Rational]]) -> Rational? {
        var counts: [Rational: Int] = [:]
        for line in bars {
            for (a, b) in zip(line, line.dropFirst()) where a < b { counts[b - a, default: 0] += 1 }
        }
        let total = counts.values.reduce(0, +)
        guard let best = counts.max(by: { $0.value < $1.value }) else { return nil }
        if best.value * 2 > total { return best.key }
        // No length most bars agree on (387 on the phone: misread lengths gave line 1 bars of
        // 7 and 6, and a staff found twice inside line 4 bars of 2 and 3). Each line's first
        // bar counts too, as it is usually whole, and the most common length must clearly lead
        // the next (half again as many bars).
        var all = counts
        for line in bars { if let first = line.first, first > Rational(0) { all[first, default: 0] += 1 } }
        let ranked = all.sorted { $0.value > $1.value }
        guard let top = ranked.first, ranked.count < 2 || top.value * 2 >= ranked[1].value * 3 else { return nil }
        return top.key
    }

    /// Where no length is common enough for that: without each line's last bar, which the line's
    /// end often breaks, the length most of the others have, if at least three do and the pitch
    /// code's beats allow it (the 2059 photo's 4½: three of its four inner bars).
    static func innerBar(_ bars: [[Rational]], beats: Int?) -> Rational? {
        guard let beats, beats > 0 else { return nil }
        return innerBar(bars, allowed: [Rational(beats, 4), Rational(beats, 2), Rational(3 * beats, 8), Rational(3 * beats, 4)])
    }

    static func innerBar(_ bars: [[Rational]], allowed: [Rational]) -> Rational? {
        var counts: [Rational: Int] = [:]
        for line in bars {
            for (a, b) in zip(line, line.dropFirst()).dropLast() where a < b { counts[b - a, default: 0] += 1 }
        }
        guard let best = counts.max(by: { $0.value < $1.value }), best.value >= 3,
              best.value * 2 > counts.values.reduce(0, +), allowed.contains(best.key) else { return nil }
        return best.key
    }

    /// Lone staffs that are the back of the page showing through: one nearly touching another
    /// staff (middle lines under 7 line spacings apart, where real staffs leave room for the
    /// words: 7.7 at the least on Trevor's photos, show-through 5.8 to 6.1) with more notes than
    /// it. On 525 one sat under a bass staff and read as its stems; on 200 one sat under a
    /// treble staff, read as a C clef and was paired with the treble in place of the bass.
    static func throughThePage(_ staves: [StaffImage], notes: (StaffImage) -> Int?) -> [Int] {
        // The middle line's height and the line spacing, from the noteheads (position 5 is the
        // middle line; each position is half a spacing).
        func middle(_ s: StaffImage) -> (y: Double, unit: Double)? {
            guard !s.isGrandStaff, !s.noteheads.isEmpty else { return nil }
            let ys = s.noteheads.map { Double($0.page.y) + Double($0.position - 5) * $0.unit / 2 }.sorted()
            let units = s.noteheads.map(\.unit).sorted()
            return (ys[ys.count / 2], units[units.count / 2])
        }
        let placed = staves.compactMap { s in middle(s).map { (s, $0) } }.sorted { $0.1.y < $1.1.y }
        var out: [Int] = []
        for (a, b) in zip(placed, placed.dropFirst()) where b.1.y - a.1.y < 7 * min(a.1.unit, b.1.unit) {
            let (na, nb) = (notes(a.0) ?? 0, notes(b.0) ?? 0)
            guard na != nb else { continue }
            // Only if it is the paler one, clearly: on a phone scan of 512, line 1's bass and
            // line 2's treble sat this close, and line 2's treble (as dark, fewer notes) went.
            let (thin, other) = na < nb ? (a.0, b.0) : (b.0, a.0)
            if 2 * ink(thin) >= 3 * ink(other) { out.append(thin.index) }
        }
        return out
    }

    /// Lone staffs printed too pale to be the page's own: the back of the page showing through,
    /// found between two grand staffs, where `throughThePage` doesn't look (phone scans of 216
    /// and 420, which read as a line of their own and left the parts lines apart).
    static func faint(_ staves: [StaffImage]) -> [Int] {
        let inks = staves.map { ($0, ink($0)) }
        let sorted = inks.map(\.1).sorted()
        guard !sorted.isEmpty else { return [] }
        let median = sorted[sorted.count / 2]
        return inks.filter { s, v in !s.isGrandStaff && v > 100 && v > 2 * median }.map { $0.0.index }
    }

    /// How dark a staff's print is: the 1st percentile of the band where its lines sit (rows 96
    /// to 160 of the staff image; above and below, the lines next to it can reach in). The
    /// page's own lone staffs are 63 or darker on every photo; the back of the page showing
    /// through is 122 to 155.
    static func ink(_ s: StaffImage) -> Int {
        var counts = [Int](repeating: 0, count: 256)
        let rows = 96..<160
        for r in rows {
            let row = r * StaffImage.width
            for c in 0..<StaffImage.width { counts[Int(s.pixels[row + c])] += 1 }
        }
        let total = rows.count * StaffImage.width
        var seen = 0
        for v in 0..<256 { seen += counts[v]; if seen * 100 >= total { return v } }
        return 255
    }

    /// Without the words between a treble and a bass staff that the page reader took for a staff
    /// (424, 422, 454 and 471): homr reads one note there, and the treble was paired with it, so the bass
    /// staff made a line of its own and all that followed came a line late.
    static func withoutWords(_ staves: [StaffImage], symbols: [Int: [StaffSymbol]], notes: (StaffImage) -> Int?) -> [StaffImage] {
        let row = staves.sorted { ($0.system, $0.staffInSystem) < ($1.system, $1.staffInSystem) }
        func bass(_ s: StaffImage) -> Bool { Melody.isBassClef(symbols[s.index] ?? []) }
        let words = Set(row.indices.dropFirst().dropLast().filter { i in
            let (above, s, below) = (row[i - 1], row[i], row[i + 1])
            return !above.isGrandStaff && !s.isGrandStaff && !below.isGrandStaff && (notes(s) ?? 9) <= 1
                && !bass(above) && bass(below) && (notes(above) ?? 0) >= 8 && (notes(below) ?? 0) >= 8
        }.map { row[$0].index })
        return staves.filter { !words.contains($0.index) }
    }

    /// The staves by system, top to bottom. A lone treble staff followed by a lone bass staff is
    /// one system: when the page reader finds no brace or barline joining them (172 with a hand
    /// on the page), each came out a system of its own and the tenor and bass played a line late.
    static func pairedSystems(_ staves: [StaffImage], symbols: [Int: [StaffSymbol]]) -> [[StaffImage]] {
        // A staff with no notes is left out: on 172 the print showing through from the page's
        // back, between the chorus's treble and bass staffs, read as a staff of whole rests and
        // kept them apart. (A part resting a whole line has nothing to hum either.)
        func notes(_ s: StaffImage) -> Int? { symbols[s.index].map { $0.filter { $0.rhythm.hasPrefix("note") }.count } }
        let showThrough = Set(throughThePage(staves, notes: notes)).union(faint(staves))
        let staves = withoutWords(staves.filter { s in !showThrough.contains(s.index) && (notes(s) ?? 1) > 0 }, symbols: symbols, notes: notes)
        let symbols = hymnClefs(staves, symbols: symbols)
        var systems = Dictionary(grouping: staves, by: \.system).sorted { $0.key < $1.key }
            .map { $0.value.sorted { $0.staffInSystem < $1.staffInSystem } }
        func lone(_ s: [StaffImage]) -> Bool { s.count == 1 && !s[0].isGrandStaff }
        var i = 0
        while i + 1 < systems.count {
            let upper = systems[i], lower = systems[i + 1]
            if lone(upper), lone(lower), !Melody.isBassClef(symbols[upper[0].index] ?? []),
               Melody.isBassClef(symbols[lower[0].index] ?? []) {
                var bass = lower[0]
                bass.system = upper[0].system
                bass.staffInSystem = upper[0].staffInSystem + 1
                systems[i] = [upper[0], bass]
                systems.remove(at: i + 1)
            }
            i += 1
        }
        return systems
    }
}

enum ReaderError: Error, LocalizedError {
    case missing(String)
    var errorDescription: String? {
        switch self { case .missing(let what): return "Model output missing: \(what)" }
    }
}

private func int32Array(_ shape: [Int], _ value: Int32) throws -> MLMultiArray {
    let a = try MLMultiArray(shape: shape.map { NSNumber(value: $0) }, dataType: .int32)
    for i in 0..<a.count { a[i] = NSNumber(value: value) }
    return a
}

/// Index of the largest value along the last axis of a (1, 1, n) output, fp16 or fp32
/// (Core ML may hand back either, whatever the model declares).
func argmaxLastAxis(_ a: MLMultiArray) -> Int {
    let n = a.shape.last!.intValue, stride = a.strides.last!.intValue
    func best<T: BinaryFloatingPoint>(_ p: UnsafeRawBufferPointer, _: T.Type) -> Int {
        let v = p.bindMemory(to: T.self)
        var b = 0
        for i in 1..<n where v[i * stride] > v[b * stride] { b = i }
        return b
    }
    return a.withUnsafeBytes { p in a.dataType == .float16 ? best(p, Float16.self) : best(p, Float.self) }
}

/// Softmax along the last axis of a (1, 1, n) output, fp16 or fp32.
func softmaxLastAxis(_ a: MLMultiArray) -> [Float] {
    let n = a.shape.last!.intValue, stride = a.strides.last!.intValue
    let v: [Float] = a.withUnsafeBytes { p in
        a.dataType == .float16 ? (0..<n).map { Float(p.bindMemory(to: Float16.self)[$0 * stride]) }
                               : (0..<n).map { p.bindMemory(to: Float.self)[$0 * stride] }
    }
    let m = v.max() ?? 0
    let e = v.map { exp($0 - m) }, total = e.reduce(0, +)
    return e.map { $0 / total }
}

/// Copies a (1, 8, n, 64) cache (fp16 or fp32) into the front of a (1, 8, slots, 64) fp16 state buffer.
/// Cross-attention buffers have one slot more than the 1280 positions: slot 0 goes there again
/// (decoder-step counts it once per step, as homr does).
func copyCache(_ src: MLMultiArray, into dst: MLMultiArray) {
    let n = src.shape[2].intValue
    let extra = dst.shape[2].intValue == n + 1
    let srcStrides = src.strides.map(\.intValue)
    func copy<T: BinaryFloatingPoint>(_ s: UnsafeRawBufferPointer, _: T.Type) {
        let sp = s.bindMemory(to: T.self)
        dst.withUnsafeMutableBytes { d, dstStrides in
            let dp = d.bindMemory(to: Float16.self)
            for h in 0..<8 {
                for t in 0..<n {
                    let so = h * srcStrides[1] + t * srcStrides[2], doff = h * dstStrides[1] + t * dstStrides[2]
                    for c in 0..<64 { dp[doff + c * dstStrides[3]] = Float16(sp[so + c * srcStrides[3]]) }
                }
                if extra {
                    let so = h * srcStrides[1], doff = h * dstStrides[1] + n * dstStrides[2]
                    for c in 0..<64 { dp[doff + c * dstStrides[3]] = Float16(sp[so + c * srcStrides[3]]) }
                }
            }
        }
    }
    precondition(dst.dataType == .float16, "decoder state must be fp16")
    // Fast path (the usual one): fp16 rows of 64 contiguous values, copied whole. The per-value
    // loop below takes about a second a staff in a Debug build.
    if src.dataType == .float16, srcStrides[3] == 1 {
        src.withUnsafeBytes { s in
            dst.withUnsafeMutableBytes { d, dstStrides in
                guard dstStrides[3] == 1, let sb = s.baseAddress, let db = d.baseAddress else { return }
                let row = 64 * MemoryLayout<Float16>.stride
                for h in 0..<8 {
                    for t in 0..<n {
                        memcpy(db + (h * dstStrides[1] + t * dstStrides[2]) * 2, sb + (h * srcStrides[1] + t * srcStrides[2]) * 2, row)
                    }
                    if extra { memcpy(db + (h * dstStrides[1] + n * dstStrides[2]) * 2, sb + h * srcStrides[1] * 2, row) }
                }
            }
        }
        if dst.strides.last?.intValue == 1 { return }
    }
    src.withUnsafeBytes { s in src.dataType == .float16 ? copy(s, Float16.self) : copy(s, Float.self) }
}
