import Foundation

/// Puts a hymn's notes on its beat. The bar is known, so every bar must add up to it, and the
/// voices of a hymn share their chords across both staffs. Where the lengths read don't, the bar
/// takes the cheapest set of lengths that do: what was read is free, what the noteheads' ink says
/// is cheap, a dot or a halving costs more, and anything else most. A bar a line's end breaks makes
/// a whole one with the first notes of the next line, and the last bar with the pickup.
///
/// Hunter's (Android, `BarFitter.kt` in `:homr-port`, Dec 22 2026), brought over without its
/// repeats and its "?" marks, which are for the sheet music Android draws. Keep the two in step.
final class BarFitter {
    /// A time signature printed inside the hymn: on which system, how far across the page, and the
    /// bar on either side of it.
    struct Change { var system: Int, x: Double, before: Rational, after: Rational }

    /// One bar as it is played. `repaired`: its notes' lengths or places were changed to fit.
    /// The rest is for the sheet music: `systemEnd` and `doubleBar` are the page's line and barline after it;
    /// `repeatStart`, `repeatEnd` and `ending` (1 or 2) are filled in by the score's `Repeats`, and `goesOn` marks
    /// the rest of a bar that a repeat sign cut in two.
    struct Bar: Equatable {
        var system: Int, start: Rational, length: Rational, repaired: Bool
        var systemEnd = false, doubleBar = false, repeatStart = false, repeatEnd = false
        var ending = 0
        var goesOn = false
    }

    private final class Ref { var note: Melody.Note; init(_ n: Melody.Note) { note = n } }

    /// The voice a note is in: its staff and homr's position.
    private struct Voice: Hashable {
        let staff: Int, position: String
        var lower: Bool { position.hasPrefix("lower") }
        /// Whether both are on the same five lines.
        func beside(_ o: Voice) -> Bool { staff == o.staff && lower == o.lower }
    }

    /// The notes (or the rest) of one voice in a chord that were read with one length. Times are in
    /// `ticks` to a whole note.
    private final class Item {
        let id: Int, voice: Voice, notes: [Ref], rest: Bool, read: Int, ink: Int?
        /// Whether it is the note its voice goes on from: the shortest, of two lengths read in one voice.
        var leads = true
        var weight = 1.0
        /// How unsure homr was of the length: 0 when it was as sure as it ever is.
        private let unsure: Double

        init(id: Int, voice: Voice, notes: [Ref], ink inkOf: (Melody.Note) -> Int?) {
            self.id = id; self.voice = voice; self.notes = notes
            rest = notes.allSatisfy { $0.note.midi == nil && !$0.note.unpitched }
            read = BarFitter.ticks(notes[0].note.duration)
            let all = rest ? [] : notes.compactMap { inkOf($0.note) }
            ink = all.first.flatMap { f in all.allSatisfy { $0 == f } ? f : nil }
            let odds = Double(notes.map(\.note.rhythmOdds).min() ?? 1)
            unsure = max(0, -log(min(max(odds, 1e-3), 0.9)) - 0.105)
        }

        /// What it costs to take this for `length`.
        func cost(_ length: Int) -> Double {
            if length == read { return 0 }
            let ratio = Double(length) / Double(read)
            func near(_ r: Double...) -> Bool { r.contains { abs(ratio - $0) < 1e-6 } }
            let change = length == ink ? INK : near(1.5, 2 / 3.0) ? DOT : near(2, 0.5) ? HALF
                : near(3, 0.75, 4 / 3.0, 1 / 3.0, 4, 0.25) ? TWICE : ODD
            let written = WRITTEN.contains(length) ? 0 : UNWRITTEN  // a length no single note has
            return weight / (1 + UNSURE * unsure) * ((rest ? change * 0.6 : change + (ink == read ? AGREED : 0)) + written)
        }

        /// The best length for a note with `room` to the next of its voice (`goesOn`) or the bar's
        /// end, and what it costs.
        func within(_ room: Int, goesOn: Bool) -> (Int, Double) {
            if !leads { return read <= room ? (read, 0) : (room, cost(room)) }
            let filled = cost(room)
            if read >= room { return (room, filled) }
            let short = (goesOn ? SILENCE : SILENCE * 0.9) * weight
            return short < filled ? (read, short) : (room, filled)
        }
    }

    /// What stands at one place across the page.
    private final class Column {
        let items: [Item], x: Double, headless: Bool
        init(_ items: [Item], x: Double, headless: Bool) { self.items = items; self.x = x; self.headless = headless }
        /// Whether two notes stand on the voice's staff here: both its voices go on.
        func both(_ v: Voice) -> Bool {
            Set(items.filter { $0.voice.beside(v) }.flatMap { $0.notes.compactMap(\.note.midi) }).count > 1
        }
        /// Whether the note `v` was on ends here: it goes on, or two notes stand on its staff,
        /// whatever voices they were given.
        func follows(_ v: Voice) -> Bool { items.contains { $0.voice == v } || both(v) }
    }

    /// The music between two barlines, or a line's end: what one or both staffs have there.
    /// `mark`: how the barline after it was read; `sure`: both staffs have it.
    private final class Piece {
        let columns: [Column], left: Double, right: Double, mark: String?, sure: Bool
        lazy var natural: Int = BarFitter.asRead(columns)?.end ?? 0
        init(_ columns: [Column], left: Double, right: Double, mark: String?, sure: Bool) {
            self.columns = columns; self.left = left; self.right = right; self.mark = mark; self.sure = sure
        }
    }

    /// Where each of a piece's columns goes (−1: it goes out) and how long each of its items is.
    /// `left`: given up on (`asLeft`).
    private struct Fit { var cost: Double, at: [Int], lengths: [Int: Int], left = false }
    private struct Waiting { let item: Item, since: Int }

    private final class State {
        let at: Int, cost: Double, before: State?, column: Int, waiting: [Waiting], lengths: [(Item, Int)]
        init(_ at: Int, _ cost: Double, _ before: State?, _ column: Int, _ waiting: [Waiting], _ lengths: [(Item, Int)]) {
            self.at = at; self.cost = cost; self.before = before; self.column = column; self.waiting = waiting; self.lengths = lengths
        }
    }

    private let staves: [Int: StaffImage], symbols: [Int: [StaffSymbol]], whole: Int, change: Change?
    private var items = 0
    /// What fitting has taken so far, over the whole hymn: counted rather than timed, so a slow
    /// phone reads what a fast one does.
    private var work = 0

    init(_ staves: [StaffImage], symbols: [Int: [StaffSymbol]], bar: Rational, change: Change? = nil) {
        self.staves = Dictionary(staves.map { ($0.index, $0) }) { a, _ in a }
        self.symbols = symbols; whole = Self.ticks(bar); self.change = change
    }

    // MARK: the hymn

    /// One bar, or more where barlines were missed or a line drawn through one.
    private final class Measure {
        unowned let fitter: BarFitter
        let whole: Int, system: Int, pieces: [Piece], columns: [Column], left: Double, right: Double, turns: Bool, inside: Bool, stepped: Bool
        let others: Set<Int>, pickup: Int
        let read: (fit: Fit, end: Int)?, natural: Int, about: Int, room: Int, wholes: [Int]
        private var fits: [Int: Fit] = [:]
        private var bestLength: Int?

        init(_ f: BarFitter, whole: Int, system: Int, pieces: [Piece], turns: Bool, inside: Bool, others: Set<Int>, pickup: Int) {
            fitter = f; self.whole = whole; self.system = system; self.pieces = pieces; self.turns = turns; self.inside = inside
            self.others = others; self.pickup = pickup
            left = pieces[0].left; right = pieces[pieces.count - 1].right
            let stood = pieces.flatMap(\.columns), step = inside ? BarFitter.inStep(stood, whole) : nil
            stepped = step != nil
            let columns = step ?? stood
            self.columns = columns
            let read = (turns ? BarFitter.besideRest(columns, whole) : nil) ?? BarFitter.asRead(columns)
            self.read = read
            // How long it is if what was read holds together, else 0; and what the notes come to.
            natural = read?.end ?? 0
            about = max(natural, columns.reduce(0) { $0 + ($1.items.map(\.read).min() ?? 0) })
            let room = (about + whole - 1) / whole * whole
            self.room = room
            wholes = room > whole * MOST ? [room] : (1 ... max(LOST + 1, room / whole)).map { whole * $0 }
        }

        func irregular(_ l: Int) -> Double { others.contains(l) ? OTHER : IRREGULAR }

        /// The lengths worth trying at a line's end: within half a bar of what the notes come to.
        lazy var likely: [Int] = {
            // No bar ends on a thirty-second: one read is a sixteenth whose flags were counted too many.
            let own = about % (EIGHTH / 2) == 0 || about % TRIPLET == 0 ? [about] : []
            let all = Set(Array(stride(from: EIGHTH, through: whole * (LOST + 1), by: EIGHTH)) + wholes + own).sorted()
            let near = all.filter { abs($0 - about) <= whole / 2 || ($0 % whole == 0 && abs($0 - about) < whole) }
            return near.isEmpty ? wholes : near
        }()

        /// `opens`: a bar that a line begins with, so that what is short of whole bars comes first.
        func fitted(_ length: Int, opens: Bool = false) -> Fit {
            // More than a bar, and not whole ones: a barline was missed there, however well the lengths go together.
            if let read, length == natural, length <= whole || length % whole == 0 || others.contains(length) { return read.fit }
            let short = opens && length % whole != 0, key = length * 2 + (short ? 1 : 0)
            if let f = fits[key] { return f }
            var f = fitter.fit(columns, length, whole, first: opens ? length % whole : 0, left, right)
            if inside, f.cost > THREE, length == whole, natural == length + EIGHTH, let t = BarFitter.triplet(columns, length) { f = t }
            fits[key] = f
            return f
        }

        /// Between two barlines bars are whole, but for a first ending, which leaves room for the
        /// pickup it goes back to.
        var best: Int {
            if let b = bestLength { return b }
            func cheapest(_ l: [Int]) -> Int { l.min { fitted($0).cost < fitted($1).cost }! }
            var l: Int
            if turns, natural > 0, natural <= whole { l = natural }
            else if natural > 0 && natural % whole == 0 || (others.contains(natural) && natural < whole * 2) { l = natural }
            else {
                l = cheapest(wholes)
                if fitted(l).left { l = room }
                if pickup > 0, pieces.last!.mark != "barline" {
                    let ending = cheapest(wholes.map { $0 - pickup }.filter { $0 > 0 })
                    if fitted(ending).cost + ENDING < fitted(l).cost { l = ending }
                }
                if natural >= EIGHTH, natural < whole * 2, fitted(l).cost > irregular(natural) { l = natural }
            }
            bestLength = l
            return l
        }

        /// What a line's first or last bar costs, whatever its length.
        func edge(_ opens: Bool) -> Double {
            if natural > 0, natural <= whole { return natural == whole ? 0 : 0.05 }
            return likely.map { fitted($0, opens: opens).cost + ($0 % whole == 0 ? 0 : $0 > whole * (LOST + 1) ? IRREGULAR : 0.05) }.min()!
        }
    }

    /// Moves the notes of `lines` (each from its own start) onto the beat, one line after another;
    /// gives the bars. `ledIn`: the first bar is known for a pickup.
    func fit(_ lines: inout [StaffReader.Line], systems: [[StaffImage]], ledIn: Bool = false) -> [Bar] {
        guard whole > 0, !lines.isEmpty, lines.count == systems.count else { return [] }
        let refs = lines.map { $0.notes.map(Ref.init) }
        let first = systems[0][0]
        let pickup = symbols[first.index].flatMap { Melody.barlines($0, grandStaff: first.isGrandStaff).first }
            .map(Self.ticks).flatMap { $0 < whole ? $0 : nil } ?? 0
        let drawn = lines.indices.map { pieces(refs[$0], systems[$0]) }
        // Some hymns change their bar for the chorus: a length many bars agree on is no misreading.
        var counts: [Int: Int] = [:]
        if change == nil {
            for l in drawn.flatMap({ $0.dropFirst().dropLast() }).map(\.natural) where l * 3 > whole * 2 && l % BEAT == 0 { counts[l, default: 0] += 1 }
        }
        let others = Set(counts.filter { $0.value >= 3 }.keys)
        let usual = barsOfLines(drawn, others)
        let turn = change.flatMap { c in systems.firstIndex { $0.contains { $0.system == c.system } } } ?? -1
        func after(_ p: Piece) -> Bool { p.columns.first { !$0.x.isNaN }.map { $0.x > change!.x } ?? false }
        func barOf(_ k: Int, _ p: Piece) -> Int {
            guard let change, turn >= 0 else { return usual[k] }
            return Self.ticks(k < turn || (k == turn && !after(p)) ? change.before : change.after)
        }
        /// Whether the two stand on either side of the new time signature: what the hymn changes its bar at is often no whole one.
        func turns(_ k: Int, _ a: Piece?, _ b: Piece?) -> Bool {
            guard k == turn, let a, let b else { return false }
            return !after(a) && after(b)
        }
        func measure(_ whole: Int, _ system: Int, _ p: [Piece], turns: Bool = false, inside: Bool = false) -> Measure {
            Measure(self, whole: whole, system: system, pieces: p, turns: turns, inside: inside, others: others, pickup: pickup)
        }
        func measure(_ k: Int, _ row: [Piece], _ from: Int, _ end: Int) -> Measure {
            measure(barOf(k, row[from]), systems[k][0].system, Array(row[from ..< end]),
                    turns: turns(k, from > 0 ? row[from - 1] : nil, row[from]) || turns(k, row[end - 1], end < row.count ? row[end] : nil),
                    inside: from > 0 && end < row.count)
        }

        // Which barlines are the bars' own: a double bar or a repeat may stand inside one, and one staff's may be a stem.
        var measures: [[Measure]] = []
        for (k, row) in drawn.enumerated() where !row.isEmpty {
            var best: [(cost: Double, all: [Measure])?] = Array(repeating: nil, count: row.count + 1)
            best[0] = (0, [])
            for end in 1 ... row.count {
                for from in stride(from: end - 1, through: max(0, end - 3), by: -1) {
                    guard let before = best[from] else { continue }
                    let group = row[from ..< end]
                    if from + 1 < end, (from + 1 ..< end).contains(where: { turns(k, row[$0 - 1], row[$0]) }) { continue }
                    let m = measure(k, row, from, end), whole = m.whole
                    // Bars that add up need no other.
                    if from < end - 1, group.allSatisfy({ $0.natural == whole }) { continue }
                    let edge = from == 0 || end == row.count
                    // Two short bars that make a whole one just as they were read are one, a line drawn through it.
                    let exact = m.natural == whole || (others.contains(m.natural) && m.natural < whole * 2)
                    var cost = before.cost
                    for p in group.dropLast() { cost += p.mark != "barline" ? 0.4 : exact ? EXACT : p.sure ? JOINED : 0.8 }
                    // At a line's end, more than a bar across a barline that was read is two.
                    if edge, from < end - 1, m.natural > whole { cost += ACROSS }
                    if edge { cost += m.edge(from == 0) } else {
                        let b = m.best
                        cost += m.fitted(b).cost + (b % whole == 0 ? 0 : m.turns ? 0.05 : b == m.natural ? m.irregular(m.natural) : ENDING)
                    }
                    if best[end] == nil || cost < best[end]!.cost - 1e-9 { best[end] = (cost, before.all + [m]) }
                }
            }
            if let b = best[row.count] { measures.append(b.all) }
        }
        guard !measures.isEmpty, !(measures.count == 1 && measures[0].count == 1) else { return [] }

        // Each line's last bar with the next line's first; the hymn's last with its pickup.
        var opening = measures.map { $0[0].whole }, closing = opening
        // Lines mostly begin alike: the short bar two of them or more agree on (or the only other
        // one has: 478's first eighth was read as a quarter) is likely the first one's too,
        // and where all the others begin with a whole bar, so does the first, unless it is less than half of one.
        var starts: [Int: Int] = [:]
        for m in measures.dropFirst().map({ $0[0] }) where m.natural > 0 && m.natural < m.whole { starts[m.natural, default: 0] += 1 }
        let alike = starts.filter { $0.value >= 2 || measures.count == 2 }.max { ($0.value, -$0.key) < ($1.value, -$1.key) }?.key
        let full = measures.count > 2 && measures.dropFirst().allSatisfy { $0[0].natural > 0 && $0[0].natural % $0[0].whole == 0 }
        for k in measures.indices {
            let last = measures[k].last!, after = (k + 1) % measures.count, next = measures[after][0]
            let wraps = k == measures.count - 1, whole = last.whole, nw = next.whole
            let nextShort = next.natural > 0 && next.natural < nw
            func fits(_ l: Int, _ f: Int) -> Bool {
                if wraps && change != nil { return true }
                if nw == whole { return (l + f) % whole == 0 }
                let s = l % whole + f % nw
                return s == 0 || s == whole || s == nw
            }
            func strange(_ f: Int) -> Bool {
                guard wraps, change == nil, f % nw != 0 else { return false }
                if let alike { return f % nw != alike }
                return full && f * 2 > nw
            }
            func cheapest(_ extra: (Int) -> Double) -> Int {
                last.likely.min { last.fitted($0).cost + extra($0) < last.fitted($1).cost + extra($1) }!
            }
            let lastWhole = last.natural > 0 && last.natural <= whole
            // A pickup one staff rests through stays as long as it was read, whatever the last bar is short of.
            if wraps, ledIn, nextShort {
                closing[k] = lastWhole ? last.natural : cheapest { fits($0, next.natural) || $0 % whole == 0 ? 0 : 1 }
                opening[0] = next.natural
                continue
            }
            // Where the hymn ends in another bar than it begins in, its last bar and its pickup make up neither.
            if wraps, change != nil, next.natural > 0, next.natural <= nw {
                closing[k] = lastWhole ? last.natural : cheapest { $0 % whole == 0 ? 0 : 0.05 }
                opening[0] = next.natural
                continue
            }
            if lastWhole, next.natural > 0, next.natural <= nw, fits(last.natural, next.natural), !strange(next.natural) {
                closing[k] = last.natural
                opening[after] = next.natural
                continue
            }
            var best = Double.greatestFiniteMagnitude
            for l in last.likely {
                for f in next.likely {
                    var broken = fits(l, f) ? 0 : wraps && l % whole == 0 ? (f % nw * 2 >= nw ? LATE : 0.9) : wraps ? 1 : BROKEN
                    if strange(f) { broken += STRANGE } else if f != next.natural, nextShort { broken += next.natural == alike ? FIXED : FIXED / 2 }
                    let cost = broken + last.fitted(l).cost + next.fitted(f, opens: true).cost
                    if cost < best - 1e-9 { best = cost; closing[k] = l; opening[after] = f }
                }
            }
            // Rather than put all that follows off the beat: the barline before the last bar may
            // stand a chord too early or too late.
            let n = measures[k].count
            if !wraps, best >= BROKEN, n > 1 {
                let before = measures[k][n - 2], a = before.columns, b = last.columns
                for (left, right) in [(a + b.prefix(1), Array(b.dropFirst())), (Array(a.dropLast()), a.suffix(1) + b)] where !left.isEmpty && !right.isEmpty {
                    func with(_ m: Measure, _ c: [Column]) -> Measure {
                        measure(m.whole, m.system, [Piece(c, left: m.left, right: m.right, mark: m.pieces.last!.mark, sure: m.pieces.last!.sure)])
                    }
                    let one = with(before, left), two = with(last, right)
                    let moved = SHIFTED + one.fitted(one.best).cost - before.fitted(before.best).cost
                    for l in two.likely {
                        for f in next.likely where fits(l, f) {
                            let cost = moved + two.fitted(l).cost + next.fitted(f, opens: true).cost + (f != next.natural && nextShort ? FIXED : 0)
                            if cost < best - 1e-9 {
                                best = cost; closing[k] = l; opening[after] = f
                                measures[k][n - 2] = one; measures[k][n - 1] = two
                            }
                        }
                    }
                }
            }
        }
        var out: [Bar] = [], start = 0
        for (k, row) in measures.enumerated() {
            for (i, m) in row.enumerated() {
                // A line of one bar is both its first and its last; between barlines, bars are whole.
                let opens = i == 0, closes = i == row.count - 1
                let length = opens ? opening[k] : closes ? closing[k] : m.best
                let fit = m.fitted(length, opens: opens), whole = m.whole, short = length % whole
                // A barline may have been missed: more than a bar is cut into bars. One of another
                // length, as both staffs read it, is one bar still.
                let cuts: [Int]
                if !opens, short > 0, length == m.natural, length < whole * 2, !closes || others.contains(length) { cuts = [0] }
                else if opens, short > 0 { cuts = [0] + stride(from: short, to: length, by: whole) }
                else { cuts = Array(stride(from: 0, to: max(length, 1), by: whole)) }
                for (c, column) in m.columns.enumerated() {
                    for item in column.items {
                        for r in item.notes {
                            let at = max(fit.at[c], 0)
                            r.note.start = Self.rational(start + at)
                            r.note.duration = Self.rational(fit.at[c] < 0 ? 0 : fit.lengths[item.id] ?? item.read)
                            r.note.bar = out.count + (cuts.lastIndex { $0 <= at } ?? 0)
                        }
                    }
                }
                let mark = m.pieces.last!.mark
                for (c, cut) in cuts.enumerated() {
                    let last = c + 1 == cuts.count
                    out.append(Bar(system: m.system, start: Self.rational(start + cut),
                                   length: Self.rational((last ? length : cuts[c + 1]) - cut), repaired: fit.cost > 1e-9 || m.stepped,
                                   systemEnd: last && i == row.count - 1, doubleBar: last && mark != nil && mark != "barline"))
                }
                start += length
            }
        }
        for k in lines.indices { lines[k].notes = refs[k].map(\.note) }
        return out
    }

    /// The bar each line has: the hymn's, or one of the `others` where the bars inside the line
    /// agree on it better. A change back and forth costs more than a bar or two misread the same way.
    private func barsOfLines(_ drawn: [[Piece]], _ others: Set<Int>) -> [Int] {
        let bars = [whole] + others.sorted().filter { $0 != whole && $0 % whole != 0 && whole % $0 != 0 }
        var ways: [(cost: Double, bars: [Int])] = bars.map { _ in (0, []) }
        for row in drawn {
            let inside = row.dropFirst().dropLast().map(\.natural)
            ways = bars.map { bar in
                func turned(_ w: (cost: Double, bars: [Int])) -> Double { w.cost + (w.bars.last.map { $0 != bar } ?? false ? CHANGE : 0) }
                let before = ways.min { turned($0) < turned($1) }!
                return (turned(before) + Double(inside.filter { $0 == 0 || $0 % bar != 0 }.count) + (bar != whole ? 0.1 : 0), before.bars + [bar])
            }
        }
        return ways.min { $0.cost < $1.cost }!.bars
    }

    // MARK: columns and pieces

    private final class Chord {
        let staff: Int, bar: Int, notes: [Ref]; var x: Double
        init(staff: Int, bar: Int, notes: [Ref], x: Double) { self.staff = staff; self.bar = bar; self.notes = notes; self.x = x }
    }
    private struct Mark { var x: Double, rhythm: String }

    /// In the order the keys first come, as Kotlin's groupBy.
    private static func grouped<T, K: Hashable>(_ all: [T], by key: (T) -> K) -> [(key: K, all: [T])] {
        var at: [K: Int] = [:], out: [(key: K, all: [T])] = []
        for x in all {
            let k = key(x)
            if let i = at[k] { out[i].all.append(x) } else { at[k] = out.count; out.append((k, [x])) }
        }
        return out
    }

    private static func average(_ v: [Double]) -> Double {
        let known = v.filter { !$0.isNaN }
        return known.isEmpty ? .nan : known.reduce(0, +) / Double(known.count)
    }

    /// A line's notes, by the columns they stand in, cut at the barlines of its staffs.
    private func pieces(_ notes: [Ref], _ system: [StaffImage]) -> [Piece] {
        let units = system.flatMap { $0.noteheads.map(\.unit) }.sorted()
        var unit = units.isEmpty ? 0 : units[units.count / 2]
        if unit <= 0 {
            let width = system.first?.grid.first.flatMap { r in r.last.map { Double($0.x - r[0].x) } } ?? 900
            unit = width > 0 ? width / 90 : 10
        }
        struct Place: Hashable { let staff: Int, chord: Int }
        var chords: [Int: [Chord]] = [:]
        for (k, n) in Self.grouped(notes, by: { Place(staff: $0.note.staff, chord: $0.note.chord) }) {
            let xs = n.compactMap { pageX($0.note) }.sorted()
            chords[k.staff, default: []].append(Chord(staff: k.staff, bar: n[0].note.bar, notes: n, x: xs.isEmpty ? .nan : xs[xs.count / 2]))
        }
        for k in Array(chords.keys) { chords[k]!.sort { $0.notes[0].note.chord < $1.notes[0].note.chord } }
        func marks(_ s: StaffImage) -> [Mark] {
            Melody.barMarks(symbols[s.index] ?? [], grandStaff: s.isGrandStaff).map {
                Mark(x: s.pagePoint(x: Double($0.x), y: Double($0.y)).map { Double($0.x) } ?? .nan, rhythm: $0.rhythm)
            }
        }
        guard let first = system.first(where: { chords[$0.index] != nil }) else { return [] }
        let second = system.first { $0.index != first.index && chords[$0.index] != nil }
        func column(_ all: [Chord]) -> Column {
            var items: [Item] = []
            for c in all {
                for (p, n) in Self.grouped(c.notes, by: { $0.note.position }) {
                    let voice: [Item] = Self.grouped(n, by: { $0.note.duration }).map { _, same in
                        self.items += 1
                        return Item(id: self.items, voice: Voice(staff: c.staff, position: p), notes: same, ink: inkOf)
                    }.sorted { ($0.read, $0.id) < ($1.read, $1.id) }
                    for (i, v) in voice.enumerated() { v.leads = i == 0 }
                    items += voice
                }
            }
            for i in items { i.weight = pow(Double(items.count), -0.6) }
            let headless = all.allSatisfy { $0.notes.allSatisfy { !$0.note.unpitched && $0.note.midi != nil && !onHead($0.note) } }
            return Column(items, x: Self.average(all.map(\.x)), headless: headless)
        }
        func pieces(_ cuts: [(Mark, Bool)], _ bars: [[Column]]) -> [Piece] {
            let edge = bars.joined().map(\.x).filter { !$0.isNaN }
            let left = edge.min() ?? 0, right = (edge.max() ?? 0) + 2 * unit
            return bars.indices.compactMap { i in
                guard !bars[i].isEmpty else { return nil }
                let cut = i < cuts.count ? cuts[i] : nil
                return Piece(bars[i], left: i > 0 ? cuts[i - 1].0.x : left, right: cut?.0.x ?? right, mark: cut?.0.rhythm, sure: cut?.1 ?? true)
            }
        }
        let a = chords[first.index]!, ma = marks(first)
        guard let second else {
            return pieces(ma.map { ($0, true) }, (0 ... ma.count).map { b in a.filter { $0.bar == b }.map { column([$0]) } })
        }
        let b = chords[second.index]!, mb = marks(second)
        // A page a little turned, or bending: the lower staff stands a little to the side of the upper one.
        let across = (a.map(\.x) + ma.map(\.x)).filter { !$0.isNaN }, under = (b.map(\.x) + mb.map(\.x)).filter { !$0.isNaN }
        func fits(_ shift: Double) -> Double {
            across.isEmpty ? 0 : under.reduce(0) { sum, x in sum + max(0, 1 - across.map { abs($0 - x - shift) / unit }.min()!) }
        }
        var shift = 0.0, most = -Double.infinity
        for s in (-12 ... 12).map({ Double($0) * 0.25 * unit }) {
            let v = fits(s) - abs(s) / unit * 0.05
            if v > most { most = v; shift = s }
        }
        for c in b { c.x += shift }

        // Both staffs in step, from left to right: chords with chords, barlines with barlines.
        struct Step { let x: Double, chord: Chord?, mark: Mark? }
        func steps(_ c: [Chord], _ m: [Mark]) -> [Step] {
            (0 ... m.count).flatMap { bar in
                c.filter { $0.bar == bar }.map { Step(x: $0.x, chord: $0, mark: nil) } + (bar < m.count ? [Step(x: m[bar].x, chord: nil, mark: m[bar])] : [])
            }
        }
        let up = steps(a, ma), down = steps(b, mb.map { Mark(x: $0.x + shift, rhythm: $0.rhythm) })
        func alone(_ s: Step) -> Double { s.mark != nil ? 1.2 : 0.8 }
        func pair(_ p: Step, _ q: Step) -> Double {
            if (p.mark == nil) != (q.mark == nil) { return 1e6 }
            let d = abs(p.x - q.x) / unit
            return d.isNaN ? 1 : d > REACH ? 1e6 : (d / 1.5) * (d / 1.5)
        }
        var table = Array(repeating: Array(repeating: 0.0, count: down.count + 1), count: up.count + 1)
        for i in 0 ... up.count {
            for j in 0 ... down.count where i + j > 0 {
                var best = Double.greatestFiniteMagnitude
                if i > 0 { best = table[i - 1][j] + alone(up[i - 1]) }
                if j > 0 { best = min(best, table[i][j - 1] + alone(down[j - 1])) }
                if i > 0, j > 0 { best = min(best, table[i - 1][j - 1] + pair(up[i - 1], down[j - 1])) }
                table[i][j] = best
            }
        }
        var path: [(Step?, Step?)] = [], i = up.count, j = down.count
        while i > 0 || j > 0 {
            let here = table[i][j]
            let fromUp = i > 0 && here == table[i - 1][j] + alone(up[i - 1]), fromDown = j > 0 && here == table[i][j - 1] + alone(down[j - 1])
            if i > 0, j > 0, here == table[i - 1][j - 1] + pair(up[i - 1], down[j - 1]) {
                i -= 1; j -= 1
                path.append((up[i], down[j]))
            } else if j == 0 || (fromUp && !(fromDown && down[j - 1].x > up[i - 1].x)) {  // of two alone, the one further right comes last
                i -= 1
                path.append((up[i], nil))
            } else {
                j -= 1
                path.append((nil, down[j]))
            }
        }
        var bars: [[Column]] = [[]], cuts: [(Mark, Bool)] = []
        for (p, q) in path.reversed() {
            let both = [p?.mark, q?.mark].compactMap { $0 }
            if let mark = both.first {
                cuts.append((both.first { $0.rhythm != "barline" } ?? mark, both.count == 2))
                bars.append([])
            } else { bars[bars.count - 1].append(column([p?.chord, q?.chord].compactMap { $0 })) }
        }
        return pieces(cuts, bars)
    }

    /// The noteheads across from a note, on its line or space.
    private func heads(_ n: Melody.Note) -> [StaffImage.Notehead] {
        guard let staff = staves[n.staff], let step = n.step, let at = staff.pagePoint(x: Double(n.x), y: Double(n.y)) else { return [] }
        let lower = !n.isUpperStaff
        return staff.noteheads.filter { $0.lower == (staff.isGrandStaff && lower) && abs($0.page.x - at.x) < 1.5 * $0.unit
            && ShapeCheck.step($0, bass: lower) == step }
    }

    /// Where a note stands across the page: its notehead's middle, or where the reader looked.
    private func pageX(_ n: Melody.Note) -> Double? {
        guard let at = staves[n.staff]?.pagePoint(x: Double(n.x), y: Double(n.y)) else { return nil }
        return Double(heads(n).min { abs($0.page.x - at.x) < abs($1.page.x - at.x) }?.page.x ?? at.x)
    }

    private func onHead(_ n: Melody.Note) -> Bool {
        guard let staff = staves[n.staff], !staff.noteheads.isEmpty, let at = staff.pagePoint(x: Double(n.x), y: Double(n.y)) else { return true }
        return staff.noteheads.contains { abs($0.page.x - at.x) < 1.5 * $0.unit }
    }

    private func inkOf(_ n: Melody.Note) -> Int? {
        let h = heads(n)
        return h.count == 1 ? h[0].inkLength.map(Self.ticks) : nil
    }

    // MARK: one bar

    /// The chords one after another as they were read, each when the first note before it ends; nil
    /// if the voices don't agree. `changed`: lengths to take in place of those read.
    private static func asRead(_ columns: [Column], _ changed: [Int: Int] = [:]) -> (fit: Fit, end: Int)? {
        func long(_ i: Item) -> Int { changed[i.id] ?? i.read }
        var at = Array(repeating: 0, count: columns.count), lengths: [Int: Int] = [:], waiting: [Waiting] = []
        /// Whether the page has a rest where a note ended, if only on the other staff (105: "Thee." and a rest, then the chorus).
        func rested(_ end: Int, _ c: Int) -> Bool { columns.indices.prefix(c).contains { at[$0] == end && columns[$0].items.allSatisfy(\.rest) } }
        for (c, column) in columns.enumerated() {
            if c > 0 {
                guard let t = waiting.map({ $0.since + long($0.item) }).filter({ $0 > at[c - 1] }).min() else { return nil }
                at[c] = t
            }
            var still: [Waiting] = []
            for w in waiting {
                guard column.follows(w.item.voice) else { still.append(w); continue }
                let end = w.since + long(w.item)
                if w.item.leads, end != at[c], !(end < at[c] && rested(end, c)) { return nil }
                // Read longer than the note beside it, but both voices of its staff go on here: it ends with that one.
                if end > at[c], column.both(w.item.voice) { lengths[w.item.id] = at[c] - w.since }
            }
            waiting = still + column.items.map { Waiting(item: $0, since: at[c]) }
            for i in column.items { lengths[i.id] = long(i) }
        }
        guard let end = waiting.map({ $0.since + long($0.item) }).max() else { return nil }
        for w in waiting where w.since + long(w.item) != end {
            if rested(w.since + long(w.item), columns.count) { continue }
            guard at.contains(w.since + long(w.item)), waiting.contains(where: { $0.item.voice.beside(w.item.voice) && $0.since > w.since }) else { return nil }
        }
        return (Fit(cost: 0, at: at, lengths: lengths), end)
    }

    private struct Half: Hashable { let staff: Int, lower: Bool }

    /// The chords by when they come, where the staffs were laid side by side wrongly: each staff
    /// alone adds up to a whole bar, and one moves only where the other does, but not the two
    /// together. Nil otherwise.
    private static func inStep(_ columns: [Column], _ whole: Int) -> [Column]? {
        if columns.isEmpty || asRead(columns).map({ $0.end % whole == 0 }) == true { return nil }
        let halves = grouped(columns.flatMap(\.items)) { Half(staff: $0.voice.staff, lower: $0.voice.lower) }
        guard halves.count == 2 else { return nil }
        var placed: [[(at: Int, column: Column)]] = []
        for (half, _) in halves {
            let own = columns.compactMap { c -> Column? in
                let mine = c.items.filter { $0.voice.staff == half.staff && $0.voice.lower == half.lower }
                return mine.isEmpty ? nil : Column(mine, x: c.x, headless: c.headless)
            }
            guard let r = asRead(own), r.end == whole else { return nil }
            placed.append(own.indices.map { (r.fit.at[$0], own[$0]) })
        }
        // Chords come together in a hymn: one staff may move between the other's notes, but not both.
        let one = Set(placed[0].map(\.at)), other = Set(placed[1].map(\.at))
        guard one.isSuperset(of: other) || other.isSuperset(of: one) else { return nil }
        return one.union(other).sorted().map { t in
            let all = placed.joined().filter { $0.at == t }.map(\.column)
            return Column(all.flatMap(\.items), x: average(all.map(\.x)), headless: all.allSatisfy(\.headless))
        }
    }

    /// A short bar one staff rests through: its rest, a whole one whatever the bar, lasts as long as the other staff sings.
    private static func besideRest(_ columns: [Column], _ whole: Int) -> (fit: Fit, end: Int)? {
        let rests = grouped(columns.flatMap(\.items)) { Half(staff: $0.voice.staff, lower: $0.voice.lower) }
            .filter { $0.all.count == 1 && $0.all[0].rest && $0.all[0].read >= WHOLE }.map { $0.all[0] }
        guard rests.count == 1, let rest = rests.first else { return nil }
        let sung = columns.map { c in Column(c.items.filter { $0 !== rest }, x: c.x, headless: c.headless) }
        guard let r = asRead(sung.filter { !$0.items.isEmpty }), r.end < whole else { return nil }
        var next = 0
        let all = sung.map { c -> Int in
            if c.items.isEmpty { return -1 }
            next += 1
            return r.fit.at[next - 1]
        }
        var lengths = r.fit.lengths
        lengths[rest.id] = r.end - max(0, all[columns.firstIndex { $0.items.contains { $0 === rest } }!])
        return (Fit(cost: 0, at: all, lengths: lengths), r.end)
    }

    /// A bar an eighth too long, with one place where three eighths in a row, one for every voice
    /// that moves, begin on a beat: they are a triplet, whose 3 homr overlooked. Nil where there is
    /// no such place, or more than one.
    private static func triplet(_ columns: [Column], _ length: Int) -> Fit? {
        guard columns.count >= 3 else { return nil }
        let ways = (0 ... columns.count - 3).compactMap { c -> Fit? in
            let three = columns[c ..< c + 3].flatMap(\.items)
            if three.contains(where: { $0.read != EIGHTH || $0.rest }) { return nil }
            guard let r = asRead(columns, Dictionary(uniqueKeysWithValues: three.map { ($0.id, TRIPLET) })), r.end == length, r.fit.at[c] % BEAT == 0 else { return nil }
            return r.fit
        }
        return ways.count == 1 ? Fit(cost: THREE, at: ways[0].at, lengths: ways[0].lengths) : nil
    }

    /// The cheapest way to make `columns` last `length`, in bars that begin at `first` and every bar from there.
    private func fit(_ columns: [Column], _ length: Int, _ whole: Int, first: Int, _ left: Double, _ right: Double) -> Fit {
        if work >= PLENTY || length > whole * MOST { return asLeft(columns, length) }
        let reads = columns.flatMap { $0.items.flatMap { [$0.read, $0.ink].compactMap { $0 } } }
        // No finer than what was read, but fine enough for the columns there are.
        var grid = reads.contains { $0 % EIGHTH != 0 } ? EIGHTH / 2 : EIGHTH
        while length / grid < columns.count, grid > 3 { grid /= 2 }
        let triplets = reads.contains { $0 % 3 != 0 }
        let span: Double? = right - left > 0 ? right - left : nil
        // Barlines the reader missed, each with a chord on the beat after it.
        let lost = Array(stride(from: first > 0 ? first : whole, to: length, by: whole))
        var states = [State(-1, Double(lost.count) * MISSED, nil, -1, [], [])]
        for (c, column) in columns.enumerated() {
            // Kept in the order they came: a dictionary's own order changes from run to run.
            var place: [[Int]: Int] = [:], next: [State] = []
            func offer(_ s: State) {
                var key = [s.at]
                for w in s.waiting { key.append(w.item.id); key.append(w.since) }
                if let i = place[key] { if s.cost < next[i].cost - 1e-12 { next[i] = s } } else { place[key] = next.count; next.append(s) }
            }
            // It may be no chord at all: a rest the page doesn't have, or ink the reader took for one.
            let out: Double? = column.items.allSatisfy(\.rest) ? RESTLESS : column.headless ? HEADLESS : nil
            for s in states {
                if let out { offer(State(s.at, s.cost + out, s, -1, s.waiting, [])) }
                let ends = s.waiting.flatMap { w in [w.since + w.item.read] + (w.item.ink.map { [w.since + $0] } ?? []) }
                let beside = s.column >= 0 && apart(columns[s.column], column) && (s.before?.at ?? -1) < s.at
                var places = [0]
                if s.at >= 0 {
                    var all = Set(ends.filter { $0 > s.at && $0 < length })
                    if beside { all.insert(s.at) }
                    for t in stride(from: s.at / grid * grid + grid, to: length, by: grid) { all.insert(t) }
                    if triplets { for t in stride(from: s.at / 16 * 16 + 16, to: length, by: 16) { all.insert(t) } }
                    places = all.sorted()
                }
                work += places.count * (4 + s.waiting.count + column.items.count)
                for t in places {
                    var cost = s.cost, waiting: [Waiting] = [], lengths: [(Item, Int)] = []
                    for w in s.waiting {
                        guard column.follows(w.item.voice) else { waiting.append(w); continue }
                        let (l, more) = w.item.within(t - w.since, goesOn: true)
                        cost += more
                        lengths.append((w.item, l))
                    }
                    if s.at >= 0 {
                        cost += Double(lost.filter { $0 > s.at && $0 < t }.count) * CROSSED
                        if t == s.at { cost += BESIDE } else if !ends.contains(t) { cost += NOWHERE }
                        if t > s.at, let span { cost += Self.spaced(columns, s, c, t, length, span) }
                    }
                    for i in column.items { waiting.append(Waiting(item: i, since: t)) }
                    offer(State(t, cost, s, c, waiting, lengths))
                }
            }
            if work >= PLENTY { return asLeft(columns, length) }
            states = next.enumerated().sorted { ($0.element.cost, $0.offset) < ($1.element.cost, $1.offset) }.prefix(BEAM).map(\.element)
        }
        var best: State?
        for s in states {
            var cost = s.cost + Double(lost.filter { $0 > s.at }.count) * CROSSED
            var onsets: Set<Int> = [], walk: State? = s
            while let w = walk { onsets.insert(w.at); walk = w.before }
            let lengths = s.waiting.map { w -> (Item, Int) in
                let room = length - w.since
                // A voice that joins another one: its note ends where the other's next begins.
                if w.item.read < room, onsets.contains(w.since + w.item.read), s.waiting.contains(where: { $0.item.voice.beside(w.item.voice) && $0.since > w.since }) {
                    return (w.item, w.item.read)
                }
                let (l, more) = w.item.within(room, goesOn: false)
                cost += more
                return (w.item, l)
            }
            if best == nil || cost < best!.cost { best = State(length, cost, s, -1, [], lengths) }
        }
        guard let best, let last = best.before else { return Fit(cost: HOPELESS, at: columns.map { _ in 0 }, lengths: [:]) }
        var at = Array(repeating: -1, count: columns.count), lengths: [Int: Int] = [:]
        if last.at == -1 { return Fit(cost: HOPELESS, at: at, lengths: [:]) }
        var walk: State? = best
        while let s = walk {
            if s.column >= 0 { at[s.column] = s.at }
            for (i, l) in s.lengths { lengths[i.id] = l }
            walk = s.before
        }
        return Fit(cost: best.cost, at: at, lengths: lengths)
    }

    /// Whether the two may be one chord after all: one on each staff, the reader's places for them too far apart.
    private func apart(_ a: Column, _ b: Column) -> Bool {
        let one = Set(a.items.map(\.voice.staff)), other = Set(b.items.map(\.voice.staff))
        guard one.count == 1, other.count == 1, one != other, let staff = one.first else { return false }
        return !(abs(a.x - b.x) > 4 * (staves[staff]?.noteheads.first?.unit ?? 10))
    }

    /// The chords one after another with the lengths read, for a bar no fit is looked for: more
    /// than a line of a hymn holds, or on a page that has had its share of work (`PLENTY`).
    private func asLeft(_ columns: [Column], _ length: Int) -> Fit {
        var t = 0, at: [Int] = [], lengths: [Int: Int] = [:]
        for c in columns { at.append(max(0, min(t, length - 1))); t += c.items.map(\.read).min() ?? 0 }
        for (c, column) in columns.enumerated() {
            for i in column.items {
                let next = columns.indices.dropFirst(c + 1).first { columns[$0].follows(i.voice) }.map { at[$0] } ?? length
                lengths[i.id] = min(i.read, next - at[c])
            }
        }
        let over = Double(t - length) / Double(length)
        return Fit(cost: HOPELESS + (over > 0 ? 1 + over : -over), at: at, lengths: lengths, left: true)
    }

    /// Printed music gives a longer note more room: how far this one is from that, for choosing between ways as cheap.
    private static func spaced(_ columns: [Column], _ s: State, _ c: Int, _ t: Int, _ length: Int, _ span: Double) -> Double {
        guard s.column >= 0 else { return 0 }
        let wide = (columns[c].x - columns[s.column].x) / span
        if wide.isNaN || wide <= 0.01 { return 0 }
        return SPACING * min(1, abs(log(wide) - 0.6 * log(Double(t - s.at) / Double(length)) - 0.4 * log(1 / Double(columns.count))))
    }

    fileprivate static func ticks(_ r: Rational) -> Int { (r.num * TICKS + r.den / 2) / r.den }
    private static func rational(_ ticks: Int) -> Rational { Rational(ticks, TICKS) }
}

// Times, in parts of a whole note.
private let TICKS = 192, WHOLE = 192, BEAT = 48, EIGHTH = 24, TRIPLET = 16
private let WRITTEN: Set<Int> = [6, 9, 12, 18, 24, 36, 48, 72, 96, 144, 192, 288, 8, 16, 32, 64]
/// How many ways are followed at once; and the work a page gets: scrambled symbols fit nowhere, and
/// every length is tried for them (nearly twice what Hunter's longest real page took).
private let BEAM = 40, PLENTY = 16_000_000
/// Staff spaces two chords of one column can stand apart.
private let REACH = 2.2
// What it costs to take a note for another length: the ink's, a dot more or less, half or double, …
private let INK = 0.6, DOT = 1.0, HALF = 1.3, TWICE = 2.0, ODD = 2.6
/// Dearer where the ink agrees with what was read; a length no single note has; how much less where homr was unsure.
private let AGREED = 0.6, UNWRITTEN = 0.5, UNSURE = 2.5
/// Barlines that can have been missed in a row, and the most bars between two that a fit is looked for in.
private let LOST = 2, MOST = 8
private let MISSED = 0.7, ENDING = 0.4, CROSSED = 1.2, BESIDE = 0.2, NOWHERE = 0.5, SILENCE = 1.8
/// A rest, or a chord with no notehead near it, taken out.
private let RESTLESS = 0.9, HEADLESS = 2.6
/// A bar whose parts all agree on another length, left at it; one many bars have.
private let IRREGULAR = 3.2, OTHER = 0.5
/// Two pieces taken as one bar across a barline both staffs have; where they make a whole one as read; more than a bar at a line's end.
private let JOINED = 3.0, EXACT = 0.5, ACROSS = 1.5
/// A line's last bar and the next line's first that make no whole one; a barline taken a chord on or back; a long pickup at the hymn's end.
private let BROKEN = 5.0, SHIFTED = 1.0, LATE = 2.5
/// A pickup unlike the other lines' beginnings; a line's short beginning taken for another length; a line in another bar than the one before.
private let STRANGE = 2.0, FIXED = 2.0, CHANGE = 1.5
private let SPACING = 0.12, HOPELESS = 50.0, THREE = 1.5
