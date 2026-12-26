import Foundation

/// Where a reading's seconds go: time added up by step, for the log. Safe from several threads.
final class Laps: @unchecked Sendable {
    private let lock = NSLock()
    private var spent: [(name: String, seconds: Double, times: Int)] = []

    func add(_ name: String, _ seconds: Double, times: Int = 1) {
        lock.withLock {
            if let i = spent.firstIndex(where: { $0.name == name }) { spent[i].seconds += seconds; spent[i].times += times }
            else { spent.append((name, seconds, times)) }
        }
    }

    func time<T>(_ name: String, _ work: () throws -> T) rethrows -> T {
        let from = Date()
        defer { add(name, Date().timeIntervalSince(from)) }
        return try work()
    }

    var summary: String {
        lock.withLock { spent.map { String(format: "%@ %.2f s", $0.name, $0.seconds) + ($0.times > 1 ? " (\($0.times))" : "") }.joined(separator: ", ") }
    }
}
