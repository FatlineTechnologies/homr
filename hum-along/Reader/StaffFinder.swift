import CoreGraphics
import CoreML
import Foundation

/// Finds the staffs on a photo of a hymn and straightens each one for `StaffReader`
/// (homr's page steps, ported to C++ in Reader/homr). Only on devices: Apple's OpenCV build has
/// no arm64 simulator slice, so simulator builds leave the page reader out.
#if PAGE_READER
final class StaffFinder {
    private let reader: SLPageReader

    init(segnet: MLModel) {
        reader = SLPageReader(segnet: segnet)
    }

    /// Loads App/Models/segnet (compiled into the app) on the Neural Engine.
    convenience init() throws {
        guard let url = Bundle.main.url(forResource: "segnet", withExtension: "mlmodelc") else {
            throw NSError(domain: "SongLeader.StaffFinder", code: 1,
                          userInfo: [NSLocalizedDescriptionKey: "segnet model missing from the app"])
        }
        let config = MLModelConfiguration()
        config.computeUnits = .all
        self.init(segnet: try MLModel(contentsOf: url, configuration: config))
    }

    /// The staffs on `image`, top to bottom, and a log of what was found.
    func staffs(in image: CGImage) throws -> (staffs: [StaffImage], log: String) {
        var log: NSString?
        let found = try reader.read(image, log: &log)
        let staffs = found.map { s -> StaffImage in
            let points = s.grid.map { $0.cgPointValue }
            let grid = stride(from: 0, to: points.count, by: 21).map { Array(points[$0 ..< $0 + 21]) }
            return StaffImage(pixels: [UInt8](s.pixels), system: s.system, index: s.index,
                              staffInSystem: s.staffInSystem, isGrandStaff: s.isGrandStaff, grid: grid)
        }
        return (staffs, log as String? ?? "")
    }
}
#endif
