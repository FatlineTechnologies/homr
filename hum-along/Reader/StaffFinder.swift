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

    /// Loads App/Models/segnet (compiled into the app). On the CPU by default: on Trevor's
    /// iPhone 13 Pro Max the Neural Engine's rounding split one of the 6 test hymns' systems
    /// (195), the CPU gives the Mac's (and homr's) result, for about 0.7 s more a page.
    convenience init(units: MLComputeUnits = .cpuOnly) throws {
        guard let url = Bundle.main.url(forResource: "segnet", withExtension: "mlmodelc") else {
            throw NSError(domain: "SongLeader.StaffFinder", code: 1,
                          userInfo: [NSLocalizedDescriptionKey: "segnet model missing from the app"])
        }
        let config = MLModelConfiguration()
        config.computeUnits = units
        self.init(segnet: try MLModel(contentsOf: url, configuration: config))
    }

    /// The staffs on `image`, top to bottom, and a log of what was found.
    /// `middle`: where the hymn's title is centred (`PageReader.musicMiddle`), as a part of the width.
    func staffs(in image: CGImage, middle: Double? = nil) throws -> (staffs: [StaffImage], log: String) {
        var log: NSString?
        let found = try reader.read(image, middle: middle ?? 0, log: &log)
        let staffs = found.map { s -> StaffImage in
            let points = s.grid.map { $0.cgPointValue }
            let grid = stride(from: 0, to: points.count, by: 21).map { Array(points[$0 ..< $0 + 21]) }
            let heads = s.noteheads.map {
                StaffImage.Notehead(page: $0.page, unit: $0.unit, lower: $0.lower, position: $0.position, crop: [UInt8]($0.crop),
                                    stem: $0.stem, flags: $0.flags, dotted: $0.dotted, second: $0.second,
                                    other: $0.other, otherCrop: $0.otherCrop.map { [UInt8]($0) } ?? [])
            }
            return StaffImage(pixels: [UInt8](s.pixels), system: s.system, index: s.index,
                              staffInSystem: s.staffInSystem, isGrandStaff: s.isGrandStaff, grid: grid, noteheads: heads,
                              roundPixels: s.roundPixels.map { [UInt8]($0) })
        }
        return (staffs, log as String? ?? "")
    }
}
#endif
