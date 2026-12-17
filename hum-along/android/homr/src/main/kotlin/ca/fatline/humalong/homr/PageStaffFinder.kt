package ca.fatline.humalong.homr

import ca.fatline.humalong.core.FoundStaffs
import ca.fatline.humalong.core.MusicReader
import ca.fatline.humalong.core.PageImage
import ca.fatline.humalong.core.StaffFinder
import ca.fatline.humalong.homrport.Point
import ca.fatline.humalong.homrport.StaffImage
import java.nio.ByteBuffer

/** A photo's pixels as the page reader takes them: 8-bit blue, green, red, row by row. */
class BgrImage(val bytes: ByteArray, val width: Int, val height: Int)

/**
 * The page reader (`Reader/homr`, the C++ the iPhone uses) through `cpp/bridge.cpp`. The library
 * `humhomr` must be loaded first (`System.loadLibrary`).
 */
internal class NativePageReader {
    /**
     * Gives each staff to `out`, top to bottom, and returns the log. Throws what `segnet` throws, and
     * NoSuchElementException when there are no staffs. `tile` and `scores` are the ones `segnet` runs on.
     */
    external fun read(bgr: ByteArray, width: Int, height: Int, segnet: Segnet, tile: ByteBuffer, scores: ByteBuffer, out: StaffSink): String
}

/** Collects the staffs `bridge.cpp` hands over. */
internal class StaffSink {
    val staffs = mutableListOf<StaffImage>()

    /** Called from C++. `grid`: x, y a point; `heads`: x, y, unit, lower, position, stem, flags, dotted a notehead; `crops`: 32 × 32 each. */
    @Suppress("unused", "LongParameterList")
    fun staff(pixels: ByteArray, system: Int, index: Int, staffInSystem: Int, isGrandStaff: Boolean,
              grid: DoubleArray, heads: DoubleArray, crops: ByteArray) {
        check(heads.size == HEAD * (crops.size / CROP)) { "libhumhomr is from another version: run build-native.sh" }
        val points = List(grid.size / 2) { Point(grid[2 * it], grid[2 * it + 1]) }
        staffs += StaffImage(pixels, system, index, staffInSystem, isGrandStaff, points.chunked(GRID_COLUMNS),
            List(heads.size / HEAD) {
                val h = HEAD * it
                StaffImage.Notehead(Point(heads[h], heads[h + 1]), heads[h + 2], heads[h + 3] != 0.0, heads[h + 4].toInt(),
                    crops.copyOfRange(it * CROP, (it + 1) * CROP),
                    heads[h + 5].toInt(), heads[h + 6].toInt(), heads[h + 7] != 0.0)
            })
    }

    private companion object {
        const val GRID_COLUMNS = 21  // a point every 64 pixels of 1280 (reader.cpp)
        const val CROP = 32 * 32
        const val HEAD = 8
    }
}

/** `StaffFinder` on the native page reader. `pixels` is the platform's way to a photo's pixels. */
class PageStaffFinder(private val segnet: Segnet, private val pixels: (PageImage) -> BgrImage) : StaffFinder {
    override fun staffs(image: PageImage): FoundStaffs {
        val bgr = pixels(image)
        val sink = StaffSink()
        val log = try {
            NativePageReader().read(bgr.bytes, bgr.width, bgr.height, segnet, segnet.tile, segnet.scores, sink)
        } catch (_: NoSuchElementException) { // an answer about this picture, so another look may still be taken
            throw MusicReader.ReadFailure(MusicReader.Failure.NO_STAFFS)
        }
        return FoundStaffs(sink.staffs, log)
    }
}
