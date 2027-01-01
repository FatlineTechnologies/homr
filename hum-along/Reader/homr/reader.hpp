// The page reader: a photo of a hymn in, straightened staff images out (homr's pipeline up to
// its transformer, with Hum Along's hymn rule for grouping staffs into systems).
#pragma once
#include "model.hpp"
#include "preprocess.hpp"
#include <string>

namespace homr {

/// A notehead on a staff, for the shape check (Core/Reader/ShapeCheck.swift).
struct StaffNotehead {
    cv::Point2d page;     // centre, in photo points (as ReadStaff::grid)
    double unit = 0;      // staff line spacing there, in photo points
    bool lower = false;   // on the bass half of a grand staff
    int position = 0;     // staff position: 1 = bottom line, 2 = the space above it, ...
    std::vector<uint8_t> crop;  // 32 × 32 gray, 1.6 staff spaces square, centred on its line or space
    // Its length from the ink, for the rhythm check (StaffReader.fitBarsByInk):
    int stem = 0;         // 1: a stem up from its right side, -1: down from its left, 0: none found
    int flags = 0;        // flags or beams at the stem's far end (0 with no stem)
    bool dotted = false;  // a dot just right of it, in its space or the one above
    // A second voice under it, for the alto that shares the soprano's note or sits a step below it
    // (ShapeCheck.alto): 1: a stem down from its left side as well as one up from its right, two voices
    // on one head; 2: the stem up from its right runs on down past it, to a head on that stem's other
    // side, a step lower; 0: neither.
    int second = 0;
    // A hollow head whose white says it belongs a step up (1) or down (-1): the picture centred there.
    // The caller decides, by its shape (ShapeCheck.settled). 2 or -2: a step up or down too, but because it
    // and the head over or under it can't both be right; the other one's shape counts as well.
    int other = 0;
    std::vector<uint8_t> other_crop;
};

struct ReadStaff {
    cv::Mat image;  // 256 × 1280 gray
    /// The same with its noteheads drawn round: homr's note reader learned on round notes and
    /// reads shape notes worse. For pages the shapes say are shape notes. Empty if none was drawn.
    cv::Mat round_image;
    int system = 0, index = 0, staff_in_system = 0;
    bool is_grandstaff = false;
    /// Photo points for staff-image points on a grid: rows y = 0, 64, ..., 256; columns x = 0, 64, ..., 1280.
    std::vector<std::vector<cv::Point2d>> grid;
    std::vector<StaffNotehead> noteheads;
    std::vector<StaffPoint> lines;  // the staff lines, on `PageResult::preprocessed`
};

struct PageResult {
    std::vector<ReadStaff> staffs;
    std::string log;  // what was found, for the check tool
    cv::Mat classes;  // segnet's merged class map (0-5)
    cv::Mat preprocessed;  // the page homr reads (cropped, resized, CLAHE gray)
};

/// `bgr` is the photo (or the crop of it to one hymn), 8-bit BGR.
/// `middle`: where the hymn's title is centred, as a part of the picture's width, where the picture may show the page to its left too;
/// 0 when that isn't known.
PageResult read_page(const cv::Mat& bgr, const SegnetRunner& segnet, double middle = 0);

}  // namespace homr
