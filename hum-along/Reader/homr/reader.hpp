// The page reader: a photo of a hymn in, straightened staff images out (homr's pipeline up to
// its transformer, with Song Leader's hymn rule for grouping staffs into systems).
#pragma once
#include "preprocess.hpp"
#include <string>

namespace homr {

struct ReadStaff {
    cv::Mat image;  // 256 × 1280 gray
    int system = 0, index = 0, staff_in_system = 0;
    bool is_grandstaff = false;
    /// Photo points for staff-image points on a grid: rows y = 0, 64, ..., 256; columns x = 0, 64, ..., 1280.
    std::vector<std::vector<cv::Point2d>> grid;
};

struct PageResult {
    std::vector<ReadStaff> staffs;
    std::string log;  // what was found, for the check tool
    cv::Mat classes;  // segnet's merged class map (0-5)
};

/// `bgr` is the photo (or the crop of it to one hymn), 8-bit BGR.
PageResult read_page(const cv::Mat& bgr, const SegnetRunner& segnet);

}  // namespace homr
