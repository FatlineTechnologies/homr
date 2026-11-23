// Port of homr's staff_parsing.prepare_staff_image, staff_dewarping.py and staff_regions.py.
#pragma once
#include "model.hpp"

namespace homr {

struct StaffRegions {
    std::vector<std::pair<double, double>> centers;  // (min_y, max_y) of every staff
    explicit StaffRegions(const std::vector<MultiStaff>& staffs);
    double start_of_closest_staff_above(double y) const;
    double start_of_closest_staff_below(double y) const;
};

struct PreparedStaff {
    cv::Mat image;  // 256 × 1280 gray, what homr's transformer reads
    std::function<cv::Point2d(cv::Point2d)> to_page;  // staff-image point → page point
};

PreparedStaff prepare_staff_image(const Staff& staff, const cv::Mat& page, const StaffRegions& regions);

}  // namespace homr
