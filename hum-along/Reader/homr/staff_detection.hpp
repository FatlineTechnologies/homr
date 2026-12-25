// Port of homr's staff_detection.py and find_peaks.py.
#pragma once
#include "model.hpp"

namespace homr {

cv::Mat make_lines_stronger(const cv::Mat& img, cv::Size kernel_size);
std::vector<RBox> break_wide_fragments(const std::vector<RBox>& fragments, int limit = 100);
std::optional<double> estimate_unit_size_from_clefs(const std::vector<RBox>& staff_fragments,
                                                    const std::vector<RBox>& clefs_keys);
/// Staffs on the page, top to bottom. `image` is the staff prediction, `symbols` the symbol one.
std::vector<Staff> detect_staff(const cv::Mat& image, const std::vector<RBox>& staff_fragments,
                                const std::vector<RBox>& clefs_keys, const std::vector<RBox>& likely_bar_or_rests_lines,
                                const cv::Mat& symbols);

std::vector<int> find_peaks(const std::vector<double>& x, std::optional<double> height,
                            std::optional<double> distance, std::optional<double> prominence);

}  // namespace homr
