// Port of homr's bounding_boxes.py (homr 0.7.1, AGPL-3.0) to C++ with OpenCV.
// Names follow the Python so the two can be read side by side.
#pragma once
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/geometry.hpp>
#include <vector>

namespace homr {

using Contour = std::vector<cv::Point>;

/// Axis-aligned box (x1, y1, x2, y2), homr's BoundingBox.
struct AxisBox {
    int x1 = 0, y1 = 0, x2 = 0, y2 = 0;
    cv::Point2f center() const { return {(x1 + x2) / 2.0f, (y1 + y2) / 2.0f}; }
    cv::Size2f size() const { return {float(x2 - x1), float(y2 - y1)}; }
    std::vector<cv::Point> polygon() const;  // boxPoints(((c), (s), 0)).astype(int64)
};

/// homr's AngledBoundingBox / RotatedBoundingBox / BoundingEllipse in one type.
struct RBox {
    enum Kind { Rotated, Ellipse } kind = Rotated;
    cv::RotatedRect box;           // normalised: angle in [-45, 45], size swapped to match
    Contour contours;              // points of every contour that made the box
    std::vector<cv::Point> polygon;
    int debug_id = 0;
    int uid = -1;                  // identity, replaces Python object equality in sets

    cv::Point2f center() const { return box.center; }
    cv::Size2f size() const { return box.size; }
    float angle() const { return box.angle; }
    cv::Point2f top_left, bottom_left, top_right, bottom_right;

    static RBox rotated(const cv::RotatedRect& r, const Contour& c, int debug_id = 0);
    static RBox ellipse(const cv::RotatedRect& r, const Contour& c, int debug_id = 0);

    bool is_overlapping(const RBox& other) const;
    bool is_overlapping(const AxisBox& other) const;
    template <class T> bool is_overlapping_with_any(const std::vector<T>& others) const {
        for (auto& o : others) if (is_overlapping(o)) return true;
        return false;
    }
    bool is_intersecting(const RBox& other) const;
    bool can_possibly_touch(cv::Point2f c2, cv::Size2f s2) const;

    RBox ensure_min_dimension(float min_w, float min_h) const;
    RBox make_box_thicker(float t) const;
    RBox move_to_x_horizontal_by(float dx) const;
    RBox make_box_taller(float t) const;
    RBox make_box_taller_keep_center(float t) const;
    double get_center_extrapolated(double x) const;
    bool is_overlapping_extrapolated(const RBox& other, double unit_size) const;
    AxisBox to_bounding_box() const;
};

bool do_polygons_overlap(const std::vector<cv::Point>& a, const std::vector<cv::Point>& b);

/// New unique id for RBox::uid.
int next_uid();

std::vector<RBox> create_rotated_bounding_boxes(const cv::Mat& img, bool skip_merging = false,
                                                cv::Size2f min_size = {-1, -1},
                                                cv::Size2f max_size = {-1, -1},
                                                float thicken_boxes = -1);
RBox create_rotated_bounding_box(const Contour& contour, int debug_id);
std::vector<RBox> create_bounding_ellipses(const cv::Mat& img, bool skip_merging = false,
                                           cv::Size2f min_size = {-1, -1},
                                           cv::Size2f max_size = {-1, -1});
std::vector<std::vector<RBox>> merge_overlaying_bounding_boxes(const std::vector<RBox>& boxes);

}  // namespace homr
