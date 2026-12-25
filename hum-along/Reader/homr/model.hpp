// Port of the parts of homr's model.py the page reader needs: StaffPoint, Staff, MultiStaff.
#pragma once
#include "geometry.hpp"
#include <functional>
#include <memory>
#include <optional>

namespace homr {

/// Python's round(): halves go to the even neighbour.
inline double py_round(double x) { return std::nearbyint(x); }

struct StaffPoint {
    double x = 0;
    std::vector<double> y;
    double angle = 0;
    double average_unit_size = 0;
    StaffPoint() = default;
    StaffPoint(double x, std::vector<double> y, double angle);
    StaffPoint merge(const StaffPoint& other) const;
    int find_position_in_unit_sizes(const RBox& box) const;
    StaffPoint transform_coordinates(const std::function<cv::Point2d(cv::Point2d)>& f) const;
    AxisBox to_bounding_box() const;
};

/// A notehead homr placed on a staff (Note in model.py), kept for the shape check.
struct NoteOnStaff {
    RBox box;
    int position = 0;
    int stem_direction = 0;  // +1 up, -1 down, 0 none
};

struct Staff {
    std::vector<StaffPoint> grid;
    double min_x = 0, max_x = 0, min_y = 0, max_y = 0, average_unit_size = 0;
    std::vector<NoteOnStaff> notes;
    bool is_grandstaff = false;
    int uid = 0;  // identity (Python compares staffs by object)

    explicit Staff(std::vector<StaffPoint> grid);
    bool is_on_staff_zone(const RBox& item) const;
    Staff merge(const Staff& other) const;
    std::optional<std::pair<Staff, Staff>> split() const;
    const StaffPoint* get_at(double x) const;
    double y_distance_to(cv::Point2d p) const;
    Staff transform_coordinates(const std::function<cv::Point2d(cv::Point2d)>& f) const;
};

using StaffPtr = std::shared_ptr<Staff>;

struct MultiStaff {
    std::vector<StaffPtr> staffs;  // sorted top to bottom
    std::vector<RBox> connections;
    MultiStaff(std::vector<StaffPtr> staffs, std::vector<RBox> connections);
    MultiStaff merge(const MultiStaff& other) const;
    MultiStaff create_grandstaffs(const std::vector<RBox>& brace_dot) const;
    std::vector<MultiStaff> break_apart() const;
};

std::vector<bool> layout_of(const MultiStaff& row);

}  // namespace homr
