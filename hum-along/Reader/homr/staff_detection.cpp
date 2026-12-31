// Port of homr's staff_detection.py (homr 0.7.1). Function names match the Python.
#include "staff_detection.hpp"
#include <algorithm>
#include <cmath>
#include <map>
#include <numeric>
#include <set>

namespace homr {

namespace {

constexpr int kLines = 5;

double mean(const std::vector<double>& v) {
    return v.empty() ? NAN : std::accumulate(v.begin(), v.end(), 0.0) / double(v.size());
}
double pstd(const std::vector<double>& v) {
    double m = mean(v), s = 0;
    for (double x : v) s += (x - m) * (x - m);
    return std::sqrt(s / double(v.size()));
}
double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    size_t n = v.size();
    return n % 2 ? v[n / 2] : (v[n / 2 - 1] + v[n / 2]) / 2;
}

/// Python's range(start, stop, step) as a list.
std::vector<int> prange(long start, long stop, long step) {
    std::vector<int> r;
    if (step > 0)
        for (long i = start; i < stop; i += step) r.push_back(int(i));
    else
        for (long i = start; i > stop; i += step) r.push_back(int(i));
    return r;
}

struct StaffLineSegment {
    int debug_id = 0;
    std::vector<RBox> staff_fragments;
    double min_x, max_x, min_y, max_y;

    StaffLineSegment(int id, std::vector<RBox> fragments) : debug_id(id), staff_fragments(std::move(fragments)) {
        std::stable_sort(staff_fragments.begin(), staff_fragments.end(),
                         [](const RBox& a, const RBox& b) { return a.box.center.x < b.box.center.x; });
        min_x = min_y = 1e300;
        max_x = max_y = -1e300;
        for (auto& l : staff_fragments) {
            min_x = std::min(min_x, double(l.center().x - l.size().width / 2));
            max_x = std::max(max_x, double(l.center().x + l.size().width / 2));
            min_y = std::min(min_y, double(l.center().y - l.size().height / 2));
            max_y = std::max(max_y, double(l.center().y + l.size().height / 2));
        }
    }
    std::set<int> uids() const {
        std::set<int> s;
        for (auto& f : staff_fragments) s.insert(f.uid);
        return s;
    }
    StaffLineSegment merge(const StaffLineSegment& other) const {
        auto lines = staff_fragments;
        auto have = uids();
        for (auto& f : other.staff_fragments)
            if (!have.count(f.uid)) lines.push_back(f), have.insert(f.uid);
        return StaffLineSegment(debug_id, lines);
    }
    const RBox* get_at(double x) const {
        double tol = 10;  // staff_line_segment_x_tolerance
        for (auto& f : staff_fragments)
            if (x >= f.center().x - f.size().width / 2 - tol && x <= f.center().x + f.size().width / 2 + tol) return &f;
        return nullptr;
    }
};

bool is_subset(const std::set<int>& a, const std::set<int>& b) {
    return std::includes(b.begin(), b.end(), a.begin(), a.end());
}

struct StaffAnchor {
    std::vector<StaffLineSegment> staff_lines;
    RBox symbol;
    double average_unit_size = 0;
    double max_y, min_y;
    long zone_start, zone_stop;

    StaffAnchor(std::vector<StaffLineSegment> lines, const RBox& sym) : staff_lines(std::move(lines)), symbol(sym) {
        std::vector<double> ys;
        for (auto& l : staff_lines) ys.push_back(l.staff_fragments[0].get_center_extrapolated(sym.center().x));
        std::sort(ys.begin(), ys.end());
        std::vector<double> d;
        for (size_t i = 1; i < ys.size(); i++) d.push_back(std::abs(ys[i] - ys[i - 1]));
        average_unit_size = d.empty() ? 0.0 : mean(d);
        max_y = -1e300;
        min_y = 1e300;
        for (auto& l : staff_lines) max_y = std::max(max_y, l.max_y), min_y = std::min(min_y, l.min_y);
        zone_start = long(min_y - 5 * average_unit_size);
        zone_stop = long(max_y + 5 * average_unit_size);
    }
};

struct RawStaff {
    RBox box;
    int staff_id;
    std::vector<StaffLineSegment> lines;
    std::vector<StaffAnchor> anchors;
    double min_x, max_x, min_y, max_y;

    RawStaff(int id, std::vector<StaffLineSegment> ls, std::vector<StaffAnchor> as)
        : staff_id(id), lines(std::move(ls)), anchors(std::move(as)) {
        Contour all;
        for (auto& l : lines)
            for (auto& f : l.staff_fragments) all.insert(all.end(), f.contours.begin(), f.contours.end());
        box = RBox::rotated(cv::minAreaRect(all), all, id);
        min_x = box.center().x - box.size().width / 2;
        max_x = box.center().x + box.size().width / 2;
        min_y = box.center().y - box.size().height / 2;
        max_y = box.center().y + box.size().height / 2;
    }
    RawStaff merge(const RawStaff& other) const {
        std::vector<StaffLineSegment> ls;
        for (size_t i = 0; i < lines.size(); i++) ls.push_back(other.lines[i].merge(lines[i]));
        auto as = anchors;
        as.insert(as.end(), other.anchors.begin(), other.anchors.end());
        return RawStaff(staff_id, ls, as);
    }
};

std::vector<StaffLineSegment> connect_staff_lines(const std::vector<RBox>& staff_lines, double unit_size) {
    std::vector<RBox> sorted = staff_lines;
    std::stable_sort(sorted.begin(), sorted.end(),
                     [](const RBox& a, const RBox& b) { return a.bottom_left.x > b.bottom_left.x; });
    std::vector<std::vector<RBox>> result;
    std::vector<int> active;  // indices into result
    double last_cleanup_at_x = 0;
    double max_gap = 5 * unit_size;
    while (!sorted.empty()) {
        RBox current = sorted.back();
        sorted.pop_back();
        double x = current.bottom_left.x;
        if (x - last_cleanup_at_x > max_gap) {
            std::vector<int> keep;
            for (int i : active)
                if (x - result[i].back().bottom_right.x < max_gap) keep.push_back(i);
            active = keep;
            last_cleanup_at_x = x;
        }
        if (current.box.size.width < unit_size / 5) continue;  // is_short_line
        bool connected = false;
        for (int i : active)
            if (result[i].back().is_overlapping_extrapolated(current, unit_size)) {
                result[i].push_back(current);
                connected = true;
            }
        if (!connected) {
            result.push_back({current});
            active.push_back(int(result.size()) - 1);
        }
    }
    std::stable_sort(result.begin(), result.end(),
                     [](auto& a, auto& b) { return a[0].box.center.y < b[0].box.center.y; });
    std::vector<StaffLineSegment> out;
    for (size_t i = 0; i < result.size(); i++) out.emplace_back(int(i), result[i]);
    return out;
}

double extrapolated_line_y(const StaffLineSegment& line, double x) {
    const RBox* f = line.get_at(x);
    return (f ? *f : line.staff_fragments[0]).get_center_extrapolated(x);
}

bool are_lines_crossing(const std::vector<StaffLineSegment>& lines) {
    for (size_t i = 0; i < lines.size(); i++)
        for (size_t j = i + 1; j < lines.size(); j++) {
            double s = std::max(lines[i].min_x, lines[j].min_x), e = std::min(lines[i].max_x, lines[j].max_x);
            if (s >= e) continue;
            double ds = extrapolated_line_y(lines[i], s) - extrapolated_line_y(lines[j], s);
            double de = extrapolated_line_y(lines[i], e) - extrapolated_line_y(lines[j], e);
            if (ds == 0 || de == 0 || (ds > 0) != (de > 0)) return true;
        }
    return false;
}

bool are_lines_parallel(const std::vector<StaffLineSegment>& lines, double unit_size) {
    std::vector<double> angles;
    std::vector<const RBox*> frags;
    for (auto& l : lines)
        for (auto& f : l.staff_fragments) angles.push_back(f.angle()), frags.push_back(&f);
    if (angles.empty()) return false;
    double avg = mean(angles);
    for (auto* f : frags)
        if (std::abs(f->angle() - avg) > 10 && f->size().width > 2 * unit_size) return false;
    return true;
}

bool begins_or_ends_on_one_staff_line(const RBox& line, const std::vector<StaffLineSegment>& staff_lines,
                                      double unit_size) {
    for (auto& sl : staff_lines) {
        const RBox* f = sl.get_at(line.center().x);
        if (!f) continue;
        if (std::abs(f->get_center_extrapolated(line.center().x) - line.center().y) < unit_size) return true;
    }
    return false;
}

std::vector<StaffAnchor> find_staff_anchors(const std::vector<RBox>& staff_lines, const std::vector<RBox>& anchor_symbols,
                                            bool are_clefs) {
    std::vector<StaffAnchor> result;
    for (auto& center_symbol : anchor_symbols) {
        std::vector<RBox> adjacent;
        if (are_clefs)
            for (float dx : {-10.f, 0.f, 10.f, 30.f, 60.f, 80.f})
                adjacent.push_back(dx == 0 ? center_symbol : center_symbol.move_to_x_horizontal_by(dx));
        else
            for (float dx : {-10.f, -5.f, 0.f, 5.f, 10.f})
                adjacent.push_back(dx == 0 ? center_symbol : center_symbol.move_to_x_horizontal_by(dx));
        for (auto& symbol : adjacent) {
            double estimated_unit_size = py_round(symbol.size().height / (kLines - 1));
            RBox thickened = symbol.make_box_taller(float(estimated_unit_size));
            std::vector<RBox> overlapping;
            for (auto& l : staff_lines)
                if (l.is_intersecting(thickened)) overlapping.push_back(l);
            auto connected = connect_staff_lines(overlapping, estimated_unit_size);
            if (connected.size() > size_t(kLines)) {
                std::vector<StaffLineSegment> keep;
                for (auto& l : connected)
                    if (l.max_x - l.min_x > 2 * estimated_unit_size) keep.push_back(l);
                connected = keep;
            }
            if (connected.size() != size_t(kLines)) continue;
            if (!are_lines_parallel(connected, estimated_unit_size)) continue;
            if (are_lines_crossing(connected)) continue;
            if (!are_clefs && !begins_or_ends_on_one_staff_line(symbol, connected, estimated_unit_size)) continue;
            result.emplace_back(connected, symbol);
        }
    }
    return result;
}

int get_staff_for_anchor(const StaffAnchor& anchor, const std::vector<RawStaff>& staffs) {
    for (size_t s = 0; s < staffs.size(); s++)
        for (size_t i = 0; i < anchor.staff_lines.size(); i++)
            if (is_subset(anchor.staff_lines[i].uids(), staffs[s].lines[i].uids())) return int(s);
    return -1;
}

std::vector<RawStaff> find_raw_staffs_by_connecting_line_fragments(const std::vector<StaffAnchor>& anchors,
                                                                   const std::vector<RBox>& staff_fragments) {
    std::vector<RawStaff> staffs;
    int staff_id = 0;
    for (auto& anchor : anchors) {
        int existing = get_staff_for_anchor(anchor, staffs);
        std::vector<RBox> fragments;
        for (auto& f : staff_fragments)
            if (f.center().y >= anchor.zone_start && f.center().y <= anchor.zone_stop) fragments.push_back(f);
        auto connected = connect_staff_lines(fragments, anchor.average_unit_size);
        std::vector<StaffLineSegment> lines;
        for (auto& al : anchor.staff_lines) {
            auto req = al.uids();
            std::vector<const StaffLineSegment*> matching;
            for (auto& l : connected)
                if (is_subset(req, l.uids())) matching.push_back(&l);
            lines.push_back(matching.size() == 1 ? *matching[0] : al);
        }
        RawStaff fresh(staff_id, lines, {anchor});
        if (existing >= 0) {
            RawStaff merged = staffs[existing].merge(fresh);
            staffs.erase(staffs.begin() + existing);
            staffs.push_back(merged);
        } else {
            staffs.push_back(fresh);
        }
        staff_id++;
    }
    return staffs;
}

std::vector<RawStaff> remove_duplicate_staffs(const std::vector<RawStaff>& staffs) {
    std::vector<RawStaff> result;
    for (auto& staff : staffs) {
        std::vector<int> overlapping;
        for (size_t i = 0; i < result.size(); i++)
            if (staff.box.is_overlapping(result[i].box)) overlapping.push_back(int(i));
        if (overlapping.empty()) {
            result.push_back(staff);
            continue;
        }
        if (overlapping.size() >= 2) continue;
        if (result[overlapping[0]].anchors.size() < staff.anchors.size()) {
            result.erase(result.begin() + overlapping[0]);
            result.push_back(staff);
        }
    }
    return result;
}

bool gap_has_ink(const RawStaff& left, const RawStaff& right, const cv::Mat& ink) {
    int x0 = std::max(int(left.max_x), 0), x1 = int(right.min_x);
    int y0 = std::max(int(std::min(left.min_y, right.min_y)), 0);
    int y1 = int(std::max(left.max_y, right.max_y));
    if (x1 <= x0) return true;
    x1 = std::min(x1, ink.cols);
    y1 = std::min(y1, ink.rows);
    if (x1 <= x0) return false;  // numpy: mean of no columns is nan, and nan >= 0.5 is False
    int with_ink = 0;
    for (int x = x0; x < x1; x++) {
        bool any = false;
        for (int y = y0; y < y1 && !any; y++) any = ink.at<uchar>(y, x) > 0;
        with_ink += any;
    }
    return double(with_ink) / double(x1 - x0) >= 0.5;
}

bool continues(const RawStaff& left, const RawStaff& right) {
    std::vector<double> units;
    for (auto& a : left.anchors) units.push_back(a.average_unit_size);
    for (auto& a : right.anchors) units.push_back(a.average_unit_size);
    double unit = mean(units);
    double gap = right.min_x - left.max_x;
    if (unit <= 0 || gap < 0 || gap > 15 * unit) return false;
    int line_up = 0;
    for (size_t i = 0; i < left.lines.size(); i++) {
        auto& ll = left.lines[i];
        auto& rl = right.lines[i];
        double ly = ll.staff_fragments.back().get_center_extrapolated(ll.max_x);
        double ry = rl.staff_fragments.front().get_center_extrapolated(rl.min_x);
        if (std::abs(ly - ry) <= unit / 2) line_up++;
    }
    return line_up >= kLines - 1;
}

std::vector<RawStaff> merge_staffs_in_same_row(std::vector<RawStaff> result, const cv::Mat& ink) {
    std::stable_sort(result.begin(), result.end(), [](auto& a, auto& b) { return a.min_x < b.min_x; });
    size_t i = 0;
    while (i < result.size()) {
        int right = -1;
        for (size_t j = i + 1; j < result.size(); j++)
            if (continues(result[i], result[j]) && gap_has_ink(result[i], result[j], ink)) {
                right = int(j);
                break;
            }
        if (right < 0) {
            i++;
            continue;
        }
        RawStaff merged = result[i].merge(result[right]);
        result.erase(result.begin() + right);
        result[i] = merged;
    }
    return result;
}

std::vector<StaffPoint> resample_staff_segment(const StaffAnchor& anchor, const RawStaff& staff,
                                               const std::vector<int>& axis_range) {
    std::vector<StaffPoint> out;
    double x0 = anchor.symbol.center().x;
    std::vector<double> centers, angles;
    for (auto& l : anchor.staff_lines) {
        centers.push_back(l.staff_fragments[0].get_center_extrapolated(x0));
        angles.push_back(l.staff_fragments[0].angle());
    }
    StaffPoint previous(x0, centers, mean(angles));
    double unit = anchor.average_unit_size;
    for (int x : axis_range) {
        std::vector<const RBox*> lines;
        for (auto& l : staff.lines) lines.push_back(l.get_at(x));
        std::vector<std::optional<double>> axis(lines.size());
        std::vector<double> values;
        bool all_none = true;
        for (size_t i = 0; i < lines.size(); i++)
            if (lines[i]) {
                axis[i] = lines[i]->get_center_extrapolated(x);
                values.push_back(*axis[i]);
                all_none = false;
            }
        if (all_none) continue;
        // homr indexes axis_center with the positions of the filtered list; kept as is.
        for (size_t i = 0; i + 1 < values.size(); i++)
            if (values[i + 1] - values[i] < 0.5 * unit) {
                axis[i] = std::nullopt;
                axis[i + 1] = std::nullopt;
            }
        for (size_t i = 0; i < previous.y.size() && i < axis.size(); i++)
            if (axis[i] && std::abs(*axis[i] - previous.y[i]) > 0.5 * unit) axis[i] = std::nullopt;
        int prev_center = -1;
        int n = int(axis.size());
        std::vector<int> order;
        for (int i = 0; i < n; i++) order.push_back(i);
        for (int i = n - 1; i >= 0; i--) order.push_back(i);
        for (int i : order) {
            if (axis[i]) prev_center = i;
            else if (prev_center >= 0 && axis[prev_center]) axis[i] = *axis[prev_center] + unit * (i - prev_center);
        }
        bool incomplete = false;
        for (auto& a : axis) incomplete |= !a.has_value();
        if (incomplete) continue;
        std::vector<double> ang, ys;
        for (auto* l : lines) if (l) ang.push_back(l->angle());
        for (auto& a : axis) ys.push_back(*a);
        previous = StaffPoint(x, ys, mean(ang));
        out.push_back(previous);
    }
    return out;
}

std::optional<Staff> resample_staff(const RawStaff& staff) {
    auto anchors = staff.anchors;
    std::stable_sort(anchors.begin(), anchors.end(),
                     [](auto& a, auto& b) { return a.symbol.center().x < b.symbol.center().x; });
    const int d = 10;
    auto round_to_density = [&](double x) { return long(py_round(x / d)) * d; };
    double start = std::floor(staff.min_x / d) * d;
    double stop = (std::floor(staff.max_x / d) + 1) * d;
    std::vector<StaffPoint> grid;
    double x = start;
    for (size_t i = 0; i < anchors.size(); i++) {
        auto& a = anchors[i];
        auto to_left = prange(round_to_density(x), round_to_density(a.symbol.center().x), d);
        long right_start, right_stop;
        if (i + 1 < anchors.size()) {
            right_start = long(a.symbol.center().x);
            right_stop = long((a.symbol.center().x + anchors[i + 1].symbol.center().x) / 2);
        } else {
            right_start = round_to_density(a.symbol.center().x);
            right_stop = round_to_density(stop);
        }
        auto to_right = prange(right_start, right_stop, d);
        x = double(right_stop);
        std::vector<int> left_rev(to_left.rbegin(), to_left.rend());
        auto left = resample_staff_segment(a, staff, left_rev);
        grid.insert(grid.end(), left.rbegin(), left.rend());
        auto right = resample_staff_segment(a, staff, to_right);
        grid.insert(grid.end(), right.begin(), right.end());
    }
    if (grid.empty()) return std::nullopt;  // homr would raise here
    return Staff(grid);
}

std::vector<StaffAnchor> filter_unusual_anchors(const std::vector<StaffAnchor>& anchors) {
    if (anchors.empty()) return anchors;
    std::vector<double> u;
    for (auto& a : anchors) u.push_back(a.average_unit_size);
    double m = mean(u), s = pstd(u);
    std::vector<StaffAnchor> out;
    for (auto& a : anchors)
        if (!(std::abs(a.average_unit_size - m) > 3 * s)) out.push_back(a);
    return out;
}

std::vector<std::pair<int, int>> init_zone(const std::vector<StaffAnchor>& clef_anchors, int width) {
    std::vector<std::pair<int, int>> ranges;
    for (auto& c : clef_anchors)
        ranges.push_back({std::max(int(c.symbol.bottom_left.x), 0), std::min(int(c.symbol.top_right.x + 10), width)});
    std::stable_sort(ranges.begin(), ranges.end(), [](auto& a, auto& b) { return a.first < b.first; });
    std::vector<std::pair<int, int>> out;
    for (size_t i = 0; i < ranges.size(); i++) {
        if (i == 0) out.push_back(ranges[i]);
        else if (ranges[i].first < out.back().second) out.back() = {out.back().first, ranges[i].second};
        else out.push_back(ranges[i]);
    }
    return out;
}

std::vector<int> filter_line_peak_groups(const std::vector<int>& peaks) {
    std::vector<double> gaps;
    for (size_t i = 1; i < peaks.size(); i++) gaps.push_back(peaks[i] - peaks[i - 1]);
    std::sort(gaps.begin(), gaps.end());
    size_t count = std::max<size_t>(5, size_t(py_round(peaks.size() * 0.2)));
    std::vector<double> first(gaps.begin(), gaps.begin() + std::min(count, gaps.size()));
    double max_gap = mean(first) * 1.5;
    std::vector<double> ext = {peaks[0] - max_gap - 1};
    for (int p : peaks) ext.push_back(p);
    std::vector<int> groups;
    int group = -1;
    for (size_t i = 1; i < ext.size(); i++) {
        if (ext[i] - ext[i - 1] > max_gap) group++;
        groups.push_back(group);
    }
    return groups;
}

std::vector<std::vector<int>> find_horizontal_lines(const cv::Mat& image, double unit_size) {
    std::vector<double> count(image.rows + 2, 0.0);
    for (int y = 0; y < image.rows; y++) count[y + 1] = cv::countNonZero(image.row(y));
    double s = pstd(count);
    if (s == 0) return {};
    double m = mean(count);
    std::vector<double> norm;
    for (double c : count) norm.push_back((c - m) / s);
    auto centers = find_peaks(norm, 0.0, 0.7 * unit_size, 1.0);
    for (int& c : centers) c -= 1;
    if (centers.size() < size_t(kLines)) return {};
    auto groups = filter_line_peak_groups(centers);
    std::map<int, std::vector<int>> grouped;
    std::vector<int> order;
    for (size_t i = 0; i < centers.size(); i++) {
        if (!grouped.count(groups[i])) order.push_back(groups[i]);
        grouped[groups[i]].push_back(centers[i]);
    }
    std::vector<std::vector<int>> complete;
    for (int g : order)
        if (grouped[g].size() == size_t(kLines)) {
            auto v = grouped[g];
            std::sort(v.begin(), v.end());
            complete.push_back(v);
        }
    return complete;
}

std::vector<RBox> find_five_line_groups(const cv::Mat& image, const std::vector<std::pair<int, int>>& zones,
                                        double unit_size) {
    std::vector<RBox> result;
    for (auto& [a, b] : zones) {
        if (b <= a) continue;  // empty slice: no lines
        auto groups = find_horizontal_lines(image.colRange(a, b), unit_size);
        for (auto& g : groups) {
            int min_y = g.front(), max_y = g.back();
            double cy = (min_y + max_y) / 2.0, cx = a + (b - a) / 2.0;
            cv::RotatedRect r(cv::Point2f(float(int(cx)), float(int(cy))), cv::Size2f(float(b - a), float(max_y - min_y)), 0);
            result.push_back(RBox::rotated(r, {}, 0));
        }
    }
    return result;
}

std::vector<RBox> predict_other_anchors_from_clefs(const std::vector<StaffAnchor>& clef_anchors, const cv::Mat& image) {
    if (clef_anchors.empty()) return {};
    std::vector<double> u;
    std::vector<RBox> symbols;
    for (auto& a : clef_anchors) u.push_back(a.average_unit_size), symbols.push_back(a.symbol);
    auto result = find_five_line_groups(image, init_zone(clef_anchors, image.cols), mean(u));
    std::vector<RBox> out;
    for (auto& r : result)
        if (!r.is_overlapping_with_any(symbols)) out.push_back(r);
    return out;
}

std::pair<double, double> main_column(const std::vector<std::pair<double, double>>& extents) {
    double longest = 0;
    for (auto& [l, r] : extents) longest = std::max(longest, r - l);
    std::vector<double> ls, rs;
    for (auto& [l, r] : extents)
        if (r - l >= 0.75 * longest) ls.push_back(l), rs.push_back(r);
    return {median(ls), median(rs)};
}

double share_in_column(double left, double right, std::pair<double, double> column) {
    double inside = std::min(right, column.second) - std::max(left, column.first);
    return right > left ? inside / (right - left) : 0.0;
}

std::vector<RawStaff> find_staffs_without_clef(const std::vector<RawStaff>& raw_staffs,
                                               const std::vector<StaffAnchor>& clef_anchors,
                                               const std::vector<RBox>& staff_fragments, const cv::Mat& image) {
    if (raw_staffs.empty() || clef_anchors.empty()) return {};
    std::vector<double> u;
    for (auto& a : clef_anchors) u.push_back(a.average_unit_size);
    double unit = mean(u);
    int width = image.cols;
    int slice = std::max(10, int(2 * unit));
    std::vector<std::pair<int, int>> zones;
    for (double f : {0.2, 0.35, 0.5, 0.65, 0.8}) zones.push_back({int(f * width), std::min(width, int(f * width) + slice)});
    auto boxes = find_five_line_groups(image, zones, unit);
    auto anchors = filter_unusual_anchors(find_staff_anchors(staff_fragments, boxes, true));
    auto candidates = remove_duplicate_staffs(find_raw_staffs_by_connecting_line_fragments(anchors, staff_fragments));
    std::vector<std::pair<double, double>> ext;
    for (auto& s : raw_staffs) ext.push_back({s.min_x, s.max_x});
    auto column = main_column(ext);
    double min_width = (column.second - column.first) / 2;
    std::vector<RawStaff> out;
    for (auto& c : candidates) {
        bool overlaps = false;
        for (auto& s : raw_staffs) overlaps |= c.box.is_overlapping(s.box);
        if (c.max_x - c.min_x >= min_width && share_in_column(c.min_x, c.max_x, column) >= 0.9 && !overlaps)
            out.push_back(c);
    }
    return out;
}

std::vector<Staff> filter_edge_of_vision(const std::vector<Staff>& staffs, cv::Size shape) {
    std::vector<double> widths;
    for (auto& s : staffs) widths.push_back(s.max_x - s.min_x);
    double usual = mean(widths);
    std::vector<Staff> out;
    for (auto& s : staffs) {
        if (s.max_y >= shape.height || s.min_y < 0) continue;
        bool shorter = s.max_x - s.min_x < usual / 2;
        bool beyond = s.min_x < 0.01 * shape.width || s.max_x > 0.99 * shape.width;
        if (beyond && shorter) continue;
        out.push_back(s);
    }
    return out;
}

std::vector<Staff> filter_neighbor_page(const std::vector<Staff>& staffs) {
    if (staffs.empty()) return staffs;
    std::vector<std::pair<double, double>> ext;
    for (auto& s : staffs) ext.push_back({s.min_x, s.max_x});
    auto column = main_column(ext);
    double min_width = (column.second - column.first) / 2;
    std::vector<Staff> out;
    for (auto& s : staffs)
        if (s.max_x - s.min_x >= min_width || share_in_column(s.min_x, s.max_x, column) >= 0.5) out.push_back(s);
    return out;
}

}  // namespace

std::vector<int> find_peaks(const std::vector<double>& x, std::optional<double> height, std::optional<double> distance,
                            std::optional<double> prominence) {
    int n = int(x.size());
    if (n < 3) return {};
    std::vector<int> peaks;
    int i = 1;
    while (i < n - 1) {
        if (x[i] > x[i - 1]) {
            int j = i;
            while (j < n - 1 && x[j] == x[j + 1]) j++;
            if (j < n - 1 && x[j] > x[j + 1]) peaks.push_back((i + j) / 2);
            i = j + 1;
        } else if (x[i] == x[i - 1]) {
            int j = i;
            while (j < n - 1 && x[j] == x[j + 1]) j++;
            if (j < n - 1 && x[j] > x[j + 1]) peaks.push_back((i + j) / 2);
            i = j + 1;
        } else {
            i++;
        }
    }
    if (height) {
        std::vector<int> k;
        for (int p : peaks) if (x[p] >= *height) k.push_back(p);
        peaks = k;
    }
    if (prominence) {
        std::vector<int> k;
        for (int p : peaks) {
            double lm = x[p], rm = x[p];
            for (int q = p - 1; q >= 0; q--) { if (x[q] > x[p]) break; lm = std::min(lm, x[q]); }
            for (int q = p + 1; q < n; q++) { if (x[q] > x[p]) break; rm = std::min(rm, x[q]); }
            if (x[p] - std::max(lm, rm) >= *prominence) k.push_back(p);
        }
        peaks = k;
    }
    if (distance && peaks.size() > 1) {
        // np.argsort (quicksort, not stable) then reversed: ties in height go by original order
        // reversed for a stable sort; homr's peaks rarely tie in height.
        std::vector<int> idx(peaks.size());
        std::iota(idx.begin(), idx.end(), 0);
        std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) { return x[peaks[a]] < x[peaks[b]]; });
        std::reverse(idx.begin(), idx.end());
        std::vector<int> keep;
        for (int id : idx) {
            int p = peaks[id];
            bool ok = true;
            for (int k : keep) if (std::abs(k - p) < *distance) ok = false;
            if (ok) keep.push_back(p);
        }
        std::sort(keep.begin(), keep.end());
        peaks = keep;
    }
    return peaks;
}

cv::Mat make_lines_stronger(const cv::Mat& img, cv::Size kernel_size) {
    cv::Mat k = cv::getStructuringElement(cv::MORPH_ELLIPSE, kernel_size), out;
    cv::dilate(img, out, k);
    cv::threshold(out, out, 0.1, 1, cv::THRESH_BINARY);
    return out;
}

std::vector<RBox> break_wide_fragments(const std::vector<RBox>& fragments, int limit) {
    std::vector<RBox> result;
    for (auto& fragment : fragments) {
        RBox remaining = fragment;
        while (remaining.size().width > limit) {
            int min_x = INT_MAX;
            for (auto& c : remaining.contours) min_x = std::min(min_x, c.x);
            Contour left, right;
            for (auto& c : remaining.contours) (c.x < min_x + limit ? left : right).push_back(c);
            auto by_x = [](const cv::Point& a, const cv::Point& b) { return a.x < b.x; };
            std::stable_sort(left.begin(), left.end(), by_x);
            std::stable_sort(right.begin(), right.end(), by_x);
            if (left.empty() || right.empty()) break;
            left.push_back(right[0]);
            right.push_back(left.back());  // contours_left[-1], which is now contours_right[0]
            result.push_back(create_rotated_bounding_box(left, remaining.debug_id));
            remaining = create_rotated_bounding_box(right, remaining.debug_id);
        }
        result.push_back(remaining);
    }
    return result;
}

std::optional<double> estimate_unit_size_from_clefs(const std::vector<RBox>& staff_fragments,
                                                    const std::vector<RBox>& clefs_keys) {
    auto anchors = find_staff_anchors(staff_fragments, clefs_keys, true);
    if (anchors.empty()) return std::nullopt;
    std::vector<double> u;
    for (auto& a : anchors) u.push_back(a.average_unit_size);
    return median(u);
}

namespace {

/// Where the page beside this one starts: x = slope * y + at.
struct Gutter {
    double slope, at;
    double x(double y) const { return slope * y + at; }
};

/// Two facing pages in one picture: the right one's staffs start under each other, and a staff that runs on through that line has been
/// joined across the fold. Its box is then as tall as both pages' curves, so the staff under it was dropped as a duplicate, and what
/// was left was paired wrongly. Only looked for when the left page's staffs, treble and bass, no longer come to an even number, or
/// when so many are joined (three or more, with three or more that do end at the fold) that `hymn_systems` can't tell where the hymn
/// ends: then a line lost its last bar and another ran on into the facing page. Otherwise `hymn_systems` cuts the joined ones back,
/// and the reader sees them as they were found.
std::optional<Gutter> gutter_between_pages(const std::vector<RawStaff>& raw, const std::vector<StaffAnchor>& clef_anchors) {
    if (clef_anchors.empty()) return std::nullopt;
    std::vector<double> units;
    for (auto& a : clef_anchors) units.push_back(a.average_unit_size);
    const double unit = median(units);
    std::vector<cv::Point2d> starts;
    double leftmost = 1e300;
    for (auto& s : raw) leftmost = std::min(leftmost, s.min_x);
    for (auto& s : raw) starts.push_back({s.min_x, (s.min_y + s.max_y) / 2});
    std::optional<Gutter> best;
    size_t most = 3;  // four that line up: fewer can be chance, or one staff broken in two at a bar line
    for (size_t i = 0; i < starts.size(); i++)
        for (size_t j = i + 1; j < starts.size(); j++) {
            double dy = starts[j].y - starts[i].y;
            if (std::abs(dy) < 5 * unit) continue;
            double slope = (starts[j].x - starts[i].x) / dy;
            if (std::abs(slope) > 0.35) continue;
            Gutter g{slope, starts[i].x - slope * starts[i].y};
            size_t on = 0;
            for (auto& p : starts) on += std::abs(p.x - g.x(p.y)) < 2 * unit;
            if (on <= most) continue;
            // The left page's other staffs end at the fold, and none starts just short of it: else the line is only the hymn's own
            // left edge, taken at a slant.
            int left = 0, crossed = 0, ended = 0, short_of = 0;
            for (auto& s : raw) {
                double x = g.x(s.box.center().y);
                if (s.min_x >= x - 2 * unit) continue;
                if (s.min_x >= x - 10 * unit && s.max_x > x + 5 * unit) short_of++;
                if (s.min_x >= x - 10 * unit || s.min_x > (leftmost + x) / 2) continue;  // not a scrap from the middle of a line
                left++;
                if (s.max_x > x + 5 * unit) crossed++;
                else if (s.max_x < x + unit) ended++;
            }
            bool one_missing = left % 2 == 1 && short_of == 0 && ended >= std::max(crossed, 2);
            bool many_joined = crossed >= 3 && ended >= 3;
            if (crossed > 0 && (one_missing || many_joined))
                best = Gutter{slope, g.at - 1.5 * unit}, most = on;
        }
    return best;
}

std::vector<RBox> on_side(const std::vector<RBox>& boxes, const Gutter& gutter, bool left) {
    std::vector<RBox> out;
    for (auto& b : boxes)
        if ((b.center().x < gutter.x(b.center().y)) == left) out.push_back(b);
    return out;
}

/// The pieces of staff line on one side of the gutter; one that crosses it is cut there.
std::vector<RBox> cut_at(const std::vector<RBox>& fragments, const Gutter& gutter, bool left) {
    std::vector<RBox> out;
    for (auto& f : fragments) {
        const double x = gutter.x(f.center().y), half = f.size().width / 2;
        if ((left ? f.center().x + half <= x : f.center().x - half >= x)) {
            out.push_back(f);
            continue;
        }
        if (left ? f.center().x - half >= x - 2 : f.center().x + half <= x + 2) continue;
        Contour kept;
        for (auto& c : f.contours)
            if (left ? c.x < x : c.x > x) kept.push_back(c);
        const double y = f.get_center_extrapolated(x), thick = f.size().height / 2;
        kept.push_back(cv::Point(int(x), int(std::floor(y - thick))));
        kept.push_back(cv::Point(int(x), int(std::ceil(y + thick))));
        out.push_back(create_rotated_bounding_box(kept, f.debug_id));
    }
    return out;
}

std::vector<RawStaff> find_raw_staffs(const cv::Mat& image, const cv::Mat& ink, const std::vector<RBox>& staff_fragments,
                                      const std::vector<RBox>& clefs_keys, const std::vector<RBox>& likely_bar_or_rests_lines,
                                      std::vector<StaffAnchor>& clef_anchors) {
    clef_anchors = find_staff_anchors(staff_fragments, clefs_keys, true);
    auto anchors = clef_anchors;
    auto other_clefs = predict_other_anchors_from_clefs(clef_anchors, image);
    auto more = find_staff_anchors(staff_fragments, other_clefs, true);
    anchors.insert(anchors.end(), more.begin(), more.end());
    more = find_staff_anchors(staff_fragments, likely_bar_or_rests_lines, false);
    anchors.insert(anchors.end(), more.begin(), more.end());
    anchors = filter_unusual_anchors(anchors);
    auto raw = remove_duplicate_staffs(find_raw_staffs_by_connecting_line_fragments(anchors, staff_fragments));
    raw = merge_staffs_in_same_row(raw, ink);
    auto without_clef = find_staffs_without_clef(raw, clef_anchors, staff_fragments, image);
    raw.insert(raw.end(), without_clef.begin(), without_clef.end());
    return raw;
}

}  // namespace

std::vector<Staff> detect_staff(const cv::Mat& image, const std::vector<RBox>& staff_fragments,
                                const std::vector<RBox>& clefs_keys, const std::vector<RBox>& likely_bar_or_rests_lines,
                                const cv::Mat& symbols) {
    cv::Mat ink = (image > 0) | (symbols > 0);
    std::vector<StaffAnchor> clef_anchors;
    auto raw = find_raw_staffs(image, ink, staff_fragments, clefs_keys, likely_bar_or_rests_lines, clef_anchors);
    if (auto gutter = gutter_between_pages(raw, clef_anchors)) {
        raw.clear();
        for (bool left : {true, false}) {
            auto part = find_raw_staffs(image, ink, cut_at(staff_fragments, *gutter, left), on_side(clefs_keys, *gutter, left),
                                        on_side(likely_bar_or_rests_lines, *gutter, left), clef_anchors);
            raw.insert(raw.end(), part.begin(), part.end());
        }
    }
    std::vector<Staff> staffs;
    for (auto& r : raw)
        if (auto s = resample_staff(r)) staffs.push_back(*s);
    staffs = filter_edge_of_vision(staffs, image.size());
    staffs = filter_neighbor_page(staffs);
    std::stable_sort(staffs.begin(), staffs.end(), [](auto& a, auto& b) { return a.min_y < b.min_y; });
    return staffs;
}

}  // namespace homr
