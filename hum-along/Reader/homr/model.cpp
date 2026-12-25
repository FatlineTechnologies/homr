// Port of homr's model.py (StaffPoint, Staff, MultiStaff) and constants it uses.
#include "model.hpp"
#include <algorithm>
#include <map>
#include <numeric>
#include <set>
#include <stdexcept>

namespace homr {

static int g_staff_uid = 0;

static double mean(const std::vector<double>& v) {
    return v.empty() ? NAN : std::accumulate(v.begin(), v.end(), 0.0) / double(v.size());
}

static double median(std::vector<double> v) {
    if (v.empty()) return NAN;
    std::sort(v.begin(), v.end());
    size_t n = v.size();
    return n % 2 ? v[n / 2] : (v[n / 2 - 1] + v[n / 2]) / 2;
}

StaffPoint::StaffPoint(double x_, std::vector<double> y_, double angle_) : x(x_), y(std::move(y_)), angle(angle_) {
    if (y.size() % 5 != 0) throw std::runtime_error("A staff must consist of 5, 10, ... lines");
    std::vector<double> d;
    for (size_t i = 1; i < y.size(); i++) d.push_back(y[i] - y[i - 1]);
    average_unit_size = mean(d);
}

StaffPoint StaffPoint::merge(const StaffPoint& o) const {
    if (std::abs(x - o.x) > 1e-3) throw std::runtime_error("Can't merge points at different positions");
    std::vector<double> all = y;
    all.insert(all.end(), o.y.begin(), o.y.end());
    std::sort(all.begin(), all.end());
    return StaffPoint(x, all, (angle + o.angle) / 2);
}

int StaffPoint::find_position_in_unit_sizes(const RBox& box) const {
    double cy = box.center().y;
    size_t best = 0;
    for (size_t i = 1; i < y.size(); i++)
        if (std::abs(y[i] - cy) < std::abs(y[best] - cy)) best = i;
    double distance = y[best] - cy;
    int in_units = int(py_round(2 * distance / average_unit_size));
    return 2 * int(y.size() - best) + in_units - 1;
}

StaffPoint StaffPoint::transform_coordinates(const std::function<cv::Point2d(cv::Point2d)>& f) const {
    std::vector<double> ys;
    double sx = 0;
    for (double v : y) {
        auto p = f({x, v});
        sx += p.x;
        ys.push_back(p.y);
    }
    return StaffPoint(sx / double(y.size()), ys, angle);
}

AxisBox StaffPoint::to_bounding_box() const { return {int(x), int(y.front()), int(x), int(y.back())}; }

Staff::Staff(std::vector<StaffPoint> g) : grid(std::move(g)) {
    if (grid.empty()) throw std::runtime_error("empty staff");
    min_x = grid.front().x;
    max_x = grid.back().x;
    min_y = 1e300;
    max_y = -1e300;
    std::vector<double> units;
    for (auto& p : grid) {
        min_y = std::min(min_y, *std::min_element(p.y.begin(), p.y.end()));
        max_y = std::max(max_y, *std::max_element(p.y.begin(), p.y.end()));
        units.push_back(p.average_unit_size);
    }
    average_unit_size = median(units);
    uid = ++g_staff_uid;
}

bool Staff::is_on_staff_zone(const RBox& item) const {
    const StaffPoint* p = get_at(item.center().x);
    if (!p) return false;
    double tol = 4 * average_unit_size;  // max_number_of_ledger_lines
    return !(item.center().y > p->y.back() + tol || item.center().y < p->y.front() - tol);
}

Staff Staff::merge(const Staff& other) const {
    // Python dicts keyed by int(round(x)); later points with the same key win.
    std::map<int, const StaffPoint*> a, b;
    for (auto& p : grid) a[int(py_round(p.x))] = &p;
    for (auto& p : other.grid) b[int(py_round(p.x))] = &p;
    std::vector<StaffPoint> g;
    for (auto& [x, p] : a)
        if (b.count(x)) g.push_back(p->merge(*b[x]));
    Staff result(g);
    result.notes = notes;
    result.notes.insert(result.notes.end(), other.notes.begin(), other.notes.end());
    result.is_grandstaff = true;
    return result;
}

std::optional<std::pair<Staff, Staff>> Staff::split() const {
    std::vector<StaffPoint> up, low;
    std::vector<double> bounds;
    for (auto& p : grid) {
        if (p.y.size() != 10) continue;
        up.emplace_back(p.x, std::vector<double>(p.y.begin(), p.y.begin() + 5), p.angle);
        low.emplace_back(p.x, std::vector<double>(p.y.begin() + 5, p.y.end()), p.angle);
        bounds.push_back((p.y[4] + p.y[5]) / 2);
    }
    if (up.empty()) return std::nullopt;
    Staff upper(up), lower(low);
    double boundary = median(bounds);
    for (auto& n : notes) (n.box.center().y < boundary ? upper : lower).notes.push_back(n);
    return std::make_pair(upper, lower);
}

const StaffPoint* Staff::get_at(double x) const {
    const StaffPoint* best = &grid.front();
    for (auto& p : grid)
        if (std::abs(p.x - x) < std::abs(best->x - x)) best = &p;
    if (std::abs(best->x - x) > 50) return nullptr;  // staff_position_tolerance
    return best;
}

double Staff::y_distance_to(cv::Point2d pt) const {
    const StaffPoint* p = get_at(pt.x);
    if (!p) return 1e10;
    double m = 1e300;
    for (double v : p->y) m = std::min(m, std::abs(v - pt.y));
    return m;
}

Staff Staff::transform_coordinates(const std::function<cv::Point2d(cv::Point2d)>& f) const {
    std::vector<StaffPoint> g;
    for (auto& p : grid) g.push_back(p.transform_coordinates(f));
    Staff s(g);
    s.is_grandstaff = is_grandstaff;
    return s;  // symbols are not needed after this step
}

MultiStaff::MultiStaff(std::vector<StaffPtr> s, std::vector<RBox> c) : staffs(std::move(s)), connections(std::move(c)) {
    std::stable_sort(staffs.begin(), staffs.end(), [](auto& a, auto& b) { return a->min_y < b->min_y; });
}

MultiStaff MultiStaff::merge(const MultiStaff& other) const {
    std::vector<StaffPtr> us;
    std::vector<RBox> uc;
    auto add_staff = [&](const StaffPtr& s) {
        for (auto& u : us) if (u.get() == s.get()) return;
        us.push_back(s);
    };
    auto add_conn = [&](const RBox& c) {
        for (auto& u : uc)  // RotatedBoundingBox equality compares the box
            if (u.box.center == c.box.center && u.box.size == c.box.size && u.box.angle == c.box.angle) return;
        uc.push_back(c);
    };
    for (auto& s : staffs) add_staff(s);
    for (auto& s : other.staffs) add_staff(s);
    for (auto& c : connections) add_conn(c);
    for (auto& c : other.connections) add_conn(c);
    return MultiStaff(us, uc);
}

static double score_brace(const RBox& symbol, const Staff& upper, const Staff& lower, const Staff* above,
                          const Staff* below) {
    double unit = median({upper.average_unit_size, lower.average_unit_size});
    double x_thr = 5 * unit;                        // grandstaff_x_distance_threshold_factor
    double y_thr = 0.5 * symbol.size().height;      // grandstaff_y_overlap_threshold_factor
    double smin = symbol.center().y - symbol.size().height / 2, smax = symbol.center().y + symbol.size().height / 2;
    if (above && smin < (above->max_y + upper.min_y) / 2) return 0;
    if (below && smax > (lower.max_y + below->min_y) / 2) return 0;
    double sx = symbol.center().x;
    double xd = std::min(std::abs(upper.min_x - sx), std::abs(lower.min_x - sx));
    double yo = std::min(smax, lower.max_y) - std::max(smin, upper.min_y);
    if (!(xd < x_thr && yo > y_thr && yo > xd)) return 0;
    double uni = std::max(smax, lower.max_y) - std::min(smin, upper.min_y);
    double iou = uni > 0 ? yo / uni : 0.0;
    return iou - xd / x_thr;
}

MultiStaff MultiStaff::create_grandstaffs(const std::vector<RBox>& brace_dot) const {
    if (staffs.size() < 2) return *this;
    struct Pair { int i; double score; };
    std::vector<Pair> scores;
    for (int i = 0; i + 1 < int(staffs.size()); i++) {
        const Staff* above = i > 0 ? staffs[i - 1].get() : nullptr;
        const Staff* below = i + 2 < int(staffs.size()) ? staffs[i + 2].get() : nullptr;
        if (brace_dot.empty()) throw std::runtime_error("max() arg is an empty sequence");
        // Hum Along: a grand staff keeps only where both staffs run (Staff::merge), so a scrap
        // paired with a whole staff cuts it down to the scrap. On 369 the stacked verse numbers
        // left of line 1 read as a scrap of staff and took the bass staff with them.
        double wa = staffs[i]->max_x - staffs[i]->min_x, wb = staffs[i + 1]->max_x - staffs[i + 1]->min_x;
        if (std::min(wa, wb) < 0.5 * std::max(wa, wb)) continue;
        // A grand staff's two staffs start together, at its brace. On 646 (second songbook) the
        // back page's staff showing through under line 1's treble started halfway across, and
        // the pair cut the treble down to its right half, too short to keep (Dec 7 2026). Not
        // where the longer staff runs off the photo's left edge: that is the hymn's staff run
        // together with the facing page's, and cutting it to its partner's start is right (the
        // Dec 7 phone close-ups).
        const Staff& wide = wa >= wb ? *staffs[i] : *staffs[i + 1];
        const Staff& narrow = wa >= wb ? *staffs[i + 1] : *staffs[i];
        if (wide.min_x > 2 * wide.average_unit_size && narrow.min_x - wide.min_x > 0.2 * std::max(wa, wb)) continue;
        double best = -1e300;
        for (auto& s : brace_dot) best = std::max(best, score_brace(s, *staffs[i], *staffs[i + 1], above, below));
        if (best > 0) scores.push_back({i, best});
    }
    std::stable_sort(scores.begin(), scores.end(), [](auto& a, auto& b) { return a.score > b.score; });
    std::vector<int> pairs;
    std::set<int> used;
    for (auto& p : scores) {
        if (used.count(p.i) || used.count(p.i + 1)) continue;
        pairs.push_back(p.i);
        used.insert(p.i);
        used.insert(p.i + 1);
    }
    if (pairs.empty()) return *this;
    std::vector<StaffPtr> merged;
    for (int i = 0; i < int(staffs.size());) {
        bool in_pair = false;
        for (int p : pairs) if (i == p || i == p + 1) in_pair = true;
        if (in_pair) {
            merged.push_back(std::make_shared<Staff>(staffs[i]->merge(*staffs[i + 1])));
            i += 2;
        } else {
            merged.push_back(staffs[i]);
            i += 1;
        }
    }
    return MultiStaff(merged, connections);
}

std::vector<MultiStaff> MultiStaff::break_apart() const {
    std::vector<MultiStaff> out;
    for (auto& s : staffs) out.push_back(MultiStaff({s}, {}));
    return out;
}

std::vector<bool> layout_of(const MultiStaff& row) {
    std::vector<bool> l;
    for (auto& s : row.staffs) l.push_back(s->is_grandstaff);
    return l;
}

}  // namespace homr
