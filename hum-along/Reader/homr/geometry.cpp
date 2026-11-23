// Port of homr's bounding_boxes.py. See geometry.hpp.
#include "geometry.hpp"
#include <cmath>
#include <numeric>

namespace homr {

static int g_uid = 0;
int next_uid() { return ++g_uid; }

static std::vector<cv::Point> box_points_int(const cv::RotatedRect& r) {
    cv::Point2f p[4];
    r.points(p);  // same order as cv2.boxPoints
    std::vector<cv::Point> out(4);
    for (int i = 0; i < 4; i++) out[i] = cv::Point(int(p[i].x), int(p[i].y));  // astype(int64) truncates
    return out;
}

std::vector<cv::Point> AxisBox::polygon() const {
    return box_points_int(cv::RotatedRect(center(), size(), 0));
}

static void set_edges(RBox& b) {
    cv::Point2f h(b.box.size.width / 2, b.box.size.height / 2), c = b.box.center;
    b.top_left = c - h;
    b.bottom_left = c + cv::Point2f(-h.x, h.y);
    b.top_right = c + cv::Point2f(h.x, -h.y);
    b.bottom_right = c + h;
}

static cv::RotatedRect normalise(const cv::RotatedRect& r) {
    float a = r.angle;
    cv::Size2f s = r.size;
    if (a > 135) a -= 180;
    else if (a < -135) a += 180;
    else if (a > 45) { a -= 90; s = {r.size.height, r.size.width}; }
    else if (a < -45) { a += 90; s = {r.size.height, r.size.width}; }
    return cv::RotatedRect(r.center, s, a);
}

RBox RBox::rotated(const cv::RotatedRect& r, const Contour& c, int debug_id) {
    RBox b;
    b.kind = Rotated;
    b.box = normalise(r);
    b.contours = c;
    b.polygon = box_points_int(r);  // Python: boxPoints of the box as given
    b.debug_id = debug_id;
    b.uid = next_uid();
    set_edges(b);
    return b;
}

RBox RBox::ellipse(const cv::RotatedRect& r, const Contour& c, int debug_id) {
    RBox b;
    b.kind = Ellipse;
    b.box = normalise(r);
    b.contours = c;
    cv::ellipse2Poly(cv::Point(int(r.center.x), int(r.center.y)),
                     cv::Size(int(r.size.width / 2), int(r.size.height / 2)), int(r.angle), 0, 360, 1,
                     b.polygon);
    b.debug_id = debug_id;
    b.uid = next_uid();
    set_edges(b);
    return b;
}

bool do_polygons_overlap(const std::vector<cv::Point>& p1, const std::vector<cv::Point>& p2) {
    std::vector<cv::Point2f> a(p1.begin(), p1.end()), b(p2.begin(), p2.end()), out;
    if (a.size() >= 3 && b.size() >= 3) {
        float area = cv::intersectConvexConvex(a, b, out);
        if (area > 0) return true;
    }
    for (auto& p : p1)
        if (cv::pointPolygonTest(p2, cv::Point2f(float(p.x), float(p.y)), false) >= 0) return true;
    for (auto& p : p2)
        if (cv::pointPolygonTest(p1, cv::Point2f(float(p.x), float(p.y)), false) >= 0) return true;
    return false;
}

bool RBox::can_possibly_touch(cv::Point2f c2, cv::Size2f s2) const {
    double m1 = std::max(box.size.width, box.size.height), m2 = std::max(s2.width, s2.height);
    double d = std::hypot(box.center.x - c2.x, box.center.y - c2.y);
    return !(d > m1 + m2);
}

bool RBox::is_overlapping(const RBox& o) const {
    if (!can_possibly_touch(o.box.center, o.box.size)) return false;
    return do_polygons_overlap(polygon, o.polygon);
}

bool RBox::is_overlapping(const AxisBox& o) const {
    if (!can_possibly_touch(o.center(), o.size())) return false;
    return do_polygons_overlap(polygon, o.polygon());
}

bool RBox::is_intersecting(const RBox& o) const {
    if (!can_possibly_touch(o.box.center, o.box.size)) return false;
    std::vector<cv::Point2f> pts;
    return cv::rotatedRectangleIntersection(box, o.box, pts) != cv::INTERSECT_NONE;
}

static RBox same_kind(const RBox& b, const cv::RotatedRect& r) {
    return b.kind == RBox::Ellipse ? RBox::ellipse(r, b.contours, b.debug_id)
                                   : RBox::rotated(r, b.contours, b.debug_id);
}

RBox RBox::ensure_min_dimension(float w, float h) const {
    return RBox::rotated({box.center, {std::max(box.size.width, w), std::max(box.size.height, h)}, box.angle},
                         contours, debug_id);
}

RBox RBox::make_box_thicker(float t) const {
    if (kind == Rotated && t <= 0) return *this;
    return same_kind(*this, {box.center, {box.size.width + t, box.size.height + t}, box.angle});
}

RBox RBox::move_to_x_horizontal_by(float dx) const {
    return RBox::rotated({{box.center.x + dx, box.center.y}, box.size, box.angle}, contours, debug_id);
}

RBox RBox::make_box_taller(float t) const {  // both kinds return a RotatedBoundingBox
    return RBox::rotated({box.center, {box.size.width, box.size.height + t}, box.angle}, contours, debug_id);
}

RBox RBox::make_box_taller_keep_center(float t) const {
    return RBox::rotated({{box.center.x, box.center.y - float(int(t) / 2)}, {box.size.width, box.size.height + t},
                          box.angle},
                         contours, debug_id);
}

double RBox::get_center_extrapolated(double x) const {
    return (x - box.center.x) * std::tan(box.angle / 180.0 * M_PI) + box.center.y;
}

bool RBox::is_overlapping_extrapolated(const RBox& other, double unit_size) const {
    const RBox *left = this, *right = &other;
    if (box.center.x > other.box.center.x) std::swap(left, right);
    double center_x = (left->box.center.x + right->box.center.x) * 0.5;
    double tolerance = unit_size / 3, max_gap = 5 * unit_size;
    if (center_x - left->box.center.x - std::floor(left->box.size.width / 2) > max_gap ||
        right->box.center.x - center_x - std::floor(right->box.size.width / 2) > max_gap)
        return false;
    double la = std::tan(left->box.angle * M_PI / 180.0), ra = std::tan(right->box.angle * M_PI / 180.0);
    double ly = (center_x - left->box.center.x) * la + left->box.center.y;
    double ry = (center_x - right->box.center.x) * ra + right->box.center.y;
    return std::abs(ly - ry) <= tolerance;
}

AxisBox RBox::to_bounding_box() const {
    return {int(top_left.x), int(top_left.y), int(bottom_right.x), int(bottom_right.y)};
}

static bool valid_size(const cv::RotatedRect& r) {
    return !std::isnan(r.size.width) && !std::isnan(r.size.height) && r.size.width > 0 && r.size.height > 0;
}

static std::vector<RBox> whole_group(const std::vector<std::vector<RBox>>& groups, bool ellipse) {
    std::vector<RBox> out;
    for (auto& g : groups) {
        Contour all;
        for (auto& b : g) all.insert(all.end(), b.contours.begin(), b.contours.end());
        cv::RotatedRect r = cv::minAreaRect(all);
        out.push_back(ellipse ? RBox::ellipse(r, all) : RBox::rotated(r, all));
    }
    return out;
}

static std::vector<Contour> find_contours_tree(const cv::Mat& img) {
    std::vector<Contour> contours;
    std::vector<cv::Vec4i> hierarchy;
    cv::Mat copy = img.clone();
    cv::findContours(copy, contours, hierarchy, cv::RETR_TREE, cv::CHAIN_APPROX_SIMPLE);
    return contours;
}

std::vector<RBox> create_rotated_bounding_boxes(const cv::Mat& img, bool skip_merging, cv::Size2f min_size,
                                                cv::Size2f max_size, float thicken) {
    auto contours = find_contours_tree(img);
    std::vector<RBox> boxes;
    for (size_t i = 0; i < contours.size(); i++) {
        cv::RotatedRect fit = cv::minAreaRect(contours[i]);
        if (!valid_size(fit)) continue;
        RBox b = RBox::rotated(fit, contours[i], int(i));
        if (min_size.width >= 0 && (b.box.size.width < min_size.width || b.box.size.height < min_size.height)) continue;
        if (max_size.width >= 0 || max_size.height >= 0) {
            if (max_size.width > 0 && b.box.size.width > max_size.width) continue;
            if (max_size.height > 0 && b.box.size.height > max_size.height) continue;
        }
        boxes.push_back(b);
    }
    if (skip_merging) return boxes;
    if (thicken >= 0)
        for (auto& b : boxes) b = b.make_box_thicker(thicken);
    return whole_group(merge_overlaying_bounding_boxes(boxes), false);
}

RBox create_rotated_bounding_box(const Contour& c, int debug_id) {
    return RBox::rotated(cv::minAreaRect(c), c, debug_id);
}

std::vector<RBox> create_bounding_ellipses(const cv::Mat& img, bool skip_merging, cv::Size2f min_size,
                                           cv::Size2f max_size) {
    auto contours = find_contours_tree(img);
    std::vector<RBox> boxes;
    for (size_t i = 0; i < contours.size(); i++) {
        if (contours[i].size() < 5) continue;
        cv::RotatedRect fit = cv::fitEllipse(contours[i]);
        if (!valid_size(fit)) continue;
        RBox b = RBox::ellipse(fit, contours[i], int(i));
        if (min_size.width >= 0 && (b.box.size.width < min_size.width || b.box.size.height < min_size.height)) continue;
        if (max_size.width >= 0 && (b.box.size.width > max_size.width || b.box.size.height > max_size.height)) continue;
        boxes.push_back(b);
    }
    if (skip_merging) return boxes;
    return whole_group(merge_overlaying_bounding_boxes(boxes), true);
}

namespace {
struct UnionFind {
    std::vector<int> parent, rank;
    explicit UnionFind(int n) : parent(n), rank(n, 0) { std::iota(parent.begin(), parent.end(), 0); }
    int find(int x) { return parent[x] == x ? x : parent[x] = find(parent[x]); }
    void unite(int x, int y) {
        int a = find(x), b = find(y);
        if (a == b) return;
        if (rank[a] > rank[b]) parent[b] = a;
        else if (rank[a] < rank[b]) parent[a] = b;
        else { parent[b] = a; rank[a]++; }
    }
};
}  // namespace

std::vector<std::vector<RBox>> merge_overlaying_bounding_boxes(const std::vector<RBox>& boxes) {
    int n = int(boxes.size());
    UnionFind uf(n);
    for (int i = 0; i < n; i++)
        for (int j = i + 1; j < n; j++)
            if (boxes[i].is_overlapping(boxes[j])) uf.unite(i, j);
    // Python dict keeps insertion order of the roots as first met.
    std::vector<int> order;
    std::vector<std::vector<RBox>> by_root(n);
    for (int i = 0; i < n; i++) {
        int r = uf.find(i);
        if (by_root[r].empty()) order.push_back(r);
        by_root[r].push_back(boxes[i]);
    }
    std::vector<std::vector<RBox>> out;
    for (int r : order) out.push_back(by_root[r]);
    return out;
}

}  // namespace homr
