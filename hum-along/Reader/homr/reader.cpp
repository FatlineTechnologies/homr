// See reader.hpp. Follows homr's main.py: load_and_preprocess_predictions, detect_staffs_in_image,
// repair_systems (with the hymn rule) and parse_staffs up to the transformer.
#include "reader.hpp"
#include "staff_detection.hpp"
#include "staff_image.hpp"
#include "systems.hpp"
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <array>
#include <chrono>
#include <sstream>

namespace homr {

namespace {

/// The staff's lines at x: between the grid points on either side of it, straight across
/// (the nearest point, if x lies past the grid or the two have a different number of lines).
/// The grid can have a gap: on a 387 phone scan none from the time signature through the
/// first chord, 113 px from the nearest point, and on the tilted staff both of the chord's
/// heads came out a step high (Dec 7 2026).
StaffPoint point_at(const Staff& staff, double x) {
    const StaffPoint* best = &staff.grid.front();
    const StaffPoint *left = nullptr, *right = nullptr;
    for (auto& p : staff.grid) {
        if (std::abs(p.x - x) < std::abs(best->x - x)) best = &p;
        if (p.x <= x && (!left || p.x > left->x)) left = &p;
        if (p.x >= x && (!right || p.x < right->x)) right = &p;
    }
    if (!left || !right || left == right || left->y.size() != right->y.size()) return *best;
    double t = (x - left->x) / (right->x - left->x);
    std::vector<double> y;
    for (size_t i = 0; i < left->y.size(); i++) y.push_back(left->y[i] + (right->y[i] - left->y[i]) * t);
    return StaffPoint(x, y, left->angle + (right->angle - left->angle) * t);
}

/// The 32 × 32 picture of a notehead the shape classifier reads: 1.6 staff spaces square
/// around it, INTER_AREA. Empty if that runs off the page.
std::vector<uint8_t> shape_crop(const cv::Mat& gray, double x, double y, double unit) {
    double r = 0.8 * unit;
    int x0 = int(py_round(x - r)), y0 = int(py_round(y - r)), x1 = int(py_round(x + r)), y1 = int(py_round(y + r));
    if (x0 < 0 || y0 < 0 || x1 > gray.cols || y1 > gray.rows || x1 - x0 < 4 || y1 - y0 < 4) return {};
    cv::Mat small;
    cv::resize(gray(cv::Rect(x0, y0, x1 - x0, y1 - y0)), small, {32, 32}, 0, 0, cv::INTER_AREA);
    return std::vector<uint8_t>(small.begin<uint8_t>(), small.end<uint8_t>());
}

/// Hum Along's notehead finder for the shape check. homr's segnet was trained on round
/// noteheads and misses most of the shape notes' triangles and flags, so this looks at the ink
/// instead: around the staff, take out the staff lines (long horizontal runs, and the lines the
/// staff's grid traces) and stems (long vertical runs), bridge the cuts that leaves, fill hollow
/// heads, and keep the blobs a notehead's size (two heads close together in a chord make one
/// tall blob: split it).
///
/// `classes`: segnet's map; `round_page`: a copy of the page, on which each head found is drawn
/// again as a round one (filled or hollow, as it is). Not what segnet calls a clef, sharp or flat,
/// nor what has neither a stem nor a hollow middle.
std::vector<StaffNotehead> find_noteheads(const Staff& staff, const cv::Mat& gray, const cv::Mat& classes, cv::Mat& round_page) {
    std::vector<StaffNotehead> out;
    if (staff.grid.empty()) return out;
    std::vector<double> units;
    double min_x = 1e300, max_x = -1e300, min_y = 1e300, max_y = -1e300;
    for (auto& p : staff.grid) {
        if (p.y.size() < 5) continue;
        units.push_back((p.y[4] - p.y[0]) / 4);
        min_x = std::min(min_x, p.x), max_x = std::max(max_x, p.x);
        for (double v : p.y) min_y = std::min(min_y, v), max_y = std::max(max_y, v);
    }
    if (units.empty()) return out;
    std::nth_element(units.begin(), units.begin() + units.size() / 2, units.end());
    double u = units.size() % 2 ? units[units.size() / 2]
                                : (*std::max_element(units.begin(), units.begin() + units.size() / 2) + units[units.size() / 2]) / 2;
    int x0 = std::max(0, int(min_x - u)), y0 = std::max(0, int(min_y - 4 * u));
    int x1 = std::min(gray.cols, int(max_x + u)), y1 = std::min(gray.rows, int(max_y + 4 * u));
    if (x1 - x0 < 8 || y1 - y0 < 8) return out;
    cv::Mat roi = gray(cv::Rect(x0, y0, x1 - x0, y1 - y0)), bw, hl, vl, rest;
    cv::adaptiveThreshold(roi, bw, 255, cv::ADAPTIVE_THRESH_MEAN_C, cv::THRESH_BINARY_INV, int(u * 2) | 1, 15);
    cv::morphologyEx(bw, hl, cv::MORPH_OPEN, cv::getStructuringElement(cv::MORPH_RECT, {int(2.5 * u), 1}));
    cv::morphologyEx(bw, vl, cv::MORPH_OPEN, cv::getStructuringElement(cv::MORPH_RECT, {1, int(2.5 * u)}));
    // Where the page curls (the old book's left edges, Dec 8 2026) the lines bend too much for a
    // straight run, stay in, and tie clef, time signature, the first chord and the barline into
    // one blob too big for a head (425's pickup, 472's first note): take out the lines along the
    // grid too.
    cv::Mat gl = cv::Mat::zeros(bw.size(), CV_8U);
    int half = std::max(1, int(std::lround(u * 0.12)));
    for (int x = x0; x < x1; x++)
        for (double ly : point_at(staff, x).y) {
            int a = std::max(0, int(std::lround(ly)) - half - y0), b = std::min(gl.rows, int(std::lround(ly)) + half + 1 - y0);
            if (a < b) gl(cv::Range(a, b), cv::Range(x - x0, x - x0 + 1)) = 255;
        }
    hl |= bw & gl;
    // Hollow heads drawn with a thin outline (sheet music from a computer, Dec 22 2026: nearly
    // every half and whole note went unfound): taking the lines out opens the outline, and there
    // is nothing left to fill. So fill them first: the small white areas shut in by ink, at least
    // 3 in 10 of whose edge is a head's outline. One shut in by staff lines, stems and barlines
    // alone is just the space between them.
    cv::Mat outline, whites, wstats, wcent, solid = bw.clone(), shut = cv::Mat::zeros(bw.size(), CV_8U);
    cv::bitwise_and(bw, ~(hl | vl), outline);
    // For the last way of looking below: long level ink off the staff lines is an outline too (the feet
    // of two whole-note triangles side by side make one line, 108's G), and white around a dot is no head's.
    cv::Mat near_lines, edges;
    cv::dilate(gl, near_lines, cv::getStructuringElement(cv::MORPH_RECT, {1, int(u * 0.4) | 1}));
    edges = outline | (hl & ~near_lines & ~vl);
    int nw = cv::connectedComponentsWithStats(~bw, whites, wstats, wcent, 4);
    for (int i = 1; i < nw; i++) {
        int wx = wstats.at<int>(i, cv::CC_STAT_LEFT), wy = wstats.at<int>(i, cv::CC_STAT_TOP);
        int ww = wstats.at<int>(i, cv::CC_STAT_WIDTH), wh = wstats.at<int>(i, cv::CC_STAT_HEIGHT);
        if (ww < 0.2 * u || ww > 1.7 * u || wh > 1.3 * u || wstats.at<int>(i, cv::CC_STAT_AREA) < 0.03 * u * u) continue;
        if (wx == 0 || wy == 0 || wx + ww >= bw.cols || wy + wh >= bw.rows) continue;
        cv::Rect around(wx - 1, wy - 1, ww + 2, wh + 2);
        cv::Mat white = whites(around) == i, ring;
        cv::dilate(white, ring, cv::getStructuringElement(cv::MORPH_RECT, {3, 3}));
        ring &= ~white;
        cv::Mat drawn = ring & outline(around);
        if (cv::countNonZero(drawn) >= 0.3 * cv::countNonZero(ring)) solid(around).setTo(255, white);
        if (cv::countNonZero(ring & edges(around)) < 0.3 * cv::countNonZero(ring)) continue;
        std::vector<std::vector<cv::Point>> rims;
        std::vector<cv::Vec4i> tree;
        cv::findContours(white, rims, tree, cv::RETR_CCOMP, cv::CHAIN_APPROX_SIMPLE);
        bool dot = false;
        for (size_t k = 0; k < rims.size(); k++) dot |= tree[k][3] >= 0 && cv::contourArea(rims[k]) > 0.03 * u * u;
        if (!dot) shut(around).setTo(255, white);
    }
    // Blobs a notehead could be, twice over: of the ink as it is, then with the hollow heads
    // filled, for the heads the first way misses. Filling alone lost some it finds (243's crossed
    // pairs of hollow heads, Dec 22 2026).
    cv::Mat filled, labels[4], stats[4], centroids;
    int n[4];
    std::vector<int> order;   // the last way's blobs, by size
    std::vector<bool> twin;  // one of two alike side by side: soprano and alto on one whole note
    for (int pass : {0, 1}) {
        cv::bitwise_and(pass ? solid : bw, ~(hl | vl), rest);
        // Taking out the staff lines cuts a notehead that sits on one in two (544's tenor triangle
        // on the bass staff's top line): put back line pixels with ink just above and below.
        cv::Mat back;
        cv::morphologyEx(rest, back, cv::MORPH_CLOSE, cv::getStructuringElement(cv::MORPH_RECT, {1, int(u * 0.5) | 1}));
        rest |= back & hl;
        int g = std::max(3, int(u * 0.25)) | 1;
        cv::morphologyEx(rest, rest, cv::MORPH_CLOSE, cv::getStructuringElement(cv::MORPH_RECT, {1, g}));
        cv::morphologyEx(rest, rest, cv::MORPH_CLOSE, cv::getStructuringElement(cv::MORPH_RECT, {g, 1}));
        std::vector<std::vector<cv::Point>> contours;
        cv::findContours(rest, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
        filled = cv::Mat::zeros(rest.size(), CV_8U);
        cv::drawContours(filled, contours, -1, cv::Scalar(255), cv::FILLED);
        int t = std::max(3, int(u * 0.2)) | 1;
        cv::morphologyEx(filled, filled, cv::MORPH_OPEN, cv::getStructuringElement(cv::MORPH_ELLIPSE, {t, t}));
        n[pass] = cv::connectedComponentsWithStats(filled, labels[pass], stats[pass], centroids);
    }
    // And a third time, from the white shut in alone, for a hollow head both ways miss: a tilted stem
    // stays in and ties it to the lines, or a dot or the head under it joins its blob. Mostly the held
    // DO triangle at a line's end, over the alto's round head, and the melody came out as the alto
    // (1928, 1942, 1951, Dec 26 2026). White cut in two by a staff line is one head's.
    {
        cv::Mat inside = solid & ~bw;
        cv::morphologyEx(inside, inside, cv::MORPH_CLOSE, cv::getStructuringElement(cv::MORPH_RECT, {1, int(u * 0.3) | 1}));
        cv::dilate(inside, inside, cv::getStructuringElement(cv::MORPH_ELLIPSE, {int(u * 0.25) | 1, int(u * 0.25) | 1}));
        n[2] = cv::connectedComponentsWithStats(inside, labels[2], stats[2], centroids);
        // And each white area on its own, joined only across a staff line: in a crowded place that
        // spreading joins a triangle's white to the gaps beside it, through its thin outline (236's and
        // 112's last held note, Dec 27 2026).
        inside = shut;
        cv::Mat over;
        cv::morphologyEx(inside, over, cv::MORPH_CLOSE, cv::getStructuringElement(cv::MORPH_RECT, {1, int(u * 0.3) | 1}));
        inside |= over & gl;
        n[3] = cv::connectedComponentsWithStats(inside, labels[3], stats[3], centroids, 4);
        // With an outline's edge around it, as the others are.
        int rim = std::max(1, int(std::lround(u * 0.12)));
        twin.assign(size_t(n[3]), false);
        for (int i = 1; i < n[3]; i++) {
            int *q = stats[3].ptr<int>(i), l = std::max(0, q[0] - rim), t = std::max(0, q[1] - rim);
            int e = std::min(bw.cols, q[0] + q[2] + rim), f = std::min(bw.rows, q[1] + q[3] + rim);
            q[0] = l, q[1] = t, q[2] = e - l, q[3] = f - t;
            order.push_back(i);
        }
        // The largest first: a head before the gap between its slope and its stem.
        auto size = [&](int i, int k) { return double(stats[3].at<int>(i, k)); };
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return size(a, cv::CC_STAT_AREA) > size(b, cv::CC_STAT_AREA); });
        for (int a : order) for (int b : order) {
            if (a == b || size(a, 2) < 0.7 * u || size(b, 2) < 0.7 * u) continue;
            double across = std::abs(size(a, 0) + size(a, 2) / 2 - size(b, 0) - size(b, 2) / 2);
            if (across > 0.9 * u && across < 1.8 * u && std::abs(size(a, 1) - size(b, 1)) < 0.25 * u && std::abs(size(a, 3) - size(b, 3)) < 0.25 * u) twin[size_t(a)] = true;
        }
    }
    // For the rhythm check: dots are the small round blobs left with the lines and stems out.
    cv::Mat specks, slabels, sstats, scentroids;
    cv::bitwise_and(bw, ~(hl | vl), specks);
    int ns = cv::connectedComponentsWithStats(specks, slabels, sstats, scentroids);
    auto ink = [&](int x, int y) { return x >= 0 && y >= 0 && x < bw.cols && y < bw.rows && bw.at<uint8_t>(y, x); };
    // Stems are followed on a lighter threshold (thin, faint stems break up on `bw`).
    cv::Mat soft;
    cv::adaptiveThreshold(roi, soft, 255, cv::ADAPTIVE_THRESH_MEAN_C, cv::THRESH_BINARY_INV, int(u * 2) | 1, 8);
    auto soft_ink = [&](int x, int y) { return x >= 0 && y >= 0 && x < soft.cols && y < soft.rows && soft.at<uint8_t>(y, x); };
    // The ink up (dir -1) or down (1) a column from row cy, a pixel either side, over gaps of
    // up to 0.15 spaces: the last row with ink.
    auto trace = [&](int sx, double cy, int dir) {
        int y = int(cy), gap = 0, last = y;
        while (y >= 0 && y < soft.rows && gap <= int(0.15 * u)) {
            if (soft_ink(sx, y) || soft_ink(sx - 1, y) || soft_ink(sx + 1, y)) gap = 0, last = y;
            else gap++;
            y += dir;
        }
        return last;
    };
    // The column in [xa, xb] with the longest such run through row cy (at least 2.5 spaces), or -1.
    auto stem_col = [&](int xa, int xb, double cy) {
        int best = 0, sx = -1;
        for (int x = std::max(0, xa); x <= std::min(soft.cols - 1, xb); x++) {
            int len = trace(x, cy, 1) - trace(x, cy, -1);
            if (len > best) best = len, sx = x;
        }
        return best >= 2.5 * u ? sx : -1;
    };
    // The stem's edges at row y (ink either side of sx, up to 0.4 spaces).
    auto stem_edges = [&](int sx, double y, int& l, int& r) {
        l = r = sx;
        while (ink(l - 1, int(y)) && sx - l < 0.4 * u) l--;
        while (ink(r + 1, int(y)) && r - sx < 0.4 * u) r++;
    };
    // Flags or beams across a column beside the stem, near its far end. The staff lines come out
    // (put back where ink runs on above and below them: inside a beam), and rows by another
    // notehead are skipped (a stem shared down through a second head). A run 0.28 to 0.85
    // spaces thick is a flag or beam, up to 1.5 two (a line put back between two beams); longer
    // is something else (a barline beside it).
    cv::Mat lines_out, beams_back, clean;
    cv::bitwise_and(bw, ~gl, lines_out);
    cv::morphologyEx(lines_out, beams_back, cv::MORPH_CLOSE, cv::getStructuringElement(cv::MORPH_RECT, {1, int(u * 0.35) | 1}));
    clean = lines_out | (beams_back & gl);
    auto clean_ink = [&](int x, int y) { return x >= 0 && y >= 0 && x < clean.cols && y < clean.rows && clean.at<uint8_t>(y, x); };
    std::vector<cv::Point2d> centres_roi;  // every head found, filled in below
    std::vector<std::array<double, 3>> geo;  // per head in `out`: its centre row, left and right, roi
    struct Blob { int pass, label; double top, bottom, line_y; };  // its blob, its rows of it, and its line's or space's row, roi
    std::vector<Blob> blobs;
    size_t sure = SIZE_MAX;  // the heads found from their ink; those after are from their white alone
    auto near_head = [&](double x, double y) {
        for (size_t k = 0; k < std::min(sure, centres_roi.size()); k++) {
            auto& c = centres_roi[k];
            if (std::abs(c.x - x) < 0.8 * u && std::abs(c.y - y) < 0.6 * u) return true;
        }
        return false;
    };
    // sl, sr: the stem's edges; end: its far end's row; head_edge: where the head's rows begin;
    // dir: -1 for a stem up, 1 down. Most runs down a column 0.25 or 0.4 spaces out from either
    // edge, from just past the end to 2 spaces in (columns with a longer run left out); at most 2.
    auto flag_count = [&](int sl, int sr, double end, double head_edge, int dir) {
        int best = 0;
        for (double off : {0.25, 0.4}) {
            for (int side : {-1, 1}) {
                int x = int((side > 0 ? sr : sl) + side * off * u), runs = 0, len = 0;
                auto close_run = [&] {
                    if (len >= 0.28 * u && len <= 0.85 * u) runs += 1;
                    else if (len > 0.85 * u && len <= 1.5 * u) runs += 2;
                    else if (len > 1.5 * u) runs += 10;
                    len = 0;
                };
                double from = end + dir * 0.3 * u;
                double to = dir < 0 ? std::min(end + 2.0 * u, head_edge) : std::max(end - 2.0 * u, head_edge);
                for (double y = from; dir < 0 ? y <= to : y >= to; y -= dir) {
                    if (!near_head(x, y) && clean_ink(x, int(y))) len++;
                    else close_run();
                }
                close_run();
                if (runs < 10) best = std::max(best, runs);
            }
        }
        return std::min(best, 2);
    };
    // A flag drawn as a thin curve beside the stem (the dec9 book's eighths, up and down): a
    // column beside the stem runs down it for two spaces or more, so flag_count takes it for a
    // barline. Flags hang right and leave the stem near its end: ink joined to the stem's right
    // side, 0.3 spaces wide, within 1.5 spaces of the end (the stem runs on past a curled flag's
    // foot), then, row by row toward the head, ink 0.25 to 1 space right of the stem on 0.6
    // spaces of rows (the curve bows away from the stem; nearer is the stem's own wobble). A
    // barline beside a stem doesn't join it at the end; rows by another notehead are skipped.
    auto hugging_flag = [&](int sr, double end, double head_edge, int dir) {
        bool joined = false;
        for (double y = end; std::abs(y - end) <= 1.5 * u && !joined; y -= dir) {
            int x = sr + 1;
            while (clean_ink(x, int(y)) && x - sr < u) x++;
            joined = x - sr >= 0.3 * u;
        }
        double rows = 0;
        double to = dir < 0 ? std::min(end + 3.0 * u, head_edge) : std::max(end - 3.0 * u, head_edge);
        for (double y = end; dir < 0 ? y <= to : y >= to; y -= dir) {
            if (near_head(sr + 0.4 * u, y)) continue;
            for (int x = sr + int(0.25 * u); x - sr <= 1.0 * u; x++)
                if (clean_ink(x, int(y))) { rows += 1; break; }
        }
        return joined && rows >= 0.6 * u ? 1 : 0;
    };
    size_t found = 0;
    for (int pass : {0, 1, 2, 3}) for (int turn = 1; turn < n[pass]; turn++) {
        const int i = pass == 3 ? order[size_t(turn - 1)] : turn;
        const bool pair = pass == 3 && twin[size_t(i)];
        if (pass >= 2 && sure == SIZE_MAX) sure = centres_roi.size();
        const cv::Mat& stats_ = stats[pass];
        double bx = stats_.at<int>(i, cv::CC_STAT_LEFT), by = stats_.at<int>(i, cv::CC_STAT_TOP);
        double w = stats_.at<int>(i, cv::CC_STAT_WIDTH), h = stats_.at<int>(i, cv::CC_STAT_HEIGHT);
        double area = stats_.at<int>(i, cv::CC_STAT_AREA);
        // Taking out a stem that runs down a head's side leaves it a little narrower (425's
        // pickup chord: 0.796 staff spaces). Two heads a third apart, joined by the line put back
        // between them, stand about 2.6 spaces tall (472's first chord, G4 over D4).
        // (The white in a triangle or a diamond is smaller than its head.)
        double least_w = pass >= 2 ? 0.55 : 0.75, least_h = pass >= 2 ? 0.45 : 0.6;
        if (w < least_w * u || w > 2.2 * u || h < least_h * u || h > 2.8 * u || area < (pass == 3 ? 0.2 : 0.35) * w * h) continue;
        double edge = std::min(h * 0.27, 0.55 * u);
        std::vector<double> centres = h <= 1.5 * u ? std::vector<double>{by + h / 2} : std::vector<double>{by + edge, by + h - edge};
        // Two heads stacked on one stem are a third or more apart (a second sits beside). If the
        // cut lands them a step apart, one is off: a triangle's thin tip comes out with the stems
        // and lines, so its blob starts low (476's pickup, a DO triangle on E flat over the alto's
        // C, read D over C). Move the one whose move best fits the blob's top and bottom.
        if (centres.size() == 2) {
            double x = x0 + bx + w / 2;
            const StaffPoint p = point_at(staff, x);
            if (p.y.size() == 5 || p.y.size() == 10) {
                auto pos_of = [&](double cy, bool& lower, StaffPoint& five) {
                    double y = y0 + cy;
                    lower = p.y.size() == 10 && y > (p.y[4] + p.y[5]) / 2;
                    five = StaffPoint(p.x, std::vector<double>(p.y.begin() + (lower ? 5 : 0), p.y.begin() + (lower ? 10 : 5)), p.angle);
                    RBox box = RBox::rotated(cv::RotatedRect(cv::Point2f(float(x), float(y)), cv::Size2f(float(w), float(u)), 0), {});
                    return five.find_position_in_unit_sizes(box);
                };
                bool l1, l2;
                StaffPoint f1 = p, f2 = p;
                int p1 = pos_of(centres[0], l1, f1), p2 = pos_of(centres[1], l2, f2);
                if (l1 == l2 && p1 - p2 == 1) {
                    double hu = f1.average_unit_size / 2;
                    auto y_of = [&](int pos) { return f1.y[4] - (pos - 1) * hu - y0; };  // roi rows
                    // The blob each choice would make: half a space above the top head's centre
                    // to half a space below the bottom one's.
                    auto miss = [&](int top, int bot) { return std::abs(y_of(top) - hu - by) + std::abs(y_of(bot) + hu - (by + h)); };
                    if (miss(p1 + 1, p2) <= miss(p1, p2 - 1)) centres[0] = y_of(p1 + 1);
                    else centres[1] = y_of(p2 - 1);
                }
            }
        }
        // Filled in: only where the plain ink gave nothing (`found` counts the first pass's heads).
        if (pass == 0) found = centres_roi.size() + centres.size();
        auto known = [&](double cy) {
            for (size_t k = 0; k < std::min(found, centres_roi.size()); k++)
                if (std::abs(centres_roi[k].x - (bx + w / 2)) < 0.8 * u && std::abs(centres_roi[k].y - cy) < 0.8 * u) return true;
            return false;
        };
        // Two hollow heads a third apart on one stem (the half note that ends many a phrase): with
        // the lines out, the plain ink can leave only the ink where they touch, taken for one head
        // in the gap between them, or one of the two, and the melody came out as the alto or the
        // note between (2018, 2024, 2058, Dec 22 2026). Filled in they are two, each with white
        // shut in: they take that one's place.
        if (pass == 1 && centres.size() == 2) {
            auto shut_in = [&](double from, double to) {
                cv::Rect r(int(bx), int(from), int(w), std::max(1, int(to - from)));
                cv::Mat mine = labels[1](r) == i;
                return cv::countNonZero(mine & solid(r) & ~bw(r)) > 0.05 * cv::countNonZero(mine);
            };
            int one = -1, near = 0;
            for (size_t k = 0; k < std::min(found, centres_roi.size()); k++) {
                double dy = centres_roi[k].y;
                if (std::abs(centres_roi[k].x - (bx + w / 2)) >= 0.8 * u || dy < by - 0.3 * u || dy > by + h + 0.3 * u) continue;
                near++, one = int(k);
            }
            if (near == 1 && shut_in(by, by + h / 2) && shut_in(by + h / 2, by + h)) {
                out.erase(out.begin() + one), geo.erase(geo.begin() + one);
                blobs.erase(blobs.begin() + one), centres_roi.erase(centres_roi.begin() + one);
                found--;
            }
        }
        if (pass == 1 && std::any_of(centres.begin(), centres.end(), known)) continue;
        // From its white alone: one head, on a stem, clear of every head found.
        if (pass >= 2) {
            double cx = bx + w / 2, cy = by + h / 2;
            if (centres.size() != 1 || w > 1.6 * u) continue;
            if (std::any_of(centres_roi.begin(), centres_roi.end(), [&](const cv::Point2d& c) {
                    return std::abs(c.x - cx) < (pair ? 0.8 : pass == 3 ? 1.5 : 1.2) * u && std::abs(c.y - cy) < 0.7 * u; })) continue;
            if (!pair && stem_col(int(bx + w - 0.35 * u), int(bx + w + 0.3 * u), cy) < 0 && stem_col(int(bx - 0.3 * u), int(bx + 0.35 * u), cy) < 0) continue;
        }
        for (double cy : centres) {
            double x = x0 + bx + w / 2, y = y0 + cy;
            const StaffPoint p = point_at(staff, x);
            if (p.y.size() != 5 && p.y.size() != 10) continue;
            bool lower = p.y.size() == 10 && y > (p.y[4] + p.y[5]) / 2;
            StaffPoint five(p.x, std::vector<double>(p.y.begin() + (lower ? 5 : 0), p.y.begin() + (lower ? 10 : 5)), p.angle);
            StaffNotehead head;
            head.page = {x, y};
            head.unit = five.average_unit_size;
            head.lower = lower;
            RBox box = RBox::rotated(cv::RotatedRect(cv::Point2f(float(x), float(y)), cv::Size2f(float(w), float(u)), 0), {});
            head.position = five.find_position_in_unit_sizes(box);
            // The picture is centred on the line or space the head sits on.
            head.crop = shape_crop(gray, x, five.y[4] - (head.position - 1) * head.unit / 2, head.unit);
            if (!head.crop.empty()) {
                out.push_back(std::move(head));
                geo.push_back({cy, double(bx), double(bx + w)});
                bool first = cy == centres.front(), last = cy == centres.back();
                double mid = by + h / 2;
                blobs.push_back({pass, i, first ? by : mid, last ? by + h : mid, five.y[4] - (out.back().position - 1) * five.average_unit_size / 2 - y0});
                centres_roi.push_back({bx + w / 2, cy});
            }
        }
    }
    // A hollow head a step off its place: a staff line taken out with the head's top edge, or a stem or
    // the head beside it left in, moves the middle of the ink (542's and 465's square over a flag, both
    // read a step low, Dec 27 2026). The white inside stays put: within 0.1 of a step of the head's
    // place for every shape but the triangle, whose white sits about 0.4 low. So where it
    // says the next line or space, that goes along as the head's `other` place, for its shape to settle:
    // on 116 pages 98 of its moves were right and 349 wrong, and the shape tells which.
    cv::Mat depth;  // how far in from the ink's edge each pixel is
    cv::distanceTransform(bw, depth, cv::DIST_L2, cv::DIST_MASK_PRECISE);
    for (int i = 1; i < n[2]; i++) {
        double wx = stats[2].at<int>(i, cv::CC_STAT_LEFT), wy = stats[2].at<int>(i, cv::CC_STAT_TOP);
        double ww = stats[2].at<int>(i, cv::CC_STAT_WIDTH), wh = stats[2].at<int>(i, cv::CC_STAT_HEIGHT);
        if (ww < 0.7 * u || ww > 1.6 * u || wh < 0.4 * u || wh > 1.2 * u) continue;
        double cx = wx + ww / 2, cy = wy + wh / 2;
        int j = -1;
        for (size_t k = 0; k < std::min(sure, out.size()); k++)
            if (std::abs(centres_roi[k].x - cx) < 0.4 * u && std::abs(centres_roi[k].y - cy) < 0.8 * u
                && (j < 0 || std::abs(centres_roi[k].y - cy) < std::abs(centres_roi[size_t(j)].y - cy))) j = int(k);
        if (j < 0) continue;
        // Not a solid round head's. (White between two filled heads on a stem gets through; their shapes
        // don't agree with the other place.)
        const Blob& b = blobs[size_t(j)];
        int top = int(std::min(b.top, wy)), foot = int(std::max(b.bottom, wy + wh));
        double thick = 0;
        cv::minMaxLoc(depth(cv::Rect(int(geo[size_t(j)][1]), top, int(geo[size_t(j)][2] - geo[size_t(j)][1]), foot - top)), nullptr, &thick);
        if (thick >= 0.4 * u) continue;
        auto& head = out[size_t(j)];
        const StaffPoint p = point_at(staff, head.page.x);
        double bottom = p.y[head.lower ? 9 : 4], half_step = (bottom - p.y[head.lower ? 5 : 0]) / 8;
        double off = 1 + (bottom - y0 - cy) / half_step - head.position;
        int by = off > 0.45 && off < 1.5 ? 1 : off < -0.6 && off > -1.5 ? -1 : 0;
        if (!by) continue;
        head.other_crop = shape_crop(gray, head.page.x, bottom - (head.position + by - 1) * head.unit / 2, head.unit);
        if (!head.other_crop.empty()) head.other = by;
    }
    // Two open heads one over the other that can't be printed so: a step apart (on one stem they are a third
    // apart or more, 2049's last MI over DO: one is off its place). Each gets the next place out as its
    // `other`, as 2 or -2: its shape and its partner's settle it. Not filled ones: on close filled chords
    // it was mostly wrong.
    auto open = [&](size_t k) {
        if (k >= sure) return true;  // found from its white
        cv::Rect r(int(geo[k][1]), int(blobs[k].top), int(geo[k][2] - geo[k][1]), std::max(1, int(blobs[k].bottom - blobs[k].top)));
        double thick = 0;
        cv::minMaxLoc(depth(r & cv::Rect(0, 0, depth.cols, depth.rows)), nullptr, &thick);
        return thick < 0.36 * u;  // (outlines that cross are thicker than one)
    };
    for (size_t j = 0; j < out.size(); j++)
        for (size_t k = 0; k < out.size(); k++) {
            if (out[j].lower != out[k].lower || std::abs(centres_roi[j].x - centres_roi[k].x) > 0.3 * u) continue;
            if (out[j].position - out[k].position != 1 || !open(j) || !open(k)) continue;  // j the upper one
            for (size_t i : {j, k}) {
                auto& head = out[i];
                int by = i == j ? 1 : -1;
                if (head.other) continue;
                const StaffPoint p = point_at(staff, head.page.x);
                head.other_crop = shape_crop(gray, head.page.x, p.y[head.lower ? 9 : 4] - (head.position + by - 1) * head.unit / 2, head.unit);
                if (!head.other_crop.empty()) head.other = 2 * by;
            }
        }
    // Each head's length from the ink (for the rhythm check), once every head is known.
    std::vector<double> reach(out.size(), 0);  // how far its stem runs past it
    for (size_t j = 0; j < out.size(); j++) {
        auto& hd = out[j];
        // Its stem: up from its right side or down from its left, at least 2.5 spaces long
        // (through the chord's other heads) and a space past this one; the longer way past it.
        double rcy = geo[j][0], left = geo[j][1], right = geo[j][2];
        double best_ext = 0, tip = rcy;
        int sx = -1;
        int up_x = stem_col(int(right - 0.35 * u), int(right + 0.2 * u), rcy);
        if (up_x >= 0) {
            double top = trace(up_x, rcy, -1), bot = trace(up_x, rcy, 1);
            if (bot - top >= 2.5 * u && rcy - top >= 1.0 * u) best_ext = rcy - top, tip = top, sx = up_x, hd.stem = 1;
        }
        int down_x = stem_col(int(left - 0.2 * u), int(left + 0.35 * u), rcy);
        if (down_x >= 0) {
            double top = trace(down_x, rcy, -1), bot = trace(down_x, rcy, 1);
            if (bot - top >= 2.5 * u && bot - rcy >= 1.0 * u && bot - rcy > best_ext) tip = bot, sx = down_x, hd.stem = -1;
        }
        reach[j] = std::abs(tip - rcy);
        // A voice under it with a stem of its own: both stems two spaces or more past the head's middle,
        // and, for one head with two, neither running on past its other side (a barline does).
        if (up_x >= 0) {
            double over = rcy - trace(up_x, rcy, -1), under = trace(up_x, rcy, 1) - rcy;
            double left_over = down_x >= 0 ? rcy - trace(down_x, rcy, -1) : 0, left_under = down_x >= 0 ? trace(down_x, rcy, 1) - rcy : 0;
            if (over >= 2.0 * u && under < 0.9 * u && left_under >= 2.0 * u && left_over < 0.9 * u && up_x - down_x > 0.7 * u) {
                // Not with another head right under it, whose stem that is.
                int on = 0, all = 0;
                for (int y = int(rcy + 0.55 * u); y <= int(rcy + 1.6 * u); y++)
                    for (int x = down_x + int(0.3 * u); x <= up_x - int(0.2 * u); x++) all++, on += clean_ink(x, y) ? 1 : 0;
                if (all == 0 || on < 0.22 * all) hd.second = 1;
            }
            else if (over >= 2.0 * u && left_under < 2.0 * u) {
                // The lower stem, its own column: it can stand a hair right of the upper one.
                double down = 0;
                for (int x = up_x - int(0.1 * u); x <= up_x + int(0.35 * u); x++) down = std::max(down, trace(x, rcy + u, 1) - rcy);
                // Ink, the staff lines' left out, where that head would be, right of the stem and half a space
                // down, and none left of the stem below this one: a third or more apart they are on one side.
                auto full = [&](double xa, double xb, double ya, double yb) {
                    int on = 0, all = 0;
                    for (int y = int(rcy + ya * u); y <= int(rcy + yb * u); y++)
                        for (int x = up_x + int(xa * u); x <= up_x + int(xb * u); x++) all++, on += clean_ink(x, y) ? 1 : 0;
                    return all > 0 ? double(on) / all : 0;
                };
                if (down >= 2.2 * u && full(0.3, 1.0, 0.2, 0.8) >= 0.35 && full(-0.9, -0.25, 0.9, 2.2) < 0.1) hd.second = 2;
            }
        }
        if (hd.stem) {
            // The stem's width where it's narrowest between head and end (a flag widens its end).
            int sl = sx, sr = sx, w = 1 << 30;
            for (double f : {0.35, 0.5, 0.65}) {
                int l, r;
                stem_edges(sx, rcy + (tip - rcy) * f, l, r);
                if (r - l < w) w = r - l, sl = l, sr = r;
            }
            double head_edge = hd.stem == 1 ? rcy - 0.8 * u : rcy + 0.8 * u;
            hd.flags = flag_count(sl, sr, tip, head_edge, hd.stem == 1 ? -1 : 1);
            if (hd.flags == 0) hd.flags = hugging_flag(sr, tip, head_edge, hd.stem == 1 ? -1 : 1);
        }
        // A dot: right of the head, in its space or (on a line) the space above.
        for (int k = 1; k < ns; k++) {
            double dx = scentroids.at<double>(k, 0), dy = scentroids.at<double>(k, 1);
            double dw = sstats.at<int>(k, cv::CC_STAT_WIDTH), dh = sstats.at<int>(k, cv::CC_STAT_HEIGHT);
            double da = sstats.at<int>(k, cv::CC_STAT_AREA);
            if (dx < right + 0.15 * u || dx > right + 1.2 * u || dy < rcy - 0.8 * u || dy > rcy + 0.35 * u) continue;
            if (dw < 0.18 * u || dh < 0.18 * u || dw > 0.6 * u || dh > 0.6 * u || da < 0.45 * dw * dh) continue;
            if (std::max(dw, dh) > 1.8 * std::min(dw, dh)) continue;
            // Not a curled flag's tail, cut off by a staff line taken out (the dec8 and dec9
            // books' eighths): a dot has at most a staff line's ink above and below it, a
            // tail's stroke runs on past it.
            double top = sstats.at<int>(k, cv::CC_STAT_TOP), bottom = top + dh - 1;
            auto stroke = [&](double from, int dir) {
                int best = 0;
                for (int x = int(dx - 0.15 * u); x <= int(dx + 0.15 * u); x++) {
                    int len = 0;
                    while (soft_ink(x, int(from + dir * (len + 1))) && len < u) len++;
                    best = std::max(best, len);
                }
                return best;
            };
            if (stroke(top, -1) > 0.45 * u || stroke(bottom, 1) > 0.45 * u) continue;
            hd.dotted = true;
            break;
        }
    }
    // The heads drawn round on `round_page`.
    struct Drawn { cv::Point2f at; float unit; bool hollow; uint8_t ink, paper; };
    std::vector<Drawn> drawn;
    cv::Mat page = round_page(cv::Rect(x0, y0, x1 - x0, y1 - y0)), kinds = classes(cv::Rect(x0, y0, x1 - x0, y1 - y0));
    // The clef and key signature end here: the last of segnet's clef-and-key ink from the left, with
    // no gap over 2.5 spaces. The time signature is within 3 more.
    double lead = 0;
    for (int x = 0; x < kinds.cols && x < lead + (lead > 0 ? 2.5 : 8) * u; x++)
        if (cv::countNonZero(kinds.col(x) == 3) > 0.3 * u) lead = x;
    // How much darker than the paper the heads are: the middle one.
    double dark = 0;
    {
        std::vector<double> all;
        for (size_t j = 0; j < std::min(sure, out.size()); j++) {
            cv::Rect r(int(geo[j][1]), int(blobs[j].top), int(geo[j][2] - geo[j][1]), std::max(1, int(blobs[j].bottom - blobs[j].top)));
            double paper = 255;
            cv::minMaxLoc(roi(r), nullptr, &paper);
            if (cv::countNonZero(bw(r))) all.push_back(paper - cv::mean(roi(r), bw(r))[0]);
        }
        if (!all.empty()) {
            std::nth_element(all.begin(), all.begin() + all.size() / 2, all.end());
            dark = all[all.size() / 2];
        }
    }
    std::vector<size_t> gone;
    for (size_t j = 0; j < out.size(); j++) {
        auto& hd = out[j];
        auto& b = blobs[j];
        double left = geo[j][1], right = geo[j][2];
        if (b.pass >= 2) {  // found from its white alone: left as printed on `round_page`
            // Not the gap between a flag and its stem, nor a clef's, a sharp's or a time signature's.
            cv::Rect r(int(left), int(b.top), int(right - left), std::max(1, int(b.bottom - b.top)));
            bool sign = cv::countNonZero(kinds(r) == 3) > 0.1 * r.area();
            // A stem up from a head below it, or one that ends within 2.2 spaces, is a flag's.
            bool flag = reach[j] < 2.2 * u;
            for (size_t k = 0; k < out.size() && !flag; k++)
                flag = hd.stem == -1 && out[k].stem == 1 && std::abs(geo[k][2] - left) < 0.4 * u && geo[k][0] > geo[j][0] && geo[k][0] - geo[j][0] < 5 * u;
            if (hd.stem == 1) hd.flags = 0;  // no hollow note has one: a head above it on the stem
            bool whole = b.pass == 3 && twin[size_t(b.label)] && hd.stem == 0;
            if (whole ? sign || left < lead + 3 * u : hd.flags > 0 || hd.stem == 0 || flag || sign || left < lead + (hd.stem == 1 && b.pass == 2 ? 0.5 : 3) * u) gone.push_back(j);
            continue;
        }
        if (hd.position < -2 || hd.position > 12 || right - left > 1.7 * u) continue;
        cv::Rect r(int(left), int(b.top), int(right - left), std::max(1, int(b.bottom - b.top)));
        cv::Mat mine = labels[b.pass](r) == b.label;
        int size = cv::countNonZero(mine), white = cv::countNonZero(mine & solid(r) & ~bw(r));
        if (size == 0 || cv::countNonZero(mine & (kinds(r) == 3)) > 0.15 * size) continue;
        // Hollow: white shut in, and nowhere thicker than an outline. White alone won't do: a black
        // diamond's or triangle's slope shuts in a corner with its stem and a staff line.
        double thick = 0;
        cv::minMaxLoc(depth(r), nullptr, &thick, nullptr, nullptr, mine);
        bool hollow = white > 0.05 * size && thick < 0.24 * u, called = cv::countNonZero(mine & (kinds(r) == 2)) > 0.3 * size;
        // No note is hollow with a flag: that's the space between a flag and its stem.
        if (hollow && hd.flags > 0) continue;
        if (!called) {  // segnet doesn't call it a notehead (it misses most triangles and flags)
            if (hd.stem == 0 && !hollow) continue;
            // A stem runs on 2.5 spaces or more past its last head. Less: a flag's foot, a rest, a time signature.
            if (hd.stem != 0 && reach[j] < 2.2 * u) continue;
            if (left < lead + 3 * u && hd.stem != 1) continue;
            // An eighth note's flag, its stem running down from the flag's left side to a head there.
            bool flag = false;
            for (size_t k = 0; k < std::min(sure, out.size()) && !flag; k++)
                flag = hd.stem == -1 && out[k].stem == 1 && std::abs(geo[k][2] - left) < 0.4 * u && geo[k][0] > geo[j][0] && geo[k][0] - geo[j][0] < 5 * u;
            if (flag) continue;
        }
        double ink = cv::mean(roi(r), bw(r))[0], paper = 255;
        cv::minMaxLoc(roi(r), nullptr, &paper);
        // As dark as the page's other heads: a screen's ripples leave faint blots on blank paper.
        if (paper - ink < 0.5 * dark) continue;
        // Ink above and below the middle of where it would go (a flag-shaped head fills a third of
        // one half). A tie or slur touching a head makes its blob taller, and its middle a step off.
        double mx = (left + right) / 2;
        auto half_full = [&](int dir) {
            int in = 0, all = 0;
            for (int dy = int(0.08 * u) + 1; dy <= int(0.38 * u); dy++)
                for (int dx = -int(0.4 * u); dx <= int(0.4 * u); dx++) {
                    int px = int(mx) + dx, py = int(std::lround(b.line_y)) + dir * dy;
                    if (px < 0 || py < 0 || px >= bw.cols || py >= bw.rows) continue;
                    all++;
                    in += solid.at<uint8_t>(py, px) && !(gl.at<uint8_t>(py, px) && !filled.at<uint8_t>(py, px));
                }
            return all > 0 && in >= 0.25 * all;
        };
        if (!half_full(-1) || !half_full(1)) continue;
        // The old head goes, its soft edge too, but not the staff lines and stem through it.
        int m = std::max(1, int(std::lround(0.08 * u)));
        cv::Rect wide(std::max(0, r.x - m), std::max(0, r.y - m), 0, 0);
        wide.width = std::min(page.cols, r.x + r.width + m) - wide.x;
        wide.height = std::min(page.rows, r.y + r.height + m) - wide.y;
        cv::Mat off = labels[b.pass](wide) == b.label;
        cv::dilate(off, off, cv::getStructuringElement(cv::MORPH_ELLIPSE, {2 * m + 1, 2 * m + 1}));
        // Two heads stacked are tall enough to pass for a stem (`vl`): only their sides can be one.
        cv::Mat keep = vl(wide).clone();
        int side = std::max(1, int(std::lround(0.2 * u))), in0 = int(left) + side - wide.x, in1 = int(right) - side - wide.x;
        if (in1 > in0) keep.colRange(std::max(0, in0), std::min(keep.cols, in1)).setTo(0);
        keep |= hl(wide);
        page(wide).setTo(paper, off & ~keep);
        drawn.push_back({cv::Point2f(float((left + right) / 2), float(b.line_y)), float(hd.unit), hollow, uint8_t(ink), uint8_t(paper)});
    }
    for (auto& d : drawn) {
        // Eight times finer than a pixel, so small heads keep their shape.
        auto at = [](cv::Point2f p) { return cv::Point(int(std::lround(p.x * 8)), int(std::lround(p.y * 8))); };
        auto axes = [&](double a, double b) { return cv::Size(int(std::lround(a * d.unit * 8)), int(std::lround(b * d.unit * 8))); };
        cv::ellipse(page, at(d.at), axes(0.68, 0.47), -22, 0, 360, cv::Scalar(d.ink), cv::FILLED, cv::LINE_AA, 3);
        if (d.hollow) cv::ellipse(page, at(d.at), axes(0.55, 0.25), -32, 0, 360, cv::Scalar(d.paper), cv::FILLED, cv::LINE_AA, 3);
    }
    roi.copyTo(page, hl);  // the staff lines run on through hollow heads
    for (auto j = gone.rbegin(); j != gone.rend(); ++j) out.erase(out.begin() + long(*j));
    // Two filled heads a step apart on either side of one line of stems, the upper voice's going up and the
    // lower one's down (the soprano's F against the alto's E flat, 1953 and 1961, Jan 1 2027): with the lower
    // one's flag closing a loop they make one blob far too big for a head, and neither was found. So look
    // for the stems, with a head left of them and one a step down on their right. Last, and not drawn on
    // `round_page`: nothing found before changes.
    cv::Mat sum;
    cv::integral(clean, sum, CV_32S);
    auto full = [&](double xa, double ya, double xb, double yb) {
        int l = std::clamp(int(std::lround(xa)), 0, clean.cols), r = std::clamp(int(std::lround(xb)), 0, clean.cols);
        int a = std::clamp(int(std::lround(ya)), 0, clean.rows), b = std::clamp(int(std::lround(yb)), 0, clean.rows);
        if (r <= l || b <= a) return 0.0;
        return (sum.at<int>(b, r) - sum.at<int>(a, r) - sum.at<int>(b, l) + sum.at<int>(a, l)) / 255.0 / ((r - l) * (b - a));
    };
    struct Two { double score, x, y, line, unit; int position; bool lower; };
    std::vector<Two> twos;
    for (int sx = int(1.5 * u); sx < clean.cols - int(1.5 * u); sx++) {
        const StaffPoint p = point_at(staff, x0 + sx);
        if (p.y.size() != 5 && p.y.size() != 10) continue;
        for (size_t five = 0; five < p.y.size(); five += 5) {
            double bottom = p.y[five + 4] - y0, step = (p.y[five + 4] - p.y[five]) / 8;
            for (int pos = 0; pos <= 10; pos++) {
                double cy = bottom - (pos - 1) * step;
                double left = full(sx - 0.95 * u, cy - 0.3 * u, sx - 0.2 * u, cy + 0.3 * u);
                if (left < 0.75) continue;
                double right = full(sx + 0.15 * u, cy + step - 0.3 * u, sx + 0.75 * u, cy + step + 0.3 * u);
                // Nothing else of a chord or a beam beside them.
                if (right < 0.5 || full(sx - 0.95 * u, cy - 1.2 * u, sx - 0.3 * u, cy - 0.75 * u) > 0.15
                    || full(sx - 0.95 * u, cy + 0.8 * u, sx - 0.3 * u, cy + 1.3 * u) > 0.15
                    || full(sx + 0.3 * u, cy - 0.9 * u, sx + 0.8 * u, cy - 0.45 * u) > 0.25) continue;
                if (cy - trace(sx, cy, -1) < 2.2 * u || trace(sx, cy, 1) - cy < 2.2 * u) continue;
                twos.push_back({left + right, double(sx), cy, p.y[five + 4], 2 * step, pos, five == 5});
            }
        }
    }
    std::stable_sort(twos.begin(), twos.end(), [](const Two& a, const Two& b) { return a.score > b.score; });
    std::vector<Two> taken;
    for (auto& t : twos) {
        if (std::any_of(taken.begin(), taken.end(), [&](const Two& o) { return std::abs(o.x - t.x) < 1.5 * u && std::abs(o.y - t.y) < 2 * u; })) continue;
        taken.push_back(t);
        for (int side : {-1, 1}) {
            StaffNotehead head;
            head.position = side < 0 ? t.position : t.position - 1;
            double line = t.line - (head.position - 1) * t.unit / 2, x = x0 + t.x + side * 0.62 * u;
            auto there = std::find_if(out.begin(), out.end(), [&](const StaffNotehead& h) {
                return h.lower == t.lower && h.position == head.position && std::abs(h.page.x - x) < 0.6 * u; });
            if (there != out.end()) {
                if (side < 0) there->second = 2;
                continue;
            }
            head.page = {x, line};
            head.unit = t.unit;
            head.lower = t.lower;
            head.stem = -side;
            head.second = side < 0 ? 2 : 0;
            int l, r;
            double tip = trace(int(t.x), t.y, side);
            stem_edges(int(t.x), t.y + (tip - t.y) * 0.6, l, r);
            double edge = line - y0 + side * 0.8 * u;
            head.flags = flag_count(l, r, tip, edge, side);
            // A curled flag can itself have passed for heads, and `hugging_flag` skips their rows: here it is
            // the ink right of the stem, most of the way from its end to the head.
            double rows = 0;
            for (double y = tip; side < 0 ? y <= edge : y >= edge; y -= side)
                for (int dx = int(0.25 * u); dx <= u; dx++)
                    if (clean_ink(r + dx, int(y))) { rows++; break; }
            if (head.flags == 0 && rows >= 1.2 * u) head.flags = 1;
            head.crop = shape_crop(gray, x, line, t.unit);
            if (!head.crop.empty()) out.push_back(std::move(head));
        }
    }
    return out;
}

}  // namespace

PageResult read_page(const cv::Mat& input, const SegnetRunner& segnet, double middle) {
    PageResult result;
    std::ostringstream log, laps;
    auto last = std::chrono::steady_clock::now();
    auto lap = [&](const char* what) {
        auto now = std::chrono::steady_clock::now();
        laps << what << " " << std::chrono::duration<double>(now - last).count() << " s, ";
        last = now;
    };
    cv::Point crop_tl;
    cv::Mat image = autocrop_with_offset(input, crop_tl);
    cv::Size cropped = image.size();
    image = resize_image(image);
    if (shows_screen_pattern(image)) {
        image = smooth_screen_pattern(image);
        log << "a photo of a screen: its pixel pattern smoothed\n";
    }
    // Only where print does show through (a clean page's fine edges read a little worse for it), and
    // the page's own lines are far darker: on a soft photo they are as pale and went with it. Lines
    // are 0.55 or darker on the book photos, 0.7 or paler on the photos of a screen it spoiled.
    double through = show_through(image), lines = through >= 0.1 ? line_shade(image) : 0;
    bool clear = through >= 0.1 && lines < 0.6;
    log << "show-through " << through << ", lines " << lines << (clear ? ", cleared\n" : "\n");
    if (clear) image = clear_show_through(image);
    cv::Mat pre = apply_clahe(image);
    lap("prepared");
    cv::Mat classes = segment(pre, segnet);
    lap("segnet");
    result.classes = classes;
    result.preprocessed = pre;
    Predictions p = filter_predictions(predictions_from_classes(pre, classes));
    p.staff = make_lines_stronger(p.staff, {1, 2});
    log << "page " << input.cols << "x" << input.rows << ", crop at " << crop_tl.x << "," << crop_tl.y << " size "
        << cropped.width << "x" << cropped.height << ", resized " << pre.cols << "x" << pre.rows << "\n";

    auto multi = detect_staffs_in_image(p);
    log << "detected systems:";
    for (auto& m : multi) log << " " << m.staffs.size();
    for (auto& m : multi)
        for (auto& s : m.staffs)
            log << "\n  " << (s->is_grandstaff ? "grand staff" : "staff") << " x " << int(s->min_x) << "-" << int(s->max_x)
                << " y " << int(s->min_y) << "-" << int(s->max_y);
    if (middle > 0) multi = page_under(multi, (middle * input.cols - crop_tl.x) * pre.cols / cropped.width);
    auto rows = hymn_systems(multi);
    log << "\nhymn systems:";
    for (auto& m : rows) {
        log << " [";
        for (auto& s : m.staffs) log << (s->is_grandstaff ? "G" : "S");
        log << "]";
    }
    log << "\n";

    lap("staffs");
    StaffRegions regions(rows);
    double sx = double(pre.cols) / cropped.width, sy = double(pre.rows) / cropped.height;

    int index = 0;
    for (size_t r = 0; r < rows.size(); r++)
        for (size_t k = 0; k < rows[r].staffs.size(); k++) {
            auto& staff = *rows[r].staffs[k];
            PreparedStaff ps;
            try {
                ps = prepare_staff_image(staff, p.preprocessed, regions);
            } catch (const std::exception& e) {
                // homr would stop the whole page here; one staff it can't straighten is skipped.
                log << "staff in system " << r << " skipped: " << e.what() << "\n";
                continue;
            }
            ReadStaff out;
            out.image = ps.image;
            out.system = int(r);
            out.index = index++;
            out.staff_in_system = int(k);
            out.is_grandstaff = staff.is_grandstaff;
            out.lines = staff.grid;
            for (int y = 0; y <= 256; y += 8) {  // fine enough for the step where a grand staff's words are left out
                std::vector<cv::Point2d> row;
                for (int x = 0; x <= 1280; x += 64) {
                    cv::Point2d q = ps.to_page({double(x), double(y)});
                    row.push_back({q.x / sx + crop_tl.x, q.y / sy + crop_tl.y});
                }
                out.grid.push_back(row);
            }
            cv::Mat round_page = p.preprocessed.clone();
            auto noteheads = find_noteheads(staff, p.preprocessed, classes, round_page);
            try {
                out.round_image = prepare_staff_image(staff, round_page, regions).image;
            } catch (const std::exception&) {}
            for (auto& h : noteheads) {
                h.page = {h.page.x / sx + crop_tl.x, h.page.y / sy + crop_tl.y};
                h.unit /= sy;
                out.noteheads.push_back(std::move(h));
            }
            log << "staff " << out.index << ": system " << r << ", " << (staff.is_grandstaff ? "grand staff" : "staff")
                << ", x " << int(staff.min_x) << "-" << int(staff.max_x) << ", y " << int(staff.min_y) << "-"
                << int(staff.max_y) << ", unit " << staff.average_unit_size << ", " << out.noteheads.size()
                << " noteheads\n";
            result.staffs.push_back(std::move(out));
        }
    lap("heads and strips");
    result.log = log.str() + "page time: " + laps.str();
    return result;
}

}  // namespace homr
