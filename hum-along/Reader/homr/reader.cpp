// See reader.hpp. Follows homr's main.py: load_and_preprocess_predictions, detect_staffs_in_image,
// repair_systems (with the hymn rule) and parse_staffs up to the transformer.
#include "reader.hpp"
#include "staff_detection.hpp"
#include "staff_image.hpp"
#include "systems.hpp"
#include <opencv2/imgproc.hpp>
#include <array>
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
std::vector<StaffNotehead> find_noteheads(const Staff& staff, const cv::Mat& gray) {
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
    cv::bitwise_and(bw, ~(hl | vl), rest);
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
    cv::Mat filled = cv::Mat::zeros(rest.size(), CV_8U), labels, stats, centroids;
    cv::drawContours(filled, contours, -1, cv::Scalar(255), cv::FILLED);
    int t = std::max(3, int(u * 0.2)) | 1;
    cv::morphologyEx(filled, filled, cv::MORPH_OPEN, cv::getStructuringElement(cv::MORPH_ELLIPSE, {t, t}));
    int n = cv::connectedComponentsWithStats(filled, labels, stats, centroids);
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
    auto near_head = [&](double x, double y) {
        for (auto& c : centres_roi)
            if (std::abs(c.x - x) < 0.8 * u && std::abs(c.y - y) < 0.6 * u) return true;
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
    for (int i = 1; i < n; i++) {
        double bx = stats.at<int>(i, cv::CC_STAT_LEFT), by = stats.at<int>(i, cv::CC_STAT_TOP);
        double w = stats.at<int>(i, cv::CC_STAT_WIDTH), h = stats.at<int>(i, cv::CC_STAT_HEIGHT);
        double area = stats.at<int>(i, cv::CC_STAT_AREA);
        // Taking out a stem that runs down a head's side leaves it a little narrower (425's
        // pickup chord: 0.796 staff spaces). Two heads a third apart, joined by the line put back
        // between them, stand about 2.6 spaces tall (472's first chord, G4 over D4).
        if (w < 0.75 * u || w > 2.2 * u || h < 0.6 * u || h > 2.8 * u || area < 0.35 * w * h) continue;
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
                centres_roi.push_back({bx + w / 2, cy});
            }
        }
    }
    // Each head's length from the ink (for the rhythm check), once every head is known.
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
    return out;
}

}  // namespace

PageResult read_page(const cv::Mat& input, const SegnetRunner& segnet) {
    PageResult result;
    std::ostringstream log;
    cv::Point crop_tl;
    cv::Mat image = autocrop_with_offset(input, crop_tl);
    cv::Size cropped = image.size();
    image = resize_image(image);
    if (shows_screen_pattern(image)) {
        image = smooth_screen_pattern(image);
        log << "a photo of a screen: its pixel pattern smoothed\n";
    }
    cv::Mat pre = apply_clahe(image);
    cv::Mat classes = segment(pre, segnet);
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
    auto rows = hymn_systems(multi);
    log << "\nhymn systems:";
    for (auto& m : rows) {
        log << " [";
        for (auto& s : m.staffs) log << (s->is_grandstaff ? "G" : "S");
        log << "]";
    }
    log << "\n";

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
            for (int y = 0; y <= 256; y += 64) {
                std::vector<cv::Point2d> row;
                for (int x = 0; x <= 1280; x += 64) {
                    cv::Point2d q = ps.to_page({double(x), double(y)});
                    row.push_back({q.x / sx + crop_tl.x, q.y / sy + crop_tl.y});
                }
                out.grid.push_back(row);
            }
            for (auto& h : find_noteheads(staff, p.preprocessed)) {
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
    result.log = log.str();
    return result;
}

}  // namespace homr
