// See reader.hpp. Follows homr's main.py: load_and_preprocess_predictions, detect_staffs_in_image,
// repair_systems (with the hymn rule) and parse_staffs up to the transformer.
#include "reader.hpp"
#include "staff_detection.hpp"
#include "staff_image.hpp"
#include "systems.hpp"
#include <opencv2/imgproc.hpp>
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
            if (!head.crop.empty()) out.push_back(std::move(head));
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
