// Port of homr's staff_parsing.prepare_staff_image, staff_dewarping.py and staff_regions.py.
#include "staff_image.hpp"
#include <opencv2/geometry.hpp>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>

namespace homr {

namespace {

const int kH = 256, kW = 1280;

// ---- staff_dewarping.py ----

bool degenerate(const cv::Point2f t[3]) {
    cv::Point2f v1 = t[1] - t[0], v2 = t[2] - t[0];
    return std::abs(v1.x * v2.y - v1.y * v2.x) / 2.0 < 1e-6;
}

struct PiecewiseAffine {
    std::vector<cv::Point2f> src, dst;
    std::vector<std::array<int, 3>> simplices;
    std::vector<std::optional<cv::Mat>> mats;
    bool valid = false;

    int find_index(cv::Point2f p) const {
        int best = 0;
        double bd = 1e300;
        for (int i = 0; i < int(src.size()); i++) {
            double d = std::hypot(src[i].x - p.x, src[i].y - p.y);
            if (d < bd) bd = d, best = i;
        }
        return bd < 1e-3 ? best : -1;
    }

    void estimate(const std::vector<cv::Point2f>& s, const std::vector<cv::Point2f>& d) {
        src = s;
        dst = d;
        if (src.size() < 3) throw std::runtime_error("Need at least 3 points for triangulation");
        cv::Rect r = cv::boundingRect(src);
        r = cv::Rect(r.x - 10, r.y - 10, r.width + 20, r.height + 20);
        cv::Subdiv2D subdiv(r);
        for (auto& p : src) subdiv.insert(cv::Point2f(float(double(p.x)), float(double(p.y))));
        std::vector<cv::Vec6f> tris;
        subdiv.getTriangleList(tris);
        for (auto& t : tris) {
            int a = find_index({t[0], t[1]}), b = find_index({t[2], t[3]}), c = find_index({t[4], t[5]});
            if (a >= 0 && b >= 0 && c >= 0) simplices.push_back({a, b, c});
        }
        for (auto& sx : simplices) {
            cv::Point2f st[3] = {src[sx[0]], src[sx[1]], src[sx[2]]}, dt[3] = {dst[sx[0]], dst[sx[1]], dst[sx[2]]};
            if (degenerate(st) || degenerate(dt)) { mats.push_back(std::nullopt); continue; }
            try { mats.push_back(cv::getAffineTransform(st, dt)); } catch (const cv::Exception&) { mats.push_back(std::nullopt); }
        }
        valid = true;
    }

    static bool in_triangle_bary(cv::Point2d p, const cv::Point2f t[3]) {
        double x0 = t[0].x, y0 = t[0].y, x1 = t[1].x, y1 = t[1].y, x2 = t[2].x, y2 = t[2].y;
        double den = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2);
        if (std::abs(den) < 1e-10) return false;
        double a = ((y1 - y2) * (p.x - x2) + (x2 - x1) * (p.y - y2)) / den;
        double b = ((y2 - y0) * (p.x - x2) + (x0 - x2) * (p.y - y2)) / den;
        double c = 1 - a - b;
        return a >= -1e-10 && b >= -1e-10 && c >= -1e-10;
    }

    cv::Point2d transform_point(cv::Point2d p) const {
        if (!valid) return p;
        cv::Point2d pf(float(p.x), float(p.y));
        for (size_t j = 0; j < simplices.size(); j++) {
            cv::Point2f t[3] = {src[simplices[j][0]], src[simplices[j][1]], src[simplices[j][2]]};
            if (!in_triangle_bary(pf, t)) continue;
            if (!mats[j]) return p;
            const cv::Mat& m = *mats[j];
            return {m.at<double>(0, 0) * pf.x + m.at<double>(0, 1) * pf.y + m.at<double>(0, 2),
                    m.at<double>(1, 0) * pf.x + m.at<double>(1, 1) * pf.y + m.at<double>(1, 2)};
        }
        return p;
    }

    cv::Point2d inverse_transform_point(cv::Point2d p) const {
        if (!valid) return p;
        for (size_t j = 0; j < simplices.size(); j++) {
            if (!mats[j]) continue;
            cv::Point2f t[3] = {dst[simplices[j][0]], dst[simplices[j][1]], dst[simplices[j][2]]};
            auto cross = [&](cv::Point2f a, cv::Point2f b) { return (b.x - a.x) * (p.y - a.y) - (b.y - a.y) * (p.x - a.x); };
            double d1 = cross(t[0], t[1]), d2 = cross(t[1], t[2]), d3 = cross(t[2], t[0]);
            bool neg = d1 < 0 || d2 < 0 || d3 < 0, pos = d1 > 0 || d2 > 0 || d3 > 0;
            if (neg && pos) continue;
            cv::Mat inv;
            cv::invertAffineTransform(*mats[j], inv);
            return {inv.at<double>(0, 0) * p.x + inv.at<double>(0, 1) * p.y + inv.at<double>(0, 2),
                    inv.at<double>(1, 0) * p.x + inv.at<double>(1, 1) * p.y + inv.at<double>(1, 2)};
        }
        return p;
    }

    cv::Mat warp_image(const cv::Mat& image, int fill = 1) const {
        if (!valid) return image;
        int H = image.rows, W = image.cols;
        cv::Mat out(image.size(), image.type(), cv::Scalar(fill));
        for (size_t j = 0; j < simplices.size(); j++) {
            if (!mats[j]) continue;
            cv::Point2f st[3] = {src[simplices[j][0]], src[simplices[j][1]], src[simplices[j][2]]};
            cv::Point2f dt[3] = {dst[simplices[j][0]], dst[simplices[j][1]], dst[simplices[j][2]]};
            if (degenerate(st) || degenerate(dt)) continue;
            cv::Rect sr = cv::boundingRect(std::vector<cv::Point2f>(st, st + 3));
            cv::Rect dr = cv::boundingRect(std::vector<cv::Point2f>(dt, dt + 3));
            if (sr.width <= 0 || sr.height <= 0 || dr.width <= 0 || dr.height <= 0) continue;
            cv::Point2f sc[3], dc[3];
            for (int k = 0; k < 3; k++) sc[k] = st[k] - cv::Point2f(float(sr.x), float(sr.y)), dc[k] = dt[k] - cv::Point2f(float(dr.x), float(dr.y));
            if (degenerate(sc) || degenerate(dc)) continue;
            cv::Mat m;
            try { m = cv::getAffineTransform(sc, dc); } catch (const cv::Exception&) { continue; }
            // numpy slicing clamps to the image
            cv::Rect srcClamped = sr & cv::Rect(0, 0, W, H);
            if (srcClamped.area() == 0) continue;
            // numpy slices start at sr.x even if negative?  sr is inside the image here, as the
            // dewarp points are; a negative start would wrap in numpy, which never happens.
            cv::Mat src_cropped = image(srcClamped), dst_cropped;
            cv::warpAffine(src_cropped, dst_cropped, m, cv::Size(dr.width, dr.height), cv::INTER_LINEAR,
                           cv::BORDER_CONSTANT, cv::Scalar(fill));
            cv::Mat mask(dr.height, dr.width, CV_8U, cv::Scalar(0));
            cv::Point pts[3];
            for (int k = 0; k < 3; k++) pts[k] = cv::Point(int(dc[k].x), int(dc[k].y));
            cv::fillConvexPoly(mask, pts, 3, cv::Scalar(255));
            int y1 = dr.y, y2 = dr.y + dr.height, x1 = dr.x, x2 = dr.x + dr.width;
            int y1c = std::max(0, y1), y2c = std::min(H, y2), x1c = std::max(0, x1), x2c = std::min(W, x2);
            if (y2c <= y1c || x2c <= x1c) continue;
            for (int y = y1c; y < y2c; y++)
                for (int x = x1c; x < x2c; x++)
                    if (mask.at<uchar>(y - y1, x - x1) > 0) out.at<uchar>(y, x) = dst_cropped.at<uchar>(y - y1, x - x1);
        }
        return out;
    }
};

PiecewiseAffine dewarp_staff_image(const cv::Mat& image, const Staff& staff) {
    PiecewiseAffine t;
    try {
        std::vector<std::vector<cv::Point>> span, optimal;
        double first = 0;
        int step = image.rows / 6;
        if (step == 0) throw std::runtime_error("no rows");
        for (int y = 2; y < image.rows - 2; y += step) {
            std::vector<cv::Point> line;
            for (int x = 2; x < image.cols; x += 80) {
                const StaffPoint* p = staff.get_at(x);
                if (!p) continue;
                double off = p->y[2];
                int delta;
                if (!first) { first = off; delta = 0; }  // Python: `if not first_y_offset` (0.0 counts as unset)
                else delta = int(off - first);
                cv::Point pt(x, y + delta);
                if (pt.x < 10 || pt.x > image.cols - 10 || pt.y < 10 || pt.y > image.rows - 10) continue;
                line.push_back(pt);
            }
            if (line.size() > 2) {
                double avg = 0;
                for (auto& p : line) avg += p.y;
                avg /= double(line.size());
                span.push_back(line);
                std::vector<cv::Point> o;
                for (auto& p : line) o.push_back({p.x, int(avg)});
                optimal.push_back(o);
            }
        }
        auto finish = [&](std::vector<std::vector<cv::Point>> lines) {
            for (auto& l : lines) {
                l.insert(l.begin(), cv::Point(0, l.front().y));
                l.push_back(cv::Point(image.cols, l.back().y));
            }
            lines.insert(lines.begin(), {cv::Point(0, 0), cv::Point(image.cols, 0)});
            lines.push_back({cv::Point(0, image.rows), cv::Point(image.cols, image.rows)});
            std::vector<cv::Point2f> flat;
            for (auto& l : lines) for (auto& p : l) flat.push_back(cv::Point2f(float(p.x), float(p.y)));
            return flat;
        };
        t.estimate(finish(span), finish(optimal));
    } catch (const std::exception&) {
        t = PiecewiseAffine();
    }
    return t;
}

// ---- staff_parsing.py helpers ----

cv::Size canvas_size(int height, int width) {  // get_tr_omr_canvas_size, as (width, height)
    double ratio = double(kH) / kW;
    if (double(height) / width > ratio) return {int(double(width) / height * kH), kH};
    return {kW, int(double(height) / width * kW)};
}

int limit(double v, int size) { return std::max(0, std::min(size - 1, int(py_round(v)))); }

cv::Mat crop_and_top(const cv::Mat& img, double x1, double y1, double x2, double y2, cv::Point& top) {
    int ax = limit(std::min(x1, x2), img.cols), ay = limit(std::min(y1, y2), img.rows);
    int bx = limit(std::max(x1, x2), img.cols), by = limit(std::max(y1, y2), img.rows);
    top = {ax, ay};
    return img(cv::Rect(ax, ay, std::max(0, bx - ax), std::max(0, by - ay))).clone();
}

cv::Mat remove_black_contours_at_edges_of_image(cv::Mat gray, double unit) {
    cv::Mat thresh;
    cv::threshold(gray, thresh, 97, 255, cv::THRESH_BINARY);
    thresh = 255 - thresh;
    std::vector<std::vector<cv::Point>> contours;
    std::vector<cv::Vec4i> h;
    cv::findContours(thresh.clone(), contours, h, cv::RETR_TREE, cv::CHAIN_APPROX_SIMPLE);
    double th = 2 * unit;
    for (auto& c : contours) {
        cv::Rect r = cv::boundingRect(c);
        if (r.width < th || r.height < th) continue;
        bool edge = r.x == 0 || r.y == 0 || r.x + r.width == gray.cols || r.y + r.height == gray.rows;
        if (!edge) continue;
        if (cv::mean(thresh(r))[0] < 127) continue;
        gray(r).setTo(255);
    }
    return gray;
}

// Nothing is printed past a staff's closing barline but the page: on a spiral book the binding's
// rings sit in the 2-space margin homr keeps, and read as a whole-note chord and a double barline
// after it (85 Communion Prayer, Dec 14 2026). Whiten what lies past a barline near the right end
// once the staff lines stop there. Where the lines go on past the last barline (the photo or the
// gutter cuts the staff, 618), or there is no barline, leave the image as it is: cutting into that
// changed how the last note read.
cv::Mat clear_past_closing_barline(cv::Mat gray, double uu) {
    int W = gray.cols, H = gray.rows;
    if (uu < 2 || W < 10 * uu) return gray;
    cv::Mat dark = gray < 128;
    auto frac = [&](int x0, int x1, int y0, int y1) {
        x0 = std::clamp(x0, 0, W); x1 = std::clamp(x1, 0, W); y0 = std::clamp(y0, 0, H); y1 = std::clamp(y1, 0, H);
        if (x1 <= x0 || y1 <= y0) return 0.0;
        return cv::countNonZero(dark(cv::Rect(x0, y0, x1 - x0, y1 - y0))) / double((x1 - x0) * (y1 - y0));
    };
    // The staff lines: rows mostly dark in a stretch before the end.
    int lx0 = int(W - 5 * uu), lx1 = int(W - 2.5 * uu);
    std::vector<std::pair<int, int>> lines;
    for (int y = 0; y < H; ++y) {
        if (frac(lx0, lx1, y, y + 1) < 0.4) continue;
        if (!lines.empty() && y <= lines.back().second + 1) lines.back().second = y;
        else lines.push_back({y, y});
    }
    if (lines.size() < 4) return gray;
    // The top staff's lines: evenly spaced, under a unit apart (homr's unit is about two spaces
    // here). A note or a slope can hide one, so four of the five will do.
    auto mid = [&](size_t k) { return (lines[k].first + lines[k].second) / 2.0; };
    std::vector<double> gaps;
    for (size_t k = 0; k + 1 < lines.size(); ++k) {
        double g = mid(k + 1) - mid(k);
        if (g >= 3 && g <= uu) gaps.push_back(g);
    }
    if (gaps.size() < 3) return gray;
    std::nth_element(gaps.begin(), gaps.begin() + gaps.size() / 2, gaps.end());
    double sp = gaps[gaps.size() / 2];
    std::vector<std::pair<int, int>> five;
    for (size_t k = 0; k < lines.size() && five.empty(); ++k) {
        std::vector<std::pair<int, int>> run{lines[k]};
        int steps = 0;
        bool skipped = false;
        for (size_t m = k + 1; m < lines.size() && steps < 4; ++m) {
            double g = (mid(m) - mid(m - 1)) / sp;
            if (g > 0.75 && g < 1.3) steps += 1;
            else if (g > 1.75 && g < 2.3 && !skipped && steps <= 2) steps += 2, skipped = true;
            else break;
            run.push_back(lines[m]);
        }
        if (steps == 4) five = run;
    }
    if (five.empty()) return gray;
    int top = five.front().first, bot = five.back().second + 1;
    // The rightmost barline in the last 4 units: a column dark from the top line to the bottom.
    int xb = -1;
    for (int x = W - 1; x >= int(W - 4 * uu); --x)
        if (frac(x, x + 1, top, bot) >= 0.9) { xb = x; break; }
    if (xb < 0) return gray;
    // Do the lines stop there?
    int rx0 = int(xb + std::max(2.0, 0.5 * sp)), rx1 = int(xb + 2 * sp);
    if (rx1 > W) return gray;
    std::vector<double> after;
    for (auto& [a, b] : five) after.push_back(frac(rx0, rx1, a, b + 1));
    std::sort(after.begin(), after.end());
    if (after[2] >= 0.5) return gray;
    // Paper colour, not white: a stark white block nudged other readings (472's meter).
    cv::Mat row = gray.reshape(1, 1).clone();
    std::nth_element(row.begin<uchar>(), row.begin<uchar>() + row.cols / 2, row.end<uchar>());
    gray(cv::Rect(rx0, 0, W - rx0, H)).setTo(row.at<uchar>(0, row.cols / 2));
    return gray;
}

}  // namespace

StaffRegions::StaffRegions(const std::vector<MultiStaff>& staffs) {
    for (auto& ms : staffs)
        for (auto& s : ms.staffs) centers.push_back({s->min_y, s->max_y});
}

double StaffRegions::start_of_closest_staff_above(double y) const {
    double best = -1e300;
    bool any = false;
    for (auto& [a, b] : centers) if (a < y) best = std::max(best, b), any = true;
    return any ? best : 0;
}

double StaffRegions::start_of_closest_staff_below(double y) const {
    double best = 1e300;
    bool any = false;
    for (auto& [a, b] : centers) if (b > y) best = std::min(best, a), any = true;
    return any ? best : 1e12;
}

PreparedStaff prepare_staff_image(const Staff& staff_in, const cv::Mat& page, const StaffRegions& regions) {
    double u = staff_in.average_unit_size;
    double rx0 = int(staff_in.min_x - 2 * u), rx1 = int(staff_in.max_x + 2 * u);
    double above = regions.start_of_closest_staff_above(staff_in.min_y), below = regions.start_of_closest_staff_below(staff_in.max_y);
    double margin = 4 * u, cut = 0;
    // Not homr's: the strip is a fixed size, so a grand staff with many verses between its staffs
    // (or a title above) is drawn small: at 40% under six verses (444, 472), and pages drawn that
    // small had twice the mistakes. Where it would be, the words in the middle are left out and the
    // margins counted in its own line spacing (homr's unit takes in the gap). Not everywhere: lines
    // drawn at a fair size already read a little worse for it.
    const double kSmall = 700, kMargin = 5.5, kGap = 5;
    if (staff_in.is_grandstaff && staff_in.grid.front().y.size() == 10) {
        double tall = std::min(staff_in.max_y + margin, below) - std::max(staff_in.min_y - margin, above);
        if (tall > 0 && canvas_size(int(tall), int(rx1 - rx0)).width < kSmall) {
            std::vector<double> gaps, spaces;
            for (auto& p : staff_in.grid) gaps.push_back(p.y[5] - p.y[4]), spaces.push_back((p.y[4] - p.y[0] + p.y[9] - p.y[5]) / 8);
            auto mid = [](std::vector<double> v) { std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end()); return v[v.size() / 2]; };
            double sp = mid(spaces);
            margin = std::min(margin, kMargin * sp);
            cut = std::max(0.0, mid(gaps) - 2 * kGap * sp);
            rx0 = int(staff_in.min_x - std::min(2 * u, 4 * sp)), rx1 = int(staff_in.max_x + std::min(2 * u, 4 * sp));
        }
    }
    double ry0 = int(std::max(staff_in.min_y - margin, above));
    double ry1 = int(std::min(staff_in.max_y + margin, below));
    if (ry1 - ry0 - cut <= 0 || rx1 - rx0 <= 0) throw std::runtime_error("empty staff region");
    cv::Size dims = canvas_size(int(ry1 - ry0 - cut), int(rx1 - rx0));
    if (dims.width <= 0 || dims.height <= 0) throw std::runtime_error("staff region too thin");
    double scale = dims.height / (ry1 - ry0 - cut);
    if (int(page.cols * scale) <= 0 || int(page.rows * scale) <= 0) throw std::runtime_error("staff scaled to nothing");
    cv::Mat scaled;
    cv::resize(page, scaled, cv::Size(int(page.cols * scale), int(page.rows * scale)));
    double r[4] = {py_round(rx0 * scale), py_round(ry0 * scale), py_round(rx1 * scale), py_round(ry1 * scale)};
    cv::Point tl1, tl2;
    cv::Mat img = crop_and_top(scaled, r[0] - 10, r[1] - 50, r[2] + 10, r[3] + 50, tl1);
    double r2[4] = {r[0] - tl1.x, r[1] - tl1.y, r[2] - tl1.x, r[3] - tl1.y};
    cv::Point2d top(tl1.x / scale, tl1.y / scale);
    Staff staff = staff_in.transform_coordinates([&](cv::Point2d p) { return cv::Point2d((p.x - top.x) * scale, (p.y - top.y) * scale); });
    auto tform = std::make_shared<PiecewiseAffine>(dewarp_staff_image(img, staff));
    img = tform->warp_image(img);
    cv::Size warped = img.size();
    img = crop_and_top(img, r2[0], r2[1], r2[2], r2[3], tl2);
    if (img.empty()) throw std::runtime_error("staff cropped to nothing");
    img = remove_black_contours_at_edges_of_image(img, staff.average_unit_size);
    img = clear_past_closing_barline(img, u * scale);
    // The words' rows, midway between the straightened staffs.
    int seam = 0, gone = 0;
    if (cut > 0) {
        std::vector<double> mids;
        for (auto& p : staff.grid) {
            if (p.x < 0 || p.x >= warped.width) continue;
            mids.push_back((tform->transform_point({p.x, p.y[4]}).y + tform->transform_point({p.x, p.y[5]}).y) / 2 - tl2.y);
        }
        if (!mids.empty()) {
            std::nth_element(mids.begin(), mids.begin() + mids.size() / 2, mids.end());
            gone = int(cut * scale);
            seam = int(mids[mids.size() / 2] - gone / 2.0);
            if (gone < 1 || seam < 1 || seam + gone >= img.rows) gone = 0;
        }
        if (gone) {
            cv::Mat joined;
            cv::vconcat(img.rowRange(0, seam), img.rowRange(seam + gone, img.rows), joined);
            img = joined;
        } else {
            dims = canvas_size(img.rows, img.cols);  // no room to cut: the strip as it is
            if (dims.width <= 0 || dims.height <= 0) throw std::runtime_error("staff region too thin");
        }
    }
    cv::Size before = img.size();
    cv::Mat resized;
    cv::resize(img, resized, dims);
    cv::Mat canvas(kH, kW, CV_8U, cv::Scalar(255));
    int yoff = (kH - resized.rows) / 2;
    resized.copyTo(canvas(cv::Rect(0, yoff, resized.cols, resized.rows)));

    PreparedStaff out;
    out.image = canvas;
    cv::Size page_size = page.size(), scaled_size = scaled.size();
    out.to_page = [=](cv::Point2d p) {
        p.y += -yoff;                                                       // undo_crop(0, -offset)
        p.x /= double(dims.width) / before.width;                           // undo_resize(before, content)
        p.y /= double(dims.height) / before.height;
        if (gone && p.y >= seam) p.y += gone;                               // the words left out
        p += cv::Point2d(tl2.x, tl2.y);                                     // undo_crop2
        p = tform->inverse_transform_point(p);                              // undewarp
        p += cv::Point2d(tl1.x, tl1.y);                                     // undo_crop1
        p.x /= double(scaled_size.width) / page_size.width;                 // undo_scaling
        p.y /= double(scaled_size.height) / page_size.height;
        return p;
    };
    return out;
}

}  // namespace homr
