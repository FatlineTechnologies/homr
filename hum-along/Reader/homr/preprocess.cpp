// See preprocess.hpp.
#include "preprocess.hpp"
#include <opencv2/imgproc.hpp>
#include <opencv2/geometry.hpp>
#include <algorithm>
#include <cmath>

namespace homr {

namespace {

cv::Vec3f chroma(const cv::Vec3b& p) {
    float a = p[0] + 1.f, b = p[1] + 1.f, c = p[2] + 1.f, s = a + b + c;
    return {a / s, b / s, c / s};
}

float median_of(std::vector<float> v) {
    if (v.empty()) return NAN;
    size_t n = v.size();
    std::nth_element(v.begin(), v.begin() + n / 2, v.end());
    float hi = v[n / 2];
    if (n % 2) return hi;
    float lo = *std::max_element(v.begin(), v.begin() + n / 2);
    return (lo + hi) / 2;
}

cv::Vec3f median_chroma(const std::vector<cv::Vec3b>& px) {
    std::vector<float> c[3];
    for (auto& p : px) {
        auto q = chroma(p);
        for (int k = 0; k < 3; k++) c[k].push_back(q[k]);
    }
    return {median_of(c[0]), median_of(c[1]), median_of(c[2])};
}

const float kMaxChroma = 0.07f;
/// The shadow in a book's fold is lit by the sky more than by the lamp or the sun: darker than the paper, and a little bluer
/// (0.12 at most on the page it was seen on).
const float kMaxShadowChroma = 0.15f;

bool is_paper(const cv::Mat& img, cv::Rect r, cv::Vec3f paper) {
    r &= cv::Rect(0, 0, img.cols, img.rows);
    if (r.area() <= 0) return true;
    std::vector<cv::Vec3b> px;
    px.reserve(r.area());
    for (int y = r.y; y < r.y + r.height; y++)
        for (int x = r.x; x < r.x + r.width; x++) px.push_back(img.at<cv::Vec3b>(y, x));
    auto c = median_chroma(px);
    return std::abs(c[0] - paper[0]) + std::abs(c[1] - paper[1]) + std::abs(c[2] - paper[2]) <= kMaxChroma;
}

cv::Mat remove_surroundings(const cv::Mat& crop, const std::vector<cv::Point>& sheet, const std::vector<cv::Vec3b>& paper) {
    cv::Mat beside(crop.size(), CV_8U, cv::Scalar(1));
    std::vector<cv::Point> hull;
    cv::convexHull(sheet, hull);
    cv::fillPoly(beside, std::vector<std::vector<cv::Point>>{hull}, cv::Scalar(0));
    std::vector<float> ch[3];
    for (auto& p : paper) for (int k = 0; k < 3; k++) ch[k].push_back(p[k]);
    cv::Vec3f paper_color{median_of(ch[0]), median_of(ch[1]), median_of(ch[2])};
    cv::Vec3f paper_chroma = median_chroma(paper);
    cv::Mat smooth;
    cv::blur(crop, smooth, {7, 7});
    float paper_mean = (paper_color[0] + paper_color[1] + paper_color[2]) / 3;
    cv::Mat background(crop.size(), CV_8U, cv::Scalar(0)), shade(crop.size(), CV_8U, cv::Scalar(0));
    for (int y = 0; y < crop.rows; y++)
        for (int x = 0; x < crop.cols; x++) {
            auto s = smooth.at<cv::Vec3b>(y, x);
            auto q = chroma(s);
            float diff = std::abs(q[0] - paper_chroma[0]) + std::abs(q[1] - paper_chroma[1]) + std::abs(q[2] - paper_chroma[2]);
            float mean = (s[0] + s[1] + s[2]) / 3.0f;
            uchar other = beside.at<uchar>(y, x) & uchar(mean > 0.25f * paper_mean) & uchar(diff > kMaxChroma);
            background.at<uchar>(y, x) = other;
            shade.at<uchar>(y, x) = other & uchar(diff <= kMaxShadowChroma && mean < paper_mean && q[0] > paper_chroma[0] && q[2] < paper_chroma[2]);
        }
    // A broad shadow right beside the sheet is the page going down into the fold: painted over, the last bar was gone.
    // The slivers between two pages, and anything further off, are painted as before.
    int broad = std::max(9, crop.cols / 80), band = crop.cols / 6;
    cv::Mat fold, near_sheet;
    cv::morphologyEx(shade, fold, cv::MORPH_CLOSE, cv::Mat::ones(broad, broad, CV_8U));
    cv::morphologyEx(fold, fold, cv::MORPH_OPEN, cv::Mat::ones(broad, broad, CV_8U));
    cv::dilate(1 - beside, near_sheet, cv::Mat::ones(1, 2 * band + 1, CV_8U));
    fold &= near_sheet;
    background.setTo(0, fold);
    // And its ragged edge.
    cv::dilate(fold, fold, cv::Mat::ones(6 * broad + 1, 6 * broad + 1, CV_8U));
    background.setTo(0, fold & shade);
    cv::dilate(background, background, cv::Mat::ones(5, 5, CV_8U));
    cv::Mat result = crop.clone();
    cv::Vec3b fill{uchar(paper_color[0]), uchar(paper_color[1]), uchar(paper_color[2])};
    for (int y = 0; y < crop.rows; y++)
        for (int x = 0; x < crop.cols; x++)
            if (background.at<uchar>(y, x) & beside.at<uchar>(y, x)) result.at<cv::Vec3b>(y, x) = fill;
    return result;
}

}  // namespace

cv::Mat autocrop_with_offset(const cv::Mat& img, cv::Point& top_left) {
    top_left = {0, 0};
    cv::Mat gray;
    cv::cvtColor(img, gray, cv::COLOR_BGR2GRAY);
    // calcHist of channel 0 (blue) of the BGR image, as homr does.
    int hist[256] = {0};
    for (int y = 0; y < img.rows; y++)
        for (int x = 0; x < img.cols; x++) hist[img.at<cv::Vec3b>(y, x)[0]]++;
    int dominant = int(std::max_element(hist, hist + 256) - hist);
    cv::Mat thresh, morph;
    cv::threshold(gray, thresh, dominant - 30, 255, cv::THRESH_BINARY);
    cv::morphologyEx(thresh, morph, cv::MORPH_CLOSE, cv::Mat::ones(7, 7, CV_8U));
    cv::morphologyEx(morph, morph, cv::MORPH_ERODE, cv::Mat::ones(9, 9, CV_8U));
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(morph, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    double best = 0;
    int big = -1;
    for (size_t i = 0; i < contours.size(); i++) {
        double a = cv::contourArea(contours[i]);
        if (a > best) best = a, big = int(i);
    }
    if (big < 0) return img;
    cv::Rect r = cv::boundingRect(contours[big]);
    int W = img.cols, H = img.rows;
    if (r.width < W * 0.25 || r.height < H * 0.25) return img;
    std::vector<cv::Vec3b> paper;
    int k = 0;
    for (int y = r.y; y < r.y + r.height; y++)
        for (int x = r.x; x < r.x + r.width; x++)
            if (thresh.at<uchar>(y, x) > 0) {
                if (k % 10 == 0) paper.push_back(img.at<cv::Vec3b>(y, x));
                k++;
            }
    if (paper.empty()) return img;
    auto paper_chroma = median_chroma(paper);
    int margin = std::max(5, std::max(W, H) / 100);
    int x0 = std::max(0, r.x - margin), y0 = std::max(0, r.y - margin);
    int x1 = std::min(W, r.x + r.width + margin), y1 = std::min(H, r.y + r.height + margin);
    int x = x0, y = y0, w = x1 - x0, h = y1 - y0;
    bool kl = is_paper(img, {0, y, x, h}, paper_chroma);
    bool kr = is_paper(img, {x + w, y, W - (x + w), h}, paper_chroma);
    bool kt = is_paper(img, {x, 0, w, y}, paper_chroma);
    bool kb = is_paper(img, {x, y + h, w, H - (y + h)}, paper_chroma);
    int left = kl ? 0 : x, top = kt ? 0 : y, right = kr ? W : x + w, bottom = kb ? H : y + h;
    if (left == 0 && top == 0 && right == W && bottom == H) return img;
    cv::Mat crop = img(cv::Rect(left, top, right - left, bottom - top));
    std::vector<cv::Point> sheet;
    for (auto& p : contours[big]) sheet.push_back(p - cv::Point(left, top));
    top_left = {left, top};
    return remove_surroundings(crop, sheet, paper);
}

// Pillow's ImagingResample for 8-bit images with the bicubic filter (a = -0.5): two separable
// passes, horizontal first, fixed-point coefficients with 22 fractional bits.
namespace {
double bicubic(double x) {
    const double a = -0.5;
    x = std::abs(x);
    if (x < 1) return ((a + 2) * x - (a + 3)) * x * x + 1;
    if (x < 2) return (((x - 5) * x + 8) * x - 4) * a;
    return 0;
}

struct Coeffs {
    int ksize;
    std::vector<int> bounds;   // xmin, xmax per output
    std::vector<int> k;        // fixed point
};

Coeffs precompute(int in_size, int out_size) {
    double scale = double(in_size) / out_size, filterscale = std::max(scale, 1.0);
    double support = 2.0 * filterscale;
    int ksize = int(std::ceil(support)) * 2 + 1;
    Coeffs c{ksize, std::vector<int>(out_size * 2), std::vector<int>(size_t(out_size) * ksize)};
    const int PRECISION_BITS = 32 - 8 - 2;
    std::vector<double> kk(ksize);
    for (int xx = 0; xx < out_size; xx++) {
        double center = (xx + 0.5) * scale, ss = 1.0 / filterscale;
        int xmin = int(center - support + 0.5);
        if (xmin < 0) xmin = 0;
        int xmax = int(center + support + 0.5);
        if (xmax > in_size) xmax = in_size;
        xmax -= xmin;
        double ww = 0;
        for (int x = 0; x < xmax; x++) {
            double w = bicubic((x + xmin - center + 0.5) * ss);
            kk[x] = w;
            ww += w;
        }
        for (int x = 0; x < xmax; x++) {
            double v = ww != 0 ? kk[x] / ww : kk[x];
            double scaled = v * (1 << PRECISION_BITS);
            c.k[size_t(xx) * ksize + x] = int(scaled < 0 ? scaled - 0.5 : scaled + 0.5);
        }
        for (int x = xmax; x < ksize; x++) c.k[size_t(xx) * ksize + x] = 0;
        c.bounds[xx * 2] = xmin;
        c.bounds[xx * 2 + 1] = xmax;
    }
    return c;
}

inline uchar clip8(long long v) {
    const int PRECISION_BITS = 32 - 8 - 2;
    v >>= PRECISION_BITS;
    return uchar(v < 0 ? 0 : v > 255 ? 255 : v);
}

cv::Mat resample_horizontal(const cv::Mat& in, int out_w) {
    Coeffs c = precompute(in.cols, out_w);
    int ch = in.channels();
    cv::Mat out(in.rows, out_w, in.type());
    const long long half = 1LL << (32 - 8 - 2 - 1);
    for (int y = 0; y < in.rows; y++) {
        const uchar* src = in.ptr<uchar>(y);
        uchar* dst = out.ptr<uchar>(y);
        for (int xx = 0; xx < out_w; xx++) {
            int xmin = c.bounds[xx * 2], xmax = c.bounds[xx * 2 + 1];
            const int* k = &c.k[size_t(xx) * c.ksize];
            for (int b = 0; b < ch; b++) {
                long long ss = half;
                for (int x = 0; x < xmax; x++) ss += (long long)src[(x + xmin) * ch + b] * k[x];
                dst[xx * ch + b] = clip8(ss);
            }
        }
    }
    return out;
}

cv::Mat resample_vertical(const cv::Mat& in, int out_h) {
    Coeffs c = precompute(in.rows, out_h);
    int ch = in.channels();
    cv::Mat out(out_h, in.cols, in.type());
    const long long half = 1LL << (32 - 8 - 2 - 1);
    for (int yy = 0; yy < out_h; yy++) {
        int ymin = c.bounds[yy * 2], ymax = c.bounds[yy * 2 + 1];
        const int* k = &c.k[size_t(yy) * c.ksize];
        uchar* dst = out.ptr<uchar>(yy);
        for (int xb = 0; xb < in.cols * ch; xb++) {
            long long ss = half;
            for (int y = 0; y < ymax; y++) ss += (long long)in.ptr<uchar>(y + ymin)[xb] * k[y];
            dst[xb] = clip8(ss);
        }
    }
    return out;
}
}  // namespace

// Print showing through from the other side of the leaf is lighter than the page's own: on Trevor's
// songbook never under 0.88 of the paper around it, the page's ink mostly under 0.6 (his idea).
namespace {
// Each spot's brightness against the paper's there: the lightest near it, smoothed, so shadows and
// the gutter count as paper.
cv::Mat against_paper(const cv::Mat& gray) {
    cv::Mat level, share;
    cv::resize(gray, level, cv::Size(std::max(1, gray.cols / 8), std::max(1, gray.rows / 8)), 0, 0, cv::INTER_AREA);
    cv::morphologyEx(level, level, cv::MORPH_CLOSE, cv::Mat::ones(9, 9, CV_8U));
    cv::GaussianBlur(level, level, cv::Size(0, 0), 3);
    cv::resize(level, level, gray.size(), 0, 0, cv::INTER_LINEAR);
    level = cv::max(level, 1);
    cv::divide(gray, level, share, 1, CV_32F);
    return share;
}
}  // namespace

double line_shade(const cv::Mat& img) {
    const int out = 5;  // px off a line to be on paper again
    cv::Mat gray;
    cv::cvtColor(img, gray, cv::COLOR_BGR2GRAY);
    cv::Mat share = against_paper(gray), thin = cv::Mat::zeros(share.size(), CV_8U), dark;
    for (int y = out; y < share.rows - out; y++)
        for (int x = 0; x < share.cols; x++)
            if (std::min(share.at<float>(y - out, x), share.at<float>(y + out, x)) - share.at<float>(y, x) > 0.05f) thin.at<uchar>(y, x) = 1;
    cv::morphologyEx(thin, thin, cv::MORPH_OPEN, cv::Mat::ones(1, 31, CV_8U));  // level, and going on
    cv::erode(share, dark, cv::Mat::ones(5, 1, CV_8U));
    std::vector<float> v;
    for (int y = 0; y < share.rows; y++)
        for (int x = 0; x < share.cols; x++)
            if (thin.at<uchar>(y, x) && share.at<float>(y, x) <= dark.at<float>(y, x)) v.push_back(share.at<float>(y, x));
    if (v.size() < 1000) return 1;
    std::nth_element(v.begin(), v.begin() + v.size() * 3 / 4, v.end());
    return v[v.size() * 3 / 4];
}

double show_through(const cv::Mat& img) {
    cv::Mat gray, half, ink;
    cv::cvtColor(img, gray, cv::COLOR_BGR2GRAY);
    cv::resize(gray, half, cv::Size(std::max(1, gray.cols / 2), std::max(1, gray.rows / 2)), 0, 0, cv::INTER_AREA);
    cv::Mat share = against_paper(half);
    cv::erode(share, ink, cv::Mat::ones(9, 9, CV_8U));
    cv::Mat clear = ink >= 0.7, faint = (share < 0.95) & clear;
    return cv::countNonZero(faint) / double(std::max(1, cv::countNonZero(clear)));
}

cv::Mat clear_show_through(const cv::Mat& img) {
    const float ink = 0.7f, paper = 0.85f;
    cv::Mat gray;
    cv::cvtColor(img, gray, cv::COLOR_BGR2GRAY);
    cv::Mat share = against_paper(gray), out = img.clone();
    for (int y = 0; y < img.rows; y++)
        for (int x = 0; x < img.cols; x++) {
            float r = share.at<float>(y, x);
            if (r <= ink || r >= 1) continue;
            float to = r >= paper ? 1 : ink + (1 - ink) * (r - ink) / (paper - ink);
            cv::Vec3b& p = out.at<cv::Vec3b>(y, x);
            for (int c = 0; c < 3; c++) p[c] = cv::saturate_cast<uchar>(p[c] * to / r);
        }
    return out;
}

cv::Mat resize_image(const cv::Mat& img) {
    int tw = 1920;
    if (img.cols == tw) return img;
    int th = int(std::nearbyint(img.rows * (double(tw) / img.cols)));
    // Pillow runs a pass only when that dimension changes, horizontal first.
    cv::Mat out = img;
    if (tw != img.cols) out = resample_horizontal(out, tw);
    if (th != img.rows) out = resample_vertical(out, th);
    return out;
}

bool shows_screen_pattern(const cv::Mat& bgr) {
    cv::Mat gray, g, smooth;
    cv::cvtColor(bgr, gray, cv::COLOR_BGR2GRAY);
    gray.convertTo(g, CV_32F);
    cv::GaussianBlur(g, smooth, {0, 0}, 2.5);
    cv::Mat fine = g - smooth;
    const int B = 32;
    struct Block { cv::Rect r; double mean, ripple; };
    std::vector<Block> blocks;
    for (int y = 0; y + B <= g.rows; y += B)
        for (int x = 0; x + B <= g.cols; x += B) {
            cv::Rect r(x, y, B, B);
            cv::Scalar m, sd;
            cv::meanStdDev(fine(r), m, sd);
            double mean = cv::mean(g(r))[0];
            blocks.push_back({r, mean, sd[0] / std::max(mean, 1.0)});
        }
    if (blocks.size() < 40) return false;
    // The paper: the brighter half of the page, and of that the half with the least ink.
    std::sort(blocks.begin(), blocks.end(), [](auto& a, auto& b) { return a.mean > b.mean; });
    blocks.resize(blocks.size() / 2);
    std::sort(blocks.begin(), blocks.end(), [](auto& a, auto& b) { return a.ripple < b.ripple; });
    if (blocks[blocks.size() / 4].ripple < 0.03) return false;
    blocks.resize(blocks.size() / 2);
    // A screen's pattern repeats, so a few frequencies hold most of it; paper's grain is spread.
    cv::Mat window;
    cv::createHanningWindow(window, {B, B}, CV_32F);
    std::vector<float> shares;
    for (auto& b : blocks) {
        cv::Mat f;
        cv::dft(fine(b.r).mul(window), f, cv::DFT_COMPLEX_OUTPUT);
        std::vector<float> power;
        double total = 1e-9;
        for (int y = 0; y < B; y++)
            for (int x = 0; x <= B / 2; x++) {
                auto c = f.at<cv::Vec2f>(y, x);
                power.push_back(c[0] * c[0] + c[1] * c[1]);
                total += power.back();
            }
        std::partial_sort(power.begin(), power.begin() + 6, power.end(), std::greater<float>());
        double top = 0;
        for (int i = 0; i < 6; i++) top += power[i];
        shares.push_back(float(top / total));
    }
    return median_of(shares) > 0.4f;
}

cv::Mat smooth_screen_pattern(const cv::Mat& bgr) {
    // The blank paper: of the brighter half of the page, the half with the least ink.
    auto gray_of = [](const cv::Mat& m) {
        cv::Mat gray, g;
        cv::cvtColor(m, gray, cv::COLOR_BGR2GRAY);
        gray.convertTo(g, CV_32F);
        return g;
    };
    const int B = 32;
    cv::Mat page = gray_of(bgr), broad;
    cv::GaussianBlur(page, broad, {0, 0}, 5);
    auto ripple = [&](const cv::Mat& g, cv::Rect r) {
        cv::Scalar m, sd;
        cv::meanStdDev(g(r) - broad(r), m, sd);
        return sd[0] / std::max(cv::mean(page(r))[0], 1.0);
    };
    std::vector<std::pair<double, cv::Rect>> paper;
    for (int y = 0; y + B <= page.rows; y += B)
        for (int x = 0; x + B <= page.cols; x += B) paper.push_back({-cv::mean(page(cv::Rect(x, y, B, B)))[0], {x, y, B, B}});
    auto by_value = [](auto& a, auto& b) { return a.first < b.first; };
    std::sort(paper.begin(), paper.end(), by_value);
    paper.resize(paper.size() / 2);
    for (auto& p : paper) p.first = ripple(page, p.second);
    std::sort(paper.begin(), paper.end(), by_value);
    paper.resize(paper.size() / 2);
    cv::Mat out;
    for (double sigma : {1.2, 1.5, 1.8, 2.1, 2.5}) {
        cv::GaussianBlur(bgr, out, {0, 0}, sigma);
        cv::Mat g = gray_of(out);
        std::vector<float> left;
        for (auto& p : paper) left.push_back(float(ripple(g, p.second)));
        if (median_of(left) < 0.012f) break;
    }
    return out;
}

cv::Mat apply_clahe(const cv::Mat& bgr) {
    cv::Mat gray, out;
    cv::cvtColor(bgr, gray, cv::COLOR_BGR2GRAY);
    cv::createCLAHE(1.0, {8, 8})->apply(gray, out);
    return out;
}

cv::Mat segment(const cv::Mat& gray, const SegnetRunner& run, int batch_size) {
    const int win = 320, step = 320;  // main.get_predictions passes step_size=320: no overlap
    int h = gray.rows, w = gray.cols;
    std::vector<std::vector<float>> batch;
    std::vector<std::vector<uint8_t>> data;
    auto flush = [&] {
        if (batch.empty()) return;
        auto out = run(batch);
        data.insert(data.end(), out.begin(), out.end());
        batch.clear();
    };
    for (int yl = 0; yl < std::max(h, win); yl += step) {
        int y = std::min(yl, h - win);
        for (int xl = 0; xl < std::max(w, win); xl += step) {
            int x = std::min(xl, w - win);
            std::vector<float> patch(size_t(3) * win * win, 255.f);
            int y0 = std::max(y, 0), x0 = std::max(x, 0), y1 = std::min(y + win, h), x1 = std::min(x + win, w);
            for (int yy = y0; yy < y1; yy++)
                for (int xx = x0; xx < x1; xx++) {
                    float v = gray.at<uchar>(yy, xx);
                    size_t o = size_t(yy - y0) * win + (xx - x0);
                    patch[o] = patch[size_t(win) * win + o] = patch[size_t(2) * win * win + o] = v;
                }
            batch.push_back(std::move(patch));
            if (int(batch.size()) == batch_size) flush();
        }
    }
    flush();
    cv::Mat sum(h, w, CV_32F, cv::Scalar(0)), weight(h, w, CV_32F, cv::Scalar(0));
    size_t idx = 0;
    for (int iy = 0; iy < h; iy += step) {
        int y = std::min(iy, h - win), y0 = std::max(y, 0), y1 = std::min(y + win, h);
        for (int ix = 0; ix < w; ix += step) {
            int x = std::min(ix, w - win), x0 = std::max(x, 0), x1 = std::min(x + win, w);
            auto& p = data[idx++];
            for (int yy = 0; yy < y1 - y0; yy++)
                for (int xx = 0; xx < x1 - x0; xx++) {
                    sum.at<float>(y0 + yy, x0 + xx) += p[size_t(yy) * win + xx];
                    weight.at<float>(y0 + yy, x0 + xx) += 1;
                }
        }
    }
    cv::Mat classes(h, w, CV_8U);
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++) {
            float wt = weight.at<float>(y, x);
            classes.at<uchar>(y, x) = uchar(int(sum.at<float>(y, x) / (wt == 0 ? 1 : wt)));
        }
    return classes;
}

Predictions predictions_from_classes(const cv::Mat& preprocessed, const cv::Mat& classes) {
    Predictions p;
    p.preprocessed = preprocessed;
    auto mask = [&](int c) { cv::Mat m = (classes == c); return m / 255; };
    p.stems_rest = mask(1);
    p.notehead = mask(2);
    p.clefs_keys = mask(3);
    p.staff = mask(4);
    p.symbols = mask(5);
    return p;
}

Predictions filter_predictions(const Predictions& p) {
    cv::Mat gray = p.staff * 255;
    int H = gray.rows, W = gray.cols, M = H / 20, N = W / 20;
    int gh = int(std::ceil(double(H) / M)), gw = int(std::ceil(double(W) / N));
    cv::Mat grid(gh, gw, CV_8U, cv::Scalar(0));
    const double kv[9] = {1, -2, 1, -2, 4, -2, 1, -2, 1};
    cv::Mat kernel(3, 3, CV_64F, const_cast<double*>(kv));
    for (int i = 0, y1 = 0; y1 < H; i++, y1 += M)
        for (int j = 0, x1 = 0; x1 < W; j++, x1 += N) {
            cv::Mat tile = gray(cv::Rect(x1, y1, std::min(N, W - x1), std::min(M, H - y1))), f;
            cv::filter2D(tile, f, CV_64F, kernel);
            double sigma = cv::sum(cv::abs(f))[0] / double(tile.rows * tile.cols);
            grid.at<uchar>(i, j) = uchar(int(sigma));  // np.uint8 assignment truncates
        }
    cv::Mat mask(gray.size(), CV_8U, cv::Scalar(0));
    int filtered = 0, total = 0;
    for (int i = 0, y1 = 0; y1 < H; i++, y1 += M)
        for (int j = 0, x1 = 0; x1 < W; j++, x1 += N) {
            int noise = grid.at<uchar>(i, j);
            bool any = false;
            if (i > 0) any |= grid.at<uchar>(i - 1, j) > 50;
            if (j > 0) any |= grid.at<uchar>(i, j - 1) > 50;
            if (i < gh - 1) any |= grid.at<uchar>(i + 1, j) > 50;
            if (j < gw - 1) any |= grid.at<uchar>(i, j + 1) > 50;
            if (noise > 50 && any) filtered++;
            else mask(cv::Rect(x1, y1, std::min(N, W - x1), std::min(M, H - y1))).setTo(255);
            total++;
        }
    if (double(filtered) / total > 0.5 || filtered == 0) return p;
    Predictions q;
    auto apply = [&](const cv::Mat& m) { cv::Mat o; cv::bitwise_and(m, m, o, mask); return o; };
    q.preprocessed = apply(p.preprocessed);
    q.notehead = apply(p.notehead);
    q.symbols = apply(p.symbols);
    q.staff = apply(p.staff);
    q.clefs_keys = apply(p.clefs_keys);
    q.stems_rest = apply(p.stems_rest);
    return q;
}

}  // namespace homr
