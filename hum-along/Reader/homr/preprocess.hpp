// Port of homr's autocrop.py, resize.py, color_adjust.py, segmentation/inference_segnet.py
// (tiling only; the model runs in Core ML) and noise_filtering.py.
#pragma once
#include <opencv2/core.hpp>
#include <functional>

namespace homr {

/// Crops the photo to the paper (BGR in, BGR out); top_left is where the crop starts.
cv::Mat autocrop_with_offset(const cv::Mat& bgr, cv::Point& top_left);
/// Pillow's Image.resize (bicubic, antialiased) to 1920 pixels wide, as homr does.
cv::Mat resize_image(const cv::Mat& img);
/// How much of the blank paper print shows through on, from the other side of the leaf (0 to 1).
double show_through(const cv::Mat& img);
/// How light the page's staff lines are against the paper (0 black, 1 paper): the paler quarter's edge.
double line_shade(const cv::Mat& img);
/// The page with that print turned to paper; its own ink stays.
cv::Mat clear_show_through(const cv::Mat& img);
/// Whether a resized page is a photo of a TV or computer screen, taken close enough for its pixels
/// to show as a ripple of fine lines over the paper (a tester's photos, Dec 14 2026). Measured on the
/// blank paper: the two screen photos' ripple is 60% in its six strongest frequencies, none of
/// the 211 test photos of books over 27%.
bool shows_screen_pattern(const cv::Mat& bgr);
/// The page with that ripple smoothed away: it read as stems and staff lines (On Jordan's Stormy
/// Banks: 22 of 39 melody notes wrong before, 2 after). Blurred only until the blank paper is
/// clean: photos of a whole page have small notes and a finer ripple, and the blur a tester's close-ups
/// need (2.5) took Count Your Blessings from 98% of its melody notes right to 41%.
cv::Mat smooth_screen_pattern(const cv::Mat& bgr);
/// Grayscale + CLAHE (clip 1, 8 × 8 tiles).
cv::Mat apply_clahe(const cv::Mat& bgr);

/// Runs segnet over the page in 320 × 320 tiles side by side (homr passes step_size=320). `run` gets a batch of
/// tiles, each 3 × 320 × 320 float (BGR, 0–255, planar), and returns each tile's class per pixel
/// (320 × 320, row-major). The merged class map averages overlapping tiles' class numbers and
/// truncates, exactly as homr does.
using SegnetRunner = std::function<std::vector<std::vector<uint8_t>>(const std::vector<std::vector<float>>&)>;
cv::Mat segment(const cv::Mat& gray, const SegnetRunner& run, int batch_size = 8);

struct Predictions {
    cv::Mat preprocessed;  // CLAHE gray
    cv::Mat staff, symbols, stems_rest, notehead, clefs_keys;  // 0/1 masks, CV_8U
};
Predictions predictions_from_classes(const cv::Mat& preprocessed, const cv::Mat& classes);
Predictions filter_predictions(const Predictions& p);

}  // namespace homr
