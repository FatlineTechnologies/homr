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
