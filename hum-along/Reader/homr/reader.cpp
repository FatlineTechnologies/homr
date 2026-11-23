// See reader.hpp. Follows homr's main.py: load_and_preprocess_predictions, detect_staffs_in_image,
// repair_systems (with the hymn rule) and parse_staffs up to the transformer.
#include "reader.hpp"
#include "staff_detection.hpp"
#include "staff_image.hpp"
#include "systems.hpp"
#include <sstream>

namespace homr {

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
    Predictions p = filter_predictions(predictions_from_classes(pre, classes));
    p.staff = make_lines_stronger(p.staff, {1, 2});
    log << "page " << input.cols << "x" << input.rows << ", crop at " << crop_tl.x << "," << crop_tl.y << " size "
        << cropped.width << "x" << cropped.height << ", resized " << pre.cols << "x" << pre.rows << "\n";

    auto multi = detect_staffs_in_image(p);
    log << "detected systems:";
    for (auto& m : multi) log << " " << m.staffs.size();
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
            for (int y = 0; y <= 256; y += 64) {
                std::vector<cv::Point2d> row;
                for (int x = 0; x <= 1280; x += 64) {
                    cv::Point2d q = ps.to_page({double(x), double(y)});
                    row.push_back({q.x / sx + crop_tl.x, q.y / sy + crop_tl.y});
                }
                out.grid.push_back(row);
            }
            log << "staff " << out.index << ": system " << r << ", " << (staff.is_grandstaff ? "grand staff" : "staff")
                << ", x " << int(staff.min_x) << "-" << int(staff.max_x) << ", y " << int(staff.min_y) << "-"
                << int(staff.max_y) << ", unit " << staff.average_unit_size << "\n";
            result.staffs.push_back(std::move(out));
        }
    result.log = log.str();
    return result;
}

}  // namespace homr
