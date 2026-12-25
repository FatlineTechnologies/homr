// Port of homr's brace_dot_detection.py, system_repair.py, the symbol steps of main.py and
// bar_line_detection.py / note_detection.py (only what grouping needs), plus Hum Along's
// hymn rule (scripts/homr-hymn.py).
#pragma once
#include "model.hpp"
#include "preprocess.hpp"

namespace homr {

struct PredictedSymbols {
    std::vector<RBox> noteheads, staff_fragments, clefs_keys, stems_rest, bar_lines;
};
PredictedSymbols predict_symbols(const Predictions& p);

/// main.py's detect_staffs_in_image after the predictions: staffs grouped into MultiStaffs.
std::vector<MultiStaff> detect_staffs_in_image(const Predictions& p);

std::vector<MultiStaff> repair_systems(const std::vector<MultiStaff>& staffs);
/// A hymn system is at most a treble and a bass staff: splits larger groups top to bottom.
/// Dropped first: staffs that start past the middle of the leftmost column (the facing page's)
/// and staffs under 60% of that column's width (scraps, not staffs).
std::vector<MultiStaff> hymn_systems(const std::vector<MultiStaff>& staffs);

}  // namespace homr
