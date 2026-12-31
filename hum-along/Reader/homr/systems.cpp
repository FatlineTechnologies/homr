// See systems.hpp. Ported from homr 0.7.1 (main.py, note_detection.py, bar_line_detection.py,
// brace_dot_detection.py, system_repair.py) and scripts/homr-hymn.py.
#include "systems.hpp"
#include "staff_detection.hpp"
#include <algorithm>
#include <cmath>
#include <map>
#include <numeric>
#include <set>
#include <stdexcept>

namespace homr {

namespace {

constexpr int kLines = 5;
using Layout = std::vector<bool>;

double median(std::vector<double> v) {
    if (v.empty()) return NAN;
    std::sort(v.begin(), v.end());
    size_t n = v.size();
    return n % 2 ? v[n / 2] : (v[n / 2 - 1] + v[n / 2]) / 2;
}

// ---- symbols (main.py predict_symbols, note_detection.combine_noteheads_with_stems) ----

struct NoteheadWithStem {
    RBox notehead;
    std::optional<RBox> stem;
};

std::vector<NoteheadWithStem> combine_noteheads_with_stems(std::vector<RBox> noteheads, const std::vector<RBox>& stems) {
    std::stable_sort(noteheads.begin(), noteheads.end(),
                     [](const RBox& a, const RBox& b) { return a.box.center.y < b.box.center.y; });
    std::vector<NoteheadWithStem> out;
    for (auto& n : noteheads) {
        RBox thick = n.make_box_thicker(15);
        std::optional<RBox> found;
        for (auto& s : stems)
            if (s.is_overlapping(thick)) { found = s; break; }
        out.push_back({n, found});
    }
    return out;
}

// ---- brace_dot_detection.py ----

cv::Mat prepare_brace_dot_image(const cv::Mat& symbols, const cv::Mat& staff) {
    cv::Mat bd, out;
    cv::subtract(symbols, staff, bd);
    cv::erode(bd, out, cv::getStructuringElement(cv::MORPH_ELLIPSE, {1, 5}));
    cv::dilate(out, out, cv::getStructuringElement(cv::MORPH_ELLIPSE, {5, 35}));
    return out;
}

RBox trim_symbol_to_core_span(const RBox& symbol) {
    cv::Rect r = cv::boundingRect(symbol.contours);
    if (r.height <= 0 || r.width <= 0) return symbol;
    cv::Mat mask(r.height, r.width, CV_8U, cv::Scalar(0));
    std::vector<cv::Point> shifted;
    for (auto& p : symbol.contours) shifted.push_back(p - r.tl());
    cv::drawContours(mask, std::vector<std::vector<cv::Point>>{shifted}, -1, cv::Scalar(255), cv::FILLED);
    std::vector<int> widths(r.height);
    int max_w = 0;
    for (int y = 0; y < r.height; y++) max_w = std::max(max_w, widths[y] = cv::countNonZero(mask.row(y)));
    if (max_w == 0) return symbol;
    int lo = -1, hi = -1;
    for (int y = 0; y < r.height; y++)
        if (widths[y] >= max_w * 0.5) { if (lo < 0) lo = y; hi = y; }  // brace_core_width_ratio
    if (lo < 0) return symbol;
    int cmin = r.y + lo, cmax = r.y + hi + 1, h = cmax - cmin;
    if (h <= 0) return symbol;
    return RBox::rotated({{symbol.center().x, (cmin + cmax) / 2.0f}, {symbol.size().width, float(h)}, symbol.angle()},
                         symbol.contours, symbol.debug_id);
}

std::vector<RBox> filter_for_tall_elements(const std::vector<RBox>& brace_dot, const std::vector<StaffPtr>& staffs) {
    double rough = staffs[0]->average_unit_size;
    std::vector<RBox> out;
    for (auto& s : brace_dot) {
        if (!(s.size().height > 2 * rough && s.size().width < 3 * rough && s.size().width >= 5)) continue;
        const Staff* closest = staffs[0].get();
        double best = 1e300;
        for (auto& st : staffs) {
            double d = st->y_distance_to(s.center());
            if (d < best) best = d, closest = st.get();
        }
        if (s.size().height > 4 * closest->average_unit_size) out.push_back(s);
    }
    return out;
}

std::vector<RBox> connections_at_lines(const Staff& a, const Staff& b, const std::vector<RBox>& brace_dot) {
    std::vector<RBox> out;
    for (auto& s : brace_dot) {
        RBox thick = s.make_box_thicker(float(int(py_round(a.average_unit_size * 2))));
        const StaffPoint* p1 = a.get_at(s.center().x);
        const StaffPoint* p2 = b.get_at(s.center().x);
        if (!p1 || !p2) continue;
        if (thick.is_overlapping(p1->to_bounding_box()) && thick.is_overlapping(p2->to_bounding_box())) out.push_back(s);
    }
    return out;
}

bool share_a_staff(const MultiStaff& a, const MultiStaff& b) {
    for (auto& x : a.staffs)
        for (auto& y : b.staffs)
            if (x.get() == y.get()) return true;
    return false;
}

std::vector<MultiStaff> find_braces_brackets_and_grand_staff_lines(const std::vector<StaffPtr>& staffs,
                                                                   std::vector<RBox> brace_dot) {
    for (auto& s : brace_dot) s = trim_symbol_to_core_span(s);
    brace_dot = filter_for_tall_elements(brace_dot, staffs);
    std::vector<MultiStaff> result;
    for (size_t i = 0; i < staffs.size(); i++) {
        std::vector<StaffPtr> neighbors;
        if (i > 0) neighbors.push_back(staffs[i - 1]);
        if (i + 1 < staffs.size()) neighbors.push_back(staffs[i + 1]);
        bool any = false;
        for (auto& n : neighbors) {
            // homr also looks for connections at bar lines and clefs, but never puts
            // bar lines or clefs on a staff, so only the staff lines can connect.
            auto c = connections_at_lines(*staffs[i], *n, brace_dot);
            if (c.size() >= 1) {
                result.emplace_back(std::vector<StaffPtr>{staffs[i], n}, c);
                any = true;
            }
        }
        if (!any) result.emplace_back(std::vector<StaffPtr>{staffs[i]}, std::vector<RBox>{});
    }
    std::vector<MultiStaff> merged;
    for (auto& s : result) {
        bool done = false;
        for (size_t k = 0; k < merged.size(); k++)
            if (share_a_staff(s, merged[k])) {
                MultiStaff m = merged[k].merge(s);
                merged.erase(merged.begin() + k);
                merged.push_back(m);
                done = true;
                break;
            }
        if (!done) merged.push_back(s);
    }
    std::vector<MultiStaff> out;
    for (auto& m : merged) out.push_back(brace_dot.empty() ? m : m.create_grandstaffs(brace_dot));
    return out;
}

// ---- system_repair.py ----

std::vector<StaffPtr> flatten(const std::vector<MultiStaff>& staffs) {
    std::vector<StaffPtr> out;
    for (auto& m : staffs) out.insert(out.end(), m.staffs.begin(), m.staffs.end());
    return out;
}

bool is_uniform(const std::vector<MultiStaff>& staffs) {
    std::set<Layout> s;
    for (auto& r : staffs) s.insert(layout_of(r));
    return s.size() == 1;
}

/// Counter preserving first-insertion order, like Python's Counter.
struct Counter {
    std::vector<std::pair<Layout, int>> items;
    void add(const Layout& l, int n = 1) {
        for (auto& [k, v] : items) if (k == l) { v += n; return; }
        items.push_back({l, n});
    }
    int get(const Layout& l) const {
        for (auto& [k, v] : items) if (k == l) return v;
        return 0;
    }
    std::optional<Layout> most_common() const {
        if (items.empty()) return std::nullopt;
        auto sorted = items;
        std::stable_sort(sorted.begin(), sorted.end(), [](auto& a, auto& b) { return a.second > b.second; });
        if (sorted.size() > 1 && sorted[1].second == sorted[0].second) return std::nullopt;
        return sorted[0].first;
    }
};

std::optional<double> vertical_gap(const Staff& upper, const Staff& lower) {
    std::map<long, const StaffPoint*> up;
    for (auto& p : upper.grid) up[long(py_round(p.x))] = &p;
    std::vector<double> gaps;
    for (auto& p : lower.grid) {
        auto it = up.find(long(py_round(p.x)));
        if (it != up.end()) gaps.push_back(p.y.front() - it->second->y.back());
    }
    if (gaps.empty()) return std::nullopt;
    return median(gaps);
}

using Pairs = std::set<std::pair<const Staff*, const Staff*>>;

Pairs possible_grandstaffs(const std::vector<MultiStaff>& staffs, bool strict, bool guess_lone_staffs) {
    auto flat = flatten(staffs);
    std::map<const Staff*, int> system_of;
    for (size_t i = 0; i < staffs.size(); i++)
        for (auto& s : staffs[i].staffs) system_of[s.get()] = int(i);
    std::vector<double> gg;
    for (auto& s : flat)
        if (s->is_grandstaff)
            for (auto& p : s->grid)
                if (p.y.size() == 2 * kLines)
                    gg.push_back((p.y[kLines] - p.y[kLines - 1]) * (kLines - 1) / (p.y[kLines - 1] - p.y[0]));
    double max_gap = gg.empty() ? INFINITY : 1.5 * median(gg);
    std::vector<std::optional<double>> measured;
    std::vector<double> gaps;
    for (size_t i = 0; i + 1 < flat.size(); i++) {
        auto g = vertical_gap(*flat[i], *flat[i + 1]);
        measured.push_back(g);
        gaps.push_back(g ? *g : flat[i + 1]->min_y - flat[i]->max_y);
    }
    Pairs result;
    for (size_t i = 0; i + 1 < flat.size(); i++) {
        auto& upper = flat[i];
        auto& lower = flat[i + 1];
        auto gap = measured[i];
        double unit = std::min(upper->average_unit_size, lower->average_unit_size);
        if (upper->is_grandstaff || lower->is_grandstaff || !gap || *gap > max_gap * unit) continue;
        std::vector<double> neighbors;
        for (long j : {long(i) - 1, long(i) + 1})
            if (j >= 0 && j < long(gaps.size()) && !flat[j]->is_grandstaff && !flat[j + 1]->is_grandstaff)
                neighbors.push_back(gaps[j]);
        bool connected = system_of[upper.get()] == system_of[lower.get()];
        bool lone = staffs[system_of[upper.get()]].staffs.size() == 1 && staffs[system_of[lower.get()]].staffs.size() == 1;
        bool guess = !strict && (guess_lone_staffs || !lone);
        bool all_closer = true;
        for (double n : neighbors) all_closer &= *gap < 0.8 * n;
        if (guess || connected || all_closer) result.insert({upper.get(), lower.get()});
    }
    return result;
}

std::optional<std::vector<StaffPtr>> fit_to_layout(const std::vector<StaffPtr>& staffs, const Layout& layout,
                                                   const Pairs& grandstaffs) {
    std::vector<StaffPtr> result;
    size_t i = 0;
    for (bool g : layout) {
        if (i < staffs.size() && staffs[i]->is_grandstaff == g) {
            result.push_back(staffs[i]);
            i++;
        } else if (g && i + 1 < staffs.size() && !staffs[i]->is_grandstaff && !staffs[i + 1]->is_grandstaff &&
                   grandstaffs.count({staffs[i].get(), staffs[i + 1].get()})) {
            result.push_back(std::make_shared<Staff>(staffs[i]->merge(*staffs[i + 1])));
            i += 2;
        } else {
            return std::nullopt;
        }
    }
    if (i != staffs.size()) return std::nullopt;
    return result;
}

std::optional<std::pair<std::vector<StaffPtr>, size_t>> fit_neighbors(const std::vector<MultiStaff>& staffs, size_t start,
                                                                       const Layout& layout, const Pairs& grandstaffs) {
    bool any_grand = std::find(layout.begin(), layout.end(), true) != layout.end();
    for (size_t end = start + 1; end <= staffs.size(); end++) {
        std::vector<MultiStaff> part(staffs.begin() + start, staffs.begin() + end);
        auto group = flatten(part);
        if (group.size() > 2 * layout.size()) return std::nullopt;
        if (!any_grand && group.size() == end - start && end - start > 1) continue;
        if (auto f = fit_to_layout(group, layout, grandstaffs)) return std::make_pair(*f, end);
    }
    return std::nullopt;
}

Layout repeat(const Layout& l, size_t n) {
    Layout out;
    for (size_t i = 0; i < n; i++) out.insert(out.end(), l.begin(), l.end());
    return out;
}

std::vector<MultiStaff> repair(const std::vector<MultiStaff>& staffs, const Layout& layout, bool strict = false,
                               bool guess_lone_staffs = true) {
    auto grandstaffs = possible_grandstaffs(staffs, strict, guess_lone_staffs);
    std::vector<MultiStaff> result;
    size_t i = 0;
    while (i < staffs.size()) {
        if (layout_of(staffs[i]) == layout) {
            result.push_back(staffs[i]);
            i++;
            continue;
        }
        auto& row = staffs[i].staffs;
        size_t repeats = row.size() / layout.size();
        if (repeats > 1 && layout_of(staffs[i]) == repeat(layout, repeats)) {
            for (size_t k = 0; k < row.size(); k += layout.size())
                result.emplace_back(std::vector<StaffPtr>(row.begin() + k, row.begin() + std::min(row.size(), k + layout.size())),
                                    std::vector<RBox>{});
            i++;
            continue;
        }
        auto fit = fit_neighbors(staffs, i, layout, grandstaffs);
        if (!fit) {
            result.push_back(staffs[i]);
            i++;
        } else {
            result.emplace_back(fit->first, std::vector<RBox>{});
            i = fit->second;
        }
    }
    return result;
}

double repair_score(const std::vector<MultiStaff>& staffs, const Layout& layout) {
    std::map<const Staff*, const MultiStaff*> system_of;
    for (auto& r : staffs)
        for (auto& s : r.staffs) system_of[s.get()] = &r;
    double score = 0;
    int grand = int(std::count(layout.begin(), layout.end(), true));
    for (auto& row : repair(staffs, layout, true)) {
        if (layout_of(row) != layout) continue;
        std::set<const Staff*> in_row;
        for (auto& s : row.staffs) in_row.insert(s.get());
        bool contradicts = false;
        for (auto& s : row.staffs) {
            auto it = system_of.find(s.get());
            if (it == system_of.end()) { contradicts = true; continue; }
            for (auto& t : it->second->staffs) if (!in_row.count(t.get())) contradicts = true;
        }
        score += double(row.staffs.size() + grand) * (contradicts ? 0.5 : 1);
    }
    return score;
}

Counter mixed_layouts(const std::vector<MultiStaff>& staffs) {
    Counter mixed;
    for (auto& row : staffs) {
        auto l = layout_of(row);
        if (std::set<bool>(l.begin(), l.end()).size() > 1) mixed.add(l);
    }
    for (size_t i = 0; i + 1 < staffs.size(); i++) {
        Layout pair = layout_of(staffs[i]);
        auto lo = layout_of(staffs[i + 1]);
        pair.insert(pair.end(), lo.begin(), lo.end());
        if (pair == Layout{false, true} || pair == Layout{true, false}) mixed.add(pair);
    }
    return mixed;
}

bool is_shown_by_mixed_systems(const std::vector<MultiStaff>& staffs, const Layout& layout) {
    auto mixed = mixed_layouts(staffs);
    auto mc = mixed.most_common();
    return mc && *mc == layout && mixed.get(layout) > 1;
}

std::optional<Layout> common_layout(const std::vector<MultiStaff>& staffs) {
    auto mixed = mixed_layouts(staffs);
    auto mc = mixed.most_common();
    if (mc && mixed.get(*mc) > 1) return mc;
    Counter counts;
    for (auto& r : staffs) counts.add(layout_of(r));
    std::set<Layout> all;
    for (auto& [k, v] : counts.items) all.insert(k);
    for (auto& [k, v] : mixed.items) all.insert(k);
    std::vector<Layout> candidates;
    for (auto& l : all) {  // std::set<vector<bool>> sorts like Python sorts tuples of bools
        bool all_grand = std::all_of(l.begin(), l.end(), [](bool b) { return b; });
        if (!(l.size() > 1 && all_grand && counts.get(l) < 2)) candidates.push_back(l);
    }
    if (candidates.empty()) return std::nullopt;
    std::optional<Layout> best;
    double bs = -1e300;
    int bc = -1;
    for (auto& l : candidates) {
        double s = repair_score(staffs, l);
        int c = counts.get(l);
        if (!best || s > bs || (s == bs && c > bc)) best = l, bs = s, bc = c;
    }
    return best;
}

std::vector<MultiStaff> drop_single_staff_at_end(const std::vector<MultiStaff>& staffs, const Layout& layout) {
    std::vector<const MultiStaff*> single;
    for (auto& r : staffs) if (layout_of(r) == Layout{false}) single.push_back(&r);
    bool only_grand = std::find(layout.begin(), layout.end(), false) == layout.end();
    if (!only_grand || single.size() != 1 || single[0] != &staffs.back() || staffs.size() < 3) return staffs;
    return std::vector<MultiStaff>(staffs.begin(), staffs.end() - 1);
}

std::optional<std::tuple<int, int, int>> find_periodic_core(const std::vector<StaffPtr>& flat) {
    std::vector<bool> layout;
    for (auto& s : flat) layout.push_back(s->is_grandstaff);
    int n = int(layout.size());
    std::optional<std::array<int, 4>> best;
    for (int period = 1; period <= n / 2; period++)
        for (int ft = 0; ft <= period; ft++)
            for (int bt = 0; bt <= period; bt++) {
                int len = n - bt - ft;
                if (len < 2 * period || len % period != 0) continue;
                bool same = true;
                for (int i = ft; i < n - bt; i++) same &= layout[i] == layout[ft + (i - ft) % period];
                if (!same) continue;
                std::array<int, 4> cand = {ft + bt, period, ft, bt};
                if (!best || std::make_pair(cand[0], cand[1]) < std::make_pair((*best)[0], (*best)[1])) best = cand;
            }
    if (!best) return std::nullopt;
    return std::make_tuple((*best)[1], (*best)[2], (*best)[3]);
}

std::optional<std::vector<MultiStaff>> regroup_by_pattern(const std::vector<MultiStaff>& staffs) {
    auto flat = flatten(staffs);
    auto core = find_periodic_core(flat);
    if (!core) return std::nullopt;
    auto [period, ft, bt] = *core;
    int end = int(flat.size()) - bt;
    std::set<bool> pattern;
    for (int i = ft; i < ft + period; i++) pattern.insert(flat[i]->is_grandstaff);
    bool trimmed = ft > 0 || bt > 0;
    bool nothing_grouped = std::all_of(staffs.begin(), staffs.end(), [](auto& r) { return r.staffs.size() == 1; });
    if (pattern.size() != 2 || (trimmed && !nothing_grouped)) return std::nullopt;
    std::vector<MultiStaff> out;
    for (int i = 0; i < ft; i++) out.emplace_back(std::vector<StaffPtr>{flat[i]}, std::vector<RBox>{});
    for (int i = ft; i < end; i += period)
        out.emplace_back(std::vector<StaffPtr>(flat.begin() + i, flat.begin() + std::min(end, i + period)), std::vector<RBox>{});
    for (int i = end; i < int(flat.size()); i++) out.emplace_back(std::vector<StaffPtr>{flat[i]}, std::vector<RBox>{});
    return out;
}

std::optional<MultiStaff> convert_to_layout(const MultiStaff& row, const Layout& layout) {
    if (layout_of(row) == layout) return row;
    std::vector<StaffPtr> singles;
    for (auto& s : row.staffs) {
        if (s->is_grandstaff) {
            auto parts = s->split();
            if (!parts) return std::nullopt;
            singles.push_back(std::make_shared<Staff>(parts->first));
            singles.push_back(std::make_shared<Staff>(parts->second));
        } else {
            singles.push_back(s);
        }
    }
    size_t k = 0;
    std::vector<StaffPtr> out;
    for (bool g : layout) {
        if (k >= singles.size()) throw std::runtime_error("StopIteration");
        StaffPtr s = singles[k++];
        if (g) {
            if (k >= singles.size()) throw std::runtime_error("StopIteration");
            StaffPtr lower = singles[k++];
            if (!vertical_gap(*s, *lower)) return std::nullopt;
            s = std::make_shared<Staff>(s->merge(*lower));
        }
        out.push_back(s);
    }
    return MultiStaff(out, row.connections);
}

std::vector<MultiStaff> unify_grand_staffs(const std::vector<MultiStaff>& staffs) {
    std::set<int> per;
    for (auto& r : staffs) {
        int n = 0;
        for (auto& s : r.staffs) n += s->is_grandstaff ? 2 : 1;
        per.insert(n);
    }
    if (per.size() != 1) return staffs;
    Counter c;
    for (auto& r : staffs) c.add(layout_of(r));
    auto layout = c.most_common();
    if (!layout) return staffs;
    std::vector<MultiStaff> out;
    for (auto& r : staffs) {
        auto conv = convert_to_layout(r, *layout);
        if (!conv) return staffs;
        out.push_back(*conv);
    }
    return out;
}

}  // namespace

PredictedSymbols predict_symbols(const Predictions& p) {
    PredictedSymbols s;
    s.noteheads = create_bounding_ellipses(p.notehead, false, {4, 4});
    s.staff_fragments = create_rotated_bounding_boxes(p.staff, true, {5, 1}, {10000, 100});
    s.clefs_keys = create_rotated_bounding_boxes(p.clefs_keys, false, {20, 40}, {1000, 1000});
    s.stems_rest = create_rotated_bounding_boxes(p.stems_rest);
    cv::Mat bar_img;
    cv::dilate(p.stems_rest, bar_img, cv::Mat::ones(5, 3, CV_8U));
    s.bar_lines = create_rotated_bounding_boxes(bar_img, true, {1, 5});
    return s;
}

std::vector<MultiStaff> detect_staffs_in_image(const Predictions& p) {
    auto symbols = predict_symbols(p);
    symbols.staff_fragments = break_wide_fragments(symbols.staff_fragments);
    auto with_stems = combine_noteheads_with_stems(symbols.noteheads, symbols.stems_rest);
    double head_height;
    if (!with_stems.empty()) {
        std::vector<double> h;
        for (auto& n : with_stems) h.push_back(n.notehead.size().height);
        head_height = median(h);
    } else {
        auto u = estimate_unit_size_from_clefs(symbols.staff_fragments, symbols.clefs_keys);
        if (!u) throw std::runtime_error("No noteheads or clefs found");
        head_height = *u;
    }
    std::vector<RBox> heads, stems;
    for (auto& n : with_stems) {
        heads.push_back(n.notehead);
        if (n.stem) stems.push_back(*n.stem);
    }
    std::vector<RBox> bars;
    for (auto& l : symbols.bar_lines)
        if (!l.is_overlapping_with_any(heads) && !l.is_overlapping_with_any(stems) &&
            !(l.size().height < 3 * head_height) && !(l.size().width > 2 * head_height))
            bars.push_back(l);
    auto staffs = detect_staff(p.staff, symbols.staff_fragments, symbols.clefs_keys, bars, p.symbols);
    if (staffs.empty()) throw std::runtime_error("No staffs found");
    auto brace = create_rotated_bounding_boxes(prepare_brace_dot_image(p.symbols, p.staff), true, {-1, -1}, {100, -1});
    std::vector<StaffPtr> ptrs;
    for (auto& s : staffs) ptrs.push_back(std::make_shared<Staff>(s));
    return find_braces_brackets_and_grand_staff_lines(ptrs, brace);
}

std::vector<MultiStaff> repair_systems(const std::vector<MultiStaff>& input) {
    auto staffs = unify_grand_staffs(input);
    if (is_uniform(staffs) && staffs[0].staffs.size() > 1) return staffs;
    auto layout = common_layout(staffs);
    std::vector<MultiStaff> repaired;
    if (!layout) repaired = staffs;
    else repaired = repair(staffs, *layout, false, is_shown_by_mixed_systems(staffs, *layout));
    if (!is_uniform(repaired))
        if (auto r = regroup_by_pattern(staffs)) return *r;
    return layout ? drop_single_staff_at_end(repaired, *layout) : repaired;
}

std::vector<MultiStaff> page_under(const std::vector<MultiStaff>& found, double middle) {
    double widest = 0;
    for (auto& s : flatten(found)) widest = std::max(widest, s->max_x - s->min_x);
    std::vector<double> lefts, rights;
    for (auto& s : flatten(found)) {
        double wide = s->max_x - s->min_x;
        if (wide >= widest / 3 && std::abs((s->min_x + s->max_x) / 2 - middle) < 0.12 * wide)
            lefts.push_back(s->min_x), rights.push_back(s->max_x);
    }
    if (lefts.size() < 2) return found;
    const double left = median(lefts), width = median(rights) - left;
    if (width <= 0) return found;
    std::vector<MultiStaff> out;
    std::vector<StaffPtr> cut;
    for (auto& ms : found) {
        std::vector<StaffPtr> kept;
        for (auto s : ms.staffs) {
            if (s->max_x < left + 0.1 * width) continue;
            if (s->min_x < left - 0.1 * width) {
                std::vector<StaffPoint> grid;
                for (auto& p : s->grid)
                    if (p.x >= left - 0.02 * width) grid.push_back(p);
                if (grid.size() < 2) continue;
                auto own = std::make_shared<Staff>(grid);
                own->is_grandstaff = s->is_grandstaff;
                for (auto& n : s->notes)
                    if (n.box.box.center.x >= own->min_x) own->notes.push_back(n);
                s = own;
                cut.push_back(s);
            }
            kept.push_back(s);
        }
        if (!kept.empty()) out.emplace_back(kept, ms.connections);
    }
    // A short last line whose treble or bass was joined across the gutter was found as two lone staffs: with both halves the same
    // length again, they are the grand staff `hymn_systems` keeps.
    for (auto& s : cut) {
        if (s->is_grandstaff || s->max_x - s->min_x >= 0.6 * width) continue;
        const auto now = flatten(out);
        if (std::find(now.begin(), now.end(), s) == now.end()) continue;  // joined already, with the other half
        for (auto& other : now) {
            if (other == s || other->is_grandstaff || std::abs(other->min_x - s->min_x) > 0.05 * width ||
                std::abs(other->max_x - s->max_x) > 0.05 * width) continue;
            auto upper = s->min_y < other->min_y ? s : other, lower = upper == s ? other : s;
            auto gap = vertical_gap(*upper, *lower);
            if (!gap || *gap <= 0 || *gap > 3 * (upper->max_y - upper->min_y)) continue;
            auto both = std::make_shared<Staff>(upper->merge(*lower));
            std::vector<MultiStaff> joined;
            for (auto& ms : out) {
                std::vector<StaffPtr> kept;
                for (auto& m : ms.staffs) {
                    if (m == upper) kept.push_back(both);
                    else if (m != lower) kept.push_back(m);
                }
                if (!kept.empty()) joined.emplace_back(kept, ms.connections);
            }
            out = joined;
            break;
        }
    }
    return out;
}

std::vector<MultiStaff> hymn_systems(const std::vector<MultiStaff>& found) {
    // A hymn's staffs all run (nearly) the width of its column, and the crop starts at the
    // hymn's pitch code, so its column is the leftmost one. What else turns up:
    // - scraps under 60% of the column's width (on 544, lines found beside the verse numbers;
    //   on 172, the page's top edge): left in, one paired with the first treble staff and
    //   pushed the bass staff into a system of its own, a line late. But a treble and a bass
    //   joined at the column's left edge are a short last line (518's coda, 431, 452, 468: all
    //   that is printed there was lost);
    // - the facing page's staffs (172's crop takes in part of 173): left in, they interleave
    //   with the hymn's and the parts fall apart;
    // - a hymn staff joined across the gutter to the facing page's (172 on the phone): where
    //   the facing page's staffs are in the picture, it is cut back to the column's right edge.
    double widest = 0;
    for (auto& ms : found)
        for (auto& s : ms.staffs) widest = std::max(widest, s->max_x - s->min_x);
    double left = 1e300;
    for (auto& ms : found)
        for (auto& s : ms.staffs)
            if (s->max_x - s->min_x >= widest / 3) left = std::min(left, s->min_x);
    if (left == 1e300) return {};
    std::vector<double> rights;
    for (auto& ms : found)
        for (auto& s : ms.staffs)
            if (s->max_x - s->min_x >= widest / 3 && s->min_x < left + 0.1 * widest) rights.push_back(s->max_x);
    std::sort(rights.begin(), rights.end());
    double right = rights[rights.size() / 2];
    double width = right - left;
    // Only where the facing page's staffs are in the picture is there a gutter to cut at (on a
    // whole-page photo a staff can run on to the photo's edge past the others).
    bool facing = false;
    for (auto& ms : found)
        for (auto& s : ms.staffs)
            // A third of this hymn's own width: a staff joined across the gutter is the widest, and beside it the facing page's
            // seemed too short to count, so nothing was cut (117).
            if (s->max_x - s->min_x >= std::min(widest, width) / 3 && s->min_x > right - 0.05 * width) facing = true;
    // ...or where the hymn's staffs clearly end together and one runs on well past them (208:
    // only the facing page's edge is in the picture, too little to count as its staffs).
    int all = 0, ending = 0;
    for (auto& ms : found)
        for (auto& s : ms.staffs)
            if (s->max_x - s->min_x >= widest / 3 && s->min_x < left + 0.5 * width) {
                all++;
                if (std::abs(s->max_x - right) < 0.03 * width) ending++;
            }
    if (all >= 3 && ending * 3 >= all * 2) facing = true;
    std::vector<MultiStaff> staffs;
    for (auto& ms : found) {
        std::vector<StaffPtr> kept;
        for (auto s : ms.staffs) {
            // The facing page's starts past the column's middle (201's last bass staff starts
            // 12% in, where its lines fade, and is the hymn's).
            if (s->min_x > left + 0.5 * width) continue;
            if (facing && s->max_x > right + 0.06 * width) {  // runs on across the gutter
                std::vector<StaffPoint> grid;
                for (auto& p : s->grid)
                    if (p.x <= right + 0.02 * width) grid.push_back(p);
                if (grid.size() < 2) continue;
                auto cut = std::make_shared<Staff>(grid);
                cut->is_grandstaff = s->is_grandstaff;
                for (auto& n : s->notes)
                    if (n.box.box.center.x <= cut->max_x) cut->notes.push_back(n);
                s = cut;
            }
            double wide = s->max_x - s->min_x;
            bool last_line = s->is_grandstaff && wide >= 0.25 * width && std::abs(s->min_x - left) < 0.08 * width;
            if (wide >= 0.6 * width || last_line) kept.push_back(s);
        }
        // Grouped only by a brace beyond the gutter, they aren't one system here: line 2's bass was joined to line 3's treble (117).
        bool beyond = facing && kept.size() > 1 && !ms.connections.empty() &&
                      std::all_of(ms.connections.begin(), ms.connections.end(), [&](auto& c) { return c.center().x > right + 0.02 * width; });
        if (beyond)
            for (auto& s : kept) staffs.emplace_back(std::vector<StaffPtr>{s}, std::vector<RBox>{});
        else if (!kept.empty()) staffs.emplace_back(kept, ms.connections);
    }
    // Two staffs found apart that repair_systems joins into a grand staff are left apart: it
    // pairs by the gaps between staffs, and a hymn's lyrics sit between its treble and bass,
    // so on 384 it joined line 1's bass to line 2's treble. The reader pairs lone staffs by
    // their clefs (StaffReader.pairedSystems).
    std::set<const Staff*> given;
    for (auto& ms : staffs)
        for (auto& st : ms.staffs) given.insert(st.get());
    std::vector<MultiStaff> repaired;
    for (auto& ms : repair_systems(staffs)) {
        std::vector<StaffPtr> kept;
        for (auto& st : ms.staffs) {
            if (given.count(st.get()) || !st->is_grandstaff) { kept.push_back(st); continue; }
            // A grand staff made here: its staffs as found, each a system of its own.
            if (!kept.empty()) repaired.emplace_back(kept, ms.connections), kept.clear();
            for (auto& m : staffs)
                for (auto& part : m.staffs)
                    if (!part->is_grandstaff && (part->min_y + part->max_y) / 2 > st->min_y &&
                        (part->min_y + part->max_y) / 2 < st->max_y)
                        repaired.emplace_back(std::vector<StaffPtr>{part}, std::vector<RBox>{});
        }
        if (!kept.empty()) repaired.emplace_back(kept, ms.connections);
    }
    std::vector<MultiStaff> out;
    for (auto& ms : repaired) {
        int units = 0;
        for (auto& s : ms.staffs) units += s->is_grandstaff ? 2 : 1;
        if (units <= 2) {
            out.push_back(ms);
            continue;
        }
        std::vector<StaffPtr> group;
        int size = 0;
        for (auto& s : ms.staffs) {  // already sorted by min_y
            int n = s->is_grandstaff ? 2 : 1;
            if (!group.empty() && size + n > 2) {
                out.emplace_back(group, std::vector<RBox>{});
                group.clear();
                size = 0;
            }
            group.push_back(s);
            size += n;
        }
        if (!group.empty()) out.emplace_back(group, std::vector<RBox>{});
    }
    // A grand staff with an odd number of lone staffs right above it and right below it joins
    // the wrong two: on 172 (a phone scan) the brace finder took a line down the page's left
    // edge for a brace and joined the chorus's bass to line 4's treble, leaving the chorus's
    // treble and line 4's bass alone on either side. Its staffs go back to being lone ones,
    // each a system of its own, for the reader to pair by their clefs.
    std::stable_sort(out.begin(), out.end(), [](auto& a, auto& b) { return a.staffs[0]->min_y < b.staffs[0]->min_y; });
    std::vector<StaffPtr> seq;
    for (auto& ms : out) seq.insert(seq.end(), ms.staffs.begin(), ms.staffs.end());
    std::set<const Staff*> misjoined;
    for (int i = 0; i < int(seq.size()); i++) {
        if (!seq[i]->is_grandstaff) continue;
        int above = 0, below = 0;
        for (int j = i - 1; j >= 0 && !seq[j]->is_grandstaff; j--) above++;
        for (int j = i + 1; j < int(seq.size()) && !seq[j]->is_grandstaff; j++) below++;
        if (above % 2 == 1 && below % 2 == 1) misjoined.insert(seq[i].get());
    }
    if (misjoined.empty()) return out;
    std::vector<MultiStaff> split;
    for (auto& ms : out) {
        std::vector<StaffPtr> kept;
        for (auto& s : ms.staffs) {
            auto halves = misjoined.count(s.get()) ? s->split() : std::nullopt;
            if (!halves) { kept.push_back(s); continue; }
            if (!kept.empty()) split.emplace_back(kept, ms.connections), kept.clear();
            split.emplace_back(std::vector<StaffPtr>{std::make_shared<Staff>(halves->first)}, std::vector<RBox>{});
            split.emplace_back(std::vector<StaffPtr>{std::make_shared<Staff>(halves->second)}, std::vector<RBox>{});
        }
        if (!kept.empty()) split.emplace_back(kept, ms.connections);
    }
    return split;
}

}  // namespace homr
