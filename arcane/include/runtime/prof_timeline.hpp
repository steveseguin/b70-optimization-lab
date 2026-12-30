#pragma once

// Pure-host GPU profiling timeline interval-union & gap accounting (issue #749).
// Shared between ProfAccum in device.hpp and pure-host C++20 unit tests without SYCL.

#include <algorithm>
#include <cstdint>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace b70 {
namespace prof {

struct Row {
    double ms = 0.0;
    double bytes = 0.0;
    long launches = 0;
};

struct SpanRow {
    double ms = 0.0;
    long count = 0;
};

struct GapRow {
    double ms = 0.0;
    long count = 0;
};

struct TimelineSample {
    const char* label = nullptr;
    uint64_t start_ns = 0;
    uint64_t end_ns = 0;
    double bytes = 0.0;
    bool count_in_busy = true;
    bool detail_only = false;
    bool is_span = false;
    bool valid = true;
};

struct StepFoldResult {
    double busy_ms = 0.0;
    double sync_ms = 0.0;
    double span_ms = 0.0;              // observed GPU envelope [first, last] across events + elapsed spans
    double unclassified_span_ms = 0.0; // elapsed-span coverage outside event-backed/TP-sync union (unknown active/idle)
    double uncovered_gap_ms = 0.0;     // true uncovered idle gaps inside [first, last]
};

namespace detail {

struct Interval {
    uint64_t start_ns;
    uint64_t end_ns;
    const char* label;
};

inline uint64_t union_duration_ns(std::vector<Interval> ivs) {
    if (ivs.empty()) return 0;
    std::sort(ivs.begin(), ivs.end(), [](const Interval& x, const Interval& y) {
        return x.start_ns != y.start_ns ? x.start_ns < y.start_ns : x.end_ns < y.end_ns;
    });
    uint64_t total = 0;
    uint64_t cur_s = ivs[0].start_ns;
    uint64_t cur_e = ivs[0].end_ns;
    for (size_t i = 1; i < ivs.size(); ++i) {
        if (ivs[i].start_ns <= cur_e) {
            if (ivs[i].end_ns > cur_e) cur_e = ivs[i].end_ns;
        } else {
            total += (cur_e - cur_s);
            cur_s = ivs[i].start_ns;
            cur_e = ivs[i].end_ns;
        }
    }
    total += (cur_e - cur_s);
    return total;
}

} // namespace detail

// Fold one step's collected timing samples using time-ordered interval union so that:
// - Elapsed barrier spans contribute to the observed GPU envelope without inflating launch counts or kernel busy.
// - Elapsed span coverage outside event-backed/TP-sync intervals is accounted separately as unclassified_span_ms
//   rather than being reported as measured idle gaps.
// - Overlapping spans / events / TP-sync intervals never double-count.
// - Input order never affects envelope, uncovered gaps, or unclassified span totals.
// - Invalid samples (!valid or end_ns < start_ns) are ignored cleanly.
inline StepFoldResult fold_step_timeline(
    const std::vector<TimelineSample>& samples,
    std::map<std::string, Row>& rows,
    std::map<std::string, SpanRow>& span_rows,
    std::map<std::string, GapRow>& gap_rows
) {
    StepFoldResult out;
    std::vector<detail::Interval> all_cov;
    std::vector<detail::Interval> event_cov;
    all_cov.reserve(samples.size());
    event_cov.reserve(samples.size());

    for (const auto& s : samples) {
        if (!s.valid || s.end_ns < s.start_ns || s.label == nullptr) continue;
        const double dms = static_cast<double>(s.end_ns - s.start_ns) * 1e-6;
        if (s.is_span) {
            auto& sr = span_rows[s.label];
            sr.ms += dms;
            sr.count++;
            if (s.end_ns > s.start_ns) {
                all_cov.push_back(detail::Interval{s.start_ns, s.end_ns, s.label});
            }
            continue;
        }
        auto& r = rows[s.label];
        r.ms += dms;
        r.bytes += s.bytes;
        r.launches++;
        if (s.detail_only) continue;
        if (s.count_in_busy) {
            out.busy_ms += dms;
        } else {
            out.sync_ms += dms;
        }
        if (s.end_ns > s.start_ns) {
            detail::Interval iv{s.start_ns, s.end_ns, s.label};
            all_cov.push_back(iv);
            event_cov.push_back(iv);
        }
    }

    if (all_cov.empty()) return out;

    std::sort(all_cov.begin(), all_cov.end(), [](const detail::Interval& x, const detail::Interval& y) {
        if (x.start_ns != y.start_ns) return x.start_ns < y.start_ns;
        if (x.end_ns != y.end_ns) return x.end_ns < y.end_ns;
        return std::string(x.label) < std::string(y.label);
    });

    const uint64_t first = all_cov.front().start_ns;
    uint64_t last = all_cov.front().end_ns;
    uint64_t prev_end = all_cov.front().end_ns;
    const char* prev_lbl = all_cov.front().label;

    for (size_t i = 1; i < all_cov.size(); ++i) {
        const auto& iv = all_cov[i];
        if (iv.start_ns > prev_end) {
            const double gap_ms = static_cast<double>(iv.start_ns - prev_end) * 1e-6;
            if (gap_ms > 0.0005) {
                std::string k = std::string(prev_lbl) + " -> " + iv.label;
                auto& g = gap_rows[k];
                g.ms += gap_ms;
                g.count++;
            }
        }
        if (iv.end_ns > prev_end) {
            prev_end = iv.end_ns;
            prev_lbl = iv.label;
        }
        if (iv.end_ns > last) last = iv.end_ns;
    }

    const uint64_t envelope_ns = (last > first) ? (last - first) : 0;
    const uint64_t covered_all_ns = detail::union_duration_ns(all_cov);
    const uint64_t covered_event_ns = detail::union_duration_ns(event_cov);
    const uint64_t unclassified_ns = (covered_all_ns > covered_event_ns) ? (covered_all_ns - covered_event_ns) : 0;
    const uint64_t uncovered_ns = (envelope_ns > covered_all_ns) ? (envelope_ns - covered_all_ns) : 0;

    out.span_ms = static_cast<double>(envelope_ns) * 1e-6;
    out.unclassified_span_ms = static_cast<double>(unclassified_ns) * 1e-6;
    out.uncovered_gap_ms = static_cast<double>(uncovered_ns) * 1e-6;
    return out;
}

} // namespace prof
} // namespace b70
