#pragma once

// Pure-host GPU profiling timeline interval-union & gap accounting (issue #749).
// Shared between ProfAccum in device.hpp and pure-host C++20 unit tests without SYCL.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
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
    double busy_ms = 0.0;              // raw sum of busy kernel events
    double sync_ms = 0.0;              // raw sum of TP-sync events
    double busy_union_ms = 0.0;        // exclusive union duration of busy kernel intervals
    double sync_union_ms = 0.0;        // union duration of TP-sync intervals
    double sync_excl_ms = 0.0;         // TP-sync coverage outside busy_union_ms
    double busy_sync_overlap_ms = 0.0; // overlap between busy_union and sync_union
    double busy_overlap_ms = 0.0;      // excess of raw busy_ms over busy_union_ms (concurrent busy kernels)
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
    std::vector<detail::Interval> busy_cov;
    std::vector<detail::Interval> sync_cov;
    all_cov.reserve(samples.size());
    event_cov.reserve(samples.size());
    busy_cov.reserve(samples.size());
    sync_cov.reserve(samples.size());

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
            if (s.count_in_busy) {
                busy_cov.push_back(iv);
            } else {
                sync_cov.push_back(iv);
            }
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
    const uint64_t busy_union_ns = detail::union_duration_ns(busy_cov);
    const uint64_t sync_union_ns = detail::union_duration_ns(sync_cov);
    const uint64_t sync_excl_ns = (covered_event_ns > busy_union_ns) ? (covered_event_ns - busy_union_ns) : 0;
    const uint64_t busy_sync_ov_ns =
        (busy_union_ns + sync_union_ns > covered_event_ns) ? (busy_union_ns + sync_union_ns - covered_event_ns) : 0;
    const uint64_t unclassified_ns = (covered_all_ns > covered_event_ns) ? (covered_all_ns - covered_event_ns) : 0;
    const uint64_t uncovered_ns = (envelope_ns > covered_all_ns) ? (envelope_ns - covered_all_ns) : 0;

    out.busy_union_ms = static_cast<double>(busy_union_ns) * 1e-6;
    out.sync_union_ms = static_cast<double>(sync_union_ns) * 1e-6;
    out.sync_excl_ms = static_cast<double>(sync_excl_ns) * 1e-6;
    out.busy_sync_overlap_ms = static_cast<double>(busy_sync_ov_ns) * 1e-6;
    out.busy_overlap_ms = std::max(0.0, out.busy_ms - out.busy_union_ms);
    out.span_ms = static_cast<double>(envelope_ns) * 1e-6;
    out.unclassified_span_ms = static_cast<double>(unclassified_ns) * 1e-6;
    out.uncovered_gap_ms = static_cast<double>(uncovered_ns) * 1e-6;
    return out;
}

// Format the headline [B70_PROF:<tag>] summary line so that exclusive partitions
// (gpu_busy_union + tp_sync_excl + unclassified_span + idle_gaps) always sum strictly
// to gpu_span, while preserving exact legacy output when there is no event overlap
// and surfacing raw per-label sums + overlap breakdown whenever overlap occurs (#749).
inline std::string format_summary_line(
    const std::string& tag,
    long steps,
    long total_tokens,
    double wall_ms,
    double span_ms,
    double busy_raw_ms,
    double sync_raw_ms,
    double busy_union_ms,
    double sync_excl_ms,
    double busy_overlap_ms,
    double busy_sync_overlap_ms,
    double unclassified_span_ms,
    double uncovered_gap_ms,
    long total_launches,
    bool has_spans
) {
    const double inv_s = steps > 0 ? (1.0 / static_cast<double>(steps)) : 0.0;
    const double toks_per_step = static_cast<double>(total_tokens) * inv_s;
    const double inv_t = total_tokens > 0 ? (1.0 / static_cast<double>(total_tokens)) : inv_s;
    const double span_minus_busy = std::max(0.0, span_ms - busy_union_ms);
    const double host_out_ms = std::max(0.0, wall_ms - span_ms);
    const double busy_pct = span_ms > 0.0 ? (100.0 * busy_union_ms / span_ms) : 0.0;
    const bool has_overlap =
        (busy_overlap_ms > 1e-6) ||
        (busy_sync_overlap_ms > 1e-6) ||
        (std::fabs(busy_raw_ms - busy_union_ms) > 1e-6) ||
        (std::fabs(sync_raw_ms - sync_excl_ms) > 1e-6);

    char buf[768];
    if (has_overlap) {
        if (has_spans || unclassified_span_ms > 0.0) {
            std::snprintf(
                buf, sizeof(buf),
                "\n[B70_PROF:%s] steps=%ld tokens=%ld (%.2f tok/step) | "
                "wall=%.3f ms/step (%.3f ms/tok) | gpu_span=%.3f ms/step | gpu_busy=%.3f ms/step (%.1f%% of span) | "
                "span-busy=%.3f ms/step (tp_sync=%.3f + unclassified_span=%.3f + idle_gaps=%.3f) | "
                "raw_sum=(busy=%.3f, tp_sync=%.3f, busy_overlap=%.3f, busy_sync_overlap=%.3f) | "
                "host_outside_gpu=%.3f ms/step | launches=%.1f/step\n",
                tag.c_str(), steps, total_tokens, toks_per_step,
                wall_ms * inv_s, wall_ms * inv_t,
                span_ms * inv_s, busy_union_ms * inv_s, busy_pct,
                span_minus_busy * inv_s, sync_excl_ms * inv_s, unclassified_span_ms * inv_s, uncovered_gap_ms * inv_s,
                busy_raw_ms * inv_s, sync_raw_ms * inv_s, busy_overlap_ms * inv_s, busy_sync_overlap_ms * inv_s,
                host_out_ms * inv_s,
                static_cast<double>(total_launches) * inv_s
            );
        } else {
            std::snprintf(
                buf, sizeof(buf),
                "\n[B70_PROF:%s] steps=%ld tokens=%ld (%.2f tok/step) | "
                "wall=%.3f ms/step (%.3f ms/tok) | gpu_span=%.3f ms/step | gpu_busy=%.3f ms/step (%.1f%% of span) | "
                "span-busy=%.3f ms/step (tp_sync=%.3f + idle_gaps=%.3f) | "
                "raw_sum=(busy=%.3f, tp_sync=%.3f, busy_overlap=%.3f, busy_sync_overlap=%.3f) | "
                "host_outside_gpu=%.3f ms/step | launches=%.1f/step\n",
                tag.c_str(), steps, total_tokens, toks_per_step,
                wall_ms * inv_s, wall_ms * inv_t,
                span_ms * inv_s, busy_union_ms * inv_s, busy_pct,
                span_minus_busy * inv_s, sync_excl_ms * inv_s, uncovered_gap_ms * inv_s,
                busy_raw_ms * inv_s, sync_raw_ms * inv_s, busy_overlap_ms * inv_s, busy_sync_overlap_ms * inv_s,
                host_out_ms * inv_s,
                static_cast<double>(total_launches) * inv_s
            );
        }
    } else if (has_spans || unclassified_span_ms > 0.0) {
        std::snprintf(
            buf, sizeof(buf),
            "\n[B70_PROF:%s] steps=%ld tokens=%ld (%.2f tok/step) | "
            "wall=%.3f ms/step (%.3f ms/tok) | gpu_span=%.3f ms/step | gpu_busy=%.3f ms/step (%.1f%% of span) | "
            "span-busy=%.3f ms/step (tp_sync=%.3f + unclassified_span=%.3f + idle_gaps=%.3f) | host_outside_gpu=%.3f ms/step | launches=%.1f/step\n",
            tag.c_str(), steps, total_tokens, toks_per_step,
            wall_ms * inv_s, wall_ms * inv_t,
            span_ms * inv_s, busy_union_ms * inv_s, busy_pct,
            span_minus_busy * inv_s, sync_excl_ms * inv_s, unclassified_span_ms * inv_s, uncovered_gap_ms * inv_s,
            host_out_ms * inv_s,
            static_cast<double>(total_launches) * inv_s
        );
    } else {
        std::snprintf(
            buf, sizeof(buf),
            "\n[B70_PROF:%s] steps=%ld tokens=%ld (%.2f tok/step) | "
            "wall=%.3f ms/step (%.3f ms/tok) | gpu_span=%.3f ms/step | gpu_busy=%.3f ms/step (%.1f%% of span) | "
            "span-busy=%.3f ms/step (tp_sync=%.3f + idle_gaps=%.3f) | host_outside_gpu=%.3f ms/step | launches=%.1f/step\n",
            tag.c_str(), steps, total_tokens, toks_per_step,
            wall_ms * inv_s, wall_ms * inv_t,
            span_ms * inv_s, busy_union_ms * inv_s, busy_pct,
            span_minus_busy * inv_s, sync_excl_ms * inv_s, uncovered_gap_ms * inv_s,
            host_out_ms * inv_s,
            static_cast<double>(total_launches) * inv_s
        );
    }
    return std::string(buf);
}

} // namespace prof
} // namespace b70
