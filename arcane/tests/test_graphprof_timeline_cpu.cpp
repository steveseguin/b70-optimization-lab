// Pure host C++20 unit test for Wave-73A GraphProf elapsed GPU span vs uncovered idle gap
// accounting (issue #749). No SYCL, driver, or GPU required.
//
// Build & run on Linux/WSL:
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined -fno-sanitize-recover=all
//       -Iarcane/include/runtime arcane/tests/test_graphprof_timeline_cpu.cpp -o /tmp/test_graphprof_timeline_cpu
//   /tmp/test_graphprof_timeline_cpu

#include "prof_timeline.hpp"

#include <cmath>
#include <cstdio>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int g_checks = 0;

void check_impl(bool cond, const char* expr, int line) {
    ++g_checks;
    if (!cond) {
        throw std::runtime_error(std::string("CHECK failed at line ") + std::to_string(line) + ": " + expr);
    }
}

#define CHECK(expr) check_impl((expr), #expr, __LINE__)

constexpr uint64_t ms(double v) { return static_cast<uint64_t>(v * 1e6); }

bool approx(double a, double b, double tol = 1e-6) {
    return std::fabs(a - b) <= tol;
}

b70::prof::TimelineSample ev(const char* lbl, double a_ms, double b_ms, bool busy = true, bool detail = false) {
    return b70::prof::TimelineSample{lbl, ms(a_ms), ms(b_ms), 0.0, busy, detail, false, true};
}

b70::prof::TimelineSample span(const char* lbl, double a_ms, double b_ms) {
    return b70::prof::TimelineSample{lbl, ms(a_ms), ms(b_ms), 0.0, false, true, true, true};
}

// 1. Middle elapsed span between two events: must NOT be reported as an idle gap.
void test_middle_elapsed_span() {
    std::map<std::string, b70::prof::Row> rows;
    std::map<std::string, b70::prof::SpanRow> spans;
    std::map<std::string, b70::prof::GapRow> gaps;
    auto res = b70::prof::fold_step_timeline({ev("A", 0, 1), span("q_absorb", 1, 9), ev("B", 9, 10)}, rows, spans, gaps);

    CHECK(approx(res.span_ms, 10.0));
    CHECK(approx(res.busy_ms, 2.0));
    CHECK(approx(res.sync_ms, 0.0));
    CHECK(approx(res.unclassified_span_ms, 8.0));
    CHECK(approx(res.uncovered_gap_ms, 0.0));
    CHECK(gaps.empty());
    CHECK(rows["A"].launches == 1 && rows["B"].launches == 1);
    CHECK(rows.count("q_absorb") == 0);
    CHECK(spans["q_absorb"].count == 1 && approx(spans["q_absorb"].ms, 8.0));
}

// 2. Leading and trailing elapsed spans must expand observed GPU envelope.
void test_leading_and_trailing_spans() {
    {
        std::map<std::string, b70::prof::Row> rows;
        std::map<std::string, b70::prof::SpanRow> spans;
        std::map<std::string, b70::prof::GapRow> gaps;
        auto res = b70::prof::fold_step_timeline({span("lead", 0, 8), ev("B", 8, 9)}, rows, spans, gaps);
        CHECK(approx(res.span_ms, 9.0));
        CHECK(approx(res.busy_ms, 1.0));
        CHECK(approx(res.unclassified_span_ms, 8.0));
        CHECK(approx(res.uncovered_gap_ms, 0.0));
        CHECK(gaps.empty());
        CHECK(rows["B"].launches == 1);
    }
    {
        std::map<std::string, b70::prof::Row> rows;
        std::map<std::string, b70::prof::SpanRow> spans;
        std::map<std::string, b70::prof::GapRow> gaps;
        auto res = b70::prof::fold_step_timeline({ev("A", 1, 2), span("trail", 2, 10)}, rows, spans, gaps);
        CHECK(approx(res.span_ms, 9.0));
        CHECK(approx(res.busy_ms, 1.0));
        CHECK(approx(res.unclassified_span_ms, 8.0));
        CHECK(approx(res.uncovered_gap_ms, 0.0));
        CHECK(gaps.empty());
    }
}

// 3. Span-only step has valid gpu_span and 0 launches / 0 busy / 0 idle.
void test_span_only_step() {
    std::map<std::string, b70::prof::Row> rows;
    std::map<std::string, b70::prof::SpanRow> spans;
    std::map<std::string, b70::prof::GapRow> gaps;
    auto res = b70::prof::fold_step_timeline({span("s1", 2, 7), span("s2", 9, 12)}, rows, spans, gaps);
    CHECK(approx(res.span_ms, 10.0));
    CHECK(approx(res.busy_ms, 0.0));
    CHECK(approx(res.unclassified_span_ms, 8.0));
    CHECK(approx(res.uncovered_gap_ms, 2.0));
    CHECK(rows.empty());
    CHECK(gaps.size() == 1 && approx(gaps["s1 -> s2"].ms, 2.0));
}

// 4. Overlapping spans, kernels, and TP sync intervals never double-count.
void test_overlapping_span_kernel_tp() {
    std::map<std::string, b70::prof::Row> rows;
    std::map<std::string, b70::prof::SpanRow> spans;
    std::map<std::string, b70::prof::GapRow> gaps;
    auto res = b70::prof::fold_step_timeline({
        span("outer_span", 0, 10),
        span("inner_span", 1, 6),
        ev("kern", 2, 5, /*busy=*/true),
        ev("tp_sync", 4, 7, /*busy=*/false),
        ev("detail_kern", 4, 6, /*busy=*/false, /*detail=*/true),
    }, rows, spans, gaps);
    CHECK(approx(res.span_ms, 10.0));
    CHECK(approx(res.busy_ms, 3.0));
    CHECK(approx(res.sync_ms, 3.0));
    // Exclusive partitions: busy_union=[2,5]=3ms, sync_excl=[5,7]=2ms (overlap [4,5]=1ms),
    // unclassified=[0,2]U[7,10]=5ms, uncovered=0ms -> 3 + 2 + 5 + 0 = 10ms == span_ms.
    CHECK(approx(res.busy_union_ms, 3.0));
    CHECK(approx(res.sync_union_ms, 3.0));
    CHECK(approx(res.sync_excl_ms, 2.0));
    CHECK(approx(res.busy_sync_overlap_ms, 1.0));
    CHECK(approx(res.busy_overlap_ms, 0.0));
    CHECK(approx(res.unclassified_span_ms, 5.0));
    CHECK(approx(res.uncovered_gap_ms, 0.0));
    CHECK(approx(res.busy_union_ms + res.sync_excl_ms + res.unclassified_span_ms + res.uncovered_gap_ms, res.span_ms));
    CHECK(approx(res.span_ms - res.busy_union_ms, res.sync_excl_ms + res.unclassified_span_ms + res.uncovered_gap_ms));
    CHECK(gaps.empty());
    CHECK(rows["detail_kern"].launches == 1);

    const std::string line = b70::prof::format_summary_line(
        "ov_bs", 1, 1, 10.0, res.span_ms,
        res.busy_ms, res.sync_ms, res.busy_union_ms, res.sync_excl_ms,
        res.busy_overlap_ms, res.busy_sync_overlap_ms,
        res.unclassified_span_ms, res.uncovered_gap_ms, 3, !spans.empty()
    );
    CHECK(line.find("gpu_span=10.000 ms/step | gpu_busy=3.000 ms/step (30.0% of span) | span-busy=7.000 ms/step (tp_sync=2.000 + unclassified_span=5.000 + idle_gaps=0.000)") != std::string::npos);
    CHECK(line.find("raw_sum=(busy=3.000, tp_sync=3.000, busy_overlap=0.000, busy_sync_overlap=1.000)") != std::string::npos);
}

// 4b. Overlapping busy+busy events preserve raw per-label sums while capping exclusive busy union to envelope.
void test_overlapping_busy_busy_and_sync_partitions() {
    std::map<std::string, b70::prof::Row> rows;
    std::map<std::string, b70::prof::SpanRow> spans;
    std::map<std::string, b70::prof::GapRow> gaps;
    auto res = b70::prof::fold_step_timeline({
        ev("k1", 0, 6, /*busy=*/true),
        ev("k2", 2, 8, /*busy=*/true),
        ev("sync1", 7, 10, /*busy=*/false),
        ev("sync2", 9, 11, /*busy=*/false),
        span("tail_span", 10, 14),
    }, rows, spans, gaps);

    // Raw per-label sums preserved: k1=6, k2=6 -> busy_ms=12; sync1=3, sync2=2 -> sync_ms=5.
    CHECK(approx(rows["k1"].ms, 6.0) && approx(rows["k2"].ms, 6.0));
    CHECK(approx(rows["sync1"].ms, 3.0) && approx(rows["sync2"].ms, 2.0));
    CHECK(approx(res.busy_ms, 12.0));
    CHECK(approx(res.sync_ms, 5.0));
    // Exclusive union partition of [0, 14]:
    // busy_union=[0,8]=8ms (busy_overlap=4ms), sync_union=[7,11]=4ms, sync_excl=[8,11]=3ms
    // (busy_sync_overlap=[7,8]=1ms), unclassified=[11,14]=3ms, uncovered=0ms.
    CHECK(approx(res.span_ms, 14.0));
    CHECK(approx(res.busy_union_ms, 8.0));
    CHECK(approx(res.busy_overlap_ms, 4.0));
    CHECK(approx(res.sync_union_ms, 4.0));
    CHECK(approx(res.sync_excl_ms, 3.0));
    CHECK(approx(res.busy_sync_overlap_ms, 1.0));
    CHECK(approx(res.unclassified_span_ms, 3.0));
    CHECK(approx(res.uncovered_gap_ms, 0.0));
    CHECK(approx(res.busy_union_ms + res.sync_excl_ms + res.unclassified_span_ms + res.uncovered_gap_ms, res.span_ms));
    CHECK(res.busy_union_ms <= res.span_ms);

    const std::string line = b70::prof::format_summary_line(
        "ov_bb", 1, 1, 14.0, res.span_ms,
        res.busy_ms, res.sync_ms, res.busy_union_ms, res.sync_excl_ms,
        res.busy_overlap_ms, res.busy_sync_overlap_ms,
        res.unclassified_span_ms, res.uncovered_gap_ms, 4, !spans.empty()
    );
    CHECK(line.find("gpu_span=14.000 ms/step | gpu_busy=8.000 ms/step (57.1% of span) | span-busy=6.000 ms/step (tp_sync=3.000 + unclassified_span=3.000 + idle_gaps=0.000)") != std::string::npos);
    CHECK(line.find("raw_sum=(busy=12.000, tp_sync=5.000, busy_overlap=4.000, busy_sync_overlap=1.000)") != std::string::npos);

    // Pure busy+busy with no spans: exclusive busy union caps at 100.0% of span, never 150%.
    std::map<std::string, b70::prof::Row> r2;
    std::map<std::string, b70::prof::SpanRow> s2;
    std::map<std::string, b70::prof::GapRow> g2;
    auto res2 = b70::prof::fold_step_timeline({ev("a", 0, 6), ev("b", 2, 8)}, r2, s2, g2);
    CHECK(approx(res2.span_ms, 8.0));
    CHECK(approx(res2.busy_ms, 12.0));
    CHECK(approx(res2.busy_union_ms, 8.0));
    CHECK(approx(res2.busy_overlap_ms, 4.0));
    CHECK(approx(res2.sync_excl_ms, 0.0));
    CHECK(approx(res2.unclassified_span_ms, 0.0));
    CHECK(approx(res2.uncovered_gap_ms, 0.0));
    CHECK(approx(res2.busy_union_ms + res2.sync_excl_ms + res2.unclassified_span_ms + res2.uncovered_gap_ms, res2.span_ms));
    const std::string line2 = b70::prof::format_summary_line(
        "ov_bb_nospan", 1, 1, 8.0, res2.span_ms,
        res2.busy_ms, res2.sync_ms, res2.busy_union_ms, res2.sync_excl_ms,
        res2.busy_overlap_ms, res2.busy_sync_overlap_ms,
        res2.unclassified_span_ms, res2.uncovered_gap_ms, 2, false
    );
    CHECK(line2.find("gpu_busy=8.000 ms/step (100.0% of span) | span-busy=0.000 ms/step (tp_sync=0.000 + idle_gaps=0.000)") != std::string::npos);
    CHECK(line2.find("raw_sum=(busy=12.000, tp_sync=0.000, busy_overlap=4.000, busy_sync_overlap=0.000)") != std::string::npos);
}

// 5. Out-of-order records produce identical envelope, unclassified span, and gaps.
void test_order_invariance() {
    std::vector<b70::prof::TimelineSample> ordered = {
        ev("A", 0, 1), span("mid", 2, 8), ev("B", 9, 10),
    };
    std::vector<b70::prof::TimelineSample> shuffled = {
        ev("B", 9, 10), ev("A", 0, 1), span("mid", 2, 8),
    };
    std::map<std::string, b70::prof::Row> r1, r2;
    std::map<std::string, b70::prof::SpanRow> s1, s2;
    std::map<std::string, b70::prof::GapRow> g1, g2;
    auto a = b70::prof::fold_step_timeline(ordered, r1, s1, g1);
    auto b = b70::prof::fold_step_timeline(shuffled, r2, s2, g2);

    CHECK(approx(a.span_ms, 10.0) && approx(b.span_ms, 10.0));
    CHECK(approx(a.unclassified_span_ms, 6.0) && approx(b.unclassified_span_ms, 6.0));
    CHECK(approx(a.uncovered_gap_ms, 2.0) && approx(b.uncovered_gap_ms, 2.0));
    CHECK(g1.size() == 2 && g2.size() == 2);
    CHECK(approx(g1["A -> mid"].ms, 1.0) && approx(g2["A -> mid"].ms, 1.0));
    CHECK(approx(g1["mid -> B"].ms, 1.0) && approx(g2["mid -> B"].ms, 1.0));
}

// 6. Invalid timing (end < start or valid=false) is ignored cleanly without corrupting envelope.
void test_invalid_timing_ignored() {
    std::map<std::string, b70::prof::Row> rows;
    std::map<std::string, b70::prof::SpanRow> spans;
    std::map<std::string, b70::prof::GapRow> gaps;
    b70::prof::TimelineSample inverted{"bad_inv", ms(50), ms(10), 0.0, true, false, false, true};
    b70::prof::TimelineSample invalid_flag{"bad_flag", ms(0), ms(100), 0.0, false, true, true, false};
    b70::prof::TimelineSample zero_len{"zero", ms(5), ms(5), 0.0, true, false, false, true};
    auto res = b70::prof::fold_step_timeline({inverted, invalid_flag, zero_len, ev("ok", 10, 14)}, rows, spans, gaps);

    CHECK(approx(res.span_ms, 4.0));
    CHECK(approx(res.busy_ms, 4.0));
    CHECK(approx(res.unclassified_span_ms, 0.0));
    CHECK(approx(res.uncovered_gap_ms, 0.0));
    CHECK(rows.count("bad_inv") == 0 && spans.count("bad_flag") == 0);
    CHECK(rows["zero"].launches == 1 && rows["ok"].launches == 1);
}

// 7. Legacy no-span positive control: exact legacy gpu_span=10, busy=2, idle_gaps=8, A->B=8, launches=2.
void test_legacy_no_span_positive_control() {
    std::map<std::string, b70::prof::Row> rows;
    std::map<std::string, b70::prof::SpanRow> spans;
    std::map<std::string, b70::prof::GapRow> gaps;
    auto res = b70::prof::fold_step_timeline({ev("A", 0, 1), ev("B", 9, 10)}, rows, spans, gaps);

    CHECK(approx(res.span_ms, 10.0));
    CHECK(approx(res.busy_ms, 2.0));
    CHECK(approx(res.sync_ms, 0.0));
    CHECK(approx(res.unclassified_span_ms, 0.0));
    CHECK(approx(res.uncovered_gap_ms, 8.0));
    CHECK(spans.empty());
    CHECK(gaps.size() == 1 && approx(gaps["A -> B"].ms, 8.0) && gaps["A -> B"].count == 1);
    CHECK(rows["A"].launches == 1 && rows["B"].launches == 1);
    // No-overlap summary preserves exact legacy format without raw_sum suffix.
    const std::string line = b70::prof::format_summary_line(
        "legacy", 1, 1, 10.0, res.span_ms,
        res.busy_ms, res.sync_ms, res.busy_union_ms, res.sync_excl_ms,
        res.busy_overlap_ms, res.busy_sync_overlap_ms,
        res.unclassified_span_ms, res.uncovered_gap_ms, 2, false
    );
    CHECK(line.find("gpu_span=10.000 ms/step | gpu_busy=2.000 ms/step (20.0% of span) | span-busy=8.000 ms/step (tp_sync=0.000 + idle_gaps=8.000) | host_outside_gpu=") != std::string::npos);
    CHECK(line.find("raw_sum=") == std::string::npos);
}

} // namespace

int main() {
    test_middle_elapsed_span();
    test_leading_and_trailing_spans();
    test_span_only_step();
    test_overlapping_span_kernel_tp();
    test_overlapping_busy_busy_and_sync_partitions();
    test_order_invariance();
    test_invalid_timing_ignored();
    test_legacy_no_span_positive_control();
    std::printf("GRAPHPROF_TIMELINE_CPU_PASS checks=%d\n", g_checks);
    return 0;
}
