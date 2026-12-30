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
    // Event union is [2, 7] = 5ms; total union is [0, 10] = 10ms -> unclassified = 5ms, uncovered = 0ms.
    CHECK(approx(res.unclassified_span_ms, 5.0));
    CHECK(approx(res.uncovered_gap_ms, 0.0));
    CHECK(gaps.empty());
    CHECK(rows["detail_kern"].launches == 1);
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
}

} // namespace

int main() {
    test_middle_elapsed_span();
    test_leading_and_trailing_spans();
    test_span_only_step();
    test_overlapping_span_kernel_tp();
    test_order_invariance();
    test_invalid_timing_ignored();
    test_legacy_no_span_positive_control();
    std::printf("GRAPHPROF_TIMELINE_CPU_PASS checks=%d\n", g_checks);
    return 0;
}
