// Host-only app-47 query-side pruning planner checks:
// g++ -std=c++20 -O2 -Wall -Wextra -fsanitize=address,undefined -fno-sanitize-recover=all tools/test_app47_qprune.cpp -o /tmp/test_app47_qprune && /tmp/test_app47_qprune
#include "../src/live_plan.hpp"
#include <array>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace ink;
static int fails = 0;
#define CHECK(c) do { if (!(c)) { ++fails; std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); } } while (0)

template <class F> static bool throws(F f) {
    try { f(); } catch (const std::exception &) { return true; }
    return false;
}

static App47LiveSpec eligible(int n) {
    App47LiveSpec s{};
    s.ntok = n; s.app = 47; s.n_app = 48; s.physical = 23; s.flash_tile = true;
    return s;
}

static void check_plan(int n) {
    const App47LiveSpec s = eligible(n);
    const int q0 = live_tail_q0(n);
    const App47QPrunePlan p = app47_qprune_plan(s, true, false);
    CHECK(app47_live_q0(s) == q0);
    CHECK(p.q0 == q0 && p.dispatch_n == n);
    CHECK(p.rows == (q0 ? n - q0 : n));
    CHECK(p.pruned() == (q0 > 0));
    if (q0) {
        CHECK(q0 % 8 == 0 && q0 <= n - 7); // the final l_out plus both four-tap state windows are covered
        CHECK(n - q0 >= 7 && n - q0 <= 14); // every suffix residue, without an unaligned attention tile
    }
    const std::array<int, 4> strides = {2304, 3072, 384, 24}; // input, Q/gate, R/Rc, sink
    for (const int stride : strides) {
        std::size_t bytes = 1;
        CHECK(app47_qprune_byte_offset(q0, stride, bytes));
        CHECK(bytes == (std::size_t)q0 * stride * sizeof(float));
        CHECK(app47_qprune_byte_offset(n, stride, bytes));
        CHECK(bytes == (std::size_t)n * stride * sizeof(float));
    }
}

int main() {
    std::vector<int> lengths;
    for (int n = 1; n <= 32; ++n) lengths.push_back(n);
    for (int n = 511; n <= 513; ++n) lengths.push_back(n);
    for (int n = 1023; n <= 1025; ++n) lengths.push_back(n);
    for (int n = 3120; n <= 3127; ++n) lengths.push_back(n);
    lengths.push_back(32768 + 1024);
    lengths.push_back(131072 + 1024);
    for (const int n : lengths) check_plan(n);
    CHECK(live_tail_q0(1024) == 1016);
    CHECK(app47_qprune_plan(eligible(1024), true, false).rows == 8);
    CHECK(app47_qprune_plan(eligible(3127), true, false).q0 == 3120);
    CHECK(app47_qprune_plan(eligible(3127), true, false).rows == 7);

    // Every consumer/observer and fallback guard independently disables both the proof and the upstream slice.
    using Flag = bool App47LiveSpec::*;
    constexpr std::array<Flag, 12> true_guards = {&App47LiveSpec::no_prune, &App47LiveSpec::loop_message,
        &App47LiveSpec::swa, &App47LiveSpec::all_logits, &App47LiveSpec::drafter_features, &App47LiveSpec::drafter_hook,
        &App47LiveSpec::observer, &App47LiveSpec::keep_states, &App47LiveSpec::multi_sequence, &App47LiveSpec::route_stats,
        &App47LiveSpec::dump, &App47LiveSpec::flash_tile}; // flash_tile is reset to false below
    for (std::size_t i = 0; i < true_guards.size(); ++i) {
        App47LiveSpec s = eligible(3127);
        if (i + 1 == true_guards.size()) s.flash_tile = false;
        else s.*(true_guards[i]) = true;
        CHECK(app47_live_q0(s) == 0);
        const auto p = app47_qprune_plan(s, true, false);
        CHECK(!p.pruned() && p.q0 == 0 && p.rows == 3127 && p.dispatch_n == 3127);
    }
    {
        App47LiveSpec s = eligible(3127); s.att_live = false;
        CHECK(app47_live_q0(s) == 0 && !app47_qprune_plan(s, true, false).pruned());
    }
    for (int app = 0; app <= 46; ++app) {
        App47LiveSpec s = eligible(3127); s.app = app;
        CHECK(app47_live_q0(s) == 0 && !app47_qprune_plan(s, true, false).pruned());
    }
    for (const int app : {-1, 48, INT_MAX}) {
        App47LiveSpec s = eligible(3127); s.app = app;
        CHECK(app47_live_q0(s) == 0);
    }
    for (const int napp : {0, 1, 47, 49, INT_MAX}) {
        App47LiveSpec s = eligible(3127); s.n_app = napp;
        CHECK(app47_live_q0(s) == 0);
    }
    for (const int physical : {-1, 0, 22, 24, INT_MAX}) {
        App47LiveSpec s = eligible(3127); s.physical = physical;
        CHECK(app47_live_q0(s) == 0);
    }

    // INK_APP47_QPRUNE=0 and split() retain the incumbent attention proof but force full upstream projections.
    for (const bool enabled : {false, true}) for (const bool split : {false, true}) {
        const App47LiveSpec s = eligible(3127);
        const auto p = app47_qprune_plan(s, enabled, split);
        CHECK(app47_live_q0(s) == 3120);
        CHECK(p.pruned() == (enabled && !split));
        CHECK(p.q0 == (enabled && !split ? 3120 : 0));
        CHECK(p.rows == (enabled && !split ? 7 : 3127) && p.dispatch_n == 3127);
    }
    CHECK(app47_qprune_plan(eligible(3127), true, true).q0 == 0);
    CHECK(app47_qprune_plan(eligible(3127), false, false).q0 == 0);
    for (const int n : {0, -1, INT_MIN}) {
        const App47LiveSpec s = eligible(n);
        const auto p = app47_qprune_plan(s, true, false);
        CHECK(app47_live_q0(s) == 0 && p.q0 == 0 && p.rows == 0 && p.dispatch_n == 0);
    }

    CHECK(live_parse_flag("INK_APP47_QPRUNE", nullptr, true));
    CHECK(!live_parse_flag("INK_APP47_QPRUNE", "0", true));
    CHECK(live_parse_flag("INK_APP47_QPRUNE", "1", false));
    for (const char *v : {"", "00", "01", "2", "-1", "true", " 1", "1 ", "1x"})
        CHECK(throws([&] { live_parse_flag("INK_APP47_QPRUNE", v, true); }));
    unsetenv("INK_APP47_QPRUNE"); unsetenv("INK_NO_PRUNE");
    CHECK(live_env_flag("INK_APP47_QPRUNE", true) && !live_env_flag("INK_NO_PRUNE", false));
    setenv("INK_APP47_QPRUNE", "0", 1); setenv("INK_NO_PRUNE", "0", 1);
    CHECK(!app47_qprune_plan(eligible(3127), live_env_flag("INK_APP47_QPRUNE", true), false).pruned());
    setenv("INK_APP47_QPRUNE", "1", 1); setenv("INK_NO_PRUNE", "1", 1);
    {
        App47LiveSpec s = eligible(3127); s.no_prune = live_env_flag("INK_NO_PRUNE", false);
        CHECK(!app47_qprune_plan(s, live_env_flag("INK_APP47_QPRUNE", true), false).pruned());
    }
    setenv("INK_APP47_QPRUNE", "bad", 1);
    CHECK(throws([] { (void)live_env_flag("INK_APP47_QPRUNE", true); }));
    setenv("INK_NO_PRUNE", "bad", 1);
    CHECK(throws([] { (void)live_env_flag("INK_NO_PRUNE", false); }));
    unsetenv("INK_APP47_QPRUNE"); unsetenv("INK_NO_PRUNE");

    std::size_t bytes = 99;
    CHECK(!app47_qprune_byte_offset(-1, 3072, bytes) && bytes == 0);
    bytes = 99; CHECK(!app47_qprune_byte_offset(1, 0, bytes) && bytes == 0);
    bytes = 99; CHECK(!app47_qprune_byte_offset(1, -1, bytes) && bytes == 0);
    bytes = 99; CHECK(!app47_qprune_byte_offset(INT64_MAX, INT64_MAX, bytes) && bytes == 0);
    CHECK(app47_qprune_byte_offset(0, 3072, bytes) && bytes == 0);
    if constexpr (sizeof(std::size_t) >= 8) {
        CHECK(app47_qprune_byte_offset(INT_MAX, 1, bytes) && bytes == (std::size_t)INT_MAX * sizeof(float));
        CHECK(app47_qprune_byte_offset(INT_MAX, INT_MAX, bytes) &&
              bytes == (std::size_t)INT_MAX * (std::size_t)INT_MAX * sizeof(float));
        CHECK(!app47_qprune_byte_offset(INT64_MAX, INT64_MAX - 1, bytes) && bytes == 0);
    }

    if (fails) std::printf("test_app47_qprune: %d checks failed\n", fails);
    else std::printf("app47_qprune: PASS (%zu prompt geometries, all guards, strict env and checked offsets)\n", lengths.size());
    return fails != 0;
}
