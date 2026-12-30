// Muse Glimmer Wave-2AE Track B pure-CPU gate: StepKCalib + WindowBypassPolicy + env parsers,
// plus Wave-2AI Track A bal_m16_q4k eligibility / policy override / rollback predicates.
// Pure host C++20. Project headers: muse_glimmer_dflash_host.hpp, muse_glimmer_graph.hpp (B70_SHARED_HOST_ONLY).
// Build & run (from repo root):
//   g++ -O2 -std=c++20 -Wall -Wextra -DB70_SHARED_HOST_ONLY -Iarcane/include -Iarcane/include/runtime -Iarcane/include/loaders -Iarcane/include/kernels/dpas arcane/tests/test_muse_2ae_policy_bypass_cpu.cpp -o /tmp/test_muse_2ae_cpu
//   timeout 60 /tmp/test_muse_2ae_cpu
#ifndef B70_SHARED_HOST_ONLY
#define B70_SHARED_HOST_ONLY 1
#endif
#include "../src/models/muse_glimmer_dflash_host.hpp"
#include "../src/models/muse_glimmer_graph.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace df2 = b70::muse::df2;

namespace {
int checks = 0, failures = 0;

void check(bool ok, const std::string& what) {
    ++checks;
    if (ok) return;
    if (++failures <= 80) std::printf("FAIL %s\n", what.c_str());
}

bool near(float a, float b, float eps = 1e-4f) { return std::fabs(a - b) <= eps; }

uint32_t lcg_state = 0x12345678u;
int32_t next_rand(int32_t lo, int32_t hi) {
    lcg_state = lcg_state * 1664525u + 1013904223u;
    const uint32_t span = uint32_t(hi - lo + 1);
    return lo + int32_t(lcg_state % span);
}

std::vector<int32_t> random_hist(int n) {
    std::vector<int32_t> v(size_t(n), 0);
    for (auto& x : v) x = next_rand(1000, 90000);
    return v;
}

// Block of pairwise-distinct high-band tokens (never collides with filler in [1000, 90000)).
std::vector<int32_t> make_block(int32_t first, int n = 40) {
    std::vector<int32_t> b(size_t(n), 0);
    for (int i = 0; i < n; ++i) b[size_t(i)] = first + i;
    return b;
}

void plant_block(std::vector<int32_t>& v, size_t p0, const std::vector<int32_t>& b) {
    for (size_t i = 0; i < b.size(); ++i) v[p0 + i] = b[i];
}

bool head_all_cleared(const df2::WindowBypassPolicy& p) {
    for (int32_t v : p.head_)
        if (v != -1) return false;
    return true;
}

void test_env_parsers() {
    using df2::parse_pl_bypass_env;
    using df2::parse_pl_bypass_threshold;
    using df2::parse_stepk_calib_env;

    check(!parse_stepk_calib_env(nullptr), "stepk env nullptr default OFF");
    check(!parse_stepk_calib_env(""), "stepk env empty default OFF");
    check(!parse_stepk_calib_env("0"), "stepk env 0 OFF");
    check(parse_stepk_calib_env("1"), "stepk env 1 ON");
    check(parse_stepk_calib_env("true"), "stepk env true ON");
    check(parse_stepk_calib_env("TRUE"), "stepk env TRUE ON");
    check(!parse_stepk_calib_env("false"), "stepk env false OFF");
    check(!parse_stepk_calib_env("2"), "stepk env 2 OFF");
    check(!parse_stepk_calib_env("-1"), "stepk env -1 OFF");
    check(!parse_stepk_calib_env(" 1"), "stepk env leading space OFF");
    check(!parse_stepk_calib_env("abc"), "stepk env junk OFF");

    check(parse_pl_bypass_env(nullptr), "bypass env nullptr default ON");
    check(parse_pl_bypass_env(""), "bypass env empty default ON");
    check(parse_pl_bypass_env("auto") && parse_pl_bypass_env("AUTO"), "bypass env auto ON");
    check(!parse_pl_bypass_env("false") && !parse_pl_bypass_env("2") && !parse_pl_bypass_env("junk"), "bypass env false/unknown OFF");
    check(!parse_pl_bypass_env("0"), "bypass env 0 OFF");
    check(parse_pl_bypass_env("1"), "bypass env 1 ON");
    check(!parse_pl_bypass_env("no"), "bypass env no OFF");
    check(!parse_pl_bypass_env("off"), "bypass env off OFF");
    check(parse_pl_bypass_env("YES"), "bypass env YES ON");

    check(parse_pl_bypass_threshold(nullptr, 8, 1, 15) == 8, "threshold nullptr -> def");
    check(parse_pl_bypass_threshold("", 8, 1, 15) == 8, "threshold empty -> def");
    check(parse_pl_bypass_threshold("0", 8, 1, 15) == 8, "threshold 0 (non-positive) -> def");
    check(parse_pl_bypass_threshold("-4", 8, 1, 15) == 8, "threshold negative -> def");
    check(parse_pl_bypass_threshold("abc", 8, 1, 15) == 8, "threshold junk -> def");
    check(parse_pl_bypass_threshold("8x", 8, 1, 15) == 8, "threshold trailing text -> def");
    check(parse_pl_bypass_threshold(" 8", 8, 1, 15) == 8, "threshold leading space -> def");
    check(parse_pl_bypass_threshold("99999999999999999999999", 8, 1, 15) == 8, "threshold ERANGE -> def");
    check(parse_pl_bypass_threshold("1", 8, 4, 15) == 4, "threshold below min clamps to min");
    check(parse_pl_bypass_threshold("50", 8, 1, 15) == 15, "threshold above max clamps to max");
    check(parse_pl_bypass_threshold("15", 8, 1, 15) == 15, "threshold max exact");
    check(parse_pl_bypass_threshold("5", 8, 1, 15) == 5, "threshold in-range");
    check(parse_pl_bypass_threshold("3", 3, 1, 15) == 3, "threshold STAY=3 value");
}

void test_stepk_priors_and_bin() {
    df2::StepKCalib c;
    for (int b = 0; b < df2::StepKCalib::kBins; ++b)
        for (int j = 1; j < df2::StepKCalib::kMaxK; ++j)
            check(c.p_acc[j][b] < c.p_acc[j - 1][b], "p_acc prior strictly decreasing in depth j");
    for (int j = 0; j < df2::StepKCalib::kMaxK; ++j)
        for (int b = 1; b < df2::StepKCalib::kBins; ++b)
            check(c.p_acc[j][b] >= c.p_acc[j][b - 1], "p_acc prior non-decreasing in rate bin b");
    for (int k = 2; k <= df2::StepKCalib::kMaxK; ++k)
        check(c.cost_ms[k] > c.cost_ms[k - 1], "cost_ms prior monotonically rising 1..15");
    check(c.switches == 0, "initial switches 0");
    check(c.gear_steps[0] == 0 && c.gear_steps[1] == 0 && c.gear_steps[2] == 0, "initial gear_steps 0");
    for (int k = 0; k <= df2::StepKCalib::kMaxK; ++k) check(c.cost_n[k] == 0, "initial cost_n 0");

    c.ema_rate = 0.f;
    check(c.bin() == 0, "bin at ema_rate 0");
    c.ema_rate = 1.f;
    check(c.bin() == df2::StepKCalib::kBins - 1, "bin clamped at ema_rate 1");
    c.ema_rate = 3.5f;
    check(c.bin() == df2::StepKCalib::kBins - 1, "bin upper clamp");
    c.ema_rate = -0.5f;
    check(c.bin() == 0, "bin lower clamp");
}

void test_stepk_updates_and_guards() {
    df2::StepKCalib c;
    const int b0 = c.bin();
    const float prev_p0 = c.p_acc[0][b0], prev_p4 = c.p_acc[4][b0], prev_p6 = c.p_acc[6][b0];
    const float prev_ema = c.ema_rate;

    // n_draft=10, keep=4: j<4 -> 1.0, j==4 -> 0.0, j=6 untouched. Rate target 0.4 (< prior 0.45).
    c.observe_and_pick(10, 4, 5.0, 5.0, 1, 15, true);
    check(near(c.p_acc[0][b0], prev_p0 + 0.15f * (1.f - prev_p0)), "p_acc[j<keep] EWMA toward 1");
    check(near(c.p_acc[4][b0], prev_p4 + 0.15f * (0.f - prev_p4)), "p_acc[j==keep] EWMA toward 0");
    check(near(c.p_acc[6][b0], prev_p6), "p_acc[j>keep] untouched");
    check(c.ema_rate < prev_ema && near(c.ema_rate, prev_ema + 0.1f * (0.4f - prev_ema)), "ema_rate moves toward keep/n");

    // keep == n_draft: all j < n_draft updated toward 1, j == n_draft untouched.
    df2::StepKCalib full;
    const float p9_before = full.p_acc[9][full.bin()];
    const float p10_before = full.p_acc[10][full.bin()];
    full.observe_and_pick(10, 10, 3.0, 4.0, 1, 15, true);
    check(near(full.p_acc[9][b0], p9_before + 0.15f * (1.f - p9_before)), "keep==n_draft updates j=n_draft-1 as 1.0");
    check(full.p_acc[10][b0] == p10_before, "keep==n_draft leaves j=n_draft untouched");

    // keep > n_draft clamps rate to 1 and does not write out of bounds.
    df2::StepKCalib over;
    const float over_p14 = over.p_acc[14][over.bin()];
    over.observe_and_pick(3, 20, 2.0, 3.0, 1, 15, true);
    check(near(over.ema_rate, 0.45f + 0.1f * (1.0f - 0.45f)), "keep>n_draft rate clamped to 1");
    check(over.p_acc[14][over.bin()] == over_p14, "keep>n_draft leaves high j untouched");

    // Invalid inputs leave all model state untouched, but still return a valid K in [lo, hi].
    df2::StepKCalib g;
    g.observe_and_pick(8, 5, 4.0, 4.0, 1, 15, true);
    const df2::StepKCalib snap = g;
    const int bad_nd[] = {0, -3, 16, 100};
    for (int nd : bad_nd) {
        const int k = g.observe_and_pick(nd, 3, 4.0, 4.0, 2, 14, true);
        check(k >= 2 && k <= 14, "invalid n_draft still returns K in [lo,hi]");
    }
    g.observe_and_pick(8, -1, 4.0, 4.0, 2, 14, true);
    check(std::memcmp(g.p_acc, snap.p_acc, sizeof(g.p_acc)) == 0, "invalid inputs leave p_acc unchanged");
    check(std::memcmp(g.cost_ms, snap.cost_ms, sizeof(g.cost_ms)) == 0, "invalid inputs leave cost_ms unchanged");
    check(std::memcmp(g.cost_n, snap.cost_n, sizeof(g.cost_n)) == 0, "invalid inputs leave cost_n unchanged");
    check(g.ema_rate == snap.ema_rate, "invalid inputs leave ema_rate unchanged");

    // Bad timing skips only cost update; acceptance and rate updates still apply.
    const float cost_before_bad_t = g.cost_ms[8];
    const int cn_before_bad_t = g.cost_n[8];
    const int b_before = g.bin();
    const float p_before_bad_t = g.p_acc[0][b_before];
    g.observe_and_pick(8, 8, 0.05, 0.0, 1, 15, true);
    g.observe_and_pick(8, 8, 0.0, 0.0, 1, 15, true);
    g.observe_and_pick(8, 8, -2.0, 0.0, 1, 15, true);
    g.observe_and_pick(8, 8, std::numeric_limits<double>::quiet_NaN(), 1.0, 1, 15, true);
    g.observe_and_pick(8, 8, 1.0, std::numeric_limits<double>::infinity(), 1, 15, true);
    check(near(g.cost_ms[8], cost_before_bad_t) && g.cost_n[8] == cn_before_bad_t, "non-finite/<=0.05ms cost ignored");
    check(g.p_acc[0][b_before] > p_before_bad_t, "p_acc still updates when timing sample is invalid");
}

void test_stepk_cost_and_bands() {
    df2::StepKCalib c;
    c.observe_and_pick(5, 2, 6.0, 4.0, 1, 15, false);   // total 10 -> first sample
    check(near(c.cost_ms[5], 10.f) && c.cost_n[5] == 1, "cost first sample initialized");
    c.observe_and_pick(5, 2, 7.0, 7.0, 1, 15, false);   // total 14 -> running mean (10+14)/2 = 12
    check(near(c.cost_ms[5], 12.f) && c.cost_n[5] == 2, "cost running mean at n=2");
    c.observe_and_pick(5, 2, 10.0, 8.0, 1, 15, false);  // total 18 -> (12*2+18)/3 = 14
    check(near(c.cost_ms[5], 14.f) && c.cost_n[5] == 3, "cost running mean at n=3");
    c.observe_and_pick(5, 2, 5.0, 5.0, 1, 15, false);   // total 10, cn>=3 -> 0.8*14+0.2*10 = 13.2
    check(near(c.cost_ms[5], 13.2f) && c.cost_n[5] == 4, "cost EWMA alpha=0.2 at cn>=3");

    // Tile-band propagation: measuring n_draft=4 fills cost_n==0 buckets in 1..7 only.
    df2::StepKCalib b;
    float prior_cost[16];
    for (int k = 0; k <= 15; ++k) prior_cost[k] = b.cost_ms[k];
    b.observe_and_pick(4, 3, 5.0, 3.0, 1, 15, false);   // total = 8 ms
    check(near(b.cost_ms[4], 8.f) && b.cost_n[4] == 1, "band source bucket updated");
    for (int k = 1; k <= 7; ++k) {
        if (k == 4) continue;
        check(b.cost_n[k] == 0, "propagated bucket keeps cost_n==0");
        check(near(b.cost_ms[k], 8.f * (prior_cost[k] / prior_cost[4])), "band 1..7 unmeasured bucket propagated");
    }
    for (int k = 8; k <= 15; ++k)
        check(b.cost_ms[k] == prior_cost[k], "other tile band 8..15 untouched by K=4 measurement");

    float band7_after[8];
    for (int k = 1; k <= 7; ++k) band7_after[k] = b.cost_ms[k];
    b.observe_and_pick(12, 8, 14.0, 6.0, 1, 15, false); // total = 20 ms in band 8..15
    for (int k = 1; k <= 7; ++k)
        check(b.cost_ms[k] == band7_after[k], "band 1..7 untouched by K=12 measurement");
    for (int k = 8; k <= 15; ++k) {
        if (k == 12) continue;
        check(b.cost_n[k] == 0 && near(b.cost_ms[k], 20.f * (prior_cost[k] / prior_cost[12])),
              "band 8..15 unmeasured bucket propagated");
    }
}

void test_stepk_exploration_and_hysteresis() {
    df2::StepKCalib e;
    e.cost_n[3] = 5;
    e.cost_n[7] = 5;
    e.cost_n[15] = 0;
    e.cur_k = 7;
    // Just ran K=7 (n_draft=7 measured now); K=15 still unmeasured -> explore 15.
    const int picked = e.observe_and_pick(7, 6, 4.0, 6.0, 1, 15, true);
    check(picked == 15 && e.cur_k == 15, "exploration picks unmeasured gear 15");

    // Exploration restricted to allowed [lo, hi]: only 3 allowed and unmeasured -> picks 3.
    df2::StepKCalib e2;
    e2.cost_n[7] = 0;
    e2.cost_n[15] = 0;
    check(e2.observe_and_pick(3, 2, 2.0, 3.0, 2, 5, true) == 3, "exploration filters gears to [lo,hi]");

    // Hysteresis: pure selection via invalid n_draft=0 (no observation mutation).
    df2::StepKCalib h;
    for (int k = 0; k <= 15; ++k) h.cost_n[k] = 10;
    h.ema_rate = 0.f;  // bin 0
    for (int j = 0; j < 15; ++j) h.p_acc[j][0] = 0.5f;
    h.cost_ms[7] = 10.f;
    h.cost_ms[15] = 100.f;
    float num3 = 1.f, surv = 1.f;
    for (int j = 0; j < 3; ++j) { surv *= h.p_acc[j][0]; num3 += surv; }
    float num7 = 1.f;
    surv = 1.f;
    for (int j = 0; j < 7; ++j) { surv *= h.p_acc[j][0]; num7 += surv; }
    const float score7 = num7 / h.cost_ms[7];
    h.cur_k = 7;
    h.switches = 0;

    h.cost_ms[3] = num3 / (score7 * 1.010f);
    check(h.observe_and_pick(0, 0, 0, 0, 1, 15, true) == 7, "1.010x win held by hysteresis");
    check(h.switches == 0, "no switch counted below 1.015x");

    h.cost_ms[3] = num3 / (score7 * 1.014f);
    check(h.observe_and_pick(0, 0, 0, 0, 1, 15, true) == 7, "1.014x win held by hysteresis");

    h.cost_ms[3] = num3 / (score7 * 1.030f);
    check(h.observe_and_pick(0, 0, 0, 0, 1, 15, true) == 3, "1.030x win beats hysteresis");
    check(h.switches == 1 && h.gear_steps[0] == 1, "switch count and gear_steps[0] incremented");
    check(h.observe_and_pick(0, 0, 0, 0, 1, 15, true) == 3, "stays on new gear once settled");

    h.cur_k = 15;
    check(h.observe_and_pick(0, 0, 0, 0, 1, 7, true) == 3, "cur_k outside [lo,hi] replaced without hysteresis");

    // Non-discrete mode considers all K; discrete fallback when range excludes {3,7,15}.
    df2::StepKCalib nd;
    for (int k = 0; k <= 15; ++k) nd.cost_n[k] = 5;
    for (int j = 0; j < 15; ++j)
        for (int b = 0; b < 9; ++b) nd.p_acc[j][b] = (j == 5 ? 0.95f : 0.05f);
    nd.ema_rate = 0.f;
    for (int k = 1; k <= 15; ++k) nd.cost_ms[k] = (k == 6 ? 1.0f : 20.0f);
    check(nd.observe_and_pick(0, 0, 0, 0, 4, 9, false) == 6, "non-discrete mode picks best integer K in [lo,hi]");
    const int kd = nd.observe_and_pick(0, 0, 0, 0, 4, 6, true);
    check(kd >= 4 && kd <= 6, "discrete mode with no gear in [4,6] falls back into [lo,hi]");
    const int kout = nd.observe_and_pick(0, 0, 0, 0, 0, 0, true);
    check(kout >= 1 && kout <= 15, "degenerate [lo,hi] clamped to valid K");

    // Audit fixes: negative individual timing rejected, huge ema_rate safe in bin(), non-gear cur_k replaced without hysteresis,
    // and repeated keep=0 updates survival product properly.
    df2::StepKCalib neg;
    neg.observe_and_pick(7, 2, -2.0, 5.0, 3, 15, true);
    check(neg.cost_n[7] == 0, "negative draft_ms rejected even when sum > 0.05");
    neg.ema_rate = 1e20f;
    check(neg.bin() == df2::StepKCalib::kBins - 1, "huge finite ema_rate clamped before int conversion");
    df2::StepKCalib ng;
    for (int k = 0; k <= 15; ++k) ng.cost_n[k] = 5;
    ng.cur_k = 5;  // not in {3, 7, 15}
    const int ng_pick = ng.observe_and_pick(0, 0, 0, 0, 3, 15, true);
    check(ng_pick == 3 || ng_pick == 7 || ng_pick == 15, "non-gear cur_k snapped to allowed gear");
    df2::StepKCalib z0;
    for (int t = 0; t < 20; ++t) z0.observe_and_pick(15, 0, 5.0, 45.0, 3, 15, true);
    check(z0.score_k(15, z0.bin()) < z0.score_k(3, z0.bin()) * 1.05f, "repeated keep=0 does not linearly inflate K=15");
}

void test_stepk_resets() {
    df2::StepKCalib c, fresh;
    c.observe_and_pick(15, 9, 8.0, 9.0, 1, 15, false);
    c.observe_and_pick(3, 2, 4.0, 5.0, 1, 15, false);
    c.p_acc[2][2] = 0.123f;
    c.switches = 4;
    c.gear_steps[0] = 3;
    c.gear_steps[1] = 2;
    c.gear_steps[2] = 7;
    c.cur_k = 15;

    float p_saved[df2::StepKCalib::kMaxK][df2::StepKCalib::kBins];
    float c_saved[df2::StepKCalib::kMaxK + 1];
    int cn_saved[df2::StepKCalib::kMaxK + 1];
    std::memcpy(p_saved, c.p_acc, sizeof(p_saved));
    std::memcpy(c_saved, c.cost_ms, sizeof(c_saved));
    std::memcpy(cn_saved, c.cost_n, sizeof(cn_saved));

    c.reset_session();
    check(std::memcmp(p_saved, c.p_acc, sizeof(p_saved)) == 0, "reset_session keeps learned p_acc");
    check(std::memcmp(c_saved, c.cost_ms, sizeof(c_saved)) == 0, "reset_session keeps cost_ms");
    check(std::memcmp(cn_saved, c.cost_n, sizeof(cn_saved)) == 0, "reset_session keeps cost_n");
    check(c.ema_rate == fresh.ema_rate && c.cur_k == fresh.cur_k, "reset_session resets ema_rate and cur_k");
    check(c.switches == 0 && c.gear_steps[0] == 0 && c.gear_steps[1] == 0 && c.gear_steps[2] == 0,
          "reset_session resets switches and gear_steps");

    c.reset_all();
    check(std::memcmp(fresh.p_acc, c.p_acc, sizeof(fresh.p_acc)) == 0, "reset_all resets p_acc priors");
    check(std::memcmp(fresh.cost_ms, c.cost_ms, sizeof(fresh.cost_ms)) == 0, "reset_all resets cost_ms priors");
    for (int k = 0; k <= 15; ++k) check(c.cost_n[k] == 0, "reset_all zeroes cost_n");
}

void test_is_boilerplate() {
    using BP = df2::WindowBypassPolicy;
    const int vocab = 202048;
    check(BP::is_boilerplate(nullptr, 8, vocab), "null seq is boilerplate");
    const int32_t aaa[12] = {7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7};
    check(BP::is_boilerplate(aaa, 12, vocab), "AAAA rejected");
    const int32_t abab[12] = {7, 9, 7, 9, 7, 9, 7, 9, 7, 9, 7, 9};
    check(BP::is_boilerplate(abab, 12, vocab), "period-2 ABAB rejected (<3 distinct)");
    const int32_t two_dist[8] = {5, 6, 5, 6, 5, 6, 5, 6};
    check(BP::is_boilerplate(two_dist, 8, vocab), "2 distinct rejected");
    const int32_t skewed[12] = {1, 1, 1, 1, 1, 1, 1, 2, 3, 2, 3, 2};  // token 1 count 7 > 12/2
    check(BP::is_boilerplate(skewed, 12, vocab), "max token count > len/2 rejected");
    const int32_t balanced[12] = {1, 1, 1, 1, 1, 1, 2, 3, 4, 5, 6, 7};  // max 6 <= 6, distinct 7
    check(!BP::is_boilerplate(balanced, 12, vocab), "max count == len/2 with >=3 distinct accepted");
    const int32_t clean[10] = {101, 102, 103, 104, 105, 106, 107, 108, 109, 110};
    check(!BP::is_boilerplate(clean, 10, vocab), "clean 10 distinct tokens accepted");

    const int32_t two_sp[10] = {200000, 101, 102, 200001, 103, 104, 105, 106, 107, 108};
    check(BP::is_boilerplate(two_sp, 10, vocab), ">=2 special tokens rejected");
    const int32_t one_sp[10] = {200000, 101, 102, 103, 104, 105, 106, 107, 108, 109};
    check(!BP::is_boilerplate(one_sp, 10, vocab), "single special token allowed when in-vocab");
    const int32_t oov[10] = {101, 102, 202048, 103, 104, 105, 106, 107, 108, 109};
    check(BP::is_boilerplate(oov, 10, vocab), "token == vocab_size rejected");
    check(!BP::is_boilerplate(oov, 10, 0), "vocab_size<=0 disables upper-bound check");
    const int32_t neg_pic[10] = {101, 102, -3, 103, 104, 105, 106, 107, 108, 109};
    check(BP::is_boilerplate(neg_pic, 10, vocab), "negative (picture) token rejected");
}

void test_bypass_window_and_copy() {
    using BP = df2::WindowBypassPolicy;
    const int vocab = 202048;
    BP p;
    check(p.enter_len == 8 && p.stay_len == 3 && p.ring_window == 2048 && p.max_probe == 16, "BP default config");
    check(p.hist_.empty() && p.head_.empty(), "BP zero alloc before first record");
    df2::WindowBypassHit hit;
    check(!p.probe(0, 1234, 10, vocab, hit) && p.head_.empty(), "BP probe on empty policy does not allocate");

    // Three planted copies of B (L=10 match at anchor B[9]):
    //   A at pos 1000 (src_pos 1009 < 2952: outside ring, accepted)
    //   Boundary at anchor src_pos 2952 == cur_pos - 2048 (strict boundary: rejected)
    //   R at pos 3500 (src_pos 3509 >= 2952: inside ring, rejected)
    std::vector<int32_t> v = random_hist(5000);
    const auto B = make_block(150000, 40);
    plant_block(v, 1000, B);
    plant_block(v, 2943, B);
    plant_block(v, 3500, B);
    for (int k = 0; k < 9; ++k) v[4991 + size_t(k)] = B[size_t(k)];
    v[4990] = 910001;
    v[999] = 910002;    // guard before B[0] at pos 1000 (L=10 source start is 1000)
    v[2942] = 910003;
    v[3499] = 910004;

    p.rebuild(v.data(), v.size());
    check(p.hist_.size() == v.size() && p.base_pos_ == 0, "rebuild populates hist_ and base_pos_=0");
    check(p.probe(5000, B[9], 15, vocab, hit), "bypass hit found on old copy");
    check(hit.src_pos == 1009, "window gate rejects ring-window and exact-boundary src_pos, picks 1009");
    check(hit.match_len == 10, "match_len is exact contiguous match (10)");
    check(hit.count == 15, "copied count capped by max_k/kMaxBypass");
    for (int k = 0; k < hit.count; ++k)
        check(hit.tokens[k] == B[10 + size_t(k)], "copied continuation tokens match source continuation");
    check(p.in_bypass_ && p.bypass_steps == 1 && p.bypass_guessed == hit.count, "hit stats updated");

    // max_k smaller than 15 caps count.
    check(p.probe(5000, B[9], 4, vocab, hit) && hit.count == 4, "max_k caps bypass count");

    // Exact boundary only: src_pos == cur_pos - 2048 must fail; src_pos == cur_pos - 2049 succeeds.
    std::vector<int32_t> vb = random_hist(5000);
    plant_block(vb, 2943, B);
    for (int k = 0; k < 9; ++k) vb[4991 + size_t(k)] = B[size_t(k)];
    vb[4990] = 910011;
    vb[2933] = 910012;
    BP pb;
    pb.rebuild(vb.data(), vb.size());
    check(!pb.probe(5000, B[9], 15, vocab, hit) && !pb.in_bypass_, "src_pos == pos-2048 strictly rejected");

    std::vector<int32_t> vb2 = random_hist(5000);
    plant_block(vb2, 2942, B);   // anchor B[9] at 2951 == 5000 - 2049
    for (int k = 0; k < 9; ++k) vb2[4991 + size_t(k)] = B[size_t(k)];
    vb2[4990] = 910021;
    vb2[2932] = 910022;
    pb.rebuild(vb2.data(), vb2.size());
    check(pb.probe(5000, B[9], 15, vocab, hit) && hit.src_pos == 2951, "src_pos == pos-2049 accepted");

    pb.ring_window = 100;
    pb.rebuild(vb.data(), vb.size());
    check(pb.probe(5000, B[9], 15, vocab, hit) && hit.src_pos == 2952, "configurable ring_window honored");

    // Continuation stops at special token, and at negative (picture) token.
    std::vector<int32_t> vc = random_hist(6000);
    auto BC = make_block(152000, 40);
    BC[11] = 200005;   // 2nd continuation token after anchor BC[9] (BC[10] is 1st)
    plant_block(vc, 500, BC);
    for (int k = 0; k < 9; ++k) vc[4991 + size_t(k)] = BC[size_t(k)];
    vc[4990] = 910031;
    vc[490] = 910032;
    BP pc;
    pc.rebuild(vc.data(), 5000);
    check(pc.probe(5000, BC[9], 15, vocab, hit) && hit.count == 1 && hit.tokens[0] == BC[10],
          "continuation stops before special token");

    auto BD = make_block(153000, 40);
    BD[12] = -7;       // 3rd continuation token after anchor BD[9] is negative
    plant_block(vc, 500, BD);
    for (int k = 0; k < 9; ++k) vc[4991 + size_t(k)] = BD[size_t(k)];
    pc.rebuild(vc.data(), 5000);
    check(pc.probe(5000, BD[9], 15, vocab, hit) && hit.count == 2, "continuation stops before negative token");

    auto BE = make_block(154000, 40);
    BE[10] = 200007;  // immediate 1st continuation token is special
    plant_block(vc, 500, BE);
    for (int k = 0; k < 9; ++k) vc[4991 + size_t(k)] = BE[size_t(k)];
    pc.rebuild(vc.data(), 5000);
    check(!pc.probe(5000, BE[9], 15, vocab, hit) && !pc.in_bypass_ && pc.bypass_steps == 0,
          "immediate special continuation returns false cleanly without incrementing bypass_steps");
}

void test_bypass_hysteresis_and_accept() {
    using BP = df2::WindowBypassPolicy;
    const int vocab = 202048;
    const auto B = make_block(160000, 40);
    auto orig = random_hist(3990);
    plant_block(orig, 1000, B);

    BP p;
    for (int32_t t : orig) p.record(t);
    int cur_pos = int(orig.size());
    df2::WindowBypassHit h;

    // Append guard + (L-1) context tokens before anchor B[anchor_idx], then probe cur_tok = B[anchor_idx].
    // cur_tok is never recorded, so its 3-gram only exists in the source block (exact unique source).
    auto feed_and_probe = [&](int anchor_idx, int L, int32_t guard, df2::WindowBypassHit& out) {
        p.record(guard);
        ++cur_pos;
        for (int k = 0; k < L - 1; ++k) {
            p.record(B[size_t(anchor_idx - (L - 1) + k)]);
            ++cur_pos;
        }
        return p.probe(cur_pos, B[anchor_idx], 15, vocab, out);
    };

    check(!feed_and_probe(4, 5, 920001, h) && !p.in_bypass_, "match_len 5 < ENTER 8 rejected");
    check(!feed_and_probe(6, 7, 920002, h) && !p.in_bypass_, "match_len 7 < ENTER 8 rejected");
    check(feed_and_probe(7, 8, 920003, h) && p.in_bypass_, "match_len 8 >= ENTER 8 enters bypass");
    check(h.src_pos == 1007 && h.match_len == 8, "ENTER hit src_pos and match_len exact");
    for (int k = 0; k < h.count; ++k) check(h.tokens[k] == B[8 + size_t(k)], "ENTER continuation matches source");

    // While in_bypass_: stay_len=3 holds on match_len 3, drops on match_len 2.
    check(feed_and_probe(2, 3, 920004, h) && p.in_bypass_ && h.match_len == 3, "STAY=3 holds on match_len 3");
    check(feed_and_probe(5, 5, 920009, h) && p.in_bypass_ && h.match_len == 5, "in_bypass_ holds on 5 (< ENTER 8)");
    check(!feed_and_probe(1, 2, 920005, h) && !p.in_bypass_, "match_len 2 < STAY 3 exits bypass");
    check(!feed_and_probe(4, 5, 920006, h) && !p.in_bypass_, "after exit match_len 5 rejected again");
    check(feed_and_probe(7, 8, 920007, h) && p.in_bypass_, "re-enters on ENTER=8");

    p.observe_accept(3);
    check(p.in_bypass_, "observe_accept(keep == stay_len=3) stays in bypass");
    p.observe_accept(5);
    check(p.in_bypass_ && p.bypass_kept == 8, "observe_accept accumulates bypass_kept");
    p.observe_accept(-4);
    check(p.bypass_kept == 8, "negative keep adds max(0, keep)");
    p.observe_accept(2);
    check(!p.in_bypass_, "observe_accept(keep < stay_len) clears in_bypass_");

    check(feed_and_probe(7, 8, 920008, h) && p.in_bypass_, "in bypass before invalid anchor probe");
    check(!p.probe(cur_pos, -5, 15, vocab, h) && !p.in_bypass_, "negative cur_tok rejected");
    check(!p.probe(cur_pos, vocab, 15, vocab, h), "out-of-vocab cur_tok rejected");

    // Custom enter_len/stay_len config.
    BP custom;
    custom.enter_len = 5;
    custom.stay_len = 4;
    for (int32_t t : orig) custom.record(t);
    for (int k = 0; k < 5; ++k) custom.record(B[size_t(k)]);   // B[0..4]
    check(custom.probe(3995, B[5], 15, vocab, h) && h.match_len == 6, "custom enter_len=5 accepts L=6");
    // 3-gram chain match of length 3: tail B[0], B[1] + cur_tok B[2]. stay_len=4 must reject it.
    custom.record(B[0]);
    custom.record(B[1]);
    check(!custom.probe(3997, B[2], 15, vocab, h) && !custom.in_bypass_,
          "custom stay_len=4 rejects match_len 3 while default stay_len=3 accepts it");
}

void test_bypass_boilerplate_and_out_of_vocab() {
    using BP = df2::WindowBypassPolicy;
    const int vocab = 202048;
    df2::WindowBypassHit h;

    // Period-2 match of length >= 8 rejected on ENTER.
    auto v = random_hist(4000);
    for (int i = 0; i < 30; ++i) v[1000 + i] = (i % 2 == 0) ? 161001 : 161002;
    for (int k = 0; k < 12; ++k) v[4000 - 12 + k] = v[1001 + k];   // copy 12 source tokens v[1001..1012]
    v[3987] = 920102;   // guard before context tail (differs from source predecessor v[1000])
    BP p;
    p.rebuild(v.data(), v.size());
    check(!p.probe(4000, v[1013], 15, vocab, h) && !p.in_bypass_, "probe rejects period-2 boilerplate match");

    // AAA... match rejected.
    for (int i = 0; i < 30; ++i) v[1000 + i] = 161050;
    for (int k = 0; k < 12; ++k) v[4000 - 12 + k] = 161050;
    p.rebuild(v.data(), v.size());
    check(!p.probe(4000, 161050, 15, vocab, h), "probe rejects AAA boilerplate match");

    // >=2 special tokens inside matched suffix rejected on ENTER.
    auto vs = random_hist(4000);
    auto sp_block = make_block(167000, 24);
    sp_block[3] = 200003;
    sp_block[8] = 200004;
    plant_block(vs, 1000, sp_block);
    for (int k = 0; k < 12; ++k) vs[4000 - 12 + k] = sp_block[size_t(k)];   // last 12 committed = sp_block[0..11]
    vs[4000 - 13] = 920601;   // context guard before tail
    vs[1000 - 1] = 920602;    // source guard before sp_block[0] -> match_len exact 13 at src_pos=1012
    p.rebuild(vs.data(), vs.size());
    check(!p.probe(4000, sp_block[12], 15, vocab, h), "probe rejects >=2 special tokens in matched suffix");

    // STAY (in_bypass_ == true) still rejects out-of-vocab matched token and clears in_bypass_.
    const int32_t oov_tok = 202100;
    auto H = random_hist(5000);
    const auto B = make_block(164000, 40);
    plant_block(H, 500, B);
    H[700] = 165101; H[701] = oov_tok; H[702] = 165102; H[703] = 165103; H[699] = 920701;
    for (int k = 0; k < 9; ++k) H[4991 + size_t(k)] = B[size_t(k)];
    H[4990] = 920502;
    H[491] = 920503;
    BP p2;
    p2.rebuild(H.data(), H.size());
    check(p2.probe(5000, B[9], 15, vocab, h) && p2.in_bypass_, "enters bypass cleanly before OOV STAY probe");

    p2.record(920510);
    p2.record(165101);
    p2.record(oov_tok);
    p2.record(165102);
    // Appended committed tail is [165101, oov_tok, 165102] preceded by guard 920510; cur_tok=165103 matches src at 703.
    check(!p2.probe(5004, 165103, 15, vocab, h) && !p2.in_bypass_, "STAY rejects out-of-vocab matched token");
}

void test_bypass_reset_and_sliding() {
    using BP = df2::WindowBypassPolicy;
    const int vocab = 202048;
    const auto B = make_block(166000, 40);
    auto v = random_hist(3000);
    plant_block(v, 100, B);
    for (int k = 0; k < 9; ++k) v[2991 + size_t(k)] = B[size_t(k)];
    v[2990] = 920801;
    v[91] = 920802;

    BP p;
    p.rebuild(v.data(), v.size());
    df2::WindowBypassHit h;
    check(p.probe(3000, B[9], 10, vocab, h) && h.src_pos == 109, "pre-reset bypass hit");
    check(p.bypass_steps == 1 && p.bypass_guessed > 0, "stats positive before reset");
    p.observe_accept(5);
    p.reset();
    check(p.hist_.empty() && p.base_pos_ == 0 && !p.in_bypass_, "reset clears history, base_pos_, in_bypass_");
    check(p.bypass_steps == 0 && p.bypass_guessed == 0 && p.bypass_kept == 0, "reset zeroes stats");
    check(head_all_cleared(p), "reset clears hash heads");

    for (int32_t t : v) p.record(t);
    check(p.probe(3000, B[9], 10, vocab, h) && h.src_pos == 109 && h.match_len == 10,
          "record() path after reset finds exact match without stale hash links");

    // rebuild n > kMaxHist keeps last kMaxHist and sets base_pos_ accordingly.
    std::vector<int32_t> big(size_t(BP::kMaxHist) + 5000u);
    for (size_t i = 0; i < big.size(); ++i) big[i] = 1000 + int32_t(i % 50000);
    BP pb;
    pb.rebuild(big.data(), big.size());
    check(int(pb.hist_.size()) == BP::kMaxHist && pb.base_pos_ == 5000,
          "rebuild truncates to last kMaxHist with exact base_pos_");

    // Sliding past kMaxHist via record(): base_pos_ advances, absolute indices stay exact, evicted sources excluded.
    const size_t total = size_t(BP::kMaxHist) + 40000u;  // 171072 -> triggers two 32768-token slides (base_pos_ -> 65536)
    auto full = random_hist(int(total));
    const auto M = make_block(195000, 40);
    plant_block(full, 89981, M);   // survivor: M[i] at 89981+i, anchor M[19] at 90000
    plant_block(full, 200, M);     // evicted decoy: anchor M[19] at 219 (< base_pos_)
    for (int k = 0; k < 9; ++k) full[total - 9 + size_t(k)] = M[10 + size_t(k)];  // tail = M[10..18]
    full[total - 10] = 920901;     // context guard at total-10 (match covers last 9 committed + cur_tok = 10)
    full[89990] = 920902;          // source guard immediately before M[10] at 89991 -> exact match_len 10

    BP ps;
    for (size_t i = 0; i < full.size(); ++i) ps.record(full[i]);
    check(ps.base_pos_ > 0 && int(ps.hist_.size()) == int(total) - ps.base_pos_ && int(ps.hist_.size()) <= BP::kMaxHist,
          "sliding keeps hist_ <= kMaxHist and exact size vs base_pos_");
    check(ps.base_pos_ > 240, "evicted decoy positions are below base_pos_");
    check(ps.hist_[size_t(90000 - ps.base_pos_)] == M[19], "absolute index maps to hist_[src_pos - base_pos_]");
    check(ps.probe(int(total), M[19], 10, vocab, h), "probe finds survivor after sliding");
    check(h.src_pos == 90000 && h.src_pos >= ps.base_pos_ && h.src_pos != 219,
          "src_pos is exact absolute position of survivor, never evicted decoy");
    check(h.match_len == 10 && h.count == 10, "post-slide match_len and count exact");
    for (int k = 0; k < h.count; ++k)
        check(h.tokens[k] == full[size_t(h.src_pos) + 1 + size_t(k)], "post-slide continuation exact absolute indexing");

    BP pr;
    pr.rebuild(full.data(), full.size());
    df2::WindowBypassHit hr;
    check(pr.probe(int(total), M[19], 10, vocab, hr) && hr.src_pos == 90000,
          "rebuild over large history matches sliding result");
}

void test_bypass_max_probe_and_micro_timing() {
    using BP = df2::WindowBypassPolicy;
    const int vocab = 202048;
    const auto B = make_block(168000, 40);
    df2::WindowBypassHit h;

    // Old copy anchor at 1009 (< limit 17952); 30 newer copies with src_pos >= limit (recent inside ring window).
    auto v = random_hist(20000);
    plant_block(v, 1000, B);
    for (int r = 0; r < 30; ++r) plant_block(v, size_t(18000 + r * 50), B);  // 18009 .. 19459
    for (int k = 0; k < 9; ++k) v[19991 + size_t(k)] = B[size_t(k)];
    v[19990] = 921001;
    v[999] = 921002;

    BP p_def;  // max_probe = 16: first 16 chain candidates are the 30 recent in-window copies -> old copy not reached
    p_def.rebuild(v.data(), v.size());
    check(!p_def.probe(20000, B[9], 15, vocab, h), "max_probe caps chain walk before old source");

    BP p_wide;
    p_wide.max_probe = 64;
    p_wide.rebuild(v.data(), v.size());
    check(p_wide.probe(20000, B[9], 15, vocab, h) && h.src_pos == 1009, "larger max_probe reaches old source");

    // Micro-timing: 1000 probes on 64K history (< 50 us average).
    const size_t N = 65536;
    auto v64 = random_hist(int(N));
    std::vector<std::vector<int32_t>> phrases;
    for (int j = 0; j < 40; ++j) {
        auto ph = make_block(170000 + j * 100, 24);
        plant_block(v64, 300 + size_t(j) * 1050, ph);
        phrases.push_back(ph);
    }
    const auto& P = phrases[7];
    for (int k = 0; k < 9; ++k) v64[N - 9 + size_t(k)] = P[size_t(k)];

    BP pt;
    pt.rebuild(v64.data(), v64.size());
    check(pt.probe(int(N), P[9], 15, vocab, h), "micro-timing sanity probe hits");

    constexpr int kIters = 1000;
    const auto t0 = std::chrono::steady_clock::now();
    int hits = 0;
    for (int i = 0; i < kIters; ++i) {
        if (pt.probe(int(N), P[9], 15, vocab, h)) ++hits;
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / double(kIters);
    std::printf("WindowBypassPolicy 1000 probes on 64K history: hits=%d avg=%.3f us/probe\n", hits, us);
    check(hits == kIters, "all 1000 timed probes hit");
    check(us < 50.0, "average probe time < 50 us");
}

bool same_policy(const df2::SpecPolicy& a, const df2::SpecPolicy& b) {
    return a.start == b.start && a.lo == b.lo && a.hi == b.hi && a.adaptive == b.adaptive;
}

// Mirrors apply_spec_policy()'s resolve -> bal_m16 override order on host-only inputs.
df2::SpecPolicy sim_bal_m16_policy(int mode, bool spec_explicit, int spec_k, bool has_assistant,
                                   const char* adapt_env, const char* bal_spec_env,
                                   bool bal_m16_env, bool has_kq, bool bal_m16_q4k,
                                   bool xmx = true, bool int8_path = true) {
    auto policy = df2::resolve_spec_policy(mode, has_assistant, spec_explicit, spec_k, adapt_env, bal_spec_env,
                                           true, xmx, "");
    if (b70::muse::bal_m16_override_eligible(bal_m16_env, has_kq, bal_m16_q4k,
                                             static_cast<b70::QualityMode>(mode), xmx, int8_path,
                                             spec_k, spec_explicit, adapt_env, bal_spec_env)) {
        policy = {15, 15, 15, false};
    }
    return policy;
}

void test_bal_m16_q4k_policy() {
    using b70::muse::bal_m16_q4k_eligible;
    using b70::muse::bal_m16_override_eligible;
    using b70::muse::bal_m16_reapply_needed;
    constexpr int kLossless = int(b70::QualityMode::Lossless);
    constexpr int kBalanced = int(b70::QualityMode::Balanced);

    // 1. Exact Q4_K quant/kernel predicate truth table (incl. int8_min_m 16 vs 17 and verify_chunk_width 8/16/32 boundaries).
    for (bool uq : {false, true})
        for (size_t vnni : {size_t(0), size_t(1), size_t(417)})
            for (bool ion : {false, true})
                for (int min_m : {2, 15, 16, 17, 32})
                    for (int vw : {8, 16, 32}) {
                        const bool want = uq && vnni > 0 && ion && min_m <= 16 && vw >= 16;
                        check(bal_m16_q4k_eligible(uq, vnni, ion, min_m, vw) == want,
                              "bal_m16_q4k_eligible truth table (incl. verify_chunk_width)");
                    }
    for (int vw : {8, 16, 32}) {
        check(bal_m16_q4k_eligible(true, 417, true, 16, vw) == (vw >= 16),
              "bal_m16_q4k_eligible explicit verify_chunk_width {8,16,32} at M=16 gate");
    }

    // 2. Post-load re-invocation trigger and has_kq non-pollution.
    for (int mask = 0; mask < 16; ++mask) {
        const bool p = (mask & 1) != 0, op = (mask & 2) != 0;
        const bool q = (mask & 4) != 0, oq = (mask & 8) != 0;
        check(bal_m16_reapply_needed(p, op, q, oq) == (p != op || q != oq),
              "bal_m16_reapply_needed truth table");
    }
    {
        // Uniform Q4_K, no KQ/Q8P matrices: packed_m16 stays false, q4k_m16 flips false -> true.
        bool has_kq = false, bal_q4k = false;
        const bool packed_m16 = false;
        const bool q4k_now = bal_m16_q4k_eligible(true, 417, true, 16, 16);
        const bool reapply = bal_m16_reapply_needed(packed_m16, has_kq, q4k_now, bal_q4k);
        check(reapply, "uniform Q4_K post-load triggers apply_spec_policy re-invocation");
        if (reapply) { has_kq = packed_m16; bal_q4k = q4k_now; }
        check(bal_q4k && !has_kq, "bal_m16_q4k update leaves has_kq_or_q8p_target_ false (not polluted)");
        check(!bal_m16_reapply_needed(packed_m16, has_kq, q4k_now, bal_q4k),
              "second identical post-load pass does not re-invoke apply_spec_policy");
        check(!bal_m16_q4k_eligible(true, 417, true, 16, 8),
              "narrow verify chunk width (8) disables bal_m16_q4k even on uniform Q4_K int8");
    }

    // 3. Override eligibility: separate KQ / Q4K paths, rollback env, mode/gear/explicit-spec guards.
    check(bal_m16_override_eligible(true, true, false, b70::QualityMode::Balanced, true, true, 3, false, "", ""),
          "existing KQ bal_m16 override still engages");
    check(bal_m16_override_eligible(true, false, true, b70::QualityMode::Balanced, true, true, 3, false, "", ""),
          "new bal_m16_q4k override engages without has_kq");
    check(!bal_m16_override_eligible(true, false, false, b70::QualityMode::Balanced, true, true, 3, false, "", ""),
          "neither target flag: no override");
    for (bool hkq : {false, true})
        for (bool bq : {false, true}) {
            check(!bal_m16_override_eligible(false, hkq, bq, b70::QualityMode::Balanced, true, true, 3, false, "", ""),
                  "B70_MUSE_BAL_M16=0 disables override cleanly for all target combos");
            check(!bal_m16_override_eligible(true, hkq, bq, b70::QualityMode::Lossless, true, true, 3, false, "", ""),
                  "Lossless never engages bal_m16 override");
            check(!bal_m16_override_eligible(true, hkq, bq, b70::QualityMode::Speed, true, true, 3, false, "", ""),
                  "Speed never engages bal_m16 override");
            check(!bal_m16_override_eligible(true, hkq, bq, b70::QualityMode::Balanced, true, true, 7, true, "", ""),
                  "explicit --spec never engages bal_m16 override");
        }
    check(!bal_m16_override_eligible(true, false, true, b70::QualityMode::Balanced, false, true, 3, false, "", ""),
          "xmx off disables override");
    check(!bal_m16_override_eligible(true, false, true, b70::QualityMode::Balanced, true, false, 3, false, "", ""),
          "int8 path off disables override");
    check(!bal_m16_override_eligible(true, false, true, b70::QualityMode::Balanced, true, true, 0, false, "", ""),
          "spec_k == 0 (target-only) disables override");
    check(!bal_m16_override_eligible(true, false, true, b70::QualityMode::Balanced, true, true, 3, false, "2,8", ""),
          "B70_MUSE_DEPTH_ADAPT disables override");
    check(!bal_m16_override_eligible(true, false, true, b70::QualityMode::Balanced, true, true, 3, false, "", "5"),
          "B70_MUSE_BAL_SPEC disables override");
    check(bal_m16_override_eligible(true, false, true, b70::QualityMode::Balanced, true, true, 3, false, nullptr, nullptr),
          "null env strings treated as unset");

    // 4. Full policy outcomes against unchanged resolve_spec_policy baseline.
    const df2::SpecPolicy bal_base = df2::resolve_spec_policy(kBalanced, true, false, 3, "", "", true, true, "");
    check(same_policy(bal_base, {6, 3, 15, true}), "Balanced resolver baseline stays 6,3,15");
    check(same_policy(sim_bal_m16_policy(kBalanced, false, 3, true, "", "", true, false, true), {15, 15, 15, false}),
          "Balanced uniform Q4_K gets fixed K=15 with override on");
    check(same_policy(sim_bal_m16_policy(kBalanced, false, 3, true, "", "", false, false, true), bal_base),
          "B70_MUSE_BAL_M16=0 restores exact Balanced 6,3,15 baseline on Q4_K");
    check(same_policy(sim_bal_m16_policy(kBalanced, true, 9, true, "", "", true, false, true), {9, 9, 9, false}),
          "explicit --spec 9 on Q4_K unchanged by bal_m16_q4k");
    check(same_policy(sim_bal_m16_policy(kLossless, false, 3, true, "", "", true, false, true), {3, 3, 3, false}),
          "Lossless fixed K on Q4_K unchanged by bal_m16_q4k");
    check(same_policy(sim_bal_m16_policy(kLossless, false, 3, true, "", "", true, false, true),
                      sim_bal_m16_policy(kLossless, false, 3, true, "", "", true, false, false)),
          "Lossless policy bit-identical with bal_m16_q4k true vs false");
    check(same_policy(sim_bal_m16_policy(kBalanced, false, 3, true, "", "4,2,8", true, false, true), {4, 2, 8, true}),
          "B70_MUSE_BAL_SPEC keeps its policy on Q4_K");
    check(same_policy(sim_bal_m16_policy(kBalanced, false, 3, true, "2,7", "", true, false, true), {3, 2, 7, true}),
          "B70_MUSE_DEPTH_ADAPT keeps its policy on Q4_K");
    check(same_policy(sim_bal_m16_policy(kBalanced, false, 0, false, "", "", true, false, true), {}),
          "no assistant (spec_k == 0) keeps empty policy on Q4_K");
}

void test_stepk_initial_gear_and_graph_policy() {
    using b70::QualityMode;
    using b70::muse::resolve_graph_spec_policy;
    using b70::muse::stepk_initial_gear;

    // #694: All 18 admitted gear combinations (non-Lossless hi=3..15, Lossless hi=3..7).
    for (int hi = 3; hi <= 15; ++hi) {
        const int want = (hi >= 15) ? 15 : (hi >= 7 ? 7 : 3);
        check(stepk_initial_gear(3, hi, hi) == want,
              "stepk_initial_gear non-Lossless picks greatest allowed gear <= hi=" + std::to_string(hi));
    }
    for (int hi = 3; hi <= 7; ++hi) {
        check(stepk_initial_gear(3, hi, 3) == 3,
              "stepk_initial_gear Lossless stays at K=3 for hi=" + std::to_string(hi));
    }
    check(stepk_initial_gear(3, 15, 2) == 3, "stepk_initial_gear desired < lo falls back to lo");

    // Balanced and Speed with opt-in B70_MUSE_STEPK_CALIB=1 across explicit DDTree node ceilings.
    for (QualityMode mode : {QualityMode::Balanced, QualityMode::Speed}) {
        const auto r_unbounded = resolve_graph_spec_policy(
            mode, /*spec_k=*/3, /*spec_explicit=*/false, "", "", "", "auto",
            /*bf16x2_dpas=*/true, /*xmx=*/true,
            /*bal_m16_env=*/true, /*has_kq=*/true, /*bal_m16_q4k=*/false, /*int8_path=*/true,
            /*stepk_calib_env=*/true, /*ll_adapt_env=*/false,
            /*ddtree_nodes_explicit=*/false, /*ddtree_nodes_override=*/0);
        check(r_unbounded.stepk_policy && same_policy(r_unbounded.policy, {15, 3, 15, true}),
              "StepKCalib Balanced/Speed unbounded hi=15 starts at K=15 (not K=3)");

        for (int nodes : {15, 14, 8, 7, 6, 3}) {
            const int want_start = (nodes >= 15) ? 15 : (nodes >= 7 ? 7 : 3);
            const auto r = resolve_graph_spec_policy(
                mode, 3, false, "", "", "", "auto", true, true,
                true, true, false, true, true, false, true, nodes);
            check(r.stepk_policy && same_policy(r.policy, {want_start, 3, nodes, 3 < nodes}),
                  "StepKCalib Balanced/Speed hi=" + std::to_string(nodes) + " -> start=" + std::to_string(want_start));
        }

        // hi < 3 disables StepKCalib cleanly when DDTree is active.
        for (int nodes : {1, 2}) {
            const auto r = resolve_graph_spec_policy(
                mode, 3, false, "", "", "", "auto", true, true,
                false, false, false, false, true, false, true, nodes);
            check(!r.stepk_policy, "StepKCalib disabled when DDTree explicit nodes < 3");
        }

        // When DDTree is explicitly off, ddtree_nodes_override does not cap hi.
        const auto r_dd_off = resolve_graph_spec_policy(
            mode, 3, false, "", "", "", "0", true, true,
            false, false, false, false, true, false, true, 2);
        check(r_dd_off.stepk_policy && same_policy(r_dd_off.policy, {15, 3, 15, true}),
              "StepKCalib ignores ddtree_nodes_override when B70_MUSE_DDTREE=0");
    }

    // Lossless with ll_adapt + KQ target + StepKCalib=1 always starts at 3 for hi in 3..7; hi<3 disables.
    for (int nodes : {15, 7, 6, 3}) {
        const int want_hi = std::min(7, nodes);
        const auto r = resolve_graph_spec_policy(
            QualityMode::Lossless, 3, false, "", "", "", "auto", true, true,
            true, true, false, true, true, true, true, nodes);
        check(r.stepk_policy && same_policy(r.policy, {3, 3, want_hi, 3 < want_hi}),
              "StepKCalib Lossless starts at K=3 with hi=" + std::to_string(want_hi));
    }
    const auto r_ll_low = resolve_graph_spec_policy(
        QualityMode::Lossless, 3, false, "", "", "", "auto", true, true,
        true, true, false, true, true, true, true, 2);
    check(!r_ll_low.stepk_policy && same_policy(r_ll_low.policy, {3, 3, 7, true}),
          "StepKCalib Lossless hi<3 disables stepk and falls back to LL adapt {3,3,7,true}");

    const auto r_ll_noadapt = resolve_graph_spec_policy(
        QualityMode::Lossless, 3, false, "", "", "", "auto", true, true,
        true, true, false, true, true, /*ll_adapt_env=*/false, false, 0);
    check(!r_ll_noadapt.stepk_policy && same_policy(r_ll_noadapt.policy, {3, 3, 3, false}),
          "StepKCalib Lossless without ll_adapt stays disabled and fixed K=3");

    // Default OFF (B70_MUSE_STEPK_CALIB=0) never activates stepk_policy in any mode.
    for (QualityMode mode : {QualityMode::Lossless, QualityMode::Balanced, QualityMode::Speed}) {
        const auto r_off = resolve_graph_spec_policy(
            mode, 3, false, "", "", "", "auto", true, true,
            false, true, false, true, /*stepk_calib_env=*/false, true, false, 0);
        check(!r_off.stepk_policy, "STEPK_CALIB default OFF never activates stepk_policy");
    }

    // Explicit --spec / env overrides take precedence over StepKCalib=1.
    check(!resolve_graph_spec_policy(
              QualityMode::Balanced, 9, /*spec_explicit=*/true, "", "", "", "auto", true, true,
              true, true, false, true, true, false, false, 0).stepk_policy,
          "explicit --spec disables StepKCalib");
    check(!resolve_graph_spec_policy(
              QualityMode::Balanced, 3, false, "2,8", "", "", "auto", true, true,
              true, true, false, true, true, false, false, 0).stepk_policy,
          "B70_MUSE_DEPTH_ADAPT disables StepKCalib");
    check(!resolve_graph_spec_policy(
              QualityMode::Balanced, 3, false, "", "5", "", "auto", true, true,
              true, true, false, true, true, false, false, 0).stepk_policy,
          "B70_MUSE_BAL_SPEC disables StepKCalib");
    check(!resolve_graph_spec_policy(
              QualityMode::Speed, 3, false, "", "", "7", "auto", true, true,
              true, true, false, true, true, false, false, 0).stepk_policy,
          "B70_MUSE_SPEED_SPEC disables StepKCalib");
    check(!resolve_graph_spec_policy(
              QualityMode::Balanced, /*spec_k=*/0, false, "", "", "", "auto", true, true,
              true, true, false, true, true, false, false, 0).stepk_policy,
          "target-only spec_k=0 disables StepKCalib");
    check(!resolve_graph_spec_policy(
              QualityMode::Balanced, 3, false, "", "", "", "auto", /*bf16x2_dpas=*/false, true,
              true, true, false, true, true, false, false, 0).stepk_policy,
          "missing bf16x2_dpas disables StepKCalib");
    check(!resolve_graph_spec_policy(
              QualityMode::Balanced, 3, false, "", "", "", "auto", true, /*xmx=*/false,
              true, true, false, true, true, false, false, 0).stepk_policy,
          "missing xmx disables StepKCalib");

    // Mode transitions carrying spec_k across calls (Lossless -> Balanced -> Speed -> Lossless -> Balanced).
    int cur_spec_k = 3;
    const auto t1 = resolve_graph_spec_policy(
        QualityMode::Lossless, cur_spec_k, false, "", "", "", "auto", true, true,
        true, true, false, true, true, true, false, 0);
    check(t1.stepk_policy && same_policy(t1.policy, {3, 3, 7, true}), "transition 1: Lossless -> K=3..7");
    cur_spec_k = t1.policy.start;
    const auto t2 = resolve_graph_spec_policy(
        QualityMode::Balanced, cur_spec_k, false, "", "", "", "auto", true, true,
        true, true, false, true, true, true, false, 0);
    check(t2.stepk_policy && same_policy(t2.policy, {15, 3, 15, true}), "transition 2: Lossless->Balanced snaps to K=15");
    cur_spec_k = t2.policy.start;
    const auto t3 = resolve_graph_spec_policy(
        QualityMode::Speed, cur_spec_k, false, "", "", "", "auto", true, true,
        true, true, false, true, true, true, /*ddtree_nodes_explicit=*/true, /*ddtree_nodes_override=*/10);
    check(t3.stepk_policy && same_policy(t3.policy, {7, 3, 10, true}), "transition 3: Balanced->Speed(hi=10) snaps to K=7");
    cur_spec_k = t3.policy.start;
    const auto t4 = resolve_graph_spec_policy(
        QualityMode::Lossless, cur_spec_k, false, "", "", "", "auto", true, true,
        true, true, false, true, true, /*ll_adapt_env=*/false, false, 0);
    check(!t4.stepk_policy && same_policy(t4.policy, {3, 3, 3, false}), "transition 4: Speed->Lossless(no ll_adapt) disables stepk");
    cur_spec_k = t4.policy.start;
    const auto t5 = resolve_graph_spec_policy(
        QualityMode::Balanced, cur_spec_k, false, "", "", "", "auto", true, true,
        true, true, false, true, /*stepk_calib_env=*/false, false, false, 0);
    check(!t5.stepk_policy && t5.bal_m16 && same_policy(t5.policy, {15, 15, 15, false}),
          "transition 5: Balanced with STEPK_CALIB=0 preserves bal_m16 override");
    const auto t_xelpg = resolve_graph_spec_policy(
        QualityMode::Balanced, 3, false, "", "", "", "auto", true, true,
        true, true, false, true, true, true, false, 0, /*is_xe_lpg=*/true);
    check(!t_xelpg.stepk_policy && !t_xelpg.bal_m16 && same_policy(t_xelpg.policy, {6, 3, 15, true}),
          "Xe-LPG flag skips B70 bal_m16/stepk/ll_adapt cleanly");
}

void test_bypass_proposal_cap() {
    using b70::muse::bypass_proposal_bound;
    using b70::muse::bypass_proposal_cap;
    for (int cfg : {0, 1, 2, 15, 31})
        for (bool active : {false, true})
            for (bool expl : {false, true})
                for (int cap : {0, 1, 2, 5, 15, 16, 31, 64}) {
                    const int want = (active && expl && cfg >= 1) ? std::min(cap, cfg) : cap;
                    check(bypass_proposal_cap(cap, active, expl, cfg) == want,
                          "bypass_proposal_cap truth table");
                }
    // Regression cases: cfg=1 previously bypassed the cap; cfg=2..15 previously subtracted 1 unnecessarily.
    check(bypass_proposal_cap(15, true, true, 1) == 1, "DDTree nodes=1 caps bypass to 1 (no bypass of cap)");
    check(bypass_proposal_cap(15, true, true, 2) == 2, "DDTree nodes=2 caps bypass to 2 (no -1 anchor double-count)");
    check(bypass_proposal_cap(15, true, true, 15) == 15, "DDTree nodes=15 caps bypass to 15 (no -1)");
    check(bypass_proposal_cap(15, true, true, 31) == 15, "cap smaller than DDTree node ceiling stays cap");
    check(bypass_proposal_cap(15, true, true, 0) == 15, "cfg=0 never caps even if explicit flag set");
    check(bypass_proposal_cap(15, true, false, 4) == 15, "non-explicit DDTree config never caps bypass");
    check(bypass_proposal_cap(15, false, true, 4) == 15, "inactive DDTree never caps bypass");
    check(bypass_proposal_cap(0, true, true, 4) == 0, "cap=0 stays 0");

    // #695: Full graph-side bypass_proposal_bound grid (15 explicit node counts x 3 depths x 6 rem_gen x 6 rem_ctx):
    // 1125 positive-cap cells must exactly equal the ordinary DDTree proposal bound min(depth, cfg, rem_gen-1, rem_ctx-1),
    // and 1-token output/context tails (rem == 1) must yield 0.
    int positive_cap_cells = 0;
    for (int nodes = 1; nodes <= 15; ++nodes) {
        for (int depth : {3, 7, 15}) {
            for (int max_new : {1, 2, 4, 8, 16, 64}) {
                for (int rem_ctx : {1, 2, 4, 8, 16, 64}) {
                    const int ctx = 4096;
                    const int pos = ctx - rem_ctx;
                    const int got = bypass_proposal_bound(
                        /*pl_bypass_env=*/true, /*has_assistant=*/true, depth, max_new, ctx, pos,
                        /*ddtree_active=*/true, /*ddtree_nodes_explicit=*/true, nodes);
                    const int tree_nodes = std::min({nodes, max_new - 1, ctx - pos - 1});
                    const int ordinary_n_draft = std::max(0, std::min(depth, tree_nodes));
                    if (max_new > 1 && rem_ctx > 1) ++positive_cap_cells;
                    check(got == ordinary_n_draft,
                          "bypass_proposal_bound matches ordinary DDTree bound");
                }
            }
        }
    }
    check(positive_cap_cells == 1125, "bypass_proposal_bound covered all 1125 positive-cap cells");

    // Explicit 1, 2, 7, 15, auto/unset, DDTree off, depth 3/7/15, 1-token tails, zero cap, rollback & proposals clamp.
    check(bypass_proposal_bound(true, true, 15, 64, 4096, 100, true, true, 1) == 1,
          "bypass_proposal_bound explicit nodes=1 caps to 1 (not 15)");
    check(bypass_proposal_bound(true, true, 15, 64, 4096, 100, true, true, 2) == 2,
          "bypass_proposal_bound explicit nodes=2 caps to 2 (not 1)");
    check(bypass_proposal_bound(true, true, 15, 64, 4096, 100, true, true, 7) == 7,
          "bypass_proposal_bound explicit nodes=7 caps to 7 (not 6)");
    check(bypass_proposal_bound(true, true, 15, 64, 4096, 100, true, true, 15) == 15,
          "bypass_proposal_bound explicit nodes=15 caps to 15 (not 14)");
    check(bypass_proposal_bound(true, true, 15, 64, 4096, 100, true, false, 1) == 15,
          "bypass_proposal_bound auto/unset ignores non-explicit ddtree_nodes_cfg");
    check(bypass_proposal_bound(true, true, 15, 64, 4096, 100, false, true, 1) == 15,
          "bypass_proposal_bound DDTree off ignores explicit ddtree_nodes_cfg");
    check(bypass_proposal_bound(true, true, 3, 64, 4096, 100, true, true, 7) == 3,
          "bypass_proposal_bound depth=3 < nodes=7 stays 3");
    check(bypass_proposal_bound(true, true, 7, 64, 4096, 100, true, true, 15) == 7,
          "bypass_proposal_bound depth=7 < nodes=15 stays 7");
    check(bypass_proposal_bound(true, true, 15, 2, 4096, 100, true, true, 15) == 1,
          "bypass_proposal_bound 1-proposal output tail (max_new=2) caps to 1");
    check(bypass_proposal_bound(true, true, 15, 1, 4096, 100, true, true, 15) == 0,
          "bypass_proposal_bound 1-token output tail (max_new=1) returns 0");
    check(bypass_proposal_bound(true, true, 15, 64, 4096, 4094, true, true, 15) == 1,
          "bypass_proposal_bound 1-proposal context tail (ctx-pos=2) caps to 1");
    check(bypass_proposal_bound(true, true, 15, 64, 4096, 4095, true, true, 15) == 0,
          "bypass_proposal_bound 1-token context tail (ctx-pos=1) returns 0");
    check(bypass_proposal_bound(true, true, 0, 64, 4096, 100, true, true, 7) == 0,
          "bypass_proposal_bound zero depth cap returns 0");
    check(bypass_proposal_bound(true, true, 31, 64, 4096, 100, false, false, 0) == df2::proposals,
          "bypass_proposal_bound clamps depth > df2::proposals to df2::proposals");
    check(bypass_proposal_bound(false, true, 15, 64, 4096, 100, true, true, 7) == 0,
          "B70_MUSE_PL_BYPASS=0 rollback forces bypass bound to 0");
    check(bypass_proposal_bound(true, false, 15, 64, 4096, 100, true, true, 7) == 0,
          "no assistant forces bypass bound to 0");
}
} // namespace

int main() {
    test_env_parsers();
    test_stepk_priors_and_bin();
    test_stepk_updates_and_guards();
    test_stepk_cost_and_bands();
    test_stepk_exploration_and_hysteresis();
    test_stepk_resets();
    test_is_boilerplate();
    test_bypass_window_and_copy();
    test_bypass_hysteresis_and_accept();
    test_bypass_boilerplate_and_out_of_vocab();
    test_bypass_reset_and_sliding();
    test_bypass_max_probe_and_micro_timing();
    test_bal_m16_q4k_policy();
    test_stepk_initial_gear_and_graph_policy();
    test_bypass_proposal_cap();

    if (failures) {
        std::printf("test_muse_2ae_policy_bypass_cpu: %d/%d FAILED\n", failures, checks);
        return 1;
    }
    std::printf("test_muse_2ae_policy_bypass_cpu: all %d checks passed\n", checks);
    return 0;
}
