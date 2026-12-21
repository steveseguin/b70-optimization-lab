// Wave-24P host-only checks for mode-aware Muse Glimmer 1.5 spec policy and 2-band 3..7/15 DDTree hysteresis.
#include "muse_spec_policy.hpp"

#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <string_view>

namespace df = b70::muse::df2;

static int checks = 0;
#define CHECK(ok) do { if (!(ok)) throw std::runtime_error("line " + std::to_string(__LINE__) + \
    " failed: " #ok); ++checks; } while (false)

static void expect_policy(df::SpecPolicy p, int s, int lo, int hi, bool ad) {
    CHECK(p.start == s && p.lo == lo && p.hi == hi && p.adaptive == ad);
}

static void rejects(auto fn, std::string_view needle) {
    try {
        fn();
    } catch (const std::invalid_argument& e) {
        CHECK(std::string_view(e.what()).find(needle) != std::string_view::npos);
        return;
    }
    throw std::runtime_error("expected invalid_argument containing " + std::string(needle));
}

static void test_mode_policies() {
    // Default modes with bf16x2 + xmx enabled.
    expect_policy(df::resolve_spec_policy(0, true, false, 3, nullptr, nullptr, true, true, nullptr), 3, 3, 3, false);
    expect_policy(df::resolve_spec_policy(1, true, false, 3, nullptr, nullptr, true, true, nullptr), 6, 3, 15, true);
    expect_policy(df::resolve_spec_policy(2, true, false, 3, nullptr, nullptr, true, true, nullptr), 15, 15, 15, false);

    // Fallback when bf16x2 or xmx is disabled.
    for (int mode : {0, 1, 2}) {
        expect_policy(df::resolve_spec_policy(mode, true, false, 3, nullptr, nullptr, false, true, nullptr), 3, 3, 3, false);
        expect_policy(df::resolve_spec_policy(mode, true, false, 3, nullptr, nullptr, true, false, nullptr), 3, 3, 3, false);
    }

    // Precedence: explicit --spec > DEPTH_ADAPT > SPEED_SPEC (in Speed) > BAL_SPEC > mode default.
    expect_policy(df::resolve_spec_policy(2, true, true, 9, nullptr, "6,3,7", true, true, "12"), 9, 9, 9, false);
    expect_policy(df::resolve_spec_policy(2, true, false, 6, "2,10", "6,3,7", true, true, "12"), 3, 2, 10, true);
    expect_policy(df::resolve_spec_policy(2, true, false, 3, nullptr, "6,3,7", true, true, "11,4,15"), 11, 4, 15, true);
    expect_policy(df::resolve_spec_policy(2, true, false, 3, nullptr, "6,3,7", true, true, ""), 6, 3, 7, true);
    expect_policy(df::resolve_spec_policy(1, true, false, 3, nullptr, "6,3,7", true, true, "15"), 6, 3, 7, true);

    // Round-trip transitions 0 -> 1 -> 2 -> 0 -> 1 never leak explicit state.
    int k = 3;
    const int modes[] = {0, 1, 2, 0, 1};
    for (int mode : modes) {
        const auto p = df::resolve_spec_policy(mode, true, false, k, nullptr, nullptr, true, true, nullptr);
        if (mode == 0) expect_policy(p, 3, 3, 3, false);
        else if (mode == 1) expect_policy(p, 6, 3, 15, true);
        else expect_policy(p, 15, 15, 15, false);
        k = p.start;
    }

    // default_muse_dflash_spec honors unset env vars -> 3, 6, 15.
    unsetenv("B70_MUSE_XMX");
    unsetenv("B70_MUSE_BF16X2_DPAS");
    unsetenv("B70_MUSE_DEPTH_ADAPT");
    unsetenv("B70_MUSE_BAL_SPEC");
    unsetenv("B70_MUSE_SPEED_SPEC");
    CHECK(b70::default_muse_dflash_spec(b70::QualityMode::Lossless) == 3);
    CHECK(b70::default_muse_dflash_spec(b70::QualityMode::Balanced) == 6);
    CHECK(b70::default_muse_dflash_spec(b70::QualityMode::Speed) == 15);

    for (const char* bad : {"0", "16", "12,13,14", "12,4,10", "abc", "7x", "12,4,16"}) {
        rejects([&] { df::parse_speed_spec(bad); }, "B70_MUSE_SPEED_SPEC");
        rejects([&] { df::resolve_spec_policy(2, true, false, 3, nullptr, nullptr, true, true, bad); },
                "B70_MUSE_SPEED_SPEC");
    }
}

static void test_two_band_hysteresis() {
    int depth = 6, hot = 0, cold = 0;

    // Prose: low acceptance decays 6 -> 5 -> 4 -> 3 and stays inside 3..5.
    df::update_adaptive_depth(depth, hot, cold, 3, 15, 2, 5, true);
    CHECK(depth == 5 && hot == 0);
    df::update_adaptive_depth(depth, hot, cold, 3, 15, 2, 5, true);
    CHECK(depth == 4 && hot == 0);
    df::update_adaptive_depth(depth, hot, cold, 3, 15, 1, 4, true);
    CHECK(depth == 3 && hot == 0);

    // Even consecutive full keeps while depth < 6 climb inside low band, never jumping to 15.
    df::update_adaptive_depth(depth, hot, cold, 3, 15, 3, 3, true);
    CHECK(depth == 4 && hot == 0);
    df::update_adaptive_depth(depth, hot, cold, 3, 15, 4, 4, true);
    CHECK(depth == 5 && hot == 0);
    df::update_adaptive_depth(depth, hot, cold, 3, 15, 5, 5, true);
    CHECK(depth == 6 && hot == 0);

    // At depth >= 6: one hot step primes streak; a second consecutive promotes directly -> 15.
    df::update_adaptive_depth(depth, hot, cold, 3, 15, 5, 6, true);
    CHECK(depth == 6 && hot == 1);
    df::update_adaptive_depth(depth, hot, cold, 3, 15, 3, 6, true);  // cold resets streak & decays -> 5
    CHECK(depth == 5 && hot == 0);
    df::update_adaptive_depth(depth, hot, cold, 3, 15, 5, 5, true);  // back to 6
    CHECK(depth == 6 && hot == 0);
    df::update_adaptive_depth(depth, hot, cold, 3, 15, 4, 4, true);  // branching max_possible < 6 still primes streak
    CHECK(depth == 7 && hot == 1);
    df::update_adaptive_depth(depth, hot, cold, 3, 15, 5, 7, true);  // second hot step jumps 7 -> 15
    CHECK(depth == 15 && hot == 0 && cold == 0);

    // High gear stays pinned across single keep == 3, drops 15 -> 6 on second consecutive keep <= 3.
    df::update_adaptive_depth(depth, hot, cold, 3, 15, 3, 10, true);
    CHECK(depth == 15 && cold == 1);
    df::update_adaptive_depth(depth, hot, cold, 3, 15, 4, 10, true);
    CHECK(depth == 15 && cold == 0);
    df::update_adaptive_depth(depth, hot, cold, 3, 15, 3, 10, true);
    CHECK(depth == 15 && cold == 1);
    df::update_adaptive_depth(depth, hot, cold, 3, 15, 2, 10, true);
    CHECK(depth == 6 && hot == 0 && cold == 0);

    // Single keep <= 1 drops immediately 15 -> 6.
    depth = 15; hot = 0; cold = 0;
    df::update_adaptive_depth(depth, hot, cold, 3, 15, 1, 10, true);
    CHECK(depth == 6 && hot == 0 && cold == 0);

    // Degenerate plan.n == 1 (max_possible == 0, keep == 0): decays safely in low band, drops 15 -> 6 in high gear.
    depth = 6; hot = 1; cold = 0;
    df::update_adaptive_depth(depth, hot, cold, 3, 15, 0, 0, true);
    CHECK(depth == 5 && hot == 0);
    depth = 15; hot = 0; cold = 0;
    df::update_adaptive_depth(depth, hot, cold, 3, 15, 0, 0, true);
    CHECK(depth == 6 && hot == 0 && cold == 0);

    // Randomized sweep: invariant is depth is strictly in {3, 4, 5, 6, 7, 15} (never 8..14).
    depth = 6; hot = 0; cold = 0;
    uint32_t rng = 0x12345678u;
    for (int step = 0; step < 500; ++step) {
        rng = rng * 1664525u + 1013904223u;
        const int max_p = (depth <= 7) ? (3 + int(rng % 5)) : (5 + int(rng % 11));
        const int keep = int((rng >> 8) % uint32_t(max_p + 1));
        df::update_adaptive_depth(depth, hot, cold, 3, 15, keep, max_p, true);
        CHECK((depth >= 3 && depth <= 7) || depth == 15);
    }
}

static void test_standard_adapter() {
    int depth = 6, hot = 0, cold = 0;
    df::update_adaptive_depth(depth, hot, cold, 3, 12, 4, 4, false);
    CHECK(depth == 7);
    df::update_adaptive_depth(depth, hot, cold, 3, 12, 2, 4, false);
    CHECK(depth == 6);
    depth = 12;
    df::update_adaptive_depth(depth, hot, cold, 4, 15, 2, 4, false);
    CHECK(depth == 11);
    df::update_adaptive_depth(depth, hot, cold, 4, 15, 4, 4, false);
    CHECK(depth == 12);
    df::update_adaptive_depth(depth, hot, cold, 4, 15, 4, 4, false);
    CHECK(depth == 13);
    depth = 3;
    df::update_adaptive_depth(depth, hot, cold, 3, 12, 0, 3, false);
    CHECK(depth == 3);
    depth = 12;
    df::update_adaptive_depth(depth, hot, cold, 3, 12, 10, 10, false);
    CHECK(depth == 12);
}

int main() {
    test_mode_policies();
    test_two_band_hysteresis();
    test_standard_adapter();
    std::printf("MUSE_W24P_MODE_POLICY_CPU_PASS %d checks\n", checks);
    return 0;
}
