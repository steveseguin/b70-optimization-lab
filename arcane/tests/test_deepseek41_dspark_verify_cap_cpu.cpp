// CPU-only regression for confidence narrowing and the post-draft ceiling. This does not run
// the DeepSeek graph or establish GPU token parity.
#include "../src/models/deepseek41_verify_width.hpp"

#include <cassert>
#include <iostream>
#include <limits>
#include <string>

using namespace b70::dsv41_verify_width;

static bool rejects(auto parse) {
    try { parse(); }
    catch (const std::invalid_argument&) { return true; }
    return false;
}

static unsigned test_cap() {
    unsigned cases = 0;
    for (int depth = 1; depth <= 5; ++depth) {
        assert(parse_cap(nullptr, depth) == depth);
        ++cases;
        for (int wanted = 1; wanted <= 9; ++wanted) {
            const char arg[] = {static_cast<char>('0' + wanted), 0};
            if (wanted > depth) {
                assert(rejects([&] { parse_cap(arg, depth); }));
                ++cases;
                continue;
            }
            const int verify_cap = parse_cap(arg, depth);
            for (int budget = 0; budget <= depth; ++budget) {
                for (int produced = 0; produced <= budget; ++produced) {
                    const int kept = limit_proposals(produced, verify_cap);
                    assert(kept == (produced < wanted ? produced : wanted));
                    assert(kept >= 0 && kept <= produced && kept <= budget);
                    assert(limit_proposals(produced, parse_cap(nullptr, depth)) == produced);
                    ++cases;
                }
            }
        }
    }
    for (const char* bad : {"", "0", " 3", "3 ", "+3", "-3", "3.0", "3x", "03", "123456789999"}) {
        assert(rejects([&] { parse_cap(bad, 5); }));
        ++cases;
    }
    return cases;
}

static unsigned test_parsers() {
    unsigned cases = 0;
    for (int depth = 1; depth <= 5; ++depth) {
        assert(parse_tail_from(nullptr, depth) == std::min(3, depth - 1));
        ++cases;
        for (int index = 0; index < depth; ++index) {
            assert(parse_tail_from(std::to_string(index).c_str(), depth) == index);
            ++cases;
        }
        assert(rejects([&] { parse_tail_from(std::to_string(depth).c_str(), depth); }));
        ++cases;
    }
    for (const char* bad : {"", " ", " 3", "3 ", "\t3", "3\n", "+3", "-1", "-0", "00", "03", "0x1", "3.0",
                            "3x", "1e0", "2147483648", "9999999999999999999999999"}) {
        assert(rejects([&] { parse_tail_from(bad, 5); }));
        ++cases;
    }
    assert(rejects([&] { parse_tail_from("0", 0); }));
    ++cases;
    assert(parse_tail_p_min(nullptr) == 0.0f);
    assert(parse_tail_p_min("0") == 0.0f);
    assert(parse_tail_p_min("1.0") == 1.0f);
    assert(parse_tail_p_min(".625") == 0.625f);
    assert(parse_tail_p_min("3e-1") == 0.30f);
    cases += 5;
    assert(parse_lossless_p_min(nullptr) == 0.50f);
    assert(parse_lossless_p_min(nullptr, 0.55f) == 0.55f);
    assert(parse_lossless_p_min(nullptr, 0.0f) == 0.0f);
    assert(parse_lossless_p_min("0", 0.55f) == 0.0f);
    assert(parse_lossless_p_min("1.0") == 1.0f);
    assert(parse_lossless_p_min(".625") == 0.625f);
    assert(parse_lossless_p_min("3e-1") == 0.30f);
    cases += 7;
    for (const char* bad : {"", " ", " 0.5", "0.5 ", "\t0", "\n1", "\v.4", "\f.4", "\r.4", "1\n",
                            "0. 5", "0.5x", ".", "nan", "NaN", "inf", "-Inf", "-0.01", "1.001", "1e99", "1e-50",
                            "-1e-50"}) {
        assert(rejects([&] { parse_tail_p_min(bad); }));
        assert(rejects([&] { parse_lossless_p_min(bad, 0.55f); }));
        assert(rejects([&] { resolve_p_min_for_mode(false, "0.55", bad); }));
        cases += 3;
    }
    return cases;
}

static unsigned test_mode_cutoffs() {
    unsigned cases = 0;
    const struct {
        const char* p_min;
        const char* lossless_p_min;
        float balanced, lossless;
        int balanced_width, lossless_width;
    } inputs[] = {
        {nullptr, nullptr, 0.30f, 0.50f, 4, 2},
        {"",      nullptr, 0.30f, 0.50f, 4, 2},
        {"0.30",  nullptr, 0.30f, 0.30f, 4, 4},  // Explicit even when equal to the Balanced default.
        {"0.55",  nullptr, 0.55f, 0.55f, 1, 1},
        {"0.0",   nullptr, 0.00f, 0.00f, 5, 5},
        {nullptr, "0.40",  0.30f, 0.40f, 4, 3},
        {"",      "0.0",   0.30f, 0.00f, 4, 5},
        {"0.55",  "0.40",  0.55f, 0.40f, 1, 3},
        {"0.0",   "0.50",  0.00f, 0.50f, 5, 2},
        {"0.55",  "0.0",   0.55f, 0.00f, 1, 5},
    };
    const float scores[] = {0.0f, 0.50f, 0.40f, 0.30f, 0.20f};
    for (const auto& input : inputs) {
        VerifyWidthPolicy policy;
        for (bool balanced : {false, true, false, true}) {
            policy.p_min = resolve_p_min_for_mode(balanced, input.p_min, input.lossless_p_min);
            assert(policy.p_min == (balanced ? input.balanced : input.lossless));
            assert(policy.needs_confidence() == (policy.p_min > 0.0f));
            assert(policy.needs_confidence(true));  // Telemetry still needs scores at zero cutoff.
            const float* conf = policy.needs_confidence() ? scores : nullptr;
            assert(select_verify_proposals(conf, 5, policy) ==
                   (balanced ? input.balanced_width : input.lossless_width));
            ++cases;
        }
    }
    for (const char* bad : {"0.5x", "NaN", "inf", "-0.01", "1.001"}) {
        assert(rejects([&] { resolve_p_min_for_mode(true, bad, "0.50"); }));
        assert(rejects([&] { resolve_p_min_for_mode(false, bad, nullptr); }));
        cases += 2;
    }
    // A tail-only cutoff still runs the confidence head, and cannot relax the Lossless cutoff.
    for (bool balanced : {true, false, true}) {
        const VerifyWidthPolicy policy{.p_min = resolve_p_min_for_mode(balanced, "0", "0.50"), .tail_p_min = 0.40f};
        assert(policy.needs_confidence());
        assert(select_verify_proposals(scores, 5, policy) == (balanced ? 3 : 2));
        ++cases;
    }
    return cases;
}

static unsigned test_selection() {
    unsigned cases = 0;
    const auto check = [&](int expected, const float* conf, int produced, VerifyWidthPolicy policy = {}) {
        assert(select_verify_proposals(conf, produced, policy) == expected);
        ++cases;
    };

    // Compare with the original p_min-only loop followed by the graph cap,
    // for every pass/fail pattern at each supported draft length.
    for (int nd = 1; nd <= 5; ++nd) {
        for (int mask = 0; mask < (1 << nd); ++mask) {
            float conf[5]{};
            for (int i = 0; i < nd; ++i) conf[i] = (mask & (1 << i)) ? 0.30f : 0.29f;
            for (int floor = 0; floor <= 5; ++floor) {
                int old = 0;
                while (old < nd && (old < floor || conf[old] >= 0.30f)) ++old;
                for (int cap = 1; cap <= 5; ++cap)
                    check(limit_proposals(old, cap), conf, nd, {.min_nd = floor, .verify_cap = cap});
            }
        }
    }

    const float scores[] = {0.1f, 0.30f, 0.4f, 0.5f, 0.45f};
    check(5, scores, 5);
    check(0, scores, 5, {.min_nd = 0});
    check(3, scores, 5, {.tail_p_min = 0.6f});
    check(4, scores, 5, {.tail_p_min = 0.5f});  // Equality at index 3 passes.
    check(4, scores, 5, {.tail_from = 4, .tail_p_min = 1.0f});
    check(1, scores, 5, {.tail_from = 0, .tail_p_min = 0.5f});  // min_nd=1 protects index 0.
    check(1, scores, 5, {.tail_from = 1, .tail_p_min = 0.5f});
    check(4, scores, 5, {.min_nd = 4, .tail_p_min = 0.6f});
    check(3, scores, 5, {.p_min = 0.0f, .min_nd = 0, .tail_p_min = 0.6f});
    check(1, scores, 5, {.p_min = 0.4f, .tail_from = 1, .tail_p_min = 0.2f});
    check(2, scores, 5, {.tail_p_min = 0.6f, .verify_cap = 2});
    check(3, scores, 5, {.tail_p_min = 0.6f, .verify_cap = 4});
    check(2, scores, 2, {.min_nd = 5, .tail_p_min = 1.0f});
    check(1, scores, 5, {.min_nd = 5, .verify_cap = 1});
    check(0, scores, 5, {.verify_cap = 0});
    check(0, scores, 5, {.verify_cap = -1});
    check(0, scores, 0);
    check(0, scores, -1);
    check(2, nullptr, 5, {.tail_p_min = 0.8f, .verify_cap = 2});
    check(2, nullptr, 2);

    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float missing[] = {nan, 0.9f, nan, 0.9f, nan};
    check(2, missing, 5);
    check(0, missing, 5, {.min_nd = 0});
    check(4, missing, 5, {.p_min = 0.0f, .tail_p_min = 0.8f});
    check(5, missing, 5, {.p_min = 0.0f});
    check(3, missing, 5, {.p_min = 0.0f, .verify_cap = 3});
    return cases;
}

int main() {
    const unsigned cap = test_cap(), parsers = test_parsers(), modes = test_mode_cutoffs(), selection = test_selection();
    std::cout << "DeepSeek41 DSpark verify cap: " << cap + parsers + modes + selection << " CPU cases passed ("
              << cap << " cap, " << parsers << " parser, " << modes << " mode, " << selection << " selection)\n";
}
