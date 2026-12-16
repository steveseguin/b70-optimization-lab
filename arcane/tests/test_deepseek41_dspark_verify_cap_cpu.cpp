// CPU-only regression for confidence narrowing and the post-draft ceiling. This does not run
// the DeepSeek graph or establish GPU token parity.
#ifndef B70_SHARED_HOST_ONLY
#define B70_SHARED_HOST_ONLY
#endif
#include "../src/models/deepseek41_dspark.hpp"

#include <cassert>
#include <iostream>
#include <limits>
#include <numeric>
#include <string>

using namespace b70::dsv41_verify_width;
using ConfidenceStats = b70::dsv41_dspark::ConfidenceStats<5>;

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
    assert(parse_cum_p_min(nullptr) == 0.0f);
    assert(parse_cum_p_min("0") == 0.0f);
    assert(parse_cum_p_min("1") == 1.0f);
    assert(parse_cum_p_min("0.15") == 0.15f);
    cases += 4;
    assert(parse_lossless_p_min(nullptr) == 0.50f);
    assert(parse_lossless_p_min(nullptr, 0.55f) == 0.55f);
    assert(parse_lossless_p_min(nullptr, 0.0f) == 0.0f);
    assert(parse_lossless_p_min("0", 0.55f) == 0.0f);
    assert(parse_lossless_p_min("1.0") == 1.0f);
    assert(parse_lossless_p_min(".625") == 0.625f);
    assert(parse_lossless_p_min("3e-1") == 0.30f);
    cases += 7;
    for (const char* bad : {"", " ", " 0.5", "0.5 ", "\t0", "\n1", "\v.4", "\f.4", "\r.4", "1\n",
                            "0. 5", "0.5x", ".", "nan", "NaN", "inf", "-Inf", "-0.01", "1.01", "1.001", "1e99", "1e-50",
                            "-1e-50"}) {
        assert(rejects([&] { parse_tail_p_min(bad); }));
        assert(rejects([&] { parse_cum_p_min(bad); }));
        assert(rejects([&] { parse_lossless_p_min(bad, 0.55f); }));
        assert(rejects([&] { resolve_p_min_for_mode(false, "0.55", bad); }));
        cases += 4;
    }
    return cases;
}

static std::string report(const ConfidenceStats& stats) {
    std::FILE* file = std::tmpfile();
    assert(file);
    stats.print(file);
    std::rewind(file);
    std::string text;
    char line[1024];
    while (std::fgets(line, sizeof(line), file)) text += line;
    assert(!std::ferror(file));
    std::fclose(file);
    return text;
}

static void check_totals(const ConfidenceStats& stats) {
    const auto& total = stats.lifetime();
    const auto& lossless = stats.mode(false);
    const auto& balanced = stats.mode(true);
    assert(total.draft_calls == lossless.draft_calls + balanced.draft_calls);
    assert(total.observations == lossless.observations + balanced.observations);
    assert(total.proposed == lossless.proposed + balanced.proposed);
    assert(total.verified == lossless.verified + balanced.verified);
    assert(total.accepted == lossless.accepted + balanced.accepted);
    const auto check_bins = [&](auto member) {
        for (size_t i = 0; i < (total.*member).size(); ++i)
            assert((total.*member)[i] == (lossless.*member)[i] + (balanced.*member)[i]);
    };
    using Counts = ConfidenceStats::Counts;
    check_bins(&Counts::hist);
    check_bins(&Counts::verified_hist);
    check_bins(&Counts::acc_hist);
    check_bins(&Counts::samples);
    check_bins(&Counts::conf_sum);
    check_bins(&Counts::verified_by_pos);
    check_bins(&Counts::accepted_by_pos);

    const auto sum = [](const auto& bins) { return std::accumulate(bins.begin(), bins.end(), uint64_t{0}); };
    const auto tokens = [](const auto& bins) {
        uint64_t n = 0;
        for (size_t i = 1; i < bins.size(); ++i) n += i * bins[i];
        return n;
    };
    for (const auto* c : {&total, &lossless, &balanced}) {
        assert(sum(c->hist) == c->draft_calls && tokens(c->hist) == c->proposed);
        assert(sum(c->verified_hist) == c->observations && tokens(c->verified_hist) == c->verified);
        assert(sum(c->acc_hist) == c->observations && tokens(c->acc_hist) == c->accepted);
        assert(sum(c->verified_by_pos) == c->verified && sum(c->accepted_by_pos) == c->accepted);
        assert(c->accepted <= c->verified && c->verified <= c->proposed);
    }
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
        ConfidenceStats stats(5, true, input.p_min, input.lossless_p_min);
        VerifyWidthPolicy policy;
        for (bool balanced : {false, true, false, true}) {
            stats.set_balanced_mode(balanced);
            policy.p_min = stats.effective_p_min();
            assert(policy.p_min == (balanced ? input.balanced : input.lossless));
            assert(policy.needs_confidence() == (policy.p_min > 0.0f));
            assert(policy.needs_confidence(true));  // Telemetry still needs scores at zero cutoff.
            const float* conf = policy.needs_confidence() ? scores : nullptr;
            const int width = select_verify_proposals(conf, 5, policy);
            assert(width == (balanced ? input.balanced_width : input.lossless_width));
            stats.observe_draft(width, 5, scores);
            stats.observe_accepted(width, width);
            check_totals(stats);
            ++cases;
        }
        // A common global override (even zero) must never collapse the two modes.
        for (bool balanced : {false, true}) {
            const auto& c = stats.mode(balanced);
            const int width = balanced ? input.balanced_width : input.lossless_width;
            assert(c.draft_calls == 2 && c.samples[4] == 2 && c.hist[size_t(width)] == 2 && c.acc_hist[size_t(width)] == 2);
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

static unsigned test_mode_stats() {
    ConfidenceStats stats(5, true, nullptr, nullptr);
    assert(report(stats).empty());
    // Model the graph's nullable attachment and commit boundary, without device layouts.
    ConfidenceStats* drafter = nullptr;
    const auto transition = [&](int mode, bool layout_ok = true) {
        if ((mode != 0 && mode != 1) || !layout_ok) return false;
        if (drafter) drafter->set_balanced_mode(mode == 1);
        return true;
    };
    assert(transition(1));
    assert(stats.lifetime().draft_calls == 0 && stats.effective_p_min() == 0.50f);
    drafter = &stats;
    const float mixed[] = {1.0f, 0.75f, 0.375f, 0.375f, 0.125f};
    const float full[] = {0.5f, 0.5f, 0.5f, 0.5f, 0.5f};
    const auto step = [&](const float* scores, int expected, int cap, int accepted) {
        const int width = select_verify_proposals(scores, 5, {.p_min = stats.effective_p_min()});
        assert(width == expected);
        stats.observe_draft(width, 5, scores);
        stats.observe_accepted(limit_proposals(width, cap), accepted);
        check_totals(stats);
    };
    assert(transition(0) && stats.effective_p_min() == 0.50f);
    step(mixed, 2, 5, 1);
    const auto first = report(stats);
    assert(first.find("mode=balanced") == std::string::npos);
    assert(!transition(2) && !transition(1, false));
    assert(stats.effective_p_min() == 0.50f && report(stats) == first);

    assert(transition(1) && stats.effective_p_min() == 0.30f);
    step(mixed, 4, 3, 2);
    stats.observe_draft(0, 0, nullptr);  // nonfinite proposal, no verification
    const auto both = report(stats);
    assert(!transition(0, false));
    assert(stats.effective_p_min() == 0.30f && report(stats) == both);
    assert(transition(1) && report(stats) == both);
    assert(transition(0) && stats.effective_p_min() == 0.50f);
    step(full, 5, 5, 4);

    const auto& balanced = stats.mode(true);
    const auto& lossless = stats.mode(false);
    assert(balanced.draft_calls == 2 && balanced.observations == 1);
    assert(balanced.proposed == 4 && balanced.verified == 3 && balanced.accepted == 2);
    assert(balanced.hist[0] == 1 && balanced.hist[4] == 1 && balanced.verified_hist[3] == 1 && balanced.acc_hist[2] == 1);
    assert(lossless.draft_calls == 2 && lossless.observations == 2);
    assert(lossless.proposed == 7 && lossless.verified == 7 && lossless.accepted == 5);
    assert(lossless.hist[2] == 1 && lossless.hist[5] == 1 && lossless.acc_hist[1] == 1 && lossless.acc_hist[4] == 1);
    assert(balanced.samples[4] == 1 && balanced.conf_sum[4] == 0.125);
    assert(lossless.samples[4] == 2 && lossless.conf_sum[4] == 0.625);
    const auto lines = report(stats);
    assert(std::count(lines.begin(), lines.end(), '\n') == 3);
    assert(lines.starts_with("[DeepSeek41] DSpark conf_stats: drafts=4 observations=3 "
                             "mean_conf=0.8333,0.6667,0.4167,0.4167,0.2500 samples=3,3,3,3,3 "
                             "verified=3,3,2,1,1 accepted=3,2,1,1,0 proposed_hist=1,0,1,0,1,1 "
                             "accepted_hist=0,1,1,0,1,0\n"));
    assert(lines.find("conf_stats_mode: mode=balanced cutoff=0.3 draft_calls=2 proposed=4 verified=3 accepted=2 "
                      "observations=1 mean_conf=1.0000,0.7500,0.3750,0.3750,0.1250") != std::string::npos);
    assert(lines.find("proposed_hist=1,0,0,0,1,0 verified_hist=0,0,0,1,0,0 accepted_hist=0,0,1,0,0,0\n")
           != std::string::npos);
    assert(lines.find("conf_stats_mode: mode=lossless cutoff=0.5 draft_calls=2 proposed=7 verified=7 accepted=5 "
                      "observations=2") != std::string::npos);
    return 7;  // unattached, two rejected switches, three committed modes and the report
}

static unsigned test_stats_boundaries() {
    unsigned cases = 0;
    const float scores[5] = {1, 1, 1, 1, 1};
    for (int bad_depth : {0, 6}) {
        assert(rejects([&] { ConfidenceStats(bad_depth, true, nullptr, nullptr); }));
        ++cases;
    }
    ConfidenceStats partial(3, true, "0.625", "0");
    partial.set_balanced_mode(true);
    partial.observe_draft(0, 0, nullptr);
    assert(report(partial).starts_with("[DeepSeek41] DSpark conf_stats: drafts=1 observations=0 "
                                       "mean_conf=-,-,- samples=0,0,0 verified=0,0,0 accepted=0,0,0 "
                                       "proposed_hist=1,0,0,0 accepted_hist=0,0,0,0\n"));
    partial.observe_draft(1, 2, scores);
    partial.observe_accepted(0, 0);
    check_totals(partial);
    const auto short_report = report(partial);
    assert(short_report.find("mode=balanced cutoff=0.625 ") != std::string::npos);
    assert(short_report.find("mean_conf=1.0000,1.0000,- samples=1,1,0") != std::string::npos);
    assert(short_report.find("mode=lossless") == std::string::npos);
    cases += 2;
    for (int depth = 1; depth <= 5; ++depth) {
        ConfidenceStats disabled(depth, false, nullptr, nullptr);
        disabled.observe_draft(depth, depth, scores);
        disabled.observe_accepted(depth, depth);
        assert(disabled.lifetime().draft_calls == 0 && disabled.lifetime().observations == 0);
        assert(report(disabled).empty());
        check_totals(disabled);
        ++cases;

        ConfidenceStats stats(depth, true, "0", "0");
        stats.observe_draft(-1, depth, scores);
        stats.observe_draft(0, depth + 1, scores);
        stats.observe_draft(depth, depth - 1, scores);
        stats.observe_draft(depth, depth, nullptr);
        stats.observe_accepted(-1, 0);
        stats.observe_accepted(depth + 1, 0);
        stats.observe_accepted(depth, -1);
        stats.observe_accepted(depth, depth + 1);
        assert(!stats.lifetime().draft_calls && !stats.lifetime().observations);
        check_totals(stats);
        ++cases;
        for (int width = 0; width <= depth; ++width) {
            for (int verified = 0; verified <= width; ++verified) {
                for (int accepted = 0; accepted <= verified; ++accepted) {
                    stats.set_balanced_mode((cases & 1) != 0);
                    stats.observe_draft(width, depth, scores);
                    stats.observe_accepted(verified, accepted);
                    check_totals(stats);
                    ++cases;
                }
            }
        }
        assert(stats.lifetime().acc_hist[size_t(depth)] == 1 && stats.lifetime().verified_hist[0] == uint64_t(depth + 1));
        const auto text = report(stats);
        assert(text.find("mode=lossless cutoff=0 ") != std::string::npos);
        assert(text.find("mode=balanced cutoff=0 ") != std::string::npos);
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

    VerifyWidthPolicy cumulative{.p_min = 0.0f};
    assert(cumulative.cum_p_min == 0.0f);
    assert(!cumulative.needs_confidence() && cumulative.needs_confidence(true));
    cumulative.cum_p_min = parse_cum_p_min("0.10");
    assert(cumulative.needs_confidence());
    ++cases;

    // Every score clears 0.50, but survival falls from ~0.146 to ~0.074 at index 3.
    const float moderate[] = {0.55f, 0.52f, 0.51f, 0.51f, 0.51f};
    check(5, moderate, 5, {.p_min = 0.50f, .cum_p_min = 0.0f});
    check(3, moderate, 5, {.p_min = 0.50f, .cum_p_min = 0.10f});
    check(3, moderate, 5, cumulative);
    check(4, moderate, 5, {.min_nd = 4, .cum_p_min = 0.10f});
    check(2, moderate, 5, {.verify_cap = 2, .cum_p_min = 0.10f});
    check(2, moderate, 2, cumulative);
    check(2, nullptr, 5, {.verify_cap = 2, .cum_p_min = 0.10f});
    check(1, moderate, 5, {.p_min = 0.53f, .cum_p_min = 0.10f});
    check(2, moderate, 5, {.tail_from = 2, .tail_p_min = 0.52f, .cum_p_min = 0.10f});

    const float halves[] = {0.5f, 0.5f, 0.5f};
    check(2, halves, 3, {.cum_p_min = 0.25f});  // Equality passes.
    check(0, halves, 3, {.min_nd = 0, .cum_p_min = 1.0f});
    const float above_one[] = {2.0f, 1.0f, 0.5f};
    check(2, above_one, 3, {.cum_p_min = 1.0f});  // Clamp finite scores to one.
    const float tenths[] = {0.1f, 0.1f};
    // The float product rounds up to the cutoff. The double product is just below it.
    check(1, tenths, 2, {.p_min = 0.0f, .cum_p_min = 0.1f * 0.1f});

    for (float bad : {nan, -0.1f, 0.0f, std::numeric_limits<float>::infinity()}) {
        const float prefix[] = {1.0f, bad, 1.0f, 1.0f, 1.0f};
        check(1, prefix, 5, cumulative);
        check(3, prefix, 5, {.p_min = 0.0f, .min_nd = 3, .cum_p_min = 0.10f});
        check(2, prefix, 5, {.min_nd = 3, .verify_cap = 2, .cum_p_min = 0.10f});
        check(5, prefix, 5, {.min_nd = 3, .tail_p_min = 1.0f, .cum_p_min = 0.0f});
    }
    return cases;
}

int main() {
    const unsigned cap = test_cap(), parsers = test_parsers(), modes = test_mode_cutoffs(), selection = test_selection();
    const unsigned stats = test_mode_stats() + test_stats_boundaries();
    std::cout << "DeepSeek41 DSpark verify cap: " << cap + parsers + modes + selection + stats << " CPU cases passed ("
              << cap << " cap, " << parsers << " parser, " << modes << " mode, " << selection << " selection, "
              << stats << " stats)\n";
}
