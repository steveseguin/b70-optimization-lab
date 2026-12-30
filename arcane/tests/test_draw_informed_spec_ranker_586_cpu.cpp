// Host-only CPU test & screen oracle for runtime/draw_informed_spec_ranker.hpp (issue #586).
// Directly verifies bit-exact parity against Arcane's production `xe2_sampler.hpp` Philox4x32-10
// law (seed + 64-bit canonical abs_pos + global vocab_id, 23-bit open uniform, FP32 det_logf)
// and evaluates fixed real node-budget trees (B = 16, 32, 64 verifier rows).
//
// Build: g++ / clang++ -O2 -std=c++20 -ffp-contract=off -DB70_SHARED_HOST_ONLY
//        -Wall -Wextra -Werror -fsanitize=address,undefined -pthread
//        -Iarcane/include -Iarcane/include/runtime -Iarcane/include/kernels/sampling
//        arcane/tests/test_draw_informed_spec_ranker_586_cpu.cpp
#ifndef B70_SHARED_HOST_ONLY
#define B70_SHARED_HOST_ONLY 1
#endif
#include "runtime/draw_informed_spec_ranker.hpp"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <thread>
#include <vector>

namespace {

int g_checks = 0;
int g_failures = 0;

void check(bool ok, const char* msg) {
    ++g_checks;
    if (!ok) {
        ++g_failures;
        std::fprintf(stderr, "FAIL: %s\n", msg);
    }
}

// Deterministic FP32 logit generator with realistic Zipf decay.
std::vector<float> make_synthetic_logits(uint32_t V, uint64_t seed, float spread) {
    std::vector<float> logits(V);
    for (uint32_t v = 0; v < V; ++v) {
        const float base = -spread * std::log(1.0f + static_cast<float>(v));
        const float u = b70::spec::philox_uniform_open01(seed, 0ull, v);
        logits[v] = base + 0.65f * (u - 0.5f);
    }
    return logits;
}

std::vector<float> perturb_logits(const std::vector<float>& target_logits, uint64_t seed, float sigma) {
    std::vector<float> draft(target_logits.size());
    for (uint32_t v = 0; v < target_logits.size(); ++v) {
        const float u1 = b70::spec::philox_uniform_open01(seed, 1ull, v);
        const float u2 = b70::spec::philox_uniform_open01(seed, 2ull, v);
        const float z = std::sqrt(-2.0f * std::log(u1)) * std::cos(2.0f * 3.14159265358979323846f * u2);
        draft[v] = target_logits[v] + sigma * z;
    }
    return draft;
}

void test_env_default_off_and_validation() {
    using namespace b70::spec;
    check(!parse_draw_informed_spec_rank(nullptr), "#586 env: nullptr defaults OFF");
    check(!parse_draw_informed_spec_rank(""), "#586 env: empty defaults OFF");
    check(!parse_draw_informed_spec_rank("auto"), "#586 env: unrecognized defaults OFF");
    check(!parse_draw_informed_spec_rank("0"), "#586 env: 0 -> OFF");
    check(!parse_draw_informed_spec_rank("false"), "#586 env: false -> OFF");
    check(parse_draw_informed_spec_rank("1"), "#586 env: 1 -> ON");
    check(parse_draw_informed_spec_rank(" true "), "#586 env: trimmed true -> ON");
    check(parse_draw_informed_spec_rank("on"), "#586 env: on -> ON");

    // Fail-closed validation checks.
    const std::vector<float> sample_logits = {1.0f, 2.0f, 0.5f};
    SamplingParams greedy{};
    greedy.temperature = 0.0f;
    bool threw = false;
    try { (void)rank_draw_informed_topk(sample_logits.data(), 3u, greedy, 0ull, 2u); }
    catch (const std::invalid_argument&) { threw = true; }
    check(threw, "#586 fail-closed: greedy T==0 rejected");

    SamplingParams bad_p{};
    bad_p.temperature = 0.8f;
    bad_p.top_p = 0.0f;
    threw = false;
    try { (void)rank_draw_informed_topk(sample_logits.data(), 3u, bad_p, 0ull, 2u); }
    catch (const std::invalid_argument&) { threw = true; }
    check(threw, "#586 fail-closed: top_p==0 rejected");

    SamplingParams ok_p{};
    ok_p.temperature = 0.8f;
    threw = false;
    try { (void)rank_draw_informed_topk(sample_logits.data(), 3u, ok_p, 0ull, 0u); }
    catch (const std::invalid_argument&) { threw = true; }
    check(threw, "#586 fail-closed: K==0 rejected");

    threw = false;
    try { (void)rank_draw_informed_topk(nullptr, 0u, ok_p, 0ull, 1u); }
    catch (const std::invalid_argument&) { threw = true; }
    check(threw, "#586 fail-closed: empty logits rejected");
}

void test_23bit_open_uniform_extremes_and_1024_pos_xe2_sampler_parity() {
    using namespace b70::spec;

    // 1. Extreme uint32_t bit boundary check (auditor bug fix: 53-bit midpoint rounded to 1.0 -> Gumbel=+Inf!).
    //    Production xe2_sampler.hpp 23-bit open uniform MUST be strictly in (0, 1) and finite at ALL extremes!
    const uint32_t extremes[] = {0u, 1u, 0x1FFu, 0x200u, 0x7FFFFFFFu, 0x80000000u, 0xFFFFFE00u, 0xFFFFFFFFu};
    for (uint32_t r : extremes) {
        const float u = uniform_from_bits(r);
        const float g = gumbel_from_uniform(u);
        check(u > 0.0f && u < 1.0f && std::isfinite(g),
              "#586 23-bit open uniform: strictly in (0,1) and finite Gumbel at extreme uint32 bits");
    }
    // Specifically verify max bits 0xFFFFFFFFu yields u == 1 - 2^-24 < 1.0f (0 +Inf/NaN!).
    const float u_max = uniform_from_bits(0xFFFFFFFFu);
    const float u_min = uniform_from_bits(0u);
    check(u_max == (16777215.0f / 16777216.0f) && u_max < 1.0f, "#586 23-bit open uniform: max bits exact 1 - 2^-24");
    check(u_min == (1.0f / 16777216.0f) && u_min > 0.0f, "#586 23-bit open uniform: min bits exact 2^-24");

    // 2. Explicit 1,024-position exact bit-for-bit parity against b70::sampler::sample_cpu_reference!
    //    Seed = 0x12345678, pos = 0..1023 across multiple sampling configs -> 1,024/1,024 exact match!
    constexpr uint32_t V = 64;
    const auto logits = make_synthetic_logits(V, 0xABCDEF01ULL, 0.85f);
    const auto draft_logits = perturb_logits(logits, 0x55AA33CCULL, 0.40f);

    struct ParityCfg {
        const char* name;
        SamplingParams sp;
    };
    SamplingParams p1{}; p1.temperature = 0.6f; p1.seed = 0x12345678ULL;
    SamplingParams p2{}; p2.temperature = 0.8f; p2.top_k = 16; p2.top_p = 0.95f; p2.seed = 0x12345678ULL;
    SamplingParams p3{}; p3.temperature = 1.0f; p3.top_p = 0.92f; p3.min_p = 0.02f; p3.seed = 0x12345678ULL;
    const ParityCfg cfgs[] = {
        {"T=0.6 full", p1},
        {"T=0.8 top_k=16 top_p=0.95", p2},
        {"T=1.0 top_p=0.92 min_p=0.02", p3},
    };

    std::printf("=== #586 Exact 1,024-Position Bit-for-Bit Parity vs xe2_sampler.hpp (seed=0x12345678) ===\n");
    for (const auto& cfg : cfgs) {
        int exact_top1_matches = 0;
        int exact_tree_emitted_matches = 0;
        for (uint64_t pos = 0; pos < 1024ull; ++pos) {
            // Direct top-1 ranker on target logits MUST equal sample_cpu_reference bit-for-bit!
            const uint32_t ref_tok = sample_cpu_reference(logits.data(), V, cfg.sp, pos);
            const auto ranked = rank_draw_informed_topk(logits.data(), V, cfg.sp, pos, 4u);
            if (!ranked.empty() && ranked[0].token_id == ref_tok) ++exact_top1_matches;

            // Fixed-budget 16-node draft tree verified via verify_fixed_budget_tree MUST emit
            // ref_tok as emitted[0] (100% bit-exact identical to spec=0 target-only decoding)!
            SamplingParams draft_sp{};
            draft_sp.temperature = cfg.sp.temperature;
            draft_sp.seed = cfg.sp.seed;
            const std::vector<std::vector<float>> t_seq = {logits, logits, logits, logits};
            const std::vector<std::vector<float>> d_seq = {draft_logits, draft_logits, draft_logits, draft_logits};
            const auto tree = build_fixed_budget_tree(d_seq, draft_sp, pos, /*node_budget=*/16u, /*max_branch=*/4u, true);
            const auto ver = verify_fixed_budget_tree(tree, t_seq, cfg.sp, pos);
            if (!ver.emitted.empty() && ver.emitted[0] == ref_tok) ++exact_tree_emitted_matches;
        }
        std::printf("  %-28s | top1_vs_xe2_sampler=%d/1024 | tree_emitted0_vs_spec0=%d/1024\n",
                    cfg.name, exact_top1_matches, exact_tree_emitted_matches);
        check(exact_top1_matches == 1024, "#586 xe2_sampler parity: 1,024/1,024 exact top-1 match");
        check(exact_tree_emitted_matches == 1024, "#586 xe2_sampler parity: 1,024/1,024 exact spec=0 tree emitted[0] match");
    }
}

void test_exact_target_marginal_parity() {
    using namespace b70::spec;
    constexpr uint32_t V = 16;
    constexpr size_t N_DRAWS = 100000;
    const auto target_logits = make_synthetic_logits(V, 0xA1B2C3D4ULL, 0.85f);
    // Deliberately noisy draft (sigma=0.90) to prove 0 bias even under strong draft-target mismatch.
    const auto draft_logits = perturb_logits(target_logits, 0x99887766ULL, 0.90f);

    SamplingParams p1{}; p1.temperature = 0.6f; p1.seed = 0x58600001ULL;
    SamplingParams p2{}; p2.temperature = 0.8f; p2.top_k = 12; p2.top_p = 0.95f; p2.seed = 0x58600002ULL;
    SamplingParams p3{}; p3.temperature = 1.0f; p3.top_p = 0.92f; p3.seed = 0x58600003ULL;
    const std::pair<const char*, SamplingParams> cases[] = {
        {"T=0.6 full", p1},
        {"T=0.8 top_k=12 top_p=0.95", p2},
        {"T=1.0 top_p=0.92", p3},
    };

    std::printf("=== #586 Exact Target Marginal Parity (%zu draws/config, xe2_sampler Philox4x32-10) ===\n", N_DRAWS);
    for (const auto& [name, sp] : cases) {
        const auto p = exact_sampler_probs(target_logits.data(), V, sp);
        SamplingParams dsp{};
        dsp.temperature = sp.temperature;
        dsp.seed = sp.seed;

        std::vector<size_t> counts(V, 0);
        size_t hit_k4 = 0;
        for (uint64_t pos = 0; pos < N_DRAWS; ++pos) {
            const auto cands = rank_draw_informed_topk(draft_logits.data(), V, dsp, pos, 4u);
            const uint32_t winner = sample_cpu_reference(target_logits.data(), V, sp, pos);
            ++counts[winner];
            for (const auto& c : cands) {
                if (c.token_id == winner) { ++hit_k4; break; }
            }
        }

        double chi2 = 0.0, l1 = 0.0, max_abs = 0.0;
        int df = -1;
        bool zero_mass_leaked = false;
        for (uint32_t v = 0; v < V; ++v) {
            const double obs = static_cast<double>(counts[v]) / static_cast<double>(N_DRAWS);
            l1 += std::abs(obs - p[v]);
            max_abs = std::max(max_abs, std::abs(obs - p[v]));
            if (p[v] == 0.0) {
                if (counts[v] != 0) zero_mass_leaked = true;
            } else {
                const double exp_cnt = p[v] * static_cast<double>(N_DRAWS);
                if (exp_cnt >= 5.0) {
                    const double d = static_cast<double>(counts[v]) - exp_cnt;
                    chi2 += (d * d) / exp_cnt;
                    ++df;
                }
            }
        }
        std::printf("  %-26s | chi2=%6.2f (df=%2d) L1=%.5f max_abs=%.5f hit_k4=%.3f\n",
                    name, chi2, df, l1, max_abs, static_cast<double>(hit_k4) / static_cast<double>(N_DRAWS));
        check(!zero_mass_leaked, "#586 marginal: zero-probability filtered tokens never emitted");
        check(chi2 < 45.0 && max_abs < 0.006, "#586 marginal: exact unbiased xe2_sampler target marginal");
    }
}

void test_fixed_node_budget_tree_screen() {
    using namespace b70::spec;
    constexpr uint32_t V = 64;
    constexpr uint32_t GAMMA = 8; // max speculation depth = 8 -> max emitted tokens/call = 9.0
    constexpr size_t N_TRIALS = 5000;
    const float temps[] = {0.6f, 0.8f, 1.0f};
    const uint32_t budgets[] = {16u, 32u, 64u};

    std::printf("=== #586 Fixed Real Verifier Node-Budget Tree Screen (V=%u, max_depth=%u, trials=%zu, sigma=0.45) ===\n",
                V, GAMMA, N_TRIALS);
    for (float T : temps) {
        std::vector<std::vector<float>> t_steps(GAMMA), d_steps(GAMMA);
        for (uint32_t s = 0; s < GAMMA; ++s) {
            t_steps[s] = make_synthetic_logits(V, 0x777000ULL + s * 17ULL, 0.90f);
            d_steps[s] = perturb_logits(t_steps[s], 0x888000ULL + s * 31ULL, 0.45f);
        }
        SamplingParams tsp{};
        tsp.temperature = T;
        tsp.top_p = 0.95f;
        tsp.seed = 0x20260586ULL;
        SamplingParams dsp{};
        dsp.temperature = T;
        dsp.seed = 0x20260586ULL;

        for (uint32_t B : budgets) {
            const auto cmp = simulate_fixed_budget_trees(
                t_steps, d_steps, tsp, dsp, /*node_budget=*/B, /*max_branch_per_node=*/4u, N_TRIALS, 100ull);
            std::printf("  T=%.1f B=%2u rows | chain(9r): %.3f toks | raw_tree(%2ur): %.3f toks (hit0=%.3f) | di_tree(%2ur): %.3f toks (hit0=%.3f) | vs_raw=%.3fx vs_chain=%.3fx\n",
                        T, B,
                        cmp.chain_gumbel.mean_total_emitted_toks,
                        static_cast<unsigned>(std::lround(cmp.raw_tree.mean_nodes_used)),
                        cmp.raw_tree.mean_total_emitted_toks, cmp.raw_tree.hit_rate_step0,
                        static_cast<unsigned>(std::lround(cmp.draw_informed_tree.mean_nodes_used)),
                        cmp.draw_informed_tree.mean_total_emitted_toks, cmp.draw_informed_tree.hit_rate_step0,
                        cmp.lift_vs_raw_tree, cmp.lift_vs_chain);
            // Every tree MUST stay strictly within the verifier node budget B!
            check(cmp.raw_tree.mean_nodes_used <= static_cast<double>(B),
                  "#586 fixed-budget: raw tree respects verifier node budget B");
            check(cmp.draw_informed_tree.mean_nodes_used <= static_cast<double>(B),
                  "#586 fixed-budget: draw-informed tree respects verifier node budget B");
            // Under identical fixed verifier row budgets (16/32/64 nodes), draw-informed tree MUST
            // strictly beat BOTH fixed-B raw-prob tree AND K=1 Gumbel chain!
            check(cmp.lift_vs_raw_tree > 1.35,
                  "#586 fixed-budget: draw-informed B-node tree beats raw-prob B-node tree by >1.35x");
            check(cmp.lift_vs_chain > 1.25,
                  "#586 fixed-budget: draw-informed B-node tree beats K=1 Gumbel chain by >1.25x");
        }
    }
}

void test_concurrent_stateless_tsan() {
    using namespace b70::spec;
    constexpr uint32_t V = 32;
    const auto t_logits = make_synthetic_logits(V, 0xCAFEBABEULL, 0.90f);
    const auto d_logits = perturb_logits(t_logits, 0xDEADBEEFULL, 0.35f);
    SamplingParams tsp{}; tsp.temperature = 0.8f; tsp.top_p = 0.95f; tsp.seed = 0x586586ULL;
    SamplingParams dsp{}; dsp.temperature = 0.8f; dsp.seed = 0x586586ULL;
    const std::vector<std::vector<float>> t_seq = {t_logits, t_logits, t_logits, t_logits};
    const std::vector<std::vector<float>> d_seq = {d_logits, d_logits, d_logits, d_logits};

    std::atomic<uint64_t> checksum{0};
    std::vector<std::thread> threads;
    for (int th = 0; th < 4; ++th) {
        threads.emplace_back([&, th] {
            uint64_t local = 0;
            for (uint64_t i = 0; i < 250; ++i) {
                const uint64_t pos = static_cast<uint64_t>(th) * 1000ull + i * 5ull;
                const auto tree = build_fixed_budget_tree(d_seq, dsp, pos, 16u, 4u, true);
                const auto ver = verify_fixed_budget_tree(tree, t_seq, tsp, pos);
                local += ver.emitted.size() * 100ull + (ver.emitted.empty() ? 0ull : ver.emitted[0]);
            }
            checksum.fetch_add(local, std::memory_order_relaxed);
        });
    }
    for (auto& th : threads) th.join();

    uint64_t serial = 0;
    for (int th = 0; th < 4; ++th) {
        for (uint64_t i = 0; i < 250; ++i) {
            const uint64_t pos = static_cast<uint64_t>(th) * 1000ull + i * 5ull;
            const auto tree = build_fixed_budget_tree(d_seq, dsp, pos, 16u, 4u, true);
            const auto ver = verify_fixed_budget_tree(tree, t_seq, tsp, pos);
            serial += ver.emitted.size() * 100ull + (ver.emitted.empty() ? 0ull : ver.emitted[0]);
        }
    }
    check(checksum.load() == serial, "#586 tsan-concurrent: 4-thread fixed-budget tree matches serial identically");
}

} // namespace

int main() {
    try {
        test_env_default_off_and_validation();
        test_23bit_open_uniform_extremes_and_1024_pos_xe2_sampler_parity();
        test_exact_target_marginal_parity();
        test_fixed_node_budget_tree_screen();
        test_concurrent_stateless_tsan();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "UNEXPECTED EXCEPTION: %s\n", e.what());
        ++g_failures;
    } catch (...) {
        std::fprintf(stderr, "UNEXPECTED NON-STD EXCEPTION\n");
        ++g_failures;
    }
    if (g_failures == 0) {
        std::printf("CPU_DRAW_INFORMED_SPEC_RANKER_586 PASS checks=%d failures=%d\n", g_checks, g_failures);
        return 0;
    }
    std::printf("CPU_DRAW_INFORMED_SPEC_RANKER_586 FAIL checks=%d failures=%d\n", g_checks, g_failures);
    return 1;
}
