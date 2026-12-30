// Host-only CPU test & autoregressive screen oracle for runtime/draw_informed_spec_ranker.hpp (#586).
// Directly verifies:
//   1. Bit-exact parity against Arcane's production `xe2_sampler.hpp` Philox4x32-10 law
//      (seed + 64-bit canonical abs_pos + global vocab_id, 23-bit open uniform, FP32 det_logf).
//   2. Strict per-node prefix-dependent target & draft logits (NEVER depth-shared across prefixes!)
//      and fail-closed rejection of missing/ragged terminal target rows (NEVER substitutes token 0!).
//   3. Full multi-step autoregressive sequence + EOS + draft-rollback bit-for-bit equality against
//      serial target-only `xe2_sampler.hpp` decoding across fixed node budgets (B = 16, 32, 64).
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
#include <optional>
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

// Deterministic FNV-1a / splitmix64 rolling hash over the ENTIRE token prefix so every distinct
// prefix (even siblings at the exact same depth!) maps to a distinct autoregressive state.
uint64_t hash_prefix(const std::vector<uint32_t>& prefix, uint64_t salt) noexcept {
    uint64_t h = 0xCBF29CE484222325ULL ^ salt;
    for (uint32_t tok : prefix) {
        h ^= static_cast<uint64_t>(tok) + 0x9E3779B97F4A7C15ULL;
        h *= 0x100000001B3ULL;
        h ^= (h >> 33);
    }
    h ^= static_cast<uint64_t>(prefix.size()) * 0xFF51AFD7ED558CCDULL;
    h ^= (h >> 33);
    h *= 0xC4CEB9FE1A85EC53ULL;
    h ^= (h >> 33);
    return h;
}

// Prefix-dependent autoregressive target model: logits depend strictly on the exact prefix
// (last-token permutation + full-prefix rolling hash), with realistic Zipf decay.
std::vector<float> prefix_target_logits(const std::vector<uint32_t>& prefix,
                                        uint32_t V,
                                        uint64_t model_salt,
                                        float spread,
                                        std::optional<uint32_t> boost_eos_tok = std::nullopt,
                                        size_t eos_ramp_len = 0) {
    const uint64_t h = hash_prefix(prefix, model_salt);
    const uint32_t shift = static_cast<uint32_t>(h % V);
    std::vector<float> logits(V);
    for (uint32_t v = 0; v < V; ++v) {
        const uint32_t rank = (v + V - shift) % V;
        const float base = -spread * std::log(1.0f + static_cast<float>(rank));
        const float u = b70::spec::philox_uniform_open01(h, static_cast<uint64_t>(prefix.size()), v);
        logits[v] = base + 0.65f * (u - 0.5f);
    }
    if (boost_eos_tok.has_value() && *boost_eos_tok < V && prefix.size() >= eos_ramp_len) {
        // Gently elevate EOS once sequence reaches eos_ramp_len so EOS fires reliably mid-sequence.
        logits[*boost_eos_tok] += 1.4f + 0.25f * static_cast<float>(prefix.size() - eos_ramp_len);
    }
    return logits;
}

// Prefix-dependent noisy draft model: perturbs target_logits(prefix) with prefix-keyed Gaussian noise.
std::vector<float> prefix_draft_logits(const std::vector<uint32_t>& prefix,
                                       uint32_t V,
                                       uint64_t target_salt,
                                       uint64_t draft_salt,
                                       float spread,
                                       float sigma,
                                       std::optional<uint32_t> boost_eos_tok = std::nullopt,
                                       size_t eos_ramp_len = 0) {
    const auto target = prefix_target_logits(prefix, V, target_salt, spread, boost_eos_tok, eos_ramp_len);
    const uint64_t h = hash_prefix(prefix, draft_salt);
    std::vector<float> draft(V);
    for (uint32_t v = 0; v < V; ++v) {
        const float u1 = b70::spec::philox_uniform_open01(h, 1ull, v);
        const float u2 = b70::spec::philox_uniform_open01(h, 2ull, v);
        const float z = std::sqrt(-2.0f * std::log(u1)) * std::cos(2.0f * 3.14159265358979323846f * u2);
        draft[v] = target[v] + sigma * z;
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

void test_fail_closed_missing_terminal_and_ragged_per_node_logits() {
    using namespace b70::spec;
    constexpr uint32_t V = 16;
    SamplingParams sp{};
    sp.temperature = 0.8f;
    sp.seed = 0x586B586ULL;

    // Explicit ragged tree: node 0 (root) -> node 1 (d=1, tok=3) -> node 3 (d=2, tok=7),
    //                                     -> node 2 (d=1, tok=9) [terminal leaf at d=1].
    FixedBudgetSpecTree tree;
    tree.parent = {-1, 0, 0, 1};
    tree.token = {0u, 3u, 9u, 7u};
    tree.depth = {0u, 1u, 1u, 2u};
    tree.max_depth = 2u;

    const std::vector<uint32_t> root_prefix = {1u, 2u};
    std::vector<std::vector<float>> full_rows(4);
    for (uint32_t i = 0; i < 4; ++i) {
        full_rows[i] = prefix_target_logits(tree.prefix_for_node(root_prefix, i), V, 0x1111ULL, 0.85f);
    }

    // Prove siblings at the SAME depth (node 1 vs node 2) have genuinely distinct prefix logits & winners!
    check(full_rows[1] != full_rows[2],
          "#586 per-node-prefix: sibling nodes at identical depth carry distinct prefix target logits");
    const uint32_t w1 = sample_cpu_reference(full_rows[1].data(), V, sp, 101ull);
    const uint32_t w2 = sample_cpu_reference(full_rows[2].data(), V, sp, 101ull);
    // Search across a few positions if they happened to collide at 101.
    bool saw_distinct_sibling_winners = (w1 != w2);
    for (uint64_t p = 102ull; p < 120ull && !saw_distinct_sibling_winners; ++p) {
        if (sample_cpu_reference(full_rows[1].data(), V, sp, p) !=
            sample_cpu_reference(full_rows[2].data(), V, sp, p)) {
            saw_distinct_sibling_winners = true;
        }
    }
    check(saw_distinct_sibling_winners,
          "#586 per-node-prefix: sibling nodes at identical depth produce distinct target winners");

    // 1. Missing terminal node row (size 3 instead of 4) MUST throw std::invalid_argument (NO token-0 fallback!).
    {
        auto truncated = full_rows;
        truncated.pop_back();
        bool threw = false;
        try { (void)verify_fixed_budget_tree(tree, truncated, V, sp, 100ull); }
        catch (const std::invalid_argument&) { threw = true; }
        check(threw, "#586 fail-closed: missing terminal node target logits throws (no token-0 substitution)");
    }

    // 2. Empty ragged leaf row (node 2 cleared) MUST throw std::invalid_argument!
    {
        auto empty_leaf = full_rows;
        empty_leaf[2].clear();
        bool threw = false;
        try { (void)verify_fixed_budget_tree(tree, empty_leaf, V, sp, 100ull); }
        catch (const std::invalid_argument&) { threw = true; }
        check(threw, "#586 fail-closed: empty ragged leaf target row throws");
    }

    // 3. Wrong vocab size on terminal node (V - 1) MUST throw std::invalid_argument!
    {
        auto bad_vocab = full_rows;
        bad_vocab[3].resize(V - 1u);
        bool threw = false;
        try { (void)verify_fixed_budget_tree(tree, bad_vocab, V, sp, 100ull); }
        catch (const std::invalid_argument&) { threw = true; }
        check(threw, "#586 fail-closed: truncated vocab on terminal node throws");
    }

    // 4. Non-topological parent index MUST throw std::invalid_argument!
    {
        FixedBudgetSpecTree bad_tree = tree;
        bad_tree.parent[2] = 2; // self-parent illegal
        bool threw = false;
        try { (void)verify_fixed_budget_tree(bad_tree, full_rows, V, sp, 100ull); }
        catch (const std::invalid_argument&) { threw = true; }
        check(threw, "#586 fail-closed: non-topological tree structure rejected");
    }

    // 5. Complete per-node rows succeed and match manual node-by-node winners.
    {
        const auto res = verify_fixed_budget_tree(tree, full_rows, V, sp, 100ull);
        const uint32_t root_win = sample_cpu_reference(full_rows[0].data(), V, sp, 100ull);
        check(!res.emitted.empty() && res.emitted[0] == root_win,
              "#586 per-node-prefix: complete per-node verify matches root sample_cpu_reference");
    }
}

void test_23bit_open_uniform_extremes_and_1024_pos_xe2_sampler_parity() {
    using namespace b70::spec;

    const uint32_t extremes[] = {0u, 1u, 0x1FFu, 0x200u, 0x7FFFFFFFu, 0x80000000u, 0xFFFFFE00u, 0xFFFFFFFFu};
    for (uint32_t r : extremes) {
        const float u = uniform_from_bits(r);
        const float g = gumbel_from_uniform(u);
        check(u > 0.0f && u < 1.0f && std::isfinite(g),
              "#586 23-bit open uniform: strictly in (0,1) and finite Gumbel at extreme uint32 bits");
    }
    const float u_max = uniform_from_bits(0xFFFFFFFFu);
    const float u_min = uniform_from_bits(0u);
    check(u_max == (16777215.0f / 16777216.0f) && u_max < 1.0f, "#586 23-bit open uniform: max bits exact 1 - 2^-24");
    check(u_min == (1.0f / 16777216.0f) && u_min > 0.0f, "#586 23-bit open uniform: min bits exact 2^-24");

    constexpr uint32_t V = 64;
    const std::vector<uint32_t> base_prompt = {5u, 11u, 23u};
    auto target_fn = [&](const std::vector<uint32_t>& pref) {
        return prefix_target_logits(pref, V, 0xABCDEF01ULL, 0.85f);
    };
    auto draft_fn = [&](const std::vector<uint32_t>& pref) {
        return prefix_draft_logits(pref, V, 0xABCDEF01ULL, 0x55AA33CCULL, 0.85f, 0.40f);
    };
    const auto root_logits = target_fn(base_prompt);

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
        SamplingParams draft_sp{};
        draft_sp.temperature = cfg.sp.temperature;
        draft_sp.seed = cfg.sp.seed;

        for (uint64_t pos = 0; pos < 1024ull; ++pos) {
            const uint32_t ref_tok = sample_cpu_reference(root_logits.data(), V, cfg.sp, pos);
            const auto ranked = rank_draw_informed_topk(root_logits.data(), V, cfg.sp, pos, 4u);
            if (!ranked.empty() && ranked[0].token_id == ref_tok) ++exact_top1_matches;

            const auto tree = build_fixed_budget_tree_autoregressive(
                base_prompt, draft_fn, V, draft_sp, pos, /*node_budget=*/16u, /*max_depth=*/4u,
                /*max_branch=*/4u, /*draw_informed=*/true);
            const auto ver = verify_fixed_budget_tree_autoregressive(
                tree, base_prompt, target_fn, V, cfg.sp, pos);
            // Verify EVERY emitted token in this multi-step verify matches serial target-only decoding!
            bool all_step_emitted_exact = !ver.emitted.empty();
            std::vector<uint32_t> serial_seq = base_prompt;
            for (size_t k = 0; k < ver.emitted.size(); ++k) {
                const auto sl = target_fn(serial_seq);
                const uint32_t expected = sample_cpu_reference(sl.data(), V, cfg.sp, pos + k);
                if (ver.emitted[k] != expected) {
                    all_step_emitted_exact = false;
                    break;
                }
                serial_seq.push_back(expected);
            }
            if (all_step_emitted_exact) ++exact_tree_emitted_matches;
        }
        std::printf("  %-28s | top1_vs_xe2_sampler=%d/1024 | per_node_tree_all_emitted_vs_serial=%d/1024\n",
                    cfg.name, exact_top1_matches, exact_tree_emitted_matches);
        check(exact_top1_matches == 1024, "#586 xe2_sampler parity: 1,024/1,024 exact top-1 match");
        check(exact_tree_emitted_matches == 1024,
              "#586 xe2_sampler parity: 1,024/1,024 exact per-node multi-token emitted match vs serial");
    }
}

void test_full_autoregressive_sequence_eos_and_rollback_parity() {
    using namespace b70::spec;
    constexpr uint32_t V = 48;
    constexpr uint32_t EOS_TOK = 2u;
    constexpr uint32_t MAX_NEW = 40u;

    auto target_fn = [&](const std::vector<uint32_t>& pref) {
        return prefix_target_logits(pref, V, 0x31415926ULL, 0.85f, EOS_TOK, /*eos_ramp_len=*/16u);
    };
    auto draft_fn = [&](const std::vector<uint32_t>& pref) {
        return prefix_draft_logits(pref, V, 0x31415926ULL, 0x27182818ULL, 0.85f, 0.50f, EOS_TOK, /*eos_ramp_len=*/16u);
    };

    const uint64_t seeds[] = {0x12345678ULL, 0x58600042ULL, 0xCAFE0586ULL};
    const uint32_t budgets[] = {16u, 32u, 64u};

    SamplingParams c1{}; c1.temperature = 0.6f;
    SamplingParams c2{}; c2.temperature = 0.8f; c2.top_k = 16; c2.top_p = 0.95f;
    SamplingParams c3{}; c3.temperature = 1.0f; c3.top_p = 0.92f; c3.min_p = 0.02f;
    const SamplingParams configs[] = {c1, c2, c3};

    int total_runs = 0;
    int exact_seq_matches = 0;
    int eos_hits = 0;
    int rollback_observed = 0;

    for (uint64_t seed : seeds) {
        for (const auto& base_cfg : configs) {
            SamplingParams tsp = base_cfg;
            tsp.seed = seed;
            SamplingParams dsp{};
            dsp.temperature = tsp.temperature;
            dsp.seed = seed;

            const std::vector<uint32_t> prompt = {
                static_cast<uint32_t>(seed % V),
                static_cast<uint32_t>((seed >> 8) % V),
                static_cast<uint32_t>((seed >> 16) % V),
            };
            const auto serial = decode_serial_target_only(
                prompt, MAX_NEW, EOS_TOK, target_fn, V, tsp, /*start_abs_pos=*/1000ull);

            for (uint32_t B : budgets) {
                for (bool di : {false, true}) {
                    const auto spec = decode_speculative_fixed_budget(
                        prompt, MAX_NEW, EOS_TOK, target_fn, draft_fn, V, tsp, dsp,
                        /*start_abs_pos=*/1000ull, B, /*max_depth=*/8u, /*max_branch=*/4u, di);
                    ++total_runs;
                    if (spec.generated_tokens == serial.generated_tokens && spec.hit_eos == serial.hit_eos) {
                        ++exact_seq_matches;
                    }
                    if (spec.hit_eos) ++eos_hits;
                    if (spec.draft_rejections_or_rollbacks > 0u) ++rollback_observed;
                }
            }
        }
    }
    std::printf("=== #586 Full Multi-Step Autoregressive Sequence + EOS + Rollback Parity ===\n");
    std::printf("  exact_full_sequence_and_eos_matches=%d/%d | eos_stopped_runs=%d | runs_with_rollback=%d\n",
                exact_seq_matches, total_runs, eos_hits, rollback_observed);
    check(exact_seq_matches == total_runs,
          "#586 full-seq: 100% bit-for-bit identical emitted sequence + EOS stop vs serial target-only");
    check(eos_hits > 0, "#586 full-seq: EOS early-stop path actually exercised");
    check(rollback_observed == total_runs, "#586 full-seq: draft rejection / EOS rollback path exercised on all runs");
}

void test_exact_target_marginal_parity() {
    using namespace b70::spec;
    constexpr uint32_t V = 16;
    constexpr size_t N_DRAWS = 100000;
    const std::vector<uint32_t> prompt = {3u, 7u, 11u};
    const auto target_logits = prefix_target_logits(prompt, V, 0xA1B2C3D4ULL, 0.85f);
    const auto draft_logits = prefix_draft_logits(prompt, V, 0xA1B2C3D4ULL, 0x99887766ULL, 0.85f, 0.90f);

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

void test_fixed_node_budget_autoregressive_screen() {
    using namespace b70::spec;
    constexpr uint32_t V = 64;
    constexpr uint32_t GAMMA = 8;
    constexpr size_t N_SEQS = 120;
    constexpr uint32_t STEPS_PER_SEQ = 32;
    const float temps[] = {0.6f, 0.8f, 1.0f};
    const uint32_t budgets[] = {16u, 32u, 64u};

    auto target_fn = [&](const std::vector<uint32_t>& pref) {
        return prefix_target_logits(pref, V, 0x777000ULL, 0.90f);
    };
    auto draft_fn = [&](const std::vector<uint32_t>& pref) {
        return prefix_draft_logits(pref, V, 0x777000ULL, 0x888000ULL, 0.90f, 0.45f);
    };

    std::printf(
        "=== #586 Prefix-Dependent Autoregressive Fixed-Budget Screen (V=%u, max_depth=%u, %zu seqs x %u toks, sigma=0.45) ===\n",
        V, GAMMA, N_SEQS, STEPS_PER_SEQ);
    std::printf("  NOTE: Synthetic metric is accepted/emitted tokens per verify call, NOT native GPU wall-clock latency.\n");
    for (float T : temps) {
        SamplingParams tsp{};
        tsp.temperature = T;
        tsp.top_p = 0.95f;
        tsp.seed = 0x20260586ULL;
        SamplingParams dsp{};
        dsp.temperature = T;
        dsp.seed = 0x20260586ULL;

        for (uint32_t B : budgets) {
            const auto cmp = simulate_fixed_budget_autoregressive(
                target_fn, draft_fn, V, tsp, dsp,
                /*node_budget=*/B, /*max_depth=*/GAMMA, /*max_branch_per_node=*/4u,
                N_SEQS, STEPS_PER_SEQ, /*base_abs_pos=*/100ull);
            std::printf(
                "  T=%.1f B=%2u rows | exact=%llu/%llu | chain(9r): %.3f tok/call | raw_tree(%2ur): %.3f tok/call (hit0=%.3f) | di_tree(%2ur): %.3f tok/call (hit0=%.3f) | vs_raw=%.3fx vs_chain=%.3fx\n",
                T, B,
                static_cast<unsigned long long>(cmp.exact_sequence_matches_vs_serial),
                static_cast<unsigned long long>(cmp.total_sequences),
                cmp.chain_gumbel.mean_total_emitted_toks,
                static_cast<unsigned>(std::lround(cmp.raw_tree.mean_nodes_used)),
                cmp.raw_tree.mean_total_emitted_toks, cmp.raw_tree.hit_rate_step0,
                static_cast<unsigned>(std::lround(cmp.draw_informed_tree.mean_nodes_used)),
                cmp.draw_informed_tree.mean_total_emitted_toks, cmp.draw_informed_tree.hit_rate_step0,
                cmp.lift_vs_raw_tree, cmp.lift_vs_chain);
            check(cmp.exact_sequence_matches_vs_serial == cmp.total_sequences,
                  "#586 auto-screen: 100% bit-exact full-sequence parity vs serial target-only");
            check(cmp.raw_tree.mean_nodes_used <= static_cast<double>(B),
                  "#586 auto-screen: raw tree respects verifier node budget B");
            check(cmp.draw_informed_tree.mean_nodes_used <= static_cast<double>(B),
                  "#586 auto-screen: draw-informed tree respects verifier node budget B");
            check(cmp.lift_vs_raw_tree > 1.35,
                  "#586 auto-screen: draw-informed B-node tree beats raw-prob B-node tree by >1.35x tok/call");
            check(cmp.lift_vs_chain > 1.15,
                  "#586 auto-screen: draw-informed B-node tree beats K=1 Gumbel chain by >1.15x tok/call");
        }
    }
}

void test_concurrent_stateless_tsan() {
    using namespace b70::spec;
    constexpr uint32_t V = 32;
    auto target_fn = [&](const std::vector<uint32_t>& pref) {
        return prefix_target_logits(pref, V, 0xCAFEBABEULL, 0.90f);
    };
    auto draft_fn = [&](const std::vector<uint32_t>& pref) {
        return prefix_draft_logits(pref, V, 0xCAFEBABEULL, 0xDEADBEEFULL, 0.90f, 0.35f);
    };
    SamplingParams tsp{}; tsp.temperature = 0.8f; tsp.top_p = 0.95f; tsp.seed = 0x586586ULL;
    SamplingParams dsp{}; dsp.temperature = 0.8f; dsp.seed = 0x586586ULL;

    std::atomic<uint64_t> checksum{0};
    std::vector<std::thread> threads;
    for (int th = 0; th < 4; ++th) {
        threads.emplace_back([&, th] {
            uint64_t local = 0;
            for (uint64_t i = 0; i < 16; ++i) {
                const std::vector<uint32_t> prompt = {
                    static_cast<uint32_t>((th * 7 + i) % V),
                    static_cast<uint32_t>((th * 11 + i * 3) % V),
                };
                const uint64_t pos = static_cast<uint64_t>(th) * 1000ull + i * 20ull;
                const auto res = decode_speculative_fixed_budget(
                    prompt, 12u, std::nullopt, target_fn, draft_fn, V, tsp, dsp, pos, 16u, 4u, 4u, true);
                for (uint32_t tok : res.generated_tokens) local = local * 131ull + tok + 1ull;
            }
            checksum.fetch_add(local, std::memory_order_relaxed);
        });
    }
    for (auto& th : threads) th.join();

    uint64_t serial = 0;
    for (int th = 0; th < 4; ++th) {
        uint64_t local = 0;
        for (uint64_t i = 0; i < 16; ++i) {
            const std::vector<uint32_t> prompt = {
                static_cast<uint32_t>((th * 7 + i) % V),
                static_cast<uint32_t>((th * 11 + i * 3) % V),
            };
            const uint64_t pos = static_cast<uint64_t>(th) * 1000ull + i * 20ull;
            const auto res = decode_serial_target_only(prompt, 12u, std::nullopt, target_fn, V, tsp, pos);
            for (uint32_t tok : res.generated_tokens) local = local * 131ull + tok + 1ull;
        }
        serial += local;
    }
    check(checksum.load() == serial,
          "#586 tsan-concurrent: 4-thread autoregressive speculative decode matches serial identically");
}

} // namespace

int main() {
    try {
        test_env_default_off_and_validation();
        test_fail_closed_missing_terminal_and_ragged_per_node_logits();
        test_23bit_open_uniform_extremes_and_1024_pos_xe2_sampler_parity();
        test_full_autoregressive_sequence_eos_and_rollback_parity();
        test_exact_target_marginal_parity();
        test_fixed_node_budget_autoregressive_screen();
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
