// Host-only CPU test & screen oracle for runtime/draw_informed_spec_ranker.hpp (issue #586).
// Build: g++ / clang++ -O2 -std=c++20 -Wall -Wextra -Werror -fsanitize=address,undefined -pthread
//        -Iarcane/include/runtime arcane/tests/test_draw_informed_spec_ranker_586_cpu.cpp
#include "draw_informed_spec_ranker.hpp"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <set>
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

// Deterministic logit generator for vocab size V with realistic Zipf-like decay + controllable noise.
std::vector<double> make_synthetic_logits(size_t V, uint64_t seed, double spread) {
    std::vector<double> logits(V);
    for (size_t v = 0; v < V; ++v) {
        // Base rank decay so top tokens carry realistic probability mass while tail stays active at T=0.8..1.0.
        const double base = -spread * std::log(1.0 + static_cast<double>(v));
        const b70::spec::DrawKey k{seed, 1u, 0u, 0u, static_cast<uint32_t>(v)};
        const double u = b70::spec::draw_uniform_open01(k, 0x1111222233334444ULL);
        logits[v] = base + 0.65 * (u - 0.5);
    }
    return logits;
}

std::vector<double> perturb_logits(const std::vector<double>& target_logits, uint64_t seed, double sigma) {
    std::vector<double> draft(target_logits.size());
    for (size_t v = 0; v < target_logits.size(); ++v) {
        const b70::spec::DrawKey k1{seed, 7u, 13u, 0u, static_cast<uint32_t>(v)};
        const b70::spec::DrawKey k2{seed, 7u, 13u, 1u, static_cast<uint32_t>(v)};
        const double u1 = b70::spec::draw_uniform_open01(k1, 0x5555666677778888ULL);
        const double u2 = b70::spec::draw_uniform_open01(k2, 0x5555666677778888ULL);
        const double z = std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * 3.14159265358979323846 * u2);
        draft[v] = target_logits[v] + sigma * z;
    }
    return draft;
}

double kl_divergence(const std::vector<double>& p, const std::vector<double>& q) {
    double kl = 0.0;
    for (size_t v = 0; v < p.size(); ++v) {
        if (p[v] > 0.0) {
            const double qv = std::max(q[v], 1e-300);
            kl += p[v] * std::log(p[v] / qv);
        }
    }
    return kl;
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
    bool threw = false;
    try { (void)normalize_logits({}, SamplingParams{1.0, 0, 1.0}); } catch (const std::invalid_argument&) { threw = true; }
    check(threw, "#586 fail-closed: empty logits");

    threw = false;
    try { (void)normalize_logits({1.0, 2.0}, SamplingParams{0.0, 0, 1.0}); } catch (const std::invalid_argument&) { threw = true; }
    check(threw, "#586 fail-closed: T == 0");

    threw = false;
    try { (void)normalize_logits({1.0, -0.5}, SamplingParams{-0.6, 0, 1.0}); } catch (const std::invalid_argument&) { threw = true; }
    check(threw, "#586 fail-closed: T < 0");

    threw = false;
    try { (void)normalize_logits({1.0, std::numeric_limits<double>::quiet_NaN()}, SamplingParams{1.0, 0, 1.0}); }
    catch (const std::invalid_argument&) { threw = true; }
    check(threw, "#586 fail-closed: NaN logit");

    threw = false;
    try { (void)normalize_logits({1.0, std::numeric_limits<double>::infinity()}, SamplingParams{1.0, 0, 1.0}); }
    catch (const std::invalid_argument&) { threw = true; }
    check(threw, "#586 fail-closed: Inf logit");

    threw = false;
    try { (void)normalize_logits({1.0, 2.0}, SamplingParams{1.0, 0, 0.0}); } catch (const std::invalid_argument&) { threw = true; }
    check(threw, "#586 fail-closed: top_p == 0");

    threw = false;
    try { (void)normalize_logits({1.0, 2.0}, SamplingParams{1.0, 0, 1.1}); } catch (const std::invalid_argument&) { threw = true; }
    check(threw, "#586 fail-closed: top_p > 1");

    threw = false;
    try { (void)rank_draw_informed_topk({0.5, 0.5}, DrawKey{}, 0); } catch (const std::invalid_argument&) { threw = true; }
    check(threw, "#586 fail-closed: K == 0");
}

void test_5tuple_prng_sensitivity_and_finiteness() {
    using namespace b70::spec;
    const DrawKey base{0x123456789abcdef0ULL, 3u, 1024u, 5u, 42u};
    const uint64_t h_base = draw_u64(base);

    // Changing ANY single coordinate of the 5-tuple must change the draw (never bare (slot, token_id)!).
    const DrawKey k_seed{base.request_seed ^ 1ULL, base.slot_id, base.abs_position, base.step_or_branch_id, base.token_id};
    const DrawKey k_slot{base.request_seed, base.slot_id + 1u, base.abs_position, base.step_or_branch_id, base.token_id};
    const DrawKey k_pos{base.request_seed, base.slot_id, base.abs_position + 1u, base.step_or_branch_id, base.token_id};
    const DrawKey k_step{base.request_seed, base.slot_id, base.abs_position, base.step_or_branch_id + 1u, base.token_id};
    const DrawKey k_tok{base.request_seed, base.slot_id, base.abs_position, base.step_or_branch_id, base.token_id + 1u};

    std::set<uint64_t> uniq{h_base, draw_u64(k_seed), draw_u64(k_slot), draw_u64(k_pos), draw_u64(k_step), draw_u64(k_tok)};
    check(uniq.size() == 6, "#586 5-tuple PRNG: all 5 coordinates independently perturb output");

    // Reproducibility: identical 5-tuple always yields identical bit pattern and Gumbel variate.
    check(draw_u64(base) == h_base && draw_gumbel(base) == draw_gumbel(base),
          "#586 5-tuple PRNG: stateless deterministic reproducibility");

    // Open-interval finiteness & mean/variance sanity over 50,000 draws.
    // Standard Gumbel(0, 1): E[g] = gamma ~= 0.5772156649, Var[g] = pi^2/6 ~= 1.6449340668.
    constexpr size_t N = 50000;
    double sum_u = 0.0, sum_g = 0.0, sum_g2 = 0.0;
    bool all_finite = true;
    for (size_t i = 0; i < N; ++i) {
        const DrawKey k{0xfeedfacecafebeefULL, static_cast<uint32_t>(i & 7u), static_cast<uint32_t>(i),
                        static_cast<uint32_t>(i & 3u), static_cast<uint32_t>(i % 1024u)};
        const double u = draw_uniform_open01(k);
        const double g = draw_gumbel(k);
        if (!(u > 0.0 && u < 1.0) || !std::isfinite(g)) {
            all_finite = false;
            break;
        }
        sum_u += u;
        sum_g += g;
        sum_g2 += g * g;
    }
    const double mean_u = sum_u / N;
    const double mean_g = sum_g / N;
    const double var_g = sum_g2 / N - mean_g * mean_g;
    check(all_finite, "#586 5-tuple PRNG: all 50,000 u in (0,1) and finite Gumbel");
    check(std::abs(mean_u - 0.5) < 0.01, "#586 5-tuple PRNG: uniform mean within 0.01 of 0.5");
    check(std::abs(mean_g - 0.5772156649) < 0.025, "#586 5-tuple PRNG: Gumbel mean within 0.025 of Euler-Mascheroni");
    check(std::abs(var_g - 1.6449340668) < 0.05, "#586 5-tuple PRNG: Gumbel variance within 0.05 of pi^2/6");
}

void test_exact_target_marginal_parity() {
    using namespace b70::spec;
    constexpr size_t V = 16;
    constexpr size_t N_DRAWS = 100000;
    const auto target_logits = make_synthetic_logits(V, 0xA1B2C3D4ULL, 0.85);
    // Deliberately mismatched draft (sigma=0.90) to prove ZERO bias even under strong draft-target mismatch!
    const auto draft_logits = perturb_logits(target_logits, 0x99887766ULL, 0.90);

    struct Case {
        const char* name;
        SamplingParams sp;
        size_t K;
    };
    const Case cases[] = {
        {"T=0.6 full", SamplingParams{0.6, 0, 1.0}, 4},
        {"T=0.8 top_k=12 top_p=0.95", SamplingParams{0.8, 12, 0.95}, 4},
        {"T=1.0 top_p=0.92", SamplingParams{1.0, 0, 0.92}, 4},
    };

    std::printf("=== #586 Exact Target Marginal Parity (%zu draws per config) ===\n", N_DRAWS);
    for (size_t ci = 0; ci < 3; ++ci) {
        const auto& c = cases[ci];
        const auto p = normalize_logits(target_logits, c.sp);
        const auto q = normalize_logits(draft_logits, c.sp);

        std::vector<size_t> counts_gumbel(V, 0);
        std::vector<size_t> counts_reject(V, 0);
        size_t gumbel_accepts = 0;
        size_t reject_accepts = 0;

        for (size_t i = 0; i < N_DRAWS; ++i) {
            const DrawKey k{0x58600000ULL + ci, 2u, static_cast<uint32_t>(i), 0u, 0u};
            const auto cands = rank_draw_informed_topk(q, k, c.K);
            const auto vg = verify_gumbel_coupled_candidates(p, cands, k);
            ++counts_gumbel[vg.emitted_token];
            if (vg.accepted) ++gumbel_accepts;

            // Also verify single-draft speculative rejection + residual with draft token drawn from q.
            const uint32_t draft_tok = sample_gumbel_max(q, k);
            const auto vr = verify_speculative_rejection_residual(p, q, draft_tok, k);
            ++counts_reject[vr.emitted_token];
            if (vr.accepted) ++reject_accepts;
        }

        // Compute Pearson chi-squared over all active bins (p[v] * N_DRAWS >= 5) and L1 / max-abs marginal error.
        double chi2_g = 0.0, chi2_r = 0.0;
        double l1_g = 0.0, l1_r = 0.0;
        double max_abs_g = 0.0, max_abs_r = 0.0;
        int df = -1;
        bool zero_mass_leaked = false;
        for (size_t v = 0; v < V; ++v) {
            const double obs_g = static_cast<double>(counts_gumbel[v]) / N_DRAWS;
            const double obs_r = static_cast<double>(counts_reject[v]) / N_DRAWS;
            l1_g += std::abs(obs_g - p[v]);
            l1_r += std::abs(obs_r - p[v]);
            max_abs_g = std::max(max_abs_g, std::abs(obs_g - p[v]));
            max_abs_r = std::max(max_abs_r, std::abs(obs_r - p[v]));
            if (p[v] == 0.0) {
                if (counts_gumbel[v] != 0 || counts_reject[v] != 0) zero_mass_leaked = true;
            } else {
                const double exp_cnt = p[v] * N_DRAWS;
                if (exp_cnt >= 5.0) {
                    const double dg = static_cast<double>(counts_gumbel[v]) - exp_cnt;
                    const double dr = static_cast<double>(counts_reject[v]) - exp_cnt;
                    chi2_g += (dg * dg) / exp_cnt;
                    chi2_r += (dr * dr) / exp_cnt;
                    ++df;
                }
            }
        }
        // Conservative upper threshold for chi2(df <= 15) at p > 1e-4 is ~45.0.
        std::printf("  %-26s | Gumbel-K=%zu: chi2=%6.2f (df=%2d) L1=%.5f max_abs=%.5f acc=%.3f | Reject: chi2=%6.2f L1=%.5f acc=%.3f\n",
                    c.name, c.K, chi2_g, df, l1_g, max_abs_g, static_cast<double>(gumbel_accepts) / N_DRAWS,
                    chi2_r, l1_r, static_cast<double>(reject_accepts) / N_DRAWS);
        check(!zero_mass_leaked, "#586 marginal: zero-probability filtered tokens never emitted");
        check(chi2_g < 45.0 && max_abs_g < 0.006, "#586 marginal: Gumbel-Max coupled verifier exact unbiased target marginal");
        check(chi2_r < 45.0 && max_abs_r < 0.006, "#586 marginal: rejection+residual verifier exact unbiased target marginal");
    }
}

void test_tree_acceptance_lift_screen() {
    using namespace b70::spec;
    constexpr size_t V = 64;
    constexpr size_t GAMMA = 8;
    constexpr size_t N_TRIALS = 20000;

    // Realistic DFlash2/DSpark draft-target divergence (sigma=0.45 logit noise -> finite KL ~0.07-0.23 nats).
    // Target uses top_p=0.95 nucleus; draft keeps full softmax support (never over-clipping draft support).
    const double temps[] = {0.6, 0.8, 1.0};
    const size_t ks[] = {1, 2, 4, 8};

    std::printf("=== #586 Deterministic Tree-Acceptance Lift Screen (V=%zu, gamma=%zu, trials=%zu, sigma=0.45, target top_p=0.95) ===\n",
                V, GAMMA, N_TRIALS);
    for (double T : temps) {
        std::vector<std::vector<double>> p_steps(GAMMA), q_steps(GAMMA);
        double mean_kl = 0.0;
        for (size_t s = 0; s < GAMMA; ++s) {
            const auto t_logits = make_synthetic_logits(V, 0x777000ULL + s * 17ULL, 0.90);
            const auto d_logits = perturb_logits(t_logits, 0x888000ULL + s * 31ULL, 0.45);
            p_steps[s] = normalize_logits(t_logits, SamplingParams{T, 0, 0.95});
            q_steps[s] = normalize_logits(d_logits, SamplingParams{T, 0, 1.0});
            mean_kl += kl_divergence(p_steps[s], q_steps[s]);
        }
        mean_kl /= static_cast<double>(GAMMA);

        // Also compute exact single-draft (K=1) standard rejection sampling baseline for apples-to-apples comparison.
        size_t rej_hit0 = 0;
        size_t rej_acc_sum = 0;
        for (size_t t = 0; t < N_TRIALS; ++t) {
            for (size_t s = 0; s < GAMMA; ++s) {
                const DrawKey key{0x20260586ULL, 0u, 100u + static_cast<uint32_t>(t * (GAMMA + 1) + s),
                                  static_cast<uint32_t>(s), 0u};
                const uint32_t dtok = sample_gumbel_max(q_steps[s], key);
                const auto vr = verify_speculative_rejection_residual(p_steps[s], q_steps[s], dtok, key);
                if (vr.accepted) {
                    if (s == 0) ++rej_hit0;
                    ++rej_acc_sum;
                } else {
                    break;
                }
            }
        }
        const double rej_hit0_rate = static_cast<double>(rej_hit0) / static_cast<double>(N_TRIALS);
        const double rej_toks = 1.0 + static_cast<double>(rej_acc_sum) / static_cast<double>(N_TRIALS);
        std::printf("  T=%.1f baseline K=1 standard rejection (KL=%.4f) | hit0=%.4f | mean_toks=%.3f\n",
                    T, mean_kl, rej_hit0_rate, rej_toks);

        for (size_t K : ks) {
            const auto cmp = simulate_tree_acceptance_comparison(
                p_steps, q_steps, K, N_TRIALS, /*request_seed=*/0x20260586ULL, /*slot_id=*/0u, /*base_abs_pos=*/100u);
            std::printf("  T=%.1f K=%zu (KL=%.4f) | raw_hit0=%.4f di_hit0=%.4f (delta=%+.4f) | raw_toks=%.3f di_toks=%.3f (lift=%.3fx, vs_rej=%.3fx)\n",
                        T, K, mean_kl,
                        cmp.raw_topk.hit_rate_step0, cmp.draw_informed_topk.hit_rate_step0, cmp.step0_hit_delta,
                        cmp.raw_topk.mean_total_emitted_toks, cmp.draw_informed_topk.mean_total_emitted_toks,
                        cmp.accepted_toks_lift_ratio,
                        cmp.draw_informed_topk.mean_total_emitted_toks / rej_toks);
            // Draw-informed shared-Gumbel ranking must strictly outperform static raw top-K at all sampled T >= 0.6!
            check(cmp.step0_hit_delta > 0.05, "#586 lift: draw-informed step-0 hit rate strictly beats raw top-K by >5pp");
            check(cmp.accepted_toks_lift_ratio > 1.15, "#586 lift: expected emitted tokens/block lift > 1.15x");
            if (K >= 2) {
                check(cmp.draw_informed_topk.mean_total_emitted_toks > rej_toks * 1.15,
                      "#586 lift: draw-informed K>=2 strictly beats standard K=1 rejection by >1.15x");
            }
        }
    }
}

void test_concurrent_stateless_tsan() {
    using namespace b70::spec;
    const auto logits = make_synthetic_logits(32, 0xCAFEBABEULL, 0.90);
    const auto p = normalize_logits(logits, SamplingParams{0.8, 0, 0.95});
    const auto q = normalize_logits(perturb_logits(logits, 0xDEADBEEFULL, 0.35), SamplingParams{0.8, 0, 0.95});

    std::atomic<uint64_t> checksum{0};
    std::vector<std::thread> threads;
    for (int t = 0; t < 4; ++t) {
        threads.emplace_back([&, t] {
            uint64_t local = 0;
            for (uint32_t pos = 0; pos < 500; ++pos) {
                const DrawKey k{0x586586ULL, static_cast<uint32_t>(t), pos, 0u, 0u};
                const auto cands = rank_draw_informed_topk(q, k, 4);
                const auto v = verify_gumbel_coupled_candidates(p, cands, k);
                local += v.emitted_token + (v.accepted ? 100u : 0u);
            }
            checksum.fetch_add(local, std::memory_order_relaxed);
        });
    }
    for (auto& th : threads) th.join();

    // Verify deterministic replay matches concurrent checksum identically.
    uint64_t serial = 0;
    for (int t = 0; t < 4; ++t) {
        for (uint32_t pos = 0; pos < 500; ++pos) {
            const DrawKey k{0x586586ULL, static_cast<uint32_t>(t), pos, 0u, 0u};
            const auto cands = rank_draw_informed_topk(q, k, 4);
            const auto v = verify_gumbel_coupled_candidates(p, cands, k);
            serial += v.emitted_token + (v.accepted ? 100u : 0u);
        }
    }
    check(checksum.load() == serial, "#586 tsan-concurrent: 4-thread stateless ranking matches serial replay identically");
}

} // namespace

int main() {
    try {
        test_env_default_off_and_validation();
        test_5tuple_prng_sensitivity_and_finiteness();
        test_exact_target_marginal_parity();
        test_tree_acceptance_lift_screen();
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
