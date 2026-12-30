#pragma once
// runtime/draw_informed_spec_ranker.hpp — Draw-Informed Speculative Candidate Ranking
// (Stage 1 CPU Oracle & Screen, issue #586; Zero Entropy Speculation / DICE style).
//
// Pure C++20 stdlib header (zero SYCL, zero GPU TU coupling, zero VRAM state).
//
// Key invariants:
//   1. Default-OFF runtime toggle (B70_DRAW_INFORMED_SPEC_RANK=0 default). Core math
//      functions NEVER read environment variables directly.
//   2. Stateless counter-based PRNG strictly keyed on the FULL 5-tuple:
//        (request_seed, slot_id, abs_position, step_or_branch_id, token_id)
//      NEVER a bare (slot, token_id) shorthand! Changing any single coordinate completely
//      decorrelates the uniform draw u in (0, 1) and Gumbel variate g = -ln(-ln(u)).
//   3. Zero extra VRAM: Gumbel draws are regenerated statelessly on demand from the 5-tuple.
//   4. Exact target marginal preservation:
//      - Under Gumbel-Max shared-draw coupling, ranking draft candidates by
//          s_draft(v) = log q(v) + g(key(v))
//        and verifying against target winner
//          x* = argmax_v (log p(v) + g(key(v)))
//        produces EXACT target marginal distribution P(emit = v) == p(v) for ANY draft q,
//        candidate budget K >= 1, temperature T > 0, top_k, and top_p!
//      - Also includes exact speculative rejection + residual verification keyed on the same
//        5-tuple PRNG so both verification contracts can be cross-checked directly.
//   5. Fail-closed validation: rejects non-positive temperature, NaN/Inf logits, invalid
//      top_p, empty vocab, or K == 0.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

namespace b70::spec {

// ---- Default-OFF feature gate (B70_DRAW_INFORMED_SPEC_RANK) ----
// Empty, unset, or unrecognized -> default_on (strictly false in Stage 1).
inline bool parse_draw_informed_spec_rank(const char* value, bool default_on = false) noexcept {
    if (!value) return default_on;
    std::string_view s(value);
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t' || s.front() == '\n' || s.front() == '\r'))
        s.remove_prefix(1);
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\n' || s.back() == '\r'))
        s.remove_suffix(1);
    if (s.empty()) return default_on;
    if (s == "1" || s == "true" || s == "on" || s == "yes") return true;
    if (s == "0" || s == "false" || s == "off" || s == "no") return false;
    return default_on;
}

inline bool parse_draw_informed_spec_rank_env() noexcept {
    return parse_draw_informed_spec_rank(std::getenv("B70_DRAW_INFORMED_SPEC_RANK"), /*default_on=*/false);
}

// ---- Strict 5-tuple stateless counter-based PRNG ----
struct DrawKey {
    uint64_t request_seed = 0;
    uint32_t slot_id = 0;
    uint32_t abs_position = 0;
    uint32_t step_or_branch_id = 0;
    uint32_t token_id = 0;

    constexpr DrawKey with_token(uint32_t tok) const noexcept {
        return DrawKey{request_seed, slot_id, abs_position, step_or_branch_id, tok};
    }

    constexpr DrawKey with_step(uint32_t step_branch) const noexcept {
        return DrawKey{request_seed, slot_id, abs_position, step_branch, token_id};
    }
};

namespace detail {

inline constexpr uint64_t splitmix64(uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

inline constexpr uint64_t rotl64(uint64_t x, int r) noexcept {
    return (x << r) | (x >> (64 - r));
}

} // namespace detail

// Multi-lane domain-separated stateless 64-bit counter PRNG keyed strictly on ALL 5 coordinates:
// (request_seed, slot_id, abs_position, step_or_branch_id, token_id) + optional sub-stream domain.
inline constexpr uint64_t draw_u64(const DrawKey& k, uint64_t domain = 0x586A5F4449434531ULL) noexcept {
    const uint64_t lane0 = k.request_seed ^ domain;
    const uint64_t lane1 = (static_cast<uint64_t>(k.slot_id) << 32) | static_cast<uint64_t>(k.abs_position);
    const uint64_t lane2 = (static_cast<uint64_t>(k.step_or_branch_id) << 32) | static_cast<uint64_t>(k.token_id);

    uint64_t s0 = detail::splitmix64(lane0 ^ 0x243f6a8885a308d3ULL);
    uint64_t s1 = detail::splitmix64(lane1 ^ 0x13198a2e03707344ULL);
    uint64_t s2 = detail::splitmix64(lane2 ^ 0xa4093822299f31d0ULL);

    // 3 rounds of ARX + multiply-xorshift diffusion across all 3 state words.
    for (int r = 0; r < 3; ++r) {
        s0 += s1;
        s1 = detail::rotl64(s1, 13) ^ s0;
        s2 += s0;
        s0 = detail::rotl64(s0, 32);
        s1 += s2;
        s2 = detail::rotl64(s2, 17) ^ s1;
        s0 ^= detail::splitmix64(s2 + static_cast<uint64_t>(r) * 0x9e3779b97f4a7c15ULL);
    }
    return detail::splitmix64(s0 ^ s1 ^ s2);
}

// Strictly open-interval uniform u in (0, 1) with 53-bit precision:
//   u = ((bits >> 11) + 0.5) * 2^-53  in [2^-54, 1 - 2^-54]
// Guarantees -log(u) > 0 and -log(-log(u)) is always finite (never +/-Inf or NaN).
inline double draw_uniform_open01(const DrawKey& k, uint64_t domain = 0x586A5F4449434531ULL) noexcept {
    const uint64_t bits = draw_u64(k, domain) >> 11; // 53 bits in [0, 2^53 - 1]
    constexpr double kInv2Pow53 = 1.0 / 9007199254740992.0; // 2^-53
    return (static_cast<double>(bits) + 0.5) * kInv2Pow53;
}

// Standard Gumbel(0, 1) variate: g = -ln(-ln(u)), exact for Gumbel-Max Categorical sampling.
inline double draw_gumbel(const DrawKey& k, uint64_t domain = 0x586A5F4449434531ULL) noexcept {
    const double u = draw_uniform_open01(k, domain);
    return -std::log(-std::log(u));
}

// ---- Temperature + top_k + top_p distribution normalization (fail-closed) ----
struct SamplingParams {
    double temperature = 1.0;
    size_t top_k = 0;       // 0 = disabled (full vocab)
    double top_p = 1.0;     // in (0, 1]; 1.0 = disabled
};

inline void validate_sampling_params(const SamplingParams& sp) {
    if (!std::isfinite(sp.temperature) || sp.temperature <= 0.0) {
        throw std::invalid_argument("draw_informed_spec_ranker: temperature must be finite and > 0");
    }
    if (!std::isfinite(sp.top_p) || sp.top_p <= 0.0 || sp.top_p > 1.0) {
        throw std::invalid_argument("draw_informed_spec_ranker: top_p must be finite and in (0, 1]");
    }
}

// Converts raw logits -> normalized double probabilities with temperature, top_k, and top_p.
// Fails closed on empty logits or any NaN/Inf logit.
inline std::vector<double> normalize_logits(const std::vector<double>& logits, const SamplingParams& sp) {
    if (logits.empty()) {
        throw std::invalid_argument("draw_informed_spec_ranker: empty logits");
    }
    validate_sampling_params(sp);

    const size_t V = logits.size();
    double max_scaled = -std::numeric_limits<double>::infinity();
    std::vector<double> scaled(V);
    for (size_t i = 0; i < V; ++i) {
        if (!std::isfinite(logits[i])) {
            throw std::invalid_argument("draw_informed_spec_ranker: non-finite logit");
        }
        scaled[i] = logits[i] / sp.temperature;
        if (scaled[i] > max_scaled) max_scaled = scaled[i];
    }

    std::vector<double> probs(V, 0.0);
    double sum = 0.0;
    for (size_t i = 0; i < V; ++i) {
        probs[i] = std::exp(scaled[i] - max_scaled);
        sum += probs[i];
    }
    if (!std::isfinite(sum) || sum <= 0.0) {
        throw std::runtime_error("draw_informed_spec_ranker: degenerate softmax sum");
    }
    const double inv_sum = 1.0 / sum;
    for (double& p : probs) p *= inv_sum;

    // Apply top_k and/or top_p nucleus filtering with deterministic tie-breaking (smaller token_id first).
    if ((sp.top_k > 0 && sp.top_k < V) || sp.top_p < 1.0) {
        std::vector<uint32_t> order(V);
        std::iota(order.begin(), order.end(), 0u);
        std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
            if (probs[a] != probs[b]) return probs[a] > probs[b];
            return a < b;
        });

        size_t keep = (sp.top_k > 0 && sp.top_k < V) ? sp.top_k : V;
        if (sp.top_p < 1.0) {
            double cum = 0.0;
            size_t p_keep = 0;
            for (size_t i = 0; i < keep; ++i) {
                cum += probs[order[i]];
                p_keep = i + 1;
                if (cum >= sp.top_p) break;
            }
            keep = std::max<size_t>(1u, p_keep);
        }

        std::vector<double> filtered(V, 0.0);
        double fsum = 0.0;
        for (size_t i = 0; i < keep; ++i) {
            const uint32_t idx = order[i];
            filtered[idx] = probs[idx];
            fsum += probs[idx];
        }
        if (!std::isfinite(fsum) || fsum <= 0.0) {
            throw std::runtime_error("draw_informed_spec_ranker: degenerate filtered sum");
        }
        const double inv_fsum = 1.0 / fsum;
        for (double& p : filtered) p *= inv_fsum;
        return filtered;
    }
    return probs;
}

inline void validate_prob_dist(const std::vector<double>& p, const char* label) {
    if (p.empty()) throw std::invalid_argument(std::string(label) + ": empty distribution");
    double sum = 0.0;
    for (double v : p) {
        if (!std::isfinite(v) || v < 0.0) {
            throw std::invalid_argument(std::string(label) + ": invalid probability entry");
        }
        sum += v;
    }
    if (!std::isfinite(sum) || std::abs(sum - 1.0) > 1e-6) {
        throw std::invalid_argument(std::string(label) + ": probabilities do not sum to 1");
    }
}

// ---- Candidate Ranking: Raw Top-K vs Draw-Informed Gumbel-Max Top-K ----
struct RankedCandidate {
    uint32_t token_id = 0;
    double score = -std::numeric_limits<double>::infinity();
    double draft_prob = 0.0;
};

// Baseline: rank top-K candidates by raw draft probability q(v) (deterministic tie-break).
inline std::vector<RankedCandidate> rank_raw_topk(const std::vector<double>& q, size_t K) {
    validate_prob_dist(q, "rank_raw_topk(q)");
    if (K == 0) throw std::invalid_argument("rank_raw_topk: K must be >= 1");
    const size_t V = q.size();
    const size_t k_eff = std::min(K, V);

    std::vector<RankedCandidate> all;
    all.reserve(V);
    for (size_t v = 0; v < V; ++v) {
        all.push_back(RankedCandidate{static_cast<uint32_t>(v), q[v], q[v]});
    }
    std::partial_sort(all.begin(), all.begin() + static_cast<std::ptrdiff_t>(k_eff), all.end(),
                      [](const RankedCandidate& a, const RankedCandidate& b) {
                          if (a.score != b.score) return a.score > b.score;
                          return a.token_id < b.token_id;
                      });
    all.resize(k_eff);
    return all;
}

// Draw-informed ranking (Zero Entropy Speculation / DICE style):
// Ranks top-K draft candidates by shared-draw Gumbel score:
//   s_draft(v) = log q(v) + g(request_seed, slot_id, abs_position, step_or_branch_id, v)
// Zero extra VRAM: g(...) is statelessly evaluated from the 5-tuple DrawKey.
inline std::vector<RankedCandidate> rank_draw_informed_topk(const std::vector<double>& q,
                                                            const DrawKey& base_key,
                                                            size_t K) {
    validate_prob_dist(q, "rank_draw_informed_topk(q)");
    if (K == 0) throw std::invalid_argument("rank_draw_informed_topk: K must be >= 1");
    const size_t V = q.size();
    const size_t k_eff = std::min(K, V);

    std::vector<RankedCandidate> all;
    all.reserve(V);
    for (size_t v = 0; v < V; ++v) {
        const double pv = q[v];
        const double score = (pv > 0.0)
                                 ? (std::log(pv) + draw_gumbel(base_key.with_token(static_cast<uint32_t>(v))))
                                 : -std::numeric_limits<double>::infinity();
        all.push_back(RankedCandidate{static_cast<uint32_t>(v), score, pv});
    }
    std::partial_sort(all.begin(), all.begin() + static_cast<std::ptrdiff_t>(k_eff), all.end(),
                      [](const RankedCandidate& a, const RankedCandidate& b) {
                          if (a.score != b.score) return a.score > b.score;
                          return a.token_id < b.token_id;
                      });
    all.resize(k_eff);
    return all;
}

// Exact target Gumbel-Max sample using the SAME 5-tuple DrawKey.
// Mathematical identity: P(sample_gumbel_max(p, key) == v) == p[v] for all v.
inline uint32_t sample_gumbel_max(const std::vector<double>& p, const DrawKey& base_key) {
    validate_prob_dist(p, "sample_gumbel_max(p)");
    uint32_t best_tok = 0;
    double best_score = -std::numeric_limits<double>::infinity();
    bool found = false;
    for (size_t v = 0; v < p.size(); ++v) {
        if (p[v] <= 0.0) continue;
        const double s = std::log(p[v]) + draw_gumbel(base_key.with_token(static_cast<uint32_t>(v)));
        if (!found || s > best_score) {
            best_score = s;
            best_tok = static_cast<uint32_t>(v);
            found = true;
        }
    }
    if (!found) throw std::runtime_error("sample_gumbel_max: no positive probability mass");
    return best_tok;
}

// ---- Exact Verification Contracts ----
struct VerifyResult {
    bool accepted = false;
    int accepted_rank = -1; // index into candidates [0..K-1] if accepted, else -1
    uint32_t emitted_token = 0;
};

// 1. Exact Gumbel-Max Coupled Tree Verification (Zero Entropy Speculation / DICE):
//    Computes exact target draw x* = argmax_v (log p(v) + g(base_key.with_token(v))).
//    If x* is among the K draft candidates, returns accepted=true (with its candidate rank);
//    otherwise returns accepted=false and emits exact x*.
//    Marginal distribution of emitted_token is IDENTICALLY p(v) regardless of candidates or q!
inline VerifyResult verify_gumbel_coupled_candidates(const std::vector<double>& p_target,
                                                     const std::vector<RankedCandidate>& candidates,
                                                     const DrawKey& base_key) {
    const uint32_t target_tok = sample_gumbel_max(p_target, base_key);
    for (size_t i = 0; i < candidates.size(); ++i) {
        if (candidates[i].token_id == target_tok) {
            return VerifyResult{/*accepted=*/true, static_cast<int>(i), target_tok};
        }
    }
    return VerifyResult{/*accepted=*/false, -1, target_tok};
}

// 2. Exact Speculative Rejection + Residual Verification (single draft token x ~ q):
//    Accepts x with probability min(1, p(x) / q(x)); on rejection samples from residual
//    r(v) = max(0, p(v) - q(v)) / sum_u max(0, p(u) - q(u)).
//    Uses the 5-tuple DrawKey with distinct domain constants for accept test and residual draw.
//    Mathematical identity: P(emitted_token == v) == p(v) for all v.
inline VerifyResult verify_speculative_rejection_residual(const std::vector<double>& p_target,
                                                          const std::vector<double>& q_draft,
                                                          uint32_t draft_tok,
                                                          const DrawKey& base_key) {
    validate_prob_dist(p_target, "verify_rejection(p)");
    validate_prob_dist(q_draft, "verify_rejection(q)");
    if (p_target.size() != q_draft.size() || draft_tok >= p_target.size()) {
        throw std::invalid_argument("verify_speculative_rejection_residual: size/token mismatch");
    }
    const double qx = q_draft[draft_tok];
    const double px = p_target[draft_tok];
    const double accept_prob = (qx > 0.0) ? std::min(1.0, px / qx) : 0.0;

    constexpr uint64_t kAcceptDomain = 0x586A52454A414343ULL;
    constexpr uint64_t kResidDomain = 0x586A524553494431ULL;
    const double u_acc = draw_uniform_open01(base_key.with_token(draft_tok), kAcceptDomain);
    if (u_acc < accept_prob) {
        return VerifyResult{/*accepted=*/true, 0, draft_tok};
    }

    const size_t V = p_target.size();
    std::vector<double> resid(V, 0.0);
    double rsum = 0.0;
    for (size_t v = 0; v < V; ++v) {
        const double diff = p_target[v] - q_draft[v];
        if (diff > 0.0) {
            resid[v] = diff;
            rsum += diff;
        }
    }
    if (rsum <= 0.0) {
        // Exact match (p == q): draft_tok is always accepted numerically.
        return VerifyResult{/*accepted=*/true, 0, draft_tok};
    }
    const double inv_rsum = 1.0 / rsum;
    for (double& r : resid) r *= inv_rsum;

    // Sample residual via inverse-CDF using 5-tuple PRNG.
    const double u_res = draw_uniform_open01(base_key.with_token(0u), kResidDomain);
    double cum = 0.0;
    uint32_t chosen = static_cast<uint32_t>(V - 1);
    for (size_t v = 0; v < V; ++v) {
        cum += resid[v];
        if (u_res <= cum && resid[v] > 0.0) {
            chosen = static_cast<uint32_t>(v);
            break;
        }
    }
    return VerifyResult{/*accepted=*/false, -1, chosen};
}

// ---- Multi-Step Deterministic Tree-Acceptance Simulator ----
// Simulates a DFlash2 / DSpark draft block of depth `gamma` steps where at each step s in [0, gamma),
// the verifier checks up to K ranked candidates against the target distribution.
// If step s hits (x* in candidates), speculation continues to step s+1; on first miss,
// the block emits the target's exact correction token x* and stops (total tokens = accepted + 1).
struct TreeSimSummary {
    double hit_rate_step0 = 0.0;            // single-step P(x* in C_K)
    double mean_accepted_draft_toks = 0.0;  // E[accepted] in [0, gamma]
    double mean_total_emitted_toks = 0.0;   // E[accepted + 1] in [1, gamma + 1]
    double mean_accepted_rank = 0.0;        // average candidate rank when accepted
};

// Evaluates both raw top-K draft ranking and draw-informed top-K Gumbel-coupled ranking
// on the exact same (p_steps, q_steps) sequence and 5-tuple seeds.
struct TreeSimComparison {
    TreeSimSummary raw_topk;
    TreeSimSummary draw_informed_topk;
    double step0_hit_delta = 0.0;           // draw_informed - raw
    double accepted_toks_lift_ratio = 1.0;  // draw_informed.mean_total / raw.mean_total
};

inline TreeSimComparison simulate_tree_acceptance_comparison(
    const std::vector<std::vector<double>>& p_steps,
    const std::vector<std::vector<double>>& q_steps,
    size_t K,
    size_t n_trials,
    uint64_t request_seed,
    uint32_t slot_id,
    uint32_t base_abs_pos) {
    if (p_steps.empty() || p_steps.size() != q_steps.size()) {
        throw std::invalid_argument("simulate_tree_acceptance_comparison: mismatched step count");
    }
    if (K == 0 || n_trials == 0) {
        throw std::invalid_argument("simulate_tree_acceptance_comparison: K and n_trials must be >= 1");
    }
    const size_t gamma = p_steps.size();

    size_t raw_hit0 = 0, di_hit0 = 0;
    size_t raw_acc_sum = 0, di_acc_sum = 0;
    size_t raw_rank_sum = 0, di_rank_sum = 0;
    size_t raw_rank_cnt = 0, di_rank_cnt = 0;

    // Precompute raw top-K candidate sets (invariant across trials since raw top-K ignores the draw).
    std::vector<std::vector<RankedCandidate>> raw_cands(gamma);
    for (size_t s = 0; s < gamma; ++s) {
        raw_cands[s] = rank_raw_topk(q_steps[s], K);
    }

    for (size_t t = 0; t < n_trials; ++t) {
        bool raw_alive = true;
        bool di_alive = true;
        for (size_t s = 0; s < gamma; ++s) {
            // Distinct abs_position per trial + distinct step_or_branch_id per draft step!
            const DrawKey key{
                request_seed,
                slot_id,
                base_abs_pos + static_cast<uint32_t>(t * (gamma + 1) + s),
                static_cast<uint32_t>(s),
                0u
            };
            // Exact target sample shared by both baselines on this trial/step (paired comparison!).
            const uint32_t target_tok = sample_gumbel_max(p_steps[s], key);

            if (raw_alive) {
                int hit_idx = -1;
                for (size_t i = 0; i < raw_cands[s].size(); ++i) {
                    if (raw_cands[s][i].token_id == target_tok) {
                        hit_idx = static_cast<int>(i);
                        break;
                    }
                }
                if (hit_idx >= 0) {
                    if (s == 0) ++raw_hit0;
                    ++raw_acc_sum;
                    raw_rank_sum += static_cast<size_t>(hit_idx);
                    ++raw_rank_cnt;
                } else {
                    raw_alive = false;
                }
            }

            if (di_alive) {
                const auto di_cands = rank_draw_informed_topk(q_steps[s], key, K);
                int hit_idx = -1;
                for (size_t i = 0; i < di_cands.size(); ++i) {
                    if (di_cands[i].token_id == target_tok) {
                        hit_idx = static_cast<int>(i);
                        break;
                    }
                }
                if (hit_idx >= 0) {
                    if (s == 0) ++di_hit0;
                    ++di_acc_sum;
                    di_rank_sum += static_cast<size_t>(hit_idx);
                    ++di_rank_cnt;
                } else {
                    di_alive = false;
                }
            }

            if (!raw_alive && !di_alive) break;
        }
    }

    const double inv_n = 1.0 / static_cast<double>(n_trials);
    TreeSimComparison cmp{};
    cmp.raw_topk.hit_rate_step0 = static_cast<double>(raw_hit0) * inv_n;
    cmp.raw_topk.mean_accepted_draft_toks = static_cast<double>(raw_acc_sum) * inv_n;
    cmp.raw_topk.mean_total_emitted_toks = 1.0 + cmp.raw_topk.mean_accepted_draft_toks;
    cmp.raw_topk.mean_accepted_rank = raw_rank_cnt ? static_cast<double>(raw_rank_sum) / static_cast<double>(raw_rank_cnt) : 0.0;

    cmp.draw_informed_topk.hit_rate_step0 = static_cast<double>(di_hit0) * inv_n;
    cmp.draw_informed_topk.mean_accepted_draft_toks = static_cast<double>(di_acc_sum) * inv_n;
    cmp.draw_informed_topk.mean_total_emitted_toks = 1.0 + cmp.draw_informed_topk.mean_accepted_draft_toks;
    cmp.draw_informed_topk.mean_accepted_rank = di_rank_cnt ? static_cast<double>(di_rank_sum) / static_cast<double>(di_rank_cnt) : 0.0;

    cmp.step0_hit_delta = cmp.draw_informed_topk.hit_rate_step0 - cmp.raw_topk.hit_rate_step0;
    cmp.accepted_toks_lift_ratio = cmp.draw_informed_topk.mean_total_emitted_toks / cmp.raw_topk.mean_total_emitted_toks;
    return cmp;
}

} // namespace b70::spec
