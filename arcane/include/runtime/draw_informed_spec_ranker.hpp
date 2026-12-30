#pragma once
// runtime/draw_informed_spec_ranker.hpp — Draw-Informed Speculative Candidate Ranking
// (Stage 1 CPU Oracle & Screen, issue #586; Zero Entropy Speculation / DICE style).
//
// Directly reuses Arcane's EXACT production sampler law from
// `arcane/include/kernels/sampling/xe2_sampler.hpp` (Philox4x32-10 keyed strictly on
// `(seed, uint64_t abs_pos, uint32_t vocab_id)`, 23-bit strictly-open uniform
// `(2*(r>>9)+1) * 2^-24`, deterministic IEEE FP32 `det_logf`/`det_expf`, `gumbel_score`,
// `scored_better`, `sample_cpu_reference`, and `spec_accept_gumbel_tree`).
//
// Key invariants:
//   1. Default-OFF runtime toggle (`B70_DRAW_INFORMED_SPEC_RANK=0` default). Core math
//      functions NEVER read environment variables directly.
//   2. Bit-exact parity with `xe2_sampler.hpp` (`L67-101`, `L181-183`, `L518-554`):
//      - Canonical key is strictly `(seed, uint64_t abs_pos, uint32_t vocab_id)`.
//      - Never depends on slot ID, tree traversal order, or branch recycling, so seeded
//        speculative output is 100% bit-for-bit identical to `spec=0` target-only decoding!
//      - 23-bit open uniform `uniform_from_bits(r)` is strictly in `[2^-24, 1 - 2^-24]`
//        for every uint32_t `r` (including `0xFFFFFFFFu` and `0u`), guaranteeing finite
//        Gumbel variates (0 +Inf/NaN).
//   3. Zero extra VRAM: Gumbel draws are regenerated statelessly on demand from
//      `(seed, abs_pos, vocab_id)`.
//   4. Fixed real verifier node budget (`B = 16, 32, 64` total nodes, where node 0 is root
//      and nodes `1..B-1` are allocated draft tokens with explicit `parent[i] < i`, `token[i]`,
//      and `depth[i]`): every tree is verified by `b70::sampler::spec_accept_gumbel_tree`.

#include "kernels/sampling/xe2_sampler.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <queue>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

namespace b70::spec {

// ---- Default-OFF feature gate (B70_DRAW_INFORMED_SPEC_RANK) ----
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

// Re-export exact production Philox4x32-10 draw primitives from xe2_sampler.hpp.
using b70::sampler::SamplingParams;
using b70::sampler::SpecTreeResult;
using b70::sampler::det_expf;
using b70::sampler::det_logf;
using b70::sampler::gumbel_from_uniform;
using b70::sampler::gumbel_score;
using b70::sampler::philox_gumbel;
using b70::sampler::philox_uniform_open01;
using b70::sampler::sample_cpu_reference;
using b70::sampler::scored_better;
using b70::sampler::spec_accept_gumbel_tree;
using b70::sampler::uniform_from_bits;

struct RankedCandidate {
    uint32_t token_id = 0;
    float score = -std::numeric_limits<float>::infinity();
    float logit = -std::numeric_limits<float>::infinity();
};

inline void validate_ranker_inputs(const float* logits, uint32_t V, const SamplingParams& p, size_t K) {
    if (!logits || V == 0u) throw std::invalid_argument("draw_informed_spec_ranker: empty logits");
    if (K == 0u) throw std::invalid_argument("draw_informed_spec_ranker: K must be >= 1");
    if (const auto reason = b70::sampler::validate_sampling_params(p); !reason.empty()) {
        throw std::invalid_argument(reason);
    }
    if (p.is_greedy()) {
        throw std::invalid_argument("draw_informed_spec_ranker: requires sampled temperature > 0");
    }
}

// Resolve exact kept mask matching xe2_sampler.hpp (min_p, top_k, top_p with exact 2^40 integer mass).
inline std::vector<uint8_t> compute_kept_mask(const float* logits, uint32_t V, const SamplingParams& p,
                                              float& out_gmax) {
    if (!logits || V == 0u) throw std::invalid_argument("compute_kept_mask: empty logits");
    const auto shards = b70::sampler::split_shards(logits, V, 1);
    const auto gm = b70::sampler::shard_row_max(shards[0]);
    if (gm.argmax == b70::sampler::kNoToken) {
        throw std::invalid_argument("compute_kept_mask: no finite live logits");
    }
    out_gmax = gm.max;
    const float inv_temp = 1.0f / p.temperature;
    const float min_p = p.has_min_p() ? p.min_p : 0.0f;

    uint64_t cut = b70::sampler::kNoCut;
    if (p.has_top_k() || p.has_top_p()) {
        const uint64_t total = b70::sampler::shard_mass_le(shards[0], gm.max, inv_temp, 0.0f, b70::sampler::kNoCut).mass;
        auto reduce = [&](uint64_t c) {
            return b70::sampler::shard_mass_le(shards[0], gm.max, inv_temp, min_p, c);
        };
        cut = b70::sampler::host_bisect_cut(reduce, p, total, nullptr);
    }
    std::vector<uint8_t> kept(V, 0u);
    for (uint32_t id = 0; id < V; ++id) {
        if (b70::sampler::kept_token(logits[id], id, gm.max, inv_temp, min_p, cut)) {
            kept[id] = 1u;
        }
    }
    return kept;
}

// Baseline: rank top-K draft candidates by raw draft logit (tie-break lower token_id).
inline std::vector<RankedCandidate> rank_raw_topk_logits(const float* draft_logits,
                                                         uint32_t V,
                                                         const SamplingParams& p,
                                                         size_t K) {
    validate_ranker_inputs(draft_logits, V, p, K);
    float gmax = 0.0f;
    const auto kept = compute_kept_mask(draft_logits, V, p, gmax);
    std::vector<RankedCandidate> cands;
    cands.reserve(V);
    for (uint32_t id = 0; id < V; ++id) {
        if (!kept[id]) continue;
        cands.push_back(RankedCandidate{id, (draft_logits[id] - gmax) / p.temperature, draft_logits[id]});
    }
    const size_t k_eff = std::min(K, cands.size());
    std::partial_sort(cands.begin(), cands.begin() + static_cast<std::ptrdiff_t>(k_eff), cands.end(),
                      [](const RankedCandidate& a, const RankedCandidate& b) {
                          return scored_better(a.score, a.token_id, b.score, b.token_id);
                      });
    cands.resize(k_eff);
    return cands;
}

// Draw-informed top-K draft candidate ranking using EXACT production xe2_sampler.hpp
// Philox4x32-10 Gumbel-Max score:
//   score(id) = (draft_logits[id] - gmax) * (1.0f / temperature) + philox_gumbel(seed, abs_pos, id)
// Tie-broken identically by `scored_better` (higher score, then lower global token_id).
// When called on target logits with K >= 1, cands[0].token_id is BIT-EXACT IDENTICAL to
// `b70::sampler::sample_cpu_reference(logits, V, p, abs_pos)`!
inline std::vector<RankedCandidate> rank_draw_informed_topk(const float* draft_logits,
                                                            uint32_t V,
                                                            const SamplingParams& p,
                                                            uint64_t abs_pos,
                                                            size_t K) {
    validate_ranker_inputs(draft_logits, V, p, K);
    float gmax = 0.0f;
    const auto kept = compute_kept_mask(draft_logits, V, p, gmax);
    const float inv_temp = 1.0f / p.temperature;

    std::vector<RankedCandidate> cands;
    cands.reserve(V);
    for (uint32_t id = 0; id < V; ++id) {
        if (!kept[id]) continue;
        const float sc = gumbel_score(draft_logits[id], id, gmax, inv_temp, p.seed, abs_pos);
        cands.push_back(RankedCandidate{id, sc, draft_logits[id]});
    }
    const size_t k_eff = std::min(K, cands.size());
    std::partial_sort(cands.begin(), cands.begin() + static_cast<std::ptrdiff_t>(k_eff), cands.end(),
                      [](const RankedCandidate& a, const RankedCandidate& b) {
                          return scored_better(a.score, a.token_id, b.score, b.token_id);
                      });
    cands.resize(k_eff);
    return cands;
}

// Compute exact target probability vector (after temperature, min_p, top_k, top_p) using xe2_sampler.hpp's
// deterministic det_expf and kept_token law (for chi-squared / marginal parity checks).
inline std::vector<double> exact_sampler_probs(const float* logits, uint32_t V, const SamplingParams& p) {
    float gmax = 0.0f;
    const auto kept = compute_kept_mask(logits, V, p, gmax);
    const float inv_temp = 1.0f / p.temperature;
    std::vector<double> probs(V, 0.0);
    double sum = 0.0;
    for (uint32_t id = 0; id < V; ++id) {
        if (!kept[id]) continue;
        const double w = static_cast<double>(det_expf((logits[id] - gmax) * inv_temp));
        probs[id] = w;
        sum += w;
    }
    if (sum <= 0.0 || !std::isfinite(sum)) {
        throw std::runtime_error("exact_sampler_probs: degenerate sum");
    }
    const double inv = 1.0 / sum;
    for (double& v : probs) v *= inv;
    return probs;
}

// ---- Fixed Real Verifier Node Budget Tree (node 0 = root; total nodes <= node_budget) ----
// Matches `b70::sampler::spec_accept_gumbel_tree(parent, token, n_nodes, winners)` directly!
// Every verify call evaluates strictly `n_nodes <= node_budget` verifier rows (e.g. 16, 32, 64),
// NEVER an unbudgeted K^gamma exponential tree!
struct FixedBudgetSpecTree {
    std::vector<int32_t> parent;   // parent[0] = -1; parent[i] < i for i > 0
    std::vector<uint32_t> token;   // token[0] = root sentinel; token[i] = draft candidate for node i
    std::vector<uint32_t> depth;   // depth[0] = 0; depth[i] = depth[parent[i]] + 1
    uint32_t max_depth = 0;
    uint32_t n_nodes() const noexcept { return static_cast<uint32_t>(parent.size()); }
};

namespace detail {

// Compute normalized log-probabilities of draft logits under temperature (full draft support, no clipping).
inline std::vector<float> draft_log_probs(const float* logits, uint32_t V, float temp) {
    float mx = -std::numeric_limits<float>::infinity();
    for (uint32_t id = 0; id < V; ++id) {
        if (b70::sampler::live_logit(logits[id]) && logits[id] > mx) mx = logits[id];
    }
    const float inv_t = 1.0f / temp;
    double z = 0.0;
    for (uint32_t id = 0; id < V; ++id) {
        if (b70::sampler::live_logit(logits[id])) {
            z += static_cast<double>(det_expf((logits[id] - mx) * inv_t));
        }
    }
    const float log_z = static_cast<float>(std::log(std::max(z, 1e-300)));
    std::vector<float> lp(V, -std::numeric_limits<float>::infinity());
    for (uint32_t id = 0; id < V; ++id) {
        if (b70::sampler::live_logit(logits[id])) {
            lp[id] = (logits[id] - mx) * inv_t - log_z;
        }
    }
    return lp;
}

} // namespace detail

// Build a fixed-node-budget (n_nodes <= node_budget) speculative tree via best-first expansion:
//   - If `draw_informed == false` (Raw-Prob Fixed-Budget Tree):
//       Node priority = cumulative draft log-probability along the path from root (`sum log q(v)`).
//   - If `draw_informed == true` (Draw-Informed Gumbel-Advantage Fixed-Budget Tree):
//       At each node depth d (canonical `abs_pos = base_pos + d`), ranks children by EXACT
//       `xe2_sampler.hpp` `gumbel_score(draft_logits, v, gmax, inv_temp, seed, base_pos + d)`.
//       Child margin penalty is `s_cand - s_best <= 0` (0 for the Gumbel top-1 winner at that depth,
//       small negative for close runner-ups, large negative when top-1 won decisively!).
//       Node priority = cumulative Gumbel-margin score along the path (ties -> shallower, then lower id).
//       Result: spends the fixed B-node verifier budget deep along high-confidence Gumbel winners
//       and branches ONLY where the shared Gumbel draw has a close runner-up!
inline FixedBudgetSpecTree build_fixed_budget_tree(
    const std::vector<std::vector<float>>& draft_logits_by_depth,
    const SamplingParams& draft_params,
    uint64_t base_abs_pos,
    uint32_t node_budget,
    uint32_t max_branch_per_node,
    bool draw_informed) {
    if (node_budget < 2u || draft_logits_by_depth.empty() || max_branch_per_node == 0u) {
        throw std::invalid_argument("build_fixed_budget_tree: invalid budget/depth/branching");
    }
    const uint32_t max_d = static_cast<uint32_t>(draft_logits_by_depth.size());
    const uint32_t V = static_cast<uint32_t>(draft_logits_by_depth[0].size());
    const float inv_temp = 1.0f / draft_params.temperature;

    // Precompute per-depth top-`max_branch_per_node` step options (with exact canonical abs_pos = base_abs_pos + d).
    struct StepOpt {
        uint32_t token_id;
        float step_priority; // <= 0; 0 for Gumbel top-1, log q(v) for raw-prob
    };
    std::vector<std::vector<StepOpt>> step_opts(max_d);
    for (uint32_t d = 0; d < max_d; ++d) {
        const auto& logits = draft_logits_by_depth[d];
        if (draw_informed) {
            const auto cands = rank_draw_informed_topk(
                logits.data(), V, draft_params, base_abs_pos + d, max_branch_per_node);
            const float best_sc = cands.empty() ? 0.0f : cands[0].score;
            step_opts[d].reserve(cands.size());
            for (const auto& c : cands) {
                // Margin below Gumbel top-1 (<= 0). Slight depth discount (-0.05f) prefers earlier
                // close runner-ups over very deep speculative branches at identical margin.
                step_opts[d].push_back(StepOpt{c.token_id, (c.score - best_sc) - 0.05f});
            }
        } else {
            const auto lp = detail::draft_log_probs(logits.data(), V, draft_params.temperature);
            const auto cands = rank_raw_topk_logits(logits.data(), V, draft_params, max_branch_per_node);
            step_opts[d].reserve(cands.size());
            for (const auto& c : cands) {
                step_opts[d].push_back(StepOpt{c.token_id, lp[c.token_id]});
            }
        }
    }
    (void)inv_temp;

    FixedBudgetSpecTree tree;
    tree.parent.reserve(node_budget);
    tree.token.reserve(node_budget);
    tree.depth.reserve(node_budget);
    tree.parent.push_back(-1);
    tree.token.push_back(0u);
    tree.depth.push_back(0u);

    struct FrontierItem {
        float priority;
        int32_t parent_idx;
        uint32_t depth;
        uint32_t token_id;
        bool operator<(const FrontierItem& o) const noexcept {
            if (priority != o.priority) return priority < o.priority; // max-heap
            if (depth != o.depth) return depth > o.depth;             // prefer shallower on tie
            return token_id > o.token_id;
        }
    };

    std::priority_queue<FrontierItem> pq;
    for (const auto& opt : step_opts[0]) {
        pq.push(FrontierItem{opt.step_priority, 0, 1u, opt.token_id});
    }

    while (tree.n_nodes() < node_budget && !pq.empty()) {
        const FrontierItem cur = pq.top();
        pq.pop();
        const int32_t idx = static_cast<int32_t>(tree.n_nodes());
        tree.parent.push_back(cur.parent_idx);
        tree.token.push_back(cur.token_id);
        tree.depth.push_back(cur.depth);
        if (cur.depth > tree.max_depth) tree.max_depth = cur.depth;

        if (cur.depth < max_d) {
            for (const auto& opt : step_opts[cur.depth]) {
                pq.push(FrontierItem{cur.priority + opt.step_priority, idx, cur.depth + 1u, opt.token_id});
            }
        }
    }
    return tree;
}

// Build a fixed-budget K=1 linear chain (depth = min(max_depth, node_budget - 1)) for baseline comparison.
inline FixedBudgetSpecTree build_fixed_budget_chain(
    const std::vector<std::vector<float>>& draft_logits_by_depth,
    const SamplingParams& draft_params,
    uint64_t base_abs_pos,
    uint32_t node_budget,
    bool draw_informed) {
    return build_fixed_budget_tree(
        draft_logits_by_depth, draft_params, base_abs_pos,
        std::min<uint32_t>(node_budget, static_cast<uint32_t>(draft_logits_by_depth.size()) + 1u),
        /*max_branch_per_node=*/1u, draw_informed);
}

// Verify ANY FixedBudgetSpecTree against target logits at each depth using the EXACT production
// `b70::sampler::sample_cpu_reference` + `b70::sampler::spec_accept_gumbel_tree`!
// Every verify row `i` sits at canonical `abs_pos = base_abs_pos + tree.depth[i]`.
// Guaranteed bit-exact identical emitted tokens to `spec=0` target-only decoding!
inline SpecTreeResult verify_fixed_budget_tree(
    const FixedBudgetSpecTree& tree,
    const std::vector<std::vector<float>>& target_logits_by_depth,
    const SamplingParams& target_params,
    uint64_t base_abs_pos) {
    const uint32_t n = tree.n_nodes();
    const uint32_t V = static_cast<uint32_t>(target_logits_by_depth[0].size());
    // Target winner at depth d depends ONLY on (target_logits[d], target_params, canonical abs_pos = base + d).
    std::vector<uint32_t> winner_by_depth(target_logits_by_depth.size(), 0u);
    for (size_t d = 0; d < target_logits_by_depth.size(); ++d) {
        winner_by_depth[d] = sample_cpu_reference(
            target_logits_by_depth[d].data(), V, target_params, base_abs_pos + d);
    }
    std::vector<uint32_t> winners(n, 0u);
    for (uint32_t i = 0; i < n; ++i) {
        const uint32_t d = tree.depth[i];
        winners[i] = (d < winner_by_depth.size()) ? winner_by_depth[d] : 0u;
    }
    return spec_accept_gumbel_tree(tree.parent.data(), tree.token.data(), n, winners.data());
}

struct FixedBudgetSimStats {
    uint32_t node_budget = 0;
    double mean_nodes_used = 0.0;
    double hit_rate_step0 = 0.0;
    double mean_accepted_draft_toks = 0.0;
    double mean_total_emitted_toks = 0.0; // accepted + 1 bonus token
    double emitted_per_verify_row = 0.0;  // mean_total_emitted_toks / mean_nodes_used
};

struct FixedBudgetSimComparison {
    uint32_t node_budget = 0;
    FixedBudgetSimStats chain_gumbel;     // K=1 Gumbel chain (up to depth+1 rows)
    FixedBudgetSimStats raw_tree;         // Fixed-B raw-probability tree
    FixedBudgetSimStats draw_informed_tree; // Fixed-B draw-informed Gumbel-advantage tree
    double lift_vs_raw_tree = 1.0;        // draw_informed.mean_total / raw_tree.mean_total
    double lift_vs_chain = 1.0;           // draw_informed.mean_total / chain_gumbel.mean_total
};

inline FixedBudgetSimComparison simulate_fixed_budget_trees(
    const std::vector<std::vector<float>>& target_logits_by_depth,
    const std::vector<std::vector<float>>& draft_logits_by_depth,
    const SamplingParams& target_params,
    const SamplingParams& draft_params,
    uint32_t node_budget,
    uint32_t max_branch_per_node,
    size_t n_trials,
    uint64_t base_abs_pos) {
    if (target_logits_by_depth.size() != draft_logits_by_depth.size() || target_logits_by_depth.empty()) {
        throw std::invalid_argument("simulate_fixed_budget_trees: mismatched depth vectors");
    }
    const uint32_t gamma = static_cast<uint32_t>(target_logits_by_depth.size());
    const uint32_t V = static_cast<uint32_t>(target_logits_by_depth[0].size());

    // Pre-build raw tree once (raw draft logits do not depend on the Gumbel draw).
    const auto raw_tree_proto = build_fixed_budget_tree(
        draft_logits_by_depth, draft_params, base_abs_pos, node_budget, max_branch_per_node, /*draw_informed=*/false);

    uint64_t chain_hit0 = 0, raw_hit0 = 0, di_hit0 = 0;
    uint64_t chain_acc = 0, raw_acc = 0, di_acc = 0;
    uint64_t chain_nodes = 0, raw_nodes = 0, di_nodes = 0;

    for (size_t t = 0; t < n_trials; ++t) {
        const uint64_t pos0 = base_abs_pos + static_cast<uint64_t>(t) * static_cast<uint64_t>(gamma + 2u);

        // Compute exact target winners ONCE for this trial (shared across all 3 methods).
        std::vector<uint32_t> target_winners(gamma + 1u, 0u);
        for (uint32_t d = 0; d < gamma; ++d) {
            target_winners[d] = sample_cpu_reference(target_logits_by_depth[d].data(), V, target_params, pos0 + d);
        }
        // Bonus token at depth gamma (if all gamma draft steps are accepted).
        target_winners[gamma] = sample_cpu_reference(target_logits_by_depth[0].data(), V, target_params, pos0 + gamma);

        auto eval_tree = [&](const FixedBudgetSpecTree& tr, uint64_t& hit0, uint64_t& acc_sum, uint64_t& node_sum) {
            const uint32_t n = tr.n_nodes();
            std::vector<uint32_t> w(n, 0u);
            for (uint32_t i = 0; i < n; ++i) w[i] = target_winners[tr.depth[i]];
            const auto res = spec_accept_gumbel_tree(tr.parent.data(), tr.token.data(), n, w.data());
            const uint32_t accepted = static_cast<uint32_t>(res.nodes.size());
            if (accepted >= 1u) ++hit0;
            acc_sum += accepted;
            node_sum += n;
        };

        const auto ch = build_fixed_budget_chain(draft_logits_by_depth, draft_params, pos0, node_budget, true);
        const auto di = build_fixed_budget_tree(
            draft_logits_by_depth, draft_params, pos0, node_budget, max_branch_per_node, /*draw_informed=*/true);

        eval_tree(ch, chain_hit0, chain_acc, chain_nodes);
        eval_tree(raw_tree_proto, raw_hit0, raw_acc, raw_nodes);
        eval_tree(di, di_hit0, di_acc, di_nodes);
    }

    auto finish = [&](uint64_t hit0, uint64_t acc_sum, uint64_t node_sum) {
        FixedBudgetSimStats st{};
        st.node_budget = node_budget;
        st.mean_nodes_used = static_cast<double>(node_sum) / static_cast<double>(n_trials);
        st.hit_rate_step0 = static_cast<double>(hit0) / static_cast<double>(n_trials);
        st.mean_accepted_draft_toks = static_cast<double>(acc_sum) / static_cast<double>(n_trials);
        st.mean_total_emitted_toks = 1.0 + st.mean_accepted_draft_toks;
        st.emitted_per_verify_row = st.mean_total_emitted_toks / std::max(st.mean_nodes_used, 1.0);
        return st;
    };

    FixedBudgetSimComparison out{};
    out.node_budget = node_budget;
    out.chain_gumbel = finish(chain_hit0, chain_acc, chain_nodes);
    out.raw_tree = finish(raw_hit0, raw_acc, raw_nodes);
    out.draw_informed_tree = finish(di_hit0, di_acc, di_nodes);
    out.lift_vs_raw_tree = out.draw_informed_tree.mean_total_emitted_toks / out.raw_tree.mean_total_emitted_toks;
    out.lift_vs_chain = out.draw_informed_tree.mean_total_emitted_toks / out.chain_gumbel.mean_total_emitted_toks;
    return out;
}

} // namespace b70::spec
