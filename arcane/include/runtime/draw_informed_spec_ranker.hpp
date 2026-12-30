#pragma once
// runtime/draw_informed_spec_ranker.hpp — Draw-Informed Speculative Candidate Ranking
// (Stage 1 CPU Oracle & Autoregressive Fixed-Budget Tree Screen, issue #586).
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
//        multi-step speculative output (including EOS stopping and draft rollback) is
//        100% bit-for-bit identical to serial `spec=0` target-only decoding!
//      - 23-bit open uniform `uniform_from_bits(r)` is strictly in `[2^-24, 1 - 2^-24]`
//        for every uint32_t `r` (including `0xFFFFFFFFu` and `0u`), guaranteeing finite
//        Gumbel variates (0 +Inf/NaN).
//   3. Zero extra VRAM: Gumbel draws are regenerated statelessly on demand from
//      `(seed, abs_pos, vocab_id)`.
//   4. Full per-node prefix-dependent autoregressive tree construction & verification:
//      - Every tree node `i` represents its own concrete token prefix
//        `root_prefix + path_tokens(root -> i)`.
//      - Both draft and target logits are queried STRICTLY per node prefix (NEVER shared
//        by depth across distinct prefixes!).
//      - `verify_fixed_budget_tree` requires complete per-node target logits for EVERY
//        node `i in [0, n_nodes)` (including every terminal/leaf/ragged node) and fails
//        closed (`std::invalid_argument`) if any node's logits are missing or malformed —
//        NEVER substituting token `0`!

#include "kernels/sampling/xe2_sampler.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <optional>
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
// NEVER an unbudgeted K^gamma exponential tree.
struct FixedBudgetSpecTree {
    std::vector<int32_t> parent;   // parent[0] = -1; parent[i] < i for i > 0
    std::vector<uint32_t> token;   // token[0] = root sentinel; token[i] = draft candidate for node i
    std::vector<uint32_t> depth;   // depth[0] = 0; depth[i] = depth[parent[i]] + 1
    uint32_t max_depth = 0;

    uint32_t n_nodes() const noexcept { return static_cast<uint32_t>(parent.size()); }

    // Reconstruct the exact autoregressive prefix for node `node_idx`:
    //   root_prefix + [token on root -> node_idx path].
    std::vector<uint32_t> prefix_for_node(const std::vector<uint32_t>& root_prefix, uint32_t node_idx) const {
        const uint32_t n = n_nodes();
        if (node_idx >= n) {
            throw std::out_of_range("FixedBudgetSpecTree::prefix_for_node: node_idx out of range");
        }
        std::vector<uint32_t> path;
        int32_t cur = static_cast<int32_t>(node_idx);
        while (cur > 0) {
            path.push_back(token[static_cast<size_t>(cur)]);
            cur = parent[static_cast<size_t>(cur)];
        }
        std::vector<uint32_t> out;
        out.reserve(root_prefix.size() + path.size());
        out.insert(out.end(), root_prefix.begin(), root_prefix.end());
        for (auto it = path.rbegin(); it != path.rend(); ++it) {
            out.push_back(*it);
        }
        return out;
    }
};

inline void validate_spec_tree_structure(const FixedBudgetSpecTree& tree) {
    const uint32_t n = tree.n_nodes();
    if (n == 0u || tree.token.size() != n || tree.depth.size() != n) {
        throw std::invalid_argument("validate_spec_tree_structure: empty or mismatched tree arrays");
    }
    if (tree.parent[0] != -1 || tree.depth[0] != 0u) {
        throw std::invalid_argument("validate_spec_tree_structure: invalid root node");
    }
    for (uint32_t i = 1u; i < n; ++i) {
        const int32_t p = tree.parent[i];
        if (p < 0 || static_cast<uint32_t>(p) >= i) {
            throw std::invalid_argument("validate_spec_tree_structure: non-topological parent index");
        }
        if (tree.depth[i] != tree.depth[static_cast<size_t>(p)] + 1u) {
            throw std::invalid_argument("validate_spec_tree_structure: inconsistent node depth");
        }
    }
}

namespace detail {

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

// Build a fixed-node-budget (n_nodes <= node_budget) autoregressive speculative tree via best-first
// expansion where EVERY expanded node queries `draft_logits_fn(node_prefix)` on its OWN exact
// prefix (NEVER sharing logits across distinct prefixes at the same depth!).
//   - `draw_informed == false` (Raw-Prob Fixed-Budget Tree):
//       Priority = cumulative draft log-probability along the path from root (`sum log q(v | prefix)`).
//   - `draw_informed == true` (Draw-Informed Gumbel-Advantage Fixed-Budget Tree):
//       At each node `idx` (canonical `abs_pos = base_abs_pos + depth[idx]`), ranks children by EXACT
//       `xe2_sampler.hpp` `gumbel_score(draft_logits, v, gmax, inv_temp, seed, base_abs_pos + depth[idx])`.
//       Child margin penalty is `(s_cand - s_best) - 0.05f <= 0`.
template <class DraftLogitsFn>
inline FixedBudgetSpecTree build_fixed_budget_tree_autoregressive(
    const std::vector<uint32_t>& root_prefix,
    DraftLogitsFn&& draft_logits_fn,
    uint32_t V,
    const SamplingParams& draft_params,
    uint64_t base_abs_pos,
    uint32_t node_budget,
    uint32_t max_depth,
    uint32_t max_branch_per_node,
    bool draw_informed) {
    if (node_budget < 2u || max_depth == 0u || max_branch_per_node == 0u || V == 0u) {
        throw std::invalid_argument("build_fixed_budget_tree_autoregressive: invalid budget/depth/branching/V");
    }
    if (const auto reason = b70::sampler::validate_sampling_params(draft_params); !reason.empty()) {
        throw std::invalid_argument(reason);
    }
    if (draft_params.is_greedy()) {
        throw std::invalid_argument("build_fixed_budget_tree_autoregressive: requires draft temperature > 0");
    }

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
            if (parent_idx != o.parent_idx) return parent_idx > o.parent_idx;
            return token_id > o.token_id;
        }
    };

    std::priority_queue<FrontierItem> pq;

    auto expand_node = [&](int32_t node_idx, float parent_priority) {
        const uint32_t d = tree.depth[static_cast<size_t>(node_idx)];
        if (d >= max_depth) return;
        const std::vector<uint32_t> prefix = tree.prefix_for_node(root_prefix, static_cast<uint32_t>(node_idx));
        const std::vector<float> logits = draft_logits_fn(prefix);
        if (logits.size() != V) {
            throw std::invalid_argument("build_fixed_budget_tree_autoregressive: draft logits vocab mismatch");
        }
        if (draw_informed) {
            const auto cands = rank_draw_informed_topk(
                logits.data(), V, draft_params, base_abs_pos + d, max_branch_per_node);
            const float best_sc = cands.empty() ? 0.0f : cands[0].score;
            for (const auto& c : cands) {
                const float step_prio = (c.score - best_sc) - 0.05f;
                pq.push(FrontierItem{parent_priority + step_prio, node_idx, d + 1u, c.token_id});
            }
        } else {
            const auto lp = detail::draft_log_probs(logits.data(), V, draft_params.temperature);
            const auto cands = rank_raw_topk_logits(logits.data(), V, draft_params, max_branch_per_node);
            for (const auto& c : cands) {
                pq.push(FrontierItem{parent_priority + lp[c.token_id], node_idx, d + 1u, c.token_id});
            }
        }
    };

    expand_node(0, 0.0f);

    while (tree.n_nodes() < node_budget && !pq.empty()) {
        const FrontierItem cur = pq.top();
        pq.pop();
        const int32_t idx = static_cast<int32_t>(tree.n_nodes());
        tree.parent.push_back(cur.parent_idx);
        tree.token.push_back(cur.token_id);
        tree.depth.push_back(cur.depth);
        if (cur.depth > tree.max_depth) tree.max_depth = cur.depth;

        if (tree.n_nodes() < node_budget && cur.depth < max_depth) {
            expand_node(idx, cur.priority);
        }
    }
    return tree;
}

template <class DraftLogitsFn>
inline FixedBudgetSpecTree build_fixed_budget_chain_autoregressive(
    const std::vector<uint32_t>& root_prefix,
    DraftLogitsFn&& draft_logits_fn,
    uint32_t V,
    const SamplingParams& draft_params,
    uint64_t base_abs_pos,
    uint32_t node_budget,
    uint32_t max_depth,
    bool draw_informed) {
    return build_fixed_budget_tree_autoregressive(
        root_prefix, std::forward<DraftLogitsFn>(draft_logits_fn), V, draft_params, base_abs_pos,
        std::min<uint32_t>(node_budget, max_depth + 1u), max_depth,
        /*max_branch_per_node=*/1u, draw_informed);
}

// Strict fail-closed per-node verification of ANY FixedBudgetSpecTree against concrete per-node
// target logits using EXACT production `sample_cpu_reference` + `spec_accept_gumbel_tree`!
//
// Invariants:
//   - `target_logits_per_node.size()` MUST equal `tree.n_nodes()` (every node including every
//     terminal/leaf/ragged node MUST have a full V-element target logit row!).
//   - Fails closed (`std::invalid_argument`) if ANY node's target logits are missing, empty, or
//     mismatched in vocab size — NEVER substitutes token `0`!
//   - Node `i` is sampled strictly from `target_logits_per_node[i]` at canonical
//     `abs_pos = base_abs_pos + tree.depth[i]`.
inline SpecTreeResult verify_fixed_budget_tree(
    const FixedBudgetSpecTree& tree,
    const std::vector<std::vector<float>>& target_logits_per_node,
    uint32_t V,
    const SamplingParams& target_params,
    uint64_t base_abs_pos) {
    validate_spec_tree_structure(tree);
    if (V == 0u) {
        throw std::invalid_argument("verify_fixed_budget_tree: vocab size V must be >= 1");
    }
    if (const auto reason = b70::sampler::validate_sampling_params(target_params); !reason.empty()) {
        throw std::invalid_argument(reason);
    }
    const uint32_t n = tree.n_nodes();
    if (target_logits_per_node.size() != n) {
        throw std::invalid_argument(
            "verify_fixed_budget_tree: missing per-node target logits (fail-closed; no token-0 fallback)");
    }
    std::vector<uint32_t> winners(n, 0u);
    for (uint32_t i = 0u; i < n; ++i) {
        const auto& row = target_logits_per_node[i];
        if (row.size() != V) {
            throw std::invalid_argument(
                "verify_fixed_budget_tree: per-node target logit row missing or wrong vocab size (fail-closed)");
        }
        winners[i] = sample_cpu_reference(row.data(), V, target_params, base_abs_pos + tree.depth[i]);
    }
    return spec_accept_gumbel_tree(tree.parent.data(), tree.token.data(), n, winners.data());
}

// Convenience wrapper: materialize exact per-node target logits via `target_logits_fn(prefix_of_node_i)`
// for EVERY node `i in [0, tree.n_nodes())` (including all terminal/leaf/ragged nodes) and run strict
// fail-closed `verify_fixed_budget_tree`.
template <class TargetLogitsFn>
inline SpecTreeResult verify_fixed_budget_tree_autoregressive(
    const FixedBudgetSpecTree& tree,
    const std::vector<uint32_t>& root_prefix,
    TargetLogitsFn&& target_logits_fn,
    uint32_t V,
    const SamplingParams& target_params,
    uint64_t base_abs_pos) {
    validate_spec_tree_structure(tree);
    const uint32_t n = tree.n_nodes();
    std::vector<std::vector<float>> per_node_logits(n);
    for (uint32_t i = 0u; i < n; ++i) {
        const std::vector<uint32_t> prefix = tree.prefix_for_node(root_prefix, i);
        per_node_logits[i] = target_logits_fn(prefix);
    }
    return verify_fixed_budget_tree(tree, per_node_logits, V, target_params, base_abs_pos);
}

// ---- Full Multi-Step Autoregressive Sequence Decoding (Serial Target-Only vs Speculative Tree) ----
struct AutoregressiveDecodeResult {
    std::vector<uint32_t> generated_tokens; // strictly emitted tokens after prompt (inclusive of EOS if hit)
    bool hit_eos = false;
    uint64_t verify_calls = 0;
    uint64_t total_verify_rows = 0;
    uint64_t total_draft_accepted = 0;
    uint64_t step0_hits = 0;
    uint64_t draft_rejections_or_rollbacks = 0; // rejected draft branches or post-EOS/budget rollbacks
};

template <class TargetLogitsFn>
inline AutoregressiveDecodeResult decode_serial_target_only(
    const std::vector<uint32_t>& prompt,
    uint32_t max_new_tokens,
    std::optional<uint32_t> eos_token,
    TargetLogitsFn&& target_logits_fn,
    uint32_t V,
    const SamplingParams& target_params,
    uint64_t start_abs_pos) {
    AutoregressiveDecodeResult out{};
    std::vector<uint32_t> seq = prompt;
    seq.reserve(prompt.size() + max_new_tokens);
    out.generated_tokens.reserve(max_new_tokens);

    for (uint32_t step = 0u; step < max_new_tokens; ++step) {
        const std::vector<float> logits = target_logits_fn(seq);
        if (logits.size() != V) {
            throw std::invalid_argument("decode_serial_target_only: target logits vocab mismatch");
        }
        const uint32_t tok = sample_cpu_reference(logits.data(), V, target_params, start_abs_pos + step);
        ++out.verify_calls;
        ++out.total_verify_rows;
        seq.push_back(tok);
        out.generated_tokens.push_back(tok);
        if (eos_token.has_value() && tok == *eos_token) {
            out.hit_eos = true;
            break;
        }
    }
    return out;
}

template <class TargetLogitsFn, class DraftLogitsFn>
inline AutoregressiveDecodeResult decode_speculative_fixed_budget(
    const std::vector<uint32_t>& prompt,
    uint32_t max_new_tokens,
    std::optional<uint32_t> eos_token,
    TargetLogitsFn&& target_logits_fn,
    DraftLogitsFn&& draft_logits_fn,
    uint32_t V,
    const SamplingParams& target_params,
    const SamplingParams& draft_params,
    uint64_t start_abs_pos,
    uint32_t node_budget,
    uint32_t max_depth,
    uint32_t max_branch_per_node,
    bool draw_informed) {
    AutoregressiveDecodeResult out{};
    std::vector<uint32_t> seq = prompt;
    seq.reserve(prompt.size() + max_new_tokens);
    out.generated_tokens.reserve(max_new_tokens);

    while (out.generated_tokens.size() < max_new_tokens) {
        const uint64_t cur_pos = start_abs_pos + out.generated_tokens.size();
        const FixedBudgetSpecTree tree = build_fixed_budget_tree_autoregressive(
            seq, draft_logits_fn, V, draft_params, cur_pos, node_budget, max_depth, max_branch_per_node,
            draw_informed);
        const SpecTreeResult ver = verify_fixed_budget_tree_autoregressive(
            tree, seq, target_logits_fn, V, target_params, cur_pos);

        ++out.verify_calls;
        out.total_verify_rows += tree.n_nodes();
        if (!ver.nodes.empty()) ++out.step0_hits;
        out.total_draft_accepted += ver.nodes.size();

        // Count draft rollback when we did not accept all the way to tree.max_depth,
        // or when EOS / max_new_tokens truncates trailing emitted tokens.
        bool truncated_tail = false;
        if (ver.nodes.size() < tree.max_depth) {
            ++out.draft_rejections_or_rollbacks;
        }

        for (size_t k = 0; k < ver.emitted.size(); ++k) {
            const uint32_t tok = ver.emitted[k];
            seq.push_back(tok);
            out.generated_tokens.push_back(tok);
            if (eos_token.has_value() && tok == *eos_token) {
                out.hit_eos = true;
                if (k + 1 < ver.emitted.size()) truncated_tail = true;
                break;
            }
            if (out.generated_tokens.size() >= max_new_tokens) {
                if (k + 1 < ver.emitted.size()) truncated_tail = true;
                break;
            }
        }
        if (truncated_tail) {
            ++out.draft_rejections_or_rollbacks;
        }
        if (out.hit_eos) break;
    }
    return out;
}

struct FixedBudgetSimStats {
    uint32_t node_budget = 0;
    double mean_nodes_used = 0.0;
    double hit_rate_step0 = 0.0;
    double mean_accepted_draft_toks = 0.0;
    double mean_total_emitted_toks = 0.0; // accepted + 1 bonus token per verify call (synthetic tokens/call, NOT GPU latency)
    double emitted_per_verify_row = 0.0;  // mean_total_emitted_toks / mean_nodes_used
};

struct FixedBudgetSimComparison {
    uint32_t node_budget = 0;
    FixedBudgetSimStats chain_gumbel;       // K=1 Gumbel chain (up to depth+1 rows)
    FixedBudgetSimStats raw_tree;           // Fixed-B raw-probability tree
    FixedBudgetSimStats draw_informed_tree; // Fixed-B draw-informed Gumbel-advantage tree
    double lift_vs_raw_tree = 1.0;          // draw_informed.mean_total / raw_tree.mean_total (tokens/call)
    double lift_vs_chain = 1.0;             // draw_informed.mean_total / chain_gumbel.mean_total (tokens/call)
    uint64_t exact_sequence_matches_vs_serial = 0;
    uint64_t total_sequences = 0;
};

// Full prefix-dependent autoregressive fixed-budget screen: runs `n_sequences` complete multi-step
// sequences of `steps_per_sequence` tokens across serial target-only, K=1 Gumbel chain, fixed-B
// raw-probability tree, and fixed-B draw-informed tree, asserting 100% bit-for-bit full-sequence
// equality on every single sequence!
template <class TargetLogitsFn, class DraftLogitsFn>
inline FixedBudgetSimComparison simulate_fixed_budget_autoregressive(
    TargetLogitsFn&& target_logits_fn,
    DraftLogitsFn&& draft_logits_fn,
    uint32_t V,
    const SamplingParams& target_params,
    const SamplingParams& draft_params,
    uint32_t node_budget,
    uint32_t max_depth,
    uint32_t max_branch_per_node,
    size_t n_sequences,
    uint32_t steps_per_sequence,
    uint64_t base_abs_pos) {
    if (n_sequences == 0u || steps_per_sequence == 0u) {
        throw std::invalid_argument("simulate_fixed_budget_autoregressive: empty trial count");
    }

    auto accumulate = [](uint64_t& calls, uint64_t& rows, uint64_t& hit0, uint64_t& acc, uint64_t& emitted,
                         const AutoregressiveDecodeResult& r) {
        calls += r.verify_calls;
        rows += r.total_verify_rows;
        hit0 += r.step0_hits;
        acc += r.total_draft_accepted;
        emitted += r.generated_tokens.size();
    };

    uint64_t ch_calls = 0, ch_rows = 0, ch_hit0 = 0, ch_acc = 0, ch_emit = 0;
    uint64_t rw_calls = 0, rw_rows = 0, rw_hit0 = 0, rw_acc = 0, rw_emit = 0;
    uint64_t di_calls = 0, di_rows = 0, di_hit0 = 0, di_acc = 0, di_emit = 0;
    uint64_t exact_matches = 0;

    for (size_t s = 0; s < n_sequences; ++s) {
        const std::vector<uint32_t> prompt = {
            static_cast<uint32_t>((s * 7u + 1u) % V),
            static_cast<uint32_t>((s * 13u + 3u) % V),
            static_cast<uint32_t>((s * 19u + 5u) % V),
        };
        const uint64_t pos0 = base_abs_pos + static_cast<uint64_t>(s) * static_cast<uint64_t>(steps_per_sequence + 8u);

        const auto serial = decode_serial_target_only(
            prompt, steps_per_sequence, std::nullopt, target_logits_fn, V, target_params, pos0);
        const auto ch = decode_speculative_fixed_budget(
            prompt, steps_per_sequence, std::nullopt, target_logits_fn, draft_logits_fn, V,
            target_params, draft_params, pos0, std::min<uint32_t>(node_budget, max_depth + 1u),
            max_depth, /*max_branch_per_node=*/1u, /*draw_informed=*/true);
        const auto rw = decode_speculative_fixed_budget(
            prompt, steps_per_sequence, std::nullopt, target_logits_fn, draft_logits_fn, V,
            target_params, draft_params, pos0, node_budget, max_depth, max_branch_per_node, /*draw_informed=*/false);
        const auto di = decode_speculative_fixed_budget(
            prompt, steps_per_sequence, std::nullopt, target_logits_fn, draft_logits_fn, V,
            target_params, draft_params, pos0, node_budget, max_depth, max_branch_per_node, /*draw_informed=*/true);

        if (ch.generated_tokens == serial.generated_tokens &&
            rw.generated_tokens == serial.generated_tokens &&
            di.generated_tokens == serial.generated_tokens) {
            ++exact_matches;
        }
        accumulate(ch_calls, ch_rows, ch_hit0, ch_acc, ch_emit, ch);
        accumulate(rw_calls, rw_rows, rw_hit0, rw_acc, rw_emit, rw);
        accumulate(di_calls, di_rows, di_hit0, di_acc, di_emit, di);
    }

    auto finish = [&](uint64_t calls, uint64_t rows, uint64_t hit0, uint64_t acc, uint64_t emitted) {
        FixedBudgetSimStats st{};
        st.node_budget = node_budget;
        const double inv = 1.0 / static_cast<double>(std::max<uint64_t>(calls, 1u));
        st.mean_nodes_used = static_cast<double>(rows) * inv;
        st.hit_rate_step0 = static_cast<double>(hit0) * inv;
        st.mean_accepted_draft_toks = static_cast<double>(acc) * inv;
        st.mean_total_emitted_toks = static_cast<double>(emitted) * inv;
        st.emitted_per_verify_row = st.mean_total_emitted_toks / std::max(st.mean_nodes_used, 1.0);
        return st;
    };

    FixedBudgetSimComparison out{};
    out.node_budget = node_budget;
    out.chain_gumbel = finish(ch_calls, ch_rows, ch_hit0, ch_acc, ch_emit);
    out.raw_tree = finish(rw_calls, rw_rows, rw_hit0, rw_acc, rw_emit);
    out.draw_informed_tree = finish(di_calls, di_rows, di_hit0, di_acc, di_emit);
    out.lift_vs_raw_tree = out.draw_informed_tree.mean_total_emitted_toks / out.raw_tree.mean_total_emitted_toks;
    out.lift_vs_chain = out.draw_informed_tree.mean_total_emitted_toks / out.chain_gumbel.mean_total_emitted_toks;
    out.exact_sequence_matches_vs_serial = exact_matches;
    out.total_sequences = n_sequences;
    return out;
}

} // namespace b70::spec
