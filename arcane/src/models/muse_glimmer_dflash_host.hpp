#pragma once
// Geometry and admission for the publisher's Muse Glimmer 1.5 DFlash-2 GGUF.
// Kept independent of SYCL so the CLI and CPU tests can reject a mismatched
// assistant before allocating any model memory.
#include "gguf.hpp"
#include "muse_spec_policy.hpp"
#include "muse_df2_validate.hpp"
#include <algorithm>
#include <array>
#include <cerrno>
#include <cctype>
#include <cstddef>
#include <cstdio>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace b70::muse {
inline int accepted_prefix(const int32_t* inputs, const int32_t* predictions, int drafts,
                           const std::vector<int32_t>* stops) {
    int n = 0;
    while (n < drafts && predictions[n] == inputs[n + 1]) {
        if (stops && std::find(stops->begin(), stops->end(), predictions[n]) != stops->end()) break;
        ++n;
    }
    return n;
}
} // namespace b70::muse

namespace b70::muse::df2 {
// Geometry constants and validate() live in runtime/muse_df2_validate.hpp.

// Rows of one verification tree. The drafter still proposes at most proposals = 15 tokens in depth, so a path has at most max_rows
// rows; only the number of nodes grows. More than max_rows rows need B70_MUSE_WIDE_TREE.
inline constexpr int kVerifyTreeMaxRows = 32;
static_assert(kVerifyTreeMaxRows >= max_rows && kVerifyTreeMaxRows <= 32);   // bits of anc_mask

struct DdTreePlan {
    int n = 1;
    bool is_tree = false;
    int8_t parent[kVerifyTreeMaxRows]{-1};
    int8_t depth[kVerifyTreeMaxRows]{};
    uint32_t anc_mask[kVerifyTreeMaxRows]{};
    uint8_t anc_row[kVerifyTreeMaxRows][max_rows]{};
    int32_t tokens[kVerifyTreeMaxRows]{};
};

inline void finalize_tree_plan(DdTreePlan& plan) {
    if (plan.n < 1 || plan.n > kVerifyTreeMaxRows || plan.parent[0] != -1)
        throw std::logic_error("Muse DDTree: invalid size or root");
    plan.is_tree = false;
    plan.depth[0] = 0;
    plan.anc_mask[0] = 1u;
    plan.anc_row[0][0] = 0;
    for (int i = 1; i < plan.n; ++i) {
        const int p = plan.parent[i];
        // DFS can only extend the previous row or backtrack to one of its ancestors.
        if (p < 0 || p >= i || !(plan.anc_mask[i - 1] & (1u << p)))
            throw std::logic_error("Muse DDTree: invalid DFS parent");
        if (plan.depth[p] + 1 >= max_rows) throw std::logic_error("Muse DDTree: path too deep");
        plan.is_tree |= p != i - 1;
        plan.depth[i] = plan.depth[p] + 1;
        plan.anc_mask[i] = plan.anc_mask[p] | (1u << i);
        std::copy_n(plan.anc_row[p], plan.depth[i], plan.anc_row[i]);
        plan.anc_row[i][plan.depth[i]] = uint8_t(i);
    }
}

// Wave-2O. What followed the latest earlier occurrence of the last 4, else 3, else 2 tokens up to and including `anchor`. hist may end
// with the anchor, and then that entry is the anchor itself; otherwise the anchor is taken to follow it. A match ends before the anchor
// and has at least two tokens between it and the anchor. Returns how many tokens went to out_toks: 0, or 2 .. max_len.
inline int find_ngram_graft(const int32_t* hist, size_t len, int32_t anchor, int max_len, int32_t* out_toks) noexcept {
    const auto valid = [](int32_t t) { return t >= 0 && t < vocab; };   // pictures are negative in the history
    if (!hist || !out_toks || max_len < 2 || !valid(anchor)) return 0;
    const size_t end = len && hist[len - 1] == anchor ? len - 1 : len;   // where the anchor stands
    if (end < 3) return 0;
    constexpr int longest = 4;
    int best = 1;
    size_t from = 0;
    for (size_t pos = end - 2; pos-- > 1 && best < longest; ) {   // pos + 2 < end
        if (hist[pos] != anchor || !valid(hist[pos + 1]) || !valid(hist[pos + 2])) continue;
        int order = 1;
        while (order < longest && size_t(order) <= pos && valid(hist[pos - order]) && hist[pos - order] == hist[end - order]) ++order;
        if (order > best) best = order, from = pos + 1;
    }
    if (best < 2) return 0;
    int n = 0;
    while (n < max_len && from + n < end && valid(hist[from + n])) {
        out_toks[n] = hist[from + n];
        ++n;
    }
    return n;
}

// graft_toks: a guess at the tokens behind the anchor from elsewhere (find_ngram_graft()). The part of it that leaves the tree, at most
// six nodes, goes into free rows, then into those of leaves whose path has a probability below 5%. The target checks these rows like any other.
inline DdTreePlan build_ddtree_from_lattice(int32_t anchor, int n_draft, const int32_t* cand_ids,
                                            const float* scores, int tree_nodes, float tree_temp = 1.f,
                                            float tree_cut = 0.02f, const int32_t* graft_toks = nullptr,
                                            int graft_len = 0, float wide_adapt_ratio = 0.f,
                                            bool* out_clipped = nullptr) {
    if (out_clipped) *out_clipped = false;
    if (!cand_ids || !scores || n_draft < 1 || n_draft > proposals || tree_nodes < 1 || tree_nodes >= kVerifyTreeMaxRows ||
        !(tree_temp > 0.f && std::isfinite(tree_temp)) || !(tree_cut >= 0.f && tree_cut <= 1.f) ||
        !(std::isfinite(wide_adapt_ratio) && wide_adapt_ratio >= 0.f))
        throw std::invalid_argument("Muse DDTree: invalid lattice parameters");

    // Expansion indices are stable until the final DFS. Each parent contributes
    // at most topk edges and we expand at most tree_nodes parents.
    struct Node {
        int parent, depth, slot;
        int32_t token;
        double logp;
    };
    Node nodes[kVerifyTreeMaxRows], frontier[(kVerifyTreeMaxRows - 1) * topk];
    nodes[0] = {-1, 0, 0, anchor, 0.};
    int count = 1, end = 0;
    while (count <= tree_nodes) {
        const int u = count - 1;
        const auto& node = nodes[u];
        const int d = node.depth;
        if (d < n_draft) {
            const auto* ids = cand_ids + d * topk;
            const auto* row = scores + (d * topk + node.slot) * topk;
            const int begin = end;
            double peak = -std::numeric_limits<double>::infinity();
            for (int k = 0; k < topk; ++k) {
                if (ids[k] < 0 || ids[k] >= vocab || !std::isfinite(row[k])) continue;
                int j = begin;
                while (j < end && frontier[j].token != ids[k]) ++j;
                // Deduplicate before normalizing. The winning slot is also
                // the predecessor index for this edge's next distribution.
                if (j < end && row[frontier[j].slot] >= row[k]) continue;
                if (j == end) ++end;
                frontier[j] = {u, d + 1, k, ids[k], row[k]};
                peak = std::max(peak, double(row[k]));
            }
            if (end > begin) {
                double sum = 0.;
                for (int j = begin; j < end; ++j) {
                    frontier[j].logp = (frontier[j].logp - peak) / tree_temp;
                    sum += std::exp(frontier[j].logp);
                }
                const double base = node.logp - std::log(sum);
                for (int j = begin; j < end; ++j) frontier[j].logp += base;
            }
        }
        if (!end) break;
        auto* best = std::min_element(frontier, frontier + end, [](const Node& a, const Node& b) {
            if (a.logp != b.logp) return a.logp > b.logp;
            if (a.parent != b.parent) return a.parent < b.parent;
            return a.slot < b.slot;
        });
        if (std::exp(best->logp) < tree_cut) break;
        nodes[count++] = *best;
        *best = frontier[--end];
    }

    // Wide adapt: when the first max_rows nodes already hold nearly all the lattice mass, drop the tail nodes before grafting.
    if (wide_adapt_ratio > 0.f && count > max_rows) {
        double e16 = 0., e_all = 0.;
        for (int i = 0; i < max_rows; ++i) e16 += std::exp(nodes[i].logp);
        e_all = e16;
        for (int i = max_rows; i < count; ++i) e_all += std::exp(nodes[i].logp);
        if (e_all <= double(wide_adapt_ratio) * e16) {
            count = max_rows;
            tree_nodes = max_rows - 1;
            if (out_clipped) *out_clipped = true;
        }
    }

    bool grafted[kVerifyTreeMaxRows]{};
    if (graft_toks && graft_len >= 2) {
        const auto child_of = [&](int u, int32_t token) {
            for (int i = 1; i < count; ++i)
                if (nodes[i].parent == u && nodes[i].token == token) return i;
            return -1;
        };
        // The nodes the graft hangs from must stay too. Its last one may be a leaf.
        bool keep[kVerifyTreeMaxRows]{true};
        int u = 0, g = 0;
        while (g < graft_len && nodes[u].depth < n_draft) {
            const int child = child_of(u, graft_toks[g]);
            if (child < 0) break;
            keep[u = child] = true;
            ++g;
        }
        constexpr int most = 6;
        for (int left = std::min({graft_len - g, n_draft - nodes[u].depth, most}); left > 0; --left, ++g) {
            const int32_t token = graft_toks[g];
            if (token < 0 || token >= vocab) break;
            int at = -1;
            if (count <= tree_nodes) {
                at = count++;
            } else {
                bool has_child[kVerifyTreeMaxRows]{};
                for (int i = 1; i < count; ++i) has_child[nodes[i].parent] = true;
                for (int i = 1; i < count; ++i)
                    if (!has_child[i] && !keep[i] && (at < 0 || nodes[i].logp <= nodes[at].logp)) at = i;
                if (at < 0 || std::exp(nodes[at].logp) >= 0.05) break;
            }
            // In place: a leaf is nobody's parent, so every other index stays right. But `at` may now be below its parent's index.
            nodes[at] = {u, nodes[u].depth + 1, 0, token, -100.};
            keep[at] = grafted[at] = true;
            u = at;
        }
    }

    DdTreePlan plan;
    plan.tokens[0] = anchor;
    // Siblings entered the frontier together. Selection order among them is
    // therefore already descending cumulative log probability, then slot.
    // A graft comes behind its siblings, which keeps the likely path in front, and has any index.
    auto visit = [&](auto&& self, int u, int row) -> void {
        for (const bool graft : {false, true})
            for (int i = 1; i < count; ++i) {
                if (nodes[i].parent != u || grafted[i] != graft) continue;
                const int child = plan.n++;
                plan.parent[child] = int8_t(row);
                plan.tokens[child] = nodes[i].token;
                self(self, i, child);
            }
    };
    visit(visit, 0, 0);
    finalize_tree_plan(plan);
    return plan;
}

inline int accept_ddtree(const DdTreePlan& plan, const int32_t* predictions, const std::vector<int32_t>* stops,
                         int32_t out_emitted[kVerifyTreeMaxRows], int out_path_rows[kVerifyTreeMaxRows]) {
    int cur = 0, keep = 0;
    out_path_rows[0] = 0;
    for (;;) {
        const int32_t want = predictions[cur];
        out_emitted[keep] = want;
        if (stops && std::find(stops->begin(), stops->end(), want) != stops->end()) break;
        int child = cur + 1;
        while (child < plan.n && (plan.parent[child] != cur || plan.tokens[child] != want)) ++child;
        if (child == plan.n) break;
        out_path_rows[++keep] = child;
        cur = child;
    }
    return keep;
}

inline bool is_identity_prefix(const int* rows, int count) {
    for (int i = 0; i < count; ++i) if (rows[i] != i) return false;
    return true;
}

// The target's two-plane scratch is sized for the FFN, not the five-tap FC.
inline constexpr bool bf16x2_fits(int k, int max_k) {
    return k > 0 && k <= max_k;
}

inline bool ddtree_enabled(int mode, const char* env) {
    std::string value(env ? env : "");
    for (char& c : value) c = char(std::tolower(static_cast<unsigned char>(c)));
    if (value.empty() || value == "auto") return mode != 0;
    if (value == "1" || value == "true" || value == "on" || value == "yes") return true;
    if (value == "0" || value == "false" || value == "off" || value == "no") return false;
    throw std::invalid_argument("Muse: B70_MUSE_DDTREE must be auto, 1/0, true/false, on/off or yes/no");
}

inline float parse_ddtree_float(const char* s, float fallback, const char* error) {
    if (!s || !*s) return fallback;
    char* end = nullptr;
    errno = 0;
    const float value = std::strtof(s, &end);
    if (std::isspace(static_cast<unsigned char>(*s)) || *end || !std::isfinite(value) || (errno && value == 0.f))
        throw std::invalid_argument(error);
    return value;
}

inline float parse_ddtree_cut(const char* s) {
    constexpr const char* error = "Muse: B70_MUSE_DDTREE_CUT must be in [0,1]";
    const float cut = parse_ddtree_float(s, 0.02f, error);
    if (cut < 0.f || cut > 1.f) throw std::invalid_argument(error);
    return cut;
}

inline float parse_ddtree_temp(const char* s) {
    constexpr const char* error = "Muse: B70_MUSE_DDTREE_TEMP must be positive and finite";
    const float temp = parse_ddtree_float(s, 1.f, error);
    if (temp <= 0.f) throw std::invalid_argument(error);
    return temp;
}

// B70_MUSE_WIDE_TREE: the rows of a verification tree. 0 or unset: off, 1: 32, or 25 .. 32. 17 .. 24 rows would leave an empty tile of
// eight in every int8 kernel.
inline int parse_wide_tree(const char* s) {
    if (!s || !*s) return 0;
    char* end = nullptr;
    const long v = std::strtol(s, &end, 10);
    if (*s < '0' || *s > '9' || (*s == '0' && s[1] != '\0') || *end || (v != 0 && v != 1 && (v < 25 || v > kVerifyTreeMaxRows)))
        throw std::invalid_argument("Muse: B70_MUSE_WIDE_TREE must be 0, 1 or 25..32");
    return v == 1 ? kVerifyTreeMaxRows : int(v);
}

// B70_MUSE_WIDE_ADAPT_RATIO: default 1.12, clamped to [1.0, 4.0]. Rejects leading whitespace, trailing text,
// range errors (incl. subnormals), non-finite, and non-positive values with a warning and fallback to 1.12.
inline float parse_wide_adapt_ratio(const char* s) {
    constexpr float kDefault = 1.12f;
    if (!s || !*s) return kDefault;
    char* end = nullptr;
    errno = 0;
    const float v = std::strtof(s, &end);
    if (std::isspace(static_cast<unsigned char>(*s)) || end == s || *end || errno == ERANGE ||
        !std::isfinite(v) || v <= 0.f) {
        std::fprintf(stderr, "[Muse] ignoring invalid B70_MUSE_WIDE_ADAPT_RATIO='%s', using %.2f\n", s, double(kDefault));
        return kDefault;
    }
    return std::min(4.0f, std::max(1.0f, v));
}

// B70_MUSE_DF2_HEAD_SHORTLIST: the first rows of the head that the drafter scores. Unset or auto: 49152. 0: all of them. Whole blocks of 64.
inline int parse_df2_shortlist(const char* s) {
    std::string value(s ? s : "");
    for (char& c : value) c = char(std::tolower(static_cast<unsigned char>(c)));
    if (value.empty() || value == "auto") return 49152;
    if (value == "0" || value == "off" || value == "false" || value == "no") return 0;
    char* end = nullptr;
    errno = 0;
    const long v = std::strtol(value.c_str(), &end, 10);
    if (value[0] < '0' || value[0] > '9' || *end || errno || v < 16384 || v > vocab)
        throw std::invalid_argument("Muse: B70_MUSE_DF2_HEAD_SHORTLIST must be auto, 0/off or 16384..202048");
    return int(v / 64 * 64);
}

// Wave-2AP Track B: shared-seed Gumbel DFlash-2 drafting (proposal-only; target verification is unchanged).
//
// Verified abs_pos alignment (muse_glimmer_graph.hpp forward()/sample tail around lines 5098 and 5120-5124):
//   * pos_ is the sequence position where tokens[0] is written (commit() advances pos_ by n AFTER forward()).
//   * In decode_step_mtp, cur (the anchor token) sits at sequence position pos_ (prompt of P tokens commits
//     indices 0..P-1 and leaves pos_ = P; prefill sampled cur at conditioning abs_pos = P - 1 = pos_ - 1).
//     Verify feeds inputs = [cur, draft_0, ..., draft_{n-1}] with tokens[m] at sequence position pos_ + m,
//     so draft slot s (0 .. proposals-1, inputs[s+1]) is at sequence position pos_ + 1 + s and is predicted
//     by target conditioning row m = s (non-tree) or by its parent row m with tree->depth[m] == s (tree).
//   * Target verify samples row m with positions[m] = pos_ + m (non-tree) or positions[m] = pos_ + depth
//     (tree, muse_glimmer_graph.hpp ~5155). For draft slot s that conditioning row has m/depth = s, so target
//     Gumbel noise uses abs_pos = pos_ + s (conditioning token position, never the predicted index pos_ + s + 1).
//   * Therefore draft slot s MUST use abs_pos = base_pos + s with base_pos = uint64_t(pos) == uint64_t(pos_)
//     (position of anchor cur). Slot s's noise is sampler::philox_gumbel(seed, base_pos + s, id).
//
// `inv_temp` is 1 / target temperature (used as (L - gmax) * inv_temp, matching sampler::gumbel_score).
// `tree_temp` is the temperature passed to build_ddtree_from_lattice when `active` (default 1.0 because
// LatticeGumbelKernel's scores are already temperature-scaled Gumbel log-scores z).
struct Df2GumbelParams {
    bool active = false;
    float inv_temp = 1.f, top_p = 1.f, min_p = 0.f;
    int top_k = 0;
    uint64_t seed = 0;
    uint64_t base_pos = 0;
    int pool_k = 64;
    float tree_temp = 1.f;
};

// Active iff enabled && temp > 0 && !greedy && !has_rep_penalty && n_banned == 0 (plus finite temp/inv_temp).
// When inactive, callers run the unchanged non-Gumbel code paths (bitwise-identical proposals).
inline Df2GumbelParams make_df2_gumbel_params(bool enabled, float temp, float top_p, int top_k,
                                             float min_p, uint64_t seed, uint64_t base_pos,
                                             bool greedy, bool has_rep_penalty, int n_banned,
                                             int pool_k = 64, float tree_temp = 1.f) {
    Df2GumbelParams g{};
    const bool temp_ok = std::isfinite(temp) && temp > 0.f;
    const float inv_temp = temp_ok ? 1.f / temp : 1.f;
    const bool top_p_ok = std::isfinite(top_p) && top_p > 0.f && top_p <= 1.f;
    const bool min_p_ok = std::isfinite(min_p) && min_p >= 0.f && min_p < 1.f;
    g.active = enabled && temp_ok && std::isfinite(inv_temp) && top_p_ok && min_p_ok &&
               !greedy && !has_rep_penalty && n_banned == 0;
    g.inv_temp = std::isfinite(inv_temp) ? inv_temp : 1.f;
    g.top_p = top_p_ok ? top_p : 1.f;
    g.min_p = min_p_ok ? min_p : 0.f;
    g.top_k = top_k;
    g.seed = seed;
    g.base_pos = base_pos;
    g.pool_k = pool_k;
    g.tree_temp = (std::isfinite(tree_temp) && tree_temp > 0.f) ? tree_temp : 1.f;
    return g;
}

// Widened unary pool width K_pool for the full-logits selector: clamp(top_k > 0 ? top_k : pool_k, 16, 64).
inline int df2_gumbel_pool_width(const Df2GumbelParams& g) noexcept {
    return std::clamp(g.top_k > 0 ? g.top_k : g.pool_k, 16, 64);
}

// Shared abs_pos formula for draft slot s (0 .. proposals-1): base_pos + s (= pos_ + s).
inline uint64_t df2_gumbel_slot_abs_pos(const Df2GumbelParams& g, int slot) noexcept {
    return g.base_pos + uint64_t(slot);
}

// Env value parsers (pure const char* in/out; callers in muse_glimmer_graph.hpp supply std::getenv).
inline bool parse_df2_gumbel_enabled(const char* v) {
    if (!v || !*v) return true;
    std::string s(v);
    for (char& c : s) c = char(std::tolower(static_cast<unsigned char>(c)));
    return s == "1" || s == "true" || s == "on" || s == "yes";
}

inline int parse_df2_gumbel_pool(const char* v) {
    if (!v || !*v || std::isspace(static_cast<unsigned char>(*v))) return 64;
    char* end = nullptr;
    errno = 0;
    const long n = std::strtol(v, &end, 10);
    if (end == v || *end != '\0' || errno == ERANGE || n <= 0) return 64;
    if (n < 16) return 16;
    if (n > 64) return 64;
    return int(n);
}

inline float parse_df2_gumbel_temp(const char* v) {
    constexpr float kDefault = 1.0f;
    if (!v || !*v || std::isspace(static_cast<unsigned char>(*v))) return kDefault;
    char* end = nullptr;
    errno = 0;
    const float t = std::strtof(v, &end);
    if (end == v || *end != '\0' || errno == ERANGE || !std::isfinite(t) || t <= 0.f) return kDefault;
    return t;
}

// Host reference for pool truncation + shared-seed Gumbel selection (used by CPU tests; device kernels in
// muse_glimmer_dflash.hpp apply the identical rules with sampler::det_expf / mass_q / philox_gumbel).
// pool[0 .. n_pool) is ordered by (logit desc, id asc). Writes up to out_cap selected candidates carrying
// their RAW logit L into out and returns how many were written. kept_flags (if non-null, >= n_pool bytes)
// receives 1 for pool entries surviving top_k/top_p/min_p truncation BEFORE Gumbel noise, else 0.
// When !g.active, copies pool[0 .. min(n_pool, out_cap)) verbatim (identical raw greedy order).
// Self-contained fixed-point formulas mirror xe2_sampler.hpp (canon_logit / rel_weight / mass_q / top_p_target)
// without requiring SYCL or xe2_sampler.hpp in standalone host-only translation units.
template <class CandT, class ExpFn, class GumbelFn>
int df2_gumbel_select_pool(const CandT* pool, int n_pool, const Df2GumbelParams& g, uint64_t abs_pos,
                           CandT* out, int out_cap, ExpFn exp_fn, GumbelFn gumbel_fn,
                           uint8_t* kept_flags = nullptr) {
    if (!pool || !out || n_pool <= 0 || out_cap <= 0) return 0;
    if (!g.active) {
        const int n = std::min(n_pool, out_cap);
        for (int j = 0; j < n; ++j) out[j] = pool[j];
        return n;
    }
    constexpr float kMassScale = 1099511627776.0f;   // sampler::kMassScale = 2^40
    const auto canon_logit = [](float v) noexcept -> float {
        return std::isfinite(v) ? v + 0.0f : -std::numeric_limits<float>::infinity();
    };
    const auto mass_q = [](float e) noexcept -> uint64_t {
        return (e > 0.f && std::isfinite(e)) ? uint64_t(e * kMassScale) : 0ull;
    };

    float gmax = -std::numeric_limits<float>::infinity();
    for (int j = 0; j < n_pool; ++j) {
        const float L = canon_logit(pool[j].logit);
        if (std::isfinite(L) && L > gmax) gmax = L;
    }
    if (!std::isfinite(gmax)) return 0;

    std::vector<float> rel_w(size_t(n_pool), 0.f);
    std::vector<uint64_t> mq(size_t(n_pool), 0ull);
    uint64_t total_mass = 0;
    for (int j = 0; j < n_pool; ++j) {
        const float L = canon_logit(pool[j].logit);
        if (!std::isfinite(L)) continue;   // live underflowed logits stay eligible; only non-finite is dead
        const float e = exp_fn((L - gmax) * g.inv_temp);
        rel_w[size_t(j)] = e;
        mq[size_t(j)] = mass_q(e);
        total_mass += mq[size_t(j)];
    }
    const uint64_t tp_target = [&]() -> uint64_t {
        if (!(g.top_p < 1.f) || total_mass == 0) return ~0ull;
        const uint64_t t = uint64_t(double(total_mass) * double(g.top_p));
        return t == 0 ? 1ull : t;
    }();

    std::vector<uint8_t> keep(size_t(n_pool), 0);
    uint64_t before = 0;
    for (int j = 0; j < n_pool; ++j) {
        const float L = canon_logit(pool[j].logit);
        bool ok = std::isfinite(L);
        if (ok && g.top_k > 0 && j >= g.top_k) ok = false;
        if (ok && g.min_p > 0.f && !(rel_w[size_t(j)] >= g.min_p)) ok = false;
        if (ok && g.top_p < 1.f && total_mass > 0 && !(before < tp_target)) ok = false;
        if (ok) keep[size_t(j)] = 1;
        before += mq[size_t(j)];
        if (kept_flags) kept_flags[j] = keep[size_t(j)];
    }

    int written = 0;
    std::vector<uint8_t> used(size_t(n_pool), 0);
    while (written < out_cap) {
        int best = -1;
        float best_z = -std::numeric_limits<float>::infinity();
        for (int j = 0; j < n_pool; ++j) {
            if (!keep[size_t(j)] || used[size_t(j)]) continue;
            const float L = canon_logit(pool[j].logit);
            const float z = (L - gmax) * g.inv_temp + gumbel_fn(g.seed, abs_pos, pool[j].id);
            if (!std::isfinite(z)) continue;   // sampler::live_logit(z) gate on device
            if (best < 0 || z > best_z || (z == best_z && pool[j].id < pool[size_t(best)].id)) {
                best = j;
                best_z = z;
            }
        }
        if (best < 0) break;
        used[size_t(best)] = 1;
        out[written].logit = canon_logit(pool[size_t(best)].logit);   // raw L alongside for lattice refinement
        out[written].id = pool[size_t(best)].id;
        ++written;
    }
    return written;
}

inline int parse_ddtree_nodes(const char* s) {
    if (!s || !*s) return 0;
    constexpr const char* error = "Muse: B70_MUSE_DDTREE_NODES must be in [1,15]";
    const int nodes = parse_depth(s, error);
    if (nodes < 1 || nodes >= max_rows || *s) throw std::invalid_argument(error);
    return nodes;
}

// Wave-2AE Track B: pure-CPU adaptive step-K and prompt-lookup bypass policies.
// "=0" is an exact fallback of either. StepKCalib defaults OFF; the bypass is ON where it is unset since Wave-2AF.

inline bool parse_stepk_calib_env(const char* v) {
    if (!v || !*v) return false;
    std::string s(v);
    for (char& c : s) c = char(std::tolower(static_cast<unsigned char>(c)));
    return s == "1" || s == "true" || s == "on" || s == "yes";
}

// Wave-AK (#590): opt-in default-OFF full trained 16-row DFlash-2 forward geometry with shorter verify prefix.
// Zero-allocation noexcept parser shared by both production MuseGlimmerGraph and host CPU tests.
inline bool parse_df2_full_forward_env(const char* v) noexcept {
    if (!v || !*v) return false;
    auto ieq = [](const char* a, const char* b) noexcept {
        while (*a && *b) {
            if (std::tolower(static_cast<unsigned char>(*a)) != static_cast<unsigned char>(*b)) return false;
            ++a;
            ++b;
        }
        return *a == '\0' && *b == '\0';
    };
    return ieq(v, "1") || ieq(v, "true") || ieq(v, "on") || ieq(v, "yes");
}

struct DflashForwardGeometry {
    int verify_cap = 0;                // returned proposal prefix passed to target verifier (0 .. proposals)
    int forward_rows = 0;              // total rows [anchor + masks] run through DFlash-2 backbone (0 or verify_cap+1 .. max_rows)
    int unused_tail = 0;               // forward_rows - (verify_cap + 1) >= 0 (never verified/committed)
    bool full_forward_active = false;  // true iff forward_rows > verify_cap + 1
};

// Separate DFlash-2's forward block geometry (full trained 16 rows when full_forward=true, clamped safely by
// context, output budget, and draft scratch row capacity) from verify_cap (shorter returned prefix 3/5/7).
// When full_forward=false, forward_rows == verify_cap + 1 (100% identical to legacy behavior).
inline DflashForwardGeometry plan_dflash_forward_geometry(
    bool full_forward, int want_draft, int max_new, int remaining_ctx,
    int buf_max_rows = max_rows) noexcept {
    DflashForwardGeometry g{};
    const int row_limit = std::min({max_rows, buf_max_rows, max_new, remaining_ctx});
    if (want_draft <= 0 || row_limit < 2) return g;
    g.verify_cap = std::min({want_draft, row_limit - 1, proposals});
    g.forward_rows = full_forward ? row_limit : (g.verify_cap + 1);
    g.unused_tail = g.forward_rows - (g.verify_cap + 1);
    g.full_forward_active = g.unused_tail > 0;
    return g;
}

// Validate and clamp a caller-supplied forward_rows request for Assistant::propose / propose_tree.
// Returns 0 on invalid verify_cap/capacity; requested_forward_rows <= 0 defaults to verify_cap + 1.
inline int resolve_dflash_forward_rows(int verify_cap, int requested_forward_rows,
                                       int buf_max_rows = max_rows) noexcept {
    const int cap_rows = std::min(max_rows, buf_max_rows);
    if (verify_cap < 1 || verify_cap > proposals || cap_rows < verify_cap + 1) return 0;
    if (requested_forward_rows <= 0) return verify_cap + 1;
    return std::clamp(requested_forward_rows, verify_cap + 1, cap_rows);
}

// Truncate a full-block proposal array to strictly [0 .. verify_cap - 1]; tail rows >= verify_cap are never read or copied.
inline int truncate_dflash_proposals(const int32_t* full_proposals, int full_count,
                                     int verify_cap, int32_t* out_proposals) noexcept {
    if (!full_proposals || !out_proposals || full_count <= 0 || verify_cap <= 0) return 0;
    const int n = std::min({full_count, verify_cap, proposals});
    for (int i = 0; i < n; ++i) out_proposals[i] = full_proposals[i];
    return n;
}

// Unset or empty: on. Whatever is not one of the words below, "0", "off", "false" and "no" among them, is off.
inline bool parse_pl_bypass_env(const char* v) {
    if (!v || !*v) return true;
    std::string s(v);
    for (char& c : s) c = char(std::tolower(static_cast<unsigned char>(c)));
    return s == "auto" || s == "1" || s == "true" || s == "on" || s == "yes";
}

// Clamped positive integer helper (e.g. B70_MUSE_PL_ENTER / B70_MUSE_PL_STAY).
// Unset, malformed, non-positive or overflowing input returns def_val (clamped); out-of-range positives clamp.
inline int parse_pl_bypass_threshold(const char* v, int def_val, int min_val, int max_val) {
    min_val = std::max(1, min_val);
    if (max_val < min_val) max_val = min_val;
    def_val = std::clamp(def_val, min_val, max_val);
    if (!v || !*v || std::isspace(static_cast<unsigned char>(*v))) return def_val;
    char* end = nullptr;
    errno = 0;
    const long n = std::strtol(v, &end, 10);
    if (end == v || *end != '\0' || errno == ERANGE || n <= 0) return def_val;
    if (n > long(max_val)) return max_val;
    if (n < long(min_val)) return min_val;
    return int(n);
}

// Batch 2 #1: online-calibrated step-K chooser over DraftCalib-style kMaxK x kBins acceptance table.
struct StepKCalib {
    static constexpr int kMaxK = 15, kBins = 9;
    static constexpr int kGears[3] = {3, 7, 15};

    float p_acc[kMaxK][kBins]{};
    float cost_ms[kMaxK + 1]{};
    int cost_n[kMaxK + 1]{};
    float ema_rate = 0.45f;
    int cur_k = 7;
    int switches = 0;
    int gear_steps[3]{};

    static float prior_p(int j, int b) {
        return (0.80f - 0.038f * float(j)) * (0.55f + 0.055f * float(b));
    }
    static float prior_cost(int k) {
        const float kk = float(std::max(1, k));
        return kk <= 7.f ? (2.0f + 0.22f * kk) : (3.54f + 0.32f * (kk - 7.f));
    }
    static int gear_index(int k) {
        return k <= 5 ? 0 : (k <= 11 ? 1 : 2);
    }

    StepKCalib() { reset_all(); }

    void reset_all() {
        for (int j = 0; j < kMaxK; ++j)
            for (int b = 0; b < kBins; ++b) p_acc[j][b] = prior_p(j, b);
        for (int k = 0; k <= kMaxK; ++k) {
            cost_ms[k] = prior_cost(k);
            cost_n[k] = 0;
        }
        ema_rate = 0.45f;
        cur_k = 7;
        switches = 0;
        for (int& s : gear_steps) s = 0;
    }

    // New chat/session: keep hardware cost model and learned table, forget rate mix and hysteresis state.
    void reset_session() {
        ema_rate = 0.45f;
        cur_k = 7;
        switches = 0;
        for (int& s : gear_steps) s = 0;
    }

    int bin() const {
        if (!std::isfinite(ema_rate)) return 0;
        const float r = std::clamp(ema_rate, 0.f, 1.f);
        return std::min(int(r * kBins), kBins - 1);
    }

    float score_k(int k, int b) const {
        // p_acc[j][b] estimates conditional P(accept j | accepted 0..j-1), so expected kept length uses survival product.
        float acc = 1.0f, surv = 1.0f;
        for (int j = 0; j < k; ++j) {
            surv *= std::clamp(p_acc[j][b], 0.f, 1.f);
            acc += surv;
        }
        return acc / std::max(0.05f, cost_ms[k]);
    }

    int observe_and_pick(int n_draft, int keep, double draft_ms, double verify_ms, int lo, int hi,
                         bool discrete_gears = true) {
        lo = std::clamp(lo, 1, kMaxK);
        hi = std::clamp(hi, 1, kMaxK);
        if (lo > hi) lo = hi;

        if (n_draft >= 1 && n_draft <= kMaxK && keep >= 0) {
            const int b = bin();
            const int m = std::min(keep, n_draft);
            constexpr float alpha_p = 0.15f;
            for (int j = 0; j < m; ++j) p_acc[j][b] += alpha_p * (1.0f - p_acc[j][b]);
            if (keep < n_draft) p_acc[keep][b] += alpha_p * (0.0f - p_acc[keep][b]);

            const float rate = std::clamp(float(keep) / float(n_draft), 0.f, 1.f);
            ema_rate += 0.1f * (rate - ema_rate);
            ema_rate = std::clamp(ema_rate, 0.f, 1.f);

            if (std::isfinite(draft_ms) && std::isfinite(verify_ms) && draft_ms >= 0.0 && verify_ms >= 0.0) {
                const double raw_total = draft_ms + verify_ms;
                if (std::isfinite(raw_total) && raw_total > 0.05) {
                    const float total = float(std::min(raw_total, 1.0e6));
                    float& c = cost_ms[n_draft];
                    int& cn = cost_n[n_draft];
                    if (cn == 0) c = total;
                    else if (cn < 3) c = (c * float(cn) + total) / float(cn + 1);
                    else c = 0.8f * c + 0.2f * total;
                    if (cn < std::numeric_limits<int>::max()) ++cn;

                    // Same hardware tile band (1..7 vs 8..15): propagate smoothed cost to unmeasured buckets.
                    // cost_n stays 0 so exploration still measures them directly.
                    const int band_lo = n_draft <= 7 ? 1 : 8;
                    const int band_hi = n_draft <= 7 ? 7 : kMaxK;
                    for (int k = band_lo; k <= band_hi; ++k) {
                        if (k != n_draft && cost_n[k] == 0)
                            cost_ms[k] = std::min(1.0e6f, c * (prior_cost(k) / prior_cost(n_draft)));
                    }
                }
            }
        }

        int cands[kMaxK];
        int n_cand = 0;
        if (discrete_gears) {
            for (int g : kGears)
                if (g >= lo && g <= hi) cands[n_cand++] = g;
        }
        if (n_cand == 0) {
            for (int k = lo; k <= hi; ++k) cands[n_cand++] = k;
        }

        const int b = bin();
        int chosen = cands[0];
        bool best_set = false;
        bool cur_in_cands = false;
        int unmeasured[kMaxK];
        int n_unm = 0;
        for (int i = 0; i < n_cand; ++i) {
            const int k = cands[i];
            if (k == cur_k) cur_in_cands = true;
            if (cost_n[k] == 0) unmeasured[n_unm++] = k;
            if (!best_set || score_k(k, b) > score_k(chosen, b)) {
                chosen = k;
                best_set = true;
            }
        }

        if (n_unm > 0) {
            // Exploration: measure an unmeasured allowed gear (prefer its prior score) before settling.
            chosen = unmeasured[0];
            for (int i = 1; i < n_unm; ++i)
                if (score_k(unmeasured[i], b) > score_k(chosen, b)) chosen = unmeasured[i];
        } else if (cur_in_cands) {
            // Hysteresis: only switch away from an allowed current gear on a >1.5% score win.
            if (!(score_k(chosen, b) > score_k(cur_k, b) * 1.015f)) chosen = cur_k;
        }

        if (chosen != cur_k && switches < std::numeric_limits<int>::max()) ++switches;
        int& gs = gear_steps[gear_index(chosen)];
        if (gs < std::numeric_limits<int>::max()) ++gs;
        cur_k = chosen;
        return chosen;
    }
};

struct WindowBypassHit {
    int src_pos = -1;
    int match_len = 0;
    int count = 0;
    int32_t tokens[15]{};
};

// Batch 1 #2: window-aware hysteresis prompt-lookup bypass strictly older than DFlash-2's 2048-token ring.
struct WindowBypassPolicy {
    static constexpr int kDefaultEnter = 8, kDefaultStay = 3, kMaxBypass = 15, kRingWindow = 2048,
                         kMaxHist = 131072, kSpecialLo = 200000, kSpecialHi = 200032;
    static constexpr int kHashSize = 1 << 18;
    static constexpr int kSlideChunk = kMaxHist / 4;
    static constexpr int kMaxMatchCap = 256;

    int enter_len = kDefaultEnter, stay_len = kDefaultStay, ring_window = kRingWindow, max_probe = 16;
    int bypass_steps = 0, bypass_guessed = 0, bypass_kept = 0;
    bool in_bypass_ = false;

    // Storage allocated lazily on first record()/rebuild(); zero heap allocation when disabled.
    std::vector<int32_t> hist_;
    int base_pos_ = 0;
    std::vector<int32_t> head_;
    std::vector<int32_t> prev_;

    void init() {
        if (head_.size() != size_t(kHashSize) || prev_.size() != size_t(kMaxHist)) {
            // Allocate both tables transactionally so a partial throw cannot leave head_ populated and prev_ empty.
            std::vector<int32_t> h(size_t(kHashSize), -1);
            std::vector<int32_t> p(size_t(kMaxHist), -1);
            head_.swap(h);
            prev_.swap(p);
        } else {
            std::fill(head_.begin(), head_.end(), -1);
            std::fill(prev_.begin(), prev_.end(), -1);
        }
    }

    void reset() {
        hist_.clear();
        base_pos_ = 0;
        if (!head_.empty()) std::fill(head_.begin(), head_.end(), -1);
        if (!prev_.empty()) std::fill(prev_.begin(), prev_.end(), -1);
        in_bypass_ = false;
        bypass_steps = 0;
        bypass_guessed = 0;
        bypass_kept = 0;
    }

    void rebuild(const int32_t* toks, size_t n) {
        reset();
        if (!toks || n == 0) return;
        init();
        size_t start = 0;
        if (n > size_t(kMaxHist)) {
            start = n - size_t(kMaxHist);
            base_pos_ = int(start);
        }
        hist_.assign(toks + start, toks + n);
        reindex_all();
    }

    void record(int32_t tok) {
        if (head_.size() != size_t(kHashSize) || prev_.size() != size_t(kMaxHist)) init();
        if (int(hist_.size()) >= kMaxHist) {
            std::memmove(hist_.data(), hist_.data() + kSlideChunk,
                         size_t(kMaxHist - kSlideChunk) * sizeof(int32_t));
            hist_.resize(size_t(kMaxHist - kSlideChunk));
            base_pos_ += kSlideChunk;
            reindex_all();
        }
        hist_.push_back(tok);
        const int i = int(hist_.size()) - 1;
        prev_[i] = -1;
        if (i >= 2) insert_3gram(i);
    }

    static bool is_boilerplate(const int32_t* seq, int len, int vocab_size) {
        if (!seq || len <= 0) return true;
        int32_t local_tok[64]{};
        int local_cnt[64]{};
        std::vector<int32_t> heap_tok, heap_cnt;
        int32_t* toks = local_tok;
        int* cnts = local_cnt;
        if (len > 64) {
            heap_tok.resize(size_t(len));
            heap_cnt.assign(size_t(len), 0);
            toks = heap_tok.data();
            cnts = heap_cnt.data();
        }
        int distinct = 0, max_cnt = 0, specials = 0;
        for (int i = 0; i < len; ++i) {
            const int32_t t = seq[i];
            if (t < 0 || (vocab_size > 0 && t >= vocab_size)) return true;
            if (t >= kSpecialLo && t < kSpecialHi && ++specials >= 2) return true;
            int k = 0;
            while (k < distinct && toks[k] != t) ++k;
            if (k == distinct) {
                toks[distinct] = t;
                cnts[distinct] = 1;
                ++distinct;
            } else {
                ++cnts[k];
            }
            if (cnts[k] > max_cnt) max_cnt = cnts[k];
        }
        if (distinct < 3) return true;
        return max_cnt > len / 2;
    }

    bool probe(int cur_pos, int32_t cur_tok, int max_k, int vocab_size, WindowBypassHit& out) {
        if (!token_ok(cur_tok, vocab_size)) {
            in_bypass_ = false;
            return false;
        }
        const int n = int(hist_.size());
        if (n < 2 || head_.empty() || max_k <= 0 || max_probe <= 0) {
            in_bypass_ = false;
            return false;
        }
        const int limit = cur_pos - ring_window;
        const int h = hash3(hist_[n - 2], hist_[n - 1], cur_tok);
        int best_src = -1, best_idx = -1, best_match = 0;
        int seen = 0;
        for (int cand = head_[h]; cand >= 0 && seen < max_probe; cand = prev_[cand], ++seen) {
            const int src_pos = base_pos_ + cand;
            // Skip in-window matches (within DFlash-2's ring); note `seen` bounds total chain probes.
            if (src_pos >= limit) continue;
            if (cand < 2 || hist_[cand] != cur_tok || hist_[cand - 1] != hist_[n - 1] ||
                hist_[cand - 2] != hist_[n - 2])
                continue;
            if (!(src_pos + 1 < cur_pos - 1)) continue;

            const int max_m = std::min({n + 1, cand + 1, kMaxMatchCap});
            int m = 3;
            while (m < max_m && hist_[n - m] == hist_[cand - m]) ++m;

            if (m > best_match) {
                best_match = m;
                best_src = src_pos;
                best_idx = cand;
            }
        }

        bool ok = false;
        if (best_src >= 0) {
            if (!in_bypass_) {
                if (best_match >= enter_len) {
                    int32_t suffix[32]{};
                    const int L = std::min({best_match, 32, n + 1});
                    suffix[L - 1] = cur_tok;
                    for (int j = 0; j < L - 1; ++j) suffix[j] = hist_[n - L + 1 + j];
                    ok = !is_boilerplate(suffix, L, vocab_size);
                }
            } else {
                // Staying in bypass: still require in-vocab / non-negative matched context tokens.
                ok = best_match >= stay_len;
                for (int j = 1; ok && j < best_match; ++j)
                    ok = token_ok(hist_[n - j], vocab_size);
            }
        }

        if (!ok) {
            in_bypass_ = false;
            return false;
        }

        out = WindowBypassHit{};
        out.src_pos = best_src;
        out.match_len = best_match;
        int cap_k = std::min({max_k, kMaxBypass, cur_pos - (best_src + 1), n - (best_idx + 1)});
        for (int k = 0; k < cap_k; ++k) {
            const int32_t t = hist_[best_idx + 1 + k];
            if (!token_ok(t, vocab_size) || (t >= kSpecialLo && t < kSpecialHi)) break;
            out.tokens[out.count++] = t;
        }
        if (out.count < 1) {
            in_bypass_ = false;
            return false;
        }
        in_bypass_ = true;
        ++bypass_steps;
        bypass_guessed += out.count;
        return true;
    }

    void observe_accept(int keep) {
        bypass_kept += std::max(0, keep);
        if (keep < stay_len) in_bypass_ = false;
    }

private:
    static bool token_ok(int32_t t, int vocab_size) {
        return t >= 0 && (vocab_size <= 0 || t < vocab_size);
    }
    static int hash3(int32_t a, int32_t b, int32_t c) {
        uint32_t h = uint32_t(a) * 2654435761u ^ uint32_t(b) * 2246822519u ^ uint32_t(c) * 3266489917u;
        h ^= h >> 16;
        h *= 0x85ebca6bu;
        h ^= h >> 13;
        return int(h & uint32_t(kHashSize - 1));
    }
    void insert_3gram(int i) {
        const int h = hash3(hist_[i - 2], hist_[i - 1], hist_[i]);
        prev_[i] = head_[h];
        head_[h] = i;
    }
    void reindex_all() {
        std::fill(head_.begin(), head_.end(), -1);
        std::fill(prev_.begin(), prev_.end(), -1);
        for (int i = 2; i < int(hist_.size()); ++i) insert_3gram(i);
    }
};
} // namespace b70::muse::df2

namespace b70::muse::hc_plan {

struct RingSlicePlan {
    int row0 = 0;
    int rows = 0;
    int s0 = 0;
    int first = 0;
    int second = 0;
};

inline RingSlicePlan plan_swa_slice(int pos, int window, int cap) {
    if (pos < 0 || window <= 0 || cap < window)
        throw std::invalid_argument("Muse HC: invalid SWA ring slice parameters");
    RingSlicePlan p{};
    p.rows = std::min(pos, window);
    p.row0 = pos - p.rows;
    p.s0 = p.rows ? (p.row0 % cap) : 0;
    p.first = std::min(p.rows, cap - p.s0);
    p.second = p.rows - p.first;
    return p;
}

inline RingSlicePlan plan_df2_slice(int pos, int valid_from, int window, int ring) {
    if (pos < 0 || window <= 0 || ring <= 0 || (ring & (ring - 1)) != 0 || ring < window)
        throw std::invalid_argument("Muse HC: invalid DFlash-2 ring slice parameters");
    const int vf = std::clamp(valid_from, 0, pos);
    RingSlicePlan p{};
    p.row0 = std::max(vf, pos - window);
    p.rows = pos - p.row0;
    p.s0 = p.rows ? (p.row0 & (ring - 1)) : 0;
    p.first = std::min(p.rows, ring - p.s0);
    p.second = p.rows - p.first;
    return p;
}

inline size_t df2_snapshot_bytes(int df2_rows) noexcept {
    if (df2_rows <= 0) return 0;
    return size_t(muse::df2::layers) * 2u * size_t(df2_rows) * size_t(muse::df2::kv_dim) * sizeof(uint16_t);
}

} // namespace b70::muse::hc_plan
