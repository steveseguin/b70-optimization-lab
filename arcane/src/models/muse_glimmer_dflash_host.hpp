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

inline int parse_ddtree_nodes(const char* s) {
    if (!s || !*s) return 0;
    constexpr const char* error = "Muse: B70_MUSE_DDTREE_NODES must be in [1,15]";
    const int nodes = parse_depth(s, error);
    if (nodes < 1 || nodes >= max_rows || *s) throw std::invalid_argument(error);
    return nodes;
}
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
