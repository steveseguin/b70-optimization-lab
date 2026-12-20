#pragma once
// Geometry and admission for the publisher's Muse Glimmer 1.5 DFlash-2 GGUF.
// Kept independent of SYCL so the CLI and CPU tests can reject a mismatched
// assistant before allocating any model memory.
#include "gguf.hpp"
#include <algorithm>
#include <array>
#include <cerrno>
#include <cctype>
#include <cstddef>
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
inline constexpr int layers = 5, embd = 6656, ff = 19968, vocab = 202048;
inline constexpr int head_dim = 128, heads = 32, kv_heads = 8, q_dim = heads * head_dim, kv_dim = kv_heads * head_dim;
inline constexpr int block = 16, max_rows = 8, window = 2048, ring = 4096;
inline constexpr int proposals = max_rows - 1;
inline constexpr int conv_taps = 2, group_size = 16, groups = embd / group_size, dynamic = 2 * conv_taps * groups;
inline constexpr int rank = 256, topk = 16, mask = 201818, chunks = 32;
inline constexpr float theta = 500000.f, eps = 1e-5f;
// GGUF records the incoming residual at layer i, equivalent to the output of layer i-1.
inline constexpr std::array<int, 5> taps{2, 14, 26, 38, 50};
inline constexpr int features = embd * int(taps.size());
static_assert(embd % group_size == 0 && ring >= window + max_rows && (ring & (ring - 1)) == 0);

struct DdTreePlan {
    int n = 1;
    bool is_tree = false;
    int8_t parent[max_rows]{-1};
    int8_t depth[max_rows]{};
    uint8_t anc_mask[max_rows]{};
    uint8_t anc_row[max_rows][max_rows]{};
    int32_t tokens[max_rows]{};
};

inline void finalize_tree_plan(DdTreePlan& plan) {
    if (plan.n < 1 || plan.n > max_rows || plan.parent[0] != -1)
        throw std::logic_error("Muse DDTree: invalid size or root");
    plan.is_tree = false;
    plan.depth[0] = 0;
    plan.anc_mask[0] = 1;
    plan.anc_row[0][0] = 0;
    for (int i = 1; i < plan.n; ++i) {
        const int p = plan.parent[i];
        // DFS can only extend the previous row or backtrack to one of its ancestors.
        if (p < 0 || p >= i || !(plan.anc_mask[i - 1] & (1u << p)))
            throw std::logic_error("Muse DDTree: invalid DFS parent");
        plan.is_tree |= p != i - 1;
        plan.depth[i] = plan.depth[p] + 1;
        plan.anc_mask[i] = plan.anc_mask[p] | (1u << i);
        std::copy_n(plan.anc_row[p], plan.depth[i], plan.anc_row[i]);
        plan.anc_row[i][plan.depth[i]] = uint8_t(i);
    }
}

inline DdTreePlan build_ddtree_from_lattice(int32_t anchor, int n_draft, const int32_t* cand_ids,
                                            const float* scores, int tree_nodes, float tree_temp = 1.f,
                                            float tree_cut = 0.02f) {
    if (!cand_ids || !scores || n_draft < 1 || n_draft > proposals || tree_nodes < 1 || tree_nodes > proposals ||
        !(tree_temp > 0.f && std::isfinite(tree_temp)) || !(tree_cut >= 0.f && tree_cut <= 1.f))
        throw std::invalid_argument("Muse DDTree: invalid lattice parameters");

    // Expansion indices are stable until the final DFS. Each parent contributes
    // at most topk edges and we expand at most tree_nodes parents.
    struct Node {
        int parent, depth, slot;
        int32_t token;
        double logp;
    };
    Node nodes[max_rows], frontier[proposals * topk];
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

    DdTreePlan plan;
    plan.tokens[0] = anchor;
    // Siblings entered the frontier together. Selection order among them is
    // therefore already descending cumulative log probability, then slot.
    auto visit = [&](auto&& self, int u, int row) -> void {
        for (int i = u + 1; i < count; ++i) {
            if (nodes[i].parent != u) continue;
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
                         int32_t out_emitted[max_rows], int out_path_rows[max_rows]) {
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

struct SpecPolicy {
    int start = 0, lo = 0, hi = 0;
    bool adaptive = false;
};

inline int parse_depth(const char*& text, const char* error) {
    if (!text || *text < '0' || *text > '9') throw std::invalid_argument(error);
    errno = 0;
    char* end = nullptr;
    const long k = std::strtol(text, &end, 10);
    if (errno != 0 || end == text || k < 1 || k >= max_rows) throw std::invalid_argument(error);
    text = end;
    return int(k);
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

inline int parse_ddtree_nodes(const char* s) {
    if (!s || !*s) return 0;
    constexpr const char* error = "Muse: B70_MUSE_DDTREE_NODES must be in [1,7]";
    const int nodes = parse_depth(s, error);
    if (*s) throw std::invalid_argument(error);
    return nodes;
}

inline SpecPolicy parse_bal_spec(const char* text) {
    if (!text || !*text) return {6, 3, 7, true};
    constexpr const char* error = "Muse: B70_MUSE_BAL_SPEC must be K or START,LO,HI with 1 <= LO <= START <= HI <= 7";
    const int start = parse_depth(text, error);
    if (!*text) return {start, start, start, false};
    if (*text++ != ',') throw std::invalid_argument(error);
    const int lo = parse_depth(text, error);
    if (*text++ != ',') throw std::invalid_argument(error);
    const int hi = parse_depth(text, error);
    if (*text || lo > start || start > hi) throw std::invalid_argument(error);
    return {start, lo, hi, lo < hi};
}

// mode follows QualityMode (0 Lossless, 1 Balanced, 2 Speed).
inline SpecPolicy resolve_spec_policy(int mode, bool has_assistant, bool spec_explicit, int explicit_k,
                                      const char* adapt_env, const char* bal_spec_env, bool bf16x2_on, bool xmx_on) {
    if (!has_assistant) return {};
    const int base = spec_explicit ? explicit_k : 3;
    if (adapt_env && *adapt_env) {
        constexpr const char* error = "Muse: B70_MUSE_DEPTH_ADAPT=LO,HI needs 1 <= LO <= --spec <= HI <= 7";
        const int lo = parse_depth(adapt_env, error);
        if (*adapt_env++ != ',') throw std::invalid_argument(error);
        const int hi = parse_depth(adapt_env, error);
        if (*adapt_env || lo > base || base > hi) throw std::invalid_argument(error);
        return {base, lo, hi, lo < hi};
    }
    if (spec_explicit || mode == 0 || !bf16x2_on || !xmx_on) {
        if (base < 1 || base >= max_rows)
            throw std::invalid_argument("Muse: --spec 1..7 requires the DFlash-2 companion");
        return {base, base, base, false};
    }
    return parse_bal_spec(bal_spec_env);
}

inline size_t validate(const GGUFFile& gg) {
    const auto fail = [](const std::string& key) {
        throw std::invalid_argument("Muse DFlash-2: incompatible " + key);
    };
    if (auto it = gg.meta_s.find("general.architecture"); it == gg.meta_s.end() || it->second != "dflash")
        fail("architecture");
    auto integer = [&](const std::string& key, int64_t want) {
        const auto it = gg.meta_i.find(key);
        if (it == gg.meta_i.end() || it->second != want) fail(key);
    };
    auto real = [&](const std::string& key, float want) {
        const auto it = gg.meta_f.find(key);
        if (it == gg.meta_f.end() || float(it->second) != want) fail(key);
    };
    integer("dflash.block_count", layers);
    integer("dflash.block_size", block);
    integer("dflash.context_length", 1048576);
    integer("dflash.embedding_length", embd);
    integer("dflash.feed_forward_length", ff);
    integer("dflash.attention.head_count", heads);
    integer("dflash.attention.head_count_kv", kv_heads);
    integer("dflash.attention.key_length", head_dim);
    integer("dflash.attention.value_length", head_dim);
    integer("dflash.attention.sliding_window", window);
    integer("dflash.attention.causal", 0);
    integer("dflash.conv_kernel_size", conv_taps);
    integer("dflash.conv_group_size", group_size);
    integer("dflash.selector_rank", rank);
    integer("dflash.selector_top_k", topk);
    integer("tokenizer.ggml.mask_token_id", mask);
    integer("tokenizer.ggml.eos_token_id", 200001);
    integer("tokenizer.ggml.eot_token_id", 200008);
    real("dflash.rope.freq_base", theta);
    real("dflash.attention.layer_norm_rms_epsilon", eps);
    // This assistant shares the raw target embedding and output tables. Its
    // selector has no target logit scale or softcap.
    for (const char* k : {"dflash.logit_scale", "dflash.final_logit_softcapping", "dflash.embedding_scale",
                          "dflash.attention.scale", "dflash.attention.value_scale", "dflash.rope.dimension_sections"})
        if (gg.meta_f.count(k) || gg.meta_i.count(k) || gg.meta_ia.count(k)) fail(k);
    if (gg.meta_i.count("dflash.rope.dimension_count")) integer("dflash.rope.dimension_count", head_dim);
    if (auto it = gg.meta_s.find("dflash.hidden_activation"); it != gg.meta_s.end() && it->second != "silu")
        fail(it->first);
    const auto indices = gg.meta_ia.find("dflash.target_layers");
    if (indices == gg.meta_ia.end() || indices->second != std::vector<int64_t>(taps.begin(), taps.end()))
        fail("target tap order");
    const auto pattern = gg.meta_ia.find("dflash.attention.sliding_window_pattern");
    if (pattern == gg.meta_ia.end() || pattern->second != std::vector<int64_t>(layers, 1))
        fail("sliding window pattern");

    size_t total = 0, count = 0;
    auto tensor = [&](const std::string& key, uint32_t type, std::initializer_list<uint64_t> dims) {
        const auto& t = gg.require(key);
        if (t.type != type || t.n_dims != dims.size() || !std::equal(dims.begin(), dims.end(), t.ne))
            fail(key);
        size_t bytes = ggml_row_bytes(type, t.ne[0]);
        for (uint32_t d = 1; d < t.n_dims; ++d) bytes *= t.ne[d];
        if (t.nbytes != bytes) fail(key);
        total += bytes;
        ++count;
    };
    tensor("fc.weight", GGML_Q4_K, {features, embd});
    tensor("enc.output_norm.weight", GGML_F32, {embd});
    tensor("output_norm.weight", GGML_F32, {embd});
    tensor("selector_hidden.weight", GGML_BF16, {embd, rank});
    tensor("selector_predecessor.weight", GGML_BF16, {rank, vocab});
    tensor("selector_successor.weight", GGML_BF16, {rank, vocab});
    for (int il = 0; il < layers; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        for (const char* sub : {"attn", "ffn"}) {
            tensor(p + sub + "_norm.weight", GGML_F32, {embd});
            tensor(p + sub + "_conv_base", GGML_F32, {embd, conv_taps, 2});
            tensor(p + sub + "_conv_proj.weight", GGML_BF16, {embd, dynamic});
        }
        for (const char* proj : {"q", "k"}) tensor(p + "attn_" + proj + "_norm.weight", GGML_F32, {head_dim});
        tensor(p + "attn_q.weight", GGML_Q4_K, {embd, q_dim});
        tensor(p + "attn_k.weight", GGML_Q4_K, {embd, kv_dim});
        tensor(p + "attn_v.weight", GGML_Q4_K, {embd, kv_dim});
        tensor(p + "attn_output.weight", GGML_Q4_K, {q_dim, embd});
        tensor(p + "ffn_gate.weight", GGML_Q4_K, {embd, ff});
        tensor(p + "ffn_up.weight", GGML_Q4_K, {embd, ff});
        tensor(p + "ffn_down.weight", GGML_Q4_K, {ff, embd});
    }
    if (gg.tensors.size() != count) fail("tensor set");
    return total;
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
