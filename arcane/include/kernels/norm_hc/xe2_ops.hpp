#pragma once
// shared/xe2_ops.hpp — Shared Xe2 SYCL Norms, RoPE, KV Attention (Single + Wide B<=32 + SWA + HD<=512),
// Activations (SwiGLU / GeGLU / Softcap), Qwen 3.5 Gated DeltaNet, & Deterministic MoE Routing.
//
// Host-safe subset under -DB70_SHARED_HOST_ONLY exposes moe_route_cpu_ref() for CPU CI verification.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "adaptive_mtp_config.hpp"
#include "dispatch_m.hpp"

#ifndef B70_SHARED_HOST_ONLY
  #include "device.hpp"
  #include "kernel_plan_config.hpp"
  #include "xe2_fa2_esimd.hpp"
  #include "xe2_gdn_xmx.hpp"
  #include "xe2_gqa_fa_xmx_ext.hpp"
  #include "xe2_gqa_splitk.hpp"
  #include "xe2_qsa_score_fast.hpp"
  #include "xe2_qsa_sparse_fast.hpp"
  #include <sycl/sycl.hpp>
  #include <sycl/ext/intel/esimd.hpp>
  #include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#endif

namespace b70 {

// -----------------------------------------------------------------------------
// Host-Testable Deterministic IEEE MoE Router Reference (matches GPU kernel bit-for-bit!)
// Tie-break contract (matches inkling2/src/moe_route_opt.hpp):
//   larger score first; ties broken by lower expert index.
// -----------------------------------------------------------------------------
inline void moe_route_cpu_ref(
    const float* logits,          // [n_experts]
    int n_experts,
    int top_k,
    bool use_sigmoid,             // false = softmax (Gemma 4, Qwen 3/3.5/3.6 MoE), true = sigmoid
    bool norm_topk,               // renormalize top-k weights to sum to 1.0
    const float* per_expert_scale,// optional [n_experts] post-multiplier (Gemma 4 ffn_down_exps.scale)
    int32_t* out_ids,             // [top_k]
    float* out_wts                // [top_k]
) {
    std::vector<float> probs(n_experts, 0.0f);
    if (use_sigmoid) {
        for (int e = 0; e < n_experts; ++e) probs[e] = 1.0f / (1.0f + std::exp(-logits[e]));
    } else {
        float mx = -1e38f;
        for (int e = 0; e < n_experts; ++e) if (logits[e] > mx) mx = logits[e];
        float sum = 0.0f;
        for (int e = 0; e < n_experts; ++e) {
            probs[e] = std::exp(logits[e] - mx);
            sum += probs[e];
        }
        float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
        for (int e = 0; e < n_experts; ++e) probs[e] *= inv;
    }

    std::vector<float> rem = probs;
    float wsum = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        float best_v = -1e38f;
        int best_e = 0;
        for (int e = 0; e < n_experts; ++e) {
            if (rem[e] > best_v) { best_v = rem[e]; best_e = e; }
        }
        out_ids[k] = best_e;
        out_wts[k] = probs[best_e];
        wsum += probs[best_e];
        rem[best_e] = -1e38f;
    }
    if (norm_topk) {
        float inv = 1.0f / (wsum + 1e-20f);
        for (int k = 0; k < top_k; ++k) out_wts[k] *= inv;
    }
    if (per_expert_scale) {
        for (int k = 0; k < top_k; ++k) out_wts[k] *= per_expert_scale[out_ids[k]];
    }
}

// -----------------------------------------------------------------------------
// Qwen4 (qwen4exp) Host-Safe Helpers & CPU References (shared by Qwen4Graph & CPU unit tests!)
// Exact match to llama.cpp/src/models/qwen4exp.cpp!
// -----------------------------------------------------------------------------

// Token ID bounds validation (throws std::out_of_range on invalid token IDs)
inline void validate_token_ids(const int32_t* tokens, int count, int vocab_size) {
    if (vocab_size <= 0) {
        throw std::out_of_range("Invalid vocab_size " + std::to_string(vocab_size));
    }
    if (count > 0 && !tokens) {
        throw std::invalid_argument("Null token buffer");
    }
    for (int i = 0; i < count; ++i) {
        if (tokens[i] < 0 || tokens[i] >= vocab_size) {
            throw std::out_of_range(
                "Token ID " + std::to_string(tokens[i]) +
                " out of range [0, " + std::to_string(vocab_size) + ")"
            );
        }
    }
}

// Validate PLE n-gram metadata against per_layer_token_embd.weight geometry
inline void validate_ple_metadata(
    int ngram_size,
    int heads_per_ngram,
    int ple_n_heads,
    int ple_head_dim,
    uint64_t ple_tensor_ne0,
    int64_t ple_n_rows,
    const std::vector<uint64_t>& layer_multipliers,
    const std::vector<uint32_t>& head_offsets,
    const std::vector<uint32_t>& head_vocab_sizes
) {
    if (ngram_size < 2 || heads_per_ngram <= 0 || ple_n_heads != (ngram_size - 1) * heads_per_ngram) {
        throw std::runtime_error("Invalid PLE ngram_size / heads_per_ngram / ple_n_heads metadata");
    }
    if (static_cast<int>(layer_multipliers.size()) < ngram_size) {
        throw std::runtime_error("PLE layer_multipliers too short (need >= ngram_size)");
    }
    if (static_cast<int>(head_offsets.size()) < ple_n_heads ||
        static_cast<int>(head_vocab_sizes.size()) < ple_n_heads) {
        throw std::runtime_error("PLE head_offsets/head_vocab_sizes too short (need >= ple_n_heads)");
    }
    if (ple_head_dim <= 0 || static_cast<uint64_t>(ple_head_dim) != ple_tensor_ne0) {
        throw std::runtime_error("PLE head_dim mismatch with per_layer_token_embd.weight ne[0]");
    }
    if (ple_n_rows <= 0) {
        throw std::runtime_error("PLE table has zero rows");
    }
    for (int h = 0; h < ple_n_heads; ++h) {
        uint64_t vs = head_vocab_sizes[static_cast<size_t>(h)];
        uint64_t off = head_offsets[static_cast<size_t>(h)];
        if (vs == 0) {
            throw std::runtime_error("PLE head_vocab_sizes[" + std::to_string(h) + "] == 0");
        }
        if (off > static_cast<uint64_t>(ple_n_rows) || vs > static_cast<uint64_t>(ple_n_rows) - off) {
            throw std::runtime_error("PLE head " + std::to_string(h) + " range exceeds table rows");
        }
        if (off + vs - 1 > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
            throw std::runtime_error("PLE head " + std::to_string(h) + " row index overflows int32");
        }
    }
}

// Host-testable DeltaNet softplus reference (matches llama.cpp element_wise.cpp:182 even at a = -17)
inline float gdn_softplus_f32(float a) {
    return (a > 20.0f) ? a : std::log1p(std::exp(a));
}

// Host-testable Layer-40 MTP position-0 pairing descriptor (matches llama.cpp speculative.cpp:2036, 2155, 2278)
// For a trunk chunk at [pos0 .. pos0 + M - 1], Layer 40 receives ALL M tokens at positions [pos0 .. pos0 + M - 1]:
//   - index 0: (tokens[0], h = zeros if pos0 == 0 else h_trunk[pos0 - 1])
//   - index i >= 1: (tokens[i], h_trunk[pos0 + i - 1])
// Maintaining invariant mtp_pos == cur_pos == pos0 + M!
struct MtpPairEntry {
    int mtp_pos = 0;
    int32_t token = 0;
    int trunk_h_pos = -1; // -1 means zero hidden state (position 0), >= 0 means trunk hidden at that global pos
};

inline std::vector<MtpPairEntry> mtp_chunk_pairs(const int32_t* tokens, int pos0, int M) {
    std::vector<MtpPairEntry> out;
    out.reserve(static_cast<size_t>(M));
    for (int i = 0; i < M; ++i) {
        int p = pos0 + i;
        out.push_back(MtpPairEntry{ p, tokens[i], p - 1 });
    }
    return out;
}

// PLE n-gram hash row indices for tokens at global positions [pos0 .. pos0 + M - 1]
// history[0 .. pos0 + M - 1] contains the token sequence up through the current chunk.
// Exact match to qwen4exp.cpp:1344-1370 (EOS resets preceding window; EOS itself does not cut its own context).
inline void ple_compute_ngram_rows(
    const int32_t* history,
    int pos0,
    int M,
    int ngram_size,
    int heads_per_ngram,
    int eos_token_id,
    const uint64_t* layer_multipliers,
    const uint32_t* head_offsets,
    const uint32_t* head_vocab_sizes,
    int32_t* out_rows // [M * (ngram_size - 1) * heads_per_ngram]
) {
    const int n_heads = (ngram_size - 1) * heads_per_ngram;
    for (int h = 0; h < n_heads; ++h) {
        if (head_vocab_sizes[h] == 0) {
            throw std::runtime_error("PLE head_vocab_sizes[" + std::to_string(h) + "] == 0");
        }
    }
    std::vector<int64_t> ctx(static_cast<size_t>(ngram_size));
    for (int i = 0; i < M; ++i) {
        const int p = pos0 + i;
        ctx[0] = static_cast<int64_t>(history[p]);
        bool cut = false;
        for (int s = 1; s < ngram_size; ++s) {
            const int32_t t = (cut || p < s) ? -1 : history[p - s];
            cut = cut || (t < 0) || (t == eos_token_id);
            ctx[static_cast<size_t>(s)] = cut ? static_cast<int64_t>(eos_token_id) : static_cast<int64_t>(t);
        }
        for (int n = 2; n <= ngram_size; ++n) {
            uint64_t mixed = static_cast<uint64_t>(ctx[0]) * layer_multipliers[0];
            for (int j = 1; j < n; ++j) {
                mixed ^= static_cast<uint64_t>(ctx[static_cast<size_t>(j)]) * layer_multipliers[static_cast<size_t>(j)];
            }
            const int base = (n - 2) * heads_per_ngram;
            for (int g = 0; g < heads_per_ngram; ++g) {
                const int h_i = base + g;
                uint64_t row_u64 = (mixed % static_cast<uint64_t>(head_vocab_sizes[h_i])) +
                                   static_cast<uint64_t>(head_offsets[h_i]);
                out_rows[static_cast<size_t>(i) * n_heads + h_i] = static_cast<int32_t>(row_u64);
            }
        }
    }
}

// Wide-batch per-slot PLE n-gram hash row indices for B concurrent sequences at slots[b], pos_arr[b].
// When pos_arr[b] == 0, preceding history is empty (matches fresh sequence start without reading stale slot history).
// Exact bit-for-bit match to calling ple_compute_ngram_rows independently on each slot's sequence.
inline void ple_compute_ngram_rows_wide(
    const std::vector<std::vector<int32_t>>& slot_histories,
    const int32_t* tokens,
    const int32_t* slots,
    const int32_t* pos_arr,
    int B,
    int ngram_size,
    int heads_per_ngram,
    int eos_token_id,
    const uint64_t* layer_multipliers,
    const uint32_t* head_offsets,
    const uint32_t* head_vocab_sizes,
    int32_t* out_rows // [B * (ngram_size - 1) * heads_per_ngram]
) {
    const int n_heads = (ngram_size - 1) * heads_per_ngram;
    std::vector<int32_t> win(static_cast<size_t>(ngram_size));
    for (int b = 0; b < B; ++b) {
        const int s = slots[b];
        const int pos = pos_arr[b];
        if (s < 0 || static_cast<size_t>(s) >= slot_histories.size()) {
            throw std::out_of_range("PLE wide slot index out of range");
        }
        if (pos < 0) {
            throw std::out_of_range("PLE wide position negative");
        }
        const auto& hist = slot_histories[static_cast<size_t>(s)];
        const int pre_len = std::min(pos, ngram_size - 1);
        for (int i = 0; i < pre_len; ++i) {
            const size_t hp = static_cast<size_t>(pos - pre_len + i);
            win[static_cast<size_t>(i)] = (hp < hist.size()) ? hist[hp] : eos_token_id;
        }
        win[static_cast<size_t>(pre_len)] = tokens[b];
        ple_compute_ngram_rows(
            win.data(), pre_len, 1,
            ngram_size, heads_per_ngram, eos_token_id,
            layer_multipliers, head_offsets, head_vocab_sizes,
            out_rows + static_cast<size_t>(b) * n_heads
        );
    }
}

// Hyper-Connection mix CPU reference (matches qwen4exp.cpp:361-428)
inline void hc_mix_cpu_ref(
    const float* x,       // [hc, E]
    const float* w_norm,  // [hc, E]
    const float* w_down,  // [hc_lr, hc*E] row-major
    const float* w_up,    // [hc*E, hc_lr] row-major
    const float* w_inject,// [hc, hc*E] row-major (nullable)
    int hc, int E, int hc_lr, float eps,
    float* out_mixed,     // [E]
    float* out_inject     // [hc] (nullable)
) {
    const int hc_dim = hc * E;
    const float inv_hc = 1.0f / static_cast<float>(hc);
    std::vector<float> xn(static_cast<size_t>(hc_dim));
    for (int s = 0; s < hc; ++s) {
        double ss = 0.0;
        for (int e = 0; e < E; ++e) {
            float v = x[s * E + e];
            ss += static_cast<double>(v) * static_cast<double>(v);
        }
        float inv = 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(E)) + eps);
        for (int e = 0; e < E; ++e) {
            xn[static_cast<size_t>(s * E + e)] = x[s * E + e] * inv * w_norm[s * E + e];
        }
    }
    std::vector<float> lo(static_cast<size_t>(hc_lr), 0.0f);
    for (int r = 0; r < hc_lr; ++r) {
        float acc = 0.0f;
        for (int c = 0; c < hc_dim; ++c) acc += w_down[static_cast<size_t>(r) * hc_dim + c] * xn[static_cast<size_t>(c)];
        float v = acc * inv_hc;
        lo[static_cast<size_t>(r)] = v / (1.0f + std::exp(-v));
    }
    std::vector<float> gate(static_cast<size_t>(hc_dim), 0.0f);
    for (int r = 0; r < hc_dim; ++r) {
        float acc = 0.0f;
        for (int c = 0; c < hc_lr; ++c) acc += w_up[static_cast<size_t>(r) * hc_lr + c] * lo[static_cast<size_t>(c)];
        gate[static_cast<size_t>(r)] = acc;
    }
    for (int e = 0; e < E; ++e) {
        float sum = 0.0f;
        for (int s = 0; s < hc; ++s) {
            float g = gate[static_cast<size_t>(s * E + e)];
            sum += xn[static_cast<size_t>(s * E + e)] * (1.0f / (1.0f + std::exp(-g)));
        }
        out_mixed[e] = sum * inv_hc;
    }
    if (w_inject && out_inject) {
        for (int s = 0; s < hc; ++s) {
            float acc = 0.0f;
            for (int c = 0; c < hc_dim; ++c) acc += w_inject[static_cast<size_t>(s) * hc_dim + c] * xn[static_cast<size_t>(c)];
            out_inject[s] = acc * inv_hc;
        }
    }
}

// Hyper-Connection combine CPU reference (matches qwen4exp.cpp:430-458)
inline void hc_combine_cpu_ref(
    float* residual,      // [hc, E] updated in-place
    const float* block_out,// [E]
    const float* inject,  // [hc]
    int hc, int E
) {
    for (int s = 0; s < hc; ++s) {
        float w = 2.0f / (1.0f + std::exp(-inject[s]));
        for (int e = 0; e < E; ++e) {
            residual[s * E + e] += block_out[e] * w;
        }
    }
}

// QSA kpool block pooling & tail selection planner (exact match to llama-memory-hybrid-idx.cpp:884-1002)
struct QsaKpoolPlan {
    int b_first = 0;      // first newly completed block index
    int b_last_excl = 0;  // exclusive end of newly completed block indices
    int nv_blocks = 0;    // visible complete blocks for a token at pos
    int n_tail = 0;       // incomplete tail token count in [0 .. kpool-1]
    int tail_start = 0;   // first tail token position (nv_blocks * kpool)
    bool needs_sparse = false;
};

inline QsaKpoolPlan qsa_kpool_plan_chunk(int pos0, int M, int kpool, int top_k) {
    QsaKpoolPlan pl;
    pl.b_first     = pos0 / kpool;
    pl.b_last_excl = (pos0 + M) / kpool;
    int last_pos   = pos0 + M - 1;
    pl.nv_blocks   = (last_pos + 1) / kpool;
    pl.n_tail      = (last_pos + 1) % kpool;
    pl.tail_start  = pl.nv_blocks * kpool;
    pl.needs_sparse = (pl.nv_blocks > (top_k / kpool));
    return pl;
}

// Exact Milakov-Gimelshein global (argmax, max_logit, sum_exp, p_max) reduction across TP >= 1 shards.
// Breaks logit ties deterministically by lower global token ID (bit-exact match to argmax!).
struct ArgmaxProbResult {
    int32_t best_id   = 0;
    float   max_logit = -1e38f;
    float   sum_exp   = 1.0f;
    float   p_max     = 1.0f;
};

inline ArgmaxProbResult combine_tp_argmax_prob(
    const int32_t* ids, const float* max_logits, const float* sum_exps, int tp
) {
    ArgmaxProbResult res{};
    if (tp <= 0 || !ids || !max_logits || !sum_exps) return res;
    for (int r = 0; r < tp; ++r) {
        if (r == 0 || max_logits[r] > res.max_logit ||
            (max_logits[r] == res.max_logit && ids[r] < res.best_id)) {
            res.max_logit = max_logits[r];
            res.best_id   = ids[r];
        }
    }
    double total_se = 0.0;
    for (int r = 0; r < tp; ++r) {
        if (sum_exps[r] > 0.0f) {
            const double scale = (max_logits[r] == res.max_logit) ? 1.0 :
                std::exp(static_cast<double>(max_logits[r]) - static_cast<double>(res.max_logit));
            total_se += static_cast<double>(sum_exps[r]) * scale;
        }
    }
    res.sum_exp = static_cast<float>(total_se);
    res.p_max   = (total_se > 0.0) ? static_cast<float>(1.0 / total_se) : 0.0f;
    return res;
}

// 100% Lossless Confidence-Gated Adaptive MTP configuration (adaptive_mtp_config.hpp) & per-draft stopping decision.
// Target trunk always verifies with exact greedy argmax over full vocab -> 0% quality loss!

struct AdaptiveMtpStepDecision {
    bool  keep_draft    = true;  // whether to include draft d in the verify batch (cur_nd = d + 1 vs d)
    bool  continue_next = false; // whether to proceed to draft d + 1
    float new_cum_prob  = 1.0f;
};

inline AdaptiveMtpStepDecision adaptive_mtp_step_decision(
    const AdaptiveMtpConfig& cfg, int d, int max_nd, float p_max_d, float prev_cum_prob
) {
    AdaptiveMtpStepDecision dec{};
    const float p = (p_max_d < 0.0f) ? 0.0f : ((p_max_d > 1.0f) ? 1.0f : p_max_d);
    const float gamma = (d > 0) ? ((cfg.depth_decay < 0.0f) ? 0.0f : ((cfg.depth_decay > 1.0f) ? 1.0f : cfg.depth_decay)) : 1.0f;
    const float cum = prev_cum_prob * p * gamma;
    dec.new_cum_prob = cum;
    if (!cfg.enabled) {
        dec.keep_draft    = true;
        dec.continue_next = (d + 1 < max_nd);
        return dec;
    }
    if (d == 0 && cfg.tau_skip > 0.0f && p < cfg.tau_skip) {
        dec.keep_draft    = false;
        dec.continue_next = false;
        return dec;
    }
    const bool low_conf = (p < cfg.tau_step) || (cum < cfg.tau_cum);
    if (low_conf) {
        dec.keep_draft    = !(cfg.drop_tail && d > 0 && cum < cfg.tau_cum);
        dec.continue_next = false;
        return dec;
    }
    dec.keep_draft    = true;
    dec.continue_next = (d + 1 < max_nd);
    return dec;
}

// -----------------------------------------------------------------------------
// Wave-8I DDTree verify plan (host + device). A DFlash-2 verify block of n <= 8 rows may be a draft TREE in DFS
// pre-order (row i = node i, row 0 = the anchor). Everything a kernel needs is packed into scalars so no kernel
// ever indexes a private array at run time (grf_size<128>, 0 B spill):
//   parent4 / depth4 / save4 / restore4 : 4 bits per row (0xF = none); anc8: 8 bits per row (ancestor mask, row
//   itself and the root included). Logical position of row r = pos0 + depth(r); its K/V, raw indexer key and tap
//   rows live at the PHYSICAL slot pos0 + r. The key at logical position t >= pos0 seen by row r is the ancestor
//   of r at depth t - pos0, i.e. physical slot pos0 + ddt_anc_at_depth(anc(r), t - pos0).
// A chain (parent(r) == r - 1 for all r) maps every logical position to itself, so the tree kernels reduce to the
// chain ones; the engine nevertheless keeps the unchanged chain path whenever a step's tree does not branch.
// -----------------------------------------------------------------------------
inline constexpr int kDdTreeRows  = 8;   // anchor + 7 drafts = one verify block
inline constexpr int kDdTreeSlots = 4;   // DC-GDN state save slots (at most 3 live in an 8-node tree)

struct DdTreePlan {
    int n = 0;                       // rows (2..8 for a branching tree)
    int final_row = -1;              // DC-GDN: row whose post-state goes to the spare slab (first leaf)
    uint32_t parent4  = 0xFFFFFFFFu;
    uint32_t depth4   = 0u;
    uint32_t save4    = 0xFFFFFFFFu;
    uint32_t restore4 = 0xFFFFFFFFu;
    uint64_t anc8     = 0u;
};

inline int ddt_nib(uint32_t v, int r) noexcept { return static_cast<int>((v >> (4 * r)) & 0xFu); }
inline int ddt_depth(const DdTreePlan& t, int r) noexcept { return ddt_nib(t.depth4, r); }
inline int ddt_parent(const DdTreePlan& t, int r) noexcept {
    const int p = ddt_nib(t.parent4, r);
    return (p == 0xF) ? -1 : p;
}
inline int ddt_save(const DdTreePlan& t, int r) noexcept {
    const int s = ddt_nib(t.save4, r);
    return (s == 0xF) ? -1 : s;
}
inline int ddt_restore(const DdTreePlan& t, int r) noexcept {
    const int s = ddt_nib(t.restore4, r);
    return (s == 0xF) ? -1 : s;
}
inline uint32_t ddt_anc(const DdTreePlan& t, int r) noexcept {
    return static_cast<uint32_t>((t.anc8 >> (8 * r)) & 0xFFu);
}
// Index of the j-th (0-based) set bit of an 8-bit ancestor mask = the ancestor at depth j (ancestors are numbered
// in depth order in a DFS pre-order tree). -1 when the mask has <= j bits.
inline int ddt_anc_at_depth(uint32_t anc, int j) noexcept {
    int seen = 0;
    for (int b = 0; b < kDdTreeRows; ++b) {
        if (((anc >> b) & 1u) != 0u) {
            if (seen == j) return b;
            ++seen;
        }
    }
    return -1;
}
// Physical cache slot of logical key position lt (< pos0: committed history; else the row's ancestor at depth lt - pos0).
inline int ddt_key_slot(const DdTreePlan& t, int r, int pos0, int lt) noexcept {
    return (lt < pos0) ? lt : (pos0 + ddt_anc_at_depth(ddt_anc(t, r), lt - pos0));
}

// Packs a validated tree meta (int8 arrays as produced by qdf2::finalize_ddtree_meta). Host only.
inline DdTreePlan ddtree_pack(const int8_t* parent, const int8_t* depth, const uint8_t* anc,
                              const int8_t* save, const int8_t* restore, int n, int final_row) {
    if (n < 1 || n > kDdTreeRows) throw std::invalid_argument("ddtree_pack: row count out of range");
    if (final_row < 0 || final_row >= n) throw std::invalid_argument("ddtree_pack: final row out of range");
    DdTreePlan t;
    t.n = n;
    t.final_row = final_row;
    t.parent4 = 0xFFFFFFFFu;
    t.depth4 = 0u;
    t.save4 = 0xFFFFFFFFu;
    t.restore4 = 0xFFFFFFFFu;
    t.anc8 = 0u;
    for (int r = 0; r < n; ++r) {
        const int p = parent[r];
        if ((r == 0) != (p < 0) || p >= r || depth[r] < 0 || depth[r] > r ||
            save[r] >= kDdTreeSlots || restore[r] >= kDdTreeSlots || (anc[r] & (1u << r)) == 0u || (anc[r] & 1u) == 0u)
            throw std::invalid_argument("ddtree_pack: invalid tree meta");
        const uint32_t sh = 4u * static_cast<uint32_t>(r);
        t.parent4 = (t.parent4 & ~(0xFu << sh)) | (static_cast<uint32_t>(p < 0 ? 0xF : p) << sh);
        t.depth4 |= static_cast<uint32_t>(depth[r]) << sh;
        t.save4 = (t.save4 & ~(0xFu << sh)) | (static_cast<uint32_t>(save[r] < 0 ? 0xF : save[r]) << sh);
        t.restore4 = (t.restore4 & ~(0xFu << sh)) | (static_cast<uint32_t>(restore[r] < 0 ? 0xF : restore[r]) << sh);
        t.anc8 |= static_cast<uint64_t>(anc[r]) << (8u * static_cast<uint32_t>(r));
    }
    return t;
}

// Accepted path (path[0] = 0, strictly increasing node indices) packed 4 bits per entry; k = 1..8.
inline uint32_t ddtree_pack_path(const int32_t* path, int k) {
    if (k < 1 || k > kDdTreeRows || path[0] != 0) throw std::invalid_argument("ddtree_pack_path: invalid path");
    uint32_t v = 0u;
    for (int j = 0; j < k; ++j) {
        if (path[j] < j || path[j] >= kDdTreeRows || (j > 0 && path[j] <= path[j - 1]))
            throw std::invalid_argument("ddtree_pack_path: path must be increasing node indices");
        v |= static_cast<uint32_t>(path[j]) << (4 * j);
    }
    return v;
}
inline bool ddtree_path_identity(uint32_t path4, int k) noexcept {
    for (int j = 0; j < k; ++j)
        if (ddt_nib(path4, j) != j) return false;
    return true;
}

// Host reference of the in-place row compaction the commit runs on device (launch_ddtree_compact_rows):
// for j = 0 .. k - 1 ascending, slot(j) <- slot(path[j]). Safe in place because path[j] >= j and the path is
// strictly increasing, so a source slot is never overwritten before it is read.
template <class T>
inline void ddtree_compact_rows_ref(T* base, size_t row_elems, size_t slot0, int ring, uint32_t path4, int k) {
    for (size_t e = 0; e < row_elems; ++e) {
        for (int j = 0; j < k; ++j) {
            const int src = ddt_nib(path4, j);
            if (src == j) continue;
            const size_t ds = ring > 0 ? (slot0 + static_cast<size_t>(j)) % static_cast<size_t>(ring) : slot0 + static_cast<size_t>(j);
            const size_t ss = ring > 0 ? (slot0 + static_cast<size_t>(src)) % static_cast<size_t>(ring) : slot0 + static_cast<size_t>(src);
            base[ds * row_elems + e] = base[ss * row_elems + e];
        }
    }
}

// PLE n-gram rows of a DDTree verify block: row r's window is its own ancestor path (tokens of parent, grandparent,
// ...) continued by the committed history hist[0 .. pos0) once the walk leaves the root. Each row is hashed by
// ple_compute_ngram_rows over exactly the tokens a serial decode at logical position pos0 + depth[r] sees, so a chain
// gives the rows of the windowed chain computation bit for bit.
inline void ple_compute_ngram_rows_tree(
    const int32_t* hist, int pos0, const int32_t* toks, const int8_t* parent, const int8_t* depth, int M,
    int ngram_size, int heads_per_ngram, int eos_token_id,
    const uint64_t* layer_multipliers, const uint32_t* head_offsets, const uint32_t* head_vocab_sizes,
    int32_t* out_rows
) {
    constexpr int kMaxNgram = 16;
    if (ngram_size < 2 || ngram_size > kMaxNgram) throw std::invalid_argument("ple_compute_ngram_rows_tree: ngram size");
    if (M < 1 || M > kDdTreeRows || pos0 < 0) throw std::invalid_argument("ple_compute_ngram_rows_tree: rows");
    const int n_heads = (ngram_size - 1) * heads_per_ngram;
    int32_t win[kMaxNgram];
    for (int r = 0; r < M; ++r) {
        const int p = pos0 + depth[r];
        const int pre = (p < ngram_size - 1) ? p : (ngram_size - 1);
        int node = r;
        for (int j = 1; j <= pre; ++j) {
            node = (node >= 0) ? parent[node] : -1;
            win[pre - j] = (node >= 0) ? toks[node] : hist[p - j];
        }
        win[pre] = toks[r];
        ple_compute_ngram_rows(win, pre, 1, ngram_size, heads_per_ngram, eos_token_id,
                               layer_multipliers, head_offsets, head_vocab_sizes,
                               out_rows + static_cast<size_t>(r) * n_heads);
    }
}

// Flash-decode (HD = 256) split block size. Host-safe since Wave-8Y (xe2_qsa_decode.hpp plans its rows with it).
// Pure M-invariant split block size depending ONLY on seq_len (guarantees 0-ULP bit-exact MTP=0 == MTP=1..7 == Adapt5!)
inline int fd256_block_size(int seq_len) noexcept {
    if (seq_len <= 128)  return 8;   // 1..16 splits (100% M-invariant!)
    if (seq_len <= 256)  return 16;  // 9..16 splits
    if (seq_len <= 512)  return 32;  // 9..16 splits
    if (seq_len <= 2048) return 64;  // 9..32 splits (full 40-Xe2-core saturation at pos=512..2048!)
    if (seq_len <= 4096) return 128; // 17..32 splits up to 4096
    return (seq_len + 31) / 32;      // <= 32 splits for any ctx > 4096 (100% M-invariant!)
}

#ifndef B70_SHARED_HOST_ONLY

// -----------------------------------------------------------------------------
// RMSNorm: out[m, i] = x[m, i] * rsqrt(mean(x[m]^2) + eps) * (weight ? weight[i] : 1) * post_scale
// -----------------------------------------------------------------------------
inline void launch_rmsnorm(
    sycl::queue& q,
    const float* x,
    const float* weight,
    float* out,
    int M, int D, float eps,
    float post_scale = 1.0f
) {
    constexpr int WG = 256;
    prof_emit(q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> ssum(WG, h);
        h.parallel_for(sycl::nd_range<1>(M * WG, WG), [=](sycl::nd_item<1> it) {
            int m = static_cast<int>(it.get_group(0));
            int tid = static_cast<int>(it.get_local_id(0));
            const float* xm = x + static_cast<size_t>(m) * D;
            float* om = out + static_cast<size_t>(m) * D;
            float s = 0.0f;
            for (int i = tid; i < D; i += WG) {
                float v = xm[i];
                s += v * v;
            }
            ssum[tid] = s;
            it.barrier(sycl::access::fence_space::local_space);
            for (int st = WG / 2; st > 0; st >>= 1) {
                if (tid < st) ssum[tid] += ssum[tid + st];
                it.barrier(sycl::access::fence_space::local_space);
            }
            float inv = sycl::rsqrt(ssum[0] / static_cast<float>(D) + eps) * post_scale;
            for (int i = tid; i < D; i += WG) {
                float w = weight ? weight[i] : 1.0f;
                om[i] = xm[i] * inv * w;
            }
        });
    }));
}

// -----------------------------------------------------------------------------
// Per-head RMSNorm in-place (supports weight == nullptr for Gemma 4 unit V-norm!)
// -----------------------------------------------------------------------------
inline void launch_head_rmsnorm(
    sycl::queue& q,
    float* buf,
    const float* weight,
    int M, int n_heads, int head_dim, float eps
) {
    constexpr int SG = 16;
    const int total_heads = M * n_heads;
    const int wg_heads = 16;
    const int num_wgs = (total_heads + wg_heads - 1) / wg_heads;
    prof_emit(q.parallel_for(
        sycl::nd_range<1>(num_wgs * wg_heads * SG, wg_heads * SG),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            auto sg = it.get_sub_group();
            int sg_id = static_cast<int>(sg.get_group_linear_id());
            int lane  = static_cast<int>(sg.get_local_linear_id());
            int idx   = static_cast<int>(it.get_group(0)) * wg_heads + sg_id;
            if (idx >= total_heads) return;
            float* hptr = buf + static_cast<size_t>(idx) * head_dim;
            float s = 0.0f;
            for (int i = lane; i < head_dim; i += SG) {
                float v = hptr[i];
                s += v * v;
            }
            s = sycl::reduce_over_group(sg, s, sycl::plus<float>());
            float inv = sycl::rsqrt(s / static_cast<float>(head_dim) + eps);
            for (int i = lane; i < head_dim; i += SG) {
                float w = weight ? weight[i] : 1.0f;
                hptr[i] = hptr[i] * inv * w;
            }
        }
    ));
}

// -----------------------------------------------------------------------------
// RoPE in-place (Single Sequence contiguous positions pos0..pos0+M-1)
// -----------------------------------------------------------------------------
inline void launch_rope(
    sycl::queue& q,
    float* buf,
    int M, int n_heads, int head_dim, int rope_dim,
    int pos0, float theta, bool neox,
    const float* rope_factors = nullptr,
    uint32_t pos_map4 = 0u   // Wave-8I: != 0 => row m rotates at pos0 + nibble m (DDTree depth map, M <= 8)
) {
    if (pos_map4 != 0u && M > 8) throw std::invalid_argument("launch_rope: position map needs M <= 8");
    const int half = rope_dim / 2;
    const int total = M * n_heads * half;
    const int wg = 256;
    const int glob = ((total + wg - 1) / wg) * wg;
    prof_emit(q.parallel_for(
        sycl::nd_range<1>(glob, wg),
        [=](sycl::nd_item<1> it) {
            int g = static_cast<int>(it.get_global_id(0));
            if (g >= total) return;
            int i = g % half;
            int tmp = g / half;
            int h = tmp % n_heads;
            int m = tmp / n_heads;
            int pos = pos0 + ((pos_map4 != 0u) ? ddt_nib(pos_map4, m) : m);

            float freq = sycl::pow(theta, -2.0f * static_cast<float>(i) / static_cast<float>(rope_dim));
            if (rope_factors) {
                float rf = rope_factors[i];
                freq = (rf != 0.0f) ? (freq / rf) : 0.0f;
            }
            float angle = static_cast<float>(pos) * freq;
            float c = sycl::cos(angle);
            float s = sycl::sin(angle);

            float* p = buf + (static_cast<size_t>(m) * n_heads + h) * head_dim;
            int i0 = neox ? i : (2 * i);
            int i1 = neox ? (i + half) : (2 * i + 1);
            float x0 = p[i0], x1 = p[i1];
            p[i0] = x0 * c - x1 * s;
            p[i1] = x0 * s + x1 * c;
        }
    ));
}

// -----------------------------------------------------------------------------
// Wide-Batch RoPE in-place (B concurrent sequences with independent d_pos[B])
// -----------------------------------------------------------------------------
inline void launch_rope_wide(
    sycl::queue& q,
    float* buf,
    int B, int n_heads, int head_dim, int rope_dim,
    const int32_t* d_pos, float theta, bool neox,
    const float* rope_factors = nullptr
) {
    const int half = rope_dim / 2;
    const int total = B * n_heads * half;
    const int wg = 256;
    const int glob = ((total + wg - 1) / wg) * wg;
    prof_emit(q.parallel_for(
        sycl::nd_range<1>(glob, wg),
        [=](sycl::nd_item<1> it) {
            int g = static_cast<int>(it.get_global_id(0));
            if (g >= total) return;
            int i = g % half;
            int tmp = g / half;
            int h = tmp % n_heads;
            int b = tmp / n_heads;
            int pos = d_pos[b];

            float freq = sycl::pow(theta, -2.0f * static_cast<float>(i) / static_cast<float>(rope_dim));
            if (rope_factors) {
                float rf = rope_factors[i];
                freq = (rf != 0.0f) ? (freq / rf) : 0.0f;
            }
            float angle = static_cast<float>(pos) * freq;
            float c = sycl::cos(angle), s = sycl::sin(angle);

            float* p = buf + (static_cast<size_t>(b) * n_heads + h) * head_dim;
            int i0 = neox ? i : (2 * i);
            int i1 = neox ? (i + half) : (2 * i + 1);
            float x0 = p[i0], x1 = p[i1];
            p[i0] = x0 * c - x1 * s;
            p[i1] = x0 * s + x1 * c;
        }
    ));
}

// -----------------------------------------------------------------------------
// Unpack fused QKV [M, q_dim + 2*kv_dim] -> separate Q, K, V (Phi-3 / Phi-4)
// -----------------------------------------------------------------------------
inline void launch_split_qkv(
    sycl::queue& q,
    const float* qkv, float* Q, float* K, float* V,
    int M, int q_dim, int kv_dim
) {
    const int total_dim = q_dim + 2 * kv_dim;
    const int total = M * total_dim;
    const int wg = 256;
    const int glob = ((total + wg - 1) / wg) * wg;
    prof_emit(q.parallel_for(sycl::nd_range<1>(glob, wg), [=](sycl::nd_item<1> it) {
        int g = static_cast<int>(it.get_global_id(0));
        if (g >= total) return;
        int m = g / total_dim, c = g % total_dim;
        float v = qkv[g];
        if (c < q_dim)               Q[static_cast<size_t>(m) * q_dim  + c] = v;
        else if (c < q_dim + kv_dim) K[static_cast<size_t>(m) * kv_dim + (c - q_dim)] = v;
        else                         V[static_cast<size_t>(m) * kv_dim + (c - q_dim - kv_dim)] = v;
    }));
}

// -----------------------------------------------------------------------------
// KV Cache Write: Single Sequence (FP16 / Q8_0) & Wide Batch (B <= 32 slots)
// -----------------------------------------------------------------------------
inline void launch_kv_write_f16(
    sycl::queue& q,
    const float* K, const float* V,
    sycl::half* k_cache, sycl::half* v_cache,
    int M, int pos0, int n_kv_heads, int head_dim
) {
    const int kv_dim = n_kv_heads * head_dim;
    const int total = M * kv_dim;
    const int wg = 256;
    const int glob = ((total + wg - 1) / wg) * wg;
    prof_emit(q.parallel_for(sycl::nd_range<1>(glob, wg), [=](sycl::nd_item<1> it) {
        int g = static_cast<int>(it.get_global_id(0));
        if (g >= total) return;
        int m = g / kv_dim, c = g % kv_dim;
        size_t dst = static_cast<size_t>(pos0 + m) * kv_dim + c;
        k_cache[dst] = static_cast<sycl::half>(K[g]);
        v_cache[dst] = static_cast<sycl::half>(V[g]);
    }));
}

inline void launch_kv_write_q8(
    sycl::queue& q,
    const float* K, const float* V,
    int8_t* k_q8, sycl::half* k_sc,
    int8_t* v_q8, sycl::half* v_sc,
    int M, int pos0, int n_kv_heads, int head_dim
) {
    const int kv_dim = n_kv_heads * head_dim;
    const int n_blks = kv_dim / 32;
    const int total_blks = M * n_blks;
    const int wg = 128;
    const int glob = ((total_blks + wg - 1) / wg) * wg;
    prof_emit(q.parallel_for(sycl::nd_range<1>(glob, wg), [=](sycl::nd_item<1> it) {
        int gb = static_cast<int>(it.get_global_id(0));
        if (gb >= total_blks) return;
        int m = gb / n_blks, b = gb % n_blks;
        size_t src0 = static_cast<size_t>(m) * kv_dim + b * 32;
        size_t dst0 = static_cast<size_t>(pos0 + m) * kv_dim + b * 32;
        size_t sc_i = static_cast<size_t>(pos0 + m) * n_blks + b;

        auto quant32 = [](const float* src, int8_t* dst, sycl::half* sc_out) {
            float amax = 0.0f;
            #pragma unroll
            for (int i = 0; i < 32; ++i) { float a = sycl::fabs(src[i]); if (a > amax) amax = a; }
            float d = amax / 127.0f;
            float inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
            *sc_out = static_cast<sycl::half>(d);
            #pragma unroll
            for (int i = 0; i < 32; ++i) {
                int qv = static_cast<int>(sycl::round(src[i] * inv));
                if (qv > 127) qv = 127;
                if (qv < -127) qv = -127;
                dst[i] = static_cast<int8_t>(qv);
            }
        };
        quant32(K + src0, k_q8 + dst0, k_sc + sc_i);
        quant32(V + src0, v_q8 + dst0, v_sc + sc_i);
    }));
}

// Wide-batch KV write: slot s = d_slot[b] writes to (s * slot_ctx + d_pos[b]) * kv_dim
inline void launch_kv_write_wide_f16(
    sycl::queue& q,
    const float* K, const float* V,
    sycl::half* k_cache, sycl::half* v_cache,
    int B, const int32_t* d_slot, const int32_t* d_pos, int slot_ctx,
    int n_kv_heads, int head_dim
) {
    const int kv_dim = n_kv_heads * head_dim;
    const int total = B * kv_dim;
    const int wg = 256;
    const int glob = ((total + wg - 1) / wg) * wg;
    prof_emit(q.parallel_for(sycl::nd_range<1>(glob, wg), [=](sycl::nd_item<1> it) {
        int g = static_cast<int>(it.get_global_id(0));
        if (g >= total) return;
        int b = g / kv_dim, c = g % kv_dim;
        size_t pos_global = static_cast<size_t>(d_slot[b]) * slot_ctx + static_cast<size_t>(d_pos[b]);
        size_t dst = pos_global * kv_dim + c;
        k_cache[dst] = static_cast<sycl::half>(K[g]);
        v_cache[dst] = static_cast<sycl::half>(V[g]);
    }));
}

inline void launch_kv_write_wide_q8(
    sycl::queue& q,
    const float* K, const float* V,
    int8_t* k_q8, sycl::half* k_sc,
    int8_t* v_q8, sycl::half* v_sc,
    int B, const int32_t* d_slot, const int32_t* d_pos, int slot_ctx,
    int n_kv_heads, int head_dim
) {
    const int kv_dim = n_kv_heads * head_dim;
    const int n_blks = kv_dim / 32;
    const int total_blks = B * n_blks;
    const int wg = 128;
    const int glob = ((total_blks + wg - 1) / wg) * wg;
    prof_emit(q.parallel_for(sycl::nd_range<1>(glob, wg), [=](sycl::nd_item<1> it) {
        int gb = static_cast<int>(it.get_global_id(0));
        if (gb >= total_blks) return;
        int b = gb / n_blks, blk = gb % n_blks;
        size_t src0 = static_cast<size_t>(b) * kv_dim + blk * 32;
        size_t pos_global = static_cast<size_t>(d_slot[b]) * slot_ctx + static_cast<size_t>(d_pos[b]);
        size_t dst0 = pos_global * kv_dim + blk * 32;
        size_t sc_i = pos_global * n_blks + blk;

        auto quant32 = [](const float* src, int8_t* dst, sycl::half* sc_out) {
            float amax = 0.0f;
            #pragma unroll
            for (int i = 0; i < 32; ++i) { float a = sycl::fabs(src[i]); if (a > amax) amax = a; }
            float d = amax / 127.0f;
            float inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
            *sc_out = static_cast<sycl::half>(d);
            #pragma unroll
            for (int i = 0; i < 32; ++i) {
                int qv = static_cast<int>(sycl::round(src[i] * inv));
                if (qv > 127) qv = 127;
                if (qv < -127) qv = -127;
                dst[i] = static_cast<int8_t>(qv);
            }
        };
        quant32(K + src0, k_q8 + dst0, k_sc + sc_i);
        quant32(V + src0, v_q8 + dst0, v_sc + sc_i);
    }));
}

// -----------------------------------------------------------------------------
// Parallel Online-Softmax GQA Attention (Single Sequence & Wide Batch B <= 32)
// -----------------------------------------------------------------------------
template <bool Q8_KV, int NSG, bool WIDE>
inline void launch_gqa_attn_kernel(
    sycl::queue& q,
    const float* Q,
    const sycl::half* k_f16, const sycl::half* v_f16,
    const int8_t* k_q8, const sycl::half* k_sc,
    const int8_t* v_q8, const sycl::half* v_sc,
    float* out,
    int M, int pos0,
    const int32_t* d_slot, const int32_t* d_pos, int slot_ctx,
    int n_heads, int n_kv_heads, int head_dim,
    float scale, int swa_window
) {
    constexpr int SG = 16;
    constexpr int MAX_HD_PER_LANE = 32;
    const int kv_dim = n_kv_heads * head_dim;
    const int kv_blks = kv_dim / 32;
    const int hd_blks = head_dim / 32;
    const int gqa_ratio = n_heads / n_kv_heads;
    const int total_wg = M * n_heads;

    prof_emit(q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> smax(NSG, h);
        sycl::local_accessor<float, 1> ssum(NSG, h);
        sycl::local_accessor<float, 1> sout(NSG * head_dim, h);

        h.parallel_for(
            sycl::nd_range<1>(total_wg * NSG * SG, NSG * SG),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
                auto sg = it.get_sub_group();
                int wg_id = static_cast<int>(it.get_group(0));
                int sg_id = static_cast<int>(sg.get_group_linear_id());
                int lane  = static_cast<int>(sg.get_local_linear_id());
                int m = wg_id / n_heads;
                int qh = wg_id % n_heads;
                int kvh = qh / gqa_ratio;

                int seq_len = WIDE ? (d_pos[m] + 1) : (pos0 + m + 1);
                size_t base_pos = WIDE ? (static_cast<size_t>(d_slot[m]) * slot_ctx) : 0u;
                int t_start = (swa_window > 0 && seq_len > swa_window) ? (seq_len - swa_window) : 0;

                const float* qptr = Q + (static_cast<size_t>(m) * n_heads + qh) * head_dim;
                float q_reg[MAX_HD_PER_LANE];
                float acc[MAX_HD_PER_LANE];
                int n_per_lane = head_dim / SG;
                for (int j = 0; j < n_per_lane; ++j) {
                    q_reg[j] = qptr[lane + j * SG];
                    acc[j] = 0.0f;
                }

                float max_s = -1e38f;
                float sum_e = 0.0f;

                for (int t = t_start + sg_id; t < seq_len; t += NSG) {
                    size_t tg = base_pos + static_cast<size_t>(t);
                    size_t kv_off = tg * kv_dim + static_cast<size_t>(kvh) * head_dim;
                    float dot = 0.0f;
                    if constexpr (!Q8_KV) {
                        const sycl::half* kp = k_f16 + kv_off;
                        for (int j = 0; j < n_per_lane; ++j) dot += q_reg[j] * static_cast<float>(kp[lane + j * SG]);
                    } else {
                        const int8_t* kp = k_q8 + kv_off;
                        const sycl::half* ksp = k_sc + tg * kv_blks + static_cast<size_t>(kvh) * hd_blks;
                        for (int j = 0; j < n_per_lane; ++j) {
                            int d = lane + j * SG;
                            dot += q_reg[j] * (static_cast<float>(ksp[d >> 5]) * static_cast<float>(kp[d]));
                        }
                    }
                    float score = sycl::reduce_over_group(sg, dot, sycl::plus<float>()) * scale;

                    float new_max = (score > max_s) ? score : max_s;
                    float alpha = (sum_e > 0.0f) ? sycl::exp(max_s - new_max) : 0.0f;
                    float beta = sycl::exp(score - new_max);
                    sum_e = sum_e * alpha + beta;
                    max_s = new_max;

                    if constexpr (!Q8_KV) {
                        const sycl::half* vp = v_f16 + kv_off;
                        for (int j = 0; j < n_per_lane; ++j) acc[j] = acc[j] * alpha + beta * static_cast<float>(vp[lane + j * SG]);
                    } else {
                        const int8_t* vp = v_q8 + kv_off;
                        const sycl::half* vsp = v_sc + tg * kv_blks + static_cast<size_t>(kvh) * hd_blks;
                        for (int j = 0; j < n_per_lane; ++j) {
                            int d = lane + j * SG;
                            acc[j] = acc[j] * alpha + beta * (static_cast<float>(vsp[d >> 5]) * static_cast<float>(vp[d]));
                        }
                    }
                }

                if (lane == 0) { smax[sg_id] = max_s; ssum[sg_id] = sum_e; }
                for (int j = 0; j < n_per_lane; ++j) sout[sg_id * head_dim + lane + j * SG] = acc[j];
                it.barrier(sycl::access::fence_space::local_space);

                if (sg_id == 0) {
                    float g_max = -1e38f;
                    for (int s = 0; s < NSG; ++s) if (ssum[s] > 0.0f && smax[s] > g_max) g_max = smax[s];
                    float g_sum = 0.0f, w[NSG];
                    for (int s = 0; s < NSG; ++s) {
                        w[s] = (ssum[s] > 0.0f) ? sycl::exp(smax[s] - g_max) : 0.0f;
                        g_sum += ssum[s] * w[s];
                    }
                    float inv_sum = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
                    float* optr = out + (static_cast<size_t>(m) * n_heads + qh) * head_dim;
                    for (int j = 0; j < n_per_lane; ++j) {
                        int d = lane + j * SG;
                        float val = 0.0f;
                        for (int s = 0; s < NSG; ++s) val += sout[s * head_dim + d] * w[s];
                        optr[d] = val * inv_sum;
                    }
                }
            }
        );
    }));
}

// -----------------------------------------------------------------------------
// Tiled Xe2 XMX FP16 FlashAttention for Dense GQA Prefill (HD=256, FP16 KV, M >= 32)
// Register-tiled Q (4 MatA) and O (4 MatC) split across 4 D-slices (64 dims/SG) x 2 GQA heads/WG = 8 SGs/WG!
// Only 25.7 KB SLM/WG -> 4 WGs x 8 SGs = 32 SGs/Xe2-core (100% occupancy at grf_size<256>, 0 B spill!).
// Q8_KV = false: FP16 KV (this body, unchanged). Q8_KV = true: Wave-8E Q8_0 KV specialization further below.
// -----------------------------------------------------------------------------
template <bool Q8_KV> struct GqaFlashAttn256XmxKernel;

template <>
struct GqaFlashAttn256XmxKernel<false> {
    static constexpr int SG = 16;
    static constexpr int NSG = 8;        // 2 GQA heads x 4 D-slices (64 dims/SG)
    static constexpr int H_WG = 2;       // 2 GQA heads per WG (sharing same kvh!)
    static constexpr int BQ = 8;         // 8 queries per WG
    static constexpr int BK = 32;        // 32 keys per K/V tile
    static constexpr int HD = 256;
    static constexpr int KV_STRIDE = 260;

    const float* Q;
    const sycl::half* k_f16;
    const sycl::half* v_f16;
    float* out;
    int M, pos0, n_heads, n_kv_heads, gqa_ratio;
    float scale;
    sycl::local_accessor<sycl::half, 1> kv_slm;    // 32 * 260      (16.6 KB, also Q-preload staging)
    sycl::local_accessor<float, 1>      s_slm;     // 8 * 8 * 32    (8 KB, partial S & final O store)
    sycl::local_accessor<sycl::half, 1> p_slm;     // 2 * 8 * 32    (1 KB, softmax P)
    sycl::local_accessor<float, 1>      alpha_slm; // 2 * 8         (64 B, online softmax rescale)
    sycl::local_accessor<float, 1>      inv_slm;   // 2 * 8         (64 B, final 1/sum_e)

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<256>,
            sycl::ext::oneapi::experimental::sub_group_size<16>
        };
    }

    void operator()(sycl::nd_item<2> it) const {
        namespace jm = sycl::ext::oneapi::experimental::matrix;
        using hf = sycl::half;
        using MatA = jm::joint_matrix<sycl::sub_group, hf, jm::use::a, 8, 16, jm::layout::row_major>;
        using MatB = jm::joint_matrix<sycl::sub_group, hf, jm::use::b, 16, 16, jm::layout::ext_intel_packed>;
        using MatC = jm::joint_matrix<sycl::sub_group, float, jm::use::accumulator, 8, 16>;

        auto sg = it.get_sub_group();
        const int h_grp = static_cast<int>(it.get_group(0));
        const int q_blk = static_cast<int>(it.get_group(1));
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane  = static_cast<int>(sg.get_local_linear_id());
        const int tid   = sg_id * SG + lane; // 0..127

        const int h_sub  = sg_id >> 2;       // 0 or 1
        const int d_sub  = sg_id & 3;        // 0..3 -> 64 dims/SG
        const int d_base = d_sub * 64;
        const int m0     = q_blk * BQ;
        const int qh     = h_grp * H_WG + h_sub;
        const int kvh    = qh / gqa_ratio;   // uniform across all 8 SGs!
        const int kv_dim = n_kv_heads * HD;
        const int last_m = (m0 + BQ - 1 < M) ? (m0 + BQ - 1) : (M - 1);
        const int max_k  = pos0 + last_m;

        float* s_sg = &s_slm[0] + static_cast<size_t>(sg_id) * (BQ * BK);
        auto s_sg_mp = s_slm.template get_multi_ptr<sycl::access::decorated::no>() + static_cast<size_t>(sg_id) * (BQ * BK);
        auto p_h_mp  = p_slm.template get_multi_ptr<sycl::access::decorated::no>() + static_cast<size_t>(h_sub) * (BQ * BK);

        // 1. Preload scaled Q[8, 64] into 4 MatA registers (qa0..qa3) using kv_slm as temporary staging (0 persistent q_slm!)
        {
            hf* q_tmp = &kv_slm[0] + static_cast<size_t>(sg_id) * (BQ * 64);
            for (int r = 0; r < BQ; ++r) {
                const int mr = m0 + r;
                const float* qsrc = (mr < M) ? (Q + (static_cast<size_t>(mr) * n_heads + qh) * HD + d_base) : nullptr;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int d = j * SG + lane;
                    q_tmp[r * 64 + d] = qsrc ? static_cast<hf>(qsrc[d]) : static_cast<hf>(0.0f);
                }
            }
            sycl::group_barrier(sg);
        }
        auto q_tmp_mp = kv_slm.template get_multi_ptr<sycl::access::decorated::no>() + static_cast<size_t>(sg_id) * (BQ * 64);
        MatA qa0, qa1, qa2, qa3;
        jm::joint_matrix_load(sg, qa0, q_tmp_mp + 0,  64);
        jm::joint_matrix_load(sg, qa1, q_tmp_mp + 16, 64);
        jm::joint_matrix_load(sg, qa2, q_tmp_mp + 32, 64);
        jm::joint_matrix_load(sg, qa3, q_tmp_mp + 48, 64);
        it.barrier(sycl::access::fence_space::local_space);

        // 4 register MatC accumulators for O[8, d_base..d_base+63] (0 o_slm!)
        MatC oa0, oa1, oa2, oa3;
        jm::joint_matrix_fill(sg, oa0, 0.0f);
        jm::joint_matrix_fill(sg, oa1, 0.0f);
        jm::joint_matrix_fill(sg, oa2, 0.0f);
        jm::joint_matrix_fill(sg, oa3, 0.0f);

        // Online softmax state owned by d_sub == 0 (8 rows = 8 scalar registers, no dynamic array indexing!)
        float ms0 = -1e38f, ms1 = -1e38f, ms2 = -1e38f, ms3 = -1e38f;
        float ms4 = -1e38f, ms5 = -1e38f, ms6 = -1e38f, ms7 = -1e38f;
        float se0 = 0.0f, se1 = 0.0f, se2 = 0.0f, se3 = 0.0f;
        float se4 = 0.0f, se5 = 0.0f, se6 = 0.0f, se7 = 0.0f;

        MatB mb0, mb1;
        MatC sc0, sc1;
        jm::joint_matrix_fill(sg, mb0, static_cast<hf>(0.0f));
        jm::joint_matrix_fill(sg, mb1, static_cast<hf>(0.0f));

        // 2. Causal FlashAttention K/V tile loop
        for (int k0 = 0; k0 <= max_k; k0 += BK) {
            // 2a. Cooperative load K[k0..k0+31, kvh, 0..255] -> kv_slm (128 threads x 16 half4 = 8192 halfs)
            for (int idx = tid; idx < BK * (HD / 4); idx += NSG * SG) {
                const int tk = idx / (HD / 4);
                const int d4 = (idx % (HD / 4)) * 4;
                const int kt = k0 + tk;
                hf* dst = &kv_slm[tk * KV_STRIDE + d4];
                if (kt <= max_k) {
                    const hf* src = k_f16 + static_cast<size_t>(kt) * kv_dim + static_cast<size_t>(kvh) * HD + d4;
                    dst[0] = src[0]; dst[1] = src[1]; dst[2] = src[2]; dst[3] = src[3];
                } else {
                    dst[0] = static_cast<hf>(0.0f); dst[1] = static_cast<hf>(0.0f);
                    dst[2] = static_cast<hf>(0.0f); dst[3] = static_cast<hf>(0.0f);
                }
            }
            it.barrier(sycl::access::fence_space::local_space);

            // 2b. Partial S[8, 32] over this SG's 64 dims via 8 FP16 XMX DPAS!
            jm::joint_matrix_fill(sg, sc0, 0.0f);
            jm::joint_matrix_fill(sg, sc1, 0.0f);
            auto qk_step = [&](const MatA& qa, int d_off) {
                const hf* kr0 = &kv_slm[lane * KV_STRIDE + d_base + d_off];
                const hf* kr1 = &kv_slm[(16 + lane) * KV_STRIDE + d_base + d_off];
                int ei0 = 0;
                jm::joint_matrix_apply(sg, mb0, [&](hf& x) { x = kr0[ei0++]; });
                jm::joint_matrix_mad(sg, sc0, qa, mb0, sc0);
                int ei1 = 0;
                jm::joint_matrix_apply(sg, mb1, [&](hf& x) { x = kr1[ei1++]; });
                jm::joint_matrix_mad(sg, sc1, qa, mb1, sc1);
            };
            qk_step(qa0, 0);
            qk_step(qa1, 16);
            qk_step(qa2, 32);
            qk_step(qa3, 48);

            jm::joint_matrix_store(sg, sc0, s_sg_mp,      BK, jm::layout::row_major);
            jm::joint_matrix_store(sg, sc1, s_sg_mp + 16, BK, jm::layout::row_major);
            it.barrier(sycl::access::fence_space::local_space);

            // 2c. Reduce 4 D-slices + causal mask + online FP32 softmax (d_sub == 0 per head)
            if (d_sub == 0) {
                const float* s0p = &s_slm[static_cast<size_t>(h_sub * 4 + 0) * (BQ * BK)];
                const float* s1p = &s_slm[static_cast<size_t>(h_sub * 4 + 1) * (BQ * BK)];
                const float* s2p = &s_slm[static_cast<size_t>(h_sub * 4 + 2) * (BQ * BK)];
                const float* s3p = &s_slm[static_cast<size_t>(h_sub * 4 + 3) * (BQ * BK)];
                hf* p_h = &p_slm[static_cast<size_t>(h_sub) * (BQ * BK)];

                auto sm_row = [&](int r, float& ms, float& se) {
                    const int mr = m0 + r;
                    const int q_pos = pos0 + mr;
                    const bool v0 = (mr < M) && (k0 + lane <= q_pos);
                    const bool v1 = (mr < M) && (k0 + 16 + lane <= q_pos);
                    const int i0 = r * BK + lane;
                    const int i1 = r * BK + 16 + lane;
                    const float x0 = v0 ? (((s0p[i0] + s1p[i0]) + (s2p[i0] + s3p[i0])) * scale) : -1e38f;
                    const float x1 = v1 ? (((s0p[i1] + s1p[i1]) + (s2p[i1] + s3p[i1])) * scale) : -1e38f;
                    const float tmax = sycl::reduce_over_group(sg, sycl::fmax(x0, x1), sycl::maximum<float>());
                    if (tmax > -1e30f) {
                        const float nmax = (tmax > ms) ? tmax : ms;
                        const float a = (se > 0.0f) ? sycl::exp(ms - nmax) : 0.0f;
                        const float e0 = v0 ? sycl::exp(x0 - nmax) : 0.0f;
                        const float e1 = v1 ? sycl::exp(x1 - nmax) : 0.0f;
                        const float tsum = sycl::reduce_over_group(sg, e0 + e1, sycl::plus<float>());
                        se = se * a + tsum;
                        ms = nmax;
                        if (lane == 0) alpha_slm[h_sub * BQ + r] = a;
                        p_h[i0] = static_cast<hf>(e0);
                        p_h[i1] = static_cast<hf>(e1);
                    } else {
                        if (lane == 0) alpha_slm[h_sub * BQ + r] = 1.0f;
                        p_h[i0] = static_cast<hf>(0.0f);
                        p_h[i1] = static_cast<hf>(0.0f);
                    }
                };
                sm_row(0, ms0, se0); sm_row(1, ms1, se1); sm_row(2, ms2, se2); sm_row(3, ms3, se3);
                sm_row(4, ms4, se4); sm_row(5, ms5, se5); sm_row(6, ms6, se6); sm_row(7, ms7, se7);
            }
            it.barrier(sycl::access::fence_space::local_space);

            // 2d. Rescale register O accumulators by alpha_slm[h_sub][0..7] & cooperatively load V -> kv_slm
            {
                const float* a_h = &alpha_slm[h_sub * BQ];
                auto rescale = [&](MatC& m) {
                    int e = 0;
                    jm::joint_matrix_apply(sg, m, [&](float& x) { x *= a_h[e++]; });
                };
                rescale(oa0); rescale(oa1); rescale(oa2); rescale(oa3);
            }
            for (int idx = tid; idx < BK * (HD / 4); idx += NSG * SG) {
                const int tk = idx / (HD / 4);
                const int d4 = (idx % (HD / 4)) * 4;
                const int kt = k0 + tk;
                hf* dst = &kv_slm[tk * KV_STRIDE + d4];
                if (kt <= max_k) {
                    const hf* src = v_f16 + static_cast<size_t>(kt) * kv_dim + static_cast<size_t>(kvh) * HD + d4;
                    dst[0] = src[0]; dst[1] = src[1]; dst[2] = src[2]; dst[3] = src[3];
                } else {
                    dst[0] = static_cast<hf>(0.0f); dst[1] = static_cast<hf>(0.0f);
                    dst[2] = static_cast<hf>(0.0f); dst[3] = static_cast<hf>(0.0f);
                }
            }
            it.barrier(sycl::access::fence_space::local_space);

            // 2e. XMX DPAS: O[8, d_base..d_base+63] += P[8, 32] @ V[32, d_base..d_base+63] (ZERO SLM stores/barriers!)
            MatA pa0, pa1;
            jm::joint_matrix_load(sg, pa0, p_h_mp,      BK);
            jm::joint_matrix_load(sg, pa1, p_h_mp + 16, BK);
            auto pv_step = [&](MatC& oa, int d_off) {
                const int col = d_base + d_off + lane;
                int ei0 = 0;
                jm::joint_matrix_apply(sg, mb0, [&](hf& x) { x = kv_slm[(ei0++) * KV_STRIDE + col]; });
                jm::joint_matrix_mad(sg, oa, pa0, mb0, oa);
                int ei1 = 0;
                jm::joint_matrix_apply(sg, mb1, [&](hf& x) { x = kv_slm[(16 + (ei1++)) * KV_STRIDE + col]; });
                jm::joint_matrix_mad(sg, oa, pa1, mb1, oa);
            };
            pv_step(oa0, 0);
            pv_step(oa1, 16);
            pv_step(oa2, 32);
            pv_step(oa3, 48);
            it.barrier(sycl::access::fence_space::local_space);
        }

        // 3. Broadcast 1/sum_e from d_sub == 0 and writeback normalized O[8, d_base..d_base+63]
        if (d_sub == 0 && lane == 0) {
            inv_slm[h_sub * BQ + 0] = (se0 > 0.0f) ? (1.0f / se0) : 0.0f;
            inv_slm[h_sub * BQ + 1] = (se1 > 0.0f) ? (1.0f / se1) : 0.0f;
            inv_slm[h_sub * BQ + 2] = (se2 > 0.0f) ? (1.0f / se2) : 0.0f;
            inv_slm[h_sub * BQ + 3] = (se3 > 0.0f) ? (1.0f / se3) : 0.0f;
            inv_slm[h_sub * BQ + 4] = (se4 > 0.0f) ? (1.0f / se4) : 0.0f;
            inv_slm[h_sub * BQ + 5] = (se5 > 0.0f) ? (1.0f / se5) : 0.0f;
            inv_slm[h_sub * BQ + 6] = (se6 > 0.0f) ? (1.0f / se6) : 0.0f;
            inv_slm[h_sub * BQ + 7] = (se7 > 0.0f) ? (1.0f / se7) : 0.0f;
        }
        it.barrier(sycl::access::fence_space::local_space);

        const float* inv_h = &inv_slm[h_sub * BQ];
        auto store_tile = [&](MatC& oa, int d_off) {
            int e = 0;
            jm::joint_matrix_apply(sg, oa, [&](float& x) { x *= inv_h[e++]; });
            if (m0 + BQ <= M) {
                jm::joint_matrix_store(
                    sg, oa,
                    sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(
                        out + (static_cast<size_t>(m0) * n_heads + qh) * HD + d_base + d_off),
                    static_cast<size_t>(n_heads) * HD, jm::layout::row_major);
            } else {
                jm::joint_matrix_store(sg, oa, s_sg_mp, 16, jm::layout::row_major);
                sycl::group_barrier(sg);
                for (int r = 0; r < BQ; ++r) {
                    if (m0 + r < M) {
                        out[(static_cast<size_t>(m0 + r) * n_heads + qh) * HD + d_base + d_off + lane] = s_sg[r * 16 + lane];
                    }
                }
                sycl::group_barrier(sg);
            }
        };
        store_tile(oa0, 0);
        store_tile(oa1, 16);
        store_tile(oa2, 32);
        store_tile(oa3, 48);
    }
};

// FlashAttention-2 Style 8-Head Shared-KV XMX Kernel for HD=256 (grf_size<256>, 0 B spill!)
// 1 SG owns a FULL HD=256 head for BQ=8 queries (NSG=8 = all 8 GQA heads sharing 1 kvh!):
//   - Preloaded FP16 Q in q_slm (0 B spill at grf_size<256>, 61 KB SLM => 2 WGs/core in 128 KB SLM!)
//   - Full tiles use DIRECT global hardware 2D block loads for K^T (col_major) & V (row_major) -> ZERO WG barriers!
//   - Tail tile (<= 1/WG) falls back to bounds-safe kv_slm -> 100% OOB-safe at any max_ctx!
// Q8_KV = false: FP16 KV (this body, unchanged). Q8_KV = true: Wave-8E Q8_0 KV specialization below.
template <bool Q8_KV> struct GqaFlashAttn256Fa2Kernel;

template <>
struct GqaFlashAttn256Fa2Kernel<false> {
    static constexpr int SG = 16;
    static constexpr int H_WG = 8;       // All 8 GQA heads per WG (sharing same kvh!)
    static constexpr int NSG = H_WG;     // 8 SGs = 128 threads/WG
    static constexpr int BQ = 8;         // 8 queries per WG
    static constexpr int BK = 32;        // 32 keys per K/V tile
    static constexpr int HD = 256;
    static constexpr int KV_STRIDE = 264; // 16B aligned + 8-half bank-conflict pad (tail tile only)

    const float* Q;
    const sycl::half* k_f16;
    const sycl::half* v_f16;
    float* out;
    int M, pos0, n_heads, n_kv_heads, gqa_ratio;
    float scale;
    sycl::local_accessor<sycl::half, 1> q_slm;  // 8 * 8 * 256 (32 KB, preloaded FP16 Q)
    sycl::local_accessor<sycl::half, 1> kv_slm; // 32 * 264 (16.9 KB, tail tile fallback only)
    sycl::local_accessor<float, 1>      s_slm;  // 8 * 8 * 32 (8 KB, per-SG S & tail O)
    sycl::local_accessor<sycl::half, 1> p_slm;  // 8 * 8 * 32 (4 KB, per-SG softmax P)

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<256>,
            sycl::ext::oneapi::experimental::sub_group_size<16>
        };
    }

    template <int I, int Lim, typename Fn>
    static inline void for_const(Fn&& fn) {
        if constexpr (I < Lim) {
            fn(std::integral_constant<int, I>{});
            for_const<I + 1, Lim>(fn);
        }
    }

    void operator()(sycl::nd_item<2> it) const {
        namespace jm = sycl::ext::oneapi::experimental::matrix;
        using hf = sycl::half;
        using MatA     = jm::joint_matrix<sycl::sub_group, hf, jm::use::a, 8, 16, jm::layout::row_major>;
        using MatB_Col = jm::joint_matrix<sycl::sub_group, hf, jm::use::b, 16, 16, jm::layout::col_major>;
        using MatB_Row = jm::joint_matrix<sycl::sub_group, hf, jm::use::b, 16, 16, jm::layout::row_major>;
        using MatC     = jm::joint_matrix<sycl::sub_group, float, jm::use::accumulator, 8, 16>;

        auto sg = it.get_sub_group();
        const int h_grp = static_cast<int>(it.get_group(0));
        const int n_q_blocks = (M + BQ - 1) / BQ;
        // LPT (Longest-Processing-Time-First) reverse causal scheduling: launch longest k=2048 blocks first!
        const int q_blk = (n_q_blocks - 1) - static_cast<int>(it.get_group(1));
        const int sg_id = static_cast<int>(sg.get_group_linear_id()); // 0..7
        const int lane  = static_cast<int>(sg.get_local_linear_id()); // 0..15
        const int tid   = sg_id * SG + lane; // 0..127

        const int m0     = q_blk * BQ;
        const int qh     = h_grp * H_WG + sg_id;
        const int kvh    = qh / gqa_ratio;
        const int kv_dim = n_kv_heads * HD;
        const int last_m = (m0 + BQ - 1 < M) ? (m0 + BQ - 1) : (M - 1);
        const int max_k  = pos0 + last_m;

        auto gp = [](const hf* p) {
            return sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(p);
        };

        // 1. Preload this SG's Q[m0..m0+7, qh, 0..255] into q_slm[sg_id] as FP16 (0 WG barriers!)
        hf* q_sg = &q_slm[0] + static_cast<size_t>(sg_id) * (BQ * HD);
        for (int r = 0; r < BQ; ++r) {
            const int mr = m0 + r;
            const float* qsrc = (mr < M) ? (Q + (static_cast<size_t>(mr) * n_heads + qh) * HD) : nullptr;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                const int d = j * SG + lane;
                q_sg[r * HD + d] = qsrc ? static_cast<hf>(qsrc[d]) : static_cast<hf>(0.0f);
            }
        }
        sycl::group_barrier(sg);

        auto q_sg_mp = q_slm.template get_multi_ptr<sycl::access::decorated::no>() + static_cast<size_t>(sg_id) * (BQ * HD);
        auto kv_mp   = kv_slm.template get_multi_ptr<sycl::access::decorated::no>();
        auto s_sg_mp = s_slm.template get_multi_ptr<sycl::access::decorated::no>() + static_cast<size_t>(sg_id) * (BQ * BK);
        auto p_sg_mp = p_slm.template get_multi_ptr<sycl::access::decorated::no>() + static_cast<size_t>(sg_id) * (BQ * BK);
        float* s_sg  = &s_slm[0] + static_cast<size_t>(sg_id) * (BQ * BK);
        hf* p_sg     = &p_slm[0] + static_cast<size_t>(sg_id) * (BQ * BK);

        // 16 register MatC accumulators covering ALL 256 dims of O[8, 256] (128 GRFs)
        MatC o0, o1, o2, o3, o4, o5, o6, o7, o8, o9, o10, o11, o12, o13, o14, o15;
        auto get_o = [&](auto idx) -> MatC& {
            constexpr int I = decltype(idx)::value;
            if constexpr (I == 0) return o0;   else if constexpr (I == 1) return o1;
            else if constexpr (I == 2) return o2;  else if constexpr (I == 3) return o3;
            else if constexpr (I == 4) return o4;  else if constexpr (I == 5) return o5;
            else if constexpr (I == 6) return o6;  else if constexpr (I == 7) return o7;
            else if constexpr (I == 8) return o8;  else if constexpr (I == 9) return o9;
            else if constexpr (I == 10) return o10; else if constexpr (I == 11) return o11;
            else if constexpr (I == 12) return o12; else if constexpr (I == 13) return o13;
            else if constexpr (I == 14) return o14; else return o15;
        };
        for_const<0, 16>([&](auto ic) { jm::joint_matrix_fill(sg, get_o(ic), 0.0f); });

        float ms0 = -1e38f, ms1 = -1e38f, ms2 = -1e38f, ms3 = -1e38f;
        float ms4 = -1e38f, ms5 = -1e38f, ms6 = -1e38f, ms7 = -1e38f;
        float se0 = 0.0f, se1 = 0.0f, se2 = 0.0f, se3 = 0.0f;
        float se4 = 0.0f, se5 = 0.0f, se6 = 0.0f, se7 = 0.0f;

        for (int k0 = 0; k0 <= max_k; k0 += BK) {
            const bool full_tile = (k0 + BK <= max_k + 1);
            const size_t kv_base = static_cast<size_t>(k0) * static_cast<size_t>(kv_dim) + static_cast<size_t>(kvh) * HD;

            // 2a-b. S[8, 32] = Q[8, 256] @ K^T[256, 32]
            MatC sc0, sc1;
            jm::joint_matrix_fill(sg, sc0, 0.0f);
            jm::joint_matrix_fill(sg, sc1, 0.0f);
            if (full_tile) {
                // Direct hardware 2D block loads from L1/L2-cached global k_f16 (0 WG barriers, compact loop!)
                const hf* kp0 = k_f16 + kv_base;
                const hf* kp1 = kp0 + static_cast<size_t>(16) * static_cast<size_t>(kv_dim);
                for (int d = 0; d < HD; d += 16) {
                    MatA qa;
                    MatB_Col kb;
                    jm::joint_matrix_load(sg, qa, q_sg_mp + d, HD);
                    jm::joint_matrix_load(sg, kb, gp(kp0 + d), kv_dim);
                    jm::joint_matrix_mad(sg, sc0, qa, kb, sc0);
                    jm::joint_matrix_load(sg, kb, gp(kp1 + d), kv_dim);
                    jm::joint_matrix_mad(sg, sc1, qa, kb, sc1);
                }
            } else {
                // Bounds-safe tail tile (at most 1 per WG)
                for (int idx = tid; idx < BK * (HD / 4); idx += NSG * SG) {
                    const int tk = idx / (HD / 4);
                    const int d4 = (idx % (HD / 4)) * 4;
                    const int kt = k0 + tk;
                    hf* dst = &kv_slm[tk * KV_STRIDE + d4];
                    if (kt <= max_k) {
                        *reinterpret_cast<sycl::half4*>(dst) = *reinterpret_cast<const sycl::half4*>(
                            k_f16 + static_cast<size_t>(kt) * kv_dim + static_cast<size_t>(kvh) * HD + d4);
                    } else {
                        *reinterpret_cast<sycl::half4*>(dst) = sycl::half4(static_cast<hf>(0.0f));
                    }
                }
                it.barrier(sycl::access::fence_space::local_space);
                for (int d = 0; d < HD; d += 16) {
                    MatA qa;
                    MatB_Col kb;
                    jm::joint_matrix_load(sg, qa, q_sg_mp + d,              HD);
                    jm::joint_matrix_load(sg, kb, kv_mp + d,                KV_STRIDE);
                    jm::joint_matrix_mad(sg, sc0, qa, kb, sc0);
                    jm::joint_matrix_load(sg, kb, kv_mp + 16 * KV_STRIDE + d, KV_STRIDE);
                    jm::joint_matrix_mad(sg, sc1, qa, kb, sc1);
                }
            }
            jm::joint_matrix_store(sg, sc0, s_sg_mp,      BK, jm::layout::row_major);
            jm::joint_matrix_store(sg, sc1, s_sg_mp + 16, BK, jm::layout::row_major);
            sycl::group_barrier(sg);

            // 2c. Per-SG parallel online softmax (ALL 8 SGs execute in parallel, 0 WG barriers!)
            float al0, al1, al2, al3, al4, al5, al6, al7;
            auto sm_row = [&](int r, float& ms, float& se, float& al_out) {
                const int mr = m0 + r;
                const int q_pos = pos0 + mr;
                const bool v0 = (mr < M) && (k0 + lane <= q_pos);
                const bool v1 = (mr < M) && (k0 + 16 + lane <= q_pos);
                const int i0 = r * BK + lane;
                const int i1 = r * BK + 16 + lane;
                const float x0 = v0 ? (s_sg[i0] * scale) : -1e38f;
                const float x1 = v1 ? (s_sg[i1] * scale) : -1e38f;
                const float tmax = sycl::reduce_over_group(sg, sycl::fmax(x0, x1), sycl::maximum<float>());
                if (tmax > -1e30f) {
                    const float nmax = (tmax > ms) ? tmax : ms;
                    const float a = (se > 0.0f) ? sycl::exp(ms - nmax) : 0.0f;
                    const float e0 = v0 ? sycl::exp(x0 - nmax) : 0.0f;
                    const float e1 = v1 ? sycl::exp(x1 - nmax) : 0.0f;
                    const float tsum = sycl::reduce_over_group(sg, e0 + e1, sycl::plus<float>());
                    se = se * a + tsum;
                    ms = nmax;
                    al_out = a;
                    p_sg[i0] = static_cast<hf>(e0);
                    p_sg[i1] = static_cast<hf>(e1);
                } else {
                    al_out = 1.0f;
                    p_sg[i0] = static_cast<hf>(0.0f);
                    p_sg[i1] = static_cast<hf>(0.0f);
                }
            };
            sm_row(0, ms0, se0, al0); sm_row(1, ms1, se1, al1); sm_row(2, ms2, se2, al2); sm_row(3, ms3, se3, al3);
            sm_row(4, ms4, se4, al4); sm_row(5, ms5, se5, al5); sm_row(6, ms6, se6, al6); sm_row(7, ms7, se7, al7);
            sycl::group_barrier(sg);

            // Rescale all 16 O tiles in registers (stage al0..al7 in s_sg[0..7] for 0 B private_size!)
            const bool need_rescale = (al0 != 1.0f) || (al1 != 1.0f) || (al2 != 1.0f) || (al3 != 1.0f)
                                   || (al4 != 1.0f) || (al5 != 1.0f) || (al6 != 1.0f) || (al7 != 1.0f);
            if (need_rescale) {
                if (lane == 0) {
                    s_sg[0] = al0; s_sg[1] = al1; s_sg[2] = al2; s_sg[3] = al3;
                    s_sg[4] = al4; s_sg[5] = al5; s_sg[6] = al6; s_sg[7] = al7;
                }
                sycl::group_barrier(sg);
                for_const<0, 16>([&](auto ic) {
                    int e = 0;
                    jm::joint_matrix_apply(sg, get_o(ic), [&](float& x) { x *= s_sg[e++]; });
                });
            }

            // 2d-e. O[8, 256] += P[8, 32] @ V[32, 256]
            MatA pa0, pa1;
            jm::joint_matrix_load(sg, pa0, p_sg_mp,      BK);
            jm::joint_matrix_load(sg, pa1, p_sg_mp + 16, BK);
            if (full_tile) {
                const hf* vp0 = v_f16 + kv_base;
                const hf* vp1 = vp0 + static_cast<size_t>(16) * static_cast<size_t>(kv_dim);
                for_const<0, 16>([&](auto ic) {
                    constexpr int d = decltype(ic)::value * 16;
                    MatC& om = get_o(ic);
                    MatB_Row vb;
                    jm::joint_matrix_load(sg, vb, gp(vp0 + d), kv_dim);
                    jm::joint_matrix_mad(sg, om, pa0, vb, om);
                    jm::joint_matrix_load(sg, vb, gp(vp1 + d), kv_dim);
                    jm::joint_matrix_mad(sg, om, pa1, vb, om);
                });
            } else {
                it.barrier(sycl::access::fence_space::local_space);
                for (int idx = tid; idx < BK * (HD / 4); idx += NSG * SG) {
                    const int tk = idx / (HD / 4);
                    const int d4 = (idx % (HD / 4)) * 4;
                    const int kt = k0 + tk;
                    hf* dst = &kv_slm[tk * KV_STRIDE + d4];
                    if (kt <= max_k) {
                        *reinterpret_cast<sycl::half4*>(dst) = *reinterpret_cast<const sycl::half4*>(
                            v_f16 + static_cast<size_t>(kt) * kv_dim + static_cast<size_t>(kvh) * HD + d4);
                    } else {
                        *reinterpret_cast<sycl::half4*>(dst) = sycl::half4(static_cast<hf>(0.0f));
                    }
                }
                it.barrier(sycl::access::fence_space::local_space);
                for_const<0, 16>([&](auto ic) {
                    constexpr int d = decltype(ic)::value * 16;
                    MatC& om = get_o(ic);
                    MatB_Row vb;
                    jm::joint_matrix_load(sg, vb, kv_mp + d,                  KV_STRIDE);
                    jm::joint_matrix_mad(sg, om, pa0, vb, om);
                    jm::joint_matrix_load(sg, vb, kv_mp + 16 * KV_STRIDE + d, KV_STRIDE);
                    jm::joint_matrix_mad(sg, om, pa1, vb, om);
                });
            }
        }

        // 3. Final normalize & writeback O[8, 256] (stage inv[0..7] at s_sg[248..255] for 0 B private_size!)
        if (lane == 0) {
            s_sg[248] = (se0 > 0.0f) ? (1.0f / se0) : 0.0f;
            s_sg[249] = (se1 > 0.0f) ? (1.0f / se1) : 0.0f;
            s_sg[250] = (se2 > 0.0f) ? (1.0f / se2) : 0.0f;
            s_sg[251] = (se3 > 0.0f) ? (1.0f / se3) : 0.0f;
            s_sg[252] = (se4 > 0.0f) ? (1.0f / se4) : 0.0f;
            s_sg[253] = (se5 > 0.0f) ? (1.0f / se5) : 0.0f;
            s_sg[254] = (se6 > 0.0f) ? (1.0f / se6) : 0.0f;
            s_sg[255] = (se7 > 0.0f) ? (1.0f / se7) : 0.0f;
        }
        sycl::group_barrier(sg);
        for_const<0, 16>([&](auto ic) {
            constexpr int d = decltype(ic)::value * 16;
            MatC& om = get_o(ic);
            int e = 0;
            jm::joint_matrix_apply(sg, om, [&](float& x) { x *= s_sg[248 + (e++)]; });
            if (m0 + BQ <= M) {
                jm::joint_matrix_store(
                    sg, om,
                    sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(
                        out + (static_cast<size_t>(m0) * n_heads + qh) * HD + d),
                    static_cast<size_t>(n_heads) * HD, jm::layout::row_major);
            } else {
                jm::joint_matrix_store(sg, om, s_sg_mp, 16, jm::layout::row_major);
                sycl::group_barrier(sg);
                for (int r = 0; r < BQ; ++r) {
                    if (m0 + r < M) {
                        out[(static_cast<size_t>(m0 + r) * n_heads + qh) * HD + d + lane] = s_sg[r * 16 + lane];
                    }
                }
                sycl::group_barrier(sg);
            }
        });
    }
};

// -----------------------------------------------------------------------------
// Wave-8E: Q8_0 KV FlashAttention XMX prefill (HD = 256, M >= 32).
// The Q8_0 cache (block-32 int8 + FP16 scale, written by launch_kv_write_q8 / launch_qsa_prep_qkv_q8) is
// dequantised while a 32-key tile is staged into kv_slm as FP16, sycl::half(float(q8) * float(scale)); the
// FP16 XMX DPAS code of the FP16 kernels then runs unchanged on the staged tile. HBM reads KV at ~1.06 B
// per element instead of 2 B. Index math (identical to launch_kv_write_q8 / GqaFlashDecode256SplitKernel<true>):
//   element (t, kvh, d) at q8[t * kv_dim + kvh * 256 + d]           with kv_dim  = n_kv_heads * 256
//   its scale           at sc[t * kv_blks + kvh * 8 + (d >> 5)]      with kv_blks = kv_dim >> 5
// Rows t > max_k are zero-filled (bounds-safe at any max_ctx, as the FP16 tail tile).
// VEC_STORE: two half4 SLM stores per 8-dim unit (Fa2 layout, as its FP16 tail tile) or 8 scalar half
// stores (Xmx layout, as its FP16 loader). Loads/stores go through sycl::vec::load/store on the scalar
// int8_t / sycl::half pointers (address_space_cast), never a vec-typed pointer cast (no alignment /
// strict-aliasing UB).
// -----------------------------------------------------------------------------
template <int KV_STRIDE, int BK, int N_THREADS, bool VEC_STORE>
inline void gqa_fa256_stage_tile_q8(
    sycl::half* kv_tile, const int8_t* src_q8, const sycl::half* src_sc,
    int k0, int max_k, int kv_dim, int kvh, int tid
) {
    using hf = sycl::half;
    using i8x8 = sycl::vec<int8_t, 8>;
    constexpr int HD = 256;
    constexpr int UNITS = HD / 8;  // 32 units of 8 dims per key row
    const int kv_blks = kv_dim >> 5;
    for (int idx = tid; idx < BK * UNITS; idx += N_THREADS) {
        const int tk = idx / UNITS;
        const int d8 = (idx % UNITS) * 8;
        const int kt = k0 + tk;
        hf* dst = kv_tile + tk * KV_STRIDE + d8;
        // 8 named scalars (no indexable register array -> 0 B private, hardware law #3).
        hf h0 = static_cast<hf>(0.0f), h1 = h0, h2 = h0, h3 = h0, h4 = h0, h5 = h0, h6 = h0, h7 = h0;
        if (kt <= max_k) {
            const size_t row = static_cast<size_t>(kt) * static_cast<size_t>(kv_dim) + static_cast<size_t>(kvh) * HD;
            i8x8 qv;
            qv.load(0, sycl::address_space_cast<sycl::access::address_space::global_space,
                                                sycl::access::decorated::no>(src_q8 + row + d8));
            const float sc = static_cast<float>(src_sc[static_cast<size_t>(kt) * static_cast<size_t>(kv_blks) +
                                                       static_cast<size_t>(kvh) * (HD / 32) +
                                                       static_cast<size_t>(d8 >> 5)]);
            h0 = static_cast<hf>(static_cast<float>(qv.s0()) * sc);
            h1 = static_cast<hf>(static_cast<float>(qv.s1()) * sc);
            h2 = static_cast<hf>(static_cast<float>(qv.s2()) * sc);
            h3 = static_cast<hf>(static_cast<float>(qv.s3()) * sc);
            h4 = static_cast<hf>(static_cast<float>(qv.s4()) * sc);
            h5 = static_cast<hf>(static_cast<float>(qv.s5()) * sc);
            h6 = static_cast<hf>(static_cast<float>(qv.s6()) * sc);
            h7 = static_cast<hf>(static_cast<float>(qv.s7()) * sc);
        }
        if constexpr (VEC_STORE) {
            const auto dst_lp =
                sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(dst);
            sycl::half4(h0, h1, h2, h3).store(0, dst_lp);
            sycl::half4(h4, h5, h6, h7).store(1, dst_lp);
        } else {
            dst[0] = h0; dst[1] = h1; dst[2] = h2; dst[3] = h3;
            dst[4] = h4; dst[5] = h5; dst[6] = h6; dst[7] = h7;
        }
    }
}

// Q8_0 twin of GqaFlashAttn256XmxKernel<false> (2 GQA heads x 4 D-slices per WG, 25.7 KB SLM, grf_size<256>):
// identical softmax / DPAS / writeback; only the K and V tile loaders dequantise Q8_0 into kv_slm.
template <>
struct GqaFlashAttn256XmxKernel<true> {
    static constexpr int SG = 16;
    static constexpr int NSG = 8;        // 2 GQA heads x 4 D-slices (64 dims/SG)
    static constexpr int H_WG = 2;       // 2 GQA heads per WG (sharing same kvh!)
    static constexpr int BQ = 8;         // 8 queries per WG
    static constexpr int BK = 32;        // 32 keys per K/V tile
    static constexpr int HD = 256;
    static constexpr int KV_STRIDE = 260;

    const float* Q;
    const int8_t* k_q8;
    const sycl::half* k_sc;
    const int8_t* v_q8;
    const sycl::half* v_sc;
    float* out;
    int M, pos0, n_heads, n_kv_heads, gqa_ratio;
    float scale;
    sycl::local_accessor<sycl::half, 1> kv_slm;    // 32 * 260      (16.6 KB, also Q-preload staging)
    sycl::local_accessor<float, 1>      s_slm;     // 8 * 8 * 32    (8 KB, partial S & final O store)
    sycl::local_accessor<sycl::half, 1> p_slm;     // 2 * 8 * 32    (1 KB, softmax P)
    sycl::local_accessor<float, 1>      alpha_slm; // 2 * 8         (64 B, online softmax rescale)
    sycl::local_accessor<float, 1>      inv_slm;   // 2 * 8         (64 B, final 1/sum_e)

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<256>,
            sycl::ext::oneapi::experimental::sub_group_size<16>
        };
    }

    void operator()(sycl::nd_item<2> it) const {
        namespace jm = sycl::ext::oneapi::experimental::matrix;
        using hf = sycl::half;
        using MatA = jm::joint_matrix<sycl::sub_group, hf, jm::use::a, 8, 16, jm::layout::row_major>;
        using MatB = jm::joint_matrix<sycl::sub_group, hf, jm::use::b, 16, 16, jm::layout::ext_intel_packed>;
        using MatC = jm::joint_matrix<sycl::sub_group, float, jm::use::accumulator, 8, 16>;

        auto sg = it.get_sub_group();
        const int h_grp = static_cast<int>(it.get_group(0));
        const int q_blk = static_cast<int>(it.get_group(1));
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane  = static_cast<int>(sg.get_local_linear_id());
        const int tid   = sg_id * SG + lane; // 0..127

        const int h_sub  = sg_id >> 2;       // 0 or 1
        const int d_sub  = sg_id & 3;        // 0..3 -> 64 dims/SG
        const int d_base = d_sub * 64;
        const int m0     = q_blk * BQ;
        const int qh     = h_grp * H_WG + h_sub;
        const int kvh    = qh / gqa_ratio;   // uniform across all 8 SGs!
        const int kv_dim = n_kv_heads * HD;
        const int last_m = (m0 + BQ - 1 < M) ? (m0 + BQ - 1) : (M - 1);
        const int max_k  = pos0 + last_m;

        float* s_sg = &s_slm[0] + static_cast<size_t>(sg_id) * (BQ * BK);
        auto s_sg_mp = s_slm.template get_multi_ptr<sycl::access::decorated::no>() + static_cast<size_t>(sg_id) * (BQ * BK);
        auto p_h_mp  = p_slm.template get_multi_ptr<sycl::access::decorated::no>() + static_cast<size_t>(h_sub) * (BQ * BK);
        hf* kv_tile  = &kv_slm[0];

        // 1. Preload scaled Q[8, 64] into 4 MatA registers (qa0..qa3) using kv_slm as temporary staging
        {
            hf* q_tmp = &kv_slm[0] + static_cast<size_t>(sg_id) * (BQ * 64);
            for (int r = 0; r < BQ; ++r) {
                const int mr = m0 + r;
                const float* qsrc = (mr < M) ? (Q + (static_cast<size_t>(mr) * n_heads + qh) * HD + d_base) : nullptr;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int d = j * SG + lane;
                    q_tmp[r * 64 + d] = qsrc ? static_cast<hf>(qsrc[d]) : static_cast<hf>(0.0f);
                }
            }
            sycl::group_barrier(sg);
        }
        auto q_tmp_mp = kv_slm.template get_multi_ptr<sycl::access::decorated::no>() + static_cast<size_t>(sg_id) * (BQ * 64);
        MatA qa0, qa1, qa2, qa3;
        jm::joint_matrix_load(sg, qa0, q_tmp_mp + 0,  64);
        jm::joint_matrix_load(sg, qa1, q_tmp_mp + 16, 64);
        jm::joint_matrix_load(sg, qa2, q_tmp_mp + 32, 64);
        jm::joint_matrix_load(sg, qa3, q_tmp_mp + 48, 64);
        it.barrier(sycl::access::fence_space::local_space);

        MatC oa0, oa1, oa2, oa3;
        jm::joint_matrix_fill(sg, oa0, 0.0f);
        jm::joint_matrix_fill(sg, oa1, 0.0f);
        jm::joint_matrix_fill(sg, oa2, 0.0f);
        jm::joint_matrix_fill(sg, oa3, 0.0f);

        float ms0 = -1e38f, ms1 = -1e38f, ms2 = -1e38f, ms3 = -1e38f;
        float ms4 = -1e38f, ms5 = -1e38f, ms6 = -1e38f, ms7 = -1e38f;
        float se0 = 0.0f, se1 = 0.0f, se2 = 0.0f, se3 = 0.0f;
        float se4 = 0.0f, se5 = 0.0f, se6 = 0.0f, se7 = 0.0f;

        MatB mb0, mb1;
        MatC sc0, sc1;
        jm::joint_matrix_fill(sg, mb0, static_cast<hf>(0.0f));
        jm::joint_matrix_fill(sg, mb1, static_cast<hf>(0.0f));

        // 2. Causal FlashAttention K/V tile loop (each iteration ends on a WG barrier -> kv_slm reuse is safe)
        for (int k0 = 0; k0 <= max_k; k0 += BK) {
            // 2a. Cooperative Q8_0 -> FP16 dequant load of K[k0..k0+31, kvh, 0..255] into kv_slm
            gqa_fa256_stage_tile_q8<KV_STRIDE, BK, NSG * SG, false>(kv_tile, k_q8, k_sc, k0, max_k, kv_dim, kvh, tid);
            it.barrier(sycl::access::fence_space::local_space);

            // 2b. Partial S[8, 32] over this SG's 64 dims via 8 FP16 XMX DPAS
            jm::joint_matrix_fill(sg, sc0, 0.0f);
            jm::joint_matrix_fill(sg, sc1, 0.0f);
            auto qk_step = [&](const MatA& qa, int d_off) {
                const hf* kr0 = &kv_slm[lane * KV_STRIDE + d_base + d_off];
                const hf* kr1 = &kv_slm[(16 + lane) * KV_STRIDE + d_base + d_off];
                int ei0 = 0;
                jm::joint_matrix_apply(sg, mb0, [&](hf& x) { x = kr0[ei0++]; });
                jm::joint_matrix_mad(sg, sc0, qa, mb0, sc0);
                int ei1 = 0;
                jm::joint_matrix_apply(sg, mb1, [&](hf& x) { x = kr1[ei1++]; });
                jm::joint_matrix_mad(sg, sc1, qa, mb1, sc1);
            };
            qk_step(qa0, 0);
            qk_step(qa1, 16);
            qk_step(qa2, 32);
            qk_step(qa3, 48);

            jm::joint_matrix_store(sg, sc0, s_sg_mp,      BK, jm::layout::row_major);
            jm::joint_matrix_store(sg, sc1, s_sg_mp + 16, BK, jm::layout::row_major);
            it.barrier(sycl::access::fence_space::local_space);

            // 2c. Reduce 4 D-slices + causal mask + online FP32 softmax (d_sub == 0 per head)
            if (d_sub == 0) {
                const float* s0p = &s_slm[static_cast<size_t>(h_sub * 4 + 0) * (BQ * BK)];
                const float* s1p = &s_slm[static_cast<size_t>(h_sub * 4 + 1) * (BQ * BK)];
                const float* s2p = &s_slm[static_cast<size_t>(h_sub * 4 + 2) * (BQ * BK)];
                const float* s3p = &s_slm[static_cast<size_t>(h_sub * 4 + 3) * (BQ * BK)];
                hf* p_h = &p_slm[static_cast<size_t>(h_sub) * (BQ * BK)];

                auto sm_row = [&](int r, float& ms, float& se) {
                    const int mr = m0 + r;
                    const int q_pos = pos0 + mr;
                    const bool v0 = (mr < M) && (k0 + lane <= q_pos);
                    const bool v1 = (mr < M) && (k0 + 16 + lane <= q_pos);
                    const int i0 = r * BK + lane;
                    const int i1 = r * BK + 16 + lane;
                    const float x0 = v0 ? (((s0p[i0] + s1p[i0]) + (s2p[i0] + s3p[i0])) * scale) : -1e38f;
                    const float x1 = v1 ? (((s0p[i1] + s1p[i1]) + (s2p[i1] + s3p[i1])) * scale) : -1e38f;
                    const float tmax = sycl::reduce_over_group(sg, sycl::fmax(x0, x1), sycl::maximum<float>());
                    if (tmax > -1e30f) {
                        const float nmax = (tmax > ms) ? tmax : ms;
                        const float a = (se > 0.0f) ? sycl::exp(ms - nmax) : 0.0f;
                        const float e0 = v0 ? sycl::exp(x0 - nmax) : 0.0f;
                        const float e1 = v1 ? sycl::exp(x1 - nmax) : 0.0f;
                        const float tsum = sycl::reduce_over_group(sg, e0 + e1, sycl::plus<float>());
                        se = se * a + tsum;
                        ms = nmax;
                        if (lane == 0) alpha_slm[h_sub * BQ + r] = a;
                        p_h[i0] = static_cast<hf>(e0);
                        p_h[i1] = static_cast<hf>(e1);
                    } else {
                        if (lane == 0) alpha_slm[h_sub * BQ + r] = 1.0f;
                        p_h[i0] = static_cast<hf>(0.0f);
                        p_h[i1] = static_cast<hf>(0.0f);
                    }
                };
                sm_row(0, ms0, se0); sm_row(1, ms1, se1); sm_row(2, ms2, se2); sm_row(3, ms3, se3);
                sm_row(4, ms4, se4); sm_row(5, ms5, se5); sm_row(6, ms6, se6); sm_row(7, ms7, se7);
            }
            it.barrier(sycl::access::fence_space::local_space);

            // 2d. Rescale register O accumulators & cooperatively dequant-load V -> kv_slm
            {
                const float* a_h = &alpha_slm[h_sub * BQ];
                auto rescale = [&](MatC& m) {
                    int e = 0;
                    jm::joint_matrix_apply(sg, m, [&](float& x) { x *= a_h[e++]; });
                };
                rescale(oa0); rescale(oa1); rescale(oa2); rescale(oa3);
            }
            gqa_fa256_stage_tile_q8<KV_STRIDE, BK, NSG * SG, false>(kv_tile, v_q8, v_sc, k0, max_k, kv_dim, kvh, tid);
            it.barrier(sycl::access::fence_space::local_space);

            // 2e. XMX DPAS: O[8, d_base..d_base+63] += P[8, 32] @ V[32, d_base..d_base+63]
            MatA pa0, pa1;
            jm::joint_matrix_load(sg, pa0, p_h_mp,      BK);
            jm::joint_matrix_load(sg, pa1, p_h_mp + 16, BK);
            auto pv_step = [&](MatC& oa, int d_off) {
                const int col = d_base + d_off + lane;
                int ei0 = 0;
                jm::joint_matrix_apply(sg, mb0, [&](hf& x) { x = kv_slm[(ei0++) * KV_STRIDE + col]; });
                jm::joint_matrix_mad(sg, oa, pa0, mb0, oa);
                int ei1 = 0;
                jm::joint_matrix_apply(sg, mb1, [&](hf& x) { x = kv_slm[(16 + (ei1++)) * KV_STRIDE + col]; });
                jm::joint_matrix_mad(sg, oa, pa1, mb1, oa);
            };
            pv_step(oa0, 0);
            pv_step(oa1, 16);
            pv_step(oa2, 32);
            pv_step(oa3, 48);
            it.barrier(sycl::access::fence_space::local_space);
        }

        // 3. Broadcast 1/sum_e from d_sub == 0 and writeback normalized O[8, d_base..d_base+63]
        if (d_sub == 0 && lane == 0) {
            inv_slm[h_sub * BQ + 0] = (se0 > 0.0f) ? (1.0f / se0) : 0.0f;
            inv_slm[h_sub * BQ + 1] = (se1 > 0.0f) ? (1.0f / se1) : 0.0f;
            inv_slm[h_sub * BQ + 2] = (se2 > 0.0f) ? (1.0f / se2) : 0.0f;
            inv_slm[h_sub * BQ + 3] = (se3 > 0.0f) ? (1.0f / se3) : 0.0f;
            inv_slm[h_sub * BQ + 4] = (se4 > 0.0f) ? (1.0f / se4) : 0.0f;
            inv_slm[h_sub * BQ + 5] = (se5 > 0.0f) ? (1.0f / se5) : 0.0f;
            inv_slm[h_sub * BQ + 6] = (se6 > 0.0f) ? (1.0f / se6) : 0.0f;
            inv_slm[h_sub * BQ + 7] = (se7 > 0.0f) ? (1.0f / se7) : 0.0f;
        }
        it.barrier(sycl::access::fence_space::local_space);

        const float* inv_h = &inv_slm[h_sub * BQ];
        auto store_tile = [&](MatC& oa, int d_off) {
            int e = 0;
            jm::joint_matrix_apply(sg, oa, [&](float& x) { x *= inv_h[e++]; });
            if (m0 + BQ <= M) {
                jm::joint_matrix_store(
                    sg, oa,
                    sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(
                        out + (static_cast<size_t>(m0) * n_heads + qh) * HD + d_base + d_off),
                    static_cast<size_t>(n_heads) * HD, jm::layout::row_major);
            } else {
                jm::joint_matrix_store(sg, oa, s_sg_mp, 16, jm::layout::row_major);
                sycl::group_barrier(sg);
                for (int r = 0; r < BQ; ++r) {
                    if (m0 + r < M) {
                        out[(static_cast<size_t>(m0 + r) * n_heads + qh) * HD + d_base + d_off + lane] = s_sg[r * 16 + lane];
                    }
                }
                sycl::group_barrier(sg);
            }
        };
        store_tile(oa0, 0);
        store_tile(oa1, 16);
        store_tile(oa2, 32);
        store_tile(oa3, 48);
    }
};

// Q8_0 twin of GqaFlashAttn256Fa2Kernel<false> (8 GQA heads/WG, 1 SG per full HD=256 head, 61 KB SLM,
// grf_size<256>): every tile takes the FP16 kernel's bounds-safe kv_slm path (its tail-tile code), with the
// loaders dequantising Q8_0. Barriers per 32-key tile: K staged | K reads done -> V staged | V reads done
// (before the next K overwrites kv_slm). One dequantised tile serves all 8 heads of the WG.
template <>
struct GqaFlashAttn256Fa2Kernel<true> {
    static constexpr int SG = 16;
    static constexpr int H_WG = 8;       // All 8 GQA heads per WG (sharing same kvh!)
    static constexpr int NSG = H_WG;     // 8 SGs = 128 threads/WG
    static constexpr int BQ = 8;         // 8 queries per WG
    static constexpr int BK = 32;        // 32 keys per K/V tile
    static constexpr int HD = 256;
    static constexpr int KV_STRIDE = 264; // 16B aligned + 8-half bank-conflict pad

    const float* Q;
    const int8_t* k_q8;
    const sycl::half* k_sc;
    const int8_t* v_q8;
    const sycl::half* v_sc;
    float* out;
    int M, pos0, n_heads, n_kv_heads, gqa_ratio;
    float scale;
    sycl::local_accessor<sycl::half, 1> q_slm;  // 8 * 8 * 256 (32 KB, preloaded FP16 Q)
    sycl::local_accessor<sycl::half, 1> kv_slm; // 32 * 264 (16.9 KB, dequantised K or V tile)
    sycl::local_accessor<float, 1>      s_slm;  // 8 * 8 * 32 (8 KB, per-SG S & tail O)
    sycl::local_accessor<sycl::half, 1> p_slm;  // 8 * 8 * 32 (4 KB, per-SG softmax P)

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<256>,
            sycl::ext::oneapi::experimental::sub_group_size<16>
        };
    }

    template <int I, int Lim, typename Fn>
    static inline void for_const(Fn&& fn) {
        if constexpr (I < Lim) {
            fn(std::integral_constant<int, I>{});
            for_const<I + 1, Lim>(fn);
        }
    }

    void operator()(sycl::nd_item<2> it) const {
        namespace jm = sycl::ext::oneapi::experimental::matrix;
        using hf = sycl::half;
        using MatA     = jm::joint_matrix<sycl::sub_group, hf, jm::use::a, 8, 16, jm::layout::row_major>;
        using MatB_Col = jm::joint_matrix<sycl::sub_group, hf, jm::use::b, 16, 16, jm::layout::col_major>;
        using MatB_Row = jm::joint_matrix<sycl::sub_group, hf, jm::use::b, 16, 16, jm::layout::row_major>;
        using MatC     = jm::joint_matrix<sycl::sub_group, float, jm::use::accumulator, 8, 16>;

        auto sg = it.get_sub_group();
        const int h_grp = static_cast<int>(it.get_group(0));
        const int n_q_blocks = (M + BQ - 1) / BQ;
        // LPT (Longest-Processing-Time-First) reverse causal scheduling: launch longest blocks first!
        const int q_blk = (n_q_blocks - 1) - static_cast<int>(it.get_group(1));
        const int sg_id = static_cast<int>(sg.get_group_linear_id()); // 0..7
        const int lane  = static_cast<int>(sg.get_local_linear_id()); // 0..15
        const int tid   = sg_id * SG + lane; // 0..127

        const int m0     = q_blk * BQ;
        const int qh     = h_grp * H_WG + sg_id;
        const int kvh    = qh / gqa_ratio;
        const int kv_dim = n_kv_heads * HD;
        const int last_m = (m0 + BQ - 1 < M) ? (m0 + BQ - 1) : (M - 1);
        const int max_k  = pos0 + last_m;

        // 1. Preload this SG's Q[m0..m0+7, qh, 0..255] into q_slm[sg_id] as FP16 (0 WG barriers!)
        hf* q_sg = &q_slm[0] + static_cast<size_t>(sg_id) * (BQ * HD);
        for (int r = 0; r < BQ; ++r) {
            const int mr = m0 + r;
            const float* qsrc = (mr < M) ? (Q + (static_cast<size_t>(mr) * n_heads + qh) * HD) : nullptr;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                const int d = j * SG + lane;
                q_sg[r * HD + d] = qsrc ? static_cast<hf>(qsrc[d]) : static_cast<hf>(0.0f);
            }
        }
        sycl::group_barrier(sg);

        auto q_sg_mp = q_slm.template get_multi_ptr<sycl::access::decorated::no>() + static_cast<size_t>(sg_id) * (BQ * HD);
        auto kv_mp   = kv_slm.template get_multi_ptr<sycl::access::decorated::no>();
        auto s_sg_mp = s_slm.template get_multi_ptr<sycl::access::decorated::no>() + static_cast<size_t>(sg_id) * (BQ * BK);
        auto p_sg_mp = p_slm.template get_multi_ptr<sycl::access::decorated::no>() + static_cast<size_t>(sg_id) * (BQ * BK);
        float* s_sg  = &s_slm[0] + static_cast<size_t>(sg_id) * (BQ * BK);
        hf* p_sg     = &p_slm[0] + static_cast<size_t>(sg_id) * (BQ * BK);
        hf* kv_tile  = &kv_slm[0];

        // 16 register MatC accumulators covering ALL 256 dims of O[8, 256] (128 GRFs)
        MatC o0, o1, o2, o3, o4, o5, o6, o7, o8, o9, o10, o11, o12, o13, o14, o15;
        auto get_o = [&](auto idx) -> MatC& {
            constexpr int I = decltype(idx)::value;
            if constexpr (I == 0) return o0;   else if constexpr (I == 1) return o1;
            else if constexpr (I == 2) return o2;  else if constexpr (I == 3) return o3;
            else if constexpr (I == 4) return o4;  else if constexpr (I == 5) return o5;
            else if constexpr (I == 6) return o6;  else if constexpr (I == 7) return o7;
            else if constexpr (I == 8) return o8;  else if constexpr (I == 9) return o9;
            else if constexpr (I == 10) return o10; else if constexpr (I == 11) return o11;
            else if constexpr (I == 12) return o12; else if constexpr (I == 13) return o13;
            else if constexpr (I == 14) return o14; else return o15;
        };
        for_const<0, 16>([&](auto ic) { jm::joint_matrix_fill(sg, get_o(ic), 0.0f); });

        float ms0 = -1e38f, ms1 = -1e38f, ms2 = -1e38f, ms3 = -1e38f;
        float ms4 = -1e38f, ms5 = -1e38f, ms6 = -1e38f, ms7 = -1e38f;
        float se0 = 0.0f, se1 = 0.0f, se2 = 0.0f, se3 = 0.0f;
        float se4 = 0.0f, se5 = 0.0f, se6 = 0.0f, se7 = 0.0f;

        for (int k0 = 0; k0 <= max_k; k0 += BK) {
            // kv_slm still holds the previous V tile: wait until every SG finished its P @ V reads.
            if (k0 > 0) it.barrier(sycl::access::fence_space::local_space);

            // 2a-b. Dequantise K[k0..k0+31] into kv_slm, then S[8, 32] = Q[8, 256] @ K^T[256, 32]
            gqa_fa256_stage_tile_q8<KV_STRIDE, BK, NSG * SG, true>(kv_tile, k_q8, k_sc, k0, max_k, kv_dim, kvh, tid);
            it.barrier(sycl::access::fence_space::local_space);
            MatC sc0, sc1;
            jm::joint_matrix_fill(sg, sc0, 0.0f);
            jm::joint_matrix_fill(sg, sc1, 0.0f);
            for (int d = 0; d < HD; d += 16) {
                MatA qa;
                MatB_Col kb;
                jm::joint_matrix_load(sg, qa, q_sg_mp + d,              HD);
                jm::joint_matrix_load(sg, kb, kv_mp + d,                KV_STRIDE);
                jm::joint_matrix_mad(sg, sc0, qa, kb, sc0);
                jm::joint_matrix_load(sg, kb, kv_mp + 16 * KV_STRIDE + d, KV_STRIDE);
                jm::joint_matrix_mad(sg, sc1, qa, kb, sc1);
            }
            jm::joint_matrix_store(sg, sc0, s_sg_mp,      BK, jm::layout::row_major);
            jm::joint_matrix_store(sg, sc1, s_sg_mp + 16, BK, jm::layout::row_major);
            sycl::group_barrier(sg);

            // 2c. Per-SG parallel online softmax (ALL 8 SGs execute in parallel, 0 WG barriers!)
            float al0, al1, al2, al3, al4, al5, al6, al7;
            auto sm_row = [&](int r, float& ms, float& se, float& al_out) {
                const int mr = m0 + r;
                const int q_pos = pos0 + mr;
                const bool v0 = (mr < M) && (k0 + lane <= q_pos);
                const bool v1 = (mr < M) && (k0 + 16 + lane <= q_pos);
                const int i0 = r * BK + lane;
                const int i1 = r * BK + 16 + lane;
                const float x0 = v0 ? (s_sg[i0] * scale) : -1e38f;
                const float x1 = v1 ? (s_sg[i1] * scale) : -1e38f;
                const float tmax = sycl::reduce_over_group(sg, sycl::fmax(x0, x1), sycl::maximum<float>());
                if (tmax > -1e30f) {
                    const float nmax = (tmax > ms) ? tmax : ms;
                    const float a = (se > 0.0f) ? sycl::exp(ms - nmax) : 0.0f;
                    const float e0 = v0 ? sycl::exp(x0 - nmax) : 0.0f;
                    const float e1 = v1 ? sycl::exp(x1 - nmax) : 0.0f;
                    const float tsum = sycl::reduce_over_group(sg, e0 + e1, sycl::plus<float>());
                    se = se * a + tsum;
                    ms = nmax;
                    al_out = a;
                    p_sg[i0] = static_cast<hf>(e0);
                    p_sg[i1] = static_cast<hf>(e1);
                } else {
                    al_out = 1.0f;
                    p_sg[i0] = static_cast<hf>(0.0f);
                    p_sg[i1] = static_cast<hf>(0.0f);
                }
            };
            sm_row(0, ms0, se0, al0); sm_row(1, ms1, se1, al1); sm_row(2, ms2, se2, al2); sm_row(3, ms3, se3, al3);
            sm_row(4, ms4, se4, al4); sm_row(5, ms5, se5, al5); sm_row(6, ms6, se6, al6); sm_row(7, ms7, se7, al7);
            sycl::group_barrier(sg);

            // Rescale all 16 O tiles in registers (stage al0..al7 in s_sg[0..7] for 0 B private_size!)
            const bool need_rescale = (al0 != 1.0f) || (al1 != 1.0f) || (al2 != 1.0f) || (al3 != 1.0f)
                                   || (al4 != 1.0f) || (al5 != 1.0f) || (al6 != 1.0f) || (al7 != 1.0f);
            if (need_rescale) {
                if (lane == 0) {
                    s_sg[0] = al0; s_sg[1] = al1; s_sg[2] = al2; s_sg[3] = al3;
                    s_sg[4] = al4; s_sg[5] = al5; s_sg[6] = al6; s_sg[7] = al7;
                }
                sycl::group_barrier(sg);
                for_const<0, 16>([&](auto ic) {
                    int e = 0;
                    jm::joint_matrix_apply(sg, get_o(ic), [&](float& x) { x *= s_sg[e++]; });
                });
            }

            // 2d-e. Dequantise V[k0..k0+31] into kv_slm (after every SG's K reads), then O += P @ V
            MatA pa0, pa1;
            jm::joint_matrix_load(sg, pa0, p_sg_mp,      BK);
            jm::joint_matrix_load(sg, pa1, p_sg_mp + 16, BK);
            it.barrier(sycl::access::fence_space::local_space);
            gqa_fa256_stage_tile_q8<KV_STRIDE, BK, NSG * SG, true>(kv_tile, v_q8, v_sc, k0, max_k, kv_dim, kvh, tid);
            it.barrier(sycl::access::fence_space::local_space);
            for_const<0, 16>([&](auto ic) {
                constexpr int d = decltype(ic)::value * 16;
                MatC& om = get_o(ic);
                MatB_Row vb;
                jm::joint_matrix_load(sg, vb, kv_mp + d,                  KV_STRIDE);
                jm::joint_matrix_mad(sg, om, pa0, vb, om);
                jm::joint_matrix_load(sg, vb, kv_mp + 16 * KV_STRIDE + d, KV_STRIDE);
                jm::joint_matrix_mad(sg, om, pa1, vb, om);
            });
        }

        // 3. Final normalize & writeback O[8, 256] (stage inv[0..7] at s_sg[248..255] for 0 B private_size!)
        if (lane == 0) {
            s_sg[248] = (se0 > 0.0f) ? (1.0f / se0) : 0.0f;
            s_sg[249] = (se1 > 0.0f) ? (1.0f / se1) : 0.0f;
            s_sg[250] = (se2 > 0.0f) ? (1.0f / se2) : 0.0f;
            s_sg[251] = (se3 > 0.0f) ? (1.0f / se3) : 0.0f;
            s_sg[252] = (se4 > 0.0f) ? (1.0f / se4) : 0.0f;
            s_sg[253] = (se5 > 0.0f) ? (1.0f / se5) : 0.0f;
            s_sg[254] = (se6 > 0.0f) ? (1.0f / se6) : 0.0f;
            s_sg[255] = (se7 > 0.0f) ? (1.0f / se7) : 0.0f;
        }
        sycl::group_barrier(sg);
        for_const<0, 16>([&](auto ic) {
            constexpr int d = decltype(ic)::value * 16;
            MatC& om = get_o(ic);
            int e = 0;
            jm::joint_matrix_apply(sg, om, [&](float& x) { x *= s_sg[248 + (e++)]; });
            if (m0 + BQ <= M) {
                jm::joint_matrix_store(
                    sg, om,
                    sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(
                        out + (static_cast<size_t>(m0) * n_heads + qh) * HD + d),
                    static_cast<size_t>(n_heads) * HD, jm::layout::row_major);
            } else {
                jm::joint_matrix_store(sg, om, s_sg_mp, 16, jm::layout::row_major);
                sycl::group_barrier(sg);
                for (int r = 0; r < BQ; ++r) {
                    if (m0 + r < M) {
                        out[(static_cast<size_t>(m0 + r) * n_heads + qh) * HD + d + lane] = s_sg[r * 16 + lane];
                    }
                }
                sycl::group_barrier(sg);
            }
        });
    }
};

// Dense GQA XMX FlashAttention prefill (HD = 256, M >= 32). Q8_KV = false reads k_f16/v_f16 exactly as before
// Wave-8E; Q8_KV = true reads the Q8_0 cache (k_q8/k_sc/v_q8/v_sc) through the dequantising twins above.
// Same kernel family choice for both: FA2 (8 heads/WG) when gqa == 8, else the 2-head XMX kernel.
template <bool Q8_KV>
inline void launch_gqa_flash_attn_256_xmx(
    sycl::queue& q,
    const float* Q, const sycl::half* k_f16, const sycl::half* v_f16,
    const int8_t* k_q8, const sycl::half* k_sc, const int8_t* v_q8, const sycl::half* v_sc,
    float* out, int M, int pos0, int n_heads, int n_kv_heads, float scale
) {
    (void)k_f16; (void)v_f16; (void)k_q8; (void)k_sc; (void)v_q8; (void)v_sc;
    const int gqa_ratio = n_heads / n_kv_heads;
    static const bool use_fa2 = env_flag("B70_FA2_XMX", true);
    if (use_fa2 && M >= 32) {
        sycl::event ev_fa2;
        if (try_launch_esimd_fa2_256<Q8_KV>(q, Q, k_f16, v_f16, k_q8, k_sc, v_q8, v_sc,
                                            out, M, pos0, n_heads, n_kv_heads, scale, &ev_fa2,
                                            kernel_plan::fa2_esimd_enabled<Q8_KV>())) {
            prof_emit(std::move(ev_fa2));
            return;
        }
    }
    if (use_fa2 && M >= 32 && (gqa_ratio == 8) && (n_heads % 8) == 0) {
        using KType = GqaFlashAttn256Fa2Kernel<Q8_KV>;
        const int n_h_groups = n_heads / KType::H_WG;
        const int n_q_blocks = (M + KType::BQ - 1) / KType::BQ;
        prof_emit(q.submit([&](sycl::handler& h) {
            sycl::local_accessor<sycl::half, 1> q_slm(KType::NSG * KType::BQ * KType::HD, h);
            sycl::local_accessor<sycl::half, 1> kv_slm(KType::BK * KType::KV_STRIDE, h);
            sycl::local_accessor<float, 1>      s_slm(KType::NSG * KType::BQ * KType::BK, h);
            sycl::local_accessor<sycl::half, 1> p_slm(KType::NSG * KType::BQ * KType::BK, h);
            const sycl::nd_range<2> nr(sycl::range<2>(static_cast<size_t>(n_h_groups),
                                                      static_cast<size_t>(n_q_blocks) * KType::NSG * KType::SG),
                                       sycl::range<2>(1, KType::NSG * KType::SG));
            if constexpr (Q8_KV) {
                h.parallel_for(nr, KType{Q, k_q8, k_sc, v_q8, v_sc, out, M, pos0, n_heads, n_kv_heads, gqa_ratio, scale,
                                         q_slm, kv_slm, s_slm, p_slm});
            } else {
                h.parallel_for(nr, KType{Q, k_f16, v_f16, out, M, pos0, n_heads, n_kv_heads, gqa_ratio, scale,
                                         q_slm, kv_slm, s_slm, p_slm});
            }
        }));
        return;
    }
    using KType = GqaFlashAttn256XmxKernel<Q8_KV>;
    const int n_h_groups = n_heads / KType::H_WG;
    const int n_q_blocks = (M + KType::BQ - 1) / KType::BQ;
    prof_emit(q.submit([&](sycl::handler& h) {
        sycl::local_accessor<sycl::half, 1> kv_slm(KType::BK * KType::KV_STRIDE, h);
        sycl::local_accessor<float, 1>      s_slm(KType::NSG * KType::BQ * KType::BK, h);
        sycl::local_accessor<sycl::half, 1> p_slm(KType::H_WG * KType::BQ * KType::BK, h);
        sycl::local_accessor<float, 1>      alpha_slm(KType::H_WG * KType::BQ, h);
        sycl::local_accessor<float, 1>      inv_slm(KType::H_WG * KType::BQ, h);
        const sycl::nd_range<2> nr(sycl::range<2>(static_cast<size_t>(n_h_groups),
                                                  static_cast<size_t>(n_q_blocks) * KType::NSG * KType::SG),
                                   sycl::range<2>(1, KType::NSG * KType::SG));
        if constexpr (Q8_KV) {
            h.parallel_for(nr, KType{Q, k_q8, k_sc, v_q8, v_sc, out, M, pos0, n_heads, n_kv_heads, gqa_ratio, scale,
                                     kv_slm, s_slm, p_slm, alpha_slm, inv_slm});
        } else {
            h.parallel_for(nr, KType{Q, k_f16, v_f16, out, M, pos0, n_heads, n_kv_heads, gqa_ratio, scale,
                                     kv_slm, s_slm, p_slm, alpha_slm, inv_slm});
        }
    }));
}

// FP16-KV form (pre-Wave-8E signature).
inline void launch_gqa_flash_attn_256_xmx(
    sycl::queue& q,
    const float* Q, const sycl::half* k_f16, const sycl::half* v_f16,
    float* out, int M, int pos0, int n_heads, int n_kv_heads, float scale
) {
    launch_gqa_flash_attn_256_xmx<false>(q, Q, k_f16, v_f16, nullptr, nullptr, nullptr, nullptr,
                                         out, M, pos0, n_heads, n_kv_heads, scale);
}

// -----------------------------------------------------------------------------
// High-Occupancy GQA-8 / GQA-4 L1-Shared Split-K FlashDecoding for HD=256 (FP16 & Q8_0 KV)
// - 8 GQA query heads/WG on 1x/2x (gqa%8==0) or 4 GQA heads/WG on 4x (gqa%4==0) share the EXACT same kvh
//   in Xe2 L1 cache -> theoretical minimum 1x L2/VRAM K+V traffic!
// - ZERO SLM, ZERO workgroup barriers, 128-bit coalesced half8 / 64-bit int8x8 loads -> 0 B spill / 0 B private!
// - V vector loads overlapped ahead of reduce_over_group + exp; 0-ULP exact uniform `score > max_s` cuts exp()
//   and accumulator muls in HALF (1 exp/token instead of 2)!
// - Dynamic Split-K across kv_len fills all 40 Xe2 cores on 1x (H=16), 2x (H=8), AND 4x TP=4 (H=4)!
// - When n_splits == 1, writes directly to `out` in ONE single kernel launch.
// -----------------------------------------------------------------------------
// fd256_block_size (the split size, a pure function of seq_len) is defined in the host-safe section above.

// Wave-8I TREE = true (DDTree verify): row m sits at logical position pos0 + depth(m) (its split grid is the one a
// serial decode at that position uses) and a key at logical position t >= pos0 is read from the physical slot of
// m's ancestor at depth t - pos0. Same per-key arithmetic, same split boundaries -> 0 ULP vs serial decode.
template <bool Q8_KV, int NSG, bool TREE = false>
struct GqaFlashDecode256SplitKernel {
    static constexpr int SG = 16;
    static constexpr int HD = 256;

    const float* Q;
    const sycl::half* k_f16;
    const sycl::half* v_f16;
    const int8_t* k_q8;
    const sycl::half* k_sc;
    const int8_t* v_q8;
    const sycl::half* v_sc;
    float* part_o;      // [M * n_heads * n_splits * HD] when n_splits > 1, else unused
    float* part_ms;     // [M * n_heads * n_splits * 2]  when n_splits > 1, else unused
    float* out;         // [M * n_heads * HD]            used directly when n_splits == 1
    int M, pos0, n_heads, n_kv_heads, gqa_ratio, n_h_groups, n_splits;
    float scale;
    DdTreePlan tree{};

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>
        };
    }

    void operator()(sycl::nd_item<1> it) const {
        using f4  = sycl::vec<float, 4>;
        using h8  = sycl::vec<sycl::half, 8>;
        using i88 = sycl::vec<int8_t, 8>;

        auto sg = it.get_sub_group();
        const int wg_id = static_cast<int>(it.get_group(0));
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane  = static_cast<int>(sg.get_local_linear_id());

        const int sp    = wg_id % n_splits;
        const int tmp   = wg_id / n_splits;
        const int h_grp = tmp % n_h_groups;
        const int m     = tmp / n_h_groups;

        const int qh  = h_grp * NSG + sg_id;
        const int kvh = qh / gqa_ratio;
        const int kv_dim  = n_kv_heads * HD;
        const int kv_blks = kv_dim >> 5;
        const int hd_blks = HD >> 5;
        int row_off = m;
        [[maybe_unused]] uint32_t anc_m = 0u;
        if constexpr (TREE) {
            row_off = ddt_depth(tree, m);
            anc_m = ddt_anc(tree, m);
        }
        const int seq_len = pos0 + row_off + 1;

        const int blk  = (n_splits == 1) ? seq_len : fd256_block_size(seq_len);
        const int t_lo = sp * blk;
        const int t_hi = (t_lo + blk < seq_len) ? (t_lo + blk) : seq_len;

        const size_t head_idx = static_cast<size_t>(m) * static_cast<size_t>(n_heads) + static_cast<size_t>(qh);
        if (t_lo >= t_hi && n_splits > 1) {
            if (lane == 0) {
                const size_t sp_idx = head_idx * static_cast<size_t>(n_splits) + static_cast<size_t>(sp);
                part_ms[sp_idx * 2 + 0] = -1e38f;
                part_ms[sp_idx * 2 + 1] = 0.0f;
            }
            return;
        }
        const int d0 = lane * 8;
        const int d1 = 128 + lane * 8;

        const float* qptr = Q + head_idx * HD;
        const f4 q0 = *reinterpret_cast<const f4*>(qptr + d0);
        const f4 q1 = *reinterpret_cast<const f4*>(qptr + d0 + 4);
        const f4 q2 = *reinterpret_cast<const f4*>(qptr + d1);
        const f4 q3 = *reinterpret_cast<const f4*>(qptr + d1 + 4);

        f4 a0(0.0f), a1(0.0f), a2(0.0f), a3(0.0f);
        float max_s = -1e38f;
        float sum_e = 0.0f;

        const int blk0 = lane >> 2;
        const int blk1 = 4 + (lane >> 2);

        for (int t = t_lo; t < t_hi; ++t) {
            size_t tg = static_cast<size_t>(t);
            if constexpr (TREE) {
                if (t >= pos0) tg = static_cast<size_t>(pos0 + ddt_anc_at_depth(anc_m, t - pos0));
            }
            const size_t kv_off = tg * static_cast<size_t>(kv_dim) + static_cast<size_t>(kvh) * HD;
            if constexpr (!Q8_KV) {
                const sycl::half* kp = k_f16 + kv_off;
                const h8 k0 = *reinterpret_cast<const h8*>(kp + d0);
                const h8 k1 = *reinterpret_cast<const h8*>(kp + d1);
                const float dot =
                    (q0[0] * static_cast<float>(k0[0]) + q0[1] * static_cast<float>(k0[1]) +
                     q0[2] * static_cast<float>(k0[2]) + q0[3] * static_cast<float>(k0[3])) +
                    (q1[0] * static_cast<float>(k0[4]) + q1[1] * static_cast<float>(k0[5]) +
                     q1[2] * static_cast<float>(k0[6]) + q1[3] * static_cast<float>(k0[7])) +
                    (q2[0] * static_cast<float>(k1[0]) + q2[1] * static_cast<float>(k1[1]) +
                     q2[2] * static_cast<float>(k1[2]) + q2[3] * static_cast<float>(k1[3])) +
                    (q3[0] * static_cast<float>(k1[4]) + q3[1] * static_cast<float>(k1[5]) +
                     q3[2] * static_cast<float>(k1[6]) + q3[3] * static_cast<float>(k1[7]));

                // Issue V loads BEFORE reduce_over_group + exp() to hide memory latency!
                const sycl::half* vp = v_f16 + kv_off;
                const h8 v0 = *reinterpret_cast<const h8*>(vp + d0);
                const h8 v1 = *reinterpret_cast<const h8*>(vp + d1);

                const float score = sycl::reduce_over_group(sg, dot, sycl::plus<float>()) * scale;
                // Uniform across all 16 lanes: 0-ULP exact 1-exp fast path!
                if (score > max_s) {
                    const float alpha = (sum_e > 0.0f) ? sycl::exp(max_s - score) : 0.0f;
                    sum_e = sum_e * alpha + 1.0f;
                    max_s = score;
                    a0[0] = a0[0] * alpha + static_cast<float>(v0[0]);
                    a0[1] = a0[1] * alpha + static_cast<float>(v0[1]);
                    a0[2] = a0[2] * alpha + static_cast<float>(v0[2]);
                    a0[3] = a0[3] * alpha + static_cast<float>(v0[3]);
                    a1[0] = a1[0] * alpha + static_cast<float>(v0[4]);
                    a1[1] = a1[1] * alpha + static_cast<float>(v0[5]);
                    a1[2] = a1[2] * alpha + static_cast<float>(v0[6]);
                    a1[3] = a1[3] * alpha + static_cast<float>(v0[7]);
                    a2[0] = a2[0] * alpha + static_cast<float>(v1[0]);
                    a2[1] = a2[1] * alpha + static_cast<float>(v1[1]);
                    a2[2] = a2[2] * alpha + static_cast<float>(v1[2]);
                    a2[3] = a2[3] * alpha + static_cast<float>(v1[3]);
                    a3[0] = a3[0] * alpha + static_cast<float>(v1[4]);
                    a3[1] = a3[1] * alpha + static_cast<float>(v1[5]);
                    a3[2] = a3[2] * alpha + static_cast<float>(v1[6]);
                    a3[3] = a3[3] * alpha + static_cast<float>(v1[7]);
                } else {
                    const float beta = sycl::exp(score - max_s);
                    sum_e += beta;
                    a0[0] += beta * static_cast<float>(v0[0]);
                    a0[1] += beta * static_cast<float>(v0[1]);
                    a0[2] += beta * static_cast<float>(v0[2]);
                    a0[3] += beta * static_cast<float>(v0[3]);
                    a1[0] += beta * static_cast<float>(v0[4]);
                    a1[1] += beta * static_cast<float>(v0[5]);
                    a1[2] += beta * static_cast<float>(v0[6]);
                    a1[3] += beta * static_cast<float>(v0[7]);
                    a2[0] += beta * static_cast<float>(v1[0]);
                    a2[1] += beta * static_cast<float>(v1[1]);
                    a2[2] += beta * static_cast<float>(v1[2]);
                    a2[3] += beta * static_cast<float>(v1[3]);
                    a3[0] += beta * static_cast<float>(v1[4]);
                    a3[1] += beta * static_cast<float>(v1[5]);
                    a3[2] += beta * static_cast<float>(v1[6]);
                    a3[3] += beta * static_cast<float>(v1[7]);
                }
            } else {
                const int8_t* kp = k_q8 + kv_off;
                const sycl::half* ksp = k_sc + tg * static_cast<size_t>(kv_blks) + static_cast<size_t>(kvh) * hd_blks;
                const float ks0 = static_cast<float>(ksp[blk0]);
                const float ks1 = static_cast<float>(ksp[blk1]);
                const i88 k0 = *reinterpret_cast<const i88*>(kp + d0);
                const i88 k1 = *reinterpret_cast<const i88*>(kp + d1);
                const float dot =
                    (q0[0] * (ks0 * static_cast<float>(k0[0])) + q0[1] * (ks0 * static_cast<float>(k0[1])) +
                     q0[2] * (ks0 * static_cast<float>(k0[2])) + q0[3] * (ks0 * static_cast<float>(k0[3]))) +
                    (q1[0] * (ks0 * static_cast<float>(k0[4])) + q1[1] * (ks0 * static_cast<float>(k0[5])) +
                     q1[2] * (ks0 * static_cast<float>(k0[6])) + q1[3] * (ks0 * static_cast<float>(k0[7]))) +
                    (q2[0] * (ks1 * static_cast<float>(k1[0])) + q2[1] * (ks1 * static_cast<float>(k1[1])) +
                     q2[2] * (ks1 * static_cast<float>(k1[2])) + q2[3] * (ks1 * static_cast<float>(k1[3]))) +
                    (q3[0] * (ks1 * static_cast<float>(k1[4])) + q3[1] * (ks1 * static_cast<float>(k1[5])) +
                     q3[2] * (ks1 * static_cast<float>(k1[6])) + q3[3] * (ks1 * static_cast<float>(k1[7])));

                const int8_t* vp = v_q8 + kv_off;
                const sycl::half* vsp = v_sc + tg * static_cast<size_t>(kv_blks) + static_cast<size_t>(kvh) * hd_blks;
                const float vs0 = static_cast<float>(vsp[blk0]);
                const float vs1 = static_cast<float>(vsp[blk1]);
                const i88 v0 = *reinterpret_cast<const i88*>(vp + d0);
                const i88 v1 = *reinterpret_cast<const i88*>(vp + d1);

                const float score = sycl::reduce_over_group(sg, dot, sycl::plus<float>()) * scale;
                if (score > max_s) {
                    const float alpha = (sum_e > 0.0f) ? sycl::exp(max_s - score) : 0.0f;
                    sum_e = sum_e * alpha + 1.0f;
                    max_s = score;
                    a0[0] = a0[0] * alpha + (vs0 * static_cast<float>(v0[0]));
                    a0[1] = a0[1] * alpha + (vs0 * static_cast<float>(v0[1]));
                    a0[2] = a0[2] * alpha + (vs0 * static_cast<float>(v0[2]));
                    a0[3] = a0[3] * alpha + (vs0 * static_cast<float>(v0[3]));
                    a1[0] = a1[0] * alpha + (vs0 * static_cast<float>(v0[4]));
                    a1[1] = a1[1] * alpha + (vs0 * static_cast<float>(v0[5]));
                    a1[2] = a1[2] * alpha + (vs0 * static_cast<float>(v0[6]));
                    a1[3] = a1[3] * alpha + (vs0 * static_cast<float>(v0[7]));
                    a2[0] = a2[0] * alpha + (vs1 * static_cast<float>(v1[0]));
                    a2[1] = a2[1] * alpha + (vs1 * static_cast<float>(v1[1]));
                    a2[2] = a2[2] * alpha + (vs1 * static_cast<float>(v1[2]));
                    a2[3] = a2[3] * alpha + (vs1 * static_cast<float>(v1[3]));
                    a3[0] = a3[0] * alpha + (vs1 * static_cast<float>(v1[4]));
                    a3[1] = a3[1] * alpha + (vs1 * static_cast<float>(v1[5]));
                    a3[2] = a3[2] * alpha + (vs1 * static_cast<float>(v1[6]));
                    a3[3] = a3[3] * alpha + (vs1 * static_cast<float>(v1[7]));
                } else {
                    const float beta = sycl::exp(score - max_s);
                    sum_e += beta;
                    a0[0] += beta * (vs0 * static_cast<float>(v0[0]));
                    a0[1] += beta * (vs0 * static_cast<float>(v0[1]));
                    a0[2] += beta * (vs0 * static_cast<float>(v0[2]));
                    a0[3] += beta * (vs0 * static_cast<float>(v0[3]));
                    a1[0] += beta * (vs0 * static_cast<float>(v0[4]));
                    a1[1] += beta * (vs0 * static_cast<float>(v0[5]));
                    a1[2] += beta * (vs0 * static_cast<float>(v0[6]));
                    a1[3] += beta * (vs0 * static_cast<float>(v0[7]));
                    a2[0] += beta * (vs1 * static_cast<float>(v1[0]));
                    a2[1] += beta * (vs1 * static_cast<float>(v1[1]));
                    a2[2] += beta * (vs1 * static_cast<float>(v1[2]));
                    a2[3] += beta * (vs1 * static_cast<float>(v1[3]));
                    a3[0] += beta * (vs1 * static_cast<float>(v1[4]));
                    a3[1] += beta * (vs1 * static_cast<float>(v1[5]));
                    a3[2] += beta * (vs1 * static_cast<float>(v1[6]));
                    a3[3] += beta * (vs1 * static_cast<float>(v1[7]));
                }
            }
        }

        if (n_splits == 1) {
            const float inv = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
            float* optr = out + head_idx * HD;
            *reinterpret_cast<f4*>(optr + d0)     = a0 * inv;
            *reinterpret_cast<f4*>(optr + d0 + 4) = a1 * inv;
            *reinterpret_cast<f4*>(optr + d1)     = a2 * inv;
            *reinterpret_cast<f4*>(optr + d1 + 4) = a3 * inv;
        } else {
            const size_t sp_idx = head_idx * static_cast<size_t>(n_splits) + static_cast<size_t>(sp);
            float* pptr = part_o + sp_idx * HD;
            *reinterpret_cast<f4*>(pptr + d0)     = a0;
            *reinterpret_cast<f4*>(pptr + d0 + 4) = a1;
            *reinterpret_cast<f4*>(pptr + d1)     = a2;
            *reinterpret_cast<f4*>(pptr + d1 + 4) = a3;
            if (lane == 0) {
                part_ms[sp_idx * 2 + 0] = max_s;
                part_ms[sp_idx * 2 + 1] = sum_e;
            }
        }
    }
};

template <bool MAX16>
struct GqaFlashDecode256ReduceKernel {
    static constexpr int SG = 16;
    static constexpr int HD = 256;

    const float* part_o;
    const float* part_ms;
    float* out;
    int n_splits;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>
        };
    }

    void operator()(sycl::nd_item<1> it) const {
        using f4 = sycl::vec<float, 4>;
        auto sg = it.get_sub_group();
        const size_t head_idx = static_cast<size_t>(it.get_group(0));
        const int lane = static_cast<int>(sg.get_local_linear_id());

        const float* ms_base = part_ms + head_idx * static_cast<size_t>(n_splits) * 2;
        float m0 = -1e38f, se0 = 0.0f;
        if (lane < n_splits) {
            m0  = ms_base[lane * 2 + 0];
            se0 = ms_base[lane * 2 + 1];
        }
        const float lm0 = (se0 > 0.0f) ? m0 : -1e38f;

        float m1 = -1e38f, se1 = 0.0f;
        float g_max = lm0;
        if constexpr (!MAX16) {
            if (lane + 16 < n_splits) {
                m1  = ms_base[(lane + 16) * 2 + 0];
                se1 = ms_base[(lane + 16) * 2 + 1];
            }
            const float lm1 = (se1 > 0.0f) ? m1 : -1e38f;
            if (lm1 > g_max) g_max = lm1;
        }
        g_max = sycl::reduce_over_group(sg, g_max, sycl::maximum<float>());

        const float w0 = (se0 > 0.0f) ? sycl::exp(m0 - g_max) : 0.0f;
        float w1 = 0.0f;
        float my_sum = se0 * w0;
        if constexpr (!MAX16) {
            w1 = (se1 > 0.0f) ? sycl::exp(m1 - g_max) : 0.0f;
            my_sum += se1 * w1;
        }
        const float g_sum = sycl::reduce_over_group(sg, my_sum, sycl::plus<float>());
        const float inv = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;

        const int d0 = lane * 8;
        const int d1 = 128 + lane * 8;
        f4 a0(0.0f), a1(0.0f), a2(0.0f), a3(0.0f);
        const float* po_base = part_o + head_idx * static_cast<size_t>(n_splits) * HD;

        for (int s = 0; s < n_splits; ++s) {
            float ws;
            if constexpr (MAX16) {
                ws = sycl::select_from_group(sg, w0, static_cast<uint32_t>(s));
            } else {
                ws = (s < 16)
                    ? sycl::select_from_group(sg, w0, static_cast<uint32_t>(s))
                    : sycl::select_from_group(sg, w1, static_cast<uint32_t>(s - 16));
            }
            if (ws == 0.0f) continue;
            const float* pp = po_base + static_cast<size_t>(s) * HD;
            a0 += (*reinterpret_cast<const f4*>(pp + d0))     * ws;
            a1 += (*reinterpret_cast<const f4*>(pp + d0 + 4)) * ws;
            a2 += (*reinterpret_cast<const f4*>(pp + d1))     * ws;
            a3 += (*reinterpret_cast<const f4*>(pp + d1 + 4)) * ws;
        }

        float* optr = out + head_idx * HD;
        *reinterpret_cast<f4*>(optr + d0)     = a0 * inv;
        *reinterpret_cast<f4*>(optr + d0 + 4) = a1 * inv;
        *reinterpret_cast<f4*>(optr + d1)     = a2 * inv;
        *reinterpret_cast<f4*>(optr + d1 + 4) = a3 * inv;
    }
};

template <bool Q8_KV, int NSG, bool TREE = false>
inline void launch_gqa_flash_decode_256_nsg(
    sycl::queue& q, const float* Q,
    const sycl::half* k_f16, const sycl::half* v_f16,
    const int8_t* k_q8, const sycl::half* k_sc,
    const int8_t* v_q8, const sycl::half* v_sc,
    float* out, float* split_scratch, size_t split_scratch_floats,
    int M, int pos0, int n_heads, int n_kv_heads, float scale,
    [[maybe_unused]] DdTreePlan tree = DdTreePlan{}
) {
    using SplitK = GqaFlashDecode256SplitKernel<Q8_KV, NSG, TREE>;

    const int gqa_ratio  = n_heads / n_kv_heads;
    const int n_h_groups = n_heads / NSG;
    const int base_wgs   = M * n_h_groups;

    // Compute exact M-invariant grid n_splits = max_m ceil(seq_len(m) / fd256_block_size(seq_len(m)))
    int n_splits = 1;
    for (int m = 0; m < M; ++m) {
        int row_off = m;
        if constexpr (TREE) row_off = ddt_depth(tree, m);
        const int sl = pos0 + row_off + 1;
        const int b  = fd256_block_size(sl);
        const int sp = (sl + b - 1) / b;
        if (sp > n_splits) n_splits = sp;
    }
    if (n_splits > 32) n_splits = 32;

    if (n_splits > 1) {
        const size_t row_need = static_cast<size_t>(n_heads) * static_cast<size_t>(n_splits) * (256u + 2u);
        const size_t need = static_cast<size_t>(M) * row_need;
        if (split_scratch != nullptr && split_scratch_floats < need) {
            if constexpr (!TREE) {
                if (detail::verify_mode_flag() && M > 1 &&
                    split_scratch_floats >= static_cast<size_t>(n_heads) * 2u * (256u + 2u)) {
                    const int chunk_m = (split_scratch_floats >= row_need)
                        ? std::max(1, static_cast<int>(split_scratch_floats / row_need))
                        : 1;
                    for (int off = 0; off < M; off += chunk_m) {
                        const int sub_m = std::min(chunk_m, M - off);
                        launch_gqa_flash_decode_256_nsg<Q8_KV, NSG, false>(
                            q, Q + static_cast<size_t>(off) * n_heads * 256u,
                            k_f16, v_f16, k_q8, k_sc, v_q8, v_sc,
                            out + static_cast<size_t>(off) * n_heads * 256u,
                            split_scratch, split_scratch_floats,
                            sub_m, pos0 + off, n_heads, n_kv_heads, scale);
                    }
                    return;
                }
            }
            n_splits = 1;
        } else if (split_scratch == nullptr) {
            n_splits = 1;
        }
    }

    const size_t part_o_floats = static_cast<size_t>(M) * static_cast<size_t>(n_heads) * static_cast<size_t>(n_splits) * 256u;
    float* part_o  = (n_splits > 1) ? split_scratch : nullptr;
    float* part_ms = (n_splits > 1) ? (split_scratch + part_o_floats) : nullptr;

    const size_t total_wgs = static_cast<size_t>(base_wgs) * static_cast<size_t>(n_splits);
    constexpr size_t WG_SZ = static_cast<size_t>(NSG) * static_cast<size_t>(SplitK::SG);
    prof_emit(q.parallel_for(
        sycl::nd_range<1>(total_wgs * WG_SZ, WG_SZ),
        SplitK{Q, k_f16, v_f16, k_q8, k_sc, v_q8, v_sc, part_o, part_ms, out,
               M, pos0, n_heads, n_kv_heads, gqa_ratio, n_h_groups, n_splits, scale, tree}
    ));
    if (n_splits > 1) {
        const size_t red_wgs = static_cast<size_t>(M) * static_cast<size_t>(n_heads);
        if (n_splits <= 16) {
            prof_emit(q.parallel_for(
                sycl::nd_range<1>(red_wgs * 16u, 16u),
                GqaFlashDecode256ReduceKernel<true>{part_o, part_ms, out, n_splits}
            ));
        } else {
            prof_emit(q.parallel_for(
                sycl::nd_range<1>(red_wgs * 16u, 16u),
                GqaFlashDecode256ReduceKernel<false>{part_o, part_ms, out, n_splits}
            ));
        }
    }
}

template <bool Q8_KV>
inline void launch_gqa_flash_decode_256(
    sycl::queue& q, const float* Q,
    const sycl::half* k_f16, const sycl::half* v_f16,
    const int8_t* k_q8, const sycl::half* k_sc,
    const int8_t* v_q8, const sycl::half* v_sc,
    float* out, float* split_scratch, size_t split_scratch_floats,
    int M, int pos0, int n_heads, int n_kv_heads, float scale
) {
    static const bool use_gqa8 = env_flag("B70_FD_GQA8", true);
    const int gqa_ratio = n_heads / n_kv_heads;
    if (use_gqa8 && (gqa_ratio % 8) == 0) {
        launch_gqa_flash_decode_256_nsg<Q8_KV, 8>(
            q, Q, k_f16, v_f16, k_q8, k_sc, v_q8, v_sc, out,
            split_scratch, split_scratch_floats, M, pos0, n_heads, n_kv_heads, scale);
    } else {
        launch_gqa_flash_decode_256_nsg<Q8_KV, 4>(
            q, Q, k_f16, v_f16, k_q8, k_sc, v_q8, v_sc, out,
            split_scratch, split_scratch_floats, M, pos0, n_heads, n_kv_heads, scale);
    }
}

// Wave-8I DDTree verify twin of launch_gqa_flash_decode_256 (same GQA-8 / GQA-4 family choice as serial decode).
// usable() tells the engine whether serial M=1 decode takes the flash-decode family for this geometry (otherwise
// the tree would not reproduce its bits and the step stays a chain).
inline bool gqa_flash_decode_256_tree_usable(int n_heads, int n_kv_heads, int head_dim, bool have_split_scratch) {
    static const bool use_flash_dec = env_flag("B70_FLASH_DECODE", true);
    return use_flash_dec && head_dim == 256 && n_kv_heads > 0 && (n_heads % n_kv_heads) == 0 &&
           ((n_heads / n_kv_heads) % 4) == 0 && have_split_scratch;
}

template <bool Q8_KV>
inline void launch_gqa_flash_decode_256_tree(
    sycl::queue& q, const float* Q,
    const sycl::half* k_f16, const sycl::half* v_f16,
    const int8_t* k_q8, const sycl::half* k_sc,
    const int8_t* v_q8, const sycl::half* v_sc,
    float* out, float* split_scratch, size_t split_scratch_floats,
    int pos0, int n_heads, int n_kv_heads, float scale, const DdTreePlan& tree
) {
    if (tree.n < 2 || tree.n > kDdTreeRows || split_scratch == nullptr ||
        !gqa_flash_decode_256_tree_usable(n_heads, n_kv_heads, 256, true))
        throw std::invalid_argument("launch_gqa_flash_decode_256_tree: invalid tree launch");
    static const bool use_gqa8 = env_flag("B70_FD_GQA8", true);
    const int gqa_ratio = n_heads / n_kv_heads;
    if (use_gqa8 && (gqa_ratio % 8) == 0) {
        launch_gqa_flash_decode_256_nsg<Q8_KV, 8, true>(
            q, Q, k_f16, v_f16, k_q8, k_sc, v_q8, v_sc, out,
            split_scratch, split_scratch_floats, tree.n, pos0, n_heads, n_kv_heads, scale, tree);
    } else {
        launch_gqa_flash_decode_256_nsg<Q8_KV, 4, true>(
            q, Q, k_f16, v_f16, k_q8, k_sc, v_q8, v_sc, out,
            split_scratch, split_scratch_floats, tree.n, pos0, n_heads, n_kv_heads, scale, tree);
    }
}

template <bool Q8_KV>
inline void launch_gqa_attn_impl(
    sycl::queue& q, const float* Q,
    const sycl::half* k_f16, const sycl::half* v_f16,
    const int8_t* k_q8, const sycl::half* k_sc,
    const int8_t* v_q8, const sycl::half* v_sc,
    float* out, int M, int pos0, int n_heads, int n_kv_heads, int head_dim,
    float scale, int swa_window = 0,
    float* split_scratch = nullptr, size_t split_scratch_floats = 0,
    GqaSplitKWorkspace* splitk_ws = nullptr
) {
#ifndef B70_XE_LPG
    if constexpr (!Q8_KV) {
        static const bool use_fa_xmx = env_flag("B70_FA_XMX", true);
        if (use_fa_xmx && M >= 32 && head_dim == 256 && swa_window == 0 &&
            (n_heads % n_kv_heads) == 0 && ((n_heads / n_kv_heads) % 2) == 0) {
            launch_gqa_flash_attn_256_xmx(q, Q, k_f16, v_f16, out, M, pos0, n_heads, n_kv_heads, scale);
            return;
        }
    } else {
        // Wave-8E: Q8_0 KV prefill on the same XMX FlashAttention family (dequantised while staging the
        // K/V tiles in SLM) instead of the SIMD split-K path. B70_FA_XMX_Q8=0 restores the old Q8_0 route.
        static const bool use_fa_xmx_q8 = env_flag("B70_FA_XMX", true) && env_flag("B70_FA_XMX_Q8", true);
        if (use_fa_xmx_q8 && M >= 32 && head_dim == 256 && swa_window == 0 &&
            (n_heads % n_kv_heads) == 0 && ((n_heads / n_kv_heads) % 2) == 0) {
            launch_gqa_flash_attn_256_xmx<true>(q, Q, nullptr, nullptr, k_q8, k_sc, v_q8, v_sc,
                                                out, M, pos0, n_heads, n_kv_heads, scale);
            return;
        }
    }
    if (launch_gqa_fa_xmx_ext_if_applicable<Q8_KV>(
            q, Q, k_f16, v_f16, k_q8, k_sc, v_q8, v_sc, out,
            M, pos0, n_heads, n_kv_heads, head_dim, scale, swa_window,
            kernel_plan::gqa_fa_xmx_plan<Q8_KV>(), ::b70::prof_emit)) {
        return;
    }
    static const bool use_flash_dec = env_flag("B70_FLASH_DECODE", true);
    if (use_flash_dec && head_dim == 256 && swa_window == 0 &&
        (n_heads % n_kv_heads) == 0 && ((n_heads / n_kv_heads) % 4) == 0 &&
        (split_scratch != nullptr || (dispatch_m(M) * (n_heads / 4) >= 32))) {
        launch_gqa_flash_decode_256<Q8_KV>(
            q, Q, k_f16, v_f16, k_q8, k_sc, v_q8, v_sc, out,
            split_scratch, split_scratch_floats, M, pos0, n_heads, n_kv_heads, scale);
        return;
    }
    if (M > 1 && M <= 8 && pos0 >= 0 && swa_window >= 0 &&
        detail::gqa_splitk_enabled() && detail::gqa_splitk_straddles_128(pos0, M, swa_window)) {
        // A single-row check cannot see scratch aliasing a different row of this batch.
        const float* scratch = splitk_ws ? splitk_ws->data() : split_scratch;
        const size_t used = gqa_splitk_workspace_floats(1, pos0 + M, n_heads, head_dim, swa_window);
        if (scratch && used && detail::gqa_splitk_scratch_conflicts(scratch, used, Q, out, M, n_heads, head_dim)) {
            splitk_ws = nullptr;
            split_scratch = nullptr;
            split_scratch_floats = 0;
        }
        for (int m = 0; m < M; ++m) {
            launch_gqa_attn_impl<Q8_KV>(
                q, Q + static_cast<size_t>(m) * n_heads * head_dim,
                k_f16, v_f16, k_q8, k_sc, v_q8, v_sc,
                out + static_cast<size_t>(m) * n_heads * head_dim,
                1, pos0 + m, n_heads, n_kv_heads, head_dim, scale, swa_window,
                split_scratch, split_scratch_floats, splitk_ws);
        }
        return;
    }
    // Dedicated split-K storage must not enable HD256 flash decode or change
    // its split count. Qwen4 already supplies reusable scratch for both paths.
    if (splitk_ws) {
        split_scratch = splitk_ws->reserve(q, 0);
        split_scratch_floats = splitk_ws->capacity_floats();
    }
    if (launch_gqa_splitk_if_applicable<Q8_KV>(
            q, Q, k_f16, v_f16, k_q8, k_sc, v_q8, v_sc, out,
            M, pos0, n_heads, n_kv_heads, head_dim, scale, swa_window,
            split_scratch, split_scratch_floats, detail::gqa_splitk_enabled(), ::b70::prof_emit)) {
        return;
    }
#endif
    if (head_dim > 256)
        launch_gqa_attn_kernel<Q8_KV, 8, false>(q, Q, k_f16, v_f16, k_q8, k_sc, v_q8, v_sc, out, M, pos0, nullptr, nullptr, 0, n_heads, n_kv_heads, head_dim, scale, swa_window);
    else
        launch_gqa_attn_kernel<Q8_KV, 16, false>(q, Q, k_f16, v_f16, k_q8, k_sc, v_q8, v_sc, out, M, pos0, nullptr, nullptr, 0, n_heads, n_kv_heads, head_dim, scale, swa_window);
}

template <bool Q8_KV>
inline void launch_gqa_attn_wide_impl(
    sycl::queue& q, const float* Q,
    const sycl::half* k_f16, const sycl::half* v_f16,
    const int8_t* k_q8, const sycl::half* k_sc,
    const int8_t* v_q8, const sycl::half* v_sc,
    float* out, int B, const int32_t* d_slot, const int32_t* d_pos, int slot_ctx,
    int n_heads, int n_kv_heads, int head_dim,
    float scale, int swa_window = 0
) {
    if (head_dim > 256)
        launch_gqa_attn_kernel<Q8_KV, 8, true>(q, Q, k_f16, v_f16, k_q8, k_sc, v_q8, v_sc, out, B, 0, d_slot, d_pos, slot_ctx, n_heads, n_kv_heads, head_dim, scale, swa_window);
    else
        launch_gqa_attn_kernel<Q8_KV, 16, true>(q, Q, k_f16, v_f16, k_q8, k_sc, v_q8, v_sc, out, B, 0, d_slot, d_pos, slot_ctx, n_heads, n_kv_heads, head_dim, scale, swa_window);
}

// -----------------------------------------------------------------------------
// Deterministic GPU MoE Router (handles up to 512 experts, top_k <= 16)
// Exact IEEE tie-break matching moe_route_cpu_ref & inkling2/src/moe_route_opt.hpp!
// -----------------------------------------------------------------------------
// Zero-barrier ESIMD 256-expert Softmax + Deterministic Top-K (1 thread/token, grf_size<128>, 0 B spill!)
struct MoeRoute256EsimdKernel {
    const float* logits;
    int32_t* out_ids;
    float* out_wts;
    int M, top_k;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>
        };
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        namespace es = sycl::ext::intel::esimd;
        constexpr auto al = es::properties{es::alignment<16>};
        const int m = static_cast<int>(it.get_global_id(0));
        if (m >= M) return;
        const float* lm = logits + static_cast<size_t>(m) * 256u;

        es::simd<float, 64> v0 = es::block_load<float, 64>(lm +   0, al);
        es::simd<float, 64> v1 = es::block_load<float, 64>(lm +  64, al);
        es::simd<float, 64> v2 = es::block_load<float, 64>(lm + 128, al);
        es::simd<float, 64> v3 = es::block_load<float, 64>(lm + 192, al);

        const float gmax = es::hmax<float>(es::max<float>(es::max<float>(v0, v1), es::max<float>(v2, v3)));
        v0 = es::exp(v0 - gmax); v1 = es::exp(v1 - gmax);
        v2 = es::exp(v2 - gmax); v3 = es::exp(v3 - gmax);
        const float gsum = es::reduce<float>(v0 + v1 + v2 + v3, std::plus<>{});
        const float inv = (gsum > 0.0f) ? (1.0f / gsum) : 0.0f;
        v0 *= inv; v1 *= inv; v2 *= inv; v3 *= inv;

        es::simd<int32_t, 64> idx0(0, 1), idx1(64, 1), idx2(128, 1), idx3(192, 1);
        int32_t pick_e[16];
        float   pick_w[16];
        float wsum = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            const float m0 = es::hmax<float>(v0), m1 = es::hmax<float>(v1);
            const float m2 = es::hmax<float>(v2), m3 = es::hmax<float>(v3);
            float gm = m0; if (m1 > gm) gm = m1; if (m2 > gm) gm = m2; if (m3 > gm) gm = m3;
            int32_t we = 256;
            if (m0 == gm) {
                es::simd<int32_t, 64> c = 256; c.merge(idx0, v0 == gm); we = es::hmin<int32_t>(c); v0.merge(-1e38f, idx0 == we);
            } else if (m1 == gm) {
                es::simd<int32_t, 64> c = 256; c.merge(idx1, v1 == gm); we = es::hmin<int32_t>(c); v1.merge(-1e38f, idx1 == we);
            } else if (m2 == gm) {
                es::simd<int32_t, 64> c = 256; c.merge(idx2, v2 == gm); we = es::hmin<int32_t>(c); v2.merge(-1e38f, idx2 == we);
            } else {
                es::simd<int32_t, 64> c = 256; c.merge(idx3, v3 == gm); we = es::hmin<int32_t>(c); v3.merge(-1e38f, idx3 == we);
            }
            pick_e[k] = we; pick_w[k] = gm; wsum += gm;
        }
        const float inv_w = 1.0f / (wsum + 1e-20f);
        int32_t* oid = out_ids + static_cast<size_t>(m) * static_cast<size_t>(top_k);
        float* owt   = out_wts + static_cast<size_t>(m) * static_cast<size_t>(top_k);
        for (int k = 0; k < top_k; ++k) { oid[k] = pick_e[k]; owt[k] = pick_w[k] * inv_w; }
    }
};

inline void launch_moe_route(
    sycl::queue& q,
    const float* logits,           // [M, n_experts]
    int M, int n_experts, int top_k,
    bool use_sigmoid,
    bool norm_topk,
    const float* per_expert_scale, // optional [n_experts] (Gemma 4 ffn_down_exps.scale)
    int32_t* out_ids,              // [M, top_k]
    float* out_wts                 // [M, top_k]
) {
    constexpr int SG = 16;
    constexpr int MAX_PER_LANE = 32; // supports up to 512 experts
    if (n_experts <= 0 || n_experts > SG * MAX_PER_LANE || top_k <= 0 || top_k > 16 || top_k > n_experts) {
        throw std::runtime_error("launch_moe_route: unsupported n_experts=" + std::to_string(n_experts) +
                                 " top_k=" + std::to_string(top_k));
    }
    static const bool use_esimd = env_flag("B70_ESIMD_DECODE", true);
    if (use_esimd && M >= 128 && n_experts == 256 && !use_sigmoid && norm_topk && per_expert_scale == nullptr &&
        ((reinterpret_cast<uintptr_t>(logits) & 15u) == 0u)) {
        const size_t wg = (M >= 16) ? 16u : 1u;
        const size_t glob = ((static_cast<size_t>(M) + wg - 1u) / wg) * wg;
        prof_emit(q.parallel_for(
            sycl::nd_range<1>(glob, wg),
            MoeRoute256EsimdKernel{logits, out_ids, out_wts, M, top_k}
        ));
        return;
    }
    if (n_experts <= 256) {
        // High-parallelism 1-expert-per-thread path (16 SGs = 256 threads/WG, 0 arrays, 16x parallel exp!)
        constexpr int NSG = 16;
        constexpr int WG = NSG * SG;
        prof_emit(q.submit([&](sycl::handler& h) {
            // All subgroups read both reductions. Keep their slots distinct from each
            // other and from top-k so a faster subgroup cannot overwrite a late read.
            sycl::local_accessor<float, 1> maxima(NSG, h);
            sycl::local_accessor<float, 1> sums(NSG, h);
            sycl::local_accessor<float, 1> smax(NSG, h);
            sycl::local_accessor<int32_t, 1> sidx(NSG, h);
            sycl::local_accessor<int32_t, 1> win_e_slm(1, h);
            sycl::local_accessor<int32_t, 1> pick_e(16, h);
            sycl::local_accessor<float, 1> pick_w(16, h);
            h.parallel_for(
                sycl::nd_range<1>(static_cast<size_t>(M) * WG, WG),
                [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
                    auto sg = it.get_sub_group();
                    int m     = static_cast<int>(it.get_group(0));
                    int sg_id = static_cast<int>(sg.get_group_linear_id());
                    int lane  = static_cast<int>(sg.get_local_linear_id());
                    int e     = sg_id * SG + lane;
                    const float* lm = logits + static_cast<size_t>(m) * n_experts;

                    bool active = (e < n_experts);
                    float v = active ? lm[e] : -1e38f;
                    float prob = -1e38f;

                    if (use_sigmoid) {
                        prob = active ? (1.0f / (1.0f + sycl::exp(-v))) : -1e38f;
                    } else {
                        float sg_mx = sycl::reduce_over_group(sg, v, sycl::maximum<float>());
                        if (lane == 0) maxima[sg_id] = sg_mx;
                        it.barrier(sycl::access::fence_space::local_space);
                        float gmax = sycl::reduce_over_group(sg, maxima[lane], sycl::maximum<float>());

                        float ex = active ? sycl::exp(v - gmax) : 0.0f;
                        float sg_sm = sycl::reduce_over_group(sg, ex, sycl::plus<float>());
                        if (lane == 0) sums[sg_id] = sg_sm;
                        it.barrier(sycl::access::fence_space::local_space);
                        float gsum = sycl::reduce_over_group(sg, sums[lane], sycl::plus<float>());
                        float inv = (gsum > 0.0f) ? (1.0f / gsum) : 0.0f;
                        prob = active ? (ex * inv) : -1e38f;
                    }

                    float cur_v = prob;
                    float wsum = 0.0f;
                    for (int k = 0; k < top_k; ++k) {
                        float sg_m = sycl::reduce_over_group(sg, cur_v, sycl::maximum<float>());
                        int32_t cand = (active && cur_v == sg_m) ? e : n_experts;
                        int32_t sg_e = sycl::reduce_over_group(sg, cand, sycl::minimum<int32_t>());
                        if (lane == 0) { smax[sg_id] = sg_m; sidx[sg_id] = sg_e; }
                        it.barrier(sycl::access::fence_space::local_space);

                        if (sg_id == 0) {
                            float sv = smax[lane];
                            int32_t se = sidx[lane];
                            float gm = sycl::reduce_over_group(sg, sv, sycl::maximum<float>());
                            int32_t gc = (sv == gm) ? se : n_experts;
                            int32_t we = sycl::reduce_over_group(sg, gc, sycl::minimum<int32_t>());
                            if (lane == 0) {
                                win_e_slm[0] = we;
                                pick_e[k] = we;
                                pick_w[k] = gm;
                                wsum += gm;
                            }
                        }
                        it.barrier(sycl::access::fence_space::local_space);
                        if (e == win_e_slm[0]) cur_v = -1e38f;
                    }

                    if (sg_id == 0 && lane == 0) {
                        float inv_w = norm_topk ? (1.0f / (wsum + 1e-20f)) : 1.0f;
                        int32_t* oid = out_ids + static_cast<size_t>(m) * top_k;
                        float* owt = out_wts + static_cast<size_t>(m) * top_k;
                        for (int k = 0; k < top_k; ++k) {
                            int32_t pe = pick_e[k];
                            oid[k] = pe;
                            float w = pick_w[k] * inv_w;
                            if (per_expert_scale) w *= per_expert_scale[pe];
                            owt[k] = w;
                        }
                    }
                }
            );
        }));
        return;
    }
    prof_emit(q.parallel_for(
        sycl::nd_range<1>(M * SG, SG),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            auto sg = it.get_sub_group();
            int m = static_cast<int>(it.get_group(0));
            int lane = static_cast<int>(sg.get_local_linear_id());
            const float* lm = logits + static_cast<size_t>(m) * n_experts;

            float vals[MAX_PER_LANE];
            float probs[MAX_PER_LANE];
            int n_u = (n_experts + SG - 1) / SG;

            float local_max = -1e38f;
            for (int u = 0; u < n_u; ++u) {
                int e = lane + u * SG;
                float v = (e < n_experts) ? lm[e] : -1e38f;
                vals[u] = v;
                if (e < n_experts && v > local_max) local_max = v;
            }

            if (use_sigmoid) {
                for (int u = 0; u < n_u; ++u) {
                    int e = lane + u * SG;
                    probs[u] = (e < n_experts) ? (1.0f / (1.0f + sycl::exp(-vals[u]))) : -1e38f;
                    vals[u] = probs[u];
                }
            } else {
                float gmax = sycl::reduce_over_group(sg, local_max, sycl::maximum<float>());
                float lsum = 0.0f;
                for (int u = 0; u < n_u; ++u) {
                    int e = lane + u * SG;
                    float ex = (e < n_experts) ? sycl::exp(vals[u] - gmax) : 0.0f;
                    probs[u] = ex;
                    lsum += ex;
                }
                float gsum = sycl::reduce_over_group(sg, lsum, sycl::plus<float>());
                float inv = (gsum > 0.0f) ? (1.0f / gsum) : 0.0f;
                for (int u = 0; u < n_u; ++u) {
                    int e = lane + u * SG;
                    probs[u] = (e < n_experts) ? (probs[u] * inv) : -1e38f;
                    vals[u] = probs[u];
                }
            }

            int32_t picked_e[16];
            float picked_w[16];
            float wsum = 0.0f;
            for (int k = 0; k < top_k; ++k) {
                float lm_v = -1e38f;
                int lm_e = n_experts;
                for (int u = 0; u < n_u; ++u) {
                    int e = lane + u * SG;
                    if (e < n_experts && vals[u] > lm_v) {
                        lm_v = vals[u];
                        lm_e = e;
                    }
                }
                float gm_v = sycl::reduce_over_group(sg, lm_v, sycl::maximum<float>());
                int cand = (lm_v == gm_v) ? lm_e : n_experts;
                int win_e = sycl::reduce_over_group(sg, cand, sycl::minimum<int>());
                int win_lane = win_e % SG;
                int win_u = win_e / SG;
                float my_p = (lane == win_lane && win_u < n_u) ? probs[win_u] : 0.0f;
                float win_p = sycl::select_from_group(sg, my_p, static_cast<uint32_t>(win_lane));
                if (lane == win_lane && win_u < n_u) vals[win_u] = -1e38f;

                picked_e[k] = win_e;
                picked_w[k] = win_p;
                wsum += win_p;
            }

            if (lane == 0) {
                float inv_w = norm_topk ? (1.0f / (wsum + 1e-20f)) : 1.0f;
                int32_t* oid = out_ids + static_cast<size_t>(m) * top_k;
                float* owt = out_wts + static_cast<size_t>(m) * top_k;
                for (int k = 0; k < top_k; ++k) {
                    oid[k] = picked_e[k];
                    float w = picked_w[k] * inv_w;
                    if (per_expert_scale) w *= per_expert_scale[picked_e[k]];
                    owt[k] = w;
                }
            }
        }
    ));
}

// Qwen 3.5/3.6/4 MoE shared-expert scalar sigmoid gate: out[m, i] += sigmoid(dot(x[m], w_gate)) * shexp[m, i]
// Optimized 1-barrier subgroup-reduced float4 kernel (0 B spill / 0 B private).
inline void launch_add_sigmoid_gated_shexp(
    sycl::queue& q,
    const float* x,           // [M, E]
    const float* w_gate,      // [E] (optional; if nullptr, gate = 1.0)
    const float* shexp_out,   // [M, E]
    float* dst,               // [M, E]
    int M, int E
) {
    constexpr int SG = 16;
    constexpr int NSG = 16;
    constexpr int WG = NSG * SG;
    const bool vec4 = ((E & 3) == 0) &&
                      ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(shexp_out) & 15u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u) &&
                      (!w_gate || ((reinterpret_cast<uintptr_t>(w_gate) & 15u) == 0u));
    prof_emit(q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> ssum(NSG, h);
        h.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(M) * WG, WG),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
                auto sg = it.get_sub_group();
                int m     = static_cast<int>(it.get_group(0));
                int sg_id = static_cast<int>(sg.get_group_linear_id());
                int lane  = static_cast<int>(sg.get_local_linear_id());
                int tid   = sg_id * SG + lane;
                const float* xm = x + static_cast<size_t>(m) * E;
                const float* sm = shexp_out + static_cast<size_t>(m) * E;
                float* dm       = dst + static_cast<size_t>(m) * E;

                float g = 1.0f;
                if (w_gate) {
                    float s = 0.0f;
                    if (vec4) {
                        const int e4 = E >> 2;
                        const sycl::float4* x4 = reinterpret_cast<const sycl::float4*>(xm);
                        const sycl::float4* w4 = reinterpret_cast<const sycl::float4*>(w_gate);
                        for (int i = tid; i < e4; i += WG) {
                            sycl::float4 xv = x4[i], wv = w4[i];
                            s += xv.x() * wv.x() + xv.y() * wv.y() + xv.z() * wv.z() + xv.w() * wv.w();
                        }
                    } else {
                        for (int i = tid; i < E; i += WG) s += xm[i] * w_gate[i];
                    }
                    float sg_s = sycl::reduce_over_group(sg, s, sycl::plus<float>());
                    if (lane == 0) ssum[sg_id] = sg_s;
                    it.barrier(sycl::access::fence_space::local_space);
                    float tot = sycl::reduce_over_group(sg, ssum[lane], sycl::plus<float>());
                    g = 1.0f / (1.0f + sycl::exp(-tot));
                }
                if (vec4) {
                    const int e4 = E >> 2;
                    const sycl::float4* s4 = reinterpret_cast<const sycl::float4*>(sm);
                    sycl::float4* d4 = reinterpret_cast<sycl::float4*>(dm);
                    for (int i = tid; i < e4; i += WG) {
                        sycl::float4 dv = d4[i], sv = s4[i];
                        d4[i] = sycl::float4(dv.x() + g * sv.x(), dv.y() + g * sv.y(),
                                             dv.z() + g * sv.z(), dv.w() + g * sv.w());
                    }
                } else {
                    for (int i = tid; i < E; i += WG) dm[i] += g * sm[i];
                }
            }
        );
    }));
}

// -----------------------------------------------------------------------------
// Activations & Elementwise Helpers
// -----------------------------------------------------------------------------
inline void launch_swiglu(
    sycl::queue& q, const float* gate, const float* up, float* out,
    int M, int n_ff, bool fused_gate_up = false
) {
    const int total = M * n_ff;
    const int wg = 256;
    const int glob = ((total + wg - 1) / wg) * wg;
    prof_emit(q.parallel_for(sycl::nd_range<1>(glob, wg), [=](sycl::nd_item<1> it) {
        int g = static_cast<int>(it.get_global_id(0));
        if (g >= total) return;
        int m = g / n_ff, i = g % n_ff;
        float gv, uv;
        if (fused_gate_up) {
            const float* row = gate + static_cast<size_t>(m) * (2 * n_ff);
            gv = row[i]; uv = row[n_ff + i];
        } else {
            gv = gate[g]; uv = up[g];
        }
        out[g] = (gv / (1.0f + sycl::exp(-gv))) * uv;
    }));
}

inline void launch_geglu(
    sycl::queue& q, const float* gate, const float* up, float* out, int M, int n_ff
) {
    const int total = M * n_ff;
    const int wg = 256;
    const int glob = ((total + wg - 1) / wg) * wg;
    prof_emit(q.parallel_for(sycl::nd_range<1>(glob, wg), [=](sycl::nd_item<1> it) {
        int g = static_cast<int>(it.get_global_id(0));
        if (g >= total) return;
        float x = gate[g];
        constexpr float kSqrt2OverPi = 0.7978845608028654f;
        float gelu = 0.5f * x * (1.0f + sycl::tanh(kSqrt2OverPi * (x + 0.044715f * x * x * x)));
        out[g] = gelu * up[g];
    }));
}

// Gemma-4 E4B/E2B PLE preparation. Each subgroup normalizes one projected row
// and writes the combined input to its contiguous [L, M, E_ple] layer slice.
struct Gemma4PlePrepareKernel {
    static constexpr int SG = 16;
    static constexpr int WG_PAIRS = 16;
    const float *ple_proj, *ple_tok, *proj_norm_w;
    float* out_per_layer;
    int M, L, E_ple;
    float proj_eps, inv_sqrt2, sqrt_e_ple;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<SG>
        };
    }

    void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const size_t pair = it.get_group(0) * WG_PAIRS + sg.get_group_linear_id();
        if (pair >= static_cast<size_t>(M) * L) return;
        const size_t m = pair / L;
        const size_t l = pair % L;
        const float* p_row = ple_proj + pair * E_ple;
        const float* t_row = ple_tok + pair * E_ple;
        float* o_row = out_per_layer + (l * M + m) * E_ple;
        float s = 0.0f;
        for (int i = lane; i < E_ple; i += SG) {
            const float v = p_row[i];
            s += v * v;
        }
        s = sycl::reduce_over_group(sg, s, sycl::plus<float>());
        const float inv_rms = sycl::rsqrt(s / static_cast<float>(E_ple) + proj_eps);
        for (int i = lane; i < E_ple; i += SG) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
            const float proj_normed = p_row[i] * inv_rms * proj_norm_w[i];
            o_row[i] = (proj_normed + t_row[i] * sqrt_e_ple) * inv_sqrt2;
        }
    }
};

inline void launch_gemma4_ple_prepare(
    sycl::queue& q,
    const float* ple_proj,      // [M, L, E_ple]
    const float* ple_tok,       // [M, L, E_ple]
    const float* proj_norm_w,   // [E_ple]
    float* out_per_layer,       // [L, M, E_ple]
    int M, int L, int E_ple,
    float proj_eps,
    float inv_sqrt2,
    float sqrt_e_ple
) {
    if (!q.is_in_order()) throw std::invalid_argument("Gemma-4 PLE needs an in-order queue");
    constexpr int pairs = Gemma4PlePrepareKernel::WG_PAIRS;
    constexpr int wg = pairs * Gemma4PlePrepareKernel::SG;
    const size_t num_wgs = (static_cast<size_t>(M) * L + pairs - 1) / pairs;
    prof_emit(q.parallel_for(
        sycl::nd_range<1>(num_wgs * wg, wg),
        Gemma4PlePrepareKernel{ple_proj, ple_tok, proj_norm_w, out_per_layer,
                               M, L, E_ple, proj_eps, inv_sqrt2, sqrt_e_ple}
    ));
}

inline void launch_add_inplace(sycl::queue& q, float* dst, const float* src, size_t count) {
    const int wg = 256;
    const size_t glob = ((count + wg - 1) / wg) * wg;
    prof_emit(q.parallel_for(sycl::nd_range<1>(glob, wg), [=](sycl::nd_item<1> it) {
        size_t i = it.get_global_id(0);
        if (i < count) dst[i] += src[i];
    }));
}

inline void launch_scale_by_dev_scalar(sycl::queue& q, float* dst, const float* scalar_ptr, size_t count) {
    const int wg = 256;
    const size_t glob = ((count + wg - 1) / wg) * wg;
    prof_emit(q.parallel_for(sycl::nd_range<1>(glob, wg), [=](sycl::nd_item<1> it) {
        size_t i = it.get_global_id(0);
        if (i < count) dst[i] *= scalar_ptr[0];
    }));
}

inline void launch_logit_softcap(sycl::queue& q, float* logits, int count, float cap) {
    if (cap <= 0.0f) return;
    const int wg = 256;
    const int glob = ((count + wg - 1) / wg) * wg;
    prof_emit(q.parallel_for(sycl::nd_range<1>(glob, wg), [=](sycl::nd_item<1> it) {
        int i = static_cast<int>(it.get_global_id(0));
        if (i < count) logits[i] = cap * sycl::tanh(logits[i] / cap);
    }));
}

// -----------------------------------------------------------------------------
// Qwen 3.5 / 3.6 / 3.8 Gated Full-Attention & Gated DeltaNet Kernels
// -----------------------------------------------------------------------------
inline void launch_split_q_gate(
    sycl::queue& q, const float* q_full, float* Q, float* gate,
    int M, int n_heads, int head_dim
) {
    const int total = M * n_heads * head_dim;
    const int wg = 256;
    const int glob = ((total + wg - 1) / wg) * wg;
    prof_emit(q.parallel_for(sycl::nd_range<1>(glob, wg), [=](sycl::nd_item<1> it) {
        int g = static_cast<int>(it.get_global_id(0));
        if (g >= total) return;
        int d = g % head_dim, mh = g / head_dim;
        const float* src = q_full + static_cast<size_t>(mh) * (2 * head_dim);
        Q[g]    = src[d];
        gate[g] = src[head_dim + d];
    }));
}

inline void launch_mul_sigmoid_gate(sycl::queue& q, float* x, const float* gate, size_t count) {
    const int wg = 256;
    const size_t glob = ((count + wg - 1) / wg) * wg;
    prof_emit(q.parallel_for(sycl::nd_range<1>(glob, wg), [=](sycl::nd_item<1> it) {
        size_t i = it.get_global_id(0);
        if (i < count) x[i] *= 1.0f / (1.0f + sycl::exp(-gate[i]));
    }));
}

inline void launch_gdn_beta_g(
    sycl::queue& q,
    const float* alpha_raw, const float* beta_raw,
    const float* dt_bias, const float* ssm_a,
    float* beta_out, float* g_out,
    int M, int H_v
) {
    const int total = M * H_v;
    const int wg = 128;
    const int glob = ((total + wg - 1) / wg) * wg;
    prof_emit(q.parallel_for(sycl::nd_range<1>(glob, wg), [=](sycl::nd_item<1> it) {
        int idx = static_cast<int>(it.get_global_id(0));
        if (idx >= total) return;
        int h = idx % H_v;
        beta_out[idx] = 1.0f / (1.0f + sycl::exp(-beta_raw[idx]));
        float a = alpha_raw[idx] + dt_bias[h];
        float sp = (a > 20.0f) ? a : sycl::log1p(sycl::exp(a));
        g_out[idx] = sp * ssm_a[h];
    }));
}

inline void launch_conv1d_silu_split(
    sycl::queue& q,
    const float* qkv_in, const float* conv_w, float* conv_state,
    float* q_out, float* k_out, float* v_out,
    int M, int qk_dim, int v_dim
) {
    const int conv_dim = 2 * qk_dim + v_dim;
    const int wg = 256;
    const int glob = ((conv_dim + wg - 1) / wg) * wg;
    prof_emit(q.parallel_for(sycl::nd_range<1>(glob, wg), [=](sycl::nd_item<1> it) {
        int c = static_cast<int>(it.get_global_id(0));
        if (c >= conv_dim) return;
        const float* cw = conv_w + static_cast<size_t>(c) * 4;
        float w0 = cw[0], w1 = cw[1], w2 = cw[2], w3 = cw[3];
        float* st = conv_state + static_cast<size_t>(c) * 3;
        float s0 = st[0], s1 = st[1], s2 = st[2];

        for (int m = 0; m < M; ++m) {
            float cur = qkv_in[static_cast<size_t>(m) * conv_dim + c];
            float y = s0 * w0 + s1 * w1 + s2 * w2 + cur * w3;
            s0 = s1; s1 = s2; s2 = cur;
            float act = y / (1.0f + sycl::exp(-y));
            if (c < qk_dim)          q_out[static_cast<size_t>(m) * qk_dim + c] = act;
            else if (c < 2 * qk_dim) k_out[static_cast<size_t>(m) * qk_dim + (c - qk_dim)] = act;
            else                     v_out[static_cast<size_t>(m) * v_dim  + (c - 2 * qk_dim)] = act;
        }
        st[0] = s0; st[1] = s1; st[2] = s2;
    }));
}

inline void launch_head_l2_norm(
    sycl::queue& q, float* buf, int M, int n_heads, int head_dim, float eps
) {
    constexpr int SG = 16;
    const int total_heads = M * n_heads;
    const int wg_heads = 16;
    const int num_wgs = (total_heads + wg_heads - 1) / wg_heads;
    prof_emit(q.parallel_for(
        sycl::nd_range<1>(num_wgs * wg_heads * SG, wg_heads * SG),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            auto sg = it.get_sub_group();
            int sg_id = static_cast<int>(sg.get_group_linear_id());
            int lane  = static_cast<int>(sg.get_local_linear_id());
            int idx   = static_cast<int>(it.get_group(0)) * wg_heads + sg_id;
            if (idx >= total_heads) return;
            float* hptr = buf + static_cast<size_t>(idx) * head_dim;
            float s = 0.0f;
            for (int i = lane; i < head_dim; i += SG) { float v = hptr[i]; s += v * v; }
            s = sycl::reduce_over_group(sg, s, sycl::plus<float>());
            float inv = sycl::rsqrt(s + eps);
            for (int i = lane; i < head_dim; i += SG) hptr[i] *= inv;
        }
    ));
}

inline void launch_gdn_step(
    sycl::queue& q,
    const float* Q, const float* K, const float* V,
    const float* g, const float* beta,
    float* ssm_state, float* out,
    int M, int H_k, int H_v, int S, int hv_offset = 0
) {
    constexpr int SG = 16;
    constexpr int WG_SG = 16;
    constexpr int MAX_P = 16;
    const int total_rows = H_v * S;
    const int num_wgs = (total_rows + WG_SG - 1) / WG_SG;
    const float q_scale = 1.0f / std::sqrt(static_cast<float>(S));

    prof_emit(q.parallel_for(
        sycl::nd_range<1>(num_wgs * WG_SG * SG, WG_SG * SG),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            auto sg = it.get_sub_group();
            int sg_id = static_cast<int>(sg.get_group_linear_id());
            int lane  = static_cast<int>(sg.get_local_linear_id());
            int row   = static_cast<int>(it.get_group(0)) * WG_SG + sg_id;
            if (row >= total_rows) return;

            int h_v = row / S, j = row % S;
            int h_k = (hv_offset + h_v) % H_k;
            int n_p = S / SG;

            float* mptr = ssm_state + static_cast<size_t>(row) * S;
            float m_reg[MAX_P];
            for (int p = 0; p < n_p; ++p) m_reg[p] = mptr[lane + p * SG];

            for (int m = 0; m < M; ++m) {
                float decay = sycl::exp(g[static_cast<size_t>(m) * H_v + h_v]);
                float bv    = beta[static_cast<size_t>(m) * H_v + h_v];
                float vv    = V[(static_cast<size_t>(m) * H_v + h_v) * S + j];
                const float* kp = K + (static_cast<size_t>(m) * H_k + h_k) * S;
                const float* qp = Q + (static_cast<size_t>(m) * H_k + h_k) * S;

                float k_reg[MAX_P];
                float dot_mk = 0.0f;
                for (int p = 0; p < n_p; ++p) {
                    int d = lane + p * SG;
                    m_reg[p] *= decay;
                    k_reg[p] = kp[d];
                    dot_mk += m_reg[p] * k_reg[p];
                }
                float pred = sycl::reduce_over_group(sg, dot_mk, sycl::plus<float>());
                float delta = (vv - pred) * bv;

                float dot_mq = 0.0f;
                for (int p = 0; p < n_p; ++p) {
                    int d = lane + p * SG;
                    m_reg[p] += delta * k_reg[p];
                    dot_mq += m_reg[p] * qp[d];
                }
                float o = sycl::reduce_over_group(sg, dot_mq, sycl::plus<float>()) * q_scale;
                if (lane == 0) out[(static_cast<size_t>(m) * H_v + h_v) * S + j] = o;
            }

            for (int p = 0; p < n_p; ++p) mptr[lane + p * SG] = m_reg[p];
        }
    ));
}

inline void launch_gated_rmsnorm_silu(
    sycl::queue& q,
    const float* x, const float* z, const float* weight, float* out,
    int M, int n_heads, int head_dim, float eps
) {
    constexpr int SG = 16;
    const int total_heads = M * n_heads;
    const int wg_heads = 16;
    const int num_wgs = (total_heads + wg_heads - 1) / wg_heads;
    prof_emit(q.parallel_for(
        sycl::nd_range<1>(num_wgs * wg_heads * SG, wg_heads * SG),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            auto sg = it.get_sub_group();
            int sg_id = static_cast<int>(sg.get_group_linear_id());
            int lane  = static_cast<int>(sg.get_local_linear_id());
            int idx   = static_cast<int>(it.get_group(0)) * wg_heads + sg_id;
            if (idx >= total_heads) return;
            const float* xp = x + static_cast<size_t>(idx) * head_dim;
            const float* zp = z + static_cast<size_t>(idx) * head_dim;
            float* op       = out + static_cast<size_t>(idx) * head_dim;
            float s = 0.0f;
            for (int i = lane; i < head_dim; i += SG) { float v = xp[i]; s += v * v; }
            s = sycl::reduce_over_group(sg, s, sycl::plus<float>());
            float inv = sycl::rsqrt(s / static_cast<float>(head_dim) + eps);
            for (int i = lane; i < head_dim; i += SG) {
                float zv = zp[i];
                op[i] = xp[i] * inv * weight[i] * (zv / (1.0f + sycl::exp(-zv)));
            }
        }
    ));
}

// =============================================================================
// Qwen4 (qwen4exp) Fused Xe2 Kernels (0 B spill / 0 B private memory verified!)
// =============================================================================

// Broadcast [M, E] token embeddings -> [M, hc, E] wide Hyper-Connection residual
inline void launch_hc_init(
    sycl::queue& q, const float* emb, float* res_hc, int M, int hc, int E
) {
    const size_t total = static_cast<size_t>(M) * hc * E;
    const int wg = 256;
    const size_t glob = ((total + wg - 1) / wg) * wg;
    prof_emit(q.parallel_for(sycl::nd_range<1>(glob, wg), [=](sycl::nd_item<1> it) {
        size_t g = it.get_global_id(0);
        if (g >= total) return;
        size_t e = g % static_cast<size_t>(E);
        size_t m = g / (static_cast<size_t>(hc) * E);
        res_hc[g] = emb[m * static_cast<size_t>(E) + e];
    }));
}

// Grouped RMSNorm over each HC stream independently: xn[m, s, e] = rmsnorm(x[m, s]) * w[s, e]
// Optimized 1-pass in-register float4 + 1-barrier subgroup reduction (0 B spill / 0 B private).
inline void launch_hc_grouped_rmsnorm(
    sycl::queue& q, const float* x, const float* w_norm, float* xn,
    int M, int hc, int E, float eps
) {
    constexpr int SG = 16;
    constexpr int NSG = 16;
    constexpr int WG = NSG * SG;
    const int n_groups = M * hc;
    const bool vec4 = ((E & 3) == 0) &&
                      ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(w_norm) & 15u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(xn) & 15u) == 0u);
    if (vec4 && E == 2048) {
        // Exact 1-pass Qwen4 fast path: 2048 floats = 512 float4 = 2 float4/thread held in registers!
        prof_emit(q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> ssum(NSG, h);
            h.parallel_for(
                sycl::nd_range<1>(static_cast<size_t>(n_groups) * WG, WG),
                [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
                    auto sg = it.get_sub_group();
                    int ms    = static_cast<int>(it.get_group(0));
                    int sg_id = static_cast<int>(sg.get_group_linear_id());
                    int lane  = static_cast<int>(sg.get_local_linear_id());
                    int tid   = sg_id * SG + lane;
                    int s     = ms % hc;
                    const sycl::float4* x4 = reinterpret_cast<const sycl::float4*>(x + static_cast<size_t>(ms) * 2048);
                    const sycl::float4* w4 = reinterpret_cast<const sycl::float4*>(w_norm + static_cast<size_t>(s) * 2048);
                    sycl::float4* o4       = reinterpret_cast<sycl::float4*>(xn + static_cast<size_t>(ms) * 2048);

                    sycl::float4 v0 = x4[tid];
                    sycl::float4 v1 = x4[tid + 256];
                    float acc = v0.x() * v0.x() + v0.y() * v0.y() + v0.z() * v0.z() + v0.w() * v0.w()
                              + v1.x() * v1.x() + v1.y() * v1.y() + v1.z() * v1.z() + v1.w() * v1.w();
                    float sg_s = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
                    if (lane == 0) ssum[sg_id] = sg_s;
                    it.barrier(sycl::access::fence_space::local_space);
                    float tot = sycl::reduce_over_group(sg, ssum[lane], sycl::plus<float>());
                    float inv = sycl::rsqrt(tot * (1.0f / 2048.0f) + eps);

                    sycl::float4 wv0 = w4[tid];
                    sycl::float4 wv1 = w4[tid + 256];
                    o4[tid]       = sycl::float4(v0.x() * inv * wv0.x(), v0.y() * inv * wv0.y(),
                                                 v0.z() * inv * wv0.z(), v0.w() * inv * wv0.w());
                    o4[tid + 256] = sycl::float4(v1.x() * inv * wv1.x(), v1.y() * inv * wv1.y(),
                                                 v1.z() * inv * wv1.z(), v1.w() * inv * wv1.w());
                }
            );
        }));
        return;
    }

    prof_emit(q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> ssum(NSG, h);
        h.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(n_groups) * WG, WG),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
                auto sg = it.get_sub_group();
                int ms    = static_cast<int>(it.get_group(0));
                int sg_id = static_cast<int>(sg.get_group_linear_id());
                int lane  = static_cast<int>(sg.get_local_linear_id());
                int tid   = sg_id * SG + lane;
                int s     = ms % hc;
                const float* xp = x + static_cast<size_t>(ms) * E;
                const float* wp = w_norm + static_cast<size_t>(s) * E;
                float* op       = xn + static_cast<size_t>(ms) * E;

                float acc = 0.0f;
                for (int i = tid; i < E; i += WG) {
                    float v = xp[i];
                    acc += v * v;
                }
                float sg_s = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
                if (lane == 0) ssum[sg_id] = sg_s;
                it.barrier(sycl::access::fence_space::local_space);
                float tot = sycl::reduce_over_group(sg, ssum[lane], sycl::plus<float>());
                float inv = sycl::rsqrt(tot / static_cast<float>(E) + eps);
                for (int i = tid; i < E; i += WG) {
                    op[i] = xp[i] * inv * wp[i];
                }
            }
        );
    }));
}

// Scale by 1/hc + SiLU on hc_down rows + optional split of hc_inject rows
inline void launch_hc_silu_scale_split(
    sycl::queue& q, const float* lo_inject, float* lo_out, float* inject_out,
    int M, int hc_lr, int hc
) {
    const float inv_hc = 1.0f / static_cast<float>(hc);
    const int wg = 256;
    if (inject_out != nullptr) {
        const int stride = hc_lr + hc;
        const size_t total = static_cast<size_t>(M) * stride;
        const size_t glob = ((total + wg - 1) / wg) * wg;
        prof_emit(q.parallel_for(sycl::nd_range<1>(glob, wg), [=](sycl::nd_item<1> it) {
            size_t g = it.get_global_id(0);
            if (g >= total) return;
            int m = static_cast<int>(g / static_cast<size_t>(stride));
            int c = static_cast<int>(g % static_cast<size_t>(stride));
            float v = lo_inject[g] * inv_hc;
            if (c < hc_lr) {
                lo_out[static_cast<size_t>(m) * hc_lr + c] = v / (1.0f + sycl::exp(-v));
            } else {
                inject_out[static_cast<size_t>(m) * hc + (c - hc_lr)] = v;
            }
        }));
    } else {
        const size_t total = static_cast<size_t>(M) * hc_lr;
        const size_t glob = ((total + wg - 1) / wg) * wg;
        prof_emit(q.parallel_for(sycl::nd_range<1>(glob, wg), [=](sycl::nd_item<1> it) {
            size_t g = it.get_global_id(0);
            if (g >= total) return;
            float v = lo_inject[g] * inv_hc;
            lo_out[g] = v / (1.0f + sycl::exp(-v));
        }));
    }
}

// Pre-gated mean across HC streams: mixed[m, e] = (1/hc) * sum_s xn[m, s, e] * sigmoid(gate[m, s, e])
// Vectorized float4 fast path for hc=4 & 16B-aligned E%4==0 (4x fewer memory ops, 0 B spill!).
// Optional mixed_fp16 dual-stores clamped FP16 directly into XMX dP to eliminate downstream split_x<1>!
inline void launch_hc_pre_gated_mean(
    sycl::queue& q, const float* xn, const float* gate, float* mixed,
    int M, int hc, int E, sycl::half* mixed_fp16 = nullptr
) {
    const float inv_hc = 1.0f / static_cast<float>(hc);
    const bool vec4_hc4 = (hc == 4) && ((E & 3) == 0) &&
                          ((reinterpret_cast<uintptr_t>(xn) & 15u) == 0u) &&
                          ((reinterpret_cast<uintptr_t>(gate) & 15u) == 0u) &&
                          ((reinterpret_cast<uintptr_t>(mixed) & 15u) == 0u) &&
                          (!mixed_fp16 || ((reinterpret_cast<uintptr_t>(mixed_fp16) & 7u) == 0u));
    if (vec4_hc4) {
        const int E4 = E >> 2;
        const size_t total4 = static_cast<size_t>(M) * static_cast<size_t>(E4);
        constexpr size_t wg = 256;
        const size_t glob = ((total4 + wg - 1) / wg) * wg;
        const sycl::float4* xn4   = reinterpret_cast<const sycl::float4*>(xn);
        const sycl::float4* gate4 = reinterpret_cast<const sycl::float4*>(gate);
        sycl::float4* mix4        = reinterpret_cast<sycl::float4*>(mixed);
        sycl::half4* mix4_h       = reinterpret_cast<sycl::half4*>(mixed_fp16);
        prof_emit(q.parallel_for(sycl::nd_range<1>(glob, wg), [=](sycl::nd_item<1> it) {
            const size_t g = it.get_global_id(0);
            if (g >= total4) return;
            const size_t m  = g / static_cast<size_t>(E4);
            const size_t e4 = g % static_cast<size_t>(E4);
            const size_t base = m * (4u * static_cast<size_t>(E4)) + e4;
            float ax = 0.0f, ay = 0.0f, az = 0.0f, aw = 0.0f;
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const size_t idx = base + static_cast<size_t>(s) * static_cast<size_t>(E4);
                const sycl::float4 gv = gate4[idx];
                const sycl::float4 xv = xn4[idx];
                ax += xv.x() * (1.0f / (1.0f + sycl::exp(-gv.x())));
                ay += xv.y() * (1.0f / (1.0f + sycl::exp(-gv.y())));
                az += xv.z() * (1.0f / (1.0f + sycl::exp(-gv.z())));
                aw += xv.w() * (1.0f / (1.0f + sycl::exp(-gv.w())));
            }
            const float ox = ax * 0.25f, oy = ay * 0.25f, oz = az * 0.25f, ow = aw * 0.25f;
            mix4[g] = sycl::float4(ox, oy, oz, ow);
            if (mix4_h) {
                mix4_h[g] = sycl::half4(
                    static_cast<sycl::half>(sycl::clamp(ox, -65504.0f, 65504.0f)),
                    static_cast<sycl::half>(sycl::clamp(oy, -65504.0f, 65504.0f)),
                    static_cast<sycl::half>(sycl::clamp(oz, -65504.0f, 65504.0f)),
                    static_cast<sycl::half>(sycl::clamp(ow, -65504.0f, 65504.0f))
                );
            }
        }));
        return;
    }
    const size_t total = static_cast<size_t>(M) * E;
    const int wg = 256;
    const size_t glob = ((total + wg - 1) / wg) * wg;
    prof_emit(q.parallel_for(sycl::nd_range<1>(glob, wg), [=](sycl::nd_item<1> it) {
        size_t g = it.get_global_id(0);
        if (g >= total) return;
        size_t m = g / static_cast<size_t>(E);
        size_t e = g % static_cast<size_t>(E);
        const size_t base = m * static_cast<size_t>(hc) * E + e;
        float acc = 0.0f;
        for (int s = 0; s < hc; ++s) {
            size_t idx = base + static_cast<size_t>(s) * E;
            float gv = gate[idx];
            acc += xn[idx] * (1.0f / (1.0f + sycl::exp(-gv)));
        }
        const float outv = acc * inv_hc;
        mixed[g] = outv;
        if (mixed_fp16) mixed_fp16[g] = static_cast<sycl::half>(sycl::clamp(outv, -65504.0f, 65504.0f));
    }));
}

// Post-combine scatter: res_hc[m, s, e] += block_out[m, e] * (2 * sigmoid(inject[m, s]))
inline void launch_hc_post_combine(
    sycl::queue& q, float* res_hc, const float* block_out, const float* inject,
    int M, int hc, int E
) {
    const size_t total = static_cast<size_t>(M) * E;
    const int wg = 256;
    const size_t glob = ((total + wg - 1) / wg) * wg;
    prof_emit(q.parallel_for(sycl::nd_range<1>(glob, wg), [=](sycl::nd_item<1> it) {
        size_t g = it.get_global_id(0);
        if (g >= total) return;
        size_t m = g / static_cast<size_t>(E);
        size_t e = g % static_cast<size_t>(E);
        float bv = block_out[g];
        const float* inj = inject + m * static_cast<size_t>(hc);
        float* rhc = res_hc + m * static_cast<size_t>(hc) * E + e;
        for (int s = 0; s < hc; ++s) {
            float w = 2.0f / (1.0f + sycl::exp(-inj[s]));
            rhc[static_cast<size_t>(s) * E] += bv * w;
        }
    }));
}

// Fused HC Post-Combine + Next HC Grouped RMSNorm (eliminates 79 launches/step + 79x32KB res_hc re-reads!)
// Updates res_hc[m, s, e] += block_out[m, e] * (2 * sigmoid(inject[m, s])) AND writes next_xn[m, s, e]
// in ONE 1-pass float4 register sweep (0-ULP bit-exact to separate hc_post_combine + hc_grouped_rmsnorm, 0 B spill!).
struct HcPostCombineAndNorm2048Kernel {
    static constexpr int SG = 16;
    static constexpr int NSG = 16;
    static constexpr int WG = NSG * SG;
    float* res_hc;
    const float* block_out;
    const float* inject;
    const float* next_w_norm;
    float* next_xn;
    sycl::half* next_xn_fp16;
    sycl::ext::oneapi::bfloat16* next_xn_bf16;
    size_t next_xn_bf16_plane;
    int hc;
    float eps;
    sycl::local_accessor<float, 1> ssum;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>
        };
    }

    void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const int ms    = static_cast<int>(it.get_group(0));
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane  = static_cast<int>(sg.get_local_linear_id());
        const int tid   = sg_id * SG + lane;
        const int m     = ms / hc;
        const int s     = ms % hc;

        const float w_inj = 2.0f / (1.0f + sycl::exp(-inject[ms]));
        sycl::float4* r4       = reinterpret_cast<sycl::float4*>(res_hc      + static_cast<size_t>(ms) * 2048);
        const sycl::float4* b4 = reinterpret_cast<const sycl::float4*>(block_out   + static_cast<size_t>(m)  * 2048);
        const sycl::float4* w4 = reinterpret_cast<const sycl::float4*>(next_w_norm + static_cast<size_t>(s)  * 2048);
        sycl::float4* o4       = reinterpret_cast<sycl::float4*>(next_xn     + static_cast<size_t>(ms) * 2048);

        const sycl::float4 rv0 = r4[tid];
        const sycl::float4 rv1 = r4[tid + 256];
        const sycl::float4 bv0 = b4[tid];
        const sycl::float4 bv1 = b4[tid + 256];

        const sycl::float4 v0(rv0.x() + bv0.x() * w_inj, rv0.y() + bv0.y() * w_inj,
                              rv0.z() + bv0.z() * w_inj, rv0.w() + bv0.w() * w_inj);
        const sycl::float4 v1(rv1.x() + bv1.x() * w_inj, rv1.y() + bv1.y() * w_inj,
                              rv1.z() + bv1.z() * w_inj, rv1.w() + bv1.w() * w_inj);
        r4[tid]       = v0;
        r4[tid + 256] = v1;

        const float acc = v0.x() * v0.x() + v0.y() * v0.y() + v0.z() * v0.z() + v0.w() * v0.w()
                        + v1.x() * v1.x() + v1.y() * v1.y() + v1.z() * v1.z() + v1.w() * v1.w();
        const float sg_s = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
        if (lane == 0) ssum[sg_id] = sg_s;
        it.barrier(sycl::access::fence_space::local_space);
        const float tot = sycl::reduce_over_group(sg, ssum[lane], sycl::plus<float>());
        const float inv = sycl::rsqrt(tot * (1.0f / 2048.0f) + eps);

        const sycl::float4 wv0 = w4[tid];
        const sycl::float4 wv1 = w4[tid + 256];
        const sycl::float4 y0(v0.x() * inv * wv0.x(), v0.y() * inv * wv0.y(),
                              v0.z() * inv * wv0.z(), v0.w() * inv * wv0.w());
        const sycl::float4 y1(v1.x() * inv * wv1.x(), v1.y() * inv * wv1.y(),
                              v1.z() * inv * wv1.z(), v1.w() * inv * wv1.w());
        o4[tid]       = y0;
        o4[tid + 256] = y1;
        if (next_xn_fp16) {
            sycl::half4* h4 = reinterpret_cast<sycl::half4*>(next_xn_fp16 + static_cast<size_t>(ms) * 2048);
            h4[tid]       = sycl::half4(static_cast<sycl::half>(y0.x()), static_cast<sycl::half>(y0.y()),
                                        static_cast<sycl::half>(y0.z()), static_cast<sycl::half>(y0.w()));
            h4[tid + 256] = sycl::half4(static_cast<sycl::half>(y1.x()), static_cast<sycl::half>(y1.y()),
                                        static_cast<sycl::half>(y1.z()), static_cast<sycl::half>(y1.w()));
        } else if (next_xn_bf16) {
            auto pack_bf4 = [](sycl::float4 v, sycl::uint2& p0, sycl::uint2& p1) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
                uint16_t a0, b0, a1, b1, a2, b2, a3, b3;
                bf16_split2(v.x(), a0, b0);
                bf16_split2(v.y(), a1, b1);
                bf16_split2(v.z(), a2, b2);
                bf16_split2(v.w(), a3, b3);
                p0 = sycl::uint2(static_cast<uint32_t>(a0) | (static_cast<uint32_t>(a1) << 16u),
                                 static_cast<uint32_t>(a2) | (static_cast<uint32_t>(a3) << 16u));
                p1 = sycl::uint2(static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16u),
                                 static_cast<uint32_t>(b2) | (static_cast<uint32_t>(b3) << 16u));
            };
            sycl::uint2 p0a, p1a, p0b, p1b;
            pack_bf4(y0, p0a, p1a);
            pack_bf4(y1, p0b, p1b);
            sycl::uint2* q0 = reinterpret_cast<sycl::uint2*>(next_xn_bf16 + static_cast<size_t>(ms) * 2048);
            sycl::uint2* q1 = reinterpret_cast<sycl::uint2*>(next_xn_bf16 + next_xn_bf16_plane + static_cast<size_t>(ms) * 2048);
            q0[tid]       = p0a;
            q0[tid + 256] = p0b;
            q1[tid]       = p1a;
            q1[tid + 256] = p1b;
        }
    }
};

inline void launch_hc_post_combine_and_norm(
    sycl::queue& q,
    float* res_hc, const float* block_out, const float* inject,
    const float* next_w_norm, float* next_xn,
    int M, int hc, int E, float eps,
    sycl::half* next_xn_fp16 = nullptr,
    sycl::ext::oneapi::bfloat16* next_xn_bf16 = nullptr,
    size_t next_xn_bf16_plane = 0
) {
    const bool vec4_2048 = (E == 2048) &&
                           ((reinterpret_cast<uintptr_t>(res_hc) & 15u) == 0u) &&
                           ((reinterpret_cast<uintptr_t>(block_out) & 15u) == 0u) &&
                           ((reinterpret_cast<uintptr_t>(next_w_norm) & 15u) == 0u) &&
                           ((reinterpret_cast<uintptr_t>(next_xn) & 15u) == 0u) &&
                           (!next_xn_fp16 || ((reinterpret_cast<uintptr_t>(next_xn_fp16) & 7u) == 0u)) &&
                           (!next_xn_bf16 || ((reinterpret_cast<uintptr_t>(next_xn_bf16) & 7u) == 0u && ((next_xn_bf16_plane & 3u) == 0u)));
    if (vec4_2048) {
        const int n_groups = M * hc;
        constexpr int WG = HcPostCombineAndNorm2048Kernel::WG;
        constexpr int NSG = HcPostCombineAndNorm2048Kernel::NSG;
        prof_emit(q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> ssum(NSG, h);
            h.parallel_for(
                sycl::nd_range<1>(static_cast<size_t>(n_groups) * WG, WG),
                HcPostCombineAndNorm2048Kernel{res_hc, block_out, inject, next_w_norm, next_xn, next_xn_fp16, next_xn_bf16, next_xn_bf16_plane, hc, eps, ssum}
            );
        }));
        return;
    }
    launch_hc_post_combine(q, res_hc, block_out, inject, M, hc, E);
    launch_hc_grouped_rmsnorm(q, res_hc, next_w_norm, next_xn, M, hc, E, eps);
}

// Fused PLE gate + value gating + conv pre-norm (replaces 7 ops with 1 WG kernel, 0 B spill!)
// Exact match to qwen4exp.cpp:1454-1480.
inline void launch_ple_gate_norm(
    sycl::queue& q,
    const float* key,          // [M, hc, E]
    const float* hidden,       // [M, hc, E]
    const float* value,        // [M, E]
    const float* w_norm_key,   // [hc, E]
    const float* w_norm_query, // [hc, E]
    const float* w_norm_conv,  // [hc, E]
    float* gated_out,          // [M, hc, E]
    float* norm_conv_out,      // [M, hc, E]
    int M, int hc, int E, float eps
) {
    constexpr int WG = 256;
    const int n_groups = M * hc;
    const float inv_sqrt_e = 1.0f / std::sqrt(static_cast<float>(E));
    prof_emit(q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sk(WG, h);
        sycl::local_accessor<float, 1> sq(WG, h);
        sycl::local_accessor<float, 1> sdot(WG, h);
        sycl::local_accessor<float, 1> sgate(WG, h);
        h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(n_groups) * WG, WG), [=](sycl::nd_item<1> it) {
            int ms  = static_cast<int>(it.get_group(0));
            int tid = static_cast<int>(it.get_local_id(0));
            int m   = ms / hc;
            int s   = ms % hc;
            const float* kp = key    + static_cast<size_t>(ms) * E;
            const float* qp = hidden + static_cast<size_t>(ms) * E;
            const float* vp = value  + static_cast<size_t>(m)  * E;
            const float* wk = w_norm_key   + static_cast<size_t>(s) * E;
            const float* wq = w_norm_query + static_cast<size_t>(s) * E;
            const float* wc = w_norm_conv  + static_cast<size_t>(s) * E;
            float* go = gated_out     + static_cast<size_t>(ms) * E;
            float* no = norm_conv_out + static_cast<size_t>(ms) * E;

            // Pass 1: RMS norms of key and hidden simultaneously (dedicated sk/sq SLM buffers)
            float acc_k = 0.0f, acc_q = 0.0f;
            for (int i = tid; i < E; i += WG) {
                float kv = kp[i], qv = qp[i];
                acc_k += kv * kv;
                acc_q += qv * qv;
            }
            sk[tid] = acc_k;
            sq[tid] = acc_q;
            it.barrier(sycl::access::fence_space::local_space);
            for (int st = WG / 2; st > 0; st >>= 1) {
                if (tid < st) { sk[tid] += sk[tid + st]; sq[tid] += sq[tid + st]; }
                it.barrier(sycl::access::fence_space::local_space);
            }
            float inv_k = sycl::rsqrt(sk[0] / static_cast<float>(E) + eps);
            float inv_q = sycl::rsqrt(sq[0] / static_cast<float>(E) + eps);

            // Pass 2: per-stream dot product of normed key & normed query (dedicated sdot SLM buffer)
            float acc_dot = 0.0f;
            for (int i = tid; i < E; i += WG) {
                float kn = kp[i] * inv_k * wk[i];
                float qn = qp[i] * inv_q * wq[i];
                acc_dot += kn * qn;
            }
            sdot[tid] = acc_dot;
            it.barrier(sycl::access::fence_space::local_space);
            for (int st = WG / 2; st > 0; st >>= 1) {
                if (tid < st) sdot[tid] += sdot[tid + st];
                it.barrier(sycl::access::fence_space::local_space);
            }
            float sc = sdot[0] * inv_sqrt_e;
            float asc = sycl::fabs(sc);
            float mag = sycl::sqrt(asc > 1e-6f ? asc : 1e-6f);
            float sgn = (sc > 0.0f) ? 1.0f : ((sc < 0.0f) ? -1.0f : 0.0f);
            float gate = 1.0f / (1.0f + sycl::exp(-(sgn * mag)));

            // Pass 3: gated = value * gate, plus RMS norm sum of gated (dedicated sgate SLM buffer)
            float acc_g = 0.0f;
            for (int i = tid; i < E; i += WG) {
                float gv = vp[i] * gate;
                go[i] = gv;
                acc_g += gv * gv;
            }
            sgate[tid] = acc_g;
            it.barrier(sycl::access::fence_space::local_space);
            for (int st = WG / 2; st > 0; st >>= 1) {
                if (tid < st) sgate[tid] += sgate[tid + st];
                it.barrier(sycl::access::fence_space::local_space);
            }
            float inv_g = sycl::rsqrt(sgate[0] / static_cast<float>(E) + eps);

            // Pass 4: normalized gated value for dilated conv1d
            for (int i = tid; i < E; i += WG) {
                no[i] = go[i] * inv_g * wc[i];
            }
        });
    }));
}

// Fused PLE Dilated Causal Conv1d (kern=4, dil=3, hist=9) + SiLU + res_hc += gated + conv_out
// All 9 history slots held in pure scalar SSA registers (0 B spill / 0 B private memory!).
// Exact match to qwen4exp.cpp:1482-1513.
// Wave-8I TREE = true (DDTree verify, ring mode only): row m (depth d) reads its taps at lags 3/6/9 from its own
// ancestors' rows (norm_conv_in[anc]) or, past the root, from the committed state held in registers; it writes its
// own post-row 9-tap state (its ancestor path) to ring slab (ring_active + m), so the commit only rotates the slab
// index to the accepted leaf. The tap arithmetic is the chain's own expression on the same values (0 ULP).
template <bool TREE>
inline void launch_ple_dilated_conv1d_add_impl(
    sycl::queue& q,
    const float* norm_conv_in, const float* gated_in, const float* conv_w,
    float* conv_state, float* res_hc, int M, int hc_dim,
    float* state_snaps, int ring_n_slabs, int ring_active, DdTreePlan tree
) {
    constexpr int WG = 256;
    const size_t glob = ((static_cast<size_t>(hc_dim) + WG - 1) / WG) * WG;
    const size_t snap_stride = static_cast<size_t>(hc_dim) * 9;
    prof_emit(q.parallel_for(sycl::nd_range<1>(glob, WG), [=](sycl::nd_item<1> it) {
        int c = static_cast<int>(it.get_global_id(0));
        if (c >= hc_dim) return;
        const float* cw = conv_w + static_cast<size_t>(c) * 4;
        float w0 = cw[0], w1 = cw[1], w2 = cw[2], w3 = cw[3];
        const bool ring_mode = (ring_n_slabs > 1);
        float* st = conv_state + (ring_mode ? (static_cast<size_t>(ring_active) * snap_stride) : 0u)
                               + static_cast<size_t>(c) * 9;
        float s0 = st[0], s1 = st[1], s2 = st[2], s3 = st[3], s4 = st[4];
        float s5 = st[5], s6 = st[6], s7 = st[7], s8 = st[8];

        for (int m = 0; m < M; ++m) {
            size_t idx = static_cast<size_t>(m) * hc_dim + c;
            float cur = norm_conv_in[idx];
            if constexpr (TREE) {
                // Value at logical offset x (relative to pos0) on row m's ancestor path; x < 0 -> committed state
                // slot 9 + x (s8 = pos0 - 1 ... s0 = pos0 - 9), selected without any private-array indexing.
                const uint32_t anc = ddt_anc(tree, m);
                auto tap = [&](int x) -> float {
                    if (x >= 0) {
                        const int a = ddt_anc_at_depth(anc, x);
                        return norm_conv_in[static_cast<size_t>(a) * hc_dim + c];
                    }
                    const int i = 9 + x;
                    return i == 0 ? s0 : i == 1 ? s1 : i == 2 ? s2 : i == 3 ? s3 : i == 4 ? s4
                         : i == 5 ? s5 : i == 6 ? s6 : i == 7 ? s7 : s8;
                };
                const int d = ddt_depth(tree, m);
                const float t9 = tap(d - 9), t6 = tap(d - 6), t3 = tap(d - 3);
                float y = t9 * w0 + t6 * w1 + t3 * w2 + cur * w3;
                float act = y / (1.0f + sycl::exp(-y));
                res_hc[idx] += gated_in[idx] + act;
                const int dst_slot = (ring_active + m) % ring_n_slabs;
                float* sp = conv_state + static_cast<size_t>(dst_slot) * snap_stride + static_cast<size_t>(c) * 9;
                sp[0] = tap(d - 8); sp[1] = tap(d - 7); sp[2] = tap(d - 6); sp[3] = tap(d - 5); sp[4] = tap(d - 4);
                sp[5] = tap(d - 3); sp[6] = tap(d - 2); sp[7] = tap(d - 1); sp[8] = cur;
            } else {
                float y = s0 * w0 + s3 * w1 + s6 * w2 + cur * w3;
                s0 = s1; s1 = s2; s2 = s3; s3 = s4; s4 = s5;
                s5 = s6; s6 = s7; s7 = s8; s8 = cur;
                float act = y / (1.0f + sycl::exp(-y));
                res_hc[idx] += gated_in[idx] + act;
                if (ring_mode) {
                    int dst_slot = (ring_active + m) % ring_n_slabs;
                    float* sp = conv_state + static_cast<size_t>(dst_slot) * snap_stride + static_cast<size_t>(c) * 9;
                    sp[0] = s0; sp[1] = s1; sp[2] = s2; sp[3] = s3; sp[4] = s4;
                    sp[5] = s5; sp[6] = s6; sp[7] = s7; sp[8] = s8;
                } else if (state_snaps && m < M - 1) {
                    float* sp = state_snaps + static_cast<size_t>(m) * snap_stride + static_cast<size_t>(c) * 9;
                    sp[0] = s0; sp[1] = s1; sp[2] = s2; sp[3] = s3; sp[4] = s4;
                    sp[5] = s5; sp[6] = s6; sp[7] = s7; sp[8] = s8;
                }
            }
        }
        if constexpr (!TREE) {
            if (!ring_mode) {
                st[0] = s0; st[1] = s1; st[2] = s2; st[3] = s3; st[4] = s4;
                st[5] = s5; st[6] = s6; st[7] = s7; st[8] = s8;
            }
        }
    }));
}

inline void launch_ple_dilated_conv1d_add(
    sycl::queue& q,
    const float* norm_conv_in, // [M, hc_dim]
    const float* gated_in,     // [M, hc_dim]
    const float* conv_w,       // [hc_dim, 4]
    float* conv_state,         // [hc_dim, 9] (or ring base [ring_n_slabs, hc_dim, 9] when ring_n_slabs > 1)
    float* res_hc,             // [M, hc_dim] updated in-place
    int M, int hc_dim,
    float* state_snaps = nullptr, // optional [(M-1), hc_dim, 9] legacy snapshot mode
    int ring_n_slabs = 0,         // >1 => zero-copy ring-slab mode: write step m state to (ring_active + m) % ring_n_slabs
    int ring_active = 0
) {
    launch_ple_dilated_conv1d_add_impl<false>(q, norm_conv_in, gated_in, conv_w, conv_state, res_hc, M, hc_dim,
                                              state_snaps, ring_n_slabs, ring_active, DdTreePlan{});
}

// Wave-8I DDTree verify twin (ring mode required: ring_n_slabs >= M; row m's post-state -> slab ring_active + m).
inline void launch_ple_dilated_conv1d_add_tree(
    sycl::queue& q, const float* norm_conv_in, const float* gated_in, const float* conv_w,
    float* conv_state_ring, float* res_hc, int M, int hc_dim, int ring_n_slabs, int ring_active, const DdTreePlan& tree
) {
    if (M != tree.n || M < 2 || M > kDdTreeRows || ring_n_slabs < M)
        throw std::invalid_argument("launch_ple_dilated_conv1d_add_tree: needs a ring of >= M slabs and M == tree rows");
    launch_ple_dilated_conv1d_add_impl<true>(q, norm_conv_in, gated_in, conv_w, conv_state_ring, res_hc, M, hc_dim,
                                             nullptr, ring_n_slabs, ring_active, tree);
}

// Wide-batch PLE Dilated Causal Conv1d (kern=4, dil=3, hist=9) + SiLU + res_hc += gated + conv_out
// Reads/updates conv_state[d_slots[b]] independently per sequence b in 0..B-1 (auto-zeroes when d_pos[b] == 0).
// Pure scalar SSA registers: 0 B spill / 0 B private memory.
inline void launch_ple_dilated_conv1d_add_wide(
    sycl::queue& q,
    const float* norm_conv_in, // [B, hc_dim]
    const float* gated_in,     // [B, hc_dim]
    const float* conv_w,       // [hc_dim, 4]
    float* conv_state,         // [wide_slots, hc_dim, 9]
    float* res_hc,             // [B, hc_dim] updated in-place
    int B, int hc_dim,
    const int32_t* d_slots,    // [B]
    const int32_t* d_pos       // [B]
) {
    constexpr int WG = 256;
    const size_t total = static_cast<size_t>(B) * static_cast<size_t>(hc_dim);
    const size_t glob = ((total + WG - 1) / WG) * WG;
    const size_t slot_stride = static_cast<size_t>(hc_dim) * 9;
    prof_emit(q.parallel_for(sycl::nd_range<1>(glob, WG), [=](sycl::nd_item<1> it) {
        size_t idx = it.get_global_id(0);
        if (idx >= total) return;
        int b = static_cast<int>(idx / static_cast<size_t>(hc_dim));
        int c = static_cast<int>(idx % static_cast<size_t>(hc_dim));
        int s = d_slots[b];
        int p = d_pos[b];

        const float* cw = conv_w + static_cast<size_t>(c) * 4;
        float w0 = cw[0], w1 = cw[1], w2 = cw[2], w3 = cw[3];
        float* st = conv_state + static_cast<size_t>(s) * slot_stride + static_cast<size_t>(c) * 9;

        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f, s4 = 0.0f;
        float s5 = 0.0f, s6 = 0.0f, s7 = 0.0f, s8 = 0.0f;
        if (p > 0) {
            s0 = st[0]; s1 = st[1]; s2 = st[2]; s3 = st[3]; s4 = st[4];
            s5 = st[5]; s6 = st[6]; s7 = st[7]; s8 = st[8];
        }

        float cur = norm_conv_in[idx];
        float y = s0 * w0 + s3 * w1 + s6 * w2 + cur * w3;
        float act = y / (1.0f + sycl::exp(-y));
        res_hc[idx] += gated_in[idx] + act;

        st[0] = s1; st[1] = s2; st[2] = s3; st[3] = s4; st[4] = s5;
        st[5] = s6; st[6] = s7; st[7] = s8; st[8] = cur;
    }));
}

// Qwen4 GDN beta & gate from merged [M, 2*H_v] (rows 0..H_v-1 = beta, H_v..2*H_v-1 = alpha)
inline void launch_gdn_beta_g_merged(
    sycl::queue& q,
    const float* ba_raw,
    const float* dt_bias, const float* ssm_a,
    float* beta_out, float* g_out,
    int M, int H_v
) {
    const int total = M * H_v;
    const int wg = 128;
    const int glob = ((total + wg - 1) / wg) * wg;
    prof_emit(q.parallel_for(sycl::nd_range<1>(glob, wg), [=](sycl::nd_item<1> it) {
        int idx = static_cast<int>(it.get_global_id(0));
        if (idx >= total) return;
        int m = idx / H_v;
        int h = idx % H_v;
        const float* row = ba_raw + static_cast<size_t>(m) * (2 * H_v);
        float br = row[h];
        float ar = row[H_v + h];
        beta_out[idx] = 1.0f / (1.0f + sycl::exp(-br));
        float a = ar + dt_bias[h];
        float sp = (a > 20.0f) ? a : sycl::log1p(sycl::exp(a));
        g_out[idx] = sp * ssm_a[h];
    }));
}

// Strided GDN Conv1d + SiLU + Q/K/V split with optional per-step snapshot OR zero-copy ring-slab rotation
inline void launch_conv1d_silu_split_strided(
    sycl::queue& q,
    const float* qkvz_in, int in_row_stride,
    const float* conv_w, float* conv_state,
    float* q_out, float* k_out, float* v_out,
    int M, int qk_dim, int v_dim,
    float* state_snaps = nullptr,       // optional [(M-1), snap_stride] legacy snapshot mode
    size_t snap_stride_elems = 0,       // 0 => default conv_dim * 3
    int ring_n_slabs = 0,               // >1 => zero-copy ring-slab mode on conv_state[0..ring_n_slabs-1]
    int ring_active = 0
) {
    const int conv_dim = 2 * qk_dim + v_dim;
    const int wg = 256;
    const int glob = ((conv_dim + wg - 1) / wg) * wg;
    const size_t snap_stride = snap_stride_elems ? snap_stride_elems : (static_cast<size_t>(conv_dim) * 3);
    prof_emit(q.parallel_for(sycl::nd_range<1>(glob, wg), [=](sycl::nd_item<1> it) {
        int c = static_cast<int>(it.get_global_id(0));
        if (c >= conv_dim) return;
        const float* cw = conv_w + static_cast<size_t>(c) * 4;
        float w0 = cw[0], w1 = cw[1], w2 = cw[2], w3 = cw[3];
        const bool ring_mode = (ring_n_slabs > 1);
        float* st = conv_state + (ring_mode ? (static_cast<size_t>(ring_active) * snap_stride) : 0u)
                               + static_cast<size_t>(c) * 3;
        float s0 = st[0], s1 = st[1], s2 = st[2];

        for (int m = 0; m < M; ++m) {
            float cur = qkvz_in[static_cast<size_t>(m) * in_row_stride + c];
            float y = s0 * w0 + s1 * w1 + s2 * w2 + cur * w3;
            s0 = s1; s1 = s2; s2 = cur;
            float act = y / (1.0f + sycl::exp(-y));
            if (c < qk_dim)          q_out[static_cast<size_t>(m) * qk_dim + c] = act;
            else if (c < 2 * qk_dim) k_out[static_cast<size_t>(m) * qk_dim + (c - qk_dim)] = act;
            else                     v_out[static_cast<size_t>(m) * v_dim  + (c - 2 * qk_dim)] = act;
            if (ring_mode) {
                int dst_slot = (ring_active + m) % ring_n_slabs;
                float* sp = conv_state + static_cast<size_t>(dst_slot) * snap_stride + static_cast<size_t>(c) * 3;
                sp[0] = s0; sp[1] = s1; sp[2] = s2;
            } else if (state_snaps && m < M - 1) {
                float* sp = state_snaps + static_cast<size_t>(m) * snap_stride + static_cast<size_t>(c) * 3;
                sp[0] = s0; sp[1] = s1; sp[2] = s2;
            }
        }
        if (!ring_mode) {
            st[0] = s0; st[1] = s1; st[2] = s2;
        }
    }));
}

// Wide-batch strided GDN Conv1d + SiLU + Q/K/V split: reads/updates slot d_slots[b] independently.
// Auto-zeroes history when d_pos[b] == 0 so slots can be reused across requests without memset.
// Pure scalar SSA registers: 0 B spill / 0 B private memory.
inline void launch_conv1d_silu_split_strided_wide(
    sycl::queue& q,
    const float* qkvz_in, int in_row_stride,
    const float* conv_w, float* conv_state_base, // slot 0's [conv_dim, 3] for this layer
    size_t slot_stride_elems,                    // stride in floats between slot s and slot s+1
    float* q_out, float* k_out, float* v_out,
    int B, int qk_dim, int v_dim,
    const int32_t* d_slots, const int32_t* d_pos
) {
    const int conv_dim = 2 * qk_dim + v_dim;
    const size_t total = static_cast<size_t>(B) * static_cast<size_t>(conv_dim);
    constexpr int WG = 256;
    const size_t glob = ((total + WG - 1) / WG) * WG;
    prof_emit(q.parallel_for(sycl::nd_range<1>(glob, WG), [=](sycl::nd_item<1> it) {
        size_t idx = it.get_global_id(0);
        if (idx >= total) return;
        int b = static_cast<int>(idx / static_cast<size_t>(conv_dim));
        int c = static_cast<int>(idx % static_cast<size_t>(conv_dim));
        int s = d_slots[b];
        int p = d_pos[b];

        const float* cw = conv_w + static_cast<size_t>(c) * 4;
        float w0 = cw[0], w1 = cw[1], w2 = cw[2], w3 = cw[3];
        float* st = conv_state_base + static_cast<size_t>(s) * slot_stride_elems + static_cast<size_t>(c) * 3;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
        if (p > 0) {
            s0 = st[0]; s1 = st[1]; s2 = st[2];
        }

        float cur = qkvz_in[static_cast<size_t>(b) * in_row_stride + c];
        float y = s0 * w0 + s1 * w1 + s2 * w2 + cur * w3;
        float act = y / (1.0f + sycl::exp(-y));
        if (c < qk_dim)          q_out[static_cast<size_t>(b) * qk_dim + c] = act;
        else if (c < 2 * qk_dim) k_out[static_cast<size_t>(b) * qk_dim + (c - qk_dim)] = act;
        else                     v_out[static_cast<size_t>(b) * v_dim  + (c - 2 * qk_dim)] = act;

        st[0] = s1; st[1] = s2; st[2] = cur;
    }));
}

// High-Occupancy 0-ULP Bit-Exact SLM-Batched Qwen4 GDN Prefill (S=128, T=16 tokens/batch, 4 rows/SG).
//   - 8 SGs/WG x 4 rows/SG = 32 rows/WG -> 4 WGs/head x 32 heads = 128 WGs (grf_size<128>, 0 B spill!).
//   - 18.5 KB SLM per WG: loads K[16,128], Q[16,128], V[16,32], decay[16], beta[16] cooperatively ONCE per 16 tokens:
//     * 16x fewer global K/Q loads & 0-cycle SLM 1-to-8 broadcast across all 8 SGs!
//     * 128x fewer sycl::exp() calls (only 16 threads in SG0 compute exp(g) per 16 tokens)!
//     * 4 rows/SG quadruples FMA ILP (hiding reduce_over_group latency) and quarters SLM K/Q reads!
//     * 100% coalesced 64B global stores of out via in-place V_slm reuse!
//   - Identical IEEE FP32 recurrence order to launch_gdn_step_qwen4_impl -> 0-ULP bit-exact, 0 B spill/private/scratch!
struct GdnPrefillSlm128Kernel {
    static constexpr int SG = 16;
    static constexpr int WG_SG = 16;   // 256 threads/WG -> 128 WGs x 16 SGs = 2048 SGs = 100% BMG occupancy!
    static constexpr int S = 128;
    static constexpr int N_P = S / SG; // 8 floats/lane
    static constexpr int T = 16;       // 16 tokens per SLM batch (1 token/SG cooperative load, 72.5 KB/core <= 128 KB!)
    static constexpr int ROWS_WG = 32; // 2 rows per SG x 16 SGs

    const float* Q;
    const float* K;
    const float* V;
    const float* g;
    const float* beta;
    float* ssm_state;
    float* out;
    int M, H_k, H_v, hv_offset;
    int hf_v_per_k; // 0 => GGUF planar (hv_offset+h_v)%H_k; >0 => HF grouped ((hv_offset+h_v)/hf_v_per_k)%H_k
    float q_scale;
    sycl::local_accessor<float, 1> K_slm; // T * S = 2048 f32 (8 KB)
    sycl::local_accessor<float, 1> Q_slm; // T * S = 2048 f32 (8 KB)
    sycl::local_accessor<float, 1> V_slm; // T * 32 = 512 f32 (2 KB, reused as out_slm)
    sycl::local_accessor<float, 1> D_slm; // T f32 (decay)
    sycl::local_accessor<float, 1> B_slm; // T f32 (beta)

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>
        };
    }

    void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const int sg_id = static_cast<int>(sg.get_group_linear_id()); // 0..15
        const int lane  = static_cast<int>(sg.get_local_linear_id()); // 0..15
        const int wg_id = static_cast<int>(it.get_group(0));
        const int h_v   = wg_id >> 2;             // 0..H_v-1
        const int j_wg  = (wg_id & 3) * ROWS_WG;  // 0, 32, 64, 96
        const int h_k   = (hf_v_per_k > 0) ? (((hv_offset + h_v) / hf_v_per_k) % H_k) : ((hv_offset + h_v) % H_k);
        const int j0    = j_wg + sg_id * 2 + 0;
        const int j1    = j_wg + sg_id * 2 + 1;
        const float qs  = q_scale;

        float* mptr0 = ssm_state + (static_cast<size_t>(h_v) * S + j0) * S;
        float* mptr1 = ssm_state + (static_cast<size_t>(h_v) * S + j1) * S;

        float m0_reg[N_P], m1_reg[N_P];
        #pragma unroll
        for (int p = 0; p < N_P; ++p) {
            const int d = lane + p * SG;
            m0_reg[p] = mptr0[d];
            m1_reg[p] = mptr1[d];
        }

        for (int m0 = 0; m0 < M; m0 += T) {
            const int L = (m0 + T <= M) ? T : (M - m0);

            // 1. Cooperative coalesced load of T=16 tokens of K, Q, V, decay, beta into SLM (1 token/SG!)
            if (sg_id < L) {
                const int m = m0 + sg_id;
                const size_t kq_base = (static_cast<size_t>(m) * H_k + h_k) * S;
                const float* kp = K + kq_base;
                const float* qp = Q + kq_base;
                float* ks   = &K_slm[sg_id * S];
                float* qs_p = &Q_slm[sg_id * S];
                #pragma unroll
                for (int p = 0; p < N_P; ++p) {
                    const int d = lane + p * SG;
                    ks[d]   = kp[d];
                    qs_p[d] = qp[d];
                }
                const float* vp = V + (static_cast<size_t>(m) * H_v + h_v) * S + j_wg;
                float* vs = &V_slm[sg_id * ROWS_WG];
                vs[lane]      = vp[lane];
                vs[16 + lane] = vp[16 + lane];
            }
            if (sg_id == 0 && lane < L) {
                const size_t gb_idx = static_cast<size_t>(m0 + lane) * H_v + h_v;
                D_slm[lane] = sycl::exp(g[gb_idx]);
                B_slm[lane] = beta[gb_idx];
            }
            it.barrier(sycl::access::fence_space::local_space);

            // 2. Pure-SLM, zero-branch, 2-row-per-SG recurrence across L <= 16 tokens (100% BMG occupancy!)
            for (int t = 0; t < L; ++t) {
                const float decay = D_slm[t];
                const float bv    = B_slm[t];
                const int voff    = t * ROWS_WG + sg_id * 2;
                const float vv0   = V_slm[voff + 0];
                const float vv1   = V_slm[voff + 1];
                const float* ks   = &K_slm[t * S];
                const float* qs_p = &Q_slm[t * S];

                float k_reg[N_P];
                float dot_mk0 = 0.0f, dot_mk1 = 0.0f;
                #pragma unroll
                for (int p = 0; p < N_P; ++p) {
                    const int d = lane + p * SG;
                    const float kv = ks[d];
                    k_reg[p] = kv;
                    m0_reg[p] *= decay;
                    m1_reg[p] *= decay;
                    dot_mk0 += m0_reg[p] * kv;
                    dot_mk1 += m1_reg[p] * kv;
                }
                const float delta0 = (vv0 - sycl::reduce_over_group(sg, dot_mk0, sycl::plus<float>())) * bv;
                const float delta1 = (vv1 - sycl::reduce_over_group(sg, dot_mk1, sycl::plus<float>())) * bv;

                float dot_mq0 = 0.0f, dot_mq1 = 0.0f;
                #pragma unroll
                for (int p = 0; p < N_P; ++p) {
                    const int d = lane + p * SG;
                    const float qv = qs_p[d];
                    const float kv = k_reg[p];
                    m0_reg[p] += delta0 * kv;
                    m1_reg[p] += delta1 * kv;
                    dot_mq0 += m0_reg[p] * qv;
                    dot_mq1 += m1_reg[p] * qv;
                }
                const float o0 = sycl::reduce_over_group(sg, dot_mq0, sycl::plus<float>()) * qs;
                const float o1 = sycl::reduce_over_group(sg, dot_mq1, sycl::plus<float>()) * qs;
                if (lane == 0) {
                    V_slm[voff + 0] = o0;
                    V_slm[voff + 1] = o1;
                }
            }
            it.barrier(sycl::access::fence_space::local_space);

            // 3. Cooperative coalesced 64B global store of out[m0..m0+L-1, h_v, j_wg..j_wg+31]
            if (sg_id < L) {
                const int m = m0 + sg_id;
                float* op = out + (static_cast<size_t>(m) * H_v + h_v) * S + j_wg;
                const float* os = &V_slm[sg_id * ROWS_WG];
                op[lane]      = os[lane];
                op[16 + lane] = os[16 + lane];
            }
            if (m0 + T < M) it.barrier(sycl::access::fence_space::local_space);
        }

        #pragma unroll
        for (int p = 0; p < N_P; ++p) {
            const int d = lane + p * SG;
            mptr0[d] = m0_reg[p];
            mptr1[d] = m1_reg[p];
        }
    }
};

// High-BW ESIMD GDN Prefill Kernel (S=128, T=16, R=2 rows/thread, WG=16 -> zero subgroup shuffles, 1.26x faster, grf_size<128>, 0 B spill!)
struct GdnPrefill128EsimdKernel {
    static constexpr int S = 128;
    static constexpr int T = 16;
    static constexpr int WG_TH = 16;
    static constexpr int ROWS_WG = 32;
    static constexpr int SLM_K = 0;
    static constexpr int SLM_Q = T * S * 4;
    static constexpr int SLM_V = 2 * T * S * 4;
    static constexpr int SLM_D = SLM_V + T * ROWS_WG * 4;
    static constexpr int SLM_B = SLM_D + T * 4;
    static constexpr int SLM_TOT = SLM_B + T * 4;

    const float* Q;
    const float* K;
    const float* V;
    const float* g;
    const float* beta;
    float* ssm_state;
    float* out;
    int M, H_k, H_v, hv_offset, hf_v_per_k;
    float q_scale;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>
        };
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        namespace es = sycl::ext::intel::esimd;
        constexpr auto al = es::properties{es::alignment<16>};
        es::slm_init<SLM_TOT>();

        const int wg_id = static_cast<int>(it.get_group(0));
        const int tid   = static_cast<int>(it.get_local_id(0));
        const int h_v   = wg_id >> 2;
        const int j_wg  = (wg_id & 3) * ROWS_WG;
        const int h_k   = (hf_v_per_k > 0) ? (((hv_offset + h_v) / hf_v_per_k) % H_k) : ((hv_offset + h_v) % H_k);
        const float qs  = q_scale;

        float* mp0 = ssm_state + (static_cast<size_t>(h_v) * S + static_cast<size_t>(j_wg + tid * 2 + 0)) * S;
        float* mp1 = ssm_state + (static_cast<size_t>(h_v) * S + static_cast<size_t>(j_wg + tid * 2 + 1)) * S;
        es::simd<float, 64> m0l = es::block_load<float, 64>(mp0 +  0, al);
        es::simd<float, 64> m0h = es::block_load<float, 64>(mp0 + 64, al);
        es::simd<float, 64> m1l = es::block_load<float, 64>(mp1 +  0, al);
        es::simd<float, 64> m1h = es::block_load<float, 64>(mp1 + 64, al);

        for (int m0 = 0; m0 < M; m0 += T) {
            const int L = (m0 + T <= M) ? T : (M - m0);
            if (tid < L) {
                const int m = m0 + tid;
                const size_t kq_base = (static_cast<size_t>(m) * static_cast<size_t>(H_k) + static_cast<size_t>(h_k)) * S;
                es::slm_block_store<float, 64>(static_cast<uint32_t>(SLM_K + (tid * S +  0) * 4), es::block_load<float, 64>(K + kq_base +  0, al));
                es::slm_block_store<float, 64>(static_cast<uint32_t>(SLM_K + (tid * S + 64) * 4), es::block_load<float, 64>(K + kq_base + 64, al));
                es::slm_block_store<float, 64>(static_cast<uint32_t>(SLM_Q + (tid * S +  0) * 4), es::block_load<float, 64>(Q + kq_base +  0, al));
                es::slm_block_store<float, 64>(static_cast<uint32_t>(SLM_Q + (tid * S + 64) * 4), es::block_load<float, 64>(Q + kq_base + 64, al));
                const float* vp = V + (static_cast<size_t>(m) * static_cast<size_t>(H_v) + static_cast<size_t>(h_v)) * S + j_wg;
                es::slm_block_store<float, ROWS_WG>(static_cast<uint32_t>(SLM_V + (tid * ROWS_WG) * 4), es::block_load<float, ROWS_WG>(vp, al));
                const size_t gb_idx = static_cast<size_t>(m) * static_cast<size_t>(H_v) + static_cast<size_t>(h_v);
                es::slm_scalar_store<float>(static_cast<uint32_t>(SLM_D + tid * 4), es::exp(g[gb_idx]));
                es::slm_scalar_store<float>(static_cast<uint32_t>(SLM_B + tid * 4), beta[gb_idx]);
            }
            es::barrier();

            for (int t = 0; t < L; ++t) {
                const float decay = es::slm_scalar_load<float>(static_cast<uint32_t>(SLM_D + t * 4));
                const float bv    = es::slm_scalar_load<float>(static_cast<uint32_t>(SLM_B + t * 4));
                const es::simd<float, 64> kl = es::slm_block_load<float, 64>(static_cast<uint32_t>(SLM_K + (t * S +  0) * 4));
                const es::simd<float, 64> kh = es::slm_block_load<float, 64>(static_cast<uint32_t>(SLM_K + (t * S + 64) * 4));
                const es::simd<float, 64> ql = es::slm_block_load<float, 64>(static_cast<uint32_t>(SLM_Q + (t * S +  0) * 4));
                const es::simd<float, 64> qh = es::slm_block_load<float, 64>(static_cast<uint32_t>(SLM_Q + (t * S + 64) * 4));
                const uint32_t voff = static_cast<uint32_t>(SLM_V + (t * ROWS_WG + tid * 2) * 4);
                es::simd<float, 2> vv = es::slm_block_load<float, 2>(voff);

                m0l *= decay; m0h *= decay;
                m1l *= decay; m1h *= decay;
                const es::simd<float, 64> p0 = m0l * kl + m0h * kh;
                const es::simd<float, 64> p1 = m1l * kl + m1h * kh;
                const float d0 = (float(vv[0]) - es::reduce<float>(p0, std::plus<>{})) * bv;
                const float d1 = (float(vv[1]) - es::reduce<float>(p1, std::plus<>{})) * bv;
                m0l += d0 * kl; m0h += d0 * kh;
                m1l += d1 * kl; m1h += d1 * kh;
                const es::simd<float, 64> o0v = m0l * ql + m0h * qh;
                const es::simd<float, 64> o1v = m1l * ql + m1h * qh;
                es::simd<float, 2> ov;
                ov[0] = es::reduce<float>(o0v, std::plus<>{}) * qs;
                ov[1] = es::reduce<float>(o1v, std::plus<>{}) * qs;
                es::slm_block_store<float, 2>(voff, ov);
            }
            es::barrier();

            if (tid < L) {
                const int m = m0 + tid;
                float* op = out + (static_cast<size_t>(m) * static_cast<size_t>(H_v) + static_cast<size_t>(h_v)) * S + j_wg;
                es::block_store<float, ROWS_WG>(op, es::slm_block_load<float, ROWS_WG>(static_cast<uint32_t>(SLM_V + (tid * ROWS_WG) * 4)), al);
            }
            if (m0 + T < M) es::barrier();
        }
        es::block_store<float, 64>(mp0 +  0, m0l, al);
        es::block_store<float, 64>(mp0 + 64, m0h, al);
        es::block_store<float, 64>(mp1 +  0, m1l, al);
        es::block_store<float, 64>(mp1 + 64, m1h, al);
    }
};

inline void launch_gdn_chunkwise_prefill_128(
    sycl::queue& q,
    const float* Q, const float* K, const float* V,
    const float* g, const float* beta,
    float* ssm_state, float* out,
    int M, int H_k, int H_v, int hv_offset = 0,
    int hf_v_per_k = 0
) {
    using KType = GdnPrefillSlm128Kernel;
    const int num_wgs = H_v * 4;
    const float q_scale = 1.0f / std::sqrt(static_cast<float>(KType::S));
    static const bool use_esimd_gdn = env_flag("B70_ESIMD_GDN", true);
    if (use_esimd_gdn &&
        ((reinterpret_cast<uintptr_t>(Q) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(K) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(V) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(ssm_state) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(out) & 15u) == 0u)) {
        prof_emit(q.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(num_wgs) * GdnPrefill128EsimdKernel::WG_TH, GdnPrefill128EsimdKernel::WG_TH),
            GdnPrefill128EsimdKernel{Q, K, V, g, beta, ssm_state, out, M, H_k, H_v, hv_offset, hf_v_per_k, q_scale}
        ));
        return;
    }
    prof_emit(q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> K_slm(KType::T * KType::S, h);
        sycl::local_accessor<float, 1> Q_slm(KType::T * KType::S, h);
        sycl::local_accessor<float, 1> V_slm(KType::T * KType::ROWS_WG, h);
        sycl::local_accessor<float, 1> D_slm(KType::T, h);
        sycl::local_accessor<float, 1> B_slm(KType::T, h);
        h.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(num_wgs) * KType::WG_SG * KType::SG, KType::WG_SG * KType::SG),
            KType{Q, K, V, g, beta, ssm_state, out, M, H_k, H_v, hv_offset, hf_v_per_k, q_scale,
                  K_slm, Q_slm, V_slm, D_slm, B_slm}
        );
    }));
}

// Compile-time unrolled 0-spill Qwen4 GDN recurrence with optional MTP ring-slab OR lazy-replay final-only write
template <int S_CONST>
inline void launch_gdn_step_qwen4_impl(
    sycl::queue& q,
    const float* Q, const float* K, const float* V,
    const float* g, const float* beta,
    float* ssm_state, float* out,
    int M, int H_k, int H_v, int hv_offset = 0,
    float* state_snaps = nullptr,       // optional [(M-1), snap_stride] legacy snapshot mode
    size_t snap_stride_elems = 0,       // 0 => default H_v * S_CONST * S_CONST
    int ring_n_slabs = 0,               // >1 => zero-copy ring-slab mode on ssm_state[0..ring_n_slabs-1]
    int ring_active = 0,
    float* final_only_dst = nullptr,    // non-null => read ssm_state (untouched!), write ONLY final S_M to final_only_dst
    int hf_v_per_k = 0,
    uint32_t row_map4 = 0u,             // Wave-8I: != 0 => step m reads input row nibble m (DDTree path replay, M <= 8)
    GdnXmxWorkspace* gdn_ws = nullptr   // scratch of the S = 128 XMX prefill; null => chunkwise prefill instead
) {
    if (row_map4 != 0u && M > 8) throw std::invalid_argument("launch_gdn_step_qwen4_impl: row map needs M <= 8");
    (void)gdn_ws;
    if constexpr (S_CONST == 128) {
        static const bool use_chunk_gdn = env_flag("B70_GDN_CHUNK", true);
        if (use_chunk_gdn && M >= 16 && ring_n_slabs <= 1 && state_snaps == nullptr && final_only_dst == nullptr) {
            if (try_launch_gdn_xmx_prefill_128(q, Q, K, V, g, beta, ssm_state, out, M, H_k, H_v, hv_offset, hf_v_per_k,
                                               nullptr, gdn_ws)) {
                return;
            }
            launch_gdn_chunkwise_prefill_128(q, Q, K, V, g, beta, ssm_state, out, M, H_k, H_v, hv_offset, hf_v_per_k);
            return;
        }
    }
    constexpr int SG = 16;
    constexpr int WG_SG = 16;
    constexpr int N_P = S_CONST / SG;
    const int total_rows = H_v * S_CONST;
    const int num_wgs = (total_rows + WG_SG - 1) / WG_SG;
    const float q_scale = 1.0f / std::sqrt(static_cast<float>(S_CONST));
    const size_t snap_stride = snap_stride_elems ? snap_stride_elems : (static_cast<size_t>(H_v) * S_CONST * S_CONST);

    prof_emit(q.parallel_for(
        sycl::nd_range<1>(num_wgs * WG_SG * SG, WG_SG * SG),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            auto sg = it.get_sub_group();
            int sg_id = static_cast<int>(sg.get_group_linear_id());
            int lane  = static_cast<int>(sg.get_local_linear_id());
            int row   = static_cast<int>(it.get_group(0)) * WG_SG + sg_id;
            if (row >= total_rows) return;

            int h_v = row / S_CONST, j = row % S_CONST;
            int h_k = (hf_v_per_k > 0) ? (((hv_offset + h_v) / hf_v_per_k) % H_k) : ((hv_offset + h_v) % H_k);

            const bool ring_mode = (final_only_dst == nullptr) && (ring_n_slabs > 1);
            float* mptr = ssm_state + (ring_mode ? (static_cast<size_t>(ring_active) * snap_stride) : 0u)
                                    + static_cast<size_t>(row) * S_CONST;
            float m_reg[N_P];
            #pragma unroll
            for (int p = 0; p < N_P; ++p) m_reg[p] = mptr[lane + p * SG];

            for (int m = 0; m < M; ++m) {
                const int mi = (row_map4 != 0u) ? ddt_nib(row_map4, m) : m;   // input row (DDTree path replay)
                float decay = sycl::exp(g[static_cast<size_t>(mi) * H_v + h_v]);
                float bv    = beta[static_cast<size_t>(mi) * H_v + h_v];
                float vv    = V[(static_cast<size_t>(mi) * H_v + h_v) * S_CONST + j];
                const float* kp = K + (static_cast<size_t>(mi) * H_k + h_k) * S_CONST;
                const float* qp = Q + (static_cast<size_t>(mi) * H_k + h_k) * S_CONST;

                float k_reg[N_P];
                float dot_mk = 0.0f;
                #pragma unroll
                for (int p = 0; p < N_P; ++p) {
                    int d = lane + p * SG;
                    m_reg[p] *= decay;
                    k_reg[p] = kp[d];
                    dot_mk += m_reg[p] * k_reg[p];
                }
                float pred = sycl::reduce_over_group(sg, dot_mk, sycl::plus<float>());
                float delta = (vv - pred) * bv;

                float dot_mq = 0.0f;
                #pragma unroll
                for (int p = 0; p < N_P; ++p) {
                    int d = lane + p * SG;
                    m_reg[p] += delta * k_reg[p];
                    dot_mq += m_reg[p] * qp[d];
                }
                float o = sycl::reduce_over_group(sg, dot_mq, sycl::plus<float>()) * q_scale;
                if (lane == 0) out[(static_cast<size_t>(m) * H_v + h_v) * S_CONST + j] = o;

                if (ring_mode) {
                    int dst_slot = (ring_active + m) % ring_n_slabs;
                    float* sptr = ssm_state + static_cast<size_t>(dst_slot) * snap_stride + static_cast<size_t>(row) * S_CONST;
                    #pragma unroll
                    for (int p = 0; p < N_P; ++p) sptr[lane + p * SG] = m_reg[p];
                } else if (final_only_dst == nullptr && state_snaps && m < M - 1) {
                    float* sptr = state_snaps + static_cast<size_t>(m) * snap_stride + static_cast<size_t>(row) * S_CONST;
                    #pragma unroll
                    for (int p = 0; p < N_P; ++p) sptr[lane + p * SG] = m_reg[p];
                }
            }

            if (!ring_mode) {
                float* wptr = final_only_dst ? (final_only_dst + static_cast<size_t>(row) * S_CONST) : mptr;
                #pragma unroll
                for (int p = 0; p < N_P; ++p) wptr[lane + p * SG] = m_reg[p];
            }
        }
    ));
}

// Wide-batch compile-time unrolled 0-spill Qwen4 GDN recurrence: 1 WG per (b, h_v) = B * H_v WGs
// (e.g. 32 * 32 = 1,024 WGs x 256 threads at B=32 -> 100% GPU occupancy!).
// Loads K and Q once per WG into registers and streams through S_CONST rows (8 rows/SG for S=128).
// Auto-zeroes state when d_pos[b] == 0 so slots can be reused without memset. 0 B spill / 0 B private.
template <int S_CONST>
inline void launch_gdn_step_qwen4_wide_impl(
    sycl::queue& q,
    const float* Q, const float* K, const float* V,
    const float* g, const float* beta,
    float* ssm_state_base,              // slot 0's [H_v, S_CONST, S_CONST] for this layer
    size_t slot_stride_elems,           // stride in floats between slot s and slot s+1
    float* out,
    int B, int H_k, int H_v, int hv_offset,
    const int32_t* d_slots, const int32_t* d_pos,
    int hf_v_per_k = 0
) {
    constexpr int SG = 16;
    constexpr int WG_SG = 16;
    constexpr int N_P = S_CONST / SG;
    const int num_wgs = B * H_v;
    const float q_scale = 1.0f / std::sqrt(static_cast<float>(S_CONST));

    prof_emit(q.parallel_for(
        sycl::nd_range<1>(static_cast<size_t>(num_wgs) * WG_SG * SG, WG_SG * SG),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            auto sg = it.get_sub_group();
            int wg_id = static_cast<int>(it.get_group(0));
            int sg_id = static_cast<int>(sg.get_group_linear_id());
            int lane  = static_cast<int>(sg.get_local_linear_id());
            int b     = wg_id / H_v;
            int h_v   = wg_id % H_v;
            int h_k   = (hf_v_per_k > 0) ? (((hv_offset + h_v) / hf_v_per_k) % H_k) : ((hv_offset + h_v) % H_k);
            int s     = d_slots[b];
            int pos   = d_pos[b];

            float decay = sycl::exp(g[static_cast<size_t>(b) * H_v + h_v]);
            float bv    = beta[static_cast<size_t>(b) * H_v + h_v];
            const float* kp = K + (static_cast<size_t>(b) * H_k + h_k) * S_CONST;
            const float* qp = Q + (static_cast<size_t>(b) * H_k + h_k) * S_CONST;
            const float* vp = V + (static_cast<size_t>(b) * H_v + h_v) * S_CONST;
            float* op       = out + (static_cast<size_t>(b) * H_v + h_v) * S_CONST;
            float* state_h  = ssm_state_base + static_cast<size_t>(s) * slot_stride_elems
                            + static_cast<size_t>(h_v) * S_CONST * S_CONST;

            float k_reg[N_P];
            float q_reg[N_P];
            #pragma unroll
            for (int p = 0; p < N_P; ++p) {
                int d = lane + p * SG;
                k_reg[p] = kp[d];
                q_reg[p] = qp[d];
            }

            for (int j = sg_id; j < S_CONST; j += WG_SG) {
                float* mptr = state_h + static_cast<size_t>(j) * S_CONST;
                float m_reg[N_P];
                float dot_mk = 0.0f;
                if (pos > 0) {
                    #pragma unroll
                    for (int p = 0; p < N_P; ++p) {
                        m_reg[p] = mptr[lane + p * SG] * decay;
                        dot_mk += m_reg[p] * k_reg[p];
                    }
                } else {
                    #pragma unroll
                    for (int p = 0; p < N_P; ++p) {
                        m_reg[p] = 0.0f;
                    }
                }
                float pred = sycl::reduce_over_group(sg, dot_mk, sycl::plus<float>());
                float delta = (vp[j] - pred) * bv;

                float dot_mq = 0.0f;
                #pragma unroll
                for (int p = 0; p < N_P; ++p) {
                    m_reg[p] += delta * k_reg[p];
                    dot_mq += m_reg[p] * q_reg[p];
                }
                float o = sycl::reduce_over_group(sg, dot_mq, sycl::plus<float>()) * q_scale;
                if (lane == 0) op[j] = o;

                #pragma unroll
                for (int p = 0; p < N_P; ++p) mptr[lane + p * SG] = m_reg[p];
            }
        }
    ));
}

inline void launch_gdn_step_qwen4_wide(
    sycl::queue& q,
    const float* Q, const float* K, const float* V,
    const float* g, const float* beta,
    float* ssm_state_base, size_t slot_stride_elems, float* out,
    int B, int H_k, int H_v, int S, int hv_offset,
    const int32_t* d_slots, const int32_t* d_pos,
    int hf_v_per_k = 0
) {
    if (S == 128) {
        launch_gdn_step_qwen4_wide_impl<128>(q, Q, K, V, g, beta, ssm_state_base, slot_stride_elems, out,
                                             B, H_k, H_v, hv_offset, d_slots, d_pos, hf_v_per_k);
    } else {
        launch_gdn_step_qwen4_wide_impl<64>(q, Q, K, V, g, beta, ssm_state_base, slot_stride_elems, out,
                                            B, H_k, H_v, hv_offset, d_slots, d_pos, hf_v_per_k);
    }
}

// 0-ULP Exact 7-stage Sylvester FWHT_128 in-register across a 16-lane subgroup (8 floats/lane, ZERO SLM, ZERO barriers!)
// Matches FwhtSignEsimdKernel<128> IEEE-754 operation order bit-for-bit!
inline void fwht_128_sg16_inplace(sycl::sub_group sg, int lane, float (&v)[8]) {
    constexpr float inv_sqrt128 = 0.08838834764831845f;
    // Stages 0..3 (strides 1, 2, 4, 8): subgroup XOR shuffle
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        float x = v[p];
        { float y = sycl::permute_group_by_xor(sg, x, 1u); x = ((lane & 1) == 0) ? (x + y) : (y - x); }
        { float y = sycl::permute_group_by_xor(sg, x, 2u); x = ((lane & 2) == 0) ? (x + y) : (y - x); }
        { float y = sycl::permute_group_by_xor(sg, x, 4u); x = ((lane & 4) == 0) ? (x + y) : (y - x); }
        { float y = sycl::permute_group_by_xor(sg, x, 8u); x = ((lane & 8) == 0) ? (x + y) : (y - x); }
        v[p] = x;
    }
    // Stage 4 (stride 16)
    { float a = v[0], b = v[1]; v[0] = a + b; v[1] = a - b; }
    { float a = v[2], b = v[3]; v[2] = a + b; v[3] = a - b; }
    { float a = v[4], b = v[5]; v[4] = a + b; v[5] = a - b; }
    { float a = v[6], b = v[7]; v[6] = a + b; v[7] = a - b; }
    // Stage 5 (stride 32)
    { float a = v[0], b = v[2]; v[0] = a + b; v[2] = a - b; }
    { float a = v[1], b = v[3]; v[1] = a + b; v[3] = a - b; }
    { float a = v[4], b = v[6]; v[4] = a + b; v[6] = a - b; }
    { float a = v[5], b = v[7]; v[5] = a + b; v[7] = a - b; }
    // Stage 6 (stride 64) + 1/sqrt(128)
    { float a = v[0], b = v[4]; v[0] = (a + b) * inv_sqrt128; v[4] = (a - b) * inv_sqrt128; }
    { float a = v[1], b = v[5]; v[1] = (a + b) * inv_sqrt128; v[5] = (a - b) * inv_sqrt128; }
    { float a = v[2], b = v[6]; v[2] = (a + b) * inv_sqrt128; v[6] = (a - b) * inv_sqrt128; }
    { float a = v[3], b = v[7]; v[3] = (a + b) * inv_sqrt128; v[7] = (a - b) * inv_sqrt128; }
}

// Fused Qwen4 GDN Gated RMSNorm + Sigmoid + Block-128 Signed FWHT -> FP16 P_rot (prefill, 0 B spill!)
inline void launch_gated_rmsnorm_sigmoid_fwht_f16_strided(
    sycl::queue& q,
    const float* x, const float* z_base, int z_row_stride, int z_col_offset,
    const float* weight, const int8_t* xebit4_signs, int xebit4_sign_off,
    sycl::half* out_f16,
    int M, int Mpad, int n_heads, float eps
) {
    constexpr int SG = 16;
    constexpr int D = 128;
    const int total_heads = Mpad * n_heads;
    constexpr int wg_heads = 16;
    const int num_wgs = (total_heads + wg_heads - 1) / wg_heads;
    prof_emit(q.parallel_for(
        sycl::nd_range<1>(static_cast<size_t>(num_wgs) * wg_heads * SG, wg_heads * SG),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            auto sg = it.get_sub_group();
            const int sg_id = static_cast<int>(sg.get_group_linear_id());
            const int lane  = static_cast<int>(sg.get_local_linear_id());
            const int idx   = static_cast<int>(it.get_group(0)) * wg_heads + sg_id;
            if (idx >= total_heads) return;
            const int m = idx / n_heads;
            const int h = idx % n_heads;
            sycl::half* op = out_f16 + static_cast<size_t>(idx) * D;
            if (m >= M) {
                #pragma unroll
                for (int p = 0; p < 8; ++p) op[lane + p * SG] = static_cast<sycl::half>(0.0f);
                return;
            }
            const float* xp = x + static_cast<size_t>(idx) * D;
            const float* zp = z_base + static_cast<size_t>(m) * z_row_stride + z_col_offset + static_cast<size_t>(h) * D;
            const int8_t* sp = xebit4_signs + xebit4_sign_off + h * D;
            float v[8];
            float s = 0.0f;
            #pragma unroll
            for (int p = 0; p < 8; ++p) {
                const float xv = xp[lane + p * SG];
                v[p] = xv;
                s += xv * xv;
            }
            s = sycl::reduce_over_group(sg, s, sycl::plus<float>());
            const float inv = sycl::rsqrt(s * (1.0f / 128.0f) + eps);
            #pragma unroll
            for (int p = 0; p < 8; ++p) {
                const int i = lane + p * SG;
                const float zv = zp[i];
                v[p] = v[p] * inv * weight[i] * (1.0f / (1.0f + sycl::exp(-zv))) * static_cast<float>(sp[i]);
            }
            fwht_128_sg16_inplace(sg, lane, v);
            #pragma unroll
            for (int p = 0; p < 8; ++p) {
                op[lane + p * SG] = static_cast<sycl::half>(sycl::clamp(v[p], -65504.0f, 65504.0f));
            }
        }
    ));
}

// Qwen4 GDN Gated RMSNorm with SIGMOID gate (qwen4exp.cpp:719-724), reading Z from strided qkvz buffer
inline void launch_gated_rmsnorm_sigmoid_strided(
    sycl::queue& q,
    const float* x, const float* z_base, int z_row_stride, int z_col_offset,
    const float* weight, float* out,
    int M, int n_heads, int head_dim, float eps
) {
    constexpr int SG = 16;
    const int total_heads = M * n_heads;
    const int wg_heads = 16;
    const int num_wgs = (total_heads + wg_heads - 1) / wg_heads;
    prof_emit(q.parallel_for(
        sycl::nd_range<1>(num_wgs * wg_heads * SG, wg_heads * SG),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            auto sg = it.get_sub_group();
            int sg_id = static_cast<int>(sg.get_group_linear_id());
            int lane  = static_cast<int>(sg.get_local_linear_id());
            int idx   = static_cast<int>(it.get_group(0)) * wg_heads + sg_id;
            if (idx >= total_heads) return;
            int m = idx / n_heads;
            int h = idx % n_heads;
            const float* xp = x + static_cast<size_t>(idx) * head_dim;
            const float* zp = z_base + static_cast<size_t>(m) * z_row_stride + z_col_offset + static_cast<size_t>(h) * head_dim;
            float* op       = out + static_cast<size_t>(idx) * head_dim;
            float s = 0.0f;
            for (int i = lane; i < head_dim; i += SG) { float v = xp[i]; s += v * v; }
            s = sycl::reduce_over_group(sg, s, sycl::plus<float>());
            float inv = sycl::rsqrt(s / static_cast<float>(head_dim) + eps);
            for (int i = lane; i < head_dim; i += SG) {
                float zv = zp[i];
                op[i] = xp[i] * inv * weight[i] * (1.0f / (1.0f + sycl::exp(-zv)));
            }
        }
    ));
}

// Fused Strided GDN Conv1d + SiLU + Per-Head L2-Norm(Q, K) + Q/K/V Split (0 B spill, grf_size<128>!)
// Eliminates 2 head_l2_norm launches/layer (60 launches/step) and 60x16KB Q/K global round-trips!
// Wave-8I TREE = true (DDTree verify, ring mode): row m (depth d) takes its three taps from its own ancestors'
// inputs (qkvz_in rows) or, past the root, from the committed state held in registers, and writes its post-row
// state (its ancestor path's last three inputs) to ring slab ring_active + m. Same arithmetic as the chain.
template <int S_CONST, bool TREE = false>
struct Conv1dSiluL2NormSplitKernel {
    static constexpr int SG = 16;
    static constexpr int NSG = S_CONST / SG; // 8 for S=128, 4 for S=64
    static constexpr int WG = S_CONST;
    const float* qkvz_in;
    int in_row_stride;
    const float* conv_w;
    float* conv_state;
    float* q_out;
    float* k_out;
    float* v_out;
    int M, H_k, H_v, qk_dim, v_dim;
    float eps;
    float* state_snaps;
    size_t snap_stride;
    int ring_n_slabs;
    int ring_active;
    sycl::local_accessor<float, 1> ssum;
    DdTreePlan tree{};

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>
        };
    }

    void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const int h_tot = static_cast<int>(it.get_group(0));
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane  = static_cast<int>(sg.get_local_linear_id());
        const int tid   = sg_id * SG + lane;
        const int c     = h_tot * S_CONST + tid;

        const float* cw = conv_w + static_cast<size_t>(c) * 4;
        const float w0 = cw[0], w1 = cw[1], w2 = cw[2], w3 = cw[3];
        const bool ring_mode = (ring_n_slabs > 1);
        float* st = conv_state + (ring_mode ? (static_cast<size_t>(ring_active) * snap_stride) : 0u)
                               + static_cast<size_t>(c) * 3;
        float s0 = st[0], s1 = st[1], s2 = st[2];

        const bool is_q = (h_tot < H_k);
        const bool is_k = (!is_q) && (h_tot < 2 * H_k);
        const bool do_l2 = is_q || is_k; // uniform across WG!
        const int dst_col = is_q ? c : (is_k ? (c - qk_dim) : (c - 2 * qk_dim));

        [[maybe_unused]] const float i0 = s0, i1 = s1, i2 = s2;   // committed taps (pos0 - 3, pos0 - 2, pos0 - 1) for TREE rows
        for (int m = 0; m < M; ++m) {
            const float cur = qkvz_in[static_cast<size_t>(m) * in_row_stride + c];
            if constexpr (TREE) {
                const uint32_t anc = ddt_anc(tree, m);
                const int d = ddt_depth(tree, m);
                auto tap = [&](int x) -> float {   // input at logical offset x on row m's ancestor path
                    if (x >= 0) return qkvz_in[static_cast<size_t>(ddt_anc_at_depth(anc, x)) * in_row_stride + c];
                    return x == -3 ? i0 : (x == -2 ? i1 : i2);
                };
                s0 = tap(d - 3); s1 = tap(d - 2); s2 = tap(d - 1);
            }
            const float y = s0 * w0 + s1 * w1 + s2 * w2 + cur * w3;
            s0 = s1; s1 = s2; s2 = cur;
            float act = y / (1.0f + sycl::exp(-y));

            if (do_l2) {
                const float sg_s = sycl::reduce_over_group(sg, act * act, sycl::plus<float>());
                if (lane == 0) ssum[sg_id] = sg_s;
                it.barrier(sycl::access::fence_space::local_space);
                const float v = (lane < NSG) ? ssum[lane] : 0.0f;
                const float tot = sycl::reduce_over_group(sg, v, sycl::plus<float>());
                if (M > 1) it.barrier(sycl::access::fence_space::local_space);
                act *= sycl::rsqrt(tot + eps);
                if (is_q) q_out[static_cast<size_t>(m) * qk_dim + dst_col] = act;
                else      k_out[static_cast<size_t>(m) * qk_dim + dst_col] = act;
            } else {
                v_out[static_cast<size_t>(m) * v_dim + dst_col] = act;
            }

            if (ring_mode) {
                const int dst_slot = (ring_active + m) % ring_n_slabs;
                float* sp = conv_state + static_cast<size_t>(dst_slot) * snap_stride + static_cast<size_t>(c) * 3;
                sp[0] = s0; sp[1] = s1; sp[2] = s2;
            } else if (state_snaps && m < M - 1) {
                float* sp = state_snaps + static_cast<size_t>(m) * snap_stride + static_cast<size_t>(c) * 3;
                sp[0] = s0; sp[1] = s1; sp[2] = s2;
            }
        }
        if (!ring_mode) {
            st[0] = s0; st[1] = s1; st[2] = s2;
        }
    }
};

// Parallel Prefill Conv1d + SiLU + L2-Norm + Split (M >= 16, non-ring, non-snap):
// Embarrassingly parallel across all M tokens x (2*H_k + H_v) heads (zero sequential token loop!).
// Strictly race-free: reads conv_state[0..2] read-only for m < 3, then tiny tail kernel updates conv_state.
template <int S_CONST>
struct Conv1dSiluL2NormSplitPrefillKernel {
    static constexpr int SG = 16;
    static constexpr int NSG = S_CONST / SG;
    static constexpr int WG = S_CONST;
    const float* qkvz_in;
    int in_row_stride;
    const float* conv_w;
    const float* conv_state;
    float* q_out;
    float* k_out;
    float* v_out;
    int M, H_k, H_v, qk_dim, v_dim;
    float eps;
    sycl::local_accessor<float, 1> ssum;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>
        };
    }

    void operator()(sycl::nd_item<2> it) const {
        auto sg = it.get_sub_group();
        const int m     = static_cast<int>(it.get_group(0));
        const int h_tot = static_cast<int>(it.get_group(1));
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane  = static_cast<int>(sg.get_local_linear_id());
        const int tid   = sg_id * SG + lane;
        const int c     = h_tot * S_CONST + tid;

        const float* cw = conv_w + static_cast<size_t>(c) * 4;
        const float w0 = cw[0], w1 = cw[1], w2 = cw[2], w3 = cw[3];
        const float* st = conv_state + static_cast<size_t>(c) * 3;

        const float cur = qkvz_in[static_cast<size_t>(m) * in_row_stride + c];
        float s0, s1, s2;
        if (m >= 3) {
            s0 = qkvz_in[static_cast<size_t>(m - 3) * in_row_stride + c];
            s1 = qkvz_in[static_cast<size_t>(m - 2) * in_row_stride + c];
            s2 = qkvz_in[static_cast<size_t>(m - 1) * in_row_stride + c];
        } else if (m == 2) {
            s0 = st[2];
            s1 = qkvz_in[static_cast<size_t>(0) * in_row_stride + c];
            s2 = qkvz_in[static_cast<size_t>(1) * in_row_stride + c];
        } else if (m == 1) {
            s0 = st[1];
            s1 = st[2];
            s2 = qkvz_in[static_cast<size_t>(0) * in_row_stride + c];
        } else {
            s0 = st[0];
            s1 = st[1];
            s2 = st[2];
        }

        const float y = s0 * w0 + s1 * w1 + s2 * w2 + cur * w3;
        float act = y / (1.0f + sycl::exp(-y));

        const bool is_q = (h_tot < H_k);
        const bool is_k = (!is_q) && (h_tot < 2 * H_k);
        const int dst_col = is_q ? c : (is_k ? (c - qk_dim) : (c - 2 * qk_dim));
        if (is_q || is_k) {
            const float sg_s = sycl::reduce_over_group(sg, act * act, sycl::plus<float>());
            if (lane == 0) ssum[sg_id] = sg_s;
            it.barrier(sycl::access::fence_space::local_space);
            const float v = (lane < NSG) ? ssum[lane] : 0.0f;
            const float tot = sycl::reduce_over_group(sg, v, sycl::plus<float>());
            act *= sycl::rsqrt(tot + eps);
            if (is_q) q_out[static_cast<size_t>(m) * qk_dim + dst_col] = act;
            else      k_out[static_cast<size_t>(m) * qk_dim + dst_col] = act;
        } else {
            v_out[static_cast<size_t>(m) * v_dim + dst_col] = act;
        }
    }
};

template <int S_CONST>
inline void launch_conv1d_silu_l2norm_split_strided(
    sycl::queue& q,
    const float* qkvz_in, int in_row_stride,
    const float* conv_w, float* conv_state,
    float* q_out, float* k_out, float* v_out,
    int M, int H_k, int H_v, float eps,
    float* state_snaps = nullptr,
    size_t snap_stride_elems = 0,
    int ring_n_slabs = 0,
    int ring_active = 0
) {
    const int qk_dim = H_k * S_CONST;
    const int v_dim  = H_v * S_CONST;
    const int n_heads_tot = 2 * H_k + H_v;
    if (M >= 16 && ring_n_slabs <= 1 && state_snaps == nullptr) {
        constexpr int WG  = Conv1dSiluL2NormSplitPrefillKernel<S_CONST>::WG;
        constexpr int NSG = Conv1dSiluL2NormSplitPrefillKernel<S_CONST>::NSG;
        prof_emit(q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> ssum(NSG, h);
            h.parallel_for(
                sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(M), static_cast<size_t>(n_heads_tot) * WG),
                                  sycl::range<2>(1, WG)),
                Conv1dSiluL2NormSplitPrefillKernel<S_CONST>{
                    qkvz_in, in_row_stride, conv_w, conv_state,
                    q_out, k_out, v_out, M, H_k, H_v, qk_dim, v_dim, eps, ssum
                }
            );
        }));
        const int conv_dim = 2 * qk_dim + v_dim;
        constexpr int UWG = 256;
        const int uglob = ((conv_dim + UWG - 1) / UWG) * UWG;
        prof_emit(q.parallel_for(sycl::nd_range<1>(uglob, UWG), [=](sycl::nd_item<1> it) {
            const int c = static_cast<int>(it.get_global_id(0));
            if (c >= conv_dim) return;
            float* st = conv_state + static_cast<size_t>(c) * 3;
            st[0] = qkvz_in[static_cast<size_t>(M - 3) * in_row_stride + c];
            st[1] = qkvz_in[static_cast<size_t>(M - 2) * in_row_stride + c];
            st[2] = qkvz_in[static_cast<size_t>(M - 1) * in_row_stride + c];
        }));
        return;
    }
    const size_t snap_stride = snap_stride_elems ? snap_stride_elems : (static_cast<size_t>(2 * qk_dim + v_dim) * 3);
    constexpr int WG  = Conv1dSiluL2NormSplitKernel<S_CONST>::WG;
    constexpr int NSG = Conv1dSiluL2NormSplitKernel<S_CONST>::NSG;
    prof_emit(q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> ssum(NSG, h);
        h.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(n_heads_tot) * WG, WG),
            Conv1dSiluL2NormSplitKernel<S_CONST>{
                qkvz_in, in_row_stride, conv_w, conv_state,
                q_out, k_out, v_out, M, H_k, H_v, qk_dim, v_dim, eps,
                state_snaps, snap_stride, ring_n_slabs, ring_active, ssum
            }
        );
    }));
}

// Wave-8I DDTree verify twin of launch_conv1d_silu_l2norm_split_strided (M <= 8, ring mode: ring_n_slabs >= M).
template <int S_CONST>
inline void launch_conv1d_silu_l2norm_split_tree(
    sycl::queue& q,
    const float* qkvz_in, int in_row_stride,
    const float* conv_w, float* conv_state_ring,
    float* q_out, float* k_out, float* v_out,
    int M, int H_k, int H_v, float eps,
    size_t snap_stride_elems, int ring_n_slabs, int ring_active, const DdTreePlan& tree
) {
    if (M != tree.n || M < 2 || M > kDdTreeRows || ring_n_slabs < M)
        throw std::invalid_argument("launch_conv1d_silu_l2norm_split_tree: needs a ring of >= M slabs and M == tree rows");
    const int qk_dim = H_k * S_CONST;
    const int v_dim  = H_v * S_CONST;
    const int n_heads_tot = 2 * H_k + H_v;
    const size_t snap_stride = snap_stride_elems ? snap_stride_elems : (static_cast<size_t>(2 * qk_dim + v_dim) * 3);
    using KT = Conv1dSiluL2NormSplitKernel<S_CONST, true>;
    prof_emit(q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> ssum(KT::NSG, h);
        h.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(n_heads_tot) * KT::WG, KT::WG),
            KT{qkvz_in, in_row_stride, conv_w, conv_state_ring,
               q_out, k_out, v_out, M, H_k, H_v, qk_dim, v_dim, eps,
               nullptr, snap_stride, ring_n_slabs, ring_active, ssum, tree}
        );
    }));
}

// Fused Qwen4 GDN Recurrence + Gated RMSNorm + Sigmoid Gate for decode M<=4 (grf_size<128>, 0 B spill!)
// 1 WG per V-head (64 SGs x 2 rows/SG for S=128): ZERO barriers inside the token loop (Q/K hit L1 directly!),
// ONE single WG barrier after all M tokens, then M SGs normalize all M tokens in parallel (0-ULP bit-exact!).
// Wave-8I TREE = true (DDTree verify, DC-GDN final_only_dst required): before row m the state registers are reloaded
// from tree_S[restore(m)] when row m is a later child; after row m they are stored to tree_S[save(m)] when row m has
// >= 2 children, and to final_only_dst when m == tree.final_row. tree_S = [kDdTreeSlots][H_v][S][S] floats (one
// scratch per rank shared by all layers). The recurrence and the norm are the chain's own code (0 ULP).
template <int S_CONST, bool TREE = false>
struct GdnStepNormSigQwen4Kernel {
    static constexpr int SG = 16;
    static constexpr int WG_SG = S_CONST / 2; // 64 SGs (1024 threads) for S=128, 32 SGs (512 threads) for S=64
    static constexpr int N_P = S_CONST / SG;  // 8 for S=128, 4 for S=64
    const float* Q;
    const float* K;
    const float* V;
    const float* g;
    const float* beta;
    const float* z_base;
    int z_row_stride;
    int z_col_offset;
    const float* ssm_norm;
    float* ssm_state;
    float* norm_out;
    int M, H_k, H_v, hv_offset;
    int hf_v_per_k;
    float eps, q_scale;
    float* state_snaps;
    size_t snap_stride;
    int ring_n_slabs;
    int ring_active;
    float* final_only_dst;
    const int8_t* xebit4_signs; // optional: when non-null & S_CONST==128, fuses Block-128 Signed FWHT into norm_out!
    int xebit4_sign_off;
    sycl::local_accessor<float, 1> s_o; // [M * S_CONST]
    float* tree_S = nullptr;            // TREE only: [kDdTreeSlots][H_v * S_CONST * S_CONST]
    DdTreePlan tree{};

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>
        };
    }

    void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const int h_v   = static_cast<int>(it.get_group(0));
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane  = static_cast<int>(sg.get_local_linear_id());
        const int h_k   = (hf_v_per_k > 0) ? (((hv_offset + h_v) / hf_v_per_k) % H_k) : ((hv_offset + h_v) % H_k);

        const int j0 = sg_id;
        const int j1 = sg_id + WG_SG;
        const int row0 = h_v * S_CONST + j0;
        const int row1 = h_v * S_CONST + j1;

        const bool ring_mode = (final_only_dst == nullptr) && (ring_n_slabs > 1);
        const size_t base_off = ring_mode ? (static_cast<size_t>(ring_active) * snap_stride) : 0u;
        float* mptr0 = ssm_state + base_off + static_cast<size_t>(row0) * S_CONST;
        float* mptr1 = ssm_state + base_off + static_cast<size_t>(row1) * S_CONST;
        float m0[N_P], m1[N_P];
        #pragma unroll
        for (int p = 0; p < N_P; ++p) {
            m0[p] = mptr0[lane + p * SG];
            m1[p] = mptr1[lane + p * SG];
        }

        [[maybe_unused]] const size_t tree_slot_stride = static_cast<size_t>(H_v) * S_CONST * S_CONST;
        // Completely barrier-free token recurrence loop (Q/K are 512B and broadcast from L1 in 1 cycle!)
        for (int m = 0; m < M; ++m) {
            if constexpr (TREE) {
                const int rs = ddt_restore(tree, m);
                if (rs >= 0) {
                    const float* rp0 = tree_S + static_cast<size_t>(rs) * tree_slot_stride + static_cast<size_t>(row0) * S_CONST;
                    const float* rp1 = tree_S + static_cast<size_t>(rs) * tree_slot_stride + static_cast<size_t>(row1) * S_CONST;
                    #pragma unroll
                    for (int p = 0; p < N_P; ++p) {
                        m0[p] = rp0[lane + p * SG];
                        m1[p] = rp1[lane + p * SG];
                    }
                }
            }
            const float decay = sycl::exp(g[static_cast<size_t>(m) * H_v + h_v]);
            const float bv    = beta[static_cast<size_t>(m) * H_v + h_v];
            const size_t v_base = (static_cast<size_t>(m) * H_v + h_v) * S_CONST;
            const float vv0 = V[v_base + j0];
            const float vv1 = V[v_base + j1];
            const float* kp = K + (static_cast<size_t>(m) * H_k + h_k) * S_CONST;
            const float* qp = Q + (static_cast<size_t>(m) * H_k + h_k) * S_CONST;

            float k_reg[N_P];
            float dot_mk0 = 0.0f, dot_mk1 = 0.0f;
            #pragma unroll
            for (int p = 0; p < N_P; ++p) {
                const int d = lane + p * SG;
                const float kv = kp[d];
                k_reg[p] = kv;
                m0[p] *= decay;
                m1[p] *= decay;
                dot_mk0 += m0[p] * kv;
                dot_mk1 += m1[p] * kv;
            }
            const float pred0 = sycl::reduce_over_group(sg, dot_mk0, sycl::plus<float>());
            const float pred1 = sycl::reduce_over_group(sg, dot_mk1, sycl::plus<float>());
            const float delta0 = (vv0 - pred0) * bv;
            const float delta1 = (vv1 - pred1) * bv;

            float dot_mq0 = 0.0f, dot_mq1 = 0.0f;
            #pragma unroll
            for (int p = 0; p < N_P; ++p) {
                const int d = lane + p * SG;
                const float qv = qp[d];
                m0[p] += delta0 * k_reg[p];
                m1[p] += delta1 * k_reg[p];
                dot_mq0 += m0[p] * qv;
                dot_mq1 += m1[p] * qv;
            }
            const float o0 = sycl::reduce_over_group(sg, dot_mq0, sycl::plus<float>()) * q_scale;
            const float o1 = sycl::reduce_over_group(sg, dot_mq1, sycl::plus<float>()) * q_scale;
            if (lane == 0) {
                s_o[m * S_CONST + j0] = o0;
                s_o[m * S_CONST + j1] = o1;
            }

            if constexpr (TREE) {
                const int ss = ddt_save(tree, m);
                if (ss >= 0) {
                    float* wp0 = tree_S + static_cast<size_t>(ss) * tree_slot_stride + static_cast<size_t>(row0) * S_CONST;
                    float* wp1 = tree_S + static_cast<size_t>(ss) * tree_slot_stride + static_cast<size_t>(row1) * S_CONST;
                    #pragma unroll
                    for (int p = 0; p < N_P; ++p) {
                        wp0[lane + p * SG] = m0[p];
                        wp1[lane + p * SG] = m1[p];
                    }
                }
                if (m == tree.final_row) {
                    float* wp0 = final_only_dst + static_cast<size_t>(row0) * S_CONST;
                    float* wp1 = final_only_dst + static_cast<size_t>(row1) * S_CONST;
                    #pragma unroll
                    for (int p = 0; p < N_P; ++p) {
                        wp0[lane + p * SG] = m0[p];
                        wp1[lane + p * SG] = m1[p];
                    }
                }
            } else if (ring_mode) {
                const int dst_slot = (ring_active + m) % ring_n_slabs;
                const size_t dst_off = static_cast<size_t>(dst_slot) * snap_stride;
                float* sptr0 = ssm_state + dst_off + static_cast<size_t>(row0) * S_CONST;
                float* sptr1 = ssm_state + dst_off + static_cast<size_t>(row1) * S_CONST;
                #pragma unroll
                for (int p = 0; p < N_P; ++p) {
                    sptr0[lane + p * SG] = m0[p];
                    sptr1[lane + p * SG] = m1[p];
                }
            } else if (final_only_dst == nullptr && state_snaps && m < M - 1) {
                float* sptr0 = state_snaps + static_cast<size_t>(m) * snap_stride + static_cast<size_t>(row0) * S_CONST;
                float* sptr1 = state_snaps + static_cast<size_t>(m) * snap_stride + static_cast<size_t>(row1) * S_CONST;
                #pragma unroll
                for (int p = 0; p < N_P; ++p) {
                    sptr0[lane + p * SG] = m0[p];
                    sptr1[lane + p * SG] = m1[p];
                }
            }
        }

        // Write updated state back to global memory BEFORE the single barrier to overlap latency!
        if (!TREE && !ring_mode) {
            float* wptr0 = final_only_dst ? (final_only_dst + static_cast<size_t>(row0) * S_CONST) : mptr0;
            float* wptr1 = final_only_dst ? (final_only_dst + static_cast<size_t>(row1) * S_CONST) : mptr1;
            #pragma unroll
            for (int p = 0; p < N_P; ++p) {
                wptr0[lane + p * SG] = m0[p];
                wptr1[lane + p * SG] = m1[p];
            }
        }

        it.barrier(sycl::access::fence_space::local_space);

        // Normalize all M tokens in parallel (1 SG per token m -> exact 0-ULP summation order!)
        if (sg_id < M) {
            const int m = sg_id;
            float ov[N_P];
            float sq = 0.0f;
            #pragma unroll
            for (int p = 0; p < N_P; ++p) {
                const float v = s_o[m * S_CONST + lane + p * SG];
                ov[p] = v;
                sq += v * v;
            }
            const float tot = sycl::reduce_over_group(sg, sq, sycl::plus<float>());
            const float inv = sycl::rsqrt(tot / static_cast<float>(S_CONST) + eps);
            const float* zp = z_base + static_cast<size_t>(m) * z_row_stride + z_col_offset + static_cast<size_t>(h_v) * S_CONST;
            float* op       = norm_out + (static_cast<size_t>(m) * H_v + h_v) * S_CONST;
            if constexpr (S_CONST == 128) {
                if (xebit4_signs != nullptr) {
                    const int8_t* sp = xebit4_signs + xebit4_sign_off + h_v * 128;
                    #pragma unroll
                    for (int p = 0; p < 8; ++p) {
                        const int i = lane + p * SG;
                        const float zv = zp[i];
                        ov[p] = ov[p] * inv * ssm_norm[i] * (1.0f / (1.0f + sycl::exp(-zv))) * static_cast<float>(sp[i]);
                    }
                    fwht_128_sg16_inplace(sg, lane, ov);
                    #pragma unroll
                    for (int p = 0; p < 8; ++p) {
                        op[lane + p * SG] = ov[p];
                    }
                    return;
                }
            }
            #pragma unroll
            for (int p = 0; p < N_P; ++p) {
                const int i = lane + p * SG;
                const float zv = zp[i];
                op[i] = ov[p] * inv * ssm_norm[i] * (1.0f / (1.0f + sycl::exp(-zv)));
            }
        }
    }
};

template <int S_CONST>
inline void launch_gdn_step_norm_sig_qwen4_impl(
    sycl::queue& q,
    const float* Q, const float* K, const float* V,
    const float* g, const float* beta,
    const float* z_base, int z_row_stride, int z_col_offset,
    const float* ssm_norm,
    float* ssm_state, float* norm_out,
    int M, int H_k, int H_v, int hv_offset, float eps,
    float* state_snaps = nullptr,
    size_t snap_stride_elems = 0,
    int ring_n_slabs = 0,
    int ring_active = 0,
    float* final_only_dst = nullptr,
    int hf_v_per_k = 0,
    const int8_t* xebit4_signs = nullptr,
    int xebit4_sign_off = 0
) {
    constexpr int SG    = GdnStepNormSigQwen4Kernel<S_CONST>::SG;
    constexpr int WG_SG = GdnStepNormSigQwen4Kernel<S_CONST>::WG_SG;
    const float q_scale = 1.0f / std::sqrt(static_cast<float>(S_CONST));
    const size_t snap_stride = snap_stride_elems ? snap_stride_elems : (static_cast<size_t>(H_v) * S_CONST * S_CONST);
    prof_emit(q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> s_o(static_cast<size_t>(M) * S_CONST, h);
        h.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(H_v) * WG_SG * SG, WG_SG * SG),
            GdnStepNormSigQwen4Kernel<S_CONST>{
                Q, K, V, g, beta, z_base, z_row_stride, z_col_offset, ssm_norm,
                ssm_state, norm_out, M, H_k, H_v, hv_offset, hf_v_per_k, eps, q_scale,
                state_snaps, snap_stride, ring_n_slabs, ring_active, final_only_dst,
                xebit4_signs, xebit4_sign_off, s_o
            }
        );
    }));
}

// Wave-8I DDTree verify twin of launch_gdn_step_norm_sig_qwen4_impl (DC-GDN: ssm_state = S_0 slab, untouched;
// the post-state of tree.final_row goes to final_only_dst). tree_S: [kDdTreeSlots][H_v * S * S] scratch.
template <int S_CONST>
inline void launch_gdn_step_norm_sig_qwen4_tree(
    sycl::queue& q,
    const float* Q, const float* K, const float* V,
    const float* g, const float* beta,
    const float* z_base, int z_row_stride, int z_col_offset,
    const float* ssm_norm,
    float* ssm_state, float* norm_out,
    int M, int H_k, int H_v, int hv_offset, float eps,
    float* final_only_dst, int hf_v_per_k,
    const int8_t* xebit4_signs, int xebit4_sign_off,
    float* tree_S, const DdTreePlan& tree
) {
    if (M != tree.n || M < 2 || M > kDdTreeRows || final_only_dst == nullptr || tree_S == nullptr ||
        tree.final_row < 0 || tree.final_row >= M)
        throw std::invalid_argument("launch_gdn_step_norm_sig_qwen4_tree: invalid tree verify launch");
    using KT = GdnStepNormSigQwen4Kernel<S_CONST, true>;
    const float q_scale = 1.0f / std::sqrt(static_cast<float>(S_CONST));
    const size_t snap_stride = static_cast<size_t>(H_v) * S_CONST * S_CONST;
    prof_emit(q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> s_o(static_cast<size_t>(M) * S_CONST, h);
        h.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(H_v) * KT::WG_SG * KT::SG, KT::WG_SG * KT::SG),
            KT{Q, K, V, g, beta, z_base, z_row_stride, z_col_offset, ssm_norm,
               ssm_state, norm_out, M, H_k, H_v, hv_offset, hf_v_per_k, eps, q_scale,
               nullptr, snap_stride, 0, 0, final_only_dst,
               xebit4_signs, xebit4_sign_off, s_o, tree_S, tree}
        );
    }));
}

// Fused QSA Split(Q, Gate) + Head RMSNorm(Q) + NeoX RoPE(Q) for head_dim=256, rope_dim=64 (grf_size<128>, 0 B spill!)
// 1 SG (16 lanes) per (m, h) head: holds all 256 floats in 16 regs/lane -> 0-ULP bit-exact, eliminates 2 launches/layer!
struct QsaSplitNormRopeQ256Kernel {
    static constexpr int SG = 16;
    static constexpr int WG_SG = 8;
    const float* q_full;
    const float* q_norm; // nullable
    float* Q_out;
    float* gate_out;
    int total_heads, n_heads, pos0;
    float eps, theta;
    uint32_t rope_map4 = 0u;   // Wave-8I: != 0 => row m rotates at pos0 + nibble m (DDTree depth)

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>
        };
    }

    void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane  = static_cast<int>(sg.get_local_linear_id());
        const int idx   = static_cast<int>(it.get_group(0)) * WG_SG + sg_id;
        if (idx >= total_heads) return;

        const int m = idx / n_heads;
        const int pos = pos0 + ((rope_map4 != 0u) ? ddt_nib(rope_map4, m) : m);
        const float* src_q = q_full + static_cast<size_t>(idx) * 512;
        const float* src_g = src_q + 256;
        float* dst_q = Q_out + static_cast<size_t>(idx) * 256;
        float* dst_g = gate_out + static_cast<size_t>(idx) * 256;

        float v[16];
        float s = 0.0f;
        #pragma unroll
        for (int p = 0; p < 16; ++p) {
            const int i = lane + p * 16;
            const float qv = src_q[i];
            v[p] = qv;
            s += qv * qv;
            dst_g[i] = src_g[i];
        }
        if (q_norm) {
            const float tot = sycl::reduce_over_group(sg, s, sycl::plus<float>());
            const float inv = sycl::rsqrt(tot * (1.0f / 256.0f) + eps);
            #pragma unroll
            for (int p = 0; p < 16; ++p) {
                v[p] = v[p] * inv * q_norm[lane + p * 16];
            }
        }
        // NeoX RoPE for rope_dim=64 (half=32): pairs (v[0], v[2]) at i=lane, and (v[1], v[3]) at i=lane+16!
        {
            const float freq0 = sycl::pow(theta, -2.0f * static_cast<float>(lane) / 64.0f);
            const float ang0  = static_cast<float>(pos) * freq0;
            const float c0 = sycl::cos(ang0), s0 = sycl::sin(ang0);
            const float x0 = v[0], x1 = v[2];
            v[0] = x0 * c0 - x1 * s0;
            v[2] = x0 * s0 + x1 * c0;
        }
        {
            const float freq1 = sycl::pow(theta, -2.0f * static_cast<float>(lane + 16) / 64.0f);
            const float ang1  = static_cast<float>(pos) * freq1;
            const float c1 = sycl::cos(ang1), s1 = sycl::sin(ang1);
            const float x0 = v[1], x1 = v[3];
            v[1] = x0 * c1 - x1 * s1;
            v[3] = x0 * s1 + x1 * c1;
        }
        #pragma unroll
        for (int p = 0; p < 16; ++p) {
            dst_q[lane + p * 16] = v[p];
        }
    }
};

inline void launch_qsa_split_norm_rope_q(
    sycl::queue& q,
    const float* q_full, const float* q_norm, float* Q_out, float* gate_out,
    int M, int n_heads, int pos0, float eps, float theta, uint32_t rope_map4 = 0u
) {
    if (rope_map4 != 0u && M > 8) throw std::invalid_argument("launch_qsa_split_norm_rope_q: position map needs M <= 8");
    const int total_heads = M * n_heads;
    constexpr int SG = QsaSplitNormRopeQ256Kernel::SG;
    constexpr int WG_SG = QsaSplitNormRopeQ256Kernel::WG_SG;
    const int num_wgs = (total_heads + WG_SG - 1) / WG_SG;
    prof_emit(q.parallel_for(
        sycl::nd_range<1>(static_cast<size_t>(num_wgs) * WG_SG * SG, WG_SG * SG),
        QsaSplitNormRopeQ256Kernel{q_full, q_norm, Q_out, gate_out, total_heads, n_heads, pos0, eps, theta, rope_map4}
    ));
}

// Fused QSA Head RMSNorm(K) + NeoX RoPE(K) + FP16 KV Cache Write(K, V) for head_dim=256, rope_dim=64 (0 B spill!)
// Eliminates 2 launches/layer (k_norm + k_rope + kv_write_f16 -> 1 launch!) and skips intermediate d_k global writes!
struct QsaNormRopeKvWriteF16Kernel {
    static constexpr int SG = 16;
    static constexpr int WG_SG = 8;
    const float* K_in;
    const float* V_in;
    const float* k_norm; // nullable
    sycl::half* k_cache;
    sycl::half* v_cache;
    int total_heads, n_kv_heads, pos0;
    float eps, theta;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>
        };
    }

    void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane  = static_cast<int>(sg.get_local_linear_id());
        const int idx   = static_cast<int>(it.get_group(0)) * WG_SG + sg_id;
        if (idx >= total_heads) return;

        const int m = idx / n_kv_heads;
        const int h = idx % n_kv_heads;
        const int pos = pos0 + m;
        const float* src_k = K_in + static_cast<size_t>(idx) * 256;
        const float* src_v = V_in + static_cast<size_t>(idx) * 256;
        const size_t dst_off = (static_cast<size_t>(pos) * n_kv_heads + h) * 256;
        sycl::half* dst_k = k_cache + dst_off;
        sycl::half* dst_v = v_cache + dst_off;

        float v[16];
        float s = 0.0f;
        #pragma unroll
        for (int p = 0; p < 16; ++p) {
            const int i = lane + p * 16;
            const float kv = src_k[i];
            v[p] = kv;
            s += kv * kv;
            dst_v[i] = static_cast<sycl::half>(src_v[i]);
        }
        if (k_norm) {
            const float tot = sycl::reduce_over_group(sg, s, sycl::plus<float>());
            const float inv = sycl::rsqrt(tot * (1.0f / 256.0f) + eps);
            #pragma unroll
            for (int p = 0; p < 16; ++p) {
                v[p] = v[p] * inv * k_norm[lane + p * 16];
            }
        }
        {
            const float freq0 = sycl::pow(theta, -2.0f * static_cast<float>(lane) / 64.0f);
            const float ang0  = static_cast<float>(pos) * freq0;
            const float c0 = sycl::cos(ang0), s0 = sycl::sin(ang0);
            const float x0 = v[0], x1 = v[2];
            v[0] = x0 * c0 - x1 * s0;
            v[2] = x0 * s0 + x1 * c0;
        }
        {
            const float freq1 = sycl::pow(theta, -2.0f * static_cast<float>(lane + 16) / 64.0f);
            const float ang1  = static_cast<float>(pos) * freq1;
            const float c1 = sycl::cos(ang1), s1 = sycl::sin(ang1);
            const float x0 = v[1], x1 = v[3];
            v[1] = x0 * c1 - x1 * s1;
            v[3] = x0 * s1 + x1 * c1;
        }
        #pragma unroll
        for (int p = 0; p < 16; ++p) {
            dst_k[lane + p * 16] = static_cast<sycl::half>(v[p]);
        }
    }
};

inline void launch_qsa_norm_rope_kv_write_f16(
    sycl::queue& q,
    const float* K_in, const float* V_in, const float* k_norm,
    sycl::half* k_cache, sycl::half* v_cache,
    int M, int n_kv_heads, int pos0, float eps, float theta
) {
    const int total_heads = M * n_kv_heads;
    constexpr int SG = QsaNormRopeKvWriteF16Kernel::SG;
    constexpr int WG_SG = QsaNormRopeKvWriteF16Kernel::WG_SG;
    const int num_wgs = (total_heads + WG_SG - 1) / WG_SG;
    prof_emit(q.parallel_for(
        sycl::nd_range<1>(static_cast<size_t>(num_wgs) * WG_SG * SG, WG_SG * SG),
        QsaNormRopeKvWriteF16Kernel{K_in, V_in, k_norm, k_cache, v_cache, total_heads, n_kv_heads, pos0, eps, theta}
    ));
}

// Single-launch fused QSA Q(split+norm+RoPE) + K(norm+RoPE+f16 write) + V(f16 write) for HD=256, rope_dim=64!
// Cuts 10 launches/step (20 -> 10) with 0-ULP bit-exact parity and 0 B spill!
struct QsaPrepQkvF16Kernel {
    static constexpr int SG = 16;
    static constexpr int WG_SG = 4;
    const float* q_full;
    const float* q_norm;
    float* Q_out;
    float* gate_out;
    const float* K_in;
    const float* V_in;
    const float* k_norm;
    sycl::half* k_cache;
    sycl::half* v_cache;
    int total_q_heads, total_all_heads, n_heads, n_kv_heads, pos0;
    float eps, theta;
    uint32_t rope_map4 = 0u;   // Wave-8I: != 0 => row m rotates at pos0 + nibble m; its K/V slot stays pos0 + m

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>
        };
    }

    void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane  = static_cast<int>(sg.get_local_linear_id());
        const int idx   = static_cast<int>(it.get_group(0)) * WG_SG + sg_id;
        if (idx >= total_all_heads) return;

        const bool is_q = (idx < total_q_heads);
        const int h_idx = is_q ? idx : (idx - total_q_heads);
        const int m     = is_q ? (h_idx / n_heads) : (h_idx / n_kv_heads);
        const int pos   = pos0 + m;                                                   // K/V cache slot
        const int rpos  = (rope_map4 != 0u) ? (pos0 + ddt_nib(rope_map4, m)) : pos;   // RoPE position

        const float* src_main = is_q ? (q_full + static_cast<size_t>(h_idx) * 512)
                                     : (K_in   + static_cast<size_t>(h_idx) * 256);
        const float* norm_w   = is_q ? q_norm : k_norm;

        float v[16];
        float s = 0.0f;
        if (is_q) {
            const float* src_g = src_main + 256;
            float* dst_g = gate_out + static_cast<size_t>(h_idx) * 256;
            #pragma unroll
            for (int p = 0; p < 16; ++p) {
                const int i = lane + p * 16;
                const float val = src_main[i];
                v[p] = val;
                s += val * val;
                dst_g[i] = src_g[i];
            }
        } else {
            const int h = h_idx % n_kv_heads;
            const float* src_v = V_in + static_cast<size_t>(h_idx) * 256;
            sycl::half* dst_v = v_cache + (static_cast<size_t>(pos) * n_kv_heads + h) * 256;
            #pragma unroll
            for (int p = 0; p < 16; ++p) {
                const int i = lane + p * 16;
                const float val = src_main[i];
                v[p] = val;
                s += val * val;
                dst_v[i] = static_cast<sycl::half>(src_v[i]);
            }
        }
        if (norm_w) {
            const float tot = sycl::reduce_over_group(sg, s, sycl::plus<float>());
            const float inv = sycl::rsqrt(tot * (1.0f / 256.0f) + eps);
            #pragma unroll
            for (int p = 0; p < 16; ++p) {
                v[p] = v[p] * inv * norm_w[lane + p * 16];
            }
        }
        {
            const float freq0 = sycl::pow(theta, -2.0f * static_cast<float>(lane) / 64.0f);
            const float ang0  = static_cast<float>(rpos) * freq0;
            const float c0 = sycl::cos(ang0), s0 = sycl::sin(ang0);
            const float x0 = v[0], x1 = v[2];
            v[0] = x0 * c0 - x1 * s0;
            v[2] = x0 * s0 + x1 * c0;
        }
        {
            const float freq1 = sycl::pow(theta, -2.0f * static_cast<float>(lane + 16) / 64.0f);
            const float ang1  = static_cast<float>(rpos) * freq1;
            const float c1 = sycl::cos(ang1), s1 = sycl::sin(ang1);
            const float x0 = v[1], x1 = v[3];
            v[1] = x0 * c1 - x1 * s1;
            v[3] = x0 * s1 + x1 * c1;
        }
        if (is_q) {
            float* dst_q = Q_out + static_cast<size_t>(h_idx) * 256;
            #pragma unroll
            for (int p = 0; p < 16; ++p) {
                dst_q[lane + p * 16] = v[p];
            }
        } else {
            const int h = h_idx % n_kv_heads;
            sycl::half* dst_k = k_cache + (static_cast<size_t>(pos) * n_kv_heads + h) * 256;
            #pragma unroll
            for (int p = 0; p < 16; ++p) {
                dst_k[lane + p * 16] = static_cast<sycl::half>(v[p]);
            }
        }
    }
};

inline void launch_qsa_prep_qkv_f16(
    sycl::queue& q,
    const float* q_full, const float* q_norm, float* Q_out, float* gate_out,
    const float* K_in, const float* V_in, const float* k_norm,
    sycl::half* k_cache, sycl::half* v_cache,
    int M, int n_heads, int n_kv_heads, int pos0, float eps, float theta, uint32_t rope_map4 = 0u
) {
    if (rope_map4 != 0u && M > 8) throw std::invalid_argument("launch_qsa_prep_qkv_f16: position map needs M <= 8");
    const int total_q   = M * n_heads;
    const int total_all = M * (n_heads + n_kv_heads);
    constexpr int SG    = QsaPrepQkvF16Kernel::SG;
    constexpr int WG_SG = QsaPrepQkvF16Kernel::WG_SG;
    const int num_wgs   = (total_all + WG_SG - 1) / WG_SG;
    prof_emit(q.parallel_for(
        sycl::nd_range<1>(static_cast<size_t>(num_wgs) * WG_SG * SG, WG_SG * SG),
        QsaPrepQkvF16Kernel{q_full, q_norm, Q_out, gate_out, K_in, V_in, k_norm, k_cache, v_cache,
                            total_q, total_all, n_heads, n_kv_heads, pos0, eps, theta, rope_map4}
    ));
}

// Wave-8E: single-launch fused QSA prep for the Q8_0 KV cache (HD = 256, rope_dim = 64):
//   Q heads (idx <  total_q_heads): split + RMSNorm + NeoX RoPE, exactly QsaPrepQkvF16Kernel's Q path;
//   K/V heads (idx >= total_q_heads): K RMSNorm + RoPE (QsaPrepQkvF16Kernel's math) and V, each quantised
//   per 32-element block into k_q8/k_sc and v_q8/v_sc with launch_kv_write_q8's formula:
//     amax = max |x|, d = amax / 127, inv = d > 0 ? 1 / d : 0, sc = half(d), q = clamp(round(x * inv), +-127)
//   so the cache bytes are those of head_rmsnorm + rope + launch_kv_write_q8 (the 4-launch path it replaces).
// Lane l holds element l + 16 p (p = 0..15), so block b (elements 32b..32b+31) is v[2b] and v[2b + 1] across
// the 16 lanes and its amax is one exact sub-group max. total_q_heads == 0 -> K/V only (kv_only layers).
// grf_size<128>, 16 floats/lane of live state (0 B spill), no SLM, no WG barriers.
struct QsaPrepQkvQ8Kernel {
    static constexpr int SG = 16;
    static constexpr int WG_SG = 4;
    const float* q_full;   // nullable when total_q_heads == 0
    const float* q_norm;
    float* Q_out;
    float* gate_out;
    const float* K_in;
    const float* V_in;
    const float* k_norm;
    int8_t* k_q8;
    sycl::half* k_sc;
    int8_t* v_q8;
    sycl::half* v_sc;
    int total_q_heads, total_all_heads, n_heads, n_kv_heads, pos0;
    float eps, theta;
    uint32_t rope_map4 = 0u;   // Wave-8I: != 0 => row m rotates at pos0 + nibble m; its K/V slot stays pos0 + m

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>
        };
    }

    // One Q8_0 block: x0 = element lane, x1 = element 16 + lane of the block (launch_kv_write_q8's quant32).
    static inline void quant_block32(const sycl::sub_group& sg, int lane, float x0, float x1,
                                     int8_t* dst, sycl::half* sc_dst) {
        const float a0 = sycl::fabs(x0), a1 = sycl::fabs(x1);
        const float amax = sycl::reduce_over_group(sg, (a1 > a0) ? a1 : a0, sycl::maximum<float>());
        const float d = amax / 127.0f;
        const float inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
        int q0 = static_cast<int>(sycl::round(x0 * inv));
        int q1 = static_cast<int>(sycl::round(x1 * inv));
        if (q0 > 127) q0 = 127;
        if (q0 < -127) q0 = -127;
        if (q1 > 127) q1 = 127;
        if (q1 < -127) q1 = -127;
        dst[lane]      = static_cast<int8_t>(q0);
        dst[16 + lane] = static_cast<int8_t>(q1);
        if (lane == 0) *sc_dst = static_cast<sycl::half>(d);
    }

    void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane  = static_cast<int>(sg.get_local_linear_id());
        const int idx   = static_cast<int>(it.get_group(0)) * WG_SG + sg_id;
        if (idx >= total_all_heads) return;

        const bool is_q = (idx < total_q_heads);
        const int h_idx = is_q ? idx : (idx - total_q_heads);
        const int m     = is_q ? (h_idx / n_heads) : (h_idx / n_kv_heads);
        const int pos   = pos0 + m;                                                   // K/V cache slot
        const int rpos  = (rope_map4 != 0u) ? (pos0 + ddt_nib(rope_map4, m)) : pos;   // RoPE position

        const float* src_main = is_q ? (q_full + static_cast<size_t>(h_idx) * 512)
                                     : (K_in   + static_cast<size_t>(h_idx) * 256);
        const float* norm_w   = is_q ? q_norm : k_norm;
        // Q8_0 cache row of this (pos, kv head): 256 int8 + 8 scales (kv_blks = n_kv_heads * 8).
        const size_t kv_head = is_q ? 0 : (static_cast<size_t>(pos) * n_kv_heads + static_cast<size_t>(h_idx % n_kv_heads));

        float v[16];
        float s = 0.0f;
        if (is_q) {
            const float* src_g = src_main + 256;
            float* dst_g = gate_out + static_cast<size_t>(h_idx) * 256;
            #pragma unroll
            for (int p = 0; p < 16; ++p) {
                const int i = lane + p * 16;
                const float val = src_main[i];
                v[p] = val;
                s += val * val;
                dst_g[i] = src_g[i];
            }
        } else {
            // V: quantise block by block straight from V_in (2 live values per lane).
            const float* src_v = V_in + static_cast<size_t>(h_idx) * 256;
            int8_t* dst_v = v_q8 + kv_head * 256;
            sycl::half* dst_vs = v_sc + kv_head * 8;
            #pragma unroll
            for (int b = 0; b < 8; ++b) {
                quant_block32(sg, lane, src_v[32 * b + lane], src_v[32 * b + 16 + lane], dst_v + 32 * b, dst_vs + b);
            }
            #pragma unroll
            for (int p = 0; p < 16; ++p) {
                const int i = lane + p * 16;
                const float val = src_main[i];
                v[p] = val;
                s += val * val;
            }
        }
        if (norm_w) {
            const float tot = sycl::reduce_over_group(sg, s, sycl::plus<float>());
            const float inv = sycl::rsqrt(tot * (1.0f / 256.0f) + eps);
            #pragma unroll
            for (int p = 0; p < 16; ++p) {
                v[p] = v[p] * inv * norm_w[lane + p * 16];
            }
        }
        {
            const float freq0 = sycl::pow(theta, -2.0f * static_cast<float>(lane) / 64.0f);
            const float ang0  = static_cast<float>(rpos) * freq0;
            const float c0 = sycl::cos(ang0), s0 = sycl::sin(ang0);
            const float x0 = v[0], x1 = v[2];
            v[0] = x0 * c0 - x1 * s0;
            v[2] = x0 * s0 + x1 * c0;
        }
        {
            const float freq1 = sycl::pow(theta, -2.0f * static_cast<float>(lane + 16) / 64.0f);
            const float ang1  = static_cast<float>(rpos) * freq1;
            const float c1 = sycl::cos(ang1), s1 = sycl::sin(ang1);
            const float x0 = v[1], x1 = v[3];
            v[1] = x0 * c1 - x1 * s1;
            v[3] = x0 * s1 + x1 * c1;
        }
        if (is_q) {
            float* dst_q = Q_out + static_cast<size_t>(h_idx) * 256;
            #pragma unroll
            for (int p = 0; p < 16; ++p) {
                dst_q[lane + p * 16] = v[p];
            }
        } else {
            int8_t* dst_k = k_q8 + kv_head * 256;
            sycl::half* dst_ks = k_sc + kv_head * 8;
            quant_block32(sg, lane, v[0],  v[1],  dst_k + 0,   dst_ks + 0);
            quant_block32(sg, lane, v[2],  v[3],  dst_k + 32,  dst_ks + 1);
            quant_block32(sg, lane, v[4],  v[5],  dst_k + 64,  dst_ks + 2);
            quant_block32(sg, lane, v[6],  v[7],  dst_k + 96,  dst_ks + 3);
            quant_block32(sg, lane, v[8],  v[9],  dst_k + 128, dst_ks + 4);
            quant_block32(sg, lane, v[10], v[11], dst_k + 160, dst_ks + 5);
            quant_block32(sg, lane, v[12], v[13], dst_k + 192, dst_ks + 6);
            quant_block32(sg, lane, v[14], v[15], dst_k + 224, dst_ks + 7);
        }
    }
};

// Q8_0 twin of launch_qsa_prep_qkv_f16 (1 launch instead of split/norm/RoPE(Q) + norm(K) + RoPE(K) + kv_write_q8).
inline void launch_qsa_prep_qkv_q8(
    sycl::queue& q,
    const float* q_full, const float* q_norm, float* Q_out, float* gate_out,
    const float* K_in, const float* V_in, const float* k_norm,
    int8_t* k_q8, sycl::half* k_sc, int8_t* v_q8, sycl::half* v_sc,
    int M, int n_heads, int n_kv_heads, int pos0, float eps, float theta, uint32_t rope_map4 = 0u
) {
    if (rope_map4 != 0u && M > 8) throw std::invalid_argument("launch_qsa_prep_qkv_q8: position map needs M <= 8");
    const int total_q   = M * n_heads;
    const int total_all = M * (n_heads + n_kv_heads);
    constexpr int SG    = QsaPrepQkvQ8Kernel::SG;
    constexpr int WG_SG = QsaPrepQkvQ8Kernel::WG_SG;
    const int num_wgs   = (total_all + WG_SG - 1) / WG_SG;
    prof_emit(q.parallel_for(
        sycl::nd_range<1>(static_cast<size_t>(num_wgs) * WG_SG * SG, WG_SG * SG),
        QsaPrepQkvQ8Kernel{q_full, q_norm, Q_out, gate_out, K_in, V_in, k_norm, k_q8, k_sc, v_q8, v_sc,
                           total_q, total_all, n_heads, n_kv_heads, pos0, eps, theta, rope_map4}
    ));
}

// Q8_0 twin of launch_qsa_norm_rope_kv_write_f16 (kv_only layers): the same kernel with no Q heads.
inline void launch_qsa_norm_rope_kv_write_q8(
    sycl::queue& q,
    const float* K_in, const float* V_in, const float* k_norm,
    int8_t* k_q8, sycl::half* k_sc, int8_t* v_q8, sycl::half* v_sc,
    int M, int n_kv_heads, int pos0, float eps, float theta
) {
    const int total_all = M * n_kv_heads;
    constexpr int SG    = QsaPrepQkvQ8Kernel::SG;
    constexpr int WG_SG = QsaPrepQkvQ8Kernel::WG_SG;
    const int num_wgs   = (total_all + WG_SG - 1) / WG_SG;
    prof_emit(q.parallel_for(
        sycl::nd_range<1>(static_cast<size_t>(num_wgs) * WG_SG * SG, WG_SG * SG),
        QsaPrepQkvQ8Kernel{nullptr, nullptr, nullptr, nullptr, K_in, V_in, k_norm, k_q8, k_sc, v_q8, v_sc,
                           0, total_all, 1, n_kv_heads, pos0, eps, theta}
    ));
}

// QSA Indexer: store raw un-normed un-rotated indexer keys into circular ring buffer
inline void launch_qsa_store_k_raw(
    sycl::queue& q, const float* k_raw, float* k_raw_ring,
    int M, int pos0, int raw_ring, int idx_dim
) {
    const size_t total = static_cast<size_t>(M) * idx_dim;
    const int wg = 256;
    const size_t glob = ((total + wg - 1) / wg) * wg;
    prof_emit(q.parallel_for(sycl::nd_range<1>(glob, wg), [=](sycl::nd_item<1> it) {
        size_t g = it.get_global_id(0);
        if (g >= total) return;
        int m = static_cast<int>(g / static_cast<size_t>(idx_dim));
        int d = static_cast<int>(g % static_cast<size_t>(idx_dim));
        int slot = (pos0 + m) % raw_ring;
        k_raw_ring[static_cast<size_t>(slot) * idx_dim + d] = k_raw[g];
    }));
}

// QSA Indexer block pooling body, one 16-lane sub-group per block (mean over kpool raw keys -> RMSNorm -> partial
// NeoX RoPE (rope_dim 64) at pos_first -> F16). slot_of(t) = raw-ring slot of logical position t. Shared by the
// chain launcher and the Wave-8I DDTree launcher so both run the very same arithmetic.
template <class SlotFn>
inline void qsa_pool_block_128_sg(const sycl::sub_group& sg, int lane, const float* k_raw_ring, const float* k_norm_w,
                                  sycl::half* dst, int pos_first, int kpool, float inv_kp, float eps, float theta,
                                  SlotFn slot_of) {
    constexpr int SG = 16;
    constexpr int D = 128;
    constexpr int N_P = D / SG; // 8
    float val[N_P];
    #pragma unroll
    for (int p = 0; p < N_P; ++p) val[p] = 0.0f;

    for (int j = 0; j < kpool; ++j) {
        int slot = slot_of(pos_first + j);
        const float* kr = k_raw_ring + static_cast<size_t>(slot) * D;
        #pragma unroll
        for (int p = 0; p < N_P; ++p) val[p] += kr[lane + p * SG];
    }

    float ss = 0.0f;
    #pragma unroll
    for (int p = 0; p < N_P; ++p) {
        val[p] *= inv_kp;
        ss += val[p] * val[p];
    }
    ss = sycl::reduce_over_group(sg, ss, sycl::plus<float>());
    float inv_rms = sycl::rsqrt(ss / static_cast<float>(D) + eps);
    #pragma unroll
    for (int p = 0; p < N_P; ++p) {
        val[p] = val[p] * inv_rms * k_norm_w[lane + p * SG];
    }

    // Partial NEOX RoPE (rope_dim = 64, half = 32): pairs (val[0], val[2]) and (val[1], val[3])
    {
        float f0 = sycl::pow(theta, -2.0f * static_cast<float>(lane) / 64.0f);
        float a0 = static_cast<float>(pos_first) * f0;
        float c0 = sycl::cos(a0), s0 = sycl::sin(a0);
        float x0 = val[0], x1 = val[2];
        val[0] = x0 * c0 - x1 * s0;
        val[2] = x0 * s0 + x1 * c0;

        float f1 = sycl::pow(theta, -2.0f * static_cast<float>(lane + 16) / 64.0f);
        float a1 = static_cast<float>(pos_first) * f1;
        float c1 = sycl::cos(a1), s1 = sycl::sin(a1);
        float y0 = val[1], y1 = val[3];
        val[1] = y0 * c1 - y1 * s1;
        val[3] = y0 * s1 + y1 * c1;
    }

    #pragma unroll
    for (int p = 0; p < N_P; ++p) dst[lane + p * SG] = static_cast<sycl::half>(val[p]);
}

// QSA Indexer: pool newly completed blocks [b_first .. b_last_excl - 1]
// Exact match to qwen4exp.cpp:852-868 (mean over kpool -> RMSNorm -> partial NEOX RoPE=64 at pos=b*kpool -> F16)
inline void launch_qsa_pool_blocks_128(
    sycl::queue& q,
    const float* k_raw_ring, int raw_ring,
    const float* k_norm_w,
    sycl::half* idx_k_pooled,
    int b_first, int n_new, int kpool,
    float eps, float theta
) {
    if (n_new <= 0) return;
    constexpr int SG = 16;
    constexpr int D = 128;
    constexpr int WG_SG = 16;
    const int num_wgs = (n_new + WG_SG - 1) / WG_SG;
    const float inv_kp = 1.0f / static_cast<float>(kpool);

    prof_emit(q.parallel_for(
        sycl::nd_range<1>(num_wgs * WG_SG * SG, WG_SG * SG),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            auto sg = it.get_sub_group();
            int sg_id = static_cast<int>(sg.get_group_linear_id());
            int lane  = static_cast<int>(sg.get_local_linear_id());
            int bi    = static_cast<int>(it.get_group(0)) * WG_SG + sg_id;
            if (bi >= n_new) return;
            int b = b_first + bi;
            int pos_first = b * kpool;
            qsa_pool_block_128_sg(sg, lane, k_raw_ring, k_norm_w, idx_k_pooled + static_cast<size_t>(b) * D,
                                  pos_first, kpool, inv_kp, eps, theta,
                                  [=](int t) { return t % raw_ring; });
        }
    ));
}

// Wave-8I DDTree verify: per-row pooled copy of the block each tree row COMPLETES. Row a (logical position
// pos0 + depth(a)) completes block b = (pos0 + depth(a)) / kpool when (pos0 + depth(a) + 1) % kpool == 0; that block
// pools the raw keys of row a's own ancestor path (physical ring slots pos0 + ancestor) plus committed positions
// < pos0, exactly the keys a serial decode would have pooled. Output: tree_pooled[a][128] (rows that complete no
// block are left untouched and never read). The committed idx_k_pooled is not written during a tree verify.
inline void launch_qsa_pool_blocks_128_tree(
    sycl::queue& q,
    const float* k_raw_ring, int raw_ring,
    const float* k_norm_w,
    sycl::half* tree_pooled,   // [kDdTreeRows][128]
    int pos0, int kpool, float eps, float theta, const DdTreePlan& tree
) {
    if (tree.n < 2 || tree.n > kDdTreeRows) throw std::invalid_argument("launch_qsa_pool_blocks_128_tree: tree rows");
    constexpr int SG = 16;
    constexpr int D = 128;
    const int n = tree.n;
    const float inv_kp = 1.0f / static_cast<float>(kpool);
    const DdTreePlan t = tree;
    prof_emit(q.parallel_for(
        sycl::nd_range<1>(static_cast<size_t>(kDdTreeRows) * SG, static_cast<size_t>(kDdTreeRows) * SG),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            auto sg = it.get_sub_group();
            const int a    = static_cast<int>(sg.get_group_linear_id());
            const int lane = static_cast<int>(sg.get_local_linear_id());
            if (a >= n) return;
            const int lp = pos0 + ddt_depth(t, a);   // logical position of row a
            if (((lp + 1) % kpool) != 0) return;
            const int b = lp / kpool;
            const uint32_t anc = ddt_anc(t, a);
            qsa_pool_block_128_sg(sg, lane, k_raw_ring, k_norm_w, tree_pooled + static_cast<size_t>(a) * D,
                                  b * kpool, kpool, inv_kp, eps, theta,
                                  [=](int lt) {
                                      const int phys = (lt < pos0) ? lt : (pos0 + ddt_anc_at_depth(anc, lt - pos0));
                                      return phys % raw_ring;
                                  });
        }
    ));
}

// QSA Indexer Scoring: score[m, b] = (1/sqrt(128)) * sum_{h=0..idx_n_head-1} max(dot(q_idx[m,h], idx_k_pooled[b]), 0)
// Wave-8I TREE: row m sits at logical position pos0 + depth(m); a visible block that contains positions >= pos0 is
// read from tree_pooled[ancestor of m that completed it] instead of the committed idx_k_pooled.
template <bool TREE>
inline void launch_qsa_score_128_impl(
    sycl::queue& q,
    const float* q_idx,         // [M, idx_n_head, 128]
    const sycl::half* k_pooled, // [max_blocks, 128]
    float* scores,              // [M, n_pool_stride]
    int M, int pos0, int kpool, int n_top_pool, int n_pool_stride, int idx_n_head,
    [[maybe_unused]] DdTreePlan tree, [[maybe_unused]] const sycl::half* tree_pooled
) {
    if constexpr (!TREE) {
        if (launch_qsa_score_128_fast_if_applicable(
                q, q_idx, k_pooled, scores, M, pos0, kpool, n_top_pool, n_pool_stride, idx_n_head)) {
            return;
        }
    }
    constexpr int SG = 16;
    constexpr int D = 128;
    constexpr int N_P = D / SG; // 8
    constexpr int WG_SG = 16;
    const int total = M * n_pool_stride;
    const int num_wgs = (total + WG_SG - 1) / WG_SG;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));

    prof_emit(q.parallel_for(
        sycl::nd_range<1>(num_wgs * WG_SG * SG, WG_SG * SG),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            auto sg = it.get_sub_group();
            int sg_id = static_cast<int>(sg.get_group_linear_id());
            int lane  = static_cast<int>(sg.get_local_linear_id());
            int mb    = static_cast<int>(it.get_group(0)) * WG_SG + sg_id;
            if (mb >= total) return;
            int m = mb / n_pool_stride;
            int b = mb % n_pool_stride;
            int row_off = m;
            if constexpr (TREE) row_off = ddt_depth(tree, m);
            int nv = (pos0 + row_off + 1) / kpool;
            if (nv <= n_top_pool || b >= nv) return;

            const sycl::half* kp = k_pooled + static_cast<size_t>(b) * D;
            if constexpr (TREE) {
                const int last = b * kpool + kpool - 1;
                if (last >= pos0) kp = tree_pooled + static_cast<size_t>(ddt_anc_at_depth(ddt_anc(tree, m), last - pos0)) * D;
            }
            float kv[N_P];
            #pragma unroll
            for (int p = 0; p < N_P; ++p) kv[p] = static_cast<float>(kp[lane + p * SG]);

            float total_s = 0.0f;
            for (int h = 0; h < idx_n_head; ++h) {
                const float* qp = q_idx + (static_cast<size_t>(m) * idx_n_head + h) * D;
                float dot = 0.0f;
                #pragma unroll
                for (int p = 0; p < N_P; ++p) dot += qp[lane + p * SG] * kv[p];
                dot = sycl::reduce_over_group(sg, dot, sycl::plus<float>());
                if (dot > 0.0f) total_s += dot;
            }
            if (lane == 0) scores[static_cast<size_t>(m) * n_pool_stride + b] = total_s * scale;
        }
    ));
}

inline void launch_qsa_score_128(
    sycl::queue& q,
    const float* q_idx,         // [M, idx_n_head, 128]
    const sycl::half* k_pooled, // [max_blocks, 128]
    float* scores,              // [M, n_pool_stride]
    int M, int pos0, int kpool, int n_top_pool, int n_pool_stride, int idx_n_head
) {
    launch_qsa_score_128_impl<false>(q, q_idx, k_pooled, scores, M, pos0, kpool, n_top_pool, n_pool_stride, idx_n_head,
                                     DdTreePlan{}, nullptr);
}

inline void launch_qsa_score_128_tree(
    sycl::queue& q, const float* q_idx, const sycl::half* k_pooled, const sycl::half* tree_pooled, float* scores,
    int pos0, int kpool, int n_top_pool, int n_pool_stride, int idx_n_head, const DdTreePlan& tree
) {
    if (tree.n < 2 || tree.n > kDdTreeRows || tree_pooled == nullptr)
        throw std::invalid_argument("launch_qsa_score_128_tree: invalid tree launch");
    launch_qsa_score_128_impl<true>(q, q_idx, k_pooled, scores, tree.n, pos0, kpool, n_top_pool, n_pool_stride, idx_n_head,
                                    tree, tree_pooled);
}

// QSA Top-K Block Selection via 8-pass 4-bit MSB Radix Select in SLM
// Break ties by lowest block index and emit selected indices in ascending order.
// Wave-8I TREE: row m's visible block count follows its logical position pos0 + depth(m).
template <bool TREE>
inline void launch_qsa_topk_blocks_impl(
    sycl::queue& q,
    const float* scores,   // [M, n_pool_stride]
    int32_t* top_blocks,   // [M, n_top_pool]
    int M, int pos0, int kpool, int n_top_pool, int n_pool_stride, [[maybe_unused]] DdTreePlan tree
) {
    constexpr int WG = 256;
    prof_emit(q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint32_t, 1> hist(16, h);
        sycl::local_accessor<uint32_t, 1> state(2, h); // [0]=prefix, [1]=remaining rank within prefix
        h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(M) * WG, WG), [=](sycl::nd_item<1> it) {
            int m   = static_cast<int>(it.get_group(0));
            int tid = static_cast<int>(it.get_local_id(0));
            int row_off = m;
            if constexpr (TREE) row_off = ddt_depth(tree, m);
            int nv  = (pos0 + row_off + 1) / kpool;
            if (nv <= n_top_pool) return;

            const float* srow = scores + static_cast<size_t>(m) * n_pool_stride;
            int32_t* out_row  = top_blocks + static_cast<size_t>(m) * n_top_pool;

            if (tid == 0) {
                state[0] = 0u;
                state[1] = static_cast<uint32_t>(n_top_pool);
            }
            it.barrier(sycl::access::fence_space::local_space);

            uint32_t prefix_mask = 0u;
            for (int shift = 28; shift >= 0; shift -= 4) {
                if (tid < 16) hist[tid] = 0u;
                it.barrier(sycl::access::fence_space::local_space);

                uint32_t cur_prefix = state[0];
                for (int b = tid; b < nv; b += WG) {
                    float v = srow[b];
                    uint32_t u = (v > 0.0f) ? sycl::bit_cast<uint32_t>(v) : 0u;
                    if ((u & prefix_mask) == cur_prefix) {
                        uint32_t bin = (u >> shift) & 0xFu;
                        sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed,
                            sycl::memory_scope::work_group, sycl::access::address_space::local_space> aref(hist[bin]);
                        aref.fetch_add(1u);
                    }
                }
                it.barrier(sycl::access::fence_space::local_space);

                if (tid == 0) {
                    uint32_t rem = state[1];
                    for (int bin = 15; bin >= 0; --bin) {
                        uint32_t cnt = hist[bin];
                        if (cnt < rem) {
                            rem -= cnt;
                        } else {
                            state[0] = cur_prefix | (static_cast<uint32_t>(bin) << shift);
                            state[1] = rem;
                            break;
                        }
                    }
                }
                prefix_mask |= (0xFu << shift);
                it.barrier(sycl::access::fence_space::local_space);
            }

            const uint32_t thresh = state[0];
            const uint32_t tie_budget = state[1];
            // Each lane owns a contiguous interval. The two prefixes give its
            // first output slot, including only the earliest tie_budget ties.
            const int whole = nv / WG, extra = nv % WG;
            const int begin = tid * whole + sycl::min(tid, extra);
            const int end = begin + whole + static_cast<int>(tid < extra);
            uint32_t greater = 0, equal = 0;
            for (int b = begin; b < end; ++b) {
                const float v = srow[b];
                const uint32_t u = v > 0.0f ? sycl::bit_cast<uint32_t>(v) : 0u;
                greater += u > thresh;
                equal += u == thresh;
            }
            uint32_t slot = sycl::exclusive_scan_over_group(it.get_group(), greater, sycl::plus<uint32_t>());
            uint32_t ties = sycl::exclusive_scan_over_group(it.get_group(), equal, sycl::plus<uint32_t>());
            slot += sycl::min(ties, tie_budget);
            for (int b = begin; b < end; ++b) {
                const float v = srow[b];
                const uint32_t u = v > 0.0f ? sycl::bit_cast<uint32_t>(v) : 0u;
                if (u > thresh || (u == thresh && ties < tie_budget)) out_row[slot++] = b;
                ties += u == thresh;
            }
        });
    }));
}

inline void launch_qsa_topk_blocks(
    sycl::queue& q,
    const float* scores,   // [M, n_pool_stride]
    int32_t* top_blocks,   // [M, n_top_pool]
    int M, int pos0, int kpool, int n_top_pool, int n_pool_stride
) {
    launch_qsa_topk_blocks_impl<false>(q, scores, top_blocks, M, pos0, kpool, n_top_pool, n_pool_stride, DdTreePlan{});
}

inline void launch_qsa_topk_blocks_tree(
    sycl::queue& q, const float* scores, int32_t* top_blocks,
    int pos0, int kpool, int n_top_pool, int n_pool_stride, const DdTreePlan& tree
) {
    if (tree.n < 2 || tree.n > kDdTreeRows) throw std::invalid_argument("launch_qsa_topk_blocks_tree: tree rows");
    launch_qsa_topk_blocks_impl<true>(q, scores, top_blocks, tree.n, pos0, kpool, n_top_pool, n_pool_stride, tree);
}

// GQA-8 XMX DPAS Sparse Attention for HD=256 FP16 prefill (M >= 16, grf_size<256>, 0 B spill/private!)
// 1 WG per (m, kvh): 8 SGs (each owns a 32-dim D-slice), BK=32 keys/tile, 25.06 KiB aliased K/V SLM
// (4 resident WGs = 32 SGs/Xe-core), FP16 Q/K/V/P DPAS + FP32 online softmax & O accumulators.
// Validated on Arc Pro B70: 13.36 ms vs 25.93 ms scalar (1.94x speedup, 669 GB/s, max_abs=1.4e-5).
struct GqaSparseAttn256Gqa8FastXmxKernel {
    static constexpr int SG = 16;
    static constexpr int NSG = 8;
    static constexpr int GQA = 8;
    static constexpr int BK = 32;
    static constexpr int HD = 256;
    static constexpr int D_SLICE = HD / NSG; // 32
    static constexpr int KV_STRIDE = 264;    // 256 + 8 halfs pad for SLM bank-conflict avoidance

    const float* Q;
    const sycl::half* k_f16;
    const sycl::half* v_f16;
    const int32_t* top_blocks;
    float* out;
    int M, pos0, kpool, n_top_pool, n_heads, n_kv_heads;
    float scale;
    sycl::local_accessor<sycl::half, 1> kv_slm;   // 32*264 halfs; Q staging aliases it
    sycl::local_accessor<float, 1> s_slm;         // 8 partial [8 heads,32 keys]
    sycl::local_accessor<sycl::half, 1> p_slm;    // [8 heads,32 keys]
    sycl::local_accessor<float, 1> alpha_slm;     // [8 heads]
    sycl::local_accessor<float, 1> inv_slm;       // [8 heads]

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<256>,
            sycl::ext::oneapi::experimental::sub_group_size<16>
        };
    }

    void operator()(sycl::nd_item<1> it) const {
        namespace jm = sycl::ext::oneapi::experimental::matrix;
        using hf = sycl::half;
        using MatA = jm::joint_matrix<sycl::sub_group, hf, jm::use::a,
                                      GQA, 16, jm::layout::row_major>;
        using MatBCol = jm::joint_matrix<sycl::sub_group, hf, jm::use::b,
                                         16, 16, jm::layout::col_major>;
        using MatBRow = jm::joint_matrix<sycl::sub_group, hf, jm::use::b,
                                         16, 16, jm::layout::row_major>;
        using MatC = jm::joint_matrix<sycl::sub_group, float, jm::use::accumulator,
                                      GQA, 16>;

        auto sg = it.get_sub_group();
        const int wg_id = static_cast<int>(it.get_group(0));
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());

        const int m = wg_id / n_kv_heads;
        const int kvh = wg_id % n_kv_heads;
        const int qh0 = kvh * GQA;
        const int d_base = sg_id * D_SLICE;
        const int kv_dim = n_kv_heads * HD;

        const int seq_len = pos0 + m + 1;
        const int nv = seq_len / kpool;
        const bool use_sparse = (nv > n_top_pool);
        const int n_top_toks = use_sparse ? (n_top_pool * kpool) : 0;
        const int n_tail = seq_len % kpool;
        const int tail_start = nv * kpool;
        const int n_attend = use_sparse ? (n_top_toks + n_tail) : seq_len;
        const int32_t* tb = top_blocks + static_cast<size_t>(m) * n_top_pool;

        hf* q_tmp = &kv_slm[static_cast<size_t>(sg_id) * GQA * D_SLICE];
        for (int r = 0; r < GQA; ++r) {
            const float* qsrc = Q + (static_cast<size_t>(m) * n_heads + qh0 + r) * HD + d_base;
            #pragma unroll
            for (int j = 0; j < D_SLICE / SG; ++j) {
                const int d = j * SG + lane;
                q_tmp[r * D_SLICE + d] = static_cast<hf>(sycl::clamp(qsrc[d], -65504.0f, 65504.0f));
            }
        }
        sycl::group_barrier(sg);
        auto kv_mp = kv_slm.template get_multi_ptr<sycl::access::decorated::no>();
        auto q_mp = kv_mp + static_cast<size_t>(sg_id) * GQA * D_SLICE;
        MatA qa0, qa1;
        jm::joint_matrix_load(sg, qa0, q_mp, D_SLICE);
        jm::joint_matrix_load(sg, qa1, q_mp + 16, D_SLICE);
        it.barrier(sycl::access::fence_space::local_space);

        MatC oa0, oa1;
        jm::joint_matrix_fill(sg, oa0, 0.0f);
        jm::joint_matrix_fill(sg, oa1, 0.0f);

        float ms0 = -1e38f, ms1 = -1e38f, ms2 = -1e38f, ms3 = -1e38f;
        float ms4 = -1e38f, ms5 = -1e38f, ms6 = -1e38f, ms7 = -1e38f;
        float se0 = 0.0f, se1 = 0.0f, se2 = 0.0f, se3 = 0.0f;
        float se4 = 0.0f, se5 = 0.0f, se6 = 0.0f, se7 = 0.0f;

        auto s_mp = s_slm.template get_multi_ptr<sycl::access::decorated::no>()
                  + static_cast<size_t>(sg_id) * GQA * BK;
        auto p_mp = p_slm.template get_multi_ptr<sycl::access::decorated::no>();
        hf* p = &p_slm[0];

        for (int base = 0; base < n_attend; base += BK) {
            const int rem = n_attend - base;
            const int cnt = (rem < BK) ? rem : BK;

            auto token_for = [&](int j_local) {
                const int j = sg_id * 4 + j_local;
                int t = 0;
                if (lane == 0 && j < cnt) {
                    const int idx = base + j;
                    if (!use_sparse) {
                        t = idx;
                    } else if (idx < n_top_toks) {
                        t = tb[idx / kpool] * kpool + (idx % kpool);
                    } else {
                        t = tail_start + (idx - n_top_toks);
                    }
                }
                return sycl::group_broadcast(sg, t, uint32_t{0});
            };
            const int t0 = token_for(0);
            const int t1 = token_for(1);
            const int t2 = token_for(2);
            const int t3 = token_for(3);

            auto load_tile = [&](const hf* src) {
                auto load_row = [&](int j_local, int t) {
                    const int j = sg_id * 4 + j_local;
                    #pragma unroll
                    for (int n = 0; n < HD / (SG * 4); ++n) {
                        const int d4 = (lane + n * SG) * 4;
                        sycl::half4 x(static_cast<hf>(0.0f));
                        if (j < cnt) {
                            const size_t off = static_cast<size_t>(t) * kv_dim
                                             + static_cast<size_t>(kvh) * HD + d4;
                            auto g_mp = sycl::address_space_cast<
                                sycl::access::address_space::global_space,
                                sycl::access::decorated::no>(src + off);
                            x.load(0, g_mp);
                        }
                        x.store(0, kv_mp + j * KV_STRIDE + d4);
                    }
                };
                load_row(0, t0);
                load_row(1, t1);
                load_row(2, t2);
                load_row(3, t3);
            };

            load_tile(k_f16);
            it.barrier(sycl::access::fence_space::local_space);

            MatC sc0, sc1;
            jm::joint_matrix_fill(sg, sc0, 0.0f);
            jm::joint_matrix_fill(sg, sc1, 0.0f);
            auto qk_step = [&](const MatA& qa, int d_off) {
                MatBCol kb;
                jm::joint_matrix_load(sg, kb, kv_mp + d_base + d_off, KV_STRIDE);
                jm::joint_matrix_mad(sg, sc0, qa, kb, sc0);
                jm::joint_matrix_load(sg, kb, kv_mp + 16 * KV_STRIDE + d_base + d_off,
                                      KV_STRIDE);
                jm::joint_matrix_mad(sg, sc1, qa, kb, sc1);
            };
            qk_step(qa0, 0);
            qk_step(qa1, 16);
            jm::joint_matrix_store(sg, sc0, s_mp, BK, jm::layout::row_major);
            jm::joint_matrix_store(sg, sc1, s_mp + 16, BK, jm::layout::row_major);
            it.barrier(sycl::access::fence_space::local_space);

            if (sg_id == 0) {
                const float* s0p = &s_slm[0 * GQA * BK];
                const float* s1p = &s_slm[1 * GQA * BK];
                const float* s2p = &s_slm[2 * GQA * BK];
                const float* s3p = &s_slm[3 * GQA * BK];
                const float* s4p = &s_slm[4 * GQA * BK];
                const float* s5p = &s_slm[5 * GQA * BK];
                const float* s6p = &s_slm[6 * GQA * BK];
                const float* s7p = &s_slm[7 * GQA * BK];
                auto sm_row = [&](int r, float& ms, float& se) {
                    const int i0 = r * BK + lane;
                    const int i1 = r * BK + 16 + lane;
                    const bool v0 = lane < cnt;
                    const bool v1 = 16 + lane < cnt;
                    auto reduced_score = [&](int i) {
                        return ((((s0p[i] + s1p[i]) + (s2p[i] + s3p[i]))
                               + ((s4p[i] + s5p[i]) + (s6p[i] + s7p[i]))) * scale);
                    };
                    const float x0 = v0 ? reduced_score(i0) : -1e38f;
                    const float x1 = v1 ? reduced_score(i1) : -1e38f;
                    const float tmax = sycl::reduce_over_group(
                        sg, sycl::fmax(x0, x1), sycl::maximum<float>());
                    if (tmax > -1e30f) {
                        const float nmax = (tmax > ms) ? tmax : ms;
                        const float a = (se > 0.0f) ? sycl::exp(ms - nmax) : 0.0f;
                        const float e0 = v0 ? sycl::exp(x0 - nmax) : 0.0f;
                        const float e1 = v1 ? sycl::exp(x1 - nmax) : 0.0f;
                        const float tsum = sycl::reduce_over_group(sg, e0 + e1, sycl::plus<float>());
                        se = se * a + tsum;
                        ms = nmax;
                        if (lane == 0) alpha_slm[r] = a;
                        p[i0] = static_cast<hf>(e0);
                        p[i1] = static_cast<hf>(e1);
                    } else {
                        if (lane == 0) alpha_slm[r] = 1.0f;
                        p[i0] = static_cast<hf>(0.0f);
                        p[i1] = static_cast<hf>(0.0f);
                    }
                };
                sm_row(0, ms0, se0);
                sm_row(1, ms1, se1);
                sm_row(2, ms2, se2);
                sm_row(3, ms3, se3);
                sm_row(4, ms4, se4);
                sm_row(5, ms5, se5);
                sm_row(6, ms6, se6);
                sm_row(7, ms7, se7);
            }
            it.barrier(sycl::access::fence_space::local_space);

            int ae0 = 0, ae1 = 0;
            jm::joint_matrix_apply(sg, oa0, [&](float& x) { x *= alpha_slm[ae0++]; });
            jm::joint_matrix_apply(sg, oa1, [&](float& x) { x *= alpha_slm[ae1++]; });

            load_tile(v_f16);
            it.barrier(sycl::access::fence_space::local_space);

            MatA pa0, pa1;
            jm::joint_matrix_load(sg, pa0, p_mp, BK);
            jm::joint_matrix_load(sg, pa1, p_mp + 16, BK);
            MatBRow vb;
            jm::joint_matrix_load(sg, vb, kv_mp + d_base, KV_STRIDE);
            jm::joint_matrix_mad(sg, oa0, pa0, vb, oa0);
            jm::joint_matrix_load(sg, vb, kv_mp + 16 * KV_STRIDE + d_base, KV_STRIDE);
            jm::joint_matrix_mad(sg, oa0, pa1, vb, oa0);
            jm::joint_matrix_load(sg, vb, kv_mp + d_base + 16, KV_STRIDE);
            jm::joint_matrix_mad(sg, oa1, pa0, vb, oa1);
            jm::joint_matrix_load(sg, vb, kv_mp + 16 * KV_STRIDE + d_base + 16, KV_STRIDE);
            jm::joint_matrix_mad(sg, oa1, pa1, vb, oa1);
            it.barrier(sycl::access::fence_space::local_space);
        }

        if (sg_id == 0 && lane == 0) {
            inv_slm[0] = (se0 > 0.0f) ? (1.0f / se0) : 0.0f;
            inv_slm[1] = (se1 > 0.0f) ? (1.0f / se1) : 0.0f;
            inv_slm[2] = (se2 > 0.0f) ? (1.0f / se2) : 0.0f;
            inv_slm[3] = (se3 > 0.0f) ? (1.0f / se3) : 0.0f;
            inv_slm[4] = (se4 > 0.0f) ? (1.0f / se4) : 0.0f;
            inv_slm[5] = (se5 > 0.0f) ? (1.0f / se5) : 0.0f;
            inv_slm[6] = (se6 > 0.0f) ? (1.0f / se6) : 0.0f;
            inv_slm[7] = (se7 > 0.0f) ? (1.0f / se7) : 0.0f;
        }
        it.barrier(sycl::access::fence_space::local_space);

        int ie0 = 0, ie1 = 0;
        jm::joint_matrix_apply(sg, oa0, [&](float& x) { x *= inv_slm[ie0++]; });
        jm::joint_matrix_apply(sg, oa1, [&](float& x) { x *= inv_slm[ie1++]; });
        float* optr = out + (static_cast<size_t>(m) * n_heads + qh0) * HD + d_base;
        auto out_mp = sycl::address_space_cast<sycl::access::address_space::global_space,
                                               sycl::access::decorated::no>(optr);
        jm::joint_matrix_store(sg, oa0, out_mp, HD, jm::layout::row_major);
        jm::joint_matrix_store(sg, oa1, out_mp + 16, HD, jm::layout::row_major);
    }
};

// GQA-8 Shared-KV SLM Sparse Attention for HD=256 FP16 prefill (M >= 16, grf_size<128>, 0 B spill!)
// 1 WG per (m, kvh): 8 SGs (1 per Q-head) cooperatively load BK=16 selected K & V rows into 16 KB SLM ONCE,
// cutting global K/V DRAM traffic by 8x for P8192+ sparse prefill!
struct GqaSparseAttn256Gqa8Kernel {
    static constexpr int SG = 16;
    static constexpr int NSG = 8;
    static constexpr int HD = 256;
    static constexpr int BK = 16;
    static constexpr int N_PER_LANE = HD / SG; // 16

    const float* Q;
    const sycl::half* k_f16;
    const sycl::half* v_f16;
    const int32_t* top_blocks;
    float* out;
    int M, pos0, kpool, n_top_pool, n_heads, n_kv_heads;
    float scale;
    sycl::local_accessor<sycl::half, 1> k_slm; // BK * HD = 4096 halfs (8 KB)
    sycl::local_accessor<sycl::half, 1> v_slm; // BK * HD = 4096 halfs (8 KB)

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>
        };
    }

    void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const int wg_id = static_cast<int>(it.get_group(0));
        const int sg_id = static_cast<int>(sg.get_group_linear_id()); // 0..7 -> Q-head offset inside GQA group
        const int lane  = static_cast<int>(sg.get_local_linear_id());
        const int tid   = sg_id * SG + lane; // 0..127

        const int m   = wg_id / n_kv_heads;
        const int kvh = wg_id % n_kv_heads;
        const int qh  = kvh * NSG + sg_id;
        const int kv_dim = n_kv_heads * HD;

        const int p = pos0 + m;
        const int seq_len = p + 1;
        const int nv = seq_len / kpool;
        const int n_tail = seq_len % kpool;
        const bool use_sparse = (nv > n_top_pool);
        const int n_top_toks = n_top_pool * kpool;
        const int n_attend = use_sparse ? (n_top_toks + n_tail) : seq_len;
        const int32_t* tb = top_blocks + static_cast<size_t>(m) * n_top_pool;

        const float* qptr = Q + (static_cast<size_t>(m) * n_heads + qh) * HD;
        float q_reg[N_PER_LANE];
        float acc[N_PER_LANE];
        #pragma unroll
        for (int j = 0; j < N_PER_LANE; ++j) {
            q_reg[j] = qptr[lane + j * SG];
            acc[j] = 0.0f;
        }

        float max_s = -1e38f;
        float sum_e = 0.0f;

        for (int base = 0; base < n_attend; base += BK) {
            const int cnt = (base + BK <= n_attend) ? BK : (n_attend - base);
            // Cooperative coalesced half4 load of cnt K and V vectors (128 threads x 8 half4 = 4096 halfs!)
            for (int e = tid; e < cnt * (HD / 4); e += NSG * SG) {
                const int j = e / (HD / 4);
                const int d4 = (e % (HD / 4)) * 4;
                const int idx = base + j;
                int t;
                if (!use_sparse) {
                    t = idx;
                } else if (idx < n_top_toks) {
                    t = tb[idx / kpool] * kpool + (idx % kpool);
                } else {
                    t = nv * kpool + (idx - n_top_toks);
                }
                const size_t kv_off = static_cast<size_t>(t) * kv_dim + static_cast<size_t>(kvh) * HD + d4;
                *reinterpret_cast<sycl::half4*>(&k_slm[j * HD + d4]) = *reinterpret_cast<const sycl::half4*>(k_f16 + kv_off);
                *reinterpret_cast<sycl::half4*>(&v_slm[j * HD + d4]) = *reinterpret_cast<const sycl::half4*>(v_f16 + kv_off);
            }
            it.barrier(sycl::access::fence_space::local_space);

            for (int j = 0; j < cnt; ++j) {
                const sycl::half* kp = &k_slm[j * HD];
                float dot = 0.0f;
                #pragma unroll
                for (int r = 0; r < N_PER_LANE; ++r) {
                    dot += q_reg[r] * static_cast<float>(kp[lane + r * SG]);
                }
                const float score = sycl::reduce_over_group(sg, dot, sycl::plus<float>()) * scale;
                const float new_max = (score > max_s) ? score : max_s;
                const float alpha = (sum_e > 0.0f) ? sycl::exp(max_s - new_max) : 0.0f;
                const float beta  = sycl::exp(score - new_max);
                sum_e = sum_e * alpha + beta;
                max_s = new_max;

                const sycl::half* vp = &v_slm[j * HD];
                #pragma unroll
                for (int r = 0; r < N_PER_LANE; ++r) {
                    acc[r] = acc[r] * alpha + beta * static_cast<float>(vp[lane + r * SG]);
                }
            }
            it.barrier(sycl::access::fence_space::local_space);
        }

        const float inv = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
        float* optr = out + (static_cast<size_t>(m) * n_heads + qh) * HD;
        #pragma unroll
        for (int r = 0; r < N_PER_LANE; ++r) {
            optr[lane + r * SG] = acc[r] * inv;
        }
    }
};

// Direct Sparse QSA GQA Attention (HD=256 compile-time unrolled, 0 B spill / 0 B private!)
// Attends ONLY over the <= n_top_pool*kpool + n_tail selected positions (no O(n_kv) dense mask!).
// Wave-8I TREE = true (DDTree verify, M <= 8 -> generic kernel only): row m sits at logical position pos0 + depth(m);
// a key at logical position t >= pos0 is read from the physical slot of m's ancestor at depth t - pos0.
template <bool Q8_KV, bool TREE = false>
inline void launch_qsa_sparse_attn_256(
    sycl::queue& q,
    const float* Q,
    const sycl::half* k_f16, const sycl::half* v_f16,
    const int8_t* k_q8, const sycl::half* k_sc,
    const int8_t* v_q8, const sycl::half* v_sc,
    const int32_t* top_blocks, // [M, n_top_pool]
    float* out,
    int M, int pos0, int kpool, int n_top_pool,
    int n_heads, int n_kv_heads, float scale,
    [[maybe_unused]] DdTreePlan tree = DdTreePlan{}
) {
    if constexpr (TREE) {
        if (M != tree.n || M < 2 || M > kDdTreeRows) throw std::invalid_argument("launch_qsa_sparse_attn_256: tree rows");
    }
    if constexpr (!Q8_KV && !TREE) {
        if (M >= 16 && n_kv_heads > 0 && (n_heads == n_kv_heads * 8)) {
            static const bool use_xmx_sparse = []() {
                auto parse_flag = [](const char* s) {
                    if (!s || !*s) return 1;
                    char* end = nullptr;
                    long v = std::strtol(s, &end, 10);
                    return (end != s && v == 0) ? 0 : 1;
                };
                if (const char* e = std::getenv("B70_XMX_SPARSE_ATTN")) return parse_flag(e) != 0;
                if (const char* ep = std::getenv("B70_XMX_PREFILL")) return parse_flag(ep) != 0;
                return true;
            }();
            const size_t total_wg = static_cast<size_t>(M) * static_cast<size_t>(n_kv_heads);
            if (use_xmx_sparse) {
                using KType = GqaSparseAttn256Gqa8FastXmxKernel;
                prof_emit(q.submit([&](sycl::handler& h) {
                    sycl::local_accessor<sycl::half, 1> kv_slm(KType::BK * KType::KV_STRIDE, h);
                    sycl::local_accessor<float, 1> s_slm(KType::NSG * KType::GQA * KType::BK, h);
                    sycl::local_accessor<sycl::half, 1> p_slm(KType::GQA * KType::BK, h);
                    sycl::local_accessor<float, 1> alpha_slm(KType::GQA, h);
                    sycl::local_accessor<float, 1> inv_slm(KType::GQA, h);
                    h.parallel_for(
                        sycl::nd_range<1>(total_wg * KType::NSG * KType::SG, KType::NSG * KType::SG),
                        KType{Q, k_f16, v_f16, top_blocks, out, M, pos0, kpool, n_top_pool, n_heads, n_kv_heads, scale,
                              kv_slm, s_slm, p_slm, alpha_slm, inv_slm}
                    );
                }));
                return;
            }
            using KType = GqaSparseAttn256Gqa8Kernel;
            prof_emit(q.submit([&](sycl::handler& h) {
                sycl::local_accessor<sycl::half, 1> k_slm(KType::BK * KType::HD, h);
                sycl::local_accessor<sycl::half, 1> v_slm(KType::BK * KType::HD, h);
                h.parallel_for(
                    sycl::nd_range<1>(total_wg * KType::NSG * KType::SG, KType::NSG * KType::SG),
                    KType{Q, k_f16, v_f16, top_blocks, out, M, pos0, kpool, n_top_pool, n_heads, n_kv_heads, scale, k_slm, v_slm}
                );
            }));
            return;
        }
    }
    if constexpr (!Q8_KV && !TREE) {
        if (launch_qsa_sparse_attn_256_fast_if_applicable<false>(
                q, Q, k_f16, v_f16, nullptr, nullptr, nullptr, nullptr, top_blocks, out,
                M, pos0, kpool, n_top_pool, n_heads, n_kv_heads, scale)) {
            return;
        }
    }
    constexpr int SG = 16;
    constexpr int NSG = 16;
    constexpr int HD = 256;
    constexpr int N_PER_LANE = HD / SG; // 16
    const int kv_dim = n_kv_heads * HD;
    const int kv_blks = kv_dim / 32;
    const int hd_blks = HD / 32;
    const int gqa_ratio = n_heads / n_kv_heads;
    const int total_wg = M * n_heads;

    prof_emit(q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> smax(NSG, h);
        sycl::local_accessor<float, 1> ssum(NSG, h);
        sycl::local_accessor<float, 1> sscale(NSG, h);
        sycl::local_accessor<float, 1> sout(NSG * HD, h);

        h.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(total_wg) * NSG * SG, NSG * SG),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
                auto sg = it.get_sub_group();
                int wg_id = static_cast<int>(it.get_group(0));
                int sg_id = static_cast<int>(sg.get_group_linear_id());
                int lane  = static_cast<int>(sg.get_local_linear_id());
                int m = wg_id / n_heads;
                int qh = wg_id % n_heads;
                int kvh = qh / gqa_ratio;

                int row_off = m;
                [[maybe_unused]] uint32_t anc_m = 0u;
                if constexpr (TREE) {
                    row_off = ddt_depth(tree, m);
                    anc_m = ddt_anc(tree, m);
                }
                int p = pos0 + row_off;
                int seq_len = p + 1;
                int nv = seq_len / kpool;
                int n_tail = seq_len % kpool;
                bool use_sparse = (nv > n_top_pool);
                int n_top_toks = n_top_pool * kpool;
                int n_attend = use_sparse ? (n_top_toks + n_tail) : seq_len;
                const int32_t* tb = top_blocks + static_cast<size_t>(m) * n_top_pool;

                const float* qptr = Q + (static_cast<size_t>(m) * n_heads + qh) * HD;
                float q_reg[N_PER_LANE];
                float acc[N_PER_LANE];
                #pragma unroll
                for (int j = 0; j < N_PER_LANE; ++j) {
                    q_reg[j] = qptr[lane + j * SG];
                    acc[j] = 0.0f;
                }

                float max_s = -1e38f;
                float sum_e = 0.0f;

                for (int idx = sg_id; idx < n_attend; idx += NSG) {
                    int t;
                    if (!use_sparse) {
                        t = idx;
                    } else if (idx < n_top_toks) {
                        t = tb[idx / kpool] * kpool + (idx % kpool);
                    } else {
                        t = nv * kpool + (idx - n_top_toks);
                    }
                    size_t tg = static_cast<size_t>(t);
                    if constexpr (TREE) {
                        if (t >= pos0) tg = static_cast<size_t>(pos0 + ddt_anc_at_depth(anc_m, t - pos0));
                    }
                    size_t kv_off = tg * kv_dim + static_cast<size_t>(kvh) * HD;
                    float dot = 0.0f;
                    if constexpr (!Q8_KV) {
                        const sycl::half* kp = k_f16 + kv_off;
                        #pragma unroll
                        for (int j = 0; j < N_PER_LANE; ++j) dot += q_reg[j] * static_cast<float>(kp[lane + j * SG]);
                    } else {
                        const int8_t* kp = k_q8 + kv_off;
                        const sycl::half* ksp = k_sc + tg * kv_blks + static_cast<size_t>(kvh) * hd_blks;
                        #pragma unroll
                        for (int j = 0; j < N_PER_LANE; ++j) {
                            int d = lane + j * SG;
                            dot += q_reg[j] * (static_cast<float>(ksp[d >> 5]) * static_cast<float>(kp[d]));
                        }
                    }
                    float score = sycl::reduce_over_group(sg, dot, sycl::plus<float>()) * scale;

                    float new_max = (score > max_s) ? score : max_s;
                    float alpha = (sum_e > 0.0f) ? sycl::exp(max_s - new_max) : 0.0f;
                    float beta = sycl::exp(score - new_max);
                    sum_e = sum_e * alpha + beta;
                    max_s = new_max;

                    if constexpr (!Q8_KV) {
                        const sycl::half* vp = v_f16 + kv_off;
                        #pragma unroll
                        for (int j = 0; j < N_PER_LANE; ++j) acc[j] = acc[j] * alpha + beta * static_cast<float>(vp[lane + j * SG]);
                    } else {
                        const int8_t* vp = v_q8 + kv_off;
                        const sycl::half* vsp = v_sc + tg * kv_blks + static_cast<size_t>(kvh) * hd_blks;
                        #pragma unroll
                        for (int j = 0; j < N_PER_LANE; ++j) {
                            int d = lane + j * SG;
                            acc[j] = acc[j] * alpha + beta * (static_cast<float>(vsp[d >> 5]) * static_cast<float>(vp[d]));
                        }
                    }
                }

                if (lane == 0) { smax[sg_id] = max_s; ssum[sg_id] = sum_e; }
                #pragma unroll
                for (int j = 0; j < N_PER_LANE; ++j) sout[sg_id * HD + lane + j * SG] = acc[j];
                it.barrier(sycl::access::fence_space::local_space);

                if (sg_id == 0) {
                    float g_max = -1e38f;
                    for (int s = 0; s < NSG; ++s) if (ssum[s] > 0.0f && smax[s] > g_max) g_max = smax[s];
                    float g_sum = 0.0f;
                    for (int s = 0; s < NSG; ++s) {
                        float ws = (ssum[s] > 0.0f) ? sycl::exp(smax[s] - g_max) : 0.0f;
                        if (lane == 0) sscale[s] = ws;
                        g_sum += ssum[s] * ws;
                    }
                    sycl::group_barrier(sg);
                    float inv_sum = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
                    float* optr = out + (static_cast<size_t>(m) * n_heads + qh) * HD;
                    #pragma unroll
                    for (int j = 0; j < N_PER_LANE; ++j) {
                        int d = lane + j * SG;
                        float val = 0.0f;
                        for (int s = 0; s < NSG; ++s) val += sout[s * HD + d] * sscale[s];
                        optr[d] = val * inv_sum;
                    }
                }
            }
        );
    }));
}

// Wide-batch QSA KV Cache Write (slot s = d_slot[b] writes to s * slot_ctx + d_pos[b])
template <bool Q8_KV>
inline void launch_qsa_kv_write_wide(
    sycl::queue& q,
    const float* K, const float* V,
    sycl::half* k_f16, sycl::half* v_f16,
    int8_t* k_q8, sycl::half* k_sc,
    int8_t* v_q8, sycl::half* v_sc,
    int B, const int32_t* d_slot, const int32_t* d_pos, int slot_ctx,
    int n_kv_heads, int head_dim
) {
    if constexpr (!Q8_KV) {
        launch_kv_write_wide_f16(q, K, V, k_f16, v_f16, B, d_slot, d_pos, slot_ctx, n_kv_heads, head_dim);
    } else {
        launch_kv_write_wide_q8(q, K, V, k_q8, k_sc, v_q8, v_sc, B, d_slot, d_pos, slot_ctx, n_kv_heads, head_dim);
    }
}

// High-Occupancy GQA-8 / GQA-4 L1-Shared Wide-Batch Attention (HD=256, FP16 & Q8_0 KV, 0 SLM, 0 barriers, 0 B spill!)
template <bool Q8_KV, int NSG>
struct GqaFlashDecode256WideKernel {
    static constexpr int SG = 16;
    static constexpr int HD = 256;

    const float* Q;
    const sycl::half* k_f16;
    const sycl::half* v_f16;
    const int8_t* k_q8;
    const sycl::half* k_sc;
    const int8_t* v_q8;
    const sycl::half* v_sc;
    float* out;
    const int32_t* d_slot;
    const int32_t* d_pos;
    int slot_ctx, n_heads, n_kv_heads, gqa_ratio, n_h_groups;
    float scale;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>
        };
    }

    void operator()(sycl::nd_item<1> it) const {
        using f4  = sycl::vec<float, 4>;
        using h8  = sycl::vec<sycl::half, 8>;
        using i88 = sycl::vec<int8_t, 8>;

        auto sg = it.get_sub_group();
        const int wg_id = static_cast<int>(it.get_group(0));
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane  = static_cast<int>(sg.get_local_linear_id());

        const int b     = wg_id / n_h_groups;
        const int h_grp = wg_id % n_h_groups;
        const int qh    = h_grp * NSG + sg_id;
        const int kvh   = qh / gqa_ratio;

        const int seq_len = d_pos[b] + 1;
        const size_t base_pos = static_cast<size_t>(d_slot[b]) * static_cast<size_t>(slot_ctx);
        const int kv_dim  = n_kv_heads * HD;
        const int kv_blks = kv_dim >> 5;
        const int hd_blks = HD >> 5;

        const size_t head_idx = static_cast<size_t>(b) * static_cast<size_t>(n_heads) + static_cast<size_t>(qh);
        const int d0 = lane * 8;
        const int d1 = 128 + lane * 8;

        const float* qptr = Q + head_idx * HD;
        const f4 q0 = *reinterpret_cast<const f4*>(qptr + d0);
        const f4 q1 = *reinterpret_cast<const f4*>(qptr + d0 + 4);
        const f4 q2 = *reinterpret_cast<const f4*>(qptr + d1);
        const f4 q3 = *reinterpret_cast<const f4*>(qptr + d1 + 4);

        f4 a0(0.0f), a1(0.0f), a2(0.0f), a3(0.0f);
        float max_s = -1e38f;
        float sum_e = 0.0f;

        const int blk0 = lane >> 2;
        const int blk1 = 4 + (lane >> 2);

        for (int t = 0; t < seq_len; ++t) {
            const size_t tg = base_pos + static_cast<size_t>(t);
            const size_t kv_off = tg * static_cast<size_t>(kv_dim) + static_cast<size_t>(kvh) * HD;
            if constexpr (!Q8_KV) {
                const sycl::half* kp = k_f16 + kv_off;
                const h8 k0 = *reinterpret_cast<const h8*>(kp + d0);
                const h8 k1 = *reinterpret_cast<const h8*>(kp + d1);
                const float dot =
                    (q0[0] * static_cast<float>(k0[0]) + q0[1] * static_cast<float>(k0[1]) +
                     q0[2] * static_cast<float>(k0[2]) + q0[3] * static_cast<float>(k0[3])) +
                    (q1[0] * static_cast<float>(k0[4]) + q1[1] * static_cast<float>(k0[5]) +
                     q1[2] * static_cast<float>(k0[6]) + q1[3] * static_cast<float>(k0[7])) +
                    (q2[0] * static_cast<float>(k1[0]) + q2[1] * static_cast<float>(k1[1]) +
                     q2[2] * static_cast<float>(k1[2]) + q2[3] * static_cast<float>(k1[3])) +
                    (q3[0] * static_cast<float>(k1[4]) + q3[1] * static_cast<float>(k1[5]) +
                     q3[2] * static_cast<float>(k1[6]) + q3[3] * static_cast<float>(k1[7]));

                const sycl::half* vp = v_f16 + kv_off;
                const h8 v0 = *reinterpret_cast<const h8*>(vp + d0);
                const h8 v1 = *reinterpret_cast<const h8*>(vp + d1);

                const float score = sycl::reduce_over_group(sg, dot, sycl::plus<float>()) * scale;
                if (score > max_s) {
                    const float alpha = (sum_e > 0.0f) ? sycl::exp(max_s - score) : 0.0f;
                    sum_e = sum_e * alpha + 1.0f;
                    max_s = score;
                    a0[0] = a0[0] * alpha + static_cast<float>(v0[0]);
                    a0[1] = a0[1] * alpha + static_cast<float>(v0[1]);
                    a0[2] = a0[2] * alpha + static_cast<float>(v0[2]);
                    a0[3] = a0[3] * alpha + static_cast<float>(v0[3]);
                    a1[0] = a1[0] * alpha + static_cast<float>(v0[4]);
                    a1[1] = a1[1] * alpha + static_cast<float>(v0[5]);
                    a1[2] = a1[2] * alpha + static_cast<float>(v0[6]);
                    a1[3] = a1[3] * alpha + static_cast<float>(v0[7]);
                    a2[0] = a2[0] * alpha + static_cast<float>(v1[0]);
                    a2[1] = a2[1] * alpha + static_cast<float>(v1[1]);
                    a2[2] = a2[2] * alpha + static_cast<float>(v1[2]);
                    a2[3] = a2[3] * alpha + static_cast<float>(v1[3]);
                    a3[0] = a3[0] * alpha + static_cast<float>(v1[4]);
                    a3[1] = a3[1] * alpha + static_cast<float>(v1[5]);
                    a3[2] = a3[2] * alpha + static_cast<float>(v1[6]);
                    a3[3] = a3[3] * alpha + static_cast<float>(v1[7]);
                } else {
                    const float beta = sycl::exp(score - max_s);
                    sum_e += beta;
                    a0[0] += beta * static_cast<float>(v0[0]);
                    a0[1] += beta * static_cast<float>(v0[1]);
                    a0[2] += beta * static_cast<float>(v0[2]);
                    a0[3] += beta * static_cast<float>(v0[3]);
                    a1[0] += beta * static_cast<float>(v0[4]);
                    a1[1] += beta * static_cast<float>(v0[5]);
                    a1[2] += beta * static_cast<float>(v0[6]);
                    a1[3] += beta * static_cast<float>(v0[7]);
                    a2[0] += beta * static_cast<float>(v1[0]);
                    a2[1] += beta * static_cast<float>(v1[1]);
                    a2[2] += beta * static_cast<float>(v1[2]);
                    a2[3] += beta * static_cast<float>(v1[3]);
                    a3[0] += beta * static_cast<float>(v1[4]);
                    a3[1] += beta * static_cast<float>(v1[5]);
                    a3[2] += beta * static_cast<float>(v1[6]);
                    a3[3] += beta * static_cast<float>(v1[7]);
                }
            } else {
                const int8_t* kp = k_q8 + kv_off;
                const sycl::half* ksp = k_sc + tg * static_cast<size_t>(kv_blks) + static_cast<size_t>(kvh) * hd_blks;
                const float ks0 = static_cast<float>(ksp[blk0]);
                const float ks1 = static_cast<float>(ksp[blk1]);
                const i88 k0 = *reinterpret_cast<const i88*>(kp + d0);
                const i88 k1 = *reinterpret_cast<const i88*>(kp + d1);
                const float dot =
                    (q0[0] * (ks0 * static_cast<float>(k0[0])) + q0[1] * (ks0 * static_cast<float>(k0[1])) +
                     q0[2] * (ks0 * static_cast<float>(k0[2])) + q0[3] * (ks0 * static_cast<float>(k0[3]))) +
                    (q1[0] * (ks0 * static_cast<float>(k0[4])) + q1[1] * (ks0 * static_cast<float>(k0[5])) +
                     q1[2] * (ks0 * static_cast<float>(k0[6])) + q1[3] * (ks0 * static_cast<float>(k0[7]))) +
                    (q2[0] * (ks1 * static_cast<float>(k1[0])) + q2[1] * (ks1 * static_cast<float>(k1[1])) +
                     q2[2] * (ks1 * static_cast<float>(k1[2])) + q2[3] * (ks1 * static_cast<float>(k1[3]))) +
                    (q3[0] * (ks1 * static_cast<float>(k1[4])) + q3[1] * (ks1 * static_cast<float>(k1[5])) +
                     q3[2] * (ks1 * static_cast<float>(k1[6])) + q3[3] * (ks1 * static_cast<float>(k1[7])));

                const int8_t* vp = v_q8 + kv_off;
                const sycl::half* vsp = v_sc + tg * static_cast<size_t>(kv_blks) + static_cast<size_t>(kvh) * hd_blks;
                const float vs0 = static_cast<float>(vsp[blk0]);
                const float vs1 = static_cast<float>(vsp[blk1]);
                const i88 v0 = *reinterpret_cast<const i88*>(vp + d0);
                const i88 v1 = *reinterpret_cast<const i88*>(vp + d1);

                const float score = sycl::reduce_over_group(sg, dot, sycl::plus<float>()) * scale;
                if (score > max_s) {
                    const float alpha = (sum_e > 0.0f) ? sycl::exp(max_s - score) : 0.0f;
                    sum_e = sum_e * alpha + 1.0f;
                    max_s = score;
                    a0[0] = a0[0] * alpha + (vs0 * static_cast<float>(v0[0]));
                    a0[1] = a0[1] * alpha + (vs0 * static_cast<float>(v0[1]));
                    a0[2] = a0[2] * alpha + (vs0 * static_cast<float>(v0[2]));
                    a0[3] = a0[3] * alpha + (vs0 * static_cast<float>(v0[3]));
                    a1[0] = a1[0] * alpha + (vs0 * static_cast<float>(v0[4]));
                    a1[1] = a1[1] * alpha + (vs0 * static_cast<float>(v0[5]));
                    a1[2] = a1[2] * alpha + (vs0 * static_cast<float>(v0[6]));
                    a1[3] = a1[3] * alpha + (vs0 * static_cast<float>(v0[7]));
                    a2[0] = a2[0] * alpha + (vs1 * static_cast<float>(v1[0]));
                    a2[1] = a2[1] * alpha + (vs1 * static_cast<float>(v1[1]));
                    a2[2] = a2[2] * alpha + (vs1 * static_cast<float>(v1[2]));
                    a2[3] = a2[3] * alpha + (vs1 * static_cast<float>(v1[3]));
                    a3[0] = a3[0] * alpha + (vs1 * static_cast<float>(v1[4]));
                    a3[1] = a3[1] * alpha + (vs1 * static_cast<float>(v1[5]));
                    a3[2] = a3[2] * alpha + (vs1 * static_cast<float>(v1[6]));
                    a3[3] = a3[3] * alpha + (vs1 * static_cast<float>(v1[7]));
                } else {
                    const float beta = sycl::exp(score - max_s);
                    sum_e += beta;
                    a0[0] += beta * (vs0 * static_cast<float>(v0[0]));
                    a0[1] += beta * (vs0 * static_cast<float>(v0[1]));
                    a0[2] += beta * (vs0 * static_cast<float>(v0[2]));
                    a0[3] += beta * (vs0 * static_cast<float>(v0[3]));
                    a1[0] += beta * (vs0 * static_cast<float>(v0[4]));
                    a1[1] += beta * (vs0 * static_cast<float>(v0[5]));
                    a1[2] += beta * (vs0 * static_cast<float>(v0[6]));
                    a1[3] += beta * (vs0 * static_cast<float>(v0[7]));
                    a2[0] += beta * (vs1 * static_cast<float>(v1[0]));
                    a2[1] += beta * (vs1 * static_cast<float>(v1[1]));
                    a2[2] += beta * (vs1 * static_cast<float>(v1[2]));
                    a2[3] += beta * (vs1 * static_cast<float>(v1[3]));
                    a3[0] += beta * (vs1 * static_cast<float>(v1[4]));
                    a3[1] += beta * (vs1 * static_cast<float>(v1[5]));
                    a3[2] += beta * (vs1 * static_cast<float>(v1[6]));
                    a3[3] += beta * (vs1 * static_cast<float>(v1[7]));
                }
            }
        }

        const float inv = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
        float* optr = out + head_idx * HD;
        *reinterpret_cast<f4*>(optr + d0)     = a0 * inv;
        *reinterpret_cast<f4*>(optr + d0 + 4) = a1 * inv;
        *reinterpret_cast<f4*>(optr + d1)     = a2 * inv;
        *reinterpret_cast<f4*>(optr + d1 + 4) = a3 * inv;
    }
};

// Wide-batch QSA Dense GQA Attention (HD=256 compile-time unrolled, 0 B spill / 0 B private!)
// Exact match to launch_gqa_attn_impl<Q8_KV> for head_dim == 256 (NSG=16, SG=16) with slot_ctx <= 2051.
template <bool Q8_KV>
inline void launch_qsa_attn_wide(
    sycl::queue& q,
    const float* Q,
    const sycl::half* k_f16, const sycl::half* v_f16,
    const int8_t* k_q8, const sycl::half* k_sc,
    const int8_t* v_q8, const sycl::half* v_sc,
    float* out,
    int B, const int32_t* d_slot, const int32_t* d_pos, int slot_ctx,
    int n_heads, int n_kv_heads, float scale
) {
    static const bool use_fd_wide = env_flag("B70_FLASH_DECODE_WIDE", true);
    if (use_fd_wide && (n_heads % n_kv_heads) == 0) {
        const int gqa_ratio = n_heads / n_kv_heads;
        if ((gqa_ratio % 8) == 0 && B * (n_heads / 8) >= 80) {
            using WideK = GqaFlashDecode256WideKernel<Q8_KV, 8>;
            const int n_h_groups = n_heads / 8;
            const size_t total_wgs = static_cast<size_t>(B) * static_cast<size_t>(n_h_groups);
            constexpr size_t WG_SZ = 8u * 16u;
            prof_emit(q.parallel_for(
                sycl::nd_range<1>(total_wgs * WG_SZ, WG_SZ),
                WideK{Q, k_f16, v_f16, k_q8, k_sc, v_q8, v_sc, out,
                      d_slot, d_pos, slot_ctx, n_heads, n_kv_heads, gqa_ratio, n_h_groups, scale}
            ));
            return;
        }
        if ((gqa_ratio % 4) == 0 && B * (n_heads / 4) >= 40) {
            using WideK = GqaFlashDecode256WideKernel<Q8_KV, 4>;
            const int n_h_groups = n_heads / 4;
            const size_t total_wgs = static_cast<size_t>(B) * static_cast<size_t>(n_h_groups);
            constexpr size_t WG_SZ = 4u * 16u;
            prof_emit(q.parallel_for(
                sycl::nd_range<1>(total_wgs * WG_SZ, WG_SZ),
                WideK{Q, k_f16, v_f16, k_q8, k_sc, v_q8, v_sc, out,
                      d_slot, d_pos, slot_ctx, n_heads, n_kv_heads, gqa_ratio, n_h_groups, scale}
            ));
            return;
        }
    }
    constexpr int SG = 16;
    constexpr int NSG = 16;
    constexpr int HD = 256;
    constexpr int N_PER_LANE = HD / SG; // 16
    const int kv_dim = n_kv_heads * HD;
    const int kv_blks = kv_dim / 32;
    const int hd_blks = HD / 32;
    const int gqa_ratio = n_heads / n_kv_heads;
    const int total_wg = B * n_heads;

    prof_emit(q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> smax(NSG, h);
        sycl::local_accessor<float, 1> ssum(NSG, h);
        sycl::local_accessor<float, 1> sscale(NSG, h);
        sycl::local_accessor<float, 1> sout(NSG * HD, h);

        h.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(total_wg) * NSG * SG, NSG * SG),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
                auto sg = it.get_sub_group();
                int wg_id = static_cast<int>(it.get_group(0));
                int sg_id = static_cast<int>(sg.get_group_linear_id());
                int lane  = static_cast<int>(sg.get_local_linear_id());
                int b = wg_id / n_heads;
                int qh = wg_id % n_heads;
                int kvh = qh / gqa_ratio;

                int seq_len = d_pos[b] + 1;
                size_t base_pos = static_cast<size_t>(d_slot[b]) * static_cast<size_t>(slot_ctx);

                const float* qptr = Q + (static_cast<size_t>(b) * n_heads + qh) * HD;
                float q_reg[N_PER_LANE];
                float acc[N_PER_LANE];
                #pragma unroll
                for (int j = 0; j < N_PER_LANE; ++j) {
                    q_reg[j] = qptr[lane + j * SG];
                    acc[j] = 0.0f;
                }

                float max_s = -1e38f;
                float sum_e = 0.0f;

                for (int t = sg_id; t < seq_len; t += NSG) {
                    size_t tg = base_pos + static_cast<size_t>(t);
                    size_t kv_off = tg * kv_dim + static_cast<size_t>(kvh) * HD;
                    float dot = 0.0f;
                    if constexpr (!Q8_KV) {
                        const sycl::half* kp = k_f16 + kv_off;
                        #pragma unroll
                        for (int j = 0; j < N_PER_LANE; ++j) dot += q_reg[j] * static_cast<float>(kp[lane + j * SG]);
                    } else {
                        const int8_t* kp = k_q8 + kv_off;
                        const sycl::half* ksp = k_sc + tg * kv_blks + static_cast<size_t>(kvh) * hd_blks;
                        #pragma unroll
                        for (int j = 0; j < N_PER_LANE; ++j) {
                            int d = lane + j * SG;
                            dot += q_reg[j] * (static_cast<float>(ksp[d >> 5]) * static_cast<float>(kp[d]));
                        }
                    }
                    float score = sycl::reduce_over_group(sg, dot, sycl::plus<float>()) * scale;

                    float new_max = (score > max_s) ? score : max_s;
                    float alpha = (sum_e > 0.0f) ? sycl::exp(max_s - new_max) : 0.0f;
                    float beta = sycl::exp(score - new_max);
                    sum_e = sum_e * alpha + beta;
                    max_s = new_max;

                    if constexpr (!Q8_KV) {
                        const sycl::half* vp = v_f16 + kv_off;
                        #pragma unroll
                        for (int j = 0; j < N_PER_LANE; ++j) acc[j] = acc[j] * alpha + beta * static_cast<float>(vp[lane + j * SG]);
                    } else {
                        const int8_t* vp = v_q8 + kv_off;
                        const sycl::half* vsp = v_sc + tg * kv_blks + static_cast<size_t>(kvh) * hd_blks;
                        #pragma unroll
                        for (int j = 0; j < N_PER_LANE; ++j) {
                            int d = lane + j * SG;
                            acc[j] = acc[j] * alpha + beta * (static_cast<float>(vsp[d >> 5]) * static_cast<float>(vp[d]));
                        }
                    }
                }

                if (lane == 0) { smax[sg_id] = max_s; ssum[sg_id] = sum_e; }
                #pragma unroll
                for (int j = 0; j < N_PER_LANE; ++j) sout[sg_id * HD + lane + j * SG] = acc[j];
                it.barrier(sycl::access::fence_space::local_space);

                if (sg_id == 0) {
                    float g_max = -1e38f;
                    for (int s = 0; s < NSG; ++s) if (ssum[s] > 0.0f && smax[s] > g_max) g_max = smax[s];
                    float g_sum = 0.0f;
                    for (int s = 0; s < NSG; ++s) {
                        float ws = (ssum[s] > 0.0f) ? sycl::exp(smax[s] - g_max) : 0.0f;
                        if (lane == 0) sscale[s] = ws;
                        g_sum += ssum[s] * ws;
                    }
                    sycl::group_barrier(sg);
                    float inv_sum = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
                    float* optr = out + (static_cast<size_t>(b) * n_heads + qh) * HD;
                    #pragma unroll
                    for (int j = 0; j < N_PER_LANE; ++j) {
                        int d = lane + j * SG;
                        float val = 0.0f;
                        for (int s = 0; s < NSG; ++s) val += sout[s * HD + d] * sscale[s];
                        optr[d] = val * inv_sum;
                    }
                }
            }
        );
    }));
}

// MTP input prep: eh_cat[m*hc + s] = [rmsnorm(tok_embd[m], enorm), rmsnorm(h[m, s], hnorm[s])]
inline void launch_mtp_eh_concat(
    sycl::queue& q,
    const float* tok_embd, // [M, E]
    const float* h_in,     // [M, hc, E]
    const float* enorm,    // [E]
    const float* hnorm,    // [hc, E]
    float* eh_cat,         // [M * hc, 2 * E]
    int M, int hc, int E, float eps
) {
    constexpr int WG = 256;
    const int n_groups = M * hc;
    prof_emit(q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> se(WG, h);
        sycl::local_accessor<float, 1> sh(WG, h);
        h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(n_groups) * WG, WG), [=](sycl::nd_item<1> it) {
            int ms  = static_cast<int>(it.get_group(0));
            int tid = static_cast<int>(it.get_local_id(0));
            int m   = ms / hc;
            int s   = ms % hc;
            const float* ep = tok_embd + static_cast<size_t>(m)  * E;
            const float* hp = h_in     + static_cast<size_t>(ms) * E;
            const float* wn = hnorm    + static_cast<size_t>(s)  * E;
            float* out_row  = eh_cat   + static_cast<size_t>(ms) * (2 * E);

            float ae = 0.0f, ah = 0.0f;
            for (int i = tid; i < E; i += WG) {
                float ev = ep[i], hv = hp[i];
                ae += ev * ev;
                ah += hv * hv;
            }
            se[tid] = ae;
            sh[tid] = ah;
            it.barrier(sycl::access::fence_space::local_space);
            for (int st = WG / 2; st > 0; st >>= 1) {
                if (tid < st) { se[tid] += se[tid + st]; sh[tid] += sh[tid + st]; }
                it.barrier(sycl::access::fence_space::local_space);
            }
            float inv_e = sycl::rsqrt(se[0] / static_cast<float>(E) + eps);
            float inv_h = sycl::rsqrt(sh[0] / static_cast<float>(E) + eps);
            for (int i = tid; i < E; i += WG) {
                out_row[i]     = ep[i] * inv_e * enorm[i];
                out_row[E + i] = hp[i] * inv_h * wn[i];
            }
        });
    }));
}

// Split MTP input norm for separate fc_embedding [E, E] and fc_hidden [E, E]:
//   emb_out[m]     = rmsnorm(tok_embd[m], enorm)     (M rows)
//   h_out[m*hc+s]  = rmsnorm(h_in[m*hc+s], hnorm[s]) (M*hc rows)
inline void launch_mtp_eh_norm_split(
    sycl::queue& q,
    const float* tok_embd,
    const float* h_in,
    const float* enorm,
    const float* hnorm,
    float* emb_out,
    float* h_out,
    int M, int hc, int E, float eps
) {
    constexpr int WG = 256;
    const int n_groups = M * (hc + 1); // groups 0..M-1: emb, groups M..M*(hc+1)-1: h
    prof_emit(q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> ss(WG, h);
        h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(n_groups) * WG, WG), [=](sycl::nd_item<1> it) {
            const int g   = static_cast<int>(it.get_group(0));
            const int tid = static_cast<int>(it.get_local_id(0));
            const float* src = nullptr;
            const float* w   = nullptr;
            float* dst       = nullptr;
            if (g < M) {
                src = tok_embd + static_cast<size_t>(g) * E;
                w   = enorm;
                dst = emb_out + static_cast<size_t>(g) * E;
            } else {
                const int ms = g - M;
                const int s  = ms % hc;
                src = h_in  + static_cast<size_t>(ms) * E;
                w   = hnorm + static_cast<size_t>(s)  * E;
                dst = h_out + static_cast<size_t>(ms) * E;
            }
            float acc = 0.0f;
            for (int i = tid; i < E; i += WG) {
                float v = src[i];
                acc += v * v;
            }
            ss[tid] = acc;
            it.barrier(sycl::access::fence_space::local_space);
            for (int st = WG / 2; st > 0; st >>= 1) {
                if (tid < st) ss[tid] += ss[tid + st];
                it.barrier(sycl::access::fence_space::local_space);
            }
            const float inv = sycl::rsqrt(ss[0] / static_cast<float>(E) + eps);
            for (int i = tid; i < E; i += WG) dst[i] = src[i] * inv * w[i];
        });
    }));
}

// Broadcast-add emb_proj[m, i] into res_hc[(m*hc + s)*E + i] for all streams s in [0, hc)
inline void launch_mtp_add_emb_broadcast(
    sycl::queue& q,
    const float* emb_proj, // [M, E]
    float* res_hc,         // [M * hc, E]
    int M, int hc, int E
) {
    const size_t total = static_cast<size_t>(M) * static_cast<size_t>(hc) * static_cast<size_t>(E);
    const int wg = 256;
    const size_t glob = ((total + wg - 1) / wg) * wg;
    prof_emit(q.parallel_for(sycl::nd_range<1>(glob, wg), [=](sycl::nd_item<1> it) {
        const size_t idx = it.get_global_id(0);
        if (idx >= total) return;
        const size_t i = idx % static_cast<size_t>(E);
        const size_t m = idx / static_cast<size_t>(hc * E);
        res_hc[idx] += emb_proj[m * static_cast<size_t>(E) + i];
    }));
}

// Vocab-sharded batched deterministic argmax: returns global vocab ID + max logit value per row.
// When tmp_vals/tmp_ids (>= B * 128) are provided and local_vocab >= 4096, runs a deterministic
// 2-stage 128-WG parallel argmax (~450+ GB/s vs 3.1 GB/s 1-WG scan), breaking ties by lower index.
constexpr int B70_ARGMAX_PARTS = 128;

inline void launch_argmax_val_batched(
    sycl::queue& q, const float* logits, int B, int local_vocab, int vocab_offset,
    int32_t* out_ids, float* out_vals,
    float* tmp_vals = nullptr, int32_t* tmp_ids = nullptr,
    const int32_t* id_map = nullptr
) {
    constexpr int SG = 16;
    if (local_vocab <= 0) throw std::invalid_argument("argmax requires a nonempty vocabulary shard");
    const int base_off = id_map ? 0 : vocab_offset;
    if (tmp_vals != nullptr && tmp_ids != nullptr && local_vocab >= 4096) {
        constexpr int PARTS = B70_ARGMAX_PARTS;
        constexpr int NSG1 = 16;
        constexpr int WG1 = NSG1 * SG;
        const int chunk = (local_vocab + PARTS - 1) / PARTS;

        // Stage 1: B * 128 WGs scan contiguous chunks in parallel (1 barrier/WG)
        prof_emit(q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> smax(NSG1, h);
            sycl::local_accessor<int32_t, 1> sidx(NSG1, h);
            h.parallel_for(
                sycl::nd_range<1>(static_cast<size_t>(B) * PARTS * WG1, WG1),
                [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
                    auto sg = it.get_sub_group();
                    int wg_id = static_cast<int>(it.get_group(0));
                    int b     = wg_id / PARTS;
                    int part  = wg_id % PARTS;
                    int sg_id = static_cast<int>(sg.get_group_linear_id());
                    int lane  = static_cast<int>(sg.get_local_linear_id());
                    int tid   = sg_id * SG + lane;

                    int start = part * chunk;
                    int end   = start + chunk;
                    if (end > local_vocab) end = local_vocab;

                    const float* lb = logits + static_cast<size_t>(b) * local_vocab;
                    float best_v = -std::numeric_limits<float>::infinity();
                    int32_t best_i = 0x7FFFFFFF;
                    for (int i = start + tid; i < end; i += WG1) {
                        float v = lb[i];
                        int32_t gi = base_off + i;
                        if (v > best_v || (v == best_v && gi < best_i)) {
                            best_v = v;
                            best_i = gi;
                        }
                    }

                    float sg_max = sycl::reduce_over_group(sg, best_v, sycl::maximum<float>());
                    int32_t cand = (best_v == sg_max) ? best_i : 0x7FFFFFFF;
                    int32_t sg_i = sycl::reduce_over_group(sg, cand, sycl::minimum<int32_t>());
                    if (lane == 0) { smax[sg_id] = sg_max; sidx[sg_id] = sg_i; }
                    it.barrier(sycl::access::fence_space::local_space);

                    if (sg_id == 0) {
                        float v = smax[lane];
                        int32_t idx = sidx[lane];
                        float wg_max = sycl::reduce_over_group(sg, v, sycl::maximum<float>());
                        int32_t wc = (v == wg_max) ? idx : 0x7FFFFFFF;
                        int32_t wg_i = sycl::reduce_over_group(sg, wc, sycl::minimum<int32_t>());
                        if (lane == 0) {
                            tmp_vals[static_cast<size_t>(b) * PARTS + part] = wg_max;
                            tmp_ids[static_cast<size_t>(b) * PARTS + part]  = wg_i;
                        }
                    }
                }
            );
        }));

        // Stage 2: B WGs x 128 threads reduce the 128 partial (val, idx) pairs (1 barrier/WG)
        constexpr int NSG2 = PARTS / SG; // 8
        prof_emit(q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> smax(NSG2, h);
            sycl::local_accessor<int32_t, 1> sidx(NSG2, h);
            h.parallel_for(
                sycl::nd_range<1>(static_cast<size_t>(B) * PARTS, PARTS),
                [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
                    auto sg = it.get_sub_group();
                    int b     = static_cast<int>(it.get_group(0));
                    int sg_id = static_cast<int>(sg.get_group_linear_id());
                    int lane  = static_cast<int>(sg.get_local_linear_id());
                    int tid   = sg_id * SG + lane;

                    float v = tmp_vals[static_cast<size_t>(b) * PARTS + tid];
                    int32_t idx = tmp_ids[static_cast<size_t>(b) * PARTS + tid];
                    float sg_max = sycl::reduce_over_group(sg, v, sycl::maximum<float>());
                    int32_t cand = (v == sg_max) ? idx : 0x7FFFFFFF;
                    int32_t sg_i = sycl::reduce_over_group(sg, cand, sycl::minimum<int32_t>());
                    if (lane == 0) { smax[sg_id] = sg_max; sidx[sg_id] = sg_i; }
                    it.barrier(sycl::access::fence_space::local_space);

                    if (sg_id == 0) {
                        float sv = (lane < NSG2) ? smax[lane] : -std::numeric_limits<float>::infinity();
                        int32_t si = (lane < NSG2) ? sidx[lane] : 0x7FFFFFFF;
                        float g_max = sycl::reduce_over_group(sg, sv, sycl::maximum<float>());
                        int32_t gc = (sv == g_max) ? si : 0x7FFFFFFF;
                        int32_t g_i = sycl::reduce_over_group(sg, gc, sycl::minimum<int32_t>());
                        if (lane == 0) {
                            if (id_map) {
                                const int32_t li = (g_i >= 0 && g_i < local_vocab) ? g_i : 0;
                                out_ids[b] = id_map[li];
                            } else {
                                out_ids[b] = (g_i == 0x7FFFFFFF) ? vocab_offset : g_i;
                            }
                            out_vals[b] = g_max;
                        }
                    }
                }
            );
        }));
        return;
    }

    constexpr int NSG = 16;
    constexpr int WG = NSG * SG;
    prof_emit(q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> smax(NSG, h);
        sycl::local_accessor<int32_t, 1> sidx(NSG, h);
        h.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(B) * WG, WG),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
                auto sg = it.get_sub_group();
                int b     = static_cast<int>(it.get_group(0));
                int sg_id = static_cast<int>(sg.get_group_linear_id());
                int lane  = static_cast<int>(sg.get_local_linear_id());
                int tid   = sg_id * SG + lane;
                const float* lb = logits + static_cast<size_t>(b) * local_vocab;
                float best_v = -std::numeric_limits<float>::infinity();
                int32_t best_i = 0x7FFFFFFF;
                for (int i = tid; i < local_vocab; i += WG) {
                    float v = lb[i];
                    int32_t gi = base_off + i;
                    if (v > best_v || (v == best_v && gi < best_i)) { best_v = v; best_i = gi; }
                }
                float sg_max = sycl::reduce_over_group(sg, best_v, sycl::maximum<float>());
                int32_t cand = (best_v == sg_max) ? best_i : 0x7FFFFFFF;
                int32_t sg_i = sycl::reduce_over_group(sg, cand, sycl::minimum<int32_t>());
                if (lane == 0) { smax[sg_id] = sg_max; sidx[sg_id] = sg_i; }
                it.barrier(sycl::access::fence_space::local_space);
                if (sg_id == 0) {
                    float v = smax[lane];
                    int32_t idx = sidx[lane];
                    float g_max = sycl::reduce_over_group(sg, v, sycl::maximum<float>());
                    int32_t gc = (v == g_max) ? idx : 0x7FFFFFFF;
                    int32_t g_i = sycl::reduce_over_group(sg, gc, sycl::minimum<int32_t>());
                    if (lane == 0) {
                        if (id_map) {
                            const int32_t li = (g_i >= 0 && g_i < local_vocab) ? g_i : 0;
                            out_ids[b] = id_map[li];
                        } else {
                            out_ids[b] = (g_i == 0x7FFFFFFF) ? vocab_offset : g_i;
                        }
                        out_vals[b] = g_max;
                    }
                }
            }
        );
    }));
}

// Rescale a partial softmax sum. Equal infinite maxima also have unit weight.
inline float argmax_rescale_sum(float sum, float from_max, float to_max) {
    if (sum == 0.0f || from_max == to_max) return sum;
    return sum * sycl::exp(from_max - to_max);
}

// Exact deterministic 2-stage 128-WG online Milakov-Gimelshein (argmax_id, max_logit, sum_exp) kernel!
// Computes sum_i exp(logit_i - max_logit) in a single pass (~2-3 us on 80K shortlist, 0 B spill)
// so exact softmax confidence p_max = 1 / sum_exp (or TP-combined global p_max) costs ~0.000 ms!
inline void launch_argmax_prob_batched(
    sycl::queue& q, const float* logits, int B, int local_vocab, int vocab_offset,
    int32_t* out_ids, float* out_vals, float* out_sums,
    float* tmp_vals = nullptr, int32_t* tmp_ids = nullptr, float* tmp_sums = nullptr,
    const int32_t* id_map = nullptr
) {
    constexpr int SG = 16;
    if (local_vocab <= 0) throw std::invalid_argument("argmax requires a nonempty vocabulary shard");
    const int base_off = id_map ? 0 : vocab_offset;
    if (tmp_vals != nullptr && tmp_ids != nullptr && tmp_sums != nullptr && local_vocab >= 4096) {
        constexpr int PARTS = B70_ARGMAX_PARTS;
        constexpr int NSG1 = 16;
        constexpr int WG1 = NSG1 * SG;
        const int chunk = (local_vocab + PARTS - 1) / PARTS;

        // Stage 1: B * 128 WGs compute exact partial (max, argmax_id, sum_exp) in parallel
        prof_emit(q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> smax(NSG1, h);
            sycl::local_accessor<int32_t, 1> sidx(NSG1, h);
            sycl::local_accessor<float, 1> ssum(NSG1, h);
            h.parallel_for(
                sycl::nd_range<1>(static_cast<size_t>(B) * PARTS * WG1, WG1),
                [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
                    auto sg = it.get_sub_group();
                    int wg_id = static_cast<int>(it.get_group(0));
                    int b     = wg_id / PARTS;
                    int part  = wg_id % PARTS;
                    int sg_id = static_cast<int>(sg.get_group_linear_id());
                    int lane  = static_cast<int>(sg.get_local_linear_id());
                    int tid   = sg_id * SG + lane;

                    int start = part * chunk;
                    int end   = start + chunk;
                    if (end > local_vocab) end = local_vocab;

                    const float* lb = logits + static_cast<size_t>(b) * local_vocab;
                    float best_v = -std::numeric_limits<float>::infinity();
                    int32_t best_i = 0x7FFFFFFF;
                    float sum_e = 0.0f;
                    for (int i = start + tid; i < end; i += WG1) {
                        const float v = lb[i];
                        if (sycl::isnan(v)) continue;
                        const int32_t gi = base_off + i;
                        if (sum_e == 0.0f) {
                            best_v = v;
                            best_i = gi;
                            sum_e  = 1.0f;
                        } else if (v > best_v) {
                            sum_e  = sum_e * sycl::exp(best_v - v) + 1.0f;
                            best_v = v;
                            best_i = gi;
                        } else {
                            if (v == best_v && gi < best_i) best_i = gi;
                            sum_e += (v == best_v) ? 1.0f : sycl::exp(v - best_v);
                        }
                    }

                    const float sg_max = sycl::reduce_over_group(sg, best_v, sycl::maximum<float>());
                    const int32_t cand = (sum_e > 0.0f && best_v == sg_max) ? best_i : 0x7FFFFFFF;
                    const int32_t sg_i = sycl::reduce_over_group(sg, cand, sycl::minimum<int32_t>());
                    const float lane_se = argmax_rescale_sum(sum_e, best_v, sg_max);
                    const float sg_se   = sycl::reduce_over_group(sg, lane_se, sycl::plus<float>());
                    if (lane == 0) { smax[sg_id] = sg_max; sidx[sg_id] = sg_i; ssum[sg_id] = sg_se; }
                    it.barrier(sycl::access::fence_space::local_space);

                    if (sg_id == 0) {
                        const float v     = smax[lane];
                        const int32_t idx = sidx[lane];
                        const float se    = ssum[lane];
                        const float wg_max = sycl::reduce_over_group(sg, v, sycl::maximum<float>());
                        const int32_t wc   = (se > 0.0f && v == wg_max) ? idx : 0x7FFFFFFF;
                        const int32_t wg_i = sycl::reduce_over_group(sg, wc, sycl::minimum<int32_t>());
                        const float wse    = argmax_rescale_sum(se, v, wg_max);
                        const float wg_se  = sycl::reduce_over_group(sg, wse, sycl::plus<float>());
                        if (lane == 0) {
                            tmp_vals[static_cast<size_t>(b) * PARTS + part] = wg_max;
                            tmp_ids[static_cast<size_t>(b) * PARTS + part]  = wg_i;
                            tmp_sums[static_cast<size_t>(b) * PARTS + part] = wg_se;
                        }
                    }
                }
            );
        }));

        // Stage 2: B WGs x 128 threads merge the 128 partial (val, idx, sum_exp) triples
        constexpr int NSG2 = PARTS / SG; // 8
        prof_emit(q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> smax(NSG2, h);
            sycl::local_accessor<int32_t, 1> sidx(NSG2, h);
            sycl::local_accessor<float, 1> ssum(NSG2, h);
            h.parallel_for(
                sycl::nd_range<1>(static_cast<size_t>(B) * PARTS, PARTS),
                [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
                    auto sg = it.get_sub_group();
                    int b     = static_cast<int>(it.get_group(0));
                    int sg_id = static_cast<int>(sg.get_group_linear_id());
                    int lane  = static_cast<int>(sg.get_local_linear_id());
                    int tid   = sg_id * SG + lane;

                    const float v     = tmp_vals[static_cast<size_t>(b) * PARTS + tid];
                    const int32_t idx = tmp_ids[static_cast<size_t>(b) * PARTS + tid];
                    const float se    = tmp_sums[static_cast<size_t>(b) * PARTS + tid];
                    const float sg_max  = sycl::reduce_over_group(sg, v, sycl::maximum<float>());
                    const int32_t cand  = (se > 0.0f && v == sg_max) ? idx : 0x7FFFFFFF;
                    const int32_t sg_i  = sycl::reduce_over_group(sg, cand, sycl::minimum<int32_t>());
                    const float lane_se = argmax_rescale_sum(se, v, sg_max);
                    const float sg_se   = sycl::reduce_over_group(sg, lane_se, sycl::plus<float>());
                    if (lane == 0) { smax[sg_id] = sg_max; sidx[sg_id] = sg_i; ssum[sg_id] = sg_se; }
                    it.barrier(sycl::access::fence_space::local_space);

                    if (sg_id == 0) {
                        const float sv    = (lane < NSG2) ? smax[lane] : -std::numeric_limits<float>::infinity();
                        const int32_t si  = (lane < NSG2) ? sidx[lane] : 0x7FFFFFFF;
                        const float sse   = (lane < NSG2) ? ssum[lane] : 0.0f;
                        const float g_max = sycl::reduce_over_group(sg, sv, sycl::maximum<float>());
                        const int32_t gc  = (sse > 0.0f && sv == g_max) ? si : 0x7FFFFFFF;
                        const int32_t g_i = sycl::reduce_over_group(sg, gc, sycl::minimum<int32_t>());
                        const float gse   = argmax_rescale_sum(sse, sv, g_max);
                        const float g_se  = sycl::reduce_over_group(sg, gse, sycl::plus<float>());
                        if (lane == 0) {
                            if (id_map) {
                                const int32_t li = (g_i >= 0 && g_i < local_vocab) ? g_i : 0;
                                out_ids[b] = id_map[li];
                            } else {
                                out_ids[b] = (g_i == 0x7FFFFFFF) ? vocab_offset : g_i;
                            }
                            out_vals[b] = g_max;
                            out_sums[b] = g_se;
                        }
                    }
                }
            );
        }));
        return;
    }

    constexpr int NSG = 16;
    constexpr int WG = NSG * SG;
    prof_emit(q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> smax(NSG, h);
        sycl::local_accessor<int32_t, 1> sidx(NSG, h);
        sycl::local_accessor<float, 1> ssum(NSG, h);
        h.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(B) * WG, WG),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
                auto sg = it.get_sub_group();
                int b     = static_cast<int>(it.get_group(0));
                int sg_id = static_cast<int>(sg.get_group_linear_id());
                int lane  = static_cast<int>(sg.get_local_linear_id());
                int tid   = sg_id * SG + lane;
                const float* lb = logits + static_cast<size_t>(b) * local_vocab;
                float best_v = -std::numeric_limits<float>::infinity();
                int32_t best_i = 0x7FFFFFFF;
                float sum_e = 0.0f;
                for (int i = tid; i < local_vocab; i += WG) {
                    const float v = lb[i];
                    if (sycl::isnan(v)) continue;
                    const int32_t gi = base_off + i;
                    if (sum_e == 0.0f) {
                        best_v = v;
                        best_i = gi;
                        sum_e  = 1.0f;
                    } else if (v > best_v) {
                        sum_e  = sum_e * sycl::exp(best_v - v) + 1.0f;
                        best_v = v;
                        best_i = gi;
                    } else {
                        if (v == best_v && gi < best_i) best_i = gi;
                        sum_e += (v == best_v) ? 1.0f : sycl::exp(v - best_v);
                    }
                }
                const float sg_max  = sycl::reduce_over_group(sg, best_v, sycl::maximum<float>());
                const int32_t cand  = (sum_e > 0.0f && best_v == sg_max) ? best_i : 0x7FFFFFFF;
                const int32_t sg_i  = sycl::reduce_over_group(sg, cand, sycl::minimum<int32_t>());
                const float lane_se = argmax_rescale_sum(sum_e, best_v, sg_max);
                const float sg_se   = sycl::reduce_over_group(sg, lane_se, sycl::plus<float>());
                if (lane == 0) { smax[sg_id] = sg_max; sidx[sg_id] = sg_i; ssum[sg_id] = sg_se; }
                it.barrier(sycl::access::fence_space::local_space);
                if (sg_id == 0) {
                    const float v     = smax[lane];
                    const int32_t idx = sidx[lane];
                    const float se    = ssum[lane];
                    const float g_max = sycl::reduce_over_group(sg, v, sycl::maximum<float>());
                    const int32_t gc  = (se > 0.0f && v == g_max) ? idx : 0x7FFFFFFF;
                    const int32_t g_i = sycl::reduce_over_group(sg, gc, sycl::minimum<int32_t>());
                    const float gse   = argmax_rescale_sum(se, v, g_max);
                    const float g_se  = sycl::reduce_over_group(sg, gse, sycl::plus<float>());
                    if (lane == 0) {
                        if (id_map) {
                            const int32_t li = (g_i >= 0 && g_i < local_vocab) ? g_i : 0;
                            out_ids[b] = id_map[li];
                        } else {
                            out_ids[b] = (g_i == 0x7FFFFFFF) ? vocab_offset : g_i;
                        }
                        out_vals[b] = g_max;
                        out_sums[b] = g_se;
                    }
                }
            }
        );
    }));
}


// -----------------------------------------------------------------------------
// Wave-8I DDTree commit helpers
// -----------------------------------------------------------------------------
// In-place row compaction along an accepted tree path (path[j] >= j, strictly increasing): for j = 0 .. k - 1
// ascending, row slot(j) <- row slot(path[j]) in a (and b when non-null). slot(x) = slot0 + x, or (slot0 + x) % ring
// when ring > 0 (indexer raw-key ring). One work-item per element walks j in order, so a source row is always read
// before any later step could overwrite it (see ddtree_compact_rows_ref). Pure copies: the bytes are unchanged.
template <class T>
inline void launch_ddtree_compact_rows(sycl::queue& q, T* a, T* b, size_t row_elems, size_t slot0, int ring,
                                       uint32_t path4, int k) {
    if (k > kDdTreeRows) throw std::invalid_argument("launch_ddtree_compact_rows: path longer than 8");
    if (k <= 1 || ddtree_path_identity(path4, k) || row_elems == 0) return;
    constexpr size_t WG = 256;
    const size_t glob = ((row_elems + WG - 1) / WG) * WG;
    prof_emit(q.parallel_for(sycl::nd_range<1>(glob, WG), [=](sycl::nd_item<1> it) {
        const size_t e = it.get_global_id(0);
        if (e >= row_elems) return;
        for (int j = 0; j < k; ++j) {
            const int src = ddt_nib(path4, j);
            if (src == j) continue;
            const size_t ds = (ring > 0) ? ((slot0 + static_cast<size_t>(j)) % static_cast<size_t>(ring))
                                         : (slot0 + static_cast<size_t>(j));
            const size_t ss = (ring > 0) ? ((slot0 + static_cast<size_t>(src)) % static_cast<size_t>(ring))
                                         : (slot0 + static_cast<size_t>(src));
            a[ds * row_elems + e] = a[ss * row_elems + e];
            if (b != nullptr) b[ds * row_elems + e] = b[ss * row_elems + e];
        }
    }));
}

// Draft tokens of a verify block passed by value (constant-index select only: 0 B private memory).
struct DdTreeToks8 {
    int32_t ids[8] = {0, 0, 0, 0, 0, 0, 0, 0};
};

// Wave-8I speed mode on a DDTree: out_vals[j] = logit of toks.ids[j] (node j + 1) on verify row rows4 nibble j
// (= parent[j + 1]) of this vocab shard, else -1e38f (a max over TP ranks is the exact logit). Tree twin of
// launch_gather_draft_logits (xe2_gemv.hpp), which reads row j for draft j.
inline void launch_gather_draft_logits_tree(
    sycl::queue& q, const float* logits, int local_vocab, int vocab_offset,
    DdTreeToks8 toks, uint32_t rows4, int n_draft, float* out_vals
) {
    if (n_draft <= 0) return;
    if (n_draft > 8) throw std::invalid_argument("launch_gather_draft_logits_tree: n_draft must be <= 8");
    prof_emit(q.parallel_for(sycl::nd_range<1>(16, 16), [=](sycl::nd_item<1> it) {
        const int j = static_cast<int>(it.get_global_id(0));
        if (j >= n_draft) return;
        const int32_t tok = (j == 0 ? toks.ids[0]
                           : j == 1 ? toks.ids[1]
                           : j == 2 ? toks.ids[2]
                           : j == 3 ? toks.ids[3]
                           : j == 4 ? toks.ids[4]
                           : j == 5 ? toks.ids[5]
                           : j == 6 ? toks.ids[6]
                                    : toks.ids[7]);
        const int row = ddt_nib(rows4, j);
        const int64_t li = static_cast<int64_t>(tok) - static_cast<int64_t>(vocab_offset);
        out_vals[j] = (li >= 0 && li < static_cast<int64_t>(local_vocab))
            ? logits[static_cast<size_t>(row) * static_cast<size_t>(local_vocab) + static_cast<size_t>(li)]
            : -1e38f;
    }));
}

#endif // B70_SHARED_HOST_ONLY

} // namespace b70
