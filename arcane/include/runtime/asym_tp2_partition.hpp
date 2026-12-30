#pragma once
// runtime/asym_tp2_partition.hpp — Stage 1 isolated, strictly opt-in (default-OFF),
// CPU-only bandwidth-weighted & VRAM-capped asymmetric TP2 partition planner (#655).
// Pure C++20 stdlib header: zero SYCL/GPU dependencies, zero disk I/O,
// zero edits to model graphs or GPU TUs.
//
// Invariants enforced by construction:
//   1. Strictly opt-in (default-OFF): B70_ASYM_TP2_PARTITION is disabled unless
//      explicitly enabled; invalid env values fail closed (enabled=false, invalid_env=true).
//   2. Hard GQA KV-head-group divisibility: NEVER splits a KV head across ranks!
//      Rank 0 owns `kv_heads_0` complete KV heads (1 <= kv_heads_0 < n_kv_heads) and
//      `q_heads_0 = kv_heads_0 * (n_heads / n_kv_heads)` query heads; Rank 1 owns the
//      complementary complete KV head groups.
//   3. Hard FFN intermediate quant/DPAS block alignment:
//      `ffn_cols_0` and `ffn_cols_1` are strict multiples of `lcm(quant_block_k, dpas_tile_n)`
//      (e.g. 256 for Q4_K + DPAS16, 32 for Q8_0 + DPAS16), with both ranks >= 1 block.
//   4. Exact per-rank VRAM feasibility check grounded in muse_glimmer_graph.hpp:
//      - Includes `attn_gate` (`has_attn_gate=true` on Muse: Q + attn_gate + O + K + V).
//      - Exact mirrored SWA KV ring (`ring_rows = 2 * next_pow2(swa_window + 256)`, e.g. 8192
//        rows for W=2048 -> 312 MiB aggregate / 156 MiB/rank TP2 FP16) for physical VRAM
//        capacity (`kv_cache_bytes`), while `est_decode_read_ms` scans only the live logical
//        SWA window (`min(swa_window, ctx_tokens)` rows -> `kv_read_bytes`, excluding unscanned
//        mirror/padding rows such as 39*(8192-2048)*512 B = 117 MiB/rank on Muse FP16).
//      - Exact asymmetric LM-head (full `output` on rank 0; half `output` on rank 1 when
//        `head_split=true`, 0 otherwise), embeddings (`token_embd` unless `host_embed=true`),
//        FP32 norms, packed-weight ratio, draft/vision allocations, and per-rank scratch.
//      - Overflow-safe arithmetic; refuses infeasible GPU pairs fail-closed with InfeasibleVram.
//   5. Bandwidth-weighted bottleneck optimization + honest single-card comparison:
//      - Includes LM-head reads and calibrated TP2 AllReduce collective latency in step time.
//      - Evaluates the faster single card alone (`faster_card_alone_fits`, `faster_card_alone_decode_ms`)
//        and sets `recommend_asym_tp2 = true` ONLY if feasible AND either single-card does not fit
//        OR predicted gain exceeds the >10% credible speedup threshold
//        (`faster_card_alone_decode_ms / bottleneck_decode_ms > 1.10`).
//   6. Symmetric / explicit ratio override (`override_rank0_pct` in [10, 90]) locks BOTH
//      FFN columns AND KV head groups to the requested percentage.

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <string>
#include <string_view>
#include <vector>

namespace b70 {

namespace asym_tp2_detail {

inline bool checked_add_u64(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    if (a > std::numeric_limits<uint64_t>::max() - b) return false;
    out = a + b;
    return true;
}

inline bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    if (a != 0u && b > std::numeric_limits<uint64_t>::max() / a) return false;
    out = a * b;
    return true;
}

inline constexpr uint32_t next_pow2_u32(uint32_t v) noexcept {
    uint32_t p = 1u;
    while (p < v && p < (1u << 30)) p <<= 1u;
    return p;
}

// Mirrors gemma4_swa_kv_ring.hpp:45-53 (`cap = next_pow2(W + 256)`, `ring_rows = 2 * cap`).
inline constexpr uint64_t swa_mirrored_ring_rows(uint32_t swa_window) noexcept {
    if (swa_window == 0u) return 0u;
    const uint64_t cap = static_cast<uint64_t>(next_pow2_u32(swa_window + 256u));
    return 2ull * cap;
}

inline std::string trim_ascii_lower(const char* raw) {
    if (!raw) return {};
    std::string_view sv(raw);
    while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.front()))) sv.remove_prefix(1);
    while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.back()))) sv.remove_suffix(1);
    std::string out;
    out.reserve(sv.size());
    for (char c : sv) out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    return out;
}

inline bool parse_strict_u32(const std::string& s, uint32_t& out) noexcept {
    if (s.empty()) return false;
    uint64_t acc = 0;
    for (char c : s) {
        if (c < '0' || c > '9') return false;
        acc = acc * 10u + static_cast<uint64_t>(c - '0');
        if (acc > std::numeric_limits<uint32_t>::max()) return false;
    }
    out = static_cast<uint32_t>(acc);
    return true;
}

} // namespace asym_tp2_detail

enum class AsymTp2Status : uint8_t {
    Ok = 0,
    InvalidGpuProfile = 1,
    InvalidGeometry = 2,
    IndivisibleGqaHeads = 3,
    UnalignedQuantBlock = 4,
    InfeasibleVram = 5,
    Overflow = 6
};

inline constexpr const char* asym_tp2_status_name(AsymTp2Status s) noexcept {
    switch (s) {
        case AsymTp2Status::Ok: return "Ok";
        case AsymTp2Status::InvalidGpuProfile: return "InvalidGpuProfile";
        case AsymTp2Status::InvalidGeometry: return "InvalidGeometry";
        case AsymTp2Status::IndivisibleGqaHeads: return "IndivisibleGqaHeads";
        case AsymTp2Status::UnalignedQuantBlock: return "UnalignedQuantBlock";
        case AsymTp2Status::InfeasibleVram: return "InfeasibleVram";
        case AsymTp2Status::Overflow: return "Overflow";
    }
    return "Unknown";
}

struct AsymTp2EnvConfig {
    bool enabled = false;
    bool invalid_env = false;
    uint32_t override_rank0_pct = 0; // 0 = auto bandwidth-weighted; otherwise [10, 90]
};

// Pure opt-in env parser: default-OFF unless B70_ASYM_TP2_PARTITION explicitly opts in.
inline AsymTp2EnvConfig parse_asym_tp2_partition_env(const char* raw_on,
                                                     const char* raw_rank0_pct) {
    AsymTp2EnvConfig cfg{};
    const std::string on_s = asym_tp2_detail::trim_ascii_lower(raw_on);
    if (on_s.empty() || on_s == "0" || on_s == "false" || on_s == "off" || on_s == "no") {
        cfg.enabled = false;
    } else if (on_s == "1" || on_s == "true" || on_s == "on" || on_s == "yes") {
        cfg.enabled = true;
    } else {
        cfg.enabled = false;
        cfg.invalid_env = true;
        return cfg;
    }

    const std::string pct_s = asym_tp2_detail::trim_ascii_lower(raw_rank0_pct);
    if (!pct_s.empty()) {
        uint32_t pct = 0;
        if (!asym_tp2_detail::parse_strict_u32(pct_s, pct) || pct < 10u || pct > 90u) {
            cfg.enabled = false;
            cfg.invalid_env = true;
            return cfg;
        }
        cfg.override_rank0_pct = pct;
    }

    return cfg;
}

inline AsymTp2EnvConfig parse_asym_tp2_partition_env() {
    return parse_asym_tp2_partition_env(
        std::getenv("B70_ASYM_TP2_PARTITION"),
        std::getenv("B70_ASYM_TP2_RANK0_SHARE_PCT"));
}

struct GpuRankProfile {
    const char* name = "unknown";
    double vram_bandwidth_gbps = 0.0;
    uint64_t vram_total_bytes = 0;
    uint64_t vram_reserve_bytes = 0;

    bool valid() const noexcept {
        return std::isfinite(vram_bandwidth_gbps) && vram_bandwidth_gbps > 0.0 &&
               vram_total_bytes > 0u && vram_reserve_bytes < vram_total_bytes;
    }

    uint64_t usable_vram_bytes() const noexcept {
        return (vram_total_bytes > vram_reserve_bytes) ? (vram_total_bytes - vram_reserve_bytes) : 0u;
    }
};

// Reference Intel Xe2 discrete GPU profiles for asymmetric TP2 capacity/bandwidth planning.
inline constexpr GpuRankProfile make_arc_pro_b70_profile(uint64_t reserve_bytes = 1536ull << 20) noexcept {
    return GpuRankProfile{"Arc Pro B70 32GB", 456.0, 32ull << 30, reserve_bytes};
}
inline constexpr GpuRankProfile make_arc_pro_b50_profile(uint64_t reserve_bytes = 1024ull << 20) noexcept {
    return GpuRankProfile{"Arc Pro B50 16GB", 224.0, 16ull << 30, reserve_bytes};
}
inline constexpr GpuRankProfile make_arc_b580_profile(uint64_t reserve_bytes = 1024ull << 20) noexcept {
    return GpuRankProfile{"Arc B580 12GB", 456.0, 12ull << 30, reserve_bytes};
}
inline constexpr GpuRankProfile make_arc_b570_profile(uint64_t reserve_bytes = 1024ull << 20) noexcept {
    return GpuRankProfile{"Arc B570 10GB", 380.0, 10ull << 30, reserve_bytes};
}

struct AsymTp2ModelSpec {
    uint32_t n_layers = 0;
    uint32_t n_global_layers = 0;       // <= n_layers; remaining layers are SWA
    uint32_t swa_window = 0;
    uint32_t n_embd = 0;
    uint32_t n_heads = 0;
    uint32_t n_kv_heads = 0;
    uint32_t head_dim = 0;
    uint32_t n_ff = 0;
    uint32_t vocab_size = 0;
    uint32_t quant_block_k = 256;       // e.g. 256 for Q4_K, 32 for Q8_0
    uint32_t dpas_tile_n = 16;          // Xe2 DPAS N tile = 16
    uint32_t ffn_matrices = 3;          // 3 = SwiGLU (gate+up+down), 2 = MLP (up+down)
    bool has_attn_gate = false;         // Muse Glimmer has per-layer attn_gate [q_dim, n_embd]
    bool host_embed = false;            // If true, token_embd stays on host (no GPU table copy)
    bool head_split = false;            // muse_glimmer_graph.hpp L2768-2785: rank0 full head, rank1 half head
    // Weight storage represented as exact rational block_bytes / block_elems per element:
    //   Q4_K: 144 B / 256 elems, Q8_0: 34 B / 32 elems, BF16: 2 B / 1 elem.
    uint32_t weight_block_bytes = 144;
    uint32_t weight_block_elems = 256;
    // Optional packed-weight layout padding multiplier (num / den >= 1, e.g. VNNI packing).
    uint32_t packed_weight_overhead_num = 1;
    uint32_t packed_weight_overhead_den = 1;
    // Exact K+V bytes per single KV head per token:
    //   FP16 (head_dim=128): 2 * 128 * 2 = 512 B; Q8_0 (head_dim=128): 2 * (128 + 8) = 272 B.
    uint64_t kv_bytes_per_kv_head_tok = 512;
    uint32_t ctx_tokens = 32768;
    // Exact per-rank scratch (activations, prefill, logits/argmax) + asymmetric draft/vision budgets.
    uint64_t per_rank_scratch_bytes = 384ull << 20;
    uint64_t draft_vision_bytes_rank0 = 0;
    uint64_t draft_vision_bytes_rank1 = 0;
    // Optional additional replicated overhead per rank (default 0; kept for custom synthetic profiles).
    uint64_t replicated_bytes_per_rank = 0;
    // Calibrated TP2 collective/AllReduce latency per transformer layer (ms; 2 AllReduces/layer).
    double collective_latency_ms_per_layer = 0.04;
};

inline constexpr AsymTp2ModelSpec make_muse_glimmer_30b_spec(uint32_t ctx_tokens = 32768,
                                                             bool q8_kv = false,
                                                             bool q8_weights = false,
                                                             bool head_split = true,
                                                             bool host_embed = false) noexcept {
    AsymTp2ModelSpec m{};
    m.n_layers = 52;
    m.n_global_layers = 13;
    m.swa_window = 2048;
    m.n_embd = 6656;
    m.n_heads = 32;
    m.n_kv_heads = 2;
    m.head_dim = 128;
    m.n_ff = 19968;
    m.vocab_size = 202048;
    m.quant_block_k = q8_weights ? 32u : 256u;
    m.dpas_tile_n = 16u;
    m.ffn_matrices = 3u;
    m.has_attn_gate = true;             // muse_glimmer_graph.hpp L2803-2807: attn_q + attn_gate + attn_output
    m.host_embed = host_embed;
    m.head_split = head_split;          // muse_glimmer_graph.hpp L2768-2785: rank0 full head, rank1 half head
    m.weight_block_bytes = q8_weights ? 34u : 144u;
    m.weight_block_elems = q8_weights ? 32u : 256u;
    m.kv_bytes_per_kv_head_tok = q8_kv ? 272u : 512u;
    m.ctx_tokens = ctx_tokens;
    m.per_rank_scratch_bytes = 384ull << 20; // activations + prefill chunk + argmax buffers
    m.draft_vision_bytes_rank0 = 0;
    m.draft_vision_bytes_rank1 = 0;
    m.replicated_bytes_per_rank = 0;
    m.collective_latency_ms_per_layer = 0.04;
    return m;
}

inline constexpr AsymTp2ModelSpec make_qwen_32b_spec(uint32_t ctx_tokens = 32768,
                                                     bool q8_kv = false,
                                                     bool q8_weights = false,
                                                     bool head_split = false,
                                                     bool host_embed = false) noexcept {
    AsymTp2ModelSpec m{};
    m.n_layers = 64;
    m.n_global_layers = 64;
    m.swa_window = 0;
    m.n_embd = 5120;
    m.n_heads = 40;
    m.n_kv_heads = 8;
    m.head_dim = 128;
    m.n_ff = 27648;
    m.vocab_size = 152064;
    m.quant_block_k = q8_weights ? 32u : 256u;
    m.dpas_tile_n = 16u;
    m.ffn_matrices = 3u;
    m.has_attn_gate = false;
    m.host_embed = host_embed;
    m.head_split = head_split;
    m.weight_block_bytes = q8_weights ? 34u : 144u;
    m.weight_block_elems = q8_weights ? 32u : 256u;
    m.kv_bytes_per_kv_head_tok = q8_kv ? 272u : 512u;
    m.ctx_tokens = ctx_tokens;
    m.per_rank_scratch_bytes = 384ull << 20;
    m.draft_vision_bytes_rank0 = 0;
    m.draft_vision_bytes_rank1 = 0;
    m.replicated_bytes_per_rank = 0;
    m.collective_latency_ms_per_layer = 0.04;
    return m;
}

struct AsymTp2RankSlice {
    uint32_t kv_head_offset = 0;
    uint32_t kv_heads = 0;
    uint32_t q_head_offset = 0;
    uint32_t q_heads = 0;
    uint32_t ffn_col_offset = 0;
    uint32_t ffn_cols = 0;

    uint64_t attn_weight_bytes = 0;
    uint64_t ffn_weight_bytes = 0;
    uint64_t kv_cache_bytes = 0;        // Physical VRAM capacity (includes mirrored SWA ring rows)
    uint64_t kv_read_bytes = 0;         // Live decode scan horizon (global ctx + logical SWA window)
    uint64_t embed_weight_bytes = 0;
    uint64_t lm_head_weight_bytes = 0;
    uint64_t lm_head_read_bytes = 0;
    uint64_t norm_bytes = 0;
    uint64_t scratch_and_aux_bytes = 0;
    uint64_t replicated_bytes = 0;      // embed + lm_head + norm + scratch_and_aux + extra replicated
    uint64_t total_vram_bytes = 0;
    uint64_t usable_vram_bytes = 0;
    uint64_t headroom_bytes = 0;
    double est_compute_read_ms = 0.0;
    double est_comm_ms = 0.0;
    double est_decode_read_ms = 0.0;    // est_compute_read_ms + est_comm_ms
};

// Minimum credible predicted speedup ratio required to recommend asymmetric TP2 for performance
// when the faster single card already fits the full model on its own (#655).
inline constexpr double kAsymTp2MinCredibleSpeedup = 1.10;

struct AsymTp2Plan {
    AsymTp2Status status = AsymTp2Status::InvalidGeometry;
    uint32_t ffn_alignment = 0;
    uint32_t gqa_group_size = 0;
    std::array<AsymTp2RankSlice, 2> ranks{};
    double bottleneck_decode_ms = 0.0;
    double imbalance_ratio = 0.0;       // max(t0, t1) / min(t0, t1) >= 1.0
    uint64_t min_shortfall_bytes = 0;   // > 0 when status == InfeasibleVram
    // Faster single-card baseline comparison (no TP collectives, full weights + KV + full LM-head).
    uint32_t faster_card_alone_rank = 0;
    bool faster_card_alone_fits = false;
    uint64_t faster_card_alone_vram_bytes = 0;
    double faster_card_alone_decode_ms = 0.0;
    double speedup_vs_faster_card_alone = 0.0; // faster_card_alone_decode_ms / bottleneck_decode_ms
    bool recommend_asym_tp2 = false;    // true iff feasible AND (!faster_card_alone_fits || speedup > 1.10)
};

namespace asym_tp2_detail {

inline bool quant_matrix_bytes(uint64_t rows,
                               uint64_t cols,
                               uint32_t block_bytes,
                               uint32_t block_elems,
                               uint64_t& out) noexcept {
    uint64_t elems = 0;
    if (!checked_mul_u64(rows, cols, elems)) return false;
    const uint64_t blocks = (elems + static_cast<uint64_t>(block_elems) - 1u) / static_cast<uint64_t>(block_elems);
    return checked_mul_u64(blocks, static_cast<uint64_t>(block_bytes), out);
}

inline bool apply_packed_ratio(uint64_t raw_bytes, uint32_t num, uint32_t den, uint64_t& out) noexcept {
    if (den == 0u || num < den) return false;
    if (num == den) {
        out = raw_bytes;
        return true;
    }
    uint64_t scaled = 0;
    if (!checked_mul_u64(raw_bytes, static_cast<uint64_t>(num), scaled)) return false;
    out = (scaled + static_cast<uint64_t>(den) - 1u) / static_cast<uint64_t>(den);
    return true;
}

inline bool compute_rank_slice(const AsymTp2ModelSpec& m,
                               const GpuRankProfile& gpu,
                               uint32_t rank_idx,
                               bool is_single_card,
                               uint32_t kv_off,
                               uint32_t kv_n,
                               uint32_t q_off,
                               uint32_t q_n,
                               uint32_t ffn_off,
                               uint32_t ffn_n,
                               AsymTp2RankSlice& out) noexcept {
    out = {};
    out.kv_head_offset = kv_off;
    out.kv_heads = kv_n;
    out.q_head_offset = q_off;
    out.q_heads = q_n;
    out.ffn_col_offset = ffn_off;
    out.ffn_cols = ffn_n;
    out.usable_vram_bytes = gpu.usable_vram_bytes();

    // Per-layer attention matrices:
    //   Q [q_n*hd, embd], optional attn_gate [q_n*hd, embd], O [embd, q_n*hd],
    //   K [kv_n*hd, embd], V [kv_n*hd, embd].
    uint64_t q_dim = 0, kv_dim = 0;
    if (!checked_mul_u64(q_n, m.head_dim, q_dim)) return false;
    if (!checked_mul_u64(kv_n, m.head_dim, kv_dim)) return false;

    uint64_t b_q_raw = 0, b_kv_raw = 0, b_q = 0, b_kv = 0, b_attn_layer = 0;
    if (!quant_matrix_bytes(q_dim, m.n_embd, m.weight_block_bytes, m.weight_block_elems, b_q_raw)) return false;
    if (!quant_matrix_bytes(kv_dim, m.n_embd, m.weight_block_bytes, m.weight_block_elems, b_kv_raw)) return false;
    if (!apply_packed_ratio(b_q_raw, m.packed_weight_overhead_num, m.packed_weight_overhead_den, b_q)) return false;
    if (!apply_packed_ratio(b_kv_raw, m.packed_weight_overhead_num, m.packed_weight_overhead_den, b_kv)) return false;

    const uint64_t q_proj_mult = m.has_attn_gate ? 3u : 2u; // Q + [attn_gate] + O
    uint64_t b_qo = 0, b_k_v = 0;
    if (!checked_mul_u64(b_q, q_proj_mult, b_qo)) return false;
    if (!checked_mul_u64(b_kv, 2u, b_k_v)) return false;
    if (!checked_add_u64(b_qo, b_k_v, b_attn_layer)) return false;
    if (!checked_mul_u64(b_attn_layer, m.n_layers, out.attn_weight_bytes)) return false;

    // Per-layer FFN matrices: ffn_matrices * [ffn_n, embd].
    uint64_t b_ffn_raw = 0, b_ffn_one = 0, b_ffn_layer = 0;
    if (!quant_matrix_bytes(ffn_n, m.n_embd, m.weight_block_bytes, m.weight_block_elems, b_ffn_raw)) return false;
    if (!apply_packed_ratio(b_ffn_raw, m.packed_weight_overhead_num, m.packed_weight_overhead_den, b_ffn_one)) return false;
    if (!checked_mul_u64(b_ffn_one, m.ffn_matrices, b_ffn_layer)) return false;
    if (!checked_mul_u64(b_ffn_layer, m.n_layers, out.ffn_weight_bytes)) return false;

    // Exact KV cache bytes:
    //   Physical VRAM capacity (`kv_cache_bytes`):
    //     Global layers: ctx_tokens rows.
    //     SWA layers: mirrored ring rows = 2 * next_pow2(swa_window + 256) (gemma4_swa_kv_ring.hpp L45-53).
    //   Live decode read horizon (`kv_read_bytes`):
    //     Global layers: ctx_tokens rows.
    //     SWA layers: min(swa_window, ctx_tokens) logical window rows (never scanning unscanned mirror/padding!).
    const uint32_t n_swa = m.n_layers - m.n_global_layers;
    const uint64_t swa_alloc_rows = (n_swa > 0u) ? swa_mirrored_ring_rows(m.swa_window) : 0u;
    const uint64_t swa_read_rows =
        (n_swa > 0u && m.swa_window > 0u) ? static_cast<uint64_t>(std::min(m.swa_window, m.ctx_tokens)) : 0u;
    uint64_t global_toks = 0, swa_alloc_toks = 0, swa_read_toks = 0;
    uint64_t total_alloc_toks = 0, total_read_toks = 0;
    uint64_t kv_alloc_per_head = 0, kv_read_per_head = 0;
    if (!checked_mul_u64(m.n_global_layers, m.ctx_tokens, global_toks)) return false;
    if (!checked_mul_u64(n_swa, swa_alloc_rows, swa_alloc_toks)) return false;
    if (!checked_mul_u64(n_swa, swa_read_rows, swa_read_toks)) return false;
    if (!checked_add_u64(global_toks, swa_alloc_toks, total_alloc_toks)) return false;
    if (!checked_add_u64(global_toks, swa_read_toks, total_read_toks)) return false;
    if (!checked_mul_u64(total_alloc_toks, m.kv_bytes_per_kv_head_tok, kv_alloc_per_head)) return false;
    if (!checked_mul_u64(total_read_toks, m.kv_bytes_per_kv_head_tok, kv_read_per_head)) return false;
    if (!checked_mul_u64(kv_alloc_per_head, kv_n, out.kv_cache_bytes)) return false;
    if (!checked_mul_u64(kv_read_per_head, kv_n, out.kv_read_bytes)) return false;

    // Exact embeddings & asymmetric LM-head (muse_glimmer_graph.hpp L2768-2785):
    //   token_embd stays raw (not packed) on GPU unless host_embed == true.
    //   output LM-head: rank 0 (or single-card) owns full vocab_size; in TP2 with head_split=true,
    //   rank 1 owns vocab_size/2 (and each rank reads vocab_size/2 per decode step); without head_split,
    //   rank 0 owns & reads full vocab_size while rank 1 owns & reads 0.
    if (m.vocab_size > 0u) {
        if (!m.host_embed) {
            if (!quant_matrix_bytes(m.vocab_size, m.n_embd, m.weight_block_bytes, m.weight_block_elems,
                                    out.embed_weight_bytes)) {
                return false;
            }
        }
        uint64_t full_head_raw = 0, full_head = 0;
        if (!quant_matrix_bytes(m.vocab_size, m.n_embd, m.weight_block_bytes, m.weight_block_elems, full_head_raw)) {
            return false;
        }
        if (!apply_packed_ratio(full_head_raw, m.packed_weight_overhead_num, m.packed_weight_overhead_den, full_head)) {
            return false;
        }
        if (is_single_card) {
            out.lm_head_weight_bytes = full_head;
            out.lm_head_read_bytes = full_head;
        } else if (m.head_split) {
            const uint64_t half_head = full_head / 2u;
            out.lm_head_weight_bytes = (rank_idx == 0u) ? full_head : half_head;
            out.lm_head_read_bytes = half_head;
        } else {
            out.lm_head_weight_bytes = (rank_idx == 0u) ? full_head : 0u;
            out.lm_head_read_bytes = (rank_idx == 0u) ? full_head : 0u;
        }
    }

    // Per-layer FP32 norms: (4 * n_embd + 2 * head_dim) * 4 B * n_layers + output_norm (n_embd * 4 B).
    uint64_t layer_norm_elems = 0, total_norm_elems = 0;
    if (!checked_mul_u64(4u, m.n_embd, layer_norm_elems)) return false;
    uint64_t qk_norm_elems = 0;
    if (!checked_mul_u64(2u, m.head_dim, qk_norm_elems)) return false;
    if (!checked_add_u64(layer_norm_elems, qk_norm_elems, layer_norm_elems)) return false;
    if (!checked_mul_u64(layer_norm_elems, m.n_layers, total_norm_elems)) return false;
    if (rank_idx == 0u || is_single_card || m.head_split) {
        if (!checked_add_u64(total_norm_elems, m.n_embd, total_norm_elems)) return false;
    }
    if (!checked_mul_u64(total_norm_elems, sizeof(float), out.norm_bytes)) return false;

    const uint64_t dv_bytes = (rank_idx == 0u || is_single_card) ? m.draft_vision_bytes_rank0 : m.draft_vision_bytes_rank1;
    if (!checked_add_u64(m.per_rank_scratch_bytes, dv_bytes, out.scratch_and_aux_bytes)) return false;

    uint64_t rep = 0;
    if (!checked_add_u64(out.embed_weight_bytes, out.lm_head_weight_bytes, rep)) return false;
    if (!checked_add_u64(rep, out.norm_bytes, rep)) return false;
    if (!checked_add_u64(rep, out.scratch_and_aux_bytes, rep)) return false;
    if (!checked_add_u64(rep, m.replicated_bytes_per_rank, rep)) return false;
    out.replicated_bytes = rep;

    uint64_t sum = 0;
    if (!checked_add_u64(out.attn_weight_bytes, out.ffn_weight_bytes, sum)) return false;
    if (!checked_add_u64(sum, out.kv_cache_bytes, sum)) return false;
    if (!checked_add_u64(sum, out.replicated_bytes, sum)) return false;
    out.total_vram_bytes = sum;
    out.headroom_bytes = (out.usable_vram_bytes >= sum) ? (out.usable_vram_bytes - sum) : 0u;

    // Estimated decode step time (ms):
    //   compute/memory read = (sharded attn + sharded FFN + live scanned KV horizon + LM-head read) / (BW_GBps * 1e6)
    //   collective latency  = n_layers * collective_latency_ms_per_layer (0 for single-card).
    const double step_read_bytes = static_cast<double>(out.attn_weight_bytes) +
                                   static_cast<double>(out.ffn_weight_bytes) +
                                   static_cast<double>(out.kv_read_bytes) +
                                   static_cast<double>(out.lm_head_read_bytes);
    out.est_compute_read_ms = step_read_bytes / (gpu.vram_bandwidth_gbps * 1.0e6);
    out.est_comm_ms = is_single_card ? 0.0 : (static_cast<double>(m.n_layers) * m.collective_latency_ms_per_layer);
    out.est_decode_read_ms = out.est_compute_read_ms + out.est_comm_ms;
    return true;
}

} // namespace asym_tp2_detail

// Compute optimal bandwidth-weighted & VRAM-feasible asymmetric TP2 partition.
// Enforces exact GQA KV-head-group divisibility (never splits a KV head) and exact
// lcm(quant_block_k, dpas_tile_n) FFN alignment. Refuses infeasible pairs fail-closed.
inline AsymTp2Plan plan_asym_tp2(const GpuRankProfile& rank0,
                                 const GpuRankProfile& rank1,
                                 const AsymTp2ModelSpec& model,
                                 uint32_t override_rank0_pct = 0) noexcept {
    AsymTp2Plan plan{};
    if (!rank0.valid() || !rank1.valid()) {
        plan.status = AsymTp2Status::InvalidGpuProfile;
        return plan;
    }
    if (model.n_layers == 0u || model.n_global_layers > model.n_layers ||
        model.n_embd == 0u || model.head_dim == 0u || model.n_ff == 0u ||
        model.quant_block_k == 0u || model.dpas_tile_n == 0u ||
        model.ffn_matrices == 0u || model.weight_block_bytes == 0u ||
        model.weight_block_elems == 0u || model.ctx_tokens == 0u ||
        model.packed_weight_overhead_den == 0u ||
        model.packed_weight_overhead_num < model.packed_weight_overhead_den ||
        !std::isfinite(model.collective_latency_ms_per_layer) ||
        model.collective_latency_ms_per_layer < 0.0) {
        plan.status = AsymTp2Status::InvalidGeometry;
        return plan;
    }
    if (model.n_kv_heads < 2u || model.n_heads < model.n_kv_heads ||
        (model.n_heads % model.n_kv_heads) != 0u) {
        plan.status = AsymTp2Status::IndivisibleGqaHeads;
        return plan;
    }
    if (override_rank0_pct != 0u && (override_rank0_pct < 10u || override_rank0_pct > 90u)) {
        plan.status = AsymTp2Status::InvalidGeometry;
        return plan;
    }

    const uint64_t lcm64 = std::lcm<uint64_t>(model.quant_block_k, model.dpas_tile_n);
    if (lcm64 == 0u || lcm64 > std::numeric_limits<uint32_t>::max()) {
        plan.status = AsymTp2Status::Overflow;
        return plan;
    }
    const uint32_t ffn_align = static_cast<uint32_t>(lcm64);
    if ((model.n_ff % ffn_align) != 0u || model.n_ff < 2u * ffn_align) {
        plan.status = AsymTp2Status::UnalignedQuantBlock;
        return plan;
    }

    const uint32_t gqa_group = model.n_heads / model.n_kv_heads;
    const uint32_t n_ff_blocks = model.n_ff / ffn_align;
    plan.ffn_alignment = ffn_align;
    plan.gqa_group_size = gqa_group;

    // Evaluate running the full model on the faster single card alone (tie-break by higher usable VRAM).
    const bool r1_faster = (rank1.vram_bandwidth_gbps > rank0.vram_bandwidth_gbps) ||
                           (rank1.vram_bandwidth_gbps == rank0.vram_bandwidth_gbps &&
                            rank1.usable_vram_bytes() > rank0.usable_vram_bytes());
    plan.faster_card_alone_rank = r1_faster ? 1u : 0u;
    const GpuRankProfile& fast_gpu = r1_faster ? rank1 : rank0;
    AsymTp2RankSlice alone_slice{};
    if (!asym_tp2_detail::compute_rank_slice(
            model, fast_gpu, 0u, /*is_single_card=*/true,
            0u, model.n_kv_heads, 0u, model.n_heads, 0u, model.n_ff, alone_slice)) {
        plan.status = AsymTp2Status::Overflow;
        return plan;
    }
    plan.faster_card_alone_vram_bytes = alone_slice.total_vram_bytes;
    plan.faster_card_alone_fits = (alone_slice.total_vram_bytes <= fast_gpu.usable_vram_bytes());
    plan.faster_card_alone_decode_ms = alone_slice.est_decode_read_ms;

    // Explicit override_rank0_pct fixes BOTH FFN columns AND KV head groups (e.g., 50 -> symmetric 50/50!).
    uint32_t min_ff_blk = 1u;
    uint32_t max_ff_blk = n_ff_blocks - 1u;
    uint32_t min_kv0 = 1u;
    uint32_t max_kv0 = model.n_kv_heads - 1u;
    if (override_rank0_pct != 0u) {
        uint32_t target_ff = static_cast<uint32_t>(
            std::llround(static_cast<double>(n_ff_blocks) * (static_cast<double>(override_rank0_pct) / 100.0)));
        target_ff = std::clamp(target_ff, 1u, n_ff_blocks - 1u);
        min_ff_blk = target_ff;
        max_ff_blk = target_ff;

        uint32_t target_kv = static_cast<uint32_t>(
            std::llround(static_cast<double>(model.n_kv_heads) * (static_cast<double>(override_rank0_pct) / 100.0)));
        target_kv = std::clamp(target_kv, 1u, model.n_kv_heads - 1u);
        min_kv0 = target_kv;
        max_kv0 = target_kv;
    }

    bool found_feasible = false;
    uint64_t best_shortfall = std::numeric_limits<uint64_t>::max();
    double best_bottleneck = std::numeric_limits<double>::infinity();
    double best_imbalance = std::numeric_limits<double>::infinity();
    uint64_t best_min_headroom = 0;

    for (uint32_t kv0 = min_kv0; kv0 <= max_kv0; ++kv0) {
        const uint32_t kv1 = model.n_kv_heads - kv0;
        const uint32_t q0 = kv0 * gqa_group;
        const uint32_t q1 = kv1 * gqa_group;

        for (uint32_t b0 = min_ff_blk; b0 <= max_ff_blk; ++b0) {
            const uint32_t ffn0 = b0 * ffn_align;
            const uint32_t ffn1 = model.n_ff - ffn0;

            AsymTp2RankSlice s0{}, s1{};
            if (!asym_tp2_detail::compute_rank_slice(
                    model, rank0, 0u, /*is_single_card=*/false, 0u, kv0, 0u, q0, 0u, ffn0, s0) ||
                !asym_tp2_detail::compute_rank_slice(
                    model, rank1, 1u, /*is_single_card=*/false, kv0, kv1, q0, q1, ffn0, ffn1, s1)) {
                plan.status = AsymTp2Status::Overflow;
                return plan;
            }

            const bool fits0 = s0.total_vram_bytes <= s0.usable_vram_bytes;
            const bool fits1 = s1.total_vram_bytes <= s1.usable_vram_bytes;
            if (!fits0 || !fits1) {
                const uint64_t over0 = fits0 ? 0u : (s0.total_vram_bytes - s0.usable_vram_bytes);
                const uint64_t over1 = fits1 ? 0u : (s1.total_vram_bytes - s1.usable_vram_bytes);
                const uint64_t shortfall = std::max(over0, over1);
                if (shortfall < best_shortfall) best_shortfall = shortfall;
                continue;
            }

            const double t_max = std::max(s0.est_decode_read_ms, s1.est_decode_read_ms);
            const double t_min = std::min(s0.est_decode_read_ms, s1.est_decode_read_ms);
            const double imbalance = (t_min > 0.0) ? (t_max / t_min) : std::numeric_limits<double>::infinity();
            const uint64_t min_headroom = std::min(s0.headroom_bytes, s1.headroom_bytes);

            const bool better = !found_feasible ||
                                (t_max < best_bottleneck - 1e-9) ||
                                (std::abs(t_max - best_bottleneck) <= 1e-9 && imbalance < best_imbalance - 1e-9) ||
                                (std::abs(t_max - best_bottleneck) <= 1e-9 &&
                                 std::abs(imbalance - best_imbalance) <= 1e-9 &&
                                 min_headroom > best_min_headroom);
            if (better) {
                found_feasible = true;
                best_bottleneck = t_max;
                best_imbalance = imbalance;
                best_min_headroom = min_headroom;
                plan.ranks[0] = s0;
                plan.ranks[1] = s1;
                plan.bottleneck_decode_ms = t_max;
                plan.imbalance_ratio = imbalance;
            }
        }
    }

    if (!found_feasible) {
        plan.status = AsymTp2Status::InfeasibleVram;
        plan.min_shortfall_bytes = (best_shortfall == std::numeric_limits<uint64_t>::max()) ? 0u : best_shortfall;
        plan.recommend_asym_tp2 = false;
        return plan;
    }

    plan.status = AsymTp2Status::Ok;
    plan.min_shortfall_bytes = 0;
    plan.speedup_vs_faster_card_alone =
        (plan.bottleneck_decode_ms > 0.0) ? (plan.faster_card_alone_decode_ms / plan.bottleneck_decode_ms) : 0.0;
    // Separate capacity-only placement from performance recommendation: when the faster card alone
    // fits the full model, require >10% credible predicted decode speedup over running on it alone!
    plan.recommend_asym_tp2 = (!plan.faster_card_alone_fits) ||
                              (plan.speedup_vs_faster_card_alone > kAsymTp2MinCredibleSpeedup);
    return plan;
}

} // namespace b70
