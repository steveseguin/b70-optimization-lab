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
//   4. Exact VRAM feasibility check: computes per-rank weight + KV + replicated bytes
//      with overflow-safe arithmetic; refuses infeasible GPU pairs fail-closed with
//      AsymTp2Status::InfeasibleVram (never silently overflows a smaller card!).
//   5. Bandwidth-weighted bottleneck optimization: minimizes
//      max(rank0_step_bytes / bw0_gbps, rank1_step_bytes / bw1_gbps) over all feasible
//      (kv_heads_0, ffn_cols_0) splits, breaking ties by lower imbalance and higher min headroom.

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
    uint32_t quant_block_k = 256;       // e.g. 256 for Q4_K, 32 for Q8_0
    uint32_t dpas_tile_n = 16;          // Xe2 DPAS N tile = 16
    uint32_t ffn_matrices = 3;          // 3 = SwiGLU (gate+up+down), 2 = MLP (up+down)
    // Weight storage represented as exact rational bytes_num / bytes_den per element:
    //   Q4_K: 144 B / 256 elems, Q8_0: 34 B / 32 elems, BF16: 2 B / 1 elem.
    uint32_t weight_block_bytes = 144;
    uint32_t weight_block_elems = 256;
    // Exact K+V bytes per single KV head per token:
    //   FP16 (head_dim=128): 2 * 128 * 2 = 512 B; Q8_0 (head_dim=128): 2 * (128 + 8) = 272 B.
    uint64_t kv_bytes_per_kv_head_tok = 512;
    uint32_t ctx_tokens = 32768;
    uint64_t replicated_bytes_per_rank = 1024ull << 20; // embeddings/head/norms/activations per rank
};

inline constexpr AsymTp2ModelSpec make_muse_glimmer_30b_spec(uint32_t ctx_tokens = 32768,
                                                             bool q8_kv = false,
                                                             bool q8_weights = false) noexcept {
    AsymTp2ModelSpec m{};
    m.n_layers = 52;
    m.n_global_layers = 13;
    m.swa_window = 2048;
    m.n_embd = 6656;
    m.n_heads = 32;
    m.n_kv_heads = 2;
    m.head_dim = 128;
    m.n_ff = 19968;
    m.quant_block_k = q8_weights ? 32u : 256u;
    m.dpas_tile_n = 16u;
    m.ffn_matrices = 3u;
    m.weight_block_bytes = q8_weights ? 34u : 144u;
    m.weight_block_elems = q8_weights ? 32u : 256u;
    m.kv_bytes_per_kv_head_tok = q8_kv ? 272u : 512u;
    m.ctx_tokens = ctx_tokens;
    m.replicated_bytes_per_rank = 1536ull << 20; // ~1.5 GiB embd/head/norms/activations
    return m;
}

inline constexpr AsymTp2ModelSpec make_qwen_32b_spec(uint32_t ctx_tokens = 32768,
                                                     bool q8_kv = false,
                                                     bool q8_weights = false) noexcept {
    AsymTp2ModelSpec m{};
    m.n_layers = 64;
    m.n_global_layers = 64;
    m.swa_window = 0;
    m.n_embd = 5120;
    m.n_heads = 40;
    m.n_kv_heads = 8;
    m.head_dim = 128;
    m.n_ff = 27648;
    m.quant_block_k = q8_weights ? 32u : 256u;
    m.dpas_tile_n = 16u;
    m.ffn_matrices = 3u;
    m.weight_block_bytes = q8_weights ? 34u : 144u;
    m.weight_block_elems = q8_weights ? 32u : 256u;
    m.kv_bytes_per_kv_head_tok = q8_kv ? 272u : 512u;
    m.ctx_tokens = ctx_tokens;
    m.replicated_bytes_per_rank = 1280ull << 20;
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
    uint64_t kv_cache_bytes = 0;
    uint64_t replicated_bytes = 0;
    uint64_t total_vram_bytes = 0;
    uint64_t usable_vram_bytes = 0;
    uint64_t headroom_bytes = 0;
    double est_decode_read_ms = 0.0;
};

struct AsymTp2Plan {
    AsymTp2Status status = AsymTp2Status::InvalidGeometry;
    uint32_t ffn_alignment = 0;
    uint32_t gqa_group_size = 0;
    std::array<AsymTp2RankSlice, 2> ranks{};
    double bottleneck_decode_ms = 0.0;
    double imbalance_ratio = 0.0;       // max(t0, t1) / min(t0, t1) >= 1.0
    uint64_t min_shortfall_bytes = 0;   // > 0 when status == InfeasibleVram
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

inline bool compute_rank_slice(const AsymTp2ModelSpec& m,
                               const GpuRankProfile& gpu,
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
    out.replicated_bytes = m.replicated_bytes_per_rank;
    out.usable_vram_bytes = gpu.usable_vram_bytes();

    // Per-layer attention matrices: Q [q_n*hd, embd], O [embd, q_n*hd], K [kv_n*hd, embd], V [kv_n*hd, embd].
    uint64_t q_dim = 0, kv_dim = 0;
    if (!checked_mul_u64(q_n, m.head_dim, q_dim)) return false;
    if (!checked_mul_u64(kv_n, m.head_dim, kv_dim)) return false;

    uint64_t b_q = 0, b_kv = 0, b_attn_layer = 0;
    if (!quant_matrix_bytes(q_dim, m.n_embd, m.weight_block_bytes, m.weight_block_elems, b_q)) return false;
    if (!quant_matrix_bytes(kv_dim, m.n_embd, m.weight_block_bytes, m.weight_block_elems, b_kv)) return false;
    // Q + O = 2 * b_q; K + V = 2 * b_kv.
    uint64_t b_qo = 0, b_k_v = 0;
    if (!checked_mul_u64(b_q, 2u, b_qo)) return false;
    if (!checked_mul_u64(b_kv, 2u, b_k_v)) return false;
    if (!checked_add_u64(b_qo, b_k_v, b_attn_layer)) return false;
    if (!checked_mul_u64(b_attn_layer, m.n_layers, out.attn_weight_bytes)) return false;

    // Per-layer FFN matrices: ffn_matrices * [ffn_n, embd].
    uint64_t b_ffn_one = 0, b_ffn_layer = 0;
    if (!quant_matrix_bytes(ffn_n, m.n_embd, m.weight_block_bytes, m.weight_block_elems, b_ffn_one)) return false;
    if (!checked_mul_u64(b_ffn_one, m.ffn_matrices, b_ffn_layer)) return false;
    if (!checked_mul_u64(b_ffn_layer, m.n_layers, out.ffn_weight_bytes)) return false;

    // KV cache bytes across global layers (ctx_tokens) + SWA layers (min(ctx, swa_window)).
    const uint32_t n_swa = m.n_layers - m.n_global_layers;
    const uint64_t swa_rows = (n_swa > 0u) ? std::min<uint64_t>(m.ctx_tokens, m.swa_window) : 0u;
    uint64_t global_toks = 0, swa_toks = 0, total_layer_toks = 0, kv_per_head = 0;
    if (!checked_mul_u64(m.n_global_layers, m.ctx_tokens, global_toks)) return false;
    if (!checked_mul_u64(n_swa, swa_rows, swa_toks)) return false;
    if (!checked_add_u64(global_toks, swa_toks, total_layer_toks)) return false;
    if (!checked_mul_u64(total_layer_toks, m.kv_bytes_per_kv_head_tok, kv_per_head)) return false;
    if (!checked_mul_u64(kv_per_head, kv_n, out.kv_cache_bytes)) return false;

    uint64_t sum = 0;
    if (!checked_add_u64(out.attn_weight_bytes, out.ffn_weight_bytes, sum)) return false;
    if (!checked_add_u64(sum, out.kv_cache_bytes, sum)) return false;
    if (!checked_add_u64(sum, out.replicated_bytes, sum)) return false;
    out.total_vram_bytes = sum;
    out.headroom_bytes = (out.usable_vram_bytes >= sum) ? (out.usable_vram_bytes - sum) : 0u;

    // Estimated decode memory-read step time (ms) = (sharded weights + KV read) / (BW_GBps * 1e6).
    const double step_read_bytes = static_cast<double>(out.attn_weight_bytes) +
                                   static_cast<double>(out.ffn_weight_bytes) +
                                   static_cast<double>(out.kv_cache_bytes);
    out.est_decode_read_ms = step_read_bytes / (gpu.vram_bandwidth_gbps * 1.0e6);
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
        model.weight_block_elems == 0u || model.ctx_tokens == 0u) {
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

    // Optional manual ratio bounds (if override_rank0_pct in [10, 90], pick closest aligned FFN block).
    uint32_t min_ff_blk = 1u;
    uint32_t max_ff_blk = n_ff_blocks - 1u;
    if (override_rank0_pct != 0u) {
        uint32_t target = static_cast<uint32_t>(
            std::llround(static_cast<double>(n_ff_blocks) * (static_cast<double>(override_rank0_pct) / 100.0)));
        target = std::clamp(target, 1u, n_ff_blocks - 1u);
        min_ff_blk = target;
        max_ff_blk = target;
    }

    bool found_feasible = false;
    uint64_t best_shortfall = std::numeric_limits<uint64_t>::max();
    double best_bottleneck = std::numeric_limits<double>::infinity();
    double best_imbalance = std::numeric_limits<double>::infinity();
    uint64_t best_min_headroom = 0;

    for (uint32_t kv0 = 1u; kv0 < model.n_kv_heads; ++kv0) {
        const uint32_t kv1 = model.n_kv_heads - kv0;
        const uint32_t q0 = kv0 * gqa_group;
        const uint32_t q1 = kv1 * gqa_group;

        for (uint32_t b0 = min_ff_blk; b0 <= max_ff_blk; ++b0) {
            const uint32_t ffn0 = b0 * ffn_align;
            const uint32_t ffn1 = model.n_ff - ffn0;

            AsymTp2RankSlice s0{}, s1{};
            if (!asym_tp2_detail::compute_rank_slice(model, rank0, 0u, kv0, 0u, q0, 0u, ffn0, s0) ||
                !asym_tp2_detail::compute_rank_slice(model, rank1, kv0, kv1, q0, q1, ffn0, ffn1, s1)) {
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
        return plan;
    }

    plan.status = AsymTp2Status::Ok;
    plan.min_shortfall_bytes = 0;
    return plan;
}

} // namespace b70
