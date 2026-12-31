#pragma once
// arcane/include/runtime/f16_kv_dpas_decode_policy.hpp
// Issue #580: Shape-selective direct 16-bit KV DPAS decode policy at deep context.
//
// Strictly disjoint from xe2_gqa_splitk.hpp (pure host-side C++20 policy header).
// Grounded in MIT llama.cpp #32486 (+9.1% @ 131K on Arc Pro B70) and Dec 28 MIT
// llama.cpp #36121 (7898305d..., D128 indexed/padded K/V rows with aggregate-active-
// query-head crossover).
//
// Core Invariants:
//   1. Strictly default-OFF (`B70_F16_KV_DPAS_DECODE=0` default); zero hidden getenv().
//   2. Strictly 16-bit FP16 KV ONLY (`KvDtype::Fp16`) — NEVER substitutes Q8/FP4 KV in Lossless!
//   3. Strict Lossless gate: direct FP16 DPAS is UNCONDITIONALLY FORBIDDEN in
//      QualityMode::Lossless until an actual compiled exact 0-ULP kernel is wired and verified.
//   4. Global-only gate: sliding-window (swa_window > 0) attention is explicitly rejected.
//   5. Overflow-safe active_m bound (M=1..16), exact Xe2 XMX 8-row DPAS tile utilization
//      across aggregate active query heads `Q_eff = (n_heads / n_kv_heads) * active_m`,
//      context-length crossover, padding waste bounds, and head-dim GRF-128 register-pressure
//      gate (`HD=128` native, `HD=256` opt-in tiled only, `HD=512` rejected fail-closed).

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string_view>

namespace b70::f16_dpas_decode {

inline constexpr int kXe2DpasRows = 8;        // Xe2 XMX dpas.8x8 systolic M-tile height
inline constexpr int kMaxActiveM = 16;        // Supported decode / verify row bound (M=1..16)
inline constexpr int kMinSupportedHd = 128;
inline constexpr int kMaxNativeHd = 128;      // Direct 128-dim fits grf_size<128> with 0 spills
inline constexpr int kMaxTiledHd = 256;       // 256-dim requires explicit opt-in 2x128 tiling

enum class QualityLane : uint8_t {
    Lossless = 0,
    Balanced = 1,
    Speed = 2
};

enum class KvDtype : uint8_t {
    Fp16 = 0,
    Q8_0 = 1,
    Fp4 = 2
};

enum class RejectReason : uint8_t {
    None = 0,
    DisabledByPolicy = 1,
    NonFp16KvForbidden = 2,
    LosslessExactGuard = 3,
    InvalidShape = 4,
    UnsupportedHeadDim = 5,
    BelowContextCrossover = 6,
    BelowAggregateQueryHeadCrossover = 7,
    ExcessivePaddingWaste = 8,
    WindowedAttentionForbidden = 9
};

// Strictly default-OFF env parser for B70_F16_KV_DPAS_DECODE (non-allocating, noexcept).
inline bool parse_f16_kv_dpas_env(const char* raw) noexcept {
    if (!raw || !*raw) return false;
    auto eq_ci = [](std::string_view a, std::string_view b) noexcept -> bool {
        if (a.size() != b.size()) return false;
        for (size_t i = 0; i < a.size(); ++i) {
            if (std::tolower(static_cast<unsigned char>(a[i])) != static_cast<unsigned char>(b[i]))
                return false;
        }
        return true;
    };
    const std::string_view s(raw);
    return s == "1" || eq_ci(s, "on") || eq_ci(s, "true") || eq_ci(s, "yes");
}

struct DecodeShape {
    int n_heads = 0;         // Query heads per rank
    int n_kv_heads = 0;      // KV heads per rank (must divide n_heads)
    int head_dim = 0;        // 128, 256, or 512
    int active_m = 1;        // Active decode / verify query rows (M=1..16)
    int kv_len = 0;          // Active history length attended per query row
    int swa_window = 0;      // 0 = global full attention; >0 = sliding window cap
    QualityLane quality = QualityLane::Lossless;
    KvDtype kv_dtype = KvDtype::Fp16;
};

struct PolicyConfig {
    bool enabled = false;                 // Strictly default-OFF until B70 ABBA proves win
    bool allow_hd256_tiled = false;       // HD=256 requires explicit opt-in 2x128 GRF-safe tiling
    int min_kv_len_hd128 = 4096;          // Deep-context crossover for HD=128
    int min_kv_len_hd256 = 8192;          // Deeper crossover for HD=256 (higher register pressure)
    int min_q_eff_default = 6;            // Aggregate active query heads per KV head (G * M >= 6 -> >=75% util!)
    int min_q_eff_deep_ctx = 4;           // At deep ctx >= deep_ctx_threshold, G * M = 4 (50% util) can still win
    int deep_ctx_threshold = 32768;       // Context threshold relaxing min_q_eff from 6 -> 4
    double max_padding_waste = 0.50;      // Hard cap on unused DPAS tile lanes (<= 50%)
};

struct SelectionResult {
    bool use_direct_f16_dpas = false;
    RejectReason reason = RejectReason::DisabledByPolicy;
    int gqa_ratio = 0;                    // G = n_heads / n_kv_heads
    int effective_kv_len = 0;             // min(kv_len, swa_window) if swa_window > 0
    int aggregate_q_heads = 0;            // Q_eff = G * active_m per KV head
    int dpas_tiles_per_kv_head = 0;       // ceil(Q_eff / 8)
    int padded_q_rows = 0;                // 8 * dpas_tiles_per_kv_head
    double dpas_utilization = 0.0;        // Q_eff / padded_q_rows in (0, 1]
    double padding_waste = 1.0;           // 1.0 - dpas_utilization in [0, 1)
};

inline constexpr const char* reject_reason_name(RejectReason r) noexcept {
    switch (r) {
        case RejectReason::None: return "admitted";
        case RejectReason::DisabledByPolicy: return "disabled_by_policy";
        case RejectReason::NonFp16KvForbidden: return "non_fp16_kv_forbidden";
        case RejectReason::LosslessExactGuard: return "lossless_exact_guard";
        case RejectReason::InvalidShape: return "invalid_shape";
        case RejectReason::UnsupportedHeadDim: return "unsupported_head_dim";
        case RejectReason::BelowContextCrossover: return "below_context_crossover";
        case RejectReason::BelowAggregateQueryHeadCrossover: return "below_q_eff_crossover";
        case RejectReason::ExcessivePaddingWaste: return "excessive_padding_waste";
        case RejectReason::WindowedAttentionForbidden: return "windowed_attention_forbidden";
        default: return "unknown";
    }
}

inline SelectionResult select_direct_f16_kv_dpas(const DecodeShape& shape,
                                                 const PolicyConfig& cfg = PolicyConfig{}) noexcept {
    SelectionResult res{};

    // 1. Validate basic tensor geometry and overflow-safe active_m bound (M=1..16).
    if (shape.n_heads <= 0 || shape.n_kv_heads <= 0 || (shape.n_heads % shape.n_kv_heads) != 0 ||
        shape.head_dim <= 0 || shape.active_m <= 0 || shape.active_m > kMaxActiveM ||
        shape.kv_len <= 0 || shape.swa_window < 0) {
        res.reason = RejectReason::InvalidShape;
        return res;
    }

    const int64_t g64 = static_cast<int64_t>(shape.n_heads / shape.n_kv_heads);
    const int64_t q_eff64 = g64 * static_cast<int64_t>(shape.active_m);
    const int64_t tiles64 = (q_eff64 + kXe2DpasRows - 1) / kXe2DpasRows;
    const int64_t padded64 = tiles64 * kXe2DpasRows;
    if (padded64 > std::numeric_limits<int>::max()) {
        res.reason = RejectReason::InvalidShape;
        return res;
    }

    const int g = static_cast<int>(g64);
    const int eff_kv = (shape.swa_window > 0) ? std::min(shape.kv_len, shape.swa_window) : shape.kv_len;
    const int q_eff = static_cast<int>(q_eff64);
    const int tiles = static_cast<int>(tiles64);
    const int padded = static_cast<int>(padded64);
    const double util = static_cast<double>(q_eff64) / static_cast<double>(padded64);
    const double waste = 1.0 - util;

    res.gqa_ratio = g;
    res.effective_kv_len = eff_kv;
    res.aggregate_q_heads = q_eff;
    res.dpas_tiles_per_kv_head = tiles;
    res.padded_q_rows = padded;
    res.dpas_utilization = util;
    res.padding_waste = waste;

    // 2. Default-OFF runtime gate.
    if (!cfg.enabled) {
        res.reason = RejectReason::DisabledByPolicy;
        return res;
    }

    // 3. Strict 16-bit FP16 KV gate (never substitute quantized KV).
    if (shape.kv_dtype != KvDtype::Fp16) {
        res.reason = RejectReason::NonFp16KvForbidden;
        return res;
    }

    // 4. Strict Lossless invariance gate (unconditionally rejected until an actual
    //    compiled exact 0-ULP kernel is wired and verified).
    if (shape.quality == QualityLane::Lossless) {
        res.reason = RejectReason::LosslessExactGuard;
        return res;
    }

    // 5. Global attention only: explicitly reject all SWA/windowed masks (even SWA >= 4096).
    if (shape.swa_window > 0) {
        res.reason = RejectReason::WindowedAttentionForbidden;
        return res;
    }

    // 6. Head-dim GRF-128 register-pressure gate (HD=128 native, HD=256 opt-in tiled, HD=512 rejected).
    const bool hd_ok = (shape.head_dim == kMaxNativeHd) ||
                       (shape.head_dim == kMaxTiledHd && cfg.allow_hd256_tiled);
    if (!hd_ok) {
        res.reason = RejectReason::UnsupportedHeadDim;
        return res;
    }

    // 7. Deep-context length crossover.
    const int min_kv = (shape.head_dim == kMaxTiledHd) ? cfg.min_kv_len_hd256 : cfg.min_kv_len_hd128;
    if (eff_kv < min_kv) {
        res.reason = RejectReason::BelowContextCrossover;
        return res;
    }

    // 8. Aggregate active query-head crossover (Q_eff = G * M).
    const int min_q = (eff_kv >= cfg.deep_ctx_threshold) ? cfg.min_q_eff_deep_ctx : cfg.min_q_eff_default;
    if (q_eff < min_q) {
        res.reason = RejectReason::BelowAggregateQueryHeadCrossover;
        return res;
    }

    // 9. Hard padding-waste cap.
    if (waste > cfg.max_padding_waste + 1e-12) {
        res.reason = RejectReason::ExcessivePaddingWaste;
        return res;
    }

    res.use_direct_f16_dpas = true;
    res.reason = RejectReason::None;
    return res;
}

} // namespace b70::f16_dpas_decode
