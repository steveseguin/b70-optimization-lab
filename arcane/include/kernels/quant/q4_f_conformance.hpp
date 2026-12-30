#pragma once
// kernels/quant/q4_f_conformance.hpp — Stage 1 Q4_F Fractional-Offset INT4 Conformance Oracle (#592).
//
// Strictly pure C++20 kernel header: ZERO std::getenv calls, ZERO mutable static state,
// ZERO SYCL dependency (safe for plain host g++/clang++ and SYCL builds).
//
// Format specification (Q4_F — 132 bytes / 256 weights = 4.125 bits/weight):
//   - Group size: 256 weights per block (matches Meta's official Muse-Glimmer-1.5-30B-INT4
//     group-256 checkpoint with fractional zero-point offsets & upstream llama.cpp #35521 ggml-common.h).
//   - Exact upstream wire layout (132 bytes total, natural 2-byte alignment, zero trailing padding):
//       uint16_t d         : bytes 0..1   — IEEE-754 binary16 scale (`ggml_half d`)
//       uint16_t o         : bytes 2..3   — IEEE-754 binary16 fractional offset (`ggml_half o`)
//       uint8_t  qs[128]   : bytes 4..131 — 256 unsigned 4-bit nibbles q_i in [0, 15], packed 2 per byte:
//                              even index (2*k)     -> low nibble  (qs[k] & 0x0Fu)
//                              odd  index (2*k + 1) -> high nibble (qs[k] >> 4)
//   - Exact dequantization law:
//       w_i = (float(q_i) + fp16_to_fp32(o)) * fp16_to_fp32(d)
//     where fp16_to_fp32 / fp32_to_fp16 implement exact IEEE-754 binary16 round-to-nearest-even
//     including signed zero, subnormals, max finite 65504.0f, Inf, and quiet NaN propagation.

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace b70::quant::q4f {

inline constexpr uint32_t kBlockElems = 256u;
inline constexpr uint32_t kNibbleBytes = 128u;
inline constexpr uint32_t kBlockBytes = 132u; // 128 B nibbles + 2 B fp16 scale + 2 B fp16 offset
inline constexpr double kBitsPerWeight = (static_cast<double>(kBlockBytes) * 8.0) / static_cast<double>(kBlockElems); // 4.125

struct BlockQ4F {
    uint16_t d = 0u;              // bytes 0..1: IEEE-754 binary16 scale (ggml_half d)
    uint16_t o = 0u;              // bytes 2..3: IEEE-754 binary16 fractional offset (ggml_half o)
    uint8_t qs[kNibbleBytes]{};   // bytes 4..131: 256 unsigned 4-bit nibbles
};

static_assert(offsetof(BlockQ4F, d) == 0u, "BlockQ4F::d must be at byte offset 0 (upstream ggml-common.h)");
static_assert(offsetof(BlockQ4F, o) == 2u, "BlockQ4F::o must be at byte offset 2 (upstream ggml-common.h)");
static_assert(offsetof(BlockQ4F, qs) == 4u, "BlockQ4F::qs must be at byte offset 4 (upstream ggml-common.h)");
static_assert(sizeof(BlockQ4F) == kBlockBytes, "BlockQ4F must be strictly 132 bytes (4.125 bpw)");
static_assert(alignof(BlockQ4F) == 2u, "BlockQ4F alignment must be 2 bytes");

// ---- Exact IEEE-754 binary16 (FP16) round-to-nearest-even conversion ----
inline constexpr uint16_t fp32_to_fp16_rne(float f) noexcept {
    const uint32_t u = std::bit_cast<uint32_t>(f);
    const uint32_t sign = (u >> 16) & 0x8000u;
    const uint32_t abs_u = u & 0x7FFFFFFFu;

    // NaN or Inf
    if (abs_u >= 0x7F800000u) {
        if (abs_u > 0x7F800000u) {
            // Preserve quiet NaN payload non-zero.
            const uint32_t payload = (abs_u & 0x007FFFFFu) >> 13;
            return static_cast<uint16_t>(sign | 0x7E00u | (payload ? payload : 1u));
        }
        return static_cast<uint16_t>(sign | 0x7C00u); // +/-Inf
    }
    // Overflow to +/-Inf (IEEE-754 RNE threshold is 65520.0f = 0x477FF000)
    if (abs_u >= 0x477FF000u) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    // Subnormal or underflow to +/-0
    if (abs_u < 0x38800000u) {
        if (abs_u < 0x33000000u) { // < 2^-25 -> rounds strictly to +/-0
            return static_cast<uint16_t>(sign);
        }
        const uint32_t exp = abs_u >> 23;
        const uint32_t mant = (abs_u & 0x007FFFFFu) | 0x00800000u;
        const uint32_t shift = 126u - exp; // in [14..24]
        const uint32_t half_lsb = 1u << (shift - 1u);
        const uint32_t rem = mant & ((1u << shift) - 1u);
        uint32_t sub = mant >> shift;
        if (rem > half_lsb || (rem == half_lsb && (sub & 1u))) {
            ++sub;
        }
        return static_cast<uint16_t>(sign | sub);
    }
    // Normal binary16
    const uint32_t exp = (abs_u >> 23) - 112u;
    const uint32_t mant = abs_u & 0x007FFFFFu;
    const uint32_t rem = mant & 0x1FFFu;
    uint32_t m10 = mant >> 13;
    if (rem > 0x1000u || (rem == 0x1000u && (m10 & 1u))) {
        ++m10;
        if (m10 == 0x400u) {
            m10 = 0u;
            const uint32_t e2 = exp + 1u;
            if (e2 >= 31u) return static_cast<uint16_t>(sign | 0x7C00u);
            return static_cast<uint16_t>(sign | (e2 << 10));
        }
    }
    return static_cast<uint16_t>(sign | (exp << 10) | m10);
}

inline constexpr float fp16_to_fp32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    if (exp == 0u) {
        if (mant == 0u) return std::bit_cast<float>(sign); // exact +/-0.0f
        uint32_t m = mant;
        int32_t e = -14;
        while ((m & 0x0400u) == 0u) {
            m <<= 1;
            --e;
        }
        m &= 0x03FFu;
        const uint32_t f_exp = static_cast<uint32_t>(e + 127) << 23;
        return std::bit_cast<float>(sign | f_exp | (m << 13));
    }
    if (exp == 31u) {
        if (mant == 0u) return std::bit_cast<float>(sign | 0x7F800000u); // +/-Inf
        return std::bit_cast<float>(sign | 0x7FC00000u | (mant << 13));  // quiet NaN
    }
    const uint32_t f_exp = (exp + 112u) << 23;
    return std::bit_cast<float>(sign | f_exp | (mant << 13));
}

inline constexpr bool fp16_is_finite(uint16_t h) noexcept {
    return ((h >> 10) & 0x1Fu) != 31u;
}

inline constexpr bool fp16_is_subnormal(uint16_t h) noexcept {
    return ((h >> 10) & 0x1Fu) == 0u && (h & 0x03FFu) != 0u;
}

inline constexpr bool block_headers_finite(const BlockQ4F& blk) noexcept {
    return fp16_is_finite(blk.d) && fp16_is_finite(blk.o);
}

// ---- Exact Bit-Level Pack / Unpack ----
inline constexpr uint8_t get_nibble(const BlockQ4F& blk, uint32_t idx) noexcept {
    const uint8_t byte = blk.qs[idx >> 1];
    return (idx & 1u) ? static_cast<uint8_t>(byte >> 4) : static_cast<uint8_t>(byte & 0x0Fu);
}

inline constexpr void set_nibble(BlockQ4F& blk, uint32_t idx, uint8_t q4) noexcept {
    const uint8_t v = static_cast<uint8_t>(q4 & 0x0Fu);
    uint8_t& byte = blk.qs[idx >> 1];
    if (idx & 1u) {
        byte = static_cast<uint8_t>((byte & 0x0Fu) | (v << 4));
    } else {
        byte = static_cast<uint8_t>((byte & 0xF0u) | v);
    }
}

// Pack 256 unsigned 4-bit codes q[0..255] + FP16 scale & FP16 fractional offset directly (0 loss).
inline BlockQ4F pack_exact_codes(const uint8_t* codes256, uint16_t d_fp16, uint16_t off_fp16) noexcept {
    BlockQ4F blk{};
    blk.d = d_fp16;
    blk.o = off_fp16;
    for (uint32_t k = 0; k < kNibbleBytes; ++k) {
        const uint8_t lo = static_cast<uint8_t>(codes256[2u * k] & 0x0Fu);
        const uint8_t hi = static_cast<uint8_t>(codes256[2u * k + 1u] & 0x0Fu);
        blk.qs[k] = static_cast<uint8_t>(lo | (hi << 4));
    }
    return blk;
}

// Quantize 256 FP32 weights into Q4_F with exact asymmetric min-max fractional offset:
//   scale  = (w_max - w_min) / 15.0  (stored in binary16)
//   offset = w_min / scale           (stored in binary16 — preserves fractional zero-point!)
//   q_i    = clamp(round(w_i / scale - offset), 0, 15)
inline BlockQ4F quantize_block_q4f(const float* w256) noexcept {
    float w_min = w256[0], w_max = w256[0];
    for (uint32_t i = 1; i < kBlockElems; ++i) {
        if (w256[i] < w_min) w_min = w256[i];
        if (w256[i] > w_max) w_max = w256[i];
    }
    const float span = w_max - w_min;
    BlockQ4F blk{};
    if (!(span > 0.0f) || !std::isfinite(span)) {
        // Constant block: scale = 1.0 (if non-zero constant) or 0.0, offset = w_min, q = 0.
        if (w_min == 0.0f || !std::isfinite(w_min)) {
            blk.d = fp32_to_fp16_rne(0.0f);
            blk.o = fp32_to_fp16_rne(0.0f);
        } else {
            blk.d = fp32_to_fp16_rne(1.0f);
            blk.o = fp32_to_fp16_rne(w_min);
        }
        return blk;
    }
    const uint16_t d_h = fp32_to_fp16_rne(span / 15.0f);
    const float d = fp16_to_fp32(d_h);
    if (!(d > 0.0f) || !std::isfinite(d)) {
        blk.d = 0u;
        blk.o = 0u;
        return blk;
    }
    const uint16_t off_h = fp32_to_fp16_rne(w_min / d);
    const float off = fp16_to_fp32(off_h);
    blk.d = d_h;
    blk.o = off_h;

    const float inv_d = 1.0f / d;
    for (uint32_t i = 0; i < kBlockElems; ++i) {
        const float qf = std::nearbyint(w256[i] * inv_d - off);
        const int qi = std::clamp(static_cast<int>(qf), 0, 15);
        set_nibble(blk, i, static_cast<uint8_t>(qi));
    }
    return blk;
}

// Exact dequantization of 256 weights: w_i = (float(q_i) + offset) * scale.
inline void dequantize_block_q4f(const BlockQ4F& blk, float* out256) noexcept {
    const float d = fp16_to_fp32(blk.d);
    const float off = fp16_to_fp32(blk.o);
    for (uint32_t k = 0; k < kNibbleBytes; ++k) {
        const uint8_t b = blk.qs[k];
        const float q0 = static_cast<float>(b & 0x0Fu);
        const float q1 = static_cast<float>(b >> 4);
        out256[2u * k] = (q0 + off) * d;
        out256[2u * k + 1u] = (q1 + off) * d;
    }
}

// Exact FP64 dot-product reference against FP32 activation vector x[256].
inline double dot_block_q4f_fp64(const BlockQ4F& blk, const float* x256) noexcept {
    const double d = static_cast<double>(fp16_to_fp32(blk.d));
    const double off = static_cast<double>(fp16_to_fp32(blk.o));
    double acc = 0.0;
    for (uint32_t k = 0; k < kNibbleBytes; ++k) {
        const uint8_t b = blk.qs[k];
        const double w0 = (static_cast<double>(b & 0x0Fu) + off) * d;
        const double w1 = (static_cast<double>(b >> 4) + off) * d;
        acc += w0 * static_cast<double>(x256[2u * k]);
        acc += w1 * static_cast<double>(x256[2u * k + 1u]);
    }
    return acc;
}

// Factored FP32 dot product suitable for GPU GEMV/DPAS:
//   dot = d * (sum_i (q_i * x_i) + off * sum_i x_i)
inline float dot_block_q4f_factored_fp32(const BlockQ4F& blk, const float* x256) noexcept {
    const float d = fp16_to_fp32(blk.d);
    const float off = fp16_to_fp32(blk.o);
    float qx = 0.0f;
    float xsum = 0.0f;
    for (uint32_t k = 0; k < kNibbleBytes; ++k) {
        const uint8_t b = blk.qs[k];
        const float x0 = x256[2u * k];
        const float x1 = x256[2u * k + 1u];
        qx = std::fma(static_cast<float>(b & 0x0Fu), x0, qx);
        qx = std::fma(static_cast<float>(b >> 4), x1, qx);
        xsum += x0 + x1;
    }
    return std::fma(off, xsum, qx) * d;
}

// Direct dequantized FP32 dot product: sum_i ((q_i + off) * d) * x_i.
inline float dot_block_q4f_direct_fp32(const BlockQ4F& blk, const float* x256) noexcept {
    const float d = fp16_to_fp32(blk.d);
    const float off = fp16_to_fp32(blk.o);
    float acc = 0.0f;
    for (uint32_t k = 0; k < kNibbleBytes; ++k) {
        const uint8_t b = blk.qs[k];
        const float w0 = (static_cast<float>(b & 0x0Fu) + off) * d;
        const float w1 = (static_cast<float>(b >> 4) + off) * d;
        acc = std::fma(w0, x256[2u * k], acc);
        acc = std::fma(w1, x256[2u * k + 1u], acc);
    }
    return acc;
}

// ---- Exact Muse-1.5-30B Footprint Comparison (Q4_F vs Q4_K vs UD-Q4_K_XL) ----
struct Muse30BFootprintComparison {
    uint64_t trunk_quant_params = 0;     // 52 layers: Q + attn_gate + O + K + V + 3*FFN
    uint64_t embed_and_head_params = 0;  // token_embd + output (2 * 202048 * 6656)
    uint64_t q4f_trunk_bytes = 0;        // 132 B / 256 elems = 4.125 bpw
    uint64_t q4k_trunk_bytes = 0;        // 144 B / 256 elems = 4.500 bpw
    uint64_t q4f_all_quant_bytes = 0;    // trunk + embed + head in Q4_F
    uint64_t q4k_all_quant_bytes = 0;    // trunk + embed + head in Q4_K
    uint64_t savings_trunk_bytes = 0;    // q4k - q4f
    double savings_pct = 0.0;            // 12 / 144 = 8.333%
};

inline constexpr Muse30BFootprintComparison compute_muse_30b_q4f_vs_q4k() noexcept {
    constexpr uint64_t n_layers = 52ull;
    constexpr uint64_t E = 6656ull;
    constexpr uint64_t q_dim = 32ull * 128ull;  // 4096
    constexpr uint64_t kv_dim = 2ull * 128ull;  // 256
    constexpr uint64_t F = 19968ull;
    constexpr uint64_t V = 202048ull;

    // Per layer: Q(q_dim*E) + attn_gate(q_dim*E) + O(E*q_dim) + K(kv_dim*E) + V(kv_dim*E) + 3*FFN(F*E)
    constexpr uint64_t per_layer = (3ull * q_dim + 2ull * kv_dim + 3ull * F) * E;
    constexpr uint64_t trunk_params = n_layers * per_layer;
    constexpr uint64_t eh_params = 2ull * V * E;

    Muse30BFootprintComparison c{};
    c.trunk_quant_params = trunk_params;
    c.embed_and_head_params = eh_params;
    c.q4f_trunk_bytes = (trunk_params / 256ull) * 132ull;
    c.q4k_trunk_bytes = (trunk_params / 256ull) * 144ull;
    c.q4f_all_quant_bytes = ((trunk_params + eh_params) / 256ull) * 132ull;
    c.q4k_all_quant_bytes = ((trunk_params + eh_params) / 256ull) * 144ull;
    c.savings_trunk_bytes = c.q4k_trunk_bytes - c.q4f_trunk_bytes;
    c.savings_pct = 100.0 * static_cast<double>(c.savings_trunk_bytes) / static_cast<double>(c.q4k_trunk_bytes);
    return c;
}

} // namespace b70::quant::q4f
