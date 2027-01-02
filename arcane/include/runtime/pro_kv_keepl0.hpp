#pragma once

// Host + device safe C++17 policy and math helpers for:
//   - KeepL0: keep the first full-attention (KV) layer's KEYS in FP16 while V stays quantized.
//   - PRO-KV: pre-RoPE per-channel key mean removal + inverse-free score bias.
//
// Zero SYCL / Level Zero includes. Device-reachable functions use float/int math only
// (zero `double` expressions in device code); FP64 reference helpers are host-only.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

namespace b70::pro_kv {

constexpr int kQuantBlockSize = 32;
constexpr uint16_t kFp16MaxFiniteBits = 0x7BFFu;
constexpr uint16_t kNegFp16MaxFiniteBits = 0xFBFFu;
constexpr float kFp16MaxFiniteVal = 65504.0f;

inline bool mul_size_checked(size_t a, size_t b, size_t& out) noexcept {
    if (a != 0 && b > (std::numeric_limits<size_t>::max)() / a) return false;
    out = a * b;
    return true;
}

inline bool add_size_checked(size_t a, size_t b, size_t& out) noexcept {
    if (b > (std::numeric_limits<size_t>::max)() - a) return false;
    out = a + b;
    return true;
}

// IEEE-754 binary32 <-> binary16 conversion via integer bit manipulation (no double math).
inline uint32_t f32_to_u32(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

inline float u32_to_f32(uint32_t u) noexcept {
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t fp32_to_fp16(float f) noexcept {
    const uint32_t x = f32_to_u32(f);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t exp = (x >> 23) & 0xFFu;
    const uint32_t mant = x & 0x007FFFFFu;
    if (exp == 0xFFu) {
        return static_cast<uint16_t>(sign | (mant ? 0x7E00u : 0x7C00u));
    }
    int32_t new_exp = static_cast<int32_t>(exp) - 127 + 15;
    if (new_exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    if (new_exp <= 0) {
        if (new_exp < -10) return static_cast<uint16_t>(sign);
        const uint32_t m = mant | 0x00800000u;
        const uint32_t shift = static_cast<uint32_t>(14 - new_exp);
        const uint32_t round_bit = 1u << (shift - 1u);
        const bool sticky = (m & (round_bit - 1u)) != 0u;
        uint32_t q = m >> shift;
        if ((m & round_bit) && (sticky || (q & 1u))) ++q;
        return static_cast<uint16_t>(sign | q);
    }
    uint32_t half_mant = mant >> 13;
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (half_mant & 1u))) {
        ++half_mant;
        if (half_mant == 0x0400u) {
            half_mant = 0u;
            ++new_exp;
            if (new_exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
        }
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(new_exp) << 10) | half_mant);
}

inline float fp16_to_fp32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    if (exp == 0u) {
        if (mant == 0u) return u32_to_f32(sign);
        exp = 1u;
        while ((mant & 0x0400u) == 0u) {
            mant <<= 1;
            --exp;
        }
        mant &= 0x03FFu;
        return u32_to_f32(sign | ((exp + (127u - 15u)) << 23) | (mant << 13));
    }
    if (exp == 31u) return u32_to_f32(sign | 0x7F800000u | (mant << 13));
    return u32_to_f32(sign | ((exp + (127u - 15u)) << 23) | (mant << 13));
}

// Fail-closed FP16 scale conversion: explicitly rejects magnitude > 65504.0f BEFORE
// rounding to FP16 (saturating out_bits to 0x7BFF / 0xFBFF and returning false), and
// returns false for non-finite inputs. Subnormal FP16 scales round normally and succeed.
inline bool fp16_scale_from_f32(float d, uint16_t& out_bits) noexcept {
    if (!std::isfinite(d) || std::fabs(d) > kFp16MaxFiniteVal) {
        out_bits = (d < 0.0f || (std::isnan(d) && (f32_to_u32(d) >> 31))) ? kNegFp16MaxFiniteBits
                                                                         : kFp16MaxFiniteBits;
        return false;
    }
    out_bits = fp32_to_fp16(d);
    return true;
}

inline bool all_finite(const float* x, size_t n) noexcept {
    if (x == nullptr && n != 0) return false;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(x[i])) return false;
    }
    return true;
}

struct BlockQ4_0 {
    uint16_t d_f16 = 0;
    uint8_t qs[kQuantBlockSize / 2]{};
};
struct BlockQ8_0 {
    uint16_t d_f16 = 0;
    int8_t qs[kQuantBlockSize]{};
};

// Fail-closed Q4_0 (32-element blocks) quantization matching Q4_0 scale/nibble layout
// (dequantization (nibble - 8) * fp16_scale; see xe2_gemv.hpp:1498 for Q4_0_P dequant layout).
// Preflights all 32-element block scales before mutating dst: on any FP16 scale overflow
// (> 65504) or non-finite input returns false with zero partial writes to dst.
// FP16 subnormal scales quantize against the stored FP16 scale value; scales that underflow
// to FP16 zero produce scale=0 and zero-valued quantized outputs (consistent with Q8_0).
inline bool quantize_q4_0_guarded(const float* src, int n, BlockQ4_0* dst) noexcept {
    if (!src || !dst || n <= 0 || (n % kQuantBlockSize) != 0 ||
        !all_finite(src, static_cast<size_t>(n))) {
        return false;
    }
    const int nb = n / kQuantBlockSize;
    for (int b = 0; b < nb; ++b) {
        const float* x = src + static_cast<size_t>(b) * kQuantBlockSize;
        float maxv = 0.0f, amax = 0.0f;
        for (int j = 0; j < kQuantBlockSize; ++j) {
            const float av = std::fabs(x[j]);
            if (av > amax) { amax = av; maxv = x[j]; }
        }
        const float d = maxv / -8.0f;
        uint16_t dh = 0;
        if (!fp16_scale_from_f32(d, dh)) return false;
    }
    for (int b = 0; b < nb; ++b) {
        const float* x = src + static_cast<size_t>(b) * kQuantBlockSize;
        float maxv = 0.0f, amax = 0.0f;
        for (int j = 0; j < kQuantBlockSize; ++j) {
            const float av = std::fabs(x[j]);
            if (av > amax) { amax = av; maxv = x[j]; }
        }
        const float d = maxv / -8.0f;
        uint16_t dh = 0;
        (void)fp16_scale_from_f32(d, dh);
        const float d_h = fp16_to_fp32(dh);
        const float id = (d_h != 0.0f) ? (1.0f / d_h) : 0.0f;
        dst[b].d_f16 = dh;
        for (int j = 0; j < kQuantBlockSize / 2; ++j) {
            float s0 = x[j] * id + 8.5f;
            float s1 = x[j + kQuantBlockSize / 2] * id + 8.5f;
            if (!std::isfinite(s0)) s0 = 8.5f;
            if (!std::isfinite(s1)) s1 = 8.5f;
            s0 = s0 < 0.0f ? 0.0f : (s0 > 15.0f ? 15.0f : s0);
            s1 = s1 < 0.0f ? 0.0f : (s1 > 15.0f ? 15.0f : s1);
            const int q0 = static_cast<int>(s0);
            const int q1 = static_cast<int>(s1);
            dst[b].qs[j] = static_cast<uint8_t>(q0 | (q1 << 4));
        }
    }
    return true;
}

inline void dequantize_q4_0(const BlockQ4_0* src, int n, float* dst) noexcept {
    if (!src || !dst || n <= 0) return;
    const int nb = n / kQuantBlockSize;
    for (int b = 0; b < nb; ++b) {
        const float d = fp16_to_fp32(src[b].d_f16);
        float* y = dst + static_cast<size_t>(b) * kQuantBlockSize;
        for (int j = 0; j < kQuantBlockSize / 2; ++j) {
            y[j] = static_cast<float>(static_cast<int>(src[b].qs[j] & 0x0Fu) - 8) * d;
            y[j + kQuantBlockSize / 2] = static_cast<float>(static_cast<int>(src[b].qs[j] >> 4) - 8) * d;
        }
    }
}

// Fail-closed Q8_0 / quant32 (32-element blocks, [-127, 127]) quantization matching
// xe2_ops.hpp:836-850 quant32 (sycl::round == half-away-from-zero std::round).
// Same scale policy as quantize_q4_0_guarded: preflight all block scales, fail closed
// (false, zero partial dst writes) on FP16 overflow (>65504) or non-finite src.
inline bool quantize_q8_0_guarded(const float* src, int n, BlockQ8_0* dst) noexcept {
    if (!src || !dst || n <= 0 || (n % kQuantBlockSize) != 0 ||
        !all_finite(src, static_cast<size_t>(n))) {
        return false;
    }
    const int nb = n / kQuantBlockSize;
    for (int b = 0; b < nb; ++b) {
        const float* x = src + static_cast<size_t>(b) * kQuantBlockSize;
        float amax = 0.0f;
        for (int j = 0; j < kQuantBlockSize; ++j) {
            const float av = std::fabs(x[j]);
            if (av > amax) amax = av;
        }
        uint16_t dh = 0;
        if (!fp16_scale_from_f32(amax / 127.0f, dh)) return false;
    }
    for (int b = 0; b < nb; ++b) {
        const float* x = src + static_cast<size_t>(b) * kQuantBlockSize;
        float amax = 0.0f;
        for (int j = 0; j < kQuantBlockSize; ++j) {
            const float av = std::fabs(x[j]);
            if (av > amax) amax = av;
        }
        // Production xe2_ops.hpp quant32 uses FP32 d = amax/127 and inv = 1/d (NOT 1/d_fp16)
        // for quantization codes; d_fp16 is only the stored scale used at dequantization.
        const float d = amax / 127.0f;
        uint16_t dh = 0;
        (void)fp16_scale_from_f32(d, dh);
        const float d_h = fp16_to_fp32(dh);
        const float inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
        const float id = (d_h != 0.0f) ? inv : 0.0f;
        dst[b].d_f16 = dh;
        for (int j = 0; j < kQuantBlockSize; ++j) {
            float scaled = x[j] * id;
            if (!std::isfinite(scaled)) scaled = 0.0f;
            const float r = std::round(scaled);
            const float clamped = r < -127.0f ? -127.0f : (r > 127.0f ? 127.0f : r);
            dst[b].qs[j] = static_cast<int8_t>(static_cast<int>(clamped));
        }
    }
    return true;
}

inline void dequantize_q8_0(const BlockQ8_0* src, int n, float* dst) noexcept {
    if (!src || !dst || n <= 0) return;
    const int nb = n / kQuantBlockSize;
    for (int b = 0; b < nb; ++b) {
        const float d = fp16_to_fp32(src[b].d_f16);
        float* y = dst + static_cast<size_t>(b) * kQuantBlockSize;
        for (int j = 0; j < kQuantBlockSize; ++j) {
            y[j] = static_cast<float>(src[b].qs[j]) * d;
        }
    }
}

// KeepL0 policy with hybrid GDN + full-attention awareness.
// Qwen3.5 / Qwen4 3:1 GDN+Attn: full_attn_interval == 4, full-attention (KV) layers satisfy
// is_kv_layer(p, l) == ((l + 1) % full_attn_interval == 0), so KV layers are l=3,7,11,...
// and the first KV layer is l == 3 (NOT l == 0). Dense (interval == 1): KV layers are all l.
struct KeepL0Policy {
    int num_layers = 0;
    int n_kv_heads = 0;
    int head_dim = 0;
    float other_kv_bytes_per_elem = 1.0625f; // FP8=1.0, Q8_0=1.0625, Q4_0=0.5625
    int full_attn_interval = 1;              // 1=dense/full-attn, 4=3:1 GDN+Attn
    bool keep_l0_keys_fp16 = true;
};

// Exact hybrid KV-layer mask shared by ALL KeepL0 sizing/policy helpers.
inline bool is_kv_layer(const KeepL0Policy& p, int layer_idx) noexcept {
    if (p.full_attn_interval < 1 || layer_idx < 0 || layer_idx >= p.num_layers) return false;
    return ((layer_idx + 1) % p.full_attn_interval) == 0;
}

// Count of KV layers in [0, num_layers): floor(num_layers / full_attn_interval).
inline int kv_layer_count(const KeepL0Policy& p) noexcept {
    if (p.num_layers <= 0 || p.full_attn_interval < 1) return 0;
    return p.num_layers / p.full_attn_interval;
}

inline int first_kv_layer_index(const KeepL0Policy& p) noexcept {
    if (p.num_layers <= 0 || p.full_attn_interval < 1 || p.full_attn_interval > p.num_layers) return -1;
    return p.full_attn_interval - 1;
}

// Common structural validation for KeepL0 byte/ratio helpers.
inline bool valid_keep_l0_base(const KeepL0Policy& p) noexcept {
    if (p.num_layers <= 0 || p.n_kv_heads <= 0 || p.head_dim <= 0) return false;
    if (p.full_attn_interval < 1 || first_kv_layer_index(p) < 0) return false;
    if (!std::isfinite(p.other_kv_bytes_per_elem) || p.other_kv_bytes_per_elem < 0.0f) return false;
    return true;
}

inline bool is_key_fp16(const KeepL0Policy& p, int layer_idx) noexcept {
    if (!p.keep_l0_keys_fp16 || !valid_keep_l0_base(p)) return false;
    return layer_idx == first_kv_layer_index(p) && is_kv_layer(p, layer_idx);
}

// Per-token K bytes on the first KV layer (FP16 = 2 bytes/elem), exact integer math.
// Overflow or invalid dims -> 0 (use overload with out param for explicit status).
inline bool layer0_k_bytes_per_tok(const KeepL0Policy& p, size_t& out_bytes) noexcept {
    if (!valid_keep_l0_base(p)) return false;
    size_t elems = 0, bytes = 0;
    if (!mul_size_checked(static_cast<size_t>(p.n_kv_heads), static_cast<size_t>(p.head_dim), elems)) return false;
    if (!mul_size_checked(elems, 2u, bytes)) return false;
    out_bytes = bytes;
    return true;
}

inline size_t layer0_k_bytes_per_tok(const KeepL0Policy& p) noexcept {
    size_t out = 0;
    return layer0_k_bytes_per_tok(p, out) ? out : 0u;
}

// Decompose positive finite binary32 `v` (< 2) into exact integer fraction num / 2^shift.
inline bool decompose_small_f32(uint32_t u_bits, float v, uint64_t& num, uint32_t& shift) noexcept {
    const uint32_t exp = (u_bits >> 23) & 0xFFu;
    const uint32_t frac = u_bits & 0x007FFFFFu;
    if (exp == 0xFFu || v < 0.0f) return false;
    uint64_t m = 0;
    int32_t e2 = 0;
    if (exp == 0u) {
        m = frac;
        e2 = -149;
    } else {
        m = static_cast<uint64_t>(frac | 0x00800000u);
        e2 = static_cast<int32_t>(exp) - 127 - 23;
    }
    if (m == 0) { num = 0; shift = 0; return true; }
    while (e2 < 0 && (m & 1u) == 0u) { m >>= 1; ++e2; }
    if (e2 >= 0) {
        if (e2 > 62) return false;
        num = m << static_cast<uint32_t>(e2);
        shift = 0;
        return true;
    }
    const uint32_t s = static_cast<uint32_t>(-e2);
    if (s > 32u) return false; // pathological ultra-fine denominator: fail closed
    num = m;
    shift = s;
    return true;
}

// Exact extra K bytes per token for pinning first KV layer's K in FP16 instead of
// other_kv_bytes_per_elem, computed with integer arithmetic ONLY (zero FP32 byte math):
//   extra = ceil( (n_kv_heads * head_dim) * (2 - other_kv_bytes_per_elem) ).
inline bool extra_bytes_per_tok(const KeepL0Policy& p, size_t& out_bytes) noexcept {
    out_bytes = 0;
    if (!valid_keep_l0_base(p)) return false;
    if (!p.keep_l0_keys_fp16) return true; // KeepL0 off: 0 extra
    const float other = p.other_kv_bytes_per_elem;
    if (other >= 2.0f) return true;       // delta = 2 - other <= 0: 0 extra
    size_t elems = 0;
    if (!mul_size_checked(static_cast<size_t>(p.n_kv_heads), static_cast<size_t>(p.head_dim), elems)) {
        return false;
    }
    uint64_t b_num = 0;
    uint32_t s = 0;
    if (!decompose_small_f32(f32_to_u32(other), other, b_num, s)) return false;
    const uint64_t denom = 1ULL << s; // 2^s, 0 <= s <= 32
    const uint64_t delta_num = 2ULL * denom - b_num;

    // delta_num / 2^s = q_int + r / 2^s with q_int in {0, 1} and 0 <= r < 2^s.
    const uint64_t q_int = delta_num >> s;
    const uint64_t r = delta_num & (denom - 1ULL);

    // (elems * r) / 2^s = (elems >> s) * r + ((elems & (2^s - 1)) * r) / 2^s.
    // Here lo < 2^32 and r < 2^32, so lo * r < (2^32)^2 <= 2^64 (fits in uint64, zero overflow).
    const uint64_t hi = static_cast<uint64_t>(elems >> s);
    const uint64_t lo = static_cast<uint64_t>(elems) & (denom - 1ULL);
    if (r != 0 && hi > (std::numeric_limits<uint64_t>::max)() / r) return false;
    const uint64_t hi_prod = hi * r;
    const uint64_t lo_prod = lo * r;
    const uint64_t lo_div = lo_prod >> s;
    const uint64_t lo_rem = lo_prod & (denom - 1ULL);

    size_t out = 0;
    size_t acc = 0;
    if (!mul_size_checked(elems, static_cast<size_t>(q_int), out)) return false;
    if (hi_prod > (std::numeric_limits<size_t>::max)()) return false;
    if (!add_size_checked(out, static_cast<size_t>(hi_prod), acc)) return false;
    if (lo_div > (std::numeric_limits<size_t>::max)()) return false;
    if (!add_size_checked(acc, static_cast<size_t>(lo_div), out)) return false;
    if (lo_rem != 0) {
        if (!add_size_checked(out, 1u, acc)) return false;
        out = acc;
    }
    out_bytes = out;
    return true;
}

inline size_t extra_bytes_per_tok(const KeepL0Policy& p) noexcept {
    size_t out = 0;
    return extra_bytes_per_tok(p, out) ? out : 0u;
}

// Per-layer HC / checkpoint plane byte sizing: KeepL0 keeps K FP16 on first KV layer
// while V stays quantized (callers must never size K and V from one `q8_kv` bool).
struct LayerKvBytes {
    size_t k_bytes = 0, k_sc_bytes = 0, v_bytes = 0, v_sc_bytes = 0;
    bool ok = false;

    bool total_checked(size_t& out) const noexcept {
        out = 0;
        if (!ok) return false;
        size_t s1 = 0, s2 = 0, s3 = 0;
        if (!add_size_checked(k_bytes, k_sc_bytes, s1)) return false;
        if (!add_size_checked(v_bytes, v_sc_bytes, s2)) return false;
        if (!add_size_checked(s1, s2, s3)) return false;
        out = s3;
        return true;
    }

    size_t total() const noexcept {
        size_t out = 0;
        return total_checked(out) ? out : 0u;
    }
};

inline bool compute_hc_layer_bytes(const KeepL0Policy& p, int layer_idx,
                                  size_t pos, bool q8_kv, LayerKvBytes& out) noexcept {
    out = LayerKvBytes{};
    if (!valid_keep_l0_base(p)) return false;
    if (layer_idx < 0 || layer_idx >= p.num_layers) return false;
    if (!is_kv_layer(p, layer_idx)) {
        // Recurrent (GDN) layers have no KV planes: zero bytes, valid result.
        LayerKvBytes zero{};
        zero.ok = true;
        out = zero;
        return true;
    }
    if (q8_kv && (p.head_dim % kQuantBlockSize) != 0) return false;

    size_t elems_kv = 0, elems = 0;
    if (!mul_size_checked(static_cast<size_t>(p.n_kv_heads), static_cast<size_t>(p.head_dim), elems_kv)) return false;
    if (!mul_size_checked(pos, elems_kv, elems)) return false;

    const bool k_f16 = !q8_kv || is_key_fp16(p, layer_idx);
    const bool v_f16 = !q8_kv;
    LayerKvBytes tmp{};
    tmp.ok = true;
    size_t k_data = 0, k_sc = 0, v_data = 0, v_sc = 0;
    if (k_f16) {
        if (!mul_size_checked(elems, 2u, k_data)) return false;
    } else {
        k_data = elems;
        if (!mul_size_checked(elems / 32u, 2u, k_sc)) return false;
    }
    if (v_f16) {
        if (!mul_size_checked(elems, 2u, v_data)) return false;
    } else {
        v_data = elems;
        if (!mul_size_checked(elems / 32u, 2u, v_sc)) return false;
    }
    tmp.k_bytes = k_data;
    tmp.k_sc_bytes = k_sc;
    tmp.v_bytes = v_data;
    tmp.v_sc_bytes = v_sc;
    size_t total_check = 0;
    if (!tmp.total_checked(total_check)) return false;
    out = tmp;
    return true;
}

inline LayerKvBytes compute_hc_layer_bytes(const KeepL0Policy& p, int layer_idx,
                                          size_t pos, bool q8_kv) noexcept {
    LayerKvBytes out{};
    (void)compute_hc_layer_bytes(p, layer_idx, pos, q8_kv, out);
    return out;
}

// PRO-KV per-channel key mean (mu) workspace byte planner: one float per K channel
// (n_kv_heads * head_dim floats), independent of context/token position (0 B/tok growth).
inline bool mu_bytes(const KeepL0Policy& p, size_t ctx_tokens, size_t& out_bytes) noexcept {
    (void)ctx_tokens;
    out_bytes = 0;
    if (!valid_keep_l0_base(p)) return false;
    size_t elems = 0;
    if (!mul_size_checked(static_cast<size_t>(p.n_kv_heads), static_cast<size_t>(p.head_dim), elems)) return false;
    return mul_size_checked(elems, sizeof(float), out_bytes);
}

inline size_t mu_bytes(const KeepL0Policy& p, size_t ctx_tokens) noexcept {
    size_t out = 0;
    return mu_bytes(p, ctx_tokens, out) ? out : 0u;
}

inline bool mode_allowed(bool want_lossless, bool q8_kv, bool prokv_quant_active) noexcept {
    return !(want_lossless && (q8_kv || prokv_quant_active));
}

inline bool ptr_aligned_for_kv(uintptr_t addr, bool is_f16) noexcept {
    return (addr % (is_f16 ? 16u : 8u)) == 0u;
}

// Pre-RoPE per-channel mean of keys over [0, n_rows): FP32 accumulation, fail-closed on
// non-finite inputs OR non-finite intermediate sums. Two-pass preflight guarantees mu_out
// is NEVER partially modified on failure. mu_out has `head_dim` floats.
inline bool compute_pre_rope_mean_f32(const float* k_rows, int n_rows, int row_stride,
                                     int head_dim, float* mu_out) noexcept {
    if (!k_rows || !mu_out || n_rows <= 0 || head_dim <= 0 || row_stride < head_dim) return false;
    // Preflight pass 1: every input element finite.
    for (int t = 0; t < n_rows; ++t) {
        const float* kr = k_rows + static_cast<size_t>(t) * static_cast<size_t>(row_stride);
        for (int c = 0; c < head_dim; ++c) {
            if (!std::isfinite(kr[c])) return false;
        }
    }
    // Preflight pass 2: every column's exact sequential FP32 sum is finite.
    for (int c = 0; c < head_dim; ++c) {
        float sum = 0.0f;
        for (int t = 0; t < n_rows; ++t) {
            sum += k_rows[static_cast<size_t>(t) * static_cast<size_t>(row_stride) + c];
            if (!std::isfinite(sum)) return false;
        }
    }
    const float inv_n = 1.0f / static_cast<float>(n_rows);
    for (int c = 0; c < head_dim; ++c) {
        float sum = 0.0f;
        for (int t = 0; t < n_rows; ++t) {
            sum += k_rows[static_cast<size_t>(t) * static_cast<size_t>(row_stride) + c];
        }
        mu_out[c] = sum * inv_n;
    }
    return true;
}

// In-place pre-RoPE mean subtraction on one key row (strictly BEFORE RoPE is applied).
// Preflights full row + mu finiteness and subtraction finiteness before writing anything.
inline bool subtract_pre_rope_mean_f32(float* k_row, const float* mu, int head_dim) noexcept {
    if (!k_row || !mu || head_dim <= 0) return false;
    for (int c = 0; c < head_dim; ++c) {
        if (!std::isfinite(k_row[c]) || !std::isfinite(mu[c])) return false;
        if (!std::isfinite(k_row[c] - mu[c])) return false;
    }
    for (int c = 0; c < head_dim; ++c) {
        k_row[c] -= mu[c];
    }
    return true;
}

// Form B inverse-free attention score bias: dot(q_post_rot[t_q], R(t)mu). The R(t)mu
// rotation is folded once per key or into a precomputed rotated-mu cache; NO R(-t) inverse.
inline float inverse_free_score_bias_f32(const float* q_post, const float* mu_rot,
                                        int head_dim) noexcept {
    float acc = 0.0f;
    for (int c = 0; c < head_dim; ++c) acc += q_post[c] * mu_rot[c];
    return acc;
}

// NeoX (i, i + rope_dim/2), interleaved (2i, 2i+1) and partial RoPE (rope_dim <= head_dim).
// Dimensions [rope_dim, head_dim) are unrotated. Pure FP32 overload for device code.
inline void apply_rope_f32(const float* src, float* dst, int head_dim, int rope_dim,
                          int pos, float theta, bool neox, float sign = 1.0f) noexcept {
    for (int i = 0; i < head_dim; ++i) dst[i] = src[i];
    if (rope_dim <= 0 || rope_dim > head_dim || (rope_dim % 2) != 0) return;
    const int half = rope_dim / 2;
    for (int i = 0; i < half; ++i) {
        const float freq = std::pow(theta, -2.0f * static_cast<float>(i) / static_cast<float>(rope_dim));
        const float ang = sign * static_cast<float>(pos) * freq;
        const float c = std::cos(ang);
        const float s = std::sin(ang);
        const int i0 = neox ? i : (2 * i);
        const int i1 = neox ? (i + half) : (2 * i + 1);
        const float x0 = src[i0];
        const float x1 = src[i1];
        dst[i0] = x0 * c - x1 * s;
        dst[i1] = x0 * s + x1 * c;
    }
}

#ifndef __SYCL_DEVICE_ONLY__
// Host-only FP64 reference helpers (never compiled into device kernels).
inline void apply_rope_f64(const double* src, double* dst, int head_dim, int rope_dim,
                          int pos, double theta, bool neox, double sign = 1.0) {
    for (int i = 0; i < head_dim; ++i) dst[i] = src[i];
    if (rope_dim <= 0 || rope_dim > head_dim || (rope_dim % 2) != 0) return;
    const int half = rope_dim / 2;
    for (int i = 0; i < half; ++i) {
        const double freq = std::pow(theta, -2.0 * static_cast<double>(i) / static_cast<double>(rope_dim));
        const double ang = sign * static_cast<double>(pos) * freq;
        const double c = std::cos(ang);
        const double s = std::sin(ang);
        const int i0 = neox ? i : (2 * i);
        const int i1 = neox ? (i + half) : (2 * i + 1);
        const double x0 = src[i0];
        const double x1 = src[i1];
        dst[i0] = x0 * c - x1 * s;
        dst[i1] = x0 * s + x1 * c;
    }
}

// Exact KeepL0 KV capacity ratio (bytes without KeepL0 / bytes with KeepL0, per-token):
// Derived from the SAME hybrid KV-layer mask (kv_layer_count KV layers, NOT num_layers!):
//   base  = (kv_layer_count * 2 * n_kv_heads * head_dim) * other_kv_bytes_per_elem
//   ratio = base / (base + extra_bytes_per_tok)
inline bool capacity_ratio(const KeepL0Policy& p, double& out_ratio) noexcept {
    out_ratio = 0.0;
    if (!valid_keep_l0_base(p)) return false;
    const int n_kv_layers = kv_layer_count(p);
    if (n_kv_layers <= 0) return false;

    size_t elems = 0, kv_elems_all = 0;
    if (!mul_size_checked(static_cast<size_t>(p.n_kv_heads), static_cast<size_t>(p.head_dim), elems)) return false;
    if (!mul_size_checked(elems, 2u, kv_elems_all)) return false; // K + V elements per KV layer per token
    if (!mul_size_checked(kv_elems_all, static_cast<size_t>(n_kv_layers), kv_elems_all)) return false;

    size_t extra_bytes = 0;
    if (!extra_bytes_per_tok(p, extra_bytes)) return false;
    if (p.other_kv_bytes_per_elem == 0.0f || extra_bytes == 0) {
        // Zero base bytes or zero extra: ratio 1 when extra==0 and base>0.
        if (extra_bytes == 0 && p.other_kv_bytes_per_elem > 0.0f) { out_ratio = 1.0; return true; }
        return false;
    }

    // Common exact dyadic denominator 2^b_shift: base = base_num / 2^b_shift (exact integer).
    uint64_t b_num = 0;
    uint32_t b_shift = 0;
    if (p.other_kv_bytes_per_elem < 2.0f) {
        if (!decompose_small_f32(f32_to_u32(p.other_kv_bytes_per_elem), p.other_kv_bytes_per_elem,
                                 b_num, b_shift)) return false;
    } else {
        out_ratio = 1.0; // other >= 2 => delta <= 0 => extra == 0 (handled above); unreachable
        return true;
    }
    size_t base_num = 0;
    if (b_num > (std::numeric_limits<size_t>::max)() || b_num > (std::numeric_limits<size_t>::max)() / kv_elems_all) return false;
    if (!mul_size_checked(kv_elems_all, static_cast<size_t>(b_num), base_num)) return false;
    const size_t den_mult = static_cast<size_t>(1ULL << b_shift);
    if (extra_bytes > (std::numeric_limits<size_t>::max)() / den_mult) return false;
    const size_t extra_num = extra_bytes * den_mult;
    size_t total_num = 0;
    if (!add_size_checked(base_num, extra_num, total_num)) return false;
    if (base_num == 0 || total_num == 0) return false;
    out_ratio = static_cast<double>(base_num) / static_cast<double>(total_num);
    return true;
}

inline double capacity_ratio(const KeepL0Policy& p) noexcept {
    double out = 0.0;
    return capacity_ratio(p, out) ? out : std::numeric_limits<double>::quiet_NaN();
}

inline bool cosine_similarity_f64(const double* a, const double* b, size_t n, double& out_cos) noexcept {
    out_cos = std::numeric_limits<double>::quiet_NaN();
    if (!a || !b || n == 0) return false;
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return false;
        dot += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
    }
    if (!std::isfinite(dot) || !std::isfinite(na) || !std::isfinite(nb) || na <= 0.0 || nb <= 0.0) return false;
    const double denom = std::sqrt(na * nb);
    if (!std::isfinite(denom) || denom <= 0.0) return false;
    const double c = dot / denom;
    if (!std::isfinite(c)) return false;
    out_cos = c;
    return true;
}

inline double sqnr_db(double sig, double err) noexcept {
    if (!std::isfinite(sig) || !std::isfinite(err) || sig < 0.0 || err < 0.0) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (err == 0.0) return 120.0;
    if (sig == 0.0) return 0.0;
    return 10.0 * std::log10(sig / err);
}
#endif // __SYCL_DEVICE_ONLY__

} // namespace b70::pro_kv
