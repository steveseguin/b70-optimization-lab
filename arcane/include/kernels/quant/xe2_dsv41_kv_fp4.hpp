#pragma once
// Wave-31 Phase 1: standalone exact-890 SoA FP4 KV quant/dequant for DeepSeek V4.1.
// No Arcane umbrella/runtime header is included. The host reference needs only C++20;
// the Xe2 implementation uses ESIMD and is excluded for B70_SHARED_HOST_ONLY/B70_XE_LPG.

#if !defined(B70_SHARED_HOST_ONLY)
#include <sycl/sycl.hpp>
#if !defined(B70_XE_LPG)
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#endif
#endif

#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <type_traits>
#include <utility>

namespace b70::dsv41_kv_fp4 {

#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)
namespace es = sycl::ext::intel::esimd;
#endif

inline constexpr int kCompDims = 512;
inline constexpr int kIdxDims = 128;
inline constexpr int kCompDataBytes = 256;
inline constexpr int kCompScaleBytes = 32;
inline constexpr int kIdxDataBytes = 64;
inline constexpr int kIdxScaleBytes = 4;
inline constexpr int kFp4RowBytes = 356;
inline constexpr int kCompBlocks = kCompDims / 16;
inline constexpr int kIdxBlocks = kIdxDims / 32;
inline constexpr float kE2m1Scale = 32768.0f;
inline constexpr float kNvfp4Max = 2688.0f;
static_assert(kFp4RowBytes == kCompDataBytes + kCompScaleBytes + kIdxDataBytes + kIdxScaleBytes);
static_assert(kCompBlocks == 32 && kIdxBlocks == 4);

constexpr size_t align64(size_t x) { return (x + 63u) & ~size_t(63u); }

// One padding decision per cache/plane, never a 17-byte or padded row stride.
// The three inter-plane gaps total at most 189 bytes; total_bytes excludes tail padding.
struct Fp4SlabLayout {
    size_t rows;
    size_t comp_data_offset;
    size_t comp_scale_offset;
    size_t idx_data_offset;
    size_t idx_scale_offset;
    size_t total_bytes;
    size_t padding_bytes;

    explicit constexpr Fp4SlabLayout(size_t n)
        : rows(n), comp_data_offset(0), comp_scale_offset(align64(n * kCompDataBytes)),
          idx_data_offset(align64(comp_scale_offset + n * kCompScaleBytes)),
          idx_scale_offset(align64(idx_data_offset + n * kIdxDataBytes)),
          total_bytes(idx_scale_offset + n * kIdxScaleBytes),
          padding_bytes(total_bytes - n * size_t(kFp4RowBytes)) {}
};

inline const uint8_t* comp_data(const uint8_t* slab, const Fp4SlabLayout& l, size_t row) {
    return slab + l.comp_data_offset + row * kCompDataBytes;
}
inline uint8_t* comp_data(uint8_t* slab, const Fp4SlabLayout& l, size_t row) {
    return slab + l.comp_data_offset + row * kCompDataBytes;
}
inline const uint8_t* comp_scales(const uint8_t* slab, const Fp4SlabLayout& l, size_t row) {
    return slab + l.comp_scale_offset + row * kCompScaleBytes;
}
inline uint8_t* comp_scales(uint8_t* slab, const Fp4SlabLayout& l, size_t row) {
    return slab + l.comp_scale_offset + row * kCompScaleBytes;
}
inline const uint8_t* idx_data(const uint8_t* slab, const Fp4SlabLayout& l, size_t row) {
    return slab + l.idx_data_offset + row * kIdxDataBytes;
}
inline uint8_t* idx_data(uint8_t* slab, const Fp4SlabLayout& l, size_t row) {
    return slab + l.idx_data_offset + row * kIdxDataBytes;
}
inline const uint32_t* idx_scales(const uint8_t* slab, const Fp4SlabLayout& l, size_t row) {
    return reinterpret_cast<const uint32_t*>(slab + l.idx_scale_offset + row * kIdxScaleBytes);
}
inline uint32_t* idx_scales(uint8_t* slab, const Fp4SlabLayout& l, size_t row) {
    return reinterpret_cast<uint32_t*>(slab + l.idx_scale_offset + row * kIdxScaleBytes);
}

inline float f32_from_bits(uint32_t u) {
#if defined(__SYCL_DEVICE_ONLY__)
    return sycl::bit_cast<float>(u);
#else
    return std::bit_cast<float>(u);
#endif
}
inline uint32_t f32_bits(float x) {
#if defined(__SYCL_DEVICE_ONLY__)
    return sycl::bit_cast<uint32_t>(x);
#else
    return std::bit_cast<uint32_t>(x);
#endif
}

// Exact binary16 -> binary32, including signed zero and subnormals. No host SYCL dependency.
inline float half_to_float(uint16_t h) {
    const uint32_t sign = uint32_t(h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 31u, m = h & 1023u;
    if (e == 0) {
        if (!m) return f32_from_bits(sign);
        int unbiased = -14;
        while (!(m & 1024u)) { m <<= 1; --unbiased; }
        m &= 1023u;
        return f32_from_bits(sign | (uint32_t(unbiased + 127) << 23) | (m << 13));
    }
    if (e == 31) return f32_from_bits(sign | 0x7f800000u | (m << 13));
    return f32_from_bits(sign | ((e + 112u) << 23) | (m << 13));
}

// FP16 subnormal E2M1 unpack lifted from the existing Xe2 MXFP4/NVFP4 paths.
// XOR composes disjoint fields and avoids an OR/funnel-shift pattern in ocloc.
inline uint16_t e2m1_half_bits(uint32_t code) {
    return uint16_t(((code & 7u) << 9) ^ ((code & 8u) << 12));
}
inline float e2m1_value(uint32_t code) {
    return half_to_float(e2m1_half_bits(code)) * kE2m1Scale;
}

// This is the repository's ggml_e8m0_to_fp32_half convention: code 127 is 0.5.
// Every code, including 0xFF, produces a finite scale (0xFF is never emitted by quant).
inline float e8m0_to_float(uint32_t x) {
    x &= 255u;
    const uint32_t bits = x < 2u ? (0x00200000u << x) : ((x - 1u) << 23);
    return f32_from_bits(bits);
}

// UE4M3 bit 7 is ignored; 0x7F (and therefore 0xFF) is the repository's zero guard.
inline float ue4m3_to_float(uint32_t sc) {
    sc &= 0x7fu;
    const uint32_t hb = (sc << 7) & 0x3f80u;
    const float d = half_to_float(uint16_t(hb)) * 0x1p22f;
    return sc == 0x7fu ? 0.0f : d;
}
// Full UE4M3 scale (maximum 448) for standard E2M1 {0,.5,1,...,6}. The existing
// NVFP4 table is twice as large and pairs with a half-scale UE4M3 decode, so the
// raw-half product below likewise needs a factor of two. Both forms reconstruct
// exactly the same values.
inline float ue4m3_value(uint32_t sc) { return ue4m3_to_float(sc) * (2.0f / kE2m1Scale); }

// Integer forms of the two decoders above, without subnormal FP16 arithmetic (SIMT readers):
// |e2m1_value(c)| == e2m1_units(c) and ue4m3_to_float(s) == 32 * ue4m3_units(s), both exact.
inline uint32_t e2m1_units(uint32_t code) {
    const uint32_t e = (code >> 1) & 3u, m = code & 1u;
    return e ? (2u + m) << (e - 1u) : m;
}
inline uint32_t ue4m3_units(uint32_t sc) {
    sc &= 0x7fu;
    const uint32_t e = sc >> 3, m = sc & 7u;
    return sc == 0x7fu ? 0u : (e ? (8u + m) << (e - 1u) : m);
}
// One value of a latent block (exact in FP16) and of an index block (before its rounding to FP16).
inline float comp_code_value(uint32_t code, uint32_t sc) {
    const float mag = float(int32_t(e2m1_units(code) * ue4m3_units(sc))) * (32.0f / kE2m1Scale);
    return f32_from_bits(f32_bits(mag) ^ ((code & 8u) << 28));
}
inline float idx_code_value(uint32_t code, uint32_t sc) {
    const float mag = float(int32_t(e2m1_units(code))) * e8m0_to_float(sc);
    return f32_from_bits(f32_bits(mag) ^ ((code & 8u) << 28));
}

// Round finite positive values to nearest-even UE4M3. 0x7F is reserved, so values
// rounding past code 126 saturate at 448. NaN maps to zero; infinity saturates.
inline uint8_t ue4m3_encode(float x) {
    uint32_t u = f32_bits(x);
    const uint32_t a = u & 0x7fffffffu;
    if (a > 0x7f800000u) return 0; // NaN
    if (a == 0x7f800000u) return 126;
    if (!a) return 0; // either signed zero
    u = a;
    const uint32_t ef = (u >> 23) & 255u;
    if (ef < 121u) { // below 2^-6: UE4M3 subnormal, quantum 2^-9
        const float y = f32_from_bits(u) * 512.0f;
        if (y <= 0.0f) return 0;
        const uint32_t base = uint32_t(y);
        const float frac = y - float(base);
        uint32_t code = base + (frac > 0.5f || (frac == 0.5f && (base & 1u)));
        if (code > 8u) code = 8u;
        return uint8_t(code);
    }
    const int e = int(ef) - 127;
    const uint32_t encoded_e = uint32_t(e + 7);
    const uint32_t sig = u & 0x7fffffu;
    const uint32_t mant = sig >> 20, rem = sig & 0xfffffu;
    const uint32_t up = rem > 0x80000u || (rem == 0x80000u && (mant & 1u));
    uint32_t code = encoded_e * 8u + mant + up;
    if (code > 126u) code = 126u;
    return uint8_t(code);
}

// Floor(log2(amax/6)) in the repository E8M0-half domain. This keeps finite
// index values within the E2M1 range. Codes are clamped to 0..254, never NaN 0xFF.
inline uint8_t e8m0_encode_floor(float x) {
    const uint32_t a = f32_bits(x) & 0x7fffffffu;
    if (a > 0x7f800000u || !a) return 0; // NaN/zero
    if (a == 0x7f800000u) return 254;
    const uint32_t ef = (a >> 23) & 255u;
    if (ef == 0) return a >= 0x00400000u ? 1 : 0; // upper subnormals round to code 1
    const uint32_t code = ef + 1u;
    return uint8_t(code < 1u ? 1u : (code > 254u ? 254u : code));
}

// Nearest-even E2M1 magnitude. NaN is +0, infinities saturate, negative zero is kept.
inline uint8_t e2m1_encode(float x, float scale) {
    const uint32_t bits = f32_bits(x), sign = (bits >> 28) & 8u;
    const uint32_t a = bits & 0x7fffffffu;
    if (a > 0x7f800000u) return 0; // NaN
    if (a == 0x7f800000u) return uint8_t(7u | sign); // Inf saturates (avoid +Inf <= 5*d overflow at sc==254)
    if (!(scale > 0.0f)) return uint8_t(sign);
    const float mag = f32_from_bits(a);
    uint32_t code;
    if (mag <= 0.25f * scale) code = 0;
    else if (mag < 0.75f * scale) code = 1;
    else if (mag <= 1.25f * scale) code = 2; // 0.75 and 1.25 round to even code 2
    else if (mag < 1.75f * scale) code = 3;
    else if (mag <= 2.5f * scale) code = 4;  // 1.75 and 2.5 round to even code 4
    else if (mag < 3.5f * scale) code = 5;
    else if (mag <= 5.0f * scale) code = 6;  // 3.5 and 5 round to even code 6
    else code = 7;
    return uint8_t(code | sign);
}

inline float block_amax(float x, float a) {
    const uint32_t ax = f32_bits(x) & 0x7fffffffu;
    if (ax > 0x7f800000u) return a; // ignore NaN when finding the scale
    return f32_from_bits(ax) > a ? f32_from_bits(ax) : a;
}

template<class X>
inline void quant_comp_block_values(const X& x, uint8_t* data, uint8_t* scale) {
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) amax = block_amax(float(x[i]), amax);
    const uint8_t sc = ue4m3_encode(amax / 6.0f);
    const float d = ue4m3_value(sc);
    uint64_t packed = 0;
#pragma unroll
    for (int i = 0; i < 16; ++i) packed |= uint64_t(e2m1_encode(float(x[i]), d)) << (4 * i);
#if defined(__SYCL_DEVICE_ONLY__)
    *reinterpret_cast<uint64_t*>(data) = packed;
#else
    std::memcpy(data, &packed, sizeof packed);
#endif
    *scale = sc;
}

template<class X>
inline void quant_idx_block_values(const X& x, uint8_t* data, uint8_t* scale) {
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 32; ++i) amax = block_amax(float(x[i]), amax);
    const uint8_t sc = e8m0_encode_floor(amax / 6.0f);
    const float d = 2.0f * e8m0_to_float(sc); // standard E2M1 thresholds; stored scale is E8M0-half
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        uint32_t packed = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int i = w * 8 + j;
            packed |= uint32_t(e2m1_encode(float(x[i]), d)) << (4 * j);
        }
#if defined(__SYCL_DEVICE_ONLY__)
        reinterpret_cast<uint32_t*>(data)[w] = packed;
#else
        std::memcpy(data + 4 * w, &packed, sizeof packed);
#endif
    }
    *scale = sc;
}

template<class Y>
inline void dequant_comp_block_values(const uint8_t* data, uint8_t sc, Y&& y) {
    const float d = ue4m3_to_float(sc);
#if defined(__SYCL_DEVICE_ONLY__) && !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)
    if constexpr (!std::is_pointer_v<std::remove_reference_t<Y>>) {
        const auto* words = reinterpret_cast<const uint32_t*>(data);
        es::simd<uint32_t, 16> w, sh(0, 4);
        w.template select<8, 1>(0) = words[0];
        w.template select<8, 1>(8) = words[1];
        sh.template select<8, 1>(8) = sh.template select<8, 1>(8) - 32u;
        const auto code = (w >> sh) & 15u;
        auto hb = es::convert<uint16_t>(((code & 7u) << 9) ^ ((code & 8u) << 12));
        const es::simd<float, 16> v(hb.template bit_cast_view<sycl::half>());
        y = v * d;
    } else
#endif
    {
        uint64_t packed;
#if !defined(__SYCL_DEVICE_ONLY__)
        std::memcpy(&packed, data, sizeof packed);
#else
        packed = *reinterpret_cast<const uint64_t*>(data);
#endif
#pragma unroll
        for (int i = 0; i < 16; ++i)
            y[i] = half_to_float(e2m1_half_bits(uint32_t(packed >> (4 * i)) & 15u)) * d;
    }
}

template<class Y>
inline void dequant_idx_block_values(const uint8_t* data, uint8_t sc, Y&& y) {
    const float d = e8m0_to_float(sc);
#if defined(__SYCL_DEVICE_ONLY__) && !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)
    if constexpr (!std::is_pointer_v<std::remove_reference_t<Y>>) {
        const auto* words = reinterpret_cast<const uint32_t*>(data);
        es::simd<uint32_t, 32> w, sh(0, 4);
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            w.template select<8, 1>(g * 8) = words[g];
            sh.template select<8, 1>(g * 8) = sh.template select<8, 1>(g * 8) - uint32_t(g * 32);
        }
        const auto code = (w >> sh) & 15u;
        auto hb = es::convert<uint16_t>(((code & 7u) << 9) ^ ((code & 8u) << 12));
        const es::simd<float, 32> v(hb.template bit_cast_view<sycl::half>());
        y = (v * kE2m1Scale) * d;
    } else
#endif
    {
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            uint32_t packed;
#if !defined(__SYCL_DEVICE_ONLY__)
            std::memcpy(&packed, data + 4 * w, sizeof packed);
#else
            packed = reinterpret_cast<const uint32_t*>(data)[w];
#endif
#pragma unroll
            for (int j = 0; j < 8; ++j) y[w * 8 + j] = e2m1_value((packed >> (4 * j)) & 15u) * d;
        }
    }
}

// CPU reference. Source is the exact binary16 commit_source row, comp then index.
inline void quant_row(const uint16_t* src, uint8_t* slab, const Fp4SlabLayout& l, size_t row) {
    for (int b = 0; b < kCompBlocks; ++b) {
        float x[16];
        for (int i = 0; i < 16; ++i) x[i] = half_to_float(src[row * (kCompDims + kIdxDims) + b * 16 + i]);
        quant_comp_block_values(x, comp_data(slab, l, row) + b * 8, comp_scales(slab, l, row) + b);
    }
    const uint16_t* isrc = src + row * (kCompDims + kIdxDims) + kCompDims;
    uint32_t scales = 0;
    for (int b = 0; b < kIdxBlocks; ++b) {
        float x[32];
        for (int i = 0; i < 32; ++i) x[i] = half_to_float(isrc[b * 32 + i]);
        uint8_t sc = 0;
        quant_idx_block_values(x, idx_data(slab, l, row) + b * 16, &sc);
        scales |= uint32_t(sc) << (8 * b);
    }
    *idx_scales(slab, l, row) = scales;
}

inline void dequant_row(const uint8_t* slab, const Fp4SlabLayout& l, size_t row, float* comp, float* idx) {
    for (int b = 0; b < kCompBlocks; ++b)
        dequant_comp_block_values(comp_data(slab, l, row) + b * 8, comp_scales(slab, l, row)[b], comp + b * 16);
    const uint32_t scales = *idx_scales(slab, l, row);
    for (int b = 0; b < kIdxBlocks; ++b)
        dequant_idx_block_values(idx_data(slab, l, row) + b * 16, uint8_t(scales >> (8 * b)), idx + b * 32);
}

#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)
using hf = sycl::half;

inline auto grf128() {
    return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
}

// Positive binary32 bits have the same ordering as their values. NaNs become zero before
// these trees, exactly matching block_amax's rule of ignoring NaN elements.
ESIMD_INLINE es::simd<uint32_t, 4> max16x4(es::simd<uint32_t, 64> v) SYCL_ESIMD_FUNCTION {
    auto a = es::max(v.template select<32, 2>(0).read(), v.template select<32, 2>(1).read());
    auto b = es::max(a.template select<16, 2>(0).read(), a.template select<16, 2>(1).read());
    auto c = es::max(b.template select<8, 2>(0).read(), b.template select<8, 2>(1).read());
    return es::max(c.template select<4, 2>(0).read(), c.template select<4, 2>(1).read());
}
ESIMD_INLINE es::simd<uint32_t, 2> max32x2(es::simd<uint32_t, 64> v) SYCL_ESIMD_FUNCTION {
    auto a = es::max(v.template select<32, 2>(0).read(), v.template select<32, 2>(1).read());
    auto b = es::max(a.template select<16, 2>(0).read(), a.template select<16, 2>(1).read());
    auto c = es::max(b.template select<8, 2>(0).read(), b.template select<8, 2>(1).read());
    auto d = es::max(c.template select<4, 2>(0).read(), c.template select<4, 2>(1).read());
    return es::max(d.template select<2, 2>(0).read(), d.template select<2, 2>(1).read());
}

template<int N>
ESIMD_INLINE es::simd<uint32_t, N> abs_no_nan(es::simd<float, N> x) SYCL_ESIMD_FUNCTION {
    es::simd<uint32_t, N> a = x.template bit_cast_view<uint32_t>() & 0x7fffffffu;
    a.merge(0u, a > 0x7f800000u);
    return a;
}

// Bit-exact vector form of ue4m3_encode. The subnormal branch is integer
// round-to-nearest-even of significand * 2^-shift, not a float-to-int conversion.
template<int N>
ESIMD_INLINE es::simd<uint32_t, N> ue4m3_encode_esimd(es::simd<uint32_t, N> amax_bits)
    SYCL_ESIMD_FUNCTION {
    es::simd<float, N> y = amax_bits.template bit_cast_view<float>() / 6.0f;
    const es::simd<uint32_t, N> a = y.template bit_cast_view<uint32_t>() & 0x7fffffffu;
    const es::simd<uint32_t, N> ef = (a >> 23) & 255u;
    const es::simd<uint32_t, N> sig = a & 0x7fffffu;
    const es::simd<uint32_t, N> mant = sig >> 20, rem = sig & 0xfffffu;
    es::simd<uint32_t, N> normal_up = 0u;
    normal_up.merge(1u, (rem > 0x80000u) | ((rem == 0x80000u) & ((mant & 1u) != 0u)));
    es::simd<uint32_t, N> code = es::min((ef - 120u) * 8u + mant + normal_up, 126u);
    code.merge(126u, a == 0x7f800000u);
    code.merge(0u, (a == 0u) | (a > 0x7f800000u));
    es::simd<uint32_t, N> sub_flag = 0u;
    sub_flag.merge(1u, ef < 121u);
    if (es::reduce<uint32_t>(sub_flag, std::plus<>{}) == 0u) return code;

    es::simd<uint32_t, N> sh = 24u;
    sh.merge(141u - ef, (ef >= 117u) & (ef < 121u));
    const es::simd<uint32_t, N> m = sig ^ 0x800000u;
    const es::simd<uint32_t, N> base = m >> sh;
    const es::simd<uint32_t, N> sub_rem = m & ((1u << sh) - 1u);
    const es::simd<uint32_t, N> half = 1u << (sh - 1u);
    es::simd<uint32_t, N> sub_up = 0u;
    sub_up.merge(1u, (sub_rem > half) | ((sub_rem == half) & ((base & 1u) != 0u)));
    es::simd<uint32_t, N> sub = es::min(base + sub_up, 8u);
    sub.merge(0u, ef < 117u);
    code.merge(sub, ef < 121u);
    code.merge(126u, a == 0x7f800000u);
    code.merge(0u, (a == 0u) | (a > 0x7f800000u));
    return code;
}

template<int N>
ESIMD_INLINE es::simd<uint32_t, N> e8m0_encode_esimd(es::simd<uint32_t, N> amax_bits)
    SYCL_ESIMD_FUNCTION {
    es::simd<float, N> y = amax_bits.template bit_cast_view<float>() / 6.0f;
    const es::simd<uint32_t, N> a = y.template bit_cast_view<uint32_t>() & 0x7fffffffu;
    const es::simd<uint32_t, N> ef = (a >> 23) & 255u;
    es::simd<uint32_t, N> code = es::min(ef + 1u, 254u);
    code.merge(1u, (ef == 0u) & (a >= 0x00400000u));
    code.merge(0u, (ef == 0u) & (a < 0x00400000u));
    code.merge(254u, a == 0x7f800000u);
    code.merge(0u, (a == 0u) | (a > 0x7f800000u));
    return code;
}

template<int N>
ESIMD_INLINE es::simd<float, N> ue4m3_raw_scale_esimd(es::simd<uint32_t, N> sc)
    SYCL_ESIMD_FUNCTION {
    const es::simd<uint32_t, N> hb = ((sc & 0x7fu) << 7) & 0x3f80u;
    es::simd<uint16_t, N> h16 = es::convert<uint16_t>(hb);
    const es::simd<float, N> d = es::simd<float, N>(h16.template bit_cast_view<hf>()) * 0x1p22f;
    es::simd<float, N> out = d;
    out.merge(0.0f, (sc & 0x7fu) == 0x7fu);
    return out;
}

template<int N>
ESIMD_INLINE es::simd<float, N> e8m0_scale_esimd(es::simd<uint32_t, N> sc) SYCL_ESIMD_FUNCTION {
    es::simd<uint32_t, N> bits = (sc - 1u) << 23;
    bits.merge(0x00200000u << (sc & 1u), sc < 2u);
    return bits.template bit_cast_view<float>();
}

template<int N>
ESIMD_INLINE es::simd<uint32_t, N> e2m1_codes_esimd(es::simd<uint32_t, N> bits, float d)
    SYCL_ESIMD_FUNCTION {
    es::simd<uint32_t, N> a = bits & 0x7fffffffu;
    const es::simd<float, N> mag = a.template bit_cast_view<float>();
    es::simd<uint32_t, N> code = 7u;
    code.merge(6u, mag <= 5.0f * d);
    code.merge(5u, mag < 3.5f * d);
    code.merge(4u, mag <= 2.5f * d);
    code.merge(3u, mag < 1.75f * d);
    code.merge(2u, mag <= 1.25f * d);
    code.merge(1u, mag < 0.75f * d);
    code.merge(0u, mag <= 0.25f * d);
    code.merge(7u, a == 0x7f800000u);
    code.merge(0u, (a > 0x7f800000u) | (d <= 0.0f));
    es::simd<uint32_t, N> sign = (bits >> 28) & 8u;
    sign.merge(0u, a > 0x7f800000u);
    return code ^ sign;
}

template<int N>
ESIMD_INLINE es::simd<uint8_t, N / 2> pack_e2m1(es::simd<uint32_t, N> code) SYCL_ESIMD_FUNCTION {
    const auto packed = code.template select<N / 2, 2>(0) ^ (code.template select<N / 2, 2>(1) << 4);
    return es::convert<uint8_t>(packed);
}

// Each packed byte becomes one dword containing two adjacent raw FP16 values.
// The four fields are disjoint, so XOR composes them without a LUT or funnel shift.
template<int N>
ESIMD_INLINE es::simd<hf, N> unpack_e2m1_half(const uint8_t* data) SYCL_ESIMD_FUNCTION {
    constexpr auto a4 = es::properties{es::alignment<4>};
    auto words = es::block_load<uint32_t, N / 8>(reinterpret_cast<const uint32_t*>(data), a4);
    const es::simd<uint32_t, N / 2> bytes = es::convert<uint32_t>(words.template bit_cast_view<uint8_t>().read());
    es::simd<uint32_t, N / 2> pair = ((bytes & 0x07u) << 9) ^ ((bytes & 0x08u) << 12) ^
                                     ((bytes & 0x70u) << 21) ^ ((bytes & 0x80u) << 24);
    return pair.template bit_cast_view<hf>();
}

// Track A reusable row quantizers: ten 128-byte source loads and seven stores per full row.
// Src is hf, or float for rows that are not stored as FP16 first; those are rounded to FP16 here, so equal codes.
template<class Src>
ESIMD_INLINE void quant_comp_row_esimd(const Src* src512, uint8_t* comp_data256, uint8_t* comp_scale32)
    SYCL_ESIMD_FUNCTION {
    constexpr auto a16 = es::properties{es::alignment<16>};
    constexpr auto a4 = es::properties{es::alignment<sizeof(Src)>};
    es::simd<uint32_t, 32> scales;
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        es::simd<uint32_t, 16> packed;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const es::simd<hf, 64> hv(es::block_load<Src, 64>(src512 + g * 128 + h * 64, a4));
            es::simd<float, 64> x(hv);
            es::simd<uint32_t, 64> bits = x.template bit_cast_view<uint32_t>();
            const auto sc = ue4m3_encode_esimd(max16x4(abs_no_nan(x)));
            scales.template select<4, 1>(g * 8 + h * 4) = sc;
            const es::simd<float, 4> sd = ue4m3_raw_scale_esimd(sc) * (2.0f / kE2m1Scale);
            es::simd<uint32_t, 64> codes;
#pragma unroll
            for (int b = 0; b < 4; ++b)
                codes.template select<16, 1>(b * 16) =
                    e2m1_codes_esimd(bits.template select<16, 1>(b * 16).read(), sd[b]);
            auto bytes = pack_e2m1(codes);
            packed.template select<8, 1>(h * 8) = bytes.template bit_cast_view<uint32_t>();
        }
        es::block_store<uint32_t, 16>(reinterpret_cast<uint32_t*>(comp_data256 + g * 64), packed, a16);
    }
    auto scale_bytes = es::convert<uint8_t>(scales);
    es::block_store<uint32_t, 8>(reinterpret_cast<uint32_t*>(comp_scale32),
                                 scale_bytes.template bit_cast_view<uint32_t>(), a16);
}

template<class Src>
ESIMD_INLINE void quant_idx_row_esimd(const Src* src128, uint8_t* idx_data64, uint8_t* idx_scale4)
    SYCL_ESIMD_FUNCTION {
    constexpr auto a16 = es::properties{es::alignment<16>};
    constexpr auto a4 = es::properties{es::alignment<sizeof(Src)>};
    es::simd<uint32_t, 4> scales;
    es::simd<uint32_t, 16> packed;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const es::simd<hf, 64> hv(es::block_load<Src, 64>(src128 + h * 64, a4));
        es::simd<float, 64> x(hv);
        es::simd<uint32_t, 64> bits = x.template bit_cast_view<uint32_t>();
        const auto sc = e8m0_encode_esimd(max32x2(abs_no_nan(x)));
        scales.template select<2, 1>(h * 2) = sc;
        const es::simd<float, 2> sd = e8m0_scale_esimd(sc) * 2.0f;
        es::simd<uint32_t, 64> codes;
#pragma unroll
        for (int b = 0; b < 2; ++b)
            codes.template select<32, 1>(b * 32) =
                e2m1_codes_esimd(bits.template select<32, 1>(b * 32).read(), sd[b]);
        auto bytes = pack_e2m1(codes);
        packed.template select<8, 1>(h * 8) = bytes.template bit_cast_view<uint32_t>();
    }
    es::block_store<uint32_t, 16>(reinterpret_cast<uint32_t*>(idx_data64), packed, a16);
    auto scale_bytes = es::convert<uint8_t>(scales);
    *reinterpret_cast<uint32_t*>(idx_scale4) = scale_bytes.template bit_cast_view<uint32_t>()[0];
}

ESIMD_INLINE void dequant_comp_16_to_hf(const uint8_t* data8, uint8_t scale, es::simd<hf, 16>& out)
    SYCL_ESIMD_FUNCTION {
    const auto raw = unpack_e2m1_half<16>(data8);
    const es::simd<float, 16> v = es::simd<float, 16>(raw) * ue4m3_to_float(scale);
    out = es::simd<hf, 16>(v);
}

ESIMD_INLINE void dequant_idx_32_to_hf(const uint8_t* data16, uint8_t scale, es::simd<hf, 32>& out)
    SYCL_ESIMD_FUNCTION {
    const auto raw = unpack_e2m1_half<32>(data16);
    es::simd<float, 32> v = es::simd<float, 32>(raw) * kE2m1Scale;
    v = v * e8m0_to_float(scale);
    out = es::simd<hf, 32>(v);
}

// The FP16 index key [128] of one row; scales is its idx_scales word. The product by 2^15 is exact.
ESIMD_INLINE es::simd<hf, 128> dequant_idx_row_to_hf(const uint8_t* data64, uint32_t scales) SYCL_ESIMD_FUNCTION {
    es::simd<hf, 128> raw = unpack_e2m1_half<128>(data64);
    es::simd<hf, 128> out;
#pragma unroll
    for (int b = 0; b < 4; ++b) {
        const es::simd<float, 32> v = es::simd<float, 32>(raw.template select<32, 1>(b * 32)) * kE2m1Scale;
        out.template select<32, 1>(b * 32) = es::simd<hf, 32>(es::simd<float, 32>(v * e8m0_to_float(scales >> (8 * b))));
    }
    return out;
}

// Latent dims [tid * 16, tid * 16 + 16) of 16 rows as FP16 bit pairs, in the layout of 16 block loads of eight dwords.
// data_off / scale_off: byte offsets of the rows in their planes, per lane. A lane outside ok is not read and gives zeros.
ESIMD_INLINE void load_comp_rows16(const uint8_t* data, const uint8_t* scale, es::simd<uint64_t, 16> data_off,
                                   es::simd<uint64_t, 16> scale_off, es::simd_mask<16> ok, int tid,
                                   es::simd<uint32_t, 8> (&rows)[16]) SYCL_ESIMD_FUNCTION {
    es::simd<uint32_t, 32> w = es::gather<uint32_t, 32, 2>(
        reinterpret_cast<const uint32_t*>(data + tid * 8), data_off, ok, es::simd<uint32_t, 32>(0u));
    const es::simd<uint8_t, 16> sc = es::gather<uint8_t, 16>(scale + tid, scale_off, ok, es::simd<uint8_t, 16>(uint8_t(0)));
    es::simd<float, 16> sd = ue4m3_raw_scale_esimd<16>(es::convert<uint32_t>(sc));
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        es::simd<uint32_t, 8> kv;   // [key][2 dwords]
        kv.template select<4, 2>(0) = w.template select<4, 1>(g * 4);
        kv.template select<4, 2>(1) = w.template select<4, 1>(16 + g * 4);
        const es::simd<uint32_t, 32> b = es::convert<uint32_t>(kv.template bit_cast_view<uint8_t>().read());
        es::simd<uint32_t, 32> pair = ((b & 0x07u) << 9) ^ ((b & 0x08u) << 12) ^ ((b & 0x70u) << 21) ^ ((b & 0x80u) << 24);
        const es::simd<float, 64> f(pair.template bit_cast_view<hf>().read());
        const es::simd<float, 64> d = sd.template replicate_vs_w_hs<4, 1, 16, 0>(g * 4);
        es::simd<hf, 64> h(es::simd<float, 64>(f * d));
        auto out = h.template bit_cast_view<uint32_t>();
#pragma unroll
        for (int k = 0; k < 4; ++k) rows[g * 4 + k] = out.template select<8, 1>(k * 8);
    }
}

// One work-item per row; quant_comp_row_esimd and quant_idx_row_esimd own all accesses.
struct QuantFp4Kernel {
    const hf* src;
    uint8_t* slab;
    Fp4SlabLayout layout;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const { return grf128(); }
    void operator()(sycl::item<1> it) const SYCL_ESIMD_KERNEL {
        const size_t first = it.get_id(0) * 2;
#pragma unroll
        for (size_t row = first; row < first + 2; ++row) {
            if (row >= layout.rows) break;
            const hf* s = src + row * (kCompDims + kIdxDims);
            quant_comp_row_esimd(s, comp_data(slab, layout, row), comp_scales(slab, layout, row));
            quant_idx_row_esimd(s + kCompDims, idx_data(slab, layout, row),
                                reinterpret_cast<uint8_t*>(idx_scales(slab, layout, row)));
        }
    }
};

template<bool Materialize>
struct DequantFp4CompKernel {
    const uint8_t* slab;
    float* out;
    Fp4SlabLayout layout;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const { return grf128(); }
    void operator()(sycl::item<1> it) const SYCL_ESIMD_KERNEL {
        constexpr auto a16 = es::properties{es::alignment<16>};
        const size_t row = it.get_id(0);
        auto sw = es::block_load<uint32_t, 8>(reinterpret_cast<const uint32_t*>(comp_scales(slab, layout, row)), a16);
        es::simd<uint32_t, 32> scales = es::convert<uint32_t>(sw.template bit_cast_view<uint8_t>().read());
        float total = 0.0f;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const auto sc = scales.template select<8, 1>(g * 8).read();
            const es::simd<float, 8> sd = ue4m3_raw_scale_esimd(sc);
            const auto raw = unpack_e2m1_half<128>(comp_data(slab, layout, row) + g * 64);
            es::simd<float, 128> x(raw);
            if constexpr (Materialize) {
                es::simd<float, 128> d;
#pragma unroll
                for (int b = 0; b < 8; ++b) d.template select<16, 1>(b * 16) = sd[b];
                x = x * d;
                es::block_store<float, 64>(out + row * kCompDims + g * 128, x.template select<64, 1>(0));
                es::block_store<float, 64>(out + row * kCompDims + g * 128 + 64, x.template select<64, 1>(64));
            } else {
#pragma unroll
                for (int b = 0; b < 8; ++b)
                    total += es::reduce<float>(x.template select<16, 1>(b * 16).read(), std::plus<>{}) * sd[b];
            }
        }
        if constexpr (!Materialize) out[row] = total;
    }
};

template<bool Materialize>
struct DequantFp4IdxKernel {
    const uint8_t* slab;
    float* out;
    Fp4SlabLayout layout;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const { return grf128(); }
    void operator()(sycl::item<1> it) const SYCL_ESIMD_KERNEL {
        const size_t row = it.get_id(0);
        const uint32_t scale_word = *idx_scales(slab, layout, row);
        es::simd<uint32_t, 4> sc;
#pragma unroll
        for (int b = 0; b < 4; ++b) sc[b] = (scale_word >> (8 * b)) & 255u;
        const es::simd<float, 4> sd = e8m0_scale_esimd(sc);
        auto raw = unpack_e2m1_half<128>(idx_data(slab, layout, row));
        es::simd<float, 128> x(raw);
        if constexpr (Materialize) {
            es::simd<float, 128> d;
#pragma unroll
            for (int b = 0; b < 4; ++b) d.template select<32, 1>(b * 32) = sd[b];
            x = x * kE2m1Scale;
            x = x * d;
            es::block_store<float, 64>(out + row * kIdxDims, x.template select<64, 1>(0));
            es::block_store<float, 64>(out + row * kIdxDims + 64, x.template select<64, 1>(64));
        } else {
            float total = 0.0f;
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const auto r = x.template select<32, 1>(b * 32).read();
                if (sc[b] < 241u) total += es::reduce<float>(r, std::plus<>{}) * (sd[b] * kE2m1Scale);
                else total += es::reduce<float>(r * kE2m1Scale, std::plus<>{}) * sd[b];
            }
            out[row] = total;
        }
    }
};

inline sycl::event quant_row(sycl::queue& q, const hf* src, uint8_t* slab, const Fp4SlabLayout& l) {
    return q.parallel_for(sycl::range<1>((l.rows + 1) / 2), QuantFp4Kernel{src, slab, l});
}

inline std::pair<sycl::event, sycl::event> dequant_row(sycl::queue& q, const uint8_t* slab,
                                                       const Fp4SlabLayout& l, float* comp, float* idx) {
    auto c = q.parallel_for(sycl::range<1>(l.rows), DequantFp4CompKernel<true>{slab, comp, l});
    auto i = q.parallel_for(sycl::range<1>(l.rows), DequantFp4IdxKernel<true>{slab, idx, l});
    return {c, i};
}
#endif

} // namespace b70::dsv41_kv_fp4
