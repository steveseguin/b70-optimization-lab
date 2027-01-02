// SPDX-License-Identifier: MIT-0
// test_b70_k6_swar_mxfp4_fp8_gpu.cpp — Standalone Xe2 ESIMD correctness suites + cold ABBA GEMV benchmark for K6 on B70:
//   1. branchless 3-op SWAR MXFP4 (E2M1) unpack + UE8M0 split scale,
//   2. branchless SWAR FP8 unpack (E4M3FN vs E4M3FNUZ),
//   3. runtime xe_core_count, 2-K-slice/SG wave-folding dispatch.
//
// Build (AOT B70 / BMG-G31 — single line, run from repository root):
//   icpx -std=c++20 -O2 -fsycl -fsycl-targets=intel_gpu_bmg_g31 -fsycl-device-code-split=per_kernel -Iarcane/include arcane/tests/test_b70_k6_swar_mxfp4_fp8_gpu.cpp -o /tmp/w12_k6_swar_gpu
//
// Run:
//   /tmp/w12_k6_swar_gpu [--iters N]      (default 40 timed runs per arm)
//
// k6_swar_wave.h supplies constants and plain types only. Its C functions are not linked: the ref_* host functions below
// are the oracle, and the ESIMD functions restate the same SWAR formulas.
//
// MXFP4 storage is planar and identical for both arms: packed_q[16 B / block] + scales[1 B / block] = 17 B / 32 elements.
//
// Device-code rules this file depends on:
//   * Denormals. E2M1 +/-0.5 and the E4M3 subnormals pass through the unpackers as FP16/FP32 subnormals, and ESIMD may
//     flush them. Every kernel asks for denorm_allow with the fp_control<> property on a lambda; the equivalent
//     attribute on a functor is ignored by icpx 2026.3 (see test_b70_dpas_canary_gpu.cpp).
//   * Fast math. The build line above leaves icpx at -fp-model=fast, which may rewrite (v * s1) * s2 as v * (s1 * s2).
//     For e8m0 >= 129 that product is +Inf, the very bug the split avoids. mul_ieee16() is an opaque vISA mul, so the
//     two factors are always applied one after the other and each product is rounded once.
//   * ocloc 26.44 rejects modules with llvm.usub.sat / llvm.is.fpclass. NaNs are therefore selected from the integer
//     code or scale byte, never by inspecting a float on the device. On the host, fast math may also fold NaN compares,
//     so all host checks look at bits.

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include "../include/runtime/k6_swar_wave.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <stdexcept>
#include <string>
#include <vector>

namespace es = sycl::ext::intel::esimd;
namespace syclex = sycl::ext::oneapi::experimental;
namespace intelex = sycl::ext::intel::experimental;

namespace {

constexpr uint32_t kBlockElems = K6SW_MXFP4_BLOCK_ELEMS;
constexpr uint32_t kChunk = 128u;      // K elements per inner step of the wave kernels: 64 B of MXFP4, 128 B of FP8
constexpr uint32_t kBandRows = 8u;     // rows decoded together by one thread
constexpr uint32_t kRowChunk = 512u;   // K elements per outer step of the MXFP4 baseline: 256 B of packed_q
constexpr uint32_t kReduceRows = 16u;  // rows summed by one work-item of the reduction kernel
constexpr uint32_t kLogWords = 4u;
constexpr size_t kFlushBytes = size_t{64} << 20;
constexpr size_t kFlushWords = 1024u;  // dwords flushed by one work-item
static_assert(kBlockElems == 32u && kChunk % kBlockElems == 0u && kRowChunk % kChunk == 0u);

constexpr intelex::fp_mode kFpMode = intelex::fp_mode::round_to_nearest | intelex::fp_mode::denorm_allow;

// ---------------------------------------------------------------------------------------------------------------------
// Device: shared helpers
// ---------------------------------------------------------------------------------------------------------------------

// One FP32 product, rounded once, that the optimizer can neither reassociate nor contract.
static ESIMD_INLINE es::simd<float, 16> mul_ieee16(float s, es::simd<float, 16> v) SYCL_ESIMD_FUNCTION {
#ifdef __SYCL_DEVICE_ONLY__
    es::simd<float, 16> r;
    asm("mul (M1, 16) %0 %1 %2" : "=rw"(r.data_ref()) : "rw"(s), "rw"(v.data()));
    return r;
#else
    return v * s;
#endif
}

static ESIMD_INLINE float sum32(es::simd<float, 32> v) SYCL_ESIMD_FUNCTION {
    es::simd<float, 16> s16 = v.select<16, 1>(0) + v.select<16, 1>(16);
    es::simd<float, 8> s8 = s16.select<8, 1>(0) + s16.select<8, 1>(8);
    es::simd<float, 4> s4 = s8.select<4, 1>(0) + s8.select<4, 1>(4);
    es::simd<float, 2> s2 = s4.select<2, 1>(0) + s4.select<2, 1>(2);
    return static_cast<float>(s2[0]) + static_cast<float>(s2[1]);
}

static ESIMD_INLINE uint32_t load_dword(const uint32_t* p) SYCL_ESIMD_FUNCTION {
    es::simd<uint32_t, 1> v = es::block_load<uint32_t, 1>(p, es::properties{es::alignment<4>});
    return v[0];
}

// ---------------------------------------------------------------------------------------------------------------------
// Device: K6 MXFP4 (E2M1 + UE8M0)
// ---------------------------------------------------------------------------------------------------------------------

// 16 E2M1 codes (two dwords, low nibble first) -> FP32 bits * 2^-126. +/-0.5 becomes the subnormal 0x00400000.
static ESIMD_INLINE es::simd<uint32_t, 16> e2m1_to_fp32_scaled(uint32_t dw0, uint32_t dw1) SYCL_ESIMD_FUNCTION {
    const es::simd<uint32_t, 16> ramp(0u, 4u);
    const es::simd<uint32_t, 16> shift = ramp & 31u;  // 0, 4, .. 28 for each dword
    es::simd<uint32_t, 16> packed;
    packed.select<8, 1>(0) = es::simd<uint32_t, 8>(dw0);
    packed.select<8, 1>(8) = es::simd<uint32_t, 8>(dw1);
    const es::simd<uint32_t, 16> x = (packed >> shift) & 0xFu;
    return ((x << 28u) & 0x80000000u) | ((x << 22u) & 0x01C00000u);
}

// 32 E2M1 codes (16 B) -> 16 dwords of FP16x2 bits * 2^-14, same formula as k6sw_swar_mxfp4_pair_to_fp16x2_scaled.
static ESIMD_INLINE es::simd<uint32_t, 16> e2m1_to_fp16x2_scaled(es::simd<uint32_t, 4> packed) SYCL_ESIMD_FUNCTION {
    es::simd<uint8_t, 16> bytes = packed.bit_cast_view<uint8_t>().read();
    const es::simd<uint32_t, 16> pair = es::convert<uint32_t>(bytes);
    const es::simd<uint32_t, 16> x = (pair & 0x0Fu) | ((pair & 0xF0u) << 12u);
    return ((x << 12u) & 0x80008000u) | ((x << 9u) & 0x0E000E00u);
}

// k6sw_ue8m0_fold_common: the always-normal factor pair, and the single factor where it is a normal FP32 number.
template <uint32_t Fold>
static ESIMD_INLINE void fold_ue8m0(es::simd<uint32_t, 4> e8m0, es::simd<uint32_t, 4>& s1, es::simd<uint32_t, 4>& s2,
                                    es::simd<uint32_t, 4>& direct, es::simd<uint32_t, 4>& direct_valid)
    SYCL_ESIMD_FUNCTION {
    const es::simd<uint32_t, 4> qnan(K6SW_FP32_QNAN);
    const es::simd<uint32_t, 4> total = e8m0 + (Fold + 127u);
    const es::simd<uint32_t, 4> b1 = total >> 1u;
    const es::simd<uint32_t, 4> b2 = total - b1;
    const es::simd<uint32_t, 4> single_b = e8m0 + Fold;
    s1 = b1 << 23u;
    s2 = b2 << 23u;
    direct = single_b << 23u;
    direct_valid = es::simd<uint32_t, 4>(1u);
    direct.merge(es::simd<uint32_t, 4>(0u), single_b > 254u);
    direct_valid.merge(es::simd<uint32_t, 4>(0u), single_b > 254u);
    s1.merge(qnan, e8m0 == K6SW_UE8M0_NAN);
    s2.merge(qnan, e8m0 == K6SW_UE8M0_NAN);
    direct.merge(qnan, e8m0 == K6SW_UE8M0_NAN);
}

// Factors to apply in order: (single, 1.0) where the single factor is normal, the split pair above that, NaN for 0xFF.
template <uint32_t Fold>
static ESIMD_INLINE void safe_scale(es::simd<uint32_t, 4> e8m0, es::simd<uint32_t, 4>& f1, es::simd<uint32_t, 4>& f2)
    SYCL_ESIMD_FUNCTION {
    es::simd<uint32_t, 4> direct, direct_valid;
    fold_ue8m0<Fold>(e8m0, f1, f2, direct, direct_valid);
    f1.merge(direct, direct_valid == 1u);
    f2.merge(es::simd<uint32_t, 4>(0x3F800000u), direct_valid == 1u);
}

// The unsafe variant: always one factor, 2^(e8m0 - 127 + Fold), which is +Inf once its exponent passes 127.
template <uint32_t Fold>
static ESIMD_INLINE void naive_scale(es::simd<uint32_t, 4> e8m0, es::simd<uint32_t, 4>& f1, es::simd<uint32_t, 4>& f2)
    SYCL_ESIMD_FUNCTION {
    const es::simd<uint32_t, 4> single_b = e8m0 + Fold;
    f1 = single_b << 23u;
    f1.merge(es::simd<uint32_t, 4>(K6SW_FP32_POS_INF), single_b > 254u);
    f1.merge(es::simd<uint32_t, 4>(K6SW_FP32_QNAN), e8m0 == K6SW_UE8M0_NAN);
    f2 = es::simd<uint32_t, 4>(0x3F800000u);
}

static ESIMD_INLINE es::simd<float, 16> mxfp4_decode16(uint32_t dw0, uint32_t dw1, float f1, float f2)
    SYCL_ESIMD_FUNCTION {
    es::simd<uint32_t, 16> bits = e2m1_to_fp32_scaled(dw0, dw1);
    const es::simd<float, 16> v = bits.bit_cast_view<float>().read();
    return mul_ieee16(f2, mul_ieee16(f1, v));
}

// ---------------------------------------------------------------------------------------------------------------------
// Device: K6 FP8 (E4M3)
// ---------------------------------------------------------------------------------------------------------------------

// 32 FP8 codes -> 16 dwords of FP16x2 bits, * 2^-8 (FN) or * 2^-7 (FNUZ). The byte -> word move replaces the scalar
// scatter of k6sw_swar_e4m3_x4_to_fp16_scaled_u64; the rest is the same SWAR on two 16-bit fields per dword.
template <bool IsFn>
static ESIMD_INLINE es::simd<uint32_t, 16> fp8_to_fp16x2_scaled(es::simd<uint32_t, 8> packed) SYCL_ESIMD_FUNCTION {
    es::simd<uint8_t, 32> bytes = packed.bit_cast_view<uint8_t>().read();
    es::simd<uint16_t, 32> words = es::convert<uint16_t>(bytes);
    const es::simd<uint32_t, 16> x = words.bit_cast_view<uint32_t>().read();
    const es::simd<uint32_t, 16> mag = x & 0x007F007Fu;
    const es::simd<uint32_t, 16> raw = ((x & 0x00800080u) << 8u) | (mag << 7u);
    es::simd<uint32_t, 16> nan_mask;
    if constexpr (IsFn) {
        const es::simd<uint32_t, 16> nf = (mag + 0x00010001u) & 0x00800080u;  // magnitude 0x7F
        nan_mask = (nf >> 7u) * 0xFFFFu;
    } else {
        const es::simd<uint32_t, 16> diff = x ^ 0x00800080u;
        const es::simd<uint32_t, 16> nf = (0x01000100u - diff) & 0x01000100u;  // code 0x80
        nan_mask = (nf >> 8u) * 0xFFFFu;
    }
    return (raw & ~nan_mask) | (nan_mask & 0x7E007E00u);
}

// 32 FP8 codes -> exact FP32 bits with integer arithmetic only (k6sw_swar_e4m3_x2_to_fp32_unscaled_u64, one code/lane).
template <bool IsFn>
static ESIMD_INLINE es::simd<uint32_t, 32> fp8_to_fp32_exact(es::simd<uint32_t, 8> packed) SYCL_ESIMD_FUNCTION {
    using u32x32 = es::simd<uint32_t, 32>;
    constexpr uint32_t kBias = IsFn ? 120u : 119u;
    es::simd<uint8_t, 32> bytes = packed.bit_cast_view<uint8_t>().read();
    const u32x32 x = es::convert<uint32_t>(bytes);
    const u32x32 sign = (x & 0x80u) << 24u;
    const u32x32 mag = x & 0x7Fu;
    const u32x32 exp = mag >> 3u;
    const u32x32 mant = mag & 7u;
    const u32x32 norm_bits = ((exp + kBias) << 23u) | (mant << 20u);

    const u32x32 b2 = mant >> 2u;
    const u32x32 b1 = (mant >> 1u) & 1u;
    const u32x32 s = 2u - (b2 | b1) - b2;  // leading zeros of the 3-bit mantissa: 0, 1 or 2
    const u32x32 m_s0 = b2 * 3u;
    const u32x32 m_s1 = (b1 & (b2 ^ 1u)) * 3u;
    const u32x32 sub_bits = ((kBias - s) << 23u) | (((mant & m_s0) | ((mant << 1u) & m_s1)) << 21u);

    const u32x32 norm_mask = ((exp + 15u) >> 4u) * 0xFFFFFFFFu;
    const u32x32 sub_mask = ~norm_mask & (((mant + 7u) >> 3u) * 0xFFFFFFFFu);
    const u32x32 finite = sign | (norm_bits & norm_mask) | (sub_bits & sub_mask);
    u32x32 nan_mask;
    if constexpr (IsFn) {
        nan_mask = ((mag + 1u) >> 7u) * 0xFFFFFFFFu;
    } else {
        nan_mask = ((0x100u - (x ^ 0x80u)) >> 8u) * 0xFFFFFFFFu;
    }
    return (finite & ~nan_mask) | (nan_mask & K6SW_FP32_QNAN);
}

// 32 FP8 codes -> FP32 values still scaled by 2^-8 (FN) / 2^-7 (FNUZ). The widening conversion is exact.
template <bool IsFn>
static ESIMD_INLINE es::simd<float, 32> fp8_decode32_scaled(es::simd<uint32_t, 8> packed) SYCL_ESIMD_FUNCTION {
    es::simd<uint32_t, 16> bits = fp8_to_fp16x2_scaled<IsFn>(packed);
    const es::simd<sycl::half, 32> h = bits.bit_cast_view<sycl::half>().read();
    return es::convert<float>(h);
}

// ---------------------------------------------------------------------------------------------------------------------
// Device: exhaustive decode kernels (suites 1-3)
// ---------------------------------------------------------------------------------------------------------------------

enum class MxPath { Fp32Safe, Fp32Naive, Fp16Safe };

struct MxDecodeJob {
    const uint32_t* packed_q;  // [256][4]
    const uint32_t* scales;    // 256 bytes, block e has e8m0 = e
    uint32_t* out;             // [256][32] final FP32 bits
    uint32_t* raw;             // [256][32] FP32 bits of the product before the NaN-scale override
    uint32_t* unpacked;        // [256][16] FP16x2 bits before scaling (Fp16Safe only)
    uint32_t* fold;            // [256][4] s1, s2, direct, direct_valid
};

template <MxPath Path>
static ESIMD_INLINE void mx_decode_block(const MxDecodeJob& job, size_t block) SYCL_ESIMD_FUNCTION {
    constexpr uint32_t kFold = Path == MxPath::Fp16Safe ? static_cast<uint32_t>(K6SW_E2M1_FP16_BIAS_FOLD)
                                                        : static_cast<uint32_t>(K6SW_E2M1_FP32_BIAS_FOLD);
    es::simd<uint32_t, 4> q = es::block_load<uint32_t, 4>(job.packed_q + block * 4u, es::properties{es::alignment<16>});
    const uint32_t scale_dw = load_dword(job.scales + block / 4u);
    const uint32_t e = (scale_dw >> (8u * static_cast<uint32_t>(block % 4u))) & 0xFFu;
    const es::simd<uint32_t, 4> e4(e);
    es::simd<uint32_t, 4> f1, f2;
    if constexpr (Path == MxPath::Fp32Naive) {
        naive_scale<kFold>(e4, f1, f2);
    } else {
        safe_scale<kFold>(e4, f1, f2);
    }
    const float s1 = sycl::bit_cast<float>(static_cast<uint32_t>(f1[0]));
    const float s2 = sycl::bit_cast<float>(static_cast<uint32_t>(f2[0]));

    es::simd<float, 32> w;
    if constexpr (Path == MxPath::Fp16Safe) {
        es::simd<uint32_t, 16> bits = e2m1_to_fp16x2_scaled(q);
        es::block_store<uint32_t, 16>(job.unpacked + block * 16u, bits, es::properties{es::alignment<16>});
        const es::simd<sycl::half, 32> h = bits.bit_cast_view<sycl::half>().read();
        es::simd<float, 32> v = es::convert<float>(h);
        const es::simd<float, 16> lo = v.select<16, 1>(0).read();
        const es::simd<float, 16> hi = v.select<16, 1>(16).read();
        w.select<16, 1>(0) = mul_ieee16(s2, mul_ieee16(s1, lo));
        w.select<16, 1>(16) = mul_ieee16(s2, mul_ieee16(s1, hi));
    } else {
        w.select<16, 1>(0) = mxfp4_decode16(q[0], q[1], s1, s2);
        w.select<16, 1>(16) = mxfp4_decode16(q[2], q[3], s1, s2);
    }
    const es::simd<uint32_t, 32> raw = w.bit_cast_view<uint32_t>().read();
    // OCP MX: a 0xFF scale makes the whole block NaN. Hardware keeps the sign of the code, the oracle does not.
    const uint32_t nan_mask = 0u - ((e + 1u) >> 8u);
    const es::simd<uint32_t, 32> out = (raw & ~nan_mask) | (K6SW_FP32_QNAN & nan_mask);
    es::block_store<uint32_t, 32>(job.raw + block * 32u, raw, es::properties{es::alignment<16>});
    es::block_store<uint32_t, 32>(job.out + block * 32u, out, es::properties{es::alignment<16>});

    es::simd<uint32_t, 4> s1v, s2v, direct, direct_valid, fold;
    fold_ue8m0<kFold>(e4, s1v, s2v, direct, direct_valid);
    fold[0] = static_cast<uint32_t>(s1v[0]);
    fold[1] = static_cast<uint32_t>(s2v[0]);
    fold[2] = static_cast<uint32_t>(direct[0]);
    fold[3] = static_cast<uint32_t>(direct_valid[0]);
    es::block_store<uint32_t, 4>(job.fold + block * 4u, fold, es::properties{es::alignment<16>});
}

struct Fp8DecodeJob {
    const uint32_t* codes;  // 256 bytes
    uint32_t* out_scaled;   // [256] FP32 bits: FP16-scaled path * fold (the path the GEMV uses)
    uint32_t* out_exact;    // [256] FP32 bits: integer-only path
    uint32_t* out_fp16;     // [128] FP16x2 scaled bits
};

template <bool IsFn>
static ESIMD_INLINE void fp8_decode_codes(const Fp8DecodeJob& job, size_t gid) SYCL_ESIMD_FUNCTION {
    constexpr float kFold = IsFn ? 256.0f : 128.0f;
    const es::simd<uint32_t, 8> packed =
        es::block_load<uint32_t, 8>(job.codes + gid * 8u, es::properties{es::alignment<16>});
    es::simd<float, 32> v = fp8_decode32_scaled<IsFn>(packed);
    const es::simd<float, 16> lo = v.select<16, 1>(0).read();
    const es::simd<float, 16> hi = v.select<16, 1>(16).read();
    es::simd<float, 32> w;
    w.select<16, 1>(0) = mul_ieee16(kFold, lo);
    w.select<16, 1>(16) = mul_ieee16(kFold, hi);
    const es::simd<uint32_t, 32> scaled = w.bit_cast_view<uint32_t>().read();
    const es::simd<uint32_t, 32> exact = fp8_to_fp32_exact<IsFn>(packed);
    const es::simd<uint32_t, 16> fp16 = fp8_to_fp16x2_scaled<IsFn>(packed);
    es::block_store<uint32_t, 32>(job.out_scaled + gid * 32u, scaled, es::properties{es::alignment<16>});
    es::block_store<uint32_t, 32>(job.out_exact + gid * 32u, exact, es::properties{es::alignment<16>});
    es::block_store<uint32_t, 16>(job.out_fp16 + gid * 16u, fp16, es::properties{es::alignment<16>});
}

// ---------------------------------------------------------------------------------------------------------------------
// Device: baseline GEMV (arm A), one row per work-item, no reduction pass
// ---------------------------------------------------------------------------------------------------------------------

struct RowJob {
    const uint32_t* weights;  // packed_q or FP8 codes, row-major
    const uint32_t* scales;   // MXFP4 only
    const float* x;
    float* y;
    uint32_t k_dim;
};

// Table lookup per nibble and a branch on every scale byte, written the way a scalar decoder is, but run on 32 lanes:
// a literal one-nibble-at-a-time ESIMD loop would use 1/32 of the ALU and only flatter the candidate.
static ESIMD_INLINE void mxfp4_row_gemv(const RowJob& job, size_t row) SYCL_ESIMD_FUNCTION {
    const uint32_t* q_row = job.weights + row * (job.k_dim / 8u);
    const uint32_t* s_row = job.scales + row * (job.k_dim / 128u);
    const es::simd<uint32_t, 32> ramp(0u, 4u);
    const es::simd<uint32_t, 32> shift = ramp & 31u;
    es::simd<float, 32> acc(0.0f);
    const uint32_t chunks = job.k_dim / kRowChunk;
    for (uint32_t c = 0; c < chunks; ++c) {
        es::simd<uint32_t, 64> q =
            es::block_load<uint32_t, 64>(q_row + static_cast<size_t>(c) * 64u, es::properties{es::alignment<16>});
        es::simd<uint32_t, 4> sc =
            es::block_load<uint32_t, 4>(s_row + static_cast<size_t>(c) * 4u, es::properties{es::alignment<16>});
#pragma unroll
        for (int b = 0; b < 16; ++b) {
            const es::simd<float, 32> x = es::block_load<float, 32>(
                job.x + static_cast<size_t>(c) * kRowChunk + static_cast<size_t>(b) * 32u,
                es::properties{es::alignment<16>});
            es::simd<uint32_t, 32> packed;
            packed.select<8, 1>(0) = es::simd<uint32_t, 8>(static_cast<uint32_t>(q[b * 4]));
            packed.select<8, 1>(8) = es::simd<uint32_t, 8>(static_cast<uint32_t>(q[b * 4 + 1]));
            packed.select<8, 1>(16) = es::simd<uint32_t, 8>(static_cast<uint32_t>(q[b * 4 + 2]));
            packed.select<8, 1>(24) = es::simd<uint32_t, 8>(static_cast<uint32_t>(q[b * 4 + 3]));
            const es::simd<uint32_t, 32> code = (packed >> shift) & 0xFu;
            // 2 * |E2M1| = {0, 1, 2, 3, 4, 6, 8, 12} packed as eight 4-bit table entries.
            const es::simd<uint32_t, 32> lut(0xC8643210u);
            const es::simd<uint32_t, 32> twice = (lut >> ((code & 7u) << 2u)) & 0xFu;
            es::simd<float, 32> v = es::convert<float>(twice);
            const es::simd<float, 32> neg = -v;
            v.merge(neg, code >= 8u);

            // 2^(e8m0 - 128), the half scale that pairs with the doubled table.
            const uint32_t e = (static_cast<uint32_t>(sc[b / 4]) >> (8 * (b % 4))) & 0xFFu;
            uint32_t half_scale = 0u;
            if (e == K6SW_UE8M0_NAN) {
                half_scale = K6SW_FP32_QNAN;
            } else if (e < 2u) {
                half_scale = 0x00200000u << e;
            } else {
                half_scale = (e - 1u) << 23u;
            }
            const es::simd<float, 32> p = v * x;
            acc += p * sycl::bit_cast<float>(half_scale);
        }
    }
    const es::simd<float, 1> y(sum32(acc));
    es::block_store<float, 1>(job.y + row, y, es::properties{es::alignment<4>});
}

// Per-lane FP8 decode with separate normal, subnormal, NaN and sign cases (predicated branches), 32 lanes at a time.
static ESIMD_INLINE void fp8_row_gemv(const RowJob& job, size_t row) SYCL_ESIMD_FUNCTION {
    const uint32_t* q_row = job.weights + row * (job.k_dim / 4u);
    es::simd<float, 32> acc(0.0f);
    const uint32_t chunks = job.k_dim / 256u;
    for (uint32_t c = 0; c < chunks; ++c) {
        es::simd<uint32_t, 64> q =
            es::block_load<uint32_t, 64>(q_row + static_cast<size_t>(c) * 64u, es::properties{es::alignment<16>});
#pragma unroll
        for (int b = 0; b < 8; ++b) {
            const es::simd<float, 32> x = es::block_load<float, 32>(
                job.x + static_cast<size_t>(c) * 256u + static_cast<size_t>(b) * 32u,
                es::properties{es::alignment<16>});
            es::simd<uint32_t, 8> packed = q.select<8, 1>(b * 8).read();
            const es::simd<uint8_t, 32> bytes = packed.bit_cast_view<uint8_t>().read();
            const es::simd<uint32_t, 32> code = es::convert<uint32_t>(bytes);
            const es::simd<uint32_t, 32> mag = code & 0x7Fu;
            const es::simd<uint32_t, 32> mant = code & 7u;
            es::simd<uint32_t, 32> bits = (mag << 20u) + (120u << 23u);
            bits.merge(es::simd<uint32_t, 32>(K6SW_FP32_QNAN), mag == 0x7Fu);
            es::simd<float, 32> v = bits.bit_cast_view<float>().read();
            const es::simd<float, 32> sub = es::convert<float>(mant) * 0x1p-9f;
            v.merge(sub, mag < 8u);
            const es::simd<float, 32> neg = -v;
            v.merge(neg, code >= 0x80u);
            acc += v * x;
        }
    }
    const es::simd<float, 1> y(sum32(acc));
    es::block_store<float, 1>(job.y + row, y, es::properties{es::alignment<4>});
}

// ---------------------------------------------------------------------------------------------------------------------
// Device: K6 wave-folded GEMV (arm B) + deterministic partial-sum reduction
// ---------------------------------------------------------------------------------------------------------------------

// Every dispatch number is a run-time value. One "SG" of the K6 plan is one ESIMD thread.
struct WaveJob {
    const uint32_t* weights;
    const uint32_t* scales;  // MXFP4 only
    const float* x;
    float* partial;       // [wave_sgs][n_rows]
    float* y;
    uint32_t* visit_log;  // [thread][num_waves * k_slices_per_sg][4]: tile + 1 (0 = idle), first row, k_start, k_len
    uint32_t n_rows;
    uint32_t k_dim;
    uint32_t rows_per_sg;
    uint32_t xe_core_count;
    uint32_t wg_per_xc;
    uint32_t sg_per_wg;
    uint32_t wave_sgs;
    uint32_t k_slices_per_sg;
    uint32_t num_waves;
    uint32_t k_tile;
    uint32_t tail_k;
    uint32_t total_k_tiles;
};

// Work-groups run through all wave_wgs positions of one row band before the next band starts.
static ESIMD_INLINE void wave_position(const WaveJob& job, uint32_t gid, uint32_t& band, uint32_t& global_sg)
    SYCL_ESIMD_FUNCTION {
    const uint32_t wave_wgs = job.xe_core_count * job.wg_per_xc;
    const uint32_t group = gid / job.sg_per_wg;
    band = group / wave_wgs;
    global_sg = (group % wave_wgs) * job.sg_per_wg + gid % job.sg_per_wg;
}

// k6sw_wave_lookup_slot. Returns false for an idle slot of the last wave.
static ESIMD_INLINE bool wave_slice(const WaveJob& job, uint32_t wave, uint32_t slice_slot, uint32_t global_sg,
                                    uint32_t& tile_id, uint32_t& k_start, uint32_t& k_len) SYCL_ESIMD_FUNCTION {
    tile_id = wave * (job.wave_sgs * job.k_slices_per_sg) + slice_slot * job.wave_sgs + global_sg;
    k_start = tile_id * job.k_tile;
    k_len = (tile_id + 1u == job.total_k_tiles) ? job.tail_k : job.k_tile;
    return tile_id < job.total_k_tiles;
}

// 8 rows x 128 K elements. All loads are issued before the first decode.
static ESIMD_INLINE void mxfp4_band_chunk(const WaveJob& job, uint32_t row0, uint32_t k, es::simd<float, 128>& x,
                                          es::simd<float, kBandRows * 32>& acc) SYCL_ESIMD_FUNCTION {
    const size_t q_stride = job.k_dim / 8u;
    const size_t s_stride = job.k_dim / 128u;
    const uint32_t* q_ptr = job.weights + static_cast<size_t>(row0) * q_stride + k / 8u;
    const uint32_t* s_ptr = job.scales + static_cast<size_t>(row0) * s_stride + k / 128u;
    es::simd<uint32_t, kBandRows * 16> q;
    es::simd<uint32_t, kBandRows> sc;
#pragma unroll
    for (int r = 0; r < static_cast<int>(kBandRows); ++r) {
        q.select<16, 1>(r * 16) = es::block_load<uint32_t, 16>(q_ptr + static_cast<size_t>(r) * q_stride,
                                                               es::properties{es::alignment<16>});
        sc[r] = load_dword(s_ptr + static_cast<size_t>(r) * s_stride);
    }
    const es::simd<uint32_t, 4> byte_shift(0u, 8u);
#pragma unroll
    for (int r = 0; r < static_cast<int>(kBandRows); ++r) {
        const es::simd<uint32_t, 4> sc4(static_cast<uint32_t>(sc[r]));
        const es::simd<uint32_t, 4> e8m0 = (sc4 >> byte_shift) & 0xFFu;
        es::simd<uint32_t, 4> f1, f2;
        safe_scale<static_cast<uint32_t>(K6SW_E2M1_FP32_BIAS_FOLD)>(e8m0, f1, f2);
#pragma unroll
        for (int h = 0; h < 8; ++h) {  // half blocks of 16 elements
            const float s1 = sycl::bit_cast<float>(static_cast<uint32_t>(f1[h / 2]));
            const float s2 = sycl::bit_cast<float>(static_cast<uint32_t>(f2[h / 2]));
            const es::simd<float, 16> w = mxfp4_decode16(q[r * 16 + h * 2], q[r * 16 + h * 2 + 1], s1, s2);
            const es::simd<float, 16> xh = x.select<16, 1>(h * 16).read();
            acc.select<16, 1>(r * 32 + (h % 2) * 16) += w * xh;
        }
    }
}

// Accumulates in the 2^-8 domain of the unpacker; wave_gemv() applies the exact factor 256 once per partial sum.
static ESIMD_INLINE void fp8_band_chunk(const WaveJob& job, uint32_t row0, uint32_t k, es::simd<float, 128>& x,
                                        es::simd<float, kBandRows * 32>& acc) SYCL_ESIMD_FUNCTION {
    const size_t q_stride = job.k_dim / 4u;
    const uint32_t* q_ptr = job.weights + static_cast<size_t>(row0) * q_stride + k / 4u;
    es::simd<uint32_t, kBandRows * 32> q;
#pragma unroll
    for (int r = 0; r < static_cast<int>(kBandRows); ++r) {
        q.select<32, 1>(r * 32) = es::block_load<uint32_t, 32>(q_ptr + static_cast<size_t>(r) * q_stride,
                                                               es::properties{es::alignment<16>});
    }
#pragma unroll
    for (int r = 0; r < static_cast<int>(kBandRows); ++r) {
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const es::simd<uint32_t, 8> packed = q.select<8, 1>(r * 32 + b * 8).read();
            const es::simd<float, 32> w = fp8_decode32_scaled<true>(packed);
            const es::simd<float, 32> xb = x.select<32, 1>(b * 32).read();
            acc.select<32, 1>(r * 32) += w * xb;
        }
    }
}

template <bool IsFp8>
static ESIMD_INLINE void wave_gemv(const WaveJob& job, size_t gid) SYCL_ESIMD_FUNCTION {
    uint32_t band = 0u, global_sg = 0u;
    wave_position(job, static_cast<uint32_t>(gid), band, global_sg);
    const uint32_t bands = job.rows_per_sg / kBandRows;
    for (uint32_t b = 0; b < bands; ++b) {
        const uint32_t row0 = band * job.rows_per_sg + b * kBandRows;
        es::simd<float, kBandRows * 32> acc(0.0f);
        for (uint32_t wave = 0; wave < job.num_waves; ++wave) {
            for (uint32_t slot = 0; slot < job.k_slices_per_sg; ++slot) {
                uint32_t tile_id = 0u, k_start = 0u, k_len = 0u;
                if (!wave_slice(job, wave, slot, global_sg, tile_id, k_start, k_len)) continue;
                const uint32_t chunks = k_len / kChunk;
                for (uint32_t c = 0; c < chunks; ++c) {
                    const uint32_t k = k_start + c * kChunk;
                    es::simd<float, 128> x;
                    x.select<64, 1>(0) = es::block_load<float, 64>(job.x + k, es::properties{es::alignment<16>});
                    x.select<64, 1>(64) = es::block_load<float, 64>(job.x + k + 64u, es::properties{es::alignment<16>});
                    if constexpr (IsFp8) {
                        fp8_band_chunk(job, row0, k, x, acc);
                    } else {
                        mxfp4_band_chunk(job, row0, k, x, acc);
                    }
                }
            }
        }
        es::simd<float, kBandRows> sums;
#pragma unroll
        for (int r = 0; r < static_cast<int>(kBandRows); ++r) {
            const es::simd<float, 32> lanes = acc.select<32, 1>(r * 32).read();
            sums[r] = sum32(lanes);
        }
        if constexpr (IsFp8) sums = sums * 256.0f;
        // Idle SGs store zeros, so the reduction never reads stale partials.
        es::block_store<float, kBandRows>(job.partial + static_cast<size_t>(global_sg) * job.n_rows + row0, sums,
                                          es::properties{es::alignment<16>});
    }
}

// Sums the partials in SG order, so the result does not depend on scheduling.
static ESIMD_INLINE void wave_reduce(const WaveJob& job, size_t gid) SYCL_ESIMD_FUNCTION {
    const size_t row0 = gid * kReduceRows;
    es::simd<float, kReduceRows> acc(0.0f);
    for (uint32_t sg = 0; sg < job.wave_sgs; ++sg) {
        const es::simd<float, kReduceRows> p = es::block_load<float, kReduceRows>(
            job.partial + static_cast<size_t>(sg) * job.n_rows + row0, es::properties{es::alignment<16>});
        acc += p;
    }
    es::block_store<float, kReduceRows>(job.y + row0, acc, es::properties{es::alignment<16>});
}

// Each thread writes one private record per slot with the mapping wave_gemv() uses, so a tile visited twice leaves two
// records instead of overwriting one. The host counts them: no atomics needed.
static ESIMD_INLINE void wave_visit_log(const WaveJob& job, size_t gid) SYCL_ESIMD_FUNCTION {
    uint32_t band = 0u, global_sg = 0u;
    wave_position(job, static_cast<uint32_t>(gid), band, global_sg);
    for (uint32_t wave = 0; wave < job.num_waves; ++wave) {
        for (uint32_t slot = 0; slot < job.k_slices_per_sg; ++slot) {
            uint32_t tile_id = 0u, k_start = 0u, k_len = 0u;
            const bool valid = wave_slice(job, wave, slot, global_sg, tile_id, k_start, k_len);
            es::simd<uint32_t, kLogWords> rec(0u);
            if (valid) {
                rec[0] = tile_id + 1u;
                rec[1] = band * job.rows_per_sg;
                rec[2] = k_start;
                rec[3] = k_len;
            }
            const size_t at = gid * job.num_waves * job.k_slices_per_sg + wave * job.k_slices_per_sg + slot;
            es::block_store<uint32_t, kLogWords>(job.visit_log + at * kLogWords, rec,
                                                 es::properties{es::alignment<16>});
        }
    }
}

// Reads and rewrites 4 KiB. The XOR keeps the PRNG contents incompressible.
static ESIMD_INLINE void flush_page(uint32_t* buf, size_t gid) SYCL_ESIMD_FUNCTION {
    uint32_t* p = buf + gid * kFlushWords;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        es::simd<uint32_t, 64> v = es::block_load<uint32_t, 64>(p + i * 64, es::properties{es::alignment<16>});
        v ^= 0x5A3C69A5u;
        es::block_store<uint32_t, 64>(p + i * 64, v, es::properties{es::alignment<16>});
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Host: kernel launch (queue must be in-order)
// ---------------------------------------------------------------------------------------------------------------------

#define K6_KERNEL_PROPS \
    syclex::properties { syclex::sub_group_size<1>, intelex::grf_size<128>, intelex::fp_control<kFpMode> }

#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#endif
template <MxPath Path>
static sycl::event submit_mx_decode(sycl::queue& q, const MxDecodeJob& job) {
    const sycl::nd_range<1> nd{sycl::range<1>(256), sycl::range<1>(1)};
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(nd, K6_KERNEL_PROPS, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            mx_decode_block<Path>(job, it.get_global_id(0));
        });
    });
}

template <bool IsFn>
static sycl::event submit_fp8_decode(sycl::queue& q, const Fp8DecodeJob& job) {
    const sycl::nd_range<1> nd{sycl::range<1>(8), sycl::range<1>(1)};
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(nd, K6_KERNEL_PROPS, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            fp8_decode_codes<IsFn>(job, it.get_global_id(0));
        });
    });
}

template <bool IsFp8>
static sycl::event submit_row_gemv(sycl::queue& q, const RowJob& job, uint32_t n_rows) {
    const sycl::nd_range<1> nd{sycl::range<1>(n_rows), sycl::range<1>(16)};
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(nd, K6_KERNEL_PROPS, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            if constexpr (IsFp8) {
                fp8_row_gemv(job, it.get_global_id(0));
            } else {
                mxfp4_row_gemv(job, it.get_global_id(0));
            }
        });
    });
}

static sycl::nd_range<1> wave_range(const WaveJob& job) {
    const size_t threads = static_cast<size_t>(job.n_rows / job.rows_per_sg) * job.wave_sgs;
    return {sycl::range<1>(threads), sycl::range<1>(job.sg_per_wg)};
}

template <bool IsFp8>
static sycl::event submit_wave_gemv(sycl::queue& q, const WaveJob& job) {
    const sycl::nd_range<1> nd = wave_range(job);
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(nd, K6_KERNEL_PROPS, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            wave_gemv<IsFp8>(job, it.get_global_id(0));
        });
    });
}

static sycl::event submit_wave_reduce(sycl::queue& q, const WaveJob& job) {
    const sycl::nd_range<1> nd{sycl::range<1>(job.n_rows / kReduceRows), sycl::range<1>(1)};
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(nd, K6_KERNEL_PROPS, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            wave_reduce(job, it.get_global_id(0));
        });
    });
}

static sycl::event submit_visit_log(sycl::queue& q, const WaveJob& job) {
    const sycl::nd_range<1> nd = wave_range(job);
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(nd, K6_KERNEL_PROPS, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            wave_visit_log(job, it.get_global_id(0));
        });
    });
}

static sycl::event submit_flush(sycl::queue& q, uint32_t* buf) {
    const sycl::nd_range<1> nd{sycl::range<1>(kFlushBytes / 4u / kFlushWords), sycl::range<1>(16)};
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(nd, K6_KERNEL_PROPS, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            flush_page(buf, it.get_global_id(0));
        });
    });
}
#if defined(__clang__)
#pragma clang diagnostic pop
#endif
#undef K6_KERNEL_PROPS

// ---------------------------------------------------------------------------------------------------------------------
// Host: oracle (integer arithmetic only, so host FTZ / fast math cannot touch it)
// ---------------------------------------------------------------------------------------------------------------------
// [k6-host-oracle-begin]

// FP32 bits of (-1)^sign * m * 2^exp2. m < 2^24; results must not need rounding. Overflow gives Inf.
static uint32_t ref_f32_bits(uint32_t sign, uint32_t m, int exp2) {
    const uint32_t s = sign << 31;
    if (m == 0u) return s;
    int msb = 31;
    while (((m >> msb) & 1u) == 0u) --msb;
    const int biased = msb + exp2 + 127;
    if (biased >= 255) return s | K6SW_FP32_POS_INF;
    if (biased >= 1) return s | (static_cast<uint32_t>(biased) << 23) | ((m << (23 - msb)) & 0x007FFFFFu);
    return s | (m << (exp2 + 149));
}

// 2 * |E2M1|
constexpr uint32_t kE2m1Twice[8] = {0u, 1u, 2u, 3u, 4u, 6u, 8u, 12u};

static uint32_t ref_mxfp4(uint32_t code, uint32_t e8m0) {
    if (e8m0 == K6SW_UE8M0_NAN) return K6SW_FP32_QNAN;
    return ref_f32_bits(code >> 3, kE2m1Twice[code & 7u], static_cast<int>(e8m0) - 128);
}

// What a single FP32 factor 2^(e8m0 - 1) makes of the 2^-126-scaled value: 0 * Inf = NaN, anything else * Inf = Inf.
static uint32_t ref_mxfp4_naive(uint32_t code, uint32_t e8m0) {
    if (e8m0 <= 128u || e8m0 == K6SW_UE8M0_NAN) return ref_mxfp4(code, e8m0);
    if ((code & 7u) == 0u) return K6SW_FP32_QNAN;
    return (code >> 3) ? K6SW_FP32_NEG_INF : K6SW_FP32_POS_INF;
}

static uint32_t ref_mxfp4_fp16_scaled(uint32_t code) { return ((code >> 3) << 15) | ((code & 7u) << 9); }

static bool ref_fp8_is_nan(uint32_t code, k6sw_fp8_dialect_t dialect) {
    return dialect == K6SW_FP8_DIALECT_E4M3FN ? (code & 0x7Fu) == 0x7Fu : code == 0x80u;
}

static uint32_t ref_fp8(uint32_t code, k6sw_fp8_dialect_t dialect) {
    if (ref_fp8_is_nan(code, dialect)) return K6SW_FP32_QNAN;
    const int bias = dialect == K6SW_FP8_DIALECT_E4M3FN ? 7 : 8;
    const uint32_t exp = (code >> 3) & 0xFu;
    const uint32_t mant = code & 7u;
    return exp == 0u ? ref_f32_bits(code >> 7, mant, 1 - bias - 3)
                     : ref_f32_bits(code >> 7, 8u | mant, static_cast<int>(exp) - bias - 3);
}

static uint32_t ref_fp8_fp16_scaled(uint32_t code, k6sw_fp8_dialect_t dialect) {
    return ref_fp8_is_nan(code, dialect) ? K6SW_FP16_QNAN : ((code >> 7) << 15) | ((code & 0x7Fu) << 7);
}

static k6sw_folded_scale_t ref_fold(uint32_t e8m0, uint32_t bias_fold) {
    k6sw_folded_scale_t f = {};
    f.e8m0 = static_cast<uint8_t>(e8m0);
    f.bias_fold = static_cast<uint8_t>(bias_fold);
    if (e8m0 == K6SW_UE8M0_NAN) {
        f.scale_direct_bits = f.scale_s1_bits = f.scale_s2_bits = K6SW_FP32_QNAN;
        f.is_nan = 1u;
        return f;
    }
    const uint32_t total = e8m0 + bias_fold + 127u;
    const uint32_t single = e8m0 + bias_fold;
    f.unbiased_exp = static_cast<int32_t>(e8m0) - K6SW_UE8M0_BIAS + static_cast<int32_t>(bias_fold);
    f.scale_s1_bits = (total / 2u) << 23;
    f.scale_s2_bits = (total - total / 2u) << 23;
    f.direct_valid = (single >= 1u && single <= 254u) ? 1u : 0u;
    f.scale_direct_bits = f.direct_valid ? single << 23 : 0u;
    return f;
}

// k6sw_wave_plan_dispatch for the configurations used here (all products fit in 32 bits).
static k6sw_status_t ref_wave_plan(const k6sw_wave_config_t& c, k6sw_wave_plan_t& out) {
    if (c.xe_core_count < K6SW_MIN_XE_CORES || c.xe_core_count > K6SW_MAX_XE_CORES) return K6SW_ERR_BAD_XE_CORES;
    if (c.k_dim == 0u) return K6SW_ERR_BAD_K_DIM;
    if (c.sg_per_wg == 0u || c.sg_per_wg > K6SW_MAX_SG_PER_WG) return K6SW_ERR_BAD_WG_SIZE;
    if (c.grf_count != 128u && c.grf_count != 256u) return K6SW_ERR_BAD_GRF;
    if (c.simd_size != 16u && c.simd_size != 32u) return K6SW_ERR_BAD_SIMD;
    const uint32_t wg_size = c.sg_per_wg * c.simd_size;
    if (c.grf_count == 256u && wg_size > K6SW_XE2_GRF256_MAX_WG) return K6SW_ERR_XE2_GRF256_WG512;
    if (c.grf_count == 128u && wg_size > K6SW_XE2_GRF128_MAX_WG) return K6SW_ERR_XE2_GRF128_WG1024;
    if (c.wg_per_xc_hint > K6SW_MAX_WG_PER_XC || c.max_k_slices_per_sg > K6SW_MAX_K_SLICES_PER_SG) {
        return K6SW_ERR_INVALID_ARG;
    }
    if (c.k_tile > K6SW_MAX_K_TILE) return K6SW_ERR_BAD_K_TILE;
    k6sw_wave_plan_t p = {};
    p.xe_core_count = c.xe_core_count;
    p.sg_per_wg = c.sg_per_wg;
    p.simd_size = c.simd_size;
    p.grf_count = c.grf_count;
    p.wg_per_xc = c.wg_per_xc_hint == 0u ? 1u : c.wg_per_xc_hint;
    p.wg_size = wg_size;
    p.wave_wgs = p.xe_core_count * p.wg_per_xc;
    p.active_sgs_per_wave = p.wave_wgs * p.sg_per_wg;
    p.max_k_slices_per_sg = c.max_k_slices_per_sg == 0u ? K6SW_DEFAULT_K_SLICES_PER_SG : c.max_k_slices_per_sg;
    p.slices_per_wave_cap = p.active_sgs_per_wave * p.max_k_slices_per_sg;
    p.k_dim = c.k_dim;
    p.k_tile = c.k_tile == 0u ? K6SW_DEFAULT_K_TILE : c.k_tile;
    p.total_k_tiles = (c.k_dim - 1u) / p.k_tile + 1u;
    const uint32_t tiles = static_cast<uint32_t>(p.total_k_tiles);
    p.effective_k_slices_per_sg = tiles <= p.active_sgs_per_wave ? 1u : p.max_k_slices_per_sg;
    p.tail_k_elems = c.k_dim - (tiles - 1u) * p.k_tile;
    p.num_waves = (tiles - 1u) / p.slices_per_wave_cap + 1u;
    p.last_wave_tiles = tiles - (p.num_waves - 1u) * p.slices_per_wave_cap;
    const bool dual = p.last_wave_tiles > p.active_sgs_per_wave;
    p.last_wave_active_sgs = dual ? p.active_sgs_per_wave : p.last_wave_tiles;
    p.last_wave_dual_slice_sgs = dual ? p.last_wave_tiles - p.active_sgs_per_wave : 0u;
    p.wave_occupancy_bp = static_cast<uint32_t>(p.total_k_tiles * 10000u /
                                                (static_cast<uint64_t>(p.num_waves) * p.slices_per_wave_cap));
    out = p;
    return K6SW_OK;
}

// [k6-host-oracle-end]

// ---------------------------------------------------------------------------------------------------------------------
// Host: data, reference GEMV and comparison
// ---------------------------------------------------------------------------------------------------------------------

struct SplitMix64 {
    uint64_t state;
    explicit SplitMix64(uint64_t seed) : state(seed) {}
    uint64_t next() {
        uint64_t z = (state += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    double unit() { return static_cast<double>(next() >> 11) * (1.0 / 9007199254740992.0); }
};

static uint32_t f32_to_bits(float v) {
    uint32_t b = 0;
    std::memcpy(&b, &v, sizeof(b));
    return b;
}

static float bits_to_f32(uint32_t b) {
    float v = 0.0f;
    std::memcpy(&v, &b, sizeof(v));
    return v;
}

static bool is_nan_bits(uint32_t b) { return (b & 0x7FFFFFFFu) > K6SW_FP32_POS_INF; }

struct GemvData {
    bool fp8 = false;
    bool exact = false;  // every partial sum is an integer multiple of a fixed unit below 2^24: no rounding in any order
    uint32_t n_rows = 0;
    uint32_t k_dim = 0;
    std::vector<uint32_t> weights;
    std::vector<uint32_t> scales;
    std::vector<float> x;
    uint64_t high_scale_blocks = 0;  // e8m0 >= 129
    std::vector<double> ref;         // FP64 sum of the exactly decoded products
    std::vector<double> abs_sum;     // sum of |w * x|, for the rounding bound

    uint64_t weight_bytes() const { return (weights.size() + scales.size()) * 4ull; }
};

// exact: units are 0.5 (MXFP4) and 2^-4 (FP8). Worst case |sum| / unit = 14336 * 4 * 96 * 2 = 11.0e6 for MXFP4 and
// 14336 * 4 * 7.5 * 16 = 6.9e6 for FP8, both below 2^24 = 16.8e6.
static GemvData make_gemv_data(bool fp8, bool exact, uint32_t n_rows, uint32_t k_dim) {
    if (k_dim % kRowChunk != 0u || k_dim > 14336u) throw std::runtime_error("unsupported K");
    GemvData d;
    d.fp8 = fp8;
    d.exact = exact;
    d.n_rows = n_rows;
    d.k_dim = k_dim;
    SplitMix64 rng(0x6B365F7377617200ull ^ (static_cast<uint64_t>(k_dim) << 8) ^ (fp8 ? 1u : 0u) ^ (exact ? 2u : 0u));
    d.x.resize(k_dim);
    for (float& v : d.x) {
        v = exact ? static_cast<float>(static_cast<int>(rng.next() % 9u) - 4)
                  : static_cast<float>(rng.unit() * 2.0 - 1.0);
    }
    const size_t elems = static_cast<size_t>(n_rows) * k_dim;
    d.ref.assign(n_rows, 0.0);
    d.abs_sum.assign(n_rows, 0.0);
    if (fp8) {
        double value[256];
        for (uint32_t c = 0; c < 256u; ++c) {
            value[c] = ref_fp8_is_nan(c, K6SW_FP8_DIALECT_E4M3FN)
                           ? 0.0
                           : static_cast<double>(bits_to_f32(ref_fp8(c, K6SW_FP8_DIALECT_E4M3FN)));
        }
        d.weights.resize(elems / 4u);
        for (uint32_t& w : d.weights) {
            uint64_t r = rng.next();
            w = 0u;
            for (int i = 0; i < 4; ++i, r >>= 16) {
                const uint32_t sign = (static_cast<uint32_t>(r) & 1u) << 7;
                const uint32_t pick = static_cast<uint32_t>(r >> 1) & 0x7FFFu;
                // exact: exponent field 6..9. Otherwise every magnitude below 16.0, subnormals and zero included.
                const uint32_t mag = exact ? 0x30u + pick % 0x20u : pick % 0x58u;
                w |= (sign | mag) << (8 * i);
            }
        }
        for (uint32_t r = 0; r < n_rows; ++r) {
            const uint32_t* row = d.weights.data() + static_cast<size_t>(r) * (k_dim / 4u);
            double sum = 0.0, mag = 0.0;
            for (uint32_t k = 0; k < k_dim; ++k) {
                const double p = value[(row[k / 4u] >> (8u * (k % 4u))) & 0xFFu] * static_cast<double>(d.x[k]);
                sum += p;
                mag += std::fabs(p);
            }
            d.ref[r] = sum;
            d.abs_sum[r] = mag;
        }
        return d;
    }

    double value[16];
    for (uint32_t c = 0; c < 16u; ++c) value[c] = (c & 8u ? -0.5 : 0.5) * static_cast<double>(kE2m1Twice[c & 7u]);
    const size_t blocks = elems / kBlockElems;
    d.weights.resize(blocks * 4u);
    d.scales.assign(blocks / 4u, 0u);
    for (uint32_t& w : d.weights) w = static_cast<uint32_t>(rng.next() >> 32);
    for (size_t b = 0; b < blocks; ++b) {
        const uint64_t r = rng.next();
        uint32_t e = 0u;
        if (exact) {
            e = 127u + static_cast<uint32_t>(r % 5u);
        } else {
            e = (r & 15u) == 0u ? 129u + static_cast<uint32_t>((r >> 8) % 8u) : 120u + static_cast<uint32_t>((r >> 8) % 9u);
        }
        if (e >= 129u) ++d.high_scale_blocks;
        d.scales[b / 4u] |= e << (8u * (b % 4u));
    }
    const uint32_t row_blocks = k_dim / kBlockElems;
    for (uint32_t r = 0; r < n_rows; ++r) {
        double sum = 0.0, mag = 0.0;
        for (uint32_t b = 0; b < row_blocks; ++b) {
            const size_t block = static_cast<size_t>(r) * row_blocks + b;
            const uint32_t e = (d.scales[block / 4u] >> (8u * (block % 4u))) & 0xFFu;
            double block_sum = 0.0, block_mag = 0.0;
            for (uint32_t i = 0; i < kBlockElems; ++i) {
                const uint32_t code = (d.weights[block * 4u + i / 8u] >> (4u * (i % 8u))) & 0xFu;
                const double p = value[code] * static_cast<double>(d.x[b * kBlockElems + i]);
                block_sum += p;
                block_mag += std::fabs(p);
            }
            const double scale = std::ldexp(1.0, static_cast<int>(e) - K6SW_UE8M0_BIAS);
            sum += block_sum * scale;
            mag += block_mag * scale;
        }
        d.ref[r] = sum;
        d.abs_sum[r] = mag;
    }
    return d;
}

struct GemvCheck {
    double max_abs_err = 0.0;
    uint32_t bad_rows = 0;
};

// exact data: FP32 bits must match (the sign of a zero sum is ignored). Otherwise the error must stay inside the
// rounding bound of a K/32-long FP32 chain plus the lane and partial-sum reductions.
static GemvCheck check_gemv(const GemvData& d, const std::vector<float>& y) {
    GemvCheck c;
    const double unit = (static_cast<double>(d.k_dim) / 32.0 + 96.0) * 0x1p-24;
    for (uint32_t r = 0; r < d.n_rows; ++r) {
        const uint32_t got = f32_to_bits(y[r]);
        if ((got & K6SW_FP32_POS_INF) == K6SW_FP32_POS_INF) {  // NaN or Inf; a float compare could be folded away
            ++c.bad_rows;
            continue;
        }
        const double err = std::fabs(static_cast<double>(y[r]) - d.ref[r]);
        if (err > c.max_abs_err) c.max_abs_err = err;
        bool ok = err <= unit * d.abs_sum[r];
        if (d.exact) {
            const uint32_t want = f32_to_bits(static_cast<float>(d.ref[r]));
            ok = got == want || ((got | want) << 1) == 0u;
        }
        if (!ok) ++c.bad_rows;
    }
    return c;
}

// ---------------------------------------------------------------------------------------------------------------------
// Host: device resources
// ---------------------------------------------------------------------------------------------------------------------

struct QueueDrainGuard {
    sycl::queue q;
    explicit QueueDrainGuard(sycl::queue& q_) : q(q_) {}
    QueueDrainGuard(const QueueDrainGuard&) = delete;
    QueueDrainGuard& operator=(const QueueDrainGuard&) = delete;
    ~QueueDrainGuard() noexcept {
        try {
            q.wait_and_throw();
        } catch (...) {
            std::fprintf(stderr, "FATAL: queue drain failed; aborting to avoid freeing live DMA buffers\n");
            std::abort();
        }
    }
};

template <typename T>
struct DeviceBuffer {
    T* ptr = nullptr;
    sycl::queue* q = nullptr;
    size_t count = 0;

    DeviceBuffer(sycl::queue& queue, size_t n) : q(&queue), count(n) {
        ptr = sycl::aligned_alloc_device<T>(16, n, queue);
        if (ptr == nullptr) throw std::runtime_error("sycl::aligned_alloc_device failed");
    }
    ~DeviceBuffer() noexcept {
        if (ptr != nullptr && q != nullptr) {
            bool drained = false;
            try {
                q->wait_and_throw();
                drained = true;
            } catch (...) {}
            if (drained) {
                try { sycl::free(ptr, *q); } catch (...) {}
            } else {
                // Quarantine pointer on unknown DMA completion (never free in-flight USM).
                std::fprintf(stderr, "WARN: wait_and_throw failed; quarantining device buffer\n");
            }
        }
    }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    void upload(const std::vector<T>& src) {
        if (src.size() > count) throw std::runtime_error("upload larger than the buffer");
        if (!src.empty()) {
            try {
                q->memcpy(ptr, src.data(), src.size() * sizeof(T)).wait_and_throw();
            } catch (...) {
                std::fprintf(stderr, "FATAL: upload wait failed; aborting to protect DMA endpoints\n");
                std::abort();
            }
        }
    }
    void poison() { q->memset(ptr, 0xA5, count * sizeof(T)).wait_and_throw(); }
    std::vector<T> download() const {
        std::vector<T> dst(count);
        try {
            q->memcpy(dst.data(), ptr, count * sizeof(T)).wait_and_throw();
        } catch (...) {
            std::fprintf(stderr, "FATAL: download wait failed; aborting to protect DMA endpoints\n");
            std::abort();
        }
        return dst;
    }
};

// The first B70 through Level Zero, else the first B70, else the first Intel GPU.
static sycl::device pick_intel_gpu() {
    sycl::device best;
    int best_score = 0;
    for (const auto& plat : sycl::platform::get_platforms()) {
        for (const auto& dev : plat.get_devices(sycl::info::device_type::gpu)) {
            uint32_t vendor = 0;
            try { vendor = dev.get_info<sycl::info::device::vendor_id>(); } catch (...) {}
            if (vendor != 0x8086u) continue;
            const std::string name = dev.get_info<sycl::info::device::name>();
            int score = 1;
            if (name.find("B70") != std::string::npos) score += 2;
            if (dev.get_backend() == sycl::backend::ext_oneapi_level_zero) score += 1;
            if (score > best_score) {
                best = dev;
                best_score = score;
            }
        }
    }
    if (best_score == 0) throw std::runtime_error("No Intel GPU device found");
    return best;
}

// ---------------------------------------------------------------------------------------------------------------------
// Suites 1-3: exhaustive decode
// ---------------------------------------------------------------------------------------------------------------------

// Block e holds scale e and all 16 codes twice, in ascending then descending order, so each code is seen in two lanes.
static uint32_t suite_code(uint32_t lane) { return lane < 16u ? lane : 31u - lane; }

static bool run_mxfp4_suites(sycl::queue& q) {
    std::vector<uint32_t> packed(256u * 4u, 0u), scales(64u, 0u);
    for (uint32_t e = 0; e < 256u; ++e) {
        for (uint32_t i = 0; i < 32u; ++i) packed[e * 4u + i / 8u] |= suite_code(i) << (4u * (i % 8u));
        scales[e / 4u] |= e << (8u * (e % 4u));
    }
    DeviceBuffer<uint32_t> dev_q(q, packed.size()), dev_s(q, scales.size());
    DeviceBuffer<uint32_t> dev_out(q, 256u * 32u), dev_raw(q, 256u * 32u), dev_fp16(q, 256u * 16u), dev_fold(q, 256u * 4u);
    QueueDrainGuard drain(q);
    dev_q.upload(packed);
    dev_s.upload(scales);
    const MxDecodeJob job{dev_q.ptr, dev_s.ptr, dev_out.ptr, dev_raw.ptr, dev_fp16.ptr, dev_fold.ptr};
    const auto poison = [&] {
        dev_out.poison();
        dev_raw.poison();
        dev_fp16.poison();
        dev_fold.poison();
    };

    // Naive single factor: must be wrong exactly where the oracle says 2^(e8m0 - 1) overflows, and only there.
    poison();
    submit_mx_decode<MxPath::Fp32Naive>(q, job).wait_and_throw();
    bool ok = true;
    {
        const std::vector<uint32_t> out = dev_out.download();
        uint32_t corrupt = 0, zero_to_nan = 0, finite_to_inf = 0, outside = 0, expected = 0, unexpected = 0;
        uint32_t lo = 256u, hi = 0u;
        for (uint32_t e = 0; e < 256u; ++e) {
            for (uint32_t i = 0; i < 32u; ++i) {
                const uint32_t code = suite_code(i);
                const uint32_t got = out[e * 32u + i], want = ref_mxfp4(code, e), naive = ref_mxfp4_naive(code, e);
                if (got != naive && !(is_nan_bits(got) && is_nan_bits(naive))) ++unexpected;
                if (i >= 16u) continue;  // count each (code, scale) pair once
                if (naive != want) ++expected;
                if (got == want) continue;
                ++corrupt;
                if (is_nan_bits(got)) ++zero_to_nan; else ++finite_to_inf;
                if (e < 129u || e > 254u) ++outside;
                lo = std::min(lo, e);
                hi = std::max(hi, e);
            }
        }
        const bool pass = corrupt > 0u && corrupt == expected && outside == 0u && unexpected == 0u;
        ok = ok && pass;
        std::printf("[suite1 naive ] single scale 2^(e8m0-1): %u of 4096 pairs corrupted (expected %u), e8m0 in "
                    "[%u..%u], 0->NaN=%u finite->Inf=%u, outside [129..254]=%u, unpredicted=%u  %s\n",
                    corrupt, expected, lo, hi, zero_to_nan, finite_to_inf, outside, unexpected, pass ? "OK" : "FAIL");
    }

    for (const bool fp16 : {false, true}) {
        poison();
        if (fp16) {
            submit_mx_decode<MxPath::Fp16Safe>(q, job).wait_and_throw();
        } else {
            submit_mx_decode<MxPath::Fp32Safe>(q, job).wait_and_throw();
        }
        const std::vector<uint32_t> out = dev_out.download(), raw = dev_raw.download();
        const std::vector<uint32_t> unpacked = dev_fp16.download(), fold = dev_fold.download();
        const uint32_t bias_fold = static_cast<uint32_t>(fp16 ? K6SW_E2M1_FP16_BIAS_FOLD : K6SW_E2M1_FP32_BIAS_FOLD);
        uint32_t diffs = 0, lane_diffs = 0, raw_diffs = 0, unpack_diffs = 0, fold_diffs = 0, split_scales = 0;
        for (uint32_t e = 0; e < 256u; ++e) {
            for (uint32_t i = 0; i < 32u; ++i) {
                const uint32_t code = suite_code(i), at = e * 32u + i;
                const uint32_t want = ref_mxfp4(code, e);
                if (out[at] != want) {
                    if (i < 16u) ++diffs;
                    if (++lane_diffs <= 5u) {
                        std::fprintf(stderr, "ERROR: %s code=%u e8m0=%u lane=%u got=%08X want=%08X\n",
                                     fp16 ? "FP16x2" : "FP32", code, e, i, out[at], want);
                    }
                }
                // Without the override the product itself must already be right, and NaN for the 0xFF scale.
                if (e == K6SW_UE8M0_NAN ? !is_nan_bits(raw[at]) : raw[at] != want) ++raw_diffs;
                if (fp16 && ((unpacked[e * 16u + i / 2u] >> (16u * (i % 2u))) & 0xFFFFu) != ref_mxfp4_fp16_scaled(code)) {
                    ++unpack_diffs;
                }
            }
            const k6sw_folded_scale_t f = ref_fold(e, bias_fold);
            if (fold[e * 4u] != f.scale_s1_bits || fold[e * 4u + 1u] != f.scale_s2_bits ||
                fold[e * 4u + 2u] != f.scale_direct_bits) {
                ++fold_diffs;
            }
            // direct_valid is a don't-care for the NaN scale on the device: all factors are NaN there.
            if (e != K6SW_UE8M0_NAN && fold[e * 4u + 3u] != f.direct_valid) ++fold_diffs;
            if (f.direct_valid == 0u && f.is_nan == 0u) ++split_scales;
        }
        const bool pass = lane_diffs == 0u && raw_diffs == 0u && unpack_diffs == 0u && fold_diffs == 0u;
        ok = ok && pass;
        std::printf("[suite%d %s] K6 SWAR + split scale: %u bit diffs in 4096 pairs (%u in 8192 lanes), raw=%u "
                    "unpack=%u fold=%u, %u scales use the split (e8m0 >= %u)  %s\n",
                    fp16 ? 2 : 1, fp16 ? "fp16x2" : "fp32  ", diffs, lane_diffs, raw_diffs, unpack_diffs, fold_diffs,
                    split_scales, 255u - bias_fold, pass ? "OK" : "FAIL");
        std::fflush(stdout);
    }
    return ok;
}

static bool run_fp8_suite(sycl::queue& q) {
    std::vector<uint32_t> codes(64u, 0u);
    for (uint32_t c = 0; c < 256u; ++c) codes[c / 4u] |= c << (8u * (c % 4u));
    DeviceBuffer<uint32_t> dev_codes(q, codes.size());
    DeviceBuffer<uint32_t> dev_scaled(q, 256u), dev_exact(q, 256u), dev_fp16(q, 128u);
    QueueDrainGuard drain(q);
    dev_codes.upload(codes);
    const Fp8DecodeJob job{dev_codes.ptr, dev_scaled.ptr, dev_exact.ptr, dev_fp16.ptr};
    bool ok = true;
    for (const k6sw_fp8_dialect_t dialect : {K6SW_FP8_DIALECT_E4M3FN, K6SW_FP8_DIALECT_E4M3FNUZ}) {
        const bool fn = dialect == K6SW_FP8_DIALECT_E4M3FN;
        dev_scaled.poison();
        dev_exact.poison();
        dev_fp16.poison();
        if (fn) {
            submit_fp8_decode<true>(q, job).wait_and_throw();
        } else {
            submit_fp8_decode<false>(q, job).wait_and_throw();
        }
        const std::vector<uint32_t> scaled = dev_scaled.download(), exact = dev_exact.download();
        const std::vector<uint32_t> fp16 = dev_fp16.download();
        uint32_t scaled_diffs = 0, exact_diffs = 0, fp16_diffs = 0;
        for (uint32_t c = 0; c < 256u; ++c) {
            const uint32_t want = ref_fp8(c, dialect);
            if (exact[c] != want) ++exact_diffs;
            if (((fp16[c / 2u] >> (16u * (c % 2u))) & 0xFFFFu) != ref_fp8_fp16_scaled(c, dialect)) ++fp16_diffs;
            if (scaled[c] != want && ++scaled_diffs <= 5u) {
                std::fprintf(stderr, "ERROR: FP8 %s code=%02X got=%08X want=%08X\n", fn ? "E4M3FN" : "E4M3FNUZ", c,
                             scaled[c], want);
            }
        }
        // Literal values, independent of the oracle: 1.0 / 0.5, NaN / +240, -0.0 / NaN.
        const uint32_t k38 = fn ? 0x3F800000u : 0x3F000000u;
        const uint32_t k7f = fn ? 0x7FC00000u : 0x43700000u;
        const uint32_t k80 = fn ? 0x80000000u : 0x7FC00000u;
        const bool dialect_ok = scaled[0x38] == k38 && scaled[0x7F] == k7f && scaled[0x80] == k80 &&
                                exact[0x38] == k38 && exact[0x7F] == k7f && exact[0x80] == k80;
        const bool pass = scaled_diffs == 0u && exact_diffs == 0u && fp16_diffs == 0u && dialect_ok;
        ok = ok && pass;
        std::printf("[suite3 %-8s] 256 codes: scaled*fold diffs=%u integer diffs=%u fp16 diffs=%u | 0x38=%08X "
                    "0x7F=%08X 0x80=%08X  %s\n",
                    fn ? "E4M3FN" : "E4M3FNUZ", scaled_diffs, exact_diffs, fp16_diffs, scaled[0x38], scaled[0x7F],
                    scaled[0x80], pass ? "OK" : "FAIL");
    }
    std::fflush(stdout);
    return ok;
}

// ---------------------------------------------------------------------------------------------------------------------
// GEMV setup shared by suite 4 and the benchmarks
// ---------------------------------------------------------------------------------------------------------------------

struct WaveShape {
    uint32_t xe_core_count;
    uint32_t sg_per_wg;
    uint32_t k_tile;  // 0 = smallest multiple of 128 that folds all of K into one wave
    uint32_t rows_per_sg;
};

static k6sw_wave_plan_t plan_wave(const WaveShape& s, uint32_t k_dim) {
    uint32_t k_tile = s.k_tile;
    if (k_tile == 0u) {
        const uint32_t slots = s.xe_core_count * s.sg_per_wg * K6SW_DEFAULT_K_SLICES_PER_SG;
        k_tile = ((k_dim + slots * kChunk - 1u) / (slots * kChunk)) * kChunk;
    }
    // simd_size is the planner's launch-guard width; the ESIMD work-group itself holds sg_per_wg threads.
    const k6sw_wave_config_t cfg{s.xe_core_count, s.sg_per_wg, 16u, 128u, 1u, K6SW_DEFAULT_K_SLICES_PER_SG, k_dim, k_tile};
    k6sw_wave_plan_t plan = {};
    const k6sw_status_t st = ref_wave_plan(cfg, plan);
    if (st != K6SW_OK) throw std::runtime_error("wave plan rejected, status " + std::to_string(static_cast<int>(st)));
    if (k_tile % kChunk != 0u || k_dim % kChunk != 0u) throw std::runtime_error("K and k_tile must be multiples of 128");
    return plan;
}

struct GemvBuffers {
    DeviceBuffer<uint32_t> weights;
    DeviceBuffer<uint32_t> scales;
    DeviceBuffer<float> x;
    DeviceBuffer<float> y;

    GemvBuffers(sycl::queue& q, const GemvData& d)
        : weights(q, d.weights.size()), scales(q, d.scales.empty() ? 4u : d.scales.size()), x(q, d.x.size()),
          y(q, d.n_rows) {
        weights.upload(d.weights);
        scales.upload(d.scales);
        x.upload(d.x);
    }
};

static WaveJob make_wave_job(const GemvBuffers& b, const GemvData& d, const k6sw_wave_plan_t& p, uint32_t rows_per_sg,
                             float* partial, uint32_t* visit_log) {
    if (rows_per_sg == 0u || rows_per_sg % kBandRows != 0u || d.n_rows % rows_per_sg != 0u ||
        d.n_rows % kReduceRows != 0u) {
        throw std::runtime_error("unsupported row split");
    }
    WaveJob j{};
    j.weights = b.weights.ptr;
    j.scales = b.scales.ptr;
    j.x = b.x.ptr;
    j.partial = partial;
    j.y = b.y.ptr;
    j.visit_log = visit_log;
    j.n_rows = d.n_rows;
    j.k_dim = d.k_dim;
    j.rows_per_sg = rows_per_sg;
    j.xe_core_count = p.xe_core_count;
    j.wg_per_xc = p.wg_per_xc;
    j.sg_per_wg = p.sg_per_wg;
    j.wave_sgs = p.active_sgs_per_wave;
    j.k_slices_per_sg = p.max_k_slices_per_sg;
    j.num_waves = p.num_waves;
    j.k_tile = p.k_tile;
    j.tail_k = p.tail_k_elems;
    j.total_k_tiles = static_cast<uint32_t>(p.total_k_tiles);
    return j;
}

static double event_us(const sycl::event& first, const sycl::event& last) {
    const uint64_t t0 = first.get_profiling_info<sycl::info::event_profiling::command_start>();
    const uint64_t t1 = last.get_profiling_info<sycl::info::event_profiling::command_end>();
    return static_cast<double>(t1 - t0) * 1e-3;
}

// GPU time of one baseline GEMV.
static double run_row_gemv(sycl::queue& q, const RowJob& job, uint32_t n_rows, bool fp8) {
    sycl::event e = fp8 ? submit_row_gemv<true>(q, job, n_rows) : submit_row_gemv<false>(q, job, n_rows);
    q.wait_and_throw();
    return event_us(e, e);
}

// GPU time of one K6 GEMV, from the start of the GEMV kernel to the end of the reduction, gap included.
static double run_wave_gemv(sycl::queue& q, const WaveJob& job, bool fp8) {
    sycl::event gemv = fp8 ? submit_wave_gemv<true>(q, job) : submit_wave_gemv<false>(q, job);
    sycl::event reduce = submit_wave_reduce(q, job);
    q.wait_and_throw();
    return event_us(gemv, reduce);
}

// ---------------------------------------------------------------------------------------------------------------------
// Suite 4: wave-folding bijection + GEMV parity
// ---------------------------------------------------------------------------------------------------------------------

static bool run_wave_suite(sycl::queue& q, const GemvData& mx, const GemvData& fp8) {
    GemvBuffers mx_buf(q, mx), fp8_buf(q, fp8);
    QueueDrainGuard drain_inputs(q);
    bool ok = true;
    for (const uint32_t cores : {K6SW_XE_CORES_B70, K6SW_XE_CORES_B580_B65S, K6SW_XE_CORES_B50}) {
        const WaveShape shapes[] = {
            {cores, 1u, 0u, 32u},    // benchmark shape: one wave
            {cores, 1u, 128u, 16u},  // more tiles than one wave holds
            {cores, 2u, 128u, 32u},  // two threads per work-group
            {cores, 1u, 384u, 8u},   // K is not a multiple of k_tile: short tail tile
        };
        for (const WaveShape& s : shapes) {
            const k6sw_wave_plan_t plan = plan_wave(s, mx.k_dim);
            const uint32_t tiles = static_cast<uint32_t>(plan.total_k_tiles);
            const uint32_t slots = plan.num_waves * plan.max_k_slices_per_sg;
            const size_t threads = static_cast<size_t>(mx.n_rows / s.rows_per_sg) * plan.active_sgs_per_wave;
            DeviceBuffer<float> partial(q, static_cast<size_t>(plan.active_sgs_per_wave) * mx.n_rows);
            DeviceBuffer<uint32_t> log(q, threads * slots * kLogWords);
            QueueDrainGuard drain(q);
            const WaveJob job = make_wave_job(mx_buf, mx, plan, s.rows_per_sg, partial.ptr, log.ptr);

            log.poison();
            submit_visit_log(q, job).wait_and_throw();
            const std::vector<uint32_t> rec = log.download();
            std::vector<uint32_t> visits(static_cast<size_t>(mx.n_rows) * tiles, 0u);
            uint64_t bad_records = 0, idle = 0;
            for (size_t t = 0; t < threads; ++t) {
                // Thread -> (band, SG) as nd_range numbers them; tile as k6sw_wave_lookup_slot defines it.
                const uint32_t sg = static_cast<uint32_t>(t % plan.active_sgs_per_wave);
                const uint32_t first_row = static_cast<uint32_t>(t / plan.active_sgs_per_wave) * s.rows_per_sg;
                for (uint32_t i = 0; i < slots; ++i) {
                    const uint32_t* r = rec.data() + (t * slots + i) * kLogWords;
                    const uint32_t wave = i / plan.max_k_slices_per_sg, slot = i % plan.max_k_slices_per_sg;
                    const uint32_t tile = wave * plan.slices_per_wave_cap + slot * plan.active_sgs_per_wave + sg;
                    if (tile >= tiles) {
                        ++idle;
                        if ((r[0] | r[1] | r[2] | r[3]) != 0u) ++bad_records;
                        continue;
                    }
                    const uint32_t len = tile + 1u == tiles ? plan.tail_k_elems : plan.k_tile;
                    if (r[0] != tile + 1u || r[1] != first_row || r[2] != tile * plan.k_tile || r[3] != len) ++bad_records;
                    // Count what the GPU reported, not what was expected.
                    if (r[0] == 0u || r[0] > tiles || r[1] > mx.n_rows - s.rows_per_sg) continue;
                    for (uint32_t row = r[1]; row < r[1] + s.rows_per_sg; ++row) {
                        ++visits[static_cast<size_t>(row) * tiles + (r[0] - 1u)];
                    }
                }
            }
            uint64_t missed = 0, repeated = 0;
            for (const uint32_t v : visits) {
                if (v == 0u) ++missed;
                if (v > 1u) ++repeated;
            }

            uint32_t bad_rows[2] = {0u, 0u};
            for (const bool is_fp8 : {false, true}) {
                const GemvData& d = is_fp8 ? fp8 : mx;
                GemvBuffers& b = is_fp8 ? fp8_buf : mx_buf;
                partial.poison();
                b.y.poison();
                run_wave_gemv(q, make_wave_job(b, d, plan, s.rows_per_sg, partial.ptr, nullptr), is_fp8);
                bad_rows[is_fp8 ? 1 : 0] = check_gemv(d, b.y.download()).bad_rows;
            }
            const bool pass = bad_records == 0u && missed == 0u && repeated == 0u && bad_rows[0] == 0u && bad_rows[1] == 0u;
            ok = ok && pass;
            std::printf("[suite4 xe=%2u] sg/wg=%u k_tile=%3u tail=%3u tiles=%3u waves=%u dual_sgs(last)=%2u idle=%llu | "
                        "(row,tile) pairs=%zu missed=%llu repeated=%llu bad_rec=%llu | exact GEMV bad rows: mxfp4=%u "
                        "fp8=%u  %s\n",
                        cores, plan.sg_per_wg, plan.k_tile, plan.tail_k_elems, tiles, plan.num_waves,
                        plan.last_wave_dual_slice_sgs, static_cast<unsigned long long>(idle), visits.size(),
                        static_cast<unsigned long long>(missed), static_cast<unsigned long long>(repeated),
                        static_cast<unsigned long long>(bad_records), bad_rows[0], bad_rows[1], pass ? "OK" : "FAIL");
            std::fflush(stdout);
        }
    }
    return ok;
}

// ---------------------------------------------------------------------------------------------------------------------
// Benchmarks
// ---------------------------------------------------------------------------------------------------------------------

constexpr int kWarmup = 3;
constexpr uint32_t kBenchRowsPerSg = 32u;

static double mean_of(const std::vector<double>& v) {
    double s = 0.0;
    for (const double x : v) s += x;
    return v.empty() ? 0.0 : s / static_cast<double>(v.size());
}

static double percentile(std::vector<double> v, double p) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    return v[static_cast<size_t>(p * static_cast<double>(v.size() - 1) + 0.5)];
}

static double gbps(uint64_t bytes, double us) { return us > 0.0 ? static_cast<double>(bytes) / (us * 1e3) : 0.0; }

static bool print_arm(const char* label, const std::vector<double>& us, const GemvData& d, const GemvCheck& c) {
    const double mean = mean_of(us);
    std::printf("  %s: mean=%8.2f us p50=%8.2f us p99=%8.2f us | %7.2f GB/s (mean) | max_abs_err=%.3e bad_rows=%u  %s\n",
                label, mean, percentile(us, 0.50), percentile(us, 0.99), gbps(d.weight_bytes(), mean), c.max_abs_err,
                c.bad_rows, c.bad_rows == 0u ? "OK" : "FAIL");
    std::fflush(stdout);
    return c.bad_rows == 0u;
}

static bool run_abba(sycl::queue& q, uint32_t* flush, const GemvData& d, int iters) {
    const k6sw_wave_plan_t plan = plan_wave({K6SW_XE_CORES_B70, 1u, 0u, kBenchRowsPerSg}, d.k_dim);
    GemvBuffers buf(q, d);
    DeviceBuffer<float> partial(q, static_cast<size_t>(plan.active_sgs_per_wave) * d.n_rows);
    QueueDrainGuard drain(q);
    const RowJob row_job{buf.weights.ptr, buf.scales.ptr, buf.x.ptr, buf.y.ptr, d.k_dim};
    const WaveJob wave_job = make_wave_job(buf, d, plan, kBenchRowsPerSg, partial.ptr, nullptr);

    std::printf("[bench%d %s] N=%u K=%u M=1, %llu weight bytes read per GEMV + %u B x", d.fp8 ? 2 : 1,
                d.fp8 ? "FP8 E4M3FN" : "MXFP4", d.n_rows, d.k_dim, static_cast<unsigned long long>(d.weight_bytes()),
                d.k_dim * 4u);
    if (!d.fp8) std::printf(", %llu blocks with e8m0 >= 129", static_cast<unsigned long long>(d.high_scale_blocks));
    std::printf("\n  A = per-lane %s decode, 1 row/thread | B = K6 SWAR decode, xe_core_count=%u, k_tile=%u, "
                "%llu tiles on %u SGs, up to %u K-slices/SG, reduction included\n",
                d.fp8 ? "branchy" : "table + scale branch", plan.xe_core_count, plan.k_tile,
                static_cast<unsigned long long>(plan.total_k_tiles), plan.active_sgs_per_wave,
                plan.effective_k_slices_per_sg);

    // Poison and flush are finished before the timed launch and are not part of the event times.
    const auto run_once = [&](bool is_b) {
        buf.y.poison();
        if (is_b) partial.poison();
        submit_flush(q, flush).wait_and_throw();
        return is_b ? run_wave_gemv(q, wave_job, d.fp8) : run_row_gemv(q, row_job, d.n_rows, d.fp8);
    };
    for (int w = 0; w < kWarmup; ++w) {
        run_once(false);
        run_once(true);
    }
    const char* labels[4] = {"A1", "B1", "B2", "A2"};
    const bool arm_is_b[4] = {false, true, true, false};
    bool ok = true;
    double mean_us[2] = {0.0, 0.0};
    for (int a = 0; a < 4; ++a) {
        std::vector<double> us;
        us.reserve(static_cast<size_t>(iters));
        for (int i = 0; i < iters; ++i) us.push_back(run_once(arm_is_b[a]));
        const GemvCheck c = check_gemv(d, buf.y.download());  // output of the last timed run
        ok = print_arm(labels[a], us, d, c) && ok;
        mean_us[arm_is_b[a] ? 1 : 0] += 0.5 * mean_of(us);
    }
    std::printf("  speedup B/A = %.3fx (A %.2f us -> B %.2f us; above 1 means K6 is faster)\n",
                mean_us[1] > 0.0 ? mean_us[0] / mean_us[1] : 0.0, mean_us[0], mean_us[1]);
    std::fflush(stdout);
    return ok;
}

// Other core counts only change the dispatch plan; the kernels still run on all cores of this card.
static bool run_core_sweep(sycl::queue& q, uint32_t* flush, const GemvData& d, int iters) {
    GemvBuffers buf(q, d);
    QueueDrainGuard drain_inputs(q);
    std::printf("[bench3 MXFP4] runtime xe_core_count sweep, N=%u K=%u, integer-exact data (bit parity required). Plans "
                "for 20 and 16 cores run on this card: not a B580/B50 speed.\n", d.n_rows, d.k_dim);
    bool ok = true;
    for (const uint32_t cores : {K6SW_XE_CORES_B70, K6SW_XE_CORES_B580_B65S, K6SW_XE_CORES_B50}) {
        const k6sw_wave_plan_t plan = plan_wave({cores, 1u, 0u, kBenchRowsPerSg}, d.k_dim);
        DeviceBuffer<float> partial(q, static_cast<size_t>(plan.active_sgs_per_wave) * d.n_rows);
        QueueDrainGuard drain(q);
        const WaveJob job = make_wave_job(buf, d, plan, kBenchRowsPerSg, partial.ptr, nullptr);
        std::vector<double> us;
        for (int i = 0; i < kWarmup + iters; ++i) {
            buf.y.poison();
            partial.poison();
            submit_flush(q, flush).wait_and_throw();
            const double t = run_wave_gemv(q, job, d.fp8);
            if (i >= kWarmup) us.push_back(t);
        }
        char label[64];
        std::snprintf(label, sizeof(label), "xe=%2u k_tile=%3u waves=%u", cores, plan.k_tile, plan.num_waves);
        ok = print_arm(label, us, d, check_gemv(d, buf.y.download())) && ok;
    }
    return ok;
}

static bool parse_cli(int argc, char** argv, int& iters) {
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--iters") != 0 || i + 1 >= argc) return false;
        const char* s = argv[++i];
        uint32_t v = 0;
        if (*s == '\0') return false;
        for (; *s != '\0'; ++s) {
            if (*s < '0' || *s > '9') return false;
            v = v * 10u + static_cast<uint32_t>(*s - '0');
            if (v > 100000u) return false;
        }
        if (v == 0u) return false;
        iters = static_cast<int>(v);
    }
    return true;
}

} // namespace

int main(int argc, char** argv) {
    int iters = 40;
    if (!parse_cli(argc, argv, iters)) {
        std::fprintf(stderr, "Usage: %s [--iters <1..100000>]\n", argv[0]);
        return 2;
    }
    bool ok = true;
    try {
        const auto on_async_error = [](sycl::exception_list errors) {
            for (const std::exception_ptr& e : errors) std::rethrow_exception(e);
        };
        sycl::queue q(pick_intel_gpu(), on_async_error,
                      sycl::property_list{sycl::property::queue::in_order(), sycl::property::queue::enable_profiling()});
        std::printf("Device: %s (max_compute_units=%u)\n", q.get_device().get_info<sycl::info::device::name>().c_str(),
                    static_cast<unsigned>(q.get_device().get_info<sycl::info::device::max_compute_units>()));
        std::fflush(stdout);

        ok = run_mxfp4_suites(q) && ok;
        ok = run_fp8_suite(q) && ok;
        const GemvData exact_mx = make_gemv_data(false, true, 4096u, 14336u);
        ok = run_wave_suite(q, exact_mx, make_gemv_data(true, true, 4096u, 14336u)) && ok;

        DeviceBuffer<uint32_t> flush(q, kFlushBytes / 4u);
        QueueDrainGuard drain(q);
        {
            SplitMix64 rng(0x666C757368ull);
            std::vector<uint32_t> noise(flush.count);
            for (uint32_t& v : noise) v = static_cast<uint32_t>(rng.next() >> 32);
            flush.upload(noise);
        }
        std::printf("Timing: GPU event time, %d warmup + %d runs per arm, %zu MiB L2 flush before every run\n", kWarmup,
                    iters, kFlushBytes >> 20);
        for (const bool fp8 : {false, true}) {
            for (const uint32_t k_dim : {4096u, 14336u}) {
                ok = run_abba(q, flush.ptr, make_gemv_data(fp8, false, 4096u, k_dim), iters) && ok;
            }
        }
        ok = run_core_sweep(q, flush.ptr, exact_mx, iters) && ok;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        ok = false;
    }
    if (!ok) {
        std::printf("FAILED: B70_K6_SWAR_MXFP4_FP8_GPU_FAIL\n");
        return 1;
    }
    std::printf("PASSED: B70_K6_SWAR_MXFP4_FP8_GPU_PASS\n");
    return 0;
}
