#pragma once
// Tier B feasibility spike (docs/intel-xe-kernel-blueprint.md, section 2): one computation core
// compiled into both tiers. @status: experimental (synthetic spike, no model consumer).
//
//   Tier A  tier_a_sycl_runner.cpp    SYCL functor kernels calling these cores
//   Tier B  tier_b_free_funcs.cpp     free-function kernels calling the same cores, exported as a
//                                     .zebin and driven by tier_b_l0_runner.cpp without SYCL
//
// Contracts. The oracles are the host reference functions below. They are synthetic: they are not
// bound to a model's reference arithmetic, so nothing here may be called lossless for a model.
//   rms_norm_row   EXACT(tier_b_spike.rms_norm_row.ref_v0, finite x, gamma; x*x sums finite; eps > 0)
//     Reduction: 32 lanes, lane l accumulates acc = fma(x[j], x[j], acc) for j = l, l+32, ... from
//     +0.0f, then a balanced pairwise tree over lanes 0..31. mean = sum / float(k),
//     inv = 1 / sqrt(mean + eps), out[j] = (x[j] * inv) * gamma[j]. No other contraction.
//     Needs correctly rounded FP32 divide and sqrt, round to nearest even, denormals kept.
//   vec_scale_add  EXACT(tier_b_spike.vec_scale_add.ref_v0, finite inputs and result)
//     out[i] = fma(alpha, x[i], y[i]), one rounding, denormals kept, signed zero as IEEE fma.
//
// Tier A rules: no environment reads, no hidden allocation or wait, no mutable globals. The caller
// owns every USM buffer; workspace_bytes() is 0 (rms_norm_row uses 128 B of static SLM).
// Buffers: 64-byte aligned, out must not overlap an input.
//
// TIER_B_SPIKE_HOST_ONLY drops all SYCL code, so the Level Zero runner can share the shapes, the
// inputs and the oracles without depending on libsycl.
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>

#ifndef TIER_B_SPIKE_HOST_ONLY
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/fp_control_kernel_properties.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <sycl/ext/oneapi/group_local_memory.hpp>
#include <sycl/ext/oneapi/kernel_properties/properties.hpp>
#endif

namespace tier_b_spike {

// ---- shapes ---------------------------------------------------------------------------------
inline constexpr uint32_t kRmsLanes = 32;  // work-group size and reduction width
inline constexpr uint32_t kVecTile = 64;   // FP32 values per ESIMD work-item (4 GRFs per operand)
inline constexpr uint32_t kVecWg = 8;      // ESIMD work-group size
inline constexpr size_t kBufferAlign = 64;

// The spike's fixed workload. One dump file holds the rms_norm_row output, then vec_scale_add's.
inline constexpr uint32_t kRmsRows = 64;
inline constexpr uint32_t kRmsK = 1024;
inline constexpr float kRmsEps = 1.0e-6f;
inline constexpr uint32_t kVecN = 65536;
inline constexpr float kVecAlpha = 0.7310586f;
inline constexpr size_t kRmsFloats = size_t{kRmsRows} * kRmsK;
inline constexpr size_t kDumpFloats = kRmsFloats + kVecN;

constexpr bool rms_shape_ok(uint32_t k) { return k != 0 && k % kRmsLanes == 0; }
constexpr bool vec_shape_ok(uint32_t n) { return n != 0 && n % (kVecTile * kVecWg) == 0; }
constexpr size_t workspace_bytes() { return 0; }
static_assert(rms_shape_ok(kRmsK) && vec_shape_ok(kVecN));

// Balanced tree over [Lo, Lo + N). Constant indices only, so no private array is ever created.
template <uint32_t Lo, uint32_t N>
inline float fold_tree(const float (&v)[kRmsLanes]) {
    static_assert(N != 0 && (N & (N - 1)) == 0 && Lo + N <= kRmsLanes);
    if constexpr (N == 1) {
        return v[Lo];
    } else {
        const float lo = fold_tree<Lo, N / 2>(v);
        const float hi = fold_tree<Lo + N / 2, N / 2>(v);
        return lo + hi;
    }
}

// ---- host inputs and oracles (compile with -ffp-contract=off) ---------------------------------
namespace host {

constexpr uint32_t mix(uint32_t v) {
    v ^= v >> 16; v *= 0x7feb352du;
    v ^= v >> 15; v *= 0x846ca68bu;
    return v ^ (v >> 16);
}

// Random sign and mantissa, exponent 2^-8 .. 2^7. Built from bits, so every host agrees.
constexpr float sample(uint32_t seed, uint32_t i) {
    const uint32_t h = mix(i * 0x9e3779b9u + seed);
    const uint32_t exponent = 119u + ((h >> 23) & 15u);
    return std::bit_cast<float>((h & 0x80000000u) | (exponent << 23) | (h & 0x007fffffu));
}

constexpr float signed_zero(uint32_t i) { return std::bit_cast<float>((i & 1u) << 31); }
constexpr float subnormal(uint32_t i) {
    return std::bit_cast<float>(((i & 1u) << 31) | (1u + (mix(i) & 0x003fffffu)));
}

// Row 0 is +0, row 1 alternates signed zeros, row 2 is subnormal, the others are ordinary values.
constexpr float rms_x(uint32_t row, uint32_t j) {
    if (row == 0) return 0.0f;
    if (row == 1) return signed_zero(j);
    if (row == 2) return subnormal(j);
    return sample(0x11u, row * kRmsK + j);
}
constexpr float rms_gamma(uint32_t j) { return sample(0x22u, j); }

// The first 256 values pair signed zeros and subnormals, the others are ordinary values.
constexpr float vec_x(uint32_t i) {
    if (i < 128) return signed_zero(i);
    if (i < 256) return subnormal(i);
    return sample(0x33u, i);
}
constexpr float vec_y(uint32_t i) {
    if (i < 64) return signed_zero(i >> 1);
    if (i < 192) return subnormal(i >> 1);
    if (i < 256) return signed_zero(i >> 1);
    return sample(0x44u, i);
}

inline void rms_norm_row_ref(const float* x, const float* gamma, float* out, float eps, uint32_t k) {
    float lanes[kRmsLanes] = {};
    for (uint32_t j = 0; j < k; ++j) lanes[j % kRmsLanes] = std::fma(x[j], x[j], lanes[j % kRmsLanes]);
    const float mean = fold_tree<0, kRmsLanes>(lanes) / static_cast<float>(k);
    const float inv = 1.0f / std::sqrt(mean + eps);
    for (uint32_t j = 0; j < k; ++j) {
        const float scaled = x[j] * inv;
        out[j] = scaled * gamma[j];
    }
}

inline void vec_scale_add_ref(const float* x, const float* y, float* out, float alpha, uint32_t n) {
    for (uint32_t i = 0; i < n; ++i) out[i] = std::fma(alpha, x[i], y[i]);
}

// Bitwise comparison. Every difference counts; the classes only explain it.
struct BitDiff {
    size_t total = 0;        // values with any differing bit
    size_t signed_zero = 0;  // +0 against -0
    size_t nan_payload = 0;  // both NaN, different bits
    size_t first = 0;        // index of the first difference, valid when total != 0
};
inline BitDiff compare_bits(const float* a, const float* b, size_t n) {
    BitDiff d;
    for (size_t i = 0; i < n; ++i) {
        const uint32_t ua = std::bit_cast<uint32_t>(a[i]), ub = std::bit_cast<uint32_t>(b[i]);
        if (ua == ub) continue;
        if (d.total++ == 0) d.first = i;
        const uint32_t ma = ua & 0x7fffffffu, mb = ub & 0x7fffffffu;
        if (ma == 0 && mb == 0) ++d.signed_zero;
        if (ma > 0x7f800000u && mb > 0x7f800000u) ++d.nan_payload;
    }
    return d;
}

}  // namespace host

#ifndef TIER_B_SPIKE_HOST_ONLY
// ---- device cores -----------------------------------------------------------------------------
namespace syclexp = sycl::ext::oneapi::experimental;
namespace intelexp = sycl::ext::intel::experimental;
namespace esimd = sycl::ext::intel::esimd;

// For the ESIMD kernel, which flushes denormals unless asked. SIMT kernels keep them by default.
inline constexpr auto kFpMode = intelexp::fp_mode::round_to_nearest | intelexp::fp_mode::denorm_allow;

// One work-group of kRmsLanes work-items per row; the group id is the row.
// slm is the caller's work-group-local scratch. The local id alone picks the reduction lane, so the
// result does not depend on the sub-group size.
inline void rms_norm_row_core(const sycl::nd_item<1>& it, float (&slm)[kRmsLanes], const float* x,
                              const float* gamma, float* out, float eps, uint32_t k) {
    const uint32_t lane = static_cast<uint32_t>(it.get_local_id(0));
    const size_t base = it.get_group(0) * size_t{k};
    const float* xr = x + base;
    float* o = out + base;

    float acc = 0.0f;
    for (uint32_t j = lane; j < k; j += kRmsLanes) acc = sycl::fma(xr[j], xr[j], acc);
    slm[lane] = acc;
    it.barrier(sycl::access::fence_space::global_and_local);

    const float mean = fold_tree<0, kRmsLanes>(slm) / static_cast<float>(k);
    const float inv = 1.0f / sycl::sqrt(mean + eps);
    for (uint32_t j = lane; j < k; j += kRmsLanes) {
        const float scaled = xr[j] * inv;
        o[j] = scaled * gamma[j];
    }
}

// Work-item i owns elements [i * kVecTile, (i + 1) * kVecTile).
SYCL_ESIMD_FUNCTION inline void vec_scale_add_core(size_t item, const float* x, const float* y, float* out,
                                                   float alpha) {
    constexpr esimd::properties aligned{esimd::alignment<kBufferAlign>};
    const size_t base = item * kVecTile;
    const esimd::simd<float, kVecTile> vx = esimd::block_load<float, kVecTile>(x + base, aligned);
    const esimd::simd<float, kVecTile> vy = esimd::block_load<float, kVecTile>(y + base, aligned);
    const esimd::simd<float, kVecTile> va(alpha);
    const esimd::simd<float, kVecTile> r = intelexp::esimd::fma(va, vx, vy);  // explicit: one rounding
    esimd::block_store<float, kVecTile>(out + base, r, aligned);
}
#endif  // TIER_B_SPIKE_HOST_ONLY

}  // namespace tier_b_spike
