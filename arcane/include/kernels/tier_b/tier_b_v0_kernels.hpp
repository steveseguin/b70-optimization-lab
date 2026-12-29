// SPDX-License-Identifier: MIT-0 OR Apache-2.0
#pragma once
// @status: experimental (synthetic operations, no model consumer yet; docs/intel-xe-kernel-blueprint.md, G4)
//
// Tier B v0 kernel family: one computation core per operation, compiled into both tiers.
//   Tier A  the SYCL functors at the end of this file, for engines that include the header
//   Tier B  arcane/src/tier_b/tier_b_v0_free_funcs.cpp exports the same cores as a .zebin, and
//           arcane/include/tier_b/arcane_tier_b_v0.h launches them through Level Zero without SYCL
//
// Contracts. The oracles are the host reference functions below. They are synthetic: they are not bound to a
// model's reference arithmetic, so nothing here may be called lossless for a model.
//   rms_norm_row   EXACT(tier_b_v0.rms_norm_row.ref_v0, finite x, gamma; x*x sums finite; eps > 0)
//     Lane l of 32 accumulates acc = fma(x[j], x[j], acc) for j = l, l+32, ... from +0.0f, then a balanced
//     pairwise tree adds lanes 0..31. mean = sum / float(k), inv = 1 / sqrt(mean + eps),
//     out[j] = (x[j] * inv) * gamma[j]. No other contraction.
//   vec_scale_add  EXACT(tier_b_v0.vec_scale_add.ref_v0, finite inputs and result)
//     out[i] = fma(alpha, x[i], y[i]), one rounding, signed zero as IEEE fma.
//   fused_residual_rms_norm
//                  EXACT(tier_b_v0.fused_residual_rms_norm.ref_v0, finite x, residual, gamma; sum finite; eps > 0)
//     One launch for vec_scale_add(alpha, x, residual) -> y_resid followed by rms_norm_row(y_resid, gamma) -> out.
//     Both outputs are bit for bit those of the two separate launches.
// All three: round to nearest even, denormals kept, correctly rounded FP32 divide and square root.
//
// Buffers are caller-owned USM, 64-byte aligned. An output must not overlap any other operand:
//   rms_norm_row             out against x, gamma
//   vec_scale_add            out against x, y
//   fused_residual_rms_norm  y_resid against x, residual, gamma, out; out against x, residual, gamma
// Inputs may alias each other. No environment reads, hidden allocations, waits or mutable globals.
//
// B70_SHARED_HOST_ONLY (the blueprint's G1 macro) or TIER_B_V0_HOST_ONLY (this family only) drops all SYCL code, so
// Level Zero hosts and CPU tests can share the shapes, the fixtures and the oracles without libsycl.
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>

#if defined(B70_SHARED_HOST_ONLY) && !defined(TIER_B_V0_HOST_ONLY)
#define TIER_B_V0_HOST_ONLY
#endif

#ifndef TIER_B_V0_HOST_ONLY
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/fp_control_kernel_properties.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <sycl/ext/oneapi/group_local_memory.hpp>
#include <sycl/ext/oneapi/kernel_properties/properties.hpp>
#endif

namespace tier_b_v0 {

// ---- shapes ---------------------------------------------------------------------------------
inline constexpr uint32_t kRmsLanes = 32;     // work-group size and reduction width of both RMS kernels
inline constexpr uint32_t kRmsSubGroup = 32;
inline constexpr uint32_t kVecTile = 64;      // FP32 values per ESIMD work-item (4 GRFs per operand)
inline constexpr uint32_t kVecWg = 8;         // ESIMD work-group size
inline constexpr size_t kBufferAlign = 64;

// The row limit keeps the global size inside 32 bits and rows * k * sizeof(float) far inside 64 bits.
constexpr bool rms_shape_ok(uint32_t rows, uint32_t k) {
    return rows != 0 && rows <= UINT32_MAX / kRmsLanes && k != 0 && k % kRmsLanes == 0;
}
constexpr bool fused_shape_ok(uint32_t rows, uint32_t k) { return rms_shape_ok(rows, k); }
constexpr bool vec_shape_ok(uint32_t n) { return n != 0 && n % (kVecTile * kVecWg) == 0; }

// Caller scratch. The RMS kernels use 128 B of static SLM, which the driver provides with the work-group.
constexpr size_t rms_norm_row_workspace_bytes() { return 0; }
constexpr size_t vec_scale_add_workspace_bytes() { return 0; }
constexpr size_t fused_residual_rms_norm_workspace_bytes() { return 0; }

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

// ---- fixtures and oracles (compile the host side with -ffp-contract=off) -----------------------
namespace host {

inline constexpr uint32_t kRows = 64;
inline constexpr uint32_t kK = 1024;
inline constexpr uint32_t kVecN = kRows * kK;
inline constexpr float kEps = 1.0e-6f;
inline constexpr float kAlpha = 0.7310586f;
static_assert(rms_shape_ok(kRows, kK) && vec_shape_ok(kVecN));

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

constexpr float rms_gamma(uint32_t j) { return sample(0x22u, j); }

// rms_norm_row: row 0 is +0, row 1 alternates signed zeros, row 2 is subnormal, the others are ordinary.
constexpr float rms_x(uint32_t row, uint32_t j) {
    if (row == 0) return 0.0f;
    if (row == 1) return signed_zero(j);
    if (row == 2) return subnormal(j);
    return sample(0x11u, row * kK + j);
}

// The residual pair, used for vec_scale_add over kVecN values and for the fused span over kRows rows.
// Row 0 is +0, row 1 has all four signed-zero pairs, rows 2 to 4 mix subnormals with zeros and each other.
// In row 5 the residual cancels the rounded product: only a fused multiply-add leaves the rounding error, a
// separate multiply and add gives zero. The others are ordinary values.
constexpr float residual_x(uint32_t row, uint32_t j) {
    if (row == 0) return 0.0f;
    if (row == 1 || row == 4) return signed_zero(j);
    if (row == 2 || row == 3) return subnormal(j);
    return sample(0x33u, row * kK + j);
}
constexpr float residual_y(uint32_t row, uint32_t j) {
    if (row == 0) return 0.0f;
    if (row == 1 || row == 2) return signed_zero(j >> 1);
    if (row == 3 || row == 4) return subnormal(j >> 1);
    if (row == 5) return -(kAlpha * residual_x(row, j));
    return sample(0x44u, row * kK + j);
}

inline void rms_norm_row_ref(const float* x, const float* gamma, float* out, float eps, uint32_t rows, uint32_t k) {
    for (size_t r = 0; r < rows; ++r) {
        const float* xr = x + r * k;
        float lanes[kRmsLanes] = {};
        for (uint32_t j = 0; j < k; ++j) lanes[j % kRmsLanes] = std::fma(xr[j], xr[j], lanes[j % kRmsLanes]);
        const float mean = fold_tree<0, kRmsLanes>(lanes) / static_cast<float>(k);
        const float inv = 1.0f / std::sqrt(mean + eps);
        for (uint32_t j = 0; j < k; ++j) {
            const float scaled = xr[j] * inv;
            out[r * k + j] = scaled * gamma[j];
        }
    }
}

inline void vec_scale_add_ref(const float* x, const float* y, float* out, float alpha, uint32_t n) {
    for (uint32_t i = 0; i < n; ++i) out[i] = std::fma(alpha, x[i], y[i]);
}

// Written out on its own instead of calling the two functions above, so that comparing it with them is a test.
inline void fused_residual_rms_norm_ref(const float* x, const float* residual, const float* gamma, float* y_resid,
                                        float* out, float alpha, float eps, uint32_t rows, uint32_t k) {
    for (size_t r = 0; r < rows; ++r) {
        const size_t base = r * k;
        float lanes[kRmsLanes] = {};
        for (uint32_t j = 0; j < k; ++j) {
            const float y = std::fma(alpha, x[base + j], residual[base + j]);
            y_resid[base + j] = y;
            lanes[j % kRmsLanes] = std::fma(y, y, lanes[j % kRmsLanes]);
        }
        const float mean = fold_tree<0, kRmsLanes>(lanes) / static_cast<float>(k);
        const float inv = 1.0f / std::sqrt(mean + eps);
        for (uint32_t j = 0; j < k; ++j) {
            const float scaled = y_resid[base + j] * inv;
            out[base + j] = scaled * gamma[j];
        }
    }
}

// The whole fixture, for the CPU test and both G4 runners. A result block, which is also the dump file format, holds
// kSections outputs of kVecN values each: the two single operations, rms_norm_row on the vec_scale_add output (the
// unfused span) and the two outputs of the fused span.
enum Section : uint32_t { kRmsOut, kVecOut, kChainOut, kFusedY, kFusedOut, kSections };
inline constexpr size_t kResultFloats = size_t{kSections} * kVecN;

// x, rx, ry: kVecN values. gam: kK values.
inline void fill_inputs(float* x, float* gam, float* rx, float* ry) {
    for (uint32_t r = 0; r < kRows; ++r)
        for (uint32_t j = 0; j < kK; ++j) {
            const size_t i = size_t{r} * kK + j;
            x[i] = rms_x(r, j);
            rx[i] = residual_x(r, j);
            ry[i] = residual_y(r, j);
        }
    for (uint32_t j = 0; j < kK; ++j) gam[j] = rms_gamma(j);
}
inline void run_oracles(const float* x, const float* gam, const float* rx, const float* ry, float* results) {
    const auto at = [results](Section s) { return results + size_t{s} * kVecN; };
    rms_norm_row_ref(x, gam, at(kRmsOut), kEps, kRows, kK);
    vec_scale_add_ref(rx, ry, at(kVecOut), kAlpha, kVecN);
    rms_norm_row_ref(at(kVecOut), gam, at(kChainOut), kEps, kRows, kK);
    fused_residual_rms_norm_ref(rx, ry, gam, at(kFusedY), at(kFusedOut), kAlpha, kEps, kRows, kK);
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

#ifndef TIER_B_V0_HOST_ONLY
// ---- device cores -----------------------------------------------------------------------------
namespace syclexp = sycl::ext::oneapi::experimental;
namespace intelexp = sycl::ext::intel::experimental;
namespace esimd = sycl::ext::intel::esimd;

// For the ESIMD kernel, which flushes denormals unless asked. SIMT kernels keep them by default.
inline constexpr auto kFpMode = intelexp::fp_mode::round_to_nearest | intelexp::fp_mode::denorm_allow;

using RmsSlm = float[kRmsLanes];  // work-group-local scratch of both RMS kernels

// Second half of both RMS kernels: every lane has its sum of squares, `y` is the row being normalised.
inline void rms_finish_row(const sycl::nd_item<1>& it, RmsSlm& slm, float acc, const float* y, const float* gamma,
                           float* out, float eps, uint32_t k) {
    const uint32_t lane = static_cast<uint32_t>(it.get_local_id(0));
    slm[lane] = acc;
    it.barrier(sycl::access::fence_space::global_and_local);

    const float mean = fold_tree<0, kRmsLanes>(slm) / static_cast<float>(k);
    const float inv = 1.0f / sycl::sqrt(mean + eps);
    for (uint32_t j = lane; j < k; j += kRmsLanes) {
        const float scaled = y[j] * inv;
        out[j] = scaled * gamma[j];
    }
}

// One work-group of kRmsLanes work-items per row; the group id is the row. The local id alone picks the
// reduction lane, so the result does not depend on the sub-group size.
inline void rms_norm_row_core(const sycl::nd_item<1>& it, RmsSlm& slm, const float* x, const float* gamma, float* out,
                              float eps, uint32_t k) {
    const uint32_t lane = static_cast<uint32_t>(it.get_local_id(0));
    const size_t base = it.get_group(0) * size_t{k};
    const float* xr = x + base;

    float acc = 0.0f;
    for (uint32_t j = lane; j < k; j += kRmsLanes) acc = sycl::fma(xr[j], xr[j], acc);
    rms_finish_row(it, slm, acc, xr, gamma, out + base, eps, k);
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

// Same geometry as rms_norm_row_core. A lane reads back only the y values it wrote itself, so the second pass
// needs one load per value and no ordering between work-items.
inline void fused_residual_rms_norm_core(const sycl::nd_item<1>& it, RmsSlm& slm, const float* x,
                                         const float* residual, const float* gamma, float* y_resid, float* out,
                                         float alpha, float eps, uint32_t k) {
    const uint32_t lane = static_cast<uint32_t>(it.get_local_id(0));
    const size_t base = it.get_group(0) * size_t{k};
    const float* xr = x + base;
    const float* rr = residual + base;
    float* yr = y_resid + base;

    float acc = 0.0f;
    for (uint32_t j = lane; j < k; j += kRmsLanes) {
        const float y = sycl::fma(alpha, xr[j], rr[j]);
        yr[j] = y;
        acc = sycl::fma(y, y, acc);
    }
    rms_finish_row(it, slm, acc, yr, gamma, out + base, eps, k);
}

// ---- Tier A functors --------------------------------------------------------------------------
// Launch the RMS functors over nd_range<1>(rows * kRmsLanes, kRmsLanes) and VecScaleAdd over
// nd_range<1>(n / kVecTile, kVecWg), with a shape accepted by the functions above.

struct RmsNormRow {
    const float* x;
    const float* gamma;
    float* out;
    float eps;
    uint32_t k;

    auto get(syclexp::properties_tag) const {
        return syclexp::properties{syclexp::work_group_size<kRmsLanes>, syclexp::sub_group_size<kRmsSubGroup>,
                                   intelexp::grf_size<128>};
    }
    void operator()(sycl::nd_item<1> it) const {
        RmsSlm& slm = *sycl::ext::oneapi::group_local_memory_for_overwrite<RmsSlm>(it.get_group());
        rms_norm_row_core(it, slm, x, gamma, out, eps, k);
    }
};

struct VecScaleAdd {
    const float* x;
    const float* y;
    float* out;
    float alpha;

    auto get(syclexp::properties_tag) const {
        return syclexp::properties{syclexp::work_group_size<kVecWg>, syclexp::sub_group_size<1>,
                                   intelexp::grf_size<128>};
    }
    // The attribute behind fp_control<kFpMode>: the runtime headers refuse the property itself on functor
    // kernels, ESIMD included. The free function sets the same attribute through fp_control.
    [[__sycl_detail__::add_ir_attributes_function("sycl-floating-point-control", kFpMode)]]
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        vec_scale_add_core(it.get_global_id(0), x, y, out, alpha);
    }
};

struct FusedResidualRmsNorm {
    const float* x;
    const float* residual;
    const float* gamma;
    float* y_resid;
    float* out;
    float alpha;
    float eps;
    uint32_t k;

    auto get(syclexp::properties_tag) const {
        return syclexp::properties{syclexp::work_group_size<kRmsLanes>, syclexp::sub_group_size<kRmsSubGroup>,
                                   intelexp::grf_size<128>};
    }
    void operator()(sycl::nd_item<1> it) const {
        RmsSlm& slm = *sycl::ext::oneapi::group_local_memory_for_overwrite<RmsSlm>(it.get_group());
        fused_residual_rms_norm_core(it, slm, x, residual, gamma, y_resid, out, alpha, eps, k);
    }
};
#endif  // TIER_B_V0_HOST_ONLY

}  // namespace tier_b_v0
