/* SPDX-License-Identifier: MIT-0 OR Apache-2.0 */
#pragma once
// @status: experimental (docs/ikc-phase3-tierb-q8p-spec.md)
//
// Tier B Q8 planar kernels: shapes, variant names, host references and, in a SYCL build, the device cores.
//
//   q8_planar_gemm           BOUNDED, oracle q8_planar_gemm_fp16_dpas_v0. No core of its own: the free functions run the
//                            unchanged Tier A functor b70::q8p_dpas::EsimdQ8PDpasKernel, so the tiers cannot diverge.
//   rms_norm_q8_planar_qkv   BOUNDED, oracle rms_norm_q8_planar_qkv_fp16_dpas_v0. New core, at the end of this file.
//
// Neither is lossless. The error limits of both oracles are still unmeasured.
//
// Weights are ikc:layout/q8_0-planar@1: int8 [rows][k], then FP16 scales [rows][k/32] at rows * k.
//
// ESIMD kernels get 128 GRFs whatever they ask for, so both are designed for 128 and say so. No environment reads,
// mutable globals, allocations, waits or subgroup operations.
//
// B70_SHARED_HOST_ONLY or TIER_B_Q8P_HOST_ONLY drops all SYCL code. A device build also needs
// -Iarcane/include/loaders -Iarcane/include/runtime for the Tier A header.
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(B70_SHARED_HOST_ONLY) && !defined(TIER_B_Q8P_HOST_ONLY)
#define TIER_B_Q8P_HOST_ONLY
#endif

#ifndef TIER_B_Q8P_HOST_ONLY
#include "../kernels/dpas/xe2_q8p_dpas_m8.hpp"

#include <sycl/ext/oneapi/kernel_properties/properties.hpp>
#endif

// ---- variants ------------------------------------------------------------------------------------
// X(RC, NT, WK): RC rows of X per tile, NT tiles of 16 output columns per work-group, WK threads per work-group.
#define TIER_B_Q8P_SHORTLIST_VARIANTS(X)                                                    \
    X(4, 1, 4) X(4, 1, 5) X(4, 1, 8) X(4, 1, 10) X(4, 1, 16) X(4, 1, 20) X(4, 1, 24)       \
    X(8, 1, 4) X(8, 1, 5) X(8, 1, 8) X(8, 1, 10) X(8, 1, 16) X(8, 1, 20) X(8, 1, 24)
#define TIER_B_Q8P_GENERALIZED_VARIANTS(X)                                                  \
    X(4, 1, 1) X(4, 1, 4) X(4, 1, 5) X(4, 1, 8) X(4, 1, 10) X(4, 1, 11) X(4, 1, 16)        \
    X(4, 1, 20) X(4, 1, 24) X(4, 2, 11)                                                     \
    X(8, 1, 1) X(8, 1, 4) X(8, 1, 5) X(8, 1, 8) X(8, 1, 10) X(8, 1, 11) X(8, 1, 16)        \
    X(8, 1, 20) X(8, 1, 24) X(8, 2, 11)
#define TIER_B_Q8P_QKV_VARIANTS(X) TIER_B_Q8P_SHORTLIST_VARIANTS(X)

// Function names. The kernel in the .zebin is __sycl_kernel_<name>.
#define TIER_B_Q8P_SHORTLIST_NAME(RC, NT, WK) arcane_tb_q8_planar_gemm_shortlist_rc##RC##_nt##NT##_wg##WK
#define TIER_B_Q8P_GENERALIZED_NAME(RC, NT, WK) arcane_tb_q8_planar_gemm_generalized_rc##RC##_nt##NT##_wg##WK
#define TIER_B_Q8P_QKV_NAME(RC, NT, WK) arcane_tb_rms_norm_q8_planar_qkv_rc##RC##_nt##NT##_wg##WK

namespace tier_b_q8p {

// ---- shapes --------------------------------------------------------------------------------------
// All checks are on the unsigned values, so what passes here fits the int parameters of the kernels.
// Below k = 1024 the scale plane is a 2D surface less than 64 bytes wide, which cl_intel_subgroup_2d_block_io calls
// undefined. Tier A accepts it and its GPU test covers k = 512; check the smaller sizes on the card before using them.

inline constexpr size_t kBufferAlign = 64;
inline constexpr uint32_t kTile = 16;              // output columns per tile
inline constexpr uint32_t kMaxM = 8;
inline constexpr uint32_t kMinN = 16;
inline constexpr uint32_t kMaxN = 1u << 24;        // the 2D block messages encode a 24-bit surface extent
inline constexpr uint32_t kMaxK = 1u << 22;        // 4 * K bytes is the pitch of the FP32 X
inline constexpr uint32_t kMaxRows = 0x7fffffffu;  // INT32_MAX

enum class Contract : uint32_t { kShortlist = 1, kGeneralized = 2 };

struct Config {
    uint32_t n_tiles, wg_k;
    constexpr bool operator==(const Config&) const = default;
};

// Mirror of b70::q8p_dpas::select_wg_k. `rows` is the stored height, also for a shortlist.
constexpr Config shortlist_config(uint32_t rows, uint32_t k) {
    const uint32_t pairs = k / 64;
    if (rows >= 65536) return {1, pairs % 8 == 0 ? 8u : pairs % 5 == 0 ? 5u : 4u};
    for (const uint32_t wg : {20u, 24u, 16u, 10u, 8u})
        if (pairs % wg == 0) return {1, wg};
    return {1, 4};
}

// Mirror of b70::q8p_dpas::select_config.
constexpr Config generalized_config(uint32_t geometry_rows, uint32_t k) {
    const uint32_t pairs = k / 64;
    if (geometry_rows >= 65536) return {1, pairs % 8 == 0 ? 8u : pairs % 5 == 0 ? 5u : 4u};
    if ((geometry_rows == 2816 || geometry_rows == 4096) && pairs % 11 == 0) return {2, 11};
    for (const uint32_t wg : {20u, 24u, 16u, 11u, 10u, 8u, 5u})
        if (pairs % wg == 0) return {1, wg};
    return {1, pairs >= 4 ? 4u : 1u};
}

constexpr Config select(Contract c, uint32_t geometry_rows, uint32_t k) {
    return c == Contract::kShortlist ? shortlist_config(geometry_rows, k) : generalized_config(geometry_rows, k);
}

constexpr uint32_t row_tile(uint32_t m) { return m <= 4 ? 4 : 8; }

struct GemmShape {
    Contract contract;
    uint32_t n, k, m, weight_rows, geometry_rows;
};

constexpr bool gemm_shape_ok(const GemmShape& s) {
    if (s.n < kMinN || s.n > kMaxN || s.m < 1 || s.m > kMaxM || s.k > kMaxK) return false;
    if (s.weight_rows > kMaxRows || s.geometry_rows > kMaxRows) return false;
    switch (s.contract) {
        case Contract::kShortlist:
            return s.k != 0 && s.k % 256 == 0 && (s.m == 1 || s.n % 4 == 0) && s.weight_rows >= s.n &&
                   s.geometry_rows == s.weight_rows;
        case Contract::kGeneralized:
            return s.k != 0 && s.k % 64 == 0 && s.weight_rows == s.n && s.geometry_rows >= s.n;
    }
    return false;
}

// One ND-range covers all three projections, so they must agree on the work-group size.
constexpr bool qkv_shape_ok(uint32_t n_q, uint32_t n_k, uint32_t n_v, uint32_t k, uint32_t m) {
    for (const uint32_t n : {n_q, n_k, n_v})
        if (!gemm_shape_ok({Contract::kShortlist, n, k, m, n, n})) return false;
    return shortlist_config(n_q, k) == shortlist_config(n_k, k) && shortlist_config(n_q, k) == shortlist_config(n_v, k);
}

// Work-groups for n output columns.
constexpr uint32_t tile_groups(uint32_t n, uint32_t n_tiles) { return (n + kTile * n_tiles - 1) / (kTile * n_tiles); }

// Layout. `rows` is the stored height: with a shortlist, n * k would point into the codes.
constexpr size_t scale_offset(uint32_t rows, uint32_t k) { return size_t{rows} * k; }
constexpr size_t weight_bytes(uint32_t rows, uint32_t k) { return size_t{rows} * (k / 32) * 34; }

// Caller scratch. Both reductions use SLM only.
constexpr size_t q8_planar_gemm_workspace_bytes() { return 0; }
constexpr size_t rms_norm_q8_planar_qkv_workspace_bytes() { return 0; }

// Fixed tree over [Lo, Lo + N), split at the largest power of two below N. WK is not always a power of two.
constexpr uint32_t tree_split(uint32_t n) { return std::bit_floor(n - 1); }

// ---- host references (compile the host side with -ffp-contract=off) --------------------------------
// *_ref64  the FP64 reference of the oracles: no intermediate rounding
// *_model  the same with the roundings and the reduction order of the kernels. One detail is a simplification: a
//          32-element dot product is rounded to FP32 once, while the matrix unit rounds in steps. The model therefore
//          checks indexing, order and M-invariance, and is no bit oracle for the device.
namespace host {

inline float fp16_to_fp32(uint16_t h) {
    const uint32_t sign = uint32_t{h & 0x8000u} << 16, exponent = (h >> 10) & 31u, mantissa = h & 0x3ffu;
    if (exponent == 31) return std::bit_cast<float>(sign | 0x7f800000u | mantissa << 13);
    if (exponent == 0) {
        const float v = static_cast<float>(mantissa) * 0x1p-24f;
        return sign ? -v : v;
    }
    return std::bit_cast<float>(sign | (exponent + 112) << 23 | mantissa << 13);
}

// Round to nearest even. Finite input.
inline uint16_t fp32_to_fp16(float f) {
    const uint32_t bits = std::bit_cast<uint32_t>(f), sign = bits >> 16 & 0x8000u, magnitude = bits & 0x7fffffffu;
    if (magnitude >= 0x477ff000u) return static_cast<uint16_t>(sign | 0x7c00u);  // rounds to 65536 or more
    const uint32_t exponent = magnitude >> 23;
    if (exponent < 102) return static_cast<uint16_t>(sign);  // below half of the smallest subnormal
    // Drop 13 bits, or more in the subnormal range. A carry out of the mantissa moves into the exponent.
    const bool normal = exponent >= 113;
    const uint32_t shift = normal ? 13 : 126 - exponent;
    const uint32_t value = normal ? magnitude - (112u << 23) : (magnitude & 0x7fffffu) | 0x800000u;
    const uint32_t rest = value & ((1u << shift) - 1), half = 1u << (shift - 1);
    uint32_t out = value >> shift;
    if (rest > half || (rest == half && (out & 1))) ++out;
    return static_cast<uint16_t>(sign | out);
}

// What reaches the matrix unit.
inline float clamp_to_fp16(float x) {
    return fp16_to_fp32(fp32_to_fp16(std::min(std::max(x, -65504.0f), 65504.0f)));
}

inline float scale_at(const uint8_t* w, uint32_t rows, uint32_t k, uint32_t row, uint32_t block) {
    uint16_t h;
    std::memcpy(&h, w + scale_offset(rows, k) + (size_t{row} * (k / 32) + block) * 2, 2);
    return fp16_to_fp32(h);
}
inline int code_at(const uint8_t* w, uint32_t k, uint32_t row, uint32_t col) {
    return static_cast<int8_t>(w[size_t{row} * k + col]);
}

// activation(row, col) is the FP16 value the kernel multiplies with, or the exact one for the FP64 reference.
template <class Activation>
double project_ref64(const uint8_t* w, uint32_t rows, uint32_t k, uint32_t n, uint32_t row, Activation&& activation) {
    double sum = 0;
    for (uint32_t b = 0; b < k / 32; ++b) {
        double dot = 0;
        for (uint32_t c = b * 32; c < (b + 1) * 32; ++c) dot += code_at(w, k, n, c) * double{activation(row, c)};
        sum += double{scale_at(w, rows, k, n, b)} * dot;
    }
    return sum;
}
template <class Activation>
float project_model(const uint8_t* w, uint32_t rows, uint32_t k, uint32_t n, uint32_t row, uint32_t wg_k,
                    Activation&& activation) {
    float sum = 0;
    for (uint32_t t = 0; t < wg_k; ++t) {
        float acc = 0;
        for (uint32_t pair = t; pair < k / 64; pair += wg_k)
            for (uint32_t b = pair * 2; b < pair * 2 + 2; ++b) {
                double dot = 0;
                for (uint32_t c = b * 32; c < (b + 1) * 32; ++c)
                    dot += code_at(w, k, n, c) * double{activation(row, c)};
                acc = std::fma(scale_at(w, rows, k, n, b), static_cast<float>(dot), acc);
            }
        sum = t == 0 ? acc : sum + acc;
    }
    return sum;
}

inline void q8_planar_gemm_model(const GemmShape& s, const uint8_t* w, const float* x, float* y, const float* bias,
                                 bool add_to_y) {
    const Config c = select(s.contract, s.geometry_rows, s.k);
    for (uint32_t m = 0; m < s.m; ++m)
        for (uint32_t n = 0; n < s.n; ++n) {
            float v = project_model(w, s.weight_rows, s.k, n, m, c.wg_k, [&](uint32_t row, uint32_t col) {
                return clamp_to_fp16(x[size_t{row} * s.k + col]);
            });
            float& out = y[size_t{m} * s.n + n];
            if (bias) v += bias[n];
            if (add_to_y) v += out;
            out = v;
        }
}
inline void q8_planar_gemm_ref64(const GemmShape& s, const uint8_t* w, const float* x, double* y) {
    for (uint32_t m = 0; m < s.m; ++m)
        for (uint32_t n = 0; n < s.n; ++n)
            y[size_t{m} * s.n + n] = project_ref64(w, s.weight_rows, s.k, n, m, [&](uint32_t row, uint32_t col) {
                return x[size_t{row} * s.k + col];
            });
}

inline float fold_tree(const float* base, uint32_t offset, uint32_t n, uint32_t stride) {
    if (n == 1) return base[offset];
    const uint32_t lo = tree_split(n);
    return fold_tree(base, offset, lo, stride) + fold_tree(base, offset + lo * stride, n - lo, stride);
}

// inv[0 .. row_tile(m)) as the work-group computes it. Rows from m on read as zero, like the 2D message returns them.
inline void rms_inverse_model(const float* x, uint32_t k, uint32_t m, uint32_t wg_k, float eps, float (&inv)[kMaxM]) {
    const uint32_t rc = row_tile(m);
    float slm[24 * kMaxM] = {};
    for (uint32_t t = 0; t < wg_k; ++t) {
        float lanes[kMaxM][16] = {};
        for (uint32_t pair = t; pair < k / 64; pair += wg_k)
            for (uint32_t c = pair * 64; c < (pair + 1) * 64; ++c)
                for (uint32_t r = 0; r < rc; ++r) {
                    const float v = r < m ? x[size_t{r} * k + c] : 0.0f;
                    lanes[r][c % 16] = std::fma(v, v, lanes[r][c % 16]);
                }
        for (uint32_t r = 0; r < rc; ++r) {
            for (uint32_t half = 8; half != 0; half /= 2)  // lane i with lane i + half
                for (uint32_t i = 0; i < half; ++i) lanes[r][i] += lanes[r][i + half];
            slm[t * kMaxM + r] = lanes[r][0];
        }
    }
    for (uint32_t r = 0; r < rc; ++r) {
        const float mean = fold_tree(slm, r, wg_k, kMaxM) / static_cast<float>(k);
        inv[r] = 1.0f / std::sqrt(mean + eps);
    }
}

struct QkvShape {
    uint32_t n[3];  // Q, K, V
    uint32_t k, m;
    float eps;
};
inline void rms_norm_q8_planar_qkv_model(const QkvShape& s, const float* x, const float* gamma,
                                         const uint8_t* const (&w)[3], float* const (&y)[3]) {
    const uint32_t wg_k = shortlist_config(s.n[0], s.k).wg_k;
    float inv[kMaxM] = {};
    rms_inverse_model(x, s.k, s.m, wg_k, s.eps, inv);
    for (int i = 0; i < 3; ++i)
        for (uint32_t m = 0; m < s.m; ++m)
            for (uint32_t n = 0; n < s.n[i]; ++n)
                y[i][size_t{m} * s.n[i] + n] =
                    project_model(w[i], s.n[i], s.k, n, m, wg_k, [&](uint32_t row, uint32_t col) {
                        const float scaled = x[size_t{row} * s.k + col] * inv[row];
                        return clamp_to_fp16(scaled * gamma[col]);
                    });
}
inline void rms_norm_q8_planar_qkv_ref64(const QkvShape& s, const float* x, const float* gamma,
                                         const uint8_t* const (&w)[3], double* const (&y)[3]) {
    for (uint32_t m = 0; m < s.m; ++m) {
        double sum = 0;
        for (uint32_t c = 0; c < s.k; ++c) sum += double{x[size_t{m} * s.k + c]} * x[size_t{m} * s.k + c];
        const double inv = 1.0 / std::sqrt(sum / s.k + double{s.eps});
        for (int i = 0; i < 3; ++i)
            for (uint32_t n = 0; n < s.n[i]; ++n)
                y[i][size_t{m} * s.n[i] + n] = project_ref64(w[i], s.n[i], s.k, n, m, [&](uint32_t row, uint32_t col) {
                    return x[size_t{row} * s.k + col] * inv * gamma[col];
                });
    }
}

}  // namespace host

#ifndef TIER_B_Q8P_HOST_ONLY
// ---- device ----------------------------------------------------------------------------------------
// The floating-point mode stays at the ESIMD default of the Tier A kernels; changing it would change their bits.
namespace syclexp = sycl::ext::oneapi::experimental;
namespace intelexp = sycl::ext::intel::experimental;
namespace q8p = b70::q8p_dpas;
namespace es = b70::q8p_dpas::es;
namespace esx = b70::q8p_dpas::esx;
namespace xmx = b70::q8p_dpas::xmx;
using hf = b70::q8p_dpas::hf;

// Sum of the per-thread row sums at base + t * RC * 4 for t in [Lo, Lo + N).
template <uint32_t Lo, uint32_t N, int RC>
ESIMD_INLINE es::simd<float, RC> slm_fold_tree(uint32_t base) SYCL_ESIMD_FUNCTION {
    if constexpr (N == 1) {
        return es::slm_block_load<float, RC>(base + Lo * RC * 4u);
    } else {
        const es::simd<float, RC> lo = slm_fold_tree<Lo, tree_split(N), RC>(base);
        const es::simd<float, RC> hi = slm_fold_tree<Lo + tree_split(N), N - tree_split(N), RC>(base);
        return lo + hi;
    }
}

template <int RC>
ESIMD_INLINE es::simd<float, RC * 16> load_x_tile(const float* X, unsigned surf_w, unsigned surf_h,
                                                  int col) SYCL_ESIMD_FUNCTION {
    return esx::lsc_load_2d<float, 16, RC, 1, false, false>(X, surf_w, surf_h, surf_w, col, 0);
}

// (x * inv[m]) * gamma[k] in FP32, then the clamp and the FP16 rounding of b70::q8p_dpas::load_x_tile_hf.
template <int RC>
ESIMD_INLINE es::simd<hf, RC * 16> load_normalized_tile_hf(const float* X, const float* gamma, unsigned surf_w,
                                                           unsigned surf_h, int col,
                                                           const es::simd<float, RC>& inv) SYCL_ESIMD_FUNCTION {
    es::simd<float, RC * 16> xf = load_x_tile<RC>(X, surf_w, surf_h, col);
    const es::simd<float, 16> g = esx::lsc_block_load<float, 16, esx::lsc_data_size::default_size,
                                                      esx::cache_hint::cached, esx::cache_hint::cached>(gamma + col);
    #pragma unroll
    for (int m = 0; m < RC; ++m) {
        const float inv_m = inv[m];
        const es::simd<float, 16> row = xf.template select<16, 1>(m * 16);
        const es::simd<float, 16> scaled = row * inv_m;
        xf.template select<16, 1>(m * 16) = scaled * g;
    }
    return es::simd<hf, RC * 16>(es::min(es::max(xf, -65504.0f), 65504.0f));
}

struct QkvArgs {
    const float* x;
    const float* gamma;
    const uint8_t* w[3];  // Q, K, V
    float* y[3];
    uint32_t n[3];
    uint32_t k, m;
    float eps;
};

// ND-range {tile_groups(n_q) + tile_groups(n_k) + tile_groups(n_v), WG_K} by {1, WG_K}: one group per tile of 16 output
// columns, Q first, then K, then V. Groups cannot wait for each other, so each computes the RMS of all rows itself.
// The DPAS loop is the one of EsimdQ8PQkvGroupedDpasKernel; only the source of the activations differs.
template <int RC, int WG_K>
ESIMD_INLINE void rms_norm_q8_planar_qkv_core(const sycl::nd_item<2>& it, const QkvArgs& a) SYCL_ESIMD_FUNCTION {
    static_assert(RC == 4 || RC == 8);
    static_assert(WG_K > 1 && WG_K <= 24);
    // The norm has its own SLM behind the area of epilogue_reduce_store: a fast thread writes there while a slow one
    // may still be reading the row sums.
    constexpr uint32_t kNormSlm = WG_K * RC * 16 * 4;
    es::slm_init<kNormSlm + WG_K * RC * 4>();

    const int tid = static_cast<int>(it.get_local_id(1));
    const int group = static_cast<int>(it.get_group(0));
    const int K = static_cast<int>(a.k), M = static_cast<int>(a.m);
    const int groups_q = static_cast<int>(tile_groups(a.n[0], 1));
    const int groups_qk = groups_q + static_cast<int>(tile_groups(a.n[1], 1));

    const uint8_t* W = a.w[2];
    float* Y = a.y[2];
    int N = static_cast<int>(a.n[2]);
    int n0 = (group - groups_qk) * 16;
    if (group < groups_q) {
        W = a.w[0];
        Y = a.y[0];
        N = static_cast<int>(a.n[0]);
        n0 = group * 16;
    } else if (group < groups_qk) {
        W = a.w[1];
        Y = a.y[1];
        N = static_cast<int>(a.n[1]);
        n0 = (group - groups_q) * 16;
    }
    const uint32_t* W32 = reinterpret_cast<const uint32_t*>(W);
    const uint32_t* D32 = reinterpret_cast<const uint32_t*>(W + scale_offset(static_cast<uint32_t>(N), a.k));

    const int n_pairs = K / 64;
    const unsigned w_surf_w = static_cast<unsigned>(K) - 1u;
    const unsigned w_surf_h = static_cast<unsigned>(N) - 1u;
    const unsigned d_surf_w = static_cast<unsigned>(K / 16) - 1u;
    const unsigned x_surf_w = static_cast<unsigned>(K) * 4u - 1u;
    const unsigned x_surf_h = static_cast<unsigned>(M) - 1u;

    // Pass 1. Rows from M on lie outside the surface and read as zero.
    es::simd<float, RC> inv;
    {
        es::simd<float, RC * 16> squares = 0.0f;
        #pragma nounroll
        for (int p = tid; p < n_pairs; p += WG_K) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const es::simd<float, RC * 16> xf = load_x_tile<RC>(a.x, x_surf_w, x_surf_h, p * 64 + i * 16);
                squares = esx::fma(xf, xf, squares);
            }
        }
        es::simd<float, RC> part;
        #pragma unroll
        for (int m = 0; m < RC; ++m) {
            es::simd<float, 16> v16 = squares.template select<16, 1>(m * 16);
            es::simd<float, 8> v8 = v16.template select<8, 1>(0) + v16.template select<8, 1>(8);
            es::simd<float, 4> v4 = v8.template select<4, 1>(0) + v8.template select<4, 1>(4);
            es::simd<float, 2> v2 = v4.template select<2, 1>(0) + v4.template select<2, 1>(2);
            const float lo = v2[0], hi = v2[1];
            part[m] = lo + hi;
        }
        es::slm_block_store<float, RC>(kNormSlm + static_cast<uint32_t>(tid) * RC * 4u, part);
        es::barrier();
        const es::simd<float, RC> sum = slm_fold_tree<0, WG_K, RC>(kNormSlm);
        const es::simd<float, RC> count = static_cast<float>(K);
        const es::simd<float, RC> mean = es::div_ieee(sum, count);
        const es::simd<float, RC> shifted = mean + a.eps;
        const es::simd<float, RC> one = 1.0f;
        inv = es::div_ieee(one, es::sqrt_ieee(shifted));
    }

    // Pass 2.
    es::simd<float, RC * 16> acc[1];
    acc[0] = 0.0f;
    #pragma nounroll
    for (int p = tid; p < n_pairs; p += WG_K) {
        const int b0 = p * 2;
        const int k0 = p * 64;
        const es::simd<hf, RC * 16> a0 = load_normalized_tile_hf<RC>(a.x, a.gamma, x_surf_w, x_surf_h, k0 + 0, inv);
        const es::simd<hf, RC * 16> a1 = load_normalized_tile_hf<RC>(a.x, a.gamma, x_surf_w, x_surf_h, k0 + 16, inv);
        const es::simd<hf, RC * 16> a2 = load_normalized_tile_hf<RC>(a.x, a.gamma, x_surf_w, x_surf_h, k0 + 32, inv);
        const es::simd<hf, RC * 16> a3 = load_normalized_tile_hf<RC>(a.x, a.gamma, x_surf_w, x_surf_h, k0 + 48, inv);

        const es::simd<uint32_t, 16> dp =
            esx::lsc_load_2d<uint32_t, 1, 16, 1, true, false>(D32, d_surf_w, w_surf_h, d_surf_w, p, n0);
        es::simd<uint32_t, 128> w_tr0 =
            esx::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(W32, w_surf_w, w_surf_h, w_surf_w, b0 * 8, n0);
        es::simd<uint32_t, 128> w_tr1 =
            esx::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(W32, w_surf_w, w_surf_h, w_surf_w, (b0 + 1) * 8, n0);

        es::simd<uint16_t, 16> d0_u = dp & 0xFFFFu;
        es::simd<uint16_t, 16> d1_u = dp >> 16u;
        const es::simd<float, 16> d0_f = es::simd<float, 16>(d0_u.template bit_cast_view<hf>());
        const es::simd<float, 16> d1_f = es::simd<float, 16>(d1_u.template bit_cast_view<hf>());

        es::simd<hf, 256> bw;
        q8p::unpack_q8_vnni_16(w_tr0.template select<64, 1>(0), bw);
        es::simd<float, RC * 16> sub0 = xmx::dpas<8, RC, float>(es::simd<float, RC * 16>(0.0f), bw, a0);
        q8p::unpack_q8_vnni_16(w_tr0.template select<64, 1>(64), bw);
        sub0 = xmx::dpas<8, RC, float>(sub0, bw, a1);
        q8p::scale_acc_rc<RC>(acc[0], sub0, d0_f);

        q8p::unpack_q8_vnni_16(w_tr1.template select<64, 1>(0), bw);
        es::simd<float, RC * 16> sub1 = xmx::dpas<8, RC, float>(es::simd<float, RC * 16>(0.0f), bw, a2);
        q8p::unpack_q8_vnni_16(w_tr1.template select<64, 1>(64), bw);
        sub1 = xmx::dpas<8, RC, float>(sub1, bw, a3);
        q8p::scale_acc_rc<RC>(acc[0], sub1, d1_f);
    }
    q8p::epilogue_reduce_store<RC, 1, WG_K, false>(tid, n0, N, M, acc, Y, nullptr, false);
}

// Tier A functor over the same core. Launch it with a shape accepted by qkv_shape_ok, RC = row_tile(m) and
// WG_K = shortlist_config(n_q, k).wg_k.
template <int RC, int WG_K>
struct RmsNormQ8PlanarQkv {
    QkvArgs args;

    auto get(syclexp::properties_tag) const { return syclexp::properties{intelexp::grf_size<128>}; }
    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL { rms_norm_q8_planar_qkv_core<RC, WG_K>(it, args); }
};
#endif  // TIER_B_Q8P_HOST_ONLY

}  // namespace tier_b_q8p
