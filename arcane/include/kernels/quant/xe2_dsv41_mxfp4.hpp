#pragma once
// DeepSeek-V4.1 DSpark draft: GGML_TYPE_MXFP4 (= 39) expert banks.
//
// Byte layout and value decode follow llama.cpp b12588-dsv41 (2026-11-08):
//   ggml-common.h  block_mxfp4 { uint8_t e; uint8_t qs[16]; }  (17 bytes, 32 values)
//   ggml-common.h  kvalues_fp4 = {0,1,2,3,4,6,8,12, 0,-1,-2,-3,-4,-6,-8,-12} (E2M1 doubled)
//   ggml-impl.h    ggml_e8m0_to_fp32_half(e) = 2^(e-128), denormal patterns for e < 2
//   ggml-quants.c  dequantize_row_mxfp4: element j uses qs[j] & 15, element j+16 uses qs[j] >> 4
//
// A 17-byte block puts every odd block on an odd address, so device code reads
// weights only with byte loads (16 lanes x 1 byte = one coalesced 16-byte run per
// block). Never cast block pointers to wider types.
//
// Summation order (shared by matmul_mxfp4_cpu and launch_mxfp4_gemm, so the two
// agree bit for bit under -ffp-contract=off): lane l of a 16-lane sub-group owns
// elements l and l+16 of every block, accumulates blocks in increasing order
// (low element, then high element), then the 16 partial sums are combined with
// an xor butterfly 8,4,2,1. Each dequantized weight float(kv) * d is exact.
//
// Host-only builds (-DB70_SHARED_HOST_ONLY) get the constants and CPU oracles.

#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

#if __has_include("runtime/dsv41_ep.hpp")
#include "runtime/dsv41_ep.hpp"
#else
#include "dsv41_ep.hpp"
#endif

#ifndef B70_SHARED_HOST_ONLY
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#endif

namespace b70::dsv41_mxfp4 {

inline constexpr int kTypeMxfp4 = 39;
inline constexpr int kBlockElems = 32;
inline constexpr int kBlockBytes = 17;
inline constexpr int kSubGroup = 16;
inline constexpr int8_t kValuesMxfp4[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
static_assert(kBlockBytes == 1 + kBlockElems / 2);
static_assert(kBlockElems == 2 * kSubGroup);

// ggml_e8m0_to_fp32_half. 0xFF (NaN in OCP MX) is not special-cased here, exactly
// like llama.cpp; validate_mxfp4_scales rejects it at load time.
constexpr float e8m0_to_fp32_half(uint8_t x) {
    const uint32_t bits = x < 2 ? (0x00200000u << x) : (uint32_t(x - 1) << 23);
    return std::bit_cast<float>(bits);
}

// Branch-free kValuesMxfp4[code & 15]; the magnitudes {0,1,2,3,4,6,8,12} are packed
// four bits each. Returns +0 for code 8 like the int8 table.
constexpr int mxfp4_value(uint32_t code) {
    const int mag = int((0xC8643210u >> (4u * (code & 7u))) & 15u);
    return (code & 8u) ? -mag : mag;
}

constexpr size_t row_bytes(int K) { return K > 0 ? size_t(K / kBlockElems) * kBlockBytes : 0; }

// Throws on a 0xFF (NaN) scale; returns the number of blocks checked.
inline size_t validate_mxfp4_scales(const uint8_t* blocks, size_t n_blocks, const char* what = "mxfp4") {
    if (n_blocks && !blocks) throw std::invalid_argument(std::string(what) + ": null block pointer");
    for (size_t b = 0; b < n_blocks; ++b) {
        if (blocks[b * kBlockBytes] == 0xFFu)
            throw std::runtime_error(std::string(what) + ": NaN E8M0 scale (0xFF) in block " + std::to_string(b));
    }
    return n_blocks;
}

inline void validate_shape(int N, int K, int M) {
    if (N < 1 || M < 1 || K < kBlockElems || K % kBlockElems != 0)
        throw std::invalid_argument("mxfp4: need N >= 1, M >= 1 and K a positive multiple of 32");
}

// dequantize_row_mxfp4 (K values, K % 32 == 0).
inline void dequant_row_mxfp4(const uint8_t* blocks, float* dst, int K) {
    if (K < 0 || K % kBlockElems != 0) throw std::invalid_argument("mxfp4: K % 32 != 0");
    if (K == 0) return;
    if (!blocks || !dst) throw std::invalid_argument("mxfp4: null buffer in dequant_row_mxfp4");
    for (int b = 0; b < K / kBlockElems; ++b) {
        const uint8_t* blk = blocks + size_t(b) * kBlockBytes;
        const float d = e8m0_to_fp32_half(blk[0]);
        for (int j = 0; j < kBlockElems / 2; ++j) {
            const uint8_t q = blk[1 + j];
            dst[b * kBlockElems + j] = float(kValuesMxfp4[q & 0x0F]) * d;
            dst[b * kBlockElems + j + kBlockElems / 2] = float(kValuesMxfp4[q >> 4]) * d;
        }
    }
}

// Mirror of the device butterfly: p[l] + p[l ^ off] for off = 8, 4, 2, 1; lane 0.
inline float butterfly16(const float (&p_in)[kSubGroup]) {
    float p[kSubGroup], t[kSubGroup];
    for (int l = 0; l < kSubGroup; ++l) p[l] = p_in[l];
    for (int off = kSubGroup / 2; off >= 1; off >>= 1) {
        for (int l = 0; l < kSubGroup; ++l) t[l] = p[l] + p[l ^ off];
        for (int l = 0; l < kSubGroup; ++l) p[l] = t[l];
    }
    return p[0];
}

// y[M, N] = x[M, K] . W[N, K]^T with W stored as N MXFP4 rows. Fixed device order.
inline void matmul_mxfp4_cpu(const uint8_t* w, const float* x, float* y, int N, int K, int M) {
    validate_shape(N, K, M);
    if (!w || !x || !y) throw std::invalid_argument("mxfp4: null buffer in matmul_mxfp4_cpu");
    const size_t rb = row_bytes(K);
    const int nb = K / kBlockElems;
    for (int n = 0; n < N; ++n) {
        const uint8_t* wr = w + size_t(n) * rb;
        for (int m = 0; m < M; ++m) {
            const float* xr = x + size_t(m) * K;
            float acc[kSubGroup] = {};
            for (int b = 0; b < nb; ++b) {
                const uint8_t* blk = wr + size_t(b) * kBlockBytes;
                const float d = e8m0_to_fp32_half(blk[0]);
                for (int l = 0; l < kSubGroup; ++l) {
                    const uint8_t q = blk[1 + l];
                    const float wlo = float(mxfp4_value(q & 0x0Fu)) * d;
                    const float whi = float(mxfp4_value(uint32_t(q) >> 4)) * d;
                    acc[l] = acc[l] + wlo * xr[b * kBlockElems + l];
                    acc[l] = acc[l] + whi * xr[b * kBlockElems + kSubGroup + l];
                }
            }
            y[size_t(m) * N + n] = butterfly16(acc);
        }
    }
}

#ifndef B70_SHARED_HOST_ONLY
namespace detail {

inline constexpr int kRowsPerWg = 8;
inline constexpr int kWg = kRowsPerWg * kSubGroup;

// icpx rejects [[sycl::reqd_sub_group_size]] next to a kernel property list, so
// the sub-group size requirement sits in the same list as the GRF mode.
struct Properties {
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<kSubGroup>};
    }
};

template <int MT>
struct Mxfp4Gemm : Properties {
    const uint8_t* w;
    const float* x;
    float* y;
    int N, K, M, tiles;

    void operator()(sycl::nd_item<1> it) const {
        const sycl::sub_group sg = it.get_sub_group();
        const int lane = int(sg.get_local_linear_id());
        const size_t wg = it.get_group(0);
        const int tile = int(wg % size_t(tiles));
        const int n = int(wg / size_t(tiles)) * kRowsPerWg + int(sg.get_group_linear_id());
        if (n >= N) return;  // whole sub-group exits together
        const int m0 = tile * MT;
        const int nb = K / kBlockElems;
        const uint8_t* wr = w + size_t(n) * row_bytes(K);
        float acc[MT];
#pragma unroll
        for (int j = 0; j < MT; ++j) acc[j] = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = wr + size_t(b) * kBlockBytes;
            const float d = e8m0_to_fp32_half(blk[0]);
            const uint32_t q = blk[1 + lane];
            const float wlo = float(mxfp4_value(q & 0x0Fu)) * d;
            const float whi = float(mxfp4_value(q >> 4)) * d;
            const float* xb = x + size_t(m0) * K + size_t(b) * kBlockElems + lane;
#pragma unroll
            for (int j = 0; j < MT; ++j) {
                if (m0 + j < M) {
                    acc[j] = acc[j] + wlo * xb[size_t(j) * K];
                    acc[j] = acc[j] + whi * xb[size_t(j) * K + kSubGroup];
                }
            }
        }
#pragma unroll
        for (int j = 0; j < MT; ++j) {
            float v = acc[j];
            v = v + sycl::permute_group_by_xor(sg, v, 8u);
            v = v + sycl::permute_group_by_xor(sg, v, 4u);
            v = v + sycl::permute_group_by_xor(sg, v, 2u);
            v = v + sycl::permute_group_by_xor(sg, v, 1u);
            if (lane == 0 && m0 + j < M) y[size_t(m0 + j) * N + n] = v;
        }
    }
};

inline bool ranges_disjoint(const void* a, size_t na, const void* b, size_t nb) {
    if (!na || !nb) return true;
    const auto ua = std::uintptr_t(a);
    const auto ub = std::uintptr_t(b);
    return (ua <= SIZE_MAX - na && ua + na <= ub) || (ub <= SIZE_MAX - nb && ub + nb <= ua);
}

template <int MT>
sycl::event launch_tiles(sycl::queue& q, const uint8_t* w, const float* x, float* y, int N, int K, int M) {
    if (M > std::numeric_limits<int>::max() - (MT - 1) ||
        N > std::numeric_limits<int>::max() - (kRowsPerWg - 1))
        throw std::invalid_argument("mxfp4: M or N overflows kernel tile count");
    const int tiles = (M + MT - 1) / MT;
    const size_t row_groups = (size_t(N) + kRowsPerWg - 1) / kRowsPerWg;
    const size_t groups = row_groups * size_t(tiles);
    return q.parallel_for(sycl::nd_range<1>{groups * kWg, size_t(kWg)},
                          Mxfp4Gemm<MT>{{}, w, x, y, N, K, M, tiles});
}

}  // namespace detail

// y[M, N] (FP32) = x[M, K] (FP32) . W^T, W = N MXFP4 rows of K values (device USM).
// Covers the DSpark expert shapes [K=5120 -> N=2304] and [K=2304 -> N=5120] for any M >= 1.
inline sycl::event launch_mxfp4_gemm(sycl::queue& q, const uint8_t* w, const float* x, float* y,
                                     int N, int K, int M) {
    validate_shape(N, K, M);
    if (!q.is_in_order()) throw std::invalid_argument("mxfp4: requires an in-order queue");
    if (!w || !x || !y) throw std::invalid_argument("mxfp4: null device pointer");
    if (size_t(N) > SIZE_MAX / row_bytes(K) || size_t(M) > SIZE_MAX / sizeof(float) / size_t(K) ||
        size_t(M) > SIZE_MAX / sizeof(float) / size_t(N))
        throw std::invalid_argument("mxfp4: shape overflows size_t");
    const size_t wy_bytes = size_t(N) * row_bytes(K);
    const size_t xy_bytes = size_t(M) * size_t(K) * sizeof(float);
    const size_t y_bytes = size_t(M) * size_t(N) * sizeof(float);
    if (!detail::ranges_disjoint(y, y_bytes, w, wy_bytes) || !detail::ranges_disjoint(y, y_bytes, x, xy_bytes))
        throw std::invalid_argument("mxfp4: output y aliases input buffer");
    if (M == 1) return detail::launch_tiles<1>(q, w, x, y, N, K, M);
    if (M == 2) return detail::launch_tiles<2>(q, w, x, y, N, K, M);
    if (M <= 4) return detail::launch_tiles<4>(q, w, x, y, N, K, M);
    return detail::launch_tiles<8>(q, w, x, y, N, K, M);
}

namespace detail {

struct Mxfp4RoutedHitsGateUpClampGpuPlanKernel : Properties {
    const uint8_t* w_gate;
    size_t gate_expert_bytes;
    const uint8_t* w_up;
    size_t up_expert_bytes;
    const float* x;
    float* act_out;
    const b70::dsv41_ep::Dsv41Ep6GpuRankPlan36* plan;
    int FF;
    int K;
    size_t rb;
    size_t row_groups;
    float clamp_limit;

    void operator()(sycl::nd_item<1> it) const {
        const size_t wg = it.get_group(0);
        const int hit = int(wg / row_groups);
        if (hit < 0 || hit >= plan->n_hits) return;
        const sycl::sub_group sg = it.get_sub_group();
        const int lane = int(sg.get_local_linear_id());
        const int n = int(wg % row_groups) * kRowsPerWg + int(sg.get_group_linear_id());
        if (n >= FF) return;
        const size_t le = size_t(plan->hit_expert[hit]);
        const size_t tok = size_t(plan->hit_tok[hit]);
        const int nb = K / kBlockElems;
        const uint8_t* wg_row = w_gate + le * gate_expert_bytes + size_t(n) * rb;
        const uint8_t* wu_row = w_up + le * up_expert_bytes + size_t(n) * rb;
        const float* x_row = x + tok * size_t(K) + lane;
        float ag = 0.0f;
        float au = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blkg = wg_row + size_t(b) * kBlockBytes;
            const uint8_t* blku = wu_row + size_t(b) * kBlockBytes;
            const float dg = e8m0_to_fp32_half(blkg[0]);
            const float du = e8m0_to_fp32_half(blku[0]);
            const uint32_t qg = blkg[1 + lane];
            const uint32_t qu = blku[1 + lane];
            const float wlog = float(mxfp4_value(qg & 0x0Fu)) * dg;
            const float whig = float(mxfp4_value(qg >> 4)) * dg;
            const float wlou = float(mxfp4_value(qu & 0x0Fu)) * du;
            const float whiu = float(mxfp4_value(qu >> 4)) * du;
            const float xlo = x_row[size_t(b) * kBlockElems];
            const float xhi = x_row[size_t(b) * kBlockElems + kSubGroup];
            ag = ag + wlog * xlo;
            ag = ag + whig * xhi;
            au = au + wlou * xlo;
            au = au + whiu * xhi;
        }
        ag = ag + sycl::permute_group_by_xor(sg, ag, 8u);
        ag = ag + sycl::permute_group_by_xor(sg, ag, 4u);
        ag = ag + sycl::permute_group_by_xor(sg, ag, 2u);
        ag = ag + sycl::permute_group_by_xor(sg, ag, 1u);
        au = au + sycl::permute_group_by_xor(sg, au, 8u);
        au = au + sycl::permute_group_by_xor(sg, au, 4u);
        au = au + sycl::permute_group_by_xor(sg, au, 2u);
        au = au + sycl::permute_group_by_xor(sg, au, 1u);
        if (lane == 0) {
            const float gg = sycl::fmin(ag, clamp_limit);
            const float uu = sycl::fmax(-clamp_limit, sycl::fmin(au, clamp_limit));
            act_out[size_t(hit) * size_t(FF) + size_t(n)] = (gg / (1.0f + sycl::exp(-gg))) * uu;
        }
    }
};

struct Mxfp4RoutedHitsDownScaleGpuPlanKernel : Properties {
    const uint8_t* w_down;
    size_t down_expert_bytes;
    const float* act_in;
    float* out;
    const b70::dsv41_ep::Dsv41Ep6GpuRankPlan36* plan;
    int E;
    int FF;
    size_t rb;
    size_t row_groups;

    void operator()(sycl::nd_item<1> it) const {
        const size_t wg = it.get_group(0);
        const int hit = int(wg / row_groups);
        if (hit < 0 || hit >= plan->n_hits) return;
        const sycl::sub_group sg = it.get_sub_group();
        const int lane = int(sg.get_local_linear_id());
        const int n = int(wg % row_groups) * kRowsPerWg + int(sg.get_group_linear_id());
        if (n >= E) return;
        const size_t le = size_t(plan->hit_expert[hit]);
        const float wt = plan->hit_weight[hit];
        const int nb = FF / kBlockElems;
        const uint8_t* wd_row = w_down + le * down_expert_bytes + size_t(n) * rb;
        const float* a_row = act_in + size_t(hit) * size_t(FF) + lane;
        float ad = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = wd_row + size_t(b) * kBlockBytes;
            const float d = e8m0_to_fp32_half(blk[0]);
            const uint32_t q = blk[1 + lane];
            const float wlo = float(mxfp4_value(q & 0x0Fu)) * d;
            const float whi = float(mxfp4_value(q >> 4)) * d;
            ad = ad + wlo * a_row[size_t(b) * kBlockElems];
            ad = ad + whi * a_row[size_t(b) * kBlockElems + kSubGroup];
        }
        ad = ad + sycl::permute_group_by_xor(sg, ad, 8u);
        ad = ad + sycl::permute_group_by_xor(sg, ad, 4u);
        ad = ad + sycl::permute_group_by_xor(sg, ad, 2u);
        ad = ad + sycl::permute_group_by_xor(sg, ad, 1u);
        if (lane == 0) {
            out[size_t(hit) * size_t(E) + size_t(n)] = ad * wt;
        }
    }
};

inline size_t checked_mul_sz(size_t a, size_t b, const char* msg) {
    if (a != 0 && b > (std::numeric_limits<size_t>::max)() / a) throw std::overflow_error(msg);
    return a * b;
}

}  // namespace detail

inline sycl::event launch_mxfp4_routed_hits_gate_up_clamp_gpu_plan(
    sycl::queue& q, const uint8_t* w_gate, size_t gate_expert_bytes, const uint8_t* w_up, size_t up_expert_bytes,
    const float* x, float* act_out, const b70::dsv41_ep::Dsv41Ep6GpuRankPlan36* plan,
    int max_hits, int n_local_experts, int FF, int K, int M, float clamp_limit) {
    validate_shape(FF, K, M);
    if (!q.is_in_order()) throw std::invalid_argument("mxfp4 gpu-plan gate_up: requires an in-order queue");
    if (max_hits < 1 || max_hits > b70::dsv41_ep::kGpuRouteMaxSlots || n_local_experts <= 0)
        throw std::invalid_argument("mxfp4 gpu-plan gate_up: invalid max_hits or n_local_experts");
    if (!(clamp_limit > 0.0f) || !std::isfinite(clamp_limit))
        throw std::invalid_argument("mxfp4 gpu-plan gate_up: invalid clamp_limit");
    if (!w_gate || !w_up || !x || !act_out || !plan)
        throw std::invalid_argument("mxfp4 gpu-plan gate_up: null device pointer");
    const size_t rb = row_bytes(K);
    if (gate_expert_bytes < detail::checked_mul_sz(size_t(FF), rb, "mxfp4 gpu-plan gate_up: stride overflow") ||
        up_expert_bytes < detail::checked_mul_sz(size_t(FF), rb, "mxfp4 gpu-plan gate_up: stride overflow"))
        throw std::invalid_argument("mxfp4 gpu-plan gate_up: invalid expert stride");
    const size_t act_bytes = detail::checked_mul_sz(
        detail::checked_mul_sz(size_t(max_hits), size_t(FF), "mxfp4 gpu-plan gate_up: act overflow"),
        sizeof(float), "mxfp4 gpu-plan gate_up: act bytes overflow");
    const size_t x_bytes = detail::checked_mul_sz(
        detail::checked_mul_sz(size_t(M), size_t(K), "mxfp4 gpu-plan gate_up: x overflow"),
        sizeof(float), "mxfp4 gpu-plan gate_up: x bytes overflow");
    const size_t gate_bank_bytes =
        detail::checked_mul_sz(size_t(n_local_experts), gate_expert_bytes, "mxfp4 gpu-plan gate_up: gate bank overflow");
    const size_t up_bank_bytes =
        detail::checked_mul_sz(size_t(n_local_experts), up_expert_bytes, "mxfp4 gpu-plan gate_up: up bank overflow");
    if (!detail::ranges_disjoint(act_out, act_bytes, x, x_bytes) ||
        !detail::ranges_disjoint(act_out, act_bytes, w_gate, gate_bank_bytes) ||
        !detail::ranges_disjoint(act_out, act_bytes, w_up, up_bank_bytes))
        throw std::invalid_argument("mxfp4 gpu-plan gate_up: act_out aliases input buffer");
    const size_t row_groups = (size_t(FF) + detail::kRowsPerWg - 1) / detail::kRowsPerWg;
    const size_t groups = size_t(max_hits) * row_groups;
    return q.parallel_for(sycl::nd_range<1>{groups * detail::kWg, size_t(detail::kWg)},
                          detail::Mxfp4RoutedHitsGateUpClampGpuPlanKernel{
                              {}, w_gate, gate_expert_bytes, w_up, up_expert_bytes, x, act_out, plan,
                              FF, K, rb, row_groups, clamp_limit});
}

inline sycl::event launch_mxfp4_routed_hits_down_scale_gpu_plan(
    sycl::queue& q, const uint8_t* w_down, size_t down_expert_bytes, const float* act_in, float* out,
    const b70::dsv41_ep::Dsv41Ep6GpuRankPlan36* plan, int max_hits, int n_local_experts, int E, int FF) {
    validate_shape(E, FF, max_hits);
    if (!q.is_in_order()) throw std::invalid_argument("mxfp4 gpu-plan down: requires an in-order queue");
    if (max_hits < 1 || max_hits > b70::dsv41_ep::kGpuRouteMaxSlots || n_local_experts <= 0)
        throw std::invalid_argument("mxfp4 gpu-plan down: invalid max_hits or n_local_experts");
    if (!w_down || !act_in || !out || !plan)
        throw std::invalid_argument("mxfp4 gpu-plan down: null device pointer");
    const size_t rb = row_bytes(FF);
    if (down_expert_bytes < detail::checked_mul_sz(size_t(E), rb, "mxfp4 gpu-plan down: stride overflow"))
        throw std::invalid_argument("mxfp4 gpu-plan down: invalid expert stride");
    const size_t out_bytes = detail::checked_mul_sz(
        detail::checked_mul_sz(size_t(max_hits), size_t(E), "mxfp4 gpu-plan down: out overflow"),
        sizeof(float), "mxfp4 gpu-plan down: out bytes overflow");
    const size_t act_bytes = detail::checked_mul_sz(
        detail::checked_mul_sz(size_t(max_hits), size_t(FF), "mxfp4 gpu-plan down: act overflow"),
        sizeof(float), "mxfp4 gpu-plan down: act bytes overflow");
    const size_t down_bank_bytes =
        detail::checked_mul_sz(size_t(n_local_experts), down_expert_bytes, "mxfp4 gpu-plan down: bank overflow");
    if (!detail::ranges_disjoint(out, out_bytes, act_in, act_bytes) ||
        !detail::ranges_disjoint(out, out_bytes, w_down, down_bank_bytes))
        throw std::invalid_argument("mxfp4 gpu-plan down: out aliases input buffer");
    const size_t row_groups = (size_t(E) + detail::kRowsPerWg - 1) / detail::kRowsPerWg;
    const size_t groups = size_t(max_hits) * row_groups;
    return q.parallel_for(sycl::nd_range<1>{groups * detail::kWg, size_t(detail::kWg)},
                          detail::Mxfp4RoutedHitsDownScaleGpuPlanKernel{
                              {}, w_down, down_expert_bytes, act_in, out, plan, E, FF, rb, row_groups});
}
#endif  // B70_SHARED_HOST_ONLY

}  // namespace b70::dsv41_mxfp4
