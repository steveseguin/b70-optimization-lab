// Wave-8L Workstream B: chunkwise WY (Yang et al. 2024 / FLA) Gated DeltaNet prefill on Xe2 XMX DPAS, S = 128.
//
// Same contract as GdnPrefillSlm128Kernel (shared/xe2_ops.hpp): per v-head h_v, state S[j = V dim][d = K dim]
// stored ssm_state[(h_v * 128 + j) * 128 + d], updated in place (or written to final_dst), and
//   S <- exp(g_m) S ; delta = beta_m (v_m - S k_m) ; S <- S + delta k_m^T ; out_m = q_scale S q_m.
//
// Chunk form (BT = 16 tokens, G_t = sum_{j<=t} g_j inside the chunk, gamma_t = exp(G_t)):
//   M[t,i] = beta_t exp(G_t - G_i) k_t.k_i (i < t),  T = (I + M)^-1                       (FP32, exact solve)
//   W = T diag(beta gamma) K,  U = T diag(beta) V,  v_new = U - W S^T
//   out = q_scale (diag(gamma) Q S^T + P v_new),  P[t,i] = exp(G_t - G_i) q_t.k_i (i <= t)
//   S' = gamma_15 S + v_new^T Kdec,  Kdec[t] = exp(G_15 - G_t) k_t
// Every decay factor is exp() of a direct sum of g's (no G_t - G_i cancellation), and all exponents are <= 0.
//
// Two kernels per segment of <= 4096 tokens:
//   A (GdnXmxChunkPrepKernel, fully parallel, one thread per (chunk, v-head)): FP32 K K^T / Q K^T, segment-sum decays,
//     M, T = (I + M)^-1 (stored as T^T), the P^T VNNI B tile, gamma / exp(G_15 - G_t) / beta -> 2304 B scratch record.
//   B (GdnXmxSeqKernel, sequential over chunks): a work-group owns 8*NPAIR state rows of one v-head with 2*NPAIR XMX
//     threads (pair (p, hh) holds rows [8p, 8p+8) x k-tiles [4hh, 4hh+4) of the FP32 state as four DPAS C tiles) and
//     16 builder threads that build chunk c+1's -W^T / Q'^T / Kdec VNNI tiles and U^T rows into SLM while the XMX
//     threads finish chunk c-1 (v_new = pair-partial sum, out^T += v_new^T P^T, S = gamma_15 S + v_new^T Kdec) and
//     start chunk c (partial v_new^T = U^T + S (-W)^T, out^T = S Q'^T over own k-tiles). One barrier per chunk.
//   2D LSC loads read OOB rows as 0 and 2D stores clip rows >= M, which handles ragged tails (padded g = beta = 0).
// Precision: PREC selects fp16 or bf16 operands, single pass or the 3-product hi/lo split
//   a*b ~= ah*bh + ah*bl + al*bh   (fp16 split: ~22-bit operands; bf16 split: ~16-bit operands).
// FP32 accumulation everywhere; the prep (dots, T, W, U, decays) is plain FP32.
#pragma once

#include "kernel_plan_types.hpp"
#include "prof_sink.hpp"

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace b70 {

enum GdnXmxPrec : int {
    GDN_XMX_F16    = 0,   // single fp16 pass (fastest, ~1e-3 relative)
    GDN_XMX_F16X3  = 1,   // fp16 hi/lo split, 3 DPAS per product (default)
    GDN_XMX_BF16   = 2,   // single bf16 pass
    GDN_XMX_BF16X3 = 3,   // bf16 hi/lo split, 3 DPAS per product (no fp16 range limit)
};

namespace gdnx_detail {
namespace es  = sycl::ext::intel::esimd;
namespace esx = sycl::ext::intel::experimental::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;

// exp(x) for x <= 0, Cephes expf reduction + polynomial (<= 2 ulp); results below FLT_MIN flush to 0.
template <int N>
ESIMD_INLINE es::simd<float, N> exp_nonpos(es::simd<float, N> x) SYCL_ESIMD_FUNCTION {
    x = es::max(x, es::simd<float, N>(-104.0f));
    const es::simd<float, N> n = es::rnde<float>(x * 1.44269504088896341f);
    es::simd<float, N> r = x - n * 0.693359375f;
    r = r - n * (-2.12194440e-4f);
    es::simd<float, N> p = 1.9875691500e-4f;
    p = p * r + 1.3981999507e-3f;
    p = p * r + 8.3334519073e-3f;
    p = p * r + 4.1665795894e-2f;
    p = p * r + 1.6666665459e-1f;
    p = p * r + 5.0000001201e-1f;
    const es::simd<float, N> y = p * (r * r) + r + 1.0f;
    const es::simd<int, N> ni = es::convert<int>(n);
    es::simd<int, N> bits = (ni + 127) << 23;
    es::simd<float, N> res = y * bits.template bit_cast_view<float>();
    res.merge(es::simd<float, N>(0.0f), ni < -126);
    return res;
}

// Hillis-Steele scans over 16 lanes (all inputs <= 0, so no cancellation).
template <int SH>
ESIMD_INLINE void scan_up(es::simd<float, 16>& x) SYCL_ESIMD_FUNCTION {     // x[i] += x[i - SH]
    es::simd<float, 16> t = 0.0f;
    t.template select<16 - SH, 1>(SH) = x.template select<16 - SH, 1>(0);
    x += t;
}
template <int SH>
ESIMD_INLINE void scan_down(es::simd<float, 16>& x) SYCL_ESIMD_FUNCTION {   // x[i] += x[i + SH]
    es::simd<float, 16> t = 0.0f;
    t.template select<16 - SH, 1>(0) = x.template select<16 - SH, 1>(SH);
    x += t;
}
// out[i] = sum_{j <= i} x[j]
ESIMD_INLINE es::simd<float, 16> prefix_incl16(es::simd<float, 16> x) SYCL_ESIMD_FUNCTION {
    scan_up<1>(x); scan_up<2>(x); scan_up<4>(x); scan_up<8>(x);
    return x;
}
// out[i] = sum_{j > i} x[j]
ESIMD_INLINE es::simd<float, 16> suffix_excl16(es::simd<float, 16> x) SYCL_ESIMD_FUNCTION {
    es::simd<float, 16> y = 0.0f;
    y.template select<15, 1>(0) = x.template select<15, 1>(1);
    scan_down<1>(y); scan_down<2>(y); scan_down<4>(y); scan_down<8>(y);
    return y;
}

// Transposed 2D load of a [16 rows x 8 cols] fp32 block -> [8 cols][16 rows] (OOB rows read as 0).
ESIMD_INLINE es::simd<float, 128> load_t8x16(const float* base, unsigned sw, unsigned sh, unsigned pitch, int x, int y)
    SYCL_ESIMD_FUNCTION {
    es::simd<uint32_t, 128> u = esx::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(
        reinterpret_cast<const uint32_t*>(base), sw, sh, pitch, x, y);
    return u.template bit_cast_view<float>().read();
}

template <typename XT, bool SPLIT, int N>
ESIMD_INLINE void split2(const es::simd<float, N>& x, es::simd<XT, N>& hi, es::simd<XT, N>& lo) SYCL_ESIMD_FUNCTION {
    hi = x;
    if constexpr (SPLIT) {
        const es::simd<float, N> hf = hi;
        lo = x - hf;
    }
}

template <typename XT>
ESIMD_INLINE es::simd<float, 128> dpas_acc(es::simd<float, 128> c, const es::simd<XT, 256>& b,
                                           const es::simd<XT, 128>& a) SYCL_ESIMD_FUNCTION {
    return xmx::dpas<8, 8, float, float, XT, XT>(c, b, a);
}

// pack two 16-wide fp32-derived rows per VNNI pair-row: rows [2q, 2q+1] of an [R x 16] block -> o[q][n][2]
template <typename XT, int R>
ESIMD_INLINE es::simd<XT, R * 16> pack_rows_vnni(es::simd<XT, R * 16> h) SYCL_ESIMD_FUNCTION {
    es::simd<XT, R * 16> o;
    #pragma unroll
    for (int q = 0; q < R / 2; ++q) {
        o.template select<16, 2>(q * 32 + 0) = h.template select<16, 1>((2 * q + 0) * 16);
        o.template select<16, 2>(q * 32 + 1) = h.template select<16, 1>((2 * q + 1) * 16);
    }
    return o;
}

// TF32 hi/lo split: hi = x rounded (half away from zero) to the 19-bit TF32 grid, lo = x - hi (exact in fp32; the
// XMX unit truncates lo to TF32, error <= 2^-21 |x|).  DPAS reads TF32 operands as raw fp32 bit patterns.
template <int N>
ESIMD_INLINE void split_tf32(es::simd<float, N> x, es::simd<float, N>& hi, es::simd<float, N>& lo) SYCL_ESIMD_FUNCTION {
    es::simd<uint32_t, N> b = x.template bit_cast_view<uint32_t>().read();
    b = (b + 0x1000u) & 0xFFFFE000u;
    hi = b.template bit_cast_view<float>().read();
    lo = x - hi;
}
using tf32_t = sycl::ext::intel::experimental::esimd::tfloat32;
using es_simd_f16 = es::simd<float, 16>;
// C[8 x 16] += A[8 x 8] * B[8 x 16], TF32 operands given as fp32 bit patterns (row-major).
ESIMD_INLINE es::simd<float, 128> dpas_tf32(es::simd<float, 128> c, es::simd<float, 128> b,
                                            es::simd<float, 64> a) SYCL_ESIMD_FUNCTION {
    return xmx::dpas<8, 8, float, float, tf32_t, tf32_t>(c, b.template bit_cast_view<tf32_t>().read(),
                                                         a.template bit_cast_view<tf32_t>().read());
}

// Operand scales (powers of two: exact) keep the fp16 low halves out of the subnormal range.
constexpr float SC_W = 64.0f;     // -W, U          (|k| components ~ 0.09)
constexpr float SC_K = 64.0f;     // Kdec, state C  (|k| components ~ 0.09)
constexpr float SC_O = 1024.0f;   // Q', P, out     (q_scale * |q| components ~ 0.008)

// Kernel A -> Kernel B per-(chunk, h_v) record
constexpr int ITEM_BYTES = 2304;
constexpr int OFF_TT  = 0;      // T^T  [16 i][16 t] f32
constexpr int OFF_PH  = 1024;   // SC_O * q_scale * P^T VNNI B tile, hi (256 x 16-bit)
constexpr int OFF_PL  = 1536;   //   ... lo
constexpr int OFF_GAM = 2048;   // gamma_t = exp(G_t)        [16] f32
constexpr int OFF_KDE = 2112;   // exp(G_15 - G_t)           [16] f32
constexpr int OFF_BV  = 2176;   // beta_t (0 for padded)     [16] f32
}  // namespace gdnx_detail

template <int PREC>
using GdnXmxElemT = std::conditional_t<(PREC == GDN_XMX_BF16 || PREC == GDN_XMX_BF16X3),
                                       sycl::ext::oneapi::bfloat16, sycl::half>;
template <int PREC>
constexpr bool gdn_xmx_split() { return PREC == GDN_XMX_F16X3 || PREC == GDN_XMX_BF16X3; }

// Kernel A: fully parallel chunk prep, one ESIMD thread per (16-token chunk, v-head). FP32 throughout.
template <int PREC>
struct GdnXmxChunkPrepKernel {
    static constexpr int S = 128;
    using XT = GdnXmxElemT<PREC>;
    static constexpr bool SPLIT = gdn_xmx_split<PREC>();

    const float* Q;
    const float* K;
    const float* g;
    const float* beta;
    uint8_t* scr;
    int M, H_k, H_v, hv_offset, hf_v_per_k, n_items;
    float q_scale;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        namespace es = gdnx_detail::es;
        using namespace gdnx_detail;
        const int gid = static_cast<int>(it.get_global_id(0));
        if (gid >= n_items) return;
        const int h_v = gid % H_v;
        const int c0  = (gid / H_v) * 16;
        const int L   = (M - c0 < 16) ? (M - c0) : 16;
        const int h_k = (hf_v_per_k > 0) ? (((hv_offset + h_v) / hf_v_per_k) % H_k) : ((hv_offset + h_v) % H_k);
        const float* Kb = K + static_cast<size_t>(h_k) * S;
        const float* Qb = Q + static_cast<size_t>(h_k) * S;
        const unsigned surf_w  = S * 4 - 1;
        const unsigned surf_h  = static_cast<unsigned>(M) - 1u;
        const unsigned pitch_k = static_cast<unsigned>(H_k) * S * 4 - 1;
        const es::simd<int, 16> iota(0, 1);
        const es::simd_mask<16> valid = iota < L;

        // K K^T and Q K^T over all 128 dims (rows t, cols i)
        es::simd<float, 256> kk = 0.0f, qk = 0.0f;
        #pragma unroll 2
        for (int sl = 0; sl < 16; ++sl) {
            es::simd<float, 128> Kt = load_t8x16(Kb, surf_w, surf_h, pitch_k, sl * 8, c0);
            es::simd<float, 128> Qt = load_t8x16(Qb, surf_w, surf_h, pitch_k, sl * 8, c0);
            #pragma unroll
            for (int d = 0; d < 8; ++d) {
                es::simd<float, 16> kd = Kt.template select<16, 1>(d * 16);
                es::simd<float, 16> qd = Qt.template select<16, 1>(d * 16);
                #pragma unroll
                for (int t = 0; t < 16; ++t) {
                    kk.template select<16, 1>(t * 16) += float(kd[t]) * kd;
                    qk.template select<16, 1>(t * 16) += float(qd[t]) * kd;
                }
            }
        }

        const es::simd<uint32_t, 16> gb_off =
            (es::simd<uint32_t, 16>(static_cast<uint32_t>(c0)) + es::simd<uint32_t, 16>(0, 1)) *
                static_cast<uint32_t>(H_v * 4) + static_cast<uint32_t>(h_v * 4);
        es::simd<float, 16> gv = es::gather<float, 16>(g, gb_off, valid);
        es::simd<float, 16> bv = es::gather<float, 16>(beta, gb_off, valid);
        gv.merge(es::simd<float, 16>(0.0f), !valid);
        bv.merge(es::simd<float, 16>(0.0f), !valid);

        // M (strictly lower) and P (lower incl. diagonal, pre-scaled by SC_O * q_scale); decay = exp(sum_{i<j<=t} g_j)
        es::simd<float, 256> Mm, Pm;
        const float psc = q_scale * SC_O;
        #pragma unroll
        for (int t = 0; t < 16; ++t) {
            es::simd<float, 16> h = gv;
            h.merge(es::simd<float, 16>(0.0f), iota > t);
            es::simd<float, 16> dec = exp_nonpos<16>(suffix_excl16(h));
            es::simd<float, 16> mrow = kk.template select<16, 1>(t * 16) * dec * float(bv[t]);
            mrow.merge(es::simd<float, 16>(0.0f), iota >= t);
            es::simd<float, 16> prow = qk.template select<16, 1>(t * 16) * dec * psc;
            prow.merge(es::simd<float, 16>(0.0f), iota > t);
            Mm.template select<16, 1>(t * 16) = mrow;
            Pm.template select<16, 1>(t * 16) = prow;
        }
        // T = (I + M)^-1 by forward substitution, stored transposed
        es::simd<float, 256> T;
        #pragma unroll
        for (int t = 0; t < 16; ++t) {
            es::simd<float, 16> row = 0.0f;
            row.merge(es::simd<float, 16>(1.0f), iota == t);
            #pragma unroll
            for (int i = 0; i < t; ++i) row -= float(Mm[t * 16 + i]) * T.template select<16, 1>(i * 16);
            T.template select<16, 1>(t * 16) = row;
        }
        uint8_t* rec = scr + static_cast<size_t>(gid) * ITEM_BYTES;
        {
            es::simd<float, 256> Tt;
            #pragma unroll
            for (int i = 0; i < 16; ++i) Tt.template select<16, 1>(i * 16) = T.template select<16, 16>(i);
            es::block_store<float, 128>(reinterpret_cast<float*>(rec + OFF_TT), Tt.template select<128, 1>(0).read());
            es::block_store<float, 128>(reinterpret_cast<float*>(rec + OFF_TT + 512), Tt.template select<128, 1>(128).read());
        }
        {
            es::simd<float, 256> Pt;   // Pt[i][t] = P[t][i]
            #pragma unroll
            for (int i = 0; i < 16; ++i) Pt.template select<16, 1>(i * 16) = Pm.template select<16, 16>(i);
            es::simd<XT, 256> ph, pl;
            split2<XT, SPLIT>(Pt, ph, pl);
            es::simd<XT, 256> pk = pack_rows_vnni<XT, 16>(ph);
            es::block_store<XT, 256>(reinterpret_cast<XT*>(rec + OFF_PH), pk);
            if constexpr (SPLIT) {
                es::simd<XT, 256> pkl = pack_rows_vnni<XT, 16>(pl);
                es::block_store<XT, 256>(reinterpret_cast<XT*>(rec + OFF_PL), pkl);
            }
        }
        es::simd<float, 16> gam = exp_nonpos<16>(prefix_incl16(gv));
        es::simd<float, 16> kde = exp_nonpos<16>(suffix_excl16(gv));
        es::block_store<float, 16>(reinterpret_cast<float*>(rec + OFF_GAM), gam);
        es::block_store<float, 16>(reinterpret_cast<float*>(rec + OFF_KDE), kde);
        es::block_store<float, 16>(reinterpret_cast<float*>(rec + OFF_BV), bv);
    }
};

// Kernel A for H_v = 2 * H_k with v-heads h_k and h_k + H_k on K/Q head h_k (hf_v_per_k = 0, hv_offset a multiple of H_k):
// one thread per (chunk, k-head) forms K K^T and Q K^T once and writes the records of both v-heads. Each record holds the
// bits GdnXmxChunkPrepKernel writes: the same operations in the same order.
template <int PREC>
struct GdnXmxChunkPrepGrouped2Kernel {
    static constexpr int S = 128;
    using XT = GdnXmxElemT<PREC>;
    static constexpr bool SPLIT = gdn_xmx_split<PREC>();

    const float* Q;
    const float* K;
    const float* g;
    const float* beta;
    uint8_t* scr;
    int M, H_k, H_v, n_items_k;
    float q_scale;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        namespace es = gdnx_detail::es;
        using namespace gdnx_detail;
        const int gid = static_cast<int>(it.get_global_id(0));
        if (gid >= n_items_k) return;
        const int h_k   = gid % H_k;
        const int c_idx = gid / H_k;
        const int c0    = c_idx * 16;
        const int L     = (M - c0 < 16) ? (M - c0) : 16;
        const float* Kb = K + static_cast<size_t>(h_k) * S;
        const float* Qb = Q + static_cast<size_t>(h_k) * S;
        const unsigned surf_w  = S * 4 - 1;
        const unsigned surf_h  = static_cast<unsigned>(M) - 1u;
        const unsigned pitch_k = static_cast<unsigned>(H_k) * S * 4 - 1;
        const es::simd<int, 16> iota(0, 1);
        const es::simd_mask<16> valid = iota < L;

        // K K^T and Q K^T over all 128 dims (rows t, cols i)
        es::simd<float, 256> kk = 0.0f, qk = 0.0f;
        #pragma unroll 2
        for (int sl = 0; sl < 16; ++sl) {
            es::simd<float, 128> Kt = load_t8x16(Kb, surf_w, surf_h, pitch_k, sl * 8, c0);
            es::simd<float, 128> Qt = load_t8x16(Qb, surf_w, surf_h, pitch_k, sl * 8, c0);
            #pragma unroll
            for (int d = 0; d < 8; ++d) {
                es::simd<float, 16> kd = Kt.template select<16, 1>(d * 16);
                es::simd<float, 16> qd = Qt.template select<16, 1>(d * 16);
                #pragma unroll
                for (int t = 0; t < 16; ++t) {
                    kk.template select<16, 1>(t * 16) += float(kd[t]) * kd;
                    qk.template select<16, 1>(t * 16) += float(qd[t]) * kd;
                }
            }
        }

        const float psc = q_scale * SC_O;
        #pragma unroll 1
        for (int r = 0; r < 2; ++r) {
            const int h_v = h_k + r * H_k;
            uint8_t* rec = scr + (static_cast<size_t>(c_idx) * H_v + h_v) * ITEM_BYTES;
            const es::simd<uint32_t, 16> gb_off =
                (es::simd<uint32_t, 16>(static_cast<uint32_t>(c0)) + es::simd<uint32_t, 16>(0, 1)) *
                    static_cast<uint32_t>(H_v * 4) + static_cast<uint32_t>(h_v * 4);
            es::simd<float, 16> gv = es::gather<float, 16>(g, gb_off, valid);
            es::simd<float, 16> bv = es::gather<float, 16>(beta, gb_off, valid);
            gv.merge(es::simd<float, 16>(0.0f), !valid);
            bv.merge(es::simd<float, 16>(0.0f), !valid);

            // kk and qk stay live (32 GRF), so M, T and P each leave scope as soon as they are used.
            es::simd<float, 256> Pm;
            {
                es::simd<float, 256> T;
                {
                    es::simd<float, 256> Mm;
                    #pragma unroll
                    for (int t = 0; t < 16; ++t) {
                        es::simd<float, 16> h = gv;
                        h.merge(es::simd<float, 16>(0.0f), iota > t);
                        es::simd<float, 16> dec = exp_nonpos<16>(suffix_excl16(h));
                        es::simd<float, 16> mrow = kk.template select<16, 1>(t * 16) * dec * float(bv[t]);
                        mrow.merge(es::simd<float, 16>(0.0f), iota >= t);
                        es::simd<float, 16> prow = qk.template select<16, 1>(t * 16) * dec * psc;
                        prow.merge(es::simd<float, 16>(0.0f), iota > t);
                        Mm.template select<16, 1>(t * 16) = mrow;
                        Pm.template select<16, 1>(t * 16) = prow;
                    }
                    #pragma unroll
                    for (int t = 0; t < 16; ++t) {
                        es::simd<float, 16> row = 0.0f;
                        row.merge(es::simd<float, 16>(1.0f), iota == t);
                        #pragma unroll
                        for (int i = 0; i < t; ++i) row -= float(Mm[t * 16 + i]) * T.template select<16, 1>(i * 16);
                        T.template select<16, 1>(t * 16) = row;
                    }
                }
                es::simd<float, 256> Tt;
                #pragma unroll
                for (int i = 0; i < 16; ++i) Tt.template select<16, 1>(i * 16) = T.template select<16, 16>(i);
                es::block_store<float, 128>(reinterpret_cast<float*>(rec + OFF_TT), Tt.template select<128, 1>(0).read());
                es::block_store<float, 128>(reinterpret_cast<float*>(rec + OFF_TT + 512), Tt.template select<128, 1>(128).read());
            }
            {
                es::simd<float, 256> Pt;   // Pt[i][t] = P[t][i]
                #pragma unroll
                for (int i = 0; i < 16; ++i) Pt.template select<16, 1>(i * 16) = Pm.template select<16, 16>(i);
                es::simd<XT, 256> ph, pl;
                split2<XT, SPLIT>(Pt, ph, pl);
                es::simd<XT, 256> pk = pack_rows_vnni<XT, 16>(ph);
                es::block_store<XT, 256>(reinterpret_cast<XT*>(rec + OFF_PH), pk);
                if constexpr (SPLIT) {
                    es::simd<XT, 256> pkl = pack_rows_vnni<XT, 16>(pl);
                    es::block_store<XT, 256>(reinterpret_cast<XT*>(rec + OFF_PL), pkl);
                }
            }
            es::simd<float, 16> gam = exp_nonpos<16>(prefix_incl16(gv));
            es::simd<float, 16> kde = exp_nonpos<16>(suffix_excl16(gv));
            es::block_store<float, 16>(reinterpret_cast<float*>(rec + OFF_GAM), gam);
            es::block_store<float, 16>(reinterpret_cast<float*>(rec + OFF_KDE), kde);
            es::block_store<float, 16>(reinterpret_cast<float*>(rec + OFF_BV), bv);
        }
    }
};

// Launches GdnXmxChunkPrepGrouped2Kernel. The caller checked H_v == 2 * H_k and hv_offset % H_k == 0; anything else throws.
template <int PREC>
inline sycl::event launch_gdn_xmx_chunk_prep_g2(
    sycl::queue& q,
    const float* Q, const float* K, const float* g, const float* beta,
    uint8_t* scr,               // ceil(M / 16) * H_v records of ITEM_BYTES
    int M, int H_k, int H_v, int hv_offset, float q_scale
) {
    if (!Q || !K || !g || !beta || !scr || !q.is_in_order())
        throw std::invalid_argument("launch_gdn_xmx_chunk_prep_g2: null pointer or out-of-order queue");
    if (M < 1 || H_k < 1 || H_k > 32768 ||
        static_cast<int64_t>(H_v) != 2 * static_cast<int64_t>(H_k) ||
        hv_offset < 0 || hv_offset % H_k != 0)
        throw std::invalid_argument("launch_gdn_xmx_chunk_prep_g2: needs H_v = 2 * H_k and hv_offset a multiple of H_k");
    constexpr size_t WG = 16;
    const int64_t n_chunks = (static_cast<int64_t>(M) + 15) / 16;
    const int64_t n_items_k64 = n_chunks * static_cast<int64_t>(H_k);
    if (n_items_k64 <= 0 || n_items_k64 > std::numeric_limits<int>::max() ||
        n_chunks * static_cast<int64_t>(H_v) > std::numeric_limits<int>::max() / static_cast<int64_t>(gdnx_detail::ITEM_BYTES) ||
        static_cast<int64_t>(M) * static_cast<int64_t>(H_v) > std::numeric_limits<uint32_t>::max())
        throw std::invalid_argument("launch_gdn_xmx_chunk_prep_g2: dimensions exceed index range");
    const int n_items_k = static_cast<int>(n_items_k64);
    const size_t glob = (static_cast<size_t>(n_items_k) + WG - 1) / WG * WG;
    return prof_emit(q.parallel_for(sycl::nd_range<1>(glob, WG),
        GdnXmxChunkPrepGrouped2Kernel<PREC>{Q, K, g, beta, scr, M, H_k, H_v, n_items_k, q_scale}));
}

// Kernel B: sequential chunk recurrence, producer/consumer with a skewed pair pipeline (one barrier per chunk).
// A work-group owns ROWS = 8*NPAIR state rows of one v-head: 2*NPAIR XMX threads + 32 builder threads (16 K-side, 16 Q/V-side).
//   XMX thread (p, hh) keeps rows [8p, 8p+8) x k-tiles [4hh, 4hh+4) of the FP32 state (four DPAS C tiles).
//   Iteration c (then one barrier):
//     builders: chunk c+1's -W^T / Q'^T (slot (c+1)%2), Kdec (slot (c+1)%3) VNNI tiles for k dims [8j, 8j+8) and
//               U^T rows of row block j (j < NPAIR);
//     XMX:      finish chunk c-1 -- v_new = own + partner partial (SLM), out^T = partials + v_new^T P^T (hh = 0 stores),
//               S = gamma_15 S + v_new^T Kdec on own tiles -- then start chunk c: partial v_new^T / out^T over own
//               k-tiles -> SLM (slot c%2).
template <int NPAIR, int PREC>
struct GdnXmxSeqKernel {
    static_assert(NPAIR == 4 || NPAIR == 8 || NPAIR == 16, "NPAIR must be 4, 8 or 16");
    static constexpr int S    = 128;
    static constexpr int NX   = 2 * NPAIR;          // XMX threads
    static constexpr int NBLD = 32;                 // builder threads: 16 K-side + 16 Q/V-side
    static constexpr int NT   = NX + NBLD;
    static constexpr int ROWS = 8 * NPAIR;
    static constexpr int WPH  = S / ROWS;
    using XT = GdnXmxElemT<PREC>;
    static constexpr bool SPLIT = gdn_xmx_split<PREC>();
    static constexpr int NP   = SPLIT ? 2 : 1;
    static constexpr int TB   = 512;
    // SLM layout
    static constexpr int WQ_SLOT = 16 * NP * TB;            // -W^T tiles 0..7, Q'^T tiles 8..15 (x NP parts)
    static constexpr int PX_OFF  = 8 * NP * TB;             // + P^T VNNI tile (x NP parts) + gamma[16] of the chunk
    static constexpr int KD_SLOT = PX_OFF + NP * 512 + 64;
    static constexpr int U_SLOT  = NPAIR * 512;
    static constexpr int PV_SLOT = NX * 512 + NPAIR * 512;  // v partials of all XMX threads + o partials of hh = 1
    static constexpr int OFF_WQ  = 0;
    static constexpr int OFF_KD  = OFF_WQ + 2 * WQ_SLOT;
    static constexpr int OFF_U   = OFF_KD + 3 * KD_SLOT;
    static constexpr int OFF_PV  = OFF_U + 2 * U_SLOT;
    static constexpr int SLM_TOT = OFF_PV + 2 * PV_SLOT;
    static_assert(SLM_TOT <= 128 * 1024, "SLM budget");

    const float* Q;
    const float* K;
    const float* V;
    const uint8_t* scr;
    const float* state_in;
    float* state_out;
    float* out;
    int M, H_k, H_v, hv_offset, hf_v_per_k;
    float q_scale;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }

    // builder j of ROLE 0 (K side): chunk c's Kdec tile part, -W^T rows for k dims [8j, 8j+8), P^T / gamma staging.
    // builder j of ROLE 1 (Q/V side): chunk c's Q'^T rows for k dims [8j, 8j+8) and U^T rows of row block j.
    template <int ROLE>
    ESIMD_INLINE void build(int j, int c, int r0, int h_v, const float* Kb, const float* Qb, const float* Vb,
                            unsigned surf_w, unsigned surf_h, unsigned pitch_k, unsigned pitch_v) const SYCL_ESIMD_FUNCTION {
        namespace es = gdnx_detail::es;
        using namespace gdnx_detail;
        const int c0 = c * 16;
        const uint32_t wq = OFF_WQ + static_cast<uint32_t>(c & 1) * WQ_SLOT;
        const uint32_t kd = OFF_KD + static_cast<uint32_t>(c % 3) * KD_SLOT;
        const uint32_t us = OFF_U + static_cast<uint32_t>(c & 1) * U_SLOT;
        const float* rf = reinterpret_cast<const float*>(scr + (static_cast<size_t>(c) * H_v + h_v) * ITEM_BYTES);
        const int kg = j * 8;
        const int kt = j >> 1;
        const uint32_t hb = static_cast<uint32_t>(j & 1);
        es::simd<float, 16> gam = es::block_load<float, 16>(rf + OFF_GAM / 4);
        if constexpr (ROLE == 1) {
            {   // Q'^T rows
                es::simd<float, 128> Qt = load_t8x16(Qb, surf_w, surf_h, pitch_k, kg, c0);
                es::simd<float, 16> qg = gam * (q_scale * SC_O);
                #pragma unroll
                for (int d = 0; d < 8; ++d) Qt.template select<16, 1>(d * 16) = Qt.template select<16, 1>(d * 16) * qg;
                es::simd<XT, 128> qh, ql;
                split2<XT, SPLIT>(Qt, qh, ql);
                es::slm_block_store<XT, 128>(wq + ((8 + kt) * NP) * TB + hb * 256, pack_rows_vnni<XT, 8>(qh));
                if constexpr (SPLIT)
                    es::slm_block_store<XT, 128>(wq + ((8 + kt) * NP + 1) * TB + hb * 256, pack_rows_vnni<XT, 8>(ql));
            }
            if (j < NPAIR) {   // U^T rows (x SC_W) of row block j: Ut[v][t] = sum_i beta_i V[i][v] T[t][i]
                es::simd<float, 128> Vt = load_t8x16(Vb, surf_w, surf_h, pitch_v, r0 + j * 8, c0);
                es::simd<float, 256> Tt;
                Tt.template select<128, 1>(0)   = es::block_load<float, 128>(rf + OFF_TT / 4);
                Tt.template select<128, 1>(128) = es::block_load<float, 128>(rf + OFF_TT / 4 + 128);
                es::simd<float, 16> bs = es::block_load<float, 16>(rf + OFF_BV / 4) * SC_W;
                #pragma unroll
                for (int v = 0; v < 8; ++v) Vt.template select<16, 1>(v * 16) = Vt.template select<16, 1>(v * 16) * bs;
                es::simd<float, 128> Ut = 0.0f;
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    es::simd<float, 16> tr = Tt.template select<16, 1>(i * 16);
                    #pragma unroll
                    for (int v = 0; v < 8; ++v) Ut.template select<16, 1>(v * 16) += float(Vt[v * 16 + i]) * tr;
                }
                es::slm_block_store<float, 128>(us + j * 512, Ut);
            }
        } else {
        es::simd<float, 256> Tt;
        Tt.template select<128, 1>(0)   = es::block_load<float, 128>(rf + OFF_TT / 4);
        Tt.template select<128, 1>(128) = es::block_load<float, 128>(rf + OFF_TT / 4 + 128);
        es::simd<float, 16> bv  = es::block_load<float, 16>(rf + OFF_BV / 4);
        es::simd<float, 16> kde = es::block_load<float, 16>(rf + OFF_KDE / 4) * SC_K;
        es::simd<float, 16> cw  = bv * gam * SC_W;
        if (j < NP) {   // stage the P^T tile part of this chunk next to its Kdec tiles
            const uint32_t* rp = reinterpret_cast<const uint32_t*>(scr + (static_cast<size_t>(c) * H_v + h_v) * ITEM_BYTES + OFF_PH + j * 512);
            es::slm_block_store<uint32_t, 128>(kd + PX_OFF + j * 512, es::block_load<uint32_t, 128>(rp));
        } else if (j == NP) {
            es::slm_block_store<float, 16>(kd + PX_OFF + NP * 512, gam);
        }
        es::simd<float, 128> Kt = load_t8x16(Kb, surf_w, surf_h, pitch_k, kg, c0);
        {   // Kdec tile [16 t x 16 k]: dword(t/2, k) = (Kd[2p][k], Kd[2p+1][k])
            es::simd<float, 128> Kd;
            #pragma unroll
            for (int d = 0; d < 8; ++d) Kd.template select<16, 1>(d * 16) = Kt.template select<16, 1>(d * 16) * kde;
            es::simd<XT, 128> kh, kl;
            split2<XT, SPLIT>(Kd, kh, kl);
            #pragma unroll
            for (int part = 0; part < NP; ++part) {
                es::simd<XT, 128> kp = (part == 0) ? kh : kl;
                es::simd<uint32_t, 64> kw = kp.template bit_cast_view<uint32_t>().read();
                es::simd<uint32_t, 64> kx;   // kx[pr][k'] = kw[k'][pr]
                #pragma unroll
                for (int pr = 0; pr < 8; ++pr) kx.template select<8, 1>(pr * 8) = kw.template select<8, 8>(pr);
                #pragma unroll
                for (int pr = 0; pr < 8; ++pr)
                    es::slm_block_store<uint32_t, 8>(kd + (kt * NP + part) * TB + pr * 64 + hb * 32,
                                                     kx.template select<8, 1>(pr * 8).read());
            }
        }
        {   // -W^T rows: Wt[d][t] = -sum_i SC_W beta_i gamma_i K[i][d] T[t][i]
            #pragma unroll
            for (int d = 0; d < 8; ++d) Kt.template select<16, 1>(d * 16) = Kt.template select<16, 1>(d * 16) * cw;
            es::simd<float, 128> Wt = 0.0f;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                es::simd<float, 16> tr = Tt.template select<16, 1>(i * 16);
                #pragma unroll
                for (int d = 0; d < 8; ++d) Wt.template select<16, 1>(d * 16) -= float(Kt[d * 16 + i]) * tr;
            }
            es::simd<XT, 128> wh, wl;
            split2<XT, SPLIT>(Wt, wh, wl);
            es::slm_block_store<XT, 128>(wq + (kt * NP) * TB + hb * 256, pack_rows_vnni<XT, 8>(wh));
            if constexpr (SPLIT)
                es::slm_block_store<XT, 128>(wq + (kt * NP + 1) * TB + hb * 256, pack_rows_vnni<XT, 8>(wl));
        }
        }
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        namespace es  = gdnx_detail::es;
        namespace esx = gdnx_detail::esx;
        using namespace gdnx_detail;
        es::slm_init<SLM_TOT>();

        const int tid = static_cast<int>(it.get_local_id(0));
        const int wg  = static_cast<int>(it.get_group(0));
        const int h_v = wg / WPH;
        const int r0  = (wg % WPH) * ROWS;
        const int h_k = (hf_v_per_k > 0) ? (((hv_offset + h_v) / hf_v_per_k) % H_k) : ((hv_offset + h_v) % H_k);
        const float* Kb = K + static_cast<size_t>(h_k) * S;
        const float* Qb = Q + static_cast<size_t>(h_k) * S;
        const float* Vb = V + static_cast<size_t>(h_v) * S;
        float* Ob = out + static_cast<size_t>(h_v) * S;
        const unsigned surf_w  = S * 4 - 1;
        const unsigned surf_h  = static_cast<unsigned>(M) - 1u;
        const unsigned pitch_k = static_cast<unsigned>(H_k) * S * 4 - 1;
        const unsigned pitch_v = static_cast<unsigned>(H_v) * S * 4 - 1;
        constexpr auto cc = esx::cache_hint::cached;
        const int n_chunks = (M + 15) / 16;

        // Threads are spread round-robin over the 8 vector engines by id (tid % 8), so tid < NX vs the rest balances
        // XMX and builder threads on every engine.
        const int xi = tid;
        if (tid < NX) {
            const int p    = xi % NPAIR;
            const int hh   = xi / NPAIR;
            const int pt   = hh ? (xi - NPAIR) : (xi + NPAIR);
            const int my_r = r0 + p * 8;
            const int kt0  = hh * 4;
            const float* sin = state_in + static_cast<size_t>(h_v) * S * S;
            es::simd<float, 128> st[4];
            #pragma unroll
            for (int k = 0; k < 4; ++k)
                st[k] = esx::lsc_load_2d<float, 16, 8>(sin, S * 4 - 1, S - 1, S * 4 - 1, (kt0 + k) * 16, my_r);
            es::simd<float, 128> av, ao;   // own partials of the previous chunk (live across the barrier)
            es::barrier();                 // chunk 0 tiles ready
            for (int c = 0; c <= n_chunks; ++c) {
                if (c > 0) {   // ---- finish chunk c-1 ----
                    const int cp = c - 1;
                    const uint32_t pv = OFF_PV + static_cast<uint32_t>(cp & 1) * PV_SLOT;
                    const uint32_t kd = OFF_KD + static_cast<uint32_t>(cp % 3) * KD_SLOT;
                    es::simd<float, 128> vn = (av + es::slm_block_load<float, 128>(pv + pt * 512)) * (1.0f / SC_W);
                    es::simd<XT, 128> vh, vl;
                    split2<XT, SPLIT>(vn, vh, vl);
                    if (hh == 0) {
                        es::simd<float, 128> ot = ao + es::slm_block_load<float, 128>(pv + NX * 512 + p * 512);
                        es::simd<XT, 256> bph = es::slm_block_load<XT, 256>(kd + PX_OFF);
                        ot = dpas_acc<XT>(ot, bph, vh);
                        if constexpr (SPLIT) {
                            es::simd<XT, 256> bpl = es::slm_block_load<XT, 256>(kd + PX_OFF + 512);
                            es::simd<float, 128> ox = dpas_acc<XT>(es::simd<float, 128>(0.0f), bph, vl);
                            ox = dpas_acc<XT>(ox, bpl, vh);
                            ot += ox;
                        }
                        es::simd<float, 128> o2;
                        #pragma unroll
                        for (int t = 0; t < 16; ++t) o2.template select<8, 1>(t * 8) = ot.template select<8, 16>(t);
                        o2 *= (1.0f / SC_O);
                        esx::lsc_store_2d<float, 8, 8>(Ob, surf_w, surf_h, pitch_v, my_r, cp * 16, o2.template select<64, 1>(0).read());
                        esx::lsc_store_2d<float, 8, 8>(Ob, surf_w, surf_h, pitch_v, my_r, cp * 16 + 8, o2.template select<64, 1>(64).read());
                    }
                    const float gl = es::slm_block_load<float, 16>(kd + PX_OFF + NP * 512)[15] * SC_K;
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const uint32_t kt = static_cast<uint32_t>(kt0 + k);
                        es::simd<XT, 256> bk = es::slm_block_load<XT, 256>(kd + kt * NP * TB);
                        es::simd<float, 128> cacc = dpas_acc<XT>(st[k] * gl, bk, vh);
                        if constexpr (SPLIT) {
                            es::simd<XT, 256> bkl = es::slm_block_load<XT, 256>(kd + (kt * NP + 1) * TB);
                            es::simd<float, 128> cx = dpas_acc<XT>(es::simd<float, 128>(0.0f), bk, vl);
                            cx = dpas_acc<XT>(cx, bkl, vh);
                            cacc += cx;
                        }
                        st[k] = cacc * (1.0f / SC_K);
                    }
                }
                if (c < n_chunks) {   // ---- start chunk c: partials over own k-tiles ----
                    const uint32_t wq = OFF_WQ + static_cast<uint32_t>(c & 1) * WQ_SLOT;
                    const uint32_t pv = OFF_PV + static_cast<uint32_t>(c & 1) * PV_SLOT;
                    av = 0.0f;
                    if (hh == 1) av = es::slm_block_load<float, 128>(OFF_U + static_cast<uint32_t>(c & 1) * U_SLOT + p * 512);
                    ao = 0.0f;
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const uint32_t kt = static_cast<uint32_t>(kt0 + k);
                        es::simd<XT, 128> ah, al;
                        split2<XT, SPLIT>(st[k], ah, al);
                        es::simd<XT, 256> bw = es::slm_block_load<XT, 256>(wq + kt * NP * TB);
                        es::simd<XT, 256> bq = es::slm_block_load<XT, 256>(wq + (8 + kt) * NP * TB);
                        if constexpr (SPLIT) {
                            av = dpas_acc<XT>(av, bw, al);
                            ao = dpas_acc<XT>(ao, bq, al);
                            es::simd<XT, 256> bwl = es::slm_block_load<XT, 256>(wq + (kt * NP + 1) * TB);
                            es::simd<XT, 256> bql = es::slm_block_load<XT, 256>(wq + ((8 + kt) * NP + 1) * TB);
                            av = dpas_acc<XT>(av, bwl, ah);
                            ao = dpas_acc<XT>(ao, bql, ah);
                        }
                        av = dpas_acc<XT>(av, bw, ah);
                        ao = dpas_acc<XT>(ao, bq, ah);
                    }
                    es::slm_block_store<float, 128>(pv + xi * 512, av);
                    if (hh == 1) es::slm_block_store<float, 128>(pv + NX * 512 + p * 512, ao);
                }
                es::barrier();
            }
            float* sout = state_out + static_cast<size_t>(h_v) * S * S;
            #pragma unroll
            for (int k = 0; k < 4; ++k)
                esx::lsc_store_2d<float, 16, 8>(sout, S * 4 - 1, S - 1, S * 4 - 1, (kt0 + k) * 16, my_r, st[k]);
        } else if (tid < NX + 16) {   // K-side builders
            const int j = tid - NX;
            build<0>(j, 0, r0, h_v, Kb, Qb, Vb, surf_w, surf_h, pitch_k, pitch_v);
            es::barrier();
            for (int c = 0; c <= n_chunks; ++c) {
                if (c + 2 < n_chunks) {   // chunk c+2 operands -> L1/L2
                    esx::lsc_prefetch_2d<float, 8, 16, 1, cc, cc>(Kb, surf_w, surf_h, pitch_k, j * 8, (c + 2) * 16);
                    if (j < 9)
                        esx::lsc_prefetch<uint32_t, 64, esx::lsc_data_size::default_size, cc, cc>(reinterpret_cast<const uint32_t*>(
                            scr + (static_cast<size_t>(c + 2) * H_v + h_v) * ITEM_BYTES + j * 256));
                }
                if (c + 1 < n_chunks) build<0>(j, c + 1, r0, h_v, Kb, Qb, Vb, surf_w, surf_h, pitch_k, pitch_v);
                es::barrier();
            }
        } else {   // Q/V-side builders
            const int j = tid - NX - 16;
            build<1>(j, 0, r0, h_v, Kb, Qb, Vb, surf_w, surf_h, pitch_k, pitch_v);
            es::barrier();
            for (int c = 0; c <= n_chunks; ++c) {
                if (c + 2 < n_chunks) {
                    esx::lsc_prefetch_2d<float, 8, 16, 1, cc, cc>(Qb, surf_w, surf_h, pitch_k, j * 8, (c + 2) * 16);
                    if (j < NPAIR) esx::lsc_prefetch_2d<float, 8, 16, 1, cc, cc>(Vb, surf_w, surf_h, pitch_v, r0 + j * 8, (c + 2) * 16);
                }
                if (c + 1 < n_chunks) build<1>(j, c + 1, r0, h_v, Kb, Qb, Vb, surf_w, surf_h, pitch_k, pitch_v);
                es::barrier();
            }
        }
    }
};

// Fused kernel (opt-in, B70_GDN_XMX_FUSED=1): chunk prep inside the recurrence work-group, no Kernel A and no global records.
// A work-group owns 8*NPAIR state rows of one v-head; 2*NPAIR XMX threads + 32 helper threads. Iteration c (c = -3 ..
// n_chunks; c = -4 .. -1 fill the prep pipeline), one barrier each:
//   XMX threads   finish chunk c-1 and start chunk c (as GdnXmxSeqKernel); hh = 1 threads also form U^T of chunk c
//                 by DPAS: V^T [8 v x 16 i] (power-of-two scaled per tile) x B_U [16 i x 16 t], B_U = SC_W beta_i T[t][i].
//   K helpers j   Kdec tile part and -W^T rows (k dims [8j, 8j+8)) of chunk c+1; P^T / gamma / B_U staging.
//   QV helpers j  Q'^T rows (k dims [8j, 8j+8)) of chunk c+1; row j of M and P of chunk c+3 (decays from segment sums
//                 of g); j < 4 also Gram rows of chunk c+4 (TF32x3 DPAS: rows [8rb, 8rb+8) of K K^T (j < 2) or Q K^T);
//                 j = 12 / 13 / 14 the record parts of chunk c+2: T = (I + M)^-1 and B_U / P^T tile / gamma, kde.
template <int NPAIR, int PREC>
struct GdnXmxFusedKernel {
    static_assert(NPAIR == 4 || NPAIR == 8 || NPAIR == 16, "NPAIR must be 4, 8 or 16");
    static constexpr int S    = 128;
    static constexpr int NX   = 2 * NPAIR;
    static constexpr int NT   = NX + 32;
    static constexpr int ROWS = 8 * NPAIR;
    static constexpr int WPH  = S / ROWS;
    using XT = GdnXmxElemT<PREC>;
    static constexpr bool SPLIT = gdn_xmx_split<PREC>();
    static constexpr int NP   = SPLIT ? 2 : 1;
    static constexpr int TB   = 512;
    // SLM layout
    static constexpr int BU_OFF  = 16 * NP * TB;            // -W^T tiles 0..7, Q'^T tiles 8..15, then B_U       [c & 1]
    static constexpr int WQ_SLOT = BU_OFF + NP * 512;
    static constexpr int PX_OFF  = 8 * NP * TB;             // Kdec tiles, then P^T tile parts + gamma[16]        [c % 3]
    static constexpr int KD_SLOT = PX_OFF + NP * 512 + 64;
    static constexpr int PV_SLOT = NX * 512 + NPAIR * 512;  // v partials of all XMX threads + o partials of hh=1 [c & 1]
    static constexpr int R_TT = 0, R_BU = 1024, R_PT = R_BU + NP * 512, R_GAM = R_PT + NP * 512, R_KDE = R_GAM + 64,
                         R_BV = R_KDE + 64;
    static constexpr int REC_SLOT = R_BV + 64;               // per-chunk record                                   [c & 1]
    static constexpr int GR_SLOT  = 2048;                    // K K^T rows, Q K^T rows (fp32 [16][16] each)        [c & 1]
    static constexpr int MP_M = 0, MP_P = 1024, MP_G = 2048, MP_B = 2112;
    static constexpr int MP_SLOT  = 2176;                    // M rows, P rows, g, beta of a chunk                 [c & 1]
    static constexpr int OFF_WQ  = 0;
    static constexpr int OFF_KD  = OFF_WQ + 2 * WQ_SLOT;
    static constexpr int OFF_PV  = OFF_KD + 3 * KD_SLOT;
    static constexpr int OFF_REC = OFF_PV + 2 * PV_SLOT;
    static constexpr int OFF_GR  = OFF_REC + 2 * REC_SLOT;
    static constexpr int OFF_MP  = OFF_GR + 2 * GR_SLOT;
    static constexpr int SLM_TOT = OFF_MP + 2 * MP_SLOT;
    static_assert(SLM_TOT <= 128 * 1024, "SLM budget");

    const float* Q;
    const float* K;
    const float* V;
    const float* g;
    const float* beta;
    const float* state_in;
    float* state_out;
    float* out;
    int M, H_k, H_v, hv_offset, hf_v_per_k;
    float q_scale;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }

    static ESIMD_INLINE uint32_t rec_slot(int x) { return OFF_REC + static_cast<uint32_t>(x & 1) * REC_SLOT; }
    static ESIMD_INLINE uint32_t mp_slot(int x) { return OFF_MP + static_cast<uint32_t>(x & 1) * MP_SLOT; }

    // K helper j: chunk c's Kdec tile part and -W^T rows for k dims [8j, 8j+8); P^T / gamma / B_U staging (j <= NP + 1).
    ESIMD_INLINE void build_k(int j, int c, const float* Kb, unsigned surf_w, unsigned surf_h, unsigned pitch_k) const
        SYCL_ESIMD_FUNCTION {
        namespace es = gdnx_detail::es;
        using namespace gdnx_detail;
        const uint32_t wq = OFF_WQ + static_cast<uint32_t>(c & 1) * WQ_SLOT;
        const uint32_t kd = OFF_KD + static_cast<uint32_t>(c % 3) * KD_SLOT;
        const uint32_t rs = rec_slot(c);
        const int kt = j >> 1;
        const uint32_t hb = static_cast<uint32_t>(j & 1);
        es::simd<float, 128> Kt = load_t8x16(Kb, surf_w, surf_h, pitch_k, j * 8, c * 16);
        es::simd<float, 16> gam = es::slm_block_load<float, 16>(rs + R_GAM);
        if (j < NP) {
            es::slm_block_store<uint32_t, 128>(kd + PX_OFF + j * 512, es::slm_block_load<uint32_t, 128>(rs + R_PT + j * 512));
        } else if (j == NP) {
            es::slm_block_store<float, 16>(kd + PX_OFF + NP * 512, gam);
        } else if (j == NP + 1) {
            #pragma unroll
            for (int part = 0; part < NP; ++part)
                es::slm_block_store<uint32_t, 128>(wq + BU_OFF + part * 512, es::slm_block_load<uint32_t, 128>(rs + R_BU + part * 512));
        }
        {   // Kdec tile [16 t x 16 k]: dword(t/2, k) = (Kd[2p][k], Kd[2p+1][k])
            es::simd<float, 16> kde = es::slm_block_load<float, 16>(rs + R_KDE) * SC_K;
            es::simd<float, 128> Kd;
            #pragma unroll
            for (int d = 0; d < 8; ++d) Kd.template select<16, 1>(d * 16) = Kt.template select<16, 1>(d * 16) * kde;
            es::simd<XT, 128> kh, kl;
            split2<XT, SPLIT>(Kd, kh, kl);
            #pragma unroll
            for (int part = 0; part < NP; ++part) {
                es::simd<XT, 128> kp = (part == 0) ? kh : kl;
                es::simd<uint32_t, 64> kw = kp.template bit_cast_view<uint32_t>().read();
                es::simd<uint32_t, 64> kx;   // kx[pr][k'] = kw[k'][pr]
                #pragma unroll
                for (int pr = 0; pr < 8; ++pr) kx.template select<8, 1>(pr * 8) = kw.template select<8, 8>(pr);
                #pragma unroll
                for (int pr = 0; pr < 8; ++pr)
                    es::slm_block_store<uint32_t, 8>(kd + (kt * NP + part) * TB + pr * 64 + hb * 32,
                                                     kx.template select<8, 1>(pr * 8).read());
            }
        }
        {   // -W^T rows: Wt[d][t] = -sum_i SC_W beta_i gamma_i K[i][d] T[t][i]
            es::simd<float, 256> Tt;
            Tt.template select<128, 1>(0)   = es::slm_block_load<float, 128>(rs + R_TT);
            Tt.template select<128, 1>(128) = es::slm_block_load<float, 128>(rs + R_TT + 512);
            es::simd<float, 16> cw = es::slm_block_load<float, 16>(rs + R_BV) * gam * SC_W;
            #pragma unroll
            for (int d = 0; d < 8; ++d) Kt.template select<16, 1>(d * 16) = Kt.template select<16, 1>(d * 16) * cw;
            es::simd<float, 128> Wt = 0.0f;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                es::simd<float, 16> tr = Tt.template select<16, 1>(i * 16);
                #pragma unroll
                for (int d = 0; d < 8; ++d) Wt.template select<16, 1>(d * 16) -= float(Kt[d * 16 + i]) * tr;
            }
            es::simd<XT, 128> wh, wl;
            split2<XT, SPLIT>(Wt, wh, wl);
            es::slm_block_store<XT, 128>(wq + (kt * NP) * TB + hb * 256, pack_rows_vnni<XT, 8>(wh));
            if constexpr (SPLIT)
                es::slm_block_store<XT, 128>(wq + (kt * NP + 1) * TB + hb * 256, pack_rows_vnni<XT, 8>(wl));
        }
    }

    // QV helper j: chunk c's Q'^T rows for k dims [8j, 8j+8).
    ESIMD_INLINE void build_q(int j, int c, const float* Qb, unsigned surf_w, unsigned surf_h, unsigned pitch_k) const
        SYCL_ESIMD_FUNCTION {
        namespace es = gdnx_detail::es;
        using namespace gdnx_detail;
        const uint32_t wq = OFF_WQ + static_cast<uint32_t>(c & 1) * WQ_SLOT;
        const int kt = j >> 1;
        const uint32_t hb = static_cast<uint32_t>(j & 1);
        es::simd<float, 128> Qt = load_t8x16(Qb, surf_w, surf_h, pitch_k, j * 8, c * 16);
        es::simd<float, 16> qg = es::slm_block_load<float, 16>(rec_slot(c) + R_GAM) * (q_scale * SC_O);
        #pragma unroll
        for (int d = 0; d < 8; ++d) Qt.template select<16, 1>(d * 16) = Qt.template select<16, 1>(d * 16) * qg;
        es::simd<XT, 128> qh, ql;
        split2<XT, SPLIT>(Qt, qh, ql);
        es::slm_block_store<XT, 128>(wq + ((8 + kt) * NP) * TB + hb * 256, pack_rows_vnni<XT, 8>(qh));
        if constexpr (SPLIT)
            es::slm_block_store<XT, 128>(wq + ((8 + kt) * NP + 1) * TB + hb * 256, pack_rows_vnni<XT, 8>(ql));
    }

    // Gram rows [8rb, 8rb+8) of chunk x: A K^T with A = K (which = 0) or Q (which = 1), TF32x3 DPAS over 16 k-steps.
    ESIMD_INLINE void gram(int rb, int which, int x, const float* Kb, const float* Qb, unsigned surf_w, unsigned surf_h,
                           unsigned pitch_k) const SYCL_ESIMD_FUNCTION {
        namespace es  = gdnx_detail::es;
        namespace esx = gdnx_detail::esx;
        using namespace gdnx_detail;
        const float* Ab = which ? Qb : Kb;
        es::simd<float, 128> acc0 = 0.0f, acc1 = 0.0f, accx0 = 0.0f, accx1 = 0.0f;
        #pragma unroll 2
        for (int k2 = 0; k2 < 16; k2 += 2) {
            #pragma unroll
            for (int u = 0; u < 2; ++u) {
                const int ks = k2 + u;
                es::simd<float, 128> bt = load_t8x16(Kb, surf_w, surf_h, pitch_k, ks * 8, x * 16);              // K^T [8 k][16 i]
                es::simd<float, 64> at = esx::lsc_load_2d<float, 8, 8>(Ab, surf_w, surf_h, pitch_k, ks * 8, x * 16 + rb * 8);  // [8 t][8 k]
                es::simd<float, 128> bh, bl;
                es::simd<float, 64> ah, al;
                split_tf32(bt, bh, bl);
                split_tf32(at, ah, al);
                if (u == 0) {
                    accx0 = dpas_tf32(accx0, bl, ah);
                    accx0 = dpas_tf32(accx0, bh, al);
                    acc0  = dpas_tf32(acc0, bh, ah);
                } else {
                    accx1 = dpas_tf32(accx1, bl, ah);
                    accx1 = dpas_tf32(accx1, bh, al);
                    acc1  = dpas_tf32(acc1, bh, ah);
                }
            }
        }
        es::slm_block_store<float, 128>(OFF_GR + static_cast<uint32_t>(x & 1) * GR_SLOT + which * 1024 + rb * 512,
                                        (acc0 + acc1) + (accx0 + accx1));
    }

    // g, beta of chunk x (padded tokens -> 0)
    ESIMD_INLINE void load_gb(int x, int h_v, gdnx_detail::es_simd_f16& gn, gdnx_detail::es_simd_f16& bn) const
        SYCL_ESIMD_FUNCTION {
        namespace es = gdnx_detail::es;
        const int L = (M - x * 16 < 16) ? (M - x * 16) : 16;
        const es::simd<int, 16> iota(0, 1);
        const es::simd_mask<16> valid = iota < L;
        const es::simd<uint32_t, 16> off =
            (es::simd<uint32_t, 16>(static_cast<uint32_t>(x * 16)) + es::simd<uint32_t, 16>(0, 1)) *
                static_cast<uint32_t>(H_v * 4) + static_cast<uint32_t>(h_v * 4);
        gn = es::gather<float, 16>(g, off, valid);
        bn = es::gather<float, 16>(beta, off, valid);
        gn.merge(es::simd<float, 16>(0.0f), !valid);
        bn.merge(es::simd<float, 16>(0.0f), !valid);
    }

    // Row t of M (strictly lower) and P (lower incl. diagonal, x SC_O * q_scale) of chunk x; decay = exp(sum_{i<j<=t} g_j).
    ESIMD_INLINE void mp_row(int t, int x, gdnx_detail::es_simd_f16 gv, gdnx_detail::es_simd_f16 bv) const SYCL_ESIMD_FUNCTION {
        namespace es = gdnx_detail::es;
        using namespace gdnx_detail;
        const uint32_t gr = OFF_GR + static_cast<uint32_t>(x & 1) * GR_SLOT;
        const uint32_t mp = mp_slot(x);
        const es::simd<int, 16> iota(0, 1);
        es::simd<float, 16> h = gv;
        h.merge(es::simd<float, 16>(0.0f), iota > t);
        es::simd<float, 16> dec = exp_nonpos<16>(suffix_excl16(h));
        es::simd<float, 16> mrow = es::slm_block_load<float, 16>(gr + t * 64) * dec * float(bv[t]);
        mrow.merge(es::simd<float, 16>(0.0f), iota >= t);
        es::simd<float, 16> prow = es::slm_block_load<float, 16>(gr + 1024 + t * 64) * dec * (q_scale * SC_O);
        prow.merge(es::simd<float, 16>(0.0f), iota > t);
        es::slm_block_store<float, 16>(mp + MP_M + t * 64, mrow);
        es::slm_block_store<float, 16>(mp + MP_P + t * 64, prow);
        if (t == 0) {
            es::slm_block_store<float, 16>(mp + MP_G, gv);
            es::slm_block_store<float, 16>(mp + MP_B, bv);
        }
    }

    // T = (I + M)^-1 of chunk x by forward substitution -> T^T and the B_U tile of its record.
    ESIMD_INLINE void t_solve(int x) const SYCL_ESIMD_FUNCTION {
        namespace es = gdnx_detail::es;
        using namespace gdnx_detail;
        const uint32_t mp = mp_slot(x);
        const uint32_t rs = rec_slot(x);
        const es::simd<int, 16> iota(0, 1);
        es::simd<float, 256> Mm;
        Mm.template select<128, 1>(0)   = es::slm_block_load<float, 128>(mp + MP_M);
        Mm.template select<128, 1>(128) = es::slm_block_load<float, 128>(mp + MP_M + 512);
        es::simd<float, 16> bv = es::slm_block_load<float, 16>(mp + MP_B);
        es::simd<float, 256> T;
        #pragma unroll
        for (int t = 0; t < 16; ++t) {
            es::simd<float, 16> row = 0.0f;
            row.merge(es::simd<float, 16>(1.0f), iota == t);
            #pragma unroll
            for (int i = 0; i < t; ++i) row -= float(Mm[t * 16 + i]) * T.template select<16, 1>(i * 16);
            T.template select<16, 1>(t * 16) = row;
        }
        es::simd<float, 256> Tt;
        #pragma unroll
        for (int i = 0; i < 16; ++i) Tt.template select<16, 1>(i * 16) = T.template select<16, 16>(i);
        es::slm_block_store<float, 128>(rs + R_TT, Tt.template select<128, 1>(0).read());
        es::slm_block_store<float, 128>(rs + R_TT + 512, Tt.template select<128, 1>(128).read());
        es::simd<float, 256> Bu;   // B_U [16 i x 16 t] VNNI: SC_W beta_i T[t][i]
        #pragma unroll
        for (int i = 0; i < 16; ++i) Bu.template select<16, 1>(i * 16) = Tt.template select<16, 1>(i * 16) * (float(bv[i]) * SC_W);
        es::simd<XT, 256> uh, ul;
        split2<XT, SPLIT>(Bu, uh, ul);
        es::slm_block_store<XT, 256>(rs + R_BU, pack_rows_vnni<XT, 16>(uh));
        if constexpr (SPLIT) es::slm_block_store<XT, 256>(rs + R_BU + 512, pack_rows_vnni<XT, 16>(ul));
    }

    // P^T [16 i x 16 t] VNNI tile of chunk x's record.
    ESIMD_INLINE void p_pack(int x) const SYCL_ESIMD_FUNCTION {
        namespace es = gdnx_detail::es;
        using namespace gdnx_detail;
        const uint32_t mp = mp_slot(x);
        const uint32_t rs = rec_slot(x);
        es::simd<float, 256> Pm;
        Pm.template select<128, 1>(0)   = es::slm_block_load<float, 128>(mp + MP_P);
        Pm.template select<128, 1>(128) = es::slm_block_load<float, 128>(mp + MP_P + 512);
        es::simd<float, 256> Pt;
        #pragma unroll
        for (int i = 0; i < 16; ++i) Pt.template select<16, 1>(i * 16) = Pm.template select<16, 16>(i);
        es::simd<XT, 256> ph, pl;
        split2<XT, SPLIT>(Pt, ph, pl);
        es::slm_block_store<XT, 256>(rs + R_PT, pack_rows_vnni<XT, 16>(ph));
        if constexpr (SPLIT) es::slm_block_store<XT, 256>(rs + R_PT + 512, pack_rows_vnni<XT, 16>(pl));
    }

    // gamma_t = exp(G_t), kde_t = exp(G_15 - G_t), beta of chunk x's record.
    ESIMD_INLINE void vecs(int x) const SYCL_ESIMD_FUNCTION {
        namespace es = gdnx_detail::es;
        using namespace gdnx_detail;
        const uint32_t mp = mp_slot(x);
        const uint32_t rs = rec_slot(x);
        es::simd<float, 16> gv = es::slm_block_load<float, 16>(mp + MP_G);
        es::slm_block_store<float, 16>(rs + R_GAM, exp_nonpos<16>(prefix_incl16(gv)));
        es::slm_block_store<float, 16>(rs + R_KDE, exp_nonpos<16>(suffix_excl16(gv)));
        es::slm_block_store<float, 16>(rs + R_BV, es::slm_block_load<float, 16>(mp + MP_B));
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        namespace es  = gdnx_detail::es;
        namespace esx = gdnx_detail::esx;
        using namespace gdnx_detail;
        es::slm_init<SLM_TOT>();

        const int tid = static_cast<int>(it.get_local_id(0));
        const int wg  = static_cast<int>(it.get_group(0));
        const int h_v = wg / WPH;
        const int r0  = (wg % WPH) * ROWS;
        const int h_k = (hf_v_per_k > 0) ? (((hv_offset + h_v) / hf_v_per_k) % H_k) : ((hv_offset + h_v) % H_k);
        const float* Kb = K + static_cast<size_t>(h_k) * S;
        const float* Qb = Q + static_cast<size_t>(h_k) * S;
        const float* Vb = V + static_cast<size_t>(h_v) * S;
        float* Ob = out + static_cast<size_t>(h_v) * S;
        const unsigned surf_w  = S * 4 - 1;
        const unsigned surf_h  = static_cast<unsigned>(M) - 1u;
        const unsigned pitch_k = static_cast<unsigned>(H_k) * S * 4 - 1;
        const unsigned pitch_v = static_cast<unsigned>(H_v) * S * 4 - 1;
        constexpr auto cc = esx::cache_hint::cached;
        const int n_chunks = (M + 15) / 16;
        constexpr int C0 = -4;   // first iteration: Gram rows of chunk 0

        if (tid < NX) {
            const int p    = tid % NPAIR;
            const int hh   = tid / NPAIR;
            const int pt   = hh ? (tid - NPAIR) : (tid + NPAIR);
            const int my_r = r0 + p * 8;
            const int kt0  = hh * 4;
            const float* sin = state_in + static_cast<size_t>(h_v) * S * S;
            es::simd<float, 128> st[4];
            #pragma unroll
            for (int k = 0; k < 4; ++k)
                st[k] = esx::lsc_load_2d<float, 16, 8>(sin, S * 4 - 1, S - 1, S * 4 - 1, (kt0 + k) * 16, my_r);
            es::simd<float, 128> av, ao;   // own partials of the previous chunk (live across the barrier)
            for (int c = C0; c <= n_chunks; ++c) {
                if (c > 0) {   // ---- finish chunk c-1 ----
                    const int cp = c - 1;
                    const uint32_t pv = OFF_PV + static_cast<uint32_t>(cp & 1) * PV_SLOT;
                    const uint32_t kd = OFF_KD + static_cast<uint32_t>(cp % 3) * KD_SLOT;
                    es::simd<float, 128> vn = (av + es::slm_block_load<float, 128>(pv + pt * 512)) * (1.0f / SC_W);
                    es::simd<XT, 128> vh, vl;
                    split2<XT, SPLIT>(vn, vh, vl);
                    if (hh == 0) {
                        es::simd<float, 128> ot = ao + es::slm_block_load<float, 128>(pv + NX * 512 + p * 512);
                        es::simd<XT, 256> bph = es::slm_block_load<XT, 256>(kd + PX_OFF);
                        ot = dpas_acc<XT>(ot, bph, vh);
                        if constexpr (SPLIT) {
                            es::simd<XT, 256> bpl = es::slm_block_load<XT, 256>(kd + PX_OFF + 512);
                            es::simd<float, 128> ox = dpas_acc<XT>(es::simd<float, 128>(0.0f), bph, vl);
                            ox = dpas_acc<XT>(ox, bpl, vh);
                            ot += ox;
                        }
                        es::simd<float, 128> o2;
                        #pragma unroll
                        for (int t = 0; t < 16; ++t) o2.template select<8, 1>(t * 8) = ot.template select<8, 16>(t);
                        o2 *= (1.0f / SC_O);
                        esx::lsc_store_2d<float, 8, 8>(Ob, surf_w, surf_h, pitch_v, my_r, cp * 16, o2.template select<64, 1>(0).read());
                        esx::lsc_store_2d<float, 8, 8>(Ob, surf_w, surf_h, pitch_v, my_r, cp * 16 + 8, o2.template select<64, 1>(64).read());
                    }
                    const float gl = es::slm_block_load<float, 16>(kd + PX_OFF + NP * 512)[15] * SC_K;
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const uint32_t kt = static_cast<uint32_t>(kt0 + k);
                        es::simd<XT, 256> bk = es::slm_block_load<XT, 256>(kd + kt * NP * TB);
                        es::simd<float, 128> cacc = dpas_acc<XT>(st[k] * gl, bk, vh);
                        if constexpr (SPLIT) {
                            es::simd<XT, 256> bkl = es::slm_block_load<XT, 256>(kd + (kt * NP + 1) * TB);
                            es::simd<float, 128> cx = dpas_acc<XT>(es::simd<float, 128>(0.0f), bk, vl);
                            cx = dpas_acc<XT>(cx, bkl, vh);
                            cacc += cx;
                        }
                        st[k] = cacc * (1.0f / SC_K);
                    }
                }
                if (c >= 0 && c < n_chunks) {   // ---- start chunk c: partials over own k-tiles ----
                    const uint32_t wq = OFF_WQ + static_cast<uint32_t>(c & 1) * WQ_SLOT;
                    const uint32_t pv = OFF_PV + static_cast<uint32_t>(c & 1) * PV_SLOT;
                    av = 0.0f;
                    if (hh == 1) {   // U^T rows (x SC_W) = V^T [8 v x 16 i] * B_U, V^T scaled by a power of two per tile
                        es::simd<float, 128> Vt = load_t8x16(Vb, surf_w, surf_h, pitch_v, my_r, c * 16);
                        es::simd<float, 1> vmax = es::hmax<float>(es::abs(Vt));
                        const uint32_t e = (vmax.template bit_cast_view<uint32_t>().read()[0] >> 23) & 0xFFu;
                        es::simd<uint32_t, 1> scb = (258u - e) << 23;
                        const float sc = (e >= 8u) ? scb.template bit_cast_view<float>().read()[0] : 1.0f;
                        es::simd<XT, 128> uh, ul;
                        split2<XT, SPLIT>(es::simd<float, 128>(Vt * sc), uh, ul);
                        const uint32_t bu = OFF_WQ + static_cast<uint32_t>(c & 1) * WQ_SLOT + BU_OFF;
                        es::simd<XT, 256> buh = es::slm_block_load<XT, 256>(bu);
                        av = dpas_acc<XT>(av, buh, uh);
                        if constexpr (SPLIT) {
                            es::simd<XT, 256> bul = es::slm_block_load<XT, 256>(bu + 512);
                            es::simd<float, 128> ux = dpas_acc<XT>(es::simd<float, 128>(0.0f), bul, uh);
                            ux = dpas_acc<XT>(ux, buh, ul);
                            av += ux;
                        }
                        av *= (1.0f / sc);
                    }
                    ao = 0.0f;
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const uint32_t kt = static_cast<uint32_t>(kt0 + k);
                        es::simd<XT, 128> ah, al;
                        split2<XT, SPLIT>(st[k], ah, al);
                        es::simd<XT, 256> bw = es::slm_block_load<XT, 256>(wq + kt * NP * TB);
                        es::simd<XT, 256> bq = es::slm_block_load<XT, 256>(wq + (8 + kt) * NP * TB);
                        if constexpr (SPLIT) {
                            av = dpas_acc<XT>(av, bw, al);
                            ao = dpas_acc<XT>(ao, bq, al);
                            es::simd<XT, 256> bwl = es::slm_block_load<XT, 256>(wq + (kt * NP + 1) * TB);
                            es::simd<XT, 256> bql = es::slm_block_load<XT, 256>(wq + ((8 + kt) * NP + 1) * TB);
                            av = dpas_acc<XT>(av, bwl, ah);
                            ao = dpas_acc<XT>(ao, bql, ah);
                        }
                        av = dpas_acc<XT>(av, bw, ah);
                        ao = dpas_acc<XT>(ao, bq, ah);
                    }
                    es::slm_block_store<float, 128>(pv + tid * 512, av);
                    if (hh == 1) es::slm_block_store<float, 128>(pv + NX * 512 + p * 512, ao);
                }
                es::barrier();
            }
            float* sout = state_out + static_cast<size_t>(h_v) * S * S;
            #pragma unroll
            for (int k = 0; k < 4; ++k)
                esx::lsc_store_2d<float, 16, 8>(sout, S * 4 - 1, S - 1, S * 4 - 1, (kt0 + k) * 16, my_r, st[k]);
        } else if (tid < NX + 16) {   // K helpers
            const int j = tid - NX;
            for (int c = C0; c <= n_chunks; ++c) {
                if (c + 5 >= 0 && c + 5 < n_chunks)   // K rows of chunk c+5 -> L1/L2 (Gram at c+1, Kdec / W at c+4)
                    esx::lsc_prefetch_2d<float, 8, 16, 1, cc, cc>(Kb, surf_w, surf_h, pitch_k, j * 8, (c + 5) * 16);
                if (c + 1 >= 0 && c + 1 < n_chunks) build_k(j, c + 1, Kb, surf_w, surf_h, pitch_k);
                es::barrier();
            }
        } else {   // QV helpers: Q'^T rows; + Gram rows (j < 4), M / P row j, record parts (j = 12, 13, 14)
            const int j = tid - NX - 16;
            gdnx_detail::es_simd_f16 gnext, bnext;
            load_gb(0, h_v, gnext, bnext);
            for (int c = C0; c <= n_chunks; ++c) {
                if (c + 5 >= 0 && c + 5 < n_chunks)
                    esx::lsc_prefetch_2d<float, 8, 16, 1, cc, cc>(Qb, surf_w, surf_h, pitch_k, j * 8, (c + 5) * 16);
                if (j < NPAIR && c + 2 >= 0 && c + 2 < n_chunks)   // V rows of chunk c+2 (U at c+2)
                    esx::lsc_prefetch_2d<float, 8, 16, 1, cc, cc>(Vb, surf_w, surf_h, pitch_v, r0 + j * 8, (c + 2) * 16);
                if (j < 4 && c + 4 >= 0 && c + 4 < n_chunks) gram(j & 1, j >> 1, c + 4, Kb, Qb, surf_w, surf_h, pitch_k);
                if (c + 3 >= 0 && c + 3 < n_chunks) {
                    gdnx_detail::es_simd_f16 gv = gnext, bv = bnext;
                    if (c + 4 < n_chunks) load_gb(c + 4, h_v, gnext, bnext);
                    mp_row(j, c + 3, gv, bv);
                }
                if (c + 2 >= 0 && c + 2 < n_chunks) {
                    if (j == 12) t_solve(c + 2);
                    else if (j == 13) p_pack(c + 2);
                    else if (j == 14) vecs(c + 2);
                }
                if (c + 1 >= 0 && c + 1 < n_chunks) build_q(j, c + 1, Qb, surf_w, surf_h, pitch_k);
                es::barrier();
            }
        }
    }
};

// Scratch for the Kernel A -> Kernel B records. One owner per in-order submission stream (the pattern of
// GqaSplitKWorkspace). It grows on demand and only a growth waits, so a warm workspace adds no synchronization.
struct GdnXmxWorkspace {
    GdnXmxWorkspace() = default;
    GdnXmxWorkspace(const GdnXmxWorkspace&) = delete;
    GdnXmxWorkspace& operator=(const GdnXmxWorkspace&) = delete;
    GdnXmxWorkspace(GdnXmxWorkspace&& other) noexcept
        : bound_q_(std::move(other.bound_q_)), ptr_(std::exchange(other.ptr_, nullptr)),
          cap_bytes_(std::exchange(other.cap_bytes_, 0)) {
        other.bound_q_.reset();
    }
    GdnXmxWorkspace& operator=(GdnXmxWorkspace&& other) noexcept {
        if (this != &other) {
            release();
            bound_q_ = std::move(other.bound_q_);
            ptr_ = std::exchange(other.ptr_, nullptr);
            cap_bytes_ = std::exchange(other.cap_bytes_, 0);
            other.bound_q_.reset();
        }
        return *this;
    }
    ~GdnXmxWorkspace() { release(); }

    uint8_t* reserve(sycl::queue& q, size_t bytes) {
        if (!q.is_in_order()) throw std::logic_error("GdnXmxWorkspace requires an in-order queue");
        if (!bound_q_) bound_q_.emplace(q);
        if (q != *bound_q_) throw std::logic_error("GdnXmxWorkspace used with a different queue");
        if (bytes <= cap_bytes_) return ptr_;
        if (ptr_) {
            bound_q_->wait_and_throw();
            sycl::free(ptr_, bound_q_->get_context());
            ptr_ = nullptr;
            cap_bytes_ = 0;
        }
        ptr_ = sycl::malloc_device<uint8_t>(bytes, q);
        if (!ptr_) throw std::runtime_error("GDN XMX workspace allocation failed");
        cap_bytes_ = bytes;
        return ptr_;
    }
    uint8_t* ensure(sycl::queue& q, size_t bytes) { return reserve(q, bytes); }
    void release() noexcept {
        if (ptr_) {
            bool drained = false;
            try { bound_q_->wait(); drained = true; } catch (...) {}
            if (drained) {
                try { sycl::free(ptr_, bound_q_->get_context()); } catch (...) {}
            }
            ptr_ = nullptr;
            cap_bytes_ = 0;
        }
        bound_q_.reset();
    }
    uint8_t* data() const noexcept { return ptr_; }
    size_t capacity_bytes() const noexcept { return cap_bytes_; }

private:
    std::optional<sycl::queue> bound_q_;
    uint8_t* ptr_ = nullptr;
    size_t cap_bytes_ = 0;
};

// Work-group shape: keep >= 32 work-groups (one per B70 Xe-core) where possible.
inline int gdn_xmx_default_npair(int H_v) {
    if (H_v >= 32) return 16;
    if (H_v >= 16) return 8;
    return 4;
}

// Always launches (no env gate) on an in-order queue, with scratch from ws. Tokens are processed in segments of seg_tokens (multiple of 16) so the scratch stays
// bounded (seg/16 * H_v * 2304 B; 18.9 MB at seg = 4096, H_v = 32). Returns the last event.
inline sycl::event launch_gdn_xmx_prefill_128(
    sycl::queue& q,
    const float* Q, const float* K, const float* V,
    const float* g, const float* beta,
    const float* state_in, float* state_out, float* out,
    int M, int H_k, int H_v, int hv_offset, int hf_v_per_k, GdnXmxWorkspace& ws,
    int npair = 0, int prec = GDN_XMX_F16X3, int seg_tokens = 4096, bool fused = false
) {
    if (npair == 0) npair = gdn_xmx_default_npair(H_v);
    seg_tokens = std::max(16, (seg_tokens / 16) * 16);
    const float q_scale = 1.0f / std::sqrt(128.0f);
    const int seg = std::min(seg_tokens, ((M + 15) / 16) * 16);
#ifdef B70_GDN_XMX_ALL_VARIANTS
    const bool use_fused = fused;
#else
    (void)fused;
    const bool use_fused = false;
#endif
    uint8_t* scr = nullptr;
    if (!use_fused) scr = ws.reserve(q, static_cast<size_t>(seg / 16) * H_v * gdnx_detail::ITEM_BYTES);
    sycl::event ev;
    for (int m0 = 0; m0 < M; m0 += seg) {
        const int Ms = std::min(seg, M - m0);
        const size_t qk_off = static_cast<size_t>(m0) * H_k * 128;
        const size_t v_off  = static_cast<size_t>(m0) * H_v * 128;
        const size_t gb_off = static_cast<size_t>(m0) * H_v;
        const float* sin = (m0 == 0) ? state_in : state_out;
        auto go = [&](auto np_c, auto prec_c) {
            constexpr int NPAIR = decltype(np_c)::value;
            constexpr int PREC  = decltype(prec_c)::value;
#ifdef B70_GDN_XMX_ALL_VARIANTS
            if (use_fused) {
                using KF = GdnXmxFusedKernel<NPAIR, PREC>;
                return prof_emit(q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(H_v) * KF::WPH * KF::NT, KF::NT),
                    KF{Q + qk_off, K + qk_off, V + v_off, g + gb_off, beta + gb_off, sin, state_out, out + v_off,
                       Ms, H_k, H_v, hv_offset, hf_v_per_k, q_scale}));
            }
#endif
            using KA = GdnXmxChunkPrepKernel<PREC>;
            using KB = GdnXmxSeqKernel<NPAIR, PREC>;
            const int n_items = ((Ms + 15) / 16) * H_v;
            constexpr int WGA = 16;
            const size_t ga = static_cast<size_t>((n_items + WGA - 1) / WGA) * WGA;
            sycl::event ea = prof_emit(q.parallel_for(sycl::nd_range<1>(ga, WGA),
                KA{Q + qk_off, K + qk_off, g + gb_off, beta + gb_off, scr, Ms, H_k, H_v, hv_offset, hf_v_per_k, n_items, q_scale}));
            if (q.is_in_order()) {
                // Safe on discard_events in-order queues (calling h.depends_on(ea) on a discarded event throws!).
                return prof_emit(q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(H_v) * KB::WPH * KB::NT, KB::NT),
                    KB{Q + qk_off, K + qk_off, V + v_off, scr, sin, state_out, out + v_off, Ms, H_k, H_v, hv_offset, hf_v_per_k, q_scale}));
            }
            return prof_emit(q.submit([&](sycl::handler& h) {
                h.depends_on(ea);
                h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(H_v) * KB::WPH * KB::NT, KB::NT),
                    KB{Q + qk_off, K + qk_off, V + v_off, scr, sin, state_out, out + v_off, Ms, H_k, H_v, hv_offset, hf_v_per_k, q_scale});
            }));
        };
        auto by_prec = [&](auto ns_c) {
#ifdef B70_GDN_XMX_ALL_VARIANTS
            switch (prec) {
                case GDN_XMX_F16:    return go(ns_c, std::integral_constant<int, GDN_XMX_F16>{});
                case GDN_XMX_BF16:   return go(ns_c, std::integral_constant<int, GDN_XMX_BF16>{});
                case GDN_XMX_BF16X3: return go(ns_c, std::integral_constant<int, GDN_XMX_BF16X3>{});
                default:             return go(ns_c, std::integral_constant<int, GDN_XMX_F16X3>{});
            }
#else
            (void)prec;
            return go(ns_c, std::integral_constant<int, GDN_XMX_F16X3>{});
#endif
        };
        if (npair == 16)     ev = by_prec(std::integral_constant<int, 16>{});
        else if (npair == 8) ev = by_prec(std::integral_constant<int, 8>{});
        else                 ev = by_prec(std::integral_constant<int, 4>{});
    }
    return ev;
}

// Drop-in for launch_gdn_chunkwise_prefill_128 (in-place ssm_state) or the final-only form (final_dst != nullptr:
// read ssm_state, write S_M to final_dst only). Returns false (nothing launched) when ws is null, B70_GDN_XMX=0, M is below
// B70_GDN_XMX_MIN_M (default 64), or a pointer is not 64-byte aligned (2D LSC surfaces).
// B70_GDN_XMX_PREC: 0 fp16, 1 fp16 hi/lo split (default), 2 bf16, 3 bf16 hi/lo split.
// B70_GDN_XMX_NPAIR: XMX thread pairs per work-group (8 state rows each), 0 auto | 4 | 8 | 16.  B70_GDN_XMX_SEG: tokens per segment (default 4096).
// B70_GDN_XMX_FUSED=1: one-kernel path (GdnXmxFusedKernel) instead of prep kernel + sequential kernel. Off by default:
// it is slower at P2048 (15.0 vs 13.0 ms, H_v = 32, 30 layers) and an ablation build of it (Gram call removed) hung
// card 5 deterministically on 2026-12-06 in the Q/V helper threads; extra stores in the same loop made the hang vanish,
// so it is a code-generation / hardware hazard, not a logic error. Every shipped instantiation ran clean in all tests.
inline bool try_launch_gdn_xmx_prefill_128(
    sycl::queue& q,
    const float* Q, const float* K, const float* V,
    const float* g, const float* beta,
    float* ssm_state, float* out,
    int M, int H_k, int H_v, int hv_offset = 0,
    int hf_v_per_k = 0,
    float* final_dst = nullptr,
    GdnXmxWorkspace* ws = nullptr,
    const GdnXmxPlan& plan = {}
) {
    static_assert(GdnXmxPlan{}.prec == GDN_XMX_F16X3);
    if (!plan.enabled || !ws || !q.is_in_order()) return false;
    if (M < plan.min_m || M < 1 || M > (1 << 24) || H_k <= 0 || H_v <= 0 || H_k > 32768 || H_v > 32768) return false;
    if (hv_offset < 0 || hf_v_per_k < 0) return false;
    if (static_cast<uint64_t>(M) * static_cast<uint64_t>(H_v) > (1ull << 29)) return false;
    if (static_cast<int64_t>(hv_offset) + static_cast<int64_t>(H_v) > std::numeric_limits<int>::max()) return false;
    if (!Q || !K || !V || !g || !beta || !ssm_state || !out) return false;
    auto a64 = [](const void* p) { return (reinterpret_cast<uintptr_t>(p) & 63u) == 0u; };
    if (!a64(Q) || !a64(K) || !a64(V) || !a64(ssm_state) || !a64(out)) return false;
    if (final_dst && !a64(final_dst)) return false;
    const int npair = (plan.npair == 4 || plan.npair == 8 || plan.npair == 16) ? plan.npair : 0;
    launch_gdn_xmx_prefill_128(q, Q, K, V, g, beta, ssm_state, final_dst ? final_dst : ssm_state, out,
                               M, H_k, H_v, hv_offset, hf_v_per_k, *ws, npair, plan.prec, plan.seg_tokens, plan.fused);
    return true;
}

// launch_conv1d_silu_split() and launch_head_l2_norm() of Q and K (xe2_ops.hpp) in one launch for S = 128, bit for bit: the
// same FP32 expressions, and the norm reduces over the same 16-lane sub-group, k = 0..7 in order. V heads get no norm.
// One work-group per head (H_k Q heads, H_k K heads, hv_local V heads) with 16 threads, each on its own block of rows.
// The convolution only looks back three rows of qkv_in, so the rows are independent. Thread 0 owns rows 0..2, the only ones
// that read conv_state, and it writes the new state after its rows: no other thread touches the state, so no barrier is needed.
// Every row reads its four inputs and the four weights again (L1). Arrays that held the weights, the history and the row for all
// k cost 1 KiB of private memory per thread.
struct GdnConvSiluL2Norm128Kernel {
    static constexpr int SG = 16, S = 128, NK = S / SG, THREADS = 16;

    const float* qkv_in;   // [M][conv_dim]
    const float* conv_w;   // [conv_dim][4]
    float* conv_state;     // [conv_dim][3]
    float* q_out;          // [M][qk_dim]
    float* k_out;          // [M][qk_dim]
    float* v_out;          // [M][v_dim]
    int M, H_k, qk_dim, v_dim, conv_dim;
    int rows;              // per thread, at least 3
    float eps;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>,
                                                           sycl::ext::oneapi::experimental::sub_group_size<16>};
    }

    void operator()(sycl::nd_item<1> it) const {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
        const auto sg = it.get_sub_group();
        const int tid = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int m_begin = tid * rows;
        if (m_begin >= M) return;
        const int m_end = (M - m_begin < rows) ? M : m_begin + rows;

        const int h = static_cast<int>(it.get_group(0));
        const int c = h * S + lane;
        const bool norm = h < 2 * H_k;   // uniform in the work-group
        const int width = norm ? qk_dim : v_dim;
        float* const out = h < H_k ? q_out + c : (norm ? k_out + (c - qk_dim) : v_out + (c - 2 * qk_dim));

        int m = m_begin;
        for (; m < 3 && m < m_end; ++m) emit_row<true>(sg, m, c, norm, out + static_cast<size_t>(m) * width);   // thread 0
        for (; m < m_end; ++m) emit_row<false>(sg, m, c, norm, out + static_cast<size_t>(m) * width);

        if (tid == 0) {   // the last three inputs, after rows 0..2 have read the old state; part of it stays while M < 3
            const float* const tail = qkv_in + static_cast<size_t>(M - 1) * conv_dim + c;
            #pragma unroll
            for (int k = 0; k < NK; ++k) {
                const float* const x = tail + k * SG;
                float* const st = conv_state + static_cast<size_t>(c + k * SG) * 3;
                const float n0 = M >= 3 ? *(x - 2 * static_cast<ptrdiff_t>(conv_dim)) : st[M];
                const float n1 = M >= 2 ? *(x - static_cast<ptrdiff_t>(conv_dim)) : st[2];
                const float n2 = *x;
                st[0] = n0; st[1] = n1; st[2] = n2;
            }
        }
    }

private:
    // SiLU of the convolution at row m, channel ch. OLD_STATE: m < 3, so 3 - m of the inputs before row m come from conv_state.
    template <bool OLD_STATE>
    inline __attribute__((always_inline)) float conv_silu(int m, int ch) const {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
        const ptrdiff_t up = conv_dim;
        const float* const x = qkv_in + static_cast<size_t>(m) * conv_dim + ch;
        const float* const cw = conv_w + static_cast<size_t>(ch) * 4;
        float s0, s1, s2;
        if constexpr (OLD_STATE) {
            const float* const st = conv_state + static_cast<size_t>(ch) * 3;
            s0 = st[m];
            s1 = m >= 2 ? *(x - 2 * up) : st[m + 1];
            s2 = m >= 1 ? *(x - up) : st[2];
        } else {
            s0 = *(x - 3 * up);
            s1 = *(x - 2 * up);
            s2 = *(x - up);
        }
        const float cur = *x;
        const float y = s0 * cw[0] + s1 * cw[1] + s2 * cw[2] + cur * cw[3];
        return y / (1.0f + sycl::exp(-y));
    }

    // One row of the 128 channels c + 16 k. Eight scalars and no float[8]: the front end keeps #pragma unroll loops, so an array
    // is still private memory in the SPIR-V, and only the backend decides whether it becomes registers.
    template <bool OLD_STATE, class SubGroup>
    inline __attribute__((always_inline)) void emit_row(const SubGroup& sg, int m, int c, bool norm, float* row) const {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
        static_assert(NK == 8);
        const float a0 = conv_silu<OLD_STATE>(m, c), a1 = conv_silu<OLD_STATE>(m, c + SG);
        const float a2 = conv_silu<OLD_STATE>(m, c + 2 * SG), a3 = conv_silu<OLD_STATE>(m, c + 3 * SG);
        const float a4 = conv_silu<OLD_STATE>(m, c + 4 * SG), a5 = conv_silu<OLD_STATE>(m, c + 5 * SG);
        const float a6 = conv_silu<OLD_STATE>(m, c + 6 * SG), a7 = conv_silu<OLD_STATE>(m, c + 7 * SG);
        const auto store = [row](float v0, float v1, float v2, float v3, float v4, float v5, float v6, float v7) {
            row[0] = v0; row[SG] = v1; row[2 * SG] = v2; row[3 * SG] = v3;
            row[4 * SG] = v4; row[5 * SG] = v5; row[6 * SG] = v6; row[7 * SG] = v7;
        };
        if (!norm) {
            store(a0, a1, a2, a3, a4, a5, a6, a7);
            return;
        }
        float s = 0.0f;
        s += a0 * a0; s += a1 * a1; s += a2 * a2; s += a3 * a3;
        s += a4 * a4; s += a5 * a5; s += a6 * a6; s += a7 * a7;
        s = sycl::reduce_over_group(sg, s, sycl::plus<float>());
        const float inv = sycl::rsqrt(s + eps);
        store(a0 * inv, a1 * inv, a2 * inv, a3 * inv, a4 * inv, a5 * inv, a6 * inv, a7 * inv);
    }
};

// False: nothing was launched, and the caller takes the three separate launches. qkv_in must not overlap an output.
inline bool try_launch_conv1d_silu_split_l2norm_128(
    sycl::queue& q,
    const float* qkv_in, const float* conv_w, float* conv_state,
    float* q_out, float* k_out, float* v_out,
    int M, int H_k, int hv_local, int S, float eps
) {
    using Kernel = GdnConvSiluL2Norm128Kernel;
    if (S != Kernel::S || M < 1 || H_k < 1 || hv_local < 1 || H_k > 32768 || hv_local > 32768 || !q.is_in_order()) return false;
    if (!qkv_in || !conv_w || !conv_state || !q_out || !k_out || !v_out) return false;
    const int heads = 2 * H_k + hv_local, qk_dim = H_k * S, v_dim = hv_local * S;
    const int64_t rows64 = std::max<int64_t>(3, (static_cast<int64_t>(M) - 1) / Kernel::THREADS + 1);
    if (rows64 > std::numeric_limits<int>::max() / Kernel::THREADS ||
        static_cast<int64_t>(M) > std::numeric_limits<int>::max() - rows64 * Kernel::THREADS)
        return false;
    const int rows = static_cast<int>(rows64);
    constexpr size_t WG = static_cast<size_t>(Kernel::THREADS) * Kernel::SG;
    prof_emit(q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(heads) * WG, WG),
        Kernel{qkv_in, conv_w, conv_state, q_out, k_out, v_out, M, H_k, qk_dim, v_dim, heads * S, rows, eps}));
    return true;
}

}  // namespace b70
