#pragma once
// Wave-21V Track A: Balanced Unsloth DeepSeek-V4.1-Flash-1214 decode, M = 1..8, FP16 hand-off + N_TILES = 2.
//
//   1. try_launch_q8p_strided_wo_a_hf      attn_output_a (8 x [4096 -> 1024], Q8_0_P planes) reading FP16 X
//   2. try_launch_q6k_xmx_strided_wo_a_hf  the same on the in-place XMX-Q6_K tiles (blocks 27..39)
//                                          (the fused MLA pack output), writing FP32 and / or clamped FP16 Y.
//   3. try_launch_q8p_gemm_m8_nt2          Q8_0_P GEMM, 32 output rows per work-group (two 16-row tiles share every
//                                          [RC, 16] X tile), FP32 or FP16 X, FP32 and / or FP16 Y (wo_b, sh_down).
//   4. try_launch_q6k_xmx_gemm_m8_nt2      XMX-Q6_K GEMM, N_TILES = 2, WG_N = 1, FP32 or FP16 X (wo_b, output.weight,
//                                          engram_kv).
//   5. try_launch_q8p_dual_shexp_swiglu_hf ffn_gate_shexp + ffn_up_shexp + SwiGLU clamp, clamped FP16 out [M, 2304].
//
// Arithmetic: every output tile repeats the shipped kernel the Balanced graph launches today, the same way
// deepseek41_unsloth_bal_decode.hpp does: b70::q8p_dpas::EsimdQ8PDpasKernel<RC, 1, select_wg_k(N, K)> and
// b70::dense_kquant_iq4xs_dpas::EsimdDenseQ6KDpasKernel with select_cfg(GGML_Q6_K, N, K, 1).wg_k. Same RC (4 for
// M <= 4, else 8), same K pairs / blocks per worker, same DPAS chunks, same FP32 FMA chain, same SLM reduction order
// (row m sums workers 0..WG_K-1 left to right). N_TILES only regroups tiles. The FP16 X path feeds the DPAS the exact
// halves the shipped kernel would produce from float(x_hf) (its clamp + RTE conversion is the identity on FP16
// values), and the FP16 Y path stores es::simd<hf>(clamp(y, +-65504)), the conversion the next shipped kernel applies
// to its FP32 X. A wo_a_hf -> wo_b chain is therefore bit-identical to the shipped FP32 hand-off chain.
//
// (NT, WG_K) never depend on M, so row r of an M-row launch is bit-identical to row r of any other M (verify scope).
// Note: select_cfg returns WG_K = 8 for output.weight at M = 5..8 outside VerifyScope and 5 otherwise; kernel 4
// always uses the M = 1 / VerifyScope split (5), so it is 0-ULP with the shipped launch wherever that is M-invariant.
//
// No fallback inside: a failing can_launch_* makes try_launch_* return false before anything is enqueued.
// Every kernel: grf_size<128> + sub_group_size<16>, in-order queue, .ze_info audited by
// tests/test_dsv41_w21v_unsloth_bal_v3_gpu.py (Card 4).

#include <cstddef>
#include <cstdint>

#include "deepseek41_unsloth_bal_decode.hpp"

namespace b70::dsv41_unsloth_bal_v3 {

#ifdef B70_SHARED_HOST_ONLY
// Host-only builds have no queue type: every launcher declines.
template <class Queue, class... A> inline bool can_launch_q8p_strided_wo_a_hf(const Queue&, A...) { return false; }
template <class Queue, class... A> inline bool try_launch_q8p_strided_wo_a_hf(Queue&, A...) { return false; }
template <class Queue, class... A> inline bool can_launch_q6k_xmx_strided_wo_a_hf(const Queue&, A...) { return false; }
template <class Queue, class... A> inline bool try_launch_q6k_xmx_strided_wo_a_hf(Queue&, A...) { return false; }
template <class Queue, class... A> inline bool can_launch_q8p_gemm_m8_nt2(const Queue&, A...) { return false; }
template <class Queue, class... A> inline bool try_launch_q8p_gemm_m8_nt2(Queue&, A...) { return false; }
template <class Queue, class... A> inline bool can_launch_q6k_xmx_gemm_m8_nt2(const Queue&, A...) { return false; }
template <class Queue, class... A> inline bool try_launch_q6k_xmx_gemm_m8_nt2(Queue&, A...) { return false; }
template <class Queue, class... A> inline bool can_launch_q8p_dual_shexp_swiglu_hf(const Queue&, A...) { return false; }
template <class Queue, class... A> inline bool try_launch_q8p_dual_shexp_swiglu_hf(Queue&, A...) { return false; }
} // namespace b70::dsv41_unsloth_bal_v3
#else

namespace es  = sycl::ext::intel::esimd;
namespace esx = sycl::ext::intel::experimental::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
using hf = sycl::half;

inline constexpr int kEmbd = 5120, kFf = 2304, kOGroups = 8, kOLora = 1024, kOGroupIn = 4096;
inline constexpr int kMaxRows = 8;

namespace detail {
namespace bd = ::b70::dsv41_unsloth_bal::detail;

inline constexpr size_t kQ6KTileBytes = bd::kQ6KTileBytes;

inline bool aligned(const void* p, uintptr_t a) noexcept { return bd::aligned(p, a); }
inline bool disjoint(const void* a, size_t an, const void* b, size_t bn) noexcept {
    return !a || !b || bd::disjoint(a, an, b, bn);
}
inline bool rows_ok(int M) noexcept { return M >= 1 && M <= kMaxRows; }
inline size_t q8p_plane_bytes(int N, int K) noexcept { return bd::q8p_plane_bytes(N, K); }
inline size_t q6k_plane_bytes(int N, int K) noexcept { return bd::q6k_plane_bytes(N, K); }
// Shipped Q8_0_P K split (launch_q8p_dpas_m8, weight_rows = N); only the instantiated splits are accepted.
inline int q8p_wg_k(int N, int K) noexcept {
    const int w = ::b70::q8p_dpas::select_wg_k(N, K);
    return (w == 4 || w == 16 || w == 20) ? w : 0;
}
// Shipped XMX-Q6_K K split at the M-independent (M = 1 / VerifyScope) geometry.
inline int q6k_wg_k(int N, int K) noexcept {
    const auto c = ::b70::dense_kquant_iq4xs_dpas::select_cfg(GGML_Q6_K, N, K, 1);
    return (c.wg_k == 4 || c.wg_k == 5) ? c.wg_k : 0;
}
inline int q6k_wo_a_wg_k(int N, int K) noexcept {
    const auto c = ::b70::dense_kquant_iq4xs_dpas::select_cfg(GGML_Q6_K, N, K, 1);
    return c.wg_k == 16 ? 16 : 0;
}
// N rows of 32 (two tiles), K in whole 256-blocks, K floats addressable as a 2D surface width.
inline bool nt2_ok(int N, int K) noexcept {
    return N >= 32 && N % 32 == 0 && N <= bd::kMaxExtent && K >= 256 && K % 256 == 0 &&
           K <= bd::kMaxExtent / int(sizeof(float));
}

#if !defined(B70_XE_LPG)
struct Props : bd::Props {};

// [RC, 16] activation tile as FP16: FP32 surfaces go through the shipped clamp + conversion, FP16 surfaces are
// loaded as raw halves (2D block load of 16 x 16-bit elements). w / h / pitch are surface extents minus one (bytes).
template <int RC, bool XHF>
ESIMD_INLINE es::simd<hf, RC * 16> load_x(const void* X, unsigned w, unsigned h, unsigned pitch,
                                          int k) SYCL_ESIMD_FUNCTION {
    if constexpr (XHF) {
        es::simd<uint16_t, RC * 16> raw = esx::lsc_load_2d<uint16_t, 16, RC, 1, false, false>(
            static_cast<const uint16_t*>(X), w, h, pitch, k, 0);
        return raw.template bit_cast_view<hf>();
    } else {
        return bd::load_x_hf<RC>(static_cast<const float*>(X), w, h, pitch, k);
    }
}

template <bool XHF>
inline constexpr unsigned kXBytes = XHF ? 2u : 4u;

ESIMD_INLINE void store_hf16(hf* dst, es::simd<float, 16> v) SYCL_ESIMD_FUNCTION {
    es::simd<hf, 16> h(es::min(es::max(v, -65504.0f), 65504.0f));
    es::block_store<uint16_t, 16>(reinterpret_cast<uint16_t*>(dst), h.template bit_cast_view<uint16_t>().read());
}

// Reduced row m of the tile parked at `base` -> FP32 and / or FP16 outputs (uniform null checks).
template <int RC, int WG_K>
ESIMD_INLINE void store_row(int m, uint32_t base, float* y, hf* yh, size_t pitch) SYCL_ESIMD_FUNCTION {
    const es::simd<float, 16> v = bd::slm_sum<RC, WG_K>(m, base);
    if (y) es::block_store<float, 16>(y + size_t(m) * pitch, v);
    if (yh) store_hf16(yh + size_t(m) * pitch, v);
}

// One half (128 K) of one 256-K block of one 16-row XMX-Q6_K tile with preloaded X tiles: the inner body of
// EsimdDenseQ6KDpasKernel (MT_M = 1) for one nt, verbatim.
template <int RC>
ESIMD_INLINE void q6k_half(const uint8_t* tile, int h,
                           const es::simd<hf, RC * 16>& a0, const es::simd<hf, RC * 16>& a1,
                           const es::simd<hf, RC * 16>& a2, const es::simd<hf, RC * 16>& a3,
                           const es::simd<hf, RC * 16>& a4, const es::simd<hf, RC * 16>& a5,
                           const es::simd<hf, RC * 16>& a6, const es::simd<hf, RC * 16>& a7,
                           es::simd<float, RC * 16>& acc) SYCL_ESIMD_FUNCTION {
    namespace dk = ::b70::dense_kquant_iq4xs_dpas;
    const auto* dw = reinterpret_cast<const uint32_t*>(tile);
    auto du = dk::load_stream_cached<uint16_t, 16>(reinterpret_cast<const uint16_t*>(tile) + 3328u / 2u);
    const es::simd<float, 16> dv = es::simd<float, 16>(du.template bit_cast_view<hf>());
    auto ql_l0 = dk::load_stream_cached<uint32_t, 128>(dw + h * 256);
    auto ql_l1 = dk::load_stream_cached<uint32_t, 128>(dw + h * 256 + 128);
    auto qh_w  = dk::load_stream_cached<uint32_t, 128>(dw + 2048u / 4u + h * 128);
    auto scw   = dk::load_stream_cached<uint32_t, 32>(dw + 3072u / 4u + h * 32);
    es::simd<int8_t, 128> scb = scw.template bit_cast_view<int8_t>();

    auto apply_quarter = [&](int sc_off, es::simd<float, RC * 16> qa_dp,
                             es::simd<float, RC * 16> qb_dp) SYCL_ESIMD_FUNCTION {
        const es::simd<float, 16> s0 = es::simd<float, 16>(scb.template select<16, 4>(sc_off)) * dv;
        const es::simd<float, 16> s1 = es::simd<float, 16>(scb.template select<16, 4>(sc_off + 1)) * dv;
        #pragma unroll
        for (int m = 0; m < RC; ++m) {
            const es::simd<float, 16> cur = acc.template select<16, 1>(m * 16);
            const es::simd<float, 16> r0  = qa_dp.template select<16, 1>(m * 16);
            const es::simd<float, 16> r1  = qb_dp.template select<16, 1>(m * 16);
            acc.template select<16, 1>(m * 16) = esx::fma(s1, r1, esx::fma(s0, r0, cur));
        }
    };

    es::simd<hf, 256> bw;
    dk::unpack_q6k_vnni_16(ql_l0.template select<16, 1>(0),  ql_l0.template select<16, 1>(16),
                           ql_l0.template select<16, 1>(32), ql_l0.template select<16, 1>(48),
                           qh_w.template select<16, 1>(0),   qh_w.template select<16, 1>(16),
                           qh_w.template select<16, 1>(32),  qh_w.template select<16, 1>(48), 0, 0, bw);
    es::simd<float, RC * 16> d0 = xmx::dpas<8, RC, float>(es::simd<float, RC * 16>(0.0f), bw, a0);
    dk::unpack_q6k_vnni_16(ql_l0.template select<16, 1>(64), ql_l0.template select<16, 1>(80),
                           ql_l0.template select<16, 1>(96), ql_l0.template select<16, 1>(112),
                           qh_w.template select<16, 1>(64),  qh_w.template select<16, 1>(80),
                           qh_w.template select<16, 1>(96),  qh_w.template select<16, 1>(112), 0, 0, bw);
    es::simd<float, RC * 16> d1 = xmx::dpas<8, RC, float>(es::simd<float, RC * 16>(0.0f), bw, a1);
    apply_quarter(0, d0, d1);

    dk::unpack_q6k_vnni_16(ql_l1.template select<16, 1>(0),  ql_l1.template select<16, 1>(16),
                           ql_l1.template select<16, 1>(32), ql_l1.template select<16, 1>(48),
                           qh_w.template select<16, 1>(0),   qh_w.template select<16, 1>(16),
                           qh_w.template select<16, 1>(32),  qh_w.template select<16, 1>(48), 0, 2, bw);
    d0 = xmx::dpas<8, RC, float>(es::simd<float, RC * 16>(0.0f), bw, a2);
    dk::unpack_q6k_vnni_16(ql_l1.template select<16, 1>(64), ql_l1.template select<16, 1>(80),
                           ql_l1.template select<16, 1>(96), ql_l1.template select<16, 1>(112),
                           qh_w.template select<16, 1>(64),  qh_w.template select<16, 1>(80),
                           qh_w.template select<16, 1>(96),  qh_w.template select<16, 1>(112), 0, 2, bw);
    d1 = xmx::dpas<8, RC, float>(es::simd<float, RC * 16>(0.0f), bw, a3);
    apply_quarter(2, d0, d1);

    dk::unpack_q6k_vnni_16(ql_l0.template select<16, 1>(0),  ql_l0.template select<16, 1>(16),
                           ql_l0.template select<16, 1>(32), ql_l0.template select<16, 1>(48),
                           qh_w.template select<16, 1>(0),   qh_w.template select<16, 1>(16),
                           qh_w.template select<16, 1>(32),  qh_w.template select<16, 1>(48), 4, 4, bw);
    d0 = xmx::dpas<8, RC, float>(es::simd<float, RC * 16>(0.0f), bw, a4);
    dk::unpack_q6k_vnni_16(ql_l0.template select<16, 1>(64), ql_l0.template select<16, 1>(80),
                           ql_l0.template select<16, 1>(96), ql_l0.template select<16, 1>(112),
                           qh_w.template select<16, 1>(64),  qh_w.template select<16, 1>(80),
                           qh_w.template select<16, 1>(96),  qh_w.template select<16, 1>(112), 4, 4, bw);
    d1 = xmx::dpas<8, RC, float>(es::simd<float, RC * 16>(0.0f), bw, a5);
    apply_quarter(64, d0, d1);

    dk::unpack_q6k_vnni_16(ql_l1.template select<16, 1>(0),  ql_l1.template select<16, 1>(16),
                           ql_l1.template select<16, 1>(32), ql_l1.template select<16, 1>(48),
                           qh_w.template select<16, 1>(0),   qh_w.template select<16, 1>(16),
                           qh_w.template select<16, 1>(32),  qh_w.template select<16, 1>(48), 4, 6, bw);
    d0 = xmx::dpas<8, RC, float>(es::simd<float, RC * 16>(0.0f), bw, a6);
    dk::unpack_q6k_vnni_16(ql_l1.template select<16, 1>(64), ql_l1.template select<16, 1>(80),
                           ql_l1.template select<16, 1>(96), ql_l1.template select<16, 1>(112),
                           qh_w.template select<16, 1>(64),  qh_w.template select<16, 1>(80),
                           qh_w.template select<16, 1>(96),  qh_w.template select<16, 1>(112), 4, 6, bw);
    d1 = xmx::dpas<8, RC, float>(es::simd<float, RC * 16>(0.0f), bw, a7);
    apply_quarter(66, d0, d1);
}

template <int WG_K>
inline sycl::nd_range<2> tile_range(size_t groups) {
    return sycl::nd_range<2>(sycl::range<2>(groups, size_t(WG_K)), sycl::range<2>(1u, size_t(WG_K)));
}

// ---------------------------------------------------------------------------------------------------------------------
// 1. attn_output_a, Q8_0_P, FP16 X: group g = tile / (N / 16) owns plane g, X columns [g K, g K + K), Y columns
// [g N, g N + N) of the dense [M, G K] / [M, G N] layouts.
template <int RC, int WG_K>
struct EsimdQ8PStridedWoAHfKernel : Props {
    static_assert(RC == 4 || RC == 8);
    const uint8_t* W;
    const hf* X;
    float* Y;
    hf* Yh;
    size_t plane_bytes;
    int N, K, M, G;

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<static_cast<uint32_t>(WG_K * RC * 16 * 4)>();
        const int tid = int(it.get_local_id(1));
        const int tiles = N / 16, tile = int(it.get_group(0));
        const int g = tile / tiles, n0 = (tile - g * tiles) * 16;
        const bd::Q8Plane pl = bd::q8_plane(W + size_t(g) * plane_bytes, N, K);
        const hf* xg = X + size_t(g) * size_t(K);
        const unsigned xw = unsigned(K) * 2u - 1u, xh = unsigned(M) - 1u, xp = unsigned(G * K) * 2u - 1u;

        es::simd<float, RC * 16> acc = 0.0f;
        #pragma nounroll
        for (int p = tid; p < K / 64; p += WG_K) {
            const int k0 = p * 64;
            const es::simd<hf, RC * 16> a0 = load_x<RC, true>(xg, xw, xh, xp, k0 + 0);
            const es::simd<hf, RC * 16> a1 = load_x<RC, true>(xg, xw, xh, xp, k0 + 16);
            const es::simd<hf, RC * 16> a2 = load_x<RC, true>(xg, xw, xh, xp, k0 + 32);
            const es::simd<hf, RC * 16> a3 = load_x<RC, true>(xg, xw, xh, xp, k0 + 48);
            bd::q8p_pair<RC>(pl, p, n0, a0, a1, a2, a3, acc);
        }
        bd::slm_park<RC>(tid, acc, 0u);
        es::barrier();
        const size_t off = size_t(g) * size_t(N) + size_t(n0), pitch = size_t(G) * size_t(N);
        for (int m = tid; m < M; m += WG_K)
            store_row<RC, WG_K>(m, 0u, Y ? Y + off : nullptr, Yh ? Yh + off : nullptr, pitch);
    }
};

// 2. attn_output_a, XMX-Q6_K, FP16 X: group g's band of N / 16 tiles x K / 256 blocks.
template <int RC, int WG_K>
struct EsimdQ6KXmxStridedWoAHfKernel : Props {
    static_assert(RC == 4 || RC == 8);
    const uint8_t* W;
    const hf* X;
    float* Y;
    hf* Yh;
    size_t plane_bytes;
    int N, K, M, G;

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<static_cast<uint32_t>(WG_K * RC * 16 * 4)>();
        const int tid = int(it.get_local_id(1));
        const int tiles = N / 16, tile = int(it.get_group(0));
        const int g = tile / tiles, tn = tile - g * tiles, nb = K / 256;
        const uint8_t* band = W + size_t(g) * plane_bytes + size_t(tn) * size_t(nb) * kQ6KTileBytes;
        const hf* xg = X + size_t(g) * size_t(K);
        const unsigned xw = unsigned(K) * 2u - 1u, xh = unsigned(M) - 1u, xp = unsigned(G * K) * 2u - 1u;

        es::simd<float, RC * 16> acc = 0.0f;
        #pragma nounroll
        for (int base = 0; base < nb; base += WG_K) {
            const int b = base + tid;
            if (b < nb) {
                #pragma nounroll
                for (int h = 0; h < 2; ++h) {
                    const int k_h = b * 256 + h * 128;
                    const es::simd<hf, RC * 16> a0 = load_x<RC, true>(xg, xw, xh, xp, k_h + 0);
                    const es::simd<hf, RC * 16> a1 = load_x<RC, true>(xg, xw, xh, xp, k_h + 16);
                    const es::simd<hf, RC * 16> a2 = load_x<RC, true>(xg, xw, xh, xp, k_h + 32);
                    const es::simd<hf, RC * 16> a3 = load_x<RC, true>(xg, xw, xh, xp, k_h + 48);
                    const es::simd<hf, RC * 16> a4 = load_x<RC, true>(xg, xw, xh, xp, k_h + 64);
                    const es::simd<hf, RC * 16> a5 = load_x<RC, true>(xg, xw, xh, xp, k_h + 80);
                    const es::simd<hf, RC * 16> a6 = load_x<RC, true>(xg, xw, xh, xp, k_h + 96);
                    const es::simd<hf, RC * 16> a7 = load_x<RC, true>(xg, xw, xh, xp, k_h + 112);
                    q6k_half<RC>(band + size_t(b) * kQ6KTileBytes, h, a0, a1, a2, a3, a4, a5, a6, a7, acc);
                }
            }
        }
        bd::slm_park<RC>(tid, acc, 0u);
        es::barrier();
        const size_t off = size_t(g) * size_t(N) + size_t(tn) * 16u, pitch = size_t(G) * size_t(N);
        for (int m = tid; m < M; m += WG_K)
            store_row<RC, WG_K>(m, 0u, Y ? Y + off : nullptr, Yh ? Yh + off : nullptr, pitch);
    }
};

// Two-tile reduction: tile nt parks at nt * WG_K * RC * 64; tasks (m, nt) as in the shipped epilogue.
template <int RC, int WG_K>
ESIMD_INLINE void reduce_store_nt2(int tid, int M, es::simd<float, RC * 16>& acc0, es::simd<float, RC * 16>& acc1,
                                   float* y, hf* yh, size_t pitch) SYCL_ESIMD_FUNCTION {
    constexpr uint32_t kTile = uint32_t(WG_K * RC * 64);
    bd::slm_park<RC>(tid, acc0, 0u);
    bd::slm_park<RC>(tid, acc1, kTile);
    es::barrier();
    for (int task = tid; task < 2 * M; task += WG_K) {
        const int m = task >> 1, nt = task & 1;
        store_row<RC, WG_K>(m, uint32_t(nt) * kTile, y ? y + nt * 16 : nullptr, yh ? yh + nt * 16 : nullptr, pitch);
    }
}

// 3. Q8_0_P GEMM, N_TILES = 2: work-group w owns rows [32 w, 32 w + 32); each worker loads the [RC, 64] X pair once.
template <int RC, int WG_K, bool XHF>
struct EsimdQ8PGemmNt2Kernel : Props {
    static_assert(RC == 4 || RC == 8);
    const uint8_t* W;
    const void* X;
    float* Y;
    hf* Yh;
    int N, K, M;

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<static_cast<uint32_t>(2 * WG_K * RC * 16 * 4)>();
        const int tid = int(it.get_local_id(1));
        const int n0 = int(it.get_group(0)) * 32;
        const bd::Q8Plane pl = bd::q8_plane(W, N, K);
        const unsigned xw = unsigned(K) * kXBytes<XHF> - 1u, xh = unsigned(M) - 1u;

        es::simd<float, RC * 16> acc0 = 0.0f, acc1 = 0.0f;
        #pragma nounroll
        for (int p = tid; p < K / 64; p += WG_K) {
            const int k0 = p * 64;
            const es::simd<hf, RC * 16> a0 = load_x<RC, XHF>(X, xw, xh, xw, k0 + 0);
            const es::simd<hf, RC * 16> a1 = load_x<RC, XHF>(X, xw, xh, xw, k0 + 16);
            const es::simd<hf, RC * 16> a2 = load_x<RC, XHF>(X, xw, xh, xw, k0 + 32);
            const es::simd<hf, RC * 16> a3 = load_x<RC, XHF>(X, xw, xh, xw, k0 + 48);
            bd::q8p_pair<RC>(pl, p, n0, a0, a1, a2, a3, acc0);
            bd::q8p_pair<RC>(pl, p, n0 + 16, a0, a1, a2, a3, acc1);
        }
        reduce_store_nt2<RC, WG_K>(tid, M, acc0, acc1, Y ? Y + n0 : nullptr, Yh ? Yh + n0 : nullptr, size_t(N));
    }
};

// 4. XMX-Q6_K GEMM, N_TILES = 2 (tiles 2 w, 2 w + 1), WG_N = 1: X tiles loaded once per (block, half).
template <int RC, int WG_K, bool XHF>
struct EsimdQ6KXmxGemmNt2Kernel : Props {
    static_assert(RC == 4 || RC == 8);
    const uint8_t* W;
    const void* X;
    float* Y;
    int N, K, M;

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<static_cast<uint32_t>(2 * WG_K * RC * 16 * 4)>();
        const int tid = int(it.get_local_id(1));
        const int t0 = int(it.get_group(0)) * 2, nb = K / 256;
        const uint8_t* band0 = W + size_t(t0) * size_t(nb) * kQ6KTileBytes;
        const uint8_t* band1 = band0 + size_t(nb) * kQ6KTileBytes;
        const unsigned xw = unsigned(K) * kXBytes<XHF> - 1u, xh = unsigned(M) - 1u;

        es::simd<float, RC * 16> acc0 = 0.0f, acc1 = 0.0f;
        #pragma nounroll
        for (int base = 0; base < nb; base += WG_K) {
            const int b = base + tid;
            if (b < nb) {
                #pragma nounroll
                for (int h = 0; h < 2; ++h) {
                    const int k_h = b * 256 + h * 128;
                    const es::simd<hf, RC * 16> a0 = load_x<RC, XHF>(X, xw, xh, xw, k_h + 0);
                    const es::simd<hf, RC * 16> a1 = load_x<RC, XHF>(X, xw, xh, xw, k_h + 16);
                    const es::simd<hf, RC * 16> a2 = load_x<RC, XHF>(X, xw, xh, xw, k_h + 32);
                    const es::simd<hf, RC * 16> a3 = load_x<RC, XHF>(X, xw, xh, xw, k_h + 48);
                    const es::simd<hf, RC * 16> a4 = load_x<RC, XHF>(X, xw, xh, xw, k_h + 64);
                    const es::simd<hf, RC * 16> a5 = load_x<RC, XHF>(X, xw, xh, xw, k_h + 80);
                    const es::simd<hf, RC * 16> a6 = load_x<RC, XHF>(X, xw, xh, xw, k_h + 96);
                    const es::simd<hf, RC * 16> a7 = load_x<RC, XHF>(X, xw, xh, xw, k_h + 112);
                    q6k_half<RC>(band0 + size_t(b) * kQ6KTileBytes, h, a0, a1, a2, a3, a4, a5, a6, a7, acc0);
                    q6k_half<RC>(band1 + size_t(b) * kQ6KTileBytes, h, a0, a1, a2, a3, a4, a5, a6, a7, acc1);
                }
            }
        }
        reduce_store_nt2<RC, WG_K>(tid, M, acc0, acc1, Y + size_t(t0) * 16u, nullptr, size_t(N));
    }
};

// 5. ffn_gate_shexp + ffn_up_shexp + SwiGLU clamp -> clamped FP16 A [M, N] (EsimdQ8PDualShexpSwigluKernel's
// arithmetic, then the conversion the shipped sh_down kernel applies to its FP32 X).
template <int RC, int WG_K>
struct EsimdQ8PDualShexpSwigluHfKernel : Props {
    static_assert(RC == 4 || RC == 8);
    static constexpr uint32_t kUpSlm = uint32_t(WG_K * RC * 16 * 4);
    const uint8_t* Wg;
    const uint8_t* Wu;
    const float* X;
    hf* A;
    float limit;
    int N, K, M;

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<2u * kUpSlm>();
        const int tid = int(it.get_local_id(1));
        const int n0 = int(it.get_group(0)) * 16;
        const bd::Q8Plane pg = bd::q8_plane(Wg, N, K), pu = bd::q8_plane(Wu, N, K);
        const unsigned xw = unsigned(K) * 4u - 1u, xh = unsigned(M) - 1u;

        es::simd<float, RC * 16> acc_g = 0.0f, acc_u = 0.0f;
        #pragma nounroll
        for (int p = tid; p < K / 64; p += WG_K) {
            const int k0 = p * 64;
            const es::simd<hf, RC * 16> a0 = bd::load_x_hf<RC>(X, xw, xh, xw, k0 + 0);
            const es::simd<hf, RC * 16> a1 = bd::load_x_hf<RC>(X, xw, xh, xw, k0 + 16);
            const es::simd<hf, RC * 16> a2 = bd::load_x_hf<RC>(X, xw, xh, xw, k0 + 32);
            const es::simd<hf, RC * 16> a3 = bd::load_x_hf<RC>(X, xw, xh, xw, k0 + 48);
            bd::q8p_pair<RC>(pg, p, n0, a0, a1, a2, a3, acc_g);
            bd::q8p_pair<RC>(pu, p, n0, a0, a1, a2, a3, acc_u);
        }
        bd::slm_park<RC>(tid, acc_g, 0u);
        bd::slm_park<RC>(tid, acc_u, kUpSlm);
        es::barrier();
        for (int m = tid; m < M; m += WG_K) {
            const es::simd<float, 16> g = es::min(bd::slm_sum<RC, WG_K>(m, 0u), limit);
            const es::simd<float, 16> u = es::max(es::min(bd::slm_sum<RC, WG_K>(m, kUpSlm), limit), -limit);
            store_hf16(A + size_t(m) * size_t(N) + n0, (g / (1.0f + es::exp(-g))) * u);
        }
    }
};
#endif // !B70_XE_LPG

inline size_t span(int M, int pitch, size_t elem) noexcept { return size_t(M) * size_t(pitch) * elem; }

} // namespace detail

// =====================================================================================================================
// Public predicates and launchers. At least one of the FP32 / FP16 outputs (where both exist) must be non-null.
// All pointers 64-byte aligned, outputs disjoint from every input and from each other.
// =====================================================================================================================

// 1. Q8_0_P attn_output_a: W = G consecutive Q8_0_P planes of N rows; x_hf [M, G K]; y_f32 / y_hf [M, G N].
inline bool can_launch_q8p_strided_wo_a_hf(const sycl::queue& q, uint32_t wtype, const void* W, const sycl::half* x_hf,
                                           const float* y_f32, const sycl::half* y_hf, int M, int N = kOLora,
                                           int K = kOGroupIn, int G = kOGroups) {
#ifdef B70_XE_LPG
    (void)q; (void)wtype; (void)W; (void)x_hf; (void)y_f32; (void)y_hf; (void)M; (void)N; (void)K; (void)G;
    return false;
#else
    using namespace detail;
    if (!q.is_in_order() || wtype != GGML_Q8_0_P || !rows_ok(M) || G < 1 || G > 64 || !bd::dense_ok(N, K) ||
        (q8p_wg_k(N, K) != 16 && q8p_wg_k(N, K) != 20) || (!y_f32 && !y_hf) || size_t(G) * size_t(K) * 2u > (1u << 24))
        return false;
    const size_t wb = size_t(G) * q8p_plane_bytes(N, K), x = span(M, G * K, 2);
    const size_t yf = span(M, G * N, 4), yh = span(M, G * N, 2);
    return aligned(W, 64) && q8p_plane_bytes(N, K) % 64 == 0 && aligned(x_hf, 64) &&
           (!y_f32 || aligned(y_f32, 64)) && (!y_hf || aligned(y_hf, 64)) &&
           disjoint(y_f32, yf, W, wb) && disjoint(y_f32, yf, x_hf, x) && disjoint(y_hf, yh, W, wb) &&
           disjoint(y_hf, yh, x_hf, x) && disjoint(y_f32, yf, y_hf, yh);
#endif
}

[[nodiscard]] inline bool try_launch_q8p_strided_wo_a_hf(sycl::queue& q, uint32_t wtype, const void* W,
                                                         const sycl::half* x_hf, float* y_f32, sycl::half* y_hf, int M,
                                                         int N = kOLora, int K = kOGroupIn, int G = kOGroups) {
    if (!can_launch_q8p_strided_wo_a_hf(q, wtype, W, x_hf, y_f32, y_hf, M, N, K, G)) return false;
#ifdef B70_XE_LPG
    return false;
#else
    using namespace detail;
    const auto* w = static_cast<const uint8_t*>(W);
    const size_t plane = q8p_plane_bytes(N, K), tiles = size_t(G) * size_t(N / 16);
    auto launch = [&]<int RC, int WK>() {
        return q.parallel_for(tile_range<WK>(tiles),
                              EsimdQ8PStridedWoAHfKernel<RC, WK>{{}, w, x_hf, y_f32, y_hf, plane, N, K, M, G});
    };
    const bool wk16 = q8p_wg_k(N, K) == 16;
    const sycl::event ev = M <= 4
        ? (wk16 ? launch.template operator()<4, 16>() : launch.template operator()<4, 20>())
        : (wk16 ? launch.template operator()<8, 16>() : launch.template operator()<8, 20>());
    ::b70::prof_emit(ev);
    return true;
#endif
}

// 2. XMX-Q6_K attn_output_a: W = G consecutive in-place XMX bands of N rows.
inline bool can_launch_q6k_xmx_strided_wo_a_hf(const sycl::queue& q, uint32_t wtype, const void* W,
                                               const sycl::half* x_hf, const float* y_f32, const sycl::half* y_hf,
                                               int M, int N = kOLora, int K = kOGroupIn, int G = kOGroups) {
#ifdef B70_XE_LPG
    (void)q; (void)wtype; (void)W; (void)x_hf; (void)y_f32; (void)y_hf; (void)M; (void)N; (void)K; (void)G;
    return false;
#else
    using namespace detail;
    if (!q.is_in_order() || wtype != GGML_Q6_K || !rows_ok(M) || G < 1 || G > 64 || !bd::dense_ok(N, K) ||
        !q6k_wo_a_wg_k(N, K) || (!y_f32 && !y_hf) || size_t(G) * size_t(K) * 2u > (1u << 24))
        return false;
    const size_t wb = size_t(G) * q6k_plane_bytes(N, K), x = span(M, G * K, 2);
    const size_t yf = span(M, G * N, 4), yh = span(M, G * N, 2);
    return aligned(W, 64) && ::b70::dense_kquant_iq4xs_dpas::is_dense_dpas_eligible(GGML_Q6_K, W, N, K) &&
           aligned(x_hf, 64) && (!y_f32 || aligned(y_f32, 64)) && (!y_hf || aligned(y_hf, 64)) &&
           disjoint(y_f32, yf, W, wb) && disjoint(y_f32, yf, x_hf, x) && disjoint(y_hf, yh, W, wb) &&
           disjoint(y_hf, yh, x_hf, x) && disjoint(y_f32, yf, y_hf, yh);
#endif
}

[[nodiscard]] inline bool try_launch_q6k_xmx_strided_wo_a_hf(sycl::queue& q, uint32_t wtype, const void* W,
                                                             const sycl::half* x_hf, float* y_f32, sycl::half* y_hf,
                                                             int M, int N = kOLora, int K = kOGroupIn,
                                                             int G = kOGroups) {
    if (!can_launch_q6k_xmx_strided_wo_a_hf(q, wtype, W, x_hf, y_f32, y_hf, M, N, K, G)) return false;
#ifdef B70_XE_LPG
    return false;
#else
    using namespace detail;
    const auto* w = static_cast<const uint8_t*>(W);
    const size_t plane = q6k_plane_bytes(N, K), tiles = size_t(G) * size_t(N / 16);
    auto launch = [&]<int RC>() {
        return q.parallel_for(tile_range<16>(tiles),
                              EsimdQ6KXmxStridedWoAHfKernel<RC, 16>{{}, w, x_hf, y_f32, y_hf, plane, N, K, M, G});
    };
    const sycl::event ev = M <= 4 ? launch.template operator()<4>() : launch.template operator()<8>();
    ::b70::prof_emit(ev);
    return true;
#endif
}

// 3. Q8_0_P GEMM [K -> N], N % 32 == 0, exactly one of x_f32 / x_hf ([M, K]); y_f32 and / or y_hf [M, N].
inline bool can_launch_q8p_gemm_m8_nt2(const sycl::queue& q, uint32_t wtype, const void* W, const float* x_f32,
                                       const sycl::half* x_hf, const float* y_f32, const sycl::half* y_hf, int M,
                                       int N, int K) {
#ifdef B70_XE_LPG
    (void)q; (void)wtype; (void)W; (void)x_f32; (void)x_hf; (void)y_f32; (void)y_hf; (void)M; (void)N; (void)K;
    return false;
#else
    using namespace detail;
    if (!q.is_in_order() || wtype != GGML_Q8_0_P || !rows_ok(M) || !nt2_ok(N, K) || !q8p_wg_k(N, K) ||
        (!x_f32) == (!x_hf) || (!y_f32 && !y_hf))
        return false;
    const void* x = x_f32 ? static_cast<const void*>(x_f32) : static_cast<const void*>(x_hf);
    const size_t wb = q8p_plane_bytes(N, K), xb = span(M, K, x_f32 ? 4 : 2);
    const size_t yf = span(M, N, 4), yh = span(M, N, 2);
    return aligned(W, 64) && wb % 64 == 0 && aligned(x, 64) && (!y_f32 || aligned(y_f32, 64)) &&
           (!y_hf || aligned(y_hf, 64)) && disjoint(y_f32, yf, W, wb) && disjoint(y_f32, yf, x, xb) &&
           disjoint(y_hf, yh, W, wb) && disjoint(y_hf, yh, x, xb) && disjoint(y_f32, yf, y_hf, yh);
#endif
}

[[nodiscard]] inline bool try_launch_q8p_gemm_m8_nt2(sycl::queue& q, uint32_t wtype, const void* W,
                                                     const float* x_f32, const sycl::half* x_hf, float* y_f32,
                                                     sycl::half* y_hf, int M, int N, int K) {
    if (!can_launch_q8p_gemm_m8_nt2(q, wtype, W, x_f32, x_hf, y_f32, y_hf, M, N, K)) return false;
#ifdef B70_XE_LPG
    return false;
#else
    using namespace detail;
    const auto* w = static_cast<const uint8_t*>(W);
    const size_t groups = size_t(N / 32);
    auto launch = [&]<int RC, int WK, bool XHF>() {
        const void* x = XHF ? static_cast<const void*>(x_hf) : static_cast<const void*>(x_f32);
        return q.parallel_for(tile_range<WK>(groups),
                              EsimdQ8PGemmNt2Kernel<RC, WK, XHF>{{}, w, x, y_f32, y_hf, N, K, M});
    };
    auto by_split = [&]<int RC, bool XHF>() {
        switch (q8p_wg_k(N, K)) {
            case 20: return launch.template operator()<RC, 20, XHF>();
            case 16: return launch.template operator()<RC, 16, XHF>();
            default: return launch.template operator()<RC, 4, XHF>();
        }
    };
    const bool xhf = x_hf != nullptr;
    const sycl::event ev = M <= 4
        ? (xhf ? by_split.template operator()<4, true>() : by_split.template operator()<4, false>())
        : (xhf ? by_split.template operator()<8, true>() : by_split.template operator()<8, false>());
    ::b70::prof_emit(ev);
    return true;
#endif
}

// 4. XMX-Q6_K GEMM [K -> N] on in-place XMX tiles, N % 32 == 0, exactly one of x_f32 / x_hf; y_f32 [M, N].
inline bool can_launch_q6k_xmx_gemm_m8_nt2(const sycl::queue& q, uint32_t wtype, const void* W, const float* x_f32,
                                           const sycl::half* x_hf, const float* y_f32, int M, int N, int K) {
#ifdef B70_XE_LPG
    (void)q; (void)wtype; (void)W; (void)x_f32; (void)x_hf; (void)y_f32; (void)M; (void)N; (void)K;
    return false;
#else
    using namespace detail;
    if (!q.is_in_order() || wtype != GGML_Q6_K || !rows_ok(M) || !nt2_ok(N, K) || !q6k_wg_k(N, K) ||
        (!x_f32) == (!x_hf) || !y_f32)
        return false;
    const void* x = x_f32 ? static_cast<const void*>(x_f32) : static_cast<const void*>(x_hf);
    const size_t wb = q6k_plane_bytes(N, K), xb = span(M, K, x_f32 ? 4 : 2), yf = span(M, N, 4);
    return ::b70::dense_kquant_iq4xs_dpas::is_dense_dpas_eligible(GGML_Q6_K, W, N, K) && aligned(x, 64) &&
           aligned(y_f32, 64) && disjoint(y_f32, yf, W, wb) && disjoint(y_f32, yf, x, xb);
#endif
}

[[nodiscard]] inline bool try_launch_q6k_xmx_gemm_m8_nt2(sycl::queue& q, uint32_t wtype, const void* W,
                                                         const float* x_f32, const sycl::half* x_hf, float* y_f32,
                                                         int M, int N, int K) {
    if (!can_launch_q6k_xmx_gemm_m8_nt2(q, wtype, W, x_f32, x_hf, y_f32, M, N, K)) return false;
#ifdef B70_XE_LPG
    return false;
#else
    using namespace detail;
    const auto* w = static_cast<const uint8_t*>(W);
    const size_t groups = size_t(N / 32);
    auto launch = [&]<int RC, int WK, bool XHF>() {
        const void* x = XHF ? static_cast<const void*>(x_hf) : static_cast<const void*>(x_f32);
        return q.parallel_for(tile_range<WK>(groups), EsimdQ6KXmxGemmNt2Kernel<RC, WK, XHF>{{}, w, x, y_f32, N, K, M});
    };
    auto by_split = [&]<int RC, bool XHF>() {
        return q6k_wg_k(N, K) == 5 ? launch.template operator()<RC, 5, XHF>()
                                   : launch.template operator()<RC, 4, XHF>();
    };
    const bool xhf = x_hf != nullptr;
    const sycl::event ev = M <= 4
        ? (xhf ? by_split.template operator()<4, true>() : by_split.template operator()<4, false>())
        : (xhf ? by_split.template operator()<8, true>() : by_split.template operator()<8, false>());
    ::b70::prof_emit(ev);
    return true;
#endif
}

// 5. Q8_0_P ffn_gate_shexp + ffn_up_shexp ([K -> N] each) on x_f32 [M, K], SwiGLU-clamped into FP16 out_hf [M, N].
inline bool can_launch_q8p_dual_shexp_swiglu_hf(const sycl::queue& q, uint32_t wtype_g, uint32_t wtype_u,
                                                const void* Wg, const void* Wu, const float* x_f32,
                                                const sycl::half* out_hf, float limit, int M, int N = kFf,
                                                int K = kEmbd) {
#ifdef B70_XE_LPG
    (void)q; (void)wtype_g; (void)wtype_u; (void)Wg; (void)Wu; (void)x_f32; (void)out_hf; (void)limit; (void)M;
    (void)N; (void)K;
    return false;
#else
    using namespace detail;
    if (!q.is_in_order() || wtype_g != GGML_Q8_0_P || wtype_u != GGML_Q8_0_P || !rows_ok(M) ||
        !bd::dense_ok(N, K) || q8p_wg_k(N, K) != 20 || !(limit > 0.0f) || !(limit <= 3.0e38f))
        return false;
    const size_t w = q8p_plane_bytes(N, K), a = span(M, N, 2), x = span(M, K, 4);
    return aligned(Wg, 64) && aligned(Wu, 64) && aligned(x_f32, 64) && aligned(out_hf, 64) &&
           disjoint(out_hf, a, x_f32, x) && disjoint(out_hf, a, Wg, w) && disjoint(out_hf, a, Wu, w);
#endif
}

[[nodiscard]] inline bool try_launch_q8p_dual_shexp_swiglu_hf(sycl::queue& q, uint32_t wtype_g, uint32_t wtype_u,
                                                              const void* Wg, const void* Wu, const float* x_f32,
                                                              sycl::half* out_hf, float limit, int M, int N = kFf,
                                                              int K = kEmbd) {
    if (!can_launch_q8p_dual_shexp_swiglu_hf(q, wtype_g, wtype_u, Wg, Wu, x_f32, out_hf, limit, M, N, K)) return false;
#ifdef B70_XE_LPG
    return false;
#else
    using namespace detail;
    const auto* wg = static_cast<const uint8_t*>(Wg);
    const auto* wu = static_cast<const uint8_t*>(Wu);
    auto launch = [&]<int RC>() {
        return q.parallel_for(tile_range<20>(size_t(N / 16)),
                              EsimdQ8PDualShexpSwigluHfKernel<RC, 20>{{}, wg, wu, x_f32, out_hf, limit, N, K, M});
    };
    const sycl::event ev = M <= 4 ? launch.template operator()<4>() : launch.template operator()<8>();
    ::b70::prof_emit(ev);
    return true;
#endif
}

} // namespace b70::dsv41_unsloth_bal_v3
#endif // B70_SHARED_HOST_ONLY
