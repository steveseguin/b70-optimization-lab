#pragma once
// Wave-25N Track A: Balanced Unsloth DeepSeek-V4.1-Flash-1214 wide decode, M = 17..32 rows, one weight pass.
//
// Wave-25H runs a 17..32-row Balanced step as rows [0,16) on the M16 kernels and [16,M) on M16 (9..16 rows) or M8
// (1..8 rows), so every dense Q8_0_P weight is read from DRAM twice. These kernels give one work-group all four 8-row
// groups of its 16-column tile and read each weight tile once:
//
//   1. try_launch_q8p_gemm_m32        Q8_0_P GEMM, FP32 or FP16 X, FP32 Y (wo_b on the FP16 cat, sh_down on FP16 act)
//   2. try_launch_q8p_dual_qkv_m32    wq_a + wkv on one FP32 X (the M16 dual-QKV tile order: wq_a tiles, then wkv)
//   3. try_launch_q8p_dual_shexp_swiglu_m32_hf
//                                     ffn_gate_shexp + ffn_up_shexp + clamped SwiGLU -> clamped FP16 [M, 2304]
//   4. try_launch_q6k_xmx_dual_qkv_m32 wq_a + wkv on the in-place XMX-Q6_K tiles (blocks 27..39), WG_K = 4
//   5. try_launch_q6k_xmx_wqb_rope_m32 wq_b + forward RoPE (per-row positions) on XMX-Q6_K tiles, WG_K = 2
//
// Any X may be FP32 or its clamped RTE FP16 pack: load_x converts FP32 with the same clamp + RTE, so the DPAS sees
// identical halves either way.
//
// Arithmetic: per row group, exactly the M16 kernels (deepseek41_unsloth_bal_m16.hpp), which repeat the M8 kernels per
// 8-row group: the same WG_K (q8p_wg_k(N, K), never M-dependent), the same K pairs per worker (p = tid; p += WG_K),
// the same per-32-K chain dpas(0, bw0, x0) -> dpas(., bw1, x1) -> fma(scale, ., acc), the same SLM reduction order
// (row m sums workers 0..WG_K-1) and the same FP16 activation conversion. DPAS rows are independent and rows >= M are
// zero-filled by the 2D loads in both layouts, so every row is bit-identical to the 2xM16 chunk path.
//
// No fallback inside: a failing can_launch_* makes try_launch_* return false before anything is enqueued.
// Every kernel: grf_size<128> + sub_group_size<16>, in-order queue.

#include <cstddef>
#include <cstdint>

#include "deepseek41_unsloth_bal_m16.hpp"

namespace b70::dsv41_unsloth_bal_m32 {

inline constexpr int kMinRows = 17, kMaxRows = 32;

#if defined(B70_SHARED_HOST_ONLY) || defined(B70_XE_LPG)
// Host-only and Xe-LPG builds: every launcher declines.
template <class Queue, class... A> inline bool can_launch_q8p_gemm_m32(const Queue&, A...) { return false; }
template <class Queue, class... A> inline bool try_launch_q8p_gemm_m32(Queue&, A...) { return false; }
template <class Queue, class... A> inline bool can_launch_q8p_dual_qkv_m32(const Queue&, A...) { return false; }
template <class Queue, class... A> inline bool try_launch_q8p_dual_qkv_m32(Queue&, A...) { return false; }
template <class Queue, class... A> inline bool can_launch_q8p_dual_shexp_swiglu_m32_hf(const Queue&, A...) { return false; }
template <class Queue, class... A> inline bool try_launch_q8p_dual_shexp_swiglu_m32_hf(Queue&, A...) { return false; }
template <class Queue, class... A> inline bool can_launch_q6k_xmx_dual_qkv_m32(const Queue&, A...) { return false; }
template <class Queue, class... A> inline bool try_launch_q6k_xmx_dual_qkv_m32(Queue&, A...) { return false; }
template <class Queue, class... A> inline bool can_launch_q6k_xmx_wqb_rope_m32(const Queue&, A...) { return false; }
template <class Queue, class... A> inline bool try_launch_q6k_xmx_wqb_rope_m32(Queue&, A...) { return false; }
} // namespace b70::dsv41_unsloth_bal_m32
#else

namespace es = sycl::ext::intel::esimd;
namespace esx = sycl::ext::intel::experimental::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
using hf = sycl::half;

inline constexpr int kEmbd = 5120, kQLora = 1280, kKvDim = 512, kFf = 2304;

namespace detail {
namespace bd = ::b70::dsv41_unsloth_bal::detail;
namespace v3 = ::b70::dsv41_unsloth_bal_v3::detail;
namespace m16 = ::b70::dsv41_unsloth_bal_m16::detail;

using m16::Props;
inline constexpr int RC = 8;
inline constexpr uint32_t kAccBytes = RC * 16 * sizeof(float);
inline bool rows_ok(int M) noexcept { return M >= kMinRows && M <= kMaxRows; }
inline size_t span(int M, int pitch, size_t elem) noexcept { return size_t(M) * size_t(pitch) * elem; }
inline bool aligned(const void* p, uintptr_t a) noexcept { return bd::aligned(p, a); }
inline bool disjoint(const void* a, size_t an, const void* b, size_t bn) noexcept {
    return !a || !b || bd::disjoint(a, an, b, bn);
}
// The M16 launchers' instantiated splits.
inline int q8p_wg_k(int N, int K) noexcept { return v3::q8p_wg_k(N, K); }

// [8, 16] activation tile of row group g (rows 8g..8g+7); rows >= M read as zero, as M16's load_x2 high group does.
// h is M - 1 and the caller only asks for groups with 8g < M.
template <bool XHF>
ESIMD_INLINE es::simd<hf, RC * 16> load_g(const void* X, unsigned w, unsigned h, unsigned pitch, int g,
                                          int k) SYCL_ESIMD_FUNCTION {
    const auto* bytes = static_cast<const uint8_t*>(X) + size_t(8 * g) * (size_t(pitch) + 1u);
    return v3::load_x<RC, XHF>(bytes, w, h - 8u * unsigned(g), pitch, k);
}

// One 32-K block (j = 0 / 1 of K pair p) of one 16-column tile for all live row groups. Per row group this is one
// half of M16's q8p_block2: the same weight / scale loads, VNNI unpack, two DPAS from zero and one FMA into acc.
template <bool XHF>
ESIMD_INLINE void q8p_block4(const bd::Q8Plane& pl, int p, int n0, int j, const void* X, unsigned xw, unsigned xh,
                             unsigned xp, int k0, bool g3, es::simd<float, RC * 16>& a0, es::simd<float, RC * 16>& a1,
                             es::simd<float, RC * 16>& a2, es::simd<float, RC * 16>& a3) SYCL_ESIMD_FUNCTION {
    namespace q8 = ::b70::q8p_dpas;
    const es::simd<uint32_t, 16> dp = esx::lsc_load_2d<uint32_t, 1, 16, 1, true, false>(
        pl.d, pl.d_w, pl.w_h, pl.d_w, p, n0);
    es::simd<uint32_t, 128> wt = esx::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(
        pl.w, pl.w_w, pl.w_h, pl.w_w, (p * 2 + j) * 8, n0);
    es::simd<uint16_t, 16> du = dp >> unsigned(16 * j);
    const es::simd<float, 16> scale = es::simd<float, 16>(du.template bit_cast_view<hf>());
    es::simd<hf, 256> bw0, bw1;
    q8::unpack_q8_vnni_16(wt.template select<64, 1>(0), bw0);
    q8::unpack_q8_vnni_16(wt.template select<64, 1>(64), bw1);
    auto group = [&](int g, es::simd<float, RC * 16>& acc) SYCL_ESIMD_FUNCTION {
        const es::simd<hf, RC * 16> x0 = load_g<XHF>(X, xw, xh, xp, g, k0);
        const es::simd<hf, RC * 16> x1 = load_g<XHF>(X, xw, xh, xp, g, k0 + 16);
        auto s = xmx::dpas<8, RC, float>(es::simd<float, RC * 16>(0.0f), bw0, x0);
        s = xmx::dpas<8, RC, float>(s, bw1, x1);
        q8::scale_acc_rc<RC>(acc, s, scale);
    };
    group(0, a0);
    group(1, a1);
    group(2, a2);
    if (g3) group(3, a3);
}

// All four groups' K partials for one tile of one plane.
template <int WG_K, bool XHF>
ESIMD_INLINE void q8p_tile4(const bd::Q8Plane& pl, int tid, int n0, const void* X, unsigned xw, unsigned xh, int K,
                            int M, es::simd<float, RC * 16>& a0, es::simd<float, RC * 16>& a1,
                            es::simd<float, RC * 16>& a2, es::simd<float, RC * 16>& a3) SYCL_ESIMD_FUNCTION {
    const bool g3 = M > 24;
    #pragma nounroll
    for (int p = tid; p < K / 64; p += WG_K) {
        #pragma unroll
        for (int j = 0; j < 2; ++j)
            q8p_block4<XHF>(pl, p, n0, j, X, xw, xh, xw, p * 64 + j * 32, g3, a0, a1, a2, a3);
    }
}

template <int WG_K>
ESIMD_INLINE void park4(int tid, es::simd<float, RC * 16>& a0, es::simd<float, RC * 16>& a1,
                        es::simd<float, RC * 16>& a2, es::simd<float, RC * 16>& a3,
                        uint32_t base) SYCL_ESIMD_FUNCTION {
    constexpr uint32_t group = uint32_t(WG_K) * kAccBytes;
    bd::slm_park<RC>(tid, a0, base);
    bd::slm_park<RC>(tid, a1, base + group);
    bd::slm_park<RC>(tid, a2, base + 2u * group);
    bd::slm_park<RC>(tid, a3, base + 3u * group);
}

// 1/2. One or two Q8_0_P projections on a shared X: tiles [0, N0/16) use W0 -> Y0, the rest W1 -> Y1.
template <int WG_K, bool XHF>
struct EsimdQ8PDualGemmM32Kernel : Props {
    const uint8_t *W0, *W1;
    const void* X;
    float *Y0, *Y1;
    int N0, N1, K, M;
    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<4u * uint32_t(WG_K) * kAccBytes>();
        const int tid = int(it.get_local_id(1)), tile = int(it.get_group(0)), t0 = N0 / 16;
        const bool first = tile < t0;
        const int N = first ? N0 : N1, n0 = (first ? tile : tile - t0) * 16;
        const bd::Q8Plane pl = bd::q8_plane(first ? W0 : W1, N, K);
        const unsigned xw = unsigned(K) * v3::kXBytes<XHF> - 1u, xh = unsigned(M) - 1u;
        es::simd<float, RC * 16> a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        q8p_tile4<WG_K, XHF>(pl, tid, n0, X, xw, xh, K, M, a0, a1, a2, a3);
        park4<WG_K>(tid, a0, a1, a2, a3, 0u);
        es::barrier();
        constexpr uint32_t group = uint32_t(WG_K) * kAccBytes;
        float* y = (first ? Y0 : Y1) + n0;
        for (int g = 0; g < 4; ++g) {
            const int rows = M - 8 * g < 8 ? M - 8 * g : 8;
            for (int m = tid; m < rows; m += WG_K)
                v3::store_row<RC, WG_K>(m, uint32_t(g) * group, y + size_t(8 * g) * size_t(N), nullptr, size_t(N));
        }
    }
};

// 3. Dual shexp + clamped SwiGLU -> clamped FP16 (the M16 epilogue). Gate and up accumulate in separate passes over
// the K pair so only one plane's unpacked weights are live; the epilogue reduces row groups {0,1} then {2,3} through
// the M16-sized SLM.
template <int WG_K, bool XHF>
struct EsimdQ8PDualShexpSwigluM32HfKernel : Props {
    const uint8_t *Wg, *Wu;
    const void* X;
    hf* A;
    float limit;
    int N, K, M;
    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<4u * uint32_t(WG_K) * kAccBytes>();
        const int tid = int(it.get_local_id(1)), n0 = int(it.get_group(0)) * 16;
        const bd::Q8Plane pg = bd::q8_plane(Wg, N, K), pu = bd::q8_plane(Wu, N, K);
        const unsigned xw = unsigned(K) * v3::kXBytes<XHF> - 1u, xh = unsigned(M) - 1u;
        const bool g3 = M > 24;
        es::simd<float, RC * 16> g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3a = 0.0f;
        es::simd<float, RC * 16> u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
        #pragma nounroll
        for (int p = tid; p < K / 64; p += WG_K) {
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int k0 = p * 64 + j * 32;
                q8p_block4<XHF>(pg, p, n0, j, X, xw, xh, xw, k0, g3, g0, g1, g2, g3a);
                q8p_block4<XHF>(pu, p, n0, j, X, xw, xh, xw, k0, g3, u0, u1, u2, u3);
            }
        }
        constexpr uint32_t group = uint32_t(WG_K) * kAccBytes;
        auto epilogue = [&](int rg0) SYCL_ESIMD_FUNCTION {
            for (int rg = 0; rg < 2; ++rg) {
                const int r0 = 8 * (rg0 + rg), rows = M - r0 < 8 ? M - r0 : 8;
                for (int m = tid; m < rows; m += WG_K) {
                    const es::simd<float, 16> g = es::min(bd::slm_sum<RC, WG_K>(m, uint32_t(rg) * group), limit);
                    const es::simd<float, 16> u = es::max(
                        es::min(bd::slm_sum<RC, WG_K>(m, (uint32_t(rg) + 2u) * group), limit), -limit);
                    v3::store_hf16(A + size_t(r0 + m) * size_t(N) + n0, (g / (1.0f + es::exp(-g))) * u);
                }
            }
        };
        m16::park2<WG_K>(tid, g0, g1, 0u);
        m16::park2<WG_K>(tid, u0, u1, 2u * group);
        es::barrier();
        epilogue(0);
        es::barrier();
        m16::park2<WG_K>(tid, g2, g3a, 0u);
        m16::park2<WG_K>(tid, u2, u3, 2u * group);
        es::barrier();
        epilogue(2);
    }
};

// Wave-25P: load_g through one 2D message header per work-item. Base, extents and pitch are written once before the K
// loop and each load only updates block x / y; load_g rebuilds the whole header per load. Rows 8g..8g+7 are addressed
// on the full-height surface, so rows >= M still read as zero.
template <bool XHF>
using XMsg = esx::config_2d_mem_access<std::conditional_t<XHF, uint16_t, float>, 16, RC, 1>;
template <bool XHF>
ESIMD_INLINE XMsg<XHF> x_msg(const void* X, unsigned w, unsigned h, unsigned pitch) SYCL_ESIMD_FUNCTION {
    return XMsg<XHF>(static_cast<const std::conditional_t<XHF, uint16_t, float>*>(X), w, h, pitch, 0, 0);
}
template <bool XHF>
ESIMD_INLINE es::simd<hf, RC * 16> load_g_msg(XMsg<XHF>& msg, int g, int k) SYCL_ESIMD_FUNCTION {
    msg.set_x(k);
    msg.set_y(8 * g);
    if constexpr (XHF) {
        es::simd<uint16_t, RC * 16> raw = esx::lsc_load_2d<uint16_t, 16, RC, 1, false, false>(msg);
        return raw.template bit_cast_view<hf>();
    } else {
        const es::simd<float, RC * 16> xf = esx::lsc_load_2d<float, 16, RC, 1, false, false>(msg);
        return es::simd<hf, RC * 16>(es::min(es::max(xf, -65504.0f), 65504.0f));
    }
}

// Wave-25V: dual QKV only. Adjacent 16-column tiles share each X load and conversion.
// Both planes have a whole number of 32-column pairs. Keep the original 20-way K
// split and reuse the same 40 KiB SLM for the two reductions, in worker order.
template <bool XHF>
struct EsimdQ8PDualQkvM32Nt2Kernel : Props {
    const uint8_t *W0, *W1;
    const void* X;
    float *Y0, *Y1;
    int N0, N1, K, M;

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        namespace q8 = ::b70::q8p_dpas;
        constexpr int WK = 20;
        constexpr uint32_t group_bytes = WK * kAccBytes;
        es::slm_init<4u * group_bytes>();
        const int tid = int(it.get_local_id(1)), tile = 2 * int(it.get_group(0)), t0 = N0 / 16;
        const bool first = tile < t0;
        const int N = first ? N0 : N1, n0 = (first ? tile : tile - t0) * 16;
        const bd::Q8Plane pl = bd::q8_plane(first ? W0 : W1, N, K);
        const unsigned xw = unsigned(K) * v3::kXBytes<XHF> - 1u;
        XMsg<XHF> msg = x_msg<XHF>(X, xw, unsigned(M) - 1u, xw);
        using Acc = es::simd<float, RC * 16>;
        Acc a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0, b2 = 0, b3 = 0;
        #pragma nounroll
        for (int p = tid; p < K / 64; p += WK) {
            auto scales = [&](int col) SYCL_ESIMD_FUNCTION {
                return esx::lsc_load_2d<uint32_t, 1, 16, 1, true, false>(pl.d, pl.d_w, pl.w_h, pl.d_w, p, col);
            };
            const auto da = scales(n0), db = scales(n0 + 16);
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int k = p * 64 + j * 32;
                auto unpack = [&](int col, es::simd<uint32_t, 16> dp, es::simd<hf, 256>& lo,
                                  es::simd<hf, 256>& hi) SYCL_ESIMD_FUNCTION {
                    auto wt = esx::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(
                        pl.w, pl.w_w, pl.w_h, pl.w_w, k / 4, col);
                    es::simd<uint16_t, 16> d = dp >> unsigned(16 * j);
                    q8::unpack_q8_vnni_16(wt.template select<64, 1>(0), lo);
                    q8::unpack_q8_vnni_16(wt.template select<64, 1>(64), hi);
                    return es::simd<float, 16>(d.template bit_cast_view<hf>());
                };
                es::simd<hf, 256> al, ah, bl, bh;
                const auto sa = unpack(n0, da, al, ah), sb = unpack(n0 + 16, db, bl, bh);
                auto group = [&](int g, Acc& a, Acc& b) SYCL_ESIMD_FUNCTION {
                    const auto x0 = load_g_msg<XHF>(msg, g, k), x1 = load_g_msg<XHF>(msg, g, k + 16);
                    auto va = xmx::dpas<8, RC, float>(Acc(0.0f), al, x0);
                    va = xmx::dpas<8, RC, float>(va, ah, x1);
                    q8::scale_acc_rc<RC>(a, va, sa);
                    auto vb = xmx::dpas<8, RC, float>(Acc(0.0f), bl, x0);
                    vb = xmx::dpas<8, RC, float>(vb, bh, x1);
                    q8::scale_acc_rc<RC>(b, vb, sb);
                };
                group(0, a0, b0);
                group(1, a1, b1);
                group(2, a2, b2);
                if (M > 24) group(3, a3, b3);
            }
        }
        auto store = [&](int col) SYCL_ESIMD_FUNCTION {
            float* y = (first ? Y0 : Y1) + col;
            for (int g = 0; g < 4; ++g) {
                const int rows = M - 8 * g < 8 ? M - 8 * g : 8;
                for (int m = tid; m < rows; m += WK)
                    v3::store_row<RC, WK>(m, uint32_t(g) * group_bytes, y + size_t(8 * g) * N, nullptr, N);
            }
        };
        park4<WK>(tid, a0, a1, a2, a3, 0u);
        es::barrier();
        store(n0);
        es::barrier();
        park4<WK>(tid, b0, b1, b2, b3, 0u);
        es::barrier();
        store(n0 + 16);
    }
};

// One XMX-Q6_K 128-K half for all live row groups: M16's q6k_half2 per row group (the same tile loads, VNNI unpack,
// one DPAS from zero per 16 K and one FMA by int8 scale * d into acc, in the same quarter / j order).
template <bool XHF>
ESIMD_INLINE void q6k_half4(const uint8_t* tile, int h, XMsg<XHF>& msg, int kh, bool g3,
                            es::simd<float, RC * 16>& a0, es::simd<float, RC * 16>& a1,
                            es::simd<float, RC * 16>& a2, es::simd<float, RC * 16>& a3) SYCL_ESIMD_FUNCTION {
    namespace dk = ::b70::dense_kquant_iq4xs_dpas;
    namespace q8 = ::b70::q8p_dpas;
    const auto* dw = reinterpret_cast<const uint32_t*>(tile);
    auto du = dk::load_stream_cached<uint16_t, 16>(reinterpret_cast<const uint16_t*>(tile) + 3328u / 2u);
    const es::simd<float, 16> dv = es::simd<float, 16>(du.template bit_cast_view<hf>());
    auto ql_l0 = dk::load_stream_cached<uint32_t, 128>(dw + h * 256);
    auto ql_l1 = dk::load_stream_cached<uint32_t, 128>(dw + h * 256 + 128);
    auto qh_w = dk::load_stream_cached<uint32_t, 128>(dw + 2048u / 4u + h * 128);
    auto scw = dk::load_stream_cached<uint32_t, 32>(dw + 3072u / 4u + h * 32);
    es::simd<int8_t, 128> scb = scw.template bit_cast_view<int8_t>();
    auto quarter = [&](es::simd<uint32_t, 128>& ql, int off, int sc, int ls, int hs) SYCL_ESIMD_FUNCTION {
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int i = j * 64, k = kh + off + j * 16;
            es::simd<hf, 256> bw;
            dk::unpack_q6k_vnni_16(ql.template select<16, 1>(i), ql.template select<16, 1>(i + 16),
                                   ql.template select<16, 1>(i + 32), ql.template select<16, 1>(i + 48),
                                   qh_w.template select<16, 1>(i), qh_w.template select<16, 1>(i + 16),
                                   qh_w.template select<16, 1>(i + 32), qh_w.template select<16, 1>(i + 48), ls, hs, bw);
            const es::simd<float, 16> scale = es::simd<float, 16>(scb.template select<16, 4>(sc + j)) * dv;
            auto group = [&](int g, es::simd<float, RC * 16>& acc) SYCL_ESIMD_FUNCTION {
                const es::simd<hf, RC * 16> xa = load_g_msg<XHF>(msg, g, k);
                const auto d = xmx::dpas<8, RC, float>(es::simd<float, RC * 16>(0.0f), bw, xa);
                q8::scale_acc_rc<RC>(acc, d, scale);
            };
            group(0, a0);
            group(1, a1);
            group(2, a2);
            if (g3) group(3, a3);
        }
    };
    quarter(ql_l0,  0,  0, 0, 0);
    quarter(ql_l1, 32,  2, 0, 2);
    quarter(ql_l0, 64, 64, 4, 4);
    quarter(ql_l1, 96, 66, 4, 6);
}

// 4. XMX-Q6_K dual QKV: tiles [0, N0/16) of W0 -> Y0, then W1 -> Y1, blocks b = tid, tid + WK, ...
template <int WK, bool XHF>
struct EsimdQ6KXmxDualQkvM32Kernel : Props {
    const uint8_t *W0, *W1;
    const void* X;
    float *Y0, *Y1;
    int N0, N1, K, M;
    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<4u * uint32_t(WK) * kAccBytes>();
        const int tid = int(it.get_local_id(1)), tile = int(it.get_group(0)), t0 = N0 / 16, nb = K / 256;
        const bool first = tile < t0;
        const int tn = first ? tile : tile - t0, N = first ? N0 : N1;
        const uint8_t* band = (first ? W0 : W1) + size_t(tn) * size_t(nb) * bd::kQ6KTileBytes;
        const unsigned xw = unsigned(K) * v3::kXBytes<XHF> - 1u, xh = unsigned(M) - 1u;
        const bool g3 = M > 24;
        es::simd<float, RC * 16> a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        XMsg<XHF> msg = x_msg<XHF>(X, xw, xh, xw);
        const uint8_t* wt = band + size_t(tid) * bd::kQ6KTileBytes;
        #pragma nounroll
        for (int b = tid; b < nb; b += WK, wt += WK * bd::kQ6KTileBytes) {
            #pragma nounroll
            for (int h = 0; h < 2; ++h)
                q6k_half4<XHF>(wt, h, msg, b * 256 + h * 128, g3, a0, a1, a2, a3);
        }
        park4<WK>(tid, a0, a1, a2, a3, 0u);
        es::barrier();
        constexpr uint32_t group = uint32_t(WK) * kAccBytes;
        float* y = (first ? Y0 : Y1) + size_t(tn) * 16u;
        for (int g = 0; g < 4; ++g) {
            const int rows = M - 8 * g < 8 ? M - 8 * g : 8;
            for (int m = tid; m < rows; m += WK)
                v3::store_row<RC, WK>(m, uint32_t(g) * group, y + size_t(8 * g) * size_t(N), nullptr, size_t(N));
        }
    }
};

// 5. XMX-Q6_K wq_b + forward RoPE on the caller's per-row cos / sin table (M16's reduce_store_rope2 per group).
template <int WG_K, bool XHF>
struct EsimdQ6KXmxWqbRopeM32Kernel : Props {
    const uint8_t* W;
    const void* X;
    float* Y;
    const float* cs;
    int N, K, M;
    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        namespace ub = ::b70::dsv41_unsloth_bal;
        es::slm_init<4u * uint32_t(WG_K) * kAccBytes>();
        const int tid = int(it.get_local_id(1)), tile = int(it.get_group(0)), nb = K / 256;
        const uint8_t* band = W + size_t(tile) * size_t(nb) * bd::kQ6KTileBytes;
        const unsigned xw = unsigned(K) * v3::kXBytes<XHF> - 1u, xh = unsigned(M) - 1u;
        const bool g3 = M > 24;
        es::simd<float, RC * 16> a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        XMsg<XHF> msg = x_msg<XHF>(X, xw, xh, xw);
        const uint8_t* wt = band + size_t(tid) * bd::kQ6KTileBytes;
        #pragma nounroll
        for (int b = tid; b < nb; b += WG_K, wt += WG_K * bd::kQ6KTileBytes) {
            #pragma nounroll
            for (int h = 0; h < 2; ++h)
                q6k_half4<XHF>(wt, h, msg, b * 256 + h * 128, g3, a0, a1, a2, a3);
        }
        park4<WG_K>(tid, a0, a1, a2, a3, 0u);
        es::barrier();
        constexpr uint32_t group = uint32_t(WG_K) * kAccBytes;
        const int r = tile % (ub::kHeadDim / 16) - (ub::kHeadDim - ub::kRopeDim) / 16;
        const uint32_t zero = uint32_t(M) >> 31;
        float* y = Y + size_t(tile) * 16u;
        for (int g = 0; g < 4; ++g) {
            const int rows = M - 8 * g < 8 ? M - 8 * g : 8;
            for (int m = tid; m < rows; m += WG_K) {
                es::simd<float, 16> v = bd::slm_sum<RC, WG_K>(m, uint32_t(g) * group);
                if (r >= 0) v = bd::rope16(v, cs + size_t(8 * g + m) * ub::kCsPitch, r, zero);
                es::block_store<float, 16>(y + size_t(8 * g + m) * size_t(N), v);
            }
        }
    }
};

inline bool x_io_ok(const float* xf, const hf* xh, int K) noexcept {
    if ((!xf) == (!xh)) return false;
    return xf ? bd::x_ok(xf, K, K) : (aligned(xh, 64) && K % 32 == 0 && size_t(K) * 2u <= size_t(bd::kMaxExtent));
}
} // namespace detail

// Public guards and launchers. Exactly one of xf / xh is non-null.
// Single projection: W1 == nullptr, Y1 == nullptr, N1 == 0. Dual: both Q8_0_P with the same K split.
inline bool can_launch_q8p_gemm_m32(sycl::queue& q, uint32_t t0, const void* W0, uint32_t t1, const void* W1,
                                    const float* xf, const hf* xh, const float* Y0, const float* Y1, int M, int N0,
                                    int N1, int K) {
    using namespace detail;
    const bool dual = W1 != nullptr;
    if (!q.is_in_order() || t0 != GGML_Q8_0_P || !rows_ok(M) || !bd::dense_ok(N0, K) || !W0 || !Y0 ||
        dual != (Y1 != nullptr) || dual != (N1 != 0) || (dual && (t1 != GGML_Q8_0_P || !bd::dense_ok(N1, K))))
        return false;
    const int wk = q8p_wg_k(N0, K);
    if (!wk || (dual && q8p_wg_k(N1, K) != wk) || !x_io_ok(xf, xh, K)) return false;
    const void* x = xf ? static_cast<const void*>(xf) : static_cast<const void*>(xh);
    const size_t w0 = v3::q8p_plane_bytes(N0, K), w1 = dual ? v3::q8p_plane_bytes(N1, K) : 0u;
    const size_t xb = span(M, K, xf ? 4 : 2), y0 = span(M, N0, 4), y1 = dual ? span(M, N1, 4) : 0u;
    return aligned(W0, 64) && w0 % 64 == 0 && (!dual || (aligned(W1, 64) && w1 % 64 == 0)) &&
           bd::y_ok(Y0, N0, N0) && (!dual || bd::y_ok(Y1, N1, N1)) &&
           disjoint(Y0, y0, x, xb) && disjoint(Y0, y0, W0, w0) && disjoint(Y0, y0, W1, w1) &&
           disjoint(Y1, y1, x, xb) && disjoint(Y1, y1, W0, w0) && disjoint(Y1, y1, W1, w1) &&
           disjoint(Y0, y0, Y1, y1);
}

[[nodiscard]] inline bool try_launch_q8p_gemm_m32(sycl::queue& q, uint32_t t0, const void* W0, uint32_t t1,
                                                   const void* W1, const float* xf, const hf* xh, float* Y0, float* Y1,
                                                   int M, int N0, int N1, int K) {
    if (!can_launch_q8p_gemm_m32(q, t0, W0, t1, W1, xf, xh, Y0, Y1, M, N0, N1, K)) return false;
    using namespace detail;
    auto launch = [&]<int WK, bool XHF>() {
        const void* x = XHF ? static_cast<const void*>(xh) : static_cast<const void*>(xf);
        return q.parallel_for(m16::tile_range<WK>(size_t(N0 / 16 + N1 / 16)),
            EsimdQ8PDualGemmM32Kernel<WK, XHF>{{}, static_cast<const uint8_t*>(W0), static_cast<const uint8_t*>(W1),
                                               x, Y0, Y1, N0, N1, K, M});
    };
    auto by_split = [&]<bool XHF>() {
        switch (q8p_wg_k(N0, K)) {
            case 20: return launch.template operator()<20, XHF>();
            case 16: return launch.template operator()<16, XHF>();
            default: return launch.template operator()<4, XHF>();
        }
    };
    const sycl::event ev = xh ? by_split.template operator()<true>() : by_split.template operator()<false>();
    ::b70::prof_emit(ev);
    return true;
}

// wq_a + wkv on the residual (FP32, or its clamped RTE FP16 pack): the M16 dual-QKV guard (both splits 20).
inline bool can_launch_q8p_dual_qkv_m32(sycl::queue& q, uint32_t t0, uint32_t t1, const void* W0, const void* W1,
                                        const float* xf, const hf* xh, const float* Y0, const float* Y1, int M,
                                        int N0 = kQLora, int N1 = kKvDim, int K = kEmbd) {
    return W1 && detail::q8p_wg_k(N0, K) == 20 &&
           can_launch_q8p_gemm_m32(q, t0, W0, t1, W1, xf, xh, Y0, Y1, M, N0, N1, K);
}

[[nodiscard]] inline bool try_launch_q8p_dual_qkv_m32(sycl::queue& q, uint32_t t0, uint32_t t1, const void* W0,
                                                       const void* W1, const float* xf, const hf* xh, float* Y0,
                                                       float* Y1, int M, int N0 = kQLora, int N1 = kKvDim,
                                                       int K = kEmbd, bool nt2 = false) {
    if (!can_launch_q8p_dual_qkv_m32(q, t0, t1, W0, W1, xf, xh, Y0, Y1, M, N0, N1, K)) return false;
    if (!nt2 || N0 != kQLora || N1 != kKvDim || K != kEmbd)
        return try_launch_q8p_gemm_m32(q, t0, W0, t1, W1, xf, xh, Y0, Y1, M, N0, N1, K);
    auto launch = [&]<bool XHF>() {
        const void* x = XHF ? static_cast<const void*>(xh) : static_cast<const void*>(xf);
        return q.parallel_for(detail::m16::tile_range<20>((kQLora + kKvDim) / 32),
            detail::EsimdQ8PDualQkvM32Nt2Kernel<XHF>{{}, static_cast<const uint8_t*>(W0),
                static_cast<const uint8_t*>(W1), x, Y0, Y1, N0, N1, K, M});
    };
    ::b70::prof_emit(xh ? launch.template operator()<true>() : launch.template operator()<false>());
    return true;
}

inline bool can_launch_q8p_dual_shexp_swiglu_m32_hf(sycl::queue& q, uint32_t tg, uint32_t tu, const void* Wg,
                                                    const void* Wu, const float* xf, const hf* xh, const hf* A,
                                                    float limit, int M, int N = kFf, int K = kEmbd) {
    using namespace detail;
    if (!q.is_in_order() || tg != GGML_Q8_0_P || tu != GGML_Q8_0_P || !rows_ok(M) || !bd::dense_ok(N, K) ||
        q8p_wg_k(N, K) != 20 || !(limit > 0.0f) || !(limit <= 3.0e38f) || !x_io_ok(xf, xh, K)) return false;
    const void* X = xf ? static_cast<const void*>(xf) : static_cast<const void*>(xh);
    const size_t w = v3::q8p_plane_bytes(N, K), a = span(M, N, 2), x = span(M, K, xf ? 4 : 2);
    return aligned(Wg, 64) && aligned(Wu, 64) && w % 64 == 0 && aligned(A, 64) &&
           disjoint(A, a, X, x) && disjoint(A, a, Wg, w) && disjoint(A, a, Wu, w);
}

[[nodiscard]] inline bool try_launch_q8p_dual_shexp_swiglu_m32_hf(sycl::queue& q, uint32_t tg, uint32_t tu,
                                                                   const void* Wg, const void* Wu, const float* xf,
                                                                   const hf* xh, hf* A, float limit, int M,
                                                                   int N = kFf, int K = kEmbd) {
    if (!can_launch_q8p_dual_shexp_swiglu_m32_hf(q, tg, tu, Wg, Wu, xf, xh, A, limit, M, N, K)) return false;
    using namespace detail;
    auto launch = [&]<bool XHF>() {
        const void* x = XHF ? static_cast<const void*>(xh) : static_cast<const void*>(xf);
        return q.parallel_for(m16::tile_range<20>(size_t(N / 16)),
            EsimdQ8PDualShexpSwigluM32HfKernel<20, XHF>{{}, static_cast<const uint8_t*>(Wg),
                                                        static_cast<const uint8_t*>(Wu), x, A, limit, N, K, M});
    };
    const sycl::event ev = xh ? launch.template operator()<true>() : launch.template operator()<false>();
    ::b70::prof_emit(ev);
    return true;
}

// XMX-Q6_K wq_a + wkv: the M16 guard (both splits 4) at 17..32 rows, FP32 or FP16 X.
inline bool can_launch_q6k_xmx_dual_qkv_m32(sycl::queue& q, uint32_t t0, uint32_t t1, const void* W0, const void* W1,
                                            const float* xf, const hf* xh, const float* Y0, const float* Y1, int M,
                                            int N0 = kQLora, int N1 = kKvDim, int K = kEmbd) {
    using namespace detail;
    namespace dk = ::b70::dense_kquant_iq4xs_dpas;
    if (!q.is_in_order() || t0 != GGML_Q6_K || t1 != GGML_Q6_K || !rows_ok(M) || !bd::dense_ok(N0, K) ||
        !bd::dense_ok(N1, K) || v3::q6k_wg_k(N0, K) != 4 || v3::q6k_wg_k(N1, K) != 4 || !x_io_ok(xf, xh, K) ||
        !dk::is_dense_dpas_eligible(GGML_Q6_K, W0, N0, K) || !dk::is_dense_dpas_eligible(GGML_Q6_K, W1, N1, K))
        return false;
    const void* x = xf ? static_cast<const void*>(xf) : static_cast<const void*>(xh);
    const size_t w0 = v3::q6k_plane_bytes(N0, K), w1 = v3::q6k_plane_bytes(N1, K);
    const size_t y0 = span(M, N0, 4), y1 = span(M, N1, 4), xb = span(M, K, xf ? 4 : 2);
    return bd::y_ok(Y0, N0, N0) && bd::y_ok(Y1, N1, N1) && disjoint(Y0, y0, Y1, y1) && disjoint(Y0, y0, x, xb) &&
           disjoint(Y1, y1, x, xb) && disjoint(Y0, y0, W0, w0) && disjoint(Y0, y0, W1, w1) &&
           disjoint(Y1, y1, W0, w0) && disjoint(Y1, y1, W1, w1);
}

[[nodiscard]] inline bool try_launch_q6k_xmx_dual_qkv_m32(sycl::queue& q, uint32_t t0, uint32_t t1, const void* W0,
                                                           const void* W1, const float* xf, const hf* xh, float* Y0,
                                                           float* Y1, int M, int N0 = kQLora, int N1 = kKvDim,
                                                           int K = kEmbd) {
    if (!can_launch_q6k_xmx_dual_qkv_m32(q, t0, t1, W0, W1, xf, xh, Y0, Y1, M, N0, N1, K)) return false;
    using namespace detail;
    auto launch = [&]<bool XHF>() {
        const void* x = XHF ? static_cast<const void*>(xh) : static_cast<const void*>(xf);
        return q.parallel_for(m16::tile_range<4>(size_t(N0 / 16 + N1 / 16)),
            EsimdQ6KXmxDualQkvM32Kernel<4, XHF>{{}, static_cast<const uint8_t*>(W0), static_cast<const uint8_t*>(W1),
                                                x, Y0, Y1, N0, N1, K, M});
    };
    const sycl::event ev = xh ? launch.template operator()<true>() : launch.template operator()<false>();
    ::b70::prof_emit(ev);
    return true;
}

// XMX-Q6_K wq_b + RoPE: the M16 guard (split 2) at 17..32 rows; builds the [M, 64] cos / sin table at cs first.
inline bool can_launch_q6k_xmx_wqb_rope_m32(sycl::queue& q, uint32_t wtype, const void* W, const float* xf,
                                            const hf* xh, const float* Y, const float* cs, int M, int pos0, int ratio,
                                            int N, int K, const int32_t* pos_dev = nullptr) {
    using namespace detail;
    namespace ub = ::b70::dsv41_unsloth_bal;
    if (!q.is_in_order() || wtype != GGML_Q6_K || !rows_ok(M) || bd::q6k_wg_k(N, K, M) != 2 ||
        bd::q6k_wg_k(N, K, 16) != 2 || !ub::valid_rope_args(pos0, M, ratio) || N % ub::kHeadDim ||
        !bd::dense_ok(N, K) || !aligned(cs, 64) || !x_io_ok(xf, xh, K) ||
        !::b70::dense_kquant_iq4xs_dpas::is_dense_dpas_eligible(GGML_Q6_K, W, N, K))
        return false;
    const void* x = xf ? static_cast<const void*>(xf) : static_cast<const void*>(xh);
    const size_t wb = v3::q6k_plane_bytes(N, K), y = span(M, N, 4), xb = span(M, K, xf ? 4 : 2);
    const size_t c = ub::rope_cs_floats(M) * sizeof(float), p = size_t(M) * sizeof(int32_t);
    if (pos_dev && (!aligned(pos_dev, 4) || !disjoint(Y, y, pos_dev, p) || !disjoint(cs, c, pos_dev, p))) return false;
    return bd::y_ok(Y, N, N) && disjoint(Y, y, x, xb) && disjoint(Y, y, W, wb) && disjoint(Y, y, cs, c) &&
           disjoint(cs, c, x, xb) && disjoint(cs, c, W, wb);
}

[[nodiscard]] inline bool try_launch_q6k_xmx_wqb_rope_m32(sycl::queue& q, uint32_t wtype, const void* W,
                                                           const float* xf, const hf* xh, float* Y, float* cs, int M,
                                                           int pos0, int ratio, int N, int K,
                                                           const int32_t* pos_dev = nullptr) {
    if (!can_launch_q6k_xmx_wqb_rope_m32(q, wtype, W, xf, xh, Y, cs, M, pos0, ratio, N, K, pos_dev)) return false;
    using namespace detail;
    if (!::b70::dsv41_unsloth_bal::try_launch_rope_cs_table(q, cs, pos0, M, ratio, pos_dev)) return false;
    auto launch = [&]<bool XHF>() {
        const void* x = XHF ? static_cast<const void*>(xh) : static_cast<const void*>(xf);
        return q.parallel_for(m16::tile_range<2>(size_t(N / 16)),
            EsimdQ6KXmxWqbRopeM32Kernel<2, XHF>{{}, static_cast<const uint8_t*>(W), x, Y, cs, N, K, M});
    };
    const sycl::event ev = xh ? launch.template operator()<true>() : launch.template operator()<false>();
    ::b70::prof_emit(ev);
    return true;
}

} // namespace b70::dsv41_unsloth_bal_m32
#endif
