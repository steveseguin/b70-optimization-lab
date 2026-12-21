#pragma once
// Wave-25E Track B: Balanced Unsloth DeepSeek-V4.1-Flash-1214 dense M = 9..16.
//
// Two independent RC=8 row groups share every weight load and VNNI dequant in registers. The low group handles rows
// 0..7; the high group starts at row 8 and uses a shortened 2D surface for M < 16, so OOB rows read as zero and are
// never stored. DPAS chunks, Q8/Q6 scale FMAs, K splits, FP16 clamps and left-to-right SLM reductions are identical
// to the shipped M=8 kernels. SwiGLU uses the W21T/V3 es::exp sequence and is checked at zero FP16 ULP.
//
// This header only reuses deepseek41_unsloth_bal_decode.hpp and deepseek41_unsloth_bal_wo_sh_v3.hpp; neither is
// modified. All launchers require an in-order queue. B70_SHARED_HOST_ONLY and B70_XE_LPG stubs decline cleanly.

#include "deepseek41_unsloth_bal_wo_sh_v3.hpp"

namespace b70::dsv41_unsloth_bal_m16 {

inline constexpr int kEmbd = 5120, kQLora = 1280, kKvDim = 512, kFf = 2304;
inline constexpr int kOGroups = 8, kOLora = 1024, kOGroupIn = 4096;
inline constexpr int kQDim = kOGroups * kOGroupIn, kOCat = kOGroups * kOLora;
inline constexpr int kMaxRows = 16;

#ifdef B70_SHARED_HOST_ONLY
template <class Queue, class... A> inline bool can_launch_q8p_strided_wo_a_m16_hf(const Queue&, A...) { return false; }
template <class Queue, class... A> inline bool try_launch_q8p_strided_wo_a_m16_hf(Queue&, A...) { return false; }
template <class Queue, class... A> inline bool can_launch_q6k_xmx_strided_wo_a_m16_hf(const Queue&, A...) { return false; }
template <class Queue, class... A> inline bool try_launch_q6k_xmx_strided_wo_a_m16_hf(Queue&, A...) { return false; }
template <class Queue, class... A> inline bool can_launch_q8p_gemm_m16_nt2(const Queue&, A...) { return false; }
template <class Queue, class... A> inline bool try_launch_q8p_gemm_m16_nt2(Queue&, A...) { return false; }
template <class Queue, class... A> inline bool can_launch_q6k_xmx_gemm_m16_nt1(const Queue&, A...) { return false; }
template <class Queue, class... A> inline bool try_launch_q6k_xmx_gemm_m16_nt1(Queue&, A...) { return false; }
template <class Queue, class... A> inline bool can_launch_q8p_dual_qkv_m16(const Queue&, A...) { return false; }
template <class Queue, class... A> inline bool try_launch_q8p_dual_qkv_m16(Queue&, A...) { return false; }
template <class Queue, class... A> inline bool can_launch_q6k_xmx_dual_qkv_m16(const Queue&, A...) { return false; }
template <class Queue, class... A> inline bool try_launch_q6k_xmx_dual_qkv_m16(Queue&, A...) { return false; }
template <class Queue, class... A> inline bool can_launch_q8p_wqb_rope_m16(const Queue&, A...) { return false; }
template <class Queue, class... A> inline bool try_launch_q8p_wqb_rope_m16(Queue&, A...) { return false; }
template <class Queue, class... A> inline bool can_launch_q6k_xmx_wqb_rope_m16(const Queue&, A...) { return false; }
template <class Queue, class... A> inline bool try_launch_q6k_xmx_wqb_rope_m16(Queue&, A...) { return false; }
template <class Queue, class... A> inline bool can_launch_q8p_dual_shexp_swiglu_m16_hf(const Queue&, A...) { return false; }
template <class Queue, class... A> inline bool try_launch_q8p_dual_shexp_swiglu_m16_hf(Queue&, A...) { return false; }
} // namespace b70::dsv41_unsloth_bal_m16
#else

namespace es = sycl::ext::intel::esimd;
namespace esx = sycl::ext::intel::experimental::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
using hf = sycl::half;

#ifndef B70_XE_LPG
namespace detail {
namespace bd = ::b70::dsv41_unsloth_bal::detail;
namespace v3 = ::b70::dsv41_unsloth_bal_v3::detail;

struct Props : bd::Props {};

inline constexpr int RC = 8;
inline constexpr uint32_t kAccBytes = RC * 16 * sizeof(float);
inline bool rows_ok(int M) noexcept { return M >= 9 && M <= kMaxRows; }
inline size_t span(int M, int pitch, size_t elem) noexcept { return size_t(M) * size_t(pitch) * elem; }
inline bool aligned(const void* p, uintptr_t a) noexcept { return bd::aligned(p, a); }
inline bool disjoint(const void* a, size_t an, const void* b, size_t bn) noexcept {
    return !a || !b || bd::disjoint(a, an, b, bn);
}
inline int q8p_wg_k(int N, int K) noexcept { return v3::q8p_wg_k(N, K); }
inline int q6k_wg_k(int N, int K) noexcept { return v3::q6k_wg_k(N, K); }
inline int q6k_wo_a_wg_k(int N, int K) noexcept { return v3::q6k_wo_a_wg_k(N, K); }

// Load two RC=8 activation groups. pitch is the surface pitch minus one; h is the full logical height minus one.
template <bool XHF>
ESIMD_INLINE void load_x2(const void* X, unsigned w, unsigned h, unsigned pitch, int k,
                          es::simd<hf, RC * 16>& lo, es::simd<hf, RC * 16>& hi) SYCL_ESIMD_FUNCTION {
    lo = v3::load_x<RC, XHF>(X, w, h, pitch, k);
    const auto* bytes = static_cast<const uint8_t*>(X);
    hi = v3::load_x<RC, XHF>(bytes + 8u * (size_t(pitch) + 1u), w, h - 8u, pitch, k);
}

// Share each 32-K unpack across both row groups. NT2 and SwiGLU consume
// both projections before advancing K so only four activation tiles stay live.
ESIMD_INLINE void q8p_block2(
        const bd::Q8Plane& pl, int p, int n0, int j,
        const es::simd<hf, RC * 16>& al0, const es::simd<hf, RC * 16>& al1,
        const es::simd<hf, RC * 16>& ah0, const es::simd<hf, RC * 16>& ah1,
        es::simd<float, RC * 16>& accl, es::simd<float, RC * 16>& acch) SYCL_ESIMD_FUNCTION {
    namespace q8 = ::b70::q8p_dpas;
    const es::simd<uint32_t, 16> dp = esx::lsc_load_2d<uint32_t, 1, 16, 1, true, false>(
        pl.d, pl.d_w, pl.w_h, pl.d_w, p, n0);
    es::simd<uint32_t, 128> wt = esx::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(
        pl.w, pl.w_w, pl.w_h, pl.w_w, (p * 2 + j) * 8, n0);
    es::simd<uint16_t, 16> du = dp >> unsigned(16 * j);
    const es::simd<float, 16> scale = es::simd<float, 16>(du.template bit_cast_view<hf>());
    es::simd<hf, 256> bw;
    q8::unpack_q8_vnni_16(wt.template select<64, 1>(0), bw);
    const es::simd<float, RC * 16> zero(0.0f);
    auto sl = xmx::dpas<8, RC, float>(zero, bw, al0);
    auto sh = xmx::dpas<8, RC, float>(zero, bw, ah0);
    q8::unpack_q8_vnni_16(wt.template select<64, 1>(64), bw);
    sl = xmx::dpas<8, RC, float>(sl, bw, al1);
    sh = xmx::dpas<8, RC, float>(sh, bw, ah1);
    q8::scale_acc_rc<RC>(accl, sl, scale);
    q8::scale_acc_rc<RC>(acch, sh, scale);
}

ESIMD_INLINE void q8p_pair2(
        const bd::Q8Plane& pl, int p, int n0,
        const es::simd<hf, RC * 16>& al0, const es::simd<hf, RC * 16>& al1,
        const es::simd<hf, RC * 16>& al2, const es::simd<hf, RC * 16>& al3,
        const es::simd<hf, RC * 16>& ah0, const es::simd<hf, RC * 16>& ah1,
        const es::simd<hf, RC * 16>& ah2, const es::simd<hf, RC * 16>& ah3,
        es::simd<float, RC * 16>& accl, es::simd<float, RC * 16>& acch) SYCL_ESIMD_FUNCTION {
    q8p_block2(pl, p, n0, 0, al0, al1, ah0, ah1, accl, acch);
    q8p_block2(pl, p, n0, 1, al2, al3, ah2, ah3, accl, acch);
}

// One XMX-Q6_K 128-K half, with all weight loads and VNNI dequant shared by both row groups.
template <bool XHF>
ESIMD_INLINE void q6k_half2(
        const uint8_t* tile, int h, const void* x, unsigned w, unsigned height, unsigned pitch, int kh,
        es::simd<float, RC * 16>& accl, es::simd<float, RC * 16>& acch) SYCL_ESIMD_FUNCTION {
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

    // Consume each 16-K DPAS result before loading the next pair of activations.
    // The two FMAs in each quarter must stay in the original scale order.
    auto quarter = [&](es::simd<uint32_t, 128>& ql, int off, int sc, int ls, int hs) SYCL_ESIMD_FUNCTION {
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            es::simd<hf, RC * 16> al, ah;
            load_x2<XHF>(x, w, height, pitch, kh + off + j * 16, al, ah);
            const int i = j * 64;
            es::simd<hf, 256> bw;
            dk::unpack_q6k_vnni_16(ql.template select<16, 1>(i), ql.template select<16, 1>(i + 16),
                                   ql.template select<16, 1>(i + 32), ql.template select<16, 1>(i + 48),
                                   qh_w.template select<16, 1>(i), qh_w.template select<16, 1>(i + 16),
                                   qh_w.template select<16, 1>(i + 32), qh_w.template select<16, 1>(i + 48), ls, hs, bw);
            const es::simd<float, RC * 16> zero(0.0f);
            const auto dl = xmx::dpas<8, RC, float>(zero, bw, al);
            const auto dh = xmx::dpas<8, RC, float>(zero, bw, ah);
            const es::simd<float, 16> scale = es::simd<float, 16>(scb.template select<16, 4>(sc + j)) * dv;
            q8::scale_acc_rc<RC>(accl, dl, scale);
            q8::scale_acc_rc<RC>(acch, dh, scale);
        }
    };
    quarter(ql_l0,  0,  0, 0, 0);
    quarter(ql_l1, 32,  2, 0, 2);
    quarter(ql_l0, 64, 64, 4, 4);
    quarter(ql_l1, 96, 66, 4, 6);
}

template <int WG_K>
inline sycl::nd_range<2> tile_range(size_t groups) {
    return sycl::nd_range<2>(sycl::range<2>(groups, size_t(WG_K)), sycl::range<2>(1u, size_t(WG_K)));
}

template <int WG_K>
ESIMD_INLINE void park2(int tid, es::simd<float, RC * 16>& lo, es::simd<float, RC * 16>& hi,
                        uint32_t base = 0u) SYCL_ESIMD_FUNCTION {
    bd::slm_park<RC>(tid, lo, base);
    bd::slm_park<RC>(tid, hi, base + uint32_t(WG_K) * kAccBytes);
}

template <int WG_K>
ESIMD_INLINE void reduce_store2(int tid, int M, float* y, hf* yh, size_t pitch,
                                uint32_t base = 0u) SYCL_ESIMD_FUNCTION {
    constexpr uint32_t group = uint32_t(WG_K) * kAccBytes;
    for (int m = tid; m < 8; m += WG_K)
        v3::store_row<RC, WG_K>(m, base, y, yh, pitch);
    for (int m = tid; m < M - 8; m += WG_K) {
        v3::store_row<RC, WG_K>(m, base + group, y ? y + 8 * pitch : nullptr,
                                yh ? yh + 8 * pitch : nullptr, pitch);
    }
}

template <int WG_K>
ESIMD_INLINE void reduce_store_nt2(int tid, int M, float* y, hf* yh, size_t pitch) SYCL_ESIMD_FUNCTION {
    constexpr uint32_t pair = 2u * uint32_t(WG_K) * kAccBytes;
    for (int nt = 0; nt < 2; ++nt) {
        reduce_store2<WG_K>(tid, M, y ? y + nt * 16 : nullptr, yh ? yh + nt * 16 : nullptr,
                            pitch, uint32_t(nt) * pair);
    }
}

template <int WG_K>
ESIMD_INLINE void reduce_store_rope2(int tid, int M, int tile, float* y, size_t pitch,
                                     const float* cs) SYCL_ESIMD_FUNCTION {
    constexpr uint32_t group = uint32_t(WG_K) * kAccBytes;
    const int r = tile % (::b70::dsv41_unsloth_bal::kHeadDim / 16) -
                  (::b70::dsv41_unsloth_bal::kHeadDim - ::b70::dsv41_unsloth_bal::kRopeDim) / 16;
    const uint32_t zero = uint32_t(M) >> 31;
    for (int rg = 0; rg < 2; ++rg) {
        const int rows = rg ? M - 8 : 8;
        for (int m = tid; m < rows; m += WG_K) {
            es::simd<float, 16> v = bd::slm_sum<RC, WG_K>(m, uint32_t(rg) * group);
            if (r >= 0) v = bd::rope16(v, cs + size_t(rg * 8 + m) * ::b70::dsv41_unsloth_bal::kCsPitch, r, zero);
            es::block_store<float, 16>(y + size_t(rg * 8 + m) * pitch, v);
        }
    }
}

// 1. Eight grouped Q8_0_P wo_a projections, FP32 or FP16 X and FP32 and/or FP16 Y.
template <int WG_K, bool XHF>
struct EsimdQ8PStridedWoAM16HfKernel : Props {
    const uint8_t* W;
    const void* X;
    float* Y;
    hf* Yh;
    size_t plane_bytes;
    int N, K, M, G;
    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<2u * uint32_t(WG_K) * kAccBytes>();
        const int tid = int(it.get_local_id(1));
        const int tiles = N / 16, tile = int(it.get_group(0));
        const int g = tile / tiles, n0 = (tile - g * tiles) * 16;
        const bd::Q8Plane pl = bd::q8_plane(W + size_t(g) * plane_bytes, N, K);
        const uint8_t* xg = static_cast<const uint8_t*>(X) + size_t(g) * size_t(K) * v3::kXBytes<XHF>;
        const unsigned xw = unsigned(K) * v3::kXBytes<XHF> - 1u, xh = unsigned(M) - 1u;
        const unsigned xp = unsigned(G * K) * v3::kXBytes<XHF> - 1u;
        es::simd<float, RC * 16> accl = 0.0f, acch = 0.0f;
        #pragma nounroll
        for (int p = tid; p < K / 64; p += WG_K) {
            const int k0 = p * 64;
            es::simd<hf, RC * 16> al0, al1, al2, al3, ah0, ah1, ah2, ah3;
            load_x2<XHF>(xg, xw, xh, xp, k0 + 0, al0, ah0);
            load_x2<XHF>(xg, xw, xh, xp, k0 + 16, al1, ah1);
            load_x2<XHF>(xg, xw, xh, xp, k0 + 32, al2, ah2);
            load_x2<XHF>(xg, xw, xh, xp, k0 + 48, al3, ah3);
            q8p_pair2(pl, p, n0, al0, al1, al2, al3, ah0, ah1, ah2, ah3, accl, acch);
        }
        park2<WG_K>(tid, accl, acch);
        es::barrier();
        const size_t off = size_t(g) * size_t(N) + size_t(n0), pitch = size_t(G) * size_t(N);
        reduce_store2<WG_K>(tid, M, Y ? Y + off : nullptr, Yh ? Yh + off : nullptr, pitch);
    }
};

// 2. Eight grouped XMX-Q6_K wo_a projections, FP32 or FP16 X and FP32 and/or FP16 Y.
template <int WG_K, bool XHF>
struct EsimdQ6KXmxStridedWoAM16HfKernel : Props {
    const uint8_t* W;
    const void* X;
    float* Y;
    hf* Yh;
    size_t plane_bytes;
    int N, K, M, G;
    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<2u * uint32_t(WG_K) * kAccBytes>();
        const int tid = int(it.get_local_id(1));
        const int tiles = N / 16, tile = int(it.get_group(0));
        const int g = tile / tiles, tn = tile - g * tiles, nb = K / 256;
        const uint8_t* band = W + size_t(g) * plane_bytes + size_t(tn) * size_t(nb) * bd::kQ6KTileBytes;
        const uint8_t* xg = static_cast<const uint8_t*>(X) + size_t(g) * size_t(K) * v3::kXBytes<XHF>;
        const unsigned xw = unsigned(K) * v3::kXBytes<XHF> - 1u, xh = unsigned(M) - 1u;
        const unsigned xp = unsigned(G * K) * v3::kXBytes<XHF> - 1u;
        es::simd<float, RC * 16> accl = 0.0f, acch = 0.0f;
        #pragma nounroll
        for (int base = 0; base < nb; base += WG_K) {
            const int b = base + tid;
            if (b < nb) {
                #pragma nounroll
                for (int h = 0; h < 2; ++h) {
                    const int kh = b * 256 + h * 128;
                    q6k_half2<XHF>(band + size_t(b) * bd::kQ6KTileBytes, h,
                                    xg, xw, xh, xp, kh, accl, acch);
                }
            }
        }
        park2<WG_K>(tid, accl, acch);
        es::barrier();
        const size_t off = size_t(g) * size_t(N) + size_t(tn) * 16u, pitch = size_t(G) * size_t(N);
        reduce_store2<WG_K>(tid, M, Y ? Y + off : nullptr, Yh ? Yh + off : nullptr, pitch);
    }
};

// 3. Q8_0_P N_TILES=2 GEMM; four accumulators are [N tile][row group].
template <int WG_K, bool XHF>
struct EsimdQ8PGemmM16Nt2Kernel : Props {
    const uint8_t* W;
    const void* X;
    float* Y;
    hf* Yh;
    int N, K, M;
    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<4u * uint32_t(WG_K) * kAccBytes>();
        const int tid = int(it.get_local_id(1)), n0 = int(it.get_group(0)) * 32;
        const bd::Q8Plane pl = bd::q8_plane(W, N, K);
        const unsigned xw = unsigned(K) * v3::kXBytes<XHF> - 1u, xh = unsigned(M) - 1u;
        es::simd<float, RC * 16> a0l = 0.0f, a0h = 0.0f, a1l = 0.0f, a1h = 0.0f;
        #pragma nounroll
        for (int p = tid; p < K / 64; p += WG_K) {
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int k0 = p * 64 + j * 32;
                es::simd<hf, RC * 16> al0, al1, ah0, ah1;
                load_x2<XHF>(X, xw, xh, xw, k0, al0, ah0);
                load_x2<XHF>(X, xw, xh, xw, k0 + 16, al1, ah1);
                q8p_block2(pl, p, n0, j, al0, al1, ah0, ah1, a0l, a0h);
                q8p_block2(pl, p, n0 + 16, j, al0, al1, ah0, ah1, a1l, a1h);
            }
        }
        constexpr uint32_t group = uint32_t(WG_K) * kAccBytes;
        park2<WG_K>(tid, a0l, a0h, 0u);
        park2<WG_K>(tid, a1l, a1h, 2u * group);
        es::barrier();
        reduce_store_nt2<WG_K>(tid, M, Y ? Y + n0 : nullptr, Yh ? Yh + n0 : nullptr, size_t(N));
    }
};

// 4. XMX-Q6_K N_TILES=1 GEMM.
template <int WG_K, bool XHF>
struct EsimdQ6KXmxGemmM16Nt1Kernel : Props {
    const uint8_t* W;
    const void* X;
    float* Y;
    int N, K, M;
    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<2u * uint32_t(WG_K) * kAccBytes>();
        const int tid = int(it.get_local_id(1)), t0 = int(it.get_group(0)), nb = K / 256;
        const uint8_t* band0 = W + size_t(t0) * size_t(nb) * bd::kQ6KTileBytes;
        const unsigned xw = unsigned(K) * v3::kXBytes<XHF> - 1u, xh = unsigned(M) - 1u;
        es::simd<float, RC * 16> a0l = 0.0f, a0h = 0.0f;
        #pragma nounroll
        for (int base = 0; base < nb; base += WG_K) {
            const int b = base + tid;
            if (b < nb) {
                #pragma nounroll
                for (int h = 0; h < 2; ++h) {
                    const int kh = b * 256 + h * 128;
                    q6k_half2<XHF>(band0 + size_t(b) * bd::kQ6KTileBytes, h,
                                    X, xw, xh, xw, kh, a0l, a0h);
                }
            }
        }
        park2<WG_K>(tid, a0l, a0h);
        es::barrier();
        reduce_store2<WG_K>(tid, M, Y + size_t(t0) * 16u, nullptr, size_t(N));
    }
};

// 5. Q8_0_P dual QKV on shared X.
template <int WG_K>
struct EsimdQ8PDualQkvM16Kernel : Props {
    const uint8_t *W0, *W1;
    const float* X;
    float *Y0, *Y1;
    int N0, N1, K, M;
    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<2u * uint32_t(WG_K) * kAccBytes>();
        const int tid = int(it.get_local_id(1)), tile = int(it.get_group(0)), t0 = N0 / 16;
        const bool first = tile < t0;
        const int N = first ? N0 : N1, n0 = (first ? tile : tile - t0) * 16;
        const bd::Q8Plane pl = bd::q8_plane(first ? W0 : W1, N, K);
        const unsigned xw = unsigned(K) * 4u - 1u, xh = unsigned(M) - 1u;
        es::simd<float, RC * 16> accl = 0.0f, acch = 0.0f;
        #pragma nounroll
        for (int p = tid; p < K / 64; p += WG_K) {
            const int k0 = p * 64;
            es::simd<hf, RC * 16> al0, al1, al2, al3, ah0, ah1, ah2, ah3;
            load_x2<false>(X, xw, xh, xw, k0 + 0, al0, ah0);
            load_x2<false>(X, xw, xh, xw, k0 + 16, al1, ah1);
            load_x2<false>(X, xw, xh, xw, k0 + 32, al2, ah2);
            load_x2<false>(X, xw, xh, xw, k0 + 48, al3, ah3);
            q8p_pair2(pl, p, n0, al0, al1, al2, al3, ah0, ah1, ah2, ah3, accl, acch);
        }
        park2<WG_K>(tid, accl, acch);
        es::barrier();
        reduce_store2<WG_K>(tid, M, (first ? Y0 : Y1) + n0, nullptr, size_t(N));
    }
};

// 6. XMX-Q6_K dual QKV on shared X.
template <int WK0, int WK1>
struct EsimdQ6KXmxDualQkvM16Kernel : Props {
    static constexpr int WK = WK0 > WK1 ? WK0 : WK1;
    const uint8_t *W0, *W1;
    const float* X;
    float *Y0, *Y1;
    int N0, N1, K, M;
    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<2u * uint32_t(WK) * kAccBytes>();
        const int tid = int(it.get_local_id(1)), tile = int(it.get_group(0)), t0 = N0 / 16, nb = K / 256;
        const bool first = tile < t0;
        const int tn = first ? tile : tile - t0, wk = first ? WK0 : WK1;
        const uint8_t* band = (first ? W0 : W1) + size_t(tn) * size_t(nb) * bd::kQ6KTileBytes;
        const unsigned xw = unsigned(K) * 4u - 1u, xh = unsigned(M) - 1u;
        es::simd<float, RC * 16> accl = 0.0f, acch = 0.0f;
        if (tid < wk) {
            #pragma nounroll
            for (int b = tid; b < nb; b += wk) {
                #pragma nounroll
                for (int h = 0; h < 2; ++h) {
                    const int kh = b * 256 + h * 128;
                    q6k_half2<false>(band + size_t(b) * bd::kQ6KTileBytes, h,
                                    X, xw, xh, xw, kh, accl, acch);
                }
            }
        }
        park2<WK>(tid, accl, acch);
        es::barrier();
        float* y = (first ? Y0 : Y1) + size_t(tn) * 16u;
        const int pitch = first ? N0 : N1;
        constexpr uint32_t group = uint32_t(WK) * kAccBytes;
        for (int rg = 0; rg < 2; ++rg) {
            const int rows = rg ? M - 8 : 8;
            for (int m = tid; m < rows; m += WK) {
                const es::simd<float, 16> v = first ? bd::slm_sum<RC, WK0>(m, uint32_t(rg) * group)
                                                    : bd::slm_sum<RC, WK1>(m, uint32_t(rg) * group);
                es::block_store<float, 16>(y + size_t(rg * 8 + m) * size_t(pitch), v);
            }
        }
    }
};

// 7/8. wq_b plus forward RoPE. The caller fills the same shipped cos/sin table first.
template <int WG_K>
struct EsimdQ8PWqbRopeM16Kernel : Props {
    const uint8_t* W;
    const float* X;
    float* Y;
    const float* cs;
    int N, K, M;
    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<2u * uint32_t(WG_K) * kAccBytes>();
        const int tid = int(it.get_local_id(1)), tile = int(it.get_group(0)), n0 = tile * 16;
        const bd::Q8Plane pl = bd::q8_plane(W, N, K);
        const unsigned xw = unsigned(K) * 4u - 1u, xh = unsigned(M) - 1u;
        es::simd<float, RC * 16> accl = 0.0f, acch = 0.0f;
        #pragma nounroll
        for (int p = tid; p < K / 64; p += WG_K) {
            const int k0 = p * 64;
            es::simd<hf, RC * 16> al0, al1, al2, al3, ah0, ah1, ah2, ah3;
            load_x2<false>(X, xw, xh, xw, k0 + 0, al0, ah0);
            load_x2<false>(X, xw, xh, xw, k0 + 16, al1, ah1);
            load_x2<false>(X, xw, xh, xw, k0 + 32, al2, ah2);
            load_x2<false>(X, xw, xh, xw, k0 + 48, al3, ah3);
            q8p_pair2(pl, p, n0, al0, al1, al2, al3, ah0, ah1, ah2, ah3, accl, acch);
        }
        park2<WG_K>(tid, accl, acch);
        es::barrier();
        reduce_store_rope2<WG_K>(tid, M, tile, Y + n0, size_t(N), cs);
    }
};

template <int WG_K>
struct EsimdQ6KXmxWqbRopeM16Kernel : Props {
    const uint8_t* W;
    const float* X;
    float* Y;
    const float* cs;
    int N, K, M;
    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<2u * uint32_t(WG_K) * kAccBytes>();
        const int tid = int(it.get_local_id(1)), tile = int(it.get_group(0)), nb = K / 256;
        const uint8_t* band = W + size_t(tile) * size_t(nb) * bd::kQ6KTileBytes;
        const unsigned xw = unsigned(K) * 4u - 1u, xh = unsigned(M) - 1u;
        es::simd<float, RC * 16> accl = 0.0f, acch = 0.0f;
        #pragma nounroll
        for (int base = 0; base < nb; base += WG_K) {
            const int b = base + tid;
            if (b < nb) {
                #pragma nounroll
                for (int h = 0; h < 2; ++h) {
                    const int kh = b * 256 + h * 128;
                    q6k_half2<false>(band + size_t(b) * bd::kQ6KTileBytes, h,
                                    X, xw, xh, xw, kh, accl, acch);
                }
            }
        }
        park2<WG_K>(tid, accl, acch);
        es::barrier();
        reduce_store_rope2<WG_K>(tid, M, tile, Y + size_t(tile) * 16u, size_t(N), cs);
    }
};

// 9. Dual shexp plus clamped SwiGLU to clamped FP16, sharing X across both projections and both row groups.
template <int WG_K>
struct EsimdQ8PDualShexpSwigluM16HfKernel : Props {
    const uint8_t *Wg, *Wu;
    const float* X;
    hf* A;
    float limit;
    int N, K, M;
    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<4u * uint32_t(WG_K) * kAccBytes>();
        const int tid = int(it.get_local_id(1)), n0 = int(it.get_group(0)) * 16;
        const bd::Q8Plane pg = bd::q8_plane(Wg, N, K), pu = bd::q8_plane(Wu, N, K);
        const unsigned xw = unsigned(K) * 4u - 1u, xh = unsigned(M) - 1u;
        es::simd<float, RC * 16> gl = 0.0f, gh = 0.0f, ul = 0.0f, uh = 0.0f;
        #pragma nounroll
        for (int p = tid; p < K / 64; p += WG_K) {
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int k0 = p * 64 + j * 32;
                es::simd<hf, RC * 16> al0, al1, ah0, ah1;
                load_x2<false>(X, xw, xh, xw, k0, al0, ah0);
                load_x2<false>(X, xw, xh, xw, k0 + 16, al1, ah1);
                q8p_block2(pg, p, n0, j, al0, al1, ah0, ah1, gl, gh);
                q8p_block2(pu, p, n0, j, al0, al1, ah0, ah1, ul, uh);
            }
        }
        constexpr uint32_t group = uint32_t(WG_K) * kAccBytes;
        park2<WG_K>(tid, gl, gh, 0u);
        park2<WG_K>(tid, ul, uh, 2u * group);
        es::barrier();
        for (int rg = 0; rg < 2; ++rg) {
            const int rows = rg ? M - 8 : 8;
            for (int m = tid; m < rows; m += WG_K) {
                const es::simd<float, 16> g = es::min(bd::slm_sum<RC, WG_K>(m, uint32_t(rg) * group), limit);
                const es::simd<float, 16> u = es::max(
                    es::min(bd::slm_sum<RC, WG_K>(m, (uint32_t(rg) + 2u) * group), limit), -limit);
                v3::store_hf16(A + size_t(rg * 8 + m) * size_t(N) + n0, (g / (1.0f + es::exp(-g))) * u);
            }
        }
    }
};

inline bool woa_io_ok(const void* W, size_t wb, const float* xf, const hf* xh, const float* yf, const hf* yh,
                      int M, int N, int K, int G) noexcept {
    if (!rows_ok(M) || G < 1 || G > 64 || !bd::dense_ok(N, K) || (!xf) == (!xh) || (!yf && !yh) ||
        size_t(G) * size_t(K) * (xf ? 4u : 2u) > (1u << 24))
        return false;
    const void* x = xf ? static_cast<const void*>(xf) : static_cast<const void*>(xh);
    const size_t xb = span(M, G * K, xf ? 4 : 2), fy = span(M, G * N, 4), hy = span(M, G * N, 2);
    return aligned(x, 64) && (!yf || aligned(yf, 64)) && (!yh || aligned(yh, 64)) &&
           disjoint(yf, fy, W, wb) && disjoint(yf, fy, x, xb) && disjoint(yh, hy, W, wb) &&
           disjoint(yh, hy, x, xb) && disjoint(yf, fy, yh, hy);
}

inline bool wqb_io_ok(const void* W, size_t wb, const float* X, const float* Y, const float* cs, int M, int N, int K,
                      int pos0, int ratio, const int32_t* pos_dev) noexcept {
    if (!rows_ok(M) || !::b70::dsv41_unsloth_bal::valid_rope_args(pos0, M, ratio) ||
        N % ::b70::dsv41_unsloth_bal::kHeadDim || !bd::dense_ok(N, K) || !aligned(cs, 64))
        return false;
    const size_t y = span(M, N, 4), x = span(M, K, 4);
    const size_t c = ::b70::dsv41_unsloth_bal::rope_cs_floats(M) * sizeof(float), p = size_t(M) * sizeof(int32_t);
    if (pos_dev && (!aligned(pos_dev, 4) || !disjoint(Y, y, pos_dev, p) || !disjoint(cs, c, pos_dev, p))) return false;
    return bd::x_ok(X, K, K) && bd::y_ok(Y, N, N) && disjoint(Y, y, X, x) && disjoint(Y, y, W, wb) &&
           disjoint(Y, y, cs, c) && disjoint(cs, c, X, x) && disjoint(cs, c, W, wb);
}
} // namespace detail
#endif // !B70_XE_LPG

// Public guards and launchers. Exactly one input pointer is non-null where FP32/FP16 alternatives exist.
inline bool can_launch_q8p_strided_wo_a_m16_hf(sycl::queue& q, uint32_t wtype, const void* W, const float* xf,
                                               const hf* xh, const float* yf, const hf* yh, int M,
                                               int N = kOLora, int K = kOGroupIn, int G = kOGroups) {
#ifdef B70_XE_LPG
    (void)q; (void)wtype; (void)W; (void)xf; (void)xh; (void)yf; (void)yh; (void)M; (void)N; (void)K; (void)G;
    return false;
#else
    using namespace detail;
    return q.is_in_order() && wtype == GGML_Q8_0_P && (q8p_wg_k(N, K) == 16 || q8p_wg_k(N, K) == 20) &&
           aligned(W, 64) && v3::q8p_plane_bytes(N, K) % 64 == 0 &&
           woa_io_ok(W, size_t(G) * v3::q8p_plane_bytes(N, K), xf, xh, yf, yh, M, N, K, G);
#endif
}

[[nodiscard]] inline bool try_launch_q8p_strided_wo_a_m16_hf(sycl::queue& q, uint32_t wtype, const void* W,
                                                              const float* xf, const hf* xh, float* yf, hf* yh, int M,
                                                              int N = kOLora, int K = kOGroupIn, int G = kOGroups) {
    if (!can_launch_q8p_strided_wo_a_m16_hf(q, wtype, W, xf, xh, yf, yh, M, N, K, G)) return false;
#ifdef B70_XE_LPG
    return false;
#else
    using namespace detail;
    auto launch = [&]<int WK, bool XHF>() {
        const void* x = XHF ? static_cast<const void*>(xh) : static_cast<const void*>(xf);
        return q.parallel_for(tile_range<WK>(size_t(G) * size_t(N / 16)),
            EsimdQ8PStridedWoAM16HfKernel<WK, XHF>{{}, static_cast<const uint8_t*>(W), x, yf, yh,
                                                   v3::q8p_plane_bytes(N, K), N, K, M, G});
    };
    const bool hf_in = xh != nullptr;
    const sycl::event ev = q8p_wg_k(N, K) == 16
        ? (hf_in ? launch.template operator()<16, true>() : launch.template operator()<16, false>())
        : (hf_in ? launch.template operator()<20, true>() : launch.template operator()<20, false>());
    ::b70::prof_emit(ev);
    return true;
#endif
}

inline bool can_launch_q6k_xmx_strided_wo_a_m16_hf(sycl::queue& q, uint32_t wtype, const void* W, const float* xf,
                                                   const hf* xh, const float* yf, const hf* yh, int M,
                                                   int N = kOLora, int K = kOGroupIn, int G = kOGroups) {
#ifdef B70_XE_LPG
    (void)q; (void)wtype; (void)W; (void)xf; (void)xh; (void)yf; (void)yh; (void)M; (void)N; (void)K; (void)G;
    return false;
#else
    using namespace detail;
    return q.is_in_order() && wtype == GGML_Q6_K && q6k_wo_a_wg_k(N, K) == 16 && aligned(W, 64) &&
           ::b70::dense_kquant_iq4xs_dpas::is_dense_dpas_eligible(GGML_Q6_K, W, N, K) &&
           woa_io_ok(W, size_t(G) * v3::q6k_plane_bytes(N, K), xf, xh, yf, yh, M, N, K, G);
#endif
}

[[nodiscard]] inline bool try_launch_q6k_xmx_strided_wo_a_m16_hf(sycl::queue& q, uint32_t wtype, const void* W,
                                                                  const float* xf, const hf* xh, float* yf, hf* yh,
                                                                  int M, int N = kOLora, int K = kOGroupIn,
                                                                  int G = kOGroups) {
    if (!can_launch_q6k_xmx_strided_wo_a_m16_hf(q, wtype, W, xf, xh, yf, yh, M, N, K, G)) return false;
#ifdef B70_XE_LPG
    return false;
#else
    using namespace detail;
    auto launch = [&]<bool XHF>() {
        const void* x = XHF ? static_cast<const void*>(xh) : static_cast<const void*>(xf);
        return q.parallel_for(tile_range<16>(size_t(G) * size_t(N / 16)),
            EsimdQ6KXmxStridedWoAM16HfKernel<16, XHF>{{}, static_cast<const uint8_t*>(W), x, yf, yh,
                                                       v3::q6k_plane_bytes(N, K), N, K, M, G});
    };
    const sycl::event ev = xh ? launch.template operator()<true>() : launch.template operator()<false>();
    ::b70::prof_emit(ev);
    return true;
#endif
}

inline bool can_launch_q8p_gemm_m16_nt2(sycl::queue& q, uint32_t wtype, const void* W, const float* xf, const hf* xh,
                                        const float* yf, const hf* yh, int M, int N, int K) {
#ifdef B70_XE_LPG
    (void)q; (void)wtype; (void)W; (void)xf; (void)xh; (void)yf; (void)yh; (void)M; (void)N; (void)K;
    return false;
#else
    using namespace detail;
    if (!q.is_in_order() || wtype != GGML_Q8_0_P || !rows_ok(M) || !v3::nt2_ok(N, K) || !q8p_wg_k(N, K) ||
        (!xf) == (!xh) || (!yf && !yh)) return false;
    const void* x = xf ? static_cast<const void*>(xf) : static_cast<const void*>(xh);
    const size_t wb = v3::q8p_plane_bytes(N, K), xb = span(M, K, xf ? 4 : 2), fy = span(M, N, 4), hy = span(M, N, 2);
    return aligned(W, 64) && wb % 64 == 0 && aligned(x, 64) && (!yf || aligned(yf, 64)) &&
           (!yh || aligned(yh, 64)) && disjoint(yf, fy, W, wb) && disjoint(yf, fy, x, xb) &&
           disjoint(yh, hy, W, wb) && disjoint(yh, hy, x, xb) && disjoint(yf, fy, yh, hy);
#endif
}

[[nodiscard]] inline bool try_launch_q8p_gemm_m16_nt2(sycl::queue& q, uint32_t wtype, const void* W, const float* xf,
                                                       const hf* xh, float* yf, hf* yh, int M, int N, int K) {
    if (!can_launch_q8p_gemm_m16_nt2(q, wtype, W, xf, xh, yf, yh, M, N, K)) return false;
#ifdef B70_XE_LPG
    return false;
#else
    using namespace detail;
    auto launch = [&]<int WK, bool XHF>() {
        const void* x = XHF ? static_cast<const void*>(xh) : static_cast<const void*>(xf);
        return q.parallel_for(tile_range<WK>(size_t(N / 32)),
            EsimdQ8PGemmM16Nt2Kernel<WK, XHF>{{}, static_cast<const uint8_t*>(W), x, yf, yh, N, K, M});
    };
    auto by_split = [&]<bool XHF>() {
        switch (q8p_wg_k(N, K)) {
            case 20: return launch.template operator()<20, XHF>();
            case 16: return launch.template operator()<16, XHF>();
            default: return launch.template operator()<4, XHF>();
        }
    };
    const sycl::event ev = xh ? by_split.template operator()<true>() : by_split.template operator()<false>();
    ::b70::prof_emit(ev);
    return true;
#endif
}

inline bool can_launch_q6k_xmx_gemm_m16_nt1(sycl::queue& q, uint32_t wtype, const void* W, const float* xf,
                                            const hf* xh, const float* yf, int M, int N, int K) {
#ifdef B70_XE_LPG
    (void)q; (void)wtype; (void)W; (void)xf; (void)xh; (void)yf; (void)M; (void)N; (void)K;
    return false;
#else
    using namespace detail;
    if (!q.is_in_order() || wtype != GGML_Q6_K || !rows_ok(M) || !v3::nt2_ok(N, K) || !q6k_wg_k(N, K) ||
        (!xf) == (!xh) || !yf) return false;
    const void* x = xf ? static_cast<const void*>(xf) : static_cast<const void*>(xh);
    const size_t wb = v3::q6k_plane_bytes(N, K), xb = span(M, K, xf ? 4 : 2), fy = span(M, N, 4);
    return ::b70::dense_kquant_iq4xs_dpas::is_dense_dpas_eligible(GGML_Q6_K, W, N, K) && aligned(x, 64) &&
           aligned(yf, 64) && disjoint(yf, fy, W, wb) && disjoint(yf, fy, x, xb);
#endif
}

[[nodiscard]] inline bool try_launch_q6k_xmx_gemm_m16_nt1(sycl::queue& q, uint32_t wtype, const void* W,
                                                           const float* xf, const hf* xh, float* yf, int M, int N, int K) {
    if (!can_launch_q6k_xmx_gemm_m16_nt1(q, wtype, W, xf, xh, yf, M, N, K)) return false;
#ifdef B70_XE_LPG
    return false;
#else
    using namespace detail;
    auto launch = [&]<int WK, bool XHF>() {
        const void* x = XHF ? static_cast<const void*>(xh) : static_cast<const void*>(xf);
        return q.parallel_for(tile_range<WK>(size_t(N / 16)),
            EsimdQ6KXmxGemmM16Nt1Kernel<WK, XHF>{{}, static_cast<const uint8_t*>(W), x, yf, N, K, M});
    };
    auto by_split = [&]<bool XHF>() {
        return q6k_wg_k(N, K) == 5 ? launch.template operator()<5, XHF>() : launch.template operator()<4, XHF>();
    };
    const sycl::event ev = xh ? by_split.template operator()<true>() : by_split.template operator()<false>();
    ::b70::prof_emit(ev);
    return true;
#endif
}

inline bool can_launch_q8p_dual_qkv_m16(sycl::queue& q, uint32_t t0, uint32_t t1, const void* W0, const void* W1,
                                        const float* X, const float* Y0, const float* Y1, int M,
                                        int N0 = kQLora, int N1 = kKvDim, int K = kEmbd) {
#ifdef B70_XE_LPG
    (void)q; (void)t0; (void)t1; (void)W0; (void)W1; (void)X; (void)Y0; (void)Y1; (void)M; (void)N0; (void)N1; (void)K;
    return false;
#else
    using namespace detail;
    if (!q.is_in_order() || t0 != GGML_Q8_0_P || t1 != GGML_Q8_0_P || !rows_ok(M) || !bd::dense_ok(N0, K) ||
        !bd::dense_ok(N1, K) || q8p_wg_k(N0, K) != 20 || q8p_wg_k(N1, K) != 20) return false;
    const size_t w0 = v3::q8p_plane_bytes(N0, K), w1 = v3::q8p_plane_bytes(N1, K);
    const size_t y0 = span(M, N0, 4), y1 = span(M, N1, 4), x = span(M, K, 4);
    return aligned(W0, 64) && aligned(W1, 64) && bd::x_ok(X, K, K) && bd::y_ok(Y0, N0, N0) && bd::y_ok(Y1, N1, N1) &&
           disjoint(Y0, y0, Y1, y1) && disjoint(Y0, y0, X, x) && disjoint(Y1, y1, X, x) &&
           disjoint(Y0, y0, W0, w0) && disjoint(Y0, y0, W1, w1) && disjoint(Y1, y1, W0, w0) && disjoint(Y1, y1, W1, w1);
#endif
}

[[nodiscard]] inline bool try_launch_q8p_dual_qkv_m16(sycl::queue& q, uint32_t t0, uint32_t t1, const void* W0,
                                                       const void* W1, const float* X, float* Y0, float* Y1, int M,
                                                       int N0 = kQLora, int N1 = kKvDim, int K = kEmbd) {
    if (!can_launch_q8p_dual_qkv_m16(q, t0, t1, W0, W1, X, Y0, Y1, M, N0, N1, K)) return false;
#ifdef B70_XE_LPG
    return false;
#else
    using namespace detail;
    const sycl::event ev = q.parallel_for(tile_range<20>(size_t(N0 / 16 + N1 / 16)),
        EsimdQ8PDualQkvM16Kernel<20>{{}, static_cast<const uint8_t*>(W0), static_cast<const uint8_t*>(W1),
                                      X, Y0, Y1, N0, N1, K, M});
    ::b70::prof_emit(ev);
    return true;
#endif
}

inline bool can_launch_q6k_xmx_dual_qkv_m16(sycl::queue& q, uint32_t t0, uint32_t t1, const void* W0, const void* W1,
                                            const float* X, const float* Y0, const float* Y1, int M,
                                            int N0 = kQLora, int N1 = kKvDim, int K = kEmbd) {
#ifdef B70_XE_LPG
    (void)q; (void)t0; (void)t1; (void)W0; (void)W1; (void)X; (void)Y0; (void)Y1; (void)M; (void)N0; (void)N1; (void)K;
    return false;
#else
    using namespace detail;
    namespace dk = ::b70::dense_kquant_iq4xs_dpas;
    if (!q.is_in_order() || t0 != GGML_Q6_K || t1 != GGML_Q6_K || !rows_ok(M) || !bd::dense_ok(N0, K) ||
        !bd::dense_ok(N1, K) || q6k_wg_k(N0, K) != 4 || q6k_wg_k(N1, K) != 4 ||
        !dk::is_dense_dpas_eligible(GGML_Q6_K, W0, N0, K) || !dk::is_dense_dpas_eligible(GGML_Q6_K, W1, N1, K))
        return false;
    const size_t w0 = v3::q6k_plane_bytes(N0, K), w1 = v3::q6k_plane_bytes(N1, K);
    const size_t y0 = span(M, N0, 4), y1 = span(M, N1, 4), x = span(M, K, 4);
    return bd::x_ok(X, K, K) && bd::y_ok(Y0, N0, N0) && bd::y_ok(Y1, N1, N1) && disjoint(Y0, y0, Y1, y1) &&
           disjoint(Y0, y0, X, x) && disjoint(Y1, y1, X, x) && disjoint(Y0, y0, W0, w0) &&
           disjoint(Y0, y0, W1, w1) && disjoint(Y1, y1, W0, w0) && disjoint(Y1, y1, W1, w1);
#endif
}

[[nodiscard]] inline bool try_launch_q6k_xmx_dual_qkv_m16(sycl::queue& q, uint32_t t0, uint32_t t1, const void* W0,
                                                           const void* W1, const float* X, float* Y0, float* Y1, int M,
                                                           int N0 = kQLora, int N1 = kKvDim, int K = kEmbd) {
    if (!can_launch_q6k_xmx_dual_qkv_m16(q, t0, t1, W0, W1, X, Y0, Y1, M, N0, N1, K)) return false;
#ifdef B70_XE_LPG
    return false;
#else
    using namespace detail;
    const sycl::event ev = q.parallel_for(tile_range<4>(size_t(N0 / 16 + N1 / 16)),
        EsimdQ6KXmxDualQkvM16Kernel<4, 4>{{}, static_cast<const uint8_t*>(W0), static_cast<const uint8_t*>(W1),
                                           X, Y0, Y1, N0, N1, K, M});
    ::b70::prof_emit(ev);
    return true;
#endif
}

inline bool can_launch_q8p_wqb_rope_m16(sycl::queue& q, uint32_t wtype, const void* W, const float* X, const float* Y,
                                        const float* cs, int M, int pos0, int ratio, int N = kQDim, int K = kQLora,
                                        const int32_t* pos_dev = nullptr) {
#ifdef B70_XE_LPG
    (void)q; (void)wtype; (void)W; (void)X; (void)Y; (void)cs; (void)M; (void)pos0; (void)ratio; (void)N; (void)K;
    (void)pos_dev;
    return false;
#else
    using namespace detail;
    return q.is_in_order() && wtype == GGML_Q8_0_P && q8p_wg_k(N, K) == 20 && aligned(W, 64) &&
           v3::q8p_plane_bytes(N, K) % 64 == 0 &&
           wqb_io_ok(W, v3::q8p_plane_bytes(N, K), X, Y, cs, M, N, K, pos0, ratio, pos_dev);
#endif
}

[[nodiscard]] inline bool try_launch_q8p_wqb_rope_m16(sycl::queue& q, uint32_t wtype, const void* W, const float* X,
                                                       float* Y, float* cs, int M, int pos0, int ratio,
                                                       int N = kQDim, int K = kQLora, const int32_t* pos_dev = nullptr) {
    if (!can_launch_q8p_wqb_rope_m16(q, wtype, W, X, Y, cs, M, pos0, ratio, N, K, pos_dev)) return false;
#ifdef B70_XE_LPG
    return false;
#else
    using namespace detail;
    if (!::b70::dsv41_unsloth_bal::try_launch_rope_cs_table(q, cs, pos0, M, ratio, pos_dev)) return false;
    const sycl::event ev = q.parallel_for(tile_range<20>(size_t(N / 16)),
        EsimdQ8PWqbRopeM16Kernel<20>{{}, static_cast<const uint8_t*>(W), X, Y, cs, N, K, M});
    ::b70::prof_emit(ev);
    return true;
#endif
}

inline bool can_launch_q6k_xmx_wqb_rope_m16(sycl::queue& q, uint32_t wtype, const void* W, const float* X,
                                            const float* Y, const float* cs, int M, int pos0, int ratio,
                                            int N = kQDim, int K = kQLora, const int32_t* pos_dev = nullptr) {
#ifdef B70_XE_LPG
    (void)q; (void)wtype; (void)W; (void)X; (void)Y; (void)cs; (void)M; (void)pos0; (void)ratio; (void)N; (void)K;
    (void)pos_dev;
    return false;
#else
    using namespace detail;
    return q.is_in_order() && wtype == GGML_Q6_K && ::b70::dsv41_unsloth_bal::detail::q6k_wg_k(N, K, M) == 2 &&
           ::b70::dense_kquant_iq4xs_dpas::is_dense_dpas_eligible(GGML_Q6_K, W, N, K) &&
           wqb_io_ok(W, v3::q6k_plane_bytes(N, K), X, Y, cs, M, N, K, pos0, ratio, pos_dev);
#endif
}

[[nodiscard]] inline bool try_launch_q6k_xmx_wqb_rope_m16(sycl::queue& q, uint32_t wtype, const void* W, const float* X,
                                                           float* Y, float* cs, int M, int pos0, int ratio,
                                                           int N = kQDim, int K = kQLora,
                                                           const int32_t* pos_dev = nullptr) {
    if (!can_launch_q6k_xmx_wqb_rope_m16(q, wtype, W, X, Y, cs, M, pos0, ratio, N, K, pos_dev)) return false;
#ifdef B70_XE_LPG
    return false;
#else
    using namespace detail;
    if (!::b70::dsv41_unsloth_bal::try_launch_rope_cs_table(q, cs, pos0, M, ratio, pos_dev)) return false;
    const sycl::event ev = q.parallel_for(tile_range<2>(size_t(N / 16)),
        EsimdQ6KXmxWqbRopeM16Kernel<2>{{}, static_cast<const uint8_t*>(W), X, Y, cs, N, K, M});
    ::b70::prof_emit(ev);
    return true;
#endif
}

inline bool can_launch_q8p_dual_shexp_swiglu_m16_hf(sycl::queue& q, uint32_t tg, uint32_t tu, const void* Wg,
                                                    const void* Wu, const float* X, const hf* A, float limit, int M,
                                                    int N = kFf, int K = kEmbd) {
#ifdef B70_XE_LPG
    (void)q; (void)tg; (void)tu; (void)Wg; (void)Wu; (void)X; (void)A; (void)limit; (void)M; (void)N; (void)K;
    return false;
#else
    using namespace detail;
    if (!q.is_in_order() || tg != GGML_Q8_0_P || tu != GGML_Q8_0_P || !rows_ok(M) || !bd::dense_ok(N, K) ||
        q8p_wg_k(N, K) != 20 || !(limit > 0.0f) || !(limit <= 3.0e38f)) return false;
    const size_t w = v3::q8p_plane_bytes(N, K), a = span(M, N, 2), x = span(M, K, 4);
    return aligned(Wg, 64) && aligned(Wu, 64) && aligned(X, 64) && aligned(A, 64) &&
           disjoint(A, a, X, x) && disjoint(A, a, Wg, w) && disjoint(A, a, Wu, w);
#endif
}

[[nodiscard]] inline bool try_launch_q8p_dual_shexp_swiglu_m16_hf(sycl::queue& q, uint32_t tg, uint32_t tu,
                                                                   const void* Wg, const void* Wu, const float* X,
                                                                   hf* A, float limit, int M, int N = kFf, int K = kEmbd) {
    if (!can_launch_q8p_dual_shexp_swiglu_m16_hf(q, tg, tu, Wg, Wu, X, A, limit, M, N, K)) return false;
#ifdef B70_XE_LPG
    return false;
#else
    using namespace detail;
    const sycl::event ev = q.parallel_for(tile_range<20>(size_t(N / 16)),
        EsimdQ8PDualShexpSwigluM16HfKernel<20>{{}, static_cast<const uint8_t*>(Wg), static_cast<const uint8_t*>(Wu),
                                               X, A, limit, N, K, M});
    ::b70::prof_emit(ev);
    return true;
#endif
}

} // namespace b70::dsv41_unsloth_bal_m16
#endif // B70_SHARED_HOST_ONLY
