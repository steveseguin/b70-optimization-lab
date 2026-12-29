#pragma once
// Wave-21T Track A: Balanced Unsloth DeepSeek-V4.1-Flash-1214 UD-IQ2_XXS fused dense decode, M = 1..8.
//
// Unsloth's GGUF stores attn_q_a, attn_kv, attn_output_a and the shared expert gate / up as Q8_0 in blocks 0..26
// (Balanced repacks them to planar GGML_Q8_0_P) and attn_q_a, attn_kv, attn_output_a as Q6_K in blocks 27..39
// (Balanced repacks them in place to the XMX tiles of xe2_dense_kquant_iq4xs_dpas_m8.hpp). Shapes, from the GGUF:
// attn_output_a 8 x [4096 -> 1024] (one Q8_0_P plane pair / one XMX tile band per group), attn_q_a [5120 -> 1280],
// attn_kv [5120 -> 512], ffn_{gate,up}_shexp [5120 -> 2304].
//
//   1. try_launch_q8p_strided_wo_a       all G wo_a groups in one launch on Q8_0_P planes, strided X / Y.
//   2. try_launch_q6k_xmx_strided_wo_a   the same on the XMX-Q6_K tiles.
//   3. try_launch_q8p_dual_qkv           attn_q_a + attn_kv in one launch on the shared (normed) input x.
//   4. try_launch_q8p_dual_shexp_swiglu  ffn_gate_shexp + ffn_up_shexp + the SwiGLU clamp in one launch.
//
// Each output tile repeats the arithmetic of the shipped per-projection kernel the Balanced graph runs for that
// projection today (project_dense / project_attn_out_dense): b70::q8p_dpas::EsimdQ8PDpasKernel<RC, 1, WG_K> with
// WG_K = select_wg_k(N, K), and b70::dense_kquant_iq4xs_dpas::EsimdDenseQ6KDpasKernel with select_cfg's K split.
// Same RC (4 for M <= 4, else 8), same K pairs / blocks per worker, same FP16 clamp of X, same DPAS chunks, same FP32
// FMA chain, same SLM reduction order. Kernels 1-3 are therefore bit-identical to the separate launches (and keep
// the shipped M-independent geometry, so a row does not depend on M). Kernel 4 also matches its two projections bit
// for bit; its SwiGLU uses es::exp where launch_dsv41_swiglu_clamp uses sycl::exp, a few ULP apart (the W20P Q5_K
// dual-shexp precedent). The wo_a kernels read the group's columns of X and write its columns of Y through pitched
// 2D surfaces, so the per-group extract / insert copies disappear.
//
// No fallback inside: a failing can_launch_* makes try_launch_* return false before anything is enqueued.
// Every kernel: grf_size<128> + sub_group_size<16> in one property list, in-order queue, no spills (.ze_info audited by
// tests/test_dsv41_w21t_unsloth_bal_decode_gpu.py). ESIMD kernels report simd=1 in .ze_info, as every ESIMD kernel does.

//
// Wave-21U Track A additions (M = 1..8, same building blocks, same guarantees):
//   5. try_launch_q6k_xmx_dual_qkv       attn_q_a + attn_kv on the XMX-Q6_K tiles (blocks 27..39) in one launch.
//   6. try_launch_q8p_wqb_rope           wq_b (Q8_0_P, [1280 -> 64 x 512]) + forward RoPE on the last 64 dims of
//   7. try_launch_q6k_xmx_wqb_rope       every head (tiles 28..31 of each 32-tile head), XMX-Q6_K variant.
// The RoPE launchers first fill a [M, 64] cos | sin table with an SPMD kernel that has the properties and the
// expressions of dsv41_attn::rope_last64_inplace_f32 (ESIMD has no bit-exact sycl::cos / sycl::sin), then rotate the
// reduced 16-wide tile in registers with every product rounded on its own (the ESIMD backend contracts x * c - y * s
// into mad even under -ffp-contract=off; an XOR with a run-time zero keeps the products separate). Both are therefore
// bit-identical to the shipped projection followed by rope_last64_inplace_f32(q, Y, pos0, nullptr, M, 64, 512, ratio,
// true). Gate: tests/test_dsv41_w21u_unsloth_bal_gpu.{cpp,py} (Card 4).
//
// Wave-22E Track A (DSpark DDTree verify): the RoPE launchers take an optional pos_dev [M] (device int32, as
// rope_last64_inplace_f32's pos_dev): row m of the cos | sin table then uses position pos_dev[m] instead of pos0 + m.
// The callers pass positions inside [pos0, pos0 + M), so valid_rope_args(pos0, M, ratio) still bounds them.
// Gate: tests/test_dsv41_w22e_ddtree_dpas_gpu.{cpp,py} (Card 4).

#include <cstddef>
#include <cstdint>
#include <limits>

#include "xe2_dsv41_attn.hpp"

#ifndef B70_SHARED_HOST_ONLY
#include "device.hpp"
#include "dispatch_m.hpp"
#include "xe2_q8p_dpas_m8.hpp"
#include "xe2_dense_kquant_iq4xs_dpas_m8.hpp"

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <sycl/ext/intel/experimental/esimd/math.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#endif

namespace b70::dsv41_unsloth_bal {

inline constexpr int kHeadDim = 512, kRopeDim = 64, kRopePairs = kRopeDim / 2, kCsPitch = 2 * kRopePairs;

// pos0 .. pos0 + M - 1 must be valid int32 positions; ratio selects the DSV41 RoPE (dsv41_attn::detail::resolve_rope).
inline constexpr bool valid_rope_args(int pos0, int M, int ratio) noexcept {
    return M >= 1 && pos0 >= 0 && pos0 <= std::numeric_limits<int32_t>::max() - M && ratio >= 0 && ratio <= 2;
}
// rope_cs [M, 64]: row m = cos(theta_m,p) * magnitude for p = 0..31, then sin(theta_m,p) * magnitude.
inline constexpr size_t rope_cs_floats(int M) noexcept { return M < 1 ? 0 : size_t(M) * size_t(kCsPitch); }

#ifdef B70_SHARED_HOST_ONLY
// Host-only builds have no queue type: every launcher declines.
template <class Queue, class... A> inline bool can_launch_q8p_strided_wo_a(const Queue&, A...) { return false; }
template <class Queue, class... A> inline bool try_launch_q8p_strided_wo_a(Queue&, A...) { return false; }
template <class Queue, class... A> inline bool can_launch_q6k_xmx_strided_wo_a(const Queue&, A...) { return false; }
template <class Queue, class... A> inline bool try_launch_q6k_xmx_strided_wo_a(Queue&, A...) { return false; }
template <class Queue, class... A> inline bool can_launch_q8p_dual_qkv(const Queue&, A...) { return false; }
template <class Queue, class... A> inline bool try_launch_q8p_dual_qkv(Queue&, A...) { return false; }
template <class Queue, class... A> inline bool can_launch_q8p_dual_shexp_swiglu(const Queue&, A...) { return false; }
template <class Queue, class... A> inline bool try_launch_q8p_dual_shexp_swiglu(Queue&, A...) { return false; }
template <class Queue, class... A> inline bool can_launch_q6k_xmx_dual_qkv(const Queue&, A...) { return false; }
template <class Queue, class... A> inline bool try_launch_q6k_xmx_dual_qkv(Queue&, A...) { return false; }
template <class Queue, class... A> inline bool try_launch_rope_cs_table(Queue&, A...) { return false; }
template <class Queue, class... A> inline bool can_launch_q8p_wqb_rope(const Queue&, A...) { return false; }
template <class Queue, class... A> inline bool try_launch_q8p_wqb_rope(Queue&, A...) { return false; }
template <class Queue, class... A> inline bool can_launch_q6k_xmx_wqb_rope(const Queue&, A...) { return false; }
template <class Queue, class... A> inline bool try_launch_q6k_xmx_wqb_rope(Queue&, A...) { return false; }
} // namespace b70::dsv41_unsloth_bal
#else

namespace es  = sycl::ext::intel::esimd;
namespace esx = sycl::ext::intel::experimental::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
using hf = sycl::half;

inline constexpr int kEmbd = 5120, kQLora = 1280, kKvDim = 512, kFf = 2304;
inline constexpr int kOGroups = 8, kOLora = 1024, kOGroupIn = 4096;
inline constexpr int kQDim = kOGroups * kOGroupIn, kOCat = kOGroups * kOLora;
inline constexpr int kMaxRows = 8;

namespace detail {

inline constexpr size_t kQ6KTileBytes = 16u * 210u;   // one 16-row x 256-K XMX-Q6_K tile
inline constexpr int kMaxExtent = 1 << 24;            // 2D message surface width / height / pitch

struct Props {
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>, sycl::ext::oneapi::experimental::sub_group_size<16>};
    }
};

// ---------------------------------------------------------------------------------------------------------------------
// Host-side geometry and guards
// ---------------------------------------------------------------------------------------------------------------------
inline constexpr size_t q8p_plane_bytes(int N, int K) noexcept { return size_t(N) * size_t(K) / 32u * 34u; }
inline constexpr size_t q6k_plane_bytes(int N, int K) noexcept { return size_t(N) * size_t(K / 256) * 210u; }

// K split of the shipped Q8_0_P launcher (geometry_rows = N). Only the splits instantiated below are accepted.
inline int q8p_wg_k(int N, int K) noexcept {
    const int w = b70::q8p_dpas::select_wg_k(N, K);
    return (w == 16 || w == 20) ? w : 0;
}
// K split of the shipped XMX dense launcher. Its N_TILES / WG_N only regroup tiles; WG_K fixes each output's sums.
inline int q6k_wg_k(int N, int K, int M) noexcept {
    const int w = b70::dense_kquant_iq4xs_dpas::select_cfg(GGML_Q6_K, N, K, M, b70::verify_mode_on()).wg_k;
    return (w == 2 || w == 4 || w == 16) ? w : 0;
}

inline bool aligned(const void* p, uintptr_t a) noexcept { return p && (uintptr_t(p) & (a - 1u)) == 0; }
inline bool disjoint(const void* a, size_t an, const void* b, size_t bn) noexcept {
    const uintptr_t p = uintptr_t(a), q = uintptr_t(b);
    return p + an <= q || q + bn <= p;
}
inline bool rows_ok(int M) noexcept { return M >= 1 && M <= kMaxRows; }
// N rows of 16, K in whole 256-blocks, K floats addressable as a 2D surface width.
inline bool dense_ok(int N, int K) noexcept {
    return N >= 16 && N % 16 == 0 && N <= kMaxExtent && K >= 256 && K % 256 == 0 &&
           K <= kMaxExtent / int(sizeof(float));
}
// Row-major [M, pitch] FP32 activations read as a 2D surface (64-byte base, 64-byte pitch).
inline bool x_ok(const float* X, int pitch, int width) noexcept {
    return aligned(X, 64) && pitch >= width && pitch % 16 == 0 && pitch <= kMaxExtent / int(sizeof(float));
}
// Row-major [M, pitch] FP32 outputs written with 16-float block stores.
inline bool y_ok(const float* Y, int pitch, int width) noexcept {
    return aligned(Y, 64) && pitch >= width && pitch % 16 == 0;
}
inline size_t rows_span(int M, int pitch) noexcept { return size_t(M) * size_t(pitch) * sizeof(float); }

// ---------------------------------------------------------------------------------------------------------------------
// ESIMD building blocks (verbatim arithmetic of the shipped kernels)
// ---------------------------------------------------------------------------------------------------------------------
// b70::q8p_dpas::load_x_tile_hf / dense_kquant_iq4xs_dpas::load_x_tile_hf with a surface pitch.
template <int RC>
ESIMD_INLINE es::simd<hf, RC * 16> load_x_hf(const float* X, unsigned w, unsigned h, unsigned pitch,
                                            int k_off) SYCL_ESIMD_FUNCTION {
    const es::simd<float, RC * 16> xf = esx::lsc_load_2d<float, 16, RC, 1, false, false>(X, w, h, pitch, k_off, 0);
    return es::simd<hf, RC * 16>(es::min(es::max(xf, -65504.0f), 65504.0f));
}

struct Q8Plane {
    const uint32_t* w;   // [N, K] int8 quants
    const uint32_t* d;   // [N, K / 32] FP16 scales
    unsigned w_w, w_h, d_w;
};
ESIMD_INLINE Q8Plane q8_plane(const uint8_t* p, int N, int K) SYCL_ESIMD_FUNCTION {
    return {reinterpret_cast<const uint32_t*>(p), reinterpret_cast<const uint32_t*>(p + size_t(N) * size_t(K)),
            unsigned(K) - 1u, unsigned(N) - 1u, unsigned(K / 16) - 1u};
}

// One K pair (two Q8_0 blocks, 64 K) of one 16-row tile: EsimdQ8PDpasKernel's inner body, Generalized = false.
template <int RC>
ESIMD_INLINE void q8p_pair(const Q8Plane& pl, int p, int n0,
                           const es::simd<hf, RC * 16>& a0, const es::simd<hf, RC * 16>& a1,
                           const es::simd<hf, RC * 16>& a2, const es::simd<hf, RC * 16>& a3,
                           es::simd<float, RC * 16>& acc) SYCL_ESIMD_FUNCTION {
    namespace q8 = b70::q8p_dpas;
    const int b0 = p * 2;
    const es::simd<uint32_t, 16> dp = esx::lsc_load_2d<uint32_t, 1, 16, 1, true, false>(
        pl.d, pl.d_w, pl.w_h, pl.d_w, p, n0);
    es::simd<uint32_t, 128> w_tr0 = esx::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(
        pl.w, pl.w_w, pl.w_h, pl.w_w, b0 * 8, n0);
    es::simd<uint32_t, 128> w_tr1 = esx::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(
        pl.w, pl.w_w, pl.w_h, pl.w_w, (b0 + 1) * 8, n0);

    es::simd<uint16_t, 16> d0_u = dp & 0xFFFFu;
    es::simd<uint16_t, 16> d1_u = dp >> 16u;
    const es::simd<float, 16> d0_f = es::simd<float, 16>(d0_u.template bit_cast_view<hf>());
    const es::simd<float, 16> d1_f = es::simd<float, 16>(d1_u.template bit_cast_view<hf>());

    es::simd<hf, 256> bw;
    q8::unpack_q8_vnni_16(w_tr0.template select<64, 1>(0), bw);
    es::simd<float, RC * 16> sub0 = xmx::dpas<8, RC, float>(es::simd<float, RC * 16>(0.0f), bw, a0);
    q8::unpack_q8_vnni_16(w_tr0.template select<64, 1>(64), bw);
    sub0 = xmx::dpas<8, RC, float>(sub0, bw, a1);
    q8::scale_acc_rc<RC>(acc, sub0, d0_f);

    q8::unpack_q8_vnni_16(w_tr1.template select<64, 1>(0), bw);
    es::simd<float, RC * 16> sub1 = xmx::dpas<8, RC, float>(es::simd<float, RC * 16>(0.0f), bw, a2);
    q8::unpack_q8_vnni_16(w_tr1.template select<64, 1>(64), bw);
    sub1 = xmx::dpas<8, RC, float>(sub1, bw, a3);
    q8::scale_acc_rc<RC>(acc, sub1, d1_f);
}

// One 256-K block of one 16-row XMX-Q6_K tile: EsimdDenseQ6KDpasKernel's body for MT_M = 1.
template <int RC>
ESIMD_INLINE void q6k_block(const uint8_t* tile, const float* X, unsigned xw, unsigned xh, unsigned xp, int b,
                            es::simd<float, RC * 16>& acc) SYCL_ESIMD_FUNCTION {
    namespace dk = b70::dense_kquant_iq4xs_dpas;
    const auto* dw = reinterpret_cast<const uint32_t*>(tile);
    #pragma nounroll
    for (int h = 0; h < 2; ++h) {
        const int k_h = b * 256 + h * 128;
        const es::simd<hf, RC * 16> a0 = load_x_hf<RC>(X, xw, xh, xp, k_h + 0);
        const es::simd<hf, RC * 16> a1 = load_x_hf<RC>(X, xw, xh, xp, k_h + 16);
        const es::simd<hf, RC * 16> a2 = load_x_hf<RC>(X, xw, xh, xp, k_h + 32);
        const es::simd<hf, RC * 16> a3 = load_x_hf<RC>(X, xw, xh, xp, k_h + 48);
        const es::simd<hf, RC * 16> a4 = load_x_hf<RC>(X, xw, xh, xp, k_h + 64);
        const es::simd<hf, RC * 16> a5 = load_x_hf<RC>(X, xw, xh, xp, k_h + 80);
        const es::simd<hf, RC * 16> a6 = load_x_hf<RC>(X, xw, xh, xp, k_h + 96);
        const es::simd<hf, RC * 16> a7 = load_x_hf<RC>(X, xw, xh, xp, k_h + 112);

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
}

// K-split reduction: every worker parks its tile accumulator, then row m sums workers 0..WG_K-1 in order
// (the shipped epilogue_reduce_store order).
template <int RC>
ESIMD_INLINE void slm_park(int tid, es::simd<float, RC * 16>& acc, uint32_t base) SYCL_ESIMD_FUNCTION {
    const uint32_t off = base + uint32_t(tid) * uint32_t(RC * 64);
    es::slm_block_store<float, 64>(off, acc.template select<64, 1>(0));
    if constexpr (RC == 8) es::slm_block_store<float, 64>(off + 256u, acc.template select<64, 1>(64));
}
template <int RC, int WG_K>
ESIMD_INLINE es::simd<float, 16> slm_sum(int m, uint32_t base) SYCL_ESIMD_FUNCTION {
    es::simd<float, 16> sum = es::slm_block_load<float, 16>(base + uint32_t(m) * 64u);
    #pragma unroll
    for (int t = 1; t < WG_K; ++t)
        sum += es::slm_block_load<float, 16>(base + uint32_t(t) * uint32_t(RC * 64) + uint32_t(m) * 64u);
    return sum;
}
template <int RC, int WG_K>
ESIMD_INLINE void reduce_store(int tid, int M, es::simd<float, RC * 16>& acc, float* y,
                               int y_pitch) SYCL_ESIMD_FUNCTION {
    slm_park<RC>(tid, acc, 0u);
    es::barrier();
    for (int m = tid; m < M; m += WG_K)
        es::block_store<float, 16>(y + size_t(m) * size_t(y_pitch), slm_sum<RC, WG_K>(m, 0u));
}

// ---------------------------------------------------------------------------------------------------------------------
// Kernels. nd_range<2>((tiles, WG_K), (1, WG_K)); one work-group owns one 16-row output tile.
// ---------------------------------------------------------------------------------------------------------------------
// 1. attn_output_a, Q8_0_P: group g = tile / (N / 16) owns plane g, X columns [g K, g K + K), Y columns [g N, g N + N).
template <int RC, int WG_K>
struct EsimdQ8PStridedWoAKernel : Props {
    static_assert(RC == 4 || RC == 8);
    const uint8_t* W;
    const float* X;
    float* Y;
    size_t plane_bytes;
    int N, K, M, x_pitch, y_pitch;

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<static_cast<uint32_t>(WG_K * RC * 16 * 4)>();
        const int tid = int(it.get_local_id(1));
        const int tiles = N / 16, tile = int(it.get_group(0));
        const int g = tile / tiles, n0 = (tile - g * tiles) * 16;
        const Q8Plane pl = q8_plane(W + size_t(g) * plane_bytes, N, K);
        const float* xg = X + size_t(g) * size_t(K);
        const unsigned xw = unsigned(K) * 4u - 1u, xh = unsigned(M) - 1u, xp = unsigned(x_pitch) * 4u - 1u;

        es::simd<float, RC * 16> acc = 0.0f;
        #pragma nounroll
        for (int p = tid; p < K / 64; p += WG_K) {
            const int k0 = p * 64;
            const es::simd<hf, RC * 16> a0 = load_x_hf<RC>(xg, xw, xh, xp, k0 + 0);
            const es::simd<hf, RC * 16> a1 = load_x_hf<RC>(xg, xw, xh, xp, k0 + 16);
            const es::simd<hf, RC * 16> a2 = load_x_hf<RC>(xg, xw, xh, xp, k0 + 32);
            const es::simd<hf, RC * 16> a3 = load_x_hf<RC>(xg, xw, xh, xp, k0 + 48);
            q8p_pair<RC>(pl, p, n0, a0, a1, a2, a3, acc);
        }
        reduce_store<RC, WG_K>(tid, M, acc, Y + size_t(g) * size_t(N) + n0, y_pitch);
    }
};

// 2. attn_output_a, XMX-Q6_K: group g's band of N / 16 tiles x K / 256 blocks, tile (t, b) at (t * nb + b) * 3360.
template <int RC, int WG_K>
struct EsimdQ6KXmxStridedWoAKernel : Props {
    static_assert(RC == 4 || RC == 8);
    const uint8_t* W;
    const float* X;
    float* Y;
    size_t plane_bytes;
    int N, K, M, x_pitch, y_pitch;

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<static_cast<uint32_t>(WG_K * RC * 16 * 4)>();
        const int tid = int(it.get_local_id(1));
        const int tiles = N / 16, tile = int(it.get_group(0));
        const int g = tile / tiles, tn = tile - g * tiles, nb = K / 256;
        const uint8_t* band = W + size_t(g) * plane_bytes + size_t(tn) * size_t(nb) * kQ6KTileBytes;
        const float* xg = X + size_t(g) * size_t(K);
        const unsigned xw = unsigned(K) * 4u - 1u, xh = unsigned(M) - 1u, xp = unsigned(x_pitch) * 4u - 1u;

        es::simd<float, RC * 16> acc = 0.0f;
        #pragma nounroll
        for (int base = 0; base < nb; base += WG_K) {
            const int b = base + tid;
            if (b < nb) q6k_block<RC>(band + size_t(b) * kQ6KTileBytes, xg, xw, xh, xp, b, acc);
        }
        reduce_store<RC, WG_K>(tid, M, acc, Y + size_t(g) * size_t(N) + size_t(tn) * 16u, y_pitch);
    }
};

// 3. attn_q_a + attn_kv: tiles [0, N0 / 16) read W0 and write Y0 [M, N0], the rest W1 -> Y1 [M, N1].
template <int RC, int WG_K>
struct EsimdQ8PDualQkvKernel : Props {
    static_assert(RC == 4 || RC == 8);
    const uint8_t* W0;
    const uint8_t* W1;
    const float* X;
    float* Y0;
    float* Y1;
    int N0, N1, K, M;

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<static_cast<uint32_t>(WG_K * RC * 16 * 4)>();
        const int tid = int(it.get_local_id(1));
        const int tile = int(it.get_group(0)), t0 = N0 / 16;
        const bool first = tile < t0;
        const int N = first ? N0 : N1, n0 = (first ? tile : tile - t0) * 16;
        const Q8Plane pl = q8_plane(first ? W0 : W1, N, K);
        const unsigned xw = unsigned(K) * 4u - 1u, xh = unsigned(M) - 1u;

        es::simd<float, RC * 16> acc = 0.0f;
        #pragma nounroll
        for (int p = tid; p < K / 64; p += WG_K) {
            const int k0 = p * 64;
            const es::simd<hf, RC * 16> a0 = load_x_hf<RC>(X, xw, xh, xw, k0 + 0);
            const es::simd<hf, RC * 16> a1 = load_x_hf<RC>(X, xw, xh, xw, k0 + 16);
            const es::simd<hf, RC * 16> a2 = load_x_hf<RC>(X, xw, xh, xw, k0 + 32);
            const es::simd<hf, RC * 16> a3 = load_x_hf<RC>(X, xw, xh, xw, k0 + 48);
            q8p_pair<RC>(pl, p, n0, a0, a1, a2, a3, acc);
        }
        reduce_store<RC, WG_K>(tid, M, acc, (first ? Y0 : Y1) + n0, N);
    }
};

// 4. ffn_gate_shexp + ffn_up_shexp + SwiGLU clamp: each worker runs both planes on the same X tiles; the reduction
// writes A = (g / (1 + exp(-g))) * u with g = min(gate, limit), u = clamp(up, -limit, limit) (launch_dsv41_swiglu_clamp).
template <int RC, int WG_K>
struct EsimdQ8PDualShexpSwigluKernel : Props {
    static_assert(RC == 4 || RC == 8);
    static constexpr uint32_t kUpSlm = uint32_t(WG_K * RC * 16 * 4);
    const uint8_t* Wg;
    const uint8_t* Wu;
    const float* X;
    float* A;
    float limit;
    int N, K, M;

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<2u * kUpSlm>();
        const int tid = int(it.get_local_id(1));
        const int n0 = int(it.get_group(0)) * 16;
        const Q8Plane pg = q8_plane(Wg, N, K), pu = q8_plane(Wu, N, K);
        const unsigned xw = unsigned(K) * 4u - 1u, xh = unsigned(M) - 1u;

        es::simd<float, RC * 16> acc_g = 0.0f, acc_u = 0.0f;
        #pragma nounroll
        for (int p = tid; p < K / 64; p += WG_K) {
            const int k0 = p * 64;
            const es::simd<hf, RC * 16> a0 = load_x_hf<RC>(X, xw, xh, xw, k0 + 0);
            const es::simd<hf, RC * 16> a1 = load_x_hf<RC>(X, xw, xh, xw, k0 + 16);
            const es::simd<hf, RC * 16> a2 = load_x_hf<RC>(X, xw, xh, xw, k0 + 32);
            const es::simd<hf, RC * 16> a3 = load_x_hf<RC>(X, xw, xh, xw, k0 + 48);
            q8p_pair<RC>(pg, p, n0, a0, a1, a2, a3, acc_g);
            q8p_pair<RC>(pu, p, n0, a0, a1, a2, a3, acc_u);
        }
        slm_park<RC>(tid, acc_g, 0u);
        slm_park<RC>(tid, acc_u, kUpSlm);
        es::barrier();
        for (int m = tid; m < M; m += WG_K) {
            const es::simd<float, 16> g = es::min(slm_sum<RC, WG_K>(m, 0u), limit);
            const es::simd<float, 16> u = es::max(es::min(slm_sum<RC, WG_K>(m, kUpSlm), limit), -limit);
            es::block_store<float, 16>(A + size_t(m) * size_t(N) + n0, (g / (1.0f + es::exp(-g))) * u);
        }
    }
};

template <int WG_K>
inline sycl::nd_range<2> tile_range(size_t tiles) {
    return sycl::nd_range<2>(sycl::range<2>(tiles, size_t(WG_K)), sycl::range<2>(1u, size_t(WG_K)));
}


#if !defined(B70_XE_LPG)
// 5. attn_q_a + attn_kv on XMX-Q6_K tiles: tiles [0, N0 / 16) read band W0 and write Y0 [M, N0], the rest W1 -> Y1.
// Each projection keeps its own shipped K split (WK0 / WK1, select_cfg); the work-group has max(WK0, WK1) threads,
// workers tid >= WK of the tile's projection only take part in the barrier, and its rows sum workers 0..WK - 1.
template <int RC, int WK0, int WK1>
struct EsimdQ6KXmxDualQkvKernel : Props {
    static_assert(RC == 4 || RC == 8);
    static constexpr int WK = WK0 > WK1 ? WK0 : WK1;
    const uint8_t* W0;
    const uint8_t* W1;
    const float* X;
    float* Y0;
    float* Y1;
    int N0, N1, K, M;

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<static_cast<uint32_t>(WK * RC * 16 * 4)>();
        const int tid = int(it.get_local_id(1));
        const int tile = int(it.get_group(0)), t0 = N0 / 16, nb = K / 256;
        const bool first = tile < t0;
        const int tn = first ? tile : tile - t0, wk = first ? WK0 : WK1;
        const uint8_t* band = (first ? W0 : W1) + size_t(tn) * size_t(nb) * kQ6KTileBytes;
        const unsigned xw = unsigned(K) * 4u - 1u, xh = unsigned(M) - 1u;

        es::simd<float, RC * 16> acc = 0.0f;
        if (tid < wk) {
            #pragma nounroll
            for (int b = tid; b < nb; b += wk) q6k_block<RC>(band + size_t(b) * kQ6KTileBytes, X, xw, xh, xw, b, acc);
        }
        slm_park<RC>(tid, acc, 0u);
        es::barrier();
        float* y = (first ? Y0 : Y1) + size_t(tn) * 16u;
        const int pitch = first ? N0 : N1;
        for (int m = tid; m < M; m += WK) {
            const es::simd<float, 16> v = first ? slm_sum<RC, WK0>(m, 0u) : slm_sum<RC, WK1>(m, 0u);
            es::block_store<float, 16>(y + size_t(m) * size_t(pitch), v);
        }
    }
};

// Forward RoPE of one reduced 16-wide row of a rope tile (tile % 32 = 28 + r): lanes (2j, 2j + 1) are the pair
// p = 8 r + j. detail::rotate with separately rounded products (see the header comment for the XOR).
ESIMD_INLINE es::simd<float, 16> rope16(es::simd<float, 16> v, const float* cs_row, int r,
                                        uint32_t zero) SYCL_ESIMD_FUNCTION {
    auto rounded = [zero](es::simd<float, 8> p) SYCL_ESIMD_FUNCTION {
        es::simd<uint32_t, 8> b = p.template bit_cast_view<uint32_t>();
        b ^= zero;
        return es::simd<float, 8>(b.template bit_cast_view<float>());
    };
    const es::simd<float, 8> c = es::block_load<float, 8>(cs_row + r * 8);
    const es::simd<float, 8> s = es::block_load<float, 8>(cs_row + kRopePairs + r * 8);
    const es::simd<float, 8> x = v.template select<8, 2>(0);
    const es::simd<float, 8> y = v.template select<8, 2>(1);
    const es::simd<float, 8> xc = rounded(x * c), ys = rounded(y * s);
    const es::simd<float, 8> xs = rounded(x * s), yc = rounded(y * c);
    v.template select<8, 2>(0) = xc - ys;
    v.template select<8, 2>(1) = xs + yc;
    return v;
}

template <int RC, int WG_K>
ESIMD_INLINE void reduce_store_rope(int tid, int M, int tile, es::simd<float, RC * 16>& acc, float* y, int y_pitch,
                                    const float* cs) SYCL_ESIMD_FUNCTION {
    slm_park<RC>(tid, acc, 0u);
    es::barrier();
    const int r = tile % (kHeadDim / 16) - (kHeadDim - kRopeDim) / 16;
    const uint32_t zero = uint32_t(M) >> 31;   // M >= 1 is validated on the host
    for (int m = tid; m < M; m += WG_K) {
        es::simd<float, 16> v = slm_sum<RC, WG_K>(m, 0u);
        if (r >= 0) v = rope16(v, cs + size_t(m) * kCsPitch, r, zero);
        es::block_store<float, 16>(y + size_t(m) * size_t(y_pitch), v);
    }
}

// 6. wq_b on Q8_0_P + RoPE: EsimdQ8PDpasKernel<RC, 1, WG_K> per 16-row tile, rotated before the store.
template <int RC, int WG_K>
struct EsimdQ8PWqbRopeKernel : Props {
    static_assert(RC == 4 || RC == 8);
    const uint8_t* W;
    const float* X;
    float* Y;
    const float* cs;
    int N, K, M;

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<static_cast<uint32_t>(WG_K * RC * 16 * 4)>();
        const int tid = int(it.get_local_id(1));
        const int tile = int(it.get_group(0)), n0 = tile * 16;
        const Q8Plane pl = q8_plane(W, N, K);
        const unsigned xw = unsigned(K) * 4u - 1u, xh = unsigned(M) - 1u;
        es::simd<float, RC * 16> acc = 0.0f;
        #pragma nounroll
        for (int p = tid; p < K / 64; p += WG_K) {
            const int k0 = p * 64;
            const es::simd<hf, RC * 16> a0 = load_x_hf<RC>(X, xw, xh, xw, k0 + 0);
            const es::simd<hf, RC * 16> a1 = load_x_hf<RC>(X, xw, xh, xw, k0 + 16);
            const es::simd<hf, RC * 16> a2 = load_x_hf<RC>(X, xw, xh, xw, k0 + 32);
            const es::simd<hf, RC * 16> a3 = load_x_hf<RC>(X, xw, xh, xw, k0 + 48);
            q8p_pair<RC>(pl, p, n0, a0, a1, a2, a3, acc);
        }
        reduce_store_rope<RC, WG_K>(tid, M, tile, acc, Y + n0, N, cs);
    }
};

// 7. wq_b on XMX-Q6_K + RoPE: EsimdDenseQ6KDpasKernel's K split per 16-row tile, rotated before the store.
template <int RC, int WG_K>
struct EsimdQ6KXmxWqbRopeKernel : Props {
    static_assert(RC == 4 || RC == 8);
    const uint8_t* W;
    const float* X;
    float* Y;
    const float* cs;
    int N, K, M;

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<static_cast<uint32_t>(WG_K * RC * 16 * 4)>();
        const int tid = int(it.get_local_id(1));
        const int tile = int(it.get_group(0)), nb = K / 256;
        const uint8_t* band = W + size_t(tile) * size_t(nb) * kQ6KTileBytes;
        const unsigned xw = unsigned(K) * 4u - 1u, xh = unsigned(M) - 1u;
        es::simd<float, RC * 16> acc = 0.0f;
        #pragma nounroll
        for (int base = 0; base < nb; base += WG_K) {
            const int b = base + tid;
            if (b < nb) q6k_block<RC>(band + size_t(b) * kQ6KTileBytes, X, xw, xh, xw, b, acc);
        }
        reduce_store_rope<RC, WG_K>(tid, M, tile, acc, Y + size_t(tile) * 16u, N, cs);
    }
};
#endif // !B70_XE_LPG

// SPMD cos / sin table with the properties and expressions of dsv41_attn::rope_last64_inplace_f32 (both of its
// paths): cs[m * 64 + p] = cos(angle) * magnitude, cs[m * 64 + 32 + p] = sin(angle) * magnitude.
// PosDev (Wave-22E): row m's position is pos_dev[m]; the linear instantiation never reads pos_dev.
template <bool PosDev = false>
struct RopeCsTableKernel : Props {
    float* cs;
    int pos0;
    ::b70::dsv41_attn::detail::Rope rope;
    int M;
    const int32_t* pos_dev = nullptr;
    void operator()(sycl::nd_item<1> it) const {
        const int m = static_cast<int>(it.get_group(0));
        if (m >= M) return;
        const int pair = static_cast<int>(it.get_local_linear_id());
        const int pos = PosDev ? static_cast<int>(pos_dev[m]) : pos0 + m;
        const float theta = rope.angle(pos, pair);
        const float c = sycl::cos(theta) * rope.magnitude;
        const float s = sycl::sin(theta) * rope.magnitude;
        cs[size_t(m) * kCsPitch + pair] = c;
        cs[size_t(m) * kCsPitch + kRopePairs + pair] = s;
    }
};

} // namespace detail

// =====================================================================================================================
// Public predicates and launchers. x_pitch / y_pitch = 0 select the dense [M, G * K] / [M, G * N] layout.
// =====================================================================================================================

// 1. Q8_0_P attn_output_a: W holds G consecutive Q8_0_P planes of N rows ([N, K] int8 then [N, K / 32] FP16 scales).
inline bool can_launch_q8p_strided_wo_a(const sycl::queue& q, uint32_t wtype, const void* W, const float* X,
                                        const float* Y, int M, int N = kOLora, int K = kOGroupIn, int G = kOGroups,
                                        int x_pitch = 0, int y_pitch = 0) {
#ifdef B70_XE_LPG
    (void)q; (void)wtype; (void)W; (void)X; (void)Y; (void)M; (void)N; (void)K; (void)G; (void)x_pitch; (void)y_pitch;
    return false;
#else
    using namespace detail;
    if (!q.is_in_order() || wtype != GGML_Q8_0_P || !rows_ok(M) || G < 1 || G > 64 || !dense_ok(N, K) ||
        !q8p_wg_k(N, K))
        return false;
    if (!x_pitch) x_pitch = G * K;
    if (!y_pitch) y_pitch = G * N;
    const size_t wb = size_t(G) * q8p_plane_bytes(N, K);
    return aligned(W, 64) && q8p_plane_bytes(N, K) % 64 == 0 && x_ok(X, x_pitch, G * K) && y_ok(Y, y_pitch, G * N) &&
           disjoint(Y, rows_span(M, y_pitch), W, wb) && disjoint(Y, rows_span(M, y_pitch), X, rows_span(M, x_pitch));
#endif
}

[[nodiscard]] inline bool try_launch_q8p_strided_wo_a(sycl::queue& q, uint32_t wtype, const void* W, const float* X,
                                                      float* Y, int M, int N = kOLora, int K = kOGroupIn,
                                                      int G = kOGroups, int x_pitch = 0, int y_pitch = 0) {
    if (!can_launch_q8p_strided_wo_a(q, wtype, W, X, Y, M, N, K, G, x_pitch, y_pitch)) return false;
#ifdef B70_XE_LPG
    return false;
#else
    using namespace detail;
    if (!x_pitch) x_pitch = G * K;
    if (!y_pitch) y_pitch = G * N;
    const auto* w = static_cast<const uint8_t*>(W);
    const size_t plane = q8p_plane_bytes(N, K), tiles = size_t(G) * size_t(N / 16);
    auto launch = [&]<int RC, int WK>() {
        return q.parallel_for(tile_range<WK>(tiles),
                              EsimdQ8PStridedWoAKernel<RC, WK>{{}, w, X, Y, plane, N, K, M, x_pitch, y_pitch});
    };
    const bool wk16 = q8p_wg_k(N, K) == 16;
    const sycl::event ev = M <= 4
        ? (wk16 ? launch.template operator()<4, 16>() : launch.template operator()<4, 20>())
        : (wk16 ? launch.template operator()<8, 16>() : launch.template operator()<8, 20>());
    ::b70::prof_emit(ev);
    return true;
#endif
}

// 2. XMX-Q6_K attn_output_a: W holds G consecutive in-place XMX bands of N rows (repack_dense_to_xmx_gpu_inplace).
inline bool can_launch_q6k_xmx_strided_wo_a(const sycl::queue& q, uint32_t wtype, const void* W, const float* X,
                                            const float* Y, int M, int N = kOLora, int K = kOGroupIn,
                                            int G = kOGroups, int x_pitch = 0, int y_pitch = 0) {
#ifdef B70_XE_LPG
    (void)q; (void)wtype; (void)W; (void)X; (void)Y; (void)M; (void)N; (void)K; (void)G; (void)x_pitch; (void)y_pitch;
    return false;
#else
    using namespace detail;
    if (!q.is_in_order() || wtype != GGML_Q6_K || !rows_ok(M) || G < 1 || G > 64 || !dense_ok(N, K) ||
        !q6k_wg_k(N, K, M))
        return false;
    if (!x_pitch) x_pitch = G * K;
    if (!y_pitch) y_pitch = G * N;
    const size_t wb = size_t(G) * q6k_plane_bytes(N, K);
    return aligned(W, 16) && b70::dense_kquant_iq4xs_dpas::is_dense_dpas_eligible(GGML_Q6_K, W, N, K) &&
           x_ok(X, x_pitch, G * K) && y_ok(Y, y_pitch, G * N) &&
           disjoint(Y, rows_span(M, y_pitch), W, wb) && disjoint(Y, rows_span(M, y_pitch), X, rows_span(M, x_pitch));
#endif
}

[[nodiscard]] inline bool try_launch_q6k_xmx_strided_wo_a(sycl::queue& q, uint32_t wtype, const void* W,
                                                          const float* X, float* Y, int M, int N = kOLora,
                                                          int K = kOGroupIn, int G = kOGroups, int x_pitch = 0,
                                                          int y_pitch = 0) {
    if (!can_launch_q6k_xmx_strided_wo_a(q, wtype, W, X, Y, M, N, K, G, x_pitch, y_pitch)) return false;
#ifdef B70_XE_LPG
    return false;
#else
    using namespace detail;
    if (!x_pitch) x_pitch = G * K;
    if (!y_pitch) y_pitch = G * N;
    const auto* w = static_cast<const uint8_t*>(W);
    const size_t plane = q6k_plane_bytes(N, K), tiles = size_t(G) * size_t(N / 16);
    auto launch = [&]<int RC, int WK>() {
        return q.parallel_for(tile_range<WK>(tiles),
                              EsimdQ6KXmxStridedWoAKernel<RC, WK>{{}, w, X, Y, plane, N, K, M, x_pitch, y_pitch});
    };
    auto by_split = [&]<int RC>() {
        switch (q6k_wg_k(N, K, M)) {
            case 16: return launch.template operator()<RC, 16>();
            case 4:  return launch.template operator()<RC, 4>();
            default: return launch.template operator()<RC, 2>();
        }
    };
    const sycl::event ev = M <= 4 ? by_split.template operator()<4>() : by_split.template operator()<8>();
    ::b70::prof_emit(ev);
    return true;
#endif
}

// 3. Q8_0_P attn_q_a ([K -> N0]) + attn_kv ([K -> N1]) on X [M, K]: Y0 [M, N0], Y1 [M, N1]. Both projections must
// have the same shipped K split (true for 5120 -> 1280 / 512); the fused split is instantiated for WG_K = 20.
inline bool can_launch_q8p_dual_qkv(const sycl::queue& q, uint32_t wtype0, uint32_t wtype1, const void* W0,
                                    const void* W1, const float* X, const float* Y0, const float* Y1, int M,
                                    int N0 = kQLora, int N1 = kKvDim, int K = kEmbd) {
#ifdef B70_XE_LPG
    (void)q; (void)wtype0; (void)wtype1; (void)W0; (void)W1; (void)X; (void)Y0; (void)Y1; (void)M; (void)N0; (void)N1;
    (void)K;
    return false;
#else
    using namespace detail;
    if (!q.is_in_order() || wtype0 != GGML_Q8_0_P || wtype1 != GGML_Q8_0_P || !rows_ok(M) ||
        !dense_ok(N0, K) || !dense_ok(N1, K) || q8p_wg_k(N0, K) != 20 || q8p_wg_k(N1, K) != 20)
        return false;
    const size_t w0 = q8p_plane_bytes(N0, K), w1 = q8p_plane_bytes(N1, K);
    const size_t y0 = rows_span(M, N0), y1 = rows_span(M, N1), x = rows_span(M, K);
    return aligned(W0, 64) && aligned(W1, 64) && x_ok(X, K, K) && y_ok(Y0, N0, N0) && y_ok(Y1, N1, N1) &&
           disjoint(Y0, y0, Y1, y1) && disjoint(Y0, y0, X, x) && disjoint(Y1, y1, X, x) &&
           disjoint(Y0, y0, W0, w0) && disjoint(Y0, y0, W1, w1) && disjoint(Y1, y1, W0, w0) &&
           disjoint(Y1, y1, W1, w1);
#endif
}

[[nodiscard]] inline bool try_launch_q8p_dual_qkv(sycl::queue& q, uint32_t wtype0, uint32_t wtype1, const void* W0,
                                                  const void* W1, const float* X, float* Y0, float* Y1, int M,
                                                  int N0 = kQLora, int N1 = kKvDim, int K = kEmbd) {
    if (!can_launch_q8p_dual_qkv(q, wtype0, wtype1, W0, W1, X, Y0, Y1, M, N0, N1, K)) return false;
#ifdef B70_XE_LPG
    return false;
#else
    using namespace detail;
    const auto* w0 = static_cast<const uint8_t*>(W0);
    const auto* w1 = static_cast<const uint8_t*>(W1);
    const size_t tiles = size_t(N0 / 16 + N1 / 16);
    auto launch = [&]<int RC>() {
        return q.parallel_for(tile_range<20>(tiles), EsimdQ8PDualQkvKernel<RC, 20>{{}, w0, w1, X, Y0, Y1, N0, N1, K, M});
    };
    const sycl::event ev = M <= 4 ? launch.template operator()<4>() : launch.template operator()<8>();
    ::b70::prof_emit(ev);
    return true;
#endif
}

// 4. Q8_0_P ffn_gate_shexp + ffn_up_shexp ([K -> N] each) on X [M, K], SwiGLU-clamped into A [M, N] (FP32, the
// launch_dsv41_swiglu_clamp output that the Balanced graph feeds to ffn_down_shexp).
inline bool can_launch_q8p_dual_shexp_swiglu(const sycl::queue& q, uint32_t wtype_gate, uint32_t wtype_up,
                                             const void* Wg, const void* Wu, const float* X, const float* A,
                                             float limit, int M, int N = kFf, int K = kEmbd) {
#ifdef B70_XE_LPG
    (void)q; (void)wtype_gate; (void)wtype_up; (void)Wg; (void)Wu; (void)X; (void)A; (void)limit; (void)M; (void)N;
    (void)K;
    return false;
#else
    using namespace detail;
    if (!q.is_in_order() || wtype_gate != GGML_Q8_0_P || wtype_up != GGML_Q8_0_P || !rows_ok(M) ||
        !dense_ok(N, K) || q8p_wg_k(N, K) != 20 || !(limit > 0.0f) || !(limit <= 3.0e38f))
        return false;
    const size_t w = q8p_plane_bytes(N, K), a = rows_span(M, N), x = rows_span(M, K);
    return aligned(Wg, 64) && aligned(Wu, 64) && x_ok(X, K, K) && y_ok(A, N, N) &&
           disjoint(A, a, X, x) && disjoint(A, a, Wg, w) && disjoint(A, a, Wu, w);
#endif
}

[[nodiscard]] inline bool try_launch_q8p_dual_shexp_swiglu(sycl::queue& q, uint32_t wtype_gate, uint32_t wtype_up,
                                                           const void* Wg, const void* Wu, const float* X, float* A,
                                                           float limit, int M, int N = kFf, int K = kEmbd) {
    if (!can_launch_q8p_dual_shexp_swiglu(q, wtype_gate, wtype_up, Wg, Wu, X, A, limit, M, N, K)) return false;
#ifdef B70_XE_LPG
    return false;
#else
    using namespace detail;
    const auto* wg = static_cast<const uint8_t*>(Wg);
    const auto* wu = static_cast<const uint8_t*>(Wu);
    auto launch = [&]<int RC>() {
        return q.parallel_for(tile_range<20>(size_t(N / 16)),
                              EsimdQ8PDualShexpSwigluKernel<RC, 20>{{}, wg, wu, X, A, limit, N, K, M});
    };
    const sycl::event ev = M <= 4 ? launch.template operator()<4>() : launch.template operator()<8>();
    ::b70::prof_emit(ev);
    return true;
#endif
}


// =====================================================================================================================
// Wave-21U Track A
// =====================================================================================================================
// 5. XMX-Q6_K attn_q_a ([K -> N0]) + attn_kv ([K -> N1]) on X [M, K]: Y0 [M, N0], Y1 [M, N1], each 0-ULP equal to
// launch_dense_dpas_m8 on its weight (same per-projection K split; instantiated for the splits 5120 -> 1280 / 512 use).
inline bool can_launch_q6k_xmx_dual_qkv(const sycl::queue& q, uint32_t t0, uint32_t t1, const void* W0, const void* W1,
                                        const float* X, const float* Y0, const float* Y1, int M, int N0 = kQLora,
                                        int N1 = kKvDim, int K = kEmbd) {
#if defined(B70_XE_LPG)
    (void)q; (void)t0; (void)t1; (void)W0; (void)W1; (void)X; (void)Y0; (void)Y1; (void)M; (void)N0; (void)N1; (void)K;
    return false;
#else
    using namespace detail;
    namespace dk = b70::dense_kquant_iq4xs_dpas;
    if (!q.is_in_order() || t0 != GGML_Q6_K || t1 != GGML_Q6_K || !rows_ok(M) || !dense_ok(N0, K) ||
        !dense_ok(N1, K) || q6k_wg_k(N0, K, M) != 4 || q6k_wg_k(N1, K, M) != 4 ||
        !dk::is_dense_dpas_eligible(GGML_Q6_K, W0, N0, K) || !dk::is_dense_dpas_eligible(GGML_Q6_K, W1, N1, K))
        return false;
    const size_t w0 = q6k_plane_bytes(N0, K), w1 = q6k_plane_bytes(N1, K);
    const size_t y0 = rows_span(M, N0), y1 = rows_span(M, N1), x = rows_span(M, K);
    return x_ok(X, K, K) && y_ok(Y0, N0, N0) && y_ok(Y1, N1, N1) && disjoint(Y0, y0, Y1, y1) &&
           disjoint(Y0, y0, X, x) && disjoint(Y1, y1, X, x) && disjoint(Y0, y0, W0, w0) && disjoint(Y0, y0, W1, w1) &&
           disjoint(Y1, y1, W0, w0) && disjoint(Y1, y1, W1, w1);
#endif
}

[[nodiscard]] inline bool try_launch_q6k_xmx_dual_qkv(sycl::queue& q, uint32_t t0, uint32_t t1, const void* W0,
                                                      const void* W1, const float* X, float* Y0, float* Y1, int M,
                                                      int N0 = kQLora, int N1 = kKvDim, int K = kEmbd) {
    if (!can_launch_q6k_xmx_dual_qkv(q, t0, t1, W0, W1, X, Y0, Y1, M, N0, N1, K)) return false;
#if defined(B70_XE_LPG)
    return false;
#else
    using namespace detail;
    const auto* w0 = static_cast<const uint8_t*>(W0);
    const auto* w1 = static_cast<const uint8_t*>(W1);
    const size_t tiles = size_t(N0 / 16 + N1 / 16);
    // q6k_wg_k(N0) == q6k_wg_k(N1) == 4 is checked above: the only split pair 5120 -> 1280 / 512 selects.
    auto launch = [&]<int RC>() {
        return q.parallel_for(tile_range<4>(tiles),
                              EsimdQ6KXmxDualQkvKernel<RC, 4, 4>{{}, w0, w1, X, Y0, Y1, N0, N1, K, M});
    };
    const sycl::event ev = M <= 4 ? launch.template operator()<4>() : launch.template operator()<8>();
    ::b70::prof_emit(ev);
    return true;
#endif
}

// Fills rope_cs [M, 64] (64-byte aligned) for positions pos0 .. pos0 + M - 1 (or pos_dev[0 .. M), Wave-22E) and RoPE
// ratio 0..2. pos_dev must be 4-byte aligned and must not overlap rope_cs.
[[nodiscard]] inline bool try_launch_rope_cs_table(sycl::queue& q, float* rope_cs, int pos0, int M, int ratio,
                                                   const int32_t* pos_dev = nullptr) {
    if (!q.is_in_order() || !detail::aligned(rope_cs, 64) || !valid_rope_args(pos0, M, ratio)) return false;
    if (pos_dev && (!detail::aligned(pos_dev, 4) ||
                    !detail::disjoint(rope_cs, rope_cs_floats(M) * sizeof(float), pos_dev, size_t(M) * sizeof(int32_t))))
        return false;
    const auto rope = ::b70::dsv41_attn::detail::resolve_rope(ratio);
    const sycl::nd_range<1> range{size_t(M) * size_t(kRopePairs), size_t(kRopePairs)};
    ::b70::prof_emit(pos_dev
        ? q.parallel_for(range, detail::RopeCsTableKernel<true>{{}, rope_cs, pos0, rope, M, pos_dev})
        : q.parallel_for(range, detail::RopeCsTableKernel<false>{{}, rope_cs, pos0, rope, M}));
    return true;
}

namespace detail {
// wq_b + RoPE I/O: X [M, K], Y [M, N] (N = heads x 512), rope_cs [M, 64] scratch; Y and rope_cs overlap nothing.
// Optional pos_dev [M] int32 (Wave-22E): 4-byte aligned, read only, overlapping neither Y nor rope_cs.
inline bool wqb_rope_io_ok(const void* W, size_t wb, const float* X, const float* Y, const float* cs, int M, int N,
                           int K, int pos0, int ratio, const int32_t* pos_dev = nullptr) noexcept {
    if (!rows_ok(M) || !valid_rope_args(pos0, M, ratio) || N % kHeadDim || !dense_ok(N, K) || !aligned(cs, 64))
        return false;
    const size_t y = rows_span(M, N), x = rows_span(M, K), c = rope_cs_floats(M) * sizeof(float);
    const size_t p = size_t(M) * sizeof(int32_t);
    if (pos_dev && (!aligned(pos_dev, 4) || !disjoint(Y, y, pos_dev, p) || !disjoint(cs, c, pos_dev, p)))
        return false;
    return x_ok(X, K, K) && y_ok(Y, N, N) && disjoint(Y, y, X, x) && disjoint(Y, y, W, wb) && disjoint(Y, y, cs, c) &&
           disjoint(cs, c, X, x) && disjoint(cs, c, W, wb);
}
} // namespace detail

// 6. Q8_0_P wq_b ([K -> N]) on X [M, K] + forward RoPE of the last 64 dims of each 512-dim head, into Y [M, N]:
// bit-identical to launch_q8p_dpas_m8 followed by rope_last64_inplace_f32(q, Y, pos0, pos_dev, M, N / 512, 512,
// ratio, true). rope_cs [M, 64] is scratch (filled here). pos_dev: optional per-row positions (Wave-22E).
inline bool can_launch_q8p_wqb_rope(const sycl::queue& q, uint32_t wtype, const void* W, const float* X,
                                    const float* Y, const float* rope_cs, int M, int pos0, int ratio, int N = kQDim,
                                    int K = kQLora, const int32_t* pos_dev = nullptr) {
#if defined(B70_XE_LPG)
    (void)q; (void)wtype; (void)W; (void)X; (void)Y; (void)rope_cs; (void)M; (void)pos0; (void)ratio; (void)N; (void)K;
    (void)pos_dev;
    return false;
#else
    using namespace detail;
    return q.is_in_order() && wtype == GGML_Q8_0_P && dense_ok(N, K) && q8p_wg_k(N, K) == 20 && aligned(W, 64) &&
           q8p_plane_bytes(N, K) % 64 == 0 &&
           wqb_rope_io_ok(W, q8p_plane_bytes(N, K), X, Y, rope_cs, M, N, K, pos0, ratio, pos_dev);
#endif
}

[[nodiscard]] inline bool try_launch_q8p_wqb_rope(sycl::queue& q, uint32_t wtype, const void* W, const float* X,
                                                  float* Y, float* rope_cs, int M, int pos0, int ratio,
                                                  int N = kQDim, int K = kQLora, const int32_t* pos_dev = nullptr) {
    if (!can_launch_q8p_wqb_rope(q, wtype, W, X, Y, rope_cs, M, pos0, ratio, N, K, pos_dev)) return false;
#if defined(B70_XE_LPG)
    return false;
#else
    using namespace detail;
    if (!try_launch_rope_cs_table(q, rope_cs, pos0, M, ratio, pos_dev)) return false;
    const auto* w = static_cast<const uint8_t*>(W);
    auto launch = [&]<int RC>() {
        return q.parallel_for(tile_range<20>(size_t(N / 16)),
                              EsimdQ8PWqbRopeKernel<RC, 20>{{}, w, X, Y, rope_cs, N, K, M});
    };
    const sycl::event ev = M <= 4 ? launch.template operator()<4>() : launch.template operator()<8>();
    ::b70::prof_emit(ev);
    return true;
#endif
}

// 7. XMX-Q6_K wq_b + RoPE: bit-identical to launch_dense_dpas_m8 followed by the same rope_last64_inplace_f32
// (pos_dev as in 6).
inline bool can_launch_q6k_xmx_wqb_rope(const sycl::queue& q, uint32_t wtype, const void* W, const float* X,
                                        const float* Y, const float* rope_cs, int M, int pos0, int ratio,
                                        int N = kQDim, int K = kQLora, const int32_t* pos_dev = nullptr) {
#if defined(B70_XE_LPG)
    (void)q; (void)wtype; (void)W; (void)X; (void)Y; (void)rope_cs; (void)M; (void)pos0; (void)ratio; (void)N; (void)K;
    (void)pos_dev;
    return false;
#else
    using namespace detail;
    return q.is_in_order() && wtype == GGML_Q6_K && dense_ok(N, K) && q6k_wg_k(N, K, M) == 2 &&
           b70::dense_kquant_iq4xs_dpas::is_dense_dpas_eligible(GGML_Q6_K, W, N, K) &&
           wqb_rope_io_ok(W, q6k_plane_bytes(N, K), X, Y, rope_cs, M, N, K, pos0, ratio, pos_dev);
#endif
}

[[nodiscard]] inline bool try_launch_q6k_xmx_wqb_rope(sycl::queue& q, uint32_t wtype, const void* W, const float* X,
                                                      float* Y, float* rope_cs, int M, int pos0, int ratio,
                                                      int N = kQDim, int K = kQLora,
                                                      const int32_t* pos_dev = nullptr) {
    if (!can_launch_q6k_xmx_wqb_rope(q, wtype, W, X, Y, rope_cs, M, pos0, ratio, N, K, pos_dev)) return false;
#if defined(B70_XE_LPG)
    return false;
#else
    using namespace detail;
    if (!try_launch_rope_cs_table(q, rope_cs, pos0, M, ratio, pos_dev)) return false;
    const auto* w = static_cast<const uint8_t*>(W);
    auto launch = [&]<int RC>() {
        return q.parallel_for(tile_range<2>(size_t(N / 16)),
                              EsimdQ6KXmxWqbRopeKernel<RC, 2>{{}, w, X, Y, rope_cs, N, K, M});
    };
    const sycl::event ev = M <= 4 ? launch.template operator()<4>() : launch.template operator()<8>();
    ::b70::prof_emit(ev);
    return true;
#endif
}

} // namespace b70::dsv41_unsloth_bal
#endif // B70_SHARED_HOST_ONLY
