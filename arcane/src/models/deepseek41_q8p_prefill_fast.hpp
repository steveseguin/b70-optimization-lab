#pragma once
// Wave-21U Track A: Balanced Unsloth DeepSeek-V4.1-Flash-1214 UD-IQ2_XXS Q8_0_P FP16-XMX prefill kernels, M >= 17.
//
// Blocks 0..26 of Unsloth's GGUF keep attn_q_a / attn_kv / ffn_{gate,up}_shexp (and wq_b) as Q8_0 (Balanced repacks
// them to planar GGML_Q8_0_P). The Balanced prefill runs each projection through
// dsv41_fast::launch_dsv41_q8p_fp16_prepacked (EsimdXmxQ8PFp16Kernel<MT, NSG, false>, xe2_gemv.hpp) on the FP16
// prepacked activations P [M, K]. Every output there is one chain over the 32-K blocks b = 0..K/32-1 of
// acc = dpas(acc, vnni(b, k 0..15), A), acc = dpas(acc, vnni(b, k 16..31), A), with vnni = half(int8) * half(d); the
// tile shape (MT, NSG) only regroups outputs. The kernels below run that chain unchanged:
//
//   1. try_launch_q8p_fp16_dual_qkv            attn_q_a (N0) + attn_kv (N1) in one launch on the shared P:
//                                              0-ULP (memcmp) vs the two shipped launches.
//   2. try_launch_q8p_fp16_dual_shexp_swiglu_f16  gate + up on the same A tiles, then the clamped SwiGLU and the FP16
//                                              store of launch_dsv41_swiglu_clamp_f16 in registers (A_hf [M, FF],
//                                              the input sh_down reads). Projections identical; the activation uses
//                                              es::exp (the shipped kernel sycl::exp), so an FP16 output can sit one
//                                              FP16 ULP away from the shipped one (counted by the gate).
//   3. try_launch_q8p_fp16_wqb_rope             wq_b (N = 64 x 512, K = 1280) + forward RoPE of tiles 28..31 of each
//                                              head from a cos | sin table (dsv41_unsloth_bal::try_launch_rope_cs_table,
//                                              the expressions of rope_last64_inplace_f32), products rounded one by
//                                              one: 0-ULP vs the shipped launch followed by rope_last64_inplace_f32.
//
// Every kernel: grf_size<128> + sub_group_size<16> in one property list, in-order queue, 0 B spill / private / scratch
// (.ze_info audited by tests/test_dsv41_w21u_unsloth_bal_gpu.py). Opt-in; not wired into the graph.
//
// Card-4 cold-DRAM 0/1/1/0 ABBA (27 layers of distinct weights, two fresh processes, 2026-12-16), shipped -> fused:
//   1. dual QKV      M = 256: 1.996-2.015x (157.8 -> 79.1 us)   M = 512: 1.439-1.478x (193.9 -> 131.2 us)
//   2. shexp SwiGLU  M = 256: 0.516-0.518x (220.4 -> 425.8 us)  M = 512: 0.807-0.809x (534.9 -> 662.7 us)  SLOWER:
//                    MT = 2 with both weights per thread loses to the shipped MT 4 / NSG 8 launches; do not wire.
//   3. wq_b + RoPE   M = 256: 1.091-1.110x (378.2 -> 346.7 us)  M = 512: 1.091-1.094x (820.7 -> 750.0 us)

#include "deepseek41_unsloth_bal_decode.hpp"

#include <cstddef>
#include <cstdint>

namespace b70::dsv41_q8p_pf {

inline constexpr int kEmbd = 5120, kQLora = 1280, kKvDim = 512, kFf = 2304, kQDim = 64 * 512;
inline constexpr int kMinRows = 17;
inline constexpr size_t kMax2d = size_t(1) << 24;
#ifdef B70_SHARED_HOST_ONLY
using half_t = uint16_t;   // host-only builds have no sycl::half; every launcher declines there
#else
using half_t = sycl::half;
#endif

inline constexpr size_t q8p_bytes(int N, int K) noexcept { return size_t(N) * size_t(K) / 32u * 34u; }
inline bool overlap(const void* a, size_t an, const void* b, size_t bn) noexcept {
    const uintptr_t p = uintptr_t(a), q = uintptr_t(b);
    return !(p + an <= q || q + bn <= p);
}
inline bool al64(const void* p) noexcept { return p && (uintptr_t(p) & 63u) == 0; }
// N rows of whole 128-column work-groups, K in whole 256-blocks, M >= 17 rows, everything a 2D surface.
inline bool shape_ok(int N, int K, int M) noexcept {
    return M >= kMinRows && size_t(M) <= kMax2d && N >= 128 && N % 128 == 0 && size_t(N) * 4u <= kMax2d &&
           K >= 256 && K % 256 == 0 && size_t(K) * 2u <= kMax2d;
}
inline bool weight_ok(const void* W, int N, int K) noexcept {
    return al64(W) && (size_t(N) * size_t(K)) % 64u == 0;   // scale plane W + N K stays 64-byte aligned
}

#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)
namespace detail {
namespace es = sycl::ext::intel::esimd;
namespace esx = sycl::ext::intel::experimental::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
using hf = sycl::half;
using Props = ::b70::dsv41_unsloth_bal::detail::Props;
inline constexpr int kWgN = 8;

// One output tile column n0 of a Q8_0_P plane [N, K]: the EsimdXmxQ8PFp16Kernel main loop over all K / 32 blocks.
// NW weights share every A tile (NW = 2: gate and up of the same columns).
// Groups > 0 selects the reusable activation descriptor, with Groups planes per row.
template <int MT, int NW, int Groups = 0>
ESIMD_INLINE void q8p_fp16_chain(const uint8_t* const (&Wp)[NW], int N, int K, const hf* P, int M, int n0, int m0,
                                 es::simd<float, 128> (&acc)[NW][MT]) SYCL_ESIMD_FUNCTION {
    const int n_blocks = K / 32;
    const unsigned w_surf_w = unsigned(K) - 1u, w_surf_h = unsigned(N) - 1u;
    const unsigned d_surf_w = unsigned(n_blocks * 2) - 1u;
    const unsigned p_surf_w = unsigned(K * 2) - 1u, p_surf_h = unsigned(M) - 1u;
    #pragma unroll
    for (int w = 0; w < NW; ++w) {
        #pragma unroll
        for (int mi = 0; mi < MT; ++mi) acc[w][mi] = 0.0f;
    }
    esx::config_2d_mem_access<uint16_t, 16, 8, 1> xmsg(
        reinterpret_cast<const uint16_t*>(P), p_surf_w, p_surf_h,
        unsigned(size_t(Groups ? Groups : 1) * size_t(K) * 2u) - 1u, 0, 0);
    const uint32_t* scales[NW];
    #pragma unroll
    for (int w = 0; w < NW; ++w)
        scales[w] = reinterpret_cast<const uint32_t*>(Wp[w] + size_t(N) * size_t(K));
    for (int b0 = 0; b0 < n_blocks; b0 += 8) {
        es::simd<uint32_t, 64> d_tr[NW];
        #pragma unroll
        for (int w = 0; w < NW; ++w) {
            d_tr[w] = esx::lsc_load_2d<uint32_t, 4, 16, 1, true, false>(scales[w], d_surf_w, w_surf_h, d_surf_w, b0 >> 1, n0);
        }
        for (int bj = 0; bj < 8; ++bj) {
            const int b = b0 + bj;
            es::simd<uint32_t, 128> w_tr[NW];
            #pragma unroll
            for (int w = 0; w < NW; ++w) {
                w_tr[w] = esx::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(
                    reinterpret_cast<const uint32_t*>(Wp[w]), w_surf_w, w_surf_h, w_surf_w, b * 8, n0);
            }
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                es::simd<hf, 128> a_tiles[MT];
                #pragma unroll
                for (int mi = 0; mi < MT; ++mi) {
                    if constexpr (Groups > 0) {
                        xmsg.set_x(b * 32 + h * 16);
                        xmsg.set_y(m0 + mi * 8);
                        auto raw = esx::lsc_load_2d<uint16_t, 16, 8>(xmsg);
                        a_tiles[mi] = raw.template bit_cast_view<hf>();
                    } else {
                        a_tiles[mi] = esx::lsc_load_2d<hf, 16, 8, 1, false, false>(
                            P, p_surf_w, p_surf_h, p_surf_w, b * 32 + h * 16, m0 + mi * 8);
                    }
                }
                #pragma unroll
                for (int w = 0; w < NW; ++w) {
                    const es::simd<uint32_t, 16> dp = d_tr[w].template select<16, 1>((bj >> 1) * 16);
                    es::simd<uint16_t, 16> d16 = ((bj & 1) == 0) ? (dp & 0xFFFFu) : (dp >> 16);
                    const es::simd<hf, 16> dh = d16.template bit_cast_view<hf>();
                    es::simd<uint32_t, 64> w4 = w_tr[w].template select<64, 1>(h * 64);
                    es::simd<hf, 256> b_vnni;
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const es::simd<uint32_t, 16> u = w4.template select<16, 1>(j * 16);
                        const es::simd<int8_t, 16> c0 = (u & 0xFFu);
                        const es::simd<int8_t, 16> c1 = ((u >> 8) & 0xFFu);
                        const es::simd<int8_t, 16> c2 = ((u >> 16) & 0xFFu);
                        const es::simd<int8_t, 16> c3 = (u >> 24);
                        b_vnni.template select<16, 2>(j * 64 + 0) = es::simd<hf, 16>(c0) * dh;
                        b_vnni.template select<16, 2>(j * 64 + 1) = es::simd<hf, 16>(c1) * dh;
                        b_vnni.template select<16, 2>(j * 64 + 32) = es::simd<hf, 16>(c2) * dh;
                        b_vnni.template select<16, 2>(j * 64 + 33) = es::simd<hf, 16>(c3) * dh;
                    }
                    #pragma unroll
                    for (int mi = 0; mi < MT; ++mi) acc[w][mi] = xmx::dpas<8, 8, float>(acc[w][mi], b_vnni, a_tiles[mi]);
                }
            }
        }
    }
}

// Rows m0 + 8 mi .. of one 16-column tile into Y [M, N] (FP32): a 2D store for full 8-row groups, rows below M else.
template <int MT>
ESIMD_INLINE void store_f32(float* Y, int N, int M, int n0, int m0, es::simd<float, 128> (&acc)[MT]) SYCL_ESIMD_FUNCTION {
    const unsigned y_surf_w = unsigned(N * 4) - 1u, y_surf_h = unsigned(M) - 1u;
    #pragma unroll
    for (int mi = 0; mi < MT; ++mi) {
        const int row = m0 + mi * 8;
        if (row >= M) continue;
        if (row + 8 <= M) {
            esx::lsc_store_2d<float, 16, 8>(Y, y_surf_w, y_surf_h, y_surf_w, n0, row, acc[mi]);
        } else {
            #pragma unroll
            for (int r = 0; r < 8; ++r)
                if (row + r < M)
                    es::block_store<float, 16>(Y + size_t(row + r) * size_t(N) + n0, acc[mi].template select<16, 1>(r * 16));
        }
    }
}

// 1. attn_q_a + attn_kv: column tiles [0, N0) read Wq -> Yq [M, N0], [N0, N0 + N1) read Wkv -> Ykv [M, N1].
template <int MT>
struct EsimdQ8PFp16DualQkvKernel : Props {
    const uint8_t* Wq;
    const uint8_t* Wkv;
    const hf* P;
    float* Yq;
    float* Ykv;
    int N0, N1, K, M;

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        const int n_all = (int(it.get_group(0)) * kWgN + int(it.get_local_id(0))) * 16;
        const int m0 = int(it.get_group(1)) * (MT * 8);
        if (n_all >= N0 + N1 || m0 >= M) return;
        const bool first = n_all < N0;
        const int N = first ? N0 : N1, n0 = first ? n_all : n_all - N0;
        const uint8_t* const Wp[1] = {first ? Wq : Wkv};
        es::simd<float, 128> acc[1][MT];
        q8p_fp16_chain<MT, 1>(Wp, N, K, P, M, n0, m0, acc);
        store_f32<MT>(first ? Yq : Ykv, N, M, n0, m0, acc[0]);
    }
};

// 2. gate + up + SwiGLU clamp -> FP16 A_hf [M, FF] (SwiGluClampF16Kernel's expressions, es::exp for sycl::exp).
template <int MT>
struct EsimdQ8PFp16DualShexpSwigluF16Kernel : Props {
    const uint8_t* Wg;
    const uint8_t* Wu;
    const hf* P;
    hf* A;
    float limit;
    int FF, K, M;

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        const int n0 = (int(it.get_group(0)) * kWgN + int(it.get_local_id(0))) * 16;
        const int m0 = int(it.get_group(1)) * (MT * 8);
        if (n0 >= FF || m0 >= M) return;
        const uint8_t* const Wp[2] = {Wg, Wu};
        es::simd<float, 128> acc[2][MT];
        q8p_fp16_chain<MT, 2>(Wp, FF, K, P, M, n0, m0, acc);
        const unsigned a_surf_w = unsigned(FF * 2) - 1u, a_surf_h = unsigned(M) - 1u;
        #pragma unroll
        for (int mi = 0; mi < MT; ++mi) {
            const int row = m0 + mi * 8;
            if (row >= M) continue;
            const es::simd<float, 128> g = es::min(acc[0][mi], limit);
            const es::simd<float, 128> u = es::max(es::min(acc[1][mi], limit), -limit);
            const es::simd<float, 128> den = 1.0f + es::exp(-g);
            const es::simd<float, 128> v = es::div_ieee(g, den) * u;
            es::simd<hf, 128> h = es::simd<hf, 128>(es::min(es::max(v, -65504.0f), 65504.0f));
            if (row + 8 <= M) {
                esx::lsc_store_2d<hf, 16, 8>(A, a_surf_w, a_surf_h, a_surf_w, n0, row, h);
            } else {
                #pragma unroll
                for (int r = 0; r < 8; ++r)
                    if (row + r < M)
                        es::block_store<hf, 16>(A + size_t(row + r) * size_t(FF) + n0, h.template select<16, 1>(r * 16));
            }
        }
    }
};

// Same FP16 chain as wq_b, with eight independently packed planes and an
// interleaved row pitch. The 2D surface zero-fills loads past the last row.
struct EsimdQ8PFp16GroupedWoAV2Kernel : Props {
    const uint8_t* W;
    const hf* P;
    hf* Y;
    int M;

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        constexpr int N = 1024, K = 4096, G = 8, MT = 4;
        const int tile = int(it.get_group(0)) * kWgN + int(it.get_local_id(0));
        const int g = tile / (N / 16), n0 = tile % (N / 16) * 16;
        const int m0 = int(it.get_group(1)) * (MT * 8);
        const uint8_t* const Wp[1] = {W + g * q8p_bytes(N, K)};
        es::simd<float, 128> acc[1][MT];
        q8p_fp16_chain<MT, 1, G>(Wp, N, K, P + g * K, M, n0, m0, acc);
        hf* y = Y + g * N;
        #pragma unroll
        for (int mi = 0; mi < MT; ++mi) {
            const int row = m0 + mi * 8;
            if (row >= M) continue;
            if (row + 8 <= M) {
                es::simd<hf, 128> v = es::min(es::max(acc[0][mi], -65504.0f), 65504.0f);
                esx::lsc_store_2d<hf, 16, 8>(y, N * 2 - 1, M - 1, G * N * 2 - 1, n0, row, v);
            } else {
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    if (row + r >= M) continue;
                    const auto v = acc[0][mi].template select<16, 1>(r * 16).read();
                    es::block_store<hf, 16>(y + size_t(row + r) * (G * N) + n0,
                                            es::simd<hf, 16>(es::min(es::max(v, -65504.0f), 65504.0f)));
                }
            }
        }
    }
};

// 3. wq_b + RoPE: tiles 28..31 of every 32-tile head rotate pair 8 r + j (lanes 2j, 2j + 1) of each row with
// cs [M, 64] (c | s), every product rounded on its own (dsv41_unsloth_bal::detail::rope16 with an opaque zero).
template <int MT, bool Reuse = false>
struct EsimdQ8PFp16WqbRopeKernel : Props {
    const uint8_t* W;
    const hf* P;
    float* Y;
    const float* cs;
    int N, K, M;
    // Always 0 (set by the launcher). A kernel argument the compiler cannot fold: M >> 31 is provably 0 here after
    // the m0 < M early exit, and the folded XOR let the products contract into mad again (gate runs 1-2: 12,399
    // RoPE values 1 ULP off at M = 17).
    uint32_t zero;

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        namespace bal = ::b70::dsv41_unsloth_bal;
        const int n0 = (int(it.get_group(0)) * kWgN + int(it.get_local_id(0))) * 16;
        const int m0 = int(it.get_group(1)) * (MT * 8);
        if (n0 >= N || m0 >= M) return;
        const uint8_t* const Wp[1] = {W};
        es::simd<float, 128> acc[1][MT];
        q8p_fp16_chain<MT, 1, Reuse ? 1 : 0>(Wp, N, K, P, M, n0, m0, acc);
        const int r = (n0 / 16) % (bal::kHeadDim / 16) - (bal::kHeadDim - bal::kRopeDim) / 16;
        if (r >= 0) {
            // Row by row through the decode epilogue's rope16 (bit-identical to rope_last64_inplace_f32 on Card 4).
            #pragma unroll
            for (int mi = 0; mi < MT; ++mi) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int row = m0 + mi * 8 + i;
                    if (row >= M) continue;   // rows past M are never stored
                    acc[0][mi].template select<16, 1>(i * 16) = bal::detail::rope16(
                        acc[0][mi].template select<16, 1>(i * 16), cs + size_t(row) * bal::kCsPitch, r, zero);
                }
            }
        }
        store_f32<MT>(Y, N, M, n0, m0, acc[0]);
    }
};

template <int MT>
inline sycl::nd_range<2> grid(int N, int M) {
    return sycl::nd_range<2>(sycl::range<2>(size_t(N / (16 * kWgN)) * kWgN, size_t((M + MT * 8 - 1) / (MT * 8))),
                             sycl::range<2>(size_t(kWgN), 1u));
}

inline void submit_wqb_rope(sycl::queue& q, const uint8_t* w, const hf* p, float* out, const float* cs,
                            int N, int K, int M, bool reuse) {
    const auto range = grid<4>(N, M);
    if (reuse && N == kQDim && K == kQLora)
        ::b70::prof_emit(q.parallel_for(range, EsimdQ8PFp16WqbRopeKernel<4, true>{{}, w, p, out, cs, N, K, M, 0u}));
    else
        ::b70::prof_emit(q.parallel_for(range, EsimdQ8PFp16WqbRopeKernel<4>{{}, w, p, out, cs, N, K, M, 0u}));
}
} // namespace detail
#endif

// Both graph entry points have validated the 8 x [1024, 4096] shape and buffers.
template <class Queue>
[[nodiscard]] inline bool try_grouped_wo_a_v2(Queue& q, const uint8_t* w, const half_t* p, half_t* y, int M) {
#if defined(B70_SHARED_HOST_ONLY) || defined(B70_XE_LPG)
    (void)q; (void)w; (void)p; (void)y; (void)M;
    return false;
#else
    if (!q.is_in_order() || M < kMinRows || !al64(w) || !al64(p) || !al64(y)) return false;
    ::b70::prof_emit(q.parallel_for(detail::grid<4>(8192, M), detail::EsimdQ8PFp16GroupedWoAV2Kernel{{}, w, p, y, M}));
    return true;
#endif
}

// ---------------------------------------------------------------------------------------------------------------------
// 1. Dual QKV. Wq [N0, K] / Wkv [N1, K] Q8_0_P planes, P [M, K] FP16, Yq [M, N0] / Ykv [M, N1] FP32.
// ---------------------------------------------------------------------------------------------------------------------
template <class Queue>
inline bool can_launch_q8p_fp16_dual_qkv(const Queue& q, const void* Wq, const void* Wkv, const void* P,
                                         const float* Yq, const float* Ykv, int M, int N0 = kQLora, int N1 = kKvDim,
                                         int K = kEmbd) {
#if defined(B70_SHARED_HOST_ONLY) || defined(B70_XE_LPG)
    (void)q; (void)Wq; (void)Wkv; (void)P; (void)Yq; (void)Ykv; (void)M; (void)N0; (void)N1; (void)K;
    return false;
#else
    if (!q.is_in_order() || !shape_ok(N0, K, M) || !shape_ok(N1, K, M) || !weight_ok(Wq, N0, K) ||
        !weight_ok(Wkv, N1, K) || !al64(P) || !al64(Yq) || !al64(Ykv))
        return false;
    const size_t p = size_t(M) * K * 2u, y0 = size_t(M) * N0 * 4u, y1 = size_t(M) * N1 * 4u;
    const size_t w0 = q8p_bytes(N0, K), w1 = q8p_bytes(N1, K);
    return !overlap(Yq, y0, Ykv, y1) && !overlap(Yq, y0, P, p) && !overlap(Ykv, y1, P, p) &&
           !overlap(Yq, y0, Wq, w0) && !overlap(Yq, y0, Wkv, w1) && !overlap(Ykv, y1, Wq, w0) &&
           !overlap(Ykv, y1, Wkv, w1);
#endif
}

template <class Queue>
[[nodiscard]] inline bool try_launch_q8p_fp16_dual_qkv(Queue& q, const void* Wq, const void* Wkv, const half_t* P,
                                                       float* Yq, float* Ykv, int M, int N0 = kQLora,
                                                       int N1 = kKvDim, int K = kEmbd) {
    if (!can_launch_q8p_fp16_dual_qkv(q, Wq, Wkv, P, Yq, Ykv, M, N0, N1, K)) return false;
#if defined(B70_SHARED_HOST_ONLY) || defined(B70_XE_LPG)
    return false;
#else
    using namespace detail;
    const auto* wq = static_cast<const uint8_t*>(Wq);
    const auto* wkv = static_cast<const uint8_t*>(Wkv);
    ::b70::prof_emit(q.parallel_for(grid<4>(N0 + N1, M),
                                    EsimdQ8PFp16DualQkvKernel<4>{{}, wq, wkv, P, Yq, Ykv, N0, N1, K, M}));
    return true;
#endif
}

// ---------------------------------------------------------------------------------------------------------------------
// 2. Dual shexp + SwiGLU -> FP16. Wg / Wu [FF, K] Q8_0_P planes, P [M, K] FP16, A_hf [M, FF] FP16.
// ---------------------------------------------------------------------------------------------------------------------
template <class Queue>
inline bool can_launch_q8p_fp16_dual_shexp_swiglu_f16(const Queue& q, const void* Wg, const void* Wu, const void* P,
                                                      const void* A_hf, float limit, int M, int FF = kFf,
                                                      int K = kEmbd) {
#if defined(B70_SHARED_HOST_ONLY) || defined(B70_XE_LPG)
    (void)q; (void)Wg; (void)Wu; (void)P; (void)A_hf; (void)limit; (void)M; (void)FF; (void)K;
    return false;
#else
    if (!q.is_in_order() || !shape_ok(FF, K, M) || !weight_ok(Wg, FF, K) || !weight_ok(Wu, FF, K) || !al64(P) ||
        !al64(A_hf) || !(limit > 0.0f) || !(limit <= 3.0e38f))
        return false;
    const size_t p = size_t(M) * K * 2u, a = size_t(M) * FF * 2u, w = q8p_bytes(FF, K);
    return !overlap(A_hf, a, P, p) && !overlap(A_hf, a, Wg, w) && !overlap(A_hf, a, Wu, w);
#endif
}

template <class Queue>
[[nodiscard]] inline bool try_launch_q8p_fp16_dual_shexp_swiglu_f16(Queue& q, const void* Wg, const void* Wu,
                                                                    const half_t* P, half_t* A_hf, float limit,
                                                                    int M, int FF = kFf, int K = kEmbd) {
    if (!can_launch_q8p_fp16_dual_shexp_swiglu_f16(q, Wg, Wu, P, A_hf, limit, M, FF, K)) return false;
#if defined(B70_SHARED_HOST_ONLY) || defined(B70_XE_LPG)
    return false;
#else
    using namespace detail;
    const auto* wg = static_cast<const uint8_t*>(Wg);
    const auto* wu = static_cast<const uint8_t*>(Wu);
    ::b70::prof_emit(q.parallel_for(grid<2>(FF, M),
                                    EsimdQ8PFp16DualShexpSwigluF16Kernel<2>{{}, wg, wu, P, A_hf, limit, FF, K, M}));
    return true;
#endif
}

// ---------------------------------------------------------------------------------------------------------------------
// 3. wq_b + RoPE. Wqb [N, K] Q8_0_P plane (N = heads x 512), P_qr [M, K] FP16, Q_out [M, N] FP32,
// rope_cs [M, 64] FP32 scratch (filled here by dsv41_unsloth_bal::try_launch_rope_cs_table).
// ---------------------------------------------------------------------------------------------------------------------
template <class Queue>
inline bool can_launch_q8p_fp16_wqb_rope(const Queue& q, const void* Wqb, const void* P_qr, const float* Q_out,
                                         const float* rope_cs, int M, int pos0, int ratio, int N = kQDim,
                                         int K = kQLora) {
#if defined(B70_SHARED_HOST_ONLY) || defined(B70_XE_LPG)
    (void)q; (void)Wqb; (void)P_qr; (void)Q_out; (void)rope_cs; (void)M; (void)pos0; (void)ratio; (void)N; (void)K;
    return false;
#else
    namespace bal = ::b70::dsv41_unsloth_bal;
    if (!q.is_in_order() || !shape_ok(N, K, M) || N % bal::kHeadDim || !weight_ok(Wqb, N, K) || !al64(P_qr) ||
        !al64(Q_out) || !al64(rope_cs) || !bal::valid_rope_args(pos0, M, ratio))
        return false;
    const size_t p = size_t(M) * K * 2u, y = size_t(M) * size_t(N) * 4u, w = q8p_bytes(N, K);
    const size_t c = bal::rope_cs_floats(M) * 4u;
    return !overlap(Q_out, y, P_qr, p) && !overlap(Q_out, y, Wqb, w) && !overlap(Q_out, y, rope_cs, c) &&
           !overlap(rope_cs, c, P_qr, p) && !overlap(rope_cs, c, Wqb, w);
#endif
}

template <class Queue>
[[nodiscard]] inline bool try_launch_q8p_fp16_wqb_rope(Queue& q, const void* Wqb, const half_t* P_qr, float* Q_out,
                                                       float* rope_cs, int M, int pos0, int ratio, int N = kQDim,
                                                       int K = kQLora, bool reuse = false) {
    if (!can_launch_q8p_fp16_wqb_rope(q, Wqb, P_qr, Q_out, rope_cs, M, pos0, ratio, N, K)) return false;
#if defined(B70_SHARED_HOST_ONLY) || defined(B70_XE_LPG)
    (void)reuse;
    return false;
#else
    using namespace detail;
    if (!::b70::dsv41_unsloth_bal::try_launch_rope_cs_table(q, rope_cs, pos0, M, ratio)) return false;
    const auto* w = static_cast<const uint8_t*>(Wqb);
    submit_wqb_rope(q, w, P_qr, Q_out, rope_cs, N, K, M, reuse);
    return true;
#endif
}

} // namespace b70::dsv41_q8p_pf
