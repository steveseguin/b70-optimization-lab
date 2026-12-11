#pragma once
// Wave-15L Track C (Carbon Pro): Dense Q4_K, Q5_K, Q6_K, IQ4_XS ESIMD xmx::dpas GEMM
// for M = 1..8 (decode & DFlash-2 verify) and M > 8 sliced fallback.
//
// Features:
//   - Zero extra permanent VRAM: exact bijective 16-row tile permutation (repack / unrepack)
//     in on-chip SLM (<= 52.5 KiB for K <= 4096).
//   - Single-kernel launch: loads X[M, K] directly via Xe2 2D LSC block loads with automatic
//     hardware row masking for M < 8, zero separate pack_x kernel or global scratch.
//   - 2D workgroup tiling (WG_N x WG_K) + N_TILES=1|2: matches Xe2 EU occupancy & shares
//     X across N-tiles in Xe-core L1 (and across N_TILES in registers when N_TILES=2).
//   - Strict grf_size<128> with 0 B register spill across all specializations.

#include "device.hpp"  // prof_emit for each submitted slice

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <sycl/ext/intel/experimental/esimd/math.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace b70::dense_kquant_iq4xs_dpas {

namespace es  = sycl::ext::intel::esimd;
namespace esx = sycl::ext::intel::experimental::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;

using hf = sycl::half;

inline constexpr size_t block_bytes(uint32_t wtype) {
    if (wtype == GGML_Q4_K)   return 144u;
    if (wtype == GGML_Q5_K)   return 176u;
    if (wtype == GGML_Q6_K)   return 210u;
    if (wtype == GGML_IQ4_XS) return 136u;
    return 0u;
}

inline constexpr size_t xmx_tile_bytes(uint32_t wtype) {
    return 16u * block_bytes(wtype);
}

template <uint32_t WType>
constexpr size_t raw_halfword_for_xmx(size_t packed_hw, size_t nb) {
    constexpr size_t block_hw = block_bytes(WType) / sizeof(uint16_t);
    constexpr size_t tile_hw  = 16u * block_hw;
    const size_t b = packed_hw / tile_hw;
    const size_t t = packed_hw % tile_hw;
    size_t row   = (t / 2u) % 16u;
    size_t field = (t / 32u) * 2u + (t & 1u);
    if constexpr (WType == GGML_Q6_K) {
        if (t >= tile_hw - 16u) {
            row   = t - (tile_hw - 16u);
            field = block_hw - 1u;
        }
    }
    return (row * nb + b) * block_hw + field;
}

template <uint32_t WType, bool Inverse>
struct ConvertBandKernel {
    uint16_t* weights;
    size_t nb, band_hw;
    sycl::local_accessor<uint16_t, 1> tmp;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>
        };
    }

    void operator()(sycl::nd_item<1> it) const {
        uint16_t* data = weights + it.get_group_linear_id() * band_hw;
        const size_t tid = it.get_local_linear_id();
        const size_t wg  = it.get_local_range(0);
        for (size_t i = tid; i < band_hw; i += wg) {
            const size_t dst = Inverse ? raw_halfword_for_xmx<WType>(i, nb) : i;
            tmp[dst] = data[i];
        }
        it.barrier(sycl::access::fence_space::global_and_local);
        for (size_t i = tid; i < band_hw; i += wg) {
            const size_t src = Inverse ? i : raw_halfword_for_xmx<WType>(i, nb);
            data[i] = tmp[src];
        }
    }
};

inline bool is_dense_dpas_eligible(uint32_t wtype, const void* weights, int N, int K) {
    return block_bytes(wtype) != 0 && weights != nullptr &&
           (reinterpret_cast<uintptr_t>(weights) & 15u) == 0 &&
           N > 0 && N % 16 == 0 && K > 0 && K <= 4096 && K % 256 == 0;
}

template <bool Inverse>
inline bool convert_dense_gpu_inplace(sycl::queue& q, uint32_t wtype, uint8_t* weights, int N, int K) {
    if (!q.is_in_order() || !is_dense_dpas_eligible(wtype, weights, N, K)) {
        return false;
    }
    const size_t nb = static_cast<size_t>(K) / 256u;
    const size_t band_hw = nb * (xmx_tile_bytes(wtype) / sizeof(uint16_t));
    const size_t groups = static_cast<size_t>(N / 16);
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint16_t, 1> tmp(band_hw, h);
        constexpr size_t wg = 128;
        auto run = [&]<uint32_t WT>() {
            h.parallel_for(
                sycl::nd_range<1>(groups * wg, wg),
                ConvertBandKernel<WT, Inverse>{reinterpret_cast<uint16_t*>(weights), nb, band_hw, tmp});
        };
        if (wtype == GGML_Q4_K)        run.template operator()<GGML_Q4_K>();
        else if (wtype == GGML_Q5_K)   run.template operator()<GGML_Q5_K>();
        else if (wtype == GGML_Q6_K)   run.template operator()<GGML_Q6_K>();
        else                           run.template operator()<GGML_IQ4_XS>();
    });
    q.wait_and_throw();
    return true;
}

inline bool repack_dense_to_xmx_gpu_inplace(sycl::queue& q, uint32_t wtype, uint8_t* weights, int N, int K) {
    return convert_dense_gpu_inplace<false>(q, wtype, weights, N, K);
}

inline bool unrepack_dense_from_xmx_gpu_inplace(sycl::queue& q, uint32_t wtype, uint8_t* weights, int N, int K) {
    return convert_dense_gpu_inplace<true>(q, wtype, weights, N, K);
}

// -----------------------------------------------------------------------------
// ESIMD Helpers
// -----------------------------------------------------------------------------
template <typename T, int N>
ESIMD_INLINE es::simd<T, N> load_stream_cached(const T* p) SYCL_ESIMD_FUNCTION {
    if constexpr (N <= 64) {
        return es::block_load<T, N>(p, es::properties{
            es::cache_hint_L1<es::cache_hint::streaming>,
            es::cache_hint_L2<es::cache_hint::cached>
        });
    } else {
        es::simd<T, N> res;
        res.template select<64, 1>(0)  = es::block_load<T, 64>(p, es::properties{
            es::cache_hint_L1<es::cache_hint::streaming>,
            es::cache_hint_L2<es::cache_hint::cached>
        });
        res.template select<64, 1>(64) = es::block_load<T, 64>(p + 64, es::properties{
            es::cache_hint_L1<es::cache_hint::streaming>,
            es::cache_hint_L2<es::cache_hint::cached>
        });
        return res;
    }
}

ESIMD_INLINE es::simd<hf, 128> load_x_tile_hf(
    const float* X, unsigned x_surf_w, unsigned x_surf_h, int k_off
) SYCL_ESIMD_FUNCTION {
    const es::simd<float, 128> xf = esx::lsc_load_2d<float, 16, 8, 1, false, false>(
        X, x_surf_w, x_surf_h, x_surf_w, k_off, 0);
    return es::simd<hf, 128>(es::min(es::max(xf, -65504.0f), 65504.0f));
}

ESIMD_INLINE es::simd<float, 8> sum_x32_rows(
    es::simd<hf, 128> a0, es::simd<hf, 128> a1
) SYCL_ESIMD_FUNCTION {
    es::simd<float, 128> s16 = es::simd<float, 128>(a0) + es::simd<float, 128>(a1);
    es::simd<float, 64>  s8  = s16.template select<64, 2>(0) + s16.template select<64, 2>(1);
    es::simd<float, 32>  s4  = s8.template select<32, 2>(0)  + s8.template select<32, 2>(1);
    es::simd<float, 16>  s2  = s4.template select<16, 2>(0)  + s4.template select<16, 2>(1);
    return s2.template select<8, 2>(0) + s2.template select<8, 2>(1);
}

template <bool IS_Q5>
ESIMD_INLINE void unpack_k45_vnni_16(
    es::simd<uint32_t, 16> w0, es::simd<uint32_t, 16> w1,
    es::simd<uint32_t, 16> w2, es::simd<uint32_t, 16> w3,
    es::simd<uint32_t, 16> qh0, es::simd<uint32_t, 16> qh1,
    es::simd<uint32_t, 16> qh2, es::simd<uint32_t, 16> qh3,
    int nib_shift, int qh_bit, es::simd<hf, 256>& b
) SYCL_ESIMD_FUNCTION {
    const es::simd<hf, 32> neg1024(hf(-1024.0f));
    auto emit_word = [&](int p_base, es::simd<uint32_t, 16> qw, es::simd<uint32_t, 16> hw) SYCL_ESIMD_FUNCTION {
        es::simd<uint32_t, 16> q = (qw >> static_cast<uint32_t>(nib_shift)) & 0x0F0F0F0Fu;
        if constexpr (IS_Q5) {
            if (qh_bit < 4)       q |= (hw << static_cast<uint32_t>(4 - qh_bit)) & 0x10101010u;
            else if (qh_bit == 4) q |= hw & 0x10101010u;
            else                  q |= (hw >> static_cast<uint32_t>(qh_bit - 4)) & 0x10101010u;
        }
        es::simd<uint32_t, 16> p0 = ((q & 0x00FFu) | ((q & 0xFF00u) << 8u)) | 0x64006400u;
        es::simd<uint32_t, 16> p1 = (((q & 0x00FF0000u) >> 16u) | ((q & 0xFF000000u) >> 8u)) | 0x64006400u;
        b.template select<32, 1>((p_base + 0) * 32) = p0.template bit_cast_view<hf>() + neg1024;
        b.template select<32, 1>((p_base + 1) * 32) = p1.template bit_cast_view<hf>() + neg1024;
    };
    emit_word(0, w0, qh0);
    emit_word(2, w1, qh1);
    emit_word(4, w2, qh2);
    emit_word(6, w3, qh3);
}

ESIMD_INLINE void decode_k45_scales_16(
    es::simd<uint32_t, 64> hdr, int grp,
    es::simd<float, 16>& d1, es::simd<float, 16>& dm1,
    es::simd<float, 16>& d2, es::simd<float, 16>& dm2
) SYCL_ESIMD_FUNCTION {
    es::simd<uint32_t, 16> h0 = hdr.template select<16, 1>(0);
    es::simd<uint32_t, 16> s0 = hdr.template select<16, 1>(16);
    es::simd<uint32_t, 16> s1 = hdr.template select<16, 1>(32);
    es::simd<uint32_t, 16> s2 = hdr.template select<16, 1>(48);
    es::simd<uint16_t, 16> d_u  = h0 & 0xFFFFu;
    es::simd<uint16_t, 16> dm_u = h0 >> 16u;
    es::simd<float, 16> d    = es::simd<float, 16>(d_u.template bit_cast_view<hf>());
    es::simd<float, 16> dmin = es::simd<float, 16>(dm_u.template bit_cast_view<hf>());
    es::simd<uint32_t, 16> sc0, mn0, sc1, mn1;
    if (grp < 2) {
        const uint32_t sh = static_cast<uint32_t>(grp * 16);
        sc0 = (s0 >> sh) & 63u;         mn0 = (s1 >> sh) & 63u;
        sc1 = (s0 >> (sh + 8u)) & 63u;  mn1 = (s1 >> (sh + 8u)) & 63u;
    } else {
        const uint32_t sh = static_cast<uint32_t>((grp - 2) * 16);
        es::simd<uint32_t, 16> b0 = (s2 >> sh) & 0xFFu;
        es::simd<uint32_t, 16> b1 = (s2 >> (sh + 8u)) & 0xFFu;
        sc0 = (b0 & 0x0Fu) | (((s0 >> sh) & 0xC0u) >> 2u);
        mn0 = (b0 >> 4u)   | (((s1 >> sh) & 0xC0u) >> 2u);
        sc1 = (b1 & 0x0Fu) | (((s0 >> (sh + 8u)) & 0xC0u) >> 2u);
        mn1 = (b1 >> 4u)   | (((s1 >> (sh + 8u)) & 0xC0u) >> 2u);
    }
    d1 = d * es::simd<float, 16>(sc0); dm1 = dmin * es::simd<float, 16>(mn0);
    d2 = d * es::simd<float, 16>(sc1); dm2 = dmin * es::simd<float, 16>(mn1);
}

ESIMD_INLINE void scale_bias_acc_8(
    es::simd<float, 128>& acc, es::simd<float, 128> sub_acc,
    es::simd<float, 16> d_s, es::simd<float, 16> dm_s,
    es::simd<float, 8> sx
) SYCL_ESIMD_FUNCTION {
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        const float sx_m = sx[m];
        const es::simd<float, 16> a_m = acc.template select<16, 1>(m * 16);
        const es::simd<float, 16> s_m = sub_acc.template select<16, 1>(m * 16);
        acc.template select<16, 1>(m * 16) = esx::fma(d_s, s_m, esx::fma(-dm_s, es::simd<float, 16>(sx_m), a_m));
    }
}

ESIMD_INLINE void unpack_q6k_vnni_16(
    es::simd<uint32_t, 16> ql0, es::simd<uint32_t, 16> ql1,
    es::simd<uint32_t, 16> ql2, es::simd<uint32_t, 16> ql3,
    es::simd<uint32_t, 16> qh0, es::simd<uint32_t, 16> qh1,
    es::simd<uint32_t, 16> qh2, es::simd<uint32_t, 16> qh3,
    int ql_shift, int qh_shift, es::simd<hf, 256>& b
) SYCL_ESIMD_FUNCTION {
    const es::simd<hf, 32> neg1056(hf(-1056.0f));
    auto emit_word = [&](int p_base, es::simd<uint32_t, 16> qlw, es::simd<uint32_t, 16> qhw) SYCL_ESIMD_FUNCTION {
        const es::simd<uint32_t, 16> q =
            ((qlw >> static_cast<uint32_t>(ql_shift)) & 0x0F0F0F0Fu) |
            (((qhw >> static_cast<uint32_t>(qh_shift)) & 0x03030303u) << 4u);
        es::simd<uint32_t, 16> p0 = ((q & 0x00FFu) | ((q & 0xFF00u) << 8u)) | 0x64006400u;
        es::simd<uint32_t, 16> p1 = (((q & 0x00FF0000u) >> 16u) | ((q & 0xFF000000u) >> 8u)) | 0x64006400u;
        b.template select<32, 1>((p_base + 0) * 32) = p0.template bit_cast_view<hf>() + neg1056;
        b.template select<32, 1>((p_base + 1) * 32) = p1.template bit_cast_view<hf>() + neg1056;
    };
    emit_word(0, ql0, qh0);
    emit_word(2, ql1, qh1);
    emit_word(4, ql2, qh2);
    emit_word(6, ql3, qh3);
}

template <int WG_TOTAL>
ESIMD_INLINE void init_iq4xs_slm_lut(int loc_flat) SYCL_ESIMD_FUNCTION {
    const es::simd<uint16_t, 16> kvals_u16({
        0xD7F0u, 0xD680u, 0xD530u, 0xD410u, 0xD220u, 0xD060u, 0xCD80u, 0xC900u,
        0x3C00u, 0x4A80u, 0x4E40u, 0x50C0u, 0x52A0u, 0x5450u, 0x5590u, 0x5710u
    });
    const es::simd<uint32_t, 16> lo32(kvals_u16);
    for (int hi = loc_flat; hi < 16; hi += WG_TOTAL) {
        const uint32_t hi32 = static_cast<uint32_t>(kvals_u16[hi]) << 16u;
        es::slm_block_store<uint32_t, 16>(static_cast<uint32_t>(hi) * 64u, lo32 | hi32);
    }
}

ESIMD_INLINE void unpack_iq4xs_vnni_16(
    es::simd<uint32_t, 16> w0, es::simd<uint32_t, 16> w1,
    es::simd<uint32_t, 16> w2, es::simd<uint32_t, 16> w3,
    int nib_shift, es::simd<hf, 256>& bw
) SYCL_ESIMD_FUNCTION {
    auto bw_u32 = bw.template bit_cast_view<uint32_t>();
    auto emit_word = [&](int p_base, es::simd<uint32_t, 16> w) SYCL_ESIMD_FUNCTION {
        const es::simd<uint32_t, 16> q = (w >> static_cast<uint32_t>(nib_shift)) & 0x0F0F0F0Fu;
        const es::simd<uint32_t, 16> ix0 = (q & 0x0Fu) | ((q >> 4u) & 0xF0u);
        const es::simd<uint32_t, 16> ix1 = ((q >> 16u) & 0x0Fu) | ((q >> 20u) & 0xF0u);
        bw_u32.template select<16, 1>((p_base + 0) * 16) = es::slm_gather<uint32_t, 16>(ix0 << 2u);
        bw_u32.template select<16, 1>((p_base + 1) * 16) = es::slm_gather<uint32_t, 16>(ix1 << 2u);
    };
    emit_word(0, w0);
    emit_word(2, w1);
    emit_word(4, w2);
    emit_word(6, w3);
}

ESIMD_INLINE void scale_acc_8(
    es::simd<float, 128>& acc,
    es::simd<float, 128> sub_acc,
    const es::simd<float, 16>& db
) SYCL_ESIMD_FUNCTION {
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        const es::simd<float, 16> a_m = acc.template select<16, 1>(m * 16);
        const es::simd<float, 16> s_m = sub_acc.template select<16, 1>(m * 16);
        acc.template select<16, 1>(m * 16) = esx::fma(db, s_m, a_m);
    }
}

template <int N_TILES, int WG_K, uint32_t SLM_OFF>
ESIMD_INLINE void epilogue_reduce_store(
    int loc_n, int tid, int n0_base, int N, int M,
    es::simd<float, 128> (&acc)[N_TILES],
    float* Y, const float* bias, bool add_to_y
) SYCL_ESIMD_FUNCTION {
    const size_t N_sz = static_cast<size_t>(N);
    if constexpr (WG_K == 1) {
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            const int n0 = n0_base + nt * 16;
            if (n0 >= N) continue;
            es::simd<float, 16> bv = 0.0f;
            if (bias != nullptr) bv = es::block_load<float, 16>(bias + n0);
            for (int m = 0; m < M; ++m) {
                es::simd<float, 16> row = acc[nt].template select<16, 1>(m * 16);
                if (bias != nullptr) row += bv;
                float* dst = Y + static_cast<size_t>(m) * N_sz + n0;
                if (add_to_y) row += es::block_load<float, 16>(dst);
                es::block_store<float, 16>(dst, row);
            }
        }
    } else {
        const uint32_t n_slice = SLM_OFF + static_cast<uint32_t>(loc_n) * static_cast<uint32_t>(N_TILES * WG_K * 512u);
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            const uint32_t base = n_slice + static_cast<uint32_t>((nt * WG_K + tid) * 512u);
            es::slm_block_store<float, 64>(base + 0u,   acc[nt].template select<64, 1>(0));
            es::slm_block_store<float, 64>(base + 256u, acc[nt].template select<64, 1>(64));
        }
        es::barrier();
        const int total_tasks = M * N_TILES;
        for (int task = tid; task < total_tasks; task += WG_K) {
            const int m  = task / N_TILES;
            const int nt = task % N_TILES;
            const int n0 = n0_base + nt * 16;
            if (n0 >= N) continue;
            es::simd<float, 16> sum = es::slm_block_load<float, 16>(
                n_slice + static_cast<uint32_t>((nt * WG_K) * 512u + m * 64u));
            #pragma unroll
            for (int t = 1; t < WG_K; ++t) {
                sum += es::slm_block_load<float, 16>(
                    n_slice + static_cast<uint32_t>((nt * WG_K + t) * 512u + m * 64u));
            }
            if (bias != nullptr) sum += es::block_load<float, 16>(bias + n0);
            float* dst = Y + static_cast<size_t>(m) * N_sz + n0;
            if (add_to_y) sum += es::block_load<float, 16>(dst);
            es::block_store<float, 16>(dst, sum);
        }
    }
}

// -----------------------------------------------------------------------------
// 1. Dense Q4_K / Q5_K ESIMD DPAS Kernel (M = 1..8, 2D WG_N x WG_K, N_TILES = 1|2)
// -----------------------------------------------------------------------------
template <uint32_t WType, int N_TILES, int WG_N, int WG_K>
struct EsimdDenseK45DpasKernel {
    static_assert(WType == GGML_Q4_K || WType == GGML_Q5_K);
    static_assert(N_TILES == 1 || N_TILES == 2);
    static_assert(WG_K == 1 || WG_K == 2 || WG_K == 4 || WG_K == 8 || WG_K == 16);
    static constexpr bool IS_Q5 = (WType == GGML_Q5_K);
    static constexpr size_t TILE_DW   = IS_Q5 ? 704u : 576u;
    static constexpr size_t QS_OFF_DW = IS_Q5 ? 192u : 64u;

    const uint32_t* W;
    const float* X;
    float* Y;
    const float* bias;
    int N, K, M;
    bool add_to_y;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>
        };
    }

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        if constexpr (WG_K > 1) es::slm_init<static_cast<uint32_t>(WG_N * N_TILES * WG_K) * 512u>();
        const int loc_n  = static_cast<int>(it.get_local_id(0));
        const int tid    = static_cast<int>(it.get_local_id(1));
        const int wg_n0  = (static_cast<int>(it.get_group(0)) * WG_N + loc_n) * N_TILES;
        const int n0_base = wg_n0 * 16;
        const int nb     = K / 256;

        const unsigned x_surf_w = static_cast<unsigned>(static_cast<size_t>(K) * sizeof(float)) - 1u;
        const unsigned x_surf_h = static_cast<unsigned>(M) - 1u;

        es::simd<float, 128> acc[N_TILES];
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) acc[nt] = 0.0f;

        if (n0_base < N) {
            #pragma nounroll
            for (int b = tid; b < nb; b += WG_K) {
                es::simd<uint32_t, 64> hdr[N_TILES];
                es::simd<uint32_t, 128> qh[N_TILES];
                #pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt) {
                    const int tile_idx = wg_n0 + nt;
                    if (tile_idx * 16 < N) {
                        const uint32_t* tile = W + (static_cast<size_t>(tile_idx) * nb + b) * TILE_DW;
                        hdr[nt] = load_stream_cached<uint32_t, 64>(tile);
                        if constexpr (IS_Q5) qh[nt] = load_stream_cached<uint32_t, 128>(tile + 64u);
                        else                 qh[nt] = 0u;
                    }
                }

                #pragma nounroll
                for (int grp = 0; grp < 4; ++grp) {
                    es::simd<uint32_t, 128> qw[N_TILES];
                    es::simd<float, 16> d1[N_TILES], dm1[N_TILES], d2[N_TILES], dm2[N_TILES];
                    #pragma unroll
                    for (int nt = 0; nt < N_TILES; ++nt) {
                        const int tile_idx = wg_n0 + nt;
                        if (tile_idx * 16 < N) {
                            const uint32_t* tile = W + (static_cast<size_t>(tile_idx) * nb + b) * TILE_DW;
                            qw[nt] = load_stream_cached<uint32_t, 128>(tile + QS_OFF_DW + grp * 128u);
                            decode_k45_scales_16(hdr[nt], grp, d1[nt], dm1[nt], d2[nt], dm2[nt]);
                        }
                    }

                    #pragma unroll
                    for (int sub = 0; sub < 2; ++sub) {
                        const int sb = grp * 2 + sub;
                        const int k0 = b * 256 + sb * 32;
                        const es::simd<hf, 128> a0 = load_x_tile_hf(X, x_surf_w, x_surf_h, k0);
                        const es::simd<hf, 128> a1 = load_x_tile_hf(X, x_surf_w, x_surf_h, k0 + 16);
                        const es::simd<float, 8> sx = sum_x32_rows(a0, a1);

                        const int nsh = sub * 4;
                        #pragma unroll
                        for (int nt = 0; nt < N_TILES; ++nt) {
                            if ((wg_n0 + nt) * 16 < N) {
                                es::simd<hf, 256> bw;
                                unpack_k45_vnni_16<IS_Q5>(
                                    qw[nt].template select<16, 1>(0),  qw[nt].template select<16, 1>(16),
                                    qw[nt].template select<16, 1>(32), qw[nt].template select<16, 1>(48),
                                    qh[nt].template select<16, 1>(0),  qh[nt].template select<16, 1>(16),
                                    qh[nt].template select<16, 1>(32), qh[nt].template select<16, 1>(48),
                                    nsh, sb, bw);
                                es::simd<float, 128> sub_acc = xmx::dpas<8, 8, float>(es::simd<float, 128>(0.0f), bw, a0);
                                unpack_k45_vnni_16<IS_Q5>(
                                    qw[nt].template select<16, 1>(64), qw[nt].template select<16, 1>(80),
                                    qw[nt].template select<16, 1>(96), qw[nt].template select<16, 1>(112),
                                    qh[nt].template select<16, 1>(64), qh[nt].template select<16, 1>(80),
                                    qh[nt].template select<16, 1>(96), qh[nt].template select<16, 1>(112),
                                    nsh, sb, bw);
                                sub_acc = xmx::dpas<8, 8, float>(sub_acc, bw, a1);
                                scale_bias_acc_8(acc[nt], sub_acc, (sub == 0) ? d1[nt] : d2[nt],
                                                 (sub == 0) ? dm1[nt] : dm2[nt], sx);
                            }
                        }
                    }
                }
            }
        }

        epilogue_reduce_store<N_TILES, WG_K, 0u>(loc_n, tid, n0_base, N, M, acc, Y, bias, add_to_y);
    }
};

// -----------------------------------------------------------------------------
// 2. Dense Q6_K ESIMD DPAS Kernel (M = 1..8, 2D WG_N x WG_K, N_TILES = 1|2)
// -----------------------------------------------------------------------------
template <int N_TILES, int WG_N, int WG_K>
struct EsimdDenseQ6KDpasKernel {
    static_assert(N_TILES == 1 || N_TILES == 2);
    static_assert(WG_K == 1 || WG_K == 2 || WG_K == 4 || WG_K == 8 || WG_K == 16);
    static constexpr size_t TILE_BYTES = 3360u;

    const uint8_t* W;
    const float* X;
    float* Y;
    const float* bias;
    int N, K, M;
    bool add_to_y;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>
        };
    }

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        if constexpr (WG_K > 1) es::slm_init<static_cast<uint32_t>(WG_N * N_TILES * WG_K) * 512u>();
        const int loc_n   = static_cast<int>(it.get_local_id(0));
        const int tid     = static_cast<int>(it.get_local_id(1));
        const int wg_n0   = (static_cast<int>(it.get_group(0)) * WG_N + loc_n) * N_TILES;
        const int n0_base = wg_n0 * 16;
        const int nb      = K / 256;

        const unsigned x_surf_w = static_cast<unsigned>(static_cast<size_t>(K) * sizeof(float)) - 1u;
        const unsigned x_surf_h = static_cast<unsigned>(M) - 1u;

        es::simd<float, 128> acc[N_TILES];
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) acc[nt] = 0.0f;

        if (n0_base < N) {
            #pragma nounroll
            for (int b = tid; b < nb; b += WG_K) {
                #pragma nounroll
                for (int h = 0; h < 2; ++h) {
                    const int k_h = b * 256 + h * 128;
                    const es::simd<hf, 128> a0 = load_x_tile_hf(X, x_surf_w, x_surf_h, k_h + 0);
                    const es::simd<hf, 128> a1 = load_x_tile_hf(X, x_surf_w, x_surf_h, k_h + 16);
                    const es::simd<hf, 128> a2 = load_x_tile_hf(X, x_surf_w, x_surf_h, k_h + 32);
                    const es::simd<hf, 128> a3 = load_x_tile_hf(X, x_surf_w, x_surf_h, k_h + 48);
                    const es::simd<hf, 128> a4 = load_x_tile_hf(X, x_surf_w, x_surf_h, k_h + 64);
                    const es::simd<hf, 128> a5 = load_x_tile_hf(X, x_surf_w, x_surf_h, k_h + 80);
                    const es::simd<hf, 128> a6 = load_x_tile_hf(X, x_surf_w, x_surf_h, k_h + 96);
                    const es::simd<hf, 128> a7 = load_x_tile_hf(X, x_surf_w, x_surf_h, k_h + 112);

                    #pragma unroll
                    for (int nt = 0; nt < N_TILES; ++nt) {
                        const int tile_idx = wg_n0 + nt;
                        if (tile_idx * 16 >= N) continue;
                        const uint8_t* tile = W + (static_cast<size_t>(tile_idx) * nb + b) * TILE_BYTES;
                        const uint32_t* ql_p = reinterpret_cast<const uint32_t*>(tile);
                        const uint32_t* qh_p = reinterpret_cast<const uint32_t*>(tile + 2048u);
                        const uint32_t* sc_p = reinterpret_cast<const uint32_t*>(tile + 3072u);
                        const uint16_t* d_p  = reinterpret_cast<const uint16_t*>(tile + 3328u);

                        es::simd<uint16_t, 16> du = load_stream_cached<uint16_t, 16>(d_p);
                        const es::simd<float, 16> dv = es::simd<float, 16>(du.template bit_cast_view<hf>());
                        es::simd<uint32_t, 128> ql_l0 = load_stream_cached<uint32_t, 128>(ql_p + h * 256 + 0);
                        es::simd<uint32_t, 128> ql_l1 = load_stream_cached<uint32_t, 128>(ql_p + h * 256 + 128);
                        es::simd<uint32_t, 128> qh_w  = load_stream_cached<uint32_t, 128>(qh_p + h * 128);
                        es::simd<uint32_t, 32> scw    = load_stream_cached<uint32_t, 32>(sc_p + h * 32);
                        es::simd<int8_t, 128> scb     = scw.template bit_cast_view<int8_t>();

                        auto apply_quarter = [&](int sc_off, es::simd<float, 128> qa_dp, es::simd<float, 128> qb_dp) SYCL_ESIMD_FUNCTION {
                            const es::simd<float, 16> s0 = es::simd<float, 16>(scb.template select<16, 4>(sc_off)) * dv;
                            const es::simd<float, 16> s1 = es::simd<float, 16>(scb.template select<16, 4>(sc_off + 1)) * dv;
                            #pragma unroll
                            for (int m = 0; m < 8; ++m) {
                                const es::simd<float, 16> cur = acc[nt].template select<16, 1>(m * 16);
                                const es::simd<float, 16> r0  = qa_dp.template select<16, 1>(m * 16);
                                const es::simd<float, 16> r1  = qb_dp.template select<16, 1>(m * 16);
                                acc[nt].template select<16, 1>(m * 16) = esx::fma(s1, r1, esx::fma(s0, r0, cur));
                            }
                        };

                        es::simd<hf, 256> bw;
                        unpack_q6k_vnni_16(ql_l0.template select<16, 1>(0),  ql_l0.template select<16, 1>(16),
                                           ql_l0.template select<16, 1>(32), ql_l0.template select<16, 1>(48),
                                           qh_w.template select<16, 1>(0),   qh_w.template select<16, 1>(16),
                                           qh_w.template select<16, 1>(32),  qh_w.template select<16, 1>(48), 0, 0, bw);
                        es::simd<float, 128> d0 = xmx::dpas<8, 8, float>(es::simd<float, 128>(0.0f), bw, a0);
                        unpack_q6k_vnni_16(ql_l0.template select<16, 1>(64), ql_l0.template select<16, 1>(80),
                                           ql_l0.template select<16, 1>(96), ql_l0.template select<16, 1>(112),
                                           qh_w.template select<16, 1>(64),  qh_w.template select<16, 1>(80),
                                           qh_w.template select<16, 1>(96),  qh_w.template select<16, 1>(112), 0, 0, bw);
                        es::simd<float, 128> d1 = xmx::dpas<8, 8, float>(es::simd<float, 128>(0.0f), bw, a1);
                        apply_quarter(0, d0, d1);

                        unpack_q6k_vnni_16(ql_l1.template select<16, 1>(0),  ql_l1.template select<16, 1>(16),
                                           ql_l1.template select<16, 1>(32), ql_l1.template select<16, 1>(48),
                                           qh_w.template select<16, 1>(0),   qh_w.template select<16, 1>(16),
                                           qh_w.template select<16, 1>(32),  qh_w.template select<16, 1>(48), 0, 2, bw);
                        d0 = xmx::dpas<8, 8, float>(es::simd<float, 128>(0.0f), bw, a2);
                        unpack_q6k_vnni_16(ql_l1.template select<16, 1>(64), ql_l1.template select<16, 1>(80),
                                           ql_l1.template select<16, 1>(96), ql_l1.template select<16, 1>(112),
                                           qh_w.template select<16, 1>(64),  qh_w.template select<16, 1>(80),
                                           qh_w.template select<16, 1>(96),  qh_w.template select<16, 1>(112), 0, 2, bw);
                        d1 = xmx::dpas<8, 8, float>(es::simd<float, 128>(0.0f), bw, a3);
                        apply_quarter(2, d0, d1);

                        unpack_q6k_vnni_16(ql_l0.template select<16, 1>(0),  ql_l0.template select<16, 1>(16),
                                           ql_l0.template select<16, 1>(32), ql_l0.template select<16, 1>(48),
                                           qh_w.template select<16, 1>(0),   qh_w.template select<16, 1>(16),
                                           qh_w.template select<16, 1>(32),  qh_w.template select<16, 1>(48), 4, 4, bw);
                        d0 = xmx::dpas<8, 8, float>(es::simd<float, 128>(0.0f), bw, a4);
                        unpack_q6k_vnni_16(ql_l0.template select<16, 1>(64), ql_l0.template select<16, 1>(80),
                                           ql_l0.template select<16, 1>(96), ql_l0.template select<16, 1>(112),
                                           qh_w.template select<16, 1>(64),  qh_w.template select<16, 1>(80),
                                           qh_w.template select<16, 1>(96),  qh_w.template select<16, 1>(112), 4, 4, bw);
                        d1 = xmx::dpas<8, 8, float>(es::simd<float, 128>(0.0f), bw, a5);
                        apply_quarter(64, d0, d1);

                        unpack_q6k_vnni_16(ql_l1.template select<16, 1>(0),  ql_l1.template select<16, 1>(16),
                                           ql_l1.template select<16, 1>(32), ql_l1.template select<16, 1>(48),
                                           qh_w.template select<16, 1>(0),   qh_w.template select<16, 1>(16),
                                           qh_w.template select<16, 1>(32),  qh_w.template select<16, 1>(48), 4, 6, bw);
                        d0 = xmx::dpas<8, 8, float>(es::simd<float, 128>(0.0f), bw, a6);
                        unpack_q6k_vnni_16(ql_l1.template select<16, 1>(64), ql_l1.template select<16, 1>(80),
                                           ql_l1.template select<16, 1>(96), ql_l1.template select<16, 1>(112),
                                           qh_w.template select<16, 1>(64),  qh_w.template select<16, 1>(80),
                                           qh_w.template select<16, 1>(96),  qh_w.template select<16, 1>(112), 4, 6, bw);
                        d1 = xmx::dpas<8, 8, float>(es::simd<float, 128>(0.0f), bw, a7);
                        apply_quarter(66, d0, d1);
                    }
                }
            }
        }

        epilogue_reduce_store<N_TILES, WG_K, 0u>(loc_n, tid, n0_base, N, M, acc, Y, bias, add_to_y);
    }
};

// -----------------------------------------------------------------------------
// 3. Dense IQ4_XS ESIMD DPAS Kernel (M = 1..8, 2D WG_N x WG_K, N_TILES = 1|2)
// -----------------------------------------------------------------------------
template <int N_TILES, int WG_N, int WG_K>
struct EsimdDenseIq4xsDpasKernel {
    static_assert(N_TILES == 1 || N_TILES == 2);
    static_assert(WG_K == 1 || WG_K == 2 || WG_K == 4 || WG_K == 8 || WG_K == 16);
    static constexpr size_t TILE_DW     = 544u;
    static constexpr uint32_t LUT_BYTES = 1024u;

    const uint32_t* W;
    const float* X;
    float* Y;
    const float* bias;
    int N, K, M;
    bool add_to_y;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>
        };
    }

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        constexpr int WG_TOTAL = WG_N * WG_K;
        constexpr uint32_t RED_BYTES = (WG_K > 1) ? static_cast<uint32_t>(WG_N * N_TILES * WG_K) * 512u : 0u;
        es::slm_init<LUT_BYTES + RED_BYTES>();

        const int loc_n    = static_cast<int>(it.get_local_id(0));
        const int tid      = static_cast<int>(it.get_local_id(1));
        const int loc_flat = loc_n * WG_K + tid;
        init_iq4xs_slm_lut<WG_TOTAL>(loc_flat);
        if constexpr (WG_TOTAL > 1) es::barrier();

        const int wg_n0   = (static_cast<int>(it.get_group(0)) * WG_N + loc_n) * N_TILES;
        const int n0_base = wg_n0 * 16;
        const int nb      = K / 256;
        const unsigned x_surf_w = static_cast<unsigned>(static_cast<size_t>(K) * sizeof(float)) - 1u;
        const unsigned x_surf_h = static_cast<unsigned>(M) - 1u;

        es::simd<float, 128> acc[N_TILES];
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) acc[nt] = 0.0f;

        if (n0_base < N) {
            #pragma nounroll
            for (int b = tid; b < nb; b += WG_K) {
                es::simd<uint32_t, 16> sl[N_TILES], sh[N_TILES];
                es::simd<float, 16> d[N_TILES];
                #pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt) {
                    const int tile_idx = wg_n0 + nt;
                    if (tile_idx * 16 < N) {
                        const uint32_t* tile = W + (static_cast<size_t>(tile_idx) * nb + b) * TILE_DW;
                        es::simd<uint32_t, 32> hdr = load_stream_cached<uint32_t, 32>(tile);
                        es::simd<uint32_t, 16> h0  = hdr.template select<16, 1>(0);
                        sl[nt] = hdr.template select<16, 1>(16);
                        es::simd<uint16_t, 16> du = h0 & 0xFFFFu;
                        sh[nt] = h0 >> 16u;
                        d[nt]  = es::simd<float, 16>(du.template bit_cast_view<hf>());
                    }
                }

                #pragma nounroll
                for (int pair = 0; pair < 4; ++pair) {
                    es::simd<uint32_t, 128> qw[N_TILES];
                    #pragma unroll
                    for (int nt = 0; nt < N_TILES; ++nt) {
                        const int tile_idx = wg_n0 + nt;
                        if (tile_idx * 16 < N) {
                            const uint32_t* tile = W + (static_cast<size_t>(tile_idx) * nb + b) * TILE_DW;
                            qw[nt] = load_stream_cached<uint32_t, 128>(tile + 32u + pair * 128u);
                        }
                    }

                    #pragma unroll
                    for (int s = 0; s < 2; ++s) {
                        const int ib = pair * 2 + s;
                        const int k0 = b * 256 + ib * 32;
                        const es::simd<hf, 128> a0 = load_x_tile_hf(X, x_surf_w, x_surf_h, k0);
                        const es::simd<hf, 128> a1 = load_x_tile_hf(X, x_surf_w, x_surf_h, k0 + 16);
                        const int qoff = s * 64;

                        #pragma unroll
                        for (int nt = 0; nt < N_TILES; ++nt) {
                            if ((wg_n0 + nt) * 16 < N) {
                                const es::simd<uint32_t, 16> ls =
                                    ((sl[nt] >> static_cast<uint32_t>(4 * ib)) & 0x0Fu) |
                                    (((sh[nt] >> static_cast<uint32_t>(2 * ib)) & 0x03u) << 4u);
                                const es::simd<float, 16> db = d[nt] * (es::simd<float, 16>(ls) - 32.0f);
                                es::simd<hf, 256> bw;
                                unpack_iq4xs_vnni_16(
                                    qw[nt].template select<16, 1>(qoff + 0),  qw[nt].template select<16, 1>(qoff + 16),
                                    qw[nt].template select<16, 1>(qoff + 32), qw[nt].template select<16, 1>(qoff + 48),
                                    0, bw);
                                es::simd<float, 128> sub_acc = xmx::dpas<8, 8, float>(es::simd<float, 128>(0.0f), bw, a0);
                                unpack_iq4xs_vnni_16(
                                    qw[nt].template select<16, 1>(qoff + 0),  qw[nt].template select<16, 1>(qoff + 16),
                                    qw[nt].template select<16, 1>(qoff + 32), qw[nt].template select<16, 1>(qoff + 48),
                                    4, bw);
                                sub_acc = xmx::dpas<8, 8, float>(sub_acc, bw, a1);
                                scale_acc_8(acc[nt], sub_acc, db);
                            }
                        }
                    }
                }
            }
        }

        epilogue_reduce_store<N_TILES, WG_K, LUT_BYTES>(loc_n, tid, n0_base, N, M, acc, Y, bias, add_to_y);
    }
};

// -----------------------------------------------------------------------------
// Launchers & Dispatch
// -----------------------------------------------------------------------------
template <int N_TILES, int WG_N, int WG_K>
inline sycl::event launch_dense_dpas_slice(
    sycl::queue& q, uint32_t wtype,
    const uint8_t* W, const float* X, float* Y,
    int N, int K, int M_slice, const float* bias, bool add_to_y
) {
    const size_t total_nt = static_cast<size_t>(N / 16);
    const size_t g_n = (total_nt + static_cast<size_t>(N_TILES * WG_N) - 1u) / static_cast<size_t>(N_TILES * WG_N);
    const sycl::nd_range<2> rng(sycl::range<2>(g_n * WG_N, WG_K), sycl::range<2>(WG_N, WG_K));
    if (wtype == GGML_Q4_K) {
        return q.parallel_for(rng, EsimdDenseK45DpasKernel<GGML_Q4_K, N_TILES, WG_N, WG_K>{
            reinterpret_cast<const uint32_t*>(W), X, Y, bias, N, K, M_slice, add_to_y});
    }
    if (wtype == GGML_Q5_K) {
        return q.parallel_for(rng, EsimdDenseK45DpasKernel<GGML_Q5_K, N_TILES, WG_N, WG_K>{
            reinterpret_cast<const uint32_t*>(W), X, Y, bias, N, K, M_slice, add_to_y});
    }
    if (wtype == GGML_Q6_K) {
        return q.parallel_for(rng, EsimdDenseQ6KDpasKernel<N_TILES, WG_N, WG_K>{
            W, X, Y, bias, N, K, M_slice, add_to_y});
    }
    return q.parallel_for(rng, EsimdDenseIq4xsDpasKernel<N_TILES, WG_N, WG_K>{
        reinterpret_cast<const uint32_t*>(W), X, Y, bias, N, K, M_slice, add_to_y});
}

inline bool launch_dense_dpas_m8(
    sycl::queue& q, uint32_t wtype,
    const uint8_t* W, const float* X, float* Y,
    int N, int K, int M,
    const float* bias = nullptr, bool add_to_y = false,
    sycl::event* out_ev = nullptr, int geometry_rows = 0
) {
    // A prefix or tail of a full head must use that head's K-split to reproduce
    // the same sums. N is always the actual row count and output stride.
    if (geometry_rows == 0) geometry_rows = N;
    if (!q.is_in_order() || !is_dense_dpas_eligible(wtype, W, N, K) || M <= 0 ||
        geometry_rows < N || geometry_rows % 16 != 0 ||
        !X || (reinterpret_cast<uintptr_t>(X) & 63u) != 0 ||
        !Y || (reinterpret_cast<uintptr_t>(Y) & 15u) != 0 ||
        (bias && (reinterpret_cast<uintptr_t>(bias) & 15u) != 0)) {
        return false;
    }

    // Each input row spans a multiple of 1024 bytes and each output row a
    // multiple of 64, preserving the checked alignment across all slices.
    auto launch = [&]<int N_TILES, int WG_N, int WG_K>() {
        for (int row = 0; row < M;) {
            const int count = std::min(8, M - row);
            const float* xp = X + static_cast<size_t>(row) * K;
            float* yp = Y + static_cast<size_t>(row) * N;
            auto ev = launch_dense_dpas_slice<N_TILES, WG_N, WG_K>(
                q, wtype, W, xp, yp, N, K, count, bias, add_to_y);
            ::b70::prof_emit(ev);
            row += count;
            if (out_ev && row == M) *out_ev = ev;
        }
    };

    // Carbon's measured geometry selection. Instantiate only its live arms.
    if (geometry_rows >= 65536) launch.template operator()<1, 8, 1>();
    else if (geometry_rows >= 4096) {
        if (wtype == GGML_Q6_K && K >= 2048) launch.template operator()<2, 2, 4>();
        else launch.template operator()<1, 8, 2>();
    } else if (K >= 4096) launch.template operator()<1, 1, 16>();
    else if (K >= 2048) launch.template operator()<1, 2, 4>();
    else launch.template operator()<1, 4, 2>();
    return true;
}

} // namespace b70::dense_kquant_iq4xs_dpas
