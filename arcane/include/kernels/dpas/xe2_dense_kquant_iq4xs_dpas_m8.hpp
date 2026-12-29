#pragma once
// Wave-15M Track C (Carbon Pro): Unified Arbitrary-K Dense Q4_K, Q5_K, Q6_K, IQ4_XS
// ESIMD xmx::dpas GEMM for M = 1..4 (RC=4), M = 5..8 (RC=8), and M > 8 sliced or grouped for prefill.
//
// Features:
//   - Arbitrary K % 256 == 0 (supports K = 2048..17408+ across Qwen3.8-27B, Qwen4, Gemma-4).
//   - Zero extra permanent VRAM AND zero temporary global scratch:
//     * Fast single-pass SLM ConvertBandKernel for K <= 4096 (at most 52.5 KiB).
//     * Exact race-free in-place cycle-chase TransposeBandBlocksInplaceKernel +
//       ShuffleTileKernel (3.3 KiB SLM) for K > 4096.
//   - Dedicated RC=4 (xmx::dpas<8, 4, float>) specialization for M = 1..4 (halves
//     accumulator GRFs, X loads, scale/bias FMAs, and SLM reduction vs RC=8).
//   - Single-kernel launch: loads X[M, K] directly via Xe2 2D LSC block loads with
//     hardware row masking and computes FP32 row sums prior to half conversion.
//   - Request grf_size<128>. Recheck register allocation for new shapes in .ze_info.

#include "ggml_types.hpp"
#include "kernel_plan_types.hpp"
#include "prof_hook.hpp"

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <sycl/ext/intel/experimental/esimd/math.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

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
constexpr size_t tile_raw_hw_for_xmx(size_t t) {
    constexpr size_t block_hw = block_bytes(WType) / sizeof(uint16_t);
    constexpr size_t tile_hw  = 16u * block_hw;
    size_t row   = (t / 2u) % 16u;
    size_t field = (t / 32u) * 2u + (t & 1u);
    if constexpr (WType == GGML_Q6_K) {
        if (t >= tile_hw - 16u) {
            row   = t - (tile_hw - 16u);
            field = block_hw - 1u;
        }
    }
    return row * block_hw + field;
}

template <uint32_t WType>
constexpr size_t raw_halfword_for_xmx(size_t packed_hw, size_t nb) {
    constexpr size_t block_hw = block_bytes(WType) / sizeof(uint16_t);
    constexpr size_t tile_hw  = 16u * block_hw;
    const size_t b       = packed_hw / tile_hw;
    const size_t t       = packed_hw % tile_hw;
    const size_t in_tile = tile_raw_hw_for_xmx<WType>(t);
    const size_t row     = in_tile / block_hw;
    const size_t field   = in_tile % block_hw;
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

template <size_t BLOCK_HW, bool Inverse>
struct TransposeBandBlocksInplaceKernel {
    uint16_t* weights;
    size_t nb, band_hw;
    sycl::local_accessor<uint32_t, 1> vis;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>
        };
    }

    void operator()(sycl::nd_item<1> it) const {
        uint16_t* data = weights + it.get_group_linear_id() * band_hw;
        const size_t tid       = it.get_local_linear_id();
        const size_t wg        = it.get_local_range(0);
        const size_t n_blks    = 16u * nb;
        const size_t vis_words = (n_blks + 31u) / 32u;
        for (size_t i = tid; i < vis_words; i += wg) vis[i] = 0u;
        it.barrier(sycl::access::fence_space::local_space);

        auto prev_idx = [&](size_t idx) -> size_t {
            if constexpr (!Inverse) return (idx % 16u) * nb + (idx / 16u);
            else                    return (idx % nb) * 16u + (idx / nb);
        };

        for (size_t start = 1; start + 1 < n_blks; ++start) {
            const uint32_t seen = (vis[start >> 5] >> (start & 31u)) & 1u;
            if (seen) continue;
            uint16_t saved = 0;
            if (tid < BLOCK_HW) saved = data[start * BLOCK_HW + tid];
            it.barrier(sycl::access::fence_space::global_and_local);

            size_t cur = start;
            while (true) {
                const size_t src = prev_idx(cur);
                if (src == start) break;
                if (tid < BLOCK_HW) data[cur * BLOCK_HW + tid] = data[src * BLOCK_HW + tid];
                it.barrier(sycl::access::fence_space::global_and_local);
                if (tid == 0) vis[cur >> 5] |= (1u << (cur & 31u));
                cur = src;
            }
            if (tid < BLOCK_HW) data[cur * BLOCK_HW + tid] = saved;
            if (tid == 0) vis[cur >> 5] |= (1u << (cur & 31u));
            it.barrier(sycl::access::fence_space::global_and_local);
        }
    }
};

template <uint32_t WType, bool Inverse>
struct ShuffleTileKernel {
    uint16_t* weights;
    sycl::local_accessor<uint16_t, 1> tmp;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>
        };
    }

    void operator()(sycl::nd_item<1> it) const {
        constexpr size_t block_hw = block_bytes(WType) / sizeof(uint16_t);
        constexpr size_t tile_hw  = 16u * block_hw;
        uint16_t* tile = weights + it.get_group_linear_id() * tile_hw;
        const size_t tid = it.get_local_linear_id();
        const size_t wg  = it.get_local_range(0);
        for (size_t i = tid; i < tile_hw; i += wg) {
            const size_t dst = Inverse ? tile_raw_hw_for_xmx<WType>(i) : i;
            tmp[dst] = tile[i];
        }
        it.barrier(sycl::access::fence_space::local_space);
        for (size_t i = tid; i < tile_hw; i += wg) {
            const size_t src = Inverse ? i : tile_raw_hw_for_xmx<WType>(i);
            tile[i] = tmp[src];
        }
    }
};

inline bool is_dense_dpas_eligible(uint32_t wtype, const void* weights, int N, int K) {
    // The Xe2 2D activation load encodes a surface pitch of at most 2^24 bytes.
    constexpr int max_surface_k = (1 << 24) / sizeof(float);
    return block_bytes(wtype) != 0 && weights != nullptr &&
           (reinterpret_cast<uintptr_t>(weights) & 15u) == 0 &&
           N > 0 && N % 16 == 0 && K >= 256 && K % 256 == 0 && K <= max_surface_k;
}

template <bool Inverse>
inline bool convert_dense_gpu_inplace(sycl::queue& q, uint32_t wtype, uint8_t* weights, int N, int K) {
    if (!q.is_in_order() || !is_dense_dpas_eligible(wtype, weights, N, K)) return false;
    const size_t bb       = block_bytes(wtype);
    const size_t nb       = static_cast<size_t>(K) / 256u;
    const size_t block_hw = bb / sizeof(uint16_t);
    const size_t tile_hw  = 16u * block_hw;
    const size_t band_hw  = nb * tile_hw;
    const size_t groups   = static_cast<size_t>(N / 16);
    uint16_t* w16 = reinterpret_cast<uint16_t*>(weights);

    auto run_type = [&]<uint32_t WT>() {
        constexpr size_t bhw = block_bytes(WT) / sizeof(uint16_t);
        constexpr size_t wg  = 128u;
        if (K <= 4096) {
            q.submit([&](sycl::handler& h) {
                sycl::local_accessor<uint16_t, 1> tmp(band_hw, h);
                h.parallel_for(sycl::nd_range<1>(groups * wg, wg),
                               ConvertBandKernel<WT, Inverse>{w16, nb, band_hw, tmp});
            });
        } else {
            const size_t vis_words = (16u * nb + 31u) / 32u;
            const size_t n_tiles   = groups * nb;
            auto transpose = [&] {
                q.submit([&](sycl::handler& h) {
                    sycl::local_accessor<uint32_t, 1> vis(vis_words, h);
                    h.parallel_for(sycl::nd_range<1>(groups * wg, wg),
                                   TransposeBandBlocksInplaceKernel<bhw, Inverse>{w16, nb, band_hw, vis});
                });
            };
            auto shuffle = [&] {
                q.submit([&](sycl::handler& h) {
                    sycl::local_accessor<uint16_t, 1> tmp(16u * bhw, h);
                    h.parallel_for(sycl::nd_range<1>(n_tiles * wg, wg),
                                   ShuffleTileKernel<WT, Inverse>{w16, tmp});
                });
            };
            if constexpr (Inverse) {
                shuffle();
                transpose();
            } else {
                transpose();
                shuffle();
            }
        }
    };

    if (wtype == GGML_Q4_K)        run_type.template operator()<GGML_Q4_K>();
    else if (wtype == GGML_Q5_K)   run_type.template operator()<GGML_Q5_K>();
    else if (wtype == GGML_Q6_K)   run_type.template operator()<GGML_Q6_K>();
    else                           run_type.template operator()<GGML_IQ4_XS>();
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

template <int RC>
ESIMD_INLINE es::simd<hf, RC * 16> load_x_tile_hf(
    const float* X, unsigned x_surf_w, unsigned x_surf_h, int k_off
) SYCL_ESIMD_FUNCTION {
    const es::simd<float, RC * 16> xf = esx::lsc_load_2d<float, 16, RC, 1, false, false>(
        X, x_surf_w, x_surf_h, x_surf_w, k_off, 0);
    return es::simd<hf, RC * 16>(es::min(es::max(xf, -65504.0f), 65504.0f));
}

template <int RC>
ESIMD_INLINE void load_x_pair_hf_sum(
    const float* X, unsigned x_surf_w, unsigned x_surf_h, int k0,
    es::simd<hf, RC * 16>& a0, es::simd<hf, RC * 16>& a1, es::simd<float, RC>& sx
) SYCL_ESIMD_FUNCTION {
    const es::simd<float, RC * 16> xf0 = esx::lsc_load_2d<float, 16, RC, 1, false, false>(
        X, x_surf_w, x_surf_h, x_surf_w, k0, 0);
    const es::simd<float, RC * 16> xf1 = esx::lsc_load_2d<float, 16, RC, 1, false, false>(
        X, x_surf_w, x_surf_h, x_surf_w, k0 + 16, 0);
    a0 = es::simd<hf, RC * 16>(es::min(es::max(xf0, -65504.0f), 65504.0f));
    a1 = es::simd<hf, RC * 16>(es::min(es::max(xf1, -65504.0f), 65504.0f));
    es::simd<float, RC * 16> s16 = xf0 + xf1;
    es::simd<float, RC * 8>  s8  = s16.template select<RC * 8, 2>(0) + s16.template select<RC * 8, 2>(1);
    es::simd<float, RC * 4>  s4  = s8.template select<RC * 4, 2>(0)  + s8.template select<RC * 4, 2>(1);
    es::simd<float, RC * 2>  s2  = s4.template select<RC * 2, 2>(0)  + s4.template select<RC * 2, 2>(1);
    sx = s2.template select<RC, 2>(0) + s2.template select<RC, 2>(1);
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

template <int RC>
ESIMD_INLINE void scale_bias_acc_rc(
    es::simd<float, RC * 16>& acc, es::simd<float, RC * 16> sub_acc,
    es::simd<float, 16> d_s, es::simd<float, 16> dm_s,
    es::simd<float, RC> sx
) SYCL_ESIMD_FUNCTION {
    #pragma unroll
    for (int m = 0; m < RC; ++m) {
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

template <int RC>
ESIMD_INLINE void scale_acc_rc(
    es::simd<float, RC * 16>& acc,
    es::simd<float, RC * 16> sub_acc,
    const es::simd<float, 16>& db
) SYCL_ESIMD_FUNCTION {
    #pragma unroll
    for (int m = 0; m < RC; ++m) {
        const es::simd<float, 16> a_m = acc.template select<16, 1>(m * 16);
        const es::simd<float, 16> s_m = sub_acc.template select<16, 1>(m * 16);
        acc.template select<16, 1>(m * 16) = esx::fma(db, s_m, a_m);
    }
}

template <int RC, int N_TILES, int WG_K, uint32_t SLM_OFF>
ESIMD_INLINE void epilogue_reduce_store(
    int loc_n, int tid, int n0_base, int N, int M,
    es::simd<float, RC * 16> (&acc)[N_TILES],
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
        constexpr uint32_t STRIDE_NT = static_cast<uint32_t>(RC * 16 * 4);
        const uint32_t n_slice = SLM_OFF + static_cast<uint32_t>(loc_n) * static_cast<uint32_t>(N_TILES * WG_K) * STRIDE_NT;
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            const uint32_t base = n_slice + static_cast<uint32_t>(nt * WG_K + tid) * STRIDE_NT;
            es::slm_block_store<float, 64>(base + 0u, acc[nt].template select<64, 1>(0));
            if constexpr (RC == 8) {
                es::slm_block_store<float, 64>(base + 256u, acc[nt].template select<64, 1>(64));
            }
        }
        es::barrier();
        const int total_tasks = M * N_TILES;
        for (int task = tid; task < total_tasks; task += WG_K) {
            const int m  = task / N_TILES;
            const int nt = task % N_TILES;
            const int n0 = n0_base + nt * 16;
            if (n0 >= N) continue;
            es::simd<float, 16> sum = es::slm_block_load<float, 16>(
                n_slice + static_cast<uint32_t>(nt * WG_K) * STRIDE_NT + m * 64u);
            #pragma unroll
            for (int t = 1; t < WG_K; ++t) {
                sum += es::slm_block_load<float, 16>(
                    n_slice + static_cast<uint32_t>(nt * WG_K + t) * STRIDE_NT + m * 64u);
            }
            if (bias != nullptr) sum += es::block_load<float, 16>(bias + n0);
            float* dst = Y + static_cast<size_t>(m) * N_sz + n0;
            if (add_to_y) sum += es::block_load<float, 16>(dst);
            es::block_store<float, 16>(dst, sum);
        }
    }
}

// Each panel owns RC rows and independent accumulators. Panels in the same
// group share packed weights. SLM holds the IQ LUT, reductions, then weights.
// A short final K round may have idle tid values; all workers still synchronize.
template <uint32_t WT, int RC, int N_TILES, int WG_N, int WG_K, int MT_M>
struct DenseLayout {
    static_assert(MT_M == 1 || (RC == 8 && N_TILES == 2 && WG_N == 1 &&
                                WG_K == 4 && MT_M >= 2 && MT_M <= 4));
    static constexpr int PANELS = MT_M;
    static constexpr int TILES = N_TILES;
    static constexpr int SPLIT = WG_K;
    static constexpr int WORKERS = MT_M * WG_N * WG_K;
    static constexpr uint32_t LUT = WT == GGML_IQ4_XS ? 1024u : 0u;
    static constexpr uint32_t RED = WG_K > 1 ? WORKERS * N_TILES * RC * 64u : 0u;
    static constexpr uint32_t TILE = xmx_tile_bytes(WT);
    // Two N tiles on one panel only stage the K45 scale and high-bit planes.
    // Each worker owns its copy, so this adds no K-loop barriers.
    static constexpr uint32_t PREFIX = WT == GGML_Q5_K ? 768u : WT == GGML_Q4_K ? 256u : 0u;
    static constexpr uint32_t STAGE = MT_M > 1 ? TILE : (N_TILES == 2 ? PREFIX : 0u);
    static constexpr uint32_t BYTES = LUT + RED + WG_N * WG_K * N_TILES * STAGE;
    static_assert(BYTES <= (MT_M == 1 ? 20u : 64u) * 1024u);
    static_assert(STAGE % 256u == 0 || STAGE % 256u == 32 || STAGE % 256u == 128);

    int lane, tid, group_n, group_m;
    constexpr int panel() const { return lane / WG_N; }
    constexpr int row() const { return (group_m * MT_M + panel()) * RC; }
    constexpr int tile0() const { return (group_n * WG_N + lane % WG_N) * N_TILES; }
    constexpr size_t index(int nt, int nb, int b) const {
        return static_cast<size_t>(tile0() + nt) * nb + b;
    }
    constexpr uint32_t slot(int nt) const {
        return LUT + RED + ((lane % WG_N * WG_K + tid) * N_TILES + nt) * STAGE;
    }
};

template <class Layout, class Body>
ESIMD_INLINE void dense_blocks(const Layout& l, const void* weights, int N, int nb,
                               Body body) SYCL_ESIMD_FUNCTION {
    constexpr int MT_M = Layout::PANELS, WG_K = Layout::SPLIT, N_TILES = Layout::TILES;
    constexpr uint32_t bytes = Layout::STAGE;
    #pragma nounroll
    for (int base = 0; base < nb; base += WG_K) {
        const int b = base + l.tid;
        if constexpr (MT_M > 1) {
            if (base != 0) es::barrier(); // finish reading the previous round
        }
        if constexpr (bytes != 0) {
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                if (b >= nb || l.tile0() + nt >= N / 16) continue;
                const auto* src = static_cast<const uint8_t*>(weights) + l.index(nt, nb, b) * Layout::TILE;
                const uint32_t dst = l.slot(nt);
                // Disjoint 256-byte chunks. IQ4_XS and Q6_K have short final chunks.
                for (uint32_t off = l.panel() * 256u; off + 256u <= bytes; off += MT_M * 256u) {
                    es::slm_block_store<uint32_t, 64>(dst + off,
                        load_stream_cached<uint32_t, 64>(reinterpret_cast<const uint32_t*>(src + off)));
                }
                if constexpr (bytes % 256u != 0) {
                    constexpr uint32_t off = bytes / 256u * 256u;
                    constexpr int tail = (bytes - off) / 4u;
                    if (l.panel() == static_cast<int>((off / 256u) % MT_M)) {
                        es::slm_block_store<uint32_t, tail>(dst + off,
                            load_stream_cached<uint32_t, tail>(reinterpret_cast<const uint32_t*>(src + off)));
                    }
                }
            }
        }
        if constexpr (MT_M > 1) es::barrier(); // publish the shared tile
        if (b < nb && l.tile0() < N / 16) body(b);
    }
}

template <typename T, int Count>
ESIMD_INLINE es::simd<T, Count> load_local(uint32_t off) SYCL_ESIMD_FUNCTION {
    if constexpr (Count <= 64) {
        return es::slm_block_load<T, Count>(off);
    } else {
        static_assert(Count == 128);
        es::simd<T, Count> v;
        v.template select<64, 1>(0) = es::slm_block_load<T, 64>(off);
        v.template select<64, 1>(64) = es::slm_block_load<T, 64>(off + 64 * sizeof(T));
        return v;
    }
}

template <int MT_M, typename T, int Count>
ESIMD_INLINE es::simd<T, Count> load_weight(const T* tile, uint32_t slot, uint32_t index) SYCL_ESIMD_FUNCTION {
    if constexpr (MT_M > 1) return load_local<T, Count>(slot + index * sizeof(T));
    else return load_stream_cached<T, Count>(tile + index);
}

// -----------------------------------------------------------------------------
// 1. Dense Q4_K / Q5_K ESIMD DPAS Kernel (RC = 4 or 8)
// -----------------------------------------------------------------------------
template <uint32_t WType, int RC, int N_TILES, int WG_N, int WG_K, int MT_M = 1, bool BOUNDED = false>
struct EsimdDenseK45DpasKernel {
    static_assert(WType == GGML_Q4_K || WType == GGML_Q5_K);
    static_assert(RC == 4 || RC == 8);
    static_assert(N_TILES == 1 || N_TILES == 2);
    static_assert(WG_K >= 1 && WG_K <= 16);
    static_assert(!BOUNDED || (RC == 8 && N_TILES == 2 && WG_N == 1 && WG_K == 4 && MT_M == 3));
    static constexpr bool IS_Q5 = (WType == GGML_Q5_K);
    static constexpr size_t QS_OFF_DW = IS_Q5 ? 192u : 64u;

    using Layout = DenseLayout<WType, RC, N_TILES, WG_N, WG_K, MT_M>;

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
        if constexpr (Layout::BYTES > 0) es::slm_init<Layout::BYTES>();
        const Layout l{static_cast<int>(it.get_local_id(0)), static_cast<int>(it.get_local_id(1)),
                       static_cast<int>(it.get_group(0)), static_cast<int>(it.get_group(1))};
        const int wg_n0 = l.tile0();
        const int nb = K / 256;
        const int rows = MT_M == 1 ? M : (BOUNDED ? std::min(RC, M - l.row()) : RC);
        const float* xp = X + static_cast<size_t>(l.row()) * K;
        float* yp = Y + static_cast<size_t>(l.row()) * N;
        const unsigned x_surf_w = static_cast<unsigned>(static_cast<size_t>(K) * sizeof(float)) - 1u;
        const unsigned x_surf_h = static_cast<unsigned>(rows) - 1u;

        es::simd<float, RC * 16> acc[N_TILES];
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) acc[nt] = 0.0f;

        dense_blocks(l, W, N, nb, [&](int b) SYCL_ESIMD_FUNCTION {
            // The original one-tile shapes can keep a single prefix in registers.
            es::simd<uint32_t, 64> single_hdr;
            es::simd<uint32_t, 128> single_qh;
            if constexpr (N_TILES == 1) {
                const uint32_t* tile = W + l.index(0, nb, b) * (Layout::TILE / 4u);
                single_hdr = load_stream_cached<uint32_t, 64>(tile);
                if constexpr (IS_Q5) single_qh = load_stream_cached<uint32_t, 128>(tile + 64u);
            }
            #pragma nounroll
            for (int grp = 0; grp < 4; ++grp) {
                // Both 32-value subgroups use the same quant bytes. Load X once
                // for both N tiles, then retire one tile's weights at a time.
                es::simd<hf, RC * 16> a0[2], a1[2];
                es::simd<float, RC> sx[2];
                #pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    load_x_pair_hf_sum<RC>(xp, x_surf_w, x_surf_h, b * 256 + grp * 64 + sub * 32,
                                           a0[sub], a1[sub], sx[sub]);
                }
                #pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt) {
                    if (wg_n0 + nt >= N / 16) continue;
                    const uint32_t* tile = W + l.index(nt, nb, b) * (Layout::TILE / 4u);
                    const auto hdr = N_TILES == 1 ? single_hdr : load_local<uint32_t, 64>(l.slot(nt));
                    es::simd<uint32_t, 128> qh = 0u;
                    if constexpr (IS_Q5)
                        qh = N_TILES == 1 ? single_qh : load_local<uint32_t, 128>(l.slot(nt) + 256u);
                    auto qw = load_weight<MT_M, uint32_t, 128>(tile, l.slot(nt), QS_OFF_DW + grp * 128u);
                    es::simd<float, 16> d1, dm1, d2, dm2;
                    decode_k45_scales_16(hdr, grp, d1, dm1, d2, dm2);
                    #pragma unroll
                    for (int sub = 0; sub < 2; ++sub) {
                        const int sb = grp * 2 + sub;
                        const int nsh = sub * 4;
                        es::simd<hf, 256> bw;
                        unpack_k45_vnni_16<IS_Q5>(
                            qw.template select<16, 1>(0),  qw.template select<16, 1>(16),
                            qw.template select<16, 1>(32), qw.template select<16, 1>(48),
                            qh.template select<16, 1>(0),  qh.template select<16, 1>(16),
                            qh.template select<16, 1>(32), qh.template select<16, 1>(48),
                            nsh, sb, bw);
                        es::simd<float, RC * 16> sub_acc = xmx::dpas<8, RC, float>(es::simd<float, RC * 16>(0.0f), bw, a0[sub]);
                        unpack_k45_vnni_16<IS_Q5>(
                            qw.template select<16, 1>(64), qw.template select<16, 1>(80),
                            qw.template select<16, 1>(96), qw.template select<16, 1>(112),
                            qh.template select<16, 1>(64), qh.template select<16, 1>(80),
                            qh.template select<16, 1>(96), qh.template select<16, 1>(112),
                            nsh, sb, bw);
                        sub_acc = xmx::dpas<8, RC, float>(sub_acc, bw, a1[sub]);
                        scale_bias_acc_rc<RC>(acc[nt], sub_acc, (sub == 0) ? d1 : d2,
                                              (sub == 0) ? dm1 : dm2, sx[sub]);
                    }
                }
            }
        });
        epilogue_reduce_store<RC, N_TILES, WG_K, Layout::LUT>(
            l.lane, l.tid, wg_n0 * 16, N, rows, acc, yp, bias, add_to_y);
    }
};

// -----------------------------------------------------------------------------
// 2. Dense Q6_K ESIMD DPAS Kernel (RC = 4 or 8)
// -----------------------------------------------------------------------------
template <int RC, int N_TILES, int WG_N, int WG_K, int MT_M = 1, bool BOUNDED = false>
struct EsimdDenseQ6KDpasKernel {
    static_assert(RC == 4 || RC == 8);
    static_assert(N_TILES == 1 || N_TILES == 2);
    static_assert(WG_K >= 1 && WG_K <= 16);
    static_assert(!BOUNDED || (RC == 8 && N_TILES == 2 && WG_N == 1 && WG_K == 4 && MT_M == 3));

    using Layout = DenseLayout<GGML_Q6_K, RC, N_TILES, WG_N, WG_K, MT_M>;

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
        if constexpr (Layout::BYTES > 0) es::slm_init<Layout::BYTES>();
        const Layout l{static_cast<int>(it.get_local_id(0)), static_cast<int>(it.get_local_id(1)),
                       static_cast<int>(it.get_group(0)), static_cast<int>(it.get_group(1))};
        const int wg_n0 = l.tile0();
        const int nb = K / 256;
        const int rows = MT_M == 1 ? M : (BOUNDED ? std::min(RC, M - l.row()) : RC);
        const float* xp = X + static_cast<size_t>(l.row()) * K;
        float* yp = Y + static_cast<size_t>(l.row()) * N;
        const unsigned x_surf_w = static_cast<unsigned>(static_cast<size_t>(K) * sizeof(float)) - 1u;
        const unsigned x_surf_h = static_cast<unsigned>(rows) - 1u;

        es::simd<float, RC * 16> acc[N_TILES];
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) acc[nt] = 0.0f;

        dense_blocks(l, W, N, nb, [&](int b) SYCL_ESIMD_FUNCTION {
            #pragma nounroll
            for (int h = 0; h < 2; ++h) {
                const int k_h = b * 256 + h * 128;
                const es::simd<hf, RC * 16> a0 = load_x_tile_hf<RC>(xp, x_surf_w, x_surf_h, k_h + 0);
                const es::simd<hf, RC * 16> a1 = load_x_tile_hf<RC>(xp, x_surf_w, x_surf_h, k_h + 16);
                const es::simd<hf, RC * 16> a2 = load_x_tile_hf<RC>(xp, x_surf_w, x_surf_h, k_h + 32);
                const es::simd<hf, RC * 16> a3 = load_x_tile_hf<RC>(xp, x_surf_w, x_surf_h, k_h + 48);
                const es::simd<hf, RC * 16> a4 = load_x_tile_hf<RC>(xp, x_surf_w, x_surf_h, k_h + 64);
                const es::simd<hf, RC * 16> a5 = load_x_tile_hf<RC>(xp, x_surf_w, x_surf_h, k_h + 80);
                const es::simd<hf, RC * 16> a6 = load_x_tile_hf<RC>(xp, x_surf_w, x_surf_h, k_h + 96);
                const es::simd<hf, RC * 16> a7 = load_x_tile_hf<RC>(xp, x_surf_w, x_surf_h, k_h + 112);

                #pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt) {
                    if (wg_n0 + nt >= N / 16) continue;
                    const uint8_t* tile = W + l.index(nt, nb, b) * Layout::TILE;
                    const auto* dw = reinterpret_cast<const uint32_t*>(tile);
                    const uint32_t slot = l.slot(nt);
                    auto du = load_weight<MT_M, uint16_t, 16>(reinterpret_cast<const uint16_t*>(tile), slot, 3328u / 2u);
                    const es::simd<float, 16> dv = es::simd<float, 16>(du.template bit_cast_view<hf>());
                    auto ql_l0 = load_weight<MT_M, uint32_t, 128>(dw, slot, h * 256);
                    auto ql_l1 = load_weight<MT_M, uint32_t, 128>(dw, slot, h * 256 + 128);
                    auto qh_w  = load_weight<MT_M, uint32_t, 128>(dw, slot, 2048u / 4u + h * 128);
                    auto scw   = load_weight<MT_M, uint32_t, 32>(dw, slot, 3072u / 4u + h * 32);
                    es::simd<int8_t, 128> scb     = scw.template bit_cast_view<int8_t>();

                    auto apply_quarter = [&](int sc_off, es::simd<float, RC * 16> qa_dp, es::simd<float, RC * 16> qb_dp) SYCL_ESIMD_FUNCTION {
                        const es::simd<float, 16> s0 = es::simd<float, 16>(scb.template select<16, 4>(sc_off)) * dv;
                        const es::simd<float, 16> s1 = es::simd<float, 16>(scb.template select<16, 4>(sc_off + 1)) * dv;
                        #pragma unroll
                        for (int m = 0; m < RC; ++m) {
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
                    es::simd<float, RC * 16> d0 = xmx::dpas<8, RC, float>(es::simd<float, RC * 16>(0.0f), bw, a0);
                    unpack_q6k_vnni_16(ql_l0.template select<16, 1>(64), ql_l0.template select<16, 1>(80),
                                       ql_l0.template select<16, 1>(96), ql_l0.template select<16, 1>(112),
                                       qh_w.template select<16, 1>(64),  qh_w.template select<16, 1>(80),
                                       qh_w.template select<16, 1>(96),  qh_w.template select<16, 1>(112), 0, 0, bw);
                    es::simd<float, RC * 16> d1 = xmx::dpas<8, RC, float>(es::simd<float, RC * 16>(0.0f), bw, a1);
                    apply_quarter(0, d0, d1);

                    unpack_q6k_vnni_16(ql_l1.template select<16, 1>(0),  ql_l1.template select<16, 1>(16),
                                       ql_l1.template select<16, 1>(32), ql_l1.template select<16, 1>(48),
                                       qh_w.template select<16, 1>(0),   qh_w.template select<16, 1>(16),
                                       qh_w.template select<16, 1>(32),  qh_w.template select<16, 1>(48), 0, 2, bw);
                    d0 = xmx::dpas<8, RC, float>(es::simd<float, RC * 16>(0.0f), bw, a2);
                    unpack_q6k_vnni_16(ql_l1.template select<16, 1>(64), ql_l1.template select<16, 1>(80),
                                       ql_l1.template select<16, 1>(96), ql_l1.template select<16, 1>(112),
                                       qh_w.template select<16, 1>(64),  qh_w.template select<16, 1>(80),
                                       qh_w.template select<16, 1>(96),  qh_w.template select<16, 1>(112), 0, 2, bw);
                    d1 = xmx::dpas<8, RC, float>(es::simd<float, RC * 16>(0.0f), bw, a3);
                    apply_quarter(2, d0, d1);

                    unpack_q6k_vnni_16(ql_l0.template select<16, 1>(0),  ql_l0.template select<16, 1>(16),
                                       ql_l0.template select<16, 1>(32), ql_l0.template select<16, 1>(48),
                                       qh_w.template select<16, 1>(0),   qh_w.template select<16, 1>(16),
                                       qh_w.template select<16, 1>(32),  qh_w.template select<16, 1>(48), 4, 4, bw);
                    d0 = xmx::dpas<8, RC, float>(es::simd<float, RC * 16>(0.0f), bw, a4);
                    unpack_q6k_vnni_16(ql_l0.template select<16, 1>(64), ql_l0.template select<16, 1>(80),
                                       ql_l0.template select<16, 1>(96), ql_l0.template select<16, 1>(112),
                                       qh_w.template select<16, 1>(64),  qh_w.template select<16, 1>(80),
                                       qh_w.template select<16, 1>(96),  qh_w.template select<16, 1>(112), 4, 4, bw);
                    d1 = xmx::dpas<8, RC, float>(es::simd<float, RC * 16>(0.0f), bw, a5);
                    apply_quarter(64, d0, d1);

                    unpack_q6k_vnni_16(ql_l1.template select<16, 1>(0),  ql_l1.template select<16, 1>(16),
                                       ql_l1.template select<16, 1>(32), ql_l1.template select<16, 1>(48),
                                       qh_w.template select<16, 1>(0),   qh_w.template select<16, 1>(16),
                                       qh_w.template select<16, 1>(32),  qh_w.template select<16, 1>(48), 4, 6, bw);
                    d0 = xmx::dpas<8, RC, float>(es::simd<float, RC * 16>(0.0f), bw, a6);
                    unpack_q6k_vnni_16(ql_l1.template select<16, 1>(64), ql_l1.template select<16, 1>(80),
                                       ql_l1.template select<16, 1>(96), ql_l1.template select<16, 1>(112),
                                       qh_w.template select<16, 1>(64),  qh_w.template select<16, 1>(80),
                                       qh_w.template select<16, 1>(96),  qh_w.template select<16, 1>(112), 4, 6, bw);
                    d1 = xmx::dpas<8, RC, float>(es::simd<float, RC * 16>(0.0f), bw, a7);
                    apply_quarter(66, d0, d1);
                }
            }
        });
        epilogue_reduce_store<RC, N_TILES, WG_K, Layout::LUT>(
            l.lane, l.tid, wg_n0 * 16, N, rows, acc, yp, bias, add_to_y);
    }
};

// -----------------------------------------------------------------------------
// 3. Dense IQ4_XS ESIMD DPAS Kernel (RC = 4 or 8)
// -----------------------------------------------------------------------------
template <int RC, int N_TILES, int WG_N, int WG_K, int MT_M = 1, bool BOUNDED = false>
struct EsimdDenseIq4xsDpasKernel {
    static_assert(RC == 4 || RC == 8);
    static_assert(N_TILES == 1 || N_TILES == 2);
    static_assert(WG_K >= 1 && WG_K <= 16);
    static_assert(!BOUNDED || (RC == 8 && N_TILES == 2 && WG_N == 1 && WG_K == 4 && MT_M == 3));

    using Layout = DenseLayout<GGML_IQ4_XS, RC, N_TILES, WG_N, WG_K, MT_M>;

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
        if constexpr (Layout::BYTES > 0) es::slm_init<Layout::BYTES>();
        const Layout l{static_cast<int>(it.get_local_id(0)), static_cast<int>(it.get_local_id(1)),
                       static_cast<int>(it.get_group(0)), static_cast<int>(it.get_group(1))};
        init_iq4xs_slm_lut<Layout::WORKERS>(l.lane * WG_K + l.tid);
        if constexpr (Layout::WORKERS > 1) es::barrier();
        const int wg_n0 = l.tile0();
        const int nb = K / 256;
        const int rows = MT_M == 1 ? M : (BOUNDED ? std::min(RC, M - l.row()) : RC);
        const float* xp = X + static_cast<size_t>(l.row()) * K;
        float* yp = Y + static_cast<size_t>(l.row()) * N;
        const unsigned x_surf_w = static_cast<unsigned>(static_cast<size_t>(K) * sizeof(float)) - 1u;
        const unsigned x_surf_h = static_cast<unsigned>(rows) - 1u;

        es::simd<float, RC * 16> acc[N_TILES];
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) acc[nt] = 0.0f;

        dense_blocks(l, W, N, nb, [&](int b) SYCL_ESIMD_FUNCTION {
            es::simd<uint32_t, 16> sl[N_TILES], sh[N_TILES];
            es::simd<float, 16> d[N_TILES];
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                const int tile_idx = wg_n0 + nt;
                if (tile_idx < N / 16) {
                    const uint32_t* tile = W + l.index(nt, nb, b) * (Layout::TILE / 4u);
                    es::simd<uint32_t, 32> hdr = load_weight<MT_M, uint32_t, 32>(tile, l.slot(nt), 0u);
                    es::simd<uint32_t, 16> h0  = hdr.template select<16, 1>(0);
                    sl[nt] = hdr.template select<16, 1>(16);
                    es::simd<uint16_t, 16> du = h0 & 0xFFFFu;
                    sh[nt] = h0 >> 16u;
                    d[nt]  = es::simd<float, 16>(du.template bit_cast_view<hf>());
                }
            }

            #pragma nounroll
            for (int ib = 0; ib < 8; ++ib) {
                const int k0 = b * 256 + ib * 32;
                const auto a0 = load_x_tile_hf<RC>(xp, x_surf_w, x_surf_h, k0);
                const auto a1 = load_x_tile_hf<RC>(xp, x_surf_w, x_surf_h, k0 + 16);
                #pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt) {
                    if (wg_n0 + nt >= N / 16) continue;
                    const uint32_t* tile = W + l.index(nt, nb, b) * (Layout::TILE / 4u);
                    auto qw = load_weight<MT_M, uint32_t, 64>(tile, l.slot(nt), 32u + ib * 64u);
                    const es::simd<uint32_t, 16> ls =
                        ((sl[nt] >> static_cast<uint32_t>(4 * ib)) & 0x0Fu) |
                        (((sh[nt] >> static_cast<uint32_t>(2 * ib)) & 0x03u) << 4u);
                    const es::simd<float, 16> db = d[nt] * (es::simd<float, 16>(ls) - 32.0f);
                    es::simd<hf, 256> bw;
                    unpack_iq4xs_vnni_16(
                        qw.template select<16, 1>(0),  qw.template select<16, 1>(16),
                        qw.template select<16, 1>(32), qw.template select<16, 1>(48),
                        0, bw);
                    es::simd<float, RC * 16> sub_acc = xmx::dpas<8, RC, float>(es::simd<float, RC * 16>(0.0f), bw, a0);
                    unpack_iq4xs_vnni_16(
                        qw.template select<16, 1>(0),  qw.template select<16, 1>(16),
                        qw.template select<16, 1>(32), qw.template select<16, 1>(48),
                        4, bw);
                    sub_acc = xmx::dpas<8, RC, float>(sub_acc, bw, a1);
                    scale_acc_rc<RC>(acc[nt], sub_acc, db);
                }
            }
        });
        epilogue_reduce_store<RC, N_TILES, WG_K, Layout::LUT>(
            l.lane, l.tid, wg_n0 * 16, N, rows, acc, yp, bias, add_to_y);
    }
};

// -----------------------------------------------------------------------------
// Launchers & Dispatch
// -----------------------------------------------------------------------------
struct LaunchCfg {
    int n_tiles;
    int wg_n;
    int wg_k;
};

// Only widen N where the original split was four. A different split changes
// both the FP32 block accumulation and the final sum, even for a head prefix.
// verify: the caller runs inside a VerifyScope (::b70::verify_mode_on()).
inline LaunchCfg select_cfg(uint32_t wtype, int N, int K, int M = 8, bool verify = false) {
    const int nb = K / 256;
    // Qwen3.8-27B (K=5120) must use the serial five-way split in VerifyScope.
    if (K > 4096 && N >= 4096 && (nb % 5) == 0 && (M <= 4 || verify))
        return {1, 1, 5};
    if (N >= 65536) return K > 4096 ? LaunchCfg{1, 1, 8} : LaunchCfg{1, 8, 1};
    if (K <= 4096) {
        if (N >= 4096) {
            if (wtype != GGML_Q6_K || K < 2048) return {1, 8, 2};
        } else {
            if (K == 4096) return {1, 1, 16};
            if (K < 2048) return {1, 4, 2};
        }
    }
    if (N == 16) return {1, 1, 4};
    return N >= 4096 && (nb % 4) == 0 ? LaunchCfg{2, 2, 4} : LaunchCfg{2, 1, 4};
}

template <int RC, int N_TILES, int WG_N, int WG_K, int MT_M = 1, bool BOUNDED = false>
inline sycl::event launch_dense_dpas_slice(
    sycl::queue& q, uint32_t wtype,
    const uint8_t* W, const float* X, float* Y,
    int N, int K, int M_slice, const float* bias, bool add_to_y
) {
    if constexpr (BOUNDED) {
        if (M_slice <= (MT_M - 1) * RC || M_slice >= MT_M * RC)
            throw std::invalid_argument("bounded dense DPAS slice out of panel range");
    }
    const size_t total_nt = static_cast<size_t>(N / 16);
    const size_t g_n = (total_nt + static_cast<size_t>(N_TILES * WG_N) - 1u) / static_cast<size_t>(N_TILES * WG_N);
    // Multi-panel launches cover whole groups unless BOUNDED caps the final
    // panel's rows via lsc_load_2d height & epilogue bounds (#400).
    const size_t g_m = MT_M == 1 ? 1u
        : (BOUNDED ? 1u : static_cast<size_t>(M_slice / (MT_M * RC)));
    const sycl::nd_range<2> rng(sycl::range<2>(g_n * WG_N * MT_M, g_m * WG_K),
                                sycl::range<2>(WG_N * MT_M, WG_K));
    if (wtype == GGML_Q4_K) {
        return q.parallel_for(rng, EsimdDenseK45DpasKernel<GGML_Q4_K, RC, N_TILES, WG_N, WG_K, MT_M, BOUNDED>{
            reinterpret_cast<const uint32_t*>(W), X, Y, bias, N, K, M_slice, add_to_y});
    }
    if (wtype == GGML_Q5_K) {
        return q.parallel_for(rng, EsimdDenseK45DpasKernel<GGML_Q5_K, RC, N_TILES, WG_N, WG_K, MT_M, BOUNDED>{
            reinterpret_cast<const uint32_t*>(W), X, Y, bias, N, K, M_slice, add_to_y});
    }
    if (wtype == GGML_Q6_K) {
        return q.parallel_for(rng, EsimdDenseQ6KDpasKernel<RC, N_TILES, WG_N, WG_K, MT_M, BOUNDED>{
            W, X, Y, bias, N, K, M_slice, add_to_y});
    }
    return q.parallel_for(rng, EsimdDenseIq4xsDpasKernel<RC, N_TILES, WG_N, WG_K, MT_M, BOUNDED>{
        reinterpret_cast<const uint32_t*>(W), X, Y, bias, N, K, M_slice, add_to_y});
}

template <int RC>
inline sycl::event dispatch_cfg_rc(
    sycl::queue& q, uint32_t wtype,
    const uint8_t* W, const float* X, float* Y,
    int N, int K, int M_slice, LaunchCfg cfg,
    const float* bias, bool add_to_y
) {
    if (cfg.n_tiles == 2 && cfg.wg_n == 2 && cfg.wg_k == 4)
        return launch_dense_dpas_slice<RC, 2, 2, 4>(q, wtype, W, X, Y, N, K, M_slice, bias, add_to_y);
    if (cfg.n_tiles == 2 && cfg.wg_n == 1 && cfg.wg_k == 4)
        return launch_dense_dpas_slice<RC, 2, 1, 4>(q, wtype, W, X, Y, N, K, M_slice, bias, add_to_y);
    if (cfg.n_tiles == 1 && cfg.wg_n == 8 && cfg.wg_k == 1)
        return launch_dense_dpas_slice<RC, 1, 8, 1>(q, wtype, W, X, Y, N, K, M_slice, bias, add_to_y);
    if (cfg.n_tiles == 1 && cfg.wg_n == 8 && cfg.wg_k == 2)
        return launch_dense_dpas_slice<RC, 1, 8, 2>(q, wtype, W, X, Y, N, K, M_slice, bias, add_to_y);
    if (cfg.n_tiles == 1 && cfg.wg_n == 4 && cfg.wg_k == 2)
        return launch_dense_dpas_slice<RC, 1, 4, 2>(q, wtype, W, X, Y, N, K, M_slice, bias, add_to_y);
    if (cfg.n_tiles == 1 && cfg.wg_n == 1 && cfg.wg_k == 4)
        return launch_dense_dpas_slice<RC, 1, 1, 4>(q, wtype, W, X, Y, N, K, M_slice, bias, add_to_y);
    if (cfg.n_tiles == 1 && cfg.wg_n == 1 && cfg.wg_k == 5)
        return launch_dense_dpas_slice<RC, 1, 1, 5>(q, wtype, W, X, Y, N, K, M_slice, bias, add_to_y);
    if (cfg.n_tiles == 1 && cfg.wg_n == 1 && cfg.wg_k == 8)
        return launch_dense_dpas_slice<RC, 1, 1, 8>(q, wtype, W, X, Y, N, K, M_slice, bias, add_to_y);
    return launch_dense_dpas_slice<RC, 1, 1, 16>(q, wtype, W, X, Y, N, K, M_slice, bias, add_to_y);
}

// plan: ::b70::kernel_plan::dense_dpas_plan(M). A default plan ignores the B70_DENSE_DPAS_* options and the
// caller's verify scope. emit: ::b70::prof_emit, called once per launched slice.
inline bool launch_dense_dpas_m8(
    sycl::queue& q, uint32_t wtype,
    const uint8_t* W, const float* X, float* Y,
    int N, int K, int M,
    const float* bias = nullptr, bool add_to_y = false,
    sycl::event* out_ev = nullptr, int geometry_rows = 0,
    const DenseDpasPlan& plan = {}, ProfEmitFn emit = nullptr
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

    // Select once for the entire batch, including any short final slice.
    const LaunchCfg cfg = select_cfg(wtype, geometry_rows, K, M, plan.verify);
    int row = 0;
    auto finish = [&](const sycl::event& ev, int count) {
        if (emit) emit(ev);
        row += count;
        if (out_ev && row == M) *out_ev = ev;
    };
    // Multi-panel weight reuse (MT_M <= 4) is default-on for large-M Balanced/Speed prefill where the
    // four-way reduction already applies (B70_DENSE_DPAS_PREFILL_MT=0 disables for A/B).
    // Wave-18F (#400): bounded final MT_M=3 panel default-on for rem in [17..23] (2 WGs/Xe-core <= 32 KiB SLM);
    // rem in [25..31] stays on MT3(24) + tail because MT_M=4 exceeds 32 KiB SLM (34,816 B).
    if (M >= 16 && !plan.verify && cfg.n_tiles == 2 && cfg.wg_k == 4 && plan.prefill_mt) {
        auto prefill = [&]<int MT_M, bool BOUNDED = false>(int count) {
            const float* xp = X + static_cast<size_t>(row) * K;
            float* yp = Y + static_cast<size_t>(row) * N;
            finish(launch_dense_dpas_slice<8, 2, 1, 4, MT_M, BOUNDED>(
                q, wtype, W, xp, yp, N, K, count, bias, add_to_y), count);
        };
        if (M >= 32) prefill.template operator()<4>(M / 32 * 32);
        const int rem = M - row;
        if (rem >= 24)
            prefill.template operator()<3>(24);
        else if (rem >= 17 && plan.bounded_tail)
            prefill.template operator()<3, true>(rem);
        else if (rem >= 16)
            prefill.template operator()<2>(16);
    }
    // K and N preserve the input/output alignment for every slice.
    while (row < M) {
        const int count = std::min(8, M - row);
        const float* xp = X + static_cast<size_t>(row) * K;
        float* yp = Y + static_cast<size_t>(row) * N;
        auto ev = count <= 4
            ? dispatch_cfg_rc<4>(q, wtype, W, xp, yp, N, K, count, cfg, bias, add_to_y)
            : dispatch_cfg_rc<8>(q, wtype, W, xp, yp, N, K, count, cfg, bias, add_to_y);
        finish(ev, count);
    }
    return true;
}

} // namespace b70::dense_kquant_iq4xs_dpas
