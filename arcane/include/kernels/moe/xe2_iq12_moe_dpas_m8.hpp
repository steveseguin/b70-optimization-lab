#pragma once
// Qwen4 balanced/speed grouped IQ1/IQ2 MoE. Carbon Pro's Wave-15O base kernels
// use FP16 grid quads and hardware prefetch. Source SHA256
// 178d52c8ca2f2179b958b1e2e64dcc399ed0f8e2e09d02215792ef6e3e5ff07d.
#include "kernels/registry/xetile16_v0.hpp"
#include "xe2_iq3_moe_dpas_m8.hpp"

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>

namespace b70::iq12_moe_dpas {

namespace es  = sycl::ext::intel::esimd;
namespace esx = sycl::ext::intel::experimental::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
using hf = sycl::half;
// 16x256 tile descriptors and halfword map (@status: stable, Pilot #2).
namespace xt16 = b70::kernels::registry::xetile16_v0;

static_assert(GGML_IQ2_S == xt16::kGgmlIq2S && GGML_IQ2_XS == xt16::kGgmlIq2Xs && GGML_IQ2_XXS == xt16::kGgmlIq2Xxs &&
              GGML_IQ1_M == xt16::kGgmlIq1M && GGML_IQ1_S == xt16::kGgmlIq1S);
static_assert(xt16::block_bytes_per_256(GGML_IQ1_S) == 50 && xt16::block_bytes_per_256(GGML_IQ1_M) == 56 &&
              xt16::block_bytes_per_256(GGML_IQ2_XXS) == 66 && xt16::block_bytes_per_256(GGML_IQ2_XS) == 74 &&
              xt16::block_bytes_per_256(GGML_IQ2_S) == 82);

struct MoeIq12ScratchM8 : kquant_moe_dpas::MoeDpasScratchM8 {
    const uint32_t* d_iq2s_hf;
    const uint32_t* d_iq2xs_hf;
    const uint32_t* d_iq2xxs_hf;
    const uint32_t* d_iq1m_hf;
};

using iq3_moe_dpas::aligned16;
using iq3_moe_dpas::load_lut_slm;
using iq3_moe_dpas::load_stream_cached;
using iq3_moe_dpas::scale_acc_8;
using kquant_moe_dpas::DpasEvents;
using kquant_moe_dpas::launch_fused_dedup_packx_m8;
using kquant_moe_dpas::launch_moe_slot_reduce;

inline constexpr bool is_iq12_dpas_type(uint32_t wtype) {
    return wtype == GGML_IQ2_S || wtype == GGML_IQ2_XS ||
           wtype == GGML_IQ2_XXS || wtype == GGML_IQ1_M || wtype == GGML_IQ1_S;
}

inline constexpr size_t block_bytes(uint32_t wtype) {
    return is_iq12_dpas_type(wtype) ? xt16::block_bytes_per_256(wtype) : 0u;
}

inline constexpr size_t xmx_tile_bytes(uint32_t wtype) {
    return 16u * block_bytes(wtype);
}

// -----------------------------------------------------------------------------
// In-place 16-row tile layout permutations (100% bijective halfword maps)
//
// IQ2_S [16 rows x 256 K] tile = 1312 B = 328 uint32_t = 656 uint16_t:
//   [  0..127] dw (512 B): qs[8 dw] interleaved by (ib=0..7, row=0..15)
//   [128..255] dw (512 B): signs[8 dw] interleaved by (ib=0..7, row=0..15)
//   [256..287] dw (128 B): qh[2 dw] interleaved by (half=0..1, row=0..15)
//   [288..319] dw (128 B): scales[2 dw] interleaved by (half=0..1, row=0..15)
//   [320..327] dw ( 32 B): d (uint16_t) for row=0..15
//
// IQ2_XS [16 rows x 256 K] tile = 1184 B = 296 uint32_t = 592 uint16_t:
//   [  0..255] dw (1024 B): qs[16 dw] interleaved by (ib=0..7, step=0..1, row=0..15)
//   [256..287] dw ( 128 B): scales[2 dw] interleaved by (half=0..1, row=0..15)
//   [288..295] dw (  32 B): d (uint16_t) for row=0..15
//
// IQ2_XXS [16 rows x 256 K] tile = 1056 B = 264 uint32_t = 528 uint16_t:
//   [  0..127] dw (512 B): qv[8 dw] interleaved by (ib=0..7, row=0..15)
//   [128..255] dw (512 B): sv[8 dw] interleaved by (ib=0..7, row=0..15)
//   [256..263] dw ( 32 B): d (uint16_t) for row=0..15
//
// IQ1_M [16 rows x 256 K] tile = 896 B = 224 uint32_t = 448 uint16_t:
//   [  0..127] dw (512 B): qs[8 dw] interleaved by (ib=0..7, row=0..15)
//   [128..191] dw (256 B): qh[4 dw] interleaved by (q_half=0..3, row=0..15)
//   [192..223] dw (128 B): scales[2 dw] interleaved by (sc_half=0..1, row=0..15)
//
// IQ1_S [16 rows x 256 K] tile = 800 B = 200 uint32_t = 400 uint16_t:
//   [  0..127] dw (512 B): qs[8 dw] interleaved by (ib=0..7, row=0..15)
//   [128..191] dw (256 B): qh[4 dw] interleaved by (ib_pair=0..3, row=0..15)
//   [192..199] dw ( 32 B): d (uint16_t) for row=0..15
// -----------------------------------------------------------------------------
inline constexpr size_t kIq2sOffQsDw     = 0u;
inline constexpr size_t kIq2sOffSignsDw  = 128u;
inline constexpr size_t kIq2sOffQhDw     = 256u;
inline constexpr size_t kIq2sOffScalesDw = 288u;
inline constexpr size_t kIq2sOffDHw      = 640u;
inline constexpr size_t kIq2sTileDw      = 328u;

inline constexpr size_t kIq2xsOffQsDw     = 0u;
inline constexpr size_t kIq2xsOffScalesDw = 256u;
inline constexpr size_t kIq2xsOffDHw      = 576u;
inline constexpr size_t kIq2xsTileDw      = 296u;

inline constexpr size_t kIq2xxsOffQvDw   = 0u;
inline constexpr size_t kIq2xxsOffSvDw   = 128u;
inline constexpr size_t kIq2xxsOffDHw    = 512u;
inline constexpr size_t kIq2xxsTileDw    = 264u;

inline constexpr size_t kIq1mOffQsDw     = 0u;
inline constexpr size_t kIq1mOffQhDw     = 128u;
inline constexpr size_t kIq1mOffScalesDw = 192u;
inline constexpr size_t kIq1mTileDw      = 224u;

inline constexpr size_t kIq1sOffQsDw     = 0u;
inline constexpr size_t kIq1sOffQhDw     = 128u;
inline constexpr size_t kIq1sOffDHw      = 384u;
inline constexpr size_t kIq1sTileDw      = 200u;

static_assert(xt16::tile_dw(GGML_IQ2_S) == kIq2sTileDw && xt16::tile_dw(GGML_IQ2_XS) == kIq2xsTileDw &&
              xt16::tile_dw(GGML_IQ2_XXS) == kIq2xxsTileDw && xt16::tile_dw(GGML_IQ1_M) == kIq1mTileDw &&
              xt16::tile_dw(GGML_IQ1_S) == kIq1sTileDw);

template <uint32_t WType>
inline constexpr size_t tile_dw() {
    static_assert(is_iq12_dpas_type(WType));
    return xt16::tile_dw(WType);
}

template <uint32_t WType>
constexpr size_t raw_halfword_for_xmx(size_t packed_hw, size_t nb) {
    constexpr size_t kBlockHw = block_bytes(WType) / sizeof(uint16_t);
    constexpr size_t kTileHw  = 16u * kBlockHw;
    const size_t b = packed_hw / kTileHw;
    const size_t t = packed_hw % kTileHw;
    size_t row = 0;
    size_t field = 0;
    if constexpr (WType == GGML_IQ2_S) {
        if (t < 256u) {
            const size_t ib = t / 32u, rem = t % 32u;
            row = rem / 2u;
            field = 1u + ib * 2u + (rem & 1u);
        } else if (t < 512u) {
            const size_t u = t - 256u, ib = u / 32u, rem = u % 32u;
            row = rem / 2u;
            field = 17u + ib * 2u + (rem & 1u);
        } else if (t < 576u) {
            const size_t u = t - 512u, half = u / 32u, rem = u % 32u;
            row = rem / 2u;
            field = 33u + half * 2u + (rem & 1u);
        } else if (t < 640u) {
            const size_t u = t - 576u, half = u / 32u, rem = u % 32u;
            row = rem / 2u;
            field = 37u + half * 2u + (rem & 1u);
        } else {
            row = t - 640u;
            field = 0u;
        }
    } else if constexpr (WType == GGML_IQ2_XS) {
        if (t < 512u) {
            const size_t dw = t / 32u, rem = t % 32u;
            row = rem / 2u;
            field = 1u + dw * 2u + (rem & 1u);
        } else if (t < 576u) {
            const size_t u = t - 512u, half = u / 32u, rem = u % 32u;
            row = rem / 2u;
            field = 33u + half * 2u + (rem & 1u);
        } else {
            row = t - 576u;
            field = 0u;
        }
    } else if constexpr (WType == GGML_IQ2_XXS) {
        if (t < 256u) {
            const size_t ib = t / 32u, rem = t % 32u;
            row = rem / 2u;
            field = 1u + ib * 4u + (rem & 1u);
        } else if (t < 512u) {
            const size_t u = t - 256u, ib = u / 32u, rem = u % 32u;
            row = rem / 2u;
            field = 3u + ib * 4u + (rem & 1u);
        } else {
            row = t - 512u;
            field = 0u;
        }
    } else if constexpr (WType == GGML_IQ1_S) {
        return ::b70::raw_halfword_for_iq1s_xmx(packed_hw, nb);
    } else {
        static_assert(WType == GGML_IQ1_M);
        if (t < 256u) {
            const size_t ib = t / 32u, rem = t % 32u;
            row = rem / 2u;
            field = ib * 2u + (rem & 1u);
        } else if (t < 384u) {
            const size_t u = t - 256u, qh_dw = u / 32u, rem = u % 32u;
            row = rem / 2u;
            field = 16u + qh_dw * 2u + (rem & 1u);
        } else {
            const size_t u = t - 384u, sc_dw = u / 32u, rem = u % 32u;
            row = rem / 2u;
            field = 24u + sc_dw * 2u + (rem & 1u);
        }
    }
    return (row * nb + b) * kBlockHw + field;
}

// Proof that the map equals xt16::raw_pos; see matches_xetile16_v0 for why it is not a call.
static_assert(iq3_moe_dpas::matches_xetile16_v0<GGML_IQ2_S, raw_halfword_for_xmx<GGML_IQ2_S>>());
static_assert(iq3_moe_dpas::matches_xetile16_v0<GGML_IQ2_XS, raw_halfword_for_xmx<GGML_IQ2_XS>>());
static_assert(iq3_moe_dpas::matches_xetile16_v0<GGML_IQ2_XXS, raw_halfword_for_xmx<GGML_IQ2_XXS>>());
static_assert(iq3_moe_dpas::matches_xetile16_v0<GGML_IQ1_M, raw_halfword_for_xmx<GGML_IQ1_M>>());
static_assert(iq3_moe_dpas::matches_xetile16_v0<GGML_IQ1_S, raw_halfword_for_xmx<GGML_IQ1_S>>());

template <uint32_t WType, bool Inverse>
struct ConvertIq12BandKernel {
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

template <bool Inverse>
inline bool convert_iq12_gpu_inplace(sycl::queue& q, uint32_t type, uint8_t* weights,
                                     int n_experts, int N, int K) {
    if (!q.is_in_order() || !weights || (reinterpret_cast<uintptr_t>(weights) & 1u) != 0 ||
        !is_iq12_dpas_type(type) || n_experts <= 0 || n_experts > 512 || N <= 0 || (N % 16) != 0 ||
        K <= 0 || K > 2304 || (K % 256) != 0)
        return false;
    const size_t nb = static_cast<size_t>(K) / 256u;
    const size_t band_hw = nb * (xmx_tile_bytes(type) / sizeof(uint16_t));
    const size_t groups = static_cast<size_t>(n_experts) * static_cast<size_t>(N / 16);
    auto ev = q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint16_t, 1> tmp(band_hw, h);
        constexpr size_t wg = 128;
        auto run = [&]<uint32_t WT>() {
            h.parallel_for(sycl::nd_range<1>(groups * wg, wg),
                           ConvertIq12BandKernel<WT, Inverse>{reinterpret_cast<uint16_t*>(weights), nb, band_hw, tmp});
        };
        if (type == GGML_IQ2_S)        run.template operator()<GGML_IQ2_S>();
        else if (type == GGML_IQ2_XS)  run.template operator()<GGML_IQ2_XS>();
        else if (type == GGML_IQ2_XXS) run.template operator()<GGML_IQ2_XXS>();
        else if (type == GGML_IQ1_S)   run.template operator()<GGML_IQ1_S>();
        else                           run.template operator()<GGML_IQ1_M>();
    });
    ::b70::prof_emit(ev);
    q.wait_and_throw();
    return true;
}

inline bool repack_iq12_to_xmx_gpu_inplace(sycl::queue& q, uint32_t type, uint8_t* weights,
                                           int n_experts, int N, int K) {
    return convert_iq12_gpu_inplace<false>(q, type, weights, n_experts, N, K);
}

inline bool unrepack_iq12_from_xmx_gpu_inplace(sycl::queue& q, uint32_t type, uint8_t* weights,
                                               int n_experts, int N, int K) {
    return convert_iq12_gpu_inplace<true>(q, type, weights, n_experts, N, K);
}

// Four dwords per grid entry supply eight FP16 values to the ESIMD SLM gathers.
template <bool Signed, size_t N>
consteval auto make_grid8_quads(const uint64_t (&grid)[N]) {
    std::array<uint32_t, 4 * N> quads{};
    for (size_t i = 0; i < N; ++i) {
        for (size_t j = 0; j < 8; ++j) {
            const uint8_t raw = static_cast<uint8_t>((grid[i] >> (8 * j)) & 255u);
            const _Float16 val = Signed ? static_cast<_Float16>(static_cast<int8_t>(raw))
                                        : static_cast<_Float16>(raw);
            const uint16_t bits = std::bit_cast<uint16_t>(val);
            quads[4 * i + j / 2] |= static_cast<uint32_t>(bits) << (16 * (j % 2));
        }
    }
    return quads;
}

alignas(64) inline constexpr auto iq2s_hf     = make_grid8_quads<false>(iquant_detail::iq2s_grid);
alignas(64) inline constexpr auto iq2xs_hf    = make_grid8_quads<false>(iquant_detail::iq2xs_grid);
alignas(64) inline constexpr auto iq2xxs_hf   = make_grid8_quads<false>(iquant_detail::iq2xxs_grid);
alignas(64) inline constexpr auto iq1m_hf     = make_grid8_quads<true>(iquant_detail::iq1s_grid);

ESIMD_INLINE es::simd<uint32_t, 16> parity7_to_8(es::simd<uint32_t, 16> s7) SYCL_ESIMD_FUNCTION {
    es::simd<uint32_t, 16> p = s7 ^ (s7 >> 4u);
    p ^= (p >> 2u);
    p ^= (p >> 1u);
    return s7 | ((p & 1u) << 7u);
}

ESIMD_INLINE void unpack_iq2_vnni_16(
    es::simd<uint32_t, 16> ix0, es::simd<uint32_t, 16> sg0,
    es::simd<uint32_t, 16> ix1, es::simd<uint32_t, 16> sg1,
    es::simd<hf, 256>& bw
) SYCL_ESIMD_FUNCTION {
    auto bw_u32 = bw.template bit_cast_view<uint32_t>();
    auto emit8 = [&](int g, es::simd<uint32_t, 16> ix, es::simd<uint32_t, 16> sg) SYCL_ESIMD_FUNCTION {
        es::simd<uint32_t, 64> gv = es::slm_gather<uint32_t, 64, 4>(ix << 4u);
        const es::simd<uint32_t, 16> m0 = ((sg & 0x01u) << 15u) | ((sg & 0x02u) << 30u);
        const es::simd<uint32_t, 16> m1 = ((sg & 0x04u) << 13u) | ((sg & 0x08u) << 28u);
        const es::simd<uint32_t, 16> m2 = ((sg & 0x10u) << 11u) | ((sg & 0x20u) << 26u);
        const es::simd<uint32_t, 16> m3 = ((sg & 0x40u) <<  9u) | ((sg & 0x80u) << 24u);
        bw_u32.template select<16, 1>((4 * g + 0) * 16) = gv.template select<16, 1>(0)  ^ m0;
        bw_u32.template select<16, 1>((4 * g + 1) * 16) = gv.template select<16, 1>(16) ^ m1;
        bw_u32.template select<16, 1>((4 * g + 2) * 16) = gv.template select<16, 1>(32) ^ m2;
        bw_u32.template select<16, 1>((4 * g + 3) * 16) = gv.template select<16, 1>(48) ^ m3;
    };
    emit8(0, ix0, sg0);
    emit8(1, ix1, sg1);
}

ESIMD_INLINE void unpack_iq1_vnni_16(
    es::simd<uint32_t, 16> ix0, es::simd<uint32_t, 16> ix1,
    es::simd<uint32_t, 16> delta_signs,
    es::simd<hf, 256>& bw
) SYCL_ESIMD_FUNCTION {
    es::simd<uint32_t, 16> d0_u =
        0x30003000u | ((delta_signs & 0x08u) << 12u) | ((delta_signs & 0x08u) << 28u);
    es::simd<uint32_t, 16> d1_u =
        0x30003000u | ((delta_signs & 0x80u) <<  8u) | ((delta_signs & 0x80u) << 24u);
    const es::simd<hf, 32> d0_h = d0_u.template bit_cast_view<hf>();
    const es::simd<hf, 32> d1_h = d1_u.template bit_cast_view<hf>();

    auto emit8 = [&](int g, es::simd<uint32_t, 16> ix, const es::simd<hf, 32>& dh) SYCL_ESIMD_FUNCTION {
        es::simd<uint32_t, 64> gv = es::slm_gather<uint32_t, 64, 4>(ix << 4u);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            es::simd<uint32_t, 16> w = gv.template select<16, 1>(k * 16);
            bw.template select<32, 1>((4 * g + k) * 32) = w.template bit_cast_view<hf>() + dh;
        }
    };
    emit8(0, ix0, d0_h);
    emit8(1, ix1, d1_h);
}

template <uint32_t WType>
inline constexpr int lut_dw_for() {
    if constexpr (WType == GGML_IQ2_S)        return 4096;
    else if constexpr (WType == GGML_IQ2_XS)  return 2048;
    else if constexpr (WType == GGML_IQ2_XXS) return 1024;
    else {
        static_assert(WType == GGML_IQ1_M || WType == GGML_IQ1_S);
        return 8192;
    }
}

// Evaluate one 256-weight tile (16 rows x 256 K) for Gate or Up or Down.
// The callback loads two adjacent 16-element activation columns for eight slots.
template <uint32_t WType, typename LoadA>
ESIMD_INLINE void eval_iq12_tile(
    const uint32_t* tile,
    int b,
    LoadA&& load_a,
    es::simd<float, 128>& acc
) SYCL_ESIMD_FUNCTION {
    if constexpr (WType == GGML_IQ2_S) {
        es::simd<uint16_t, 16> d_u = load_stream_cached<uint16_t, 16>(reinterpret_cast<const uint16_t*>(tile) + kIq2sOffDHw);
        const es::simd<float, 16> dq = es::simd<float, 16>(d_u.template bit_cast_view<hf>()) * 0.25f;
        es::simd<uint32_t, 32> qh = load_stream_cached<uint32_t, 32>(tile + kIq2sOffQhDw);
        es::simd<uint32_t, 32> sc = load_stream_cached<uint32_t, 32>(tile + kIq2sOffScalesDw);

        #pragma nounroll
        for (int half = 0; half < 2; ++half) {
            es::simd<uint32_t, 64> qs = load_stream_cached<uint32_t, 64>(tile + kIq2sOffQsDw + half * 64u);
            es::simd<uint32_t, 64> sg = load_stream_cached<uint32_t, 64>(tile + kIq2sOffSignsDw + half * 64u);
            const es::simd<uint32_t, 16> qh_h = qh.template select<16, 1>(half * 16);
            const es::simd<uint32_t, 16> sc_h = sc.template select<16, 1>(half * 16);

            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int ib = half * 4 + j;
                const uint32_t sh = static_cast<uint32_t>(8 * j);
                const es::simd<uint32_t, 16> qs_ib = qs.template select<16, 1>(j * 16);
                const es::simd<uint32_t, 16> sg_ib = sg.template select<16, 1>(j * 16);
                const es::simd<uint32_t, 16> qh_ib = (qh_h >> sh) & 0xFFu;
                const es::simd<uint32_t, 16> sc_ib = (sc_h >> sh) & 0xFFu;

                es::simd<hf, 128> a0, a1;
                load_a(b * 8 + ib, a0, a1);

                es::simd<hf, 256> bw;
                unpack_iq2_vnni_16(
                    (qs_ib & 0xFFu)         | ((qh_ib & 0x03u) << 8u), sg_ib & 0xFFu,
                    ((qs_ib >> 8u) & 0xFFu) | (((qh_ib >> 2u) & 0x03u) << 8u), (sg_ib >> 8u) & 0xFFu,
                    bw);
                es::simd<float, 128> s0 = xmx::dpas<8, 8, float>(es::simd<float, 128>(0.0f), bw, a0);
                scale_acc_8(acc, s0, dq * (0.5f + es::simd<float, 16>(sc_ib & 0x0Fu)));

                unpack_iq2_vnni_16(
                    ((qs_ib >> 16u) & 0xFFu) | (((qh_ib >> 4u) & 0x03u) << 8u), (sg_ib >> 16u) & 0xFFu,
                    (qs_ib >> 24u)           | (((qh_ib >> 6u) & 0x03u) << 8u), sg_ib >> 24u,
                    bw);
                es::simd<float, 128> s1 = xmx::dpas<8, 8, float>(es::simd<float, 128>(0.0f), bw, a1);
                scale_acc_8(acc, s1, dq * (0.5f + es::simd<float, 16>(sc_ib >> 4u)));
            }
        }
    } else if constexpr (WType == GGML_IQ2_XS) {
        es::simd<uint16_t, 16> d_u = load_stream_cached<uint16_t, 16>(reinterpret_cast<const uint16_t*>(tile) + kIq2xsOffDHw);
        const es::simd<float, 16> dq = es::simd<float, 16>(d_u.template bit_cast_view<hf>()) * 0.25f;
        es::simd<uint32_t, 32> sc = load_stream_cached<uint32_t, 32>(tile + kIq2xsOffScalesDw);

        #pragma nounroll
        for (int half = 0; half < 2; ++half) {
            es::simd<uint32_t, 128> qs = load_stream_cached<uint32_t, 128>(tile + kIq2xsOffQsDw + half * 128u);
            const es::simd<uint32_t, 16> sc_h = sc.template select<16, 1>(half * 16);

            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int ib = half * 4 + j;
                const es::simd<uint32_t, 16> sc_ib = (sc_h >> static_cast<uint32_t>(8 * j)) & 0xFFu;
                es::simd<hf, 128> a0, a1;
                load_a(b * 8 + ib, a0, a1);

                es::simd<hf, 256> bw;
                {
                    const es::simd<uint32_t, 16> qs0 = qs.template select<16, 1>(j * 32 + 0);
                    const es::simd<uint32_t, 16> q0 = qs0 & 0xFFFFu;
                    const es::simd<uint32_t, 16> q1 = qs0 >> 16u;
                    unpack_iq2_vnni_16(q0 & 511u, parity7_to_8(q0 >> 9u),
                                       q1 & 511u, parity7_to_8(q1 >> 9u), bw);
                    es::simd<float, 128> s0 = xmx::dpas<8, 8, float>(es::simd<float, 128>(0.0f), bw, a0);
                    scale_acc_8(acc, s0, dq * (0.5f + es::simd<float, 16>(sc_ib & 0x0Fu)));
                }
                {
                    const es::simd<uint32_t, 16> qs1 = qs.template select<16, 1>(j * 32 + 16);
                    const es::simd<uint32_t, 16> q0 = qs1 & 0xFFFFu;
                    const es::simd<uint32_t, 16> q1 = qs1 >> 16u;
                    unpack_iq2_vnni_16(q0 & 511u, parity7_to_8(q0 >> 9u),
                                       q1 & 511u, parity7_to_8(q1 >> 9u), bw);
                    es::simd<float, 128> s1 = xmx::dpas<8, 8, float>(es::simd<float, 128>(0.0f), bw, a1);
                    scale_acc_8(acc, s1, dq * (0.5f + es::simd<float, 16>(sc_ib >> 4u)));
                }
            }
        }
    } else if constexpr (WType == GGML_IQ2_XXS) {
        es::simd<uint16_t, 16> d_u = load_stream_cached<uint16_t, 16>(reinterpret_cast<const uint16_t*>(tile) + kIq2xxsOffDHw);
        const es::simd<float, 16> dq = es::simd<float, 16>(d_u.template bit_cast_view<hf>()) * 0.25f;

        #pragma nounroll
        for (int half = 0; half < 2; ++half) {
            es::simd<uint32_t, 64> qv = load_stream_cached<uint32_t, 64>(tile + kIq2xxsOffQvDw + half * 64u);
            es::simd<uint32_t, 64> sv = load_stream_cached<uint32_t, 64>(tile + kIq2xxsOffSvDw + half * 64u);

            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int ib = half * 4 + j;
                const es::simd<uint32_t, 16> qv_ib = qv.template select<16, 1>(j * 16);
                const es::simd<uint32_t, 16> sv_ib = sv.template select<16, 1>(j * 16);
                const es::simd<float, 16> db = dq * (0.5f + es::simd<float, 16>(sv_ib >> 28u));

                es::simd<hf, 128> a0, a1;
                load_a(b * 8 + ib, a0, a1);

                es::simd<hf, 256> bw;
                unpack_iq2_vnni_16(qv_ib & 0xFFu,         parity7_to_8(sv_ib & 127u),
                                   (qv_ib >> 8u) & 0xFFu, parity7_to_8((sv_ib >> 7u) & 127u), bw);
                es::simd<float, 128> sub_acc = xmx::dpas<8, 8, float>(es::simd<float, 128>(0.0f), bw, a0);
                unpack_iq2_vnni_16((qv_ib >> 16u) & 0xFFu, parity7_to_8((sv_ib >> 14u) & 127u),
                                   qv_ib >> 24u,           parity7_to_8((sv_ib >> 21u) & 127u), bw);
                sub_acc = xmx::dpas<8, 8, float>(sub_acc, bw, a1);
                scale_acc_8(acc, sub_acc, db);
            }
        }
    } else if constexpr (WType == GGML_IQ1_S) {
        es::simd<uint16_t, 16> dbits = load_stream_cached<uint16_t, 16>(
            reinterpret_cast<const uint16_t*>(tile) + kIq1sOffDHw);
        const es::simd<float, 16> d = es::simd<float, 16>(dbits.template bit_cast_view<hf>());
        #pragma nounroll
        for (int pair = 0; pair < 4; ++pair) {
            const es::simd<uint32_t, 16> qh_pair =
                load_stream_cached<uint32_t, 16>(tile + kIq1sOffQhDw + pair * 16);
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int ib = 2 * pair + j;
                const es::simd<uint32_t, 16> qh = (qh_pair >> (16 * j)) & 0xffffu;
                const es::simd<uint32_t, 16> qs =
                    load_stream_cached<uint32_t, 16>(tile + kIq1sOffQsDw + ib * 16);
                const es::simd<float, 16> db = d * es::simd<float, 16>(1u + 2u * ((qh >> 12u) & 7u));
                // IQ1_S shares a single signed delta across all four grid entries.
                const es::simd<uint32_t, 16> delta_signs = (qh >> 15u) * 0x88u;
                es::simd<hf, 128> a0, a1;
                load_a(b * 8 + ib, a0, a1);
                es::simd<hf, 256> bw;
                unpack_iq1_vnni_16(
                    (qs & 0xffu)         | ((qh & 7u) << 8u),
                    ((qs >> 8u) & 0xffu) | (((qh >> 3u) & 7u) << 8u), delta_signs, bw);
                es::simd<float, 128> sub_acc = xmx::dpas<8, 8, float>(es::simd<float, 128>(0.0f), bw, a0);
                unpack_iq1_vnni_16(
                    ((qs >> 16u) & 0xffu) | (((qh >> 6u) & 7u) << 8u),
                    (qs >> 24u)           | (((qh >> 9u) & 7u) << 8u), delta_signs, bw);
                sub_acc = xmx::dpas<8, 8, float>(sub_acc, bw, a1);
                scale_acc_8(acc, sub_acc, db);
            }
        }
    } else {
        static_assert(WType == GGML_IQ1_M);
        es::simd<uint32_t, 32> sc = load_stream_cached<uint32_t, 32>(tile + kIq1mOffScalesDw);
        const es::simd<uint32_t, 16> sc_lo = sc.template select<16, 1>(0);
        const es::simd<uint32_t, 16> sc_hi = sc.template select<16, 1>(16);
        es::simd<uint16_t, 16> dbits =
            ((sc_lo >> 12u) & 0x000Fu) | ((sc_lo >> 24u) & 0x00F0u) |
            ((sc_hi >>  4u) & 0x0F00u) | ((sc_hi >> 16u) & 0xF000u);
        const es::simd<float, 16> dv = es::simd<float, 16>(dbits.template bit_cast_view<hf>());

        #pragma nounroll
        for (int half = 0; half < 2; ++half) {
            es::simd<uint32_t, 64> qs = load_stream_cached<uint32_t, 64>(tile + kIq1mOffQsDw + half * 64u);
            es::simd<uint32_t, 32> qh = load_stream_cached<uint32_t, 32>(tile + kIq1mOffQhDw + half * 32u);
            const es::simd<uint32_t, 16> sc_h = (half == 0) ? sc_lo : sc_hi;

            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int ib = half * 4 + j;
                const es::simd<uint32_t, 16> qs_ib = qs.template select<16, 1>(j * 16);
                const es::simd<uint32_t, 16> qh_dw = qh.template select<16, 1>((j >> 1) * 16);
                const es::simd<uint32_t, 16> qh_ib = (j & 1) ? (qh_dw >> 16u) : (qh_dw & 0xFFFFu);
                const uint32_t sc_sh = static_cast<uint32_t>((j >> 1) * 16 + (j & 1) * 6);

                es::simd<hf, 128> a0, a1;
                load_a(b * 8 + ib, a0, a1);

                es::simd<hf, 256> bw;
                {
                    const es::simd<uint32_t, 16> qh0 = qh_ib & 0xFFu;
                    const es::simd<float, 16> db0 = dv * es::simd<float, 16>(1u + 2u * ((sc_h >> sc_sh) & 7u));
                    unpack_iq1_vnni_16(
                        (qs_ib & 0xFFu)         | ((qh0 & 0x07u) << 8u),
                        ((qs_ib >> 8u) & 0xFFu) | (((qh0 >> 4u) & 0x07u) << 8u),
                        qh0, bw);
                    es::simd<float, 128> s0 = xmx::dpas<8, 8, float>(es::simd<float, 128>(0.0f), bw, a0);
                    scale_acc_8(acc, s0, db0);
                }
                {
                    const es::simd<uint32_t, 16> qh1 = (qh_ib >> 8u) & 0xFFu;
                    const es::simd<float, 16> db1 = dv * es::simd<float, 16>(1u + 2u * ((sc_h >> (sc_sh + 3u)) & 7u));
                    unpack_iq1_vnni_16(
                        ((qs_ib >> 16u) & 0xFFu) | ((qh1 & 0x07u) << 8u),
                        (qs_ib >> 24u)           | (((qh1 >> 4u) & 0x07u) << 8u),
                        qh1, bw);
                    es::simd<float, 128> s1 = xmx::dpas<8, 8, float>(es::simd<float, 128>(0.0f), bw, a1);
                    scale_acc_8(acc, s1, db1);
                }
            }
        }
    }
}

// -----------------------------------------------------------------------------
// Unified U-first Gate + Up + SwiGLU Kernel for IQ2_S / IQ2_XS / IQ2_XXS / IQ1_M / IQ1_S
// -----------------------------------------------------------------------------
template <uint32_t WType>
struct EsimdMoeGateUpIq12DpasKernel {
    static_assert(is_iq12_dpas_type(WType));
    static constexpr int WG_N = 8;
    static constexpr int LUT_DW = lut_dw_for<WType>();
    static constexpr size_t TILE_DW = tile_dw<WType>();
    static constexpr uint32_t SLM_GRID_BYTES = static_cast<uint32_t>(LUT_DW) * 4u;

    const uint32_t* W_gate;
    const uint32_t* W_up;       // nullable -> fused Gate+Up in W_gate
    const hf* P_x;              // [K/16, 8, 16]
    const uint32_t* grid_lut;
    const int32_t* d_n_unique;
    const int32_t* d_u_exp;
    const int32_t* d_u_cnt;
    const int32_t* d_u_tok;
    const int32_t* d_u_slot;
    hf* act_hf;                 // [64 * FF]
    size_t exp_dw_g, exp_dw_u;
    int FF, K;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>
        };
    }

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<SLM_GRID_BYTES>();
        const size_t u_blk = it.get_group(0);
        if (u_blk >= static_cast<size_t>(d_n_unique[0])) return;

        const int wg_n_grp = static_cast<int>(it.get_group(1));
        const int loc_flat = static_cast<int>(it.get_local_id(1));

        load_lut_slm<LUT_DW, WG_N>(grid_lut, loc_flat);
        es::barrier();

        const int wg_n = wg_n_grp * WG_N + loc_flat;
        const int n0   = wg_n * 16;
        if (n0 >= FF) return;

        const int le   = d_u_exp[u_blk];
        const int nb   = K / 256;

        const uint32_t* wg_tile_base = W_gate + static_cast<size_t>(le) * exp_dw_g + static_cast<size_t>(wg_n) * nb * TILE_DW;
        const uint32_t* wu_tile_base = W_up
            ? (W_up   + static_cast<size_t>(le) * exp_dw_u + static_cast<size_t>(wg_n) * nb * TILE_DW)
            : (W_gate + static_cast<size_t>(le) * exp_dw_g + (static_cast<size_t>(FF / 16) + wg_n) * nb * TILE_DW);

        es::simd<float, 128> acc_g = 0.0f;
        es::simd<float, 128> acc_u = 0.0f;

        for (int b = 0; b < nb; ++b) {
            const uint32_t* tg = wg_tile_base + static_cast<size_t>(b) * TILE_DW;
            const uint32_t* tu = wu_tile_base + static_cast<size_t>(b) * TILE_DW;
            auto load_a = [&](int blk32, es::simd<hf, 128>& a0, es::simd<hf, 128>& a1) SYCL_ESIMD_FUNCTION {
                a0 = es::block_load<hf, 128>(P_x + (static_cast<size_t>(blk32) * 2) * 128u);
                a1 = es::block_load<hf, 128>(P_x + (static_cast<size_t>(blk32) * 2 + 1) * 128u);
            };
            eval_iq12_tile<WType>(tg, b, load_a, acc_g);
            eval_iq12_tile<WType>(tu, b, load_a, acc_u);
        }

        const int cnt = d_u_cnt[u_blk];
        for (int c = 0; c < cnt; ++c) {
            const int m = d_u_tok[u_blk * 8 + c], slot = d_u_slot[u_blk * 8 + c];
            const es::simd<float, 16> sg = acc_g.template select<16, 1>(m * 16);
            const es::simd<float, 16> su = acc_u.template select<16, 1>(m * 16);
            const es::simd<float, 16> sw = (sg / (1.0f + es::exp(-sg))) * su;
            es::block_store<hf, 16>(act_hf + static_cast<size_t>(slot) * FF + n0,
                                    es::simd<hf, 16>(es::min(es::max(sw, -65504.0f), 65504.0f)));
        }
    }
};

// -----------------------------------------------------------------------------
// Unified Down Projection Kernel for IQ2_S / IQ2_XS / IQ2_XXS / IQ1_M / IQ1_S
// -----------------------------------------------------------------------------
template <uint32_t WType, bool ACT_IS_FP32 = false>
struct EsimdMoeDownIq12DpasKernel {
    static_assert(is_iq12_dpas_type(WType));
    static constexpr int WG_N = 8;
    static constexpr int LUT_DW = lut_dw_for<WType>();
    static constexpr size_t TILE_DW = tile_dw<WType>();
    static constexpr uint32_t SLM_GRID_BYTES = static_cast<uint32_t>(LUT_DW) * 4u;

    const uint32_t* W_down;
    const void* act_ptr;        // hf* or float* depending on ACT_IS_FP32
    const uint32_t* grid_lut;
    const int32_t* d_n_unique;
    const int32_t* d_u_exp;
    const int32_t* d_u_cnt;
    const int32_t* d_u_slot;
    float* down_slot;
    size_t exp_dw;
    int E, FF;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>
        };
    }

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<SLM_GRID_BYTES>();
        const size_t u_blk = it.get_group(0);
        if (u_blk >= static_cast<size_t>(d_n_unique[0])) return;

        const int loc_flat = static_cast<int>(it.get_local_id(1));

        load_lut_slm<LUT_DW, WG_N>(grid_lut, loc_flat);
        es::barrier();

        const int wg_n = static_cast<int>(it.get_group(1)) * WG_N + loc_flat;
        const int n0 = wg_n * 16;
        if (n0 >= E) return;

        const int le   = d_u_exp[u_blk];
        const int cnt  = d_u_cnt[u_blk];

        int slots[8];
        #pragma unroll
        for (int c = 0; c < 8; ++c) slots[c] = (c < cnt) ? d_u_slot[u_blk * 8 + c] : 0;

        const int nb = FF / 256;
        const uint32_t* w_exp = W_down + static_cast<size_t>(le) * exp_dw;

        es::simd<float, 128> acc = 0.0f;

        #pragma nounroll
        for (int b = 0; b < nb; ++b) {
            const uint32_t* tile = w_exp + (static_cast<size_t>(wg_n) * nb + b) * TILE_DW;
            auto load_a = [&](int blk32, es::simd<hf, 128>& a0, es::simd<hf, 128>& a1) SYCL_ESIMD_FUNCTION {
                const int k0 = blk32 * 32;
                a0 = hf(0.0f);
                a1 = hf(0.0f);
                for (int c = 0; c < cnt; ++c) {
                    es::simd<hf, 32> xc;
                    if constexpr (ACT_IS_FP32) {
                        const float* ap = static_cast<const float*>(act_ptr) + static_cast<size_t>(slots[c]) * FF + k0;
                        es::simd<float, 32> xf = es::block_load<float, 32>(ap);
                        xc = es::simd<hf, 32>(es::min(es::max(xf, -65504.0f), 65504.0f));
                    } else {
                        const hf* ap = static_cast<const hf*>(act_ptr) + static_cast<size_t>(slots[c]) * FF + k0;
                        xc = es::block_load<hf, 32>(ap);
                    }
                    a0.template select<16, 1>(c * 16) = xc.template select<16, 1>(0);
                    a1.template select<16, 1>(c * 16) = xc.template select<16, 1>(16);
                }
            };
            eval_iq12_tile<WType>(tile, b, load_a, acc);
        }

        for (int c = 0; c < cnt; ++c) {
            es::block_store<float, 16>(
                down_slot + static_cast<size_t>(slots[c]) * E + n0,
                acc.template select<16, 1>(c * 16));
        }
    }
};

inline bool can_launch_iq12_moe_gateup_dpas_m8(
    const sycl::queue& q, uint32_t gu_wtype,
    int M, int top_k, int E, int FF_exp, int K, int exp_lo, int exp_hi,
    const void* W_gate, const float* X, const void* out
) {
    return q.is_in_order() && M >= 1 && M <= 8 && top_k >= 1 && top_k <= 8 &&
           exp_lo >= 0 && exp_hi > exp_lo && exp_hi - exp_lo <= 512 &&
           (FF_exp == 256 || FF_exp == 512) && E == 2048 && K == E && is_iq12_dpas_type(gu_wtype) &&
           aligned16(W_gate) && aligned16(X) && aligned16(out);
}

inline bool can_launch_iq12_moe_down_dpas_m8(
    const sycl::queue& q, uint32_t dn_wtype,
    int M, int top_k, int E, int FF_exp, int exp_lo, int exp_hi,
    const void* W_down, const void* act, const float* out
) {
    return q.is_in_order() && M >= 1 && M <= 8 && top_k >= 1 && top_k <= 8 &&
           exp_lo >= 0 && exp_hi > exp_lo && exp_hi - exp_lo <= 512 &&
           (FF_exp == 256 || FF_exp == 512) && E == 2048 &&
           is_iq12_dpas_type(dn_wtype) && aligned16(W_down) && aligned16(act) && aligned16(out);
}

template <uint32_t WT>
inline const uint32_t* select_lut(const MoeIq12ScratchM8& ws) {
    if constexpr (WT == GGML_IQ2_S)        return ws.d_iq2s_hf;
    else if constexpr (WT == GGML_IQ2_XS)  return ws.d_iq2xs_hf;
    else if constexpr (WT == GGML_IQ2_XXS) return ws.d_iq2xxs_hf;
    else return ws.d_iq1m_hf;
}

// IQ12 and IQ3 GateUp share the same argument order and slot-major FP16 output.
template <typename Kernel>
inline sycl::event submit_gate_up(sycl::queue& q, const void* gate, const void* up,
                                  const kquant_moe_dpas::MoeDpasScratchM8& ws,
                                  const uint32_t* grid, size_t block_size, size_t max_u, int FF, int K) {
    const size_t up_dw = size_t(K / 256) * block_size * FF / sizeof(uint32_t);
    const size_t groups = (size_t(FF / 16) + Kernel::WG_N - 1) / Kernel::WG_N;
    auto ev = q.parallel_for(
        sycl::nd_range<2>({max_u, groups * Kernel::WG_N}, {1, Kernel::WG_N}),
        Kernel{static_cast<const uint32_t*>(gate), static_cast<const uint32_t*>(up),
               ws.d_px, grid, ws.d_n_unique, ws.d_u_exp, ws.d_u_cnt, ws.d_u_tok, ws.d_u_slot,
               ws.d_act_hf, up ? up_dw : 2 * up_dw, up_dw, FF, K});
    return ::b70::prof_emit(ev);
}

template <bool PREFETCH = false, bool IQ1M_COMPACT = false>
inline sycl::event launch_iq12_gate_up_dpas_m8(
    sycl::queue& q, uint32_t gu_wtype, const void* W_gate, const void* W_up,
    const MoeIq12ScratchM8& ws, size_t max_u, int FF_exp, int K
) {
    static_assert(!PREFETCH && !IQ1M_COMPACT);
    auto launch = [&]<uint32_t WT>() {
        return submit_gate_up<EsimdMoeGateUpIq12DpasKernel<WT>>(
            q, W_gate, W_up, ws, select_lut<WT>(ws), block_bytes(WT), max_u, FF_exp, K);
    };
    if (gu_wtype == GGML_IQ2_S)        return launch.template operator()<GGML_IQ2_S>();
    if (gu_wtype == GGML_IQ2_XS)       return launch.template operator()<GGML_IQ2_XS>();
    if (gu_wtype == GGML_IQ2_XXS)      return launch.template operator()<GGML_IQ2_XXS>();
    if (gu_wtype == GGML_IQ1_S)        return launch.template operator()<GGML_IQ1_S>();
    return launch.template operator()<GGML_IQ1_M>();
}

template <bool ACT_IS_FP32 = false, bool PREFETCH = false, bool IQ1M_COMPACT = false>
inline sycl::event launch_iq12_down_dpas_m8(
    sycl::queue& q, uint32_t dn_wtype, const void* W_down, const void* act,
    const MoeIq12ScratchM8& ws, size_t max_u, int E, int FF_exp
) {
    static_assert(!PREFETCH && !IQ1M_COMPACT);
    const size_t exp_dw = size_t(FF_exp / 256) * block_bytes(dn_wtype) * E / sizeof(uint32_t);
    const size_t n_groups = (size_t(E / 16) + 7u) / 8u;
    auto launch = [&]<uint32_t WT>() {
        using Kernel = EsimdMoeDownIq12DpasKernel<WT, ACT_IS_FP32>;
        auto ev = q.parallel_for(
            sycl::nd_range<2>({max_u, n_groups * Kernel::WG_N}, {1, Kernel::WG_N}),
            Kernel{static_cast<const uint32_t*>(W_down), act, select_lut<WT>(ws),
                   ws.d_n_unique, ws.d_u_exp, ws.d_u_cnt, ws.d_u_slot,
                   ws.d_down_slot, exp_dw, E, FF_exp});
        return ::b70::prof_emit(ev);
    };
    if (dn_wtype == GGML_IQ2_S)        return launch.template operator()<GGML_IQ2_S>();
    if (dn_wtype == GGML_IQ2_XS)       return launch.template operator()<GGML_IQ2_XS>();
    if (dn_wtype == GGML_IQ2_XXS)      return launch.template operator()<GGML_IQ2_XXS>();
    if (dn_wtype == GGML_IQ1_S)        return launch.template operator()<GGML_IQ1_S>();
    return launch.template operator()<GGML_IQ1_M>();
}

// Both scratch views alias the same PackX, route, FP16 activation and down-slot buffers.
// With raw GateUp, dedup alone runs (K=0), and Down reads the existing FP32 slot rows.
inline DpasEvents launch_iquant_moe_ffn_dpas_m8(
    sycl::queue& q, uint32_t gu_type, uint32_t dn_type, const void* gate, const void* up,
    const void* down, const float* X, const float* raw_act, const int32_t* ids,
    const float* wts, float* out, const iq3_moe_dpas::MoeIq3ScratchM8& ws3,
    const MoeIq12ScratchM8& ws12, int M, int top_k, int E, int FF, int exp_lo, int exp_hi
) {
    const size_t max_u = size_t(M) * top_k;
    auto pack = ::b70::prof_emit(launch_fused_dedup_packx_m8(
        q, ids, raw_act ? nullptr : X, M, top_k, raw_act ? 0 : E, exp_lo, exp_hi, ws12));
    sycl::event gu;
    if (!raw_act) {
        if (is_iq12_dpas_type(gu_type)) {
            gu = launch_iq12_gate_up_dpas_m8<false, false>(q, gu_type, gate, up, ws12, max_u, FF, E);
        } else {
            auto launch = [&]<uint32_t WT>() {
                return submit_gate_up<iq3_moe_dpas::EsimdMoeGateUpIq3DpasKernel<WT>>(
                    q, gate, up, ws3, WT == GGML_IQ3_S ? ws3.d_iq3s_hf : ws3.d_iq3xxs_hf,
                    iq3_moe_dpas::block_bytes(WT), max_u, FF, E);
            };
            gu = gu_type == GGML_IQ3_S ? launch.template operator()<GGML_IQ3_S>()
                                      : launch.template operator()<GGML_IQ3_XXS>();
        }
    }
    auto down_for = [&]<bool ACT_IS_FP32>(const void* act) {
        if (is_iq12_dpas_type(dn_type)) {
            return launch_iq12_down_dpas_m8<ACT_IS_FP32, false, false>(
                q, dn_type, down, act, ws12, max_u, E, FF);
        }
        return ::b70::prof_emit(iq3_moe_dpas::launch_down<ACT_IS_FP32>(
            q, dn_type, down, act, ws3, max_u, E, FF));
    };
    auto dn = raw_act ? down_for.template operator()<true>(raw_act)
                      : down_for.template operator()<false>(ws12.d_act_hf);
    auto reduce = ::b70::prof_emit(launch_moe_slot_reduce(
        q, ws12.d_down_slot, ids, wts, out, M, top_k, E, false, exp_lo, exp_hi));
    return {pack, gu, dn, reduce};
}

} // namespace b70::iq12_moe_dpas
