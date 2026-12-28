#pragma once
// Carbon Pro's Wave-15J grouped IQ3 MoE kernels for Qwen4 Balanced/Speed.
// Prototype SHA256 2ecf4ef26dbcc4bd196fb62324dbc8b3883cba59b58e9856324a3724daae86b5.
// Each weight band is permuted in place. One in-order queue shares the K-quant
// workspace between layers and between eight-row slices of a wider prefill.
#include "kernels/registry/xetile16_v0.hpp"
#include "xe2_iquant_gguf.hpp"
#include "xe2_kquant_moe_dpas_m8.hpp"

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>

namespace b70::iq3_moe_dpas {

namespace es  = sycl::ext::intel::esimd;
namespace esx = sycl::ext::intel::experimental::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
using hf = sycl::half;
// 16x256 tile descriptors and halfword map (@status: stable, Pilot #2).
namespace xt16 = b70::kernels::registry::xetile16_v0;

static_assert(GGML_IQ3_S == xt16::kGgmlIq3S && GGML_IQ3_XXS == xt16::kGgmlIq3Xxs);
static_assert(xt16::block_bytes_per_256(GGML_IQ3_S) == 110 && xt16::block_bytes_per_256(GGML_IQ3_XXS) == 98);

struct MoeIq3ScratchM8 : kquant_moe_dpas::MoeDpasScratchM8 {
    const uint32_t* d_iq3s_hf;
    const uint32_t* d_iq3xxs_hf;
};
using kquant_moe_dpas::DpasEvents;
using kquant_moe_dpas::EsimdMoeSlotReduceKernel;
using kquant_moe_dpas::launch_fused_dedup_packx_m8;
using kquant_moe_dpas::launch_moe_slot_reduce;

inline constexpr size_t block_bytes(uint32_t wtype) {
    return wtype == GGML_IQ3_S || wtype == GGML_IQ3_XXS ? xt16::block_bytes_per_256(wtype) : 0u;
}

inline constexpr size_t xmx_tile_bytes(uint32_t wtype) {
    return 16u * block_bytes(wtype); // 1760 B (IQ3_S) or 1568 B (IQ3_XXS)
}

// -----------------------------------------------------------------------------
// In-place 16-row tile layout permutations (100% bijective halfword maps)
//
// IQ3_S [16 rows x 256 K] tile = 1760 B = 440 uint32_t = 880 uint16_t:
//   [  0..255] dw (1024 B): qs[64] interleaved by (ib=0..7, step=0..1, row=0..15)
//   [256..383] dw ( 512 B): signs[32] interleaved by (ib=0..7, row=0..15)
//   [384..415] dw ( 128 B): qh[8] interleaved by (half=0..1, row=0..15)
//   [416..431] dw (  64 B): scales[4] interleaved by (row=0..15)
//   [432..439] dw (  32 B): d (uint16_t) for row=0..15
//
// IQ3_XXS [16 rows x 256 K] tile = 1568 B = 392 uint32_t = 784 uint16_t:
//   [  0..255] dw (1024 B): qs[64] interleaved by (ib=0..7, step=0..1, row=0..15)
//   [256..383] dw ( 512 B): sv[8] (scales+signs) interleaved by (ib=0..7, row=0..15)
//   [384..391] dw (  32 B): d (uint16_t) for row=0..15
// -----------------------------------------------------------------------------
inline constexpr size_t kIq3sOffQsDw     = 0u;
inline constexpr size_t kIq3sOffSignsDw  = 256u;
inline constexpr size_t kIq3sOffQhDw     = 384u;
inline constexpr size_t kIq3sOffScalesDw = 416u;
inline constexpr size_t kIq3sOffDHw      = 864u;
inline constexpr size_t kIq3sTileDw      = 440u;

inline constexpr size_t kIq3xxsOffQsDw   = 0u;
inline constexpr size_t kIq3xxsOffSvDw   = 256u;
inline constexpr size_t kIq3xxsOffDHw    = 768u;
inline constexpr size_t kIq3xxsTileDw    = 392u;

static_assert(xt16::tile_dw(GGML_IQ3_S) == kIq3sTileDw && xt16::tile_dw(GGML_IQ3_XXS) == kIq3xxsTileDw);

template <uint32_t WType>
constexpr size_t raw_halfword_for_xmx(size_t packed_hw, size_t nb) {
    constexpr size_t kBlockHw = block_bytes(WType) / sizeof(uint16_t);
    constexpr size_t kTileHw  = 16u * kBlockHw;
    const size_t b = packed_hw / kTileHw;
    const size_t t = packed_hw % kTileHw;
    size_t row = 0;
    size_t field = 0;
    if constexpr (WType == GGML_IQ3_S) {
        if (t < 512u) {
            const size_t sub_word = t / 32u, rem = t % 32u;
            row = rem / 2u;
            field = 1u + sub_word * 2u + (rem & 1u);
        } else if (t < 768u) {
            const size_t u = t - 512u, ib = u / 32u, rem = u % 32u;
            row = rem / 2u;
            field = 37u + ib * 2u + (rem & 1u);
        } else if (t < 832u) {
            const size_t u = t - 768u, dw = u / 32u, rem = u % 32u;
            row = rem / 2u;
            field = 33u + dw * 2u + (rem & 1u);
        } else if (t < 864u) {
            const size_t u = t - 832u;
            row = u / 2u;
            field = 53u + (u & 1u);
        } else {
            row = t - 864u;
            field = 0u;
        }
    } else {
        static_assert(WType == GGML_IQ3_XXS);
        if (t < 512u) {
            const size_t sub_word = t / 32u, rem = t % 32u;
            row = rem / 2u;
            field = 1u + sub_word * 2u + (rem & 1u);
        } else if (t < 768u) {
            const size_t u = t - 512u, ib = u / 32u, rem = u % 32u;
            row = rem / 2u;
            field = 33u + ib * 2u + (rem & 1u);
        } else {
            row = t - 768u;
            field = 0u;
        }
    }
    return (row * nb + b) * kBlockHw + field;
}

// The arithmetic above mirrors xt16::raw_pos instead of calling it: raw_pos splits the tile into other segments, and
// calling it changes the ISA of every Convert*BandKernel. This proves the two maps equal across legal nb values
// (1..9 covering K=256..2304), so a change on either side (or a hardcoded nb) fails to compile.
template <uint32_t WType, auto Map>
consteval bool matches_xetile16_v0() {
    constexpr size_t kBlockHw = xt16::block_hw(WType);
    constexpr size_t kTileHw  = static_cast<size_t>(xt16::kTileRows) * kBlockHw;
    if (kTileHw == 0) return false;
    for (size_t nb = 1; nb <= 3; ++nb) {
        for (size_t i = 0; i < nb * kTileHw; ++i) {
            const auto p = xt16::raw_pos(WType, i % kTileHw);
            if (!xt16::valid_raw_pos(p) || Map(i, nb) != (p.row * nb + i / kTileHw) * kBlockHw + p.field) return false;
        }
    }
    constexpr size_t kMaxNb = 9;
    for (size_t i : {size_t{0}, kTileHw - 1, kTileHw, 4 * kTileHw + kBlockHw, (kMaxNb - 1) * kTileHw + kTileHw - 1}) {
        const auto p = xt16::raw_pos(WType, i % kTileHw);
        if (!xt16::valid_raw_pos(p) || Map(i, kMaxNb) != (p.row * kMaxNb + i / kTileHw) * kBlockHw + p.field) return false;
    }
    return true;
}
static_assert(matches_xetile16_v0<GGML_IQ3_S, raw_halfword_for_xmx<GGML_IQ3_S>>());
static_assert(matches_xetile16_v0<GGML_IQ3_XXS, raw_halfword_for_xmx<GGML_IQ3_XXS>>());

template <uint32_t WType, bool Inverse>
struct ConvertIq3BandKernel {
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
inline bool convert_iq3_gpu_inplace(sycl::queue& q, uint32_t type, uint8_t* weights,
                                    int n_experts, int N, int K) {
    if (!q.is_in_order() || !weights || (reinterpret_cast<uintptr_t>(weights) & 1u) != 0 ||
        !block_bytes(type) || n_experts <= 0 || n_experts > 512 || N <= 0 || (N % 16) != 0 ||
        K <= 0 || K > 2048 || (K % 256) != 0)
        return false;
    const size_t nb = static_cast<size_t>(K) / 256u;
    const size_t band_hw = nb * (xmx_tile_bytes(type) / sizeof(uint16_t));
    const size_t groups = static_cast<size_t>(n_experts) * static_cast<size_t>(N / 16);
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint16_t, 1> tmp(band_hw, h);
        constexpr size_t wg = 128;
        if (type == GGML_IQ3_S) {
            h.parallel_for(sycl::nd_range<1>(groups * wg, wg),
                           ConvertIq3BandKernel<GGML_IQ3_S, Inverse>{reinterpret_cast<uint16_t*>(weights), nb, band_hw, tmp});
        } else {
            h.parallel_for(sycl::nd_range<1>(groups * wg, wg),
                           ConvertIq3BandKernel<GGML_IQ3_XXS, Inverse>{reinterpret_cast<uint16_t*>(weights), nb, band_hw, tmp});
        }
    });
    q.wait_and_throw();
    return true;
}

inline bool repack_iq3_to_xmx_gpu_inplace(sycl::queue& q, uint32_t type, uint8_t* weights,
                                          int n_experts, int N, int K) {
    return convert_iq3_gpu_inplace<false>(q, type, weights, n_experts, N, K);
}

inline bool unrepack_iq3_from_xmx_gpu_inplace(sycl::queue& q, uint32_t type, uint8_t* weights,
                                              int n_experts, int N, int K) {
    return convert_iq3_gpu_inplace<true>(q, type, weights, n_experts, N, K);
}

// -----------------------------------------------------------------------------
// Compile the canonical grid magnitudes into FP16 pairs on the host. The
// graph uploads them into its shared scratch only while using the IQ3 path.
template <size_t N>
consteval auto make_grid_pairs(const uint32_t (&grid)[N]) {
    std::array<uint32_t, 2 * N> pairs{};
    for (size_t i = 0; i < N; ++i) {
        for (size_t j = 0; j < 4; ++j) {
            const auto mag = static_cast<_Float16>((grid[i] >> (8 * j)) & 255u);
            const auto bits = std::bit_cast<uint16_t>(mag);
            pairs[2 * i + j / 2] |= static_cast<uint32_t>(bits) << (16 * (j % 2));
        }
    }
    return pairs;
}

alignas(64) inline constexpr auto iq3s_hf = make_grid_pairs(iquant_detail::iq3s_grid);
alignas(64) inline constexpr auto iq3xxs_hf = make_grid_pairs(iquant_detail::iq3xxs_grid);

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

template <int LUT_DW, int WG_THREADS>
ESIMD_INLINE void load_lut_slm(const uint32_t* d_lut, int tid) SYCL_ESIMD_FUNCTION {
    static_assert(LUT_DW % WG_THREADS == 0);
    constexpr int kPer = LUT_DW / WG_THREADS;
    for (int off = 0; off < kPer; off += 64) {
        const int idx = tid * kPer + off;
        constexpr int kC = (kPer >= 64) ? 64 : kPer;
        es::simd<uint32_t, kC> v = es::block_load<uint32_t, kC>(d_lut + idx);
        es::slm_block_store<uint32_t, kC>(static_cast<uint32_t>(idx) * 4u, v);
    }
}

ESIMD_INLINE void unpack_iq3s_vnni_16(
    es::simd<uint32_t, 16> qw,
    es::simd<uint32_t, 16> qh_nibble,
    es::simd<uint32_t, 16> sgn16,
    es::simd<hf, 256>& bw
) SYCL_ESIMD_FUNCTION {
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        const es::simd<uint32_t, 16> ix =
            ((qw >> static_cast<uint32_t>(8 * c)) & 0xFFu) |
            (((qh_nibble >> static_cast<uint32_t>(c)) & 1u) << 8u);
        es::simd<uint32_t, 32> g = es::slm_gather<uint32_t, 32, 2>(ix << 3u);
        const es::simd<uint32_t, 16> nib = (sgn16 >> static_cast<uint32_t>(4 * c)) & 0x0Fu;
        const es::simd<uint32_t, 16> m0 = ((nib & 1u) << 15u) | ((nib & 2u) << 30u);
        const es::simd<uint32_t, 16> m1 = ((nib & 4u) << 13u) | ((nib & 8u) << 28u);
        es::simd<uint32_t, 16> p0 = g.template select<16, 1>(0)  ^ m0;
        es::simd<uint32_t, 16> p1 = g.template select<16, 1>(16) ^ m1;
        bw.template select<32, 1>((2 * c + 0) * 32) = p0.template bit_cast_view<hf>();
        bw.template select<32, 1>((2 * c + 1) * 32) = p1.template bit_cast_view<hf>();
    }
}

ESIMD_INLINE es::simd<uint32_t, 16> parity7_to_8(es::simd<uint32_t, 16> s7) SYCL_ESIMD_FUNCTION {
    es::simd<uint32_t, 16> p = s7 ^ (s7 >> 4u);
    p ^= (p >> 2u);
    p ^= (p >> 1u);
    return s7 | ((p & 1u) << 7u);
}

ESIMD_INLINE void unpack_iq3xxs_vnni_16(
    es::simd<uint32_t, 16> qw,
    es::simd<uint32_t, 16> sv,
    int step,
    es::simd<hf, 256>& bw
) SYCL_ESIMD_FUNCTION {
    const es::simd<uint32_t, 16> s8_a = parity7_to_8((sv >> static_cast<uint32_t>(14 * step + 0)) & 127u);
    const es::simd<uint32_t, 16> s8_b = parity7_to_8((sv >> static_cast<uint32_t>(14 * step + 7)) & 127u);
    const es::simd<uint32_t, 16> sgn16 = s8_a | (s8_b << 8u);
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        const es::simd<uint32_t, 16> ix = (qw >> static_cast<uint32_t>(8 * c)) & 0xFFu;
        es::simd<uint32_t, 32> g = es::slm_gather<uint32_t, 32, 2>(ix << 3u);
        const es::simd<uint32_t, 16> nib = (sgn16 >> static_cast<uint32_t>(4 * c)) & 0x0Fu;
        const es::simd<uint32_t, 16> m0 = ((nib & 1u) << 15u) | ((nib & 2u) << 30u);
        const es::simd<uint32_t, 16> m1 = ((nib & 4u) << 13u) | ((nib & 8u) << 28u);
        es::simd<uint32_t, 16> p0 = g.template select<16, 1>(0)  ^ m0;
        es::simd<uint32_t, 16> p1 = g.template select<16, 1>(16) ^ m1;
        bw.template select<32, 1>((2 * c + 0) * 32) = p0.template bit_cast_view<hf>();
        bw.template select<32, 1>((2 * c + 1) * 32) = p1.template bit_cast_view<hf>();
    }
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

// -----------------------------------------------------------------------------
// 2. Unified U-first Gate + Up + SwiGLU Kernel for IQ3_S & IQ3_XXS (M = 1..8)
//    WG_K = 1: ZERO K-reduction SLM, ZERO second barrier, 4 KiB / 2 KiB SLM.
// -----------------------------------------------------------------------------
template <uint32_t WType>
struct EsimdMoeGateUpIq3DpasKernel {
    static_assert(WType == GGML_IQ3_S || WType == GGML_IQ3_XXS);
    static constexpr int WG_N = 8;
    static constexpr bool IS_IQ3S = (WType == GGML_IQ3_S);
    static constexpr int LUT_DW = IS_IQ3S ? 1024 : 512;
    static constexpr size_t TILE_DW = IS_IQ3S ? kIq3sTileDw : kIq3xxsTileDw;
    static constexpr uint32_t SLM_GRID_BYTES = static_cast<uint32_t>(LUT_DW) * 4u;

    const uint32_t* W_gate;
    const uint32_t* W_up;       // nullable -> fused Gate+Up in W_gate
    const hf* P_x;              // [K/16, 8, 16]
    const uint32_t* grid_pairs;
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

        load_lut_slm<LUT_DW, WG_N>(grid_pairs, loc_flat);
        es::barrier();

        const int wg_n = wg_n_grp * WG_N + loc_flat;
        const int le   = d_u_exp[u_blk];
        const int n0   = wg_n * 16;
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

            if constexpr (IS_IQ3S) {
                es::simd<uint32_t, 16> scg = load_stream_cached<uint32_t, 16>(tg + kIq3sOffScalesDw);
                es::simd<uint32_t, 16> scu = load_stream_cached<uint32_t, 16>(tu + kIq3sOffScalesDw);
                es::simd<uint16_t, 16> dg_u = load_stream_cached<uint16_t, 16>(reinterpret_cast<const uint16_t*>(tg) + kIq3sOffDHw);
                es::simd<uint16_t, 16> du_u = load_stream_cached<uint16_t, 16>(reinterpret_cast<const uint16_t*>(tu) + kIq3sOffDHw);
                const es::simd<float, 16> dg = es::simd<float, 16>(dg_u.template bit_cast_view<hf>());
                const es::simd<float, 16> du = es::simd<float, 16>(du_u.template bit_cast_view<hf>());
                es::simd<uint32_t, 32> qhg = load_stream_cached<uint32_t, 32>(tg + kIq3sOffQhDw);
                es::simd<uint32_t, 32> qhu = load_stream_cached<uint32_t, 32>(tu + kIq3sOffQhDw);

                #pragma nounroll
                for (int half = 0; half < 2; ++half) {
                    es::simd<uint32_t, 128> qsg = load_stream_cached<uint32_t, 128>(tg + kIq3sOffQsDw + half * 128u);
                    es::simd<uint32_t, 128> qsu = load_stream_cached<uint32_t, 128>(tu + kIq3sOffQsDw + half * 128u);
                    es::simd<uint32_t, 64>  sgg = load_stream_cached<uint32_t, 64>(tg + kIq3sOffSignsDw + half * 64u);
                    es::simd<uint32_t, 64>  sgu = load_stream_cached<uint32_t, 64>(tu + kIq3sOffSignsDw + half * 64u);
                    es::simd<uint32_t, 16> qhg_h = qhg.template select<16, 1>(half * 16);
                    es::simd<uint32_t, 16> qhu_h = qhu.template select<16, 1>(half * 16);

                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int ib = half * 4 + j;
                        const size_t blk32 = static_cast<size_t>(b) * 8 + ib;
                        const es::simd<hf, 128> a0 = es::block_load<hf, 128>(P_x + (blk32 * 2) * 128u);
                        const es::simd<hf, 128> a1 = es::block_load<hf, 128>(P_x + (blk32 * 2 + 1) * 128u);
                        const uint32_t qh_sh = static_cast<uint32_t>(8 * j);
                        const uint32_t sc_sh = static_cast<uint32_t>(4 * ib);

                        {
                            const es::simd<uint32_t, 16> qh_ib = (qhg_h >> qh_sh) & 0xFFu;
                            const es::simd<uint32_t, 16> sg_ib = sgg.template select<16, 1>(j * 16);
                            const es::simd<uint32_t, 16> sn    = (scg >> sc_sh) & 15u;
                            const es::simd<float, 16> db       = dg * es::simd<float, 16>(1u + 2u * sn);
                            es::simd<hf, 256> bw;
                            unpack_iq3s_vnni_16(qsg.template select<16, 1>(j * 32 + 0),  qh_ib & 0x0Fu,        sg_ib & 0xFFFFu, bw);
                            es::simd<float, 128> sub_acc = xmx::dpas<8, 8, float>(es::simd<float, 128>(0.0f), bw, a0);
                            unpack_iq3s_vnni_16(qsg.template select<16, 1>(j * 32 + 16), (qh_ib >> 4u) & 0x0Fu, sg_ib >> 16u,   bw);
                            sub_acc = xmx::dpas<8, 8, float>(sub_acc, bw, a1);
                            scale_acc_8(acc_g, sub_acc, db);
                        }
                        {
                            const es::simd<uint32_t, 16> qh_ib = (qhu_h >> qh_sh) & 0xFFu;
                            const es::simd<uint32_t, 16> sg_ib = sgu.template select<16, 1>(j * 16);
                            const es::simd<uint32_t, 16> sn    = (scu >> sc_sh) & 15u;
                            const es::simd<float, 16> db       = du * es::simd<float, 16>(1u + 2u * sn);
                            es::simd<hf, 256> bw;
                            unpack_iq3s_vnni_16(qsu.template select<16, 1>(j * 32 + 0),  qh_ib & 0x0Fu,        sg_ib & 0xFFFFu, bw);
                            es::simd<float, 128> sub_acc = xmx::dpas<8, 8, float>(es::simd<float, 128>(0.0f), bw, a0);
                            unpack_iq3s_vnni_16(qsu.template select<16, 1>(j * 32 + 16), (qh_ib >> 4u) & 0x0Fu, sg_ib >> 16u,   bw);
                            sub_acc = xmx::dpas<8, 8, float>(sub_acc, bw, a1);
                            scale_acc_8(acc_u, sub_acc, db);
                        }
                    }
                }
            } else {
                es::simd<uint16_t, 16> dg_u = load_stream_cached<uint16_t, 16>(reinterpret_cast<const uint16_t*>(tg) + kIq3xxsOffDHw);
                es::simd<uint16_t, 16> du_u = load_stream_cached<uint16_t, 16>(reinterpret_cast<const uint16_t*>(tu) + kIq3xxsOffDHw);
                const es::simd<float, 16> dg = es::simd<float, 16>(dg_u.template bit_cast_view<hf>()) * 0.5f;
                const es::simd<float, 16> du = es::simd<float, 16>(du_u.template bit_cast_view<hf>()) * 0.5f;

                #pragma nounroll
                for (int half = 0; half < 2; ++half) {
                    es::simd<uint32_t, 128> qsg = load_stream_cached<uint32_t, 128>(tg + kIq3xxsOffQsDw + half * 128u);
                    es::simd<uint32_t, 128> qsu = load_stream_cached<uint32_t, 128>(tu + kIq3xxsOffQsDw + half * 128u);
                    es::simd<uint32_t, 64>  svg = load_stream_cached<uint32_t, 64>(tg + kIq3xxsOffSvDw + half * 64u);
                    es::simd<uint32_t, 64>  svu = load_stream_cached<uint32_t, 64>(tu + kIq3xxsOffSvDw + half * 64u);

                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int ib = half * 4 + j;
                        const size_t blk32 = static_cast<size_t>(b) * 8 + ib;
                        const es::simd<hf, 128> a0 = es::block_load<hf, 128>(P_x + (blk32 * 2) * 128u);
                        const es::simd<hf, 128> a1 = es::block_load<hf, 128>(P_x + (blk32 * 2 + 1) * 128u);

                        {
                            const es::simd<uint32_t, 16> sv_ib = svg.template select<16, 1>(j * 16);
                            const es::simd<float, 16> db = dg * (0.5f + es::simd<float, 16>(sv_ib >> 28u));
                            es::simd<hf, 256> bw;
                            unpack_iq3xxs_vnni_16(qsg.template select<16, 1>(j * 32 + 0),  sv_ib, 0, bw);
                            es::simd<float, 128> sub_acc = xmx::dpas<8, 8, float>(es::simd<float, 128>(0.0f), bw, a0);
                            unpack_iq3xxs_vnni_16(qsg.template select<16, 1>(j * 32 + 16), sv_ib, 1, bw);
                            sub_acc = xmx::dpas<8, 8, float>(sub_acc, bw, a1);
                            scale_acc_8(acc_g, sub_acc, db);
                        }
                        {
                            const es::simd<uint32_t, 16> sv_ib = svu.template select<16, 1>(j * 16);
                            const es::simd<float, 16> db = du * (0.5f + es::simd<float, 16>(sv_ib >> 28u));
                            es::simd<hf, 256> bw;
                            unpack_iq3xxs_vnni_16(qsu.template select<16, 1>(j * 32 + 0),  sv_ib, 0, bw);
                            es::simd<float, 128> sub_acc = xmx::dpas<8, 8, float>(es::simd<float, 128>(0.0f), bw, a0);
                            unpack_iq3xxs_vnni_16(qsu.template select<16, 1>(j * 32 + 16), sv_ib, 1, bw);
                            sub_acc = xmx::dpas<8, 8, float>(sub_acc, bw, a1);
                            scale_acc_8(acc_u, sub_acc, db);
                        }
                    }
                }
            }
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
// 3. Unified Down Projection Kernel for IQ3_S & IQ3_XXS (M = 1..8)
//    Supports ACT_IS_FP32=false (hf* from DPAS GateUp) and ACT_IS_FP32=true (float* from fallback GateUp).
// -----------------------------------------------------------------------------
template <uint32_t WType, bool ACT_IS_FP32>
struct EsimdMoeDownIq3DpasKernel {
    static_assert(WType == GGML_IQ3_S || WType == GGML_IQ3_XXS);
    static constexpr int WG_N = 8;
    static constexpr bool IS_IQ3S = (WType == GGML_IQ3_S);
    static constexpr int LUT_DW = IS_IQ3S ? 1024 : 512;
    static constexpr size_t TILE_DW = IS_IQ3S ? kIq3sTileDw : kIq3xxsTileDw;
    static constexpr uint32_t SLM_GRID_BYTES = static_cast<uint32_t>(LUT_DW) * 4u;

    const uint32_t* W_down;
    const void* act_ptr;        // hf* or float* depending on ACT_IS_FP32
    const uint32_t* grid_pairs;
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

        load_lut_slm<LUT_DW, WG_N>(grid_pairs, loc_flat);
        es::barrier();

        const int wg_n = static_cast<int>(it.get_group(1)) * WG_N + loc_flat;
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

            auto load_act_32 = [&](int k0, es::simd<hf, 128>& a0, es::simd<hf, 128>& a1) SYCL_ESIMD_FUNCTION {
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

            if constexpr (IS_IQ3S) {
                es::simd<uint32_t, 16> sc = load_stream_cached<uint32_t, 16>(tile + kIq3sOffScalesDw);
                es::simd<uint16_t, 16> d_u = load_stream_cached<uint16_t, 16>(reinterpret_cast<const uint16_t*>(tile) + kIq3sOffDHw);
                const es::simd<float, 16> dv = es::simd<float, 16>(d_u.template bit_cast_view<hf>());
                es::simd<uint32_t, 32> qh = load_stream_cached<uint32_t, 32>(tile + kIq3sOffQhDw);

                #pragma nounroll
                for (int half = 0; half < 2; ++half) {
                    es::simd<uint32_t, 128> qs = load_stream_cached<uint32_t, 128>(tile + kIq3sOffQsDw + half * 128u);
                    es::simd<uint32_t, 64>  sg = load_stream_cached<uint32_t, 64>(tile + kIq3sOffSignsDw + half * 64u);
                    es::simd<uint32_t, 16> qh_h = qh.template select<16, 1>(half * 16);

                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int ib = half * 4 + j;
                        es::simd<hf, 128> a0, a1;
                        load_act_32(b * 256 + ib * 32, a0, a1);

                        const es::simd<uint32_t, 16> qh_ib = (qh_h >> static_cast<uint32_t>(8 * j)) & 0xFFu;
                        const es::simd<uint32_t, 16> sg_ib = sg.template select<16, 1>(j * 16);
                        const es::simd<uint32_t, 16> sn    = (sc >> static_cast<uint32_t>(4 * ib)) & 15u;
                        const es::simd<float, 16> db       = dv * es::simd<float, 16>(1u + 2u * sn);

                        es::simd<hf, 256> bw;
                        unpack_iq3s_vnni_16(qs.template select<16, 1>(j * 32 + 0),  qh_ib & 0x0Fu,        sg_ib & 0xFFFFu, bw);
                        es::simd<float, 128> sub_acc = xmx::dpas<8, 8, float>(es::simd<float, 128>(0.0f), bw, a0);
                        unpack_iq3s_vnni_16(qs.template select<16, 1>(j * 32 + 16), (qh_ib >> 4u) & 0x0Fu, sg_ib >> 16u,   bw);
                        sub_acc = xmx::dpas<8, 8, float>(sub_acc, bw, a1);
                        scale_acc_8(acc, sub_acc, db);
                    }
                }
            } else {
                es::simd<uint16_t, 16> d_u = load_stream_cached<uint16_t, 16>(reinterpret_cast<const uint16_t*>(tile) + kIq3xxsOffDHw);
                const es::simd<float, 16> dv = es::simd<float, 16>(d_u.template bit_cast_view<hf>()) * 0.5f;

                #pragma nounroll
                for (int half = 0; half < 2; ++half) {
                    es::simd<uint32_t, 128> qs = load_stream_cached<uint32_t, 128>(tile + kIq3xxsOffQsDw + half * 128u);
                    es::simd<uint32_t, 64>  sv = load_stream_cached<uint32_t, 64>(tile + kIq3xxsOffSvDw + half * 64u);

                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int ib = half * 4 + j;
                        es::simd<hf, 128> a0, a1;
                        load_act_32(b * 256 + ib * 32, a0, a1);

                        const es::simd<uint32_t, 16> sv_ib = sv.template select<16, 1>(j * 16);
                        const es::simd<float, 16> db = dv * (0.5f + es::simd<float, 16>(sv_ib >> 28u));

                        es::simd<hf, 256> bw;
                        unpack_iq3xxs_vnni_16(qs.template select<16, 1>(j * 32 + 0),  sv_ib, 0, bw);
                        es::simd<float, 128> sub_acc = xmx::dpas<8, 8, float>(es::simd<float, 128>(0.0f), bw, a0);
                        unpack_iq3xxs_vnni_16(qs.template select<16, 1>(j * 32 + 16), sv_ib, 1, bw);
                        sub_acc = xmx::dpas<8, 8, float>(sub_acc, bw, a1);
                        scale_acc_8(acc, sub_acc, db);
                    }
                }
            }
        }

        const int n0 = wg_n * 16;
        for (int c = 0; c < cnt; ++c) {
            es::block_store<float, 16>(
                down_slot + static_cast<size_t>(slots[c]) * E + n0,
                acc.template select<16, 1>(c * 16));
        }
    }
};

// -----------------------------------------------------------------------------
// Only the Qwen4 activation/scratch dimensions below have been qualified.
inline constexpr bool is_iq3_dpas_type(uint32_t type) {
    return type == GGML_IQ3_S || type == GGML_IQ3_XXS;
}

inline bool aligned16(const void* p) {
    return p && (reinterpret_cast<uintptr_t>(p) & 15u) == 0u;
}

inline bool can_launch_iq3_moe_down_dpas_m8(
    const sycl::queue& q, uint32_t dn_wtype,
    int M, int top_k, int E, int FF_exp, int exp_lo, int exp_hi,
    const void* W_down, const float* act_f32, const float* out
) {
    return q.is_in_order() && M >= 1 && M <= 8 && top_k >= 1 && top_k <= 8 &&
           exp_lo >= 0 && exp_hi > exp_lo && exp_hi - exp_lo <= 512 &&
           (FF_exp == 256 || FF_exp == 512) && E == 2048 && is_iq3_dpas_type(dn_wtype) &&
           aligned16(W_down) && aligned16(act_f32) && aligned16(out);
}

inline bool can_launch_iq3_moe_dpas_m8(
    const sycl::queue& q, uint32_t gu_wtype, uint32_t dn_wtype,
    int M, int top_k, int E, int FF_exp, int K, int exp_lo, int exp_hi,
    const void* W_gate, const void* W_down, const float* X, const float* out
) {
    return is_iq3_dpas_type(gu_wtype) && aligned16(W_gate) && K == E &&
           can_launch_iq3_moe_down_dpas_m8(q, dn_wtype, M, top_k, E, FF_exp, exp_lo, exp_hi,
                                           W_down, X, out);
}

// Each first-dimension workgroup handles up to eight routed slots for one expert.
// Repeated IDs are split into additional groups by the shared K-quant packer.
template <bool ACT_IS_FP32>
inline sycl::event launch_down(sycl::queue& q, uint32_t type, const void* W, const void* act,
                               const MoeIq3ScratchM8& ws, size_t max_u, int E, int FF) {
    const size_t exp_dw = size_t(FF / 256) * block_bytes(type) * E / sizeof(uint32_t);
    auto launch = [&]<uint32_t WT>() {
        using Kernel = EsimdMoeDownIq3DpasKernel<WT, ACT_IS_FP32>;
        return q.parallel_for(
            sycl::nd_range<2>({max_u, size_t(E / 16)}, {1, Kernel::WG_N}),
            Kernel{static_cast<const uint32_t*>(W), act, WT == GGML_IQ3_S ? ws.d_iq3s_hf : ws.d_iq3xxs_hf,
                   ws.d_n_unique, ws.d_u_exp, ws.d_u_cnt,
                   ws.d_u_slot, ws.d_down_slot, exp_dw, E, FF});
    };
    return (type == GGML_IQ3_S) ? launch.template operator()<GGML_IQ3_S>()
                                : launch.template operator()<GGML_IQ3_XXS>();
}

inline DpasEvents launch_iq3_moe_ffn_dpas_m8(
    sycl::queue& q, uint32_t gu_wtype, uint32_t dn_wtype,
    const void* W_gate, const void* W_up, const void* W_down,
    const float* X, const int32_t* exp_ids, const float* exp_wts, float* out,
    const MoeIq3ScratchM8& ws, int M, int top_k, int E, int FF_exp, int K,
    bool add_to_out = false, int exp_lo = 0, int exp_hi = 256
) {
    const size_t max_u = size_t(M) * top_k;
    const size_t up_dw = size_t(K / 256) * block_bytes(gu_wtype) * FF_exp / sizeof(uint32_t);
    const size_t gate_dw = W_up ? up_dw : 2 * up_dw;
    auto pack = launch_fused_dedup_packx_m8(q, exp_ids, X, M, top_k, K, exp_lo, exp_hi, ws);
    auto gate_up = [&]<uint32_t WT>() {
        using Kernel = EsimdMoeGateUpIq3DpasKernel<WT>;
        return q.parallel_for(
            sycl::nd_range<2>({max_u, size_t(FF_exp / 16)}, {1, Kernel::WG_N}),
            Kernel{static_cast<const uint32_t*>(W_gate), static_cast<const uint32_t*>(W_up),
                   ws.d_px, WT == GGML_IQ3_S ? ws.d_iq3s_hf : ws.d_iq3xxs_hf,
                   ws.d_n_unique, ws.d_u_exp, ws.d_u_cnt, ws.d_u_tok, ws.d_u_slot,
                   ws.d_act_hf, gate_dw, up_dw, FF_exp, K});
    };
    auto gu = (gu_wtype == GGML_IQ3_S) ? gate_up.template operator()<GGML_IQ3_S>()
                                        : gate_up.template operator()<GGML_IQ3_XXS>();
    auto dn = launch_down<false>(q, dn_wtype, W_down, ws.d_act_hf, ws, max_u, E, FF_exp);
    auto reduce = launch_moe_slot_reduce(q, ws.d_down_slot, exp_ids, exp_wts, out,
                                         M, top_k, E, add_to_out, exp_lo, exp_hi);
    return {pack, gu, dn, reduce};
}

// The raw IQ1/IQ2 GU writer produces contiguous [M, top_k, FF_exp] FP32 rows.
// K=0 submits exactly the dedup workgroup, with no activation-pack reads.
inline DpasEvents launch_iq3_moe_down_dpas_m8_f32(
    sycl::queue& q, uint32_t dn_wtype,
    const void* W_down, const float* act_f32, const int32_t* exp_ids, const float* exp_wts, float* out,
    const MoeIq3ScratchM8& ws, int M, int top_k, int E, int FF_exp,
    bool add_to_out = false, int exp_lo = 0, int exp_hi = 256
) {
    auto pack = launch_fused_dedup_packx_m8(q, exp_ids, nullptr, M, top_k, 0, exp_lo, exp_hi, ws);
    auto dn = launch_down<true>(q, dn_wtype, W_down, act_f32, ws, size_t(M) * top_k, E, FF_exp);
    auto reduce = launch_moe_slot_reduce(q, ws.d_down_slot, exp_ids, exp_wts, out,
                                         M, top_k, E, add_to_out, exp_lo, exp_hi);
    return {pack, sycl::event{}, dn, reduce};
}

} // namespace b70::iq3_moe_dpas
