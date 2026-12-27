#pragma once
// Wave-28C: routed MoE of DeepSeek-V4.1 (Balanced / Speed, M >= 17) with 8-bit activations on the I-quants that have one
// scale per 32 K: gate / up IQ2_XXS and IQ1_S, down IQ3_XXS and IQ2_XXS.
//
// The weights stay in the in-place XMX layout of xe2_dsv41_iquant_moe_dpas.hpp and decode without rounding:
//   IQ2_XXS  +-{8, 25, 43} as s8, scale d (1 + 2 s) / 8
//   IQ3_XXS  +-{4, 12, 20, 28, 36, 44, 52, 62} as s8, scale d (1 + 2 s) / 4
//   IQ1_S    trits as s2 (a 32-K block of 16 outputs is 128 bytes), scale d (1 + 2 s); the +-1/8 shift of a block needs
//            only the sum of its activations, so it is one FP16 DPAS per 256 K.
// Wave-28F adds gate / up and down IQ2_S, also +-{8, 25, 43} but with a scale d (1 + 2 s) / 8 per 16 K. Each half of a
// 32-K block is a DPAS of its own whose operand is zero in the other half. Decoding bounds these kernels, so that is
// cheaper than rounding both halves to one scale (measured 0.81x .. 1.18x on IQ2_S / IQ2_XS), and it keeps the weights exact.
// The signs come from arithmetic: random SLM reads are what bounds these kernels.
//
// Each pass first rounds its input rows to 8 bits, one scale per row and 32 K, stored tile by tile, so that a kernel
// reads the operand of a DPAS as one block. A tile is up to 4, 8 or 16 rows of one expert; one launch runs all tiles.
//
// The DPAS starts from the bits of 1.5 * 2^23, so its s32 result read as FP32 is 1.5 * 2^23 + sum, exact for
// |sum| <= 32 * 127 * 62 < 2^22. The row scales have two zero low mantissa bits, so 1.5 * 2^23 * scale is exact and one
// FMA takes the constant out while it applies the scale.
//
// Wave-28L (v2, B70_DSV41_MOE_V2): the *Split kernels. 128 work-groups of 16 threads fill the card once, and one group used
// to hold a whole 5120-K (down 2304-K) row, so a pass of 1.02 or 1.2 such waves paid for two: 330 .. 390 GB/s against 500
// for a full one. Four (down: two) threads now share the K of a column tile, and the groups loop over the smaller units
// instead of being launched for each. The split is the same for every tile height and M, so a row keeps its bits in every
// batch; against v2 = false only the order of the FP32 sum changes. Tiles of one or two rows also skip the empty rows.
//
// Wave-28N (v3, B70_DSV41_MOE_V3): down IQ2_XS, one scale per 16 K like IQ2_S, with the split kernel; and for the plans with
// tiles of 16 rows (512-row prefill) the *Wide kernels, where gate / up writes the 8-bit rows of the down pass itself.
//
// Wave-28R (v4, B70_DSV41_MOE_V4): the IQ1_S split gate / up writes those rows too, and IQ2_XS down runs up to 300 rows.
//
// Wave-28Z (B70_DSV41_EP_PREEXPORT_I8): the owner of a block rounds its rows once (ExportKernel), the ranks pull those
// 6400 bytes per token instead of 10240 of FP16, and the split gate / up reads them by token index, without QuantKernel.
// Every bit stays that of the FP16 pack followed by QuantKernel<hf, true>.
//
// Tried in Wave-29F and lost: weights uncached in L2 (0.73x .. 0.83x) or in L1 (0.98x .. 1.00x), and the {8, 25, 43} tables of the
// IQ2 formats packed in SLM to 32 bits (0.95x .. 0.99x) or 16 bits (0.65x .. 0.84x) per eight weights: unpacking costs more than
// the smaller gather saves.
//
// Lossy against the FP16 kernels, so only non-verify Balanced / Speed steps may use it. B70_DSV41_MOE_INT8_XMX=0
// restores the FP16 path everywhere, B70_DSV41_MOE_IQ2S_INT8_XMX=0 only that of IQ2_S, B70_DSV41_MOE_V2=0 the kernels and
// gates of Wave-28F, B70_DSV41_MOE_V3=0 those of Wave-28L, B70_DSV41_MOE_V4=0 those of
// Wave-28N. The *_wins gates hold the Card-4 cold-DRAM ABBA result per format.
#include "xe2_dsv41_iquant_moe_dpas.hpp"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <type_traits>

#if !defined(B70_XE_LPG) && !defined(B70_SHARED_HOST_ONLY)
namespace b70::dsv41_moe_int8 {

namespace es  = sycl::ext::intel::esimd;
namespace esx = sycl::ext::intel::experimental::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
namespace dp  = ::b70::dsv41_moe_dpas;
namespace dpd = ::b70::dsv41_moe_dpas::detail;
using hf = sycl::half;
using U16 = es::simd<uint32_t, 16>;
using iq3_moe_dpas::load_stream_cached;

inline constexpr int kMinRows = 17, kE = 5120, kFF = 2304, kWG = 16;
inline constexpr int kBias = 0x4b400000;            // 12582912.0f = 1.5 * 2^23
inline constexpr float kBiasF = 12582912.0f;

struct Props {
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }
};

// ---------------------------------------------------------------------------------------------------------------------
// Tiles. Tiles 0 .. n4 - 1 hold up to 4 rows, those below n8 up to 8, the rest up to 16.
// ---------------------------------------------------------------------------------------------------------------------
struct Meta {
    const int32_t *exp, *cnt, *row;   // row: [tile, stride] token (gate / up input) or slot
    const float* wt;
    int stride, n4, n8;
};
// The rounded rows of a tile: int8 [K / 32][RC][32], FP32 scales [K / 32][RC], then FP16 [K / 256][RC][16], where
// column j < 8 is the sum of activations of block j, divided by 32 (IQ1_S only), and the others are zero.
inline constexpr size_t row_bytes(int K) noexcept { return size_t(K) / 4 * 5; }
inline constexpr size_t padded_rows(int n, int n4, int n8) noexcept {
    return size_t(n4) * 4 + size_t(n8 - n4) * 8 + size_t(n - n8) * 16;
}
ESIMD_INLINE size_t tile_offset(const Meta& m, int u, int K) SYCL_ESIMD_FUNCTION {
    const size_t rows = u < m.n4 ? size_t(u) * 4
                      : u < m.n8 ? size_t(m.n4) * 4 + size_t(u - m.n4) * 8
                                 : size_t(m.n4) * 4 + size_t(m.n8 - m.n4) * 8 + size_t(u - m.n8) * 16;
    return rows * row_bytes(K);
}
template <class F>
ESIMD_INLINE void by_rows(const Meta& m, int u, F f) SYCL_ESIMD_FUNCTION {
    if (u < m.n4) f.template operator()<4>();
    else if (u < m.n8) f.template operator()<8>();
    else f.template operator()<16>();
}
template <class B>
struct TileRows {
    B* x;
    std::conditional_t<std::is_const_v<B>, const float, float>* scale;
    std::conditional_t<std::is_const_v<B>, const hf, hf>* sum;
};
template <int RC, class Byte>
ESIMD_INLINE auto tile_rows(Byte* p, int K) SYCL_ESIMD_FUNCTION {
    constexpr bool C = std::is_const_v<Byte>;
    TileRows<std::conditional_t<C, const int8_t, int8_t>> t;
    t.x = reinterpret_cast<decltype(t.x)>(p);
    t.scale = reinterpret_cast<decltype(t.scale)>(p + size_t(K) * RC);
    t.sum = reinterpret_cast<decltype(t.sum)>(p + size_t(K) * RC + size_t(K) / 8 * RC);
    return t;
}

// ---------------------------------------------------------------------------------------------------------------------
// Rows -> int8 tiles. +-Inf and values beyond 65504 count as 65504, a block with a NaN gets the scale NaN, a block below
// 1e-30 and every row past the tile's count become zero.
// ---------------------------------------------------------------------------------------------------------------------
// 128 K of one row: clamps v and returns the scale s of each 32 K and the factor inv that rounds with it.
template <class T>
ESIMD_INLINE void row_scales(es::simd<T, 128>& v, es::simd<float, 4>& s, es::simd<float, 4>& inv) SYCL_ESIMD_FUNCTION {
    using U = std::conditional_t<sizeof(T) == 2, uint16_t, uint32_t>;
    es::simd<U, 128> a = v.template bit_cast_view<U>();
    a &= U(U(~U(0)) >> 1);
    v = es::min(es::max(v, es::simd<T, 128>(T(-65504.0f))), es::simd<T, 128>(T(65504.0f)));
    es::simd<uint32_t, 4> top;   // largest |x| as bits: NaN > Inf > every number
    #pragma unroll
    for (int j = 0; j < 4; ++j)
        top[j] = es::hmax<U>(es::simd<U, 32>(a.template select<32, 1>(j * 32)));
    constexpr uint32_t kInf = sizeof(T) == 2 ? 0x7c00u : 0x7f800000u;
    es::simd<uint32_t, 4> cap = es::min(top, sizeof(T) == 2 ? 0x7bffu : 0x477fe000u);
    es::simd<float, 4> mag;
    if constexpr (sizeof(T) == 2) {
        es::simd<uint16_t, 4> cap16 = cap;
        mag = es::simd<float, 4>(es::simd<hf, 4>(cap16.template bit_cast_view<hf>()));
    } else {
        mag = cap.template bit_cast_view<float>();
    }
    s = mag * (1.0f / 127.0f);
    es::simd<uint32_t, 4> sb = s.template bit_cast_view<uint32_t>();
    sb &= ~3u;
    s = sb.template bit_cast_view<float>();
    inv = 1.0f / s;
    s.merge(0.0f, mag < 1e-30f);
    inv.merge(0.0f, mag < 1e-30f);
    s.merge(sycl::bit_cast<float>(0x7fc00000u), top > kInf);
}
template <class T>   // the low byte of 1.5 * 2^23 + q is q
ESIMD_INLINE es::simd<int8_t, 32> round32(es::simd<T, 32> v, float inv) SYCL_ESIMD_FUNCTION {
    es::simd<float, 32> f = es::simd<float, 32>(v);
    f = esx::fma<float, 32>(f, es::simd<float, 32>(inv), es::simd<float, 32>(kBiasF));
    return f.template bit_cast_view<int8_t>().template select<32, 4>(0);
}

template <class T, bool SUMS>
struct QuantKernel : Props {
    const T* src;    // [rows, K]
    uint8_t* dst;
    Meta m;
    int K;

    template <int RC>
    ESIMD_INLINE void run(int u, int b) const SYCL_ESIMD_FUNCTION {
        const int n = std::min(m.cnt[u], RC);
        es::simd<int32_t, RC> rows = es::block_load<int32_t, RC>(m.row + size_t(u) * m.stride);
        const auto t = tile_rows<RC>(dst + tile_offset(m, u, K), K);
        es::simd<hf, 16 * RC> sums = hf(0.0f);
        #pragma unroll 1
        for (int h = 0; h < 2; ++h) {   // 128 columns at a time
            es::simd<int8_t, 128 * RC> y = int8_t(0);
            es::simd<float, 4 * RC> scale = 0.0f;
            #pragma unroll
            for (int c = 0; c < RC; ++c) {
                if (c < n) {
                    es::simd<T, 128> v = es::block_load<T, 128>(src + size_t(rows[c]) * K + b * 256 + h * 128);
                    es::simd<float, 4> s, inv;
                    row_scales<T>(v, s, inv);
                    scale.template select<4, RC>(c) = s;
                    #pragma unroll
                    for (int j = 0; j < 4; ++j)
                        y.template select<32, 1>((j * RC + c) * 32) =
                            round32<T>(es::simd<T, 32>(v.template select<32, 1>(j * 32)), float(inv[j]));
                }
            }
            const size_t blk = size_t(b) * 8 + h * 4;
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                es::block_store<int8_t, 32 * RC>(t.x + (blk + j) * 32 * RC,
                                                 es::simd<int8_t, 32 * RC>(y.template select<32 * RC, 1>(j * 32 * RC)));
            es::block_store<float, 4 * RC>(t.scale + blk * RC, scale);
            if constexpr (SUMS) {
                constexpr int R = std::min(RC, 8);
                const es::simd<int8_t, 512> ones = int8_t(1);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    es::simd<float, RC> total;
                    #pragma unroll
                    for (int i = 0; i < RC / R; ++i) {
                        es::simd<int32_t, 16 * R> d = xmx::dpas<8, R, int32_t>(
                            es::simd<int32_t, 16 * R>(0), ones,
                            es::simd<int8_t, 32 * R>(y.template select<32 * R, 1>((j * RC + i * 8) * 32)));
                        total.template select<R, 1>(i * 8) = es::simd<float, R>(es::simd<int32_t, R>(d.template select<R, 16>(0)));
                    }
                    total *= scale.template select<RC, 1>(j * RC) * (1.0f / 32.0f);
                    sums.template select<RC, 16>(h * 4 + j) = es::simd<hf, RC>(total);
                }
            }
        }
        if constexpr (SUMS) es::block_store<hf, 16 * RC>(t.sum + size_t(b) * 16 * RC, sums);
    }
    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        const int u = int(it.get_group(0));
        by_rows(m, u, [&]<int RC>() SYCL_ESIMD_FUNCTION { run<RC>(u, int(it.get_group(1))); });
    }
};

// Wave-28Z token rows: every row is 20 blocks of 256 K, a block int8 [256], FP32 scale [8], FP16 sum [16] as in a tile.
inline constexpr size_t kTokBlock = 320, kTokRow = kE / 256 * kTokBlock;
static_assert(kTokRow == 6400 && kTokRow == row_bytes(kE) && kTokBlock % 64 == 0);

// The owner's FP32 rows as clamped FP16 (the bits of dsv41_ep's Dsv41EpPackXHalfKernel) and, rounded from those, as token
// rows (the bits of QuantKernel<hf, true>). One thread per row and 256 K.
struct ExportKernel : Props {
    const float* x;   // [M, 5120]
    uint8_t* tok;     // [M, kTokRow]
    hf* x_hf;         // [M, 5120]
    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        constexpr auto al = es::properties{es::alignment<64>};
        const size_t row = it.get_global_id(0), b = it.get_global_id(1), at = row * kE + b * 256;
        uint8_t* const o = tok + row * kTokRow + b * kTokBlock;
        es::simd<float, 8> scale;
        es::simd<hf, 16> sums = hf(0.0f);
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            es::simd<float, 128> f;
            f.template select<64, 1>(0) = es::block_load<float, 64>(x + at + h * 128, al);
            f.template select<64, 1>(64) = es::block_load<float, 64>(x + at + h * 128 + 64, al);
            // fmin(fmax(x, -65504), 65504): a NaN becomes -65504, as in the scalar pack.
            const auto nan = (f.template bit_cast_view<uint32_t>() & 0x7fffffffu) > 0x7f800000u;
            f.merge(-65504.0f, nan);
            f = es::min(es::max(f, es::simd<float, 128>(-65504.0f)), es::simd<float, 128>(65504.0f));
            es::simd<hf, 128> v = f;
            es::block_store<hf, 128>(x_hf + at + h * 128, v, al);
            es::simd<float, 4> s, inv;
            row_scales<hf>(v, s, inv);
            es::simd<int8_t, 128> y;
            #pragma unroll
            for (int j = 0; j < 4; ++j) y.template select<32, 1>(j * 32) = round32<hf>(es::simd<hf, 32>(v.template select<32, 1>(j * 32)), float(inv[j]));
            es::block_store<int8_t, 128>(reinterpret_cast<int8_t*>(o) + h * 128, y, al);
            const es::simd<int8_t, 512> ones = int8_t(1);
            es::simd<float, 4> total;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                es::simd<int32_t, 16> d = xmx::dpas<8, 1, int32_t>(es::simd<int32_t, 16>(0), ones, es::simd<int8_t, 32>(y.template select<32, 1>(j * 32)));
                total.template select<1, 1>(j) = es::simd<float, 1>(es::simd<int32_t, 1>(d.template select<1, 1>(0)));
            }
            total *= s * (1.0f / 32.0f);
            sums.template select<4, 1>(h * 4) = es::simd<hf, 4>(total);
            scale.template select<4, 1>(h * 4) = s;
        }
        es::simd<uint32_t, 16> aux;
        aux.template select<8, 1>(0) = scale.template bit_cast_view<uint32_t>();
        aux.template select<8, 1>(8) = sums.template bit_cast_view<uint32_t>();
        es::block_store<uint32_t, 16>(reinterpret_cast<uint32_t*>(o + 256), aux, al);
    }
};
inline sycl::event launch_export(sycl::queue& q, const float* x, uint8_t* tok, hf* x_hf, int M) {
    auto ev = q.parallel_for(sycl::nd_range<2>({size_t(M), size_t(kE / 256)}, {1, 1}), ExportKernel{{}, x, tok, x_hf});
    ::b70::prof_emit(ev);
    return ev;
}
// The token rows of a tile, in place of its TileRows: the address of each row.
template <int RC>
struct TokRows {
    es::simd<uint64_t, RC> row;
};

template <int RC>   // the rows past cnt repeat row 0 and are not stored
ESIMD_INLINE TokRows<RC> tok_tile(const uint8_t* rows, const Meta& m, int u, int cnt) SYCL_ESIMD_FUNCTION {
    es::simd<uint32_t, RC> r = es::simd<uint32_t, RC>(es::block_load<int32_t, RC>(m.row + size_t(u) * m.stride));
    r.merge(uint32_t(r[0]), es::simd<int32_t, RC>(0, 1) >= cnt);
    return TokRows<RC>{es::simd<uint64_t, RC>(r) * uint64_t(kTokRow) + reinterpret_cast<uint64_t>(rows)};
}

// Wave-29K: 16 token rows of one 256-K block in SLM: x [8][16][32], scale [16][8] FP32, sum [16][16] FP16. Each of the 16 threads
// of a group loads one row for all of them; with 16 rows read by every thread the pass was 0.75x .. 0.96x.
inline constexpr uint32_t kStage = 16 * 320;
template <int RC>
struct SlmRows { uint32_t base; };
ESIMD_INLINE void stage_row(const uint8_t* row, uint32_t base, int t) SYCL_ESIMD_FUNCTION {
    constexpr auto al = es::properties{es::alignment<64>};
    es::simd<uint32_t, 64> x = es::block_load<uint32_t, 64>(reinterpret_cast<const uint32_t*>(row), al);
    es::simd<uint32_t, 16> aux = es::block_load<uint32_t, 16>(reinterpret_cast<const uint32_t*>(row + 256), al);
    #pragma unroll
    for (int i = 0; i < 8; ++i) es::slm_block_store<uint32_t, 8>(base + uint32_t(i * 16 + t) * 32u, es::simd<uint32_t, 8>(x.template select<8, 1>(i * 8)));
    es::slm_block_store<uint32_t, 8>(base + 4096u + uint32_t(t) * 32u, es::simd<uint32_t, 8>(aux.template select<8, 1>(0)));
    es::slm_block_store<uint32_t, 8>(base + 4608u + uint32_t(t) * 32u, es::simd<uint32_t, 8>(aux.template select<8, 1>(8)));
}
// ---------------------------------------------------------------------------------------------------------------------
// Weights
// ---------------------------------------------------------------------------------------------------------------------
template <uint32_t WT> inline constexpr bool kIs1 = WT == GGML_IQ1_S;
template <uint32_t WT> inline constexpr bool kIs2 = WT == GGML_IQ2_XXS;
template <uint32_t WT> inline constexpr bool kIs2x = WT == GGML_IQ2_XS;
template <uint32_t WT> inline constexpr bool kIs2s = WT == GGML_IQ2_S || kIs2x<WT>;   // one scale per 16 K
// IQ1_S: 2048 x eight s2 trits. IQ2_S / IQ2_XS / IQ2_XXS: 1024 / 512 / 256 x eight s8 magnitudes. IQ3_XXS: 256 x four.
template <uint32_t WT>
inline constexpr uint32_t kSlm = kIs1<WT> ? 4096 : kIs2x<WT> ? 4096 : kIs2s<WT> ? 8192 : kIs2<WT> ? 2048 : 1024;

// Builds the SLM table from the FP16 (IQ1_S: packed) table of the FP16 kernels, so there is no new device table.
template <uint32_t WT>
ESIMD_INLINE void init_slm(const uint32_t* lut, int t) SYCL_ESIMD_FUNCTION {
    if constexpr (kIs1<WT>) {   // nonzero bits | negative bits << 8, interleaved to two's complement pairs
        constexpr int W = 2048 / kWG;
        const auto spread = [](es::simd<uint16_t, 64> v) SYCL_ESIMD_FUNCTION {
            v = (v | (v << 4)) & 0x0f0f;
            v = (v | (v << 2)) & 0x3333;
            v = (v | (v << 1)) & 0x5555;
            return v;
        };
        #pragma unroll
        for (int o = 0; o < W; o += 64) {
            es::simd<uint16_t, 64> x = es::block_load<uint16_t, 64>(reinterpret_cast<const uint16_t*>(lut) + t * W + o);
            es::simd<uint16_t, 64> lo = x & 0xff, hi = x >> 8;
            es::simd<uint16_t, 64> r = spread(lo) | (spread(hi) << 1);
            es::slm_block_store<uint16_t, 64>(uint32_t(t * W + o) * 2u, r);
        }
    } else {
        constexpr int W = int(kSlm<WT>) / kWG, S = std::min(W, 128);
        static_assert((W == 64 || W % 128 == 0) && W * kWG == int(kSlm<WT>));
        #pragma unroll
        for (int o = 0; o < W; o += S) {
            es::simd<hf, S> h = es::block_load<hf, S>(reinterpret_cast<const hf*>(lut) + t * W + o);
            es::simd<int16_t, S> v = es::simd<int16_t, S>(h);
            es::slm_block_store<int8_t, S>(uint32_t(t * W + o), es::simd<int8_t, S>(v));
        }
    }
}

// 0x01 in every byte that is negative, for the 8 K of group g: K 0..3 in lanes 0..15, K 4..7 in lanes 16..31. The eighth
// sign is the parity of the other seven.
ESIMD_INLINE es::simd<uint32_t, 32> signs(U16 sv, int g) SYCL_ESIMD_FUNCTION {
    U16 s = g ? U16(sv >> uint32_t(7 * g)) : sv;
    s &= 127u;
    U16 z = s * 0x00204081u;   // bit k at k, k + 7, k + 14 and k + 21; none collide
    es::simd<uint32_t, 32> r;
    r.template select<16, 1>(0) = z & 0x01010101u;
    r.template select<16, 1>(16) = dpd::dsv41_bfi(1u, 24u, es::cbit(s), U16((z >> 4) & 0x01010101u));
    return r;
}
// The same for the eight explicit sign bits s (IQ2_S).
ESIMD_INLINE es::simd<uint32_t, 32> signs8(U16 s) SYCL_ESIMD_FUNCTION {
    U16 z = (s & 127u) * 0x00204081u;
    es::simd<uint32_t, 32> r;
    r.template select<16, 1>(0) = z & 0x01010101u;
    r.template select<16, 1>(16) = ((z >> 4) & 0x01010101u) | ((s >> 7) << 24);
    return r;
}
ESIMD_INLINE U16 negate(U16 v, U16 s) SYCL_ESIMD_FUNCTION { return (v ^ U16(s * 255u)) + s; }   // no carries: v > 0

consteval bool verify_signs() {
    for (uint32_t s7 = 0; s7 < 128; ++s7) {
        const uint32_t s8 = s7 | (uint32_t(__builtin_popcount(s7) & 1) << 7), z = s7 * 0x00204081u;
        const uint32_t lo = z & 0x01010101u;
        const uint32_t hi = dpd::bfi_ref(1u, 24u, uint32_t(__builtin_popcount(s7)), (z >> 4) & 0x01010101u);
        for (int k = 0; k < 8; ++k) {
            const uint32_t s = ((k < 4 ? lo : hi) >> (8 * (k & 3))) & 0xffu;
            if (s != ((s8 >> k) & 1u)) return false;
        }
        for (uint32_t v : {8u, 25u, 43u, 4u, 12u, 20u, 28u, 36u, 44u, 52u, 62u}) {
            const uint32_t w = ((v * 0x01010101u) ^ (lo * 255u)) + lo;
            for (int k = 0; k < 4; ++k)
                if (int8_t(w >> (8 * k)) != ((s8 >> k) & 1u ? -int(v) : int(v))) return false;
        }
    }
    return true;
}
static_assert(verify_signs(), "Wave-28C sign expansion");

consteval bool verify_grids() {   // every magnitude is an integer below 128, and the FP16 tables hold exactly these
    for (uint64_t g : iquant_detail::iq2xxs_grid)
        for (int k = 0; k < 8; ++k)
            if (const uint32_t v = uint32_t(g >> (8 * k)) & 255u; v == 0 || v > 62) return false;
    for (uint32_t g : iquant_detail::iq3xxs_grid)
        for (int k = 0; k < 4; ++k)
            if (const uint32_t v = (g >> (8 * k)) & 255u; v == 0 || v > 62) return false;
    for (uint64_t g : iquant_detail::iq2s_grid)
        for (int k = 0; k < 8; ++k)
            if (const uint32_t v = uint32_t(g >> (8 * k)) & 255u; v == 0 || v > 62) return false;
    for (uint64_t g : iquant_detail::iq2xs_grid)
        for (int k = 0; k < 8; ++k)
            if (const uint32_t v = uint32_t(g >> (8 * k)) & 255u; v == 0 || v > 62) return false;
    return true;
}
static_assert(verify_grids(), "Wave-28C grids must fit the s8 operand and the 2^22 sum bound");

// Groups 2 half and 2 half + 1 (16 K) of a 32-K block of IQ2_S into their half of w. qs: index bytes, sg: sign bytes, qh:
// the two high index bits of every group.
ESIMD_INLINE void decode_iq2s(es::simd<uint32_t, 128>& w, U16 qs, U16 sg, U16 qh, int half) SYCL_ESIMD_FUNCTION {
    auto idx = qs.template bit_cast_view<uint8_t>();
    auto sb = sg.template bit_cast_view<uint8_t>();
    #pragma unroll
    for (int g = 2 * half; g < 2 * half + 2; ++g) {
        U16 off = (U16(es::simd<uint8_t, 16>(idx.template select<16, 4>(g))) << 3) | (((qh >> uint32_t(2 * g)) & 3u) << 11);
        es::simd<uint32_t, 32> s = signs8(U16(es::simd<uint8_t, 16>(sb.template select<16, 4>(g))));
        es::simd<uint32_t, 32> v = es::slm_gather<uint32_t, 32, 2>(off);
        #pragma unroll
        for (int h = 0; h < 2; ++h)
            w.template select<16, 1>(32 * g + 16 * h) = negate(v.template select<16, 1>(16 * h), s.template select<16, 1>(16 * h));
    }
}
// All 32 K of a block of IQ2_XS: 9 index and 7 sign bits per group.
ESIMD_INLINE void decode_iq2xs(es::simd<uint32_t, 128>& w, es::simd<uint32_t, 32> q) SYCL_ESIMD_FUNCTION {
    auto f = q.template bit_cast_view<uint16_t>();
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        U16 v = U16(es::simd<uint16_t, 16>(f.template select<16, 2>(g / 2 * 32 + g % 2)));
        es::simd<uint32_t, 32> s = signs(U16(v >> 9), 0);
        es::simd<uint32_t, 32> r = es::slm_gather<uint32_t, 32, 2>(U16((v & 511u) << 3));
        #pragma unroll
        for (int h = 0; h < 2; ++h)
            w.template select<16, 1>(32 * g + 16 * h) = negate(r.template select<16, 1>(16 * h), s.template select<16, 1>(16 * h));
    }
}
ESIMD_INLINE es::simd<int8_t, 512> decode_iq2xxs(U16 qv, U16 sv) SYCL_ESIMD_FUNCTION {
    es::simd<uint32_t, 128> w;
    auto idx = qv.template bit_cast_view<uint8_t>();
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        U16 off = U16(es::simd<uint8_t, 16>(idx.template select<16, 4>(g))) * 8u;
        es::simd<uint32_t, 32> v = es::slm_gather<uint32_t, 32, 2>(off);
        es::simd<uint32_t, 32> s = signs(sv, g);
        #pragma unroll
        for (int h = 0; h < 2; ++h)
            w.template select<16, 1>(32 * g + 16 * h) = negate(v.template select<16, 1>(16 * h), s.template select<16, 1>(16 * h));
    }
    return w.template bit_cast_view<int8_t>();
}
ESIMD_INLINE es::simd<int8_t, 512> decode_iq3xxs(es::simd<uint32_t, 32> qs, U16 sv) SYCL_ESIMD_FUNCTION {
    es::simd<uint32_t, 128> w;
    auto idx = qs.template bit_cast_view<uint8_t>();
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        es::simd<uint32_t, 32> s = signs(sv, g);
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            U16 off = U16(es::simd<uint8_t, 16>(idx.template select<16, 4>(g / 2 * 64 + g % 2 * 2 + h))) * 4u;
            w.template select<16, 1>(32 * g + 16 * h) = negate(es::slm_gather<uint32_t, 16>(off), s.template select<16, 1>(16 * h));
        }
    }
    return w.template bit_cast_view<int8_t>();
}
// An s2 operand holds K 0..15 of output n in dword n and K 16..31 in dword 16 + n.
ESIMD_INLINE es::simd<int32_t, 32> decode_iq1s(U16 qs, U16 qh) SYCL_ESIMD_FUNCTION {
    U16 c0 = es::slm_gather<uint16_t, 16>(dpd::iq1_packed2b_off<0, 0>(qs, qh));
    U16 c1 = es::slm_gather<uint16_t, 16>(dpd::iq1_packed2b_off<8, 3>(qs, qh));
    U16 c2 = es::slm_gather<uint16_t, 16>(dpd::iq1_packed2b_off<16, 6>(qs, qh));
    U16 c3 = es::slm_gather<uint16_t, 16>(dpd::iq1_packed2b_off<24, 9>(qs, qh));
    es::simd<uint32_t, 32> w;
    w.template select<16, 1>(0) = c0 | (c1 << 16);
    w.template select<16, 1>(16) = c2 | (c3 << 16);
    return w;
}

// ---------------------------------------------------------------------------------------------------------------------
// GEMM
// ---------------------------------------------------------------------------------------------------------------------
// acc[r] += d * x[r] * (w . a[r]) over one 32-K block; c = -1.5 * 2^23 * x.
template <int RC, class W>
ESIMD_INLINE void mac(es::simd<float, RC * 16>& acc, const es::simd<int32_t, 128>& bias, const W& w, es::simd<int32_t, RC * 8>& a,
                      es::simd<float, RC>& x, es::simd<float, RC>& c, es::simd<float, 16>& d) SYCL_ESIMD_FUNCTION {
    constexpr int R = std::min(RC, 8);
    using P = xmx::dpas_argument_type;
    es::simd<int32_t, 16 * R> b0;
    if constexpr (R == 8) b0 = bias;
    else b0 = kBias;
    if constexpr (RC == 12) {   // 8 + 4 rows
        es::simd<float, 128> a8 = acc.template select<128, 1>(0);
        es::simd<float, 64> a4 = acc.template select<64, 1>(128);
        es::simd<int32_t, 64> i8 = a.template select<64, 1>(0);
        es::simd<int32_t, 32> i4 = a.template select<32, 1>(64);
        es::simd<float, 8> x8 = x.template select<8, 1>(0), c8 = c.template select<8, 1>(0);
        es::simd<float, 4> x4 = x.template select<4, 1>(8), c4 = c.template select<4, 1>(8);
        mac<8>(a8, bias, w, i8, x8, c8, d);
        mac<4>(a4, bias, w, i4, x4, c4, d);
        acc.template select<128, 1>(0) = a8;
        acc.template select<64, 1>(128) = a4;
        return;
    }
    #pragma unroll
    for (int i = 0; i < RC / R; ++i) {
        es::simd<int32_t, 8 * R> ai = a.template select<8 * R, 1>(i * 64);
        es::simd<int32_t, 16 * R> s;
        if constexpr (W::length == 32) s = xmx::dpas<8, R, int32_t, int32_t, int32_t, int32_t, P::s2, P::s8>(b0, w, ai);
        else s = xmx::dpas<8, R, int32_t>(b0, w, es::simd<int8_t, 32 * R>(ai.template bit_cast_view<int8_t>()));
        es::simd<float, 16 * R> f = s.template bit_cast_view<float>();
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const int q = i * 8 + r;
            es::simd<float, 16> v = esx::fma<float, 16>(f.template select<16, 1>(r * 16), x.template replicate_w<16, 1>(q),
                                                        c.template replicate_w<16, 1>(q));
            acc.template select<16, 1>(q * 16) = esx::fma<float, 16>(v, d, acc.template select<16, 1>(q * 16));
        }
    }
}

// Block b (256 K) of two weight tiles (gate and up, or two neighbours of down) on the first RC rows of a tile stored with
// ST rows. h0 .. h1 - 1: the 128-K halves to run (not for IQ1_S). ONE_W: IQ2_S masks the activations instead of keeping
// two half-empty weight operands, which frees 8 registers; the bits are the same.
// in: TileRows, TokRows<RC> (then ST = RC) or SlmRows<RC> (then ST = 16).
template <uint32_t WT, int RC, int ST = RC, bool ONE_W = false, class In>
ESIMD_INLINE void block(const uint32_t* const (&t)[2], const In& in, int b,
                        es::simd<float, RC * 16> (&acc)[2], int h0 = 0, int h1 = 2) SYCL_ESIMD_FUNCTION {
    constexpr bool TOK = std::is_same_v<In, TokRows<RC>>;
    static_assert(!TOK || ST == RC);
    constexpr bool SLM = std::is_same_v<In, SlmRows<RC>>;
    constexpr auto al = es::properties{es::alignment<64>};
    const es::simd<int32_t, 128> bias = kBias;
    es::simd<float, 8 * ST> scale;
    es::simd<hf, 16 * (kIs1<WT> ? RC : 1)> sums;
    es::simd<int32_t, 16 * (TOK ? RC : 1)> two;   // TOK: the 64 K of every row that ib is part of
    if constexpr (TOK) {
        #pragma unroll
        for (int r = 0; r < RC; ++r) {
            es::simd<float, 16> aux = es::block_load<float, 16>(reinterpret_cast<const float*>(uint64_t(in.row[r]) + b * kTokBlock + 256), al);
            scale.template select<8, RC>(r) = aux.template select<8, 1>(0);
            if constexpr (kIs1<WT>) sums.template select<16, 1>(r * 16) = aux.template bit_cast_view<hf>().template select<16, 1>(16);
        }
    } else if constexpr (SLM) {
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            es::simd<float, 64> v = es::slm_block_load<float, 64>(in.base + 4096u + k * 256u);
            #pragma unroll
            for (int i = 0; i < 8; ++i) scale.template select<8, 1>(i * 16 + k * 8) = v.template select<8, 8>(i);
        }
    } else {
        scale = es::block_load<float, 8 * ST>(in.scale + b * 8 * ST);
    }
    const auto load_a = [&](int ib, int odd) SYCL_ESIMD_FUNCTION {   // odd = ib & 1, a constant after unrolling
        if constexpr (TOK) {
            es::simd<int32_t, RC * 8> v;
            #pragma unroll
            for (int r = 0; r < RC; ++r) {
                if (!odd)
                    two.template select<16, 1>(r * 16) = es::block_load<int32_t, 16>(
                        reinterpret_cast<const int32_t*>(uint64_t(in.row[r]) + b * kTokBlock + ib * 32), al);
                v.template select<8, 1>(r * 8) = two.template select<8, 1>(r * 16 + odd * 8);
            }
            return v;
        } else if constexpr (SLM) {
            es::simd<int32_t, RC * 8> v;
            v.template select<64, 1>(0) = es::slm_block_load<int32_t, 64>(in.base + ib * 512u);
            if constexpr (RC == 12) v.template select<32, 1>(64) = es::slm_block_load<int32_t, 32>(in.base + ib * 512u + 256u);
            else v.template select<64, 1>(64) = es::slm_block_load<int32_t, 64>(in.base + ib * 512u + 256u);
            return v;
        } else {
            constexpr int N = RC == 12 ? 16 : RC;
            es::simd<int32_t, N * 8> v = es::block_load<int32_t, N * 8>(reinterpret_cast<const int32_t*>(in.x + size_t(b * 8 + ib) * 32 * ST));
            return es::simd<int32_t, RC * 8>(v.template select<RC * 8, 1>(0));
        }
    };
    const auto load_d = [&](const uint32_t* p, size_t hw) SYCL_ESIMD_FUNCTION {
        es::simd<uint16_t, 16> u = load_stream_cached<uint16_t, 16>(reinterpret_cast<const uint16_t*>(p) + hw);
        return es::simd<float, 16>(es::simd<hf, 16>(u.template bit_cast_view<hf>()));
    };
    es::simd<float, 16> d[2];
    if constexpr (kIs1<WT>) {
        // shift: the FP16 VNNI operand 4 d (1 + 2 s) with the sign of the block's 1/8 shift, in blocks (2 p, 2 p + 1).
        es::simd<hf, 32> d4[2];
        es::simd<hf, 256> shift[2];
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            d[p] = load_d(t[p], iq12_moe_dpas::kIq1sOffDHw);
            es::simd<hf, 16> v = es::simd<hf, 16>(d[p] * 4.0f);
            d4[p].template select<16, 2>(0) = v;
            d4[p].template select<16, 2>(1) = v;
            shift[p] = hf(0.0f);
        }
        #pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
            es::simd<uint32_t, 16> qh[2];
            es::simd<uint32_t, 32> qs[2];
            es::simd<uint16_t, 32> mul[2];
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                qh[p] = load_stream_cached<uint32_t, 16>(t[p] + iq12_moe_dpas::kIq1sOffQhDw + pair * 16);
                qs[p] = load_stream_cached<uint32_t, 32>(t[p] + iq12_moe_dpas::kIq1sOffQsDw + pair * 32);
                es::simd<uint16_t, 32> h = qh[p].template bit_cast_view<uint16_t>();
                mul[p] = ((h >> 11) & 14) | 1;   // 1 + 2 * bits 12..14
                es::simd<hf, 32> v = es::simd<hf, 32>(mul[p]) * d4[p];
                es::simd<uint16_t, 32> bits = v.template bit_cast_view<uint16_t>();
                bits ^= h & uint16_t(0x8000);
                shift[p].template select<32, 1>(pair * 32) = bits.template bit_cast_view<hf>();
            }
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                es::simd<int32_t, RC * 8> a = load_a(pair * 2 + j, j);
                es::simd<float, RC> x = scale.template select<RC, 1>((pair * 2 + j) * ST), c = x * -kBiasF;
                #pragma unroll
                for (int p = 0; p < 2; ++p) {
                    es::simd<float, 16> db = d[p] * es::simd<float, 16>(es::simd<uint16_t, 16>(mul[p].template select<16, 2>(j)));
                    U16 h = j ? U16(qh[p] >> 16) : qh[p];
                    mac<RC>(acc[p], bias, decode_iq1s(qs[p].template select<16, 1>(j * 16), h), a, x, c, db);
                }
            }
        }
        if constexpr (SLM) {
            sums.template select<128, 1>(0) = es::slm_block_load<hf, 128>(in.base + 4608u);
            if constexpr (RC == 12) sums.template select<64, 1>(128) = es::slm_block_load<hf, 64>(in.base + 4608u + 256u);
            else sums.template select<128, 1>(128) = es::slm_block_load<hf, 128>(in.base + 4608u + 256u);
        } else if constexpr (!TOK) sums = es::block_load<hf, 16 * RC>(in.sum + b * 16 * ST);
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            if constexpr (RC == 12) {   // 8 + 4 rows
                acc[p].template select<128, 1>(0) = dpd::dsv41_dpas<8>(es::simd<float, 128>(acc[p].template select<128, 1>(0)), shift[p],
                                                                       es::simd<hf, 128>(sums.template select<128, 1>(0)));
                acc[p].template select<64, 1>(128) = dpd::dsv41_dpas<4>(es::simd<float, 64>(acc[p].template select<64, 1>(128)), shift[p],
                                                                        es::simd<hf, 64>(sums.template select<64, 1>(128)));
            } else {
                acc[p] = dpd::dsv41_dpas<RC>(acc[p], shift[p], sums);
            }
        }
    } else if constexpr (kIs2s<WT>) {
        constexpr bool XS = kIs2x<WT>;
        static_assert(!XS || ONE_W);
        constexpr int Q = XS ? 32 : 16;   // index dwords per 32-K block of 16 outputs
        constexpr int H = SLM ? 2 : 4;   // 32-K blocks per weight load; 2 free 8 registers
        es::simd<uint32_t, 32> sc[2], qh[2];
        es::simd<uint32_t, 128> w[ONE_W ? 1 : 2];   // w[i] keeps zeros in the half that is not i
        if constexpr (!ONE_W) w[0] = w[1] = 0u;
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            d[p] = load_d(t[p], XS ? iq12_moe_dpas::kIq2xsOffDHw : iq12_moe_dpas::kIq2sOffDHw) * 0.125f;
            sc[p] = load_stream_cached<uint32_t, 32>(t[p] + (XS ? iq12_moe_dpas::kIq2xsOffScalesDw : iq12_moe_dpas::kIq2sOffScalesDw));
            if constexpr (!XS) qh[p] = load_stream_cached<uint32_t, 32>(t[p] + iq12_moe_dpas::kIq2sOffQhDw);
        }
        #pragma nounroll
        for (int h = h0; h < h1; ++h) {
            es::simd<uint32_t, H * Q> qs[2];
            es::simd<uint32_t, H * 16> sg[2];
            if constexpr (!SLM) {
                #pragma unroll
                for (int p = 0; p < 2; ++p) {
                    qs[p] = load_stream_cached<uint32_t, 4 * Q>(t[p] + h * 4 * Q);
                    if constexpr (!XS) sg[p] = load_stream_cached<uint32_t, 64>(t[p] + iq12_moe_dpas::kIq2sOffSignsDw + h * 64);
                }
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int ib = h * 4 + j;
                if (SLM && j % H == 0) {
                    #pragma unroll
                    for (int p = 0; p < 2; ++p) {
                        qs[p] = load_stream_cached<uint32_t, H * Q>(t[p] + ib * Q);
                        if constexpr (!XS) sg[p] = load_stream_cached<uint32_t, H * 16>(t[p] + iq12_moe_dpas::kIq2sOffSignsDw + ib * 16);
                    }
                }
                es::simd<int32_t, RC * 8> a = load_a(ib, j & 1);
                es::simd<float, RC> x = scale.template select<RC, 1>(ib * ST), c = x * -kBiasF;
                #pragma unroll
                for (int p = 0; p < 2; ++p) {
                    const auto field = [&](es::simd<uint32_t, 32>& f) SYCL_ESIMD_FUNCTION {   // byte j of the half's dwords
                        return U16((U16(f.template select<16, 1>(h * 16)) >> uint32_t(8 * j)) & 255u);
                    };
                    const U16 m = field(sc[p]);
                    U16 hi = 0u;
                    if constexpr (!XS) hi = field(qh[p]);
                    #pragma unroll
                    for (int i = 0; i < 2; ++i) {   // 1 + 2 * the low / high nibble
                        es::simd<float, 16> db = d[p] * es::simd<float, 16>(U16((i ? U16((m >> 3) & 30u) : U16((m & 15u) << 1)) | 1u));
                        if constexpr (ONE_W) {
                            if constexpr (XS) {
                                if (i == 0) decode_iq2xs(w[0], qs[p].template select<Q, 1>(j % H * Q));
                            } else if (i == 0) {
                                decode_iq2s(w[0], qs[p].template select<16, 1>(j % H * 16), sg[p].template select<16, 1>(j % H * 16), hi, 0);
                                decode_iq2s(w[0], qs[p].template select<16, 1>(j % H * 16), sg[p].template select<16, 1>(j % H * 16), hi, 1);
                            }
                            es::simd<int32_t, RC * 8> half = a;   // rows of K 0 .. 15 or K 16 .. 31 only
                            #pragma unroll
                            for (int r = 0; r < RC; ++r) half.template select<4, 1>(r * 8 + 4 * (1 - i)) = 0;
                            mac<RC>(acc[p], bias, es::simd<int8_t, 512>(w[0].template bit_cast_view<int8_t>()), half, x, c, db);
                        } else {
                            decode_iq2s(w[i], qs[p].template select<16, 1>(j % H * 16), sg[p].template select<16, 1>(j % H * 16), hi, i);
                            mac<RC>(acc[p], bias, es::simd<int8_t, 512>(w[i].template bit_cast_view<int8_t>()), a, x, c, db);
                        }
                    }
                }
            }
        }
    } else {
        constexpr bool i2 = kIs2<WT>;
        constexpr int Q = i2 ? 16 : 32;   // index dwords per 32-K block of 16 outputs
        #pragma unroll
        for (int p = 0; p < 2; ++p)
            d[p] = load_d(t[p], i2 ? iq12_moe_dpas::kIq2xxsOffDHw : iq3_moe_dpas::kIq3xxsOffDHw) * (i2 ? 0.125f : 0.25f);
        #pragma nounroll
        for (int h = h0; h < h1; ++h) {
            es::simd<uint32_t, 4 * Q> qs[2];
            es::simd<uint32_t, 64> sv[2];
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                qs[p] = load_stream_cached<uint32_t, 4 * Q>(t[p] + h * 4 * Q);
                sv[p] = load_stream_cached<uint32_t, 64>(
                    t[p] + (i2 ? iq12_moe_dpas::kIq2xxsOffSvDw : iq3_moe_dpas::kIq3xxsOffSvDw) + h * 64);
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int ib = h * 4 + j;
                es::simd<int32_t, RC * 8> a = load_a(ib, j & 1);
                es::simd<float, RC> x = scale.template select<RC, 1>(ib * ST), c = x * -kBiasF;
                #pragma unroll
                for (int p = 0; p < 2; ++p) {
                    U16 s = sv[p].template select<16, 1>(j * 16);
                    es::simd<float, 16> db = d[p] * es::simd<float, 16>(U16((s >> 27) | 1u));   // 1 + 2 * bits 28..31
                    if constexpr (i2) mac<RC>(acc[p], bias, decode_iq2xxs(qs[p].template select<16, 1>(j * 16), s), a, x, c, db);
                    else mac<RC>(acc[p], bias, decode_iq3xxs(qs[p].template select<32, 1>(j * 32), s), a, x, c, db);
                }
            }
        }
    }
}
static_assert(iq12_moe_dpas::kIq2xxsOffQvDw == 0 && iq3_moe_dpas::kIq3xxsOffQsDw == 0 &&
              iq12_moe_dpas::kIq2sOffQsDw == 0 && iq12_moe_dpas::kIq2xsOffQsDw == 0);

// Gate, up and the clamped SwiGLU: act[slot] [2304] FP16, the input of either down kernel.
template <uint32_t WT>
struct GateUpKernel : Props {
    const uint32_t *w_gate, *w_up;
    const uint8_t* rows;
    const uint32_t* lut;
    Meta m;   // row = slot
    hf* act;
    float limit;

    template <int RC>
    ESIMD_INLINE void run(int u, int tile) const SYCL_ESIMD_FUNCTION {
        constexpr size_t dw = dpd::tile_dw<WT>(), nb = kE / 256;
        const int cnt = std::min(m.cnt[u], RC);
        es::simd<int32_t, RC> slots = es::block_load<int32_t, RC>(m.row + size_t(u) * m.stride);
        const size_t off = (size_t(m.exp[u]) * (kFF / 16) + tile) * nb * dw;
        const auto in = tile_rows<RC>(rows + tile_offset(m, u, kE), kE);
        es::simd<float, RC * 16> acc[2];
        acc[0] = 0.0f;
        acc[1] = 0.0f;
        #pragma nounroll
        for (int b = 0; b < int(nb); ++b) {
            const uint32_t* const t[2] = {w_gate + off + b * dw, w_up + off + b * dw};
            block<WT, RC>(t, in, b, acc);
        }
        const es::simd<float, 16> hi = limit, lo = -limit;
        #pragma unroll 1
        for (int c = 0; c < cnt; ++c) {
            es::simd<float, 16> sg = acc[0].template select<16, 1>(c * 16), su = acc[1].template select<16, 1>(c * 16);
            es::simd<float, 16> g = es::min(sg, hi), v = es::min(es::max(su, lo), hi);
            es::simd<float, 16> y = (g / (1.0f + es::exp(-g))) * v;
            es::block_store<hf, 16>(act + size_t(slots[c]) * kFF + tile * 16, es::simd<hf, 16>(es::min(es::max(y, -65504.0f), 65504.0f)));
        }
    }
    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<kSlm<WT>>();
        const int t = int(it.get_local_id(1)), u = int(it.get_group(0)), tile = int(it.get_group(1)) * kWG + t;
        init_slm<WT>(lut, t);
        es::barrier();
        by_rows(m, u, [&]<int RC>() SYCL_ESIMD_FUNCTION { run<RC>(u, tile); });
    }
};
static_assert(kFF / 16 % kWG == 0 && kE / 32 % kWG == 0);

// Columns [32 pair, 32 pair + 32) of a down row: FP32, clamped FP16, or (T = uint8_t, Wave-46A) MXFP8 of that FP16.
template <class T>
ESIMD_INLINE void store_down(T* out, size_t scale_off, size_t slot, int pair, es::simd<float, 32> y) SYCL_ESIMD_FUNCTION {
    if constexpr (std::is_same_v<T, float>) {
        es::block_store<float, 32>(out + slot * kE + pair * 32, y);
    } else {
        const es::simd<hf, 32> h = es::min(es::max(y, -65504.0f), 65504.0f);
        if constexpr (std::is_same_v<T, hf>) es::block_store<hf, 32>(out + slot * kE + pair * 32, h);
        else dpd::mx_store(out, scale_off, slot, kE, pair, h);
    }
}

// Down with the slot weight: out[slot] [5120].
template <uint32_t WT, class T>
struct DownKernel : Props {
    const uint32_t* w;
    const uint8_t* rows;
    const uint32_t* lut;
    Meta m;   // row = slot
    T* out;
    size_t scale_off = 0;   // T = uint8_t

    template <int RC>
    ESIMD_INLINE void run(int u, int pair) const SYCL_ESIMD_FUNCTION {
        constexpr size_t dw = dpd::tile_dw<WT>(), nb = kFF / 256;
        const int cnt = std::min(m.cnt[u], RC);
        es::simd<int32_t, RC> slots = es::block_load<int32_t, RC>(m.row + size_t(u) * m.stride);
        es::simd<float, RC> wts = es::block_load<float, RC>(m.wt + size_t(u) * m.stride);
        const uint32_t* w0 = w + (size_t(m.exp[u]) * (kE / 16) + size_t(pair) * 2) * nb * dw;
        const auto in = tile_rows<RC>(rows + tile_offset(m, u, kFF), kFF);
        es::simd<float, RC * 16> acc[2];
        acc[0] = 0.0f;
        acc[1] = 0.0f;
        #pragma nounroll
        for (int b = 0; b < int(nb); ++b) {
            const uint32_t* const t[2] = {w0 + b * dw, w0 + (nb + b) * dw};
            block<WT, RC>(t, in, b, acc);
        }
        #pragma unroll 1
        for (int c = 0; c < cnt; ++c) {
            es::simd<float, 32> y;
            y.template select<16, 1>(0) = acc[0].template select<16, 1>(c * 16);
            y.template select<16, 1>(16) = acc[1].template select<16, 1>(c * 16);
            y *= float(wts[c]);
            store_down(out, scale_off, size_t(slots[c]), pair, y);
        }
    }
    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<kSlm<WT>>();
        const int t = int(it.get_local_id(1)), u = int(it.get_group(0)), pair = int(it.get_group(1)) * kWG + t;
        init_slm<WT>(lut, t);
        es::barrier();
        by_rows(m, u, [&]<int RC>() SYCL_ESIMD_FUNCTION { run<RC>(u, pair); });
    }
};

// ---------------------------------------------------------------------------------------------------------------------
// Wave-28L: the same passes with K split over P threads
// ---------------------------------------------------------------------------------------------------------------------
inline constexpr int kGroups = 128;   // 16-thread groups that a B70 holds at once; any other number is only slower
inline constexpr int kGuParts = 4, kDnParts = 2;
// Wave-29G (Options::v5, B70_DSV41_MOE_V5): the fused IQ2_S gate / up without a K split (GateUpWideKernel) at 129 .. 300 rows. Cold-DRAM
// ABBA, mean of 8 routings per width: 1.04x .. 1.10x for the pass, 1.025x .. 1.068x for a rank with its down. The sums add up K in
// another order (other last bits), so the choice depends on the format and the rows of the call only, never on the plan of a rank.
// Missed the 1.02x gate or lost: IQ2_XXS gate / up in 2 parts there (1.02x .. 1.04x for the pass, 1.01x .. 1.03x for a rank); IQ1_S
// split above 128 rows (0.98x .. 1.03x); 5 parts in groups of 20 threads (0.96x .. 1.01x); IQ2_S unsplit at 65 .. 128 rows (0.98x at
// 96); every down with 3 parts in groups of 15 (0.95x .. 1.03x, good only at some tile counts), 4 parts (0.91x .. 0.99x), 6 parts in
// groups of 12 (0.93x .. 1.02x) or unsplit above 128 rows (0.97x .. 1.02x).
inline constexpr int kMinRowsV5 = 129, kMaxRowsV5 = 300;
constexpr bool unsplit_wins(uint32_t gu_type, int M) noexcept { return gu_type == GGML_IQ2_S && M >= kMinRowsV5 && M <= kMaxRowsV5; }
static_assert(unsplit_wins(GGML_IQ2_S, 129) && unsplit_wins(GGML_IQ2_S, 300) && !unsplit_wins(GGML_IQ2_S, 128) &&
              !unsplit_wins(GGML_IQ2_S, 301) && !unsplit_wins(GGML_IQ2_XXS, 194) && !unsplit_wins(GGML_IQ1_S, 194));
template <uint32_t WT, int P>
inline constexpr uint32_t kSplitSlm = kSlm<WT> + kWG / P * (P - 1) * 1024;

// Adds the sums of the P parts of a column tile in part 0, in the order of the parts. Contains a group barrier.
template <int RC, int P>
ESIMD_INLINE void fold(es::simd<float, RC * 16> (&acc)[2], int col, int part, uint32_t base) SYCL_ESIMD_FUNCTION {
    constexpr int V = std::min(RC, 4) * 16, C = RC * 16 / V;
    const auto at = [&](int p, int g, int i) SYCL_ESIMD_FUNCTION {
        return base + uint32_t((col * (P - 1) + p - 1) * 2 + g) * 512u + uint32_t(i) * (V * 4u);
    };
    if (part) {
        #pragma unroll
        for (int g = 0; g < 2; ++g)
            #pragma unroll
            for (int i = 0; i < C; ++i)
                es::slm_block_store<float, V>(at(part, g, i), es::simd<float, V>(acc[g].template select<V, 1>(i * V)));
    }
    es::barrier();
    if (part) return;
    #pragma unroll
    for (int p = 1; p < P; ++p)
        #pragma unroll
        for (int g = 0; g < 2; ++g)
            #pragma unroll
            for (int i = 0; i < C; ++i) acc[g].template select<V, 1>(i * V) += es::slm_block_load<float, V>(at(p, g, i));
}
// Runs f<RC, ST>(tile, column, column in the group, part) for every unit (tile, kWG / P columns) of this group. The plan has
// no tiles of 16 rows; those of 8 come first, so that the last units are short.
template <uint32_t WT, int P, class F>
ESIMD_INLINE void split_units(sycl::nd_item<1> it, const uint32_t* lut, const Meta& m, int n, int cols, F f) SYCL_ESIMD_FUNCTION {
    const int t = int(it.get_local_id(0)), per = cols * P / kWG, total = n * per;
    init_slm<WT>(lut, t);
    es::barrier();
    const int n8 = n - m.n4;
    #pragma nounroll
    for (int i = int(it.get_group(0)); i < total; i += kGroups) {
        const int g = i / per, u = g < n8 ? m.n4 + g : g - n8;
        const int c = t / P, part = t % P, col = i % per * (kWG / P) + c;
        if (u < m.n4) {   // the skipped rows are empty, so the others keep their bits
            const int cnt = m.cnt[u];
            if (cnt == 1) f.template operator()<1, 4>(u, col, c, part);
            else if (cnt == 2) f.template operator()<2, 4>(u, col, c, part);
            else f.template operator()<4, 4>(u, col, c, part);
        } else {
            f.template operator()<8, 8>(u, col, c, part);
        }
        if (i + kGroups < total) es::barrier();   // part 0 has read the sums of the others
    }
}

// The clamped SwiGLU as FP16. ExactClamp=false (v4/fuse): a NaN in either sum stays a NaN and g < -88 -> 0.
// ExactClamp=true (Wave-29F TOK wide): matches GateUpKernel's exact clamp/NaN semantics unconditionally.
template <bool ExactClamp = false>
ESIMD_INLINE es::simd<hf, 16> swiglu(es::simd<float, 16> sg, es::simd<float, 16> su, float limit) SYCL_ESIMD_FUNCTION {
    const es::simd<float, 16> hi = limit, lo = -limit;
    if constexpr (ExactClamp) {
        es::simd<float, 16> g = es::min(sg, hi), v = es::min(es::max(su, lo), hi);
        es::simd<float, 16> y = (g / (1.0f + es::exp(-g))) * v;
        return es::simd<hf, 16>(es::min(es::max(y, -65504.0f), 65504.0f));
    } else {
        const auto bad = ((sg.template bit_cast_view<uint32_t>() & 0x7fffffffu) > 0x7f800000u) |
                         ((su.template bit_cast_view<uint32_t>() & 0x7fffffffu) > 0x7f800000u);
        es::simd<float, 16> g = es::min(sg, hi), v = es::min(es::max(su, lo), hi);
        g.merge(0.0f, g < -88.0f);   // -Inf / (1 + Inf) would be a NaN
        es::simd<float, 16> y = (g / (1.0f + es::exp(-g))) * v;
        es::simd<hf, 16> h = es::simd<hf, 16>(es::min(es::max(y, -65504.0f), 65504.0f));
        es::simd<uint16_t, 16> bits = h.template bit_cast_view<uint16_t>();
        bits.merge(uint16_t(0x7e00), bad);
        return bits.template bit_cast_view<hf>();
    }
}

// SwiGLU of column tile "tile" and, with its neighbour tile ^ 1 (the same 32-K block of the down pass), what QuantKernel
// makes of it: the odd thread of a pair hands its half over in the 512 bytes of SLM at slot, the even one rounds and
// stores. Split into stage / unconditional barrier / emit so all threads in a work-group share a single textual barrier.
// A block with a NaN gets the scale NaN and zeros; a block below 1e-30 and every row past cnt become zero.
template <int RC, bool ExactClamp = false>
ESIMD_INLINE es::simd<hf, RC * 16> quant_act_stage(es::simd<float, RC * 16> (&acc)[2], int tile, float limit,
                                                   uint32_t slot) SYCL_ESIMD_FUNCTION {
    constexpr int N = RC * 16, B = std::min(N, RC == 12 ? 64 : 128);
    es::simd<hf, N> y;
    #pragma unroll
    for (int c = 0; c < RC; ++c)
        y.template select<16, 1>(c * 16) =
            swiglu<ExactClamp>(acc[0].template select<16, 1>(c * 16), acc[1].template select<16, 1>(c * 16), limit);
    if (tile & 1) {
        #pragma unroll
        for (int i = 0; i < N; i += B) es::slm_block_store<hf, B>(slot + i * 2, es::simd<hf, B>(y.template select<B, 1>(i)));
    }
    return y;
}

template <int RC, int ST>
ESIMD_INLINE void quant_act_emit(es::simd<hf, RC * 16>& y, const TileRows<int8_t>& t, int tile, int cnt,
                                 uint32_t slot) SYCL_ESIMD_FUNCTION {
    constexpr int N = RC * 16, B = std::min(N, RC == 12 ? 64 : 128);
    if (tile & 1) return;
    es::simd<hf, N> z;
    #pragma unroll
    for (int i = 0; i < N; i += B) z.template select<B, 1>(i) = es::slm_block_load<hf, B>(slot + i * 2);
    es::simd<int8_t, 32 * ST> q = int8_t(0);
    es::simd<float, ST> scale = 0.0f;
    #pragma unroll 1
    for (int c = 0; c < cnt; ++c) {
        es::simd<hf, 32> v;
        v.template select<16, 1>(0) = y.template select<16, 1>(c * 16);
        v.template select<16, 1>(16) = z.template select<16, 1>(c * 16);
        es::simd<uint16_t, 32> a = v.template bit_cast_view<uint16_t>();
        a &= uint16_t(0x7fff);
        const uint16_t top = es::hmax<uint16_t>(a);
        es::simd<uint16_t, 1> cap = std::min(top, uint16_t(0x7bff));   // 65504
        const float mag = es::simd<float, 1>(es::simd<hf, 1>(cap.template bit_cast_view<hf>()))[0];
        const float s = sycl::bit_cast<float>(sycl::bit_cast<uint32_t>(mag * (1.0f / 127.0f)) & ~3u);
        if (top > 0x7c00) {
            scale.template select<1, 1>(c) = sycl::bit_cast<float>(0x7fc00000u);
        } else if (!(mag < 1e-30f)) {
            scale.template select<1, 1>(c) = s;
            const es::simd<float, 1> inv = 1.0f / es::simd<float, 1>(s);
            es::simd<float, 32> f = es::simd<float, 32>(v);
            f = esx::fma<float, 32>(f, es::simd<float, 32>(float(inv[0])), es::simd<float, 32>(kBiasF));
            f = es::min(es::max(f, es::simd<float, 32>(kBiasF - 127.0f)), es::simd<float, 32>(kBiasF + 127.0f));
            q.template select<32, 1>(c * 32) = f.template bit_cast_view<int8_t>().template select<32, 4>(0);
        }
    }
    es::block_store<int8_t, 32 * ST>(t.x + size_t(tile / 2) * 32 * ST, q);
    es::block_store<float, ST>(t.scale + size_t(tile / 2) * ST, scale);
}

template <int RC, int ST, bool ExactClamp = false>
ESIMD_INLINE void quant_act(es::simd<float, RC * 16> (&acc)[2], const TileRows<int8_t>& t, int tile, int cnt, float limit,
                            uint32_t slot) SYCL_ESIMD_FUNCTION {
    auto y = quant_act_stage<RC, ExactClamp>(acc, tile, limit, slot);
    es::barrier();
    quant_act_emit<RC, ST>(y, t, tile, cnt, slot);
}

// fold<RC, P> and then quant_act in part 0. The halves pass through the fold area of the odd column, which only that thread
// has read; split_units has a barrier before the next unit writes there. Single unconditional barrier for all threads.
template <int RC, int ST, int P>
ESIMD_INLINE void fold_quant_act(es::simd<float, RC * 16> (&acc)[2], const TileRows<int8_t>& t, int tile, int cnt, float limit,
                                 int col, int part, uint32_t base) SYCL_ESIMD_FUNCTION {
    static_assert(RC * 16 * sizeof(hf) <= 1024 && P > 1 && kWG / P % 2 == 0);
    fold<RC, P>(acc, col, part, base);
    const uint32_t slot = base + uint32_t((col | 1) * (P - 1)) * 1024u;
    es::simd<hf, RC * 16> y;
    if (!part) y = quant_act_stage<RC>(acc, tile, limit, slot);
    es::barrier();
    if (!part) quant_act_emit<RC, ST>(y, t, tile, cnt, slot);
}

// FUSE: act is the 8-bit rows of the down pass, and ws.d_act_hf is not written. TOK: rows are the token rows of ExportKernel.
template <uint32_t WT, bool FUSE = false, bool TOK = false>
struct GateUpSplitKernel : Props {
    static_assert(FUSE || !TOK);
    const uint32_t *w_gate, *w_up;
    const uint8_t* rows;
    const uint32_t* lut;
    Meta m;   // row = token if TOK, else slot (not read if FUSE)
    std::conditional_t<FUSE, uint8_t, hf>* act;
    float limit;
    int n;    // tiles

    template <int RC, int ST>
    ESIMD_INLINE void run(int u, int tile, int col, int part) const SYCL_ESIMD_FUNCTION {
        constexpr size_t dw = dpd::tile_dw<WT>(), nb = kE / 256;
        constexpr int per = int(nb) / kGuParts;
        static_assert(nb % kGuParts == 0);
        const int cnt = std::min(m.cnt[u], RC);
        const size_t off = (size_t(m.exp[u]) * (kFF / 16) + tile) * nb * dw;
        const auto in = [&]() SYCL_ESIMD_FUNCTION {
            if constexpr (TOK) return tok_tile<RC>(rows, m, u, cnt);
            else return tile_rows<ST>(rows + tile_offset(m, u, kE), kE);
        }();
        es::simd<float, RC * 16> acc[2];
        acc[0] = 0.0f;
        acc[1] = 0.0f;
        #pragma nounroll
        for (int b = part * per; b < (part + 1) * per; ++b) {
            const uint32_t* const t[2] = {w_gate + off + b * dw, w_up + off + b * dw};
            block<WT, RC, TOK ? RC : ST, true>(t, in, b, acc);
        }
        if constexpr (FUSE) {
            fold_quant_act<RC, ST, kGuParts>(acc, tile_rows<ST>(act + tile_offset(m, u, kFF), kFF), tile, cnt, limit, col, part,
                                             kSlm<WT>);
        } else {
            fold<RC, kGuParts>(acc, col, part, kSlm<WT>);
            if (part) return;
            es::simd<int32_t, RC> slots = es::block_load<int32_t, RC>(m.row + size_t(u) * m.stride);
            const es::simd<float, 16> hi = limit, lo = -limit;
            #pragma unroll 1
            for (int c = 0; c < cnt; ++c) {
                es::simd<float, 16> sg = acc[0].template select<16, 1>(c * 16), su = acc[1].template select<16, 1>(c * 16);
                es::simd<float, 16> g = es::min(sg, hi), v = es::min(es::max(su, lo), hi);
                es::simd<float, 16> y = (g / (1.0f + es::exp(-g))) * v;
                es::block_store<hf, 16>(act + size_t(slots[c]) * kFF + tile * 16, es::simd<hf, 16>(es::min(es::max(y, -65504.0f), 65504.0f)));
            }
        }
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<kSplitSlm<WT, kGuParts>>();
        split_units<WT, kGuParts>(it, lut, m, n, kFF / 16,
            [&]<int RC, int ST>(int u, int tile, int col, int part) SYCL_ESIMD_FUNCTION { run<RC, ST>(u, tile, col, part); });
    }
};
static_assert(kFF / 16 * kGuParts % kWG == 0 && kE / 32 * kDnParts % kWG == 0);

template <uint32_t WT, class T>
struct DownSplitKernel : Props {
    const uint32_t* w;
    const uint8_t* rows;
    const uint32_t* lut;
    Meta m;   // row = slot
    T* out;
    int n;    // tiles
    size_t scale_off = 0;   // T = uint8_t

    template <int RC, int ST>
    ESIMD_INLINE void run(int u, int pair, int col, int part) const SYCL_ESIMD_FUNCTION {
        constexpr size_t dw = dpd::tile_dw<WT>(), nb = kFF / 256;
        constexpr int per = int(2 * nb) / kDnParts;   // 128-K halves
        static_assert(!kIs1<WT> && 2 * nb % kDnParts == 0);
        const int cnt = std::min(m.cnt[u], RC);
        es::simd<int32_t, RC> slots = es::block_load<int32_t, RC>(m.row + size_t(u) * m.stride);
        es::simd<float, RC> wts = es::block_load<float, RC>(m.wt + size_t(u) * m.stride);
        const uint32_t* w0 = w + (size_t(m.exp[u]) * (kE / 16) + size_t(pair) * 2) * nb * dw;
        const auto in = tile_rows<ST>(rows + tile_offset(m, u, kFF), kFF);
        es::simd<float, RC * 16> acc[2];
        acc[0] = 0.0f;
        acc[1] = 0.0f;
        const int s0 = part * per, s1 = s0 + per;
        #pragma nounroll
        for (int b = s0 / 2; b < (s1 + 1) / 2; ++b) {
            const uint32_t* const t[2] = {w0 + b * dw, w0 + (nb + b) * dw};
            block<WT, RC, ST, true>(t, in, b, acc, std::max(s0 - 2 * b, 0), std::min(s1 - 2 * b, 2));
        }
        fold<RC, kDnParts>(acc, col, part, kSlm<WT>);
        if (part) return;
        #pragma unroll 1
        for (int c = 0; c < cnt; ++c) {
            es::simd<float, 32> y;
            y.template select<16, 1>(0) = acc[0].template select<16, 1>(c * 16);
            y.template select<16, 1>(16) = acc[1].template select<16, 1>(c * 16);
            y *= float(wts[c]);
            store_down(out, scale_off, size_t(slots[c]), pair, y);
        }
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<kSplitSlm<WT, kDnParts>>();
        split_units<WT, kDnParts>(it, lut, m, n, kE / 32,
            [&]<int RC, int ST>(int u, int pair, int col, int part) SYCL_ESIMD_FUNCTION { run<RC, ST>(u, pair, col, part); });
    }
};
inline constexpr size_t split_units_count(int n, int cols, int parts) noexcept { return size_t(n) * size_t(cols * parts / kWG); }
inline sycl::nd_range<1> split_range(int n, int cols, int parts) {
    return {std::min(size_t(kGroups), split_units_count(n, cols, parts)) * kWG, size_t(kWG)};
}

// ---------------------------------------------------------------------------------------------------------------------
// Wave-28N: plans with tiles of 16 rows
// ---------------------------------------------------------------------------------------------------------------------
// Runs f<RC, ST>(tile, column) for the units (tile, 16 columns) of this group, tall tiles first. TALL = false: the plan has
// no tiles of 16 rows.
template <uint32_t WT, bool TALL = true, class F>
ESIMD_INLINE void wide_units(sycl::nd_item<1> it, const uint32_t* lut, const Meta& m, int n, int cols, F f) SYCL_ESIMD_FUNCTION {
    const int t = int(it.get_local_id(0)), per = cols / kWG, total = n * per;
    init_slm<WT>(lut, t);
    es::barrier();
    const int n16 = n - m.n8, n8 = n - m.n4;
    #pragma nounroll
    for (int i = int(it.get_group(0)); i < total; i += kGroups) {
        const int g = i / per, col = i % per * kWG + t;
        const int u = g < n16 ? m.n8 + g : g < n8 ? m.n4 + g - n16 : g - n8;
        if constexpr (TALL) {
            if (u >= m.n8) {
                if (m.cnt[u] <= 12) f.template operator()<12, 16>(u, col);   // the skipped rows are empty
                else f.template operator()<16, 16>(u, col);
            } else if (u >= m.n4) {
                f.template operator()<8, 8>(u, col);
            } else {
                const int cnt = m.cnt[u];
                if (cnt == 1) f.template operator()<1, 4>(u, col);
                else if (cnt == 2) f.template operator()<2, 4>(u, col);
                else f.template operator()<4, 4>(u, col);
            }
        } else if (u >= m.n4) {
            f.template operator()<8, 8>(u, col);
        } else {
            const int cnt = m.cnt[u];
            if (cnt == 1) f.template operator()<1, 4>(u, col);
            else if (cnt == 2) f.template operator()<2, 4>(u, col);
            else f.template operator()<4, 4>(u, col);
        }
        if (i + kGroups < total) es::barrier();   // the SLM slots of quant_act are free again
    }
}

// Gate, up, SwiGLU and the 8-bit rows of the down pass; ws.d_act_hf is not written. It adds up K in the order of GateUpKernel.
// TOK (Wave-29F): rows are the token rows of ExportKernel and m.row the tokens. TALL (Wave-29K for TOK): the plan has tiles of 16 rows.
// IQ2_S (Wave-29G) stands in for GateUpSplitKernel without tiles of 16 rows and has its NaN rules there; with such tiles it stands
// in for GateUpKernel and has those.
template <uint32_t WT, bool TOK = false, bool TALL = !TOK && WT != GGML_IQ2_S>
struct GateUpWideKernel : Props {
    static constexpr bool CLAMP = TOK && (WT == GGML_IQ1_S || (TALL && WT == GGML_IQ2_S));
    const uint32_t *w_gate, *w_up;
    const uint8_t* rows;
    const uint32_t* lut;
    Meta m;
    uint8_t* act_rows;
    float limit;
    int n;    // tiles

    static constexpr int kStep = 2;   // blocks per barrier
    template <int RC, int ST>
    ESIMD_INLINE void run(int u, int tile) const SYCL_ESIMD_FUNCTION {
        constexpr size_t dw = dpd::tile_dw<WT>(), nb = kE / 256;
        const size_t off = (size_t(m.exp[u]) * (kFF / 16) + tile) * nb * dw;
        es::simd<float, RC * 16> acc[2];
        acc[0] = 0.0f;
        acc[1] = 0.0f;
        if constexpr (TOK && TALL && ST == 16) {
            const int me = tile % kWG;
            const uint8_t* const mine = rows + size_t(m.row[size_t(u) * m.stride + (me < m.cnt[u] ? me : 0)]) * kTokRow;
            // Two buffers: the one written now was read before the barrier of the last round.
            #pragma nounroll
            for (int b = 0; b < int(nb); b += kStep) {
                const uint32_t base = kSlm<WT> + kWG / 2 * 512 + uint32_t(b / kStep & 1) * (kStep * kStage);
                #pragma unroll
                for (int i = 0; i < kStep; ++i) stage_row(mine + (b + i) * kTokBlock, base + i * kStage, me);
                es::barrier();
                #pragma nounroll
                for (int i = 0; i < kStep; ++i) {
                    const uint32_t* const t[2] = {w_gate + off + (b + i) * dw, w_up + off + (b + i) * dw};
                    block<WT, RC, ST, true>(t, SlmRows<RC>{base + i * kStage}, b + i, acc);
                }
            }
        } else {
            const auto in = [&]() SYCL_ESIMD_FUNCTION {
                if constexpr (TOK) return tok_tile<RC>(rows, m, u, std::min(m.cnt[u], RC));
                else return tile_rows<ST>(rows + tile_offset(m, u, kE), kE);
            }();
            #pragma nounroll
            for (int b = 0; b < int(nb); ++b) {
                const uint32_t* const t[2] = {w_gate + off + b * dw, w_up + off + b * dw};
                block<WT, RC, TOK ? RC : ST, true>(t, in, b, acc);
            }
        }
        quant_act<RC, ST, CLAMP>(acc, tile_rows<ST>(act_rows + tile_offset(m, u, kFF), kFF), tile, std::min(m.cnt[u], RC), limit,
                               kSlm<WT> + uint32_t(tile % kWG / 2) * 512u);
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<kSlm<WT> + kWG / 2 * 512 + (TOK && TALL ? 2 * kStep * kStage : 0)>();
        wide_units<WT, TALL>(it, lut, m, n, kFF / 16, [&]<int RC, int ST>(int u, int tile) SYCL_ESIMD_FUNCTION { run<RC, ST>(u, tile); });
    }
};

template <uint32_t WT, class T>
struct DownWideKernel : Props {
    const uint32_t* w;
    const uint8_t* rows;
    const uint32_t* lut;
    Meta m;   // row = slot
    T* out;
    int n;    // tiles
    size_t scale_off = 0;   // T = uint8_t

    template <int RC, int ST>
    ESIMD_INLINE void run(int u, int pair) const SYCL_ESIMD_FUNCTION {
        constexpr size_t dw = dpd::tile_dw<WT>(), nb = kFF / 256;
        const int cnt = std::min(m.cnt[u], RC);
        es::simd<int32_t, ST> slots = es::block_load<int32_t, ST>(m.row + size_t(u) * m.stride);
        es::simd<float, ST> wts = es::block_load<float, ST>(m.wt + size_t(u) * m.stride);
        const uint32_t* w0 = w + (size_t(m.exp[u]) * (kE / 16) + size_t(pair) * 2) * nb * dw;
        const auto in = tile_rows<ST>(rows + tile_offset(m, u, kFF), kFF);
        es::simd<float, RC * 16> acc[2];
        acc[0] = 0.0f;
        acc[1] = 0.0f;
        #pragma nounroll
        for (int b = 0; b < int(nb); ++b) {
            const uint32_t* const t[2] = {w0 + b * dw, w0 + (nb + b) * dw};
            block<WT, RC, ST, true>(t, in, b, acc);
        }
        #pragma unroll 1
        for (int c = 0; c < cnt; ++c) {
            es::simd<float, 32> y;
            y.template select<16, 1>(0) = acc[0].template select<16, 1>(c * 16);
            y.template select<16, 1>(16) = acc[1].template select<16, 1>(c * 16);
            y *= float(wts[c]);
            store_down(out, scale_off, size_t(slots[c]), pair, y);
        }
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<kSlm<WT>>();
        wide_units<WT>(it, lut, m, n, kE / 32, [&]<int RC, int ST>(int u, int pair) SYCL_ESIMD_FUNCTION { run<RC, ST>(u, pair); });
    }
};

// ---------------------------------------------------------------------------------------------------------------------
// The FP16 pass next to an INT8 one: the shipped kernels and choices of launch_dsv41_routed_moe_dpas_prepared for
// M >= 17 with SLM A (Wave-20W down, no opt-in GateUp variant; see fp16_partner_ok).
// ---------------------------------------------------------------------------------------------------------------------
inline bool fp16_partner_ok(const dp::Dsv41MoeDpasWorkspace& ws, bool use_slm_a) noexcept {
    return use_slm_a && ws.packed_lut && ws.w20w_fast_pf && !ws.w21a_gu_nt2 && ws.s32_bw == 0;
}
template <class F>
inline void fp16_buckets(const dp::Dsv41MoEDpasPreparedPlan& p, bool rc4, F f) {
    const int n4 = rc4 ? p.n_tiles_le4 : 0, n8 = p.n_tiles - p.n_tiles_9to16;
    if (n4) f.template operator()<4>(0, n4);
    if (n8 > n4) f.template operator()<8>(n4, n8 - n4);
    if (p.n_tiles > n8) f.template operator()<16>(n8, p.n_tiles - n8);
}
template <uint32_t WT>
inline bool fp16_wg16(const dp::Dsv41MoeDpasWorkspace& ws, int M) {
    return ws.wgn16 && (M == 512 || (ws.m16_all && M == 256)) && (WT == GGML_IQ1_M || (dp::m16_all_wgn16<WT>() && ws.m16_all));
}
inline void fp16_gate_up(sycl::queue& q, uint32_t type, const uint8_t* wg, const uint8_t* wu, const hf* x, const Meta& tok,
                         const Meta& slot, const dp::Dsv41MoEDpasPreparedPlan& p, float limit,
                         const dp::Dsv41MoeDpasWorkspace& ws, bool rc4) {
    dpd::dispatch_dsv41_type(type, [&]<uint32_t WT>() {
        constexpr bool P = dp::is_iq1(WT);
        fp16_buckets(p, rc4, [&]<int RC>(int first, int count) {
            const auto go = [&]<int WN>() {
                using Kr = dpd::EsimdDsv41GateUpDpasKernel<WT, false, RC, true, P, WN>;
                const size_t groups = (size_t(kFF / 16) + WN - 1) / WN;
                ::b70::prof_emit(q.parallel_for(
                    sycl::nd_range<2>({size_t(count), groups * WN}, {1, size_t(WN)}),
                    Kr{reinterpret_cast<const uint32_t*>(wg), reinterpret_cast<const uint32_t*>(wu), x,
                       P ? ws.d_packed2b : ws.lut_for<WT>(), tok.exp, tok.cnt, tok.row, slot.row, p.gu_inl, ws.d_act_hf,
                       nullptr, size_t(kE / 256) * dpd::block_bytes(WT) * kFF / 4, kFF, kE, limit, first, tok.stride}));
            };
            if constexpr (RC == 16 && (WT == GGML_IQ1_M || dp::m16_all_wgn16<WT>()))
                if (fp16_wg16<WT>(ws, p.M)) return go.template operator()<16>();
            go.template operator()<8>();
        });
    });
}
inline void fp16_down(sycl::queue& q, uint32_t type, const uint8_t* w, const Meta& slot, const dp::Dsv41MoEDpasPreparedPlan& p,
                      const dp::Dsv41MoeDpasWorkspace& ws, bool rc4, float* out, hf* out_hf) {
    dpd::dispatch_dsv41_type(type, [&]<uint32_t WT>() {
        constexpr bool P = dp::is_iq1(WT);
        fp16_buckets(p, rc4, [&]<int RC>(int first, int count) {
            const auto go = [&]<bool HALF, int WN>() {
                using Kr = dpd::EsimdDsv41DownScaleDpasKernel<WT, RC, true, P, 2, HALF, WN>;
                const size_t groups = (size_t(kE / 32) + WN - 1) / WN;
                ::b70::prof_emit(q.parallel_for(
                    sycl::nd_range<2>({size_t(count), groups * WN}, {1, size_t(WN)}),
                    Kr{reinterpret_cast<const uint32_t*>(w), ws.d_act_hf, P ? ws.d_packed2b : ws.lut_for<WT>(), slot.exp,
                       slot.cnt, slot.row, slot.wt, p.dn_inl, out, size_t(kFF / 256) * dpd::block_bytes(WT) * kE / 4, kE, kFF,
                       first, slot.stride, out_hf}));
            };
            if constexpr (RC == 16 && (WT == GGML_IQ1_M || dp::m16_all_wgn16<WT>()))
                if (fp16_wg16<WT>(ws, p.M))
                    return out_hf ? go.template operator()<true, 16>() : go.template operator()<false, 16>();
            if (out_hf) go.template operator()<true, 8>();
            else go.template operator()<false, 8>();
        });
    });
}

// ---------------------------------------------------------------------------------------------------------------------
// Launcher
// ---------------------------------------------------------------------------------------------------------------------
// Card-4 cold-DRAM ABBA, about M hits per rank. Below 48 rows an IQ2_XXS pass is 0.91x .. 1.04x, so it stays FP16; IQ1_S
// gate / up and IQ3_XXS down win from 17 rows on.
// IQ2_S (Wave-28F, only with iq2s): gate / up 1.01x .. 1.45x from 17 rows, down 0.99x at 17 and 1.05x .. 1.17x from 20.
inline constexpr int kMinRowsIq2 = 48, kMinRowsIq2sDown = 20;
// With v2 (Wave-28L) every one of these passes wins from 17 rows on.
inline bool gate_up_wins(uint32_t type, int M, bool iq2s, bool v2) noexcept {
    return (type == GGML_IQ1_S && M >= kMinRows) || (type == GGML_IQ2_XXS && M >= (v2 ? kMinRows : kMinRowsIq2)) ||
           (iq2s && type == GGML_IQ2_S && M >= kMinRows);
}
// IQ2_XS (v3): a whole IQ1_S / IQ2_XS layer against its FP16 down, 1.04x .. 1.09x at 17 .. 128 rows and about 1.02x above.
// Wave-28R measured the latter again: 1.02x .. 1.03x at 160 .. 300 rows, so v4 goes on to the last plans without 16-row tiles.
inline constexpr int kMaxRowsIq2xsDown = 128, kMaxRowsIq2xsDownV4 = 300, kMaxRowsIq2xsDownM512 = 512;
inline bool down_wins(uint32_t type, int M, bool iq2s, bool v2, bool v3, bool v4, bool m512 = false) noexcept {
    const int xs_max = v4 ? (m512 ? kMaxRowsIq2xsDownM512 : kMaxRowsIq2xsDownV4) : kMaxRowsIq2xsDown;
    return (v3 && iq2s && type == GGML_IQ2_XS && M >= kMinRows && M <= xs_max) ||
           (type == GGML_IQ3_XXS && M >= kMinRows) || (type == GGML_IQ2_XXS && M >= (v2 ? kMinRows : kMinRowsIq2)) ||
           (iq2s && type == GGML_IQ2_S && M >= (v2 ? kMinRows : kMinRowsIq2sDown));
}
// Which INT8 passes run the split kernels. With tiles of 16 rows (512-row prefill) they measured 0.94x .. 1.06x, IQ1_S gate /
// up at 274 rows 0.96x, so those keep the Wave-28C / 28F kernels.
inline bool split_wins(uint32_t type, const dp::Dsv41MoEDpasPreparedPlan& p) noexcept {
    return p.n_tiles_9to16 == 0 && (type != GGML_IQ1_S || p.M <= 128);
}
// v3 with tiles of 16 rows and both passes INT8: 1.04x .. 1.08x at 384 .. 512 rows, with the bits of v2. IQ2_S and IQ1_S gate /
// up measured 0.99x .. 1.03x and stay with v2, as do the plans without such tiles, where the same fusion gave 0.99x .. 1.02x:
// they already read close to the DRAM limit.
inline bool wide_wins(uint32_t gu_type, const dp::Dsv41MoEDpasPreparedPlan& p) noexcept {
    return p.n_tiles_9to16 > 0 && gu_type == GGML_IQ2_XXS;
}
// v4, both passes INT8: SwiGLU and the rounding of the down rows inside the split gate / up, with the finite bits of v3.
// Covers all 40 layers (IQ1_S 1.010-1.018x, IQ2_XXS/IQ2_S 1.005-1.009x) and eliminates all 18,560 QuantKernel<hf,false> launches at s32.
inline bool fuse_wins(uint32_t gu_type, const dp::Dsv41MoEDpasPreparedPlan& p) noexcept {
    return split_wins(gu_type, p);
}

inline bool iq2xs_m512_enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("B70_DSV41_IQ2XS_M512");
        return !(v && v[0] == '0' && v[1] == '\0');
    }();
    return on;
}

inline bool iq2xxs_tok512_enabled() noexcept {
#if defined(B70_XE_LPG) || defined(B70_SHARED_HOST_ONLY)
    return false;
#else
    static const bool on = [] {
        const char* v = std::getenv("B70_DSV41_IQ2XXS_TOK512");
        return !(v && v[0] == '0' && v[1] == '\0');
    }();
    return on;
#endif
}

struct Options {
    bool v2 = true;               // Wave-28L kernels and gates; false: Wave-28F
    bool v3 = true;               // Wave-28N on top of v2
    bool v4 = true;               // Wave-28R on top of v3
    bool v5 = true;               // Wave-29G on top of v4: unsplit_wins
    bool allow_gate_up = true;    // false keeps that pass FP16
    bool allow_down = true;
    bool tok300 = true;           // Wave-29F: token rows up to 300 rows for every gate / up format; false: 128 for IQ1_S and IQ2_S
    bool tok512 = true;           // Wave-29K, on top of tok300: tok_tall_wins
    bool iq2xs_m512 = iq2xs_m512_enabled();  // Wave-43B: tall IQ2_XS down and M=301..512; exact-0 rollback
    bool iq2xxs_tok512 = iq2xxs_tok512_enabled();  // Wave-47B: tall IQ2_XXS token rows and M=301..512; exact-0 rollback
    const uint8_t* tok_rows = nullptr;   // Wave-28Z: [M, kTokRow] of ExportKernel, read instead of x / x_hf
    dsv41_ep::EpMxRows mx{};      // Wave-46A: the hit rows as MXFP8 instead of out_hf, which is then scratch for as many FP16 rows
};
// Card-4 cold-DRAM ABBA of a rank pass on token rows against QuantKernel, without the shorter peer copy: IQ1_S 1.02x .. 1.04x at
// 17 .. 128 rows, IQ2_XXS 1.02x to 64 and 1.00x at 300, IQ2_S 0.98x .. 1.00x at every width. The copy saves 3840 B per row.
// Wave-29F (B70_DSV41_TOK_ROWS_300): the same up to 300 rows for IQ1_S, 1.02x .. 1.05x from 129 rows on in GateUpWideKernel, and for
// IQ2_S, 0.975x .. 0.996x there, which counts on the shorter copy.
inline constexpr int kMaxRowsTok = 128, kMaxRowsTokAll = 300, kMaxRowsTok512 = 512;
// Wave-29K (B70_DSV41_TOK_ROWS_512): 301 .. 512 rows and the plans with tiles of 16 rows, in GateUpWideKernel<WT, true, true>. Cold
// DRAM, 43 experts, without the peer copy: IQ1_S 1.05x .. 1.07x, IQ2_S 1.03x .. 1.05x. Wave-47B adds IQ2_XXS under its exact-0 switch.
inline bool tok_tall_wins(uint32_t gu_type, const Options& o) noexcept {
    return o.tok300 && o.tok512 &&
           (gu_type == GGML_IQ1_S || gu_type == GGML_IQ2_S || (o.iq2xxs_tok512 && gu_type == GGML_IQ2_XXS));
}
inline int tok_max_rows(uint32_t gu_type, const Options& o) noexcept {
    return tok_tall_wins(gu_type, o) ? kMaxRowsTok512 : o.tok300 || gu_type == GGML_IQ2_XXS ? kMaxRowsTokAll : kMaxRowsTok;
}
// Formats and rows that can run on token rows; the plan decides the rest. With iq2xs_m512 (Wave-43B), IQ2_XS down extends
// to 512 rows and uses DownWideKernel for 16-row tile plans above 300 rows; otherwise it ends at 300 rows (down_wins).
inline bool tok_formats(uint32_t gu_type, uint32_t dn_type, int M, bool iq2s, const Options& o) noexcept {
    return o.v2 && o.v3 && o.v4 && o.allow_gate_up && o.allow_down && gate_up_wins(gu_type, M, iq2s, true) &&
           down_wins(dn_type, M, iq2s, true, true, true, o.iq2xs_m512) && M <= tok_max_rows(gu_type, o);
}
static_assert(kMaxRowsIq2xsDownV4 <= kMaxRowsTokAll && kMaxRowsIq2xsDownM512 == kMaxRowsTok512);
// Whether the plan of a rank runs on token rows; otherwise try_launch declines them and the rank needs its FP16 rows.
// With iq2xs_m512, IQ2_XS down supports 16-row tiles above 300 rows via DownWideKernel. Exclude tall IQ2_XXS/IQ2_XS
// so rollback (GateUpKernel, which clamps) and candidate (GateUpWideKernel, CLAMP=false) keep identical semantics.
inline bool tok_wins(uint32_t gu_type, uint32_t dn_type, const dp::Dsv41MoEDpasPreparedPlan& p, bool iq2s, const Options& o) noexcept {
    if (p.use_inline || !p.meta_uploaded || !tok_formats(gu_type, dn_type, p.M, iq2s, o)) return false;
    if (p.n_tiles_9to16 > 0)
        return tok_tall_wins(gu_type, o) &&
               (dn_type != GGML_IQ2_XS ||
                (gu_type != GGML_IQ2_XXS && o.iq2xs_m512 && p.M > kMaxRowsIq2xsDownV4));
    return fuse_wins(gu_type, p) || (gu_type == GGML_IQ1_S && o.tok300);
}

// The contract of launch_dsv41_routed_moe_dpas_prepared for a down it can run (true: both passes are queued),
// or false with nothing queued. x_hf: the rows as clamped FP16, else x is read. scratch: 64-byte aligned, idle
// until the last kernel of this call has run.
[[nodiscard]] inline bool try_launch(sycl::queue& q, uint32_t gu_type, const uint8_t* w_gate, const uint8_t* w_up,
                                     uint32_t dn_type, const uint8_t* w_down, const float* x, const hf* x_hf, float* out,
                                     hf* out_hf, const dp::Dsv41MoEDpasPreparedPlan& p, int n_local, int FF, int E, float limit,
                                     const dp::Dsv41MoeDpasWorkspace& ws, bool use_slm_a, bool use_rc4, void* scratch,
                                     size_t scratch_bytes, bool iq2s, const Options& opt = {}) {
    const auto al64 = [](const void* v) { return v && (reinterpret_cast<uintptr_t>(v) & 63u) == 0; };
    const bool v2 = opt.v2, v3 = v2 && opt.v3, v4 = v3 && opt.v4;
    // IQ2_XS uses DownSplitKernel without 16-row tiles, and DownWideKernel for 16-row tiles above 300 rows (iq2xs_m512).
    const bool gu8 = opt.allow_gate_up && gate_up_wins(gu_type, p.M, iq2s, v2),
               dn8 = opt.allow_down && down_wins(dn_type, p.M, iq2s, v2, v3, v4, opt.iq2xs_m512) &&
                     (dn_type != GGML_IQ2_XS || p.n_tiles_9to16 == 0 ||
                      (opt.iq2xs_m512 && p.M > kMaxRowsIq2xsDownV4));
    const bool tr = opt.tok_rows != nullptr;
    const void* in = tr ? static_cast<const void*>(opt.tok_rows) : x_hf ? static_cast<const void*>(x_hf) : x;
    if (tr && !tok_wins(gu_type, dn_type, p, iq2s, opt)) return false;
    if (!(gu8 || dn8) || !q.is_in_order() || FF != kFF || E != kE || n_local < 1 || !(limit > 0.0f) || !std::isfinite(limit) ||
        !dp::is_dsv41_dpas_type(gu_type) || !dp::is_dsv41_dpas_type(dn_type) || ws.max_m < p.M || ws.max_hits < p.n_hits ||
        ws.alloc_e != E || ws.alloc_ff != FF || p.n_hits < 1 || p.n_tiles < 1 ||
        !al64(w_gate) || !al64(w_up) || !al64(w_down) || !al64(in) || !al64(out_hf ? static_cast<void*>(out_hf) : out) ||
        !al64(scratch) || !al64(ws.d_act_hf) || !al64(ws.d_meta) || !al64(ws.d_luts) ||
        ((dp::is_iq1(gu_type) || dp::is_iq1(dn_type)) && !al64(ws.d_packed2b)))
        return false;
    const bool mx = opt.mx.data != nullptr;
    const size_t mx_data_bytes = mx ? size_t(p.n_hits) * size_t(kE) : 0;
    const size_t mx_scale_bytes = mx_data_bytes / 32;
    if (mx && (!al64(opt.mx.data) || !out_hf || opt.mx.scale_off % 64 != 0 || opt.mx.scale_off < mx_data_bytes ||
               opt.mx.scale_off > std::numeric_limits<size_t>::max() - mx_scale_bytes))
        return false;
    if (!(gu8 && dn8) && (!fp16_partner_ok(ws, use_slm_a) || (!gu8 && !x_hf))) return false;
    // At most 12 tiles: the metadata was not uploaded, and there is little to win.
    if (p.use_inline || !p.meta_uploaded || p.ws_meta != ws.d_meta || p.upload_gen == 0 || p.upload_gen != ws.meta_upload_gen)
        return false;

    if (p.n_tiles_9to16 < 0 || p.n_tiles_le4 < 0 || p.n_tiles_le2 < 0 || p.n_tiles_9to16 > p.n_tiles || p.n_tiles > p.n_hits)
        return false;
    const int n = p.n_tiles, n4 = p.n_tiles_le4, n8 = n - p.n_tiles_9to16, stride = p.stride();
    if (n4 > n8 || p.n_tiles_le2 > n4) return false;
    // The kernels count their units in 32 bits.
    if (std::max(split_units_count(n, kFF / 16, kGuParts), split_units_count(n, kE / 32, kDnParts)) > size_t(INT_MAX) - kGroups)
        return false;
    if (p.n_tiles_9to16 > 0 && (p.n_tiles_9to16 < dp::kMinM16Tiles || !ws.m16 || !ws.packed_lut))
        return false;
    const auto mo = dpd::compute_meta_offsets(n, stride);
    const size_t padded = padded_rows(n, n4, n8);
    const size_t legacy_x_bytes = gu8 ? padded * row_bytes(kE) : 0;
    const size_t x_bytes = gu8 && !tr ? legacy_x_bytes : 0;
    const size_t act_q_bytes = dn8 ? padded * row_bytes(kFF) : 0;
    if (mo.total != p.meta_bytes || mo.total > ws.meta_bytes || legacy_x_bytes + act_q_bytes > scratch_bytes) return false;
    // Disjointness contract mirroring launch_dsv41_routed_moe_dpas_prepared (plus scratch).
    const auto disjoint = [](const void* a, size_t na, const void* b, size_t nb) noexcept {
        if (!a || !b || na == 0 || nb == 0) return true;
        const uintptr_t pa = reinterpret_cast<uintptr_t>(a), pb = reinterpret_cast<uintptr_t>(b);
        return (pa <= UINTPTR_MAX - na && pb <= UINTPTR_MAX - nb) && (pa + na <= pb || pb + nb <= pa);
    };
    const void* dst = out_hf ? static_cast<const void*>(out_hf) : static_cast<const void*>(out);
    const size_t dst_bytes = size_t(p.n_hits) * size_t(kE) * (out_hf ? sizeof(hf) : sizeof(float));
    const size_t in_bytes = size_t(p.M) * (tr ? kTokRow : size_t(kE) * (x_hf ? sizeof(hf) : sizeof(float)));
    const size_t act_hf_bytes = size_t(p.n_hits) * size_t(kFF) * sizeof(hf);
    const size_t gu_bank_bytes = size_t(n_local) * size_t(kE / 256) * dpd::block_bytes(gu_type) * size_t(kFF);
    const size_t dn_bank_bytes = size_t(n_local) * size_t(kFF / 256) * dpd::block_bytes(dn_type) * size_t(kE);
    const size_t scr_used = x_bytes + act_q_bytes, lut_bytes = dpd::kTotalLutDw * sizeof(uint32_t);
    const size_t mx_bytes = mx ? opt.mx.scale_off + size_t(p.n_hits) * size_t(kE / 32) : 0;
    const auto mx_disjoint = [&](const void* b, size_t nb) { return !mx || disjoint(opt.mx.data, mx_bytes, b, nb); };
    if (!mx_disjoint(dst, dst_bytes) || !mx_disjoint(in, in_bytes) || !mx_disjoint(ws.d_act_hf, act_hf_bytes) ||
        !mx_disjoint(scratch, scr_used) || !mx_disjoint(w_gate, gu_bank_bytes) || !mx_disjoint(w_up, gu_bank_bytes) ||
        !mx_disjoint(w_down, dn_bank_bytes) || !mx_disjoint(ws.d_meta, p.meta_bytes) || !mx_disjoint(ws.d_luts, lut_bytes))
        return false;
    if (!disjoint(dst, dst_bytes, in, in_bytes) || !disjoint(dst, dst_bytes, ws.d_act_hf, act_hf_bytes) ||
        !disjoint(dst, dst_bytes, scratch, scr_used) || !disjoint(dst, dst_bytes, w_gate, gu_bank_bytes) ||
        !disjoint(dst, dst_bytes, w_up, gu_bank_bytes) || !disjoint(dst, dst_bytes, w_down, dn_bank_bytes) ||
        !disjoint(scratch, scr_used, in, in_bytes) || !disjoint(scratch, scr_used, ws.d_act_hf, act_hf_bytes) ||
        !disjoint(scratch, scr_used, w_gate, gu_bank_bytes) || !disjoint(scratch, scr_used, w_up, gu_bank_bytes) ||
        !disjoint(scratch, scr_used, w_down, dn_bank_bytes) ||
        !disjoint(scratch, scr_used, ws.d_meta, p.meta_bytes) || !disjoint(scratch, scr_used, ws.d_luts, lut_bytes) ||
        !disjoint(dst, dst_bytes, ws.d_meta, p.meta_bytes) || !disjoint(dst, dst_bytes, ws.d_luts, lut_bytes) ||
        (!gu8 && !disjoint(ws.d_act_hf, act_hf_bytes, in, in_bytes)))
        return false;
    auto* x_rows = static_cast<uint8_t*>(scratch);
    auto* act_rows = x_rows + x_bytes;
    const auto at = [&](size_t o) { return reinterpret_cast<const int32_t*>(ws.d_meta + o); };
    const Meta tok{at(mo.exp), at(mo.cnt), at(mo.tok), reinterpret_cast<const float*>(ws.d_meta + mo.wt), stride, n4, n8};
    Meta slot = tok;
    slot.row = at(mo.slot);

    const auto range = [&](int groups, int wg) { return sycl::nd_range<2>({size_t(n), size_t(groups) * wg}, {1, size_t(wg)}); };
    const auto dwords = [](const uint8_t* w) { return reinterpret_cast<const uint32_t*>(w); };
    const bool wide = v3 && gu8 && dn8 && dn_type != GGML_IQ2_XS && wide_wins(gu_type, p);
    const bool fuse = v4 && gu8 && dn8 && fuse_wins(gu_type, p);   // never with an FP16 down, which reads ws.d_act_hf
    const bool unsplit = opt.v5 && fuse && unsplit_wins(gu_type, p.M);
    // IQ1_S above 128 rows and every plan with tiles of 16 rows run GateUpKernel or GateUpWideKernel on FP16 rows, and the split
    // kernel adds up K in another order: other bits.
    const bool tok_wide = tr && !fuse;
    if (gu8) {
        const auto go = [&]<uint32_t WT>() {
            if (tok_wide) {
                const uint32_t* lut = kIs1<WT> ? ws.d_packed2b : ws.lut_for<WT>();
                const auto run = [&]<class K>() {
                    ::b70::prof_emit(q.parallel_for(split_range(n, kFF / 16, 1),
                                                    K{{}, dwords(w_gate), dwords(w_up), opt.tok_rows, lut, tok, act_rows, limit, n}));
                };
                if (p.n_tiles_9to16 > 0) return run.template operator()<GateUpWideKernel<WT, true, true>>();
                if constexpr (WT == GGML_IQ1_S) return run.template operator()<GateUpWideKernel<WT, true>>();
            }
            const auto fused = [&]<bool TOK>(const uint8_t* rows, const Meta& m) {
                const uint32_t* lut = kIs1<WT> ? ws.d_packed2b : ws.lut_for<WT>();
                const auto run = [&]<class K>(int parts) {
                    ::b70::prof_emit(q.parallel_for(split_range(n, kFF / 16, parts),
                                                    K{{}, dwords(w_gate), dwords(w_up), rows, lut, m, act_rows, limit, n}));
                };
                if constexpr (WT == GGML_IQ2_S)
                    if (unsplit) return run.template operator()<GateUpWideKernel<WT, TOK>>(1);
                run.template operator()<GateUpSplitKernel<WT, true, TOK>>(kGuParts);
            };
            if (tr) return fused.template operator()<true>(opt.tok_rows, tok);
            if (x_hf) ::b70::prof_emit(q.parallel_for(range(kE / 256, 1), QuantKernel<hf, kIs1<WT>>{{}, x_hf, x_rows, tok, kE}));
            else ::b70::prof_emit(q.parallel_for(range(kE / 256, 1), QuantKernel<float, kIs1<WT>>{{}, x, x_rows, tok, kE}));
            const uint32_t* lut = kIs1<WT> ? ws.d_packed2b : ws.lut_for<WT>();
            if constexpr (WT == GGML_IQ2_XXS) {
                if (wide) {
                    ::b70::prof_emit(q.parallel_for(split_range(n, kFF / 16, 1),
                                                    GateUpWideKernel<WT>{{}, dwords(w_gate), dwords(w_up), x_rows, lut, slot,
                                                                         act_rows, limit, n}));
                    return;
                }
            }
            if (fuse) return fused.template operator()<false>(x_rows, slot);
            if (v2 && split_wins(WT, p))
                ::b70::prof_emit(q.parallel_for(split_range(n, kFF / 16, kGuParts),
                                                GateUpSplitKernel<WT>{{}, dwords(w_gate), dwords(w_up), x_rows, lut, slot,
                                                                      ws.d_act_hf, limit, n}));
            else
                ::b70::prof_emit(q.parallel_for(range(kFF / 16 / kWG, kWG),
                                                GateUpKernel<WT>{{}, dwords(w_gate), dwords(w_up), x_rows, lut, slot,
                                                                 ws.d_act_hf, limit}));
        };
        if (gu_type == GGML_IQ1_S) go.template operator()<GGML_IQ1_S>();
        else if (gu_type == GGML_IQ2_S) go.template operator()<GGML_IQ2_S>();
        else go.template operator()<GGML_IQ2_XXS>();
    } else {
        fp16_gate_up(q, gu_type, w_gate, w_up, x_hf, tok, slot, p, limit, ws, use_rc4);
    }
    if (dn8) {
        if (!wide && !fuse && !tok_wide)
            ::b70::prof_emit(q.parallel_for(range(kFF / 256, 1), QuantKernel<hf, false>{{}, ws.d_act_hf, act_rows, slot, kFF}));
        const auto go = [&]<uint32_t WT, class T>(T* y) {
            const auto split = [&] {
                ::b70::prof_emit(q.parallel_for(split_range(n, kE / 32, kDnParts),
                                                DownSplitKernel<WT, T>{{}, dwords(w_down), act_rows, ws.lut_for<WT>(), slot, y, n, opt.mx.scale_off}));
            };
            if constexpr (WT == GGML_IQ2_XS) {
                if (p.n_tiles_9to16 > 0) {
                    ::b70::prof_emit(q.parallel_for(split_range(n, kE / 32, 1),
                                                    DownWideKernel<WT, T>{{}, dwords(w_down), act_rows, ws.lut_for<WT>(), slot, y, n, opt.mx.scale_off}));
                    return;
                }
                split();
            } else if constexpr (kIs2x<WT>) {
                split();
            } else {
                if constexpr (WT != GGML_IQ3_XXS) {   // IQ3_XXS: 0.97x of DownKernel
                    if (wide) {
                        ::b70::prof_emit(q.parallel_for(split_range(n, kE / 32, 1),
                                                        DownWideKernel<WT, T>{{}, dwords(w_down), act_rows, ws.lut_for<WT>(), slot, y, n, opt.mx.scale_off}));
                        return;
                    }
                }
                if (v2 && split_wins(WT, p))
                    split();
                else
                    ::b70::prof_emit(q.parallel_for(range(kE / 32 / kWG, kWG),
                                                    DownKernel<WT, T>{{}, dwords(w_down), act_rows, ws.lut_for<WT>(), slot, y, opt.mx.scale_off}));
            }
        };
        const auto to = [&]<uint32_t WT>() {
            if (mx) go.template operator()<WT>(opt.mx.data);
            else if (out_hf) go.template operator()<WT>(out_hf);
            else go.template operator()<WT>(out);
        };
        if (dn_type == GGML_IQ2_XXS) to.template operator()<GGML_IQ2_XXS>();
        else if (dn_type == GGML_IQ2_S) to.template operator()<GGML_IQ2_S>();
        else if (dn_type == GGML_IQ2_XS) to.template operator()<GGML_IQ2_XS>();
        else to.template operator()<GGML_IQ3_XXS>();
    } else {
        fp16_down(q, dn_type, w_down, slot, p, ws, use_rc4, out, out_hf);
        if (mx) dp::launch_dsv41_mx_convert(q, out_hf, opt.mx, p.n_hits, kE);
    }
    return true;
}

} // namespace b70::dsv41_moe_int8
#endif
