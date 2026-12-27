#pragma once
// Wave-26N: routed K-quant experts of the Qwen4 prefill (Balanced / Speed, TP=1) as s8 x s8 -> s32 DPAS: Q4_K / Q5_K
// gate and up, Q5_K down. The INT8 twin of PfMoeGateUp / PfMoeDown (Wave-26D, qwen4_wide_fast.hpp), for the same 32-row
// tiles and the same plan.
//
//   w[k] = d * sc[k / 32] * q[k] - dmin * m[k / 32], q in [0, 31]: the stored q is an exact signed byte, and a repacked
//   dword holds four consecutive k of one column, which already is the VNNI layout. One DPAS covers a sub-block.
//   Sum over k of w x = sum over sub-blocks of d sc dot(q, x) - dmin m sum(x), both sums over the rounded x.
//   - dot: the DPAS starts from the bits of 1.5 * 2^23, so that its s32 result read as FP32 is 1.5 * 2^23 + dot, exact
//     (|dot| <= 32 * 31 * 127), as in Wave-26M. The constants are subtracted once per scale group.
//   - minimums: a small FP16 DPAS over the K / 32 sub-block sums, before the main loop.
// Approximate: x and the activations are rounded to 8 bits. Nothing rotates these rows, unlike XeBit4, so a row has one
// scale per 256 (x) or 128 (activations) entries instead of one per row: an outlier only costs its own group.
// Non-finite rows give NaN. Output slots outside the accurate FP16 range carry an FP32 multiplier, as in Wave-26L.
// Card 4, quantizer + gate/up + down + reduce against the FP16 kernels, top-8: 1.22-1.30x at 2048 rows, 1.09x at 1024,
// 1.04-1.07x at 448..512, where reading the weights is the limit.
// B70_QWEN4_KQ_INT8_PREFILL=0 restores the FP16 kernels.
// Wave-39 A1, Q6_K down (24 of the 40 layers of UD-Q4_K_XL): w = d * sc[k / 16] * (q - 32), no minimum. A scale covers 16 K,
// half of an s8 DPAS, so s8 weights cost as many DPAS as FP16 ones plus a scaling of every result (Card 4, 2048 rows: 1.05-1.14x). KqDown<14>
// therefore reads the INT8 activations of KqGateUp, turns them into FP16 once per tile and runs the FP16 product of PfMoeDown:
// against the FP16 kernels at top-8, cold DRAM, 1.13-1.26x at 2048 rows, 1.06x at 1024, 1.02-1.04x at 512, where reading the weights is the limit.
// B70_QWEN4_KQ_Q6_INT8_PREFILL=0 restores the FP16 kernels, gate/up included, for the layers with a Q6_K down.
// Wave-26U, B70_QWEN4_KQ_FAST_V2 (Card 4, cold DRAM, top-8, 512..2048 rows):
//   0: Wave-26N. 1 (default): KqPlan groups the routes in 7-21 us instead of 49-84 us. Same results, bit for bit.
//      Also used by the layers that keep the FP16 kernels.
//   2: also byte slots between down and reduce, which halves the reduce time. LOSSY against 1: relative L2 error against
//      FP64 grows by about a tenth (1.2% -> 1.35% on random data), so it is opt-in.
#include "qwen4_xebit4_prefill_fast.hpp"

#ifndef B70_XE_LPG
namespace b70::qwen4_wide::xmx_wide {

inline constexpr int kKqX = 2048, kKqFF = 512, kKqXG = 256, kKqActG = 128;
inline constexpr float kKqBias = 12582912.0f;   // 1.5 * 2^23

// A quantized row of K entries, G per scale. Side data, FP32 unless noted, padded to 64 bytes:
//   FP16 sums[K / 32]: sum of the sub-block's bytes * its scale / top, top = the row's largest |x|
//   mul[0] = top / scale[0], mul[g] = scale[g - 1] / scale[g], mul[K / G] = scale of the last group (0: zero row, NaN: non-finite)
template<int K, int G>
struct KqRow {
    static constexpr int kGroups = K / G, kSums = K / 32, kMul = kGroups + 1, kPad = kMul <= 8 ? 8 : 16;
    static constexpr int kSide = (kSums * 2 + kPad * 4 + 63) / 64 * 64;
};
using KqRowX = KqRow<kKqX, kKqXG>;
using KqRowAct = KqRow<kKqFF, kKqActG>;

// d_moe_act holds 2048 bytes per route: activations [routes, 512], slot multipliers [routes, 64] FP32 (one per 32 outputs in
// tile order, 0 = none), activation side data [routes, 64 bytes], x [rows, 2048], x side data [rows, 192 bytes].
struct KqBufs {
    int8_t *act; float* slot; uint8_t* act_side; int8_t* x; uint8_t* x_side;
    static constexpr size_t kRoute = kKqFF + 64 * sizeof(float) + KqRowAct::kSide, kRow = kKqX + KqRowX::kSide;
    KqBufs(void* p, int rows, int top_k) {
        const size_t routes = size_t(rows) * top_k;
        act = static_cast<int8_t*>(p);
        slot = reinterpret_cast<float*>(act + routes * kKqFF);
        act_side = reinterpret_cast<uint8_t*>(slot + routes * 64);
        x = reinterpret_cast<int8_t*>(act_side + routes * KqRowAct::kSide);
        x_side = reinterpret_cast<uint8_t*>(x + size_t(rows) * kKqX);
    }
    static constexpr bool fits(int top_k) {
        return top_k >= 1 && top_k <= 8 && kRoute * size_t(top_k) + kRow <= size_t(2048) * size_t(top_k);
    }
};
static_assert(!KqBufs::fits(-1) && !KqBufs::fits(1) && KqBufs::fits(2) && !KqBufs::fits(9));

// Largest |v| as bits: NaN > Inf > every number, whatever the FP mode.
template<int N>
SYCL_ESIMD_FUNCTION inline uint32_t kq_top_bits(es::simd<float, N> v) {
    return es::hmax<uint32_t>(es::simd<uint32_t, N>(v.template bit_cast_view<uint32_t>() & 0x7fffffffu));
}

// Group maxima (as bits) -> the scale table of a row. inv: group multipliers of the rounding, 0 for a zero or non-finite row.
template<class Row>
SYCL_ESIMD_FUNCTION inline es::simd<float, Row::kMul> kq_scales(es::simd<uint32_t, Row::kGroups> bits, es::simd<float, Row::kGroups>& inv,
                                                                es::simd<float, Row::kGroups>& rel) {
    constexpr int N = Row::kGroups;
    const uint32_t top_bits = es::hmax<uint32_t>(bits);
    const float top = sycl::bit_cast<float>(top_bits);
    es::simd<float, Row::kMul> mul = 1.f;
    if (top_bits >= 0x7f800000u || top < 1e-30f) {
        mul[N] = top_bits >= 0x7f800000u ? sycl::bit_cast<float>(0x7fc00000u) : 0.f;
        inv = 0.f;
        rel = 0.f;
        return mul;
    }
    // The floor keeps the ratios finite. A group below it is lost in the rounding of the largest one anyway.
    const es::simd<float, N> t = es::max<float>(es::simd<float, N>(bits.template bit_cast_view<float>()), es::simd<float, N>(top * (1.f / 65536.f)));
    es::simd<float, N> s = t * (1.f / 127.f);
    inv = 127.f / t;
    rel = s / top;
    mul[0] = top / float(s[0]);
    mul.template select<N - 1, 1>(1) = s.template select<N - 1, 1>(0) / s.template select<N - 1, 1>(1);
    mul[N] = s[N - 1];
    return mul;
}

// 128 entries -> bytes, and their four sub-block sums times rel.
SYCL_ESIMD_FUNCTION inline es::simd<int8_t, 128> kq_round(es::simd<float, 128> v, float inv, float rel, es::simd_view<es::simd<hf, 16>, es::region1d_t<hf, 4, 1>> sums) {
    if (inv == 0.f) {
        sums = hf(0);
        return es::simd<int8_t, 128>(int8_t(0));
    }
    es::simd<float, 128> r = es::min<float>(es::max<float>(es::rnde<float>(es::simd<float, 128>(v * inv)), -127.f), 127.f);
    es::simd<float, 4> s;
    #pragma unroll
    for (int i = 0; i < 4; ++i) s[i] = es::reduce<float>(es::simd<float, 32>(r.template select<32, 1>(i * 32)), std::plus<>());
    sums = es::simd<hf, 4>(s * rel);
    return es::simd<int8_t, 128>(r);
}

// x [rows, 2048] FP32 -> bytes and side data. Four threads per row, two groups each.
struct KqQuantX : Grf128 {
    static constexpr int WG = 4, C = kKqX / WG;
    const float* x; int8_t* y; uint8_t* side;
    KqQuantX(const float* xx, const KqBufs& b) : x(xx), y(b.x), side(b.x_side) {}
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        static_assert(C == 2 * kKqXG && KqRowX::kGroups == 2 * WG && KqRowX::kSums == 16 * WG);
        constexpr auto al = es::properties{es::alignment<64>};
        es::slm_init<64>();
        const int m = int(it.get_group(0)), t = int(it.get_local_id(0));
        const size_t o = size_t(m) * kKqX + t * C;
        es::simd<float, C> v;
        #pragma unroll
        for (int k = 0; k < C; k += 128) v.template select<128, 1>(k) = es::block_load<float, 128>(x + o + k, al);
        es::simd<uint32_t, 2> mine;
        mine[0] = kq_top_bits<kKqXG>(v.template select<kKqXG, 1>(0));
        mine[1] = kq_top_bits<kKqXG>(v.template select<kKqXG, 1>(kKqXG));
        es::slm_block_store<uint32_t, 2>(uint32_t(t * 8), mine, es::properties{es::alignment<8>});
        es::barrier();
        es::simd<float, 8> inv, rel;
        const es::simd<float, KqRowX::kMul> mul = kq_scales<KqRowX>(es::slm_block_load<uint32_t, 8>(0u), inv, rel);
        uint8_t* s = side + size_t(m) * KqRowX::kSide;
        es::simd<hf, 16> sums;
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            es::block_store<int8_t, 128>(y + o + i * 128, kq_round(v.template select<128, 1>(i * 128), inv[t * 2 + i / 2], rel[t * 2 + i / 2], sums.template select<4, 1>(i * 4)), al);
        es::block_store<hf, 16>(reinterpret_cast<hf*>(s) + t * 16, sums);
        if (t) return;
        es::simd<float, KqRowX::kPad> tail = 0.f;
        tail.template select<KqRowX::kMul, 1>(0) = mul;
        es::block_store<float, KqRowX::kPad>(reinterpret_cast<float*>(s + KqRowX::kSums * 2), tail);
    }
};

// SLM of a tile: bytes [K / 32][32 rows][32], sums [K / 512][32 rows][16] FP16,
// multipliers [K / G + 1][32 rows] FP32.
template<class Row, int K>
struct KqSlm {
    static constexpr uint32_t kSums = K * 32, kMul = kSums + Row::kSums * 2 * 32, kBytes = kMul + Row::kMul * 32 * 4;
};

// Bytes [k0, k0 + C) of row t.
template<int C>
SYCL_ESIMD_FUNCTION inline void kq_stage(const int8_t* row, int t, int k0) {
    #pragma unroll 1
    for (int k = k0; k < k0 + C; k += 256) {
        es::simd<int8_t, 256> v = es::block_load<int8_t, 256>(row + k, es::properties{es::alignment<64>});
        #pragma unroll
        for (int s = 0; s < 8; ++s)
            es::slm_block_store<int8_t, 32>(uint32_t(((k / 32 + s) * 32 + t) * 32), v.template select<32, 1>(s * 32), es::properties{es::alignment<32>});
    }
}
template<class Row, int C>
SYCL_ESIMD_FUNCTION inline void kq_stage_side(const uint8_t* side, int t) {
    using S = KqSlm<Row, C>;
    es::simd<hf, Row::kSums> sums = es::block_load<hf, Row::kSums>(reinterpret_cast<const hf*>(side), es::properties{es::alignment<64>});
    #pragma unroll
    for (int s = 0; s < Row::kSums / 16; ++s)
        es::slm_block_store<hf, 16>(S::kSums + uint32_t((s * 32 + t) * 32), sums.template select<16, 1>(s * 16), es::properties{es::alignment<32>});
    const es::simd<float, Row::kPad> mul = es::block_load<float, Row::kPad>(reinterpret_cast<const float*>(side + Row::kSums * 2));
    #pragma unroll
    for (int g = 0; g < Row::kMul; ++g)
        es::slm_scalar_store<float>(S::kMul + uint32_t((g * 32 + t) * 4), mul[g]);
}

// 6-bit scale (HI = 0) or minimum (HI = 1) of sub-block sb from the header rows s1, s2 and s3 of 16 columns.
template<int HI>
SYCL_ESIMD_FUNCTION inline es::simd<uint32_t, 16> kq_sub(es::simd<uint32_t, 64>& hd, int sb) {
    const es::simd<uint32_t, 16> s = hd.template select<16, 1>(16 + HI * 16);
    if (sb < 4) return (s >> uint32_t(sb * 8)) & 63u;
    const uint32_t o = uint32_t(sb - 4) * 8u;
    const es::simd<uint32_t, 16> s3 = hd.template select<16, 1>(48);
    return ((s3 >> (o + HI * 4u)) & 15u) | (((s >> (o + 6u)) & 3u) << 4u);
}
template<int HI>
SYCL_ESIMD_FUNCTION inline es::simd<float, 16> kq_base(es::simd<uint32_t, 64>& hd) {   // d or dmin
    es::simd<hf, 32> h = hd.template select<16, 1>(0).template bit_cast_view<hf>();
    return es::simd<float, 16>(es::simd<hf, 16>(h.template select<16, 2>(HI)));
}

// acc = -(minimum part) of rows[8 MT staged][K] . w[K][16 columns] of a repacked Q4_K (12) or Q5_K (13) tensor.
template<uint32_t T> inline constexpr int kKqBlock = T == 12 ? 576 : 704;   // dwords per 256 K x 16 columns
template<uint32_t T, int MT, int K, class S>
SYCL_ESIMD_FUNCTION inline void kq_min(es::simd<float, 128> (&acc)[MT], const uint32_t* w) {
    static_assert((T == 12 || T == 13) && K % 512 == 0);
    constexpr int B = K / 256;
    #pragma unroll
    for (int i = 0; i < MT; ++i) acc[i] = 0.f;
    // minimums * unit, so that small ones stay normal FP16 and large ones do not overflow (at most 63 * |dmin|)
    es::simd<uint32_t, 64> hd[B];
    es::simd<float, 16> top = 0.f;
    #pragma unroll
    for (int b = 0; b < B; ++b) {
        hd[b] = es::block_load<uint32_t, 64>(w + b * kKqBlock<T>, es::properties{es::alignment<16>});
        top = es::max<float>(top, es::abs<float>(kq_base<1>(hd[b])));
    }
    const float unit = (top > 15.9f).any() ? 1.f / 8192.f : (top > 0.06f).any() ? 1.f : 256.f;
    #pragma unroll
    for (int p = 0; p < B / 2; ++p) {
        es::simd<hf, 256> v;
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const es::simd<float, 16> dm = kq_base<1>(hd[p * 2 + h]) * -unit;
            #pragma unroll
            for (int sb = 0; sb < 8; ++sb)
                v.template select<16, 2>((h * 4 + sb / 2) * 32 + sb % 2) = es::simd<hf, 16>(es::simd<float, 16>(kq_sub<1>(hd[p * 2 + h], sb)) * dm);
        }
        #pragma unroll
        for (int i = 0; i < MT; ++i)
            acc[i] = es::xmx::dpas<8, 8, float>(acc[i], v, es::slm_block_load<hf, 128>(S::kSums + uint32_t((p * 32 + i * 8) * 32), es::properties{es::alignment<64>}));
    }
    #pragma unroll
    for (int i = 0; i < MT; ++i) acc[i] *= 1.f / unit;
}

// acc += the d * sc * dot(q, x) of block b (256 K). acc is in units of the current group's row scale.
template<uint32_t T, int MT, int G, class S>
SYCL_ESIMD_FUNCTION inline void kq_block(es::simd<float, 128> (&acc)[MT], const uint32_t* wt, int b, bool last) {
    static_assert(G % 128 == 0 && 256 % G == 0);
    constexpr auto al = es::properties{es::alignment<16>};
    constexpr auto al64 = es::properties{es::alignment<64>};
    constexpr int kQs = T == 12 ? 64 : 192;
    const uint32_t* w = wt + b * kKqBlock<T>;
    const es::simd<int32_t, 128> bias = sycl::bit_cast<int32_t>(kKqBias);
    es::simd<uint32_t, 64> hd = es::block_load<uint32_t, 64>(w, al);
    const es::simd<float, 16> d = kq_base<0>(hd);
    es::simd<uint32_t, 128> qh;
    if constexpr (T == 13) qh = es::block_load<uint32_t, 128>(w + 64, al);
    #pragma unroll 1
    for (int g = 0; g < 4; ++g) {
        if (g % (G / 64) == 0) {   // into the scale of the next group, less the constants its DPAS will add
            es::simd<uint32_t, 16> n = 0u;
            #pragma unroll
            for (int sb = 0; sb < G / 32; ++sb) n += kq_sub<0>(hd, g * 2 + sb);
            const es::simd<float, 16> pre = es::simd<float, 16>(n) * d * -kKqBias;
            const es::simd<float, 32> mul = es::slm_block_load<float, 32>(S::kMul + uint32_t(b * (256 / G) + g / (G / 64)) * 128u, al64);
            #pragma unroll
            for (int i = 0; i < MT; ++i)
                #pragma unroll
                for (int r = 0; r < 8; ++r)
                    acc[i].template select<16, 1>(r * 16) = esx::fma<float, 16>(acc[i].template select<16, 1>(r * 16), es::simd<float, 16>(float(mul[i * 8 + r])), pre);
        }
        if (g < 3 || !last) {   // the next 512 bytes of this thread, never past its columns
            constexpr auto pf = es::properties{es::cache_hint_L1<es::cache_hint::cached>, es::cache_hint_L2<es::cache_hint::cached>, es::alignment<64>};
            const uint32_t* nx = g < 3 ? w + kQs + (g + 1) * 128 : w + kKqBlock<T> + kQs;
            es::prefetch<uint32_t, 64>(nx, pf);
            es::prefetch<uint32_t, 64>(nx + 64, pf);
        }
        constexpr auto once = es::properties{es::cache_hint_L1<es::cache_hint::streaming>, es::cache_hint_L2<es::cache_hint::cached>, es::alignment<64>};
        es::simd<uint32_t, 128> qs;
        qs.template select<64, 1>(0) = es::block_load<uint32_t, 64>(w + kQs + g * 128, once);
        qs.template select<64, 1>(64) = es::block_load<uint32_t, 64>(w + kQs + g * 128 + 64, once);
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int sb = g * 2 + j;
            es::simd<uint32_t, 128> v = (qs >> uint32_t(j * 4)) & 0x0F0F0F0Fu;
            if constexpr (T == 13) v |= ((qh >> uint32_t(sb)) & 0x01010101u) << 4u;
            const es::simd<float, 16> s = es::simd<float, 16>(kq_sub<0>(hd, sb)) * d;
            #pragma unroll
            for (int i = 0; i < MT; ++i) {
                const es::simd<int8_t, 256> a = es::slm_block_load<int8_t, 256>(uint32_t(((b * 8 + sb) * 32 + i * 8) * 32), al64);
                es::simd<int32_t, 128> t = es::xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(bias, es::simd<int8_t, 512>(v.template bit_cast_view<int8_t>()), a);
                es::simd<float, 128> f = t.template bit_cast_view<float>();
                #pragma unroll
                for (int r = 0; r < 8; ++r)
                    acc[i].template select<16, 1>(r * 16) = esx::fma<float, 16>(f.template select<16, 1>(r * 16), s, acc[i].template select<16, 1>(r * 16));
            }
        }
    }
}

// acc *= the scale of the last group: 0 for a zero row, NaN for a non-finite one.
template<int MT, class Row, class S>
SYCL_ESIMD_FUNCTION inline void kq_finish(es::simd<float, 128> (&acc)[MT]) {
    const es::simd<float, 32> fin = es::slm_block_load<float, 32>(S::kMul + uint32_t(Row::kGroups) * 128u, es::properties{es::alignment<64>});
    #pragma unroll
    for (int i = 0; i < MT; ++i)
        #pragma unroll
        for (int r = 0; r < 8; ++r) acc[i].template select<16, 1>(r * 16) *= float(fin[i * 8 + r]);
}

// acc = rows[8 MT staged][K] . w[K][16 columns].
template<uint32_t T, int MT, class Row, int K, int G>
SYCL_ESIMD_FUNCTION inline void kq_mul(es::simd<float, 128> (&acc)[MT], const uint32_t* w) {
    using S = KqSlm<Row, K>;
    kq_min<T, MT, K, S>(acc, w);
    #pragma unroll 1
    for (int b = 0; b < K / 256; ++b) kq_block<T, MT, G, S>(acc, w, b, b == K / 256 - 1);
    kq_finish<MT, Row, S>(acc);
}

struct KqTile {   // the plan's tile t: expert, first route, routes
    const int32_t *n_tiles, *exp, *start, *len;
    template<class Plan> explicit KqTile(const Plan& p) : n_tiles(p.d_num_tiles), exp(p.d_tile_exp), start(p.d_tile_start), len(p.d_tile_len) {}
    SYCL_ESIMD_FUNCTION bool get(int t, int& e, int& m0, int& cnt) const {
        if (t >= int(es::block_load<int32_t, 1>(n_tiles)[0])) return false;
        e = es::block_load<int32_t, 1>(exp + t)[0];
        m0 = es::block_load<int32_t, 1>(start + t)[0];
        cnt = es::block_load<int32_t, 1>(len + t)[0];
        return true;
    }
};

// Activations and side data of silu(gate) * up, in tile order. 64 threads per tile: gate, then up, 16 columns each.
template<uint32_t T>
struct KqGateUp : Grf128 {
    static constexpr int WG = 64, K = kKqX, FF = kKqFF;
    using S = KqSlm<KqRowX, K>;
    static_assert(32 * FF * 4 <= S::kSums);   // the activations as FP32 fit where the bytes of x were
    const uint32_t *wg, *wu; KqTile tile; const int32_t* tok; KqBufs buf; size_t stride; bool byte_slots;
    template<class Plan>
    KqGateUp(const uint8_t* g, const uint8_t* u, size_t st, const KqBufs& b, const Plan& p, bool bs)
        : wg(reinterpret_cast<const uint32_t*>(g)), wu(reinterpret_cast<const uint32_t*>(u)), tile(p), tok(p.d_sorted_tok), buf(b), stride(st / 4), byte_slots(bs) {}
    SYCL_ESIMD_FUNCTION static uint32_t at(int row, int col) { return uint32_t((row * FF + col) * 4); }
    template<int MT>
    SYCL_ESIMD_FUNCTION void product(int e, int t) const {
        constexpr auto al = es::properties{es::alignment<64>};
        const int c = t % 32;
        es::simd<float, 128> acc[MT];
        kq_mul<T, MT, KqRowX, K, kKqXG>(acc, (t < 32 ? wg : wu) + size_t(e) * stride + size_t(c) * (K / 256) * kKqBlock<T>);
        es::barrier();   // the staged rows have been read: the activations [row][512] FP32 reuse their place
        if (t < 32)
            #pragma unroll
            for (int i = 0; i < MT; ++i) {
                es::simd<float, 128> v = acc[i] / (1.f + es::exp(es::simd<float, 128>(-acc[i])));
                #pragma unroll
                for (int r = 0; r < 8; ++r) es::slm_block_store<float, 16>(at(i * 8 + r, c * 16), v.template select<16, 1>(r * 16), al);
            }
        es::barrier();
        if (t >= 32)
            #pragma unroll
            for (int i = 0; i < MT; ++i)
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const es::simd<float, 16> g = es::slm_block_load<float, 16>(at(i * 8 + r, c * 16), al);
                    es::slm_block_store<float, 16>(at(i * 8 + r, c * 16), es::simd<float, 16>(g * acc[i].template select<16, 1>(r * 16)), al);
                }
        es::barrier();
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        constexpr auto al = es::properties{es::alignment<64>};
        es::slm_init<S::kBytes>();
        const int t = int(it.get_local_id(0));
        int e, m0, cnt;
        if (!tile.get(int(it.get_group(0)), e, m0, cnt)) return;
        if (t % 32 < cnt) {   // half a row each
            const int row = es::block_load<int32_t, 1>(tok + m0 + t % 32)[0];
            kq_stage<K / 2>(buf.x + size_t(row) * K, t % 32, t / 32 * (K / 2));
            if (t < 32) kq_stage_side<KqRowX, K>(buf.x_side + size_t(row) * KqRowX::kSide, t);
        }
        es::barrier();
        if (cnt > 24) product<4>(e, t);
        else if (cnt > 16) product<3>(e, t);
        else if (cnt > 8) product<2>(e, t);
        else product<1>(e, t);
        if (t >= cnt) return;
        es::simd<float, FF> v;
        es::simd<uint32_t, 4> top;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            v.template select<64, 1>(i * 128) = es::slm_block_load<float, 64>(at(t, i * 128), al);
            v.template select<64, 1>(i * 128 + 64) = es::slm_block_load<float, 64>(at(t, i * 128 + 64), al);
            top[i] = kq_top_bits<128>(v.template select<128, 1>(i * 128));
        }
        es::simd<float, 4> inv, rel;
        const es::simd<float, KqRowAct::kMul> mul = kq_scales<KqRowAct>(top, inv, rel);
        const size_t r = size_t(m0 + t);
        es::simd<hf, 16> sums;
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            es::block_store<int8_t, 128>(buf.act + r * FF + i * 128, kq_round(v.template select<128, 1>(i * 128), inv[i], rel[i], sums.template select<4, 1>(i * 4)), al);
        es::simd<float, 16> side = 0.f;
        side.template select<8, 1>(0).template bit_cast_view<hf>() = sums;
        side.template select<KqRowAct::kMul, 1>(8) = mul;
        // Preserve raw row max (with 0/NaN sentinels) in spare float 13 so KqDown<14> avoids up*mul[4] and top*f overflow.
        const uint32_t top_bits = es::hmax<uint32_t>(top);
        const float top_raw = sycl::bit_cast<float>(top_bits);
        side[8 + KqRowAct::kMul] = (top_bits >= 0x7f800000u) ? sycl::bit_cast<float>(0x7fc00000u)
                                 : (top_raw < 1e-30f ? 0.f : top_raw);
        es::block_store<float, 16>(reinterpret_cast<float*>(buf.act_side + r * KqRowAct::kSide), side, al);
        if (!byte_slots) es::block_store<float, 64>(buf.slot + r * 64, es::simd<float, 64>(0.f), al);
    }
};

// The INT8 activations of a tile as FP16 in the SLM layout of pf_stage(), relative to the largest entry of their row, so in
// [-1, 1] whatever the row's scale. top of row t is behind them: 0 for a zero row, NaN for a non-finite one.
struct KqActH {
    static constexpr uint32_t kTop = kPfSlm, kBytes = kPfSlm + 32 * 4;
    SYCL_ESIMD_FUNCTION static void stage(const int8_t* act, const uint8_t* side, int t) {
        const es::simd<float, 8> mul = es::block_load<float, 8>(reinterpret_cast<const float*>(side + KqRowAct::kSums * 2), es::properties{es::alignment<16>});
        const float up = float(mul[0]) * float(mul[1]) * float(mul[2]) * float(mul[3]);   // top / scale[3]
        float rel = 1.f / up;
        #pragma unroll
        for (int g = 3; g >= 0; --g) {   // scale[g] / top
            const es::simd<float, 128> v = es::simd<float, 128>(es::block_load<int8_t, 128>(act + g * kKqActG, es::properties{es::alignment<64>})) * rel;
            pf_stage(pf_swap<128>(es::simd<hf, 128>(v)), t, g * kKqActG);
            rel *= float(mul[g]);
        }
        es::slm_scalar_store<float>(kTop + uint32_t(t * 4), mul[5]);
    }
    SYCL_ESIMD_FUNCTION void begin(int) const {}
    SYCL_ESIMD_FUNCTION es::simd<hf, 128> operator()(int step, int i) const { return pf_tile(step, i); }
};
static_assert(KqRowAct::kGroups == 4 && KqRowAct::kMul == 5 && KqRowAct::kPad == 8);

// slots [routes, 2048] = act . down at the route's own slot. 64 threads per tile, 32 columns each.
// BYTES: int8, each group of 32 with its multiplier in buf.slot (NaN: non-finite). Otherwise FP16.
template<uint32_t T, bool BYTES>
struct KqDown : Grf128 {
    static constexpr int WG = 64, K = kKqFF, E = 2048;
    using S = KqSlm<KqRowAct, K>;
    const uint32_t* wd; KqTile tile; const int32_t* slot; hf* out; KqBufs buf; size_t stride;
    template<class Plan>
    KqDown(const uint8_t* d, size_t st, hf* o, const KqBufs& b, const Plan& p)
        : wd(reinterpret_cast<const uint32_t*>(d)), tile(p), slot(p.d_sorted_slot), out(o), buf(b), stride(st / 4) {}
    template<int MT>
    SYCL_ESIMD_FUNCTION void product(int e, int m0, int cnt, int c) const {
        constexpr int DW = (K / 256) * (T == 14 ? 840 : kKqBlock<T>);   // dwords per 16 columns
        const uint32_t* w = wd + size_t(e) * stride + size_t(c) * 2 * DW;
        es::simd<float, 128> acc[2][MT];
        if constexpr (T == 14) {
            const uint32_t* const two[2] = {w, w + DW};
            const float f = pf_kq_acc<T, 2, MT, K>(acc, two, KqActH{});
            const es::simd<float, 32> top = es::slm_block_load<float, 32>(KqActH::kTop, es::properties{es::alignment<64>});
            #pragma unroll
            for (int n = 0; n < 2; ++n)
                #pragma unroll
                for (int i = 0; i < MT; ++i)
                    #pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const es::simd<float, 16> scaled = acc[n][i].template select<16, 1>(r * 16) * f;
                        acc[n][i].template select<16, 1>(r * 16) = scaled * float(top[i * 8 + r]);
                    }
        } else {
            kq_mul<T, MT, KqRowAct, K, kKqActG>(acc[0], w);
            kq_mul<T, MT, KqRowAct, K, kKqActG>(acc[1], w + DW);
        }
        #pragma unroll
        for (int i = 0; i < MT; ++i) {
            const es::simd<int32_t, 8> s = es::gather<int32_t, 8>(slot + m0 + i * 8, es::simd<uint32_t, 8>(0u, 4u),
                                                                  es::simd<int32_t, 8>(i * 8, 1) < cnt, es::simd<int32_t, 8>(0));
            es::simd<float, 8> f8 = 0.f;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                if (i * 8 + r >= cnt) continue;
                es::simd<float, 32> v;
                v.template select<16, 1>(0) = acc[0][i].template select<16, 1>(r * 16);
                v.template select<16, 1>(16) = acc[1][i].template select<16, 1>(r * 16);
                if constexpr (BYTES) {
                    const uint32_t bits = kq_top_bits<32>(v);
                    const float top = sycl::bit_cast<float>(bits);
                    const bool bad = bits >= 0x7f800000u, none = bad || top < 1e-30f;
                    f8[r] = bad ? sycl::bit_cast<float>(0x7fc00000u) : none ? 0.f : top * (1.f / 127.f);
                    es::simd<int8_t, 32> y = int8_t(0);
                    if (!none) y = es::simd<int8_t, 32>(es::simd<float, 32>(es::rnde<float>(es::simd<float, 32>(v * (127.f / top)))));
                    es::block_store<int8_t, 32>(reinterpret_cast<int8_t*>(out) + size_t(int(s[r])) * E + c * 32, y, es::properties{es::alignment<32>});
                    continue;
                }
                const float f = xb_pf_mul(es::hmax<float>(es::abs<float>(v)));
                if (f != 1.f) {
                    v *= 1.f / f;
                    es::block_store<float, 1>(buf.slot + size_t(m0 + i * 8 + r) * 64 + c, es::simd<float, 1>(f), es::properties{es::alignment<4>});
                }
                es::block_store<hf, 32>(out + size_t(int(s[r])) * E + c * 32, es::simd<hf, 32>(v));
            }
            if constexpr (BYTES)
                es::scatter<float, 8>(buf.slot + size_t(m0 + i * 8) * 64 + c, es::simd<uint32_t, 8>(0u, 256u), f8, es::simd<int32_t, 8>(i * 8, 1) < cnt);
        }
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<(T == 14 ? KqActH::kBytes : S::kBytes)>();
        const int t = int(it.get_local_id(0));
        int e, m0, cnt;
        if (!tile.get(int(it.get_group(0)), e, m0, cnt)) return;
        if (T == 14 && t < cnt) KqActH::stage(buf.act + size_t(m0 + t) * K, buf.act_side + size_t(m0 + t) * KqRowAct::kSide, t);
        if (T != 14 && t < cnt) {
            kq_stage<K>(buf.act + size_t(m0 + t) * K, t, 0);
            kq_stage_side<KqRowAct, K>(buf.act_side + size_t(m0 + t) * KqRowAct::kSide, t);
        }
        es::barrier();
        if (cnt > 24) product<4>(e, m0, cnt, t);
        else if (cnt > 16) product<3>(e, m0, cnt, t);
        else if (cnt > 8) product<2>(e, m0, cnt, t);
        else product<1>(e, m0, cnt, t);
    }
};

// out [rows, 2048] = sum over the routes of weight * slot, for the byte slots of KqDown<T, true>.
struct KqReduce : Grf128 {
    static constexpr int WG = 16, E = 2048;
    const int8_t* slots; const float* mul; const int32_t* pos; const float* wts; float* out; int top_k;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        constexpr auto al = es::properties{es::alignment<64>};
        const int id = int(it.get_global_id(0)), m = id / WG, c = id % WG;
        es::simd<float, 128> sum = 0.f;
        #pragma unroll 1
        for (int k = 0; k < top_k; ++k) {
            const size_t s = size_t(m) * top_k + k;
            const int p = es::block_load<int32_t, 1>(pos + s)[0];
            if (p < 0) continue;   // not in the plan: no slot was written
            const float w = es::block_load<float, 1>(wts + s)[0];
            const es::simd<float, 4> f = es::block_load<float, 4>(mul + size_t(p) * 64 + c * 4) * w;
            es::simd<float, 128> v = es::block_load<int8_t, 128>(slots + s * E + c * 128, al);
            #pragma unroll
            for (int i = 0; i < 4; ++i) sum.template select<32, 1>(i * 32) += v.template select<32, 1>(i * 32) * float(f[i]);
        }
        es::block_store<float, 128>(out + size_t(m) * E + c * 128, sum, al);
    }
};

// The plan of launch_moe_group_plan for experts [0, 256) and 32-row tiles, with vector loads instead of one dependent load
// per route. The order of the routes inside an expert is unspecified in both, and no result depends on it.
struct KqPlan : Grf128 {
    static constexpr int WG = 64, N = 32, E = 256;
    const int32_t* ids; int32_t *n_tiles, *exp, *start, *len, *tok, *slot, *pos; int total, top_k;
    template<class Plan>
    KqPlan(const int32_t* i, const Plan& p, int rows, int k)
        : ids(i), n_tiles(p.d_num_tiles), exp(p.d_tile_exp), start(p.d_tile_start), len(p.d_tile_len), tok(p.d_sorted_tok),
          slot(p.d_sorted_slot), pos(p.d_slot_to_pos), total(rows * k), top_k(k) {}
    template<int D = 1>
    SYCL_ESIMD_FUNCTION static void prefix(es::simd<int32_t, E>& v) {   // inclusive prefix sums
        if constexpr (D < E) {
            const es::simd<int32_t, E - D> low = v.template select<E - D, 1>(0);
            v.template select<E - D, 1>(D) += low;
            prefix<D * 2>(v);
        }
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<E * 12>();   // per expert: routes, first route (then cursor), first tile
        const int t = int(it.get_local_id(0));
        es::slm_block_store<int32_t, 8>(uint32_t(t * 32), es::simd<int32_t, 8>(0));
        es::barrier();
        const es::simd<int32_t, N> lane(0, 1);
        #pragma unroll 1
        for (int s = t * N; s < total; s += WG * N) {
            const es::simd<uint32_t, N> e = es::gather<int32_t, N>(ids + s, es::simd<uint32_t, N>(0u, 4u), lane + s < total, es::simd<int32_t, N>(-1));
            es::slm_atomic_update<es::atomic_op::inc, int32_t, N>(es::simd<uint32_t, N>((e & 255u) * 4u), e < uint32_t(E));
        }
        es::barrier();
        if (t < 2) {   // thread 0: first route of every expert, thread 1: first tile
            es::simd<int32_t, E> n;
            #pragma unroll
            for (int i = 0; i < E; i += 64) n.template select<64, 1>(i) = es::slm_block_load<int32_t, 64>(uint32_t(i * 4));
            if (t) n = (n + 31) >> 5;
            const int all = es::reduce<int32_t>(n, std::plus<>());
            es::block_store<int32_t, 1>(n_tiles + 1 - t, es::simd<int32_t, 1>(all), es::properties{es::alignment<4>});
            const es::simd<int32_t, E> own = n;
            prefix(n);
            n -= own;
            #pragma unroll
            for (int i = 0; i < E; i += 64) es::slm_block_store<int32_t, 64>(uint32_t((E * (1 + t) + i) * 4), n.template select<64, 1>(i));
        }
        es::barrier();
        const es::simd<int32_t, 4> n = es::slm_block_load<int32_t, 4>(uint32_t(t * 16)), p0 = es::slm_block_load<int32_t, 4>(uint32_t(E * 4 + t * 16)),
                                   t0 = es::slm_block_load<int32_t, 4>(uint32_t(E * 8 + t * 16));
        es::barrier();   // the first positions become cursors
        #pragma unroll 1
        for (int i = 0; i < 4; ++i)
            #pragma unroll 1
            for (int r = 0, o = t0[i]; r < n[i]; r += 32, ++o) {
                es::block_store<int32_t, 1>(exp + o, es::simd<int32_t, 1>(t * 4 + i), es::properties{es::alignment<4>});
                es::block_store<int32_t, 1>(start + o, es::simd<int32_t, 1>(p0[i] + r), es::properties{es::alignment<4>});
                es::block_store<int32_t, 1>(len + o, es::simd<int32_t, 1>(n[i] - r < 32 ? n[i] - r : 32), es::properties{es::alignment<4>});
            }
        #pragma unroll 1
        for (int s = t * N; s < total; s += WG * N) {
            const es::simd<uint32_t, N> at(0u, 4u);
            const es::simd<int32_t, N> id = lane + s;
            const es::simd_mask<N> in = id < total;
            const es::simd<uint32_t, N> e = es::gather<int32_t, N>(ids + s, at, in, es::simd<int32_t, N>(-1));
            const es::simd_mask<N> ok = e < uint32_t(E);
            es::simd<int32_t, N> o = es::slm_atomic_update<es::atomic_op::add, int32_t, N>(es::simd<uint32_t, N>((e & 255u) * 4u + uint32_t(E * 4)), es::simd<int32_t, N>(1), ok);
            o.merge(es::simd<int32_t, N>(-1), !ok);
            const es::simd<uint32_t, N> to = o * 4;
            es::scatter<int32_t, N>(tok + 0, to, es::simd<int32_t, N>(id / top_k), ok);
            es::scatter<int32_t, N>(slot + 0, to, id, ok);
            es::scatter<int32_t, N>(pos + s, at, o, in);
        }
    }
};

inline bool kq_q6_enabled() {
    static const bool on = env_flag("B70_QWEN4_KQ_Q6_INT8_PREFILL", true);
    return on;
}
// On top of pf_moe_ok(). act must hold rows * top_k * 512 FP32. The FP16 down reads FP16 activations: both launches or neither.
inline bool kq_pf_ok(uint32_t gu, uint32_t dn, int top_k) {
    return (gu == 12 || gu == 13) && (dn == 13 || (dn == 14 && kq_q6_enabled())) && KqBufs::fits(top_k);
}

template<class Plan>
inline void kq_pf_check(const Plan& p, uint32_t gu, uint32_t dn, int rows, int top_k) {
    if (!kq_pf_ok(gu, dn, top_k) || rows < 1 || p.m_tile != 32 || p.max_tiles <= 0 || int64_t(p.total_pairs) != int64_t(rows) * top_k)
        throw std::invalid_argument("kq_pf preconditions");
}
template<class Plan>
inline void launch_kq_pf_plan(sycl::queue& q, const int32_t* ids, const Plan& p, int rows, int top_k) {
    kq_pf_check(p, 12, 13, rows, top_k);
    prof_emit(q.parallel_for(sycl::nd_range<1>(KqPlan::WG, KqPlan::WG), KqPlan(ids, p, rows, top_k)));
}
// byte_slots must be the same for both launches: with it, launch_kq_pf_down writes the slots as bytes and all of their multipliers.
template<class Plan>
inline void launch_kq_pf_gate_up(sycl::queue& q, uint32_t type, const uint8_t* g, const uint8_t* u, const float* x, float* act, const Plan& p, int rows, int top_k, bool byte_slots) {
    kq_pf_check(p, type, 13, rows, top_k);
    const KqBufs b(act, rows, top_k);
    const size_t stride = size_t(kKqFF) * 8 * (type == 12 ? 144 : 176);
    prof_emit(q.parallel_for(sycl::nd_range<1>(size_t(rows) * KqQuantX::WG, KqQuantX::WG), KqQuantX(x, b)));
    const sycl::nd_range<1> range(size_t(p.max_tiles) * 64, 64);
    if (type == 12) prof_emit(q.parallel_for(range, KqGateUp<12>(g, u, stride, b, p, byte_slots)));
    else prof_emit(q.parallel_for(range, KqGateUp<13>(g, u, stride, b, p, byte_slots)));
}
template<class Plan>
inline void launch_kq_pf_down(sycl::queue& q, uint32_t type, const uint8_t* d, float* act, hf* slots, const float* wts, float* out, const Plan& p, int rows, int top_k, bool byte_slots) {
    kq_pf_check(p, 12, type, rows, top_k);
    const KqBufs b(act, rows, top_k);
    const sycl::nd_range<1> tiles(size_t(p.max_tiles) * 64, 64), sums(size_t(rows) * 16, 16);
    const size_t stride = size_t(2048) * 2 * (type == 13 ? 176 : 210);
    if (byte_slots) {
        if (type == 13) prof_emit(q.parallel_for(tiles, KqDown<13, true>(d, stride, slots, b, p)));
        else prof_emit(q.parallel_for(tiles, KqDown<14, true>(d, stride, slots, b, p)));
        prof_emit(q.parallel_for(sums, KqReduce{{}, reinterpret_cast<const int8_t*>(slots), b.slot, p.d_slot_to_pos, wts, out, top_k}));
    } else {
        if (type == 13) prof_emit(q.parallel_for(tiles, KqDown<13, false>(d, stride, slots, b, p)));
        else prof_emit(q.parallel_for(tiles, KqDown<14, false>(d, stride, slots, b, p)));
        prof_emit(q.parallel_for(sums, XbPfReduce(slots, b.slot, p.d_slot_to_pos, wts, out, top_k)));
    }
}

} // namespace b70::qwen4_wide::xmx_wide
#endif
