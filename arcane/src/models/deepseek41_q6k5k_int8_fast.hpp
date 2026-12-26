#pragma once
// Wave-28E: the Q6_K attention and Q5_K shared-expert projections of DeepSeek-V4.1 (Balanced / Speed, M >= 17) as
// s8 x s8 -> s32 DPAS. The Wave-28B Q8_0_P header (deepseek41_q8p_int8_fast.hpp) covers the other blocks; its activation
// rounding, scratch layout, bias trick and argument structs are reused here unchanged.
//
// The weights stay the in-place XMX tiles of repack_dense_to_xmx_gpu_inplace (16 columns x 256 K, 3360 B for Q6_K and
// 2816 B for Q5_K). Nothing is repacked and nothing new is allocated: every 32 K x 16 columns are folded on the fly into
// VNNI int8 with one FP32 scale per column.
//   Q6_K: (q - 32) * 4 fits int8, so the 16-K half with the larger scale is exact and the other one is rounded in units
//         of 1/128 of that scale.
//   Q5_K: q * ds - dm is rounded to 8 bits of its largest magnitude. The minimum is folded in, so no input sums.
//
// Lossy against the FP16 kernels, so only non-verify Balanced / Speed steps may use it. B70_DSV41_Q6K5K_INT8_XMX=0
// restores the FP16 path. v2 (Wave-28M, B70_DSV41_DENSE_V2, for wo_a B70_DSV41_WOA_FUSE) picks the shapes that fill a
// hardware wave: folding the K-quant tiles is compute, so idle threads cost time here. The *_wins gates hold the Card-4 cold-DRAM ABBA result per shape.
#include "deepseek41_q8p_int8_fast.hpp"

#if !defined(B70_XE_LPG) && !defined(B70_SHARED_HOST_ONLY)
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <type_traits>

namespace b70::dsv41_q6k5k_int8 {

namespace i8  = ::b70::dsv41_q8p_int8;
namespace dp  = ::b70::dense_kquant_iq4xs_dpas;
namespace bal = ::b70::dsv41_unsloth_bal;
namespace es  = sycl::ext::intel::esimd;
namespace esx = sycl::ext::intel::experimental::esimd;
using hf = sycl::half;
using i8::Args, i8::Plane, i8::Rows, i8::FromRows, i8::kBias, i8::mac, i8::store_tile, i8::to_half, i8::half_out, i8::rope_tile;
using i8::rows_at, i8::rows_bytes, i8::rows_ok, i8::cat_tile, i8::cat_bytes, i8::round_cat, i8::mac_cat, i8::kCatTile, i8::pad32, i8::launch_quant, i8::io_ok;
using Props = bal::detail::Props;

// ---------------------------------------------------------------------------------------------------------------------
// Tile formats. fold(): u = 32 K x 16 columns of unsigned codes in VNNI order, y = u * r + o per column and 16-K half,
// rounded to int8 through the low byte of the FP16 number 1536 + y.
// ---------------------------------------------------------------------------------------------------------------------
ESIMD_INLINE void fold(es::simd<uint32_t, 128> u, const es::simd<hf, 16>& r0, const es::simd<hf, 16>& o0,
                       const es::simd<hf, 16>& r1, const es::simd<hf, 16>& o1,
                       es::simd<int8_t, 512>& w) SYCL_ESIMD_FUNCTION {
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        const es::simd<hf, 64> r = (h ? r1 : r0).template replicate_vs_w_hs<16, 1, 4, 0>(0);
        const es::simd<hf, 64> o = (h ? o1 : o0).template replicate_vs_w_hs<16, 1, 4, 0>(0);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int k = (h * 4 + i) * 64;
            es::simd<uint32_t, 16> b = u.template select<16, 1>(k / 4);
            const es::simd<hf, 64> q = es::simd<uint8_t, 64>(b.template bit_cast_view<uint8_t>());
            es::simd<hf, 64> y = q * r + o;
            y = es::min(y, es::simd<hf, 64>(hf(127.0f)));   // 128 when the two Q6_K scales are opposite
            y += hf(1536.0f);
            w.template select<64, 1>(k) = y.template bit_cast_view<int8_t>().template select<64, 2>(0);
        }
    }
}

struct Q6 {
    static constexpr int WORDS = 840, UNIT = 128;   // dwords per tile, K per thread unit
    ESIMD_INLINE static void codes(const es::simd<uint32_t, 128>& ql, const es::simd<uint32_t, 128>& qh,
                                   const es::simd<uint32_t, 16>& sc, const es::simd<float, 16>& d, int q,
                                   es::simd<int8_t, 512>& w, es::simd<float, 16>& s) SYCL_ESIMD_FUNCTION {
        const es::simd<uint32_t, 128> u = ((ql >> uint32_t(q >> 1) * 4u) & 0x0F0F0F0Fu) |
                                          (((qh >> uint32_t(q) * 2u) & 0x03030303u) << 4u);
        es::simd<uint32_t, 16> v = sc << (16u - 16u * uint32_t(q & 1));
        const es::simd<int32_t, 16> t = v.template bit_cast_view<int32_t>();
        const es::simd<float, 16> a = es::simd<int32_t, 16>(es::simd<int32_t, 16>(t << 8) >> 24);
        const es::simd<float, 16> b = es::simd<int32_t, 16>(t >> 24);
        es::simd<float, 16> top = b;
        top.merge(a, es::abs(a) >= es::abs(b));
        s = d * top * 0.25f;
        top.merge(1.0f, top == 0.0f);
        const es::simd<float, 16> inv = 4.0f / top;
        const es::simd<hf, 16> r0 = es::simd<float, 16>(a * inv), r1 = es::simd<float, 16>(b * inv);
        fold(u, r0, es::simd<hf, 16>(r0 * hf(-32.0f)), r1, es::simd<hf, 16>(r1 * hf(-32.0f)), w);
    }
    ESIMD_INLINE static es::simd<float, 16> scale(const uint32_t* t) SYCL_ESIMD_FUNCTION {
        es::simd<uint32_t, 8> v = dp::load_stream_cached<uint32_t, 8>(t + 832);
        return es::simd<float, 16>(v.template bit_cast_view<hf>());
    }
    // Block b (32 K) of the tile at t.
    ESIMD_INLINE static void block(const uint32_t* t, int b, es::simd<int8_t, 512>& w,
                                   es::simd<float, 16>& s) SYCL_ESIMD_FUNCTION {
        const int H = b >> 2, q = b & 3;
        const es::simd<uint32_t, 128> ql = load128(t + H * 256 + (q & 1) * 128), qh = load128(t + 512 + H * 128);
        const es::simd<uint32_t, 16> sc = dp::load_stream_cached<uint32_t, 16>(t + 768 + (2 * H + (q >> 1)) * 16);
        codes(ql, qh, sc, scale(t), q, w, s);
    }
    // Every block of unit u (UNIT K) of the tile at t, each byte loaded once: f(block, w, s).
    template <class F>
    ESIMD_INLINE static void unit(const uint32_t* t, int u, F&& f) SYCL_ESIMD_FUNCTION {
        const es::simd<uint32_t, 128> qh = load128(t + 512 + u * 128);
        es::simd<uint32_t, 32> sc = dp::load_stream_cached<uint32_t, 32>(t + 768 + u * 32);
        const es::simd<float, 16> d = scale(t);
        #pragma unroll
        for (int l = 0; l < 2; ++l) {
            const es::simd<uint32_t, 128> ql = load128(t + u * 256 + l * 128);
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                es::simd<int8_t, 512> w;
                es::simd<float, 16> s;
                codes(ql, qh, sc.template select<16, 1>(p * 16), d, p * 2 + l, w, s);
                f(u * 4 + p * 2 + l, w, s);
            }
        }
    }
    // The two blocks of unit u that share low-bit plane l: f(block, w, s).
    template <class F>
    ESIMD_INLINE static void half_unit(const uint32_t* t, int u, int l, F&& f) SYCL_ESIMD_FUNCTION {
        const es::simd<uint32_t, 128> ql = load128(t + u * 256 + l * 128), qh = load128(t + 512 + u * 128);
        es::simd<uint32_t, 32> sc = dp::load_stream_cached<uint32_t, 32>(t + 768 + u * 32);
        const es::simd<float, 16> d = scale(t);
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            es::simd<int8_t, 512> w;
            es::simd<float, 16> s;
            codes(ql, qh, sc.template select<16, 1>(p * 16), d, p * 2 + l, w, s);
            f(u * 4 + p * 2 + l, w, s);
        }
    }
    ESIMD_INLINE static es::simd<uint32_t, 128> load128(const uint32_t* p) SYCL_ESIMD_FUNCTION {
        es::simd<uint32_t, 128> v;
        v.template select<64, 1>(0) = dp::load_stream_cached<uint32_t, 64>(p);
        v.template select<64, 1>(64) = dp::load_stream_cached<uint32_t, 64>(p + 64);
        return v;
    }
};

struct Q5 {
    static constexpr int WORDS = 704, UNIT = 64;
    ESIMD_INLINE static void codes(const es::simd<uint32_t, 128>& ql, const es::simd<uint32_t, 128>& qh,
                                   const es::simd<float, 16>& ds, const es::simd<float, 16>& dm, int b,
                                   es::simd<int8_t, 512>& w, es::simd<float, 16>& s) SYCL_ESIMD_FUNCTION {
        const es::simd<uint32_t, 128> u = ((ql >> uint32_t(b & 1) * 4u) & 0x0F0F0F0Fu) |
                                          (((qh >> uint32_t(b)) & 0x01010101u) << 4u);
        const es::simd<float, 16> hi = ds * 31.0f - dm;
        s = es::max(es::simd<float, 16>(es::abs(hi)), es::simd<float, 16>(es::abs(dm))) * (1.0f / 127.0f);
        es::simd<float, 16> div = s;
        div.merge(1.0f, s == 0.0f);
        const es::simd<float, 16> inv = 1.0f / div;
        const es::simd<hf, 16> r = es::simd<float, 16>(ds * inv), o = es::simd<float, 16>(dm * -inv);
        fold(u, r, o, r, o, w);
    }
    ESIMD_INLINE static void block(const uint32_t* t, int b, es::simd<int8_t, 512>& w,
                                   es::simd<float, 16>& s) SYCL_ESIMD_FUNCTION {
        const es::simd<uint32_t, 64> hdr = dp::load_stream_cached<uint32_t, 64>(t);
        const es::simd<uint32_t, 128> qh = Q6::load128(t + 64), ql = Q6::load128(t + 192 + (b >> 1) * 128);
        es::simd<float, 16> d1, m1, d2, m2;
        dp::decode_k45_scales_16(hdr, b >> 1, d1, m1, d2, m2);
        if (b & 1) codes(ql, qh, d2, m2, b, w, s);
        else codes(ql, qh, d1, m1, b, w, s);
    }
    template <class F>
    ESIMD_INLINE static void unit(const uint32_t* t, int u, F&& f) SYCL_ESIMD_FUNCTION {
        const es::simd<uint32_t, 64> hdr = dp::load_stream_cached<uint32_t, 64>(t);
        const es::simd<uint32_t, 128> qh = Q6::load128(t + 64), ql = Q6::load128(t + 192 + u * 128);
        es::simd<float, 16> d1, m1, d2, m2;
        dp::decode_k45_scales_16(hdr, u, d1, m1, d2, m2);
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            es::simd<int8_t, 512> w;
            es::simd<float, 16> s;
            codes(ql, qh, p ? d2 : d1, p ? m2 : m1, u * 2 + p, w, s);
            f(u * 2 + p, w, s);
        }
    }
};

template <class Q> inline size_t weight_bytes(int N, int K) noexcept { return size_t(N / 16) * (K / 256) * Q::WORDS * 4; }

// Format-specific plane initializer without calling i8::plane() (avoids Q8 p.d pointer UB past Q5_K/Q6_K weights).
template <class Q, class T>
ESIMD_INLINE Plane<T> plane(const Args<T>& a, int col) SYCL_ESIMD_FUNCTION {
    Plane<T> p;
    const int g = a.G > 1 ? col / a.N0 : 0;
    const bool second = a.G == 1 && col >= a.N0;
    p.N = second ? a.N1 : a.N0;
    p.n0 = second ? col - a.N0 : col - g * a.N0;
    p.w = reinterpret_cast<const uint32_t*>(second ? a.W1 : a.W0) + size_t(g) * (size_t(a.N0 / 16) * (a.K / 256) * Q::WORDS);
    p.d = nullptr;
    p.x = reinterpret_cast<const uint32_t*>(a.X + size_t(g) * a.K);
    p.scale = a.scale + size_t(g) * ((a.M + 31) / 32 * 32);
    p.y = (second ? a.Y1 : a.Y0) + size_t(g) * a.N0;
    p.yp = p.N * a.G;
    p.ww = unsigned(a.K) - 1u;
    p.dw = unsigned(a.K / 16) - 1u;
    p.nh = unsigned(p.N) - 1u;
    p.xw = unsigned(a.K) - 1u;
    p.xp = unsigned(a.K * a.G) - 1u;
    p.mh = unsigned(a.M) - 1u;
    return p;
}
template <class Q, class T>
ESIMD_INLINE const uint32_t* tile_at(const Plane<T>& p, int K, int n, int k) SYCL_ESIMD_FUNCTION {
    return p.w + (size_t(n / 16) * (K / 256) + k / 256) * Q::WORDS;
}

// Many rows: i8::TeamKernel with folded tiles. A thread owns 32 rows x 16 columns, a work-group 32 WM rows x 16 WN columns.
// Each 32-K block of a column tile is folded once per work-group and shared through SLM, in three buffers with a split
// barrier; the folding threads rotate when a step has fewer blocks than threads. FP16 results: two threads swap tiles through SLM, so that every store covers whole
// cache lines.
// SK (Wave-28Z, B70_DSV41_Q6K5K_UNIT_STAGE): the K that a folding thread takes, 32 (Wave-28E), 64 or Q::UNIT. More K load
// fewer bytes twice (Q6_K: 8960, 4736, 3360 B per tile) but leave the folding to fewer threads. The folded blocks are the same.
template <class Q, int WM, int WN, class T, bool ROPE = false, int SK = 32>
struct TeamKernel : Props {
    static constexpr bool HALF = !std::is_same_v<T, float>;
    static_assert(!HALF || WN == 2);
    static constexpr int kWM = WM, kWN = WN, MT = 4, WG = WM * WN, ROWS = 32 * WM, COLS = 16 * WN, NB = 3;
    // At most 2 KB of SLM per thread, so that every hardware thread of an Xe core can be resident.
    static constexpr int KC = WM < 4 ? 64 : (WM >= 8 ? 256 : 128) / (HALF && WM < 16 ? 2 : 1);
    static constexpr uint32_t DOFF = COLS * KC, BUF = DOFF + WN * (KC / 32) * 64;
    static constexpr uint32_t SWAP = NB * BUF, SLM = SWAP + (HALF ? WG * MT * 256 : 0);
    static_assert(SLM <= 2048 * WG && WG <= 64);
    Args<T> a;

    static constexpr int UK = SK <= Q::UNIT && KC >= Q::UNIT ? SK : 32;   // K per folding thread
    static constexpr int UNITS = WN * (KC / UK);
    static_assert(UNITS <= WG);

    // Step b, one unit (UK K x 16 columns) for each of the first UNITS threads from b * UNITS on.
    ESIMD_INLINE void stage(const Plane<T>& p, int t, int b, uint32_t buf) const SYCL_ESIMD_FUNCTION {
        constexpr auto al = es::properties{es::alignment<64>};
        const int u = (t + b * UNITS) % WG;
        if (u >= UNITS) return;
        if constexpr (UK != 32) {
            const int c = u % WN, k = b * KC + u / WN * UK;
            const auto put = [&](int i, es::simd<int8_t, 512>& w, const es::simd<float, 16>& d) SYCL_ESIMD_FUNCTION {
                const uint32_t o = uint32_t(i % (KC / 32) * WN + c);
                es::slm_block_store<int8_t, 256>(buf + o * 512u, w.template select<256, 1>(0), al);
                es::slm_block_store<int8_t, 256>(buf + o * 512u + 256u, w.template select<256, 1>(256), al);
                es::slm_block_store<float, 16>(buf + DOFF + o * 64u, d, al);
            };
            const uint32_t* const tile = tile_at<Q>(p, a.K, p.n0 + c * 16, k);
            if constexpr (UK == Q::UNIT) Q::unit(tile, k % 256 / UK, put);
            else Q::half_unit(tile, k % 256 / Q::UNIT, k % Q::UNIT / UK, put);
            return;
        }
        const int c = u % WN, kb = u / WN, k = b * KC + kb * 32;
        es::simd<int8_t, 512> w;
        es::simd<float, 16> d;
        Q::block(tile_at<Q>(p, a.K, p.n0 + c * 16, k), (k / 32) % 8, w, d);
        es::slm_block_store<int8_t, 256>(buf + uint32_t(u) * 512u, w.template select<256, 1>(0), al);
        es::slm_block_store<int8_t, 256>(buf + uint32_t(u) * 512u + 256u, w.template select<256, 1>(256), al);
        es::slm_block_store<float, 16>(buf + DOFF + uint32_t(u) * 64u, d, al);
    }

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<SLM>();
        constexpr auto al = es::properties{es::alignment<64>};
        const int lm = int(it.get_local_id(0)), ln = int(it.get_local_id(1)), t = lm * WN + ln, M = a.M;
        const int m0 = int(it.get_group(0)) * ROWS + lm * 32;
        const Plane<T> p = plane<Q>(a, int(it.get_group(1)) * COLS);
        const int n0 = p.n0 + ln * 16;
        const bool live = m0 < M;   // the others still stage and meet every barrier

        es::simd<float, 128> acc[MT];
        #pragma unroll
        for (int i = 0; i < MT; ++i) acc[i] = 0.0f;
        es::simd<float, 16> dsum = 0.0f;
        const es::simd<int32_t, 128> bias = kBias;

        const int blocks = a.K / KC;
        stage(p, t, 0, 0u);
        es::barrier();
        #pragma unroll 1
        for (int b = 0; b < blocks; ++b) {
            // Step b + 1 goes to the buffer of step b - 2, which every thread had read when it signalled in step b - 1.
            if (b + 1 < blocks) stage(p, t, b + 1, uint32_t((b + 1) % NB) * BUF);
            es::fence<es::memory_kind::local, es::fence_flush_op::none, es::fence_scope::group>();
            esx::split_barrier<esx::split_barrier_action::signal>();
            const uint32_t buf = uint32_t(b % NB) * BUF;
            if (live) {
                #pragma unroll 1
                for (int j = 0; j < KC / 64; ++j) {
                    es::simd<uint32_t, 128> x[MT];   // [K, K + 32][8 rows][32]; rows from M on read as zero
                    #pragma unroll
                    for (int mi = 0; mi < MT; ++mi)
                        x[mi] = esx::lsc_load_2d<uint32_t, 8, 8, 2, false, false>(
                            p.x, p.xw, p.mh, p.xp, (b * KC + j * 64) / 4, m0 + mi * 8);
                    #pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const uint32_t i = uint32_t((j * 2 + h) * WN + ln);
                        es::simd<int8_t, 512> w;
                        w.template select<256, 1>(0)   = es::slm_block_load<int8_t, 256>(buf + i * 512u, al);
                        w.template select<256, 1>(256) = es::slm_block_load<int8_t, 256>(buf + i * 512u + 256u, al);
                        es::simd<float, 16> d = es::slm_block_load<float, 16>(buf + DOFF + i * 64u, al);
                        if (h) d = -d;
                        dsum += d;
                        #pragma unroll
                        for (int mi = 0; mi < MT; ++mi)
                            mac(acc[mi], bias, w, x[mi].template bit_cast_view<int8_t>().template select<256, 1>(h * 256), d);
                    }
                }
            }
            esx::split_barrier<esx::split_barrier_action::wait>();
        }
        if (live) {
            const es::simd<float, 32> s = es::block_load<float, 32>(p.scale + m0, al);
            const es::simd<float, 16> neg = -sycl::bit_cast<float>(kBias);
            #pragma unroll
            for (int mi = 0; mi < MT; ++mi) {
                const int m = m0 + mi * 8;
                es::simd<float, 128> y;
                #pragma unroll
                for (int r = 0; r < 8; ++r)
                    y.template select<16, 1>(r * 16) =
                        esx::fma<float, 16>(dsum, neg, acc[mi].template select<16, 1>(r * 16)) * float(s[mi * 8 + r]);
                if constexpr (ROPE) {
                    const int rt = rope_tile(n0);
                    if (rt >= 0) {
                        #pragma unroll
                        for (int r = 0; r < 8; ++r)
                            if (m + r < M)
                                y.template select<16, 1>(r * 16) = bal::detail::rope16(
                                    y.template select<16, 1>(r * 16), a.cs + size_t(m + r) * bal::kCsPitch, rt, a.zero);
                    }
                }
                if constexpr (HALF)
                    es::slm_block_store<hf, 128>(SWAP + uint32_t((lm * MT + mi) * 2 + ln) * 256u, half_out<ROPE, 128>(y), al);
                else store_tile<T, 16>(p, M, m, n0, y);
            }
        }
        if constexpr (HALF) {
            es::barrier();
            if (live) {
                #pragma unroll
                for (int i = 0; i < MT / 2; ++i) {
                    const int mi = ln * (MT / 2) + i;
                    const uint32_t o = SWAP + uint32_t(lm * MT + mi) * 512u;
                    es::simd<hf, 128> l = es::slm_block_load<hf, 128>(o, al), r = es::slm_block_load<hf, 128>(o + 256u, al);
                    es::simd<hf, 256> v;
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        v.template select<16, 1>(j * 32)      = l.template select<16, 1>(j * 16);
                        v.template select<16, 1>(j * 32 + 16) = r.template select<16, 1>(j * 16);
                    }
                    store_tile<hf, 32>(p, M, m0 + mi * 8, p.n0, v);
                }
            }
        }
    }
};

// The weights of i8::WideTileKernel, folded 64 K at a time as in TeamKernel.
template <class Q>
struct FoldTiles {
    static constexpr int UK = 64;
    template <class T>
    ESIMD_INLINE static Plane<T> plane(const Args<T>& a, int col) SYCL_ESIMD_FUNCTION { return dsv41_q6k5k_int8::plane<Q>(a, col); }
    template <class T, class P>
    ESIMD_INLINE static void unit(const Plane<T>& p, int K, int n, int k, P&& put) SYCL_ESIMD_FUNCTION {
        const uint32_t* const tile = tile_at<Q>(p, K, n, k);
        const auto f = [&](int b, es::simd<int8_t, 512>& w, const es::simd<float, 16>& d) SYCL_ESIMD_FUNCTION { put(b & 3, w, d); };
        if constexpr (Q::UNIT == UK) Q::unit(tile, k % 256 / UK, f);
        else Q::half_unit(tile, k % 256 / Q::UNIT, k % Q::UNIT / UK, f);
    }
};

// Few rows: i8::SplitKernel with folded tiles. A work-group owns 32 rows x 16 WN columns; WK threads per 16 columns split K
// in units of Q::UNIT, read and fold their own weights, and add up through SLM.
template <class Q, int WK, int WN, class T, bool ROPE = false, bool CAT = false>
struct SplitKernel : Props {
    static constexpr int kWM = WK, kWN = WN, MT = 4, WG = WK * WN, ROWS = 32, COLS = 16 * WN;
    static_assert((std::is_same_v<T, float> || WN == 2) && !(CAT && ROPE));
    static constexpr uint32_t SLM = uint32_t(WG) * MT * 512u;
    static_assert(SLM <= 128 * 1024 && WG <= 64);
    static constexpr bool CAT_IN = CAT && std::is_same_v<T, float>;   // CAT: wo_a writes, wo_b reads cat tiles
    Args<T> a;

    ESIMD_INLINE void cat_block(int m0, int block, int live, es::simd<float, 128> (&acc)[MT], const es::simd<int32_t, 128>& bias,
                                const es::simd<int8_t, 512>& w, const es::simd<float, 16>& d) const SYCL_ESIMD_FUNCTION {
        constexpr auto al = es::properties{es::alignment<64>};
        const int8_t* c = cat_tile(a.X, m0, block);
        es::simd<float, 32> s = es::block_load<float, 32>(reinterpret_cast<const float*>(c + 1024), al);
        es::simd<float, 32> off = s * -sycl::bit_cast<float>(kBias);
        es::simd<int8_t, 256> x[MT];
        #pragma unroll
        for (int mi = 0; mi < MT; ++mi)
            if (mi < live) x[mi] = es::block_load<int8_t, 256>(c + mi * 256, al);
        #pragma unroll
        for (int mi = 0; mi < MT; ++mi)
            if (mi < live) mac_cat(acc[mi], bias, w, x[mi], d, s.template select<8, 1>(mi * 8), off.template select<8, 1>(mi * 8));
    }

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<SLM>();
        constexpr auto al = es::properties{es::alignment<64>};
        const int tk = int(it.get_local_id(0)), ln = int(it.get_local_id(1)), t = tk * WN + ln, M = a.M;
        const int m0 = int(it.get_group(0)) * ROWS;
        const Plane<T> p = plane<Q>(a, int(it.get_group(1)) * COLS);
        const int n0 = p.n0 + ln * 16;

        es::simd<float, 128> acc[MT];
        #pragma unroll
        for (int i = 0; i < MT; ++i) acc[i] = 0.0f;
        es::simd<float, 16> dsum = 0.0f;
        const es::simd<int32_t, 128> bias = kBias;
        const int live = M - m0 > 24 ? 4 : (M - m0 + 7) / 8;
        #pragma unroll 1
        for (int u = tk; u < a.K / Q::UNIT; u += WK) {
            const int k0 = u * Q::UNIT, kt = k0 / 256 * 256;
            Q::unit(tile_at<Q>(p, a.K, n0, k0), (k0 - kt) / Q::UNIT,
                    [&](int b, const es::simd<int8_t, 512>& w, es::simd<float, 16> d) SYCL_ESIMD_FUNCTION {
                if constexpr (CAT_IN) {
                    cat_block(m0, kt / 32 + b, live, acc, bias, w, d);
                    return;
                }
                es::simd<uint32_t, 64> x[MT];
                #pragma unroll
                for (int mi = 0; mi < MT; ++mi)
                    if (mi < live)
                        x[mi] = esx::lsc_load_2d<uint32_t, 8, 8, 1, false, false>(
                            p.x, p.xw, p.mh, p.xp, kt / 4 + b * 8, m0 + mi * 8);
                if (b & 1) d = -d;
                dsum += d;
                #pragma unroll
                for (int mi = 0; mi < MT; ++mi)
                    if (mi < live) mac(acc[mi], bias, w, x[mi].template bit_cast_view<int8_t>(), d);
            });
        }
        const es::simd<float, 16> off = dsum * -sycl::bit_cast<float>(kBias);
        #pragma unroll
        for (int mi = 0; mi < MT; ++mi) {
            #pragma unroll
            for (int r = 0; r < 8; ++r) acc[mi].template select<16, 1>(r * 16) += off;
            const uint32_t o = uint32_t((t * MT + mi) * 512);
            es::slm_block_store<float, 64>(o, acc[mi].template select<64, 1>(0), al);
            es::slm_block_store<float, 64>(o + 256u, acc[mi].template select<64, 1>(64), al);
        }
        es::barrier();
        // Row by row; every store is one whole cache line: 16 FP32 or 32 FP16 columns.
        const int rows = M - m0 < 32 ? M - m0 : 32;
        const auto sum = [&](int m, int c) SYCL_ESIMD_FUNCTION {
            es::simd<float, 16> v = es::slm_block_load<float, 16>(uint32_t(c * MT * 512 + m * 64), al);
            #pragma unroll
            for (int k = 1; k < WK; ++k)
                v += es::slm_block_load<float, 16>(uint32_t((k * WN + c) * MT * 512 + m * 64), al);
            if constexpr (CAT_IN) return v;
            else return es::simd<float, 16>(v * float(es::block_load<float, 1>(p.scale + m0 + m, es::properties{es::alignment<4>})[0]));
        };
        if constexpr (std::is_same_v<T, float>) {
            #pragma unroll 1
            for (int m = tk; m < rows; m += WK) {
                es::simd<float, 16> v = sum(m, ln);
                if constexpr (ROPE) {
                    const int rt = rope_tile(n0);
                    if (rt >= 0) v = bal::detail::rope16(v, a.cs + size_t(m0 + m) * bal::kCsPitch, rt, a.zero);
                }
                es::block_store<float, 16>(p.y + size_t(m0 + m) * p.yp + n0, v, al);
            }
        } else if constexpr (CAT) {
            // 32 / WG whole rows per thread: whole cache lines again.
            constexpr int R = 32 / WG;
            static_assert(R >= 2 && R * WG == 32);
            int8_t* const ct = cat_tile(reinterpret_cast<int8_t*>(a.Y0), m0, int(it.get_group(1)));
            es::simd<hf, R * 32> v;
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                es::simd<float, 32> f;
                f.template select<16, 1>(0) = sum(t * R + r, 0);
                f.template select<16, 1>(16) = sum(t * R + r, 1);
                v.template select<32, 1>(r * 32) = to_half<32>(f);
            }
            es::simd<int8_t, R * 32> x;
            es::simd<float, R> s;
            round_cat<R>(v, x, s);
            es::block_store<int8_t, R * 32>(ct + t * R * 32, x, al);
            es::block_store<float, R>(reinterpret_cast<float*>(ct + 1024) + t * R, s, es::properties{es::alignment<R * 4>});
        } else {
            #pragma unroll 1
            for (int m = t; m < rows; m += WG) {
                es::simd<float, 32> v;
                #pragma unroll
                for (int c = 0; c < 2; ++c) {
                    es::simd<float, 16> y = sum(m, c);
                    if constexpr (ROPE) {
                        const int rt = rope_tile(p.n0 + c * 16);
                        if (rt >= 0) y = bal::detail::rope16(y, a.cs + size_t(m0 + m) * bal::kCsPitch, rt, a.zero);
                    }
                    v.template select<16, 1>(c * 16) = y;
                }
                es::block_store<hf, 32>(p.y + size_t(m0 + m) * p.yp + p.n0, half_out<ROPE, 32>(v), al);
            }
        }
    }
};

// ---------------------------------------------------------------------------------------------------------------------
// Launchers for the DeepSeek-V4.1 shapes. Weights are XMX tiles, scratch is 64-byte aligned, holds rows_bytes(M, K, G) and
// overlaps neither the inputs nor the outputs. X may be FP16 or FP32.
// ---------------------------------------------------------------------------------------------------------------------
using i8::kEmbd, i8::kFf, i8::kQLora, i8::kKv, i8::kQDim, i8::kOCat, i8::kOLora, i8::kOIn, i8::kOGroups;

inline bool wo_a_wins(int M) noexcept { return rows_ok(M); }
inline bool wo_b_wins(int M) noexcept { return rows_ok(M); }
inline bool dual_qkv_wins(int M) noexcept { return rows_ok(M); }
inline bool wqb_wins(int M) noexcept { return rows_ok(M); }
inline bool shexp_wins(int M) noexcept { return rows_ok(M); }
inline constexpr int kEngramN = 25600, kEngramK = 6144;
inline bool engram_kv_wins(int M) noexcept { return rows_ok(M); }

// B70_DSV41_Q6K5K_UNIT_STAGE: 1 (default) the measured choice, 0 the 32-K staging of Wave-28E. Writable in code, and setting
// unit_stage() to 64 / 128 forces that many K so tests can compare them (env parsing accepts "0" -> 0, else 1). Card-4
// cold-DRAM ABBA over 32 K: 64 K 1.02x .. 1.14x at 64 .. 512 rows on every shape (wo_a from 129 to 384 rows only);
// 128 K 1.09x .. 1.22x on wo_b and engram_kv at 129 .. 256 rows, but down to 0.86x where fewer threads of a group are idle.
// KC = 64 has nothing to share for Q6_K.
inline int& unit_stage() noexcept {
    static int mode = [] {
        const char* e = std::getenv("B70_DSV41_Q6K5K_UNIT_STAGE");
        if (!e || !*e) return 1;
        return (e[0] == '0' && e[1] == '\0') ? 0 : 1;
    }();
    return mode;
}
template <class Q, int WM, int WN, class T, bool ROPE = false>
inline void submit_team(sycl::queue& q, const Args<T>& a, int best = 64) {
    const int sk = unit_stage() == 1 ? best : unit_stage();
    if constexpr (TeamKernel<Q, WM, WN, T, ROPE, 128>::UK == 128)
        if (sk == 128) return void(i8::submit<TeamKernel<Q, WM, WN, T, ROPE, 128>>(q, a));
    if constexpr (TeamKernel<Q, WM, WN, T, ROPE, 64>::UK == 64)
        if (sk == 64) return void(i8::submit<TeamKernel<Q, WM, WN, T, ROPE, 64>>(q, a));
    i8::submit<TeamKernel<Q, WM, WN, T, ROPE>>(q, a);
}

template <class Q, bool ROPE>
inline void gemm(sycl::queue& q, const Args<float>& a) {
    if (a.M <= 32) i8::submit<SplitKernel<Q, 4, 1, float, ROPE>>(q, a);
    else if (a.M <= 128) submit_team<Q, 4, 2, float, ROPE>(q, a);
    else if (a.M <= 256) submit_team<Q, 8, 2, float, ROPE>(q, a, !ROPE && Q::UNIT == 128 ? 128 : 64);
    else submit_team<Q, 16, 2, float, ROPE>(q, a);
}

inline constexpr bool wo_a_tile_wins(int M) noexcept { return M > 128 && (M <= 224 || M > 256); }   // 1.03-1.10x, 0.96-0.97x below
// v2: no idle threads at 33..128 rows, 1.36 / 1.31 / 1.14x at 33 / 48 / 64 and 1.07 / 1.11x at 96 / 128.
inline void wo_a_q6k_gemm(sycl::queue& q, const uint8_t* W, const Rows& r, hf* y, int M, bool v2) {
    const Args<hf> a{W, nullptr, r.x, r.scale, y, nullptr, nullptr, kOLora, 0, kOIn, M, kOGroups, 0u};
    if (i8::team_pipe() && wo_a_tile_wins(M)) {
        if (M <= 224) i8::submit<i8::WideTileKernel<FoldTiles<Q6>, 8, 2, 128, hf>>(q, a);
        else i8::submit<i8::WideTileKernel<FoldTiles<Q6>, 16, 2, 128, hf>>(q, a);
    } else if (M <= 32) i8::submit<SplitKernel<Q6, 4, 2, hf>>(q, a);
    else if (v2 && M <= 64) i8::submit<SplitKernel<Q6, 2, 2, hf>>(q, a);
    else if (v2 && M <= 128) submit_team<Q6, 4, 2, hf>(q, a);
    else if (M <= 256) submit_team<Q6, 8, 2, hf>(q, a);
    else submit_team<Q6, 16, 2, hf>(q, a, M <= 384 ? 64 : 32);
}

// Wave-28M: i8::try_wo_a_prequant for the Q6_K blocks, up to 128 rows since Wave-35.
[[nodiscard]] inline bool try_wo_a_prequant(sycl::queue& q, const uint8_t* W, const Rows& r, hf* y, int M) {
    if (!wo_a_wins(M) || M > 128) return false;
    const size_t m = size_t(M);
    if (!io_ok(q, {{y, m * kOCat * 2}, {r.x, m * kOIn * kOGroups}, {r.scale, pad32(M) * kOGroups * 4},
                   {W, weight_bytes<Q6>(kOCat, kOIn)}}, 1)) return false;
    wo_a_q6k_gemm(q, W, r, y, M, true);
    return true;
}

// y [M, 8192] FP16 = eight Q6_K groups of x [M, 32768]. scratch: rows_bytes(M, 4096, 8).
template <class X>
[[nodiscard]] inline bool try_wo_a(sycl::queue& q, const uint8_t* W, const X* x, void* scratch, hf* y, int M,
                                   bool v2 = true) {
    if (!wo_a_wins(M)) return false;
    const size_t m = size_t(M);
    if (!io_ok(q, {{y, m * kOCat * 2}, {scratch, rows_bytes(M, kOIn, kOGroups)}, {x, m * kQDim * sizeof(X)},
                   {W, weight_bytes<Q6>(kOCat, kOIn)}}, 2)) return false;
    const Rows r = rows_at(scratch, M, kOIn, kOGroups);
    launch_quant(q, FromRows<X>{x}, r, M, kOIn, kOGroups);
    wo_a_q6k_gemm(q, W, r, y, M, v2);
    return true;
}

// y [M, 5120] = x [M, 8192] FP16 . W^T, Q6_K. scratch: rows_bytes(M, 8192).
[[nodiscard]] inline bool try_wo_b(sycl::queue& q, const uint8_t* W, const hf* x, void* scratch, float* y, int M,
                                   bool v2 = true) {
    if (!wo_b_wins(M)) return false;
    const size_t m = size_t(M);
    if (!io_ok(q, {{y, m * kEmbd * 4}, {scratch, rows_bytes(M, kOCat)}, {x, m * kOCat * 2},
                   {W, weight_bytes<Q6>(kEmbd, kOCat)}}, 2)) return false;
    const Rows r = rows_at(scratch, M, kOCat);
    launch_quant(q, FromRows<hf>{x}, r, M, kOCat);
    const Args<float> a{W, nullptr, r.x, r.scale, y, nullptr, nullptr, kEmbd, 0, kOCat, M, 1, 0u};
    if (v2 && M > 32 && M <= 64) i8::submit<SplitKernel<Q6, 3, 1, float>>(q, a);   // 1.04-1.17x
    else if (i8::try_wide_tile<FoldTiles<Q6>>(q, a)) {}
    else gemm<Q6, false>(q, a);
    return true;
}

// Wave-28S: i8::try_wo_ab_prequant for the Q6_K blocks, and the same from FP16 or FP32 rows x [M, 32768]
// (scratch: rows_bytes(M, 4096, 8)).
inline bool wo_ab_wins(int M) noexcept { return i8::wo_ab_wins(M); }
[[nodiscard]] inline bool try_wo_ab_prequant(sycl::queue& q, const uint8_t* Wa, const uint8_t* Wb, const Rows& r, void* cat,
                                             float* y, int M) {
    if (!wo_ab_wins(M)) return false;
    const size_t m = size_t(M);
    if (!io_ok(q, {{y, m * kEmbd * 4}, {cat, cat_bytes(M)}, {r.x, m * kQDim}, {r.scale, pad32(M) * kOGroups * 4},
                   {Wa, weight_bytes<Q6>(kOCat, kOIn)}, {Wb, weight_bytes<Q6>(kEmbd, kOCat)}}, 2)) return false;
    i8::submit<SplitKernel<Q6, 4, 2, hf, false, true>>(
        q, Args<hf>{Wa, nullptr, r.x, r.scale, static_cast<hf*>(cat), nullptr, nullptr, kOLora, 0, kOIn, M, kOGroups, 0u});
    i8::submit<SplitKernel<Q6, 6, 1, float, false, true>>(   // 1.18x over the 4-way split
        q, Args<float>{Wb, nullptr, static_cast<const int8_t*>(cat), nullptr, y, nullptr, nullptr, kEmbd, 0, kOCat, M, 1, 0u});
    return true;
}
template <class X>
[[nodiscard]] inline bool try_wo_ab(sycl::queue& q, const uint8_t* Wa, const uint8_t* Wb, const X* x, void* scratch, void* cat,
                                    float* y, int M) {
    if (!wo_ab_wins(M)) return false;
    const size_t m = size_t(M);
    if (!io_ok(q, {{y, m * kEmbd * 4}, {cat, cat_bytes(M)}, {scratch, rows_bytes(M, kOIn, kOGroups)}, {x, m * kQDim * sizeof(X)},
                   {Wa, weight_bytes<Q6>(kOCat, kOIn)}, {Wb, weight_bytes<Q6>(kEmbd, kOCat)}}, 3)) return false;
    const Rows r = rows_at(scratch, M, kOIn, kOGroups);
    launch_quant(q, FromRows<X>{x}, r, M, kOIn, kOGroups);
    return dsv41_q6k5k_int8::try_wo_ab_prequant(q, Wa, Wb, r, cat, y, M);   // qualified: i8 has one too
}

inline void dual_qkv_q6k_gemm(sycl::queue& q, const uint8_t* Wq, const uint8_t* Wkv, const Rows& r, float* yq, float* ykv,
                              int M, bool v2) {
    const Args<float> a{Wq, Wkv, r.x, r.scale, yq, ykv, nullptr, kQLora, kKv, kEmbd, M, 1, 0u};
    if (v2 && M <= 32) i8::submit<SplitKernel<Q6, 10, 1, float>>(q, a);        // 40 units of K split evenly, 1.04x
    else if (M <= (v2 ? 64 : 32)) i8::submit<SplitKernel<Q6, 8, 1, float>>(q, a);   // 33..64 rows: 1.10-1.15x
    else if (M <= 128) i8::submit<SplitKernel<Q6, 4, 1, float>>(q, a);
    else if (M <= 256 && i8::dual_qkv_m256()) submit_team<Q6, 8, 2, float>(q, a);   // Wave-29J, the bits of the next line
    else submit_team<Q6, 16, 2, float>(q, a);
}
// yq [M, 1280] and ykv [M, 512] from one x [M, 5120], both Q6_K. scratch: rows_bytes(M, 5120).
[[nodiscard]] inline bool try_dual_qkv(sycl::queue& q, const uint8_t* Wq, const uint8_t* Wkv, const float* x, void* scratch,
                                       float* yq, float* ykv, int M, bool v2 = true) {
    if (!dual_qkv_wins(M)) return false;
    const size_t m = size_t(M);
    if (!io_ok(q, {{yq, m * kQLora * 4}, {ykv, m * kKv * 4}, {scratch, rows_bytes(M, kEmbd)}, {x, m * kEmbd * 4},
                   {Wq, weight_bytes<Q6>(kQLora, kEmbd)}, {Wkv, weight_bytes<Q6>(kKv, kEmbd)}}, 3)) return false;
    const Rows r = rows_at(scratch, M, kEmbd);
    launch_quant(q, FromRows<float>{x}, r, M, kEmbd);
    dual_qkv_q6k_gemm(q, Wq, Wkv, r, yq, ykv, M, v2);
    return true;
}
// Wave-29A: i8::can_ / try_dual_qkv_prequant for the Q6_K blocks.
[[nodiscard]] inline bool can_dual_qkv_prequant(const sycl::queue& q, const uint8_t* Wq, const uint8_t* Wkv, const Rows& r,
                                                const float* yq, const float* ykv, int M) {
    if (!dual_qkv_wins(M)) return false;
    const size_t m = size_t(M);
    return io_ok(q, {{yq, m * kQLora * 4}, {ykv, m * kKv * 4}, {r.x, m * kEmbd}, {r.scale, pad32(M) * 4},
                     {Wq, weight_bytes<Q6>(kQLora, kEmbd)}, {Wkv, weight_bytes<Q6>(kKv, kEmbd)}}, 2);
}
[[nodiscard]] inline bool try_dual_qkv_prequant(sycl::queue& q, const uint8_t* Wq, const uint8_t* Wkv, const Rows& r,
                                                float* yq, float* ykv, int M, bool v2 = true) {
    if (!dsv41_q6k5k_int8::can_dual_qkv_prequant(q, Wq, Wkv, r, yq, ykv, M)) return false;   // qualified: i8 has one too
    dual_qkv_q6k_gemm(q, Wq, Wkv, r, yq, ykv, M, v2);
    return true;
}

// Wave-29M: i8::wqb_hf_wins for the Q6_K blocks: 1.01-1.02x at 17 .. 32 rows, 1.10-1.12x at 256 .. 512.
inline constexpr bool wqb_hf_wins(int M) noexcept { return M >= 256 || (M >= i8::kMinRows && M <= 32); }
template <class T>
inline void wqb_rope_gemm(sycl::queue& q, const uint8_t* W, const Rows& r, T* y, const float* cs, int M, bool v2) {
    const Args<T> a{W, nullptr, r.x, r.scale, y, nullptr, cs, kQDim, 0, kQLora, M, 1, 0u};
    if constexpr (!std::is_same_v<T, float>) {
        // The K split is part of the sum order, so it follows the FP32 kernel of the same width.
        if (M <= 32 && v2) i8::submit<SplitKernel<Q6, 2, 2, hf, true>>(q, a);
        else if (M <= 32) i8::submit<SplitKernel<Q6, 4, 2, hf, true>>(q, a);
        else if (M <= 256) submit_team<Q6, 8, 2, hf, true>(q, a);
        else submit_team<Q6, 16, 2, hf, true>(q, a);
    } else if (v2 && M <= 32) i8::submit<SplitKernel<Q6, 2, 1, float, true>>(q, a);                 // 1.05-1.06x
    else if (v2 && M > 32 && M <= 48) submit_team<Q6, 2, 2, float, true>(q, a);   // 1.08-1.10x; 64 rows tie
    else gemm<Q6, true>(q, a);
}
// y [M, 32768] = x [M, 1280] . W^T (Q6_K), then forward RoPE of the last 64 dims of every head from cs [M, 64], which
// the caller has filled (dsv41_unsloth_bal::try_launch_rope_cs_table). scratch: rows_bytes(M, 1280).
template <class X, class T>
[[nodiscard]] inline bool try_wqb_rope(sycl::queue& q, const uint8_t* W, const X* x, void* scratch, T* y,
                                       const float* cs, int M, bool v2 = true) {
    if (!wqb_wins(M) || (!std::is_same_v<T, float> && !dsv41_q6k5k_int8::wqb_hf_wins(M))) return false;
    const size_t m = size_t(M);
    if (!io_ok(q, {{y, m * kQDim * sizeof(T)}, {scratch, rows_bytes(M, kQLora)}, {x, m * kQLora * sizeof(X)}, {cs, m * bal::kCsPitch * 4},
                   {W, weight_bytes<Q6>(kQDim, kQLora)}}, 2)) return false;
    const Rows r = rows_at(scratch, M, kQLora);
    launch_quant(q, FromRows<X>{x}, r, M, kQLora);
    wqb_rope_gemm(q, W, r, y, cs, M, v2);
    return true;
}
// Wave-28X: i8::can_ / try_wqb_rope_prequant for the Q6_K blocks.
template <class T>
[[nodiscard]] inline bool can_wqb_rope_prequant(const sycl::queue& q, const uint8_t* W, const Rows& r, const T* y,
                                                const float* cs, int M) {
    if (!wqb_wins(M) || (!std::is_same_v<T, float> && !dsv41_q6k5k_int8::wqb_hf_wins(M))) return false;
    const size_t m = size_t(M);
    return io_ok(q, {{y, m * kQDim * sizeof(T)}, {r.x, m * kQLora}, {r.scale, pad32(M) * 4}, {cs, m * bal::kCsPitch * 4},
                     {W, weight_bytes<Q6>(kQDim, kQLora)}}, 1);
}
template <class T>
[[nodiscard]] inline bool try_wqb_rope_prequant(sycl::queue& q, const uint8_t* W, const Rows& r, T* y, const float* cs,
                                                int M, bool v2 = true) {
    if (!dsv41_q6k5k_int8::can_wqb_rope_prequant(q, W, r, y, cs, M)) return false;   // qualified: i8 has one too
    wqb_rope_gemm(q, W, r, y, cs, M, v2);
    return true;
}

// Wave-28J: engram_kv, y [M, 25600] = x [M, 6144] . W^T, Q6_K. scratch: rows_bytes(M, 6144).
template <class Src>
[[nodiscard]] inline bool try_engram_kv_from(sycl::queue& q, const uint8_t* W, const Src& src, const i8::Span& x,
                                             void* scratch, float* y, int M) {
    if (!engram_kv_wins(M)) return false;
    const size_t m = size_t(M);
    if (!io_ok(q, {{y, m * kEngramN * 4}, {scratch, rows_bytes(M, kEngramK)}, x,
                   {W, weight_bytes<Q6>(kEngramN, kEngramK)}}, 2)) return false;
    const Rows r = rows_at(scratch, M, kEngramK);
    launch_quant(q, src, r, M, kEngramK);
    const Args<float> a{W, nullptr, r.x, r.scale, y, nullptr, nullptr, kEngramN, 0, kEngramK, M, 1, 0u};
    if (M <= 32) i8::submit<SplitKernel<Q6, 8, 1, float>>(q, a);   // 1.05x over the 4-way split
    else gemm<Q6, false>(q, a);
    return true;
}
[[nodiscard]] inline bool try_engram_kv(sycl::queue& q, const uint8_t* W, const float* x, void* scratch, float* y, int M) {
    return try_engram_kv_from(q, W, FromRows<float>{x}, {x, size_t(M) * kEngramK * 4}, scratch, y, M);
}
// Wave-28V: the same from the MXFP8 file rows raw_x [M, 24, 264], bit-identical to decoding them to FP32 first.
inline constexpr size_t kEngramRawBytes = size_t(kEngramK) / 128 * i8::FromMxfp8::kGroup;   // 6336 per row
[[nodiscard]] inline bool try_engram_kv_mxfp8(sycl::queue& q, const uint8_t* W, const uint8_t* raw_x, void* scratch,
                                              float* y, int M) {
    return try_engram_kv_from(q, W, i8::FromMxfp8{raw_x}, {raw_x, size_t(M) * kEngramRawBytes}, scratch, y, M);
}

// Q5_K ffn_gate_shexp and ffn_up_shexp: g and u [M, 2304] from one x [M, 5120]. scratch: rows_bytes(M, 5120).
// ffn_down_shexp stays FP16: its SwiGLU rows are heavy-tailed (Wave-28B).
[[nodiscard]] inline bool try_shexp_gate_up(sycl::queue& q, const uint8_t* Wg, const uint8_t* Wu, const float* x,
                                            void* scratch, float* g, float* u, int M, bool v2 = true) {
    if (!shexp_wins(M)) return false;
    const size_t m = size_t(M);
    if (!io_ok(q, {{g, m * kFf * 4}, {u, m * kFf * 4}, {scratch, rows_bytes(M, kEmbd)}, {x, m * kEmbd * 4},
                   {Wg, weight_bytes<Q5>(kFf, kEmbd)}, {Wu, weight_bytes<Q5>(kFf, kEmbd)}}, 3)) return false;
    const Rows r = rows_at(scratch, M, kEmbd);
    launch_quant(q, FromRows<float>{x}, r, M, kEmbd);
    const Args<float> a{Wg, Wu, r.x, r.scale, g, u, nullptr, kFf, kFf, kEmbd, M, 1, 0u};
    if (v2 && M <= 32) i8::submit<SplitKernel<Q5, 7, 1, float>>(q, a);        // 1.08-1.09x
    else if (v2 && M <= 64) i8::submit<SplitKernel<Q5, 3, 1, float>>(q, a);   // 1.15-1.23x
    else if (i8::try_wide_tile<FoldTiles<Q5>>(q, a)) {}
    else gemm<Q5, false>(q, a);
    return true;
}

} // namespace b70::dsv41_q6k5k_int8
#endif
