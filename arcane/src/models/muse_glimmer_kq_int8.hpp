#pragma once
// Muse Glimmer 1.5 Q5_K and Q6_K projections on in-place XMX tiles for Xe2 (BMG-G31), M = 1..512.
//
// The raw rows of a matrix are permuted once after upload into the tiles of dense_kquant_iq4xs_dpas: 16 rows x 256 K, where
// dword w of the ggml block of row r sits at tile dword 16 w + r (Q6_K: its last halfword behind the 52 whole dwords). The
// size stays the same, 2816 B for Q5_K and 3360 B for Q6_K. An odd Q6_K tile is only 32-byte aligned, so no load of a tile
// may promise 64.
//
//   Exact, every mode   SimtXmxQ5K / SimtXmxQ6K   the bits of GemvMRKernel on the raw rows, M = 1..16
//                       SimtXmxAheadKernel        the same bits, faster, M = 5..16 (Wave-2W)
//                       ExactPrefillKernel        the bits of XmxExactGemmKernel on the raw rows, prompt chunks of 8 rows on
//                       ExactTeamKernel           the same bits, weights shared through SLM (muse_glimmer_exact_team.hpp)
//   Balanced / Speed    SplitKernel               s8 x s8 -> s32 DPAS, up to 32 rows: the threads of a column tile split K. Above 16 rows
//                                                 a thread holds all of them on one fold (Wave-2X, B70_MUSE_KQ_M32_SPLIT)
//                       TeamKernel                above: a work-group folds the weights once and shares them through SLM
//                       Both also as one launch for SiLU(gate) * up, and for up to four matrices on one x.
//
// The int8 kernels fold a tile on the fly into VNNI int8 with one scale per column and 32 K (fold, Q5, Q6; from
// deepseek41_q6k5k_int8_fast.hpp). The rounded activations are row-major [M, K]. Their scales are per row and 256 K,
// [K / 256][pad32(M)], not per row: the SwiGLU rows that `down` reads are heavy-tailed (test_muse_2c_kq_int8_gpu.cpp, stage
// scales). The DPAS starts from the bits of 1.5 * 2^23, so its result read as FP32 is 1.5 * 2^23 + dot, exact for
// |dot| <= 32 * 127 * 128 < 2^22. Odd 32-K blocks are rounded negated and added with -d; the constants nearly cancel within
// the 256 K and the rest is subtracted before the scale of the block.
//
// Q5_K matrices of at most 512 rows stay raw (eligible()): launch_gemm runs those on its K-parallel kernel, which adds up in
// another order than GemvMRKernel, and Lossless keeps its bits. The graph also keeps Q5_K N < 4096 raw (8-32 row K-split order).
#include "muse_glimmer_int8_fast.hpp"

#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)
#include "xe2_dense_kquant_iq4xs_dpas_m8.hpp"
#include "xe2_sampler.hpp"
// B70_MUSE_KQ_NO_EXACT leaves out the exact kernels, their launchers and the two headers only they need: for a test of the int8 kernels alone.
// Never in a build with muse_glimmer_q8p_int8.hpp or the graph, which call them. B70_MUSE_KQ_NO_INT8_LAUNCH leaves out the launchers of
// the int8 kernels and all that follows, for a test of the exact kernels alone: they are hundreds of kernels to compile. B70_MUSE_KQ_DF2_ONLY,
// with B70_MUSE_KQ_NO_EXACT, leaves out every launcher but those of the drafter's head and the ones they need, for a test of that head alone.
#ifndef B70_MUSE_KQ_NO_EXACT
#include "muse_glimmer_exact_team.hpp"
#include "gemv_plan_runtime.hpp"
#include "xe2_gemv.hpp"
#endif

#include <algorithm>
#include <array>
#include <cctype>
#include <cerrno>
#include <cstdlib>
#include <istream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace b70::muse::kq {

namespace es  = sycl::ext::intel::esimd;
namespace esx = sycl::ext::intel::experimental::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
namespace dp  = ::b70::dense_kquant_iq4xs_dpas;
using hf = sycl::half;
using i8fast::Acc, i8fast::Props, i8fast::kBias, i8fast::kBiasF, i8fast::Span, i8fast::spans_ok, i8fast::row_floats;

inline constexpr int kMaxRows = 512, kSplitRows = 32, kExactRows = 16, kMaxK = 32768;

// ---------------------------------------------------------------------------------------------------------------------
// Repacking. Every band of 16 rows is permuted within itself, so a matrix goes through `tmp` a few bands at a time.
// ---------------------------------------------------------------------------------------------------------------------
inline bool eligible(uint32_t type, int N, int K) noexcept {
    return ((type == GGML_Q5_K && N > 512) || type == GGML_Q6_K) && N >= 16 && N % 16 == 0 && K >= 256 && K % 256 == 0 && K <= kMaxK;
}
inline size_t weight_bytes(uint32_t type, int N, int K) noexcept { return size_t(N / 16) * (K / 256) * dp::xmx_tile_bytes(type); }

#ifdef B70_MUSE_KQ_NO_EXACT   // those of xe2_gemv.hpp: loads of 2-byte aligned words
inline uint16_t rd_u16_a2(const uint8_t* p) { return *reinterpret_cast<const uint16_t*>(p); }
inline uint32_t rd_u32_a2(const uint8_t* p) {
    const uintptr_t a = reinterpret_cast<uintptr_t>(p);
    const uint32_t* const w = reinterpret_cast<const uint32_t*>(a & ~uintptr_t(3));
    return a & 2u ? (w[0] >> 16) | (w[1] << 16) : w[0];
}
#endif

template <uint32_t WT>
struct RepackKernel {
    static constexpr size_t BB = dp::block_bytes(WT), DW = BB / 4;
    const uint8_t* raw;
    uint8_t* tiles;
    size_t nb;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>,
                                                           sycl::ext::oneapi::experimental::sub_group_size<16>};
    }
    void operator()(sycl::nd_item<1> it) const {
        const size_t tile = it.get_global_id(0) / 16, r = it.get_global_id(0) % 16;
        const uint8_t* in = raw + ((tile / nb * 16 + r) * nb + tile % nb) * BB;
        uint8_t* out = tiles + tile * 16 * BB;
        for (size_t w = 0; w < DW; ++w) reinterpret_cast<uint32_t*>(out)[w * 16 + r] = rd_u32_a2(in + w * 4);
        if constexpr (BB % 4 != 0) reinterpret_cast<uint16_t*>(out + DW * 64)[r] = rd_u16_a2(in + DW * 4);
    }
};

// tmp: device memory for at least one band, busy until the queue has drained.
[[nodiscard]] inline bool repack(sycl::queue& q, uint32_t type, uint8_t* w, int N, int K, uint8_t* tmp, size_t tmp_bytes) {
    if (!q.is_in_order() || !w || !tmp || (uintptr_t(w) & 63u) || (uintptr_t(tmp) & 63u) ||
        (type != GGML_Q5_K && type != GGML_Q6_K) || N < 16 || N % 16 || K < 256 || K % 256 || K > kMaxK) return false;
    const size_t nb = size_t(K / 256), band = nb * dp::xmx_tile_bytes(type), most = tmp_bytes / band;
    if (!most) return false;
    for (size_t b = 0, bands = size_t(N / 16); b < bands; b += most) {
        const size_t n = std::min(most, bands - b);
        uint8_t* const at = w + b * band;
        q.memcpy(tmp, at, n * band);
        const sycl::nd_range<1> range(n * nb * 16, 16);
        if (type == GGML_Q5_K) q.parallel_for(range, RepackKernel<GGML_Q5_K>{tmp, at, nb});
        else q.parallel_for(range, RepackKernel<GGML_Q6_K>{tmp, at, nb});
    }
    return true;
}

// ---------------------------------------------------------------------------------------------------------------------
// Up to four matrices of one type on one x, or gate (0) and up (1). e1 .. e3: the first column of matrices 1 .. 3 in the
// range of all columns. Separate members, because an array indexed at run time would go to private memory.
// ---------------------------------------------------------------------------------------------------------------------
struct Mats {
    uint32_t type = 0;
    int count = 0;
    const uint8_t* w[4] = {};
    float* y[4] = {};
    int n[4] = {};
    void add(const uint8_t* weights, float* out, int N) {
        if (count < 0 || count >= 4) throw std::logic_error("Muse KQ: matrix list full");
        w[count] = weights, y[count] = out, n[count++] = N;
    }
    int width() const noexcept {
        int s = 0;
        for (int i = 0; i < count && i < 4; ++i) s += n[i];
        return s;
    }
};
struct Args {
    const uint8_t *w0, *w1, *w2, *w3;
    float *y0, *y1, *y2, *y3;
    int n0, n1, n2, n3, e1, e2, e3;
    int K, M;
    const float* X;        // exact kernels
    const int8_t* x;       // int8 kernels: [M, K]
    const float* scale;    // [K / 256][pad]
    int pad;
};
inline Args args(const Mats& m, int K, int M) noexcept {
    Args a{};
    a.w0 = m.w[0], a.w1 = m.w[1], a.w2 = m.w[2], a.w3 = m.w[3];
    a.y0 = m.y[0], a.y1 = m.y[1], a.y2 = m.y[2], a.y3 = m.y[3];
    a.n0 = m.n[0], a.n1 = m.n[1], a.n2 = m.n[2], a.n3 = m.n[3];
    a.e1 = a.n0, a.e2 = a.e1 + a.n1, a.e3 = a.e2 + a.n2;
    a.K = K, a.M = M;
    return a;
}
struct Plane {
    const uint32_t* w;
    float* y;
    int N, n;   // n: column within the matrix
};
ESIMD_INLINE Plane plane(const Args& a, int col) SYCL_ESIMD_FUNCTION {
    const auto at = [](const uint8_t* w, float* y, int N, int n) SYCL_ESIMD_FUNCTION {
        return Plane{reinterpret_cast<const uint32_t*>(w), y, N, n};
    };
    if (col < a.e1) return at(a.w0, a.y0, a.n0, col);
    if (col < a.e2) return at(a.w1, a.y1, a.n1, col - a.e1);
    if (col < a.e3) return at(a.w2, a.y2, a.n2, col - a.e2);
    return at(a.w3, a.y3, a.n3, col - a.e3);
}
template <class Q>
ESIMD_INLINE const uint32_t* tile_at(const uint32_t* w, int K, int n, int b) SYCL_ESIMD_FUNCTION {
    return w + (size_t(n / 16) * (K / 256) + b) * Q::WORDS;
}

// L1C: 0 streams the words through L1 and keeps them in L2. 1 keeps them in L1 too, for a kernel whose neighbour threads read the same
// tile. 2 streams them through L1 past L2, which then keeps x and the scales (ESIMD has no "streaming" for loads in L2, only
// uncached). The bits do not depend on it.
//   With B70_MUSE_2J_SWEEP (test_muse_2j_down_qkv_sweep_gpu.cpp only) also 3: L1 cached, 4: L1 uncached, both past L2; + 10 S: how store_p32
//   writes its rows, S = 1 L1 uncached, 2 through L1, 3 streaming, all into L2, and 4 past both; + 100: prefetch the next tile.
inline constexpr int kPastL2 = 2;
template <int N, int L1C = 0>
ESIMD_INLINE es::simd<uint32_t, N> words(const uint32_t* p) SYCL_ESIMD_FUNCTION {
#ifdef B70_MUSE_2J_SWEEP
    if constexpr (L1C > 2) {
        if constexpr (L1C >= 10) {
            return words<N, L1C % 10>(p);
        } else {
            constexpr auto past = es::properties{es::cache_hint_L1<L1C == 3 ? es::cache_hint::cached : es::cache_hint::uncached>, es::cache_hint_L2<es::cache_hint::uncached>};
            es::simd<uint32_t, N> v;
            constexpr int S = N < 64 ? N : 64;
            #pragma unroll
            for (int i = 0; i < N; i += S) v.template select<S, 1>(i) = es::block_load<uint32_t, S>(p + i, past);
            return v;
        }
    } else
#else
    static_assert(L1C >= 0 && L1C <= 2);
#endif
    if constexpr (L1C == 0) {
        return dp::load_stream_cached<uint32_t, N>(p);
    } else {
        constexpr auto hint = es::properties{es::cache_hint_L1<L1C == 1 ? es::cache_hint::cached : es::cache_hint::streaming>,
                                             es::cache_hint_L2<L1C == 1 ? es::cache_hint::cached : es::cache_hint::uncached>};
        if constexpr (N <= 64) {
            return es::block_load<uint32_t, N>(p, hint);
        } else {
            static_assert(N == 128);
            es::simd<uint32_t, N> v;
            v.template select<64, 1>(0) = es::block_load<uint32_t, 64>(p, hint);
            v.template select<64, 1>(64) = es::block_load<uint32_t, 64>(p + 64, hint);
            return v;
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Tile formats. fold(): u = 32 K x 16 columns of unsigned codes in VNNI order, y = u * r + o per column and 16-K half,
// rounded to int8 through the low byte of the FP16 number 1536 + y. tile() folds all eight 32-K blocks and quarter() the two
// of a 64-K quarter, each byte loaded once: f(block, w, s) with one FP32 scale per column.
// ---------------------------------------------------------------------------------------------------------------------
ESIMD_INLINE void fold(es::simd<uint32_t, 128> u, const es::simd<hf, 16>& r0, const es::simd<hf, 16>& o0,
                       const es::simd<hf, 16>& r1, const es::simd<hf, 16>& o1, es::simd<int8_t, 512>& w) SYCL_ESIMD_FUNCTION {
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

// Q6_K: (q - 32) * 4 fits int8, so the 16-K half with the larger scale is exact and the other one is rounded in units of
// 1/128 of that scale. Tile dwords: low nibbles [2 halves][2][128], high bits [2][128], scales [2][32], FP16 d [16].
struct Q6 {
    static constexpr int WORDS = 840;
    static constexpr uint32_t TYPE = GGML_Q6_K;
    template <int L1C = 0>
    ESIMD_INLINE static es::simd<float, 16> d(const uint32_t* t) SYCL_ESIMD_FUNCTION {
        es::simd<uint32_t, 8> v = words<8, L1C>(t + 832);
        return es::simd<float, 16>(v.template bit_cast_view<hf>());
    }
    ESIMD_INLINE static void codes(const es::simd<uint32_t, 128>& ql, const es::simd<uint32_t, 128>& qh, const es::simd<uint32_t, 16>& sc,
                                   const es::simd<float, 16>& d, int q, es::simd<int8_t, 512>& w, es::simd<float, 16>& s) SYCL_ESIMD_FUNCTION {
        const es::simd<uint32_t, 128> u = ((ql >> uint32_t(q >> 1) * 4u) & 0x0F0F0F0Fu) | (((qh >> uint32_t(q) * 2u) & 0x03030303u) << 4u);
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
    // Low-nibble plane l of half u.
    template <int L1C, class F>
    ESIMD_INLINE static void pair(const uint32_t* t, int u, int l, const es::simd<uint32_t, 128>& qh, es::simd<uint32_t, 32>& sc,
                                  const es::simd<float, 16>& d, F&& f) SYCL_ESIMD_FUNCTION {
        const es::simd<uint32_t, 128> ql = words<128, L1C>(t + u * 256 + l * 128);
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            es::simd<int8_t, 512> w;
            es::simd<float, 16> s;
            codes(ql, qh, sc.template select<16, 1>(p * 16), d, p * 2 + l, w, s);
            f(u * 4 + p * 2 + l, w, s);
        }
    }
    template <int L1C = 0, class F>
    ESIMD_INLINE static void tile(const uint32_t* t, F&& f) SYCL_ESIMD_FUNCTION {
        const es::simd<float, 16> dv = d<L1C>(t);
        #pragma unroll 1
        for (int u = 0; u < 2; ++u) {
            const es::simd<uint32_t, 128> qh = words<128, L1C>(t + 512 + u * 128);
            es::simd<uint32_t, 32> sc = words<32, L1C>(t + 768 + u * 32);
            pair<L1C>(t, u, 0, qh, sc, dv, f);
            pair<L1C>(t, u, 1, qh, sc, dv, f);
        }
    }
    template <class F>   // blocks 4 u + l and 4 u + 2 + l, with u = v / 2 and l = v % 2
    ESIMD_INLINE static void quarter(const uint32_t* t, int v, F&& f) SYCL_ESIMD_FUNCTION {
        const es::simd<uint32_t, 128> qh = words<128>(t + 512 + v / 2 * 128);
        es::simd<uint32_t, 32> sc = words<32>(t + 768 + v / 2 * 32);
        pair<0>(t, v / 2, v % 2, qh, sc, d(t), f);
    }
};

// Q5_K: q * ds - dm is rounded to 8 bits of its largest magnitude. The minimum is folded in, so no sums over x. Tile dwords:
// headers [4][16], high bits [128], low nibbles [4][128].
struct Q5 {
    static constexpr int WORDS = 704;
    static constexpr uint32_t TYPE = GGML_Q5_K;
    ESIMD_INLINE static void codes(const es::simd<uint32_t, 128>& ql, const es::simd<uint32_t, 128>& qh, const es::simd<float, 16>& ds,
                                   const es::simd<float, 16>& dm, int b, es::simd<int8_t, 512>& w, es::simd<float, 16>& s) SYCL_ESIMD_FUNCTION {
        const es::simd<uint32_t, 128> u = ((ql >> uint32_t(b & 1) * 4u) & 0x0F0F0F0Fu) | (((qh >> uint32_t(b)) & 0x01010101u) << 4u);
        const es::simd<float, 16> hi = ds * 31.0f - dm;
        s = es::max(es::simd<float, 16>(es::abs(hi)), es::simd<float, 16>(es::abs(dm))) * (1.0f / 127.0f);
        es::simd<float, 16> div = s;
        div.merge(1.0f, s == 0.0f);
        const es::simd<float, 16> inv = 1.0f / div;
        const es::simd<hf, 16> r = es::simd<float, 16>(ds * inv), o = es::simd<float, 16>(dm * -inv);
        fold(u, r, o, r, o, w);
    }
    template <int L1C, class F>
    ESIMD_INLINE static void pair(const uint32_t* t, int v, const es::simd<uint32_t, 64>& hdr, const es::simd<uint32_t, 128>& qh, F&& f) SYCL_ESIMD_FUNCTION {
        const es::simd<uint32_t, 128> ql = words<128, L1C>(t + 192 + v * 128);
        es::simd<float, 16> d1, m1, d2, m2;
        dp::decode_k45_scales_16(hdr, v, d1, m1, d2, m2);
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            es::simd<int8_t, 512> w;
            es::simd<float, 16> s;
            codes(ql, qh, p ? d2 : d1, p ? m2 : m1, v * 2 + p, w, s);
            f(v * 2 + p, w, s);
        }
    }
    template <int L1C = 0, class F>
    ESIMD_INLINE static void tile(const uint32_t* t, F&& f) SYCL_ESIMD_FUNCTION {
        const es::simd<uint32_t, 64> hdr = words<64, L1C>(t);
        const es::simd<uint32_t, 128> qh = words<128, L1C>(t + 64);
        #pragma unroll 1
        for (int v = 0; v < 4; ++v) pair<L1C>(t, v, hdr, qh, f);
    }
    template <class F>   // blocks 2 v and 2 v + 1
    ESIMD_INLINE static void quarter(const uint32_t* t, int v, F&& f) SYCL_ESIMD_FUNCTION {
        pair<0>(t, v, words<64>(t), words<128>(t + 64), f);
    }
};

// ---------------------------------------------------------------------------------------------------------------------
// GemvMRKernel on tiles, bit for bit. There each of the 16 lanes of a sub-group keeps one sum per row over its own four-K
// pieces of every block, and the 16 sums are added up as a halving tree. No operation crosses the lanes before that, so here
// a thread takes R lanes of all 16 rows of a tile: every load is whole cache lines, and 16 / R threads per tile keep the
// narrow matrices busy. SLM holds the lanes for the tree.
//
// Neither flag touches the arithmetic. PastL2: the tiles stream through L1 past L2. X2D: one 2D block load fetches the MR rows of a
// piece of x in place of MR loads; x must be 64-byte aligned.
// ---------------------------------------------------------------------------------------------------------------------
template <class Q, int MR, int R, bool PastL2 = false, bool X2D = false>
struct SimtXmxKernel : Props {
    static_assert(MR >= 1 && MR <= kExactRows && (R == 1 || R == 2 || R == 4 || R == 8) && MR * R <= 32);
    static constexpr int L1C = PastL2 ? kPastL2 : 0;
    static constexpr int LT = 16 / R, kLocal = LT;
    static constexpr uint32_t kSlm = MR * 1024u;
    using V = es::simd<float, 16>;
    using X4 = es::simd<float, 4 * R>;
    Args a;

    ESIMD_INLINE void load_x(int k, X4 (&x)[MR]) const SYCL_ESIMD_FUNCTION {
        if constexpr (X2D && R <= 4) {
            const unsigned width = unsigned(a.K) * 4u - 1u;
            auto v = esx::lsc_load_2d<float, 4 * R, MR, 1, false, false>(a.X, width, unsigned(MR) - 1u, width, k, 0);
            #pragma unroll
            for (int m = 0; m < MR; ++m) x[m] = v.template select<4 * R, 1>(m * 4 * R);
        } else {
            #pragma unroll
            for (int m = 0; m < MR; ++m) x[m] = es::block_load<float, 4 * R>(a.X + size_t(m) * a.K + k);
        }
    }
    // Four codes per row -> FP32, and their dot product with x[4 i ..] in the order of the scalar kernel.
    template <class T>
    ESIMD_INLINE static void split(es::simd<uint32_t, 16> u, V (&w)[4]) SYCL_ESIMD_FUNCTION {
        auto b = u.template bit_cast_view<T>();
        #pragma unroll
        for (int j = 0; j < 4; ++j) w[j] = V(es::simd<T, 16>(b.template select<16, 4>(j)));
    }
    ESIMD_INLINE static V fma(const V& x, const V& y, const V& z) SYCL_ESIMD_FUNCTION { return esx::fma<float, 16>(x, y, z); }
    ESIMD_INLINE static V dot(const V (&w)[4], const X4& x, int i) SYCL_ESIMD_FUNCTION {
        V s = w[0] * float(x[4 * i]);
        #pragma unroll
        for (int j = 1; j < 4; ++j) s = fma(w[j], V(float(x[4 * i + j])), s);
        return s;
    }
    using Sums = es::simd<float, MR * R * 16>;

    // Lanes l0 .. l0 + R - 1 of one tile. grp: which eight lanes these are part of.
    ESIMD_INLINE void tile(const uint32_t* t, int k0, int l0, Sums& acc) const SYCL_ESIMD_FUNCTION {
        const int grp = l0 >> 3, l8 = l0 & 7;
        X4 xl[MR], xh[MR];
        if constexpr (Q::TYPE == GGML_Q5_K) {
            const es::simd<uint32_t, 64> hdr = words<64, L1C>(t);
            es::simd<uint32_t, R * 16> qh = words<R * 16, L1C>(t + (4 + l8) * 16);
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int g = p * 2 + grp, k = k0 + g * 64 + l8 * 4;
                V d1, m1, d2, m2;
                dp::decode_k45_scales_16(hdr, g, d1, m1, d2, m2);
                m1 = -m1;
                m2 = -m2;
                es::simd<uint32_t, R * 16> ql = words<R * 16, L1C>(t + (12 + p * 16 + l0) * 16);
                load_x(k, xl);
                load_x(k + 32, xh);
                #pragma unroll
                for (int i = 0; i < R; ++i) {
                    const es::simd<uint32_t, 16> q = ql.template select<16, 1>(i * 16), h = qh.template select<16, 1>(i * 16);
                    V wl[4], wh[4];
                    split<uint8_t>((q & 0x0F0F0F0Fu) | (((h >> uint32_t(g * 2)) & 0x01010101u) << 4u), wl);
                    split<uint8_t>(((q >> 4u) & 0x0F0F0F0Fu) | (((h >> uint32_t(g * 2 + 1)) & 0x01010101u) << 4u), wh);
                    #pragma unroll
                    for (int m = 0; m < MR; ++m) {
                        const X4 &x = xl[m], &z = xh[m];
                        const float xs = ((float(x[4 * i]) + float(x[4 * i + 1])) + float(x[4 * i + 2])) + float(x[4 * i + 3]);
                        const float zs = ((float(z[4 * i]) + float(z[4 * i + 1])) + float(z[4 * i + 2])) + float(z[4 * i + 3]);
                        V v = acc.template select<16, 1>((m * R + i) * 16);
                        v = fma(d1, dot(wl, x, i), v);
                        v = fma(m1, V(xs), v);
                        v = fma(d2, dot(wh, z, i), v);
                        v = fma(m2, V(zs), v);
                        acc.template select<16, 1>((m * R + i) * 16) = v;
                    }
                }
            }
        } else {
            const V d = Q::template d<L1C>(t);
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int k = k0 + half * 128 + l0 * 4;   // 32 K per eight lanes
                es::simd<uint32_t, R * 16> ql = words<R * 16, L1C>(t + (half * 16 + l0) * 16);
                es::simd<uint32_t, R * 16> qh = words<R * 16, L1C>(t + (32 + half * 8 + l8) * 16);
                es::simd<uint32_t, 32> sc = words<32, L1C>(t + (48 + half * 2) * 16);
                auto sb = sc.template bit_cast_view<int8_t>();
                load_x(k, xl);
                load_x(k + 64, xh);
                #pragma unroll
                for (int i = 0; i < R; ++i) {
                    const int is = grp * 2 + ((l8 + i) >> 2);
                    const V s1 = d * V(es::simd<int8_t, 16>(sb.template select<16, 4>(is)));
                    const V s2 = d * V(es::simd<int8_t, 16>(sb.template select<16, 4>(64 + is)));
                    const es::simd<uint32_t, 16> q = ql.template select<16, 1>(i * 16), h = qh.template select<16, 1>(i * 16);
                    // Per byte: code - 32, without borrows.
                    const auto less32 = [](es::simd<uint32_t, 16> v) SYCL_ESIMD_FUNCTION {
                        return es::simd<uint32_t, 16>(((v | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
                    };
                    V wl[4], wh[4];
                    split<int8_t>(less32((q & 0x0F0F0F0Fu) | (((h >> uint32_t(grp * 2)) & 0x03030303u) << 4u)), wl);
                    split<int8_t>(less32(((q >> 4u) & 0x0F0F0F0Fu) | (((h >> uint32_t(grp * 2 + 4)) & 0x03030303u) << 4u)), wh);
                    if constexpr (R == 1 && MR > 8) {
                        // The dot products of all rows first. Next to its fma, the second one would stay in an accumulator register, which
                        // mad only takes as its first factor: s2 and it trade places, and of two NaNs the other one gets through.
                        // Note: IGC mad can still commute multiplicative operands on synthetic FP16 NaN-weight collisions (affecting only
                        // quiet-NaN sign/payload, never finite, Inf, or signed-zero results).
                        V p1[MR], p2[MR];
                        #pragma unroll
                        for (int m = 0; m < MR; ++m) p1[m] = dot(wl, xl[m], i), p2[m] = dot(wh, xh[m], i);
                        #pragma unroll
                        for (int m = 0; m < MR; ++m) {
                            V v = acc.template select<16, 1>((m * R + i) * 16);
                            v = fma(s1, p1[m], v);
                            v = fma(s2, p2[m], v);
                            acc.template select<16, 1>((m * R + i) * 16) = v;
                        }
                    } else {
                        #pragma unroll
                        for (int m = 0; m < MR; ++m) {
                            V v = acc.template select<16, 1>((m * R + i) * 16);
                            v = fma(s1, dot(wl, xl[m], i), v);
                            v = fma(s2, dot(wh, xh[m], i), v);
                            acc.template select<16, 1>((m * R + i) * 16) = v;
                        }
                    }
                }
            }
        }
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<kSlm>();
        constexpr auto al = es::properties{es::alignment<64>};
        const int t = int(it.get_local_id(0));
        const Plane p = plane(a, int(it.get_group(0)) * 16);
        Sums acc = 0.0f;
        #pragma unroll 1
        for (int b = 0; b < a.K / 256; ++b) tile(tile_at<Q>(p.w, a.K, p.n, b), b * 256, t * R, acc);
        #pragma unroll
        for (int m = 0; m < MR; ++m) {
            #pragma unroll
            for (int i = 0; i < R; ++i)
                es::slm_block_store<float, 16>(uint32_t(m * 16 + t * R + i) * 64u, V(acc.template select<16, 1>((m * R + i) * 16)), al);
        }
        es::barrier();
        #pragma unroll 1
        for (int m = t; m < MR; m += LT) {   // lanes 0 .. 7 + 8 .. 15, then halves of that
            const es::simd<float, 128> hi = [&]() SYCL_ESIMD_FUNCTION {
                es::simd<float, 128> v;
                v.template select<64, 1>(0) = es::slm_block_load<float, 64>(uint32_t(m) * 1024u + 512u, al);
                v.template select<64, 1>(64) = es::slm_block_load<float, 64>(uint32_t(m) * 1024u + 768u, al);
                return v;
            }();
            es::simd<float, 128> v8;
            v8.template select<64, 1>(0) = es::slm_block_load<float, 64>(uint32_t(m) * 1024u, al);
            v8.template select<64, 1>(64) = es::slm_block_load<float, 64>(uint32_t(m) * 1024u + 256u, al);
            v8 += hi;
            const es::simd<float, 64> v4 = v8.template select<64, 1>(0) + v8.template select<64, 1>(64);
            es::simd<float, 64> v4m = v4;
            const es::simd<float, 32> v2 = v4m.template select<32, 1>(0) + v4m.template select<32, 1>(32);
            es::simd<float, 32> v2m = v2;
            V v1 = v2m.template select<16, 1>(0) + v2m.template select<16, 1>(16);
            v1 = v1 + 0.0f;   // GemvMRKernel adds its null bias after the same halving tree
            es::block_store<float, 16>(p.y + size_t(m) * p.N + p.n, v1, al);
        }
    }
};
template <int M, int R = 4> using SimtXmxQ5K = SimtXmxKernel<Q5, M, R>;
template <int M, int R = 4> using SimtXmxQ6K = SimtXmxKernel<Q6, M, R>;

// ---------------------------------------------------------------------------------------------------------------------
// The same bits for 5 to 16 rows, faster (Wave-2W). A launch computes a.M = MR rows. Three things differ from SimtXmxKernel:
//   - one 2D load brings a piece of x transposed, [k][row], so that the sums of four x, which each row needs for the minimum of
//     Q5_K, take three vector additions for all the rows instead of three scalar ones per row;
//   - the words and the x of a step are loaded while the step before is computed;
//   - 9 to 15 rows are one pass over the weights, not 8 rows and then the rest.
// Splitting the rows over two threads per tile lost to this at 8 and 16 rows, and so did mixing the operations of 2, 4 or all rows:
// the codes are unpacked twice, or the chains leave the accumulator registers.
// ---------------------------------------------------------------------------------------------------------------------
// Mode 1 (Wave-2AB, even MR): two rows share each unpacked code vector. Mode 2 (Wave-2AB): the rows are SIMD lanes, with
// the columns unpacked in turn. Both keep the scalar dot/FMA order. Mode 2 transposes its accumulators into the original SLM layout.
template <class Q, int MR, int R, int Mode = 0>
struct SimtXmxAheadKernel : Props {
    static_assert(MR >= 5 && MR <= kExactRows && (R == 1 || R == 2 || R == 4) && MR * R <= 32);
    static_assert(Mode >= 0 && Mode <= 2 && (Mode != 1 || MR % 2 == 0));
    static constexpr bool kQ5 = Q::TYPE == GGML_Q5_K, kRowV = Mode == 2;
    static constexpr int LT = 16 / R, kLocal = LT;
    static constexpr int PR = MR <= 8 ? 8 : 16;   // rows of a load. Those past MR are outside the surface and read as 0
    static constexpr int kAccRows = kRowV ? PR : MR;
    using One = SimtXmxKernel<Q, 1, 1>;
    using V = es::simd<float, 16>;
    using RowV = es::simd<float, PR>;
    using Sums = es::simd<float, kAccRows * R * 16>;
    using Cols = es::simd<float, 4 * R * PR>;
    using Lanes = es::simd<uint32_t, R * 16>;
    struct Head {   // of a tile: the headers and high bits of Q5_K, or the scales d of Q6_K
        es::simd<uint32_t, kQ5 ? 64 : 8> h;
        Lanes qh;   // Q5_K
    };
    struct Step {   // half a tile
        Lanes ql, qh;                   // qh, sc: Q6_K
        es::simd<uint32_t, 32> sc;
        Cols xl, xh;
    };
    Args a;

    ESIMD_INLINE Cols load_x(int k) const SYCL_ESIMD_FUNCTION {
        const unsigned width = unsigned(a.K) * 4u - 1u;
        constexpr int W = R <= 2 ? 4 * R : 8;   // the widest transposed load
        Cols v;
        #pragma unroll
        for (int i = 0; i < 4 * R; i += W)
            v.template select<W * PR, 1>(i * PR) = esx::lsc_load_2d<float, W, PR, 1, true, false>(a.X, width, unsigned(MR) - 1u, width, k + i, 0);
        return v;
    }
    ESIMD_INLINE static void load_head(const uint32_t* t, int l0, Head& h) SYCL_ESIMD_FUNCTION {
        if constexpr (kQ5) {
            h.h = words<64>(t);
            h.qh = words<R * 16>(t + (4 + (l0 & 7)) * 16);
        } else {
            h.h = words<8>(t + 832);
        }
    }
    ESIMD_INLINE void load_step(const uint32_t* t, int b, int p, int l0, Step& s) const SYCL_ESIMD_FUNCTION {
        const int grp = l0 >> 3, l8 = l0 & 7;
        int k = b * 256;
        if constexpr (kQ5) {
            k += (p * 2 + grp) * 64 + l8 * 4;
            s.ql = words<R * 16>(t + (12 + p * 16 + l0) * 16);
        } else {
            k += p * 128 + l0 * 4;
            s.ql = words<R * 16>(t + (p * 16 + l0) * 16);
            s.qh = words<R * 16>(t + (32 + p * 8 + l8) * 16);
            s.sc = words<32>(t + (48 + p * 2) * 16);
        }
        s.xl = load_x(k);
        s.xh = load_x(k + (kQ5 ? 32 : 64));
    }
    // ((x0 + x1) + x2) + x3 of every row for lane i.
    ESIMD_INLINE static es::simd<float, PR> sum4(Cols& x, int i) SYCL_ESIMD_FUNCTION {
        es::simd<float, PR> s = x.template select<PR, 1>(4 * i * PR) + x.template select<PR, 1>((4 * i + 1) * PR);
        s = s + x.template select<PR, 1>((4 * i + 2) * PR);
        return s + x.template select<PR, 1>((4 * i + 3) * PR);
    }
    ESIMD_INLINE static V dot(const V (&w)[4], Cols& x, int i, int m) SYCL_ESIMD_FUNCTION {
        V s = w[0] * float(x[4 * i * PR + m]);
        #pragma unroll
        for (int j = 1; j < 4; ++j) s = One::fma(w[j], V(float(x[(4 * i + j) * PR + m])), s);
        return s;
    }
    ESIMD_INLINE static RowV row_dot(const V (&w)[4], Cols& x, int i, int col) SYCL_ESIMD_FUNCTION {
        RowV s = RowV(float(w[0][col])) * x.template select<PR, 1>(4 * i * PR);
        #pragma unroll
        for (int j = 1; j < 4; ++j)
            s = esx::fma<float, PR>(RowV(float(w[j][col])), x.template select<PR, 1>((4 * i + j) * PR), s);
        return s;
    }
    ESIMD_INLINE static void assign_head(Head& dst, const Head& src) SYCL_ESIMD_FUNCTION {
        dst.h = src.h;
        if constexpr (kQ5) dst.qh = src.qh;
    }
    ESIMD_INLINE static void assign_step(Step& dst, const Step& src) SYCL_ESIMD_FUNCTION {
        dst.ql = src.ql;
        if constexpr (!kQ5) {
            dst.qh = src.qh;
            dst.sc = src.sc;
        }
        dst.xl = src.xl;
        dst.xh = src.xh;
    }
    // Lane i of a step: acc += d1 (wl . xl) + m1 sum(xl) + d2 (wh . xh) + m2 sum(xh), one fma each. No minimum in Q6_K.
    ESIMD_INLINE static void rows(const V (&wl)[4], const V (&wh)[4], Step& s, int i, const V& d1, const V& m1, const V& d2, const V& m2, Sums& acc) SYCL_ESIMD_FUNCTION {
        if constexpr (kRowV) {
            RowV xs, zs;
            if constexpr (kQ5) xs = sum4(s.xl, i), zs = sum4(s.xh, i);
            #pragma unroll
            for (int col = 0; col < 16; ++col) {
                const RowV p1 = row_dot(wl, s.xl, i, col), p2 = row_dot(wh, s.xh, i, col);
                RowV v = acc.template select<PR, 1>((i * 16 + col) * PR);
                v = esx::fma<float, PR>(RowV(float(d1[col])), p1, v);
                if constexpr (kQ5) v = esx::fma<float, PR>(RowV(float(m1[col])), xs, v);
                v = esx::fma<float, PR>(RowV(float(d2[col])), p2, v);
                if constexpr (kQ5) v = esx::fma<float, PR>(RowV(float(m2[col])), zs, v);
                acc.template select<PR, 1>((i * 16 + col) * PR) = v;
            }
            return;
        }
        if constexpr (Mode == 1) {
            es::simd<float, PR> xs, zs;
            if constexpr (kQ5) xs = sum4(s.xl, i), zs = sum4(s.xh, i);
            #pragma unroll
            for (int m0 = 0; m0 < MR; m0 += 2) {
                if constexpr (kQ5) {
                    V p[2], v[2];
                    #pragma unroll
                    for (int c = 0; c < 2; ++c) p[c] = dot(wl, s.xl, i, m0 + c);
                    #pragma unroll
                    for (int c = 0; c < 2; ++c) {
                        v[c] = acc.template select<16, 1>(((m0 + c) * R + i) * 16);
                        v[c] = One::fma(d1, p[c], v[c]);
                        v[c] = One::fma(m1, V(float(xs[m0 + c])), v[c]);
                    }
                    #pragma unroll
                    for (int c = 0; c < 2; ++c) p[c] = dot(wh, s.xh, i, m0 + c);
                    #pragma unroll
                    for (int c = 0; c < 2; ++c) {
                        v[c] = One::fma(d2, p[c], v[c]);
                        v[c] = One::fma(m2, V(float(zs[m0 + c])), v[c]);
                        acc.template select<16, 1>(((m0 + c) * R + i) * 16) = v[c];
                    }
                } else {
                    V p1[2], p2[2];
                    #pragma unroll
                    for (int c = 0; c < 2; ++c) p1[c] = dot(wl, s.xl, i, m0 + c), p2[c] = dot(wh, s.xh, i, m0 + c);
                    #pragma unroll
                    for (int c = 0; c < 2; ++c) {
                        V v = acc.template select<16, 1>(((m0 + c) * R + i) * 16);
                        v = One::fma(d1, p1[c], v);
                        v = One::fma(d2, p2[c], v);
                        acc.template select<16, 1>(((m0 + c) * R + i) * 16) = v;
                    }
                }
            }
            return;
        }
        if constexpr (!kQ5 && R == 1 && MR > 8) {
            // Match Wave-2S SimtXmxKernel: compute all dot products before the scale FMAs so mad cannot swap NaN operands.
            // Note: IGC mad can still commute multiplicative operands on synthetic FP16 NaN-weight collisions (affecting only
            // quiet-NaN sign/payload, never finite, Inf, or signed-zero results).
            V p1[MR], p2[MR];
            #pragma unroll
            for (int m = 0; m < MR; ++m) p1[m] = dot(wl, s.xl, i, m), p2[m] = dot(wh, s.xh, i, m);
            #pragma unroll
            for (int m = 0; m < MR; ++m) {
                V v = acc.template select<16, 1>((m * R + i) * 16);
                v = One::fma(d1, p1[m], v);
                v = One::fma(d2, p2[m], v);
                acc.template select<16, 1>((m * R + i) * 16) = v;
            }
        } else {
            es::simd<float, PR> xs, zs;
            if constexpr (kQ5) xs = sum4(s.xl, i), zs = sum4(s.xh, i);
            #pragma unroll
            for (int m = 0; m < MR; ++m) {
                V v = acc.template select<16, 1>((m * R + i) * 16);
                v = One::fma(d1, dot(wl, s.xl, i, m), v);
                if constexpr (kQ5) v = One::fma(m1, V(float(xs[m])), v);
                v = One::fma(d2, dot(wh, s.xh, i, m), v);
                if constexpr (kQ5) v = One::fma(m2, V(float(zs[m])), v);
                acc.template select<16, 1>((m * R + i) * 16) = v;
            }
        }
    }
    ESIMD_INLINE static void step(Head& hd, Step& s, int p, int l0, Sums& acc) SYCL_ESIMD_FUNCTION {
        const int grp = l0 >> 3, l8 = l0 & 7;
        V wl[4], wh[4];
        if constexpr (kQ5) {
            const int g = p * 2 + grp;
            V d1, m1, d2, m2;
            dp::decode_k45_scales_16(hd.h, g, d1, m1, d2, m2);
            m1 = -m1;
            m2 = -m2;
            #pragma unroll
            for (int i = 0; i < R; ++i) {
                const es::simd<uint32_t, 16> q = s.ql.template select<16, 1>(i * 16), h = hd.qh.template select<16, 1>(i * 16);
                One::template split<uint8_t>((q & 0x0F0F0F0Fu) | (((h >> uint32_t(g * 2)) & 0x01010101u) << 4u), wl);
                One::template split<uint8_t>(((q >> 4u) & 0x0F0F0F0Fu) | (((h >> uint32_t(g * 2 + 1)) & 0x01010101u) << 4u), wh);
                rows(wl, wh, s, i, d1, m1, d2, m2, acc);
            }
        } else {
            const V d(hd.h.template bit_cast_view<hf>());
            auto sb = s.sc.template bit_cast_view<int8_t>();
            const auto less32 = [](es::simd<uint32_t, 16> v) SYCL_ESIMD_FUNCTION {   // per byte: code - 32, without borrows
                return es::simd<uint32_t, 16>(((v | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
            };
            #pragma unroll
            for (int i = 0; i < R; ++i) {
                const int is = grp * 2 + ((l8 + i) >> 2);
                const V s1 = d * V(es::simd<int8_t, 16>(sb.template select<16, 4>(is)));
                const V s2 = d * V(es::simd<int8_t, 16>(sb.template select<16, 4>(64 + is)));
                const es::simd<uint32_t, 16> q = s.ql.template select<16, 1>(i * 16), h = s.qh.template select<16, 1>(i * 16);
                One::template split<int8_t>(less32((q & 0x0F0F0F0Fu) | (((h >> uint32_t(grp * 2)) & 0x03030303u) << 4u)), wl);
                One::template split<int8_t>(less32(((q >> 4u) & 0x0F0F0F0Fu) | (((h >> uint32_t(grp * 2 + 4)) & 0x03030303u) << 4u)), wh);
                rows(wl, wh, s, i, s1, s1, s2, s2, acc);
            }
        }
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<uint32_t(kAccRows) * 1024u>();
        constexpr auto al = es::properties{es::alignment<64>};
        const int id = int(it.get_local_id(0)), l0 = id * R, nb = a.K / 256;
        const Plane pl = plane(a, int(it.get_group(0)) * 16);
        const uint32_t* t = tile_at<Q>(pl.w, a.K, pl.n, 0);
        Sums acc = 0.0f;
        Head h, hn;
        Step s, sn;
        load_head(t, l0, hn);
        load_step(t, 0, 0, l0, sn);
        #pragma unroll 1
        for (int b = 0; b < nb; ++b, t += Q::WORDS) {
            assign_head(h, hn);
            assign_step(s, sn);
            load_step(t, b, 1, l0, sn);
            step(h, s, 0, l0, acc);
            assign_step(s, sn);
            if (b + 1 < nb) {
                load_head(t + Q::WORDS, l0, hn);
                load_step(t + Q::WORDS, b + 1, 0, l0, sn);
            }
            step(h, s, 1, l0, acc);
        }
        if constexpr (kRowV) {
            // Transpose [lane][column][row] to the same [row][lane][column] SLM layout as SimtXmxKernel.
            #pragma unroll
            for (int i = 0; i < R; ++i) {
                #pragma unroll
                for (int col = 0; col < 16; ++col)
                    es::slm_scatter<float, PR>(es::simd<uint32_t, PR>(uint32_t(l0 + i) * 64u + uint32_t(col) * 4u, 1024u),
                                               acc.template select<PR, 1>((i * 16 + col) * PR));
            }
        } else {
            #pragma unroll
            for (int m = 0; m < MR; ++m) {
                #pragma unroll
                for (int i = 0; i < R; ++i)
                    es::slm_block_store<float, 16>(uint32_t(m * 16 + l0 + i) * 64u, V(acc.template select<16, 1>((m * R + i) * 16)), al);
            }
        }
        es::barrier();
        #pragma unroll 1
        for (int m = id; m < MR; m += LT) {   // the tree of SimtXmxKernel
            es::simd<float, 128> v8, hi;
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                v8.template select<64, 1>(i * 64) = es::slm_block_load<float, 64>(uint32_t(m) * 1024u + uint32_t(i) * 256u, al);
                hi.template select<64, 1>(i * 64) = es::slm_block_load<float, 64>(uint32_t(m) * 1024u + 512u + uint32_t(i) * 256u, al);
            }
            v8 += hi;
            es::simd<float, 64> v4 = v8.template select<64, 1>(0) + v8.template select<64, 1>(64);
            es::simd<float, 32> v2 = v4.template select<32, 1>(0) + v4.template select<32, 1>(32);
            V v1 = v2.template select<16, 1>(0) + v2.template select<16, 1>(16);
            v1 = v1 + 0.0f;   // GemvMRKernel adds its null bias after the same halving tree
            es::block_store<float, 16>(pl.y + size_t(m) * pl.N + pl.n, v1, al);
        }
    }
};

#ifndef B70_MUSE_KQ_NO_EXACT

// ---------------------------------------------------------------------------------------------------------------------
// XmxExactGemmKernel on tiles, bit for bit: x as two BF16 planes (launch_xmx_split_x<2>), exact BF16 codes, FP32 scale and
// minimum in the same order. Lossless prompt chunks of eight rows and more.
// ---------------------------------------------------------------------------------------------------------------------
template <class Q, int MT>
struct ExactPrefillKernel {
    using bf16 = sycl::ext::oneapi::bfloat16;
    static constexpr int kLocal = 8;   // threads on the same weights
    Args a;
    const bf16* P;
    const float* sx;   // [K / 32][Mpad]
    int Mpad;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>,
                                                           sycl::ext::oneapi::experimental::sub_group_size<1>};
    }
    // 16 K x 16 columns of small integers as VNNI BF16.
    template <class T>
    ESIMD_INLINE static es::simd<bf16, 256> pack(es::simd<uint32_t, 64> u) SYCL_ESIMD_FUNCTION {
        es::simd<uint16_t, 256> out;
        auto b = u.template bit_cast_view<T>();
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                es::simd<float, 16> f = es::simd<T, 16>(b.template select<16, 4>(g * 64 + j));
                out.template select<16, 2>((g * 2 + j / 2) * 32 + j % 2) = f.template bit_cast_view<uint16_t>().template select<16, 2>(1);
            }
        }
        return out.template bit_cast_view<bf16>();
    }
    ESIMD_INLINE void step(const es::simd<bf16, 256>& w, int m0, int k, bool first, Acc (&c)[MT]) const SYCL_ESIMD_FUNCTION {
        const unsigned width = unsigned(a.K) * 2u - 1u, height = unsigned(Mpad) - 1u;
        #pragma unroll
        for (int part = 0; part < 2; ++part) {
            const auto* p = reinterpret_cast<const uint32_t*>(P + size_t(part) * Mpad * a.K);
            #pragma unroll
            for (int i = 0; i < MT; ++i) {
                es::simd<uint32_t, 64> x = esx::lsc_load_2d<uint32_t, 8, 8, 1, false, false>(p, width, height, width, k / 2, m0 + i * 8);
                if (part == 0 && first) c[i] = 0.0f;
                c[i] = xmx::dpas<8, 8, float, float, bf16, bf16>(c[i], w, es::simd<bf16, 128>(x.template bit_cast_view<bf16>()));
            }
        }
    }
    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        const Plane p = plane(a, int(it.get_global_id(0)) * 16);
        const int m0 = int(it.get_global_id(1)) * MT * 8;
        if (m0 >= Mpad) return;
        Acc tot[MT], c[MT];
        #pragma unroll
        for (int i = 0; i < MT; ++i) tot[i] = 0.0f;
        #pragma unroll 1
        for (int b = 0; b < a.K / 256; ++b) {
            const uint32_t* t = tile_at<Q>(p.w, a.K, p.n, b);
            if constexpr (Q::TYPE == GGML_Q5_K) {
                const es::simd<uint32_t, 64> hdr = words<64>(t);
                const es::simd<uint32_t, 128> qh = words<128>(t + 64);
                #pragma unroll 1
                for (int g = 0; g < 4; ++g) {
                    es::simd<float, 16> d1, m1, d2, m2;
                    dp::decode_k45_scales_16(hdr, g, d1, m1, d2, m2);
                    const es::simd<uint32_t, 128> ql = words<128>(t + 192 + g * 128);
                    #pragma unroll 1
                    for (int sub = 0; sub < 2; ++sub) {
                        const int blk = b * 8 + g * 2 + sub;
                        es::simd<uint32_t, 128> u = ((ql >> uint32_t(sub * 4)) & 0x0F0F0F0Fu) | (((qh >> uint32_t(g * 2 + sub)) & 0x01010101u) << 4u);
                        step(pack<uint8_t>(u.template select<64, 1>(0)), m0, blk * 32, true, c);
                        step(pack<uint8_t>(u.template select<64, 1>(64)), m0, blk * 32 + 16, false, c);
                        const es::simd<float, 16> d = sub ? d2 : d1, dm = sub ? -m2 : -m1;
                        const es::simd<float, MT * 8> s = es::block_load<float, MT * 8>(sx + size_t(blk) * Mpad + m0);
                        #pragma unroll
                        for (int i = 0; i < MT; ++i) {
                            #pragma unroll
                            for (int r = 0; r < 8; ++r) {
                                const es::simd<float, 16> v = esx::fma<float, 16>(dm, es::simd<float, 16>(float(s[i * 8 + r])), tot[i].template select<16, 1>(r * 16));
                                tot[i].template select<16, 1>(r * 16) = esx::fma<float, 16>(d, c[i].template select<16, 1>(r * 16), v);
                            }
                        }
                    }
                }
            } else {
                const es::simd<float, 16> d = Q::d(t);
                #pragma unroll 1
                for (int h = 0; h < 4; ++h) {   // half * 2 + 16-K piece
                    const int half = h >> 1, is = h & 1;
                    const es::simd<uint32_t, 64> qh = words<64>(t + 512 + half * 128 + is * 64);
                    es::simd<uint32_t, 32> sc = words<32>(t + 768 + half * 32);
                    auto sb = sc.template bit_cast_view<int8_t>();
                    #pragma unroll 1
                    for (int l = 0; l < 2; ++l) {
                        const es::simd<uint32_t, 64> ql = words<64>(t + half * 256 + l * 128 + is * 64);
                        #pragma unroll
                        for (int nib = 0; nib < 2; ++nib) {
                            const int part = l + nib * 2;
                            const es::simd<float, 16> ds = d * es::simd<float, 16>(es::simd<int8_t, 16>(sb.template select<16, 4>(nib * 64 + l * 2 + is)));
                            const es::simd<uint32_t, 64> u = ((ql >> uint32_t(nib * 4)) & 0x0F0F0F0Fu) | (((qh >> uint32_t(part * 2)) & 0x03030303u) << 4u);
                            step(pack<int8_t>(((u | 0x80808080u) - 0x20202020u) ^ 0x80808080u), m0, b * 256 + half * 128 + part * 32 + is * 16, true, c);
                            #pragma unroll
                            for (int i = 0; i < MT; ++i) {
                                #pragma unroll
                                for (int r = 0; r < 8; ++r)
                                    tot[i].template select<16, 1>(r * 16) = esx::fma<float, 16>(ds, c[i].template select<16, 1>(r * 16), tot[i].template select<16, 1>(r * 16));
                            }
                        }
                    }
                }
            }
        }
        #pragma unroll
        for (int i = 0; i < MT; ++i) i8fast::store_rows(p.y, p.N, a.M, m0 + i * 8, p.n, tot[i]);
    }
};
#endif   // B70_MUSE_KQ_NO_EXACT

// ---------------------------------------------------------------------------------------------------------------------
// Activations -> int8 rows and scales. One thread per row and 512 K (256 when K asks for it). A block with Inf, NaN or a value beyond 1e30 gets the scale
// NaN and so reaches the output; a block below 1e-30 becomes zero.
// ---------------------------------------------------------------------------------------------------------------------
inline constexpr int pad32(int M) noexcept { return (M + 31) / 32 * 32; }
inline constexpr size_t scratch_bytes(int M, int K) noexcept {
    return size_t(M) * size_t(K) + size_t(K / 256) * size_t(pad32(M)) * sizeof(float);   // M K is a multiple of 256
}
static_assert(scratch_bytes(512, 19968) == 10383360 && scratch_bytes(512, 19968) <= i8fast::prefill_packed_bytes(19968));
static_assert(scratch_bytes(2, 256) <= i8fast::prefill_packed_bytes(256) && scratch_bytes(512, 256) <= i8fast::prefill_packed_bytes(256));

// 256 K of one row: its bytes and its scale. A kernel that holds the values in registers calls it in place of QuantKernel, as a
// sink of (values, row, block, M), and x is then nowhere in memory. Rows of several work-groups never share a byte.
struct ToScratch {
    int8_t* x;      // [M, K]
    float* scale;   // [K / 256][pad]
    int K, pad;
    ESIMD_INLINE void operator()(es::simd<float, 256>& v, int row, int b, int M) const SYCL_ESIMD_FUNCTION {
        constexpr auto al4 = es::properties{es::alignment<4>};
        es::simd<uint32_t, 64> top = 0u;   // the largest |x| as bits: NaN > Inf > every number
        #pragma unroll
        for (int k = 0; k < 256; k += 64) {
            es::simd<float, 64> e = v.template select<64, 1>(k);
            top = es::max<uint32_t>(top, es::simd<uint32_t, 64>(e.template bit_cast_view<uint32_t>() & 0x7fffffffu));
        }
        es::simd<float, 1> s, inv;
        i8fast::make_scales<1>(es::simd<uint32_t, 1>(es::hmax<uint32_t>(top)), s, inv);
        es::block_store<float, 1>(scale + size_t(b) * pad + row, s, al4);
        if (row == M - 1) {   // a ragged last tile reads whole cache lines of scales
            const int next16 = (M + 15) & ~15;
            #pragma unroll 1
            for (int m = M; m < next16; ++m) es::block_store<float, 1>(scale + size_t(b) * pad + m, es::simd<float, 1>(0.0f), al4);
            const es::simd<float, 16> z = 0.0f;
            #pragma unroll 1
            for (int m = next16; m < pad; m += 16)
                es::block_store<float, 16>(scale + size_t(b) * pad + m, z, es::properties{es::alignment<64>});
        }
        es::simd<float, 64> mul = float(inv[0]);
        mul.template select<32, 1>(32) = -float(inv[0]);
        es::simd<int8_t, 256> y;
        #pragma unroll
        for (int k = 0; k < 256; k += 64) {   // the low byte of 1.5 * 2^23 + q is q
            es::simd<float, 64> f = esx::fma<float, 64>(es::simd<float, 64>(v.template select<64, 1>(k)), mul, es::simd<float, 64>(kBiasF));
            y.template select<64, 1>(k) = f.template bit_cast_view<int8_t>().template select<64, 4>(0);
        }
        es::block_store<int8_t, 256>(x + size_t(row) * K + size_t(b) * 256, y, es::properties{es::alignment<64>});
    }
};
// Up to 32 rows also with one scale per row and 32 K, [K / 32][pad32(M)], and no negated blocks ("p32"): what every kernel in front of
// a projection writes for so few rows (B70_MUSE_KQ_P32_ALL), and the fused gate / up for `down`, in the room of its FP32 rows. 0 for
// a shape that no launcher takes.
inline constexpr bool p32_shape_ok(int M, int K) noexcept { return M >= 2 && M <= kSplitRows && K >= 256 && K % 256 == 0 && K <= kMaxK; }
inline constexpr size_t p32_scratch_bytes(int M, int K) noexcept {
    return p32_shape_ok(M, K) ? size_t(M) * size_t(K) + size_t(K / 32) * size_t(pad32(M)) * sizeof(float) : 0;
}
static_assert(p32_scratch_bytes(2, 19968) <= size_t(2) * 19968 * sizeof(float) && p32_scratch_bytes(16, 19968) == 399360);
static_assert(p32_scratch_bytes(32, 19968) == 718848 && p32_scratch_bytes(32, 19968) <= size_t(32) * 19968 * sizeof(float) &&
              p32_scratch_bytes(32, 19968) <= i8fast::prefill_packed_bytes(19968) && p32_scratch_bytes(32, 256) <= i8fast::prefill_packed_bytes(256));

// ToScratch for these rows: each 32 K on its own.
struct ToScratch32 {
    int8_t* x;      // [M, K]
    float* scale;   // [K / 32][pad]
    int K, pad;
    ESIMD_INLINE void operator()(es::simd<float, 256>& v, int row, int b, int M) const SYCL_ESIMD_FUNCTION {
        constexpr auto al4 = es::properties{es::alignment<4>};
        es::simd<uint32_t, 8> top;   // the largest |x| as bits: NaN > Inf > every number
        #pragma unroll
        for (int sb = 0; sb < 8; ++sb) {
            es::simd<float, 32> e = v.template select<32, 1>(sb * 32);
            top[sb] = es::hmax<uint32_t>(es::simd<uint32_t, 32>(e.template bit_cast_view<uint32_t>() & 0x7fffffffu));
        }
        es::simd<float, 8> s, inv;
        i8fast::make_scales<8>(top, s, inv);
        float* const to = scale + size_t(b) * 8 * pad;
        #pragma unroll
        for (int sb = 0; sb < 8; ++sb) es::block_store<float, 1>(to + sb * pad + row, es::simd<float, 1>(s.template select<1, 1>(sb)), al4);
        if (row == M - 1) {   // a ragged last tile reads whole cache lines of scales
            const int next16 = (M + 15) & ~15;
            const es::simd<float, 16> z = 0.0f;
            #pragma unroll 1
            for (int sb = 0; sb < 8; ++sb) {
                float* const st = to + sb * pad;
                #pragma unroll 1
                for (int m = M; m < next16; ++m) es::block_store<float, 1>(st + m, es::simd<float, 1>(0.0f), al4);
                #pragma unroll 1
                for (int m = next16; m < pad; m += 16) es::block_store<float, 16>(st + m, z, es::properties{es::alignment<64>});
            }
        }
        es::simd<int8_t, 256> y;
        #pragma unroll
        for (int sb = 0; sb < 8; ++sb) {   // the low byte of 1.5 * 2^23 + q is q
            es::simd<float, 32> f = esx::fma<float, 32>(es::simd<float, 32>(v.template select<32, 1>(sb * 32)), es::simd<float, 32>(float(inv[sb])),
                                                        es::simd<float, 32>(kBiasF));
            y.template select<32, 1>(sb * 32) = f.template bit_cast_view<int8_t>().template select<32, 4>(0);
        }
        es::block_store<int8_t, 256>(x + size_t(row) * K + size_t(b) * 256, y, es::properties{es::alignment<64>});
    }
};

// The layout that try_int8() reads. scratch holds scratch_bytes(M, K).
inline ToScratch to_scratch(void* scratch, int M, int K) noexcept {
    auto* const x = static_cast<int8_t*>(scratch);
    return {x, reinterpret_cast<float*>(x + size_t(M) * K), K, pad32(M)};
}

// The layout with p32_in. scratch holds p32_scratch_bytes(M, K).
inline ToScratch32 to_scratch_p32(void* scratch, int M, int K) noexcept {
    auto* const x = static_cast<int8_t*>(scratch);
    return {x, reinterpret_cast<float*>(x + size_t(M) * K), K, pad32(M)};
}

template <int BL, class Sink = ToScratch>
struct QuantKernel : Props {
    const float* X;
    Sink out;
    int M;
    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        const int row = int(it.get_global_id(0)), b0 = int(it.get_global_id(1)) * BL;
        #pragma unroll
        for (int b = b0; b < b0 + BL; ++b) {
            const float* const src = X + size_t(row) * out.K + size_t(b) * 256;
            es::simd<float, 256> v;
            #pragma unroll
            for (int k = 0; k < 256; k += 64) v.template select<64, 1>(k) = es::block_load<float, 64>(src + k, es::properties{es::alignment<64>});
            out(v, row, b, M);
        }
    }
};

// ---------------------------------------------------------------------------------------------------------------------
// GEMM on the rounded rows
// ---------------------------------------------------------------------------------------------------------------------
// t += d * (bias + dpas). d is negative for odd blocks.
ESIMD_INLINE void mac(Acc& t, const es::simd<int32_t, 128>& bias, const es::simd<int8_t, 512>& w, const es::simd<int8_t, 256>& x,
                      const es::simd<float, 16>& d) SYCL_ESIMD_FUNCTION {
    es::simd<int32_t, 128> s = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(bias, w, x);
    auto f = s.template bit_cast_view<float>();
    #pragma unroll
    for (int r = 0; r < 8; ++r)
        t.template select<16, 1>(r * 16) = esx::fma<float, 16>(f.template select<16, 1>(r * 16), d, t.template select<16, 1>(r * 16));
}
// acc += scale * (t - the bias that is left), for the rows of one tile
template <int MT>
ESIMD_INLINE void close_block(Acc (&acc)[MT], Acc (&t)[MT], const es::simd<float, 16>& dsum, const es::simd<float, MT * 8>& s) SYCL_ESIMD_FUNCTION {
    const es::simd<float, 16> off = dsum * -kBiasF;
    #pragma unroll
    for (int i = 0; i < MT; ++i) {
        #pragma unroll
        for (int r = 0; r < 8; ++r)
            acc[i].template select<16, 1>(r * 16) = esx::fma<float, 16>(es::simd<float, 16>(t[i].template select<16, 1>(r * 16) + off),
                                                                        es::simd<float, 16>(float(s[i * 8 + r])), acc[i].template select<16, 1>(r * 16));
    }
}

// acc += s d dot for eight rows, s: one scale per row for these 32 K. Taking the bias out is exact, |dot| <= 32 * 128 * 127 < 2^22.
static_assert(32 * 128 * 127 == 520192 && 520192 < (1 << 22));
ESIMD_INLINE void mac_p32(Acc& acc, const es::simd<int32_t, 128>& bias, const es::simd<int8_t, 512>& w, const es::simd<int8_t, 256>& x,
                          const es::simd<float, 16>& d, const es::simd<float, 8>& s) SYCL_ESIMD_FUNCTION {
    es::simd<int32_t, 128> i = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(bias, w, x);
    auto f = i.template bit_cast_view<float>();
    f -= kBiasF;
    #pragma unroll
    for (int r = 0; r < 8; ++r)
        acc.template select<16, 1>(r * 16) = esx::fma<float, 16>(f.template select<16, 1>(r * 16), es::simd<float, 16>(d * float(s[r])), acc.template select<16, 1>(r * 16));
}

// Few rows. A work-group owns 8 MT WM rows of 16 WN columns; WK threads take every WK-th 256-K tile of them, fold their own
// weights and add up through SLM. The bits of a row do not depend on M or WM. GU: the same 16 WN columns of gate and up, and
// SiLU(gate) * up is all that leaves the registers. A thread runs through the K of gate, puts its sums into SLM and only then
// starts on up: the sums of both at once do not fit 128 registers beside a fold. L1C: see words().
// P32_IN: x has a scale per 32 K. MT = 4 tiles of 8 rows are 17 .. 32 rows on one fold of the weights. A thread has registers for them only
// without sums per 256 K, so on a scale per 256 K every 32 K is scaled on its own as well: the bits are not those of MT = 2 there
// (relL2 below 1e-4). For one MT and WK they still do not depend on M.
// P32_OUT, all rows in one work-group: GU leaves its result as such rows for `down`. Two threads, one per 16 columns, share the largest
// value of each row. With WK > 1 they are the ones of tk = 0, and the others only meet the barriers.
template <class Q, int WK, int WM, int WN, bool GU, int L1C = 0, bool P32_IN = false, bool P32_OUT = false, int MT = 2>
struct SplitKernel : Props {
    static_assert(MT == 2 || (MT == 4 && WM == 1));
    static constexpr int NP = GU ? 2 : 1, WG = WK * WM * WN, TROWS = 8 * MT, ROWS = TROWS * WM, COLS = 16 * WN, kLocal = WG;
    static constexpr uint32_t PART = MT * 512u, SLM = WK > 1 ? uint32_t(WG) * NP * PART : GU ? uint32_t(WG) * PART : 64u;
    static_assert(WG <= 64 && SLM <= 64 * 1024 && (!P32_OUT || (GU && WM == 1 && WN == 2 && (WK == 1 || (MT == 4 && (WK == 2 || WK == 4))))));
    Args a;

    // SiLU(gate) * up of rows 16 H .. x 16 columns -> its half of 32 bytes per row, and the scales. rows: of these 16, none if <= 0, and then
    // only scales of zero. SLM: 1 KB per part and H, free by now. Each has its own, so no thread writes what the other one may still read.
    // live: the thread holds the sums. The others only meet the two barriers.
    template <int H>
    ESIMD_INLINE void store_p32(const Plane& p, int part, bool live, int rows, Acc (&v)[MT]) const SYCL_ESIMD_FUNCTION {
        constexpr auto al = es::properties{es::alignment<64>};
        const int col = part & 1;
        const uint32_t mine = uint32_t(part) * PART + H * 1024u, other = uint32_t(part ^ 1) * PART + H * 1024u;
        es::simd<uint32_t, 16> top = 0u;   // the largest |x| of a row as bits: NaN > Inf > every number
        if (live) {
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                if (rows > i * 8) {
                    es::simd<uint32_t, 128> bits = v[H * 2 + i].template bit_cast_view<uint32_t>() & 0x7fffffffu;
                    #pragma unroll
                    for (int r = 0; r < 8; ++r) top[i * 8 + r] = es::hmax<uint32_t>(es::simd<uint32_t, 16>(bits.template select<16, 1>(r * 16)));
                }
            }
            es::slm_block_store<uint32_t, 16>(mine, top, al);
        }
        es::barrier();
        es::simd<float, 16> s = 0.0f;
        es::simd<int8_t, 128> keep = 0;
        if (live) {
            top = es::max<uint32_t>(top, es::slm_block_load<uint32_t, 16>(other, al));
            top.merge(0u, es::simd<int32_t, 16>(0, 1) >= rows);   // their scales are zero
            es::simd<float, 16> inv;
            i8fast::make_scales<16>(top, s, inv);
            es::simd<int8_t, 128> y[2];   // even and odd rows, 16 columns
            y[0] = 0, y[1] = 0;
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                if (rows > i * 8) {
                    #pragma unroll
                    for (int r = 0; r < 8; ++r) {   // the low byte of 1.5 * 2^23 + q is q
                        es::simd<float, 16> f = esx::fma<float, 16>(es::simd<float, 16>(v[H * 2 + i].template select<16, 1>(r * 16)), es::simd<float, 16>(float(inv[i * 8 + r])),
                                                                    es::simd<float, 16>(kBiasF));
                        y[r % 2].template select<16, 1>((i * 8 + r) / 2 * 16) = f.template bit_cast_view<int8_t>().template select<16, 4>(0);
                    }
                }
            }
            // Column 0 writes the even rows and column 1 the odd ones, 32 bytes each.
            es::simd<int8_t, 128> give = y[1];
            keep = y[0];
            if (col) give = y[0], keep = y[1];
            es::slm_block_store<int8_t, 128>(mine + 128u, give, al);
        }
        es::barrier();
        if (!live) return;
        const es::simd<int8_t, 128> theirs = es::slm_block_load<int8_t, 128>(other + 128u, al);
        es::simd<int8_t, 128> lo = keep, hi = theirs;
        if (col) lo = theirs, hi = keep;
        int8_t* const x = reinterpret_cast<int8_t*>(p.y);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int row = j * 2 + col;   // of these 16
            if (row < rows) {
                es::simd<int8_t, 32> z;
                z.template select<16, 1>(0) = lo.template select<16, 1>(j * 16);
                z.template select<16, 1>(16) = hi.template select<16, 1>(j * 16);
#ifdef B70_MUSE_2J_SWEEP
                constexpr int S = L1C / 10 % 10;
                if constexpr (S != 0) {
                    using enum es::cache_hint;
                    es::block_store<int8_t, 32>(x + size_t(H * 16 + row) * p.N + p.n, z,
                        es::properties{es::alignment<32>, es::cache_hint_L1<S == 2 ? write_through : S == 3 ? streaming : uncached>, es::cache_hint_L2<S == 4 ? uncached : write_back>});
                } else
#endif
                es::block_store<int8_t, 32>(x + size_t(H * 16 + row) * p.N + p.n, z, es::properties{es::alignment<32>});
            }
        }
        if (col == 0) {
            float* const to = reinterpret_cast<float*>(x + size_t(a.M) * p.N) + size_t(p.n / 32) * a.pad;   // pad32(M) = 32 scales
            if constexpr (MT == 2) {
                es::simd<float, 32> tail = 0.0f;
                tail.template select<16, 1>(0) = s;
                es::block_store<float, 32>(to, tail, al);
            } else {
                if (H == 0 || a.pad >= 32) es::block_store<float, 16>(to + H * 16, s, al);
            }
        }
    }

    static ESIMD_INLINE void put(uint32_t o, Acc& v) SYCL_ESIMD_FUNCTION {
        constexpr auto al = es::properties{es::alignment<64>};
        es::slm_block_store<float, 64>(o, es::simd<float, 64>(v.template select<64, 1>(0)), al);
        es::slm_block_store<float, 64>(o + 256u, es::simd<float, 64>(v.template select<64, 1>(64)), al);
    }

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        if constexpr (WK > 1 || GU) es::slm_init<SLM>();
        constexpr auto al = es::properties{es::alignment<64>};
        const int id = int(it.get_local_id(1)), tk = id / (WM * WN), part = id % (WM * WN), M = a.M;
        const int m0 = int(it.get_group(0)) * ROWS + part / WN * TROWS;
        const Plane p = plane(a, int(it.get_group(1)) * COLS);
        const int n = p.n + part % WN * 16;
        const int rows = M - m0 < TROWS ? M - m0 : TROWS;
        const unsigned width = unsigned(a.K) - 1u, height = unsigned(M) - 1u;
        const es::simd<int32_t, 128> bias = kBias;
        if constexpr (WK == 1)
            if (rows <= 0) return;

        Acc acc[MT];
        #pragma unroll 1
        for (int g = 0; g < NP; ++g) {
            const uint32_t* const w = g ? reinterpret_cast<const uint32_t*>(a.w1) : p.w;
            #pragma unroll
            for (int i = 0; i < MT; ++i) acc[i] = 0.0f;
            if (rows > 0) {
                #pragma unroll 1
                for (int b = tk; b < a.K / 256; b += WK) {
#ifdef B70_MUSE_2J_SWEEP
                    if constexpr (L1C >= 100) {
                        if (b + WK < a.K / 256) {
                            const uint32_t* const next = tile_at<Q>(w, a.K, n, b + WK);
                            #pragma unroll
                            for (int i = 0; i + 64 <= Q::WORDS; i += 64)
                                es::prefetch<uint32_t, 64>(next + i, es::properties{es::cache_hint_L1<es::cache_hint::streaming>, es::cache_hint_L2<es::cache_hint::cached>});
                        }
                    }
#endif
                    if constexpr (P32_IN) {
                        Q::template tile<L1C>(tile_at<Q>(w, a.K, n, b), [&](int i, const es::simd<int8_t, 512>& v, const es::simd<float, 16>& d) SYCL_ESIMD_FUNCTION {
                            #pragma unroll
                            for (int h = 0; h < MT / 2; ++h) {   // 16 rows
                                if (h == 0 || rows > 16) {
                                    es::simd<uint32_t, 128> x = esx::lsc_load_2d<uint32_t, 8, 16, 1, false, false>(   // rows from M on read as zero
                                        reinterpret_cast<const uint32_t*>(a.x), width, height, width, b * 64 + i * 8, m0 + h * 16);
                                    es::simd<float, 16> s = es::block_load<float, 16>(a.scale + size_t(b * 8 + i) * a.pad + m0 + h * 16, al);
                                    mac_p32(acc[h * 2], bias, v, x.template bit_cast_view<int8_t>().template select<256, 1>(0), d, s.template select<8, 1>(0));
                                    if (rows > h * 16 + 8)
                                        mac_p32(acc[h * 2 + 1], bias, v, x.template bit_cast_view<int8_t>().template select<256, 1>(256), d, s.template select<8, 1>(8));
                                }
                            }
                        });
                    } else if constexpr (MT == 4) {
                        const es::simd<float, 16> s0 = es::block_load<float, 16>(a.scale + size_t(b) * a.pad + m0, al);
                        es::simd<float, 16> s1 = 0.0f;
                        if (rows > 16) s1 = es::block_load<float, 16>(a.scale + size_t(b) * a.pad + m0 + 16, al);
                        Q::template tile<L1C>(tile_at<Q>(w, a.K, n, b), [&](int i, const es::simd<int8_t, 512>& v, es::simd<float, 16> d) SYCL_ESIMD_FUNCTION {
                            if (i & 1) d = -d;   // ToScratch negates the odd blocks
                            #pragma unroll
                            for (int h = 0; h < 2; ++h) {   // 16 rows
                                if (h == 0 || rows > 16) {
                                    es::simd<uint32_t, 128> x = esx::lsc_load_2d<uint32_t, 8, 16, 1, false, false>(   // rows from M on read as zero
                                        reinterpret_cast<const uint32_t*>(a.x), width, height, width, b * 64 + i * 8, m0 + h * 16);
                                    es::simd<float, 16> sh = h ? s1 : s0;
                                    mac_p32(acc[h * 2], bias, v, x.template bit_cast_view<int8_t>().template select<256, 1>(0), d, sh.template select<8, 1>(0));
                                    if (rows > h * 16 + 8)
                                        mac_p32(acc[h * 2 + 1], bias, v, x.template bit_cast_view<int8_t>().template select<256, 1>(256), d, sh.template select<8, 1>(8));
                                }
                            }
                        });
                    } else {
                        const es::simd<float, 16> s = es::block_load<float, 16>(a.scale + size_t(b) * a.pad + m0, al);
                        Acc t[MT];
                        #pragma unroll
                        for (int i = 0; i < MT; ++i) t[i] = 0.0f;
                        es::simd<float, 16> dsum = 0.0f;
                        Q::template tile<L1C>(tile_at<Q>(w, a.K, n, b), [&](int i, const es::simd<int8_t, 512>& v, es::simd<float, 16> d) SYCL_ESIMD_FUNCTION {
                            es::simd<uint32_t, 128> x = esx::lsc_load_2d<uint32_t, 8, 16, 1, false, false>(   // rows from M on read as zero
                                reinterpret_cast<const uint32_t*>(a.x), width, height, width, b * 64 + i * 8, m0);
                            if (i & 1) d = -d;
                            dsum += d;
                            mac(t[0], bias, v, x.template bit_cast_view<int8_t>().template select<256, 1>(0), d);
                            if (rows > 8) mac(t[1], bias, v, x.template bit_cast_view<int8_t>().template select<256, 1>(256), d);
                        });
                        close_block<MT>(acc, t, dsum, s);
                    }
                }
            }
            if constexpr (WK > 1) {
                #pragma unroll
                for (int i = 0; i < MT; ++i) put(uint32_t(id * NP + g) * PART + uint32_t(i) * 512u, acc[i]);
            } else if constexpr (GU) {
                if (g == 0) {   // this thread alone reads it back
                    #pragma unroll
                    for (int i = 0; i < MT; ++i)
                        if (rows > i * 8) put(uint32_t(id) * PART + uint32_t(i) * 512u, acc[i]);
                }
            }
        }
        if constexpr (WK == 1) {
            #pragma unroll
            for (int i = 0; i < MT; ++i) {
                if constexpr (GU) {
                    if (rows > i * 8) {
                        const uint32_t o = uint32_t(id) * PART + uint32_t(i) * 512u;
                        Acc gate;
                        gate.template select<64, 1>(0) = es::slm_block_load<float, 64>(o, al);
                        gate.template select<64, 1>(64) = es::slm_block_load<float, 64>(o + 256u, al);
                        if constexpr (P32_OUT) acc[i] = i8fast::swiglu<128>(gate, acc[i]);
                        else i8fast::store_rows(p.y, p.N, M, m0 + i * 8, n, i8fast::swiglu<128>(gate, acc[i]));
                    }
                } else {
                    i8fast::store_rows(p.y, p.N, M, m0 + i * 8, n, acc[i]);
                }
            }
            if constexpr (P32_OUT) {
                store_p32<0>(p, part, true, rows < 16 ? rows : 16, acc);
                if constexpr (MT == 4) store_p32<1>(p, part, true, rows - 16, acc);   // no row at all: scales of zero
            }
        } else if constexpr (P32_OUT) {
            es::barrier();
            const bool live = tk == 0;   // one thread per part adds up and keeps the rows in its registers
            if (live) {
                const auto sum = [&](int g, int i) SYCL_ESIMD_FUNCTION {
                    const uint32_t o = uint32_t(part * NP + g) * PART + uint32_t(i) * 512u;
                    Acc v;
                    v.template select<64, 1>(0) = es::slm_block_load<float, 64>(o, al);
                    v.template select<64, 1>(64) = es::slm_block_load<float, 64>(o + 256u, al);
                    #pragma unroll
                    for (int k = 1; k < WK; ++k) {
                        const uint32_t next = o + uint32_t(k * WM * WN * NP) * PART;
                        v.template select<64, 1>(0) += es::slm_block_load<float, 64>(next, al);
                        v.template select<64, 1>(64) += es::slm_block_load<float, 64>(next + 256u, al);
                    }
                    return v;
                };
                #pragma unroll
                for (int i = 0; i < MT; ++i)
                    if (rows > i * 8) acc[i] = i8fast::swiglu<128>(sum(0, i), sum(1, i));
            }
            es::barrier();   // every sum has been read, and store_p32 writes over them
            store_p32<0>(p, part, live, rows < 16 ? rows : 16, acc);
            if constexpr (MT == 4) store_p32<1>(p, part, live, rows - 16, acc);
        } else {
            es::barrier();
            const auto sum = [&](int g, int row) SYCL_ESIMD_FUNCTION {
                es::simd<float, 16> v = es::slm_block_load<float, 16>(uint32_t(part * NP + g) * PART + uint32_t(row) * 64u, al);
                #pragma unroll
                for (int k = 1; k < WK; ++k)
                    v += es::slm_block_load<float, 16>(uint32_t((k * WM * WN + part) * NP + g) * PART + uint32_t(row) * 64u, al);
                return v;
            };
            #pragma unroll 1
            for (int row = tk; row < rows; row += WK) {
                es::simd<float, 16> v = sum(0, row);
                if constexpr (GU) v = i8fast::swiglu<16>(v, sum(1, row));
                es::block_store<float, 16>(p.y + size_t(m0 + row) * p.N + n, v, al);
            }
        }
    }
};

// ---------------------------------------------------------------------------------------------------------------------
// The head and its greedy pick, B70_MUSE_KQ_HEAD_ARGMAX. The sums are those of SplitKernel with WK = 1, but no logit leaves the
// registers: a thread leaves the largest t = raw * pre_scale * (1 / cap) of its 16 columns per row, and HeadArgmaxFoldKernel applies
// the tanh of gemma4_softcap_value to those. The picks are the ones of launch_gemma4_softcap_argmax.
//   ESIMD has no tanh with the bits of sycl::tanh, and tanh rounds different t to one value, where the lower ID wins. So a thread
//   marks its maximum when another t of the 16 is so near that the tanh might tie or swap them. A mark that could decide a row makes
//   its pick kHeadUnresolved, and the caller takes the logits after all. test_muse_2i_hints_head_embed_gpu.cpp checks the
//   bounds behind kNear for every float.
//   From |t| = kTanhOne on sycl::tanh is 1, so such t are equal, and the lower ID is the pick without a mark. NaN never wins; a row
//   of nothing else picks 0.
// Partials, in the room of the logits: [width / 16][2][H] with H = 16 or 32 rows, the t and the IDs, whose top bit is the mark.
// MT = 4: a thread holds 17 .. 32 rows, with the sums of SplitKernel's MT = 4. The logits behind kHeadUnresolved must come from the same MT.
// ---------------------------------------------------------------------------------------------------------------------
// kTanhOne = 10.0f is safely above the correctly rounded FP32 tanh saturation boundary (~9.010913f), so no finite
// unsaturated logit can be clamped into an artificial tie with +Inf/-Inf.
inline constexpr float kTanhOne = 10.0f, kNoLogit = -1e30f, kNear = 4e-6f;
inline constexpr int32_t kHeadUnresolved = -1;
inline constexpr int head_part_rows(int M) noexcept { return M <= 16 ? 16 : 32; }
inline constexpr size_t head_part_floats(int width, int M) noexcept { return size_t(width / 16) * 2 * size_t(head_part_rows(M)); }
static_assert(head_part_floats(202048, 2) == size_t(2) * 202048 && head_part_floats(202048, 17) <= size_t(17) * 202048);

// tanh(t) within 1e-6, for |t| <= kTanhOne
template <int N>
ESIMD_INLINE es::simd<float, N> near_tanh(const es::simd<float, N>& t) SYCL_ESIMD_FUNCTION {
    const es::simd<float, N> e = es::exp(es::simd<float, N>(t * 2.0f));
    return es::simd<float, N>(1.0f) - es::simd<float, N>(2.0f) * es::inv(es::simd<float, N>(e + 1.0f));
}

template <class Q, int WM, int WN, int L1C = 0, int MT = 2>
struct HeadArgmaxSplitKernel : Props {
    static_assert(MT == 2 || (MT == 4 && WM == 1));
    static constexpr int WG = WM * WN, TROWS = 8 * MT, ROWS = TROWS * WM, COLS = 16 * WN, kLocal = WG;
    Args a;   // y0: the partials
    float pre_scale, inv_cap;

    ESIMD_INLINE void best(Acc& v, int n, es::simd<float, 8>& top, es::simd<uint32_t, 8>& ids) const SYCL_ESIMD_FUNCTION {
        Acc t = v * pre_scale;   // two roundings, as in gemma4_softcap_value
        t *= inv_cap;
        const es::simd<uint32_t, 128> mag = t.template bit_cast_view<uint32_t>() & 0x7fffffffu;
        t = es::max(t, Acc(-kTanhOne));
        t = es::min(t, Acc(kTanhOne));
        const es::simd_mask<128> nan = mag > 0x7f800000u;
        t.merge(-kTanhOne, nan);
        Acc g = near_tanh<128>(t);
        t.merge(kNoLogit, nan);
        g.merge(-2.0f, nan);
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const es::simd<float, 16> row = t.template select<16, 1>(r * 16), near = g.template select<16, 1>(r * 16);
            const float most = es::hmax<float>(row), edge = es::hmax<float>(near) - kNear;
            const uint32_t at = es::pack_mask(es::simd_mask<16>(row == most));
            const uint32_t close = es::pack_mask(es::simd_mask<16>(near >= edge)) & ~at;
            top[r] = most;
            ids[r] = uint32_t(n + int(es::fbl(at))) | (close ? 0x80000000u : 0u);
        }
    }
    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        constexpr auto al = es::properties{es::alignment<64>};
        const int id = int(it.get_local_id(1)), M = a.M;
        const int m0 = int(it.get_group(0)) * ROWS + id / WN * TROWS, n = int(it.get_group(1)) * COLS + id % WN * 16;
        const int rows = M - m0;
        if (rows <= 0) return;
        const unsigned width = unsigned(a.K) - 1u, height = unsigned(M) - 1u;
        const es::simd<int32_t, 128> bias = kBias;
        const auto* const w = reinterpret_cast<const uint32_t*>(a.w0);
        Acc acc[MT];
        #pragma unroll
        for (int i = 0; i < MT; ++i) acc[i] = 0.0f;
        #pragma unroll 1
        for (int b = 0; b < a.K / 256; ++b) {   // as SplitKernel
            const es::simd<float, 16> s = es::block_load<float, 16>(a.scale + size_t(b) * a.pad + m0, al);
            if constexpr (MT == 4) {
                es::simd<float, 16> s1 = 0.0f;
                if (rows > 16) s1 = es::block_load<float, 16>(a.scale + size_t(b) * a.pad + m0 + 16, al);
                Q::template tile<L1C>(tile_at<Q>(w, a.K, n, b), [&](int i, const es::simd<int8_t, 512>& v, es::simd<float, 16> d) SYCL_ESIMD_FUNCTION {
                    if (i & 1) d = -d;
                    #pragma unroll
                    for (int h = 0; h < 2; ++h) {   // 16 rows
                        if (h == 0 || rows > 16) {
                            es::simd<uint32_t, 128> x = esx::lsc_load_2d<uint32_t, 8, 16, 1, false, false>(   // rows from M on read as zero
                                reinterpret_cast<const uint32_t*>(a.x), width, height, width, b * 64 + i * 8, m0 + h * 16);
                            es::simd<float, 16> sh = h ? s1 : s;
                            mac_p32(acc[h * 2], bias, v, x.template bit_cast_view<int8_t>().template select<256, 1>(0), d, sh.template select<8, 1>(0));
                            if (rows > h * 16 + 8)
                                mac_p32(acc[h * 2 + 1], bias, v, x.template bit_cast_view<int8_t>().template select<256, 1>(256), d, sh.template select<8, 1>(8));
                        }
                    }
                });
            } else {
                Acc t[2];
                t[0] = 0.0f, t[1] = 0.0f;
                es::simd<float, 16> dsum = 0.0f;
                Q::template tile<L1C>(tile_at<Q>(w, a.K, n, b), [&](int i, const es::simd<int8_t, 512>& v, es::simd<float, 16> d) SYCL_ESIMD_FUNCTION {
                    es::simd<uint32_t, 128> x = esx::lsc_load_2d<uint32_t, 8, 16, 1, false, false>(   // rows from M on read as zero
                        reinterpret_cast<const uint32_t*>(a.x), width, height, width, b * 64 + i * 8, m0);
                    if (i & 1) d = -d;
                    dsum += d;
                    mac(t[0], bias, v, x.template bit_cast_view<int8_t>().template select<256, 1>(0), d);
                    if (rows > 8) mac(t[1], bias, v, x.template bit_cast_view<int8_t>().template select<256, 1>(256), d);
                });
                close_block<2>(acc, t, dsum, s);
            }
        }
        const int H = head_part_rows(M);
        float* const to = a.y0 + size_t(n / 16) * 2 * size_t(H) + m0;
        #pragma unroll
        for (int i = 0; i < MT; ++i) {   // rows from M on are never read. MT = 2 writes them, MT = 4 no tile without a row
            if constexpr (MT == 4)
                if (rows <= i * 8) continue;   // so nothing goes past H, whatever M is
            es::simd<float, 8> top;
            es::simd<uint32_t, 8> ids;
            best(acc[i], n, top, ids);
            es::block_store<float, 8>(to + i * 8, top, es::properties{es::alignment<32>});
            es::block_store<float, 8>(to + H + i * 8, ids.template bit_cast_view<float>(), es::properties{es::alignment<32>});
        }
    }
};

// One work-group per row over its partials.
struct HeadArgmaxFoldKernel {
    static constexpr int WG = 256;
    const float* parts;
    int count, H;   // partials per row
    float cap;
    int32_t* picks;
    sycl::local_accessor<float, 1> val, mark;
    sycl::local_accessor<int32_t, 1> idx;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>,
                                                           sycl::ext::oneapi::experimental::sub_group_size<16>};
    }
    void operator()(sycl::nd_item<1> it) const {
        const int m = int(it.get_group(0)), tid = int(it.get_local_id(0));
        float best_v = -1e38f, marked = -1e38f;
        int32_t best_i = 0;
        for (int i = tid; i < count; i += WG) {
            const float* const p = parts + size_t(i) * 2 * size_t(H) + m;
            if (p[0] < -100.0f) continue;   // kNoLogit
            const float v = cap * sycl::tanh(p[0]);
            const uint32_t id = sycl::bit_cast<uint32_t>(p[H]);
            if ((id >> 31) && v > marked) marked = v;
            if (v > best_v) best_v = v, best_i = int32_t(id & 0x7fffffffu);
        }
        val[tid] = best_v, idx[tid] = best_i, mark[tid] = marked;
        it.barrier(sycl::access::fence_space::local_space);
        for (int stride = WG / 2; stride > 0; stride >>= 1) {
            if (tid < stride) {
                const float ov = val[tid + stride], om = mark[tid + stride];
                const int32_t oi = idx[tid + stride];
                if (ov > val[tid] || (ov == val[tid] && oi < idx[tid])) val[tid] = ov, idx[tid] = oi;
                if (om > mark[tid]) mark[tid] = om;
            }
            it.barrier(sycl::access::fence_space::local_space);
        }
        if (tid == 0) picks[m] = mark[0] > -1e37f && mark[0] >= val[0] - cap * kNear ? kHeadUnresolved : idx[0];
    }
};

// Many rows. A thread owns 32 rows x 16 columns, a work-group 32 WM rows x 16 WN columns. Every 64 K of a column tile are
// folded once per work-group and shared through SLM, in three buffers with a split barrier; the folding threads rotate. GU:
// thread column 0 computes gate and 1 up, and they swap halves of their rows for SiLU(gate) * up.
template <class Q, int WM, int WN, bool GU>
struct TeamKernel : Props {
    static_assert(WM >= 2 && (!GU || WN == 2));
    static constexpr int MT = 4, WG = WM * WN, ROWS = 32 * WM, COLS = GU ? 16 : 16 * WN, NB = 3, kLocal = WG;
    static constexpr int KC = WM >= 8 ? 256 : 128, KB = KC / 32, UNITS = WN * (KC / 64);
    static constexpr uint32_t DOFF = WN * KB * 512, BUF = DOFF + WN * KB * 64, SWAP = GU ? WG * 1024 : 0;
    static constexpr uint32_t SLM = NB * BUF > SWAP ? NB * BUF : SWAP;
    static_assert(SLM <= 64 * 1024 && WG <= 64);
    Args a;

    ESIMD_INLINE void stage(const Plane& p, int t, int step, uint32_t buf) const SYCL_ESIMD_FUNCTION {
        constexpr auto al = es::properties{es::alignment<64>};
        #pragma unroll 1
        for (int u = (t + step * UNITS) % WG; u < UNITS; u += WG) {
            const int c = u % WN, k = step * KC + u / WN * 64;
            const uint32_t* const w = GU && c ? reinterpret_cast<const uint32_t*>(a.w1) : p.w;
            Q::quarter(tile_at<Q>(w, a.K, GU ? p.n : p.n + c * 16, k / 256), k % 256 / 64,
                       [&](int i, es::simd<int8_t, 512>& v, const es::simd<float, 16>& d) SYCL_ESIMD_FUNCTION {
                const uint32_t o = uint32_t(i % KB * WN + c);
                es::slm_block_store<int8_t, 256>(buf + o * 512u, es::simd<int8_t, 256>(v.template select<256, 1>(0)), al);
                es::slm_block_store<int8_t, 256>(buf + o * 512u + 256u, es::simd<int8_t, 256>(v.template select<256, 1>(256)), al);
                es::slm_block_store<float, 16>(buf + DOFF + o * 64u, d, al);
            });
        }
    }

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<SLM>();
        constexpr auto al = es::properties{es::alignment<64>};
        const int id = int(it.get_local_id(1)), lm = id / WN, ln = id % WN, M = a.M;
        const int m0 = int(it.get_group(0)) * ROWS + lm * 32;
        const Plane p = plane(a, int(it.get_group(1)) * COLS);
        const int n = GU ? p.n : p.n + ln * 16;
        const bool live = m0 < M;   // the others still fold and meet every barrier
        const unsigned width = unsigned(a.K) - 1u, height = unsigned(M) - 1u;
        const es::simd<int32_t, 128> bias = kBias;
        Acc acc[MT];
        #pragma unroll
        for (int i = 0; i < MT; ++i) acc[i] = 0.0f;

        const int steps = a.K / KC;
        stage(p, id, 0, 0u);
        es::barrier();
        #pragma unroll 1
        for (int b = 0; b < steps; ++b) {
            // Step b + 1 goes to the buffer of step b - 2, which every thread had read when it signalled in step b - 1.
            if (b + 1 < steps) stage(p, id, b + 1, uint32_t((b + 1) % NB) * BUF);
            es::fence<es::memory_kind::local, es::fence_flush_op::none, es::fence_scope::group>();
            esx::split_barrier<esx::split_barrier_action::signal>();
            const uint32_t buf = uint32_t(b % NB) * BUF;
            if (live) {
                Acc t[MT];
                #pragma unroll
                for (int i = 0; i < MT; ++i) t[i] = 0.0f;
                es::simd<float, 16> dsum = 0.0f;
                #pragma unroll 1
                for (int j = 0; j < KB; j += 2) {
                    #pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const uint32_t o = uint32_t((j + h) * WN + ln);
                        es::simd<uint32_t, 256> x = esx::lsc_load_2d<uint32_t, 8, 32, 1, false, false>(   // rows from M on read as zero
                            reinterpret_cast<const uint32_t*>(a.x), width, height, width, b * (KC / 4) + (j + h) * 8, m0);
                        es::simd<int8_t, 512> w;
                        w.template select<256, 1>(0) = es::slm_block_load<int8_t, 256>(buf + o * 512u, al);
                        w.template select<256, 1>(256) = es::slm_block_load<int8_t, 256>(buf + o * 512u + 256u, al);
                        es::simd<float, 16> d = es::slm_block_load<float, 16>(buf + DOFF + o * 64u, al);
                        if (h) d = -d;
                        dsum += d;
                        #pragma unroll
                        for (int i = 0; i < MT; ++i)
                            mac(t[i], bias, w, x.template bit_cast_view<int8_t>().template select<256, 1>(i * 256), d);
                    }
                }
                close_block<MT>(acc, t, dsum, es::block_load<float, 32>(a.scale + size_t(b * KC / 256) * a.pad + m0, al));
            }
            esx::split_barrier<esx::split_barrier_action::wait>();
        }
        if constexpr (GU) {
            es::barrier();   // the last buffer has been read
            const uint32_t out = uint32_t(id) * 1024u, in = uint32_t(id ^ 1) * 1024u;
            const int give = ln ? 0 : 2, keep = 2 - give;   // tiles of 8 rows
            if (live) {
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    Acc v = give ? acc[2 + i] : acc[i];
                    es::slm_block_store<float, 64>(out + uint32_t(i) * 512u, es::simd<float, 64>(v.template select<64, 1>(0)), al);
                    es::slm_block_store<float, 64>(out + uint32_t(i) * 512u + 256u, es::simd<float, 64>(v.template select<64, 1>(64)), al);
                }
            }
            es::barrier();
            if (!live) return;
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                Acc other;
                other.template select<64, 1>(0) = es::slm_block_load<float, 64>(in + uint32_t(i) * 512u, al);
                other.template select<64, 1>(64) = es::slm_block_load<float, 64>(in + uint32_t(i) * 512u + 256u, al);
                const Acc v = ln ? i8fast::swiglu<128>(other, acc[2 + i]) : i8fast::swiglu<128>(acc[i], other);
                i8fast::store_rows(p.y, p.N, M, m0 + (keep + i) * 8, n, v);
            }
        } else if (live) {
            #pragma unroll
            for (int i = 0; i < MT; ++i) i8fast::store_rows(p.y, p.N, M, m0 + i * 8, n, acc[i]);
        }
    }
};

// ---------------------------------------------------------------------------------------------------------------------
// Launchers, for in-order queues. False: nothing was submitted.
// ---------------------------------------------------------------------------------------------------------------------
inline bool mats_ok(const Mats& m, int K, int M, bool gate_up) noexcept {
    if ((m.type != GGML_Q5_K && m.type != GGML_Q6_K) || m.count < 1 || m.count > 4 || K < 256 || K % 256 || K > kMaxK ||
        M < 1 || M > kMaxRows) return false;
    if (gate_up && (m.count != 2 || m.n[0] != m.n[1])) return false;
    size_t total_n = 0;
    for (int i = 0; i < m.count; ++i) {
        if (!m.w[i] || (uintptr_t(m.w[i]) & 63u) || m.n[i] < 16 || m.n[i] % 16) return false;
        total_n += size_t(m.n[i]);
    }
    if (total_n > size_t(std::numeric_limits<int>::max())) return false;
    for (int i = m.count; i < 4; ++i)
        if (m.n[i]) return false;
    for (int i = 0; i < (gate_up ? 1 : m.count); ++i)
        if (!m.y[i] || (uintptr_t(m.y[i]) & 63u)) return false;
    return true;
}
template <class F>
inline void with_format(uint32_t type, F&& f) {
    if (type == GGML_Q5_K) f(Q5{});
    else f(Q6{});
}

#ifndef B70_MUSE_KQ_DF2_ONLY
template <class Kr>
inline void submit_exact(sycl::queue& q, const Args& a, int width) {
    prof_emit(q.parallel_for(sycl::nd_range<1>(size_t(width / 16) * Kr::kLocal, Kr::kLocal), Kr{{}, a}));
}
// Lanes per thread. A row has the same bits with each; the narrow matrices need the threads.
inline constexpr int exact_lanes(int width, int MR) noexcept { return MR > 8 ? 2 : width >= 16384 && MR <= 4 ? 8 : 4; }

// B70_MUSE_SIMTXMX_FAST (default 1): the configurations below, which won every shape they are for on cold DRAM
// (test_muse_2r_simtxmx_gpu.cpp). 0: exact_lanes() with neither PastL2 nor X2D. The bits are the same.
inline bool simtxmx_fast() {
    static const bool on = [] {
        const char* const v = std::getenv("B70_MUSE_SIMTXMX_FAST");
        return !v || std::strcmp(v, "0") != 0;
    }();
    return on;
}
// B70_MUSE_SIMTXMX_WM (default 1): SimtXmxAheadKernel where ahead_lanes() has it, and up to 16 rows per launch. 0: SimtXmxKernel as in
// Wave-2S. B70_MUSE_KQ_SIMTXMX_V2 (default 1) enables the Wave-2AB 16-row kernels; 0 rolls back to Wave-2W. The bits are the same.
// B70_MUSE_SIMTXMX_FAST=0 turns all of them off.
enum ExactTune : int { kExact2Q = 0, kExact2S = 1, kExact2W = 2, kExact2AB = 3 };
inline ExactTune simtxmx_tune() {
    static const bool ahead = [] {
        const char* const v = std::getenv("B70_MUSE_SIMTXMX_WM");
        return !v || std::strcmp(v, "0") != 0;
    }();
    static const bool v2 = [] {
        const char* const v = std::getenv("B70_MUSE_KQ_SIMTXMX_V2");
        return !v || std::strcmp(v, "0") != 0;
    }();
    return !simtxmx_fast() ? kExact2Q : !ahead ? kExact2S : v2 ? kExact2AB : kExact2W;
}
// Lanes per thread of SimtXmxAheadKernel, the best on cold DRAM. 0: SimtXmxKernel is as fast or faster.
inline constexpr int ahead_lanes(uint32_t type, bool wide, int MR) noexcept {
    if (MR < 5) return 0;
    if (MR > 8) return 1;
    if (type == GGML_Q5_K) return wide ? 2 : 4;
    return wide && MR >= 7 ? 2 : 0;
}
struct ExactPick {
    int R;
    bool past_l2, x2d;
};
// PastL2 is for Q5_K only: past L2, Q6_K takes about twice the time at up to 8 rows.
inline constexpr ExactPick exact_pick(uint32_t type, int width, int MR) noexcept {
    const bool wide = width >= 16384;
    const ExactPick before{exact_lanes(width, MR), false, false};
    if (MR > 8) return {1, false, true};
    if (type == GGML_Q5_K) {
        if (MR <= 4) return wide && MR <= 2 ? before : ExactPick{4, true, false};
        return wide && MR >= 6 ? ExactPick{2, false, true} : before;
    }
    if (wide) return before;
    return MR == 8 ? ExactPick{4, false, true} : before;
}
// a.M == MR rows. force_lanes: that many lanes in the configuration before Wave-2R.
template <class Q, int MR>
inline void submit_exact_rows(sycl::queue& q, const Args& a, int width, int force_lanes, ExactTune tune) {
    if constexpr (MR == 16) {
        if (tune == kExact2AB && !force_lanes) {
            if constexpr (Q::TYPE == GGML_Q5_K) {
                if (width >= 16384) return submit_exact<SimtXmxAheadKernel<Q, MR, 1, 1>>(q, a, width);
            } else {
                return submit_exact<SimtXmxAheadKernel<Q, MR, 1, 2>>(q, a, width);
            }
        }
    }
    if ((tune == kExact2W || tune == kExact2AB) && !force_lanes) {
        constexpr int RW = ahead_lanes(Q::TYPE, true, MR), RN = ahead_lanes(Q::TYPE, false, MR);
        if constexpr (RW > 0)
            if (width >= 16384) return submit_exact<SimtXmxAheadKernel<Q, MR, RW>>(q, a, width);
        if constexpr (RN > 0)
            if (width < 16384) return submit_exact<SimtXmxAheadKernel<Q, MR, RN>>(q, a, width);
    }
    const ExactPick p = tune != kExact2Q && !force_lanes ? exact_pick(Q::TYPE, width, MR)
                                                         : ExactPick{force_lanes ? force_lanes : exact_lanes(width, MR), false, false};
    if constexpr (MR > 8) {
        if (p.x2d) return submit_exact<SimtXmxKernel<Q, MR, 1, false, true>>(q, a, width);
    } else if constexpr (MR > 4) {
        if constexpr (Q::TYPE == GGML_Q5_K && MR >= 6)
            if (p.x2d) return submit_exact<SimtXmxKernel<Q, MR, 2, false, true>>(q, a, width);
        if constexpr (Q::TYPE == GGML_Q6_K && MR == 8)
            if (p.x2d) return submit_exact<SimtXmxKernel<Q, MR, 4, false, true>>(q, a, width);
    } else {
        if constexpr (Q::TYPE == GGML_Q5_K)
            if (p.past_l2) return submit_exact<SimtXmxKernel<Q, MR, 4, true, false>>(q, a, width);
        if (p.R == 8) return submit_exact<SimtXmxKernel<Q, MR, 8>>(q, a, width);
    }
    if constexpr (MR <= 8)
        if (p.R >= 4) return submit_exact<SimtXmxKernel<Q, MR, 4>>(q, a, width);
    submit_exact<SimtXmxKernel<Q, MR, 2>>(q, a, width);
}

// rows: 1 .. 8 or 16, and with kExact2W 9 .. 15 too.
template <class Q>
inline void exact_rows(sycl::queue& q, const Args& a, int width, int rows, int force_lanes, ExactTune tune) {
    const auto go = [&]<int MR>() {
        if (rows != MR) return false;
        if constexpr (MR > 8 && MR < 16) {
            static_assert(ahead_lanes(Q::TYPE, true, MR) == 1 && ahead_lanes(Q::TYPE, false, MR) == 1);
            if ((tune != kExact2W && tune != kExact2AB) || force_lanes) throw std::logic_error("Muse KQ: exact_rows");
            submit_exact<SimtXmxAheadKernel<Q, MR, 1>>(q, a, width);
        } else {
            submit_exact_rows<Q, MR>(q, a, width, force_lanes, tune);
        }
        return true;
    };
    if (![&]<int... I>(std::integer_sequence<int, I...>) { return (go.template operator()<I + 1>() || ...); }(std::make_integer_sequence<int, kExactRows>{}))
        throw std::logic_error("Muse KQ: exact_rows");
}
// Any number of rows, in launches of 16 and then of the rest. Before Wave-2W: of at most 8. mats and x as in try_exact(), which has checked them.
inline void exact_chunks(sycl::queue& q, const Mats& mats, const float* x, int K, int M, int force_lanes, ExactTune tune) {
    const int most = (tune == kExact2W || tune == kExact2AB) && !force_lanes ? kExactRows : 8;
    for (int m0 = 0; m0 < M;) {
        const int rows = M - m0 >= 16 ? 16 : std::min(most, M - m0);
        Mats part = mats;
        for (int i = 0; i < part.count; ++i) part.y[i] += size_t(m0) * part.n[i];
        Args a = args(part, K, rows);
        a.X = x + size_t(m0) * K;
        with_format(mats.type, [&](auto fmt) { exact_rows<decltype(fmt)>(q, a, mats.width(), rows, force_lanes, tune); });
        m0 += rows;
    }
}
#endif   // B70_MUSE_KQ_DF2_ONLY

#ifndef B70_MUSE_KQ_NO_EXACT
// P and sx of x in xmx_scratch_pool(), from the launch before if options.tag says that they are there. ready() splits x if not, and is
// for the caller that is about to launch.
struct ExactPlanes {
    sycl::ext::oneapi::bfloat16* P = nullptr;
    float* sx = nullptr;   // null if neither this launch nor a later one under the tag needs it
    const float* x;
    int K, M, Mpad;
    bool need_sx;
    exact_team::ExactPTag* tag;
    ExactPlanes(sycl::queue& q, const float* x_, int K_, int M_, int Mpad_, bool need_sx_, const exact_team::ExactOptions& o)
        : x(x_), K(K_), M(M_), Mpad(Mpad_), need_sx(need_sx_), tag(o.tag) {
        const bool with_sx = need_sx || (tag && o.need_sx);
        if (tag && !tag->same_x(x, M, Mpad, K)) tag->clear();   // the scratch may move now
        xmx_scratch_pool().acquire(q, size_t(2) * Mpad * K, with_sx ? size_t(Mpad) * (K / 32) : 0, P, sx);
        if (!with_sx) sx = nullptr;
    }
    void ready(sycl::queue& q) const {
        if (tag && tag->holds(P, sx, x, M, Mpad, K, need_sx)) return;
        if (tag) tag->clear();
        launch_xmx_split_x<2>(q, x, P, sx, M, Mpad, K);
        if (tag) tag->set(P, sx, x, M, Mpad, K);
    }
};
inline exact_team::ExactTeamArgs team_args(const Mats& m, const ExactPlanes& p) noexcept {
    return {.w0 = m.w[0], .w1 = m.w[1], .w2 = m.w[2], .w3 = m.w[3], .y0 = m.y[0], .y1 = m.y[1], .y2 = m.y[2], .y3 = m.y[3],
            .n0 = m.n[0], .n1 = m.n[1], .n2 = m.n[2], .n3 = m.n[3], .K = p.K, .M = p.M, .P = p.P, .sx = p.sx, .Mpad = p.Mpad};
}

// The tiles (MT, NSG) of launch_gemm_xmx_dpas<Q8_0_P or Q5_K> that launch_gemm picks for a prompt chunk of 8 rows and more. {0, 0}: it
// takes another kernel, whose bits or scratch are not those of P.
struct GemmTiles { int mt, nsg; };
inline constexpr GemmTiles gemm_tiles(uint32_t type, int N, int K, int M) noexcept {
    if ((type != GGML_Q8_0_P && type != GGML_Q5_K) || M < 8 || N < 16 || K <= 512 || K % 256 || (N <= 256 && K <= 2048) ||
        exact_team::gemm_ksplit_shape(type, N, K, M)) return {0, 0};
    const int mt = M >= 32 ? 4 : M >= 16 ? 2 : 1;
    if (N <= 512) return M <= 32 ? GemmTiles{mt, 2} : GemmTiles{N >= 128 ? 2 : 1, 4};
    return {mt, M > 32 || N >= 16384 ? 8 : N >= 4096 ? 4 : 2};
}
static_assert(gemm_tiles(GGML_Q5_K, 256, 6656, 256).mt == 2 && gemm_tiles(GGML_Q5_K, 256, 6656, 32).mt == 4 &&
              gemm_tiles(GGML_Q8_0_P, 4096, 6656, 256).nsg == 8 && gemm_tiles(GGML_Q8_0_P, 256, 4096, 64).mt == 0 &&
              gemm_tiles(GGML_Q8_0_P, 2048, 6656, 32).mt == 0 && gemm_tiles(GGML_Q8_0_P, 2048, 6656, 33).mt == 4);

// What launch_gemm runs on a prompt chunk of raw Q5_K rows or of Q8_0_P, on the P of options.tag. For the callers with long_rows: not in
// a VerifyScope or DrafterScope, and with B70_XMX_PREFILL. False: nothing was submitted, and launch_gemm has to do it.
[[nodiscard]] inline bool try_gemm_on_planes(sycl::queue& q, uint32_t type, const uint8_t* w, const float* x, float* y, int N, int K, int M,
                                             const exact_team::ExactOptions& options) {
    const GemmTiles t = gemm_tiles(type, N, K, M);
    if (!options.tag || !t.mt || !q.is_in_order() || verify_mode_on() || drafter_mode_on()) return false;
    const bool q5 = type == GGML_Q5_K;
    ExactPlanes(q, x, K, M, exact_team::pad_rows(M, t.mt), q5, options).ready(q);
    const GemvPlan plan = kernel_plan::gemv_runtime_plan();   // its xmx_pool is xmx_scratch_pool(), where ExactPlanes put P
    const auto go = [&]<int MT, int NSG>() {   // xmx_scratch_pool().acquire() is non-shrinking and preserves P/sx when capacity suffices
        if (q5) launch_gemm_xmx_dpas<GGML_Q5_K, MT, NSG>(q, w, x, y, N, K, M, nullptr, false, /*reuse_p=*/true, plan);
        else launch_gemm_xmx_dpas<GGML_Q8_0_P, MT, NSG>(q, w, x, y, N, K, M, nullptr, false, /*reuse_p=*/true, plan);
    };
    const auto rows = [&]<int NSG>() {
        if (t.mt == 4) go.template operator()<4, NSG>();
        else if (t.mt == 2) go.template operator()<2, NSG>();
        else go.template operator()<1, NSG>();
    };
    if (t.nsg == 8) rows.template operator()<8>();
    else if (t.nsg == 4) rows.template operator()<4>();
    else rows.template operator()<2>();
    return true;
}

// y = x . W^T with the bits of launch_gemm on the raw rows. long_rows: launch_gemm would take its XMX kernels, that is from 8
// rows on outside a VerifyScope and with B70_XMX_PREFILL. options are for those rows only, and change no bit.
[[nodiscard]] inline bool try_exact(sycl::queue& q, const Mats& mats, const float* x, int K, int M, bool long_rows, int force_lanes = 0,
                                    const exact_team::ExactOptions& options = {}) {
    if (!q.is_in_order() || !x || (uintptr_t(x) & 63u) || !mats_ok(mats, K, M, false)) return false;
    const int width = mats.width();
    if (long_rows && M >= 8) {
        const int MT = M > 16 ? 4 : 2, Mpad = exact_team::pad_rows(M, MT);
        const ExactPlanes planes(q, x, K, M, Mpad, mats.type == GGML_Q5_K, options);
        planes.ready(q);
        // ExactPrefillKernel wins below 32 rows, and through 64 rows on wide gate_up (Shape B covers 256 rows/WG).
        if (options.team && M >= (width > 16384 ? 65 : 32)) {
            const auto emit = [](const sycl::event& e) { prof_emit(e); };   // every band has its own
            if (exact_team::try_launch_kq(q, int(mats.type), team_args(mats, planes), 0, +emit)) return true;
        }
        const Args a = args(mats, K, M);
        with_format(mats.type, [&](auto fmt) {
            const auto go = [&]<int T>() {
                using Kr = ExactPrefillKernel<decltype(fmt), T>;
                const size_t threads = (size_t(Mpad / (T * 8)) + Kr::kLocal - 1) / Kr::kLocal * Kr::kLocal;
                prof_emit(q.parallel_for(sycl::nd_range<2>({size_t(width / 16), threads}, {1, size_t(Kr::kLocal)}), Kr{a, planes.P, planes.sx, Mpad}));
            };
            if (MT == 4) go.template operator()<4>();
            else go.template operator()<2>();
        });
        return true;
    }
    exact_chunks(q, mats, x, K, M, force_lanes, simtxmx_tune());
    return true;
}
#endif   // B70_MUSE_KQ_NO_EXACT

#ifndef B70_MUSE_KQ_NO_INT8_LAUNCH
inline void launch_quant(sycl::queue& q, const float* X, void* scratch, int M, int K) {
    const auto go = [&]<int BL>() {
        const size_t wg = size_t(K / 256 / BL);
        prof_emit(q.parallel_for(sycl::nd_range<2>({size_t(M), wg}, {1, wg}), QuantKernel<BL>{{}, X, to_scratch(scratch, M, K), M}));
    };
    if (K % 512) go.template operator()<1>();
    else go.template operator()<2>();
}
#ifndef B70_MUSE_KQ_DF2_ONLY
inline void launch_quant_p32(sycl::queue& q, const float* X, void* scratch, int M, int K) {
    const auto go = [&]<int BL>() {
        const size_t wg = size_t(K / 256 / BL);
        prof_emit(q.parallel_for(sycl::nd_range<2>({size_t(M), wg}, {1, wg}), QuantKernel<BL, ToScratch32>{{}, X, to_scratch_p32(scratch, M, K), M}));
    };
    if (K % 512) go.template operator()<1>();
    else go.template operator()<2>();
}
#endif
template <class Kr>
inline void submit(sycl::queue& q, const Args& a, int width) {
    const size_t gm = size_t(a.M + Kr::ROWS - 1) / Kr::ROWS;
    prof_emit(q.parallel_for(sycl::nd_range<2>({gm, size_t(width / Kr::COLS) * Kr::kLocal}, {1, size_t(Kr::kLocal)}), Kr{{}, a}));
}

inline bool int8_shape_ok(int M, int K) noexcept { return M >= 2 && M <= kMaxRows && K >= 256 && K % 256 == 0 && K <= kMaxK; }

// Weights of Q5_K past L2 (kPastL2), up to 16 rows. The first launch that fills L2 after others have written pays for the write-backs, about
// 3.5 us per MiB: a cached gate / up does, and one past L2 leaves them to `down`. So a sum over a whole layer decides, not the launch alone
// (test_muse_2j_down_qkv_sweep_gpu.cpp, stages layer, chain and dirty; M = 16, cold DRAM). B70_MUSE_KQ_STREAM_L2_x = 1 (default) | 0:
//   HEAD    the head, with and without its pick
//   GU      gate / up that leaves its rows to `down`
//   DOWN    `down` on those rows, with three threads that split K instead of four: 26 tiles each. 166.5 -> 161.0 us. Another WK adds up in
//           another order: relL2 1e-7, not the same bits. Three without the hint take 180 us
//   SPLIT   Q, K, V, the attention gate and `wo`: gate 38.2 -> 36.5 us, Q, K, V 42.4 -> 40.5 us, `wo` 38.3 -> 37.2 us
// B70_MUSE_KQ_STREAM_L2 = 0 turns every one off, whatever they say. Q6_K, whose tiles are only 32-byte aligned, takes 2.4 to 2.8 times as
// long past L2, and the 2D loads of Q8_0_P 3.5 to 4.4 times.
inline constexpr bool past_l2(uint32_t type, int M, bool wish) noexcept { return wish && type == GGML_Q5_K && M <= 16; }
// The same up to 32 rows, for the MT = 4 kernels of B70_MUSE_KQ_GU32_P32 and B70_MUSE_KQ_M32_SPLIT, whose threads hold all rows. The
// callers of past_l2() take one for 16 rows.
inline constexpr bool past_l2_m32(uint32_t type, int M, bool wish) noexcept {
    return wish && type == GGML_Q5_K && M <= kSplitRows;
}
struct StreamL2 {
    bool head, gate_up, down, split;
};
inline constexpr StreamL2 kStreamL2{true, true, true, true};
inline StreamL2 parse_stream_l2() {
    if (!env_flag("B70_MUSE_KQ_STREAM_L2", true)) return {};
    return {env_flag("B70_MUSE_KQ_STREAM_L2_HEAD", kStreamL2.head), env_flag("B70_MUSE_KQ_STREAM_L2_GU", kStreamL2.gate_up),
            env_flag("B70_MUSE_KQ_STREAM_L2_DOWN", kStreamL2.down), env_flag("B70_MUSE_KQ_STREAM_L2_SPLIT", kStreamL2.split)};
}
inline const StreamL2& stream_l2_env() {
    static const StreamL2 on = parse_stream_l2();
    return on;
}
// Wave-2N, B70_MUSE_KQ_GU32_P32 = 1 (default) | 0, for 17 .. 32 rows on one fold of the weights (MT = 4): gate / up on scales per 256 K also
// leaves rounded rows for `down`, and kGu32Ks threads split its K, kDown32Ks that of `down`. 0: FP32 rows between the two on scales per 256 K,
// one thread for gate / up on scales per 32 K, and four (Q5_K) or three (Q6_K) for `down`. Two halves of 16 rows (WM = 2) in one work-group
// were 10 to 30% slower: they load and fold every tile twice. Another WK adds up in another order, so the bits differ.
//   Card-0 cold-DRAM sweep (test_muse_2n_m32_gu_p32_gpu.cpp, M = 32, E = 6656, FF = 19968, rounds = 5):
//     Q5_K gate_up p256: base WK4 WM2 FP32 447.8 us -> MT4 WK1 kPastL2 P32_OUT 378.1 us (483.3 GB/s, 1.184x; WK2/4 502/457 us)
//     Q6_K gate_up p256: base WK4 WM2 FP32 485.3 us -> MT4 WK1 L1C=0  P32_OUT 440.9 us (494.6 GB/s, 1.101x; WK2/4 568/528 us)
//     Q5_K gate_up p32:  base MT4 WK1 L0   554.0 us -> MT4 WK1 kPastL2 P32_OUT 450.9 us (405.3 GB/s, 1.229x)
//     Q5_K down p32:     MT4 WK4 L0        221.3 us -> MT4 WK4 kPastL2         203.1 us (449.8 GB/s, 1.090x; WK6 237/255 us)
//     Q6_K down p32:     MT4 WK3 L0        263.2 us -> MT4 WK4 L1C=0           256.8 us (424.5 GB/s, 1.025x; WK6 319 us)
inline constexpr int kGu32Ks = 1, kDown32Ks = 4;
inline bool gu32_p32_env() {
    static const bool on = env_flag("B70_MUSE_KQ_GU32_P32", true);
    return on;
}

// Wave-2X, B70_MUSE_KQ_M32_SPLIT = 1 (default) | 0, for 17 .. 32 rows with a scale per 256 K on Q, K, V, the attention gate, `wo`, `down` and the
// head with and without its pick here (and wide_norm WK >= 2 shapes in muse::q8p): one thread per tile of 16 columns and part of K holds all rows (MT = 4, WM = 1), loads and
// folds its weights once, and streams Q5_K past L2 where B70_MUSE_KQ_STREAM_L2_x says so. 0: two halves of 16 rows (WM = 2) that load and fold every
// tile twice, as in Wave-2W. The bits differ on Q5_K / Q6_K (see SplitKernel) and where WK does; no exact kernel looks at this.
inline bool m32_split_env() {
    static const bool on = env_flag("B70_MUSE_KQ_M32_SPLIT", true);
    return on;
}
// Whether a launch of M rows takes those kernels.
inline bool m32_split(int M) { return M > 16 && M <= kSplitRows && m32_split_env(); }
// Wave-2Y, B70_MUSE_KQ_M32_KS7 = 1 (default) | 0, with m32_split() only: Q, K, V (4608 columns) or the attention gate (4096) in a launch of
// their own. Three or four threads per 16 columns leave half of the card's 2048 threads idle and one of them 7 to 9 of the 26 tiles of 256 K.
// Seven fill the card once and have at most 4 tiles each. Q8_0_P does not gain from more threads: there it is two halves of 16 rows with
// three each, 1.07x. Cold DRAM, M = 24 / 32 (test_muse_2x_m32_split_gpu.cpp): Q6_K gate 1.20 / 1.22x, Q, K, V 1.12 / 1.14x, Q5_K 1.20 / 1.22x and
// 1.13 / 1.15x. All four in one launch (8704 columns) would need two waves of threads, and the 16 tiles of `wo` divide by four.
inline constexpr int kM32NormKs = 7, kM32Q8Ks = 3;
inline bool m32_ks7_env() {
    static const bool on = env_flag("B70_MUSE_KQ_M32_KS7", true);
    return on;
}
inline bool m32_few_columns(int width, int K, int M) {
    return m32_split(M) && K / 256 == 26 && (width == 4096 || width == 4608) && m32_ks7_env();
}

// Threads that split the K of 16 columns, up to 16 rows and with m32_split(). Four keep Q5_K busy. Q6_K waits for the memory more, and takes three where
// four would not share the 256-K tiles evenly: `down` (78 tiles) and Q, K, V, gate (26), but not `wo` (16).
template <class Q> inline constexpr int kUnevenKs = Q::TYPE == GGML_Q6_K ? 3 : 4;
template <class Q>
inline constexpr int split_ks(int K) noexcept { return K / 256 % 4 ? kUnevenKs<Q> : 4; }

// The same on rows with a scale per 32 K. MT = 2: up to 16 rows, 4: up to 32. Measured on the card with weights from the DRAM
// (test_muse_2g_m32_p32_gpu.cpp, sweep), three runs within 1%: four, but three where they are listed. norm: the matrices on the norm
// (K = 6656), wide ones with the attention gate among them.
//             norm, 4096   norm, 8192   wo (K = 4096)   down (K = 19968)
//   Q5_K          4 / 4        3 / 4        4 / 4            4 / 4         up to 16 / 32 rows. `down` past L2: 3
//   Q6_K          4 / 4        3 / 3        3 / 4            3 / 3
// `down` above 16 rows only with B70_MUSE_KQ_GU32_P32 = 0, else kDown32Ks.
inline constexpr bool wide_norm(int width, int K) noexcept { return K > 4096 && K <= 8192 && width > 6144; }
template <class Q, int MT>
inline constexpr bool three_ks(int width, int K) noexcept {
    if (Q::TYPE == GGML_Q5_K) return MT == 2 && wide_norm(width, K);
    return K > 8192 || wide_norm(width, K) || (MT == 2 && K <= 4096);
}
#ifndef B70_MUSE_KQ_DF2_ONLY
template <class Q>
inline void project_p32(sycl::queue& q, const Args& a, int width) {
    const auto go = [&]<int MT>() {
        if (width >= 65536) return submit<SplitKernel<Q, 1, 1, 1, false, 0, true, false, MT>>(q, a, width);   // the head
        if constexpr (Q::TYPE == GGML_Q5_K && MT == 2)
            if (a.K > 8192 && past_l2(Q::TYPE, a.M, stream_l2_env().down)) return submit<SplitKernel<Q, 3, 1, 1, false, kPastL2, true>>(q, a, width);
        if constexpr (MT == 4)
            if (a.K > 8192 && gu32_p32_env()) {
                if constexpr (Q::TYPE == GGML_Q5_K)
                    if (past_l2_m32(Q::TYPE, a.M, stream_l2_env().down)) return submit<SplitKernel<Q, kDown32Ks, 1, 1, false, kPastL2, true, false, 4>>(q, a, width);
                return submit<SplitKernel<Q, kDown32Ks, 1, 1, false, 0, true, false, 4>>(q, a, width);
            }
        if constexpr (Q::TYPE == GGML_Q6_K || MT == 2)
            if (three_ks<Q, MT>(width, a.K)) return submit<SplitKernel<Q, 3, 1, 1, false, 0, true, false, MT>>(q, a, width);
        submit<SplitKernel<Q, 4, 1, 1, false, 0, true, false, MT>>(q, a, width);
    };
    if (a.M <= 16) go.template operator()<2>();
    else go.template operator()<4>();
}

// Neighbouring 16-column threads per work-group on the head (202048 columns, one matrix, up to 32 rows with a scale per 256 K):
// B70_MUSE_KQ_HEAD_WN = 0 (default: kHeadWn) | 1 | 2 | 4, anything else counts as 0. No SLM and no barrier, so the bits do not depend on it.
// Cold DRAM sweep (test_muse_2h_mixed_qkv_hybrid_kv_gpu.cpp, sweep_head): M=16 WN=1 1842.8 us -> WN=4 1836.3 us (1.004x); M=8 1821.4 -> 1813.5 us (1.004x).
inline constexpr int kHeadWn = 4;
inline constexpr int parse_head_wn(const char* v) noexcept {
    return v && (v[0] == '1' || v[0] == '2' || v[0] == '4') && !v[1] ? v[0] - '0' : 0;
}
// 1: every other shape, and one that WN tiles do not divide.
inline constexpr int head_wn(int wish, int count, bool gate_up, int width, int M) noexcept {
    const int wn = wish ? wish : kHeadWn;
    return (wn == 2 || wn == 4) && count == 1 && !gate_up && width >= 65536 && M >= 2 && M <= kSplitRows && width % (16 * wn) == 0 ? wn : 1;
}
inline int head_wn_env() {
    static const int wish = parse_head_wn(std::getenv("B70_MUSE_KQ_HEAD_WN"));
    return wish;
}
template <class Q, int WN>
inline void submit_head(sycl::queue& q, const Args& a, int width) {
    if (m32_split(a.M)) {
        if constexpr (Q::TYPE == GGML_Q5_K && WN == kHeadWn)
            if (past_l2_m32(Q::TYPE, a.M, stream_l2_env().head)) return submit<SplitKernel<Q, 1, 1, WN, false, kPastL2, false, false, 4>>(q, a, width);
        return submit<SplitKernel<Q, 1, 1, WN, false, 0, false, false, 4>>(q, a, width);
    }
    if constexpr (Q::TYPE == GGML_Q5_K && WN == kHeadWn)
        if (past_l2(Q::TYPE, a.M, stream_l2_env().head)) return submit<SplitKernel<Q, 1, 1, WN, false, kPastL2>>(q, a, width);
    if (a.M <= 16) submit<SplitKernel<Q, 1, 1, WN, false>>(q, a, width);
    else submit<SplitKernel<Q, 1, 2, WN, false>>(q, a, width);
}

// Whether try_int8() takes this call on an in-order queue. x is not looked at with `same`. p32_in: the rounded rows are, or shall
// be, those of p32_scratch_bytes.
inline bool int8_ok(const Mats& mats, const float* x, const void* scratch, size_t cap, int K, int M, bool gate_up, bool same,
                    bool p32_in = false) noexcept {
    if (!(p32_in ? p32_shape_ok(M, K) : int8_shape_ok(M, K))) return false;
    const size_t need = p32_in ? p32_scratch_bytes(M, K) : scratch_bytes(M, K);
    if (cap < need || !mats_ok(mats, K, M, gate_up)) return false;
    const Span room{scratch, need};
    if (same ? !spans_ok({room}, 0) : !spans_ok({room, {x, row_floats(M, K)}}, 1)) return false;
    for (int i = 0; i < (gate_up ? 1 : mats.count); ++i)
        if (!spans_ok({{mats.y[i], row_floats(M, mats.n[i])}, room}, 2)) return false;
    for (int i = 0; i < mats.count; ++i)
        if (!spans_ok({room, {mats.w[i], weight_bytes(mats.type, mats.n[i], K)}}, 2)) return false;
    if (M > kSplitRows)   // two columns tiles per work-group
        for (int i = 0; i < mats.count; ++i)
            if (mats.n[i] % 32) return false;
    return true;
}

// Whether try_int8() takes a gate / up that leaves SiLU(gate) * up at y[0] as rows of p32_scratch_bytes(M, N), in p32_cap bytes.
// The room is checked as if FP32 rows came there, which take more. From scales per 256 K (no p32_in) beyond 16 rows only with
// allow_m32.
inline bool gate_up_p32_ok(const Mats& mats, const float* x, const void* scratch, size_t cap, int K, int M, bool same, size_t p32_cap,
                           bool p32_in = false, bool allow_m32 = gu32_p32_env()) noexcept {
    if ((!p32_in && M > 16 && !allow_m32) || !int8_ok(mats, x, scratch, cap, K, M, true, same, p32_in)) return false;
    const int N = mats.n[0];
    const size_t need = p32_scratch_bytes(M, N), bytes = weight_bytes(mats.type, N, K);
    return need && need <= row_floats(M, N) && p32_cap >= need &&
           spans_ok({{mats.y[0], row_floats(M, N)}, {mats.w[0], bytes}, {mats.w[1], bytes}}, 1) &&
           spans_ok({{scratch, p32_in ? p32_scratch_bytes(M, K) : scratch_bytes(M, K)}, {mats.w[0], bytes}, {mats.w[1], bytes}}, 1) &&
           (same || spans_ok({{mats.y[0], row_floats(M, N)}, {x, row_floats(M, K)}}, 1));
}
// Whether try_int8_p32() takes this call on an in-order queue (single matrix).
inline bool int8_p32_ok(const Mats& mats, const void* rows, size_t cap, int K, int M) noexcept {
    const size_t need = p32_scratch_bytes(M, K);
    if (!need || cap < need || mats.count != 1 || !mats_ok(mats, K, M, false)) return false;
    return spans_ok({{mats.y[0], row_floats(M, mats.n[0])}, {rows, need}, {mats.w[0], weight_bytes(mats.type, mats.n[0], K)}}, 2);
}

// y[i] = x . W[i]^T, or y[0] = SiLU(x . W[0]^T) * (x . W[1]^T) for gate_up. x and every output must not overlap the scratch,
// which holds scratch_bytes(M, K), or p32_scratch_bytes(M, K) with p32_in. same: it still holds the rounded rows of this x, in that
// layout, and x is not read. p32_cap: see gate_up_p32_ok().
[[nodiscard]] inline bool try_int8(sycl::queue& q, const Mats& mats, const float* x, void* scratch, size_t cap, int K, int M,
                                   bool gate_up, bool same, size_t p32_cap = 0, bool p32_in = false) {
    if (!q.is_in_order()) return false;
    if (p32_cap ? !(gate_up && gate_up_p32_ok(mats, x, scratch, cap, K, M, same, p32_cap, p32_in))
                : !int8_ok(mats, x, scratch, cap, K, M, gate_up, same, p32_in)) return false;
    if (!same) {
        if (p32_in) launch_quant_p32(q, x, scratch, M, K);
        else launch_quant(q, x, scratch, M, K);
    }
    Args a = args(mats, K, M);
    a.x = static_cast<const int8_t*>(scratch);
    a.scale = reinterpret_cast<const float*>(a.x + size_t(M) * K);
    a.pad = pad32(M);
    const int width = gate_up ? mats.n[0] : mats.width();
    with_format(mats.type, [&](auto fmt) {
        using Q = decltype(fmt);
        const auto gu32 = [&]<bool PIN>() {   // 17 .. 32 rows that leave as rows for `down`
            if constexpr (Q::TYPE == GGML_Q5_K)
                if (past_l2_m32(Q::TYPE, M, stream_l2_env().gate_up)) return submit<SplitKernel<Q, kGu32Ks, 1, 2, true, kPastL2, PIN, true, 4>>(q, a, width);
            submit<SplitKernel<Q, kGu32Ks, 1, 2, true, 0, PIN, true, 4>>(q, a, width);
        };
        if (p32_in) {
            if (!gate_up) return project_p32<Q>(q, a, width);
            if (p32_cap) {
                if (M > 16 && gu32_p32_env()) gu32.template operator()<true>();
                else if (M <= 16) submit<SplitKernel<Q, 1, 1, 2, true, 0, true, true, 2>>(q, a, width);
                else submit<SplitKernel<Q, 1, 1, 2, true, 0, true, true, 4>>(q, a, width);
            } else if (M <= 16) submit<SplitKernel<Q, 1, 1, 1, true, 0, true, false, 2>>(q, a, width);
            else submit<SplitKernel<Q, 1, 1, 1, true, 0, true, false, 4>>(q, a, width);
            return;
        }
        const auto split = [&]<int WK, bool GU>() {
            if (M <= 16) submit<SplitKernel<Q, WK, 1, 1, GU>>(q, a, width);
            else submit<SplitKernel<Q, WK, 2, 1, GU>>(q, a, width);
        };
        if (gate_up) {
            if (p32_cap && M > 16) gu32.template operator()<false>();   // up to 32 rows and with B70_MUSE_KQ_GU32_P32, by gate_up_p32_ok()
            else if (p32_cap) {
                if constexpr (Q::TYPE == GGML_Q5_K)
                    if (past_l2(Q::TYPE, M, stream_l2_env().gate_up)) return submit<SplitKernel<Q, 1, 1, 2, true, kPastL2, false, true>>(q, a, width);
                submit<SplitKernel<Q, 1, 1, 2, true, 0, false, true>>(q, a, width);
            }
            else if (M <= 16) submit<SplitKernel<Q, 1, 1, 1, true>>(q, a, width);
            else if (M <= kSplitRows) submit<SplitKernel<Q, 4, 2, 1, true>>(q, a, width);
            else if (M <= 128) submit<TeamKernel<Q, 4, 2, true>>(q, a, width);
            else if (M <= 256) submit<TeamKernel<Q, 8, 2, true>>(q, a, width);
            else submit<TeamKernel<Q, 16, 2, true>>(q, a, width);
        } else {
            if (M <= kSplitRows) {
                if (width >= 65536) {
                    const int wn = head_wn(head_wn_env(), mats.count, gate_up, width, M);
                    if (wn == 4) submit_head<Q, 4>(q, a, width);
                    else if (wn == 2) submit_head<Q, 2>(q, a, width);
                    else submit_head<Q, 1>(q, a, width);
                }
                else if (m32_few_columns(width, K, M)) {
                    if constexpr (Q::TYPE == GGML_Q5_K)
                        if (past_l2_m32(Q::TYPE, M, stream_l2_env().split)) return submit<SplitKernel<Q, kM32NormKs, 1, 1, false, kPastL2, false, false, 4>>(q, a, width);
                    submit<SplitKernel<Q, kM32NormKs, 1, 1, false, 0, false, false, 4>>(q, a, width);
                }
                else if (m32_split(M)) {   // the splits of K and the hints of up to 16 rows
                    if constexpr (Q::TYPE == GGML_Q5_K)
                        if (K <= 8192 && past_l2_m32(Q::TYPE, M, stream_l2_env().split)) return submit<SplitKernel<Q, 4, 1, 1, false, kPastL2, false, false, 4>>(q, a, width);
                    if constexpr (kUnevenKs<Q> != 4)
                        if (split_ks<Q>(K) != 4) return submit<SplitKernel<Q, kUnevenKs<Q>, 1, 1, false, 0, false, false, 4>>(q, a, width);
                    submit<SplitKernel<Q, 4, 1, 1, false, 0, false, false, 4>>(q, a, width);
                }
                else if (M <= 16 && split_ks<Q>(K) != 4) submit<SplitKernel<Q, kUnevenKs<Q>, 1, 1, false>>(q, a, width);
                else {
                    if constexpr (Q::TYPE == GGML_Q5_K)
                        if (K <= 8192 && past_l2(Q::TYPE, M, stream_l2_env().split)) return submit<SplitKernel<Q, 4, 1, 1, false, kPastL2>>(q, a, width);
                    split.template operator()<4, false>();
                }
            } else if (M <= 128) submit<TeamKernel<Q, 4, 2, false>>(q, a, width);
            else if (M <= 256) submit<TeamKernel<Q, 8, 2, false>>(q, a, width);
            else submit<TeamKernel<Q, 16, 2, false>>(q, a, width);
        }
    });
    return true;
}

// The greedy picks of the rows that launch_gemma4_softcap_argmax would take from y = x . W^T, for one wide matrix and up to 32 rows with
// a scale per 256 K. y[0], the room of M rows of logits, holds partials afterwards. A pick may be kHeadUnresolved: then the same
// call to try_int8() and that launch give it. x, scratch, cap and same as in try_int8(). False: nothing was submitted.
inline constexpr int kArgmaxWn = 4;
inline bool head_argmax_ok(const Mats& m, const float* x, const void* scratch, size_t cap, int K, int M, bool same, float softcap,
                           float pre_scale, const int32_t* picks) noexcept {
    if (M < 2 || M > kSplitRows || m.count != 1 || m.n[0] < 65536 || m.n[0] % (16 * kArgmaxWn) != 0 || !picks ||
        !(softcap >= 1e-3f && softcap < 1e6f) || !(pre_scale > 0.0f && pre_scale < 1e6f) ||
        pre_scale == 1.0f ||   // gemma4_softcap_value divides there
        !int8_ok(m, x, scratch, cap, K, M, false, same) || head_part_floats(m.n[0], M) > size_t(M) * size_t(m.n[0]))
        return false;
    const Span out{picks, size_t(M) * sizeof(int32_t)};
    const Span room{scratch, scratch_bytes(M, K)};
    return spans_ok({out, {m.y[0], row_floats(M, m.n[0])}, room, {m.w[0], weight_bytes(m.type, m.n[0], K)}}, 2);
}
template <class Kr>
inline void submit_head_argmax(sycl::queue& q, const Args& a, int width, float softcap, float pre_scale) {
    const size_t gm = size_t(a.M + Kr::ROWS - 1) / Kr::ROWS;
    prof_emit(q.parallel_for(sycl::nd_range<2>({gm, size_t(width / Kr::COLS) * Kr::kLocal}, {1, size_t(Kr::kLocal)}),
                             Kr{{}, a, pre_scale, 1.0f / softcap}));
}
inline void launch_head_argmax_fold(sycl::queue& q, const float* parts, int width, int M, float softcap, int32_t* picks) {
    constexpr size_t WG = HeadArgmaxFoldKernel::WG;
    prof_emit(q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> val(WG, h), mark(WG, h);
        sycl::local_accessor<int32_t, 1> idx(WG, h);
        h.parallel_for(sycl::nd_range<1>(size_t(M) * WG, WG),
                       HeadArgmaxFoldKernel{parts, width / 16, head_part_rows(M), softcap, picks, val, mark, idx});
    }));
}
[[nodiscard]] inline bool try_head_argmax(sycl::queue& q, const Mats& mats, const float* x, void* scratch, size_t cap, int K, int M,
                                          bool same, float softcap, float pre_scale, int32_t* picks) {
    if (!q.is_in_order() || !head_argmax_ok(mats, x, scratch, cap, K, M, same, softcap, pre_scale, picks)) return false;
    if (!same) launch_quant(q, x, scratch, M, K);
    Args a = args(mats, K, M);
    a.x = static_cast<const int8_t*>(scratch);
    a.scale = reinterpret_cast<const float*>(a.x + size_t(M) * K);
    a.pad = pad32(M);
    with_format(mats.type, [&](auto fmt) {
        using Q = decltype(fmt);
        if (m32_split(M)) {   // the sums of submit_head()
            if constexpr (Q::TYPE == GGML_Q5_K)
                if (past_l2_m32(Q::TYPE, M, stream_l2_env().head))
                    return submit_head_argmax<HeadArgmaxSplitKernel<Q, 1, kArgmaxWn, kPastL2, 4>>(q, a, mats.n[0], softcap, pre_scale);
            return submit_head_argmax<HeadArgmaxSplitKernel<Q, 1, kArgmaxWn, 0, 4>>(q, a, mats.n[0], softcap, pre_scale);
        }
        if constexpr (Q::TYPE == GGML_Q5_K)
            if (past_l2(Q::TYPE, M, stream_l2_env().head))
                return submit_head_argmax<HeadArgmaxSplitKernel<Q, 1, kArgmaxWn, kPastL2>>(q, a, mats.n[0], softcap, pre_scale);
        if (M <= 16) submit_head_argmax<HeadArgmaxSplitKernel<Q, 1, kArgmaxWn>>(q, a, mats.n[0], softcap, pre_scale);
        else submit_head_argmax<HeadArgmaxSplitKernel<Q, 2, kArgmaxWn>>(q, a, mats.n[0], softcap, pre_scale);
    });
    launch_head_argmax_fold(q, a.y0, mats.n[0], M, softcap, picks);
    return true;
}

// y[i] = x . W[i]^T for the x that a gate / up with p32_cap left at `rows`.
[[nodiscard]] inline bool try_int8_p32(sycl::queue& q, const Mats& mats, const void* rows, size_t cap, int K, int M) {
    if (!q.is_in_order() || !int8_p32_ok(mats, rows, cap, K, M)) return false;
    Args a = args(mats, K, M);
    a.x = static_cast<const int8_t*>(rows);
    a.scale = reinterpret_cast<const float*>(a.x + size_t(M) * K);
    a.pad = pad32(M);
    with_format(mats.type, [&](auto fmt) {
        project_p32<decltype(fmt)>(q, a, mats.width());
    });
    return true;
}
#endif   // B70_MUSE_KQ_DF2_ONLY

// Wave-2O: exact top-16 over the contiguous front bands and an optional, arbitrarily ordered extra-band shortlist.
// The partials and the device copy of the shortlist reuse logits_buf; no device allocation is made here.
inline constexpr int kDf2HeadTopK = 16;
inline constexpr int kDf2HeadMaxOutK = 64;    // Wave-2AV: of a shadow launch, for the pool that sampled drafts choose from
inline constexpr int kDf2HeadMaxExtraBands = 512;
inline constexpr uint16_t kNoBand = 0xFFFF;   // no band has this index, a vocabulary has at most 65535 of them

struct Df2HeadTopKArgs {
    uint32_t type = 0;            // GGML_Q5_K or GGML_Q6_K
    const uint8_t* w = nullptr;   // KQ-tiled head weights (vocab x K)
    const float* x = nullptr;     // [M, K] FP32 norm output
    void* act_scratch = nullptr;  // kq::scratch_bytes(M, K)
    size_t act_cap = 0;
    float* logits_buf = nullptr;  // reused for partials + extra_bands tail (0 B extra VRAM)
    size_t logits_cap = 0;        // bytes (>= 12.12 MB)
    sampler::Cand* cand_out = nullptr;   // [M * 16]
    uint32_t* counts_out = nullptr;      // [M]
    int vocab = 0;                // 202048 (multiple of 16)
    int K = 0;                    // 6656 (multiple of 256)
    int M = 0;                    // 2..15 (M==1 falls back cleanly)
    int base_bands = 0;           // contiguous front bands [0, base_bands), multiple of 4 (0..vocab/16)
    const uint16_t* extra_bands_host = nullptr; // optional host list of unique bands >= base_bands and < vocab/16; must stay valid until q drains
    int num_extra = 0;            // 0..kDf2HeadMaxExtraBands
    // Wave-2U, permuted base: all of base_w, base_tok_ids and (with extra bands) extra_skip_host, or none. Row i of base_w is row
    // base_tok_ids[i] of w. The ids are unique and < vocab. An extra band is still a band of w and may be any of them.
    const uint8_t* base_w = nullptr;             // KQ tiles (base_bands * 16 x K), see gather_rows()
    const uint32_t* base_tok_ids = nullptr;      // device [base_bands * 16]
    const uint16_t* extra_skip_host = nullptr;   // per extra band, bit c: token band * 16 + c is in the base already. Lives as long as extra_bands_host
    int force_past_l2 = -1;       // tests, Q5_K only: 0 | 1. -1: B70_MUSE_KQ_STREAM_L2_HEAD decides
    bool permuted() const noexcept { return base_w || base_tok_ids; }
};

// The base rows of a permuted shortlist, on the host.
struct Df2BaseTokens {
    std::vector<uint32_t> ids;          // by slot
    std::vector<uint8_t> in_base;       // [vocab]
    std::vector<uint16_t> band_mask;    // [vocab / 16], bit c: token band * 16 + c is in ids
    int from_file = 0;                  // the rest are the lowest unused ids
};
// Lines of "<token id> [anything]", the most frequent first. Blank lines, comments (#), repeats and whatever is no id below vocab are
// skipped. False, with `out` untouched: not one id.
inline bool read_df2_base_tokens(std::istream& in, int vocab, int rows, Df2BaseTokens& out) {
    if (vocab < 16 || vocab % 16 || rows < 1 || rows > vocab) return false;
    Df2BaseTokens t;
    t.ids.reserve(size_t(rows));
    t.in_base.assign(size_t(vocab), 0);
    t.band_mask.assign(size_t(vocab / 16), 0);
    const auto add = [&](uint32_t id) {
        if (t.in_base[id]) return;
        t.in_base[id] = 1;
        t.band_mask[id / 16] = uint16_t(t.band_mask[id / 16] | (1u << (id % 16)));
        t.ids.push_back(id);
    };
    for (std::string line; t.ids.size() < size_t(rows) && std::getline(in, line);) {
        const char* p = line.c_str();
        while (std::isspace(static_cast<unsigned char>(*p))) ++p;
        if (*p < '0' || *p > '9') continue;
        char* end = nullptr;
        errno = 0;
        const unsigned long long id = std::strtoull(p, &end, 10);
        if (errno || (*end && !std::isspace(static_cast<unsigned char>(*end))) || id >= static_cast<unsigned long long>(vocab)) continue;
        add(uint32_t(id));
    }
    if (t.ids.empty()) return false;
    t.from_file = int(t.ids.size());
    for (uint32_t id = 0; t.ids.size() < size_t(rows); ++id) add(id);
    out = std::move(t);
    return true;
}

// Rows ids[0 .. rows) of a matrix in KQ tiles as a matrix of its own, also in tiles.
template <uint32_t WT>
struct GatherRowsKernel {
    static constexpr size_t BB = dp::block_bytes(WT), DW = BB / 4;
    const uint8_t* src;
    const uint32_t* ids;
    uint8_t* dst;
    size_t nb;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>,
                                                           sycl::ext::oneapi::experimental::sub_group_size<16>};
    }
    void operator()(sycl::nd_item<1> it) const {
        const size_t tile = it.get_global_id(0) / 16, r = it.get_global_id(0) % 16;
        const size_t id = ids[tile / nb * 16 + r], s = id % 16;
        const uint8_t* in = src + (id / 16 * nb + tile % nb) * 16 * BB;
        uint8_t* out = dst + tile * 16 * BB;
        for (size_t w = 0; w < DW; ++w) reinterpret_cast<uint32_t*>(out)[w * 16 + r] = reinterpret_cast<const uint32_t*>(in)[w * 16 + s];
        if constexpr (BB % 4 != 0) reinterpret_cast<uint16_t*>(out + DW * 64)[r] = reinterpret_cast<const uint16_t*>(in + DW * 64)[s];
    }
};
// ids: device memory, every one < N. False: nothing was submitted.
[[nodiscard]] inline bool gather_rows(sycl::queue& q, uint32_t type, const uint8_t* w, int N, int K, const uint32_t* ids, int rows, uint8_t* dst) {
    if (!q.is_in_order() || (type != GGML_Q5_K && type != GGML_Q6_K) || N < 16 || N % 16 || rows < 16 || rows % 16 ||
        K < 256 || K % 256 || K > kMaxK) return false;
    const Span spans[] = {{dst, weight_bytes(type, rows, K)}, {w, weight_bytes(type, N, K)}, {ids, size_t(rows) * sizeof(uint32_t)}};
    if (!spans_ok(spans, 1)) return false;
    const size_t nb = size_t(K / 256);
    const sycl::nd_range<1> range(size_t(rows) * nb, 16);
    if (type == GGML_Q5_K) q.parallel_for(range, GatherRowsKernel<GGML_Q5_K>{w, ids, dst, nb});
    else q.parallel_for(range, GatherRowsKernel<GGML_Q6_K>{w, ids, dst, nb});
    return true;
}

// Behind the partials in logits_buf: the extra bands, and behind them the skip masks of a permuted base.
inline constexpr size_t kDf2HeadTopKExtraBytes = size_t(kDf2HeadMaxExtraBands) * sizeof(uint16_t);
static_assert(kDf2HeadTopKExtraBytes % 64 == 0);
inline constexpr size_t df2_head_topk_tail_bytes(bool permuted) noexcept { return (permuted ? 2 : 1) * kDf2HeadTopKExtraBytes; }
inline constexpr size_t df2_head_topk_partials_bytes(int bands, int M, int out_k = kDf2HeadTopK) noexcept {
    const size_t groups = size_t(bands + 3) / 4;
    const size_t bytes = groups * size_t(M) * size_t(out_k) * sizeof(sampler::Cand);
    return (bytes + 63u) & ~size_t(63u);
}
inline constexpr size_t df2_head_topk_extra_offset(size_t logits_cap, bool permuted = false) noexcept {
    return (logits_cap - df2_head_topk_tail_bytes(permuted)) & ~size_t(63u);
}

inline bool df2_head_topk_ok(const Df2HeadTopKArgs& a) noexcept {
    if ((a.type != GGML_Q5_K && a.type != GGML_Q6_K) ||
        !a.w || !a.x || !a.act_scratch || !a.logits_buf || !a.cand_out || !a.counts_out ||
        a.vocab < 64 || a.vocab % 16 != 0 || a.vocab / 16 > 65535 ||
        a.K < 256 || a.K % 256 != 0 || a.K > kMaxK || a.M < 2 || a.M > 15 ||
        a.base_bands < 0 || a.base_bands % 4 != 0 || a.base_bands > a.vocab / 16 ||
        a.num_extra < 0 || a.num_extra > kDf2HeadMaxExtraBands || (a.num_extra > 0 && !a.extra_bands_host))
        return false;
    const bool permuted = a.permuted();
    if (permuted ? !a.base_w || !a.base_tok_ids || a.base_bands == 0 || (a.num_extra > 0 && !a.extra_skip_host) : a.extra_skip_host != nullptr)
        return false;
    const int bands = a.base_bands + a.num_extra;
    // A permuted base and the extra bands overlap (their common lanes are skipped), so together they may be more than the vocabulary.
    if (bands <= 0 || (!permuted && bands > a.vocab / 16)) return false;
    const size_t act_bytes = scratch_bytes(a.M, a.K);
    if (a.act_cap < act_bytes) return false;
    const size_t partials = df2_head_topk_partials_bytes(bands, a.M);
    if (a.logits_cap < partials + df2_head_topk_tail_bytes(permuted) || df2_head_topk_extra_offset(a.logits_cap, permuted) < partials ||
        (uintptr_t(a.w) & 63u) || (uintptr_t(a.x) & 63u) || (uintptr_t(a.act_scratch) & 63u) || (uintptr_t(a.logits_buf) & 63u))
        return false;
    const size_t base_rows = size_t(a.base_bands) * 16;
    const Span spans[] = {
        {a.act_scratch, act_bytes},
        {a.logits_buf, a.logits_cap},
        {a.x, row_floats(a.M, a.K)},
        {a.w, weight_bytes(a.type, a.vocab, a.K)},
        {a.cand_out, size_t(a.M) * kDf2HeadTopK * sizeof(sampler::Cand)},
        {a.counts_out, size_t(a.M) * sizeof(uint32_t)},
        permuted ? Span{a.base_w, weight_bytes(a.type, int(base_rows), a.K)} : Span{a.w, 0},
        permuted ? Span{a.base_tok_ids, base_rows * sizeof(uint32_t)} : Span{a.w, 0},
    };
    return spans_ok(spans, 6);
}

// Four threads each evaluate one band of 16 columns. The K loop and close_block are exactly SplitKernel<Q,1,1,4,false,L1C>.
// After one barrier each thread owns four rows. Its 64 candidates stay in registers: 12 GRFs for values, key prefixes and IDs,
// plus short-lived reduction temporaries. The accumulator and K-fold locals are out of scope before this phase.
// Perm: the first base_bands bands are those of base_w, and their columns are the tokens of base_tok_ids. The lanes of an extra band that
// the base holds too go to SLM as -inf, so no token comes twice. In SLM the high bit marks a band of base_w; four more GRFs hold the tokens.
template <class Q, int L1C, bool Perm = false>
struct Df2HeadTopKPartKernel : Props {
    static constexpr int WG = 4;
    static constexpr uint32_t SLM_VALUES = 16 * 64 * sizeof(float);
    static constexpr uint32_t SLM_BANDS = SLM_VALUES;
    static constexpr uint32_t SLM = 4160;   // 4096 B values + 16 B band IDs, rounded up to 64 B
    static_assert(SLM_VALUES == 4096 && SLM % 64 == 0 && SLM >= SLM_VALUES + 4 * sizeof(uint32_t));
    static constexpr uint32_t kNone = 0xFFFFFFFFu, kInBase = 0x80000000u;   // a band index is below 2^17

    Args a;
    const uint16_t* extra_bands;
    sampler::Cand* partials;
    int bands, base_bands;
    const uint8_t* base_w;          // these three with Perm only
    const uint32_t* base_tok_ids;
    const uint16_t* extra_skip;
    int out_k = kDf2HeadTopK;       // 16 .. 64 candidates per row of x and group, in a stride of as many

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<SLM>();
        run<false>(it);
    }
    // MayBeEmpty: an extra band may be kNoBand, a slot without a band. Its thread takes part in the barrier with -inf.
    template <bool MayBeEmpty>
    ESIMD_INLINE void run(sycl::nd_item<1> it) const SYCL_ESIMD_FUNCTION {
        constexpr auto al64 = es::properties{es::alignment<64>};
        constexpr auto al4 = es::properties{es::alignment<4>};
        const int id = int(it.get_local_id(0));
        const int band_idx = int(it.get_group(0)) * WG + id;
        const bool in_range = band_idx < bands;
        const int listed = band_idx < base_bands ? band_idx : (in_range ? int(extra_bands[band_idx - base_bands]) : 0);
        const bool valid = in_range && (!MayBeEmpty || listed != int(kNoBand));
        const int band = valid ? listed : 0;
        {
            Acc acc[2];
            acc[0] = valid ? Acc(0.0f) : Acc(-std::numeric_limits<float>::infinity());
            acc[1] = valid ? Acc(0.0f) : Acc(-std::numeric_limits<float>::infinity());
            if (valid) {
                [[maybe_unused]] const unsigned width = unsigned(a.K) - 1u, height = unsigned(a.M) - 1u;
                const es::simd<int32_t, 128> bias = kBias;
                // `band` is the row block in both: the index itself in base_w.
                const auto* const w = reinterpret_cast<const uint32_t*>(Perm && band_idx < base_bands ? base_w : a.w0);
                #pragma unroll 1
                for (int b = 0; b < a.K / 256; ++b) {
                    const es::simd<float, 16> s = es::block_load<float, 16>(a.scale + size_t(b) * a.pad, al64);
                    if constexpr (requires { Q::OWN_BLOCK; }) {   // a format with its own sum over 256 K
                        Q::template block<L1C>(acc, tile_at<Q>(w, a.K, band * 16, b), a.x, a.K, a.M, b, s);
                    } else {
                        Acc t[2];
                        t[0] = 0.0f, t[1] = 0.0f;
                        es::simd<float, 16> dsum = 0.0f;
                        Q::template tile<L1C>(tile_at<Q>(w, a.K, band * 16, b),
                            [&](int i, const es::simd<int8_t, 512>& v, es::simd<float, 16> d) SYCL_ESIMD_FUNCTION {
                                es::simd<uint32_t, 128> x = esx::lsc_load_2d<uint32_t, 8, 16, 1, false, false>(
                                    reinterpret_cast<const uint32_t*>(a.x), width, height, width, b * 64 + i * 8, 0);
                                if (i & 1) d = -d;
                                dsum += d;
                                mac(t[0], bias, v, x.template bit_cast_view<int8_t>().template select<256, 1>(0), d);
                                if (a.M > 8) mac(t[1], bias, v, x.template bit_cast_view<int8_t>().template select<256, 1>(256), d);
                            });
                        close_block<2>(acc, t, dsum, s);
                    }
                }
            }
            if constexpr (Perm) {
                const uint32_t skip = valid && band_idx >= base_bands ? uint32_t(extra_skip[band_idx - base_bands]) : 0u;
                if (skip) {
                    const es::simd_mask<16> in_base = es::unpack_mask<16>(skip);
                    #pragma unroll
                    for (int half = 0; half < 2; ++half) {
                        #pragma unroll
                        for (int r = 0; r < 8; ++r)
                            acc[half].template select<16, 1>(r * 16).merge(es::simd<float, 16>(-std::numeric_limits<float>::infinity()), in_base);
                    }
                }
            }
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const uint32_t offset = uint32_t((half * 8 + r) * 64 + id * 16) * sizeof(float);
                    es::slm_block_store<float, 16>(offset, es::simd<float, 16>(acc[half].template select<16, 1>(r * 16)), al64);
                }
            }
        }
        es::slm_block_store<uint32_t, 1>(SLM_BANDS + uint32_t(id) * 4u,
                                        es::simd<uint32_t, 1>(!valid ? kNone : Perm && band_idx < base_bands ? uint32_t(band) | kInBase : uint32_t(band)), al4);
        es::barrier();

        es::simd<uint32_t, Perm ? 64 : 1> tokens;
        if constexpr (Perm) {
            const es::simd<uint32_t, 4> band_ids = es::slm_block_load<uint32_t, 4>(SLM_BANDS, al4);
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                const uint32_t b = band_ids[g];
                if (b == kNone) tokens.template select<16, 1>(g * 16) = kNone;
                else if (b & kInBase) tokens.template select<16, 1>(g * 16) = es::block_load<uint32_t, 16>(base_tok_ids + size_t(b & ~kInBase) * 16, al64);
                else tokens.template select<16, 1>(g * 16) = es::simd<uint32_t, 16>(b * 16u, 1u);
            }
        }

        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int r = id * 4 + j;
            if (r >= a.M) continue;
            es::simd<float, 64> values = es::slm_block_load<float, 64>(uint32_t(r * 64) * sizeof(float), al64);
            const es::simd<uint32_t, 4> band_ids = es::slm_block_load<uint32_t, 4>(SLM_BANDS, al4);
            es::simd<uint32_t, 64> keys = 0xFFFFFFFFu, ids = 0xFFFFFFFFu;
            #pragma unroll
            for (int c = 0; c < 64; ++c) {
                const uint32_t b = band_ids[c / 16];
                const float value = b == 0xFFFFFFFFu ? -std::numeric_limits<float>::infinity() : sampler::canon_logit(values[c]);
                values[c] = value;
                if (b != 0xFFFFFFFFu && sampler::live_logit(value)) {
                    uint32_t token;
                    if constexpr (Perm) token = tokens[c];
                    else token = b * 16u + uint32_t(c % 16);
                    ids[c] = token;
                    // hmin of the high word is exactly the largest-logit-first part of order_key.
                    keys[c] = uint32_t(sampler::order_key(value, token) >> 32);
                }
            }
            sampler::Cand* const out = partials + (size_t(it.get_group(0)) * size_t(a.M) + size_t(r)) * size_t(out_k);
            #pragma unroll 1
            for (int k = 0; k < out_k; ++k) {
                const uint32_t best_key = es::hmin<uint32_t>(keys);
                es::simd<uint32_t, 64> tied_ids = ids;
                tied_ids.merge(0xFFFFFFFFu, es::simd_mask<64>((ids == 0xFFFFFFFFu) | (keys != best_key)));
                const uint32_t min_id = es::hmin<uint32_t>(tied_ids);
                if (min_id == 0xFFFFFFFFu) {
                    out[k] = sampler::Cand{-std::numeric_limits<float>::infinity(), 0xFFFFFFFFu};
                    continue;
                }
                es::simd_mask<64> wins = (ids == min_id) & (keys == best_key);
                const uint32_t lo = es::pack_mask(es::simd_mask<32>(wins.template select<32, 1>(0)));
                const int lane = lo ? int(es::fbl(lo)) : 32 + int(es::fbl(es::pack_mask(es::simd_mask<32>(wins.template select<32, 1>(32)))));
                out[k] = sampler::Cand{values[lane], min_id};
                ids[lane] = 0xFFFFFFFFu;
                keys[lane] = 0xFFFFFFFFu;
            }
        }
    }
};

// One 256-thread work-group per row performs a k-way merge of out_k rounds. Partial lists are already sorted by the sampler law.
// Only list heads occupy SLM; no per-thread array or dynamic register indexing is used.
struct Df2HeadTopKMergeKernel {
    static constexpr int WG = 256;
    const sampler::Cand* partials;
    sampler::Cand* out;
    uint32_t* counts;
    int M, groups;
    sycl::local_accessor<uint16_t, 1> heads;
    int out_k = kDf2HeadTopK;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }
    void operator()(sycl::nd_item<1> it) const {
        const auto group = it.get_group();
        const int m = int(it.get_group(0)), tid = int(it.get_local_id(0));
        for (int g = tid; g < groups; g += WG) heads[g] = 0;
        if (tid == 0) counts[m] = 0;
        sycl::group_barrier(group);
        for (int k = 0; k < out_k; ++k) {
            uint64_t best = sampler::kNoCut;
            int from = groups;
            for (int g = tid; g < groups; g += WG) {
                const uint32_t at = heads[g];
                if (at >= uint32_t(out_k)) continue;
                const sampler::Cand c = partials[(size_t(g) * size_t(M) + size_t(m)) * size_t(out_k) + at];
                if (c.id == 0xFFFFFFFFu || !sampler::live_logit(c.logit)) continue;
                const uint64_t key = sampler::order_key(c.logit, c.id);
                if (key < best) best = key, from = g;
            }
            const uint64_t root = sycl::reduce_over_group(group, best, sycl::minimum<uint64_t>());
            int owner = best == root ? from : groups;
            owner = sycl::reduce_over_group(group, owner, sycl::minimum<int>());
            if (root == sampler::kNoCut) break;
            if (tid == 0) {
                out[size_t(m) * size_t(out_k) + size_t(k)] = sampler::Cand{sampler::key_logit(root), uint32_t(root)};
                counts[m] = uint32_t(k + 1);
            }
            if (tid == owner % WG) ++heads[owner];
            sycl::group_barrier(group);
        }
    }
};

[[nodiscard]] inline bool try_df2_head_topk(sycl::queue& q, const Df2HeadTopKArgs& a) {
    if (!q.is_in_order() || !df2_head_topk_ok(a)) return false;
    const bool permuted = a.permuted();
    std::array<uint16_t, kDf2HeadMaxExtraBands> extra{};
    for (int i = 0; i < a.num_extra; ++i) {
        const uint16_t b = a.extra_bands_host[i];
        if ((!permuted && b < a.base_bands) || b >= a.vocab / 16) return false;   // a rare token of a low band is not in a permuted base
        extra[size_t(i)] = b;
    }
    std::sort(extra.begin(), extra.begin() + a.num_extra);
    if (std::adjacent_find(extra.begin(), extra.begin() + a.num_extra) != extra.begin() + a.num_extra) return false;

    launch_quant(q, a.x, a.act_scratch, a.M, a.K);
    auto* const extra_dev = reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(a.logits_buf) + df2_head_topk_extra_offset(a.logits_cap, permuted));
    auto* const skip_dev = extra_dev + kDf2HeadMaxExtraBands;   // with a permuted base only
    // Ordered USM copy from caller-owned host storage avoids compiling a private-memory closure kernel.
    // The device kernel accepts arbitrary band order; `extra` above only validates bounds and uniqueness.
    if (a.num_extra > 0)
        prof_emit(q.memcpy(extra_dev, a.extra_bands_host, size_t(a.num_extra) * sizeof(uint16_t)));
    if (permuted && a.num_extra > 0)
        prof_emit(q.memcpy(skip_dev, a.extra_skip_host, size_t(a.num_extra) * sizeof(uint16_t)));

    Args gemm{};
    gemm.w0 = a.w;
    gemm.K = a.K;
    gemm.M = a.M;
    gemm.x = static_cast<const int8_t*>(a.act_scratch);
    gemm.scale = reinterpret_cast<const float*>(gemm.x + size_t(a.M) * a.K);
    gemm.pad = pad32(a.M);
    auto* const partials = reinterpret_cast<sampler::Cand*>(a.logits_buf);
    const int bands = a.base_bands + a.num_extra;
    const int groups = (bands + 3) / 4;
    with_format(a.type, [&](auto fmt) {
        using Q = decltype(fmt);
        const auto launch = [&]<int L1C>() {
            const auto go = [&]<bool Perm>() {
                using Kr = Df2HeadTopKPartKernel<Q, L1C, Perm>;
                prof_emit(q.parallel_for(sycl::nd_range<1>(size_t(groups) * Kr::WG, Kr::WG),
                                         Kr{{}, gemm, extra_dev, partials, bands, a.base_bands, a.base_w, a.base_tok_ids, skip_dev}));
            };
            if (permuted) go.template operator()<true>();
            else go.template operator()<false>();
        };
        if constexpr (Q::TYPE == GGML_Q5_K)
            if (past_l2(Q::TYPE, a.M, a.force_past_l2 < 0 ? stream_l2_env().head : a.force_past_l2 != 0)) return launch.template operator()<kPastL2>();
        launch.template operator()<0>();
    });
    prof_emit(q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint16_t, 1> heads(sycl::range<1>(size_t(groups)), h);
        h.parallel_for(sycl::nd_range<1>(size_t(a.M) * Df2HeadTopKMergeKernel::WG, Df2HeadTopKMergeKernel::WG),
                       Df2HeadTopKMergeKernel{partials, a.cand_out, a.counts_out, a.M, groups, heads});
    }));
    return true;
}

// ---------------------------------------------------------------------------------------------------------------------
// Wave-2AF: the drafter's top 16 from a Q5_K head through a 2-bit or 1-bit shadow of it. Stage 1 scans the shadow for the best score of
// every band of 16 rows, stage 1b keeps the best bands of every row of x, and stage 2 is Df2HeadTopKPartKernel on these bands of the real
// head. So every candidate has the bits of the full launch, and only a band that the shadow ranks too low can be missing.
//
// Shadow, one allocation of 256-byte lines: codes [K / 256][bands][RAW dwords], then scales [K / 256][bands][HDR dwords].
//   Q2_SYM128  levels {-3, -1, 1, 3} * d, code q in 0 .. 3, d per row and 128 K. Codes of 32 K x 16 rows: dword p * 16 + r, bits 8 k + 2 s
//              hold K = 4 (4 p + s) + k. Scales: dword r is FP16 d of the first half | d of the second << 16
//   Q1_SYM256  levels {-1, 1} * d, code q in 0 .. 1, d per row and 256 K. Dword r, bit 8 k + s: K = 4 s + k. Scales: 16 FP16 d
// launch_quant() leaves x negated in every odd block of 32 K. The codes of these blocks are stored complemented (3 - q or 1 - q), which
// negates the level too, so the scan needs neither a sign nor a bias: a block is 2 * dpas - 3 * sum(x), or 2 * dpas - sum(x).
// ---------------------------------------------------------------------------------------------------------------------
enum class Shadow : int { off = 0, q2 = 1, q1 = 2 };
inline constexpr int kShadowMaxRows = 16, kShadowMaxKeep = 128, kShadowMinCap = 64, kShadowMaxCap = kDf2HeadMaxExtraBands;
inline constexpr size_t align_up(size_t n, size_t a) noexcept { return (n + a - 1) / a * a; }
inline constexpr size_t shadow_raw_dwords(Shadow m) noexcept { return m == Shadow::q2 ? 256 : 128; }
inline constexpr size_t shadow_hdr_dwords(Shadow m) noexcept { return m == Shadow::q2 ? 16 : 8; }
inline constexpr bool shadow_shape_ok(Shadow m, int N, int K) noexcept {
    // QuantKernel launches WG = K / 256 ESIMD threads; BMG-G31 caps ESIMD WG <= 64 (K <= 16384).
    return (m == Shadow::q2 || m == Shadow::q1) && K >= 256 && K % 256 == 0 && K <= 16384 && N >= 16 && N % 16 == 0 && N / 16 <= 65535;
}
inline constexpr size_t shadow_hdr_offset(Shadow m, int N, int K) noexcept {
    return align_up(size_t(K / 256) * size_t(N / 16) * shadow_raw_dwords(m) * sizeof(uint32_t), 256);
}
inline constexpr size_t shadow_bytes(Shadow m, int N, int K) noexcept {
    return shadow_hdr_offset(m, N, K) + align_up(size_t(K / 256) * size_t(N / 16) * shadow_hdr_dwords(m) * sizeof(uint32_t), 256);
}
static_assert(shadow_bytes(Shadow::q2, 202048, 6656) == 336207872 + 21012992 && shadow_bytes(Shadow::q1, 202048, 6656) == 168103936 + 10506496);
// The largest block sums, 2 * dpas - 3 * sum(x) over 128 K and 2 * dpas - sum(x) over 256 K: exact in int32 and in FP32.
static_assert(3 * 128 * 127 == 48768 && 256 * 127 == 32512);

// B70_MUSE_DF2_SHADOW_HEAD = 0 (default) | 1, q2 | 2, q1. Anything else is 0.
inline Shadow parse_shadow_mode(const char* v) {
    std::string s(v ? v : "");
    for (char& c : s) c = char(std::tolower(static_cast<unsigned char>(c)));
    return s == "1" || s == "q2" ? Shadow::q2 : s == "2" || s == "q1" ? Shadow::q1 : Shadow::off;
}
// An integer in [lo, hi], clamped. Unset, or no integer: def.
inline int parse_shadow_int(const char* v, int def, int lo, int hi) {
    if (!v || !*v) return def;
    char* end = nullptr;
    errno = 0;
    const long n = std::strtol(v, &end, 10);
    if (end == v || *end) return def;
    return int(std::clamp<long>(n, lo, hi));   // strtol() saturates
}
inline int parse_shadow_bm(const char* v, Shadow m) { return parse_shadow_int(v, m == Shadow::q1 ? 64 : 32, 16, kShadowMaxKeep); }
inline int parse_shadow_cap(const char* v) { return parse_shadow_int(v, kShadowMaxCap, kShadowMinCap, kShadowMaxCap); }

// The weights of a tile of Q5_K, 16 rows at a time: w = fma(q, ds, -dm). muse_glimmer_shadow_head.hpp has the same for other formats.
struct ShadowFromQ5 {
    static constexpr int WORDS = Q5::WORDS;
    const uint32_t* t;
    es::simd<uint32_t, 64> head;
    es::simd<uint32_t, 128> qh;
    ESIMD_INLINE explicit ShadowFromQ5(const uint32_t* tile) SYCL_ESIMD_FUNCTION : t(tile), head(words<64>(tile)), qh(words<128>(tile + 64)) {}
    // f(odd, k4, k, w) for K = 32 * block + 4 * k4 + k, then end(block), for the four blocks of a half. Bit 0 of `block` is `odd`.
    template <class F, class E>
    ESIMD_INLINE void half_of(int half, F&& f, E&& end) const SYCL_ESIMD_FUNCTION {
        #pragma unroll 1
        for (int v = half * 2; v < half * 2 + 2; ++v) {
            const es::simd<uint32_t, 128> ql = words<128>(t + 192 + v * 128);
            es::simd<float, 16> d1, m1, d2, m2;
            dp::decode_k45_scales_16(head, v, d1, m1, d2, m2);
            #pragma unroll
            for (int odd = 0; odd < 2; ++odd) {
                es::simd<uint32_t, 128> u = ((ql >> uint32_t(odd) * 4u) & 0x0F0F0F0Fu) | (((qh >> uint32_t(v * 2 + odd)) & 0x01010101u) << 4u);
                const es::simd<float, 16> ds = odd ? d2 : d1, off = -(odd ? m2 : m1);
                #pragma unroll
                for (int k4 = 0; k4 < 8; ++k4) {
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const es::simd<uint32_t, 16> q = (u.template select<16, 1>(k4 * 16) >> uint32_t(k * 8)) & 0xFFu;
                        f(odd, k4, k, es::simd<float, 16>(esx::fma<float, 16>(es::simd<float, 16>(q), ds, off)));
                    }
                }
                end(v * 2 + odd);
            }
        }
    }
};
// One thread per tile. Every pass takes the weights in the order of K, 16 rows at a time.
template <bool IS_Q2, class Src = ShadowFromQ5>
struct ShadowBuildKernel : Props {
    static constexpr int WG = 16;
    const uint32_t* w;
    uint32_t *raw, *hdr;
    int nb, bands;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        constexpr auto al64 = es::properties{es::alignment<64>};
        const size_t id = it.get_global_id(0);
        if (id >= size_t(nb) * size_t(bands)) return;
        const size_t band = id / size_t(nb), b = id % size_t(nb), tile = b * size_t(bands) + band;
        const Src src(w + id * Src::WORDS);
        const auto nothing = [](int) SYCL_ESIMD_FUNCTION {};
        if constexpr (IS_Q2) {
            es::simd<uint32_t, 16> scales = 0u;
            #pragma unroll 1
            for (int half = 0; half < 2; ++half) {
                // Lloyd-Max for a Gaussian, then two rounds of least squares.
                es::simd<float, 16> sum = 0.0f;
                src.half_of(half, [&](int, int, int, const es::simd<float, 16>& v) SYCL_ESIMD_FUNCTION { sum = esx::fma<float, 16>(v, v, sum); }, nothing);
                es::simd<float, 16> s = es::sqrt_ieee(es::simd<float, 16>(sum * (1.0f / 128.0f))) * 0.4528f;
                #pragma unroll 1
                for (int round = 0; round < 2; ++round) {
                    const es::simd<float, 16> cut = s * 2.0f;
                    es::simd<float, 16> num = 0.0f, den = 0.0f;
                    src.half_of(half, [&](int, int, int, const es::simd<float, 16>& v) SYCL_ESIMD_FUNCTION {
                        const es::simd<float, 16> a = es::abs(v);
                        const es::simd_mask<16> outer = a > cut;
                        es::simd<float, 16> q = 1.0f, qq = 1.0f;
                        q.merge(3.0f, outer), qq.merge(9.0f, outer);
                        num = esx::fma<float, 16>(a, q, num);
                        den += qq;
                    }, nothing);
                    s = es::div_ieee(num, den);
                }
                s.merge(0.0f, !(s >= 0.0f));
                es::simd<hf, 16> d = es::simd<float, 16>(es::min(s, es::simd<float, 16>(65504.0f)));
                const es::simd<float, 16> cut = es::simd<float, 16>(d) * 2.0f;
                scales |= es::simd<uint32_t, 16>(d.template bit_cast_view<uint16_t>()) << uint32_t(half * 16);
                es::simd<uint32_t, 32> out = 0u;
                src.half_of(half, [&](int odd, int k4, int k, const es::simd<float, 16>& v) SYCL_ESIMD_FUNCTION {
                    es::simd<uint32_t, 16> q = 3u;
                    q.merge(2u, v < cut), q.merge(1u, v < 0.0f), q.merge(0u, v < -cut);
                    if (odd) q ^= 3u;
                    out.template select<16, 1>(k4 / 4 * 16) |= q << uint32_t(k * 8 + k4 % 4 * 2);
                }, [&](int block) SYCL_ESIMD_FUNCTION {
                    es::block_store<uint32_t, 32>(raw + tile * 256 + size_t(block) * 32, out, al64);
                    out = 0u;
                });
            }
            es::block_store<uint32_t, 16>(hdr + tile * 16, scales, al64);
        } else {
            es::simd<float, 16> sum = 0.0f;
            #pragma unroll 1
            for (int half = 0; half < 2; ++half)
                src.half_of(half, [&](int, int, int, const es::simd<float, 16>& v) SYCL_ESIMD_FUNCTION { sum += es::simd<float, 16>(es::abs(v)); }, nothing);
            es::simd<float, 16> s1 = sum * (1.0f / 256.0f);
            s1.merge(0.0f, !(s1 >= 0.0f));
            es::simd<hf, 16> d = es::simd<float, 16>(es::min(s1, es::simd<float, 16>(65504.0f)));
            es::simd<uint32_t, 16> out = 0u;
            #pragma unroll 1
            for (int half = 0; half < 2; ++half)
                src.half_of(half, [&](int odd, int k4, int k, const es::simd<float, 16>& v) SYCL_ESIMD_FUNCTION {
                    es::simd<uint32_t, 16> q = 0u;
                    q.merge(1u, v >= 0.0f);
                    if (odd) q ^= 1u;
                    out |= q << uint32_t(k * 8 + k4);
                }, [&](int block) SYCL_ESIMD_FUNCTION {
                    es::block_store<uint32_t, 16>(raw + tile * 128 + size_t(block) * 16, out, al64);
                    out = 0u;
                });
            es::block_store<uint32_t, 8>(hdr + tile * 8, es::simd<uint32_t, 8>(d.template bit_cast_view<uint32_t>()), es::properties{es::alignment<32>});
        }
    }
};
// Where the weights of a shadowed head lie: Q5_K in the tiles of this header, IQ4_XS in those of xetile16_v0, or uniform Q4_K in
// PackedUniformQ4KTile16x256. The last two have their kernels in muse_glimmer_shadow_head.hpp.
enum class ShadowSrc : int { q5k_kq = 0, iq4xs_perm = 1, q4k_vnni = 2 };
// Bytes of N x K weights. 0: no such format, or not whole tiles of 16 rows and 256 K.
inline constexpr size_t shadow_weight_bytes(ShadowSrc src, int N, int K) noexcept {
    if (N < 16 || N % 16 || K < 256 || K % 256) return 0;
    const size_t tiles = size_t(N / 16) * size_t(K / 256);
    switch (src) {
        case ShadowSrc::q5k_kq:     return tiles * size_t(Q5::WORDS) * 4;
        case ShadowSrc::iq4xs_perm:                       // 136 bytes per row and 256 K
        case ShadowSrc::q4k_vnni:   return tiles * 2176;   // the 144 of Q4_K, less scale codes, with FP32 for the scale and the minimum
    }
    return 0;
}
// w: N x K in the tiles that Src reads. shadow: shadow_bytes() of device memory on a line of 256 bytes. False: nothing was submitted.
template <class Src>
[[nodiscard]] inline bool build_shadow(sycl::queue& q, Shadow mode, const uint8_t* w, int N, int K, uint8_t* shadow) {
    if (!q.is_in_order() || !shadow_shape_ok(mode, N, K) || !shadow || (uintptr_t(shadow) & 255u)) return false;
    const Span spans[] = {{shadow, shadow_bytes(mode, N, K)}, {w, size_t(N / 16) * size_t(K / 256) * size_t(Src::WORDS) * 4}};
    if (!spans_ok(spans, 1)) return false;
    const auto go = [&]<bool IS_Q2>() {
        using Kr = ShadowBuildKernel<IS_Q2, Src>;
        const int nb = K / 256, bands = N / 16;
        q.parallel_for(sycl::nd_range<1>(align_up(size_t(nb) * size_t(bands), Kr::WG), Kr::WG),
                       Kr{{}, reinterpret_cast<const uint32_t*>(w), reinterpret_cast<uint32_t*>(shadow),
                          reinterpret_cast<uint32_t*>(shadow + shadow_hdr_offset(mode, N, K)), nb, bands});
    };
    if (mode == Shadow::q2) go.template operator()<true>();
    else go.template operator()<false>();
    return true;
}
[[nodiscard]] inline bool build_shadow_from_q5k(sycl::queue& q, Shadow mode, const uint8_t* w, int N, int K, uint8_t* shadow) {
    return build_shadow<ShadowFromQ5>(q, mode, w, N, K, shadow);
}

// The parts of logits_buf, each on a line of 64 bytes. The merge reads partials from its start.
struct ShadowLayout {
    int slots;   // of `selected`: a multiple of 4
    size_t band_best, sums, seen, ranked, selected, count, order, bytes;
};
inline constexpr ShadowLayout shadow_layout(int bands, int K, int M, int cap, int out_k = kDf2HeadTopK) noexcept {
    ShadowLayout l{};
    l.slots = int(align_up(size_t(cap), 4));
    size_t at = df2_head_topk_partials_bytes(cap, M, out_k);
    const auto take = [&at](size_t bytes) { const size_t p = at; at += align_up(bytes, 64); return p; };
    l.band_best = take(size_t(M) * size_t(bands) * sizeof(float));                  // [M][bands]
    l.sums = take(size_t(K / 128) * kShadowMaxRows * sizeof(int32_t));              // [K / 128][16]
    l.seen = take(align_up(size_t(bands), 32) / 8);                                 // one bit per band
    l.ranked = take(size_t(M) * kShadowMaxKeep * sizeof(uint16_t));                 // [M][128]: the bands a row keeps, the best first, then kNoBand
    l.selected = take(size_t(l.slots) * sizeof(uint16_t));
    l.count = take(sizeof(uint32_t));
    l.order = take(size_t(bands) * sizeof(uint32_t));                               // written only where there are more than cap bands
    l.bytes = at;
    return l;
}
static_assert(shadow_layout(12628, 6656, 15, 512).bytes < 1200000);   // of the 12 MB of 15 rows of logits
static_assert(shadow_layout(12628, 6656, 15, 512, kDf2HeadMaxOutK).bytes < 2500000);

// Pointers into logits_buf for one launch.
struct ShadowWork {
    sampler::Cand* partials;
    float* band_best;
    int32_t* sums;
    uint32_t* seen;
    uint16_t* ranked;
    uint16_t* selected;
    uint32_t* count;
    uint32_t* order;
    int bands, M, cap, slots, out_k;
};
inline ShadowWork shadow_work(void* buf, int bands, int K, int M, int cap, int out_k = kDf2HeadTopK) noexcept {
    const ShadowLayout l = shadow_layout(bands, K, M, cap, out_k);
    auto* const p = static_cast<uint8_t*>(buf);
    return {reinterpret_cast<sampler::Cand*>(p), reinterpret_cast<float*>(p + l.band_best), reinterpret_cast<int32_t*>(p + l.sums),
            reinterpret_cast<uint32_t*>(p + l.seen), reinterpret_cast<uint16_t*>(p + l.ranked), reinterpret_cast<uint16_t*>(p + l.selected),
            reinterpret_cast<uint32_t*>(p + l.count), reinterpret_cast<uint32_t*>(p + l.order), bands, M, cap, l.slots, out_k};
}

// Sums of the int8 x per 128 K, zero for the rows from M to 15. One thread per 256 K. The first also clears `seen`: one launch less.
struct ShadowSumsKernel : Props {
    const int8_t* x;
    int32_t* sums;
    uint32_t* seen;
    int K, M, seen_lines;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        constexpr auto al64 = es::properties{es::alignment<64>};
        constexpr auto al4 = es::properties{es::alignment<4>};
        const int b = int(it.get_global_id(0));
        #pragma unroll 1
        for (int m = 0; m < kShadowMaxRows; ++m) {
            es::simd<int32_t, 2> s = 0;
            if (m < M) {
                es::simd<int16_t, 256> v = es::block_load<int8_t, 256>(x + size_t(m) * K + size_t(b) * 256, al64);
                s[0] = es::reduce<int32_t>(es::simd<int16_t, 128>(v.template select<128, 1>(0)), std::plus<>());
                s[1] = es::reduce<int32_t>(es::simd<int16_t, 128>(v.template select<128, 1>(128)), std::plus<>());
            }
            es::block_store<int32_t, 1>(sums + size_t(b) * 32 + m, es::simd<int32_t, 1>(s.template select<1, 1>(0)), al4);
            es::block_store<int32_t, 1>(sums + size_t(b) * 32 + 16 + m, es::simd<int32_t, 1>(s.template select<1, 1>(1)), al4);
        }
        if (b == 0) {
            const es::simd<uint32_t, 16> zero = 0u;
            #pragma unroll 1
            for (int i = 0; i < seen_lines; ++i) es::block_store<uint32_t, 16>(seen + size_t(i) * 16, zero, al64);
        }
    }
};

// band_best[m][band] = the largest score of the 16 rows of the shadow band for row m of x. One thread per band.
template <bool IS_Q2>
struct ShadowScanKernel : Props {
    static constexpr int WG = 4;
    static constexpr size_t RAW = shadow_raw_dwords(IS_Q2 ? Shadow::q2 : Shadow::q1), HDR = shadow_hdr_dwords(IS_Q2 ? Shadow::q2 : Shadow::q1);
    const uint32_t *raw, *hdr;
    const int8_t* x;
    const float* scale;   // [K / 256][pad]
    const int32_t* sums;
    float* band_best;
    int K, M, pad, bands;

    ESIMD_INLINE es::simd<uint32_t, 128> rows_of_x(int k) const SYCL_ESIMD_FUNCTION {   // 32 K of 16 rows, zero from M on
        const unsigned width = unsigned(K) - 1u;
        return esx::lsc_load_2d<uint32_t, 8, 16, 1, false, false>(reinterpret_cast<const uint32_t*>(x), width, unsigned(M) - 1u, width, k / 4, 0);
    }
    ESIMD_INLINE static void add(es::simd<int32_t, 128>& s, es::simd<uint32_t, 128>& codes, es::simd<uint32_t, 128>& v, int half) SYCL_ESIMD_FUNCTION {
        s = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(s, es::simd<int8_t, 512>(codes.template bit_cast_view<int8_t>()),
                                                               es::simd<int8_t, 256>(v.template bit_cast_view<int8_t>().template select<256, 1>(half * 256)));
    }
    // acc += (2 s - off) * d * scale
    ESIMD_INLINE static void close(Acc& acc, es::simd<int32_t, 128>& s, const es::simd<int32_t, 8>& off, const es::simd<float, 16>& d,
                                   const es::simd<float, 8>& sc) SYCL_ESIMD_FUNCTION {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const es::simd<float, 16> v = es::simd<int32_t, 16>(s.template select<16, 1>(r * 16) * 2 - int32_t(off[r]));
            acc.template select<16, 1>(r * 16) = esx::fma<float, 16>(v, es::simd<float, 16>(d * float(sc[r])), acc.template select<16, 1>(r * 16));
        }
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        constexpr auto al64 = es::properties{es::alignment<64>};
        constexpr auto al4 = es::properties{es::alignment<4>};
        const int band = int(it.get_global_id(0));
        if (band >= bands) return;
        const bool two = M > 8;
        Acc a0 = 0.0f, a1 = 0.0f;
        #pragma unroll 1
        for (int b = 0; b < K / 256; ++b) {
            const size_t tile = size_t(b) * size_t(bands) + size_t(band);
            const uint32_t* const t = raw + tile * RAW;
            es::simd<uint32_t, HDR> h = words<int(HDR), kPastL2>(hdr + tile * HDR);
            es::simd<float, 16> sc = es::block_load<float, 16>(scale + size_t(b) * pad, al64);
            es::simd<int32_t, 32> sx = es::block_load<int32_t, 32>(sums + size_t(b) * 32, al64);
            if constexpr (IS_Q2) {
                #pragma unroll 1
                for (int half = 0; half < 2; ++half) {
                    es::simd<uint32_t, 128> c = words<128, kPastL2>(t + half * 128);
                    es::simd<int32_t, 128> s0 = 0, s1 = 0;
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        es::simd<uint32_t, 128> u;
                        #pragma unroll
                        for (int k4 = 0; k4 < 8; ++k4)
                            u.template select<16, 1>(k4 * 16) = (c.template select<16, 1>((i * 2 + k4 / 4) * 16) >> uint32_t(k4 % 4 * 2)) & 0x03030303u;
                        es::simd<uint32_t, 128> v = rows_of_x(b * 256 + half * 128 + i * 32);
                        add(s0, u, v, 0);
                        if (two) add(s1, u, v, 1);
                    }
                    es::simd<uint16_t, 16> bits = es::simd<uint32_t, 16>(h >> uint32_t(half * 16)) & 0xFFFFu;
                    const es::simd<float, 16> d = es::simd<hf, 16>(bits.template bit_cast_view<hf>());
                    es::simd<int32_t, 16> off = sx.template select<16, 1>(half * 16) * 3;
                    close(a0, s0, off.template select<8, 1>(0), d, sc.template select<8, 1>(0));
                    if (two) close(a1, s1, off.template select<8, 1>(8), d, sc.template select<8, 1>(8));
                }
            } else {
                es::simd<uint32_t, 128> c = words<128, kPastL2>(t);
                es::simd<int32_t, 128> s0 = 0, s1 = 0;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    es::simd<uint32_t, 128> u;
                    #pragma unroll
                    for (int k4 = 0; k4 < 8; ++k4) u.template select<16, 1>(k4 * 16) = (c.template select<16, 1>(i * 16) >> uint32_t(k4)) & 0x01010101u;
                    es::simd<uint32_t, 128> v = rows_of_x(b * 256 + i * 32);
                    add(s0, u, v, 0);
                    if (two) add(s1, u, v, 1);
                }
                const es::simd<float, 16> d = es::simd<hf, 16>(h.template bit_cast_view<hf>());
                es::simd<int32_t, 16> off = sx.template select<16, 1>(0) + sx.template select<16, 1>(16);
                close(a0, s0, off.template select<8, 1>(0), d, sc.template select<8, 1>(0));
                if (two) close(a1, s1, off.template select<8, 1>(8), d, sc.template select<8, 1>(8));
            }
        }
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r < M) es::block_store<float, 1>(band_best + size_t(r) * bands + band,
                                                 es::simd<float, 1>(es::hmax<float>(es::simd<float, 16>(a0.template select<16, 1>(r * 16))) + 0.0f), al4);
            if (r + 8 < M) es::block_store<float, 1>(band_best + size_t(r + 8) * bands + band,
                                                     es::simd<float, 1>(es::hmax<float>(es::simd<float, 16>(a1.template select<16, 1>(r * 16))) + 0.0f), al4);
        }
    }
};

// Bands in the order of selection: the larger key first, by score and then by the lower index, so no two keys are equal. 0: NaN.
inline uint32_t shadow_order(float v) noexcept {
    uint32_t u = sycl::bit_cast<uint32_t>(v);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0u;
    if (!(u & 0x7FFFFFFFu)) u = 0u;   // -0.0 is +0.0
    return u & 0x80000000u ? ~u : u | 0x80000000u;
}
inline uint64_t shadow_key(uint32_t order, uint32_t band) noexcept { return order ? (uint64_t(order) << 16) | (0xFFFFu - band) : 0u; }

// The smallest of the `want` largest keys. The keys are distinct, there are more than `want` >= 1 of them, and lo and hi are the smallest and
// the largest. each(f) calls f(key) for the keys of this work-item. Radix search from the first bit in which two keys differ, 8 bits a round; it
// ends as soon as a bin border is the border. hist: 256 counters in SLM, for a work-group of 256.
template <class Each>
inline uint64_t shadow_cut(const sycl::nd_item<1>& it, const sycl::local_accessor<uint32_t, 1>& hist, uint32_t want, uint64_t lo, uint64_t hi,
                           const Each& each) {
    const auto group = it.get_group();
    const uint32_t tid = uint32_t(it.get_local_id(0));
    int shift = 64 - int(sycl::clz(lo ^ hi));   // the bits below it are open
    uint64_t prefix = hi >> shift;
    for (;;) {
        const int bits = sycl::min(8, shift), low = shift - bits;
        hist[tid] = 0;
        sycl::group_barrier(group);
        each([&](uint64_t key) {
            if (key >> shift != prefix) return;
            sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group, sycl::access::address_space::local_space>(
                hist[uint32_t(key >> low) & ((1u << bits) - 1u)]).fetch_add(1u);
        });
        sycl::group_barrier(group);
        const uint32_t bin = 255u - tid, n = hist[bin];   // from the top
        const uint32_t above = sycl::exclusive_scan_over_group(group, n, sycl::plus<uint32_t>());
        const uint32_t at = sycl::reduce_over_group(group, above + n >= want ? tid : 255u, sycl::minimum<uint32_t>());
        const uint32_t before = sycl::reduce_over_group(group, tid == at ? above : 0u, sycl::plus<uint32_t>());
        const uint32_t inside = sycl::reduce_over_group(group, tid == at ? n : 0u, sycl::plus<uint32_t>());
        sycl::group_barrier(group);
        prefix = (prefix << bits) | (255u - at);
        want -= before;
        shift = low;
        if (inside == want || shift == 0) return prefix << shift;
    }
}

// Marks exactly the min(keep, bands that are no NaN) best bands of a row of x, or band 0 where all are NaN. One work-group per row.
struct ShadowSelectKernel {
    static constexpr int WG = 256;
    const float* band_best;
    uint32_t* seen;
    uint16_t* ranked;
    int bands, keep;
    sycl::local_accessor<uint32_t, 1> hist;
    sycl::local_accessor<uint64_t, 1> kept;   // [kShadowMaxKeep]
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>,
                                                           sycl::ext::oneapi::experimental::sub_group_size<16>};
    }
    void operator()(sycl::nd_item<1> it) const {
        const auto group = it.get_group();
        const int m = int(it.get_group(0)), tid = int(it.get_local_id(0));
        const float* const row = band_best + size_t(m) * size_t(bands);
        const auto each = [&](const auto& f) {
            for (int b = tid; b < bands; b += WG)
                if (const uint64_t key = shadow_key(shadow_order(row[b]), uint32_t(b))) f(key);
        };
        uint32_t live = 0;
        uint64_t lo = ~uint64_t(0), hi = 0;
        each([&](uint64_t key) { ++live, lo = sycl::min(lo, key), hi = sycl::max(hi, key); });
        live = sycl::reduce_over_group(group, live, sycl::plus<uint32_t>());
        lo = sycl::reduce_over_group(group, lo, sycl::minimum<uint64_t>());
        hi = sycl::reduce_over_group(group, hi, sycl::maximum<uint64_t>());
        uint16_t* const list = ranked + size_t(m) * kShadowMaxKeep;
        const auto mark = [&](uint32_t b) {
            sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device, sycl::access::address_space::global_space>(
                seen[b / 32]).fetch_or(1u << (b % 32));
        };
        if (!live) {
            if (tid == 0) mark(0);
            if (tid < kShadowMaxKeep) list[tid] = tid ? kNoBand : uint16_t(0);
            return;
        }
        const uint64_t cut = live <= uint32_t(keep) ? lo : shadow_cut(it, hist, uint32_t(keep), lo, hi, each);
        // At most `keep` keys. They come in any order, the rank of each is the number of larger ones.
        if (tid == 0) hist[0] = 0;
        sycl::group_barrier(group);
        each([&](uint64_t key) {
            if (key < cut) return;
            mark(0xFFFFu - uint32_t(key & 0xFFFFu));
            kept[sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group, sycl::access::address_space::local_space>(
                hist[0]).fetch_add(1u)] = key;
        });
        sycl::group_barrier(group);
        const int n = int(hist[0]);
        if (tid < n) {
            const uint64_t own = kept[tid];
            int rank = 0;
            for (int i = 0; i < n; ++i) rank += kept[i] > own;
            list[rank] = uint16_t(0xFFFFu - uint32_t(own & 0xFFFFu));
        } else if (tid < kShadowMaxKeep) {
            list[tid] = kNoBand;
        }
    }
};

// The marked bands in ascending order, kNoBand in the slots behind them. If there are more than cap: the best band of every row, then the second
// of every row and so on, and of the last such round the lower bands. So every row keeps about the same number, whatever the size of
// its scores. (By the distance to the best score of a row, the rows with small scores took the room of the others.) One work-group.
struct ShadowCompactKernel {
    static constexpr int WG = 256;
    ShadowWork a;
    sycl::local_accessor<uint32_t, 1> keep, hist;   // [bands / 32], [256]
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>,
                                                           sycl::ext::oneapi::experimental::sub_group_size<16>};
    }
    void operator()(sycl::nd_item<1> it) const {
        const auto group = it.get_group();
        const int tid = int(it.get_local_id(0)), words32 = (a.bands + 31) / 32;
        const auto each_band = [&](const auto& f) {
            for (int w = tid; w < words32; w += WG)
                for (uint32_t bits = keep[w]; bits; bits &= bits - 1u) f(uint32_t(w) * 32u + uint32_t(sycl::ctz(bits)));
        };
        uint32_t total = 0;
        for (int w = tid; w < words32; w += WG) {
            const uint32_t bits = a.seen[w];
            keep[w] = bits;
            total += sycl::popcount(bits);
        }
        total = sycl::reduce_over_group(group, total, sycl::plus<uint32_t>());
        if (total > uint32_t(a.cap)) {
            each_band([&](uint32_t b) { a.order[b] = 0; });
            sycl::group_barrier(group, sycl::memory_scope::device);
            for (int i = tid; i < a.M * kShadowMaxKeep; i += WG)   // 128 for the best band of a row, 1 for the last
                if (const uint16_t b = a.ranked[i]; b != kNoBand)
                    sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device, sycl::access::address_space::global_space>(
                        a.order[b]).fetch_max(uint32_t(kShadowMaxKeep - i % kShadowMaxKeep));
            sycl::group_barrier(group, sycl::memory_scope::device);
            uint64_t lo = ~uint64_t(0), hi = 0;
            each_band([&](uint32_t b) {
                const uint64_t key = shadow_key(a.order[b], b);
                lo = sycl::min(lo, key), hi = sycl::max(hi, key);
            });
            lo = sycl::reduce_over_group(group, lo, sycl::minimum<uint64_t>());
            hi = sycl::reduce_over_group(group, hi, sycl::maximum<uint64_t>());
            const uint64_t cut = shadow_cut(it, hist, uint32_t(a.cap), lo, hi, [&](const auto& f) {
                each_band([&](uint32_t b) { f(shadow_key(a.order[b], b)); });
            });
            each_band([&](uint32_t b) { if (shadow_key(a.order[b], b) < cut) keep[b / 32] &= ~(1u << (b % 32)); });   // its own words
        }
        uint32_t base = 0;
        for (int w0 = 0; w0 < words32; w0 += WG) {
            const int w = w0 + tid;
            uint32_t bits = w < words32 ? keep[w] : 0u;
            const uint32_t n = uint32_t(sycl::popcount(bits));
            uint32_t at = base + sycl::exclusive_scan_over_group(group, n, sycl::plus<uint32_t>());
            for (; bits; bits &= bits - 1u) a.selected[at++] = uint16_t(uint32_t(w) * 32u + uint32_t(sycl::ctz(bits)));
            base += sycl::reduce_over_group(group, n, sycl::plus<uint32_t>());
        }
        for (int i = tid; i < a.slots; i += WG)
            if (uint32_t(i) >= base) a.selected[i] = kNoBand;
        if (tid == 0) *a.count = base;
    }
};

// Stage 2: the weights themselves, on the bands of `selected`. With Q5 it is the arithmetic of the full launch.
template <class Q>
struct ShadowRescoreKernel : Df2HeadTopKPartKernel<Q, kPastL2> {
    using Part = Df2HeadTopKPartKernel<Q, kPastL2>;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<Part::SLM>();
        Part::template run<true>(it);
    }
};

struct Df2ShadowArgs {
    Shadow mode = Shadow::off;
    ShadowSrc src = ShadowSrc::q5k_kq;
    const uint8_t* shadow = nullptr;     // that of w: build_shadow_from_q5k(), .._iq4xs() or .._vnni_q4k()
    const uint8_t* w = nullptr;          // vocab x K in the tiles of src
    const float* x = nullptr;            // [M, K]
    void* act_scratch = nullptr;         // kq::scratch_bytes(M, K)
    size_t act_cap = 0;
    float* logits_buf = nullptr;         // shadow_layout().bytes of room, and no logits afterwards
    size_t logits_cap = 0;
    sampler::Cand* cand_out = nullptr;   // [M * out_k]
    uint32_t* counts_out = nullptr;      // [M]
    int vocab = 0, K = 0, M = 0;         // M: 2 .. 16
    int out_k = kDf2HeadTopK;            // candidates per row of x: 16 .. 64
    int keep = 32;                       // bands per row of x: 1 .. 128
    int cap = kShadowMaxCap;             // bands of all rows: M .. 512
    int bands() const noexcept { return vocab / 16; }
    int most() const noexcept { return std::min(cap, bands()); }
};
inline bool df2_shadow_ok(const Df2ShadowArgs& a) noexcept {
    if (!shadow_shape_ok(a.mode, a.vocab, a.K) || a.M < 2 || a.M > kShadowMaxRows || a.keep < 1 || a.keep > kShadowMaxKeep || a.cap < a.M || a.cap > kShadowMaxCap ||
        a.out_k < kDf2HeadTopK || a.out_k > kDf2HeadMaxOutK || !shadow_weight_bytes(a.src, a.vocab, a.K) || !a.shadow || !a.w || !a.x || !a.act_scratch || !a.logits_buf || !a.cand_out || !a.counts_out ||
        (uintptr_t(a.shadow) & 255u) || ((uintptr_t(a.w) | uintptr_t(a.x) | uintptr_t(a.act_scratch) | uintptr_t(a.logits_buf)) & 63u))
        return false;
    const size_t act = scratch_bytes(a.M, a.K), room = shadow_layout(a.bands(), a.K, a.M, a.most(), a.out_k).bytes;
    if (a.act_cap < act || a.logits_cap < room) return false;
    const Span spans[] = {
        {a.act_scratch, act},
        {a.logits_buf, room},
        {a.cand_out, size_t(a.M) * size_t(a.out_k) * sizeof(sampler::Cand)},
        {a.counts_out, size_t(a.M) * sizeof(uint32_t)},
        {a.x, row_floats(a.M, a.K)},
        {a.w, shadow_weight_bytes(a.src, a.vocab, a.K)},
        {a.shadow, shadow_bytes(a.mode, a.vocab, a.K)},
    };
    return spans_ok(spans, 4);
}
// The steps, for rows that launch_quant() has rounded. scale: [K / 256][pad32(M)] behind x.
inline void launch_shadow_scan(sycl::queue& q, const Df2ShadowArgs& a, const ShadowWork& k) {
    const auto* const x = static_cast<const int8_t*>(a.act_scratch);
    const auto* const scale = reinterpret_cast<const float*>(x + size_t(a.M) * a.K);
    prof_emit(q.parallel_for(sycl::nd_range<1>(size_t(a.K / 256), 1), ShadowSumsKernel{{}, x, k.sums, k.seen, a.K, a.M, (k.bands + 511) / 512}));
    const auto go = [&]<bool IS_Q2>() {
        using Kr = ShadowScanKernel<IS_Q2>;
        prof_emit(q.parallel_for(sycl::nd_range<1>(align_up(size_t(k.bands), Kr::WG), Kr::WG),
                                 Kr{{}, reinterpret_cast<const uint32_t*>(a.shadow),
                                    reinterpret_cast<const uint32_t*>(a.shadow + shadow_hdr_offset(a.mode, a.vocab, a.K)), x, scale, k.sums,
                                    k.band_best, a.K, a.M, pad32(a.M), k.bands}));
    };
    if (a.mode == Shadow::q2) go.template operator()<true>();
    else go.template operator()<false>();
}
inline void launch_shadow_select(sycl::queue& q, const ShadowWork& k, int keep) {
    prof_emit(q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint32_t, 1> hist(256, h);
        sycl::local_accessor<uint64_t, 1> kept(kShadowMaxKeep, h);
        h.parallel_for(sycl::nd_range<1>(size_t(k.M) * ShadowSelectKernel::WG, ShadowSelectKernel::WG),
                       ShadowSelectKernel{k.band_best, k.seen, k.ranked, k.bands, keep, hist, kept});
    }));
    prof_emit(q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint32_t, 1> bits(size_t(k.bands + 31) / 32, h), hist(256, h);
        h.parallel_for(sycl::nd_range<1>(ShadowCompactKernel::WG, ShadowCompactKernel::WG), ShadowCompactKernel{k, bits, hist});
    }));
}
inline void launch_shadow_merge(sycl::queue& q, const Df2ShadowArgs& a, const ShadowWork& k) {
    prof_emit(q.submit([&](sycl::handler& h) {
        const int groups = k.slots / 4;
        sycl::local_accessor<uint16_t, 1> heads(sycl::range<1>(size_t(groups)), h);
        h.parallel_for(sycl::nd_range<1>(size_t(a.M) * Df2HeadTopKMergeKernel::WG, Df2HeadTopKMergeKernel::WG),
                       Df2HeadTopKMergeKernel{k.partials, a.cand_out, a.counts_out, a.M, groups, heads, k.out_k});
    }));
}
template <class Q = Q5>
inline void launch_shadow_rescore(sycl::queue& q, const Df2ShadowArgs& a, const ShadowWork& k) {
    Args gemm{};
    gemm.w0 = a.w;
    gemm.K = a.K;
    gemm.M = a.M;
    gemm.x = static_cast<const int8_t*>(a.act_scratch);
    gemm.scale = reinterpret_cast<const float*>(gemm.x + size_t(a.M) * a.K);
    gemm.pad = pad32(a.M);
    using Kr = ShadowRescoreKernel<Q>;
    prof_emit(q.parallel_for(sycl::nd_range<1>(size_t(k.slots), Kr::WG),
                             Kr{{{}, gemm, k.selected, k.partials, k.slots, 0, nullptr, nullptr, nullptr, k.out_k}}));
    launch_shadow_merge(q, a, k);
}
// Q: the format of a.w. The host waits for nothing: the number of bands stays on the device. False: nothing was submitted.
template <class Q>
[[nodiscard]] inline bool try_df2_shadow_topk(sycl::queue& q, const Df2ShadowArgs& a, ShadowSrc src) {
    if (!q.is_in_order() || a.src != src || !df2_shadow_ok(a)) return false;
    const ShadowWork k = shadow_work(a.logits_buf, a.bands(), a.K, a.M, a.most(), a.out_k);
    launch_quant(q, a.x, a.act_scratch, a.M, a.K);
    launch_shadow_scan(q, a, k);
    launch_shadow_select(q, k, a.keep);
    launch_shadow_rescore<Q>(q, a, k);
    return true;
}
// The candidates of try_df2_head_topk() over the whole vocabulary, but for the bands that the shadow misses.
[[nodiscard]] inline bool try_df2_shadow_head_topk(sycl::queue& q, const Df2ShadowArgs& a) {
    return try_df2_shadow_topk<Q5>(q, a, ShadowSrc::q5k_kq);
}

// What the rounded rows in the graph's prefill_packed belong to. i8fast and the BF16 kernels write there too and only know
// ScratchUse::int8, so a launch from here leaves an address in it that is no activation buffer: run_int8() then finds another
// x, and reuse_bf16() an int8 launch, and both pack again. Whichever of them ran last also replaced that address, which is
// how rows() notices. p32: which of the two layouts.
struct ScratchTag {
    const float* x = nullptr;
    int M = 0, K = 0;
    bool p32 = false;
    bool holds(const i8fast::ScratchUse& use, const float* src, int rows, int k, bool is_p32 = false) const noexcept {
        return use.int8.x == reinterpret_cast<const float*>(this) && x && src && x == src && M == rows && K == k && p32 == is_p32;
    }
    void set(i8fast::ScratchUse& use, const float* src, int rows, int k, bool is_p32 = false) noexcept {
        x = src, M = rows, K = k, p32 = is_p32;
        use.int8 = {reinterpret_cast<const float*>(this), rows, k, i8fast::Mode::p256};
    }
};

#endif   // B70_MUSE_KQ_NO_INT8_LAUNCH
} // namespace b70::muse::kq
#endif
