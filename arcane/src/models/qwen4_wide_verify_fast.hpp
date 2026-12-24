#pragma once
// Wave-27C: planar Q8_0_P target projections for the 9..64 rows of a multi-slot verify step.
// VerifyScope keeps every row on the bits of a serial M = 1 step, so the shared launchers read the weights again for every
// 8 rows. These kernels read them once per 32 rows. Each keeps the FP32 products, the running sums and the order of the
// final additions of the M = 1 kernel of its shape, so a row's bits depend on neither M nor the other rows:
//   launch_dense   N >= 4096, K >= 1024  32 sums per weight row (GemvQ8PEsimdKernel): qdf2_wide::WideQ8PK
//                  N 257..512, K = 2048  the same in four K splits (GemvKParQ8PEsimdKernel<4>): QSA k and v
//                  N = 2048, K = 4096    (16+ rows) 16 sums of 4-term dots (GemvMRKernel<GGML_Q8_0_P>): GDN and QSA output
//   launch_hc_down [256 + 4][8192] in eight K splits, / 4, SiLU (HcDownInjectQ8PFastKernel)
//   launch_hc_up   [4 * 2048][256], sigmoid gates, mean of the four streams (hcup_w8f::paired_rows)
// The caller keeps Lossless and M <= 8 on the shared launchers. B70_QWEN4_WIDE_VERIFY_FAST=0 = those for every M.
#include "platform.hpp"
#include "qwen4_df2_wide.hpp"

#include <cstddef>
#include <cstdint>

namespace b70::qwen4_wv {

inline constexpr int kMinRows = 9, kMaxRows = 64;

inline bool enabled() {
#ifndef B70_XE_LPG
    // Without the ESIMD decode kernels an M = 1 step has other bits.
    static const bool on = ::b70::env_flag("B70_QWEN4_WIDE_VERIFY_FAST", true) && ::b70::env_flag("B70_ESIMD_DECODE", true);
    return on;
#else
    return false;
#endif
}

#ifndef B70_XE_LPG

namespace es  = sycl::ext::intel::esimd;
namespace esx = sycl::ext::intel::experimental::esimd;

inline constexpr int kTeam = 32;   // rows of one launch, as in qdf2_wide

struct Grf128 {
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }
};

template <int N>
SYCL_ESIMD_FUNCTION inline es::simd<uint32_t, N> load_w(const uint8_t* p) {
    return es::block_load<uint32_t, N>(reinterpret_cast<const uint32_t*>(p), es::properties{es::alignment<16>});
}
template <int N>
SYCL_ESIMD_FUNCTION inline es::simd<float, N> load_d(const uint16_t* p) {
    es::simd<uint32_t, N / 2> u = es::block_load<uint32_t, N / 2>(reinterpret_cast<const uint32_t*>(p), es::properties{es::alignment<4>});
    return es::simd<sycl::half, N>(u.template bit_cast_view<sycl::half>());
}

// KS K splits of 32 running sums each, partial sums added in ascending order. Four weight rows x 8 activation rows per
// thread. A group is T weight tiles x KS threads on one 8-row tile, so that its activations stay in L1. HC: / 4, then SiLU into Y [M][256], or the inject rows as they are.
template <int KS, bool HC, int T>
struct SplitK : Grf128 {
    static constexpr int NR = 4, MR = 8, WIN = 4;
    static constexpr uint32_t SLOT = NR * MR * 4;
    const uint8_t* W;    // [N][K] int8
    const uint16_t* D;   // [N][K/32] FP16
    const float* X;      // [M][K]
    float* Y;            // [M][N], HC: [M][256]
    float* inject;       // HC: [M][4]
    int N, K, M;         // 8 <= M <= kTeam

    SplitK(const uint8_t* w, const uint16_t* d, const float* x, float* y, float* inj, int n, int k, int m)
        : W(w), D(d), X(x), Y(y), inject(inj), N(n), K(k), M(m) {}

    SYCL_ESIMD_FUNCTION void store_partial(int lid, int ks, int r, int m0) const {
        const int nb = K / 32, per = nb / KS, b1 = ks * per + per;
        const uint8_t* w = W + static_cast<size_t>(r) * static_cast<size_t>(K);
        const uint16_t* d = D + static_cast<size_t>(r) * static_cast<size_t>(nb);
        const unsigned p = static_cast<unsigned>(K) * 4u - 1u, xh = static_cast<unsigned>(M) - 1u;
        es::simd<float, 128> acc[NR * 2], xf[WIN];     // [8 rows][16 columns]; acc[n * 2 + half]
#pragma unroll
        for (int i = 0; i < NR * 2; ++i) acc[i] = 0.0f;
#pragma unroll
        for (int i = 0; i < WIN; ++i)
            xf[i] = esx::lsc_load_2d<float, 16, 8, 1, false, false>(X, p, xh, p, ks * per * 32 + i * 16, m0);
#pragma unroll 1
        for (int b0 = ks * per; b0 < b1; b0 += 4) {
            es::simd<float, 4> df[NR];
            es::simd<uint32_t, 32> qw[NR];
#pragma unroll
            for (int n = 0; n < NR; ++n) {
                qw[n] = load_w<32>(w + n * K + b0 * 32);
                df[n] = load_d<4>(d + n * nb + b0);
            }
#pragma unroll
            for (int t = 0; t < 8; ++t) {
#pragma unroll
                for (int n = 0; n < NR; ++n) {
                    const float dj = df[n][t / 2];
                    const es::simd<float, 16> wf =
                        es::simd<float, 16>(qw[n].template bit_cast_view<int8_t>().template select<16, 1>(t * 16)) * dj;
#pragma unroll
                    for (int m = 0; m < MR; ++m)
                        acc[n * 2 + t % 2].template select<16, 1>(m * 16) += wf * xf[t % WIN].template select<16, 1>(m * 16);
                }
                // The last WIN tiles belong to the next split: loaded, never used.
                xf[t % WIN] = esx::lsc_load_2d<float, 16, 8, 1, false, false>(X, p, xh, p, b0 * 32 + (t + WIN) * 16, m0);
            }
        }
        es::simd<float, NR * MR> part;                 // [8 rows][4 weight rows]
#pragma unroll
        for (int n = 0; n < NR; ++n)
#pragma unroll
            for (int m = 0; m < MR; ++m) {
                es::simd<float, 32> a;
                a.template select<16, 1>(0) = acc[n * 2].template select<16, 1>(m * 16);
                a.template select<16, 1>(16) = acc[n * 2 + 1].template select<16, 1>(m * 16);
                part[m * NR + n] = es::reduce<float>(a, std::plus<>{});
            }
        es::slm_block_store<float, NR * MR>(static_cast<uint32_t>(lid) * SLOT, part);
    }

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<T * KS * SLOT>();
        const int lid = static_cast<int>(it.get_local_id(1)), ks = lid % KS;
        const int r = (static_cast<int>(it.get_group(1)) * T + lid / KS) * NR, own = static_cast<int>(it.get_group(0)) * MR;
        const int m0 = own + MR <= M ? own : M - MR;   // a short last tile reruns rows of its neighbour
        if (r < N) store_partial(lid, ks, r, m0);
        es::barrier();  // The last group may have unused weight tiles.
        if (r >= N || ks != 0) return;
        es::simd<float, NR * MR> y = es::slm_block_load<float, NR * MR>(static_cast<uint32_t>(lid) * SLOT);
#pragma unroll
        for (int t = 1; t < KS; ++t) y += es::slm_block_load<float, NR * MR>(static_cast<uint32_t>(lid + t) * SLOT);
        float* out = Y + r;
        int stride = N;
        if constexpr (HC) {
            y *= 0.25f;
            if (r < 256) {
                const es::simd<float, NR * MR> den = 1.0f + es::exp(-y);
                y = y / den;
                stride = 256;
            } else {
                out = inject;
                stride = 4;
            }
        }
#pragma unroll
        for (int m = 0; m < MR; ++m)
            if (m0 + m >= own)
                es::block_store<float, NR>(out + static_cast<size_t>(m0 + m) * static_cast<size_t>(stride),
                                           y.template select<NR, 1>(m * NR), es::properties{es::alignment<4>});
    }
};

// 16 running sums per weight row: sum l takes acc = fma(d, w0 x0 + w1 x1 + w2 x2 + w3 x3, acc) at K = 64 i + 4 l, which is
// lane l of the SIMD16 kernel. A scale block of 32 columns feeds sums 0..7 or 8..15, so the running sums of a block are
// [columns 0..15 | 16..31][8 rows][4 sums], the order in which two unzip steps leave the terms of a 2D load.
struct Dot4 : Grf128 {
    static constexpr int NR = 4, MR = 8;
    const uint8_t* W;    // [N][K] int8
    const uint16_t* D;   // [N][K/32] FP16
    const float* X;      // [M][K]
    float* Y;            // [M][N]
    int N, K, M;         // M >= 8

    Dot4(const uint8_t* w, const uint16_t* d, const float* x, float* y, int n, int k, int m)
        : W(w), D(d), X(x), Y(y), N(n), K(k), M(m) {}

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        using v16 = es::simd<float, 16>;
        const int r = static_cast<int>(it.get_global_id(1)) * NR, own = static_cast<int>(it.get_global_id(0)) * MR;
        const int m0 = own + MR <= M ? own : M - MR;   // a short last tile reruns rows of its neighbour
        const int nb = K / 32;
        const uint8_t* w = W + static_cast<size_t>(r) * static_cast<size_t>(K);
        const uint16_t* d = D + static_cast<size_t>(r) * static_cast<size_t>(nb);
        const unsigned p = static_cast<unsigned>(K) * 4u - 1u, xh = static_cast<unsigned>(M) - 1u;
        es::simd<float, 64> acc[NR * 2];               // [n * 2 + (sums 8..15)]
#pragma unroll
        for (int i = 0; i < NR * 2; ++i) acc[i] = 0.0f;
        es::simd<float, 256> next;
        next.template select<128, 1>(0) = esx::lsc_load_2d<float, 16, 8, 1, false, false>(X, p, xh, p, 0, m0);
        next.template select<128, 1>(128) = esx::lsc_load_2d<float, 16, 8, 1, false, false>(X, p, xh, p, 16, m0);
#pragma unroll 1
        for (int b0 = 0; b0 < nb; b0 += 4) {
            es::simd<float, 4> df[NR];
            es::simd<uint32_t, 32> qw[NR];
#pragma unroll
            for (int n = 0; n < NR; ++n) {
                qw[n] = load_w<32>(w + n * K + b0 * 32);
                df[n] = load_d<4>(d + n * nb + b0);
            }
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                es::simd<float, 256> x;                // terms 0, 2, 1, 3
                {
                    es::simd<float, 256> u;
                    u.template select<128, 1>(0) = next.template select<128, 2>(0);
                    u.template select<128, 1>(128) = next.template select<128, 2>(1);
                    x.template select<64, 1>(0) = u.template select<64, 2>(0);
                    x.template select<64, 1>(64) = u.template select<64, 2>(1);
                    x.template select<64, 1>(128) = u.template select<64, 2>(128);
                    x.template select<64, 1>(192) = u.template select<64, 2>(129);
                }
                next.template select<128, 1>(0) = esx::lsc_load_2d<float, 16, 8, 1, false, false>(X, p, xh, p, (b0 + t + 1) * 32, m0);
                next.template select<128, 1>(128) = esx::lsc_load_2d<float, 16, 8, 1, false, false>(X, p, xh, p, (b0 + t + 1) * 32 + 16, m0);
#pragma unroll
                for (int n = 0; n < NR; ++n) {
                    es::simd<float, 32> wf = qw[n].template bit_cast_view<int8_t>().template select<32, 1>(t * 32);
                    const float dj = df[n][t];
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        v16 wt[4];
#pragma unroll
                        for (int j = 0; j < 4; ++j) wt[j] = es::simd<float, 4>(wf.template select<4, 4>(h * 16 + j)).template replicate<4>();
#pragma unroll
                        for (int g = 0; g < 2; ++g) {  // four rows of four sums
                            const int o = h * 32 + g * 16;
                            v16 v = wt[0] * x.template select<16, 1>(o);
                            v = esx::fma<float, 16>(wt[1], x.template select<16, 1>(128 + o), v);
                            v = esx::fma<float, 16>(wt[2], x.template select<16, 1>(64 + o), v);
                            v = esx::fma<float, 16>(wt[3], x.template select<16, 1>(192 + o), v);
                            const v16 a = acc[n * 2 + t % 2].template select<16, 1>(o);
                            acc[n * 2 + t % 2].template select<16, 1>(o) = esx::fma<float, 16>(v, v16(dj), a);
                        }
                    }
                }
            }
        }
        es::simd<float, NR * MR> y;                    // [8 rows][4 weight rows]
#pragma unroll
        for (int n = 0; n < NR; ++n) {                 // the tree of a SIMD16 reduction: sums l and l + 8, then + 4, + 2, + 1
            es::simd<float, 64> a8 = acc[n * 2] + acc[n * 2 + 1];
            es::simd<float, 32> a4 = es::simd<float, 32>(a8.template select<32, 1>(0)) + es::simd<float, 32>(a8.template select<32, 1>(32));
#pragma unroll
            for (int m = 0; m < MR; ++m) y[m * NR + n] = es::reduce<float>(es::simd<float, 4>(a4.template select<4, 1>(m * 4)), std::plus<>{});
        }
#pragma unroll
        for (int m = 0; m < MR; ++m)
            if (m0 + m >= own)
                es::block_store<float, NR>(Y + static_cast<size_t>(m0 + m) * static_cast<size_t>(N) + r,
                                           y.template select<NR, 1>(m * NR), es::properties{es::alignment<4>});
    }
};

// cur[m][e] = mean over s of xn[m][s][e] * sigmoid(lo[m] . up[s * 2048 + e]). Four outputs x four rows per thread, so the
// 256 columns of lo are read once for four weight rows. Blocks 0..3 and 4..7 have their own 32 sums, added at the end;
// sums 0..15 are finished before sums 16..31 start, which keeps the kernel inside 128 registers.
struct HcUp : Grf128 {
    static constexpr int NR = 4, MR = 4, E = 2048;
    const uint8_t* W;    // [8192][256] int8, then [8192][8] FP16
    const float* lo;     // [M][256]
    const float* xn;     // [M][8192]
    float* cur;          // [M][2048]
    int M;

    HcUp(const uint8_t* w, const float* l, const float* x, float* c, int m) : W(w), lo(l), xn(x), cur(c), M(m) {}

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        const int e = static_cast<int>(it.get_global_id(0)) * NR, m0 = static_cast<int>(it.get_global_id(1)) * MR;
        const auto* D = reinterpret_cast<const uint16_t*>(W + size_t(4 * E) * 256u);
        const unsigned mh = static_cast<unsigned>(M) - 1u, lp = 256u * 4u - 1u;
        es::simd<float, NR * MR> sum = 0.0f;           // [4 rows][4 outputs]
#pragma unroll 1
        for (int s = 0; s < 4; ++s) {
            const size_t row = static_cast<size_t>(s) * E + static_cast<size_t>(e);
            es::simd<float, NR * MR> xs;
#pragma unroll
            for (int m = 0; m < MR; ++m) {             // rows past M repeat the last one and are not stored
                const int mm = m0 + m < M ? m0 + m : M - 1;
                xs.template select<NR, 1>(m * NR) = es::block_load<float, NR>(xn + static_cast<size_t>(mm) * (4 * E) + row, es::properties{es::alignment<4>});
            }
            const es::simd<float, 32> df = load_d<32>(D + row * 8);
            es::simd<uint32_t, 64> qw[NR];
#pragma unroll
            for (int n = 0; n < NR; ++n) {
                qw[n].template select<32, 1>(0) = load_w<32>(W + (row + n) * 256u);
                qw[n].template select<32, 1>(32) = load_w<32>(W + (row + n) * 256u + 128u);
            }
            es::simd<float, 64> half[NR];              // [4 rows][16 sums]: sums 0..15, then + sums 16..31
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                es::simd<float, 64> xf[4], acc[NR];
#pragma unroll
                for (int g = 0; g < 2; ++g) {
#pragma unroll
                    for (int b = 0; b < 4; ++b)
                        xf[b] = esx::lsc_load_2d<float, 16, MR, 1, false, false>(lo, lp, mh, lp, ((g * 4 + b) * 2 + h) * 16, m0);
#pragma unroll
                    for (int n = 0; n < NR; ++n) {
                        es::simd<float, 64> a;
#pragma unroll
                        for (int b = 1; b < 4; ++b) {
                            const es::simd<float, 16> wf = es::simd<float, 16>(qw[n].template bit_cast_view<int8_t>().template select<16, 1>(((g * 4 + b) * 2 + h) * 16)) *
                                                           float(df[n * 8 + g * 4 + b]);
                            es::simd<float, 16> w0;
                            if (b == 1) w0 = es::simd<float, 16>(qw[n].template bit_cast_view<int8_t>().template select<16, 1>((g * 8 + h) * 16)) * float(df[n * 8 + g * 4]);
#pragma unroll
                            for (int m = 0; m < MR; ++m) {
                                es::simd<float, 16> x = xf[b].template select<16, 1>(m * 16);
                                if (b == 1) {          // of the first two products the compiler fuses the first one
                                    const es::simd<float, 16> p1 = wf * x, x0 = xf[0].template select<16, 1>(m * 16);
                                    a.template select<16, 1>(m * 16) = esx::fma<float, 16>(w0, x0, p1);
                                } else {
                                    const es::simd<float, 16> v = a.template select<16, 1>(m * 16);
                                    a.template select<16, 1>(m * 16) = esx::fma<float, 16>(wf, x, v);
                                }
                            }
                        }
                        if (g == 0) acc[n] = a;
                        else        acc[n] += a;
                    }
                }
#pragma unroll
                for (int n = 0; n < NR; ++n)
                    if (h == 0) half[n] = acc[n];
                    else        half[n] += acc[n];
            }
            es::simd<float, NR * MR> gv;
#pragma unroll
            for (int n = 0; n < NR; ++n)
#pragma unroll
                for (int m = 0; m < MR; ++m) gv[m * NR + n] = es::reduce<float>(es::simd<float, 16>(half[n].template select<16, 1>(m * 16)), std::plus<>{});
            const es::simd<float, NR * MR> den = 1.0f + es::exp(-gv);
            const es::simd<float, NR * MR> sg = 1.0f / den;
            if (s == 0) sum = xs * sg;
            else        sum = esx::fma<float, NR * MR>(xs, sg, sum);
        }
        sum *= 0.25f;
#pragma unroll
        for (int m = 0; m < MR; ++m)
            if (m0 + m < M)
                es::block_store<float, NR>(cur + static_cast<size_t>(m0 + m) * E + e, sum.template select<NR, 1>(m * NR), es::properties{es::alignment<4>});
    }
};

// fn(first row, rows) for chunks of 8..kTeam rows.
template <class Fn>
inline void for_teams(int M, Fn&& fn) {
    for (int off = 0; off < M;) {
        const int left = M - off;
        const int m = left <= kTeam ? left : left < kTeam + 8 ? kTeam - 8 : kTeam;
        fn(static_cast<size_t>(off), m);
        off += m;
    }
}

inline bool a64(const void* p) { return p != nullptr && (reinterpret_cast<uintptr_t>(p) & 63u) == 0u; }
inline bool rows_ok(const sycl::queue& q, int M) { return M >= kMinRows && M <= kMaxRows && q.is_in_order(); }

template <int KS, bool HC, int T>
inline void launch_split(sycl::queue& q, const uint8_t* W, const uint16_t* D, const float* x, float* y, float* inject, int N, int K, int m) {
    using KT = SplitK<KS, HC, T>;
    const size_t groups = static_cast<size_t>((N / KT::NR + T - 1) / T), tiles = static_cast<size_t>((m + KT::MR - 1) / KT::MR);
    ::b70::prof_emit(q.parallel_for(sycl::nd_range<2>({tiles, groups * (KS * T)}, {1, KS * T}), KT(W, D, x, y, inject, N, K, m)));
}

// Y [M][N] = X [M][K] . W^T for a planar Q8_0_P W. False: nothing was launched.
inline bool launch_dense(sycl::queue& q, const uint8_t* W, const float* X, float* Y, int N, int K, int M) {
    if (!rows_ok(q, M) || !a64(W) || !a64(X) || !a64(Y)) return false;
    if (N >= 4096 && K >= 1024) return ::b70::qdf2_wide::launch_q8p_rows(q, W, N, K, 0, N, X, Y, M);
    const auto* D = reinterpret_cast<const uint16_t*>(W + static_cast<size_t>(N) * static_cast<size_t>(K));
    const bool split = N > 256 && N <= 512 && N % 16 == 0 && K == 2048;
    const bool dot4 = N == 2048 && K == 4096 && M >= 16;   // 0.86-0.98x at 9..14 rows
    if (!split && !dot4) return false;
    for_teams(M, [&](size_t off, int m) {
        const float* x = X + off * static_cast<size_t>(K);
        float* y = Y + off * static_cast<size_t>(N);
        if (split) {
            launch_split<4, false, 8>(q, W, D, x, y, nullptr, N, K, m);
        } else {
            const size_t tiles = static_cast<size_t>((m + Dot4::MR - 1) / Dot4::MR);
            ::b70::prof_emit(q.parallel_for(sycl::nd_range<2>({tiles, static_cast<size_t>(N / Dot4::NR)}, {1, 16}), Dot4(W, D, x, y, N, K, m)));
        }
    });
    return true;
}

// lo [M][256] = SiLU(Xn . down^T / 4) and, with inject, inject [M][4] = the last four rows / 4. W: Q8_0_P [256 or 260][8192].
inline bool launch_hc_down(sycl::queue& q, const uint8_t* W, int N, const float* xn, float* lo, float* inject, int M) {
    if (!rows_ok(q, M) || N != (inject ? 260 : 256) || !a64(W) || !a64(xn) || !a64(lo) ||
        (reinterpret_cast<uintptr_t>(inject) & 15u) != 0u) return false;
    const auto* D = reinterpret_cast<const uint16_t*>(W + static_cast<size_t>(N) * 8192u);
    for_teams(M, [&](size_t off, int m) {
        launch_split<8, true, 5>(q, W, D, xn + off * 8192u, lo + off * 256u, inject ? inject + off * 4u : nullptr, N, 8192, m);
    });
    return true;
}

// W: Q8_0_P [8192][256].
inline bool launch_hc_up(sycl::queue& q, const uint8_t* W, const float* lo, const float* xn, float* cur, int M) {
    if (!rows_ok(q, M) || !a64(W) || !a64(lo) || !a64(xn) || !a64(cur)) return false;
    // 16 or 32 rows: 24 would be one and a half waves of threads (0.81x).
    for (int off = 0; off < M;) {
        const int left = M - off, cap = left > 24 ? 32 : 16, m = left < cap ? left : cap;
        const size_t tiles = static_cast<size_t>((m + HcUp::MR - 1) / HcUp::MR), o = static_cast<size_t>(off);
        ::b70::prof_emit(q.parallel_for(sycl::nd_range<2>({static_cast<size_t>(HcUp::E / HcUp::NR), tiles}, {4, tiles}),
                                        HcUp(W, lo + o * 256u, xn + o * 8192u, cur + o * 2048u, m)));
        off += m;
    }
    return true;
}

#else

inline bool launch_dense(sycl::queue&, const uint8_t*, const float*, float*, int, int, int) { return false; }
inline bool launch_hc_down(sycl::queue&, const uint8_t*, int, const float*, float*, float*, int) { return false; }
inline bool launch_hc_up(sycl::queue&, const uint8_t*, const float*, const float*, float*, int) { return false; }

#endif  // !B70_XE_LPG

}  // namespace b70::qwen4_wv
