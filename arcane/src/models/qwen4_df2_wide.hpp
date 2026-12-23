#pragma once
// Wave-27A (#632): Q4_0_P trunk projections of the Qwen4 DFlash-2 drafter for 9+ rows (several slots in one step).
// Each 16 x 16 weight tile is decoded once and multiplied with up to four 8-row activation subtiles. The K splits, the
// order inside a split and the ascending sum over splits are those of the M <= 8 DPAS kernels, so every row gets the bits
// that EsimdQ40PDpasKernel / GateUpSiluK give it alone: a slot's rows never depend on the other slots.
// B70_QWEN4_DF2_WIDE_DPAS=0 = the grouped <= 8-row launches. The caller keeps Lossless on those too.
// Wave-27B: the planar Q8_0_P LM head for 9+ rows (WideQ8PK), with the bits of Q8PBatchEsimdKernel<8>. Card 4, 40,960
// weight rows, cold: 1.8-1.9x at 16 to 56 rows. B70_QWEN4_DF2_WIDE_LMHEAD=0 = the <= 8-row tiles.
#include "qwen4_df2_fast.hpp"

namespace b70::qdf2_wide {

inline bool enabled() {
    static const bool v = ::b70::env_flag("B70_QWEN4_DF2_WIDE_DPAS", true);
    return v;
}

inline bool lmhead_enabled() {
    static const bool v = ::b70::env_flag("B70_QWEN4_DF2_WIDE_LMHEAD", true);
    return v;
}

#ifndef B70_XE_LPG

namespace es  = sycl::ext::intel::esimd;
namespace esx = sycl::ext::intel::experimental::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;

inline constexpr int MAX_ROWS = 32;

// SUB: 8-row activation subtiles (rows past M are zero-filled by the 2D load and never stored).
// WG threads times SPT K splits each = the split count of the M <= 8 kernel for this shape.
// GU: the thread owns 16 gate columns and the 16 matching up columns, and the group stores silu(gate) * up.
template <int SUB, int WG, int SPT, bool GU>
struct WideQ40PK {
    static constexpr int NP = GU ? 2 : 1, SPLITS = WG * SPT;
    static constexpr uint32_t ROW = 64, SPLIT = SUB * 8 * ROW, TILE = SPLITS * SPLIT;   // SLM bytes: [tile][split][row]
    static_assert(SUB >= 1 && SUB <= 4 && NP * TILE <= 64 * 1024);
    const uint32_t* q_pack;   // [K/8][N]
    const uint16_t* d_pack;   // [K/32][N] FP16
    const float* X;           // [M][K]
    float* Y;                 // [M][N], or act [M][N/2] when GU
    int N, K, M;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }

    static ESIMD_INLINE es::simd<float, 16> sum_splits(uint32_t base) SYCL_ESIMD_FUNCTION {
        es::simd<float, 16> s = es::slm_block_load<float, 16>(base);
#pragma unroll
        for (int t = 1; t < SPLITS; ++t) s += es::slm_block_load<float, 16>(base + static_cast<uint32_t>(t) * SPLIT);
        return s;
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        using hf = sycl::half;
        es::slm_init<NP * TILE>();
        const size_t c0 = it.get_group(0) * 16, n = static_cast<size_t>(N);
        const int tid = static_cast<int>(it.get_local_id(0));
        const unsigned xw = static_cast<unsigned>(K) * 4u - 1u, xh = static_cast<unsigned>(M) - 1u;
        const int per = K / 64 / SPLITS;                      // 64-K units of a split
        size_t n0[NP];
        n0[0] = c0;
        if constexpr (GU) n0[1] = c0 + n / 2;
        for (int sp = tid * SPT; sp < tid * SPT + SPT; ++sp) {
            es::simd<float, 128> acc[NP * SUB];
#pragma unroll
            for (int i = 0; i < NP * SUB; ++i) acc[i] = 0.0f;
            for (int u = sp * per; u < sp * per + per; ++u) {
                es::simd<uint16_t, 16> dw[NP * 2];
#pragma unroll
                for (int p = 0; p < NP; ++p) {
                    dw[p * 2] = es::block_load<uint16_t, 16>(d_pack + size_t(u) * 2 * n + n0[p]);
                    dw[p * 2 + 1] = es::block_load<uint16_t, 16>(d_pack + (size_t(u) * 2 + 1) * n + n0[p]);
                }
#pragma unroll
                for (int g = 0; g < 4; ++g) {
                    const size_t r = size_t(u) * 8 + size_t(g) * 2;
                    es::simd<uint32_t, 16> q0[NP], q1[NP];
#pragma unroll
                    for (int p = 0; p < NP; ++p) {
                        q0[p] = ::b70::qdf2_fast::load_weights<16>(q_pack + r * n + n0[p]);
                        q1[p] = ::b70::qdf2_fast::load_weights<16>(q_pack + (r + 1) * n + n0[p]);
                    }
                    es::simd<hf, 128> a[SUB];
#pragma unroll
                    for (int s = 0; s < SUB; ++s) {
                        const es::simd<float, 128> xf =
                            esx::lsc_load_2d<float, 16, 8, 1, false, false>(X, xw, xh, xw, static_cast<int>(r * 8), s * 8);
                        a[s] = es::simd<hf, 128>(es::min(es::max(xf, -65504.0f), 65504.0f));
                    }
#pragma unroll
                    for (int p = 0; p < NP; ++p) {
                        const es::simd<hf, 16> df = dw[p * 2 + (g >> 1)].template bit_cast_view<hf>();
                        es::simd<hf, 32> d2;
                        d2.template select<16, 2>(0) = df;
                        d2.template select<16, 2>(1) = df;
                        es::simd<hf, 256> b;
                        ::b70::q40p_dpas_m8::unpack_q40p_vnni_f16(q0[p], q1[p], d2, b);
#pragma unroll
                        for (int s = 0; s < SUB; ++s) acc[p * SUB + s] = xmx::dpas<8, 8, float>(acc[p * SUB + s], b, a[s]);
                    }
                }
            }
#pragma unroll
            for (int p = 0; p < NP; ++p)
#pragma unroll
                for (int s = 0; s < SUB; ++s) {
                    const uint32_t o = static_cast<uint32_t>(p) * TILE + static_cast<uint32_t>(sp) * SPLIT + static_cast<uint32_t>(s) * 512u;
                    es::slm_block_store<float, 64>(o, acc[p * SUB + s].template select<64, 1>(0));
                    es::slm_block_store<float, 64>(o + 256, acc[p * SUB + s].template select<64, 1>(64));
                }
        }
        es::barrier();
        for (int m = tid; m < M; m += WG) {
            const uint32_t o = static_cast<uint32_t>(m) * ROW;
            if constexpr (GU) {
                const es::simd<float, 16> gt = sum_splits(o), up = sum_splits(TILE + o);
                const es::simd<float, 16> den = 1.0f + ::b70::qdf2_fast::exp_simt<16>(-gt);
                const es::simd<float, 16> sl = es::div_ieee(gt, den);
                es::block_store<float, 16>(Y + size_t(m) * (n / 2) + c0, es::simd<float, 16>(sl * up));
            } else {
                es::block_store<float, 16>(Y + size_t(m) * n + c0, sum_splits(o));
            }
        }
    }
};

// Runs M >= 9 rows as chunks of up to MAX_ROWS; a tail of <= 8 rows takes the M <= 8 kernel of the same bits.
// gu: Y is act [M][N/2]. Returns false (nothing launched) for any other shape, alignment or queue.
inline bool launch(sycl::queue& q, const uint8_t* w, const float* X, float* Y, int N, int K, int M, bool gu) {
    namespace dp = ::b70::q40p_dpas_m8;
    // Split counts of the M <= 8 kernels: 8 for [2F][E], 16 for the N = 2048 projections.
    const bool shape = gu ? (N == 2 * qdf2::F && K == qdf2::E) : (N == 2048 && K % 1024 == 0);
    if (!shape || M < 9 || !dp::can_launch(dp::Format::q40p, q.is_in_order(), w, X, Y, N, K, 8) ||
        (reinterpret_cast<uintptr_t>(Y) & 63u) != 0u) return false;
    const auto* qp = reinterpret_cast<const uint32_t*>(w);
    const auto* sp = reinterpret_cast<const uint16_t*>(w + static_cast<size_t>(N) * static_cast<size_t>(K / 2));
    const int No = gu ? N / 2 : N;                            // output columns
    for (int off = 0; off < M;) {
        const int m = (M - off < MAX_ROWS) ? M - off : MAX_ROWS;
        const float* x = X + static_cast<size_t>(off) * static_cast<size_t>(K);
        float* y = Y + static_cast<size_t>(off) * static_cast<size_t>(No);
        auto run = [&]<int SUB>() {
            if (gu) {
                ::b70::prof_emit(q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(No / 16) * 8, 8),
                                                WideQ40PK<SUB, 8, 1, true>{qp, sp, x, y, N, K, m}));
            } else {
                ::b70::prof_emit(q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(No / 16) * 16, 16),
                                                WideQ40PK<SUB, 16, 1, false>{qp, sp, x, y, N, K, m}));
            }
        };
        if (m > 24) run.template operator()<4>();
        else if (m > 16) run.template operator()<3>();
        else if (m > 8) run.template operator()<2>();
        else if (gu) {
            using KT = ::b70::qdf2_fast::GateUpSiluK;
            ::b70::prof_emit(q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(No / 32) * KT::WG, KT::WG), KT{qp, sp, x, y, m}));
        } else {
            ::b70::prof_emit(q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(No / 16) * 16, 16),
                                            dp::EsimdQ40PDpasKernel<1, 16>{qp, sp, x, y, N, K, m}));
        }
        off += m;
    }
    return true;
}

// Y[m][r] = the row sums of Q8PBatchEsimdKernel for NR weight rows x 8 activation rows per thread. Same FP32 products and
// the same 32 running sums (one per K mod 32, K ascending) reduced in the same way, so the bits are equal. The threads of a
// work-group read the same weight rows for up to MAX_ROWS activation rows; nothing is shared through SLM.
struct WideQ8PK {
    static constexpr int NR = 4, MR = 8, WIN = 4;   // WIN: 16-column activation tiles in flight
    const uint8_t* W;    // [r][K] int8
    const uint16_t* D;   // [r][K/32] FP16
    const float* X;      // [M][K]
    float* Y;            // [M][nv]
    int nv, K, M;        // 8 <= M <= MAX_ROWS

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        const int r = static_cast<int>(it.get_global_id(0)) * NR, own = static_cast<int>(it.get_global_id(1)) * MR;
        if (own >= M) return;
        const int m0 = own + MR <= M ? own : M - MR;   // a short last tile reruns rows of its neighbour, without storing them
        const int nb = K / 32;
        const uint8_t* w = W + static_cast<size_t>(r) * static_cast<size_t>(K);
        const uint16_t* d = D + static_cast<size_t>(r) * static_cast<size_t>(nb);
        const unsigned p = static_cast<unsigned>(K) * 4u - 1u, xh = static_cast<unsigned>(M) - 1u;
        es::simd<float, 128> acc[NR * 2], xf[WIN];     // [8 rows][16 columns]; acc[n * 2 + half]
#pragma unroll
        for (int i = 0; i < NR * 2; ++i) acc[i] = 0.0f;
#pragma unroll
        for (int i = 0; i < WIN; ++i) xf[i] = esx::lsc_load_2d<float, 16, 8, 1, false, false>(X, p, xh, p, i * 16, m0);
#pragma unroll 1
        for (int b0 = 0; b0 < nb; b0 += 4) {
            es::simd<float, 4> df[NR];
            es::simd<uint32_t, 32> qw[NR];
#pragma unroll
            for (int n = 0; n < NR; ++n) {
                qw[n] = es::block_load<uint32_t, 32>(reinterpret_cast<const uint32_t*>(w + n * K + b0 * 32),
                                                     es::properties{es::alignment<16>});
                es::simd<uint32_t, 2> u = es::block_load<uint32_t, 2>(reinterpret_cast<const uint32_t*>(d + n * nb + b0),
                                                                      es::properties{es::alignment<4>});
                df[n] = es::simd<sycl::half, 4>(u.bit_cast_view<sycl::half>());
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
                // The last WIN tiles lie past column K: they load as zero and are never used.
                xf[t % WIN] = esx::lsc_load_2d<float, 16, 8, 1, false, false>(X, p, xh, p, b0 * 32 + (t + WIN) * 16, m0);
            }
        }
#pragma unroll
        for (int m = 0; m < MR; ++m) {
            es::simd<float, NR> y;
#pragma unroll
            for (int n = 0; n < NR; ++n) {
                es::simd<float, 32> a;
                a.template select<16, 1>(0) = acc[n * 2].template select<16, 1>(m * 16);
                a.template select<16, 1>(16) = acc[n * 2 + 1].template select<16, 1>(m * 16);
                y[n] = es::reduce<float>(a, std::plus<>{}) + 0.0f;
            }
            if (m0 + m >= own)
                es::block_store<float, NR>(Y + static_cast<size_t>(m0 + m) * static_cast<size_t>(nv) + r, y,
                                           es::properties{es::alignment<4>});
        }
    }
};

// Weight rows [r0, r0 + cnt) of a planar Q8_0_P [N][K] head; row m lands at Y[m * q8p_row_view_n(N, K, r0)].
// Returns false (nothing launched) for M <= 8 and for any other shape, alignment or queue.
inline bool launch_q8p_rows(sycl::queue& q, const uint8_t* W, int N, int K, int r0, int cnt, const float* X, float* Y, int M) {
    const int nv = ::b70::qdf2::q8p_row_view_n(N, K, r0);
    if (M < 9 || !q.is_in_order() || W == nullptr || X == nullptr || Y == nullptr || nv < cnt || cnt <= 0 || cnt > N - r0 ||
        (cnt % 32) != 0 || (K % 256) != 0 || (reinterpret_cast<uintptr_t>(W) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(X) & 63u) != 0u || (reinterpret_cast<uintptr_t>(Y) & 15u) != 0u) return false;
    const uint8_t* w = W + static_cast<size_t>(r0) * static_cast<size_t>(K);
    const auto* d = reinterpret_cast<const uint16_t*>(w + static_cast<size_t>(nv) * static_cast<size_t>(K));
    for (int off = 0; off < M;) {
        const int left = M - off;                      // no chunk may have fewer than MR rows
        const int m = left <= MAX_ROWS ? left : left < MAX_ROWS + WideQ8PK::MR ? MAX_ROWS - WideQ8PK::MR : MAX_ROWS;
        const size_t tiles = static_cast<size_t>((m + WideQ8PK::MR - 1) / WideQ8PK::MR);
        ::b70::prof_emit(q.parallel_for(
            sycl::nd_range<2>({static_cast<size_t>(cnt / WideQ8PK::NR), tiles}, {4, tiles}),
            WideQ8PK{w, d, X + static_cast<size_t>(off) * static_cast<size_t>(K),
                     Y + static_cast<size_t>(off) * static_cast<size_t>(nv), nv, K, m}));
        off += m;
    }
    return true;
}

#else

inline bool launch_q8p_rows(sycl::queue&, const uint8_t*, int, int, int, int, const float*, float*, int) { return false; }
inline bool launch(sycl::queue&, const uint8_t*, const float*, float*, int, int, int, bool) { return false; }

#endif  // !B70_XE_LPG

}  // namespace b70::qdf2_wide
