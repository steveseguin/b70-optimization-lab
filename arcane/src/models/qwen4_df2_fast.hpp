#pragma once
// Wave-25Z: fused launches for the native Qwen4 DFlash-2 drafter (df2_trunk, df2_inject).
// Every kernel reproduces the bits of the launches it replaces: the same K splits, the same accumulation order inside a
// split and the same ascending partial sums. Only the work split over threads and the launch count differ.
// B70_QWEN4_DF2_FAST=0 = old dispatch.
#include "qwen4_dflash2_host.hpp"
#include "device.hpp"
#include "platform.hpp"

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#ifndef B70_XE_LPG
#include "xe2_q40p_dpas_m8.hpp"
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/esimd/math.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#endif

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>

namespace b70::qdf2_fast {

inline bool enabled() {
    static const bool v = ::b70::env_flag("B70_QWEN4_DF2_FAST", true);
    return v;
}

#ifndef B70_XE_LPG

namespace es  = sycl::ext::intel::esimd;
namespace esx = sycl::ext::intel::experimental::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
using qdf2::E;
using qdf2::F;
using qdf2::NL;
using qdf2::QD;
inline constexpr int KVS = 2 * qdf2::KVD;   // [k | v] row stride

#define QDF2F_PROPS                                                                                            \
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {                                         \
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};    \
    }

// sycl::exp of the SIMT kernels, bit for bit (es::exp is not): split x * log2(e) into an integer and a remainder.
template <int N>
ESIMD_INLINE es::simd<float, N> exp_simt(es::simd<float, N> x) SYCL_ESIMD_FUNCTION {
    const es::simd<float, N> log2e = sycl::bit_cast<float>(0x3FB8AA3Bu);
    const es::simd<float, N> ln2hi = sycl::bit_cast<float>(0xBF317200u);
    const es::simd<float, N> ln2lo = sycl::bit_cast<float>(0xB5BFBE8Eu);
    const es::simd<float, N> w = es::trunc<float>(es::simd<float, N>(x * log2e));
    const es::simd<float, N> f = esx::fma(w, ln2lo, esx::fma(w, ln2hi, x));
    es::simd<float, N> r = es::exp2(w) * es::exp2(es::simd<float, N>(f * log2e));
    r.merge(es::simd<float, N>(0.0f), x < sycl::bit_cast<float>(0xC2D20000u));
    r.merge(es::simd<float, N>(INFINITY), x > sycl::bit_cast<float>(0x42D20000u));
    return r;
}

// Weight bytes are read once per launch: keep them out of L1.
template <int N>
ESIMD_INLINE es::simd<uint32_t, N> load_weights(const uint32_t* p) SYCL_ESIMD_FUNCTION {
    return es::block_load<uint32_t, N>(p, es::properties{es::cache_hint_L1<es::cache_hint::uncached>,
                                                         es::cache_hint_L2<es::cache_hint::cached>});
}

// One 64-K unit of a planar Q4_0_P matrix for NP pairs of neighbouring 16-column tiles (EsimdQ40PDpasKernel's DPAS sequence).
template <int NP>
ESIMD_INLINE void q40p_unit(const uint32_t* q_pack, const uint16_t* d_pack, const float* X, size_t N, int K, int M, int ur,
                            const size_t (&n0)[NP], es::simd<float, 128> (&acc)[2 * NP]) SYCL_ESIMD_FUNCTION {
    using hf = sycl::half;
    const unsigned xw = static_cast<unsigned>(K) * 4u - 1u, xh = static_cast<unsigned>(M) - 1u;
    es::simd<uint16_t, 32> dw[2 * NP];           // [pair][scale row]
    es::simd<uint32_t, 32> q0[NP], q1[NP];
#pragma unroll
    for (int p = 0; p < NP; ++p) {
        dw[p * 2] = es::block_load<uint16_t, 32>(d_pack + size_t(ur) * 2 * N + n0[p]);
        dw[p * 2 + 1] = es::block_load<uint16_t, 32>(d_pack + (size_t(ur) * 2 + 1) * N + n0[p]);
        q0[p] = load_weights<32>(q_pack + size_t(ur) * 8 * N + n0[p]);
        q1[p] = load_weights<32>(q_pack + (size_t(ur) * 8 + 1) * N + n0[p]);
    }
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const size_t r = size_t(ur) * 8 + size_t(g) * 2;
        const es::simd<float, 128> xf = esx::lsc_load_2d<float, 16, 8, 1, false, false>(X, xw, xh, xw, static_cast<int>(r * 8), 0);
        es::simd<uint32_t, 32> n_q0[NP], n_q1[NP];
        if (g < 3) {
#pragma unroll
            for (int p = 0; p < NP; ++p) {
                n_q0[p] = load_weights<32>(q_pack + (r + 2) * N + n0[p]);
                n_q1[p] = load_weights<32>(q_pack + (r + 3) * N + n0[p]);
            }
        }
        const es::simd<hf, 128> a(es::min(es::max(xf, -65504.0f), 65504.0f));
#pragma unroll
        for (int nt = 0; nt < 2 * NP; ++nt) {
            const int p = nt >> 1, h = (nt & 1) * 16;
            es::simd<hf, 32> df = dw[p * 2 + (g >> 1)].template bit_cast_view<hf>();
            es::simd<hf, 32> d2;
            d2.template select<16, 2>(0) = df.template select<16, 1>(h);
            d2.template select<16, 2>(1) = df.template select<16, 1>(h);
            es::simd<hf, 256> b;
            ::b70::q40p_dpas_m8::unpack_q40p_vnni_f16(q0[p].template select<16, 1>(h), q1[p].template select<16, 1>(h), d2, b);
            acc[nt] = xmx::dpas<8, 8, float>(acc[nt], b, a);
        }
        if (g < 3) {
#pragma unroll
            for (int p = 0; p < NP; ++p) {
                q0[p] = n_q0[p];
                q1[p] = n_q1[p];
            }
        }
    }
}

// Ascending sum of SPLITS partials of one (tile, row): slots are 8 rows x 16 floats.
template <int SPLITS>
ESIMD_INLINE es::simd<float, 16> sum_splits(uint32_t tile_base, int m) SYCL_ESIMD_FUNCTION {
    es::simd<float, 16> s = es::slm_block_load<float, 16>(tile_base + static_cast<uint32_t>(m) * 64u);
#pragma unroll
    for (int t = 1; t < SPLITS; ++t)
        s += es::slm_block_load<float, 16>(tile_base + static_cast<uint32_t>(t) * 512u + static_cast<uint32_t>(m) * 64u);
    return s;
}

// gate|up projection (Q4_0_P [2F][E], 8 K splits) + act = silu(gate) * up. Replaces EsimdQ40PDpasKernel<4, 8> + SiluMulK.
// A work-group owns gate columns [n0, n0 + 32) and the matching up columns, so gu never leaves SLM.
struct GateUpSiluK {
    static constexpr int WG = 8;
    const uint32_t* q_pack;
    const uint16_t* d_pack;
    const float* X;           // [M][E]
    float* act;               // [M][F]
    int M;
    QDF2F_PROPS
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<WG * 4 * 512>();
        const size_t c0 = it.get_group(0) * 32;
        const int tid = static_cast<int>(it.get_local_id(0));
        const size_t n0[2] = {c0, c0 + F};
        es::simd<float, 128> acc[4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) acc[nt] = 0.0f;
        constexpr int per = E / 64 / WG;
        for (int u = 0; u < per; ++u) q40p_unit<2>(q_pack, d_pack, X, 2 * F, E, M, tid * per + u, n0, acc);
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const uint32_t o = static_cast<uint32_t>((nt * WG + tid) * 512);
            es::slm_block_store<float, 64>(o, acc[nt].template select<64, 1>(0));
            es::slm_block_store<float, 64>(o + 256, acc[nt].template select<64, 1>(64));
        }
        es::barrier();
        if (tid >= M) return;
        es::simd<float, 32> g, u;
        g.template select<16, 1>(0) = sum_splits<WG>(0u, tid);
        g.template select<16, 1>(16) = sum_splits<WG>(WG * 512u, tid);
        u.template select<16, 1>(0) = sum_splits<WG>(2u * WG * 512u, tid);
        u.template select<16, 1>(16) = sum_splits<WG>(3u * WG * 512u, tid);
        const es::simd<float, 32> den = 1.0f + exp_simt<32>(-g);
        const es::simd<float, 32> s = es::div_ieee(g, den);
        es::block_store<float, 32>(act + size_t(tid) * F + c0, es::simd<float, 32>(s * u));
    }
};

// q projection (Q4_0_P [QD][E], 16 K splits) and k|v projection (Q8_0_P [KVS][E], 32 K splits) in one launch.
// Replaces EsimdQ40PDpasKernel<1, 16> + EsimdQ80PDpasKernel<1, 32>: 64 groups of two q tiles, then 32 k|v tiles whose
// threads walk two K splits each. 1,536 threads, one wave.
struct QkvK {
    static constexpr int WG = 16;
    static constexpr int QG = QD / 32, KG = KVS / 16;
    const uint32_t* q_pack;
    const uint16_t* d_pack;
    const uint8_t* wkv;
    const float* X;           // [M][E]
    float* qb;                // [M][QD]
    float* kvb;               // [M][KVS]
    int M;
    QDF2F_PROPS
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        using hf = sycl::half;
        es::slm_init<32 * 512>();
        const int gi = static_cast<int>(it.get_group(0));
        const int tid = static_cast<int>(it.get_local_id(0));
        if (gi < QG) {
            const size_t c0 = size_t(gi) * 32;
            const size_t n0[1] = {c0};
            es::simd<float, 128> acc[2];
            acc[0] = 0.0f;
            acc[1] = 0.0f;
            constexpr int per = E / 64 / WG;
#pragma unroll
            for (int u = 0; u < per; ++u) q40p_unit<1>(q_pack, d_pack, X, QD, E, M, tid * per + u, n0, acc);
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const uint32_t o = static_cast<uint32_t>((nt * WG + tid) * 512);
                es::slm_block_store<float, 64>(o, acc[nt].template select<64, 1>(0));
                es::slm_block_store<float, 64>(o + 256, acc[nt].template select<64, 1>(64));
            }
            es::barrier();
            const int m = tid >> 1, nt = tid & 1;
            if (m >= M) return;
            es::block_store<float, 16>(qb + size_t(m) * QD + c0 + nt * 16,
                                       sum_splits<WG>(static_cast<uint32_t>(nt * WG * 512), m));
            return;
        }
        const int n0 = (gi - QG) * 16;
        const unsigned xw = static_cast<unsigned>(E) * 4u - 1u, xh = static_cast<unsigned>(M) - 1u;
        const uint32_t* w32 = reinterpret_cast<const uint32_t*>(wkv);
        const uint16_t* dk = reinterpret_cast<const uint16_t*>(wkv + size_t(KVS) * E);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int sp = tid * 2 + h;
            es::simd<float, 128> acc = 0.0f;
            es::simd<uint16_t, 32> dw = esx::lsc_load_2d<uint16_t, 2, 16, 1, false, false>(
                dk, E / 16 - 1, KVS - 1, E / 16 - 1, sp * 2, n0);
#pragma unroll
            for (int sb = 0; sb < 2; ++sb) {
                const int k = (sp * 2 + sb) * 32;
                es::simd<uint16_t, 16> ds = dw.template select<16, 2>(sb);
                const es::simd<hf, 16> dh = ds.template bit_cast_view<hf>();
                es::simd<hf, 32> d2;
                d2.template select<16, 2>(0) = dh;
                d2.template select<16, 2>(1) = dh;
                es::simd<uint32_t, 128> wt =
                    esx::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(w32, E - 1, KVS - 1, E - 1, k / 4, n0);
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const es::simd<float, 128> xf =
                        esx::lsc_load_2d<float, 16, 8, 1, false, false>(X, xw, xh, xw, k + half * 16, 0);
                    const es::simd<hf, 128> a(es::min(es::max(xf, -65504.0f), 65504.0f));
                    es::simd<hf, 256> b;
                    ::b70::q40p_dpas_m8::unpack_q80p_vnni_f16(wt.template select<64, 1>(half * 64), d2, b);
                    acc = xmx::dpas<8, 8, float>(acc, b, a);
                }
            }
            es::slm_block_store<float, 64>(static_cast<uint32_t>(sp * 512), acc.template select<64, 1>(0));
            es::slm_block_store<float, 64>(static_cast<uint32_t>(sp * 512 + 256), acc.template select<64, 1>(64));
        }
        es::barrier();
        if (tid >= M) return;
        es::block_store<float, 16>(kvb + size_t(tid) * KVS + n0, sum_splits<32>(0u, tid));
    }
};

// One K slice [b0, b0 + BLK) (32-weight blocks) of R planar Q8_0_P rows times M FP32 rows, in the two row arithmetics the
// drafter's Q8_0_P kernels use. LN = 32: GemvQ8PEsimdKernel / GemvKParQ8PEsimdKernel (32 lanes, w * d first).
// LN = 16: the SIMT GemvMRKernel / GemvKParQ8PKernel / CprojConvK (16 lanes of 4-element fma dots, then fma by d).
template <int LN, int R, int M>
ESIMD_INLINE void q8p_chain(const uint8_t* const (&wr)[R], const uint16_t* const (&dr)[R], const float* X, int K, int b0, int nb,
                            es::simd<float, LN> (&acc)[R * M]) SYCL_ESIMD_FUNCTION {
    constexpr auto al = es::properties{es::alignment<16>};
#pragma unroll
    for (int i = 0; i < R * M; ++i) acc[i] = 0.0f;
    for (int b = b0; b < b0 + nb; b += 8) {
        es::simd<uint32_t, 64> q[R];
        es::simd<float, 8> df[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            q[r] = load_weights<64>(reinterpret_cast<const uint32_t*>(wr[r] + b * 32));
            es::simd<uint16_t, 8> d = es::block_load<uint16_t, 8>(dr[r] + b, al);
            df[r] = es::simd<sycl::half, 8>(d.template bit_cast_view<sycl::half>());
        }
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int k = (b + p * 2) * 32;
            if constexpr (LN == 32) {
                es::simd<float, 64> w[R];
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    w[r] = q[r].template bit_cast_view<int8_t>().template select<64, 1>(p * 64);
                    w[r].template select<32, 1>(0) *= float(df[r][p * 2]);
                    w[r].template select<32, 1>(32) *= float(df[r][p * 2 + 1]);
                }
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    es::simd<float, 64> x = es::block_load<float, 64>(X + size_t(m) * K + k, al);
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        acc[r * M + m] += w[r].template select<32, 1>(0) * x.template select<32, 1>(0);
                        acc[r * M + m] += w[r].template select<32, 1>(32) * x.template select<32, 1>(32);
                    }
                }
            } else {
                const es::simd<uint32_t, 16> lanes(0u, 16u);     // byte offsets of the 16 float4 groups
                es::simd<float, 64> w[R];                        // [element][lane]
                es::simd<float, 16> dv[R];
#pragma unroll
                for (int r = 0; r < R; ++r) {
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                        w[r].template select<16, 1>(j * 16) = q[r].template bit_cast_view<int8_t>().template select<16, 4>(p * 64 + j);
                    dv[r].template select<8, 1>(0) = float(df[r][p * 2]);
                    dv[r].template select<8, 1>(8) = float(df[r][p * 2 + 1]);
                }
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    es::simd<float, 64> x = es::gather<float, 64, 4>(X + size_t(m) * K + k, lanes);
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        es::simd<float, 16> t = w[r].template select<16, 1>(0) * x.template select<16, 1>(0);
#pragma unroll
                        for (int j = 1; j < 4; ++j)
                            t = esx::fma(es::simd<float, 16>(w[r].template select<16, 1>(j * 16)),
                                         es::simd<float, 16>(x.template select<16, 1>(j * 16)), t);
                        acc[r * M + m] = esx::fma(dv[r], t, acc[r * M + m]);
                    }
                }
            }
        }
    }
}

// Tap projection fc (planar Q8_0_P [E][FCAT]), whole K per thread, R output rows per thread.
template <int LN, int M, int R>
struct FcK {
    static constexpr int WG = 16, ROWS = R;
    const uint8_t* W;
    const float* X;           // [M][FCAT]
    float* Y;                 // [M][E]
    QDF2F_PROPS
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const int row = static_cast<int>(it.get_global_id(0)) * R;
        constexpr int K = qdf2::FCAT, NB = K / 32;
        const uint8_t* wr[R];
        const uint16_t* dr[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            wr[r] = W + size_t(row + r) * K;
            dr[r] = reinterpret_cast<const uint16_t*>(W + size_t(E) * K) + size_t(row + r) * NB;
        }
        es::simd<float, LN> acc[R * M];
        q8p_chain<LN, R, M>(wr, dr, X, K, 0, NB, acc);
#pragma unroll
        for (int m = 0; m < M; ++m) {
            es::simd<float, R> o;
#pragma unroll
            for (int r = 0; r < R; ++r) o[r] = es::reduce<float>(acc[r * M + m], std::plus<>{}) + 0.0f;
            if constexpr (R == 1) Y[size_t(m) * E + size_t(row)] = o[0];
            else es::block_store<float, R>(Y + size_t(m) * E + size_t(row), o, es::properties{es::alignment<4>});
        }
    }
};

// Context k|v projections of all NL layers (planar Q8_0_P [KVS][E]) for M committed rows; out: [NL][M][KVS].
// M <= 4 reproduces GemvKParQ8PEsimdKernel<4, M>, M = 5..7 reproduces the SIMT GemvKParQ8PKernel<8, M> (16 lanes of
// 4-element fma dots). One work-group owns R neighbouring output rows of one layer.
template <int M>
struct CtxKvProjK {
    static constexpr bool kSimt = M > 4;
    static constexpr int WG = kSimt ? 8 : 4;
    static constexpr int R = kSimt ? 2 : 4;
    static constexpr int BPT = E / 32 / WG;      // 32-weight blocks per thread
    const uint8_t *w0, *w1, *w2, *w3, *w4;
    const float* X;           // [M][E]
    float* Y;
    QDF2F_PROPS
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<WG * R * 32>();
        const int gi = static_cast<int>(it.get_group(0));
        const int tid = static_cast<int>(it.get_local_id(0));
        const int l = gi / (KVS / R);
        const int r0 = (gi % (KVS / R)) * R;
        const uint8_t* W = l == 0 ? w0 : l == 1 ? w1 : l == 2 ? w2 : l == 3 ? w3 : w4;
        const uint16_t* D = reinterpret_cast<const uint16_t*>(W + size_t(KVS) * E);
        constexpr int LN = kSimt ? 16 : 32;
        const uint8_t* wr[R];
        const uint16_t* dr[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            wr[r] = W + size_t(r0 + r) * E;
            dr[r] = D + size_t(r0 + r) * (E / 32);
        }
        es::simd<float, LN> acc[R * M];
        q8p_chain<LN, R, M>(wr, dr, X, E, tid * BPT, BPT, acc);
#pragma unroll
        for (int r = 0; r < R; ++r) {
            es::simd<float, 8> p = 0.0f;
#pragma unroll
            for (int m = 0; m < M; ++m) p[m] = es::reduce<float>(acc[r * M + m], std::plus<>{});
            es::slm_block_store<float, 8>(static_cast<uint32_t>((r * WG + tid) * 32), p);
        }
        es::barrier();
        if (tid >= R) return;
        es::simd<float, 8> tot;
        const uint32_t so = static_cast<uint32_t>(tid * WG * 32);
        if constexpr (kSimt) {
            es::simd<float, 64> p = es::slm_block_load<float, 64>(so);
#pragma unroll
            for (int m = 0; m < M; ++m) {
                es::simd<float, 16> v = 0.0f;
                v.template select<8, 1>(0) = p.template select<8, 8>(m);
                tot[m] = es::reduce<float>(v, std::plus<>{});
            }
        } else {
            tot = es::slm_block_load<float, 8>(so);
#pragma unroll
            for (int t = 1; t < WG; ++t) tot += es::slm_block_load<float, 8>(so + static_cast<uint32_t>(t) * 32u);
        }
        tot += 0.0f;
        float* y = Y + size_t(l) * M * KVS + size_t(r0 + tid);
#pragma unroll
        for (int m = 0; m < M; ++m) y[size_t(m) * KVS] = tot[m];
    }
};

// Block attention over one 128-key chunk: df2_attn::SpanK<128, 8, true, false> with its loads issued up front.
// Work-group = (kv head, chunk, 8 query rows), 16 threads. Every fma chain keeps SpanK's order: Q.K over d, softmax sums
// over 16 lanes x 8 steps, P.V over ascending keys. Ring rows come in through 2D loads (zero-filled past the ring end,
// so a wrapped group is the OR of two loads); the block's own K / V rows (F32) are handled as a separate key group.
struct AttnK {
    static constexpr int WG = 16, CH = 128, RH = 8, HD = qdf2::HD, KVD = qdf2::KVD, RING = qdf2::RING;
    static constexpr uint32_t S_BLK = RH * CH * 4, S_L = S_BLK + RH * 8 * 4, S_M = S_L + RH * 4;
    const float* q;           // [slot][QD]
    const float* kvb;         // [slot][KVS]
    const sycl::half* K;      // [RING][KVD]
    const sycl::half* V;
    float* out;               // [slot][QD]
    float *pO, *pM, *pL;      // partials when nch > 1
    int P0, lo, nctx, nk, nch, Mb, nch_ld, nr;
    float scale;
    QDF2F_PROPS

    template <int W, int H, bool TR>
    static ESIMD_INLINE es::simd<uint32_t, W * H> ring2d(const sycl::half* base, int x, int pos) SYCL_ESIMD_FUNCTION {
        constexpr unsigned sw = KVD * 2 - 1, sh = RING - 1;
        const uint32_t* b = reinterpret_cast<const uint32_t*>(base);
        const int y = pos & (RING - 1);
        es::simd<uint32_t, W * H> r = esx::lsc_load_2d<uint32_t, W, H, 1, TR, false>(b, sw, sh, sw, x, y);
        if (y + H > RING) r |= esx::lsc_load_2d<uint32_t, W, H, 1, TR, false>(b, sw, sh, sw, x, y - RING);
        return r;
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        constexpr auto al = es::properties{es::alignment<16>};
        es::slm_init<S_M + RH * 4>();
        const int gi = static_cast<int>(it.get_group(0)), tid = static_cast<int>(it.get_local_id(0));
        const int slot = gi % Mb;                         // 8 heads of one kv head = one block slot
        const int c = (gi / Mb) % nch, kvh = gi / Mb / nch;
        const int sb = c * CH;
        const int nkc = (nk - sb < CH) ? nk - sb : CH;
        const int nc = (nctx - sb < 0) ? 0 : (nctx - sb < CH ? nctx - sb : CH);   // cached keys of this chunk
        const float* qs = q + size_t(slot) * QD + size_t(kvh) * RH * HD;
        constexpr float NINF = -INFINITY;

        // ---- Q.K: thread t < 8 takes cached keys [16 t, 16 t + 16), thread 8 the block's own rows ----
        if (tid < 8) {
            es::simd<float, 128> sv = NINF;               // [row][key]
            if (tid * 16 < nc) {
                es::simd<uint32_t, 128> kt[8];            // [16 dims][dword pair][key]
#pragma unroll
                for (int i = 0; i < 8; ++i) kt[i] = ring2d<8, 16, true>(K, (kvh * HD + i * 16) / 2, lo + sb + tid * 16);
                sv = 0.0f;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    es::simd<float, 128> qv;              // [row][dim]
#pragma unroll
                    for (int r = 0; r < RH; ++r)
                        qv.template select<16, 1>(r * 16) = es::block_load<float, 16>(qs + r * HD + i * 16, al);
                    qv *= scale;
#pragma unroll
                    for (int d = 0; d < 16; ++d) {
                        const es::simd<float, 16> kv = es::simd<sycl::half, 16>(
                            kt[i].template bit_cast_view<sycl::half>().template select<16, 2>((d >> 1) * 32 + (d & 1)));
#pragma unroll
                        for (int r = 0; r < RH; ++r)
                            sv.template select<16, 1>(r * 16) = esx::fma(es::simd<float, 16>(float(qv[r * 16 + d])), kv,
                                                                          es::simd<float, 16>(sv.template select<16, 1>(r * 16)));
                    }
                }
                // Not a cached key of this chunk, or slid out of the window for this slot.
                const es::simd<int, 16> kk(tid * 16, 1);
                const es::simd_mask<16> off = (kk >= nc) | (P0 + slot - (lo + sb + kk) >= qdf2::WIN);
#pragma unroll
                for (int r = 0; r < RH; ++r) sv.template select<16, 1>(r * 16).merge(es::simd<float, 16>(NINF), off);
            }
#pragma unroll
            for (int r = 0; r < RH; ++r)
                es::slm_block_store<float, 16>(static_cast<uint32_t>((r * CH + tid * 16) * 4), sv.template select<16, 1>(r * 16));
        } else if (tid == 8) {
            es::simd<float, 64> sv = 0.0f;                // [row][block key]
            const unsigned sw = KVS * 4 - 1, sh = static_cast<unsigned>(Mb) - 1u;
            for (int i = 0; i < 8; ++i) {
                es::simd<float, 128> qv;
#pragma unroll
                for (int r = 0; r < RH; ++r) qv.template select<16, 1>(r * 16) = es::block_load<float, 16>(qs + r * HD + i * 16, al);
                qv *= scale;
                es::simd<float, 128> kt;                  // [dim][key]
                kt.template select<64, 1>(0) = esx::lsc_load_2d<float, 8, 8, 1, true, false>(kvb, sw, sh, sw, kvh * HD + i * 16, 0);
                kt.template select<64, 1>(64) = esx::lsc_load_2d<float, 8, 8, 1, true, false>(kvb, sw, sh, sw, kvh * HD + i * 16 + 8, 0);
#pragma unroll
                for (int d = 0; d < 16; ++d)
#pragma unroll
                    for (int r = 0; r < RH; ++r)
                        sv.template select<8, 1>(r * 8) = esx::fma(es::simd<float, 8>(float(qv[r * 16 + d])),
                                                                    es::simd<float, 8>(kt.template select<8, 1>(d * 8)),
                                                                    es::simd<float, 8>(sv.template select<8, 1>(r * 8)));
            }
            const es::simd<int, 8> t(0, 1);
#pragma unroll
            for (int r = 0; r < RH; ++r) sv.template select<8, 1>(r * 8).merge(es::simd<float, 8>(NINF), t > slot);
            es::slm_block_store<float, 64>(S_BLK, sv);
        }
        es::barrier();

        // ---- softmax of row tid ----
        if (tid < RH) {
            es::simd<float, 128> sv = es::slm_block_load<float, 128>(static_cast<uint32_t>(tid * CH * 4));
            if (nkc > nc) {                               // merge the block keys that fall into this chunk
                const es::simd<float, 8> bk = es::slm_block_load<float, 8>(S_BLK + static_cast<uint32_t>(tid * 32));
                for (int kk = nc; kk < nkc; ++kk) sv.template select<1, 1>(kk) = float(bk[sb + kk - nctx]);
            }
            const float m = es::hmax<float>(sv);
            es::simd<float, 128> pv = 0.0f;
            if (m > NINF) pv = exp_simt<128>(sv - m);
            es::simd<float, 16> su = 0.0f;
#pragma unroll
            for (int t = 0; t < 8; ++t) su += pv.template select<16, 1>(t * 16);
            es::slm_block_store<float, 128>(static_cast<uint32_t>(tid * CH * 4), pv);
            es::slm_scalar_store<float>(S_L + static_cast<uint32_t>(tid * 4), es::reduce<float>(su, std::plus<>{}));
            es::slm_scalar_store<float>(S_M + static_cast<uint32_t>(tid * 4), m);
        }
        es::barrier();

        // ---- P.V: thread = 16 output dims x 4 rows, ascending keys ----
        const int dg = tid & 7, r0 = (tid >> 3) * 4;
        const int d0 = kvh * HD + dg * 16;
        es::simd<float, 16> acc[4];
#pragma unroll
        for (int r = 0; r < 4; ++r) acc[r] = 0.0f;
        for (int k0 = 0; k0 < nc; k0 += 32) {
            es::simd<uint32_t, 256> v = ring2d<8, 32, false>(V, d0 / 2, lo + sb + k0);
            es::simd<float, 32> pv[4];
#pragma unroll
            for (int r = 0; r < 4; ++r) pv[r] = es::slm_block_load<float, 32>(static_cast<uint32_t>(((r0 + r) * CH + k0) * 4));
#pragma unroll
            for (int h = 0; h < 32; h += 8) {
                if (k0 + h >= nc) break;
#pragma unroll
                for (int u = h; u < h + 8; ++u) {
                    es::simd<float, 16> vv = es::simd<sycl::half, 16>(v.template bit_cast_view<sycl::half>().template select<16, 1>(u * 16));
                    if (k0 + u >= nc) vv = 0.0f;          // block key or empty: handled below
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        const float pr = (k0 + u < nc) ? float(pv[r][u]) : 0.0f;
                        acc[r] = esx::fma(es::simd<float, 16>(pr), vv, acc[r]);
                    }
                }
            }
        }
        for (int kk = nc; kk < nkc; ++kk) {
            const es::simd<float, 16> vv = es::block_load<float, 16>(kvb + size_t(sb + kk - nctx) * KVS + KVD + d0, al);
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const float pr = es::slm_scalar_load<float>(static_cast<uint32_t>(((r0 + r) * CH + kk) * 4));
                acc[r] = esx::fma(es::simd<float, 16>(pr), vv, acc[r]);
            }
        }
        const es::simd<float, 4> l = es::slm_block_load<float, 4>(S_L + static_cast<uint32_t>(r0 * 4));
        if (nch == 1) {
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                es::simd<float, 16> o = 0.0f;
                if (float(l[r]) > 0.0f) o = es::div_ieee(es::simd<float, 16>(acc[r] + 0.0f), es::simd<float, 16>(float(l[r])));
                es::block_store<float, 16>(out + size_t(slot) * QD + size_t((kvh * RH + r0 + r) * HD + dg * 16), o, al);
            }
            return;
        }
        const size_t row0 = size_t(kvh) * nr + size_t(slot) * RH + r0;
#pragma unroll
        for (int r = 0; r < 4; ++r)
            es::block_store<float, 16>(pO + ((row0 + r) * nch_ld + c) * HD + dg * 16, acc[r], al);
        if (dg == 0) {
            const es::simd<float, 4> m = es::slm_block_load<float, 4>(S_M + static_cast<uint32_t>(r0 * 4));
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                pL[(row0 + r) * nch_ld + c] = l[r];
                pM[(row0 + r) * nch_ld + c] = m[r];
            }
        }
    }
};

#undef QDF2F_PROPS

#endif  // !B70_XE_LPG

}  // namespace b70::qdf2_fast
