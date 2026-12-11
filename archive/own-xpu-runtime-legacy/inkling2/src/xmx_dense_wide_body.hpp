// xmx_dense_wide_body.hpp: the body of the compact wide attention-projection kernel (xmx_dense_wide.hpp XWideEJ),
// written once against a small API so that the same source runs on the card (Api = xdw::DevApi: ESIMD block loads,
// DPAS, fma, local memory) and on the host (tools/test_wide_dense.cpp: an emulation under ASan / UBSan). No SYCL here.
//
// Api provides: simd<T, N> (select<M, S>(offset), bit_cast_view<U>(), + on floats, scalar broadcast, conversions
// from a simd / view of another element type), bf16, half, load<T, N>(p) (16-byte aligned block load),
// store<T, N>(p, simd<T, N>), dpas(c, b, a) (8 x 16 += 8 x 16 bf16 . 16 x 16 bf16 packed in pairs, fp32), fma(a, b, c) =
// a * b + c rounded once (16 lanes), slm_store(offset, 128 floats), slm_load(offset).
// Jobs: xd::EJobs (or the host test's copy): j[k].W / .P / .y / .lk / .rb0, nj.
//
// Thread (lid = ts * ng + gi) of work-group w: phase1 = group gi's sums of its token tiles into local memory;
// (barrier); phase2 = token tile tt = lid (+ TS ng ...) folds the groups in order and stores tokens < mst. The
// arithmetic per output (token, row): xmx_dense_wide.hpp's header (xd::dense's and XDGroupEJ's, bit for bit).
#pragma once
#include "xmx_dense_wide_plan.hpp"

#ifndef XDW_FN
#define XDW_FN
#endif

namespace ink::xdw {
template <class Api, int NT, int TS, int NG> struct WideBody {
    static_assert(NT == 1 || NT == 2 || NT == 4, "WideBody: 1, 2 or 4 token tiles per thread");
    static_assert(TS == 1 || TS == 2, "WideBody: 1 or 2 threads per group");
    static_assert(NG == 9 || NG == 12, "WideBody: local memory for 9 or 12 groups");
    static constexpr int NTT = NT * TS, MP = 8 * NTT;
    static_assert(MP == 16 || MP == 32, "WideBody: parts of 16 or 32 tokens");
    static constexpr int AN = 128; // bf16 values in one 8 x 16 A operand
    template <class T, int N> using simd = typename Api::template simd<T, N>;
    using bf16 = typename Api::bf16;
    using half = typename Api::half;

    // step S's DPAS weight operand from one block's 512 code bytes: XDGroupEJ's "pairs" (dword kk n = bf16(code 2kk,
    // n) | bf16(code 2kk + 1, n) << 16; a code is a small integer, so float(code) is exact with a zero low half and
    // its high half is the code's bf16): input 2kk + 1's floats go in whole, then input 2kk's high halves over the
    // low halves
    template <int S> static XDW_FN simd<bf16, 256> pairs(simd<uint32_t, 128> &cw) {
        auto cb = cw.template bit_cast_view<int8_t>();
        simd<uint32_t, 128> bq;
        auto bqw = bq.template bit_cast_view<uint16_t>();
#pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
            const int o = pair_off(S, kk);
            simd<float, 16> f1 = cb.template select<16, 4>(o + 1);
            simd<float, 16> f0 = cb.template select<16, 4>(o);
            bq.template select<16, 1>(16 * kk) = f1.template bit_cast_view<uint32_t>();
            auto f0w = f0.template bit_cast_view<uint16_t>();
            bqw.template select<16, 2>(32 * kk) = f0w.template select<16, 2>(1);
        }
        simd<bf16, 256> B = bq.template bit_cast_view<bf16>();
        return B;
    }
    // block j's weights: BFE both steps' operands (1 KB), else its 512 code bytes (Q6E: and its two step scales)
    template <int K> static XDW_FN void wload(const uint8_t *wp, int j, simd<uint32_t, (K == WK_BF ? 256 : 128)> &w, simd<float, 32> &s6) {
        if constexpr (K == WK_BF) {
            w.template select<128, 1>(0) = Api::template load<uint32_t, 128>(reinterpret_cast<const uint32_t *>(wp + bf_step(j, 0)));
            w.template select<128, 1>(128) = Api::template load<uint32_t, 128>(reinterpret_cast<const uint32_t *>(wp + bf_step(j, 1)));
        } else {
            w = Api::template load<uint32_t, 128>(reinterpret_cast<const uint32_t *>(wp + code_block(j)));
            if constexpr (K == WK_Q6) s6 = Api::template load<float, 32>(reinterpret_cast<const float *>(wp + q6_scale(j)));
        }
    }
    // the group sums (NT tiles of 8 tokens x 16 rows; tile m at 128 m) of the weight unit at wp for token tiles
    // tb .. tb + NT - 1, those < ntl (the others stay 0 and are never stored); the group's parts at pg, part stride ps
    template <int K> static XDW_FN simd<float, NT * 128> group(const uint8_t *wp, const uint16_t *pg, size_t ps, int tb, int ntl) {
        constexpr bool BF = K == WK_BF, Q6 = K == WK_Q6;
        constexpr int WW = BF ? 256 : 128;
        simd<float, NT * 128> g = 0.0f;
        const simd<float, 128> zero = 0.0f;
        simd<uint16_t, 128> sh; // Q8E: the 8 blocks' 16 row scales (halves)
        if constexpr (!BF && !Q6) sh = Api::template load<uint16_t, 128>(reinterpret_cast<const uint16_t *>(wp + q8_scale(0)));
        simd<uint32_t, WW> wc, wn; // this block's weights, the next block's (requested before this block's work)
        simd<float, 32> sc, sn;    // Q6E: the same for the step scales
        wload<K>(wp, 0, wc, sc);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (j + 1 < 8) wload<K>(wp, j + 1, wn, sn);
            simd<bf16, 256> B0, B1;
            if constexpr (BF) {
                simd<uint32_t, 128> w0 = wc.template select<128, 1>(0), w1 = wc.template select<128, 1>(128);
                B0 = w0.template bit_cast_view<bf16>();
                B1 = w1.template bit_cast_view<bf16>();
            } else {
                B0 = pairs<0>(wc);
                B1 = pairs<1>(wc);
            }
            simd<float, 16> d0 = 0.0f, d1 = 0.0f; // the scales after step 0 (Q6E only) and after the block's last step
            if constexpr (Q6) {
                d0 = sc.template select<16, 1>(0);
                d1 = sc.template select<16, 1>(16);
            } else if constexpr (BF) {
                d1 = 1.0f; // fma(1, chain, group sum): their sum rounded once (XDGroupEJ, xd::dense)
            } else {
                simd<uint16_t, 16> s16 = sh.template select<16, 1>(16 * j);
                d1 = simd<half, 16>(s16.template bit_cast_view<half>());
            }
#pragma unroll
            for (int m = 0; m < NT; ++m) {
                if (tb + m < ntl) {
                    const uint16_t *pa = pg + pe_tile(MP, j, 0, tb + m), *pb = pg + pe_tile(MP, j, 1, tb + m);
                    simd<uint16_t, AN> x0 = Api::template load<uint16_t, AN>(pa);
                    simd<uint16_t, AN> x1 = Api::template load<uint16_t, AN>(pa + ps);
                    simd<uint16_t, AN> x2 = Api::template load<uint16_t, AN>(pa + 2 * ps);
                    simd<uint16_t, AN> y0 = Api::template load<uint16_t, AN>(pb);
                    simd<uint16_t, AN> y1 = Api::template load<uint16_t, AN>(pb + ps);
                    simd<uint16_t, AN> y2 = Api::template load<uint16_t, AN>(pb + 2 * ps);
                    const simd<bf16, AN> a0 = x0.template bit_cast_view<bf16>(), a1 = x1.template bit_cast_view<bf16>(),
                                         a2 = x2.template bit_cast_view<bf16>();
                    const simd<bf16, AN> b0 = y0.template bit_cast_view<bf16>(), b1 = y1.template bit_cast_view<bf16>(),
                                         b2 = y2.template bit_cast_view<bf16>();
                    simd<float, 128> c = Api::dpas(zero, B0, a0);
                    c = Api::dpas(c, B0, a1);
                    c = Api::dpas(c, B0, a2);
                    if constexpr (Q6) { // a chain per step: step 0's scale now, step 1's chain from +0
#pragma unroll
                        for (int t = 0; t < 8; ++t)
                            g.template select<16, 1>(128 * m + 16 * t) =
                                Api::fma(d0, simd<float, 16>(c.template select<16, 1>(16 * t)), simd<float, 16>(g.template select<16, 1>(128 * m + 16 * t)));
                        c = Api::dpas(zero, B1, b0);
                    } else {
                        c = Api::dpas(c, B1, b0);
                    }
                    c = Api::dpas(c, B1, b1);
                    c = Api::dpas(c, B1, b2);
#pragma unroll
                    for (int t = 0; t < 8; ++t)
                        g.template select<16, 1>(128 * m + 16 * t) =
                            Api::fma(d1, simd<float, 16>(c.template select<16, 1>(16 * t)), simd<float, 16>(g.template select<16, 1>(128 * m + 16 * t)));
                }
            }
            if (j + 1 < 8) {
                wc = wn;
                if constexpr (Q6) sc = sn;
            }
        }
        return g;
    }
    // where a thread is: its job and row block, its group and token tiles
    struct At {
        int cols, mst, ng, gi, ts, tb, ntl, jn, r16, ldy, rv, kind;
        const uint8_t *W;
        const uint16_t *P;
        float *y;
    };
    template <class Jobs> static XDW_FN At at(const Jobs &jb, int cm, int lid, int w) {
        At a;
        a.cols = cm_cols(cm); a.mst = cm_mst(cm);
        a.ng = a.cols / 256; a.gi = lid % a.ng; a.ts = lid / a.ng; a.tb = a.ts * NT; a.ntl = tiles_live(a.mst);
        int jn = 0, jrb0 = jb.j[0].rb0, jlk = jb.j[0].lk;
        const uint8_t *jW = jb.j[0].W;
        const uint16_t *jP = jb.j[0].P;
        float *jy = jb.j[0].y;
#pragma unroll
        for (int k = 1; k < JMAX; ++k) {
            if (k < jb.nj && w >= jb.j[k].rb0) {
                jn = k;
                jrb0 = jb.j[k].rb0;
                jlk = jb.j[k].lk;
                jW = jb.j[k].W;
                jP = jb.j[k].P;
                jy = jb.j[k].y;
            }
        }
        a.jn = jn;
        a.r16 = w - jrb0;
        a.ldy = lk_ldy(jlk); a.rv = lk_rows(jlk); a.kind = lk_kind(jlk);
        a.W = jW; a.P = jP; a.y = jy;
        return a;
    }
    // before the barrier: this thread's group sums into local memory
    template <class Jobs> static XDW_FN void phase1(const Jobs &jb, int cm, int lid, int w) {
        const At a = at(jb, cm, lid, w);
        if (a.tb >= a.ntl) return; // (TS = 2 and a step of <= 8 NT tokens: nothing for this thread)
        const uint8_t *W = a.W;
        const uint16_t *pg = a.P + pe_group(MP, a.gi);
        const size_t ps = pe_part(MP, a.cols);
        simd<float, NT * 128> g;
        if (a.kind == WK_BF) g = group<WK_BF>(W + unit_off(WK_BF, a.r16, a.ng, a.gi), pg, ps, a.tb, a.ntl);
        else if (a.kind == WK_Q6) g = group<WK_Q6>(W + unit_off(WK_Q6, a.r16, a.ng, a.gi), pg, ps, a.tb, a.ntl);
        else g = group<WK_Q8>(W + unit_off(WK_Q8, a.r16, a.ng, a.gi), pg, ps, a.tb, a.ntl);
#pragma unroll
        for (int m = 0; m < NT; ++m)
            if (a.tb + m < a.ntl) {
                simd<float, 128> gt = g.template select<128, 1>(128 * m);
                Api::slm_store(slm_off(NTT, a.gi, a.tb + m), gt);
            }
    }
    // after the barrier: token tile tt's total = 0 + group 0 + group 1 + ... (in order), stored for tokens < mst
    template <class Jobs> static XDW_FN void phase2(const Jobs &jb, int cm, int lid, int w) {
        const At a = at(jb, cm, lid, w);
        const bool half = half_block(a.rv, a.r16); // a bf16 job's last block of 8 rows
        float *Y = a.y;
        for (int tt = lid; tt < a.ntl; tt += TS * a.ng) {
            simd<float, 128> tot = 0.0f;
            for (int q = 0; q < a.ng; ++q) tot = tot + Api::slm_load(slm_off(NTT, q, tt));
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                const int tk = 8 * tt + t;
                if (tk < a.mst) {
                    float *yp = Y + (size_t)tk * a.ldy + (size_t)a.r16 * 16;
                    if (half) {
                        const simd<float, 8> v8 = tot.template select<8, 1>(16 * t);
                        Api::template store<float, 8>(yp, v8);
                    } else {
                        const simd<float, 16> v16 = tot.template select<16, 1>(16 * t);
                        Api::template store<float, 16>(yp, v16);
                    }
                }
            }
        }
    }
};
} // namespace ink::xdw
