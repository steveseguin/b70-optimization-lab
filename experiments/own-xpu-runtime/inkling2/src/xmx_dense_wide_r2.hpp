#pragma once
// xmx_dense_wide_r2.hpp: Mega-Win #60 Track B Lever #2 (#60B-2) — Wide Attention Projections
// 2-Row-Block Activation Reuse (namespace ink::xdwr2, grf_size<256>, 0 B priv, 0 B spill, SLM reuse).
//
// Why incumbent XWideEJ / XWideWoTailK are activation-traffic bound on Wide W=16, 32:
//   - XWideEJ<2,2,9> runs 538 WGs (16 rows/WG) for w:attn_in_xe; every WG re-reads the entire
//     442 KB PE activation slab (~238 MB L1/L2 traffic vs 21 MB weights, 306 GB/s).
//   - XWideWoTailK<2,2> runs 144 WGs (16 rows/WG) for w:attn_output (199 GB/s).
//
// Design (grf_size<256>, 2 row-blocks = 32 rows per WG, reusing existing SLM slab):
//   1. XWideEJR2<NT, TS, NG, 256>:
//      - Used for w:attn_in_xe (NG=9, cols=2304, Q8E/Q6E/BFE EJobs) and unfused w:attn_output (NG=12, cols=3072).
//      - Every job in the model has an even number of 16-row blocks (192, 64, 64, 2, 2, 24, 2, 192, 144),
//        so WG w owns consecutive row blocks r0 = 2*w and r1 = 2*w + 1 of the exact same job.
//      - Each thread loads each 8x16 BF16 activation tile (x0..x2, y0..y2) ONCE and feeds BOTH r0 and r1
//        decoded B operands -> 2x fewer activation loads.
//      - Preserves the EXACT DPAS chain order, scale FMA, and ascending group fold from +0.0f -> 0-ULP
//        bit-exact with XWideEJ / xd::dense in BOTH FMA and -DINK_NO_FMA.
//      - Reuses the exact incumbent SLM slab (slm_bytes(NG, NTT)) across rb0 and rb1 (3 barriers),
//        preventing doubled-SLM residency loss (DNR:25).
//      - Supports <2,1> (MP=16), <2,2> (MP=32), and <4,1> (MP=32: 9/12 threads/WG -> 3/2 WGs/core at 256 GRF!).
//   2. XWideWoTailR2K<NT, TS>:
//      - Fused Q8E w:attn_output (cols=3072, rows=2304, NG=12) + multi-sequence SeqRow attn_tail,
//        72 WGs (32 rows/WG), grf_size<256>, reusing slm_bytes(12, NTT) across rb0 and rb1.
//      - Exact anti-FMA-contraction bit-barrier preserves 0-ULP bit-exactness with XWideWoTailK (FMA)
//        and xdw::wide_ej + fz::attn_tail (both FMA and -DINK_NO_FMA).

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "fused.hpp"
#include "xmx_dense_wide.hpp"

namespace ink::xdwr2 {

namespace es = sycl::ext::intel::esimd;
namespace esx = sycl::ext::intel::experimental::esimd;
namespace ex = sycl::ext::intel::esimd::xmx;

inline constexpr int WO_COLS = 3072;
inline constexpr int WO_NG = WO_COLS / 256; // 12
inline constexpr int WO_ROWS = 2304;
inline constexpr int WO_NRB = WO_ROWS / 16; // 144
inline constexpr int WO_NRB_PAIRS = WO_NRB / 2; // 72
inline constexpr int WO_CONV_ST = 3;

static_assert(WO_NG == 12 && WO_NRB == 144 && WO_NRB_PAIRS == 72, "ink::xdwr2 WO geometry");

// Validates EJobs for R2 (adds even row-block count per job on top of xdw::refuse_jobs).
template <class Jobs>
inline const char *refuse_jobs_r2(const Jobs &jb, int cols, int mst, int mp, int ngk) {
    if (const char *why = xdw::refuse_jobs(jb, cols, mst, mp, ngk)) return why;
    if (jb.nrb % 2 != 0) return "R2 requires even total row-block count";
    for (int k = 0; k < jb.nj; ++k) {
        const int rows = xdw::lk_rows(jb.j[k].lk);
        const int rbs = (rows + 15) / 16;
        if (rbs % 2 != 0) return "R2 requires each job to have an even number of 16-row blocks";
    }
    return nullptr;
}

namespace detail {

template <int S>
SYCL_ESIMD_FUNCTION inline es::simd<sycl::ext::oneapi::bfloat16, 256> pairs(es::simd<uint32_t, 128> &cw) {
    using bf16 = sycl::ext::oneapi::bfloat16;
    auto cb = cw.template bit_cast_view<int8_t>();
    es::simd<uint32_t, 128> bq;
    auto bqw = bq.template bit_cast_view<uint16_t>();
#pragma unroll
    for (int kk = 0; kk < 8; ++kk) {
        const int o = xdw::pair_off(S, kk);
        es::simd<float, 16> f1 = cb.template select<16, 4>(o + 1);
        es::simd<float, 16> f0 = cb.template select<16, 4>(o);
        bq.template select<16, 1>(16 * kk) = f1.template bit_cast_view<uint32_t>();
        auto f0w = f0.template bit_cast_view<uint16_t>();
        bqw.template select<16, 2>(32 * kk) = f0w.template select<16, 2>(1);
    }
    return es::simd<bf16, 256>(bq.template bit_cast_view<bf16>());
}

SYCL_ESIMD_FUNCTION inline es::simd<float, 16> rnd_barrier(es::simd<float, 16> v, uint32_t zmask) {
    es::simd<uint32_t, 16> bits = es::simd<uint32_t, 16>(v.template bit_cast_view<uint32_t>()) ^ zmask;
    return es::simd<float, 16>(bits.template bit_cast_view<float>());
}

SYCL_ESIMD_FUNCTION inline es::simd<float, 16> mac16_tail(const es::simd<float, 16> &acc,
                                                          const es::simd<float, 16> &a,
                                                          const es::simd<float, 16> &b,
                                                          uint32_t zmask) {
#ifdef INK_NO_FMA
    const es::simd<float, 16> p = rnd_barrier(es::simd<float, 16>(a * b), zmask);
    return rnd_barrier(es::simd<float, 16>(acc + p), zmask);
#else
    (void)zmask;
    return es::simd<float, 16>(esx::fma(a, b, acc));
#endif
}

// Computes exact group sums for 2 row blocks (wp0, wp1) simultaneously, sharing every A tile load.
// Output layout: [0 .. NT*128-1] = rb0, [NT*128 .. 2*NT*128-1] = rb1.
template <int NT, int MP, int K>
SYCL_ESIMD_FUNCTION inline es::simd<float, 2 * NT * 128> group_r2(const uint8_t *wp0, const uint8_t *wp1,
                                                                  const uint16_t *pg, size_t ps, int tb, int ntl) {
    using bf16 = sycl::ext::oneapi::bfloat16;
    constexpr bool BF = (K == xdw::WK_BF);
    constexpr bool Q6 = (K == xdw::WK_Q6);
    constexpr int WW = BF ? 256 : 128;
    constexpr int AN = 128;
    constexpr auto al = es::properties{es::alignment<16>};

    es::simd<float, 2 * NT * 128> g = 0.0f;
    const es::simd<float, 128> zero = 0.0f;

    es::simd<uint16_t, 128> sh0, sh1;
    if constexpr (!BF && !Q6) {
        sh0 = es::block_load<uint16_t, 128>(reinterpret_cast<const uint16_t *>(wp0 + xdw::q8_scale(0)), al);
        sh1 = es::block_load<uint16_t, 128>(reinterpret_cast<const uint16_t *>(wp1 + xdw::q8_scale(0)), al);
    }

#pragma unroll
    for (int j = 0; j < 8; ++j) {
        es::simd<uint32_t, WW> wc0, wc1;
        es::simd<float, 16> d0_0 = 0.0f, d1_0 = 0.0f, d0_1 = 0.0f, d1_1 = 0.0f;
        if constexpr (BF) {
            wc0.template select<128, 1>(0) = es::block_load<uint32_t, 128>(reinterpret_cast<const uint32_t *>(wp0 + xdw::bf_step(j, 0)), al);
            wc0.template select<128, 1>(128) = es::block_load<uint32_t, 128>(reinterpret_cast<const uint32_t *>(wp0 + xdw::bf_step(j, 1)), al);
            wc1.template select<128, 1>(0) = es::block_load<uint32_t, 128>(reinterpret_cast<const uint32_t *>(wp1 + xdw::bf_step(j, 0)), al);
            wc1.template select<128, 1>(128) = es::block_load<uint32_t, 128>(reinterpret_cast<const uint32_t *>(wp1 + xdw::bf_step(j, 1)), al);
            d1_0 = 1.0f;
            d1_1 = 1.0f;
        } else if constexpr (Q6) {
            wc0 = es::block_load<uint32_t, 128>(reinterpret_cast<const uint32_t *>(wp0 + xdw::code_block(j)), al);
            wc1 = es::block_load<uint32_t, 128>(reinterpret_cast<const uint32_t *>(wp1 + xdw::code_block(j)), al);
            es::simd<float, 32> s6_0 = es::block_load<float, 32>(reinterpret_cast<const float *>(wp0 + xdw::q6_scale(j)), al);
            es::simd<float, 32> s6_1 = es::block_load<float, 32>(reinterpret_cast<const float *>(wp1 + xdw::q6_scale(j)), al);
            d0_0 = s6_0.template select<16, 1>(0); d1_0 = s6_0.template select<16, 1>(16);
            d0_1 = s6_1.template select<16, 1>(0); d1_1 = s6_1.template select<16, 1>(16);
        } else {
            wc0 = es::block_load<uint32_t, 128>(reinterpret_cast<const uint32_t *>(wp0 + xdw::code_block(j)), al);
            wc1 = es::block_load<uint32_t, 128>(reinterpret_cast<const uint32_t *>(wp1 + xdw::code_block(j)), al);
            es::simd<uint16_t, 16> s16_0 = sh0.template select<16, 1>(16 * j);
            es::simd<uint16_t, 16> s16_1 = sh1.template select<16, 1>(16 * j);
            d1_0 = es::simd<sycl::half, 16>(s16_0.template bit_cast_view<sycl::half>());
            d1_1 = es::simd<sycl::half, 16>(s16_1.template bit_cast_view<sycl::half>());
        }

        es::simd<bf16, 256> B0_0, B1_0, B0_1, B1_1;
        if constexpr (BF) {
            es::simd<uint32_t, 128> w0_0 = wc0.template select<128, 1>(0);
            es::simd<uint32_t, 128> w1_0 = wc0.template select<128, 1>(128);
            es::simd<uint32_t, 128> w0_1 = wc1.template select<128, 1>(0);
            es::simd<uint32_t, 128> w1_1 = wc1.template select<128, 1>(128);
            B0_0 = w0_0.template bit_cast_view<bf16>();
            B1_0 = w1_0.template bit_cast_view<bf16>();
            B0_1 = w0_1.template bit_cast_view<bf16>();
            B1_1 = w1_1.template bit_cast_view<bf16>();
        } else {
            B0_0 = pairs<0>(wc0);
            B1_0 = pairs<1>(wc0);
            B0_1 = pairs<0>(wc1);
            B1_1 = pairs<1>(wc1);
        }

#pragma unroll
        for (int m = 0; m < NT; ++m) {
            if (tb + m < ntl) {
                const uint16_t *pa = pg + xdw::pe_tile(MP, j, 0, tb + m);
                const uint16_t *pb = pg + xdw::pe_tile(MP, j, 1, tb + m);

                // Step 0: load A parts ONCE and feed both row blocks
                es::simd<uint16_t, AN> x0 = es::block_load<uint16_t, AN>(pa, al);
                es::simd<uint16_t, AN> x1 = es::block_load<uint16_t, AN>(pa + ps, al);
                es::simd<uint16_t, AN> x2 = es::block_load<uint16_t, AN>(pa + 2u * ps, al);
                const es::simd<bf16, AN> a0 = x0.template bit_cast_view<bf16>();
                const es::simd<bf16, AN> a1 = x1.template bit_cast_view<bf16>();
                const es::simd<bf16, AN> a2 = x2.template bit_cast_view<bf16>();

                es::simd<float, 128> c0 = ex::dpas<8, 8, float, float>(zero, B0_0, a0);
                c0 = ex::dpas<8, 8, float, float>(c0, B0_0, a1);
                c0 = ex::dpas<8, 8, float, float>(c0, B0_0, a2);

                es::simd<float, 128> c1 = ex::dpas<8, 8, float, float>(zero, B0_1, a0);
                c1 = ex::dpas<8, 8, float, float>(c1, B0_1, a1);
                c1 = ex::dpas<8, 8, float, float>(c1, B0_1, a2);

                if constexpr (Q6) {
#pragma unroll
                    for (int t = 0; t < 8; ++t) {
                        g.template select<16, 1>(128 * m + 16 * t) =
                            esx::fma(d0_0, es::simd<float, 16>(c0.template select<16, 1>(16 * t)),
                                     es::simd<float, 16>(g.template select<16, 1>(128 * m + 16 * t)));
                        g.template select<16, 1>(NT * 128 + 128 * m + 16 * t) =
                            esx::fma(d0_1, es::simd<float, 16>(c1.template select<16, 1>(16 * t)),
                                     es::simd<float, 16>(g.template select<16, 1>(NT * 128 + 128 * m + 16 * t)));
                    }
                }

                // Step 1: load A parts ONCE and feed both row blocks
                es::simd<uint16_t, AN> y0 = es::block_load<uint16_t, AN>(pb, al);
                es::simd<uint16_t, AN> y1 = es::block_load<uint16_t, AN>(pb + ps, al);
                es::simd<uint16_t, AN> y2 = es::block_load<uint16_t, AN>(pb + 2u * ps, al);
                const es::simd<bf16, AN> b0 = y0.template bit_cast_view<bf16>();
                const es::simd<bf16, AN> b1 = y1.template bit_cast_view<bf16>();
                const es::simd<bf16, AN> b2 = y2.template bit_cast_view<bf16>();

                if constexpr (Q6) {
                    c0 = ex::dpas<8, 8, float, float>(zero, B1_0, b0);
                    c1 = ex::dpas<8, 8, float, float>(zero, B1_1, b0);
                } else {
                    c0 = ex::dpas<8, 8, float, float>(c0, B1_0, b0);
                    c1 = ex::dpas<8, 8, float, float>(c1, B1_1, b0);
                }
                c0 = ex::dpas<8, 8, float, float>(c0, B1_0, b1);
                c0 = ex::dpas<8, 8, float, float>(c0, B1_0, b2);
                c1 = ex::dpas<8, 8, float, float>(c1, B1_1, b1);
                c1 = ex::dpas<8, 8, float, float>(c1, B1_1, b2);

#pragma unroll
                for (int t = 0; t < 8; ++t) {
                    g.template select<16, 1>(128 * m + 16 * t) =
                        esx::fma(d1_0, es::simd<float, 16>(c0.template select<16, 1>(16 * t)),
                                 es::simd<float, 16>(g.template select<16, 1>(128 * m + 16 * t)));
                    g.template select<16, 1>(NT * 128 + 128 * m + 16 * t) =
                        esx::fma(d1_1, es::simd<float, 16>(c1.template select<16, 1>(16 * t)),
                                 es::simd<float, 16>(g.template select<16, 1>(NT * 128 + 128 * m + 16 * t)));
                }
            }
        }
    }
    return g;
}

} // namespace detail

// ---- Kernel 1: XWideEJR2<NT, TS, NG, GRF=256> (w:attn_in_xe & unfused w:attn_output) ----------------------------

template <int NT, int TS, int NG, int GRF = 256>
struct XWideEJR2 {
    static_assert(NT == 1 || NT == 2 || NT == 4, "XWideEJR2: NT in {1, 2, 4}");
    static_assert(TS == 1 || TS == 2, "XWideEJR2: TS in {1, 2}");
    static_assert(NG == 9 || NG == 12, "XWideEJR2: NG in {9, 12}");
    static constexpr int NTT = NT * TS;
    static constexpr int MP = 8 * NTT;
    static_assert(MP == 16 || MP == 32, "XWideEJR2: MP in {16, 32}");

    xd::EJobs jb;
    int cm;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<GRF>};
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<xdw::slm_bytes(NG, NTT)>();
        const int lid = static_cast<int>(it.get_local_id(0));
        const int wp_idx = static_cast<int>(it.get_group(0));
        const int w0 = 2 * wp_idx;

        const int cols = xdw::cm_cols(cm);
        const int mst = xdw::cm_mst(cm);
        const int ng = cols / 256;
        const int gi = lid % ng;
        const int ts = lid / ng;
        const int tb = ts * NT;
        const int ntl = xdw::tiles_live(mst);

        int jrb0 = jb.j[0].rb0;
        int jlk = jb.j[0].lk;
        const uint8_t *jW = jb.j[0].W;
        const uint16_t *jP = jb.j[0].P;
        float *jy = jb.j[0].y;
#pragma unroll
        for (int k = 1; k < xdw::JMAX; ++k) {
            if (k < jb.nj && w0 >= jb.j[k].rb0) {
                jrb0 = jb.j[k].rb0;
                jlk = jb.j[k].lk;
                jW = jb.j[k].W;
                jP = jb.j[k].P;
                jy = jb.j[k].y;
            }
        }
        const int r16 = w0 - jrb0;
        const int ldy = xdw::lk_ldy(jlk);
        const int rv = xdw::lk_rows(jlk);
        const int kind = xdw::lk_kind(jlk);

        // Phase 1: compute both row blocks r16 and r16 + 1 with shared A tile loads
        es::simd<float, 2 * NT * 128> g = 0.0f;
        if (tb < ntl) {
            const uint16_t *pg = jP + xdw::pe_group(MP, gi);
            const size_t ps = xdw::pe_part(MP, cols);
            if (kind == xdw::WK_BF) {
                const uint8_t *wp0 = jW + xdw::unit_off(xdw::WK_BF, r16, ng, gi);
                const uint8_t *wp1 = wp0 + static_cast<size_t>(ng) * xdw::UNIT_BF;
                g = detail::group_r2<NT, MP, xdw::WK_BF>(wp0, wp1, pg, ps, tb, ntl);
            } else if (kind == xdw::WK_Q6) {
                const uint8_t *wp0 = jW + xdw::unit_off(xdw::WK_Q6, r16, ng, gi);
                const uint8_t *wp1 = wp0 + static_cast<size_t>(ng) * xdw::UNIT_Q6;
                g = detail::group_r2<NT, MP, xdw::WK_Q6>(wp0, wp1, pg, ps, tb, ntl);
            } else {
                const uint8_t *wp0 = jW + xdw::unit_off(xdw::WK_Q8, r16, ng, gi);
                const uint8_t *wp1 = wp0 + static_cast<size_t>(ng) * xdw::UNIT_Q8;
                g = detail::group_r2<NT, MP, xdw::WK_Q8>(wp0, wp1, pg, ps, tb, ntl);
            }
            // Store rb0 into SLM slab
#pragma unroll
            for (int m = 0; m < NT; ++m) {
                if (tb + m < ntl) {
                    es::simd<float, 128> gt = g.template select<128, 1>(128 * m);
                    es::slm_block_store<float, 128>(xdw::slm_off(NTT, gi, tb + m), gt);
                }
            }
        }
        es::barrier();

        // Phase 2a: fold & store rb0
        fold_rb(jy, r16, ldy, rv, ng, lid, ntl, mst);
        es::barrier();

        // Store rb1 into the EXACT SAME SLM slab
        if (tb < ntl) {
#pragma unroll
            for (int m = 0; m < NT; ++m) {
                if (tb + m < ntl) {
                    es::simd<float, 128> gt = g.template select<128, 1>(NT * 128 + 128 * m);
                    es::slm_block_store<float, 128>(xdw::slm_off(NTT, gi, tb + m), gt);
                }
            }
        }
        es::barrier();

        // Phase 2b: fold & store rb1
        fold_rb(jy, r16 + 1, ldy, rv, ng, lid, ntl, mst);
    }

    static SYCL_ESIMD_FUNCTION void fold_rb(float *jy, int rb, int ldy, int rv, int ng, int lid, int ntl, int mst) {
        const bool half = xdw::half_block(rv, rb);
        for (int tt = lid; tt < ntl; tt += TS * ng) {
            es::simd<float, 128> tot = 0.0f;
            for (int q = 0; q < ng; ++q)
                tot = tot + es::slm_block_load<float, 128>(xdw::slm_off(NTT, q, tt));
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                const int tk = 8 * tt + t;
                if (tk < mst) {
                    float *yp = jy + static_cast<size_t>(tk) * ldy + static_cast<size_t>(rb) * 16u;
                    if (half) {
                        const es::simd<float, 8> v8 = tot.template select<8, 1>(16 * t);
                        es::block_store<float, 8>(yp, v8);
                    } else {
                        const es::simd<float, 16> v16 = tot.template select<16, 1>(16 * t);
                        es::block_store<float, 16>(yp, v16);
                    }
                }
            }
        }
    }
};

static_assert(sizeof(XWideEJR2<2, 1, 9>) == 272 && sizeof(XWideEJR2<2, 2, 9>) == 272 && sizeof(XWideEJR2<4, 1, 9>) == 272,
              "XWideEJR2: argument block must stay 272 bytes (matching XWideEJ/XDGroupEJ)");

template <int NT, int TS, int NG, int GRF = 256>
inline sycl::event wide_ej_r2(sycl::queue &q, const xd::EJobs &jb, int cols, int mst) {
    using K = XWideEJR2<NT, TS, NG, GRF>;
    if (const char *why = refuse_jobs_r2(jb, cols, mst, K::MP, NG))
        throw std::runtime_error(std::string("xdwr2::wide_ej_r2: ") + why);
    const int ng = cols / 256;
    const size_t nwg = static_cast<size_t>(jb.nrb / 2);
    const size_t wg_sz = static_cast<size_t>(TS * ng);
    return q.parallel_for(sycl::nd_range<1>(sycl::range<1>(nwg * wg_sz), sycl::range<1>(wg_sz)),
                          K{jb, xdw::cm_pack(cols, mst)});
}

// ---- Kernel 2: XWideWoTailR2K<NT, TS, GRF=256> (fused Q8E w:attn_output + SeqRow attn_tail) --------------------

template <int NT, int TS, int GRF = 256>
struct XWideWoTailR2K {
    static_assert((NT == 2 && TS == 1) || (NT == 2 && TS == 2) || (NT == 4 && TS == 1),
                  "XWideWoTailR2K: <2,1> (MP=16), <2,2> (MP=32), or <4,1> (MP=32)");
    static constexpr int NTT = NT * TS;
    static constexpr int MP = 8 * NTT;

    const uint8_t *W;
    const uint16_t *P;
    const float *cw;
    const fz::SeqRow *mr;
    float *attn_out;
    const float *inpSA;
    float *ffn_inp;
    int off;
    int mst;
    float scale;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<GRF>};
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        constexpr auto al = es::properties{es::alignment<16>};

        es::slm_init<xdw::slm_bytes(WO_NG, NTT)>();
        const int lid = static_cast<int>(it.get_local_id(0));
        const int r16_0 = 2 * static_cast<int>(it.get_group(0));
        const int gi = lid % WO_NG;
        const int ts = lid / WO_NG;
        const int tb = ts * NT;
        const int ntl = xdw::tiles_live(mst);

        // Phase 1: Q8E 2-row-block activation-reuse DPAS
        es::simd<float, 2 * NT * 128> g = 0.0f;
        if (tb < ntl) {
            const uint8_t *wp0 = W + xdw::unit_off(xdw::WK_Q8, r16_0, WO_NG, gi);
            const uint8_t *wp1 = wp0 + static_cast<size_t>(WO_NG) * xdw::UNIT_Q8;
            const uint16_t *pg = P + xdw::pe_group(MP, gi);
            constexpr size_t ps = xdw::pe_part(MP, WO_COLS);
            g = detail::group_r2<NT, MP, xdw::WK_Q8>(wp0, wp1, pg, ps, tb, ntl);
#pragma unroll
            for (int m = 0; m < NT; ++m)
                if (tb + m < ntl)
                    es::slm_block_store<float, 128>(xdw::slm_off(NTT, gi, tb + m), g.template select<128, 1>(128 * m));
        }
        es::barrier();

        const uint32_t zmask = static_cast<uint32_t>(scale < -1e30f);
        // Phase 2a: fold & attn_tail for r16_0
        tail_rb(r16_0, lid, zmask);
        es::barrier();

        // Store rb1 into the EXACT SAME SLM slab
        if (tb < ntl) {
#pragma unroll
            for (int m = 0; m < NT; ++m)
                if (tb + m < ntl)
                    es::slm_block_store<float, 128>(xdw::slm_off(NTT, gi, tb + m), g.template select<128, 1>(NT * 128 + 128 * m));
        }
        es::barrier();

        // Phase 2b: fold & attn_tail for r16_0 + 1
        tail_rb(r16_0 + 1, lid, zmask);
    }

    SYCL_ESIMD_FUNCTION void tail_rb(int r16, int lid, uint32_t zmask) const {
        if (lid >= mst) return;
        constexpr auto al = es::properties{es::alignment<16>};
        const es::simd<uint32_t, 16> o3(0u, 12u), o4(0u, 16u);
        const float *tp = cw + static_cast<size_t>(r16) * 64u;
        const es::simd<float, 16> w0 = es::gather<float, 16>(tp, o4);
        const es::simd<float, 16> w1 = es::gather<float, 16>(tp, o4 + 4u);
        const es::simd<float, 16> w2 = es::gather<float, 16>(tp, o4 + 8u);
        const es::simd<float, 16> w3 = es::gather<float, 16>(tp, o4 + 12u);

        for (int tk = lid; tk < mst; tk += TS * WO_NG) {
            const int tt = tk >> 3;
            const int t = tk & 7;
            es::simd<float, 16> x3 = 0.0f;
#pragma unroll
            for (int q = 0; q < WO_NG; ++q)
                x3 = x3 + es::slm_block_load<float, 16>(xdw::slm_off(NTT, q, tt) + static_cast<uint32_t>(t * 64));

            const float *si = mr[tk].st_in + static_cast<size_t>(off + r16 * 16) * WO_CONV_ST;
            const es::simd<float, 16> a0 = es::gather<float, 16>(si, o3);
            const es::simd<float, 16> a1 = es::gather<float, 16>(si, o3 + 4u);
            const es::simd<float, 16> a2 = es::gather<float, 16>(si, o3 + 8u);

            es::simd<float, 16> s = detail::mac16_tail(es::simd<float, 16>(0.0f), a0, w0, zmask);
            s = detail::mac16_tail(s, a1, w1, zmask);
            s = detail::mac16_tail(s, a2, w2, zmask);
            s = detail::mac16_tail(s, x3, w3, zmask);
#ifdef INK_NO_FMA
            const es::simd<float, 16> sum_xs = detail::rnd_barrier(es::simd<float, 16>(x3 + s), zmask);
            es::simd<float, 16> o = detail::rnd_barrier(es::simd<float, 16>(sum_xs * scale), zmask);
#else
            es::simd<float, 16> o = (x3 + s) * scale;
#endif

            const size_t yoff = static_cast<size_t>(tk) * WO_ROWS + static_cast<size_t>(r16 * 16);
            es::block_store<float, 16>(attn_out + yoff, o);
            if (inpSA) {
#ifdef INK_NO_FMA
                // o already passed through rnd_barrier(zmask) above; a second XOR would cancel out!
                const es::simd<float, 16> o_rnd = o;
#else
                const es::simd<float, 16> o_rnd = detail::rnd_barrier(o, zmask);
#endif
                const es::simd<float, 16> rv = es::block_load<float, 16>(inpSA + yoff, al);
                es::block_store<float, 16>(ffn_inp + yoff, rv + o_rnd);
            }
            float *so = mr[tk].st_out + static_cast<size_t>(off + r16 * 16) * WO_CONV_ST;
            es::scatter<float, 16>(so, o3, a1);
            es::scatter<float, 16>(so, o3 + 4u, a2);
            es::scatter<float, 16>(so, o3 + 8u, x3);
        }
    }
};

template <int NT, int TS, int GRF = 256>
inline sycl::event launch_wo_tail_r2(sycl::queue &q, const uint8_t *W, const uint16_t *P, const float *cw,
                                     const fz::SeqRow *mr, float *attn_out, const float *inpSA, float *ffn_inp,
                                     int off, int mst, float scale) {
    using K = XWideWoTailR2K<NT, TS, GRF>;
    if (!W || !P || !cw || !mr || !attn_out || (inpSA && !ffn_inp) ||
        off < 0 || !std::isfinite(scale) || scale < -1e30f || mst < 1 || mst > K::MP)
        throw std::invalid_argument("xdwr2::launch_wo_tail_r2: invalid args");
    constexpr size_t WG = static_cast<size_t>(TS * WO_NG);
    return q.parallel_for(sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(WO_NRB_PAIRS) * WG), sycl::range<1>(WG)),
                          K{W, P, cw, mr, attn_out, inpSA, ffn_inp, off, mst, scale});
}

} // namespace ink::xdwr2
