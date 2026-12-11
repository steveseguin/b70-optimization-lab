#pragma once
// xmx_q_direct.hpp: Round 15 Plain Rank #4 study header (INK_XQ_DIRECT). Production xmx_q.hpp / engine.hpp untouched.
// xq::XFullQ<F, 1, MODE> (one token: the experts of physical layers 20-23 on the matrix engines; gate|up Q5_K, Q5_K,
// Q4_K, IQ4_XS = layers 20, 21, 22, 23, down Q5_0, Q5_0, Q5_0, IQ4_NL; xq::full<1, 0 / 1> in engine.hpp's one1 branch)
// with the operands delivered as xmx_nvfp4_dec.hpp's production BI path does for NVFP4 (Win #27):
//   B: the 8 packed bf16-pair words the code-pair table already holds (xq::words<F, true>: word j = pair_of(j), low
//      half input 2j, high half 2j + 1) ARE the DPAS B operand (nvd_int8) of intel_sub_group_bf16_bf16_matrix_mad_k16
//      (nvd::dpas1, one dpas.8x1), instead of bits16's 16 halfwords put into a joint_matrix one element at a time
//      (joint_matrix_apply element e = input k = e: element 2j = word j's low half, 2j + 1 its high half - the same
//      bits in the same operand places, the mapping XFullD's DLV 0 / 1 equality established on the card);
//   A: each of the three bf16 input parts of a step as one short per lane (lane k = input k), by
//      ALD 0: joint_matrix_load + a one-element apply (nvd::load_a<0>; the incumbent's own load);
//      ALD 1: a sub-group block read of 16 halfwords (nvd::load_a<1>, as production NVFP4);
//      ALD 4: ONE 4-halfword block read (us4) per part per pass of PB = 2 blocks: lane l, element e = p[16 e + l], so
//             element 2i + h of the read at P + q pp + 32 b0 is block b0 + i's step h (a1_off(b0 + i, h, q) + l):
//             3 reads per 4 steps instead of 12;
//      ALD 5: ALD 4 with the next pass's reads issued beside its weight fetch (one pass ahead, clamped like the
//             weights' bn = min(b0 + PB + i, nb - 1): never past the row);
//   C, the block fold, the store: floats (M = 1: one accumulator element per lane), st[sgi 16 + lane].
// Everything else is XFullQ's, operation for operation, and in particular its rounding (README "Matrix engines with
// exact products"): per block of 32 inputs ONE DPAS chain from +0 over its two steps, x1, x2, x3 per step (6 DPAS,
// order CHAIN below, never NVFP4's c1 / c23 two chains); then G = fma(s, A, G); (Q4_K, Q5_K gate|up) G = fma(o, X, G);
// after blocks 7, 15, ... and the last, T = T + G, G = +0. The weights PB blocks ahead (xq::fetch), xq::scale, the
// code-pair table in local memory (xq::lut_pair; filled before a work-group barrier), tok / slots / tile geometry,
// the epilogues (xm::act + split3_store; y[slot][row]; MODE 2 sums), every address. No formats.hpp mac(): an
// -DINK_NO_FMA build gives the same bits (DPAS and the explicit sycl::fma only, as XFullQ).
//
// Host-safe part (no SYCL) first: tools/test_plain_r24.cpp includes this header with -DINK_XQ_DIRECT_HOST_ONLY and checks
// the schedule below (CHAIN, fold points, the A offsets and the us4 element map) against host copies of XFullQ's
// loops, the 8-word B pack against bits16's element order for every code-pair index of every format, and whole
// 16-row blocks of gate|up (72 blocks) and down (36 blocks) through both delivery models, plus mutants.
#include <cstddef>
#include <cstdint>

namespace ink::xqd {
// ---- the schedule (shared by the card's body and the host test) ----
constexpr int CHAIN_N = 6;                       // DPAS per block of 32 inputs, one accumulator
constexpr int chain_h(int i) { return i / 3; }   // step 0, 0, 0, 1, 1, 1 (XFullQ: for h { x0, x1, x2 })
constexpr int chain_q(int i) { return i % 3; }   // part 0, 1, 2, 0, 1, 2
constexpr int chain_index(int h, int q) { return 3 * h + q; } // the body's nested (h, q) loops issue CHAIN in order
// halfword offset of a step's 16 inputs of part q from the slot's row start pa = P + row0 cols (XFullQ: pk = pa +
// (2b + h) 16, part q at pk + q pp)
constexpr size_t a1_off(int b, int h, int q, size_t pp) { return (size_t)q * pp + (size_t)(2 * b + h) * 16; }
// ALD 4 / 5: the us4 read of part q for the pass of blocks b0, b0 + 1, and the element holding block b0 + i's step h
constexpr size_t a4_off(int b0, int q, size_t pp) { return (size_t)q * pp + (size_t)b0 * 32; }
constexpr int a4_elem(int i, int h) { return 2 * i + h; }
// the block sum G folds into T after block b (XFullQ: (b & 7) == 7 || b == nb - 1)
constexpr bool fold_after(int b, int nb) { return (b & 7) == 7 || b == nb - 1; }
// B word j of a step from two bf16 halfwords: element 2j (input 2j) low, element 2j + 1 high (bits16: v[2j] = p & 0xFFFF,
// v[2j + 1] = p >> 16, so pack(v[2j], v[2j + 1]) == p, the LUT word itself)
constexpr uint32_t pack_pair(uint32_t lo16, uint32_t hi16) { return (lo16 & 0xFFFFu) | (hi16 << 16); }
// us4 block reads: 16-byte aligned base, rows (cols) and parts (pp) whole multiples of 8 halfwords, so every read at
// a4_off is 16-byte aligned (cl_intel_subgroups_short needs 4 bytes; the margin is deliberate)
inline bool a4_ok(const void *P, size_t pp, int cols) {
    return P != nullptr && ((uintptr_t)P & 15u) == 0 && pp % 8 == 0 && cols > 0 && cols % 64 == 0;
}
} // namespace ink::xqd

#ifndef INK_XQ_DIRECT_HOST_ONLY
#include "xmx_q.hpp"
#include "xmx_nvfp4_dec.hpp" // nvd_int8, nvd::dpas1 (the DPAS builtin), nvd::load_a<0 / 1>, nvd::a_ok

typedef unsigned short xqd_us4 __attribute__((ext_vector_type(4)));

namespace ink::xqd {
namespace jm = sycl::ext::oneapi::experimental::matrix;
using xq::Lay;
using xq::QRaw;

// one us4 block read: lane l gets p[l], p[16 + l], p[32 + l], p[48 + l] (INK_XQD_SGLOAD: through sub_group::load<4>,
// the same SPIR-V instruction by the public, deprecated, interface)
struct A4 { uint16_t e[4]; };
inline A4 load_a4(sycl::sub_group sg, const uint16_t *p) {
    A4 r;
#ifdef __SYCL_DEVICE_ONLY__
#ifdef INK_XQD_SGLOAD
    const sycl::vec<uint16_t, 4> v = sg.load<4>(
        sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::yes>(const_cast<uint16_t *>(p)));
#else
    (void)sg;
    const auto mp = sycl::ext::oneapi::experimental::static_address_cast<sycl::access::address_space::global_space>(p);
    const xqd_us4 v = __spirv_SubgroupBlockReadINTEL<xqd_us4>(mp.get_decorated());
#endif
#pragma unroll
    for (int e = 0; e < 4; ++e) r.e[e] = (uint16_t)v[e];
#else
    (void)sg;
    for (int e = 0; e < 4; ++e) r.e[e] = p[16 * e]; // host compilation of the kernels only (never runs)
#endif
    return r;
}
// the B operand of block r's step h: the LUT words themselves (xq::words<F, true>, os = 1)
template <int F> inline nvd_int8 b_words(const QRaw &r, int h, const uint32_t *lut) {
    uint32_t o[8];
    xq::words<F, true>(r, h, o, 1, lut);
    nvd_int8 b;
#pragma unroll
    for (int j = 0; j < 8; ++j) b[j] = (int)o[j];
    return b;
}

// XFullQ<F, 1, MODE, PB, SRF, GRF> with the direct operands (ALD: the A delivery above)
template <int F, int MODE, int ALD = 1, int PB = 2, int SRF = 4, int GRF = 128> struct XFullQD {
    static_assert(MODE >= 0 && MODE <= 2, "xqd::XFullQD: MODE 0 gate|up, 1 down, 2 gate|up sums");
    static_assert(ALD == 0 || ALD == 1 || ALD == 4 || ALD == 5, "xqd::XFullQD: A load 0, 1, 4 or 5");
    static_assert(ALD < 4 || PB == 2, "xqd::XFullQD: us4 A reads cover one pass of 2 blocks");
    using LF = Lay<F>;
    static constexpr int MMAX = 1;
    const uint8_t *W; size_t estride; int cols, nff;
    MoeGroups g; const uint16_t *P; size_t pp; bool one;
    const float *X; int xdiv;
    xm::ActOp op; uint16_t *Hp; size_t hpp; float *Y; int ldy;
    sycl::local_accessor<float, 1> st;
    sycl::local_accessor<uint32_t, 1> lt;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<GRF>};
    }
    // XFullQ::body<1>
    void body(sycl::sub_group sg, int sgi, int ln, const uint8_t *w, size_t row0, const int *tok) const {
        const int nb = cols / 32;
        QRaw r[PB];
#pragma unroll
        for (int i = 0; i < PB; ++i) r[i] = xq::fetch<F>(w + LF::unit(i), LF::GD ? (w + LF::garea(i)) : nullptr, ln);
        float tot = 0.0f, gs = 0.0f; // joint_matrix_fill(tot / gs, 0)
        const uint16_t *pa = P + row0 * cols;
        [[maybe_unused]] A4 an[3];
        if constexpr (ALD == 5) {
#pragma unroll
            for (int q = 0; q < 3; ++q) an[q] = load_a4(sg, pa + a4_off(0, q, pp));
        }
        for (int b0 = 0; b0 < nb; b0 += PB) {
            [[maybe_unused]] A4 au[3];
            if constexpr (ALD == 5) {
#pragma unroll
                for (int q = 0; q < 3; ++q) au[q] = an[q];
            }
            QRaw n[PB];
#pragma unroll
            for (int i = 0; i < PB; ++i) {
                const int bn = sycl::min(b0 + PB + i, nb - 1);
                n[i] = xq::fetch<F>(w + LF::unit(bn), LF::GD ? (w + LF::garea(bn)) : nullptr, ln);
            }
            if constexpr (ALD == 4) {
#pragma unroll
                for (int q = 0; q < 3; ++q) au[q] = load_a4(sg, pa + a4_off(b0, q, pp));
            } else if constexpr (ALD == 5) {
                const int b1 = sycl::min(b0 + PB, nb - PB);
#pragma unroll
                for (int q = 0; q < 3; ++q) an[q] = load_a4(sg, pa + a4_off(b1, q, pp));
            }
#pragma unroll
            for (int i = 0; i < PB; ++i) {
                const int b = b0 + i;
                float s, nm;
                xq::scale<F>(r[i], s, nm);
                float c = 0.0f; // joint_matrix_fill(c, 0)
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    // XFullQ: bits16 + joint_matrix_apply (rb), the three joint_matrix_loads, then the three mads in
                    // CHAIN order (chain_index(h, q) = 3h + q); here the step's 8 words once, the three A shorts, the
                    // three DPAS (as nvd::XFullD::body_bi: loads ahead of the opaque builtin calls)
                    const nvd_int8 bw = b_words<F>(r[i], h, &lt[0]);
                    short a[3];
#pragma unroll
                    for (int q = 0; q < 3; ++q) {
                        if constexpr (ALD >= 4) a[q] = (short)au[q].e[a4_elem(i, h)];
                        else a[q] = nvd::load_a<ALD>(sg, pa + a1_off(b, h, q, pp), cols);
                    }
#pragma unroll
                    for (int q = 0; q < 3; ++q) c = nvd::dpas1(a[chain_q(chain_index(h, q))], bw, c); // mad(c, x_q, rb, c)
                }
                gs = sycl::fma(s, c, gs); // joint_matrix_apply(gs, c): x = fma(s, y, x)
                if constexpr (LF::KQ && MODE != 1) gs = sycl::fma(nm, X[(size_t)tok[0] * nb + b], gs);
                if (fold_after(b, nb)) {
                    tot = tot + gs; // joint_matrix_apply(tot, gs): x = x + y
                    gs = 0.0f;
                }
            }
#pragma unroll
            for (int i = 0; i < PB; ++i) r[i] = n[i];
        }
        st[(size_t)sgi * MMAX * 16 + ln] = tot; // joint_matrix_store(tot, st + sgi MMAX 16, 16, row_major): [0][ln]
    }
    // XFullQ::operator() with MMAX = 1, unchanged
    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<2> it) const {
        const int t = (int)it.get_group(0);
        if (t >= g.ntiles[0]) return;
        const auto sg = it.get_sub_group();
        const int sgi = (int)sg.get_group_linear_id(), ln = (int)sg.get_local_linear_id(), gi = (int)it.get_group(1);
        const int cnt = g.tile_n[t], s0 = g.tile_s0[t];
        const int blk = MODE != 1 ? sgi * (nff / 16) + gi : gi * SRF + sgi; // block of 16 rows
        const uint8_t *w = W + (size_t)g.tile_exp[t] * estride + (size_t)blk * LF::rb16(cols);
        const size_t row0 = one ? 0 : (size_t)s0;
        int tok[MMAX];
#pragma unroll
        for (int q = 0; q < MMAX; ++q) tok[q] = (one || !LF::KQ || MODE == 1) ? 0 : g.slots[s0 + sycl::min(q, cnt - 1)] / xdiv;
        { // the IQ4 table (the B operand is built from it in body)
            const int lid = (int)it.get_local_linear_id(), nl = (int)it.get_local_range(1);
            for (int i = lid; i < xq::Lut<F>::N; i += nl) lt[i] = xq::lut_pair<F>(i);
            sycl::group_barrier(it.get_group());
        }
        body(sg, sgi, ln, w, row0, tok);
        const float *sp = &st[0];
        if constexpr (MODE == 0) {
            sycl::group_barrier(it.get_group());
            const int lid = (int)it.get_local_linear_id();
            const bool sc = op.escale != nullptr;
            const float es = sc ? op.escale[g.tile_exp[t]] : 1.0f;
            for (int id = lid; id < cnt * 16; id += 32) {
                const int r = id / 16, c = id % 16;
                split3_store(xm::act(sp[r * 16 + c], sp[MMAX * 16 + r * 16 + c], es, sc, op.beta, op.lb), Hp + (size_t)(s0 + r) * nff + gi * 16 + c, hpp);
            }
        } else {
            sycl::group_barrier(sg);
            const int row = MODE == 1 ? blk * 16 + ln : (sgi == 0 ? gi * 16 : nff + gi * 16) + ln;
            for (int r = 0; r < cnt; ++r) Y[(size_t)g.slots[s0 + r] * ldy + row] = sp[(size_t)sgi * MMAX * 16 + r * 16 + ln];
        }
    }
};

// xq::full_q<F, 1, MODE, PB, SRF, GRF>'s launch with XFullQD (and the A reads' alignment checked)
template <int F, int MODE, int ALD = 1, int PB = 2, int SRF = 4, int GRF = 128>
inline sycl::event full_qd(sycl::queue &q, const uint8_t *W, size_t estride, int cols, int nff, int rows, MoeGroups g, int tiles,
                           const uint16_t *P, size_t pp, bool one, const float *X, int xdiv, xm::ActOp op, uint16_t *Hp, size_t hpp,
                           float *Y, int ldy) {
    using LF = xq::Lay<F>;
    if (cols <= 0 || cols % 32 || (LF::GD && cols % 256) || (cols / 32) % PB || (MODE == 1 && (rows <= 0 || rows % 16 || (rows / 16) % SRF)) || (MODE != 1 && (nff <= 0 || nff % 16))) throw std::runtime_error("xqd::full_qd: shapes");
    if (ALD == 1 && !nvd::a_ok(P, pp, cols)) throw std::runtime_error("xqd::full_qd: block-read alignment");
    if (ALD >= 4 && !a4_ok(P, pp, cols)) throw std::runtime_error("xqd::full_qd: us4 block-read alignment");
    const int sgw = MODE != 1 ? 2 : SRF, ngr = MODE != 1 ? nff / 16 : rows / 16 / SRF;
    return q.submit([&](sycl::handler &h) {
        sycl::local_accessor<float, 1> st((size_t)sgw * 1 * 16, h);
        sycl::local_accessor<uint32_t, 1> lt(xq::Lut<F>::N, h);
        h.parallel_for(sycl::nd_range<2>(sycl::range<2>((size_t)tiles, (size_t)ngr * sgw * 16), sycl::range<2>(1, (size_t)sgw * 16)),
                       XFullQD<F, MODE, ALD, PB, SRF, GRF>{W, estride, cols, nff, g, P, pp, one, X, xdiv, op, Hp, hpp, Y, ldy, st, lt});
    });
}
// xq::full<1, MODE>'s dispatch by format (the engine's layers: gate|up Q5_K / Q4_K / IQ4_XS, down Q5_0 / IQ4_NL), the
// same arguments; drop-in for the one1 branch of engine.hpp
template <int MODE, int ALD = 1>
inline sycl::event full1(sycl::queue &q, int f, const uint8_t *W, size_t estride, int cols, int nff, int rows, MoeGroups g, int tiles,
                         const uint16_t *P, size_t pp, bool one, const float *X, int xdiv, xm::ActOp op, uint16_t *Hp, size_t hpp,
                         float *Y, int ldy) {
    if constexpr (MODE == 1) {
        if (f == xq::F_Q5_0) return full_qd<xq::F_Q5_0, 1, ALD>(q, W, estride, cols, nff, rows, g, tiles, P, pp, one, X, xdiv, op, Hp, hpp, Y, ldy);
        if (f == xq::F_IQ4_NL) return full_qd<xq::F_IQ4_NL, 1, ALD>(q, W, estride, cols, nff, rows, g, tiles, P, pp, one, X, xdiv, op, Hp, hpp, Y, ldy);
    } else {
        if (f == xq::F_Q5_K) return full_qd<xq::F_Q5_K, MODE, ALD>(q, W, estride, cols, nff, rows, g, tiles, P, pp, one, X, xdiv, op, Hp, hpp, Y, ldy);
        if (f == xq::F_Q4_K) return full_qd<xq::F_Q4_K, MODE, ALD>(q, W, estride, cols, nff, rows, g, tiles, P, pp, one, X, xdiv, op, Hp, hpp, Y, ldy);
        if (f == xq::F_IQ4_XS) return full_qd<xq::F_IQ4_XS, MODE, ALD>(q, W, estride, cols, nff, rows, g, tiles, P, pp, one, X, xdiv, op, Hp, hpp, Y, ldy);
    }
    throw std::runtime_error("xqd::full1: format");
}
} // namespace ink::xqd
#endif // INK_XQ_DIRECT_HOST_ONLY
