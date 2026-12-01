#pragma once
// Q8_0 products for steps of 1-8 tokens on the matrix engines, written in ESIMD so that turning the int8 codes into the
// bf16 weight operand takes few instructions (XDGroupEJ: three moves per 32 codes, see "pairs" there; the older
// XDGroupE / XDGroupE2 here: a byte-to-float move and the card's float-to-bf16 move per 16 codes) instead of the ~7
// the compiler emits through joint_matrix_apply. Same arithmetic as XDGroupC (xmx_dense.hpp): per
// block of 32 inputs one DPAS chain from 0 (parts 1, 2, 3 per step of 16, both steps), group sum = fma(scale, block
// sum, group sum) over the 8 blocks of a group (256 inputs), the groups added in order into a total from 0.
// The inputs come as their three bf16 parts (xd::split's layout: part p at P + p pp, token t at + t ldx).
#include "xmx_dense.hpp"
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/esimd/math.hpp>

namespace ink::xd {
namespace es = sycl::ext::intel::esimd;
namespace esx = sycl::ext::intel::experimental::esimd;
namespace ex = sycl::ext::intel::esimd::xmx;

// Layout "Q8E" (the same bytes): [block of 16 rows][group of 8 blocks (256 inputs)][4352 bytes: block j's codes, the
// code of input k and row n at 512 j + 64 (k / 4) + 4 n + k % 4 (each 64 bytes: 4 inputs of the 16 rows, one dword per
// row); block j's 16 row scales (halves) at 4096 + 32 j + 2 n]. A sub-group block read of 4 dwords at 512 j + 256 s
// gives lane n row n's 16 codes of step s (as Q8T's per-lane load); in ESIMD input k's codes are one byte region.
inline void repack_q8e(sycl::queue &q, const uint8_t *src, size_t rb, int rows, int cols, uint8_t *dst) {
    if (rows % 16 || cols % 256 || rb * 32 != (size_t)cols * 34) throw std::runtime_error("xd::repack_q8e: shapes");
    const int ng = cols / 256;
    q.parallel_for(sycl::range<2>((size_t)(rows / 16) * ng, 16), [=](sycl::item<2> it) {
        const int u = (int)it[0], n = (int)it[1], r16 = u / ng, g = u % ng;
        const uint8_t *row = src + (size_t)(r16 * 16 + n) * rb;
        uint8_t *o = dst + (size_t)u * TG;
        for (int j = 0; j < 8; ++j)
            for (int i = 0; i < 32; ++i) o[512 * j + 64 * (i / 4) + 4 * n + i % 4] = row[(g * 8 + j) * 32 + i];
        for (int j = 0; j < 8; ++j) {
            o[4096 + 32 * j + 2 * n] = row[cols + 2 * (g * 8 + j)];
            o[4096 + 32 * j + 2 * n + 1] = row[cols + 2 * (g * 8 + j) + 1];
        }
    }).wait();
}

// Layout "Q6E" of a Q6_K matrix (INK_XMX_Q6): the codes q - 32 as int8 at Q8E's places, and one float scale d * sc per
// 16 inputs: [block of 16 rows][group of 256 inputs][5120 bytes: the code of input k (0-15) of step s (0-15) and row n
// at 256 s + 64 (k / 4) + 4 n + k % 4; step s's 16 row scales (floats) at 4096 + 64 s + 4 n]. Arithmetic: per step of
// 16 inputs one DPAS chain from 0 (parts 1, 2, 3), group sum = fma(scale, step sum, group sum) over the group's 16
// steps, the groups added in order into a total from 0 (Q8E's with blocks of 16). The weight (d * sc) * (q - 32) is
// exact (d * sc: at most 18 bits, q - 32: 5), so are the scale and the codes.
constexpr int TG6 = 5120;
// from Q6_KU rows (planar.hpp: q[cols] int8 codes | s[cols / 16] floats, row stride srb)
inline void repack_q6e(sycl::queue &q, const uint8_t *src, size_t srb, int rows, int cols, uint8_t *dst) {
    if (rows % 16 || cols % 256) throw std::runtime_error("xd::repack_q6e: shapes");
    const int ng = cols / 256;
    q.parallel_for(sycl::range<2>((size_t)(rows / 16) * ng, 16), [=](sycl::item<2> it) {
        const int u = (int)it[0], n = (int)it[1], r16 = u / ng, g = u % ng;
        const uint8_t *row = src + (size_t)(r16 * 16 + n) * srb;
        uint8_t *o = dst + (size_t)u * TG6;
        for (int s = 0; s < 16; ++s)
            for (int k = 0; k < 16; ++k) o[256 * s + 64 * (k / 4) + 4 * n + k % 4] = row[g * 256 + 16 * s + k];
        for (int s = 0; s < 16; ++s)
            for (int b = 0; b < 4; ++b) o[4096 + 64 * s + 4 * n + b] = row[cols + 4 * (g * 16 + s) + b];
    }).wait();
}

template <int MR> struct XDGroupE {
    const uint8_t *W; int cols; const uint16_t *P; int ldx; size_t pp; int Mst; float *Y; int ldy;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        constexpr int NGM = 12; // groups per row: up to 3,072 inputs
        es::slm_init<NGM * MR * 16 * 4>();
        const int ng = cols / 256, gi = (int)it.get_local_id(0), r16 = (int)it.get_group(0);
        const uint8_t *w = W + ((size_t)r16 * ng + gi) * TG;
        constexpr auto al = es::properties{es::alignment<16>};
        es::simd<uint32_t, 1024> cw;
#pragma unroll
        for (int j = 0; j < 8; ++j)
            cw.template select<128, 1>(128 * j) = es::block_load<uint32_t, 128>(reinterpret_cast<const uint32_t *>(w + 512 * j), al);
        es::simd<uint16_t, 128> sh = es::block_load<uint16_t, 128>(reinterpret_cast<const uint16_t *>(w + 4096), al);
        const int c0 = gi * 256;
        es::simd<uint16_t, MR * 256> pa[3];
#pragma unroll
        for (int p = 0; p < 3; ++p)
#pragma unroll
            for (int t = 0; t < MR; ++t)
                pa[p].template select<256, 1>(256 * t) = es::block_load<uint16_t, 256>(P + p * pp + (size_t)t * ldx + c0, al);
        auto cb = cw.template bit_cast_view<int8_t>();
        es::simd<float, MR * 16> g = 0.0f;
        const es::simd<float, MR * 16> zero = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            es::simd<float, MR * 16> c;
#pragma unroll
            for (int s = 0; s < 2; ++s) {
                es::simd<sycl::ext::oneapi::bfloat16, 256> B;
#pragma unroll
                for (int k = 0; k < 16; ++k) {
                    const es::simd<float, 16> f = cb.template select<16, 4>(512 * j + 64 * (4 * s + k / 4) + k % 4);
                    B.template select<16, 2>((k / 2) * 32 + (k % 2)) = f;
                }
                es::simd<uint16_t, MR * 16> a[3];
#pragma unroll
                for (int p = 0; p < 3; ++p)
#pragma unroll
                    for (int t = 0; t < MR; ++t) a[p].template select<16, 1>(16 * t) = pa[p].template select<16, 1>(256 * t + 32 * j + 16 * s);
#pragma unroll
                for (int p = 0; p < 3; ++p) {
                    const es::simd<sycl::ext::oneapi::bfloat16, MR * 16> ab = a[p].template bit_cast_view<sycl::ext::oneapi::bfloat16>();
                    c = ex::dpas<8, MR, float, float>(s == 0 && p == 0 ? zero : c, B, ab);
                }
            }
            es::simd<uint16_t, 16> s16 = sh.template select<16, 1>(16 * j);
            const es::simd<float, 16> dj = es::simd<sycl::half, 16>(s16.template bit_cast_view<sycl::half>());
#pragma unroll
            for (int t = 0; t < MR; ++t)
                g.template select<16, 1>(16 * t) = esx::fma(dj, es::simd<float, 16>(c.template select<16, 1>(16 * t)), es::simd<float, 16>(g.template select<16, 1>(16 * t)));
        }
        es::slm_block_store<float, MR * 16>((uint32_t)(gi * MR * 16 * 4), g);
        es::barrier();
        if (gi == 0) {
            es::simd<float, MR * 16> tot = 0.0f;
            for (int q = 0; q < ng; ++q) tot = tot + es::slm_block_load<float, MR * 16>((uint32_t)(q * MR * 16 * 4));
#pragma unroll
            for (int t = 0; t < MR; ++t)
                if (t < Mst) es::block_store<float, 16>(Y + (size_t)t * ldy + r16 * 16, tot.template select<16, 1>(16 * t));
        }
    }
};
template <int MR>
inline sycl::event dgroupe(sycl::queue &q, const uint8_t *W, int rows, int cols, const uint16_t *P, int ldx, size_t pp, int Mst, float *Y, int ldy) {
    const int ng = cols / 256;
    if (cols % 256 || rows % 16 || ng > 12) throw std::runtime_error("xd::dgroupe: shapes");
    return q.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t)rows / 16 * ng), sycl::range<1>((size_t)ng)),
                          XDGroupE<MR>{W, cols, P, ldx, pp, Mst, Y, ldy});
}

// Parts layout "PE" for steps of MP <= 8 tokens: [part][group][block j][step s][token t < MP][16 values]; part stride
// cols x MP. Rows t >= M are zero.
template <int MP> inline sycl::event splite(sycl::queue &q, const float *x, int ldx, int M, int cols, uint16_t *Pe) {
    const size_t ps = (size_t)cols * MP;
    return q.parallel_for(sycl::range<2>(MP, (size_t)cols), [=](sycl::id<2> i) {
        const int t = (int)i[0], k = (int)i[1];
        const int g = k / 256, j = (k % 256) / 32, s = (k % 32) / 16, e = k % 16;
        const float v = t < M ? x[(size_t)t * ldx + k] : 0.0f;
        uint16_t a, b, c;
        split3(v, a, b, c);
        const size_t o = ((((size_t)g * 8 + j) * 2 + s) * MP + t) * 16 + e;
        Pe[o] = a; Pe[ps + o] = b; Pe[2 * ps + o] = c;
    });
}

// Three independent inputs in one launch. Work item (b * MP + t, k) is exactly splite's (t, k) body for input b;
// output slot b starts at Pe + b * ss uint16 elements. No work item loops over inputs or carries three split states.
template <int MP>
inline sycl::event splite3(sycl::queue &q, const float *x0, const float *x1, const float *x2, int ldx, int M, int cols,
                           uint16_t *Pe, size_t ss) {
    const size_t ps = (size_t)cols * MP;
    if (M < 1 || M > MP || cols < 256 || cols % 256 || ldx < cols || ss < 3 * ps || ss % 8 ||
        reinterpret_cast<uintptr_t>(Pe) % 16)
        throw std::runtime_error("xd::splite3: shapes");
    return q.parallel_for(sycl::range<2>((size_t)3 * MP, (size_t)cols), [=](sycl::id<2> i) {
        const int u = (int)i[0], bi = u / MP, t = u - bi * MP, k = (int)i[1];
        const float *x = bi == 0 ? x0 : bi == 1 ? x1 : x2;
        uint16_t *Po = Pe + (size_t)bi * ss;
        const int g = k / 256, j = (k % 256) / 32, s = (k % 32) / 16, e = k % 16;
        const float v = t < M ? x[(size_t)t * ldx + k] : 0.0f;
        uint16_t a, b, c;
        split3(v, a, b, c);
        const size_t o = ((((size_t)g * 8 + j) * 2 + s) * MP + t) * 16 + e;
        Po[o] = a; Po[ps + o] = b; Po[2 * ps + o] = c;
    });
}
// XDGroupE on PE parts: each block's parts loaded with it (3 loads of MR x 32 values), for 2-8 tokens
template <int MR, int GRF> struct XDGroupE2 {
    const uint8_t *W; int cols; const uint16_t *Pe; int Mst; float *Y; int ldy;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<GRF>};
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        constexpr int NGM = 12;
        es::slm_init<NGM * MR * 16 * 4>();
        const int ng = cols / 256, gi = (int)it.get_local_id(0), r16 = (int)it.get_group(0);
        const uint8_t *w = W + ((size_t)r16 * ng + gi) * TG;
        constexpr auto al = es::properties{es::alignment<16>};
        es::simd<uint32_t, 1024> cw;
#pragma unroll
        for (int j = 0; j < 8; ++j)
            cw.template select<128, 1>(128 * j) = es::block_load<uint32_t, 128>(reinterpret_cast<const uint32_t *>(w + 512 * j), al);
        es::simd<uint16_t, 128> sh = es::block_load<uint16_t, 128>(reinterpret_cast<const uint16_t *>(w + 4096), al);
        const size_t ps = (size_t)cols * MR;
        const uint16_t *pg = Pe + (size_t)gi * 8 * 2 * MR * 16;
        auto cb = cw.template bit_cast_view<int8_t>();
        es::simd<float, MR * 16> g = 0.0f;
        const es::simd<float, MR * 16> zero = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            es::simd<uint16_t, MR * 32> pa[3];
#pragma unroll
            for (int p = 0; p < 3; ++p) pa[p] = es::block_load<uint16_t, MR * 32>(pg + p * ps + (size_t)j * 2 * MR * 16, al);
            es::simd<float, MR * 16> c;
#pragma unroll
            for (int s = 0; s < 2; ++s) {
                es::simd<sycl::ext::oneapi::bfloat16, 256> B;
#pragma unroll
                for (int k = 0; k < 16; ++k) {
                    const es::simd<float, 16> f = cb.template select<16, 4>(512 * j + 64 * (4 * s + k / 4) + k % 4);
                    B.template select<16, 2>((k / 2) * 32 + (k % 2)) = f;
                }
#pragma unroll
                for (int p = 0; p < 3; ++p) {
                    es::simd<uint16_t, MR * 16> a = pa[p].template select<MR * 16, 1>(s * MR * 16);
                    const es::simd<sycl::ext::oneapi::bfloat16, MR * 16> ab = a.template bit_cast_view<sycl::ext::oneapi::bfloat16>();
                    c = ex::dpas<8, MR, float, float>(s == 0 && p == 0 ? zero : c, B, ab);
                }
            }
            es::simd<uint16_t, 16> s16 = sh.template select<16, 1>(16 * j);
            const es::simd<float, 16> dj = es::simd<sycl::half, 16>(s16.template bit_cast_view<sycl::half>());
#pragma unroll
            for (int t = 0; t < MR; ++t)
                g.template select<16, 1>(16 * t) = esx::fma(dj, es::simd<float, 16>(c.template select<16, 1>(16 * t)), es::simd<float, 16>(g.template select<16, 1>(16 * t)));
        }
        es::slm_block_store<float, MR * 16>((uint32_t)(gi * MR * 16 * 4), g);
        es::barrier();
        if (gi == 0) {
            es::simd<float, MR * 16> tot = 0.0f;
            for (int q = 0; q < ng; ++q) tot = tot + es::slm_block_load<float, MR * 16>((uint32_t)(q * MR * 16 * 4));
#pragma unroll
            for (int t = 0; t < MR; ++t)
                if (t < Mst) es::block_store<float, 16>(Y + (size_t)t * ldy + r16 * 16, tot.template select<16, 1>(16 * t));
        }
    }
};
template <int MR, int GRF = 128>
inline sycl::event dgroupe2(sycl::queue &q, const uint8_t *W, int rows, int cols, const uint16_t *Pe, int Mst, float *Y, int ldy) {
    const int ng = cols / 256;
    if (cols % 256 || rows % 16 || ng > 12) throw std::runtime_error("xd::dgroupe2: shapes");
    return q.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t)rows / 16 * ng), sycl::range<1>((size_t)ng)),
                          XDGroupE2<MR, GRF>{W, cols, Pe, Mst, Y, ldy});
}

// Several matrices with the same input width in one launch (the attention inputs of a step): work-group w belongs to
// the job whose first row block rb0 <= w. Inputs as PE parts per job (MR rows), outputs y + t ldy + row.
constexpr int EJ_MAX = 8;
// lk = ldy | rows << 14 | kind << 28; kind EK_Q8 (Q8E), EK_BF (bf16 in the BFE layout, scale 1; rows % 8 == 0, the last
// block of 16 may hold 8), EK_Q6 (Q6E)
enum { EK_Q8 = 0, EK_BF = 1, EK_Q6 = 2 };
struct EJob { const uint8_t *W; const uint16_t *P; float *y; int lk; int rb0; };
struct EJobs { EJob j[EJ_MAX]; int nj = 0, nrb = 0; };
inline void ejob_add(EJobs &m, const uint8_t *W, int rows, const uint16_t *P, float *y, int ldy, int kind = EK_Q8) {
    if (m.nj == EJ_MAX || rows % (kind == EK_BF ? 8 : 16) || ldy >= (1 << 14) || rows >= (1 << 14))
        throw std::runtime_error("xd::ejob_add: too many jobs or rows");
    m.j[m.nj++] = EJob{W, P, y, ldy | rows << 14 | kind << 28, m.nrb};
    m.nrb += (rows + 15) / 16;
}
// Layout "BFE" of a bf16 matrix [rows][cols] (rows padded with zeros to rows_pad, a multiple of 16; cols % 256 == 0):
// [block of 16 rows][step of 16 inputs][512 bytes: dword kk n = (input 2 kk, row n) | (input 2 kk + 1, row n) << 16],
// i.e. each step is the DPAS weight operand as it sits in registers (and in XDense's local memory)
inline void repack_bfe(sycl::queue &q, const uint16_t *src, int rows, int cols, int rows_pad, uint16_t *dst) {
    if (rows_pad % 16 || rows_pad < rows || cols % 256) throw std::runtime_error("xd::repack_bfe: shapes");
    const int steps = cols / 16;
    q.parallel_for(sycl::range<2>((size_t)rows_pad, (size_t)cols), [=](sycl::id<2> i) {
        const int r = (int)i[0], k = (int)i[1];
        const size_t o = (((size_t)(r / 16) * steps + k / 16) * 8 + (k % 16) / 2) * 32 + (r % 16) * 2 + k % 2;
        dst[o] = r < rows ? src[(size_t)r * cols + k] : (uint16_t)0;
    }).wait();
}
// The attention output's convolution tail for a step of 2-8 tokens of one sequence (engine INK_WO_MR_TAIL; set only on
// a launch of one Q8E job): fz::attn_tail's work done by the thread that folds a work-group's 16 rows (channels c),
// for tokens t < mst. cv: taps [rows][4]; si / so: channel 0's states before / after the step (st_in / st_out + 6 kd,
// channel c's 3 at + 3 c); stok: null, or the states after token t < mst - 1 at stok + t sst (+ 3 c); res: null (a block
// start) or the residual rows, fo: the ffn_inp rows (both at the job's row stride ldy, as the job's y = attn_out);
// sc: the scale, >= -1e30f (checked on the host: the bit barrier's opaque zero below). cv null: no tail (the stores).
struct EjTail {
    const float *cv = nullptr, *si = nullptr; float *so = nullptr, *stok = nullptr;
    const float *res = nullptr; float *fo = nullptr;
    size_t sst = 0; float sc = 0.0f;
};
struct EjNone {};
// UP: all of the group's parts loaded at the start (MR 1; at MR 2 they spill), else each block's with it
// cm: the input width | the tokens to store << 16 (a separate int member made IGC 2026.1 crash: -11 in ocloc).
// XS (one token): the jobs' P are the fp32 inputs, split here with split3's expressions while the weights load
// Cache hints on the weight loads (study 2026-11-26; L1 streaming / uncached x L2 cached / uncached) do not help in the
// engine: with this kernel on, the expert kernels after it run ~2 % slower (a plain 16 MB read in bench_xe BENCH_FOLLOW
// 28.5 -> 30.0 us), and L1 streaming + L2 uncached fixes the bench's read but not the engine (writing 88.7 tok/s with
// no hints, 88.6 / 88.6 / 88.4 / 85.4 with the four hinted forms)
template <int MR, int GRF, bool UP, bool XS = false> struct XDGroupEJ {
    // (a split inside for 2-8 tokens, each block's MR x 32 inputs loaded and split before use, gave the same bits but
    // took 50.7 / 64.7 / 81.9 us at 2 / 4 / 8 tokens against 45.9 / 46.8 / 49.1 on parts; 2026-11-26)
    static_assert(!XS || (MR == 1 && UP), "XDGroupEJ: the split inside is for one token");
    EJobs jb; int cm;
    // MR in {2, 4} only: [[no_unique_address]] keeps MR == 1 (272 B) and MR == 8 (zero-spill) functors unchanged
    static constexpr bool HAS_TAIL = (MR == 2 || MR == 4);
    [[no_unique_address]] std::conditional_t<HAS_TAIL, EjTail, EjNone> tl;
    // split3 (bfsplit.hpp) of 16 inputs written out: bf_rn(f) = (u + 0x7fff + ((u >> 16) & 1)) >> 16
    static SYCL_ESIMD_FUNCTION void split16(es::simd<float, 16> x16, es::simd<uint32_t, 16> &a, es::simd<uint32_t, 16> &b, es::simd<uint32_t, 16> &c) {
        es::simd<uint32_t, 16> ux = x16.template bit_cast_view<uint32_t>();
        a = (ux + 0x7fffu + ((ux >> 16) & 1u)) >> 16;
        es::simd<uint32_t, 16> ah = a << 16;
        es::simd<float, 16> r1 = x16 - es::simd<float, 16>(ah.template bit_cast_view<float>());
        es::simd<uint32_t, 16> u1 = r1.template bit_cast_view<uint32_t>();
        b = (u1 + 0x7fffu + ((u1 >> 16) & 1u)) >> 16;
        es::simd<uint32_t, 16> bh = b << 16;
        es::simd<float, 16> r2 = r1 - es::simd<float, 16>(bh.template bit_cast_view<float>());
        es::simd<uint32_t, 16> u2 = r2.template bit_cast_view<uint32_t>();
        c = (u2 + 0x7fffu + ((u2 >> 16) & 1u)) >> 16;
    }
    // "pairs", the DPAS weight operand of one step of 16 inputs from its Q8E / Q6E codes (2026-11-27): dword kk n =
    // bf16(code 2 kk, n) | bf16(code 2 kk + 1, n) << 16. A code is a small integer (Q8E -128..127, Q6E -32..31), so
    // float(code) is exact with its low 16 bits zero, and its high half is bf16(code), the value the float-to-bf16 move
    // gives (round to nearest even of an exact value). Input 2 kk + 1's floats go into the dwords whole (high half right,
    // low half 0), then input 2 kk's high halves overwrite the low halves: the same bits as the per-input form (byte ->
    // float, float -> bf16 into a strided word place: 3 moves per 16 codes, 768 of a group's 944 instructions) in 3
    // moves per 32 codes, with no float-to-bf16 move
    // one group's sum g (MR x 16) of a job of kind K: EK_BF bf16 weights (BFE), EK_Q8 Q8E codes and scales, EK_Q6 Q6E;
    // separate code so that none carries another's registers (mixing two in one loop cost the Q8 path ~10 %, 2026-11-26)
    // XS: xp = the group's 256 fp32 inputs
    template <int K> SYCL_ESIMD_FUNCTION es::simd<float, MR * 16> group(const uint8_t *wp, const uint16_t *pg, size_t ps, const float *xp) const {
        constexpr bool BF = K == EK_BF, Q6 = K == EK_Q6;
        constexpr auto al = es::properties{es::alignment<16>};
        es::simd<uint32_t, (BF ? 16 : 1024)> cw;
        es::simd<uint16_t, (BF || Q6 ? 16 : 128)> sh;
        es::simd<float, (Q6 ? 256 : 16)> s6;
        if constexpr (!BF) {
#pragma unroll
            for (int j = 0; j < 8; ++j)
                cw.template select<128, 1>(128 * j) = es::block_load<uint32_t, 128>(reinterpret_cast<const uint32_t *>(wp + 512 * j), al);
            if constexpr (Q6) {
                s6.template select<128, 1>(0) = es::block_load<float, 128>(reinterpret_cast<const float *>(wp + 4096), al);
                s6.template select<128, 1>(128) = es::block_load<float, 128>(reinterpret_cast<const float *>(wp + 4096 + 512), al);
            } else sh = es::block_load<uint16_t, 128>(reinterpret_cast<const uint16_t *>(wp + 4096), al);
        }
        es::simd<uint16_t, (UP && !XS ? 256 * MR : 16)> pall[3];
        es::simd<float, (XS ? 256 : 16)> xv;
        if constexpr (XS) { // the group's 256 inputs; their parts are made 16 at a time below, right before use
            xv.template select<128, 1>(0) = es::block_load<float, 128>(xp, al);
            xv.template select<128, 1>(128) = es::block_load<float, 128>(xp + 128, al);
        } else if constexpr (UP) {
#pragma unroll
            for (int p = 0; p < 3; ++p)
#pragma unroll
                for (int h = 0; h < MR; ++h) pall[p].template select<256, 1>(256 * h) = es::block_load<uint16_t, 256>(pg + p * ps + 256 * h, al);
        }
        auto cb = cw.template bit_cast_view<int8_t>();
        es::simd<float, MR * 16> g = 0.0f;
        const es::simd<float, MR * 16> zero = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            es::simd<uint16_t, MR * 32> pa[3];
            if constexpr (XS) {
#pragma unroll
                for (int s = 0; s < 2; ++s) {
                    es::simd<uint32_t, 16> a, b, c;
                    split16(xv.template select<16, 1>(32 * j + 16 * s), a, b, c);
                    pa[0].template select<16, 1>(16 * s) = a;
                    pa[1].template select<16, 1>(16 * s) = b;
                    pa[2].template select<16, 1>(16 * s) = c;
                }
            } else {
#pragma unroll
                for (int p = 0; p < 3; ++p) {
                    if constexpr (UP) pa[p] = pall[p].template select<MR * 32, 1>(j * MR * 32);
                    else pa[p] = es::block_load<uint16_t, MR * 32>(pg + p * ps + (size_t)j * 2 * MR * 16, al);
                }
            }
            es::simd<float, MR * 16> c;
            es::simd<uint32_t, (BF ? 256 : 16)> bw;
            if constexpr (BF) { // both steps
                bw.template select<128, 1>(0) = es::block_load<uint32_t, 128>(reinterpret_cast<const uint32_t *>(wp + 1024 * j), al);
                bw.template select<128, 1>(128) = es::block_load<uint32_t, 128>(reinterpret_cast<const uint32_t *>(wp + 1024 * j + 512), al);
            }
#pragma unroll
            for (int s = 0; s < 2; ++s) {
                es::simd<sycl::ext::oneapi::bfloat16, 256> B;
                if constexpr (BF) {
                    es::simd<uint32_t, 128> b2 = bw.template select<128, 1>(128 * s);
                    B = b2.template bit_cast_view<sycl::ext::oneapi::bfloat16>();
                } else { // pairs (above): dword kk n = bf16(code 2 kk, n) | bf16(code 2 kk + 1, n) << 16
                    es::simd<uint32_t, 128> bq;
                    auto bqw = bq.template bit_cast_view<uint16_t>();
#pragma unroll
                    for (int kk = 0; kk < 8; ++kk) {
                        // input k = 2 kk at 512 j + 64 (4 s + k / 4) + k % 4 (k / 4 = kk / 2, k % 4 = 2 (kk % 2)); 2 kk + 1 at + 1
                        const int o = 512 * j + 64 * (4 * s + kk / 2) + 2 * (kk % 2);
                        es::simd<float, 16> f1 = cb.template select<16, 4>(o + 1);
                        es::simd<float, 16> f0 = cb.template select<16, 4>(o);
                        bq.template select<16, 1>(16 * kk) = f1.template bit_cast_view<uint32_t>();
                        auto f0w = f0.template bit_cast_view<uint16_t>();
                        bqw.template select<16, 2>(32 * kk) = f0w.template select<16, 2>(1);
                    }
                    B = bq.template bit_cast_view<sycl::ext::oneapi::bfloat16>();
                }
#pragma unroll
                for (int p = 0; p < 3; ++p) {
                    es::simd<uint16_t, MR * 16> a = pa[p].template select<MR * 16, 1>(s * MR * 16);
                    const es::simd<sycl::ext::oneapi::bfloat16, MR * 16> ab = a.template bit_cast_view<sycl::ext::oneapi::bfloat16>();
                    c = ex::dpas<8, MR, float, float>((Q6 || s == 0) && p == 0 ? zero : c, B, ab);
                }
                if constexpr (Q6) { // a chain per step: its scale now
                    const es::simd<float, 16> ds = s6.template select<16, 1>(16 * (2 * j + s));
#pragma unroll
                    for (int t = 0; t < MR; ++t)
                        g.template select<16, 1>(16 * t) = esx::fma(ds, es::simd<float, 16>(c.template select<16, 1>(16 * t)), es::simd<float, 16>(g.template select<16, 1>(16 * t)));
                }
            }
            if constexpr (Q6) {
            } else if constexpr (BF) { // bf16 weights: fma(1, block sum, group sum) = their sum, rounded once
#pragma unroll
                for (int t = 0; t < MR; ++t)
                    g.template select<16, 1>(16 * t) = esx::fma(es::simd<float, 16>(1.0f), es::simd<float, 16>(c.template select<16, 1>(16 * t)),
                                                                es::simd<float, 16>(g.template select<16, 1>(16 * t)));
            } else {
                es::simd<uint16_t, 16> s16 = sh.template select<16, 1>(16 * j);
                const es::simd<float, 16> dj = es::simd<sycl::half, 16>(s16.template bit_cast_view<sycl::half>());
#pragma unroll
                for (int t = 0; t < MR; ++t)
                    g.template select<16, 1>(16 * t) = esx::fma(dj, es::simd<float, 16>(c.template select<16, 1>(16 * t)), es::simd<float, 16>(g.template select<16, 1>(16 * t)));
            }
        }
        return g;
    }
    // MR > 1, tl.cv: everything after a thread's group is in SLM. Thread 0 (lane n = row, i.e. channel, c = 16 r16 + n)
    // reads the tail's states, taps and residual rows while the other threads finish (as XWoQ8: none of these registers
    // is live during the group), then folds the groups as the stores' path does (in order into a total from 0) and does
    // fz::attn_tail's work for tokens t < mst: window = the step's earlier rows of the total, the states before them;
    // s = mac(s, win[i], tap[4 c + i]) from 0 for i = 0..3 (fz::conv_out through formats.hpp's mac: one fma), o =
    // (win[3] + s) * sc into y (attn_out, the job's y), ffn_inp = res + o (res null: not written); the window's last 3
    // saved after token mst - 1 into so, after each earlier token into stok (null: not saved). The window slides in
    // registers: a0..a2 = inputs t-3..t-1 (the states while those are < 0), x3 = row t of the total.
    // VC ignores -ffp-contract=off on res + (x3 + s) * sc and fuses a mad (ledger lesson 17): o's bits pass an XOR with
    // an opaque runtime zero (sc < -1e30f, refused on the host) so that the rounded product is what is added (XWoQ8's).
    SYCL_ESIMD_FUNCTION void tail(int gi, int r16, int ng, int mst, int ldy, float *y) const requires(HAS_TAIL) {
        constexpr auto al = es::properties{es::alignment<16>};
        es::simd<float, 16> s0, s1, s2, w0, w1, w2, w3;
        es::simd<float, MR * 16> rvv;
        if (gi == 0) {
            const es::simd<uint32_t, 16> o3(0u, 12u), o4(0u, 16u);
            const float *sp = tl.si + (size_t)r16 * 48, *tp = tl.cv + (size_t)r16 * 64;
            s0 = es::gather<float, 16>(sp, o3);
            s1 = es::gather<float, 16>(sp, o3 + 4u);
            s2 = es::gather<float, 16>(sp, o3 + 8u);
            w0 = es::gather<float, 16>(tp, o4);
            w1 = es::gather<float, 16>(tp, o4 + 4u);
            w2 = es::gather<float, 16>(tp, o4 + 8u);
            w3 = es::gather<float, 16>(tp, o4 + 12u);
            if (tl.res)
#pragma unroll
                for (int t = 0; t < MR; ++t)
                    if (t < mst) rvv.template select<16, 1>(16 * t) = es::block_load<float, 16>(tl.res + (size_t)t * ldy + r16 * 16, al);
        }
        es::barrier();
        if (gi != 0) return;
        es::simd<float, MR * 16> tot = 0.0f;
        for (int q = 0; q < ng; ++q) tot = tot + es::slm_block_load<float, MR * 16>((uint32_t)(q * MR * 16 * 4));
        auto mac16 = [](const es::simd<float, 16> &acc, const es::simd<float, 16> &a, const es::simd<float, 16> &b) SYCL_ESIMD_FUNCTION {
#ifdef INK_NO_FMA
            const es::simd<float, 16> p = a * b; // (the engine runs no tail in this build: unchecked, VC may contract it)
            return es::simd<float, 16>(acc + p);
#else
            return es::simd<float, 16>(esx::fma(a, b, acc)); // one rounding
#endif
        };
        const uint32_t zmask = (uint32_t)(tl.sc < -1e30f);
        const es::simd<uint32_t, 16> o3(0u, 12u);
        es::simd<float, 16> a0 = s0, a1 = s1, a2 = s2;
#pragma unroll
        for (int t = 0; t < MR; ++t)
            if (t < mst) {
                const es::simd<float, 16> x3 = tot.template select<16, 1>(16 * t);
                es::simd<float, 16> s = mac16(es::simd<float, 16>(0.0f), a0, w0);
                s = mac16(s, a1, w1);
                s = mac16(s, a2, w2);
                s = mac16(s, x3, w3);
                es::simd<float, 16> o = (x3 + s) * tl.sc; // (not const: bit_cast_view)
                es::block_store<float, 16>(y + (size_t)t * ldy + r16 * 16, o);
                if (tl.res) {
                    es::simd<uint32_t, 16> ob = es::simd<uint32_t, 16>(o.template bit_cast_view<uint32_t>()) ^ zmask;
                    const es::simd<float, 16> o_rnd = ob.template bit_cast_view<float>();
                    const es::simd<float, 16> rv16 = rvv.template select<16, 1>(16 * t);
                    es::block_store<float, 16>(tl.fo + (size_t)t * ldy + r16 * 16, rv16 + o_rnd);
                }
                float *sv = t == mst - 1 ? tl.so : tl.stok ? tl.stok + (size_t)t * tl.sst : nullptr;
                if (sv) { // fz::conv_save: win[1..3]
                    sv += (size_t)r16 * 48;
                    es::scatter<float, 16>(sv, o3, a1);
                    es::scatter<float, 16>(sv, o3 + 4u, a2);
                    es::scatter<float, 16>(sv, o3 + 8u, x3);
                }
                a0 = a1; a1 = a2; a2 = x3;
            }
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        constexpr int NGM = 12;
        es::slm_init<NGM * MR * 16 * 4>();
        const int cols = cm & 0xffff, mst = cm >> 16;
        const int ng = cols / 256, gi = (int)it.get_local_id(0), w = (int)it.get_group(0);
        const uint8_t *jW = jb.j[0].W;
        const uint16_t *jP = jb.j[0].P;
        float *jy = jb.j[0].y;
        int jlk = jb.j[0].lk, jrb0 = jb.j[0].rb0;
#pragma unroll
        for (int k = 1; k < EJ_MAX; ++k) {
            if (k < jb.nj && w >= jb.j[k].rb0) {
                jW = jb.j[k].W;
                jP = jb.j[k].P;
                jy = jb.j[k].y;
                jlk = jb.j[k].lk;
                jrb0 = jb.j[k].rb0;
            }
        }
        const int r16 = w - jrb0;
        const int ldy = jlk & 0x3fff, rv = (jlk >> 14) & 0x3fff;
        const int kj = (jlk >> 28) & 3;
        const size_t ps = (size_t)cols * MR;
        const uint16_t *pg = jP + (size_t)gi * 8 * 2 * MR * 16;
        const float *xp = reinterpret_cast<const float *>(jP) + (size_t)gi * 256;
        if constexpr (HAS_TAIL)
            if (tl.cv && gi == 0) { // the tail's taps, states and residual rows into the caches now, read after the group
                constexpr auto pf = es::properties{es::cache_hint_L1<es::cache_hint::cached>, es::cache_hint_L2<es::cache_hint::cached>};
                es::prefetch<float, 64>(tl.cv + (size_t)r16 * 64, pf);
                es::prefetch<float, 32>(tl.si + (size_t)r16 * 48, pf);
                es::prefetch<float, 16>(tl.si + (size_t)r16 * 48 + 32, pf);
                if (tl.res)
#pragma unroll
                    for (int t = 0; t < MR; ++t)
                        if (t < mst) es::prefetch<float, 16>(tl.res + (size_t)t * ldy + r16 * 16, pf);
            }
        es::simd<float, MR * 16> g;
        if (kj == EK_BF) g = group<EK_BF>(jW + ((size_t)r16 * ng + gi) * 8192, pg, ps, xp);
        else if (kj == EK_Q6) g = group<EK_Q6>(jW + ((size_t)r16 * ng + gi) * TG6, pg, ps, xp);
        else g = group<EK_Q8>(jW + ((size_t)r16 * ng + gi) * TG, pg, ps, xp);
        es::slm_block_store<float, MR * 16>((uint32_t)(gi * MR * 16 * 4), g);
        if constexpr (HAS_TAIL)
            if (tl.cv) { // (uniform: every thread of the work-group takes this branch, so all reach its barrier)
                tail(gi, r16, ng, mst, ldy, jy);
                return;
            }
        es::barrier();
        if (gi == 0) {
            es::simd<float, MR * 16> tot = 0.0f;
            if constexpr (MR == 1) { // one token: wide SLM loads covering only initialized [0..ng) slots, exact ascending sum
                if (ng == NGM) {
                    es::simd<float, NGM * 16> sv;
                    sv.template select<128, 1>(0) = es::slm_block_load<float, 128>(0u);
                    sv.template select<64, 1>(128) = es::slm_block_load<float, 64>(512u);
#pragma unroll
                    for (int q = 0; q < NGM; ++q) tot = tot + sv.template select<16, 1>(16 * q);
                } else if (ng == 9) {
                    es::simd<float, 128> sv0 = es::slm_block_load<float, 128>(0u);
                    es::simd<float, 16> sv1 = es::slm_block_load<float, 16>(512u);
#pragma unroll
                    for (int q = 0; q < 8; ++q) tot = tot + sv0.template select<16, 1>(16 * q);
                    tot = tot + sv1;
                } else {
                    for (int q = 0; q < ng; ++q) tot = tot + es::slm_block_load<float, 16>((uint32_t)(q * 64));
                }
            } else
                for (int q = 0; q < ng; ++q) tot = tot + es::slm_block_load<float, MR * 16>((uint32_t)(q * MR * 16 * 4));
            const bool half = rv - r16 * 16 < 16; // a bf16 job's last block of 8 rows
#pragma unroll
            for (int t = 0; t < MR; ++t)
                if (t < mst) {
                    if (half) es::block_store<float, 8>(jy + (size_t)t * ldy + r16 * 16, tot.template select<8, 1>(16 * t));
                    else es::block_store<float, 16>(jy + (size_t)t * ldy + r16 * 16, tot.template select<16, 1>(16 * t));
                }
        }
    }
};
// outputs stored for tokens < mst (default all MR); tl.cv (2-8 tokens, one Q8E job): the convolution tail instead of the
// stores (EjTail; the job's y = attn_out)
template <int MR, int GRF = 128, bool UP = (MR == 1), bool XS = false>
inline sycl::event dgroupej(sycl::queue &q, const EJobs &jb, int cols, int mst = MR, const EjTail &tl = {}) {
    const int ng = cols / 256;
    if (cols % 256 || ng > 12 || jb.nj == 0 || mst < 1 || mst > MR) throw std::runtime_error("xd::dgroupej: shapes");
    if (tl.cv) {
#ifdef INK_NO_FMA
        throw std::runtime_error("xd::dgroupej: tail unsupported in INK_NO_FMA build");
#endif
        const auto a16 = [](const void *p) { return p && reinterpret_cast<uintptr_t>(p) % 16 == 0; };
        const auto a4 = [](const void *p) { return p && reinterpret_cast<uintptr_t>(p) % 4 == 0; };
        const EJob &J = jb.j[0];
        const int ldy = J.lk & 0x3fff, rows = (J.lk >> 14) & 0x3fff, kind = (J.lk >> 28) & 3;
        if (!(MR == 2 || MR == 4) || jb.nj != 1 || kind != EK_Q8 || rows < 16 || rows % 16 || ldy < rows || ldy % 4 || !a16(J.y) || !a4(tl.cv) ||
            !a4(tl.si) || !a4(tl.so) || (tl.stok && (!a4(tl.stok) || tl.sst == 0 || (mst > 2 && tl.sst < size_t{3} * rows))) ||
            (tl.res && (!a16(tl.res) || !a16(tl.fo))) || !(tl.sc >= -1e30f))
            throw std::runtime_error("xd::dgroupej: tail shapes or pointers");
    }
    XDGroupEJ<MR, GRF, UP, XS> fn{jb, cols | (mst << 16), {}};
    if constexpr (XDGroupEJ<MR, GRF, UP, XS>::HAS_TAIL) fn.tl = tl;
    return q.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t)jb.nrb * ng), sycl::range<1>((size_t)ng)), fn);
}
static_assert(sizeof(XDGroupEJ<1, 128, true, true>) == 272 && sizeof(XDGroupEJ<1, 128, true, false>) == 272 &&
                  sizeof(XDGroupEJ<8, 128, false, false>) == 272,
              "XDGroupEJ MR=1 and MR=8 functor sizes must remain 272 bytes (zero spills)");

// The attention output of a one-token step (engine INK_WO_TAIL 1 / 2, 2026-11-28): one Q8E matrix of WO_COLS inputs,
// a work-group per 16 rows, its thread gi group gi. Every value is dgroupej<1, 128, true, true>'s for that one job: the
// same group<EK_Q8> (XDGroupEJ's own code: the input split inside, one DPAS chain from 0 and one fma per block), the
// same fold of the 12 groups in order into a total from 0. Gone: the job search, the format choice, the half block.
// TAIL: thread 0 then does fz::attn_tail's work for its 16 rows (one token, the states of the step's own sequence):
// window = the 3 states st[3 c + 0..2] and the new value, s = mac(s, win[i], tap[4 c + i]) from 0 for i = 0..3 (one
// fma; INK_NO_FMA: the rounded product, then the addition), out = (win[3] + s) * scale, ffn = res + out (res null: a
// block start, ffn not written), saved st[3 c + k] = win[1 + k]
// (si / so: the states of the tail's channel 0, i.e. the application's st + 3 * 2 kd). ob is not written (its one
// reader was attn_tail). Thread 0 prefetches its rows' taps, states and residual when it starts and reads them after its
// group while the other threads finish; one slm_init, the fold's 768 bytes, as XDGroupEJ.
constexpr int WO_COLS = 12 * 256;
template <bool TAIL> struct XWoQ8 {
    const uint8_t *W; const float *x; float *y;
    const float *cv, *si; float *so; const float *res; float *fo;
    float sc;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        constexpr int NG = WO_COLS / 256;
        es::slm_init<NG * 16 * 4>();
        const int gi = (int)it.get_local_id(0), r16 = (int)it.get_group(0);
        constexpr auto al = es::properties{es::alignment<16>};
        if constexpr (TAIL)
            if (gi == 0) { // into the caches now, read after the group (no registers held through it)
                constexpr auto pf = es::properties{es::cache_hint_L1<es::cache_hint::cached>, es::cache_hint_L2<es::cache_hint::cached>};
                es::prefetch<float, 64>(cv + (size_t)r16 * 64, pf);
                es::prefetch<float, 32>(si + (size_t)r16 * 48, pf);
                es::prefetch<float, 16>(si + (size_t)r16 * 48 + 32, pf);
                if (res) es::prefetch<float, 16>(res + (size_t)r16 * 16, pf);
            }
        const es::simd<float, 16> g = XDGroupEJ<1, 128, true, true>{}.template group<EK_Q8>(W + ((size_t)r16 * NG + gi) * TG, nullptr, 0,
                                                                                            x + (size_t)gi * 256);
        es::slm_block_store<float, 16>((uint32_t)(gi * 16 * 4), g);
        es::simd<float, 16> s0, s1, s2, w0, w1, w2, w3, rv; // TAIL, thread 0: lane n = row 16 r16 + n
        if constexpr (TAIL)
            if (gi == 0) {
                const es::simd<uint32_t, 16> o3(0u, 12u), o4(0u, 16u);
                const float *sp = si + (size_t)r16 * 48, *tp = cv + (size_t)r16 * 64;
                s0 = es::gather<float, 16>(sp, o3);
                s1 = es::gather<float, 16>(sp, o3 + 4u);
                s2 = es::gather<float, 16>(sp, o3 + 8u);
                w0 = es::gather<float, 16>(tp, o4);
                w1 = es::gather<float, 16>(tp, o4 + 4u);
                w2 = es::gather<float, 16>(tp, o4 + 8u);
                w3 = es::gather<float, 16>(tp, o4 + 12u);
                if (res) rv = es::block_load<float, 16>(res + (size_t)r16 * 16, al);
            }
        es::barrier();
        if (gi == 0) { // XDGroupEJ's fold (one token, 12 groups)
            es::simd<float, 16> tot = 0.0f;
            es::simd<float, NG * 16> sv;
            sv.template select<128, 1>(0) = es::slm_block_load<float, 128>(0u);
            sv.template select<64, 1>(128) = es::slm_block_load<float, 64>(512u);
#pragma unroll
            for (int q = 0; q < NG; ++q) tot = tot + sv.template select<16, 1>(16 * q);
            if constexpr (!TAIL) es::block_store<float, 16>(y + (size_t)r16 * 16, tot);
            else { // fz::conv_out (no dynamic taps), its sums through formats.hpp's mac(acc, a, b)
                auto mac16 = [](const es::simd<float, 16> &acc, const es::simd<float, 16> &a, const es::simd<float, 16> &b) SYCL_ESIMD_FUNCTION {
#ifdef INK_NO_FMA
                    const es::simd<float, 16> p = a * b; // the rounded product, then the addition
                    return es::simd<float, 16>(acc + p);
#else
                    return es::simd<float, 16>(esx::fma(a, b, acc)); // one rounding
#endif
                };
                es::simd<float, 16> s = mac16(es::simd<float, 16>(0.0f), s0, w0);
                s = mac16(s, s1, w1);
                s = mac16(s, s2, w2);
                s = mac16(s, tot, w3);
                es::simd<float, 16> o = (tot + s) * sc;
                es::block_store<float, 16>(y + (size_t)r16 * 16, o);
                // VC ignores -ffp-contract=off on rv + (tot + s) * sc and fuses into mad(rv, tot+s, sc);
                // XORing o's bits with opaque runtime zero (sc < -1e30f, checked on host) forces rounded o before rv + o
                if (res) {
                    const uint32_t zmask = (uint32_t)(sc < -1e30f);
                    es::simd<uint32_t, 16> ob = es::simd<uint32_t, 16>(o.template bit_cast_view<uint32_t>()) ^ zmask;
                    const es::simd<float, 16> o_rnd = ob.template bit_cast_view<float>();
                    es::block_store<float, 16>(fo + (size_t)r16 * 16, rv + o_rnd);
                }
                float *sp = so + (size_t)r16 * 48; // fz::conv_save: the window's last three
                const es::simd<uint32_t, 16> o3(0u, 12u);
                es::scatter<float, 16>(sp, o3, s1);
                es::scatter<float, 16>(sp, o3 + 4u, s2);
                es::scatter<float, 16>(sp, o3 + 8u, tot);
            }
        }
    }
};
// y: WO_COLS x rows (rows % 16 == 0) times x; TAIL: y = attn_out, the tail's taps cv [rows][4], states si / so [rows][3],
// residual res (null: none) into fo
template <bool TAIL>
inline sycl::event wo_q8(sycl::queue &q, const uint8_t *W, int rows, const float *x, float *y, const float *cv = nullptr,
                         const float *si = nullptr, float *so = nullptr, const float *res = nullptr, float *fo = nullptr,
                         float sc = 0.0f) {
    const auto a16 = [](const void *p) { return p && reinterpret_cast<uintptr_t>(p) % 16 == 0; };
    if (rows < 16 || rows % 16 || !a16(W) || !a16(x) || !a16(y) || (TAIL && (!cv || !si || !so || (res && (!a16(res) || !a16(fo) || !(sc >= -1e30f))))))
        throw std::runtime_error("xd::wo_q8: shapes or pointers");
    constexpr int NG = WO_COLS / 256;
    return q.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t)rows / 16 * NG), sycl::range<1>((size_t)NG)),
                          XWoQ8<TAIL>{W, x, y, cv, si, so, res, fo, sc});
}
} // namespace ink::xd
