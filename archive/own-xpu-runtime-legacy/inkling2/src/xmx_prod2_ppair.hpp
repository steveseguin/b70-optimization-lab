#pragma once
// xmx_prod2_ppair.hpp: Round 15 XPROD2-PPAIR Tier-1 screen. A study header: production xmx_moe.hpp, xmx_nvfp4_dec.hpp and
// engine.hpp are untouched, and nothing the engine builds includes this file.
//
// Target: the prompt expert product xm::XProd2<4, 4, 4, MODE> (xm::prod2; MODE 0 gate|up -> H in parts, MODE 1 down -> y),
// grf_size<256>. Its work-group (SM = 4 token tiles of 16 slots of one expert x SR = 4 row blocks = 16 sub-groups) decodes
// each chunk of KC = 4 steps of its row blocks' NVFP4 weights once into local memory (two buffers, one barrier per chunk);
// every token tile's sub-group reads the decoded B tiles from there. A sub-group = 1 token tile x 1 row block (2 B tiles of
// 16 rows) x NM = 2 DPAS row tiles of 8 slots, with segment sums over xm::SEG = 16 steps.
//
// Two arms, kept strictly apart (ARM):
//   ARM 1 PROD    the producer only. A lane's 8 packed bf16-pair words of one weight step (word j = bf16(v[2j]) |
//                 bf16(v[2j + 1]) << 16, lane n = row n of the 16-row block, v in xm::decode_vals' k order) come from
//                 nvd::DecPP<nvd::DevOps>::words (Win #27's PPAIR decoder: the UE4M3 scale from ONE half conversion,
//                 d = h2f((sc << 7) & 0x3F80) x 2^22 with byte 0x7F -> +0; the pair word (bits(v[2j]) >> 16) |
//                 bits(v[2j + 1]) without the 0xFFFF0000 mask) instead of xm::decode_raw (pl::ue4m3_bits' integer fields,
//                 e = 0 int -> float path and two selects; the masked pack). Note: decode_raw already writes 8 packed
//                 words per lane (8 dword stores), so the arm saves the scale path and the 8 masks, not stores or
//                 conversions (DecPP keeps the 16 half -> float conversions and 16 multiplies). The same 8 words land at the
//                 same local-memory words; the consumer is XProd2's own: joint_matrix_load of A (global, 2-D block) and of
//                 B (local memory, ext_intel_packed, stride 32), joint_matrix_mad, joint_matrix C.
//   ARM 2 DIRECT  ARM 1's producer, and the products as the SIMD16 DPAS builtin
//                 intel_sub_group_bf16_bf16_matrix_mad_k16(short8 a, int8 b, float8 acc) (dpas.8x8, M = 8; IGC
//                 __builtin_IB_sub_group16_fdpas_f_f_bf_bf_8_8, the instruction joint_matrix_mad issues for this tile;
//                 the installed libigc exports _Z40intel_sub_group_bf16_bf16_matrix_mad_k16Dv8_sDv8_iDv8_f):
//                 B = lane n's 8 words read back from the B tile in local memory (BLD 1: one sub-group block read of the
//                 tile's 512 bytes, word j of lane n at tile + 16 j + n; BLD 0: 8 lane loads of the same words);
//                 A = XProd2's own joint_matrix_load (8 x 16 bf16, global 2-D block, ld = cols) handed to the builtin
//                 element by element (work-item element i = row i, column = the lane: bench_prod2_ppair's A probe checks
//                 this on the card against the coordinates IGC reports); C, the segment sums and the totals as float8
//                 (component i = row i, lane n = column n), stored to the words joint_matrix_store(row_major, 16) uses.
//
// Unchanged in both arms (so the same bits as XProd2, in FMA and -DINK_NO_FMA builds alike: nothing here uses mac()):
//   the work-group geometry, nd_range and local memory (2 x SR x 2 x KC x 256 bf16), grf_size<256>, sub-group size 16;
//   the unit assignment (unit u = sgi + i SM SR: step kk = u % KC, matrix j = (u / KC) % 2, row block r = u / (2 KC));
//   xm::fetch16t of chunk c + 1 into registers before chunk c's products and its decode after them; one work-group barrier
//   per chunk; the A addresses (P + t 3 per + part per + 8 m cols + 16 k, ld = cols); c1 and c23 from +0.0f at every
//   segment of SEG = 16 steps (the last one shorter); per step, B tile j and row tile m: c1 = DPAS(c1, x1, w),
//   c23 = DPAS(c23, x2, w), c23 = DPAS(c23, x3, w), in XProd2's order (kk, then m, then j); at a segment's end
//   c1 = c1 + c23 and tot = tot + c1; NM = 2 row tiles always (rows past a tile's count are P's zero rows); the epilogue in
//   the first SM SR 256 floats of the B buffers (the last chunk barrier ended every B read): MODE 0 xm::act(gate, up),
//   split3 of the 16 rows (zeros past the count) into Hp, MODE 1 y[slot][row] for the tile's rows only. Partial
//   super-tiles: sub-groups of tiles mt >= ntl decode, pass every barrier and return before the epilogue.
//
// Exactness: DecPP's words equal decode_raw's for every (code word, scale byte) (tools/test_nvfp4_dec.cpp, and again in
// tools/test_prod2_ppair.cpp on every byte value at every byte position x all 256 scale bytes: -0 halves and the 0x7F
// (-> +0) / 0xFF (-> 240) scales included); the same words land at the same addresses; the DPAS instructions see the same
// operand matrices in the same order; the folds and epilogues are the same operations on the same values.
//
// Host-safe part (no SYCL) first: tools/test_prod2_ppair.cpp includes this header with -DINK_PROD2_PPAIR_HOST_ONLY and runs
// Geo (every index the kernels use) and put_words (the producer) with nvd::HostOps. The device part is for
// tools/benches/{isa,bench}_prod2_ppair.cpp only.
#ifdef INK_PROD2_PPAIR_HOST_ONLY
#ifndef INK_NVFP4_DEC_HOST_ONLY
#define INK_NVFP4_DEC_HOST_ONLY 1
#define INK_PP2_OWNED_NVD_HOST_ONLY 1
#endif
#endif
#include "xmx_nvfp4_dec.hpp"
#ifdef INK_PP2_OWNED_NVD_HOST_ONLY
#undef INK_NVFP4_DEC_HOST_ONLY
#undef INK_PP2_OWNED_NVD_HOST_ONLY
#endif
#include <cstddef>
#include <cstdint>

namespace ink::pp2 {
enum : int { PROD = 1, DIRECT = 2 }; // ARM
constexpr int SEGH = 16;             // xm::SEG (checked against it in the device part)

// Every index XProd2 computes for its local memory, as constexpr functions (the kernels below call exactly these).
template <int SM, int SR, int KC> struct Geo {
    static_assert(SM > 0 && SR > 0 && KC > 0 && SEGH % KC == 0 && (2 * KC) % SM == 0, "pp2::Geo: XProd2's shapes");
    static constexpr int TILE = 128;                 // words of one B tile: 8 pair rows x 16 columns
    static constexpr int BUF = SR * 2 * KC * TILE;   // words of one buffer: SR row blocks x 2 B tiles x KC steps
    static constexpr int NU = 2 * KC / SM;           // units (row block, matrix, step) per sub-group per chunk
    static constexpr int NSG = SM * SR;              // sub-groups per work-group
    static constexpr int SLM_BF = 2 * SR * 2 * KC * 256; // the local accessor's bf16 elements (xm::prod2: two buffers)
    static_assert(2 * BUF * 2 == SLM_BF, "pp2::Geo: two buffers of BUF words");
    static_assert(NSG * 256 <= 2 * BUF, "pp2::Geo: the epilogue's SM SR 256 floats fit the B buffers");
    struct Unit { int kk, j, r; };
    // unit i of sub-group sgi: step kk of the chunk, matrix j (gate|up: 0 gate, 1 up; down: the two 16-row halves), row block r
    static constexpr Unit unit(int sgi, int i) {
        const int u = sgi + i * SM * SR;
        return Unit{u % KC, (u / KC) % 2, u / (2 * KC)};
    }
    // first word of the B tile (row block r, matrix j, step kk) inside a buffer
    static constexpr int tile(int r, int j, int kk) { return ((r * 2 + j) * KC + kk) * TILE; }
    // word jw (values 2 jw, 2 jw + 1) of column n (lane n = weight row n of the block) of that tile in buffer buf
    static constexpr int word(int buf, int r, int j, int kk, int jw, int n) { return buf * BUF + tile(r, j, kk) + jw * 16 + n; }
    // joint_matrix_load's offset (bf16 elements) of that tile: XProd2's buf * BUF * 2 + ((rbi * 2 + j) * KC + kk) * TILE * 2
    static constexpr size_t jm_off(int buf, int r, int j, int kk) { return (size_t)buf * BUF * 2 + (size_t)tile(r, j, kk) * 2; }
    // the tile-layout block (16 weight rows) of row block rbk, matrix j: XProd2::blkof
    static constexpr int blk(int mode, int nff, int rbk, int j) { return mode == 1 ? rbk * 2 + j : j * (nff / 16) + rbk; }
    // the output row of lane n of row block rbk, matrix j (MODE 1: y's column; MODE 0's gate|up rows likewise)
    static constexpr int out_row(int mode, int nff, int rbk, int j, int n) { return (mode == 1 ? rbk * 32 + j * 16 : j * nff + rbk * 16) + n; }
};
// lane n's B word jw inside a tile: the sub-group block read order (block jw = 16 consecutive words, lane n the n-th)
constexpr int bword(int jw, int n) { return jw * 16 + n; }
// the epilogue word of row i of row tile m, column n (joint_matrix_store row_major, stride 16, at m x 128)
constexpr int c_slm(int m, int i, int n) { return m * 128 + i * 16 + n; }

// the producer of both arms: DecPP's 8 words of one (code word, scale byte) step at o[jw * os] (MUT: nvd::DecPP's
// mutation-test defects, host test only)
template <class O, int MUT = 0> inline void put_words(uint64_t cw, uint32_t sc, uint32_t *o, int os) {
    uint32_t w[8];
    nvd::DecPP<O, MUT>::words(cw, sc, w);
    for (int jw = 0; jw < 8; ++jw) o[jw * os] = w[jw]; // constant trip count: unrolled (no pragma: the host test's g++)
}
} // namespace ink::pp2

#ifndef INK_PROD2_PPAIR_HOST_ONLY
#include <sycl/ext/oneapi/experimental/address_cast.hpp>
#include <sycl/ext/oneapi/matrix/matrix.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <stdexcept>

typedef short pp2_short8 __attribute__((ext_vector_type(8)));
typedef float pp2_float8 __attribute__((ext_vector_type(8)));
typedef unsigned int pp2_uint8 __attribute__((ext_vector_type(8)));
#ifdef __SYCL_DEVICE_ONLY__
// OpenCL cl_intel_subgroup_matrix_multiply_accumulate, sub-group size 16, M = 8, bf16 x bf16 -> fp32 (IGC BiF
// _Z40intel_sub_group_bf16_bf16_matrix_mad_k16Dv8_sDv8_iDv8_f -> __builtin_IB_sub_group16_fdpas_f_f_bf_bf_8_8): component i
// of a = row i (lane k = column k), component j of b = rows 2j, 2j + 1 (lane n = column n), component i of acc / result
// = row i (lane n = column n)
SYCL_EXTERNAL pp2_float8 intel_sub_group_bf16_bf16_matrix_mad_k16(pp2_short8 a, nvd_int8 b, pp2_float8 acc);
#endif

namespace ink::pp2 {
namespace jm = sycl::ext::oneapi::experimental::matrix;
using bf = sycl::ext::oneapi::bfloat16;
static_assert(SEGH == xm::SEG, "pp2: SEG");

inline pp2_float8 zero8() {
    pp2_float8 z;
#pragma unroll
    for (int i = 0; i < 8; ++i) z[i] = 0.0f; // +0.0f, as joint_matrix_fill(0.0f)
    return z;
}
inline pp2_float8 dpas8(pp2_short8 a, nvd_int8 b, pp2_float8 c) { // C[i][lane] += sum_k A[i][k] B[k][lane]: one dpas.8x8
#ifdef __SYCL_DEVICE_ONLY__
    return intel_sub_group_bf16_bf16_matrix_mad_k16(a, b, c);
#else
    (void)a; (void)b;
    return c; // host compilation of the kernel only (never runs)
#endif
}
// the 8 elements of a joint_matrix A tile (8 x 16 bf16) in work-item element order (production XFull's apply pattern:
// a counter over the elements into a private array, every index constant after unrolling)
template <class A> inline pp2_short8 a_vec(sycl::sub_group sg, A &a) {
    short t[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    int e = 0;
    jm::joint_matrix_apply(sg, a, [&](bf &y) { t[e] = sycl::bit_cast<short>(y); ++e; });
    pp2_short8 s;
#pragma unroll
    for (int i = 0; i < 8; ++i) s[i] = t[i];
    return s;
}
// lane ln's 8 B words of the tile at p (local memory, 512-byte aligned): word jw at p[bword(jw, ln)]
template <int BLD> inline nvd_int8 load_b(const uint32_t *p, int ln) {
#ifdef __SYCL_DEVICE_ONLY__
    if constexpr (BLD == 1) { // block jw of 16 consecutive words, lane ln its ln-th: p[bword(jw, ln)]
        (void)ln;
        const auto mp = sycl::ext::oneapi::experimental::static_address_cast<sycl::access::address_space::local_space>(p);
        return sycl::bit_cast<nvd_int8>(__spirv_SubgroupBlockReadINTEL<pp2_uint8>(mp.get_decorated()));
    }
#endif
    nvd_int8 b; // BLD 0 (and the host compilation of BLD 1)
#pragma unroll
    for (int jw = 0; jw < 8; ++jw) b[jw] = (int)p[bword(jw, ln)];
    return b;
}

// XProd2<SM, SR, KC, MODE, NM = 2, ABL = 0> with the arm's producer / consumer (ARM 1 PROD, ARM 2 DIRECT; BLD: ARM 2's B read)
template <int SM, int SR, int KC, int MODE, int ARM, int BLD = 1> struct XProd2PP {
    static_assert(SEGH % KC == 0 && (2 * KC) % SM == 0, "pp2::XProd2PP: XProd2's shapes");
    static_assert(MODE == 0 || MODE == 1, "pp2::XProd2PP: MODE 0 gate|up, 1 down");
    static_assert(ARM == PROD || ARM == DIRECT, "pp2::XProd2PP: ARM 1 PROD or 2 DIRECT");
    static_assert(BLD == 0 || BLD == 1, "pp2::XProd2PP: BLD 0 lane loads, 1 sub-group block read");
    static_assert(ARM == DIRECT || BLD == 1, "pp2::XProd2PP: BLD is ARM 2's only");
    static constexpr int NM = 2;
    using G = Geo<SM, SR, KC>;
    const uint8_t *W; size_t estride; int cols, nff;
    MoeGroups g; xm::Super st;
    const uint16_t *P; xm::ActOp op; uint16_t *Hp; float *Y; int ldy;
    sycl::local_accessor<sycl::vec<uint32_t, 4>, 1> bs;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};
    }
    int blkof(int rbk, int j) const { return G::blk(MODE, nff, rbk, j); }
    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<2> it) const {
        const int w = (int)it.get_group(0);
        if (w >= st.count[0]) return;
        const auto sg = it.get_sub_group();
        const int sgi = (int)sg.get_group_linear_id(), ln = (int)sg.get_local_linear_id();
        const int mt = sgi % SM, rbi = sgi / SM, rb0 = (int)it.get_group(1) * SR;
        const int t0 = st.t0[w], ntl = st.n[w], e = g.tile_exp[t0];
        const int t = t0 + mt;
        const bool active = mt < ntl;
        const int cnt = active ? g.tile_n[t] : 0;
        const int steps = cols / 16, nch = steps / KC;
        const uint8_t *We = W + (size_t)e * estride;
        uint32_t *bw = reinterpret_cast<uint32_t *>(&bs[0]);
        xm::Raw raw[G::NU];
        auto fetch = [&](int c) {
#pragma unroll
            for (int i = 0; i < G::NU; ++i) {
                const typename G::Unit u = G::unit(sgi, i);
                raw[i] = xm::fetch16t(We + (size_t)blkof(rb0 + u.r, u.j) * steps * xm::TB, c * KC + u.kk, ln);
            }
        };
        auto put = [&](int buf) { // both arms: PPAIR's words (XProd2: xm::decode_raw), the same addresses
#pragma unroll
            for (int i = 0; i < G::NU; ++i) {
                const typename G::Unit u = G::unit(sgi, i);
                put_words<nvd::DevOps>(raw[i].cw, raw[i].sc, bw + G::word(buf, u.r, u.j, u.kk, 0, ln), 16);
            }
        };
        auto lp = [&](size_t off) {
            return sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(
                reinterpret_cast<bf *>(&bs[0]) + off);
        };
        const size_t per = (size_t)16 * cols;
        const bf *Pt = reinterpret_cast<const bf *>(P) + (size_t)(active ? t : t0) * 3 * per;
        auto gp = [](const bf *p) { return sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(p); };
        using A = jm::joint_matrix<sycl::sub_group, bf, jm::use::a, 8, 16, jm::layout::row_major>;
        const int rbk = rb0 + rbi;
        // the epilogue's shared tails (XProd2's code): the tile's sums are at sp[c_slm(m, i, n)] = sp[(8 m + i) 16 + n]
        [[maybe_unused]] auto h_out = [&](const float *sp) { // MODE 0: H of the 16 rows in parts (zeros past the count)
            const size_t ph = (size_t)16 * nff;
            uint16_t *ho = Hp + (size_t)t * 3 * ph + rbk * 16 + ln;
            for (int r = 0; r < 16; ++r) {
                const float v = r < cnt ? sp[r * 16 + ln] : 0.0f;
                uint16_t a, b, d;
                split3(v, a, b, d);
                ho[(size_t)r * nff] = a; ho[ph + (size_t)r * nff] = b; ho[2 * ph + (size_t)r * nff] = d;
            }
        };
        [[maybe_unused]] auto y_out = [&](const float *sp, int j) { // MODE 1: y[slot][row] of the tile's rows
            const int row = G::out_row(MODE, nff, rbk, j, ln);
            for (int r = 0; r < cnt; ++r) {
                const int slot = g.slots[g.tile_s0[t] + r];
                Y[(size_t)slot * ldy + row] = sp[r * 16 + ln];
            }
        };
        if constexpr (ARM == PROD) {
            // ---- ARM 1: XProd2's consumer (joint_matrix), line for line ----
            using C = jm::joint_matrix<sycl::sub_group, float, jm::use::accumulator, 8, 16>;
            using B = jm::joint_matrix<sycl::sub_group, bf, jm::use::b, 16, 16, jm::layout::ext_intel_packed>;
            C c1[2][NM], c23[2][NM], tot[2][NM];
#pragma unroll
            for (int j = 0; j < 2; ++j)
#pragma unroll
                for (int m = 0; m < NM; ++m) jm::joint_matrix_fill(sg, tot[j][m], 0.0f);
            fetch(0);
            put(0);
            sycl::group_barrier(it.get_group());
            int c = 0;
            for (int s0 = 0; s0 < steps; s0 += SEGH) {
                const int ce = sycl::min(steps, s0 + SEGH) / KC;
#pragma unroll
                for (int j = 0; j < 2; ++j)
#pragma unroll
                    for (int m = 0; m < NM; ++m) { jm::joint_matrix_fill(sg, c1[j][m], 0.0f); jm::joint_matrix_fill(sg, c23[j][m], 0.0f); }
                for (; c < ce; ++c) {
                    const int buf = c & 1;
                    if (c + 1 < nch) fetch(c + 1);
                    if (active) {
#pragma unroll
                        for (int kk = 0; kk < KC; ++kk) {
                            const int k = c * KC + kk;
                            B b[2];
#pragma unroll
                            for (int j = 0; j < 2; ++j) jm::joint_matrix_load(sg, b[j], lp(G::jm_off(buf, rbi, j, kk)), 32);
#pragma unroll
                            for (int m = 0; m < NM; ++m) {
                                A a0, a1, a2;
                                const bf *pa = Pt + (size_t)(m * 8) * cols + (size_t)k * 16;
                                jm::joint_matrix_load(sg, a0, gp(pa), cols);
                                jm::joint_matrix_load(sg, a1, gp(pa + per), cols);
                                jm::joint_matrix_load(sg, a2, gp(pa + 2 * per), cols);
#pragma unroll
                                for (int j = 0; j < 2; ++j) {
                                    jm::joint_matrix_mad(sg, c1[j][m], a0, b[j], c1[j][m]);
                                    jm::joint_matrix_mad(sg, c23[j][m], a1, b[j], c23[j][m]);
                                    jm::joint_matrix_mad(sg, c23[j][m], a2, b[j], c23[j][m]);
                                }
                            }
                        }
                    }
                    if (c + 1 < nch) put(buf ^ 1);
                    sycl::group_barrier(it.get_group());
                }
#pragma unroll
                for (int j = 0; j < 2; ++j)
#pragma unroll
                    for (int m = 0; m < NM; ++m) {
                        jm::joint_matrix_apply(sg, c1[j][m], c23[j][m], [](float &x, float &y) { x = x + y; });
                        jm::joint_matrix_apply(sg, tot[j][m], c1[j][m], [](float &x, float &y) { x = x + y; });
                    }
            }
            if (!active) return;
            // the final chunk barrier above ended every read of bs: its first SM SR 256 floats hold the epilogue
            float *sp = reinterpret_cast<float *>(&bs[0]) + (size_t)sgi * 256;
            auto lps = [&](int off) {
                return sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(sp + off);
            };
            if constexpr (MODE == 0) {
                const bool sc = op.escale != nullptr;
                const float sv = sc ? op.escale[e] : 1.0f, beta = op.beta, lb = op.lb;
#pragma unroll
                for (int m = 0; m < NM; ++m) {
                    jm::joint_matrix_apply(sg, tot[0][m], tot[1][m], [=](float &x, float &y) { x = xm::act(x, y, sv, sc, beta, lb); });
                    jm::joint_matrix_store(sg, tot[0][m], lps(c_slm(m, 0, 0)), 16, jm::layout::row_major);
                }
                sycl::group_barrier(sg);
                h_out(sp);
            } else {
#pragma unroll
                for (int j = 0; j < 2; ++j) {
#pragma unroll
                    for (int m = 0; m < NM; ++m) jm::joint_matrix_store(sg, tot[j][m], lps(c_slm(m, 0, 0)), 16, jm::layout::row_major);
                    sycl::group_barrier(sg);
                    y_out(sp, j);
                    sycl::group_barrier(sg);
                }
            }
        } else {
            // ---- ARM 2: the DPAS builtin on B words from local memory, A from joint_matrix_load, C as float8 ----
            pp2_float8 c1[2][NM], c23[2][NM], tot[2][NM];
#pragma unroll
            for (int j = 0; j < 2; ++j)
#pragma unroll
                for (int m = 0; m < NM; ++m) tot[j][m] = zero8();
            fetch(0);
            put(0);
            sycl::group_barrier(it.get_group());
            int c = 0;
            for (int s0 = 0; s0 < steps; s0 += SEGH) {
                const int ce = sycl::min(steps, s0 + SEGH) / KC;
#pragma unroll
                for (int j = 0; j < 2; ++j)
#pragma unroll
                    for (int m = 0; m < NM; ++m) { c1[j][m] = zero8(); c23[j][m] = zero8(); }
                for (; c < ce; ++c) {
                    const int buf = c & 1;
                    if (c + 1 < nch) fetch(c + 1);
                    if (active) {
#pragma unroll
                        for (int kk = 0; kk < KC; ++kk) {
                            const int k = c * KC + kk;
                            nvd_int8 b[2];
#pragma unroll
                            for (int j = 0; j < 2; ++j) b[j] = load_b<BLD>(bw + G::word(buf, rbi, j, kk, 0, 0), ln);
#pragma unroll
                            for (int m = 0; m < NM; ++m) {
                                A a0, a1, a2;
                                const bf *pa = Pt + (size_t)(m * 8) * cols + (size_t)k * 16;
                                jm::joint_matrix_load(sg, a0, gp(pa), cols);
                                jm::joint_matrix_load(sg, a1, gp(pa + per), cols);
                                jm::joint_matrix_load(sg, a2, gp(pa + 2 * per), cols);
                                const pp2_short8 x0 = a_vec(sg, a0), x1 = a_vec(sg, a1), x2 = a_vec(sg, a2);
#pragma unroll
                                for (int j = 0; j < 2; ++j) {
                                    c1[j][m] = dpas8(x0, b[j], c1[j][m]);
                                    c23[j][m] = dpas8(x1, b[j], c23[j][m]);
                                    c23[j][m] = dpas8(x2, b[j], c23[j][m]);
                                }
                            }
                        }
                    }
                    if (c + 1 < nch) put(buf ^ 1);
                    sycl::group_barrier(it.get_group());
                }
#pragma unroll
                for (int j = 0; j < 2; ++j)
#pragma unroll
                    for (int m = 0; m < NM; ++m) {
                        c1[j][m] = c1[j][m] + c23[j][m];   // joint_matrix_apply(c1, c23): x = x + y
                        tot[j][m] = tot[j][m] + c1[j][m];  // joint_matrix_apply(tot, c1): x = x + y
                    }
            }
            if (!active) return;
            float *sp = reinterpret_cast<float *>(&bs[0]) + (size_t)sgi * 256;
            if constexpr (MODE == 0) {
                const bool sc = op.escale != nullptr;
                const float sv = sc ? op.escale[e] : 1.0f, beta = op.beta, lb = op.lb;
#pragma unroll
                for (int m = 0; m < NM; ++m)
#pragma unroll
                    for (int i = 0; i < 8; ++i) sp[c_slm(m, i, ln)] = xm::act(tot[0][m][i], tot[1][m][i], sv, sc, beta, lb);
                sycl::group_barrier(sg);
                h_out(sp);
            } else {
#pragma unroll
                for (int j = 0; j < 2; ++j) {
#pragma unroll
                    for (int m = 0; m < NM; ++m)
#pragma unroll
                        for (int i = 0; i < 8; ++i) sp[c_slm(m, i, ln)] = tot[j][m][i];
                    sycl::group_barrier(sg);
                    y_out(sp, j);
                    sycl::group_barrier(sg);
                }
            }
        }
    }
};

// = xm::prod2<SM, SR, KC, MODE> (the same nd_range, local memory and arguments) with the arm's kernel
template <int SM, int SR, int KC, int MODE, int ARM, int BLD = 1>
inline sycl::event prod2pp(sycl::queue &q, const uint8_t *W, size_t estride, int cols, int nff, int nrb, MoeGroups g, xm::Super st,
                           int stb, const uint16_t *P, xm::ActOp op, uint16_t *Hp, float *Y, int ldy) {
    if (cols <= 0 || cols % (16 * KC) || nrb <= 0 || nrb % SR || st.sm != SM || stb < 0) throw std::runtime_error("pp2::prod2pp: shapes");
    if (MODE == 0 && (nff <= 0 || nff % 16 || nrb != nff / 16)) throw std::runtime_error("pp2::prod2pp: gate|up needs nrb = nff / 16");
    if (MODE == 1 && ldy < nrb * 32) throw std::runtime_error("pp2::prod2pp: down needs ldy >= nrb x 32");
    if (!W || !P || (MODE == 0 && !Hp) || (MODE == 1 && !Y)) throw std::runtime_error("pp2::prod2pp: missing pointers");
    return q.submit([&](sycl::handler &h) {
        static_assert(Geo<SM, SR, KC>::SLM_BF % 8 == 0, "pp2::prod2pp: SLM_BF must be a multiple of 8 halfwords (16 B)");
        sycl::local_accessor<sycl::vec<uint32_t, 4>, 1> bs((size_t)Geo<SM, SR, KC>::SLM_BF / 8, h);
        h.parallel_for(sycl::nd_range<2>(sycl::range<2>((size_t)stb, (size_t)(nrb / SR) * SM * SR * 16), sycl::range<2>(1, SM * SR * 16)),
                       XProd2PP<SM, SR, KC, MODE, ARM, BLD>{W, estride, cols, nff, g, st, P, op, Hp, Y, ldy, bs});
    });
}

// PP2_PROBE_COORD 0: the probe checks the values only (if IGC rejects the coordinate query on an A matrix); the bench
// prints which form ran
#ifdef PP2_PROBE_COORD
inline constexpr bool PROBE_COORD = (PP2_PROBE_COORD != 0);
#else
inline constexpr bool PROBE_COORD = true;
#endif
// The A probe (bench_prod2_ppair, section Q): one sub-group loads an 8 x 16 A tile (ld) as XProd2 does, then writes
// a_vec's element i of lane n to o[n * 8 + i] and the coordinates IGC reports for that element (the Intel coordinate
// apply) to rc[(n * 8 + i) * 2 + {0, 1}]. ARM 2's operand is right iff o[n * 8 + i] = src[i * ld + n] and rc = (i, n).
struct AProbe {
    const uint16_t *src; int ld; uint16_t *o; uint32_t *rc;
    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int ln = (int)sg.get_local_linear_id();
        using A = jm::joint_matrix<sycl::sub_group, bf, jm::use::a, 8, 16, jm::layout::row_major>;
        A a;
        jm::joint_matrix_load(sg, a, sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(
                                         reinterpret_cast<const bf *>(src)), ld);
        const pp2_short8 s = a_vec(sg, a);
#pragma unroll
        for (int i = 0; i < 8; ++i) o[ln * 8 + i] = (uint16_t)s[i];
        if constexpr (PROBE_COORD) {
            int e = 0;
            sycl::ext::intel::experimental::matrix::joint_matrix_apply(sg, a, [&](bf &, size_t row, size_t col) {
                rc[(ln * 8 + e) * 2] = (uint32_t)row;
                rc[(ln * 8 + e) * 2 + 1] = (uint32_t)col;
                ++e;
            });
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) { rc[(ln * 8 + i) * 2] = (uint32_t)i; rc[(ln * 8 + i) * 2 + 1] = (uint32_t)ln; } // values only
        }
    }
};
inline sycl::event a_probe(sycl::queue &q, const uint16_t *src, int ld, uint16_t *o, uint32_t *rc) {
    if (!src || !o || !rc || ld < 16) throw std::runtime_error("pp2::a_probe: arguments");
    return q.parallel_for(sycl::nd_range<1>(16, 16), AProbe{src, ld, o, rc});
}
} // namespace ink::pp2
#endif // INK_PROD2_PPAIR_HOST_ONLY
