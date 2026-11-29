#pragma once
// xmx_small3_ppair.hpp: Round 15 R15-XSMALL3-PPAIR screen. This is a study header: production xmx_moe.hpp and
// engine.hpp are untouched.
// XSmall3P is the engine's 2-8-token NVFP4 expert product xm::small3<8, MODE, 4, 1, 0, 2>, which is
// XSmall3<MMAX 8, MODE, SR 4, PF 1, FUSE 0, DV 2, HIN false>: B tiles in registers, no local memory, no barrier,
// segments of K in parallel, passes of 1 step. Two changes:
//   (a) the R14-A1 PPAIR decoder (nvd::DecPP, xmx_nvfp4_dec.hpp, bit for bit the incumbent's words) delivers each
//       step's two B operands as the 8 packed bf16 pair words of the lane's column, and
//   (b) the SG16 BF16 DPAS builtins of cl_intel_subgroup_matrix_multiply_accumulate run every tile width M in
//       {1, 2, 4, 8}: dpas_m<M>(shortM a, int8 b, floatM acc). M = 1 uses short / float.
// These replace joint_matrix_apply-built B tiles, joint_matrix_mad and the joint_matrix C tiles.
//
// What stays as production (xmx_moe.hpp XSmall3::operator() / body<M>; every line has a counterpart below):
//   grid (tiles) x ((nrb / SR) nseg SR 16) and work-group SR x 16; group gi -> segment gi % nseg and row block
//   (gi / nseg) SR + sgi. Weight blocks blkof(rbk, j) (gate|up: j nff / 16 + rbk, the gate and up rows of one 16-row
//   block; down: 2 rbk + j, 32 consecutive rows). xm::fetchn<PF> of both streams at k0, then each pass of PF steps
//   fetches the next pass at k0 + min(b + PF, ns - PF) first. Tile rows by count (1 / 2 / 4 / 8). A row r of part p at
//   step kk is P + (row0 + r) cols + 16 (k0 + kk) + p pp, with row0 = tile_s0[t] or 0 with `one`. Per step and B tile
//   j: c1[j] = DPAS(c1[j], x0, Bj), c23[j] = DPAS(c23[j], x1, Bj), c23[j] = DPAS(c23[j], x2, Bj), in production's
//   order (B tile 0 first). At the segment's end c1[j] = c1[j] + c23[j] element by element, and its M rows go to
//   S + (t nseg + seg) MMAX ncol + colof(rbk, j) + m ncol + n, padded rows m >= cnt included. small_fold_act_c and
//   ffn_tail's YSeg then read S unchanged.
// Why the bits are the same:
//   B   DecPP's word j is (bf16 of value 2j) | (bf16 of value 2j + 1) << 16, equal to xm::decode_vals' top halves
//       (tools/test_nvfp4_dec.cpp: all 65,536 (place, code, scale) cases plus 2^21 random steps, signed zero, 0x7F -> +0,
//       0xFF -> 240). The packed B tile's element e of lane n, which DV 2's joint_matrix_apply writes as value e
//       (bench_xm3), is halfword e of the lane's 8 dwords. That makes it word e / 2 of the int8 operand
//       (Win #27: XFull PPAIR + dpas1 was bit-exact on the card, 24/24 pairs).
//   A   joint_matrix<bf, use::a, M, 16, row_major> loaded at stride cols holds A[r][k] = p[r cols + k] as element r of
//       lane k. The builtin's shortM A operand is the same: component r of lane k = A[r][k]. Successive A rows are
//       cols apart, not contiguous, so ABR loads each row r with its own sub-group block read of 16 halfwords at
//       p + r cols (lane k gets p[r cols + k]); every row address is 4-byte aligned for an aligned P with even cols and
//       pp (nvd::a_ok). Otherwise the A load is production's joint_matrix_load, and its M elements are moved into the
//       vector in element order.
//   C   floatM component m of lane n = C[m][n], starting at +0 (joint_matrix_fill 0.0f); the fold is the same IEEE
//       add per element (joint_matrix_apply u = u + v); the stores write the M x 16 words joint_matrix_store writes.
//   DPAS joint_matrix_mad of an M x 16 x 16 bf16 tile is the same dpas.8xM instruction
//       (__builtin_IB_sub_group16_fdpas_f_f_bf_bf_8_M) on the same accumulator, A and B. Every accumulator chain gets
//       the same operations in the same order, and rows do not interact (bench_xm1), so a padded row changes nothing.
//   No multiply-add is involved: the decoder's products are exact (the -DINK_NO_FMA build gives the same bits).
// Templates: XSmall3P<MMAX (1 or 8), MODE (0 gate|up, 1 down), SR = 4, PF = 1, ABR = ABR_DEF>. ABR is a bit mask over
// the widths (bit 0: M = 1, 1: M = 2, 2: M = 4, 3: M = 8). A set bit loads that width's A rows with per-row sub-group
// block reads (Win #27's ALD 1); a clear bit uses joint_matrix_load plus an element-order move. The default 0x1 is
// block reads for M = 1 (Win #27's measured winner), production's joint_matrix_load for M >= 2. The bench times
// 0x0 / 0x1 / 0x3 / 0xF.
// Register budget: the same live set as production's body<8> (4 floatM accumulators, two 8-word B operands, three
// shortM A operands, two fetched steps per stream), grf_size<128> requested explicitly. Zero local memory and zero
// barriers by construction. The 0-spill check is isa_small3_ppair (the dump) and bench_small3_ppair (R. lines).
//
// The host-safe part (no SYCL) comes first: the step schedule seg_body / run_sg and every index map, written over an
// operations policy O. The card instantiates them with DevSG (one lane of a sub-group). tools/test_small3_ppair.cpp
// includes this header with -DINK_SMALL3_PPAIR_HOST_ONLY and runs the same templates over a 16-lane host emulation,
// against an independent host transcription of production XSmall3.
#include <cstddef>
#include <cstdint>
#if defined(INK_SMALL3_PPAIR_HOST_ONLY) && !defined(INK_NVFP4_DEC_HOST_ONLY)
#define INK_NVFP4_DEC_HOST_ONLY 1
#define INK_S3P_OWNED_NVD_HOST_ONLY 1
#endif
#include "xmx_nvfp4_dec.hpp" // nvd::DecPP (host-safe); with the device part also DevOps, b_operand, load_a, dpas1
#ifdef INK_S3P_OWNED_NVD_HOST_ONLY
#undef INK_NVFP4_DEC_HOST_ONLY
#undef INK_S3P_OWNED_NVD_HOST_ONLY
#endif

#if defined(__clang__)
#define INK_S3P_UNROLL _Pragma("unroll")
#else
#define INK_S3P_UNROLL
#endif

namespace ink::s3p {
constexpr int SEG = 16, TB = 144, TP = 4; // xm::SEG (steps per segment), xm::TB (bytes per 16-row block step), xm::TP
constexpr int ABR_DEF = 0x1;              // per-width A load: block reads for M = 1, joint_matrix_load for M >= 2
constexpr int imin(int a, int b) { return a < b ? a : b; }
// XSmall3's tile width for a tile of cnt rows (body<1 / 2 / 4 / 8>; MMAX 1: always 1)
constexpr int width_of(int mmax, int cnt) { return mmax == 1 || cnt <= 1 ? 1 : cnt <= 2 ? 2 : cnt <= 4 ? 4 : 8; }
// ABR bit of width M
constexpr int wbit(int m) { return m == 1 ? 0 : m == 2 ? 1 : m == 4 ? 2 : 3; }
// XSmall3::blkof / colof: weight block (16 rows) of B tile j of row block rbk, its first output column
template <int MODE> constexpr int blkof(int nff, int rbk, int j) { return MODE == 1 ? rbk * 2 + j : j * (nff / 16) + rbk; }
template <int MODE> constexpr int colof(int nff, int rbk, int j) { return MODE == 1 ? rbk * 32 + j * 16 : j * nff + rbk * 16; }
// a work-group's segment and a sub-group's row block (XSmall3::operator())
struct Place { int steps, nseg, seg, rbk, k0, ns; };
constexpr Place place(int cols, int gi, int sgi, int sr) {
    const int steps = cols / 16, nseg = (steps + SEG - 1) / SEG, seg = gi % nseg, k0 = seg * SEG;
    return Place{steps, nseg, seg, (gi / nseg) * sr + sgi, k0, imin(SEG, steps - k0)};
}
// the next pass's first step (XSmall3::body: kn)
constexpr int next_pass(int k0, int b, int ns, int pf) { return k0 + imin(b + pf, ns - pf); }
// A: halfword offset of part p (stride pp), tile row r, step kk of the segment from pa = P + row0 cols + 16 k0
constexpr size_t a_off(int p, size_t pp, int r, int cols, int kk) { return (size_t)p * pp + (size_t)r * (size_t)cols + (size_t)kk * 16; }
// S: (tile t, segment seg) slab, then row m / lane n of a B tile's 16 columns from its first column
constexpr size_t s_base(int t, int nseg, int seg, int mmax, int ncol) { return (size_t)(t * nseg + seg) * (size_t)mmax * (size_t)ncol; }
constexpr size_t s_off(int m, int ncol, int n) { return (size_t)m * (size_t)ncol + (size_t)n; }
// the launch rule: production's (cols % 16, nrb % SR, (steps % SEG) % PF, SEG % PF) with positive sizes
constexpr bool shape_ok(int cols, int nrb, int sr, int pf) {
    if (cols <= 0 || cols % 16 || nrb <= 0 || sr <= 0 || nrb % sr || pf <= 0) return false;
    const int steps = cols / 16;
    return (steps % SEG) % pf == 0 && SEG % pf == 0;
}
// the kernel's arguments as raw pointers (MoeGroups' tile arrays) for the shared code
struct Job {
    const uint8_t *W; size_t estride; int cols, nff, ncol;
    const int32_t *ntiles, *tile_n, *tile_s0, *tile_exp;
    const uint16_t *P; size_t pp; bool one; float *S;
};

// One sub-group's segment: production XSmall3::body<M> (DV 2) with O's operations. O provides Raw, A<M>, C<M>,
// fetch<PF>(w, k, Raw *), bop(Raw) (the B operand), load_a<M>(p) (A rows at p + r cols), dpas<M>(A, B, C),
// zero<M>(), add<M>(C, C) and store<M>(so, C).
// MUT != 0: deliberate schedule defects for the host test's sensitivity check (never instantiated on the card):
//   1 c23 takes part 2 before part 1, 2 the two B operands swapped, 3 the next pass fetched one step late,
//   4 x0 read from part 1, 5 c1 = c23 + c23 (the part 0 chain dropped at the fold)
template <int M, int PF, int MUT = 0, class O>
inline void seg_body(const O &o, const uint8_t *w0, const uint8_t *w1, int k0, int ns, const uint16_t *pa, size_t pp, int cols, float *so,
                     float *so1) {
    using Raw = typename O::Raw;
    using A = typename O::template A<M>;
    using C = typename O::template C<M>;
    Raw r0[PF], r1[PF];
    o.template fetch<PF>(w0, k0, r0);
    o.template fetch<PF>(w1, k0, r1);
    C c1a = o.template zero<M>(), c23a = o.template zero<M>(), c1b = o.template zero<M>(), c23b = o.template zero<M>();
    for (int b = 0; b < ns; b += PF) {
        Raw n0[PF], n1[PF];
        int kn = next_pass(k0, b, ns, PF);
        if constexpr (MUT == 3) kn = k0 + imin(b + PF + 1, ns - PF);
        o.template fetch<PF>(w0, kn, n0);
        o.template fetch<PF>(w1, kn, n1);
        INK_S3P_UNROLL
        for (int i = 0; i < PF; ++i) {
            const int kk = b + i;
            auto bw0 = o.bop(r0[i]);
            auto bw1 = o.bop(r1[i]);
            if constexpr (MUT == 2) { const auto t = bw0; bw0 = bw1; bw1 = t; }
            const A x0 = o.template load_a<M>(pa + a_off(MUT == 4 ? 1 : 0, pp, 0, cols, kk));
            const A x1 = o.template load_a<M>(pa + a_off(1, pp, 0, cols, kk));
            const A x2 = o.template load_a<M>(pa + a_off(2, pp, 0, cols, kk));
            c1a = o.template dpas<M>(x0, bw0, c1a);
            if constexpr (MUT == 1) {
                c23a = o.template dpas<M>(x2, bw0, c23a);
                c23a = o.template dpas<M>(x1, bw0, c23a);
            } else {
                c23a = o.template dpas<M>(x1, bw0, c23a);
                c23a = o.template dpas<M>(x2, bw0, c23a);
            }
            c1b = o.template dpas<M>(x0, bw1, c1b);
            c23b = o.template dpas<M>(x1, bw1, c23b);
            c23b = o.template dpas<M>(x2, bw1, c23b);
        }
        INK_S3P_UNROLL
        for (int i = 0; i < PF; ++i) { r0[i] = n0[i]; r1[i] = n1[i]; }
    }
    if constexpr (MUT == 5) {
        o.template store<M>(so, o.template add<M>(c23a, c23a));
        o.template store<M>(so1, o.template add<M>(c23b, c23b));
    } else {
        o.template store<M>(so, o.template add<M>(c1a, c23a));
        o.template store<M>(so1, o.template add<M>(c1b, c23b));
    }
}
// One sub-group (tile t, work-group column gi, sub-group sgi): production XSmall3::operator() (FUSE 0, HIN false)
template <int MMAX, int MODE, int SR, int PF, int MUT = 0, class O> inline void run_sg(const O &o, const Job &j, int t, int gi, int sgi) {
    static_assert(MMAX == 1 || MMAX == 8, "s3p::run_sg: MMAX 1 or 8 (XSmall3's dispatch writes up to 8 rows per slab)");
    static_assert(MODE == 0 || MODE == 1, "s3p::run_sg: MODE 0 gate|up, 1 down");
    if (t >= j.ntiles[0]) return;
    const Place q = place(j.cols, gi, sgi, SR);
    const int cnt = j.tile_n[t];
    const uint8_t *We = j.W + (size_t)j.tile_exp[t] * j.estride;
    const uint8_t *w0 = We + (size_t)blkof<MODE>(j.nff, q.rbk, 0) * q.steps * TB, *w1 = We + (size_t)blkof<MODE>(j.nff, q.rbk, 1) * q.steps * TB;
    const size_t row0 = j.one ? 0 : (size_t)j.tile_s0[t];
    float *sb = j.S + s_base(t, q.nseg, q.seg, MMAX, j.ncol), *so = sb + colof<MODE>(j.nff, q.rbk, 0), *so1 = sb + colof<MODE>(j.nff, q.rbk, 1);
    const uint16_t *pa = j.P + row0 * (size_t)j.cols + (size_t)q.k0 * 16;
    if constexpr (MMAX == 1) seg_body<1, PF, MUT>(o, w0, w1, q.k0, q.ns, pa, j.pp, j.cols, so, so1);
    else {
        if (cnt <= 1) seg_body<1, PF, MUT>(o, w0, w1, q.k0, q.ns, pa, j.pp, j.cols, so, so1);
        else if (cnt <= 2) seg_body<2, PF, MUT>(o, w0, w1, q.k0, q.ns, pa, j.pp, j.cols, so, so1);
        else if (cnt <= 4) seg_body<4, PF, MUT>(o, w0, w1, q.k0, q.ns, pa, j.pp, j.cols, so, so1);
        else seg_body<8, PF, MUT>(o, w0, w1, q.k0, q.ns, pa, j.pp, j.cols, so, so1);
    }
}
} // namespace ink::s3p

#ifndef INK_SMALL3_PPAIR_HOST_ONLY
#include <stdexcept>

typedef short s3p_short2 __attribute__((ext_vector_type(2)));
typedef short s3p_short4 __attribute__((ext_vector_type(4)));
typedef short s3p_short8 __attribute__((ext_vector_type(8)));
typedef float s3p_float2 __attribute__((ext_vector_type(2)));
typedef float s3p_float4 __attribute__((ext_vector_type(4)));
typedef float s3p_float8 __attribute__((ext_vector_type(8)));
#ifdef __SYCL_DEVICE_ONLY__
// cl_intel_subgroup_matrix_multiply_accumulate, sub-group size 16, bf16 x bf16 -> fp32, K = 16, M = 2 / 4 / 8 (IGC BiF).
// The M = 1 overload (short, int8, float) is xmx_nvfp4_dec.hpp's. They sit at global scope, so C++ linkage gives the
// BiF's OpenCL (Itanium) names:
//   M 1 _Z40intel_sub_group_bf16_bf16_matrix_mad_k16sDv8_if        M 2 _Z40intel_sub_group_bf16_bf16_matrix_mad_k16Dv2_sDv8_iDv2_f
//   M 4 _Z40intel_sub_group_bf16_bf16_matrix_mad_k16Dv4_sDv8_iDv4_f  M 8 _Z40intel_sub_group_bf16_bf16_matrix_mad_k16Dv8_sDv8_iDv8_f
// (the return type is not part of a function's mangled name; floatM is the BiF's return type).
SYCL_EXTERNAL s3p_float2 intel_sub_group_bf16_bf16_matrix_mad_k16(s3p_short2 a, nvd_int8 b, s3p_float2 acc);
SYCL_EXTERNAL s3p_float4 intel_sub_group_bf16_bf16_matrix_mad_k16(s3p_short4 a, nvd_int8 b, s3p_float4 acc);
SYCL_EXTERNAL s3p_float8 intel_sub_group_bf16_bf16_matrix_mad_k16(s3p_short8 a, nvd_int8 b, s3p_float8 acc);
#endif

namespace ink::s3p {
namespace jm = sycl::ext::oneapi::experimental::matrix;
using bf = sycl::ext::oneapi::bfloat16;
static_assert(SEG == xm::SEG && TB == xm::TB && TP == xm::TP, "s3p: tile layout constants differ from xmx_moe.hpp's");
static_assert(sizeof(s3p_short8) == 16 && sizeof(s3p_float8) == 32 && sizeof(nvd_int8) == 32, "s3p: operand vector sizes");

// the operand types of a width-M tile per lane: A (M bf16 as short), C (M floats)
template <int M> struct DT;
template <> struct DT<1> { using A = short; using C = float; };
template <> struct DT<2> { using A = s3p_short2; using C = s3p_float2; };
template <> struct DT<4> { using A = s3p_short4; using C = s3p_float4; };
template <> struct DT<8> { using A = s3p_short8; using C = s3p_float8; };

// C[m][lane] += sum_k A[m][k] B[k][lane] for m < M: one dpas.8xM (M = 1: nvd::dpas1's builtin, the same overload set)
template <int M> inline typename DT<M>::C dpas_m(typename DT<M>::A a, nvd_int8 b, typename DT<M>::C c) {
    static_assert(M == 1 || M == 2 || M == 4 || M == 8, "s3p::dpas_m: M 1, 2, 4 or 8");
#ifdef __SYCL_DEVICE_ONLY__
    return ::intel_sub_group_bf16_bf16_matrix_mad_k16(a, b, c); // overload by the operand types (short / shortM)
#else
    (void)a; (void)b;
    return c; // host compilation of the kernels only (never runs)
#endif
}
template <int M> inline float lane_el(typename DT<M>::C c, int m) {
    if constexpr (M == 1) { (void)m; return c; }
    else return c[m];
}
// A of a width-M step, ABR set: row r (16 halfwords at p + r cols) by its own sub-group block read, lane k <- p[r cols + k]
template <int M> inline typename DT<M>::A load_rows(sycl::sub_group sg, const uint16_t *p, int cols) {
    if constexpr (M == 1) return nvd::load_a<1>(sg, p, cols);
    else {
        typename DT<M>::A a{};
        INK_S3P_UNROLL
        for (int r = 0; r < M; ++r) a[r] = nvd::load_a<1>(sg, p + (size_t)r * (size_t)cols, cols);
        return a;
    }
}
// A of a width-M step, ABR clear: production's joint_matrix_load (M x 16 row-major at stride cols), element r -> component r
template <int M> inline typename DT<M>::A load_jm(sycl::sub_group sg, const uint16_t *p, int cols) {
    if constexpr (M == 1) return nvd::load_a<0>(sg, p, cols);
    else {
        using JA = jm::joint_matrix<sycl::sub_group, bf, jm::use::a, M, 16, jm::layout::row_major>;
        JA x;
        jm::joint_matrix_load(sg, x,
                              sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(
                                  reinterpret_cast<const bf *>(p)),
                              cols);
        short t[M] = {};
        int e = 0;
        jm::joint_matrix_apply(sg, x, [&](bf &y) {
            if (e < M) t[e] = sycl::bit_cast<short>(y);
            ++e;
        });
        typename DT<M>::A a{};
        INK_S3P_UNROLL
        for (int r = 0; r < M; ++r) a[r] = t[r];
        return a;
    }
}

// the card's operations for seg_body: one lane (ln) of the sub-group
template <int ABR> struct DevSG {
    sycl::sub_group sg;
    int ln, cols, ncol;
    using Raw = xm::Raw;
    template <int M> using A = typename DT<M>::A;
    template <int M> using C = typename DT<M>::C;
    template <int PF> void fetch(const uint8_t *w, int k, Raw *r) const { xm::fetchn<PF>(w, k, ln, r); }
    nvd_int8 bop(const Raw &r) const { return nvd::b_operand<nvd::DecPP<nvd::DevOps>>(r); }
    template <int M> A<M> load_a(const uint16_t *p) const {
        if constexpr ((ABR >> wbit(M)) & 1) return load_rows<M>(sg, p, cols);
        else return load_jm<M>(sg, p, cols);
    }
    template <int M> C<M> dpas(A<M> a, nvd_int8 b, C<M> c) const { return dpas_m<M>(a, b, c); }
    template <int M> static C<M> zero() { return C<M>{}; } // +0 in every component (joint_matrix_fill 0.0f)
    template <int M> static C<M> add(C<M> u, C<M> v) { return u + v; }
    template <int M> void store(float *so, C<M> c) const { // joint_matrix_store(c, so, ncol, row_major): rows m < M, column ln
        INK_S3P_UNROLL
        for (int m = 0; m < M; ++m) so[s_off(m, ncol, ln)] = lane_el<M>(c, m);
    }
};

template <int MMAX, int MODE, int SR = 4, int PF = 1, int ABR = ABR_DEF> struct XSmall3P {
    static_assert(MMAX == 1 || MMAX == 8, "s3p::XSmall3P: MMAX 1 or 8");
    static_assert(MODE == 0 || MODE == 1, "s3p::XSmall3P: MODE 0 gate|up, 1 down");
    static_assert(SR > 0 && PF > 0 && SEG % PF == 0, "s3p::XSmall3P: SR > 0, PF divides SEG");
    static_assert(ABR >= 0 && ABR <= 15, "s3p::XSmall3P: ABR is a 4-bit width mask");
    static constexpr int GRF = 128;
    const uint8_t *W; size_t estride; int cols, nff, ncol;
    MoeGroups g; const uint16_t *P; size_t pp; bool one; float *S;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<GRF>};
    }
    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<2> it) const {
        const int t = (int)it.get_group(0);
        const auto sg = it.get_sub_group();
        const int sgi = (int)sg.get_group_linear_id(), ln = (int)sg.get_local_linear_id();
        const int gi = (int)it.get_group(1);
        const DevSG<ABR> o{sg, ln, cols, ncol};
        const Job j{W, estride, cols, nff, ncol, g.ntiles, g.tile_n, g.tile_s0, g.tile_exp, P, pp, one, S};
        run_sg<MMAX, MODE, SR, PF>(o, j, t, gi, sgi);
    }
};
// = xm::small3<MMAX, MODE, SR, PF, 0, 2> (same grid, work-group, arguments and S layout) with the PPAIR / builtin body.
// ABR != 0 needs nvd::a_ok(P, pp, cols): P 4-byte aligned, pp and cols even.
template <int MMAX, int MODE, int SR = 4, int PF = 1, int ABR = ABR_DEF>
inline sycl::event small3p(sycl::queue &q, const uint8_t *W, size_t estride, int cols, int nff, int ncol, int nrb, MoeGroups g, int tiles,
                           const uint16_t *P, size_t pp, bool one, float *S) {
    if (!shape_ok(cols, nrb, SR, PF) || tiles < 0) throw std::runtime_error("s3p::small3p: shapes");
    if (ABR != 0 && !nvd::a_ok(P, pp, cols)) throw std::runtime_error("s3p::small3p: block-read alignment (P 4-byte aligned, pp and cols even)");
    const int steps = cols / 16, nseg = (steps + SEG - 1) / SEG;
    return q.submit([&](sycl::handler &h) {
        h.parallel_for(sycl::nd_range<2>(sycl::range<2>((size_t)tiles, (size_t)(nrb / SR) * nseg * SR * 16), sycl::range<2>(1, SR * 16)),
                       XSmall3P<MMAX, MODE, SR, PF, ABR>{W, estride, cols, nff, ncol, g, P, pp, one, S});
    });
}
} // namespace ink::s3p
#endif // INK_SMALL3_PPAIR_HOST_ONLY
#undef INK_S3P_UNROLL
