#pragma once
// xmx_moe_wide_v2.hpp: Tier-1 study kernels for the compact wide NVFP4 experts (steps of 9-32 independent tokens,
// xmx_moe_wide.hpp), two levers that keep every output bit and add no global memory:
//   Arm A  xw2::XSmall3W<MODE, PF>: the production chunk kernel (xw::XSmall3W<MODE> = xm::XSmall3<8, MODE, 4, 1, 0, 2>
//          body<1/2/4/8>, called unchanged) with weight passes of PF = 2 or 4 steps (PF 4: xm::fetch4t, 4 code loads + one
//          scale load per pass instead of 4 + 4). Same packed bytes, same DPAS order; still S + fold_act_wide /
//          fold_out_wide. PF 1 stays the production xw::small3_wide (the baseline control, untouched).
//   Arm B  xw2::XFullWide<MODE, PF, NB>: one sub-group per (chunk, unit) over ALL inputs (no K segments in parallel), so
//          no segment sums S and no fold launch: MODE 0 (gate|up) writes H in parts straight to the padded rows of Hp
//          (SITU + split3, explicit BF16-zero rounded tails), MODE 1 (down) scatters y straight to yk[slot]. Zero local
//          memory, no barrier (B tiles built in registers by joint_matrix_fill + joint_matrix_apply as R12a XSmall3 DV 2;
//          the epilogue reads each lane's accumulator elements in registers: lane = column, element e = row e, as
//          xmx_q.hpp's body<M> X terms and bench_xm1's layout check).
//          MODE 0 unit = 16 rows of gate and the same 16 rows of up (NB 2, the XSmall3 MODE 0 pair: SITU in registers);
//          MODE 1 unit = NB blocks of 16 output rows (NB 2: XSmall3's 32-row pair, NB 1: XFull's 16 rows, twice the
//          sub-groups at half the registers).
// Used by the wide engine (ink_run_multi under #ifdef INK_WIDE_MULTI, INK_WIDE_FULLK=1 -> XFullWide with PF=1, NB=2)
// and the Tier-1 study benches (bench_wide_moe_v2, isa_wide_moe_v2, test_wide_moe_v2). Non-wide ink_run is untouched.
//
// Exactness of Arm B against XSmall3W + folds (and so XProd2; README "Matrix engines with exact products"):
//   - weights: decode_vals of the same Raw (xm::fetchn<PF>: fetch16t / fetch4t give the same code word and scale byte per
//     (block, step, row), bench_xs BENCH_XL soa) into the B tile exactly as XSmall3 DV 2;
//   - inputs: the same padded rows p0 .. p0 + M - 1 of P (gate|up) or Hp (down), M = body_rows(count): rounded tail rows are
//     BF16 zeros, DPAS rows are independent (bench_xm1), so M never changes a valid row's bits;
//   - per segment of SEG = 16 steps (the last one shorter: down 72 steps = 16 x 4 + 8): c1 = 0, c23 = 0; at each step k in
//     order c1 = DPAS(c1, x1, w), c23 = DPAS(c23, x2, w), c23 = DPAS(c23, x3, w); at the segment's end s = c1 + c23 (the
//     value XSmall3::body stores to S);
//   - fold: tot = +0 (joint_matrix_fill), then tot = tot + s per segment in ascending order: fold_act_wide /
//     fold_out_wide's tg = 0.0f; tg = tg + S[seg] (and XProd2's register totals): the same fp32 additions, same order;
//   - SITU: xm::act(tot_gate, tot_up, escale[expert], ...) and split3, as fold_act_wide; down: y = tot, as fold_out_wide;
//   - DPAS and these fp32 adds do not use formats.hpp mac(): an -DINK_NO_FMA build gives the same bits.
// Invalid picks (ids outside [0, ne)) have no chunk row: their yk rows keep whatever the caller left there.
//
// The host-safe part below (no SYCL) holds the index arithmetic the kernels run and every launch-shape check;
// tools/test_wide_moe_v2.cpp includes this header with -DINK_WIDE_V2_HOST_ONLY and checks those same functions.
#include "moe_wide_plan.hpp"
#include <climits>

namespace ink::xw2 {
constexpr int SEG = 16;           // steps of 16 inputs per segment (xm::SEG)
constexpr int TB = 144, TP = 4;   // tile layout: 144 bytes per (16 rows, step), passes of 4 steps (xm::TB, xm::TP)
constexpr int SR = 4;             // sub-groups (units) per work-group: XSmall3W's 4 row-block pairs
#ifdef INK_WIDE_V2_PF2
constexpr bool HAS_PF2 = true;
#else
constexpr bool HAS_PF2 = false;
#endif
// Passes of PF steps over a block in the tile layout. The layout holds whole passes of TP = 4 steps (576 bytes; a block
// of steps % 4 != 0 steps ends before its last pass's scale bytes at 512 + 4 ln + s, which fetch16t reads too), so
// steps % 4 == 0 for every PF, PF 1 included (xm::repack_tiles' own condition). Then whole passes inside every segment
// (XSmall3::body) and over the whole input (XFullWide::body); PF 4 also needs every pass to start at a multiple of 4
// (fetch4t), which follows.
constexpr bool pf_ok(int steps, int PF) {
    return (PF == 1 || PF == 2 || PF == 4) && steps > 0 && steps % TP == 0 && steps % PF == 0 && SEG % PF == 0 && (steps % SEG) % PF == 0;
}
// the pass lengths the dispatchers have kernels for (PF 2 only with INK_WIDE_V2_PF2)
constexpr bool pf_compiled(int PF) { return PF == 1 || PF == 4 || (PF == 2 && HAS_PF2); }
// ntok tokens x nu picks within kmax slots, checked by division (ntok nu is never formed when it could overflow)
constexpr bool slots_ok(int ntok, int nu, int kmax) { return ntok > 0 && nu > 0 && kmax > 0 && ntok <= kmax / nu; }
// XFullWide's next pass across segments (xm::XFull): the following PF steps, the last pass fetches itself again (no branch)
constexpr int fk_next(int kb, int PF, int steps) { return kb + PF < steps - PF ? kb + PF : steps - PF; }
// XSmall3::body's next pass inside one segment [k0, k0 + ns): k0 + min(b + PF, ns - PF)
constexpr int xs_next(int k0, int b, int PF, int ns) { return k0 + (b + PF < ns - PF ? b + PF : ns - PF); }
// XFullWide units: MODE 0 one per 16 rows of gate (and the same rows of up), MODE 1 one per NB blocks of 16 output rows
constexpr int fk_units(int MODE, int NB, int nff, int rows) { return MODE == 0 ? nff / 16 : rows / (16 * NB); }
// tile layout block (16 rows) of a unit's B tile j: MODE 0 j 0 gate rows 16 u .., j 1 up rows nff + 16 u .. (XSmall3 MODE 0
// blkof); MODE 1 NB u + j (NB 2: XSmall3 MODE 1 blkof, NB 1: XFull MODE 1 blk)
constexpr int fk_block(int MODE, int NB, int nff, int u, int j) { return MODE == 0 ? j * (nff / 16) + u : NB * u + j; }
// first output column of a unit's tile j: MODE 0 the Hp column (gate and up share it), MODE 1 the yk column
constexpr int fk_col(int MODE, int NB, int u, int j) { return MODE == 0 ? 16 * u : 16 * (NB * u + j); }
// the bytes of step k, row ln of a block in the tile layout (xm::fetch16t / fetch4t): its code word and its scale byte
constexpr size_t code_off(int k, int ln) { return (size_t)(k & ~(TP - 1)) * TB + 128 * (size_t)(k & (TP - 1)) + 8 * (size_t)ln; }
constexpr size_t scale_off(int k, int ln) { return (size_t)(k & ~(TP - 1)) * TB + 512 + 4 * (size_t)ln + (size_t)(k & (TP - 1)); }

// A chain's stages: XS = the chunk kernel per (chunk, 4 units, segment) + fold, FK = XFullWide (no S, no fold)
enum Stage : int { XS = 0, FK = 1 };
struct Config {
    int gu = XS, gu_pf = 1; // gate|up stage and its pass length
    int dn = XS, dn_pf = 1; // down stage and its pass length
    int dn_nb = 2;          // FK down: B tiles (blocks of 16 rows) per sub-group
};
inline bool config_ok(const Config &c) {
    auto pf = [](int p) { return p == 1 || p == 2 || p == 4; };
    return (c.gu == XS || c.gu == FK) && (c.dn == XS || c.dn == FK) && pf(c.gu_pf) && pf(c.dn_pf) && (c.dn_nb == 1 || c.dn_nb == 2);
}

// ---- launch-shape checks (no submission): each launcher throws unless its check holds, and moe_wide_v2 runs every
// check of its chain before its first submission. Products are formed in size_t; grid widths stay within int (the
// kernels' group and unit indices); every weight block a kernel addresses lies inside estride (blocks x steps x 144).
constexpr size_t GRID_MAX = (size_t)INT_MAX;
inline bool plan_ok(const xw::Plan &w) { return w.count && w.cexp && w.cs0 && w.cn && w.cp0 && w.spad && w.spos; }
// XSmall3W<MODE, PF> (xw::small3_wide's contract, made exact). MODE 0 (gate|up): cols = E, nff > 0 with nff % 16 == 0,
// nrb == nff / 16 (blkof(rbk, 1) = nff / 16 + rbk and colof(rbk, 1) = nff + 16 rbk stay inside the 2 nff rows), ncol >=
// 2 nff. MODE 1 (down): cols = nff, nrb = E / 32, ncol >= 32 nrb. Both: nrb % SR == 0, 2 nrb blocks of weights.
inline bool xs_shape_ok(int MODE, int PF, const void *W, size_t estride, int cols, int nff, int ncol, int nrb, const xw::Plan &w, int chmax,
                        const void *P, size_t pp, const void *S, int prs) {
    if ((MODE != 0 && MODE != 1) || !W || !P || !S || !plan_ok(w) || cols <= 0 || cols % 16 || !pf_ok(cols / 16, PF) || nrb <= 0 || nrb % SR ||
        ncol <= 0 || chmax <= 0 || prs <= 0)
        return false;
    if (MODE == 0 ? (nff <= 0 || nff % 16 || nrb != nff / 16 || (size_t)ncol < 2 * (size_t)nff) : (size_t)ncol < 32 * (size_t)nrb) return false;
    const size_t steps = (size_t)cols / 16, nseg = (steps + SEG - 1) / SEG;
    return pp >= (size_t)prs * (size_t)cols && estride >= 2 * (size_t)nrb * steps * TB && (size_t)(nrb / SR) * nseg * SR * 16 <= GRID_MAX;
}
// XFullWide<0, PF> (gate|up): cols = E inputs, nff rows of gate and of up (nff % 64: units of 16 rows in work-groups of
// SR), 2 nff / 16 blocks of weights; P and Hp part strides cover prs padded rows
inline bool fk_gu_shape_ok(int PF, const void *W, size_t estride, int cols, int nff, const xw::Plan &w, int chmax, const void *P, size_t pp,
                           int prs, const void *Hp, size_t hpp) {
    if (!W || !P || !Hp || !plan_ok(w) || cols <= 0 || cols % 16 || !pf_ok(cols / 16, PF) || nff <= 0 || nff % (16 * SR) || chmax <= 0 || prs <= 0)
        return false;
    const size_t steps = (size_t)cols / 16, units = (size_t)nff / 16;
    return pp >= (size_t)prs * (size_t)cols && hpp >= (size_t)prs * (size_t)nff && estride >= 2 * units * steps * TB && units * 16 <= GRID_MAX;
}
// XFullWide<1, PF, NB> (down): cols = nff inputs (Hp), rows = E outputs (rows % (16 NB SR)), rows / 16 blocks of weights;
// slots (moe_group's sorted slots) and y (ldy >= rows) required
inline bool fk_dn_shape_ok(int PF, int NB, const void *W, size_t estride, int cols, int rows, const xw::Plan &w, int chmax, const int32_t *slots,
                           const void *Hp, size_t hpp, int prs, const void *Y, int ldy) {
    if ((NB != 1 && NB != 2) || !W || !slots || !Hp || !Y || !plan_ok(w) || cols <= 0 || cols % 16 || !pf_ok(cols / 16, PF) || rows <= 0 ||
        rows % (16 * NB * SR) || ldy < rows || chmax <= 0 || prs <= 0)
        return false;
    const size_t steps = (size_t)cols / 16, units = (size_t)rows / (16 * (size_t)NB);
    return hpp >= (size_t)prs * (size_t)cols && estride >= (size_t)rows / 16 * steps * TB && units * 16 <= GRID_MAX;
}
} // namespace ink::xw2

#ifndef INK_WIDE_V2_HOST_ONLY
#include "xmx_moe_wide.hpp"
#include <utility>
#include <vector>

namespace ink::xw2 {
namespace xm = ink::xm;
namespace jm = sycl::ext::oneapi::experimental::matrix;
using bf = sycl::ext::oneapi::bfloat16;
static_assert(SEG == xm::SEG && TB == xm::TB && TP == xm::TP && SR == xw::XSmall3W<0>::SR, "xw2: constants differ from xmx_moe(_wide).hpp");

// ---- Arm A: the production chunk kernel with passes of PF steps ----
// xw::XSmall3W<MODE>'s operator() with xm::XSmall3<8, MODE, 4, PF, 0, 2> for its body (PF 1 = the production kernel).
template <int MODE, int PF> struct XSmall3W {
    static_assert(MODE == 0 || MODE == 1, "xw2::XSmall3W: gate|up (0) or down (1)");
    static_assert(PF == 1 || PF == 2 || PF == 4, "xw2::XSmall3W: passes of 1, 2 or 4 steps");
    using K3 = xm::XSmall3<xw::CH, MODE, SR, PF, 0, 2, false>;
    const uint8_t *W; size_t estride; int cols, nff, ncol;
    xw::Plan w; const uint16_t *P; size_t pp; float *S; int prs;
    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<2> it) const {
        const int t = (int)it.get_group(0);
        if (t >= w.count[xw::C_CHUNKS]) return;
        const K3 k{.W = W, .estride = estride, .cols = cols, .nff = nff, .ncol = ncol, .g = MoeGroups{}, .P = P, .pp = pp, .one = false,
                   .S = S, .gridrb = 0, .ctr = nullptr, .op = xm::ActOp{nullptr, 0.0f, 0.0f}, .Hp = nullptr, .hpp = 0, .Y = nullptr,
                   .ldy = 0, .Sg = nullptr, .ngu = 0, .bs = xm::NoLocal{}, .hs = xm::NoLocal{}};
        const auto sg = it.get_sub_group();
        const int sgi = (int)sg.get_group_linear_id(), ln = (int)sg.get_local_linear_id();
        const int steps = cols / 16, nseg = (steps + SEG - 1) / SEG;
        const int gi = (int)it.get_group(1), seg = gi % nseg, rbk = (gi / nseg) * SR + sgi;
        const int k0 = seg * SEG, ns = sycl::min(SEG, steps - k0), cnt = w.cn[t];
        const uint8_t *We = W + (size_t)w.cexp[t] * estride;
        const uint8_t *w0 = We + (size_t)k.blkof(rbk, 0) * steps * TB, *w1 = We + (size_t)k.blkof(rbk, 1) * steps * TB;
        const size_t row0 = (size_t)w.cp0[t];
        float *sb = S + ((size_t)seg * prs + (size_t)w.cp0[t]) * ncol, *so = sb + k.colof(rbk, 0), *so1 = sb + k.colof(rbk, 1);
        if (cnt <= 1) k.template body<1>(sg, sgi, ln, w0, w1, k0, ns, row0, so, so1);
        else if (cnt <= 2) k.template body<2>(sg, sgi, ln, w0, w1, k0, ns, row0, so, so1);
        else if (cnt <= 4) k.template body<4>(sg, sgi, ln, w0, w1, k0, ns, row0, so, so1);
        else k.template body<8>(sg, sgi, ln, w0, w1, k0, ns, row0, so, so1);
    }
};
// xw::small3_wide's contract (MODE 0: cols = E, nrb = nff / 16, ncol = 2 nff; MODE 1: cols = nff, nrb = E / 32, ncol = E),
// checked exactly by xs_shape_ok
template <int MODE, int PF>
inline sycl::event small3_wide_pf(sycl::queue &q, const uint8_t *W, size_t estride, int cols, int nff, int ncol, int nrb, xw::Plan w, int chmax,
                                  const uint16_t *P, size_t pp, float *S, int prs) {
    if (!xs_shape_ok(MODE, PF, W, estride, cols, nff, ncol, nrb, w, chmax, P, pp, S, prs))
        throw std::runtime_error("xw2::small3_wide_pf: shapes, pointers, strides or pass length");
    const size_t nseg = ((size_t)cols / 16 + SEG - 1) / SEG, width = (size_t)(nrb / SR) * nseg * SR * 16;
    return q.parallel_for(sycl::nd_range<2>(sycl::range<2>((size_t)chmax, width), sycl::range<2>(1, SR * 16)),
                          XSmall3W<MODE, PF>{W, estride, cols, nff, ncol, w, P, pp, S, prs});
}

// ---- Arm B: one sub-group per (chunk, unit) over all inputs ----
// Work-group = SR consecutive units of one chunk (they read the same input rows). Grid (chmax, units / SR x SR x 16).
template <int MODE, int PF, int NB = 2, int GRF = 128> struct XFullWide {
    static_assert(MODE == 0 || MODE == 1, "xw2::XFullWide: gate|up (0) or down (1)");
    static_assert(PF == 1 || PF == 2 || PF == 4, "xw2::XFullWide: passes of 1, 2 or 4 steps");
    static_assert(MODE == 0 ? NB == 2 : (NB == 1 || NB == 2), "xw2::XFullWide: MODE 0 needs gate and up in one sub-group (NB 2)");
    const uint8_t *W; size_t estride; int cols, nff;
    xw::Plan w; const int32_t *slots; // slots: moe_group's sorted slots (MODE 1: chunk t's row r is slot slots[cs0[t] + r])
    const uint16_t *P; size_t pp;     // inputs in parts by padded row (gate|up: P, down: Hp), part stride pp
    xm::ActOp op; uint16_t *Hp; size_t hpp; float *Y; int ldy;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<GRF>};
    }
    template <int M> void body(sycl::sub_group sg, int ln, const uint8_t *w0, const uint8_t *w1, int u, int t) const {
        using C = jm::joint_matrix<sycl::sub_group, float, jm::use::accumulator, M, 16>;
        using A = jm::joint_matrix<sycl::sub_group, bf, jm::use::a, M, 16, jm::layout::row_major>;
        using B = jm::joint_matrix<sycl::sub_group, bf, jm::use::b, 16, 16, jm::layout::ext_intel_packed>;
        auto gp = [](const bf *p) { return sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(p); };
        const int steps = cols / 16, p0 = w.cp0[t];
        xm::Raw r0[PF], r1[PF];
        xm::fetchn<PF>(w0, 0, ln, r0);
        if constexpr (NB == 2) xm::fetchn<PF>(w1, 0, ln, r1);
        C c1_0, c23_0, tot_0, c1_1, c23_1, tot_1;
        B rb_0, rb_1; // scalar matrices (no joint_matrix[] array: IGC forbids __spirv_AccessChain on CooperativeMatrixKHR)
        jm::joint_matrix_fill(sg, tot_0, 0.0f);
        jm::joint_matrix_fill(sg, rb_0, bf(0.0f));
        if constexpr (NB == 2) {
            jm::joint_matrix_fill(sg, tot_1, 0.0f);
            jm::joint_matrix_fill(sg, rb_1, bf(0.0f));
        }
        const bf *pa = reinterpret_cast<const bf *>(P) + (size_t)p0 * cols;
        for (int k0 = 0; k0 < steps; k0 += SEG) {
            const int ns = sycl::min(SEG, steps - k0);
            jm::joint_matrix_fill(sg, c1_0, 0.0f);
            jm::joint_matrix_fill(sg, c23_0, 0.0f);
            if constexpr (NB == 2) {
                jm::joint_matrix_fill(sg, c1_1, 0.0f);
                jm::joint_matrix_fill(sg, c23_1, 0.0f);
            }
            for (int b = 0; b < ns; b += PF) {
                const int kb = k0 + b, kn = fk_next(kb, PF, steps);
                xm::Raw n0[PF], n1[PF];
                xm::fetchn<PF>(w0, kn, ln, n0);
                if constexpr (NB == 2) xm::fetchn<PF>(w1, kn, ln, n1);
#pragma unroll
                for (int i = 0; i < PF; ++i) {
                    {
                        float v[16];
                        xm::decode_vals(r0[i], v);
                        int e = 0;
                        jm::joint_matrix_apply(sg, rb_0, [&](bf &x) { x = sycl::bit_cast<bf>((uint16_t)(sycl::bit_cast<uint32_t>(v[e]) >> 16)); ++e; });
                    }
                    if constexpr (NB == 2) {
                        float v[16];
                        xm::decode_vals(r1[i], v);
                        int e = 0;
                        jm::joint_matrix_apply(sg, rb_1, [&](bf &x) { x = sycl::bit_cast<bf>((uint16_t)(sycl::bit_cast<uint32_t>(v[e]) >> 16)); ++e; });
                    }
                    A x0, x1, x2;
                    const bf *pk = pa + (size_t)(kb + i) * 16;
                    jm::joint_matrix_load(sg, x0, gp(pk), cols);
                    jm::joint_matrix_load(sg, x1, gp(pk + pp), cols);
                    jm::joint_matrix_load(sg, x2, gp(pk + 2 * pp), cols);
                    jm::joint_matrix_mad(sg, c1_0, x0, rb_0, c1_0);
                    jm::joint_matrix_mad(sg, c23_0, x1, rb_0, c23_0);
                    jm::joint_matrix_mad(sg, c23_0, x2, rb_0, c23_0);
                    if constexpr (NB == 2) {
                        jm::joint_matrix_mad(sg, c1_1, x0, rb_1, c1_1);
                        jm::joint_matrix_mad(sg, c23_1, x1, rb_1, c23_1);
                        jm::joint_matrix_mad(sg, c23_1, x2, rb_1, c23_1);
                    }
                }
#pragma unroll
                for (int i = 0; i < PF; ++i) {
                    r0[i] = n0[i];
                    if constexpr (NB == 2) r1[i] = n1[i];
                }
            }
            // the segment's sum s = c1 + c23 (XSmall3::body's stored value), then tot = tot + s (the folds' order)
            jm::joint_matrix_apply(sg, c1_0, c23_0, [](float &x, float &y) { x = x + y; });
            jm::joint_matrix_apply(sg, tot_0, c1_0, [](float &x, float &y) { x = x + y; });
            if constexpr (NB == 2) {
                jm::joint_matrix_apply(sg, c1_1, c23_1, [](float &x, float &y) { x = x + y; });
                jm::joint_matrix_apply(sg, tot_1, c1_1, [](float &x, float &y) { x = x + y; });
            }
        }
        const int cnt = w.cn[t];
        if constexpr (MODE == 0) { // SITU of (gate, up) as XProd2 (in the matrix), then lane ln's column, rows 0 .. M - 1
            const bool sc = op.escale != nullptr;
            const float es = sc ? op.escale[w.cexp[t]] : 1.0f, beta = op.beta, lb = op.lb;
            jm::joint_matrix_apply(sg, tot_0, tot_1, [=](float &x, float &y) { x = xm::act(x, y, es, sc, beta, lb); });
            float hv[M];
            int e = 0;
            jm::joint_matrix_apply(sg, tot_0, [&](float &x) { hv[e] = x; ++e; });
            uint16_t *ho = Hp + (size_t)p0 * nff + fk_col(0, NB, u, 0) + ln;
#pragma unroll
            for (int r = 0; r < M; ++r) {
                uint16_t *o = ho + (size_t)r * nff;
                if (r < cnt) split3_store(hv[r], o, hpp);
                else { o[0] = 0; o[hpp] = 0; o[2 * hpp] = 0; } // rounded tail: BF16 zeros (fold_act_wide)
            }
        } else { // y[slot][row] for the chunk's valid rows (fold_out_wide's words; padded tail rows have no slot)
            const int s0 = w.cs0[t];
            {
                float yv[M];
                int e = 0;
                jm::joint_matrix_apply(sg, tot_0, [&](float &x) { yv[e] = x; ++e; });
                const int col = fk_col(1, NB, u, 0) + ln;
#pragma unroll
                for (int r = 0; r < M; ++r)
                    if (r < cnt) Y[(size_t)slots[s0 + r] * ldy + col] = yv[r];
            }
            if constexpr (NB == 2) {
                float yv[M];
                int e = 0;
                jm::joint_matrix_apply(sg, tot_1, [&](float &x) { yv[e] = x; ++e; });
                const int col = fk_col(1, NB, u, 1) + ln;
#pragma unroll
                for (int r = 0; r < M; ++r)
                    if (r < cnt) Y[(size_t)slots[s0 + r] * ldy + col] = yv[r];
            }
        }
    }
    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<2> it) const {
        const int t = (int)it.get_group(0);
        if (t >= w.count[xw::C_CHUNKS]) return;
        const auto sg = it.get_sub_group();
        const int sgi = (int)sg.get_group_linear_id(), ln = (int)sg.get_local_linear_id();
        const int u = (int)it.get_group(1) * SR + sgi, steps = cols / 16, cnt = w.cn[t];
        const uint8_t *We = W + (size_t)w.cexp[t] * estride;
        const uint8_t *w0 = We + (size_t)fk_block(MODE, NB, nff, u, 0) * steps * TB;
        const uint8_t *w1 = We + (size_t)fk_block(MODE, NB, nff, u, NB - 1) * steps * TB; // NB 1: unused
        if (cnt <= 1) body<1>(sg, ln, w0, w1, u, t);
        else if (cnt <= 2) body<2>(sg, ln, w0, w1, u, t);
        else if (cnt <= 4) body<4>(sg, ln, w0, w1, u, t);
        else body<8>(sg, ln, w0, w1, u, t);
    }
};
// gate|up: cols = E inputs, nff rows of gate and of up; P by padded row (part stride pp >= prs cols) -> H in parts at the
// chunks' padded rows of Hp (part stride hpp >= prs nff), BF16-zero tails. No S, no fold.
template <int PF, int GRF = 128>
inline sycl::event full_wide_gu(sycl::queue &q, const uint8_t *W, size_t estride, int cols, int nff, xw::Plan w, int chmax,
                                const uint16_t *P, size_t pp, int prs, xm::ActOp op, uint16_t *Hp, size_t hpp) {
    if (!fk_gu_shape_ok(PF, W, estride, cols, nff, w, chmax, P, pp, prs, Hp, hpp))
        throw std::runtime_error("xw2::full_wide_gu: shapes, pointers, strides or pass length");
    const size_t width = (size_t)fk_units(0, 2, nff, 0) * 16; // MODE 0: units of nff alone
    return q.parallel_for(sycl::nd_range<2>(sycl::range<2>((size_t)chmax, width), sycl::range<2>(1, SR * 16)),
                          XFullWide<0, PF, 2, GRF>{W, estride, cols, nff, w, nullptr, P, pp, op, Hp, hpp, nullptr, 0});
}
// down: cols = nff inputs (Hp by padded row, part stride hpp), rows = E outputs -> Y[slots[cs0 + r]][row] for valid rows.
// No S, no fold_out.
template <int PF, int NB = 2, int GRF = 128>
inline sycl::event full_wide_dn(sycl::queue &q, const uint8_t *W, size_t estride, int cols, int rows, xw::Plan w, int chmax,
                                const int32_t *slots, const uint16_t *Hp, size_t hpp, int prs, float *Y, int ldy) {
    if (!fk_dn_shape_ok(PF, NB, W, estride, cols, rows, w, chmax, slots, Hp, hpp, prs, Y, ldy))
        throw std::runtime_error("xw2::full_wide_dn: shapes, pointers (slots / y), strides or pass length");
    const size_t width = (size_t)fk_units(1, NB, cols, rows) * 16;
    return q.parallel_for(sycl::nd_range<2>(sycl::range<2>((size_t)chmax, width), sycl::range<2>(1, SR * 16)),
                          XFullWide<1, PF, NB, GRF>{W, estride, cols, cols, w, slots, Hp, hpp, xm::ActOp{nullptr, 0.0f, 0.0f}, nullptr, 0, Y, ldy});
}

#ifdef INK_WIDE_V2_BENCH
// ---- runtime dispatch over the compiled forms (PF 2 only with INK_WIDE_V2_PF2: fewer kernels to build by default) ----
// PF 1 is the production xw::small3_wide, whose own check has no steps % 4 condition: xs_shape_ok runs first for every PF.
template <int MODE>
inline sycl::event small3_wide_any(sycl::queue &q, int pf, const uint8_t *W, size_t estride, int cols, int nff, int ncol, int nrb, xw::Plan w,
                                   int chmax, const uint16_t *P, size_t pp, float *S, int prs) {
    if (!xs_shape_ok(MODE, pf, W, estride, cols, nff, ncol, nrb, w, chmax, P, pp, S, prs))
        throw std::runtime_error("xw2::small3_wide_any: shapes, pointers, strides or pass length");
    switch (pf) {
    case 1: return xw::small3_wide<MODE>(q, W, estride, cols, nff, ncol, nrb, w, chmax, P, pp, S, prs); // production
#ifdef INK_WIDE_V2_PF2
    case 2: return small3_wide_pf<MODE, 2>(q, W, estride, cols, nff, ncol, nrb, w, chmax, P, pp, S, prs);
#endif
    case 4: return small3_wide_pf<MODE, 4>(q, W, estride, cols, nff, ncol, nrb, w, chmax, P, pp, S, prs);
    default: break;
    }
    throw std::runtime_error("xw2::small3_wide_any: pass length not compiled (1, 4; 2 with INK_WIDE_V2_PF2)");
}
inline sycl::event full_wide_gu_any(sycl::queue &q, int pf, const uint8_t *W, size_t estride, int cols, int nff, xw::Plan w, int chmax,
                                    const uint16_t *P, size_t pp, int prs, xm::ActOp op, uint16_t *Hp, size_t hpp) {
    switch (pf) {
    case 1: return full_wide_gu<1>(q, W, estride, cols, nff, w, chmax, P, pp, prs, op, Hp, hpp);
#ifdef INK_WIDE_V2_PF2
    case 2: return full_wide_gu<2>(q, W, estride, cols, nff, w, chmax, P, pp, prs, op, Hp, hpp);
#endif
    case 4: return full_wide_gu<4>(q, W, estride, cols, nff, w, chmax, P, pp, prs, op, Hp, hpp);
    default: break;
    }
    throw std::runtime_error("xw2::full_wide_gu_any: pass length not compiled (1, 4; 2 with INK_WIDE_V2_PF2)");
}
inline sycl::event full_wide_dn_any(sycl::queue &q, int pf, int nb, const uint8_t *W, size_t estride, int cols, int rows, xw::Plan w, int chmax,
                                    const int32_t *slots, const uint16_t *Hp, size_t hpp, int prs, float *Y, int ldy) {
    if (nb == 2) {
        if (pf == 1) return full_wide_dn<1, 2>(q, W, estride, cols, rows, w, chmax, slots, Hp, hpp, prs, Y, ldy);
#ifdef INK_WIDE_V2_PF2
        if (pf == 2) return full_wide_dn<2, 2>(q, W, estride, cols, rows, w, chmax, slots, Hp, hpp, prs, Y, ldy);
#endif
        if (pf == 4) return full_wide_dn<4, 2>(q, W, estride, cols, rows, w, chmax, slots, Hp, hpp, prs, Y, ldy);
    } else if (nb == 1) {
        if (pf == 1) return full_wide_dn<1, 1>(q, W, estride, cols, rows, w, chmax, slots, Hp, hpp, prs, Y, ldy);
#ifdef INK_WIDE_V2_PF2
        if (pf == 2) return full_wide_dn<2, 1>(q, W, estride, cols, rows, w, chmax, slots, Hp, hpp, prs, Y, ldy);
#endif
        if (pf == 4) return full_wide_dn<4, 1>(q, W, estride, cols, rows, w, chmax, slots, Hp, hpp, prs, Y, ldy);
    }
    throw std::runtime_error("xw2::full_wide_dn_any: pass length / B tiles not compiled (PF 1, 4; 2 with INK_WIDE_V2_PF2; NB 1, 2)");
}

// One application's wide chain (xw::moe_wide with gather = split once, as the engine), each stage by c:
//   gate|up XS: small3_wide_any<0> (S) + fold_act_wide -> Hp   FK: full_wide_gu -> Hp
//   down    XS: small3_wide_any<1> (S) + fold_out_wide -> yk   FK: full_wide_dn -> yk
// Every stage reads and writes the same buffers with the same words, so the stages combine freely. yk is required.
// Every launch's conditions (moe_group, plan_wide, split_once_wide, both stages and their folds: shapes, pointers, strides,
// compiled pass lengths) are checked before the first submission, so a rejected call leaves the queue untouched.
inline void moe_wide_v2(sycl::queue &q, const int32_t *ids, int ntok, int nu, int ne, MoeGroups g, const xw::Wide &w, const float *x, int ldx,
                        const uint8_t *gu, size_t gs, const uint8_t *dn, size_t ds, xm::ActOp op, float *yk, int ldy, Config c,
                        bool group = true, xw::Events *ev = nullptr) {
    const int E = w.E, nff = w.nff;
    if (!slots_ok(ntok, nu, w.kmax) || ne <= 0 || ne > xw::NE_MAX || ne != w.ne || E <= 0 || E % 128 || nff <= 0 || nff % 64 || nff > INT_MAX / 2 ||
        !config_ok(c) || !pf_compiled(c.gu_pf) || !pf_compiled(c.dn_pf) || !ids || !x || !yk || ldy < E || ldx < E || (ntok > 1 && ldx % 4) ||
        reinterpret_cast<uintptr_t>(x) % 16 || !w.P || reinterpret_cast<uintptr_t>(w.P) % 16 || w.pp % 8 || !w.Hp || !w.S || !g.ecount || !g.slots ||
        (group && (!g.count || !g.exp || !g.off || !g.ntiles || !g.tile_exp || !g.tile_s0 || !g.tile_n)))
        throw std::runtime_error("xw2::moe_wide_v2: shapes, pointers, strides, scratch, yk or config");
    const int K = ntok * nu; // <= kmax (slots_ok)
    const int ch = xw::chunk_bound(K, ne), prs = xw::Wide::prs_of(K), ngu = xw::Wide::nseg_of(E), ndn = xw::Wide::nseg_of(nff);
    const bool gu_ok = c.gu == FK ? fk_gu_shape_ok(c.gu_pf, gu, gs, E, nff, w.p, ch, w.P, w.pp, prs, w.Hp, w.hpp)
                                  : xs_shape_ok(0, c.gu_pf, gu, gs, E, nff, 2 * nff, nff / 16, w.p, ch, w.P, w.pp, w.S, prs) &&
                                        w.hpp >= (size_t)prs * (size_t)nff; // + fold_act_wide
    const bool dn_ok = c.dn == FK ? fk_dn_shape_ok(c.dn_pf, c.dn_nb, dn, ds, nff, E, w.p, ch, g.slots, w.Hp, w.hpp, prs, yk, ldy)
                                  : xs_shape_ok(1, c.dn_pf, dn, ds, nff, nff, E, E / 32, w.p, ch, w.Hp, w.hpp, w.S, prs); // + fold_out_wide
    if (!gu_ok || !dn_ok || w.pp < (size_t)prs * (size_t)E) throw std::runtime_error("xw2::moe_wide_v2: a stage's shapes, weights or strides");
    auto pr = [&](const char *l, sycl::event e) { if (ev) ev->emplace_back(l, e); };
    if (group) pr("moe_group.pass2", moe_group(q, ids, K, ne, g)); // pass 1 is ordered but has no returned event
    pr("moe_plan", xw::plan_wide(q, ids, K, ne, g, w.p));
    pr("moe_tiles", xw::split_once_wide(q, w.p, ntok, nu, x, ldx, E, w.P, w.pp));
    if (c.gu == FK) pr("moe_gate_up_fk", full_wide_gu_any(q, c.gu_pf, gu, gs, E, nff, w.p, ch, w.P, w.pp, prs, op, w.Hp, w.hpp));
    else {
        pr("moe_gate_up", small3_wide_any<0>(q, c.gu_pf, gu, gs, E, nff, 2 * nff, nff / 16, w.p, ch, w.P, w.pp, w.S, prs));
        pr("moe_fold", xw::fold_act_wide(q, w.p, ch, ngu, prs, w.S, nff, op, w.Hp, w.hpp));
    }
    if (c.dn == FK) pr("moe_down_fk", full_wide_dn_any(q, c.dn_pf, c.dn_nb, dn, ds, nff, E, w.p, ch, g.slots, w.Hp, w.hpp, prs, yk, ldy));
    else {
        pr("moe_down", small3_wide_any<1>(q, c.dn_pf, dn, ds, nff, nff, E, E / 32, w.p, ch, w.Hp, w.hpp, w.S, prs));
        pr("moe_fold_out", xw::fold_out_wide(q, w.p, K, ndn, prs, w.S, E, yk, ldy));
    }
}
#endif // INK_WIDE_V2_BENCH
} // namespace ink::xw2
#endif // INK_WIDE_V2_HOST_ONLY
