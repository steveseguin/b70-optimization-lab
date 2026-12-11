#pragma once
// xmx_moe_wide.hpp: the NVFP4 layers' experts for steps of 9-32 independent tokens (72-256 routed slots) in compact
// chunks of at most 8 rows, the same bits as the prompt path (xm::prod2<4, 4, 4>) and the 2-8-token path (xm::small3).
// For a separate wide-serving target and its benches only (tools/benches/bench_wide_moe.cpp, isa_wide_moe.cpp; an
// engine build would include it under INK_WIDE_MULTI): ink_run and every header it includes are unchanged.
//
// Why: past 8 tokens the engine runs the prompt path's tiles of 16 slots. At 16 / 32 tokens an application routes
// 128 / 256 slots to ~82 / ~112 experts (uniform routing), 1.55 / 2.29 slots per expert, so ~90 % / ~86 % of the tile
// rows are zero padding. Here every expert's slots become chunks of 8 rows and one remainder (moe_wide_plan.hpp), and
// each chunk runs the 2-8-token kernel's body for its count (1, 2, 4 or 8 DPAS rows): ~6 % / ~13 % unused rows.
//
// Chain (one application, K = ntok x nu slots, in order on the queue):
//   moe_group (unchanged)        experts ascending, slots ascending inside an expert
//   plan_wide                    chunks (expert, first sorted position, rows, first padded row) and the slot maps
//   split_once_wide              P[p][padded row][E]: each token's x split into three bf16 parts once, stored at its
//     or split_gather_wide       valid slots' spad rows (or gathered per sorted position); both zero every rounded tail
//   small3_wide<0>               gate|up segment sums -> S[seg][padded row][2 nff]
//   fold_act_wide                the 9 segments added in order, SITU (+ expert scale), split -> Hp[p][padded row][nff],
//                                with explicit BF16-zero rounded tails
//   small3_wide<1>               down segment sums -> S[seg][padded row][E] (the gate|up sums are dead by then)
//   fold_out_wide                the 5 segments added in order -> yk[slot][E] (the prompt path's output, for
//                                ffn_tail's flat combine); or leave S for a YSegW consumer (combine_seg_wide)
//
// Exactness (each output word equals the prompt path's; README "Matrix engines with exact products"):
//   - weights: the B tiles are XSmall3 DV 2's (decode_vals per lane, joint_matrix_apply), the values XProd2 decodes
//     into local memory (bench_xsmall3_slm A: DV 2 = DV 0 on every word);
//   - inputs: split3 of the same fp32 x (P by padded row; split3 is exact integer/fp32 arithmetic);
//   - DPAS rows do not depend on each other (bench_xm1: tiles of 1, 2, 4, 8 rows give each row the same bits), and all
//     rounded P/Hp tail rows are zero, so a body never consumes another expert's live rows or unwritten slack;
//   - per segment c1 = 0, c23 = 0 and the same DPAS sequence (XSmall3::body<M>, called unchanged); XProd2 adds
//     tot = tot + (c1 + c23) segment by segment from 0, the folds add the stored (c1 + c23) from 0 in segment order:
//     the same fp32 additions in the same order;
//   - SITU: xm::act with the same arguments; the down product's input H is split3 of the same value;
//   - y: each slot's row once (fold_out_wide by spad); invalid ids have no row, as in XProd2.
#include "xmx_moe.hpp"
#include "moe_wide_plan.hpp"
#include <utility>
#include <vector>

namespace ink::xw {
namespace xm = ink::xm;

// Scratch of the wide chain for up to kmax slots: the plan, P and Hp by padded row (prs rows per part) and S (the
// gate|up sums, then the down sums, in one buffer).
struct Wide {
    Plan p;
    uint16_t *P = nullptr, *Hp = nullptr;
    float *S = nullptr;
    size_t pp = 0, hpp = 0; // part strides (elements) of P and Hp
    int kmax = 0, ne = 0, E = 0, nff = 0;
    struct Ledger { size_t P, Hp, S, meta, total; };
    static int nseg_of(int cols) { return (cols / 16 + xm::SEG - 1) / xm::SEG; }
    // the bytes of each piece (S: the larger of the 9-segment gate|up and the 5-segment down sums over padded_bound rows)
    static Ledger ledger(int ne, int kmax, int E, int nff) {
        const WideScratchLayout l = wide_scratch_layout(ne, kmax, E, nff);
        return Ledger{l.p_bytes, l.hp_bytes, l.s_bytes, l.plan_bytes, l.p_bytes + l.hp_bytes + l.s_bytes + l.plan_bytes};
    }
    void shape(int ne_, int kmax_, int E_, int nff_) {
        // (gate|up nff / 16 and down E / 32 B-tile pairs in work-groups of 4)
        if (ne_ <= 0 || ne_ > NE_MAX || kmax_ <= 0 || E_ <= 0 || nff_ <= 0 || E_ % 128 || nff_ % 64)
            throw std::runtime_error("xw::Wide: shapes (ne 1-256, E % 128, nff % 64)");
        ne = ne_; kmax = kmax_; E = E_; nff = nff_;
        pp = (size_t)padded_bound(kmax) * E;
        hpp = (size_t)padded_bound(kmax) * nff;
    }
    void alloc_meta(Device &d) {
        const int cb = chunk_bound(kmax, ne);
        p.count = d.alloc<int32_t>(C_N);
        p.cexp = d.alloc<int32_t>(cb); p.cs0 = d.alloc<int32_t>(cb); p.cn = d.alloc<int32_t>(cb); p.cp0 = d.alloc<int32_t>(cb);
        p.spad = d.alloc<int32_t>(kmax); p.spos = d.alloc<int32_t>(kmax);
    }
    // own allocations for everything
    void alloc(Device &d, int ne_, int kmax_, int E_, int nff_) {
        shape(ne_, kmax_, E_, nff_);
        const Ledger l = ledger(ne, kmax, E, nff);
        alloc_meta(d);
        P = d.alloc<uint16_t>(l.P / 2); Hp = d.alloc<uint16_t>(l.Hp / 2); S = d.alloc<float>(l.S / 4);
    }
    // P, Hp and S carved from caller memory (an engine would alias them into its P scratch, which no other value
    // occupies during the experts); the plan in its own allocations
    void carve(Device &d, int ne_, int kmax_, int E_, int nff_, void *base, size_t bytes) {
        shape(ne_, kmax_, E_, nff_);
        const Ledger l = ledger(ne, kmax, E, nff);
        auto up = [](size_t v) { return (v + 255) / 256 * 256; };
        const size_t oh = up(l.P), os = oh + up(l.Hp);
        if (reinterpret_cast<uintptr_t>(base) % 256 || os + l.S > bytes) throw std::runtime_error("xw::Wide::carve: base alignment or size");
        uint8_t *b = static_cast<uint8_t *>(base);
        P = reinterpret_cast<uint16_t *>(b);
        Hp = reinterpret_cast<uint16_t *>(b + oh);
        S = reinterpret_cast<float *>(b + os);
        alloc_meta(d);
    }
    // Engine integration: P, Hp, S and every plan array share one caller-owned scratch span, with no device allocation.
    void carve_all(int ne_, int kmax_, int E_, int nff_, void *base, size_t bytes) {
        shape(ne_, kmax_, E_, nff_);
        WideScratchCarve c = wide_scratch_carve(ne, kmax, E, nff, base, bytes);
        P = reinterpret_cast<uint16_t *>(c.P);
        Hp = reinterpret_cast<uint16_t *>(c.Hp);
        S = reinterpret_cast<float *>(c.S);
        p = c.plan;
    }
    static int prs_of(int K) { return padded_bound(K); } // S's rows per segment for a step of K slots
};

// The plan from moe_group's output (g.ecount, g.slots): one work-group, lane e = expert e (ne <= 256). Three
// work-group exclusive scans give expert e's first sorted position, first chunk and first padded row; plan_expert writes
// its chunks and its slots' maps. Slots with invalid ids get spad = spos = -1 (moe_group gave them no group: every
// slot's maps are written exactly once). count: chunks, grouped slots, padded rows.
inline sycl::event plan_wide(sycl::queue &q, const int32_t *ids, int K, int ne, MoeGroups g, Plan w) {
    constexpr int GW = NE_MAX;
    if (K <= 0 || ne <= 0 || ne > GW || !g.ecount || !g.slots || !w.count || !w.spad || !w.spos)
        throw std::runtime_error("xw::plan_wide: shapes or missing arrays");
    return q.parallel_for(sycl::nd_range<1>(GW, GW), [=](sycl::nd_item<1> it) {
        const int e = (int)it.get_local_id(0);
        const auto grp = it.get_group();
        for (int s = e; s < K; s += GW) plan_invalid(w, ids, s, ne);
        const int cnt = e < ne ? g.ecount[e] : 0, nch = chunks_of(cnt), npd = padded_of(cnt);
        const int start = sycl::exclusive_scan_over_group(grp, cnt, sycl::plus<int>());
        const int c0 = sycl::exclusive_scan_over_group(grp, nch, sycl::plus<int>());
        const int p0 = sycl::exclusive_scan_over_group(grp, npd, sycl::plus<int>());
        const int tc = sycl::reduce_over_group(grp, nch, sycl::plus<int>());
        const int tv = sycl::reduce_over_group(grp, cnt, sycl::plus<int>());
        const int tp = sycl::reduce_over_group(grp, npd, sycl::plus<int>());
        if (e == 0) { w.count[C_CHUNKS] = tc; w.count[C_VALID] = tv; w.count[C_PADDED] = tp; }
        if (cnt > 0) plan_expert(w, e, cnt, start, c0, p0, g.slots);
    });
}

// P[p][padded row][cols]: sorted position s < count[C_VALID] holds slot slots[s], stored at that slot's spad row.
// Work-item s also owns chunks s, s+K, ... and writes zero to every rounded tail row. Valid and tail rows are disjoint,
// and all three parts are written for each row below count[C_PADDED].
inline sycl::event split_gather_wide(sycl::queue &q, MoeGroups g, Plan w, int K, const float *x, int cols, int ku, int ldx, uint16_t *P, size_t pp) {
    if (K <= 0 || cols <= 0 || cols % 8 || ku <= 0 || ldx < cols || ldx % 4 || pp % 8 || pp < (size_t)padded_bound(K) * cols ||
        reinterpret_cast<uintptr_t>(x) % 16 || reinterpret_cast<uintptr_t>(P) % 16)
        throw std::runtime_error("xw::split_gather_wide: shapes or alignment");
    return q.parallel_for(sycl::range<2>((size_t)K, (size_t)cols / 8), [=](sycl::id<2> id) {
        const int s = (int)id[0], c8 = (int)id[1] * 8;
        if (s < w.count[C_VALID]) {
            const int slot = g.slots[s], p = w.spad[slot];
            const float *row = x + (size_t)(slot / ku) * ldx + c8;
            const sycl::float4 v0 = *reinterpret_cast<const sycl::float4 *>(row), v1 = *reinterpret_cast<const sycl::float4 *>(row + 4);
            sycl::vec<uint16_t, 8> a, b, c;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                uint16_t p0, p1, p2;
                split3(i < 4 ? v0[i] : v1[i - 4], p0, p1, p2);
                a[i] = p0; b[i] = p1; c[i] = p2;
            }
            uint16_t *o = P + (size_t)p * cols + c8;
            *reinterpret_cast<sycl::vec<uint16_t, 8> *>(o) = a;
            *reinterpret_cast<sycl::vec<uint16_t, 8> *>(o + pp) = b;
            *reinterpret_cast<sycl::vec<uint16_t, 8> *>(o + 2 * pp) = c;
        }
        const sycl::vec<uint16_t, 8> z(uint16_t{0});
        for (int t = s; t < w.count[C_CHUNKS]; t += K) {
            const int cnt = w.cn[t], m = body_rows(cnt), p0 = w.cp0[t];
            for (int r = cnt; r < m; ++r) {
                uint16_t *o = P + (size_t)(p0 + r) * cols + c8;
                *reinterpret_cast<sycl::vec<uint16_t, 8> *>(o) = z;
                *reinterpret_cast<sycl::vec<uint16_t, 8> *>(o + pp) = z;
                *reinterpret_cast<sycl::vec<uint16_t, 8> *>(o + 2 * pp) = z;
            }
        }
    });
}
// The same P with each token's row read and split once (x is 147-295 KB at 16-32 tokens): a work-item owns 8 columns
// of token t, stores its parts at its valid picks' spad rows, then owns chunks t, t+ntok, ... for zero tail writes.
// The stored valid words are split_gather_wide's (the same split3 of the same value at the same padded row).
inline sycl::event split_once_wide(sycl::queue &q, Plan w, int ntok, int nu, const float *x, int ldx, int cols, uint16_t *P, size_t pp) {
    if (ntok <= 0 || nu <= 0 || cols <= 0 || cols % 8 || ldx < cols || (ntok > 1 && ldx % 4) || pp % 8 ||
        pp < (size_t)padded_bound(ntok * nu) * cols || reinterpret_cast<uintptr_t>(x) % 16 || reinterpret_cast<uintptr_t>(P) % 16)
        throw std::runtime_error("xw::split_once_wide: shapes or alignment");
    return q.parallel_for(sycl::range<2>((size_t)ntok, (size_t)cols / 8), [=](sycl::id<2> id) {
        const int t = (int)id[0], c8 = (int)id[1] * 8;
        const float *row = x + (size_t)t * ldx + c8;
        const sycl::float4 v0 = *reinterpret_cast<const sycl::float4 *>(row), v1 = *reinterpret_cast<const sycl::float4 *>(row + 4);
        sycl::vec<uint16_t, 8> a, b, c;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            uint16_t p0, p1, p2;
            split3(i < 4 ? v0[i] : v1[i - 4], p0, p1, p2);
            a[i] = p0; b[i] = p1; c[i] = p2;
        }
        for (int k = 0; k < nu; ++k) {
            const int p = w.spad[(size_t)t * nu + k];
            if (p < 0) continue;
            uint16_t *o = P + (size_t)p * cols + c8;
            *reinterpret_cast<sycl::vec<uint16_t, 8> *>(o) = a;
            *reinterpret_cast<sycl::vec<uint16_t, 8> *>(o + pp) = b;
            *reinterpret_cast<sycl::vec<uint16_t, 8> *>(o + 2 * pp) = c;
        }
        const sycl::vec<uint16_t, 8> z(uint16_t{0});
        for (int ch = t; ch < w.count[C_CHUNKS]; ch += ntok) {
            const int cnt = w.cn[ch], m = body_rows(cnt), p0 = w.cp0[ch];
            for (int r = cnt; r < m; ++r) {
                uint16_t *o = P + (size_t)(p0 + r) * cols + c8;
                *reinterpret_cast<sycl::vec<uint16_t, 8> *>(o) = z;
                *reinterpret_cast<sycl::vec<uint16_t, 8> *>(o + pp) = z;
                *reinterpret_cast<sycl::vec<uint16_t, 8> *>(o + 2 * pp) = z;
            }
        }
    });
}

// The engine's 2-8-token product kernel per chunk: XSmall3<8, MODE, 4, 1, 0, 2> (zero local memory: B tiles in
// registers, NoLocal bs / hs) with its body<1 / 2 / 4 / 8> called unchanged. Work-group = 4 sub-groups of one chunk x 4
// consecutive B-tile pairs x one segment, as XSmall3's grid with chunks for tiles. The only differences from
// XSmall3::operator(): the chunk's expert, first sorted position and rows come from the plan, and its segment sums go
// to S + (seg prs + padded row) ncol (segment-major, padded rows) instead of S + (tile nseg + seg) 8 ncol.
template <int MODE> struct XSmall3W {
    using K3 = xm::XSmall3<CH, MODE, 4, 1, 0, 2, false>; // = the engine's xm::small3<SB_MAX, MODE, 4, 1, 0, 2> kernel
    static constexpr int SR = 4;
    const uint8_t *W; size_t estride; int cols, nff, ncol;
    Plan w; const uint16_t *P; size_t pp; float *S; int prs;
    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<2> it) const {
        const int t = (int)it.get_group(0);
        if (t >= w.count[C_CHUNKS]) return;
        // the production functor with the members its body reads (W, estride, cols, nff, ncol, P, pp); the rest unused
        const K3 k{.W = W, .estride = estride, .cols = cols, .nff = nff, .ncol = ncol, .g = MoeGroups{}, .P = P, .pp = pp, .one = false,
                   .S = S, .gridrb = 0, .ctr = nullptr, .op = xm::ActOp{nullptr, 0.0f, 0.0f}, .Hp = nullptr, .hpp = 0, .Y = nullptr,
                   .ldy = 0, .Sg = nullptr, .ngu = 0, .bs = xm::NoLocal{}, .hs = xm::NoLocal{}};
        const auto sg = it.get_sub_group();
        const int sgi = (int)sg.get_group_linear_id(), ln = (int)sg.get_local_linear_id();
        const int steps = cols / 16, nseg = (steps + xm::SEG - 1) / xm::SEG;
        const int gi = (int)it.get_group(1), seg = gi % nseg, rbk = (gi / nseg) * SR + sgi;
        const int k0 = seg * xm::SEG, ns = sycl::min(xm::SEG, steps - k0), cnt = w.cn[t];
        const uint8_t *We = W + (size_t)w.cexp[t] * estride;
        const uint8_t *w0 = We + (size_t)k.blkof(rbk, 0) * steps * xm::TB, *w1 = We + (size_t)k.blkof(rbk, 1) * steps * xm::TB;
        const size_t row0 = (size_t)w.cp0[t];
        float *sb = S + ((size_t)seg * prs + (size_t)w.cp0[t]) * ncol, *so = sb + k.colof(rbk, 0), *so1 = sb + k.colof(rbk, 1);
        if (cnt <= 1) k.template body<1>(sg, sgi, ln, w0, w1, k0, ns, row0, so, so1);
        else if (cnt <= 2) k.template body<2>(sg, sgi, ln, w0, w1, k0, ns, row0, so, so1);
        else if (cnt <= 4) k.template body<4>(sg, sgi, ln, w0, w1, k0, ns, row0, so, so1);
        else k.template body<8>(sg, sgi, ln, w0, w1, k0, ns, row0, so, so1);
    }
};
// MODE 0: gate|up (cols = E inputs, nrb = nff / 16 B-tile pairs, ncol = 2 nff); MODE 1: down (cols = nff, nrb = E / 32,
// ncol = E). chmax: grid chunks (chunk_bound(K, ne)); P part stride pp; S rows per segment prs (>= count[C_PADDED])
template <int MODE>
inline sycl::event small3_wide(sycl::queue &q, const uint8_t *W, size_t estride, int cols, int nff, int ncol, int nrb, Plan w, int chmax,
                               const uint16_t *P, size_t pp, float *S, int prs) {
    constexpr int SR = XSmall3W<MODE>::SR;
    const int steps = cols / 16, nseg = (steps + xm::SEG - 1) / xm::SEG;
    if (cols <= 0 || cols % 16 || nrb <= 0 || nrb % SR || chmax <= 0 || prs <= 0 || pp < (size_t)prs * cols ||
        ncol < (MODE == 0 ? 2 * nff : 32 * nrb))
        throw std::runtime_error("xw::small3_wide: shapes");
    return q.parallel_for(sycl::nd_range<2>(sycl::range<2>((size_t)chmax, (size_t)(nrb / SR) * nseg * SR * 16), sycl::range<2>(1, SR * 16)),
                          XSmall3W<MODE>{W, estride, cols, nff, ncol, w, P, pp, S, prs});
}

// gate|up: H in parts at each chunk's padded rows, Hp[p][p0 + r][i]: small_fold_act_c's arithmetic (the 9 segments
// read first, then added in order from 0; SITU with the expert's scale). Rounded tail rows get explicit BF16 zeros.
inline sycl::event fold_act_wide(sycl::queue &q, Plan w, int chmax, int nseg, int prs, const float *S, int nff, xm::ActOp op, uint16_t *Hp, size_t hpp) {
    if (chmax <= 0 || nseg <= 0 || prs <= 0 || nff <= 0 || hpp < (size_t)prs * nff) throw std::runtime_error("xw::fold_act_wide: shapes");
    return q.parallel_for(sycl::range<2>((size_t)chmax, (size_t)nff), [=](sycl::id<2> id) {
        const int t = (int)id[0], i = (int)id[1];
        if (t >= w.count[C_CHUNKS]) return;
        const int cnt = w.cn[t], p0 = w.cp0[t];
        const bool sc = op.escale != nullptr;
        const float es = sc ? op.escale[w.cexp[t]] : 1.0f;
        const size_t ss = (size_t)prs * 2 * nff; // one segment's padded rows
        constexpr int NS = 9; // gate|up of 2,304 inputs: the reads first (unrolled), then the same additions in order
        for (int r = 0; r < cnt; ++r) {
            const float *rw = S + (size_t)(p0 + r) * 2 * nff;
            float tg = 0.0f, tu = 0.0f;
            if (nseg == NS) {
                float vg[NS], vu[NS];
#pragma unroll
                for (int s = 0; s < NS; ++s) {
                    const float *row = rw + (size_t)s * ss;
                    vg[s] = row[i]; vu[s] = row[nff + i];
                }
#pragma unroll
                for (int s = 0; s < NS; ++s) { tg = tg + vg[s]; tu = tu + vu[s]; }
            } else
                for (int s = 0; s < nseg; ++s) {
                    const float *row = rw + (size_t)s * ss;
                    tg = tg + row[i];
                    tu = tu + row[nff + i];
                }
            uint16_t a, b, d;
            split3(xm::act(tg, tu, es, sc, op.beta, op.lb), a, b, d);
            uint16_t *o = Hp + (size_t)(p0 + r) * nff + i;
            o[0] = a; o[hpp] = b; o[2 * hpp] = d;
        }
        for (int r = cnt; r < body_rows(cnt); ++r) {
            uint16_t *o = Hp + (size_t)(p0 + r) * nff + i;
            o[0] = 0; o[hpp] = 0; o[2 * hpp] = 0;
        }
    });
}
// down: y[s][c] = slot s's segments added in order from 0 (small_fold_out_c's arithmetic), one work-item per (slot,
// column) through spad; slots without an expert keep their row
inline sycl::event fold_out_wide(sycl::queue &q, Plan w, int K, int nseg, int prs, const float *S, int ncol, float *Y, int ldy) {
    if (K <= 0 || nseg <= 0 || prs <= 0 || ncol <= 0 || ldy < ncol) throw std::runtime_error("xw::fold_out_wide: shapes");
    return q.parallel_for(sycl::range<2>((size_t)K, (size_t)ncol), [=](sycl::id<2> id) {
        const int s = (int)id[0], c = (int)id[1];
        const int p = w.spad[s];
        if (p < 0) return;
        float tot = 0.0f;
        for (int g = 0; g < nseg; ++g) tot = tot + S[((size_t)g * prs + p) * ncol + c];
        Y[(size_t)s * ldy + c] = tot;
    });
}

// The down sums left as segments for a consumer that adds them itself (a wide ffn_tail): fz::combine_seg's generic
// arithmetic with slot s's row at padded row spad[s]. A missing pick (spad < 0 or an out-of-range id) contributes
// nothing and never reads S, escale or a routing weight; an all-invalid token returns +0.0f.
struct YSegW { const float *ys = nullptr; const int32_t *spad = nullptr; int nseg = 0, prs = 0, ne = 0; };
inline float combine_seg_wide(YSegW sg, const float *escale, const int32_t *ids, const float *w, int nu, int n, int t, int c) {
    float acc = 0.0f;
    for (int k = 0; k < nu; ++k) {
        const int s = t * nu + k, p = sg.spad[s];
        if (p < 0 || !id_valid(ids[s], sg.ne)) continue;
        float v = 0.0f;
        for (int g = 0; g < sg.nseg; ++g) v = v + sg.ys[((size_t)g * sg.prs + p) * n + c];
        if (escale) v = v * escale[ids[s]];
        v = v * w[s];
        acc = k == 0 ? v : acc + v;
    }
    return acc;
}

// One application's wide chain (K = ntok nu <= w.kmax slots of ids). group: run moe_group first (else g holds this
// step's grouping). gather 0: split_gather_wide, 1: split_once_wide. yk null: stop after the down sums (S for a YSegW
// consumer, rows per segment prs_of(K)). ev: (label, event) of every launch, for the profiler.
using Events = std::vector<std::pair<const char *, sycl::event>>;
inline void moe_wide(sycl::queue &q, const int32_t *ids, int ntok, int nu, int ne, MoeGroups g, const Wide &w, const float *x, int ldx,
                     const uint8_t *gu, size_t gs, const uint8_t *dn, size_t ds, xm::ActOp op, float *yk, int ldy, int gather,
                     bool group = true, Events *ev = nullptr) {
    const int K = ntok * nu, E = w.E, nff = w.nff;
    if (ntok <= 0 || nu <= 0 || K > w.kmax || ne != w.ne || !w.P || !w.Hp || !w.S) throw std::runtime_error("xw::moe_wide: shapes or scratch");
    const int ch = chunk_bound(K, ne), prs = Wide::prs_of(K), ngu = Wide::nseg_of(E), ndn = Wide::nseg_of(nff);
    auto pr = [&](const char *l, sycl::event e) { if (ev) ev->emplace_back(l, e); };
    if (group) pr("moe_group.pass2", moe_group(q, ids, K, ne, g)); // pass 1 is ordered but has no returned event
    pr("moe_plan", plan_wide(q, ids, K, ne, g, w.p));
    pr("moe_tiles", gather ? split_once_wide(q, w.p, ntok, nu, x, ldx, E, w.P, w.pp) : split_gather_wide(q, g, w.p, K, x, E, nu, ldx, w.P, w.pp));
    pr("moe_gate_up", small3_wide<0>(q, gu, gs, E, nff, 2 * nff, nff / 16, w.p, ch, w.P, w.pp, w.S, prs));
    pr("moe_fold", fold_act_wide(q, w.p, ch, ngu, prs, w.S, nff, op, w.Hp, w.hpp));
    pr("moe_down", small3_wide<1>(q, dn, ds, nff, nff, E, E / 32, w.p, ch, w.Hp, w.hpp, w.S, prs));
    if (yk) pr("moe_fold_out", fold_out_wide(q, w.p, K, ndn, prs, w.S, E, yk, ldy));
}
} // namespace ink::xw
