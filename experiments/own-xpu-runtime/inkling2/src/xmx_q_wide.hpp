#pragma once
// xmx_q_wide.hpp: compact 1/2/4/8-row XQ experts for 9-32 independent tokens (72-256 routed slots), bit for bit the
// production XQ prompt path (xmx_q.hpp XProdQ). New standalone wide-serving header: no production dispatch is changed.
//
// moe_group orders slots by expert, then xw::plan_wide splits every active expert into chunks of eight and a remainder.
// XSmallQWide calls XFullQ's body<1/2/4/8> unchanged, with P/Hp addressed by padded row. Q4_K/Q5_K use xqX by original
// token exactly as XFullQ does; XProdQ's per-16-row xqXG is not needed. Thus chunking cannot change a compensated sum,
// scale/min FMA, three-part DPAS chain, eight-block fold, SITU activation, or output scatter. Rounded P/Hp tails are
// explicitly BF16 zero; invalid ids have no padded row and retain their output words, as in production.
#include "moe_wide_plan.hpp"
#ifndef INK_XQ_WIDE_HOST_ONLY
#include "xmx_moe_wide.hpp"
#include "xmx_q.hpp"
#include <limits>
#include <utility>
#include <vector>
#endif

namespace ink::xqw {
// Host-checked, 256-byte-aligned scratch layout. X (the original token sums) remains caller-owned; no S or XG exists.
struct ScratchLayout {
    size_t p_off = 0, hp_off = 0, plan_off = 0, total = 0;
    size_t p_bytes = 0, hp_bytes = 0, plan_bytes = 0;
};
inline ScratchLayout scratch_layout(int ne, int kmax, int E, int nff) {
    if (ne <= 0 || ne > xw::NE_MAX || kmax <= 0 || kmax > xw::TOK_MAX * 8 || E <= 0 || nff <= 0 || E % 64 || nff % 64)
        throw std::runtime_error("xqw::scratch_layout: shapes (ne 1-256, K 1-256, E/nff multiples of 64)");
    const size_t prs = (size_t)xw::padded_bound(kmax);
    ScratchLayout l;
    l.p_bytes = xw::wide_bytes(xw::wide_bytes(xw::wide_bytes(3, prs), (size_t)E), 2);
    l.hp_bytes = xw::wide_bytes(xw::wide_bytes(xw::wide_bytes(3, prs), (size_t)nff), 2);
    const size_t cb = (size_t)xw::chunk_bound(kmax, ne);
    l.plan_bytes = xw::wide_bytes(xw::wide_add(xw::wide_add(xw::C_N, xw::wide_bytes(4, cb)), xw::wide_bytes(2, (size_t)kmax)), 4);
    l.hp_off = xw::wide_align256(l.p_bytes);
    l.plan_off = xw::wide_add(l.hp_off, xw::wide_align256(l.hp_bytes));
    l.total = xw::wide_add(l.plan_off, l.plan_bytes);
    return l;
}
struct ScratchCarve {
    ScratchLayout layout;
    uint8_t *P = nullptr, *Hp = nullptr;
    xw::Plan plan;
};
inline ScratchCarve scratch_carve(int ne, int kmax, int E, int nff, void *base, size_t bytes) {
    ScratchCarve c;
    c.layout = scratch_layout(ne, kmax, E, nff);
    if (!base || reinterpret_cast<uintptr_t>(base) % 256 || bytes < c.layout.total)
        throw std::runtime_error("xqw::scratch_carve: base alignment or size");
    uint8_t *b = static_cast<uint8_t *>(base);
    c.P = b + c.layout.p_off;
    c.Hp = b + c.layout.hp_off;
    c.plan = xw::wide_plan_carve(ne, kmax, b + c.layout.plan_off, c.layout.plan_bytes);
    return c;
}
// The compact P/Hp/plan span must fit even the prompt path's conservative 16-row P/Hp allocation, before counting the
// xqXG storage that this path eliminates. xqX is identical in both arms and therefore cancels from the comparison.
inline bool fits_prompt_scratch(int ne, int kmax, int E, int nff) {
    constexpr int prompt_rows = 16; // MOE_TS, kept host-only independent of SYCL headers
    const size_t tiles = (size_t)ne + (size_t)kmax / prompt_rows;
    const size_t prompt = xw::wide_bytes(xw::wide_bytes(xw::wide_bytes(tiles, 3 * prompt_rows), (size_t)E + nff), 2);
    return scratch_layout(ne, kmax, E, nff).total <= prompt;
}

#ifndef INK_XQ_WIDE_HOST_ONLY
struct WideQ {
    xw::Plan p;
    uint16_t *P = nullptr, *Hp = nullptr;
    size_t pp = 0, hpp = 0; // BF16-element strides between input/activation parts
    int kmax = 0, ne = 0, E = 0, nff = 0;
    struct Ledger { size_t P, Hp, meta, total; };
    static Ledger ledger(int ne, int kmax, int E, int nff) {
        const ScratchLayout l = scratch_layout(ne, kmax, E, nff);
        return Ledger{l.p_bytes, l.hp_bytes, l.plan_bytes, l.total};
    }
    void shape(int ne_, int kmax_, int E_, int nff_) {
        (void)scratch_layout(ne_, kmax_, E_, nff_);
        ne = ne_; kmax = kmax_; E = E_; nff = nff_;
        pp = (size_t)xw::padded_bound(kmax) * E;
        hpp = (size_t)xw::padded_bound(kmax) * nff;
    }
    void alloc_meta(Device &d) {
        const int cb = xw::chunk_bound(kmax, ne);
        p.count = d.alloc<int32_t>(xw::C_N);
        p.cexp = d.alloc<int32_t>(cb); p.cs0 = d.alloc<int32_t>(cb);
        p.cn = d.alloc<int32_t>(cb); p.cp0 = d.alloc<int32_t>(cb);
        p.spad = d.alloc<int32_t>(kmax); p.spos = d.alloc<int32_t>(kmax);
    }
    void alloc(Device &d, int ne_, int kmax_, int E_, int nff_) {
        shape(ne_, kmax_, E_, nff_);
        const Ledger l = ledger(ne, kmax, E, nff);
        alloc_meta(d);
        P = d.alloc<uint16_t>(l.P / 2); Hp = d.alloc<uint16_t>(l.Hp / 2);
    }
    // One caller-owned span, including every plan array. Suitable for aliasing the engine's P allocation.
    void carve_all(int ne_, int kmax_, int E_, int nff_, void *base, size_t bytes) {
        ScratchCarve c = scratch_carve(ne_, kmax_, E_, nff_, base, bytes); // validate the whole replacement before committing it
        shape(ne_, kmax_, E_, nff_);
        P = reinterpret_cast<uint16_t *>(c.P); Hp = reinterpret_cast<uint16_t *>(c.Hp); p = c.plan;
    }
};

// One compact chunk. The product and its SLM layout are XFullQ's (128 GRF; no new local-memory class). MODE 0 is
// gate|up + SITU + split3 to padded Hp, MODE 1 is down + scatter to the original slots.
template <int F, int MODE, int PB = 2, int SRF = 4, int GRF = 128> struct XSmallQWide {
    using KF = xq::XFullQ<F, xw::CH, MODE, PB, SRF, GRF>;
    using LF = xq::Lay<F>;
    const uint8_t *W; size_t estride; int cols, nff;
    MoeGroups g; xw::Plan w;
    const uint16_t *P; size_t pp;
    const float *X; int xdiv;
    xm::ActOp op; uint16_t *Hp; size_t hpp; float *Y; int ldy;
    sycl::local_accessor<float, 1> st;
    sycl::local_accessor<uint32_t, 1> lt;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<GRF>};
    }
    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<2> it) const {
        const int t = (int)it.get_group(0);
        if (t >= w.count[xw::C_CHUNKS]) return;
        const auto sg = it.get_sub_group();
        const int sgi = (int)sg.get_group_linear_id(), ln = (int)sg.get_local_linear_id(), gi = (int)it.get_group(1);
        const int cnt = w.cn[t], s0 = w.cs0[t], p0 = w.cp0[t], e = w.cexp[t];
        const int blk = MODE != 1 ? sgi * (nff / 16) + gi : gi * SRF + sgi;
        const uint8_t *wb = W + (size_t)e * estride + (size_t)blk * LF::rb16(cols);
        int tok[xw::CH];
#pragma unroll
        for (int q = 0; q < xw::CH; ++q)
            tok[q] = (!LF::KQ || MODE == 1) ? 0 : g.slots[s0 + sycl::min(q, cnt - 1)] / xdiv;
        { // XFullQ's LUT, including the arithmetic formats' BF16 pair table used by bits16.
            const int lid = (int)it.get_local_linear_id(), nl = (int)it.get_local_range(1);
            for (int i = lid; i < xq::Lut<F>::N; i += nl) lt[i] = xq::lut_pair<F>(i);
            sycl::group_barrier(it.get_group());
        }
        // Only body() is borrowed; all fields it reads are identical to a full_q invocation at this padded row.
        const KF k{.W = W, .estride = estride, .cols = cols, .nff = nff, .g = MoeGroups{}, .P = P, .pp = pp, .one = false,
                   .X = X, .xdiv = xdiv, .op = op, .Hp = Hp, .hpp = hpp, .Y = Y, .ldy = ldy, .st = st, .lt = lt};
        if (cnt <= 1) k.template body<1>(sg, sgi, ln, wb, (size_t)p0, tok);
        else if (cnt <= 2) k.template body<2>(sg, sgi, ln, wb, (size_t)p0, tok);
        else if (cnt <= 4) k.template body<4>(sg, sgi, ln, wb, (size_t)p0, tok);
        else k.template body<8>(sg, sgi, ln, wb, (size_t)p0, tok);
        const float *sp = &st[0];
        if constexpr (MODE == 0) {
            sycl::group_barrier(it.get_group());
            const int lid = (int)it.get_local_linear_id(), m = xw::body_rows(cnt);
            const bool sc = op.escale != nullptr;
            const float es = sc ? op.escale[e] : 1.0f;
            for (int id = lid; id < m * 16; id += 32) {
                const int r = id / 16, c = id % 16;
                uint16_t *o = Hp + (size_t)(p0 + r) * nff + gi * 16 + c;
                if (r < cnt)
                    split3_store(xm::act(sp[r * 16 + c], sp[xw::CH * 16 + r * 16 + c], es, sc, op.beta, op.lb), o, hpp);
                else { o[0] = 0; o[hpp] = 0; o[2 * hpp] = 0; }
            }
        } else {
            sycl::group_barrier(sg);
            const int row = blk * 16 + ln;
            for (int r = 0; r < cnt; ++r)
                Y[(size_t)g.slots[s0 + r] * ldy + row] = sp[(size_t)sgi * xw::CH * 16 + r * 16 + ln];
        }
    }
};

template <int F, int MODE, int PB = 2, int SRF = 4, int GRF = 128>
inline sycl::event small_q_wide_f(sycl::queue &q, const uint8_t *W, size_t estride, int cols, int nff, int rows, MoeGroups g,
                                  xw::Plan w, int chmax, int prs, const uint16_t *P, size_t pp, const float *X, int xdiv,
                                  xm::ActOp op, uint16_t *Hp, size_t hpp, float *Y, int ldy) {
    static_assert(MODE == 0 || MODE == 1, "XSmallQWide: gate|up or down");
    if (nff <= 0 || nff > std::numeric_limits<int>::max() / 2) throw std::runtime_error("xqw::small_q_wide: nff");
    const int gate_rows = 2 * nff;
    if (!W || !P || cols <= 0 || cols % 32 || (cols / 32) % PB || nff % 16 || rows <= 0 || chmax <= 0 || prs <= 0 ||
        (MODE == 0 && (cols % 256 || rows != gate_rows)) || (MODE == 1 && ((rows / 16) % SRF || rows % 64)) ||
        pp < (size_t)prs * cols || (MODE == 0 && xq::Lay<F>::KQ && (!X || xdiv <= 0)) ||
        (MODE == 0 && (!Hp || hpp < (size_t)prs * nff)) || (MODE == 1 && (!Y || ldy < rows)))
        throw std::runtime_error("xqw::small_q_wide: format, shapes, scratch, or sums");
    const int sgw = MODE != 1 ? 2 : SRF, ngr = MODE != 1 ? nff / 16 : rows / 16 / SRF;
    return q.submit([&](sycl::handler &h) {
        sycl::local_accessor<float, 1> st((size_t)sgw * xw::CH * 16, h);
        sycl::local_accessor<uint32_t, 1> lt(xq::Lut<F>::N, h);
        h.parallel_for(sycl::nd_range<2>(sycl::range<2>((size_t)chmax, (size_t)ngr * sgw * 16), sycl::range<2>(1, (size_t)sgw * 16)),
                       XSmallQWide<F, MODE, PB, SRF, GRF>{W, estride, cols, nff, g, w, P, pp, X, xdiv, op, Hp, hpp, Y, ldy, st, lt});
    });
}
template <int MODE>
inline sycl::event small_q_wide(sycl::queue &q, int f, const uint8_t *W, size_t estride, int cols, int nff, int rows, MoeGroups g,
                                xw::Plan w, int chmax, int prs, const uint16_t *P, size_t pp, const float *X, int xdiv,
                                xm::ActOp op, uint16_t *Hp, size_t hpp, float *Y, int ldy) {
    if constexpr (MODE == 1) {
        if (f == xq::F_Q5_0) return small_q_wide_f<xq::F_Q5_0, 1>(q, W, estride, cols, nff, rows, g, w, chmax, prs, P, pp, X, xdiv, op, Hp, hpp, Y, ldy);
        if (f == xq::F_IQ4_NL) return small_q_wide_f<xq::F_IQ4_NL, 1>(q, W, estride, cols, nff, rows, g, w, chmax, prs, P, pp, X, xdiv, op, Hp, hpp, Y, ldy);
    } else {
        if (f == xq::F_Q5_K) return small_q_wide_f<xq::F_Q5_K, MODE>(q, W, estride, cols, nff, rows, g, w, chmax, prs, P, pp, X, xdiv, op, Hp, hpp, Y, ldy);
        if (f == xq::F_Q4_K) return small_q_wide_f<xq::F_Q4_K, MODE>(q, W, estride, cols, nff, rows, g, w, chmax, prs, P, pp, X, xdiv, op, Hp, hpp, Y, ldy);
        if (f == xq::F_IQ4_XS) return small_q_wide_f<xq::F_IQ4_XS, MODE>(q, W, estride, cols, nff, rows, g, w, chmax, prs, P, pp, X, xdiv, op, Hp, hpp, Y, ldy);
    }
    throw std::runtime_error("xqw::small_q_wide: format");
}

using Events = std::vector<std::pair<const char *, sycl::event>>;
// Complete application chain. xqX is [ntok][E/32], never retiled or repadded. gather 0: per sorted position; 1: split once.
inline void moe_wide_q(sycl::queue &q, const int32_t *ids, int ntok, int nu, int ne, MoeGroups g, const WideQ &w,
                       const float *x, int ldx, int fg, const uint8_t *gu, size_t gs, int fd, const uint8_t *dn, size_t ds,
                       float *X, xm::ActOp op, float *yk, int ldy, int gather, bool group = true, Events *ev = nullptr) {
    if (ntok <= 0 || nu <= 0 || ne != w.ne || w.kmax <= 0 || w.E <= 0 || w.nff <= 0 || !ids || !x || !gu || !dn || !w.P || !w.Hp ||
        !X || !yk || (gather != 0 && gather != 1))
        throw std::runtime_error("xqw::moe_wide_q: shapes or scratch");
    const int E = w.E, nff = w.nff;
    if (ntok > w.kmax / nu || nff > std::numeric_limits<int>::max() / 2 || ldx < E || ldy < E)
        throw std::runtime_error("xqw::moe_wide_q: overflowing or incompatible shape");
    const int K = ntok * nu, gate_rows = 2 * nff;
    const int ch = xw::chunk_bound(K, ne), prs = xw::padded_bound(K);
    auto pr = [&](const char *l, sycl::event e) { if (ev) ev->emplace_back(l, e); };
    if (group) pr("moe_group.pass2", moe_group(q, ids, K, ne, g));
    pr("moe_plan", xw::plan_wide(q, ids, K, ne, g, w.p));
    pr("moe_tiles", gather ? xw::split_once_wide(q, w.p, ntok, nu, x, ldx, E, w.P, w.pp)
                           : xw::split_gather_wide(q, g, w.p, K, x, E, nu, ldx, w.P, w.pp));
    if (fg == xq::F_Q4_K || fg == xq::F_Q5_K) pr("moe_xsum", xq::xsum(q, x, ldx, nullptr, 0, ntok, E, X));
    pr("moe_gate_up", small_q_wide<0>(q, fg, gu, gs, E, nff, gate_rows, g, w.p, ch, prs, w.P, w.pp, X, nu, op, w.Hp, w.hpp, nullptr, 0));
    pr("moe_down", small_q_wide<1>(q, fd, dn, ds, nff, nff, E, g, w.p, ch, prs, w.Hp, w.hpp, nullptr, nu, op, nullptr, 0, yk, ldy));
}
#endif
} // namespace ink::xqw
