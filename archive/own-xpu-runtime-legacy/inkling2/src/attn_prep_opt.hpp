// attn_prep_opt.hpp: R13 study arms for attn_prep's relative-bias table (fused.hpp attn_prep). engine.hpp includes it in
// every build. Production instantiates only: arm A attn_prep_dc (ApoDcK; INK_PREP_DC=1, steps of 2..SB_MAX tokens, D = 8) in
// ink_run and ink_run_multi, and arm C attn_prep_tiles<8, true> (ApoRtK<8, true>; INK_WIDE_PREP=1) under #ifdef
// INK_WIDE_MULTI only. attn_prep_part and attn_prep_tiles_rt (the TR 16 / 24 tiles) stay under #ifdef INK_APO_BENCH.
// None of the arms handles PrepArgs::q0 (app 47's upstream Q / R pruning): need_geo rejects q0 != 0.
// Every arm takes fz::PrepArgs and writes exactly what
// fz::attn_prep writes (Q in place, Kx / Vx when non-null, the FP16 K / V cache slots, the convolution states incl.
// st_tok and the per-row SeqRow states, Rc, and the table segments [0, bias_segs(ext, tab_live, 128)) of tab), bit for
// bit, in FMA and -DINK_NO_FMA builds.
//
// What the table is: tab[g][d] = sum_{i = 0..15} rel_bias[d][i] * Rc[g][i] (mac(), i ascending from 0.0f), g = t nh + h
// over all ntok x 24 (token, head) rows, d < 1,024. rel_bias is ONE [1024][16] F32 matrix per physical layer (GGUF
// blk.p.attn_rel_bias.weight [16, 1024]): 64 KB, shared by all 24 heads and all tokens. Production gives every
// (row, 128-distance segment) its own 128-thread work-group (192 of the 232 work-groups per token), and each of a row's
// 8 work-groups re-clips the row (wg_sum: 2 barriers) and passes it through local memory (a 3rd barrier) before 16
// rel_bias loads and 16 FMAs per thread. Its loop over i has the run-time bound a.nr.
//
// Arms (all keep rel_bias in its [1024][16] layout; DO-NOT-REPEAT R12d closed the transposed [16][1024] copy):
//  A  attn_prep_dc(q, a, D): production's work-groups, but each R work-group computes D consecutive segments of its
//     row (one clip, one wg_sum, D x 128 distances; nr = 16 at compile time, the segment loop unrolled by 2). D = 1 is
//     production's layout with only the compile-time nr: it separates that effect from the segment merge.
//  B  attn_prep_tiles<TR, false>(q, a, S): production's Q and K / V work-groups unchanged; the table in row tiles: one
//     128-thread work-group = TR consecutive rows x S segments, no local memory, no barrier. Each sub-group clips the
//     tile's TR rows itself (lane i holds value i: the same arithmetic as production's sub-group 0), keeps them in TR
//     registers, and lane j of sub-group s loads distance seg x 128 + 16 s + j's 16 rel_bias values ONCE per segment and
//     uses them for all TR rows (the row value as a broadcast operand). rel_bias loads per row: TR x fewer.
//  C  attn_prep_tiles<TR, true>(q, a, S): B's tiles plus attn_prep_sg's sub-group rows for Q and K / V (8 rows per
//     work-group, extended to SeqRow tables), bias tiles first in the grid. No barrier anywhere in the launch.
// Breakdown (diagnostic): attn_prep_part(q, a, g0, g1) is fused.hpp attn_prep's kernel text unchanged, run only on its
// work-groups [g0, g1) (prod_layout: Q [0, nq), K / V [nq, nq + 2 nk), R + table [nq + 2 nk, ngroups)).
//
// Why the values are the same bits:
//  - wg_sum<128> = ((0 + s_0) + s_1) + ... + s_7 with s_k sub-group k's xor-butterfly sum (gemv.hpp sg_sum) as lane 0
//    holds it (wg_sum stores lane 0's value). An R row lives in sub-group 0 (lanes 0..15, nr = 16), so s_1..s_7 are
//    sums of +0 products = +0. The sub-group arms compute sg_sum on the same lanes, take lane 0's value
//    (group_broadcast, so even two NaN payloads in one row give production's bits), then add the 7 zeros in order.
//    Q / K / V rows (arm C): lane l holds channels l + 16 k = lane l of production's sub-group k; partial k is lane 0's
//    sg_sum of that, added from 0.0f in k order (attn_prep_sg's order, plus the lane-0 broadcast).
//  - sqrt / division / clamp / v * f / x * tau: the same operations on the same operands (build.sh: -fp-model=precise,
//    -ffp-contract=off, correctly rounded div and sqrt), so every clipped value equals production's.
//  - The table entry: acc = 0.0f, then acc = mac(acc, rel_bias[d][i], Rc_row[i]) for i = 0..15 ascending: production's
//    chain with the same operands (Rc_row[i] read from a register lane instead of local memory).
//  - Rc is written once per row (the tile / chunk group holding segment 0; in a tile sub-group 0, or with no table
//    sub-group r % 8, rc_writer), as production's ch == 0 group. Table entries at or past bias_segs(...) x 128 are never
//    written.
// tools/test_attn_prep_opt.cpp checks the plan maps below (built with -DINK_APO_HOST_ONLY) and mirrors every arm's loops on
// the host against a model of production; tools/benches/bench_attn_prep_opt.cpp checks the device code on the card.
#pragma once
#include <algorithm>
#include <cmath> // (before fused.hpp: ops.hpp uses INFINITY / std::sqrt without including it)
#include <cstddef>
#include <iterator>
#include <stdexcept>
#include <string>
#ifdef INK_APO_HOST_ONLY
#include "live_plan.hpp"
#else
#include "fused.hpp"
#endif

namespace ink::apo {

// ---- plan: SYCL-free geometry and index maps (host-tested) -------------------------------------------------------
constexpr int WG = 128;          // threads per work-group (= fz::PREP_WG = head dim)
constexpr int LN = 16;           // lanes per sub-group (= SG) = relative dim nr
constexpr int NSGW = WG / LN;    // sub-groups per work-group
constexpr int TR_MAX = 24;       // largest row tile instantiated (registers: TR + 16 + TR accumulators at most)

struct Geo { int ntok = 0, nh = 0, nkvh = 0, hd = 0, nr = 0, ext = 0, tab_live = 0; bool tab = false; };
// shapes every arm supports (production supports nr < 16 too; these arms need nr = 16, as attn_prep_sg)
inline const char *geo_err(const Geo &g) {
    if (g.hd != WG) return "head dim must be 128";
    if (g.nr != LN) return "relative dim must be 16";
    if (g.ext <= 0 || g.ext % WG) return "relative extent must be a positive multiple of 128";
    if (g.ntok < 1 || g.nh < 1 || g.nkvh < 1) return "empty step";
    if ((long long)g.ntok * g.nh > (1 << 26) || (long long)g.ntok * g.nkvh > (1 << 26)) return "step too large";
    return nullptr;
}
// the table segments of 128 distances the launch writes (production: nch); 1 with no table (Rc only)
inline int nseg(const Geo &g) { return g.tab ? bias_segs(g.ext, g.tab_live, WG) : 1; }

// fused.hpp attn_prep's own grid: Q rows, then K, then V rows, then nq x nch R work-groups (row-major, chunk fastest)
struct ProdLayout { int nq = 0, nk = 0, nch = 0, ngroups = 0; };
inline ProdLayout prod_layout(const Geo &g) {
    ProdLayout p;
    p.nq = g.ntok * g.nh; p.nk = g.ntok * g.nkvh; p.nch = nseg(g);
    p.ngroups = p.nq + 2 * p.nk + p.nq * p.nch;
    return p;
}

inline int ceil_div_pos(int n, int d) { return n <= 0 ? 0 : 1 + (n - 1) / d; }

// Arm A: D segments per R work-group
struct DcPlan { int nq = 0, nk = 0, nch = 0, D = 1, ncg = 0, nbias = 0, ngroups = 0; };
inline DcPlan dc_plan(const Geo &g, int D) {
    if (D < 1) throw std::runtime_error("attn_prep_dc: D must be >= 1");
    DcPlan p;
    p.nq = g.ntok * g.nh; p.nk = g.ntok * g.nkvh; p.nch = nseg(g); p.D = D;
    p.ncg = ceil_div_pos(p.nch, D);
    const long long nbias = (long long)p.nq * p.ncg;
    const long long ngroups = (long long)p.nq + 2LL * p.nk + nbias;
    if (nbias > 0x7fffffffLL || ngroups > 0x7fffffffLL) throw std::runtime_error("attn_prep_dc: grid overflow");
    p.nbias = (int)nbias;
    p.ngroups = (int)ngroups;
    return p;
}
struct DcWork { int row = 0, seg0 = 0, seg1 = 0; };
// R work-group gb (0 <= gb < nbias): row gb / ncg, segments [cg D, min(nch, cg D + D)), cg = gb % ncg
inline DcWork dc_work(const DcPlan &p, int gb) {
    DcWork w;
    const int cg = gb % p.ncg;
    w.row = gb / p.ncg;
    w.seg0 = cg * p.D;
    w.seg1 = w.seg0 + std::min(p.nch - w.seg0, p.D);
    return w;
}

// Arms B / C: row tiles of TR rows x S segments; sgr: Q / K / V as sub-group rows (C) instead of work-group rows (B)
struct RtPlan {
    int nq = 0, nk = 0, nch = 0, TR = 1, S = 1, nrt = 0, nsgp = 0, nbias = 0, nrow = 0, ngroups = 0;
    bool sgr = false, bias_first = false;
};
inline RtPlan rt_plan(const Geo &g, int TR, int S, bool sgr, bool bias_first) {
    if (TR < 1 || TR > TR_MAX) throw std::runtime_error("attn_prep_tiles: TR must be 1-24");
    if (S < 1) throw std::runtime_error("attn_prep_tiles: S must be >= 1");
    RtPlan p;
    p.nq = g.ntok * g.nh; p.nk = g.ntok * g.nkvh; p.nch = nseg(g); p.TR = TR; p.S = S;
    p.nrt = ceil_div_pos(p.nq, TR);
    p.nsgp = ceil_div_pos(p.nch, S);
    const long long nbias = (long long)p.nrt * p.nsgp;
    const long long qkv_rows = (long long)p.nq + 2LL * p.nk;
    const long long nrow = sgr ? (qkv_rows <= 0 ? 0 : 1 + (qkv_rows - 1) / NSGW) : qkv_rows;
    const long long ngroups = nbias + nrow;
    if (nbias > 0x7fffffffLL || nrow > 0x7fffffffLL || ngroups > 0x7fffffffLL)
        throw std::runtime_error("attn_prep_tiles: grid overflow");
    p.nbias = (int)nbias;
    p.nrow = (int)nrow;
    p.ngroups = (int)ngroups;
    p.sgr = sgr; p.bias_first = bias_first;
    return p;
}
enum SlotKind { SLOT_ROW_WG = 0, SLOT_ROW_SG = 1, SLOT_BIAS = 2 };
struct Slot { int kind = 0, idx = 0; };
// work-group wg's work: a bias tile (idx < nbias) or rows (B: production row idx; C: sub-group rows idx x 8 + s)
inline Slot rt_slot(const RtPlan &p, int wg) {
    Slot s;
    const int rk = p.sgr ? SLOT_ROW_SG : SLOT_ROW_WG;
    if (p.bias_first) {
        if (wg < p.nbias) { s.kind = SLOT_BIAS; s.idx = wg; } else { s.kind = rk; s.idx = wg - p.nbias; }
    } else {
        if (wg < p.nrow) { s.kind = rk; s.idx = wg; } else { s.kind = SLOT_BIAS; s.idx = wg - p.nrow; }
    }
    return s;
}
struct Tile { int g0 = 0, g1 = 0, seg0 = 0, seg1 = 0; bool rc = false; };
// bias tile bt: rows [rt TR, min(nq, rt TR + TR)), segments [sp S, min(nch, sp S + S)), rt = bt / nsgp, sp = bt % nsgp;
// rc: the tile holding segment 0 (its sub-group 0 writes the rows' Rc)
inline Tile rt_tile(const RtPlan &p, int bt) {
    Tile t;
    const int rt = bt / p.nsgp, sp = bt % p.nsgp;
    t.g0 = rt * p.TR; t.g1 = t.g0 + std::min(p.nq - t.g0, p.TR);
    t.seg0 = sp * p.S; t.seg1 = t.seg0 + std::min(p.nch - t.seg0, p.S);
    t.rc = sp == 0;
    return t;
}
// the distance of lane `lane` of sub-group `s` in segment `seg` (consecutive lanes: consecutive distances, so the
// table stores of a sub-group are one 64-byte line per row, as production's)
inline int tile_dist(int seg, int s, int lane) { return seg * WG + s * LN + lane; }
// which sub-group of a tile clips (no table) and writes (always) row r's Rc: with a table every sub-group clips every
// row for its own distances and sub-group 0 writes; without one (Rc only) the rows are split, row r to sub-group r % 8
inline bool rc_clips(bool tab, int r, int s) { return tab || r % NSGW == s; }
inline bool rc_writer(const Tile &t, bool tab, int r, int s) { return t.rc && (tab ? s == 0 : r % NSGW == s); }

} // namespace ink::apo

#ifndef INK_APO_HOST_ONLY
// ---- device arms ----------------------------------------------------------------------------------------------------
namespace ink::apo {
using fz::PrepArgs;
using fz::SeqRow;
using fz::conv_win;
using fz::conv_out;
using fz::conv_save;
using ops::wg_sum;

class ApoPartK;
class ApoDcK;
template <int TR, bool SGR> class ApoRtK;

inline Geo geo_of(const PrepArgs &a) {
    Geo g;
    g.ntok = a.ntok; g.nh = a.nh; g.nkvh = a.nkvh; g.hd = a.hd; g.nr = a.nr; g.ext = a.ext; g.tab_live = a.tab_live;
    g.tab = a.tab != nullptr;
    return g;
}
inline void need_geo(const PrepArgs &a, const char *who) {
    if (const char *e = geo_err(geo_of(a))) throw std::runtime_error(std::string(who) + ": " + e);
    // fz::attn_prep's host pre-offset for a Q / R suffix has no counterpart here: every Q / R row from 0 (fail closed)
    if (a.q0 != 0) throw std::runtime_error(std::string(who) + ": q0 != 0 (app 47 Q / R suffix) unsupported");
    (void)fz::prep_r_head_stride(a, who);
}
// lane 0's butterfly sum for every lane (what wg_sum stores and every thread then reads)
inline float sg_sum0(sycl::sub_group sg, float v) { return sycl::group_broadcast(sg, sg_sum(sg, v), 0); }

// fused.hpp attn_prep's Q and K / V work-group rows (one 128-thread work-group per row), its text unchanged; g in
// [0, nq + 2 nk)
inline void qkv_wg(const PrepArgs &a, sycl::nd_item<1> it, int g, int l, float *slm) {
    const int hd = a.hd, kd = a.nkvh * a.hd, nq = a.ntok * a.nh, nk = a.ntok * a.nkvh;
    if (g < nq) {
        int t = g / a.nh, hh = g % a.nh;
        float *row = a.Q + (size_t)g * hd;
        float v = row[l] * a.q_clip[(size_t)hh * hd + l];
        float norm = sycl::sqrt(wg_sum<WG>(it, v * v, slm)) * 1.0f + 1e-6f;
        float f = sycl::clamp(a.qk_clip / norm, 0.0f, 1.0f);
        float x = v * f;
        if (a.full) x = x * (a.mr ? *a.mr[t].tau : a.tau[t]);
        row[l] = x;
        return;
    }
    g -= nq;
    const bool isv = g >= nk;
    if (isv) g -= nk;
    int t = g / a.nkvh, hh = g % a.nkvh, c = hh * hd + l;
    const float *xr = isv ? a.Vr : a.Kr;
    const float *dyn = a.full ? (isv ? a.dynV : a.dynK) : nullptr;
    const int off = isv ? kd : 0;
    float win[4];
    const SeqRow *sr = a.mr ? a.mr + t : nullptr;
    if (sr) conv_win(xr + (size_t)t * kd, kd, sr->st_in, off, c, 0, win);
    else conv_win(xr, kd, a.st_in, off, c, t, win);
    float v = conv_out(win, isv ? a.v_conv : a.k_conv, c, dyn ? dyn + (size_t)t * a.nkvh * 4 + hh * 4 : nullptr, a.kv_scale);
    float tot = wg_sum<WG>(it, v * v, slm);
    float x;
    if (!isv) {
        float norm = sycl::sqrt(tot) * 1.0f + 1e-6f;
        float f = sycl::clamp(a.qk_clip / norm, 0.0f, 1.0f);
        x = v * f;
    } else {
        float scale = 1.0f / sycl::sqrt(tot / hd + a.eps);
        x = v * scale;
    }
    prep_kv_store(isv ? a.Vx : a.Kx, (size_t)t * kd + c, x);
    const int slot = (sr ? sr->pos : a.pos0 + t) & a.km;
    sycl::half *Kc = sr ? sr->Kc : a.Kc, *Vc = sr ? sr->Vc : a.Vc;
    if (isv && a.vld > 0) Vc[(size_t)c * a.vld + slot] = sycl::half(x);
    else (isv ? Vc : Kc)[(size_t)slot * kd + c] = sycl::half(x);
    if (sr) conv_save(sr->st_out, off, c, win);
    else if (t == a.ntok - 1) conv_save(a.st_out, off, c, win);
    else if (a.st_tok) conv_save(a.st_tok + (size_t)t * a.sst, off, c, win);
}

// attn_prep_sg's Q and K / V sub-group rows (lane l: channels l + 16 k), with SeqRow tables as attn_prep and each
// partial sum lane 0's; g in [0, nq + 2 nk)
inline void qkv_sg(const PrepArgs &a, sycl::sub_group sg, int g, int l) {
    constexpr int NK = WG / LN;
    const int hd = a.hd, kd = a.nkvh * a.hd, nq = a.ntok * a.nh, nk = a.ntok * a.nkvh;
    if (g < nq) {
        int t = g / a.nh, hh = g % a.nh;
        float *row = a.Q + (size_t)g * hd;
        float v[NK], tot = 0.0f;
#pragma unroll
        for (int k = 0; k < NK; ++k) v[k] = row[l + LN * k] * a.q_clip[(size_t)hh * hd + l + LN * k];
#pragma unroll
        for (int k = 0; k < NK; ++k) tot += sg_sum0(sg, v[k] * v[k]);
        float norm = sycl::sqrt(tot) * 1.0f + 1e-6f;
        float f = sycl::clamp(a.qk_clip / norm, 0.0f, 1.0f);
        const float tau = a.full ? (a.mr ? *a.mr[t].tau : a.tau[t]) : 0.0f;
#pragma unroll
        for (int k = 0; k < NK; ++k) {
            float x = v[k] * f;
            if (a.full) x = x * tau;
            row[l + LN * k] = x;
        }
        return;
    }
    g -= nq;
    const bool isv = g >= nk;
    if (isv) g -= nk;
    int t = g / a.nkvh, hh = g % a.nkvh;
    const float *xr = isv ? a.Vr : a.Kr;
    const float *dyn = a.full ? (isv ? a.dynV : a.dynK) : nullptr;
    const int off = isv ? kd : 0;
    const SeqRow *sr = a.mr ? a.mr + t : nullptr;
    float win[NK][4], v[NK], tot = 0.0f;
#pragma unroll
    for (int k = 0; k < NK; ++k) {
        const int c = hh * hd + l + LN * k;
        if (sr) conv_win(xr + (size_t)t * kd, kd, sr->st_in, off, c, 0, win[k]);
        else conv_win(xr, kd, a.st_in, off, c, t, win[k]);
        v[k] = conv_out(win[k], isv ? a.v_conv : a.k_conv, c, dyn ? dyn + (size_t)t * a.nkvh * 4 + hh * 4 : nullptr, a.kv_scale);
    }
#pragma unroll
    for (int k = 0; k < NK; ++k) tot += sg_sum0(sg, v[k] * v[k]);
    float f;
    if (!isv) {
        float norm = sycl::sqrt(tot) * 1.0f + 1e-6f;
        f = sycl::clamp(a.qk_clip / norm, 0.0f, 1.0f);
    } else f = 1.0f / sycl::sqrt(tot / hd + a.eps);
    const int slot = (sr ? sr->pos : a.pos0 + t) & a.km;
    sycl::half *Kc = sr ? sr->Kc : a.Kc, *Vc = sr ? sr->Vc : a.Vc;
#pragma unroll
    for (int k = 0; k < NK; ++k) {
        const int c = hh * hd + l + LN * k;
        const float x = v[k] * f;
        prep_kv_store(isv ? a.Vx : a.Kx, (size_t)t * kd + c, x);
        if (isv && a.vld > 0) Vc[(size_t)c * a.vld + slot] = sycl::half(x);
        else (isv ? Vc : Kc)[(size_t)slot * kd + c] = sycl::half(x);
        if (sr) conv_save(sr->st_out, off, c, win[k]);
        else if (t == a.ntok - 1) conv_save(a.st_out, off, c, win[k]);
        else if (a.st_tok) conv_save(a.st_tok + (size_t)t * a.sst, off, c, win[k]);
    }
}

// one bias tile (arms B / C), run by every sub-group s of its work-group: clip the tile's rows (lane i = value i), then
// per segment one load of this lane's distance's 16 rel_bias values, used for every row of the tile
template <int TR>
inline void bias_tile(const PrepArgs &a, const Tile w, sycl::sub_group sg, int s, int ln) {
    const bool tab = a.tab != nullptr;
    // the first segment's 16 rel_bias values (this lane's distance) before the clips: they do not depend on them, so
    // their load latency overlaps the R rows' loads and butterflies
    float bv[LN];
    if (tab) {
        const float *b = a.rel_bias + (size_t)tile_dist(w.seg0, s, ln) * LN;
#pragma unroll
        for (int i = 0; i < LN; ++i) bv[i] = b[i];
    }
    float rv[TR];
#pragma unroll
    for (int r = 0; r < TR; ++r) {
        rv[r] = 0.0f;
        const int g = w.g0 + r;
        if (g >= w.g1 || !rc_clips(tab, r, s)) continue; // (the same for the whole sub-group)
        const int t = g / a.nh, hh = g % a.nh;
        const int r_stride = a.r_head_stride > 0 ? a.r_head_stride : a.nh;
        const float v = a.R[((size_t)t * (size_t)r_stride + (size_t)(a.r_head_off + hh)) * LN + ln] * a.rel_clip[(size_t)hh * LN + ln];
        float tot = 0.0f;
        tot += sg_sum0(sg, v * v);
#pragma unroll
        for (int k = 1; k < NSGW; ++k) tot += 0.0f; // wg_sum's sub-groups 1..7 (lanes past nr: +0)
        const float norm = sycl::sqrt(tot) * 1.0f + 1e-6f;
        const float f = sycl::clamp(a.rel_clip_thr / norm, 0.0f, 1.0f);
        float x = v * f;
        if (a.full) x = x * (a.mr ? *a.mr[t].tau : a.tau[t]);
        if (rc_writer(w, tab, r, s)) a.Rc[(size_t)g * LN + ln] = x;
        rv[r] = x;
    }
    if (!tab) return; // (the same for the whole launch)
    for (int seg = w.seg0; seg < w.seg1; ++seg) {
        const int dd = tile_dist(seg, s, ln);
        if (seg != w.seg0) {
            const float *b = a.rel_bias + (size_t)dd * LN;
#pragma unroll
            for (int i = 0; i < LN; ++i) bv[i] = b[i];
        }
#pragma unroll
        for (int r = 0; r < TR; ++r) {
            if (w.g0 + r >= w.g1) break;
            float acc = 0.0f;
#pragma unroll
            for (int i = 0; i < LN; ++i) acc = mac(acc, bv[i], sycl::group_broadcast(sg, rv[r], i));
            a.tab[(size_t)(w.g0 + r) * a.ext + dd] = acc;
        }
    }
}

#ifdef INK_APO_BENCH
// ---- breakdown: fused.hpp attn_prep's kernel, only its work-groups [g0, g1) ----
inline sycl::event attn_prep_part(sycl::queue &q, const PrepArgs a, int g0, int g1) {
    if (a.hd != fz::PREP_WG || a.nr > SG || a.ext % fz::PREP_WG) throw std::runtime_error("attn_prep_part: unsupported shape");
    const int nq = a.ntok * a.nh, nk = a.ntok * a.nkvh, nch = a.tab ? bias_segs(a.ext, a.tab_live, fz::PREP_WG) : 1,
              ngroups = nq + 2 * nk + nq * nch;
    if (g0 < 0 || g1 > ngroups || g0 >= g1) throw std::runtime_error("attn_prep_part: empty or out-of-range work-groups");
    return q.submit([&](sycl::handler &h) {
        sycl::local_accessor<float, 1> slm(fz::PREP_WG / SG, h), rs(SG, h);
        h.parallel_for<ApoPartK>(sycl::nd_range<1>(sycl::range<1>((size_t)(g1 - g0) * fz::PREP_WG), sycl::range<1>(fz::PREP_WG)),
                                 [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            int g = g0 + (int)it.get_group(0), l = (int)it.get_local_id(0);
            if (g < nq + 2 * nk) { qkv_wg(a, it, g, l, &slm[0]); return; }
            g -= 2 * nk + nq;
            { // R: fused.hpp's text
                const int ch = g % nch;
                g /= nch;
                int t = g / a.nh, hh = g % a.nh;
                const float *row = a.R + (size_t)g * a.nr;
                float v = l < a.nr ? row[l] * a.rel_clip[(size_t)hh * a.nr + l] : 0.0f;
                float norm = sycl::sqrt(wg_sum<fz::PREP_WG>(it, v * v, &slm[0])) * 1.0f + 1e-6f;
                float f = sycl::clamp(a.rel_clip_thr / norm, 0.0f, 1.0f);
                if (l < a.nr) {
                    float x = v * f;
                    if (a.full) x = x * (a.mr ? *a.mr[t].tau : a.tau[t]);
                    if (ch == 0) a.Rc[(size_t)g * a.nr + l] = x;
                    rs[l] = x;
                }
                if (!a.tab) return;
                sycl::group_barrier(it.get_group());
                const int dd = ch * fz::PREP_WG + l;
                const float *b = a.rel_bias + (size_t)dd * a.nr;
                float s = 0.0f;
                for (int i = 0; i < a.nr; ++i) s = mac(s, b[i], rs[i]);
                a.tab[(size_t)g * a.ext + dd] = s;
            }
        });
    });
}
#endif // INK_APO_BENCH

// ---- arm A (production: INK_PREP_DC, D = 8) ----
inline sycl::event attn_prep_dc(sycl::queue &q, const PrepArgs a, int D) {
    need_geo(a, "attn_prep_dc");
    const int r_stride = fz::prep_r_head_stride(a, "attn_prep_dc");
    const DcPlan p = dc_plan(geo_of(a), D);
    return q.submit([&](sycl::handler &h) {
        sycl::local_accessor<float, 1> slm(NSGW, h), rs(LN, h);
        h.parallel_for<ApoDcK>(sycl::nd_range<1>(sycl::range<1>((size_t)p.ngroups * WG), sycl::range<1>(WG)),
                               [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            const int g = (int)it.get_group(0), l = (int)it.get_local_id(0);
            if (g < p.nq + 2 * p.nk) { qkv_wg(a, it, g, l, &slm[0]); return; }
            const DcWork w = dc_work(p, g - p.nq - 2 * p.nk);
            const int t = w.row / a.nh, hh = w.row % a.nh;
            const float *row = a.R + ((size_t)t * (size_t)r_stride + (size_t)(a.r_head_off + hh)) * LN;
            float v = l < LN ? row[l] * a.rel_clip[(size_t)hh * LN + l] : 0.0f;
            float norm = sycl::sqrt(wg_sum<WG>(it, v * v, &slm[0])) * 1.0f + 1e-6f;
            float f = sycl::clamp(a.rel_clip_thr / norm, 0.0f, 1.0f);
            if (l < LN) {
                float x = v * f;
                if (a.full) x = x * (a.mr ? *a.mr[t].tau : a.tau[t]);
                if (w.seg0 == 0) a.Rc[(size_t)w.row * LN + l] = x;
                rs[l] = x;
            }
            if (!a.tab) return;
            sycl::group_barrier(it.get_group());
            float r[LN];
#pragma unroll
            for (int i = 0; i < LN; ++i) r[i] = rs[i];
#pragma unroll 2
            for (int seg = w.seg0; seg < w.seg1; ++seg) {
                const int dd = seg * WG + l;
                const float *b = a.rel_bias + (size_t)dd * LN;
                float s = 0.0f;
#pragma unroll
                for (int i = 0; i < LN; ++i) s = mac(s, b[i], r[i]);
                a.tab[(size_t)w.row * a.ext + dd] = s;
            }
        });
    });
}

// ---- arms B (SGR false) / C (SGR true) ----
template <int TR, bool SGR>
inline sycl::event attn_prep_tiles(sycl::queue &q, const PrepArgs a, int S, bool bias_first = SGR) {
    static_assert(TR >= 1 && TR <= TR_MAX, "attn_prep_tiles: row tile");
    need_geo(a, "attn_prep_tiles");
    const RtPlan p = rt_plan(geo_of(a), TR, S, SGR, bias_first);
    const sycl::nd_range<1> nr(sycl::range<1>((size_t)p.ngroups * WG), sycl::range<1>(WG));
    if constexpr (SGR) {
        return q.parallel_for<ApoRtK<TR, SGR>>(nr, [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            auto sg = it.get_sub_group();
            const int s = (int)sg.get_group_linear_id(), ln = (int)sg.get_local_linear_id();
            const Slot sl = rt_slot(p, (int)it.get_group(0));
            if (sl.kind == SLOT_BIAS) { bias_tile<TR>(a, rt_tile(p, sl.idx), sg, s, ln); return; }
            const int row = sl.idx * NSGW + s;
            if (row < p.nq + 2 * p.nk) qkv_sg(a, sg, row, ln);
        });
    } else {
        return q.submit([&](sycl::handler &h) {
            sycl::local_accessor<float, 1> slm(NSGW, h);
            h.parallel_for<ApoRtK<TR, SGR>>(nr, [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
                auto sg = it.get_sub_group();
                const int s = (int)sg.get_group_linear_id(), ln = (int)sg.get_local_linear_id();
                const Slot sl = rt_slot(p, (int)it.get_group(0));
                if (sl.kind == SLOT_BIAS) { bias_tile<TR>(a, rt_tile(p, sl.idx), sg, s, ln); return; }
                qkv_wg(a, it, sl.idx, (int)it.get_local_id(0), &slm[0]);
            });
        });
    }
}
#ifdef INK_APO_BENCH
// the instantiated row tiles, chosen at run time (bench / ISA probe / a future engine dispatch)
constexpr int TR_LIST[] = {2, 4, 8, 16, 24};
inline bool tr_ok(int TR) { return std::find(std::begin(TR_LIST), std::end(TR_LIST), TR) != std::end(TR_LIST); }
template <bool SGR>
inline sycl::event attn_prep_tiles_rt(sycl::queue &q, const PrepArgs &a, int TR, int S, bool bias_first) {
    switch (TR) {
    case 2: return attn_prep_tiles<2, SGR>(q, a, S, bias_first);
    case 4: return attn_prep_tiles<4, SGR>(q, a, S, bias_first);
    case 8: return attn_prep_tiles<8, SGR>(q, a, S, bias_first);
    case 16: return attn_prep_tiles<16, SGR>(q, a, S, bias_first);
    case 24: return attn_prep_tiles<24, SGR>(q, a, S, bias_first);
    default: throw std::runtime_error("attn_prep_tiles: TR must be one of 2, 4, 8, 16, 24");
    }
}

#endif // INK_APO_BENCH
} // namespace ink::apo
#endif // INK_APO_HOST_ONLY
