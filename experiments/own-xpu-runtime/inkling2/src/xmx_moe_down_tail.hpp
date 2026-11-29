#include <limits>
#pragma once
// xmx_moe_down_tail.hpp: the one-token NVFP4 expert down product and the FFN tail (expert combine, post-FFN convolution,
// residual add, convolution-state stores) in ONE launch, fused inside each work-group (Codex R13 rank 2, Tier-1 +2.3 us
// per application). engine.hpp (one1, INK_DOWN_TAIL=1) calls down_tail<1, 0> only: production instantiates exactly
// DownTail<1, 0, true>. The REMAP launcher (down_remap) and the SPW 2 / ORD 1 layouts are study arms, compiled only with
// -DINK_DT_BENCH (the bench_down_tail / isa_down_tail harnesses); tools/test_down_tail.cpp checks the host-safe part.
//
// Production (engine.hpp, one-token NVFP4 path; 44 of the 48 applications of a plain decode step):
//   moe_down  xm::full_prod<1, 1, 4, 2, 128, 8, 1>: grid (8 tiles = the 8 routed slots, x1: tile k = slot k, expert
//             eids[k], input row k of Hp) x (72 groups of SRF = 2 sub-groups) = 1,152 sub-groups in 576 work-groups;
//             sub-group (slot k, block b) runs XFull::body<1> over all 72 steps (5 ordered segments 16+16+16+16+8, PF 4
//             passes, L1 prefetch 8 steps ahead), stores its 16 sums at st[16 sgi], then y -> yk[k][16 b + ln]
//   ffn_tail  fz::ffn_tail (ntok 1, mr null, no YSeg): channel c: m = fz::combine(yk, escale, eids, wts, 8, E, 0, c)
//             (expert-scale multiply if escale, then the routing-weight multiply, initialised from slot 0, slots 1..7
//             added in ascending order); win = {st_in[c][0], st_in[c][1], st_in[c][2], m}; o = fz::conv_out(win, cw, c,
//             null, scale); ffn_out[c] = o; out[c] = fi[c] + o; st_out[c][0..2] = win[1..3] (fz::conv_save)
//
// Study kernels dt::DownTail<SPW, ORD, FUSE>: a work-group owns SPW strips of 16 output channels and all 8 slots of each
// (SPW 1: 144 work-groups x 8 sub-groups = the same 1,152 sub-groups). Sub-group sgi = 8 j + k computes slot k of strip j
// (block b = strip index) with xm::XFull<1, 1, 4, 2, 128, 8, 1>::body<1> UNCHANGED: the production object is built
// inside the kernel around this kernel's local array, and its own epilogue store (st + sgi * MMAX * 16, MMAX 1) puts the
// slot's 16 sums at st[16 (8 j + k)], which is exactly the float [SPW][8][16] local array (512 B per strip).
//   FUSE 0  REMAP: the sub-group barrier (as XFull MODE 1), then y[k][16 b + ln] -> yk: the same words as moe_down, so
//           the production ffn_tail follows unchanged. Isolates what the remap alone does to the down product.
//   FUSE 1  FUSED: ONE work-group barrier, then sub-group 8 j (its 16 lanes = strip j's 16 channels) runs the
//           production tail ops: fz::combine on the local array (n = 16: slot k's value at st[(8 j + k) 16 + ln]), the
//           window, fz::conv_out, the two stores and fz::conv_save. The window's three state words and fi are read
//           before the barrier (read-only inputs of this launch; the same addresses as ffn_tail). No yk write, no
//           ffn_tail launch, no global atomics, no counters, no fences beyond the work-group (DO-NOT-REPEAT line 42:
//           the counter-based fusion's release fence in each of 4,608 work-groups turned 31 us into 57 us).
//   ORD     the work-group -> strip order: 0 strips in address order (work-group g owns strips SPW g ..), 1 strided:
//           g -> (g % 4) (nwg / 4) + g / 4 (consecutive work-groups 36 / 18 strips apart). Scheduling only.
// Exactness: every down value is XFull::body<1>'s (same object, same weight block w = W + eids[k] estride + b steps
// 144, same input row k, same part stride), every tail value fz::combine / conv_out / conv_save's on the same bits in
// the same order (fz::combine's nu 8 path: escale and weight multiplies per slot, acc = slot 0, then + slots 1..7), so
// FUSED = moe_down + ffn_tail bit for bit, in an FMA build and in an -DINK_NO_FMA build (conv_out's mac()).
// Contract (checked by remap_ok / fused_ok before any submission): one token, 8 slots, tile k = slot k (the engine's
// x1), E % (16 SPW) == 0, the down steps rule of xm::full_prod, no overlap between any two written ranges (ffn_out[E],
// out[E], st_out[(off .. off + E) 3]) or between a written range and the tail's read ranges (st_in's FFN states, fi[E],
// cw[4 E], w[8], ids[8]); escale optional (null: no expert scale, as ffn_tail).
//
// The host-safe part below (no SYCL) holds the plan (index maps, launch-shape checks) and a host oracle of the tail;
// tools/test_down_tail.cpp includes this header with -DINK_DOWN_TAIL_HOST_ONLY and checks exactly these functions.
#include <cmath>
#include <climits>
#include <cstddef>
#include <cstdint>

namespace ink::dt {
constexpr int NU = 8;        // routed slots of the one token (h.n_used)
constexpr int STRIP = 16;    // output channels per strip: one sub-group's B tile of 16 rows (XFull MODE 1 block)
constexpr int SEG = 16;      // steps per down segment (xm::SEG)
constexpr int TB = 144, TP = 4; // tile layout: 144 bytes per (16 rows, step), passes of 4 steps (xm::TB, xm::TP)
constexpr int PF = 4;        // the engine's down pass length (full_prod<1, 1, PF = 4, ...>)
constexpr int GRF = 128;     // register mode of the engine's one-token kernels
constexpr int ORD_R = 4;     // ORD 1 stride ways
constexpr int ORIG_SRF = 2;  // production down: sub-groups (blocks) per work-group
constexpr int NEXP_MAX = 128; // expert-scale entries fused_ok's alias check covers (the model's 128 experts)

constexpr int sg_per_wg(int SPW) { return SPW * NU; }
constexpr int wg_items(int SPW) { return SPW * NU * 16; }
constexpr int slm_floats(int SPW) { return SPW * NU * STRIP; } // 128 floats = 512 B per strip
constexpr int slm_bytes(int SPW) { return 4 * slm_floats(SPW); }
constexpr int strips(int E) { return E / STRIP; }
constexpr int groups(int E, int SPW) { return E / (STRIP * SPW); }
constexpr bool ord_ok(int nwg, int ORD) { return ORD == 0 || (ORD == 1 && nwg > 0 && nwg % ORD_R == 0); }
// position of work-group g in strip order (ORD 1: a permutation of 0 .. nwg - 1 when nwg % 4 == 0)
constexpr int wg_pos(int g, int nwg, int ORD) { return ORD == 0 ? g : (g % ORD_R) * (nwg / ORD_R) + g / ORD_R; }
constexpr int strip_in_wg(int sgi) { return sgi / NU; }
constexpr int slot_of(int sgi) { return sgi % NU; }
constexpr int strip_of(int g, int sgi, int nwg, int SPW, int ORD) { return wg_pos(g, nwg, ORD) * SPW + strip_in_wg(sgi); }
// XFull::body<1>'s epilogue store of sub-group sgi (st + sgi * MMAX * 16 with MMAX 1) and the tail's read of slot k,
// lane ln of strip j (fz::combine with y = st + j * 8 * 16, n = 16, t = 0, c = ln: y[k * 16 + ln])
constexpr int slm_store(int sgi) { return sgi * STRIP; }
constexpr int slm_tail_base(int j) { return j * NU * STRIP; }
constexpr int slm_read(int j, int k, int ln) { return slm_tail_base(j) + k * STRIP + ln; }
constexpr bool is_tail_sg(int sgi) { return slot_of(sgi) == 0; }
// production moe_down (XFull MODE 1, SRF 2): work-group (t, gi), sub-group sgi -> slot t, block gi * 2 + sgi
constexpr int orig_block(int gi, int sgi) { return gi * ORIG_SRF + sgi; }
constexpr int orig_groups(int E) { return E / 16 / ORIG_SRF; }
// weight bytes of (expert e, block b) in the tile layout, as XFull: e * estride + b * steps * 144
constexpr size_t wblock_off(int e, size_t estride, int b, int steps) { return (size_t)e * estride + (size_t)b * (size_t)steps * TB; }
// yk word of (slot k, channel c) with row stride ldy (XFull MODE 1: Y[slots[s0] * ldy + blk * 16 + ln], slots[k] = k)
constexpr size_t yk_index(int k, int ldy, int c) { return (size_t)k * (size_t)ldy + (size_t)c; }
// the FFN's convolution state of channel c, word i (ffn_tail / conv_win / conv_save: st[(off + c) * 3 + i])
constexpr size_t st_index(int off, int c, int i) { return (size_t)(off + c) * 3 + (size_t)i; }
// xm::full_prod's step rules for the down product at PF 4 (and xm::repack_tiles' whole passes)
constexpr bool steps_ok(int cols) {
    return cols > 0 && cols % 16 == 0 && (cols / 16) % TP == 0 && (cols / 16) % PF == 0 && SEG % PF == 0 && ((cols / 16) % SEG) % PF == 0;
}
constexpr int segments(int cols) { return (cols / 16 + SEG - 1) / SEG; }

inline bool mul_ok(size_t a, size_t b, size_t &out) {
    if (a && b > std::numeric_limits<size_t>::max() / a) return false;
    out = a * b;
    return true;
}
inline bool range_ok(const void *p, size_t n) {
    if (!p) return false;
    const uintptr_t x = reinterpret_cast<uintptr_t>(p);
    return n <= std::numeric_limits<uintptr_t>::max() - x;
}
// byte ranges [a, a + na) and [b, b + nb) share a byte (empty ranges never do; address overflow fails closed)
inline bool overlap(const void *a, size_t na, const void *b, size_t nb) {
    if (!a || !b || !na || !nb) return false;
    const uintptr_t x = reinterpret_cast<uintptr_t>(a), y = reinterpret_cast<uintptr_t>(b);
    if (na > std::numeric_limits<uintptr_t>::max() - x || nb > std::numeric_limits<uintptr_t>::max() - y) return true;
    return x < y + nb && y < x + na;
}

// the down product's operands: W the down experts in the tile layout (n_expert experts, estride bytes each), cols = nff inputs,
// E outputs; ids the token's 8 experts (slot k -> ids[k] = x1.tile_exp[k]); Hp the 8 input rows in 3 bf16 parts
// (row k at Hp + k nff, part stride hpp)
struct DownJob {
    const uint8_t *W = nullptr; size_t estride = 0; int nff = 0, E = 0;
    const int32_t *ids = nullptr; const uint16_t *Hp = nullptr; size_t hpp = 0;
    int n_expert = 0;
};
// ffn_tail's operands (ntok 1): escale may be null (no expert scale); st_in / st_out the call's two state copies
struct TailJob {
    const float *escale = nullptr, *w = nullptr, *st_in = nullptr; float *st_out = nullptr; int off = 0;
    const float *cw = nullptr; float scale = 0.0f; float *ffn_out = nullptr; const float *fi = nullptr; float *out = nullptr;
};
inline bool down_ok(int SPW, int ORD, const DownJob &d) {
    if ((SPW != 1 && SPW != 2) || (ORD != 0 && ORD != 1) || !d.W || !d.ids || !d.Hp) return false;
    if (!steps_ok(d.nff) || d.E <= 0 || d.E % (STRIP * SPW) || !ord_ok(groups(d.E, SPW), ORD)) return false;
    if (d.n_expert < 1 || d.n_expert > NEXP_MAX) return false;
    const size_t steps = (size_t)d.nff / 16;
    size_t min_estride = 0, w_bytes = 0, hp_bytes = 0;
    if (!mul_ok((size_t)(d.E / 16), steps, min_estride) || !mul_ok(min_estride, TB, min_estride)) return false;
    if (d.hpp < (size_t)NU * (size_t)d.nff || d.estride < min_estride) return false;
    if (!mul_ok((size_t)d.n_expert, d.estride, w_bytes) || !mul_ok(d.hpp, 6, hp_bytes)) return false;
    if (!range_ok(d.W, w_bytes) || !range_ok(d.Hp, hp_bytes) || !range_ok(d.ids, 4 * (size_t)NU)) return false;
    return (size_t)groups(d.E, SPW) * (size_t)wg_items(SPW) <= (size_t)INT_MAX;
}
inline bool remap_ok(int SPW, int ORD, const DownJob &d, const float *Y, int ldy) { return down_ok(SPW, ORD, d) && Y && ldy >= d.E; }
inline bool fused_ok(int SPW, int ORD, const DownJob &d, const TailJob &t) {
    if (!down_ok(SPW, ORD, d) || !t.w || !t.st_in || !t.st_out || !t.cw || !t.ffn_out || !t.fi || !t.out) return false;
    if (t.off < 0 || t.off > INT_MAX - d.E) return false;
    const size_t E = (size_t)d.E, fb = 4 * E, sb = 12 * E, cb = 16 * E, nub = 4 * (size_t)NU;
    size_t so_bytes = 0, w_bytes = 0, hp_bytes = 0;
    if (!mul_ok((size_t)t.off, 12, so_bytes) || so_bytes > std::numeric_limits<size_t>::max() - sb) return false;
    const size_t st_end = so_bytes + sb;
    if (!mul_ok((size_t)d.n_expert, d.estride, w_bytes) || !mul_ok(d.hpp, 6, hp_bytes)) return false;
    const size_t es_bytes = 4 * (size_t)d.n_expert;
    if (!range_ok(t.st_in, st_end) || !range_ok(t.st_out, st_end)) return false;
    if (!range_ok(t.ffn_out, fb) || !range_ok(t.out, fb) || !range_ok(t.fi, fb) || !range_ok(t.cw, cb) || !range_ok(t.w, nub)) return false;
    if (t.escale && !range_ok(t.escale, es_bytes)) return false;
    const size_t so = 3 * (size_t)t.off;
    const void *wr[3] = {t.ffn_out, t.out, t.st_out + so};
    const size_t wn[3] = {fb, fb, sb};
    const void *rd[6] = {t.st_in + so, t.fi, t.cw, t.w, d.ids, d.Hp};
    const size_t rn[6] = {sb, fb, cb, nub, nub, hp_bytes};
    for (int i = 0; i < 3; ++i) {
        for (int j = i + 1; j < 3; ++j)
            if (overlap(wr[i], wn[i], wr[j], wn[j])) return false;
        for (int j = 0; j < 6; ++j)
            if (overlap(wr[i], wn[i], rd[j], rn[j])) return false;
        if (t.escale && overlap(wr[i], wn[i], t.escale, es_bytes)) return false;
        if (d.W && overlap(wr[i], wn[i], d.W, w_bytes)) return false;
    }
    return true;
}

// ---- host oracle of one channel (fz::combine's nu 8 path at t 0, then ffn_tail's ntok-1 window / conv_out / stores) ----
struct MacFma { float operator()(float acc, float a, float b) const { return std::fma(a, b, acc); } };     // mac(), FMA build
struct MacSep { float operator()(float acc, float a, float b) const { const float p = a * b; return acc + p; } }; // -DINK_NO_FMA
#ifdef INK_NO_FMA
using MacBuild = MacSep;
#else
using MacBuild = MacFma;
#endif
struct TailOut { float ffn, out, h[3]; };
// y[k]: slot k's down value; es: escale[ids[k]] per slot (null: no expert scale); w[k]: routing weights
inline float ref_combine(const float *y, const float *es, const float *w) {
    float acc = 0.0f;
    for (int k = 0; k < NU; ++k) {
        float v = y[k];
        if (es) v = v * es[k];
        v = v * w[k];
        acc = k == 0 ? v : acc + v;
    }
    return acc;
}
// st3: the channel's 3 state words of st_in; cw4: its 4 taps (cw + 4 c); fi: the residual input
template <class MAC> inline TailOut ref_channel(const float *y, const float *es, const float *w, const float *st3, const float *cw4,
                                                 float scale, float fi, MAC mac) {
    const float win[4] = {st3[0], st3[1], st3[2], ref_combine(y, es, w)};
    float s = 0.0f;
    for (int i = 0; i < 4; ++i) s = mac(s, win[i], cw4[i]);
    const float o = (win[3] + s) * scale;
    return TailOut{o, fi + o, {win[1], win[2], win[3]}};
}
} // namespace ink::dt

#ifndef INK_DOWN_TAIL_HOST_ONLY
#include "xmx_moe.hpp"
#include "fused.hpp"
#include <stdexcept>

namespace ink::dt {
// the engine's one-token down product (engine.hpp one1: xm::full_prod<1, 1, 4, 2, 128, 8, 1>)
using XF = xm::XFull<1, 1, PF, ORIG_SRF, GRF, 8, 1>;
static_assert(SEG == xm::SEG && TB == xm::TB && TP == xm::TP, "dt: constants differ from xmx_moe.hpp");
static_assert(STRIP == SG, "dt: a strip is one sub-group's 16 lanes");

template <int SPW, int ORD, bool FUSE> struct DownTail {
    static_assert(SPW == 1 || SPW == 2, "dt::DownTail: 1 or 2 strips per work-group");
    static_assert(ORD == 0 || ORD == 1, "dt::DownTail: strip order 0 or 1");
    const uint8_t *W; size_t estride; int nff;
    const int32_t *ids; const uint16_t *Hp; size_t hpp;
    float *Y; int ldy; // FUSE 0
    TailJob t;         // FUSE 1
    sycl::local_accessor<float, 1> st; // [SPW][8][16] floats: XFull::body<1>'s epilogue stores
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<GRF>};
    }
    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int sgi = (int)sg.get_group_linear_id(), ln = (int)sg.get_local_linear_id();
        const int nwg = (int)it.get_group_range(0), g = (int)it.get_group(0);
        const int b = strip_of(g, sgi, nwg, SPW, ORD), k = slot_of(sgi), steps = nff / 16;
        // the production down body around this kernel's local array (MODE 1: P = Hp, part stride hpp, row k)
        const XF x{.W = W, .estride = estride, .cols = nff, .nff = nff, .g = MoeGroups{}, .P = Hp, .pp = hpp, .one = false,
                   .op = xm::ActOp{nullptr, 0.0f, 0.0f}, .Hp = nullptr, .hpp = 0, .Y = nullptr, .ldy = 0, .st = st};
        const uint8_t *w = W + wblock_off(ids[k], estride, b, steps);
        x.template body<1>(sg, sgi, ln, w, (size_t)k);
        const float *sp = &st[0];
        if constexpr (!FUSE) {
            sycl::group_barrier(sg); // as XFull MODE 1: the sub-group's own epilogue stores, then lane ln's word
            Y[yk_index(k, ldy, b * 16 + ln)] = sp[slm_store(sgi) + ln];
        } else {
            const int c = b * 16 + ln;
            float win[4] = {0.0f, 0.0f, 0.0f, 0.0f}, fi = 0.0f;
            if (k == 0) { // the tail sub-group's window and residual operands (ffn_tail's addresses), before the wait
#pragma unroll
                for (int i = 0; i < 3; ++i) win[i] = t.st_in[st_index(t.off, c, i)];
                fi = t.fi[c];
            }
            it.barrier(sycl::access::fence_space::local_space); // Audit #53: SLM-only work-group barrier (no global fence)
            if (k != 0) return;
            win[3] = fz::combine(sp + slm_tail_base(strip_in_wg(sgi)), t.escale, ids, t.w, NU, STRIP, 0, ln);
            const float o = fz::conv_out(win, t.cw, c, nullptr, t.scale);
            t.ffn_out[c] = o;
            t.out[c] = fi + o;
            fz::conv_save(t.st_out, t.off, c, win);
        }
    }
};

#ifdef INK_DT_BENCH
// REMAP (study arm): the down product into yk (ldy >= E), the production ffn_tail to follow
template <int SPW, int ORD> inline sycl::event down_remap(sycl::queue &q, const DownJob &d, float *Y, int ldy) {
    if (!remap_ok(SPW, ORD, d, Y, ldy)) throw std::runtime_error("dt::down_remap: shapes, pointers or strides");
    const size_t nwg = (size_t)groups(d.E, SPW), wi = (size_t)wg_items(SPW);
    return q.submit([&](sycl::handler &h) {
        sycl::local_accessor<float, 1> st((size_t)slm_floats(SPW), h);
        h.parallel_for(sycl::nd_range<1>(nwg * wi, wi),
                       DownTail<SPW, ORD, false>{d.W, d.estride, d.nff, d.ids, d.Hp, d.hpp, Y, ldy, TailJob{}, st});
    });
}
#endif // INK_DT_BENCH
// FUSED: the down product and the whole ffn_tail of the one token (replaces moe_down + ffn_tail)
template <int SPW, int ORD> inline sycl::event down_tail(sycl::queue &q, const DownJob &d, const TailJob &t) {
#ifndef INK_DT_BENCH
    static_assert(SPW == 1 && ORD == 0, "dt::down_tail: production instantiates DownTail<1, 0, true> only (-DINK_DT_BENCH: study layouts)");
#endif
    if (!fused_ok(SPW, ORD, d, t)) throw std::runtime_error("dt::down_tail: shapes, pointers, strides or overlapping ranges");
    const size_t nwg = (size_t)groups(d.E, SPW), wi = (size_t)wg_items(SPW);
    return q.submit([&](sycl::handler &h) {
        sycl::local_accessor<float, 1> st((size_t)slm_floats(SPW), h);
        h.parallel_for(sycl::nd_range<1>(nwg * wi, wi), DownTail<SPW, ORD, true>{d.W, d.estride, d.nff, d.ids, d.Hp, d.hpp, nullptr, 0, t, st});
    });
}
} // namespace ink::dt
#endif // INK_DOWN_TAIL_HOST_ONLY
