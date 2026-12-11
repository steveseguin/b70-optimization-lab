#pragma once
// moe_route_group_opt.hpp: Round 16 Rank #5 study header (ink::rgo). Production moe_group.hpp / engine.hpp are
// untouched. rgo::moe_route_group_opt takes moe_route_group's arguments plus the buffers' capacities (rgo::BufCaps) and
// an arm, throws for exactly the shapes moe_route_group throws for (and, beyond that, for null / misaligned / wrapping /
// too-short / overlapping buffers, before anything is submitted), runs moe_route_group itself for every other accepted
// shape (after the same checks), and runs the arms below for Inkling-2-Mini's shape: 128 experts, 8 picks, 2-8 tokens
// (moe_route_group's whole token range; it rejects 1 and > 8 tokens, so does this header). The arm launchers
// themselves (rgo::detail::route_group_arm<A>) check nothing.
//
// The incumbent (moe_group.hpp moe_route_group): one 128-lane work-group. Sub-group t < ntok routes token t with
// moe_route_sg's body: 8 rounds of a 7-compare lane scan, two sub-group reductions and an 8-compare clear, then 8
// dynamically indexed pv scans + select_from_group, then lane 0 alone: 8 id stores, 8 selected[] stores, the weight
// sum, 8 divisions and 8 weight stores. Barrier 1. Then lane e = 16 t + l owns expert e: a K-step scan of selected[]
// (K = 8 ntok SLM loads) builds its slot mask, a packed (active | cnt << 7 | tiles << 14) inclusive sub-group scan plus
// one SLM total per sub-group (barrier 2) give its group / first slot / first tile, and it writes ecount, exp, off,
// tile_exp / tile_s0 / tile_n, slots and sloc; lane 127 writes count, off[A] = K and ntiles.
//
// Routing, every arm. With ne = 128 and nu = 8 moe_route_group's routing body IS moe_route_sg's (min(e, ne - 1) = e,
// every e < ne, every le < ne, so the candidate is lm == m ? le : 128), so Win #29's lane queue applies unchanged: the
// ro:: functions of moe_route_opt.hpp (ro::build: the 19-comparator depth-6 network on (score, expert) with NaN -> -Inf
// and the stuck-NaN-head rule; ro::head_v / head_e: the incumbent's (lm, le) of the lane, -Inf heads reporting
// (-Inf, lane); ro::pop: only the lane with le == b shifts, by predicated moves; ro::wsrc: the in-round weight source,
// b = 128 -> lane 0's p[0]; ro::wsum / wnorm: the incumbent's sum and (w / s) * wscale on lanes 0-7 at once). Every
// round the kernel feeds the incumbent's two reductions the incumbent's operand bits:
//     m = reduce_over_group(sg, lm, maximum<float>);  b = reduce_over_group(sg, lm == m ? le : 128, minimum<int>)
// so m, b (whatever the card's max does with NaN or -0 / +0), every pick and every weight are the incumbent's bits
// (moe_route_opt.hpp facts (a)-(d); tools/test_plain_r24.cpp R1-R4 for the lane functions, tools/test_route_group_opt.cpp
// again inside this launch shape). p = 1 / (1 + exp(-logit)) and sel = p + bias (bias null: p) are the incumbent's
// expressions; no multiply-add anywhere in either kernel, so -DINK_NO_FMA builds give the same bits.
//
// Arms (rgo::Arm):
//   SORT_ONLY      Arm 1: the routing above; lanes 0-7 store ids / weights / selected[t * 8 + k] in parallel; then the
//                  incumbent's grouping pass, text for text (selected[] K-step scan, packed scan, totals, barrier 2).
//   SORT_PLUS_GRP  Arm 2: the routing also builds the slot masks. In round k of token t the winning lane (le == b: the
//                  lane that pops; there is one iff b < 128, and it is lane b % 16 holding expert b) sets bit k of
//                  byte u = b / 16 of its pick word (rgo::mask_add, uniform b, no compare chain). After the rounds lane
//                  l of sub-group t writes its 8 bytes to pick byte t of experts l + 16 u (sub-groups t >= ntok write
//                  zeros). Local memory is a uint8_t array of 128 x 8 elements (rgo::mask_at(e, t) = 8 e + t): 1,024
//                  distinct byte objects, each written by exactly one work-item, so no two work-items ever write the
//                  same memory location (C++20 [intro.memory]: each byte element is its own memory location), and
//                  barrier 1 orders every write before every read. After it, rgo::mask_word assembles expert e's 8
//                  bytes into a private 64-bit word with shifts (byte t -> bits 8 t .. 8 t + 7), which holds bit 8 t + k
//                  exactly when token t's pick k is e: the incumbent's mask (bit s = 8 t + k of slot s = t nu + k, set
//                  iff selected[s] == e, s < K) from 8 byte loads instead of K loads and compares; no selected[].
//                  Then no barrier 2: lane l of sub-group t also assembles the words of experts 16 j + l, j < t, and
//                  prefix = scan + reduce_over_group(sum over lanes of their packed fields), the same integer as the
//                  incumbent's scan + sums[0] + ... + sums[t - 1] (integer sums; every field total <= K <= 64 < 128
//                  in both, as the incumbent's comment says). One work-group barrier in the launch.
//   SORT_PLUS_MASK Arm 3 (diagnostic): Arm 2's mask handoff, then the incumbent's packed scan, totals and barrier 2.
//                  Separates the mask handoff from the barrier removal in the timings.
// Unchanged in every arm: one work-group of 128 lanes (8 sub-groups of 16), the 16 loads per lane (expert lane + 16u),
// p / sel, the 16 sub-group reductions and 8 select_from_group per token, every output array and every value written
// (ids, weights, ecount, count, exp, off incl. off[A] = K, ntiles, tile_exp / tile_s0 / tile_n, slots, sloc when
// non-null), the scatter order (ascending experts, ascending slots inside a group), nothing written past the incumbent's
// indices. No device memory beyond the caller's buffers; local memory: Arm 1 the incumbent's 288 bytes, Arms 2 / 3
// 1,024 pick bytes (+ 32 bytes of totals in Arm 3).
//
// Capacities: BufCaps holds, per buffer, the 4-byte words the caller really has from that pointer on (the rest of its
// allocation, or of the sub-span it hands out: an interior pointer's capacity is what is left after it, not the
// allocation's size). launch_check refuses any buffer whose capacity is below what the launch may touch (need_words:
// the incumbent's extents, which are also the arms'), for the arm shapes and for the moe_route_group fallback alike.
// rgo::device_caps derives the capacities from a Device's own allocation table (Device::alloc); rgo::caps_in does the
// same for any list of (base, bytes) extents.
//
// Host-safe part first (no SYCL): tools/test_route_group_opt.cpp includes this header with -DINK_ROUTE_GRP_HOST_ONLY
// and runs the very lane functions below (and ro::'s) for 8 emulated sub-groups of 16 lanes against a line-for-line host
// model of moe_route_group, with the same 1,024-byte pick array and the same rgo::mask_word assembly. Device part:
// tools/benches/isa_route_group_opt.cpp (machine code) and tools/benches/bench_route_group_opt.cpp (exactness and speed
// on the card).
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

// moe_route_opt.hpp's host-safe part (ro::LaneQ and the lane functions) in host-only builds; its device part needs SYCL.
// The helper macros are this header's own and are removed again below (nothing leaks to the includer).
#if defined(INK_ROUTE_GRP_HOST_ONLY) && !defined(INK_ROUTE_OPT_HOST_ONLY)
#define INK_ROUTE_OPT_HOST_ONLY 1
#define INK_RGO_SET_RO_HOST_ONLY 1
#endif
#include "moe_route_opt.hpp"
#ifdef INK_RGO_SET_RO_HOST_ONLY
#undef INK_ROUTE_OPT_HOST_ONLY
#undef INK_RGO_SET_RO_HOST_ONLY
#endif

namespace ink::rgo {
constexpr int SGL = ro::RSG;          // 16 lanes per sub-group (ink::SG; checked in the device part)
constexpr int PER = ro::PER;          // 8 experts per routing lane: lane + 16 u
constexpr int NE = ro::NE;            // 128 experts (the arms' shape)
constexpr int NU = ro::NU;            // 8 picks (the arms' shape)
constexpr int MAXTOK = 8;             // moe_route_group's MAXTOK: tokens per launch = sub-groups per work-group
constexpr int MAXPICK = 8;            // moe_route_group's MAXPICK
constexpr int WG = MAXTOK * SGL;      // 128 lanes: in the grouping pass lane e = 16 t + l owns expert e
constexpr int KMAX = MAXTOK * NU;     // 64 slots
constexpr int TS = 16;                // MOE_TS: slots per tile (checked in the device part)
static_assert(WG == NE, "rgo: one grouping lane per expert");
static_assert(KMAX <= 64, "rgo: a slot mask is one 64-bit word");

enum class Arm : int { SORT_ONLY = 1, SORT_PLUS_GRP = 2, SORT_PLUS_MASK = 3 };
inline const char *arm_name(Arm a) {
    switch (a) {
    case Arm::SORT_ONLY: return "SORT_ONLY";
    case Arm::SORT_PLUS_GRP: return "SORT_PLUS_GRP";
    case Arm::SORT_PLUS_MASK: return "SORT_PLUS_MASK";
    }
    return "?";
}

// moe_route_group's accepted shapes (its throw condition, negated term for term)
inline bool incumbent_domain(int ne, int nu, int ntok) {
    return !(ne <= 0 || ne > PER * SGL || nu <= 0 || nu > MAXPICK || nu > ne || ntok < 2 || ntok > MAXTOK);
}
inline constexpr const char *DOMAIN_MSG = "2-8 tokens, 1-8 picks, and picks <= experts <= 128";
// the shapes the arms run (any other accepted shape runs moe_route_group itself)
inline bool arm_shape(int ne, int nu) { return ne == NE && nu == NU; }

// ---- Arms 2 / 3: each lane's pick word (lo / hi, registers) and the pick bytes (local memory) ----
// Round k of token t, on every lane: b is the round's pick (uniform), win = (le == b) this lane's pop condition. The
// winner (b < 128, lane b % 16) sets bit k of byte b / 16 of its pick word (lo: bytes 0-3 = u 0-3, hi: u 4-7). With
// win true le == b, so using the uniform b for the position is the same bit; win false adds nothing.
inline void mask_add(uint32_t &lo, uint32_t &hi, bool win, int b, int k) {
    const uint32_t bit = 1u << (8 * ((b >> 4) & 3) + k);
    lo |= (win && b < 64) ? bit : 0u;
    hi |= (win && b >= 64) ? bit : 0u;
}
// byte u of the pick word: token t's pick bits for expert lane + 16 u (stored as pick byte t of that expert)
inline uint32_t mask_byte(uint32_t lo, uint32_t hi, int u) { return ((u < 4 ? lo : hi) >> (8 * (u & 3))) & 0xFFu; }
// index of (expert e, token t) in the 128 x 8 uint8_t pick bytes (one byte element per (expert, token))
inline int mask_at(int e, int t) { return e * MAXTOK + t; }
// expert e's slot mask: its 8 pick bytes (8 distinct uint8_t elements of by: a local_accessor<uint8_t, 1> on the card,
// a uint8_t array in the host test) shifted into one private 64-bit value, byte t -> bits 8 t .. 8 t + 7 (= slots
// 8 t .. 8 t + 7 of token t). Read only after the barrier that follows every write.
static_assert(MAXTOK == 8, "rgo::mask_word: 8 pick bytes per expert");
template <class Bytes> inline uint64_t mask_word(const Bytes &by, int e) {
    const int o = mask_at(e, 0);
    return ((uint64_t)by[o + 0] << 0) | ((uint64_t)by[o + 1] << 8) | ((uint64_t)by[o + 2] << 16) |
           ((uint64_t)by[o + 3] << 24) | ((uint64_t)by[o + 4] << 32) | ((uint64_t)by[o + 5] << 40) |
           ((uint64_t)by[o + 6] << 48) | ((uint64_t)by[o + 7] << 56);
}

// ---- the incumbent's packed fields (moe_route_group: mine = active | (cnt << 7) | (nt << 14)) ----
inline int packed(int cnt) { return (cnt > 0 ? 1 : 0) | (cnt << 7) | (((cnt + TS - 1) / TS) << 14); }

// ---- strict host validation (before any submit) ----
// The incumbent's domain first (the same exception), then: logits, ids, weights and every MoeGroups member but sloc
// non-null; every pointer 4-byte aligned; no address range wraps; every non-null buffer's capacity (BufCaps, in 4-byte
// words from the pointer on) at least what the launch may touch; every written range (ids, weights, count, exp, off,
// slots, ecount, ntiles, tile_exp, tile_s0, tile_n, sloc) disjoint from every other one and from the inputs (logits,
// bias). Ranges are the words the launch may touch (need_words): logits ntok x ne, bias ne, ids / weights / slots /
// sloc K = ntok nu, exp / ecount ne, off ne + 1, count / ntiles 1, tiles MoeGroups::max_tiles(ne, K) = ne + K / 16.
// These are moe_route_group's extents for every accepted shape (its reads clamp to e <= ne - 1; a < count <= ne; tiles
// <= active + K / 16), so one check covers the arms and the fallback.
struct GroupPtrs {
    const void *count, *exp, *off, *slots, *ecount, *ntiles, *tile_exp, *tile_s0, *tile_n, *sloc;
};
// 4-byte words per buffer: a capacity (what the caller has from the pointer on) or a need (need_words)
struct BufCaps {
    size_t logits = 0, bias = 0, ids = 0, weights = 0, count = 0, exp = 0, off = 0, slots = 0, ecount = 0, ntiles = 0,
           tile_exp = 0, tile_s0 = 0, tile_n = 0, sloc = 0;
};
// the words one launch of an accepted shape (incumbent_domain) may read (logits, bias) or write (the rest)
inline BufCaps need_words(int ne, int nu, int ntok) {
    const size_t E = (size_t)ne, K = (size_t)ntok * (size_t)nu, T = E + K / TS;
    BufCaps n;
    n.logits = (size_t)ntok * E; n.bias = E; n.ids = K; n.weights = K; n.count = 1; n.exp = E; n.off = E + 1; n.slots = K;
    n.ecount = E; n.ntiles = 1; n.tile_exp = T; n.tile_s0 = T; n.tile_n = T; n.sloc = K;
    return n;
}
// capacities from a list of allocations (base, bytes): the words from p to the end of the allocation holding it (an
// interior pointer gets the rest of its allocation), 0 for null or a pointer outside every allocation
struct Extent {
    const void *base;
    size_t bytes;
};
inline size_t words_in(const Extent *ex, size_t n, const void *p) {
    const uintptr_t a = (uintptr_t)p;
    if (!a) return 0;
    for (size_t i = 0; i < n; ++i) {
        const uintptr_t b = (uintptr_t)ex[i].base;
        if (b && a >= b && a - b < ex[i].bytes) return (ex[i].bytes - (size_t)(a - b)) / 4;
    }
    return 0;
}
inline BufCaps caps_in(const Extent *ex, size_t n, const void *logits, const void *bias, const void *ids, const void *wts,
                       const GroupPtrs &g) {
    BufCaps c;
    c.logits = words_in(ex, n, logits); c.bias = words_in(ex, n, bias); c.ids = words_in(ex, n, ids);
    c.weights = words_in(ex, n, wts); c.count = words_in(ex, n, g.count); c.exp = words_in(ex, n, g.exp);
    c.off = words_in(ex, n, g.off); c.slots = words_in(ex, n, g.slots); c.ecount = words_in(ex, n, g.ecount);
    c.ntiles = words_in(ex, n, g.ntiles); c.tile_exp = words_in(ex, n, g.tile_exp); c.tile_s0 = words_in(ex, n, g.tile_s0);
    c.tile_n = words_in(ex, n, g.tile_n); c.sloc = words_in(ex, n, g.sloc);
    return c;
}
struct Check {
    const char *what = nullptr;           // null: valid
    const char *a = nullptr, *b = nullptr; // the buffers involved (overlap: both)
    size_t have = 0, need = 0;             // a short buffer: its capacity and the launch's need, in words
};
inline constexpr const char *SHORT_MSG = "buffer shorter than the launch needs";
inline Check launch_check(const float *logits, const float *bias, int ne, int nu, int ntok, const int32_t *ids,
                          const float *wts, const GroupPtrs &g, const BufCaps &cap) {
    Check c;
    if (!incumbent_domain(ne, nu, ntok)) { c.what = DOMAIN_MSG; return c; }
    const BufCaps n = need_words(ne, nu, ntok);
    struct R { const char *name; const void *p; size_t n, cap; bool out, opt; };
    const R r[] = {{"logits", logits, n.logits, cap.logits, false, false},
                   {"bias", bias, n.bias, cap.bias, false, true},
                   {"ids", ids, n.ids, cap.ids, true, false},
                   {"weights", wts, n.weights, cap.weights, true, false},
                   {"count", g.count, n.count, cap.count, true, false},
                   {"exp", g.exp, n.exp, cap.exp, true, false},
                   {"off", g.off, n.off, cap.off, true, false},
                   {"slots", g.slots, n.slots, cap.slots, true, false},
                   {"ecount", g.ecount, n.ecount, cap.ecount, true, false},
                   {"ntiles", g.ntiles, n.ntiles, cap.ntiles, true, false},
                   {"tile_exp", g.tile_exp, n.tile_exp, cap.tile_exp, true, false},
                   {"tile_s0", g.tile_s0, n.tile_s0, cap.tile_s0, true, false},
                   {"tile_n", g.tile_n, n.tile_n, cap.tile_n, true, false},
                   {"sloc", g.sloc, n.sloc, cap.sloc, true, true}};
    constexpr size_t NR = sizeof r / sizeof r[0];
    for (size_t i = 0; i < NR; ++i) {
        const uintptr_t p = (uintptr_t)r[i].p;
        if (!p) {
            if (r[i].opt) continue;
            c.what = "null buffer"; c.a = r[i].name; return c;
        }
        if (p % 4) { c.what = "buffer not 4-byte aligned"; c.a = r[i].name; return c; }
        if (p > UINTPTR_MAX - 4 * r[i].n) { c.what = "buffer address range wraps"; c.a = r[i].name; return c; }
        if (r[i].cap < r[i].n) { c.what = SHORT_MSG; c.a = r[i].name; c.have = r[i].cap; c.need = r[i].n; return c; }
    }
    for (size_t i = 0; i < NR; ++i)
        for (size_t j = i + 1; j < NR; ++j) {
            if (!r[i].p || !r[j].p || (!r[i].out && !r[j].out)) continue; // two inputs may share memory
            const uintptr_t a0 = (uintptr_t)r[i].p, a1 = a0 + 4 * r[i].n, b0 = (uintptr_t)r[j].p, b1 = b0 + 4 * r[j].n;
            if (a0 < b1 && b0 < a1) { c.what = "overlapping buffers"; c.a = r[i].name; c.b = r[j].name; return c; }
        }
    return c;
}
inline std::string check_text(const Check &c) {
    std::string s = c.what ? c.what : "ok";
    if (c.a) s += std::string(": ") + c.a;
    if (c.b) s += std::string(" and ") + c.b;
    if (c.need) s += " (" + std::to_string(c.have) + " of " + std::to_string(c.need) + " words)";
    return s;
}
} // namespace ink::rgo

#ifndef INK_ROUTE_GRP_HOST_ONLY
#include "moe_group.hpp"
#include <vector>

namespace ink::rgo {
static_assert(SGL == SG, "rgo: the sub-group size is ink::SG");
static_assert(TS == MOE_TS, "rgo: the tile size is ink::MOE_TS");

template <int A> class RouteGroupOptK; // kernel names: RouteGroupOptK<1 / 2 / 3> (IGC dumps)

namespace detail {
// one launch of arm A (1 SORT_ONLY, 2 SORT_PLUS_GRP, 3 SORT_PLUS_MASK), UNCHECKED: ne = 128, nu = 8, 2 <= ntok <= 8 and
// every buffer (shape, null, alignment, capacity, overlap) are checked by rgo::moe_route_group_opt before it calls this
template <int A>
inline sycl::event route_group_arm(sycl::queue &q, const float *logits, const float *bias, float wscale, int32_t *ids,
                                   float *wts, int ntok, MoeGroups g) {
    static_assert(A >= 1 && A <= 3, "rgo: arm");
    constexpr bool SEL = A == 1;   // selected[] handoff and the K-step scan (the incumbent's)
    constexpr bool MW = A != 1;    // pick bytes
    constexpr bool BAR2 = A != 2;  // totals in local memory and the second barrier (the incumbent's)
    const int K = ntok * NU;
    return q.submit([&](sycl::handler &h) {
        sycl::local_accessor<int32_t, 1> selected(SEL ? KMAX : 1, h);
        sycl::local_accessor<int, 1> sums(BAR2 ? MAXTOK : 1, h);
        sycl::local_accessor<uint8_t, 1> bytes(MW ? NE * MAXTOK : 1, h); // pick byte t of expert e at mask_at(e, t)
        h.parallel_for<RouteGroupOptK<A>>(sycl::nd_range<1>(sycl::range<1>(WG), sycl::range<1>(WG)),
                                          [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            auto sg = it.get_sub_group();
            auto grp = it.get_group();
            const int t = (int)sg.get_group_linear_id(), lane = (int)sg.get_local_linear_id();
            uint32_t mlo = 0, mhi = 0; // MW: this lane's pick bytes of token t (zero for t >= ntok)
            if (t < ntok) {
                float p[PER], sel[PER], lg[PER], bs[PER];
#pragma unroll
                for (int u = 0; u < PER; ++u) { // the reads first, so they go out together (e = lane + 16u <= 127 = ne - 1)
                    const int e = lane + SGL * u;
                    lg[u] = logits[(size_t)t * NE + e];
                    bs[u] = bias ? bias[e] : 0.0f;
                }
#pragma unroll
                for (int u = 0; u < PER; ++u) { // moe_route_group's expressions (e < ne for every u)
                    p[u] = 1.0f / (1.0f + sycl::exp(-lg[u]));
                    sel[u] = bias ? p[u] + bs[u] : p[u];
                }
                ro::LaneQ qq;
                ro::build(qq, sel, p, lane);
                const float p0 = p[0];
                float w[NU];
                int mine = 0;
#pragma unroll
                for (int k = 0; k < NU; ++k) {
                    const float lm = ro::head_v(qq);
                    const int le = ro::head_e(qq, lane);
                    const float m = sycl::reduce_over_group(sg, lm, sycl::maximum<float>());
                    const int b = sycl::reduce_over_group(sg, lm == m ? le : ro::NONE, sycl::minimum<int>());
                    w[k] = sycl::select_from_group(sg, ro::wsrc(qq, b, p0), b % SGL);
                    const bool win = le == b;
                    ro::pop(qq, win);
                    mine = lane == k ? b : mine;
                    if constexpr (MW) mask_add(mlo, mhi, win, b, k);
                }
                const float s = ro::wsum(w);
                float wm = 0.0f;
#pragma unroll
                for (int k = 0; k < NU; ++k) wm = lane == k ? w[k] : wm;
                if (lane < NU) {
                    ids[(size_t)t * NU + lane] = mine;
                    wts[(size_t)t * NU + lane] = ro::wnorm(wm, s, wscale);
                    if constexpr (SEL) selected[t * NU + lane] = mine;
                }
            }
            if constexpr (MW) { // pick byte t of experts lane + 16u: every one of the 1,024 byte elements written by
                                // exactly one work-item (its own memory location), before barrier 1
#pragma unroll
                for (int u = 0; u < PER; ++u) bytes[mask_at(lane + SGL * u, t)] = (uint8_t)mask_byte(mlo, mhi, u);
            }
            sycl::group_barrier(grp); // every token's picks are visible (selected[] or the pick bytes)
            const int e = t * SGL + lane;
            uint64_t mask = 0;
            if constexpr (SEL) {
                for (int s = 0; s < K; ++s)
                    if (selected[s] == e) mask |= uint64_t{1} << s;
            } else {
                mask = mask_word(bytes, e); // reads only, after the barrier
            }
            const int cnt = sycl::popcount(mask);
            g.ecount[e] = cnt;
            const int active = cnt > 0 ? 1 : 0, nt = (cnt + MOE_TS - 1) / MOE_TS;
            // Seven-bit fields cannot carry: work-group totals of active, cnt and nt are each at most K <= 64.
            const int mine = active | (cnt << 7) | (nt << 14);
            const int scan = sycl::inclusive_scan_over_group(sg, mine, sycl::plus<int>());
            int prefix = scan;
            if constexpr (BAR2) {
                if (lane == SG - 1) sums[t] = scan;
                sycl::group_barrier(grp); // every subgroup total is visible; no collective follows this barrier
                for (int j = 0; j < t; ++j) prefix += sums[j];
            } else {
                int below = 0; // this lane's experts 16 j + lane of the lower sub-groups (loads independent of t)
#pragma unroll
                for (int j = 0; j < MAXTOK - 1; ++j) {
                    const int cj = sycl::popcount(mask_word(bytes, j * SGL + lane));
                    below += j < t ? packed(cj) : 0;
                }
                prefix += sycl::reduce_over_group(sg, below, sycl::plus<int>()); // = sums[0] + ... + sums[t - 1]
            }
            const int a = (prefix & 127) - active;
            const int start = ((prefix >> 7) & 127) - cnt;
            const int t0 = ((prefix >> 14) & 127) - nt;
            if (t == MAXTOK - 1 && lane == SG - 1) {
                const int total_active = prefix & 127;
                g.count[0] = total_active;
                g.off[total_active] = K;
                g.ntiles[0] = (prefix >> 14) & 127;
            }
            if (!cnt) return; // all work-group barriers and sub-group collectives are above this return
            g.exp[a] = e;
            g.off[a] = start;
            for (int tile = 0; tile < nt; ++tile) {
                g.tile_exp[t0 + tile] = e;
                g.tile_s0[t0 + tile] = start + tile * MOE_TS;
                g.tile_n[t0 + tile] = sycl::min(MOE_TS, cnt - tile * MOE_TS);
            }
            int r = 0;
            while (mask) { // set bits are original slot ids, so this is the reference's ascending slot scan
                const int s = sycl::ctz(mask);
                g.slots[start + r] = s;
                if (g.sloc) g.sloc[s] = ((t0 + (r >> 4)) << 4) | (r & 15);
                ++r;
                mask &= mask - 1;
            }
        });
    });
}
} // namespace detail

inline GroupPtrs group_ptrs(const MoeGroups &g) {
    return GroupPtrs{g.count, g.exp, g.off, g.slots, g.ecount, g.ntiles, g.tile_exp, g.tile_s0, g.tile_n, g.sloc};
}

// The capacities of the buffers as allocations of d (Device::alloc's table): words from each pointer to the end of the
// allocation holding it (interior pointers: the rest of it); 0 for null or a pointer d does not own (then refused).
inline BufCaps device_caps(const Device &d, const float *logits, const float *bias, const int32_t *ids, const float *wts,
                           const MoeGroups &g) {
    if (d.owned.size() != d.owned_bytes.size()) throw std::runtime_error("moe_route_group_opt: Device allocation table");
    std::vector<Extent> ex(d.owned.size());
    for (size_t i = 0; i < ex.size(); ++i) ex[i] = Extent{d.owned[i], d.owned_bytes[i]};
    return caps_in(ex.data(), ex.size(), logits, bias, ids, wts, group_ptrs(g));
}

// moe_route_group's interface plus the buffers' capacities and the arm. Throws std::runtime_error (nothing submitted)
// for moe_route_group's rejected shapes and for invalid or too-short buffers (launch_check); then ne != 128 or nu != 8
// runs moe_route_group itself, the arm shape runs the chosen arm.
inline sycl::event moe_route_group_opt(sycl::queue &q, const float *logits, const float *bias, int ne, int nu, float wscale,
                                       int32_t *ids, float *wts, int ntok, MoeGroups g, const BufCaps &caps,
                                       Arm arm = Arm::SORT_ONLY) {
    const Check c = launch_check(logits, bias, ne, nu, ntok, ids, wts, group_ptrs(g), caps);
    if (c.what) throw std::runtime_error("moe_route_group_opt: " + check_text(c));
    if (!arm_shape(ne, nu)) return moe_route_group(q, logits, bias, ne, nu, wscale, ids, wts, ntok, g);
    switch (arm) {
    case Arm::SORT_ONLY: return detail::route_group_arm<1>(q, logits, bias, wscale, ids, wts, ntok, g);
    case Arm::SORT_PLUS_GRP: return detail::route_group_arm<2>(q, logits, bias, wscale, ids, wts, ntok, g);
    case Arm::SORT_PLUS_MASK: return detail::route_group_arm<3>(q, logits, bias, wscale, ids, wts, ntok, g);
    }
    throw std::runtime_error("moe_route_group_opt: unknown arm");
}

// Optional (not per launch: a runtime query per pointer): every buffer is a USM allocation of q's context.
inline void check_usm(const sycl::queue &q, const float *logits, const float *bias, const int32_t *ids, const float *wts,
                      const MoeGroups &g) {
    const sycl::context ctx = q.get_context();
    const GroupPtrs gp = group_ptrs(g);
    const struct { const char *name; const void *p; } r[] = {
        {"logits", logits}, {"bias", bias}, {"ids", ids}, {"weights", wts}, {"count", gp.count}, {"exp", gp.exp},
        {"off", gp.off}, {"slots", gp.slots}, {"ecount", gp.ecount}, {"ntiles", gp.ntiles}, {"tile_exp", gp.tile_exp},
        {"tile_s0", gp.tile_s0}, {"tile_n", gp.tile_n}, {"sloc", gp.sloc}};
    for (const auto &x : r) {
        if (!x.p) continue;
        if (sycl::get_pointer_type(x.p, ctx) == sycl::usm::alloc::unknown)
            throw std::runtime_error(std::string("moe_route_group_opt: ") + x.name + " is not a USM allocation of the queue's context");
    }
}
} // namespace ink::rgo
#endif // INK_ROUTE_GRP_HOST_ONLY
