#pragma once
// moe_route_opt.hpp: Round 15 Plain Rank #2 study header (INK_ROUTE_OPT). Production ops.hpp / engine.hpp are untouched;
// ro::moe_route_opt has ops::moe_route_sg's signature and falls back to it for every shape but the Inkling-2-Mini one.
//
// The shape: 128 experts, 8 picks, one sub-group of 16 lanes per token, lane l holding experts l, l + 16, ..., l + 112
// at u = 0..7 (moe_route_sg's layout and loads). The outputs (ids[8], weights[8] per token) are moe_route_sg's bit for
// bit for EVERY input, NaN / +-Inf / -0 / subnormal / ties / all-equal / all -Inf biases included, because the new
// kernel reproduces, round by round, the exact (lm, le) pair every lane feeds to the incumbent's two sub-group
// reductions, and then makes those same two reductions (same builtins, same operand bits):
//     m = reduce_over_group(sg, lm, maximum<float>);  b = reduce_over_group(sg, lm == m ? le : 128, minimum<int>)
// so whatever the card's max does with NaN or with -0 / +0 (order-dependent or not), m and b are the incumbent's.
//
// The lane leader (incumbent, every round): lm = sel[0], lu = 0; for u = 1..7: if (sel[u] > lm) lm = sel[u], lu = u;
// le = lane + 16 lu; and the round's winner clears sel at b (lane b % 16, u = b / 16) to -Inf. Facts (IEEE compares):
//   (a) only the lane with le == b changes state, and it clears its own leader entry (b = le of the minimising lane;
//       le % 16 = lane, so le values of different lanes differ; b = 128 (no lane matched) clears nothing);
//   (b) sel[0] NaN: lm stays NaN for ever (no sel[u] > NaN), NaN == m is false, so that lane never wins: stuck;
//   (c) sel[0] not NaN: lm is never NaN, so NaN entries at u > 0 are never leaders; the leader is the FIRST u holding
//       the largest non-NaN value (strict >; -0 == +0, the earlier one wins), with the value's own bits;
//   (d) when that largest value is -Inf (only -Inf / NaN / cleared entries left; sel[0] is then -Inf), the leader is
//       (-Inf, u = 0) whatever u held the real -Inf: no entry is > -Inf.
// So each lane hands out its entries in one fixed order that depends on its own 8 values only (a "pop order"): sorted
// by value descending, ties by lower u (= lower expert), with NaN entries treated as -Inf, every -Inf entry reported
// as (-Inf, lane) and the queue padded with -Inf; except a lane whose sel[0] is NaN, which reports (NaN bits, _) for
// ever. build() makes that order once with a 19-comparator sorting network (depth 6, a strict total order on (value,
// expert) since the experts are distinct, so the network's output is unique) and each round the winning lane shifts
// its queue by one slot (predicated moves, no compare chain). Weight w[k] = p[b] exactly as the incumbent's gather
// (b = 128: lane 0's p[0], the incumbent's bu = 8 -> pv = p[0], b % 16 = 0); the queue carries p with each entry and
// a -Inf head reports the lane's p[0] (fact (d): the incumbent's u = 0).
//
// What it saves per call (one sub-group, latency bound): the 8 x 7 dependent compare / select steps of the scans and the
// 8 x 8 compare / select clears, the dynamically indexed pick[16] / w[16] arrays (the rounds are unrolled, K = 8), and
// lane 0's epilogue (8 serial correctly rounded divisions + 16 scalar stores) which lanes 0-7 now do at once, each
// with the incumbent's sum (s = 0; s += w[k], k ascending; s = s * 1 + 1e-20) and (w[k] / s) * wscale.
// Unchanged: the 16 loads (expert e = lane + 16u, clamp min(e, 127) = e), p = 1 / (1 + exp(-logit)), sel = p + bias
// (bias null: sel = p), the 16 sub-group reductions and 8 select_from_group per token, the outputs written.
// No multiply-add in either kernel: -DINK_NO_FMA builds give the same bits (tools/test_plain_r24.cpp checks both).
//
// Host-safe part first (no SYCL): tools/test_plain_r24.cpp includes this header with -DINK_ROUTE_OPT_HOST_ONLY and runs
// the very build / head / pop / epilogue code below for 16 emulated lanes against a line-for-line host model of
// ops::moe_route_sg, under several models of the card's max (maxNum, NaN-propagating in either operand order, either
// zero sign), on real-like, tie-heavy and exceptional inputs, plus mutants. Device part: isa_plain_r24 / bench_plain_r24.
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>

// #pragma unroll for the card's compiler (clang-based icpx); nothing for the host test's g++ (no unknown-pragma noise)
#if defined(__clang__)
#define INK_RO_UNROLL _Pragma("unroll")
#else
#define INK_RO_UNROLL
#endif

namespace ink::ro {
constexpr int RSG = 16;           // lanes per sub-group (ink::SG; checked in the device part)
constexpr int PER = 8;            // experts per lane
constexpr int NE = PER * RSG;     // 128 experts
constexpr int NU = 8;             // 8 picks
constexpr int NONE = PER * RSG;   // moe_route_sg's "no lane matched" index (PER * SG = 128)

inline bool is_nan(float x) { return (std::bit_cast<uint32_t>(x) & 0x7FFFFFFFu) > 0x7F800000u; }

// One lane's entries in the incumbent's pop order: value (selection score bits), expert, probability p.
struct LaneQ {
    float v[PER];
    int e[PER];
    float p[PER];
};
// strict total order of a lane's entries (experts distinct): larger value first, then the lower expert. Values here
// are never NaN (build maps them to -Inf first), so > and == are exactly the incumbent scan's IEEE compares.
inline bool before(float va, int ea, float vb, int eb) { return va > vb || (va == vb && ea < eb); }
template <int I, int J> inline void cx(LaneQ &q) { // slot I < J gets the earlier of the two
    static_assert(I < J && J < PER, "ro::cx: slots");
    const bool sw = before(q.v[J], q.e[J], q.v[I], q.e[I]);
    const float vi = q.v[I], vj = q.v[J], pi = q.p[I], pj = q.p[J];
    const int ei = q.e[I], ej = q.e[J];
    q.v[I] = sw ? vj : vi;
    q.v[J] = sw ? vi : vj;
    q.e[I] = sw ? ej : ei;
    q.e[J] = sw ? ei : ej;
    q.p[I] = sw ? pj : pi;
    q.p[J] = sw ? pi : pj;
}
// Knuth's 19-comparator, depth-6 network for 8 keys (tools/test_plain_r24.cpp: all 256 0-1 inputs and all 40,320
// permutations sort; with a strict total order every correct network gives the one sorted sequence)
inline void sort8(LaneQ &q) {
    cx<0, 2>(q); cx<1, 3>(q); cx<4, 6>(q); cx<5, 7>(q);
    cx<0, 4>(q); cx<1, 5>(q); cx<2, 6>(q); cx<3, 7>(q);
    cx<0, 1>(q); cx<2, 3>(q); cx<4, 5>(q); cx<6, 7>(q);
    cx<2, 4>(q); cx<3, 5>(q);
    cx<1, 4>(q); cx<3, 6>(q);
    cx<1, 2>(q); cx<3, 4>(q); cx<5, 6>(q);
}
// the lane's queue from the incumbent's sel[u] / p[u] (expert lane + 16u at u)
inline void build(LaneQ &q, const float *sel, const float *p, int lane) {
INK_RO_UNROLL
    for (int u = 0; u < PER; ++u) {
        q.v[u] = is_nan(sel[u]) ? -INFINITY : sel[u]; // fact (c): NaN at u > 0 is never a leader
        q.e[u] = lane + RSG * u;
        q.p[u] = p[u];
    }
    sort8(q);
    if (is_nan(sel[0])) q.v[0] = sel[0]; // fact (b): stuck, the incumbent's lm bits (it never wins, so never shifts)
}
// the incumbent's (lm, le) of the lane this round, and the p a win at b = le would take (fact (d) for -Inf heads)
inline float head_v(const LaneQ &q) { return q.v[0]; }
inline int head_e(const LaneQ &q, int lane) { return q.v[0] == -INFINITY ? lane : q.e[0]; }
inline float head_p(const LaneQ &q, float p0) { return q.v[0] == -INFINITY ? p0 : q.p[0]; }
// the round's winner (le == b) hands out its head: the queue moves up one slot, -Inf comes in at the end
inline void pop(LaneQ &q, bool win) {
INK_RO_UNROLL
    for (int j = 0; j < PER - 1; ++j) {
        q.v[j] = win ? q.v[j + 1] : q.v[j];
        q.e[j] = win ? q.e[j + 1] : q.e[j];
        q.p[j] = win ? q.p[j + 1] : q.p[j];
    }
    q.v[PER - 1] = win ? -INFINITY : q.v[PER - 1];
}
// the value lane b % 16 offers to select_from_group for the weight of pick b (b = 128: lane 0's p[0])
inline float wsrc(const LaneQ &q, int b, float p0) { return b == NONE ? p0 : head_p(q, p0); }
// moe_route_sg's epilogue arithmetic: s = 0; s += w[k] (k ascending); s = s * 1 + 1e-20; out[k] = (w[k] / s) * wscale
inline float wsum(const float *w) {
    float s = 0.0f;
INK_RO_UNROLL
    for (int k = 0; k < NU; ++k) s += w[k];
    s = s * 1.0f + 1e-20f;
    return s;
}
inline float wnorm(float w, float s, float wscale) { return (w / s) * wscale; }
} // namespace ink::ro

#ifndef INK_ROUTE_OPT_HOST_ONLY
#include "ops.hpp"

namespace ink::ro {
static_assert(RSG == SG, "ro: the sub-group size is ink::SG");

// one token per work-group of one sub-group (moe_route_sg's geometry); ne = 128, nu = 8
struct RouteOpt {
    const float *logits;
    const float *bias;
    float wscale;
    int32_t *ids;
    float *wts;
    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const int t = (int)it.get_group(0), lane = (int)sg.get_local_linear_id();
        float p[PER], sel[PER], lg[PER], bs[PER];
#pragma unroll
        for (int u = 0; u < PER; ++u) { // the reads first, so they go out together (e = lane + 16u <= 127 = ne - 1)
            const int e = lane + RSG * u;
            lg[u] = logits[(size_t)t * NE + e];
            bs[u] = bias ? bias[e] : 0.0f;
        }
#pragma unroll
        for (int u = 0; u < PER; ++u) { // moe_route_sg's expressions
            p[u] = 1.0f / (1.0f + sycl::exp(-lg[u]));
            sel[u] = bias ? p[u] + bs[u] : p[u];
        }
        LaneQ q;
        build(q, sel, p, lane);
        const float p0 = p[0];
        float w[NU];
        int mine = 0;
#pragma unroll
        for (int k = 0; k < NU; ++k) {
            const float lm = head_v(q);
            const int le = head_e(q, lane);
            const float m = sycl::reduce_over_group(sg, lm, sycl::maximum<float>());
            const int b = sycl::reduce_over_group(sg, lm == m ? le : NONE, sycl::minimum<int>());
            w[k] = sycl::select_from_group(sg, wsrc(q, b, p0), b % RSG);
            pop(q, le == b);
            mine = lane == k ? b : mine;
        }
        const float s = wsum(w);
        float wm = 0.0f;
#pragma unroll
        for (int k = 0; k < NU; ++k) wm = lane == k ? w[k] : wm;
        if (lane < NU) {
            ids[(size_t)t * NU + lane] = mine;
            wts[(size_t)t * NU + lane] = wnorm(wm, s, wscale);
        }
    }
};

// ops::moe_route_sg's interface; any other shape than 128 experts / 8 picks runs moe_route_sg itself
inline sycl::event moe_route_opt(sycl::queue &q, const float *logits, const float *bias, int ne, int nu, float wscale,
                                 int32_t *ids, float *wts, int ntok) {
    if (ne != NE || nu != NU) return ops::moe_route_sg(q, logits, bias, ne, nu, wscale, ids, wts, ntok);
    return q.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t)ntok * RSG), sycl::range<1>(RSG)),
                          RouteOpt{logits, bias, wscale, ids, wts});
}
} // namespace ink::ro
#endif // INK_ROUTE_OPT_HOST_ONLY
#undef INK_RO_UNROLL
