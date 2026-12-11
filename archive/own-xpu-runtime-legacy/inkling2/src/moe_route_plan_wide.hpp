#pragma once
// moe_route_plan_wide.hpp: Round 19 Track 2 (Rank #4) single-launch fused wide-MoE router + grouper + chunk planner
// (namespace ink::mrpw). Replaces the 4 separate wide-MoE routing/grouping/planning launches:
//   1. moe_route (ro::moe_route_opt / ops::moe_route_sg)
//   2. moe_group pass 1
//   3. moe_group pass 2
//   4. xw::plan_wide
// with ONE single WG=512 (32 sub-groups of 16 lanes = 1 SG/token) SYCL kernel (RoutePlanWideK, grf_size<128>,
// 4,128 B = ~4.03 KiB SLM, 0 B extra VRAM, 2 work-group barriers).
//
// Verified downstream contract (M = 1..32, NE = 128 experts, NU = 8 picks, CH = 8 rows/chunk, K = M * 8 <= 256):
//   - XFullWideV3 (layers 0-19 & 24-47, xmx_moe_wide_v3.hpp), XFullWide (xmx_moe_wide_v2.hpp), XSmall3W + folds
//     (xmx_moe_wide.hpp), split_once_wide, split_gather_wide, XSmallQWide (layers 20-23, xmx_q_wide.hpp), and ffn_tail
//     collectively consume ONLY:
//       ids[K], wts[K], slots[K] (grp.slots), and xw::Plan w (count[3], cexp[CB], cs0[CB], cn[CB], cp0[CB], spad[K], spos[K]).
//   - None of the unused MoeGroups fields (ecount, count, exp, off, ntiles, tile_exp, tile_s0, tile_n, sloc) are read
//     by any wide kernel or wide ffn_tail.
//
// Algorithm (WG = 512 = 32 x SG16, SLM = uint8_t bytes[128 * 32] + uint32_t sg_sums[8] = 4,128 B):
//   Phase 1 (all 32 sub-groups t = 0..31, lane = 0..15):
//     Active sub-groups (t < ntok) run ro::build / head_v / head_e / wsrc / pop / wsum / wnorm identically to
//     ro::moe_route_opt and rgo::route_group_arm, writing ids[t*8 + lane], wts[t*8 + lane], and (-1, -1) to
//     w.spad / w.spos for any invalid pick (b == 128 on an all-NaN token). Winning lanes record pick bits into
//     register words (mlo, mhi); every work-item (including idle t >= ntok, which write zeros) then writes its 8
//     distinct byte locations bytes[mask_at(lane + 16*u, t)].
//   Barrier 1 (all 512 lanes).
//   Phase 2 (first 8 sub-groups t = 0..7, lane = 0..15 -> expert e = 16*t + lane in 0..127):
//     Assembles expert e's 32 pick bytes into 8 uint32_t words mw[0..7] (skipping words past ceil(ntok/4)), computes
//     cnt = sum popcount(mw[j]), nch = xw::chunks_of(cnt), npd = xw::padded_of(cnt), packs
//       mine = cnt | (nch << 9) | (npd << 17)
//     (totals <= 256 < 512, <= 144 < 256, <= 409 < 32768: zero carry possible), runs one SG inclusive_scan_over_group,
//     and lane 15 stores sg_sums[t].
//   Barrier 2 (all 512 lanes). Sub-groups t >= 8 return.
//   Phase 3 (first 8 sub-groups t = 0..7, expert e = 16*t + lane):
//     Adds sg_sums[0..t-1] (sub-group-uniform loop) to get exact inclusive prefix; lane e == 127 stores
//     w.count[C_CHUNKS / C_VALID / C_PADDED]; active experts (cnt > 0) emit chunks [c0 .. c0 + nch - 1] and scatter
//     slots[start + r], w.spad[s], w.spos[s] in ascending slot order via pure integer ctz over mw[0..7].
//
// Exactness: bit-identical to ops::moe_route_sg / ro::moe_route_opt + moe_group + xw::plan_wide for every input
// (including NaN, +-Inf, -0/+0, subnormals, ties, all-same/all-distinct experts, all -Inf biases, all-NaN tokens,
// null/non-null bias, arbitrary wscale), and identical across FMA and -DINK_NO_FMA builds (no mac() anywhere).
//
// Host-safe part first (no SYCL when INK_ROUTE_PLAN_WIDE_HOST_ONLY is defined). No helper macros leak past this header.
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

#if defined(__clang__)
#define INK_MRPW_UNROLL _Pragma("unroll")
#else
#define INK_MRPW_UNROLL
#endif

#if defined(INK_ROUTE_PLAN_WIDE_HOST_ONLY) && !defined(INK_ROUTE_OPT_HOST_ONLY)
#define INK_ROUTE_OPT_HOST_ONLY 1
#define INK_MRPW_SET_RO_HOST_ONLY 1
#endif
#include "moe_route_opt.hpp"
#ifdef INK_MRPW_SET_RO_HOST_ONLY
#undef INK_ROUTE_OPT_HOST_ONLY
#undef INK_MRPW_SET_RO_HOST_ONLY
#endif
#include "moe_wide_plan.hpp"

namespace ink::mrpw {
constexpr int SGL = ro::RSG;               // 16 lanes per sub-group (ink::SG)
constexpr int PER = ro::PER;               // 8 experts per routing lane: lane + 16*u
constexpr int NE = ro::NE;                 // 128 experts
constexpr int NU = ro::NU;                 // 8 picks per token
constexpr int TOK_MAX = xw::TOK_MAX;       // 32 max tokens per wide step
constexpr int CH = xw::CH;                 // 8 rows per wide chunk
constexpr int NSG = TOK_MAX;               // 32 sub-groups per work-group (1 SG per token)
constexpr int WG = NSG * SGL;              // 512 work-items per work-group
constexpr int KMAX = TOK_MAX * NU;         // 256 max routed slots
constexpr int MASK_WORDS = TOK_MAX / 4;    // 8 uint32_t words per expert (4 tokens = 32 slots per word)
constexpr int EXPERT_SGS = NE / SGL;       // 8 sub-groups own the 128 experts in Phases 2 & 3
constexpr int SLM_BYTES = NE * TOK_MAX;    // 4,096 B pick-byte matrix uint8_t[128][32]
constexpr int SLM_TOTAL_BYTES = SLM_BYTES + EXPERT_SGS * (int)sizeof(uint32_t); // 4,128 B (~4.03 KiB)
constexpr int GRF = 128;

// Packed 32-bit scan layout: bits 0..8 cnt (max 256 < 512), bits 9..16 nch (max 144 < 256), bits 17..31 npd (max 409 < 32768)
constexpr uint32_t CNT_MASK = 0x1FFu;
constexpr int NCH_SHIFT = 9;
constexpr uint32_t NCH_MASK = 0xFFu;
constexpr int NPD_SHIFT = 17;
constexpr uint32_t NPD_MASK = 0x7FFFu;

static_assert(SGL == 16 && PER == 8 && NE == 128 && NU == 8 && TOK_MAX == 32 && CH == 8, "mrpw: fixed wide shape");
static_assert(WG == 512 && KMAX == 256 && MASK_WORDS == 8 && EXPERT_SGS == 8, "mrpw: work-group geometry");
static_assert(SLM_BYTES == 4096 && SLM_TOTAL_BYTES == 4128, "mrpw: SLM footprint");
static_assert((uint32_t)KMAX <= CNT_MASK, "mrpw: cnt field cannot carry");
static_assert((uint32_t)xw::chunk_bound(KMAX, NE) <= NCH_MASK, "mrpw: nch field cannot carry");
static_assert((uint32_t)xw::padded_bound(KMAX) <= NPD_MASK, "mrpw: npd field cannot carry");

// ---- domain & pure lane / SLM / packing primitives (shared by device kernel and host tests) ----
constexpr bool domain_ok(int ne, int nu, int ntok, int chunk_m = CH) {
    return ne == NE && nu == NU && ntok >= 1 && ntok <= TOK_MAX && chunk_m == CH;
}

// Round k of token t: winning lane (le == b, 0 <= b < 128) sets bit k of byte b/16 in (lo, hi).
// For b == 128 (all-NaN token sentinel), win is false so no bit is set.
inline void mask_add(uint32_t &lo, uint32_t &hi, bool win, int b, int k) {
    const uint32_t bit = 1u << (8 * ((b >> 4) & 3) + k);
    lo |= (win && b < 64) ? bit : 0u;
    hi |= (win && b >= 64) ? bit : 0u;
}
inline uint32_t mask_byte(uint32_t lo, uint32_t hi, int u) { return ((u < 4 ? lo : hi) >> (8 * (u & 3))) & 0xFFu; }
inline constexpr int mask_at(int e, int t) { return e * TOK_MAX + t; }

// Assemble 4 consecutive token pick bytes [4*w .. 4*w+3] of expert e into one uint32_t (bit 8*b + k = slot 32*w + 8*b + k).
template <class Bytes> inline uint32_t mask_u32(const Bytes &by, int e, int w) {
    const int o = mask_at(e, w * 4);
    return ((uint32_t)by[o + 0] << 0) | ((uint32_t)by[o + 1] << 8) | ((uint32_t)by[o + 2] << 16) |
           ((uint32_t)by[o + 3] << 24);
}

constexpr uint32_t pack_counts(int cnt, int nch, int npd) {
    return (uint32_t)cnt | ((uint32_t)nch << NCH_SHIFT) | ((uint32_t)npd << NPD_SHIFT);
}
constexpr uint32_t pack_expert(int cnt) { return pack_counts(cnt, xw::chunks_of(cnt), xw::padded_of(cnt)); }
constexpr int unpack_cnt(uint32_t p) { return (int)(p & CNT_MASK); }
constexpr int unpack_nch(uint32_t p) { return (int)((p >> NCH_SHIFT) & NCH_MASK); }
constexpr int unpack_npd(uint32_t p) { return (int)((p >> NPD_SHIFT) & NPD_MASK); }

// ---- strict fail-closed pre-launch validation (all capacities in bytes) ----
struct BufBytes {
    size_t logits = 0, bias = 0, ids = 0, wts = 0, slots = 0;
    size_t count = 0, cexp = 0, cs0 = 0, cn = 0, cp0 = 0, spad = 0, spos = 0;
};

// Component-wise minimum: lets callers narrow capacities to tighter sub-spans without ever overstating owned extents.
inline BufBytes min_caps(const BufBytes &a, const BufBytes &b) {
    auto mn = [](size_t x, size_t y) { return x < y ? x : y; };
    return BufBytes{mn(a.logits, b.logits), mn(a.bias, b.bias),   mn(a.ids, b.ids),   mn(a.wts, b.wts),
                    mn(a.slots, b.slots),   mn(a.count, b.count), mn(a.cexp, b.cexp), mn(a.cs0, b.cs0),
                    mn(a.cn, b.cn),         mn(a.cp0, b.cp0),     mn(a.spad, b.spad), mn(a.spos, b.spos)};
}

// Exact byte extents touched by a launch of ntok tokens (1 <= ntok <= 32, NE = 128, NU = 8, CH = 8).
inline BufBytes need_bytes(int ntok) {
    BufBytes n{};
    if (ntok < 1 || ntok > TOK_MAX) return n;
    const size_t K = (size_t)ntok * (size_t)NU;
    const size_t CB = (size_t)xw::chunk_bound((int)K, NE);
    n.logits = (size_t)ntok * (size_t)NE * sizeof(float);
    n.bias = (size_t)NE * sizeof(float);
    n.ids = K * sizeof(int32_t);
    n.wts = K * sizeof(float);
    n.slots = K * sizeof(int32_t);
    n.count = (size_t)xw::C_N * sizeof(int32_t);
    n.cexp = CB * sizeof(int32_t);
    n.cs0 = CB * sizeof(int32_t);
    n.cn = CB * sizeof(int32_t);
    n.cp0 = CB * sizeof(int32_t);
    n.spad = K * sizeof(int32_t);
    n.spos = K * sizeof(int32_t);
    return n;
}

struct Extent {
    const void *base;
    size_t bytes;
};
// Remaining bytes from p to the end of the allocation containing it; 0 for null or out-of-table pointers.
inline size_t bytes_in(const Extent *ex, size_t n, const void *p) {
    const uintptr_t a = (uintptr_t)p;
    if (!a) return 0;
    for (size_t i = 0; i < n; ++i) {
        const uintptr_t b = (uintptr_t)ex[i].base;
        if (b && a >= b && a - b < ex[i].bytes) return ex[i].bytes - (size_t)(a - b);
    }
    return 0;
}
inline BufBytes caps_in(const Extent *ex, size_t n, const void *logits, const void *bias, const void *ids,
                        const void *wts, const void *slots, const xw::Plan &w) {
    BufBytes c{};
    c.logits = bytes_in(ex, n, logits);
    c.bias = bytes_in(ex, n, bias);
    c.ids = bytes_in(ex, n, ids);
    c.wts = bytes_in(ex, n, wts);
    c.slots = bytes_in(ex, n, slots);
    c.count = bytes_in(ex, n, w.count);
    c.cexp = bytes_in(ex, n, w.cexp);
    c.cs0 = bytes_in(ex, n, w.cs0);
    c.cn = bytes_in(ex, n, w.cn);
    c.cp0 = bytes_in(ex, n, w.cp0);
    c.spad = bytes_in(ex, n, w.spad);
    c.spos = bytes_in(ex, n, w.spos);
    return c;
}

struct Check {
    const char *what = nullptr;           // null: valid
    const char *a = nullptr, *b = nullptr; // buffer(s) involved
    size_t have = 0, need = 0;             // short buffer: capacity vs needed bytes
};
inline constexpr const char *SHORT_MSG = "buffer shorter than the launch needs";

inline Check launch_check(const float *logits, const float *bias, int ne, int nu, int ntok, const int32_t *ids,
                          const float *wts, const int32_t *slots, const xw::Plan &w, const BufBytes &cap,
                          int chunk_m = CH) {
    Check c{};
    if (ne != NE) { c.what = "unsupported expert count (requires E == 128)"; return c; }
    if (nu != NU) { c.what = "unsupported top-k count (requires K == 8)"; return c; }
    if (ntok < 1 || ntok > TOK_MAX) { c.what = "token count out of range (requires 1 <= M <= 32)"; return c; }
    if (chunk_m != CH) { c.what = "unsupported chunk size (requires chunk_m == 8)"; return c; }
    const BufBytes n = need_bytes(ntok);
    struct R {
        const char *name;
        const void *p;
        size_t need, cap;
        bool out, opt;
    };
    const R r[] = {
        {"logits", logits, n.logits, cap.logits, false, false},
        {"bias", bias, n.bias, cap.bias, false, true},
        {"ids", ids, n.ids, cap.ids, true, false},
        {"wts", wts, n.wts, cap.wts, true, false},
        {"slots", slots, n.slots, cap.slots, true, false},
        {"count", w.count, n.count, cap.count, true, false},
        {"cexp", w.cexp, n.cexp, cap.cexp, true, false},
        {"cs0", w.cs0, n.cs0, cap.cs0, true, false},
        {"cn", w.cn, n.cn, cap.cn, true, false},
        {"cp0", w.cp0, n.cp0, cap.cp0, true, false},
        {"spad", w.spad, n.spad, cap.spad, true, false},
        {"spos", w.spos, n.spos, cap.spos, true, false},
    };
    constexpr size_t NR = sizeof r / sizeof r[0];
    for (size_t i = 0; i < NR; ++i) {
        const uintptr_t p = (uintptr_t)r[i].p;
        if (!p) {
            if (r[i].opt) continue;
            c.what = "null buffer";
            c.a = r[i].name;
            return c;
        }
        if (p % 4u != 0u) {
            c.what = "buffer not 4-byte aligned";
            c.a = r[i].name;
            return c;
        }
        if (p > UINTPTR_MAX - r[i].need) {
            c.what = "buffer address range wraps";
            c.a = r[i].name;
            return c;
        }
        if (r[i].cap < r[i].need) {
            c.what = SHORT_MSG;
            c.a = r[i].name;
            c.have = r[i].cap;
            c.need = r[i].need;
            return c;
        }
    }
    for (size_t i = 0; i < NR; ++i) {
        for (size_t j = i + 1; j < NR; ++j) {
            if (!r[i].p || !r[j].p || (!r[i].out && !r[j].out)) continue; // read-only inputs may share memory
            const uintptr_t a0 = (uintptr_t)r[i].p, a1 = a0 + r[i].need;
            const uintptr_t b0 = (uintptr_t)r[j].p, b1 = b0 + r[j].need;
            if (a0 < b1 && b0 < a1) {
                c.what = "overlapping buffers";
                c.a = r[i].name;
                c.b = r[j].name;
                return c;
            }
        }
    }
    return c;
}

inline std::string check_text(const Check &c) {
    std::string s = c.what ? c.what : "ok";
    if (c.a) s += std::string(": ") + c.a;
    if (c.b) s += std::string(" and ") + c.b;
    if (c.need) s += " (" + std::to_string(c.have) + " of " + std::to_string(c.need) + " bytes)";
    return s;
}

// Pure host reference matching ops::moe_route_sg + moe_group + xw::plan_wide (strictly validated; uses std::exp on host).
inline void reference_route_plan_wide(const float *logits, const float *bias, int ne, int nu, float wscale,
                                      int32_t *ids, float *wts, int ntok, int32_t *slots, const xw::Plan &w,
                                      const BufBytes &caps, int chunk_m = CH) {
    const Check chk = launch_check(logits, bias, ne, nu, ntok, ids, wts, slots, w, caps, chunk_m);
    if (chk.what) throw std::runtime_error("moe_route_plan_wide(ref): " + check_text(chk));
    const int K = ntok * NU;
    int ecount[NE] = {};
    for (int t = 0; t < ntok; ++t) {
        float p[SGL][PER], sel[SGL][PER];
        for (int lane = 0; lane < SGL; ++lane) {
            for (int u = 0; u < PER; ++u) {
                const int e = lane + SGL * u;
                p[lane][u] = 1.0f / (1.0f + std::exp(-logits[(size_t)t * NE + e]));
                sel[lane][u] = bias ? p[lane][u] + bias[e] : p[lane][u];
            }
        }
        int pick[NU];
        for (int k = 0; k < NU; ++k) {
            float lm[SGL];
            int le[SGL];
            for (int lane = 0; lane < SGL; ++lane) {
                lm[lane] = sel[lane][0];
                int lu = 0;
                for (int u = 1; u < PER; ++u)
                    if (sel[lane][u] > lm[lane]) { lm[lane] = sel[lane][u]; lu = u; }
                le[lane] = lane + SGL * lu;
            }
            float m = lm[0];
            for (int lane = 1; lane < SGL; ++lane) {
                const bool na = m != m, nb = lm[lane] != lm[lane];
                m = na ? lm[lane] : (nb ? m : (m < lm[lane] ? lm[lane] : m));
            }
            int b = ro::NONE;
            for (int lane = 0; lane < SGL; ++lane) {
                const int cand = (lm[lane] == m) ? le[lane] : ro::NONE;
                if (cand < b) b = cand;
            }
            for (int lane = 0; lane < SGL; ++lane)
                for (int u = 0; u < PER; ++u)
                    if (lane + SGL * u == b) sel[lane][u] = -INFINITY;
            pick[k] = b;
        }
        float wt[NU];
        for (int k = 0; k < NU; ++k) {
            const int b = pick[k], bu = b / SGL, bl = b % SGL;
            float pv = p[bl][0];
            for (int u = 1; u < PER; ++u)
                if (u == bu) pv = p[bl][u];
            wt[k] = pv;
        }
        float s = 0.0f;
        for (int k = 0; k < NU; ++k) {
            const size_t idx = (size_t)t * NU + k;
            ids[idx] = pick[k];
            if (xw::id_valid(pick[k], NE)) ++ecount[pick[k]];
            s += wt[k];
        }
        s = s * 1.0f + 1e-20f;
        for (int k = 0; k < NU; ++k) wts[(size_t)t * NU + k] = (wt[k] / s) * wscale;
    }
    for (int s = 0; s < K; ++s) xw::plan_invalid(w, ids, s, NE);
    int start = 0, c0 = 0, p0 = 0;
    for (int e = 0; e < NE; ++e) {
        const int cnt = ecount[e];
        const int nch = xw::chunks_of(cnt);
        const int npd = xw::padded_of(cnt);
        if (cnt > 0) {
            int r = 0;
            for (int s = 0; s < K; ++s)
                if (ids[s] == e) slots[start + r++] = s;
            xw::plan_expert(w, e, cnt, start, c0, p0, slots);
        }
        start += cnt;
        c0 += nch;
        p0 += npd;
    }
    w.count[xw::C_CHUNKS] = c0;
    w.count[xw::C_VALID] = start;
    w.count[xw::C_PADDED] = p0;
}
} // namespace ink::mrpw

#ifndef INK_ROUTE_PLAN_WIDE_HOST_ONLY
#include "moe_group.hpp"
#include <vector>

namespace ink::mrpw {
static_assert(SGL == SG, "mrpw: sub-group size must match ink::SG");

// Named functor for IGC shader dump inspection (RoutePlanWideK: grf_size<128>, reqd_sub_group_size(16), 4,128 B SLM).
struct RoutePlanWideK {
    const float *logits;
    const float *bias;
    float wscale;
    int ntok;
    int32_t *ids;
    float *wts;
    int32_t *slots;
    xw::Plan w;
    sycl::local_accessor<uint8_t, 1> bytes;    // [128 * 32] = 4,096 B
    sycl::local_accessor<uint32_t, 1> sg_sums; // [8]        =    32 B

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<GRF>};
    }

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        auto grp = it.get_group();
        const int t = (int)sg.get_group_linear_id();
        const int lane = (int)sg.get_local_linear_id();

        // ---- Phase 1: per-token top-8 routing (1 SG per token, t = 0..31) ----
        uint32_t mlo = 0u, mhi = 0u;
        if (t < ntok) {
            float p[PER], sel[PER], lg[PER], bs[PER];
            INK_MRPW_UNROLL
            for (int u = 0; u < PER; ++u) {
                const int e = lane + SGL * u;
                lg[u] = logits[(size_t)t * NE + e];
                bs[u] = bias ? bias[e] : 0.0f;
            }
            INK_MRPW_UNROLL
            for (int u = 0; u < PER; ++u) {
                p[u] = 1.0f / (1.0f + sycl::exp(-lg[u]));
                sel[u] = bias ? p[u] + bs[u] : p[u];
            }
            ro::LaneQ qq;
            ro::build(qq, sel, p, lane);
            const float p0 = p[0];
            float wt[NU];
            int mine = 0;
            INK_MRPW_UNROLL
            for (int k = 0; k < NU; ++k) {
                const float lm = ro::head_v(qq);
                const int le = ro::head_e(qq, lane);
                const float m = sycl::reduce_over_group(sg, lm, sycl::maximum<float>());
                const int b = sycl::reduce_over_group(sg, lm == m ? le : ro::NONE, sycl::minimum<int>());
                wt[k] = sycl::select_from_group(sg, ro::wsrc(qq, b, p0), b % SGL);
                const bool win = (le == b);
                ro::pop(qq, win);
                mine = (lane == k) ? b : mine;
                mask_add(mlo, mhi, win, b, k);
            }
            const float s = ro::wsum(wt);
            float wm = 0.0f;
            INK_MRPW_UNROLL
            for (int k = 0; k < NU; ++k) wm = (lane == k) ? wt[k] : wm;
            if (lane < NU) {
                const size_t slot_idx = (size_t)t * NU + lane;
                ids[slot_idx] = mine;
                wts[slot_idx] = ro::wnorm(wm, s, wscale);
                if (!xw::id_valid(mine, NE)) {
                    w.spad[slot_idx] = -1;
                    w.spos[slot_idx] = -1;
                }
            }
        }

        // Every work-item writes its 8 distinct SLM byte locations (idle sub-groups t >= ntok write zeros).
        INK_MRPW_UNROLL
        for (int u = 0; u < PER; ++u) bytes[mask_at(lane + SGL * u, t)] = (uint8_t)mask_byte(mlo, mhi, u);

        // Barrier 1: all 512 work-items; all 4,096 pick bytes are now visible.
        sycl::group_barrier(grp);

        // ---- Phase 2: 128-expert count + packed inclusive sub-group scan (SGs 0..7) ----
        uint32_t mw[MASK_WORDS] = {};
        int cnt = 0, nch = 0, npd = 0;
        uint32_t scan = 0u;
        if (t < EXPERT_SGS) {
            const int e = t * SGL + lane;
            const int nwords = (ntok + 3) >> 2;
            INK_MRPW_UNROLL
            for (int j = 0; j < MASK_WORDS; ++j) {
                const uint32_t v = (j < nwords) ? mask_u32(bytes, e, j) : 0u;
                mw[j] = v;
                cnt += (int)sycl::popcount(v);
            }
            nch = xw::chunks_of(cnt);
            npd = xw::padded_of(cnt);
            scan = sycl::inclusive_scan_over_group(sg, pack_counts(cnt, nch, npd), sycl::plus<uint32_t>());
            if (lane == SGL - 1) sg_sums[t] = scan;
        }

        // Barrier 2: all 512 work-items; sg_sums[0..7] are now visible. No barrier follows.
        sycl::group_barrier(grp);
        if (t >= EXPERT_SGS) return;

        // ---- Phase 3: prefix combine, chunk table emission, and pure integer ctz slot scatter ----
        const int e = t * SGL + lane;
        uint32_t prefix = scan;
        for (int j = 0; j < t; ++j) prefix += sg_sums[j]; // sub-group-uniform loop (0..7 iterations)

        if (t == EXPERT_SGS - 1 && lane == SGL - 1) {
            w.count[xw::C_CHUNKS] = unpack_nch(prefix);
            w.count[xw::C_VALID] = unpack_cnt(prefix);
            w.count[xw::C_PADDED] = unpack_npd(prefix);
        }
        if (cnt == 0) return;

        const int start = unpack_cnt(prefix) - cnt;
        const int c0 = unpack_nch(prefix) - nch;
        const int p0 = unpack_npd(prefix) - npd;

        for (int j = 0; j < nch; ++j) {
            const int rem = cnt - j * CH;
            w.cexp[c0 + j] = e;
            w.cs0[c0 + j] = start + j * CH;
            w.cn[c0 + j] = rem < CH ? rem : CH;
            w.cp0[c0 + j] = p0 + j * CH;
        }

        int r = 0;
        INK_MRPW_UNROLL
        for (int j = 0; j < MASK_WORDS; ++j) {
            uint32_t m = mw[j];
            const int base_s = j * 32;
            while (m) {
                const int s = base_s + (int)sycl::ctz(m);
                slots[start + r] = s;
                w.spad[s] = p0 + r;
                w.spos[s] = start + r;
                ++r;
                m &= m - 1u;
            }
        }
    }
};

// Derive actual live byte capacities from Device::owned_rem (O(log N), always consistent with live allocations;
// returns 0 for null, host, released, or foreign pointers).
inline BufBytes device_caps(const Device &d, const float *logits, const float *bias, const int32_t *ids,
                            const float *wts, const int32_t *slots, const xw::Plan &w) {
    BufBytes c{};
    c.logits = d.owned_rem(logits);
    c.bias = d.owned_rem(bias);
    c.ids = d.owned_rem(ids);
    c.wts = d.owned_rem(wts);
    c.slots = d.owned_rem(slots);
    c.count = d.owned_rem(w.count);
    c.cexp = d.owned_rem(w.cexp);
    c.cs0 = d.owned_rem(w.cs0);
    c.cn = d.owned_rem(w.cn);
    c.cp0 = d.owned_rem(w.cp0);
    c.spad = d.owned_rem(w.spad);
    c.spos = d.owned_rem(w.spos);
    return c;
}

// Fail-closed USM device+context binding check: every non-null buffer must be a device or shared USM allocation
// belonging to BOTH q.get_context() and q.get_device() (rejects host pointers, unknown pointers, and foreign devices).
inline void verify_usm_device(const sycl::queue &q, const float *logits, const float *bias, const int32_t *ids,
                              const float *wts, const int32_t *slots, const xw::Plan &w) {
    const sycl::context ctx = q.get_context();
    const sycl::device dev = q.get_device();
    const struct {
        const char *name;
        const void *p;
    } r[] = {
        {"logits", logits}, {"bias", bias}, {"ids", ids}, {"wts", wts}, {"slots", slots}, {"count", w.count},
        {"cexp", w.cexp},   {"cs0", w.cs0}, {"cn", w.cn}, {"cp0", w.cp0}, {"spad", w.spad}, {"spos", w.spos},
    };
    for (const auto &x : r) {
        if (!x.p) continue;
        const sycl::usm::alloc kind = sycl::get_pointer_type(x.p, ctx);
        if (kind != sycl::usm::alloc::device && kind != sycl::usm::alloc::shared)
            throw std::runtime_error(std::string("moe_route_plan_wide: ") + x.name +
                                     " is not a device/shared USM allocation in the launch context");
        if (sycl::get_pointer_device(x.p, ctx) != dev)
            throw std::runtime_error(std::string("moe_route_plan_wide: ") + x.name +
                                     " is bound to a different SYCL device than the launch queue");
    }
}

// Fail-closed checked dispatcher bound directly to live Device ownership at submission time.
// On every call, immediately before q.submit():
//   1. Verifies q and d.q match d.ctx and d.dev.
//   2. Queries live remaining allocation bytes via Device::owned_rem (rejecting host, null, foreign, or released pointers).
//   3. Optionally narrows extents with sub_caps via min_caps (caller can never overstate past owned_rem).
//   4. Runs full launch_check (domain E=128, K=8, 1<=M<=32, chunk_m=8, alignment, wrap, byte extents, disjointness).
//   5. Runs verify_usm_device (every non-null buffer is device/shared USM bound to q's context and device).
// No stale/reusable plan or unchecked public launcher exists.
//
// Engine wiring note: this kernel matches ro::moe_route_opt / ops::moe_route_sg (sub-group routing, route_sg == true)
// bit-for-bit on every input (including all-NaN tokens -> pick=128, weight from lane 0 p[0]). Engine integration MUST
// gate replacement on route_sg (do NOT replace legacy work-group ops::moe_route, whose all-NaN pick=128 path reads
// pl[128] out of bounds and has no defined reference weight).
inline sycl::event moe_route_plan_wide(const Device &d, sycl::queue &q, const float *logits, const float *bias, int ne,
                                       int nu, float wscale, int32_t *ids, float *wts, int ntok, int32_t *slots,
                                       xw::Plan w, const BufBytes *sub_caps = nullptr, int chunk_m = CH) {
    if (d.q.get_context() != d.ctx || d.q.get_device() != d.dev)
        throw std::runtime_error("moe_route_plan_wide: Device queue does not match Device context/device");
    if (q.get_context() != d.ctx || q.get_device() != d.dev)
        throw std::runtime_error("moe_route_plan_wide: launch queue does not match Device context/device");
    const BufBytes actual = device_caps(d, logits, bias, ids, wts, slots, w);
    const BufBytes eff = sub_caps ? min_caps(actual, *sub_caps) : actual;
    const Check c = launch_check(logits, bias, ne, nu, ntok, ids, wts, slots, w, eff, chunk_m);
    if (c.what) throw std::runtime_error("moe_route_plan_wide: " + check_text(c));
    verify_usm_device(q, logits, bias, ids, wts, slots, w);
    return q.submit([&](sycl::handler &h) {
        sycl::local_accessor<uint8_t, 1> bytes(SLM_BYTES, h);
        sycl::local_accessor<uint32_t, 1> sg_sums(EXPERT_SGS, h);
        h.parallel_for(sycl::nd_range<1>(sycl::range<1>(WG), sycl::range<1>(WG)),
                       RoutePlanWideK{logits, bias, wscale, ntok, ids, wts, slots, w, bytes, sg_sums});
    });
}
inline sycl::event moe_route_plan_wide(Device &d, const float *logits, const float *bias, int ne, int nu, float wscale,
                                       int32_t *ids, float *wts, int ntok, int32_t *slots, xw::Plan w,
                                       const BufBytes *sub_caps = nullptr, int chunk_m = CH) {
    return moe_route_plan_wide(d, d.q, logits, bias, ne, nu, wscale, ids, wts, ntok, slots, w, sub_caps, chunk_m);
}
} // namespace ink::mrpw
#endif // INK_ROUTE_PLAN_WIDE_HOST_ONLY

#undef INK_MRPW_UNROLL
