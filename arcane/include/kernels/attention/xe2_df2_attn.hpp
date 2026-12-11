#pragma once
// shared/xe2_df2_attn.hpp — fast DFlash-2 block attention for Xe2 (Arc Pro B70). Namespace b70::df2_attn.
//
// One verify block of up to SLOTS_MAX = 8 query slots (anchor + 7 mask slots) attends over a sliding-window FP16 KV ring
// plus the block's own F32 K/V rows. Head dim HD = 128; G query heads share one KV head (Qwen4 DFlash-2: HQ 16 / HKV 2,
// G = 8; Inkling-2-Mini DFlash-2: HQ 32 / HKV 8, G = 4). Everything model-specific is a runtime stride in Geom, so the
// same kernels serve b70-engine/src/models/qwen4_dflash2.hpp now and the unified inkling2_graph.hpp later.
//
// Work split (clean-room; the geometry follows the lab's Inkling Win #61C-3 short-context study):
//   work-group = 128 lanes = 8 SG16s, RH = 8 query rows (one softmax sub-group per row), CH keys per chunk.
//   Q.K:   DK = 128 / CH sub-groups share one 16-key group, each folds HD / DK dims, so a chunk of CH = 32 keys keeps all
//          8 sub-groups busy (the old CH = 128, one-key-per-lane layout idles half of them at nk ~ 70). Q is read straight
//          from global memory (L1) into registers: no Q staging SLM, no running-state SLM in the single-chunk kernel.
//   soft:  sub-group r owns row r: folds the DK partial scores, max / exp / sum over SG16. Running max / sum live in
//          that sub-group's registers across chunks (MULTI), only the per-chunk rescale factor goes through SLM.
//   P.V:   lane = output dim; ascending key order; the block's V rows come from F32, cached keys from the ring.
//   SLM:   4,096 B scores + 96 B (rescale, sum, max per row). Barriers: 2 per chunk (+1 between chunks when MULTI).
//   nch == 1: the combine is folded in and the kernel writes the final attention row; nch > 1: per-chunk O / M / L go
//   to pO / pM / pL and CombK merges them (same expressions as the engine's AttnCombK).
//
// Numerics: F32 throughout, explicit sycl::fma, exp / max / sum exactly as AttnFusedK except the Q.K dot is summed as
// DK partial chains ((p0 + p1) + (p2 + p3)) and the online softmax steps every CH keys. Drafter only: the target verify
// is what fixes output identity, so these bits move acceptance, never the emitted tokens.
//
// Kernel rules: grf_size<128>, SG16, all private arrays indexed by unrolled compile-time loops, no depends_on, no
// reinterpret_cast (vector loads go through sycl::vec::load on a decorated global multi_ptr), no pointer arithmetic on
// possibly-null pointers (pO / pM / pL / out are only offset on the path that writes them).

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace b70::df2_attn {

inline constexpr int SG = 16;         // sub-group width
inline constexpr int HD = 128;        // head dim
inline constexpr int WG = HD;         // lanes per work-group (P.V: one lane per output dim)
inline constexpr int NSG = WG / SG;   // 8 sub-groups
inline constexpr int RH = NSG;        // query rows per work-group: one softmax sub-group per row
inline constexpr int SLOTS_MAX = 8;   // verify block rows
inline constexpr int SCORE_FLOATS = WG * RH;            // DK * RH * CH == 1,024 for every CH
inline constexpr int SLM_FLOATS = SCORE_FLOATS + 3 * RH;  // + rescale f, running sum l, running max m per row

// Runtime geometry of one launch. Row rg (0 .. nrh * RH) of a KV head kvh is query slot rg / G, head kvh * G + rg % G.
struct Geom {
    const float* q = nullptr;        // [slot][q_ld] (normed + roped, unscaled); head h at h * HD
    int q_ld = 0;
    const float* kb = nullptr;       // block K rows: kb[t * kv_ld + kvh * HD + d], t = j - nctx
    const float* vb = nullptr;       // block V rows: vb[t * kv_ld + kvh * HD + d]
    int kv_ld = 0;
    const sycl::half* K = nullptr;   // ring K: K[((lo + j) & km) * kd + kvh * HD + d]
    const sycl::half* V = nullptr;
    int kd = 0;
    int km = 0;
    int P0 = 0;                      // absolute position of slot 0
    int win = 0;                     // sliding window: cached key at kp is masked for slot s when P0 + s - kp >= win
    int lo = 0;                      // absolute position of key 0
    int nctx = 0;                    // cached keys; keys nctx .. nk-1 are the block's own rows
    int nk = 0;
    int span = 0;                    // keys per work-group (multiple of the kernel's CH)
    int nch = 0;                     // spans per KV head
    int nrh = 0;                     // row groups of RH rows per KV head
    int rows = 0;                    // logical query rows per KV head (<= nrh * RH; guards padded rows when G < RH)
    int nr = 0;                      // pO / pM / pL rows per KV head (>= rows)
    int nch_ld = 0;                  // pO / pM / pL span stride (>= nch)
    float scale = 0.0f;
    float* pO = nullptr;             // [hkv][nr][nch_ld][HD]   (nch > 1)
    float* pM = nullptr;             // [hkv][nr][nch_ld]
    float* pL = nullptr;
    float* out = nullptr;            // [slot][out_ld], head h at h * HD (nch == 1, and CombK)
    int out_ld = 0;
};

#define B70_DF2A_KERNEL_PROPS                                                                 \
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {                        \
        return sycl::ext::oneapi::experimental::properties{                                  \
            sycl::ext::intel::experimental::grf_size<128>,                                    \
            sycl::ext::oneapi::experimental::sub_group_size<SG>};                            \
    }

// CH: keys per chunk (32 | 64 | 128). G: query heads per KV head (RH % G == 0 or G % RH == 0). CAUSAL: block key t is
// masked for slot s when t > s (Qwen4 DFlash-2); false = the whole block is visible (Inkling DFlash-2). MULTI: the
// work-group walks span / CH chunks with an online softmax; false = span == CH (one chunk, no running state).
template <int CH, int G, bool CAUSAL, bool MULTI>
struct SpanK {
    static constexpr int DK = WG / CH;        // sub-groups per 16-key group (dimension split of the Q.K dot)
    static constexpr int DPS = HD / DK;       // dims per sub-group
    static constexpr int KPL = CH / SG;       // keys per lane in the softmax sweep
    // Q.K loop unroll: CH = 64 fully unrolled hoists every K / Q load and spills ~13 GRF at 128; CH = 128 full vs 2 measured
    // within 1-2 % (Wave-8N A/B), so CH = 32 / 128 unroll fully.
    static constexpr int QK_UNROLL = (CH == 64) ? 2 : DPS / SG;
    static_assert(CH == 32 || CH == 64 || CH == 128, "df2_attn::SpanK: CH must be 32, 64 or 128");
    static_assert(DK * CH == WG && DPS % SG == 0 && (CH / SG) * DK == NSG, "df2_attn::SpanK: lane geometry");
    static_assert(G >= 1 && (RH % G == 0 || G % RH == 0), "df2_attn::SpanK: G must tile RH");

    Geom g;
    sycl::local_accessor<float, 1> slm;   // [SLM_FLOATS]
    B70_DF2A_KERNEL_PROPS

    void operator()(sycl::nd_item<1> it) const {
        const int gi = static_cast<int>(it.get_group(0));
        const int rh = gi % g.nrh;
        const int tmp = gi / g.nrh;
        const int kvh = tmp / g.nch;
        const int c = tmp % g.nch;
        const int r_base = rh * RH;
        const int li = static_cast<int>(it.get_local_id(0));
        const auto sg = it.get_sub_group();
        const int sgi = static_cast<int>(sg.get_group_linear_id());
        const int ln = static_cast<int>(sg.get_local_linear_id());
        const int kg = sgi / DK;          // 16-key group of this sub-group in the Q.K phase
        const int ds = sgi % DK;          // dimension slice of this sub-group in the Q.K phase

        float* ps = &slm[0];
        float* fs = ps + SCORE_FLOATS;    // per-row rescale of the running output (MULTI)
        float* ls = fs + RH;              // per-row softmax sum
        float* ms = ls + RH;              // per-row running max

        float acc[RH];
#pragma unroll
        for (int r = 0; r < RH; ++r) acc[r] = 0.0f;
        float m_run = -INFINITY;   // row sgi, uniform across the sub-group
        float l_run = 0.0f;

        const int j0 = c * g.span;
        const int j1 = sycl::min(g.nk, j0 + g.span);
        for (int sb = j0; sb < j1; sb += CH) {
            const int nkc = sycl::min(CH, j1 - sb);
            if constexpr (MULTI) {
                if (sb != j0) it.barrier(sycl::access::fence_space::local_space);   // previous P.V done with ps
            }

            {   // ---- Q.K: key kk of the chunk, dims [ds * DPS, (ds + 1) * DPS), all RH rows ----
                const int kk = kg * SG + ln;
                const int j = sb + sycl::min(kk, nkc - 1);
                const bool cache = j < g.nctx;
                float sv[RH];
#pragma unroll
                for (int r = 0; r < RH; ++r) sv[r] = 0.0f;
#pragma unroll QK_UNROLL
                for (int i = 0; i < DPS / SG; ++i) {
                    const int d0 = ds * DPS + i * SG;
                    float kv[SG];
                    if (cache) {
                        const size_t off = static_cast<size_t>((g.lo + j) & g.km) * static_cast<size_t>(g.kd) +
                                           static_cast<size_t>(kvh * HD + d0);
                        const auto mp = sycl::address_space_cast<sycl::access::address_space::global_space,
                                                                 sycl::access::decorated::no>(g.K + off);
                        sycl::vec<sycl::half, 8> h0, h1;
                        h0.load(0, mp);
                        h1.load(1, mp);
#pragma unroll
                        for (int w = 0; w < 8; ++w) {
                            kv[w] = static_cast<float>(h0[w]);
                            kv[8 + w] = static_cast<float>(h1[w]);
                        }
                    } else {
                        const float* kf = g.kb + static_cast<size_t>(j - g.nctx) * static_cast<size_t>(g.kv_ld) +
                                          static_cast<size_t>(kvh * HD + d0);
#pragma unroll
                        for (int w = 0; w < SG; ++w) kv[w] = kf[w];
                    }
                    float qv[RH];
#pragma unroll
                    for (int r = 0; r < RH; ++r) {
                        const int rg = r_base + r;   // slot rg / G, head kvh * G + rg % G (work-group uniform)
                        qv[r] = (rg < g.rows)
                            ? (g.q[static_cast<size_t>(rg / G) * static_cast<size_t>(g.q_ld) +
                                   static_cast<size_t>((kvh * G + rg % G) * HD + d0 + ln)] * g.scale)
                            : 0.0f;
                    }
#pragma unroll
                    for (int u = 0; u < SG; ++u) {
#pragma unroll
                        for (int r = 0; r < RH; ++r) {
                            const float q_val = sycl::select_from_group(sg, qv[r], static_cast<uint32_t>(u));
                            sv[r] = sycl::fma(q_val, kv[u], sv[r]);
                        }
                    }
                }
                const bool valid = kk < nkc;
                const int jr = sb + kk;
                const bool is_cached = valid && jr < g.nctx;
                const int64_t kp = is_cached ? (static_cast<int64_t>(g.lo) + jr) : 0;
                const int tb = (valid && !is_cached) ? (jr - g.nctx) : 0;
                const float mv = (ds == 0) ? -INFINITY : 0.0f;
#pragma unroll
                for (int r = 0; r < RH; ++r) {
                    const int s = (r_base + r) / G;
                    const bool swa = is_cached && (static_cast<int64_t>(g.P0) + s - kp >= static_cast<int64_t>(g.win));
                    const bool causal = CAUSAL && valid && !is_cached && tb > s;
                    ps[(ds * RH + r) * CH + kk] = (valid && !swa && !causal) ? sv[r] : mv;
                }
            }
            it.barrier(sycl::access::fence_space::local_space);

            {   // ---- softmax of row sgi over this chunk (fold the DK partial dots first) ----
                const int r = sgi;
                float s_reg[KPL];
                float m = -INFINITY;
#pragma unroll
                for (int t = 0; t < KPL; ++t) {
                    const int i = ln + t * SG;
                    float val = ps[r * CH + i];
                    if constexpr (DK == 2) {
                        val = val + ps[(RH + r) * CH + i];
                    } else if constexpr (DK == 4) {
                        const float s01 = val + ps[(RH + r) * CH + i];
                        const float s23 = ps[(2 * RH + r) * CH + i] + ps[(3 * RH + r) * CH + i];
                        val = s01 + s23;
                    }
                    s_reg[t] = val;
                    m = sycl::max(m, val);
                }
                m = sycl::reduce_over_group(sg, m, sycl::maximum<float>());
                const float mo = m_run;
                const float mn = sycl::max(mo, m);
                float su = 0.0f;
#pragma unroll
                for (int t = 0; t < KPL; ++t) {
                    const float pv = (mn > -INFINITY) ? sycl::exp(s_reg[t] - mn) : 0.0f;
                    ps[r * CH + ln + t * SG] = pv;
                    su += pv;
                }
                su = sycl::reduce_over_group(sg, su, sycl::plus<float>());
                const float f = (mo > -INFINITY && mn > -INFINITY) ? sycl::exp(mo - mn) : 0.0f;
                l_run = l_run * f + su;
                m_run = mn;
                if (ln == 0) {
                    fs[r] = f;
                    ls[r] = l_run;
                    ms[r] = m_run;
                }
            }
            it.barrier(sycl::access::fence_space::local_space);

            // ---- P.V: lane li = output dim, ascending keys ----
            if constexpr (MULTI) {
#pragma unroll
                for (int r = 0; r < RH; ++r) acc[r] *= fs[r];
            }
            const size_t kvo = static_cast<size_t>(kvh * HD + li);
            for (int k0 = 0; k0 < nkc; k0 += SG) {
                float pv[RH];
#pragma unroll
                for (int r = 0; r < RH; ++r) pv[r] = ps[r * CH + k0 + ln];
                const int jb = sb + k0;
                if (k0 + SG <= nkc && jb + SG <= g.nctx) {   // whole 16-key block from the ring
#pragma unroll
                    for (int u = 0; u < SG; ++u) {
                        const float vv = static_cast<float>(
                            g.V[static_cast<size_t>((g.lo + jb + u) & g.km) * static_cast<size_t>(g.kd) + kvo]);
#pragma unroll
                        for (int r = 0; r < RH; ++r)
                            acc[r] = sycl::fma(sycl::select_from_group(sg, pv[r], static_cast<uint32_t>(u)), vv, acc[r]);
                    }
                } else {
                    const int bl = sycl::min(SG, nkc - k0);
#pragma unroll 4
                    for (int u = 0; u < bl; ++u) {
                        const int j = jb + u;
                        const float vv = (j < g.nctx)
                            ? static_cast<float>(g.V[static_cast<size_t>((g.lo + j) & g.km) * static_cast<size_t>(g.kd) + kvo])
                            : g.vb[static_cast<size_t>(j - g.nctx) * static_cast<size_t>(g.kv_ld) + kvo];
#pragma unroll
                        for (int r = 0; r < RH; ++r)
                            acc[r] = sycl::fma(sycl::select_from_group(sg, pv[r], static_cast<uint32_t>(u)), vv, acc[r]);
                    }
                }
            }
        }

        if (g.nch == 1) {   // CombK over one span, from registers (same expressions as CombK / AttnCombK)
#pragma unroll
            for (int r = 0; r < RH; ++r) {
                const int rg = r_base + r;
                if (rg >= g.rows) continue;
                const float m = ms[r];
                float mx = -INFINITY;
                mx = sycl::max(mx, m);
                float su = 0.0f;
                float ov = 0.0f;
                const float f = (m > -INFINITY && mx > -INFINITY) ? sycl::exp(m - mx) : 0.0f;
                su += ls[r] * f;
                ov += acc[r] * f;
                g.out[static_cast<size_t>(rg / G) * static_cast<size_t>(g.out_ld) +
                      static_cast<size_t>(kvh * G + (rg % G)) * HD + static_cast<size_t>(li)] = (su > 0.0f) ? (ov / su) : 0.0f;
            }
            return;
        }
        const size_t row0 = static_cast<size_t>(kvh) * static_cast<size_t>(g.nr) + static_cast<size_t>(r_base);
#pragma unroll
        for (int r = 0; r < RH; ++r) {
            if (r_base + r >= g.rows) continue;
            g.pO[((row0 + r) * static_cast<size_t>(g.nch_ld) + static_cast<size_t>(c)) * HD + static_cast<size_t>(li)] = acc[r];
        }
        if (li < RH && r_base + li < g.rows) {
            const size_t o = (row0 + static_cast<size_t>(li)) * static_cast<size_t>(g.nch_ld) + static_cast<size_t>(c);
            g.pM[o] = ms[li];
            g.pL[o] = ls[li];
        }
    }
};

// Merge nch spans per (kv head, row) into out (grid: hkv * rows_cov groups of HD). Expressions = the engine's AttnCombK.
template <int G>
struct CombK {
    Geom g;
    int rows_cov;
    B70_DF2A_KERNEL_PROPS
    void operator()(sycl::nd_item<1> it) const {
        const int gi = static_cast<int>(it.get_group(0));
        const int kvh = gi / rows_cov;
        const int rg = gi % rows_cov;
        const int dd = static_cast<int>(it.get_local_id(0));
        const size_t base = (static_cast<size_t>(kvh) * static_cast<size_t>(g.nr) + static_cast<size_t>(rg)) *
                            static_cast<size_t>(g.nch_ld);
        float mx = -INFINITY;
        for (int cc = 0; cc < g.nch; ++cc) mx = sycl::max(mx, g.pM[base + static_cast<size_t>(cc)]);
        float su = 0.0f;
        float ov = 0.0f;
        for (int cc = 0; cc < g.nch; ++cc) {
            const float m = g.pM[base + static_cast<size_t>(cc)];
            const float f = (m > -INFINITY && mx > -INFINITY) ? sycl::exp(m - mx) : 0.0f;
            su += g.pL[base + static_cast<size_t>(cc)] * f;
            ov += g.pO[(base + static_cast<size_t>(cc)) * HD + static_cast<size_t>(dd)] * f;
        }
        g.out[static_cast<size_t>(rg / G) * static_cast<size_t>(g.out_ld) + static_cast<size_t>(kvh * G + (rg % G)) * HD +
              static_cast<size_t>(dd)] = (su > 0.0f) ? (ov / su) : 0.0f;
    }
};

#undef B70_DF2A_KERNEL_PROPS

// ---- host planning --------------------------------------------------------------------------------------------

struct Plan {
    int ch = 0;        // 32 | 64 | 128
    int span = 0;      // keys per work-group
    int nch = 0;       // spans per kv head
    bool multi = false;
};

// Chunk / span choice for nk keys with at most nch_cap spans. ch_force = 0 picks by nk (measured on B70, Qwen4
// DFlash-2, see notes/2026-12-06-inkling2-unification-plan.md): CH = 32 up to 128 keys, 64 above. Spans are whole
// chunks; when nk needs more than nch_cap chunks a work-group walks several (MULTI). span_target > 0 asks for spans of
// about that many keys (rounded up to whole chunks) instead of one chunk each.
//
// Exactness: with CH = 128 (DK = 1) every row's Q.K dot is one fma chain over d = 0 .. 127, the softmax steps every 128
// keys and P.V is one fma chain per span, i.e. the arithmetic of the engines' one-key-per-lane AttnSpanK / AttnFusedK.
// plan_for(nk, cap, 128) with their span cap gives their spans, so the outputs are bit-identical to them (measured:
// 0 ULP on Qwen4 DFlash-2, every P0 / n). CH = 32 / 64 re-associate the dot into DK partial chains: ~1e-6 relative.
inline Plan plan_for(int nk, int nch_cap, int ch_force = 0, int span_target = 0) {
    if (nk < 1) throw std::invalid_argument("b70::df2_attn::plan_for: nk must be >= 1");
    if (nch_cap < 1) throw std::invalid_argument("b70::df2_attn::plan_for: nch_cap must be >= 1");
    Plan p;
    p.ch = ch_force ? ch_force : (nk <= 128 ? 32 : 64);
    if (p.ch != 32 && p.ch != 64 && p.ch != 128) throw std::invalid_argument("b70::df2_attn::plan_for: CH must be 32, 64 or 128");
    const int64_t nk64 = static_cast<int64_t>(nk);
    const int64_t ch64 = static_cast<int64_t>(p.ch);
    const int64_t nchunks = (nk64 + ch64 - 1) / ch64;
    int64_t per = std::max<int64_t>(1, (nchunks + static_cast<int64_t>(nch_cap) - 1) / static_cast<int64_t>(nch_cap));
    if (span_target > 0) {
        const int64_t st_clamped = std::min<int64_t>(static_cast<int64_t>(span_target), nk64);
        per = std::max<int64_t>(per, (st_clamped + ch64 - 1) / ch64);
    }
    const int64_t span64 = per * ch64;
    if (span64 > static_cast<int64_t>(std::numeric_limits<int>::max()))
        throw std::overflow_error("b70::df2_attn::plan_for: span overflow");
    p.span = static_cast<int>(span64);
    p.nch = static_cast<int>((nk64 + span64 - 1) / span64);
    p.multi = per > 1;
    return p;
}

namespace detail {
template <class KT>
inline sycl::event submit_span(sycl::queue& q, const Geom& geo, size_t ngroups) {
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> slm(SLM_FLOATS, h);
        h.parallel_for(sycl::nd_range<1>(ngroups * WG, WG), KT{geo, slm});
    });
}
}  // namespace detail

// Launches SpanK (and CombK when plan.nch > 1) for hkv KV heads and rows_cov = nrh * RH rows per head. geo.span /
// geo.nch / geo.nrh are filled from the plan here; geo.out must be set; pO / pM / pL are only touched when nch > 1.
// ev_span / ev_comb receive the events (ev_comb is left untouched when no combine runs). Returns the launch count.
template <int G, bool CAUSAL>
inline int launch(sycl::queue& q, Geom geo, const Plan& plan, int hkv, int rows, sycl::event* ev_span = nullptr,
                  sycl::event* ev_comb = nullptr) {
    if (hkv < 1 || rows < 1 || geo.nk < 1) throw std::invalid_argument("b70::df2_attn::launch: empty grid");
    if ((plan.ch != 32 && plan.ch != 64 && plan.ch != 128) || plan.span < plan.ch || (plan.span % plan.ch) != 0 ||
        plan.nch != 1 + (geo.nk - 1) / plan.span || plan.multi != (plan.span > plan.ch)) {
        throw std::invalid_argument("b70::df2_attn::launch: plan does not match geo.nk");
    }
    if (plan.nch > 1 && !q.is_in_order()) {
        throw std::invalid_argument("b70::df2_attn::launch: multi-span combine requires an in-order queue");
    }
    geo.span = plan.span;
    geo.nch = plan.nch;
    geo.nrh = (rows + RH - 1) / RH;
    geo.rows = rows;
    if (plan.nch > 1 && (plan.nch > geo.nch_ld || rows > geo.nr || !geo.pO || !geo.pM || !geo.pL))
        throw std::invalid_argument("b70::df2_attn::launch: partial buffers too small for the plan");
    if (!geo.out) throw std::invalid_argument("b70::df2_attn::launch: no output");
    const size_t ngroups = static_cast<size_t>(hkv) * static_cast<size_t>(plan.nch) * static_cast<size_t>(geo.nrh);
    sycl::event e;
    if (plan.multi) {
        switch (plan.ch) {
            case 32: e = detail::submit_span<SpanK<32, G, CAUSAL, true>>(q, geo, ngroups); break;
            case 64: e = detail::submit_span<SpanK<64, G, CAUSAL, true>>(q, geo, ngroups); break;
            default: e = detail::submit_span<SpanK<128, G, CAUSAL, true>>(q, geo, ngroups); break;
        }
    } else {
        switch (plan.ch) {
            case 32: e = detail::submit_span<SpanK<32, G, CAUSAL, false>>(q, geo, ngroups); break;
            case 64: e = detail::submit_span<SpanK<64, G, CAUSAL, false>>(q, geo, ngroups); break;
            default: e = detail::submit_span<SpanK<128, G, CAUSAL, false>>(q, geo, ngroups); break;
        }
    }
    if (ev_span) *ev_span = e;
    if (plan.nch == 1) return 1;
    sycl::event ec = q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(hkv) * static_cast<size_t>(rows) * HD, HD),
                                    CombK<G>{geo, rows});
    if (ev_comb) *ev_comb = ec;
    return 2;
}

}  // namespace b70::df2_attn
