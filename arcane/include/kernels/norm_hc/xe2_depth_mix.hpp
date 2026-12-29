#pragma once
// shared/xe2_depth_mix.hpp — depth-wise residual mixing ("attention over depth"), its fused RMS norm + pack, the looped
// core's message controllers, and plain row RMS norms, for Xe2 (Arc Pro B70). Namespace b70::depth_mix.
//
// Clean-room shared port of the Inkling-2-Mini depth mixes (Mega-Win #62 `d2d1c7db82`; reference model
// src/models/inkling2.cpp mix() / control()): attn_res / ffn_res / output_res / loop res-query mixes and the loop
// controllers (rank-64 down, gain / forget). Any width n <= 256 * MV_MAX with n % 16 == 0, up to MIX_MAX states and
// NQ_MAX queries per launch, so other block-residual / looped models can use it.
//
// Exactness contract (the Win #62 values, bit for bit, at every step size; mac(a, b, c) = sycl::fma(a, b, c), or the
// rounded product then the add with -DINK_NO_FMA as the incumbent):
//  row sums ("the 256 sum"): thread l (0..255) of a 256-thread work-group owns elements l + 256 u (u ascending) and folds
//      them with mac from 0.0f; sub-group k = threads [16 k, 16 k + 16): x = x + xor(x, 8), 4, 2, 1; then t = 0.0f;
//      t += s_k for k = 0..15 (ops::wg_sum<256>).
//  mix of states st[0..ns) (Inkling: st[s] = blocks[nb - 1 - s], st[nb] = cur) with queries q_j:
//      inv_s = 1 / sqrt(sum(x_s^2) / n + 1e-6f); sc_sj = sum((x_s * inv_s) . q_j)  (both "the 256 sum");
//      scale = 1 / sqrt((float)n); mx = max_s sc * scale; p_s = exp(sc * scale - mx); sum = 0.0f; sum += p_s (s
//      ascending); p_s = p_s * (1 / sum); o_j[i] = mac over s ascending from 0.0f of (x_s[i] * inv_s) and p_s.
//      Optional norm: rs = 1 / sqrt(sum(o^2) / n + eps); y = (o * rs) * w_j (no weight: o * rs).
//  RMS norm rows: the same norm of a row x (Win #62 ops::rms_norm).
//  bf16 pack (optional, of the final value v): p1 = bf16_rne(v), p2 = bf16_rne(v - p1), p3 = bf16_rne((v - p1) - p2)
//      at parts[0], parts[ps], parts[2 ps] (bfsplit.hpp split3).
//  control (module m, token t): sa = 1 / sqrt(sum(cur^2) / n + 1e-6f), sb likewise for msg ("the 256 sum");
//      x = [cur * sa ; msg * sb] (2n values); z[r] = xor-tree over lanes L of (0.0f + C_{L} + C_{L+16} + ...), C_c = mac
//      over i = 0..31 from 0.0f of (D[r][32 c + i], x[32 c + i]) (Win #62 gemv_split_t / ctl_down_fused);
//      g[i] = (0.0f + G0) + (0.0f + G1), G0 / G1 = mac chains over k = 0..31 / 32..63 of (Wg[i][k], z[k]) (CtlRows,
//      rank 64), f likewise with Wf; y = (tanh(f) * -1.0f + 1.0f) * cur + tanh(g) * msg.
//
// Weights of the controllers may be F32 or "F32H" (F32 values whose low 16 bits are all zero, kept as their upper
// halfwords: bit-identical values, half the bytes; pack_ctl_down_host / pack_ctl_out_host certify and lay them out).
//
// Kernel rules: grf_size<128>, SG16, 0 B spill / private / scratch (audited), no depends_on (launchers assume an
// in-order queue; every submission goes to the caller's ProfEmitFn), no reinterpret_cast type punning, nullable pointers
// only offset on the paths that use them, grids and offsets in size_t and checked on the host.

#include "prof_hook.hpp"

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace b70::depth_mix {

inline constexpr int SG = 16;
inline constexpr int WG = 256;           // the 256-thread sum tree
inline constexpr int NSG = WG / SG;      // 16
inline constexpr int MIX_MAX = 12;       // states per mix
inline constexpr int NQ_MAX = 3;         // queries per mix launch
inline constexpr int MV_MAX = 16;        // n <= 4096
inline constexpr int RANK = 64;          // controller rank (the gain / forget kernels are rank-64)

#define B70_DMIX_PROPS                                                                      \
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {                       \
        return sycl::ext::oneapi::experimental::properties{                                 \
            sycl::ext::intel::experimental::grf_size<128>,                                   \
            sycl::ext::oneapi::experimental::sub_group_size<SG>};                           \
    }

namespace detail {

// a work-group barrier ordering local memory only: every hand-off between a work-group's items goes through local
// memory (global writes are read by later launches, or by the item that wrote them); sycl::group_barrier also fences
// global memory (a fence.ugm per barrier on Xe2), which Win #62's it.barrier(local_space) does not pay
[[gnu::always_inline]] inline void lbar(const sycl::nd_item<1> &it) { it.barrier(sycl::access::fence_space::local_space); }
[[gnu::always_inline]] inline float mac(float acc, float a, float b) {
#ifdef INK_NO_FMA
    const float p = a * b;
    return acc + p;
#else
    return sycl::fma(a, b, acc);
#endif
}
[[gnu::always_inline]] inline float sg_sum(sycl::sub_group sg, float v) {
    v += sycl::permute_group_by_xor(sg, v, 8);
    v += sycl::permute_group_by_xor(sg, v, 4);
    v += sycl::permute_group_by_xor(sg, v, 2);
    v += sycl::permute_group_by_xor(sg, v, 1);
    return v;
}
// bf16 round-to-nearest-even of a float's bits, exactly Win #62's bfsplit.hpp bf_rn (no NaN special case)
[[gnu::always_inline]] inline uint16_t bf_rn(float x) {
    const uint32_t u = sycl::bit_cast<uint32_t>(x);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
[[gnu::always_inline]] inline float bf_f(uint16_t h) { return sycl::bit_cast<float>((uint32_t)h << 16); }
[[gnu::always_inline]] inline void split3_store(float v, uint16_t *p, size_t ps) {
    const uint16_t a = bf_rn(v);
    const float r1 = v - bf_f(a);
    const uint16_t b = bf_rn(r1);
    const uint16_t c = bf_rn(r1 - bf_f(b));
    p[0] = a; p[ps] = b; p[2 * ps] = c;
}

// element k of a kernel argument's array through constant indices only (a loop-indexed argument array makes the
// compiler copy the argument into private memory): a fold over the indices, no loop
template <class T, size_t N, size_t... I>
[[gnu::always_inline]] inline T pick_impl(const T (&arr)[N], int k, std::index_sequence<I...>) {
    T r = arr[0];
    ((r = (k == (int)I) ? arr[I] : r), ...);
    return r;
}
template <class T, size_t N> [[gnu::always_inline]] inline T pick(const T (&arr)[N], int k) {
    return pick_impl(arr, k, std::make_index_sequence<N>{});
}

inline void need(bool ok, const char *who, const char *what) {
    if (!ok) throw std::runtime_error(std::string("depth_mix::") + who + ": " + what);
}
inline size_t mul_ck(size_t a, size_t b, const char *who) {
    if (a != 0 && b > std::numeric_limits<size_t>::max() / a) need(false, who, "size overflow");
    return a * b;
}

} // namespace detail

// ---------------------------------------------------------------------------------------------------------------------
// Mix (+ optional RMS norm and bf16 pack): one 256-thread work-group per token.
struct MixArgs {
    int ntok = 0, n = 0, ns = 0, nq = 1;
    const float *st[MIX_MAX] = {};  // state s, token t at st[s] + t * st_ld
    size_t st_ld = 0;               // 0: n
    const float *query = nullptr;   // [nq][n] (q_ld apart)
    size_t q_ld = 0;                // 0: n
    float *out[NQ_MAX] = {};        // the mix o_j (nullable), token t at out[j] + t * out_ld
    size_t out_ld = 0;              // 0: n
    // optional norm of o_j: y_j = (o * rs) * norm_w[j] (null weight: o * rs) into y[j] + t * y_ld and / or its bf16
    // parts at parts[j] + t * y_ld (+ ps, + 2 ps)
    bool norm = false;
    float eps = 0.0f;
    const float *norm_w[NQ_MAX] = {};
    float *y[NQ_MAX] = {};
    uint16_t *parts[NQ_MAX] = {};
    size_t y_ld = 0, ps = 0;        // y_ld 0: n
    // saved tables (optional, Win #62's MixF tinv / tsc): with tinv set, block s < ns - 1 takes its scale from
    // tinv[slot[s] * T + t0 + t] and its score with query j from tsc[(slot[s] * T + t0 + t) * NQA + qi0 + j] (the
    // values the save role below wrote, bit for bit what a live computation gives) instead of reading its row twice.
    // st[s] still points at the call's first token; the tables are indexed by the absolute row t0 + t.
    float *tinv = nullptr, *tsc = nullptr;
    int T = 0, NQA = 0, qi0 = 0, t0 = 0;
    int slot[MIX_MAX] = {};
    // save role (optional): the current state's (st[ns - 1]) scale and its scores with all NQA queries (qall: a device
    // array of the NQA query row pointers) to table row save_slot * T + t0 + t, as extra work-groups of the same
    // launch; nq may be 0 for a save-only launch
    int save_slot = -1;
    const float *const *qall = nullptr;
    // selective save (#232): bit qg keeps the scores of queries [8 qg, 8 qg + 8) (SAVE_QG groups); 0 = every group.
    // The scale is always saved. A caller sets only groups a later table mix reads against this state: the other
    // groups' tsc entries are left untouched (whatever they held before). Needs (NQA + 7) / 8 <= 16.
    uint32_t save_qg_mask = 0;
};

namespace detail {

template <int MV, bool FULL>
struct MixK {
    MixArgs a;
    sycl::local_accessor<float, 1> slm;  // NSG x (MIX_MAX x NQ_MAX) partials
    size_t sld = 0, qld = 0, old = 0, yld = 0;
    B70_DMIX_PROPS
    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int l = (int)it.get_local_id(0), sid = (int)sg.get_group_linear_id(), lane = (int)sg.get_local_linear_id();
        const int t = (int)it.get_group(0), n = a.n, ns = a.ns, nq = a.nq;
        constexpr int SLOT = MIX_MAX * NQ_MAX;
        constexpr int PROB = NSG * SLOT;  // p[j][s] after the partials (uniform values live in SLM, not in registers)
        // every state loop is unrolled to MIX_MAX with constant indices: a run-time index into the argument's pointer
        // array or into a register array makes the compiler copy it to private memory
        // the states' sums of squares
#pragma unroll
        for (int s = 0; s < MIX_MAX; ++s) {
            if (s < ns) {
                const float *x = a.st[s] + (size_t)t * sld;
                float acc = 0.0f;
#pragma unroll
                for (int u = 0; u < MV; ++u) {
                    const int i = l + WG * u;
                    if ((FULL || i < n)) { const float v = x[i]; acc = mac(acc, v, v); }
                }
                acc = sg_sum(sg, acc);
                if (lane == 0) slm[sid * SLOT + s] = acc;
            }
        }
        lbar(it);
        float inv[MIX_MAX];
#pragma unroll
        for (int s = 0; s < MIX_MAX; ++s) {
            float tot = 0.0f;
            if (s < ns)
                for (int k = 0; k < NSG; ++k) tot += slm[k * SLOT + s];
            inv[s] = s < ns ? 1.0f / sycl::sqrt(tot / n + 1e-6f) : 0.0f;
        }
        lbar(it);
        // the scores
#pragma unroll
        for (int s = 0; s < MIX_MAX; ++s) {
            if (s < ns) {
                const float *x = a.st[s] + (size_t)t * sld;
                float xs[MV];
#pragma unroll
                for (int u = 0; u < MV; ++u) {
                    const int i = l + WG * u;
                    xs[u] = (FULL || i < n) ? x[i] * inv[s] : 0.0f;
                }
                for (int j = 0; j < nq; ++j) {
                    const float *qv = a.query + (size_t)j * qld;
                    float d = 0.0f;
#pragma unroll
                    for (int u = 0; u < MV; ++u) {
                        const int i = l + WG * u;
                        if ((FULL || i < n)) d = mac(d, xs[u], qv[i]);
                    }
                    d = sg_sum(sg, d);
                    if (lane == 0) slm[sid * SLOT + s * NQ_MAX + j] = d;
                }
            }
        }
        lbar(it);
        // the softmax over the states: thread j computes query j's weights
        if (l < nq) {
            const int j = l;
            const float scale = 1.0f / sycl::sqrt((float)n);
            float p[MIX_MAX];
            float mx = -INFINITY;
#pragma unroll
            for (int s = 0; s < MIX_MAX; ++s) {
                float sc = 0.0f;
                if (s < ns)
                    for (int k = 0; k < NSG; ++k) sc = sc + slm[k * SLOT + s * NQ_MAX + j];
                p[s] = sc;
                if (s < ns) mx = sycl::fmax(mx, sc * scale);
            }
            float sum = 0.0f;
#pragma unroll
            for (int s = 0; s < MIX_MAX; ++s)
                if (s < ns) { p[s] = sycl::exp(p[s] * scale - mx); sum += p[s]; }
            const float isum = 1.0f / sum;
#pragma unroll
            for (int s = 0; s < MIX_MAX; ++s) slm[PROB + j * MIX_MAX + s] = p[s] * isum;
        }
        lbar(it);
        // the outputs (states read again)
        float o[NQ_MAX][MV];
#pragma unroll
        for (int j = 0; j < NQ_MAX; ++j)
#pragma unroll
            for (int u = 0; u < MV; ++u) o[j][u] = 0.0f;
#pragma unroll
        for (int s = 0; s < MIX_MAX; ++s) {
            if (s < ns) {
                const float *x = a.st[s] + (size_t)t * sld;
                float ps[NQ_MAX];
#pragma unroll
                for (int j = 0; j < NQ_MAX; ++j) ps[j] = j < nq ? slm[PROB + j * MIX_MAX + s] : 0.0f;
#pragma unroll
                for (int u = 0; u < MV; ++u) {
                    const int i = l + WG * u;
                    if ((FULL || i < n)) {
                        const float xv = x[i] * inv[s];
#pragma unroll
                        for (int j = 0; j < NQ_MAX; ++j)
                            if (j < nq) o[j][u] = mac(o[j][u], xv, ps[j]);
                    }
                }
            }
        }
#pragma unroll
        for (int j = 0; j < NQ_MAX; ++j) {
            float *oj = a.out[j];
            if (j < nq && oj) {
                float *orow = oj + (size_t)t * old;
#pragma unroll
                for (int u = 0; u < MV; ++u) {
                    const int i = l + WG * u;
                    if ((FULL || i < n)) orow[i] = o[j][u];
                }
            }
        }
        if (!a.norm) return;
        lbar(it);
#pragma unroll
        for (int j = 0; j < NQ_MAX; ++j) {
            if (j < nq) {
                float acc = 0.0f;
#pragma unroll
                for (int u = 0; u < MV; ++u)
                    if ((FULL || l + WG * u < n)) acc = mac(acc, o[j][u], o[j][u]);
                acc = sg_sum(sg, acc);
                if (lane == 0) slm[sid * SLOT + j] = acc;
            }
        }
        lbar(it);
#pragma unroll
        for (int j = 0; j < NQ_MAX; ++j) {
            if (j >= nq) continue;
            float tot = 0.0f;
            for (int k = 0; k < NSG; ++k) tot += slm[k * SLOT + j];
            const float rs = 1.0f / sycl::sqrt(tot / n + a.eps);
            const float *w = a.norm_w[j];
            float *yj = a.y[j];
            uint16_t *pj = a.parts[j];
            float *yr = yj ? yj + (size_t)t * yld : nullptr;
            uint16_t *pr = pj ? pj + (size_t)t * yld : nullptr;
#pragma unroll
            for (int u = 0; u < MV; ++u) {
                const int i = l + WG * u;
                if ((FULL || i < n)) {
                    const float v = w ? (o[j][u] * rs) * w[i] : o[j][u] * rs;
                    if (yr) yr[i] = v;
                    if (pr) split3_store(v, pr + i, a.ps);
                }
            }
        }
    }
};

// the 256 sum through its own local-memory region (consecutive sums use different regions: no closing barrier)
[[gnu::always_inline]] inline float wg_sum_at(sycl::nd_item<1> it, sycl::sub_group sg, float v,
                                              const sycl::local_accessor<float, 1> &slm, int base) {
    v = sg_sum(sg, v);
    if (sg.get_local_linear_id() == 0) slm[base + (int)sg.get_group_linear_id()] = v;
    lbar(it);
    float t = 0.0f;
#pragma unroll
    for (int k = 0; k < NSG; ++k) t += slm[base + k];
    return t;
}

// Table mix (Win #62 mixnp::MixLiveK / fz::mix_fused role A + B): work-group g < nA = nq * ntok mixes query j = g / ntok
// of token t = g % ntok from the current state and the blocks' saved tables; work-groups past nA save the current
// state's table row (8 queries each). NS states (compile time: every state index is a constant), the blocks' rows
// read before the first sum when they fit in registers. SAVE false: no saving work-groups, so no role test (the mix
// alone is 7-9 % faster without the save branch's code).
inline constexpr int SAVE_QG = 8;
inline constexpr int SAVE_QG_MAX = 16;  // query groups a save can address (4-bit packed indices in a uint64_t)

// The save role's kept query groups (#232): mask = save_qg_mask & every group (0: every group); their indices in
// ascending order, 4 bits each (index k at bits [4 k, 4 k + 4)), and their count. ngq_full = (NQA + 7) / 8.
struct SaveGroups {
    uint32_t mask = 0;
    uint64_t packed = 0;
    int active = 0;
};
inline constexpr SaveGroups save_groups(uint32_t save_qg_mask, int ngq_full) {
    SaveGroups r{};
    if (ngq_full < 1 || ngq_full > SAVE_QG_MAX) return r;
    const uint32_t all_mask = ngq_full >= 32 ? ~0u : ((1u << ngq_full) - 1u);
    r.mask = save_qg_mask ? (save_qg_mask & all_mask) : all_mask;
    for (int qg = 0; qg < ngq_full; ++qg)
        if ((r.mask >> qg) & 1u) r.packed |= uint64_t(qg) << (4 * r.active++);
    return r;
}

template <int MV, bool FULL, int NS, bool NORM, bool SAVE>
struct MixLiveK {
    MixArgs a;
    sycl::local_accessor<float, 1> slm;  // 3 sums x NSG, then SAVE_QG x NSG save partials
    size_t sld = 0, qld = 0, old = 0, yld = 0;
    int nA = 0, ngq = 1;     // ngq: the saved (kept) query groups per token
    uint64_t qg_packed = 0;  // their group indices, ascending, 4 bits each (save_groups)
    static constexpr bool PRE = (NS > 1) && (MV * (NS + 2) <= 54);  // the blocks' reads go out with the current state's
    // At n = 4096 the wide save+norm variants are register-bound. Read the norm weight at its use instead of keeping
    // a fourth MV-element vector live through the mix; the loaded values and every arithmetic operation are unchanged.
    static constexpr bool LATE_W = (MV == 16 || (MV == 12 && NS >= 5)) && NORM && SAVE;
    B70_DMIX_PROPS
    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int l = (int)it.get_local_id(0);
        const int g = (int)it.get_group(0), n = a.n;
        const bool role_a = !SAVE || g < nA;
        const int t = role_a ? g % a.ntok : (g - nA) / ngq;
        const int j = role_a ? g / a.ntok : 0;
        const size_t trow = (size_t)a.t0 + (size_t)t, ro = (size_t)t * sld;
        const float *x = a.st[NS - 1] + ro;
        const float *qp = role_a ? a.query + (size_t)j * qld : x;
        const float *w = NORM && role_a ? pick(a.norm_w, j) : nullptr;
        float xv[MV], qv[MV], wv[LATE_W ? 1 : MV];
#pragma unroll
        for (int u = 0; u < MV; ++u) {
            const int i = l + WG * u;
            xv[u] = (FULL || i < n) ? x[i] : 0.0f;
            qv[u] = (FULL || i < n) ? qp[i] : 0.0f;
            if constexpr (NORM && !LATE_W) wv[u] = (w && (FULL || i < n)) ? w[i] : 0.0f;
        }
        constexpr int NB = NS > 1 ? NS - 1 : 1;
        float tiv[NB], tsv[NB];
        [[maybe_unused]] float bv[PRE ? NB : 1][MV];
        if (role_a) {
#pragma unroll
            for (int b = 0; b < NS - 1; ++b) {
                const size_t row = (size_t)a.slot[b] * (size_t)a.T + trow;
                tiv[b] = a.tinv[row];
                tsv[b] = a.tsc[row * (size_t)a.NQA + (size_t)(a.qi0 + j)];
            }
            if constexpr (PRE) {
#pragma unroll
                for (int b = 0; b < NS - 1; ++b) {
                    const float *xs = a.st[b] + ro;
#pragma unroll
                    for (int u = 0; u < MV; ++u) { const int i = l + WG * u; bv[b][u] = (FULL || i < n) ? xs[i] : 0.0f; }
                }
            }
        }
        float acc = 0.0f;
#pragma unroll
        for (int u = 0; u < MV; ++u) if ((FULL || l + WG * u < n)) acc = mac(acc, xv[u], xv[u]);
        const float cis = 1.0f / sycl::sqrt(wg_sum_at(it, sg, acc, slm, 0) / n + 1e-6f);
        if (SAVE && !role_a) {  // save: the scale and SAVE_QG scores of the current state
            // the qg_idx-th kept group of the row is query group qg; the row's first kept group writes the scale, so
            // the scale is saved whichever groups are kept
            const int qg_idx = (g - nA) % ngq;
            const int qg = static_cast<int>((qg_packed >> (4 * qg_idx)) & 0xFu);
            const int nqg = sycl::min(SAVE_QG, a.NQA - qg * SAVE_QG);
            const size_t row = (size_t)a.save_slot * (size_t)a.T + trow;
            if (l == 0 && qg_idx == 0) a.tinv[row] = cis;
            float dd[SAVE_QG];
#pragma unroll
            for (int k = 0; k < SAVE_QG; ++k) {
                const float *qk = a.qall[sycl::min(qg * SAVE_QG + k, a.NQA - 1)];
                float qs[MV];
#pragma unroll
                for (int u = 0; u < MV; ++u) { const int i = l + WG * u; qs[u] = (FULL || i < n) ? qk[i] : 0.0f; }
                float d = 0.0f;
#pragma unroll
                for (int u = 0; u < MV; ++u) if ((FULL || l + WG * u < n)) d = mac(d, (xv[u] * cis), qs[u]);
                dd[k] = d;
            }
            const int sid = (int)sg.get_group_linear_id();
#pragma unroll
            for (int k = 0; k < SAVE_QG; ++k) {
                const float v = k < nqg ? sg_sum(sg, dd[k]) : 0.0f;
                if (sg.get_local_linear_id() == 0) slm[3 * NSG + k * NSG + sid] = v;
            }
            lbar(it);
            if (l < nqg) {
                float tt = 0.0f;
#pragma unroll
                for (int k = 0; k < NSG; ++k) tt += slm[3 * NSG + l * NSG + k];
                a.tsc[row * (size_t)a.NQA + (size_t)(qg * SAVE_QG + l)] = tt;
            }
            return;
        }
        float dd = 0.0f;
#pragma unroll
        for (int u = 0; u < MV; ++u) if ((FULL || l + WG * u < n)) dd = mac(dd, (xv[u] * cis), qv[u]);
        const float csc = wg_sum_at(it, sg, dd, slm, NSG);
        // the softmax over the NS states (blocks from the tables, the current state last)
        float iv[NS], p[NS];
        const float scale = 1.0f / sycl::sqrt((float)n);
        float mx = -INFINITY;
#pragma unroll
        for (int s = 0; s < NS; ++s) {
            iv[s] = s < NS - 1 ? tiv[s < NB ? s : 0] : cis;
            p[s] = s < NS - 1 ? tsv[s < NB ? s : 0] : csc;
            mx = sycl::fmax(mx, p[s] * scale);
        }
        float sum = 0.0f;
#pragma unroll
        for (int s = 0; s < NS; ++s) { p[s] = sycl::exp(p[s] * scale - mx); sum += p[s]; }
        const float isum = 1.0f / sum;
#pragma unroll
        for (int s = 0; s < NS; ++s) p[s] *= isum;
        // every channel's sum runs over the states in order from 0.0f; without the early reads, one block at a time
        float ov[MV];
#pragma unroll
        for (int u = 0; u < MV; ++u) ov[u] = 0.0f;
#pragma unroll
        for (int b = 0; b < NS - 1; ++b) {
            const float *xs = a.st[b] + ro;
#pragma unroll
            for (int u = 0; u < MV; ++u) {
                const int i = l + WG * u;
                float xb;
                if constexpr (PRE) xb = bv[b < NB ? b : 0][u];
                else xb = (FULL || i < n) ? xs[i] : 0.0f;
                ov[u] = mac(ov[u], (xb * iv[b]), p[b]);
            }
        }
#pragma unroll
        for (int u = 0; u < MV; ++u) ov[u] = mac(ov[u], (xv[u] * iv[NS - 1]), p[NS - 1]);
        float *oj = pick(a.out, j);
        if (oj) {
            float *orow = oj + (size_t)t * old;
#pragma unroll
            for (int u = 0; u < MV; ++u) { const int i = l + WG * u; if ((FULL || i < n)) orow[i] = ov[u]; }
        }
        if constexpr (NORM) {
            float ss = 0.0f;
#pragma unroll
            for (int u = 0; u < MV; ++u) if ((FULL || l + WG * u < n)) ss = mac(ss, ov[u], ov[u]);
            const float rs = 1.0f / sycl::sqrt(wg_sum_at(it, sg, ss, slm, 2 * NSG) / n + a.eps);
            float *yj = pick(a.y, j);
            uint16_t *pj = pick(a.parts, j);
            float *yr = yj ? yj + (size_t)t * yld : nullptr;
            uint16_t *pr = pj ? pj + (size_t)t * yld : nullptr;
#pragma unroll
            for (int u = 0; u < MV; ++u) {
                const int i = l + WG * u;
                if ((FULL || i < n)) {
                    const float wu = LATE_W ? (w ? w[i] : 0.0f) : wv[LATE_W ? 0 : u];
                    const float v = w ? (ov[u] * rs) * wu : ov[u] * rs;
                    if (yr) yr[i] = v;
                    if (pr) split3_store(v, pr + i, a.ps);
                }
            }
        }
    }
};

// RMS norm rows (Win #62 ops::rms_norm): up to 4 jobs (x, w, y / parts) per launch, one 256-thread work-group per row
struct NormJob {
    const float *x = nullptr; size_t x_ld = 0;
    const float *w = nullptr;
    float *y = nullptr; size_t y_ld = 0;
    uint16_t *parts = nullptr; size_t ps = 0;  // parts at parts + row * y_ld (+ ps, + 2 ps)
};
struct NormArgs {
    NormJob j[4];
    int nj = 0, nrows = 0, n = 0;
    float eps = 0.0f;
};
template <int MV, bool FULL>
struct NormK {
    NormArgs a;
    sycl::local_accessor<float, 1> slm;
    B70_DMIX_PROPS
    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int l = (int)it.get_local_id(0);
        const int g = (int)it.get_group(0), jb = g / a.nrows, r = g % a.nrows, n = a.n;
        const NormJob J = pick(a.j, jb);
        const float *xr = J.x + (size_t)r * J.x_ld;
        float xv[MV], wv[MV];
        float acc = 0.0f;
#pragma unroll
        for (int u = 0; u < MV; ++u) {  // the weight's reads go out with the row's (Win #62 ops::rms_norm)
            const int i = l + WG * u;
            xv[u] = (FULL || i < n) ? xr[i] : 0.0f;
            wv[u] = (J.w && (FULL || i < n)) ? J.w[i] : 0.0f;
        }
#pragma unroll
        for (int u = 0; u < MV; ++u) if (FULL || l + WG * u < n) acc = mac(acc, xv[u], xv[u]);
        const float scale = 1.0f / sycl::sqrt(wg_sum_at(it, sg, acc, slm, 0) / n + a.eps);
        float *yr = J.y ? J.y + (size_t)r * J.y_ld : nullptr;
        uint16_t *pr = J.parts ? J.parts + (size_t)r * J.y_ld : nullptr;
#pragma unroll
        for (int u = 0; u < MV; ++u) {
            const int i = l + WG * u;
            if (FULL || i < n) {
                const float v = J.w ? (xv[u] * scale) * wv[u] : xv[u] * scale;
                if (yr) yr[i] = v;
                if (pr) split3_store(v, pr + i, J.ps);
            }
        }
    }
};

// Residual epilogue: out = r + x (one IEEE add per element: ffn_inp = inpSA + attn_out, l_out = ffn_inp + ffn_out), and
// optionally the RMS norm of out (the 256 sum, Win #62 ops::rms_norm) times w into y and / or its bf16 parts
struct ResArgs {
    int ntok = 0, n = 0;
    const float *x = nullptr, *r = nullptr;  // [ntok] rows, ld apart
    float *out = nullptr;                    // nullable when only the norm is wanted
    size_t ld = 0;                           // 0: n (x, r and out rows)
    bool norm = false;
    float eps = 0.0f;
    const float *w = nullptr;                // nullable: no weight
    float *y = nullptr; size_t y_ld = 0;     // y_ld 0: n
    uint16_t *parts = nullptr; size_t ps = 0;
};
template <int MV, bool FULL>
struct ResK {
    ResArgs a;
    sycl::local_accessor<float, 1> slm;
    size_t ld = 0, yld = 0;
    B70_DMIX_PROPS
    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int l = (int)it.get_local_id(0);
        const int t = (int)it.get_group(0), n = a.n;
        const float *xr = a.x + (size_t)t * ld, *rr = a.r + (size_t)t * ld;
        float ov[MV], wv[MV];
        float acc = 0.0f;
#pragma unroll
        for (int u = 0; u < MV; ++u) {
            const int i = l + WG * u;
            const float xv = (FULL || i < n) ? xr[i] : 0.0f, rv = (FULL || i < n) ? rr[i] : 0.0f;
            wv[u] = (a.norm && a.w && (FULL || i < n)) ? a.w[i] : 0.0f;
            ov[u] = rv + xv;
        }
#pragma unroll
        for (int u = 0; u < MV; ++u) {
            const int i = l + WG * u;
            if (FULL || i < n) {
                if (a.out) a.out[(size_t)t * ld + i] = ov[u];
                acc = mac(acc, ov[u], ov[u]);
            }
        }
        if (!a.norm) return;
        const float scale = 1.0f / sycl::sqrt(wg_sum_at(it, sg, acc, slm, 0) / n + a.eps);
        float *yr = a.y ? a.y + (size_t)t * yld : nullptr;
        uint16_t *pr = a.parts ? a.parts + (size_t)t * yld : nullptr;
#pragma unroll
        for (int u = 0; u < MV; ++u) {
            const int i = l + WG * u;
            if (FULL || i < n) {
                const float v = a.w ? (ov[u] * scale) * wv[u] : ov[u] * scale;
                if (yr) yr[i] = v;
                if (pr) split3_store(v, pr + i, a.ps);
            }
        }
    }
};

// MV = channels per thread (n <= 256 MV); FULL: n == 256 MV exactly, so no per-channel bounds test (a run-time test on
// every load and sum costs these short kernels up to a third of their time)
template <class F> inline void dispatch_mv(int n, const char *who, F &&f) {
    need(n >= 16 && n <= WG * MV_MAX && n % 16 == 0, who, "n must be 16..4096 multiple of 16");
    const int mv = (n + WG - 1) / WG;
    auto pick_full = [&]<int MV>() {
        if (n == MV * WG) f.template operator()<MV, true>();
        else f.template operator()<MV, false>();
    };
    if (mv <= 8) pick_full.template operator()<8>();
    else if (mv <= 9) pick_full.template operator()<9>();
    else if (mv <= 12) pick_full.template operator()<12>();
    else if (mv <= 16) pick_full.template operator()<16>();
    else need(false, who, "n > 4096");
}

} // namespace detail

inline constexpr int LIVE_MAX = 5;  // states the table kernel takes (Win #62's MIX_LIVE)

inline void launch_mix(sycl::queue &q, const MixArgs &a, ProfEmitFn emit = nullptr) {
    using namespace detail;
    const char *who = "launch_mix";
    const bool save = a.save_slot >= 0, tab = a.tinv != nullptr;
    need(a.ntok >= 1 && a.ntok <= (1 << 26) && a.n >= 16 && a.n % 16 == 0 && a.ns >= 1 && a.ns <= MIX_MAX && a.nq >= 0 &&
             a.nq <= NQ_MAX && (a.nq >= 1 || save), who, "shape");
    need(a.nq == 0 || a.query != nullptr, who, "null query");
    for (int s = 0; s < a.ns; ++s) need(a.st[s] != nullptr, who, "null state");
    if (a.nq >= 1) {
        bool any = false;
        for (int j = 0; j < a.nq; ++j) any = any || a.out[j] || (a.norm && (a.y[j] || a.parts[j]));
        need(any, who, "no output");
    }
    const size_t sld = a.st_ld ? a.st_ld : (size_t)a.n, qld = a.q_ld ? a.q_ld : (size_t)a.n;
    const size_t old = a.out_ld ? a.out_ld : (size_t)a.n, yld = a.y_ld ? a.y_ld : (size_t)a.n;
    need(sld >= (size_t)a.n && qld >= (size_t)a.n && old >= (size_t)a.n && yld >= (size_t)a.n, who, "row strides");
    if (a.norm) {
        const size_t min_ps = mul_ck((size_t)a.ntok, yld, who);
        for (int j = 0; j < a.nq; ++j) need(!a.parts[j] || a.ps >= min_ps, who, "parts plane stride");
    }
    if (tab || save) {
        need(a.tinv && a.tsc && a.T >= 1 && a.t0 >= 0 && (size_t)a.t0 + (size_t)a.ntok <= (size_t)a.T && a.NQA >= 1, who,
             "tables (tinv, tsc, T, t0, NQA)");
        need(a.nq == 0 || (a.qi0 >= 0 && (size_t)a.qi0 + (size_t)a.nq <= (size_t)a.NQA), who, "table query index");
        if (tab) for (int s = 0; s + 1 < a.ns; ++s) need(a.slot[s] >= 0 && a.slot[s] != a.save_slot, who, "table slot");
        need(!save || a.qall != nullptr, who, "save without qall");
    }
    const bool live = a.ns <= LIVE_MAX && (a.ns == 1 || tab);
    // the saved query groups (#232): every group of the NQA queries, or the save_qg_mask subset
    int ngq = 0;
    uint64_t qg_packed = 0;
    if (save) {
        need(a.NQA <= SAVE_QG_MAX * SAVE_QG, who, "save of more than 128 table queries");
        const int ngq_full = (a.NQA + SAVE_QG - 1) / SAVE_QG;
        const SaveGroups sg = save_groups(a.save_qg_mask, ngq_full);
        need(sg.mask != 0 && sg.active >= 1, who, "save_qg_mask keeps no query group");
        ngq = sg.active;
        qg_packed = sg.packed;
    }
    // the table kernel: nA mixing work-groups, then ntok * ngq saving ones
    auto table_launch = [&](const MixArgs &b, int nA, int ng) {
        const size_t groups = (size_t)nA + mul_ck((size_t)b.ntok, (size_t)ng, who);
        need(groups >= 1 && groups <= (size_t)std::numeric_limits<int>::max(), who, "grid");
        dispatch_mv(b.n, who, [&]<int MV, bool FULL>() {
            auto go = [&]<int NS, bool NORM>() {
                const sycl::event ev = q.submit([&](sycl::handler &h) {
                    const sycl::nd_range<1> r(mul_ck(groups, WG, who), WG);
                    const sycl::local_accessor<float, 1> slm((size_t)(3 + SAVE_QG) * NSG, h);
                    if constexpr (MV <= 12) {  // (MV 16: the run-time role test only; without it 4 states + norm spill)
                        if (ng == 0) {
                            h.parallel_for(r, MixLiveK<MV, FULL, NS, NORM, false>{b, slm, sld, qld, old, yld, nA, 1});
                            return;
                        }
                    }
                    h.parallel_for(r, MixLiveK<MV, FULL, NS, NORM, true>{b, slm, sld, qld, old, yld, nA, ng > 0 ? ng : 1,
                                                                         qg_packed});
                });
                (void)(emit ? emit(ev) : ev);
            };
            auto ns_go = [&]<bool NORM>() {
                switch (b.ns) {
                case 1: go.template operator()<1, NORM>(); break;
                case 2: go.template operator()<2, NORM>(); break;
                case 3: go.template operator()<3, NORM>(); break;
                case 4: go.template operator()<4, NORM>(); break;
                default: go.template operator()<5, NORM>(); break;
                }
            };
            if (b.norm && b.nq >= 1) ns_go.template operator()<true>();
            else ns_go.template operator()<false>();
        });
    };
    if (live) {
        table_launch(a, a.nq * a.ntok, ngq);
        return;
    }
    if (a.nq >= 1)
        dispatch_mv(a.n, who, [&]<int MV, bool FULL>() {
            const sycl::event ev = q.submit([&](sycl::handler &h) {
                MixK<MV, FULL> k{a, sycl::local_accessor<float, 1>((size_t)NSG * MIX_MAX * NQ_MAX + (size_t)NQ_MAX * MIX_MAX, h), sld, qld, old, yld};
                h.parallel_for(sycl::nd_range<1>(mul_ck((size_t)a.ntok, WG, who), WG), k);
            });
            (void)(emit ? emit(ev) : ev);
        });
    if (save) {  // the general kernel above has no save role: a save-only table launch of the current state
        MixArgs b = a;
        b.st[0] = a.st[a.ns - 1];
        b.ns = 1; b.nq = 0; b.norm = false;
        table_launch(b, 0, ngq);
    }
}

inline void launch_rmsnorm(sycl::queue &q, const detail::NormArgs &a, ProfEmitFn emit = nullptr) {
    using namespace detail;
    const char *who = "launch_rmsnorm";
    need(a.nj >= 1 && a.nj <= 4 && a.nrows >= 1 && a.n >= 16 && a.n <= WG * MV_MAX && a.n % 16 == 0, who, "shape");
    const size_t groups = mul_ck((size_t)a.nj, (size_t)a.nrows, who);
    need(groups <= (size_t)std::numeric_limits<int>::max(), who, "grid");
    for (int k = 0; k < a.nj; ++k) {
        const NormJob &J = a.j[k];
        need(J.x && (J.y || J.parts) && J.x_ld >= (size_t)a.n && J.y_ld >= (size_t)a.n, who, "job");
        need(!J.parts || J.ps >= mul_ck((size_t)a.nrows, J.y_ld, who), who, "parts plane stride");
    }
    dispatch_mv(a.n, who, [&]<int MV, bool FULL>() {
        const sycl::event ev = q.submit([&](sycl::handler &h) {
            NormK<MV, FULL> k{a, sycl::local_accessor<float, 1>(NSG, h)};
            h.parallel_for(sycl::nd_range<1>(mul_ck(groups, WG, who), WG), k);
        });
        (void)(emit ? emit(ev) : ev);
    });
}
inline void launch_residual(sycl::queue &q, const detail::ResArgs &a, ProfEmitFn emit = nullptr) {
    using namespace detail;
    const char *who = "launch_residual";
    need(a.ntok >= 1 && a.n >= 16 && a.n <= WG * MV_MAX && a.n % 16 == 0 && a.x && a.r, who, "shape");
    need(a.out || (a.norm && (a.y || a.parts)), who, "no output");
    const size_t ld = a.ld ? a.ld : (size_t)a.n, yld = a.y_ld ? a.y_ld : (size_t)a.n;
    need(ld >= (size_t)a.n && yld >= (size_t)a.n, who, "row strides");
    need(!a.parts || a.ps >= mul_ck((size_t)a.ntok, yld, who), who, "parts plane stride");
    dispatch_mv(a.n, who, [&]<int MV, bool FULL>() {
        const sycl::event ev = q.submit([&](sycl::handler &h) {
            ResK<MV, FULL> k{a, sycl::local_accessor<float, 1>(NSG, h), ld, yld};
            h.parallel_for(sycl::nd_range<1>(mul_ck((size_t)a.ntok, WG, who), WG), k);
        });
        (void)(emit ? emit(ev) : ev);
    });
}
using ResArgs = detail::ResArgs;
using NormJob = detail::NormJob;
using NormArgs = detail::NormArgs;

// ---------------------------------------------------------------------------------------------------------------------
// Loop controllers. Module m of token t: cur = cur[m] + t * ld, msg = msg[m] + t * ld (n values), D = down[m] [RANK][2n],
// Wg / Wf = gain[m] / forget[m] [n][RANK]; y[m] + t * ld = the controlled value. Weights: F32 (half = false) or the
// certified halfword layouts below (half = true).
//   down, halfword layout: [RANK][n] uint32 words, word k of row r = Wd[r][2 k] (bits 0-15) and Wd[r][2 k + 1]
//   (bits 16-31) as upper halfwords (the bytes of the [RANK][2n] uint16 halfword matrix), rows 4 n bytes apart.
//   gain / forget, halfword layout "CTL16": 16-row groups; word ((i / 16) * (RANK / 2) + kp) * 16 + i % 16 holds
//   Wx[i][2 kp] (bits 0-15) and Wx[i][2 kp + 1] (bits 16-31) as upper halfwords. F32 layout: [n][RANK] rows.
struct CtlArgs {
    int ntok = 0, n = 0, nm = 1;
    bool half = true;
    const float *cur[4] = {}, *msg[4] = {};
    size_t ld = 0;                  // 0: n (cur, msg and y rows)
    const void *down[4] = {};       // per module
    const void *gain[4] = {}, *forget[4] = {};
    float *z = nullptr;             // scratch [ntok][nm][RANK]
    float *y[4] = {};
};

// host: certify an F32 matrix as halfwords (every low halfword zero) and lay it out; false if not certifiable
inline bool pack_ctl_down_host(const float *w, int rows, int cols, uint32_t *dst) {  // cols even
    if (!w || !dst || rows <= 0 || cols <= 0 || (cols % 2)) return false;
    const size_t pairs = ((size_t)rows * (size_t)cols) / 2u;
    for (size_t k = 0; k < pairs; ++k) {
        uint32_t a, b;
        std::memcpy(&a, &w[2 * k], 4);
        std::memcpy(&b, &w[2 * k + 1], 4);
        if ((a & 0xffffu) || (b & 0xffffu)) return false;
        dst[k] = (a >> 16) | (b & 0xffff0000u);
    }
    return true;
}
inline bool pack_ctl_out_host(const float *w, int n, uint32_t *dst) {  // w: [n][RANK], n % 16 == 0
    if (!w || !dst || n <= 0 || (n % 16)) return false;
    for (int i = 0; i < n; ++i)
        for (int kp = 0; kp < RANK / 2; ++kp) {
            uint32_t a, b;
            std::memcpy(&a, &w[(size_t)i * RANK + 2 * kp], 4);
            std::memcpy(&b, &w[(size_t)i * RANK + 2 * kp + 1], 4);
            if ((a & 0xffffu) || (b & 0xffffu)) return false;
            dst[((size_t)(i / 16) * (RANK / 2) + kp) * 16 + i % 16] = (a >> 16) | (b & 0xffff0000u);
        }
    return true;
}

namespace detail {

// The staged 2n-vector x = [cur * sa ; msg * sb] of one token: value idx (chunk c = idx / 32 = 16 j + cl, i = idx % 32)
// at a bank-swizzled place, so lane cl's 16-byte reads of chunk 16 j + cl and phase 1's stores hit distinct banks
[[gnu::always_inline]] inline int ctl_swz(int idx) {
    const int c = idx >> 5, i = idx & 31, j = c >> 4, cl = c & 15, q4 = i >> 2;
    return (j << 9) | (q4 << 6) | ((cl ^ q4) << 2) | (i & 3);
}
// down: a work-group = (block of TB tokens, module, RG rows of z). Phase 1: the two RMS scales of each token, x staged in
// local memory. Phase 2: chunk c = lane + 16 j of row r is C = mac over i = 0..31 from 0.0f of (Wd[r][32 c + i],
// x[32 c + i]), each weight chunk read once (16-byte reads) for the block's tokens; lane sums C over j ascending from
// 0.0f, then the xor tree. DIRECT (RG = 16): sub-group k owns row k and every j; otherwise the RG * MV (row, j) turns
// are spread over the 16 sub-groups and the chunk sums meet in local memory.
template <bool H, int MV, bool FULL, int TB, int RG, bool DIRECT>
struct CtlDownK {
    CtlArgs a;
    sycl::local_accessor<float, 1> xs, red, sc;
    size_t ld = 0;
    int nrg = 0;
    static constexpr int XS = MV * 512;  // staged floats per token: 2n <= 512 MV (16 MV chunks of 32)
    B70_DMIX_PROPS
    // a weight chunk (32 values of row r from column 32 c): H as 16 words, F32 as 32 floats
    static constexpr int WN = H ? 16 : 32;
    using WT = std::conditional_t<H, uint32_t, float>;
    [[gnu::always_inline]] void wload(const void *dw, int r, int c, WT (&w)[WN]) const {
        const size_t n = (size_t)a.n;
        const WT *wr = static_cast<const WT *>(dw) + (size_t)r * (H ? n : 2 * n) + (size_t)(WN * c);
#pragma unroll
        for (int k = 0; k < WN; ++k) w[k] = wr[k];
    }
    // the TB chunk sums C = mac over i = 0..31 from 0.0f of (w_i, x[32 c + i]) of chunk c = lane + 16 j
    [[gnu::always_inline]] void dots(const WT (&w)[WN], int j, int lane, float (&C)[TB]) const {
        float wf[32];
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            if constexpr (H) {
                wf[2 * k] = sycl::bit_cast<float>(w[k] << 16);
                wf[2 * k + 1] = sycl::bit_cast<float>(w[k] & 0xffff0000u);
            } else {
                wf[2 * k] = w[2 * k];
                wf[2 * k + 1] = w[2 * k + 1];
            }
        }
#pragma unroll
        for (int tb = 0; tb < TB; ++tb) {
            float s = 0.0f;
#pragma unroll
            for (int q4 = 0; q4 < 8; ++q4) {
                const int o = tb * XS + (j << 9) + (q4 << 6) + ((lane ^ q4) << 2);
                const float x0 = xs[o], x1 = xs[o + 1], x2 = xs[o + 2], x3 = xs[o + 3];
                s = mac(s, wf[4 * q4], x0);
                s = mac(s, wf[4 * q4 + 1], x1);
                s = mac(s, wf[4 * q4 + 2], x2);
                s = mac(s, wf[4 * q4 + 3], x3);
            }
            C[tb] = s;
        }
    }
    // a sub-group's turns: DIRECT, j = 0..MV-1 of its row; otherwise turn tt = sid + 16 k (row tt % RG, j = tt / RG).
    // The first PK turns' weights are read before phase 1, so their latency hides behind the norms.
    static constexpr int KT = DIRECT ? MV : (RG * MV + NSG - 1) / NSG;
    static constexpr int PK = DIRECT ? 0 : !H ? 1 : (KT <= 3 ? KT : 2);  // (none for DIRECT: measured slower)
    // phase barriers: DIRECT keeps the full fence, which keeps its weight reads after the staging (local-only: the
    // reads move up as a preload, 2-3 % slower); the others the local fence only
    [[gnu::always_inline]] static void bar(const sycl::nd_item<1> &it) {
        if constexpr (DIRECT) sycl::group_barrier(it.get_group());
        else lbar(it);
    }
    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int l = (int)it.get_local_id(0), sid = (int)sg.get_group_linear_id(), lane = (int)sg.get_local_linear_id();
        const int g = (int)it.get_group(0), rg = g % nrg, rest = g / nrg, m = rest % a.nm, t0 = (rest / a.nm) * TB;
        const int n = a.n, nc = n / 16;
        const float *crb = pick(a.cur, m), *mrb = pick(a.msg, m);
        const void *dw = pick(a.down, m);
        auto turn = [&](int k, int &r, int &j, int &c) {  // false: no chunk (past the turns, or past nc)
            const int tt = DIRECT ? k : sid + NSG * k;
            r = DIRECT ? rg * RG + sid : rg * RG + tt % RG;
            j = DIRECT ? k : tt / RG;
            c = lane + 16 * j;
            return (DIRECT || tt < RG * MV) && (FULL || c < nc);
        };
        [[maybe_unused]] WT pre[PK > 0 ? PK : 1][WN];
#pragma unroll
        for (int k = 0; k < PK; ++k) {
            int r, j, c;
            if (turn(k, r, j, c)) wload(dw, r, c, pre[k]);
        }
        // phase 1 (a block's missing tokens repeat its last one and store nothing)
        float av[TB][MV], bv[TB][MV];
#pragma unroll
        for (int tb = 0; tb < TB; ++tb) {
            const size_t ro = (size_t)sycl::min(t0 + tb, a.ntok - 1) * ld;
#pragma unroll
            for (int u = 0; u < MV; ++u) {
                const int i = l + WG * u;
                av[tb][u] = (FULL || i < n) ? crb[ro + (size_t)i] : 0.0f;
                bv[tb][u] = (FULL || i < n) ? mrb[ro + (size_t)i] : 0.0f;
            }
        }
#pragma unroll
        for (int tb = 0; tb < TB; ++tb) {
            float sa = 0.0f, sb = 0.0f;
#pragma unroll
            for (int u = 0; u < MV; ++u)
                if (FULL || l + WG * u < n) { sa = mac(sa, av[tb][u], av[tb][u]); sb = mac(sb, bv[tb][u], bv[tb][u]); }
            sa = sg_sum(sg, sa);
            sb = sg_sum(sg, sb);
            if (lane == 0) { red[(2 * tb) * NSG + sid] = sa; red[(2 * tb + 1) * NSG + sid] = sb; }
        }
        bar(it);
#pragma unroll
        for (int tb = 0; tb < TB; ++tb) {
            float ta = 0.0f, tc = 0.0f;
#pragma unroll
            for (int k = 0; k < NSG; ++k) ta += red[(2 * tb) * NSG + k];
#pragma unroll
            for (int k = 0; k < NSG; ++k) tc += red[(2 * tb + 1) * NSG + k];
            const float ia = 1.0f / sycl::sqrt(ta / n + 1e-6f), ib = 1.0f / sycl::sqrt(tc / n + 1e-6f);
#pragma unroll
            for (int u = 0; u < MV; ++u) {
                const int i = l + WG * u;
                if (FULL || i < n) { xs[tb * XS + ctl_swz(i)] = av[tb][u] * ia; xs[tb * XS + ctl_swz(n + i)] = bv[tb][u] * ib; }
            }
        }
        bar(it);
        float acc[TB];
#pragma unroll
        for (int tb = 0; tb < TB; ++tb) acc[tb] = 0.0f;
#pragma unroll
        for (int k = 0; k < KT; ++k) {
            int r, j, c;
            if (turn(k, r, j, c)) {
                float C[TB];
                if (k < PK) dots(pre[k < PK ? k : 0], j, lane, C);  // (k constant: the loop is unrolled)
                else {
                    WT w[WN];
                    wload(dw, r, c, w);
                    dots(w, j, lane, C);
                }
#pragma unroll
                for (int tb = 0; tb < TB; ++tb) {
                    if constexpr (DIRECT) acc[tb] += C[tb];
                    else sc[((tb * RG + r % RG) * MV + j) * SG + lane] = C[tb];
                }
            }
        }
        if constexpr (!DIRECT) {
            lbar(it);
            if (sid >= RG) return;
            for (int j = 0; j < MV; ++j)
                if (FULL || lane + 16 * j < nc)
#pragma unroll
                    for (int tb = 0; tb < TB; ++tb) acc[tb] += sc[((tb * RG + sid) * MV + j) * SG + lane];
        }
        const int r = rg * RG + sid;
#pragma unroll
        for (int tb = 0; tb < TB; ++tb) {
            const float v = sg_sum(sg, acc[tb]);
            if (lane == 0 && t0 + tb < a.ntok) a.z[((size_t)(t0 + tb) * a.nm + m) * RANK + r] = v;
        }
    }
};

// gain / forget + the output: a sub-group = 16 consecutive rows (lane = row) of a block of TB tokens (each weight word
// read once for the block), z[64] of each token from 4 lane registers; NSGO sub-groups per work-group
template <bool H, int TB, int NSGO>
struct CtlOutK {
    CtlArgs a;
    size_t ld = 0;
    int nwg = 0;  // work-groups (NSGO sub-groups, 16 NSGO rows) per (token block, module)
    B70_DMIX_PROPS
    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int sid = (int)sg.get_group_linear_id(), lane = (int)sg.get_local_linear_id();
        const int g = (int)it.get_group(0), w = g % nwg, rest = g / nwg, m = rest % a.nm, t0 = (rest / a.nm) * TB;
        const int i0 = (w * NSGO + sid) * SG, i = i0 + lane;
        if (i0 >= a.n) return;
        const float *cr = pick(a.cur, m), *mr = pick(a.msg, m);
        const void *gw = pick(a.gain, m), *fw = pick(a.forget, m);
        float *yo = pick(a.y, m);
        const bool row_ok = i < a.n;
        float zl[TB][RANK / SG], cv[TB], mv[TB];
#pragma unroll
        for (int tb = 0; tb < TB; ++tb) {  // a block's missing tokens repeat its last one and store nothing
            const int t = sycl::min(t0 + tb, a.ntok - 1);
            const float *zr = a.z + ((size_t)t * a.nm + m) * RANK;
#pragma unroll
            for (int k = 0; k < RANK / SG; ++k) zl[tb][k] = zr[k * SG + lane];
            const size_t o = (size_t)t * ld + (size_t)(row_ok ? i : i0);
            cv[tb] = cr[o];
            mv[tb] = mr[o];
        }
        float g0[TB], g1[TB], f0[TB], f1[TB];
#pragma unroll
        for (int tb = 0; tb < TB; ++tb) g0[tb] = g1[tb] = f0[tb] = f1[tb] = 0.0f;
        if constexpr (H) {
            const uint32_t *gp = static_cast<const uint32_t *>(gw) + (size_t)(i0 / 16) * (RANK / 2) * 16 + lane;
            const uint32_t *fp = static_cast<const uint32_t *>(fw) + (size_t)(i0 / 16) * (RANK / 2) * 16 + lane;
#pragma unroll
            for (int kp = 0; kp < RANK / 2; ++kp) {
                const uint32_t wg = gp[kp * 16], wf = fp[kp * 16];
                const int k0 = 2 * kp, k1 = 2 * kp + 1;
                const float wg0 = sycl::bit_cast<float>(wg << 16), wg1 = sycl::bit_cast<float>(wg & 0xffff0000u);
                const float wf0 = sycl::bit_cast<float>(wf << 16), wf1 = sycl::bit_cast<float>(wf & 0xffff0000u);
#pragma unroll
                for (int tb = 0; tb < TB; ++tb) {
                    const float z0 = sycl::select_from_group(sg, zl[tb][k0 / SG], k0 % SG);
                    const float z1 = sycl::select_from_group(sg, zl[tb][k1 / SG], k1 % SG);
                    if (kp < RANK / 4) {
                        g0[tb] = mac(g0[tb], wg0, z0); g0[tb] = mac(g0[tb], wg1, z1);
                        f0[tb] = mac(f0[tb], wf0, z0); f0[tb] = mac(f0[tb], wf1, z1);
                    } else {
                        g1[tb] = mac(g1[tb], wg0, z0); g1[tb] = mac(g1[tb], wg1, z1);
                        f1[tb] = mac(f1[tb], wf0, z0); f1[tb] = mac(f1[tb], wf1, z1);
                    }
                }
            }
        } else {
            const float *gr = static_cast<const float *>(gw) + (size_t)(row_ok ? i : i0) * RANK;
            const float *fr = static_cast<const float *>(fw) + (size_t)(row_ok ? i : i0) * RANK;
#pragma unroll
            for (int k = 0; k < RANK; ++k) {
                const float wgk = gr[k], wfk = fr[k];
#pragma unroll
                for (int tb = 0; tb < TB; ++tb) {
                    const float zk = sycl::select_from_group(sg, zl[tb][k / SG], k % SG);
                    if (k < RANK / 2) { g0[tb] = mac(g0[tb], wgk, zk); f0[tb] = mac(f0[tb], wfk, zk); }
                    else { g1[tb] = mac(g1[tb], wgk, zk); f1[tb] = mac(f1[tb], wfk, zk); }
                }
            }
        }
        if (!row_ok) return;
#pragma unroll
        for (int tb = 0; tb < TB; ++tb) {
            if (t0 + tb < a.ntok) {
                const float gv = (0.0f + g0[tb]) + (0.0f + g1[tb]), fv = (0.0f + f0[tb]) + (0.0f + f1[tb]);
                const float fo = sycl::tanh(fv), ga = sycl::tanh(gv);
                yo[(size_t)(t0 + tb) * ld + (size_t)i] = (fo * -1.0f + 1.0f) * cv[tb] + ga * mv[tb];
            }
        }
    }
};

} // namespace detail

// both control kernels (down, then gain / forget + output) for nm modules of ntok tokens
inline void launch_control(sycl::queue &q, const CtlArgs &a, ProfEmitFn emit = nullptr) {
    using namespace detail;
    const char *who = "launch_control";
    need(a.ntok >= 1 && a.nm >= 1 && a.nm <= 4 && a.n >= 16 && a.n % 16 == 0 && a.n <= WG * MV_MAX, who, "shape");
    need(a.z != nullptr, who, "null z scratch");
    for (int m = 0; m < a.nm; ++m) {
        need(a.cur[m] && a.msg[m] && a.down[m] && a.gain[m] && a.forget[m] && a.y[m], who, "null module tensor");
        need(a.y[m] != a.z, who, "y aliases z scratch");
    }
    const size_t ld = a.ld ? a.ld : (size_t)a.n;
    need(ld >= (size_t)a.n, who, "row stride");
    const size_t tm = mul_ck((size_t)a.ntok, (size_t)a.nm, who);
    // Preflight second-stage output grid before submitting the down stage.
    {
        const int out_tb = tm <= 8 ? 1 : tm <= 32 ? 2 : 4;
        const int out_nsgo = tm <= 32 ? 4 : 8;
        const int nwg = (a.n + SG * out_nsgo - 1) / (SG * out_nsgo);
        const size_t og = mul_ck(mul_ck(((size_t)a.ntok + out_tb - 1) / out_tb, (size_t)a.nm, who), (size_t)nwg, who);
        need(og <= (size_t)std::numeric_limits<int>::max(), who, "out grid");
        (void)mul_ck(og, (size_t)SG * out_nsgo, who);
    }
    dispatch_mv(a.n, who, [&]<int MV, bool FULL>() {
        // few (token, module) pairs: 4 or 8 rows per work-group with the chunk turns spread over the sub-groups; more:
        // 16 rows (one sub-group each), then 2 or 3 tokens per work-group sharing each weight read (staged rows <= 54 KiB)
        auto down = [&]<int TB, int RG, bool DIRECT>() {
            const int nrg = RANK / RG;
            const size_t groups = mul_ck(mul_ck(((size_t)a.ntok + TB - 1) / TB, (size_t)a.nm, who), (size_t)nrg, who);
            need(groups <= (size_t)std::numeric_limits<int>::max(), who, "grid");
            const sycl::event ev = q.submit([&](sycl::handler &h) {
                sycl::local_accessor<float, 1> xs((size_t)TB * MV * 512, h), red((size_t)2 * TB * NSG, h),
                    sc(DIRECT ? 1 : (size_t)TB * RG * MV * SG, h);
                if (a.half) h.parallel_for(sycl::nd_range<1>(mul_ck(groups, WG, who), WG), CtlDownK<true, MV, FULL, TB, RG, DIRECT>{a, xs, red, sc, ld, nrg});
                else h.parallel_for(sycl::nd_range<1>(mul_ck(groups, WG, who), WG), CtlDownK<false, MV, FULL, TB, RG, DIRECT>{a, xs, red, sc, ld, nrg});
            });
            (void)(emit ? emit(ev) : ev);
        };
        const size_t tmn = tm;  // (token, module) pairs: the shape that runs fastest for each (card 5 sweep)
        if (tmn <= 6) down.template operator()<1, 4, false>();
        else if (tmn <= 7) down.template operator()<1, 16, true>();  // (1 module x 7 tokens, with the out launch: 7.95 vs 8.07+)
        else if (tmn <= 16) down.template operator()<1, 8, false>();  // (8 tokens: 8.09 vs 8.16 direct; 2-token blocks 8.6+)
        else if (tmn <= 24) down.template operator()<1, 16, true>();
        else if constexpr (MV <= 9) {
            if (tmn <= 48) down.template operator()<2, 16, true>();
            else down.template operator()<3, 16, true>();
        } else if constexpr (MV <= 12) down.template operator()<2, 16, true>();
        else down.template operator()<1, 16, true>();
    });
    // gain / forget: the token blocks share each weight read; few pairs: one token, 4 sub-groups per work-group (more
    // work-groups in flight); more: 2 tokens (4 sub-groups), then 4 tokens (8 sub-groups) (card 5 sweep; the 2-token
    // block for a single token is faster alone, 2.39 vs 2.61 us, but slower after the down launch: 6.06 vs 5.66 us)
    auto out = [&]<int TB, int NSGO>() {
        const int nwg = (a.n + SG * NSGO - 1) / (SG * NSGO);
        const size_t groups = mul_ck(mul_ck(((size_t)a.ntok + TB - 1) / TB, (size_t)a.nm, who), (size_t)nwg, who);
        need(groups <= (size_t)std::numeric_limits<int>::max(), who, "grid");
        const sycl::nd_range<1> nr(mul_ck(groups, (size_t)SG * NSGO, who), (size_t)SG * NSGO);
        const sycl::event ev = a.half ? q.parallel_for(nr, CtlOutK<true, TB, NSGO>{a, ld, nwg})
                                      : q.parallel_for(nr, CtlOutK<false, TB, NSGO>{a, ld, nwg});
        (void)(emit ? emit(ev) : ev);
    };
    if (tm <= 8) out.template operator()<1, 4>();
    else if (tm <= 32) out.template operator()<2, 4>();
    else out.template operator()<4, 8>();
}

#undef B70_DMIX_PROPS

} // namespace b70::depth_mix
