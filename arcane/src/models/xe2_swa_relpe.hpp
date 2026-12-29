#pragma once
// shared/xe2_swa_relpe.hpp — attention with short convolutions, clips, log-scaled positions, a relative-position bias,
// per-query sinks and a sigmoid output gate, for Xe2 (Arc Pro B70). Namespace b70::swa_relpe.
//
// Clean-room shared port of the Inkling-2-Mini attention (Mega-Win #62 `d2d1c7db82`, reference model
// src/models/inkling2.cpp). Geometry and constants are runtime parameters (Inkling-2-Mini: HQ 24 / HKV 8 (G 3), HD 128,
// nr 16, rel extent 1024, SWA window 1024 on 5 of 6 layers, 4-tap convolutions, no RoPE), so the same kernels serve
// other models with sliding windows, sinks or short convolutions (G is a template parameter: 1..8).
//
// Exactness contract (the Win #62 values, bit for bit, for every step size; mac(a, b, c) = sycl::fma(a, b, c), or the
// rounded product then the add with -DINK_NO_FMA as the incumbent):
//  sums of 128 values (Q / K / V rows): virtual sub-group k = values [16 k, 16 k + 16): x = x + xor(x, 8), 4, 2, 1,
//      then t = 0.0f; t += s_k for k = 0..7 (ops::wg_sum<128>). R rows (nr <= 16): s_0 then seven +0 terms.
//  Q   v = q[c] * q_clip[h][c]; n = sqrt(sum v^2) * 1.0f + 1e-6f; f = clamp(thr / n, 0, 1); x = v * f [* tau[t]].
//  K/V conv (ktaps taps, state of ktaps - 1 inputs per channel, channel-major st[(off + c) (ktaps - 1) + k]):
//      win[i] = x(t - ktaps + 1 + i); s = 0; s = mac(s, win[i], w[c][i]) i ascending; dynamic taps (full layers):
//      s = s + win[ktaps - 1 - lag] * dyn[t][head][lag], lag ascending; v = (win[ktaps - 1] + s) * kv_scale.
//      K: clip without a scale (as Q); V: x = v * (1 / sqrt(sum v^2 / hd + eps)). FP16 cache slot = position & km.
//  R   v = r[i] * rel_clip[h][i]; clipped as Q with rel_clip_thr [* tau]; table tab[row][d] = sum_i mac(rel_bias[d][i],
//      Rc[row][i]), i ascending from 0.0f.
//  scores s_j = (q . k_j over d ascending from 0.0f with mac) * scale, + bias(p - j) when p - j < ext.
//  windowed layers (SWA, the "four kernels" definition): keys [lo, p], lo = max(0, p - win + 1);
//      M = fmax(max_j s_j, sink); e_j = exp(s_j - M); thread a (0..127) sums e_{lo + a + 128 m} (m ascending) from
//      0.0f, then the 128-sum tree above; inv = 1 / (total + exp(sink - M));
//      part_b[c] = mac over the keys of 128-position block b (absolute positions [128 b, 128 b + 128) within [lo, p])
//      ascending from 0.0f of (e_j * inv) and v_j[c]; out = (sum_b part_b, b ascending from 0.0f) * (1 / (1 + exp(-g))).
//  full layers (flash definition, attn_flash.hpp): per block b of positions (keys j <= p): m_b = max s_j,
//      e_j = exp(s_j - m_b) (0 past p); l_b: lane l adds e_{128 b + l + 16 g} for g ascending from 0.0f, then the xor
//      tree 8, 4, 2, 1; a_b[c] = mac over the block's keys ascending from 0.0f of e_j and v_j[c]. State (M, L, A)
//      = (sink, 1, 0); per block ascending: Mn = fmax(M, m_b), al = exp(M - Mn), be = exp(m_b - Mn),
//      L = mac(L * al, l_b, be), A = mac(A * al, a_b, be), M = Mn; out = (A * (1 / L)) * (1 / (1 + exp(-g))).
//  post conv: as the K/V conv (no dynamic taps), then out = residual + y when a residual is given.
//
// Kernel rules: grf_size<128>, SG16, 0 B spill / private / scratch (audited), no depends_on (launchers assume an
// in-order queue; every submission goes through b70::prof_emit), no type punning: vector loads copy the bytes into a
// sycl::vec (memcpy from a global pointer with the vector's alignment, which the launchers check on the bases;
// sycl::vec::load issues one load per element and cost up to 1.8x on attention), every pointer cast to the global
// space at kernel entry (gview / gptr), nullable pointers are only offset on the paths that use them, every grid and
// offset formed in size_t and checked on the host.

#include "device.hpp"

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <limits>
#include <stdexcept>
#include <string>

namespace b70::swa_relpe {

inline constexpr int SG = 16;      // sub-group width
inline constexpr int HD = 128;     // head dim (the virtual 8 x 16 sum tree is the Win #62 128-thread work-group sum)
inline constexpr int NSV = HD / SG;  // values per lane of a 128-value row
inline constexpr int PVB = 128;    // P.V / flash key block (positions)
inline constexpr int NR_MAX = 16;  // relative-bias dims per head
inline constexpr int KT_MAX = 8;   // convolution taps

#define B70_SWA_PROPS                                                                       \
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
[[gnu::always_inline]] inline float sg_max(sycl::sub_group sg, float v) {
    return sycl::reduce_over_group(sg, v, sycl::maximum<float>());
}
// the Win #62 clip factor: clamp(thr / (sqrt(tot) * 1.0f + 1e-6f), 0, 1)
[[gnu::always_inline]] inline float clip_factor(float tot, float thr) {
    const float norm = sycl::sqrt(tot) * 1.0f + 1e-6f;
    return sycl::clamp(thr / norm, 0.0f, 1.0f);
}
[[gnu::always_inline]] inline float sigmoid_gate(float g) { return 1.0f / (1.0f + sycl::exp(-g)); }

template <class T> inline T *off(T *p, size_t o) { return p + o; }

inline void need(bool ok, const char *who, const char *what) {
    if (!ok) throw std::runtime_error(std::string("swa_relpe::") + who + ": " + what);
}
inline size_t mul_ck(size_t a, size_t b, const char *who) {
    if (a != 0 && b > std::numeric_limits<size_t>::max() / a) need(false, who, "size overflow");
    return a * b;
}
inline size_t round_up(size_t n, size_t m) { return (n + m - 1) / m * m; }

} // namespace detail

// ---------------------------------------------------------------------------------------------------------------------
// Prep: Q clip (+ positions), K / V short convolutions + K clip / V RMS + FP16 cache store + convolution state, R clip
// (+ positions) and the relative-bias table, in one launch.
struct PrepArgs {
    int ntok = 0, pos0 = 0, nh = 0, nkvh = 0, nr = 16, ext = 0;
    int q0 = 0;              // Q and R rows [q0, ntok) only (an output-only last layer); K / V always cover all rows
    bool full = false;       // dynamic K / V taps (dynK / dynV) and log-scaled positions (tau)
    const float *tau = nullptr;  // [ntok]: the factor of token t (full layers)
    float *Q = nullptr;      // [ntok][q_ld] in place, head h at h * HD
    int q_ld = 0;            // 0: nh * HD
    const float *q_clip = nullptr;  // [nh][HD]
    float qk_clip = 0.0f;
    const float *Kr = nullptr, *Vr = nullptr;  // raw projections [ntok][kv_ld], kv head h at h * HD
    int kv_ld = 0;           // 0: nkvh * HD
    const float *dynK = nullptr, *dynV = nullptr;  // [ntok][nkvh * ktaps] (full layers)
    const float *k_conv = nullptr, *v_conv = nullptr;  // [nkvh * HD][ktaps]
    int ktaps = 4;
    float kv_scale = 0.0f;   // 1 / sqrt((full ? 2 : 1) * ktaps + 1) for Inkling
    float eps = 0.0f;        // V RMS epsilon
    const float *st_in = nullptr;  // the previous states: channel c of K at c, of V at kd + c, ktaps - 1 inputs each
    float *st_out = nullptr;       // the states after the step's last token (double buffer: never st_in)
    float *st_tok = nullptr;       // optional: the state after token t < ntok - 1 at st_tok + t * sst (verify rollback)
    size_t sst = 0;
    float *Kx = nullptr, *Vx = nullptr;  // optional FP32 copies [ntok][kd] (dumps)
    sycl::half *Kc = nullptr, *Vc = nullptr;  // FP16 caches: K[slot][kd]; V[slot][kd], or V[c][vld] when vld > 0
    int vld = 0;
    int km = 0x7fffffff;     // cache slot = position & km (a ring of km + 1 positions)
    const float *R = nullptr;  // raw rel projections [ntok][r_ld], head h at h * nr
    int r_ld = 0;            // 0: nh * nr
    float *Rc = nullptr;     // clipped [ntok][nh][nr]
    const float *rel_clip = nullptr;  // [nh][nr]
    float rel_clip_thr = 0.0f;
    const float *rel_bias = nullptr;  // [ext][nr]
    float *tab = nullptr;    // null: Rc only; else tab[(t nh + h) ext + d] for d < live segments x 128
    int tab_live = 0;        // > 0: only distances [0, tab_live) are read by the step (whole 128-entry segments written)
};

namespace detail {

// One launch of 128-lane work-groups. Work-groups [0, nrwg): one sub-group per row (8 rows per work-group): Q rows
// [0, nq), K rows [nq, nq + nk), V rows [.., + nk), then (no table) R rows [.., + nq). Work-groups [nrwg, ..): the
// relative-bias table, TR consecutive (token, head) rows x one segment of 128 distances per work-group; sub-group s takes
// distances seg 128 + 16 s + lane, loads their nr rel_bias values once and serves all TR rows. Each sub-group clips the
// rows itself (lane i = value i, the R-row arithmetic); the segment-0 work-group's sub-group 0 writes Rc. No barriers.
template <int TR, int KT>
struct PrepK {
    static_assert(KT >= 1 && KT <= KT_MAX, "PrepK: taps");
    static constexpr int NS = KT - 1;  // inputs a convolution state keeps
    PrepArgs a;
    int nq = 0, nk = 0, nrows = 0, nrwg = 0, nseg = 0, qld = 0, kvld = 0, rld = 0, kd = 0;
    B70_SWA_PROPS
    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int lane = (int)sg.get_local_linear_id(), s = (int)sg.get_group_linear_id();
        const int wg = (int)it.get_group(0);
        if (wg >= nrwg) { table(sg, lane, s, wg - nrwg); return; }
        const int row = wg * 8 + s;
        if (row >= nrows) return;
        if (row < nq) { q_row(sg, lane, row); return; }
        int r = row - nq;
        if (r < 2 * nk) { kv_row(sg, lane, r >= nk, r >= nk ? r - nk : r); return; }
        r_row(sg, lane, r - 2 * nk);
    }
    void q_row(sycl::sub_group sg, int lane, int g) const {
        const int t = a.q0 + g / a.nh, h = g % a.nh;
        float *row = a.Q + (size_t)t * qld + (size_t)h * HD;
        const float *cs = a.q_clip + (size_t)h * HD;
        const float tf = a.full ? a.tau[t] : 1.0f;
        float v[NSV];
#pragma unroll
        for (int k = 0; k < NSV; ++k) v[k] = row[16 * k + lane] * cs[16 * k + lane];
        float tot = 0.0f;
#pragma unroll
        for (int k = 0; k < NSV; ++k) tot += sg_sum(sg, v[k] * v[k]);
        const float f = clip_factor(tot, a.qk_clip);
#pragma unroll
        for (int k = 0; k < NSV; ++k) {
            float x = v[k] * f;
            if (a.full) x = x * tf;
            row[16 * k + lane] = x;
        }
    }
    void kv_row(sycl::sub_group sg, int lane, bool isv, int g) const {
        const int t = g / a.nkvh, h = g % a.nkvh;
        const float *xr = isv ? a.Vr : a.Kr;
        const float *wc = isv ? a.v_conv : a.k_conv;
        const float *dyn = a.full ? (isv ? a.dynV : a.dynK) : nullptr;
        const int soff = isv ? kd : 0;
        // the state after token t: its window's last NS inputs (st_out after the last token, st_tok after the others)
        float *so = t == a.ntok - 1 ? a.st_out : (a.st_tok ? a.st_tok + (size_t)t * a.sst : nullptr);
        // loads first, CK channel groups at a time (all 8 for <= 4 taps): the windows (one base / index select per input:
        // row tt >= 0 of x, else the previous state; no branch between the loads), their taps, the dynamic taps
        constexpr int CK = KT <= 4 ? NSV : NSV / 2;
        float dt[KT], v[NSV];
#pragma unroll
        for (int i = 0; i < KT; ++i) dt[i] = dyn ? dyn[(size_t)t * a.nkvh * KT + (size_t)h * KT + i] : 0.0f;
#pragma unroll
        for (int k0 = 0; k0 < NSV; k0 += CK) {
            float w[CK][KT], cw[CK][KT];
#pragma unroll
            for (int kk = 0; kk < CK; ++kk) {
                const int c = h * HD + 16 * (k0 + kk) + lane;
#pragma unroll
                for (int i = 0; i < KT; ++i) {
                    const int tt = t - NS + i;
                    const bool cur = tt >= 0;
                    const float *base = cur ? xr : a.st_in;
                    const size_t idx = cur ? (size_t)tt * kvld + c : (size_t)(soff + c) * NS + (size_t)(NS + tt);
                    w[kk][i] = base[idx];
                    cw[kk][i] = wc[(size_t)c * KT + i];
                }
            }
#pragma unroll
            for (int kk = 0; kk < CK; ++kk) {
                const int c = h * HD + 16 * (k0 + kk) + lane;
                float s = 0.0f;
#pragma unroll
                for (int i = 0; i < KT; ++i) s = mac(s, w[kk][i], cw[kk][i]);
                if (dyn) {
#pragma unroll
                    for (int lag = 0; lag < KT; ++lag) s = s + w[kk][NS - lag] * dt[lag];
                }
                v[k0 + kk] = (w[kk][NS] + s) * a.kv_scale;
                if (so) {
#pragma unroll
                    for (int i = 0; i < NS; ++i) so[(size_t)(soff + c) * NS + i] = w[kk][1 + i];
                }
            }
        }
        float tot = 0.0f;
#pragma unroll
        for (int k = 0; k < NSV; ++k) tot += sg_sum(sg, v[k] * v[k]);
        const float f = isv ? 1.0f / sycl::sqrt(tot / HD + a.eps) : clip_factor(tot, a.qk_clip);
        const int slot = (a.pos0 + t) & a.km;
        float *xo = isv ? a.Vx : a.Kx;
#pragma unroll
        for (int k = 0; k < NSV; ++k) {
            const int c = h * HD + 16 * k + lane;
            const float x = v[k] * f;
            if (xo) xo[(size_t)t * kd + c] = x;
            if (isv && a.vld > 0) a.Vc[(size_t)c * a.vld + slot] = sycl::half(x);
            else (isv ? a.Vc : a.Kc)[(size_t)slot * kd + c] = sycl::half(x);
        }
    }
    // the R value of lane (lane < nr; others 0) of row (t, h), clip factor applied by the caller: loads only (unconditional,
    // lanes past nr read entry 0 and drop it)
    [[gnu::always_inline]] float r_load(int lane, int t, int h) const {
        const int li = lane < a.nr ? lane : 0;
        const float rv = a.R[(size_t)t * rld + (size_t)h * a.nr + li], cl = a.rel_clip[(size_t)h * a.nr + li];
        return lane < a.nr ? rv * cl : 0.0f;
    }
    // clipped R value: the 128-lane sum is sub-group 0's plus seven +0
    [[gnu::always_inline]] float r_clip(sycl::sub_group sg, float v, float tf) const {
        float tot = 0.0f;
        tot += sg_sum(sg, v * v);
#pragma unroll
        for (int k = 1; k < NSV; ++k) tot += 0.0f;
        float x = v * clip_factor(tot, a.rel_clip_thr);
        if (a.full) x = x * tf;
        return x;
    }
    void r_row(sycl::sub_group sg, int lane, int g) const {
        const int t = a.q0 + g / a.nh, h = g % a.nh;
        const float tf = a.full ? a.tau[t] : 1.0f;
        const float x = r_clip(sg, r_load(lane, t, h), tf);
        if (lane < a.nr) a.Rc[((size_t)t * a.nh + h) * a.nr + lane] = x;
    }
    void table(sycl::sub_group sg, int lane, int s, int w) const {
        const int seg = w % nseg, tile = w / nseg;
        const int d = seg * 128 + 16 * s + lane;
        // loads first: the lane's distance's nr rel_bias values and the tile's TR R rows (rows past nq clamped, unused)
        float b[NR_MAX], rv[TR], tf[TR];
        const float *bp = a.rel_bias + (size_t)d * a.nr;
#pragma unroll
        for (int i = 0; i < NR_MAX; ++i) {
            const float bv = bp[i < a.nr ? i : 0];
            b[i] = i < a.nr ? bv : 0.0f;
        }
#pragma unroll
        for (int rr = 0; rr < TR; ++rr) {
            const int g = sycl::min(tile * TR + rr, nq - 1);
            const int t = a.q0 + g / a.nh, h = g % a.nh;
            rv[rr] = r_load(lane, t, h);
            tf[rr] = a.full ? a.tau[t] : 1.0f;
        }
#pragma unroll
        for (int rr = 0; rr < TR; ++rr) {
            const int g = tile * TR + rr;
            const float x = r_clip(sg, rv[rr], tf[rr]);
            if (g < nq) {
                const int t = a.q0 + g / a.nh, h = g % a.nh;
                const size_t gr = (size_t)t * a.nh + h;
                if (seg == 0 && s == 0 && lane < a.nr) a.Rc[gr * a.nr + lane] = x;
                float acc = 0.0f;
#pragma unroll
                for (int i = 0; i < NR_MAX; ++i)
                    if (i < a.nr) acc = mac(acc, b[i], sycl::select_from_group(sg, x, i));
                a.tab[gr * a.ext + d] = acc;
            }
        }
    }
};

// Decode-shaped prep (steps with a bias table, at most 8 tokens): the latency layout. Work-groups of 128 lanes:
//   [0, ntile): table tiles of TR rows x the segments [seg0, seg0 + S) (TR = 1: one row; TR = 8: 8 consecutive rows,
//               rel_bias kept in registers for all 8), placed first so the longest groups start first; every sub-group
//               clips its tile's R rows itself (lane i = element i, no barrier) and takes 16 distances of each segment
//   then one work-group per Q row, per K row, per V row: lane l = channel l, the 128 sum as sub-group butterflies + 8
//               partials in local memory added in order from 0.0f (one barrier) = the same tree as the sub-group rows
template <int TR, int KT, bool NRF>
struct PrepDecK {  // NRF: nr == NR_MAX (no run-time test per bias term)
    static_assert(KT >= 1 && KT <= KT_MAX, "PrepDecK: taps");
    static constexpr int NS = KT - 1;
    PrepArgs a;
    sycl::local_accessor<float, 1> slm;  // 8 partial sums
    int nq = 0, nk = 0, ntile = 0, nsp = 0, S = 0, nseg = 0, qld = 0, kvld = 0, rld = 0, kd = 0;
    B70_SWA_PROPS
    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int l = (int)it.get_local_id(0), lane = (int)sg.get_local_linear_id(), s = (int)sg.get_group_linear_id();
        const int wg = (int)it.get_group(0);
        if (wg < ntile) { tile(sg, lane, s, wg); return; }
        int g = wg - ntile;
        if (g < nq) { q_row(it, sg, l, s, lane, g); return; }
        g -= nq;
        kv_row(it, sg, l, s, lane, g >= nk, g >= nk ? g - nk : g);
    }
    [[gnu::always_inline]] float wg_sum(sycl::nd_item<1> it, sycl::sub_group sg, int s, int lane, float v) const {
        v = sg_sum(sg, v);
        if (lane == 0) slm[s] = v;
        lbar(it);
        float t = 0.0f;
#pragma unroll
        for (int k = 0; k < NSV; ++k) t += slm[k];
        return t;
    }
    void q_row(sycl::nd_item<1> it, sycl::sub_group sg, int l, int s, int lane, int g) const {
        const int t = a.q0 + g / a.nh, h = g % a.nh;
        float *row = a.Q + (size_t)t * qld + (size_t)h * HD;
        const float tf = a.full ? a.tau[t] : 1.0f;
        const float v = row[l] * a.q_clip[(size_t)h * HD + l];
        const float tot = wg_sum(it, sg, s, lane, v * v);
        float x = v * clip_factor(tot, a.qk_clip);
        if (a.full) x = x * tf;
        row[l] = x;
    }
    void kv_row(sycl::nd_item<1> it, sycl::sub_group sg, int l, int s, int lane, bool isv, int g) const {
        const int t = g / a.nkvh, h = g % a.nkvh, c = h * HD + l;
        const float *xr = isv ? a.Vr : a.Kr;
        const float *wc = isv ? a.v_conv : a.k_conv;
        const float *dyn = a.full ? (isv ? a.dynV : a.dynK) : nullptr;
        const int soff = isv ? kd : 0;
        float w[KT], cw[KT], dt[KT];
#pragma unroll
        for (int i = 0; i < KT; ++i) {
            const int tt = t - NS + i;
            const bool cur = tt >= 0;
            const float *base = cur ? xr : a.st_in;
            const size_t idx = cur ? (size_t)tt * kvld + c : (size_t)(soff + c) * NS + (size_t)(NS + tt);
            w[i] = base[idx];
            cw[i] = wc[(size_t)c * KT + i];
            dt[i] = dyn ? dyn[(size_t)t * a.nkvh * KT + (size_t)h * KT + i] : 0.0f;
        }
        float sum = 0.0f;
#pragma unroll
        for (int i = 0; i < KT; ++i) sum = mac(sum, w[i], cw[i]);
        if (dyn) {
#pragma unroll
            for (int lag = 0; lag < KT; ++lag) sum = sum + w[NS - lag] * dt[lag];
        }
        const float v = (w[NS] + sum) * a.kv_scale;
        float *so = t == a.ntok - 1 ? a.st_out : (a.st_tok ? a.st_tok + (size_t)t * a.sst : nullptr);
        if (so) {
#pragma unroll
            for (int i = 0; i < NS; ++i) so[(size_t)(soff + c) * NS + i] = w[1 + i];
        }
        const float tot = wg_sum(it, sg, s, lane, v * v);
        const float f = isv ? 1.0f / sycl::sqrt(tot / HD + a.eps) : clip_factor(tot, a.qk_clip);
        const float x = v * f;
        const int slot = (a.pos0 + t) & a.km;
        float *xo = isv ? a.Vx : a.Kx;
        if (xo) xo[(size_t)t * kd + c] = x;
        if (isv && a.vld > 0) a.Vc[(size_t)c * a.vld + slot] = sycl::half(x);
        else (isv ? a.Vc : a.Kc)[(size_t)slot * kd + c] = sycl::half(x);
    }
    void tile(sycl::sub_group sg, int lane, int s, int w) const {
        const int rt = w / nsp, sp = w % nsp;
        const int g0 = rt * TR, seg0 = sp * S, seg1 = sycl::min(seg0 + S, nseg);
        const int nr = NRF ? NR_MAX : a.nr;
        // loads first: the tile's R rows (rows past nq clamped, unused), the first segment's rel_bias values. Row g is
        // (token q0 + g / nh, head g % nh): one division for the tile, then the heads step and wrap
        float rv[TR], tf[TR], b[NR_MAX];
        const int li = lane < nr ? lane : 0;
        const int gc0 = sycl::min(g0, nq - 1);
        int tr = a.q0 + gc0 / a.nh, hr = gc0 % a.nh;
        int trow[TR], hrow[TR];
#pragma unroll
        for (int r = 0; r < TR; ++r) {
            trow[r] = tr; hrow[r] = hr;
            if (g0 + r + 1 < nq && ++hr == a.nh) { hr = 0; ++tr; }  // (rows past nq repeat the last one)
        }
#pragma unroll
        for (int r = 0; r < TR; ++r) {
            const float x = a.R[(size_t)trow[r] * rld + (size_t)hrow[r] * nr + li], cl = a.rel_clip[(size_t)hrow[r] * nr + li];
            rv[r] = lane < nr ? x * cl : 0.0f;
            tf[r] = a.full ? a.tau[trow[r]] : 1.0f;
        }
        auto load_b = [&](int seg) {
            const float *bp = a.rel_bias + (size_t)(seg * 128 + 16 * s + lane) * nr;
#pragma unroll
            for (int i = 0; i < NR_MAX; ++i) {
                const float bv = bp[i < nr ? i : 0];
                b[i] = i < nr ? bv : 0.0f;
            }
        };
        load_b(seg0);
        const size_t trow0 = (size_t)a.q0 * a.nh + (size_t)g0;  // table row of g0 (= token * nh + head)
#pragma unroll
        for (int r = 0; r < TR; ++r) {  // the clipped values (R-row arithmetic: sub-group sum + seven +0)
            float tot = 0.0f;
            tot += sg_sum(sg, rv[r] * rv[r]);
#pragma unroll
            for (int k = 1; k < NSV; ++k) tot += 0.0f;
            float x = rv[r] * clip_factor(tot, a.rel_clip_thr);
            if (a.full) x = x * tf[r];
            rv[r] = x;
            if (sp == 0 && s == 0 && lane < nr && g0 + r < nq) a.Rc[(trow0 + (size_t)r) * nr + lane] = x;
        }
        for (int seg = seg0; seg < seg1; ++seg) {
            if (seg != seg0) load_b(seg);
            const int d = seg * 128 + 16 * s + lane;
#pragma unroll
            for (int r = 0; r < TR; ++r) {
                if (g0 + r < nq) {
                    float acc = 0.0f;
#pragma unroll
                    for (int i = 0; i < NR_MAX; ++i)
                        if (NRF || i < nr) acc = mac(acc, b[i], sycl::select_from_group(sg, rv[r], i));
                    a.tab[(trow0 + (size_t)r) * a.ext + d] = acc;
                }
            }
        }
    }
};

} // namespace detail

inline int bias_segments(int ext, int live) { return live <= 0 || live >= ext ? ext / 128 : (live + 127) / 128; }

inline void launch_prep(sycl::queue &q, const PrepArgs &a) {
    using namespace detail;
    const char *who = "launch_prep";
    need(a.ntok >= 1 && a.nh >= 1 && a.nkvh >= 1 && a.nh % a.nkvh == 0, who, "shape");
    need(a.q0 >= 0 && a.q0 < a.ntok, who, "q0");
    need(a.nr >= 1 && a.nr <= NR_MAX, who, "nr must be 1..16");
    need(a.ktaps >= 1 && a.ktaps <= KT_MAX, who, "ktaps must be 1..8");
    need(a.Q && a.q_clip && a.Kr && a.Vr && a.k_conv && a.v_conv && a.Kc && a.Vc && a.R && a.Rc && a.rel_clip, who,
         "null tensor");
    need(a.ktaps == 1 || (a.st_in && a.st_out && a.st_in != a.st_out), who, "states (double buffer)");
    need(!a.full || (a.tau && a.dynK && a.dynV), who, "full layers need tau and dynamic taps");
    need(!a.st_tok || a.sst >= (size_t)2 * a.nkvh * HD * (size_t)(a.ktaps - 1), who, "st_tok stride");
    need(a.vld == 0 || (a.vld > 0 && a.vld % 16 == 0), who, "vld");
    const uint64_t km_slots = (a.km == 0x7fffffff) ? 0ULL : ((uint64_t)a.km + 1ULL);
    need(a.km > 0 && (a.km == 0x7fffffff || ((km_slots & (km_slots - 1ULL)) == 0ULL)), who,
         "km + 1 must be a power of two (or 0x7fffffff)");
    need(a.km == 0x7fffffff || (uint64_t)a.ntok <= km_slots, who, "ntok exceeds ring cache slots");
    need(a.pos0 >= 0 && (int64_t)a.pos0 + a.ntok <= (int64_t)std::numeric_limits<int>::max() - 256, who, "positions");
    const int kd = a.nkvh * HD;
    const int qld = a.q_ld > 0 ? a.q_ld : a.nh * HD, kvld = a.kv_ld > 0 ? a.kv_ld : kd, rld = a.r_ld > 0 ? a.r_ld : a.nh * a.nr;
    need(qld >= a.nh * HD && kvld >= kd && rld >= a.nh * a.nr, who, "row strides");
    const size_t nq = mul_ck((size_t)(a.ntok - a.q0), (size_t)a.nh, who), nk = mul_ck((size_t)a.ntok, (size_t)a.nkvh, who);
    const bool table = a.tab != nullptr;
    if (table) need(a.rel_bias && a.ext >= 128 && a.ext % 128 == 0, who, "table: ext must be a positive multiple of 128");
    const size_t nrows = nq + 2 * nk + (table ? 0 : nq);
    if (table && a.ntok - a.q0 <= 8) {
        // decode shape (see PrepDecK): per-row tiles over every live segment (1 token: one segment per tile), or 8-row x
        // 2-segment tiles when 6-8 tokens read more than 4 segments
        const int nseg = bias_segments(a.ext, a.tab_live);
        const bool wide = a.ntok - a.q0 >= 6 && nseg >= 5;
        const int TRr = wide ? 8 : 1, S = wide ? 2 : (a.ntok - a.q0 == 1 ? 1 : nseg);
        const int nsp = (nseg + S - 1) / S;
        const size_t ntile = mul_ck((nq + TRr - 1) / TRr, (size_t)nsp, who), ngr = ntile + nq + 2 * nk;
        need(ngr < (size_t)std::numeric_limits<int>::max() / 128, who, "too many rows");
        const sycl::nd_range<1> nd(ngr * 128, 128);
        auto go = [&]<int KT>() {
            ::b70::prof_emit(q.submit([&](sycl::handler &h) {
                sycl::local_accessor<float, 1> slm(NSV, h);
                auto k = [&]<int TRk, bool NRF>() {
                    h.parallel_for(nd, PrepDecK<TRk, KT, NRF>{a, slm, (int)nq, (int)nk, (int)ntile, nsp, S, nseg, qld, kvld, rld, kd});
                };
                if (wide) { if (a.nr == NR_MAX) k.template operator()<8, true>(); else k.template operator()<8, false>(); }
                else { if (a.nr == NR_MAX) k.template operator()<1, true>(); else k.template operator()<1, false>(); }
            }));
        };
        switch (a.ktaps) {
        case 1: go.template operator()<1>(); break;
        case 2: go.template operator()<2>(); break;
        case 3: go.template operator()<3>(); break;
        case 4: go.template operator()<4>(); break;
        case 5: go.template operator()<5>(); break;
        case 6: go.template operator()<6>(); break;
        case 7: go.template operator()<7>(); break;
        default: go.template operator()<8>(); break;
        }
        return;
    }
    constexpr int TR = 8;
    const int nseg = table ? bias_segments(a.ext, a.tab_live) : 0;
    const size_t nrwg = round_up(nrows, 8) / 8, ntwg = table ? mul_ck(round_up(nq, TR) / TR, (size_t)nseg, who) : 0;
    need(nrows < (size_t)std::numeric_limits<int>::max() / 2 && nrwg + ntwg < (size_t)std::numeric_limits<int>::max() / 128,
         who, "too many rows");
    const sycl::nd_range<1> nd((nrwg + ntwg) * 128, 128);
    auto go = [&]<int KT>() {
        PrepK<TR, KT> k{a, (int)nq, (int)nk, (int)nrows, (int)nrwg, nseg, qld, kvld, rld, kd};
        ::b70::prof_emit(q.parallel_for(nd, k));
    };
    switch (a.ktaps) {  // the tap count is a template argument: every window index is a constant (no private memory)
    case 1: go.template operator()<1>(); break;
    case 2: go.template operator()<2>(); break;
    case 3: go.template operator()<3>(); break;
    case 4: go.template operator()<4>(); break;
    case 5: go.template operator()<5>(); break;
    case 6: go.template operator()<6>(); break;
    case 7: go.template operator()<7>(); break;
    default: go.template operator()<8>(); break;
    }
}

// =====================================================================================================================
// Attention. Caches as launch_prep writes them: K[slot][nkvh HD], V transposed [nkvh HD][vld], slot = position & km
// (km + 1 a multiple of 128 when a ring). Q rows [ntok][q_ld] (prepped), sinks [ntok][sink_ld], gate / out
// [ntok][nh HD]. The bias term of a (row, key) comes from tab (prep's table, [ntok nh][ext]) when given, else from Rc and
// rel_bias (the same chain, computed where the score is made).
struct AttnArgs {
    int ntok = 0, pos0 = 0, nh = 0, nkvh = 0;
    int win = 0;              // > 0: keys [max(0, p - win + 1), p], windowed definition; 0: keys [0, p], flash definition
    int ext = 0;              // bias distances (rel extent)
    float scale = 0.0f;       // 1 / sqrt(HD)
    const float *Q = nullptr; int q_ld = 0;
    const sycl::half *K = nullptr, *Vt = nullptr;
    int vld = 0, km = 0x7fffffff;
    const float *tab = nullptr;
    const float *Rc = nullptr, *rel_bias = nullptr;
    int nr = 16;
    const float *sink = nullptr; int sink_ld = 0;
    const float *gate = nullptr;
    float *out = nullptr;
};

namespace detail {

template <class T> [[gnu::always_inline]] inline T *gptr(T *p) {
    return sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(p).get();
}
// the arguments with every pointer cast to the global address space (loads through a generic pointer test its space)
[[gnu::always_inline]] inline AttnArgs gview(AttnArgs a) {
    a.Q = gptr(a.Q); a.K = gptr(a.K); a.Vt = gptr(a.Vt); a.tab = gptr(a.tab); a.Rc = gptr(a.Rc);
    a.rel_bias = gptr(a.rel_bias); a.sink = gptr(a.sink); a.gate = gptr(a.gate); a.out = gptr(a.out);
    return a;
}
// one aligned vector load of N elements at p (p a multiple of the vector's alignment: the launchers check the bases, the
// offsets are multiples of N): the bytes copied into the vector (no type punning); sycl::vec::load issues N scalar loads
template <class T, int N> [[gnu::always_inline]] inline sycl::vec<T, N> ldv(const T *p) {
    using V = sycl::vec<T, N>;
    static_assert(std::is_trivially_copyable_v<V> && sizeof(V) == sizeof(T) * N, "ldv: vector layout");
    V v;
    std::memcpy(static_cast<void *>(&v), __builtin_assume_aligned(gptr(p), alignof(V)), sizeof(V));
    return v;
}
template <int N> [[gnu::always_inline]] inline sycl::vec<sycl::half, N> ldh(const sycl::half *p) { return ldv<sycl::half, N>(p); }
template <int N> [[gnu::always_inline]] inline sycl::vec<float, N> ldf(const float *p) { return ldv<float, N>(p); }
// 16 halves as two 8-wide loads (p 16-byte aligned); element u as a float
struct H16 {
    sycl::vec<sycl::half, 8> lo, hi;
    [[gnu::always_inline]] float operator[](int u) const { return (float)(u < 8 ? lo[u & 7] : hi[u & 7]); }
};
[[gnu::always_inline]] inline H16 ldh16(const sycl::half *p) { return H16{ldh<8>(p), ldh<8>(p + 8)}; }
// lane l reads acc[off + l] through a local-space pointer to row off (one scalar base per sub-group, lane as offset)
[[gnu::always_inline]] inline float slm_row(const sycl::local_accessor<float, 1> &acc, int off, int lane) {
    return (acc.get_multi_ptr<sycl::access::decorated::yes>() + off)[lane];
}
// the bias of distance dist for the row whose clipped R values start at rc (nr values): sum_i mac(rel_bias[dist][i], rc[i])
[[gnu::always_inline]] inline float rel_term(const float *rel_bias, const float *rc, int nr, int dist) {
    const float *br = rel_bias + (size_t)dist * nr;
    float tb = 0.0f;
    if (nr == NR_MAX) {
#pragma unroll
        for (int i = 0; i < NR_MAX / 4; ++i) {
            const sycl::vec<float, 4> b = ldf<4>(br + 4 * i), r = ldf<4>(rc + 4 * i);
#pragma unroll
            for (int k = 0; k < 4; ++k) tb = mac(tb, b[k], r[k]);
        }
    } else {
        for (int i = 0; i < nr; ++i) tb = mac(tb, br[i], rc[i]);
    }
    return tb;
}
// the score's bias term of (row, dist), dist < ext
[[gnu::always_inline]] inline float bias_of(const AttnArgs &a, size_t row, int dist) {
    return a.tab ? a.tab[row * a.ext + dist] : rel_term(a.rel_bias, a.Rc + row * a.nr, a.nr, dist);
}
// the prompt tiles without a table and with nr == NR_MAX (FR): the bias row of a distance loaded once for the G heads of
// a query, then rel_term's products for each head (the same values in the same order)
struct RelRow {
    sycl::vec<float, 4> b[NR_MAX / 4];
};
[[gnu::always_inline]] inline RelRow rel_row(const float *rel_bias, int dist) {
    RelRow r;
    const float *br = rel_bias + (size_t)dist * NR_MAX;
#pragma unroll
    for (int i = 0; i < NR_MAX / 4; ++i) r.b[i] = ldf<4>(br + 4 * i);
    return r;
}
[[gnu::always_inline]] inline float rel_dot(const RelRow &rb, const float *rc) {
    float tb = 0.0f;
#pragma unroll
    for (int i = 0; i < NR_MAX / 4; ++i) {
        const sycl::vec<float, 4> r = ldf<4>(rc + 4 * i);
#pragma unroll
        for (int k = 0; k < 4; ++k) tb = mac(tb, rb.b[i][k], r[k]);
    }
    return tb;
}
// the bias of (row, dist) with a short loop (table, or nr products in order): the prompt tiles' general case
[[gnu::always_inline]] inline float bias_small(const AttnArgs &a, size_t row, int dist) {
    if (a.tab) return a.tab[row * a.ext + dist];
    const float *br = a.rel_bias + (size_t)dist * a.nr, *rc = a.Rc + row * a.nr;
    float tb = 0.0f;
#pragma nounroll
    for (int i = 0; i < a.nr; ++i) tb = mac(tb, br[i], rc[i]);
    return tb;
}
// s[g] += the bias of rows row0 + g at distance dist < ext; FR: rel_bias's row loaded once for the G rows
template <int G, bool FR>
[[gnu::always_inline]] inline void add_bias(const AttnArgs &a, size_t row0, int dist, float (&s)[G]) {
    if constexpr (FR) {
        const RelRow rb = rel_row(a.rel_bias, dist);
#pragma unroll
        for (int g = 0; g < G; ++g) s[g] = s[g] + rel_dot(rb, a.Rc + (row0 + g) * NR_MAX);
    } else {
#pragma unroll
        for (int g = 0; g < G; ++g) s[g] = s[g] + bias_small(a, row0 + g, dist);
    }
}

// the window decode kernel's arguments. DecArgs: only the fields it reads (each hardware thread loads the argument block
// at its start); DecArgsFull: the whole AttnArgs. Both give attn() and the strides
struct DecArgs {
    const float *Q, *tab, *Rc, *rel_bias, *sink, *gate;
    const sycl::half *K, *Vt;
    float *out;
    int pos0, nh, nkvh, win, ext, vld, km, nr, kd, qld, sld;
    float scale;
    static DecArgs of(const AttnArgs &a, int kd, int qld, int sld) {
        return DecArgs{a.Q, a.tab, a.Rc, a.rel_bias, a.sink, a.gate, a.K, a.Vt, a.out,
                       a.pos0, a.nh, a.nkvh, a.win, a.ext, a.vld, a.km, a.nr, kd, qld, sld, a.scale};
    }
    AttnArgs attn() const {
        AttnArgs a{};
        a.Q = Q; a.tab = tab; a.Rc = Rc; a.rel_bias = rel_bias; a.sink = sink; a.gate = gate; a.K = K; a.Vt = Vt; a.out = out;
        a.pos0 = pos0; a.nh = nh; a.nkvh = nkvh; a.win = win; a.ext = ext; a.vld = vld; a.km = km; a.nr = nr; a.scale = scale;
        return a;
    }
};
struct DecArgsFull {
    AttnArgs a;
    int kd, qld, sld;
    static DecArgsFull of(const AttnArgs &a, int kd, int qld, int sld) { return DecArgsFull{a, kd, qld, sld}; }
    AttnArgs attn() const { return a; }
};

// ---- windowed layers, steps of 1..8 tokens: one work-group of WGS threads per (token, KV head, channel split) ----------
// Thread l = key lo + l: the G scores (16-lane q reads selected per d), S in local memory with each sub-group's
// maxima; the row maximum (+ sink); the exponentials and the 128-thread lane-strided sums (thread a of row g sums keys
// lo + a + 128 m); 1 / total (1024-thread groups: P = e * (1 / total) written once per key, Win #62 attn_win_norm_once;
// 512: multiplied as P.V reads them, the same products); P.V per (block, channel) of the CS-th channel split, keys
// ascending within each 128-position block, parts of the split's CH channels; the blocks added ascending from 0.0f,
// times the gate. Up to WGS keys per row (nk <= WGS), G * 128 <= WGS. TAB: the bias from the table only.
template <int G, int CS, int WGS, bool TAB>
struct WinDecK {
    static constexpr int NS = WGS / SG, NB = WGS / PVB + 1, CH = HD / CS;
    static constexpr bool NO = WGS > 512;  // normalize the exponentials once before P.V
    static_assert(G >= 1 && G * 128 <= WGS && HD % CS == 0 && CH % SG == 0 && (NB - 1) * CH <= WGS, "WinDecK shape");
    // CS 1 (3..8 tokens): the slim block and l from the sub-group; CS 2 (1..2 tokens): the full block, l the local id.
    // Each is the faster code for its geometry (measured, the same values: 8 tokens 1.012 -> 1.004 x Win #62; 1 token
    // at 5000 keys 1.0 -> 0.987; the other way round each loses 1-2 %)
    static constexpr bool SLIM = CS == 1;
    using Args = std::conditional_t<SLIM, DecArgs, DecArgsFull>;
    Args args;
    sycl::local_accessor<float, 1> qs, S, part, red, st;
    B70_SWA_PROPS
    void operator()(sycl::nd_item<1> it) const {
        const AttnArgs a = gview(args.attn());
        const int kd = args.kd, qld = args.qld, sld = args.sld;
        const auto sg = it.get_sub_group();
        const int lane = (int)sg.get_local_linear_id(), sgi = (int)sg.get_group_linear_id();
        const int l = SLIM ? sgi * SG + lane : (int)it.get_local_id(0);
        const int gq = (int)it.get_group(0), cs = gq % CS, grp = gq / CS, t = grp / a.nkvh, kvh = grp % a.nkvh;
        const int p = a.pos0 + t, lo = sycl::max(0, p - a.win + 1), nk = p - lo + 1;
        const size_t row0 = (size_t)t * a.nh + (size_t)kvh * G;  // the G rows (t, kvh G + g)
        if (l < G * HD) qs[l] = a.Q[(size_t)t * qld + (size_t)kvh * G * HD + l];
        lbar(it);
        { // scores
            const int j = lo + l;
            const bool in = l < nk;
            float sc[G];
#pragma unroll
            for (int g = 0; g < G; ++g) sc[g] = 0.0f;
            if (sycl::any_of_group(sg, in)) {
                const sycl::half *kr = a.K + (size_t)((in ? j : p) & a.km) * kd + (size_t)kvh * HD;
#pragma unroll
                for (int d0 = 0; d0 < HD; d0 += SG) {
                    const sycl::vec<sycl::half, 16> kk = ldh<16>(kr + d0);
                    float qv[G];
#pragma unroll
                    for (int g = 0; g < G; ++g) qv[g] = qs[g * HD + d0 + lane];
#pragma unroll
                    for (int u = 0; u < SG; ++u) {
                        const float kf = (float)kk[u];
#pragma unroll
                        for (int g = 0; g < G; ++g) sc[g] = mac(sc[g], sycl::select_from_group(sg, qv[g], u), kf);
                    }
                }
            }
            const int dist = p - j;
#pragma unroll
            for (int g = 0; g < G; ++g) {
                float v = sc[g] * a.scale;
                if (in && dist < a.ext) {
                    if constexpr (TAB) v = v + a.tab[(row0 + g) * a.ext + dist];
                    else v = v + bias_of(a, row0 + g, dist);
                }
                v = in ? v : -INFINITY;
                S[g * WGS + l] = v;
                const float m = sg_max(sg, v);
                if (lane == 0) red[g * NS + sgi] = m;
            }
        }
        lbar(it);
        if (l < G) { // the maximum (any order) with the sink
            float mx = -INFINITY;
            for (int i = 0; i < NS; ++i) mx = sycl::fmax(mx, red[l * NS + i]);
            st[l] = sycl::fmax(mx, a.sink[(size_t)t * sld + kvh * G + l]);
        }
        lbar(it);
        if (l < G * 128) { // exponentials and the lane-strided sums: row l / 128, thread l % 128
            const int g = l / 128, ta = l % 128;
            const float mx = st[g];
            float acc = 0.0f;
            for (int i = ta; i < nk; i += 128) {
                const float e = sycl::exp(S[g * WGS + i] - mx);
                S[g * WGS + i] = e;
                acc += e;
            }
            acc = sg_sum(sg, acc);
            if (lane == 0) red[g * NS + ta / SG] = acc;
        }
        lbar(it);
        if (l < G) {
            float tt = 0.0f;
            for (int i = 0; i < 128 / SG; ++i) tt += red[l * NS + i];
            st[G + l] = 1.0f / (tt + sycl::exp(a.sink[(size_t)t * sld + kvh * G + l] - st[l]));
        }
        lbar(it);
        if constexpr (NO) { // P = e * (1 / total) once per key
            if (l < nk) {
                float iv[G];
#pragma unroll
                for (int g = 0; g < G; ++g) iv[g] = st[G + g];
#pragma unroll
                for (int g = 0; g < G; ++g) S[g * WGS + l] = S[g * WGS + l] * iv[g];
            }
            lbar(it);
        }
        const int nb = p / PVB - lo / PVB + 1;
        if (l < sycl::min(nb, NB - 1) * CH) {
            const int bi = l / CH, lc = l % CH;
            pv_block(a, sg, lane, bi, lc, cs, kvh, lo, p);
            if (nb == NB && bi == 0) pv_block(a, sg, lane, NB - 1, lc, cs, kvh, lo, p);
        }
        lbar(it);
        if (l < G * CH) { // the blocks in order, then the gate
            const int g = l / CH, c = cs * CH + l % CH;
            float acc = 0.0f;
            for (int bi = 0; bi < nb; ++bi) acc += part[(g * NB + bi) * CH + l % CH];
            const size_t i = (row0 + g) * HD + c;
            a.out[i] = acc * sigmoid_gate(a.gate[i]);
        }
    }
    // block bi's part of channel c: keys [max(lo, kb), min(p, kb + 127)] ascending from 0.0f, P = e * (1 / total)
    [[gnu::always_inline]] void pv_block(const AttnArgs &a, sycl::sub_group sg, int lane, int bi, int lc, int cs, int kvh, int lo, int p) const {
        const int c = cs * CH + lc;
        const int kb = (lo / PVB + bi) * PVB, ja = sycl::max(lo, kb), jb = sycl::min(p, kb + PVB - 1);
        const sycl::half *vr = a.Vt + (size_t)(kvh * HD + c) * a.vld;
        float iv[G], acc[G];
#pragma unroll
        for (int g = 0; g < G; ++g) { iv[g] = st[G + g]; acc[g] = 0.0f; }  // P = NO ? S : S * iv
        if (ja == kb && jb == kb + PVB - 1) {
#pragma unroll
            for (int j0 = 0; j0 < PVB; j0 += SG) {
                const sycl::vec<sycl::half, 16> vv = ldh<16>(vr + ((kb + j0) & a.km));
                const int rel = (kb - lo) + j0 + lane;
                float pv[G];
#pragma unroll
                for (int g = 0; g < G; ++g) pv[g] = NO ? S[g * WGS + rel] : S[g * WGS + rel] * iv[g];
#pragma unroll
                for (int u = 0; u < SG; ++u) {
                    const float vf = (float)vv[u];
#pragma unroll
                    for (int g = 0; g < G; ++g) acc[g] = mac(acc[g], sycl::select_from_group(sg, pv[g], u), vf);
                }
            }
        } else if (ja <= jb) {
            for (int j0 = (ja - kb) & ~(SG - 1); kb + j0 <= jb; j0 += SG) {
                const int g0 = kb + j0;
                if (g0 >= ja && g0 + SG - 1 <= jb) {
                    const sycl::vec<sycl::half, 16> vv = ldh<16>(vr + (g0 & a.km));
                    const int rel = (g0 - lo) + lane;
                    float pv[G];
#pragma unroll
                    for (int g = 0; g < G; ++g) pv[g] = NO ? S[g * WGS + rel] : S[g * WGS + rel] * iv[g];
#pragma unroll
                    for (int u = 0; u < SG; ++u) {
                        const float vf = (float)vv[u];
#pragma unroll
                        for (int g = 0; g < G; ++g) acc[g] = mac(acc[g], sycl::select_from_group(sg, pv[g], u), vf);
                    }
                } else {
                    for (int j = sycl::max(ja, g0); j <= sycl::min(jb, g0 + SG - 1); ++j) {
                        const float vf = (float)vr[j & a.km];
                        const int rel = j - lo;
#pragma unroll
                        for (int g = 0; g < G; ++g) acc[g] = mac(acc[g], NO ? S[g * WGS + rel] : (S[g * WGS + rel] * iv[g]), vf);
                    }
                }
            }
        }
#pragma unroll
        for (int g = 0; g < G; ++g) part[(g * NB + bi) * CH + lc] = acc[g];
    }
};

// ---- windowed layers, any step (prompts): MT queries x G heads per work-group of 128 threads, any window ----------
// Scores through a global scratch (rows x span floats per work-group, entries outside a row's window hold 0), each
// sub-group's row maxima in local memory; one sub-group per row for the softmax (lane `lane` plays threads 16 s + lane of
// the 128-thread sum, s ascending); P.V with thread = channel over all keys of the tile in 16-key groups (keys outside a
// row's window add 0 * v), the running block sum flushed into the total at each 128-position boundary (blocks
// ascending from 0.0f), times the gate. span >= window + MT + 14, a multiple of 16.
template <int MT, int G, bool FR>
struct WinTileK {
    static constexpr int NR = MT * G, NSG = 128 / SG;
    AttnArgs args;
    sycl::local_accessor<float, 1> Ml;
    float *scr = nullptr;
    int span = 0, kd = 0, qld = 0, sld = 0;
    B70_SWA_PROPS
    void operator()(sycl::nd_item<1> it) const {
        const AttnArgs a = gview(args);
        const auto sg = it.get_sub_group();
        const int lane = (int)sg.get_local_linear_id(), sgi = (int)sg.get_group_linear_id();
        const int qb = (int)it.get_group(0) / a.nkvh, kvh = (int)it.get_group(0) % a.nkvh;
        float *gS = gptr(scr) + (size_t)it.get_group(0) * NR * span;
        const int t0 = qb * MT, tn = sycl::min(MT, a.ntok - t0);
        const int pf = a.pos0 + t0, pl = pf + tn - 1;
        const int lof = sycl::max(0, pf - a.win + 1), jb0 = lof & ~15;
        const int ngr = (pl - jb0) / SG + 1;
        float rmx[NR];
#pragma unroll
        for (int r = 0; r < NR; ++r) rmx[r] = -INFINITY;
        for (int gr = sgi; gr < ngr; gr += NSG) {
            const int j = jb0 + gr * SG + lane, jc = sycl::min(j, pl);
            const sycl::half *kr = a.K + (size_t)(jc & a.km) * kd + (size_t)kvh * HD;
            float acc[NR];
#pragma unroll
            for (int r = 0; r < NR; ++r) acc[r] = 0.0f;
#pragma unroll
            for (int d0 = 0; d0 < HD; d0 += SG) {
                const sycl::vec<sycl::half, 16> kk = ldh<16>(kr + d0);
                float ql[NR];
#pragma unroll
                for (int m = 0; m < MT; ++m) {
                    const int t = t0 + sycl::min(m, tn - 1);
#pragma unroll
                    for (int g = 0; g < G; ++g) ql[m * G + g] = a.Q[(size_t)t * qld + (size_t)(kvh * G + g) * HD + d0 + lane];
                }
#pragma unroll
                for (int u = 0; u < SG; ++u) {
                    const float kf = (float)kk[u];
#pragma unroll
                    for (int r = 0; r < NR; ++r) acc[r] = mac(acc[r], sycl::select_from_group(sg, ql[r], u), kf);
                }
            }
#pragma unroll
            for (int m = 0; m < MT; ++m) {
                const int t = t0 + sycl::min(m, tn - 1), p = a.pos0 + t, lo = sycl::max(0, p - a.win + 1);
                const bool in = m < tn && j >= lo && j <= p;
                const int dist = p - j;
                float sv[G];
#pragma unroll
                for (int g = 0; g < G; ++g) sv[g] = acc[m * G + g] * a.scale;
                if (in && dist < a.ext) add_bias<G, FR>(a, (size_t)t * a.nh + kvh * G, dist, sv);
#pragma unroll
                for (int g = 0; g < G; ++g) {
                    gS[(size_t)(m * G + g) * span + (j - jb0)] = in ? sv[g] : 0.0f;
                    if (in) rmx[m * G + g] = sycl::fmax(rmx[m * G + g], sv[g]);
                }
            }
        }
#pragma unroll
        for (int r = 0; r < NR; ++r) {
            const float v = sg_max(sg, rmx[r]);
            if (lane == 0) Ml[sgi * NR + r] = v;
        }
        sycl::group_barrier(it.get_group());  // (scores in global scratch: fence it too)
        for (int r = sgi; r < NR; r += NSG) { // softmax, one sub-group per row
            const int m = r / G;
            if (m >= tn) { if (lane == 0) Ml[NSG * NR + r] = 0.0f; continue; }
            const int t = t0 + m, p = a.pos0 + t, l0 = sycl::max(0, p - a.win + 1);
            float *Sr = gS + (size_t)r * span;
            float mx = -INFINITY;
#pragma unroll
            for (int s8 = 0; s8 < NSG; ++s8) mx = sycl::fmax(mx, Ml[s8 * NR + r]);
            const float sk = a.sink[(size_t)t * sld + kvh * G + r % G];
            mx = sycl::fmax(mx, sk);
            float tot = 0.0f;
#pragma unroll
            for (int s8 = 0; s8 < 128 / SG; ++s8) {
                float acc = 0.0f;
                for (int j = l0 + SG * s8 + lane; j <= p; j += 128) {
                    const float e = sycl::exp(Sr[j - jb0] - mx);
                    Sr[j - jb0] = e;
                    acc += e;
                }
                tot += sg_sum(sg, acc);
            }
            tot = tot + sycl::exp(sk - mx);
            if (lane == 0) Ml[NSG * NR + r] = 1.0f / tot;
        }
        sycl::group_barrier(it.get_group());  // (scores in global scratch: fence it too)
        const int c = (int)it.get_local_id(0);
        const sycl::half *vrow = a.Vt + (size_t)(kvh * HD + c) * a.vld;
        float acc[NR], tt[NR], ivr[NR];
#pragma unroll
        for (int r = 0; r < NR; ++r) { acc[r] = 0.0f; tt[r] = 0.0f; ivr[r] = Ml[NSG * NR + r]; }
        int j = jb0;
        for (; j + 15 <= pl; j += SG) {
            if ((j & (PVB - 1)) == 0) {
#pragma unroll
                for (int r = 0; r < NR; ++r) { tt[r] += acc[r]; acc[r] = 0.0f; }
            }
            float pv[NR];
#pragma unroll
            for (int r = 0; r < NR; ++r) pv[r] = gS[(size_t)r * span + (j - jb0) + lane] * ivr[r];
            const sycl::vec<sycl::half, 16> vv = ldh<16>(vrow + (j & a.km));
#pragma unroll
            for (int u = 0; u < SG; ++u) {
                const float vf = (float)vv[u];
#pragma unroll
                for (int r = 0; r < NR; ++r) acc[r] = mac(acc[r], sycl::select_from_group(sg, pv[r], u), vf);
            }
        }
        for (; j <= pl; ++j) {
            if ((j & (PVB - 1)) == 0) {
#pragma unroll
                for (int r = 0; r < NR; ++r) { tt[r] += acc[r]; acc[r] = 0.0f; }
            }
            const float vf = (float)vrow[j & a.km];
#pragma unroll
            for (int r = 0; r < NR; ++r) acc[r] = mac(acc[r], gS[(size_t)r * span + (j - jb0)] * ivr[r], vf);
        }
#pragma unroll
        for (int r = 0; r < NR; ++r) tt[r] += acc[r];
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            if (m >= tn) break;
#pragma unroll
            for (int g = 0; g < G; ++g) {
                const size_t i = ((size_t)(t0 + m) * a.nh + kvh * G + g) * HD + c;
                a.out[i] = tt[m * G + g] * sigmoid_gate(a.gate[i]);
            }
        }
    }
};

// ---- full layers (flash definition), blocks as parts: a work-group = NT tokens x G heads x one 128-key block -------
// Sub-group s scores keys kb + 16 s + lane for all NT G rows (its share of each row's block maximum to local memory),
// then the block maximum, the exponentials (0 past a row's position) once into local memory; every lane (= channel)
// runs the block's P.V for all rows, keys ascending from 0.0f; l_b = lane sums over g then the xor tree. Writes
// part[((row) nblk + b) HD + c], pml[2 ((row) nblk + b) + {0, 1}] = (m_b, l_b) for blocks b0 + b <= the row's block.
template <int G, int NT>
struct FlashPartK {
    static constexpr int NR = NT * G, KG = PVB / SG;
    AttnArgs args;
    sycl::local_accessor<float, 1> sx, smx;
    float *part = nullptr, *pml = nullptr;
    int nblk = 0, b0 = 0, t_first = 0, ntk = 0, kd = 0, qld = 0;  // rows of tokens [t_first, t_first + ntk)
    B70_SWA_PROPS
    void operator()(sycl::nd_item<1> it) const {
        const AttnArgs a = gview(args);
        const auto sg = it.get_sub_group();
        const int lane = (int)sg.get_local_linear_id(), sgi = (int)sg.get_group_linear_id(), c = (int)it.get_local_id(0);
        const int gid = (int)it.get_group(0), b = gid % nblk, kvh = (gid / nblk) % a.nkvh, rg = gid / nblk / a.nkvh;
        const int kb = (b0 + b) * PVB, tl0 = t_first + rg * NT, tlast = sycl::min(tl0 + NT, t_first + ntk) - 1;
        const int pmax = a.pos0 + tlast;
        int pp[NT];
#pragma unroll
        for (int t = 0; t < NT; ++t) pp[t] = tl0 + t <= tlast ? a.pos0 + tl0 + t : -1;
        float vv[NR];
        {
            const int g0 = kb + sgi * SG, j = g0 + lane;
            if (g0 > pmax) {
                if (lane == 0)
#pragma unroll
                    for (int r = 0; r < NR; ++r) smx[r * KG + sgi] = -INFINITY;
#pragma unroll
                for (int r = 0; r < NR; ++r) vv[r] = -INFINITY;
            } else {
                const int jc = sycl::min(j, pmax);
                const sycl::half *kr = a.K + (size_t)(jc & a.km) * kd + (size_t)kvh * HD;
                float s[NR];
#pragma unroll
                for (int r = 0; r < NR; ++r) s[r] = 0.0f;
#pragma unroll
                for (int d0 = 0; d0 < HD; d0 += SG) {
                    const sycl::vec<sycl::half, 16> kk = ldh<16>(kr + d0);
                    float qv[NR];
#pragma unroll
                    for (int t = 0; t < NT; ++t) {
                        const int tt = sycl::min(tl0 + t, tlast);
#pragma unroll
                        for (int g = 0; g < G; ++g) qv[t * G + g] = a.Q[(size_t)tt * qld + (size_t)(kvh * G + g) * HD + d0 + lane];
                    }
#pragma unroll
                    for (int u = 0; u < SG; ++u) {
                        const float kf = (float)kk[u];
#pragma unroll
                        for (int r = 0; r < NR; ++r) s[r] = mac(s[r], sycl::select_from_group(sg, qv[r], u), kf);
                    }
                }
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    const int dist = pp[t] - j;
#pragma unroll
                    for (int g = 0; g < G; ++g) {
                        const size_t row = (size_t)(tl0 + sycl::min(t, tlast - tl0)) * a.nh + kvh * G + g;
                        float v = s[t * G + g] * a.scale;
                        if (j <= pp[t] && dist < a.ext) v = v + bias_of(a, row, dist);
                        vv[t * G + g] = v;
                        const float mg = sg_max(sg, j <= pp[t] ? v : -INFINITY);
                        if (lane == 0) smx[(t * G + g) * KG + sgi] = mg;
                    }
                }
            }
        }
        lbar(it);
        float mb[NR], ls[NR], acc[NR];
#pragma unroll
        for (int r = 0; r < NR; ++r) {
            mb[r] = sg_max(sg, smx[r * KG + (lane & (KG - 1))]);
            ls[r] = 0.0f;
            acc[r] = 0.0f;
        }
        {
            const int g0 = kb + sgi * SG, j = g0 + lane;
            if (g0 <= pmax)
#pragma unroll
                for (int t = 0; t < NT; ++t)
#pragma unroll
                    for (int g = 0; g < G; ++g)
                        sx[(t * G + g) * PVB + sgi * SG + lane] = j <= pp[t] ? sycl::exp(vv[t * G + g] - mb[t * G + g]) : 0.0f;
        }
        lbar(it);
        const sycl::half *vrow = a.Vt + (size_t)(kvh * HD + c) * a.vld;
        for (int gk = 0; gk < KG; ++gk) {
            const int g0 = kb + gk * SG;
            if (g0 > pmax) break;
            float ev[NR];
#pragma unroll
            for (int r = 0; r < NR; ++r) {
                ev[r] = sx[r * PVB + gk * SG + lane];
                ls[r] = ls[r] + ev[r];
            }
            if (g0 + SG - 1 <= pmax) {
                const sycl::vec<sycl::half, 16> v = ldh<16>(vrow + (g0 & a.km));
#pragma unroll
                for (int u = 0; u < SG; ++u) {
                    const float vf = (float)v[u];
#pragma unroll
                    for (int r = 0; r < NR; ++r) acc[r] = mac(acc[r], sycl::select_from_group(sg, ev[r], u), vf);
                }
            } else {
                for (int u = 0; u <= pmax - g0; ++u) {
                    const float vf = (float)vrow[(g0 + u) & a.km];
#pragma unroll
                    for (int r = 0; r < NR; ++r) acc[r] = mac(acc[r], sycl::select_from_group(sg, ev[r], u), vf);
                }
            }
        }
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (pp[t] < kb) continue;
#pragma unroll
            for (int g = 0; g < G; ++g) {
                const float x = sg_sum(sg, ls[t * G + g]);
                const size_t r = ((size_t)(tl0 - t_first + t) * a.nh + kvh * G + g) * nblk + b;  // chunk-relative row
                gptr(part)[r * HD + c] = acc[t * G + g];
                if (c == 0) { gptr(pml)[2 * r] = mb[t * G + g]; gptr(pml)[2 * r + 1] = x; }
            }
        }
    }
};

// the blocks folded into (M, L, A) per row (work-group per row, lane = channel): each 128-block chunk's prefix maxima by
// sub-group scans (a maximum is exact in any order), lane i computes block i's al / be, every lane folds the chunk's
// blocks in order. from: start from st (A[128], M, L per row) instead of (sink, 1, 0); to: save the state there.
struct FlashFoldK {
    AttnArgs args;
    sycl::local_accessor<float, 1> sl, sal, sbe, sgm;
    const float *part = nullptr, *pml = nullptr;
    float *st = nullptr;
    int nblk = 0, b0 = 0, t_first = 0, from = 0, to = 0, sld = 0;
    B70_SWA_PROPS
    void operator()(sycl::nd_item<1> it) const {
        const AttnArgs a = gview(args);
        constexpr int U = 32, NB = 128;
        const auto sg = it.get_sub_group();
        const int rl = (int)it.get_group(0), c = (int)it.get_local_id(0);
        const int t = t_first + rl / a.nh, hh = rl % a.nh, p = a.pos0 + t;
        const size_t row = (size_t)t * a.nh + hh, rr = (size_t)rl;  // absolute row (gate / out), chunk-relative row
        const int nb = sycl::min(p / PVB + 1 - b0, nblk);
        if (from && to && nb <= 0) return;
        const float *pr = gptr(part) + rr * nblk * HD + c, *pm = gptr(pml) + rr * nblk * 2;
        float M = a.sink[(size_t)t * sld + hh], L = 1.0f, A = 0.0f;
        if (from) {
            const float *sr = gptr(st) + rr * (HD + 2);
            A = sr[c]; M = sr[HD]; L = sr[HD + 1];
        }
        for (int c0 = 0; c0 < nb; c0 += NB) {
            const int cnt = sycl::min(NB, nb - c0);
            const bool ok = c < cnt;
            const float mb = ok ? pm[2 * (c0 + c)] : -INFINITY;
            if (ok) sl[c] = pm[2 * (c0 + c) + 1];
            const int sid = (int)sg.get_group_linear_id();
            const float si = sycl::inclusive_scan_over_group(sg, mb, sycl::maximum<float>());
            const float se = sycl::exclusive_scan_over_group(sg, mb, sycl::maximum<float>());
            if (sg.get_local_linear_id() == 15) sgm[sid] = si;
            lbar(it);
            float pre = -INFINITY, all = -INFINITY;
#pragma unroll
            for (int k = 0; k < NB / SG; ++k) {
                const float v = sgm[k];
                if (k < sid) pre = sycl::fmax(pre, v);
                all = sycl::fmax(all, v);
            }
            const float mn = sycl::fmax(M, sycl::fmax(pre, si)), mp = sycl::fmax(M, sycl::fmax(pre, se));
            if (ok) { sal[c] = sycl::exp(mp - mn); sbe[c] = sycl::exp(mb - mn); }
            lbar(it);
            int i = 0;
            for (; i + U - 1 < cnt; i += U) {
                float v[U];
#pragma unroll
                for (int u = 0; u < U; ++u) v[u] = pr[(size_t)(c0 + i + u) * HD];
#pragma unroll
                for (int u = 0; u < U; ++u) {
                    const float al = sal[i + u], be = sbe[i + u];
                    L = mac(L * al, sl[i + u], be);
                    A = mac(A * al, v[u], be);
                }
            }
            for (; i < cnt; ++i) {
                const float al = sal[i], be = sbe[i];
                L = mac(L * al, sl[i], be);
                A = mac(A * al, pr[(size_t)(c0 + i) * HD], be);
            }
            M = sycl::fmax(M, all);
            sycl::group_barrier(it.get_group());
        }
        if (to) {
            float *sr = gptr(st) + rr * (HD + 2);
            sr[c] = A;
            if (c == 0) { sr[HD] = M; sr[HD + 1] = L; }
            return;
        }
        const size_t o = row * HD + c;
        a.out[o] = (A * (1.0f / L)) * sigmoid_gate(a.gate[o]);
    }
};

// ---- full layers, prompts: MT queries x G heads per work-group of 128 lanes (lane = channel), blocks ascending with
// the state in registers (attn_flash.hpp's tile): per block sub-group s scores keys jb + 16 s + lane for all rows into
// local memory, then sub-group s takes rows [s RS, s RS + RS): block maximum, exponentials (0 past the row), l_b and
// the state's factors; then every lane runs P.V of the block for its channel and folds it into A (the exponentials of
// the next 16-key group read one group ahead, Win #62 VAR 4: -20 % at 3K keys). Bias: the fast form only (rel_fast).
template <int MT, int G>
struct FlashTileK {
    static constexpr int NR = MT * G, NSG = HD / SG, RS = NR / NSG, KG = PVB / SG;
    static_assert(NR % NSG == 0, "FlashTileK: MT * G must be a multiple of 8");
    AttnArgs args;
    sycl::local_accessor<float, 1> sx, sab;
    int kd = 0, qld = 0, sld = 0;
    B70_SWA_PROPS
    void operator()(sycl::nd_item<1> it) const {
        const AttnArgs a = gview(args);
        const auto sg = it.get_sub_group();
        const int lane = (int)sg.get_local_linear_id(), sgi = (int)sg.get_group_linear_id(), c = (int)it.get_local_id(0);
        const int qb = (int)it.get_group(0) / a.nkvh, kvh = (int)it.get_group(0) % a.nkvh;
        const int t0 = qb * MT, tn = sycl::min(MT, a.ntok - t0), pf = a.pos0 + t0, pl = pf + tn - 1;
        const sycl::half *vrow = a.Vt + (size_t)(kvh * HD + c) * a.vld;
        float A[NR], M[RS], L[RS];
#pragma unroll
        for (int r = 0; r < NR; ++r) A[r] = 0.0f;
#pragma unroll
        for (int r = 0; r < RS; ++r) {
            const int rr = sgi * RS + r;
            M[r] = a.sink[(size_t)(t0 + sycl::min(rr / G, tn - 1)) * sld + kvh * G + rr % G];
            L[r] = 1.0f;
        }
        const int nb = pl / PVB + 1;
        for (int b = 0; b < nb; ++b) {
            const int jb = b * PVB;
            { // scores of key group sgi
                const int j = jb + sgi * SG + lane;
                if (jb + sgi * SG > pl) {
#pragma unroll
                    for (int r = 0; r < NR; ++r) sx[r * PVB + sgi * SG + lane] = -INFINITY;
                } else {
                    const int jc = sycl::min(j, pl);
                    const sycl::half *kr = a.K + (size_t)(jc & a.km) * kd + (size_t)kvh * HD;
                    float acc[NR];
#pragma unroll
                    for (int r = 0; r < NR; ++r) acc[r] = 0.0f;
#pragma unroll
                    for (int d0 = 0; d0 < HD; d0 += SG) {
                        const H16 kk = ldh16(kr + d0);
                        float ql[NR];
#pragma unroll
                        for (int m = 0; m < MT; ++m) {
                            const float *qm = a.Q + (size_t)(t0 + sycl::min(m, tn - 1)) * qld + (size_t)kvh * G * HD + d0;
#pragma unroll
                            for (int g = 0; g < G; ++g) ql[m * G + g] = qm[g * HD + lane];
                        }
#pragma unroll
                        for (int u = 0; u < SG; ++u) {
                            const float kf = kk[u];
#pragma unroll
                            for (int r = 0; r < NR; ++r) acc[r] = mac(acc[r], sycl::select_from_group(sg, ql[r], u), kf);
                        }
                    }
                    // every key of the block before every row and past the bias distances: no masks, no bias (the same
                    // values; Win #62 attn_flash_tile VAR 8192: -2.5 % at 3K keys)
                    if (jb + PVB - 1 + a.ext <= pf) {
#pragma unroll
                        for (int m = 0; m < MT; ++m)
#pragma unroll
                            for (int g = 0; g < G; ++g)
                                sx[(m * G + g) * PVB + sgi * SG + lane] = m < tn ? acc[m * G + g] * a.scale : -INFINITY;
                    } else {
#pragma unroll
                        for (int m = 0; m < MT; ++m) {
                            const int t = t0 + m, p = a.pos0 + t;
                            const bool in = m < tn && j <= p;
                            const int dist = p - j;
                            float sv[G];
#pragma unroll
                            for (int g = 0; g < G; ++g) sv[g] = acc[m * G + g] * a.scale;
                            if (in && dist < a.ext) add_bias<G, true>(a, (size_t)t * a.nh + kvh * G, dist, sv);
#pragma unroll
                            for (int g = 0; g < G; ++g) sx[(m * G + g) * PVB + sgi * SG + lane] = in ? sv[g] : -INFINITY;
                        }
                    }
                }
            }
            lbar(it);
#pragma unroll
            for (int r = 0; r < RS; ++r) { // rows of this sub-group: exponentials, l_b, the state
                const int rr = sgi * RS + r;
                float sv[KG], mb = -INFINITY;
#pragma unroll
                for (int g = 0; g < KG; ++g) { sv[g] = sx[rr * PVB + g * SG + lane]; mb = sycl::fmax(mb, sv[g]); }
                mb = sg_max(sg, mb);
                float ls = 0.0f;
#pragma unroll
                for (int g = 0; g < KG; ++g) {
                    const float e = sv[g] == -INFINITY ? 0.0f : sycl::exp(sv[g] - mb);
                    sx[rr * PVB + g * SG + lane] = e;
                    ls = ls + e;
                }
                ls = sg_sum(sg, ls);
                float al = 1.0f, be = 0.0f;
                if (mb != -INFINITY) {
                    const float mn = sycl::fmax(M[r], mb);
                    al = sycl::exp(M[r] - mn);
                    be = sycl::exp(mb - mn);
                    L[r] = mac(L[r] * al, ls, be);
                    M[r] = mn;
                }
                if (lane == 0) { sab[rr] = al; sab[NR + rr] = be; }
            }
            lbar(it);
            float ab[NR];
#pragma unroll
            for (int r = 0; r < NR; ++r) ab[r] = 0.0f;
            const int kend = sycl::min(PVB, pl - jb + 1), gfull = kend / SG;
            float pv[NR];  // group g's exponentials; the next group's are read one group ahead
            if (gfull > 0) {
#pragma unroll
                for (int r = 0; r < NR; ++r) pv[r] = slm_row(sx, r * PVB, lane);
            }
            for (int g = 0; g < gfull; ++g) {
                const int gn = sycl::min(g + 1, gfull - 1);
                float pn[NR];
#pragma unroll
                for (int r = 0; r < NR; ++r) pn[r] = slm_row(sx, r * PVB + gn * SG, lane);
                const H16 v = ldh16(vrow + ((jb + g * SG) & a.km));
#pragma unroll
                for (int u = 0; u < SG; ++u) {
                    const float vf = v[u];
#pragma unroll
                    for (int r = 0; r < NR; ++r) ab[r] = mac(ab[r], sycl::select_from_group(sg, pv[r], u), vf);
                }
#pragma unroll
                for (int r = 0; r < NR; ++r) pv[r] = pn[r];
            }
            if (gfull * SG < kend) {
                float pv[NR];
#pragma unroll
                for (int r = 0; r < NR; ++r) pv[r] = sx[r * PVB + gfull * SG + lane];
                for (int u = 0; u < kend - gfull * SG; ++u) {
                    const float vf = (float)vrow[(jb + gfull * SG + u) & a.km];
#pragma unroll
                    for (int r = 0; r < NR; ++r) ab[r] = mac(ab[r], sycl::select_from_group(sg, pv[r], u), vf);
                }
            }
            // the block's factors al (rows 0..NR) and be (NR..2 NR) as 2 NR / 16 lane reads, each row's broadcast from its
            // lane (Win #62 attn_flash_tile VAR 4096: -3 % at 6K keys; 48 uniform local reads before)
            constexpr int NXR = 2 * NR / SG;
            float xr[NXR];
#pragma unroll
            for (int i = 0; i < NXR; ++i) xr[i] = slm_row(sab, i * SG, lane);
#pragma unroll
            for (int r = 0; r < NR; ++r)
                A[r] = mac(A[r] * sycl::select_from_group(sg, xr[r / SG], r % SG), ab[r], sycl::select_from_group(sg, xr[(NR + r) / SG], (NR + r) % SG));
            lbar(it);
        }
#pragma unroll
        for (int r = 0; r < RS; ++r)
            if (lane == 0) sab[2 * NR + sgi * RS + r] = L[r];
        lbar(it);
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            if (m >= tn) break;
#pragma unroll
            for (int g = 0; g < G; ++g) {
                const float iv = 1.0f / sab[2 * NR + m * G + g];
                const size_t i = ((size_t)(t0 + m) * a.nh + kvh * G + g) * HD + c;
                a.out[i] = (A[m * G + g] * iv) * sigmoid_gate(a.gate[i]);
            }
        }
    }
};

} // namespace detail

// ---------------------------------------------------------------------------------------------------------------------
// Attention workspace: flash parts / maxima-sums / fold state, and the windowed prompt tiles' score scratch. Sized for
// up to max_rows (token, head) rows of decode parts over max_blocks 128-key blocks per chunk, and max_tok prompt tokens.
struct Workspace {
    float *part = nullptr, *pml = nullptr, *st = nullptr, *scr = nullptr;
    size_t part_rows_blocks = 0;  // (row, block) entries of part / pml
    size_t st_rows = 0, scr_floats = 0;
    sycl::queue *q = nullptr;

    Workspace() = default;
    Workspace(const Workspace &) = delete;
    Workspace &operator=(const Workspace &) = delete;
    Workspace(Workspace &&o) noexcept { *this = std::move(o); }
    Workspace &operator=(Workspace &&o) noexcept {
        if (this != &o) {
            part = o.part; pml = o.pml; st = o.st; scr = o.scr;
            part_rows_blocks = o.part_rows_blocks; st_rows = o.st_rows; scr_floats = o.scr_floats; q = o.q;
            o.part = o.pml = o.st = o.scr = nullptr;
            o.part_rows_blocks = o.st_rows = o.scr_floats = 0;
            o.q = nullptr;
        }
        return *this;
    }
};
inline size_t win_tile_span(int win) { return detail::round_up((size_t)win + 8 + 14, 16); }

inline void free_workspace(Workspace &w) {
    if (w.q) {
        w.q->wait();
        auto release = [&](float *&p) {
            if (p) {
                float *tmp = p;
                p = nullptr;
                sycl::free(tmp, *w.q);
            }
        };
        release(w.part); release(w.pml); release(w.st); release(w.scr);
    }
    w = Workspace{};
}

// part_entries: (row, block) entries the flash parts hold (rows x blocks per launch); st_rows: rows the chunked fold may
// carry; win / max_tok: the windowed prompt tiles' scratch (MT = 4, G heads per KV head, nkvh)
inline Workspace alloc_workspace(sycl::queue &q, size_t part_entries, size_t st_rows, int win, int max_tok, int nkvh, int G) {
    const char *who = "alloc_workspace";
    detail::need(win >= 0 && max_tok >= 0 && nkvh >= 0 && G >= 0, who, "negative size");
    const size_t part_el = part_entries ? detail::mul_ck(part_entries, HD, who) : 0;
    const size_t pml_el = part_entries ? detail::mul_ck(part_entries, 2, who) : 0;
    const size_t st_el = st_rows ? detail::mul_ck(st_rows, HD + 2, who) : 0;
    size_t scr_el = 0;
    if (win > 0 && max_tok > 0) {
        detail::need(nkvh > 0 && G > 0, who, "nkvh/G must be > 0");
        const size_t nqb = ((size_t)max_tok + 3u) / 4u;
        scr_el = detail::mul_ck(detail::mul_ck(detail::mul_ck(nqb, (size_t)nkvh, who), (size_t)4 * (size_t)G, who), win_tile_span(win), who);
    }
    (void)detail::mul_ck(part_el, sizeof(float), who);
    (void)detail::mul_ck(pml_el, sizeof(float), who);
    (void)detail::mul_ck(st_el, sizeof(float), who);
    (void)detail::mul_ck(scr_el, sizeof(float), who);
    Workspace w;
    w.q = &q;
    w.part_rows_blocks = part_entries;
    w.st_rows = st_rows;
    w.scr_floats = scr_el;
    try {
        if (part_entries) {
            w.part = sycl::malloc_device<float>(part_el, q);
            w.pml = sycl::malloc_device<float>(pml_el, q);
        }
        if (st_rows) w.st = sycl::malloc_device<float>(st_el, q);
        if (scr_el) w.scr = sycl::malloc_device<float>(scr_el, q);
        if ((part_entries && (!w.part || !w.pml)) || (st_rows && !w.st) || (scr_el && !w.scr))
            throw std::runtime_error("swa_relpe::alloc_workspace: device memory");
    } catch (...) {
        free_workspace(w);
        throw;
    }
    return w;
}

namespace detail {
template <int G> constexpr int MTF() { return G == 3 ? 8 : G == 1 ? 8 : G == 2 ? 4 : G == 4 ? 2 : G == 8 ? 1 : 0; }
// the prompt tiles' fast bias form: no table, and nr == NR_MAX rows of rel_bias / Rc (or no bias at all)
inline bool rel_fast(const AttnArgs &a) { return !a.tab && (a.ext == 0 || a.nr == NR_MAX); }
inline bool aligned_to(const void *p, size_t n) { return reinterpret_cast<uintptr_t>(p) % n == 0; }
inline void check_attn(const AttnArgs &a, int G, const char *who) {
    need(a.ntok >= 1 && a.nkvh >= 1 && a.nh == a.nkvh * G, who, "nh must be nkvh * G");
    need(a.Q && a.K && a.Vt && a.sink && a.gate && a.out, who, "null tensor");
    need(a.vld > 0 && a.vld % 16 == 0, who, "V must be the transposed cache (vld % 16 == 0)");
    // 16-half vector loads of K rows and V rows (offsets are multiples of 16 halves), 4-float loads of rel_bias / Rc rows
    need(aligned_to(a.K, 32) && aligned_to(a.Vt, 32), who, "K and Vt must be 32-byte aligned");
    need(a.ext == 0 || a.tab || a.nr != NR_MAX || (aligned_to(a.rel_bias, 16) && aligned_to(a.Rc, 16)), who,
         "rel_bias and Rc must be 16-byte aligned");
    const uint64_t km_slots = (a.km == 0x7fffffff) ? 0ULL : ((uint64_t)a.km + 1ULL);
    need(a.km > 0 && (a.km == 0x7fffffff || (((km_slots & (km_slots - 1ULL)) == 0ULL) && (km_slots % PVB == 0ULL))), who,
         "km + 1 must be a power of two and a multiple of 128");
    need(a.ext >= 0 && (a.ext == 0 || a.tab || (a.Rc && a.rel_bias && a.nr >= 1 && a.nr <= NR_MAX)), who, "bias source");
    // (+ ext: the flash tile's far-block test adds it to a key position)
    need(a.win >= 0 && a.pos0 >= 0 && (int64_t)a.pos0 + a.ntok + a.ext <= (int64_t)std::numeric_limits<int>::max() - 256,
         who, "positions");
    need(a.km == 0x7fffffff || (a.win > 0 && (uint64_t)a.win + (uint64_t)a.ntok + (a.ntok == 1 ? 0ULL : 15ULL) <= km_slots + (a.ntok == 1 ? 1ULL : 0ULL)),
         who, "a ring must hold the window + step");
    const int qld = a.q_ld > 0 ? a.q_ld : a.nh * HD, sld = a.sink_ld > 0 ? a.sink_ld : a.nh;
    need(qld >= a.nh * HD && sld >= a.nh, who, "q_ld/sink_ld too small");
}
} // namespace detail

// Windowed layers (a.win > 0), any step size. Steps of 1..8 tokens with window <= 1024: one launch of WinDecK (CS = 2
// channel splits for 1..2 tokens, 1 otherwise; 512-thread work-groups when every row has <= 512 keys). Longer steps (or
// windows): WinTileK (4 queries per work-group; ws.scr sized by alloc_workspace).
template <int G>
inline void launch_attn_window(sycl::queue &q, const AttnArgs &a, const Workspace &ws) {
    using namespace detail;
    const char *who = "launch_attn_window";
    check_attn(a, G, who);
    need(a.win > 0, who, "win must be > 0");
    const int kd = a.nkvh * HD, qld = a.q_ld > 0 ? a.q_ld : a.nh * HD, sld = a.sink_ld > 0 ? a.sink_ld : a.nh;
    const int pl = a.pos0 + a.ntok - 1, nkmax = std::min(a.win, pl + 1);
    if (a.ntok <= 8 && a.win <= 1024) {
        auto run = [&]<int CS, int WGS>() {
            auto go = [&]<bool TAB>() {
            using K = WinDecK<G, CS, WGS, TAB>;
            const size_t ng = mul_ck((size_t)a.ntok * a.nkvh, CS, who);
            ::b70::prof_emit(q.submit([&](sycl::handler &h) {
                K k{K::Args::of(a, kd, qld, sld), sycl::local_accessor<float, 1>(G * HD, h), sycl::local_accessor<float, 1>(G * WGS, h),
                    sycl::local_accessor<float, 1>(G * K::NB * K::CH, h), sycl::local_accessor<float, 1>(G * K::NS, h),
                    sycl::local_accessor<float, 1>(2 * G, h)};
                h.parallel_for(sycl::nd_range<1>(ng * WGS, WGS), k);
            }));
            };
            if (a.tab) go.template operator()<true>();
            else go.template operator()<false>();
        };
        if constexpr (G <= 4) {
            if (nkmax <= 512) { if (a.ntok <= 2) run.template operator()<2, 512>(); else run.template operator()<1, 512>(); return; }
        }
        if (a.ntok <= 2) run.template operator()<2, 1024>(); else run.template operator()<1, 1024>();
        return;
    }
    constexpr int MT = 4;
    const int span = (int)win_tile_span(a.win);
    const size_t nqb = ((size_t)a.ntok + MT - 1) / MT, ng = mul_ck(nqb, (size_t)a.nkvh, who);
    need(ws.scr && mul_ck(ng, (size_t)MT * G * span, who) <= ws.scr_floats, who, "workspace scratch too small");
    auto tile = [&]<bool FR>() {
        ::b70::prof_emit(q.submit([&](sycl::handler &h) {
            WinTileK<MT, G, FR> k{a, sycl::local_accessor<float, 1>((size_t)(128 / SG) * MT * G + MT * G, h), ws.scr, span, kd, qld,
                                  sld};
            h.parallel_for(sycl::nd_range<1>(ng * 128, 128), k);
        }));
    };
    if (rel_fast(a)) tile.template operator()<true>();
    else tile.template operator()<false>();
}

// Full-attention layers (a.win == 0, flash definition), any step size. Steps of >= 128 tokens with the fast bias form
// (rel_fast: no table, nr == NR_MAX or no bias): FlashTileK (8 queries per work-group). Otherwise flash parts (NT = the
// step's tokens rounded to 1, 2, 4, 6, 7, 8 per work-group, 8 past that) + the fold, in chunks of 128-block multiples
// sized to ws (the fold state carried in ws.st between chunks).
template <int G>
inline void launch_attn_full(sycl::queue &q, const AttnArgs &a, const Workspace &ws) {
    using namespace detail;
    const char *who = "launch_attn_full";
    check_attn(a, G, who);
    need(a.win == 0, who, "win must be 0");
    need(q.is_in_order(), who, "queue must be in-order");
    const int kd = a.nkvh * HD, qld = a.q_ld > 0 ? a.q_ld : a.nh * HD, sld = a.sink_ld > 0 ? a.sink_ld : a.nh;
    if constexpr (MTF<G>() > 0) {
        if (a.ntok >= 128 && rel_fast(a)) {
            constexpr int MT = MTF<G>();
            const size_t ng = mul_ck(((size_t)a.ntok + MT - 1) / MT, (size_t)a.nkvh, who);
            ::b70::prof_emit(q.submit([&](sycl::handler &h) {
                FlashTileK<MT, G> k{a, sycl::local_accessor<float, 1>((size_t)MT * G * PVB, h),
                                    sycl::local_accessor<float, 1>((size_t)3 * MT * G, h), kd, qld, sld};
                h.parallel_for(sycl::nd_range<1>(ng * HD, HD), k);
            }));
            return;
        }
    }
    const int pl = a.pos0 + a.ntok - 1, nball = pl / PVB + 1;
    // rows per chunk of tokens and blocks per chunk: rows x blocks <= ws.part_rows_blocks
    const size_t rows_tok = (size_t)a.nh;
    need(ws.part && ws.pml && ws.part_rows_blocks >= rows_tok, who, "workspace parts too small");
    auto launch_part = [&](int t_first, int ntk, int b0, int nblk) {
        auto go = [&]<int NT>() {
            const size_t nrg = ((size_t)ntk + NT - 1) / NT, ng = mul_ck(mul_ck(nrg, (size_t)a.nkvh, who), (size_t)nblk, who);
            ::b70::prof_emit(q.submit([&](sycl::handler &h) {
                FlashPartK<G, NT> k{a, sycl::local_accessor<float, 1>((size_t)NT * G * PVB, h),
                                    sycl::local_accessor<float, 1>((size_t)NT * G * (PVB / SG), h),
                                    ws.part, ws.pml, nblk, b0, t_first, ntk, kd, qld};
                h.parallel_for(sycl::nd_range<1>(ng * HD, HD), k);
            }));
        };
        switch (ntk) { // rows of exactly the step's tokens up to 8 (2 -> 2, 3..4 -> 4, 5..6 -> 6)
        case 1: go.template operator()<1>(); break;
        case 2: go.template operator()<2>(); break;
        case 3: case 4: go.template operator()<4>(); break;
        case 5: case 6: go.template operator()<6>(); break;
        case 7: go.template operator()<7>(); break;
        default: go.template operator()<8>(); break;
        }
    };
    auto launch_fold = [&](int t_first, int ntk, int b0, int nblk, int from, int to) {
        ::b70::prof_emit(q.submit([&](sycl::handler &h) {
            FlashFoldK k{a, sycl::local_accessor<float, 1>(HD, h), sycl::local_accessor<float, 1>(HD, h),
                         sycl::local_accessor<float, 1>(HD, h), sycl::local_accessor<float, 1>(HD / SG, h),
                         ws.part, ws.pml, ws.st, nblk, b0, t_first, from, to, sld};
            h.parallel_for(sycl::nd_range<1>(mul_ck((size_t)ntk * a.nh, HD, who), HD), k);
        }));
    };
    // token chunks: if the whole verify group (up to 8 tokens) fits with all its blocks, run one pass per group;
    // otherwise stream 128-block chunks across ws.st so all 2..8 verify queries still share one KV DRAM sweep.
    // B70_INK_FULL_ATTN_GROUP_STREAM=0 restores the legacy per_tok single-pass threshold for A/B comparison.
    const size_t per_tok = mul_ck(rows_tok, (size_t)nball, who);
    const int tgroup = std::min(a.ntok, 8);
    const size_t group_rows_tok = mul_ck(rows_tok, (size_t)tgroup, who);
    const size_t group_need = mul_ck(per_tok, (size_t)tgroup, who);
    const size_t bcap_group = ws.part_rows_blocks / group_rows_tok / 128 * 128;
    const bool can_stream_group = bcap_group >= 128 && ws.st && ws.st_rows >= group_rows_tok;
    const bool group_stream_on = ::b70::env_flag("B70_INK_FULL_ATTN_GROUP_STREAM", true);
    if (group_need <= ws.part_rows_blocks || ((!group_stream_on || !can_stream_group) && per_tok <= ws.part_rows_blocks)) {
        const int tchunk = (int)std::min<size_t>((size_t)a.ntok, ws.part_rows_blocks / per_tok);
        for (int t = 0; t < a.ntok; t += tchunk) {
            const int n = std::min(tchunk, a.ntok - t);
            launch_part(t, n, 0, nball);
            launch_fold(t, n, 0, nball, 0, 0);
        }
        return;
    }
    // long contexts: block chunks of a multiple of 128 blocks, the state in ws.st
    const int tchunk = tgroup;
    const size_t bcap = bcap_group;
    need(bcap >= 128, who, "workspace parts too small for a 128-block chunk");
    need(ws.st && ws.st_rows >= group_rows_tok, who, "workspace fold state too small");
    for (int t = 0; t < a.ntok; t += tchunk) {
        const int n = std::min(tchunk, a.ntok - t);
        const int nbt = (a.pos0 + t + n - 1) / PVB + 1;
        for (int b0 = 0; b0 < nbt; b0 += (int)bcap) {
            const int nblk = (int)std::min<size_t>(bcap, (size_t)(nbt - b0));
            launch_part(t, n, b0, nblk);
            launch_fold(t, n, b0, nblk, b0 > 0, b0 + nblk < nbt);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Post convolution + residual (Win #62 attn_tail; also the FFN post-conv): y = (x(t) + sum_i mac(win[i], w[c][i])) *
// scale over the ktaps-input window (earlier inputs from the state at channel offset st_off), out = res + y when res is
// given. States: st_out after the last token, st_tok + t sst after the others (optional).
struct ConvResArgs {
    int ntok = 0, C = 0, ktaps = 4;
    float scale = 0.0f;                 // 1 / sqrt(ktaps + 1) for Inkling
    const float *x = nullptr;           // [ntok][C]
    const float *w = nullptr;           // [C][ktaps]
    const float *st_in = nullptr; float *st_out = nullptr; int st_off = 0;
    float *st_tok = nullptr; size_t sst = 0;
    float *y = nullptr;                 // [ntok][C] the convolution (nullable)
    const float *res = nullptr; float *out = nullptr;  // out = res + y (nullable pair)
};

namespace detail {
// thread = (channel c, TT consecutive tokens from t0): the window slides in registers, so each input is read once
// (rows before the step come from the state: one base / index select each); work-group = 256 channels of one token block
template <int KT, int TT>
struct ConvResK {
    static constexpr int NS = KT - 1;
    ConvResArgs a;
    B70_SWA_PROPS
    void operator()(sycl::nd_item<2> it) const {
        const int t0 = (int)it.get_global_id(0) * TT, c = (int)it.get_global_id(1);
        if (c >= a.C) return;
        float cw[KT], win[NS + TT];
#pragma unroll
        for (int k = 0; k < KT; ++k) cw[k] = a.w[(size_t)c * KT + k];
#pragma unroll
        for (int k = 0; k < NS + TT; ++k) {
            const int tt = sycl::min(t0 - NS + k, a.ntok - 1);  // (past the step: a valid row, never used)
            const bool cur = tt >= 0;
            const float *base = cur ? a.x : a.st_in;
            const size_t idx = cur ? (size_t)tt * a.C + c : (size_t)(a.st_off + c) * NS + (size_t)(NS + tt);
            win[k] = base[idx];
        }
        float r[TT];
#pragma unroll
        for (int u = 0; u < TT; ++u) {
            const size_t i = (size_t)sycl::min(t0 + u, a.ntok - 1) * a.C + c;
            r[u] = a.res ? a.res[i] : 0.0f;
        }
#pragma unroll
        for (int u = 0; u < TT; ++u) {
            const int t = t0 + u;
            if (t < a.ntok) {
                const size_t i = (size_t)t * a.C + c;
                float s = 0.0f;
#pragma unroll
                for (int k = 0; k < KT; ++k) s = mac(s, win[u + k], cw[k]);
                const float o = (win[u + NS] + s) * a.scale;
                if (a.y) a.y[i] = o;
                if (a.res) a.out[i] = r[u] + o;
                float *so = t == a.ntok - 1 ? a.st_out : (a.st_tok ? a.st_tok + (size_t)t * a.sst : nullptr);
                if (so) {
#pragma unroll
                    for (int k = 0; k < NS; ++k) so[(size_t)(a.st_off + c) * NS + k] = win[u + 1 + k];
                }
            }
        }
    }
};
} // namespace detail

inline void launch_conv_residual(sycl::queue &q, const ConvResArgs &a) {
    using namespace detail;
    const char *who = "launch_conv_residual";
    need(a.ntok >= 1 && a.C >= 1 && a.ktaps >= 1 && a.ktaps <= KT_MAX && a.x && a.w, who, "shape");
    need(a.st_off >= 0, who, "st_off");
    need(a.ktaps == 1 || (a.st_in && a.st_out && a.st_in != a.st_out), who, "states (double buffer)");
    need(!a.st_tok || a.ntok <= 1 || a.sst >= (size_t)(a.st_off + a.C) * (size_t)(a.ktaps - 1), who, "st_tok stride");
    need((a.res == nullptr) == (a.out == nullptr), who, "res and out go together");
    need(a.y || a.out, who, "no output");
    need(!(a.ntok > 1 && a.ktaps > 1 && (a.y == a.x || a.out == a.x)), who, "in-place conv race");
    (void)mul_ck((size_t)a.ntok, (size_t)a.C, who);
    need(a.C <= std::numeric_limits<int>::max() - 256, who, "channels");
    auto go = [&]<int KT>() {
        auto run = [&]<int TT>() {
            const sycl::nd_range<2> nd(sycl::range<2>(((size_t)a.ntok + TT - 1) / TT, round_up((size_t)a.C, 256)), sycl::range<2>(1, 256));
            ::b70::prof_emit(q.parallel_for(nd, ConvResK<KT, TT>{a}));
        };
        if (a.ntok >= 16) run.template operator()<4>();  // prompts: 4 tokens per thread (card 5: 0.73-0.88x Win #62)
        else run.template operator()<1>();
    };
    switch (a.ktaps) {
    case 1: go.template operator()<1>(); break;
    case 2: go.template operator()<2>(); break;
    case 3: go.template operator()<3>(); break;
    case 4: go.template operator()<4>(); break;
    case 5: go.template operator()<5>(); break;
    case 6: go.template operator()<6>(); break;
    case 7: go.template operator()<7>(); break;
    default: go.template operator()<8>(); break;
    }
}

// =====================================================================================================================
// Wide steps (B <= 32 multi-sequence decode): one token per row, every row its own sequence ("slot") at its own
// position. A row's values are those of a one-token step of its sequence, bit for bit: the kernels below are PrepK,
// WinDecK (no table: the bias from Rc and rel_bias, the table's chain), FlashPartK (NT 1) + FlashFoldK and ConvResK
// (TT 1) with every arithmetic expression unchanged; only the addressing differs. Row r reads rows[r] = {slot, pos, par}:
//  - caches (WideCache): K [slot][npos][kd], V transposed [slot][kd][vld]; the cache position of p is the 9-block ring
//    ring9_slot(p) = ((p >> 7) mod 9) x 128 + (p & 127) = p mod 1,152 (vld = RING9: windowed applications), or p itself
//    (a linear cache, vld > every position: full ones). A 128-position block, and with it every 16-aligned group of 16
//    positions, stays contiguous and 16-half aligned in either map. A step at p stores p (evicting p - 1,152 from a
//    ring) before it reads [max(0, p - win + 1), p], so RING9 >= win + 1 is enough for one-token steps.
//  - convolution states: block (par, slot) of st at (par x slots + slot) x st_slot floats, the application at + st_app,
//    the PrepK / ConvResK channel-major layout inside; a row reads parity par and writes par ^ 1 (the one-token step's
//    double buffer, kept per sequence).
// The row table is device memory the caller filled from host-validated rows (distinct slots < slots, 0 <= pos below the
// cache's positions and the tau entries). Prompt steps of a ring9 sequence run the one-sequence kernels above on a
// power-of-two staging ring (launch_cache_copy gathers the window before the prep and commits the new positions back).
struct WideRow {
    int32_t slot = 0, pos = 0, par = 0, pad = 0;
};
inline constexpr int RING9 = 9 * PVB;  // 1,152 positions
[[gnu::always_inline]] inline constexpr int ring9_slot(int pos) {
    return (int)((((unsigned)pos >> 7) % 9u) * 128u + ((unsigned)pos & 127u));
}
struct WideCache {
    sycl::half *K = nullptr, *Vt = nullptr;  // every slot's K [npos][kd] and transposed V [kd][vld], slot_halves apart
    size_t slot_halves = 0;                  // >= npos x kd and >= kd x vld
    int vld = 0;                             // positions a slot keeps (RING9 for a ring)
    bool ring9 = false;
};

struct WidePrepArgs {
    int nrows = 0, nh = 0, nkvh = 0, nr = 16, slots = 0;
    bool full = false;                   // dynamic K / V taps and log-scaled positions
    const float *tau = nullptr;          // tau[pos]: the factor of a row at pos (full layers)
    float *Q = nullptr;                  // [nrows][q_ld] in place
    int q_ld = 0;                        // 0: nh * HD
    const float *q_clip = nullptr;       // [nh][HD]
    float qk_clip = 0.0f;
    const float *Kr = nullptr, *Vr = nullptr;  // raw projections [nrows][kv_ld]
    int kv_ld = 0;                       // 0: nkvh * HD
    const float *dynK = nullptr, *dynV = nullptr;  // [nrows][nkvh * ktaps] (full layers)
    const float *k_conv = nullptr, *v_conv = nullptr;  // [nkvh * HD][ktaps]
    int ktaps = 4;
    float kv_scale = 0.0f, eps = 0.0f;
    float *st = nullptr;                 // states [2][slots][st_slot]: K channel c at st_app + c, V at st_app + kd + c
    size_t st_slot = 0, st_app = 0;
    WideCache kv;
    const float *R = nullptr;            // raw rel projections [nrows][r_ld]
    int r_ld = 0;                        // 0: nh * nr
    float *Rc = nullptr;                 // clipped [nrows][nh][nr]
    const float *rel_clip = nullptr;     // [nh][nr]
    float rel_clip_thr = 0.0f;
    const WideRow *rows = nullptr;
};

struct WideAttnArgs {
    int nrows = 0, nh = 0, nkvh = 0;
    int win = 0;                         // > 0: windowed definition (keys [max(0, p - win + 1), p]); 0: flash definition
    int ext = 0;                         // bias distances
    float scale = 0.0f;
    const float *Q = nullptr; int q_ld = 0;
    WideCache kv;
    const float *Rc = nullptr, *rel_bias = nullptr;  // the bias: sum_i mac(rel_bias[dist][i], Rc[row][i])
    int nr = 16;
    const float *sink = nullptr; int sink_ld = 0;
    const float *gate = nullptr;
    float *out = nullptr;                // [nrows][nh][HD]
    const WideRow *rows = nullptr;
};

struct WideConvArgs {
    int nrows = 0, C = 0, ktaps = 4, slots = 0;
    float scale = 0.0f;
    const float *x = nullptr;            // [nrows][C]
    const float *w = nullptr;            // [C][ktaps]
    float *st = nullptr;                 // states [2][slots][st_slot]: channel c at st_app + (st_off + c) (ktaps - 1)
    size_t st_slot = 0, st_app = 0;
    int st_off = 0;
    float *y = nullptr;                  // [nrows][C] the convolution (nullable)
    const float *res = nullptr; float *out = nullptr;  // out = res + y (nullable pair)
    const WideRow *rows = nullptr;
};

// One sequence's cache as launch_cache_copy sees it: K [npos][kd], transposed V [kd][vld], position -> cache position.
enum class CacheMap : int { linear = 0, mask = 1, ring9 = 2 };  // pos; pos & (vld - 1) (vld a power of two); ring9_slot
struct CacheView {
    sycl::half *K = nullptr, *Vt = nullptr;
    int vld = 0;
    CacheMap map = CacheMap::linear;
};

namespace detail {

// ---- wide prep: PrepK's rows (one sub-group per row, 8 rows per work-group, no barriers) for rows of different
// sequences: Q rows [0, nq), K rows [nq, nq + nk), V rows [.., + nk), R rows [.., + nq) (no table) ----
template <int KT, bool R9>
struct WidePrepK {
    static_assert(KT >= 1 && KT <= KT_MAX, "WidePrepK: taps");
    static constexpr int NS = KT - 1;
    WidePrepArgs a;
    int nq = 0, nk = 0, nrows = 0, qld = 0, kvld = 0, rld = 0, kd = 0;
    B70_SWA_PROPS
    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int lane = (int)sg.get_local_linear_id(), s = (int)sg.get_group_linear_id();
        const int row = (int)it.get_group(0) * 8 + s;
        if (row >= nrows) return;
        if (row < nq) { q_row(sg, lane, row); return; }
        int r = row - nq;
        if (r < 2 * nk) { kv_row(sg, lane, r >= nk, r >= nk ? r - nk : r); return; }
        r_row(sg, lane, r - 2 * nk);
    }
    void q_row(sycl::sub_group sg, int lane, int g) const {
        const int t = g / a.nh, h = g % a.nh;
        float *row = a.Q + (size_t)t * qld + (size_t)h * HD;
        const float *cs = a.q_clip + (size_t)h * HD;
        const float tf = a.full ? a.tau[a.rows[t].pos] : 1.0f;
        float v[NSV];
#pragma unroll
        for (int k = 0; k < NSV; ++k) v[k] = row[16 * k + lane] * cs[16 * k + lane];
        float tot = 0.0f;
#pragma unroll
        for (int k = 0; k < NSV; ++k) tot += sg_sum(sg, v[k] * v[k]);
        const float f = clip_factor(tot, a.qk_clip);
#pragma unroll
        for (int k = 0; k < NSV; ++k) {
            float x = v[k] * f;
            if (a.full) x = x * tf;
            row[16 * k + lane] = x;
        }
    }
    void kv_row(sycl::sub_group sg, int lane, bool isv, int g) const {
        const int t = g / a.nkvh, h = g % a.nkvh;
        const WideRow rw = a.rows[t];
        const float *xr = (isv ? a.Vr : a.Kr) + (size_t)t * kvld;
        const float *wc = isv ? a.v_conv : a.k_conv;
        const float *dyn = a.full ? (isv ? a.dynV : a.dynK) : nullptr;
        const int soff = isv ? kd : 0;
        // the window of the row's one token: the sequence's previous NS inputs (state par), then its own input
        const float *si = a.st + ((size_t)rw.par * a.slots + rw.slot) * a.st_slot + a.st_app;
        float *so = a.st + ((size_t)(rw.par ^ 1) * a.slots + rw.slot) * a.st_slot + a.st_app;
        constexpr int CK = KT <= 4 ? NSV : NSV / 2;
        float dt[KT], v[NSV];
#pragma unroll
        for (int i = 0; i < KT; ++i) dt[i] = dyn ? dyn[(size_t)t * a.nkvh * KT + (size_t)h * KT + i] : 0.0f;
#pragma unroll
        for (int k0 = 0; k0 < NSV; k0 += CK) {
            float w[CK][KT], cw[CK][KT];
#pragma unroll
            for (int kk = 0; kk < CK; ++kk) {
                const int c = h * HD + 16 * (k0 + kk) + lane;
#pragma unroll
                for (int i = 0; i < KT; ++i) {
                    const bool cur = i == NS;
                    const float *base = cur ? xr : si;
                    const size_t idx = cur ? (size_t)c : (size_t)(soff + c) * NS + (size_t)i;
                    w[kk][i] = base[idx];
                    cw[kk][i] = wc[(size_t)c * KT + i];
                }
            }
#pragma unroll
            for (int kk = 0; kk < CK; ++kk) {
                const int c = h * HD + 16 * (k0 + kk) + lane;
                float s = 0.0f;
#pragma unroll
                for (int i = 0; i < KT; ++i) s = mac(s, w[kk][i], cw[kk][i]);
                if (dyn) {
#pragma unroll
                    for (int lag = 0; lag < KT; ++lag) s = s + w[kk][NS - lag] * dt[lag];
                }
                v[k0 + kk] = (w[kk][NS] + s) * a.kv_scale;
#pragma unroll
                for (int i = 0; i < NS; ++i) so[(size_t)(soff + c) * NS + i] = w[kk][1 + i];
            }
        }
        float tot = 0.0f;
#pragma unroll
        for (int k = 0; k < NSV; ++k) tot += sg_sum(sg, v[k] * v[k]);
        const float f = isv ? 1.0f / sycl::sqrt(tot / HD + a.eps) : clip_factor(tot, a.qk_clip);
        const int cp = R9 ? ring9_slot(rw.pos) : rw.pos;
        sycl::half *Kc = a.kv.K + (size_t)rw.slot * a.kv.slot_halves;
        sycl::half *Vc = a.kv.Vt + (size_t)rw.slot * a.kv.slot_halves;
#pragma unroll
        for (int k = 0; k < NSV; ++k) {
            const int c = h * HD + 16 * k + lane;
            const float x = v[k] * f;
            if (isv) Vc[(size_t)c * a.kv.vld + cp] = sycl::half(x);
            else Kc[(size_t)cp * kd + c] = sycl::half(x);
        }
    }
    [[gnu::always_inline]] float r_load(int lane, int t, int h) const {
        const int li = lane < a.nr ? lane : 0;
        const float rv = a.R[(size_t)t * rld + (size_t)h * a.nr + li], cl = a.rel_clip[(size_t)h * a.nr + li];
        return lane < a.nr ? rv * cl : 0.0f;
    }
    [[gnu::always_inline]] float r_clip(sycl::sub_group sg, float v, float tf) const {
        float tot = 0.0f;
        tot += sg_sum(sg, v * v);
#pragma unroll
        for (int k = 1; k < NSV; ++k) tot += 0.0f;
        float x = v * clip_factor(tot, a.rel_clip_thr);
        if (a.full) x = x * tf;
        return x;
    }
    void r_row(sycl::sub_group sg, int lane, int g) const {
        const int t = g / a.nh, h = g % a.nh;
        const float tf = a.full ? a.tau[a.rows[t].pos] : 1.0f;
        const float x = r_clip(sg, r_load(lane, t, h), tf);
        if (lane < a.nr) a.Rc[((size_t)t * a.nh + h) * a.nr + lane] = x;
    }
};

// ---- wide windowed attention: WinDecK (TAB false) with a row per sequence ----
template <int G, int CS, int WGS, bool R9>
struct WideWinK {
    static constexpr int NS = WGS / SG, NB = WGS / PVB + 1, CH = HD / CS;
    static constexpr bool NO = WGS > 512;
    static_assert(G >= 1 && G * 128 <= WGS && HD % CS == 0 && CH % SG == 0 && (NB - 1) * CH <= WGS, "WideWinK shape");
    static constexpr bool SLIM = CS == 1;
    WideAttnArgs a;
    sycl::local_accessor<float, 1> qs, S, part, red, st;
    int kd = 0, qld = 0, sld = 0;
    B70_SWA_PROPS
    [[gnu::always_inline]] static int ad(int pos) {
        if constexpr (R9) return ring9_slot(pos);
        else return pos;
    }
    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int lane = (int)sg.get_local_linear_id(), sgi = (int)sg.get_group_linear_id();
        const int l = SLIM ? sgi * SG + lane : (int)it.get_local_id(0);
        const int gq = (int)it.get_group(0), cs = gq % CS, grp = gq / CS, t = grp / a.nkvh, kvh = grp % a.nkvh;
        const WideRow rw = gptr(a.rows)[t];
        const int p = rw.pos, lo = sycl::max(0, p - a.win + 1), nk = p - lo + 1;
        const sycl::half *Kb = gptr(a.kv.K) + (size_t)rw.slot * a.kv.slot_halves;
        const sycl::half *Vb = gptr(a.kv.Vt) + (size_t)rw.slot * a.kv.slot_halves;
        const float *Rc = gptr(a.Rc), *rb = gptr(a.rel_bias), *sink = gptr(a.sink);
        const size_t row0 = (size_t)t * a.nh + (size_t)kvh * G;  // the G rows (t, kvh G + g)
        if (l < G * HD) qs[l] = gptr(a.Q)[(size_t)t * qld + (size_t)kvh * G * HD + l];
        lbar(it);
        { // scores
            const int j = lo + l;
            const bool in = l < nk;
            float sc[G];
#pragma unroll
            for (int g = 0; g < G; ++g) sc[g] = 0.0f;
            if (sycl::any_of_group(sg, in)) {
                const sycl::half *kr = Kb + (size_t)ad(in ? j : p) * kd + (size_t)kvh * HD;
#pragma unroll
                for (int d0 = 0; d0 < HD; d0 += SG) {
                    const sycl::vec<sycl::half, 16> kk = ldh<16>(kr + d0);
                    float qv[G];
#pragma unroll
                    for (int g = 0; g < G; ++g) qv[g] = qs[g * HD + d0 + lane];
#pragma unroll
                    for (int u = 0; u < SG; ++u) {
                        const float kf = (float)kk[u];
#pragma unroll
                        for (int g = 0; g < G; ++g) sc[g] = mac(sc[g], sycl::select_from_group(sg, qv[g], u), kf);
                    }
                }
            }
            const int dist = p - j;
#pragma unroll
            for (int g = 0; g < G; ++g) {
                float v = sc[g] * a.scale;
                if (in && dist < a.ext) v = v + rel_term(rb, Rc + (row0 + g) * a.nr, a.nr, dist);
                v = in ? v : -INFINITY;
                S[g * WGS + l] = v;
                const float m = sg_max(sg, v);
                if (lane == 0) red[g * NS + sgi] = m;
            }
        }
        lbar(it);
        if (l < G) { // the maximum (any order) with the sink
            float mx = -INFINITY;
            for (int i = 0; i < NS; ++i) mx = sycl::fmax(mx, red[l * NS + i]);
            st[l] = sycl::fmax(mx, sink[(size_t)t * sld + kvh * G + l]);
        }
        lbar(it);
        if (l < G * 128) { // exponentials and the lane-strided sums: row l / 128, thread l % 128
            const int g = l / 128, ta = l % 128;
            const float mx = st[g];
            float acc = 0.0f;
            for (int i = ta; i < nk; i += 128) {
                const float e = sycl::exp(S[g * WGS + i] - mx);
                S[g * WGS + i] = e;
                acc += e;
            }
            acc = sg_sum(sg, acc);
            if (lane == 0) red[g * NS + ta / SG] = acc;
        }
        lbar(it);
        if (l < G) {
            float tt = 0.0f;
            for (int i = 0; i < 128 / SG; ++i) tt += red[l * NS + i];
            st[G + l] = 1.0f / (tt + sycl::exp(sink[(size_t)t * sld + kvh * G + l] - st[l]));
        }
        lbar(it);
        if constexpr (NO) { // P = e * (1 / total) once per key
            if (l < nk) {
                float iv[G];
#pragma unroll
                for (int g = 0; g < G; ++g) iv[g] = st[G + g];
#pragma unroll
                for (int g = 0; g < G; ++g) S[g * WGS + l] = S[g * WGS + l] * iv[g];
            }
            lbar(it);
        }
        const int nb = p / PVB - lo / PVB + 1;
        if (l < sycl::min(nb, NB - 1) * CH) {
            const int bi = l / CH, lc = l % CH;
            pv_block(Vb, sg, lane, bi, lc, cs, kvh, lo, p);
            if (nb == NB && bi == 0) pv_block(Vb, sg, lane, NB - 1, lc, cs, kvh, lo, p);
        }
        lbar(it);
        if (l < G * CH) { // the blocks in order, then the gate
            const int g = l / CH, c = cs * CH + l % CH;
            float acc = 0.0f;
            for (int bi = 0; bi < nb; ++bi) acc += part[(g * NB + bi) * CH + l % CH];
            const size_t i = (row0 + g) * HD + c;
            gptr(a.out)[i] = acc * sigmoid_gate(gptr(a.gate)[i]);
        }
    }
    // block bi's part of channel c: keys [max(lo, kb), min(p, kb + 127)] ascending from 0.0f, P = e * (1 / total)
    [[gnu::always_inline]] void pv_block(const sycl::half *Vb, sycl::sub_group sg, int lane, int bi, int lc, int cs, int kvh,
                                         int lo, int p) const {
        const int c = cs * CH + lc;
        const int kb = (lo / PVB + bi) * PVB, ja = sycl::max(lo, kb), jb = sycl::min(p, kb + PVB - 1);
        const sycl::half *vr = Vb + (size_t)(kvh * HD + c) * a.kv.vld;
        float iv[G], acc[G];
#pragma unroll
        for (int g = 0; g < G; ++g) { iv[g] = st[G + g]; acc[g] = 0.0f; }  // P = NO ? S : S * iv
        if (ja == kb && jb == kb + PVB - 1) {
#pragma unroll
            for (int j0 = 0; j0 < PVB; j0 += SG) {
                const sycl::vec<sycl::half, 16> vv = ldh<16>(vr + ad(kb + j0));
                const int rel = (kb - lo) + j0 + lane;
                float pv[G];
#pragma unroll
                for (int g = 0; g < G; ++g) pv[g] = NO ? S[g * WGS + rel] : S[g * WGS + rel] * iv[g];
#pragma unroll
                for (int u = 0; u < SG; ++u) {
                    const float vf = (float)vv[u];
#pragma unroll
                    for (int g = 0; g < G; ++g) acc[g] = mac(acc[g], sycl::select_from_group(sg, pv[g], u), vf);
                }
            }
        } else if (ja <= jb) {
            for (int j0 = (ja - kb) & ~(SG - 1); kb + j0 <= jb; j0 += SG) {
                const int g0 = kb + j0;
                if (g0 >= ja && g0 + SG - 1 <= jb) {
                    const sycl::vec<sycl::half, 16> vv = ldh<16>(vr + ad(g0));
                    const int rel = (g0 - lo) + lane;
                    float pv[G];
#pragma unroll
                    for (int g = 0; g < G; ++g) pv[g] = NO ? S[g * WGS + rel] : S[g * WGS + rel] * iv[g];
#pragma unroll
                    for (int u = 0; u < SG; ++u) {
                        const float vf = (float)vv[u];
#pragma unroll
                        for (int g = 0; g < G; ++g) acc[g] = mac(acc[g], sycl::select_from_group(sg, pv[g], u), vf);
                    }
                } else {
                    for (int j = sycl::max(ja, g0); j <= sycl::min(jb, g0 + SG - 1); ++j) {
                        const float vf = (float)vr[ad(j)];
                        const int rel = j - lo;
#pragma unroll
                        for (int g = 0; g < G; ++g) acc[g] = mac(acc[g], NO ? S[g * WGS + rel] : (S[g * WGS + rel] * iv[g]), vf);
                    }
                }
            }
        }
#pragma unroll
        for (int g = 0; g < G; ++g) part[(g * NB + bi) * CH + lc] = acc[g];
    }
};

// ---- wide full attention, parts: FlashPartK with one token (NT 1) per row group, each row its own sequence; a
// work-group = (row, KV head, one 128-key block); blocks past the row's position write nothing ----
template <int G, bool R9>
struct WideFlashPartK {
    static constexpr int NR = G, KG = PVB / SG;
    WideAttnArgs a;
    sycl::local_accessor<float, 1> sx, smx;
    float *part = nullptr, *pml = nullptr;
    int nblk = 0, b0 = 0, t_first = 0, kd = 0, qld = 0;  // rows [t_first, t_first + launched rows)
    B70_SWA_PROPS
    [[gnu::always_inline]] static int ad(int pos) {
        if constexpr (R9) return ring9_slot(pos);
        else return pos;
    }
    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int lane = (int)sg.get_local_linear_id(), sgi = (int)sg.get_group_linear_id(), c = (int)it.get_local_id(0);
        const int gid = (int)it.get_group(0), b = gid % nblk, kvh = (gid / nblk) % a.nkvh, t = t_first + gid / nblk / a.nkvh;
        const WideRow rw = gptr(a.rows)[t];
        const int kb = (b0 + b) * PVB, p = rw.pos;
        const sycl::half *Kb = gptr(a.kv.K) + (size_t)rw.slot * a.kv.slot_halves;
        const sycl::half *Vb = gptr(a.kv.Vt) + (size_t)rw.slot * a.kv.slot_halves;
        const float *Q = gptr(a.Q), *Rc = gptr(a.Rc), *rb = gptr(a.rel_bias);
        float vv[NR];
        {
            const int g0 = kb + sgi * SG, j = g0 + lane;
            if (g0 > p) {
                if (lane == 0)
#pragma unroll
                    for (int r = 0; r < NR; ++r) smx[r * KG + sgi] = -INFINITY;
#pragma unroll
                for (int r = 0; r < NR; ++r) vv[r] = -INFINITY;
            } else {
                const int jc = sycl::min(j, p);
                const sycl::half *kr = Kb + (size_t)ad(jc) * kd + (size_t)kvh * HD;
                float s[NR];
#pragma unroll
                for (int r = 0; r < NR; ++r) s[r] = 0.0f;
#pragma unroll
                for (int d0 = 0; d0 < HD; d0 += SG) {
                    const sycl::vec<sycl::half, 16> kk = ldh<16>(kr + d0);
                    float qv[NR];
#pragma unroll
                    for (int g = 0; g < G; ++g) qv[g] = Q[(size_t)t * qld + (size_t)(kvh * G + g) * HD + d0 + lane];
#pragma unroll
                    for (int u = 0; u < SG; ++u) {
                        const float kf = (float)kk[u];
#pragma unroll
                        for (int r = 0; r < NR; ++r) s[r] = mac(s[r], sycl::select_from_group(sg, qv[r], u), kf);
                    }
                }
                const int dist = p - j;
#pragma unroll
                for (int g = 0; g < G; ++g) {
                    const size_t row = (size_t)t * a.nh + kvh * G + g;
                    float v = s[g] * a.scale;
                    if (j <= p && dist < a.ext) v = v + rel_term(rb, Rc + row * a.nr, a.nr, dist);
                    vv[g] = v;
                    const float mg = sg_max(sg, j <= p ? v : -INFINITY);
                    if (lane == 0) smx[g * KG + sgi] = mg;
                }
            }
        }
        lbar(it);
        float mb[NR], ls[NR], acc[NR];
#pragma unroll
        for (int r = 0; r < NR; ++r) {
            mb[r] = sg_max(sg, smx[r * KG + (lane & (KG - 1))]);
            ls[r] = 0.0f;
            acc[r] = 0.0f;
        }
        {
            const int g0 = kb + sgi * SG, j = g0 + lane;
            if (g0 <= p)
#pragma unroll
                for (int g = 0; g < G; ++g) sx[g * PVB + sgi * SG + lane] = j <= p ? sycl::exp(vv[g] - mb[g]) : 0.0f;
        }
        lbar(it);
        const sycl::half *vrow = Vb + (size_t)(kvh * HD + c) * a.kv.vld;
        for (int gk = 0; gk < KG; ++gk) {
            const int g0 = kb + gk * SG;
            if (g0 > p) break;
            float ev[NR];
#pragma unroll
            for (int r = 0; r < NR; ++r) {
                ev[r] = sx[r * PVB + gk * SG + lane];
                ls[r] = ls[r] + ev[r];
            }
            if (g0 + SG - 1 <= p) {
                const sycl::vec<sycl::half, 16> v = ldh<16>(vrow + ad(g0));
#pragma unroll
                for (int u = 0; u < SG; ++u) {
                    const float vf = (float)v[u];
#pragma unroll
                    for (int r = 0; r < NR; ++r) acc[r] = mac(acc[r], sycl::select_from_group(sg, ev[r], u), vf);
                }
            } else {
                for (int u = 0; u <= p - g0; ++u) {
                    const float vf = (float)vrow[ad(g0 + u)];
#pragma unroll
                    for (int r = 0; r < NR; ++r) acc[r] = mac(acc[r], sycl::select_from_group(sg, ev[r], u), vf);
                }
            }
        }
        if (p < kb) return;
#pragma unroll
        for (int g = 0; g < G; ++g) {
            const float x = sg_sum(sg, ls[g]);
            const size_t r = ((size_t)(t - t_first) * a.nh + kvh * G + g) * nblk + b;  // chunk-relative row
            gptr(part)[r * HD + c] = acc[g];
            if (c == 0) { gptr(pml)[2 * r] = mb[g]; gptr(pml)[2 * r + 1] = x; }
        }
    }
};

// ---- wide full attention, fold: FlashFoldK with the row's own position ----
struct WideFlashFoldK {
    WideAttnArgs a;
    sycl::local_accessor<float, 1> sl, sal, sbe, sgm;
    const float *part = nullptr, *pml = nullptr;
    float *st = nullptr;
    int nblk = 0, b0 = 0, t_first = 0, from = 0, to = 0, sld = 0;
    B70_SWA_PROPS
    void operator()(sycl::nd_item<1> it) const {
        constexpr int U = 32, NB = 128;
        const auto sg = it.get_sub_group();
        const int rl = (int)it.get_group(0), c = (int)it.get_local_id(0);
        const int t = t_first + rl / a.nh, hh = rl % a.nh, p = gptr(a.rows)[t].pos;
        const size_t row = (size_t)t * a.nh + hh, rr = (size_t)rl;  // absolute row (gate / out), chunk-relative row
        const int nb = sycl::min(p / PVB + 1 - b0, nblk);
        if (from && to && nb <= 0) return;
        const float *pr = gptr(part) + rr * nblk * HD + c, *pm = gptr(pml) + rr * nblk * 2;
        float M = gptr(a.sink)[(size_t)t * sld + hh], L = 1.0f, A = 0.0f;
        if (from) {
            const float *sr = gptr(st) + rr * (HD + 2);
            A = sr[c]; M = sr[HD]; L = sr[HD + 1];
        }
        for (int c0 = 0; c0 < nb; c0 += NB) {
            const int cnt = sycl::min(NB, nb - c0);
            const bool ok = c < cnt;
            const float mb = ok ? pm[2 * (c0 + c)] : -INFINITY;
            if (ok) sl[c] = pm[2 * (c0 + c) + 1];
            const int sid = (int)sg.get_group_linear_id();
            const float si = sycl::inclusive_scan_over_group(sg, mb, sycl::maximum<float>());
            const float se = sycl::exclusive_scan_over_group(sg, mb, sycl::maximum<float>());
            if (sg.get_local_linear_id() == 15) sgm[sid] = si;
            lbar(it);
            float pre = -INFINITY, all = -INFINITY;
#pragma unroll
            for (int k = 0; k < NB / SG; ++k) {
                const float v = sgm[k];
                if (k < sid) pre = sycl::fmax(pre, v);
                all = sycl::fmax(all, v);
            }
            const float mn = sycl::fmax(M, sycl::fmax(pre, si)), mp = sycl::fmax(M, sycl::fmax(pre, se));
            if (ok) { sal[c] = sycl::exp(mp - mn); sbe[c] = sycl::exp(mb - mn); }
            lbar(it);
            int i = 0;
            for (; i + U - 1 < cnt; i += U) {
                float v[U];
#pragma unroll
                for (int u = 0; u < U; ++u) v[u] = pr[(size_t)(c0 + i + u) * HD];
#pragma unroll
                for (int u = 0; u < U; ++u) {
                    const float al = sal[i + u], be = sbe[i + u];
                    L = mac(L * al, sl[i + u], be);
                    A = mac(A * al, v[u], be);
                }
            }
            for (; i < cnt; ++i) {
                const float al = sal[i], be = sbe[i];
                L = mac(L * al, sl[i], be);
                A = mac(A * al, pr[(size_t)(c0 + i) * HD], be);
            }
            M = sycl::fmax(M, all);
            sycl::group_barrier(it.get_group());
        }
        if (to) {
            float *sr = gptr(st) + rr * (HD + 2);
            sr[c] = A;
            if (c == 0) { sr[HD] = M; sr[HD + 1] = L; }
            return;
        }
        const size_t o = row * HD + c;
        gptr(a.out)[o] = (A * (1.0f / L)) * sigmoid_gate(gptr(a.gate)[o]);
    }
};

// ---- wide post convolution + residual: ConvResK (TT 1) with each row's states; thread = (row, channel) ----
template <int KT>
struct WideConvK {
    static constexpr int NS = KT - 1;
    WideConvArgs a;
    B70_SWA_PROPS
    void operator()(sycl::nd_item<2> it) const {
        const int t = (int)it.get_global_id(0), c = (int)it.get_global_id(1);
        if (c >= a.C) return;
        const WideRow rw = a.rows[t];
        const float *si = a.st + ((size_t)rw.par * a.slots + rw.slot) * a.st_slot + a.st_app;
        float *so = a.st + ((size_t)(rw.par ^ 1) * a.slots + rw.slot) * a.st_slot + a.st_app;
        const size_t i = (size_t)t * a.C + c;
        float cw[KT], win[KT];
#pragma unroll
        for (int k = 0; k < KT; ++k) cw[k] = a.w[(size_t)c * KT + k];
#pragma unroll
        for (int k = 0; k < KT; ++k) {
            const bool cur = k == NS;
            const float *base = cur ? a.x : si;
            const size_t idx = cur ? i : (size_t)(a.st_off + c) * NS + (size_t)k;
            win[k] = base[idx];
        }
        const float r = a.res ? a.res[i] : 0.0f;
        float s = 0.0f;
#pragma unroll
        for (int k = 0; k < KT; ++k) s = mac(s, win[k], cw[k]);
        const float o = (win[NS] + s) * a.scale;
        if (a.y) a.y[i] = o;
        if (a.res) a.out[i] = r + o;
#pragma unroll
        for (int k = 0; k < NS; ++k) so[(size_t)(a.st_off + c) * NS + k] = win[1 + k];
    }
};

// ---- cache copy: K rows of 16 halves and transposed-V groups of 16 positions, one item each (edge groups word by
// word); every destination word of the span written once, as the source's bits ----
[[gnu::always_inline]] inline int cache_pos(CacheMap m, int vld, int pos) {
    return m == CacheMap::ring9 ? ring9_slot(pos) : m == CacheMap::mask ? (pos & (vld - 1)) : pos;
}
struct CacheCopyK {
    CacheView s, d;
    int lo = 0, hi = 0, kd = 0, kc = 0, g0 = 0, ng = 0;
    size_t nk = 0, nv = 0;
    B70_SWA_PROPS
    void operator()(sycl::nd_item<1> it) const {
        size_t i = it.get_global_linear_id();
        if (i < nk) {
            const int pos = lo + (int)(i / (size_t)kc), w = (int)(i % (size_t)kc) * SG;
            const sycl::half *src = gptr(s.K) + (size_t)cache_pos(s.map, s.vld, pos) * kd + w;
            sycl::half *dst = gptr(d.K) + (size_t)cache_pos(d.map, d.vld, pos) * kd + w;
            const sycl::vec<sycl::half, 16> v = ldh<16>(src);
            std::memcpy(__builtin_assume_aligned(dst, 32), &v, sizeof(v));
            return;
        }
        i -= nk;
        if (i >= nv) return;
        const int r = (int)(i / (size_t)ng), grp = g0 + SG * (int)(i % (size_t)ng);
        const sycl::half *srow = gptr(s.Vt) + (size_t)r * s.vld;
        sycl::half *drow = gptr(d.Vt) + (size_t)r * d.vld;
        if (grp >= lo && hi - grp >= SG) {
            const sycl::vec<sycl::half, 16> v = ldh<16>(srow + cache_pos(s.map, s.vld, grp));
            std::memcpy(__builtin_assume_aligned(drow + cache_pos(d.map, d.vld, grp), 32), &v, sizeof(v));
            return;
        }
        const int ja = sycl::max(grp, lo), jb = hi - grp > SG ? grp + SG : hi;
        for (int j = ja; j < jb; ++j)
            std::memcpy(drow + cache_pos(d.map, d.vld, j), srow + cache_pos(s.map, s.vld, j), sizeof(sycl::half));
    }
};

inline void check_wide_cache(const WideCache &c, int nkvh, const char *who) {
    need(c.K && c.Vt && c.vld > 0 && c.vld % 16 == 0 && (!c.ring9 || c.vld == RING9), who, "cache geometry");
    need(c.slot_halves >= (size_t)c.vld * (size_t)nkvh * HD && c.slot_halves % 16 == 0, who, "cache slot stride");
    need(aligned_to(c.K, 32) && aligned_to(c.Vt, 32), who, "caches must be 32-byte aligned");
}
inline void check_wide_attn(const WideAttnArgs &a, int G, int max_pos, const char *who) {
    need(a.nrows >= 1 && a.nkvh >= 1 && a.nh == a.nkvh * G, who, "nh must be nkvh * G");
    need(a.Q && a.sink && a.gate && a.out && a.rows, who, "null tensor");
    check_wide_cache(a.kv, a.nkvh, who);
    need(a.ext >= 0 && (a.ext == 0 || (a.Rc && a.rel_bias && a.nr >= 1 && a.nr <= NR_MAX)), who, "bias source");
    need(a.ext == 0 || a.nr != NR_MAX || (aligned_to(a.rel_bias, 16) && aligned_to(a.Rc, 16)), who,
         "rel_bias and Rc must be 16-byte aligned");
    need(max_pos >= 0 && (int64_t)max_pos + a.ext <= (int64_t)std::numeric_limits<int>::max() - 256, who, "positions");
    need(a.kv.ring9 ? (a.win > 0 && a.win <= RING9 - 1) : max_pos < a.kv.vld, who, "the cache must hold the window");
    const int qld = a.q_ld > 0 ? a.q_ld : a.nh * HD, sld = a.sink_ld > 0 ? a.sink_ld : a.nh;
    need(qld >= a.nh * HD && sld >= a.nh, who, "q_ld/sink_ld too small");
}

} // namespace detail

inline void launch_wide_prep(sycl::queue &q, const WidePrepArgs &a) {
    using namespace detail;
    const char *who = "launch_wide_prep";
    need(a.nrows >= 1 && a.nh >= 1 && a.nkvh >= 1 && a.nh % a.nkvh == 0 && a.slots >= 1, who, "shape");
    need(a.nr >= 1 && a.nr <= NR_MAX, who, "nr must be 1..16");
    need(a.ktaps >= 1 && a.ktaps <= KT_MAX, who, "ktaps must be 1..8");
    need(a.Q && a.q_clip && a.Kr && a.Vr && a.k_conv && a.v_conv && a.R && a.Rc && a.rel_clip && a.rows, who, "null tensor");
    need(!a.full || (a.tau && a.dynK && a.dynV), who, "full layers need tau and dynamic taps");
    check_wide_cache(a.kv, a.nkvh, who);
    const int kd = a.nkvh * HD;
    const size_t need_st = (size_t)2 * (size_t)kd * (size_t)(a.ktaps - 1);
    need(a.st && a.st_app <= a.st_slot && need_st <= a.st_slot - a.st_app, who, "states");
    const int qld = a.q_ld > 0 ? a.q_ld : a.nh * HD, kvld = a.kv_ld > 0 ? a.kv_ld : kd, rld = a.r_ld > 0 ? a.r_ld : a.nh * a.nr;
    need(qld >= a.nh * HD && kvld >= kd && rld >= a.nh * a.nr, who, "row strides");
    const size_t nq = mul_ck((size_t)a.nrows, (size_t)a.nh, who), nk = mul_ck((size_t)a.nrows, (size_t)a.nkvh, who);
    const size_t nrows = 2 * nq + 2 * nk, nwg = round_up(nrows, 8) / 8;
    need(nrows < (size_t)std::numeric_limits<int>::max() / 2 && nwg < (size_t)std::numeric_limits<int>::max() / 128, who,
         "too many rows");
    const sycl::nd_range<1> nd(nwg * 128, 128);
    auto go = [&]<int KT>() {
        if (a.kv.ring9) ::b70::prof_emit(q.parallel_for(nd, WidePrepK<KT, true>{a, (int)nq, (int)nk, (int)nrows, qld, kvld, rld, kd}));
        else ::b70::prof_emit(q.parallel_for(nd, WidePrepK<KT, false>{a, (int)nq, (int)nk, (int)nrows, qld, kvld, rld, kd}));
    };
    switch (a.ktaps) {
    case 1: go.template operator()<1>(); break;
    case 2: go.template operator()<2>(); break;
    case 3: go.template operator()<3>(); break;
    case 4: go.template operator()<4>(); break;
    case 5: go.template operator()<5>(); break;
    case 6: go.template operator()<6>(); break;
    case 7: go.template operator()<7>(); break;
    default: go.template operator()<8>(); break;
    }
}

// Windowed applications (a.win in 1..1024), every row one token of its own sequence; max_pos: the largest row position
// (host-known). Channel splits CS = 2 for 1..2 rows, else 1; 512-thread work-groups when every row has <= 512 keys (the
// one-token step's choices; the values do not depend on them).
template <int G>
inline void launch_wide_attn_window(sycl::queue &q, const WideAttnArgs &a, int max_pos) {
    using namespace detail;
    const char *who = "launch_wide_attn_window";
    check_wide_attn(a, G, max_pos, who);
    need(a.win > 0 && a.win <= 1024, who, "win must be 1..1024");
    const int kd = a.nkvh * HD, qld = a.q_ld > 0 ? a.q_ld : a.nh * HD, sld = a.sink_ld > 0 ? a.sink_ld : a.nh;
    const int nkmax = std::min(a.win, max_pos + 1);
    auto run = [&]<int CS, int WGS>() {
        auto go = [&]<bool R9>() {
            using K = WideWinK<G, CS, WGS, R9>;
            const size_t ng = mul_ck((size_t)a.nrows * a.nkvh, CS, who);
            ::b70::prof_emit(q.submit([&](sycl::handler &h) {
                K k{a, sycl::local_accessor<float, 1>(G * HD, h), sycl::local_accessor<float, 1>(G * WGS, h),
                    sycl::local_accessor<float, 1>(G * K::NB * K::CH, h), sycl::local_accessor<float, 1>(G * K::NS, h),
                    sycl::local_accessor<float, 1>(2 * G, h), kd, qld, sld};
                h.parallel_for(sycl::nd_range<1>(ng * WGS, WGS), k);
            }));
        };
        if (a.kv.ring9) go.template operator()<true>();
        else go.template operator()<false>();
    };
    if constexpr (G <= 4) {
        if (nkmax <= 512) { if (a.nrows <= 2) run.template operator()<2, 512>(); else run.template operator()<1, 512>(); return; }
    }
    if (a.nrows <= 2) run.template operator()<2, 1024>(); else run.template operator()<1, 1024>();
}

// Full-attention applications (a.win == 0, flash definition), every row one token of its own sequence: parts of
// (row, block) + the fold, in row chunks (all blocks) or, past the workspace, block chunks of 128-block multiples with
// the fold state in ws.st (launch_attn_full's chunking; the values do not depend on it).
template <int G>
inline void launch_wide_attn_full(sycl::queue &q, const WideAttnArgs &a, const Workspace &ws, int max_pos) {
    using namespace detail;
    const char *who = "launch_wide_attn_full";
    need(q.is_in_order(), who, "needs an in-order queue");
    check_wide_attn(a, G, max_pos, who);
    need(a.win == 0, who, "win must be 0");
    const int kd = a.nkvh * HD, qld = a.q_ld > 0 ? a.q_ld : a.nh * HD, sld = a.sink_ld > 0 ? a.sink_ld : a.nh;
    const int nball = max_pos / PVB + 1;
    const size_t rows_tok = (size_t)a.nh;
    need(ws.part && ws.pml && ws.part_rows_blocks >= rows_tok, who, "workspace parts too small");
    auto launch_part = [&](int t_first, int ntk, int b0, int nblk) {
        const size_t ng = mul_ck(mul_ck((size_t)ntk, (size_t)a.nkvh, who), (size_t)nblk, who);
        need(ng <= (size_t)std::numeric_limits<int>::max(), who, "grid");
        auto go = [&]<bool R9>() {
            ::b70::prof_emit(q.submit([&](sycl::handler &h) {
                WideFlashPartK<G, R9> k{a, sycl::local_accessor<float, 1>((size_t)G * PVB, h),
                                        sycl::local_accessor<float, 1>((size_t)G * (PVB / SG), h),
                                        ws.part, ws.pml, nblk, b0, t_first, kd, qld};
                h.parallel_for(sycl::nd_range<1>(ng * HD, HD), k);
            }));
        };
        if (a.kv.ring9) go.template operator()<true>();
        else go.template operator()<false>();
    };
    auto launch_fold = [&](int t_first, int ntk, int b0, int nblk, int from, int to) {
        ::b70::prof_emit(q.submit([&](sycl::handler &h) {
            WideFlashFoldK k{a, sycl::local_accessor<float, 1>(HD, h), sycl::local_accessor<float, 1>(HD, h),
                             sycl::local_accessor<float, 1>(HD, h), sycl::local_accessor<float, 1>(HD / SG, h),
                             ws.part, ws.pml, ws.st, nblk, b0, t_first, from, to, sld};
            h.parallel_for(sycl::nd_range<1>(mul_ck((size_t)ntk * a.nh, HD, who), HD), k);
        }));
    };
    const size_t per_tok = mul_ck(rows_tok, (size_t)nball, who);
    if (per_tok <= ws.part_rows_blocks) {
        const int tchunk = (int)std::min<size_t>((size_t)a.nrows, ws.part_rows_blocks / per_tok);
        for (int t = 0; t < a.nrows; t += tchunk) {
            const int n = std::min(tchunk, a.nrows - t);
            launch_part(t, n, 0, nball);
            launch_fold(t, n, 0, nball, 0, 0);
        }
        return;
    }
    const int tchunk = std::min(a.nrows, 8);
    const size_t bcap = ws.part_rows_blocks / (rows_tok * (size_t)tchunk) / 128 * 128;
    need(bcap >= 128, who, "workspace parts too small for a 128-block chunk");
    need(ws.st && ws.st_rows >= (size_t)tchunk * a.nh, who, "workspace fold state too small");
    for (int t = 0; t < a.nrows; t += tchunk) {
        const int n = std::min(tchunk, a.nrows - t);
        for (int b0 = 0; b0 < nball; b0 += (int)bcap) {
            const int nblk = (int)std::min<size_t>(bcap, (size_t)(nball - b0));
            launch_part(t, n, b0, nblk);
            launch_fold(t, n, b0, nblk, b0 > 0, b0 + nblk < nball);
        }
    }
}

inline void launch_wide_conv(sycl::queue &q, const WideConvArgs &a) {
    using namespace detail;
    const char *who = "launch_wide_conv";
    need(a.nrows >= 1 && a.C >= 1 && a.ktaps >= 1 && a.ktaps <= KT_MAX && a.x && a.w && a.rows && a.slots >= 1, who, "shape");
    need(a.st_off >= 0 && a.st_off <= std::numeric_limits<int>::max() - a.C, who, "state offset");
    const size_t need_st = (size_t)(a.st_off + a.C) * (size_t)(a.ktaps - 1);
    need(a.st && a.st_app <= a.st_slot && need_st <= a.st_slot - a.st_app, who, "states");
    need((a.res == nullptr) == (a.out == nullptr), who, "res and out go together");
    need(a.y || a.out, who, "no output");
    need(a.y != a.x && a.out != a.x, who, "in-place conv");
    (void)mul_ck((size_t)a.nrows, (size_t)a.C, who);
    need(a.C <= std::numeric_limits<int>::max() - 256, who, "channels");
    const sycl::nd_range<2> nd(sycl::range<2>((size_t)a.nrows, round_up((size_t)a.C, 256)), sycl::range<2>(1, 256));
    auto go = [&]<int KT>() { ::b70::prof_emit(q.parallel_for(nd, WideConvK<KT>{a})); };
    switch (a.ktaps) {
    case 1: go.template operator()<1>(); break;
    case 2: go.template operator()<2>(); break;
    case 3: go.template operator()<3>(); break;
    case 4: go.template operator()<4>(); break;
    case 5: go.template operator()<5>(); break;
    case 6: go.template operator()<6>(); break;
    case 7: go.template operator()<7>(); break;
    default: go.template operator()<8>(); break;
    }
}

// Positions [lo, hi) of one sequence from cache s to cache d (separate allocations, 32-byte aligned bases, in-order
// queue): bit copies. Every position of the span needs its own cache position in d (hi - lo <= d's positions).
inline void launch_cache_copy(sycl::queue &q, const CacheView &s, const CacheView &d, int lo, int hi, int kd) {
    using namespace detail;
    const char *who = "launch_cache_copy";
    need(lo >= 0 && hi >= lo && kd >= SG && kd % SG == 0, who, "span or kd");
    if (hi == lo) return;
    need(q.is_in_order(), who, "needs an in-order queue");
    for (const CacheView *c : {&s, &d}) {
        need(c->K && c->Vt && c->vld >= SG && c->vld % SG == 0, who, "cache geometry");
        need(aligned_to(c->K, 32) && aligned_to(c->Vt, 32), who, "caches must be 32-byte aligned");
        need(c->map != CacheMap::mask || (c->vld & (c->vld - 1)) == 0, who, "mask caches need a power-of-two vld");
        need(c->map != CacheMap::ring9 || c->vld == RING9, who, "ring9 caches have vld RING9");
        need(c->map != CacheMap::linear || hi <= c->vld, who, "linear cache too short");
    }
    need(hi - lo <= s.vld && hi - lo <= d.vld, who, "the span does not fit the caches");
    const size_t bytes_s = (size_t)s.vld * kd * sizeof(sycl::half), bytes_d = (size_t)d.vld * kd * sizeof(sycl::half);
    auto apart = [](const void *x, size_t xn, const void *y, size_t yn) {
        const auto u = reinterpret_cast<uintptr_t>(x), v = reinterpret_cast<uintptr_t>(y);
        return u + xn <= v || v + yn <= u;
    };
    need(apart(d.K, bytes_d, d.Vt, bytes_d) && apart(d.K, bytes_d, s.K, bytes_s) && apart(d.K, bytes_d, s.Vt, bytes_s) &&
             apart(d.Vt, bytes_d, s.K, bytes_s) && apart(d.Vt, bytes_d, s.Vt, bytes_s),
         who, "the destination overlaps a source or itself");
    CacheCopyK k{s, d, lo, hi, kd, kd / SG, lo & ~(SG - 1), 0, 0, 0};
    k.ng = (hi - 1 - k.g0) / SG + 1;
    k.nk = mul_ck((size_t)(hi - lo), (size_t)k.kc, who);
    k.nv = mul_ck((size_t)kd, (size_t)k.ng, who);
    const size_t items = round_up(k.nk + k.nv, 128);
    ::b70::prof_emit(q.parallel_for(sycl::nd_range<1>(items, 128), k));
}

#undef B70_SWA_PROPS

} // namespace b70::swa_relpe
