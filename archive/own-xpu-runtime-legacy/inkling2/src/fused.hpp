// fused.hpp: groups of the small per-application kernels of ops.hpp merged into single launches. Each value is
// computed with exactly the operations of the ops.hpp kernels it replaces, in the same order, so results are
// bit-identical; only the work layout changes.
//  - attn_prep: Q clip (+ log-scaled positions), K and V short convolutions + clip / rms norm + 16-bit cache store,
//    R clip (+ positions) and the relative bias table, in one launch of 128-thread work-groups.
//  - attn_tail: the post-attention convolution and the residual add.
//  - ffn_tail: the expert combine, the post-FFN convolution and the residual add.
// Convolution states are double-buffered: every kernel reads the state of the previous call (st_in) and writes the
// new one (st_out), so no separate state-store kernel is needed and no thread overwrites a state another still reads.
// Row sums over 128 values use 128-thread work-groups: ops.hpp's 256-thread rows of 128 values add eight exact zeros
// after the same first eight sub-group sums, which leaves a sum of squares unchanged.
#pragma once
#include "warm.hpp"
#include "ops.hpp"
#include "live_plan.hpp"

namespace ink::fz {

using ops::wg_sum;

// the conv window x(t-3..t) of channel c: rows of x for t >= 0, the previous state before
inline void conv_win(const float *x, int C, const float *st, int off, int c, int t, float *win) {
    for (int i = 0; i < 4; ++i) {
        int tt = t - 3 + i;
        win[i] = tt >= 0 ? x[(size_t)tt * C + c] : st[(size_t)(off + c) * 3 + (3 + tt)];
    }
}
// ops::convolve's formula; dt: the dynamic taps of this channel's head (or null)
inline float conv_out(const float *win, const float *w, int c, const float *dt, float scale) {
    float s = 0.0f;
    for (int i = 0; i < 4; ++i) s = mac(s, win[i], w[c * 4 + i]);
    if (dt)
        for (int lag = 0; lag < 4; ++lag) s = s + win[3 - lag] * dt[lag];
    return (win[3] + s) * scale;
}
// the state after the call, from the last token's window (= ops::conv_store)
inline void conv_save(float *st, int off, int c, const float *win) {
    for (int k = 0; k < 3; ++k) st[(size_t)(off + c) * 3 + k] = win[1 + k];
}
// host: convolve()'s output scale
inline float conv_scale(bool dyn) { return 1.0f / std::sqrt((float)((dyn ? 2 : 1) * 4 + 1)); }

constexpr int PREP_WG = 128;

// steps whose rows belong to different sequences (Engine::step_rows: one token of each): row t's convolution states,
// caches and position. A kernel given these tables treats every row as the only token of its own step (the window's
// earlier inputs from the row's state, the state saved after it), so each row gets the values of a one-token step
struct SeqRow {
    const float *st_in; float *st_out; // this application's states of the row's sequence
    sycl::half *Kc, *Vc;               // its caches of this application
    const float *tau;                  // tau_all + its position
    int pos, pad;
};

struct PrepArgs {
    int ntok, pos0, nh, nkvh, hd, nr, ext;
    int q0 = 0;             // app 47: Q and R/Rc rows [q0, ntok) only; K/V, caches and states still cover every row
    bool full;            // full attention: dynamic K/V taps and log-scaled positions
    const float *tau;     // [ntok]
    float *Q; const float *q_clip; float qk_clip;
    const float *Kr, *Vr, *dynK, *dynV, *k_conv, *v_conv;
    const float *st_in; float *st_out; // this application's states (K at 0, V at kd)
    float *st_tok = nullptr; size_t sst = 0; // checking guesses: token t < ntok - 1 also writes its state at st_tok + t * sst
    float *Kx = nullptr, *Vx = nullptr; // dump-only FP32 rows; null: only the FP16 caches are stored
    sycl::half *Kc, *Vc;
    int vld;              // > 0: V cache transposed, Vc[(kvh*hd + c) * vld + position] (attn_pv_t)
    int km = 0x7fffffff;  // cache slot of a position: position & km (windowed layers: a ring of km + 1 positions)
    float eps, kv_scale;
    const float *R; float *Rc; const float *rel_clip; float rel_clip_thr; const float *rel_bias; float *tab; // R clipped into Rc
    // tab null: Rc only (attn_scores_tile computes the bias itself)
    // tab_live > 0: the step reads table distances [0, tab_live) only (live_plan.hpp bias_live_dist); just the PREP_WG-entry
    // segments holding them are written, each entry as before; later entries keep what the buffer held (0: all ext)
    int tab_live = 0;
    const SeqRow *mr = nullptr; // rows of different sequences (ntok rows): states, caches and positions per row
    int r_head_off = 0;         // optional R input head offset (0: contiguous [ntok, nh, nr])
    int r_head_stride = 0;      // optional R input head stride per token (0: nh)
};

inline int prep_r_head_stride(const PrepArgs &a, const char *who) {
    if (a.nh <= 0 || a.r_head_off < 0 || a.r_head_stride < 0 || (a.r_head_off > 0 && a.r_head_stride == 0))
        throw std::runtime_error(std::string(who) + ": invalid r_head_off/stride");
    const int r_stride = a.r_head_stride > 0 ? a.r_head_stride : a.nh;
    if (a.r_head_off > r_stride || a.nh > r_stride - a.r_head_off)
        throw std::runtime_error(std::string(who) + ": invalid r_head_off/stride");
    return r_stride;
}

inline sycl::event attn_prep(sycl::queue &q, PrepArgs a) {
    if (a.hd != PREP_WG || a.nr > SG || a.ext % PREP_WG || a.q0 < 0 || a.q0 > a.ntok || (a.q0 && a.mr))
        throw std::runtime_error("attn_prep: unsupported shape");
    const int r_stride = prep_r_head_stride(a, "attn_prep");
    // Host pre-offset for live Q/R suffix [q0, ntok): kernel body stays identical to unpruned HEAD!
    // K/V branches never read Q, R, Rc, tab, or tau.
    if (a.q0 > 0) {
        const size_t qrows = (size_t)a.q0 * a.nh;
        a.Q += qrows * a.hd;
        a.R += (size_t)a.q0 * (size_t)r_stride * a.nr;
        a.Rc += qrows * a.nr;
        if (a.tab) a.tab += qrows * a.ext;
        if (a.tau) a.tau += a.q0;
    }
    // Live Q/R rows: ext / PREP_WG groups per R row (tab_live: the ceil(tab_live / PREP_WG) holding the live distances),
    // one table entry per thread (each group clips the row itself; the first writes it to Rc). K/V retain all ntok rows.
    const int nq = (a.ntok - a.q0) * a.nh, nk = a.ntok * a.nkvh, nch = a.tab ? bias_segs(a.ext, a.tab_live, PREP_WG) : 1,
              ngroups = nq + 2 * nk + nq * nch;
    return q.submit([&](sycl::handler &h) {
        sycl::local_accessor<float, 1> slm(PREP_WG / SG, h), rs(SG, h);
        h.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t)ngroups * PREP_WG), sycl::range<1>(PREP_WG)),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            int g = (int)it.get_group(0), l = (int)it.get_local_id(0);
            const int hd = a.hd, kd = a.nkvh * a.hd;
            if (g < nq) { // Q: clip with the per-head scale (ops::clip), then the positions (ops::scale_rows)
                int t = g / a.nh, hh = g % a.nh;
                float *row = a.Q + (size_t)g * hd;
                float v = row[l] * a.q_clip[(size_t)hh * hd + l];
                float norm = sycl::sqrt(wg_sum<PREP_WG>(it, v * v, &slm[0])) * 1.0f + 1e-6f;
                float f = sycl::clamp(a.qk_clip / norm, 0.0f, 1.0f);
                float x = v * f;
                if (a.full) x = x * (a.mr ? *a.mr[t].tau : a.tau[t]);
                row[l] = x;
                return;
            }
            g -= nq;
            if (g < 2 * nk) { // K or V: convolution (ops::convolve), K clip / V rms norm, cache store (ops::kv_store)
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
                float v = conv_out(win, isv ? a.v_conv : a.k_conv, c, dyn ? dyn + (size_t)t * a.nkvh * 4 + hh * 4 : nullptr,
                                   a.kv_scale);
                float tot = wg_sum<PREP_WG>(it, v * v, &slm[0]);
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
                return;
            }
            g -= 2 * nk;
            { // R: clip with the per-head scale, the positions, then the bias table (ops::rel_table)
                const int ch = g % nch;
                g /= nch;
                int t = g / a.nh, hh = g % a.nh;
                const float *row = a.R + ((size_t)t * (size_t)r_stride + (size_t)(a.r_head_off + hh)) * a.nr;
                float v = l < a.nr ? row[l] * a.rel_clip[(size_t)hh * a.nr + l] : 0.0f;
                float norm = sycl::sqrt(wg_sum<PREP_WG>(it, v * v, &slm[0])) * 1.0f + 1e-6f;
                float f = sycl::clamp(a.rel_clip_thr / norm, 0.0f, 1.0f);
                if (l < a.nr) {
                    float x = v * f;
                    if (a.full) x = x * (a.mr ? *a.mr[t].tau : a.tau[t]);
                    if (ch == 0) a.Rc[(size_t)g * a.nr + l] = x;
                    rs[l] = x;
                }
                if (!a.tab) return; // the same for the whole group
                sycl::group_barrier(it.get_group());
                const int dd = ch * PREP_WG + l;
                const float *b = a.rel_bias + (size_t)dd * a.nr;
                float s = 0.0f;
                for (int i = 0; i < a.nr; ++i) s = mac(s, b[i], rs[i]);
                a.tab[(size_t)g * a.ext + dd] = s;
            }
        });
    });
}

// attn_prep without the bias table (a.tab null: prompt tiles) with one sub-group per row: lane l holds channels l + 16 k
// (k = 0..7), i.e. lane l of attn_prep's sub-group k, so each k's sg_sum is that sub-group's and the 8 partial sums are
// added in wg_sum's order (the R rows: sub-group 0's sum, then 7 zeros): the same values without local memory or
// barriers, and an R row (16 values) takes one sub-group instead of 8. sgw sub-groups (rows) per work-group.
inline sycl::event attn_prep_sg(sycl::queue &q, PrepArgs a, int sgw) {
    if (a.hd != PREP_WG || a.nr != SG || a.tab || a.mr || a.q0 < 0 || a.q0 > a.ntok)
        throw std::runtime_error("attn_prep_sg: unsupported shape");
    const int r_stride = prep_r_head_stride(a, "attn_prep_sg");
    if (a.q0 > 0) {
        const size_t qrows = (size_t)a.q0 * a.nh;
        a.Q += qrows * a.hd;
        a.R += (size_t)a.q0 * (size_t)r_stride * a.nr;
        a.Rc += qrows * a.nr;
        if (a.tau) a.tau += a.q0;
    }
    constexpr int NK = PREP_WG / SG;
    const int nq = (a.ntok - a.q0) * a.nh, nk = a.ntok * a.nkvh, nrows = 2 * nq + 2 * nk, ngr = (nrows + sgw - 1) / sgw;
    return q.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t)ngr * sgw * SG), sycl::range<1>((size_t)sgw * SG)),
                          [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
        auto sg = it.get_sub_group();
        const int l = (int)sg.get_local_linear_id();
        int g = (int)it.get_group(0) * sgw + (int)sg.get_group_linear_id();
        if (g >= nrows) return;
        const int hd = a.hd, kd = a.nkvh * a.hd;
        if (g < nq) {
            int t = g / a.nh, hh = g % a.nh;
            float *row = a.Q + (size_t)g * hd;
            float v[NK], tot = 0.0f;
#pragma unroll
            for (int k = 0; k < NK; ++k) v[k] = row[l + SG * k] * a.q_clip[(size_t)hh * hd + l + SG * k];
#pragma unroll
            for (int k = 0; k < NK; ++k) tot += sg_sum(sg, v[k] * v[k]);
            float norm = sycl::sqrt(tot) * 1.0f + 1e-6f;
            float f = sycl::clamp(a.qk_clip / norm, 0.0f, 1.0f);
#pragma unroll
            for (int k = 0; k < NK; ++k) {
                float x = v[k] * f;
                if (a.full) x = x * a.tau[t];
                row[l + SG * k] = x;
            }
            return;
        }
        g -= nq;
        if (g < 2 * nk) {
            const bool isv = g >= nk;
            if (isv) g -= nk;
            int t = g / a.nkvh, hh = g % a.nkvh;
            const float *xr = isv ? a.Vr : a.Kr;
            const float *dyn = a.full ? (isv ? a.dynV : a.dynK) : nullptr;
            const int off = isv ? kd : 0;
            float win[NK][4], v[NK], tot = 0.0f;
#pragma unroll
            for (int k = 0; k < NK; ++k) {
                const int c = hh * hd + l + SG * k;
                conv_win(xr, kd, a.st_in, off, c, t, win[k]);
                v[k] = conv_out(win[k], isv ? a.v_conv : a.k_conv, c, dyn ? dyn + (size_t)t * a.nkvh * 4 + hh * 4 : nullptr, a.kv_scale);
            }
#pragma unroll
            for (int k = 0; k < NK; ++k) tot += sg_sum(sg, v[k] * v[k]);
            float f;
            if (!isv) {
                float norm = sycl::sqrt(tot) * 1.0f + 1e-6f;
                f = sycl::clamp(a.qk_clip / norm, 0.0f, 1.0f);
            } else f = 1.0f / sycl::sqrt(tot / hd + a.eps);
            const int slot = (a.pos0 + t) & a.km;
#pragma unroll
            for (int k = 0; k < NK; ++k) {
                const int c = hh * hd + l + SG * k;
                const float x = v[k] * f;
                prep_kv_store(isv ? a.Vx : a.Kx, (size_t)t * kd + c, x);
                if (isv && a.vld > 0) a.Vc[(size_t)c * a.vld + slot] = sycl::half(x);
                else (isv ? a.Vc : a.Kc)[(size_t)slot * kd + c] = sycl::half(x);
                if (t == a.ntok - 1) conv_save(a.st_out, off, c, win[k]);
                else if (a.st_tok) conv_save(a.st_tok + (size_t)t * a.sst, off, c, win[k]);
            }
            return;
        }
        g -= 2 * nk;
        { // R (16 values = one per lane): wg_sum's total is sub-group 0's sum plus 7 zeros
            int t = g / a.nh, hh = g % a.nh;
            const float *row = a.R + ((size_t)t * (size_t)r_stride + (size_t)(a.r_head_off + hh)) * a.nr;
            float v = row[l] * a.rel_clip[(size_t)hh * a.nr + l];
            float tot = 0.0f;
            tot += sg_sum(sg, v * v);
#pragma unroll
            for (int k = 1; k < NK; ++k) tot += 0.0f;
            float norm = sycl::sqrt(tot) * 1.0f + 1e-6f;
            float f = sycl::clamp(a.rel_clip_thr / norm, 0.0f, 1.0f);
            float x = v * f;
            if (a.full) x = x * a.tau[t];
            a.Rc[(size_t)g * a.nr + l] = x;
        }
    });
}
inline int prep_sg_sgw() { // INK_PREP_SG=<rows per work-group> (default 8; 0 = attn_prep)
    static const int v = std::getenv("INK_PREP_SG") ? std::atoi(std::getenv("INK_PREP_SG")) : 8;
    return v;
}

// attn_out = convolution of ob (ops::convolve, no dynamic taps); ffn_inp = inpSA + attn_out (if inpSA)
inline sycl::event attn_tail(sycl::queue &q, const float *ob, const float *st_in, float *st_out, int off, const float *w,
                             float scale, float *attn_out, const float *inpSA, float *ffn_inp, int E, int ntok,
                             float *st_tok = nullptr, size_t sst = 0, const SeqRow *mr = nullptr) {
    return q.parallel_for(sycl::range<2>((size_t)ntok, (size_t)E), [=](sycl::id<2> id) {
        int t = (int)id[0], c = (int)id[1];
        float win[4];
        if (mr) conv_win(ob + (size_t)t * E, E, mr[t].st_in, off, c, 0, win); // (each row its own sequence's state)
        else conv_win(ob, E, st_in, off, c, t, win);
        float o = conv_out(win, w, c, nullptr, scale);
        size_t i = (size_t)t * E + c;
        attn_out[i] = o;
        if (inpSA) ffn_inp[i] = inpSA[i] + o;
        if (mr) conv_save(mr[t].st_out, off, c, win);
        else if (t == ntok - 1) conv_save(st_out, off, c, win);
        else if (st_tok) conv_save(st_tok + (size_t)t * sst, off, c, win);
    });
}

// ops::moe_combine's value for token t, channel c. Up to 8 slots: every read first (no per-slot branch around a read
// and its use, so the reads go out together), then the same operations in the same order
inline float combine(const float *y, const float *escale, const int32_t *ids, const float *w, int nu, int n, int t, int c) {
    if (nu <= 8) {
        float yv[8], wv[8], ev[8];
        int iv[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int s = t * nu + (k < nu ? k : 0);
            yv[k] = y[(size_t)s * n + c];
            wv[k] = w[s];
            iv[k] = ids[s];
        }
#pragma unroll
        for (int k = 0; k < 8; ++k) ev[k] = escale ? escale[iv[k]] : 1.0f;
        float acc = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            if (k >= nu) break;
            float v = yv[k];
            if (escale) v = v * ev[k];
            v = v * wv[k];
            acc = k == 0 ? v : acc + v;
        }
        return acc;
    }
    float acc = 0.0f;
    for (int k = 0; k < nu; ++k) {
        int s = t * nu + k;
        float v = y[(size_t)s * n + c];
        if (escale) v = v * escale[ids[s]];
        v = v * w[s];
        acc = k == 0 ? v : acc + v;
    }
    return acc;
}
// The expert outputs as segment sums (xmx_moe.hpp XSmall3): slot s's row r of tile tl (sloc[s] = tl << 4 | r) is
// ys[((tl nseg + g) mmax + r) n + c] for segments g, added in order from 0 (as small_fold_out_c), then as combine.
struct YSeg { const float *ys = nullptr; const int32_t *sloc = nullptr; int nseg = 0, mmax = 0; };
inline float combine_seg(YSeg sg, const float *escale, const int32_t *ids, const float *w, int nu, int n, int t, int c) {
    constexpr int NU = 8, NS = 5; // 8 experts, down of 1,152 inputs: the reads first (unrolled), the same operations
    if (nu == NU && sg.nseg == NS) {
        int loc[NU];
        float wv[NU], ev[NU], v[NU][NS];
#pragma unroll
        for (int k = 0; k < NU; ++k) {
            const int s = t * NU + k;
            loc[k] = sg.sloc[s];
            wv[k] = w[s];
            ev[k] = escale ? escale[ids[s]] : 1.0f;
        }
#pragma unroll
        for (int k = 0; k < NU; ++k) {
            const int tl = loc[k] >> 4, r = loc[k] & 15;
#pragma unroll
            for (int g = 0; g < NS; ++g) v[k][g] = sg.ys[((size_t)(tl * NS + g) * sg.mmax + r) * n + c];
        }
        float acc = 0.0f;
#pragma unroll
        for (int k = 0; k < NU; ++k) {
            float y = 0.0f;
#pragma unroll
            for (int g = 0; g < NS; ++g) y = y + v[k][g];
            if (escale) y = y * ev[k];
            y = y * wv[k];
            acc = k == 0 ? y : acc + y;
        }
        return acc;
    }
    float acc = 0.0f;
    for (int k = 0; k < nu; ++k) {
        int s = t * nu + k;
        const int tl = sg.sloc[s] >> 4, r = sg.sloc[s] & 15;
        float v = 0.0f;
        for (int g = 0; g < sg.nseg; ++g) v = v + sg.ys[((size_t)(tl * sg.nseg + g) * sg.mmax + r) * n + c];
        if (escale) v = v * escale[ids[s]];
        v = v * w[s];
        acc = k == 0 ? v : acc + v;
    }
    return acc;
}
// moe = combine of the expert outputs; ffn_out = convolution of moe; out = fi + ffn_out. The window's earlier tokens
// are combined again by each thread (the same values), so tokens need no second pass. ys.ys: the outputs as segment sums.
inline sycl::event ffn_tail(sycl::queue &q, const float *y, const float *escale, const int32_t *ids, const float *w, int nu,
                            const float *st_in, float *st_out, int off, const float *cw, float scale, float *ffn_out,
                            const float *fi, float *out, int E, int ntok, float *st_tok = nullptr, size_t sst = 0,
                            const SeqRow *mr = nullptr, YSeg ys = {}) {
    return q.parallel_for(sycl::range<2>((size_t)ntok, (size_t)E), [=](sycl::id<2> id) {
        int t = (int)id[0], c = (int)id[1];
        float win[4];
        auto comb = [&](int tt) { return ys.ys ? combine_seg(ys, escale, ids, w, nu, E, tt, c) : combine(y, escale, ids, w, nu, E, tt, c); };
        if (mr) { // each row its own sequence's state: its earlier inputs from the state, then its own combine
            for (int i = 0; i < 3; ++i) win[i] = mr[t].st_in[(size_t)(off + c) * 3 + i];
            win[3] = comb(t);
        } else
            for (int i = 0; i < 4; ++i) {
                int tt = t - 3 + i;
                win[i] = tt >= 0 ? comb(tt) : st_in[(size_t)(off + c) * 3 + (3 + tt)];
            }
        float o = conv_out(win, cw, c, nullptr, scale);
        size_t i = (size_t)t * E + c;
        ffn_out[i] = o;
        out[i] = fi[i] + o;
        if (mr) conv_save(mr[t].st_out, off, c, win);
        else if (t == ntok - 1) conv_save(st_out, off, c, win);
        else if (st_tok) conv_save(st_tok + (size_t)t * sst, off, c, win);
    });
}

// Same-sequence short ffn_tail: one subgroup per (token, 16-channel tile). Compute each rounded combine once into SLM,
// synchronize the token subgroups, then run the original window, convolution, residual and state stores. No token padding;
// channel-padding lanes skip both phases' memory operations but reach the barrier. YSeg and flat y share this one kernel.
constexpr int FFN_REUSE_TC = SG, FFN_REUSE_MAX = 8;
inline sycl::event ffn_tail_reuse(sycl::queue &q, const float *y, const float *escale, const int32_t *ids, const float *w,
                                  int nu, const float *st_in, float *st_out, int off, const float *cw, float scale,
                                  float *ffn_out, const float *fi, float *out, int E, int ntok, float *st_tok = nullptr,
                                  size_t sst = 0, YSeg ys = {}) {
    if (ntok < 2 || ntok > FFN_REUSE_MAX || E < 1 || nu < 1 || nu > 8 || off < 0 || !fi ||
        (ys.ys && (!ys.sloc || ys.mmax < ntok || ys.nseg <= 0)))
        throw std::runtime_error("ffn_tail_reuse: unsupported shape");
    const int nb = 1 + (E - 1) / FFN_REUSE_TC;
    return q.submit([&](sycl::handler &h) {
        sycl::local_accessor<float, 1> comb((size_t)ntok * FFN_REUSE_TC, h);
        h.parallel_for(sycl::nd_range<2>(sycl::range<2>((size_t)ntok, (size_t)nb * FFN_REUSE_TC),
                                         sycl::range<2>((size_t)ntok, FFN_REUSE_TC)),
                       [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(SG)]] {
            const int t = (int)it.get_global_id(0), lc = (int)it.get_local_id(1), c = (int)it.get_global_id(1);
            if (c < E)
                comb[t * FFN_REUSE_TC + lc] = ys.ys ? combine_seg(ys, escale, ids, w, nu, E, t, c)
                                                    : combine(y, escale, ids, w, nu, E, t, c);
            sycl::group_barrier(it.get_group());
            if (c >= E) return;
            float win[4];
            for (int i = 0; i < 4; ++i) {
                const int tt = t - 3 + i;
                win[i] = tt >= 0 ? comb[tt * FFN_REUSE_TC + lc] : st_in[((size_t)off + c) * 3 + (3 + tt)];
            }
            const float o = conv_out(win, cw, c, nullptr, scale);
            const size_t i = (size_t)t * E + c;
            ffn_out[i] = o;
            out[i] = fi[i] + o;
            if (t == ntok - 1) conv_save(st_out, off, c, win);
            else if (st_tok) conv_save(st_tok + (size_t)t * sst, off, c, win);
        });
    });
}

// ffn_tail with each thread sliding along tt consecutive tokens of one channel: the window's combines are computed
// once per token (+ 3 before the first) instead of 4 times; the same combine, convolution and stores (the same values)
inline sycl::event ffn_tail_s(sycl::queue &q, const float *y, const float *escale, const int32_t *ids, const float *w, int nu,
                              const float *st_in, float *st_out, int off, const float *cw, float scale, float *ffn_out,
                              const float *fi, float *out, int E, int ntok, int tt, float *st_tok = nullptr, size_t sst = 0) {
    const int nb = (ntok + tt - 1) / tt;
    return q.parallel_for(sycl::range<2>((size_t)nb, (size_t)E), [=](sycl::id<2> id) {
        const int t0 = (int)id[0] * tt, c = (int)id[1], t1 = sycl::min(t0 + tt, ntok);
        float win[4];
        for (int i = 0; i < 3; ++i) {
            int u = t0 - 3 + i;
            win[i + 1] = u >= 0 ? combine(y, escale, ids, w, nu, E, u, c) : st_in[(size_t)(off + c) * 3 + (3 + u)];
        }
        for (int t = t0; t < t1; ++t) {
            win[0] = win[1]; win[1] = win[2]; win[2] = win[3];
            win[3] = combine(y, escale, ids, w, nu, E, t, c);
            float o = conv_out(win, cw, c, nullptr, scale);
            size_t i = (size_t)t * E + c;
            ffn_out[i] = o;
            out[i] = fi[i] + o;
            if (t == ntok - 1) conv_save(st_out, off, c, win);
            else if (st_tok) conv_save(st_tok + (size_t)t * sst, off, c, win);
        }
    });
}
// INK_FT=<tokens per thread> (default 8; 0 = ffn_tail). INK_PROF 3K prompt, card 3: 242.0 -> 172.7 us per launch (16:
// 186.1, 32: 197.6, 64: 169.9); the expert outputs (75 MB per 1,024 tokens) are then read about once
inline int ffn_tail_tt() {
    static const int v = std::getenv("INK_FT") ? std::atoi(std::getenv("INK_FT")) : 8;
    return v;
}

// ops::attn_pv, then the output gate (ops::mul_sigmoid): out = acc * (1 / (1 + exp(-gate)))
inline sycl::event attn_pv_gate(sycl::queue &q, const float *P, int ldp, const sycl::half *V, int pos0, int ntok, int nh,
                                int nkvh, int hd, int win, const float *gate, float *out) {
    return q.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t)ntok * nh * hd), sycl::range<1>((size_t)hd)),
                          [=](sycl::nd_item<1> it) {
        int g = (int)it.get_group(0), t = g / nh, hh = g % nh, d = (int)it.get_local_id(0);
        int kvh = hh / (nh / nkvh), p = pos0 + t, lo = win > 0 ? sycl::max(0, p - win + 1) : 0;
        const float *pr = P + (size_t)g * ldp;
        int kd = nkvh * hd;
        float acc = 0.0f;
        for (int j = lo; j <= p; ++j) acc = mac(acc, pr[j - lo], (float)V[(size_t)j * kd + kvh * hd + d]);
        size_t i = (size_t)t * nh * hd + hh * hd + d;
        out[i] = acc * (1.0f / (1.0f + sycl::exp(-gate[i])));
    });
}

// ---- attention, split for parallelism (same arithmetic as ops::attn_softmax and attn_pv_gate) -----------------
// attn_scores: s_j = (q . k_j) * scale (+ tab[p - j] if p - j < ext) into P[(t*nh + h)*ldp + j - lo], one key per
// thread (the dot product in d order, as ops::attn_softmax), keys of a (t, h) spread over many work-groups.
constexpr int SC_WG = 64;
inline sycl::event attn_scores(sycl::queue &q, const float *Q, const sycl::half *K, const float *tab, int pos0, int ntok, int nh,
                               int nkvh, int hd, int ext, int win, float scale, float *P, int ldp, int km = 0x7fffffff) {
    if (hd != 128) throw std::runtime_error("attn_scores: head size 128 only");
    const int pl = pos0 + ntok - 1, maxk = win > 0 ? sycl::min(win, pl + 1) : pl + 1;
    const int nb = (maxk + SC_WG - 1) / SC_WG;
    return q.parallel_for(sycl::nd_range<2>(sycl::range<2>((size_t)ntok * nh, (size_t)nb * SC_WG), sycl::range<2>(1, SC_WG)),
                          [=](sycl::nd_item<2> it) {
        int g = (int)it.get_group(0), t = g / nh, hh = g % nh;
        int kvh = hh / (nh / nkvh), p = pos0 + t, lo = win > 0 ? sycl::max(0, p - win + 1) : 0;
        int j = lo + (int)it.get_global_id(1);
        if (j > p) return;
        const float *qv = Q + (size_t)g * hd;
        const sycl::half *kr = K + (size_t)(j & km) * nkvh * hd + kvh * hd;
        float s = 0.0f;
        for (int d8 = 0; d8 < 16; ++d8) {
            sycl::vec<sycl::half, 8> kv = *(const sycl::vec<sycl::half, 8> *)(kr + 8 * d8);
            sycl::vec<float, 4> q0 = *(const sycl::vec<float, 4> *)(qv + 8 * d8), q1 = *(const sycl::vec<float, 4> *)(qv + 8 * d8 + 4);
            for (int i = 0; i < 4; ++i) s = mac(s, q0[i], (float)kv[i]);
            for (int i = 0; i < 4; ++i) s = mac(s, q1[i], (float)kv[4 + i]);
        }
        s = s * scale;
        int dist = p - j;
        if (dist < ext) s = s + tab[(size_t)g * ext + dist];
        P[(size_t)g * ldp + j - lo] = s;
    });
}
// work-group order of the writing-step score kernels (INK_ATT_KVF, default on): the KV heads of one block of keys run
// one after another, so a key's row (all KV heads, nkvh * hd halves) is read from memory in one stretch instead of in
// nkvh pieces far apart in time. Only the order of the work-groups changes, not a value
inline bool att_kvh_fast() { static const bool on = !std::getenv("INK_ATT_KVF") || std::atoi(std::getenv("INK_ATT_KVF")); return on; }
// attn_scores with the G query heads of a KV head in one thread: the key's row is read once for all G heads (not G
// times); q comes in 16-lane reads that each product takes with a constant-index select. Each dot product keeps
// attn_scores' order (d ascending from 0.0f, then the scale, then the table entry): the same values
template <int G>
inline sycl::event attn_scores_g(sycl::queue &q, const float *Q, const sycl::half *K, const float *tab, int pos0, int ntok, int nh,
                                 int nkvh, int hd, int ext, int win, float scale, float *P, int ldp, float *wmax = nullptr,
                                 int nsgmax = 0, int km = 0x7fffffff, bool kvf = att_kvh_fast()) {
    constexpr int PW = 16, WG = 64;
    using HV = sycl::vec<sycl::half, 8>;
    if (hd != 128 || nh != nkvh * G) throw std::runtime_error("attn_scores_g: unsupported shape");
    const int pl = pos0 + ntok - 1, maxk = win > 0 ? sycl::min(win, pl + 1) : pl + 1;
    const int nb = (maxk + WG - 1) / WG;
    return q.parallel_for(sycl::nd_range<2>(sycl::range<2>((size_t)ntok * nkvh, (size_t)nb * WG), sycl::range<2>(1, WG)),
                          [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(PW)]] {
        auto sg = it.get_sub_group();
        const int lane = (int)sg.get_local_linear_id();
        const int lin = (int)(it.get_group(0) * nb + it.get_group(1));
        const int t = kvf ? lin / (nkvh * nb) : lin / (nkvh * nb), kvh = kvf ? lin % nkvh : (lin / nb) % nkvh;
        const int kb = kvf ? (lin / nkvh) % nb : lin % nb;
        const int p = pos0 + t, lo = win > 0 ? sycl::max(0, p - win + 1) : 0;
        const int j = lo + kb * WG + (int)it.get_local_id(1);
        if (j - lane > p) return; // the whole sub-group is past the position
        const int jc = sycl::min(j, p);
        const sycl::half *kr = K + (size_t)(jc & km) * nkvh * hd + kvh * hd;
        const float *qb = Q + ((size_t)t * nh + kvh * G) * hd;
        float s[G];
#pragma unroll
        for (int gi = 0; gi < G; ++gi) s[gi] = 0.0f;
#pragma unroll
        for (int d0 = 0; d0 < 128; d0 += PW) {
            const HV k0 = *(const HV *)(kr + d0), k1 = *(const HV *)(kr + d0 + 8);
            float qv[G];
#pragma unroll
            for (int gi = 0; gi < G; ++gi) qv[gi] = qb[(size_t)gi * hd + d0 + lane];
#pragma unroll
            for (int u = 0; u < PW; ++u) {
                const float kf = (float)(u < 8 ? k0[u] : k1[u - 8]);
#pragma unroll
                for (int gi = 0; gi < G; ++gi) s[gi] = mac(s[gi], sycl::select_from_group(sg, qv[gi], u), kf);
            }
        }
        const int dist = p - j;
#pragma unroll
        for (int gi = 0; gi < G; ++gi) {
            const size_t row = (size_t)t * nh + kvh * G + gi;
            float v = s[gi] * scale;
            if (j <= p && dist < ext) v = v + tab[row * ext + dist]; // (a lane past p: no entry, its v is never kept)
            if (j <= p) P[row * ldp + j - lo] = v;
            if (wmax) { // this sub-group's maximum (keys up to p), for attn_softmax_sum
                const float m = sycl::reduce_over_group(sg, j <= p ? v : -INFINITY, sycl::maximum<float>());
                if (lane == 0) wmax[row * nsgmax + (j - lo) / PW] = m;
            }
        }
    });
}
// attn_scores_g for steps of 2..NT tokens of a layer without a window: one thread per key for all tokens of the step
// (the key's row read once, not once per token). Each row's dot products, scale, table entry and sub-group maxima are
// attn_scores_g's (every token's keys start at 0, so the sub-groups cover the same keys)
template <int G, int NT>
inline sycl::event attn_scores_gt(sycl::queue &q, const float *Q, const sycl::half *K, const float *tab, int pos0, int ntok, int nh,
                                  int nkvh, int hd, int ext, float scale, float *P, int ldp, float *wmax, int nsgmax,
                                  int km = 0x7fffffff, bool kvf = att_kvh_fast()) {
    constexpr int PW = 16, WG = 64;
    using HV = sycl::vec<sycl::half, 8>;
    if (hd != 128 || nh != nkvh * G || ntok < 1 || ntok > NT) throw std::runtime_error("attn_scores_gt: unsupported shape");
    const int pl = pos0 + ntok - 1, maxk = pl + 1;
    const int nb = (maxk + WG - 1) / WG;
    return q.parallel_for(sycl::nd_range<2>(sycl::range<2>((size_t)nkvh, (size_t)nb * WG), sycl::range<2>(1, WG)),
                          [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(PW)]] {
        auto sg = it.get_sub_group();
        const int lane = (int)sg.get_local_linear_id();
        const int lin = (int)(it.get_group(0) * nb + it.get_group(1));
        const int kvh = kvf ? lin % nkvh : lin / nb, kb = kvf ? lin / nkvh : lin % nb;
        const int j = kb * WG + (int)it.get_local_id(1);
        if (j - lane > pl) return; // the whole sub-group is past the last position
        const int jc = sycl::min(j, pl);
        const sycl::half *kr = K + (size_t)(jc & km) * nkvh * hd + kvh * hd;
        float s[NT][G];
#pragma unroll
        for (int t = 0; t < NT; ++t)
#pragma unroll
            for (int gi = 0; gi < G; ++gi) s[t][gi] = 0.0f;
#pragma unroll
        for (int d0 = 0; d0 < 128; d0 += PW) {
            const HV k0 = *(const HV *)(kr + d0), k1 = *(const HV *)(kr + d0 + 8);
            float qv[NT][G];
#pragma unroll
            for (int t = 0; t < NT; ++t)
#pragma unroll
                for (int gi = 0; gi < G; ++gi)
                    qv[t][gi] = t < ntok ? Q[((size_t)t * nh + kvh * G + gi) * hd + d0 + lane] : 0.0f;
#pragma unroll
            for (int u = 0; u < PW; ++u) {
                const float kf = (float)(u < 8 ? k0[u] : k1[u - 8]);
#pragma unroll
                for (int t = 0; t < NT; ++t)
#pragma unroll
                    for (int gi = 0; gi < G; ++gi) s[t][gi] = mac(s[t][gi], sycl::select_from_group(sg, qv[t][gi], u), kf);
            }
        }
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (t >= ntok) break;
            const int p = pos0 + t, dist = p - j;
#pragma unroll
            for (int gi = 0; gi < G; ++gi) {
                const size_t row = (size_t)t * nh + kvh * G + gi;
                float v = s[t][gi] * scale;
                if (j <= p && dist < ext) v = v + tab[row * ext + dist]; // (a lane past p: no entry, its v is never kept)
                if (j <= p) P[row * ldp + j] = v;
                const float m = sycl::reduce_over_group(sg, j <= p ? v : -INFINITY, sycl::maximum<float>());
                if (lane == 0 && j - lane <= p) wmax[row * nsgmax + j / PW] = m;
            }
        }
    });
}
// P.V in blocks of PVB key positions (the summation order since 2026-11-23): part[(row * nblk + b) * hd + c] = the sum
// over the keys of block b (positions [PVB*b, PVB*(b+1)) within the row's [lo, p]) of P * V, j ascending from 0.0f;
// a lane = a channel and the G heads of its KV head (the values are read once). b counts from the block of the
// earliest lo of the step. attn_pv_bo_sum then adds the blocks in order from 0.0f and applies the gate
constexpr int PVB = 128;
template <int G>
inline sycl::event attn_pv_bo_part(sycl::queue &q, const float *P, int ldp, const sycl::half *Vt, int vld, int pos0, int ntok, int nh,
                                   int nkvh, int hd, int win, float *part, int nblk, const float *inv = nullptr,
                                   int km = 0x7fffffff) {
    constexpr int PW = 16;
    using HV = sycl::vec<sycl::half, 16>;
    if (nh != nkvh * G || vld % 16) throw std::runtime_error("attn_pv_bo_part: unsupported shape");
    return q.parallel_for(sycl::nd_range<2>(sycl::range<2>((size_t)ntok * nkvh * nblk, (size_t)hd), sycl::range<2>(1, (size_t)hd)),
                          [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(PW)]] {
        auto sg = it.get_sub_group();
        const int lane = (int)sg.get_local_linear_id();
        const int gid = (int)it.get_group(0), b = gid % nblk, tk = gid / nblk, t = tk / nkvh, kvh = tk % nkvh;
        const int c = (int)it.get_local_id(1);
        const int p = pos0 + t, lo = win > 0 ? sycl::max(0, p - win + 1) : 0;
        const int lo0 = win > 0 ? sycl::max(0, pos0 - win + 1) : 0, b0 = lo0 / PVB; // the step's first block
        const int kb = (b0 + b) * PVB, ja = sycl::max(lo, kb), jb = sycl::min(p, kb + PVB - 1);
        float acc[G];
#pragma unroll
        for (int gi = 0; gi < G; ++gi) acc[gi] = 0.0f;
        const sycl::half *row = Vt + (size_t)(kvh * hd + c) * vld;
        const float *pr[G];
        float ps[G]; // unnormalized P (attn_softmax_sum): times the row's 1 / total (x * 1.0f == x)
#pragma unroll
        for (int gi = 0; gi < G; ++gi) {
            pr[gi] = P + ((size_t)t * nh + kvh * G + gi) * ldp - lo;
            ps[gi] = inv ? inv[(size_t)t * nh + kvh * G + gi] : 1.0f;
        }
        if (ja == kb && jb == kb + PVB - 1) { // a whole block: 16 keys per read, P as 16-lane reads
#pragma unroll
            for (int j0 = 0; j0 < PVB; j0 += PW) {
                const HV v = *(const HV *)(row + ((kb + j0) & km));
                float pv[G];
#pragma unroll
                for (int gi = 0; gi < G; ++gi) pv[gi] = pr[gi][kb + j0 + lane] * ps[gi];
#pragma unroll
                for (int u = 0; u < PW; ++u) {
                    const float vf = (float)v[u];
#pragma unroll
                    for (int gi = 0; gi < G; ++gi) acc[gi] = mac(acc[gi], sycl::select_from_group(sg, pv[gi], u), vf);
                }
            }
        } else if (ja <= jb) { // a partial block: whole groups of 16 keys as above, single keys in the two edge groups
            for (int j0 = (ja - kb) & ~(PW - 1); kb + j0 <= jb; j0 += PW) {
                const int g0 = kb + j0;
                if (g0 >= ja && g0 + PW - 1 <= jb) {
                    const HV v = *(const HV *)(row + (g0 & km));
                    float pv[G];
#pragma unroll
                    for (int gi = 0; gi < G; ++gi) pv[gi] = pr[gi][g0 + lane] * ps[gi];
#pragma unroll
                    for (int u = 0; u < PW; ++u) {
                        const float vf = (float)v[u];
#pragma unroll
                        for (int gi = 0; gi < G; ++gi) acc[gi] = mac(acc[gi], sycl::select_from_group(sg, pv[gi], u), vf);
                    }
                } else {
                    for (int j = sycl::max(ja, g0); j <= sycl::min(jb, g0 + PW - 1); ++j) {
                        const float vf = (float)row[j & km];
#pragma unroll
                        for (int gi = 0; gi < G; ++gi) acc[gi] = mac(acc[gi], (pr[gi][j] * ps[gi]), vf);
                    }
                }
            }
        }
#pragma unroll
        for (int gi = 0; gi < G; ++gi) part[(((size_t)t * nh + kvh * G + gi) * nblk + b) * hd + c] = acc[gi];
    });
}
// attn_pv_bo_part for steps of 2..NT tokens: one work-group per (KV head, block) for all tokens of the step (the
// block's values read once, not once per token). Each token keeps its own keys [max(lo, kb), min(p, kb + PVB - 1)]
// ascending from 0.0f and attn_pv_bo_part's products (P times the row's 1 / total, then mac): the same parts
template <int G, int NT>
inline sycl::event attn_pv_bo_part_t(sycl::queue &q, const float *P, int ldp, const sycl::half *Vt, int vld, int pos0, int ntok,
                                     int nh, int nkvh, int hd, int win, float *part, int nblk, const float *inv,
                                     int km = 0x7fffffff) {
    constexpr int PW = 16;
    using HV = sycl::vec<sycl::half, 16>;
    if (nh != nkvh * G || vld % 16 || ntok < 1 || ntok > NT) throw std::runtime_error("attn_pv_bo_part_t: unsupported shape");
    return q.parallel_for(sycl::nd_range<2>(sycl::range<2>((size_t)nkvh * nblk, (size_t)hd), sycl::range<2>(1, (size_t)hd)),
                          [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(PW)]] {
        auto sg = it.get_sub_group();
        const int lane = (int)sg.get_local_linear_id();
        const int gid = (int)it.get_group(0), b = gid % nblk, kvh = gid / nblk;
        const int c = (int)it.get_local_id(1);
        const int lo0 = win > 0 ? sycl::max(0, pos0 - win + 1) : 0, b0 = lo0 / PVB;
        const int kb = (b0 + b) * PVB;
        const sycl::half *row = Vt + (size_t)(kvh * hd + c) * vld;
        int ja[NT], jb[NT];
        bool whole = true;
        int jmin = kb + PVB, jmax = kb - 1;
        float acc[NT][G], ps[NT][G];
        const float *pr[NT][G];
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const int p = pos0 + t, lo = win > 0 ? sycl::max(0, p - win + 1) : 0;
            ja[t] = sycl::max(lo, kb); jb[t] = sycl::min(p, kb + PVB - 1);
            if (t < ntok) {
                whole = whole && ja[t] == kb && jb[t] == kb + PVB - 1;
                jmin = sycl::min(jmin, ja[t]); jmax = sycl::max(jmax, jb[t]);
            } else { ja[t] = 1; jb[t] = 0; }
#pragma unroll
            for (int gi = 0; gi < G; ++gi) {
                acc[t][gi] = 0.0f;
                const int tt = t < ntok ? t : 0;
                pr[t][gi] = P + ((size_t)tt * nh + kvh * G + gi) * ldp - lo;
                ps[t][gi] = inv[(size_t)tt * nh + kvh * G + gi];
            }
        }
        if (whole) {
#pragma unroll
            for (int j0 = 0; j0 < PVB; j0 += PW) {
                const HV v = *(const HV *)(row + ((kb + j0) & km));
                float pv[NT][G];
#pragma unroll
                for (int t = 0; t < NT; ++t)
#pragma unroll
                    for (int gi = 0; gi < G; ++gi) pv[t][gi] = t < ntok ? pr[t][gi][kb + j0 + lane] * ps[t][gi] : 0.0f;
#pragma unroll
                for (int u = 0; u < PW; ++u) {
                    const float vf = (float)v[u];
#pragma unroll
                    for (int t = 0; t < NT; ++t)
#pragma unroll
                        for (int gi = 0; gi < G; ++gi)
                            if (t < ntok) acc[t][gi] = mac(acc[t][gi], sycl::select_from_group(sg, pv[t][gi], u), vf);
                }
            }
        } else {
            for (int j = jmin; j <= jmax; ++j) {
                const float vf = (float)row[j & km];
#pragma unroll
                for (int t = 0; t < NT; ++t)
                    if (j >= ja[t] && j <= jb[t])
#pragma unroll
                        for (int gi = 0; gi < G; ++gi) acc[t][gi] = mac(acc[t][gi], (pr[t][gi][j] * ps[t][gi]), vf);
            }
        }
#pragma unroll
        for (int t = 0; t < NT; ++t)
            if (t < ntok)
#pragma unroll
                for (int gi = 0; gi < G; ++gi) part[(((size_t)t * nh + kvh * G + gi) * nblk + b) * hd + c] = acc[t][gi];
    });
}
template <int UB>
inline sycl::event attn_pv_bo_sum_u(sycl::queue &q, const float *part, int nblk, int pos0, int ntok, int nh, int hd, int win,
                                    const float *gate, float *out) {
    return q.parallel_for(sycl::range<1>((size_t)ntok * nh * hd), [=](sycl::id<1> i) {
        const int c = (int)(i[0] % hd), row = (int)(i[0] / hd), t = row / nh;
        const int p = pos0 + t, lo = win > 0 ? sycl::max(0, p - win + 1) : 0;
        const int lo0 = win > 0 ? sycl::max(0, pos0 - win + 1) : 0, b0 = lo0 / PVB;
        float acc = 0.0f;
        const float *pp = part + (size_t)row * nblk * hd + c;
        int b = lo / PVB - b0;
        const int bh = p / PVB - b0;
        // loads UB at a time, then 8, then one by one, added in order
        for (; b + UB - 1 <= bh; b += UB) {
            float v[UB];
#pragma unroll
            for (int u = 0; u < UB; ++u) v[u] = pp[(size_t)(b + u) * hd];
#pragma unroll
            for (int u = 0; u < UB; ++u) acc += v[u];
        }
        if constexpr (UB > 8)
            for (; b + 7 <= bh; b += 8) {
                float v[8];
#pragma unroll
                for (int u = 0; u < 8; ++u) v[u] = pp[(size_t)(b + u) * hd];
#pragma unroll
                for (int u = 0; u < 8; ++u) acc += v[u];
            }
        for (; b <= bh; ++b) acc += pp[(size_t)b * hd];
        out[i] = acc * (1.0f / (1.0f + sycl::exp(-gate[i])));
    });
}
// blocks added UB at a time: 64 past 128 blocks (16K keys), else 8 (2026-11-23, bench_attn BENCH_SM, card 3: 400K
// keys 246 -> 132 us, 200K 137 -> 67; 32 or 128 at a time much less)
inline sycl::event attn_pv_bo_sum(sycl::queue &q, const float *part, int nblk, int pos0, int ntok, int nh, int hd, int win,
                                  const float *gate, float *out) {
    if (nblk > 128) return attn_pv_bo_sum_u<64>(q, part, nblk, pos0, ntok, nh, hd, win, gate, out);
    return attn_pv_bo_sum_u<8>(q, part, nblk, pos0, ntok, nh, hd, win, gate, out);
}
// The writing-step attention of a windowed layer (window <= 1,024 keys) in one launch instead of four: one work-group
// of 1,024 threads per (token, KV head) keeps its G rows' scores in local memory. Every value is the four kernels':
// attn_scores_g's dot products (d ascending from 0.0f with the same 16-lane q reads, then the scale, then the table
// entry), attn_softmax_sum's maximum (with the sink), exponentials, 128-thread lane-strided sums, sub-group xor sums
// and the 8 sub-group partials added in order plus exp(sink - max), attn_pv_bo_part's block parts (P times 1 / total,
// keys ascending from 0.0f in each block of PVB positions) and attn_pv_bo_sum's sum of the blocks in order from 0.0f
// times the gate. Rows of a work-group run as the softmax's 128-thread groups (local ids 128 g + a, lane a % 16).
inline bool att_win_fused_on() { static const bool on = !std::getenv("INK_ATT_WINF") || std::atoi(std::getenv("INK_ATT_WINF")); return on; }
// GH heads of a KV head's G per work-group (G / GH work-groups per KV head; the heads' values do not depend on each other);
// CS work-groups per (token, heads) split the channels of P.V (each computes the scores and the softmax itself), so a
// token's value reads spread over CS times as many cores. P.V jobs: (block, channel); a window that does not start at a
// block boundary touches 9 blocks whose two partial ends hold one block's keys together, so one thread takes both.
// skip (INK_WIN_SKIP_SG, default on): a sub-group whose 16 score threads all lie past the row's last key (16 sgi >= nk, the
// same for every lane) leaves out the score products; the mask gives each of its lanes -INFINITY whatever the products
// held, so S, the sub-group maxima and everything after are the same words. The table is read only for keys in the row
// (a thread past p has p - j < 0 and forms no address; the table needs no entry past distance nk - 1).
template <int G, int GH = 3, int CS = 1>
inline sycl::event attn_win_fused(sycl::queue &q, const float *Q, const sycl::half *K, const float *tab, const sycl::half *Vt,
                                  int vld, const float *sink, const float *gate, int pos0, int ntok, int nh, int nkvh, int hd,
                                  int ext, int win, float scale, int km, float *out, int dbg = 0, const SeqRow *mr = nullptr,
                                  bool skip = true, PeOut pe = {}) {
    // mr: rows of different sequences (row t at mr[t].pos with mr[t].Kc / Vc; K, Vt and pos0 unused), each row's values
    // those of a one-token launch of its sequence
    // pe (INK_WO_MR_PE, one sequence only): each stored value's PE parts too (bfsplit.hpp pe_store; its input k = the
    // value's place in its row, head x hd + channel)
    constexpr int WG = 1024, AW = ops::ATT_WG, HD = 128, NB = WG / PVB + 1, NS = WG / SG;
    constexpr int NHS = G / GH, CH = HD / CS;
    static_assert(G % GH == 0 && AW % SG == 0 && GH * AW <= WG && GH * HD <= WG && CH % SG == 0 && 8 * CH <= WG,
                  "attn_win_fused: work-group shape");
    using HV16 = sycl::vec<sycl::half, 16>;
    if (hd != HD || nh != nkvh * G || win <= 0 || win > WG || vld % 16) throw std::runtime_error("attn_win_fused: unsupported shape");
    if (pe.pe && (mr || (dbg & 3) || pe.t0 != 0 || pe.m != ntok || !pe_shape_ok(pe, ntok, nh * HD)))
        throw std::runtime_error("attn_win_fused: PE parts shape");
    return q.submit([&](sycl::handler &h) {
        sycl::local_accessor<float, 1> qs(GH * HD, h), S(GH * WG, h), part(GH * NB * HD, h), red(GH * NS, h), st(2 * GH, h);
        h.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t)ntok * nkvh * NHS * CS * WG), sycl::range<1>(WG)),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            auto sg = it.get_sub_group();
            const int gq = (int)it.get_group(0), cs = gq % CS, grp = gq / CS;
            const int t = grp / (nkvh * NHS), kvh = (grp / NHS) % nkvh, hs = grp % NHS;
            const int l = (int)it.get_local_id(0);
            const int lane = (int)sg.get_local_linear_id(), sgi = (int)sg.get_group_linear_id();
            const int p = mr ? mr[t].pos : pos0 + t, lo = sycl::max(0, p - win + 1), nk = p - lo + 1;
            const sycl::half *Kb = mr ? mr[t].Kc : K, *Vb = mr ? mr[t].Vc : Vt;
            const size_t row0 = (size_t)t * nh + kvh * G + hs * GH;
            if (l < GH * HD) qs[l] = Q[row0 * HD + l];
            sycl::group_barrier(it.get_group());
            if (!(dbg & 2)) { // scores: thread l = key lo + l (attn_scores_g)
                const int j = lo + l;
                const bool in = l < nk;
                float sc[GH];
#pragma unroll
                for (int g = 0; g < GH; ++g) sc[g] = 0.0f;
                if (!skip || sycl::any_of_group(sg, in)) { // (skip: a sub-group with no key of the row leaves the products out)
                    const sycl::half *kr = Kb + (size_t)((in ? j : p) & km) * nkvh * HD + kvh * HD;
#pragma unroll
                    for (int d0 = 0; d0 < HD; d0 += SG) {
                        const HV16 kk = *(const HV16 *)(kr + d0); // 32-byte reads: half the cache-line visits of two 16-byte ones
                        float qv[GH];
#pragma unroll
                        for (int g = 0; g < GH; ++g) qv[g] = qs[g * HD + d0 + lane];
#pragma unroll
                        for (int u = 0; u < SG; ++u) {
                            const float kf = (float)kk[u];
#pragma unroll
                            for (int g = 0; g < GH; ++g) sc[g] = mac(sc[g], sycl::select_from_group(sg, qv[g], u), kf);
                        }
                    }
                }
                const int dist = p - j;
#pragma unroll
                for (int g = 0; g < GH; ++g) {
                    float v = sc[g] * scale;
                    if (in && dist < ext) v = v + tab[(row0 + g) * ext + dist]; // (in: 0 <= dist <= nk - 1)
                    v = in ? v : -INFINITY;
                    S[g * WG + l] = v;
                    const float m = sycl::reduce_over_group(sg, v, sycl::maximum<float>());
                    if (lane == 0) red[g * NS + sgi] = m;
                }
            }
            sycl::group_barrier(it.get_group());
            if (l < GH) { // a maximum does not depend on the order
                float mx = -INFINITY;
                for (int i = 0; i < NS; ++i) mx = sycl::fmax(mx, red[l * NS + i]);
                st[l] = sycl::fmax(mx, sink[row0 + l]);
            }
            sycl::group_barrier(it.get_group());
            if (l < GH * AW) { // attn_softmax_sum: row l / AW, thread l % AW
                const int g = l / AW, a = l % AW;
                const float mx = st[g];
                float acc = 0.0f;
                for (int i = a; i < nk; i += AW) {
                    const float e = sycl::exp(S[g * WG + i] - mx);
                    S[g * WG + i] = e;
                    acc += e;
                }
                acc = sg_sum(sg, acc);
                if (lane == 0) red[g * NS + a / SG] = acc;
            }
            sycl::group_barrier(it.get_group());
            if (l < GH) {
                float tt = 0.0f;
                for (int i = 0; i < AW / SG; ++i) tt += red[l * NS + i];
                st[GH + l] = 1.0f / (tt + sycl::exp(sink[row0 + l] - st[l]));
            }
            sycl::group_barrier(it.get_group());
            // attn_pv_bo_part: (block, channel) w; block bi = keys [kb, kb + PVB) within [lo, p], kb = (lo / PVB + bi) * PVB
            const int nb = p / PVB - lo / PVB + 1;
            float iv[GH];
#pragma unroll
            for (int g = 0; g < GH; ++g) iv[g] = st[GH + g];
            auto block = [&](int bi, int c) { // block bi's part of channel c, keys ascending from 0.0f
                const int kb = (lo / PVB + bi) * PVB, ja = sycl::max(lo, kb), jb = sycl::min(p, kb + PVB - 1);
                const sycl::half *vr = Vb + (size_t)(kvh * HD + c) * vld;
                float acc[GH];
#pragma unroll
                for (int g = 0; g < GH; ++g) acc[g] = 0.0f;
                if (ja == kb && jb == kb + PVB - 1) {
#pragma unroll
                    for (int j0 = 0; j0 < PVB; j0 += SG) {
                        const HV16 vv = *(const HV16 *)(vr + ((kb + j0) & km));
                        float pv[GH];
#pragma unroll
                        for (int g = 0; g < GH; ++g) pv[g] = S[g * WG + kb + j0 + lane - lo] * iv[g];
#pragma unroll
                        for (int u = 0; u < SG; ++u) {
                            const float vf = (float)vv[u];
#pragma unroll
                            for (int g = 0; g < GH; ++g) acc[g] = mac(acc[g], sycl::select_from_group(sg, pv[g], u), vf);
                        }
                    }
                } else if (ja <= jb) { // whole groups of 16 keys, single keys in the two edge groups (the same order)
                    for (int j0 = (ja - kb) & ~(SG - 1); kb + j0 <= jb; j0 += SG) {
                        const int g0 = kb + j0;
                        if (g0 >= ja && g0 + SG - 1 <= jb) {
                            const HV16 vv = *(const HV16 *)(vr + (g0 & km));
                            float pv[GH];
#pragma unroll
                            for (int g = 0; g < GH; ++g) pv[g] = S[g * WG + g0 + lane - lo] * iv[g];
#pragma unroll
                            for (int u = 0; u < SG; ++u) {
                                const float vf = (float)vv[u];
#pragma unroll
                                for (int g = 0; g < GH; ++g) acc[g] = mac(acc[g], sycl::select_from_group(sg, pv[g], u), vf);
                            }
                        } else {
                            for (int j = sycl::max(ja, g0); j <= sycl::min(jb, g0 + SG - 1); ++j) {
                                const float vf = (float)vr[j & km];
#pragma unroll
                                for (int g = 0; g < GH; ++g) acc[g] = mac(acc[g], (S[g * WG + j - lo] * iv[g]), vf);
                            }
                        }
                    }
                }
#pragma unroll
                for (int g = 0; g < GH; ++g) part[(g * NB + bi) * HD + c] = acc[g];
            };
            if (!(dbg & 1) && l < sycl::min(nb, NB - 1) * CH) { // whole sub-groups: CH is a multiple of SG
                const int bi = l / CH, c = cs * CH + l % CH;
                block(bi, c);
                if (nb == NB && bi == 0) block(NB - 1, c);
            }
            sycl::group_barrier(it.get_group());
            if (l < GH * CH) { // attn_pv_bo_sum
                const int g = l / CH, c = cs * CH + l % CH;
                float acc = 0.0f;
                for (int bi = 0; bi < nb; ++bi) acc += part[(g * NB + bi) * HD + c];
                const size_t i = (row0 + g) * HD + c;
                const float v = acc * (1.0f / (1.0f + sycl::exp(-gate[i])));
                out[i] = v;
                if (pe.pe) pe_store(pe, t, (int)(i - (size_t)t * nh * HD), v); // (the stored word's parts)
            }
        });
    });
}
// attn_softmax_norm for steps whose scores came from attn_scores_g with wmax: the maximum from the sub-group maxima
// (the same value: a maximum does not depend on the grouping), the same lane-strided sums of exponentials (loads
// issued 8 at a time) and work-group sum; P keeps the exponentials and inv[row] = 1 / total (attn_pv_ti multiplies)
// Rows of one work-group of AW threads: the loops issue their reads UN (the maxima MU) at a time, then 8, then one by
// one; the sums keep their order (j ascending per thread). Rows past 16K keys take 64 / 16 at a time (2026-11-23,
// bench_attn BENCH_SM, card 3: 400K keys 268 -> 159 us, 200K 98 -> 64; 32 or 128 at a time are no better than 8).
// mout: write each row's maximum there and leave P's scores in place (no exponentials written; P.V computes them
// with the same expression, attn_pv_tile EX); the total and inv are the same
template <int UN, int MU, bool NW = false>
inline sycl::event attn_softmax_sum_u(sycl::queue &q, const float *sink, const float *wmax, int nsgmax, int pos0, int ntok, int nh,
                                      int win, float *P, int ldp, float *inv, float *mout = nullptr) {
    constexpr int AW = ops::ATT_WG;
    return q.submit([&](sycl::handler &h) {
        sycl::local_accessor<float, 1> slm(AW / SG, h);
        h.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t)ntok * nh * AW), sycl::range<1>(AW)),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            int g = (int)it.get_group(0), t = g / nh, hh = g % nh, l = (int)it.get_local_id(0);
            int p = pos0 + t, lo = win > 0 ? sycl::max(0, p - win + 1) : 0;
            const int nsg = (p - lo + 1 + SG - 1) / SG;
            float *pr = P + (size_t)g * ldp;
            const float *wm = wmax + (size_t)g * nsgmax;
            float mx = -INFINITY;
            for (int i0 = l; i0 < nsg; i0 += MU * AW) { // a maximum does not depend on the order
                float v[MU];
#pragma unroll
                for (int u = 0; u < MU; ++u) v[u] = wm[sycl::min(i0 + u * AW, nsg - 1)];
#pragma unroll
                for (int u = 0; u < MU; ++u) if (i0 + u * AW < nsg) mx = sycl::fmax(mx, v[u]);
            }
            mx = sycl::reduce_over_group(it.get_group(), mx, sycl::maximum<float>());
            float sk = sink[(size_t)t * nh + hh];
            mx = sycl::fmax(mx, sk);
            float acc = 0.0f;
            int j = lo + l;
            for (; j + (UN - 1) * AW <= p; j += UN * AW) {
                float v[UN];
#pragma unroll
                for (int u = 0; u < UN; ++u) v[u] = pr[j - lo + u * AW];
#pragma unroll
                for (int u = 0; u < UN; ++u) {
                    float e = sycl::exp(v[u] - mx);
                    if constexpr (!NW) pr[j - lo + u * AW] = e;
                    acc += e;
                }
            }
            if constexpr (UN > 8) // then 8 at a time
                for (; j + 7 * AW <= p; j += 8 * AW) {
                    float v[8];
#pragma unroll
                    for (int u = 0; u < 8; ++u) v[u] = pr[j - lo + u * AW];
#pragma unroll
                    for (int u = 0; u < 8; ++u) {
                        float e = sycl::exp(v[u] - mx);
                        if constexpr (!NW) pr[j - lo + u * AW] = e;
                        acc += e;
                    }
                }
            for (; j <= p; j += AW) {
                float e = sycl::exp(pr[j - lo] - mx);
                if constexpr (!NW) pr[j - lo] = e;
                acc += e;
            }
            float tot = wg_sum<AW>(it, acc, &slm[0]) + sycl::exp(sk - mx);
            if (l == 0) {
                inv[g] = 1.0f / tot;
                if constexpr (NW) mout[g] = mx;
            }
        });
    });
}
inline sycl::event attn_softmax_sum(sycl::queue &q, const float *sink, const float *wmax, int nsgmax, int pos0, int ntok, int nh,
                                    int win, float *P, int ldp, float *inv, float *mout = nullptr) {
    const int pl = pos0 + ntok - 1, maxk = win > 0 ? std::min(win, pl + 1) : pl + 1;
    if (mout) {
        if (maxk > 16384) return attn_softmax_sum_u<64, 16, true>(q, sink, wmax, nsgmax, pos0, ntok, nh, win, P, ldp, inv, mout);
        return attn_softmax_sum_u<8, 1, true>(q, sink, wmax, nsgmax, pos0, ntok, nh, win, P, ldp, inv, mout);
    }
    if (maxk > 16384) return attn_softmax_sum_u<64, 16>(q, sink, wmax, nsgmax, pos0, ntok, nh, win, P, ldp, inv);
    return attn_softmax_sum_u<8, 1>(q, sink, wmax, nsgmax, pos0, ntok, nh, win, P, ldp, inv);
}
// ops::attn_softmax after the scores: the same maximum, the same lane-strided sums of exponentials and work-group sum
inline sycl::event attn_softmax_norm(sycl::queue &q, const float *sink, int pos0, int ntok, int nh, int win, float *P, int ldp) {
    constexpr int AW = ops::ATT_WG;
    return q.submit([&](sycl::handler &h) {
        sycl::local_accessor<float, 1> slm(AW / SG, h);
        h.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t)ntok * nh * AW), sycl::range<1>(AW)),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            int g = (int)it.get_group(0), t = g / nh, hh = g % nh, l = (int)it.get_local_id(0);
            int p = pos0 + t, lo = win > 0 ? sycl::max(0, p - win + 1) : 0;
            float *pr = P + (size_t)g * ldp;
            float mx = -INFINITY;
            for (int j = lo + l; j <= p; j += AW) mx = sycl::fmax(mx, pr[j - lo]);
            mx = sycl::reduce_over_group(it.get_group(), mx, sycl::maximum<float>());
            float sk = sink[(size_t)t * nh + hh];
            mx = sycl::fmax(mx, sk);
            float acc = 0.0f;
            for (int j = lo + l; j <= p; j += AW) {
                float e = sycl::exp(pr[j - lo] - mx);
                pr[j - lo] = e;
                acc += e;
            }
            float tot = wg_sum<AW>(it, acc, &slm[0]) + sycl::exp(sk - mx);
            float inv = 1.0f / tot;
            for (int j = lo + l; j <= p; j += AW) pr[j - lo] = pr[j - lo] * inv;
        });
    });
}
// attn_pv_gate with 16 channels per work-group (more groups in flight) and the loads of 16 keys issued before their
// products are added (still one by one, j ascending)
// attn_pv_gate2 with U keys per batch (more loads in flight: the kernel waits once per batch) and P read once per
// 16 keys per sub-group (lane l loads key 16b + l; the products take it with select_from_group); each channel still
// adds j ascending from 0, so the result equals attn_pv_gate2's
template <int U>
inline sycl::event attn_pv_gate_u(sycl::queue &q, const float *P, int ldp, const sycl::half *V, int pos0, int ntok, int nh,
                                  int nkvh, int hd, int win, const float *gate, float *out) {
    constexpr int PW = 16;
    static_assert(U % PW == 0);
    const int nd = hd / PW;
    return q.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t)ntok * nh * hd), sycl::range<1>(PW)),
                          [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(PW)]] {
        auto sg = it.get_sub_group();
        const int lane = (int)it.get_local_id(0);
        int g = (int)it.get_group(0), gh = g / nd, t = gh / nh, hh = gh % nh;
        int d = (g % nd) * PW + lane;
        int kvh = hh / (nh / nkvh), p = pos0 + t, lo = win > 0 ? sycl::max(0, p - win + 1) : 0;
        const float *pr = P + (size_t)gh * ldp;
        const int kd = nkvh * hd;
        const sycl::half *vc = V + kvh * hd + d;
        float acc = 0.0f;
        int j = lo;
        for (; j + U - 1 <= p; j += U) {
            float pl[U / PW];
            sycl::half vv[U];
#pragma unroll
            for (int b = 0; b < U / PW; ++b) pl[b] = pr[j - lo + PW * b + lane];
#pragma unroll
            for (int u = 0; u < U; ++u) vv[u] = vc[(size_t)(j + u) * kd];
#pragma unroll
            for (int u = 0; u < U; ++u) acc = mac(acc, sycl::select_from_group(sg, pl[u / PW], u % PW), (float)vv[u]);
        }
        for (; j <= p; ++j) acc = mac(acc, pr[j - lo], (float)vc[(size_t)j * kd]);
        size_t i = (size_t)t * nh * hd + hh * hd + d;
        out[i] = acc * (1.0f / (1.0f + sycl::exp(-gate[i])));
    });
}
// attn_pv_gate2 on the transposed value cache Vt[(kvh*hd + c) * vld + j] (a channel's values over the keys are
// contiguous): lane = channel, 8 keys per 16-byte load, U keys per batch, P as attn_pv_gate_u. Each channel adds j
// ascending from 0 (the keys before the first multiple of 8 one at a time): the result equals attn_pv_gate2's.
// inv: P not yet normalized (attn_softmax_sum), each value is multiplied by its row's 1 / total first
template <int U>
inline sycl::event attn_pv_ti(sycl::queue &q, const float *P, int ldp, const sycl::half *Vt, int vld, int pos0, int ntok, int nh,
                              int nkvh, int hd, int win, const float *gate, float *out, const float *inv) {
    constexpr int PW = 16;
    static_assert(U % PW == 0);
    using HV = sycl::vec<sycl::half, 8>;
    const int nd = hd / PW;
    if (vld % 8) throw std::runtime_error("attn_pv_t: stride not a multiple of 8");
    return q.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t)ntok * nh * hd), sycl::range<1>(PW)),
                          [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(PW)]] {
        auto sg = it.get_sub_group();
        const int lane = (int)it.get_local_id(0);
        int g = (int)it.get_group(0), gh = g / nd, t = gh / nh, hh = gh % nh;
        const int d = (g % nd) * PW + lane;
        int kvh = hh / (nh / nkvh), p = pos0 + t, lo = win > 0 ? sycl::max(0, p - win + 1) : 0;
        const float *pr = P + (size_t)gh * ldp;
        const float ps = inv ? inv[gh] : 1.0f; // unnormalized P: times the row's 1 / total (x * 1.0f == x)
        const sycl::half *row = Vt + (size_t)(kvh * hd + d) * vld;
        float acc = 0.0f;
        int j = lo;
        for (; j <= p && (j & 7); ++j) acc = mac(acc, (pr[j - lo] * ps), (float)row[j]);
        for (; j + U - 1 <= p; j += U) {
            float pl[U / PW];
            HV vv[U / 8];
#pragma unroll
            for (int b = 0; b < U / PW; ++b) pl[b] = pr[j - lo + PW * b + lane] * ps;
#pragma unroll
            for (int b = 0; b < U / 8; ++b) vv[b] = *(const HV *)(row + j + 8 * b);
#pragma unroll
            for (int u = 0; u < U; ++u) acc = mac(acc, sycl::select_from_group(sg, pl[u / PW], u % PW), (float)vv[u / 8][u % 8]);
        }
        for (; j <= p; ++j) acc = mac(acc, (pr[j - lo] * ps), (float)row[j]);
        size_t i = (size_t)t * nh * hd + hh * hd + d;
        out[i] = acc * (1.0f / (1.0f + sycl::exp(-gate[i])));
    });
}
template <int U>
inline sycl::event attn_pv_t(sycl::queue &q, const float *P, int ldp, const sycl::half *Vt, int vld, int pos0, int ntok, int nh,
                             int nkvh, int hd, int win, const float *gate, float *out) {
    return attn_pv_ti<U>(q, P, ldp, Vt, vld, pos0, ntok, nh, nkvh, hd, win, gate, out, nullptr);
}
// attn_pv_t with the loads of the next batch of U keys issued before the products of the current one (two register
// buffers, A and B, taken in turn), so a sub-group always has a batch of reads in flight. Same additions in the same
// order (j ascending from 0): the result equals attn_pv_t's
template <int U>
inline sycl::event attn_pv_tp(sycl::queue &q, const float *P, int ldp, const sycl::half *Vt, int vld, int pos0, int ntok, int nh,
                              int nkvh, int hd, int win, const float *gate, float *out) {
    constexpr int PW = 16;
    static_assert(U % PW == 0);
    using HV = sycl::vec<sycl::half, 8>;
    const int nd = hd / PW;
    if (vld % 8) throw std::runtime_error("attn_pv_tp: stride not a multiple of 8");
    return q.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t)ntok * nh * hd), sycl::range<1>(PW)),
                          [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(PW)]] {
        auto sg = it.get_sub_group();
        const int lane = (int)it.get_local_id(0);
        int g = (int)it.get_group(0), gh = g / nd, t = gh / nh, hh = gh % nh;
        const int d = (g % nd) * PW + lane;
        int kvh = hh / (nh / nkvh), p = pos0 + t, lo = win > 0 ? sycl::max(0, p - win + 1) : 0;
        const float *pr = P + (size_t)gh * ldp;
        const sycl::half *row = Vt + (size_t)(kvh * hd + d) * vld;
        float acc = 0.0f;
        int j = lo;
        for (; j <= p && (j & 7); ++j) acc = mac(acc, pr[j - lo], (float)row[j]);
        const int nb = (p + 1 - j) / U;
        float pa[U / PW], pb[U / PW];
        HV va[U / 8], vb[U / 8];
        auto load = [&](float *pl, HV *vv, int j0) {
#pragma unroll
            for (int b = 0; b < U / PW; ++b) pl[b] = pr[j0 - lo + PW * b + lane];
#pragma unroll
            for (int b = 0; b < U / 8; ++b) vv[b] = *(const HV *)(row + j0 + 8 * b);
        };
        auto add = [&](const float *pl, const HV *vv) {
#pragma unroll
            for (int u = 0; u < U; ++u) acc = mac(acc, sycl::select_from_group(sg, pl[u / PW], u % PW), (float)vv[u / 8][u % 8]);
        };
        if (nb > 0) {
            load(pa, va, j);
            int b = 0;
            for (; b + 2 <= nb; b += 2) {
                load(pb, vb, j + U);
                add(pa, va);
                if (b + 2 < nb) load(pa, va, j + 2 * U);
                add(pb, vb);
                j += 2 * U;
            }
            if (b < nb) { add(pa, va); j += U; }
        }
        for (; j <= p; ++j) acc = mac(acc, pr[j - lo], (float)row[j]);
        size_t i = (size_t)t * nh * hd + hh * hd + d;
        out[i] = acc * (1.0f / (1.0f + sycl::exp(-gate[i])));
    });
}
// attn_pv_tp with bigger reads: a lane's values come 16 keys (32 bytes) per load and the P of 64 keys as one
// sub-group block read (lane l: keys l, l + 16, l + 32, l + 48), so the 16 reads a thread can keep in flight carry
// more bytes. Batches of 64 keys, two buffers. Same additions in the same order: equals attn_pv_t
inline sycl::event attn_pv_t2(sycl::queue &q, const float *P, int ldp, const sycl::half *Vt, int vld, int pos0, int ntok, int nh,
                              int nkvh, int hd, int win, const float *gate, float *out) {
    constexpr int PW = 16, U = 64;
    using HV = sycl::vec<sycl::half, 16>;
    const int nd = hd / PW;
    if (vld % 16) throw std::runtime_error("attn_pv_t2: stride not a multiple of 16");
    return q.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t)ntok * nh * hd), sycl::range<1>(PW)),
                          [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(PW)]] {
        auto sg = it.get_sub_group();
        const int lane = (int)it.get_local_id(0);
        int g = (int)it.get_group(0), gh = g / nd, t = gh / nh, hh = gh % nh;
        const int d = (g % nd) * PW + lane;
        int kvh = hh / (nh / nkvh), p = pos0 + t, lo = win > 0 ? sycl::max(0, p - win + 1) : 0;
        const float *pr = P + (size_t)gh * ldp;
        const sycl::half *row = Vt + (size_t)(kvh * hd + d) * vld;
        float acc = 0.0f;
        int j = lo;
        for (; j <= p && (j & 15); ++j) acc = mac(acc, pr[j - lo], (float)row[j]);
        const int nb = (p + 1 - j) / U;
        sycl::vec<float, 4> pa, pb;
        HV va[U / 16], vb[U / 16];
        auto load = [&](sycl::vec<float, 4> &pl, HV *vv, int j0) {
            auto mp = sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::yes>(
                const_cast<float *>(pr + (j0 - lo)));
            pl = sg.load<4>(mp);
#pragma unroll
            for (int b = 0; b < U / 16; ++b) vv[b] = *(const HV *)(row + j0 + 16 * b);
        };
        auto add = [&](const sycl::vec<float, 4> &pl, const HV *vv) {
#pragma unroll
            for (int u = 0; u < U; ++u) acc = mac(acc, sycl::select_from_group(sg, pl[u / PW], u % PW), (float)vv[u / 16][u % 16]);
        };
        if (nb > 0) {
            load(pa, va, j);
            int b = 0;
            for (; b + 2 <= nb; b += 2) {
                load(pb, vb, j + U);
                add(pa, va);
                if (b + 2 < nb) load(pa, va, j + 2 * U);
                add(pb, vb);
                j += 2 * U;
            }
            if (b < nb) { add(pa, va); j += U; }
        }
        for (; j <= p; ++j) acc = mac(acc, pr[j - lo], (float)row[j]);
        size_t i = (size_t)t * nh * hd + hh * hd + d;
        out[i] = acc * (1.0f / (1.0f + sycl::exp(-gate[i])));
    });
}
// attn_pv_gate2 with sub-group block reads of V (one message per key: the 16 lanes' channels are 16 consecutive halves
// at one sub-group-uniform address, so no per-lane address arithmetic) and U keys per batch; P as attn_pv_gate_u.
// Each channel adds j ascending from 0: the result equals attn_pv_gate2's
template <int U>
inline sycl::event attn_pv_blk(sycl::queue &q, const float *P, int ldp, const sycl::half *V, int pos0, int ntok, int nh,
                               int nkvh, int hd, int win, const float *gate, float *out) {
    constexpr int PW = 16;
    static_assert(U % PW == 0);
    const int nd = hd / PW;
    return q.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t)ntok * nh * hd), sycl::range<1>(PW)),
                          [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(PW)]] {
        auto sg = it.get_sub_group();
        const int lane = (int)it.get_local_id(0);
        int g = (int)it.get_group(0), gh = g / nd, t = gh / nh, hh = gh % nh;
        const int d0 = (g % nd) * PW;
        int kvh = hh / (nh / nkvh), p = pos0 + t, lo = win > 0 ? sycl::max(0, p - win + 1) : 0;
        const float *pr = P + (size_t)gh * ldp;
        const int kd = nkvh * hd;
        const uint16_t *vb = (const uint16_t *)(V + kvh * hd + d0); // sub-group uniform
        auto vrow = [&](int j) {
            uint16_t u = sg.load(sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::yes>(
                const_cast<uint16_t *>(vb + (size_t)j * kd)));
            return (float)sycl::bit_cast<sycl::half>(u);
        };
        float acc = 0.0f;
        int j = lo;
        for (; j + U - 1 <= p; j += U) {
            float pl[U / PW], vv[U];
#pragma unroll
            for (int b = 0; b < U / PW; ++b) pl[b] = pr[j - lo + PW * b + lane];
#pragma unroll
            for (int u = 0; u < U; ++u) vv[u] = vrow(j + u);
#pragma unroll
            for (int u = 0; u < U; ++u) acc = mac(acc, sycl::select_from_group(sg, pl[u / PW], u % PW), vv[u]);
        }
        for (; j <= p; ++j) acc = mac(acc, pr[j - lo], vrow(j));
        size_t i = (size_t)t * nh * hd + hh * hd + d0 + lane;
        out[i] = acc * (1.0f / (1.0f + sycl::exp(-gate[i])));
    });
}
// attn_pv_gate2 with C consecutive channels per lane (one C-half vector load per key and lane; a sub-group covers
// 16C channels of one head) and U keys per batch, P as attn_pv_gate_u; each channel adds j ascending from 0
template <int C, int U>
inline sycl::event attn_pv_wide(sycl::queue &q, const float *P, int ldp, const sycl::half *V, int pos0, int ntok, int nh,
                                int nkvh, int hd, int win, const float *gate, float *out) {
    constexpr int PW = 16;
    static_assert(U % PW == 0);
    using HV = sycl::vec<sycl::half, C>;
    const int nd = hd / (PW * C);
    if (hd % (PW * C)) throw std::runtime_error("attn_pv_wide: head size");
    return q.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t)ntok * nh * nd * PW), sycl::range<1>(PW)),
                          [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(PW)]] {
        auto sg = it.get_sub_group();
        const int lane = (int)it.get_local_id(0);
        int g = (int)it.get_group(0), gh = g / nd, t = gh / nh, hh = gh % nh;
        int d = (g % nd) * PW * C + lane * C;
        int kvh = hh / (nh / nkvh), p = pos0 + t, lo = win > 0 ? sycl::max(0, p - win + 1) : 0;
        const float *pr = P + (size_t)gh * ldp;
        const int kd = nkvh * hd;
        const sycl::half *vc = V + kvh * hd + d;
        float acc[C];
        for (int c = 0; c < C; ++c) acc[c] = 0.0f;
        int j = lo;
        for (; j + U - 1 <= p; j += U) {
            float pl[U / PW];
            HV vv[U];
#pragma unroll
            for (int b = 0; b < U / PW; ++b) pl[b] = pr[j - lo + PW * b + lane];
#pragma unroll
            for (int u = 0; u < U; ++u) vv[u] = *(const HV *)(vc + (size_t)(j + u) * kd);
#pragma unroll
            for (int u = 0; u < U; ++u) {
                const float pu = sycl::select_from_group(sg, pl[u / PW], u % PW);
#pragma unroll
                for (int c = 0; c < C; ++c) acc[c] = mac(acc[c], pu, (float)vv[u][c]);
            }
        }
        for (; j <= p; ++j) {
            const float pu = pr[j - lo];
            HV v = *(const HV *)(vc + (size_t)j * kd);
            for (int c = 0; c < C; ++c) acc[c] = mac(acc[c], pu, (float)v[c]);
        }
        for (int c = 0; c < C; ++c) {
            size_t i = (size_t)t * nh * hd + hh * hd + d + c;
            out[i] = acc[c] * (1.0f / (1.0f + sycl::exp(-gate[i])));
        }
    });
}
inline sycl::event attn_pv_gate2(sycl::queue &q, const float *P, int ldp, const sycl::half *V, int pos0, int ntok, int nh,
                                 int nkvh, int hd, int win, const float *gate, float *out) {
    constexpr int PW = 16, U = 16;
    const int nd = hd / PW;
    return q.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t)ntok * nh * hd), sycl::range<1>(PW)), [=](sycl::nd_item<1> it) {
        int g = (int)it.get_group(0), gh = g / nd, t = gh / nh, hh = gh % nh;
        int d = (g % nd) * PW + (int)it.get_local_id(0);
        int kvh = hh / (nh / nkvh), p = pos0 + t, lo = win > 0 ? sycl::max(0, p - win + 1) : 0;
        const float *pr = P + (size_t)gh * ldp;
        const int kd = nkvh * hd;
        const sycl::half *vc = V + kvh * hd + d;
        float acc = 0.0f;
        int j = lo;
        for (; j + U - 1 <= p; j += U) {
            float pv[U], vv[U];
            for (int u = 0; u < U; ++u) { pv[u] = pr[j - lo + u]; vv[u] = (float)vc[(size_t)(j + u) * kd]; }
            for (int u = 0; u < U; ++u) acc = mac(acc, pv[u], vv[u]);
        }
        for (; j <= p; ++j) acc = mac(acc, pr[j - lo], (float)vc[(size_t)j * kd]);
        size_t i = (size_t)t * nh * hd + hh * hd + d;
        out[i] = acc * (1.0f / (1.0f + sycl::exp(-gate[i])));
    });
}

// ---- depth mix + norm ---------------------------------------------------------------------------------------
using ops::MixArgs;
using ops::MIX_MAX;
using ops::OPS_WG;
// ops::mix_scores with the nq query dot products in one pass over the state (each with its own accumulator, so the
// same per-query order) and their work-group sums behind one barrier pair (each the same order as wg_sum)
// mix_scores for many queries at once (the loop mixes of a whole pass: their states are fixed for the pass): work-group
// (t, s, group of 8 queries), each query's dot product in mix_scores' order; queries j < nqa at qa + j*n, then qb.
// Results at sc[((t * NQ + j) * MIX_MAX + s] (NQ = nqa + nqb), as mix_scores with nq = NQ; inv as mix_scores.
inline sycl::event mix_scores_many(sycl::queue &q, MixArgs a, size_t ld, const float *qa, int nqa, const float *qb, int nqb,
                                   float *inv, float *sc, int n, int ntok) {
    constexpr int QG = 8;
    const int NQ = nqa + nqb, ngq = (NQ + QG - 1) / QG;
    return q.submit([&](sycl::handler &h) {
        sycl::local_accessor<float, 1> slm(OPS_WG / SG, h), slmq(QG * (OPS_WG / SG), h);
        h.parallel_for(ops::rows_range(ntok * a.ns * ngq), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            int g = (int)it.get_group(0), qg = g % ngq, ts = g / ngq, t = ts / a.ns, s = ts % a.ns, l = (int)it.get_local_id(0);
            const float *x = a.st[s] + (size_t)t * ld;
            float acc = 0.0f;
            for (int i = l; i < n; i += OPS_WG) acc = mac(acc, x[i], x[i]);
            float tot = wg_sum<OPS_WG>(it, acc, &slm[0]);
            float is = 1.0f / sycl::sqrt(tot / n + 1e-6f);
            if (l == 0 && qg == 0) inv[(size_t)t * MIX_MAX + s] = is;
            const float *qp[QG];
            for (int j = 0; j < QG; ++j) {
                int jj = qg * QG + j;
                qp[j] = jj < nqa ? qa + (size_t)jj * n : qb + (size_t)(jj - nqa) * n;
            }
            const int nqg = sycl::min(QG, NQ - qg * QG);
            float dd[QG];
            for (int j = 0; j < QG; ++j) dd[j] = 0.0f;
            for (int i = l; i < n; i += OPS_WG) {
                float xi = x[i] * is;
                for (int j = 0; j < QG; ++j)
                    if (j < nqg) dd[j] = mac(dd[j], xi, qp[j][i]);
            }
            auto sg = it.get_sub_group();
            constexpr int nsg = OPS_WG / SG;
            int sid = (int)sg.get_group_linear_id();
            for (int j = 0; j < QG; ++j) {
                float v = j < nqg ? sg_sum(sg, dd[j]) : 0.0f;
                if (sg.get_local_linear_id() == 0) slmq[j * nsg + sid] = v;
            }
            sycl::group_barrier(it.get_group());
            if (l < nqg) {
                float tt = 0.0f;
                for (int i = 0; i < nsg; ++i) tt += slmq[l * nsg + i];
                sc[((size_t)t * NQ + qg * QG + l) * MIX_MAX + s] = tt;
            }
        });
    });
}
// a looping layer's two loop mixes (2 + 2 queries) from mix_scores_many's table in one pass over the bank: ops::mix_out's
// values (each query's softmax of its scores by the same expressions, then acc = mac(acc, st * inv, p) over the states
// in order), the softmax once per (token, query) instead of once per output value, and each state value read once for
// the four outputs. Query k's scores at sc[(t * NQ + qi[k]) * MIX_MAX + s], its output at out[k / 2] + ((k % 2) ntok + t) n.
inline sycl::event mix_out4(sycl::queue &q, MixArgs a, size_t ld, const float *inv, const float *sc, int NQ, sycl::int4 qi,
                            float *out0, float *out1, int n, int ntok) {
    constexpr int MV = 9;
    if (n > MV * OPS_WG || a.ns > MIX_MAX) throw std::runtime_error("mix_out4: unsupported shape");
    return q.submit([&](sycl::handler &h) {
        sycl::local_accessor<float, 1> sp(4 * MIX_MAX, h);
        h.parallel_for(ops::rows_range(ntok), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            const int t = (int)it.get_group(0), l = (int)it.get_local_id(0);
            if (l < 4) {
                const float *scr = sc + ((size_t)t * NQ + qi[l]) * MIX_MAX;
                float scale = 1.0f / sycl::sqrt((float)n), mx = -INFINITY;
                for (int s = 0; s < a.ns; ++s) mx = sycl::fmax(mx, scr[s] * scale);
                float p[MIX_MAX], sum = 0.0f;
                for (int s = 0; s < a.ns; ++s) { p[s] = sycl::exp(scr[s] * scale - mx); sum += p[s]; }
                float isum = 1.0f / sum;
                for (int s = 0; s < a.ns; ++s) sp[l * MIX_MAX + s] = p[s] * isum;
            }
            sycl::group_barrier(it.get_group());
            const float *iv = inv + (size_t)t * MIX_MAX;
            float acc[4][MV];
#pragma unroll
            for (int k = 0; k < 4; ++k)
#pragma unroll
                for (int u = 0; u < MV; ++u) acc[k][u] = 0.0f;
            for (int s = 0; s < a.ns; ++s) {
                const float *x = a.st[s] + (size_t)t * ld;
                const float is = iv[s], p0 = sp[s], p1 = sp[MIX_MAX + s], p2 = sp[2 * MIX_MAX + s], p3 = sp[3 * MIX_MAX + s];
#pragma unroll
                for (int u = 0; u < MV; ++u) {
                    const int i = l + OPS_WG * u;
                    if (i < n) {
                        const float xv = x[i] * is;
                        acc[0][u] = mac(acc[0][u], xv, p0);
                        acc[1][u] = mac(acc[1][u], xv, p1);
                        acc[2][u] = mac(acc[2][u], xv, p2);
                        acc[3][u] = mac(acc[3][u], xv, p3);
                    }
                }
            }
#pragma unroll
            for (int u = 0; u < MV; ++u) {
                const int i = l + OPS_WG * u;
                if (i < n) {
                    out0[(size_t)t * n + i] = acc[0][u];
                    out0[((size_t)ntok + t) * n + i] = acc[1][u];
                    out1[(size_t)t * n + i] = acc[2][u];
                    out1[((size_t)ntok + t) * n + i] = acc[3][u];
                }
            }
        });
    });
}
inline bool mix_out4_on() { static const bool v = !std::getenv("INK_MIX4") || std::atoi(std::getenv("INK_MIX4")); return v; }

inline sycl::event mix_scores(sycl::queue &q, MixArgs a, size_t ld, const float *query, int nq, float *inv, float *sc,
                              int n, int ntok) {
    if (nq > 3) throw std::runtime_error("mix_scores: at most 3 queries");
    return q.submit([&](sycl::handler &h) {
        sycl::local_accessor<float, 1> slm(OPS_WG / SG, h), slm3(3 * (OPS_WG / SG), h);
        h.parallel_for(ops::rows_range(ntok * a.ns), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            int g = (int)it.get_group(0), t = g / a.ns, s = g % a.ns, l = (int)it.get_local_id(0);
            const float *x = a.st[s] + (size_t)t * ld;
            float acc = 0.0f;
            for (int i = l; i < n; i += OPS_WG) acc = mac(acc, x[i], x[i]);
            float tot = wg_sum<OPS_WG>(it, acc, &slm[0]);
            float is = 1.0f / sycl::sqrt(tot / n + 1e-6f);
            if (l == 0) inv[(size_t)t * MIX_MAX + s] = is;
            float dd[3] = {0.0f, 0.0f, 0.0f};
            for (int i = l; i < n; i += OPS_WG) {
                float xi = x[i] * is;
                for (int j = 0; j < 3; ++j)
                    if (j < nq) dd[j] = mac(dd[j], xi, query[(size_t)j * n + i]);
            }
            auto sg = it.get_sub_group();
            constexpr int nsg = OPS_WG / SG;
            int sid = (int)sg.get_group_linear_id();
            for (int j = 0; j < 3; ++j) {
                float v = j < nq ? sg_sum(sg, dd[j]) : 0.0f;
                if (sg.get_local_linear_id() == 0) slm3[j * nsg + sid] = v;
            }
            sycl::group_barrier(it.get_group());
            if (l < nq) {
                float tt = 0.0f;
                for (int i = 0; i < nsg; ++i) tt += slm3[l * nsg + i];
                sc[((size_t)t * nq + l) * MIX_MAX + s] = tt;
            }
        });
    });
}
// ops::mix_out for a whole row per work-group, then ops::rms_norm of the row (the same strided sums, the same weight
// multiply): yn[j] (token-major, ntok rows of n) = rms_norm(mix row) * w[j]; out (if not null) gets the mix itself
// (query-major as ops::mix_out). Rows up to 12 * 256 values.
// yl[j]: output j in lane order (xlane.hpp) too (y[j] null: only); yp[j]: its three bf16 parts too (bfsplit.hpp; one
// row: part stride n), the matrix-engine experts' input (xmx_moe.hpp)
struct NormOut { float *y[3]; const float *w[3]; float *yl[3]; uint16_t *yp[3]; };
inline sycl::event mix_out_norm(sycl::queue &q, MixArgs a, size_t ld, int nq, const float *inv, const float *sc, float *out,
                                NormOut no, float eps, int n, int ntok) {
    constexpr int MAXV = 12;
    if (n > MAXV * OPS_WG || nq > 3) throw std::runtime_error("mix_out_norm: unsupported shape");
    return q.submit([&](sycl::handler &h) {
        sycl::local_accessor<float, 1> slm(OPS_WG / SG, h);
        h.parallel_for(ops::rows_range(nq * ntok), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            int g = (int)it.get_group(0), j = g / ntok, t = g % ntok, l = (int)it.get_local_id(0);
            const float *scr = sc + ((size_t)t * nq + j) * MIX_MAX;
            const float *iv = inv + (size_t)t * MIX_MAX;
            float scale = 1.0f / sycl::sqrt((float)n), mx = -INFINITY;
            for (int s = 0; s < a.ns; ++s) mx = sycl::fmax(mx, scr[s] * scale);
            float p[MIX_MAX], sum = 0.0f;
            for (int s = 0; s < a.ns; ++s) { p[s] = sycl::exp(scr[s] * scale - mx); sum += p[s]; }
            float isum = 1.0f / sum;
            for (int s = 0; s < a.ns; ++s) p[s] *= isum;
            float xv[MAXV];
            float ss = 0.0f;
            for (int u = 0; u < MAXV; ++u) {
                int i = l + OPS_WG * u;
                if (i >= n) break;
                float acc = 0.0f;
                for (int s = 0; s < a.ns; ++s) acc = mac(acc, (a.st[s][(size_t)t * ld + i] * iv[s]), p[s]);
                xv[u] = acc;
                if (out) out[((size_t)j * ntok + t) * n + i] = acc;
                ss = mac(ss, acc, acc);
            }
            float tot = wg_sum<OPS_WG>(it, ss, &slm[0]);
            float rs = 1.0f / sycl::sqrt(tot / n + eps);
            float *yr = no.y[j] ? no.y[j] + (size_t)t * n : nullptr;
            float *ylr = no.yl[j] ? no.yl[j] + (size_t)t * xlane_floats(n) : nullptr;
            const float *w = no.w[j];
            for (int u = 0; u < MAXV; ++u) {
                int i = l + OPS_WG * u;
                if (i >= n) break;
                const float v = w ? (xv[u] * rs) * w[i] : xv[u] * rs;
                if (yr) yr[i] = v;
                if (ylr) ylr[xlane_at(i)] = v;
                if (no.yp[j]) split3_store(v, no.yp[j] + i, (size_t)n);
            }
        });
    });
}

// mix with the scores of the saved states (blocks) read from a table: a block's state never changes after it is
// saved, so its rms scale and its dot products with every mix query are computed once, when it is saved (role B,
// below), in mix_scores' order. The current state's scale and score are computed by each output work-group
// (role A), again in mix_scores' order, then the softmax and the output (mix_out) or output + norm (mix_out_norm)
// as those kernels do: results equal mix_scores + mix_out / mix_out_norm bit for bit.
inline bool mix_v4_off() { static const bool off = std::getenv("INK_MIX_V4") && !std::atoi(std::getenv("INK_MIX_V4")); return off; }
// INK_MIX_FAST (exactly 0 or 1, default 1; mix_fused_v's fast argument -1 reads it): role A of a mix of at most
// MIX_LIVE states with 4-wide state reads takes the short path in mix_fused_v, and the two closing barriers that no
// later local-memory use needs are left out. Every value keeps its operations and their order (the same bits).
inline bool mix_fast_on() { static const bool v = live_env_flag("INK_MIX_FAST", true); return v; }
// the states of the mixes that take the short path: Inkling-2-Mini's mixes have 2-5 (inkling2-forward.md 3.6: at most
// four blocks and the current state)
constexpr int MIX_LIVE = 5;
// ops::wg_sum, without its closing barrier when !closing (the same sum): for a reduction whose local memory is not
// written again before another barrier of the work-group
template <int WG> inline float wg_sum_c(sycl::nd_item<1> it, float v, float *slm, bool closing) {
    auto sg = it.get_sub_group();
    v = sg_sum(sg, v);
    int nsg = WG / SG, sid = (int)sg.get_group_linear_id();
    if (sg.get_local_linear_id() == 0) slm[sid] = v;
    sycl::group_barrier(it.get_group());
    float t = 0.0f;
    for (int i = 0; i < nsg; ++i) t += slm[i];
    if (closing) sycl::group_barrier(it.get_group());
    return t;
}
struct MixF {
    const float *st[MIX_MAX] = {}; int ns = 0; // st[ns-1] = the current state, st[s < ns-1] = blocks (ggml order)
    int slot[MIX_MAX] = {};                // table slot of st[s], s < ns-1 (0 past them: a valid row, never used)
    const float *query = nullptr; int nq = 0, qi0 = 0; // this call's queries (rows of query); table index of row 0
    float *tinv = nullptr, *tsc = nullptr; int T = 0, NQA = 0; // tinv[slot*T + t0+t], tsc[(slot*T + t0+t)*NQA + qi]
    int t0 = 0;                            // absolute first state/table row; outputs remain compact at relative t
    int mk_slot = -1;                      // >= 0: also save the current state at this slot (role B)
    const uint64_t *qall = nullptr;        // the NQA query rows' addresses
};
// fast: 1 / 0 = INK_MIX_FAST on / off for this launch, -1 = as INK_MIX_FAST says
template <int MAXV>
inline sycl::event mix_fused_v(sycl::queue &q, MixF a, size_t ld, float *out, const NormOut *nop, float eps, int n, int ntok,
                               const Warm &wm = {}, int fast = -1) {
    // every loop has a constant trip count and is unrolled, so a thread's loads are issued together (these kernels run
    // as a few work-groups, nothing else hides their latency); the additions keep mix_scores' / mix_out's order
    constexpr int QG = 8;
    if (n <= 0 || n > MAXV * OPS_WG || a.nq > 3 || a.ns < 1 || a.ns > MIX_MAX) throw std::runtime_error("mix_fused: unsupported shape");
    const NormOut no = nop ? *nop : NormOut{};
    const bool norm = nop != nullptr;
    const int nA = a.nq * ntok, ngq = (a.NQA + QG - 1) / QG, nB = a.mk_slot >= 0 ? ntok * ngq : 0;
    const WarmSet ws = wm.s;
    const int nW = wm.nwg;
    uint32_t *wsink = wm.sink;
    // the states' weighted sum reads 4 channels per load when every state row is 16-byte aligned (a thread then has
    // a quarter of the reads in flight); each channel's sum keeps the state order and the channels return to the
    // norm's thread layout through local memory, so the results are the same
    bool v4 = n % 4 == 0 && ld % 4 == 0 && !mix_v4_off();
    for (int s = 0; s < a.ns; ++s) v4 = v4 && (reinterpret_cast<uintptr_t>(a.st[s]) % 16 == 0);
    // INK_MIX_FAST: fv, role A's short path (at most MIX_LIVE states, 4-wide reads); direct, without the norm its
    // output leaves from the threads that summed it (a 16-byte aligned out); closing: wg_sum's closing barriers
    const bool fon = fast < 0 ? mix_fast_on() : fast != 0;
    const bool fv = fon && v4 && a.ns <= MIX_LIVE;
    bool direct = fv && !norm && out != nullptr && reinterpret_cast<uintptr_t>(out) % 16 == 0;
    if (direct && a.nq > 0 && ntok > 0) {
        const uintptr_t ob = reinterpret_cast<uintptr_t>(out);
        const uintptr_t oe = ob + (size_t)a.nq * ntok * n * sizeof(float);
        for (int s = 0; s < a.ns && direct; ++s) {
            const uintptr_t sb = reinterpret_cast<uintptr_t>(a.st[s] + (size_t)a.t0 * ld);
            const uintptr_t se = sb + ((size_t)(ntok - 1) * ld + n) * sizeof(float);
            if (ob < se && sb < oe) direct = false;
        }
    }
    const bool closing = !fon;
    return q.submit([&](sycl::handler &h) {
        sycl::local_accessor<float, 1> slm(OPS_WG / SG, h), slmq(QG * (OPS_WG / SG), h),
            slo(v4 && !direct ? MAXV * OPS_WG : 1, h);
        h.parallel_for(ops::rows_range(nA + nB + nW), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            int g = (int)it.get_group(0), l = (int)it.get_local_id(0);
            if (g >= nA + nB) { // warm work-groups (warm.hpp): read the next matrix's weights into L2
                warm_part(ws, (size_t)(g - nA - nB) * OPS_WG + l, (size_t)nW * OPS_WG, wsink);
                return;
            }
            auto sg = it.get_sub_group();
            constexpr int nsg = OPS_WG / SG;
            const int sid = (int)sg.get_group_linear_id();
            const int cs = a.ns - 1;
            const int t = g < nA ? g % ntok : (g - nA) / ngq;
            const int at = a.t0 + t;
            const float *x = a.st[cs] + (size_t)at * ld;
            float xv[MAXV], qv0[MAXV], wv[MAXV];
            const int j = g < nA ? g / ntok : 0;
            const float *qp0 = a.query ? a.query + (size_t)j * n : x;
            const float *w = norm ? no.w[j] : nullptr;
#pragma unroll
            for (int u = 0; u < MAXV; ++u) {
                int i = l + OPS_WG * u;
                xv[u] = i < n ? x[i] : 0.0f;
                qv0[u] = i < n ? qp0[i] : 0.0f;
                wv[u] = (w && i < n) ? w[i] : 0.0f;
            }
            // role A: the blocks' table entries, read with the state (no branch per block, so the reads go out together)
            float tiv[MIX_MAX], tsv[MIX_MAX];
            if (g < nA) {
                if (fv) { // the short path: the MIX_LIVE - 1 blocks it can have (slot 0 past them, as below)
#pragma unroll
                    for (int s = 0; s < MIX_LIVE - 1; ++s) {
                        const size_t row = (size_t)a.slot[s] * a.T + at;
                        tiv[s] = a.tinv[row];
                        tsv[s] = a.tsc[row * a.NQA + a.qi0 + j];
                    }
                } else {
#pragma unroll
                for (int s = 0; s < MIX_MAX; ++s) {
                    const size_t row = (size_t)a.slot[s] * a.T + at;
                    tiv[s] = a.tinv[row];
                    tsv[s] = a.tsc[row * a.NQA + a.qi0 + j];
                }
                }
            }
            float acc = 0.0f;
#pragma unroll
            for (int u = 0; u < MAXV; ++u) if (l + OPS_WG * u < n) acc = mac(acc, xv[u], xv[u]);
            // (closing barrier: role B and role A next write slmq and slo, and slm only after their own barriers)
            float tot = wg_sum_c<OPS_WG>(it, acc, &slm[0], closing);
            const float cis = 1.0f / sycl::sqrt(tot / n + 1e-6f);
            if (g >= nA) { // role B: the current state's scale and its dots with every query, into the table
                const int qg = (g - nA) % ngq;
                const size_t row = (size_t)a.mk_slot * a.T + at;
                if (l == 0 && qg == 0) a.tinv[row] = cis;
                const int nqg = sycl::min(QG, a.NQA - qg * QG);
                float dd[QG];
#pragma unroll
                for (int j = 0; j < QG; ++j) {
                    const float *qp = (const float *)a.qall[sycl::min(qg * QG + j, a.NQA - 1)];
                    float qv[MAXV];
#pragma unroll
                    for (int u = 0; u < MAXV; ++u) { int i = l + OPS_WG * u; qv[u] = i < n ? qp[i] : 0.0f; }
                    float d0 = 0.0f;
#pragma unroll
                    for (int u = 0; u < MAXV; ++u) if (l + OPS_WG * u < n) d0 = mac(d0, (xv[u] * cis), qv[u]);
                    dd[j] = d0;
                }
#pragma unroll
                for (int j = 0; j < QG; ++j) {
                    float v = j < nqg ? sg_sum(sg, dd[j]) : 0.0f;
                    if (sg.get_local_linear_id() == 0) slmq[j * nsg + sid] = v;
                }
                sycl::group_barrier(it.get_group());
                if (l < nqg) {
                    float tt = 0.0f;
                    for (int i = 0; i < nsg; ++i) tt += slmq[l * nsg + i];
                    a.tsc[row * a.NQA + qg * QG + l] = tt;
                }
                return;
            }
            // role A: output j for token t (mix_out_norm's group order)
            float ov[MAXV];
            if (fv) {
                // the short path (INK_MIX_FAST, at most MIX_LIVE states, v4): the code of the other branch with its
                // state loops cut to MIX_LIVE, and the state reads of all NC4 chunks of a thread in one batch (the
                // thread waits for them once, not once per chunk). Each channel's sum has the same terms in the same
                // order (o = mac(o, st_s * iv_s, p_s), s = 0 .. cs) and the same softmax; without the norm (direct)
                // a thread stores its own float4 channels to out, which the other branch moves there through slo.
                constexpr int NB = MIX_LIVE - 1; // states in the first batch: the blocks a table entry was read for
                float iv[MIX_LIVE], scr[MIX_LIVE];
#pragma unroll
                for (int s = 0; s < MIX_LIVE; ++s) {
                    iv[s] = (s < NB && s < cs) ? tiv[s] : 0.0f;
                    scr[s] = (s < NB && s < cs) ? tsv[s] : 0.0f;
                }
                {
                    float dd = 0.0f;
#pragma unroll
                    for (int u = 0; u < MAXV; ++u) if (l + OPS_WG * u < n) dd = mac(dd, (xv[u] * cis), qv0[u]);
                    float v = sg_sum(sg, dd);
                    if (sg.get_local_linear_id() == 0) slmq[sid] = v;
                }
                sycl::group_barrier(it.get_group());
                float csc = 0.0f;
                for (int i = 0; i < nsg; ++i) csc += slmq[i];
#pragma unroll
                for (int s = 0; s < MIX_LIVE; ++s) if (s == cs) { iv[s] = cis; scr[s] = csc; }
                float scale = 1.0f / sycl::sqrt((float)n), mx = -INFINITY;
#pragma unroll
                for (int s = 0; s < MIX_LIVE; ++s) if (s < a.ns) mx = sycl::fmax(mx, scr[s] * scale);
                float p[MIX_LIVE], sum = 0.0f;
#pragma unroll
                for (int s = 0; s < MIX_LIVE; ++s) { p[s] = 0.0f; if (s < a.ns) { p[s] = sycl::exp(scr[s] * scale - mx); sum += p[s]; } }
                float isum = 1.0f / sum;
#pragma unroll
                for (int s = 0; s < MIX_LIVE; ++s) p[s] *= isum;
                constexpr int NC4 = (MAXV * OPS_WG / 4 + OPS_WG - 1) / OPS_WG;
                const int n4 = n / 4;
                const size_t ro = (size_t)at * ld;
                // every read of states 0 .. NB-1 first (past the current state: its row again; a chunk past the row:
                // the row's last chunk; both read, never used)
                sycl::float4 sv[NC4][NB];
#pragma unroll
                for (int c = 0; c < NC4; ++c) {
                    const int c4 = l + OPS_WG * c;
                    const size_t c4c = (size_t)(c4 < n4 ? c4 : n4 - 1);
#pragma unroll
                    for (int s = 0; s < NB; ++s) sv[c][s].load(c4c, s < cs ? a.st[s] + ro : x);
                }
                float o[NC4][4];
#pragma unroll
                for (int c = 0; c < NC4; ++c) {
#pragma unroll
                    for (int k = 0; k < 4; ++k) o[c][k] = 0.0f;
#pragma unroll
                    for (int s = 0; s < NB; ++s) {
                        if (s <= cs) {
#pragma unroll
                            for (int k = 0; k < 4; ++k) o[c][k] = mac(o[c][k], (sv[c][s][k] * iv[s]), p[s]);
                        }
                    }
                }
                if (cs == NB) { // MIX_LIVE states: the last one is the current state (its row is in L1 from the xv reads)
                    sycl::float4 sw[NC4];
#pragma unroll
                    for (int c = 0; c < NC4; ++c) {
                        const int c4 = l + OPS_WG * c;
                        const size_t c4c = (size_t)(c4 < n4 ? c4 : n4 - 1);
                        sw[c].load(c4c, x);
                    }
#pragma unroll
                    for (int c = 0; c < NC4; ++c)
#pragma unroll
                        for (int k = 0; k < 4; ++k) o[c][k] = mac(o[c][k], (sw[c][k] * iv[NB]), p[NB]);
                }
                if (direct) { // channels 4 c4 .. 4 c4 + 3 of out's row, the values the other branch stores there
                    float *orow = out + ((size_t)j * ntok + t) * n;
#pragma unroll
                    for (int c = 0; c < NC4; ++c) {
                        const int c4 = l + OPS_WG * c;
                        if (c4 < n4) sycl::float4(o[c][0], o[c][1], o[c][2], o[c][3]).store((size_t)c4, orow);
                    }
                    return;
                }
#pragma unroll
                for (int c = 0; c < NC4; ++c) {
                    const int c4 = l + OPS_WG * c;
                    if (c4 < n4) {
#pragma unroll
                        for (int k = 0; k < 4; ++k) slo[4 * c4 + k] = o[c][k];
                    }
                }
                sycl::group_barrier(it.get_group());
#pragma unroll
                for (int u = 0; u < MAXV; ++u) { int i = l + OPS_WG * u; ov[u] = i < n ? slo[i] : 0.0f; }
            } else {
            float iv[MIX_MAX], scr[MIX_MAX];
#pragma unroll
            for (int s = 0; s < MIX_MAX; ++s) {
                iv[s] = s < cs ? tiv[s] : 0.0f;
                scr[s] = s < cs ? tsv[s] : 0.0f;
            }
            {
                float dd = 0.0f;
#pragma unroll
                for (int u = 0; u < MAXV; ++u) if (l + OPS_WG * u < n) dd = mac(dd, (xv[u] * cis), qv0[u]);
                float v = sg_sum(sg, dd);
                if (sg.get_local_linear_id() == 0) slmq[sid] = v;
            }
            sycl::group_barrier(it.get_group());
            float csc = 0.0f;
            for (int i = 0; i < nsg; ++i) csc += slmq[i];
#pragma unroll
            for (int s = 0; s < MIX_MAX; ++s) if (s == cs) { iv[s] = cis; scr[s] = csc; }
            float scale = 1.0f / sycl::sqrt((float)n), mx = -INFINITY;
#pragma unroll
            for (int s = 0; s < MIX_MAX; ++s) if (s < a.ns) mx = sycl::fmax(mx, scr[s] * scale);
            float p[MIX_MAX], sum = 0.0f;
#pragma unroll
            for (int s = 0; s < MIX_MAX; ++s) { p[s] = 0.0f; if (s < a.ns) { p[s] = sycl::exp(scr[s] * scale - mx); sum += p[s]; } }
            float isum = 1.0f / sum;
#pragma unroll
            for (int s = 0; s < MIX_MAX; ++s) p[s] *= isum;
#pragma unroll
            for (int u = 0; u < MAXV; ++u) ov[u] = 0.0f;
            if (v4) {
                constexpr int NC4 = (MAXV * OPS_WG / 4 + OPS_WG - 1) / OPS_WG;
                const int n4 = n / 4;
#pragma unroll
                for (int c = 0; c < NC4; ++c) {
                    const int c4 = l + OPS_WG * c;
                    if (c4 >= n4) break;
                    float o[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    sycl::float4 sv[MIX_MAX];
#pragma unroll
                    for (int s = 0; s < MIX_MAX; ++s) // every read first (past the current state: its row again)
                        sv[s] = *(const sycl::float4 *)(a.st[s < cs ? s : cs] + (size_t)at * ld + 4 * (size_t)c4);
#pragma unroll
                    for (int s = 0; s < MIX_MAX; ++s) {
                        if (s <= cs) {
#pragma unroll
                            for (int k = 0; k < 4; ++k) o[k] = mac(o[k], (sv[s][k] * iv[s]), p[s]);
                        }
                    }
#pragma unroll
                    for (int k = 0; k < 4; ++k) slo[4 * c4 + k] = o[k];
                }
                sycl::group_barrier(it.get_group());
#pragma unroll
                for (int u = 0; u < MAXV; ++u) { int i = l + OPS_WG * u; if (i < n) ov[u] = slo[i]; }
            } else {
#pragma unroll
            for (int s = 0; s < MIX_MAX; ++s) {
                if (s < cs) { // the current state is in registers
                    const float *xs = a.st[s] + (size_t)at * ld;
                    float sv[MAXV];
#pragma unroll
                    for (int u = 0; u < MAXV; ++u) { int i = l + OPS_WG * u; sv[u] = i < n ? xs[i] : 0.0f; }
#pragma unroll
                    for (int u = 0; u < MAXV; ++u) ov[u] = mac(ov[u], (sv[u] * iv[s]), p[s]);
                } else if (s == cs) {
#pragma unroll
                    for (int u = 0; u < MAXV; ++u) ov[u] = mac(ov[u], (xv[u] * iv[s]), p[s]);
                }
            }
            }
            }
            float ss = 0.0f;
#pragma unroll
            for (int u = 0; u < MAXV; ++u) {
                int i = l + OPS_WG * u;
                if (i < n) {
                    if (out) out[((size_t)j * ntok + t) * n + i] = ov[u];
                    ss = mac(ss, ov[u], ov[u]);
                }
            }
            if (!norm) return;
            float tot2 = wg_sum_c<OPS_WG>(it, ss, &slm[0], closing); // (closing barrier: the last use of local memory)
            float rs = 1.0f / sycl::sqrt(tot2 / n + eps);
            float *yr = no.y[j] ? no.y[j] + (size_t)t * n : nullptr;
            float *ylr = no.yl[j] ? no.yl[j] + (size_t)t * xlane_floats(n) : nullptr;
#pragma unroll
            for (int u = 0; u < MAXV; ++u) {
                int i = l + OPS_WG * u;
                if (i < n) {
                    const float v = w ? (ov[u] * rs) * wv[u] : ov[u] * rs;
                    if (yr) yr[i] = v;
                    if (ylr) ylr[xlane_at(i)] = v;
                    if (no.yp[j]) split3_store(v, no.yp[j] + i, (size_t)n);
                }
            }
        });
    });
}
inline sycl::event mix_fused(sycl::queue &q, MixF a, size_t ld, float *out, const NormOut *nop, float eps, int n, int ntok,
                             const Warm &wm = {}, int fast = -1) {
    if (n <= 9 * OPS_WG) return mix_fused_v<9>(q, a, ld, out, nop, eps, n, ntok, wm, fast);
    return mix_fused_v<12>(q, a, ld, out, nop, eps, n, ntok, wm, fast);
}
// up to 4 ops::rms_norm calls of the same row length in one launch (each with its own input, output and weight)
struct NormJob { const float *x; float *y; const float *w; int ldx, ldy; float *yl = nullptr; }; // yl: row r in lane order too
// rows of at most 9 * OPS_WG values: the loops are unrolled, so a thread's reads go out together (same order of
// additions); wm: warm work-groups (warm.hpp) after the rows' work-groups
inline sycl::event rms_norm_multi(sycl::queue &q, const NormJob *jobs, int njobs, int n, int nrows, float eps, const Warm &wm = {}) {
    if (njobs < 1 || njobs > 8) throw std::runtime_error("rms_norm_multi: 1 to 8 jobs");
    struct J4 { NormJob j[8]; } jb{};
    for (int i = 0; i < njobs; ++i) jb.j[i] = jobs[i];
    constexpr int MV = 9;
    const bool unr = n <= MV * OPS_WG;
    const int nr = njobs * nrows, nW = wm.nwg;
    const WarmSet ws = wm.s;
    uint32_t *wsink = wm.sink;
    return q.submit([&](sycl::handler &h) {
        sycl::local_accessor<float, 1> slm(OPS_WG / SG, h);
        h.parallel_for(ops::rows_range(nr + nW), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            int g = (int)it.get_group(0), jn = g / nrows, r = g % nrows, l = (int)it.get_local_id(0);
            if (g >= nr) { warm_part(ws, (size_t)(g - nr) * OPS_WG + l, (size_t)nW * OPS_WG, wsink); return; }
            const float *jx = jb.j[0].x;
            float *jy = jb.j[0].y;
            const float *jw = jb.j[0].w;
            int jldx = jb.j[0].ldx, jldy = jb.j[0].ldy;
            float *jyl = jb.j[0].yl;
#pragma unroll
            for (int k = 1; k < 8; ++k) {
                if (k == jn) {
                    jx = jb.j[k].x;
                    jy = jb.j[k].y;
                    jw = jb.j[k].w;
                    jldx = jb.j[k].ldx;
                    jldy = jb.j[k].ldy;
                    jyl = jb.j[k].yl;
                }
            }
            const float *xr = jx + (size_t)r * jldx;
            float *yr = jy + (size_t)r * jldy;
            float *ylr = jyl ? jyl + (size_t)r * xlane_floats(n) : nullptr;
            const float *w = jw;
            if (unr) {
                float xv[MV], wv[MV];
#pragma unroll
                for (int u = 0; u < MV; ++u) {
                    const int i = l + OPS_WG * u;
                    xv[u] = i < n ? xr[i] : 0.0f;
                    wv[u] = (w && i < n) ? w[i] : 0.0f;
                }
                float s = 0.0f;
#pragma unroll
                for (int u = 0; u < MV; ++u) if (l + OPS_WG * u < n) s = mac(s, xv[u], xv[u]);
                float tot = wg_sum<OPS_WG>(it, s, &slm[0]);
                float scale = 1.0f / sycl::sqrt(tot / n + eps);
#pragma unroll
                for (int u = 0; u < MV; ++u) {
                    const int i = l + OPS_WG * u;
                    if (i < n) {
                        const float v = w ? (xv[u] * scale) * wv[u] : xv[u] * scale;
                        yr[i] = v;
                        if (ylr) ylr[xlane_at(i)] = v;
                    }
                }
                return;
            }
            float s = 0.0f;
            for (int i = l; i < n; i += OPS_WG) s = mac(s, xr[i], xr[i]);
            float tot = wg_sum<OPS_WG>(it, s, &slm[0]);
            float scale = 1.0f / sycl::sqrt(tot / n + eps);
            for (int i = l; i < n; i += OPS_WG) {
                const float v = w ? (xr[i] * scale) * w[i] : xr[i] * scale;
                yr[i] = v;
                if (ylr) ylr[xlane_at(i)] = v;
            }
        });
    });
}

} // namespace ink::fz
