#pragma once
// shared/xe2_swa_relpe_q8.hpp — Wave-25G Track A: per-head-row symmetric INT8 + FP32 scale ("Q8") KV caches for the
// swa_relpe attention (Inkling-2-Mini Wide). Namespace b70::swa_relpe_q8.
//
// LOSSY. A Q8 KV cache is a compressed KV cache: under the lab's quality rules (AGENTS.md rule 2) it is never a default
// and never a headline unless the owner approves it. These kernels are an opt-in experiment; the FP16 kernels of
// xe2_swa_relpe.hpp stay the reference and the default.
//
// Layout (one sequence "slot"; slots slot_elems / slot_scales apart), HD = 128 channels per KV head:
//   K_q8 [vld][kd] int8, K_sc [vld][nkvh] float; Vt_q8 [kd][vld] int8 (transposed), V_sc [nkvh][vld] float (transposed:
//   contiguous along positions). A (position, KV head) row costs 128 + 4 bytes per side vs 256 for FP16 (1.94x smaller).
//   The cache position of p is ring9_slot(p) for a ring9 cache (vld = RING9), p itself for a linear one.
// Quantization of a (position, KV head) row x[0..127] (the same rule everywhere: prep, commit):
//   amax = max |x|; nz = amax > Q8_TINY; scale = nz ? amax * (1 / 127) : 0; inv = nz ? 127 / amax : 0;
//   q = (int8) rint(clamp(x * inv, -127, 127)). Dequantized value: float(q) * scale.
//   (Q8_TINY = 1e-30: rows below it would make 127 / amax overflow to inf; they store scale 0, all-zero values.)
// Attention arithmetic: the FP16 kernels' expressions with the K scale applied once per score (dot(q, k_q8) * (K_sc *
// scale)) and the V scale folded into the probability (P * V_sc) before the P.V products. Every other value (exponentials,
// sums, fold, gate) follows the FP16 kernels unchanged; flash folds reuse swa_relpe::detail::{WideFlashFoldK, FlashFoldK}.
//
// Kernel rules (as xe2_swa_relpe.hpp): grf_size<128>, SG16, 0 B spill / private / scratch (audited by
// tests/test_w25g_swa_relpe_q8_gpu.cpp via arcane_zeinfo.py), in-order queues, every pointer cast to the global space.

#include "xe2_swa_relpe.hpp"

#include <cstddef>
#include <cstdlib>
#include <cstdint>
#include <limits>

namespace b70::swa_relpe_q8 {

namespace sr = ::b70::swa_relpe;
using sr::CacheMap;
using sr::CacheView;
using sr::HD;
using sr::NR_MAX;
using sr::NSV;
using sr::PVB;
using sr::RING9;
using sr::SG;
using sr::WideRow;
using sr::Workspace;
using sr::ring9_slot;

inline constexpr float Q8_TINY = 1e-30f;

#define B70_SWA_Q8_PROPS                                                                    \
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {                       \
        return sycl::ext::oneapi::experimental::properties{                                 \
            sycl::ext::intel::experimental::grf_size<128>,                                   \
            sycl::ext::oneapi::experimental::sub_group_size<SG>};                           \
    }

// every slot's Q8 cache; K_q8 / Vt_q8 16-byte aligned, slot_elems a multiple of 16
struct WideCacheQ8 {
    int8_t *K_q8 = nullptr;   // [nslots][vld][kd]
    float *K_sc = nullptr;    // [nslots][vld][nkvh]
    int8_t *Vt_q8 = nullptr;  // [nslots][kd][vld] (transposed)
    float *V_sc = nullptr;    // [nslots][nkvh][vld] (transposed: contiguous along pos)
    size_t slot_elems = 0;    // >= vld * kd
    size_t slot_scales = 0;   // >= vld * nkvh
    int vld = 0;              // positions kept (RING9 for ring9, linear for full)
    bool ring9 = false;
};

// wide prep: the FP16 prep's arguments (p.kv unused) + the Q8 cache
struct WidePrepQ8Args {
    sr::WidePrepArgs p;
    WideCacheQ8 kv;
};
// wide attention: the FP16 header (h.kv unused; the flash fold reads only rows / sink / gate / out / nh) + the Q8 cache
struct WideAttnQ8Args {
    sr::WideAttnArgs h;
    WideCacheQ8 kv;
};
// one-sequence prompt prep of a full-attention layer (PrepK, linear cache): p's Kc / Vc / vld / km unused, the K / V rows
// go to slot `slot` of kv at position p.pos0 + t
struct PrepFullQ8Args {
    sr::PrepArgs p;
    WideCacheQ8 kv;
    int slot = 0;
};
// one-sequence prompt attention of a full layer (flash definition, linear cache): h's K / Vt / vld / km unused
struct AttnQ8Args {
    sr::AttnArgs h;
    WideCacheQ8 kv;
    int slot = 0;
};
// contiguous snapshot scratch of n positions [p0, p0 + n): position-major on both sides
struct PackQ8 {
    int8_t *K_q8 = nullptr;   // [n][kd]
    float *K_sc = nullptr;    // [n][nkvh]
    int8_t *Vt_q8 = nullptr;  // [n][kd]  (V transposed back to position-major)
    float *V_sc = nullptr;    // [n][nkvh]
};
// a byte layout of PackQ8 inside two caller buffers (e.g. HostPrefixCache's FP16 stage_key / stage_value, 4 MiB each):
// int8 values at offset 0, scales at the next 256-byte boundary. n = 2048, kd = 1024, nkvh = 8: 2 MiB + 64 KiB per side.
struct PackLayout {
    size_t sc_off = 0;     // byte offset of the scales in each buffer
    size_t side_bytes = 0; // bytes one side needs
};
inline PackLayout pack_layout(int n, int nkvh) {
    PackLayout l;
    const size_t kd = (size_t)nkvh * HD;
    l.sc_off = sr::detail::round_up((size_t)n * kd, 256);
    l.side_bytes = l.sc_off + (size_t)n * (size_t)nkvh * sizeof(float);
    return l;
}
inline PackQ8 pack_view(void *key_buf, void *value_buf, int n, int nkvh) {
    const PackLayout l = pack_layout(n, nkvh);
    PackQ8 p;
    p.K_q8 = static_cast<int8_t *>(key_buf);
    p.K_sc = reinterpret_cast<float *>(static_cast<char *>(key_buf) + l.sc_off);
    p.Vt_q8 = static_cast<int8_t *>(value_buf);
    p.V_sc = reinterpret_cast<float *>(static_cast<char *>(value_buf) + l.sc_off);
    return p;
}

namespace detail {

using sr::detail::add_bias;
using sr::detail::aligned_to;
using sr::detail::bias_of;
using sr::detail::cache_pos;
using sr::detail::gptr;
using sr::detail::gview;
using sr::detail::lbar;
using sr::detail::ldv;
using sr::detail::mac;
using sr::detail::mul_ck;
using sr::detail::need;
using sr::detail::rel_fast;
using sr::detail::rel_term;
using sr::detail::round_up;
using sr::detail::sg_max;
using sr::detail::sg_sum;
using sr::detail::sigmoid_gate;
using sr::detail::slm_row;

[[gnu::always_inline]] inline sycl::vec<int8_t, 16> ldq16(const int8_t *p) { return ldv<int8_t, 16>(p); }
[[gnu::always_inline]] inline void stq16(int8_t *p, const sycl::vec<int8_t, 16> &v) {
    std::memcpy(__builtin_assume_aligned(p, 16), &v, sizeof(v));
}
struct QScale {
    float scale, inv;
};
[[gnu::always_inline]] inline QScale q_scale(float amax) {
    const bool nz = amax > Q8_TINY;
    return QScale{nz ? amax * (1.0f / 127.0f) : 0.0f, nz ? 127.0f / amax : 0.0f};
}
[[gnu::always_inline]] inline int8_t q_one(float x, float inv) {
    return static_cast<int8_t>(sycl::rint(sycl::clamp(x * inv, -127.0f, 127.0f)));
}
[[gnu::always_inline]] inline int qpos(bool ring9, int pos) { return ring9 ? ring9_slot(pos) : pos; }

// one (cache position cp, KV head h) row of 128 values, lane l holding channels 16 k + l: amax over the sub-group, the
// int8 values and the scale (K: row-major; V: transposed)
[[gnu::always_inline]] inline void store_row_q8(sycl::sub_group sg, int lane, const float (&x)[NSV], bool isv, int cp, int h,
                                                int kd, int nkvh, int vld, int8_t *Kq, float *Ks, int8_t *Vq, float *Vs) {
    float am = 0.0f;
#pragma unroll
    for (int k = 0; k < NSV; ++k) am = sycl::fmax(am, sycl::fabs(x[k]));
    am = sg_max(sg, am);
    const QScale s = q_scale(am);
#pragma unroll
    for (int k = 0; k < NSV; ++k) {
        const int c = h * HD + 16 * k + lane;
        const int8_t q = q_one(x[k], s.inv);
        if (isv) Vq[(size_t)c * vld + cp] = q;
        else Kq[(size_t)cp * kd + c] = q;
    }
    if (lane == 0) {
        if (isv) Vs[(size_t)h * vld + cp] = s.scale;
        else Ks[(size_t)cp * nkvh + h] = s.scale;
    }
}

// ---- wide prep: WidePrepK's Q / R rows unchanged, its K / V rows (the same convolution and clip / RMS) stored as Q8 ----
template <int KT, bool R9>
struct WidePrepQ8K : sr::detail::WidePrepK<KT, R9> {
    using Base = sr::detail::WidePrepK<KT, R9>;
    static constexpr int NS = KT - 1;
    WideCacheQ8 kv;
    B70_SWA_Q8_PROPS
    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int lane = (int)sg.get_local_linear_id(), s = (int)sg.get_group_linear_id();
        const int row = (int)it.get_group(0) * 8 + s;
        if (row >= this->nrows) return;
        if (row < this->nq) { this->q_row(sg, lane, row); return; }
        int r = row - this->nq;
        if (r < 2 * this->nk) { kv_row(sg, lane, r >= this->nk, r >= this->nk ? r - this->nk : r); return; }
        this->r_row(sg, lane, r - 2 * this->nk);
    }
    void kv_row(sycl::sub_group sg, int lane, bool isv, int g) const {
        const sr::WidePrepArgs &a = this->a;
        const int kd = this->kd, kvld = this->kvld;
        const int t = g / a.nkvh, h = g % a.nkvh;
        const WideRow rw = a.rows[t];
        const float *xr = (isv ? a.Vr : a.Kr) + (size_t)t * kvld;
        const float *wc = isv ? a.v_conv : a.k_conv;
        const float *dyn = a.full ? (isv ? a.dynV : a.dynK) : nullptr;
        const int soff = isv ? kd : 0;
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
        const float f = isv ? 1.0f / sycl::sqrt(tot / HD + a.eps) : sr::detail::clip_factor(tot, a.qk_clip);
        const int cp = R9 ? ring9_slot(rw.pos) : rw.pos;
        float x[NSV];
#pragma unroll
        for (int k = 0; k < NSV; ++k) x[k] = v[k] * f;
        store_row_q8(sg, lane, x, isv, cp, h, kd, a.nkvh, kv.vld, kv.K_q8 + (size_t)rw.slot * kv.slot_elems,
                     kv.K_sc + (size_t)rw.slot * kv.slot_scales, kv.Vt_q8 + (size_t)rw.slot * kv.slot_elems,
                     kv.V_sc + (size_t)rw.slot * kv.slot_scales);
    }
};

// ---- one-sequence prompt prep, full layers: PrepK's Q / R / table work unchanged, K / V rows stored as Q8 (linear) ----
template <int KT>
struct PrepFullQ8K : sr::detail::PrepK<8, KT> {
    static constexpr int NS = KT - 1;
    WideCacheQ8 kv;
    int slot = 0;
    B70_SWA_Q8_PROPS
    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int lane = (int)sg.get_local_linear_id(), s = (int)sg.get_group_linear_id();
        const int wg = (int)it.get_group(0);
        if (wg >= this->nrwg) { this->table(sg, lane, s, wg - this->nrwg); return; }
        const int row = wg * 8 + s;
        if (row >= this->nrows) return;
        if (row < this->nq) { this->q_row(sg, lane, row); return; }
        int r = row - this->nq;
        if (r < 2 * this->nk) { kv_row(sg, lane, r >= this->nk, r >= this->nk ? r - this->nk : r); return; }
        this->r_row(sg, lane, r - 2 * this->nk);
    }
    void kv_row(sycl::sub_group sg, int lane, bool isv, int g) const {
        const sr::PrepArgs &a = this->a;
        const int kd = this->kd, kvld = this->kvld;
        const int t = g / a.nkvh, h = g % a.nkvh;
        const float *xr = isv ? a.Vr : a.Kr;
        const float *wc = isv ? a.v_conv : a.k_conv;
        const float *dyn = a.full ? (isv ? a.dynV : a.dynK) : nullptr;
        const int soff = isv ? kd : 0;
        float *so = t == a.ntok - 1 ? a.st_out : (a.st_tok ? a.st_tok + (size_t)t * a.sst : nullptr);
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
        const float f = isv ? 1.0f / sycl::sqrt(tot / HD + a.eps) : sr::detail::clip_factor(tot, a.qk_clip);
        const int cp = a.pos0 + t;
        float *xo = isv ? a.Vx : a.Kx;
        float x[NSV];
#pragma unroll
        for (int k = 0; k < NSV; ++k) {
            x[k] = v[k] * f;
            if (xo) xo[(size_t)t * kd + h * HD + 16 * k + lane] = x[k];
        }
        store_row_q8(sg, lane, x, isv, cp, h, kd, a.nkvh, kv.vld, kv.K_q8 + (size_t)slot * kv.slot_elems,
                     kv.K_sc + (size_t)slot * kv.slot_scales, kv.Vt_q8 + (size_t)slot * kv.slot_elems,
                     kv.V_sc + (size_t)slot * kv.slot_scales);
    }
};

// ---- wide windowed attention on a Q8 cache: WideWinK with K scales per score and V scales folded into P ----
template <int G, int CS, int WGS, bool R9>
struct WideWinQ8K {
    static constexpr int NS = WGS / SG, NB = WGS / PVB + 1, CH = HD / CS;
    static constexpr bool NO = WGS > 512;
    static_assert(G >= 1 && G * 128 <= WGS && HD % CS == 0 && CH % SG == 0 && (NB - 1) * CH <= WGS, "WideWinQ8K shape");
    static constexpr bool SLIM = CS == 1;
    WideAttnQ8Args a;
    sycl::local_accessor<float, 1> qs, S, part, red, st;
    int kd = 0, qld = 0, sld = 0;
    B70_SWA_Q8_PROPS
    [[gnu::always_inline]] static int ad(int pos) {
        if constexpr (R9) return ring9_slot(pos);
        else return pos;
    }
    void operator()(sycl::nd_item<1> it) const {
        const sr::WideAttnArgs &h = a.h;
        const auto sg = it.get_sub_group();
        const int lane = (int)sg.get_local_linear_id(), sgi = (int)sg.get_group_linear_id();
        const int l = SLIM ? sgi * SG + lane : (int)it.get_local_id(0);
        const int gq = (int)it.get_group(0), cs = gq % CS, grp = gq / CS, t = grp / h.nkvh, kvh = grp % h.nkvh;
        const WideRow rw = gptr(h.rows)[t];
        const int p = rw.pos, lo = sycl::max(0, p - h.win + 1), nk = p - lo + 1;
        const int8_t *Kq = gptr(a.kv.K_q8) + (size_t)rw.slot * a.kv.slot_elems;
        const float *Ks = gptr(a.kv.K_sc) + (size_t)rw.slot * a.kv.slot_scales;
        const float *Rc = gptr(h.Rc), *rb = gptr(h.rel_bias), *sink = gptr(h.sink);
        const size_t row0 = (size_t)t * h.nh + (size_t)kvh * G;
        if (l < G * HD) qs[l] = gptr(h.Q)[(size_t)t * qld + (size_t)kvh * G * HD + l];
        lbar(it);
        { // scores: dot(q, k_q8) * (K_sc * scale)
            const int j = lo + l;
            const bool in = l < nk;
            float sc[G], kss = 0.0f;
#pragma unroll
            for (int g = 0; g < G; ++g) sc[g] = 0.0f;
            if (sycl::any_of_group(sg, in)) {
                const int jj = ad(in ? j : p);
                const int8_t *kr = Kq + (size_t)jj * kd + (size_t)kvh * HD;
                kss = Ks[(size_t)jj * h.nkvh + kvh] * h.scale;
#pragma unroll
                for (int d0 = 0; d0 < HD; d0 += SG) {
                    const sycl::vec<int8_t, 16> kk = ldq16(kr + d0);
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
                float v = sc[g] * kss;
                if (in && dist < h.ext) v = v + rel_term(rb, Rc + (row0 + g) * h.nr, h.nr, dist);
                v = in ? v : -INFINITY;
                S[g * WGS + l] = v;
                const float m = sg_max(sg, v);
                if (lane == 0) red[g * NS + sgi] = m;
            }
        }
        lbar(it);
        if (l < G) {
            float mx = -INFINITY;
            for (int i = 0; i < NS; ++i) mx = sycl::fmax(mx, red[l * NS + i]);
            st[l] = sycl::fmax(mx, sink[(size_t)t * sld + kvh * G + l]);
        }
        lbar(it);
        if (l < G * 128) {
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
        if constexpr (NO) {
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
            pv_block(rw.slot, sg, lane, bi, lc, cs, kvh, lo, p);
            if (nb == NB && bi == 0) pv_block(rw.slot, sg, lane, NB - 1, lc, cs, kvh, lo, p);
        }
        lbar(it);
        if (l < G * CH) {
            const int g = l / CH, c = cs * CH + l % CH;
            float acc = 0.0f;
            for (int bi = 0; bi < nb; ++bi) acc += part[(g * NB + bi) * CH + l % CH];
            const size_t i = (row0 + g) * HD + c;
            gptr(h.out)[i] = acc * sigmoid_gate(gptr(h.gate)[i]);
        }
    }
    // block bi's part of channel c: keys [max(lo, kb), min(p, kb + 127)] ascending from 0.0f, P' = P * V_sc[key]
    [[gnu::always_inline]] void pv_block(int slot, sycl::sub_group sg, int lane, int bi, int lc, int cs, int kvh, int lo,
                                         int p) const {
        const int c = cs * CH + lc, vld = a.kv.vld;
        const int kb = (lo / PVB + bi) * PVB, ja = sycl::max(lo, kb), jb = sycl::min(p, kb + PVB - 1);
        const int8_t *vr = gptr(a.kv.Vt_q8) + (size_t)slot * a.kv.slot_elems + (size_t)(kvh * HD + c) * vld;
        const float *vs = gptr(a.kv.V_sc) + (size_t)slot * a.kv.slot_scales + (size_t)kvh * vld;
        float iv[G], acc[G];
#pragma unroll
        for (int g = 0; g < G; ++g) { iv[g] = st[G + g]; acc[g] = 0.0f; }
        if (ja == kb && jb == kb + PVB - 1) {
#pragma unroll
            for (int j0 = 0; j0 < PVB; j0 += SG) {
                const int cp = ad(kb + j0);
                const sycl::vec<int8_t, 16> vv = ldq16(vr + cp);
                const float sv = vs[cp + lane];
                const int rel = (kb - lo) + j0 + lane;
                float pv[G];
#pragma unroll
                for (int g = 0; g < G; ++g) pv[g] = (NO ? S[g * WGS + rel] : S[g * WGS + rel] * iv[g]) * sv;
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
                    const int cp = ad(g0);
                    const sycl::vec<int8_t, 16> vv = ldq16(vr + cp);
                    const float sv = vs[cp + lane];
                    const int rel = (g0 - lo) + lane;
                    float pv[G];
#pragma unroll
                    for (int g = 0; g < G; ++g) pv[g] = (NO ? S[g * WGS + rel] : S[g * WGS + rel] * iv[g]) * sv;
#pragma unroll
                    for (int u = 0; u < SG; ++u) {
                        const float vf = (float)vv[u];
#pragma unroll
                        for (int g = 0; g < G; ++g) acc[g] = mac(acc[g], sycl::select_from_group(sg, pv[g], u), vf);
                    }
                } else {
                    for (int j = sycl::max(ja, g0); j <= sycl::min(jb, g0 + SG - 1); ++j) {
                        const int cp = ad(j);
                        const float vf = (float)vr[cp], sv = vs[cp];
                        const int rel = j - lo;
#pragma unroll
                        for (int g = 0; g < G; ++g)
                            acc[g] = mac(acc[g], (NO ? S[g * WGS + rel] : (S[g * WGS + rel] * iv[g])) * sv, vf);
                    }
                }
            }
        }
#pragma unroll
        for (int g = 0; g < G; ++g) part[(g * NB + bi) * CH + lc] = acc[g];
    }
};

#ifndef B70_XE_LPG
// Inkling wide Ring9 decode. One work-group owns all three queries of a KV head.
// Keep the W25G dot, softmax sum tree and 128-position P.V block order. Only the
// maxima are regrouped. Q storage becomes the subgroup sums after the score barrier,
// and V scales share storage with the later P.V partials.
template <int WGS>
struct WideWinTiledQ8K {
    // Short batches start at key zero. A sliding window may span a ninth partial block.
    static constexpr bool Short = WGS < 1024;
    static constexpr int G = 3, NS = WGS / SG, NB = WGS / PVB + (Short ? 0 : 1), SUMS = HD / SG;
    static_assert(WGS >= G * HD && WGS % PVB == 0 && PVB == HD);
    WideAttnQ8Args a;
    sycl::local_accessor<float, 1> qs, scores, part, maxima;
    int kd, qld, sld;
    B70_SWA_Q8_PROPS

    void operator()(sycl::nd_item<1> it) const {
        const auto &h = a.h;
        const auto sg = it.get_sub_group();
        const int lane = (int)sg.get_local_linear_id(), sgi = (int)sg.get_group_linear_id();
        const int l = sgi * SG + lane, grp = (int)it.get_group(0), t = grp / h.nkvh, kvh = grp % h.nkvh;
        const WideRow rw = gptr(h.rows)[t];
        const int p = rw.pos, lo = Short ? 0 : sycl::max(0, p - h.win + 1), nk = p - lo + 1;
        const size_t row = (size_t)t * h.nh + kvh * G, offset = (size_t)rw.slot * a.kv.slot_elems;
        const size_t scales = (size_t)rw.slot * a.kv.slot_scales;
        const bool in = l < nk;
        const int cp = Short ? sycl::min(l, p) : ring9_slot(in ? lo + l : p);
        part[l] = in ? gptr(a.kv.V_sc)[scales + kvh * RING9 + cp] : 0.0f;
        if (l < G * HD) qs[l] = gptr(h.Q)[(size_t)t * qld + kvh * G * HD + l];
        lbar(it);

        float sc[G] = {};
        if (sycl::any_of_group(sg, in)) {
            const auto *kr = gptr(a.kv.K_q8) + offset + (size_t)cp * kd + kvh * HD;
            const float ks = gptr(a.kv.K_sc)[scales + (size_t)cp * h.nkvh + kvh] * h.scale;
#pragma unroll
            for (int d = 0; d < HD; d += SG) {
                const auto k = ldq16(kr + d);
                float qv[G];
#pragma unroll
                for (int g = 0; g < G; ++g) qv[g] = qs[g * HD + d + lane];
#pragma unroll
                for (int u = 0; u < SG; ++u) {
                    const float x = (float)k[u];
#pragma unroll
                    for (int g = 0; g < G; ++g) sc[g] = mac(sc[g], sycl::select_from_group(sg, qv[g], u), x);
                }
            }
#pragma unroll
            for (int g = 0; g < G; ++g) sc[g] *= ks;
            const int dist = nk - 1 - l;
            if (in && dist < h.ext) {
                const auto bias = sr::detail::rel_row(gptr(h.rel_bias), dist);
#pragma unroll
                for (int g = 0; g < G; ++g) sc[g] += sr::detail::rel_dot(bias, gptr(h.Rc) + (row + g) * NR_MAX);
            }
        }
#pragma unroll
        for (int g = 0; g < G; ++g) {
            const float v = in ? sc[g] : -INFINITY;
            scores[g * WGS + l] = v;
            const float m = sg_max(sg, v);
            if (lane == 0) maxima[g * NS + sgi] = m;
        }
        lbar(it);

        // Each of the eight subgroups per head finds the same maximum and
        // keeps its exponentials in registers until the denominator is ready.
        const int g = l / HD, c = l % HD;
        float e[WGS / HD], sk = 0.0f;
        if (g < G) {
            const float sink = gptr(h.sink)[(size_t)t * sld + kvh * G + g];
            float mx = sink;
#pragma unroll
            for (int i = 0; i < NS; i += SG)
                if (i + lane < NS) mx = sycl::fmax(mx, maxima[g * NS + i + lane]);
            mx = sg_max(sg, mx);
            sk = sycl::exp(sink - mx);
            float acc = 0.0f;
#pragma unroll
            for (int i = 0; i < WGS / HD; ++i) {
                e[i] = sycl::exp(scores[g * WGS + i * HD + c] - mx);
                acc += e[i];
            }
            acc = sg_sum(sg, acc);
            if (lane == 0) qs[g * SUMS + c / SG] = acc;
        }
        lbar(it);
        if (g < G) {
            const float r = qs[g * SUMS + lane % SUMS];
            float tt = 0.0f;
#pragma unroll
            for (int i = 0; i < SUMS; ++i) tt += sycl::select_from_group(sg, r, i);
            const float iv = 1.0f / (tt + sk);
#pragma unroll
            for (int i = 0; i < WGS / HD; ++i)
                scores[g * WGS + i * HD + c] = (e[i] * iv) * part[i * HD + c];
        }
        lbar(it);

        const int nb = p / PVB - lo / PVB + 1;
        const auto *vr = gptr(a.kv.Vt_q8) + offset + (size_t)(kvh * HD + c) * RING9;
        if (g < nb) pv_block(sg, lane, vr, g, c, lo, p);
        if constexpr (!Short) {
            if (nb == NB && g == 0) pv_block(sg, lane, vr, NB - 1, c, lo, p);
        }
        lbar(it);
        if (g < G) {
            float acc = 0.0f;
#pragma unroll
            for (int bi = 0; bi < NB; ++bi)
                if (bi < nb) acc += part[(g * NB + bi) * HD + c];
            const size_t i = (row + g) * HD + c;
            gptr(h.out)[i] = acc * sigmoid_gate(gptr(h.gate)[i]);
        }
    }

    // Ring9 keeps each 128-position block contiguous within a V row.
    // Mask inactive keys in the probabilities so both ends use vector loads.
    [[gnu::always_inline]] void pv_block(sycl::sub_group sg, int lane, const int8_t *vr, int bi, int c,
                                         int lo, int p) const {
        const int kb = (lo / PVB + bi) * PVB, base = Short ? kb : ring9_slot(kb);
        float acc[G] = {};
#pragma unroll
        for (int j = 0; j < PVB; j += SG) {
            if (kb + j > p) break;
            const auto vv = ldq16(vr + base + j);
            const int rel = kb - lo + j + lane;
            float pv[G];
#pragma unroll
            for (int g = 0; g < G; ++g) pv[g] = (Short || (rel >= 0 && rel <= p - lo)) ? scores[g * WGS + rel] : 0.0f;
#pragma unroll
            for (int u = 0; u < SG; ++u) {
                const float x = (float)vv[u];
#pragma unroll
                for (int g = 0; g < G; ++g) acc[g] = mac(acc[g], sycl::select_from_group(sg, pv[g], u), x);
            }
        }
#pragma unroll
        for (int g = 0; g < G; ++g) part[(g * NB + bi) * HD + c] = acc[g];
    }
};
#endif

// ---- wide full attention, parts, on a Q8 cache: WideFlashPartK with the K / V scales; the fold is WideFlashFoldK ----
template <int G, bool R9>
struct WideFlashPartQ8K {
    static constexpr int NR = G, KG = PVB / SG;
    WideAttnQ8Args a;
    sycl::local_accessor<float, 1> sx, smx;
    float *part = nullptr, *pml = nullptr;
    int nblk = 0, b0 = 0, t_first = 0, kd = 0, qld = 0;
    B70_SWA_Q8_PROPS
    [[gnu::always_inline]] static int ad(int pos) {
        if constexpr (R9) return ring9_slot(pos);
        else return pos;
    }
    void operator()(sycl::nd_item<1> it) const {
        const sr::WideAttnArgs &h = a.h;
        const auto sg = it.get_sub_group();
        const int lane = (int)sg.get_local_linear_id(), sgi = (int)sg.get_group_linear_id(), c = (int)it.get_local_id(0);
        const int gid = (int)it.get_group(0), b = gid % nblk, kvh = (gid / nblk) % h.nkvh, t = t_first + gid / nblk / h.nkvh;
        const WideRow rw = gptr(h.rows)[t];
        const int kb = (b0 + b) * PVB, p = rw.pos, vld = a.kv.vld;
        const int8_t *Kq = gptr(a.kv.K_q8) + (size_t)rw.slot * a.kv.slot_elems;
        const float *Ks = gptr(a.kv.K_sc) + (size_t)rw.slot * a.kv.slot_scales;
        const float *Q = gptr(h.Q), *Rc = gptr(h.Rc), *rb = gptr(h.rel_bias);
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
                const int jc = ad(sycl::min(j, p));
                const int8_t *kr = Kq + (size_t)jc * kd + (size_t)kvh * HD;
                const float kss = Ks[(size_t)jc * h.nkvh + kvh] * h.scale;
                float s[NR];
#pragma unroll
                for (int r = 0; r < NR; ++r) s[r] = 0.0f;
#pragma unroll
                for (int d0 = 0; d0 < HD; d0 += SG) {
                    const sycl::vec<int8_t, 16> kk = ldq16(kr + d0);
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
                    const size_t row = (size_t)t * h.nh + kvh * G + g;
                    float v = s[g] * kss;
                    if (j <= p && dist < h.ext) v = v + rel_term(rb, Rc + row * h.nr, h.nr, dist);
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
        const int8_t *vrow = gptr(a.kv.Vt_q8) + (size_t)rw.slot * a.kv.slot_elems + (size_t)(kvh * HD + c) * vld;
        const float *vsr = gptr(a.kv.V_sc) + (size_t)rw.slot * a.kv.slot_scales + (size_t)kvh * vld;
        for (int gk = 0; gk < KG; ++gk) {
            const int g0 = kb + gk * SG;
            if (g0 > p) break;
            float ev[NR], pv[NR];
            const float sv = vsr[ad(sycl::min(g0 + lane, p))];
#pragma unroll
            for (int r = 0; r < NR; ++r) {
                ev[r] = sx[r * PVB + gk * SG + lane];
                ls[r] = ls[r] + ev[r];
                pv[r] = ev[r] * sv;
            }
            if (g0 + SG - 1 <= p) {
                const sycl::vec<int8_t, 16> v = ldq16(vrow + ad(g0));
#pragma unroll
                for (int u = 0; u < SG; ++u) {
                    const float vf = (float)v[u];
#pragma unroll
                    for (int r = 0; r < NR; ++r) acc[r] = mac(acc[r], sycl::select_from_group(sg, pv[r], u), vf);
                }
            } else {
                for (int u = 0; u <= p - g0; ++u) {
                    const float vf = (float)vrow[ad(g0 + u)];
#pragma unroll
                    for (int r = 0; r < NR; ++r) acc[r] = mac(acc[r], sycl::select_from_group(sg, pv[r], u), vf);
                }
            }
        }
        if (p < kb) return;
#pragma unroll
        for (int g = 0; g < G; ++g) {
            const float x = sg_sum(sg, ls[g]);
            const size_t r = ((size_t)(t - t_first) * h.nh + kvh * G + g) * nblk + b;
            gptr(part)[r * HD + c] = acc[g];
            if (c == 0) { gptr(pml)[2 * r] = mb[g]; gptr(pml)[2 * r + 1] = x; }
        }
    }
};

// the slot's linear Q8 cache as the one-sequence kernels read it
struct SeqQ8 {
    const int8_t *Kq, *Vq;
    const float *Ks, *Vs;
    int vld;
};
[[gnu::always_inline]] inline SeqQ8 seq_view(const AttnQ8Args &a) {
    return SeqQ8{gptr(a.kv.K_q8) + (size_t)a.slot * a.kv.slot_elems, gptr(a.kv.Vt_q8) + (size_t)a.slot * a.kv.slot_elems,
                 gptr(a.kv.K_sc) + (size_t)a.slot * a.kv.slot_scales, gptr(a.kv.V_sc) + (size_t)a.slot * a.kv.slot_scales,
                 a.kv.vld};
}

// ---- one-sequence full attention, parts (FlashPartK on a linear Q8 cache); the fold is FlashFoldK ----
template <int G, int NT>
struct FlashPartQ8K {
    static constexpr int NR = NT * G, KG = PVB / SG;
    AttnQ8Args args;
    sycl::local_accessor<float, 1> sx, smx;
    float *part = nullptr, *pml = nullptr;
    int nblk = 0, b0 = 0, t_first = 0, ntk = 0, kd = 0, qld = 0;
    B70_SWA_Q8_PROPS
    void operator()(sycl::nd_item<1> it) const {
        const sr::AttnArgs a = gview(args.h);
        const SeqQ8 sq = seq_view(args);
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
                const int8_t *kr = sq.Kq + (size_t)jc * kd + (size_t)kvh * HD;
                const float kss = sq.Ks[(size_t)jc * a.nkvh + kvh] * a.scale;
                float s[NR];
#pragma unroll
                for (int r = 0; r < NR; ++r) s[r] = 0.0f;
#pragma unroll
                for (int d0 = 0; d0 < HD; d0 += SG) {
                    const sycl::vec<int8_t, 16> kk = ldq16(kr + d0);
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
                        float v = s[t * G + g] * kss;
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
        const int8_t *vrow = sq.Vq + (size_t)(kvh * HD + c) * sq.vld;
        const float *vsr = sq.Vs + (size_t)kvh * sq.vld;
        for (int gk = 0; gk < KG; ++gk) {
            const int g0 = kb + gk * SG;
            if (g0 > pmax) break;
            float ev[NR], pv[NR];
            const float sv = vsr[sycl::min(g0 + lane, pmax)];
#pragma unroll
            for (int r = 0; r < NR; ++r) {
                ev[r] = sx[r * PVB + gk * SG + lane];
                ls[r] = ls[r] + ev[r];
                pv[r] = ev[r] * sv;
            }
            if (g0 + SG - 1 <= pmax) {
                const sycl::vec<int8_t, 16> v = ldq16(vrow + g0);
#pragma unroll
                for (int u = 0; u < SG; ++u) {
                    const float vf = (float)v[u];
#pragma unroll
                    for (int r = 0; r < NR; ++r) acc[r] = mac(acc[r], sycl::select_from_group(sg, pv[r], u), vf);
                }
            } else {
                for (int u = 0; u <= pmax - g0; ++u) {
                    const float vf = (float)vrow[g0 + u];
#pragma unroll
                    for (int r = 0; r < NR; ++r) acc[r] = mac(acc[r], sycl::select_from_group(sg, pv[r], u), vf);
                }
            }
        }
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (pp[t] < kb) continue;
#pragma unroll
            for (int g = 0; g < G; ++g) {
                const float x = sg_sum(sg, ls[t * G + g]);
                const size_t r = ((size_t)(tl0 - t_first + t) * a.nh + kvh * G + g) * nblk + b;
                gptr(part)[r * HD + c] = acc[t * G + g];
                if (c == 0) { gptr(pml)[2 * r] = mb[t * G + g]; gptr(pml)[2 * r + 1] = x; }
            }
        }
    }
};

// ---- one-sequence full attention, prompts: FlashTileK on a linear Q8 cache (MT queries x G heads per work-group) ----
template <int MT, int G>
struct FlashTileQ8K {
    static constexpr int NR = MT * G, NSG = HD / SG, RS = NR / NSG, KG = PVB / SG;
    static_assert(NR % NSG == 0, "FlashTileQ8K: MT * G must be a multiple of 8");
    AttnQ8Args args;
    sycl::local_accessor<float, 1> sx, sab;
    int kd = 0, qld = 0, sld = 0;
    B70_SWA_Q8_PROPS
    void operator()(sycl::nd_item<1> it) const {
        const sr::AttnArgs a = gview(args.h);
        const SeqQ8 sq = seq_view(args);
        const auto sg = it.get_sub_group();
        const int lane = (int)sg.get_local_linear_id(), sgi = (int)sg.get_group_linear_id(), c = (int)it.get_local_id(0);
        const int qb = (int)it.get_group(0) / a.nkvh, kvh = (int)it.get_group(0) % a.nkvh;
        const int t0 = qb * MT, tn = sycl::min(MT, a.ntok - t0), pf = a.pos0 + t0, pl = pf + tn - 1;
        const int8_t *vrow = sq.Vq + (size_t)(kvh * HD + c) * sq.vld;
        const float *vsr = sq.Vs + (size_t)kvh * sq.vld;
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
            {
                const int j = jb + sgi * SG + lane;
                if (jb + sgi * SG > pl) {
#pragma unroll
                    for (int r = 0; r < NR; ++r) sx[r * PVB + sgi * SG + lane] = -INFINITY;
                } else {
                    const int jc = sycl::min(j, pl);
                    const int8_t *kr = sq.Kq + (size_t)jc * kd + (size_t)kvh * HD;
                    const float kss = sq.Ks[(size_t)jc * a.nkvh + kvh] * a.scale;
                    float acc[NR];
#pragma unroll
                    for (int r = 0; r < NR; ++r) acc[r] = 0.0f;
#pragma unroll
                    for (int d0 = 0; d0 < HD; d0 += SG) {
                        const sycl::vec<int8_t, 16> kk = ldq16(kr + d0);
                        float ql[NR];
#pragma unroll
                        for (int m = 0; m < MT; ++m) {
                            const float *qm = a.Q + (size_t)(t0 + sycl::min(m, tn - 1)) * qld + (size_t)kvh * G * HD + d0;
#pragma unroll
                            for (int g = 0; g < G; ++g) ql[m * G + g] = qm[g * HD + lane];
                        }
#pragma unroll
                        for (int u = 0; u < SG; ++u) {
                            const float kf = (float)kk[u];
#pragma unroll
                            for (int r = 0; r < NR; ++r) acc[r] = mac(acc[r], sycl::select_from_group(sg, ql[r], u), kf);
                        }
                    }
                    if (jb + PVB - 1 + a.ext <= pf) {
#pragma unroll
                        for (int m = 0; m < MT; ++m)
#pragma unroll
                            for (int g = 0; g < G; ++g)
                                sx[(m * G + g) * PVB + sgi * SG + lane] = m < tn ? acc[m * G + g] * kss : -INFINITY;
                    } else {
#pragma unroll
                        for (int m = 0; m < MT; ++m) {
                            const int t = t0 + m, p = a.pos0 + t;
                            const bool in = m < tn && j <= p;
                            const int dist = p - j;
                            float sv[G];
#pragma unroll
                            for (int g = 0; g < G; ++g) sv[g] = acc[m * G + g] * kss;
                            if (in && dist < a.ext) add_bias<G, true>(a, (size_t)t * a.nh + kvh * G, dist, sv);
#pragma unroll
                            for (int g = 0; g < G; ++g) sx[(m * G + g) * PVB + sgi * SG + lane] = in ? sv[g] : -INFINITY;
                        }
                    }
                }
            }
            lbar(it);
            // the V scales of the block's keys (lane = key jb + 16 g + lane), loaded once per block: P' = e * V_sc is
            // written to local memory here (once per key and row) instead of in the P.V loop (once per 16-key group)
            float vsk[KG];
#pragma unroll
            for (int g = 0; g < KG; ++g) vsk[g] = vsr[sycl::min(jb + g * SG + lane, pl)];
#pragma unroll
            for (int r = 0; r < RS; ++r) {
                const int rr = sgi * RS + r;
                float sv[KG], mb = -INFINITY;
#pragma unroll
                for (int g = 0; g < KG; ++g) { sv[g] = sx[rr * PVB + g * SG + lane]; mb = sycl::fmax(mb, sv[g]); }
                mb = sg_max(sg, mb);
                float ls = 0.0f;
#pragma unroll
                for (int g = 0; g < KG; ++g) {
                    const float e = sv[g] == -INFINITY ? 0.0f : sycl::exp(sv[g] - mb);
                    sx[rr * PVB + g * SG + lane] = e * vsk[g];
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
            float pv[NR];
            if (gfull > 0) {
#pragma unroll
                for (int r = 0; r < NR; ++r) pv[r] = slm_row(sx, r * PVB, lane);
            }
            for (int g = 0; g < gfull; ++g) {
                const int gn = sycl::min(g + 1, gfull - 1);
                float pn[NR];
#pragma unroll
                for (int r = 0; r < NR; ++r) pn[r] = slm_row(sx, r * PVB + gn * SG, lane);
                const sycl::vec<int8_t, 16> v = ldq16(vrow + jb + g * SG);
#pragma unroll
                for (int u = 0; u < SG; ++u) {
                    const float vf = (float)v[u];
#pragma unroll
                    for (int r = 0; r < NR; ++r) ab[r] = mac(ab[r], sycl::select_from_group(sg, pv[r], u), vf);
                }
#pragma unroll
                for (int r = 0; r < NR; ++r) pv[r] = pn[r];
            }
            if (gfull * SG < kend) {
                const int j0 = jb + gfull * SG;
                float pw[NR];
#pragma unroll
                for (int r = 0; r < NR; ++r) pw[r] = sx[r * PVB + gfull * SG + lane];
                for (int u = 0; u < kend - gfull * SG; ++u) {
                    const float vf = (float)vrow[j0 + u];
#pragma unroll
                    for (int r = 0; r < NR; ++r) ab[r] = mac(ab[r], sycl::select_from_group(sg, pw[r], u), vf);
                }
            }
            constexpr int NXR = 2 * NR / SG;
            float xr[NXR];
#pragma unroll
            for (int i = 0; i < NXR; ++i) xr[i] = slm_row(sab, i * SG, lane);
#pragma unroll
            for (int r = 0; r < NR; ++r)
                A[r] = mac(A[r] * sycl::select_from_group(sg, xr[r / SG], r % SG), ab[r],
                           sycl::select_from_group(sg, xr[(NR + r) / SG], (NR + r) % SG));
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

// ---- transfers between a slot's Q8 cache and an FP16 staging ring or a packed scratch. One 128-lane work-group per
// (16-aligned group of 16 positions, KV head): lane = channel of the head; positions outside [lo, hi) are not written ----
enum XferMode : int { X_GATHER = 0, X_COMMIT = 1, X_PACK = 2, X_UNPACK = 3 };
template <int MODE>
struct XferQ8K {
    WideCacheQ8 kv;
    int slot = 0, nkvh = 0, kd = 0, lo = 0, hi = 0, g0 = 0;
    CacheView stage;  // gather / commit
    PackQ8 pk;        // pack / unpack (row = pos - lo)
    sycl::local_accessor<float, 1> red;  // commit: 8 sub-groups x 32 maxima, then 32 row maxima
    B70_SWA_Q8_PROPS
    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int c = (int)it.get_local_id(0), lane = (int)sg.get_local_linear_id(), sgi = (int)sg.get_group_linear_id();
        const int gid = (int)it.get_group(0), kvh = gid % nkvh, grp = g0 + SG * (gid / nkvh);
        const int vld = kv.vld, ch = kvh * HD + c;
        int8_t *Kq = gptr(kv.K_q8) + (size_t)slot * kv.slot_elems;
        float *Ks = gptr(kv.K_sc) + (size_t)slot * kv.slot_scales;
        int8_t *Vq = gptr(kv.Vt_q8) + (size_t)slot * kv.slot_elems + (size_t)ch * vld;
        float *Vs = gptr(kv.V_sc) + (size_t)slot * kv.slot_scales + (size_t)kvh * vld;
        const bool whole = grp >= lo && hi - grp >= SG;
        const int cg = qpos(kv.ring9, grp);  // the group's cache position (16 contiguous in either map)
        if constexpr (MODE == X_GATHER) {
            sycl::half *sK = gptr(stage.K), *sV = gptr(stage.Vt) + (size_t)ch * stage.vld;
            const sycl::vec<int8_t, 16> vq = ldq16(Vq + cg);
#pragma unroll
            for (int u = 0; u < SG; ++u) {
                const int pos = grp + u;
                if (pos < lo || pos >= hi) continue;
                const int cp = cg + u, sp = cache_pos(stage.map, stage.vld, pos);
                sK[(size_t)sp * kd + ch] = sycl::half((float)Kq[(size_t)cp * kd + ch] * Ks[(size_t)cp * nkvh + kvh]);
            }
            sycl::vec<sycl::half, 16> vh;
#pragma unroll
            for (int u = 0; u < SG; ++u) vh[u] = sycl::half((float)vq[u] * Vs[cg + u]);
            if (whole) {
                std::memcpy(__builtin_assume_aligned(sV + cache_pos(stage.map, stage.vld, grp), 32), &vh, sizeof(vh));
            } else {
#pragma unroll
                for (int u = 0; u < SG; ++u) {
                    const int pos = grp + u;
                    if (pos >= lo && pos < hi) sV[cache_pos(stage.map, stage.vld, pos)] = vh[u];
                }
            }
        } else if constexpr (MODE == X_COMMIT) {
            const sycl::half *sK = gptr(stage.K), *sV = gptr(stage.Vt) + (size_t)ch * stage.vld;
            float xk[SG], xv[SG];
            const sycl::vec<sycl::half, 16> vh = sr::detail::ldh<16>(sV + cache_pos(stage.map, stage.vld, grp));
#pragma unroll
            for (int u = 0; u < SG; ++u) {
                const int pc = sycl::clamp(grp + u, lo, hi - 1);
                xk[u] = (float)sK[(size_t)cache_pos(stage.map, stage.vld, pc) * kd + ch];
                xv[u] = pc == grp + u ? (float)vh[u] : 0.0f;  // (stage words outside the span are never read as values)
            }
            // row maxima (exact in any order): sub-group maxima, then lane u < 32 of sub-group 0 over the 8 partials
#pragma unroll
            for (int u = 0; u < SG; ++u) {
                const float mk = sg_max(sg, sycl::fabs(xk[u])), mv = sg_max(sg, sycl::fabs(xv[u]));
                if (lane == 0) { red[sgi * 2 * SG + u] = mk; red[sgi * 2 * SG + SG + u] = mv; }
            }
            lbar(it);
            if (c < 2 * SG) {
                float m = 0.0f;
#pragma unroll
                for (int s = 0; s < HD / SG; ++s) m = sycl::fmax(m, red[s * 2 * SG + c]);
                red[(HD / SG) * 2 * SG + c] = m;
            }
            lbar(it);
            sycl::vec<int8_t, 16> vq;
#pragma unroll
            for (int u = 0; u < SG; ++u) {
                const int pos = grp + u, cp = cg + u;
                const bool in = pos >= lo && pos < hi;
                const QScale sk = q_scale(red[(HD / SG) * 2 * SG + u]), sv = q_scale(red[(HD / SG) * 2 * SG + SG + u]);
                vq[u] = q_one(xv[u], sv.inv);
                if (in) {
                    Kq[(size_t)cp * kd + ch] = q_one(xk[u], sk.inv);
                    if (c == u) Ks[(size_t)cp * nkvh + kvh] = sk.scale;
                    if (c == SG + u) Vs[cp] = sv.scale;
                }
            }
            if (whole) {
                stq16(Vq + cg, vq);
            } else {
#pragma unroll
                for (int u = 0; u < SG; ++u) {
                    const int pos = grp + u;
                    if (pos >= lo && pos < hi) Vq[cg + u] = vq[u];
                }
            }
        } else if constexpr (MODE == X_PACK) {
            const sycl::vec<int8_t, 16> vq = ldq16(Vq + cg);
#pragma unroll
            for (int u = 0; u < SG; ++u) {
                const int pos = grp + u;
                if (pos < lo || pos >= hi) continue;
                const int cp = cg + u;
                const size_t r = (size_t)(pos - lo);
                gptr(pk.K_q8)[r * kd + ch] = Kq[(size_t)cp * kd + ch];
                gptr(pk.Vt_q8)[r * kd + ch] = vq[u];
                if (c == u) gptr(pk.K_sc)[r * nkvh + kvh] = Ks[(size_t)cp * nkvh + kvh];
                if (c == SG + u) gptr(pk.V_sc)[r * nkvh + kvh] = Vs[cp];
            }
        } else {
            sycl::vec<int8_t, 16> vq;
#pragma unroll
            for (int u = 0; u < SG; ++u) {
                const int pos = grp + u;
                const size_t r = (size_t)(sycl::clamp(pos, lo, hi - 1) - lo);
                vq[u] = gptr(pk.Vt_q8)[r * kd + ch];
                if (pos < lo || pos >= hi) continue;
                const int cp = cg + u;
                Kq[(size_t)cp * kd + ch] = gptr(pk.K_q8)[r * kd + ch];
                if (c == u) Ks[(size_t)cp * nkvh + kvh] = gptr(pk.K_sc)[r * nkvh + kvh];
                if (c == SG + u) Vs[cp] = gptr(pk.V_sc)[r * nkvh + kvh];
            }
            if (whole) {
                stq16(Vq + cg, vq);
            } else {
#pragma unroll
                for (int u = 0; u < SG; ++u) {
                    const int pos = grp + u;
                    if (pos >= lo && pos < hi) Vq[cg + u] = vq[u];
                }
            }
        }
    }
};

inline void check_cache_q8(const WideCacheQ8 &c, int nkvh, const char *who) {
    need(c.K_q8 && c.K_sc && c.Vt_q8 && c.V_sc, who, "null Q8 cache");
    need(c.vld > 0 && c.vld % 16 == 0 && (!c.ring9 || c.vld == RING9), who, "Q8 cache geometry");
    need(c.slot_elems >= (size_t)c.vld * (size_t)nkvh * HD && c.slot_elems % 16 == 0, who, "Q8 slot stride");
    need(c.slot_scales >= (size_t)c.vld * (size_t)nkvh, who, "Q8 scale slot stride");
    need(aligned_to(c.K_q8, 16) && aligned_to(c.Vt_q8, 16) && aligned_to(c.K_sc, 4) && aligned_to(c.V_sc, 4), who,
         "Q8 caches must be 16-byte aligned (scales 4)");
}
inline void check_wide_attn_q8(const WideAttnQ8Args &q8, int G, int max_pos, const char *who) {
    const sr::WideAttnArgs &a = q8.h;
    need(a.nrows >= 1 && a.nkvh >= 1 && a.nh == a.nkvh * G, who, "nh must be nkvh * G");
    need(a.Q && a.sink && a.gate && a.out && a.rows, who, "null tensor");
    check_cache_q8(q8.kv, a.nkvh, who);
    need(a.ext >= 0 && (a.ext == 0 || (a.Rc && a.rel_bias && a.nr >= 1 && a.nr <= NR_MAX)), who, "bias source");
    need(a.ext == 0 || a.nr != NR_MAX || (aligned_to(a.rel_bias, 16) && aligned_to(a.Rc, 16)), who,
         "rel_bias and Rc must be 16-byte aligned");
    need(max_pos >= 0 && (int64_t)max_pos + a.ext <= (int64_t)std::numeric_limits<int>::max() - 256, who, "positions");
    need(q8.kv.ring9 ? (a.win > 0 && a.win <= RING9 - 1) : max_pos < q8.kv.vld, who, "the cache must hold the window");
    const int qld = a.q_ld > 0 ? a.q_ld : a.nh * HD, sld = a.sink_ld > 0 ? a.sink_ld : a.nh;
    need(qld >= a.nh * HD && sld >= a.nh, who, "q_ld/sink_ld too small");
}

} // namespace detail

// ---------------------------------------------------------------------------------------------------------------------
// Wide decode prep (B rows, one token of its own sequence each): launch_wide_prep's Q / R / states, K / V into the Q8 cache.
inline void launch_wide_prep_q8(sycl::queue &q, const WidePrepQ8Args &qa) {
    using namespace detail;
    const char *who = "launch_wide_prep_q8";
    const sr::WidePrepArgs &a = qa.p;
    need(a.nrows >= 1 && a.nh >= 1 && a.nkvh >= 1 && a.nh % a.nkvh == 0 && a.slots >= 1, who, "shape");
    need(a.nr >= 1 && a.nr <= NR_MAX, who, "nr must be 1..16");
    need(a.ktaps >= 1 && a.ktaps <= sr::KT_MAX, who, "ktaps must be 1..8");
    need(a.Q && a.q_clip && a.Kr && a.Vr && a.k_conv && a.v_conv && a.R && a.Rc && a.rel_clip && a.rows, who, "null tensor");
    need(!a.full || (a.tau && a.dynK && a.dynV), who, "full layers need tau and dynamic taps");
    check_cache_q8(qa.kv, a.nkvh, who);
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
        auto run = [&]<bool R9>() {
            WidePrepQ8K<KT, R9> k{{a, (int)nq, (int)nk, (int)nrows, qld, kvld, rld, kd}, qa.kv};
            ::b70::prof_emit(q.parallel_for(nd, k));
        };
        if (qa.kv.ring9) run.template operator()<true>();
        else run.template operator()<false>();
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

// Wide windowed attention on a Q8 cache (a.h.win in 1..1024); the launch geometry of launch_wide_attn_window.
template <int G>
inline void launch_wide_attn_window_q8(sycl::queue &q, const WideAttnQ8Args &qa, int max_pos) {
    using namespace detail;
    const char *who = "launch_wide_attn_window_q8";
    check_wide_attn_q8(qa, G, max_pos, who);
    const sr::WideAttnArgs &a = qa.h;
    need(a.win > 0 && a.win <= 1024, who, "win must be 1..1024");
    const int kd = a.nkvh * HD, qld = a.q_ld > 0 ? a.q_ld : a.nh * HD, sld = a.sink_ld > 0 ? a.sink_ld : a.nh;
    const int nkmax = std::min(a.win, max_pos + 1);
#ifndef B70_XE_LPG
    if constexpr (G == 3) {
        // Wave-25S. Keep the W25G path for shorter histories and for live A/B with FAST=0.
        const char *fast = std::getenv("B70_INK_Q8_ATTN_FAST");
        if ((!fast || *fast != '0') && qa.kv.ring9 && a.win == 1024 && a.nkvh == 8 && a.nr == NR_MAX &&
            a.nrows >= 16 && a.nrows <= 32 && nkmax > 512) {
            auto tiled = [&]<int WGS>() {
                using K = WideWinTiledQ8K<WGS>;
                const size_t ng = mul_ck((size_t)a.nrows, a.nkvh, who);
                ::b70::prof_emit(q.submit([&](sycl::handler &h) {
                    K k{qa, sycl::local_accessor<float, 1>(G * HD, h), sycl::local_accessor<float, 1>(G * WGS, h),
                        sycl::local_accessor<float, 1>(G * K::NB * HD, h), sycl::local_accessor<float, 1>(G * K::NS, h),
                        kd, qld, sld};
                    h.parallel_for(sycl::nd_range<1>(ng * WGS, WGS), k);
                }));
            };
            if (nkmax <= 640) return tiled.template operator()<640>();
            return tiled.template operator()<1024>();
        }
    }
#endif
    auto run = [&]<int CS, int WGS>() {
        auto go = [&]<bool R9>() {
            using K = WideWinQ8K<G, CS, WGS, R9>;
            const size_t ng = mul_ck((size_t)a.nrows * a.nkvh, CS, who);
            ::b70::prof_emit(q.submit([&](sycl::handler &h) {
                K k{qa, sycl::local_accessor<float, 1>(G * HD, h), sycl::local_accessor<float, 1>(G * WGS, h),
                    sycl::local_accessor<float, 1>(G * K::NB * K::CH, h), sycl::local_accessor<float, 1>(G * K::NS, h),
                    sycl::local_accessor<float, 1>(2 * G, h), kd, qld, sld};
                h.parallel_for(sycl::nd_range<1>(ng * WGS, WGS), k);
            }));
        };
        if (qa.kv.ring9) go.template operator()<true>();
        else go.template operator()<false>();
    };
    if constexpr (G <= 4) {
        if (nkmax <= 512) { if (a.nrows <= 2) run.template operator()<2, 512>(); else run.template operator()<1, 512>(); return; }
    }
    if (a.nrows <= 2) run.template operator()<2, 1024>(); else run.template operator()<1, 1024>();
}

// Wide full attention on a Q8 cache (a.h.win == 0): WideFlashPartQ8K + swa_relpe's WideFlashFoldK, the chunking of
// launch_wide_attn_full.
template <int G>
inline void launch_wide_attn_full_q8(sycl::queue &q, const WideAttnQ8Args &qa, const Workspace &ws, int max_pos) {
    using namespace detail;
    const char *who = "launch_wide_attn_full_q8";
    need(q.is_in_order(), who, "needs an in-order queue");
    check_wide_attn_q8(qa, G, max_pos, who);
    const sr::WideAttnArgs &a = qa.h;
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
                WideFlashPartQ8K<G, R9> k{qa, sycl::local_accessor<float, 1>((size_t)G * PVB, h),
                                          sycl::local_accessor<float, 1>((size_t)G * (PVB / SG), h),
                                          ws.part, ws.pml, nblk, b0, t_first, kd, qld};
                h.parallel_for(sycl::nd_range<1>(ng * HD, HD), k);
            }));
        };
        if (qa.kv.ring9) go.template operator()<true>();
        else go.template operator()<false>();
    };
    auto launch_fold = [&](int t_first, int ntk, int b0, int nblk, int from, int to) {
        ::b70::prof_emit(q.submit([&](sycl::handler &h) {
            sr::detail::WideFlashFoldK k{a, sycl::local_accessor<float, 1>(HD, h), sycl::local_accessor<float, 1>(HD, h),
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

// One-sequence prompt prep of a full layer (PrepK geometry, KT = 4, linear Q8 cache, no table restriction): Q / R / table
// as launch_prep, the K / V rows quantized into slot qa.slot at positions pos0 + t (Kx / Vx dumps honoured).
inline void launch_prep_full_q8(sycl::queue &q, const PrepFullQ8Args &qa) {
    using namespace detail;
    const char *who = "launch_prep_full_q8";
    const sr::PrepArgs &a = qa.p;
    need(a.ntok >= 1 && a.nh >= 1 && a.nkvh >= 1 && a.nh % a.nkvh == 0, who, "shape");
    need(a.q0 >= 0 && a.q0 < a.ntok, who, "q0");
    need(a.nr >= 1 && a.nr <= NR_MAX, who, "nr must be 1..16");
    need(a.ktaps == 4, who, "ktaps must be 4");
    need(a.Q && a.q_clip && a.Kr && a.Vr && a.k_conv && a.v_conv && a.R && a.Rc && a.rel_clip, who, "null tensor");
    need(a.st_in && a.st_out && a.st_in != a.st_out, who, "states (double buffer)");
    need(!a.full || (a.tau && a.dynK && a.dynV), who, "full layers need tau and dynamic taps");
    need(!a.st_tok || a.sst >= (size_t)2 * a.nkvh * HD * (size_t)(a.ktaps - 1), who, "st_tok stride");
    check_cache_q8(qa.kv, a.nkvh, who);
    need(!qa.kv.ring9, who, "full-layer prompt prep needs a linear cache");
    need(qa.slot >= 0, who, "slot");
    need(a.pos0 >= 0 && (int64_t)a.pos0 + a.ntok <= qa.kv.vld, who, "positions past the linear cache");
    const int kd = a.nkvh * HD;
    const int qld = a.q_ld > 0 ? a.q_ld : a.nh * HD, kvld = a.kv_ld > 0 ? a.kv_ld : kd, rld = a.r_ld > 0 ? a.r_ld : a.nh * a.nr;
    need(qld >= a.nh * HD && kvld >= kd && rld >= a.nh * a.nr, who, "row strides");
    const size_t nq = mul_ck((size_t)(a.ntok - a.q0), (size_t)a.nh, who), nk = mul_ck((size_t)a.ntok, (size_t)a.nkvh, who);
    const bool table = a.tab != nullptr;
    if (table) need(a.rel_bias && a.ext >= 128 && a.ext % 128 == 0, who, "table: ext must be a positive multiple of 128");
    const size_t nrows = nq + 2 * nk + (table ? 0 : nq);
    constexpr int TR = 8;
    const int nseg = table ? sr::bias_segments(a.ext, a.tab_live) : 0;
    const size_t nrwg = round_up(nrows, 8) / 8, ntwg = table ? mul_ck(round_up(nq, TR) / TR, (size_t)nseg, who) : 0;
    need(nrows < (size_t)std::numeric_limits<int>::max() / 2 && nrwg + ntwg < (size_t)std::numeric_limits<int>::max() / 128,
         who, "too many rows");
    PrepFullQ8K<4> k{{a, (int)nq, (int)nk, (int)nrows, (int)nrwg, nseg, qld, kvld, rld, kd}, qa.kv, qa.slot};
    ::b70::prof_emit(q.parallel_for(sycl::nd_range<1>((nrwg + ntwg) * 128, 128), k));
}

// One-sequence full attention on a linear Q8 cache (a.h.win == 0, flash definition), any step size: FlashTileQ8K for
// steps of >= tile_min_tok tokens with the fast bias form (128: launch_attn_full's measured switch), else FlashPartQ8K +
// swa_relpe's FlashFoldK with launch_attn_full's chunking.
template <int G>
inline void launch_attn_full_q8(sycl::queue &q, const AttnQ8Args &qa, const Workspace &ws, int tile_min_tok = 128) {
    using namespace detail;
    const char *who = "launch_attn_full_q8";
    const sr::AttnArgs &a = qa.h;
    need(q.is_in_order(), who, "queue must be in-order");
    need(a.ntok >= 1 && a.nkvh >= 1 && a.nh == a.nkvh * G, who, "nh must be nkvh * G");
    need(a.Q && a.sink && a.gate && a.out, who, "null tensor");
    need(a.win == 0, who, "win must be 0");
    check_cache_q8(qa.kv, a.nkvh, who);
    need(!qa.kv.ring9 && qa.slot >= 0, who, "full attention needs a linear cache");
    need(a.ext == 0 || a.tab || a.nr != NR_MAX || (aligned_to(a.rel_bias, 16) && aligned_to(a.Rc, 16)), who,
         "rel_bias and Rc must be 16-byte aligned");
    need(a.ext >= 0 && (a.ext == 0 || a.tab || (a.Rc && a.rel_bias && a.nr >= 1 && a.nr <= NR_MAX)), who, "bias source");
    need(a.pos0 >= 0 && (int64_t)a.pos0 + a.ntok <= qa.kv.vld &&
             (int64_t)a.pos0 + a.ntok + a.ext <= (int64_t)std::numeric_limits<int>::max() - 256,
         who, "positions");
    const int kd = a.nkvh * HD, qld = a.q_ld > 0 ? a.q_ld : a.nh * HD, sld = a.sink_ld > 0 ? a.sink_ld : a.nh;
    need(qld >= a.nh * HD && sld >= a.nh, who, "q_ld/sink_ld too small");
    if constexpr (sr::detail::MTF<G>() > 0) {
        if (a.ntok >= std::max(1, tile_min_tok) && rel_fast(a)) {
            constexpr int MT = sr::detail::MTF<G>();
            const size_t ng = mul_ck(((size_t)a.ntok + MT - 1) / MT, (size_t)a.nkvh, who);
            ::b70::prof_emit(q.submit([&](sycl::handler &h) {
                FlashTileQ8K<MT, G> k{qa, sycl::local_accessor<float, 1>((size_t)MT * G * PVB, h),
                                      sycl::local_accessor<float, 1>((size_t)3 * MT * G, h), kd, qld, sld};
                h.parallel_for(sycl::nd_range<1>(ng * HD, HD), k);
            }));
            return;
        }
    }
    const int pl = a.pos0 + a.ntok - 1, nball = pl / PVB + 1;
    const size_t rows_tok = (size_t)a.nh;
    need(ws.part && ws.pml && ws.part_rows_blocks >= rows_tok, who, "workspace parts too small");
    auto launch_part = [&](int t_first, int ntk, int b0, int nblk) {
        auto go = [&]<int NT>() {
            const size_t nrg = ((size_t)ntk + NT - 1) / NT, ng = mul_ck(mul_ck(nrg, (size_t)a.nkvh, who), (size_t)nblk, who);
            ::b70::prof_emit(q.submit([&](sycl::handler &h) {
                FlashPartQ8K<G, NT> k{qa, sycl::local_accessor<float, 1>((size_t)NT * G * PVB, h),
                                      sycl::local_accessor<float, 1>((size_t)NT * G * (PVB / SG), h),
                                      ws.part, ws.pml, nblk, b0, t_first, ntk, kd, qld};
                h.parallel_for(sycl::nd_range<1>(ng * HD, HD), k);
            }));
        };
        switch (ntk) {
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
            sr::detail::FlashFoldK k{a, sycl::local_accessor<float, 1>(HD, h), sycl::local_accessor<float, 1>(HD, h),
                                     sycl::local_accessor<float, 1>(HD, h), sycl::local_accessor<float, 1>(HD / SG, h),
                                     ws.part, ws.pml, ws.st, nblk, b0, t_first, from, to, sld};
            h.parallel_for(sycl::nd_range<1>(mul_ck((size_t)ntk * a.nh, HD, who), HD), k);
        }));
    };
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
    need(bcap_group >= 128, who, "workspace parts too small for a 128-block chunk");
    need(ws.st && ws.st_rows >= group_rows_tok, who, "workspace fold state too small");
    for (int t = 0; t < a.ntok; t += tgroup) {
        const int n = std::min(tgroup, a.ntok - t);
        const int nbt = (a.pos0 + t + n - 1) / PVB + 1;
        for (int b0 = 0; b0 < nbt; b0 += (int)bcap_group) {
            const int nblk = (int)std::min<size_t>(bcap_group, (size_t)(nbt - b0));
            launch_part(t, n, b0, nblk);
            launch_fold(t, n, b0, nblk, b0 > 0, b0 + nblk < nbt);
        }
    }
}

namespace detail {
inline void check_stage(const CacheView &s, int lo, int hi, const char *who) {
    need(s.K && s.Vt && s.vld >= SG && s.vld % SG == 0, who, "stage geometry");
    need(aligned_to(s.K, 32) && aligned_to(s.Vt, 32), who, "stage must be 32-byte aligned");
    need(s.map != CacheMap::mask || (s.vld & (s.vld - 1)) == 0, who, "mask stages need a power-of-two vld");
    need(s.map != CacheMap::ring9 || s.vld == RING9, who, "ring9 stages have vld RING9");
    need(s.map != CacheMap::linear || hi <= s.vld, who, "linear stage too short");
    need(hi - lo <= s.vld, who, "the span does not fit the stage");
}
template <int MODE>
inline void launch_xfer(sycl::queue &q, const WideCacheQ8 &kv, int slot, int nkvh, const CacheView &stage, const PackQ8 &pk,
                        int lo, int hi, const char *who) {
    need(q.is_in_order(), who, "needs an in-order queue");
    need(nkvh >= 1 && slot >= 0 && lo >= 0 && hi >= lo, who, "shape or span");
    if (hi == lo) return;
    check_cache_q8(kv, nkvh, who);
    need(kv.ring9 ? hi - lo <= RING9 : hi <= kv.vld, who, "the span does not fit the Q8 cache");
    const int g0 = lo & ~(SG - 1), ng = (hi - 1 - g0) / SG + 1;
    XferQ8K<MODE> k{kv, slot, nkvh, nkvh * HD, lo, hi, g0, stage, pk, {}};
    const size_t items = mul_ck(mul_ck((size_t)ng, (size_t)nkvh, who), HD, who);
    ::b70::prof_emit(q.submit([&](sycl::handler &h) {
        k.red = sycl::local_accessor<float, 1>(MODE == X_COMMIT ? (HD / SG + 1) * 2 * SG : 1, h);
        h.parallel_for(sycl::nd_range<1>(items, HD), k);
    }));
}
} // namespace detail

// Positions [lo, hi) of slot `slot` from the Q8 cache into an FP16 staging cache (map / vld of `stage`, normally the
// power-of-two mask ring the one-sequence prompt kernels run on): stage = half(float(q) * scale).
inline void launch_cache_gather_q8_to_f16(sycl::queue &q, const WideCacheQ8 &kv, int slot, int nkvh, const CacheView &stage,
                                          int lo, int hi) {
    const char *who = "launch_cache_gather_q8_to_f16";
    detail::check_stage(stage, lo, hi, who);
    detail::launch_xfer<detail::X_GATHER>(q, kv, slot, nkvh, stage, PackQ8{}, lo, hi, who);
}
// Positions [lo, hi) of an FP16 staging cache quantized (the Q8 rule) into slot `slot` of the Q8 cache.
inline void launch_cache_commit_f16_to_q8(sycl::queue &q, const CacheView &stage, const WideCacheQ8 &kv, int slot, int nkvh,
                                          int lo, int hi) {
    const char *who = "launch_cache_commit_f16_to_q8";
    detail::check_stage(stage, lo, hi, who);
    detail::launch_xfer<detail::X_COMMIT>(q, kv, slot, nkvh, stage, PackQ8{}, lo, hi, who);
}
// Positions [p0, p0 + n) of slot `slot` copied bit for bit to / from contiguous position-major scratch (pack_view).
inline void launch_pack_kv_q8(sycl::queue &q, const WideCacheQ8 &kv, int slot, int nkvh, const PackQ8 &dst, int p0, int n) {
    const char *who = "launch_pack_kv_q8";
    detail::need(dst.K_q8 && dst.K_sc && dst.Vt_q8 && dst.V_sc, who, "null scratch");
    detail::launch_xfer<detail::X_PACK>(q, kv, slot, nkvh, CacheView{}, dst, p0, p0 + n, who);
}
inline void launch_unpack_kv_q8(sycl::queue &q, const PackQ8 &src, const WideCacheQ8 &kv, int slot, int nkvh, int p0, int n) {
    const char *who = "launch_unpack_kv_q8";
    detail::need(src.K_q8 && src.K_sc && src.Vt_q8 && src.V_sc, who, "null scratch");
    detail::launch_xfer<detail::X_UNPACK>(q, kv, slot, nkvh, CacheView{}, src, p0, p0 + n, who);
}

#undef B70_SWA_Q8_PROPS

} // namespace b70::swa_relpe_q8
