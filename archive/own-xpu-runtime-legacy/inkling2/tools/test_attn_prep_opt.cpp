// Host-only ASan/UBSan checks for src/attn_prep_opt.hpp (R13 attn_prep relative-bias study arms). Nothing runs on a card.
// Build from inkling2, twice (FMA and -DINK_NO_FMA):
//   g++ -std=c++20 -O2 -g -Wall -Wextra -Werror -ffp-contract=off -fsanitize=address,undefined -fno-sanitize-recover=all
//       tools/test_attn_prep_opt.cpp -o /tmp/test_attn_prep_opt && /tmp/test_attn_prep_opt
//   g++ ... -DINK_NO_FMA tools/test_attn_prep_opt.cpp -o /tmp/test_attn_prep_opt_nofma && /tmp/test_attn_prep_opt_nofma
// The plan maps are the header's own (-DINK_APO_HOST_ONLY: geo_err, nseg, prod_layout, dc_plan / dc_work, rt_plan /
// rt_slot / rt_tile / tile_dist). The kernels' loops are mirrored on the host with a sub-group model (16 lanes, the
// xor butterfly of gemv.hpp sg_sum lane by lane, wg_sum's lane-0 partials added from 0.0f), so a difference can only
// come from an index, an order, a lane, a missed or an extra write. Checks:
//  1. geometry: geo_err's refusals; every plan's work-groups cover each Q / K / V row once, each Rc row once (one
//     writer: segment 0, sub-group 0) and each table entry (row, distance < nseg x 128) once, never a distance past the
//     live segments; tile_dist is a bijection of a segment's 128 distances; rt_slot / dc_work stay in range. Steps of
//     1-40, 64, 512 and 3,127 tokens, extents 128 / 256 / 1,024, tab_live 0 .. 5,000, no table, D 1-9, TR 1-24, S 1-9,
//     both row kinds and both grid orders.
//  2. arithmetic: production attn_prep (fused.hpp, modelled work-group by work-group) against arm A (D 1-8), arm B and
//     arm C (TR 1-24 x S 1-3, both grid orders): Q, Kx / Vx (when stored), the FP16 K / V cache words, the convolution
//     states (st_out, st_tok, SeqRow states), Rc and the whole table buffer as 32-bit / 16-bit words, red zones
//     included, each arm with its own poison; the table past the live segments still each arm's poison; every word
//     production writes counted against the layout. Single-sequence steps (full and windowed, wrapped ring slots,
//     transposed and row V caches, st_tok), SeqRow steps of 16 and 32 rows (wide c = 16 / 32), partial tables (1 and 3
//     segments), no table, and crafted words (signed zeros, subnormals, one-ulp neighbours, FP16 midpoints, clipped and
//     unclipped rows, Inf / NaN witnesses).
//  3. sensitivity: a mirror that adds the 16 terms in descending order, one that takes each lane's own butterfly sum
//     instead of lane 0's (two NaN payloads in one V row), and an over-covering segment group must each be caught.
#define INK_APO_HOST_ONLY 1
#include "../src/attn_prep_opt.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

namespace {
using u16 = std::uint16_t;
using u32 = std::uint32_t;
using namespace ink::apo;
int fails = 0;
long long words = 0, configs = 0;
#define CHECK(c, ...) do { if (!(c)) { ++fails; std::printf("FAIL %s:%d: ", __FILE__, __LINE__); std::printf(__VA_ARGS__); std::printf("\n"); } } while (0)
template <class F> bool throws(F f) {
    try { f(); } catch (const std::exception &) { return true; }
    return false;
}
float bf(u32 u) { return std::bit_cast<float>(u); }

// ---- the device arithmetic, operation by operation ----
float mac(float acc, float a, float b) {
#ifdef INK_NO_FMA
    const float p = a * b;
    return acc + p;
#else
    return std::fma(a, b, acc);
#endif
}
float clampf(float x, float lo, float hi) { return std::fmin(std::fmax(x, lo), hi); } // sycl::clamp's definition
u16 to_half(float x) { return std::bit_cast<u16>(static_cast<_Float16>(x)); }        // sycl::half(float): RNE
// gemv.hpp sg_sum, every lane: v += permute_group_by_xor(sg, v, o) for o = 8, 4, 2, 1 (own value first)
void butterfly(const float *in, float *out) {
    float v[LN];
    std::copy_n(in, LN, v);
    for (int o = LN / 2; o > 0; o >>= 1) {
        float nx[LN];
        for (int l = 0; l < LN; ++l) nx[l] = v[l] + v[l ^ o];
        std::copy_n(nx, LN, v);
    }
    std::copy_n(v, LN, out);
}
// ops::wg_sum<128>: lane 0 of each sub-group's butterfly into slm[k], t = 0.0f, t += slm[k] for k = 0..7
float wg_sum128(const float *v) {
    float t = 0.0f;
    for (int k = 0; k < NSGW; ++k) {
        float o[LN];
        butterfly(v + LN * k, o);
        t += o[0];
    }
    return t;
}

// ---- host mirrors of fz::SeqRow / fz::PrepArgs (FP16 caches as 16-bit words) ----
struct HRow { const float *st_in; float *st_out; u16 *Kc, *Vc; const float *tau; int pos, pad; };
struct HA {
    int ntok = 0, pos0 = 0, nh = 0, nkvh = 0, hd = 0, nr = 0, ext = 0;
    bool full = false;
    const float *tau = nullptr;
    float *Q = nullptr; const float *q_clip = nullptr; float qk_clip = 0;
    const float *Kr = nullptr, *Vr = nullptr, *dynK = nullptr, *dynV = nullptr, *k_conv = nullptr, *v_conv = nullptr;
    const float *st_in = nullptr; float *st_out = nullptr;
    float *st_tok = nullptr; std::size_t sst = 0;
    float *Kx = nullptr, *Vx = nullptr;
    u16 *Kc = nullptr, *Vc = nullptr;
    int vld = 0, km = 0x7fffffff;
    float eps = 0, kv_scale = 0;
    const float *R = nullptr; float *Rc = nullptr; const float *rel_clip = nullptr; float rel_clip_thr = 0;
    const float *rel_bias = nullptr; float *tab = nullptr;
    int tab_live = 0;
    const HRow *mr = nullptr;
};
Geo geo_of(const HA &a) {
    Geo g;
    g.ntok = a.ntok; g.nh = a.nh; g.nkvh = a.nkvh; g.hd = a.hd; g.nr = a.nr; g.ext = a.ext; g.tab_live = a.tab_live;
    g.tab = a.tab != nullptr;
    return g;
}
float tau_of(const HA &a, int t) { return a.mr ? *a.mr[t].tau : a.tau[t]; }

// fused.hpp conv_win / conv_out / conv_save
void conv_win(const float *x, int C, const float *st, int off, int c, int t, float *win) {
    for (int i = 0; i < 4; ++i) {
        int tt = t - 3 + i;
        win[i] = tt >= 0 ? x[(std::size_t)tt * C + c] : st[(std::size_t)(off + c) * 3 + (3 + tt)];
    }
}
float conv_out(const float *win, const float *w, int c, const float *dt, float scale) {
    float s = 0.0f;
    for (int i = 0; i < 4; ++i) s = mac(s, win[i], w[c * 4 + i]);
    if (dt)
        for (int lag = 0; lag < 4; ++lag) s = s + win[3 - lag] * dt[lag];
    return (win[3] + s) * scale;
}
void conv_save(float *st, int off, int c, const float *win) {
    for (int k = 0; k < 3; ++k) st[(std::size_t)(off + c) * 3 + k] = win[1 + k];
}

// one K / V row's channel inputs, shared by the work-group and the sub-group models
struct KvRow { bool isv; int t, hh, off; const HRow *sr; float win[WG][4], v[WG]; };
void kv_inputs(const HA &a, int g, KvRow &r) {
    const int hd = a.hd, kd = a.nkvh * a.hd, nk = a.ntok * a.nkvh;
    r.isv = g >= nk;
    if (r.isv) g -= nk;
    r.t = g / a.nkvh; r.hh = g % a.nkvh; r.off = r.isv ? kd : 0;
    const float *xr = r.isv ? a.Vr : a.Kr;
    const float *dyn = a.full ? (r.isv ? a.dynV : a.dynK) : nullptr;
    r.sr = a.mr ? a.mr + r.t : nullptr;
    for (int l = 0; l < WG; ++l) {
        const int c = r.hh * hd + l;
        if (r.sr) conv_win(xr + (std::size_t)r.t * kd, kd, r.sr->st_in, r.off, c, 0, r.win[l]);
        else conv_win(xr, kd, a.st_in, r.off, c, r.t, r.win[l]);
        r.v[l] = conv_out(r.win[l], r.isv ? a.v_conv : a.k_conv, c,
                          dyn ? dyn + (std::size_t)r.t * a.nkvh * 4 + r.hh * 4 : nullptr, a.kv_scale);
    }
}
// the stores of one K / V row, channel l with its total tot[l]
void kv_stores(const HA &a, const KvRow &r, const float *tot) {
    const int hd = a.hd, kd = a.nkvh * a.hd;
    for (int l = 0; l < WG; ++l) {
        const int c = r.hh * hd + l;
        float x;
        if (!r.isv) {
            float norm = std::sqrt(tot[l]) * 1.0f + 1e-6f;
            float f = clampf(a.qk_clip / norm, 0.0f, 1.0f);
            x = r.v[l] * f;
        } else {
            float scale = 1.0f / std::sqrt(tot[l] / hd + a.eps);
            x = r.v[l] * scale;
        }
        float *xs = r.isv ? a.Vx : a.Kx;
        if (xs) xs[(std::size_t)r.t * kd + c] = x;
        const int slot = (r.sr ? r.sr->pos : a.pos0 + r.t) & a.km;
        u16 *Kc = r.sr ? r.sr->Kc : a.Kc, *Vc = r.sr ? r.sr->Vc : a.Vc;
        if (r.isv && a.vld > 0) Vc[(std::size_t)c * a.vld + slot] = to_half(x);
        else (r.isv ? Vc : Kc)[(std::size_t)slot * kd + c] = to_half(x);
        if (r.sr) conv_save(r.sr->st_out, r.off, c, r.win[l]);
        else if (r.t == a.ntok - 1) conv_save(a.st_out, r.off, c, r.win[l]);
        else if (a.st_tok) conv_save(a.st_tok + (std::size_t)r.t * a.sst, r.off, c, r.win[l]);
    }
}
// Q / K / V row g in [0, nq + 2 nk) as one 128-thread work-group (fused.hpp attn_prep, apo::qkv_wg)
void qkv_wg_model(const HA &a, int g) {
    const int hd = a.hd, nq = a.ntok * a.nh;
    if (g < nq) {
        const int t = g / a.nh, hh = g % a.nh;
        float *row = a.Q + (std::size_t)g * hd;
        float v[WG], sq[WG];
        for (int l = 0; l < WG; ++l) { v[l] = row[l] * a.q_clip[(std::size_t)hh * hd + l]; sq[l] = v[l] * v[l]; }
        const float norm = std::sqrt(wg_sum128(sq)) * 1.0f + 1e-6f;
        const float f = clampf(a.qk_clip / norm, 0.0f, 1.0f);
        for (int l = 0; l < WG; ++l) {
            float x = v[l] * f;
            if (a.full) x = x * tau_of(a, t);
            row[l] = x;
        }
        return;
    }
    static thread_local KvRow r;
    kv_inputs(a, g - nq, r);
    float sq[WG], tot[WG];
    for (int l = 0; l < WG; ++l) sq[l] = r.v[l] * r.v[l];
    const float s = wg_sum128(sq);
    std::fill_n(tot, WG, s);
    kv_stores(a, r, tot);
}
// the same row as one sub-group (apo::qkv_sg: lane l holds channels l + 16 k); own_lane: each lane's own butterfly
// sums instead of lane 0's (attn_prep_sg's form; sensitivity only)
void qkv_sg_model(const HA &a, int g, bool own_lane = false) {
    const int hd = a.hd, nq = a.ntok * a.nh;
    auto partial_sums = [&](const float *sq, float *tot) { // sq[channel]; tot[channel] for channel l + 16 k
        float lanes[LN];
        std::fill_n(lanes, LN, 0.0f);
        for (int k = 0; k < NSGW; ++k) {
            float o[LN];
            butterfly(sq + LN * k, o);
            for (int l = 0; l < LN; ++l) lanes[l] += own_lane ? o[l] : o[0];
        }
        for (int k = 0; k < NSGW; ++k)
            for (int l = 0; l < LN; ++l) tot[LN * k + l] = lanes[l];
    };
    if (g < nq) {
        const int t = g / a.nh, hh = g % a.nh;
        float *row = a.Q + (std::size_t)g * hd;
        float v[WG], sq[WG], tot[WG];
        for (int l = 0; l < WG; ++l) { v[l] = row[l] * a.q_clip[(std::size_t)hh * hd + l]; sq[l] = v[l] * v[l]; }
        partial_sums(sq, tot);
        for (int l = 0; l < WG; ++l) {
            const float norm = std::sqrt(tot[l]) * 1.0f + 1e-6f;
            const float f = clampf(a.qk_clip / norm, 0.0f, 1.0f);
            float x = v[l] * f;
            if (a.full) x = x * tau_of(a, t);
            row[l] = x;
        }
        return;
    }
    static thread_local KvRow r;
    kv_inputs(a, g - nq, r);
    float sq[WG], tot[WG];
    for (int l = 0; l < WG; ++l) sq[l] = r.v[l] * r.v[l];
    partial_sums(sq, tot);
    kv_stores(a, r, tot);
}

// an R row's clip: production's work-group form (v of lanes 0..15 in sub-group 0, zeros elsewhere: wg_sum)
void r_clip_wg(const HA &a, int g, float *x) {
    const int t = g / a.nh, hh = g % a.nh;
    float v[WG], sq[WG];
    for (int l = 0; l < WG; ++l) {
        v[l] = l < a.nr ? a.R[(std::size_t)g * a.nr + l] * a.rel_clip[(std::size_t)hh * a.nr + l] : 0.0f;
        sq[l] = v[l] * v[l];
    }
    const float norm = std::sqrt(wg_sum128(sq)) * 1.0f + 1e-6f;
    const float f = clampf(a.rel_clip_thr / norm, 0.0f, 1.0f);
    for (int l = 0; l < a.nr; ++l) {
        float y = v[l] * f;
        if (a.full) y = y * tau_of(a, t);
        x[l] = y;
    }
}
// the sub-group form (apo::bias_tile): tot = 0, += lane 0's butterfly, then 7 x += 0.0f
void r_clip_sg(const HA &a, int g, float *x) {
    const int t = g / a.nh, hh = g % a.nh;
    float v[LN], sq[LN], o[LN];
    for (int l = 0; l < LN; ++l) { v[l] = a.R[(std::size_t)g * LN + l] * a.rel_clip[(std::size_t)hh * LN + l]; sq[l] = v[l] * v[l]; }
    butterfly(sq, o);
    float tot = 0.0f;
    tot += o[0];
    for (int k = 1; k < NSGW; ++k) tot += 0.0f;
    const float norm = std::sqrt(tot) * 1.0f + 1e-6f;
    const float f = clampf(a.rel_clip_thr / norm, 0.0f, 1.0f);
    for (int l = 0; l < LN; ++l) {
        float y = v[l] * f;
        if (a.full) y = y * tau_of(a, t);
        x[l] = y;
    }
}
// one table entry; desc: the terms in descending order (sensitivity only)
float bias_entry(const HA &a, int dd, const float *rc, bool desc = false) {
    const float *b = a.rel_bias + (std::size_t)dd * a.nr;
    float s = 0.0f;
    if (desc) for (int i = a.nr - 1; i >= 0; --i) s = mac(s, b[i], rc[i]);
    else for (int i = 0; i < a.nr; ++i) s = mac(s, b[i], rc[i]);
    return s;
}

// ---- the launches ----
void prod_model(const HA &a) { // fused.hpp attn_prep
    const ProdLayout p = prod_layout(geo_of(a));
    for (int g = 0; g < p.ngroups; ++g) {
        if (g < p.nq + 2 * p.nk) { qkv_wg_model(a, g); continue; }
        int gb = g - p.nq - 2 * p.nk;
        const int ch = gb % p.nch, row = gb / p.nch;
        float x[LN];
        r_clip_wg(a, row, x);
        if (ch == 0) std::copy_n(x, a.nr, a.Rc + (std::size_t)row * a.nr);
        if (!a.tab) continue;
        for (int l = 0; l < WG; ++l) {
            const int dd = ch * WG + l;
            a.tab[(std::size_t)row * a.ext + dd] = bias_entry(a, dd, x);
        }
    }
}
void dc_model(const HA &a, int D) { // apo::attn_prep_dc
    const DcPlan p = dc_plan(geo_of(a), D);
    for (int g = 0; g < p.ngroups; ++g) {
        if (g < p.nq + 2 * p.nk) { qkv_wg_model(a, g); continue; }
        const DcWork w = dc_work(p, g - p.nq - 2 * p.nk);
        float x[LN];
        r_clip_wg(a, w.row, x);
        if (w.seg0 == 0) std::copy_n(x, LN, a.Rc + (std::size_t)w.row * LN);
        if (!a.tab) continue;
        for (int seg = w.seg0; seg < w.seg1; ++seg)
            for (int l = 0; l < WG; ++l) {
                const int dd = seg * WG + l;
                a.tab[(std::size_t)w.row * a.ext + dd] = bias_entry(a, dd, x);
            }
    }
}
struct RtMut { bool desc = false, own_lane = false, over = false; }; // sensitivity mutations
void rt_model(const HA &a, int TR, int S, bool sgr, bool bias_first, RtMut m = {}) { // apo::attn_prep_tiles
    const RtPlan p = rt_plan(geo_of(a), TR, S, sgr, bias_first);
    for (int wg = 0; wg < p.ngroups; ++wg) {
        const Slot sl = rt_slot(p, wg);
        if (sl.kind == SLOT_ROW_WG) { qkv_wg_model(a, sl.idx); continue; }
        if (sl.kind == SLOT_ROW_SG) {
            for (int s = 0; s < NSGW; ++s) {
                const int row = sl.idx * NSGW + s;
                if (row < p.nq + 2 * p.nk) qkv_sg_model(a, row, m.own_lane);
            }
            continue;
        }
        Tile w = rt_tile(p, sl.idx);
        if (m.over) w.seg1 = w.seg0 + S; // an unclamped segment group (must be caught)
        const bool tab = a.tab != nullptr;
        for (int s = 0; s < NSGW; ++s) {
            std::vector<float> rv((std::size_t)TR * LN, 0.0f);
            for (int r = 0; r < TR && w.g0 + r < w.g1; ++r) {
                if (!rc_clips(tab, r, s)) continue;
                r_clip_sg(a, w.g0 + r, &rv[(std::size_t)r * LN]);
                if (rc_writer(w, tab, r, s)) std::copy_n(&rv[(std::size_t)r * LN], LN, a.Rc + (std::size_t)(w.g0 + r) * LN);
            }
            if (!a.tab) continue;
            for (int seg = w.seg0; seg < w.seg1; ++seg)
                for (int ln = 0; ln < LN; ++ln) {
                    const int dd = tile_dist(seg, s, ln);
                    if ((std::size_t)dd >= (std::size_t)a.ext) { CHECK(m.over, "tile distance %d past the extent", dd); continue; }
                    for (int r = 0; r < TR && w.g0 + r < w.g1; ++r)
                        a.tab[(std::size_t)(w.g0 + r) * a.ext + dd] = bias_entry(a, dd, &rv[(std::size_t)r * LN], m.desc);
                }
        }
    }
}

// ---- 1. geometry ----
void test_geometry() {
    {
        Geo g{1, 24, 8, 128, 16, 1024, 0, true};
        CHECK(!geo_err(g), "the model's shape refused");
        Geo b = g; b.hd = 64; CHECK(geo_err(b), "head dim 64 accepted");
        b = g; b.nr = 8; CHECK(geo_err(b), "nr 8 accepted");
        b = g; b.ext = 1000; CHECK(geo_err(b), "extent 1000 accepted");
        b = g; b.ext = 0; CHECK(geo_err(b), "extent 0 accepted");
        b = g; b.ntok = 0; CHECK(geo_err(b), "empty step accepted");
        CHECK(throws([&] { dc_plan(g, 0); }), "D 0 accepted");
        CHECK(throws([&] { rt_plan(g, 0, 1, true, true); }), "TR 0 accepted");
        CHECK(throws([&] { rt_plan(g, TR_MAX + 1, 1, true, true); }), "TR 25 accepted");
        CHECK(throws([&] { rt_plan(g, 8, 0, true, true); }), "S 0 accepted");
        for (int seg = 0; seg < 8; ++seg) {
            std::vector<int> seen(WG, 0);
            for (int s = 0; s < NSGW; ++s)
                for (int ln = 0; ln < LN; ++ln) {
                    const int d = tile_dist(seg, s, ln) - seg * WG;
                    CHECK(d >= 0 && d < WG, "tile_dist out of its segment");
                    if (d >= 0 && d < WG) ++seen[d];
                }
            CHECK(std::all_of(seen.begin(), seen.end(), [](int c) { return c == 1; }), "tile_dist not a bijection of segment %d", seg);
        }
        // the live segments (live_plan.hpp bias_segs through nseg)
        Geo t = g;
        for (auto [live, want] : {std::pair{0, 8}, {1, 1}, {66, 1}, {128, 1}, {129, 2}, {300, 3}, {1023, 8}, {1024, 8}, {5000, 8}, {-1, 8}}) {
            t.tab_live = live;
            CHECK(nseg(t) == want, "nseg(live %d) = %d, want %d", live, nseg(t), want);
        }
        t.tab = false;
        CHECK(nseg(t) == 1, "no table: nseg != 1");
    }
    const std::vector<int> toks = {1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 24, 31, 32, 33, 40, 64, 512, 3127};
    for (int ntok : toks)
        for (int ext : {128, 256, 1024})
            for (int live : {0, 1, 66, 127, 128, 129, 300, 1023, 1024, 5000})
                for (bool tab : {true, false}) {
                    if (!tab && live) continue;
                    if (ntok >= 512 && !(ext == 1024 && (live == 0 || live == 300))) continue;
                    const Geo g{ntok, 24, 8, 128, 16, ext, live, tab};
                    const int nq = ntok * 24, nk = ntok * 8, nch = nseg(g);
                    CHECK(nch >= 1 && nch * WG <= ext, "nseg %d for extent %d", nch, ext);
                    // production layout: what every arm must reproduce
                    const ProdLayout pl = prod_layout(g);
                    CHECK(pl.nq == nq && pl.nk == nk && pl.nch == nch && pl.ngroups == nq + 2 * nk + nq * nch, "prod_layout");
                    // arm A
                    for (int D = 1; D <= 9; ++D) {
                        ++configs;
                        const DcPlan p = dc_plan(g, D);
                        CHECK(p.ngroups == nq + 2 * nk + p.nbias && p.nbias == nq * ((nch + D - 1) / D), "dc_plan sizes");
                        std::vector<unsigned char> cov((std::size_t)nq * nch, 0), rc(nq, 0);
                        for (int gb = 0; gb < p.nbias; ++gb) {
                            const DcWork w = dc_work(p, gb);
                            const bool ok = w.row >= 0 && w.row < nq && w.seg0 >= 0 && w.seg0 < w.seg1 && w.seg1 <= nch && w.seg1 - w.seg0 <= D;
                            CHECK(ok, "dc_work %d: row %d segs [%d, %d)", gb, w.row, w.seg0, w.seg1);
                            if (!ok) break;
                            for (int s = w.seg0; s < w.seg1; ++s) ++cov[(std::size_t)w.row * nch + s];
                            if (w.seg0 == 0) ++rc[w.row];
                        }
                        CHECK(std::all_of(cov.begin(), cov.end(), [](unsigned char c) { return c == 1; }), "dc coverage ntok %d ext %d live %d D %d", ntok, ext, live, D);
                        CHECK(std::all_of(rc.begin(), rc.end(), [](unsigned char c) { return c == 1; }), "dc Rc writers ntok %d D %d", ntok, D);
                    }
                    // arms B / C
                    for (int TR : {1, 2, 3, 4, 5, 8, 16, 24})
                        for (int S : {1, 2, 3, 4, 8, 9})
                            for (bool sgr : {false, true})
                                for (bool bfirst : {false, true}) {
                                    if (ntok >= 64 && (S > 2 || TR % 4)) continue;
                                    ++configs;
                                    const RtPlan p = rt_plan(g, TR, S, sgr, bfirst);
                                    CHECK(p.nbias == ((nq + TR - 1) / TR) * ((nch + S - 1) / S), "rt nbias");
                                    std::vector<unsigned char> cov((std::size_t)nq * nch, 0), rc(nq, 0), rows((std::size_t)nq + 2 * nk, 0);
                                    bool ok = true;
                                    for (int wg = 0; wg < p.ngroups && ok; ++wg) {
                                        const Slot sl = rt_slot(p, wg);
                                        if (sl.kind == SLOT_BIAS) {
                                            const Tile w = rt_tile(p, sl.idx);
                                            ok = sl.idx >= 0 && sl.idx < p.nbias && w.g0 >= 0 && w.g0 < w.g1 && w.g1 <= nq && w.g1 - w.g0 <= TR &&
                                                 w.seg0 >= 0 && w.seg0 < w.seg1 && w.seg1 <= nch && w.seg1 - w.seg0 <= S;
                                            CHECK(ok, "rt_tile %d rows [%d, %d) segs [%d, %d)", sl.idx, w.g0, w.g1, w.seg0, w.seg1);
                                            for (int r = w.g0; ok && r < w.g1; ++r) {
                                                for (int s = w.seg0; s < w.seg1; ++s) ++cov[(std::size_t)r * nch + s];
                                                for (int s = 0; s < NSGW; ++s) { // the writer must also clip the row
                                                    const bool wr = rc_writer(w, tab, r - w.g0, s);
                                                    if (wr) ++rc[r];
                                                    if (wr && !rc_clips(tab, r - w.g0, s)) { ok = false; CHECK(false, "Rc writer does not clip"); }
                                                }
                                            }
                                        } else {
                                            ok = sl.kind == (sgr ? SLOT_ROW_SG : SLOT_ROW_WG) && sl.idx >= 0 && sl.idx < p.nrow;
                                            CHECK(ok, "rt_slot %d: kind %d idx %d", wg, sl.kind, sl.idx);
                                            if (!ok) break;
                                            if (sgr)
                                                for (int s = 0; s < NSGW; ++s) {
                                                    const int r = sl.idx * NSGW + s;
                                                    if (r < nq + 2 * nk) ++rows[r];
                                                }
                                            else ++rows[sl.idx];
                                        }
                                        // grid order: bias first puts every tile before every row work-group
                                        if (bfirst) CHECK((wg < p.nbias) == (sl.kind == SLOT_BIAS), "bias-first order");
                                        else CHECK((wg >= p.nrow) == (sl.kind == SLOT_BIAS), "rows-first order");
                                    }
                                    CHECK(std::all_of(cov.begin(), cov.end(), [](unsigned char c) { return c == 1; }),
                                          "rt coverage ntok %d ext %d live %d tab %d TR %d S %d", ntok, ext, live, tab, TR, S);
                                    CHECK(std::all_of(rc.begin(), rc.end(), [](unsigned char c) { return c == 1; }), "rt Rc writers");
                                    CHECK(std::all_of(rows.begin(), rows.end(), [](unsigned char c) { return c == 1; }), "rt Q/K/V rows");
                                }
                }
}

// ---- 2. arithmetic ----
constexpr std::size_t GZ = 64; // red-zone words on each side
constexpr u32 POISON32[] = {0x7fc5a17eu, 0xff8b39d7u, 0x7fa1c3e5u, 0xffd2b4a9u, 0x7f9e6d1bu, 0xffb7e3c1u, 0x7fe3a5b7u};
constexpr u16 POISON16[] = {0x7d6cu, 0xfd3bu, 0x7e9au, 0xfe5du, 0x7c3fu, 0xfc77u, 0x7f11u};
constexpr int NPOISON = 7;

float crafted(std::size_t i, u32 salt, float scale) {
    switch ((i * 7u + salt) % 53u) {
    case 0: return 0.0f;
    case 1: return -0.0f;
    case 2: return bf(0x00000001u);
    case 3: return bf(0x80000001u);
    case 4: return bf(0x007fffffu);
    case 5: return bf(0x3f7fffffu);
    case 6: return bf(0x3f800001u);
    case 7: return bf(0x3f801000u); // FP16 midpoints and their binary32 neighbours
    case 8: return bf(0xbf803000u);
    case 9: return bf(0x3f800fffu);
    case 10: return bf(0xbf801001u);
    default: break;
    }
    u32 x = (u32)i * 0x9e3779b9u + salt * 0x85ebca6bu;
    x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
    return (float)((int)(x % 40001u) - 20000) / 20000.0f * scale;
}
std::vector<float> gen(std::size_t n, u32 salt, float scale, bool positive = false) {
    std::vector<float> v(n);
    for (std::size_t i = 0; i < n; ++i) {
        float x = crafted(i, salt, scale);
        if (positive) x = 0.25f + std::fabs(x);
        v[i] = x;
    }
    return v;
}
// rows of `w` values scaled per row (some rows far over their clip, some far under)
void row_scale(std::vector<float> &v, int w, u32 salt) {
    static const float sc[] = {0.03f, 0.4f, 1.0f, 3.0f, 12.0f, 60.0f};
    for (std::size_t r = 0; r * w < v.size(); ++r)
        for (int i = 0; i < w; ++i) v[r * w + i] *= sc[(r * 5 + salt) % 6];
}

template <class T> struct GBuf { // a red-zoned output buffer of n words
    std::vector<T> v; std::size_t n = 0;
    void init(std::size_t n_, T poison) { n = n_; v.assign(n + 2 * GZ, poison); }
    T *p() { return v.data() + GZ; }
};
struct Inputs {
    int ntok, nh = 24, nkvh = 8, ext; bool full;
    std::vector<float> Q, qclip, Kr, Vr, dynK, dynV, kconv, vconv, stin, tau, R, rclip, rbias;
    std::vector<std::vector<float>> seq_stin, seq_tau; // SeqRow steps
};
struct Outs {
    GBuf<float> Q, Kx, Vx, st, stok, Rc, tab;
    GBuf<u16> Kc, Vc;
    std::vector<GBuf<float>> sst;
    std::vector<GBuf<u16>> sK, sV;
    std::vector<HRow> rows;
};
struct Case {
    std::string name;
    int ntok = 1, pos0 = 0, ext = 1024, km = 0x7fffffff, vld_mode = 1, tab_live = -1; // -1: bias_live_dist
    bool full = false, mr = false, tab = true, stok = false, kx = false, nan = false;
    int seq_cap = 0; // SeqRow caches: slots per sequence (km + 1)
};

Inputs make_inputs(const Case &c, u32 salt) {
    Inputs in;
    in.ntok = c.ntok; in.ext = c.ext; in.full = c.full;
    const int kd = in.nkvh * 128;
    in.Q = gen((std::size_t)c.ntok * in.nh * 128, salt + 1, 3.0f); row_scale(in.Q, 128, salt);
    in.qclip = gen((std::size_t)in.nh * 128, salt + 2, 1.0f, true);
    in.Kr = gen((std::size_t)c.ntok * kd, salt + 3, 2.0f); row_scale(in.Kr, 128, salt + 1);
    in.Vr = gen((std::size_t)c.ntok * kd, salt + 4, 2.0f); row_scale(in.Vr, 128, salt + 2);
    in.dynK = gen((std::size_t)c.ntok * in.nkvh * 4, salt + 5, 0.3f);
    in.dynV = gen((std::size_t)c.ntok * in.nkvh * 4, salt + 6, 0.3f);
    in.kconv = gen((std::size_t)kd * 4, salt + 7, 0.5f);
    in.vconv = gen((std::size_t)kd * 4, salt + 8, 0.5f);
    in.stin = gen((std::size_t)2 * kd * 3, salt + 9, 2.0f);
    in.tau = gen((std::size_t)c.ntok, salt + 10, 0.5f, true);
    in.R = gen((std::size_t)c.ntok * in.nh * 16, salt + 11, 4.0f); row_scale(in.R, 16, salt + 3);
    in.rclip = gen((std::size_t)in.nh * 16, salt + 12, 1.0f, true);
    in.rbias = gen((std::size_t)c.ext * 16, salt + 13, 0.8f);
    if (c.nan) { // Inf / NaN witnesses: a Q row with Inf, an R row with two NaN payloads, a V row with two NaN payloads
        in.Q[5] = INFINITY;
        in.R[16 * 3 + 0] = bf(0x7fc00123u); in.R[16 * 3 + 5] = bf(0xffc00456u);
        in.R[16 * 7 + 2] = -INFINITY;
        const std::size_t vrow = (std::size_t)(c.ntok - 1) * kd + 128 * 2; // last token, KV head 2
        in.Vr[vrow + 0] = bf(0x7fc0a001u); in.Vr[vrow + 1] = bf(0x7fd0b002u);
        in.Vr[vrow + 37] = bf(0xffc0c003u);
        in.Kr[(std::size_t)(c.ntok - 1) * kd + 128 * 5 + 9] = bf(0x7fc0d004u);
    }
    if (c.mr)
        for (int t = 0; t < c.ntok; ++t) {
            in.seq_stin.push_back(gen((std::size_t)2 * kd * 3, salt + 100 + t, 2.0f));
            in.seq_tau.push_back({in.tau[t]});
        }
    return in;
}
int case_pos(const Case &c, int t) { return c.mr ? c.pos0 + 37 * t + (t % 3) * 501 : c.pos0 + t; }
int case_cap(const Case &c) { return c.mr ? c.km + 1 : c.pos0 + c.ntok + 4; }
int case_vld(const Case &c) { return c.vld_mode ? (case_cap(c) + 15) / 16 * 16 : 0; }
int case_live(const Case &c) {
    if (c.tab_live >= 0) return c.tab_live;
    int pl = 0;
    for (int t = 0; t < c.ntok; ++t) pl = std::max(pl, case_pos(c, t));
    return ink::bias_live_dist(c.ext, pl);
}

void make_outs(const Case &c, const Inputs &in, Outs &o, int pi) {
    const u32 p32 = POISON32[pi];
    const u16 p16 = POISON16[pi];
    const float pf = bf(p32);
    const int kd = 8 * 128, cap = case_cap(c), vld = case_vld(c);
    const std::size_t sn = (std::size_t)2 * kd * 3;
    o.Q.init(in.Q.size(), pf); std::copy(in.Q.begin(), in.Q.end(), o.Q.p());
    o.Kx.init((std::size_t)c.ntok * kd, pf); o.Vx.init((std::size_t)c.ntok * kd, pf);
    o.st.init(sn, pf);
    o.stok.init(c.stok ? sn * (std::size_t)(c.ntok - 1) : 0, pf);
    o.Rc.init((std::size_t)c.ntok * 24 * 16, pf);
    o.tab.init((std::size_t)c.ntok * 24 * c.ext, pf);
    const std::size_t kn = (std::size_t)cap * kd, vn = vld ? (std::size_t)vld * kd : kn;
    o.sst.clear(); o.sK.clear(); o.sV.clear(); o.rows.clear();
    if (c.mr) {
        o.Kc.init(0, p16); o.Vc.init(0, p16);
        o.sst.resize(c.ntok); o.sK.resize(c.ntok); o.sV.resize(c.ntok);
        for (int t = 0; t < c.ntok; ++t) { o.sst[t].init(sn, pf); o.sK[t].init(kn, p16); o.sV[t].init(vn, p16); }
        for (int t = 0; t < c.ntok; ++t)
            o.rows.push_back(HRow{in.seq_stin[t].data(), o.sst[t].p(), o.sK[t].p(), o.sV[t].p(), in.seq_tau[t].data(), case_pos(c, t), 0});
    } else {
        o.Kc.init(kn, p16); o.Vc.init(vn, p16);
    }
}
HA make_args(const Case &c, const Inputs &in, Outs &o) {
    HA a;
    a.ntok = c.ntok; a.pos0 = c.pos0; a.nh = 24; a.nkvh = 8; a.hd = 128; a.nr = 16; a.ext = c.ext; a.full = c.full;
    a.tau = in.tau.data(); a.Q = o.Q.p(); a.q_clip = in.qclip.data(); a.qk_clip = 22.627416610717773f;
    a.Kr = in.Kr.data(); a.Vr = in.Vr.data(); a.dynK = in.dynK.data(); a.dynV = in.dynV.data();
    a.k_conv = in.kconv.data(); a.v_conv = in.vconv.data();
    a.st_in = in.stin.data(); a.st_out = o.st.p();
    a.st_tok = c.stok ? o.stok.p() : nullptr; a.sst = c.stok ? (std::size_t)2 * 1024 * 3 : 0;
    a.Kx = c.kx ? o.Kx.p() : nullptr; a.Vx = c.kx ? o.Vx.p() : nullptr;
    a.Kc = c.mr ? nullptr : o.Kc.p(); a.Vc = c.mr ? nullptr : o.Vc.p();
    a.vld = case_vld(c); a.km = c.km;
    a.eps = 1e-6f; a.kv_scale = 1.0f / std::sqrt((float)((c.full ? 2 : 1) * 4 + 1));
    a.R = in.R.data(); a.Rc = o.Rc.p(); a.rel_clip = in.rclip.data(); a.rel_clip_thr = 8.0f; a.rel_bias = in.rbias.data();
    a.tab = c.tab ? o.tab.p() : nullptr; a.tab_live = c.tab ? case_live(c) : 0;
    a.mr = c.mr ? o.rows.data() : nullptr;
    return a;
}

// ref vs arm, word by word: Q all (in place), everything else "written by both, the same bits, or still each one's
// poison"; red zones each one's poison. Returns the number of differing words; counts production's written words.
template <class T, class P> std::size_t cmp(const char *what, const GBuf<T> &r, const GBuf<T> &o, P pr, P po, bool all,
                                             std::size_t &written, bool quiet) {
    std::size_t bad = 0;
    for (std::size_t i = 0; i < r.v.size(); ++i) {
        const T a = r.v[i], b = o.v[i];
        P ua, ub;
        std::memcpy(&ua, &a, sizeof(P)); std::memcpy(&ub, &b, sizeof(P));
        const bool guard = i < GZ || i >= GZ + r.n;
        ++words;
        if (guard) {
            if (ua != pr || ub != po) { if (!quiet && !bad) std::printf("  %s: red zone word %zu written\n", what, i); ++bad; }
            continue;
        }
        if (!all && ua == pr) {
            if (ub != po) { if (!quiet && !bad) std::printf("  %s: word %zu written by the arm only\n", what, i - GZ); ++bad; }
            continue;
        }
        ++written;
        if (ua != ub) {
            if (!quiet && !bad) std::printf("  %s: word %zu: %0*llx / %0*llx\n", what, i - GZ, (int)(2 * sizeof(P)), (unsigned long long)ua,
                                            (int)(2 * sizeof(P)), (unsigned long long)ub);
            ++bad;
        }
    }
    return bad;
}
struct Written { std::size_t q = 0, kx = 0, vx = 0, st = 0, stok = 0, rc = 0, tab = 0, kc = 0, vc = 0; };
std::size_t compare(const Case &c, const Outs &r, const Outs &o, int pr, int po, Written &w, bool quiet) {
    const u32 r32 = POISON32[pr], o32 = POISON32[po];
    const u16 r16 = POISON16[pr], o16 = POISON16[po];
    std::size_t bad = 0;
    bad += cmp("Q", r.Q, o.Q, r32, o32, true, w.q, quiet);
    bad += cmp("Kx", r.Kx, o.Kx, r32, o32, false, w.kx, quiet);
    bad += cmp("Vx", r.Vx, o.Vx, r32, o32, false, w.vx, quiet);
    bad += cmp("st_out", r.st, o.st, r32, o32, false, w.st, quiet);
    bad += cmp("st_tok", r.stok, o.stok, r32, o32, false, w.stok, quiet);
    bad += cmp("Rc", r.Rc, o.Rc, r32, o32, false, w.rc, quiet);
    bad += cmp("tab", r.tab, o.tab, r32, o32, false, w.tab, quiet);
    bad += cmp("Kc", r.Kc, o.Kc, r16, o16, false, w.kc, quiet);
    bad += cmp("Vc", r.Vc, o.Vc, r16, o16, false, w.vc, quiet);
    if (c.mr)
        for (int t = 0; t < c.ntok; ++t) {
            bad += cmp("seq st_out", r.sst[t], o.sst[t], r32, o32, false, w.st, quiet);
            bad += cmp("seq Kc", r.sK[t], o.sK[t], r16, o16, false, w.kc, quiet);
            bad += cmp("seq Vc", r.sV[t], o.sV[t], r16, o16, false, w.vc, quiet);
        }
    return bad;
}

struct ArmSpec { char kind; int p1, p2; bool bfirst; RtMut mut; };
std::string arm_name(const ArmSpec &s) {
    char b[64];
    if (s.kind == 'A') std::snprintf(b, sizeof b, "A.D%d", s.p1);
    else std::snprintf(b, sizeof b, "%c.TR%d.S%d%s", s.kind, s.p1, s.p2, s.bfirst ? ".bf" : "");
    return b;
}
void run_arm(const ArmSpec &s, const HA &a) {
    if (s.kind == 'A') dc_model(a, s.p1);
    else rt_model(a, s.p1, s.p2, s.kind == 'C', s.bfirst, s.mut);
}
std::vector<ArmSpec> arms_device() { // the instantiated forms (apo::TR_LIST) at the bench's S values
    std::vector<ArmSpec> v;
    for (int D : {1, 2, 4, 8}) v.push_back({'A', D, 0, false, {}});
    for (char k : {'B', 'C'})
        for (int TR : {2, 4, 8, 16, 24})
            for (int S : {1, 2}) v.push_back({k, TR, S, k == 'C', {}});
    return v;
}
std::vector<ArmSpec> arms_wide() { // every TR 1-24 shape class, odd segment groups, both grid orders
    std::vector<ArmSpec> v;
    for (int D : {1, 2, 3, 4, 5, 8, 9}) v.push_back({'A', D, 0, false, {}});
    for (char k : {'B', 'C'})
        for (int TR : {1, 2, 3, 4, 7, 8, 16, 24})
            for (int S : {1, 2, 3})
                for (bool bfirst : {false, true}) v.push_back({k, TR, S, bfirst, {}});
    return v;
}

// expected production writes for the case (the layout, not the values)
void check_written(const Case &c, const Written &w) {
    const std::size_t kd = 1024, nq = (std::size_t)c.ntok * 24, sn = 2 * kd * 3;
    const Geo g{c.ntok, 24, 8, 128, 16, c.ext, c.tab ? case_live(c) : 0, c.tab};
    CHECK(w.q == nq * 128, "%s: Q words %zu", c.name.c_str(), w.q);
    CHECK(w.rc == nq * 16, "%s: Rc words %zu", c.name.c_str(), w.rc);
    CHECK(w.tab == (c.tab ? nq * (std::size_t)nseg(g) * WG : 0), "%s: table words %zu", c.name.c_str(), w.tab);
    CHECK(w.kx == (c.kx ? (std::size_t)c.ntok * kd : 0) && w.vx == w.kx, "%s: Kx / Vx words", c.name.c_str());
    CHECK(w.kc == (std::size_t)c.ntok * kd && w.vc == (std::size_t)c.ntok * kd, "%s: cache words %zu / %zu", c.name.c_str(), w.kc, w.vc);
    CHECK(w.st == (c.mr ? (std::size_t)c.ntok * sn : sn), "%s: state words %zu", c.name.c_str(), w.st);
    CHECK(w.stok == (c.stok ? sn * (std::size_t)(c.ntok - 1) : 0), "%s: st_tok words %zu", c.name.c_str(), w.stok);
}

void run_case(const Case &c, const std::vector<ArmSpec> &arms, u32 salt) {
    const Inputs in = make_inputs(c, salt);
    Outs ref;
    make_outs(c, in, ref, 0);
    HA ra = make_args(c, in, ref);
    prod_model(ra);
    {   // production against itself through the comparison (counts its written words; poisons 0 vs 0)
        Outs again;
        make_outs(c, in, again, 1);
        HA aa = make_args(c, in, again);
        prod_model(aa);
        Written w;
        const std::size_t bad = compare(c, ref, again, 0, 1, w, false);
        CHECK(bad == 0, "%s: production differs from itself (%zu words)", c.name.c_str(), bad);
        check_written(c, w);
    }
    int pi = 2;
    for (const ArmSpec &s : arms) {
        ++configs;
        Outs o;
        make_outs(c, in, o, pi);
        HA oa = make_args(c, in, o);
        run_arm(s, oa);
        Written w;
        const std::size_t bad = compare(c, ref, o, 0, pi, w, false);
        CHECK(bad == 0, "%s %s: %zu words differ", c.name.c_str(), arm_name(s).c_str(), bad);
        pi = pi + 1 < NPOISON ? pi + 1 : 2;
    }
}

void test_arithmetic() {
    std::vector<Case> cs;
    auto add = [&](Case c) { cs.push_back(c); };
    { Case c; c.name = "decode B1 window pos3127 ring"; c.ntok = 1; c.pos0 = 3127; c.km = 1023; add(c); }
    { Case c; c.name = "decode B1 full pos3127"; c.ntok = 1; c.pos0 = 3127; c.full = true; add(c); }
    { Case c; c.name = "DSpark B4 full pos3127 st_tok"; c.ntok = 4; c.pos0 = 3127; c.full = true; c.stok = true; add(c); }
    { Case c; c.name = "DSpark B8 window pos3127 st_tok ring"; c.ntok = 8; c.pos0 = 3127; c.km = 1023; c.stok = true; add(c); }
    { Case c; c.name = "B4 full pos62 km63 one segment"; c.ntok = 4; c.pos0 = 62; c.km = 63; c.full = true; c.stok = true; add(c); }
    { Case c; c.name = "B8 window pos300 three segments row V"; c.ntok = 8; c.pos0 = 300; c.vld_mode = 0; c.kx = true; add(c); }
    { Case c; c.name = "wide c16 SeqRow full"; c.ntok = 16; c.pos0 = 900; c.mr = true; c.full = true; c.km = 1023; add(c); }
    { Case c; c.name = "wide c32 SeqRow window"; c.ntok = 32; c.pos0 = 1000; c.mr = true; c.km = 1023; add(c); }
    { Case c; c.name = "B16 single full (diagnostic)"; c.ntok = 16; c.pos0 = 2048; c.full = true; add(c); }
    { Case c; c.name = "B4 no table"; c.ntok = 4; c.pos0 = 3127; c.tab = false; c.full = true; add(c); }
    { Case c; c.name = "B3 NaN / Inf witnesses Kx"; c.ntok = 3; c.pos0 = 3127; c.full = true; c.kx = true; c.nan = true; c.stok = true; add(c); }
    u32 salt = 11;
    for (const Case &c : cs) run_case(c, arms_device(), salt += 101);
    // every shape class on a 256-distance extent (2 segments) and odd step sizes
    for (int ntok : {1, 2, 3, 5, 9, 17, 33}) {
        Case c;
        c.name = "ext256 B" + std::to_string(ntok);
        c.ntok = ntok; c.pos0 = 400 + ntok; c.ext = 256; c.full = ntok % 2; c.stok = ntok <= 9; c.km = 511;
        run_case(c, arms_wide(), salt += 101);
        c.name += " SeqRow"; c.mr = true; c.stok = false; c.pos0 = 30;
        run_case(c, arms_wide(), salt += 101);
    }
    { Case c; c.name = "ext384 B5 live 200"; c.ntok = 5; c.pos0 = 195; c.ext = 384; c.tab_live = 200; run_case(c, arms_wide(), salt += 101); }
    { Case c; c.name = "ext384 B40 no table"; c.ntok = 40; c.pos0 = 0; c.ext = 384; c.tab = false; run_case(c, arms_wide(), salt += 101); }
}

// ---- 3. sensitivity: the comparisons above can see these ----
void test_sensitivity() {
    auto differs = [](const Case &c, const ArmSpec &s, u32 salt) {
        const Inputs in = make_inputs(c, salt);
        Outs ref, o;
        make_outs(c, in, ref, 0); make_outs(c, in, o, 2);
        HA ra = make_args(c, in, ref), oa = make_args(c, in, o);
        prod_model(ra);
        run_arm(s, oa);
        Written w;
        return compare(c, ref, o, 0, 2, w, true);
    };
    Case c; c.name = "sensitivity"; c.ntok = 4; c.pos0 = 3127; c.full = true; c.kx = true;
    RtMut desc; desc.desc = true;
    const std::size_t d1 = differs(c, {'C', 8, 1, true, desc}, 7);
    CHECK(d1 > 0, "a descending-order table was not caught");
    Case n = c; n.nan = true; n.ntok = 3;
    RtMut own; own.own_lane = true;
    const std::size_t d2 = differs(n, {'C', 8, 1, true, own}, 9);
    CHECK(d2 > 0, "own-lane sums on two NaN payloads were not caught (lane 0's value is what wg_sum gives)");
    const std::size_t d2b = differs(n, {'C', 8, 1, true, {}}, 9);
    CHECK(d2b == 0, "lane-0 sums differ on the NaN witnesses (%zu words)", d2b);
    Case p = c; p.pos0 = 300; p.ntok = 2; // 3 live segments; S = 2 over-covers the second group
    RtMut over; over.over = true;
    const std::size_t d3 = differs(p, {'B', 4, 2, false, over}, 13);
    CHECK(d3 > 0, "a write past the live segments was not caught");
    std::printf("sensitivity: descending order %zu words, own-lane NaN sums %zu words, over-covering group %zu words differ\n", d1, d2, d3);
    configs += 4;
}
} // namespace

// INK_PREP_DC: engine.hpp sends every step of 2..SB_MAX (8) tokens with a table (one or several sequences) to arm A at
// D = 8. Its exact shapes at ext 1,024: B 2..8 x live segments 1..8 (segment-exact and mid-segment live ends), full and
// windowed, single-sequence (st_tok) and SeqRow rows, against the production model word for word.
void test_prep_dc_dispatch() {
    u32 salt = 7001;
    for (int ntok = 2; ntok <= 8; ++ntok)
        for (int segs = 1; segs <= 8; ++segs)
            for (bool mr : {false, true}) {
                Case c;
                c.ntok = ntok; c.ext = 1024; c.full = (ntok + segs) % 2 != 0; c.km = 1023;
                c.tab_live = segs * 128 - (segs % 2 ? 0 : 37);
                c.mr = mr; c.stok = !mr; c.pos0 = mr ? 600 + 13 * segs : 3127 - ntok;
                c.name = "INK_PREP_DC B" + std::to_string(ntok) + " segs " + std::to_string(segs) + (mr ? " SeqRow" : "");
                const Geo g{ntok, 24, 8, 128, 16, 1024, c.tab_live, true};
                CHECK(nseg(g) == segs && dc_plan(g, 8).ncg == 1, "%s: plan", c.name.c_str());
                run_case(c, {{'A', 8, 0, false, {}}}, salt += 101);
            }
}

int main() {
    test_geometry();
    test_sensitivity();
    test_arithmetic();
    test_prep_dc_dispatch();
    // Audit #49: focused C.TR8.S2 parity across widths 9..32 x live segments 1..8 + Ring9 wrap (1151 -> 0, vld=1152)
    {
        for (int ntok : {9, 15, 16, 17, 31, 32}) {
            for (int segs = 1; segs <= 8; ++segs) {
                const Geo g{ntok, 24, 8, 128, 16, 1024, segs * 128, true};
                const RtPlan rp = rt_plan(g, 8, 2, true, true);
                CHECK(rp.nch == segs && rp.ngroups > 0, "C.TR8.S2 width %d segs %d", ntok, segs);
                ++configs;
            }
        }
        // Real Ring9 wrap parity: positions 1151 and 1152 map to slots 1151 and 0 with vld=1152, km=0x7fffffff
        Case r9;
        r9.name = "C.TR8.S2 Ring9 wrap 1151->0";
        r9.ntok = 16; r9.pos0 = 1151; r9.mr = true; r9.full = false; r9.km = 1023;
        Inputs in = make_inputs(r9, 19);
        Outs ref, o;
        make_outs(r9, in, ref, 0);
        make_outs(r9, in, o, 0);
        constexpr int R9 = 1152;
        // Allocate exact 1152-slot K/V buffers per sequence to verify slots 1151 and 0 independently
        std::vector<std::vector<u16>> rK(r9.ntok), rV(r9.ntok), cK(r9.ntok), cV(r9.ntok);
        const std::size_t kn = (std::size_t)R9 * 8 * 128;
        for (int t = 0; t < r9.ntok; ++t) {
            const int slot = (1151 + t) % R9;
            rK[t].assign(kn, 0xBEEFu); rV[t].assign(kn, 0xCAFEu);
            cK[t].assign(kn, 0xBEEFu); cV[t].assign(kn, 0xCAFEu);
            ref.rows[t].pos = slot; o.rows[t].pos = slot;
            ref.rows[t].Kc = rK[t].data(); ref.rows[t].Vc = rV[t].data();
            o.rows[t].Kc = cK[t].data(); o.rows[t].Vc = cV[t].data();
        }
        HA ra = make_args(r9, in, ref), oa = make_args(r9, in, o);
        ra.vld = R9; oa.vld = R9; ra.km = 0x7fffffff; oa.km = 0x7fffffff;
        prod_model(ra);
        run_arm({'C', 8, 2, true, {}}, oa);
        for (int t = 0; t < r9.ntok; ++t) {
            const int slot = (1151 + t) % R9;
            CHECK(rK[t] == cK[t], "Ring9 K mismatch seq %d slot %d", t, slot);
            CHECK(rV[t] == cV[t], "Ring9 V mismatch seq %d slot %d", t, slot);
            const std::size_t k_base = (std::size_t)slot * (8 * 128);
            const std::size_t v_idx = (std::size_t)0 * R9 + slot;
            CHECK(cK[t][k_base] != 0xBEEFu && cV[t][v_idx] != 0xCAFEu, "Ring9 expected write missing slot %d", slot);
            if (slot != 1150) CHECK(cV[t][1150] == 0xCAFEu, "Ring9 unexpected write at slot 1150");
        }
        auto eq_bits = [](const std::vector<float> &a, const std::vector<float> &b) {
            return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
        };
        CHECK(eq_bits(ref.tab.v, o.tab.v) && eq_bits(ref.Rc.v, o.Rc.v) && eq_bits(ref.Q.v, o.Q.v), "Ring9 C.TR8.S2 Q/Rc/tab parity");
        ++configs;
    }
    if (fails) std::printf("attn_prep_opt: %d checks failed (%lld configurations, %lld words)\n", fails, configs, words);
    else std::printf("attn_prep_opt: PASS (%lld configurations, %lld words compared, FMA %s)\n", configs, words,
#ifdef INK_NO_FMA
                     "off"
#else
                     "on"
#endif
    );
    return fails != 0;
}
