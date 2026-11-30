// Host-only ASan/UBSan checks for src/attn_in_pe_only.hpp (R17 Rank #3: PE-only multi-row attention-input norms).
// Nothing runs on a card and no SYCL header is reachable. Build from inkling2, twice, and run both:
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -ffp-contract=off -fsanitize=address,undefined -fno-sanitize-recover=all
//       tools/test_attn_in_pe_only.cpp -o /tmp/test_aip && /tmp/test_aip
//   g++ ... -DINK_NO_FMA tools/test_attn_in_pe_only.cpp -o /tmp/test_aip_nofma && /tmp/test_aip_nofma
// The header's SYCL-free core is the code under test: its plans (plan_norm / plan_mix, admit_*), the engine's slot map
// (xe_in_slots) and the per-lane kernel phases (rms_lane_*, mix_lane_*, save_lane_*, pe_put), run here lane by lane with
// a host Ops policy of native IEEE single-precision arithmetic (each operation a [[gnu::noinline]] function so that GCC
// keeps the operand order the expression gives: IEEE leaves only a NaN payload to that order). The work-group sums
// between the phases are modelled as the card does them (fz::wg_sum_c: gemv.hpp sg_sum's xor butterfly 8, 4, 2, 1 lane
// by lane, lane 0's value per sub-group, the 16 added from 0.0f in sub-group order). The reference is an independent
// oracle written from the incumbent's definitions: the FP32 rows of fz::rms_norm_multi / ops::rms_norm and of
// mlo::mix_live(MIX_NS_RMS) (role A) and fz::mix_fused_v's role B, then xd::splite<MP>'s layout from its own index
// formula ((((g 8 + j) 2 + s) MP + t) 16 + e) and a separately written bf16 split. Checks:
//  1. layout: pe_index = splite's index for every (mp, t, k); Engine::xe_slot(); slot spans disjoint inside xdPe.
//  2. split3: the policy's (bfsplit.hpp's expressions) = the oracle's on specials and 2^22 random patterns; exactness.
//  3. the slot map: xe_in_slots = a literal transcription of engine.hpp 2651-2658 on every subset of the 8 matrices x
//     5 input aliasings.
//  4. bits, rms_norm_pe_m: 1 / 3 jobs x m = 2..8 x row stride 2304 / 2308 x 5 data sets x eps 1e-6 / 1e-5 x slot maps
//     (one shared input; three in order; three permuted): every halfword of xdPe's 4 slots and its red zones against the
//     oracle's splite of the oracle's rows, each run under two poisons (0xffff, 0x5a5a); padded rows m..mp-1 zero;
//     inputs unchanged; the dead y / yl buffers keep their poison; a store audit: every store a halfword inside a written
//     slot span, each written exactly once, no float store; a load audit: every load inside a declared read range.
//  5. bits, mix_live_pe_m: NS 2..5 x m = 2..8 x 1 / 3 queries x save role off / on x t0 0 / 3 x 5 data sets, the same
//     checks, and with the save role the table rows role B writes (tinv, tsc of NQA = 19 queries: a partial last group)
//     against the oracle's role B, the rest of the table unchanged; float stores only on those rows.
//  6. plans: one changed field at a time for every malformed, fallback and PE-only condition (route and reason), admit_*
//     throwing exactly on the malformed ones, the plan's call (pointers, slots, grid), immutability (no public default
//     constructor, no assignment). Among them: the incumbent's outputs y / yl (extents, alignment, two outputs over each
//     other, an xdPe slot over y or yl on the PE-only route and on the fallback routes: other reader, mixed format, 6
//     states, 1 job), NormOut::yp (several rows: malformed as for mlo::live_malformed; one row: the incumbent's), the save
//     role's query rows through the host copy of qall (no copy, a null / misaligned entry, the clamped last entry, an
//     extent short by one float, an address range wrapping, an entry over an xdPe slot (also on a fallback route), over
//     role B's tinv / tsc rows, over y / yl; read-only neighbours and the bytes just past a slot accepted), and mix_desc
//     carrying every fz::NormOut field from host mirrors of fz::MixF / fz::NormOut.
//  7. the 48 visits of a step (Inkling-2-Mini's schedule: 24 physical layers, core 6..18 x 3 passes, full attention at
//     p % 6 == 5, no attn_res_query on p 0, the block bookkeeping of Engine::step): 47 PE-only (1 rms_norm, 24 rms_norm3,
//     19 mix_norm, 3 mix_norm with the save role) + 1 fallback (physical layer 22's Q5_K attn_q), for every m = 2..8.
//  8. sensitivity: >= 12 mutants, each a single deviation, each caught (a differing halfword or table word): policy
//     mutants on the header's own phases (the other mac rounding, sqrt / exp one ulp up, division through a reciprocal,
//     a truncating split, adjacent halfwords swapped, a neighbouring channel read, fmax as fmin), model mutants of the
//     card's sums (butterfly 1, 2, 4, 8; descending sub-group fold; descending score fold; descending role-B fold), and
//     structural mutants of a transcribed pipeline that first matches the oracle unmutated (no padded zero rows, zero
//     rows from m + 1, part stride cols * m, (t, k) swapped, descending u, x * (scale * w), eps outside the sqrt, no slot
//     dedup, slot stride 3 * 2304 * 8).
// Digest: FNV-1a/64 over every compared halfword and table word; the FMA and -DINK_NO_FMA builds print different ones.
// This file defines no macro; the header defines none (g++ -dM -E of this file = its standard headers' set).
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunknown-pragmas" // (the header's #pragma unroll is for icpx)
#include "../src/attn_in_pe_only.hpp"
#pragma GCC diagnostic pop
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <random>
#include <source_location>
#include <string>
#include <type_traits>
#include <vector>

static_assert(!ink::aip::HAS_DEVICE, "build this test with plain g++ and no SYCL include path (the header's SYCL-free core only)");

namespace {
using namespace ink::aip;
using ink::pe_index;
using ink::pe_mp;

int g_fails = 0;
long long g_checks = 0;
void check(bool ok, const std::string &what, std::source_location loc = std::source_location::current()) {
    ++g_checks;
    if (!ok) {
        ++g_fails;
        if (g_fails <= 60) std::printf("FAIL %s:%u: %s\n", loc.file_name(), (unsigned)loc.line(), what.c_str());
    }
}
#ifdef INK_NO_FMA
constexpr bool NO_FMA = true;
constexpr const char *BUILD = "INK_NO_FMA";
#else
constexpr bool NO_FMA = false;
constexpr const char *BUILD = "FMA";
#endif

// ---- native IEEE single precision, one operation per call (operand order pinned) ----------------------------------
[[gnu::noinline]] float f_add(float a, float b) { return a + b; }
[[gnu::noinline]] float f_sub(float a, float b) { return a - b; }
[[gnu::noinline]] float f_mul(float a, float b) { return a * b; }
[[gnu::noinline]] float f_div(float a, float b) { return a / b; }
[[gnu::noinline]] float f_fma(float a, float b, float c) { return std::fma(a, b, c); }
[[gnu::noinline]] float f_sqrt(float a) { return std::sqrt(a); }
[[gnu::noinline]] float f_exp(float a) { return std::exp(a); }
[[gnu::noinline]] float f_fmax(float a, float b) { return std::fmax(a, b); }
// formats.hpp mac: one rounding (fma(a, b, acc)), or -DINK_NO_FMA the rounded product, then the addition
float f_mac(float acc, float a, float b) { return NO_FMA ? f_add(acc, f_mul(a, b)) : f_fma(a, b, acc); }
float f_mac_other(float acc, float a, float b) { return NO_FMA ? f_fma(a, b, acc) : f_add(acc, f_mul(a, b)); }
uint32_t bits(float f) { return std::bit_cast<uint32_t>(f); }
float fbits(uint32_t u) { return std::bit_cast<float>(u); }

// ---- the load / store audit of the policy ----------------------------------------------------------------------------
struct Range { uintptr_t lo, hi; };
struct Audit {
    std::vector<Range> rd;       // readable byte ranges
    std::vector<Range> wr16;     // halfword-writable ranges (the PE slot spans)
    std::vector<Range> wr32;     // float-writable ranges (role B's table rows)
    long bad_ld = 0, bad_st16 = 0, bad_st32 = 0, n_st16 = 0, n_st32 = 0, n_ld = 0;
    std::vector<uint8_t> seen;   // per halfword of the PE buffer: times written
    const uint16_t *pe_base = nullptr;
    size_t pe_n = 0;
    static bool in(const std::vector<Range> &v, const void *p, size_t n) {
        const uintptr_t a = reinterpret_cast<uintptr_t>(p);
        for (const Range &r : v)
            if (a >= r.lo && a + n <= r.hi) return true;
        return false;
    }
};
Audit *g_audit = nullptr;
void add_range(std::vector<Range> &v, const void *p, size_t bytes) {
    const uintptr_t a = reinterpret_cast<uintptr_t>(p);
    v.push_back(Range{a, a + bytes});
}

// bfsplit.hpp's split3 (the device's ink::split3), its expressions over std::bit_cast
uint16_t h_bf_rn(float f) { const uint32_t u = std::bit_cast<uint32_t>(f); return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16); }
float h_bf_f(uint16_t b) { return std::bit_cast<float>((uint32_t)b << 16); }
void h_split3(float x, uint16_t &a, uint16_t &b, uint16_t &c) {
    a = h_bf_rn(x);
    const float r1 = f_sub(x, h_bf_f(a));
    b = h_bf_rn(r1);
    c = h_bf_rn(f_sub(r1, h_bf_f(b)));
}

// the host policy: the device policy's operations on the host, every access audited
struct HostOps {
    static float mac(float acc, float a, float b) { return f_mac(acc, a, b); }
    static float mul(float a, float b) { return f_mul(a, b); }
    static float add(float a, float b) { return f_add(a, b); }
    static float sub(float a, float b) { return f_sub(a, b); }
    static float div(float a, float b) { return f_div(a, b); }
    static float exp(float v) { return f_exp(v); }
    static float fmax(float a, float b) { return f_fmax(a, b); }
    static float sqrt(float v) { return f_sqrt(v); }
    template <class I> static float ld(const float *p, I i) {
        if (g_audit) { ++g_audit->n_ld; if (!Audit::in(g_audit->rd, p + i, 4)) ++g_audit->bad_ld; }
        return p[i];
    }
    static const float *ldq(const uint64_t *q, int i) {
        if (g_audit && !Audit::in(g_audit->rd, q + i, 8)) ++g_audit->bad_ld;
        return reinterpret_cast<const float *>(static_cast<uintptr_t>(q[i]));
    }
    template <class I> static void st(float *p, I i, float v) {
        if (g_audit) { ++g_audit->n_st32; if (!Audit::in(g_audit->wr32, p + i, 4)) { ++g_audit->bad_st32; return; } }
        p[i] = v;
    }
    static void st16(uint16_t *p, size_t i, uint16_t v) {
        if (g_audit) {
            ++g_audit->n_st16;
            if (!Audit::in(g_audit->wr16, p + i, 2)) { ++g_audit->bad_st16; return; }
            const ptrdiff_t o = (p + i) - g_audit->pe_base;
            if (o >= 0 && (size_t)o < g_audit->pe_n && g_audit->seen[(size_t)o] < 255) ++g_audit->seen[(size_t)o];
        }
        p[i] = v;
    }
    static void split3(float v, uint16_t &a, uint16_t &b, uint16_t &c) { h_split3(v, a, b, c); }
};

// ---- policy mutants (one operation of the header's phases changed) -----------------------------------------------
struct MutMac : HostOps { static float mac(float acc, float a, float b) { return f_mac_other(acc, a, b); } };
struct MutSqrt : HostOps { static float sqrt(float v) { return std::nextafter(f_sqrt(v), INFINITY); } };
struct MutDiv : HostOps { static float div(float a, float b) { return f_mul(a, f_div(1.0f, b)); } };
struct MutSplit : HostOps {
    static void split3(float v, uint16_t &a, uint16_t &b, uint16_t &c) {
        a = (uint16_t)(bits(v) >> 16); // truncation instead of round-to-nearest-even
        const float r1 = f_sub(v, h_bf_f(a));
        b = h_bf_rn(r1);
        c = h_bf_rn(f_sub(r1, h_bf_f(b)));
    }
};
struct MutSwap16 : HostOps { static void st16(uint16_t *p, size_t i, uint16_t v) { HostOps::st16(p, i ^ 1u, v); } };
struct MutLoad : HostOps { template <class I> static float ld(const float *p, I i) { return HostOps::ld(p, (i & 1) ? i - 1 : i + 1); } };
struct MutExp : HostOps { static float exp(float v) { return std::nextafter(f_exp(v), INFINITY); } };
struct MutFmax : HostOps { static float fmax(float a, float b) { return std::fmin(a, b); } };

// ---- the card's work-group sums (model) ------------------------------------------------------------------------------
enum ModelMut : int { MM_NONE = 0, MM_BUTTERFLY_UP = 1, MM_FOLD_DOWN = 2, MM_SCORE_FOLD_DOWN = 3, MM_SAVE_FOLD_DOWN = 4 };
// gemv.hpp sg_sum, lane by lane: v += permute_group_by_xor(v, o) for o = 8, 4, 2, 1; lane 0's value
float model_sg(const float *lane16, int mm) {
    float v[16], w[16];
    for (int e = 0; e < 16; ++e) v[e] = lane16[e];
    const int ord[4] = {8, 4, 2, 1}, rev[4] = {1, 2, 4, 8};
    for (int s = 0; s < 4; ++s) {
        const int o = mm == MM_BUTTERFLY_UP ? rev[s] : ord[s];
        for (int e = 0; e < 16; ++e) w[e] = f_add(v[e], v[e ^ o]);
        for (int e = 0; e < 16; ++e) v[e] = w[e];
    }
    return v[0];
}
// fz::wg_sum_c: the sub-groups' lane-0 values into local memory, added from 0.0f in sub-group order
float model_wg(const float *lane256, int mm) {
    float sl[NSG];
    for (int g = 0; g < NSG; ++g) sl[g] = model_sg(lane256 + 16 * g, mm);
    float t = 0.0f;
    if (mm == MM_FOLD_DOWN)
        for (int g = NSG - 1; g >= 0; --g) t = f_add(t, sl[g]);
    else
        for (int g = 0; g < NSG; ++g) t = f_add(t, sl[g]);
    return t;
}

// RmsPeK, work-group by work-group (the kernel's sequence around the header's phases)
template <class Ops> void run_rms(const NormPlan &p, int mm = MM_NONE) {
    const NormCall &c = p.call();
    std::vector<std::array<float, MAXV>> xv(WG), wv(WG);
    float lane[WG];
    for (int g = 0; g < p.groups(); ++g) {
        for (int l = 0; l < WG; ++l) {
            float x9[MAXV], w9[MAXV];
            lane[l] = rms_lane_load<Ops>(c, g, l, x9, w9);
            for (int u = 0; u < MAXV; ++u) { xv[l][u] = x9[u]; wv[l][u] = w9[u]; }
        }
        const float tot = model_wg(lane, mm);
        for (int l = 0; l < WG; ++l) {
            float x9[MAXV], w9[MAXV];
            for (int u = 0; u < MAXV; ++u) { x9[u] = xv[l][u]; w9[u] = wv[l][u]; }
            rms_lane_pe<Ops>(c, g, l, x9, w9, tot);
        }
    }
}
// MixPeK<NS, SAVE>
template <class Ops, int NS> void run_mix_ns(const MixPlan &p, int mm) {
    const MixCall &c = p.call();
    std::vector<MixLane<NS>> s(WG);
    float lane[WG];
    for (int g = 0; g < c.nA; ++g) {
        for (int l = 0; l < WG; ++l) lane[l] = mix_lane_load<Ops, NS>(c, g, l, s[l]);
        const float tot = model_wg(lane, mm == MM_FOLD_DOWN ? MM_FOLD_DOWN : mm == MM_BUTTERFLY_UP ? MM_BUTTERFLY_UP : MM_NONE);
        for (int l = 0; l < WG; ++l) lane[l] = mix_lane_cur_dot<Ops, NS>(tot, s[l]);
        float slmq[NSG];
        for (int g2 = 0; g2 < NSG; ++g2) slmq[g2] = model_sg(lane + 16 * g2, mm == MM_BUTTERFLY_UP ? MM_BUTTERFLY_UP : MM_NONE);
        float csc = 0.0f;
        if (mm == MM_SCORE_FOLD_DOWN)
            for (int i = NSG - 1; i >= 0; --i) csc = f_add(csc, slmq[i]);
        else
            for (int i = 0; i < NSG; ++i) csc = f_add(csc, slmq[i]);
        for (int l = 0; l < WG; ++l) {
            mix_lane_softmax<Ops, NS>(csc, s[l]);
            mix_lane_mix<Ops, NS>(c, g, l, s[l]);
            lane[l] = mix_lane_ss<Ops, NS>(s[l]);
        }
        const float tot2 = model_wg(lane, mm == MM_FOLD_DOWN ? MM_FOLD_DOWN : mm == MM_BUTTERFLY_UP ? MM_BUTTERFLY_UP : MM_NONE);
        for (int l = 0; l < WG; ++l) mix_lane_pe<Ops, NS>(c, g, l, s[l], tot2);
    }
    std::vector<SaveLane> sv(WG);
    for (int gb = 0; gb < c.nB; ++gb) {
        for (int l = 0; l < WG; ++l) lane[l] = save_lane_load<Ops, NS>(c, gb, l, sv[l]);
        const float tot = model_wg(lane, mm == MM_FOLD_DOWN ? MM_FOLD_DOWN : mm == MM_BUTTERFLY_UP ? MM_BUTTERFLY_UP : MM_NONE);
        for (int l = 0; l < WG; ++l) save_lane_dots<Ops>(c, gb, l, tot, sv[l]);
        const int nqg = save_nqg(c, gb);
        float fold[QG * NSG];
        for (int j = 0; j < QG; ++j)
            for (int g2 = 0; g2 < NSG; ++g2) {
                float l16[16];
                for (int e = 0; e < 16; ++e) l16[e] = sv[16 * g2 + e].dd[j];
                fold[j * NSG + g2] = j < nqg ? model_sg(l16, mm == MM_BUTTERFLY_UP ? MM_BUTTERFLY_UP : MM_NONE) : 0.0f;
            }
        if (mm == MM_SAVE_FOLD_DOWN) // (the fold's order reversed: a mutant of save_lane_store)
            for (int j = 0; j < QG; ++j) std::reverse(fold + j * NSG, fold + (j + 1) * NSG);
        for (int l = 0; l < WG; ++l) save_lane_store<Ops>(c, gb, l, fold);
    }
}
template <class Ops> void run_mix(const MixPlan &p, int mm = MM_NONE) {
    switch (p.call().ns) {
    case 2: run_mix_ns<Ops, 2>(p, mm); break;
    case 3: run_mix_ns<Ops, 3>(p, mm); break;
    case 4: run_mix_ns<Ops, 4>(p, mm); break;
    default: run_mix_ns<Ops, 5>(p, mm); break;
    }
}

// ---- the independent oracle ---------------------------------------------------------------------------------------------
uint16_t o_round(float f) { // bf16 round-to-nearest-even on the bit pattern, 32-bit wrap included
    uint32_t u;
    std::memcpy(&u, &f, 4);
    const uint64_t r = ((uint64_t)u + 0x7fffull + (uint64_t)((u >> 16) & 1u)) & 0xffffffffull;
    return (uint16_t)(r >> 16);
}
float o_widen(uint16_t h) { const uint32_t u = (uint32_t)h << 16; float f; std::memcpy(&f, &u, 4); return f; }
void o_split(float x, uint16_t &a, uint16_t &b, uint16_t &c) {
    a = o_round(x);
    const float r1 = f_sub(x, o_widen(a));
    b = o_round(r1);
    c = o_round(f_sub(r1, o_widen(b)));
}
// a row sum of the card: 256 lane partials, per sub-group the xor tree's lane 0, then the 16 from 0.0f in order
float o_tree(const float (&lane)[256]) {
    float t = 0.0f;
    for (int sg = 0; sg < 16; ++sg) {
        float a[16];
        for (int e = 0; e < 16; ++e) a[e] = lane[16 * sg + e];
        for (int o = 8; o >= 1; o /= 2) {
            float b[16];
            for (int e = 0; e < 16; ++e) b[e] = f_add(a[e], a[e ^ o]);
            std::memcpy(a, b, sizeof a);
        }
        t = f_add(t, a[0]);
    }
    return t;
}
// lane l's partial over channels l + 256 u (u ascending) of f(i)
template <class F> float o_lanesum(int l, F &&f) {
    float s = 0.0f;
    for (int u = 0; u < 9; ++u) s = f(s, l + 256 * u);
    return s;
}
// fz::rms_norm_multi's / ops::rms_norm's rows
std::vector<float> o_rms(const float *x, size_t ldx, const float *w, int m, float eps) {
    std::vector<float> y((size_t)m * 2304);
    for (int r = 0; r < m; ++r) {
        const float *xr = x + (size_t)r * ldx;
        float lane[256];
        for (int l = 0; l < 256; ++l) lane[l] = o_lanesum(l, [&](float s, int i) { return f_mac(s, xr[i], xr[i]); });
        const float tot = o_tree(lane);
        const float sc = f_div(1.0f, f_sqrt(f_add(f_div(tot, 2304.0f), eps)));
        for (int i = 0; i < 2304; ++i) y[(size_t)r * 2304 + i] = f_mul(f_mul(xr[i], sc), w[i]);
    }
    return y;
}
// xd::splite<MP> of m rows (row stride 2304) into one slot: every work item (t < MP, k < 2304)
void o_splite(const float *y, int m, int MP, uint16_t *Pe) {
    const size_t ps = (size_t)2304 * MP;
    for (int t = 0; t < MP; ++t)
        for (int k = 0; k < 2304; ++k) {
            const int g = k / 256, j = (k % 256) / 32, s = (k % 32) / 16, e = k % 16;
            const float v = t < m ? y[(size_t)t * 2304 + k] : 0.0f;
            uint16_t a, b, c;
            o_split(v, a, b, c);
            const size_t o = ((((size_t)g * 8 + j) * 2 + s) * MP + t) * 16 + e;
            Pe[o] = a; Pe[ps + o] = b; Pe[2 * ps + o] = c;
        }
}
// the mix (mix_live_opt.hpp's definition, role A) for query j, rows t of m
struct OMix {
    int ns, nq, m, t0, T, NQA, qi0, mk;
    size_t ld;
    const float *st[5];
    int slot[4];
    const float *query, *tinv, *tsc;
    const float *w[3];
    float eps;
};
std::vector<float> o_mix(const OMix &a, int j) {
    std::vector<float> y((size_t)a.m * 2304);
    const int cur = a.ns - 1;
    for (int t = 0; t < a.m; ++t) {
        const int at = a.t0 + t;
        const float *x = a.st[cur] + (size_t)at * a.ld, *q = a.query + (size_t)j * 2304;
        float lane[256];
        for (int l = 0; l < 256; ++l) lane[l] = o_lanesum(l, [&](float s, int i) { return f_mac(s, x[i], x[i]); });
        const float cis = f_div(1.0f, f_sqrt(f_add(f_div(o_tree(lane), 2304.0f), 1e-6f)));
        for (int l = 0; l < 256; ++l) lane[l] = o_lanesum(l, [&](float s, int i) { return f_mac(s, f_mul(x[i], cis), q[i]); });
        const float csc = o_tree(lane);
        float scr[5], iv[5], p[5];
        for (int b = 0; b < cur; ++b) {
            const size_t row = (size_t)a.slot[b] * a.T + at;
            iv[b] = a.tinv[row];
            scr[b] = a.tsc[row * a.NQA + a.qi0 + j];
        }
        iv[cur] = cis;
        scr[cur] = csc;
        const float sc = f_div(1.0f, f_sqrt(2304.0f));
        float mx = -INFINITY, sum = 0.0f;
        for (int k = 0; k < a.ns; ++k) mx = f_fmax(mx, f_mul(scr[k], sc));
        for (int k = 0; k < a.ns; ++k) { p[k] = f_exp(f_sub(f_mul(scr[k], sc), mx)); sum = f_add(sum, p[k]); }
        const float is = f_div(1.0f, sum);
        for (int k = 0; k < a.ns; ++k) p[k] = f_mul(p[k], is);
        std::vector<float> o(2304);
        for (int i = 0; i < 2304; ++i) {
            float v = 0.0f;
            for (int b = 0; b < cur; ++b) v = f_mac(v, f_mul(a.st[b][(size_t)at * a.ld + i], iv[b]), p[b]);
            o[i] = f_mac(v, f_mul(x[i], cis), p[cur]);
        }
        for (int l = 0; l < 256; ++l) lane[l] = o_lanesum(l, [&](float s, int i) { return f_mac(s, o[i], o[i]); });
        const float rs = f_div(1.0f, f_sqrt(f_add(f_div(o_tree(lane), 2304.0f), a.eps)));
        for (int i = 0; i < 2304; ++i) y[(size_t)t * 2304 + i] = f_mul(f_mul(o[i], rs), a.w[j][i]);
    }
    return y;
}
// fz::mix_fused_v's role B: the current state's rows into table slot mk (tinv, and tsc for every query)
void o_save(const OMix &a, const float *const *qrows, float *tinv, float *tsc) {
    const float *xs = a.st[a.ns - 1];
    for (int t = 0; t < a.m; ++t) {
        const int at = a.t0 + t;
        const float *x = xs + (size_t)at * a.ld;
        float lane[256];
        for (int l = 0; l < 256; ++l) lane[l] = o_lanesum(l, [&](float s, int i) { return f_mac(s, x[i], x[i]); });
        const float cis = f_div(1.0f, f_sqrt(f_add(f_div(o_tree(lane), 2304.0f), 1e-6f)));
        const size_t row = (size_t)a.mk * a.T + at;
        tinv[row] = cis;
        for (int qq = 0; qq < a.NQA; ++qq) {
            const float *q = qrows[qq];
            for (int l = 0; l < 256; ++l) lane[l] = o_lanesum(l, [&](float s, int i) { return f_mac(s, f_mul(x[i], cis), q[i]); });
            tsc[row * a.NQA + qq] = o_tree(lane);
        }
    }
}

// ---- data ------------------------------------------------------------------------------------------------------------
constexpr int NDATA = 5;
const char *DATA_NAME[NDATA] = {"random + -0 / subnormal channels", "zero rows, subnormals, overflowing squares",
                                "+-Inf channels", "NaN payloads (quiet, signalling, negative)", "special weights / table entries"};
// row r of a state / input buffer for data set ds (salt: which buffer)
void fill_rows(std::vector<float> &v, size_t ld, int rows, int ds, uint32_t salt, std::mt19937 &rng) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (int r = 0; r < rows; ++r)
        for (int i = 0; i < 2304; ++i) {
            float x = nd(rng) * (0.25f + 0.5f * (float)((salt + r) % 5));
            if (i % 97 == 5) x = -0.0f;
            else if (i % 97 == 29) x = std::ldexp(1.0f, -140) * (float)(1 + r);
            if (ds == 1) {
                if ((r + salt) % 3 == 0) x = 0.0f;                                  // a zero row: scale 1 / sqrt(eps)
                else if ((r + salt) % 3 == 1) x = std::ldexp(nd(rng), -135);        // subnormal rows
                else if (i % 7 == 0) x = std::ldexp(1.0f + std::fabs(nd(rng)), 70); // squares overflow: scale 0
            } else if (ds == 2 && i % 211 == 17 + (int)(salt % 5)) {
                x = (r + i) % 2 ? INFINITY : -INFINITY;
            } else if (ds == 3 && i % 331 == 3 + (int)(salt % 7)) {
                static const uint32_t nan[4] = {0x7fc00000u, 0x7f800001u, 0xffc00123u, 0x7fa5a5a5u};
                x = fbits(nan[(r + i + salt) % 4]);
            }
            v[(size_t)r * ld + i] = x;
        }
}
void fill_weight(std::vector<float> &w, int ds, uint32_t salt, std::mt19937 &rng) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (int i = 0; i < 2304; ++i) {
        float x = 1.0f + 0.1f * nd(rng);
        if (ds == 4) {
            const int k = (i + (int)salt) % 89;
            x = k == 7 ? -0.0f : k == 13 ? std::ldexp(1.0f, -130) : k == 31 ? std::ldexp(1.0f, -149) : k == 41 ? INFINITY
                : k == 47 ? -INFINITY : k == 53 ? fbits(0x7fc00042u) : x;
        }
        w[i] = x;
    }
}

uint64_t g_digest = 1469598103934665603ull;
void digest16(const uint16_t *p, size_t n) {
    for (size_t i = 0; i < n; ++i)
        for (int b = 0; b < 2; ++b) { g_digest ^= (p[i] >> (8 * b)) & 0xffu; g_digest *= 0x100000001b3ull; }
}
void digest32(const float *p, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        const uint32_t u = bits(p[i]);
        for (int b = 0; b < 4; ++b) { g_digest ^= (u >> (8 * b)) & 0xffu; g_digest *= 0x100000001b3ull; }
    }
}
long diff16(const std::vector<uint16_t> &a, const std::vector<uint16_t> &b) {
    long n = a.size() != b.size();
    for (size_t i = 0; i < a.size() && i < b.size(); ++i) n += a[i] != b[i];
    return n;
}
long diff32(const float *a, const float *b, size_t n) {
    long d = 0;
    for (size_t i = 0; i < n; ++i) d += bits(a[i]) != bits(b[i]);
    return d;
}

// the xdPe buffer: 4 slots between red zones (RZ halfwords each side), 16-byte aligned
constexpr size_t RZ = 64, PE_N = XE_SLOTS * XE_SLOT;
struct PeBuf {
    std::vector<uint16_t> v;
    uint16_t *pe() { return v.data() + RZ; }
    explicit PeBuf(uint16_t poison) : v(PE_N + 2 * RZ, poison) {}
};
// the consumer of a visit: window (1 shared input, 6 matrices) or full (3 inputs, 8 matrices); order: in[] = ids
// permuted by perm; p22: attn_q present but not an XE kind
Consumer make_consumer(bool full, const void *const ids[3], int nid, const int perm[3], uint16_t *xdPe, bool p22 = false) {
    Consumer k;
    for (int m = 0; m < NMAT; ++m) {
        k.present[m] = full || (m != 3 && m != 4);
        k.xe[m] = k.present[m];
    }
    if (p22) k.xe[0] = false;
    for (int j = 0; j < 3; ++j) k.in[j] = nid == 1 ? ids[0] : ids[perm[j]];
    k.launch = true;
    k.xdPe = xdPe;
    k.pe_cap = PE_N;
    return k;
}

// ---- 1-3: layout, split, slot map ---------------------------------------------------------------------------------------
void test_layout() {
    check(XE_SLOT == (size_t)3 * 8 * 3072 && XE_SLOT == 73728, "Engine::xe_slot() = 3 * SB_MAX * XE_COLS = 73728 halfwords");
    for (int mp : {2, 4, 8}) {
        check(pe_plane(mp) == (size_t)2304 * mp && pe_span(mp) <= XE_SLOT, "splite's part stride and span inside a slot");
        long bad = 0;
        std::vector<uint8_t> hit((size_t)2304 * mp, 0);
        for (int t = 0; t < mp; ++t)
            for (int k = 0; k < 2304; ++k) {
                const int g = k / 256, j = (k % 256) / 32, s = (k % 32) / 16, e = k % 16;
                const size_t o = ((((size_t)g * 8 + j) * 2 + s) * mp + t) * 16 + e;
                bad += pe_index(mp, t, k) != o;
                if (o < hit.size()) ++hit[o];
            }
        long once = 0;
        for (uint8_t h : hit) once += h == 1;
        check(bad == 0 && once == (long)hit.size(), "pe_index = splite's index, a bijection onto one part (mp " + std::to_string(mp) + ")");
    }
    for (int m = 1; m <= 8; ++m) check(pe_mp(m) == (m <= 1 ? 1 : m == 2 ? 2 : m <= 4 ? 4 : 8), "pe_mp = Engine::with_mp");
}
void test_split() {
    long bad = 0, inexact = 0;
    std::vector<uint32_t> pats = {0u, 0x80000000u, 1u, 0x807fffffu, 0x7f800000u, 0xff800000u, 0x7fc00000u, 0x7f800001u, 0xffffffffu,
                                  0xffff8000u, 0x7f7fffffu, 0x00800000u, 0x3f800000u, 0x3f808000u, 0x3f818000u, 0x7fff7fffu};
    std::mt19937 rng(7);
    for (int i = 0; i < (1 << 22); ++i) pats.push_back(rng());
    for (uint32_t u : pats) {
        uint16_t a, b, c, a2, b2, c2;
        h_split3(fbits(u), a, b, c);
        o_split(fbits(u), a2, b2, c2);
        bad += a != a2 || b != b2 || c != c2;
        const float x = fbits(u);
        if (std::isnormal(x) && std::fabs(x) < 1e37f && std::fabs(x) > 1e-30f) {
            const float back = f_add(h_bf_f(a), f_add(h_bf_f(b), h_bf_f(c)));
            inexact += bits(back) != u;
        }
    }
    check(bad == 0, "the policy's split3 (bfsplit.hpp's) = the oracle's on " + std::to_string(pats.size()) + " patterns");
    check(inexact == 0, "x = a + (b + c) exactly for normal x (README: exact products)");
    uint16_t a, b, c;
    h_split3(fbits(0xffffffffu), a, b, c);
    check(a == 0 && b == 0 && c == 0, "bf_rn's 32-bit wrap (0xffffffff -> +0) kept, as on the card");
}
void test_slot_map() {
    float buf[3];
    const void *P[3] = {&buf[0], &buf[1], &buf[2]};
    const int alias[5][3] = {{0, 0, 0}, {0, 1, 2}, {2, 0, 1}, {0, 1, 1}, {1, 1, 0}};
    long bad = 0, n = 0;
    for (int mask = 0; mask < 256; ++mask)
        for (const auto &al : alias) {
            bool xe[NMAT];
            for (int k = 0; k < NMAT; ++k) xe[k] = (mask >> k) & 1;
            const void *in[3] = {P[al[0]], P[al[1]], P[al[2]]};
            const SlotMap s = xe_in_slots(xe, in);
            // engine.hpp 2651-2658, transcribed
            const float *xs[8] = {(const float *)in[0], (const float *)in[1], (const float *)in[2], (const float *)in[1],
                                  (const float *)in[2], (const float *)in[0], (const float *)in[0], (const float *)in[0]};
            const float *src[3] = {nullptr, nullptr, nullptr};
            int ns = 0, ksl[8];
            for (int k = 0; k < 8; ++k) {
                ksl[k] = -1;
                if (!xe[k]) continue;
                int sl = 0;
                while (sl < ns && src[sl] != xs[k]) ++sl;
                if (sl == ns) src[ns++] = xs[k];
                ksl[k] = sl;
            }
            bool ok = s.ns == ns;
            for (int q = 0; q < ns && ok; ++q) ok = s.src[q] == src[q];
            for (int k = 0; k < 8 && ok; ++k) ok = s.ksl[k] == ksl[k];
            bad += !ok;
            ++n;
        }
    check(bad == 0, "xe_in_slots = the engine's slot loop on " + std::to_string(n) + " (matrix subset x aliasing) cases");
}

// ---- 4. bits, rms_norm_pe_m ---------------------------------------------------------------------------------------------
long long g_rms_cfg = 0, g_mix_cfg = 0, g_halfwords = 0;
struct RmsCase { int nj, m; size_t ldx; int ds; float eps; int map; };
// map 0: one shared input (nj 1); 1: three in order; 2: three permuted (in = y2, y0, y1)
void rms_case(const RmsCase &cs, uint16_t poison) {
    std::mt19937 rng(1000u + (uint32_t)(cs.nj * 131 + cs.m * 17 + cs.ds * 7 + cs.map) + (uint32_t)cs.ldx);
    const int mp = pe_mp(cs.m);
    std::vector<std::vector<float>> x(cs.nj), w(cs.nj), y(cs.nj), yl(cs.nj);
    NormDesc d;
    d.nj = cs.nj; d.m = cs.m; d.mp = mp; d.cols = 2304; d.eps = cs.eps;
    const void *ids[3] = {nullptr, nullptr, nullptr};
    for (int j = 0; j < cs.nj; ++j) {
        x[j].assign((size_t)(cs.m - 1) * cs.ldx + 2304 + 8, 0.0f);
        w[j].assign(2304, 0.0f);
        fill_rows(x[j], cs.ldx, cs.m, cs.ds, (uint32_t)j, rng);
        fill_weight(w[j], cs.ds, (uint32_t)j, rng);
        y[j].assign((size_t)cs.m * 2304, fbits(0xdeadbeefu));
        yl[j].assign((size_t)8 * 3072, fbits(0xdeadbeefu));
        d.j[j] = NormJobDesc{x[j].data(), cs.ldx, x[j].size(), w[j].data(), w[j].size(), y[j].data(), 2304, y[j].size(), yl[j].data(), yl[j].size()};
        ids[j] = y[j].data();
    }
    const std::vector<std::vector<float>> x0 = x, w0 = w;
    PeBuf cand(poison), ref(poison);
    const int perm[2][3] = {{0, 1, 2}, {2, 0, 1}};
    const Consumer k = make_consumer(cs.nj == 3, ids, cs.nj, perm[cs.map == 2 ? 1 : 0], cand.pe());
    const NormPlan p = admit_norm(d, k);
    check(p.route() == ROUTE_PE, std::string("rms plan PE-only: ") + p.why());
    if (p.route() != ROUTE_PE) return;
    check(p.slots() == cs.nj && p.groups() == cs.nj * cs.m, "rms plan: slots / grid");
    // the audit: reads = the inputs' rows and weights; halfword stores = the written slot spans
    Audit au;
    for (int j = 0; j < cs.nj; ++j) { add_range(au.rd, x[j].data(), x[j].size() * 4); add_range(au.rd, w[j].data(), 2304 * 4); }
    for (int s = 0; s < p.slots(); ++s) add_range(au.wr16, cand.pe() + (size_t)s * XE_SLOT, pe_span(mp) * 2);
    au.seen.assign(PE_N, 0); au.pe_base = cand.pe(); au.pe_n = PE_N;
    g_audit = &au;
    run_rms<HostOps>(p);
    g_audit = nullptr;
    // the oracle: the incumbent's rows, then xd::splite<MP> of each slot's input
    for (int j = 0; j < cs.nj; ++j) {
        const std::vector<float> yr = o_rms(x0[j].data(), cs.ldx, w0[j].data(), cs.m, cs.eps);
        o_splite(yr.data(), cs.m, mp, ref.pe() + (size_t)p.slot_of(j) * XE_SLOT);
    }
    // the engine's slot assignment of each job (independently: slot s holds the input of the first XE matrix reading it)
    const SlotMap sm = xe_in_slots(k.xe, k.in);
    for (int j = 0; j < cs.nj; ++j) check(sm.src[p.slot_of(j)] == ids[j], "job j's parts in the slot the XE launch reads for y[j]");
    const std::string tag = "rms nj " + std::to_string(cs.nj) + " m " + std::to_string(cs.m) + " ldx " + std::to_string(cs.ldx) +
                            " data " + std::to_string(cs.ds) + " map " + std::to_string(cs.map);
    check(diff16(cand.v, ref.v) == 0, tag + ": every halfword of xdPe and its red zones = splite of the incumbent's rows");
    long zeros_bad = 0;
    for (int j = 0; j < cs.nj; ++j)
        for (int t = cs.m; t < mp; ++t)
            for (int kk = 0; kk < 2304; ++kk)
                for (int part = 0; part < 3; ++part)
                    zeros_bad += cand.pe()[(size_t)p.slot_of(j) * XE_SLOT + part * pe_plane(mp) + pe_index(mp, t, kk)] != 0;
    check(zeros_bad == 0, tag + ": padded rows m..mp-1 zero");
    const long want = (long)cs.nj * 2304 * 3 * mp;
    long once = 0;
    for (uint8_t s : au.seen) once += s == 1;
    check(au.bad_ld == 0 && au.bad_st16 == 0 && au.n_st32 == 0 && au.n_st16 == want && once == want,
          tag + ": audit (loads in range, halfword stores only, each part written once, no FP32 store)");
    for (int j = 0; j < cs.nj; ++j) {
        check(diff32(x[j].data(), x0[j].data(), x[j].size()) == 0 && diff32(w[j].data(), w0[j].data(), 2304) == 0, tag + ": inputs unchanged");
        long poisoned = 0;
        for (float v : y[j]) poisoned += bits(v) != 0xdeadbeefu;
        for (float v : yl[j]) poisoned += bits(v) != 0xdeadbeefu;
        check(poisoned == 0, tag + ": the dead y / yl keep their poison");
    }
    digest16(cand.v.data(), cand.v.size());
    g_halfwords += (long long)cand.v.size();
    ++g_rms_cfg;
}
void test_rms_bits() {
    for (uint16_t poison : {(uint16_t)0xffff, (uint16_t)0x5a5a})
        for (int nj : {1, 3})
            for (int m = 2; m <= 8; ++m)
                for (size_t ldx : {(size_t)2304, (size_t)2308})
                    for (int ds = 0; ds < NDATA; ++ds)
                        for (float eps : {1e-6f, 1e-5f})
                            for (int map : {0, 1, 2}) {
                                if ((nj == 1) != (map == 0)) continue;
                                rms_case(RmsCase{nj, m, ldx, ds, eps, map}, poison);
                            }
}

// ---- 5. bits, mix_live_pe_m ---------------------------------------------------------------------------------------------
constexpr int MT = 12, MNQA = 19, MSLOT = 8, MK = 3;
constexpr int BSLOT[4] = {5, 2, 7, 1};
struct MixBufs {
    std::vector<std::vector<float>> st;
    std::vector<float> qtab, tinv, tsc;
    std::vector<uint64_t> qall, qall_h; // the card's qall (here host memory) and the host copy the plan checks
    std::vector<size_t> qext;           // floats readable from each qall row
    std::vector<std::vector<float>> w, y, yl;
};
struct MixCase { int ns, m, nq; bool save; int t0, ds; size_t ld; };
void mix_setup(const MixCase &cs, MixBufs &b, std::mt19937 &rng) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    b.st.assign(cs.ns, std::vector<float>((size_t)MT * cs.ld + 4, 0.0f));
    for (int s = 0; s < cs.ns; ++s) {
        fill_rows(b.st[s], cs.ld, MT, cs.ds == 4 ? 0 : cs.ds, (uint32_t)(s * 3), rng);
        if (cs.ds == 1 && s == cs.ns - 1) // the current state zero on some rows: cis = 1 / sqrt(1e-6)
            for (int r = 0; r < MT; r += 2) std::fill(b.st[s].begin() + (long)r * (long)cs.ld, b.st[s].begin() + (long)r * (long)cs.ld + 2304, 0.0f);
    }
    b.qtab.assign((size_t)MNQA * 2304, 0.0f);
    for (auto &v : b.qtab) v = nd(rng);
    b.qall.resize(MNQA);
    for (int q = 0; q < MNQA; ++q) b.qall[q] = (uint64_t)reinterpret_cast<uintptr_t>(b.qtab.data() + (size_t)q * 2304);
    b.qall_h = b.qall;
    b.qext.resize(MNQA);
    for (int q = 0; q < MNQA; ++q) b.qext[q] = (size_t)(MNQA - q) * 2304;
    b.tinv.assign((size_t)MSLOT * MT, 0.0f);
    b.tsc.assign((size_t)MSLOT * MT * MNQA, 0.0f);
    std::uniform_real_distribution<float> ud(0.5f, 2.0f);
    for (auto &v : b.tinv) v = ud(rng);
    for (auto &v : b.tsc) v = 30.0f * nd(rng);
    if (cs.ds == 4) { // table specials: +-Inf / NaN scores, -0 / subnormal scales
        for (size_t i = 0; i < b.tsc.size(); i += 37) b.tsc[i] = i % 3 == 0 ? INFINITY : i % 3 == 1 ? -INFINITY : fbits(0x7fc00077u);
        for (size_t i = 0; i < b.tinv.size(); i += 5) b.tinv[i] = i % 2 ? -0.0f : std::ldexp(1.0f, -140);
    }
    b.w.assign(cs.nq, std::vector<float>(2304, 0.0f));
    for (int j = 0; j < cs.nq; ++j) fill_weight(b.w[j], cs.ds, (uint32_t)(j + 11), rng);
    b.y.assign(cs.nq, std::vector<float>((size_t)8 * 2304, fbits(0xdeadbeefu)));
    b.yl.assign(cs.nq, std::vector<float>((size_t)8 * 3072, fbits(0xdeadbeefu)));
}
MixDesc mix_desc_of(const MixCase &cs, MixBufs &b) {
    MixDesc d;
    d.ns = cs.ns;
    for (int s = 0; s < cs.ns; ++s) { d.st[s] = b.st[s].data(); d.st_cap[s] = b.st[s].size(); }
    for (int s = 0; s + 1 < cs.ns; ++s) d.slot[s] = BSLOT[s];
    d.ld = cs.ld; d.t0 = cs.t0; d.m = cs.m; d.mp = pe_mp(cs.m); d.cols = 2304;
    d.qi0 = cs.nq == 1 ? 4 : 9;
    d.query = b.qtab.data() + (size_t)d.qi0 * 2304; d.q_cap = (size_t)cs.nq * 2304; d.nq = cs.nq;
    d.tinv = b.tinv.data(); d.tsc = b.tsc.data(); d.T = MT; d.NQA = MNQA; d.slot_cap = MSLOT;
    d.mk_slot = cs.save ? MK : -1; d.qall = b.qall.data(); d.qall_cap = b.qall.size(); d.qall_host = b.qall_h.data(); d.qall_ext = b.qext.data();
    for (int j = 0; j < cs.nq; ++j) {
        d.w[j] = b.w[j].data(); d.w_cap[j] = 2304;
        d.y[j] = b.y[j].data(); d.y_cap[j] = b.y[j].size();
        d.yl[j] = b.yl[j].data(); d.yl_cap[j] = b.yl[j].size();
    }
    d.eps = 1e-6f;
    return d;
}
OMix omix_of(const MixDesc &d) {
    OMix o{};
    o.ns = d.ns; o.nq = d.nq; o.m = d.m; o.t0 = d.t0; o.T = d.T; o.NQA = d.NQA; o.qi0 = d.qi0; o.mk = d.mk_slot; o.ld = d.ld;
    for (int s = 0; s < d.ns; ++s) o.st[s] = d.st[s];
    for (int s = 0; s + 1 < d.ns; ++s) o.slot[s] = d.slot[s];
    o.query = d.query; o.tinv = d.tinv; o.tsc = d.tsc;
    for (int j = 0; j < d.nq; ++j) o.w[j] = d.w[j];
    o.eps = d.eps;
    return o;
}
void mix_case(const MixCase &cs, uint16_t poison) {
    std::mt19937 rng(5000u + (uint32_t)(cs.ns * 1009 + cs.m * 101 + cs.nq * 31 + cs.t0 * 7 + cs.ds * 3 + (cs.save ? 1 : 0)));
    MixBufs b;
    mix_setup(cs, b, rng);
    const MixDesc d = mix_desc_of(cs, b);
    const OMix om = omix_of(d);
    const std::vector<float> tinv0 = b.tinv, tsc0 = b.tsc, q0 = b.qtab;
    const std::vector<std::vector<float>> st0 = b.st;
    PeBuf cand(poison), ref(poison);
    const void *ids[3] = {b.y[0].data(), cs.nq == 3 ? b.y[1].data() : nullptr, cs.nq == 3 ? b.y[2].data() : nullptr};
    const int perm[3] = {0, 1, 2};
    const Consumer k = make_consumer(cs.nq == 3, ids, cs.nq == 3 ? 3 : 1, perm, cand.pe());
    const MixPlan p = admit_mix(d, k);
    check(p.route() == ROUTE_PE, std::string("mix plan PE-only: ") + p.why());
    if (p.route() != ROUTE_PE) return;
    const int ngq = (MNQA + QG - 1) / QG;
    check(p.save() == cs.save && p.groups() == cs.nq * cs.m + (cs.save ? cs.m * ngq : 0), "mix plan: grid nq * m (+ m * ceil(NQA / 8))");
    Audit au;
    for (int s = 0; s < cs.ns; ++s) add_range(au.rd, b.st[s].data() + (size_t)cs.t0 * cs.ld, ((size_t)(cs.m - 1) * cs.ld + 2304) * 4);
    add_range(au.rd, d.query, (size_t)cs.nq * 2304 * 4);
    for (int j = 0; j < cs.nq; ++j) add_range(au.rd, b.w[j].data(), 2304 * 4);
    for (int s = 0; s + 1 < cs.ns; ++s) {
        const size_t r0 = (size_t)BSLOT[s] * MT + cs.t0;
        add_range(au.rd, b.tinv.data() + r0, (size_t)cs.m * 4);
        add_range(au.rd, b.tsc.data() + r0 * MNQA + d.qi0, ((size_t)(cs.m - 1) * MNQA + cs.nq) * 4);
    }
    if (cs.save) {
        add_range(au.rd, b.qall.data(), MNQA * 8);
        add_range(au.rd, b.qtab.data(), b.qtab.size() * 4);
        const size_t r0 = (size_t)MK * MT + cs.t0;
        add_range(au.wr32, b.tinv.data() + r0, (size_t)cs.m * 4);
        add_range(au.wr32, b.tsc.data() + r0 * MNQA, (size_t)cs.m * MNQA * 4);
    }
    for (int s = 0; s < p.slots(); ++s) add_range(au.wr16, cand.pe() + (size_t)s * XE_SLOT, pe_span(d.mp) * 2);
    au.seen.assign(PE_N, 0); au.pe_base = cand.pe(); au.pe_n = PE_N;
    g_audit = &au;
    run_mix<HostOps>(p);
    g_audit = nullptr;
    std::vector<float> tinv_r = tinv0, tsc_r = tsc0;
    OMix om0 = om;
    for (int s = 0; s < cs.ns; ++s) om0.st[s] = st0[s].data();
    om0.query = q0.data() + (size_t)d.qi0 * 2304; om0.tinv = tinv0.data(); om0.tsc = tsc0.data();
    for (int j = 0; j < cs.nq; ++j) {
        const std::vector<float> yr = o_mix(om0, j);
        o_splite(yr.data(), cs.m, d.mp, ref.pe() + (size_t)p.slot_of(j) * XE_SLOT);
    }
    if (cs.save) {
        std::vector<const float *> qr(MNQA);
        for (int q = 0; q < MNQA; ++q) qr[q] = q0.data() + (size_t)q * 2304;
        o_save(om0, qr.data(), tinv_r.data(), tsc_r.data());
    }
    const std::string tag = "mix ns " + std::to_string(cs.ns) + " m " + std::to_string(cs.m) + " nq " + std::to_string(cs.nq) +
                            (cs.save ? " save" : "") + " t0 " + std::to_string(cs.t0) + " data " + std::to_string(cs.ds);
    check(diff16(cand.v, ref.v) == 0, tag + ": every halfword of xdPe and its red zones = splite of the incumbent's rows");
    check(diff32(b.tinv.data(), tinv_r.data(), tinv_r.size()) == 0 && diff32(b.tsc.data(), tsc_r.data(), tsc_r.size()) == 0,
          tag + ": the table: role B's rows = fz::mix_fused's, the rest unchanged");
    const long want = (long)cs.nq * 2304 * 3 * d.mp;
    long once = 0;
    for (uint8_t s : au.seen) once += s == 1;
    const long want32 = cs.save ? (long)cs.m * (1 + MNQA) : 0;
    check(au.bad_ld == 0 && au.bad_st16 == 0 && au.bad_st32 == 0 && au.n_st16 == want && once == want && au.n_st32 == want32,
          tag + ": audit (loads in range, each part written once, FP32 stores only role B's table rows)");
    long changed = 0, poisoned = 0;
    for (int s = 0; s < cs.ns; ++s) changed += diff32(b.st[s].data(), st0[s].data(), st0[s].size());
    changed += diff32(b.qtab.data(), q0.data(), q0.size());
    for (int j = 0; j < cs.nq; ++j) {
        for (float v : b.y[j]) poisoned += bits(v) != 0xdeadbeefu;
        for (float v : b.yl[j]) poisoned += bits(v) != 0xdeadbeefu;
    }
    check(changed == 0 && poisoned == 0, tag + ": states / queries unchanged, the dead y / yl keep their poison");
    digest16(cand.v.data(), cand.v.size());
    digest32(b.tinv.data(), b.tinv.size());
    digest32(b.tsc.data(), b.tsc.size());
    g_halfwords += (long long)cand.v.size();
    ++g_mix_cfg;
}
void test_mix_bits() {
    for (uint16_t poison : {(uint16_t)0xffff, (uint16_t)0x5a5a})
        for (int ns = 2; ns <= 5; ++ns)
            for (int m = 2; m <= 8; ++m)
                for (int nq : {1, 3})
                    for (bool save : {false, true})
                        for (int t0 : {0, 3})
                            for (int ds = 0; ds < NDATA; ++ds) {
                                if (poison == 0x5a5a && (t0 == 3 || (ds != 0 && ds != 3))) continue; // (the second poison: a subset)
                                mix_case(MixCase{ns, m, nq, save, t0, ds, (size_t)(t0 == 3 ? 2308 : 2304)}, poison);
                            }
}

// ---- 6. plans ---------------------------------------------------------------------------------------------------------
struct NormFix {
    std::vector<float> x[3], w[3], y[3], yl[3];
    std::vector<uint16_t> pe = std::vector<uint16_t>(PE_N + 64, 0);
    NormDesc d;
    Consumer k;
    explicit NormFix(int nj, int m) {
        d.nj = nj; d.m = m; d.mp = pe_mp(m); d.cols = 2304; d.eps = 1e-6f;
        const void *ids[3] = {nullptr, nullptr, nullptr};
        for (int j = 0; j < nj; ++j) {
            x[j].assign((size_t)m * 2304, 1.0f); w[j].assign(2304, 1.0f); y[j].assign((size_t)m * 2304, 0.0f);
            yl[j].assign((size_t)m * ink::xlane_floats(2304), 0.0f);
            d.j[j] = NormJobDesc{x[j].data(), 2304, x[j].size(), w[j].data(), 2304, y[j].data(), 2304, y[j].size(), yl[j].data(), yl[j].size()};
            ids[j] = y[j].data();
        }
        const int perm[3] = {0, 1, 2};
        k = make_consumer(nj == 3, ids, nj, perm, pe.data());
    }
};
struct MixFix {
    MixCase cs;
    MixBufs b;
    std::vector<uint16_t> pe = std::vector<uint16_t>(PE_N + 64, 0);
    MixDesc d;
    Consumer k;
    explicit MixFix(int ns, int nq, bool save, int m = 4) : cs{ns, m, nq, save, 0, 0, 2304} {
        std::mt19937 rng(3);
        mix_setup(cs, b, rng);
        d = mix_desc_of(cs, b);
        const void *ids[3] = {b.y[0].data(), nq == 3 ? b.y[1].data() : nullptr, nq == 3 ? b.y[2].data() : nullptr};
        const int perm[3] = {0, 1, 2};
        k = make_consumer(nq == 3, ids, nq == 3 ? 3 : 1, perm, pe.data());
    }
};
bool has(const char *why, const char *part) { return why && std::strstr(why, part) != nullptr; }
template <class Plan, class Desc, class Fn>
void expect(const char *name, const Desc &d, const Consumer &k, Fn plan, Route r, const char *part) {
    const Plan p = plan(d, k);
    check(p.route() == r && has(p.why(), part), std::string(name) + ": route " + route_name(p.route()) + " (" + p.why() + "), want " +
                                                     route_name(r) + " (" + part + ")");
}
void test_norm_plans() {
    const auto pn = [](const NormDesc &d, const Consumer &k) { return plan_norm(d, k); };
    const auto E3 = [&](const char *nm, const std::function<void(NormFix &)> &mut, Route r, const char *part, int nj = 3, int m = 4) {
        NormFix f(nj, m);
        mut(f);
        expect<NormPlan>(nm, f.d, f.k, pn, r, part);
        bool threw = false;
        try { (void)admit_norm(f.d, f.k); } catch (const std::runtime_error &) { threw = true; }
        check(threw == (r == ROUTE_MALFORMED), std::string(nm) + ": admit_norm throws exactly on a malformed call");
    };
    E3("valid 3 jobs", [](NormFix &) {}, ROUTE_PE, "PE-only");
    E3("valid 1 job (window)", [](NormFix &) {}, ROUTE_PE, "PE-only", 1);
    for (int m = 2; m <= 8; ++m) E3("valid m", [](NormFix &) {}, ROUTE_PE, "PE-only", 3, m);
    E3("0 jobs", [](NormFix &f) { f.d.nj = 0; }, ROUTE_MALFORMED, "jobs outside");
    E3("4 jobs", [](NormFix &f) { f.d.nj = 4; }, ROUTE_MALFORMED, "jobs outside");
    E3("m 0", [](NormFix &f) { f.d.m = 0; }, ROUTE_MALFORMED, "no row");
    E3("m 1", [](NormFix &f) { f.d.m = 1; f.d.mp = 1; }, ROUTE_FALLBACK, "2..8-row");
    E3("m 9 beyond the input rows", [](NormFix &f) { f.d.m = 9; f.d.mp = 16; }, ROUTE_MALFORMED, "input extent");
    E3("m 9", [](NormFix &f) {
        f.d.m = 9; f.d.mp = 16;
        for (int j = 0; j < 3; ++j) { // (9 rows of input, output and lane-order output; the consumer names the new outputs)
            f.x[j].assign((size_t)9 * 2304, 1.0f); f.d.j[j].x = f.x[j].data(); f.d.j[j].x_cap = f.x[j].size();
            f.y[j].assign((size_t)9 * 2304, 0.0f); f.d.j[j].y = f.y[j].data(); f.d.j[j].y_cap = f.y[j].size(); f.k.in[j] = f.y[j].data();
            f.yl[j].assign((size_t)9 * ink::xlane_floats(2304), 0.0f); f.d.j[j].yl = f.yl[j].data(); f.d.j[j].yl_cap = f.yl[j].size();
        }
    }, ROUTE_FALLBACK, "2..8-row");
    E3("m 9 beyond the output rows", [](NormFix &f) { f.d.m = 9; f.d.mp = 16; for (int j = 0; j < 3; ++j) { f.x[j].assign((size_t)9 * 2304, 1.0f); f.d.j[j].x = f.x[j].data(); f.d.j[j].x_cap = f.x[j].size(); } }, ROUTE_MALFORMED, "output extent");
    E3("mp 3 for m 3", [](NormFix &f) { f.d.m = 3; f.d.mp = 3; }, ROUTE_MALFORMED, "pe_mp");
    E3("mp 4 for m 5", [](NormFix &f) { f.d.m = 5; f.d.mp = 4; }, ROUTE_MALFORMED, "pe_mp");
    E3("mp 8 for m 4", [](NormFix &f) { f.d.mp = 8; }, ROUTE_MALFORMED, "pe_mp");
    E3("cols 0", [](NormFix &f) { f.d.cols = 0; }, ROUTE_MALFORMED, "row length");
    E3("cols 4096", [](NormFix &f) { f.d.cols = 4096; }, ROUTE_MALFORMED, "row length");
    E3("cols 2048", [](NormFix &f) { f.d.cols = 2048; }, ROUTE_FALLBACK, "not 2304");
    E3("cols 2300 (XE launch can't take it)", [](NormFix &f) { f.d.cols = 2300; }, ROUTE_MALFORMED, "multiple of 256");
    E3("x null", [](NormFix &f) { f.d.j[1].x = nullptr; }, ROUTE_MALFORMED, "input rows missing");
    E3("x misaligned", [](NormFix &f) { f.d.j[2].x = reinterpret_cast<const float *>(reinterpret_cast<const char *>(f.x[2].data()) + 2); }, ROUTE_MALFORMED, "aligned");
    E3("ldx < cols", [](NormFix &f) { f.d.j[0].ldx = 2300; }, ROUTE_MALFORMED, "row stride");
    E3("x extent short by 1", [](NormFix &f) { f.d.j[0].x_cap -= 1; }, ROUTE_MALFORMED, "input extent");
    E3("x extent with stride", [](NormFix &f) { f.d.j[0].ldx = 2308; }, ROUTE_MALFORMED, "input extent");
    E3("w null", [](NormFix &f) { f.d.j[1].w = nullptr; }, ROUTE_FALLBACK, "without a norm weight");
    E3("w misaligned", [](NormFix &f) { f.d.j[1].w = reinterpret_cast<const float *>(reinterpret_cast<const char *>(f.w[1].data()) + 1); }, ROUTE_MALFORMED, "weight not 4-byte");
    E3("w extent short", [](NormFix &f) { f.d.j[1].w_cap = 2303; }, ROUTE_MALFORMED, "weight extent");
    E3("y null", [](NormFix &f) { f.d.j[0].y = nullptr; }, ROUTE_MALFORMED, "output identity");
    E3("y shared", [](NormFix &f) { f.d.j[2].y = f.d.j[0].y; }, ROUTE_MALFORMED, "share one output");
    E3("xdPe null", [](NormFix &f) { f.k.xdPe = nullptr; }, ROUTE_MALFORMED, "xdPe missing");
    E3("xdPe misaligned", [](NormFix &f) { f.k.xdPe = f.pe.data() + 4; }, ROUTE_MALFORMED, "16-byte");
    E3("xdPe extent short", [](NormFix &f) { f.k.pe_cap = 2 * XE_SLOT + pe_span(4) - 1; }, ROUTE_MALFORMED, "xdPe extent");
    E3("xdPe extent exact", [](NormFix &f) { f.k.pe_cap = 2 * XE_SLOT + pe_span(4); }, ROUTE_PE, "PE-only");
    E3("xdPe over input rows", [](NormFix &f) { f.x[1].assign(XE_SLOT, 1.0f); f.d.j[1].x = f.x[1].data(); f.d.j[1].x_cap = f.x[1].size(); f.k.xdPe = reinterpret_cast<uint16_t *>(f.x[1].data()); }, ROUTE_MALFORMED, "overlaps an input");
    E3("xdPe over a weight (slot 2)", [](NormFix &f) { f.d.j[0].w = reinterpret_cast<const float *>(f.pe.data() + 2 * XE_SLOT + 1000); f.d.j[0].w_cap = 2304; }, ROUTE_MALFORMED, "overlaps an input");
    E3("weight just past slot 2's span", [](NormFix &f) { f.d.j[0].w = reinterpret_cast<const float *>(f.pe.data() + 2 * XE_SLOT + pe_span(4)); f.d.j[0].w_cap = 2304; }, ROUTE_PE, "PE-only");
    E3("no XE launch", [](NormFix &f) { f.k.launch = false; }, ROUTE_FALLBACK, "no XE attention-input launch");
    E3("other reader", [](NormFix &f) { f.k.other_reader = true; }, ROUTE_FALLBACK, "another reader");
    E3("mixed format (p 22: Q5_K attn_q)", [](NormFix &f) { f.k.xe[0] = false; }, ROUTE_FALLBACK, "mixed-format");
    E3("XE matrix not present", [](NormFix &f) { f.k.present[3] = false; }, ROUTE_MALFORMED, "not present");
    E3("q absent (not XE, not present)", [](NormFix &f) { f.k.present[0] = f.k.xe[0] = false; }, ROUTE_PE, "PE-only");
    E3("no XE matrix", [](NormFix &f) { for (int k = 0; k < NMAT; ++k) f.k.present[k] = f.k.xe[k] = false; }, ROUTE_FALLBACK, "no XE matrix");
    E3("slot input not an output", [](NormFix &f) { f.k.in[1] = f.x[0].data(); }, ROUTE_FALLBACK, "not an output");
    E3("output unread", [](NormFix &f) { f.k.in[2] = f.k.in[1]; }, ROUTE_FALLBACK, "no XE matrix reads");
    E3("consumer in[] null", [](NormFix &f) { f.k.in[2] = nullptr; }, ROUTE_MALFORMED, "consumer input pointer");
    E3("window: 1 job, 1 slot", [](NormFix &) {}, ROUTE_PE, "PE-only", 1, 7);
    // the incumbent's outputs y / yl: extents, alignment, overlaps (on the PE-only and on the fallback route)
    const auto in_pe = [](NormFix &f, size_t halfwords) { return reinterpret_cast<const float *>(f.pe.data() + halfwords); };
    const auto rename = [](NormFix &f, int j, const float *y) { f.d.j[j].y = y; f.k.in[j] = y; }; // (keep the consumer's identity)
    E3("y misaligned", [&](NormFix &f) { rename(f, 1, reinterpret_cast<const float *>(reinterpret_cast<const char *>(f.y[1].data()) + 2)); }, ROUTE_MALFORMED, "output rows (y) not 4-byte");
    E3("ldy < cols", [](NormFix &f) { f.d.j[0].ldy = 2300; }, ROUTE_MALFORMED, "output row stride");
    E3("y extent short by 1", [](NormFix &f) { f.d.j[2].y_cap -= 1; }, ROUTE_MALFORMED, "output extent");
    E3("y extent with ldy 2308", [](NormFix &f) { f.d.j[2].ldy = 2308; }, ROUTE_MALFORMED, "output extent");
    E3("yl misaligned", [](NormFix &f) { f.d.j[1].yl = reinterpret_cast<const float *>(reinterpret_cast<const char *>(f.yl[1].data()) + 2); }, ROUTE_MALFORMED, "lane-order output (yl) not 4-byte");
    E3("yl extent short by 1", [](NormFix &f) { f.d.j[0].yl_cap -= 1; }, ROUTE_MALFORMED, "lane-order output (yl) extent");
    E3("no yl (a one-token step's producer): fine", [](NormFix &f) { for (int j = 0; j < 3; ++j) { f.d.j[j].yl = nullptr; f.d.j[j].yl_cap = 0; } }, ROUTE_PE, "PE-only");
    E3("y over another job's yl", [](NormFix &f) { f.d.j[2].yl = f.d.j[0].y; }, ROUTE_MALFORMED, "two outputs");
    E3("yl over another job's yl", [](NormFix &f) { f.d.j[1].yl = f.d.j[0].yl + 8; }, ROUTE_MALFORMED, "two outputs");
    E3("xdPe over y (PE-only route)", [&](NormFix &f) { rename(f, 1, in_pe(f, XE_SLOT + 64)); }, ROUTE_MALFORMED, "overlaps an output y / yl");
    E3("xdPe over yl (PE-only route)", [&](NormFix &f) { f.d.j[0].yl = in_pe(f, 2 * XE_SLOT + 8); }, ROUTE_MALFORMED, "overlaps an output y / yl");
    E3("xdPe over y (fallback: other reader)", [&](NormFix &f) { f.k.other_reader = true; rename(f, 2, in_pe(f, 2 * XE_SLOT)); }, ROUTE_MALFORMED, "overlaps an output y / yl");
    E3("xdPe over yl (fallback: mixed format)", [&](NormFix &f) { f.k.xe[0] = false; f.d.j[2].yl = in_pe(f, 16); }, ROUTE_MALFORMED, "overlaps an output y / yl");
    E3("xdPe over y (fallback: 1 job, window)", [&](NormFix &f) { f.k.other_reader = true; f.d.j[0].y = in_pe(f, 0); f.k.in[0] = f.k.in[1] = f.k.in[2] = f.d.j[0].y; }, ROUTE_MALFORMED, "overlaps an output y / yl", 1);
    E3("y just past slot 2's span", [&](NormFix &f) { rename(f, 2, in_pe(f, 2 * XE_SLOT + pe_span(4))); }, ROUTE_PE, "PE-only");
    E3("yl just past slot 0's span", [&](NormFix &f) { f.d.j[1].yl = in_pe(f, pe_span(4)); }, ROUTE_PE, "PE-only");
    E3("1 row: xdPe unused, y in it (fallback)", [&](NormFix &f) { f.d.m = 1; f.d.mp = 1; rename(f, 0, in_pe(f, 0)); }, ROUTE_FALLBACK, "2..8-row");
    // the plan's call
    {
        NormFix f(3, 5);
        const NormPlan p = plan_norm(f.d, f.k);
        bool ok = p.route() == ROUTE_PE && p.call().nj == 3 && p.call().m == 5 && p.call().mp == 8 && p.groups() == 15;
        for (int j = 0; j < 3; ++j) ok = ok && p.call().x[j] == f.x[j].data() && p.call().w[j] == f.w[j].data() && p.call().ldx[j] == 2304 &&
                                         p.call().pe[j] == f.pe.data() + (size_t)j * XE_SLOT && p.slot_of(j) == j;
        check(ok, "plan_norm's call: inputs, weights, strides, slots j * xe_slot(), grid nj * m");
        int seen[15] = {};
        for (int g = 0; g < 15; ++g) ++seen[(g / 5) * 5 + g % 5];
        bool bij = true;
        for (int v : seen) bij = bij && v == 1;
        check(bij, "work-group g -> (job g / m, row g % m): fz::rms_norm_multi's order, a bijection");
    }
}
void test_mix_plans() {
    const auto pm = [](const MixDesc &d, const Consumer &k) { return plan_mix(d, k); };
    const auto E3 = [&](const char *nm, const std::function<void(MixFix &)> &mut, Route r, const char *part, int ns = 4, int nq = 3, bool save = true) {
        MixFix f(ns, nq, save);
        mut(f);
        expect<MixPlan>(nm, f.d, f.k, pm, r, part);
        bool threw = false;
        try { (void)admit_mix(f.d, f.k); } catch (const std::runtime_error &) { threw = true; }
        check(threw == (r == ROUTE_MALFORMED), std::string(nm) + ": admit_mix throws exactly on a malformed call");
    };
    for (int ns = 2; ns <= 5; ++ns)
        for (int nq : {1, 3})
            for (bool sv : {false, true}) E3("valid", [](MixFix &) {}, ROUTE_PE, sv ? "save role" : "PE-only", ns, nq, sv);
    E3("ns 0", [](MixFix &f) { f.d.ns = 0; }, ROUTE_MALFORMED, "states outside");
    E3("ns 13", [](MixFix &f) { f.d.ns = 13; }, ROUTE_MALFORMED, "states outside");
    E3("ns 1", [](MixFix &f) { f.d.ns = 1; f.d.st[0] = f.d.st[3]; }, ROUTE_FALLBACK, "live states");
    E3("ns 6", [](MixFix &f) { f.d.ns = 6; f.d.st[5] = f.d.st[3]; f.d.st_cap[5] = f.d.st_cap[3]; f.d.slot[4] = 0; f.d.slot[3] = 6; f.d.st[3] = f.d.st[0]; f.d.st_cap[3] = f.d.st_cap[0]; f.d.st[4] = f.d.st[1]; f.d.st_cap[4] = f.d.st_cap[1]; }, ROUTE_FALLBACK, "live states");
    E3("nq 0", [](MixFix &f) { f.d.nq = 0; }, ROUTE_MALFORMED, "queries outside");
    E3("nq 4", [](MixFix &f) { f.d.nq = 4; }, ROUTE_MALFORMED, "queries outside");
    E3("m 0", [](MixFix &f) { f.d.m = 0; }, ROUTE_MALFORMED, "no row");
    E3("m 1", [](MixFix &f) { f.d.m = 1; f.d.mp = 1; }, ROUTE_FALLBACK, "2..8-row");
    E3("m 9", [](MixFix &f) {
        f.d.m = 9; f.d.mp = 9;
        for (int j = 0; j < 3; ++j) { f.b.y[j].assign((size_t)9 * 2304, 0.0f); f.d.y[j] = f.b.y[j].data(); f.d.y_cap[j] = f.b.y[j].size(); f.k.in[j] = f.d.y[j]; }
    }, ROUTE_FALLBACK, "2..8-row");
    E3("m 9 beyond the output rows", [](MixFix &f) { f.d.m = 9; f.d.mp = 9; }, ROUTE_MALFORMED, "norm output (y) extent");
    E3("mp 2 for m 4", [](MixFix &f) { f.d.mp = 2; }, ROUTE_MALFORMED, "pe_mp");
    E3("cols 2048", [](MixFix &f) { f.d.cols = 2048; }, ROUTE_FALLBACK, "not 2304");
    E3("cols 3328", [](MixFix &f) { f.d.cols = 3328; }, ROUTE_MALFORMED, "row length");
    E3("T 0", [](MixFix &f) { f.d.T = 0; }, ROUTE_MALFORMED, "table geometry");
    E3("NQA 0", [](MixFix &f) { f.d.NQA = 0; }, ROUTE_MALFORMED, "table geometry");
    E3("slot_cap 0", [](MixFix &f) { f.d.slot_cap = 0; }, ROUTE_MALFORMED, "slot capacity");
    E3("t0 + m > T", [](MixFix &f) { f.d.t0 = MT - 3; }, ROUTE_MALFORMED, "outside the table");
    E3("t0 < 0", [](MixFix &f) { f.d.t0 = -1; }, ROUTE_MALFORMED, "outside the table");
    E3("qi0 + nq > NQA", [](MixFix &f) { f.d.qi0 = MNQA - 2; }, ROUTE_MALFORMED, "query table index");
    E3("ld 0", [](MixFix &f) { f.d.ld = 0; }, ROUTE_MALFORMED, "row stride");
    E3("ld 2300", [](MixFix &f) { f.d.ld = 2300; }, ROUTE_FALLBACK, "row stride");
    E3("ld 2306", [](MixFix &f) { f.d.ld = 2306; }, ROUTE_FALLBACK, "row stride");
    E3("state null", [](MixFix &f) { f.d.st[1] = nullptr; }, ROUTE_MALFORMED, "state row missing");
    E3("state 4-byte misaligned", [](MixFix &f) { f.d.st[1] = reinterpret_cast<const float *>(reinterpret_cast<const char *>(f.d.st[1]) + 2); }, ROUTE_MALFORMED, "state row missing");
    E3("state not 16-byte aligned", [](MixFix &f) { f.d.st[2] += 1; f.d.st_cap[2] -= 1; }, ROUTE_FALLBACK, "16-byte");
    E3("state extent short", [](MixFix &f) { f.d.st_cap[0] = (size_t)3 * 2304 + 2303; }, ROUTE_MALFORMED, "state extent");
    E3("query null", [](MixFix &f) { f.d.query = nullptr; }, ROUTE_MALFORMED, "query rows missing");
    E3("query extent short", [](MixFix &f) { f.d.q_cap = 3 * 2304 - 1; }, ROUTE_MALFORMED, "query extent");
    E3("tinv null", [](MixFix &f) { f.d.tinv = nullptr; }, ROUTE_MALFORMED, "table (tinv");
    E3("block slot >= slot_cap", [](MixFix &f) { f.d.slot[1] = MSLOT; }, ROUTE_MALFORMED, "live block's table slot");
    E3("block slot < 0", [](MixFix &f) { f.d.slot[0] = -1; }, ROUTE_MALFORMED, "live block's table slot");
    E3("save slot >= slot_cap", [](MixFix &f) { f.d.mk_slot = MSLOT; }, ROUTE_MALFORMED, "save slot outside");
    E3("save slot = a live block's", [](MixFix &f) { f.d.mk_slot = BSLOT[1]; }, ROUTE_MALFORMED, "live block's slot");
    E3("save without qall", [](MixFix &f) { f.d.qall = nullptr; }, ROUTE_MALFORMED, "qall missing");
    E3("qall misaligned", [](MixFix &f) { f.d.qall = reinterpret_cast<const uint64_t *>(reinterpret_cast<const char *>(f.d.qall) + 4); }, ROUTE_MALFORMED, "qall missing");
    E3("qall extent short", [](MixFix &f) { f.d.qall_cap = MNQA - 1; }, ROUTE_MALFORMED, "qall extent");
    E3("no save, qall null fine", [](MixFix &f) { f.d.mk_slot = -1; f.d.qall = nullptr; }, ROUTE_PE, "PE-only");
    E3("warm -1", [](MixFix &f) { f.d.nW = -1; }, ROUTE_MALFORMED, "negative warm");
    E3("warm 12", [](MixFix &f) { f.d.nW = 12; }, ROUTE_FALLBACK, "warm work-groups");
    E3("w null", [](MixFix &f) { f.d.w[2] = nullptr; }, ROUTE_FALLBACK, "without a norm weight");
    E3("w misaligned", [](MixFix &f) { f.d.w[0] = reinterpret_cast<const float *>(reinterpret_cast<const char *>(f.d.w[0]) + 2); }, ROUTE_MALFORMED, "weight not 4-byte");
    E3("w extent short", [](MixFix &f) { f.d.w_cap[1] = 100; }, ROUTE_MALFORMED, "weight extent");
    E3("y null", [](MixFix &f) { f.d.y[1] = nullptr; }, ROUTE_FALLBACK, "without an FP32 output");
    E3("y shared", [](MixFix &f) { f.d.y[2] = f.d.y[0]; }, ROUTE_MALFORMED, "share one output");
    E3("role B rows over a state row", [](MixFix &f) { f.d.tinv = const_cast<float *>(f.d.st[0]) + 4; }, ROUTE_MALFORMED, "role B's table rows");
    E3("role B rows over the query", [](MixFix &f) { f.d.tsc = const_cast<float *>(f.d.query) - (size_t)MK * MT * MNQA; }, ROUTE_MALFORMED, "role B");
    E3("xdPe over a state row", [](MixFix &f) { f.d.st[3] = reinterpret_cast<const float *>(f.pe.data() + XE_SLOT + 128); f.d.st_cap[3] = (size_t)MT * 2304; }, ROUTE_MALFORMED, "xdPe slot overlaps");
    E3("xdPe over the query", [](MixFix &f) { f.d.query = reinterpret_cast<const float *>(f.pe.data() + XE_SLOT + 64); }, ROUTE_MALFORMED, "xdPe slot overlaps");
    E3("xdPe over a weight", [](MixFix &f) { f.d.w[1] = reinterpret_cast<const float *>(f.pe.data() + 64); }, ROUTE_MALFORMED, "xdPe slot overlaps");
    E3("xdPe over role B's rows", [](MixFix &f) { f.d.tinv = reinterpret_cast<float *>(f.pe.data() + 8) - (size_t)MK * MT; }, ROUTE_MALFORMED, "overlaps");
    E3("xdPe over qall", [](MixFix &f) { f.d.qall = reinterpret_cast<const uint64_t *>(f.pe.data() + 2 * XE_SLOT); }, ROUTE_MALFORMED, "xdPe slot overlaps");
    E3("no XE launch", [](MixFix &f) { f.k.launch = false; }, ROUTE_FALLBACK, "no XE attention-input launch");
    E3("mixed format", [](MixFix &f) { f.k.xe[7] = false; }, ROUTE_FALLBACK, "mixed-format");
    E3("other reader", [](MixFix &f) { f.k.other_reader = true; }, ROUTE_FALLBACK, "another reader");
    E3("slot input not an output", [](MixFix &f) { f.k.in[0] = f.d.st[0]; }, ROUTE_FALLBACK, "not an output");
    E3("window nq 3: 2 outputs unread", [](MixFix &f) { f.k.in[1] = f.k.in[2] = f.k.in[0]; for (int k = 3; k < 5; ++k) f.k.present[k] = f.k.xe[k] = false; }, ROUTE_FALLBACK, "no XE matrix reads");
    // the incumbent's outputs y / yl / yp (fz::NormOut): extents, alignment, overlaps on the PE-only and fallback routes
    const auto in_pe = [](MixFix &f, size_t halfwords) { return reinterpret_cast<const float *>(f.pe.data() + halfwords); };
    const auto rename = [](MixFix &f, int j, const float *y) { f.d.y[j] = y; f.k.in[j] = y; };
    const auto addr = [](const void *p) { return (uint64_t)reinterpret_cast<uintptr_t>(p); };
    E3("y extent short by 1", [](MixFix &f) { f.d.y_cap[0] = (size_t)4 * 2304 - 1; }, ROUTE_MALFORMED, "norm output (y) extent");
    E3("y misaligned", [&](MixFix &f) { rename(f, 1, reinterpret_cast<const float *>(reinterpret_cast<const char *>(f.d.y[1]) + 2)); }, ROUTE_MALFORMED, "norm output (y) not 4-byte");
    E3("yl misaligned", [](MixFix &f) { f.d.yl[2] = reinterpret_cast<const float *>(reinterpret_cast<const char *>(f.d.yl[2]) + 1); }, ROUTE_MALFORMED, "lane-order output (yl) not 4-byte");
    E3("yl extent short by 1", [](MixFix &f) { f.d.yl_cap[1] = (size_t)4 * ink::xlane_floats(2304) - 1; }, ROUTE_MALFORMED, "lane-order output (yl) extent");
    E3("no yl: fine", [](MixFix &f) { for (int j = 0; j < 3; ++j) { f.d.yl[j] = nullptr; f.d.yl_cap[j] = 0; } }, ROUTE_PE, "save role");
    E3("yl over another query's y", [](MixFix &f) { f.d.yl[0] = f.d.y[2]; f.d.yl_cap[0] = f.d.y_cap[2]; }, ROUTE_MALFORMED, "two outputs");
    E3("y over role B's tsc rows", [](MixFix &f) { f.d.tsc = reinterpret_cast<float *>(reinterpret_cast<uintptr_t>(f.d.y[2]) - (size_t)MK * MT * MNQA * 4); }, ROUTE_MALFORMED, "overlaps role B");
    E3("xdPe over y (PE-only route)", [&](MixFix &f) { rename(f, 0, in_pe(f, XE_SLOT + 128)); }, ROUTE_MALFORMED, "overlaps an output y / yl");
    E3("xdPe over yl (PE-only route)", [&](MixFix &f) { f.d.yl[1] = in_pe(f, 2 * XE_SLOT + 4); }, ROUTE_MALFORMED, "overlaps an output y / yl");
    E3("xdPe over y (fallback: other reader)", [&](MixFix &f) { f.k.other_reader = true; rename(f, 2, in_pe(f, 0)); }, ROUTE_MALFORMED, "overlaps an output y / yl");
    E3("xdPe over yl (fallback: mixed format)", [&](MixFix &f) { f.k.xe[0] = false; f.d.yl[0] = in_pe(f, XE_SLOT); }, ROUTE_MALFORMED, "overlaps an output y / yl");
    E3("xdPe over yl (fallback: 6 states)", [&](MixFix &f) { f.d.ns = 6; f.d.st[5] = f.d.st[3]; f.d.st_cap[5] = f.d.st_cap[3]; f.d.slot[4] = 0; f.d.slot[3] = 6; f.d.st[3] = f.d.st[0]; f.d.st_cap[3] = f.d.st_cap[0]; f.d.st[4] = f.d.st[1]; f.d.st_cap[4] = f.d.st_cap[1]; f.d.yl[2] = in_pe(f, 64); }, ROUTE_MALFORMED, "overlaps an output y / yl");
    E3("y just past slot 2's span", [&](MixFix &f) { rename(f, 2, in_pe(f, 2 * XE_SLOT + pe_span(4))); }, ROUTE_PE, "save role");
    E3("yp with 4 rows (mlo::live_malformed)", [&](MixFix &f) { f.d.yp[0] = f.pe.data() + PE_N; }, ROUTE_MALFORMED, "bf16 parts (yp) of several tokens");
    E3("yp with 4 rows, no save role", [&](MixFix &f) { f.d.yp[2] = f.pe.data() + PE_N; }, ROUTE_MALFORMED, "bf16 parts (yp) of several tokens", 4, 3, false);
    E3("yp with 1 row: the incumbent's (fallback)", [&](MixFix &f) { f.d.m = 1; f.d.mp = 1; f.d.yp[0] = f.pe.data() + PE_N; }, ROUTE_FALLBACK, "2..8-row");
    E3("yp misaligned, 1 row", [&](MixFix &f) { f.d.m = 1; f.d.mp = 1; f.d.yp[1] = reinterpret_cast<const uint16_t *>(reinterpret_cast<const char *>(f.pe.data() + PE_N) + 1); }, ROUTE_MALFORMED, "not 2-byte");
    // the save role's query rows (the host copy of qall): every row role B reads, checked before submission
    E3("save role without the host copy of qall", [](MixFix &f) { f.d.qall_host = nullptr; }, ROUTE_MALFORMED, "host copy of qall");
    E3("save role without the row extents", [](MixFix &f) { f.d.qall_ext = nullptr; }, ROUTE_MALFORMED, "host copy of qall");
    E3("qall entry null", [](MixFix &f) { f.b.qall_h[11] = 0; }, ROUTE_MALFORMED, "null or not 4-byte aligned");
    E3("qall entry misaligned", [](MixFix &f) { f.b.qall_h[5] += 2; }, ROUTE_MALFORMED, "null or not 4-byte aligned");
    E3("qall last entry misaligned (NQA - 1: the clamp)", [](MixFix &f) { f.b.qall_h[MNQA - 1] += 1; }, ROUTE_MALFORMED, "null or not 4-byte aligned");
    E3("qall entry extent short by 1", [](MixFix &f) { f.b.qext[MNQA - 1] = 2303; }, ROUTE_MALFORMED, "fewer than cols readable floats");
    E3("qall entry wraps around", [](MixFix &f) { f.b.qall_h[2] = ~(uint64_t)0 - 399; }, ROUTE_MALFORMED, "wraps around");
    E3("qall entry over an xdPe slot", [&](MixFix &f) { f.b.qall_h[7] = addr(in_pe(f, XE_SLOT + 32)); }, ROUTE_MALFORMED, "qall names overlaps an xdPe slot");
    E3("qall entry over slot 0's last float", [&](MixFix &f) { f.b.qall_h[8] = addr(in_pe(f, pe_span(4) - 2)); }, ROUTE_MALFORMED, "qall names overlaps an xdPe slot");
    E3("qall entry just past slot 0's span: fine", [&](MixFix &f) { f.b.qall_h[8] = addr(in_pe(f, pe_span(4))); }, ROUTE_PE, "save role");
    E3("qall entry over xdPe (fallback: other reader)", [&](MixFix &f) { f.k.other_reader = true; f.b.qall_h[0] = addr(in_pe(f, 2 * XE_SLOT)); }, ROUTE_MALFORMED, "qall names overlaps an xdPe slot");
    E3("qall entry over role B's tinv rows", [&](MixFix &f) { f.b.qall_h[3] = addr(f.d.tinv + (size_t)MK * MT); }, ROUTE_MALFORMED, "role B's table rows (tinv / tsc)");
    E3("qall entry over role B's tsc rows", [&](MixFix &f) { f.b.qall_h[4] = addr(f.d.tsc + ((size_t)MK * MT + 2) * MNQA); }, ROUTE_MALFORMED, "role B's table rows (tinv / tsc)");
    E3("qall entry over a state row (read only): fine", [&](MixFix &f) { f.b.qall_h[4] = addr(f.d.st[0] + 2304); }, ROUTE_PE, "save role");
    E3("qall entry over an output y", [&](MixFix &f) { f.b.qall_h[1] = addr(f.d.y[1] + 7); }, ROUTE_MALFORMED, "qall names overlaps an output");
    E3("qall entry over an output yl", [&](MixFix &f) { f.b.qall_h[MNQA - 1] = addr(f.d.yl[2]); }, ROUTE_MALFORMED, "qall names overlaps an output");
    E3("qall entry over xdPe with 1 row (xdPe unused; fallback)", [&](MixFix &f) { f.d.m = 1; f.d.mp = 1; f.b.qall_h[6] = addr(in_pe(f, 0)); }, ROUTE_FALLBACK, "2..8-row");
    E3("qall entry over role B's rows with 1 row", [&](MixFix &f) { f.d.m = 1; f.d.mp = 1; f.b.qall_h[6] = addr(f.d.tinv + (size_t)MK * MT); }, ROUTE_MALFORMED, "role B's table rows (tinv / tsc)");
    E3("no save role: qall rows unread, bad entries ignored", [](MixFix &f) { f.d.mk_slot = -1; f.b.qall_h[1] = 0; f.d.qall_ext = nullptr; }, ROUTE_PE, "PE-only");
    {
        MixFix f(5, 3, true, 6);
        const MixPlan p = plan_mix(f.d, f.k);
        const MixCall &c = p.call();
        bool ok = p.route() == ROUTE_PE && c.ns == 5 && c.nq == 3 && c.m == 6 && c.mp == 8 && c.nA == 18 && c.ngq == 3 && c.nB == 18 &&
                  c.mk_slot == MK && c.qall == f.d.qall && c.T == MT && c.NQA == MNQA && c.qi0 == 9 && p.groups() == 36;
        for (int s = 0; s < 5; ++s) ok = ok && c.st[s] == f.d.st[s];
        for (int s = 0; s < 4; ++s) ok = ok && c.slot[s] == BSLOT[s];
        for (int j = 0; j < 3; ++j) ok = ok && c.pe[j] == f.pe.data() + (size_t)j * XE_SLOT && c.w[j] == f.d.w[j];
        check(ok, "plan_mix's call: states, slots, table, role B grid m * ceil(NQA / 8) after nq * m");
        std::vector<int> seen((size_t)6 * MNQA, 0);
        for (int gb = 0; gb < c.nB; ++gb)
            for (int l = 0; l < save_nqg(c, gb); ++l) ++seen[(size_t)(gb / c.ngq) * MNQA + (gb % c.ngq) * QG + l];
        bool bij = true;
        for (int v : seen) bij = bij && v == 1;
        check(bij, "role B: every (token, query) score stored by exactly one lane");
        MixFix g(3, 1, false);
        const MixPlan q = plan_mix(g.d, g.k);
        check(q.route() == ROUTE_PE && q.call().qall == nullptr && q.call().nB == 0 && !q.save() && q.slots() == 1 && q.slot_of(0) == 0,
              "plan_mix without a save role: no role B, one window slot");
    }
    // mix_desc carries every fz::NormOut field (y, w, yl, yp) and the extents (host mirrors of fz::MixF / fz::NormOut)
    {
        struct HMixF {
            const float *st[MIXN] = {}; int ns = 0; int slot[MIXN] = {};
            const float *query = nullptr; int nq = 0, qi0 = 0;
            float *tinv = nullptr, *tsc = nullptr; int T = 0, NQA = 0;
            int t0 = 0, mk_slot = -1;
            const uint64_t *qall = nullptr;
        };
        struct HNormOut { float *y[3]; const float *w[3]; float *yl[3]; uint16_t *yp[3]; };
        MixFix f(4, 3, true);
        HMixF a;
        a.ns = f.d.ns;
        for (int s = 0; s < MIXN; ++s) { a.st[s] = f.d.st[s]; a.slot[s] = f.d.slot[s]; }
        a.query = f.d.query; a.nq = f.d.nq; a.qi0 = f.d.qi0; a.tinv = f.d.tinv; a.tsc = f.d.tsc; a.T = f.d.T; a.NQA = f.d.NQA;
        a.t0 = f.d.t0; a.mk_slot = f.d.mk_slot; a.qall = f.d.qall;
        HNormOut no{};
        for (int j = 0; j < 3; ++j) { no.y[j] = f.b.y[j].data(); no.w[j] = f.b.w[j].data(); no.yl[j] = f.b.yl[j].data(); }
        MixExtents x;
        x.st_cap = f.d.st_cap[0]; x.q_cap = f.d.q_cap; x.w_cap = 2304; x.y_cap = f.b.y[0].size(); x.yl_cap = f.b.yl[0].size();
        x.qall_cap = MNQA; x.qall_host = f.b.qall_h.data(); x.qall_ext = f.b.qext.data();
        const MixDesc d0 = mix_desc(a, MSLOT, f.d.ld, no, 1e-6f, 2304, 4, 0, x);
        bool carried = d0.qall_host == x.qall_host && d0.qall_ext == x.qall_ext && d0.qall_cap == (size_t)MNQA && d0.m == 4 && d0.mp == 4;
        for (int j = 0; j < 3; ++j)
            carried = carried && d0.y[j] == no.y[j] && d0.yl[j] == no.yl[j] && d0.yp[j] == nullptr && d0.w[j] == no.w[j] && d0.y_cap[j] == x.y_cap &&
                      d0.yl_cap[j] == x.yl_cap && d0.w_cap[j] == 2304;
        check(carried, "mix_desc carries fz::NormOut's y, w, yl, yp and the MixExtents");
        const MixPlan p0 = plan_mix(d0, f.k);
        check(p0.route() == ROUTE_PE && p0.save(), std::string("mix_desc of a valid save-role call: PE-only (") + p0.why() + ")");
        std::vector<uint16_t> parts(64, 0);
        no.yp[1] = parts.data();
        const MixDesc d1 = mix_desc(a, MSLOT, f.d.ld, no, 1e-6f, 2304, 4, 0, x);
        const MixPlan p1 = plan_mix(d1, f.k);
        check(d1.yp[1] == parts.data() && p1.route() == ROUTE_MALFORMED && has(p1.why(), "bf16 parts (yp) of several tokens"),
              std::string("mix_desc keeps NormOut::yp: a 4-row call asking for yp is malformed, as mlo::live_malformed makes it (") + p1.why() + ")");
        bool threw = false;
        try { (void)admit_mix(d1, f.k); } catch (const std::runtime_error &) { threw = true; }
        check(threw, "admit_mix throws on the 4-row yp call (nothing submitted)");
        const MixDesc d2 = mix_desc(a, MSLOT, f.d.ld, no, 1e-6f, 2304, 1, 0, x);
        const MixPlan p2 = plan_mix(d2, f.k);
        check(d2.yp[1] == parts.data() && p2.route() == ROUTE_FALLBACK && has(p2.why(), "2..8-row"),
              std::string("one row with yp: the incumbent's call (fallback: ") + p2.why() + ")");
    }
    static_assert(!std::is_default_constructible_v<NormPlan> && !std::is_default_constructible_v<MixPlan>, "plans come only from plan_*");
    static_assert(!std::is_copy_assignable_v<NormPlan> && !std::is_copy_assignable_v<MixPlan>, "plans are never assigned");
    static_assert(std::is_copy_constructible_v<NormPlan> && std::is_copy_constructible_v<MixPlan>, "plans copy as a whole");
    check(true, "plan immutability (static)");
}

// ---- 7. the 48 visits ---------------------------------------------------------------------------------------------------
void test_visits() {
    constexpr int NAPP = 48, CS = 6, CE = 18, PASSES = 3, RB = 6;
    auto phys = [&](int il) { return il < CS ? il : il < CS + PASSES * (CE - CS) ? CS + (il - CS) % (CE - CS) : il - (PASSES - 1) * (CE - CS); };
    auto pass = [&](int il) { const int p = phys(il); return p < CS || p >= CE ? 0 : (il - CS) / (CE - CS); };
    for (int m = 2; m <= 8; ++m) {
        int n_pe = 0, n_fb = 0, n_rms1 = 0, n_rms3 = 0, n_mix = 0, n_save = 0, fb_app = -1;
        // Engine::step's block bookkeeping: the attention mix reads blocks + cur
        std::vector<int> blocks, prelude, bank;
        std::vector<float> cur((size_t)8 * 2304 + 8, 1.0f);
        for (int il = 0; il < NAPP; ++il) {
            const int p = phys(il);
            const bool swa = p % 6 != 5, core = p >= CS && p < CE, has_q = p != 0;
            if (core && p == CS) {
                if (pass(il) == 0) prelude = blocks;
                else blocks = prelude;
            }
            const bool control = core && pass(il) > 0, bstart = p % RB == 0;
            const int ns = (int)blocks.size() + 1;
            const bool mixed = p == 22; // Q5_K attn_q: not an XE kind
            std::vector<uint16_t> pe(PE_N + 64, 0);
            std::vector<float> inp[3];
            for (auto &v : inp) v.assign((size_t)8 * 2304, 0.0f);
            const void *ids[3] = {inp[0].data(), inp[1].data(), inp[2].data()};
            const int perm[3] = {0, 1, 2};
            Route r;
            if (has_q && !control) { // mix_norm
                MixFix f(std::min(ns, 5), swa ? 1 : 3, bstart, m);
                check(ns >= 2 && ns <= 5, "a mix_norm visit's live states are 2..5 (application " + std::to_string(il) + ")");
                f.k = make_consumer(!swa, ids, swa ? 1 : 3, perm, f.pe.data(), mixed);
                for (int j = 0; j < (swa ? 1 : 3); ++j) { f.d.y[j] = inp[j].data(); f.d.y_cap[j] = inp[j].size(); }
                const MixPlan pl = plan_mix(f.d, f.k);
                r = pl.route();
                if (r == ROUTE_PE) { if (pl.save()) ++n_save; else ++n_mix; }
            } else { // rms_norm (app 0, window, no mix) or rms_norm3 (after the control)
                const int nj = control ? 3 : 1;
                std::vector<float> x[3], w(2304, 1.0f);
                NormDesc d;
                d.nj = nj; d.m = m; d.mp = pe_mp(m); d.cols = 2304; d.eps = 1e-6f;
                for (int j = 0; j < nj; ++j) {
                    x[j].assign((size_t)m * 2304, 1.0f);
                    d.j[j] = NormJobDesc{x[j].data(), 2304, x[j].size(), w.data(), 2304, inp[j].data(), 2304, inp[j].size(), nullptr, 0};
                }
                const Consumer k = make_consumer(!swa || control, ids, control ? 3 : 1, perm, pe.data(), mixed);
                // (a window layer after the control: three distinct inputs msg[0..2], one weight attn_norm)
                Consumer k2 = k;
                if (control && swa) for (int kk = 3; kk < 5; ++kk) k2.present[kk] = k2.xe[kk] = false;
                const NormPlan pl = plan_norm(d, k2);
                r = pl.route();
                if (r == ROUTE_PE) { if (nj == 3) ++n_rms3; else ++n_rms1; }
            }
            if (r == ROUTE_PE) ++n_pe;
            else { ++n_fb; fb_app = il; }
            if (bstart) blocks.push_back(il); // (after the attention: blocks.push_back(inpSA))
        }
        check(n_pe == 47 && n_fb == 1 && fb_app == 46, "m " + std::to_string(m) + ": 47 PE-only visits + 1 fallback (application 46, physical layer 22)");
        check(n_rms1 == 1 && n_rms3 == 24 && n_mix == 19 && n_save == 3,
              "m " + std::to_string(m) + ": 1 rms_norm + 24 rms_norm3 + 19 mix_norm + 3 mix_norm with the save role (" + std::to_string(n_rms1) + " / " +
                  std::to_string(n_rms3) + " / " + std::to_string(n_mix) + " / " + std::to_string(n_save) + ")");
    }
}

// ---- 8. mutants -------------------------------------------------------------------------------------------------------
// the witnesses: rms 3 jobs m 3 (mp 4: a padded row) and m 6; mix NS 4, 3 queries, the save role, m 2 and m 5
template <class Ops> std::vector<uint16_t> rms_run(int m, int mm, int ds) {
    NormFix f(3, m);
    std::mt19937 rng(77u + (uint32_t)m);
    for (int j = 0; j < 3; ++j) { fill_rows(f.x[j], 2304, m, ds, (uint32_t)j, rng); fill_weight(f.w[j], 0, (uint32_t)j, rng); }
    std::fill(f.pe.begin(), f.pe.end(), (uint16_t)0xffff);
    const NormPlan p = plan_norm(f.d, f.k);
    run_rms<Ops>(p, mm);
    return f.pe;
}
std::vector<uint16_t> rms_oracle(int m, int ds) {
    NormFix f(3, m);
    std::mt19937 rng(77u + (uint32_t)m);
    for (int j = 0; j < 3; ++j) { fill_rows(f.x[j], 2304, m, ds, (uint32_t)j, rng); fill_weight(f.w[j], 0, (uint32_t)j, rng); }
    std::fill(f.pe.begin(), f.pe.end(), (uint16_t)0xffff);
    for (int j = 0; j < 3; ++j) {
        const std::vector<float> y = o_rms(f.x[j].data(), 2304, f.w[j].data(), m, 1e-6f);
        o_splite(y.data(), m, pe_mp(m), f.pe.data() + (size_t)j * XE_SLOT);
    }
    return f.pe;
}
template <class Ops> std::vector<uint16_t> mix_run(int m, int mm, std::vector<float> &tinv, std::vector<float> &tsc) {
    MixFix f(4, 3, true, m);
    std::fill(f.pe.begin(), f.pe.end(), (uint16_t)0xffff);
    const MixPlan p = plan_mix(f.d, f.k);
    run_mix<Ops>(p, mm);
    tinv = f.b.tinv; tsc = f.b.tsc;
    return f.pe;
}
std::vector<uint16_t> mix_oracle(int m, std::vector<float> &tinv, std::vector<float> &tsc) {
    MixFix f(4, 3, true, m);
    std::fill(f.pe.begin(), f.pe.end(), (uint16_t)0xffff);
    const OMix om = omix_of(f.d);
    for (int j = 0; j < 3; ++j) {
        const std::vector<float> y = o_mix(om, j);
        o_splite(y.data(), m, pe_mp(m), f.pe.data() + (size_t)j * XE_SLOT);
    }
    std::vector<const float *> qr(MNQA);
    for (int q = 0; q < MNQA; ++q) qr[q] = f.b.qtab.data() + (size_t)q * 2304;
    tinv = f.b.tinv; tsc = f.b.tsc;
    o_save(om, qr.data(), tinv.data(), tsc.data());
    return f.pe;
}
// a transcription of RmsPeK's pipeline from the incumbent's definitions, with one switchable deviation (structural
// mutants: the parts' placement, the zero rows, the slots); kind 0 must equal the oracle first
enum SMut : int { S_NONE = 0, S_NO_ZERO, S_ZERO_FROM_M1, S_STRIDE_M, S_TK_SWAP, S_U_DESC, S_REASSOC, S_EPS_OUT, S_NO_DEDUP, S_SLOT_STRIDE, S_N };
const char *SMUT_NAME[S_N] = {"none", "no padded zero rows", "zero rows from m + 1", "part stride cols * m", "(t, k) swapped in the index",
                              "descending u in the sum of squares", "x * (scale * w)", "eps outside the sqrt", "no slot dedup (window: 3 slots)",
                              "slot stride 3 * 2304 * 8"};
std::vector<uint16_t> rms_transcribed(int m, int kind, bool window) {
    const int nj = window ? 1 : 3, mp = pe_mp(m);
    NormFix f(nj, m);
    std::mt19937 rng(77u + (uint32_t)m);
    for (int j = 0; j < nj; ++j) { fill_rows(f.x[j], 2304, m, 0, (uint32_t)j, rng); fill_weight(f.w[j], 0, (uint32_t)j, rng); }
    std::fill(f.pe.begin(), f.pe.end(), (uint16_t)0xffff);
    const SlotMap sm = xe_in_slots(f.k.xe, f.k.in);
    const int nslot = kind == S_NO_DEDUP && window ? 3 : sm.ns;
    for (int s = 0; s < nslot; ++s) {
        const int j = kind == S_NO_DEDUP && window ? 0 : s; // (the input of slot s: job s; without the dedup all three slots get job 0's)
        const size_t sstride = kind == S_SLOT_STRIDE ? (size_t)3 * 2304 * 8 : XE_SLOT;
        uint16_t *pe = f.pe.data() + (size_t)s * sstride;
        const size_t ps = (size_t)2304 * (kind == S_STRIDE_M ? m : mp);
        for (int r = 0; r < m; ++r) {
            const float *xr = f.x[j].data() + (size_t)r * 2304;
            float lane[256];
            for (int l = 0; l < 256; ++l) {
                float a = 0.0f;
                for (int u0 = 0; u0 < 9; ++u0) {
                    const int u = kind == S_U_DESC ? 8 - u0 : u0;
                    a = f_mac(a, xr[l + 256 * u], xr[l + 256 * u]);
                }
                lane[l] = a;
            }
            const float tot = o_tree(lane);
            const float sc = kind == S_EPS_OUT ? f_div(1.0f, f_add(f_sqrt(f_div(tot, 2304.0f)), 1e-6f))
                                               : f_div(1.0f, f_sqrt(f_add(f_div(tot, 2304.0f), 1e-6f)));
            for (int k = 0; k < 2304; ++k) {
                const float v = kind == S_REASSOC ? f_mul(xr[k], f_mul(sc, f.w[j][k])) : f_mul(f_mul(xr[k], sc), f.w[j][k]);
                uint16_t a, b, c;
                o_split(v, a, b, c);
                const size_t o = kind == S_TK_SWAP ? ((size_t)r * 144 + (k >> 4)) * 16 + (k & 15) : pe_index(mp, r, k);
                pe[o] = a; pe[o + ps] = b; pe[o + 2 * ps] = c;
                if (r == 0 && kind != S_NO_ZERO)
                    for (int t = m + (kind == S_ZERO_FROM_M1 ? 1 : 0); t < mp; ++t) {
                        const size_t z = kind == S_TK_SWAP ? ((size_t)t * 144 + (k >> 4)) * 16 + (k & 15) : pe_index(mp, t, k);
                        pe[z] = 0; pe[z + ps] = 0; pe[z + 2 * ps] = 0;
                    }
            }
        }
    }
    return f.pe;
}
std::vector<uint16_t> rms_oracle_window(int m) {
    NormFix f(1, m);
    std::mt19937 rng(77u + (uint32_t)m);
    fill_rows(f.x[0], 2304, m, 0, 0u, rng);
    fill_weight(f.w[0], 0, 0u, rng);
    std::fill(f.pe.begin(), f.pe.end(), (uint16_t)0xffff);
    const std::vector<float> y = o_rms(f.x[0].data(), 2304, f.w[0].data(), m, 1e-6f);
    o_splite(y.data(), m, pe_mp(m), f.pe.data());
    return f.pe;
}
void test_mutants() {
    int caught = 0, total = 0;
    // witnesses: rms of 3 jobs on m = ms[i] rows (seven of them: a 1-ulp change of tot / 2304 survives the sqrt and
    // the reciprocal on a few rows in a hundred), the mix with the save role on m = ms[i] - 1 rows for the first three
    constexpr int NW = 7, NMW = 3;
    const int ms[NW] = {3, 6, 8, 7, 5, 4, 2};
    std::vector<uint16_t> rref[NW], mref[NMW];
    std::vector<float> tinv_ref[NMW], tsc_ref[NMW];
    for (int i = 0; i < NW; ++i) {
        rref[i] = rms_oracle(ms[i], 0);
        check(diff16(rms_run<HostOps>(ms[i], MM_NONE, 0), rref[i]) == 0, "unmutated rms witness = oracle");
        if (i >= NMW) continue;
        mref[i] = mix_oracle(ms[i] - 1, tinv_ref[i], tsc_ref[i]);
        std::vector<float> ti, ts;
        const std::vector<uint16_t> mx = mix_run<HostOps>(ms[i] - 1, MM_NONE, ti, ts);
        check(diff16(mx, mref[i]) == 0 && diff32(ti.data(), tinv_ref[i].data(), ti.size()) == 0 && diff32(ts.data(), tsc_ref[i].data(), ts.size()) == 0,
              "unmutated mix witness = oracle (parts and table)");
    }
    // a mutant is caught when, on some witness, a part halfword or a table word differs
    const auto score = [&](const char *name, const std::function<long(int)> &diffs) {
        long d = 0;
        for (int i = 0; i < NW; ++i) d += diffs(i);
        ++total;
        if (d > 0) ++caught;
        check(d > 0, std::string("mutant '") + name + "' not caught");
        std::printf("   mutant %-46s %s (%ld differing words)\n", name, d > 0 ? "caught" : "MISSED", d);
    };
    const auto both = [&](auto ops_tag, int mm) {
        using Ops = typename decltype(ops_tag)::type;
        return [=, &rref, &mref, &tinv_ref, &tsc_ref](int i) {
            long d = diff16(rms_run<Ops>(ms[i], mm, 0), rref[i]);
            if (i >= NMW) return d;
            std::vector<float> ti, ts;
            d += diff16(mix_run<Ops>(ms[i] - 1, mm, ti, ts), mref[i]);
            d += diff32(ti.data(), tinv_ref[i].data(), ti.size()) + diff32(ts.data(), tsc_ref[i].data(), ts.size());
            return d;
        };
    };
    struct HostT { using type = HostOps; };
    struct MacT { using type = MutMac; };
    struct SqrtT { using type = MutSqrt; };
    struct DivT { using type = MutDiv; };
    struct SplitT { using type = MutSplit; };
    struct Swap16T { using type = MutSwap16; };
    struct LoadT { using type = MutLoad; };
    struct ExpT { using type = MutExp; };
    struct FmaxT { using type = MutFmax; };
    std::printf("  sensitivity (%s build):\n", BUILD);
    score("policy: mac of the other rounding", both(MacT{}, MM_NONE));
    score("policy: sqrt one ulp up", both(SqrtT{}, MM_NONE));
    score("policy: division through a reciprocal", both(DivT{}, MM_NONE));
    score("policy: split3 truncating the first part", both(SplitT{}, MM_NONE));
    score("policy: adjacent part halfwords swapped", both(Swap16T{}, MM_NONE));
    score("policy: a neighbouring channel read", both(LoadT{}, MM_NONE));
    score("policy: exp one ulp up (softmax)", both(ExpT{}, MM_NONE));
    score("policy: fmax as fmin (softmax max)", both(FmaxT{}, MM_NONE));
    score("model: sub-group butterfly 1, 2, 4, 8", both(HostT{}, MM_BUTTERFLY_UP));
    score("model: descending sub-group fold", both(HostT{}, MM_FOLD_DOWN));
    score("model: descending score fold (role A)", both(HostT{}, MM_SCORE_FOLD_DOWN));
    score("model: descending role-B fold", both(HostT{}, MM_SAVE_FOLD_DOWN));
    for (int i = 0; i < NW; ++i) {
        check(diff16(rms_transcribed(ms[i], S_NONE, false), rref[i]) == 0, "unmutated transcription = oracle");
        check(diff16(rms_transcribed(ms[i], S_NONE, true), rms_oracle_window(ms[i])) == 0, "unmutated window transcription = oracle");
    }
    for (int kind = 1; kind < S_N; ++kind) {
        const bool window = kind == S_NO_DEDUP;
        score((std::string("structural: ") + SMUT_NAME[kind]).c_str(), [&](int i) {
            return diff16(rms_transcribed(ms[i], kind, window), window ? rms_oracle_window(ms[i]) : rref[i]);
        });
    }
    check(caught == total && total >= 12, "every mutant caught (" + std::to_string(caught) + " / " + std::to_string(total) + ")");
    std::printf("  mutants: %d / %d caught\n", caught, total);
}
// the build's mac is the one it claims (the flag took effect)
void test_build_mode() {
    const float a = 1.0f + std::ldexp(1.0f, -12), b = a, c = -1.0f; // a b = 1 + 2^-11 + 2^-24: the product rounds
    const float fused = std::fma(a, b, c), sep = f_add(c, f_mul(a, b));
    check(bits(fused) != bits(sep), "witness separates fma from mul + add");
    check(bits(f_mac(c, a, b)) == bits(NO_FMA ? sep : fused), std::string("mac follows the ") + BUILD + " build");
}
} // namespace

int main() {
    std::printf("test_attn_in_pe_only (%s build): E %d, %d lanes x %d channels, xe_slot %zu halfwords, PE rows 2..8 -> mp 2 / 4 / 8\n", BUILD, E, WG,
                MAXV, XE_SLOT);
    for (int ds = 0; ds < NDATA; ++ds) std::printf("  data set %d: %s\n", ds, DATA_NAME[ds]);
    test_build_mode();
    test_layout();
    test_split();
    test_slot_map();
    test_norm_plans();
    test_mix_plans();
    test_visits();
    test_rms_bits();
    std::printf("  rms_norm_pe_m: %lld configurations (incl. two poisons) bit-exact vs the oracle\n", g_rms_cfg);
    test_mix_bits();
    std::printf("  mix_live_pe_m: %lld configurations (incl. two poisons) bit-exact vs the oracle\n", g_mix_cfg);
    std::printf("  %lld halfwords compared; digest (FNV-1a/64, %s): %016llx\n", g_halfwords, BUILD, (unsigned long long)g_digest);
    test_mutants();
    if (g_fails) {
        std::printf("test_attn_in_pe_only (%s): %d FAILURES of %lld checks\n", BUILD, g_fails, g_checks);
        return 1;
    }
    std::printf("test_attn_in_pe_only (%s): all %lld checks passed\n", BUILD, g_checks);
    return 0;
}
