// attn_in_pe_only.hpp: Round 17 Rank #3 study kernels. The multi-row (2-8 token) attention-input norms write ONLY the
// three bf16 PE parts of their outputs straight into the engine's xdPe slots, for visits where nothing but the XE
// attention-input launch (engine label w:attn_in_xe, xd::dgroupej<MP>) reads those outputs. Nothing in the engine
// includes this header; production is unchanged.
//
// What it replaces (Engine::step, engine.hpp 2575-2668, steps of 2-8 tokens, sb = true):
//   producer                                   then                                    then
//   ops::rms_norm (app 0, "rms_norm")           xd::splite<MP> / splite3<MP>             xd::dgroupej<MP>
//   fz::rms_norm_multi (3 jobs, "rms_norm3")    ("xe_split": one launch per visit)       (reads xdPe slot s at
//   mlo::mix_live(MIX_NS_RMS) ("mix_norm")                                               s * xe_slot())
// Each producer stores y (FP32 rows) and yl (lane order, for gemv_multi_m); on a visit whose every attention-input
// matrix is an XE kind (Q8E / Q6E / BFE with E inputs) both are dead once the split has run: the XE launch reads only
// the parts. The archived patches/attn-in-mr-pe.patch wrote the parts IN ADDITION to y and yl (+0.051 ms/check of
// stores, DO-NOT-REPEAT.md row 11). Here, on such visits, the norms store the parts and nothing else:
//   rms_norm_pe_m  (RmsPeK):            fz::rms_norm_multi / ops::rms_norm (1-3 jobs) + the split, one launch
//   mix_live_pe_m  (MixPeK<NS, SAVE>):  mlo::mix_live(MIX_NS_RMS)'s KIND_NORM_RMS phases (NS = 2..5 live states, 1 or 3
//                                       queries) + the split, one launch; SAVE: also fz::mix_fused_v's role B (the save
//                                       role of a block-start visit, mk_slot >= 0: the current state's table scale and
//                                       query scores) in the same launch, as the incumbent fz::mix_fused does
// Every other call (1 or 9+ rows, n != 2304, no weight, NS outside 2..5, warm work-groups, a mixed-format visit such as
// physical layer 22's Q5_K attn_q, any other reader of y / yl, an XE slot whose input is not one of the norm's outputs)
// is ROUTE_FALLBACK: the caller keeps the incumbent (producer with y + yl, the split, the launch). A call no kernel may
// launch is ROUTE_MALFORMED: admit_* throws std::runtime_error before anything is submitted.
//
// The bits (FMA and -DINK_NO_FMA; build.sh: -fp-model=precise, -ffp-contract=off, correctly rounded / and sqrt):
//  - RMS rows (fz::rms_norm_multi's unrolled branch, ops::rms_norm's): lane l (0..255) holds channels l + 256 u, u = 0..8;
//    s = mac(s, x_u, x_u) from 0.0f in u order; the work-group sum (fz::wg_sum_c: gemv.hpp sg_sum's xor butterfly
//    8, 4, 2, 1 within each sub-group of 16, lane 0's value per sub-group, the 16 added from 0.0f in sub-group order);
//    scale = 1.0f / sqrt(tot / 2304.0f + eps); v = (x * scale) * w.
//  - Mix rows: mix_live_opt.hpp's MIX_NS_RMS phases, copied below expression for expression (the current state's scale
//    with eps 1e-6f, its score, the softmax over NS states, o = mac(o, st_s * iv_s, p_s) in state order, the norm ss,
//    rs = 1.0f / sqrt(tot2 / 2304.0f + eps), v = (o * rs) * w). Role B: fz::mix_fused_v's (cis, tinv at lane 0 of the
//    first query group, d = mac(d, x * cis, q) from 0.0f, sg_sum, 16 sub-group values from 0.0f).
//  - The parts: bfsplit.hpp split3 of the FP32 word v (the one the incumbent stores to y and xd::splite then reads), at
//    live_plan.hpp pe_index(mp, t, k) of each part, parts E * mp apart (splite's ps = cols * MP), mp = pe_mp(m) in
//    {2, 4, 8}; the work-group of row 0 also writes channel k's three zero halfwords of rows m..mp-1 (bfsplit.hpp
//    pe_store: splite's split3(0.0f)). Slot s of xdPe starts s * XE_SLOT halfwords in (Engine::xe_slot() =
//    3 * SB_MAX * XE_COLS = 73,728); 3 * 2304 * mp <= 55,296 of them are written, the bytes splite<MP> writes, nothing
//    else: zero extra VRAM. The slot of each input is the engine's (engine.hpp 2654-2658: matrices in q, k, v, k_conv,
//    v_conv, rel, sink, gate order, each distinct input pointer the slot of its first XE matrix): xe_in_slots below.
//
// Layout of this file: a SYCL-free core (constants, the slot map, the host decisions plan_norm / plan_mix with their
// immutable plans, and the per-lane phases templated on an Ops policy for loads, stores and float functions), which
// tools/test_attn_in_pe_only.cpp builds with plain g++ and runs lane by lane against an independent oracle; then, when
// <sycl/sycl.hpp> is reachable (icpx; g++ -fsyntax-only with the oneAPI include path), the device policy, the kernels
// (grf_size<128>, sub-group 16) and the launches. The header defines no macro.
#pragma once
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include "live_plan.hpp"
#include "xlane.hpp"
#if __has_include(<sycl/sycl.hpp>)
#include "fused.hpp"
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#endif

namespace ink::aip {

// ---- constants ---------------------------------------------------------------------------------------------------
constexpr int E = 2304;              // n_embd: the only row length the kernels take
constexpr int WG = 256;              // threads per work-group (ops::OPS_WG)
constexpr int LN = 16;               // sub-group size (SG)
constexpr int NSG = WG / LN;         // sub-groups per work-group
constexpr int MAXV = E / WG;         // channels per lane
constexpr int M_MIN = 2, M_MAX = 8;  // the rows of a step this header takes (1: the fp32-input XE kernel; 9+: other paths)
constexpr int NS_MIN = 2, NS_MAX = 5;
constexpr int NJ_MAX = 3, NQ_MAX = 3; // norm jobs / mix queries (attention inputs q, k, v)
constexpr int MIXN = 12;             // fz::MIX_MAX: the states a fz::MixF can hold
constexpr int N_INC_MAX = 12 * WG;   // the longest row fz::mix_fused takes
constexpr int QG = 8;                // role B: queries per work-group (fz::mix_fused_v's QG)
constexpr int XE_COLS = 3072, SB_MAX = 8;
constexpr size_t XE_SLOT = (size_t)3 * SB_MAX * XE_COLS; // Engine::xe_slot(): halfwords per xdPe slot
constexpr int XE_SLOTS = 4;          // xdPe = 4 slots (0-2: the attention inputs, 3: single products)
constexpr int NMAT = 8;              // q, k, v, k_conv, v_conv, rel, sink, gate
inline constexpr int XIN[NMAT] = {0, 1, 2, 1, 2, 0, 0, 0}; // the attention input each matrix reads (engine xs[k])
constexpr int T_LIM = 1 << 26, NQA_LIM = 1 << 16, SLOT_LIM = 1 << 16;
constexpr size_t LD_LIM = (size_t)1 << 32, CAP_LIM = (size_t)1 << 40;
static_assert(E == MAXV * WG && E % 256 == 0 && WG % LN == 0, "aip: row geometry");
static_assert(3 * (size_t)E * M_MAX <= XE_SLOT, "aip: a slot holds the 3 parts of 8 padded rows");
static_assert(sizeof(uintptr_t) == sizeof(uint64_t), "aip: qall holds 64-bit addresses (fz::MixF::qall)");

// splite<MP>'s part stride and the halfwords it writes into one slot
inline size_t pe_plane(int mp) { return (size_t)E * (size_t)mp; }
inline size_t pe_span(int mp) { return 3 * pe_plane(mp); }

enum Route : int { ROUTE_PE = 0, ROUTE_FALLBACK = 1, ROUTE_MALFORMED = 2 };
inline const char *route_name(int r) {
    return r == ROUTE_PE ? "PE-only" : r == ROUTE_FALLBACK ? "fallback (incumbent)" : r == ROUTE_MALFORMED ? "malformed" : "?";
}

// ---- the engine's slots (engine.hpp 2651-2658) --------------------------------------------------------------------
// xe[k]: matrix k is in the XE launch; in[j]: attention input j after the norm (pointer identity). ksl[k]: matrix k's
// slot (-1: not in the launch); src[s]: slot s's input; ns: the slots used.
struct SlotMap {
    int ns = 0;
    const void *src[3] = {nullptr, nullptr, nullptr};
    int ksl[NMAT] = {-1, -1, -1, -1, -1, -1, -1, -1};
};
inline SlotMap xe_in_slots(const bool (&xe)[NMAT], const void *const (&in)[3]) {
    SlotMap m;
    for (int k = 0; k < NMAT; ++k) {
        if (!xe[k]) continue;
        const void *x = in[XIN[k]];
        int sl = 0;
        while (sl < m.ns && m.src[sl] != x) ++sl;
        if (sl == m.ns) m.src[m.ns++] = x;
        m.ksl[k] = sl;
    }
    return m;
}

// The step's attention-input consumer (Engine::step after the norm): present[k] = ws[k] && *ws[k]; xe[k] = that matrix
// is a Q8E / BFE / Q6E kind of E inputs (it joins the XE launch); in[] = in[] as the norm leaves it; launch: the XE
// launch runs for this step (xdense && multi_proj, 2-8 tokens: xe_inside false); other_reader: anything else reads y /
// yl this step (a dump, a debugging hook: the caller's to say); xdPe and its extent in halfwords (4 * xe_slot()).
struct Consumer {
    bool present[NMAT] = {};
    bool xe[NMAT] = {};
    const void *in[3] = {nullptr, nullptr, nullptr};
    bool launch = false, other_reader = false;
    uint16_t *xdPe = nullptr;
    size_t pe_cap = 0;
};

namespace detail {
struct Span { uintptr_t lo = 0, hi = 0; }; // bytes [lo, hi)
inline uintptr_t up(const void *p) { return reinterpret_cast<uintptr_t>(p); }
inline bool overlap(const Span &a, const Span &b) { return a.lo < a.hi && b.lo < b.hi && a.lo < b.hi && b.lo < a.hi; }
// bytes [p + off, p + off + len) of a pointer p; false if the range would wrap around the address space
inline bool span_at(const void *p, size_t off, size_t len, Span &s) {
    const uintptr_t b = up(p), mx = std::numeric_limits<uintptr_t>::max();
    if (off > mx - b || len > mx - b - off) return false;
    s = Span{b + off, b + off + len};
    return true;
}
// a * b + c without overflow (false: it would exceed CAP_LIM, far above any real buffer)
inline bool mul_add(size_t a, size_t b, size_t c, size_t &r) {
    if (a != 0 && b > CAP_LIM / a) return false;
    const size_t ab = a * b;
    if (c > CAP_LIM - ab) return false;
    r = ab + c;
    return true;
}
template <int N> struct SpanList {
    Span s[N];
    int n = 0;
    bool ok = true;
    void add(const void *p, size_t off_bytes, size_t len_bytes) {
        Span sp;
        if (n >= N || !span_at(p, off_bytes, len_bytes, sp)) { ok = false; return; }
        s[n++] = sp;
    }
};
template <int A, int B> inline bool any_overlap(const SpanList<A> &a, const SpanList<B> &b) {
    for (int i = 0; i < a.n; ++i)
        for (int j = 0; j < b.n; ++j)
            if (overlap(a.s[i], b.s[j])) return true;
    return false;
}
template <int A> inline bool self_overlap(const SpanList<A> &a) {
    for (int i = 0; i < a.n; ++i)
        for (int j = i + 1; j < a.n; ++j)
            if (overlap(a.s[i], a.s[j])) return true;
    return false;
}
// the consumer side shared by both plans: the slot map and the PE spans the launch (either arm) writes
struct ConsumerCheck {
    const char *bad = nullptr;   // malformed: why
    SlotMap sm;
    SpanList<XE_SLOTS> pe;       // the written part spans of the used slots
};
inline ConsumerCheck consumer_check(const Consumer &k, int m, int mp, int cols) {
    ConsumerCheck c;
    c.sm = xe_in_slots(k.xe, k.in);
    if (!k.launch || m < M_MIN || m > M_MAX) return c; // (no xdPe use this step: the incumbent's own path)
    if (!k.xdPe || up(k.xdPe) % 16) { c.bad = "xdPe missing or not 16-byte aligned (xd::splite3's and dgroupej's block loads)"; return c; }
    if (cols < 256 || cols > XE_COLS || cols % 256) { c.bad = "XE launch inputs outside 256..3072 or not a multiple of 256"; return c; }
    for (int k2 = 0; k2 < NMAT; ++k2)
        if (k.xe[k2] && !k.present[k2]) { c.bad = "a matrix in the XE launch that is not present"; return c; }
    for (int j = 0; j < 3; ++j)
        if (!k.in[j]) { c.bad = "a consumer input pointer is null"; return c; }
    if (c.sm.ns == 0) return c;
    const size_t span = (size_t)3 * cols * mp;
    size_t need = 0;
    if (!mul_add((size_t)(c.sm.ns - 1), XE_SLOT, span, need) || k.pe_cap < need) {
        c.bad = "xdPe extent smaller than the slots the XE launch reads ((slots - 1) * xe_slot() + 3 * cols * mp halfwords)";
        return c;
    }
    for (int s = 0; s < c.sm.ns; ++s) c.pe.add(k.xdPe, (size_t)s * XE_SLOT * 2, span * 2);
    if (!c.pe.ok) c.bad = "xdPe range wraps around";
    else if (self_overlap(c.pe)) c.bad = "two xdPe slots overlap";
    return c;
}
// slot s's producer output: the job j whose output identity is sm.src[s]; -1 if none
inline int job_of(const void *const *ids, int nid, const void *src) {
    for (int j = 0; j < nid; ++j)
        if (ids[j] == src) return j;
    return -1;
}
} // namespace detail

// ---- standalone multi-row RMS norm -> PE (rms_norm_pe_m) ---------------------------------------------------------------
// Job j of the incumbent's fz::NormJob {x, y, w, ldx, ldy, yl} (or ops::rms_norm's one row set): x rows r = 0..m-1 at
// x + r * ldx, x_cap floats readable from x; w (E floats, w_cap readable); y: the incumbent's FP32 output, rows r at
// y + r * ldy, y_cap floats from y; yl: its lane-order copy (rows xlane_floats(cols) apart, yl_cap floats; null: none).
// y names the job's output to the consumer (its in[]) and y / yl are what the incumbent writes on the fallback route
// (and xd::splite then reads y); the PE-only kernel neither reads nor writes them. Their spans are checked on every
// route: an xdPe slot over y or yl is malformed (the split would read a y the producer and the split both write).
// mp: the caller's padded rows (Engine::with_mp); cols: the row length (n).
struct NormJobDesc {
    const float *x = nullptr;
    size_t ldx = 0, x_cap = 0;
    const float *w = nullptr;
    size_t w_cap = 0;
    const float *y = nullptr;
    size_t ldy = 0, y_cap = 0;
    const float *yl = nullptr;
    size_t yl_cap = 0;
};
struct NormDesc {
    int nj = 0;
    NormJobDesc j[NJ_MAX];
    int m = 0, mp = 0, cols = 0;
    float eps = 0.0f;
};
// a launch's uniform arguments: no FP32 output exists in it (y / yl cannot be written)
struct NormCall {
    const float *x[NJ_MAX] = {nullptr, nullptr, nullptr};
    size_t ldx[NJ_MAX] = {0, 0, 0};
    const float *w[NJ_MAX] = {nullptr, nullptr, nullptr};
    uint16_t *pe[NJ_MAX] = {nullptr, nullptr, nullptr};
    int nj = 0, m = 0, mp = 0;
    float eps = 0.0f;
};
// Immutable: made only by plan_norm (every field checked there), never assigned; the launch takes it as it is.
class NormPlan {
  public:
    NormPlan(const NormPlan &) = default;
    NormPlan &operator=(const NormPlan &) = delete;
    Route route() const { return route_; }
    const char *why() const { return why_; }
    int slots() const { return ns_; }                 // xdPe slots written (ROUTE_PE)
    int slot_of(int j) const { return j >= 0 && j < NJ_MAX ? jslot_[j] : -1; }
    int groups() const { return c_.nj * c_.m; }       // work-groups: g = j * m + r (fz::rms_norm_multi's order)
    const NormCall &call() const { return c_; }
  private:
    NormPlan() = default;
    friend NormPlan plan_norm(const NormDesc &, const Consumer &);
    Route route_ = ROUTE_MALFORMED;
    const char *why_ = "not planned";
    int ns_ = 0;
    int jslot_[NJ_MAX] = {-1, -1, -1};
    NormCall c_{};
};

inline NormPlan plan_norm(const NormDesc &d, const Consumer &k) {
    NormPlan p;
    const auto end = [&p](Route r, const char *w) { p.route_ = r; p.why_ = w; return p; };
    // the shape
    if (d.nj < 1 || d.nj > NJ_MAX) return end(ROUTE_MALFORMED, "jobs outside 1..3");
    if (d.m < 1) return end(ROUTE_MALFORMED, "no row (m < 1)");
    if (d.cols < 1 || d.cols > N_INC_MAX) return end(ROUTE_MALFORMED, "row length outside 1..3072");
    if (d.m <= M_MAX && d.mp != pe_mp(d.m)) return end(ROUTE_MALFORMED, "mp != pe_mp(m): the padded rows disagree with the XE launch's");
    // the jobs' pointers and extents: the reads rd, the incumbent's outputs wo
    detail::SpanList<2 * NJ_MAX> rd, wo;
    const size_t lxl = xlane_floats(d.cols);
    for (int j = 0; j < d.nj; ++j) {
        const NormJobDesc &jb = d.j[j];
        if (!jb.x || detail::up(jb.x) % 4) return end(ROUTE_MALFORMED, "input rows missing or not 4-byte aligned");
        if (jb.ldx < (size_t)d.cols || jb.ldx > LD_LIM) return end(ROUTE_MALFORMED, "input row stride below the row length or out of range");
        size_t need = 0;
        if (!detail::mul_add((size_t)(d.m - 1), jb.ldx, (size_t)d.cols, need) || jb.x_cap < need)
            return end(ROUTE_MALFORMED, "input extent smaller than (m - 1) * ldx + cols floats");
        rd.add(jb.x, 0, need * 4);
        if (jb.w) {
            if (detail::up(jb.w) % 4) return end(ROUTE_MALFORMED, "norm weight not 4-byte aligned");
            if (jb.w_cap < (size_t)d.cols) return end(ROUTE_MALFORMED, "norm weight extent smaller than the row length");
            rd.add(jb.w, 0, (size_t)d.cols * 4);
        }
        if (!jb.y) return end(ROUTE_MALFORMED, "no output identity (the incumbent's y) for a job");
        for (int i = 0; i < j; ++i)
            if (d.j[i].y == jb.y) return end(ROUTE_MALFORMED, "two jobs share one output");
        if (detail::up(jb.y) % 4) return end(ROUTE_MALFORMED, "output rows (y) not 4-byte aligned");
        if (jb.ldy < (size_t)d.cols || jb.ldy > LD_LIM) return end(ROUTE_MALFORMED, "output row stride (ldy) below the row length or out of range");
        size_t ny = 0;
        if (!detail::mul_add((size_t)(d.m - 1), jb.ldy, (size_t)d.cols, ny) || jb.y_cap < ny)
            return end(ROUTE_MALFORMED, "output extent smaller than (m - 1) * ldy + cols floats");
        wo.add(jb.y, 0, ny * 4);
        if (jb.yl) {
            if (detail::up(jb.yl) % 4) return end(ROUTE_MALFORMED, "lane-order output (yl) not 4-byte aligned");
            size_t nl = 0;
            if (!detail::mul_add((size_t)d.m, lxl, 0, nl) || jb.yl_cap < nl)
                return end(ROUTE_MALFORMED, "lane-order output (yl) extent smaller than m * xlane_floats(cols) floats");
            wo.add(jb.yl, 0, nl * 4);
        }
    }
    if (!rd.ok || !wo.ok) return end(ROUTE_MALFORMED, "an input or output range wraps around");
    if (detail::self_overlap(wo)) return end(ROUTE_MALFORMED, "two outputs (y / yl of the jobs) overlap");
    // the consumer (both arms write these slots: xd::splite or the norm)
    const detail::ConsumerCheck cc = detail::consumer_check(k, d.m, d.mp, d.cols);
    if (cc.bad) return end(ROUTE_MALFORMED, cc.bad);
    if (detail::any_overlap(cc.pe, rd)) return end(ROUTE_MALFORMED, "an xdPe slot overlaps an input row or a norm weight");
    if (detail::any_overlap(cc.pe, wo))
        return end(ROUTE_MALFORMED, "an xdPe slot overlaps an output y / yl (the fallback's producer writes them, xd::splite reads y)");
    // the PE-only domain
    if (d.m < M_MIN || d.m > M_MAX) return end(ROUTE_FALLBACK, "not a 2..8-row step");
    if (d.cols != E) return end(ROUTE_FALLBACK, "row length is not 2304");
    for (int j = 0; j < d.nj; ++j)
        if (!d.j[j].w) return end(ROUTE_FALLBACK, "a job without a norm weight");
    if (!k.launch) return end(ROUTE_FALLBACK, "no XE attention-input launch this step");
    if (k.other_reader) return end(ROUTE_FALLBACK, "another reader of y / yl this step");
    for (int kk = 0; kk < NMAT; ++kk)
        if (k.present[kk] && !k.xe[kk]) return end(ROUTE_FALLBACK, "mixed-format visit: a matrix outside the XE launch reads y / yl");
    if (cc.sm.ns == 0) return end(ROUTE_FALLBACK, "no XE matrix");
    const void *ids[NJ_MAX] = {d.j[0].y, d.j[1].y, d.j[2].y};
    int js[NJ_MAX] = {-1, -1, -1};
    for (int s = 0; s < cc.sm.ns; ++s) {
        const int j = detail::job_of(ids, d.nj, cc.sm.src[s]);
        if (j < 0) return end(ROUTE_FALLBACK, "an XE slot's input is not an output of this norm");
        js[j] = s;
    }
    for (int j = 0; j < d.nj; ++j)
        if (js[j] < 0) return end(ROUTE_FALLBACK, "an output no XE matrix reads");
    // the plan
    p.ns_ = cc.sm.ns;
    p.c_.nj = d.nj; p.c_.m = d.m; p.c_.mp = d.mp; p.c_.eps = d.eps;
    for (int j = 0; j < d.nj; ++j) {
        p.jslot_[j] = js[j];
        p.c_.x[j] = d.j[j].x; p.c_.ldx[j] = d.j[j].ldx; p.c_.w[j] = d.j[j].w;
        p.c_.pe[j] = k.xdPe + (size_t)js[j] * XE_SLOT;
    }
    return end(ROUTE_PE, "PE-only: rms_norm_pe_m");
}
// plan_norm, a malformed call thrown (nothing may be submitted for it)
inline NormPlan admit_norm(const NormDesc &d, const Consumer &k) {
    NormPlan p = plan_norm(d, k);
    if (p.route() == ROUTE_MALFORMED) throw std::runtime_error(std::string("aip::rms_norm_pe_m: malformed call, nothing launched: ") + p.why());
    return p;
}

// ---- live depth mix + norm -> PE (mix_live_pe_m) ------------------------------------------------------------------
// fz::mix_fused's mix_norm call as mlo::mix_live receives it: st[ns - 1] the current state, st[b < ns - 1] the blocks
// (ggml order, table slot slot[b]), rows t0..t0+m-1 at stride ld, st_cap[s] floats readable from st[s]; the query rows
// (nq rows of cols, q_cap floats; table index qi0); the table tinv / tsc of slot_cap slots x T rows (x NQA scores);
// mk_slot >= 0: the save role (role B) with qall (NQA query row addresses on the card, qall_cap entries), qall_host (the
// host copy the caller uploaded to qall, qall_cap entries) and qall_ext (floats readable from each of those addresses,
// qall_cap entries): role B reads cols floats of every row qall names, so each is checked (non-null, 4-byte aligned,
// cols readable floats, clear of the xdPe slots, of role B's table rows and of the outputs) before anything is
// submitted; per query j: the norm weight w[j] (w_cap[j] floats) and the incumbent's fz::NormOut outputs: y[j] (rows t
// at y + t * cols, y_cap[j] floats), yl[j] (rows xlane_floats(cols) apart, yl_cap[j] floats), yp[j] (bf16 parts: one
// token only, mlo::live_malformed; several tokens with yp are malformed for the incumbent and so here). y names the
// query's output to the consumer; y / yl / yp are written only by the incumbent (the fallback route), never by the
// PE-only kernel, and their spans are checked on every route. nW: warm work-groups.
struct MixDesc {
    int ns = 0;
    const float *st[MIXN] = {};
    size_t st_cap[MIXN] = {};
    int slot[MIXN] = {};
    size_t ld = 0;
    int t0 = 0, m = 0, mp = 0, cols = 0;
    const float *query = nullptr;
    size_t q_cap = 0;
    int nq = 0, qi0 = 0;
    float *tinv = nullptr, *tsc = nullptr;
    int T = 0, NQA = 0, slot_cap = 0;
    int mk_slot = -1;
    const uint64_t *qall = nullptr;
    size_t qall_cap = 0;
    const uint64_t *qall_host = nullptr;
    const size_t *qall_ext = nullptr;
    const float *w[NQ_MAX] = {};
    size_t w_cap[NQ_MAX] = {};
    const float *y[NQ_MAX] = {};
    size_t y_cap[NQ_MAX] = {};
    const float *yl[NQ_MAX] = {};
    size_t yl_cap[NQ_MAX] = {};
    const uint16_t *yp[NQ_MAX] = {};
    float eps = 0.0f;
    int nW = 0;
};
struct MixCall {
    int ns = 0;
    const float *st[NS_MAX] = {};
    int slot[NS_MAX - 1] = {};
    const float *query = nullptr;
    float *tinv = nullptr, *tsc = nullptr;
    const uint64_t *qall = nullptr;
    int T = 0, NQA = 0, qi0 = 0, t0 = 0, m = 0, mp = 0, nq = 0, mk_slot = -1;
    int nA = 0, nB = 0, ngq = 0;     // role A groups nq * m (g = j * m + t), role B groups m * ngq after them
    size_t ld = 0;
    float eps = 0.0f;
    const float *w[NQ_MAX] = {};
    uint16_t *pe[NQ_MAX] = {};
};
class MixPlan {
  public:
    MixPlan(const MixPlan &) = default;
    MixPlan &operator=(const MixPlan &) = delete;
    Route route() const { return route_; }
    const char *why() const { return why_; }
    int slots() const { return ns_; }
    int slot_of(int j) const { return j >= 0 && j < NQ_MAX ? jslot_[j] : -1; }
    bool save() const { return c_.nB > 0; }
    int groups() const { return c_.nA + c_.nB; }
    const MixCall &call() const { return c_; }
  private:
    MixPlan() = default;
    friend MixPlan plan_mix(const MixDesc &, const Consumer &);
    Route route_ = ROUTE_MALFORMED;
    const char *why_ = "not planned";
    int ns_ = 0;
    int jslot_[NQ_MAX] = {-1, -1, -1};
    MixCall c_{};
};

inline MixPlan plan_mix(const MixDesc &d, const Consumer &k) {
    MixPlan p;
    const auto end = [&p](Route r, const char *w) { p.route_ = r; p.why_ = w; return p; };
    const size_t F = sizeof(float);
    // the shape (st[] / slot[] read only within MIXN after this)
    if (d.ns < 1 || d.ns > MIXN) return end(ROUTE_MALFORMED, "states outside 1..12");
    if (d.nq < 1 || d.nq > NQ_MAX) return end(ROUTE_MALFORMED, "queries outside 1..3 (a mix_norm has 1 or 3)");
    if (d.m < 1) return end(ROUTE_MALFORMED, "no row (m < 1)");
    if (d.cols < 1 || d.cols > N_INC_MAX) return end(ROUTE_MALFORMED, "row length outside 1..3072");
    if (d.m <= M_MAX && d.mp != pe_mp(d.m)) return end(ROUTE_MALFORMED, "mp != pe_mp(m): the padded rows disagree with the XE launch's");
    if (d.T < 1 || d.T > T_LIM || d.NQA < 1 || d.NQA > NQA_LIM) return end(ROUTE_MALFORMED, "table geometry (T, NQA) out of range");
    if (d.slot_cap < 1 || d.slot_cap > SLOT_LIM) return end(ROUTE_MALFORMED, "table slot capacity out of range");
    if (d.t0 < 0 || d.m > d.T - d.t0) return end(ROUTE_MALFORMED, "rows t0 .. t0 + m - 1 outside the table's T rows");
    if (d.qi0 < 0 || d.qi0 > d.NQA - d.nq) return end(ROUTE_MALFORMED, "query table index (qi0 < 0 or qi0 + nq > NQA)");
    if (d.ld < 1 || d.ld > LD_LIM) return end(ROUTE_MALFORMED, "row stride out of range");
    if (d.nW < 0) return end(ROUTE_MALFORMED, "negative warm work-groups");
    // pointers, indices and extents: the reads rd, role B's writes wb, the incumbent's outputs wo
    detail::SpanList<MIXN + 1 + NQ_MAX + 2 * (MIXN - 1) + 1> rd;
    detail::SpanList<2> wb;
    detail::SpanList<MIXN> sts;
    detail::SpanList<2 * NQ_MAX> wo;
    for (int s = 0; s < d.ns; ++s) {
        if (!d.st[s] || detail::up(d.st[s]) % 4) return end(ROUTE_MALFORMED, "state row missing or not 4-byte aligned");
        size_t need = 0;
        if (!detail::mul_add((size_t)(d.t0 + d.m - 1), d.ld, (size_t)d.cols, need) || d.st_cap[s] < need)
            return end(ROUTE_MALFORMED, "state extent smaller than (t0 + m - 1) * ld + cols floats");
        sts.add(d.st[s], (size_t)d.t0 * d.ld * F, (need - (size_t)d.t0 * d.ld) * F);
    }
    if (!d.query || detail::up(d.query) % 4) return end(ROUTE_MALFORMED, "query rows missing or not 4-byte aligned");
    if (d.q_cap < (size_t)d.nq * d.cols) return end(ROUTE_MALFORMED, "query extent smaller than nq * cols floats");
    rd.add(d.query, 0, (size_t)d.nq * d.cols * F);
    if (!d.tinv || !d.tsc || detail::up(d.tinv) % 4 || detail::up(d.tsc) % 4) return end(ROUTE_MALFORMED, "table (tinv / tsc) missing or misaligned");
    for (int b = 0; b + 1 < d.ns; ++b) {
        if (d.slot[b] < 0 || d.slot[b] >= d.slot_cap) return end(ROUTE_MALFORMED, "a live block's table slot outside 0 .. slot_cap - 1");
        const size_t r0 = (size_t)d.slot[b] * d.T + d.t0;
        rd.add(d.tinv, r0 * F, (size_t)d.m * F);
        rd.add(d.tsc, (r0 * d.NQA + d.qi0) * F, ((size_t)(d.m - 1) * d.NQA + d.nq) * F);
    }
    if (d.mk_slot >= 0) {
        if (d.mk_slot >= d.slot_cap) return end(ROUTE_MALFORMED, "save slot outside 0 .. slot_cap - 1");
        if (!d.qall || detail::up(d.qall) % 8) return end(ROUTE_MALFORMED, "save role without the query addresses (qall missing or misaligned)");
        if (d.qall_cap < (size_t)d.NQA) return end(ROUTE_MALFORMED, "qall extent smaller than NQA addresses");
        for (int b = 0; b + 1 < d.ns; ++b)
            if (d.slot[b] == d.mk_slot) return end(ROUTE_MALFORMED, "save slot is a live block's slot (role B would write the rows role A reads)");
        rd.add(d.qall, 0, (size_t)d.NQA * 8);
        const size_t r0 = (size_t)d.mk_slot * d.T + d.t0;
        wb.add(d.tinv, r0 * F, (size_t)d.m * F);
        wb.add(d.tsc, r0 * d.NQA * F, (size_t)d.m * d.NQA * F);
    }
    for (int j = 0; j < d.nq; ++j) {
        if (d.w[j]) {
            if (detail::up(d.w[j]) % 4) return end(ROUTE_MALFORMED, "norm weight not 4-byte aligned");
            if (d.w_cap[j] < (size_t)d.cols) return end(ROUTE_MALFORMED, "norm weight extent smaller than the row length");
            rd.add(d.w[j], 0, (size_t)d.cols * F);
        }
        for (int i = 0; i < j; ++i)
            if (d.y[j] && d.y[i] == d.y[j]) return end(ROUTE_MALFORMED, "two queries share one output");
        // the incumbent's outputs (fz::mix_fused_v: y[j] + t * cols, yl[j] + t * xlane_floats(cols), yp[j] one token)
        if (d.y[j]) {
            if (detail::up(d.y[j]) % 4) return end(ROUTE_MALFORMED, "norm output (y) not 4-byte aligned");
            if (d.y_cap[j] < (size_t)d.m * d.cols) return end(ROUTE_MALFORMED, "norm output (y) extent smaller than m * cols floats");
            wo.add(d.y[j], 0, (size_t)d.m * d.cols * F);
        }
        if (d.yl[j]) {
            if (detail::up(d.yl[j]) % 4) return end(ROUTE_MALFORMED, "lane-order output (yl) not 4-byte aligned");
            const size_t nl = (size_t)d.m * xlane_floats(d.cols);
            if (d.yl_cap[j] < nl) return end(ROUTE_MALFORMED, "lane-order output (yl) extent smaller than m * xlane_floats(cols) floats");
            wo.add(d.yl[j], 0, nl * F);
        }
        if (d.yp[j]) {
            if (d.m != 1) return end(ROUTE_MALFORMED, "bf16 parts (yp) of several tokens (mlo::live_malformed: stored without a token offset)");
            if (detail::up(d.yp[j]) % 2) return end(ROUTE_MALFORMED, "bf16 parts (yp) not 2-byte aligned");
        }
    }
    if (!rd.ok || !wb.ok || !sts.ok || !wo.ok) return end(ROUTE_MALFORMED, "an address range wraps around");
    if (detail::any_overlap(wb, rd) || detail::any_overlap(wb, sts) || detail::self_overlap(wb))
        return end(ROUTE_MALFORMED, "role B's table rows overlap a read range");
    if (detail::self_overlap(wo)) return end(ROUTE_MALFORMED, "two outputs (y / yl of the queries) overlap");
    if (detail::any_overlap(wo, wb)) return end(ROUTE_MALFORMED, "an output y / yl overlaps role B's table rows");
    const detail::ConsumerCheck cc = detail::consumer_check(k, d.m, d.mp, d.cols);
    if (cc.bad) return end(ROUTE_MALFORMED, cc.bad);
    if (detail::any_overlap(cc.pe, rd) || detail::any_overlap(cc.pe, sts) || detail::any_overlap(cc.pe, wb))
        return end(ROUTE_MALFORMED, "an xdPe slot overlaps a state row, query row, weight, table entry or qall");
    if (detail::any_overlap(cc.pe, wo))
        return end(ROUTE_MALFORMED, "an xdPe slot overlaps an output y / yl (the fallback's producer writes them, xd::splite reads y)");
    // the save role's query rows: every row qall names (role B reads cols floats of each, qi clamped to NQA - 1)
    if (d.mk_slot >= 0) {
        if (!d.qall_host || !d.qall_ext)
            return end(ROUTE_MALFORMED, "save role without the host copy of qall or its row extents (the rows role B reads are unchecked)");
        for (int i = 0; i < d.NQA; ++i) {
            const uint64_t a = d.qall_host[i];
            if (!a || a % 4) return end(ROUTE_MALFORMED, "a query row qall names is null or not 4-byte aligned");
            if (d.qall_ext[i] < (size_t)d.cols) return end(ROUTE_MALFORMED, "a query row qall names has fewer than cols readable floats");
            detail::SpanList<1> qr;
            qr.add(reinterpret_cast<const void *>(static_cast<uintptr_t>(a)), 0, (size_t)d.cols * F);
            if (!qr.ok) return end(ROUTE_MALFORMED, "a query row qall names wraps around the address space");
            if (detail::any_overlap(qr, cc.pe)) return end(ROUTE_MALFORMED, "a query row qall names overlaps an xdPe slot");
            if (detail::any_overlap(qr, wb)) return end(ROUTE_MALFORMED, "a query row qall names overlaps role B's table rows (tinv / tsc)");
            if (detail::any_overlap(qr, wo)) return end(ROUTE_MALFORMED, "a query row qall names overlaps an output y / yl");
        }
    }
    // the PE-only domain (mlo::live_domain's for MIX_NS_RMS, then the consumer's)
    if (d.m < M_MIN || d.m > M_MAX) return end(ROUTE_FALLBACK, "not a 2..8-row step");
    if (d.cols != E) return end(ROUTE_FALLBACK, "row length is not 2304");
    if (d.ns < NS_MIN || d.ns > NS_MAX) return end(ROUTE_FALLBACK, "live states outside 2..5");
    if (d.ld < (size_t)E || d.ld % 4) return end(ROUTE_FALLBACK, "row stride (ld < 2304 or ld % 4)");
    for (int s = 0; s < d.ns; ++s)
        if (detail::up(d.st[s]) % 16) return end(ROUTE_FALLBACK, "state row not 16-byte aligned");
    if (d.nW > 0) return end(ROUTE_FALLBACK, "warm work-groups (one-token steps only)");
    for (int j = 0; j < d.nq; ++j) {
        if (!d.w[j]) return end(ROUTE_FALLBACK, "a query without a norm weight");
        if (!d.y[j]) return end(ROUTE_FALLBACK, "a query without an FP32 output to name its slot");
    }
    if (!k.launch) return end(ROUTE_FALLBACK, "no XE attention-input launch this step");
    if (k.other_reader) return end(ROUTE_FALLBACK, "another reader of y / yl this step");
    for (int kk = 0; kk < NMAT; ++kk)
        if (k.present[kk] && !k.xe[kk]) return end(ROUTE_FALLBACK, "mixed-format visit: a matrix outside the XE launch reads y / yl");
    if (cc.sm.ns == 0) return end(ROUTE_FALLBACK, "no XE matrix");
    int js[NQ_MAX] = {-1, -1, -1};
    const void *ids[NQ_MAX] = {d.y[0], d.y[1], d.y[2]};
    for (int s = 0; s < cc.sm.ns; ++s) {
        const int j = detail::job_of(ids, d.nq, cc.sm.src[s]);
        if (j < 0) return end(ROUTE_FALLBACK, "an XE slot's input is not an output of this mix");
        js[j] = s;
    }
    for (int j = 0; j < d.nq; ++j)
        if (js[j] < 0) return end(ROUTE_FALLBACK, "an output no XE matrix reads");
    // the plan
    MixCall &c = p.c_;
    c.ns = d.ns;
    for (int s = 0; s < d.ns; ++s) c.st[s] = d.st[s];
    for (int b = 0; b + 1 < d.ns; ++b) c.slot[b] = d.slot[b];
    c.query = d.query; c.tinv = d.tinv; c.tsc = d.tsc; c.qall = d.mk_slot >= 0 ? d.qall : nullptr;
    c.T = d.T; c.NQA = d.NQA; c.qi0 = d.qi0; c.t0 = d.t0; c.m = d.m; c.mp = d.mp; c.nq = d.nq; c.mk_slot = d.mk_slot;
    c.ngq = (d.NQA + QG - 1) / QG;
    c.nA = d.nq * d.m;
    c.nB = d.mk_slot >= 0 ? d.m * c.ngq : 0;
    c.ld = d.ld; c.eps = d.eps;
    p.ns_ = cc.sm.ns;
    for (int j = 0; j < d.nq; ++j) {
        p.jslot_[j] = js[j];
        c.w[j] = d.w[j];
        c.pe[j] = k.xdPe + (size_t)js[j] * XE_SLOT;
    }
    return end(ROUTE_PE, d.mk_slot >= 0 ? "PE-only: mix_live_pe_m with the save role" : "PE-only: mix_live_pe_m");
}
inline MixPlan admit_mix(const MixDesc &d, const Consumer &k) {
    MixPlan p = plan_mix(d, k);
    if (p.route() == ROUTE_MALFORMED) throw std::runtime_error(std::string("aip::mix_live_pe_m: malformed call, nothing launched: ") + p.why());
    return p;
}
// the extents of an engine mix_norm call's buffers (floats, or entries for qall): st_cap from each state (the engine's
// lbuf: T * n_embd), q_cap from the query rows, w_cap from each norm weight, y_cap / yl_cap from each output and its
// lane-order copy (inp: SB * n_embd, ainl + j * sbs: sbs), qall_cap entries of qall (mix_nqa) and of its host copy
// qall_host and the row extents qall_ext (the engine's qa vector: row r of a query tensor of R rows has (R - r) * n_embd)
struct MixExtents {
    size_t st_cap = 0, q_cap = 0, w_cap = 0, y_cap = 0, yl_cap = 0, qall_cap = 0;
    const uint64_t *qall_host = nullptr;
    const size_t *qall_ext = nullptr;
};
// the MixDesc of an engine mix_norm call (MixFT / NormOutT: fz::MixF / fz::NormOut, or host mirrors with their fields);
// every NormOut field is carried (y, w, yl and yp: a multi-row call asking for yp is malformed in plan_mix, as
// mlo::live_malformed makes it for the incumbent)
template <class MixFT, class NormOutT>
inline MixDesc mix_desc(const MixFT &a, int slot_cap, size_t ld, const NormOutT &no, float eps, int n, int ntok, int nW, const MixExtents &x) {
    static_assert(sizeof(a.st) / sizeof(a.st[0]) == MIXN && sizeof(no.y) / sizeof(no.y[0]) == NQ_MAX && sizeof(no.w) / sizeof(no.w[0]) == NQ_MAX &&
                      sizeof(no.yl) / sizeof(no.yl[0]) == NQ_MAX && sizeof(no.yp) / sizeof(no.yp[0]) == NQ_MAX,
                  "aip: fz::MixF / NormOut shape");
    MixDesc d;
    d.ns = a.ns;
    for (int s = 0; s < MIXN; ++s) { d.st[s] = a.st[s]; d.st_cap[s] = x.st_cap; d.slot[s] = a.slot[s]; }
    d.ld = ld; d.t0 = a.t0; d.m = ntok; d.mp = ntok >= 1 && ntok <= M_MAX ? pe_mp(ntok) : 0; d.cols = n;
    d.query = a.query; d.q_cap = x.q_cap; d.nq = a.nq; d.qi0 = a.qi0;
    d.tinv = a.tinv; d.tsc = a.tsc; d.T = a.T; d.NQA = a.NQA; d.slot_cap = slot_cap;
    d.mk_slot = a.mk_slot; d.qall = a.qall; d.qall_cap = x.qall_cap; d.qall_host = x.qall_host; d.qall_ext = x.qall_ext;
    for (int j = 0; j < NQ_MAX; ++j) {
        d.w[j] = no.w[j]; d.w_cap[j] = no.w[j] ? x.w_cap : 0;
        d.y[j] = no.y[j]; d.y_cap[j] = no.y[j] ? x.y_cap : 0;
        d.yl[j] = no.yl[j]; d.yl_cap[j] = no.yl[j] ? x.yl_cap : 0;
        d.yp[j] = no.yp[j];
    }
    d.eps = eps; d.nW = nW;
    return d;
}

// ---- per-lane phases (SYCL-free; Ops: the device policy below or the host test's) ---------------------------------
// Ops: mac(acc, a, b); mul / add / sub / div (a op b, the operands in this order: the device policy's are the plain
// operators, so the kernels' expressions are the incumbent's; a host policy can pin the operand order, which IEEE leaves
// free only for a NaN payload); exp / fmax / sqrt; ld(p, i): float p[i]; ldq(q, i): the address q[i] as const float *;
// st(p, i, v): float store; st16(p, i, h): halfword store; split3(v, a, b, c) (bfsplit.hpp's).
// The kernels do the work-group sums between the phases (fz::wg_sum_c; sg_sum + local memory).
template <class T> [[gnu::always_inline]] inline T sel3(const T (&a)[3], int j) { // constant-index select (no private array)
    T v = a[0];
    if (j == 1) v = a[1];
    if (j == 2) v = a[2];
    return v;
}
// value v of row t, channel k: its three parts at pe_index(mp, t, k) (+ ps, + 2 ps); row 0 also writes channel k's zero
// parts of rows m..mp-1 (bfsplit.hpp pe_store with t0 = 0, cols = E)
template <class Ops> [[gnu::always_inline]] inline void pe_put(uint16_t *pe, int mp, int m, int t, int k, float v) {
    const size_t ps = pe_plane(mp), o = pe_index(mp, t, k);
    uint16_t a, b, c;
    Ops::split3(v, a, b, c);
    Ops::st16(pe, o, a);
    Ops::st16(pe, o + ps, b);
    Ops::st16(pe, o + 2 * ps, c);
    if (t == 0)
        for (int u = m; u < mp; ++u) {
            const size_t z = pe_index(mp, u, k);
            Ops::st16(pe, z, (uint16_t)0);
            Ops::st16(pe, z + ps, (uint16_t)0);
            Ops::st16(pe, z + 2 * ps, (uint16_t)0);
        }
}

// RMS: work-group g = jn * m + r; the lane's 9 channels of row r of job jn and its weight; returns its sum of squares
template <class Ops>
[[gnu::always_inline]] inline float rms_lane_load(const NormCall &c, int g, int l, float (&xv)[MAXV], float (&wv)[MAXV]) {
    const int jn = g / c.m, r = g % c.m;
    const float *x = sel3(c.x, jn) + (size_t)r * sel3(c.ldx, jn);
    const float *w = sel3(c.w, jn);
#pragma unroll
    for (int u = 0; u < MAXV; ++u) {
        const int i = l + WG * u;
        xv[u] = Ops::ld(x, i);
        wv[u] = Ops::ld(w, i);
    }
    float s = 0.0f;
#pragma unroll
    for (int u = 0; u < MAXV; ++u) s = Ops::mac(s, xv[u], xv[u]);
    return s;
}
// RMS: the scale from the work-group sum, the normalized words, their parts
template <class Ops>
[[gnu::always_inline]] inline void rms_lane_pe(const NormCall &c, int g, int l, const float (&xv)[MAXV], const float (&wv)[MAXV], float tot) {
    const int jn = g / c.m, r = g % c.m;
    uint16_t *pe = sel3(c.pe, jn);
    const float scale = Ops::div(1.0f, Ops::sqrt(Ops::add(Ops::div(tot, (float)E), c.eps))); // 1 / sqrt(tot / n + eps)
#pragma unroll
    for (int u = 0; u < MAXV; ++u) {
        const float v = Ops::mul(Ops::mul(xv[u], scale), wv[u]); // (x * scale) * w
        pe_put<Ops>(pe, c.mp, c.m, r, l + WG * u, v);
    }
}

// Mix role A (mix_live_opt.hpp Lane / lane_load / lane_cur_dot / lane_softmax / lane_mix_rms / lane_out_ss with n = E,
// a weight always present and no out; lane_norm_store's stores replaced by the parts)
template <int NS> struct MixLane {
    static_assert(NS >= NS_MIN && NS <= NS_MAX, "aip: 2..5 live states");
    float xv[MAXV], qv0[MAXV], wv[MAXV];
    float tiv[NS - 1], tsv[NS - 1];
    float cis, iv[NS], p[NS];
    float ov[MAXV];
};
template <class Ops, int NS> [[gnu::always_inline]] inline float mix_lane_load(const MixCall &c, int g, int l, MixLane<NS> &s) {
    const int t = g % c.m, j = g / c.m, at = c.t0 + t;
    const float *x = c.st[NS - 1] + (size_t)at * c.ld;
    const float *qp0 = c.query + (size_t)j * E;
    const float *w = sel3(c.w, j);
#pragma unroll
    for (int u = 0; u < MAXV; ++u) {
        const int i = l + WG * u;
        s.xv[u] = Ops::ld(x, i);
        s.qv0[u] = Ops::ld(qp0, i);
        s.wv[u] = Ops::ld(w, i);
    }
#pragma unroll
    for (int b = 0; b < NS - 1; ++b) {
        const size_t row = (size_t)c.slot[b] * c.T + at;
        s.tiv[b] = Ops::ld(c.tinv, row);
        s.tsv[b] = Ops::ld(c.tsc, row * c.NQA + c.qi0 + j);
    }
    float acc = 0.0f;
#pragma unroll
    for (int u = 0; u < MAXV; ++u) acc = Ops::mac(acc, s.xv[u], s.xv[u]);
    return acc;
}
template <class Ops, int NS> [[gnu::always_inline]] inline float mix_lane_cur_dot(float tot, MixLane<NS> &s) {
    s.cis = Ops::div(1.0f, Ops::sqrt(Ops::add(Ops::div(tot, (float)E), 1e-6f)));
    float dd = 0.0f;
#pragma unroll
    for (int u = 0; u < MAXV; ++u) dd = Ops::mac(dd, Ops::mul(s.xv[u], s.cis), s.qv0[u]);
    return dd;
}
template <class Ops, int NS> [[gnu::always_inline]] inline void mix_lane_softmax(float csc, MixLane<NS> &s) {
    float scr[NS];
#pragma unroll
    for (int b = 0; b < NS - 1; ++b) { s.iv[b] = s.tiv[b]; scr[b] = s.tsv[b]; }
    s.iv[NS - 1] = s.cis;
    scr[NS - 1] = csc;
    const float scale = Ops::div(1.0f, Ops::sqrt((float)E));
    float mx = -std::numeric_limits<float>::infinity();
#pragma unroll
    for (int k = 0; k < NS; ++k) mx = Ops::fmax(mx, Ops::mul(scr[k], scale));
    float sum = 0.0f;
#pragma unroll
    for (int k = 0; k < NS; ++k) { s.p[k] = Ops::exp(Ops::sub(Ops::mul(scr[k], scale), mx)); sum = Ops::add(sum, s.p[k]); }
    const float isum = Ops::div(1.0f, sum);
#pragma unroll
    for (int k = 0; k < NS; ++k) s.p[k] = Ops::mul(s.p[k], isum);
}
template <class Ops, int NS> [[gnu::always_inline]] inline void mix_lane_mix(const MixCall &c, int g, int l, MixLane<NS> &s) {
    const int t = g % c.m, at = c.t0 + t;
    const size_t ro = (size_t)at * c.ld;
    float bv[NS - 1][MAXV];
#pragma unroll
    for (int b = 0; b < NS - 1; ++b) {
        const float *xs = c.st[b] + ro;
#pragma unroll
        for (int u = 0; u < MAXV; ++u) bv[b][u] = Ops::ld(xs, l + WG * u);
    }
#pragma unroll
    for (int u = 0; u < MAXV; ++u) {
        float o = 0.0f;
#pragma unroll
        for (int b = 0; b < NS - 1; ++b) o = Ops::mac(o, Ops::mul(bv[b][u], s.iv[b]), s.p[b]);
        o = Ops::mac(o, Ops::mul(s.xv[u], s.iv[NS - 1]), s.p[NS - 1]);
        s.ov[u] = o;
    }
}
template <class Ops, int NS> [[gnu::always_inline]] inline float mix_lane_ss(const MixLane<NS> &s) {
    float ss = 0.0f;
#pragma unroll
    for (int u = 0; u < MAXV; ++u) ss = Ops::mac(ss, s.ov[u], s.ov[u]);
    return ss;
}
template <class Ops, int NS>
[[gnu::always_inline]] inline void mix_lane_pe(const MixCall &c, int g, int l, const MixLane<NS> &s, float tot2) {
    const int t = g % c.m, j = g / c.m;
    const float rs = Ops::div(1.0f, Ops::sqrt(Ops::add(Ops::div(tot2, (float)E), c.eps)));
    uint16_t *pe = sel3(c.pe, j);
#pragma unroll
    for (int u = 0; u < MAXV; ++u) {
        const float v = Ops::mul(Ops::mul(s.ov[u], rs), s.wv[u]); // (o * rs) * w
        pe_put<Ops>(pe, c.mp, c.m, t, l + WG * u, v);
    }
}

// Mix role B (fz::mix_fused_v, g >= nA): work-group gb = g - nA holds token t = gb / ngq, query group qg = gb % ngq
struct SaveLane { float xv[MAXV]; float cis; float dd[QG]; };
template <class Ops, int NS> [[gnu::always_inline]] inline float save_lane_load(const MixCall &c, int gb, int l, SaveLane &s) {
    const int t = gb / c.ngq, at = c.t0 + t;
    const float *x = c.st[NS - 1] + (size_t)at * c.ld;
#pragma unroll
    for (int u = 0; u < MAXV; ++u) s.xv[u] = Ops::ld(x, l + WG * u);
    float acc = 0.0f;
#pragma unroll
    for (int u = 0; u < MAXV; ++u) acc = Ops::mac(acc, s.xv[u], s.xv[u]);
    return acc;
}
// the queries this group scores (QG, or fewer in the last group)
inline int save_nqg(const MixCall &c, int gb) { const int qg = gb % c.ngq; return QG < c.NQA - qg * QG ? QG : c.NQA - qg * QG; }
inline size_t save_row(const MixCall &c, int gb) { return (size_t)c.mk_slot * c.T + c.t0 + gb / c.ngq; }
template <class Ops> [[gnu::always_inline]] inline void save_lane_dots(const MixCall &c, int gb, int l, float tot, SaveLane &s) {
    s.cis = Ops::div(1.0f, Ops::sqrt(Ops::add(Ops::div(tot, (float)E), 1e-6f)));
    const int qg = gb % c.ngq;
    if (l == 0 && qg == 0) Ops::st(c.tinv, save_row(c, gb), s.cis);
#pragma unroll
    for (int j = 0; j < QG; ++j) {
        const int qi = qg * QG + j < c.NQA - 1 ? qg * QG + j : c.NQA - 1;
        const float *qp = Ops::ldq(c.qall, qi);
        float qv[MAXV];
#pragma unroll
        for (int u = 0; u < MAXV; ++u) qv[u] = Ops::ld(qp, l + WG * u);
        float d0 = 0.0f;
#pragma unroll
        for (int u = 0; u < MAXV; ++u) d0 = Ops::mac(d0, Ops::mul(s.xv[u], s.cis), qv[u]);
        s.dd[j] = d0;
    }
}
// lane l < nqg: query qg * QG + l's score, the 16 sub-group values (fold[l * NSG + i]) added from 0.0f in order
template <class Ops> [[gnu::always_inline]] inline void save_lane_store(const MixCall &c, int gb, int l, const float *fold) {
    const int nqg = save_nqg(c, gb), qg = gb % c.ngq;
    if (l >= nqg) return;
    float tt = 0.0f;
    for (int i = 0; i < NSG; ++i) tt = Ops::add(tt, fold[l * NSG + i]);
    Ops::st(c.tsc, save_row(c, gb) * c.NQA + qg * QG + l, tt);
}

} // namespace ink::aip

#if __has_include(<sycl/sycl.hpp>)
// ---- device: policy, kernels, launches --------------------------------------------------------------------------------
namespace ink::aip {
static_assert(WG == ops::OPS_WG && LN == SG && MIXN == fz::MIX_MAX && NS_MAX == fz::MIX_LIVE && N_INC_MAX == 12 * ops::OPS_WG,
              "aip: constants out of step with fused.hpp");
inline constexpr bool HAS_DEVICE = true;

struct DevOps {
    static float mac(float acc, float a, float b) { return ink::mac(acc, a, b); }
    static float mul(float a, float b) { return a * b; }
    static float add(float a, float b) { return a + b; }
    static float sub(float a, float b) { return a - b; }
    static float div(float a, float b) { return a / b; }
    static float exp(float v) { return sycl::exp(v); }
    static float fmax(float a, float b) { return sycl::fmax(a, b); }
    static float sqrt(float v) { return sycl::sqrt(v); }
    template <class I> static float ld(const float *p, I i) { return gptr(p)[i]; }
    static const float *ldq(const uint64_t *q, int i) { return reinterpret_cast<const float *>(gptr(q)[i]); }
    template <class I> static void st(float *p, I i, float v) { gptr(p)[i] = v; }
    static void st16(uint16_t *p, size_t i, uint16_t v) { gptr(p)[i] = v; }
    static void split3(float v, uint16_t &a, uint16_t &b, uint16_t &c) { ink::split3(v, a, b, c); }
};

// kernel names (IGC dumps): _ZTSN3ink3aip6RmsPeKE, _ZTSN3ink3aip6MixPeKILi<NS>ELb<SAVE>EEE
struct RmsPeK {
    NormCall c;
    sycl::local_accessor<float, 1> slm;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }
    [[sycl::reqd_sub_group_size(LN)]] void operator()(sycl::nd_item<1> it) const {
        const int g = (int)it.get_group(0), l = (int)it.get_local_id(0);
        float xv[MAXV], wv[MAXV];
        const float s = rms_lane_load<DevOps>(c, g, l, xv, wv);
        const float tot = fz::wg_sum_c<WG>(it, s, &slm[0], false); // (the only use of local memory)
        rms_lane_pe<DevOps>(c, g, l, xv, wv, tot);
    }
};

template <int NS, bool SAVE> struct MixPeK {
    static_assert(NS >= NS_MIN && NS <= NS_MAX, "aip: MixPeK states");
    MixCall c;
    sycl::local_accessor<float, 1> slm, slmq;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }
    [[sycl::reqd_sub_group_size(LN)]] void operator()(sycl::nd_item<1> it) const {
        const int g = (int)it.get_group(0), l = (int)it.get_local_id(0);
        auto sg = it.get_sub_group();
        const int sid = (int)sg.get_group_linear_id();
        if constexpr (SAVE) {
            if (g >= c.nA) { // role B (fz::mix_fused_v's, as the incumbent runs it in the same launch)
                const int gb = g - c.nA;
                SaveLane sv;
                const float acc = save_lane_load<DevOps, NS>(c, gb, l, sv);
                const float tot = fz::wg_sum_c<WG>(it, acc, &slm[0], false);
                save_lane_dots<DevOps>(c, gb, l, tot, sv);
                const int nqg = save_nqg(c, gb);
#pragma unroll
                for (int j = 0; j < QG; ++j) {
                    const float v = j < nqg ? sg_sum(sg, sv.dd[j]) : 0.0f;
                    if (sg.get_local_linear_id() == 0) slmq[j * NSG + sid] = v;
                }
                sycl::group_barrier(it.get_group());
                save_lane_store<DevOps>(c, gb, l, &slmq[0]);
                return;
            }
        }
        MixLane<NS> s;
        const float acc = mix_lane_load<DevOps, NS>(c, g, l, s);
        // (no closing barrier, as mlo's: slm is written again only after the slmq barrier)
        const float tot = fz::wg_sum_c<WG>(it, acc, &slm[0], false);
        const float dd = mix_lane_cur_dot<DevOps, NS>(tot, s);
        {
            const float v = sg_sum(sg, dd);
            if (sg.get_local_linear_id() == 0) slmq[sid] = v;
        }
        sycl::group_barrier(it.get_group());
        float csc = 0.0f;
        for (int i = 0; i < NSG; ++i) csc += slmq[i];
        mix_lane_softmax<DevOps, NS>(csc, s);
        mix_lane_mix<DevOps, NS>(c, g, l, s);
        const float ss = mix_lane_ss<DevOps, NS>(s);
        const float tot2 = fz::wg_sum_c<WG>(it, ss, &slm[0], false); // (the last use of local memory)
        mix_lane_pe<DevOps, NS>(c, g, l, s, tot2);
    }
};

// the launches: a plan that is not ROUTE_PE throws before anything is submitted
inline sycl::event rms_norm_pe_m(sycl::queue &q, const NormPlan &p) {
    if (p.route() != ROUTE_PE) throw std::runtime_error(std::string("aip::rms_norm_pe_m: not a PE-only plan, nothing launched: ") + p.why());
    const NormCall c = p.call();
    const int ng = p.groups();
    return q.submit([&](sycl::handler &h) {
        sycl::local_accessor<float, 1> slm(NSG, h);
        h.parallel_for(ops::rows_range(ng), RmsPeK{c, slm});
    });
}
template <int NS, bool SAVE> inline sycl::event mix_pe_launch(sycl::queue &q, const MixCall &c, int ng) {
    return q.submit([&](sycl::handler &h) {
        sycl::local_accessor<float, 1> slm(NSG, h), slmq(SAVE ? QG * NSG : NSG, h);
        h.parallel_for(ops::rows_range(ng), MixPeK<NS, SAVE>{c, slm, slmq});
    });
}
template <int NS> inline sycl::event mix_pe_ns(sycl::queue &q, const MixCall &c, bool save, int ng) {
    return save ? mix_pe_launch<NS, true>(q, c, ng) : mix_pe_launch<NS, false>(q, c, ng);
}
inline sycl::event mix_live_pe_m(sycl::queue &q, const MixPlan &p) {
    if (p.route() != ROUTE_PE) throw std::runtime_error(std::string("aip::mix_live_pe_m: not a PE-only plan, nothing launched: ") + p.why());
    const MixCall c = p.call();
    const int ng = p.groups();
    switch (c.ns) { // (plan_mix: 2..5)
    case 2: return mix_pe_ns<2>(q, c, p.save(), ng);
    case 3: return mix_pe_ns<3>(q, c, p.save(), ng);
    case 4: return mix_pe_ns<4>(q, c, p.save(), ng);
    default: return mix_pe_ns<5>(q, c, p.save(), ng);
    }
}
} // namespace ink::aip
#else
namespace ink::aip {
inline constexpr bool HAS_DEVICE = false;
} // namespace ink::aip
#endif
