// mix_live_opt.hpp: Round 16 Rank #1 study arms for the depth mix's role A (fz::mix_fused_v, engine labels mix_norm and
// mix_out). Nothing in the engine includes this header; production is unchanged. Two arms, each selectable on its own:
//
//  MIX_NS_EXACT (arm 1): kernels specialized on the compile-time live state count NS = 2, 3, 4, 5 (NS - 1 blocks + the
//    current state), dispatched on the host. mix_fused_v's short path (INK_MIX_FAST, the fv branch) issues
//    MIX_LIVE - 1 = 4 table-entry pairs and 4 float4 state reads per chunk whatever ns is (a slot past the live states
//    reads table row 0 and the current state's row again), clamps the chunks past the row (lanes 64..255 of chunk 2
//    read the row's last float4 again) and selects every per-state value at run time. Arm 1 reads the NS - 1 live
//    blocks' table entries, NS float4 per live chunk (NS - 1 blocks + the current state) and nothing for a chunk past
//    the row: no dummy load. mix_out: the float4 sums stored by the threads that made them (the incumbent's direct
//    stores); mix_norm: the float4 sums through local memory (the incumbent's transpose), then the norm.
//  MIX_NS_RMS (arm 2): mix_out as arm 1 (the direct float4 stores). mix_norm: lane l (0..255) sums the channels
//    l + 256 u (u = 0..8) it then normalizes, from scalar reads of the NS - 1 blocks and the current state's xv[u]
//    already in its registers (no second read of that row): the 9,216-byte local-memory write, its 9,216-byte read
//    and the work-group barrier between them are gone from every output row.
//
// Calls (mix_live: fz::mix_fused's arguments plus the arm and slot_cap, the table's allocated slots). The decision is
// SYCL-free (live_decide on the LiveDesc that live_desc makes; tools/test_mix_live.cpp runs it) and has three outcomes:
//  - malformed (live_malformed): a call no kernel may launch, whatever the arm (the incumbent's included): a missing or
//    misaligned state, query (nq > 0), table or output, nq = 0 without a save role, a slot of MixF::slot outside
//    0 .. slot_cap - 1 (role A reads every entry), table rows t0 + ntok past T, qi0 + nq past NQA, a save role without
//    qall, outside the table or on a live block's slot, bf16 parts (yp) of several tokens (fz::mix_fused stores them
//    without a token offset), warm work-groups without a sink or with a null / misaligned / empty range, more than
//    INT_MAX work-groups in the incumbent's grid (nq * ntok + nB + nW, nB = ntok * ceil(NQA / 8) with a save role,
//    counted in 64 bits: fz::mix_fused_v and ops::rows_range count it in int), two outputs overlapping, an output over
//    a query row, norm weight, table entry or qall, or an output over a state row unless exactly one work-group reads
//    the states (one query, one token, no save role) and the output is exactly that row (fz::mix_fused's barriers order
//    one work-group's stores after its own reads, never after another's: a cross-group race otherwise):
//    std::runtime_error before anything is submitted (live_admit);
//  - an arm (live_domain == nullptr): n = E = 2304, 2..5 states, 1..8 tokens, no save role (mk_slot < 0: 89 of a
//    one-token plain step's 96 mixes), ld >= n and ld % 4 == 0, every state row 16-byte aligned, mix_out's output
//    16-byte aligned, a destination for every query, no output over a state row or a warm range;
//  - fz::mix_fused(..., fast) unchanged, for every other well-formed call (save roles, NS 1 or 6..12, 9+ tokens, other
//    n or ld, 4-byte aligned rows, a one-work-group call's output written in place exactly over a state row, an output
//    over a warm range, no destination: the incumbent's no-op), whose results the arms equal.
// Warm work-groups (warm.hpp, the 12 an attention mix of one token carries over the next matrix's first 3 MiB) are the
// incumbent's: the same count after the nq * ntok output groups (role B has no group here: nB = 0), the same
// fz::warm_part arguments (work-item (g - nA) * 256 + l of nW * 256).
//
// Why the values are the incumbent's bits (FMA and -DINK_NO_FMA; build.sh: -fp-model=precise, -ffp-contract=off,
// correctly rounded division and square root):
//  - The current state's scale cis: acc = mac(acc, x_u, x_u) for u = 0..8 from 0.0f, fz::wg_sum_c (sub-group xor
//    butterfly, lane 0 of each into local memory, the 16 added from 0.0f in sub-group order), 1 / sqrt(tot / n + 1e-6f).
//  - Its score: dd = mac(dd, x_u * cis, q_u) from 0.0f, sg_sum, lane 0's value per sub-group, added from 0.0f in order.
//  - Softmax over s = 0..NS-1 (blocks in ggml order, then the current state): scr_s * scale with scale = 1 / sqrt(n),
//    mx = fmax chain from -INFINITY, p_s = exp(scr_s * scale - mx), sum from 0.0f in s order, p_s *= 1 / sum.
//  - Channel i: o = 0.0f, then o = mac(o, st_s[i] * iv_s, p_s) for s = 0..NS-1 ascending (the product st * iv rounded
//    on its own, then mac, which is fma or a rounded product + add per INK_NO_FMA), iv_s the table scale of block s and
//    cis for the current state. The same terms in the same order for every arm and layout; a lane only holds other
//    channels. Slots past NS contribute nothing in the incumbent either (s <= cs).
//  - The norm: ss = mac(ss, o_u, o_u) over the lane's channels l + 256 u in u order (the incumbent's layout after its
//    transpose; arm 2's layout from the start), wg_sum_c, rs = 1 / sqrt(tot2 / n + eps), v = (o * rs) * w (or o * rs),
//    stored to y, to yl at xlane_at(i), and as split3 parts to yp, exactly the incumbent's stores.
//
// Layout of this file: a SYCL-free core (constants, the host decision live_desc / inc_groups / one_reader /
// live_malformed / live_domain / live_decide / live_admit / live_call / live_grid / live_kind, templated on the MixF /
// NormOut / Warm types, and the
// per-lane phases of the kernels, templated on an Ops policy for loads, stores and the float functions) that
// tools/test_mix_live.cpp builds with INK_MIX_LIVE_HOST_ONLY defined around its include and runs lane by lane against
// a model of the incumbent; then (without INK_MIX_LIVE_HOST_ONLY) the device policy, the kernels MixLiveK<NS, KIND>
// and the dispatch mix_live. The header defines no macro.
#pragma once
#include <cmath> // (before fused.hpp: ops.hpp uses INFINITY / std::sqrt without including it)
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#ifdef INK_MIX_LIVE_HOST_ONLY
#include "xlane.hpp"
#else
#include "fused.hpp"
#endif

namespace ink::mlo {

// ---- constants -------------------------------------------------------------------------------------------------
constexpr int E = 2304;                 // the row length the arms take (Inkling-2-Mini's n_embd)
constexpr int WG = 256;                 // threads per output work-group (ops::OPS_WG)
constexpr int LN = 16;                  // sub-group size (SG)
constexpr int NSG = WG / LN;            // sub-groups per work-group
constexpr int MAXV = E / WG;            // channels per lane (mix_fused_v<9>'s MAXV for n = 2304)
constexpr int N4 = E / 4;               // float4 chunks per row
constexpr int NC4 = (N4 + WG - 1) / WG; // chunk slots per lane (3: chunk 2 only for lanes 0..63)
constexpr int NC4F = N4 / WG;           // slots every lane fills (2)
constexpr int NS_MIN = 2, NS_MAX = 5;   // live states (fz::MIX_LIVE = 5)
#ifdef INK_WIDE_MULTI
constexpr int NTOK_MAX = 32, NQ_MAX = 3;
#else
constexpr int NTOK_MAX = 8, NQ_MAX = 3;
#endif
constexpr int WARM_MAX = 10;            // fz::WarmSet::MAX
constexpr int MIXN = 12;                // fz::MIX_MAX: the states (and slot entries) of a fz::MixF
constexpr int N_INC_MAX = 12 * WG;      // the longest row fz::mix_fused takes (mix_fused_v<12>)
// bounds of a well-formed call, far above Inkling-2's (T: context rows; slots and query rows: a few hundred); they also
// keep every byte extent below 2^62
constexpr int T_LIM = 1 << 26, NQA_LIM = 1 << 16, SLOT_LIM = 1 << 16, NW_LIM = 1 << 16;
constexpr size_t LD_LIM = (size_t)1 << 32;
static_assert(E % WG == 0 && E % 4 == 0 && WG % LN == 0, "mix_live: row geometry");
static_assert(NC4 == 3 && NC4F == 2 && MAXV == 9, "mix_live: the chunk layout below assumes 2304 = 9 x 256 = 576 float4");

enum MixLiveArm : int { MIX_INCUMBENT = 0, MIX_NS_EXACT = 1, MIX_NS_RMS = 2 };
enum MixLiveKind : int { KIND_OUT = 0, KIND_NORM_V4 = 1, KIND_NORM_RMS = 2 };

inline const char *arm_name(int arm) {
    return arm == MIX_NS_EXACT ? "MIX_NS_EXACT" : arm == MIX_NS_RMS ? "MIX_NS_RMS" : arm == MIX_INCUMBENT ? "incumbent" : "?";
}
inline const char *kind_name(int kind) {
    return kind == KIND_OUT ? "out (float4 direct)" : kind == KIND_NORM_V4 ? "norm (float4 + transpose)" : kind == KIND_NORM_RMS ? "norm (lane-owned)" : "?";
}
// "0" / "incumbent", "1" / "MIX_NS_EXACT", "2" / "MIX_NS_RMS" (exactly; nullptr: def). Anything else throws.
inline int parse_arm(const char *v, int def = MIX_INCUMBENT) {
    if (!v) return def;
    const std::string s(v);
    if (s == "0" || s == "incumbent") return MIX_INCUMBENT;
    if (s == "1" || s == "MIX_NS_EXACT") return MIX_NS_EXACT;
    if (s == "2" || s == "MIX_NS_RMS") return MIX_NS_RMS;
    throw std::runtime_error("mix_live: bad arm '" + s + "' (0 / incumbent, 1 / MIX_NS_EXACT, 2 / MIX_NS_RMS)");
}

// ---- the host decision (SYCL-free) -------------------------------------------------------------------------------
// one call of fz::mix_fused as addresses and shapes (live_desc below fills it from MixF / NormOut / Warm)
struct LiveDesc {
    int arm = MIX_INCUMBENT;
    int ns = 0, nq = 0, ntok = 0, n = 0, t0 = 0, mk_slot = -1, T = 0, NQA = 0, qi0 = 0;
    int slot_cap = 0;                        // table slots allocated: tinv holds slot_cap * T floats, tsc slot_cap * T * NQA
    size_t ld = 0;
    bool norm = false;                       // a NormOut was given (mix_norm); else mix_out
    uintptr_t st[MIXN] = {};                 // st[ns - 1]: the current state; st[s < ns - 1]: blocks (ggml order)
    int slot[MIXN] = {};                     // MixF::slot: table slot of block s (0 past the blocks: role A reads them too)
    uintptr_t query = 0, tinv = 0, tsc = 0, qall = 0, out = 0;
    uintptr_t y[NQ_MAX] = {}, w[NQ_MAX] = {}, yl[NQ_MAX] = {}, yp[NQ_MAX] = {};
    int nW = 0;                              // warm work-groups
    uintptr_t sink = 0;
    int wk = 0;                              // warm ranges (WarmSet::k)
    uintptr_t wp[WARM_MAX] = {};
    size_t wn[WARM_MAX] = {};
};
struct Span { uintptr_t lo = 0, hi = 0; };   // bytes [lo, hi)
// [p, p + bytes) without wrap-around (false: it would wrap)
inline bool span_of(uintptr_t p, size_t bytes, Span &s) {
    if (bytes > std::numeric_limits<uintptr_t>::max() - p) return false;
    s = Span{p, p + bytes};
    return true;
}
inline bool spans_overlap(const Span &a, const Span &b) { return a.lo < a.hi && b.lo < b.hi && a.lo < b.hi && b.lo < a.hi; }
// the byte ranges a call reads and writes, by class (every kernel, the incumbent's and the arms', touches these)
struct LiveSpans {
    static constexpr int NRD = 1 + NQ_MAX + 2 * (MIXN - 1) + 1, NWO = 1 + 3 * NQ_MAX, NWX = 3;
    Span st[MIXN]; int nst = 0;              // the states' rows t0 .. t0 + ntok - 1 (read)
    Span rd[NRD]; int nrd = 0;               // other reads: query rows, norm weights, the live blocks' table entries, qall
    Span wm[WARM_MAX]; int nwm = 0;          // warm ranges (read; the values reach only the sink, on an impossible value)
    Span wo[NWO]; int nwo = 0;               // out, y, yl, yp
    Span wx[NWX]; int nwx = 0;               // other writes: the warm sink, role B's table rows
};
// s for d (whose fields live_malformed checked first); false: a range would wrap around
inline bool live_spans(const LiveDesc &d, LiveSpans &s) {
    const size_t F = sizeof(float), n = (size_t)d.n;
    bool ok = true;
    auto add = [&](Span *a, int &k, uintptr_t p, size_t off, size_t end) { // bytes [p + off, p + end)
        Span sp;
        if (!span_of(p, end, sp)) { ok = false; return; }
        a[k++] = Span{sp.lo + off, sp.hi};
    };
    const size_t row0 = (size_t)d.t0 * d.ld * F, rows = ((size_t)(d.t0 + d.ntok - 1) * d.ld + n) * F;
    for (int q = 0; q < d.ns; ++q) add(s.st, s.nst, d.st[q], row0, rows);
    if (d.nq > 0) {
        add(s.rd, s.nrd, d.query, 0, (size_t)d.nq * n * F);
        if (d.norm)
            for (int j = 0; j < d.nq; ++j)
                if (d.w[j]) add(s.rd, s.nrd, d.w[j], 0, n * F);
        for (int b = 0; b + 1 < d.ns; ++b) {
            const size_t r0 = (size_t)d.slot[b] * d.T + d.t0;
            add(s.rd, s.nrd, d.tinv, r0 * F, (r0 + d.ntok) * F);
            add(s.rd, s.nrd, d.tsc, (r0 * d.NQA + d.qi0) * F, ((r0 + d.ntok - 1) * d.NQA + d.qi0 + d.nq) * F);
        }
        if (d.out) add(s.wo, s.nwo, d.out, 0, (size_t)d.nq * d.ntok * n * F);
        if (d.norm)
            for (int j = 0; j < d.nq; ++j) {
                if (d.y[j]) add(s.wo, s.nwo, d.y[j], 0, (size_t)d.ntok * n * F);
                if (d.yl[j]) add(s.wo, s.nwo, d.yl[j], 0, (size_t)d.ntok * xlane_floats(d.n) * F);
                if (d.yp[j]) add(s.wo, s.nwo, d.yp[j], 0, (size_t)3 * n * sizeof(uint16_t));
            }
    }
    if (d.mk_slot >= 0) { // role B: the query addresses read, the current state's table rows written
        add(s.rd, s.nrd, d.qall, 0, (size_t)d.NQA * sizeof(uint64_t));
        const size_t r0 = (size_t)d.mk_slot * d.T + d.t0;
        add(s.wx, s.nwx, d.tinv, r0 * F, (r0 + d.ntok) * F);
        add(s.wx, s.nwx, d.tsc, r0 * d.NQA * F, (r0 + d.ntok) * d.NQA * F);
    }
    if (d.nW > 0) {
        for (int r = 0; r < d.wk; ++r) add(s.wm, s.nwm, d.wp[r], 0, d.wn[r]);
        add(s.wx, s.nwx, d.sink, 0, sizeof(uint32_t));
    }
    return ok;
}

// the incumbent's grid for d in 64-bit arithmetic: nA + nB + nW (fz::mix_fused_v: nA = nq * ntok, nB = ntok *
// ceil(NQA / 8) with a save role, else 0; nW warm work-groups); for the fields live_malformed checks before it uses this
inline int64_t inc_groups(const LiveDesc &d) {
    const int64_t nA = (int64_t)d.nq * d.ntok, nB = d.mk_slot >= 0 ? (int64_t)d.ntok * (((int64_t)d.NQA + 7) / 8) : 0;
    return nA + nB + (int64_t)d.nW;
}
// d's work-groups that read the state rows: one (exactly one query and one token, no save role), or several (role A's
// nq * ntok groups, and with a save role role B's groups, which read the current state's rows too)
inline bool one_reader(const LiveDesc &d) { return d.nq == 1 && d.ntok == 1 && d.mk_slot < 0; }

// nullptr: a call fz::mix_fused (and so every arm) can launch; else why it is malformed. Order: the shape first (so
// that st[] / slot[] are read only within MIXN), then pointers and indices, then the ranges.
inline const char *live_malformed(const LiveDesc &d) {
    if (d.arm != MIX_INCUMBENT && d.arm != MIX_NS_EXACT && d.arm != MIX_NS_RMS) return "arm: not 0, 1 or 2";
    if (d.n < 1 || d.n > N_INC_MAX) return "row length outside 1..3072";
    if (d.ns < 1 || d.ns > MIXN) return "states outside 1..12";
    if (d.nq < 0 || d.nq > NQ_MAX) return "queries outside 0..3";
    if (d.ntok < 1) return "no token";
    if (d.nq == 0 && d.mk_slot < 0) return "no output and no save role (nq = 0, mk_slot < 0)";
    if (d.T < 1 || d.T > T_LIM || d.NQA < 1 || d.NQA > NQA_LIM) return "table geometry (T, NQA)";
    if (d.slot_cap < 1 || d.slot_cap > SLOT_LIM) return "table slot capacity (slot_cap) missing or out of range";
    if (d.t0 < 0 || d.ntok > d.T - d.t0) return "rows t0 .. t0 + ntok - 1 outside the table's T rows";
    if (d.nq > 0 && (d.qi0 < 0 || d.qi0 > d.NQA - d.nq)) return "query table index (qi0 < 0 or qi0 + nq > NQA)";
    if (d.ld > LD_LIM) return "row stride out of range";
    for (int s = 0; s < d.ns; ++s)
        if (!d.st[s] || d.st[s] % 4) return "state row missing or not 4-byte aligned";
    if (d.nq > 0 && (!d.query || d.query % 4)) return "query rows missing or misaligned";
    if (!d.tinv || !d.tsc || d.tinv % 4 || d.tsc % 4) return "table (tinv / tsc) missing or misaligned";
    if (d.nq > 0) // (role A reads the table at MixF::slot[0..3] (fast path) or [0..11]: slot 0 past the blocks)
        for (int s = 0; s < MIXN; ++s)
            if (d.slot[s] < 0 || d.slot[s] >= d.slot_cap) return "table slot outside 0 .. slot_cap - 1";
    if (d.mk_slot >= 0) {
        if (d.mk_slot >= d.slot_cap) return "save slot outside 0 .. slot_cap - 1";
        if (!d.qall || d.qall % 8) return "save role without the query addresses (qall missing or misaligned)";
        if (d.nq > 0)
            for (int b = 0; b + 1 < d.ns; ++b)
                if (d.slot[b] == d.mk_slot) return "save slot is a live block's slot (role B writes the rows role A reads)";
    }
    if (d.nW < 0 || d.nW > NW_LIM) return "warm work-groups out of range";
    // (every term bounded above: nq <= 3, ntok <= T <= 2^26, NQA <= 2^16, nW <= 2^16; the sum fits int64_t)
    if (inc_groups(d) > (int64_t)std::numeric_limits<int>::max())
        return "grid of more than INT_MAX work-groups (nq * ntok + ntok * ceil(NQA / 8) + nW, counted in 64 bits)";
    if (d.nW > 0) {
        if (!d.sink || d.sink % 4) return "warm work-groups without a 4-byte aligned sink";
        if (d.wk < 0 || d.wk > WARM_MAX) return "warm ranges outside 0..10";
        for (int r = 0; r < d.wk; ++r) // (warm_part reads each range as uint32_t words)
            if (!d.wp[r] || d.wp[r] % 4 || d.wn[r] == 0) return "warm range null, not 4-byte aligned or empty";
    }
    if (d.out % 4) return "output misaligned";
    if (d.norm)
        for (int j = 0; j < d.nq; ++j) {
            if (d.yp[j] && d.ntok != 1) return "bf16 parts (yp) of several tokens (stored without a token offset)";
            if (d.y[j] % 4 || d.w[j] % 4 || d.yl[j] % 4 || d.yp[j] % 2) return "norm output or weight misaligned";
        }
    LiveSpans s;
    if (!live_spans(d, s)) return "address range wraps around";
    // every written range against the others (a write race) and against the reads no kernel orders after its writes (other
    // work-groups read them); the sink and role B's rows against the states as well
    Span w[LiveSpans::NWO + LiveSpans::NWX];
    int nw = 0;
    for (int i = 0; i < s.nwo; ++i) w[nw++] = s.wo[i];
    for (int i = 0; i < s.nwx; ++i) w[nw++] = s.wx[i];
    for (int a = 0; a < nw; ++a) {
        for (int b = a + 1; b < nw; ++b)
            if (spans_overlap(w[a], w[b])) return "two outputs overlap";
        for (int b = 0; b < s.nrd; ++b)
            if (spans_overlap(w[a], s.rd[b])) return "an output overlaps a query row, norm weight, table entry or qall";
        for (int b = 0; b < s.nwm; ++b)
            if (spans_overlap(w[a], s.wm[b])) return "an output overlaps a warm range (cross-group write/read race)";
    }
    for (int a = 0; a < s.nwx; ++a)
        for (int b = 0; b < s.nst; ++b)
            if (spans_overlap(s.wx[a], s.st[b])) return "the sink or a saved table row overlaps a state row";
    // an output (out, y, yl, yp) over a state row: fz::mix_fused's barriers order a work-group's stores after its own
    // reads only. Well-formed (live_domain: the incumbent's in-place case) only with one work-group reading the states
    // and the output exactly the state row it overlaps (no other group reads it; out's channel i is then stored by the
    // thread that read channel i, as the scalar path needs, which has no barrier between its reads and those stores;
    // the other paths and y / yl / yp store after a barrier that follows every read of the group)
    const bool one = one_reader(d);
    for (int a = 0; a < s.nwo; ++a)
        for (int b = 0; b < s.nst; ++b) {
            if (!spans_overlap(s.wo[a], s.st[b])) continue;
            if (!one) return "an output overlaps a state row other work-groups read (cross-group in place: nq * ntok > 1 or a save role)";
            if (s.wo[a].lo != s.st[b].lo || s.wo[a].hi != s.st[b].hi)
                return "an output overlaps a state row without being exactly that row (in place: same row only)";
        }
    return nullptr;
}
// for a well-formed call: nullptr if an arm takes it, else why it goes to fz::mix_fused (the incumbent runs it safely)
inline const char *live_domain(const LiveDesc &d) {
    if (d.arm != MIX_NS_EXACT && d.arm != MIX_NS_RMS) return "arm: incumbent";
    if (d.n != E) return "row length is not 2304";
    if (d.ns < NS_MIN || d.ns > NS_MAX) return "live states outside 2..5";
#ifdef INK_WIDE_MULTI
    if (d.ntok > NTOK_MAX) return "tokens outside 1..32";
#else
    if (d.ntok > NTOK_MAX) return "tokens outside 1..8";
#endif
    if (d.mk_slot >= 0) return "save role (mk_slot >= 0)";
    if (d.ld < (size_t)E || d.ld % 4) return "row stride (ld < 2304 or ld % 4)";
    for (int s = 0; s < d.ns; ++s)
        if (d.st[s] % 16) return "state row not 16-byte aligned";
    if (!d.norm) {
        if (!d.out) return "mix_out without an output (the incumbent's no-op)";
        if (d.out % 16) return "mix_out output not 16-byte aligned";
    } else if (!d.out) {
        for (int j = 0; j < d.nq; ++j)
            if (!d.y[j] && !d.yl[j] && !d.yp[j]) return "norm without a destination for a query (the incumbent's no-op)";
    }
    LiveSpans s;
    if (!live_spans(d, s)) return "address range wraps around"; // (live_malformed refused it already)
    for (int a = 0; a < s.nwo; ++a)
        for (int b = 0; b < s.nst; ++b)
            if (spans_overlap(s.wo[a], s.st[b])) return "an output on exactly a state row, one work-group (in place: the incumbent's)";
    return nullptr;
}
// nullptr: an arm takes the call; else why not (live_malformed's reason, or live_domain's)
inline const char *live_reject(const LiveDesc &d) {
    if (const char *m = live_malformed(d)) return m;
    return live_domain(d);
}
// the grid of an accepted call: nq * ntok output work-groups (g = j * ntok + t), then the nW warm ones (the incumbent's
// nA + nB + nW with nB = 0)
struct LiveGrid { int nA = 0, nW = 0, groups = 0; };
inline LiveGrid live_grid(const LiveDesc &d) { return LiveGrid{d.nq * d.ntok, d.nW, d.nq * d.ntok + d.nW}; }
inline int live_kind(const LiveDesc &d) { return !d.norm ? KIND_OUT : d.arm == MIX_NS_RMS ? KIND_NORM_RMS : KIND_NORM_V4; }
// what mix_live does with a call: ROUTE_LIVE (MixLiveK<ns, kind>), ROUTE_FALLBACK (fz::mix_fused, why) or
// ROUTE_MALFORMED (std::runtime_error before any submission, why)
enum MixLiveRoute : int { ROUTE_LIVE = 0, ROUTE_FALLBACK = 1, ROUTE_MALFORMED = 2 };
struct MixLivePath { bool live = false; int ns = 0, kind = -1; const char *why = nullptr; int route = ROUTE_FALLBACK; };
inline MixLivePath live_decide(const LiveDesc &d) {
    MixLivePath p;
    p.ns = d.ns;
    if (const char *m = live_malformed(d)) { p.route = ROUTE_MALFORMED; p.why = m; return p; }
    if (const char *w = live_domain(d)) { p.route = ROUTE_FALLBACK; p.why = w; return p; }
    p.route = ROUTE_LIVE;
    p.live = true;
    p.kind = live_kind(d);
    return p;
}
// mix_live's decision: the path (also to *path), or std::runtime_error for a malformed call (nothing submitted)
inline MixLivePath live_admit(const LiveDesc &d, MixLivePath *path = nullptr) {
    const MixLivePath p = live_decide(d);
    if (path) *path = p;
    if (p.route == ROUTE_MALFORMED) throw std::runtime_error(std::string("mix_live: malformed call, nothing launched: ") + p.why);
    return p;
}
inline uintptr_t uptr(const void *p) { return reinterpret_cast<uintptr_t>(p); }
// the LiveDesc of a call (MixFT, NormOutT, WarmT: fz::MixF, fz::NormOut, fz::Warm in mix_live; the host test's mirrors
// with the same fields). Every MixF state and slot entry, NormOut entry and WarmSet range is copied: live_malformed
// reads the ones the call uses.
template <class MixFT, class NormOutT, class WarmT>
inline LiveDesc live_desc(int arm, const MixFT &a, int slot_cap, size_t ld, const float *out, const NormOutT *nop, int n, int ntok,
                          const WarmT &wm) {
    static_assert(sizeof(a.st) / sizeof(a.st[0]) == MIXN && sizeof(a.slot) / sizeof(a.slot[0]) == MIXN, "mix_live: MixF holds 12 states");
    static_assert(sizeof(nop->y) / sizeof(nop->y[0]) == NQ_MAX, "mix_live: NormOut holds 3 queries");
    static_assert(sizeof(wm.s.p) / sizeof(wm.s.p[0]) == WARM_MAX && sizeof(wm.s.n) / sizeof(wm.s.n[0]) == WARM_MAX, "mix_live: WarmSet");
    LiveDesc d;
    d.arm = arm; d.ns = a.ns; d.nq = a.nq; d.ntok = ntok; d.n = n; d.t0 = a.t0; d.mk_slot = a.mk_slot;
    d.T = a.T; d.NQA = a.NQA; d.qi0 = a.qi0; d.slot_cap = slot_cap; d.ld = ld; d.norm = nop != nullptr;
    for (int s = 0; s < MIXN; ++s) { d.st[s] = uptr(a.st[s]); d.slot[s] = a.slot[s]; }
    d.query = uptr(a.query); d.tinv = uptr(a.tinv); d.tsc = uptr(a.tsc); d.qall = uptr(a.qall); d.out = uptr(out);
    if (nop)
        for (int j = 0; j < NQ_MAX; ++j) { d.y[j] = uptr(nop->y[j]); d.w[j] = uptr(nop->w[j]); d.yl[j] = uptr(nop->yl[j]); d.yp[j] = uptr(nop->yp[j]); }
    d.nW = wm.nwg; d.sink = uptr(wm.sink); d.wk = wm.s.k;
    for (int r = 0; r < WARM_MAX; ++r) { d.wp[r] = uptr(wm.s.p[r]); d.wn[r] = wm.s.n[r]; }
    return d;
}

// ---- the kernels' per-lane phases (SYCL-free; Ops: the device policy below or the host test's) -------------------
// Ops: mac(acc, a, b); exp / fmax / sqrt (float); ld(p, i) (a float read p[i]); ld4(p, c4, o) (floats 4 c4 .. 4 c4 + 3
// into o, one float4 read on the card); st(p, i, v); st4(p, c4, o); split3(v, p, ps) (bfsplit.hpp split3_store).
// The kernel does the work-group sums between the phases (fz::wg_sum_c, sg_sum + local memory) and, for KIND_NORM_V4,
// the local-memory transpose; every phase is the incumbent's code for its part with the state loops cut to NS.
struct Call { // a launch's uniform arguments (captured by value)
    const float *st[NS_MAX] = {};
    int slot[NS_MAX - 1] = {};
    const float *query = nullptr, *tinv = nullptr, *tsc = nullptr;
    int T = 0, NQA = 0, qi0 = 0, t0 = 0, ntok = 0, n = 0;
    size_t ld = 0;
    float *out = nullptr;
    float eps = 0.0f;
    float *y[NQ_MAX] = {};
    const float *w[NQ_MAX] = {};
    float *yl[NQ_MAX] = {};
    uint16_t *yp[NQ_MAX] = {};
};
// the Call of a call an arm takes (live_decide: ROUTE_LIVE; MixFT / NormOutT as live_desc)
template <class MixFT, class NormOutT>
inline Call live_call(const MixFT &a, size_t ld, float *out, const NormOutT *nop, float eps, int n, int ntok) {
    Call c;
    for (int s = 0; s < a.ns && s < NS_MAX; ++s) c.st[s] = a.st[s];
    for (int b = 0; b + 1 < a.ns && b < NS_MAX - 1; ++b) c.slot[b] = a.slot[b];
    c.query = a.query; c.tinv = a.tinv; c.tsc = a.tsc;
    c.T = a.T; c.NQA = a.NQA; c.qi0 = a.qi0; c.t0 = a.t0; c.ntok = ntok; c.n = n; c.ld = ld;
    c.out = out; c.eps = eps;
    if (nop)
        for (int j = 0; j < NQ_MAX; ++j) { c.y[j] = nop->y[j]; c.w[j] = nop->w[j]; c.yl[j] = nop->yl[j]; c.yp[j] = nop->yp[j]; }
    return c;
}
template <int NS> struct Lane {
    static_assert(NS >= NS_MIN && NS <= NS_MAX, "mix_live: 2..5 live states");
    float xv[MAXV], qv0[MAXV], wv[MAXV]; // the current state's, the query's and the norm weight's channels l + 256 u
    float tiv[NS - 1], tsv[NS - 1];      // the blocks' table scale and score
    float cis, iv[NS], p[NS];            // the current state's scale; per state: scale, softmax weight
    float o4[NC4][4];                    // float4 sums of chunks l + 256 c (KIND_OUT / KIND_NORM_V4)
    float ov[MAXV];                      // the sums of channels l + 256 u (the norm's layout)
};

// phase 1 (role A, before the first work-group sum): the current state, query and weight channels, the live blocks'
// table entries, and the lane's sum of squares of the current state
template <class Ops, int NS, bool NORM>
[[gnu::always_inline]] inline float lane_load(const Call &c, int g, int l, Lane<NS> &s) {
    const int t = g % c.ntok, j = g / c.ntok, at = c.t0 + t;
    const float *x = c.st[NS - 1] + (size_t)at * c.ld;
    const float *qp0 = c.query + (size_t)j * c.n;
    const float *w = NORM ? c.w[j] : nullptr;
#pragma unroll
    for (int u = 0; u < MAXV; ++u) {
        const int i = l + WG * u;
        s.xv[u] = Ops::ld(x, i);
        s.qv0[u] = Ops::ld(qp0, i);
        if constexpr (NORM) s.wv[u] = w ? Ops::ld(w, i) : 0.0f;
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
// phase 2: the current state's scale from the first sum; the lane's part of its score
template <class Ops, int NS> [[gnu::always_inline]] inline float lane_cur_dot(const Call &c, float tot, Lane<NS> &s) {
    s.cis = 1.0f / Ops::sqrt(tot / c.n + 1e-6f);
    float dd = 0.0f;
#pragma unroll
    for (int u = 0; u < MAXV; ++u) dd = Ops::mac(dd, (s.xv[u] * s.cis), s.qv0[u]);
    return dd;
}
// phase 3: the softmax over the NS states from the current state's score csc (the second sum)
template <class Ops, int NS> [[gnu::always_inline]] inline void lane_softmax(const Call &c, float csc, Lane<NS> &s) {
    float scr[NS];
#pragma unroll
    for (int b = 0; b < NS - 1; ++b) { s.iv[b] = s.tiv[b]; scr[b] = s.tsv[b]; }
    s.iv[NS - 1] = s.cis;
    scr[NS - 1] = csc;
    const float scale = 1.0f / Ops::sqrt((float)c.n);
    float mx = -INFINITY;
#pragma unroll
    for (int k = 0; k < NS; ++k) mx = Ops::fmax(mx, scr[k] * scale);
    float sum = 0.0f;
#pragma unroll
    for (int k = 0; k < NS; ++k) { s.p[k] = Ops::exp(scr[k] * scale - mx); sum += s.p[k]; }
    const float isum = 1.0f / sum;
#pragma unroll
    for (int k = 0; k < NS; ++k) s.p[k] *= isum;
}
// chunk slot cc of lane l holds float4 l + 256 cc of the row: slots 0, 1 always, slot 2 for lanes 0..63
[[gnu::always_inline]] inline bool chunk_live(int cc, int l) { return cc < NC4F || l + WG * cc < N4; }
// phase 4, KIND_OUT / KIND_NORM_V4 (arm 1, and arm 2's mix_out): every read of the lane's live chunks first (NS per
// chunk: the NS - 1 blocks, then the current state's row, in L1 from phase 1), then the sums in state order
template <class Ops, int NS> [[gnu::always_inline]] inline void lane_mix_v4(const Call &c, int g, int l, Lane<NS> &s) {
    const int t = g % c.ntok, at = c.t0 + t;
    const size_t ro = (size_t)at * c.ld;
    const float *x = c.st[NS - 1] + ro;
    float sv[NC4][NS][4];
#pragma unroll
    for (int cc = 0; cc < NC4; ++cc) {
        if (!chunk_live(cc, l)) continue;
        const size_t c4 = (size_t)(l + WG * cc);
#pragma unroll
        for (int b = 0; b < NS - 1; ++b) Ops::ld4(c.st[b] + ro, c4, sv[cc][b]);
        Ops::ld4(x, c4, sv[cc][NS - 1]);
    }
#pragma unroll
    for (int cc = 0; cc < NC4; ++cc) {
        if (!chunk_live(cc, l)) continue;
#pragma unroll
        for (int k = 0; k < 4; ++k) s.o4[cc][k] = 0.0f;
#pragma unroll
        for (int b = 0; b < NS; ++b) {
#pragma unroll
            for (int k = 0; k < 4; ++k) s.o4[cc][k] = Ops::mac(s.o4[cc][k], (sv[cc][b][k] * s.iv[b]), s.p[b]);
        }
    }
}
// KIND_OUT: the lane's float4 sums to out's row (j, t), as the incumbent's direct branch
template <class Ops, int NS> [[gnu::always_inline]] inline void lane_store_v4(const Call &c, int g, int l, const Lane<NS> &s) {
    const int t = g % c.ntok, j = g / c.ntok;
    float *orow = c.out + ((size_t)j * c.ntok + t) * c.n;
#pragma unroll
    for (int cc = 0; cc < NC4; ++cc)
        if (chunk_live(cc, l)) Ops::st4(orow, (size_t)(l + WG * cc), s.o4[cc]);
}
// phase 4, KIND_NORM_RMS (arm 2's mix_norm): channels l + 256 u from scalar reads of the NS - 1 blocks (all issued
// before the sums) and the current state's xv[u]
template <class Ops, int NS> [[gnu::always_inline]] inline void lane_mix_rms(const Call &c, int g, int l, Lane<NS> &s) {
    const int t = g % c.ntok, at = c.t0 + t;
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
        for (int b = 0; b < NS - 1; ++b) o = Ops::mac(o, (bv[b][u] * s.iv[b]), s.p[b]);
        o = Ops::mac(o, (s.xv[u] * s.iv[NS - 1]), s.p[NS - 1]);
        s.ov[u] = o;
    }
}
// phase 5 (norm kinds): out (if any) and the lane's sum of squares of its channels
template <class Ops, int NS> [[gnu::always_inline]] inline float lane_out_ss(const Call &c, int g, int l, const Lane<NS> &s) {
    const int t = g % c.ntok, j = g / c.ntok;
    float ss = 0.0f;
#pragma unroll
    for (int u = 0; u < MAXV; ++u) {
        const int i = l + WG * u;
        if (c.out) Ops::st(c.out, ((size_t)j * c.ntok + t) * c.n + i, s.ov[u]);
        ss = Ops::mac(ss, s.ov[u], s.ov[u]);
    }
    return ss;
}
// phase 6 (norm kinds): the norm from the third sum, stored to y, yl and yp of query j, row t
template <class Ops, int NS>
[[gnu::always_inline]] inline void lane_norm_store(const Call &c, int g, int l, const Lane<NS> &s, float tot2) {
    const int t = g % c.ntok, j = g / c.ntok;
    const float rs = 1.0f / Ops::sqrt(tot2 / c.n + c.eps);
    float *yr = c.y[j] ? c.y[j] + (size_t)t * c.n : nullptr;
    float *ylr = c.yl[j] ? c.yl[j] + (size_t)t * xlane_floats(c.n) : nullptr;
    uint16_t *yp = c.yp[j];
    const float *w = c.w[j];
#pragma unroll
    for (int u = 0; u < MAXV; ++u) {
        const int i = l + WG * u;
        const float v = w ? (s.ov[u] * rs) * s.wv[u] : s.ov[u] * rs;
        if (yr) Ops::st(yr, i, v);
        if (ylr) Ops::st(ylr, xlane_at(i), v);
        if (yp) Ops::split3(v, yp + i, (size_t)c.n);
    }
}

#ifndef INK_MIX_LIVE_HOST_ONLY
// ---- device: policy, kernels, dispatch -----------------------------------------------------------------------------
static_assert(WG == ops::OPS_WG && LN == SG && NS_MAX == fz::MIX_LIVE && NS_MAX <= fz::MIX_MAX && WARM_MAX == fz::WarmSet::MAX &&
                  MIXN == fz::MIX_MAX && N_INC_MAX == 12 * ops::OPS_WG,
              "mix_live: constants out of step with fused.hpp / warm.hpp");

struct DevOps {
    static float mac(float acc, float a, float b) { return ink::mac(acc, a, b); }
    static float exp(float v) { return sycl::exp(v); }
    static float fmax(float a, float b) { return sycl::fmax(a, b); }
    static float sqrt(float v) { return sycl::sqrt(v); }
    template <class I> static float ld(const float *p, I i) { return p[i]; }
    static void ld4(const float *p, size_t c4, float (&o)[4]) { // the incumbent's sycl::float4::load
        sycl::float4 v;
        v.load(c4, p);
#pragma unroll
        for (int k = 0; k < 4; ++k) o[k] = v[k];
    }
    template <class I> static void st(float *p, I i, float v) { p[i] = v; }
    static void st4(float *p, size_t c4, const float (&o)[4]) { sycl::float4(o[0], o[1], o[2], o[3]).store(c4, p); }
    static void split3(float v, uint16_t *p, size_t ps) { split3_store(v, p, ps); }
};

// kernel names (IGC dumps: _ZTSN3ink3mlo8MixLiveKILi<NS>ELi<KIND>EEE)
template <int NS, int KIND> class MixLiveK;

template <int NS, int KIND> inline sycl::event live_launch(sycl::queue &q, const Call &c, const LiveGrid &gr, const fz::Warm &wm) {
    static_assert(NS >= NS_MIN && NS <= NS_MAX && KIND >= KIND_OUT && KIND <= KIND_NORM_RMS, "mix_live: kernel");
    constexpr bool NORM = KIND != KIND_OUT;
    const int nA = gr.nA, nW = gr.nW;
    const fz::WarmSet ws = wm.s;
    uint32_t *wsink = wm.sink;
    return q.submit([&](sycl::handler &h) {
        sycl::local_accessor<float, 1> slm(NSG, h), slmq(NSG, h), slo(KIND == KIND_NORM_V4 ? E : 1, h);
        h.parallel_for<MixLiveK<NS, KIND>>(ops::rows_range(nA + nW), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            const int g = (int)it.get_group(0), l = (int)it.get_local_id(0);
            if (g >= nA) { // warm work-groups: the incumbent's (g - nA - nB with nB = 0)
                fz::warm_part(ws, (size_t)(g - nA) * ops::OPS_WG + l, (size_t)nW * ops::OPS_WG, wsink);
                return;
            }
            auto sg = it.get_sub_group();
            const int sid = (int)sg.get_group_linear_id();
            Lane<NS> s;
            const float acc = lane_load<DevOps, NS, NORM>(c, g, l, s);
            // (no closing barrier, as the incumbent's fast path: slm is written again only after the slmq barrier)
            const float tot = fz::wg_sum_c<ops::OPS_WG>(it, acc, &slm[0], false);
            const float dd = lane_cur_dot<DevOps, NS>(c, tot, s);
            {
                const float v = sg_sum(sg, dd);
                if (sg.get_local_linear_id() == 0) slmq[sid] = v;
            }
            sycl::group_barrier(it.get_group());
            float csc = 0.0f;
            for (int i = 0; i < NSG; ++i) csc += slmq[i];
            lane_softmax<DevOps, NS>(c, csc, s);
            if constexpr (KIND == KIND_OUT) {
                lane_mix_v4<DevOps, NS>(c, g, l, s);
                lane_store_v4<DevOps, NS>(c, g, l, s);
            } else {
                if constexpr (KIND == KIND_NORM_V4) { // the incumbent's transpose to the norm's layout
                    lane_mix_v4<DevOps, NS>(c, g, l, s);
#pragma unroll
                    for (int cc = 0; cc < NC4; ++cc) {
                        if (!chunk_live(cc, l)) continue;
                        const int c4 = l + WG * cc;
#pragma unroll
                        for (int k = 0; k < 4; ++k) slo[4 * c4 + k] = s.o4[cc][k];
                    }
                    sycl::group_barrier(it.get_group());
#pragma unroll
                    for (int u = 0; u < MAXV; ++u) s.ov[u] = slo[l + WG * u];
                } else {
                    lane_mix_rms<DevOps, NS>(c, g, l, s);
                }
                const float ss = lane_out_ss<DevOps, NS>(c, g, l, s);
                const float tot2 = fz::wg_sum_c<ops::OPS_WG>(it, ss, &slm[0], false); // (the last use of local memory)
                lane_norm_store<DevOps, NS>(c, g, l, s, tot2);
            }
        });
    });
}
template <int NS> inline sycl::event live_ns(sycl::queue &q, int kind, const Call &c, const LiveGrid &gr, const fz::Warm &wm) {
    if (kind == KIND_OUT) return live_launch<NS, KIND_OUT>(q, c, gr, wm);
    if (kind == KIND_NORM_V4) return live_launch<NS, KIND_NORM_V4>(q, c, gr, wm);
    return live_launch<NS, KIND_NORM_RMS>(q, c, gr, wm);
}

// fz::mix_fused's arguments plus the arm (MIX_INCUMBENT: fz::mix_fused itself) and slot_cap, the slots the table
// (a.tinv / a.tsc) was allocated for. live_admit decides: a malformed call throws std::runtime_error before anything is
// submitted (every arm); an arm runs the calls of its domain; every other call goes to fz::mix_fused(..., fast).
inline sycl::event mix_live(sycl::queue &q, int arm, const fz::MixF &a, int slot_cap, size_t ld, float *out, const fz::NormOut *nop,
                            float eps, int n, int ntok, const fz::Warm &wm = {}, int fast = -1, MixLivePath *path = nullptr) {
    const LiveDesc d = live_desc(arm, a, slot_cap, ld, out, nop, n, ntok, wm);
    const MixLivePath p = live_admit(d, path); // (throws on a malformed call: nothing submitted)
    if (!p.live) return fz::mix_fused(q, a, ld, out, nop, eps, n, ntok, wm, fast);
    const Call c = live_call(a, ld, out, nop, eps, n, ntok);
    const LiveGrid gr = live_grid(d);
    switch (d.ns) { // (live_domain: 2..5)
    case 2: return live_ns<2>(q, p.kind, c, gr, wm);
    case 3: return live_ns<3>(q, p.kind, c, gr, wm);
    case 4: return live_ns<4>(q, p.kind, c, gr, wm);
    default: return live_ns<5>(q, p.kind, c, gr, wm);
    }
}
#endif // INK_MIX_LIVE_HOST_ONLY

} // namespace ink::mlo
