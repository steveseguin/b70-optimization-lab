// ctl_out_pack64.hpp: the loop controls' one-row-per-work-item gain|forget outputs (multi.hpp CtlRows<true>: certified
// F32 halfwords, K_F32H, rank 64, n_embd = 2304 rows) as fixed-rank kernels with the same values bit for bit.
// Round 16 rank 2. Nothing in the engine calls this header yet (zero edits to production files).
//
// Arms
//   CTL64_INCUMBENT  multi.hpp ctl_rows -> CtlRows<true> itself (the reference; ctl_rows64 forwards to it unchanged)
//   CTL64_ORIG       a fixed-rank-64 kernel on the K_F32H rows exactly as certify_half leaves them ([row][64 halfwords],
//                    128-byte rows, four 16-byte loads per 32-value chunk): isolates the fixed-rank code generation
//   CTL64_PACK16     the same kernel on a coalesced copy [row / 16][pair][row % 16], pair = two adjacent halfwords (the
//                    32-bit word K_F32H already holds, element 2p in bits 0-15): the 16 lanes of a sub-group own 16
//                    consecutive rows, so one load of a pair is 16 consecutive words (one 64-byte line) instead of 16
//                    lines 128 bytes apart
// Both new kernels pin the sub-group to 16 lanes (the packed layout's row group; CtlRows lets the compiler choose) and
// take the token, module and row group from the work-group index, so the job pointers and the 64 inputs of a work-group
// are uniform values (CtlRows: per work-item job search and a run-time-indexed job table).
//
// Zero extra card memory: certify_half (gemv2.hpp) writes a certified member's upper halfwords into the FIRST half of
// the member's own FP32 slot (2304 x 64 x 4 = 589,824 bytes) and leaves the SECOND half unused. repack_ctl64_home
// writes the packed copy there (byte PACK_OFFSET = 294,912 of the slot), so every existing K_F32H reader (CtlRows,
// CtlMulti, gemv_pair, ctl_out_r64, dense_pair_t(s), ctl_out_3) still reads the slot's first half unchanged.
//
// Exactness, in FMA builds and in -DINK_NO_FMA builds (mac() is formats.hpp's in both kernels): for each (token, row)
// both kernels do what CtlRows<true> does, operation for operation, in its order:
//   - every weight restored with cert::f32_even_from_pair / f32_odd_from_pair (bits = halfword << 16; the packed copy
//     holds the identical 32-bit words, only their addresses move);
//   - per matrix two distinct 32-term mac chains from +0.0f, columns 0..31 (chunk 0) and 32..63 (chunk 1), each in
//     index order (word w: element 2w then 2w + 1);
//   - CtlRows' 16 virtual lanes zero-initialised, lane c += chunk c (so -0.0f chunk sums become +0.0f exactly as
//     there), lanes 2..15 +0.0f, then the same xor butterfly (offsets 8, 4, 2, 1; v[l] + v[l ^ off]), lane 0's value;
//   - the caller's op on (token, row, gain, forget): ink::CtlOp unchanged (tanh(f), tanh(g),
//     (fo * -1.0f + 1.0f) * cur + ga * msg).
// Every operand in the order CtlRows<true> writes it: mac(acc, weight, x), lane + chunk, v[l] + v[l ^ off].
// The arithmetic lives in one place (detail::row_dots, used by the card kernels and by the host emulation run_host)
// so tools/test_ctl_out_pack64.cpp checks the code the card runs against a verbatim host copy of CtlRows<true>.
//
// INK_CTL64_HOST_ONLY: the layout, validation, arithmetic core and host emulation without SYCL (host tests). There the
// additions, products and fused multiply-adds go through detail::add / mul / fma3, which give the first NaN operand in
// source order (quieted) and otherwise the plain operation's bits. The reason: x86 propagates the NaN in a fixed
// register position, and at -O2 GCC places commutative operands (both multiplicands of fmaf, both operands of
// mulss / addss) in whatever order suits the surrounding code. With plain operators, the surviving NaN payload was
// the compiler's choice per inlining site. That caused the former host-test payload differences between the
// incumbent copy and row_dots: 0 at -O0, millions at -O2, with identical source order. With the explicit rule, the
// host's NaN bits depend only on source operand order, so the host test compares every 32-bit word strictly and
// catches operand-order changes. The card build uses the plain operators, exactly as CtlRows<true>.
// This header defines no macros.
#pragma once
#include "cert_layout.hpp"
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#ifndef INK_CTL64_HOST_ONLY
#include "multi.hpp"
#endif

namespace ink::ctl64 {

constexpr int ROWS = 2304;           // n_embd: rows of loop_<m>_gain / _forget
constexpr int COLS = 64;             // loop.gate_rank: values per row
constexpr int NC = COLS / 32;        // CtlRows' 32-value chunks per row
constexpr int WORDS = COLS / 2;      // 32-bit words (halfword pairs) per row
constexpr int VL = 16;               // CtlRows' virtual lanes (SG) and the packed layout's row group
constexpr int MAX_MODS = 3;          // modules per launch (3: attention q|k|v controls, 1: the MLP control)
constexpr int MAX_TOK = 8;           // tokens per launch (1: plain decode, 2..8: DSpark checks)
constexpr int WG_DEFAULT = 64;       // work-items per work-group (ctl_rows' default)
constexpr size_t HI16_BYTES = (size_t)ROWS * COLS * 2;   // 294,912: the certified rows (slot bytes [0, HI16_BYTES))
constexpr size_t F32_BYTES = (size_t)ROWS * COLS * 4;    // 589,824: the member's FP32 slot
constexpr size_t PACK_OFFSET = HI16_BYTES;               // the packed copy: slot bytes [PACK_OFFSET, F32_BYTES)
constexpr size_t PACK_WORDS = (size_t)ROWS * WORDS;      // 73,728 words per packed matrix
constexpr size_t W_ALIGN = 64;       // weight slots (certify_half requires 64-byte aligned members)
constexpr size_t X_ALIGN = 16;       // the 64 inputs (16-byte loads, as CtlRows' load_x32)
static_assert(NC == 2 && WORDS == 32 && ROWS % VL == 0 && ROWS % WG_DEFAULT == 0, "rank-64 / 2304-row kernel");
static_assert(PACK_OFFSET % W_ALIGN == 0 && 2 * HI16_BYTES == F32_BYTES, "packed copy in the slot's second half");

enum Ctl64Arm : int { CTL64_INCUMBENT = 0, CTL64_ORIG = 1, CTL64_PACK16 = 2 };
inline const char *arm_name(int a) {
    return a == CTL64_INCUMBENT ? "CtlRows<true>" : a == CTL64_ORIG ? "CTL64_ORIG" : a == CTL64_PACK16 ? "CTL64_PACK16" : "?";
}

// ---- the packed layout -------------------------------------------------------------------------------------------
// word (row r, pair p) of a packed matrix: [r / 16][p][r % 16]
constexpr size_t pack_index(int r, int p) { return ((size_t)(r / VL) * WORDS + (size_t)p) * VL + (size_t)(r % VL); }
// packed word i holds source word pack_source(i) = r * 32 + p of the K_F32H rows
constexpr size_t pack_source(size_t i) {
    const size_t lane = i % VL, p = (i / VL) % WORDS, grp = i / ((size_t)VL * WORDS);
    return (grp * VL + lane) * WORDS + p;
}
// one packed word (the device repack runs this for i = 0 .. PACK_WORDS - 1: consecutive writes)
inline void repack_word(const uint32_t *src, uint32_t *dst, size_t i) { dst[i] = src[pack_source(i)]; }

// ---- host-side checks --------------------------------------------------------------------------------------------
struct Span {
    uintptr_t lo = 0, hi = 0;
};
inline Span span(const void *p, size_t bytes, const char *what) {
    const uintptr_t lo = reinterpret_cast<uintptr_t>(p);
    if (bytes > std::numeric_limits<uintptr_t>::max() - lo) throw std::invalid_argument(std::string("ctl64: ") + what + ": extent overflows");
    return {lo, lo + bytes};
}
inline bool overlap(Span a, Span b) { return a.lo < b.hi && b.lo < a.hi; }
inline bool aligned(const void *p, size_t a) { return reinterpret_cast<uintptr_t>(p) % a == 0; }

// repack arguments: both non-null, 2304 x 64 only, 64-byte aligned, source and destination disjoint
inline void check_repack(const void *src_hi16, const void *dst_packed, int rows, int cols) {
    if (!src_hi16 || !dst_packed) throw std::invalid_argument("repack_ctl64_hi16: null buffer");
    if (rows != ROWS || cols != COLS) throw std::invalid_argument("repack_ctl64_hi16: rows must be 2304 and cols 64");
    if (rows % VL) throw std::invalid_argument("repack_ctl64_hi16: rows not a multiple of 16");
    if (!aligned(src_hi16, W_ALIGN) || !aligned(dst_packed, W_ALIGN))
        throw std::invalid_argument("repack_ctl64_hi16: source and destination must be 64-byte aligned");
    if (overlap(span(src_hi16, HI16_BYTES, "repack source"), span(dst_packed, HI16_BYTES, "repack destination")))
        throw std::invalid_argument("repack_ctl64_hi16: source and destination overlap");
}
// the slot contract of repack_ctl64_home: a certified member's whole FP32 slot (at least F32_BYTES, 64-byte aligned)
inline void check_home(const void *slot, size_t slot_bytes) {
    if (!slot) throw std::invalid_argument("repack_ctl64_home: null slot");
    if (!aligned(slot, W_ALIGN)) throw std::invalid_argument("repack_ctl64_home: slot not 64-byte aligned");
    if (slot_bytes < F32_BYTES) throw std::invalid_argument("repack_ctl64_home: slot smaller than the FP32 tensor (589,824 bytes)");
    (void)span(slot, F32_BYTES, "slot");
}
// host reference of the packed copy from the halfwords' values (memcpy reads: any storage type, little-endian pairs
// as K_F32H: element 2p in bits 0-15, element 2p + 1 in bits 16-31)
inline void repack_host(const uint16_t *src_hi16, uint32_t *dst_packed, int rows, int cols) {
    check_repack(src_hi16, dst_packed, rows, cols);
    const unsigned char *s = reinterpret_cast<const unsigned char *>(src_hi16);
    for (int r = 0; r < ROWS; ++r)
        for (int p = 0; p < WORDS; ++p) {
            uint16_t lo, hi;
            std::memcpy(&lo, s + 2 * ((size_t)r * COLS + 2 * p), 2);
            std::memcpy(&hi, s + 2 * ((size_t)r * COLS + 2 * p + 1), 2);
            const uint32_t w = (uint32_t)lo | ((uint32_t)hi << 16);
            std::memcpy(reinterpret_cast<unsigned char *>(dst_packed) + 4 * pack_index(r, p), &w, 4);
        }
}

// ---- jobs ----------------------------------------------------------------------------------------------------------
// one module: g / f = the gain / forget slots (K_F32H rows from byte 0; CTL64_PACK16 reads the packed copy at
// PACK_OFFSET), token t's 64 inputs at x + t * ldx, the op on (token, row, gain value, forget value)
template <class Op> struct ModT {
    const uint8_t *g = nullptr, *f = nullptr;
    const float *x = nullptr;
    int ldx = 0;
    Op op{};
};
// nm modules (1..3) x nt tokens (1..8); work-item s0 = (t * nm + k) * 2304 + r (CtlRows' order); wg work-items per group
template <class Op> struct JobsT {
    ModT<Op> m[MAX_MODS];
    int nm = 0, nt = 1, wg = WG_DEFAULT;
};
// the dot values themselves (bench and test: compares the gain and forget sums before the op): g[t * n + r], f[...]
struct DotOp {
    float *g = nullptr, *f = nullptr;
    int n = ROWS;
    void operator()(int k, int i, float gv, float fv) const {
        const size_t j = (size_t)k * n + i;
        g[j] = gv;
        f[j] = fv;
    }
};
template <class Op> concept CtlOpLike = requires(Op o) { o.cur; o.msg; o.y; o.n; };
template <class Op> concept DotOpLike = requires(Op o) { o.g; o.f; o.n; } && !CtlOpLike<Op>;

// work-item s0's (token, module, row)
struct Item {
    int t, k, r;
};
constexpr Item item_of(int s0, int nm) {
    const int tm = s0 / ROWS, t = tm / nm;
    return {t, tm - t * nm, s0 - tm * ROWS};
}

// every check before a launch (std::invalid_argument): arm; nm 1..3; nt 1..8; wg a multiple of 16 dividing 2304 (<= 1024);
// per module non-null 64-byte aligned g / f, non-null 16-byte aligned x, ldx >= 0 and (nt > 1) 0 or a multiple of 4 >= 64;
// the op's buffers non-null and 4-byte aligned, n == 2304; no written range overlapping another written range or any
// range a launch reads or protects. Protected: every module's WHOLE gain and forget slots (F32_BYTES each: the K_F32H
// rows that ORIG and every engine reader use, AND the packed copy that PACK16 reads), whichever arm launches. An
// ORIG output there would destroy the next PACK16 launch's weights, or the engine's. Also every x, cur and msg.
// Read-only ranges may be shared.
template <class Op> inline void validate(const JobsT<Op> &jb, int arm) {
    static_assert(CtlOpLike<Op> || DotOpLike<Op>, "ctl64: the op must be CtlOp-like (cur, msg, y, n) or DotOp-like (g, f, n)");
    auto bad = [](const std::string &w) { throw std::invalid_argument("ctl64: " + w); };
    if (arm != CTL64_ORIG && arm != CTL64_PACK16) bad("arm must be CTL64_ORIG or CTL64_PACK16");
    if (jb.nm < 1 || jb.nm > MAX_MODS) bad("nm must be 1..3");
    if (jb.nt < 1 || jb.nt > MAX_TOK) bad("M (tokens) must be 1..8");
    if (jb.wg < VL || jb.wg > 1024 || jb.wg % VL || ROWS % jb.wg) bad("wg must be a multiple of 16 that divides 2304 (<= 1024)");
    Span in[MAX_MODS * 5], out[MAX_MODS * 2]; // per module: gain, forget, x, cur, msg / y or g, f
    int nin = 0, nout = 0;
    const size_t vec = (size_t)jb.nt * ROWS * sizeof(float);
    for (int k = 0; k < jb.nm; ++k) {
        const ModT<Op> &m = jb.m[k];
        const std::string mk = "module " + std::to_string(k) + ": ";
        if (!m.g || !m.f) bad(mk + "null gain / forget slot");
        if (!aligned(m.g, W_ALIGN) || !aligned(m.f, W_ALIGN)) bad(mk + "gain / forget slot not 64-byte aligned");
        if (!m.x) bad(mk + "null x");
        if (!aligned(m.x, X_ALIGN)) bad(mk + "x not 16-byte aligned");
        const int ldx = m.ldx;
        if (ldx < 0 || ldx > (1 << 26)) bad(mk + "ldx out of range");
        if (jb.nt > 1 && ldx != 0 && (ldx < COLS || ldx % 4)) bad(mk + "ldx must be 0 or a multiple of 4 >= 64");
        in[nin++] = span(m.g, F32_BYTES, "gain slot"); // both halves: rows [0, PACK_OFFSET), packed copy [PACK_OFFSET, F32_BYTES)
        in[nin++] = span(m.f, F32_BYTES, "forget slot");
        const size_t xb = ((size_t)(jb.nt - 1) * (size_t)ldx + COLS) * sizeof(float);
        in[nin++] = span(m.x, xb, "x");
        if (m.op.n != ROWS) bad(mk + "op.n must be 2304");
        if constexpr (CtlOpLike<Op>) {
            if (!m.op.cur || !m.op.msg || !m.op.y) bad(mk + "null cur / msg / y");
            if (!aligned(m.op.cur, 4) || !aligned(m.op.msg, 4) || !aligned(m.op.y, 4)) bad(mk + "cur / msg / y not 4-byte aligned");
            in[nin++] = span(m.op.cur, vec, "cur");
            in[nin++] = span(m.op.msg, vec, "msg");
            out[nout++] = span(m.op.y, vec, "y");
        } else {
            if (!m.op.g || !m.op.f) bad(mk + "null g / f outputs");
            if (!aligned(m.op.g, 4) || !aligned(m.op.f, 4)) bad(mk + "g / f outputs not 4-byte aligned");
            out[nout++] = span(m.op.g, vec, "g out");
            out[nout++] = span(m.op.f, vec, "f out");
        }
    }
    for (int a = 0; a < nout; ++a) {
        for (int b = 0; b < nin; ++b)
            if (overlap(out[a], in[b])) bad("an output overlaps a weight slot (either half), x, cur or msg range");
        for (int b = a + 1; b < nout; ++b)
            if (overlap(out[a], out[b])) bad("two outputs overlap");
    }
}

// ---- the arithmetic (card kernels and host emulation) ----------------------------------------------------------------
namespace detail {
#ifdef INK_CTL64_HOST_ONLY
// Host emulation uses native IEEE-754 operations; noinline prevents GCC -O2 from commuting addss/mulss register
// operands differently between the candidate and independent incumbent reference when two NaNs meet.
[[gnu::noinline]] inline float add(float a, float b) { return a + b; }
[[gnu::noinline]] inline float mul_sep(float a, float b) { return a * b; }
[[gnu::noinline]] inline float mac(float acc, float a, float b) {
#ifdef INK_NO_FMA
    const float p = mul_sep(a, b);
    return add(acc, p);
#else
    return std::fma(a, b, acc);
#endif
}
#else
inline float add(float a, float b) { return a + b; }
inline float mac(float acc, float a, float b) {
    return ink::mac(acc, a, b); // formats.hpp: FMA, or (INK_NO_FMA) the rounded product then the addition
}
#endif
inline void load_x32(const float *xv, float *xs) {
#ifdef INK_CTL64_HOST_ONLY
    for (int i = 0; i < 32; ++i) xs[i] = xv[i];
#else
    ink::load_x32(xv, xs); // gemv2.hpp: eight 16-byte loads, as CtlRows
#endif
}
// one 32-term chain (chunk c of one matrix): w = the row's words 16c .. 16c + 15, xs = x[32c .. 32c + 32); CtlRows<true>'s
// order: word 4q + k gives element 8q + 2k (even) then 8q + 2k + 1 (odd)
inline float chunk_sum(const uint32_t *w, const float *xs) {
    float sm = 0.0f;
#pragma GCC unroll 4
    for (int q = 0; q < 4; ++q)
#pragma GCC unroll 4
        for (int k = 0; k < 4; ++k) {
            sm = mac(sm, cert::f32_even_from_pair(w[4 * q + k]), xs[8 * q + 2 * k]);
            sm = mac(sm, cert::f32_odd_from_pair(w[4 * q + k]), xs[8 * q + 2 * k + 1]);
        }
    return sm;
}
// CtlRows' reduction of one matrix: 16 virtual lanes from +0.0f, lane c % 16 += chunk c, xor butterfly 8, 4, 2, 1
// (operands as CtlRows writes them: lane + chunk, v[l] + v[l ^ off])
inline float butterfly(const float *cs) {
    float v[VL];
#pragma GCC unroll 16
    for (int l = 0; l < VL; ++l) v[l] = 0.0f;
#pragma GCC unroll 2
    for (int c = 0; c < NC; ++c) v[c % VL] = add(v[c % VL], cs[c]);
#pragma GCC unroll 4
    for (int off = VL / 2; off > 0; off >>= 1) {
        float t[VL];
#pragma GCC unroll 16
        for (int l = 0; l < VL; ++l) t[l] = add(v[l], v[l ^ off]);
#pragma GCC unroll 16
        for (int l = 0; l < VL; ++l) v[l] = t[l];
    }
    return v[0];
}
// the K_F32H rows as certify_half leaves them: row r's 32 words at slot + 128 r (CtlRows' four 16-byte loads per chunk)
struct RowOrig {
    const uint32_t *a, *b; // row r's word 0 in the gain / forget
    void words(int c, int j, uint32_t *w) const {
        const uint32_t *wr = (j ? b : a) + 16 * c;
#ifdef INK_CTL64_HOST_ONLY
        for (int i = 0; i < 16; ++i) w[i] = wr[i];
#else
        using V = sycl::vec<uint32_t, 4>;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const V v = *(const V *)(wr + 4 * q);
#pragma unroll
            for (int k = 0; k < 4; ++k) w[4 * q + k] = v[k];
        }
#endif
    }
};
// the packed copy: row r's word p at [r / 16][p][r % 16] (lanes of consecutive rows read consecutive words)
struct RowPack {
    const uint32_t *a, *b; // word (r, pair 0) of the packed gain / forget
    void words(int c, int j, uint32_t *w) const {
        const uint32_t *p = (j ? b : a) + (size_t)VL * 16 * c;
#pragma GCC unroll 16
        for (int i = 0; i < 16; ++i) w[i] = p[(size_t)VL * i];
    }
};
// gain and forget of one (token, row): all 32 weight words of a chunk are loaded before its two chains start
template <class L> inline void row_dots(const L &ld, const float *xt, float &g, float &f) {
    float cg[NC], cf[NC];
    {
        float xs[32];
        uint32_t wg[16], wf[16];
        load_x32(xt, xs);
        ld.words(0, 0, wg);
        ld.words(0, 1, wf);
        cg[0] = chunk_sum(wg, xs);
        cf[0] = chunk_sum(wf, xs);
    }
    {
        float xs[32];
        uint32_t wg[16], wf[16];
        load_x32(xt + 32, xs);
        ld.words(1, 0, wg);
        ld.words(1, 1, wf);
        cg[1] = chunk_sum(wg, xs);
        cf[1] = chunk_sum(wf, xs);
    }
    g = butterfly(cg);
    f = butterfly(cf);
}
// pointers as the host has them
struct HostAd {
    template <class T> T *ptr(T *p) const { return p; }
    template <class Op> Op op(const Op &o) const { return o; }
};
// work-item lid of the work-group whose first item is gbase (gbase a multiple of wg, wg | 2304: one (token, module) per
// work-group, so t, k and every pointer below are the same for the whole work-group)
template <int ARM, class Op, class Ad> inline void item(const JobsT<Op> &jb, int gbase, int lid, const Ad &ad) {
    static_assert(ARM == CTL64_ORIG || ARM == CTL64_PACK16, "ctl64: kernel arm");
    const int tm = gbase / ROWS;
    if (tm >= jb.nt * jb.nm) return;
    const int t = tm / jb.nm, k = tm - t * jb.nm;
    const int r = gbase - tm * ROWS + lid;
    ModT<Op> m = jb.m[0]; // (constant indexes: no run-time-indexed job table)
    if (k >= 1) m = jb.m[1];
    if (k >= 2) m = jb.m[2];
    const uint32_t *A = ad.ptr(reinterpret_cast<const uint32_t *>(m.g));
    const uint32_t *B = ad.ptr(reinterpret_cast<const uint32_t *>(m.f));
    const float *xt = ad.ptr(m.x) + (size_t)t * (size_t)m.ldx;
    float g, f;
    if constexpr (ARM == CTL64_ORIG) {
        const size_t o = (size_t)r * WORDS;
        row_dots(RowOrig{A + o, B + o}, xt, g, f);
    } else {
        const size_t o = PACK_OFFSET / 4 + (size_t)(r / VL) * VL * WORDS + (size_t)(r % VL);
        row_dots(RowPack{A + o, B + o}, xt, g, f);
    }
    ad.op(m.op)(t, r, g, f);
}
} // namespace detail

// a validated launch: make_plan validates once, run (card) / run_plan_host (host emulation) per step, with no
// per-launch host checks. Immutable to callers: the jobs and the arm are private, set only by make_plan's validated
// copy. There is no default constructor, and jobs() returns a copy, so no caller can null or move a pointer of a
// validated plan and still submit it. Copies of a plan are copies of a validated plan.
template <class Op> class Plan;
template <class Op> Plan<Op> make_plan(const JobsT<Op> &jb, int arm);
template <class Op> class Plan {
  public:
    JobsT<Op> jobs() const { return jb_; }
    int arm() const { return arm_; }

  private:
    Plan(const JobsT<Op> &jb, int arm) : jb_(jb), arm_(arm) {}
    JobsT<Op> jb_;
    int arm_;
    friend Plan make_plan<Op>(const JobsT<Op> &, int);
};
template <class Op> inline Plan<Op> make_plan(const JobsT<Op> &jb, int arm) {
    validate(jb, arm);
    return Plan<Op>(jb, arm);
}

// host emulation of a kernel arm (tests): every work-group, every work-item, the card kernel's item()
template <int ARM, class Op> inline void run_host_unchecked(const JobsT<Op> &jb) {
    const int total = jb.nt * jb.nm * ROWS;
    for (int gb = 0; gb < total; gb += jb.wg)
        for (int lid = 0; lid < jb.wg; ++lid) detail::item<ARM>(jb, gb, lid, detail::HostAd{});
}
template <int ARM, class Op> inline void run_host(const JobsT<Op> &jb) {
    validate(jb, ARM);
    run_host_unchecked<ARM>(jb);
}
// run()'s host twin: a validated plan, no further checks
template <class Op> inline void run_plan_host(const Plan<Op> &p) {
    if (p.arm() == CTL64_ORIG) run_host_unchecked<CTL64_ORIG>(p.jobs());
    else run_host_unchecked<CTL64_PACK16>(p.jobs());
}

#ifndef INK_CTL64_HOST_ONLY
namespace detail {
// global-memory pointers (gemv.hpp gptr: the job fields are generic pointers to the compiler)
struct DevAd {
    template <class T> T *ptr(T *p) const { return gptr(p); }
    template <class Op> Op op(Op o) const {
        if constexpr (CtlOpLike<Op>) {
            o.cur = gptr(o.cur);
            o.msg = gptr(o.msg);
            o.y = gptr(o.y);
        } else if constexpr (DotOpLike<Op>) {
            o.g = gptr(o.g);
            o.f = gptr(o.f);
        }
        return o;
    }
};
} // namespace detail

// the card kernels: one work-item per (token, row) of one module, 16-lane sub-groups of 16 consecutive rows
template <int ARM, class Op = CtlOp> struct Rows64 {
    JobsT<Op> jb;
    [[sycl::reqd_sub_group_size(SG)]] void operator()(sycl::nd_item<1> it) const {
        detail::item<ARM>(jb, (int)it.get_group(0) * jb.wg, (int)it.get_local_id(0), detail::DevAd{});
    }
};
// the packed copy (consecutive destination words; a permutation of the 32-bit words of the K_F32H rows)
struct Repack64 {
    const uint32_t *src;
    uint32_t *dst;
    void operator()(sycl::id<1> i) const { repack_word(src, dst, i[0]); }
};
static_assert(SG == VL, "ctl64: the packed row group is the sub-group");

// src_hi16: the K_F32H rows (2304 x 64 halfwords); dst_packed: room for 2304 x 32 words, disjoint from src
inline sycl::event repack_ctl64_hi16(sycl::queue &q, const uint16_t *src_hi16, uint32_t *dst_packed, int rows, int cols) {
    check_repack(src_hi16, dst_packed, rows, cols);
    return q.parallel_for(sycl::range<1>(PACK_WORDS), Repack64{reinterpret_cast<const uint32_t *>(src_hi16), dst_packed});
}
// the packed copy into the unused second half of a certified member's FP32 slot (0 extra bytes)
inline sycl::event repack_ctl64_home(sycl::queue &q, uint8_t *slot, size_t slot_bytes) {
    check_home(slot, slot_bytes);
    return repack_ctl64_hi16(q, reinterpret_cast<const uint16_t *>(slot), reinterpret_cast<uint32_t *>(slot + PACK_OFFSET), ROWS, COLS);
}

// one launch of a validated plan (make_plan: every check; here none)
template <class Op> inline sycl::event run(sycl::queue &q, const Plan<Op> &p) {
    const JobsT<Op> jb = p.jobs();
    const sycl::nd_range<1> nr(sycl::range<1>((size_t)jb.nt * jb.nm * ROWS), sycl::range<1>((size_t)jb.wg));
    if (p.arm() == CTL64_ORIG) return q.parallel_for(nr, Rows64<CTL64_ORIG, Op>{jb});
    return q.parallel_for(nr, Rows64<CTL64_PACK16, Op>{jb});
}
template <class Op> inline sycl::event launch(sycl::queue &q, const JobsT<Op> &jb, int arm) { return run(q, make_plan(jb, arm)); }

// the engine's job list (control_multi / control(): ctl_add of K_F32H gain|forget pairs) as a ctl64 job list
inline JobsT<CtlOp> from_ctl_jobs(const CtlJobs &cj, int wg = WG_DEFAULT) {
    if (cj.kind != K_F32H) throw std::invalid_argument("ctl64: certified F32 (K_F32H) jobs only");
    if (cj.nj < 1 || cj.nj > MAX_MODS) throw std::invalid_argument("ctl64: 1 to 3 jobs");
    if (cj.nt < 1 || cj.nt > MAX_TOK) throw std::invalid_argument("ctl64: 1 to 8 tokens");
    if (cj.nsg != cj.nj * ROWS) throw std::invalid_argument("ctl64: job rows do not add up to nj x 2304");
    JobsT<CtlOp> jb;
    for (int j = 0; j < cj.nj; ++j) {
        const CJob &g = cj.j[j];
        if (g.rows != ROWS || g.cols != COLS || g.rb != (size_t)2 * COLS || g.sg0 != j * ROWS)
            throw std::invalid_argument("ctl64: job " + std::to_string(j) + " is not a 2304 x 64 K_F32H pair (rb 128)");
        jb.m[j] = ModT<CtlOp>{g.A, g.B, g.x, g.ldx, g.op};
    }
    jb.nm = cj.nj;
    jb.nt = cj.nt;
    jb.wg = wg;
    return jb;
}
// an engine call site's drop-in: CTL64_INCUMBENT is ctl_rows itself; the others need the packed copies for PACK16
inline sycl::event ctl_rows64(sycl::queue &q, const CtlJobs &cj, int arm, int wg = WG_DEFAULT) {
    if (arm == CTL64_INCUMBENT) return ctl_rows(q, cj);
    return launch(q, from_ctl_jobs(cj, wg), arm);
}
#endif // INK_CTL64_HOST_ONLY

} // namespace ink::ctl64
