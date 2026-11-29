// bench_swa_ring: Tier-1 check and timing of the tight windowed-application ring (src/swa_ring_wide.hpp) on one card.
//   bench_swa_ring [card (0)] [check | time | all (default)]
//   Build both arithmetic variants (scripts/build.sh bench_swa_ring <out>; INK_CFLAGS=-DINK_NO_FMA scripts/build.sh
//   bench_swa_ring <out_nofma>): the check must PASS in both (the notes' fail-closed recipe).
// check: 32 slots of one windowed application (Inkling-2-Mini shapes: 24 heads, 8 KV heads of 128, window 1,024, 16
//   relative channels, extent 1,024).
//   - the movers with every FP16 bit pattern: stage_gather_swa / stage_commit_swa as the engine calls them, on rings of
//     pattern words (every 16-bit value: NaN payloads, signalling NaNs, infinities, -0, subnormals), spans of 1 to 1,038
//     positions, also ending at INT_MAX; every destination word checked (span slots: their source word; the others:
//     their own prior pattern), the source unchanged, red zones intact.
//   - every slot runs its own prompt chunks of 1-512 tokens through the engine's windowed paths by size: attn_prep +
//     attn_win_fused <3,3,2> (1-2 tokens) / <3,3,1> (3-8); attn_prep + attn_scores_g + attn_softmax_sum +
//     attn_pv_bo_part + attn_pv_bo_sum (9-15); from 16 attn_prep_sg + attn_win_tile <4,3> / <8,3>, or attn_scores_tile
//     <8,3,8> + attn_softmax_norm + attn_pv_tile <4,3,2> (64 and more) / attn_pv_tile_part <4,3,4> + attn_pv_bo_sum
//     (16-63). Each of these seven kernel paths must run. Every chunk runs twice: on the slot's incumbent 2,048-position
//     ring (km 2,047), and through the shared staging ring (stage_gather_swa, the same kernels on the staging ring,
//     stage_commit_swa) into its 1,152-position tight ring. Then decode steps of rows of different slots in a shuffled
//     order (attn_prep + attn_win_fused <3,3,2> and <3,3,1> on the incumbent rings against attn_prep_ring9 +
//     attn_win_fused_ring9 <3,3,2> and <3,3,1> on the tight rings): 12 steps of B = 32, prompt chunks after decode, 10
//     of B = 16, 10 of B = 1, 10 one-sequence one-token steps, and 1,200 steps of B = 8 that roll whole windows (the
//     widths and step counts are asserted). Decode crosses 128, 1024, 1152, 2048, 2304, 8192 and 9216 (asserted).
//   - compared bit for bit after every step: outputs (and <3,3,1> = <3,3,2>, attn_win_fused_ad<MaskAddr> =
//     attn_win_fused), Q, Rc, the bias table (live entries, the segments attn_prep writes: equal and finite; dead
//     entries: still each path's own poison), the convolution states, and the tight ring's live window [E - 1152, E)
//     against the incumbent ring. No compared word may be non-finite.
//   - poisons: each path's fresh destinations (outputs, Rc, table, the states the step writes) get their own FP32 NaN
//     before the step, so a word a path leaves unwritten differs from the other path's and is non-finite; the shared
//     scratch (P, maxima, 1 / sums, P.V parts) is poisoned before each path's step and the staging ring before every
//     gather; rings start as distinct FP16 NaNs inside red zones that must stay intact. PASS = 0 differing words.
// time (unprofiled: INK_PROF unset or 0, and a queue without profiling). Every sample restores its inputs outside the
//   measured interval (wait_and_throw, run, wait_and_throw); the fixture is verified after the warm-up and after every
//   round (outputs, Q and history identical between the two paths, else exit 1). Rounds run A B B A; the adjacent pairs
//   are kept ("01": A then B, "10": B then A), every gate applies to the median of each order's paired differences or
//   ratios (both orders must pass), and each order's spread is printed.
//   (a) a 512-token chunk at 4,096 (gather 1,024) and at 4,110 (gather 1,038, the worst alignment) over 40 windowed
//       applications, each with its own logical history (the same words in both layouts), Q and output: incumbent
//       prep + attn_win_tile<4> on 40 2,048 rings against gather + the same on the staging ring + commit. Gate: staged -
//       incumbent <= 3.0 ms per chunk. Reported: gather + commit alone (the staging ring's chunk slots hold the chunk's
//       words, so every commit has a valid source; the result is verified), us per application and GB/s.
//   (b) decode at B = 16 and 32 rows, full windows, the same logical history in both layouts.
//       kernel-only (row tables already on the card): attn_win_fused <3,3,2> / <3,3,1> on 2,048 rings against
//       attn_win_fused_ring9; attn_prep (each launch on its own Q: attn_prep clips Q in place) against attn_prep_ring9.
//       Gate: ring9 / incumbent <= 1.03 for <3,3,2> and prep (<3,3,1> reported).
//       step (with the tables): the windowed part of one decode step for 40 applications as step_rows runs it - the row
//       tables built on the host and uploaded in one copy (ring9: + ring9_prep_rows and the slot table in the same
//       copy), then prep + attention per application. Gate: ring9 / incumbent <= 1.03. Reported: ring9_prep_rows' host
//       time.
//   BENCH_ROUNDS (default 5, 1..50) and BENCH_ITERS (default 10, 1..40: repetitions per sample; 20 x as many launches
//   per kernel-only sample) are parsed before anything is sized; a verdict needs BENCH_ROUNDS >= 4, BENCH_ITERS >= 10.
// Exit: 0 PASS (mode all: TIER1 PASS), 1 exactness FAIL (also a timed fixture that differs, any exception), 2 usage
//   (bad arguments or BENCH_* values, profiling in a timed mode), 3 timing KILL, 5 NO VERDICT (a diagnostic run, or a
//   timing sample or ratio that is not finite and positive).
#include <cmath>
#include "../../src/device.hpp"
#include "../../src/attn_tiles.hpp"
#include "../../src/swa_ring_wide.hpp"
#include <algorithm>
#include <cerrno>
#include <climits>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <vector>

using namespace ink;
using H = sycl::half;
using U16 = std::uint16_t;
using U32 = std::uint32_t;

namespace {
constexpr int NH = 24, NKVH = 8, HD = 128, KD = NKVH * HD, NR = 16, EXT = 1024, WIN = swa9::WIN, TMAX = 512;
constexpr int LDP = 1024, NSGMAX = LDP / 16 + 2, PROW = 512, NS = 32, MAXB = 32, NAPPS = 40;
constexpr size_t RZ = 4096;                                                       // red zone halves on each side of a ring
constexpr U16 GUARD = 0x7E55, P_REF = 0x7E01, P_TIGHT = 0x7E02, P_STAGE = 0x7E03; // FP16 NaNs: red zones, rings
// FP32 NaNs of fresh destinations, one per path: outputs (incumbent, candidate, the three extra outputs), bias tables,
// the convolution states a step writes, the shared scratch
constexpr U32 PO_REF = 0x7FC0A001u, PO_CND = 0x7FC0A002u, PO_X1 = 0x7FC0A003u, PO_X2 = 0x7FC0A004u, PO_X3 = 0x7FC0A005u;
constexpr U32 PT_REF = 0x7FC0B001u, PT_CND = 0x7FC0B002u, PS_REF = 0x7FC0C001u, PS_CND = 0x7FC0C002u, P_SCR = 0x7FC0D00Du;
constexpr U32 H_COMMON = 0xC0FFEEu; // the copy-only fixture's chunk words (the same for every application)
const size_t P_FLOATS = (size_t)128 * 4 * 3 * ((WIN + 4 + 14 + 15) / 16 * 16) * NKVH; // attn_win_tile MT 4 x 128 blocks

struct UsageError : std::runtime_error { using std::runtime_error::runtime_error; };
struct FixtureError : std::runtime_error { using std::runtime_error::runtime_error; }; // a timed fixture differs

using Atom = sycl::atomic_ref<unsigned, sycl::memory_order::relaxed, sycl::memory_scope::device, sycl::access::address_space::global_space>;

inline U32 hash32(U32 x) {
    x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
    return x;
}
// a word's object representation, read or written with memcpy (no value of the buffer's element type is formed)
template <class U> inline U rd(const void *base, size_t i) {
    U u;
    std::memcpy(&u, static_cast<const unsigned char *>(base) + i * sizeof(U), sizeof(U));
    return u;
}
template <class U> inline void wr(void *base, size_t i, U u) { std::memcpy(static_cast<unsigned char *>(base) + i * sizeof(U), &u, sizeof(U)); }

// copies and fills whose errors throw here (wait_and_throw)
template <class T> void put_sync(sycl::queue &q, T *dst, const T *src, size_t n) { q.memcpy(dst, src, n * sizeof(T)); q.wait_and_throw(); }
template <class T> void get_sync(sycl::queue &q, T *dst, const T *src, size_t n) { q.memcpy(dst, src, n * sizeof(T)); q.wait_and_throw(); }
void poison32(sycl::queue &q, float *p, size_t n, U32 pat) { if (n) q.fill(static_cast<void *>(p), pat, n); }
void poison16(sycl::queue &q, H *p, size_t n, U16 pat) { if (n) q.fill(static_cast<void *>(p), pat, n); }
template <class T> T *alloc_zero(Device &d, size_t n) {
    T *p = d.alloc<T>(n);
    d.q.memset(p, 0, n * sizeof(T));
    d.q.wait_and_throw();
    return p;
}

// about N(0, sc^2) from four uniforms of a hash (inputs only: the reference and the candidate read the same words)
sycl::event fill_rand(sycl::queue &q, float *p, size_t n, U32 seed, float sc, float mean = 0.0f) {
    return q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) {
        U32 h = hash32((U32)i[0] * 0x9E3779B9u ^ hash32(seed));
        float s = 0.0f;
        for (int k = 0; k < 4; ++k) { h = hash32(h + 0x632BE5ABu * (U32)(k + 1)); s += (float)(h >> 8) * (1.0f / 16777216.0f); }
        p[i[0]] = mean + (s - 2.0f) * 1.7320508f * sc;
    });
}
// the logical history of a timing fixture: the word of (history id, position j, channel c, K / V), finite (multiples
// of 1/400 in [-2.5, 2.5]). Both layouts get their words from here, so they hold the same history word for word
inline H hist_word(U32 id, U32 j, U32 c, U32 v) {
    const U32 h = hash32(hash32(id * 0x9E3779B9u + 0x7F4A7C15u) ^ hash32(j * 0x85EBCA6Bu ^ (c * 2u + v) * 0xC2B2AE35u));
    return H((float)((int)(h % 2001u) - 1000) / 400.0f);
}
// positions [lo, hi) of history id into a ring (K [slot][KD], V [c][vld]) at slots ad(j)
template <class AD> sycl::event fill_hist(sycl::queue &q, H *K, H *V, int vld, AD ad, int lo, int hi, U32 id) {
    if (hi <= lo) return sycl::event();
    return q.parallel_for(sycl::range<2>((size_t)(hi - lo), (size_t)KD), [=](sycl::id<2> it) {
        const int j = lo + (int)it[0], c = (int)it[1], s = ad(j);
        K[(size_t)s * KD + c] = hist_word(id, (U32)j, (U32)c, 0u);
        V[(size_t)c * vld + s] = hist_word(id, (U32)j, (U32)c, 1u);
    });
}
// words of positions [lo, hi) of a ring that are not history id's -> cnt[0]
template <class AD> sycl::event hist_check(sycl::queue &q, const H *K, const H *V, int vld, AD ad, int lo, int hi, U32 id, unsigned *cnt) {
    if (hi <= lo) return sycl::event();
    return q.parallel_for(sycl::range<2>((size_t)(hi - lo), (size_t)KD), [=](sycl::id<2> it) {
        const int j = lo + (int)it[0], c = (int)it[1], s = ad(j);
        if (rd<U16>(K, (size_t)s * KD + c) != sycl::bit_cast<U16>(hist_word(id, (U32)j, (U32)c, 0u))) Atom(cnt[0]).fetch_add(1u);
        if (rd<U16>(V, (size_t)c * vld + s) != sycl::bit_cast<U16>(hist_word(id, (U32)j, (U32)c, 1u))) Atom(cnt[0]).fetch_add(1u);
    });
}
// the bit-pattern words: over 65,536 consecutive linear indexes x * KD + c every 16-bit value once (odd multiplier)
inline U16 pat16(U32 id, U32 x, U32 c, U32 v) { return (U16)(((x * (U32)KD + c) * 40503u) ^ (id * 0x9E37u) ^ (v ? 0x5555u : 0u)); }
// every slot of a ring of vld positions := pattern id of the slot
sycl::event pat_fill_slots(sycl::queue &q, H *K, H *V, int vld, U32 id) {
    return q.parallel_for(sycl::range<2>((size_t)vld, (size_t)KD), [=](sycl::id<2> it) {
        const U32 s = (U32)it[0], c = (U32)it[1];
        wr<U16>(K, (size_t)s * KD + c, pat16(id, s, c, 0u));
        wr<U16>(V, (size_t)c * vld + s, pat16(id, s, c, 1u));
    });
}
// the positions of a span at their slots ad(j) := pattern id of the position
template <class AD> sycl::event pat_fill_span(sycl::queue &q, H *K, H *V, int vld, AD ad, swa9::Span sp, U32 id) {
    if (sp.n() <= 0) return sycl::event();
    return q.parallel_for(sycl::range<2>((size_t)sp.n(), (size_t)KD), [=](sycl::id<2> it) {
        const int j = sp.lo + (int)it[0], s = ad(j);
        const U32 c = (U32)it[1];
        wr<U16>(K, (size_t)s * KD + c, pat16(id, (U32)j, c, 0u));
        wr<U16>(V, (size_t)c * vld + s, pat16(id, (U32)j, c, 1u));
    });
}
// every word of a ring (tight: 1,152 slots, else the 2,048 staging slots) against: the slots of the span's positions
// hold pattern sid of their position, every other slot pattern pid of the slot. Differing words -> cnt[0]
sycl::event pat_check(sycl::queue &q, const H *K, const H *V, bool tight, swa9::Span sp, U32 sid, U32 pid, unsigned *cnt) {
    const int vld = tight ? swa9::RING : swa9::STAGE;
    const U32 r0 = (U32)(tight ? swa9::ring_slot_mod9(sp.lo) : sp.lo), n = (U32)sp.n();
    return q.parallel_for(sycl::range<2>((size_t)vld, (size_t)KD), [=](sycl::id<2> it) {
        const U32 s = (U32)it[0], c = (U32)it[1];
        const U32 k = tight ? (s + (U32)swa9::RING - r0) % (U32)swa9::RING : (s - r0) & (U32)(swa9::STAGE - 1); // slot - first slot
        const bool in = k < n;
        const U32 j = (U32)sp.lo + k;
        if (rd<U16>(K, (size_t)s * KD + c) != (in ? pat16(sid, j, c, 0u) : pat16(pid, s, c, 0u))) Atom(cnt[0]).fetch_add(1u);
        if (rd<U16>(V, (size_t)c * vld + s) != (in ? pat16(sid, j, c, 1u) : pat16(pid, s, c, 1u))) Atom(cnt[0]).fetch_add(1u);
    });
}
// words of a and b that differ -> cnt[0], words of a with an all-ones exponent (inf / NaN) -> cnt[1]
template <class U> sycl::event diff_bits(sycl::queue &q, const void *a, const void *b, size_t n, U em, unsigned *cnt) {
    if (!n) return sycl::event();
    return q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) {
        const U u = rd<U>(a, i[0]), v = rd<U>(b, i[0]);
        if (u != v) Atom(cnt[0]).fetch_add(1u);
        if ((U)(u & em) == em) Atom(cnt[1]).fetch_add(1u);
    });
}
// bias tables [rows][EXT] of two paths: entries [0, live) of the first rows_live rows (the segments attn_prep writes, so
// every entry a live distance reads) must be equal (-> cnt[0]) and finite (-> cnt[1]); every other entry must still be
// its own path's poison (dead: written by neither; -> cnt[0])
sycl::event tab_diff(sycl::queue &q, const float *a, const float *b, size_t rows, size_t rows_live, int live, U32 pa, U32 pb, unsigned *cnt) {
    return q.parallel_for(sycl::range<2>(rows, (size_t)EXT), [=](sycl::id<2> it) {
        const size_t i = it[0] * EXT + it[1];
        const U32 u = rd<U32>(a, i), v = rd<U32>(b, i);
        if (it[0] < rows_live && (int)it[1] < live) {
            if (u != v) Atom(cnt[0]).fetch_add(1u);
            if ((u & 0x7f800000u) == 0x7f800000u) Atom(cnt[1]).fetch_add(1u);
        } else if (u != pa || v != pb) Atom(cnt[0]).fetch_add(1u);
    });
}
// the window [lo, hi) of a slot: the tight ring against the incumbent ring, K and V words
sycl::event ring_diff(sycl::queue &q, const H *Kt, const H *Vt, const H *Kr, const H *Vr, int lo, int hi, unsigned *cnt) {
    if (hi <= lo) return sycl::event();
    return q.parallel_for(sycl::range<2>((size_t)(hi - lo), (size_t)KD), [=](sycl::id<2> id) {
        const int j = lo + (int)id[0], c = (int)id[1], st = swa9::ring_slot_mod9(j), sr = j & (swa9::STAGE - 1);
        const U16 a = rd<U16>(Kt, (size_t)st * KD + c), b = rd<U16>(Kr, (size_t)sr * KD + c);
        const U16 e = rd<U16>(Vt, (size_t)c * swa9::RING + st), f = rd<U16>(Vr, (size_t)c * swa9::STAGE + sr);
        if (a != b) Atom(cnt[0]).fetch_add(1u);
        if (e != f) Atom(cnt[0]).fetch_add(1u);
        if ((a & 0x7c00) == 0x7c00 || (e & 0x7c00) == 0x7c00) Atom(cnt[1]).fetch_add(1u);
    });
}

// a ring inside red zones (separate allocations; the base + RZ halves keeps 32-byte alignment)
struct Guarded { H *base = nullptr, *p = nullptr; size_t n = 0; };
Guarded galloc(Device &d, size_t n, U16 poison) {
    Guarded g;
    g.n = n;
    g.base = d.alloc<H>(n + 2 * RZ);
    g.p = g.base + RZ;
    poison16(d.q, g.base, n + 2 * RZ, GUARD);
    poison16(d.q, g.p, n, poison);
    return g;
}
sycl::event guard_check(sycl::queue &q, const Guarded &g, unsigned *cnt) {
    const H *lo = g.base, *hi = g.p + g.n;
    return q.parallel_for(sycl::range<1>(2 * RZ), [=](sycl::id<1> i) {
        const size_t k = i[0];
        if ((k < RZ ? rd<U16>(lo, k) : rd<U16>(hi, k - RZ)) != GUARD) Atom(cnt[0]).fetch_add(1u);
    });
}

struct Weights { float *q_clip, *k_conv, *v_conv, *rel_clip, *rel_bias; float qk_clip, rel_thr, eps, kv_scale, scale; };
struct StepIn { float *Q0, *Kr, *Vr, *R, *sinks, *gate; };
struct Work { float *P, *wmax, *pinv, *pvpart; size_t nP, nw, ni, np; };
struct Out { float *Q, *Rc, *tab, *out; }; // one path's results of a step
struct RingP { H *K, *V; int vld, km; };   // a ring as the production kernels address it

Weights make_weights(Device &d) {
    Weights w{};
    w.q_clip = d.alloc<float>((size_t)NH * HD); w.k_conv = d.alloc<float>((size_t)KD * 4); w.v_conv = d.alloc<float>((size_t)KD * 4);
    w.rel_clip = d.alloc<float>((size_t)NH * NR); w.rel_bias = d.alloc<float>((size_t)EXT * NR);
    fill_rand(d.q, w.q_clip, (size_t)NH * HD, 101, 0.2f, 1.0f);
    fill_rand(d.q, w.k_conv, (size_t)KD * 4, 102, 0.4f);
    fill_rand(d.q, w.v_conv, (size_t)KD * 4, 103, 0.4f);
    fill_rand(d.q, w.rel_clip, (size_t)NH * NR, 104, 0.2f, 1.0f);
    fill_rand(d.q, w.rel_bias, (size_t)EXT * NR, 105, 0.5f);
    w.qk_clip = 10.0f; w.rel_thr = 2.0f; w.eps = 1e-6f; w.kv_scale = fz::conv_scale(false); w.scale = 1.0f / std::sqrt((float)HD);
    d.q.wait_and_throw();
    return w;
}
StepIn make_in(Device &d) {
    StepIn s{};
    s.Q0 = d.alloc<float>((size_t)TMAX * NH * HD); s.Kr = d.alloc<float>((size_t)TMAX * KD); s.Vr = d.alloc<float>((size_t)TMAX * KD);
    s.R = d.alloc<float>((size_t)TMAX * NH * NR); s.sinks = d.alloc<float>((size_t)TMAX * NH); s.gate = d.alloc<float>((size_t)TMAX * NH * HD);
    return s;
}
void fill_in(Device &d, const StepIn &s, int n, U32 seed) {
    fill_rand(d.q, s.Q0, (size_t)n * NH * HD, seed * 8 + 1, 1.0f);
    fill_rand(d.q, s.Kr, (size_t)n * KD, seed * 8 + 2, 1.0f);
    fill_rand(d.q, s.Vr, (size_t)n * KD, seed * 8 + 3, 1.0f);
    fill_rand(d.q, s.R, (size_t)n * NH * NR, seed * 8 + 4, 1.0f);
    fill_rand(d.q, s.sinks, (size_t)n * NH, seed * 8 + 5, 1.5f);
    fill_rand(d.q, s.gate, (size_t)n * NH * HD, seed * 8 + 6, 1.0f);
}
Work make_work(Device &d) {
    Work w{};
    w.nP = std::max(P_FLOATS, (size_t)PROW * NH * LDP); w.nw = (size_t)16 * NH * NSGMAX; w.ni = (size_t)TMAX * NH;
    w.np = (size_t)16 * NH * 12 * HD;
    w.P = d.alloc<float>(w.nP); w.wmax = d.alloc<float>(w.nw); w.pinv = d.alloc<float>(w.ni); w.pvpart = d.alloc<float>(w.np);
    return w;
}
// the shared scratch invalidated: a path can not read another path's values
void poison_work(sycl::queue &q, const Work &w) {
    poison32(q, w.P, w.nP, P_SCR); poison32(q, w.wmax, w.nw, P_SCR); poison32(q, w.pinv, w.ni, P_SCR); poison32(q, w.pvpart, w.np, P_SCR);
}
constexpr size_t TAB_ROWS = (size_t)MAXB * NH; // rows of a bias table buffer
Out make_out(Device &d, U32 tab_poison) {
    Out o{};
    o.Q = d.alloc<float>((size_t)TMAX * NH * HD); o.Rc = d.alloc<float>((size_t)TMAX * NH * NR);
    o.tab = d.alloc<float>(TAB_ROWS * EXT); o.out = d.alloc<float>((size_t)TMAX * NH * HD);
    poison32(d.q, o.tab, TAB_ROWS * EXT, tab_poison);
    return o;
}
// a path's destinations before a step of n rows: its own NaN poison in the output, Rc and every table entry
void fresh(sycl::queue &q, const Out &o, U32 po, U32 pt, int n) {
    poison32(q, o.out, (size_t)n * NH * HD, po);
    poison32(q, o.Rc, (size_t)n * NH * NR, po);
    poison32(q, o.tab, TAB_ROWS * EXT, pt);
}
fz::PrepArgs prep_args(const Weights &w, const StepIn &in, const Out &o, int pos0, int ntok) {
    fz::PrepArgs a{};
    a.ntok = ntok; a.pos0 = pos0; a.nh = NH; a.nkvh = NKVH; a.hd = HD; a.nr = NR; a.ext = EXT;
    a.full = false; a.tau = nullptr;
    a.Q = o.Q; a.q_clip = w.q_clip; a.qk_clip = w.qk_clip;
    a.Kr = in.Kr; a.Vr = in.Vr; a.dynK = a.dynV = nullptr; a.k_conv = w.k_conv; a.v_conv = w.v_conv;
    a.eps = w.eps; a.kv_scale = w.kv_scale;
    a.R = in.R; a.Rc = o.Rc; a.rel_clip = w.rel_clip; a.rel_clip_thr = w.rel_thr; a.rel_bias = w.rel_bias;
    return a;
}
// the bias-table entries attn_prep writes per row for a step whose furthest row is at pmax
int tab_live_width(int pmax) { return bias_segs(EXT, bias_live_dist(EXT, pmax), fz::PREP_WG) * fz::PREP_WG; }

// the engine's windowed prompt-step path by size (engine.hpp forward: prep, then winf / fast / wtile / the tiles)
enum Path { WINF, FAST, WTILE4, WTILE8, STILE };
enum Kp { K_WF2, K_WF1, K_FAST, K_WT4, K_WT8, K_SPV, K_SPART, NKP }; // the kernel paths a prompt step runs
const char *kp_name[NKP] = {"win_fused<3,3,2>", "win_fused<3,3,1>", "scores_g+pv_bo", "win_tile<4>", "win_tile<8>",
                            "scores_tile+pv_tile", "scores_tile+pv_tile_part"};
Path path_of(int ntok, int variant) {
    if (ntok <= 8) return WINF;
    if (ntok < 16) return FAST;
    return variant % 3 == 0 ? WTILE4 : variant % 3 == 1 ? STILE : WTILE8;
}
// one prompt step of one path; returns the kernel paths it ran (bits 1 << Kp)
unsigned prompt_step(sycl::queue &q, const Weights &w, const StepIn &in, const Work &wk, const Out &o, RingP r, float *st_in, float *st_out,
                     int pos0, int ntok, Path path) {
    unsigned ran = 0;
    fz::PrepArgs a = prep_args(w, in, o, pos0, ntok);
    a.st_in = st_in; a.st_out = st_out; a.Kc = r.K; a.Vc = r.V; a.vld = r.vld; a.km = r.km;
    const bool tiles = ntok >= 16; // (att_tile 16: the tiles compute the bias themselves)
    a.tab = tiles ? nullptr : o.tab;
    if (a.tab) a.tab_live = bias_live_dist(EXT, pos0 + ntok - 1);
    if (!a.tab && a.nr == SG && fz::prep_sg_sgw() > 0) fz::attn_prep_sg(q, a, fz::prep_sg_sgw());
    else fz::attn_prep(q, a);
    const float sc = w.scale;
    switch (path) {
    case WINF:
        if (ntok <= 2) {
            fz::attn_win_fused<3, 3, 2>(q, o.Q, r.K, o.tab, r.V, r.vld, in.sinks, in.gate, pos0, ntok, NH, NKVH, HD, EXT, WIN, sc, r.km, o.out);
            ran |= 1u << K_WF2;
        } else {
            fz::attn_win_fused<3, 3, 1>(q, o.Q, r.K, o.tab, r.V, r.vld, in.sinks, in.gate, pos0, ntok, NH, NKVH, HD, EXT, WIN, sc, r.km, o.out);
            ran |= 1u << K_WF1;
        }
        break;
    case FAST: {
        fz::attn_scores_g<3>(q, o.Q, r.K, o.tab, pos0, ntok, NH, NKVH, HD, EXT, WIN, sc, wk.P, LDP, wk.wmax, NSGMAX, r.km);
        fz::attn_softmax_sum(q, in.sinks, wk.wmax, NSGMAX, pos0, ntok, NH, WIN, wk.P, LDP, wk.pinv);
        const int lo0 = std::max(0, pos0 - WIN + 1), nblk = (pos0 + ntok - 1) / fz::PVB - lo0 / fz::PVB + 1;
        fz::attn_pv_bo_part<3>(q, wk.P, LDP, r.V, r.vld, pos0, ntok, NH, NKVH, HD, WIN, wk.pvpart, nblk, wk.pinv, r.km);
        fz::attn_pv_bo_sum(q, wk.pvpart, nblk, pos0, ntok, NH, HD, WIN, in.gate, o.out);
        ran |= 1u << K_FAST;
        break;
    }
    case WTILE4:
    case WTILE8: {
        auto go = [&]<int MT>() {
            const int span = (WIN + MT + 14 + 15) / 16 * 16, nqb = (ntok + MT - 1) / MT;
            const size_t slice = (size_t)MT * 3 * span * NKVH;
            const int per = (int)std::max<size_t>(1, P_FLOATS / slice);
            for (int qb0 = 0; qb0 < nqb; qb0 += per)
                fz::attn_win_tile<MT, 3>(q, o.Q, r.K, o.Rc, w.rel_bias, NR, in.sinks, r.V, r.vld, pos0, ntok, NH, NKVH, HD, EXT, WIN, sc,
                                         in.gate, o.out, r.km, span, wk.P, qb0, std::min(per, nqb - qb0));
        };
        if (path == WTILE4) { go.template operator()<4>(); ran |= 1u << K_WT4; }
        else { go.template operator()<8>(); ran |= 1u << K_WT8; }
        break;
    }
    case STILE:
        for (int q0 = 0; q0 < ntok; q0 += PROW) {
            const int nc = std::min(PROW, ntok - q0), qp = pos0 + q0;
            const float *Qc = o.Q + (size_t)q0 * NH * HD, *gc = in.gate + (size_t)q0 * NH * HD;
            float *ac = o.out + (size_t)q0 * NH * HD;
            fz::attn_scores_tile<8, 3, 8>(q, Qc, r.K, o.Rc + (size_t)q0 * NH * NR, w.rel_bias, NR, qp, nc, NH, NKVH, HD, EXT, WIN, sc, wk.P,
                                          LDP, r.km, nullptr, NSGMAX);
            fz::attn_softmax_norm(q, in.sinks + (size_t)q0 * NH, qp, nc, NH, WIN, wk.P, LDP);
            if (nc >= 64) {
                fz::attn_pv_tile<4, 3, 2>(q, wk.P, LDP, r.V, r.vld, qp, nc, NH, NKVH, HD, WIN, gc, ac, r.km, nullptr);
                ran |= 1u << K_SPV;
                continue;
            }
            for (int c0 = 0; c0 < nc; c0 += 16) {
                const int nt = std::min(16, nc - c0), p0 = qp + c0;
                const int lo0 = std::max(0, p0 - WIN + 1), nblk = (p0 + nt - 1) / fz::PVB - lo0 / fz::PVB + 1;
                fz::attn_pv_tile_part<4, 3, 4>(q, wk.P + (size_t)c0 * NH * LDP, LDP, r.V, r.vld, p0, nt, NH, NKVH, HD, WIN, wk.pvpart, nblk,
                                               r.km, nullptr);
                fz::attn_pv_bo_sum(q, wk.pvpart, nblk, p0, nt, NH, HD, WIN, gc + (size_t)c0 * NH * HD, ac + (size_t)c0 * NH * HD);
            }
            ran |= 1u << K_SPART;
        }
        break;
    }
    return ran;
}

struct Slot {
    Guarded rK, rV, tK, tV; // incumbent ring (2,048) and tight ring (1,152)
    float *st_r[2], *st_c[2];
    int par = 0, E = 0;
};
constexpr size_t ST_FLOATS = (size_t)2 * KD * 3; // K and V convolution states of one application

// ---- comparisons --------------------------------------------------------------------------------------------------
enum Cat { C_OUT, C_Q, C_RC, C_TAB, C_STATE, C_LIVE, C_CS, C_COPY, C_GUARD, C_BITS, C_HIST, NCAT };
const char *cat_name[NCAT] = {"output", "Q", "Rc", "table", "conv state", "live ring", "CS1 vs CS2", "copy vs fused.hpp", "red zones",
                              "bit patterns", "history"};

struct Check {
    Device &d;
    unsigned *cnt; // [NCAT][2]: differing words, non-finite words
    long diff[NCAT] = {}, nonf[NCAT] = {};
    long words = 0, steps = 0, prompt = 0, rows = 0;
    std::string first;
    explicit Check(Device &dd) : d(dd) { cnt = alloc_zero<unsigned>(dd, 2 * NCAT); }
    unsigned *at(Cat c) const { return cnt + 2 * c; }
    void f32(Cat c, const float *a, const float *b, size_t n) { diff_bits<U32>(d.q, a, b, n, 0x7f800000u, at(c)); words += (long)n; }
    // a = the candidate's table (its dead entries pa), b = the incumbent's (pb)
    void tab(const float *a, const float *b, size_t rows_live, int live, U32 pa, U32 pb) {
        tab_diff(d.q, a, b, TAB_ROWS, rows_live, live, pa, pb, at(C_TAB));
        words += (long)(TAB_ROWS * EXT);
    }
    void live(const Slot &s) {
        const int lo = std::max(0, s.E - swa9::RING);
        ring_diff(d.q, s.tK.p, s.tV.p, s.rK.p, s.rV.p, lo, s.E, at(C_LIVE));
        words += 2L * (s.E - lo) * KD;
    }
    // every count since the last flush: true if all are zero (no differing and no non-finite word)
    bool flush(const std::string &what) {
        d.q.wait_and_throw();
        unsigned h[2 * NCAT];
        get_sync(d.q, h, cnt, 2 * NCAT);
        d.q.memset(cnt, 0, sizeof(unsigned) * 2 * NCAT);
        d.q.wait_and_throw();
        ++steps;
        bool bad = false;
        for (int c = 0; c < NCAT; ++c) {
            diff[c] += h[2 * c];
            nonf[c] += h[2 * c + 1];
            if (h[2 * c] || h[2 * c + 1]) bad = true;
        }
        if (bad && first.empty()) {
            first = what + ":";
            for (int c = 0; c < NCAT; ++c)
                if (h[2 * c] || h[2 * c + 1])
                    first += " " + std::string(cat_name[c]) + " " + std::to_string(h[2 * c]) + " differ / " + std::to_string(h[2 * c + 1]) + " non-finite;";
            std::printf("  FIRST MISMATCH %s\n", first.c_str());
        }
        return !bad;
    }
};

struct Bench {
    Device &d;
    Weights w;
    StepIn in;
    Work wk;
    Out orf, ocd, ox1, ox2, ox3; // incumbent, candidate, extra outputs (CS 1 incumbent, CS 1 candidate, MaskAddr copy)
    Guarded sK, sV;              // the shared staging ring
    Guarded bK, bV;              // a tight ring for the bit-pattern movers
    std::vector<Slot> slots;
    fz::SeqRow *mr_dev;          // [3][MAXB]: incumbent rows, candidate rows (positions), candidate prep rows (slots)
    Check ck;
    U32 seed = 1;
    long kp_n[NKP] = {}, dec1 = 0, rollout = 0;
    std::map<int, long> width; // decode steps with rows by B
    std::vector<int> bnd = {128, 1024, 1152, 2048, 2304, 8192, 9216};
    std::vector<int> crossed = std::vector<int>(7, 0); // decode rows at position b (reading [b - 1023, b])
    Bench(Device &dd, int nslot)
        : d(dd), w(make_weights(dd)), in(make_in(dd)), wk(make_work(dd)), orf(make_out(dd, PT_REF)), ocd(make_out(dd, PT_CND)),
          ox1(make_out(dd, PT_REF)), ox2(make_out(dd, PT_CND)), ox3(make_out(dd, PT_REF)), ck(dd) {
        sK = galloc(d, (size_t)swa9::STAGE * KD, P_STAGE);
        sV = galloc(d, (size_t)KD * swa9::STAGE, P_STAGE);
        bK = galloc(d, (size_t)swa9::RING * KD, P_TIGHT);
        bV = galloc(d, (size_t)KD * swa9::RING, P_TIGHT);
        slots.resize(nslot);
        for (int i = 0; i < nslot; ++i) {
            Slot &s = slots[i];
            s.rK = galloc(d, (size_t)swa9::STAGE * KD, P_REF); s.rV = galloc(d, (size_t)KD * swa9::STAGE, P_REF);
            s.tK = galloc(d, (size_t)swa9::RING * KD, P_TIGHT); s.tV = galloc(d, (size_t)KD * swa9::RING, P_TIGHT);
            for (int k = 0; k < 2; ++k) { s.st_r[k] = alloc_zero<float>(d, ST_FLOATS); s.st_c[k] = alloc_zero<float>(d, ST_FLOATS); }
        }
        mr_dev = d.alloc<fz::SeqRow>((size_t)3 * MAXB);
        d.q.wait_and_throw();
    }
    RingP ref_ring(const Slot &s) const { return RingP{s.rK.p, s.rV.p, swa9::STAGE, swa9::STAGE - 1}; }
    RingP stage_ring() const { return RingP{sK.p, sV.p, swa9::STAGE, swa9::STAGE - 1}; }
    void note_decode(int p) { for (size_t k = 0; k < bnd.size(); ++k) if (p == bnd[k]) ++crossed[k]; }

    // stage_gather_swa then stage_commit_swa of a step [pos0, pos0 + ntok) with every FP16 bit pattern
    bool bits(int pos0, int ntok) {
        const swa9::StagePlan p = swa9::plan_swa_stage(pos0, ntok);
        if (p.err) throw std::runtime_error(std::string("bench: bit-pattern step: ") + p.err);
        sycl::queue &q = d.q;
        pat_fill_slots(q, bK.p, bV.p, swa9::RING, 11);
        pat_fill_span(q, bK.p, bV.p, swa9::RING, swa9::Ring9Addr{}, p.gather, 1);
        pat_fill_slots(q, sK.p, sV.p, swa9::STAGE, 12);
        fz::stage_gather_swa(q, bK.p, bV.p, sK.p, sV.p, KD, pos0, ntok);
        pat_check(q, sK.p, sV.p, false, p.gather, 1, 12, ck.at(C_BITS)); // the staging ring
        pat_check(q, bK.p, bV.p, true, p.gather, 1, 11, ck.at(C_BITS));  // the tight ring unchanged
        pat_fill_slots(q, sK.p, sV.p, swa9::STAGE, 13);
        pat_fill_span(q, sK.p, sV.p, swa9::STAGE, swa9::MaskAddr{swa9::STAGE - 1}, p.commit, 2);
        pat_fill_slots(q, bK.p, bV.p, swa9::RING, 14);
        fz::stage_commit_swa(q, sK.p, sV.p, bK.p, bV.p, KD, pos0, ntok);
        pat_check(q, bK.p, bV.p, true, p.commit, 2, 14, ck.at(C_BITS));    // the tight ring
        pat_check(q, sK.p, sV.p, false, p.commit, 2, 13, ck.at(C_BITS));   // the staging ring unchanged
        for (const Guarded *g : {&bK, &bV, &sK, &sV}) guard_check(q, *g, ck.at(C_GUARD));
        ck.words += 2L * 2 * KD * (swa9::RING + swa9::STAGE);
        return ck.flush("bit patterns, gather + commit of [" + std::to_string(pos0) + ", +" + std::to_string(ntok) + ")");
    }
    // one prompt chunk of slot i, both ways, compared
    bool prompt(int i, int n, int variant) {
        Slot &s = slots[i];
        const int pos0 = s.E;
        const Path path = path_of(n, variant);
        fill_in(d, in, n, ++seed);
        const size_t qn = (size_t)n * NH * HD;
        fresh(d.q, orf, PO_REF, PT_REF, n);
        fresh(d.q, ocd, PO_CND, PT_CND, n);
        poison32(d.q, s.st_r[s.par ^ 1], ST_FLOATS, PS_REF);
        poison32(d.q, s.st_c[s.par ^ 1], ST_FLOATS, PS_CND);
        d.q.memcpy(orf.Q, in.Q0, qn * 4);
        d.q.memcpy(ocd.Q, in.Q0, qn * 4);
        poison_work(d.q, wk);
        const unsigned kr = prompt_step(d.q, w, in, wk, orf, ref_ring(s), s.st_r[s.par], s.st_r[s.par ^ 1], pos0, n, path);
        poison16(d.q, sK.p, sK.n, P_STAGE); // (only the gather and the step's stores may be read)
        poison16(d.q, sV.p, sV.n, P_STAGE);
        fz::stage_gather_swa(d.q, s.tK.p, s.tV.p, sK.p, sV.p, KD, pos0, n);
        poison_work(d.q, wk);
        const unsigned kc = prompt_step(d.q, w, in, wk, ocd, stage_ring(), s.st_c[s.par], s.st_c[s.par ^ 1], pos0, n, path);
        fz::stage_commit_swa(d.q, sK.p, sV.p, s.tK.p, s.tV.p, KD, pos0, n);
        if (kr != kc) throw std::runtime_error("bench: the two paths ran different kernels");
        for (int k = 0; k < NKP; ++k) if (kc >> k & 1u) ++kp_n[k];
        s.par ^= 1;
        s.E += n;
        ck.f32(C_OUT, ocd.out, orf.out, qn);
        ck.f32(C_Q, ocd.Q, orf.Q, qn);
        ck.f32(C_RC, ocd.Rc, orf.Rc, (size_t)n * NH * NR);
        const bool tab = n < 16;
        ck.tab(ocd.tab, orf.tab, tab ? (size_t)n * NH : 0, tab ? tab_live_width(pos0 + n - 1) : 0, PT_CND, PT_REF);
        ck.f32(C_STATE, s.st_c[s.par], s.st_r[s.par], ST_FLOATS);
        ck.live(s);
        ++ck.prompt;
        std::string ks;
        for (int k = 0; k < NKP; ++k) if (kc >> k & 1u) ks += std::string(ks.empty() ? "" : "+") + kp_name[k];
        return ck.flush("slot " + std::to_string(i) + " prompt [" + std::to_string(pos0) + ", " + std::to_string(pos0 + n) + ") " + ks);
    }
    // one decode step of rows (distinct slots), both ways, compared
    bool decode(const std::vector<int> &rows) {
        const int B = (int)rows.size();
        if (B < 1 || B > MAXB) throw std::runtime_error("bench: decode rows");
        std::vector<fz::SeqRow> h((size_t)3 * MAXB);
        int pmax = 0;
        for (int t = 0; t < B; ++t) {
            Slot &s = slots[rows[t]];
            h[t] = fz::SeqRow{s.st_r[s.par], s.st_r[s.par ^ 1], s.rK.p, s.rV.p, nullptr, s.E, 0};
            h[MAXB + t] = fz::SeqRow{s.st_c[s.par], s.st_c[s.par ^ 1], s.tK.p, s.tV.p, nullptr, s.E, 0};
            pmax = std::max(pmax, s.E);
            note_decode(s.E);
        }
        if (!swa9::ring9_prep_rows(h.data() + MAXB, h.data() + 2 * MAXB, B)) throw std::runtime_error("bench: a row position past MAX_ATTN_POS");
        put_sync(d.q, mr_dev, h.data(), h.size());
        const fz::SeqRow *mr = mr_dev, *mc = mr_dev + MAXB, *mp = mr_dev + 2 * MAXB;
        fill_in(d, in, B, ++seed);
        const size_t qn = (size_t)B * NH * HD;
        fresh(d.q, orf, PO_REF, PT_REF, B);
        fresh(d.q, ocd, PO_CND, PT_CND, B);
        poison32(d.q, ox1.out, qn, PO_X1); poison32(d.q, ox2.out, qn, PO_X2); poison32(d.q, ox3.out, qn, PO_X3);
        for (int s : rows) { poison32(d.q, slots[s].st_r[slots[s].par ^ 1], ST_FLOATS, PS_REF); poison32(d.q, slots[s].st_c[slots[s].par ^ 1], ST_FLOATS, PS_CND); }
        d.q.memcpy(orf.Q, in.Q0, qn * 4);
        d.q.memcpy(ocd.Q, in.Q0, qn * 4);
        const float sc = w.scale;
        { // incumbent: step_rows' windowed calls (attn_prep with the rows and the table, attn_win_fused<3, 3, 2>)
            fz::PrepArgs a = prep_args(w, in, orf, 0, B);
            a.Kc = a.Vc = nullptr; a.vld = swa9::STAGE; a.km = swa9::STAGE - 1; a.tab = orf.tab; a.tab_live = bias_live_dist(EXT, pmax); a.mr = mr;
            fz::attn_prep(d.q, a);
            fz::attn_win_fused<3, 3, 2>(d.q, orf.Q, nullptr, orf.tab, nullptr, swa9::STAGE, in.sinks, in.gate, 0, B, NH, NKVH, HD, EXT, WIN, sc,
                                        swa9::STAGE - 1, orf.out, 0, mr, true);
            fz::attn_win_fused<3, 3, 1>(d.q, orf.Q, nullptr, orf.tab, nullptr, swa9::STAGE, in.sinks, in.gate, 0, B, NH, NKVH, HD, EXT, WIN, sc,
                                        swa9::STAGE - 1, ox1.out, 0, mr, true);
            fz::attn_win_fused_ad<3, 3, 2>(d.q, orf.Q, nullptr, orf.tab, nullptr, swa9::STAGE, in.sinks, in.gate, 0, B, NH, NKVH, HD, EXT, WIN,
                                           sc, swa9::MaskAddr{swa9::STAGE - 1}, ox3.out, 0, mr, true);
        }
        { // candidate: the tight rings in place
            fz::PrepArgs a = prep_args(w, in, ocd, 0, B);
            a.Kc = a.Vc = nullptr; a.vld = swa9::RING; a.tab = ocd.tab; a.tab_live = bias_live_dist(EXT, pmax); a.mr = mc;
            fz::attn_prep_ring9(d.q, a, mp);
            fz::attn_win_fused_ring9<3, 3, 2>(d.q, ocd.Q, nullptr, ocd.tab, nullptr, swa9::RING, in.sinks, in.gate, 0, B, NH, NKVH, HD, EXT, WIN,
                                              sc, ocd.out, 0, mc, true);
            fz::attn_win_fused_ring9<3, 3, 1>(d.q, ocd.Q, nullptr, ocd.tab, nullptr, swa9::RING, in.sinks, in.gate, 0, B, NH, NKVH, HD, EXT, WIN,
                                              sc, ox2.out, 0, mc, true);
        }
        for (int s : rows) { slots[s].par ^= 1; slots[s].E += 1; }
        ck.f32(C_OUT, ocd.out, orf.out, qn);
        ck.f32(C_CS, ox2.out, ox1.out, qn);  // CS 1: ring9 = incumbent
        ck.f32(C_CS, ox1.out, orf.out, qn);  // CS 1 = CS 2
        ck.f32(C_COPY, ox3.out, orf.out, qn); // attn_win_fused_ad<MaskAddr> = fused.hpp attn_win_fused
        ck.f32(C_Q, ocd.Q, orf.Q, qn);
        ck.f32(C_RC, ocd.Rc, orf.Rc, (size_t)B * NH * NR);
        ck.tab(ocd.tab, orf.tab, (size_t)B * NH, tab_live_width(pmax), PT_CND, PT_REF);
        for (int s : rows) { const Slot &x = slots[s]; ck.f32(C_STATE, x.st_c[x.par], x.st_r[x.par], ST_FLOATS); ck.live(x); }
        ck.rows += B;
        ++width[B];
        return ck.flush("decode B=" + std::to_string(B) + " (row 0: slot " + std::to_string(rows[0]) + " at " +
                        std::to_string(slots[rows[0]].E - 1) + ")");
    }
    // one token of one slot without rows (the one-sequence decode path)
    bool decode1(int i) {
        Slot &s = slots[i];
        const int p = s.E;
        note_decode(p);
        fill_in(d, in, 1, ++seed);
        const size_t qn = (size_t)NH * HD;
        fresh(d.q, orf, PO_REF, PT_REF, 1);
        fresh(d.q, ocd, PO_CND, PT_CND, 1);
        poison32(d.q, s.st_r[s.par ^ 1], ST_FLOATS, PS_REF);
        poison32(d.q, s.st_c[s.par ^ 1], ST_FLOATS, PS_CND);
        d.q.memcpy(orf.Q, in.Q0, qn * 4);
        d.q.memcpy(ocd.Q, in.Q0, qn * 4);
        const float sc = w.scale;
        {
            fz::PrepArgs a = prep_args(w, in, orf, p, 1);
            a.st_in = s.st_r[s.par]; a.st_out = s.st_r[s.par ^ 1]; a.Kc = s.rK.p; a.Vc = s.rV.p; a.vld = swa9::STAGE; a.km = swa9::STAGE - 1;
            a.tab = orf.tab; a.tab_live = bias_live_dist(EXT, p);
            fz::attn_prep(d.q, a);
            fz::attn_win_fused<3, 3, 2>(d.q, orf.Q, s.rK.p, orf.tab, s.rV.p, swa9::STAGE, in.sinks, in.gate, p, 1, NH, NKVH, HD, EXT, WIN, sc,
                                        swa9::STAGE - 1, orf.out);
        }
        {
            fz::PrepArgs a = prep_args(w, in, ocd, p, 1);
            a.st_in = s.st_c[s.par]; a.st_out = s.st_c[s.par ^ 1]; a.Kc = s.tK.p; a.Vc = s.tV.p; a.vld = swa9::RING;
            a.tab = ocd.tab; a.tab_live = bias_live_dist(EXT, p);
            fz::attn_prep_ring9(d.q, a, nullptr);
            fz::attn_win_fused_ring9<3, 3, 2>(d.q, ocd.Q, s.tK.p, ocd.tab, s.tV.p, swa9::RING, in.sinks, in.gate, p, 1, NH, NKVH, HD, EXT, WIN, sc,
                                              ocd.out);
        }
        s.par ^= 1;
        s.E += 1;
        ck.f32(C_OUT, ocd.out, orf.out, qn);
        ck.f32(C_Q, ocd.Q, orf.Q, qn);
        ck.f32(C_RC, ocd.Rc, orf.Rc, (size_t)NH * NR);
        ck.tab(ocd.tab, orf.tab, (size_t)NH, tab_live_width(p), PT_CND, PT_REF);
        ck.f32(C_STATE, s.st_c[s.par], s.st_r[s.par], ST_FLOATS);
        ck.live(s);
        ck.rows += 1;
        ++dec1;
        return ck.flush("one-sequence decode slot " + std::to_string(i) + " at " + std::to_string(p));
    }
    bool guards() {
        auto g = [&](const Guarded &x) { guard_check(d.q, x, ck.at(C_GUARD)); };
        g(sK); g(sV); g(bK); g(bV);
        for (const Slot &s : slots) { g(s.rK); g(s.rV); g(s.tK); g(s.tV); }
        return ck.flush("red zones");
    }
};

// ---- check ------------------------------------------------------------------------------------------------------
bool run_check(Device &d) {
    Bench b(d, NS);
    std::mt19937 rng(20261128);
    bool ok = true;
    const double t0 = now_s();
    // the movers with every FP16 bit pattern (spans 1..1,038; the last ones end at INT_MAX)
    const struct { int pos0, ntok; } bc[] = {{0, 1}, {1, 1}, {17, 3}, {100, 15}, {1039, 17}, {1151, 2}, {2049, 512}, {4096, 512},
                                             {4110, 512}, {4110, 1010}, {9215, 2}, {INT_MAX - 1, 1}, {INT_MAX - 600, 600}};
    int nbits = 0;
    for (const auto &c : bc) if (ok) { ok = b.bits(c.pos0, c.ntok); ++nbits; }
    std::printf("  bit-pattern movers: %d gather + commit steps, %s\n", nbits, ok ? "every word as expected" : "MISMATCH");
    // prompt targets: each boundary b at b - 6 (decode crosses it), b - 1 and b; then short and long others
    std::vector<int> target;
    for (int bd : b.bnd) { target.push_back(bd - 6); target.push_back(bd - 1); target.push_back(bd); }
    for (int t : {1, 2, 9, 100, 600, 1500, 3000, 4100, 5000, 6000, 7000}) target.push_back(t);
    std::shuffle(target.begin(), target.end(), rng);
    int variant = 0;
    auto chunk = [&] {
        const unsigned u = rng() % 100;
        if (u < 10) return 1 + (int)(rng() % 8);   // win_fused
        if (u < 20) return 9 + (int)(rng() % 7);   // scores_g + bo
        if (u < 65) return 16 + (int)(rng() % 496);
        return 512;
    };
    for (int i = 0; i < NS && ok; ++i)
        while (ok && b.slots[i].E < target[i]) ok = b.prompt(i, std::min(chunk(), target[i] - b.slots[i].E), variant++);
    std::printf("  prompts to the targets: %ld chunks, %.1f s\n", b.ck.prompt, now_s() - t0);
    std::vector<int> all(NS);
    for (int i = 0; i < NS; ++i) all[i] = i;
    for (int st = 0; st < 12 && ok; ++st) { std::shuffle(all.begin(), all.end(), rng); ok = b.decode(all); } // B = 32
    { // prompt chunks after decode, one per kernel path at least (size, variant: path_of)
        const struct { int n, v; } cov[] = {{2, 0}, {7, 0}, {12, 0}, {40, 1}, {300, 1}, {100, 0}, {200, 2}, {1, 0}, {15, 0}, {16, 1}, {64, 1}};
        int k = 0;
        for (int i = 0; i < NS && ok; i += 3, ++k) ok = b.prompt(i, cov[k % 11].n, cov[k % 11].v);
    }
    for (int st = 0; st < 10 && ok; ++st) { // B = 16
        std::vector<int> r;
        for (int i = 1; i < NS; i += 2) r.push_back(i);
        std::shuffle(r.begin(), r.end(), rng);
        ok = b.decode(r);
    }
    for (int st = 0; st < 10 && ok; ++st) ok = b.decode({st % NS});      // B = 1 rows
    for (int st = 0; st < 10 && ok; ++st) ok = b.decode1((5 * st) % NS); // no rows
    if (ok) { // 1,200 steps of B = 8: the 8 shortest slots below 1,200 positions, whole windows rolled by decode alone
        std::vector<int> sh;
        for (int i = 0; i < NS; ++i) if (b.slots[i].E < 1200) sh.push_back(i);
        std::stable_sort(sh.begin(), sh.end(), [&](int x, int y) { return b.slots[x].E < b.slots[y].E; });
        if (sh.size() < 8) { std::printf("  the 8-row rollout needs 8 slots below 1,200 positions, found %zu\n", sh.size()); ok = false; }
        sh.resize(std::min<size_t>(sh.size(), 8));
        for (int st = 0; st < 1200 && ok; ++st) { std::shuffle(sh.begin(), sh.end(), rng); ok = b.decode(sh); ++b.rollout; }
        for (int i : sh) if (ok) ok = b.prompt(i, 512, variant++);
    }
    if (ok) ok = b.guards();
    const Check &c = b.ck;
    std::printf("  %ld prompt chunks; kernel paths:", c.prompt);
    for (int k = 0; k < NKP; ++k) std::printf("%s %s %ld", k ? "," : "", kp_name[k], b.kp_n[k]);
    std::printf("\n  %ld decode rows (steps by B:", c.rows);
    for (const auto &[B, n] : b.width) std::printf(" %d x %ld", B, n);
    std::printf("; one-sequence %ld; rollout %ld); decode at", b.dec1, b.rollout);
    for (size_t k = 0; k < b.bnd.size(); ++k) std::printf(" %d: %d", b.bnd[k], b.crossed[k]);
    std::printf("\n  %ld checks, %.3g words compared\n", c.steps, (double)c.words);
    int longest = 0;
    for (const Slot &s : b.slots) longest = std::max(longest, s.E);
    long dsum = 0, nsum = 0;
    for (int k = 0; k < NCAT; ++k) {
        dsum += c.diff[k]; nsum += c.nonf[k];
        if (c.diff[k] || c.nonf[k]) std::printf("  %-18s %ld differing, %ld non-finite\n", cat_name[k], c.diff[k], c.nonf[k]);
    }
    if (ok) { // the advertised coverage ran (a check that ran less certifies less)
        for (int k = 0; k < NKP; ++k) if (!b.kp_n[k]) { std::printf("  kernel path %s never ran\n", kp_name[k]); ok = false; }
        auto steps_of = [&](int B) { auto it = b.width.find(B); return it == b.width.end() ? 0L : it->second; };
        if (steps_of(32) != 12 || steps_of(16) != 10 || steps_of(1) != 10 || steps_of(8) != 1200 || b.rollout != 1200 || b.dec1 != 10 ||
            b.width.size() != 4) {
            std::printf("  decode widths: want 12 x 32, 10 x 16, 10 x 1, 1,200 x 8 (the rollout) and 10 one-sequence steps\n");
            ok = false;
        }
        for (size_t k = 0; k < b.bnd.size(); ++k)
            if (!b.crossed[k]) { std::printf("  no decode row at %d\n", b.bnd[k]); ok = false; }
    }
    const bool pass = ok && !dsum && !nsum;
    std::printf("check %s: %ld differing words, %ld non-finite, longest slot %d, %.1f s\n", pass ? "PASS" : "FAIL", dsum, nsum, longest,
                now_s() - t0);
    return pass;
}

// ---- time -------------------------------------------------------------------------------------------------------
// one series of two paths: round r runs A B B A; a01[r], b01[r] are the adjacent pair "01", b10[r], a10[r] the pair "10"
struct Ser { std::vector<double> a01, b01, b10, a10; };
// one sample = reps repetitions, each with its inputs restored by prep() outside the measured interval
// [wait_and_throw, run(), wait_and_throw]; check() verifies the fixture after the warm-up and after every round
template <class PA, class RA, class PB, class RB, class CK>
Ser abba(sycl::queue &q, int rounds, int reps, PA &&prep_a, RA &&run_a, PB &&prep_b, RB &&run_b, CK &&check) {
    auto tm = [&](auto &prep, auto &run) {
        double t = 0.0;
        for (int k = 0; k < reps; ++k) {
            prep();
            q.wait_and_throw();
            const double t0 = now_s();
            run();
            q.wait_and_throw();
            t += now_s() - t0;
        }
        return t / reps;
    };
    for (int w = 0; w < 2; ++w) { tm(prep_a, run_a); tm(prep_b, run_b); }
    check("warm-up");
    Ser s;
    for (int r = 0; r < rounds; ++r) {
        s.a01.push_back(tm(prep_a, run_a));
        s.b01.push_back(tm(prep_b, run_b));
        s.b10.push_back(tm(prep_b, run_b));
        s.a10.push_back(tm(prep_a, run_a));
        check("round " + std::to_string(r));
    }
    return s;
}
struct Med { double med, lo, hi; };
Med med_of(std::vector<double> v) {
    if (v.empty()) return {NAN, NAN, NAN};
    std::sort(v.begin(), v.end());
    return {v[v.size() / 2], v.front(), v.back()};
}
bool positive(const std::vector<double> &v) {
    for (double x : v) if (!std::isfinite(x) || x <= 0.0) return false;
    return !v.empty();
}
// a series' paired results: per order the B - A differences (ms) or the B / A ratios. Prints both orders' medians and
// spreads; returns the worse order's median (the gated value). invalid: a sample or a paired value not finite and
// positive (differences: not finite)
double paired(const char *what, const Ser &s, bool ratio, bool &invalid) {
    for (const auto *v : {&s.a01, &s.b01, &s.b10, &s.a10}) if (!positive(*v)) invalid = true;
    std::vector<double> o01, o10, A, B;
    for (size_t r = 0; r < s.a01.size() && r < s.b01.size() && r < s.b10.size() && r < s.a10.size(); ++r) {
        o01.push_back(ratio ? s.b01[r] / s.a01[r] : (s.b01[r] - s.a01[r]) * 1e3);
        o10.push_back(ratio ? s.b10[r] / s.a10[r] : (s.b10[r] - s.a10[r]) * 1e3);
        A.push_back(s.a01[r]); A.push_back(s.a10[r]); B.push_back(s.b01[r]); B.push_back(s.b10[r]);
    }
    for (double x : o01) if (!std::isfinite(x) || (ratio && x <= 0.0)) invalid = true;
    for (double x : o10) if (!std::isfinite(x) || (ratio && x <= 0.0)) invalid = true;
    if (o01.empty()) invalid = true;
    const Med a = med_of(A), b = med_of(B), p = med_of(o01), r = med_of(o10);
    const double sc = s.a01.size() && s.a01[0] < 1e-3 ? 1e6 : 1e3;
    const char *u = sc > 1e3 ? "us" : "ms";
    if (ratio)
        std::printf("    %-34s A %9.2f %s, B %9.2f %s | B / A paired: 01 x%.4f [%.4f, %.4f], 10 x%.4f [%.4f, %.4f]\n", what, a.med * sc, u, b.med * sc,
                    u, p.med, p.lo, p.hi, r.med, r.lo, r.hi);
    else
        std::printf("    %-34s A %9.3f %s, B %9.3f %s | B - A paired: 01 %+.3f ms [%+.3f, %+.3f], 10 %+.3f ms [%+.3f, %+.3f]\n", what, a.med * sc, u,
                    b.med * sc, u, p.med, p.lo, p.hi, r.med, r.lo, r.hi);
    return std::max(p.med, r.med);
}
constexpr double KILL_STAGE_MS = 3.0, KILL_RATIO = 1.03; // the Tier-1 timing gate (notes)
enum Verdict { V_PASS = 0, V_KILL = 3, V_NONE = 5 };

int run_time(Device &d, int rounds, int iters) {
    const int it_d = iters * 20; // launches per kernel-only sample (iters <= 40)
    bool invalid = false;
    double worst_ms = -INFINITY, worst_kernel = -INFINITY, worst_step = -INFINITY;
    Bench b(d, NAPPS);
    sycl::queue &q = d.q;
    fill_in(d, b.in, TMAX, 77);
    q.wait_and_throw();
    auto verified = [&](const std::string &what) {
        if (!b.ck.flush(what)) throw FixtureError("the timed fixture differs: " + b.ck.first);
    };
    std::printf("  timing: %d rounds (A B B A), %d repetitions per sample, %d launches per kernel-only sample\n", rounds, iters, it_d);
    // (a) one 512-token chunk over 40 windowed applications
    {
        const size_t mark = d.mark();
        const int n = 512;
        const size_t qn = (size_t)n * NH * HD;
        std::vector<float *> Qi(NAPPS), Qs(NAPPS), oi(NAPPS), os(NAPPS);
        for (int a = 0; a < NAPPS; ++a) { Qi[a] = d.alloc<float>(qn); Qs[a] = d.alloc<float>(qn); oi[a] = d.alloc<float>(qn); os[a] = d.alloc<float>(qn); }
        for (int pos0 : {4096, 4110}) {
            const int E = pos0 + n;
            const swa9::StagePlan pl = swa9::plan_swa_stage(pos0, n);
            if (pl.err) throw std::runtime_error(pl.err);
            // every application a: history a in both layouts, its own Q (from the same Q0) and output
            auto prep_i = [&] {
                for (int a = 0; a < NAPPS; ++a) {
                    Slot &s = b.slots[a];
                    fill_hist(q, s.rK.p, s.rV.p, swa9::STAGE, swa9::MaskAddr{swa9::STAGE - 1}, pos0 - swa9::STAGE, pos0, (U32)a);
                    q.memcpy(Qi[a], b.in.Q0, qn * 4);
                }
                poison_work(q, b.wk);
            };
            auto prep_s = [&] {
                for (int a = 0; a < NAPPS; ++a) {
                    Slot &s = b.slots[a];
                    fill_hist(q, s.tK.p, s.tV.p, swa9::RING, swa9::Ring9Addr{}, pos0 - swa9::RING, pos0, (U32)a);
                    q.memcpy(Qs[a], b.in.Q0, qn * 4);
                }
                poison_work(q, b.wk);
            };
            auto run_i = [&] {
                for (int a = 0; a < NAPPS; ++a) {
                    Slot &s = b.slots[a];
                    prompt_step(q, b.w, b.in, b.wk, Out{Qi[a], b.orf.Rc, b.orf.tab, oi[a]}, b.ref_ring(s), s.st_r[0], s.st_r[1], pos0, n, WTILE4);
                }
            };
            auto run_s = [&] {
                for (int a = 0; a < NAPPS; ++a) {
                    Slot &s = b.slots[a];
                    fz::stage_gather_swa(q, s.tK.p, s.tV.p, b.sK.p, b.sV.p, KD, pos0, n);
                    prompt_step(q, b.w, b.in, b.wk, Out{Qs[a], b.ocd.Rc, b.ocd.tab, os[a]}, b.stage_ring(), s.st_c[0], s.st_c[1], pos0, n, WTILE4);
                    fz::stage_commit_swa(q, b.sK.p, b.sV.p, s.tK.p, s.tV.p, KD, pos0, n);
                }
            };
            auto check = [&](const std::string &when) {
                for (int a = 0; a < NAPPS; ++a) {
                    const Slot &s = b.slots[a];
                    b.ck.f32(C_OUT, os[a], oi[a], qn);
                    b.ck.f32(C_Q, Qs[a], Qi[a], qn);
                    b.ck.f32(C_STATE, s.st_c[1], s.st_r[1], ST_FLOATS);
                    ring_diff(q, s.tK.p, s.tV.p, s.rK.p, s.rV.p, E - swa9::RING, E, b.ck.at(C_LIVE)); // the windows after the chunk
                    hist_check(q, s.tK.p, s.tV.p, swa9::RING, swa9::Ring9Addr{}, E - swa9::RING, pos0, (U32)a, b.ck.at(C_HIST));
                }
                b.ck.f32(C_RC, b.ocd.Rc, b.orf.Rc, (size_t)n * NH * NR);
                verified("timed chunk [" + std::to_string(pos0) + ", " + std::to_string(E) + ") " + when);
            };
            std::printf("  chunk [%d, %d) x %d applications (gather %d + commit %d positions each; A = incumbent prep + win_tile<4>, "
                        "B = gather + the same on the staging ring + commit):\n", pos0, E, NAPPS, pl.gather.n(), pl.commit.n());
            const Ser s = abba(q, rounds, iters, prep_i, run_i, prep_s, run_s, check);
            worst_ms = std::max(worst_ms, paired("staged vs incumbent (per chunk)", s, false, invalid));
            // gather + commit alone: the staging ring's chunk slots hold the chunk's words (the same for every
            // application), so every commit copies valid words; tight rings and staging ring verified after the rounds
            auto prep_c = [&] {
                for (int a = 0; a < NAPPS; ++a)
                    fill_hist(q, b.slots[a].tK.p, b.slots[a].tV.p, swa9::RING, swa9::Ring9Addr{}, pos0 - swa9::RING, pos0, (U32)a);
                fill_hist(q, b.sK.p, b.sV.p, swa9::STAGE, swa9::MaskAddr{swa9::STAGE - 1}, pos0, E, H_COMMON);
            };
            auto run_c = [&] {
                for (int a = 0; a < NAPPS; ++a) {
                    fz::stage_gather_swa(q, b.slots[a].tK.p, b.slots[a].tV.p, b.sK.p, b.sV.p, KD, pos0, n);
                    fz::stage_commit_swa(q, b.sK.p, b.sV.p, b.slots[a].tK.p, b.slots[a].tV.p, KD, pos0, n);
                }
            };
            std::vector<double> tc;
            for (int r = 0; r < 2 * rounds; ++r) {
                double t = 0.0;
                for (int k = 0; k < iters; ++k) {
                    prep_c();
                    q.wait_and_throw();
                    const double t0 = now_s();
                    run_c();
                    q.wait_and_throw();
                    t += now_s() - t0;
                }
                tc.push_back(t / iters);
            }
            for (int a = 0; a < NAPPS; ++a) {
                const Slot &s = b.slots[a];
                hist_check(q, s.tK.p, s.tV.p, swa9::RING, swa9::Ring9Addr{}, E - swa9::RING, pos0, (U32)a, b.ck.at(C_HIST));
                hist_check(q, s.tK.p, s.tV.p, swa9::RING, swa9::Ring9Addr{}, pos0, E, H_COMMON, b.ck.at(C_HIST));
            }
            hist_check(q, b.sK.p, b.sV.p, swa9::STAGE, swa9::MaskAddr{swa9::STAGE - 1}, pl.gather.lo, pos0, (U32)(NAPPS - 1), b.ck.at(C_HIST));
            hist_check(q, b.sK.p, b.sV.p, swa9::STAGE, swa9::MaskAddr{swa9::STAGE - 1}, pos0, E, H_COMMON, b.ck.at(C_HIST));
            verified("timed gather + commit [" + std::to_string(pos0) + ", " + std::to_string(E) + ")");
            if (!positive(tc)) invalid = true;
            const Med m = med_of(tc);
            const double bytes = 2.0 * (pl.gather.n() + pl.commit.n()) * KD * 2 * 2 * NAPPS; // K + V, read + write
            std::printf("    gather + commit alone: %.3f ms [%.3f, %.3f] = %.1f us per application, %.0f GB/s (reported, not gated)\n",
                        m.med * 1e3, m.lo * 1e3, m.hi * 1e3, m.med / NAPPS * 1e6, bytes / m.med / 1e9);
        }
        q.wait_and_throw();
        d.release_to(mark);
    }
    // (b) decode at B = 16 and 32: rows of slots 0..B-1 at distinct full-window positions
    for (int B : {16, 32}) {
        const size_t mark = d.mark();
        const size_t qn = (size_t)B * NH * HD, nrow = (size_t)NAPPS * B;
        std::vector<int> pos(B);
        int pmax = 0;
        for (int t = 0; t < B; ++t) { pos[t] = 4096 + 37 * t; pmax = std::max(pmax, pos[t]); }
        for (int t = 0; t < B; ++t) { // row t's sequence: history 1000 + t in both layouts
            Slot &s = b.slots[t];
            fill_hist(q, s.rK.p, s.rV.p, swa9::STAGE, swa9::MaskAddr{swa9::STAGE - 1}, pos[t] - swa9::STAGE, pos[t], 1000u + (U32)t);
            fill_hist(q, s.tK.p, s.tV.p, swa9::RING, swa9::Ring9Addr{}, pos[t] - swa9::RING, pos[t], 1000u + (U32)t);
        }
        // row tables as step_rows lays them out: [NAPPS][B] rows; ring9: [NAPPS][B] rows, then [NAPPS][B] slot rows (one copy)
        std::vector<fz::SeqRow> hi(nrow), hc(2 * nrow);
        auto fill_rows = [&](std::vector<fz::SeqRow> &h, bool tight) {
            for (int a = 0; a < NAPPS; ++a)
                for (int t = 0; t < B; ++t) {
                    Slot &s = b.slots[t];
                    h[(size_t)a * B + t] = tight ? fz::SeqRow{s.st_c[0], s.st_c[1], s.tK.p, s.tV.p, nullptr, pos[t], 0}
                                                 : fz::SeqRow{s.st_r[0], s.st_r[1], s.rK.p, s.rV.p, nullptr, pos[t], 0};
                }
        };
        fz::SeqRow *mi = d.alloc<fz::SeqRow>(nrow), *mc = d.alloc<fz::SeqRow>(2 * nrow);
        const fz::SeqRow *mslot = mc + nrow;
        fill_rows(hi, false);
        fill_rows(hc, true);
        if (!swa9::ring9_prep_rows(hc.data(), hc.data() + nrow, (int)nrow)) throw std::runtime_error("bench: a row position past MAX_ATTN_POS");
        put_sync(q, mi, hi.data(), hi.size());
        put_sync(q, mc, hc.data(), hc.size());
        fill_in(d, b.in, B, 500 + B);
        const float sc = b.w.scale;
        auto args = [&](bool cand, float *Q, const fz::SeqRow *rows) {
            fz::PrepArgs a = prep_args(b.w, b.in, cand ? b.ocd : b.orf, 0, B);
            a.Q = Q; a.Kc = a.Vc = nullptr; a.vld = cand ? swa9::RING : swa9::STAGE; a.km = swa9::STAGE - 1;
            a.tab = cand ? b.ocd.tab : b.orf.tab; a.tab_live = bias_live_dist(EXT, pmax); a.mr = rows;
            return a;
        };
        const int live = tab_live_width(pmax);
        auto check_rows = [&] { // the windows after the step's store, the states, Rc and the tables
            for (int t = 0; t < B; ++t) {
                const Slot &s = b.slots[t];
                ring_diff(q, s.tK.p, s.tV.p, s.rK.p, s.rV.p, pos[t] + 1 - swa9::RING, pos[t] + 1, b.ck.at(C_LIVE));
                hist_check(q, s.tK.p, s.tV.p, swa9::RING, swa9::Ring9Addr{}, pos[t] + 1 - swa9::RING, pos[t], 1000u + (U32)t, b.ck.at(C_HIST));
                b.ck.f32(C_STATE, s.st_c[1], s.st_r[1], ST_FLOATS);
            }
            b.ck.f32(C_RC, b.ocd.Rc, b.orf.Rc, (size_t)B * NH * NR);
            b.ck.tab(b.ocd.tab, b.orf.tab, (size_t)B * NH, live, PT_CND, PT_REF);
        };
        std::printf("  decode B=%d, full windows (A = incumbent on 2,048 rings, B = ring9 on the tight rings):\n", B);
        // kernel-only attention: Q and tables from one prep each (untimed); the attention mutates none of its inputs
        float *Qa_i = d.alloc<float>(qn), *Qa_c = d.alloc<float>(qn);
        q.memcpy(Qa_i, b.in.Q0, qn * 4);
        q.memcpy(Qa_c, b.in.Q0, qn * 4);
        fz::attn_prep(q, args(false, Qa_i, mi));
        fz::attn_prep_ring9(q, args(true, Qa_c, mc), mslot);
        poison32(q, b.orf.out, qn, PO_REF); poison32(q, b.ocd.out, qn, PO_CND);
        poison32(q, b.ox1.out, qn, PO_X1); poison32(q, b.ox2.out, qn, PO_X2);
        q.wait_and_throw();
        auto none = [] {};
        auto w2 = [&] {
            for (int k = 0; k < it_d; ++k)
                fz::attn_win_fused<3, 3, 2>(q, Qa_i, nullptr, b.orf.tab, nullptr, swa9::STAGE, b.in.sinks, b.in.gate, 0, B, NH, NKVH, HD, EXT, WIN, sc,
                                            swa9::STAGE - 1, b.orf.out, 0, mi, true);
        };
        auto r2 = [&] {
            for (int k = 0; k < it_d; ++k)
                fz::attn_win_fused_ring9<3, 3, 2>(q, Qa_c, nullptr, b.ocd.tab, nullptr, swa9::RING, b.in.sinks, b.in.gate, 0, B, NH, NKVH, HD, EXT,
                                                  WIN, sc, b.ocd.out, 0, mc, true);
        };
        auto w1 = [&] {
            for (int k = 0; k < it_d; ++k)
                fz::attn_win_fused<3, 3, 1>(q, Qa_i, nullptr, b.orf.tab, nullptr, swa9::STAGE, b.in.sinks, b.in.gate, 0, B, NH, NKVH, HD, EXT, WIN, sc,
                                            swa9::STAGE - 1, b.ox1.out, 0, mi, true);
        };
        auto r1 = [&] {
            for (int k = 0; k < it_d; ++k)
                fz::attn_win_fused_ring9<3, 3, 1>(q, Qa_c, nullptr, b.ocd.tab, nullptr, swa9::RING, b.in.sinks, b.in.gate, 0, B, NH, NKVH, HD, EXT,
                                                  WIN, sc, b.ox2.out, 0, mc, true);
        };
        auto chk2 = [&](const std::string &when) {
            b.ck.f32(C_OUT, b.ocd.out, b.orf.out, qn);
            b.ck.f32(C_Q, Qa_c, Qa_i, qn);
            check_rows();
            verified("timed decode B=" + std::to_string(B) + " <3,3,2> " + when);
        };
        auto chk1 = [&](const std::string &when) {
            b.ck.f32(C_CS, b.ox2.out, b.ox1.out, qn);
            b.ck.f32(C_CS, b.ox1.out, b.orf.out, qn);
            verified("timed decode B=" + std::to_string(B) + " <3,3,1> " + when);
        };
        const Ser s2 = abba(q, rounds, 1, none, w2, none, r2, chk2);
        const Ser s1 = abba(q, rounds, 1, none, w1, none, r1, chk1);
        // kernel-only prep: each launch on its own Q (attn_prep clips Q in place), all restored outside the interval
        std::vector<float *> QPi(it_d), QPc(it_d);
        for (int k = 0; k < it_d; ++k) { QPi[k] = d.alloc<float>(qn); QPc[k] = d.alloc<float>(qn); }
        auto prep_pi = [&] { for (int k = 0; k < it_d; ++k) q.memcpy(QPi[k], b.in.Q0, qn * 4); };
        auto prep_pc = [&] { for (int k = 0; k < it_d; ++k) q.memcpy(QPc[k], b.in.Q0, qn * 4); };
        auto run_pi = [&] { for (int k = 0; k < it_d; ++k) fz::attn_prep(q, args(false, QPi[k], mi)); };
        auto run_pc = [&] { for (int k = 0; k < it_d; ++k) fz::attn_prep_ring9(q, args(true, QPc[k], mc), mslot); };
        auto chkp = [&](const std::string &when) {
            for (int k = 0; k < it_d; ++k) b.ck.f32(C_Q, QPc[k], QPi[k], qn);
            check_rows();
            verified("timed decode B=" + std::to_string(B) + " prep " + when);
        };
        const Ser sp = abba(q, rounds, 1, prep_pi, run_pi, prep_pc, run_pc, chkp);
        // the step with its tables: host rows + one copy + 40 x (prep + attention), each application on its own Q
        std::vector<float *> QSi(NAPPS), QSc(NAPPS);
        for (int a = 0; a < NAPPS; ++a) { QSi[a] = d.alloc<float>(qn); QSc[a] = d.alloc<float>(qn); }
        auto prep_si = [&] { for (int a = 0; a < NAPPS; ++a) q.memcpy(QSi[a], b.in.Q0, qn * 4); poison32(q, b.orf.out, qn, PO_REF); };
        auto prep_sc = [&] { for (int a = 0; a < NAPPS; ++a) q.memcpy(QSc[a], b.in.Q0, qn * 4); poison32(q, b.ocd.out, qn, PO_CND); };
        auto run_si = [&] {
            fill_rows(hi, false);
            q.memcpy(mi, hi.data(), sizeof(fz::SeqRow) * hi.size()); // (the host rows stay as they are until the sample's wait)
            for (int a = 0; a < NAPPS; ++a) {
                const fz::SeqRow *ra = mi + (size_t)a * B;
                fz::attn_prep(q, args(false, QSi[a], ra));
                fz::attn_win_fused<3, 3, 2>(q, QSi[a], nullptr, b.orf.tab, nullptr, swa9::STAGE, b.in.sinks, b.in.gate, 0, B, NH, NKVH, HD, EXT, WIN, sc,
                                            swa9::STAGE - 1, b.orf.out, 0, ra, true);
            }
        };
        auto run_sc = [&] {
            fill_rows(hc, true);
            if (!swa9::ring9_prep_rows(hc.data(), hc.data() + nrow, (int)nrow)) throw std::runtime_error("bench: a row position past MAX_ATTN_POS");
            q.memcpy(mc, hc.data(), sizeof(fz::SeqRow) * hc.size());
            for (int a = 0; a < NAPPS; ++a) {
                const fz::SeqRow *ra = mc + (size_t)a * B;
                fz::attn_prep_ring9(q, args(true, QSc[a], ra), mslot + (size_t)a * B);
                fz::attn_win_fused_ring9<3, 3, 2>(q, QSc[a], nullptr, b.ocd.tab, nullptr, swa9::RING, b.in.sinks, b.in.gate, 0, B, NH, NKVH, HD, EXT,
                                                  WIN, sc, b.ocd.out, 0, ra, true);
            }
        };
        auto chks = [&](const std::string &when) {
            for (int a = 0; a < NAPPS; ++a) b.ck.f32(C_Q, QSc[a], QSi[a], qn);
            b.ck.f32(C_OUT, b.ocd.out, b.orf.out, qn);
            check_rows();
            verified("timed decode step B=" + std::to_string(B) + " " + when);
        };
        const Ser ss = abba(q, rounds, iters, prep_si, run_si, prep_sc, run_sc, chks);
        // ring9_prep_rows alone on the host (the step's extra host work)
        std::vector<double> th;
        for (int r = 0; r < 201; ++r) {
            const double t0 = now_s();
            const bool ok = swa9::ring9_prep_rows(hc.data(), hc.data() + nrow, (int)nrow);
            th.push_back(now_s() - t0);
            if (!ok) throw std::runtime_error("bench: a row position past MAX_ATTN_POS");
        }
        const double k2 = paired("attn_win_fused<3,3,2> kernel-only", s2, true, invalid);
        (void)paired("attn_win_fused<3,3,1> kernel-only", s1, true, invalid); // (reported, not gated)
        const double kp = paired("attn_prep kernel-only", sp, true, invalid);
        const double ks = paired("step: tables + 40 x (prep + attn)", ss, true, invalid);
        const Med hm = med_of(th);
        std::printf("    ring9_prep_rows on the host: %.2f us for %zu rows (%.1f%% of the incumbent step); slot table +%zu bytes in the "
                    "step's one copy\n", hm.med * 1e6, nrow, hm.med / med_of(ss.a01).med * 100, sizeof(fz::SeqRow) * nrow);
        worst_kernel = std::max({worst_kernel, k2, kp});
        worst_step = std::max(worst_step, ks);
        q.wait_and_throw();
        d.release_to(mark);
    }
    const bool full = rounds >= 4 && iters >= 10;
    const bool kill = worst_ms > KILL_STAGE_MS || worst_kernel > KILL_RATIO || worst_step > KILL_RATIO;
    std::printf("timing gate (paired, worse order's median): staging %+.3f ms per chunk (kill > %.1f), ring9 decode kernel-only x%.4f, "
                "step with tables x%.4f (kill > %.2f): %s\n", worst_ms, KILL_STAGE_MS, worst_kernel, worst_step, KILL_RATIO,
                invalid ? "NO VERDICT (a sample or ratio is not finite and positive)"
                : !full ? "NO VERDICT (diagnostic: BENCH_ROUNDS >= 4 and BENCH_ITERS >= 10)"
                : kill  ? "KILL"
                        : "PASS");
    return invalid || !full ? V_NONE : kill ? V_KILL : V_PASS;
}

// a decimal integer in [lo, hi], nothing else
int parse_int(const char *s, const char *name, int lo, int hi) {
    errno = 0;
    char *end = nullptr;
    const long v = std::strtol(s, &end, 10);
    if (!s[0] || errno || !end || *end || v < lo || v > hi)
        throw UsageError(std::string(name) + " must be an integer in [" + std::to_string(lo) + ", " + std::to_string(hi) + "] (got '" + s + "')");
    return (int)v;
}
int env_int(const char *name, int def, int lo, int hi) {
    const char *s = std::getenv(name);
    return s ? parse_int(s, name, lo, hi) : def;
}
} // namespace

int main(int argc, char **argv) {
    int card = 0, rounds = 5, iters = 10;
    std::string mode = "all";
    try { // everything a run is sized by, before any card work
        if (argc > 3) throw UsageError("usage: bench_swa_ring [card] [check|time|all]");
        if (argc > 1) card = parse_int(argv[1], "card", 0, 63);
        if (argc > 2) mode = argv[2];
        if (mode != "check" && mode != "time" && mode != "all") throw UsageError("usage: bench_swa_ring [card] [check|time|all]");
        rounds = env_int("BENCH_ROUNDS", 5, 1, 50);
        iters = env_int("BENCH_ITERS", 10, 1, 40);
        const char *prof = std::getenv("INK_PROF");
        if (mode != "check" && prof && std::atoi(prof)) throw UsageError("time runs unprofiled (unset INK_PROF)");
    } catch (const UsageError &e) {
        std::fprintf(stderr, "bench_swa_ring: %s\n", e.what());
        std::printf("RESULT USAGE\n");
        return 2;
    }
    try {
        Device d(card);
        if (mode != "check" && d.q.has_property<sycl::property::queue::enable_profiling>()) {
            std::fprintf(stderr, "bench_swa_ring: the queue profiles (INK_PROF); time runs unprofiled\n");
            std::printf("RESULT USAGE\n");
            return 2;
        }
#ifdef INK_NO_FMA
        const char *ar = "INK_NO_FMA (rounded products)";
#else
        const char *ar = "fma";
#endif
        std::printf("bench_swa_ring: card %d (%s), arithmetic %s, ring %d (9 x %d), staging %d\n", card, d.name().c_str(), ar, swa9::RING,
                    swa9::BLK, swa9::STAGE);
        int tv = V_PASS;
        if (mode != "time") {
            const size_t mark = d.mark();
            const bool ok = run_check(d);
            d.q.wait_and_throw();
            d.release_to(mark);
            if (!ok) { std::printf("RESULT FAIL (exactness)\n"); return 1; }
        }
        if (mode != "check") tv = run_time(d, rounds, iters);
        if (tv == V_KILL) { std::printf("RESULT KILL (timing)\n"); return 3; }
        if (tv == V_NONE) { std::printf("RESULT NO VERDICT (diagnostic)\n"); return 5; }
        std::printf("RESULT %s\n", mode == "all" ? "TIER1 PASS" : mode == "check" ? "PASS (check only)" : "PASS (timing only)");
        return 0;
    } catch (const FixtureError &e) {
        std::fprintf(stderr, "bench_swa_ring: %s\n", e.what());
        std::printf("RESULT FAIL (timed fixture)\n");
        return 1;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "bench_swa_ring: %s\n", e.what());
        std::printf("RESULT FAIL (exception)\n");
        return 1;
    }
}
