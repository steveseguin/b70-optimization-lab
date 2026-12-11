// swa_ring_plan.hpp: the tight ring of the windowed applications for wide multi-slot serving (INK_WIDE_MULTI, Phase 1B):
// its addressing, the prompt-step staging plan, the copy geometry and the word mover of stage_gather_swa /
// stage_commit_swa. No SYCL: the host test includes it as it is, and the kernels of swa_ring_wide.hpp call the same
// functions.
//
// The incumbent keeps each windowed application's K and transposed V in a ring of 2,048 positions (slot = position &
// 2047, engine.hpp). The tight ring keeps RING = 1,152 = 9 x 128 positions: slot = ring_slot_mod9(position) = block
// (position >> 7) mod 9, offset position & 127, which is position mod 1,152 (position & 1151 is not). 1,152 is a
// multiple of 128, so a 128-position block, and with it every 16-aligned group of 16 positions, stays contiguous and
// 16-half aligned, and a transposed-V row of vld = 1,152 halves (2,304 bytes) keeps 32-byte groups aligned.
//  - Decode steps (one token per slot: attn_prep_ring9 + attn_win_fused_ring9) work on the tight ring in place. A step
//    at p stores p (evicting p - 1,152) before it reads [max(0, p - win + 1), p], so RING >= win is enough.
//  - A prompt step [pos0, pos0 + ntok) stores all its positions before its earliest query reads its window, so it runs
//    on a shared 2,048-position staging ring (slot = position & 2047, vld 2,048) with the production kernels as they
//    are: gather [read_lo(pos0), pos0) from the slot's tight ring, prep + attention on the staging ring, then commit
//    [max(pos0, E - RING), E) (E = pos0 + ntok) back. Every position the step reads then holds the same FP16 word as
//    in the incumbent ring, so every value of the step is the incumbent's.
// read_lo(pos0) = max(0, pos0 - win + 1) & ~15 is the lowest position any windowed kernel reads in a step starting at
// pos0: attn_scores_tile, attn_pv_tile, attn_pv_tile_part and attn_win_tile start their key loops at the first row's lo
// rounded down to 16 (the keys below a row's lo are masked out of the scores and add 0 * v to P.V, so the words there
// must still be the incumbent's finite ones); attn_win_fused, attn_scores_g, attn_scores and attn_pv_bo_part(_t) read
// [lo, p] only. The tight ring holds [E - RING, E) after every step, and E - read_lo(E) <= win + 14 <= RING.
//
// Integer range: ring_slot_mod9, read_lo, plan_swa_stage, inplace_ok, copy_geom and copy_item form no signed int past
// INT_MAX for any non-negative position a plan accepts (test_swa_ring runs plan_swa_stage(INT_MAX - 1, 1) and its copies
// under UBSan). The attention kernels the ring feeds are the production ones (fused.hpp, attn_tiles.hpp): their
// position arithmetic is signed int with intermediates a little past p, which that proof does not cover, so the ring9
// wrappers refuse positions above MAX_ATTN_POS (the wide engine's contexts stay far below it).
//
// Buffer contract of a staged step (stage_copy checks the parts it can see): the slot's tight ring, the staging ring and
// every other buffer are separate allocations, with no byte of a source ring inside a destination ring (with aliasing,
// the gather at pos0 = 2049 could write staging slot 0 for position 2048 while another work-item still reads tight slot
// 0 for position 1152); the ring bases are 32-byte aligned; and gather -> prep -> attention -> commit -> the next
// application's gather run in that order on one in-order queue (Device::q), one staged step per staging ring at a time.
#pragma once
#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

namespace ink::swa9 {

constexpr int BLK = 128;           // fz::PVB: P.V block, ring block
constexpr int NBLK = 9;            // blocks of the tight ring
constexpr int RING = NBLK * BLK;   // 1,152 positions; also the transposed-V stride (vld) of a tight ring
constexpr int STAGE = 2048;        // staging ring positions (slot = position & (STAGE - 1)); vld STAGE
constexpr int VEC = 16;            // halves per vector move (32 bytes)
constexpr int WIN = 1024;          // Inkling-2-Mini attention.sliding_window
constexpr int MAX_STAGE_TOK = STAGE - WIN - (VEC - 2); // 1,010: the longest prompt step the staging ring holds
constexpr int MAX_ATTN_POS = 1 << 30; // the largest position the ring9 attention wrappers take (see the head of the file)
static_assert(RING % BLK == 0 && BLK % VEC == 0 && (STAGE & (STAGE - 1)) == 0 && STAGE % BLK == 0, "ring shapes");
static_assert(RING >= WIN + VEC - 2, "the tight ring holds a step's lowest read");

// slot of position pos >= 0 in the 9-block ring: block (pos >> 7) mod 9, offset pos & 127 (= pos % 1152)
inline constexpr int ring_slot_mod9(int pos) {
    return (int)(((static_cast<unsigned>(pos) >> 7) % 9u) * 128u + (static_cast<unsigned>(pos) & 127u));
}
inline constexpr int stage_slot(int pos) { return pos & (STAGE - 1); }

// "position -> cache slot" of a ring: the incumbent mask (km + 1 a power of two), the 9-block ring
struct MaskAddr {
    int km;
    constexpr int operator()(int pos) const { return pos & km; }
};
struct Ring9Addr {
    constexpr int operator()(int pos) const { return ring_slot_mod9(pos); }
};

// the lowest position a windowed step starting at pos0 reads (see the head of the file)
inline constexpr int read_lo(int pos0, int win = WIN) {
    const int lo = pos0 - win + 1;
    return (lo > 0 ? lo : 0) & ~(VEC - 1);
}

struct Span { // logical positions [lo, hi)
    int lo = 0, hi = 0;
    constexpr int n() const { return hi > lo ? hi - lo : 0; }
};
struct StagePlan {
    Span gather; // [read_lo(pos0), pos0): tight ring -> staging ring, before the step's attn_prep
    Span commit; // [max(pos0, E - ring_w), E): staging ring -> tight ring, after the step's attention
    Span read;   // [read_lo(pos0), E): every position the step's kernels may read (on the staging ring)
    const char *err = nullptr; // non-null: the step can not run through the staging ring
};
// the staging plan of a prompt step [pos0, pos0 + ntok) of one slot's windowed application whose tight ring holds
// [pos0 - ring_w, pos0) (every position before pos0 that is still in it)
inline StagePlan plan_swa_stage(int pos0, int ntok, int win = WIN, int ring_w = RING, int stage_w = STAGE) {
    StagePlan p;
    if (pos0 < 0 || ntok < 1 || win < 1) { p.err = "plan_swa_stage: position, tokens or window out of range"; return p; }
    if (ring_w < BLK || ring_w % BLK || stage_w < BLK || stage_w % BLK || (stage_w & (stage_w - 1)))
        { p.err = "plan_swa_stage: ring sizes must be multiples of 128 (staging a power of two)"; return p; }
    if (pos0 > INT_MAX - ntok) { p.err = "plan_swa_stage: position overflow"; return p; }
    const int E = pos0 + ntok, rl = read_lo(pos0, win);
    if (pos0 - rl > ring_w) { p.err = "plan_swa_stage: the tight ring does not hold the step's window"; return p; }
    if (E - rl > stage_w) { p.err = "plan_swa_stage: the staging ring does not hold the step's keys"; return p; }
    p.gather = {rl, pos0};
    p.commit = {E - ring_w > pos0 ? E - ring_w : pos0, E};
    p.read = {rl, E};
    return p;
}
// a step that writes and reads the tight ring in place with kernels that read [lo, p] only (attn_win_fused_ring9):
// its stores [pos0, E) evict [pos0 - ring_w, E - ring_w), all below the first query's lo. Decode (ntok 1) always fits
inline constexpr bool inplace_ok(int pos0, int ntok, int win = WIN, int ring_w = RING) {
    if (pos0 < 0 || ntok < 1 || win < 1 || pos0 > INT_MAX - ntok) return false;
    const int lo = pos0 - win + 1 > 0 ? pos0 - win + 1 : 0;
    return pos0 + ntok - lo <= ring_w;
}
// a position the ring9 attention wrappers take (the production kernels' signed position arithmetic stays in int)
inline constexpr bool attn_pos_ok(int pos) { return pos >= 0 && pos <= MAX_ATTN_POS; }

// The copy of a span [lo, hi) between two rings in one launch, one work-item per 16 words:
//  items [0, nk): K, position lo + i / kc, words 16 (i % kc) .. +15 of its row (kc = kd / 16; a K row is contiguous)
//  items [nk, nk + nv): transposed V, row r = (i - nk) / ng, the 16-position group g = g0 + 16 ((i - nk) % ng),
//    g0 = lo & ~15. A group inside [lo, hi) is one 16-word move: both ring sizes are multiples of 16, so the group's
//    slots are contiguous and 16-aligned in either ring. An edge group moves its positions in [lo, hi) one by one.
// Every destination word of the span is written exactly once; nothing outside it is touched.
struct CopyGeom {
    int lo = 0, hi = 0, kd = 0, kc = 0, g0 = 0, ng = 0;
    long nk = 0, nv = 0;
    constexpr long items() const { return nk + nv; }
};
inline constexpr CopyGeom copy_geom(Span s, int kd) {
    CopyGeom g;
    g.lo = s.lo; g.hi = s.hi; g.kd = kd; g.kc = kd / VEC;
    if (s.lo < 0 || s.n() <= 0 || kd < VEC || kd % VEC) return g;
    g.g0 = s.lo & ~(VEC - 1);
    g.ng = (s.hi - 1 - g.g0) / VEC + 1;
    g.nk = (long)s.n() * g.kc;
    g.nv = (long)kd * g.ng;
    return g;
}
// item i's moves: mv(v, src word offset, dst word offset, words, whole); v: the V cache (else K); whole: 16 words at
// 16-word aligned offsets of both. svld / dvld: the transposed-V strides of the source and the destination ring.
// Every group starts at grp <= hi - 1 (grp = g0 + 16 k, k < ng), so hi - grp >= 1 never overflows, and grp + VEC is
// formed only where it is <= hi (at hi = INT_MAX the last group's grp + 16 would not fit in int)
template <class SA, class DA, class MV>
inline void copy_item(long i, const CopyGeom &g, SA sa, int svld, DA da, int dvld, MV &&mv) {
    if (i < g.nk) {
        const int j = g.lo + (int)(i / g.kc), w = (int)(i % g.kc) * VEC;
        mv(false, (size_t)sa(j) * g.kd + w, (size_t)da(j) * g.kd + w, VEC, true);
        return;
    }
    i -= g.nk;
    const int r = (int)(i / g.ng), grp = g.g0 + VEC * (int)(i % g.ng);
    const size_t sr = (size_t)r * svld, dr = (size_t)r * dvld;
    const int room = g.hi - grp; // positions from grp to the span's end: >= 1
    if (grp >= g.lo && room >= VEC) {
        mv(true, sr + sa(grp), dr + da(grp), VEC, true);
        return;
    }
    const int a = grp > g.lo ? grp : g.lo, b = room > VEC ? grp + VEC : g.hi;
    for (int j = a; j < b; ++j) mv(true, sr + sa(j), dr + da(j), 1, false);
}

// One move of copy_item between two FP16 rings: 16 words (whole: 32-byte aligned at both ends) or one word, copied as
// their object representation by a constant-size std::memcpy. No value of the word type is formed, so every bit
// pattern arrives as it was (NaN payloads, signalling NaNs, infinities, -0, subnormals). T: sycl::half on the card;
// the host test runs it on 16-bit host words. A whole move is 32-byte aligned when both ring bases are (stage_copy
// checks them), because copy_item's whole moves start at multiples of 16 words.
template <class T>
inline void move_words(T *dst, const T *src, bool whole) {
    static_assert(sizeof(T) == 2 && std::is_trivially_copyable_v<T>, "move_words: 16-bit trivially copyable words");
    if (whole) std::memcpy(__builtin_assume_aligned(dst, 32), __builtin_assume_aligned(src, 32), VEC * sizeof(T));
    else std::memcpy(dst, src, sizeof(T));
}
// host checks of stage_copy's buffer contract (byte ranges [p, p + bytes))
inline bool aligned32(const void *p) { return (reinterpret_cast<std::uintptr_t>(p) & 31u) == 0; }
inline bool no_overlap(const void *a, size_t abytes, const void *b, size_t bbytes) {
    const std::uintptr_t x = reinterpret_cast<std::uintptr_t>(a), y = reinterpret_cast<std::uintptr_t>(b);
    return x + abytes <= y || y + bbytes <= x;
}
// the destination rings (K, V: dbytes each) overlap neither each other nor a source ring (K, V: sbytes each)
inline bool disjoint_rings(const void *Ks, const void *Vs, size_t sbytes, const void *Kd, const void *Vd, size_t dbytes) {
    return no_overlap(Kd, dbytes, Vd, dbytes) && no_overlap(Kd, dbytes, Ks, sbytes) && no_overlap(Kd, dbytes, Vs, sbytes) &&
           no_overlap(Vd, dbytes, Ks, sbytes) && no_overlap(Vd, dbytes, Vs, sbytes);
}

// attn_prep_ring9's rows (fz::SeqRow or a host mock): each row as it is, pos = its tight-ring slot. attn_prep's only use
// of a row's pos is the cache slot (pos & km), so with km all ones it stores at ring_slot_mod9(pos); the attention keeps
// the rows with the positions. Returns false if a position is outside [0, MAX_ATTN_POS] (every row is still written):
// the caller must not launch the ring9 kernels with such rows
template <class Row>
inline bool ring9_prep_rows(const Row *in, Row *out, int n) {
    bool ok = true;
    for (int t = 0; t < n; ++t) {
        const int pos = in[t].pos;
        out[t] = in[t];
        out[t].pos = ring_slot_mod9(pos);
        ok = ok && attn_pos_ok(pos);
    }
    return ok;
}

// persistent bytes of one slot's windowed caches: K and transposed V of napps applications, ring positions, kd halves
inline constexpr long long swa_slot_bytes(int napps, int ring, int kd) { return (long long)napps * ring * kd * 2 * 2; }
// the shared staging ring (K + transposed V) of one card
inline constexpr long long stage_bytes(int kd) { return (long long)STAGE * kd * 2 * 2; }
// attn_prep_ring9's second row table on the card: n_app x rows rows of row_bytes (fz::SeqRow: 48)
inline constexpr long long slot_table_bytes(int n_app, int rows, int row_bytes) { return (long long)n_app * rows * row_bytes; }

} // namespace ink::swa9
