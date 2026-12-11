// test_swa_ring: host checks of the tight windowed-application ring (src/swa_ring_plan.hpp) and of its kernels' sources
// (src/swa_ring_wide.hpp against src/fused.hpp). No SYCL, no card:
//   g++ -std=c++20 -O1 -g -Wall -Wextra -Werror -fsanitize=address,undefined tools/test_swa_ring.cpp -o /tmp/test_swa_ring
//   /tmp/test_swa_ring [inkling2 dir (default: the one this file is in)]
//  1. addressing: ring_slot_mod9 == pos % 1152 (every pos < 2^23, the top of int, random), the spec's signed form,
//     16-groups and 128-blocks contiguous and aligned in both rings, transposed-V strides
//  2. the windowed kernels' read sets (their loop bounds, copied) against read_lo / plan.read
//  3. plan_swa_stage for every pos0 < 20,000 and ntok 1..512, and its limits; inplace_ok
//  4. copy_geom / copy_item item by item over edge spans, both directions: every destination word of the span written
//     once with its source word, nothing else touched, whole moves 16-aligned and in bounds; the same at the top of
//     int (plan_swa_stage(INT_MAX - 1, 1) and other spans ending at INT_MAX: UBSan sees no signed overflow); the word
//     mover move_words with every 16-bit pattern (FP16 NaN payloads, signalling NaNs, infinities, -0, subnormals) and
//     through copy_item on 32-byte aligned 16-bit rings; stage_copy's buffer contract checks (alignment, overlap)
//  5. simulation against the incumbent 2,048-position ring: a unique 64-bit word per (slot, application, position,
//     channel, K/V), a distinct poison per ring, one staging ring shared by every slot and application; every word
//     every step reads is compared (tight or staging ring vs incumbent ring vs the word written), and the tight ring's
//     live window [E - 1152, E) after every prompt step: (a) the boundaries 127/128, 1023/1024, 1151/1152, 2047/2048,
//     2303/2304, 8191/8192, 9215/9216 reached by prompt chunks (ending at, starting at and straddling them) and by
//     decode steps, (b) every uniform chunk size 1..512 past two wraps, (c) random mixed prompt chunks 1..512 and
//     B = 1..32-row decode steps on 32 slots, (d) the real kd = 1,024
//  6. ring9_prep_rows (and its position range); 7. the VRAM ledger (design section 2 + Phase 1A + the second row
//     table); 8. source tripwires: attn_win_fused_ad is fused.hpp attn_win_fused with the four cache addresses
//     substituted and nothing else; attn_prep's only use of a position is the cache slot line; stage_copy moves words
//     with move_words only (no reinterpret_cast) and checks its contract; copy_item's group test is g.hi - grp >= VEC
//     and move_words is two std::memcpy (g++ folds the broken forms of both, so no run can show them on the host)
#include "../src/swa_ring_plan.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <bitset>
#include <fstream>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <vector>

using namespace ink::swa9;

static long g_fail = 0, g_checks = 0;
#define CHECK(c, ...)                                                                                                      \
    do {                                                                                                                   \
        ++g_checks;                                                                                                        \
        if (!(c)) {                                                                                                        \
            if (g_fail++ < 25) {                                                                                           \
                std::printf("FAIL %s:%d: ", __FILE__, __LINE__);                                                           \
                std::printf(__VA_ARGS__);                                                                                  \
                std::printf("\n");                                                                                         \
            }                                                                                                              \
        }                                                                                                                  \
    } while (0)

static double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// ---- 1. addressing ------------------------------------------------------------------------------------------------
static void t_addressing() {
    long bad = 0;
    for (int p = 0; p < (1 << 23); ++p) {
        if (ring_slot_mod9(p) != p % RING) ++bad;
        if (((p >> 7) % 9) * 128 + (p & 127) != ring_slot_mod9(p)) ++bad; // the blueprint's form (pos >= 0)
    }
    for (int k = 0; k < 200000; ++k) {
        const int p = INT_MAX - k;
        if (ring_slot_mod9(p) != p % RING || ((p >> 7) % 9) * 128 + (p & 127) != ring_slot_mod9(p)) ++bad;
    }
    std::mt19937 rng(11);
    for (int k = 0; k < 2000000; ++k) {
        const int p = (int)(rng() & 0x7fffffffu);
        if (ring_slot_mod9(p) != p % RING) ++bad;
    }
    CHECK(bad == 0, "ring_slot_mod9 != pos %% 1152 at %ld positions", bad);
    // position & 1151 is not the ring (the blueprint's warning): it differs from pos % 1152 from 128 on
    CHECK((128 & 1151) == 0 && ring_slot_mod9(128) == 128, "the 1151 mask example");
    static_assert(RING == 1152 && RING % VEC == 0 && RING % BLK == 0 && (RING * 2) % 32 == 0 && (STAGE * 2) % 32 == 0);
    // 16-groups: contiguous and 16-aligned in both rings; 128-blocks: contiguous and 128-aligned in the tight ring
    const MaskAddr st{STAGE - 1};
    const Ring9Addr r9{};
    bad = 0;
    for (int g = 0; g < 300000; g += VEC) {
        if (r9(g) % VEC || st(g) % VEC) ++bad;
        for (int k = 0; k < VEC; ++k)
            if (r9(g + k) != r9(g) + k || st(g + k) != st(g) + k) ++bad;
    }
    for (int b = 0; b < 300000; b += BLK) {
        if (r9(b) % BLK) ++bad;
        for (int k = 0; k < BLK; ++k)
            if (r9(b + k) != r9(b) + k) ++bad;
    }
    CHECK(bad == 0, "%ld 16-groups / 128-blocks not contiguous or aligned", bad);
    // a transposed-V group of 16 at a 16-aligned slot of any channel row is 32-byte aligned (vld 1152 and 2048)
    bad = 0;
    for (int r = 0; r < 1024; ++r)
        for (int s = 0; s < RING; s += VEC)
            if (((size_t)r * RING + s) * 2 % 32 || ((size_t)r * STAGE + (s & (STAGE - 1))) * 2 % 32) ++bad;
    CHECK(bad == 0, "%ld misaligned V groups", bad);
    // a window [lo, p] touches at most 9 blocks, all distinct ring blocks (no aliasing inside one read)
    bad = 0;
    for (int p = 0; p < 30000; ++p) {
        const int lo = std::max(0, p - WIN + 1), b0 = lo >> 7, b1 = p >> 7;
        if (b1 - b0 + 1 > NBLK) ++bad;
        bool seen[NBLK] = {};
        for (int b = b0; b <= b1; ++b) {
            if (seen[b % NBLK]) ++bad;
            seen[b % NBLK] = true;
        }
    }
    CHECK(bad == 0, "%ld windows alias in the 9-block ring", bad);
}

// ---- 2. the kernels' read sets ---------------------------------------------------------------------------------------
// [first, last] keys read by a step [pos0, pos0 + ntok) of a windowed layer, per kernel family (the kernels' bounds):
//  tiles (attn_scores_tile MT 8, attn_pv_tile / attn_pv_tile_part / attn_win_tile MT 4 or 8): a block of MT queries
//  starting at pf reads from max(0, pf - win + 1) & ~15 to its last position (scores: jc = min(j, pl))
//  rows (attn_win_fused, attn_scores_g, attn_scores, attn_pv_bo_part(_t)): each query p reads [max(0, p - win + 1), p]
struct RS { int lo = INT_MAX, hi = -1; };
static RS reads_tiles(int pos0, int ntok, int win, int mt, int prow) {
    RS r;
    for (int q0 = 0; q0 < ntok; q0 += prow) { // (attn_scores_tile launches of prow rows; attn_win_tile: prow = ntok)
        const int nc = std::min(prow, ntok - q0), qp = pos0 + q0;
        for (int t0 = 0; t0 < nc; t0 += mt) {
            const int tn = std::min(mt, nc - t0), pf = qp + t0, pl = pf + tn - 1, lof = std::max(0, pf - win + 1);
            r.lo = std::min(r.lo, lof & ~15);
            r.hi = std::max(r.hi, pl);
        }
    }
    return r;
}
static RS reads_rows(int pos0, int ntok, int win) {
    RS r;
    for (int t = 0; t < ntok; ++t) {
        const int p = pos0 + t;
        r.lo = std::min(r.lo, std::max(0, p - win + 1));
        r.hi = std::max(r.hi, p);
    }
    return r;
}
static void t_read_sets() {
    const int nt[] = {1, 2, 3, 8, 9, 15, 16, 17, 31, 32, 63, 64, 65, 100, 127, 128, 129, 255, 256, 500, 511, 512};
    long bad = 0, tight = 0, tiles = 0;
    for (int pos0 = 0; pos0 < 12000; ++pos0)
        for (int n : nt) {
            const StagePlan p = plan_swa_stage(pos0, n);
            if (p.err) { ++bad; continue; }
            const RS rr = reads_rows(pos0, n, WIN);
            if (rr.lo < p.read.lo || rr.hi >= p.read.hi) ++bad;
            if (n >= 16) // the prompt tiles (the engine's windowed steps of >= att_tile = 16 tokens)
                for (int mt : {4, 8})
                    for (int prow : {16, 64, 512}) {
                        const RS rt = reads_tiles(pos0, n, WIN, mt, prow);
                        if (rt.lo < p.read.lo || rt.hi >= p.read.hi) ++bad;
                        ++tiles;
                        if (rt.lo == p.read.lo && rt.hi == p.read.hi - 1) ++tight; // the plan is the tiles' exact set
                    }
            if (pos0 >= WIN && rr.lo - p.read.lo > 15) ++bad;
        }
    CHECK(bad == 0, "%ld steps read outside the plan's read set", bad);
    CHECK(tiles > 0 && tight == tiles, "the plan's read set is not the tiles' exact set (%ld of %ld)", tight, tiles);
}

// ---- 3. the plan ----------------------------------------------------------------------------------------------------
static void t_plan() {
    long bad = 0;
    int maxread = 0, maxgather = 0;
    for (int pos0 = 0; pos0 < 20000; ++pos0)
        for (int n = 1; n <= 512; ++n) {
            const StagePlan p = plan_swa_stage(pos0, n);
            const int E = pos0 + n, rl = read_lo(pos0);
            if (p.err || p.gather.lo != rl || p.gather.hi != pos0 || p.read.lo != rl || p.read.hi != E || p.commit.lo != pos0 ||
                p.commit.hi != E)
                ++bad;
            if (rl % VEC || rl < std::max(0, pos0 - RING) || p.read.n() > STAGE || p.read.n() > WIN + 14 + n) ++bad;
            maxread = std::max(maxread, p.read.n());
            maxgather = std::max(maxgather, p.gather.n());
        }
    CHECK(bad == 0, "%ld plans wrong", bad);
    CHECK(maxread == 1550 && maxgather == 1038, "largest read %d (1550), gather %d (1038)", maxread, maxgather);
    // the staging ring's limit: 1,010 tokens at the worst alignment, 1,011 refused there
    bad = 0;
    for (int pos0 = 0; pos0 < 5000; ++pos0) {
        if (plan_swa_stage(pos0, MAX_STAGE_TOK).err) ++bad;
        const bool worst = pos0 >= WIN && (pos0 - WIN + 1) % 16 == 15;
        if (worst != (plan_swa_stage(pos0, MAX_STAGE_TOK + 1).err != nullptr)) ++bad;
    }
    CHECK(bad == 0, "%ld staging-limit plans wrong", bad);
    // steps longer than the tight ring: only the last 1,152 positions are committed
    {
        const StagePlan p = plan_swa_stage(5000, 1010, WIN, RING, 4096);
        CHECK(!p.err && p.commit.lo == 5000 && p.commit.hi == 6010, "1010-token commit");
        const StagePlan q = plan_swa_stage(5000, 2000, WIN, RING, 4096);
        CHECK(!q.err && q.commit.lo == 7000 - RING && q.commit.hi == 7000, "2000-token commit keeps the last 1152");
    }
    // a 1,024 ring cannot hold a 16-rounded read (why 1,152): refused where lo % 16 == 15
    CHECK(plan_swa_stage(2014, 1, WIN, 1024).err != nullptr && plan_swa_stage(2000, 1, WIN, 1024).err == nullptr, "R=1024 limits");
    { // the last position of int: a one-token commit at INT_MAX - 1 (t_int_max runs its copies)
        const StagePlan p = plan_swa_stage(INT_MAX - 1, 1);
        CHECK(!p.err && p.commit.lo == INT_MAX - 1 && p.commit.hi == INT_MAX && p.gather.lo == read_lo(INT_MAX - 1) &&
                  p.gather.hi == INT_MAX - 1 && p.read.hi == INT_MAX && p.gather.n() == 1038,
              "plan_swa_stage(INT_MAX - 1, 1)");
    }
    CHECK(plan_swa_stage(-1, 1).err && plan_swa_stage(0, 0).err && plan_swa_stage(INT_MAX - 5, 10).err &&
              plan_swa_stage(10, 1, WIN, 1000).err && plan_swa_stage(10, 1, WIN, RING, 3072).err,
          "invalid plans accepted");
    // in-place steps: every decode step; 129 tokens with a full window, 130 not
    bad = 0;
    for (int p = 0; p < 30000; ++p) {
        if (!inplace_ok(p, 1)) ++bad;
        if (p >= WIN - 1 && (!inplace_ok(p, 129) || inplace_ok(p, 130))) ++bad;
    }
    CHECK(bad == 0 && inplace_ok(0, 512) && inplace_ok(0, RING) && !inplace_ok(0, RING + 1) && !inplace_ok(INT_MAX, 1),
          "inplace_ok (%ld)", bad);
}

// ---- 4. copy geometry -----------------------------------------------------------------------------------------------
using Wd = std::uint64_t;
constexpr Wd POISON_REF = 0x8000000000000000ull, POISON_TIGHT = 0x9000000000000000ull, POISON_STAGE = 0xA000000000000000ull;

struct Ring {
    int R = 0, kd = 0;
    std::vector<Wd> K, V; // K[slot * kd + c], V[c * R + slot] (vld = R)
    Ring(int r, int k, Wd poison) : R(r), kd(k), K((size_t)r * k, poison), V((size_t)k * r, poison) {}
    Wd &k(int slot, int c) { return K[(size_t)slot * kd + c]; }
    Wd &v(int slot, int c) { return V[(size_t)c * R + slot]; }
};
// run every item of a copy of span s from src (address sa) to dst (address da), as stage_copy's kernel does
template <class SA, class DA>
static long run_copy(const Ring &src, SA sa, Ring &dst, DA da, Span s, std::vector<std::uint8_t> *cover = nullptr) {
    const CopyGeom g = copy_geom(s, src.kd);
    long bad = 0;
    for (long i = 0; i < g.items(); ++i)
        copy_item(i, g, sa, src.R, da, dst.R, [&](bool v, size_t so, size_t dof, int n, bool whole) {
            const std::vector<Wd> &S = v ? src.V : src.K;
            std::vector<Wd> &D = v ? dst.V : dst.K;
            if (so + (size_t)n > S.size() || dof + (size_t)n > D.size() || n < 1 || n > VEC) { ++bad; return; }
            if (whole && (n != VEC || so % VEC || dof % VEC)) ++bad;
            if (!whole && n != 1) ++bad;
            for (int k = 0; k < n; ++k) {
                D[dof + k] = S[so + k];
                if (cover) ++(*cover)[(v ? dst.K.size() : 0) + dof + k];
            }
        });
    return bad;
}
// a unique word per (ring < 2^19, position < 2^31, channel < 2^11, K/V): below 2^62, so never a poison
static Wd tagw(int ring, int pos, int c, bool v) { return (Wd)ring << 43 | (Wd)(unsigned)pos << 12 | (Wd)c << 1 | (Wd)v; }

// one span [lo, lo + n) copied both ways between a tight ring and a staging ring of kd channels: every destination word
// of the span once with its source word, every other one still the poison and never written (the errors)
static long copy_span_bad(int lo, int n, int kd, int dir, long &items) {
    long bad = 0;
    Ring a(dir ? STAGE : RING, kd, POISON_TIGHT), b(dir ? RING : STAGE, kd, POISON_STAGE);
    const Span s{lo, lo + n};
    for (int j = s.lo; j < s.hi; ++j)
        for (int c = 0; c < kd; ++c) {
            const int sl = dir ? stage_slot(j) : ring_slot_mod9(j);
            a.k(sl, c) = tagw(1, j, c, false);
            a.v(sl, c) = tagw(1, j, c, true);
        }
    std::vector<std::uint8_t> cover(b.K.size() + b.V.size(), 0);
    if (dir) bad += run_copy(a, MaskAddr{STAGE - 1}, b, Ring9Addr{}, s, &cover);
    else bad += run_copy(a, Ring9Addr{}, b, MaskAddr{STAGE - 1}, s, &cover);
    const CopyGeom g = copy_geom(s, kd);
    items += g.items();
    if (n > 0 && g.items() != (long)n * (kd / VEC) + (long)kd * (((s.hi - 1) - (lo & ~15)) / VEC + 1)) ++bad;
    if (n == 0 && g.items() != 0) ++bad;
    std::vector<std::uint8_t> want(cover.size(), 0);
    for (int j = s.lo; j < s.hi; ++j)
        for (int c = 0; c < kd; ++c) {
            const int sl = dir ? ring_slot_mod9(j) : stage_slot(j);
            want[(size_t)sl * kd + c] = 1;
            want[b.K.size() + (size_t)c * b.R + sl] = 1;
            if (b.k(sl, c) != tagw(1, j, c, false) || b.v(sl, c) != tagw(1, j, c, true)) ++bad;
        }
    for (size_t i = 0; i < cover.size(); ++i) {
        if (cover[i] != want[i]) ++bad;
        const Wd w = i < b.K.size() ? b.K[i] : b.V[i - b.K.size()];
        if (!want[i] && w != POISON_STAGE) ++bad;
    }
    return bad;
}
static void t_copy_geom() {
    std::vector<int> los, ns = {0, 1, 2, 15, 16, 17, 31, 32, 33, 127, 128, 129, 511, 512, 513, 1023, 1024, 1037, 1038, 1100, 1152};
    for (int b : {0, 1104, 2032, 2288, 8176, 9200})
        for (int k = 0; k < 40; ++k) los.push_back(b + k);
    long bad = 0, spans = 0, items = 0;
    for (int kd : {16, 32})
        for (int lo : los)
            for (int n : ns)
                for (int dir = 0; dir < 2; ++dir) {
                    bad += copy_span_bad(lo, n, kd, dir, items);
                    ++spans;
                }
    CHECK(bad == 0, "%ld copy-geometry errors", bad);
    std::printf("  copy geometry: %ld spans, %ld items\n", spans, items);
}
// the top of int: the plans and copies of steps ending at INT_MAX (copy_item's last V group starts at 2,147,483,632:
// its end is formed only where it fits; under UBSan a signed overflow ends the run)
static void t_int_max() {
    long bad = 0, items = 0, spans = 0;
    const struct { int pos0, ntok; } cs[] = {{INT_MAX - 1, 1}, {INT_MAX - 2, 2}, {INT_MAX - 15, 15}, {INT_MAX - 16, 16},
                                             {INT_MAX - 17, 17}, {INT_MAX - 129, 128}, {INT_MAX - 600, 600}, {INT_MAX - 1010, 1010}};
    for (const auto &c : cs) {
        const StagePlan p = plan_swa_stage(c.pos0, c.ntok);
        if (p.err || p.gather.hi != c.pos0 || p.commit.n() != c.ntok) { ++bad; continue; }
        for (int kd : {16, 32}) {
            bad += copy_span_bad(p.gather.lo, p.gather.n(), kd, 0, items); // gather: tight -> staging
            bad += copy_span_bad(p.commit.lo, p.commit.n(), kd, 1, items); // commit: staging -> tight
            spans += 2;
        }
    }
    // the exact accepted one-token commit, item by item: the edge group [INT_MAX - 15, INT_MAX] moves one word per channel
    {
        const StagePlan p = plan_swa_stage(INT_MAX - 1, 1);
        const CopyGeom g = copy_geom(p.commit, 16);
        long whole = 0, single = 0;
        for (long i = 0; i < g.items(); ++i)
            copy_item(i, g, MaskAddr{STAGE - 1}, STAGE, Ring9Addr{}, RING, [&](bool v, size_t, size_t, int n, bool w) {
                if (w) ++whole;
                else ++single;
                if (v && (w || n != 1)) ++bad;
            });
        CHECK(!p.err && g.g0 == INT_MAX - 15 && g.ng == 1 && g.nk == 1 && whole == 1 && single == 16, "INT_MAX - 1 commit items (%ld %ld)",
              whole, single);
    }
    CHECK(bad == 0, "%ld copy errors at the top of int", bad);
    std::printf("  top of int: %ld spans, %ld items\n", spans, items);
}

// the word mover with 16-bit words: the host's IEEE binary16 (_Float16, the storage of the card's sycl::half) where the
// compiler has it. Words are read and written with memcpy only, so no FP16 value is formed outside move_words either
#if defined(__FLT16_MANT_DIG__)
using F16 = _Float16;
#else
using F16 = std::uint16_t;
#endif
static std::uint16_t get16(const F16 *p) { std::uint16_t u; std::memcpy(&u, p, 2); return u; }
static void put16(F16 *p, std::uint16_t u) { std::memcpy(p, &u, 2); }
struct FreeDel { void operator()(void *p) const { std::free(p); } };
struct Ring16 { // K [R][kd] and transposed V [kd][R] of 16-bit words, 64-byte aligned bases
    int R, kd;
    std::unique_ptr<F16, FreeDel> K, V;
    static F16 *make(size_t n) { return static_cast<F16 *>(std::aligned_alloc(64, (n * 2 + 63) / 64 * 64)); }
    Ring16(int r, int k) : R(r), kd(k), K(make((size_t)r * k)), V(make((size_t)r * k)) {}
    size_t n() const { return (size_t)R * kd; }
};
// the word of (pattern id, position or slot x, channel c, K/V): over 65,536 consecutive linear indexes x * kd + c every
// 16-bit value once (an odd multiplier is a bijection mod 2^16)
static std::uint16_t pat16(unsigned id, unsigned x, unsigned c, unsigned kd, unsigned v) {
    return (std::uint16_t)(((x * kd + c) * 40503u) ^ (id * 0x9E37u) ^ (v ? 0x5555u : 0u));
}
static void t_mover16() {
    long bad = 0;
    // every 16-bit pattern: one word over a different one, and 16 at a time between 32-byte aligned arrays
    for (unsigned u = 0; u < 65536; ++u) {
        F16 a, b;
        put16(&a, (std::uint16_t)u);
        put16(&b, (std::uint16_t)~u);
        move_words(&b, &a, false);
        if (get16(&b) != u || get16(&a) != u) ++bad;
    }
    alignas(32) F16 src[VEC], dst[VEC];
    for (unsigned u0 = 0; u0 < 65536; u0 += VEC) {
        for (int k = 0; k < VEC; ++k) { put16(&src[k], (std::uint16_t)(u0 + k)); put16(&dst[k], 0x7E00); }
        move_words(dst, src, true);
        for (int k = 0; k < VEC; ++k) if (get16(&dst[k]) != u0 + k || get16(&src[k]) != u0 + k) ++bad;
    }
    CHECK(bad == 0, "move_words changed %ld words of the 65,536 patterns", bad);
    // copy_item + move_words between 16-bit rings: span positions carry pattern words, every other slot its own pattern
    bad = 0;
    long moves = 0;
    std::bitset<65536> seen;
    const struct { int lo, n; } sp[] = {{0, 1152}, {1152, 1152}, {0, 1}, {1, 1}, {15, 2}, {17, 3}, {100, 15}, {1039, 17}, {1151, 2},
                                        {2031, 33}, {2049, 512}, {3087, 1023}, {3072, 1038}, {4110, 512}, {9215, 2}, {INT_MAX - 1, 1},
                                        {INT_MAX - 600, 600}, {INT_MAX - 1038, 1038}};
    for (int kd : {16, 32})
        for (const auto &x : sp)
            for (int dir = 0; dir < 2; ++dir) { // dir 0: tight -> staging (gather), 1: staging -> tight (commit)
                const int sr = dir ? STAGE : RING, dr = dir ? RING : STAGE;
                Ring16 a(sr, kd), b(dr, kd);
                auto src_ad = [&](int j) { return dir ? stage_slot(j) : ring_slot_mod9(j); };
                for (int sl = 0; sl < sr; ++sl)
                    for (int c = 0; c < kd; ++c) {
                        put16(a.K.get() + (size_t)sl * kd + c, pat16(11, sl, c, kd, 0));
                        put16(a.V.get() + (size_t)c * sr + sl, pat16(11, sl, c, kd, 1));
                    }
                for (int sl = 0; sl < dr; ++sl)
                    for (int c = 0; c < kd; ++c) {
                        put16(b.K.get() + (size_t)sl * kd + c, pat16(12, sl, c, kd, 0));
                        put16(b.V.get() + (size_t)c * dr + sl, pat16(12, sl, c, kd, 1));
                    }
                const Span s{x.lo, x.lo + x.n};
                for (int j = s.lo; j < s.hi; ++j)
                    for (int c = 0; c < kd; ++c) {
                        put16(a.K.get() + (size_t)src_ad(j) * kd + c, pat16(1, (unsigned)j, c, kd, 0));
                        put16(a.V.get() + (size_t)c * sr + src_ad(j), pat16(1, (unsigned)j, c, kd, 1));
                    }
                const CopyGeom g = copy_geom(s, kd);
                auto mv = [&](bool v, size_t so, size_t dof, int n, bool whole) {
                    const F16 *S = v ? a.V.get() : a.K.get();
                    F16 *D = v ? b.V.get() : b.K.get();
                    if (so + (size_t)n > a.n() || dof + (size_t)n > b.n() || n != (whole ? VEC : 1) ||
                        (whole && (!aligned32(S + so) || !aligned32(D + dof)))) { ++bad; return; }
                    for (int k = 0; k < n; ++k) seen.set(get16(S + so + k));
                    move_words(D + dof, S + so, whole);
                    ++moves;
                };
                for (long i = 0; i < g.items(); ++i) {
                    if (dir) copy_item(i, g, MaskAddr{STAGE - 1}, sr, Ring9Addr{}, dr, mv);
                    else copy_item(i, g, Ring9Addr{}, sr, MaskAddr{STAGE - 1}, dr, mv);
                }
                // span slots of the destination hold their position's source word, its other slots their own pattern;
                // the source is unchanged (k: the slot's offset from the span's first slot, ring sizes >= the span)
                auto off = [&](bool tight, int sl) {
                    return tight ? ((unsigned)sl + (unsigned)RING - (unsigned)ring_slot_mod9(s.lo)) % (unsigned)RING
                                 : ((unsigned)sl - (unsigned)s.lo) & (unsigned)(STAGE - 1);
                };
                for (int sl = 0; sl < dr; ++sl) {
                    const unsigned k = off(dir == 1, sl), j = (unsigned)s.lo + k;
                    const bool in = k < (unsigned)x.n;
                    for (int c = 0; c < kd; ++c) {
                        if (get16(b.K.get() + (size_t)sl * kd + c) != (in ? pat16(1, j, c, kd, 0) : pat16(12, sl, c, kd, 0))) ++bad;
                        if (get16(b.V.get() + (size_t)c * dr + sl) != (in ? pat16(1, j, c, kd, 1) : pat16(12, sl, c, kd, 1))) ++bad;
                    }
                }
                for (int sl = 0; sl < sr; ++sl) {
                    const unsigned k = off(dir == 0, sl), j = (unsigned)s.lo + k;
                    const bool in = k < (unsigned)x.n;
                    for (int c = 0; c < kd; ++c) {
                        if (get16(a.K.get() + (size_t)sl * kd + c) != (in ? pat16(1, j, c, kd, 0) : pat16(11, sl, c, kd, 0))) ++bad;
                        if (get16(a.V.get() + (size_t)c * sr + sl) != (in ? pat16(1, j, c, kd, 1) : pat16(11, sl, c, kd, 1))) ++bad;
                    }
                }
            }
    CHECK(bad == 0, "%ld words wrong after copy_item + move_words on 16-bit rings", bad);
    CHECK(seen.count() == 65536, "the ring copies moved %zu of the 65,536 patterns", seen.count());
    std::printf("  16-bit mover: 65,536 patterns one and 16 at a time; %ld ring moves carrying %zu distinct patterns\n", moves,
                seen.count());
    // stage_copy's contract checks
    alignas(64) static unsigned char buf[4096];
    CHECK(aligned32(buf) && aligned32(buf + 32) && !aligned32(buf + 2) && !aligned32(buf + 16), "aligned32");
    CHECK(no_overlap(buf, 64, buf + 64, 64) && no_overlap(buf + 64, 64, buf, 64) && !no_overlap(buf, 65, buf + 64, 64) &&
              !no_overlap(buf + 100, 8, buf + 96, 8) && !no_overlap(buf, 4096, buf + 2048, 2),
          "no_overlap");
    CHECK(disjoint_rings(buf, buf + 512, 512, buf + 1024, buf + 2048, 1024) &&
              !disjoint_rings(buf, buf + 512, 512, buf + 1024, buf + 1536, 1024) &&   // the destinations overlap
              !disjoint_rings(buf, buf + 512, 1024, buf + 1024, buf + 2048, 1024) &&  // source V reaches destination K
              !disjoint_rings(buf + 2600, buf + 512, 512, buf + 1024, buf + 2560, 1024), // source K inside destination V
          "disjoint_rings");
}

// ---- 5. simulation against the incumbent ------------------------------------------------------------------------------
struct Row { // fz::SeqRow's fields (pos is what attn_prep_ring9's slot table changes)
    const float *st_in; float *st_out;
    void *Kc, *Vc;
    const float *tau;
    int pos, pad;
};
struct Sim {
    int kd, nslot, napp;
    std::vector<Ring> ref, tight; // [slot * napp + app]
    std::vector<int> E;           // positions written per slot (every application of a slot is at the same position)
    Ring stage;
    long words = 0, prompt_steps = 0, decode_rows = 0, bad = 0;
    bool poison_stage; // refill the staging ring with its poison before every gather (else: other applications' words)
    Sim(int kd_, int ns, int na, bool ps = false) : kd(kd_), nslot(ns), napp(na), E(ns, 0), stage(STAGE, kd_, POISON_STAGE), poison_stage(ps) {
        for (int i = 0; i < ns * na; ++i) {
            ref.emplace_back(STAGE, kd_, POISON_REF);
            tight.emplace_back(RING, kd_, POISON_TIGHT);
        }
    }
    int ring_id(int s, int a) const { return s * napp + a + 1; }
    Wd truth(int s, int a, int pos, int c, bool v) const { return tagw(ring_id(s, a), pos, c, v); }
    void store(Ring &r, int slot, int s, int a, int pos) {
        for (int c = 0; c < kd; ++c) { r.k(slot, c) = truth(s, a, pos, c, false); r.v(slot, c) = truth(s, a, pos, c, true); }
    }
    // the word at a position of a ring (by address ad) against the incumbent's and the written one
    template <class AD>
    void cmp(Ring &r, AD ad, int s, int a, int lo, int hi) {
        Ring &rf = ref[s * napp + a];
        for (int j = lo; j < hi; ++j) {
            const int sl = ad(j), sr = stage_slot(j);
            for (int c = 0; c < kd; ++c) {
                const Wd tk = truth(s, a, j, c, false), tv = truth(s, a, j, c, true);
                if (r.k(sl, c) != tk || rf.k(sr, c) != tk || r.v(sl, c) != tv || rf.v(sr, c) != tv) {
                    if (bad++ < 5) std::printf("  mismatch slot %d app %d pos %d channel %d\n", s, a, j, c);
                }
            }
            words += 2L * kd;
        }
    }
    void live(int s) { // the tight rings hold [E - 1152, E)
        for (int a = 0; a < napp; ++a) cmp(tight[s * napp + a], Ring9Addr{}, s, a, std::max(0, E[s] - RING), E[s]);
    }
    void prefill(int s, int n) {
        const int pos0 = E[s];
        const StagePlan p = plan_swa_stage(pos0, n);
        if (p.err) { ++bad; std::printf("  plan error %s at %d + %d\n", p.err, pos0, n); return; }
        for (int a = 0; a < napp; ++a) { // the applications in order through the one staging ring
            Ring &rf = ref[s * napp + a], &tr = tight[s * napp + a];
            for (int j = pos0; j < pos0 + n; ++j) store(rf, stage_slot(j), s, a, j); // incumbent: prep stores the chunk
            if (poison_stage) { std::fill(stage.K.begin(), stage.K.end(), POISON_STAGE); std::fill(stage.V.begin(), stage.V.end(), POISON_STAGE); }
            bad += run_copy(tr, Ring9Addr{}, stage, MaskAddr{STAGE - 1}, p.gather);
            for (int j = pos0; j < pos0 + n; ++j) store(stage, stage_slot(j), s, a, j); // prep on the staging ring
            cmp(stage, MaskAddr{STAGE - 1}, s, a, p.read.lo, p.read.hi); // every position the step's kernels read
            bad += run_copy(stage, MaskAddr{STAGE - 1}, tr, Ring9Addr{}, p.commit);
        }
        E[s] += n;
        ++prompt_steps;
        live(s);
    }
    void decode(const std::vector<int> &rows) {
        // attn_prep_ring9: the rows' slot table; the store slot is (pos & 0x7fffffff) of it
        std::vector<Row> in(rows.size()), out(rows.size());
        for (size_t t = 0; t < rows.size(); ++t) in[t] = Row{nullptr, nullptr, nullptr, nullptr, nullptr, E[rows[t]], 0};
        if (!ring9_prep_rows(in.data(), out.data(), (int)rows.size())) ++bad;
        for (size_t t = 0; t < rows.size(); ++t) {
            const int s = rows[t], p = E[s];
            for (size_t u = 0; u < t; ++u) if (rows[u] == s) ++bad; // (step_rows: distinct sequences)
            for (int a = 0; a < napp; ++a) {
                store(ref[s * napp + a], stage_slot(p), s, a, p);
                store(tight[s * napp + a], out[t].pos & 0x7fffffff, s, a, p);
            }
        }
        for (size_t t = 0; t < rows.size(); ++t) { // the attention of each row: [max(0, p - win + 1), p] on its rings
            const int s = rows[t], p = E[s];
            for (int a = 0; a < napp; ++a) cmp(tight[s * napp + a], Ring9Addr{}, s, a, std::max(0, p - WIN + 1), p + 1);
            ++decode_rows;
        }
        for (int s : rows) E[s] += 1;
    }
    void decode_n(int s, int steps) { for (int i = 0; i < steps; ++i) decode({s}); }
    void prefill_to(int s, int target, int chunk) { while (E[s] < target) prefill(s, std::min(chunk, target - E[s])); }
};
static long g_words = 0, g_prompt = 0, g_rows = 0;
static void absorb(const Sim &m, const char *what) {
    CHECK(m.bad == 0, "%s: %ld mismatches", what, m.bad);
    g_words += m.words; g_prompt += m.prompt_steps; g_rows += m.decode_rows;
}

static void t_sim_boundaries() {
    const int bs[] = {128, 1024, 1152, 2048, 2304, 8192, 9216};
    for (int b : bs) {
        { Sim m(16, 1, 2); m.prefill_to(0, b - 20, 512); m.decode_n(0, 41); m.prefill(0, 512); m.decode_n(0, 2); absorb(m, "decode across"); }
        { Sim m(16, 1, 2); m.prefill_to(0, b, 512); m.decode_n(0, 3); absorb(m, "chunk ending at"); }
        { Sim m(16, 1, 2); m.prefill_to(0, b, 512); m.prefill(0, 512); m.prefill(0, 1); m.decode_n(0, 2); absorb(m, "chunk starting at"); }
        for (int x : {1, 15, 16, 17, 127, 128, 129, 255, 511})
            for (int y : {1, 16, 200}) {
                if (b - x < 0) continue;
                Sim m(16, 1, 2);
                m.prefill_to(0, b - x, 512);
                m.prefill(0, std::min(512, x + y)); // straddles b
                m.decode_n(0, 3);
                absorb(m, "chunk straddling");
            }
        // decode steps only through the boundary (a whole window rolled by decode)
        { Sim m(16, 1, 1); if (b > 1300) m.prefill_to(0, b - 1300, 512); m.decode_n(0, std::min(b, 1300) + 30); m.prefill(0, 333); absorb(m, "decode only"); }
    }
    // poisoned staging (nothing but the gather and the step's stores may be read)
    { Sim m(16, 1, 1, true); m.prefill_to(0, 9300, 509); m.decode_n(0, 5); m.prefill_to(0, 9700, 100); absorb(m, "poisoned staging"); }
}
static void t_sim_uniform() {
    for (int n = 1; n <= 512; ++n) {
        Sim m(16, 1, 1);
        m.prefill_to(0, n < 8 ? 2400 : 2600, n);
        m.decode_n(0, 3);
        m.prefill(0, n);
        absorb(m, "uniform chunks");
        if (m.bad) { std::printf("  (chunk size %d)\n", n); break; }
    }
}
static void t_sim_random(int seeds) {
    for (int seed = 1; seed <= seeds; ++seed) {
        std::mt19937 rng(1000 + seed);
        const int NS = 32;
        Sim m(16, NS, 2);
        std::vector<int> target(NS);
        for (int s = 0; s < NS; ++s) target[s] = s < 4 ? 9300 + (int)(rng() % 200) : 300 + (int)(rng() % 3000);
        auto chunk = [&] {
            const unsigned u = rng() % 100;
            if (u < 25) return 1 + (int)(rng() % 16);
            if (u < 70) return 17 + (int)(rng() % 495);
            return 512;
        };
        long ops = 0;
        for (;;) {
            std::vector<int> open;
            for (int s = 0; s < NS; ++s) if (m.E[s] < target[s]) open.push_back(s);
            if (open.empty()) break;
            if (rng() % 100 < 55) m.prefill(open[rng() % open.size()], chunk());
            else { // a decode step over B distinct slots in a random order (B = 1..32)
                std::vector<int> all(NS);
                for (int s = 0; s < NS; ++s) all[s] = s;
                std::shuffle(all.begin(), all.end(), rng);
                const int B = 1 + (int)(rng() % NS);
                all.resize(B);
                m.decode(all);
            }
            ++ops;
            if (m.bad) break;
        }
        for (int s = 0; s < NS; ++s) m.live(s);
        absorb(m, "random mixed");
        std::printf("  random seed %d: %ld operations, longest slot %d\n", seed, ops, *std::max_element(m.E.begin(), m.E.end()));
    }
}
static void t_sim_real_kd() {
    Sim m(1024, 2, 1);
    for (int n : {512, 512, 512, 100, 1, 15, 16, 17, 512, 129, 512, 2})
        m.prefill(0, n);
    m.prefill_to(1, 1153, 512);
    for (int i = 0; i < 3; ++i) m.decode({1, 0});
    m.prefill(1, 512);
    m.live(0); m.live(1);
    absorb(m, "kd 1024");
}

// ---- 6. ring9_prep_rows ----------------------------------------------------------------------------------------------
static void t_prep_rows() {
    float st[4];
    std::vector<Row> in, out(40);
    for (int t = 0; t < 40; ++t) in.push_back(Row{st, st + 1, st + 2, st + 3, st + (t % 4), t * 577 + (t == 39 ? INT_MAX - 39 * 577 : 0), 7});
    CHECK(!ring9_prep_rows(in.data(), out.data(), 40), "ring9_prep_rows accepted a position above MAX_ATTN_POS");
    CHECK(ring9_prep_rows(in.data(), out.data(), 39), "ring9_prep_rows refused positions in range");
    (void)ring9_prep_rows(in.data(), out.data(), 40);
    std::vector<Row> lim(3);
    for (int t = 0; t < 3; ++t) lim[t] = Row{st, st, st, st, st, t == 0 ? 0 : t == 1 ? MAX_ATTN_POS : -1, 0};
    CHECK(ring9_prep_rows(lim.data(), lim.data(), 2) && !ring9_prep_rows(lim.data() + 2, lim.data() + 2, 1), "ring9_prep_rows range ends");
    long bad = 0;
    for (int t = 0; t < 40; ++t) {
        const Row &a = in[t], &b = out[t];
        if (b.st_in != a.st_in || b.st_out != a.st_out || b.Kc != a.Kc || b.Vc != a.Vc || b.tau != a.tau || b.pad != a.pad) ++bad;
        if (b.pos != a.pos % RING || (b.pos & 0x7fffffff) != ring_slot_mod9(a.pos)) ++bad;
    }
    std::vector<Row> io = in; // in place
    (void)ring9_prep_rows(io.data(), io.data(), 40);
    for (int t = 0; t < 40; ++t) if (io[t].pos != out[t].pos || io[t].tau != out[t].tau) ++bad;
    CHECK(bad == 0, "ring9_prep_rows (%ld)", bad);
}

// ---- 7. the VRAM ledger ----------------------------------------------------------------------------------------------
static void t_ledger() {
    const int kd = 1024, nswa = 40;
    CHECK(swa_slot_bytes(nswa, 2048, kd) == 335544320LL && swa_slot_bytes(nswa, RING, kd) == 188743680LL, "SWA bytes per slot");
    CHECK(swa_slot_bytes(nswa, 2048, kd) - swa_slot_bytes(nswa, RING, kd) == 146800640LL, "saving per slot");
    CHECK(32 * (swa_slot_bytes(nswa, 2048, kd) - swa_slot_bytes(nswa, RING, kd)) == 4697620480LL, "saving at S=32 = 4.375 GiB");
    CHECK(stage_bytes(kd) == 8388608LL, "staging 8 MiB");
    static_assert(sizeof(Row) == 48, "Row mirrors fz::SeqRow (48 bytes)");
    CHECK(slot_table_bytes(48, 32, (int)sizeof(Row)) == 73728LL, "the second row table (48 apps x 32 rows x 48 B)");
    const long long GiB = 1LL << 30, W15 = 15 * GiB, conv = 7667712LL, base512 = 611967416LL;
    auto full = [](long long C) { return 16384LL * (C + (C + 15) / 16 * 16); };
    auto slot = [&](long long C, int R) { return swa_slot_bytes(nswa, R, kd) + full(C) + conv; };
    auto shared = [&](long long S, long long C, int R) {
        return base512 + 2304 * S + 98304 * std::max(15LL, S) + 804096 * std::max(8LL, S) + 4 * C +
               12480 * std::max(16LL, S) * (C / 128 + 2) + 512 * std::max(0LL, S - 8) +
               (R < 2048 ? stage_bytes(kd) + slot_table_bytes(48, (int)S, (int)sizeof(Row)) : 0); // (ring9: staging + row table)
    };
    auto total = [&](long long S, long long C, int R) { return W15 + S * slot(C, R) + shared(S, C, R); };
    CHECK(slot(8192, 2048) == 611647488LL && shared(32, 8192, 2048) == 667320760LL, "Phase 1A ledger terms");
    CHECK(total(32, 8192, 2048) == 36346167736LL && total(32, 8192, RING) == 31657009592LL && total(32, 9216, RING) == 32733950392LL,
          "totals");
    const double a = (double)total(32, 8192, 2048) / GiB, b = (double)total(32, 8192, RING) / GiB, c = (double)total(32, 9216, RING) / GiB;
    CHECK(std::lround(a * 100) == 3385 && std::lround(b * 100) == 2948 && std::lround(c * 100) == 3049, "GiB %.4f %.4f %.4f", a, b, c);
    CHECK(c < 31.39 && a > 31.39, "envelope");
    std::printf("  ledger S32: C8192 R2048 %.4f GiB -> R1152 %.4f GiB (-%.4f); C9216 (capacity for 8,192 + 512) R1152 %.4f GiB; "
                "S16 C8192 R1152 %.4f GiB\n", a, b, a - b, c, (double)total(16, 8192, RING) / GiB);
}

// ---- 8. source tripwires ---------------------------------------------------------------------------------------------
static bool read_file(const std::string &p, std::string &out) {
    std::ifstream f(p, std::ios::binary);
    if (!f) return false;
    std::stringstream ss;
    ss << f.rdbuf();
    out = ss.str();
    return true;
}
// from the line starting with `head` to the first line that is "}" (a function of these headers ends there)
static std::string extract(const std::string &src, const std::string &head) {
    const size_t a = src.find(head);
    if (a == std::string::npos) return {};
    const size_t b = src.find("\n}\n", a);
    if (b == std::string::npos) return {};
    return src.substr(a, b + 3 - a);
}
// whole identifier w in s (not part of a longer name)
static bool has_word(const std::string &s, const std::string &w) {
    auto idc = [](char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_'; };
    for (size_t i = s.find(w); i != std::string::npos; i = s.find(w, i + 1))
        if ((i == 0 || !idc(s[i - 1])) && (i + w.size() >= s.size() || !idc(s[i + w.size()]))) return true;
    return false;
}
static int replace_all(std::string &s, const std::string &from, const std::string &to) {
    int n = 0;
    for (size_t i = s.find(from); i != std::string::npos; i = s.find(from, i + to.size())) { s.replace(i, from.size(), to); ++n; }
    return n;
}
static void t_tripwires(const std::string &dir) {
    std::string fused, wide;
    const bool ok = read_file(dir + "/src/fused.hpp", fused) && read_file(dir + "/src/swa_ring_wide.hpp", wide);
    CHECK(ok, "cannot read %s/src/fused.hpp and swa_ring_wide.hpp (pass the inkling2 directory)", dir.c_str());
    if (!ok) return;
    // attn_win_fused_ad == attn_win_fused with "x & km" -> "ad(x)" (and the name, template line, km parameter, messages)
    std::string orig = extract(fused, "template <int G, int GH = 3, int CS = 1>\ninline sycl::event attn_win_fused(");
    const std::string copy = extract(wide, "template <int G, int GH, int CS, class AD>\ninline sycl::event attn_win_fused_ad(");
    CHECK(!orig.empty() && !copy.empty() && std::count(orig.begin(), orig.end(), '\n') > 120, "attn_win_fused not found");
    const struct { const char *from, *to; int n; } subs[] = {
        {"template <int G, int GH = 3, int CS = 1>\ninline sycl::event attn_win_fused(",
         "template <int G, int GH, int CS, class AD>\ninline sycl::event attn_win_fused_ad(", 1},
        {"float scale, int km, float *out", "float scale, AD ad, float *out", 1},
        {"((in ? j : p) & km)", "ad(in ? j : p)", 1},
        {"((kb + j0) & km)", "ad(kb + j0)", 1},
        {"(g0 & km)", "ad(g0)", 1},
        {"[j & km]", "[ad(j)]", 1},
        {"\"attn_win_fused: ", "\"attn_win_fused_ad: ", 3},
    };
    for (const auto &s : subs) {
        const int n = replace_all(orig, s.from, s.to);
        CHECK(n == s.n, "fused.hpp attn_win_fused: '%s' %d times (expected %d): re-copy attn_win_fused_ad", s.from, n, s.n);
    }
    CHECK(!has_word(orig, "km"), "fused.hpp attn_win_fused has a cache address the copy does not substitute");
    if (orig != copy) {
        std::istringstream x(orig), y(copy);
        std::string lx, ly;
        int line = 1;
        while (std::getline(x, lx) && std::getline(y, ly) && lx == ly) ++line;
        CHECK(false, "attn_win_fused_ad differs from fused.hpp attn_win_fused at line %d of the function:\n    fused: %s\n    copy:  %s",
              line, lx.c_str(), ly.c_str());
    }
    // attn_prep: a row's position (sr->pos, a.pos0) and km appear only in the cache slot line, the slot only in the stores
    const std::string prep = extract(fused, "inline sycl::event attn_prep(sycl::queue &q, const PrepArgs a) {");
    CHECK(!prep.empty(), "attn_prep not found");
    std::istringstream ps(prep);
    std::string ln;
    int posl = 0, kml = 0, slotl = 0, slotdef = 0;
    const std::string want = "const int slot = (sr ? sr->pos : a.pos0 + t) & a.km;";
    while (std::getline(ps, ln)) {
        const std::string code = ln.substr(0, ln.find("//"));
        const size_t f = code.find_first_not_of(' ');
        const std::string tr = f == std::string::npos ? std::string() : code.substr(f, code.find_last_not_of(' ') + 1 - f);
        const bool sl = tr == want;
        if (has_word(code, "pos") || has_word(code, "pos0")) { ++posl; CHECK(sl, "attn_prep uses a position outside the slot line: %s", tr.c_str()); }
        if (has_word(code, "km")) { ++kml; CHECK(sl, "attn_prep uses km outside the slot line: %s", tr.c_str()); }
        if (has_word(code, "slot")) {
            ++slotl;
            if (sl) ++slotdef;
            else CHECK(tr == "if (isv && a.vld > 0) Vc[(size_t)c * a.vld + slot] = sycl::half(x);" ||
                           tr == "else (isv ? Vc : Kc)[(size_t)slot * kd + c] = sycl::half(x);",
                       "attn_prep uses the slot outside the two stores: %s", tr.c_str());
        }
    }
    CHECK(posl == 1 && kml == 1 && slotdef == 1 && slotl == 3, "attn_prep slot line (%d %d %d %d)", posl, kml, slotdef, slotl);
    // stage_copy: words move through move_words only (object representations, no typed access over the FP16 rings)
    const std::string sc = extract(wide, "inline sycl::event stage_copy(");
    CHECK(!sc.empty() && sc.find("reinterpret_cast") == std::string::npos && sc.find("swa9::move_words(") != std::string::npos &&
              sc.find("q.is_in_order()") != std::string::npos && sc.find("swa9::aligned32(") != std::string::npos &&
              sc.find("swa9::disjoint_rings(") != std::string::npos,
          "stage_copy: move_words only, with its contract checks");
    CHECK(wide.find("reinterpret_cast") == std::string::npos, "swa_ring_wide.hpp: no reinterpret_cast");
    // Two forms that only the source can show, because g++ folds them before UBSan or a bit compare sees anything
    // (mutation checks: both ran clean at -O1). copy_item must not form grp + VEC in a comparison: v1's
    // grp + VEC <= g.hi is rewritten by g++, but it overflows at hi = INT_MAX and can wrap on the card's compiler.
    // move_words must copy object representations: g++ folds (T)(float)x back to x on the host, but the card need not
    // (a signalling NaN can come back quiet).
    std::string plan;
    const bool pok = read_file(dir + "/src/swa_ring_plan.hpp", plan);
    CHECK(pok, "cannot read %s/src/swa_ring_plan.hpp", dir.c_str());
    if (!pok) return;
    const std::string ci = extract(plan, "inline void copy_item(");
    CHECK(!ci.empty() && ci.find("const int room = g.hi - grp;") != std::string::npos &&
              ci.find("if (grp >= g.lo && room >= VEC) {") != std::string::npos && ci.find("+ VEC <") == std::string::npos &&
              ci.find("+ VEC >") == std::string::npos && ci.find("+ VEC) <") == std::string::npos,
          "copy_item: the group test must be room = g.hi - grp >= VEC (no grp + VEC comparison)");
    const std::string mw = extract(plan, "inline void move_words(");
    std::istringstream ms(mw);
    int memcpys = 0, other = 0;
    while (std::getline(ms, ln)) {
        const std::string code = ln.substr(0, ln.find("//"));
        if (code.find("static_assert(") != std::string::npos) continue;
        for (size_t i = code.find("std::memcpy("); i != std::string::npos; i = code.find("std::memcpy(", i + 1)) ++memcpys;
        if (code.find('=') != std::string::npos || code.find("float") != std::string::npos || code.find("cast") != std::string::npos)
            ++other;
    }
    CHECK(!mw.empty() && memcpys == 2 && other == 0, "move_words: two std::memcpy and nothing else (%d memcpy, %d other lines)",
          memcpys, other);
}

int main(int argc, char **argv) {
    std::string dir = argc > 1 ? argv[1] : std::string(__FILE__);
    if (argc <= 1) {
        const size_t k = dir.rfind("/tools/");
        dir = k == std::string::npos ? std::string(".") : dir.substr(0, k);
        if (dir.empty()) dir = ".";
    }
    const double t0 = now_s();
    auto run = [&](const char *name, auto &&f) {
        const double t = now_s();
        const long f0 = g_fail;
        f();
        std::printf("%-22s %s  %.1f s\n", name, g_fail == f0 ? "ok" : "FAILED", now_s() - t);
    };
    run("addressing", t_addressing);
    run("kernel read sets", t_read_sets);
    run("plan", t_plan);
    run("copy geometry", t_copy_geom);
    run("top of int", t_int_max);
    run("16-bit mover", t_mover16);
    run("sim boundaries", t_sim_boundaries);
    run("sim uniform 1..512", t_sim_uniform);
    run("sim random mixed", [] { t_sim_random(3); });
    run("sim kd 1024", t_sim_real_kd);
    run("prep rows", t_prep_rows);
    run("ledger", t_ledger);
    run("tripwires", [&] { t_tripwires(dir); });
    std::printf("simulation: %ld prompt steps, %ld decode rows, %ld words compared\n", g_prompt, g_rows, g_words);
    std::printf("%s: %ld checks, %ld failures, %.1f s\n", g_fail ? "FAIL" : "PASS", g_checks, g_fail, now_s() - t0);
    return g_fail ? 1 : 0;
}
