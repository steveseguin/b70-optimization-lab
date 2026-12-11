// Host-only checks: g++ -std=c++20 -O2 -Wall -Wextra -ffp-contract=off -fsanitize=address,undefined -fno-sanitize-recover=all tools/test_app47_flash_dec.cpp -o /tmp/test_app47_flash_dec && /tmp/test_app47_flash_dec
#include "../src/live_plan.hpp"
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>

using namespace ink;
static int fails = 0;
#define CHECK(c) do { if (!(c)) { ++fails; std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); } } while (0)

template <class F> static bool throws(F f) {
    try { f(); } catch (const std::exception &) { return true; }
    return false;
}

static App47FlashDecArgs eligible(int pos0 = 0, int ntok = 2048) {
    App47FlashDecArgs a;
    a.tile = true;
    a.pos0 = pos0;
    a.ntok = ntok;
    a.lq0 = ntok - 8;
    a.dec_cap = std::numeric_limits<std::uint64_t>::max();
    a.have_parts = true;
    return a;
}

int main() {
    // live_tail_q0 gives 7..14 rows; the Tier-1 eight-row specialization is used only for a suffix of at most eight.
    for (int n = 1; n <= 32; ++n) {
        App47FlashDecArgs a = eligible(4096, n);
        a.lq0 = live_tail_q0(n);
        const int ln = n - a.lq0;
        const int nb = (4096 + n - 1) / 128 + 1;
        CHECK(app47_flash_dec_blocks(a) == (a.lq0 > 0 && ln <= 8 ? nb : 0));
    }
    App47FlashDecArgs a55 = eligible(3072, 55);
    a55.lq0 = live_tail_q0(55);
    CHECK(a55.lq0 == 48 && 55 - a55.lq0 == 7);
    CHECK(app47_flash_dec_blocks(a55) == 25);
    a55.tile = false; // the default flash_min = 128 sends a real 55-token tail through the incumbent non-tile path
    CHECK(app47_flash_dec_blocks(a55) == 0);
    for (int n : {512, 1024}) {
        App47FlashDecArgs a = eligible(4096, n);
        a.lq0 = live_tail_q0(n);
        CHECK(a.lq0 == n - 8);
        CHECK(app47_flash_dec_blocks(a) == (4096 + n - 1) / 128 + 1);
    }
    for (int n = 3120; n <= 3127; ++n) {
        App47FlashDecArgs a = eligible(0, n);
        a.lq0 = live_tail_q0(n);
        const int ln = n - a.lq0;
        CHECK(ln >= 7 && ln <= 14);
        CHECK(app47_flash_dec_blocks(a) == (ln <= 8 ? 25 : 0));
        CHECK((n == 3120 || n == 3127) == (ln <= 8));
    }

    // Default threshold: 16 blocks. At 3K / 1,024-token chunks the first chunk has 8 blocks, then 16 and 24.
    for (int end : {1920, 1921, 2048, 2049}) {
        App47FlashDecArgs a = eligible(0, end);
        const int nb = (end - 1) / 128 + 1;
        CHECK(app47_flash_dec_blocks(a) == (nb >= 16 ? nb : 0));
    }
    for (int i = 0; i < 3; ++i) {
        App47FlashDecArgs a = eligible(i * 1024, 1024);
        a.lq0 = live_tail_q0(a.ntok);
        CHECK(app47_flash_dec_blocks(a) == (i == 0 ? 0 : i == 1 ? 16 : 24));
    }
    App47FlashDecArgs threshold = eligible(2048, 1024);
    threshold.min_nblk = 24;
    CHECK(app47_flash_dec_blocks(threshold) == 24);
    threshold.min_nblk = 25;
    CHECK(app47_flash_dec_blocks(threshold) == 0);
    threshold.min_nblk = -1;
    CHECK(app47_flash_dec_blocks(threshold) == 0);

    // Capacity is in (row, block) entries per head. These are the default allocations with Engine::cap = context.
    struct Capacity { int context, dec_cap, nblk; bool fits; };
    for (const Capacity c : {Capacity{32768, 4128, 256, true}, Capacity{65536, 8224, 512, true},
                             Capacity{100000, 12528, 782, true}, Capacity{200000, 12512, 1563, true},
                             Capacity{530000, 5120, 4141, false}}) {
        App47FlashDecArgs a = eligible(c.context - 1024, 1024);
        a.dec_cap = (std::uint64_t)c.dec_cap;
        CHECK(app47_flash_dec_blocks(a) == (c.fits ? c.nblk : 0));
        a.dec_cap = (std::uint64_t)8 * c.nblk;
        CHECK(app47_flash_dec_blocks(a) == c.nblk); // exact required capacity always fits
        a.dec_cap = (std::uint64_t)8 * c.nblk - 1;
        CHECK(app47_flash_dec_blocks(a) == 0);
    }
    App47FlashDecArgs capacity = eligible(31744, 1024);
    capacity.dec_cap = 2048;
    CHECK(app47_flash_dec_blocks(capacity) == 256);
    capacity.dec_cap = 2047;
    CHECK(app47_flash_dec_blocks(capacity) == 0);
    capacity = eligible(198976, 1024);
    capacity.dec_cap = 12504;
    CHECK(app47_flash_dec_blocks(capacity) == 1563);
    capacity.dec_cap = 12503;
    CHECK(app47_flash_dec_blocks(capacity) == 0);

    // Audit #52: positions the kernels cannot represent are rejected. The exclusive end pos0 + ntok is formed in uint64_t
    // (no signed overflow) and must keep attn_flash_dec's 15-position margin (its signed g0 + 16 - 1): end <= INT_MAX - 15.
    constexpr int IMAX = std::numeric_limits<int>::max(), EMAX = IMAX - APP47_FLASH_END_MARGIN;
    CHECK(APP47_FLASH_END_MARGIN == 15);
    App47FlashDecArgs wide = eligible(IMAX, IMAX); // ample scratch (dec_cap = UINT64_MAX): still rejected
    CHECK(app47_flash_dec_blocks(wide) == 0);
    wide.dec_cap = std::uint64_t{8} * 33554432; // the old fixture's exact capacity: rejected too
    CHECK(app47_flash_dec_blocks(wide) == 0);
    constexpr int NB_EDGE = (EMAX - 1) / 128 + 1; // 16,777,216 blocks of 128 keys
    CHECK(NB_EDGE == 16777216);
    wide = eligible(EMAX - 2048, 2048); // end == INT_MAX - 15: accepted with ample scratch
    CHECK(app47_flash_dec_blocks(wide) == NB_EDGE);
    wide.dec_cap = std::uint64_t{8} * NB_EDGE; // the exact capacity product (uint64_t) still fits
    CHECK(app47_flash_dec_blocks(wide) == NB_EDGE);
    --wide.dec_cap;
    CHECK(app47_flash_dec_blocks(wide) == 0);
    wide = eligible(EMAX - 2048 + 1, 2048); // end == INT_MAX - 14: one position later, rejected
    CHECK(app47_flash_dec_blocks(wide) == 0);
    wide = eligible(EMAX - 2049, 2049); // the same edge reached through ntok instead of pos0
    CHECK(app47_flash_dec_blocks(wide) == NB_EDGE);
    wide = eligible(EMAX - 2048, 2049);
    CHECK(app47_flash_dec_blocks(wide) == 0);
    wide = eligible(0, EMAX); // a single step reaching the edge from position 0
    CHECK(app47_flash_dec_blocks(wide) == NB_EDGE);
    wide = eligible(0, EMAX + 1);
    CHECK(app47_flash_dec_blocks(wide) == 0);
    wide = eligible();
    wide.pvb = 1;
    CHECK(app47_flash_dec_blocks(wide) == 2048);
    wide = eligible(EMAX - 16, 16); // pvb 1 at the edge: nblk = INT_MAX - 15 still fits the kernels' int argument
    wide.pvb = 1;
    CHECK(app47_flash_dec_blocks(wide) == EMAX);
    wide.pos0 = IMAX;
    wide.ntok = IMAX;
    wide.lq0 = wide.ntok - 8;
    CHECK(app47_flash_dec_blocks(wide) == 0); // past the end margin (nblk would not fit the kernels' int argument either)

    for (int ln = 1; ln <= 14; ++ln) {
        App47FlashDecArgs a = eligible();
        a.lq0 = a.ntok - ln;
        CHECK(app47_flash_dec_blocks(a) == (ln <= 8 ? 16 : 0));
    }
    for (int bad : {-1, 0, 2048}) {
        App47FlashDecArgs a = eligible();
        a.lq0 = bad;
        CHECK(app47_flash_dec_blocks(a) == 0);
    }
    App47FlashDecArgs invalid = eligible();
    invalid.pos0 = -1;
    CHECK(app47_flash_dec_blocks(invalid) == 0);
    invalid = eligible();
    invalid.ntok = 0;
    invalid.lq0 = 0;
    CHECK(app47_flash_dec_blocks(invalid) == 0);
    invalid = eligible();
    invalid.pvb = 0;
    CHECK(app47_flash_dec_blocks(invalid) == 0);

    // Fail closed around paths whose output or cache ownership differs from the proven single-engine suffix case.
    App47FlashDecArgs special = eligible();
    CHECK(app47_flash_dec_blocks(special) == 16);
    special.enabled = false;
    CHECK(app47_flash_dec_blocks(special) == 0);
    special = eligible();
    special.tile = false;
    CHECK(app47_flash_dec_blocks(special) == 0);
    special = eligible();
    special.have_parts = false;
    CHECK(app47_flash_dec_blocks(special) == 0);
    special = eligible();
    special.pe_active = true;
    CHECK(app47_flash_dec_blocks(special) == 0);
    special = eligible();
    special.split = true;
    CHECK(app47_flash_dec_blocks(special) == 0);
    special = eligible();
    special.mrows = true;
    CHECK(app47_flash_dec_blocks(special) == 0);
    special = eligible();
    special.shard_S = 16384;
    CHECK(app47_flash_dec_blocks(special) == 0);
    special.shard_S = -1;
    CHECK(app47_flash_dec_blocks(special) == 0);

    // attn_flash_sum accepts a nonzero PE t0, but this planner conservatively retains the incumbent whenever PE is active.
    std::uint16_t pe_word = 0;
    PeOut pe{&pe_word, 8, 8, 1, 3072};
    CHECK(pe_shape_ok(pe, 7, 3072));

    // Composition with app 47's upstream pruning: the engine passes lq0 = app47_live_q0(live_spec), the one suffix that
    // app47_qprune_plan prunes Q / R / sink / gate to and attn_flash_tile reads. Every live-spec guard that zeroes lq0 also
    // keeps the incumbent tile; a split keeps downstream lq0 (HEAD) but neither upstream pruning nor the block split.
    for (int n : {16, 512, 1024, 3120, 3123, 3127}) {
        App47LiveSpec s;
        s.ntok = n; s.app = 47; s.n_app = 48; s.physical = 23; s.flash_tile = true;
        const int lq0 = app47_live_q0(s);
        CHECK(lq0 == live_tail_q0(n) && lq0 > 0);
        const App47QPrunePlan qp = app47_qprune_plan(s, true, false);
        CHECK(qp.q0 == lq0 && qp.rows == n - lq0 && qp.dispatch_n == n);
        App47FlashDecArgs a = eligible(4096, n);
        a.lq0 = lq0;
        CHECK(app47_flash_dec_blocks(a) == (n - lq0 <= 8 ? (4096 + n - 1) / 128 + 1 : 0));
        for (bool App47LiveSpec::*g : {&App47LiveSpec::no_prune, &App47LiveSpec::loop_message, &App47LiveSpec::swa,
                                       &App47LiveSpec::all_logits, &App47LiveSpec::drafter_features, &App47LiveSpec::drafter_hook,
                                       &App47LiveSpec::observer, &App47LiveSpec::keep_states, &App47LiveSpec::multi_sequence,
                                       &App47LiveSpec::route_stats, &App47LiveSpec::dump}) {
            App47LiveSpec t = s;
            t.*g = true;
            App47FlashDecArgs b = a;
            b.lq0 = app47_live_q0(t);
            CHECK(b.lq0 == 0 && app47_flash_dec_blocks(b) == 0 && !app47_qprune_plan(t, true, false).pruned());
        }
        for (bool App47LiveSpec::*g : {&App47LiveSpec::att_live, &App47LiveSpec::flash_tile}) {
            App47LiveSpec t = s;
            t.*g = false;
            App47FlashDecArgs b = a;
            b.lq0 = app47_live_q0(t);
            CHECK(b.lq0 == 0 && app47_flash_dec_blocks(b) == 0 && !app47_qprune_plan(t, true, false).pruned());
        }
        App47LiveSpec other = s;
        other.app = 46; // not the last application
        CHECK(app47_live_q0(other) == 0);
        CHECK(!app47_qprune_plan(s, true, true).pruned()); // split: no upstream pruning
        App47FlashDecArgs c = a;
        c.split = true;
        CHECK(app47_flash_dec_blocks(c) == 0); // split: the tile
        CHECK(!app47_qprune_plan(s, false, false).pruned()); // INK_APP47_QPRUNE=0 leaves the flash planner's lq0 unchanged
        CHECK(app47_live_q0(s) == lq0);
    }

    constexpr const char *name = "INK_APP47_FLASH_DEC";
    CHECK(unsetenv(name) == 0);
    CHECK(live_env_flag(name, true));
    CHECK(setenv(name, "0", 1) == 0);
    CHECK(!live_env_flag(name, true));
    App47FlashDecArgs env = eligible();
    env.enabled = live_env_flag(name, true);
    CHECK(app47_flash_dec_blocks(env) == 0);
    CHECK(setenv(name, "1", 1) == 0);
    CHECK(live_env_flag(name, false));
    env.enabled = live_env_flag(name, false);
    CHECK(app47_flash_dec_blocks(env) == 16);
    for (const char *s : {"", "00", "2", "-1", "true", " 1", "1 ", "0x1"}) {
        CHECK(setenv(name, s, 1) == 0);
        CHECK(throws([&] { (void)live_env_flag(name, true); }));
    }
    CHECK(unsetenv(name) == 0);

    if (fails) std::printf("%d checks failed\n", fails);
    else std::printf("app47_flash_dec: PASS\n");
    return fails != 0;
}
