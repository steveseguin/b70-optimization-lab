// Wave-36 (#641) host checks: the causal cone of WC slot prefills, and the sorted overlap check of the wide launchers.
// Pure host C++ (no SYCL, no GPU). Run from any directory:
//   g++ -std=c++20 -O2 -fsanitize=address,undefined -DB70_SHARED_HOST_ONLY <engine -I list>
//       arcane/tests/test_w36_dsv41_wide_cone_cpu.cpp -o t && ./t        (./t --bench times Buffers; build without ASan)
// 1. Buffers::add + check against the previous all-pairs rule.
// 2. The production helpers dsv41_wide_cone_* driven by a mirror of prefill_slot_chunk over a 40-block oracle that
//    tracks which window rows are exact, for random chunk schedules, LCP checkpoints and one-token W tails.
// 3. Source pins that tie the mirror to deepseek41_graph.hpp, b70_engine.cpp and universal_server.py.
// 4. The row cone of Balanced for WC and for dsv41_prefill: default on (Wave-38), off with B70_DSV41_BAL_ROW_CONE=0.
//    It turns the 256-row tail of dsv41_prefill off, unless B70_DSV41_CONE_RAMP256 is set.
#include "../include/kernels/attention/xe2_dsv41_wide_attn.hpp"
#include "../include/runtime/deepseek41_speed_cone.hpp"
#include "../src/models/deepseek41_graph.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace b70::dsv41_graph_detail;
using b70::dsv41_attn::detail::Span;
using b70::dsv41_attn::wide_detail::Buffers;

long checks = 0;
#define CHECK(expr) do { ++checks; if (!(expr)) throw std::runtime_error("line " + std::to_string(__LINE__) + ": " #expr); } while (false)

template<class F> bool throws(F&& f) {
    try { f(); } catch (const std::invalid_argument&) { return true; }
    return false;
}

// ---- 1. Buffers ----------------------------------------------------------------------------------------------------
struct S { uintptr_t begin; size_t bytes; bool write; };

Span span(const S& s) { return {reinterpret_cast<const char*>(s.begin), s.bytes}; }

bool old_rejects(const std::vector<S>& in) {
    std::vector<Buffers::Entry> seen;
    for (const S& v : in) {
        const Span s = span(v);
        if (s.begin == s.end) continue;
        for (const auto& x : seen)
            if (!(!(v.write || x.write) || s.end <= x.begin || x.end <= s.begin)) return true;
        seen.push_back({s.begin, s.end, v.write});
    }
    return false;
}

bool new_rejects(const std::vector<S>& in) {
    Buffers b;
    return throws([&] {
        for (const S& v : in) b.add(span(v), v.write);
        b.check();
    });
}

void buffers() {
    constexpr size_t kMax = std::size(Buffers{}.spans);
    static_assert(kMax == 522);
    const auto same = [](const std::vector<S>& v) {
        const bool want = old_rejects(v);
        CHECK(new_rejects(v) == want);
        return want;
    };
    CHECK(!same({}));
    CHECK(!same({{100, 50, true}, {150, 50, true}}));                    // [a,b) and [b,c)
    CHECK(same({{100, 51, true}, {150, 50, true}}));
    CHECK(same({{150, 50, false}, {100, 51, true}}));                    // read, then write
    CHECK(same({{100, 51, true}, {150, 50, false}}));                    // write, then read
    CHECK(!same({{100, 100, false}, {120, 20, false}, {100, 100, false}}));  // shared reads
    CHECK(same({{100, 100, false}, {120, 20, true}}));                   // nested
    CHECK(same({{100, 10, true}, {100, 10, true}}));                     // duplicate write
    CHECK(same({{100, 10, false}, {100, 10, true}}));
    CHECK(!same({{100, 100, true}, {150, 0, true}, {0, 0, true}}));      // empty inside a write
    CHECK(same({{100, 900, false}, {200, 10, false}, {500, 10, true}})); // the long read is not the neighbour
    CHECK(same({{100, 900, true}, {1000, 10, true}, {990, 5, false}}));
    CHECK(!same({{UINTPTR_MAX - 64, 64, true}, {UINTPTR_MAX - 128, 64, true}}));
    CHECK(throws([] { Buffers b; b.add(span({101, 8, true}), true, 4); }));
    { Buffers b; b.add(span({101, 0, true}), true, 4); b.check(); CHECK(b.count == 0); }

    std::mt19937 rng(641);
    const auto pick = [&](int lo, int hi) { return std::uniform_int_distribution<int>(lo, hi)(rng); };
    long rejected = 0, accepted = 0;
    const auto tally = [&](bool r) { ++(r ? rejected : accepted); };
    for (int t = 0; t < 60000; ++t) {                                    // dense small cases
        std::vector<S> v(size_t(pick(1, 9)));
        const int range = pick(8, 300), len = pick(1, 40);
        for (S& s : v) s = {uintptr_t(1000 + pick(0, range)), size_t(pick(0, len)), pick(0, 2) == 0};
        tally(same(v));
    }
    for (int t = 0; t < 1500; ++t) {                                     // full tables: touching spans, then one change
        std::vector<S> v(pick(0, 3) ? kMax : size_t(pick(100, int(kMax))));
        uintptr_t at = 1 << 20;
        for (S& s : v) {
            s = {at, size_t(pick(0, 5) ? pick(1, 4096) : 0), pick(0, 1) == 0};
            at += s.bytes + (pick(0, 1) ? size_t(pick(0, 4096)) : 0);
        }
        if (pick(0, 1)) v[size_t(pick(0, int(v.size()) - 1))].bytes += size_t(pick(1, 9000));
        if (pick(0, 1)) v[size_t(pick(0, int(v.size()) - 1))].begin -= size_t(pick(1, 3));
        if (pick(0, 3)) std::shuffle(v.begin(), v.end(), rng);
        tally(same(v));
    }
    CHECK(rejected > 5000 && accepted > 5000);
    std::printf("BUFFERS_ORACLE rejected=%ld accepted=%ld\n", rejected, accepted);
}

void bench() {
    std::mt19937 rng(1);
    for (const char* order : {"by_slot_family", "shuffled"}) {
        // The two real callers at 128 slots: four spans per slot from four allocations, plus the batch-wide ones.
        std::vector<S> v;
        for (int m = 0; m < 128; ++m)
            for (uintptr_t f = 0; f < 4; ++f) v.push_back({(f + 1) << 32 | uintptr_t(m) << 16, 4096, f > 1});
        for (uintptr_t f = 0; f < 10; ++f) v.push_back({(f + 9) << 32, 65536, f < 4});
        if (order[0] == 's') std::shuffle(v.begin(), v.end(), rng);
        const auto time = [&](auto&& run) {
            std::array<double, 401> us{};
            for (double& x : us) {
                const auto t0 = std::chrono::steady_clock::now();
                run();
                x = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
            }
            std::nth_element(us.begin(), us.begin() + 200, us.end());
            return us[200];
        };
        const double pairs = time([&] {
            Buffers b;
            for (const S& x : v) {
                const Span s = span(x);
                for (int i = 0; i < b.count; ++i) {
                    const auto& y = b.spans[i];
                    b70::dsv41_attn::detail::require(!(x.write || y.write) || s.end <= y.begin || y.end <= s.begin, "o");
                }
                b.spans[b.count++] = {s.begin, s.end, x.write};
            }
        });
        const double sweep = time([&] {
            Buffers b;
            for (const S& x : v) b.add(span(x), x.write);
            b.check();
        });
        std::printf("BUFFERS_BENCH n=%zu order=%s pairs_us=%.2f sweep_us=%.2f\n", v.size(), order, pairs, sweep);
    }
}

// ---- 2. cone oracle ------------------------------------------------------------------------------------------------
constexpr int kL = 40, kRing = 128, kFirst = 21;
// Copies of the W21S-CONE functions (class-side region, not visible in a host-only build); pinned in sources().
constexpr int causal_blocks(int64_t rem, int64_t width) {
    if (rem <= 0 || width <= 0) return kL;
    const int64_t g = (int64_t(kRing) - 1 + width - 1) / width;
    const int64_t future = (rem + width - 1) / width;
    const int64_t steps = (future + g - 1) / g;
    return int(std::clamp<int64_t>(int64_t(kL) + 1 - steps, kFirst, kL));
}
constexpr int row_blocks(int64_t rem) {
    if (rem <= 0) return kL;
    const int64_t steps = 1 + (rem - 1) / (kRing - 1);
    return int(std::clamp<int64_t>(int64_t(kL) + 1 - steps, kFirst, kL));
}

// One wide slot. A window row is exact when its block's input row was. bad[b] is one past the last inexact or
// unwritten row of block b's ring (0 = none). Coupled: one inexact row spoils its whole chunk. The chunk cone allows for
// that; the row cone needs kernels in which no row moves another one.
struct Slot {
    bool row_cone;
    int cap, ctx;
    int pos = 0, target = 0, promised = 0;
    bool dirty = false;
    std::array<int, kL> bad{};
    int64_t block_rows = 0;
    int snapshots = 0, min_width_rule = 0;   // > 0: the unsafe rule "count chunks of min(M, this) rows"
    bool coupled = !row_cone;
    int late = 0;             // skip this many blocks too many (negative control)
    std::vector<int> plan{};  // blocks of every pass

    // Returns whether the last row left block 39 exact.
    bool forward(int M, int n_blocks) {
        constexpr int kNone = 0;
        int x = kNone;   // input rows below x are inexact
        for (int b = 0; b < kL; ++b) {
            if (b >= n_blocks) { bad[size_t(b)] = pos + M; continue; }
            block_rows += M;
            int ring_bad = bad[size_t(b)];
            if (ring_bad <= pos - (kRing - 1)) ring_bad = 0;
            if (x > pos) bad[size_t(b)] = std::min(x, pos + M);
            const int worst = std::max(ring_bad, x > pos ? x : 0);
            x = worst ? worst + kRing - 1 : kNone;
            if (coupled && x > pos) x = pos + M + kRing;
        }
        return n_blocks == kL && x <= pos + M - 1;
    }
    bool complete() const {   // all 128 rows of every ring
        return std::all_of(bad.begin(), bad.end(), [&](int b) { return b <= std::max(0, pos - kRing); });
    }

    // Mirror of DeepSeek41Graph::prefill_slot_chunk.
    void wc(int M, int64_t hint, bool want) {
        if (pos == 0) { dirty = false; promised = 0; bad.fill(0); }
        const int pos0 = pos;
        const int64_t future = dsv41_wide_cone_future(hint, pos0, M, cap, ctx, want, row_cone, dirty, promised);
        for (int done = 0; done < M;) {
            const int rows = dsv41_wide_cone_rows(M - done, cap, future > 0 && !row_cone);
            CHECK(rows > 0 && rows <= cap && rows <= M - done);
            const bool head = want && done + rows == M;
            const int end = pos + rows;
            const int64_t rem = dsv41_wide_cone_rem(int64_t(pos0) + M + future, end, target);
            const bool cone = future > 0 && rem > 0;
            const int width = min_width_rule ? std::min(rows, min_width_rule) : cap;
            int blocks = !cone ? kL : row_cone ? row_blocks(rem) : causal_blocks(rem, width);
            if (cone && late) blocks = std::max(kFirst, blocks - late);
            plan.push_back(blocks);
            const bool last_exact = forward(rows, blocks);
            pos = end;
            if (blocks < kL) { dirty = true; promised = std::max(promised, int(end + rem)); }
            else if (rem == 0) { dirty = false; promised = 0; }
            if (head) CHECK(last_exact);
            done += rows;
        }
        if (target > 0 && pos >= target) {
            if (pos == target) { CHECK(!dirty && complete()); ++snapshots; }
            target = 0;
        }
        if (want) CHECK(!dirty);
        if (!dirty) CHECK(complete());
    }
    void w() {   // one decode or tail row
        CHECK(!dirty);
        CHECK(forward(1, kL));
        ++pos;
    }
};

// The scheduler's _chunk_step + _cone_future_tokens: `chunk` while others decode, `burst` otherwise.
template<class Width>
int64_t serve(Slot& s, int L, int target, bool hints, Width&& next_width) {
    s.target = target;
    int server_target = target;
    while (s.pos < L) {
        if (L - s.pos == 1) { s.w(); break; }
        int n = std::min(int(next_width()), L - s.pos);
        if (server_target > s.pos) n = std::min(n, server_target - s.pos);
        int end = L - 1;
        if (server_target > s.pos) end = std::min(end, server_target);
        s.wc(n, hints ? std::max(0, end - (s.pos + n)) : 0, s.pos + n == L);
    }
    CHECK(s.pos == L && !s.dirty && s.complete());
    s.w();
    return s.block_rows;
}

void cone() {
    std::mt19937 rng(36);
    const auto pick = [&](int lo, int hi) { return std::uniform_int_distribution<int>(lo, hi)(rng); };
    long runs = 0, snaps = 0;
    for (const bool row : {true, false})
        for (int t = 0; t < 40000; ++t) {
            constexpr int caps[] = {512, 512, 512, 256, 500, 384, 128, 64};
            const int cap = row && pick(0, 3) == 0 ? 1024 : caps[pick(0, 7)];
            const int L = pick(0, 2) ? pick(2, 6000) : pick(6000, 34000);
            const int target = pick(0, 1) && L > 40 ? pick(16, L - 1) : 0;
            const int chunk = std::array{127, 128, 200, 256, 512, 600, 1024}[size_t(pick(0, 6))];
            const int burst = std::max(chunk, std::array{0, 512, 700, 1024, 2048}[size_t(pick(0, 4))]);
            const int style = pick(0, 3);
            Slot s{row, cap, 40000};
            serve(s, L, target, true, [&]() -> int {
                if (style == 0) return burst;
                if (style == 1) return pick(0, 1) ? chunk : burst;
                if (style == 2) return pick(row ? 1 : 127, 1100);   // Lossless takes any width
                return s.pos < L / 2 ? burst : chunk;               // a decoder arrives half-way
            });
            CHECK(s.snapshots == (target > 0));
            ++runs;
            snaps += s.snapshots;
        }
    // The unsafe rule: a 256-row chunk that counts 256-row successors, followed by 512-row ones.
    bool caught = false;
    try {
        Slot s{false, 512, 40000};
        s.min_width_rule = 256;
        serve(s, 256 + 8 * 512, 0, true, [&] { return s.pos == 0 ? 256 : 512; });
    } catch (const std::runtime_error&) { caught = true; }
    CHECK(caught);

    for (const int L : {1024, 4096, 8192, 32768})
        for (const bool row : {true, false}) {
            Slot off{row, 512, 40000}, on{row, 512, 40000};
            const double full = double(serve(off, L, 0, false, [] { return 512; }));
            const double cut = double(serve(on, L, 0, true, [] { return 512; }));
            CHECK(full == 40.0 * (L + 1) && cut <= full);
            std::printf("CONE_BLOCK_ROWS L=%d %s full/cone=%.3f\n", L, row ? "lossless" : "balanced", full / cut);
        }
    // Cancellation + WR-miss reuse regression (Astra xhigh P1): non-final WC leaves slot 0 dirty;
    // sibling slot 1 is untouched; continuing pos0>0 refuses; a WR miss resets only the abandoned
    // dirty slot so a subsequent fresh WC(pos0=0) + W decode succeeds cleanly while slot 1 stays intact.
    for (const bool row : {true, false}) {
        Slot s{row, 512, 40000};
        Slot sib{row, 512, 40000};
        sib.wc(128, 0, true);
        const int sib_pos = sib.pos;
        const bool sib_dirty = sib.dirty;
        s.wc(512, 2048, false);
        CHECK(s.pos == 512 && s.dirty && s.promised > 512 && !s.complete());
        bool cont_refused = false;
        try {
            (void)dsv41_wide_cone_future(0, s.pos, 64, s.cap, s.ctx, true, s.row_cone, s.dirty, s.promised);
        } catch (const std::invalid_argument&) { cont_refused = true; }
        CHECK(cont_refused);
        // Simulate restore_wide_slot_prefix() WR miss resetting only the abandoned dirty slot.
        if (s.dirty) { s.pos = 0; s.dirty = false; s.promised = 0; s.bad.fill(0); }
        CHECK(s.pos == 0 && !s.dirty && s.promised == 0 && s.complete());
        CHECK(sib.pos == sib_pos && sib.dirty == sib_dirty && sib.complete());
        s.wc(128, 0, true);
        CHECK(s.pos == 128 && !s.dirty && s.complete());
        s.w();
        CHECK(s.pos == 129 && !s.dirty && s.complete());
        CHECK(sib.pos == sib_pos && sib.dirty == sib_dirty && sib.complete());
    }
    std::printf("CONE_ORACLE runs=%ld snapshots=%ld min_width_rule_rejected=1 cancel_wr_miss_reset=1\n", runs, snaps);
}

// ---- 4. Balanced row cone ------------------------------------------------------------------------------------------
// Mirror of use_row_cone and balanced_mode_ && bal_row_cone_ready (pinned in sources()).
struct Mode {
    bool balanced = true, causal = true, row = true, ep6 = true, offload = false, offload_row = true, cold = false;
    bool bal_flag = bal_row_cone_enabled();
    bool lossless_row() const { return causal && row && !balanced && (ep6 || (offload_row && cold)); }
    bool bal_row() const { return balanced && bal_flag && causal && row && (!offload || (offload_row && cold)); }
    bool row_cone() const { return lossless_row() || bal_row(); }
    bool ramp(int setting = -1) const {   // use_cone_ramp256
        return b70::dsv41_speed_cone::cone_ramp256_enabled(setting, (!ep6 && lossless_row()) || bal_row());
    }
};

struct Flag {   // B70_DSV41_BAL_ROW_CONE for one scope; null = unset
    explicit Flag(const char* v) { v ? ::setenv(kName, v, 1) : ::unsetenv(kName); }
    ~Flag() { ::unsetenv(kName); }
    static constexpr const char* kName = "B70_DSV41_BAL_ROW_CONE";
};

template<class F> bool fails(F&& f) {   // a CHECK of the oracle
    try { f(); } catch (const std::invalid_argument&) { throw; } catch (const std::runtime_error&) { return true; }
    return false;
}

// Mirror of run_prefill_span for one slot: the production chunk list, then the block count of cone_blocks.
Slot span_prefill(const Mode& mode, int L, bool ramp) {
    Slot s{mode.row_cone(), 512, 1 << 20};
    const auto chunks = b70::dsv41_speed_cone::build_causal_cone_chunks(L, 512, ramp);
    for (const auto& c : chunks) {
        const int rem = L - c.end, blocks = !rem ? kL : s.row_cone ? row_blocks(rem) : std::clamp(c.blocks, kFirst, kL);
        const bool exact = s.forward(c.end - c.start, blocks);
        s.plan.push_back(blocks);
        s.pos = c.end;
        if (!rem) CHECK(exact);
    }
    CHECK(s.pos == L && s.complete());
    return s;
}

void balanced_row_cone() {
    for (const char* v : {"", "1", "00", "01", "0 ", " 0", "true", "false", "off"}) { Flag f(v); CHECK(bal_row_cone_enabled()); }
    { Flag f("0"); CHECK(!bal_row_cone_enabled()); }
    { Flag f(nullptr); CHECK(bal_row_cone_enabled()); }

    // The flag reaches no Lossless plan, and every older switch still turns the new cone off.
    for (int i = 0; i < 128; ++i) {
        const auto bit = [i](int b) { return (i >> b & 1) != 0; };
        Mode m{bit(0), bit(1), bit(2), bit(3), bit(4), bit(5), bit(6), false};
        const bool before = m.row_cone(), ramp_before = m.ramp();
        CHECK(!m.bal_row() && ramp_before == (m.ep6 || !before));
        m.bal_flag = true;
        if (!m.balanced) CHECK(m.row_cone() == before && !m.bal_row());
        else CHECK(!before && m.row_cone() == (m.causal && m.row && (!m.offload || (m.offload_row && m.cold))));
        CHECK(m.ramp() == (ramp_before && !m.bal_row()) && m.ramp(1) && !m.ramp(0));
    }

    // The 256-row tail: off by default under the Balanced row cone, back with either switch. Lossless keeps it.
    {
        constexpr const char* kRamp = "B70_DSV41_CONE_RAMP256";
        const auto ramp = [](const char* cone, bool balanced) {
            Flag f(cone);
            Mode m;
            m.balanced = balanced;
            return m.ramp(b70::dsv41_speed_cone::cone_ramp256_setting());
        };
        ::unsetenv(kRamp);
        CHECK(!ramp(nullptr, true) && !ramp("1", true) && ramp("0", true) && ramp(nullptr, false) && ramp("0", false));
        ::setenv(kRamp, "1", 1);
        CHECK(ramp(nullptr, true) && ramp("0", true) && ramp(nullptr, false));
        ::setenv(kRamp, "0", 1);
        CHECK(!ramp(nullptr, true) && !ramp("0", true) && !ramp(nullptr, false));
        ::unsetenv(kRamp);
    }

    // Chunk plans of 4096 cold rows. Off ("0"): the Wave-36 Balanced plan.
    const auto plan = [](const char* v, bool balanced) {
        Flag f(v);
        Mode m;
        m.balanced = balanced;
        Slot s{m.row_cone(), 512, 40000};
        serve(s, 4096, 0, true, [] { return 512; });
        return s.plan;
    };
    const std::vector<int> chunk_plan{34, 35, 36, 37, 38, 39, 40, 40}, row_plan{21, 21, 21, 24, 28, 32, 36, 40};
    CHECK(plan(nullptr, true) == row_plan && plan("0", true) == chunk_plan && plan("1", true) == row_plan);
    CHECK(plan(nullptr, false) == row_plan && plan("0", false) == row_plan && plan("1", false) == row_plan);

    // Balanced requests: cap 512 at most, any WC width, LCP checkpoints. serve and wc check the last row, the snapshot
    // at the checkpoint, the dirty flag and that a clean slot has complete rings.
    Flag on(nullptr);   // the default
    std::mt19937 rng(37);
    const auto pick = [&](int lo, int hi) { return std::uniform_int_distribution<int>(lo, hi)(rng); };
    long dirty_runs = 0;
    for (int t = 0; t < 20000; ++t) {
        const int cap = std::array{512, 512, 500, 384, 256, 128, 64}[size_t(pick(0, 6))];
        const int L = pick(0, 2) ? pick(2, 6000) : pick(6000, 34000);
        const int target = pick(0, 1) && L > 40 ? pick(16, L - 1) : 0;
        const int lo = pick(0, 1) ? 1 : 127, hi = pick(0, 1) ? 512 : 1100;   // 1: short WCs, which the chunk cone refuses
        Slot s{Mode{}.row_cone(), cap, 40000};
        serve(s, L, target, true, [&] { return pick(lo, hi); });
        CHECK(s.snapshots == (target > 0));
        dirty_runs += s.plan.front() < kL;
        span_prefill(Mode{}, L, pick(0, 1) != 0);
    }
    CHECK(dirty_runs > 5000);

    // Controls: one block less is too few, and a kernel that couples the rows of a chunk would break the row cone.
    const auto run = [](int late, bool coupled) {
        Slot s{true, 512, 40000};
        s.late = late;
        s.coupled = coupled;
        serve(s, 8192, 0, true, [] { return 512; });
    };
    CHECK(!fails([&] { run(0, false); }) && fails([&] { run(1, false); }) && fails([&] { run(0, true); }));

    // No pass is shortened to 127 rows under the row cone, and a short WC may use its hint.
    CHECK(dsv41_wide_cone_rows(600, 512, !Mode{}.row_cone()) == 512);
    CHECK(dsv41_wide_cone_future(9000, 512, 5, 512, 32768, false, Mode{}.row_cone(), true, 9517) == 9000);

    // Counted block rows. Not a speed measurement.
    for (const int L : {4096, 8192, 16384, 32768}) {
        const double full = 40.0 * (L + 1);
        const auto wc = [&](const char* v) {
            Flag f(v);
            Slot s{Mode{}.row_cone(), 512, 40000};
            return double(serve(s, L, 0, true, [] { return 512; }));
        };
        const auto one = [&](const char* v, bool ramp) {
            Flag f(v);
            const Slot s = span_prefill(Mode{}, L, ramp);
            return std::pair{double(s.block_rows), std::accumulate(s.plan.begin(), s.plan.end(), 0)};   // rows, visits
        };
        const double w0 = wc("0"), w1 = wc(nullptr);
        const auto [r0, v0] = one("0", true);         // rollback
        const auto [r1, v1] = one(nullptr, false);    // the default
        const auto [t1, u1] = one(nullptr, true);     // B70_DSV41_CONE_RAMP256=1
        CHECK(w1 < w0 && r1 < r0 && v1 < v0 && v1 < u1);
        const auto skipped = [&](double rows) { return 100 * (1 - rows / (40.0 * L)); };
        std::printf("BAL_ROW_CONE L=%d WC skipped %.1f%% -> %.1f%% (off/on %.3f, full/on %.3f) | slots=1 skipped %.1f%% -> %.1f%% "
                    "(off/on %.3f), CONE_RAMP256=1 %.1f%% | block visits off %d, on %d, CONE_RAMP256=1 %d\n",
                    L, 100 * (1 - w0 / full), 100 * (1 - w1 / full), w0 / w1, full / w1, skipped(r0), skipped(r1), r0 / r1,
                    skipped(t1), v0, v1, u1);
    }
}

void admission() {
    const auto f = [](int64_t future, int pos0, int M, bool want = false, bool row = false, bool dirty = false,
                      int promised = 0, int cap = 512) {
        return dsv41_wide_cone_future(future, pos0, M, cap, 32768, want, row, dirty, promised);
    };
    CHECK(f(0, 0, 512) == 0 && f(-5, 0, 512) == 0 && f(9000, 0, 512) == 9000);
    CHECK(f(9000, 0, 512, true) == 0);                      // logits end the prompt
    CHECK(f(1 << 30, 512, 512) == 32768 - 1024);            // context bound
    CHECK(f(9000, 0, 126) == 0 && f(9000, 0, 126, false, true) == 9000 && f(9000, 0, 127) == 9000);
    CHECK(f(9000, 0, 512, false, false, false, 0, 128) == 0);
    CHECK(throws([&] { f(9000, 512, 126, false, false, true, 9512); }));
    CHECK(throws([&] { f(0, 512, 512, false, true, true, 9000); }));    // old 5-field WC in the middle
    CHECK(throws([&] { f(0, 512, 512, true, true, true, 9000); }));     // logits before the promised end
    CHECK(f(0, 8488, 512, true, true, true, 9000) == 0);
    // LCP: rem ends at the checkpoint, 0 on it, and past it the prompt end counts again.
    CHECK(dsv41_wide_cone_rem(9000, 512, 0) == 8488 && dsv41_wide_cone_rem(9000, 512, 2000) == 1488);
    CHECK(dsv41_wide_cone_rem(9000, 2000, 2000) == 0 && dsv41_wide_cone_rem(9000, 2001, 2000) == 6999);
    CHECK(dsv41_wide_cone_rem(512, 512, 0) == 0);
    CHECK(dsv41_wide_cone_rows(600, 512, true) == 473 && dsv41_wide_cone_rows(600, 512, false) == 512);
    CHECK(dsv41_wide_cone_rows(639, 512, true) == 512 && dsv41_wide_cone_rows(512, 512, true) == 512);

    ::unsetenv("B70_DSV41_WIDE_CONE");
    CHECK(wide_cone_enabled());
    for (const char* v : {"", "1", "00", "off", "false"}) { ::setenv("B70_DSV41_WIDE_CONE", v, 1); CHECK(wide_cone_enabled()); }
    ::setenv("B70_DSV41_WIDE_CONE", "0", 1);
    CHECK(!wide_cone_enabled());
    ::unsetenv("B70_DSV41_WIDE_CONE");
}

// ---- 3. source pins ------------------------------------------------------------------------------------------------
std::string squeeze(std::string s) {
    std::erase_if(s, [](unsigned char c) { return std::isspace(c); });
    return s;
}
std::string source(const char* name) {
    std::ifstream in(std::filesystem::path(__FILE__).parent_path().parent_path() / name);
    if (!in) throw std::runtime_error(std::string("missing source file ") + name);
    return squeeze({std::istreambuf_iterator<char>{in}, {}});
}
void sources() {
    const std::string graph = source("src/models/deepseek41_graph.hpp");
    const auto body = [&](const char* begin, const char* end) {
        const size_t a = graph.find(squeeze(begin));
        CHECK(a != graph.npos);
        const size_t b = graph.find(squeeze(end), a);
        CHECK(b != graph.npos);
        return graph.substr(a, b - a);
    };
    const auto has = [](const std::string& s, const char* text) { return s.find(squeeze(text)) != s.npos; };
    // The copied block counts.
    CHECK(has(graph, "const int64_t g = (int64_t(kSwa) - 1 + width - 1) / width; const int64_t future = (rem + width - 1) / width;"
                     "const int64_t steps = (future + g - 1) / g;"
                     "return int(std::clamp<int64_t>(int64_t(kLayers) + 1 - steps, int64_t(kCandSource) + 1, kLayers));"));
    CHECK(has(graph, "const int64_t steps = 1 + (rem - 1) / (kSwa - 1);"));
    CHECK(has(graph, "const int n_blocks = wide_step_active_ ? kLayers : cone_blocks(M, head_rows, verify);"));

    // Wave-37. The Lossless selector has its old text; the new one comes after it and before the chunk plan.
    CHECK(has(graph, "bool bal_row_cone_ = dsv41_graph_detail::bal_row_cone_enabled();"));
    CHECK(has(graph, "bool use_row_cone() const noexcept {"
                     "if (!causal_cone_prefill_ || !row_cone_prefill_ || balanced_mode_ || !row_invariant) return false;"
                     "return ep6_fast_ || (offload_row_cone_ && cold_offload()); }"));
    CHECK(has(graph, "return bal_row_cone_ && causal_cone_prefill_ && row_cone_prefill_ &&"
                     "(!offload_active_ || (offload_row_cone_ && cold_offload())); }"));
    CHECK(has(graph, "if (use_row_cone()) return row_cone_blocks(prefill_future_tokens_);"
                     "if (balanced_mode_ && bal_row_cone_ready()) return row_cone_blocks(prefill_future_tokens_);"
                     "if (cone_planned_blocks_ > 0) return std::clamp(cone_planned_blocks_, kCandSource + 1, kLayers);"
                     "return causal_cone_blocks(prefill_future_tokens_, cone_width_);"));
    CHECK(has(graph, "bal_row_cone=%d") && has(graph, "int(use_cone_ramp256()), int(causal_cone_prefill_),"
                     "int(use_row_cone()), int(balanced_mode_ && bal_row_cone_ready()),"));
    CHECK(has(graph, "return dsv41_speed_cone::cone_ramp256_enabled(cone_ramp256_setting_,"
                     "(!ep6_fast_ && use_row_cone()) || (balanced_mode_ && bal_row_cone_ready())); }"));
    CHECK(!has(body("HostCacheKey hc_key()", "return k;"), "bal_row_cone"));
    // Stale rows are finite: a slot starts on zeroed or restored rings. A WR miss resets an abandoned dirty slot
    // (cancelled wide prefill) instead of throwing and aborting sibling active requests.
    CHECK(has(body("void reset_single_slot(", "void reset_slot_for_restore("), "slot_windows_[slot][b.il].reset(q);"));
    const std::string wr = body("bool restore_wide_slot_prefix(", "int32_t prefill_slot_chunk(");
    const size_t wr_pos = wr.find("}elseif(slot_cone_dirty_[slot]){");
    CHECK(wr_pos != std::string::npos);
    const std::string wr_branch = wr.substr(wr_pos, wr.find('}', wr_pos + 1) - wr_pos + 1);
    CHECK(wr_branch.find("state_valid=false;reset_single_slot(slot);state_valid=true;}") != std::string::npos &&
          wr_branch.find("logic_error") == std::string::npos && wr_branch.find("throw(") == std::string::npos &&
          wr_branch.find("throwstd") == std::string::npos);
    CHECK(has(source("include/kernels/attention/xe2_dsv41_attn.hpp"), "q.memset(ring_f16, 0, vram_bytes);"));

    const std::string wc = body("int32_t prefill_slot_chunk(", "void forward_wide_batch(");
    CHECK(has(wc, "const bool row_cone = use_row_cone() || (balanced_mode_ && bal_row_cone_ready());"));
    for (const char* text : {
             "const int hint = std::exchange(prefill_future_tokens_, 0);",
             "wide_cone_ && causal_cone_prefill_ ? hint : 0, pos0, M, effective_prefill_chunk(), max_ctx, compute_logits,"
             "row_cone, pos0 != 0 && slot_cone_dirty_[slot], slot_cone_end_[slot]);",
             "const int rows = dsv41_wide_cone_rows(M - done, cap, future > 0 && !row_cone);",
             "const int64_t rem = dsv41_wide_cone_rem(int64_t(pos0) + M + future, end, slot_lcp_target_[slot]);",
             "const bool cone = future > 0 && rem > 0;", "cone_width_ = cone ? rows : 0;",
             "cone_planned_blocks_ = cone ? causal_cone_blocks(rem, cap) : 0;",
             "prefill_future_tokens_ = cone ? int(rem) : 0;",
             "if (cone_skipped_blocks_ != skipped) { slot_cone_dirty_[slot] = 1;"
             "slot_cone_end_[slot] = std::max(slot_cone_end_[slot], int(end + rem));"
             "} else if (rem == 0) { slot_cone_dirty_[slot] = 0; slot_cone_end_[slot] = 0; }"})
        CHECK(has(wc, text));
    CHECK(wc.find("dsv41_wide_cone_future(") < wc.find("state_valid=false"));   // refused before any state change

    CHECK(has(body("void clear_slot_history(int slot)", "void clear_slot_lcp("), "slot_cone_dirty_[slot] = 0;"));
    CHECK(has(body("void reset_single_slot(", "void reset_slot_for_restore("), "clear_slot_history(slot);"));
    CHECK(has(body("void reset_slot_for_restore(", "void clear_all_caches("), "else clear_slot_history(slot);"));
    const std::string w = body("void forward_wide_batch_masked(", "void reset() override");
    CHECK(has(w, "if (pos_arr[m] != 0 && slot_cone_dirty_[slots[m]]) throw std::invalid_argument("));
    CHECK(w.find("slot_cone_dirty_") < w.find("reset_single_slot("));
    CHECK(has(body("bool dsv41_save_slot_snapshot(", "bool save_snapshot_impl("),
              "if (slot_cone_dirty_[slot]) throw std::logic_error("));

    const std::string engine = source("tools/b70_engine.cpp");
    CHECK(has(engine, "!env_is_zero(\"B70_DSV41_WIDE_CONE\")") && has(engine, "wide_cone=%d"));
    CHECK(has(engine, "(fields.size() != 5 && fields.size() != 6)"));
    CHECK(has(engine, "if (wide_cone_ok) eng.graph->set_prefill_future_tokens(future);"));
    // Every collector of wide spans compares them before it returns to a launcher.
    const std::string attn = source("include/kernels/attention/xe2_dsv41_wide_attn.hpp");
    CHECK(has(attn, "buffers.add({topk, size_t(extent)}, false); buffers.check(); return rows;"));
    CHECK(has(attn, "buffers.add({iw, p.total ? size_t(M) * kIdxHeads : 0}, false); buffers.check(); return p;"));
}
} // namespace

int main(int argc, char** argv) try {
    if (argc > 1 && !std::strcmp(argv[1], "--bench")) { bench(); return 0; }
    buffers();
    admission();
    cone();
    balanced_row_cone();
    sources();
    std::printf("W36_DSV41_WIDE_CONE_CPU_PASS checks=%ld\n", checks);
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "W36_DSV41_WIDE_CONE_CPU_FAIL %s\n", e.what());
    return 1;
}
