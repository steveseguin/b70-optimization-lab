// Wave-36 (#641) host checks: the causal cone of WC slot prefills, and the sorted overlap check of the wide launchers.
// Pure host C++ (no SYCL, no GPU). Run from any directory:
//   g++ -std=c++20 -O2 -fsanitize=address,undefined -DB70_SHARED_HOST_ONLY <engine -I list>
//       arcane/tests/test_w36_dsv41_wide_cone_cpu.cpp -o t && ./t        (./t --bench times Buffers; build without ASan)
// 1. Buffers::add + check against the previous all-pairs rule.
// 2. The production helpers dsv41_wide_cone_* driven by a mirror of prefill_slot_chunk over a 40-block oracle that
//    tracks which window rows are exact, for random chunk schedules, LCP checkpoints and one-token W tails.
// 3. Source pins that tie the mirror to deepseek41_graph.hpp, b70_engine.cpp and universal_server.py.
#include "../include/kernels/attention/xe2_dsv41_wide_attn.hpp"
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
// unwritten row of block b's ring (0 = none). Coupled (Balanced): one inexact row spoils its whole chunk.
struct Slot {
    bool row_cone;
    int cap, ctx;
    int pos = 0, target = 0, promised = 0;
    bool dirty = false;
    std::array<int, kL> bad{};
    int64_t block_rows = 0;
    int snapshots = 0, min_width_rule = 0;   // > 0: the unsafe rule "count chunks of min(M, this) rows"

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
            if (!row_cone && x > pos) x = pos + M + kRing;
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
            const int blocks = !cone ? kL : row_cone ? row_blocks(rem) : causal_blocks(rem, width);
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
    std::printf("CONE_ORACLE runs=%ld snapshots=%ld min_width_rule_rejected=1\n", runs, snaps);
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

    const std::string wc = body("int32_t prefill_slot_chunk(", "void forward_wide_batch(");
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
    sources();
    std::printf("W36_DSV41_WIDE_CONE_CPU_PASS checks=%ld\n", checks);
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "W36_DSV41_WIDE_CONE_CPU_FAIL %s\n", e.what());
    return 1;
}
