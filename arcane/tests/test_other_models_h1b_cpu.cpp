// Wave-H1B: host-only tests for wide_prefix (serve `WR`) and park (serve `PARK`/`UNPARK`) in
// other_models_wide_cache_api.hpp. No SYCL, no GPU, no model file.
//
//   g++ -std=c++20 -O2 -Wall -Wextra -fsanitize=address,undefined -Iarcane/include -Iarcane/include/runtime -Iarcane/src/models
//       arcane/tests/test_other_models_h1b_cpu.cpp -o /tmp/h1b_kimi_test/test_other_models_h1b_cpu
#include "other_models_wide_cache_api.hpp"

#include <deque>
#include <filesystem>
#include <fstream>
#include <string_view>

#ifdef _WIN32
#include <process.h>
#define getpid _getpid
#else
#include <unistd.h>
#endif

namespace {
namespace wp = b70::wide_prefix;
namespace pk = b70::park;
namespace fs = std::filesystem;

int checks = 0, failures = 0;
#define CHECK(x)                                                         \
    do {                                                                 \
        ++checks;                                                        \
        if (!(x)) {                                                      \
            ++failures;                                                  \
            std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #x);    \
        }                                                                \
    } while (0)

template <class E, class F>
bool throws(F&& f) {
    try {
        f();
    } catch (const E&) {
        return true;
    } catch (...) {
        return false;
    }
    return false;
}

template <class F>
bool throws_runtime_with(F&& f, std::string_view needle) {
    try {
        f();
    } catch (const std::runtime_error& e) {
        return std::string_view(e.what()).find(needle) != std::string_view::npos;
    } catch (...) {
        return false;
    }
    return false;
}

std::vector<int32_t> seq(int first, int n) {
    std::vector<int32_t> v;
    v.reserve(static_cast<size_t>(n > 0 ? n : 0));
    for (int i = 0; i < n; ++i) v.push_back(first + i);
    return v;
}

void test_slot_state() {
    using wp::SlotState;
    const int32_t a[] = {10, 20, 30, 40};
    const int32_t b[] = {50, 60, 70};

    SlotState st;
    CHECK(st.ok && st.ids.empty() && st.lcp_target == 0 && st.lcp_saved == 0 && !st.lcp_armed);
    CHECK(!st.holds(0) && !st.holds(-1) && !st.holds(1));

    st.write(0, a, 4);
    CHECK(st.ok && st.ids == std::vector<int32_t>({10, 20, 30, 40}));
    CHECK(st.holds(1) && st.holds(3) && st.holds(4) && !st.holds(5) && !st.holds(0));

    // Append at pos == size.
    st.write(4, b, 2);
    CHECK(st.ok && st.ids == std::vector<int32_t>({10, 20, 30, 40, 50, 60}));

    // Rewind/truncate write in the middle drops everything after pos.
    st.lcp_target = 99;   // write() does not touch lcp bookkeeping itself
    st.write(2, b, 3);
    CHECK(st.ok && st.ids == std::vector<int32_t>({10, 20, 50, 60, 70}));
    CHECK(st.lcp_target == 99);

    // Append past the end without overwriting existing prefix.
    st.write(5, a, 1);
    CHECK(st.ids == std::vector<int32_t>({10, 20, 50, 60, 70, 10}));

    // Truncate to zero via pos == 0, n == 0.
    st.write(0, a, 0);
    CHECK(st.ok && st.ids.empty());

    // Negative pos -> forget(), and pos > size -> forget().
    st.write(0, a, 3);
    st.write(-1, b, 1);
    CHECK(!st.ok && st.ids.empty() && !st.holds(1));
    st.write(0, a, 3);
    st.write(4, b, 1);
    CHECK(!st.ok && st.ids.empty());

    // Negative n at pos == 0 still ends forgotten (ok reset then forget()).
    st.write(0, a, 3);
    st.write(0, b, -1);
    CHECK(!st.ok && st.ids.empty());
    st.write(0, a, 2);
    st.write(2, b, -2);
    CHECK(!st.ok && st.ids.empty());

    // While !ok, non-zero-pos writes are ignored until a pos == 0 restart.
    st.write(1, b, 2);
    CHECK(!st.ok && st.ids.empty());
    st.write(0, b, 3);
    CHECK(st.ok && st.ids == std::vector<int32_t>({50, 60, 70}));

    // copy_from(): valid, self, invalid src, out-of-range n, n == 0.
    SlotState dst;
    dst.lcp_target = 12;
    dst.lcp_saved = 34;
    dst.lcp_armed = true;
    dst.copy_from(st, 2);
    CHECK(dst.ok && dst.ids == std::vector<int32_t>({50, 60}));
    CHECK(dst.lcp_target == 0 && dst.lcp_saved == 0 && !dst.lcp_armed);
    CHECK(st.ids == std::vector<int32_t>({50, 60, 70}));

    dst.write(0, a, 4);
    dst.copy_from(dst, 3);
    CHECK(dst.ok && dst.ids == std::vector<int32_t>({10, 20, 30}));

    dst.lcp_target = 5;
    dst.lcp_armed = true;
    dst.copy_from(st, 4);   // n > src.ids.size()
    CHECK(!dst.ok && dst.ids.empty() && dst.lcp_target == 0 && !dst.lcp_armed);

    dst.copy_from(st, -1);
    CHECK(!dst.ok && dst.ids.empty());

    dst.ok = true;
    dst.copy_from(st, 0);   // holds(0) is false
    CHECK(!dst.ok && dst.ids.empty());

    SlotState bad_src;
    bad_src.forget();
    dst.ok = true;
    dst.lcp_saved = 9;
    dst.copy_from(bad_src, 1);
    CHECK(!dst.ok && dst.ids.empty() && dst.lcp_saved == 0);

    // forget(), clear_lcp(), reset(), holds() with !ok.
    dst.ids = {1, 2, 3};
    dst.ok = false;
    dst.lcp_target = 7;
    dst.lcp_saved = 8;
    dst.lcp_armed = true;
    CHECK(!dst.holds(1) && !dst.holds(3));
    dst.clear_lcp();
    CHECK(dst.lcp_target == 0 && dst.lcp_saved == 0 && !dst.lcp_armed && !dst.ok && dst.ids.size() == 3);
    dst.reset();
    CHECK(dst.ok && dst.ids.empty() && dst.lcp_target == 0 && dst.lcp_saved == 0 && !dst.lcp_armed);
}

void test_lcp_target_and_clear_lcp_on_pos0() {
    constexpr size_t G = wp::kMinGainTokens;
    static_assert(G == 64);
    CHECK(!wp::lcp_target(200, 100, 500, 10, 0, 1024, false));

    // n < 2, ctx < 2 (even when positive hints are given).
    for (int n : {-1, 0, 1}) CHECK(wp::lcp_target(100, 0, n, 0, 300, 1024, true) == 0);
    for (int ctx : {-1, 0, 1}) CHECK(wp::lcp_target(100, 0, 500, 0, 300, ctx, true) == 0);

    // Minimum vs restored + kMinGainTokens lower clamping.
    const size_t lo = std::max(size_t(150), size_t(100) + G);   // 164
    CHECK(lo == 164);
    CHECK(wp::lcp_target(lo - 1, 100, 500, 150, 0, 1024, true) == 0);
    CHECK(wp::lcp_target(lo, 100, 500, 150, 0, 1024, true) == static_cast<int>(lo));
    CHECK(wp::lcp_target(120, 0, 500, 150, 0, 1024, true) == 0);   // minimum alone > planned
    CHECK(wp::lcp_target(150, 0, 500, 150, 0, 1024, true) == 150);

    // hi = min(n, ctx) - 1: one row must remain for WC; ctx may be the tighter bound.
    CHECK(wp::lcp_target(499, 0, 500, 0, 0, 1024, true) == 499);
    CHECK(wp::lcp_target(500, 0, 500, 0, 0, 1024, true) == 0);
    CHECK(wp::lcp_target(300, 0, 1000, 0, 0, 301, true) == 300);
    CHECK(wp::lcp_target(301, 0, 1000, 0, 0, 301, true) == 0);

    // hi < lo returns 0 even with a hint (checked before hint handling).
    const size_t hi = 499;
    const size_t restored_over = hi + 1 - G;   // restored + G == 500 > hi
    CHECK(restored_over + G > hi);
    CHECK(wp::lcp_target(499, restored_over, 500, 0, 0, 1024, true) == 0);
    CHECK(wp::lcp_target(499, restored_over, 500, 0, 490, 1024, true) == 0);
    CHECK(wp::lcp_target(499, 0, 500, 600, 490, 1024, true) == 0);

    // lo == hi exact boundary.
    const size_t r_eq = hi - G;
    CHECK(r_eq + G == hi);
    CHECK(wp::lcp_target(hi, r_eq, 500, 0, 0, 1024, true) == static_cast<int>(hi));
    CHECK(wp::lcp_target(hi - 1, r_eq, 500, 0, 0, 1024, true) == 0);
    CHECK(wp::lcp_target(hi - 1, r_eq, 500, 0, static_cast<int>(hi), 1024, true) == static_cast<int>(hi));

    // Hint handling: only hint > 0 lifts planned, clamped into [lo, hi]; never lowers planned.
    CHECK(wp::lcp_target(0, 100, 500, 10, 10, 1024, true) == 164);          // hint < lo clamps to lo
    CHECK(wp::lcp_target(200, 100, 500, 10, 9999, 1024, true) == 499);      // hint > hi clamps to hi
    CHECK(wp::lcp_target(180, 100, 500, 10, 250, 1024, true) == 250);       // hint inside lifts planned
    CHECK(wp::lcp_target(300, 100, 500, 10, 200, 1024, true) == 300);       // smaller hint keeps planned
    CHECK(wp::lcp_target(180, 100, 500, 10, 0, 1024, true) == 180);         // hint == 0 ignored
    CHECK(wp::lcp_target(180, 100, 500, 10, -50, 1024, true) == 180);       // hint < 0 ignored
    CHECK(wp::lcp_target(600, 100, 500, 10, 0, 1024, true) == 0);           // planned > hi without hint

    CHECK(wp::clear_lcp_on_pos0(false, 0));
    CHECK(wp::clear_lcp_on_pos0(false, 50));
    CHECK(!wp::clear_lcp_on_pos0(true, 0));
    CHECK(wp::clear_lcp_on_pos0(true, 1));
    CHECK(wp::clear_lcp_on_pos0(true, 4096));
}

// Minimal mock cache/key for shared_prefix(), with its own Key type.
struct MiniKey {
    int family = 0;
};
struct MiniEntry {
    std::vector<int32_t> tokens;
};
struct MiniCache {
    std::vector<MiniEntry> entries;
    int calls = 0;
    size_t last_n = 0;
    bool last_touch = true;
    bool last_allow_exact = false;
    MiniKey last_key{};

    const MiniEntry* find_longest_prefix(const MiniKey& key, const int32_t* toks, size_t n, bool touch, bool allow_exact) {
        ++calls;
        last_n = n;
        last_touch = touch;
        last_allow_exact = allow_exact;
        last_key = key;
        const MiniEntry* best = nullptr;
        for (const auto& e : entries) {
            if (e.tokens.size() > n || !std::equal(e.tokens.begin(), e.tokens.end(), toks)) continue;
            if (!best || e.tokens.size() > best->tokens.size()) best = &e;
        }
        return best;
    }
};

void test_shared_prefix() {
    MiniCache cache;
    const MiniKey key{7};
    cache.entries.push_back({{1, 2, 3}});
    cache.entries.push_back({{1, 2, 3, 4}});

    const std::vector<int32_t> empty;
    const std::vector<int32_t> one = {1};
    CHECK(wp::shared_prefix(cache, key, empty) == 0);
    CHECK(wp::shared_prefix(cache, key, one) == 0);
    CHECK(cache.calls == 0);   // never queried for fewer than 2 tokens

    // The whole prompt is excluded: a saved entry of the full prompt must not win over its prefix.
    const std::vector<int32_t> prompt = {1, 2, 3, 4, 5};
    CHECK(wp::shared_prefix(cache, key, prompt) == 4);
    CHECK(cache.calls == 1 && cache.last_n == prompt.size() - 1);
    CHECK(!cache.last_touch && cache.last_allow_exact);
    CHECK(cache.last_key.family == key.family);

    const std::vector<int32_t> exact_saved = {1, 2, 3, 4};
    CHECK(wp::shared_prefix(cache, key, exact_saved) == 3);   // excludes itself, finds {1,2,3}

    const std::vector<int32_t> other = {9, 8, 7};
    CHECK(wp::shared_prefix(cache, key, other) == 0);
    CHECK(cache.calls == 3);
}

// Mock graph for the wide_prefix drivers (restore, begin_chunk, end_chunk, save_slot).
struct MockEntry {
    uint64_t key = 0;
    std::vector<int32_t> tokens;
};

struct MockCache {
    size_t min_tokens_ = 16;
    std::deque<MockEntry> entries;   // stable addresses across push_back
    int find_calls = 0;
    uint64_t last_key = 0;
    size_t last_n = 0;
    bool last_touch = false;
    bool last_allow_exact = false;

    size_t min_tokens() const noexcept { return min_tokens_; }

    const MockEntry* find_longest_prefix(uint64_t key, const int32_t* tokens, size_t n, bool touch, bool allow_exact) {
        ++find_calls;
        last_key = key;
        last_n = n;
        last_touch = touch;
        last_allow_exact = allow_exact;
        const MockEntry* best = nullptr;
        for (const auto& e : entries) {
            if (e.key != key || e.tokens.size() > n || !std::equal(e.tokens.begin(), e.tokens.end(), tokens)) continue;
            if (!best || e.tokens.size() > best->tokens.size()) best = &e;
        }
        return best;
    }
};

struct MockHc {
    MockCache cache;
    bool active_ = true;
    int active_calls = 0;
    size_t last_wide_slots = 0;

    bool active(size_t wide_slots) noexcept {
        ++active_calls;
        last_wide_slots = wide_slots;
        return active_;
    }
};

struct MockLcp {
    size_t plan_result = 0;
    int plan_calls = 0;
    size_t last_n = 0, last_restored = 0, last_minimum = 0;
    bool last_lcp_on = false;
    int record_calls = 0;
    size_t last_record_n = 0;
    bool throw_bad_alloc_on_record = false;

    size_t plan_checkpoint(const int32_t*, size_t n, size_t restored, size_t minimum, bool lcp_on) {
        ++plan_calls;
        last_n = n;
        last_restored = restored;
        last_minimum = minimum;
        last_lcp_on = lcp_on;
        return plan_result;
    }
    void record(const int32_t*, size_t n) {
        ++record_calls;
        last_record_n = n;
        if (throw_bad_alloc_on_record) throw std::bad_alloc();
    }
};

struct MockGraph {
    MockHc hc;
    uint64_t key = 42;
    size_t wide_slots = 4;
    int max_ctx = 1024;
    std::vector<wp::SlotState> slot_prefix_;
    MockLcp prefix_lcp_;

    std::vector<int> rows_by_slot;
    std::vector<std::vector<int32_t>> loaded_ids;
    int load_calls = 0;
    int last_load_slot = -1;
    bool throw_on_load = false;
    bool corrupt_hit = false;
    int checked_calls = 0;

    bool save_ok = true;
    int save_calls = 0;
    int last_save_slot = -1;
    std::vector<int32_t> last_save_ids;
    int32_t last_save_next = 0;
    size_t last_save_protect = 0;

    explicit MockGraph(int slots = 2)
        : slot_prefix_(static_cast<size_t>(slots)), rows_by_slot(static_cast<size_t>(slots), 0),
          loaded_ids(static_cast<size_t>(slots)) {}

    uint64_t hc_key() const noexcept { return key; }
    size_t hc_wide_slots() const noexcept { return wide_slots; }
    int hc_max_ctx() const noexcept { return max_ctx; }
    int slot_rows(int slot) const noexcept { return rows_by_slot[static_cast<size_t>(slot)]; }

    const MockEntry* checked_hc_hit(const MockEntry* hit) noexcept {
        ++checked_calls;
        return corrupt_hit ? nullptr : hit;
    }

    void load_slot_snapshot(int slot, const MockEntry& e) {
        ++load_calls;
        last_load_slot = slot;
        const auto i = static_cast<size_t>(slot);
        if (throw_on_load) {
            loaded_ids[i].clear();
            rows_by_slot[i] = 0;
            throw std::runtime_error("mock load_slot_snapshot failure");
        }
        loaded_ids[i] = e.tokens;
        rows_by_slot[i] = static_cast<int>(e.tokens.size());
    }

    bool save_slot_rows(int slot, const std::vector<int32_t>& ids, int32_t next_tok, size_t protect) {
        ++save_calls;
        last_save_slot = slot;
        last_save_ids = ids;
        last_save_next = next_tok;
        last_save_protect = protect;
        return save_ok;
    }
};

void test_save_slot_and_shared_drivers() {
    MockGraph g(2);
    const std::vector<int32_t> prompt = seq(1, 30);
    for (size_t i = 0; i < prompt.size(); ++i) CHECK(prompt[i] == static_cast<int32_t>(i + 1));

    // Direct save_slot() guards.
    auto& st = g.slot_prefix_[0];
    st.write(0, prompt.data(), 20);
    g.rows_by_slot[0] = 20;
    CHECK(wp::save_slot(g, 0, 77, 5));
    CHECK(g.save_calls == 1 && g.last_save_slot == 0 && g.last_save_ids == st.ids && g.last_save_next == 77 &&
          g.last_save_protect == 5);

    g.rows_by_slot[0] = 19;   // ids.size() != rows
    CHECK(!wp::save_slot(g, 0, 77, 5) && g.save_calls == 1);
    g.rows_by_slot[0] = 21;   // rows > ids.size() (also !holds)
    CHECK(!wp::save_slot(g, 0, 77, 5) && g.save_calls == 1);
    g.rows_by_slot[0] = 0;
    CHECK(!wp::save_slot(g, 0, 77, 5) && g.save_calls == 1);
    g.rows_by_slot[0] = -1;
    CHECK(!wp::save_slot(g, 0, 77, 5) && g.save_calls == 1);
    st.forget();
    g.rows_by_slot[0] = 20;
    CHECK(!wp::save_slot(g, 0, 77, 5) && g.save_calls == 1);

    st.ok = true;
    st.ids = prompt;   // 30 ids
    g.rows_by_slot[0] = 30;
    g.save_ok = false;
    CHECK(!wp::save_slot(g, 0, 9, 0) && g.save_calls == 2);   // reaches save_slot_rows, propagates its false
    g.save_ok = true;

    // end_chunk() scored save uses shared_prefix() protection and hc.active(hc_wide_slots()).
    // Cache holds prefix of length 12 of the 30-token slot contents.
    g.hc.cache.entries.push_back({g.key, seq(1, 12)});
    g.hc.cache.entries.push_back({g.key + 1, seq(1, 18)});   // different key must be ignored
    st.reset();
    st.lcp_target = 25;
    st.lcp_saved = 4;
    st.lcp_armed = true;
    g.rows_by_slot[0] = 25;   // 0 + 25
    g.hc.active_calls = 0;
    const int saves_before = g.save_calls;
    wp::end_chunk(g, 0, 0, prompt.data(), 25, /*scored=*/true, /*next_tok=*/1234);
    CHECK(g.save_calls == saves_before + 1);
    CHECK(g.last_save_ids.size() == 25 && g.last_save_next == 1234 && g.last_save_protect == 12);
    CHECK(g.hc.active_calls == 1 && g.hc.last_wide_slots == g.wide_slots);
    CHECK(st.lcp_target == 0 && st.lcp_saved == 0 && !st.lcp_armed);

    // hc.active() false -> no scored save, but lcp state still cleared.
    g.hc.active_ = false;
    st.lcp_target = 40;
    st.lcp_armed = true;
    g.rows_by_slot[0] = 30;
    wp::end_chunk(g, 0, 25, prompt.data() + 25, 5, /*scored=*/true, /*next_tok=*/9);
    CHECK(g.save_calls == saves_before + 1 && st.ids == prompt);
    CHECK(st.lcp_target == 0 && st.lcp_saved == 0 && !st.lcp_armed);
    g.hc.active_ = true;

    // Scored end_chunk() that also crosses lcp_target: the checkpoint branch never saves when scored,
    // and clear_lcp() clears everything afterwards.
    st.reset();
    st.lcp_target = 20;
    st.lcp_saved = 3;
    g.rows_by_slot[0] = 22;
    const int saves_before_scored_cross = g.save_calls;
    wp::end_chunk(g, 0, 0, prompt.data(), 22, /*scored=*/true, /*next_tok=*/55);
    CHECK(g.save_calls == saves_before_scored_cross + 1);   // only the scored save
    CHECK(g.last_save_next == 55 && st.lcp_target == 0 && st.lcp_saved == 0 && !st.lcp_armed);
}

void test_restore_and_chunk_drivers() {
    const std::vector<int32_t> base = seq(100, 40);    // 40 saved tokens
    std::vector<int32_t> prompt = seq(100, 60);       // first 40 match base, plus 20 more
    // Give prompt extra distinct tokens after position 40 so it is not a pure extension by zeros.
    for (int i = 40; i < 60; ++i) prompt[i] = 500 + i;

    MockGraph g(2);
    g.hc.cache.min_tokens_ = 16;
    g.hc.cache.entries.push_back({g.key, base});
    g.prefix_lcp_.plan_result = 100;

    // 1) Hit: loads snapshot, restores rows, arms lcp bookkeeping, records prompt for tracker.
    int out_restored = -1, out_target = -1;
    wp::restore(g, 0, prompt.data(), static_cast<int>(prompt.size()), /*lcp_hint=*/0, /*lcp_on=*/true, out_restored, out_target);
    CHECK(out_restored == 40);
    // lo = max(16, 40+64) = 104, hi = min(60, 1024)-1 = 59 -> lo > hi -> 0! Adjust expectation below by choosing larger n.
    CHECK(out_target == 0);
    CHECK(g.slot_prefix_[0].ok && g.slot_prefix_[0].ids == base);
    CHECK(g.slot_prefix_[0].lcp_target == 0 && g.slot_prefix_[0].lcp_saved == 40 && g.slot_prefix_[0].lcp_armed);
    CHECK(g.load_calls == 1 && g.last_load_slot == 0 && g.loaded_ids[0] == base && g.rows_by_slot[0] == 40);
    CHECK(g.checked_calls == 1);
    CHECK(g.hc.cache.last_n == prompt.size() - 1 && g.hc.cache.last_touch && g.hc.cache.last_allow_exact);
    CHECK(g.prefix_lcp_.plan_calls == 1 && g.prefix_lcp_.last_n == prompt.size() &&
          g.prefix_lcp_.last_restored == 40 && g.prefix_lcp_.last_minimum == 16 && g.prefix_lcp_.last_lcp_on);
    CHECK(g.prefix_lcp_.record_calls == 1 && g.prefix_lcp_.last_record_n == prompt.size());

    // Longer prompt so the hit leaves enough room above lo = 104 for a non-zero lcp_target.
    std::vector<int32_t> long_prompt = seq(100, 40);
    const auto tail = seq(900, 200);
    long_prompt.insert(long_prompt.end(), tail.begin(), tail.end());   // n = 240
    g.prefix_lcp_.plan_result = 150;
    out_restored = out_target = -1;
    wp::restore(g, 0, long_prompt.data(), static_cast<int>(long_prompt.size()), /*lcp_hint=*/0, /*lcp_on=*/true,
                out_restored, out_target);
    CHECK(out_restored == 40 && out_target == 150);
    CHECK(g.slot_prefix_[0].lcp_target == 150 && g.slot_prefix_[0].lcp_saved == 40 && g.slot_prefix_[0].lcp_armed);

    // lcp_hint lifts planned inside [lo, hi]; hint outside hi clamps to hi.
    wp::restore(g, 0, long_prompt.data(), static_cast<int>(long_prompt.size()), /*lcp_hint=*/180, true, out_restored, out_target);
    CHECK(out_target == 180);
    wp::restore(g, 0, long_prompt.data(), static_cast<int>(long_prompt.size()), /*lcp_hint=*/5000, true, out_restored, out_target);
    CHECK(out_target == static_cast<int>(long_prompt.size()) - 1);

    // begin_chunk() after a WR that restored rows at pos0 == 0 clears lcp; at pos0 > 0 it keeps lcp_target.
    wp::begin_chunk(g, 0, 0);
    CHECK(g.slot_prefix_[0].lcp_target == 0 && !g.slot_prefix_[0].lcp_armed);

    wp::restore(g, 0, long_prompt.data(), static_cast<int>(long_prompt.size()), 0, true, out_restored, out_target);
    CHECK(g.slot_prefix_[0].lcp_target > 0);
    wp::begin_chunk(g, 0, 0);
    CHECK(g.slot_prefix_[0].lcp_target == 0);

    // 2) Miss: slot ids are not written by restore, lcp_saved becomes 0 and armed=true, so begin_chunk(0) keeps target.
    MockGraph miss_g(1);
    miss_g.hc.cache.min_tokens_ = 8;
    miss_g.prefix_lcp_.plan_result = 128;
    miss_g.slot_prefix_[0].write(0, base.data(), 10);
    out_restored = out_target = -1;
    wp::restore(miss_g, 0, long_prompt.data(), static_cast<int>(long_prompt.size()), 0, true, out_restored, out_target);
    CHECK(out_restored == 0 && out_target == 128);
    CHECK(miss_g.load_calls == 0 && miss_g.checked_calls == 1);
    CHECK(miss_g.slot_prefix_[0].ids == std::vector<int32_t>(base.begin(), base.begin() + 10));
    CHECK(miss_g.slot_prefix_[0].lcp_target == 128 && miss_g.slot_prefix_[0].lcp_saved == 0 &&
          miss_g.slot_prefix_[0].lcp_armed);

    wp::begin_chunk(miss_g, 0, 0);
    CHECK(miss_g.slot_prefix_[0].lcp_target == 128 && !miss_g.slot_prefix_[0].lcp_armed);   // kept!
    CHECK(miss_g.slot_prefix_[0].lcp_saved == 0);

    // Chunk 1 stops before target: nothing saved, target stays.
    const auto c1 = seq(500, 100);
    miss_g.rows_by_slot[0] = 100;
    wp::end_chunk(miss_g, 0, 0, c1.data(), 100, /*scored=*/false, /*next_tok=*/777);
    CHECK(miss_g.save_calls == 0 && miss_g.slot_prefix_[0].lcp_target == 128);
    CHECK(miss_g.slot_prefix_[0].ids.size() == 100);

    // Chunk 2 lands on exact target row 128, unscored -> saves checkpoint with next_tok=-1, protect=0.
    const auto c2 = seq(600, 28);
    miss_g.rows_by_slot[0] = 128;
    wp::end_chunk(miss_g, 0, 100, c2.data(), static_cast<int>(c2.size()), /*scored=*/false, /*next_tok=*/888);
    CHECK(miss_g.save_calls == 1 && miss_g.last_save_next == -1 && miss_g.last_save_protect == 0);
    CHECK(miss_g.last_save_ids.size() == 128 && miss_g.slot_prefix_[0].ids.size() == 128);
    CHECK(miss_g.slot_prefix_[0].lcp_target == 0 && miss_g.slot_prefix_[0].lcp_saved == 128);

    // Armed=false on begin_chunk(0) clears any leftover target/saved.
    miss_g.slot_prefix_[0].lcp_target = 50;
    miss_g.slot_prefix_[0].lcp_armed = false;
    wp::begin_chunk(miss_g, 0, 0);
    CHECK(miss_g.slot_prefix_[0].lcp_target == 0 && miss_g.slot_prefix_[0].lcp_saved == 0);

    // Overshoot: rows > lcp_target never saves the checkpoint, just clears lcp_target (and keeps lcp_saved).
    MockGraph over_g(1);
    auto& ost = over_g.slot_prefix_[0];
    ost.write(0, long_prompt.data(), 100);
    ost.lcp_target = 120;
    ost.lcp_saved = 7;
    ost.lcp_armed = false;
    over_g.rows_by_slot[0] = 130;
    const auto extra = seq(700, 30);
    wp::end_chunk(over_g, 0, 100, extra.data(), 30, /*scored=*/false, /*next_tok=*/1);
    CHECK(over_g.save_calls == 0);
    CHECK(ost.lcp_target == 0 && ost.lcp_saved == 7 && ost.ids.size() == 130);

    // Exact target but slot_rows() disagrees with ids.size() -> save_slot() fails -> lcp_saved unchanged, target cleared.
    ost.lcp_target = 150;
    ost.lcp_saved = 11;
    over_g.rows_by_slot[0] = 149;   // mismatch with pos0+M = 160
    wp::end_chunk(over_g, 0, 130, extra.data(), 30, /*scored=*/false, /*next_tok=*/2);
    CHECK(over_g.save_calls == 0 && ost.lcp_target == 0 && ost.lcp_saved == 11);

    // Exact target, rows match, but save_slot_rows() reports failure -> lcp_saved unchanged, target cleared.
    ost.lcp_target = 180;
    ost.lcp_saved = 13;
    over_g.rows_by_slot[0] = 180;
    over_g.save_ok = false;
    wp::end_chunk(over_g, 0, 160, extra.data(), 20, /*scored=*/false, /*next_tok=*/3);
    CHECK(over_g.save_calls == 1 && ost.lcp_target == 0 && ost.lcp_saved == 13);

    // 3) Corrupt hit: cache finds an entry, checked_hc_hit() rejects it -> treated as a miss, load_slot_snapshot never called.
    MockGraph corrupt_g(1);
    corrupt_g.hc.cache.entries.push_back({corrupt_g.key, base});
    corrupt_g.corrupt_hit = true;
    corrupt_g.prefix_lcp_.plan_result = 90;
    corrupt_g.slot_prefix_[0].write(0, base.data(), 5);
    out_restored = out_target = -1;
    wp::restore(corrupt_g, 0, long_prompt.data(), static_cast<int>(long_prompt.size()), 0, true, out_restored, out_target);
    CHECK(corrupt_g.checked_calls == 1 && corrupt_g.load_calls == 0);
    CHECK(out_restored == 0 && corrupt_g.slot_prefix_[0].lcp_saved == 0);
    CHECK(corrupt_g.slot_prefix_[0].ids == std::vector<int32_t>(base.begin(), base.begin() + 5));
    // Target clamped to hi = min(n, ctx) - 1 = 239 (planned 90 >= lo = 64).
    CHECK(out_target == 90);

    // lcp_on = false: out_lcp_target forced to 0 and record() never called, plan_checkpoint still consulted with lcp_on=false.
    MockGraph no_lcp_g(1);
    no_lcp_g.hc.cache.entries.push_back({no_lcp_g.key, base});
    no_lcp_g.prefix_lcp_.plan_result = 150;
    wp::restore(no_lcp_g, 0, long_prompt.data(), static_cast<int>(long_prompt.size()), 0, false, out_restored, out_target);
    CHECK(out_restored == 40 && out_target == 0);
    CHECK(no_lcp_g.prefix_lcp_.plan_calls == 1 && !no_lcp_g.prefix_lcp_.last_lcp_on);
    CHECK(no_lcp_g.prefix_lcp_.record_calls == 0);
    CHECK(!no_lcp_g.prefix_lcp_.throw_bad_alloc_on_record);

    // record() throwing std::bad_alloc is swallowed by restore(); results stay valid.
    MockGraph ba_g(1);
    ba_g.prefix_lcp_.plan_result = 150;
    ba_g.prefix_lcp_.throw_bad_alloc_on_record = true;
    wp::restore(ba_g, 0, long_prompt.data(), static_cast<int>(long_prompt.size()), 0, true, out_restored, out_target);
    CHECK(out_restored == 0 && out_target == 150 && ba_g.prefix_lcp_.record_calls == 1);

    // 4) Exception during load_slot_snapshot(): propagates, slot model rows become empty, WR bookkeeping and out params not touched.
    MockGraph ex_g(1);
    ex_g.hc.cache.entries.push_back({ex_g.key, base});
    ex_g.throw_on_load = true;
    ex_g.prefix_lcp_.plan_result = 150;
    auto& est = ex_g.slot_prefix_[0];
    est.write(0, base.data(), 6);
    est.lcp_target = 77;
    est.lcp_saved = 5;
    est.lcp_armed = false;
    out_restored = 4242;
    out_target = 4343;
    const int records_before = ex_g.prefix_lcp_.record_calls;
    CHECK(throws<std::runtime_error>([&] {
        wp::restore(ex_g, 0, long_prompt.data(), static_cast<int>(long_prompt.size()), 0, true, out_restored, out_target);
    }));
    CHECK(ex_g.load_calls == 1 && ex_g.rows_by_slot[0] == 0 && ex_g.loaded_ids[0].empty());
    CHECK(out_restored == 4242 && out_target == 4343);
    CHECK(est.ids == std::vector<int32_t>(base.begin(), base.begin() + 6) && est.ok);
    CHECK(est.lcp_target == 77 && est.lcp_saved == 5 && !est.lcp_armed);
    CHECK(ex_g.prefix_lcp_.plan_calls == 0 && ex_g.prefix_lcp_.record_calls == records_before);

    // begin_chunk() with pos0 > 0 keeps lcp_target even when lcp_armed && lcp_saved == 0.
    wp::SlotState st2;
    st2.lcp_target = 64;
    st2.lcp_saved = 0;
    st2.lcp_armed = true;
    MockGraph pos_g(1);
    pos_g.slot_prefix_[0] = st2;
    wp::begin_chunk(pos_g, 0, 5);
    CHECK(pos_g.slot_prefix_[0].lcp_target == 64 && !pos_g.slot_prefix_[0].lcp_armed);
}

void test_plan_blobs() {
    alignas(64) unsigned char mem[1024];
    CHECK(pk::kNoBlob == UINT32_MAX);

    const auto empty = pk::plan_blobs({});
    CHECK(empty.blob_of.empty() && empty.blobs.empty() && empty.payload_bytes == 0);

    // Null pointers (with or without byte counts) map to kNoBlob and never create blobs.
    const auto nulls = pk::plan_blobs({{nullptr, 0}, {nullptr, 4096}, {mem, 100}, {nullptr, 10}});
    CHECK(nulls.blob_of == std::vector<uint32_t>({pk::kNoBlob, pk::kNoBlob, 0, pk::kNoBlob}));
    CHECK(nulls.blobs.size() == 1 && nulls.blobs[0].ptr == mem && nulls.blobs[0].bytes == 100);
    CHECK(nulls.payload_bytes == 100);

    // Tied weights (tok_embd == lm_head) share one blob, in order of first use, counted once in payload_bytes.
    const void* tok_embd = mem + 128;
    const void* other = mem + 384;
    const auto tied = pk::plan_blobs({{tok_embd, 128}, {other, 64}, {nullptr, 0}, {tok_embd, 128}, {mem + 640, 32}});
    CHECK(tied.blobs.size() == 3);
    CHECK(tied.blob_of == std::vector<uint32_t>({0, 1, pk::kNoBlob, 0, 2}));
    CHECK(tied.payload_bytes == 128 + 64 + 32);

    // Zero bytes with a non-null pointer throws std::logic_error.
    CHECK(throws<std::logic_error>([&] { pk::plan_blobs({{mem, 0}}); }));
    CHECK(throws<std::logic_error>([&] { pk::plan_blobs({{mem, 16}, {mem + 100, 0}}); }));

    // Shared pointer with mismatched byte counts throws std::logic_error.
    CHECK(throws<std::logic_error>([&] { pk::plan_blobs({{mem, 100}, {mem, 200}}); }));
    CHECK(throws<std::logic_error>([&] { pk::plan_blobs({{mem, 200}, {mem, 100}}); }));

    // Overlapping buffers throw, whether nested, partially overlapping, or given high-address first.
    CHECK(throws<std::logic_error>([&] { pk::plan_blobs({{mem, 200}, {mem + 100, 50}}); }));
    CHECK(throws<std::logic_error>([&] { pk::plan_blobs({{mem + 100, 100}, {mem + 50, 100}}); }));
    CHECK(throws<std::logic_error>([&] { pk::plan_blobs({{mem + 150, 200}, {mem, 200}}); }));
    CHECK(throws<std::logic_error>([&] { pk::plan_blobs({{mem, 100}, {mem, 100}, {mem + 50, 10}}); }));

    // Touching but non-overlapping buffers are fine, including adjacent in reverse reference order.
    const auto adjacent = pk::plan_blobs({{mem + 100, 100}, {mem, 100}, {mem + 200, 50}});
    CHECK(adjacent.blobs.size() == 3 && adjacent.payload_bytes == 250);

    // Size overflow of payload sum throws std::length_error before any overlap check.
    CHECK(throws<std::length_error>([&] {
        pk::plan_blobs({{mem, std::numeric_limits<size_t>::max()}, {mem + 512, 2}});
    }));
}

void fill_slab(pk::Slab& s, size_t bytes, uint32_t seed) {
    s.data.resize(bytes);
    for (size_t i = 0; i < bytes; ++i) s.data[i] = static_cast<uint8_t>((i * 131u + seed) & 0xFFu);
}

void test_slabs_and_verify() {
    using pk::kSlabBytes;
    static_assert(kSlabBytes == size_t(16) << 20);

    std::vector<pk::Slab> slabs;
    slabs.reserve(3);
    slabs.emplace_back();
    slabs.emplace_back();
    slabs.emplace_back();
    fill_slab(slabs[0], kSlabBytes, 1);                          // exactly 16 MiB: 1 digest slab
    fill_slab(slabs[1], kSlabBytes + pk::kSlabBytes / 16, 2);     // > 16 MiB: crosses into a second digest slab
    fill_slab(slabs[2], 2 * kSlabBytes + 4096, 3);               // > 32 MiB: three digest slabs
    for (auto& s : slabs) s.seal();

    for (const auto& s : slabs) {
        const auto m = s.check();
        CHECK(m.ok && s.digests.slab_count() >= 1);
    }
    CHECK(slabs[0].digests.slab_count() == 1);
    CHECK(slabs[1].digests.slab_count() == 2);
    CHECK(slabs[2].digests.slab_count() == 3);
    CHECK(!throws<std::runtime_error>([&] { pk::verify_slabs(slabs); }));
    CHECK(!throws<std::runtime_error>([] { pk::verify_slabs({}); }));

    // Single-bit flip in buffer 1, in its second digest slab (past 16 MiB).
    const size_t off1 = kSlabBytes + 17;
    slabs[1].data[off1] ^= 0x01u;
    const auto m1 = slabs[1].check();
    CHECK(!m1.ok && m1.slab_idx == 1 && m1.kind == b70::ram_integrity::SlabMismatch::Kind::Digest);
    CHECK(throws_runtime_with([&] { pk::verify_slabs(slabs); }, "buffer 1 of 3"));
    CHECK(throws_runtime_with([&] { pk::verify_slabs(slabs); }, "slab 1 at byte"));
    CHECK(throws_runtime_with([&] { pk::verify_slabs(slabs); }, "PARKED-WEIGHTS MISMATCH"));
    slabs[1].data[off1] ^= 0x01u;   // restore
    CHECK(slabs[1].check().ok && !throws<std::runtime_error>([&] { pk::verify_slabs(slabs); }));

    // Single-bit flip in buffer 0 reports buffer 0 even when a later buffer is also damaged.
    slabs[2].data[123] ^= 0x80u;
    slabs[0].data[kSlabBytes - 1] ^= 0x10u;
    CHECK(throws_runtime_with([&] { pk::verify_slabs(slabs); }, "buffer 0 of 3"));
    slabs[0].data[kSlabBytes - 1] ^= 0x10u;
    CHECK(throws_runtime_with([&] { pk::verify_slabs(slabs); }, "buffer 2 of 3"));
    slabs[2].data[123] ^= 0x80u;

    // Shape change after seal (buffer resized) is caught by verify_slabs too.
    pk::Slab resized;
    fill_slab(resized, 8192, 9);
    resized.seal();
    resized.data.resize(16384);
    CHECK(!resized.check().ok);
    std::vector<pk::Slab> one;
    one.reserve(1);
    one.push_back(std::move(resized));
    CHECK(throws_runtime_with([&] { pk::verify_slabs(one); }, "buffer 0 of 1"));
}

void write_text(const fs::path& p, const std::string& text) {
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    f << text;
}

void test_memory_helpers() {
    constexpr size_t P = b70::PAGE_ALIGN_BYTES;
    static_assert(P == 4096);
    CHECK(pk::page_padded(0) == 0);
    CHECK(pk::page_padded(1) == P);
    CHECK(pk::page_padded(P - 1) == P);
    CHECK(pk::page_padded(P) == P);
    CHECK(pk::page_padded(P + 1) == 2 * P);
    CHECK(pk::page_padded(3 * P) == 3 * P);

    int dummy = 0;
    std::vector<pk::BufferRef> refs = {{nullptr, 1}, {&dummy, P}, {&dummy, P + 1}, {nullptr, 0}};
    CHECK(pk::anonymous_bytes(refs) == P + P + 2 * P);
    CHECK(pk::anonymous_bytes({}) == 0);

    const fs::path dir = fs::path("/tmp/h1b_kimi_test") / ("meminfo_" + std::to_string(static_cast<long long>(getpid())));
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir);

    const fs::path valid = dir / "meminfo_valid";
    write_text(valid, "MemTotal:       32768000 kB\nMemFree:         1200000 kB\nCached:          4000000 kB\n"
                      "MemAvailable:   21000000 kB\nSwapTotal:       2097152 kB\n");
    CHECK(pk::mem_available_bytes(valid.c_str()) == (size_t(21000000) << 10));

    // MemAvailable on the last line without a trailing newline is still parsed.
    const fs::path no_nl = dir / "meminfo_no_nl";
    write_text(no_nl, "MemTotal: 1000 kB\nMemAvailable: 7654321 kB");
    CHECK(pk::mem_available_bytes(no_nl.c_str()) == (size_t(7654321) << 10));

    // Missing MemAvailable line, empty file, and missing file all return 0.
    const fs::path no_ma = dir / "meminfo_no_memavailable";
    write_text(no_ma, "MemTotal:       32768000 kB\nMemFree:         1200000 kB\nBuffers:          100000 kB\n");
    CHECK(pk::mem_available_bytes(no_ma.c_str()) == 0);

    const fs::path empty_file = dir / "meminfo_empty";
    write_text(empty_file, "");
    CHECK(pk::mem_available_bytes(empty_file.c_str()) == 0);
    CHECK(pk::mem_available_bytes((dir / "does_not_exist").c_str()) == 0);
    CHECK(pk::mem_available_bytes(nullptr) == 0);

    fs::remove_all(dir, ec);
    CHECK(!fs::exists(dir));

    // ram_fits() around kMinRamLeft (2 GiB) and available == 0.
    const size_t k = pk::kMinRamLeft;
    static_assert(k == (size_t(2) << 30));
    CHECK(pk::ram_fits(0, 0));
    CHECK(pk::ram_fits(1, 0));
    CHECK(pk::ram_fits(std::numeric_limits<size_t>::max(), 0));

    CHECK(!pk::ram_fits(0, k));               // available > kMinRamLeft is strict
    CHECK(!pk::ram_fits(k, k));
    CHECK(pk::ram_fits(0, k + 1));
    CHECK(pk::ram_fits(1, k + 1));
    CHECK(!pk::ram_fits(2, k + 1));

    CHECK(pk::ram_fits(k, 2 * k));            // available - kMinRamLeft == k
    CHECK(!pk::ram_fits(k + 1, 2 * k));
    CHECK(pk::ram_fits(3 * k, 4 * k));
    CHECK(!pk::ram_fits(3 * k + 1, 4 * k));
    CHECK(pk::ram_fits(k, std::numeric_limits<size_t>::max()));
}
} // namespace

int main() {
    test_slot_state();
    test_lcp_target_and_clear_lcp_on_pos0();
    test_shared_prefix();
    test_save_slot_and_shared_drivers();
    test_restore_and_chunk_drivers();
    test_plan_blobs();
    test_slabs_and_verify();
    test_memory_helpers();
    std::printf("OTHER_MODELS_H1B_CPU_%s pass=%d failures=%d\n", failures ? "FAIL" : "PASS", checks - failures, failures);
    return failures ? 1 : 0;
}
