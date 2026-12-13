// Host test for #134 D17 (deferred Inkling DFlash-2 shortlist preparation) and D18 (dirty-tile regather).
// No device work: the helpers under test are host code in inkling2_dflash2.hpp.
//
//   source /opt/intel/oneapi/setvars.sh
//   icpx -fsycl -std=c++20 -O1 -Wall -Wextra -Werror -Wno-overriding-option \
//        tests/test_inkling2_shortlist_boundary.cpp -o /tmp/test_inkling2_shortlist_boundary && \
//   /tmp/test_inkling2_shortlist_boundary
//
// D17: models Inkling2Graph's request history (`seen`) through one-row steps, checks that keep a prefix (accept rolls
// back to the check's position + k), and appended prompt chunks, and checks that the shortlist of the prefix recorded
// at the first decode step equals the eager shortlist at that step (the naive "whole history at first draft" must
// differ in some cases, or the test would not see a wrong prefix).
// D18: replays map transitions on a modelled device operand (one entry of 16 ids per tile) and checks that applying
// only the planned runs leaves every tile of the new map equal to a full gather.
#include "../src/models/inkling2_dflash2.hpp"

#include <cassert>
#include <chrono>
#include <cstdio>
#include <random>
#include <vector>

namespace df = b70::ink_df2;

namespace {

std::vector<int32_t> make_base(std::mt19937& rng, int count) {
    std::vector<uint8_t> in(df::VOCAB, 0);
    std::uniform_int_distribution<int> id(0, df::VOCAB - 1);
    for (int i = 0; i < count; ++i) in[size_t(id(rng))] = 1;
    for (int v = df::TAIL_IDS; v < df::VOCAB; ++v) in[size_t(v)] = 1;   // as load_vocab_list
    std::vector<int32_t> base;
    for (int v = 0; v < df::VOCAB; ++v)
        if (in[size_t(v)]) base.push_back(v);
    return base;
}

std::vector<int32_t> pad(const std::vector<int32_t>& hs) {
    std::vector<int32_t> p = hs;
    p.resize((hs.size() + 63) / 64 * 64, hs.back());
    return p;
}

// Random token: mostly in a small hot range (repeats), sometimes anywhere, sometimes invalid or a picture id.
int32_t token(std::mt19937& rng, int hot) {
    const int k = int(rng() % 100);
    if (k < 70) return int32_t(rng() % uint32_t(hot));
    if (k < 97) return int32_t(rng() % uint32_t(df::VOCAB));
    if (k < 99) return int32_t(df::VOCAB + int(rng() % 64));   // picture rows: never in the shortlist
    return -1;
}

void test_shortlist_ids() {
    const std::vector<int32_t> base = {3, 10, 199990, 200057};
    const int32_t ids[] = {10, 7, -5, 7, 200058, 5, 300000, 3, 1};
    const auto hs = df::shortlist_ids(base, ids, sizeof(ids) / sizeof(ids[0]));
    const std::vector<int32_t> want = {1, 3, 5, 7, 10, 199990, 200057};
    assert(hs == want);
    assert(df::shortlist_ids(base, ids, 0) == base);
    // #271: extra ids are the exact complement of base in shortlist_ids, ascending.
    const auto ex = df::shortlist_extra_ids(base, ids, sizeof(ids) / sizeof(ids[0]));
    assert((ex == std::vector<int32_t>{1, 5, 7}));
    assert(df::shortlist_extra_ids(base, ids, 0).empty());
    // The cap counts distinct extras in first-seen order: later ids are dropped even when smaller.
    std::vector<int32_t> many;
    for (int i = 0; i < df::PROMPT_IDS_CAP + 10; ++i) many.push_back(100000 - i);
    const auto capped = df::shortlist_ids(base, many.data(), many.size());
    const auto capped_ex = df::shortlist_extra_ids(base, many.data(), many.size());
    assert(capped.size() == base.size() + size_t(df::PROMPT_IDS_CAP));
    assert(capped_ex.size() == size_t(df::PROMPT_IDS_CAP));
    std::vector<int32_t> unioned = base;
    unioned.insert(unioned.end(), capped_ex.begin(), capped_ex.end());
    std::sort(unioned.begin(), unioned.end());
    assert(unioned == capped);
    assert(std::binary_search(capped.begin(), capped.end(), 100000 - (df::PROMPT_IDS_CAP - 1)));
    assert(!std::binary_search(capped.begin(), capped.end(), 100000 - df::PROMPT_IDS_CAP));
}

void test_d17(std::mt19937& rng, int cases) {
    int naive_differs = 0;
    for (int c = 0; c < cases; ++c) {
        const auto base = make_base(rng, 2000 + int(rng() % 30000));
        const int hot = 50 + int(rng() % 4000);
        std::vector<int32_t> seen;
        const int prompt = 1 + int(rng() % 3000);
        for (int i = 0; i < prompt; ++i) seen.push_back(token(rng, hot));
        // First decode step: the eager path prepared here; the deferred path records the length.
        const auto eager = df::shortlist_ids(base, seen.data(), seen.size());
        const size_t prep_len = seen.size();
        // Steps that do not draft (room 0, skips, cold restore) before the first draft.
        const int quiet = int(rng() % 40);
        for (int s = 0; s < quiet; ++s) {
            switch (rng() % 3) {
            case 0:   // plain one-row step: step() appends the committed token
                seen.push_back(token(rng, hot));
                break;
            case 1: {   // lookup-only check of m rows, accept(k): step() appends m, accept() rolls back to pos0 + k
                const size_t pos0 = seen.size();
                const int m = 2 + int(rng() % 7), k = 1 + int(rng() % m);
                for (int i = 0; i < m; ++i) seen.push_back(token(rng, hot));
                seen.resize(pos0 + size_t(k));
                break;
            }
            default: {   // a continued prompt fed with forward_chunk
                const int n = 1 + int(rng() % 600);
                for (int i = 0; i < n; ++i) seen.push_back(token(rng, hot) + (rng() % 2 ? 0 : int32_t(rng() % 9000)));
                break;
            }
            }
            assert(seen.size() >= prep_len);   // the invariant prepare_shortlist checks
        }
        const auto deferred = df::shortlist_ids(base, seen.data(), prep_len);
        assert(deferred == eager);
        if (df::shortlist_ids(base, seen.data(), seen.size()) != eager) ++naive_differs;
    }
    assert(naive_differs > 0);
    std::printf("D17: %d/%d deferred prefix shortlists == eager; the whole later history differs in %d\n", cases, cases,
                naive_differs);
}

// Modelled compact operand: tile t holds the 16 ids it was gathered from (the gather is a pure copy of those rows).
using Device = std::vector<std::vector<int32_t>>;
void gather(Device& dev, const std::vector<int32_t>& padded, int first, int end) {
    if (dev.size() < size_t(end)) dev.resize(size_t(end), std::vector<int32_t>(16, -7));   // stale capacity
    for (int t = first; t < end; ++t) dev[size_t(t)].assign(padded.begin() + t * 16, padded.begin() + (t + 1) * 16);
}

struct D18Stats {
    long transitions = 0, tiles = 0, gathered = 0, launches = 0, max_launches = 0;
};

void check_transition(Device& dev, const std::vector<int32_t>& old_hs, int old_vh, const std::vector<int32_t>& hs,
                      D18Stats& st) {
    const auto padded = pad(hs);
    std::vector<df::TileRun> runs;
    const int tiles = df::dirty_tile_runs(old_hs, old_vh, padded, runs);
    const int nt = int(padded.size() / 16);
    int prev_end = -1, covered = 0;
    for (const auto& r : runs) {
        assert(r.first >= 0 && r.first < r.end && r.end <= nt && r.first > prev_end - 1 && r.first >= prev_end);
        prev_end = r.end;
        covered += r.end - r.first;
        gather(dev, padded, r.first, r.end);
    }
    assert(covered == tiles && int(runs.size()) <= 8);
    for (int t = 0; t < nt; ++t)
        assert(std::equal(padded.begin() + t * 16, padded.begin() + (t + 1) * 16, dev[size_t(t)].begin()));
    // Every changed tile is covered (exactness above), and no unchanged tile is needed outside merged runs.
    ++st.transitions;
    st.tiles += nt;
    st.gathered += tiles;
    st.launches += long(runs.size());
    st.max_launches = std::max<long>(st.max_launches, long(runs.size()));
}

void test_d18_cases() {
    D18Stats st;
    // Cold: an empty old map gathers every tile in one run.
    {
        Device dev;
        std::vector<int32_t> hs;
        for (int i = 0; i < 100; ++i) hs.push_back(i * 3);
        std::vector<df::TileRun> runs;
        const auto p = pad(hs);
        assert(df::dirty_tile_runs({}, 0, p, runs) == int(p.size() / 16) && runs.size() == 1 && runs[0].first == 0);
    }
    // Hand-made transitions over one shared base.
    std::vector<int32_t> a;
    for (int i = 0; i < 4000; ++i) a.push_back(10 + i * 40);
    auto with = [](std::vector<int32_t> v, int32_t x) { v.insert(std::lower_bound(v.begin(), v.end(), x), x); return v; };
    auto without = [](std::vector<int32_t> v, size_t i) { v.erase(v.begin() + long(i)); return v; };
    const std::vector<std::vector<int32_t>> next = {
        with(a, 1),                       // early insertion: shifts every later tile
        with(a, 10 + 3999 * 40 + 1),      // late insertion past the last id: last tile(s) only
        with(a, 10 + 2000 * 40 + 1),      // middle insertion
        without(a, 0), without(a, 3999),  // removals (the last one changes only the padding)
        a,                                // equal map (the caller reuses it; the planner finds no dirty tile)
    };
    for (const auto& b : next) {
        Device dev;
        const auto pa = pad(a);
        gather(dev, pa, 0, int(pa.size() / 16));
        check_transition(dev, a, int(pa.size()), b, st);
    }
    {   // the equal map plans nothing; a padding-only difference is a dirty last tile
        std::vector<df::TileRun> runs;
        assert(df::dirty_tile_runs(a, int(pad(a).size()), pad(a), runs) == 0 && runs.empty());
        std::vector<int32_t> b = a;
        b.push_back(a.back() + 1);   // Vs 4000 -> 4001, same Vh 4032: padding rows 4000..4031 change value too
        assert(pad(b).size() == pad(a).size());
        assert(df::dirty_tile_runs(a, int(pad(a).size()), pad(b), runs) == 2 && runs.size() == 1 &&
               runs[0].first == 4000 / 16 && runs[0].end == 4032 / 16);
    }
    {   // a late insertion into a 200,064-row map regathers one run near the end, not 12,504 tiles
        std::vector<int32_t> full;
        for (int v = 0; v < df::VOCAB; ++v)
            if (v != 199000) full.push_back(v);
        std::vector<df::TileRun> runs;
        const auto after = pad(df::shortlist_ids(full, std::vector<int32_t>{199000}.data(), 1));
        const int tiles = df::dirty_tile_runs(full, int(pad(full).size()), after, runs);
        assert(runs.size() == 1 && tiles == int(after.size() / 16) - 199000 / 16);
    }
    {   // geometry is checked
        std::vector<df::TileRun> runs;
        bool threw = false;
        try { df::dirty_tile_runs(a, 8, pad(a), runs); } catch (const std::invalid_argument&) { threw = true; }
        assert(threw);
    }
    std::printf("D18 hand cases: %ld transitions, %ld of %ld tiles regathered\n", st.transitions, st.gathered, st.tiles);
}

void test_d18_random(std::mt19937& rng, int transitions) {
    D18Stats st;
    for (int base_case = 0; base_case < 8; ++base_case) {
        const auto base = make_base(rng, 1000 + int(rng() % 40000));
        Device dev;
        std::vector<int32_t> cur;   // empty: nothing on the device yet (first prepare)
        int cur_vh = 0;
        for (int i = 0; i < transitions / 8; ++i) {
            // A request: prompt ids from a mixture of hot and anywhere tokens (code / multilingual / retrieval-like).
            std::vector<int32_t> prompt;
            const int n = int(rng() % 4000), hot = 100 + int(rng() % 60000);
            for (int j = 0; j < n; ++j) prompt.push_back(token(rng, hot));
            const auto hs = df::shortlist_ids(base, prompt.data(), prompt.size());
            if (!cur.empty() && hs == cur) continue;   // prepare() reuses the device map
            check_transition(dev, cur, cur_vh, hs, st);
            cur = hs;
            cur_vh = int(pad(hs).size());
        }
    }
    std::printf("D18 random: %ld transitions exact; %ld of %ld tiles regathered (%.1f %%), %.2f launches avg, max %ld\n",
                st.transitions, st.gathered, st.tiles, 100.0 * double(st.gathered) / double(st.tiles),
                double(st.launches) / double(st.transitions), st.max_launches);
}

// Multi-turn requests: each prompt is the previous one plus a new turn, so the map only gains the new turn's extras.
// Tokens come mostly from the frequency list (as text mostly does) and sometimes from anywhere in the vocabulary.
void test_d18_continuation(std::mt19937& rng, int conversations, int turns, int new_tokens, int outside_pct) {
    D18Stats st;
    for (int c = 0; c < conversations; ++c) {
        const auto base = make_base(rng, 47912);
        Device dev;
        std::vector<int32_t> prompt, cur;
        int cur_vh = 0;
        for (int t = 0; t < turns; ++t) {
            for (int j = 0; j < new_tokens; ++j)
                prompt.push_back(int(rng() % 100) < outside_pct ? int32_t(rng() % uint32_t(df::VOCAB))
                                                                 : base[rng() % base.size()]);
            const auto hs = df::shortlist_ids(base, prompt.data(), prompt.size());
            if (!cur.empty() && hs == cur) continue;
            if (!cur.empty()) check_transition(dev, cur, cur_vh, hs, st);
            else gather(dev, pad(hs), 0, int(pad(hs).size() / 16));
            cur = hs;
            cur_vh = int(pad(hs).size());
        }
    }
    std::printf("D18 continuation (+%d tokens/turn, %d %% outside the list): %ld changed maps, %.1f %% of tiles "
                "regathered, %.2f launches avg, max %ld\n", new_tokens, outside_pct, st.transitions,
                st.tiles ? 100.0 * double(st.gathered) / double(st.tiles) : 0.0,
                st.transitions ? double(st.launches) / double(st.transitions) : 0.0, st.max_launches);
}

// Host cost of the planner and of the shortlist build it rides on, for a 47,912-id list plus 8,192 prompt extras
// (informational; the device gather it can skip is not modelled here).
void time_planner(std::mt19937& rng) {
    const auto base = make_base(rng, 47912);
    std::vector<int32_t> prompt(20000);
    for (auto& v : prompt) v = int32_t(rng() % uint32_t(df::VOCAB));
    const auto a = df::shortlist_ids(base, prompt.data(), prompt.size());
    prompt[0] = 1;   // an early new id: the worst case for the planner (every later tile is compared and dirty)
    using clk = std::chrono::steady_clock;
    const int reps = 200;
    std::vector<df::TileRun> runs;
    long sink = 0;
    auto t0 = clk::now();
    for (int i = 0; i < reps; ++i) sink += long(df::shortlist_ids(base, prompt.data(), prompt.size()).size());
    auto t1 = clk::now();
    const auto pb = pad(df::shortlist_ids(base, prompt.data(), prompt.size()));
    const int vh = int(pad(a).size());
    auto t2 = clk::now();
    for (int i = 0; i < reps; ++i) sink += df::dirty_tile_runs(a, vh, pb, runs);
    auto t3 = clk::now();
    std::printf("host: shortlist build %.1f us, dirty-tile plan %.1f us (Vh %zu, %zu tiles) [%ld]\n",
                std::chrono::duration<double, std::micro>(t1 - t0).count() / reps,
                std::chrono::duration<double, std::micro>(t3 - t2).count() / reps, pb.size(), pb.size() / 16, sink % 7);
}

// #271: Two-region fixed frequency-list prefix + dirty-tile tail regather model.
void test_two_region_prefix(std::mt19937& rng) {
    const auto base = make_base(rng, 47912);
    const int base_vh = (int(base.size()) + 63) / 64 * 64;
    Device dev_base(size_t(base_vh / 16)), dev_tail;
    const auto pad_base = [&]() {
        std::vector<int32_t> p = base;
        p.resize(size_t(base_vh), -1);
        return p;
    }();
    gather(dev_base, pad_base, 0, base_vh / 16);

    std::vector<int32_t> dev_tail_padded;
    auto pad_tail = [](const std::vector<int32_t>& ex) {
        const int vh = (int(ex.size()) + 63) / 64 * 64;
        std::vector<int32_t> p = ex;
        p.resize(size_t(vh), -1);
        return p;
    };

    // 1. Cold with some extras -> warm repeat (0) -> early ID-0 insertion (<= 4 tiles, not ~3,000!)
    // -> zero extras (0 tail writes, tail stays intact) -> regrow to same extras (0!) -> regrow different -> partial clear.
    std::vector<int32_t> p1 = {500, 1200, 50000};
    for (int i = 0; i < 400; ++i) p1.push_back(token(rng, 10000));
    auto ex1 = df::shortlist_extra_ids(base, p1.data(), p1.size());
    dev_tail_padded = pad_tail(ex1);
    gather(dev_tail, dev_tail_padded, 0, int(dev_tail_padded.size() / 16));

    // Find lowest ID not in base (0, 1, ...)
    int32_t low_id = 0;
    while (std::binary_search(base.begin(), base.end(), low_id)) ++low_id;
    std::vector<int32_t> p2 = p1;
    p2.push_back(low_id);
    auto ex2 = df::shortlist_extra_ids(base, p2.data(), p2.size());
    auto tp2 = pad_tail(ex2);
    std::vector<df::TileRun> runs2;
    const int tiles2 = df::dirty_tile_runs(dev_tail_padded, int(dev_tail_padded.size()), tp2, runs2);
    assert(tiles2 <= int(tp2.size() / 16));
    assert(tiles2 <= 64); // tiny compared to ~3,000 full-list tiles under single-region D18!
    for (const auto& r : runs2) gather(dev_tail, tp2, r.first, r.end);
    dev_tail_padded = tp2;
    for (int t = 0; t < int(tp2.size() / 16); ++t)
        assert(std::equal(tp2.begin() + t * 16, tp2.begin() + (t + 1) * 16, dev_tail[size_t(t)].begin()));

    // Shrink to 0 extras, regrow to same extras (0 dirty tiles), grow past 128, then shrink & regrow.
    auto ex3 = df::shortlist_extra_ids(base, nullptr, 0);
    assert(ex3.empty());
    std::vector<df::TileRun> runs_same;
    assert(df::dirty_tile_runs(dev_tail_padded, int(dev_tail_padded.size()), tp2, runs_same) == 0 && runs_same.empty());

    std::vector<int32_t> p3 = p2;
    for (int i = 0; p3.size() < 4000 && i < 600; ++i) p3.push_back(token(rng, 200000));
    auto ex4 = df::shortlist_extra_ids(base, p3.data(), p3.size());
    auto tp4 = pad_tail(ex4);
    std::vector<df::TileRun> runs4;
    const int tiles4 = df::dirty_tile_runs(dev_tail_padded, int(dev_tail_padded.size()), tp4, runs4);
    assert(tiles4 <= int(tp4.size() / 16));
    for (const auto& r : runs4) gather(dev_tail, tp4, r.first, r.end);
    dev_tail_padded = tp4;
    for (int t = 0; t < int(tp4.size() / 16); ++t)
        assert(std::equal(tp4.begin() + t * 16, tp4.begin() + (t + 1) * 16, dev_tail[size_t(t)].begin()));
    // Regrow back to tp2 cleanly from tp4:
    std::vector<df::TileRun> runs_back;
    const int tiles_back = df::dirty_tile_runs(dev_tail_padded, int(dev_tail_padded.size()), tp2, runs_back);
    assert(tiles_back <= int(tp2.size() / 16));
    for (const auto& r : runs_back) gather(dev_tail, tp2, r.first, r.end);
    dev_tail_padded = tp2;

    // Simulate failed partial write: clearing dev_tail_padded forces full tail regather.
    dev_tail_padded.clear();
    std::vector<df::TileRun> runs_recover;
    const int tiles_rec = df::dirty_tile_runs(dev_tail_padded, 0, tp2, runs_recover);
    assert(tiles_rec == int(tp2.size() / 16) && runs_recover.size() == 1 && runs_recover[0].first == 0);
    // Base prefix remains untouched throughout.
    for (int t = 0; t < base_vh / 16; ++t)
        assert(std::equal(pad_base.begin() + t * 16, pad_base.begin() + (t + 1) * 16, dev_base[size_t(t)].begin()));
    std::printf("Two-region #271 transitions: PASS (low-id insert regathered %d tail tiles)\n", tiles2);
}

}  // namespace

int main() {
    std::mt19937 rng(20261210);
    test_shortlist_ids();
    test_two_region_prefix(rng);
    test_d17(rng, 400);
    test_d18_cases();
    test_d18_random(rng, 400);
    test_d18_continuation(rng, 20, 20, 40, 1);
    test_d18_continuation(rng, 20, 20, 40, 5);
    test_d18_continuation(rng, 20, 20, 400, 5);
    time_planner(rng);
    std::printf("PASS\n");
    return 0;
}
