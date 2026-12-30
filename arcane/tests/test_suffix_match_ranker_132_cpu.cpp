// arcane/tests/test_suffix_match_ranker_132_cpu.cpp
// Issue #132: Unit tests, zero-hot-alloc verification, TSan stress, and deterministic
// CPU replay benchmark comparing LatestOnly (K=1) vs Bounded Multi-Match Left-Context
// Ranking (K=4, K=8) across code-edit, JSON-tool, and long-context multi-turn fixtures.

#include "runtime/suffix_match_ranker.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <new>
#include <numeric>
#include <thread>
#include <vector>

// Count heap allocations during hot sync()/propose() paths to verify strict 0-alloc invariant.
#if defined(__GNUC__) || defined(__clang__)
  #define B70_TEST_NOINLINE __attribute__((noinline))
#else
  #define B70_TEST_NOINLINE
#endif

namespace {
std::atomic<bool> g_track_allocs{false};
std::atomic<uint64_t> g_hot_allocs{0};
} // namespace

B70_TEST_NOINLINE void* operator new(std::size_t n) {
    if (g_track_allocs.load(std::memory_order_relaxed)) {
        g_hot_allocs.fetch_add(1, std::memory_order_relaxed);
    }
    void* p = std::malloc(n ? n : 1u);
    if (!p) throw std::bad_alloc();
    return p;
}
B70_TEST_NOINLINE void operator delete(void* p) noexcept { std::free(p); }
B70_TEST_NOINLINE void operator delete(void* p, std::size_t) noexcept { std::free(p); }

namespace {

using namespace b70::suffix_ranker;

int g_checks = 0;
int g_failures = 0;

void check(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) {
        ++g_failures;
        std::fprintf(stderr, "[FAIL] %s\n", msg);
    }
}

void test_default_off_and_safety_contracts() {
    RankerConfig def{};
    check(!def.enabled, "#132: RankerConfig defaults strictly OFF");
    check(!parse_suffix_match_ranker_env(nullptr), "#132: env nullptr -> OFF");
    check(!parse_suffix_match_ranker_env(""), "#132: env empty -> OFF");
    check(!parse_suffix_match_ranker_env("0"), "#132: env 0 -> OFF");
    check(!parse_suffix_match_ranker_env("auto"), "#132: env auto -> OFF (strict opt-in)");
    check(!parse_suffix_match_ranker_env("bogus"), "#132: env bogus -> OFF");
    check(parse_suffix_match_ranker_env("1"), "#132: env 1 -> ON");
    check(parse_suffix_match_ranker_env("TRUE"), "#132: env TRUE -> ON");

    // Verify longest left-context agreement beats stale latest-only boilerplate!
    // History:
    //   [0..9]:   100 101 102 103 104 105 [10 11 12] -> 700 701 702 703 704 705
    //   [16..24]: 200 201 202 [10 11 12] -> 800 801 802
    // Query suffix: 100 101 102 103 104 105 10 11 + cur_tok=12
    // Latest-only (K=1) picks [800 801 802] (only 3-tok match);
    // Ranked (K=4) picks [700 701 702 703 704 705] (9-tok left-context match)!
    std::vector<int32_t> hist = {
        100, 101, 102, 103, 104, 105, 10, 11, 12, 700, 701, 702, 703, 704, 705,
        200, 201, 202, 10, 11, 12, 800, 801, 802,
        100, 101, 102, 103, 104, 105, 10, 11
    };

    RankerConfig cfg_k1{};
    cfg_k1.ngram_n = 3;
    cfg_k1.max_candidates = 1;
    cfg_k1.max_draft = 6;
    cfg_k1.vocab_limit = 200000;
    cfg_k1.table_buckets = 1024u;

    RankerConfig cfg_k4 = cfg_k1;
    cfg_k4.max_candidates = 4;

    SuffixMatchRanker r1, r4;
    r1.configure(cfg_k1);
    r4.configure(cfg_k4);

    // Zero hot-path allocation check!
    g_hot_allocs.store(0, std::memory_order_relaxed);
    g_track_allocs.store(true, std::memory_order_relaxed);
    int32_t out1[8]{}, out4[8]{};
    ProposalDiag d1{}, d4{};
    const int n1 = r1.propose(hist.data(), static_cast<int>(hist.size()), 12, 6, out1, &d1);
    const int n4 = r4.propose(hist.data(), static_cast<int>(hist.size()), 12, 6, out4, &d4);
    g_track_allocs.store(false, std::memory_order_relaxed);

    check(g_hot_allocs.load(std::memory_order_relaxed) == 0u, "#132: strict 0 heap allocations in sync()/propose()");
    check(n1 == 6 && out1[0] == 800 && out1[1] == 801 && out1[2] == 802, "#132: K=1 reproduces latest-only boilerplate");
    check(n4 == 6 && out4[0] == 700 && out4[1] == 701 && out4[5] == 705 && d4.best_left_context == 9,
          "#132: K=4 ranks earlier 9-tok left-context match ahead of latest 3-tok boilerplate");

    // Tie-break by recency when left-context lengths are equal!
    std::vector<int32_t> tie_hist = {
        300, 10, 11, 12, 901, 902,
        400, 10, 11, 12, 951, 952,
        500, 10, 11
    };
    r4.clear();
    int32_t tie_out[4]{};
    ProposalDiag dt{};
    const int nt = r4.propose(tie_hist.data(), static_cast<int>(tie_hist.size()), 12, 2, tie_out, &dt);
    check(nt == 2 && tie_out[0] == 951 && tie_out[1] == 952 && dt.best_left_context == 3,
          "#132: equal left-context ties break deterministically toward most recent match");

    // Negative image-sentinel / out-of-vocab token safety & collision rejection!
    std::vector<int32_t> bad_hist = {
        50, 51, 52, -1, 53, 54,
        50, 51, 52, 60, 61, 250000, 62,
        50, 51
    };
    r4.clear();
    int32_t bad_out[4]{};
    const int nb = r4.propose(bad_hist.data(), static_cast<int>(bad_hist.size()), 52, 4, bad_out);
    // Candidate at pos=3 has -1 immediately -> rejected; candidate at pos=9 has [60, 61] then 250000 (>= vocab_limit) -> truncated to 2!
    check(nb == 2 && bad_out[0] == 60 && bad_out[1] == 61,
          "#132: negative sentinel & out-of-vocab tokens safely rejected/truncated");
    check(r4.propose(bad_hist.data(), static_cast<int>(bad_hist.size()), -5, 4, bad_out) == 0,
          "#132: negative cur_tok fails closed with 0 proposals");

    // Forged hash collision must NEVER return a mismatched n-gram!
    r4.clear();
    std::vector<int32_t> col_hist = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
    r4.sync(col_hist.data(), static_cast<int>(col_hist.size()));
    const int32_t fake_q[3] = {9, 10, 99};
    r4.insert_raw_for_test(SuffixMatchRanker::hash_ngram(fake_q, 3), 4);
    check(r4.propose(col_hist.data(), static_cast<int>(col_hist.size()), 99, 4, bad_out) == 0,
          "#132: forged hash collision rejected by exact n-gram equality verification");

    // Rewind / truncation resets safely without reading stale positions!
    std::vector<int32_t> short_hist = {1, 2};
    check(r4.propose(short_hist.data(), static_cast<int>(short_hist.size()), 3, 4, bad_out) == 0 &&
              r4.indexed_len() == 2,
          "#132: history rewind clears stale index safely");
}

struct ReplayMetrics {
    int total_steps = 0;
    int proposed_steps = 0;
    int hit_ge1_steps = 0;
    int hit_ge2_steps = 0;
    int total_accepted_tokens = 0;
    double mean_ns = 0.0;
    double worst_ns = 0.0;
    size_t mem_bytes = 0;
};

ReplayMetrics run_replay(const std::vector<int32_t>& prompt_and_gen,
                         int prompt_len,
                         int max_candidates,
                         int ngram_n = 3,
                         int max_draft = 8) {
    RankerConfig cfg{};
    cfg.enabled = true;
    cfg.ngram_n = ngram_n;
    cfg.max_candidates = max_candidates;
    cfg.max_left_context = 32;
    cfg.max_draft = max_draft;
    cfg.min_draft = 2;
    cfg.vocab_limit = 250000;
    cfg.table_buckets = 16384u;

    SuffixMatchRanker ranker;
    ranker.configure(cfg);

    ReplayMetrics m{};
    m.mem_bytes = ranker.memory_bytes();

    // Index initial prompt prefix once.
    ranker.sync(prompt_and_gen.data(), prompt_len);

    int32_t draft[kMaxDraftCap]{};
    double sum_ns = 0.0;
    const int total = static_cast<int>(prompt_and_gen.size());
    for (int pos = prompt_len; pos + 1 < total; ++pos) {
        const int32_t cur_tok = prompt_and_gen[static_cast<size_t>(pos)];
        const auto t0 = std::chrono::steady_clock::now();
        const int nd = ranker.propose(prompt_and_gen.data(), pos, cur_tok, max_draft, draft);
        const auto t1 = std::chrono::steady_clock::now();
        const double ns = std::chrono::duration<double, std::nano>(t1 - t0).count();
        sum_ns += ns;
        if (ns > m.worst_ns) m.worst_ns = ns;
        ++m.total_steps;
        if (nd > 0) {
            ++m.proposed_steps;
            int acc = 0;
            while (acc < nd && pos + 1 + acc < total &&
                   draft[acc] == prompt_and_gen[static_cast<size_t>(pos + 1 + acc)]) {
                ++acc;
            }
            if (acc >= 1) ++m.hit_ge1_steps;
            if (acc >= 2) ++m.hit_ge2_steps;
            m.total_accepted_tokens += acc;
        }
    }
    m.mean_ns = m.total_steps > 0 ? sum_ns / static_cast<double>(m.total_steps) : 0.0;
    return m;
}

// Deterministic realistic fixtures:
// 1) Code-edit: 4 functions sharing common boilerplate n-grams ("if (", "return ", "const auto&"),
//    then generation edits function #0 (earlier in file, overwritten in latest-only by functions #1..#3!).
std::pair<std::vector<int32_t>, int> build_code_edit_fixture() {
    std::vector<int32_t> seq;
    auto push_fn = [&](int fn_id, int body_base, bool modified_tail) {
        // Signature + shared boilerplate n-grams (10,11,12 = "if (", 20,21,22 = "return ", 30,31,32 = "const auto&")
        for (int i = 0; i < 6; ++i) seq.push_back(1000 + fn_id * 100 + i);
        seq.insert(seq.end(), {10, 11, 12});
        for (int i = 0; i < 10; ++i) seq.push_back(body_base + i);
        seq.insert(seq.end(), {30, 31, 32});
        for (int i = 0; i < 10; ++i) seq.push_back(body_base + 50 + i);
        seq.insert(seq.end(), {20, 21, 22});
        for (int i = 0; i < 10; ++i) seq.push_back(modified_tail ? (body_base + 90 + i) : (body_base + 20 + i));
    };
    for (int f = 0; f < 6; ++f) push_fn(f, 2000 + f * 200, false);
    const int prompt_len = static_cast<int>(seq.size());
    // Assistant rewrites functions 0, 1, 2 (each shadowed by functions 3, 4, 5 in latest-only!).
    for (int f = 0; f < 3; ++f) push_fn(f, 2000 + f * 200, (f == 2));
    return {seq, prompt_len};
}

// 2) JSON-tool fixture: 5 tool calls sharing identical JSON envelope n-grams (40,41,42 = "{\"tool\":",
//    50,51,52 = "\"args\":{", 60,61,62 = "\",\"path\":\""), then assistant repeats tool #0 & #1 schemas.
std::pair<std::vector<int32_t>, int> build_json_tool_fixture() {
    std::vector<int32_t> seq;
    auto push_call = [&](int tool_id, int payload_base) {
        for (int i = 0; i < 5; ++i) seq.push_back(5000 + tool_id * 50 + i);
        seq.insert(seq.end(), {40, 41, 42});
        for (int i = 0; i < 8; ++i) seq.push_back(payload_base + i);
        seq.insert(seq.end(), {50, 51, 52});
        for (int i = 0; i < 8; ++i) seq.push_back(payload_base + 30 + i);
        seq.insert(seq.end(), {60, 61, 62});
        for (int i = 0; i < 8; ++i) seq.push_back(payload_base + 60 + i);
    };
    for (int t = 0; t < 6; ++t) push_call(t, 6000 + t * 200);
    const int prompt_len = static_cast<int>(seq.size());
    for (int t = 0; t < 3; ++t) push_call(t, 6000 + t * 200);
    return {seq, prompt_len};
}

// 3) Long-context multi-turn (16K tokens): target paragraph appears early, followed by 15K tokens
//    containing 6 later occurrences of the same common 3-gram intro with different continuations.
std::pair<std::vector<int32_t>, int> build_long_multiturn_fixture() {
    std::vector<int32_t> seq;
    seq.reserve(16600u);
    auto push_para = [&](int tag, int body_base) {
        for (int i = 0; i < 8; ++i) seq.push_back(9000 + tag * 40 + i);
        seq.insert(seq.end(), {70, 71, 72}); // common transition trigram
        for (int i = 0; i < 24; ++i) seq.push_back(body_base + i);
    };
    push_para(0, 20000);
    push_para(1, 21000);
    // Intervening multi-turn noise (~15K tokens) with 5 decoy occurrences of {70, 71, 72}.
    uint64_t rng = 0x123456789ABCDEF0ull;
    for (int block = 0; block < 5; ++block) {
        for (int i = 0; i < 3000; ++i) {
            rng = rng * 6364136223846793005ull + 1442695040888963407ull;
            seq.push_back(30000 + static_cast<int32_t>((rng >> 33) % 50000u));
        }
        push_para(10 + block, 25000 + block * 100);
    }
    const int prompt_len = static_cast<int>(seq.size());
    push_para(0, 20000);
    push_para(1, 21000);
    return {seq, prompt_len};
}

void run_replay_benchmarks() {
    struct Bench {
        const char* name;
        std::pair<std::vector<int32_t>, int> data;
    };
    const Bench benches[] = {
        {"code_edit", build_code_edit_fixture()},
        {"json_tool", build_json_tool_fixture()},
        {"long_16k_multiturn", build_long_multiturn_fixture()},
    };

    std::printf("=== #132 Suffix Match Ranking CPU Replay Benchmark (K=1 latest vs K=4 vs K=8) ===\n");
    for (const auto& b : benches) {
        const auto m1 = run_replay(b.data.first, b.data.second, 1);
        const auto m4 = run_replay(b.data.first, b.data.second, 4);
        const auto m8 = run_replay(b.data.first, b.data.second, 8);
        const double lift4 = m1.total_accepted_tokens > 0
            ? 100.0 * (static_cast<double>(m4.total_accepted_tokens - m1.total_accepted_tokens) /
                       static_cast<double>(m1.total_accepted_tokens))
            : 0.0;
        const double lift8 = m1.total_accepted_tokens > 0
            ? 100.0 * (static_cast<double>(m8.total_accepted_tokens - m1.total_accepted_tokens) /
                       static_cast<double>(m1.total_accepted_tokens))
            : 0.0;
        std::printf("  %-18s | K=1: hit>=2=%3d/%3d acc=%4d (mean=%.0fns max=%.0fns) | "
                    "K=4: hit>=2=%3d/%3d acc=%4d (%+5.1f%%, mean=%.0fns) | "
                    "K=8: hit>=2=%3d/%3d acc=%4d (%+5.1f%%, mean=%.0fns, mem=%zu KiB)\n",
                    b.name,
                    m1.hit_ge2_steps, m1.total_steps, m1.total_accepted_tokens, m1.mean_ns, m1.worst_ns,
                    m4.hit_ge2_steps, m4.total_steps, m4.total_accepted_tokens, lift4, m4.mean_ns,
                    m8.hit_ge2_steps, m8.total_steps, m8.total_accepted_tokens, lift8, m8.mean_ns,
                    m8.mem_bytes / 1024u);

        check(m8.total_accepted_tokens > m1.total_accepted_tokens,
              "#132 replay: bounded K=8 left-context ranker strictly beats K=1 latest-only");
        check(m4.total_accepted_tokens >= m1.total_accepted_tokens,
              "#132 replay: bounded K=4 left-context ranker beats or matches K=1 latest-only");
        check(m8.hit_ge2_steps >= m1.hit_ge2_steps,
              "#132 replay: K=8 hit_ge2 >= K=1 hit_ge2");
    }
}

void test_concurrent_tsan() {
    const auto [seq, prompt_len] = build_code_edit_fixture();
    std::atomic<int> errors{0};
    std::vector<std::thread> threads;
    for (int t = 0; t < 4; ++t) {
        threads.emplace_back([&, t]() {
            const auto m = run_replay(seq, prompt_len, (t % 2 == 0) ? 4 : 8);
            if (m.total_accepted_tokens <= 0 || m.hit_ge2_steps <= 0) {
                errors.fetch_add(1, std::memory_order_relaxed);
            }
        });
    }
    for (auto& th : threads) th.join();
    check(errors.load(std::memory_order_acquire) == 0, "#132 tsan: 4 concurrent per-request rankers race-free");
}

} // namespace

int main() {
    test_default_off_and_safety_contracts();
    run_replay_benchmarks();
    test_concurrent_tsan();

    if (g_failures == 0) {
        std::printf("SUFFIX_MATCH_RANKER_132 PASS checks=%d failures=0\n", g_checks);
        return 0;
    }
    std::fprintf(stderr, "SUFFIX_MATCH_RANKER_132 FAIL checks=%d failures=%d\n", g_checks, g_failures);
    return 1;
}
