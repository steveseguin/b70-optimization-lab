// arcane/tests/test_suffix_match_ranker_132_cpu.cpp
// Issue #132: Unit tests, zero-hot-alloc verification, same-length rewrite & epoch/slot-recycle
// invalidation tests, TSan stress, and TRUE SEQUENTIAL speculative-verifier replay benchmark
// (cursor advances by 1 + accepted per target verify step!) comparing exact b70::RuntimePromptLookup
// against SuffixMatchRanker (K=1, K=4, K=8) across code-edit, JSON-tool, and 16K multi-turn fixtures.

#include "runtime/prompt_lookup.hpp"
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

std::atomic<int> g_checks{0};
std::atomic<int> g_failures{0};

void check(bool cond, const char* msg) {
    g_checks.fetch_add(1, std::memory_order_relaxed);
    if (!cond) {
        g_failures.fetch_add(1, std::memory_order_relaxed);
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

void test_same_length_rewrite_and_epoch_recycle_invalidation() {
    RankerConfig cfg{};
    cfg.enabled = true;
    cfg.ngram_n = 3;
    cfg.max_candidates = 4;
    cfg.max_left_context = 32;
    cfg.max_draft = 4;
    cfg.min_draft = 1;
    cfg.vocab_limit = 200000;
    cfg.table_buckets = 1024u;

    SuffixMatchRanker r;
    r.configure(cfg);

    // 1) Same-length in-place rewrite WITHOUT caller calling reset():
    //    Old request indexed trigram {10,11,12} -> {700,701,702} at pos 6;
    //    New request of IDENTICAL length replaces buffer with {30,31,32} -> {888,889,890} at pos 6!
    std::vector<int32_t> req_a = {
        1, 2, 3, 10, 11, 12, 700, 701, 702, 4, 5, 10, 11
    };
    int32_t out[4]{};
    const int na = r.propose(req_a.data(), static_cast<int>(req_a.size()), 12, 3, out);
    check(na == 3 && out[0] == 700 && out[1] == 701 && out[2] == 702,
          "#132 rewrite: initial request A matches {700,701,702}");

    const uint64_t inv_before = r.invalidation_count();
    std::vector<int32_t> req_b = {
        9, 8, 7, 30, 31, 32, 888, 889, 890, 4, 5, 30, 31
    };
    check(req_b.size() == req_a.size(), "#132 rewrite: req_b has exact same length as req_a");
    g_hot_allocs.store(0, std::memory_order_relaxed);
    g_track_allocs.store(true, std::memory_order_relaxed);
    const int nb = r.propose(req_b.data(), static_cast<int>(req_b.size()), 32, 3, out);
    g_track_allocs.store(false, std::memory_order_relaxed);
    check(g_hot_allocs.load(std::memory_order_relaxed) == 0u,
          "#132 rewrite: same-length invalidation + rebuild performs 0 heap allocations");
    check(r.invalidation_count() > inv_before && nb == 3 && out[0] == 888 && out[1] == 889 && out[2] == 890,
          "#132 rewrite: same-length rewrite automatically invalidates stale index and finds new {888,889,890}");

    // 2) Longer in-place rewrite WITHOUT caller calling reset():
    const uint64_t inv_before2 = r.invalidation_count();
    std::vector<int32_t> req_c = {
        99, 98, 97, 40, 41, 42, 601, 602, 603, 50, 51, 52, 53, 40, 41
    };
    check(req_c.size() > req_b.size(), "#132 rewrite: req_c is strictly longer than req_b");
    const int nc = r.propose(req_c.data(), static_cast<int>(req_c.size()), 42, 3, out);
    check(r.invalidation_count() > inv_before2 && nc == 3 && out[0] == 601 && out[1] == 602 && out[2] == 603,
          "#132 rewrite: longer rewrite automatically invalidates stale index and finds new {601,602,603}");

    // 3) Large-prefix (>32 tokens) isolated interior mutation at an unsampled offset:
    //    Negative test: without epoch bump/reset(), O(1) anchors only inspect 32 sampled positions,
    //    so a caller that mutates an unsampled interior trigram in-place MUST bump epoch / call reset().
    //    Positive test: bumping epoch via propose(..., epoch+1) or reset(epoch+1) immediately invalidates
    //    and discovers the newly rewritten interior trigram with 0 heap allocations!
    std::vector<int32_t> large(200, 1000);
    for (int i = 0; i < 200; ++i) large[static_cast<size_t>(i)] = 10000 + i;
    // Choose an unsampled interior position (stride for len=200 is floor(i*184/16)+8 -> 8,19,31,42,...; pos 12..15 is unsampled).
    large[198] = 777;
    large[199] = 778;
    r.reset(10u);
    check(r.propose(large.data(), static_cast<int>(large.size()), 779, 3, out, nullptr, 10u) == 0,
          "#132 epoch: trigram {777,778,779} absent at epoch 10");

    // Mutate unsampled interior positions [11..16] in place without changing length or anchors.
    large[11] = 777;
    large[12] = 778;
    large[13] = 779;
    large[14] = 9001;
    large[15] = 9002;
    large[16] = 9003;
    // Negative contract check: same epoch=10 without reset does not rescan unsampled interior offset.
    const int n_same_epoch = r.propose(large.data(), static_cast<int>(large.size()), 779, 3, out, nullptr, 10u);
    check(n_same_epoch == 0,
          "#132 epoch negative: unsampled interior mutation under unchanged epoch is not rescanned");

    // Positive contract check: bumping epoch to 11 triggers O(1) invalidation + full re-index with 0 allocs!
    g_hot_allocs.store(0, std::memory_order_relaxed);
    g_track_allocs.store(true, std::memory_order_relaxed);
    const int n_new_epoch = r.propose(large.data(), static_cast<int>(large.size()), 779, 3, out, nullptr, 11u);
    g_track_allocs.store(false, std::memory_order_relaxed);
    check(g_hot_allocs.load(std::memory_order_relaxed) == 0u,
          "#132 epoch positive: epoch-driven invalidation + rebuild performs 0 heap allocations");
    check(n_new_epoch == 3 && out[0] == 9001 && out[1] == 9002 && out[2] == 9003 && r.epoch() == 11u,
          "#132 epoch positive: epoch bump invalidates and recovers interior rewrite {9001,9002,9003}");

    // Explicit reset(12) clears indexed state cleanly and updates epoch.
    r.reset(12u);
    check(r.indexed_len() == 0 && r.epoch() == 12u, "#132 epoch: explicit reset() clears index and updates epoch");
}

struct SeqReplayMetrics {
    int generated_tokens = 0;         // Exact count of target tokens produced after prompt_len
    int verify_steps = 0;             // Actual target-model forward/verify iterations (fewer = faster!)
    int proposed_steps = 0;           // Verify steps where drafter emitted >= 1 draft token
    int total_proposed_tokens = 0;    // Total draft tokens proposed (proposal verification cost)
    int committed_accepted_tokens = 0;// Non-overlapping sequential accepted draft tokens
    int wasted_draft_tokens = 0;      // total_proposed_tokens - committed_accepted_tokens
    double tokens_per_step = 1.0;     // generated_tokens / verify_steps
    double mean_ns = 0.0;
    size_t mem_bytes = 0;
};

template <typename ProposeFn>
SeqReplayMetrics run_sequential_verifier_loop(const std::vector<int32_t>& seq,
                                              int prompt_len,
                                              int max_draft,
                                              size_t mem_bytes,
                                              ProposeFn&& propose_fn) {
    SeqReplayMetrics m{};
    m.mem_bytes = mem_bytes;
    const int total = static_cast<int>(seq.size());
    // seq[prompt_len] is the first generated token (from prompt prefill);
    // remaining tokens seq[prompt_len + 1 .. total - 1] are produced by sequential verify steps!
    // Each verify step starts with committed prefix seq[0 .. pos] (cur_tok = seq[pos]),
    // verifies nd draft tokens against seq[pos + 1 .. pos + nd], accepts `acc` tokens,
    // emits 1 bonus target token at seq[pos + 1 + acc], and advances pos += 1 + acc!
    int pos = prompt_len;
    int32_t draft[kMaxDraftCap]{};
    double sum_ns = 0.0;
    int committed_generated = 0;

    while (pos + 1 < total) {
        const int32_t cur_tok = seq[static_cast<size_t>(pos)];
        const int remaining = (total - 1) - pos;
        const int step_cap = std::min(max_draft, remaining);

        const auto t0 = std::chrono::steady_clock::now();
        const int nd = propose_fn(seq.data(), pos, cur_tok, step_cap, draft);
        const auto t1 = std::chrono::steady_clock::now();
        sum_ns += std::chrono::duration<double, std::nano>(t1 - t0).count();

        ++m.verify_steps;
        int acc = 0;
        if (nd > 0) {
            ++m.proposed_steps;
            m.total_proposed_tokens += nd;
            while (acc < nd && pos + 1 + acc < total &&
                   draft[acc] == seq[static_cast<size_t>(pos + 1 + acc)]) {
                ++acc;
            }
            m.committed_accepted_tokens += acc;
            m.wasted_draft_tokens += (nd - acc);
        }
        // True sequential speculative step advance: `acc` accepted draft tokens + 1 target bonus token!
        const int advance = std::min(1 + acc, remaining);
        pos += advance;
        committed_generated += advance;
    }

    m.generated_tokens = (total - 1) - prompt_len;
    check(committed_generated == m.generated_tokens,
          "#132 replay invariant: sum(1 + acc) equals exact generated token count");
    check(m.committed_accepted_tokens <= m.generated_tokens,
          "#132 replay invariant: committed accepted tokens never exceed generated tokens");
    m.tokens_per_step = m.verify_steps > 0
        ? static_cast<double>(m.generated_tokens) / static_cast<double>(m.verify_steps)
        : 1.0;
    m.mean_ns = m.verify_steps > 0 ? sum_ns / static_cast<double>(m.verify_steps) : 0.0;
    return m;
}

SeqReplayMetrics run_runtime_prompt_lookup_replay(const std::vector<int32_t>& seq,
                                                  int prompt_len,
                                                  int ngram_n,
                                                  int max_draft,
                                                  bool allow_bigram_fallback) {
    b70::RuntimePromptLookup base;
    base.configure(max_draft, ngram_n, static_cast<int>(seq.size()) + 16, allow_bigram_fallback);
    base.sync(seq.data(), prompt_len);
    return run_sequential_verifier_loop(
        seq, prompt_len, max_draft, base.followers_capacity_bytes(),
        [&](const int32_t* h, int len, int32_t cur, int cap, int32_t* out) {
            return base.propose(h, len, cur, cap, out);
        });
}

SeqReplayMetrics run_ranker_replay(const std::vector<int32_t>& seq,
                                   int prompt_len,
                                   int max_candidates,
                                   int ngram_n = 3,
                                   int max_draft = 7,
                                   size_t table_buckets = 16384u) {
    RankerConfig cfg{};
    cfg.enabled = true;
    cfg.ngram_n = ngram_n;
    cfg.max_candidates = max_candidates;
    cfg.max_left_context = 32;
    cfg.max_draft = max_draft;
    cfg.min_draft = 1;
    cfg.vocab_limit = 250000;
    // Size buckets to keep <=50% load factor (matching RuntimePromptLookup's 2*max_ctx rule!).
    size_t min_buckets = table_buckets;
    while (min_buckets < seq.size() * 2u && min_buckets < (size_t{1} << 20)) min_buckets <<= 1u;
    cfg.table_buckets = min_buckets;

    SuffixMatchRanker ranker;
    ranker.configure(cfg);
    ranker.sync(seq.data(), prompt_len);
    return run_sequential_verifier_loop(
        seq, prompt_len, max_draft, ranker.memory_bytes(),
        [&](const int32_t* h, int len, int32_t cur, int cap, int32_t* out) {
            return ranker.propose(h, len, cur, cap, out);
        });
}

// Deterministic realistic fixtures:
// 1) Code-edit: 6 functions sharing common boilerplate n-grams ("if (", "return ", "const auto&"),
//    then generation edits functions #0..#2 (each shadowed by #3..#5 in latest-only lookup).
std::pair<std::vector<int32_t>, int> build_code_edit_fixture() {
    std::vector<int32_t> seq;
    auto push_fn = [&](int fn_id, int body_base, bool modified_tail) {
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
    for (int f = 0; f < 3; ++f) push_fn(f, 2000 + f * 200, (f == 2));
    return {seq, prompt_len};
}

// 2) JSON-tool fixture: 6 tool calls sharing identical JSON envelope n-grams, then repeating #0..#2.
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

// 3) Long-context multi-turn (16K tokens): target paragraphs appear early, followed by 15K tokens
//    containing 5 decoy occurrences of the same common 3-gram intro with different continuations.
std::pair<std::vector<int32_t>, int> build_long_multiturn_fixture() {
    std::vector<int32_t> seq;
    seq.reserve(16600u);
    auto push_para = [&](int tag, int body_base) {
        for (int i = 0; i < 8; ++i) seq.push_back(9000 + tag * 40 + i);
        seq.insert(seq.end(), {70, 71, 72});
        for (int i = 0; i < 24; ++i) seq.push_back(body_base + i);
    };
    push_para(0, 20000);
    push_para(1, 21000);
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

    // Use max_draft=7 so comparison vs b70::RuntimePromptLookup (capped at 7) is 100% apples-to-apples!
    constexpr int kN = 3;
    constexpr int kDraft = 7;

    std::printf("=== #132 Sequential Speculative Replay (advance=1+acc, n=%d, max_draft=%d) ===\n", kN, kDraft);
    for (const auto& b : benches) {
        const auto rpl_no2 = run_runtime_prompt_lookup_replay(b.data.first, b.data.second, kN, kDraft, false);
        const auto rpl_bi  = run_runtime_prompt_lookup_replay(b.data.first, b.data.second, kN, kDraft, true);
        const auto m1 = run_ranker_replay(b.data.first, b.data.second, 1, kN, kDraft);
        const auto m4 = run_ranker_replay(b.data.first, b.data.second, 4, kN, kDraft);
        const auto m8 = run_ranker_replay(b.data.first, b.data.second, 8, kN, kDraft);

        const double step_save_vs_rpl = 100.0 *
            (static_cast<double>(rpl_no2.verify_steps - m8.verify_steps) /
             static_cast<double>(rpl_no2.verify_steps));
        std::printf("  %-18s (gen=%d toks):\n", b.name, m8.generated_tokens);
        std::printf("    RuntimePromptLookup(3g)   : steps=%2d  acc=%3d  prop=%3d  waste=%2d  tok/step=%.2f  mean=%.0fns  mem=%zuKiB\n",
                    rpl_no2.verify_steps, rpl_no2.committed_accepted_tokens, rpl_no2.total_proposed_tokens,
                    rpl_no2.wasted_draft_tokens, rpl_no2.tokens_per_step, rpl_no2.mean_ns, rpl_no2.mem_bytes / 1024u);
        std::printf("    RuntimePromptLookup(3+2g) : steps=%2d  acc=%3d  prop=%3d  waste=%2d  tok/step=%.2f  mean=%.0fns  mem=%zuKiB\n",
                    rpl_bi.verify_steps, rpl_bi.committed_accepted_tokens, rpl_bi.total_proposed_tokens,
                    rpl_bi.wasted_draft_tokens, rpl_bi.tokens_per_step, rpl_bi.mean_ns, rpl_bi.mem_bytes / 1024u);
        std::printf("    SuffixMatchRanker K=1     : steps=%2d  acc=%3d  prop=%3d  waste=%2d  tok/step=%.2f  mean=%.0fns\n",
                    m1.verify_steps, m1.committed_accepted_tokens, m1.total_proposed_tokens,
                    m1.wasted_draft_tokens, m1.tokens_per_step, m1.mean_ns);
        std::printf("    SuffixMatchRanker K=4     : steps=%2d  acc=%3d  prop=%3d  waste=%2d  tok/step=%.2f  mean=%.0fns\n",
                    m4.verify_steps, m4.committed_accepted_tokens, m4.total_proposed_tokens,
                    m4.wasted_draft_tokens, m4.tokens_per_step, m4.mean_ns);
        std::printf("    SuffixMatchRanker K=8     : steps=%2d  acc=%3d  prop=%3d  waste=%2d  tok/step=%.2f  mean=%.0fns  (steps %+.1f%% vs RPL-3g, mem=%zuKiB)\n",
                    m8.verify_steps, m8.committed_accepted_tokens, m8.total_proposed_tokens,
                    m8.wasted_draft_tokens, m8.tokens_per_step, m8.mean_ns, -step_save_vs_rpl, m8.mem_bytes / 1024u);

        // Exact sequential invariants (apples-to-apples 3-gram vs 3-gram):
        // K=1 reproduces RuntimePromptLookup(3g) identically when sized at <=50% load factor,
        // and K=8 strictly reduces verify_steps AND wasted_draft_tokens while increasing committed accepted tokens!
        // (RuntimePromptLookup(3+2g) is also printed honestly above to show the orthogonal 2-gram fallback effect.)
        check(m1.verify_steps == rpl_no2.verify_steps &&
                  m1.committed_accepted_tokens == rpl_no2.committed_accepted_tokens,
              "#132 sequential: K=1 matches exact RuntimePromptLookup(3g) baseline");
        check(m8.verify_steps < rpl_no2.verify_steps,
              "#132 sequential: K=8 strictly reduces target verify steps vs RuntimePromptLookup(3g)");
        check(m8.committed_accepted_tokens > rpl_no2.committed_accepted_tokens,
              "#132 sequential: K=8 strictly increases sequential committed accepted tokens vs RuntimePromptLookup(3g)");
        check(m8.wasted_draft_tokens < rpl_no2.wasted_draft_tokens,
              "#132 sequential: K=8 strictly reduces wasted draft proposals vs RuntimePromptLookup(3g)");
    }
}

void test_concurrent_tsan() {
    const auto [seq, prompt_len] = build_code_edit_fixture();
    std::atomic<int> errors{0};
    std::vector<std::thread> threads;
    for (int t = 0; t < 4; ++t) {
        threads.emplace_back([&, t]() {
            const auto m = run_ranker_replay(seq, prompt_len, (t % 2 == 0) ? 4 : 8, 3, 7);
            if (m.committed_accepted_tokens <= 0 || m.verify_steps <= 0) {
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
    test_same_length_rewrite_and_epoch_recycle_invalidation();
    run_replay_benchmarks();
    test_concurrent_tsan();

    const int checks = g_checks.load(std::memory_order_acquire);
    const int failures = g_failures.load(std::memory_order_acquire);
    if (failures == 0) {
        std::printf("SUFFIX_MATCH_RANKER_132 PASS checks=%d failures=0\n", checks);
        return 0;
    }
    std::fprintf(stderr, "SUFFIX_MATCH_RANKER_132 FAIL checks=%d failures=%d\n", checks, failures);
    return 1;
}
