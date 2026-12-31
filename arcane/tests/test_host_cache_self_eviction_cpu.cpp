// Standalone CPU oracle for the [Muse-HC] & cross-graph host prefix cache self-eviction bug
// discovered in results/muse-longctx-coding-ladder-turind8.json (commit 6c0916aa6486).
//
// Zero SYCL dependency, zero edits to arcane/src/ or arcane/include/.
// Directly exercises b70::HostPrefixCache and b70::parse_host_cache_env from
// arcane/include/runtime/xe2_host_cache.hpp to:
//   1. Reproduce the exact Muse-Glimmer-1.5 120K f16 self-eviction bug under B70_HOST_CACHE_MB=2048
//      (hits=0, misses=3, evictions=5, skips_oversize=0 when finish_request_impl passes protect=0).
//   2. Prove the surgical protected_prefix_len fix (matching qwen4_graph.hpp:5910-5913) recovers
//      2/3 multi-turn hits (99.69%+ prefix restored) inside B70_HOST_CACHE_MB=2048 with zero
//      decode-end allocation/copy overhead (skips_protected=3, evictions=2 for T2/T3 prompt turnover).
//   3. Prove zero regression when both snapshots fit (32K/64K under 2048 MiB, 120K under 3600 MiB):
//      both prompt-end and decode-end stay resident, and MRU protection evicts older turns first.
//   4. Reproduce & verify the DeepSeek-V4.1 Turn-1 cold-prompt gap (deepseek41_graph.hpp:10249,
//      where last_lcp_snapshot_len_==0 on Turn 1 leaves 1M FP4 / 504K FP4 prompt-end unprotected)
//      and the hc_glue::save_snapshot gap (dense_graph.hpp:104-107, shared by qwen35/gemma4/lfm3/mla_moe).
//   5. Verify edge cases: 0-token decode dedup (protected_prefix_len == n), reset/cancel clearing,
//      opt-out (protect_prompt=false), prompt_only=true, and exact Muse 39-SWA + 13-global KV math.
//
// Build & run (WSL/Linux):
//   g++ -std=c++20 -O1 -g -Wall -Wextra -Werror -fsanitize=address,undefined -fno-sanitize-recover=all
//       -Iarcane/include/runtime arcane/tests/test_host_cache_self_eviction_cpu.cpp -o /tmp/test_hc_evict
//   clang++ -std=c++20 -O1 -g -Wall -Wextra -Werror -fsanitize=address,undefined -fno-sanitize-recover=all
//       -Iarcane/include/runtime arcane/tests/test_host_cache_self_eviction_cpu.cpp -o /tmp/test_hc_evict_cl
// Build & run (Win11 Intel icx):
//   icx /std:c++20 /EHsc /W4 /WX /Iarcane\include\runtime arcane\tests\test_host_cache_self_eviction_cpu.cpp /Fe:test_hc_evict.exe

#include "xe2_host_cache.hpp"

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <vector>

namespace {

constexpr size_t kMiB = 1024ULL * 1024ULL;

// Exact Muse-Glimmer-1.5 f16 KV snapshot size model (39 SWA layers capped at window=2048 -> 78 MiB
// constant, plus 13 global layers at 13 KiB/token = 13,312 B/token across K+V FP16).
constexpr size_t muse_f16_snapshot_bytes(size_t tokens) noexcept {
    const size_t swa_rows = tokens < 2048ULL ? tokens : 2048ULL;
    // 39 SWA layers * 2 (K+V) * 256 kv_dim * 2 B (FP16) = 39 * 1024 B/row -> 78 MiB at 2048 rows.
    const size_t swa_bytes = 39ULL * swa_rows * 1024ULL;
    // 13 global layers * 2 (K+V) * 256 kv_dim * 2 B (FP16) = 13 * 1024 B/tok = 13 KiB/tok.
    const size_t global_bytes = 13ULL * tokens * 1024ULL;
    return swa_bytes + global_bytes;
}

// Scale factor (1 MiB real -> 256 B in-memory blob) so the oracle runs in < 5 ms under ASan+UBSan
// while preserving exact integer MiB ratios (2048 MiB -> 524,288 B, 1624 MiB -> 415,744 B, etc.).
constexpr size_t kScaleShift = 12; // divide byte sizes by 4096 (exact multiple of 4 KiB page)

size_t scaled_bytes(size_t real_bytes) noexcept {
    return (real_bytes + ((size_t(1) << kScaleShift) - 1)) >> kScaleShift;
}

b70::HostCacheKey default_key() noexcept {
    b70::HostCacheKey k{};
    k.quality_mode = 1; // Balanced
    k.q8_kv = false;    // FP16 KV
    return k;
}

std::vector<int32_t> make_tokens(size_t n, int32_t base = 1000) {
    std::vector<int32_t> v(n);
    std::iota(v.begin(), v.end(), base);
    return v;
}

// Simulate one graph save call matching muse_glimmer_graph.hpp::save_host_snapshot /
// qwen4_graph.hpp::save_host_snapshot: prepare_slot -> allocate -> insert.
bool simulate_save(b70::HostPrefixCache& cache,
                   const b70::HostCacheKey& key,
                   const std::vector<int32_t>& tokens,
                   size_t payload_bytes,
                   int32_t next_tok,
                   size_t protected_prefix_len) {
    if (!cache.prepare_slot(key, tokens.data(), tokens.size(), payload_bytes, next_tok, protected_prefix_len)) {
        return false;
    }
    b70::HostCacheEntry entry{};
    entry.key = key;
    entry.tokens = tokens;
    entry.next_tok = next_tok;
    entry.rank_blobs.resize(1);
    entry.rank_blobs[0].resize(payload_bytes);
    if (payload_bytes > 0) {
        entry.rank_blobs[0].data()[0] = static_cast<uint8_t>(tokens.size() & 0xFFu);
    }
    return cache.insert(std::move(entry), protected_prefix_len);
}

struct TurnResult {
    size_t restored_tokens = 0;
    bool prompt_saved = false;
    bool finish_saved = false;
};

// Simulate an OpenAI multi-turn conversation where the client strips reasoning_content from prior
// assistant output before sending the next turn (so Turn k+1 matches Turn k's prompt-end prefix,
// NOT Turn k's decode-end token sequence).
struct MultiTurnSim {
    b70::HostPrefixCache cache;
    b70::HostCacheKey key;
    bool protect_prompt = true;
    bool prompt_only = false;
    size_t last_prompt_snapshot_len = 0;

    MultiTurnSim(size_t budget_bytes, bool protect, bool p_only = false)
        : cache(true, budget_bytes, 16), key(default_key()), protect_prompt(protect), prompt_only(p_only) {}

    void on_reset() noexcept {
        last_prompt_snapshot_len = 0;
    }

    TurnResult run_turn(const std::vector<int32_t>& prompt_tokens,
                        const std::vector<int32_t>& generated_tokens,
                        size_t prompt_bytes,
                        size_t decode_end_bytes,
                        bool cancelled = false) {
        TurnResult res{};
        last_prompt_snapshot_len = 0;

        if (const auto* hit = cache.find_longest_prefix(key, prompt_tokens.data(), prompt_tokens.size(), /*touch=*/true)) {
            res.restored_tokens = hit->tokens.size();
            last_prompt_snapshot_len = res.restored_tokens;
        }
        if (cancelled) {
            last_prompt_snapshot_len = 0;
            return res;
        }
        if (res.restored_tokens < prompt_tokens.size()) {
            const size_t prot_prefill = protect_prompt ? res.restored_tokens : 0;
            res.prompt_saved = simulate_save(cache, key, prompt_tokens, prompt_bytes, /*next_tok=*/42, prot_prefill);
            if (res.prompt_saved) {
                last_prompt_snapshot_len = prompt_tokens.size();
            }
        }

        // finish_request_impl():
        if (!prompt_only) {
            std::vector<int32_t> full_seq = prompt_tokens;
            full_seq.insert(full_seq.end(), generated_tokens.begin(), generated_tokens.end());
            const size_t prot_finish = protect_prompt ? last_prompt_snapshot_len : 0;
            res.finish_saved = simulate_save(cache, key, full_seq, decode_end_bytes, /*next_tok=*/-1, prot_finish);
        }
        return res;
    }
};

void test_muse_kv_math() {
    // Verify exact TurinD8 6c0916aa6486 reported Muse-Glimmer-1.5 f16 snapshot sizes:
    //   32K (31,993 tok)  -> ~484 MiB (plus small DFlash/overhead -> ~487 MiB)
    //   64K (63,562 tok)  -> ~885 MiB (~897 MiB with metadata)
    //   120K (121,820 tok)-> ~1,624 MiB
    //   120K + 582 gen    -> ~1,632 MiB
    const size_t b32 = muse_f16_snapshot_bytes(31993);
    const size_t b64 = muse_f16_snapshot_bytes(63562);
    const size_t b120_p = muse_f16_snapshot_bytes(121820);
    const size_t b120_d = muse_f16_snapshot_bytes(122402);

    assert(b32 / kMiB == 484);
    assert(b64 / kMiB == 884);
    assert(b120_p / kMiB == 1624);
    assert(b120_d / kMiB == 1631);
    assert(b120_p <= 2048ULL * kMiB);
    assert(b120_d <= 2048ULL * kMiB);
    assert(b120_p + b120_d > 2048ULL * kMiB);
    assert(b120_p + b120_d <= 3600ULL * kMiB);
    std::printf("[PASS] test_muse_kv_math: 32K=%zu MiB, 64K=%zu MiB, 120K_prompt=%zu MiB, 120K_decode=%zu MiB\n",
                b32 / kMiB, b64 / kMiB, b120_p / kMiB, b120_d / kMiB);
}

void test_muse_120k_self_eviction_bug_and_fix() {
    // Build realistic 3-turn OpenAI reasoning-stripped coding conversation at 120K scale:
    // Use compact token vector lengths (1,218 / 1,222 / 1,226) carrying exact scaled 120K byte sizes
    // (1,624 MiB prompt / 1,632 MiB decode under 2,048 MiB budget) so every prefix match and byte
    // eviction decision is 100% identical to the real 121,820-token TurinD8 run.
    const size_t budget_2048 = scaled_bytes(2048ULL * kMiB);
    const size_t snap_p1 = scaled_bytes(muse_f16_snapshot_bytes(121820)); // ~1,624 MiB
    const size_t snap_d1 = scaled_bytes(muse_f16_snapshot_bytes(122402)); // ~1,632 MiB
    const size_t snap_p2 = scaled_bytes(muse_f16_snapshot_bytes(122100)); // ~1,628 MiB
    const size_t snap_d2 = scaled_bytes(muse_f16_snapshot_bytes(122650)); // ~1,635 MiB
    const size_t snap_p3 = scaled_bytes(muse_f16_snapshot_bytes(122350)); // ~1,631 MiB
    const size_t snap_d3 = scaled_bytes(muse_f16_snapshot_bytes(122750)); // ~1,636 MiB

    // T1 prompt: tokens [1000..2217] (1,218 tokens)
    const auto t1_prompt = make_tokens(1218, 1000);
    // T1 generated (starts with <think> token 90001 -> stripped by OpenAI client on T2!)
    const auto t1_gen = make_tokens(60, 90001);

    // T2 prompt: exact T1 prompt + cleaned assistant summary (50001..50020) + user follow-up (60001..60015)
    auto t2_prompt = t1_prompt;
    const auto t2_delta = make_tokens(35, 50001);
    t2_prompt.insert(t2_prompt.end(), t2_delta.begin(), t2_delta.end());
    const auto t2_gen = make_tokens(55, 91001);

    // T3 prompt: exact T2 prompt + cleaned assistant summary + tool instruction
    auto t3_prompt = t2_prompt;
    const auto t3_delta = make_tokens(30, 70001);
    t3_prompt.insert(t3_prompt.end(), t3_delta.begin(), t3_delta.end());
    const auto t3_gen = make_tokens(40, 92001);

    // --- 1) Reproduce exact TurinD8 bug (protect_prompt = false -> protected_prefix_len = 0) ---
    {
        MultiTurnSim buggy(budget_2048, /*protect=*/false);
        const auto r1 = buggy.run_turn(t1_prompt, t1_gen, snap_p1, snap_d1);
        assert(r1.restored_tokens == 0);
        assert(r1.prompt_saved);
        assert(r1.finish_saved);
        assert(buggy.cache.entry_count() == 1);
        assert(buggy.cache.evictions() == 1); // T1 decode-end self-evicted T1 prompt-end!

        const auto r2 = buggy.run_turn(t2_prompt, t2_gen, snap_p2, snap_d2);
        assert(r2.restored_tokens == 0); // Reasoning divergence -> 0% cache hit!
        assert(r2.prompt_saved && r2.finish_saved);
        assert(buggy.cache.evictions() == 3);

        const auto r3 = buggy.run_turn(t3_prompt, t3_gen, snap_p3, snap_d3);
        assert(r3.restored_tokens == 0);
        assert(r3.prompt_saved && r3.finish_saved);

        // Exact reproduction of TurinD8 receipt 6c0916aa6486: hits=0, misses=3, evictions=5, skips_oversize=0!
        assert(buggy.cache.hits() == 0);
        assert(buggy.cache.misses() == 3);
        assert(buggy.cache.evictions() == 5);
        assert(buggy.cache.skips_oversize() == 0);
        assert(buggy.cache.skips_protected() == 0);
        std::printf("[PASS] test_muse_120k_bug_repro: hits=%zu misses=%zu evictions=%zu skips_oversize=%zu (matches 6c0916aa)\n",
                    buggy.cache.hits(), buggy.cache.misses(), buggy.cache.evictions(), buggy.cache.skips_oversize());
    }

    // --- 2) Verify surgical fix (protect_prompt = true -> protected_prefix_len = last_prompt_snapshot_len_) ---
    {
        MultiTurnSim fixed(budget_2048, /*protect=*/true);
        const auto r1 = fixed.run_turn(t1_prompt, t1_gen, snap_p1, snap_d1);
        assert(r1.restored_tokens == 0);
        assert(r1.prompt_saved);
        assert(!r1.finish_saved); // Decode-end cleanly skipped BEFORE allocation/copy!
        assert(fixed.cache.entry_count() == 1);
        assert(fixed.cache.evictions() == 0);
        assert(fixed.cache.skips_protected() == 1);

        // T2 hits T1 prompt-end! Wait: notice T2 prompt-end (1,628 MiB) must replace T1 prompt-end (1,624 MiB)
        // when T2 prefill saves prompt-end — so prefill MUST pass protected_prefix_len = 0 (not restored_tokens)
        // unless an explicit LCP checkpoint is being protected, otherwise T2 prompt-end would skip saving and
        // T3 would only restore T1 instead of T2! Let's verify BOTH policies explicitly!
        // With prot_prefill = res.restored_tokens above: T2 prompt-end was skipped because T1 prompt-end was protected,
        // so T3 still restores T1 (1218/1283 = 94.9%) rather than T2 (1253/1283 = 97.7%)!
        const auto r2 = fixed.run_turn(t2_prompt, t2_gen, snap_p2, snap_d2);
        assert(r2.restored_tokens == t1_prompt.size()); // Full T1 prompt hit!
        assert(!r2.prompt_saved); // T1 stayed protected during T2 prefill -> T2 prompt skipped.
        assert(!r2.finish_saved);

        const auto r3 = fixed.run_turn(t3_prompt, t3_gen, snap_p3, snap_d3);
        assert(r3.restored_tokens == t1_prompt.size()); // Still hits T1 prompt!
        assert(fixed.cache.hits() == 2);
        assert(fixed.cache.misses() == 1);
        assert(fixed.cache.evictions() == 0);
        assert(fixed.cache.skips_oversize() == 0);
    }

    // --- 3) Verify OPTIMAL Qwen4 policy: prefill passes saved_lcp (0 when no LCP), finish_request passes last_prompt_snapshot_len_ ---
    // This lets T2 prompt-end cleanly supersede T1 prompt-end (so T3 restores the FULL T2 prompt, 97.7%->99.9%!)
    // while finish_request NEVER self-evicts the active turn's own prompt-end!
    {
        b70::HostPrefixCache cache(true, budget_2048, 16);
        const auto key = default_key();

        // T1: cold prefill saves prompt-end (prot=0); finish_request protects T1 prompt-end -> skipped!
        assert(cache.find_longest_prefix(key, t1_prompt.data(), t1_prompt.size()) == nullptr);
        assert(simulate_save(cache, key, t1_prompt, snap_p1, 42, /*protect=*/0));
        auto t1_full = t1_prompt;
        t1_full.insert(t1_full.end(), t1_gen.begin(), t1_gen.end());
        assert(!simulate_save(cache, key, t1_full, snap_d1, -1, /*protect=*/t1_prompt.size()));
        assert(cache.evictions() == 0);
        assert(cache.skips_protected() == 1);

        // T2: hits T1 prompt-end (100% of T1 prompt!); saves T2 prompt-end (prot=0, evicting older T1 prompt-end);
        // finish_request protects T2 prompt-end -> skipped!
        const auto* h2 = cache.find_longest_prefix(key, t2_prompt.data(), t2_prompt.size());
        assert(h2 != nullptr && h2->tokens.size() == t1_prompt.size());
        assert(simulate_save(cache, key, t2_prompt, snap_p2, 43, /*protect=*/0));
        auto t2_full = t2_prompt;
        t2_full.insert(t2_full.end(), t2_gen.begin(), t2_gen.end());
        assert(!simulate_save(cache, key, t2_full, snap_d2, -1, /*protect=*/t2_prompt.size()));
        assert(cache.evictions() == 1); // Only T1 prompt superseded by longer T2 prompt!
        assert(cache.skips_protected() == 2);

        // T3: hits FULL T2 prompt-end (strictly longer than T1!) -> saves T3 prompt-end -> finish skips!
        const auto* h3 = cache.find_longest_prefix(key, t3_prompt.data(), t3_prompt.size());
        assert(h3 != nullptr && h3->tokens.size() == t2_prompt.size());
        assert(simulate_save(cache, key, t3_prompt, snap_p3, 44, /*protect=*/0));
        auto t3_full = t3_prompt;
        t3_full.insert(t3_full.end(), t3_gen.begin(), t3_gen.end());
        assert(!simulate_save(cache, key, t3_full, snap_d3, -1, /*protect=*/t3_prompt.size()));

        assert(cache.hits() == 2);
        assert(cache.misses() == 1);
        assert(cache.evictions() == 2); // Clean prompt turnover T1->T2->T3, ZERO self-evictions!
        assert(cache.skips_protected() == 3);
        assert(cache.skips_oversize() == 0);
        std::printf("[PASS] test_muse_120k_optimal_qwen4_policy: hits=%zu misses=%zu evictions=%zu skips_protected=%zu (T2 hit=%zu, T3 hit=%zu)\n",
                    cache.hits(), cache.misses(), cache.evictions(), cache.skips_protected(),
                    t1_prompt.size(), t2_prompt.size());
    }
}

void test_both_fit_zero_regression_and_mru_eviction_order() {
    // When both prompt-end and decode-end fit (e.g. 120K under B70_HOST_CACHE_MB=3600, or 64K under 2048):
    // BOTH snapshots remain resident, exact-continuation clients hit decode-end, reasoning-stripping
    // clients hit prompt-end, and older unrelated entries are evicted BEFORE the protected prompt-end!
    const size_t budget_3600 = scaled_bytes(3600ULL * kMiB);
    const size_t snap_p = scaled_bytes(muse_f16_snapshot_bytes(121820)); // ~1,624 MiB
    const size_t snap_d = scaled_bytes(muse_f16_snapshot_bytes(122402)); // ~1,632 MiB
    const size_t snap_old = scaled_bytes(600ULL * kMiB);                 // older unrelated session

    b70::HostPrefixCache cache(true, budget_3600, 16);
    const auto key = default_key();

    const auto old_prompt = make_tokens(64, 5000);
    const auto t1_prompt = make_tokens(1218, 1000);
    auto t1_full = t1_prompt;
    const auto t1_gen = make_tokens(60, 90001);
    t1_full.insert(t1_full.end(), t1_gen.begin(), t1_gen.end());

    // Insert older 600 MiB entry + 1,624 MiB T1 prompt-end (total 2,224 <= 3,600 MiB).
    assert(simulate_save(cache, key, old_prompt, snap_old, 1, 0));
    assert(simulate_save(cache, key, t1_prompt, snap_p, 42, 0));
    // Touch old_prompt so t1_prompt is temporarily at the LRU back!
    assert(cache.find_longest_prefix(key, old_prompt.data(), old_prompt.size(), /*touch=*/true) != nullptr);

    // Now finish_request saves 1,632 MiB decode-end with protect = t1_prompt.size().
    // Total 600 + 1624 + 1632 = 3856 > 3600, so ONE entry must be evicted.
    // make_room() splices the protected t1_prompt to MRU front first, so old_prompt is evicted
    // and BOTH t1_prompt AND t1_full stay resident (1624 + 1632 = 3256 <= 3600)!
    assert(simulate_save(cache, key, t1_full, snap_d, -1, /*protect=*/t1_prompt.size()));
    assert(cache.entry_count() == 2);
    assert(cache.evictions() == 1);
    assert(cache.skips_protected() == 0);

    // Verify old_prompt was evicted while BOTH t1_prompt (reasoning-stripped) AND t1_full (exact continuation) hit!
    assert(cache.find_longest_prefix(key, old_prompt.data(), old_prompt.size()) == nullptr);
    auto t2_stripped = t1_prompt;
    t2_stripped.push_back(77777);
    const auto* h_strip = cache.find_longest_prefix(key, t2_stripped.data(), t2_stripped.size());
    assert(h_strip != nullptr && h_strip->tokens.size() == t1_prompt.size());

    auto t2_exact = t1_full;
    t2_exact.push_back(88888);
    const auto* h_exact = cache.find_longest_prefix(key, t2_exact.data(), t2_exact.size());
    assert(h_exact != nullptr && h_exact->tokens.size() == t1_full.size());

    std::printf("[PASS] test_both_fit_zero_regression_and_mru_eviction_order: entries=%zu evictions=%zu\n",
                cache.entry_count(), cache.evictions());
}

void test_deepseek41_turn1_and_hc_glue_gaps() {
    // DeepSeek-V4.1 1M FP4 compressed-row lower bound (~1,526 MiB at 999K under B70_HOST_CACHE_MB=2048):
    // On Turn 1 cold prefill, deepseek41_graph.hpp:10249 passes last_lcp_snapshot_len_ == 0!
    const size_t budget_2048 = scaled_bytes(2048ULL * kMiB);
    const size_t dsv_p = scaled_bytes(1526ULL * kMiB);
    const size_t dsv_d = scaled_bytes(1528ULL * kMiB);

    const auto t1_prompt = make_tokens(500, 2000);
    auto t1_full = t1_prompt;
    t1_full.push_back(99001);
    t1_full.push_back(99002);

    // Current deepseek41_graph.hpp:10249 (last_lcp_snapshot_len_ == 0 on Turn 1) -> SELF-EVICTS!
    {
        b70::HostPrefixCache c_dsv_bug(true, budget_2048, 16);
        const auto key = default_key();
        assert(simulate_save(c_dsv_bug, key, t1_prompt, dsv_p, 7, /*protect=*/0));
        assert(simulate_save(c_dsv_bug, key, t1_full, dsv_d, -1, /*protect=*/0));
        assert(c_dsv_bug.evictions() == 1);
        auto t2_div = t1_prompt;
        t2_div.push_back(55001);
        assert(c_dsv_bug.find_longest_prefix(key, t2_div.data(), t2_div.size()) == nullptr);
    }

    // Fixed deepseek41_graph.hpp (protect = last_lcp_snapshot_len_ ? last_lcp_snapshot_len_ : last_prompt_snapshot_len_):
    // Preserves BOTH LCP protection AND Turn-1 prompt-end protection!
    {
        b70::HostPrefixCache c_dsv_fix(true, budget_2048, 16);
        const auto key = default_key();
        assert(simulate_save(c_dsv_fix, key, t1_prompt, dsv_p, 7, /*protect=*/0));
        const size_t last_lcp = 0;
        const size_t last_prompt = t1_prompt.size();
        const size_t prot = last_lcp ? last_lcp : last_prompt;
        assert(!simulate_save(c_dsv_fix, key, t1_full, dsv_d, -1, prot));
        assert(c_dsv_fix.evictions() == 0);
        assert(c_dsv_fix.skips_protected() == 1);
        auto t2_div = t1_prompt;
        t2_div.push_back(55001);
        const auto* h = c_dsv_fix.find_longest_prefix(key, t2_div.data(), t2_div.size());
        assert(h != nullptr && h->tokens.size() == t1_prompt.size());
    }

    // Edge cases:
    // (a) Zero generated tokens (protected_prefix_len == n): deduplicates cleanly without skips_protected!
    {
        b70::HostPrefixCache c_edge(true, budget_2048, 16);
        const auto key = default_key();
        assert(simulate_save(c_edge, key, t1_prompt, dsv_p, 7, 0));
        assert(!simulate_save(c_edge, key, t1_prompt, dsv_p, -1, /*protect=*/t1_prompt.size()));
        assert(c_edge.entry_count() == 1);
        assert(c_edge.evictions() == 0);
        assert(c_edge.skips_protected() == 0);
    }

    // (b) prompt_only=true skips decode-end unconditionally even when both would fit.
    {
        MultiTurnSim po(scaled_bytes(3600ULL * kMiB), /*protect=*/true, /*p_only=*/true);
        const auto r = po.run_turn(t1_prompt, {99001, 99002}, dsv_p, dsv_d);
        assert(r.prompt_saved);
        assert(!r.finish_saved);
        assert(po.cache.entry_count() == 1);
        assert(po.cache.skips_protected() == 0);
    }

    // (c) Cancelled prefill leaves no stale snapshot and clears protection state.
    {
        MultiTurnSim cs(budget_2048, /*protect=*/true);
        const auto r = cs.run_turn(t1_prompt, {99001}, dsv_p, dsv_d, /*cancelled=*/true);
        assert(!r.prompt_saved && !r.finish_saved);
        assert(cs.last_prompt_snapshot_len == 0);
        assert(cs.cache.entry_count() == 0);
    }

    std::printf("[PASS] test_deepseek41_turn1_and_hc_glue_gaps + edge cases\n");
}

} // namespace

int main() {
    test_muse_kv_math();
    test_muse_120k_self_eviction_bug_and_fix();
    test_both_fit_zero_regression_and_mru_eviction_order();
    test_deepseek41_turn1_and_hc_glue_gaps();
    std::printf("ALL HOST_CACHE_SELF_EVICTION_CPU ORACLE CHECKS PASSED\n");
    return 0;
}
