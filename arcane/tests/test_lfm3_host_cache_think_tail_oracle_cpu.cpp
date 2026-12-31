// Standalone C++20 CPU oracle (zero SYCL, zero GPU) for Issue #817 / TurinD8 d1f6aaec84 Finding #2:
// LFM2.5-24B (`lfm2` / `lfm2moe` on Lfm3Graph) logged "[LFM3] Host prefix cache enabled
// (budget=1024 MiB, min_tokens=16, pageable)", yet got cached_tokens=0 (0.0%) across ALL 4 warm
// turns (32K T2/T3 & 64K T2/T3) despite snapshots being only ~293 MiB (32K) and ~572 MiB (64K).
//
// EXACT ROOT CAUSE (read-only verified against source):
//   1. `arcane/include/loaders/tokenizer.hpp:1203-1225` (`lfm2_chat_parts`) +
//      `arcane/serve/universal_server.py:17160-17166`:
//      - Turn k's generation prompt appends `<think>` (and `</think>\n` when thinking is off).
//      - Turn k+1's historical assistant turn (`i < last_user`, `keep_thinking=false`) strips
//        `<think>...</think>` and emits bare assistant content immediately after
//        `<|im_start|>assistant\n`.
//      - Thus Turn k+1 matches Turn k's prompt for 99.99% of tokens [0..cut) and diverges right
//        at `cut` (`<think>` vs first reply token).
//   2. `arcane/include/runtime/hc_glue.hpp:260-329` + `arcane/src/models/lfm3_graph.hpp:919-931` +
//      `arcane/include/runtime/xe2_host_cache.hpp:198-216`:
//      - `HostPrefixCache::find_longest_prefix()` requires an entry's ENTIRE token vector to be
//        a prefix of the incoming prompt (`std::equal(it->tokens.begin(), it->tokens.end(), tokens)`)
//        because LFM2.5's 30 ShortConv layers are recurrent and cannot rewind from `n` back to `cut`.
//      - Current `hc_glue::prefill()` only saves at `n` (after `<think></think>\n`) and
//        `finish_request()` only saves at `n + completion` (also after `<think></think>\n`).
//      - Neither saved entry is a prefix of Turn k+1 -> 0% cache hits on EVERY multi-turn chat!
//
// POST-v2.11 C++ FIX SPEC (100% lossless, zero prompt-token mutation):
//   - In `hc_glue::prefill()` (or `Lfm3Graph::prefill_tokens()`), detect trailing transient
//     generation-prompt think tail (`<think>` or `<think></think>\n`, `tail_len` in 1..4) so
//     `cut = n - tail_len >= min_tokens`.
//   - Split the final chunk at `cut`, call `save_snapshot(g, /*next_tok=*/-1)` at `cut` BEFORE
//     advancing recurrent ShortConv states through the transient think tail, then evaluate the
//     remaining `tail_len` tokens.
//   - Protect `cut` (`protected_prefix_len = cut`, matching Qwen4 `#811`) during the post-prefill
//     and `finish_request()` saves so large 64K (572 MiB) decode-end saves never self-evict the
//     reusable pre-`<think>` checkpoint inside a 1024 MiB budget.
//   - Optionally also wire `PrefixLcpTracker` into `hc_glue::prefill()` for non-chat shared prefixes.
//
// Triple-toolchain build & run:
//   Win11 MSVC : cl /std:c++20 /EHsc /W4 /WX /I arcane/include arcane/tests/test_lfm3_host_cache_think_tail_oracle_cpu.cpp
//   WSL g++    : g++ -std=c++20 -O2 -Wall -Wextra -Werror -I arcane/include arcane/tests/test_lfm3_host_cache_think_tail_oracle_cpu.cpp
//   WSL clang++: clang++ -std=c++20 -O2 -Wall -Wextra -Werror -I arcane/include arcane/tests/test_lfm3_host_cache_think_tail_oracle_cpu.cpp

#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable : 4456 4996)
#endif
#include "runtime/xe2_host_cache.hpp"
#ifdef _MSC_VER
#pragma warning(pop)
#endif

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

// Special token IDs mirroring LFM2.5 chat template structure.
constexpr int32_t kTokBos = 1;
constexpr int32_t kTokImStart = 6;
constexpr int32_t kTokImEnd = 7;
constexpr int32_t kTokUser = 10;
constexpr int32_t kTokAssistant = 11;
constexpr int32_t kTokNewline = 12;
constexpr int32_t kTokThinkOpen = 13;
constexpr int32_t kTokThinkClose = 14;

// Exact LFM2.5-24B-A2B-Q8_0 (L=40: 10 full-attn layers, 30 short-conv layers, kv_dim=512, n_embd=2048, d_conv=3)
// host snapshot byte accounting matching `Lfm3Graph::hc_visit` + `hc_glue::emit_kv`.
constexpr size_t kLfm25AttnLayers = 10;
constexpr size_t kLfm25ConvLayers = 30;
constexpr size_t kLfm25KvDim = 512;
constexpr size_t kLfm25Embd = 2048;
constexpr size_t kLfm25DConv = 3;

size_t lfm25_q8_snapshot_bytes(size_t pos) noexcept {
    // Per attn layer: K_q8 (pos * kv_dim) + K_sc (pos * kv_dim/32 * 2) + V_q8 + V_sc
    const size_t kv_per_tok = kLfm25AttnLayers * 2u * (kLfm25KvDim + (kLfm25KvDim / 32u) * 2u);
    const size_t conv_bytes = kLfm25ConvLayers * kLfm25DConv * kLfm25Embd * sizeof(float);
    return pos * kv_per_tok + conv_bytes;
}

// Detect trailing transient LFM2.5 generation-prompt think suffix:
//   - thinking=false (universal_server.py:17166): [<think>, </think>, \n] (or [<think>, </think>])
//   - thinking=true  (tokenizer.hpp:1225):        [<think>]
size_t detect_lfm2_transient_think_tail(const std::vector<int32_t>& toks) noexcept {
    const size_t n = toks.size();
    if (n >= 3 && toks[n - 3] == kTokThinkOpen && toks[n - 2] == kTokThinkClose && toks[n - 1] == kTokNewline) {
        return 3;
    }
    if (n >= 2 && toks[n - 2] == kTokThinkOpen && toks[n - 1] == kTokThinkClose) {
        return 2;
    }
    if (n >= 1 && toks[n - 1] == kTokThinkOpen) {
        return 1;
    }
    return 0;
}

// Bit-exact recurrent ShortConv + linear KV state model to verify 0-ULP state parity after restore.
struct MockLfm3State {
    uint64_t conv_hash = 0xcbf29ce484222325ull;
    std::vector<int32_t> kv_tokens;

    void reset() {
        conv_hash = 0xcbf29ce484222325ull;
        kv_tokens.clear();
    }

    void advance_one(int32_t tok) {
        // Order-sensitive recurrent state update (cannot be rewound from pos back to pos-3!).
        conv_hash ^= static_cast<uint64_t>(static_cast<uint32_t>(tok)) + 0x9e3779b97f4a7c15ull;
        conv_hash *= 0x100000001b3ull;
        kv_tokens.push_back(tok);
    }

    int32_t predict_next() const noexcept {
        return 1000 + static_cast<int32_t>(conv_hash & 0x7fffu);
    }

    b70::PageAlignedBuffer<uint8_t> serialize(size_t padded_bytes) const {
        const size_t need = std::max(padded_bytes, sizeof(uint64_t));
        b70::PageAlignedBuffer<uint8_t> buf;
        buf.resize(need);
        std::memcpy(buf.data(), &conv_hash, sizeof(uint64_t));
        return buf;
    }

    void restore(const b70::HostCacheEntry& entry) {
        assert(!entry.rank_blobs.empty());
        assert(entry.rank_blobs[0].count >= sizeof(uint64_t));
        std::memcpy(&conv_hash, entry.rank_blobs[0].data(), sizeof(uint64_t));
        kv_tokens = entry.tokens;
    }
};

struct PrefillOutcome {
    size_t restored = 0;
    size_t evaluated = 0;
    int32_t next_tok = -1;
    uint64_t final_conv_hash = 0;
};

struct MockLfm3Graph {
    b70::HostPrefixCache cache;
    b70::HostCacheKey key{};
    MockLfm3State state;
    size_t bytes_per_tok = 64;   // scaled down for fast CPU execution while testing exact LRU/budget math
    size_t conv_fixed_bytes = 64;
    bool enable_pre_think_cut = false;
    bool protect_cut_prefix = true;
    size_t last_cut_len = 0;

    MockLfm3Graph(bool enabled, size_t max_bytes, size_t min_tokens, bool pre_think_cut)
        : cache(enabled, max_bytes, min_tokens), enable_pre_think_cut(pre_think_cut) {
        key.quality_mode = 1;
        key.q8_kv = true;
    }

    size_t snap_bytes(size_t pos) const noexcept { return pos * bytes_per_tok + conv_fixed_bytes; }

    bool save_current(int32_t next_tok, size_t protect_len = 0) {
        const size_t pos = state.kv_tokens.size();
        if (!cache.enabled() || pos < cache.min_tokens()) return false;
        const size_t total = snap_bytes(pos);
        if (!cache.prepare_slot(key, state.kv_tokens.data(), pos, total, next_tok, protect_len)) return false;
        b70::HostCacheEntry e;
        e.key = key;
        e.tokens = state.kv_tokens;
        e.next_tok = next_tok;
        e.rank_blobs.resize(1);
        e.rank_blobs[0] = state.serialize(total);
        return cache.insert(std::move(e), protect_len);
    }

    PrefillOutcome run_prefill(const std::vector<int32_t>& prompt, bool sampling = false) {
        state.reset();
        last_cut_len = 0;
        const size_t n = prompt.size();
        // #817 c1: Derive the reusable pre-think cut boundary deterministically from `prompt` on EVERY
        // prefill (including exact-hit retries after an aborted prefill or already-saved cut hits), so
        // `finish_request()` always protects `cut` against LRU self-eviction under tight budgets.
        size_t derived_cut = 0;
        if (enable_pre_think_cut) {
            const size_t tail = detect_lfm2_transient_think_tail(prompt);
            if (tail > 0 && n > tail && (n - tail) >= cache.min_tokens()) {
                derived_cut = n - tail;
                last_cut_len = derived_cut;
            }
        }
        const size_t lookup_n = sampling && n > 0 ? n - 1 : n;
        size_t restored = 0;
        int32_t next_tok = -1;

        if (cache.enabled() && lookup_n > 0) {
            const b70::HostCacheEntry* hit =
                cache.find_longest_prefix(key, prompt.data(), lookup_n, /*touch=*/true,
                                          /*allow_exact_without_next=*/sampling);
            if (hit) {
                state.restore(*hit);
                restored = hit->tokens.size();
                if (restored == n) next_tok = hit->next_tok;
            }
        }

        if (restored < n) {
            const size_t cut = (derived_cut > restored) ? derived_cut : 0;
            for (size_t i = restored; i < n; ++i) {
                state.advance_one(prompt[i]);
                if (cut > 0 && i + 1 == cut) {
                    (void)save_current(/*next_tok=*/-1, /*protect_len=*/0);
                }
            }
            next_tok = state.predict_next();
            const size_t prot = (protect_cut_prefix && last_cut_len > 0) ? last_cut_len : 0;
            (void)save_current(sampling ? -1 : next_tok, prot);
        }

        return PrefillOutcome{restored, n - restored, next_tok, state.conv_hash};
    }

    void run_decode_and_finish(const std::vector<int32_t>& generated) {
        for (int32_t tok : generated) state.advance_one(tok);
        const size_t prot = (protect_cut_prefix && last_cut_len > 0) ? last_cut_len : 0;
        (void)save_current(/*next_tok=*/-1, prot);
    }
};

// Build exact `lfm2_chat_parts` + `universal_server.py:17166` multi-turn prompts.
std::vector<int32_t> build_lfm2_prompt(const std::vector<std::vector<int32_t>>& user_turns,
                                       const std::vector<std::vector<int32_t>>& assistant_replies,
                                       bool thinking_on) {
    assert(user_turns.size() == assistant_replies.size() + 1);
    std::vector<int32_t> out;
    out.push_back(kTokBos);
    for (size_t t = 0; t < user_turns.size(); ++t) {
        out.push_back(kTokImStart);
        out.push_back(kTokUser);
        out.push_back(kTokNewline);
        out.insert(out.end(), user_turns[t].begin(), user_turns[t].end());
        out.push_back(kTokImEnd);
        out.push_back(kTokNewline);
        if (t < assistant_replies.size()) {
            // tokenizer.hpp:1203-1219: historical assistant turns strip <think>...</think>!
            out.push_back(kTokImStart);
            out.push_back(kTokAssistant);
            out.push_back(kTokNewline);
            out.insert(out.end(), assistant_replies[t].begin(), assistant_replies[t].end());
            out.push_back(kTokImEnd);
            out.push_back(kTokNewline);
        }
    }
    // Generation prompt: tokenizer.hpp:1223-1225 + universal_server.py:17166
    out.push_back(kTokImStart);
    out.push_back(kTokAssistant);
    out.push_back(kTokNewline);
    out.push_back(kTokThinkOpen);
    if (!thinking_on) {
        out.push_back(kTokThinkClose);
        out.push_back(kTokNewline);
    }
    return out;
}

std::vector<int32_t> make_body(int32_t base, size_t len) {
    std::vector<int32_t> v(len);
    for (size_t i = 0; i < len; ++i) v[i] = base + static_cast<int32_t>(i % 5000);
    return v;
}

uint64_t cold_reference_hash(const std::vector<int32_t>& prompt) {
    MockLfm3State ref;
    for (int32_t t : prompt) ref.advance_one(t);
    return ref.conv_hash;
}

void test_1_reproduces_d1f6aaec84_zero_hits_on_current_hc_glue() {
    // Generous budget (fits >20 snapshots) yet current hc_glue STILL gets 0% hits across T2 & T3!
    MockLfm3Graph broken(/*enabled=*/true, /*max_bytes=*/16u << 20, /*min_tokens=*/16, /*pre_think_cut=*/false);

    const auto u1 = make_body(2000, 1000);
    const auto a1 = make_body(8000, 39);
    const auto u2 = make_body(9000, 180);
    const auto a2 = make_body(12000, 174);
    const auto u3 = make_body(15000, 110);

    const auto p1 = build_lfm2_prompt({u1}, {}, /*thinking_on=*/false);
    const auto p2 = build_lfm2_prompt({u1, u2}, {a1}, /*thinking_on=*/false);
    const auto p3 = build_lfm2_prompt({u1, u2, u3}, {a1, a2}, /*thinking_on=*/false);

    const auto r1 = broken.run_prefill(p1);
    assert(r1.restored == 0 && r1.evaluated == p1.size());
    broken.run_decode_and_finish(a1);
    assert(broken.cache.entry_count() == 2);

    // T2 diverges from S1 & S2 at token `p1.size() - 3` (<think> vs a1[0]) -> 0% cached!
    const auto r2 = broken.run_prefill(p2);
    assert(r2.restored == 0);
    assert(r2.evaluated == p2.size());
    broken.run_decode_and_finish(a2);

    // T3 diverges at token `p2.size() - 3` -> 0% cached AGAIN!
    const auto r3 = broken.run_prefill(p3);
    assert(r3.restored == 0);
    assert(r3.evaluated == p3.size());
    assert(broken.cache.hits() == 0);
    assert(broken.cache.misses() == 3);
    std::printf("[PASS] test_1_reproduces_d1f6aaec84_zero_hits_on_current_hc_glue (hits=0/3, cached=0.0%%)\n");
}

void test_2_fixed_pre_think_boundary_cut_hits_on_t2_and_t3_thinking_off() {
    MockLfm3Graph fixed(/*enabled=*/true, /*max_bytes=*/16u << 20, /*min_tokens=*/16, /*pre_think_cut=*/true);

    const auto u1 = make_body(2000, 1000);
    const auto a1 = make_body(8000, 39);
    const auto u2 = make_body(9000, 180);
    const auto a2 = make_body(12000, 174);
    const auto u3 = make_body(15000, 110);

    const auto p1 = build_lfm2_prompt({u1}, {}, /*thinking_on=*/false);
    const auto p2 = build_lfm2_prompt({u1, u2}, {a1}, /*thinking_on=*/false);
    const auto p3 = build_lfm2_prompt({u1, u2, u3}, {a1, a2}, /*thinking_on=*/false);

    const auto r1 = fixed.run_prefill(p1);
    assert(r1.restored == 0);
    assert(r1.final_conv_hash == cold_reference_hash(p1));
    assert(fixed.last_cut_len == p1.size() - 3);
    fixed.run_decode_and_finish(a1);

    // T2 IMMEDIATELY restores p1.size() - 3 tokens with 0-ULP recurrent state parity!
    const auto r2 = fixed.run_prefill(p2);
    assert(r2.restored == p1.size() - 3);
    assert(r2.evaluated == p2.size() - (p1.size() - 3));
    assert(r2.final_conv_hash == cold_reference_hash(p2));
    fixed.run_decode_and_finish(a2);

    // T3 IMMEDIATELY restores p2.size() - 3 tokens with 0-ULP recurrent state parity!
    const auto r3 = fixed.run_prefill(p3);
    assert(r3.restored == p2.size() - 3);
    assert(r3.evaluated == p3.size() - (p2.size() - 3));
    assert(r3.final_conv_hash == cold_reference_hash(p3));
    assert(fixed.cache.hits() == 2);
    std::printf("[PASS] test_2_fixed_pre_think_boundary_cut_hits_on_t2_and_t3_thinking_off (T2=%zu/%zu, T3=%zu/%zu, 0-ULP parity)\n",
                r2.restored, p2.size(), r3.restored, p3.size());
}

void test_3_fixed_pre_think_boundary_cut_hits_on_thinking_on() {
    MockLfm3Graph fixed(/*enabled=*/true, /*max_bytes=*/16u << 20, /*min_tokens=*/16, /*pre_think_cut=*/true);

    const auto u1 = make_body(3000, 800);
    const auto a1_visible = make_body(8500, 50);
    const auto a1_full_with_think = make_body(7700, 90);
    const auto u2 = make_body(9500, 120);

    const auto p1 = build_lfm2_prompt({u1}, {}, /*thinking_on=*/true);
    const auto p2 = build_lfm2_prompt({u1, u2}, {a1_visible}, /*thinking_on=*/true);

    const auto r1 = fixed.run_prefill(p1);
    assert(r1.restored == 0);
    assert(fixed.last_cut_len == p1.size() - 1);
    fixed.run_decode_and_finish(a1_full_with_think);

    const auto r2 = fixed.run_prefill(p2);
    assert(r2.restored == p1.size() - 1);
    assert(r2.final_conv_hash == cold_reference_hash(p2));
    std::printf("[PASS] test_3_fixed_pre_think_boundary_cut_hits_on_thinking_on (T2=%zu/%zu restored, 0-ULP parity)\n",
                r2.restored, p2.size());
}

void test_4_exact_match_never_returns_invalid_next_tok_minus_1() {
    MockLfm3Graph fixed(/*enabled=*/true, /*max_bytes=*/16u << 20, /*min_tokens=*/16, /*pre_think_cut=*/true);
    const auto u1 = make_body(4000, 200);
    const auto p1 = build_lfm2_prompt({u1}, {}, /*thinking_on=*/false);
    const auto r1 = fixed.run_prefill(p1);
    assert(r1.next_tok >= 0);

    // Exact prompt ending right at `cut` (length == p1.size() - 3): S_cut has next_tok == -1,
    // so greedy lookup MUST NOT return next_tok == -1!
    std::vector<int32_t> exact_at_cut(p1.begin(), p1.end() - 3);
    const auto r_greedy = fixed.run_prefill(exact_at_cut, /*sampling=*/false);
    assert(r_greedy.next_tok >= 0);
    assert(r_greedy.final_conv_hash == cold_reference_hash(exact_at_cut));

    // Sampling lookup on p1 (lookup_n = n - 1) restores S_cut cleanly and recomputes the tail.
    const auto r_samp = fixed.run_prefill(p1, /*sampling=*/true);
    assert(r_samp.restored == p1.size() - 3);
    assert(r_samp.next_tok >= 0);
    assert(r_samp.final_conv_hash == cold_reference_hash(p1));
    std::printf("[PASS] test_4_exact_match_never_returns_invalid_next_tok_minus_1\n");
}

void test_5_protect_prompt_prevents_decode_end_self_eviction_811() {
    // Model the exact 64K / 1024 MiB tight budget ratio: each 64K snapshot is 572 MiB (>50% of 1024 MiB),
    // so only ONE 64K snapshot fits in 1024 MiB! Without protect_cut_prefix, S_full or S_decode would
    // self-evict S_cut and leave T2 cold again (#811)!
    const auto u1 = make_body(5000, 1000);
    const auto a1 = make_body(8100, 37);
    const auto u2 = make_body(9100, 180);
    const auto p1 = build_lfm2_prompt({u1}, {}, /*thinking_on=*/false);
    const auto p2 = build_lfm2_prompt({u1, u2}, {a1}, /*thinking_on=*/false);

    // Budget = 1.79x one snapshot (exact 1024 / 572 ratio!): fits 1 snapshot, CANNOT fit 2 simultaneously.
    const size_t one_snap = p1.size() * 64u + 64u;
    const size_t tight_budget = (one_snap * 179u) / 100u;

    // Without protection: S_full evicts S_cut -> T2 misses (0% cached)!
    MockLfm3Graph unprot(/*enabled=*/true, tight_budget, /*min_tokens=*/16, /*pre_think_cut=*/true);
    unprot.protect_cut_prefix = false;
    (void)unprot.run_prefill(p1);
    unprot.run_decode_and_finish(a1);
    const auto r_unprot = unprot.run_prefill(p2);
    assert(r_unprot.restored == 0);

    // With protection (protect_cut_prefix=true): S_cut is preserved -> T2 hits 99%+ even at 64K in 1024 MiB!
    MockLfm3Graph prot(/*enabled=*/true, tight_budget, /*min_tokens=*/16, /*pre_think_cut=*/true);
    prot.protect_cut_prefix = true;
    (void)prot.run_prefill(p1);
    prot.run_decode_and_finish(a1);
    assert(prot.cache.skips_protected() >= 1);
    const auto r_prot = prot.run_prefill(p2);
    assert(r_prot.restored == p1.size() - 3);
    assert(r_prot.final_conv_hash == cold_reference_hash(p2));
    std::printf("[PASS] test_5_protect_prompt_prevents_decode_end_self_eviction_811 (64K/1024MiB ratio: unprot=0 vs prot=%zu/%zu)\n",
                r_prot.restored, p2.size());
}

void test_6_no_false_cut_on_non_think_prompts_or_short_prompts() {
    MockLfm3Graph fixed(/*enabled=*/true, /*max_bytes=*/16u << 20, /*min_tokens=*/16, /*pre_think_cut=*/true);
    const auto plain = make_body(6000, 100);
    assert(detect_lfm2_transient_think_tail(plain) == 0);
    const auto r = fixed.run_prefill(plain);
    assert(r.restored == 0);
    assert(fixed.last_cut_len == 0);
    assert(fixed.cache.entry_count() == 1);

    // Exact replay hits 100% of plain prompt with cached next_tok.
    const auto r_again = fixed.run_prefill(plain);
    assert(r_again.restored == plain.size());
    assert(r_again.evaluated == 0);
    assert(r_again.next_tok == r.next_tok);
    std::printf("[PASS] test_6_no_false_cut_on_non_think_prompts_or_short_prompts\n");
}

void test_7_dspark_host_cache_off_guard_preserved() {
    // Mirrors lfm3_graph.hpp:997 (`hc.cache.configure(false, 0);`) when DSpark is attached.
    MockLfm3Graph dspark(/*enabled=*/false, /*max_bytes=*/0, /*min_tokens=*/16, /*pre_think_cut=*/true);
    const auto u1 = make_body(7000, 200);
    const auto a1 = make_body(8200, 30);
    const auto u2 = make_body(9200, 60);
    const auto p1 = build_lfm2_prompt({u1}, {}, /*thinking_on=*/false);
    const auto p2 = build_lfm2_prompt({u1, u2}, {a1}, /*thinking_on=*/false);
    (void)dspark.run_prefill(p1);
    dspark.run_decode_and_finish(a1);
    const auto r2 = dspark.run_prefill(p2);
    assert(r2.restored == 0);
    assert(dspark.cache.entry_count() == 0);
    assert(dspark.cache.used_bytes() == 0);
    std::printf("[PASS] test_7_dspark_host_cache_off_guard_preserved\n");
}

void test_8_lfm25_24b_exact_snapshot_byte_budget_accounting() {
    const size_t budget_1024 = 1024ull * 1024ull * 1024ull;
    const size_t b32k = lfm25_q8_snapshot_bytes(28200);
    const size_t b64k = lfm25_q8_snapshot_bytes(55029);
    // 28,200 tok -> 293.31 MiB; 55,029 tok -> 571.68 MiB — BOTH fit comfortably inside 1024 MiB!
    assert(b32k > 290ull * 1024ull * 1024ull && b32k < 296ull * 1024ull * 1024ull);
    assert(b64k > 568ull * 1024ull * 1024ull && b64k < 575ull * 1024ull * 1024ull);
    assert(b32k < budget_1024);
    assert(b64k < budget_1024);
    // Note: 2 * b64k (1143 MiB) > 1024 MiB, which proves why test_5 (#811 protect_cut_prefix) is essential at 64K!
    assert(2u * b64k > budget_1024);
    std::printf("[PASS] test_8_lfm25_24b_exact_snapshot_byte_budget_accounting (32K=%.2f MiB, 64K=%.2f MiB vs 1024 MiB)\n",
                static_cast<double>(b32k) / double(1u << 20), static_cast<double>(b64k) / double(1u << 20));
}

void test_9_retry_after_aborted_prefill_retains_cut_protection_817_c1() {
    // Exact #817 c1 auditor scenario:
    //   1000-user-token P1 => n=1012, cut=1009; scaled 64 B/tok + 64 B fixed =>
    //   cut payload = 64,640 B, full n payload = 64,832 B (sum = 129,472 B <= 130,000 B cap).
    //   Req 1 prefills P1 (saving both cut and n) and aborts before finish_request().
    //   Req 2 retries exact P1 -> exact full hit at n=1012 (skips capture loop!), decodes 1 token (64,896 B).
    //   With deterministic `last_cut_len` derived from `prompt`, `finish_request()` protects `cut=1009`
    //   so LRU evicts `n` (NOT `cut`), and conversational follow-up P2 hits `cut=1009` warm with 0-ULP parity!
    const auto u1 = make_body(10000, 1000);
    const auto a1 = make_body(12000, 1);
    const auto u2 = make_body(13000, 40);
    const auto p1 = build_lfm2_prompt({u1}, {}, /*thinking_on=*/false);
    const auto p2 = build_lfm2_prompt({u1, u2}, {a1}, /*thinking_on=*/false);
    assert(p1.size() == 1012);
    const size_t cut = p1.size() - 3;
    assert(cut == 1009);

    // Control (unprotected retry): verify exact failure mode when protection is disabled.
    MockLfm3Graph unprot(/*enabled=*/true, /*max_bytes=*/130000, /*min_tokens=*/16, /*pre_think_cut=*/true);
    unprot.protect_cut_prefix = false;
    const auto u_r1 = unprot.run_prefill(p1);
    assert(u_r1.restored == 0);
    assert(unprot.cache.entry_count() == 2); // cut (64640) + n (64832) = 129472 <= 130000
    // Aborted before finish -> retry exact P1:
    const auto u_retry = unprot.run_prefill(p1);
    assert(u_retry.restored == p1.size());
    assert(u_retry.evaluated == 0);
    unprot.run_decode_and_finish(a1);        // 64896 B -> unprotected LRU evicts oldest (`cut`)!
    const auto u_p2 = unprot.run_prefill(p2);
    assert(u_p2.restored == 0);

    // Fixed (deterministic last_cut_len protection on exact-hit retry):
    MockLfm3Graph fixed(/*enabled=*/true, /*max_bytes=*/130000, /*min_tokens=*/16, /*pre_think_cut=*/true);
    fixed.protect_cut_prefix = true;
    const auto f_r1 = fixed.run_prefill(p1);
    assert(f_r1.restored == 0);
    assert(fixed.cache.entry_count() == 2);
    // Aborted before finish -> retry exact P1 (full hit at n=1012, skips capture loop):
    const auto f_retry = fixed.run_prefill(p1);
    assert(f_retry.restored == p1.size());
    assert(f_retry.evaluated == 0);
    assert(f_retry.next_tok == f_r1.next_tok);
    assert(fixed.last_cut_len == cut);
    fixed.run_decode_and_finish(a1);         // protects `cut=1009`, evicts `n`, keeps `cut` + `n+1` (129536 <= 130000)!
    const auto f_p2 = fixed.run_prefill(p2);
    assert(f_p2.restored == cut);
    assert(f_p2.evaluated == p2.size() - cut);
    assert(f_p2.final_conv_hash == cold_reference_hash(p2));

    // Also verify dedup: an already-saved cut hit (p2's cut2=1058 was protected, so n2 did not evict cut2)
    // still restores `cut2` warm and retains `last_cut_len = cut2` on retry!
    const auto f_p2_retry = fixed.run_prefill(p2);
    assert(f_p2_retry.restored == p2.size() - 3);
    assert(f_p2_retry.evaluated == 3);
    assert(fixed.last_cut_len == p2.size() - 3);
    assert(f_p2_retry.final_conv_hash == cold_reference_hash(p2));
    std::printf("[PASS] test_9_retry_after_aborted_prefill_retains_cut_protection_817_c1 (cap=130000: unprot=0 vs fixed=%zu/%zu)\n",
                f_p2.restored, p2.size());
}

} // namespace

int main() {
    test_1_reproduces_d1f6aaec84_zero_hits_on_current_hc_glue();
    test_2_fixed_pre_think_boundary_cut_hits_on_t2_and_t3_thinking_off();
    test_3_fixed_pre_think_boundary_cut_hits_on_thinking_on();
    test_4_exact_match_never_returns_invalid_next_tok_minus_1();
    test_5_protect_prompt_prevents_decode_end_self_eviction_811();
    test_6_no_false_cut_on_non_think_prompts_or_short_prompts();
    test_7_dspark_host_cache_off_guard_preserved();
    test_8_lfm25_24b_exact_snapshot_byte_budget_accounting();
    test_9_retry_after_aborted_prefill_retains_cut_protection_817_c1();
    std::printf("ALL 9 LFM3 HOST-CACHE THINK-TAIL ORACLE CHECKS PASSED\n");
    return 0;
}
