// Standalone C++20 CPU oracle for Wave #811 [b70-issue811-host-cache-self-eviction-fix].
//
// Zero SYCL dependency: includes only pure host headers xe2_host_cache.hpp and ram_integrity.hpp and
// exercises the real b70::HostPrefixCache and b70::ram_integrity::HostKvChecksumSidecar (plus
// insert_with_digests() and hit_is_intact()) against faithful host-side models of the Wave #811
// prompt-snapshot protection contracts across Muse, DeepSeek-V4.1, hc_glue/dense_graph (ChecksSnapshots),
// Gemma4 (hc_term_h_ + sampled post-prefill save), and Qwen3.5 / LFM3 (last_cut_len_ precedence).
//
// Build & run (ASan+UBSan):
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -pthread -fsanitize=address,undefined -Iarcane/include/runtime arcane/tests/test_issue811_host_cache_protection_cpu.cpp -o /tmp/test_811_asan
//   /tmp/test_811_asan
// Build & run (TSan):
//   g++ -std=c++20 -O1 -g -Wall -Wextra -Werror -pthread -fsanitize=thread -Iarcane/include/runtime arcane/tests/test_issue811_host_cache_protection_cpu.cpp -o /tmp/test_811_tsan
//   setarch $(uname -m) -R /tmp/test_811_tsan

#include "xe2_host_cache.hpp"
#include "ram_integrity.hpp"

#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <list>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

#define CHECK(cond)                                                                                                  \
    do {                                                                                                             \
        if (!(cond)) {                                                                                               \
            std::fprintf(stderr, "CHECK FAILED at %s:%d: %s\n", __FILE__, __LINE__, #cond);                          \
            std::abort();                                                                                            \
        }                                                                                                            \
    } while (0)

constexpr size_t kKiB = 1024ULL;
constexpr size_t kMiB = 1024ULL * 1024ULL;

b70::HostCacheKey default_key() noexcept {
    b70::HostCacheKey k{};
    k.quality_mode = 1; // Balanced
    k.q8_kv = false;    // FP16 KV
    return k;
}

// Muse muse::hc_plan vision-epoch wire encoding (muse_glimmer_graph.hpp:567-584):
// bits [1:0] base wire, bits [31:2] vision_epoch (0 = text-only).
constexpr uint32_t kVisionEpochMax = 0x3fffffffu;
constexpr uint32_t kVisionEpochShift = 2;

uint32_t next_vision_epoch(uint32_t epoch) noexcept {
    return (epoch == 0u || epoch >= kVisionEpochMax) ? 1u : epoch + 1u;
}

int32_t with_vision_epoch(int32_t base_wire, uint32_t vision_epoch) noexcept {
    return static_cast<int32_t>((static_cast<uint32_t>(base_wire) & 3u) |
                                ((vision_epoch & kVisionEpochMax) << kVisionEpochShift));
}

b70::HostCacheKey muse_key(uint32_t vision_epoch) noexcept {
    b70::HostCacheKey k = default_key();
    k.moe_top_k = 1;
    k.decode_wire_req = with_vision_epoch(0, vision_epoch);
    return k;
}

constexpr int32_t kPictureTokenId0 = 1 << 29;

std::vector<int32_t> make_tokens(size_t n, int32_t base = 1000) {
    std::vector<int32_t> v(n);
    std::iota(v.begin(), v.end(), base);
    return v;
}

// Scaled linear snapshot byte model: a snapshot of n tokens occupies base + per_tok * n bytes, so
// prompt-end and decode-end differ by per_tok * gen_tokens just like real KV snapshots.
struct ByteModel {
    size_t base = 24 * kKiB;
    size_t per_tok = 256;
    size_t bytes(size_t n) const noexcept { return base + per_tok * n; }
};

b70::HostCacheEntry make_entry(const b70::HostCacheKey& key, const std::vector<int32_t>& tokens,
                               size_t payload_bytes, int32_t next_tok) {
    b70::HostCacheEntry e{};
    e.key = key;
    e.tokens = tokens;
    e.next_tok = next_tok;
    e.rank_blobs.resize(1);
    e.rank_blobs[0].resize(payload_bytes);
    const uint64_t tok_hash = tokens.empty() ? 0 : b70::ram_integrity::xxh64(tokens.data(), tokens.size() * sizeof(int32_t));
    const uint64_t tag = tok_hash ^ (static_cast<uint64_t>(static_cast<uint32_t>(next_tok)) * 0x9E3779B97F4A7C15ULL);
    uint8_t* p = e.rank_blobs[0].data();
    for (size_t i = 0; i < payload_bytes; ++i) {
        p[i] = static_cast<uint8_t>(((tag + static_cast<uint64_t>(i) * 0x9E3779B97F4A7C15ULL) >> 29) & 0xFFu);
    }
    return e;
}

// Standalone mirror of dense_graph.hpp's hc_glue::ChecksSnapshots concept (dense_graph.hpp:51-55).
template <class G>
concept ChecksSnapshots = requires(G& g, const b70::HostCacheEntry* hit, b70::HostCacheEntry entry) {
    { g.checked_hc_hit(hit) } -> std::same_as<const b70::HostCacheEntry*>;
    { g.insert_hc_snapshot(std::move(entry), size_t{}) } -> std::same_as<bool>;
};

// Wave #811 RAII guard: sets slot to 0 on entry; on scope exit clears slot to 0 unless commit() was called
// (i.e. on cancel, exact-hit cancel, or thrown exception). Only a normal non-cancelled return commits.
class PromptProtectGuard {
public:
    explicit PromptProtectGuard(size_t& slot) noexcept : slot_(slot) { slot_ = 0; }
    ~PromptProtectGuard() {
        if (!committed_) slot_ = 0;
    }
    PromptProtectGuard(const PromptProtectGuard&) = delete;
    PromptProtectGuard& operator=(const PromptProtectGuard&) = delete;

    void commit(size_t len) noexcept {
        slot_ = len;
        committed_ = true;
    }

private:
    size_t& slot_;
    bool committed_ = false;
};

// Host-only graph mock: all cache storage, eviction, dedup, protection and checksum bookkeeping are the
// REAL b70::HostPrefixCache and b70::ram_integrity::HostKvChecksumSidecar.
struct SimGraph {
    b70::HostPrefixCache cache;
    b70::ram_integrity::HostKvChecksumSidecar sidecar;
    b70::HostCacheKey key{};
    ByteModel bm{};
    std::vector<int32_t> hist;
    bool hist_ok = true;
    bool cancelled = false;         // last_req_cancelled()
    bool prefill_cancelled = false; // last_prefill_cancelled()
    bool protect_prompt = true;
    bool hc_ram_integrity = true;
    bool hc_ram_strict = false;
    bool force_save_false = false;
    size_t last_prompt_snapshot_len = 0;
    size_t last_cut_len = 0;
    size_t last_lcp_snapshot_len = 0;
    int cur_pos = 0;
    int cancel_on_poll = -1; // 1-based poll index at which cancel_requested() first returns true
    int polls = 0;
    int throw_on_forward = -1; // throw once evaluated range covers this position

    SimGraph(size_t budget_bytes, b70::HostCacheKey k = default_key(), size_t min_tokens = 16)
        : cache(true, budget_bytes, min_tokens), key(k) {}

    int current_pos() const noexcept { return cur_pos; }
    bool last_req_cancelled() const noexcept { return cancelled || prefill_cancelled; }
    bool cancel_requested() noexcept {
        ++polls;
        return cancel_on_poll >= 0 && polls >= cancel_on_poll;
    }

    void reset_between_turns() noexcept {
        cur_pos = 0;
        hist.clear();
        cancelled = false;
        prefill_cancelled = false;
        cancel_polls_reset();
    }

    void cancel_polls_reset() noexcept { polls = 0; }

    const b70::HostCacheEntry* checked_hc_hit(const b70::HostCacheEntry* hit) {
        if (!hit || !hc_ram_integrity) return hit;
        return b70::ram_integrity::hit_is_intact(sidecar, cache, *hit, "sim-hc", hc_ram_strict) ? hit : nullptr;
    }

    bool insert_hc_snapshot(b70::HostCacheEntry&& entry, size_t protect) {
        if (hc_ram_integrity) {
            return b70::ram_integrity::insert_with_digests(sidecar, cache, std::move(entry), protect);
        }
        return cache.insert(std::move(entry), protect);
    }

    bool save_ids(const b70::HostCacheKey& use_key, const std::vector<int32_t>& ids, int32_t next_tok, size_t protect) {
        if (!cache.enabled() || !hist_ok || ids.empty() || ids.size() < cache.min_tokens()) return false;
        if (last_req_cancelled() || force_save_false) return false;
        const size_t total = bm.bytes(ids.size());
        // Mirror dense_graph::save_rows: prepare_slot BEFORE allocating blobs, then insert_hc_snapshot.
        if (!cache.prepare_slot(use_key, ids.data(), ids.size(), total, next_tok, protect)) return false;
        b70::HostCacheEntry entry = make_entry(use_key, ids, total, next_tok);
        return insert_hc_snapshot(std::move(entry), protect);
    }

    bool save_snapshot(int32_t next_tok, size_t protect) { return save_ids(key, hist, next_tok, protect); }
};

static_assert(ChecksSnapshots<SimGraph>);

void verify_entry_digest(SimGraph& g, const b70::HostCacheKey& key, const std::vector<int32_t>& tokens,
                         size_t expected_entry_tokens, bool allow_exact_without_next = true) {
    const b70::HostCacheEntry* hit = g.cache.find_longest_prefix(key, tokens.data(), tokens.size(), /*touch=*/false,
                                                                 allow_exact_without_next);
    CHECK(hit != nullptr);
    CHECK(hit->tokens.size() == expected_entry_tokens);
    // Never touch hit after a call that could erase it; verify only reads here.
    const b70::ram_integrity::HostKvEntryKey sidecar_key = b70::ram_integrity::host_kv_key(hit->key, hit->tokens);
    bool found = false;
    const auto mm = g.sidecar.verify(sidecar_key, hit->rank_blobs, &found, b70::ram_integrity::host_kv_meta_digest(*hit));
    CHECK(found);
    CHECK(mm.ok);
}

void append_evaluated(SimGraph& g, const std::vector<int32_t>& tokens, size_t off, size_t count) {
    g.hist.insert(g.hist.end(), tokens.begin() + static_cast<std::ptrdiff_t>(off),
                  tokens.begin() + static_cast<std::ptrdiff_t>(off + count));
    g.cur_pos = static_cast<int>(g.hist.size());
}

struct PrefillOutcome {
    int32_t next_tok = -1;
    size_t restored = 0;
    size_t evaluated = 0;
    bool cancelled = false;
    bool saved_prompt = false;
};

// Model of hc_glue / dense_graph prefill with Wave #811 PromptProtectGuard:
// - guard clears last_prompt_snapshot_len on cancel, exact-hit cancel or thrown exception
// - commits only on normal non-cancelled return
// - saved == false falls back to (cur == 0 ? restored : prev_prompt_len).
PrefillOutcome glue_prefill_sim(SimGraph& g, const std::vector<int32_t>& tokens, bool sampling,
                                size_t prev_prompt_len = 0, size_t protect_on_prefill = 0) {
    g.prefill_cancelled = false;
    g.polls = 0;
    const int cur = g.current_pos();
    const size_t n = tokens.size();
    PromptProtectGuard guard(g.last_prompt_snapshot_len);

    PrefillOutcome out{};
    const size_t lookup_n = (sampling && n > 0) ? n - 1 : n;
    if (g.cache.enabled() && cur == 0 && lookup_n > 0) {
        const b70::HostCacheEntry* hit =
            g.checked_hc_hit(g.cache.find_longest_prefix(g.key, tokens.data(), lookup_n, /*touch=*/true,
                                                         /*allow_exact_without_next=*/sampling));
        if (hit) {
            out.restored = hit->tokens.size();
            // Exact-hit cancel check before returning a cached next_tok.
            if (out.restored == n && g.cancel_requested()) {
                g.prefill_cancelled = true;
                out.cancelled = true;
                out.next_tok = -1;
                return out; // guard destructor clears slot to 0
            }
            append_evaluated(g, tokens, 0, out.restored);
            if (out.restored == n) out.next_tok = hit->next_tok;
        }
    }

    if (out.restored < n) {
        size_t off = out.restored;
        bool cancelled = false;
        while (off < n && !(cancelled = g.cancel_requested())) {
            const size_t chunk = std::min<size_t>(32, n - off);
            if (g.throw_on_forward > 0 && static_cast<int>(off) < g.throw_on_forward &&
                static_cast<int>(off + chunk) >= g.throw_on_forward) {
                throw std::runtime_error("simulated forward_chunk failure");
            }
            append_evaluated(g, tokens, off, chunk);
            out.next_tok = tokens[off + chunk - 1] + 7;
            off += chunk;
        }
        out.evaluated = off - out.restored;
        if (cancelled || g.cancel_requested()) {
            g.prefill_cancelled = true;
            out.cancelled = true;
            out.next_tok = -1;
            return out; // guard destructor clears slot to 0
        }
        // Save prompt-end state; next_tok = -1 when sampling so cached greedy next_tok never bypasses sampler.
        out.saved_prompt = g.save_snapshot(sampling ? -1 : out.next_tok, protect_on_prefill);
    }

    // Normal non-cancelled completion: commit saved prompt-end position, or fallback when saved == false.
    const size_t saved_len = static_cast<size_t>(std::max(0, g.current_pos()));
    guard.commit(out.saved_prompt ? saved_len : (cur == 0 ? out.restored : prev_prompt_len));
    return out;
}

bool glue_finish_sim(SimGraph& g, const std::vector<int32_t>& generated_tokens) {
    if (g.last_req_cancelled() || !g.cache.enabled()) return false;
    g.hist.insert(g.hist.end(), generated_tokens.begin(), generated_tokens.end());
    g.cur_pos = static_cast<int>(g.hist.size());
    const size_t prot = g.protect_prompt ? g.last_prompt_snapshot_len : 0;
    return g.save_snapshot(/*next_tok=*/-1, prot);
}

// 1) Muse single-slot + sidecar + vision-epoch mismatch.
void test_muse_single_slot_sidecar_vision_epoch() {
    const ByteModel bm{}; // 128 tok -> 56 KiB, 144 tok -> 60 KiB
    const size_t p1_bytes = bm.bytes(128); // 56 KiB
    const size_t cap = 80 * kKiB;          // 1x (56K) <= cap (80K) < 2x (112K); also fits p2 (64K) alone
    CHECK(cap >= p1_bytes && cap < 2 * p1_bytes);

    // (a) Baseline protect=0: decode-end self-evicts Turn-1 prompt-end under tight budget.
    {
        SimGraph bug(cap, muse_key(0));
        bug.bm = bm;
        const auto p1 = make_tokens(128, 1000);
        auto t2_div = p1;
        t2_div.push_back(77777);
        CHECK(bug.save_ids(bug.key, p1, /*next_tok=*/501, /*protect=*/0));
        bug.hist = p1;
        bug.cur_pos = static_cast<int>(p1.size());
        bug.last_prompt_snapshot_len = p1.size();
        bug.protect_prompt = false; // pre-fix
        CHECK(glue_finish_sim(bug, make_tokens(16, 90001)));
        CHECK(bug.cache.evictions() >= 1);
        CHECK(bug.cache.skips_protected() == 0);
        CHECK(bug.cache.find_longest_prefix(bug.key, t2_div.data(), t2_div.size()) == nullptr);
    }

    // (b) Fixed Muse policy + sidecar: direct insert_with_digests protected skip leaves digests untouched.
    {
        SimGraph d(cap, muse_key(0));
        d.bm = bm;
        const auto p1 = make_tokens(128, 1000);
        CHECK(d.save_ids(d.key, p1, 501, 0));
        auto full = p1;
        const auto gen = make_tokens(16, 90001);
        full.insert(full.end(), gen.begin(), gen.end());
        auto entry = make_entry(d.key, full, d.bm.bytes(full.size()), -1);
        const size_t sc_before = d.sidecar.size();
        const size_t skips_before = d.cache.skips_protected();
        CHECK(!b70::ram_integrity::insert_with_digests(d.sidecar, d.cache, std::move(entry), p1.size()));
        CHECK(d.cache.skips_protected() == skips_before + 1);
        CHECK(d.cache.evictions() == 0);
        CHECK(d.cache.entry_count() == 1);
        CHECK(d.sidecar.size() == sc_before);
        verify_entry_digest(d, d.key, p1, p1.size());
    }

    // (c) 3-turn reasoning-stripped conversation: T2 supersedes T1 (prot=0 prefill), finish protects T2 prompt-end.
    {
        SimGraph s(cap, muse_key(0));
        s.bm = bm;
        const auto p1 = make_tokens(128, 1000);
        auto p2 = p1;
        const auto a1_clean = make_tokens(20, 30000);
        p2.insert(p2.end(), a1_clean.begin(), a1_clean.end());
        const auto u2 = make_tokens(12, 40000);
        p2.insert(p2.end(), u2.begin(), u2.end());

        s.reset_between_turns();
        const auto o1 = glue_prefill_sim(s, p1, false, 0, 0);
        CHECK(o1.restored == 0 && o1.saved_prompt);
        CHECK(s.last_prompt_snapshot_len == p1.size());
        CHECK(!glue_finish_sim(s, make_tokens(12, 91001))); // skipped
        CHECK(s.cache.evictions() == 0 && s.cache.skips_protected() == 1);

        s.reset_between_turns();
        const auto o2 = glue_prefill_sim(s, p2, false, s.last_prompt_snapshot_len, 0);
        CHECK(o2.restored == p1.size()); // warm T1 prompt hit on reasoning-stripped T2
        CHECK(o2.saved_prompt);          // T2 prompt-end saved with prot=0 -> supersedes T1 prompt-end
        CHECK(s.last_prompt_snapshot_len == p2.size());
        CHECK(!glue_finish_sim(s, make_tokens(12, 92001))); // skipped by T2 prompt protection
        CHECK(s.cache.skips_protected() == 2);
        CHECK(s.cache.evictions() == 1); // ONLY clean T1->T2 prompt turnover, zero finish self-evictions
        CHECK(s.cache.entry_count() == 1);
        verify_entry_digest(s, s.key, p2, p2.size());

        s.reset_between_turns();
        auto p3 = p2;
        p3.push_back(88881);
        const auto o3 = glue_prefill_sim(s, p3, false, s.last_prompt_snapshot_len, 0);
        CHECK(o3.restored == p2.size()); // T3 restores full T2 prompt-end, not stale T1
        std::printf("[PASS] muse single-slot + sidecar protection (hits=%zu misses=%zu skips_protected=%zu evictions=%zu)\n",
                    s.cache.hits(), s.cache.misses(), s.cache.skips_protected(), s.cache.evictions());
    }

    // (d) Vision epoch bump isolates old image snapshot without evicting text-only prefix.
    {
        SimGraph vi(4 * p1_bytes, muse_key(0));
        vi.bm = bm;
        uint32_t vision_epoch = 1;
        auto text_prompt = make_tokens(120, 5000);
        auto img_prompt = text_prompt;
        for (int32_t i = 0; i < 40; ++i) img_prompt.push_back(kPictureTokenId0 + 100 + i);

        const b70::HostCacheKey text_key = muse_key(0); // hc_key(image_bearing ? vision_epoch_ : 0)
        const b70::HostCacheKey img_key_ep1 = muse_key(vision_epoch);
        CHECK(text_key != img_key_ep1);
        CHECK(vi.save_ids(text_key, text_prompt, 11, 0));
        CHECK(vi.save_ids(img_key_ep1, img_prompt, 12, 0));
        CHECK(vi.cache.entry_count() == 2);

        const uint32_t next_ep = next_vision_epoch(vision_epoch);
        CHECK(next_ep == 2 && next_ep > vision_epoch); // non-wrap bump: NO cache.clear()
        vision_epoch = next_ep;
        const b70::HostCacheKey img_key_ep2 = muse_key(vision_epoch);

        // Old epoch-1 image snapshot is unreachable under epoch-2 key:
        CHECK(vi.cache.find_longest_prefix(img_key_ep2, img_prompt.data(), img_prompt.size()) == nullptr);
        // Text-only prefix survives untouched and sidecar digest still matches:
        auto text_next = text_prompt;
        text_next.push_back(60606);
        const b70::HostCacheEntry* th = vi.cache.find_longest_prefix(text_key, text_next.data(), text_next.size(), false);
        CHECK(th != nullptr && th->tokens.size() == text_prompt.size());
        verify_entry_digest(vi, text_key, text_prompt, text_prompt.size());
        // Old epoch-1 entry is also still unmodified under its own key:
        verify_entry_digest(vi, img_key_ep1, img_prompt, img_prompt.size());
        std::printf("[PASS] muse vision-epoch bump (%u -> %u) isolates image snapshots, preserves text-only prefix\n",
                    1u, vision_epoch);
    }
}

// 2) DeepSeek-V4.1 Turn-1 prompt-end protection and LCP precedence when last_lcp_snapshot_len_ > 0.
size_t dsv41_prot_len(const SimGraph& g) noexcept {
    if (!g.protect_prompt) return 0;
    return g.last_lcp_snapshot_len > 0 ? g.last_lcp_snapshot_len : g.last_prompt_snapshot_len;
}

bool dsv41_finish_sim(SimGraph& g, const std::vector<int32_t>& gen) {
    if (g.last_req_cancelled() || !g.cache.enabled()) return false;
    g.hist.insert(g.hist.end(), gen.begin(), gen.end());
    g.cur_pos = static_cast<int>(g.hist.size());
    return g.save_snapshot(-1, dsv41_prot_len(g));
}

void test_deepseek41_turn1_and_lcp_precedence() {
    // Turn 1 cold: last_lcp_snapshot_len == 0 -> protects last_prompt_snapshot_len.
    {
        SimGraph g(80 * kKiB); // 128 tok -> 56 KiB; decode 144 tok -> 60 KiB; 1x <= cap < 2x
        const auto p1 = make_tokens(128, 2000);
        g.reset_between_turns();
        g.last_lcp_snapshot_len = 0;
        const auto o1 = glue_prefill_sim(g, p1, false, 0, /*protect_on_prefill=*/g.last_lcp_snapshot_len);
        CHECK(o1.saved_prompt && o1.restored == 0);
        g.last_prompt_snapshot_len = p1.size();
        g.last_lcp_snapshot_len = 0; // no LCP checkpoint on Turn 1
        CHECK(dsv41_prot_len(g) == p1.size());
        CHECK(!dsv41_finish_sim(g, make_tokens(16, 99001))); // skipped, prompt-end protected
        CHECK(g.cache.evictions() == 0 && g.cache.skips_protected() == 1);

        g.reset_between_turns();
        auto p2 = p1;
        p2.push_back(55001);
        const auto h = g.cache.find_longest_prefix(g.key, p2.data(), p2.size());
        CHECK(h != nullptr && h->tokens.size() == p1.size());
        verify_entry_digest(g, g.key, p1, p1.size());

        // Pre-fix DSV41 (protect = last_lcp_snapshot_len_ == 0) self-evicts on Turn 1 under same budget:
        SimGraph bug(80 * kKiB);
        CHECK(bug.save_ids(bug.key, p1, 7, 0));
        bug.hist = p1;
        bug.cur_pos = static_cast<int>(p1.size());
        bug.last_prompt_snapshot_len = p1.size();
        bug.last_lcp_snapshot_len = 0;
        bug.protect_prompt = false; // pre-fix: protect = last_lcp_snapshot_len_ == 0
        CHECK(dsv41_finish_sim(bug, make_tokens(16, 99001))); // saved because prot=0
        CHECK(bug.cache.evictions() >= 1);
        CHECK(bug.cache.find_longest_prefix(bug.key, p2.data(), p2.size()) == nullptr);
    }

    // last_lcp_snapshot_len > 0: LCP takes precedence over last_prompt_snapshot_len.
    {
        // Byte model: cut/lcp len 32 -> 32 KiB; prompt len 80 -> 56 KiB; decode len 96 -> 64 KiB.
        // cap = 100 KiB: lcp+decode (96K) fits, lcp+prompt (88K) fits, prompt+decode (120K) does NOT fit.
        SimGraph g(100 * kKiB);
        g.bm = ByteModel{16 * kKiB, 512};
        const auto prompt = make_tokens(80, 3000);
        g.cur_pos = 0;
        g.hist.clear();

        // Simulate LCP checkpoint save at lcp_len = 32 during prefill.
        const size_t lcp_len = 32;
        const std::vector<int32_t> lcp_ids(prompt.begin(), prompt.begin() + static_cast<std::ptrdiff_t>(lcp_len));
        CHECK(g.save_ids(g.key, lcp_ids, /*next_tok=*/-1, /*protect=*/0));
        g.last_lcp_snapshot_len = lcp_len;
        // Full prompt-end save protects the LCP snapshot (last_lcp_snapshot_len).
        g.hist = prompt;
        g.cur_pos = static_cast<int>(prompt.size());
        CHECK(g.save_snapshot(/*next_tok=*/77, g.last_lcp_snapshot_len));
        g.last_prompt_snapshot_len = prompt.size();
        CHECK(g.cache.entry_count() == 2 && g.cache.evictions() == 0);
        CHECK(dsv41_prot_len(g) == lcp_len); // LCP (32) takes precedence over prompt-end (80)!

        const auto gen = make_tokens(16, 88001); // decode-end len = 96
        CHECK(dsv41_finish_sim(g, gen));         // decode-end (64K) fits beside protected LCP (32K)
        CHECK(g.cache.skips_protected() == 0);
        CHECK(g.cache.evictions() == 1);         // prompt-end evicted to make room, LCP kept
        CHECK(g.cache.entry_count() == 2);

        // LCP entry (len 32) is still resident and digest-verified:
        auto lcp_probe = lcp_ids;
        lcp_probe.push_back(99999); // n = 33: neither prompt-end (80) nor decode-end (96) can match
        const b70::HostCacheEntry* hl = g.cache.find_longest_prefix(g.key, lcp_probe.data(), lcp_probe.size(), false);
        CHECK(hl != nullptr && hl->tokens.size() == lcp_len);
        verify_entry_digest(g, g.key, lcp_ids, lcp_len);

        // Prompt-end (len 80) is GONE (longest match for a prompt-div probe is now LCP 32, not 80):
        auto p_div = prompt;
        p_div.push_back(88888); // n = 81 (< decode-end 96)
        const b70::HostCacheEntry* hp = g.cache.find_longest_prefix(g.key, p_div.data(), p_div.size(), false);
        CHECK(hp != nullptr && hp->tokens.size() == lcp_len);
        std::printf("[PASS] deepseek41 Turn-1 prompt protection + LCP precedence (LCP %zu > prompt-end %zu)\n",
                    lcp_len, prompt.size());
    }
}

// 3) hc_glue / dense_graph ChecksSnapshots + PromptProtectGuard contract + sidecar integrity gate.
void test_hc_glue_dense_checks_snapshots_contract() {
    // Sidecar tamper detection via checked_hc_hit (standalone real sidecar verification):
    {
        SimGraph g(512 * kKiB);
        g.hc_ram_strict = false;
        const auto p = make_tokens(64, 1234);
        CHECK(g.save_ids(g.key, p, /*next_tok=*/42, 0));
        const b70::HostCacheEntry* raw = g.cache.find_longest_prefix(g.key, p.data(), p.size(), false);
        CHECK(raw != nullptr);
        CHECK(g.checked_hc_hit(raw) != nullptr); // intact before tamper
        // Flip one byte in the stored pageable blob (list node itself is non-const).
        auto* mut = const_cast<b70::HostCacheEntry*>(raw);
        mut->rank_blobs[0].data()[7] = static_cast<uint8_t>(mut->rank_blobs[0].data()[7] ^ 0xFFu);
        CHECK(g.checked_hc_hit(raw) == nullptr); // digest mismatch -> rejected & dropped
        CHECK(g.cache.entry_count() == 0);
        CHECK(g.sidecar.size() == 0);
    }

    const ByteModel bm{};
    const size_t cap = 80 * kKiB; // 1x (56K) <= cap < 2x

    // (a) Normal cold prefill commits prompt-end len and finish_request protects it.
    {
        SimGraph g(cap);
        g.bm = bm;
        const auto p = make_tokens(128, 5000);
        const auto o = glue_prefill_sim(g, p, false, /*prev_prompt_len=*/0);
        CHECK(!o.cancelled && o.saved_prompt && o.restored == 0);
        CHECK(g.last_prompt_snapshot_len == p.size());
        CHECK(!glue_finish_sim(g, make_tokens(16, 70001)));
        CHECK(g.cache.skips_protected() == 1 && g.cache.evictions() == 0);
    }

    // (b) Cancel mid-chunk clears last_prompt_snapshot_len (stale value removed) and finish saves nothing.
    {
        SimGraph g(cap);
        g.bm = bm;
        g.last_prompt_snapshot_len = 999; // stale value from a previous turn
        g.cancel_on_poll = 2;             // second chunk poll cancels
        const auto p = make_tokens(128, 5100);
        const auto o = glue_prefill_sim(g, p, false, 77);
        CHECK(o.cancelled && g.prefill_cancelled);
        CHECK(g.last_prompt_snapshot_len == 0);
        CHECK(!glue_finish_sim(g, make_tokens(16, 70002)));
        CHECK(g.cache.entry_count() == 0 && g.cache.skips_protected() == 0);
    }

    // (c) Exact-hit normal return commits restored prompt len and protects exact snapshot at finish.
    {
        SimGraph g(cap);
        g.bm = bm;
        const auto p = make_tokens(128, 5200);
        CHECK(g.save_ids(g.key, p, /*next_tok=*/321, 0)); // exact entry with valid next_tok

        g.reset_between_turns();
        const auto o = glue_prefill_sim(g, p, /*sampling=*/false, /*prev_prompt_len=*/55);
        CHECK(!o.cancelled && o.restored == p.size() && o.evaluated == 0);
        CHECK(o.next_tok == 321 && !o.saved_prompt);
        CHECK(g.last_prompt_snapshot_len == p.size()); // saved=false -> (cur==0 ? restored : prev) == restored == n

        const size_t ev_before = g.cache.evictions();
        CHECK(!glue_finish_sim(g, make_tokens(16, 70003))); // skipped by prompt protection
        CHECK(g.cache.skips_protected() == 1 && g.cache.evictions() == ev_before);
        verify_entry_digest(g, g.key, p, p.size(), /*allow_exact_without_next=*/true);
    }

    // (d) Exact-hit cancel clears last_prompt_snapshot_len via guard (no commit).
    {
        SimGraph g(cap);
        g.bm = bm;
        const auto p = make_tokens(128, 5300);
        CHECK(g.save_ids(g.key, p, /*next_tok=*/321, 0));
        g.reset_between_turns();
        g.last_prompt_snapshot_len = 640; // stale non-zero value
        g.cancel_on_poll = 1;             // first poll (the exact-hit cancel check) cancels
        const auto o = glue_prefill_sim(g, p, /*sampling=*/false, /*prev_prompt_len=*/640);
        CHECK(o.cancelled && o.restored == p.size());
        CHECK(g.prefill_cancelled);
        CHECK(g.last_prompt_snapshot_len == 0);
        CHECK(!glue_finish_sim(g, make_tokens(8, 70004)));
        verify_entry_digest(g, g.key, p, p.size()); // exact-hit entry untouched
    }

    // (e) Thrown exception during forward_chunk unwinds guard and clears last_prompt_snapshot_len.
    {
        SimGraph g(cap);
        g.bm = bm;
        g.last_prompt_snapshot_len = 555; // stale
        g.throw_on_forward = 10;
        bool threw = false;
        try {
            (void)glue_prefill_sim(g, make_tokens(128, 5400), false, 555);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        CHECK(threw);
        CHECK(g.last_prompt_snapshot_len == 0);
        // Recovery after clearing the fault condition works normally:
        g.throw_on_forward = -1;
        g.reset_between_turns();
        const auto o = glue_prefill_sim(g, make_tokens(128, 5400), false, 0);
        CHECK(!o.cancelled && o.saved_prompt && g.last_prompt_snapshot_len == 128);
    }

    // (f) saved == false falls back to (cur == 0 ? restored : prev_prompt_len):
    //     cur == 0 partial hit -> restored; cur == 0 cold miss -> 0; cur > 0 -> prev_prompt_len.
    {
        SimGraph g(256 * kKiB);
        const auto pre = make_tokens(64, 6000);
        CHECK(g.save_ids(g.key, pre, /*next_tok=*/11, 0));

        g.reset_between_turns();
        auto full = pre;
        const auto tail = make_tokens(56, 7000);
        full.insert(full.end(), tail.begin(), tail.end());
        g.force_save_false = true;
        const auto op = glue_prefill_sim(g, full, false, /*prev_prompt_len=*/17);
        CHECK(!op.cancelled && op.restored == pre.size() && !op.saved_prompt);
        CHECK(g.last_prompt_snapshot_len == pre.size()); // == restored (64)

        SimGraph g0(256 * kKiB);
        g0.force_save_false = true;
        const auto oc = glue_prefill_sim(g0, make_tokens(128, 8000), false, /*prev_prompt_len=*/42);
        CHECK(oc.restored == 0 && !oc.saved_prompt && g0.last_prompt_snapshot_len == 0);

        // Continuation with cur > 0: first turn establishes prompt snapshot at 96, decode advances cur_pos to 110.
        SimGraph gc(512 * kKiB);
        const auto p1 = make_tokens(96, 9000);
        (void)glue_prefill_sim(gc, p1, false, 0);
        CHECK(gc.last_prompt_snapshot_len == p1.size());
        CHECK(glue_finish_sim(gc, make_tokens(14, 9100))); // decode-end saved -> cur_pos = 110
        const size_t prev_prompt_len = gc.last_prompt_snapshot_len;
        CHECK(prev_prompt_len == p1.size() && gc.current_pos() == 110);

        const auto cont = make_tokens(20, 9200);
        gc.polls = 0;
        gc.prefill_cancelled = false;
        gc.cancelled = false;
        gc.force_save_false = true;
        const auto oc1 = glue_prefill_sim(gc, cont, false, prev_prompt_len);
        CHECK(!oc1.cancelled && !oc1.saved_prompt);
        CHECK(gc.last_prompt_snapshot_len == prev_prompt_len); // cur > 0, saved == false -> prev_prompt_len (96)

        // Same continuation with saved == true commits the new full prompt-end position (cur + n = 130).
        SimGraph gc2(512 * kKiB);
        (void)glue_prefill_sim(gc2, p1, false, 0);
        (void)glue_finish_sim(gc2, make_tokens(14, 9100));
        gc2.polls = 0;
        gc2.prefill_cancelled = false;
        gc2.cancelled = false;
        const auto oc2 = glue_prefill_sim(gc2, cont, false, prev_prompt_len);
        CHECK(!oc2.cancelled && oc2.saved_prompt);
        CHECK(gc2.last_prompt_snapshot_len == 130);
    }

    std::printf("[PASS] hc_glue/dense_graph ChecksSnapshots + PromptProtectGuard cancel/exact-cancel/throw/fallback + sidecar\n");
}

// 4) Gemma4 hc_term_h_ exact-hit fast path + sampled post-prefill save protection.
struct TermHCache {
    struct Entry {
        b70::HostCacheKey key{};
        std::vector<int32_t> tokens;
        std::vector<float> h_norm;
    };
    std::list<Entry> lru;
    static constexpr size_t kMaxEntries = 256;

    void clear() noexcept { lru.clear(); }
    size_t size() const noexcept { return lru.size(); }

    const std::vector<float>* find(const b70::HostCacheKey& key, const int32_t* tokens, size_t n, bool touch = false) {
        const auto it = find_iter(key, tokens, n);
        if (it == lru.end()) return nullptr;
        if (touch && it != lru.begin()) lru.splice(lru.begin(), lru, it);
        return &it->h_norm;
    }

    void touch(const b70::HostCacheKey& key, const int32_t* tokens, size_t n) { (void)find(key, tokens, n, true); }

    void erase(const b70::HostCacheKey& key, const int32_t* tokens, size_t n) {
        const auto it = find_iter(key, tokens, n);
        if (it != lru.end()) lru.erase(it);
    }

    void put(const b70::HostCacheKey& key, const std::vector<int32_t>& tokens, std::vector<float> h_norm) {
        if (tokens.empty() || h_norm.empty()) return;
        if (const auto it = find_iter(key, tokens.data(), tokens.size()); it != lru.end()) {
            it->h_norm = std::move(h_norm);
            if (it != lru.begin()) lru.splice(lru.begin(), lru, it);
            return;
        }
        lru.push_front(Entry{key, tokens, std::move(h_norm)});
        while (lru.size() > kMaxEntries) lru.pop_back();
    }

private:
    std::list<Entry>::iterator find_iter(const b70::HostCacheKey& key, const int32_t* tokens, size_t n) {
        if (!tokens || n == 0) return lru.end();
        for (auto it = lru.begin(); it != lru.end(); ++it) {
            if (it->tokens.size() == n && it->key == key && std::equal(it->tokens.begin(), it->tokens.end(), tokens))
                return it;
        }
        return lru.end();
    }
};

struct Gemma4Outcome {
    int32_t next_tok = -1;
    size_t restored = 0;
    size_t evaluated = 0;
    bool cancelled = false;
    bool fastpath = false;
};

struct Gemma4Sim {
    SimGraph g;
    TermHCache term_h;
    bool exact_prefix_h_enabled = true;
    bool sampling_active = false;
    size_t n_embd = 32;
    size_t term_h_fastpath_hits = 0;
    size_t term_h_greedy_next_used = 0;
    size_t term_h_sampled_returns = 0;
    size_t stale_term_h_erased = 0;
    size_t post_prefill_sample_saves = 0;

    explicit Gemma4Sim(size_t budget_bytes) : g(budget_bytes) {}

    Gemma4Outcome prefill_tokens(const std::vector<int32_t>& tokens) {
        g.prefill_cancelled = false;
        g.polls = 0;
        const size_t n = tokens.size();
        const int cur = g.current_pos();
        if (!g.cache.enabled()) term_h.clear();
        PromptProtectGuard guard(g.last_prompt_snapshot_len);

        const bool sampling = sampling_active;
        const b70::HostCacheKey key = g.key;

        // Gemma4 exact-prefix fast path via hc_term_h_ (gemma4_graph.hpp:1393-1454).
        if (exact_prefix_h_enabled && g.cache.enabled() && cur == 0 && n >= g.cache.min_tokens() && n_embd > 0) {
            const std::vector<float>* th = term_h.find(key, tokens.data(), n, /*touch=*/false);
            if (th != nullptr && th->size() == n_embd) {
                const b70::HostCacheEntry* hit =
                    g.cache.find_longest_prefix(key, tokens.data(), n, /*touch=*/false, /*allow_exact_without_next=*/true);
                if (hit && hit->tokens.size() == n) hit = g.checked_hc_hit(hit);
                if (hit && hit->tokens.size() == n) {
                    g.last_prompt_snapshot_len = 0;
                    PromptProtectGuard replay_guard(g.last_prompt_snapshot_len);
                    const int32_t cached_next = hit->next_tok;
                    append_evaluated(g, tokens, 0, n); // restore rows [0, n) into slot
                    if (g.cancel_requested()) {
                        g.prefill_cancelled = true;
                        return Gemma4Outcome{-1, n, 0, true, true};
                    }
                    (void)g.cache.prepare_slot(key, tokens.data(), n, /*needed_bytes=*/1, /*next_tok=*/-1);
                    term_h.touch(key, tokens.data(), n);
                    ++term_h_fastpath_hits;
                    if (!sampling && cached_next >= 0) {
                        ++term_h_greedy_next_used;
                        if (!g.cancel_requested()) {
                            replay_guard.commit(n);
                            guard.commit(n);
                        }
                        return Gemma4Outcome{cached_next, n, 0, false, true};
                    }
                    ++term_h_sampled_returns;
                    if (!g.cancel_requested()) {
                        replay_guard.commit(n);
                        guard.commit(n);
                    }
                    return Gemma4Outcome{424242, n, 0, false, true}; // score_and_sample_from_d_norm()
                }
                // KV snapshot gone or damaged: never pair this prompt with an orphaned hidden row.
                term_h.erase(key, tokens.data(), n);
                ++stale_term_h_erased;
            }
        }

        Gemma4Outcome out{};
        const size_t lookup_n = sampling ? (n > 0 ? n - 1 : 0) : n;
        if (g.cache.enabled() && cur == 0 && lookup_n > 0) {
            const b70::HostCacheEntry* hit =
                g.checked_hc_hit(g.cache.find_longest_prefix(key, tokens.data(), lookup_n, true, sampling));
            if (hit) {
                out.restored = hit->tokens.size();
                append_evaluated(g, tokens, 0, out.restored);
                if (out.restored == n) out.next_tok = hit->next_tok;
            }
        }

        bool graph_saves = false;
        if (out.restored < n) {
            size_t off = out.restored;
            bool cancelled = false;
            while (off < n && !(cancelled = g.cancel_requested())) {
                const size_t chunk = std::min<size_t>(32, n - off);
                if (g.throw_on_forward > 0 && static_cast<int>(off) < g.throw_on_forward &&
                    static_cast<int>(off + chunk) >= g.throw_on_forward) {
                    throw std::runtime_error("simulated gemma4 chunk failure");
                }
                append_evaluated(g, tokens, off, chunk);
                out.next_tok = tokens[off + chunk - 1] + 13;
                off += chunk;
            }
            out.evaluated = off - out.restored;
            if (cancelled || g.cancel_requested()) {
                g.prefill_cancelled = true;
                out.cancelled = true;
                out.next_tok = -1;
                return out;
            }
            // Gemma4 saves a sampled prompt itself right after prefill (with its last hidden row).
            graph_saves = sampling && exact_prefix_h_enabled && static_cast<size_t>(std::max(0, g.current_pos())) == n;
            if (g.cache.enabled() && !graph_saves) {
                (void)g.save_snapshot(sampling ? -1 : out.next_tok, /*protect=*/0);
            }
        }

        // Post-prefill hc_term_h_ population (gemma4_graph.hpp:1469-1506).
        if (exact_prefix_h_enabled && g.cache.enabled() && g.hist_ok &&
            static_cast<size_t>(std::max(0, g.current_pos())) == n && out.evaluated > 0 && n >= g.cache.min_tokens()) {
            bool has_exact_kv = false;
            if (sampling) {
                ++post_prefill_sample_saves;
                const size_t fallback_prot = cur == 0 ? out.restored : static_cast<size_t>(std::max(0, cur));
                const size_t ov_before = g.cache.skips_oversize();
                const size_t pr_before = g.cache.skips_protected();
                const bool saved = g.save_snapshot(/*next_tok=*/-1, /*protect=*/0);
                const bool already_present =
                    (!saved && g.cache.skips_oversize() == ov_before && g.cache.skips_protected() == pr_before);
                if (saved) {
                    term_h.put(key, g.hist, std::vector<float>(n_embd, 0.5f));
                } else {
                    term_h.erase(key, tokens.data(), n);
                }
                const size_t commit_len = (saved || already_present) ? n : fallback_prot;
                if (!g.cancel_requested()) guard.commit(commit_len);
                return out;
            }
            const b70::HostCacheEntry* exact =
                g.cache.find_longest_prefix(key, tokens.data(), n, /*touch=*/false, /*allow_exact_without_next=*/false);
            has_exact_kv = (exact != nullptr && exact->tokens.size() == n);
            if (has_exact_kv) {
                term_h.put(key, g.hist, std::vector<float>(n_embd, 0.25f));
                if (!g.cancel_requested()) guard.commit(n);
            } else {
                if (!g.cancel_requested()) guard.commit(cur == 0 ? out.restored : static_cast<size_t>(std::max(0, cur)));
            }
        } else {
            if (g.cache.enabled() && g.hist_ok && out.evaluated > 0 && !g.hist.empty()) {
                term_h.erase(key, g.hist.data(), g.hist.size());
            }
            if (!g.cancel_requested()) guard.commit(cur == 0 ? out.restored : static_cast<size_t>(std::max(0, cur)));
        }
        return out;
    }

    bool finish_request(const std::vector<int32_t>& gen) {
        if (!g.hist_ok || !g.cache.enabled()) return false;
        g.hist.insert(g.hist.end(), gen.begin(), gen.end());
        g.cur_pos = static_cast<int>(g.hist.size());
        const size_t prot = g.protect_prompt ? g.last_prompt_snapshot_len : 0;
        const bool saved = g.save_snapshot(/*next_tok=*/-1, prot);
        if (saved) term_h.erase(g.key, g.hist.data(), g.hist.size());
        return saved;
    }
};

void test_gemma4_exact_hit_fastpath_and_sampled_protection() {
    const size_t cap = 80 * kKiB; // prompt 128 tok -> 56 KiB, tight budget 1x <= cap < 2x

    // (a) Sampled post-prefill save is protected at finish_request; next identical prompt hits hc_term_h_ fast path.
    {
        Gemma4Sim s(cap);
        s.sampling_active = true;
        const auto p1 = make_tokens(128, 11000);
        const auto gen1 = make_tokens(12, 12000);

        Gemma4Outcome o1 = s.prefill_tokens(p1);
        CHECK(!o1.cancelled && o1.evaluated == p1.size());
        CHECK(s.post_prefill_sample_saves == 1);
        CHECK(s.g.last_prompt_snapshot_len == p1.size());
        CHECK(s.term_h.find(s.g.key, p1.data(), p1.size()) != nullptr);

        CHECK(!s.finish_request(gen1)); // decode-end skipped to protect prompt-end snapshot!
        CHECK(s.g.cache.skips_protected() == 1 && s.g.cache.evictions() == 0);
        verify_entry_digest(s.g, s.g.key, p1, p1.size()); // next_tok=-1 sampled KV snapshot digest intact

        // Turn 2 identical prompt (new request, cur_pos == 0, term_h_ and KV both resident):
        s.g.reset_between_turns();
        Gemma4Outcome o2 = s.prefill_tokens(p1);
        CHECK(o2.fastpath && o2.evaluated == 0 && o2.restored == p1.size());
        CHECK(s.term_h_fastpath_hits == 1 && s.term_h_sampled_returns == 1);
        CHECK(s.g.last_prompt_snapshot_len == p1.size());
        const size_t skips_before = s.g.cache.skips_protected();
        CHECK(!s.finish_request(make_tokens(10, 12100)));
        CHECK(s.g.cache.skips_protected() == skips_before + 1 && s.g.cache.evictions() == 0);
    }

    // (b) Greedy hc_term_h_ exact-hit fast path returns cached next_tok without trunk evaluation and protects KV at finish.
    {
        Gemma4Sim s(cap);
        s.sampling_active = false;
        const auto p = make_tokens(128, 13000);
        Gemma4Outcome o1 = s.prefill_tokens(p);
        CHECK(!o1.fastpath && o1.next_tok > 0);
        CHECK(s.term_h.find(s.g.key, p.data(), p.size()) != nullptr);
        s.g.reset_between_turns();

        const size_t ev_before = s.g.cache.evictions();
        Gemma4Outcome o2 = s.prefill_tokens(p);
        CHECK(o2.fastpath && o2.evaluated == 0 && o2.restored == p.size());
        CHECK(s.term_h_greedy_next_used == 1 && o2.next_tok == o1.next_tok);
        CHECK(s.g.last_prompt_snapshot_len == p.size());
        CHECK(!s.finish_request(make_tokens(16, 13500)));
        CHECK(s.g.cache.skips_protected() >= 1 && s.g.cache.evictions() == ev_before);
    }

    // (c) Stale term_h when KV snapshot was evicted -> term_h erased and normal prefill runs.
    {
        Gemma4Sim s(cap);
        s.sampling_active = true;
        const auto p1 = make_tokens(128, 14000);
        (void)s.prefill_tokens(p1);
        CHECK(s.term_h.find(s.g.key, p1.data(), p1.size()) != nullptr);

        // Evict p1's KV entry under tight budget by inserting a larger unrelated snapshot with prot=0.
        s.g.reset_between_turns();
        const auto other = make_tokens(170, 15000); // 66.5 KiB -> p1 (56 KiB) cannot stay with it under 80 KiB
        CHECK(s.g.save_ids(s.g.key, other, 99, 0));
        CHECK(s.g.cache.find_longest_prefix(s.g.key, p1.data(), p1.size(), false, true) == nullptr);
        // term_h still holds p1's hidden row (KV eviction doesn't notify term_h directly):
        CHECK(s.term_h.find(s.g.key, p1.data(), p1.size()) != nullptr);

        s.g.reset_between_turns();
        const size_t stale_before = s.stale_term_h_erased;
        Gemma4Outcome o = s.prefill_tokens(p1);
        CHECK(s.stale_term_h_erased == stale_before + 1);
        CHECK(!o.fastpath && o.restored == 0 && o.evaluated == p1.size()); // recomputed cleanly
    }
    std::printf("[PASS] gemma4 hc_term_h_ exact-hit fast path + sampled post-prefill save protection\n");
}

// 5) Qwen3.5 / LFM3: last_cut_len_ takes precedence over last_prompt_snapshot_len when non-zero.
struct CutGuard {
    size_t& cut;
    bool commit = false;
    ~CutGuard() {
        if (!commit) cut = 0;
    }
};

size_t cut_prot_len(const SimGraph& g) noexcept {
    if (!g.protect_prompt) return 0;
    return g.last_cut_len != 0 ? g.last_cut_len : g.last_prompt_snapshot_len;
}

PrefillOutcome cut_prefill_sim(SimGraph& g, const std::vector<int32_t>& tokens, size_t derived_cut, size_t prev_prompt_len) {
    g.prefill_cancelled = false;
    g.polls = 0;
    g.last_cut_len = 0;
    CutGuard cg{g.last_cut_len};
    const int cur = g.current_pos();
    const size_t n = tokens.size();
    const size_t active_cut = (g.cache.enabled() && cur == 0) ? derived_cut : 0;
    g.last_cut_len = 0;

    PrefillOutcome out{};
    if (g.cache.enabled() && cur == 0 && n > 0) {
        const b70::HostCacheEntry* hit = g.checked_hc_hit(g.cache.find_longest_prefix(g.key, tokens.data(), n, true, false));
        if (hit) {
            out.restored = hit->tokens.size();
            append_evaluated(g, tokens, 0, out.restored);
            if (out.restored == n) {
                if (g.cancel_requested()) {
                    g.prefill_cancelled = true;
                    out.cancelled = true;
                    out.next_tok = -1;
                    return out; // CutGuard resets last_cut_len = 0
                }
                out.next_tok = hit->next_tok;
            }
        }
    }
    if (active_cut > 0) {
        if (out.restored == active_cut) {
            g.last_cut_len = active_cut;
        } else if (out.restored > active_cut) {
            const b70::HostCacheEntry* cut_hit =
                g.cache.find_longest_prefix(g.key, tokens.data(), active_cut, true, true);
            if (cut_hit && cut_hit->tokens.size() == active_cut) g.last_cut_len = active_cut;
        }
    }
    size_t fallback_prompt_len = (cur == 0) ? out.restored : prev_prompt_len;

    if (out.restored < n) {
        size_t off = out.restored;
        bool cancelled = false;
        while (off < n && !(cancelled = g.cancel_requested())) {
            // Stop chunks at cut boundary so the pre-think cut snapshot is taken at exact position cut.
            size_t next = std::min(off + 32, n);
            if (active_cut > off && active_cut < next) next = active_cut;
            const size_t chunk = next - off;
            if (g.throw_on_forward > 0 && static_cast<int>(off) < g.throw_on_forward &&
                static_cast<int>(next) >= g.throw_on_forward) {
                throw std::runtime_error("simulated lfm3 chunk failure");
            }
            append_evaluated(g, tokens, off, chunk);
            out.next_tok = tokens[next - 1] + 5;
            off = next;
            if (active_cut > 0 && off == active_cut && g.cache.enabled() && !g.cancel_requested()) {
                const size_t ov_before = g.cache.skips_oversize();
                const size_t pr_before = g.cache.skips_protected();
                const bool cut_saved =
                    g.save_ids(g.key, std::vector<int32_t>(tokens.begin(), tokens.begin() + static_cast<std::ptrdiff_t>(active_cut)),
                               /*next_tok=*/-1, /*protect=*/0);
                const bool cut_already =
                    (!cut_saved && g.cache.skips_oversize() == ov_before && g.cache.skips_protected() == pr_before);
                if (cut_saved || cut_already) {
                    g.last_cut_len = active_cut;
                    fallback_prompt_len = active_cut;
                }
            }
        }
        out.evaluated = off - out.restored;
        if (cancelled || g.cancel_requested()) {
            g.prefill_cancelled = true;
            out.cancelled = true;
            out.next_tok = -1;
            return out; // CutGuard resets last_cut_len = 0
        }
        if (g.cache.enabled() && static_cast<size_t>(std::max(0, g.current_pos())) == n) {
            // LFM3 prefill prompt-end save passes last_cut_len_ as protected_prefix_len.
            out.saved_prompt = g.save_snapshot(out.next_tok, g.last_cut_len);
        }
    }

    const size_t saved_pos = static_cast<size_t>(std::max(0, g.current_pos()));
    g.last_prompt_snapshot_len = out.saved_prompt ? saved_pos : fallback_prompt_len;
    if (!g.cancel_requested()) cg.commit = true;
    return out;
}

bool cut_finish_sim(SimGraph& g, const std::vector<int32_t>& gen) {
    if (g.last_req_cancelled() || !g.cache.enabled()) return false;
    g.hist.insert(g.hist.end(), gen.begin(), gen.end());
    g.cur_pos = static_cast<int>(g.hist.size());
    return g.save_snapshot(-1, cut_prot_len(g));
}

void test_qwen35_lfm3_cut_and_prompt_precedence() {
    // (a) last_cut_len > 0 takes precedence over last_prompt_snapshot_len.
    {
        SimGraph g(100 * kKiB);
        g.bm = ByteModel{16 * kKiB, 512}; // cut 32 -> 32 KiB, prompt 80 -> 56 KiB, decode 96 -> 64 KiB; cap = 100 KiB
        const auto prompt = make_tokens(80, 16000);
        const size_t cut_len = 32;

        const auto o = cut_prefill_sim(g, prompt, cut_len, 0);
        CHECK(!o.cancelled && o.saved_prompt);
        CHECK(g.last_cut_len == cut_len && g.last_prompt_snapshot_len == prompt.size());
        CHECK(cut_prot_len(g) == cut_len); // last_cut_len_ wins over last_prompt_snapshot_len
        CHECK(g.cache.entry_count() == 2 && g.cache.evictions() == 0); // cut + prompt-end both fit initially

        // Decode-end (64K) fits alongside cut (32K = 96K <= 100K) by evicting prompt-end (56K):
        CHECK(cut_finish_sim(g, make_tokens(16, 17000)));
        CHECK(g.cache.skips_protected() == 0 && g.cache.evictions() == 1 && g.cache.entry_count() == 2);

        auto lcp_probe = std::vector<int32_t>(prompt.begin(), prompt.begin() + static_cast<std::ptrdiff_t>(cut_len));
        lcp_probe.push_back(99999); // n = 33
        const b70::HostCacheEntry* hc = g.cache.find_longest_prefix(g.key, lcp_probe.data(), lcp_probe.size(), false);
        CHECK(hc != nullptr && hc->tokens.size() == cut_len);
        verify_entry_digest(g, g.key, std::vector<int32_t>(prompt.begin(), prompt.begin() + static_cast<std::ptrdiff_t>(cut_len)),
                            cut_len);
        auto p_div = prompt;
        p_div.push_back(88888); // n = 81: prompt-end (80) gone -> longest match is cut (32)
        const b70::HostCacheEntry* hp = g.cache.find_longest_prefix(g.key, p_div.data(), p_div.size(), false);
        CHECK(hp != nullptr && hp->tokens.size() == cut_len);
    }

    // (b) last_cut_len == 0 (no think tail cut): protects last_prompt_snapshot_len under tight budget.
    {
        SimGraph g(80 * kKiB);
        const auto p = make_tokens(128, 18000);
        const auto o = cut_prefill_sim(g, p, /*derived_cut=*/0, 0);
        CHECK(!o.cancelled && o.saved_prompt && g.last_cut_len == 0);
        CHECK(g.last_prompt_snapshot_len == p.size());
        CHECK(cut_prot_len(g) == p.size());
        CHECK(!cut_finish_sim(g, make_tokens(16, 19000)));
        CHECK(g.cache.skips_protected() == 1 && g.cache.evictions() == 0);

        g.reset_between_turns();
        auto t2 = p;
        t2.push_back(19191);
        const b70::HostCacheEntry* h = g.cache.find_longest_prefix(g.key, t2.data(), t2.size(), false);
        CHECK(h != nullptr && h->tokens.size() == p.size());

        // Also verify Qwen35 prompt-end protection with nonzero cut still protects fallback when cut save absent:
        SimGraph q(80 * kKiB);
        q.bm = ByteModel{};
        q.last_cut_len = 0;
        q.last_prompt_snapshot_len = p.size();
        CHECK(q.save_ids(q.key, p, 5, 0));
        q.hist = p;
        q.cur_pos = static_cast<int>(p.size());
        CHECK(!cut_finish_sim(q, make_tokens(10, 19200)));
        CHECK(q.cache.skips_protected() == 1);
    }

    // (c) CutGuard clears last_cut_len on cancel and on thrown exception (never protects stale cut).
    {
        SimGraph g(512 * kKiB);
        g.cancel_on_poll = 2;
        const auto o = cut_prefill_sim(g, make_tokens(96, 20000), /*derived_cut=*/32, 0);
        CHECK(o.cancelled && g.last_cut_len == 0);

        SimGraph g2(512 * kKiB);
        g2.throw_on_forward = 40;
        bool threw = false;
        try {
            (void)cut_prefill_sim(g2, make_tokens(96, 20100), /*derived_cut=*/64, 0);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        CHECK(threw && g2.last_cut_len == 0);

        // protect_prompt=false opts out cleanly even with last_cut_len > 0.
        SimGraph g3(80 * kKiB);
        g3.protect_prompt = false;
        const auto p = make_tokens(128, 20200);
        (void)cut_prefill_sim(g3, p, /*derived_cut=*/32, 0);
        g3.last_cut_len = p.size();
        CHECK(cut_prot_len(g3) == 0);
    }
    std::printf("[PASS] qwen35/lfm3 last_cut_len precedence over last_prompt_snapshot_len + CutGuard + opt-out\n");
}

// 6) Edge cases.
void test_edge_cases() {
    // (a) Mode change clears last_prompt_snapshot_len (and last_cut_len) and isolates old key entries.
    {
        SimGraph g(512 * kKiB);
        const auto p = make_tokens(128, 21000);
        (void)glue_prefill_sim(g, p, false, 0);
        CHECK(g.last_prompt_snapshot_len == p.size());
        g.last_cut_len = 32;

        const b70::HostCacheKey old_key = g.key;
        // Quality mode transition (Balanced -> Lossless) resets request snapshot tracking:
        g.key.quality_mode = 0; // Lossless
        g.key.q8_kv = false;
        g.last_prompt_snapshot_len = 0;
        g.last_cut_len = 0;
        g.reset_between_turns();
        CHECK(g.last_prompt_snapshot_len == 0 && g.last_cut_len == 0);

        // Old snapshot is under old key: new-mode lookup cannot match or protect it via length alone.
        auto p_probe = p;
        p_probe.push_back(21212);
        CHECK(g.cache.find_longest_prefix(g.key, p_probe.data(), p_probe.size()) == nullptr);
        verify_entry_digest(g, old_key, p, p.size());

        // Cache reconfigure to disabled clears entries and used_bytes:
        g.cache.configure(false, 0, 16);
        CHECK(!g.cache.enabled() && g.cache.entry_count() == 0 && g.cache.used_bytes() == 0);
    }

    // (b) Unrelated key / non-prefix tokens are NOT protected by protected_prefix_len.
    {
        SimGraph g(80 * kKiB); // holds one 56 KiB snapshot, cannot hold two
        const auto pa = make_tokens(128, 22000);
        CHECK(g.save_ids(g.key, pa, 31, 0));

        // Same token bytes but DIFFERENT HostCacheKey:
        b70::HostCacheKey key_b = g.key;
        key_b.q8_kv = true;
        CHECK(g.save_ids(key_b, pa, 32, pa.size())); // A is not protected for key B -> A evicted
        CHECK(g.cache.skips_protected() == 0 && g.cache.evictions() == 1);

        // Same key but tokens NOT a prefix of incoming sequence:
        SimGraph g2(80 * kKiB);
        const auto pa2 = make_tokens(128, 23000);
        CHECK(g2.save_ids(g2.key, pa2, 33, 0));
        auto divergent = pa2;
        divergent[0] ^= 0x1234; // different first token -> pa2 not a prefix of divergent
        const auto d_gen = make_tokens(8, 23500);
        divergent.insert(divergent.end(), d_gen.begin(), d_gen.end());
        CHECK(g2.save_ids(g2.key, divergent, 34, pa2.size()));
        CHECK(g2.cache.skips_protected() == 0 && g2.cache.evictions() == 1);
    }

    // (c) 0-token decode dedup: protected_prefix_len == n -> not treated as protected conflict.
    {
        SimGraph g(512 * kKiB);
        const auto p = make_tokens(120, 24000);
        const size_t n = p.size();
        CHECK(g.save_ids(g.key, p, /*next_tok=*/42, 0));

        auto e = make_entry(g.key, p, g.bm.bytes(n), /*next_tok=*/42);
        CHECK(b70::ram_integrity::insert_with_digests(g.sidecar, g.cache, std::move(e), n));
        CHECK(g.cache.skips_protected() == 0 && g.cache.evictions() == 0 && g.cache.entry_count() == 1);
        verify_entry_digest(g, g.key, p, n);

        // prepare_slot dedup path with identical next_tok also skips cleanly without skips_protected:
        CHECK(!g.cache.prepare_slot(g.key, p.data(), n, g.bm.bytes(n), /*next_tok=*/42, n));
        CHECK(g.cache.skips_protected() == 0 && g.cache.entry_count() == 1);
    }

    // (d) Both-fit keeps BOTH snapshots; MRU eviction drops older unrelated turn first.
    {
        SimGraph g(130 * kKiB); // old(80)=44K, p1(128)=56K, d1(144)=60K; p1+d1=116K <= 130K < 160K all three
        const auto old_p = make_tokens(80, 25000);
        const auto p1 = make_tokens(128, 25100);
        auto d1 = p1;
        const auto gen1 = make_tokens(16, 26000);
        d1.insert(d1.end(), gen1.begin(), gen1.end());

        CHECK(g.save_ids(g.key, old_p, 10, 0));
        CHECK(g.save_ids(g.key, p1, 20, 0));
        CHECK(g.cache.evictions() == 0 && g.cache.entry_count() == 2);

        // Touch older unrelated entry so it sits at MRU front while protected p1 would otherwise be LRU:
        const b70::HostCacheEntry* t_old =
            g.cache.find_longest_prefix(g.key, old_p.data(), old_p.size(), /*touch=*/true, /*allow_exact_without_next=*/true);
        CHECK(t_old != nullptr && t_old->tokens.size() == old_p.size());

        g.hist = d1;
        g.cur_pos = static_cast<int>(d1.size());
        CHECK(g.save_snapshot(/*next_tok=*/-1, /*protect=*/p1.size())); // both fit -> decode-end saved
        CHECK(g.cache.skips_protected() == 0);
        CHECK(g.cache.evictions() == 1 && g.cache.entry_count() == 2);

        auto old_q = old_p;
        old_q.push_back(27001);
        CHECK(g.cache.find_longest_prefix(g.key, old_q.data(), old_q.size(), false) == nullptr); // older turn evicted
        verify_entry_digest(g, g.key, p1, p1.size()); // prompt-end kept
        verify_entry_digest(g, g.key, d1, d1.size()); // decode-end kept
    }

    // (e) Oversize skip unchanged (skips_oversize == 1) even when protected prompt is resident.
    {
        SimGraph g(80 * kKiB);
        const auto p = make_tokens(128, 28000);
        CHECK(g.save_ids(g.key, p, 10, 0));
        auto full = p;
        const auto gen = make_tokens(16, 28100);
        full.insert(full.end(), gen.begin(), gen.end());
        auto big = make_entry(g.key, full, 80 * kKiB + 1, -1); // larger than max_bytes_
        CHECK(!b70::ram_integrity::insert_with_digests(g.sidecar, g.cache, std::move(big), p.size()));
        CHECK(g.cache.skips_oversize() == 1);
        CHECK(g.cache.skips_protected() == 0); // oversize rejected before protected check
        CHECK(g.cache.evictions() == 0 && g.cache.entry_count() == 1);
        verify_entry_digest(g, g.key, p, p.size());

        SimGraph g2(80 * kKiB);
        CHECK(!g2.cache.prepare_slot(g2.key, full.data(), full.size(), 80 * kKiB + 1, -1, 0));
        CHECK(g2.cache.skips_oversize() == 1 && g2.cache.entry_count() == 0);
    }

    std::printf("[PASS] edge cases: mode change reset, unrelated key unprotected, 0-token dedup, MRU both-fit, oversize\n");
}

// 7) Negative mutation checks: disabling protected_prefix_len (forcing it to 0 at insert) drops warm hits to 0.
void test_negative_mutation_protection_disabled() {
    struct Stats {
        size_t warm_restored;
        size_t skips_protected;
        size_t evictions;
    };
    const size_t cap = 80 * kKiB;
    const auto p1 = make_tokens(128, 30000);
    auto t2 = p1;
    const auto bridge = make_tokens(20, 31000); // cleaned assistant summary replaces generated tokens
    t2.insert(t2.end(), bridge.begin(), bridge.end());

    auto run = [&](int family, bool protect_on) -> Stats {
        SimGraph g(cap, family == 0 ? muse_key(0) : default_key());
        g.protect_prompt = protect_on;
        switch (family) {
        case 0: { // Muse prompt-end
            (void)glue_prefill_sim(g, p1, false, 0, 0);
            (void)glue_finish_sim(g, make_tokens(12, 32001));
            break;
        }
        case 1: { // DSV41 Turn-1 fallback (last_lcp == 0)
            g.last_lcp_snapshot_len = 0;
            (void)glue_prefill_sim(g, p1, false, 0, 0);
            g.last_lcp_snapshot_len = 0;
            g.last_prompt_snapshot_len = p1.size();
            (void)dsv41_finish_sim(g, make_tokens(12, 32002));
            break;
        }
        case 2: { // hc_glue / dense_graph prompt-end
            (void)glue_prefill_sim(g, p1, false, 0, 0);
            (void)glue_finish_sim(g, make_tokens(12, 32003));
            break;
        }
        case 3: { // Gemma4 sampled post-prefill save
            Gemma4Sim s(cap);
            s.sampling_active = true;
            s.g.protect_prompt = protect_on;
            (void)s.prefill_tokens(p1);
            (void)s.finish_request(make_tokens(12, 32004));
            const b70::HostCacheEntry* h = s.g.cache.find_longest_prefix(s.g.key, t2.data(), t2.size(), false);
            return Stats{h ? h->tokens.size() : 0, s.g.cache.skips_protected(), s.g.cache.evictions()};
        }
        default: { // Qwen3.5 / LFM3 prompt-end fallback (last_cut_len == 0)
            (void)cut_prefill_sim(g, p1, /*derived_cut=*/0, 0);
            (void)cut_finish_sim(g, make_tokens(12, 32005));
            break;
        }
        }
        const b70::HostCacheEntry* h = g.cache.find_longest_prefix(g.key, t2.data(), t2.size(), false);
        return Stats{h ? h->tokens.size() : 0, g.cache.skips_protected(), g.cache.evictions()};
    };

    const char* names[5] = {"muse", "deepseek41", "hc_glue/dense", "gemma4", "qwen35/lfm3"};
    for (int fam = 0; fam < 5; ++fam) {
        const Stats fixed = run(fam, /*protect_on=*/true);
        const Stats mutated = run(fam, /*protect_on=*/false); // forces protected_prefix_len = 0
        CHECK(fixed.warm_restored == p1.size());
        CHECK(fixed.skips_protected >= 1);
        CHECK(fixed.evictions == 0);
        CHECK(mutated.warm_restored == 0); // disabling protected_prefix_len alone drops warm hit to 0!
        CHECK(mutated.skips_protected == 0);
        CHECK(mutated.evictions >= 1);
        std::printf("[PASS] negative mutation %-14s : protected warm=%zu (skips_prot=%zu, evict=%zu) -> disabled warm=%zu (evict=%zu)\n",
                    names[fam], fixed.warm_restored, fixed.skips_protected, fixed.evictions,
                    mutated.warm_restored, mutated.evictions);
    }
}

// 8) 4-thread TSan check: concurrent lookups on thread-local caches + concurrent verify on shared sidecar.
void test_concurrent_readonly_lookups() {
    constexpr size_t kEntries = 32;
    constexpr size_t kThreads = 4;
    constexpr size_t kIters = 10000;

    std::vector<b70::HostCacheKey> keys(kEntries);
    std::vector<std::vector<int32_t>> tokens(kEntries);
    std::vector<std::vector<std::vector<uint8_t>>> blobs(kEntries, std::vector<std::vector<uint8_t>>(1));
    std::vector<uint64_t> metas(kEntries, 0);
    b70::ram_integrity::HostKvChecksumSidecar shared_sidecar;

    for (size_t i = 0; i < kEntries; ++i) {
        keys[i] = default_key();
        tokens[i] = make_tokens(48 + i * 4, static_cast<int32_t>(50000 + i * 1000));
        auto e = make_entry(keys[i], tokens[i], 4096, static_cast<int32_t>(100 + i));
        blobs[i][0].assign(e.rank_blobs[0].data(), e.rank_blobs[0].data() + e.rank_blobs[0].count);
        metas[i] = b70::ram_integrity::host_kv_meta_digest(e);
        shared_sidecar.record(b70::ram_integrity::host_kv_key(keys[i], tokens[i]), blobs[i], metas[i]);
    }

    std::array<size_t, kThreads> verified_ok{};
    std::array<size_t, kThreads> lookup_hits{};
    std::vector<std::thread> threads;
    struct JoinAll {
        std::vector<std::thread>& t;
        ~JoinAll() {
            for (auto& x : t) {
                if (x.joinable()) x.join();
            }
        }
    } joiner{threads};
    threads.reserve(kThreads);
    for (size_t tid = 0; tid < kThreads; ++tid) {
        threads.emplace_back([&, tid]() {
            // Thread-local cache instance: find_longest_prefix mutates its own hit/LRU counters only.
            b70::HostPrefixCache local_cache(true, 16 * kMiB, 16);
            for (size_t i = 0; i < kEntries; ++i) {
                auto e = make_entry(keys[i], tokens[i], 4096, static_cast<int32_t>(100 + i));
                local_cache.insert(std::move(e), 0);
            }
            size_t lok = 0, lhit = 0;
            for (size_t it = 0; it < kIters; ++it) {
                const size_t idx = (it * 7 + tid) % kEntries;
                const b70::HostCacheEntry* h =
                    local_cache.find_longest_prefix(keys[idx], tokens[idx].data(), tokens[idx].size(), /*touch=*/(it % 2 == 0));
                if (h != nullptr && h->tokens.size() == tokens[idx].size()) ++lhit;

                bool found = false;
                const auto mm = shared_sidecar.verify(
                    b70::ram_integrity::host_kv_key(keys[idx], tokens[idx]), blobs[idx], &found, metas[idx]);
                if (mm.ok && found) ++lok;
            }
            verified_ok[tid] = lok; // each thread writes only its own slot
            lookup_hits[tid] = lhit;
        });
    }
    for (auto& t : threads) t.join();

    for (size_t tid = 0; tid < kThreads; ++tid) {
        CHECK(verified_ok[tid] == kIters);
        CHECK(lookup_hits[tid] == kIters);
    }
    std::printf("[PASS] 4-thread concurrent cache lookups + shared sidecar verify (%zu iterations/thread)\n", kIters);
}

void test_sampled_prompt_retry_dedup_already_present() {
    // Amendment A regression test: when sampling==true, lookup_n = n - 1 so an already-cached exact
    // prompt of length n returns restored=0 (or shorter prefix < n). The post-prefill save returns false
    // via dedup with skips_oversize and skips_protected unchanged -> already_present=true sets prot=n
    // without polluting hits_/misses_, so finish_request() skips decode-end and preserves the prompt!
    const size_t cap = 512ULL * kKiB;
    const size_t snap_p = 406ULL * kKiB;
    const size_t snap_d = 408ULL * kKiB;
    const auto p = make_tokens(128, 9000);
    auto full = p;
    full.push_back(99901);
    full.push_back(99902);

    b70::HostPrefixCache cache(true, cap, 16);
    const auto key = default_key();

    // Cold sampled prompt saves exact entry at length p.size() with next_tok = -1.
    CHECK(cache.prepare_slot(key, p.data(), p.size(), snap_p, /*next_tok=*/-1, /*protect=*/0));
    b70::HostCacheEntry e{};
    e.key = key;
    e.tokens = p;
    e.next_tok = -1;
    e.rank_blobs.resize(1);
    e.rank_blobs[0].resize(snap_p);
    CHECK(cache.insert(std::move(e), 0));

    // Resend same prompt with sampling==true -> lookup_n = n - 1 misses exact entry at n.
    const auto* h = cache.find_longest_prefix(key, p.data(), p.size() - 1, /*touch=*/true, /*allow_exact_without_next=*/true);
    CHECK(h == nullptr);
    const size_t hits_before = cache.hits();
    const size_t misses_before = cache.misses();
    const size_t ov_before = cache.skips_oversize();
    const size_t pr_before = cache.skips_protected();

    // Post-prefill save_snapshot checks ov_before/pr_before around prepare_slot -> detects already_present=true!
    const bool prep = cache.prepare_slot(key, p.data(), p.size(), snap_p, /*next_tok=*/-1, /*protect=*/0);
    CHECK(!prep);
    const bool already_present = (cache.skips_oversize() == ov_before && cache.skips_protected() == pr_before);
    CHECK(already_present);
    CHECK(cache.hits() == hits_before && cache.misses() == misses_before);

    // Protecting p.size() (via already_present) skips decode-end and prevents self-eviction!
    const size_t prot = already_present ? p.size() : 0;
    CHECK(!cache.prepare_slot(key, full.data(), full.size(), snap_d, /*next_tok=*/-1, prot));
    CHECK(cache.skips_protected() == pr_before + 1);
    CHECK(cache.evictions() == 0);
    CHECK(cache.find_longest_prefix(key, p.data(), p.size(), /*touch=*/false, /*allow_exact_without_next=*/true) != nullptr);

    // Contrast: without already_present (prot=0), finish_request self-evicts p!
    CHECK(cache.prepare_slot(key, full.data(), full.size(), snap_d, /*next_tok=*/-1, /*protect=*/0));
    CHECK(cache.evictions() == 1);
    std::printf("[PASS] sampled_prompt_retry_dedup_already_present\n");
}

void test_v2_gemma_dsv_lfm3_edge_contracts() {
    const auto key = default_key();

    // 1) Gemma4: sampled retry with already_present==true keeps has_exact_kv==false while prot==n.
    {
        const auto p = make_tokens(96, 12000);
        const size_t snap_p = 256ULL * kKiB;
        b70::HostPrefixCache cache(true, 384ULL * kKiB, 16);
        CHECK(cache.prepare_slot(key, p.data(), p.size(), snap_p, /*next_tok=*/-1, 0));
        auto e = make_entry(key, p, snap_p, -1);
        CHECK(cache.insert(std::move(e), 0));

        const size_t ov_before = cache.skips_oversize();
        const size_t pr_before = cache.skips_protected();
        const bool saved = cache.prepare_slot(key, p.data(), p.size(), snap_p, /*next_tok=*/-1, 0);
        const bool already_present =
            (!saved && cache.skips_oversize() == ov_before && cache.skips_protected() == pr_before);
        CHECK(!saved);
        CHECK(already_present);
        const bool has_exact_kv = saved; // Gemma4 never pairs new term_h with a pre-existing KV snapshot.
        const bool cancelled = false;
        const size_t last_prompt_snapshot_len =
            cancelled ? 0 : ((saved || already_present) ? p.size() : 0);
        CHECK(!has_exact_kv);
        CHECK(last_prompt_snapshot_len == p.size());

        // Real Gemma4 exact-hit replay cancel via PromptProtectGuard clears last_prompt_snapshot_len.
        Gemma4Sim sc(80 * kKiB);
        sc.sampling_active = true;
        const auto pc = make_tokens(128, 12500);
        const Gemma4Outcome oc1 = sc.prefill_tokens(pc);
        CHECK(!oc1.cancelled && sc.g.last_prompt_snapshot_len == pc.size());
        sc.g.reset_between_turns();
        sc.g.cancel_on_poll = 1;
        const Gemma4Outcome oc2 = sc.prefill_tokens(pc);
        CHECK(oc2.cancelled && oc2.fastpath && sc.g.last_prompt_snapshot_len == 0);

        // P1-1 regression: evict KV while retaining term_h(P), reconstruct P via 2-step continuation F,
        // and verify stale term_h(P) is erased before finish_request() protects the new KV snapshot.
        Gemma4Sim sp(80 * kKiB);
        sp.sampling_active = true;
        const auto pp = make_tokens(128, 12700);
        (void)sp.prefill_tokens(pp);
        CHECK(sp.term_h.find(sp.g.key, pp.data(), pp.size()) != nullptr);
        sp.g.reset_between_turns();
        const auto filler = make_tokens(128, 12800);
        CHECK(sp.g.save_ids(sp.g.key, filler, -1, 0)); // evicts pp KV, leaves term_h(pp) orphaned
        CHECK(sp.g.cache.find_longest_prefix(sp.g.key, pp.data(), pp.size(), false, true) == nullptr);
        CHECK(sp.term_h.find(sp.g.key, pp.data(), pp.size()) != nullptr);
        const std::vector<int32_t> part1(pp.begin(), pp.begin() + 64);
        const std::vector<int32_t> part2(pp.begin() + 64, pp.end());
        (void)sp.prefill_tokens(part1);
        (void)sp.prefill_tokens(part2); // continuation: cur_pos != part2.size()
        CHECK(sp.g.hist == pp);
        CHECK(sp.term_h.find(sp.g.key, pp.data(), pp.size()) == nullptr);
    }

    // 2) DeepSeek-V4.1: sampled retry of a cached greedy prompt uses next_tok=-1 dedup,
    //    preserves the cached greedy next_tok, and protects prompt length n against decode-end.
    {
        const auto p = make_tokens(128, 22000);
        auto full = p;
        full.push_back(777);
        const size_t snap_p = 400ULL * kKiB;
        const size_t snap_d = 404ULL * kKiB;
        b70::HostPrefixCache cache(true, 512ULL * kKiB, 16);

        // Cold greedy save with next_tok=42.
        CHECK(cache.prepare_slot(key, p.data(), p.size(), snap_p, /*next_tok=*/42, 0));
        auto e = make_entry(key, p, snap_p, 42);
        CHECK(cache.insert(std::move(e), 0));

        // Sampled retry misses exact n via lookup_n = n - 1, then saves with next_tok=-1.
        CHECK(cache.find_longest_prefix(key, p.data(), p.size() - 1, true, true) == nullptr);
        const size_t ov_before = cache.skips_oversize();
        const size_t pr_before = cache.skips_protected();
        const bool saved = cache.prepare_slot(key, p.data(), p.size(), snap_p, /*next_tok=*/-1, 0);
        const bool already_present =
            (!saved && cache.skips_oversize() == ov_before && cache.skips_protected() == pr_before);
        CHECK(!saved);
        CHECK(already_present);
        const size_t commit_len = (saved || already_present) ? p.size() : 0;
        CHECK(commit_len == p.size());

        // Cached greedy entry keeps next_tok=42 and is protected from decode-end eviction.
        const auto* greedy_hit = cache.find_longest_prefix(key, p.data(), p.size(), false, false);
        CHECK(greedy_hit != nullptr && greedy_hit->next_tok == 42);
        CHECK(!cache.prepare_slot(key, full.data(), full.size(), snap_d, /*next_tok=*/-1, commit_len));
        CHECK(cache.evictions() == 0);
    }

    // 3) LFM3: evicted derived cut does not shadow resident full prompt on exact retry.
    {
        const auto p = make_tokens(128, 32000);
        const size_t derived_cut = 64;
        auto full = p;
        full.push_back(888);
        const size_t snap_p = 400ULL * kKiB;
        const size_t snap_d = 404ULL * kKiB;
        b70::HostPrefixCache cache(true, 512ULL * kKiB, 16);

        // Only full prompt p is resident; derived_cut snapshot was previously evicted.
        CHECK(cache.prepare_slot(key, p.data(), p.size(), snap_p, /*next_tok=*/19, 0));
        auto e = make_entry(key, p, snap_p, 19);
        CHECK(cache.insert(std::move(e), 0));

        const auto* hit = cache.find_longest_prefix(key, p.data(), p.size(), true, false);
        CHECK(hit != nullptr && hit->tokens.size() == p.size());
        const size_t restored = hit->tokens.size();
        size_t last_cut_len = 0;
        if (restored == derived_cut) {
            last_cut_len = derived_cut;
        } else if (restored > derived_cut) {
            const auto* cut_hit = cache.find_longest_prefix(key, p.data(), derived_cut, true, true);
            if (cut_hit && cut_hit->tokens.size() == derived_cut) last_cut_len = derived_cut;
        }
        CHECK(last_cut_len == 0); // Cut is absent -> must NOT shadow full prompt!
        const size_t last_prompt_snapshot_len = restored;
        const size_t prot = last_cut_len ? last_cut_len : last_prompt_snapshot_len;
        CHECK(prot == p.size());
        CHECK(!cache.prepare_slot(key, full.data(), full.size(), snap_d, /*next_tok=*/-1, prot));
        CHECK(cache.evictions() == 0);
        // Contrast: if stale derived_cut=64 shadowed full prompt, decode-end would evict p!
        CHECK(cache.prepare_slot(key, full.data(), full.size(), snap_d, /*next_tok=*/-1, derived_cut));
        CHECK(cache.evictions() == 1);
    }

    std::printf("[PASS] v2_gemma_dsv_lfm3_edge_contracts\n");
}

} // namespace

int main() {
    test_muse_single_slot_sidecar_vision_epoch();
    test_deepseek41_turn1_and_lcp_precedence();
    test_hc_glue_dense_checks_snapshots_contract();
    test_gemma4_exact_hit_fastpath_and_sampled_protection();
    test_qwen35_lfm3_cut_and_prompt_precedence();
    test_edge_cases();
    test_negative_mutation_protection_disabled();
    test_concurrent_readonly_lookups();
    test_sampled_prompt_retry_dedup_already_present();
    test_v2_gemma_dsv_lfm3_edge_contracts();
    std::printf("ALL WAVE #811 HOST-CACHE PROTECTION CPU CHECKS PASSED\n");
    return 0;
}
