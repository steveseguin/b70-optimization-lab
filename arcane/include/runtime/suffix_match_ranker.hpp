#pragma once
// arcane/include/runtime/suffix_match_ranker.hpp
// Issue #132: Rank multiple request-local suffix matches before DFlash-2.
//
// Motivation:
//   Arcane's current RuntimePromptLookup (prompt_lookup.hpp) and Qwen4 PromptLookup
//   (qwen4_dflash2_host.hpp) store ONLY ONE latest follower position per fixed n-gram key.
//   On common code/JSON syntax ("return ", "std::", "\", \"", "{\"type\":"), newer boilerplate
//   overwrites earlier occurrences that have much longer exact left-context agreement.
//
// Design & Invariants:
//   1. Strictly default-OFF policy gate (`B70_SUFFIX_MATCH_RANKER=0` default); zero hidden getenv()
//      in core ranker class.
//   2. Bounded-memory, ZERO hot-path allocations: fixed power-of-two bucket table allocated once in
//      configure(); sync() and propose() perform strictly O(1) bounded work with 0 heap allocations.
//   3. Retains bounded K in [1, 8] most-recent candidate follower positions per n-gram key, scoring
//      each verified match by exact left-context match length (up to max_left_context <= 64) with
//      recency tie-breaking (so K=1 reproduces latest-only behavior identically).
//   4. Strict bounds & token-ID safety: rejects negative/sentinel IDs (e.g. negative image tokens)
//      and IDs >= vocab_limit, re-verifies full n-gram equality on every candidate, and never reads
//      out of bounds.
//   5. Exact Lossless target verification invariance: proposal-only (never alters target logits,
//      sampler state, or KV cache).

#include <algorithm>
#include <array>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace b70::suffix_ranker {

inline constexpr int kMinNgram = 2;
inline constexpr int kMaxNgram = 8;
inline constexpr int kMaxCandidatesCap = 8;
inline constexpr int kMaxDraftCap = 16;
inline constexpr int kMaxLeftContextCap = 64;
inline constexpr size_t kMaxProbeSteps = 8u;

// Strictly default-OFF env parser for B70_SUFFIX_MATCH_RANKER.
// Returns true ONLY on explicit "1", "on", "true", "yes" (case-insensitive).
inline bool parse_suffix_match_ranker_env(const char* raw) noexcept {
    if (!raw || !*raw) return false;
    std::string s(raw);
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s == "1" || s == "on" || s == "true" || s == "yes";
}

struct RankerConfig {
    bool enabled = false;           // Strictly default-OFF
    int ngram_n = 3;                // Fixed key n-gram length in [2, 8]
    int max_candidates = 4;         // Bounded K in [1, 8] stored per key (K=1 == latest-only)
    int max_left_context = 32;      // Bounded backward agreement scan in [ngram_n, 64]
    int max_draft = 8;              // Max tokens proposed per step in [1, 16]
    int min_draft = 1;              // Minimum continuation tokens required to emit a proposal
    int32_t vocab_limit = 0;        // >0: reject negative or >= vocab_limit token IDs fail-closed
    size_t table_buckets = 16384u;  // Power-of-two fixed bucket count (bounded O(1) memory)
};

struct ProposalDiag {
    int proposed_len = 0;
    int candidates_checked = 0;
    int candidates_verified = 0;
    int best_left_context = 0;
    int32_t best_follower_pos = -1;
};

class SuffixMatchRanker {
public:
    void configure(const RankerConfig& raw_cfg) {
        RankerConfig c = raw_cfg;
        c.ngram_n = std::clamp(c.ngram_n, kMinNgram, kMaxNgram);
        c.max_candidates = std::clamp(c.max_candidates, 1, kMaxCandidatesCap);
        c.max_left_context = std::clamp(c.max_left_context, c.ngram_n, kMaxLeftContextCap);
        c.max_draft = std::clamp(c.max_draft, 1, kMaxDraftCap);
        c.min_draft = std::clamp(c.min_draft, 1, c.max_draft);
        if (c.vocab_limit < 0) {
            throw std::invalid_argument("SuffixMatchRanker: negative vocab_limit");
        }
        size_t nb = 256u;
        const size_t req = std::max<size_t>(256u, c.table_buckets);
        while (nb < req && nb < (size_t{1} << 20)) nb <<= 1u;
        c.table_buckets = nb;

        cfg_ = c;
        mask_ = nb - 1u;
        buckets_.assign(nb, Bucket{});
        indexed_ = 0;
        epoch_ = 0u;
        anchor_count_ = 0;
        generation_ = 1u;
    }

    const RankerConfig& config() const noexcept { return cfg_; }
    size_t bucket_count() const noexcept { return buckets_.size(); }
    size_t memory_bytes() const noexcept { return buckets_.capacity() * sizeof(Bucket); }
    int indexed_len() const noexcept { return indexed_; }
    uint64_t epoch() const noexcept { return epoch_; }
    uint64_t invalidation_count() const noexcept { return invalidations_; }

    // O(1) generation-stamped reset (zero heap allocations; sweeps only on uint32 wrap).
    void clear() noexcept {
        indexed_ = 0;
        anchor_count_ = 0;
        ++generation_;
        if (generation_ == 0u) {
            for (auto& b : buckets_) b.gen = 0u;
            generation_ = 1u;
        }
    }

    // Explicit slot/request recycle reset with optional monotonic epoch stamp.
    void reset(uint64_t new_epoch = 0u) noexcept {
        clear();
        epoch_ = new_epoch;
    }

    // Advance/change slot or request epoch; triggers O(1) invalidation if epoch changed.
    void set_epoch(uint64_t new_epoch) noexcept {
        if (new_epoch != epoch_) {
            ++invalidations_;
            reset(new_epoch);
        }
    }

    static bool token_valid(int32_t tok, int32_t vocab_limit) noexcept {
        if (tok < 0) return false;
        if (vocab_limit > 0 && tok >= vocab_limit) return false;
        return true;
    }

    static uint64_t hash_ngram(const int32_t* t, int n) noexcept {
        uint64_t h = 0xCBF29CE484222325ull ^ static_cast<uint64_t>(n);
        for (int i = 0; i < n; ++i) {
            uint64_t z = (h ^ static_cast<uint64_t>(static_cast<uint32_t>(t[i]))) + 0x9E3779B97F4A7C15ull;
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
            h = z ^ (z >> 31);
        }
        return h ? h : 1ull;
    }

    // Incrementally index new followers in hist[0 .. len) with zero heap allocations.
    // Detects truncation (len < indexed_), epoch changes, AND same-length/longer prefix rewrites
    // via O(1) sampled content anchors (full exact coverage for len <= 32; head+tail+strided anchors
    // for larger prefixes; callers recycling a slot with an isolated interior edit should also call
    // reset() or bump epoch).
    void sync(const int32_t* hist, int len, uint64_t req_epoch) noexcept {
        if (req_epoch != epoch_) {
            ++invalidations_;
            reset(req_epoch);
        }
        sync(hist, len);
    }

    void sync(const int32_t* hist, int len) noexcept {
        if (buckets_.empty() || !hist || len < 0) return;
        if (len < indexed_ || !anchors_match(hist, len)) {
            if (indexed_ > 0) ++invalidations_;
            clear();
        }
        const int n = cfg_.ngram_n;
        if (len <= n) {
            indexed_ = len;
            record_anchors(hist, len);
            return;
        }
        const int start_j = std::max(n, indexed_);
        for (int j = start_j; j < len; ++j) {
            // Skip n-grams containing negative/invalid sentinel tokens (e.g. image placeholders).
            bool ok = true;
            for (int k = 0; k < n; ++k) {
                if (!token_valid(hist[j - n + k], cfg_.vocab_limit)) {
                    ok = false;
                    break;
                }
            }
            if (!ok) continue;
            insert_key(hash_ngram(hist + (j - n), n), j);
        }
        indexed_ = len;
        record_anchors(hist, len);
    }

    // Propose up to min(max_out, cfg_.max_draft) tokens following (hist[0..len-1], cur_tok).
    // Strictly O(K * max_left_context) work and ZERO heap allocations.
    int propose(const int32_t* hist,
                int len,
                int32_t cur_tok,
                int max_out,
                int32_t* out,
                ProposalDiag* out_diag,
                uint64_t req_epoch) noexcept {
        if (req_epoch != epoch_) {
            ++invalidations_;
            reset(req_epoch);
        }
        return propose(hist, len, cur_tok, max_out, out, out_diag);
    }

    int propose(const int32_t* hist,
                int len,
                int32_t cur_tok,
                int max_out,
                int32_t* out,
                ProposalDiag* out_diag = nullptr) noexcept {
        ProposalDiag diag{};
        if (out_diag) *out_diag = diag;
        if (buckets_.empty() || !hist || !out || max_out <= 0 || len < 0) return 0;
        const int n = cfg_.ngram_n;
        const int cap = std::min(max_out, cfg_.max_draft);
        if (cap < cfg_.min_draft || len < n - 1) return 0;
        if (!token_valid(cur_tok, cfg_.vocab_limit)) return 0;

        sync(hist, len);

        int32_t query[kMaxNgram]{};
        for (int i = 0; i < n - 1; ++i) {
            const int32_t tk = hist[len - (n - 1) + i];
            if (!token_valid(tk, cfg_.vocab_limit)) return 0;
            query[i] = tk;
        }
        query[n - 1] = cur_tok;

        const uint64_t key = hash_ngram(query, n);
        const Bucket* b = find_bucket(key);
        if (!b) return 0;

        int best_left = -1;
        int32_t best_j = -1;
        int best_avail = 0;

        const int cnt = static_cast<int>(b->count);
        for (int slot = 0; slot < cnt; ++slot) {
            // Walk from newest to oldest inside the bounded K-slot ring.
            const int idx = (static_cast<int>(b->head) + cfg_.max_candidates - 1 - slot) % cfg_.max_candidates;
            const int32_t j = b->pos[static_cast<size_t>(idx)];
            ++diag.candidates_checked;
            if (j < n || j >= len) continue;

            // Exact n-gram equality verification (immune to 64-bit hash collisions).
            bool match_n = true;
            for (int i = 0; i < n; ++i) {
                if (hist[j - n + i] != query[i]) {
                    match_n = false;
                    break;
                }
            }
            if (!match_n) continue;

            // Count valid contiguous continuation tokens available at hist[j ..).
            const int raw_avail = std::min(cap, len - j);
            int avail = 0;
            while (avail < raw_avail && token_valid(hist[j + avail], cfg_.vocab_limit)) {
                ++avail;
            }
            if (avail < cfg_.min_draft) continue;

            ++diag.candidates_verified;

            // Score by exact left-context agreement extending backwards before the n-gram,
            // bounded strictly by cfg_.max_left_context (O(1) worst-case).
            // Query end aligns with (len - 1) for query[n - 2], and hist[j - 2] for the candidate.
            int left = n;
            const int max_extra = std::min({cfg_.max_left_context - n, j - n, len - (n - 1)});
            for (int e = 0; e < max_extra; ++e) {
                const int32_t h_tok = hist[len - (n - 1) - 1 - e];
                const int32_t c_tok = hist[j - n - 1 - e];
                if (!token_valid(h_tok, cfg_.vocab_limit) || h_tok != c_tok) break;
                ++left;
            }

            // Rank: (1) strictly longer exact left-context match; (2) tie-break by most recent position j.
            if (left > best_left || (left == best_left && j > best_j)) {
                best_left = left;
                best_j = j;
                best_avail = avail;
            }
        }

        if (best_j < 0 || best_avail < cfg_.min_draft) {
            if (out_diag) *out_diag = diag;
            return 0;
        }

        std::copy_n(hist + best_j, best_avail, out);
        diag.proposed_len = best_avail;
        diag.best_left_context = best_left;
        diag.best_follower_pos = best_j;
        if (out_diag) *out_diag = diag;
        return best_avail;
    }

    // Test hook for collision-safety testing (plants an arbitrary follower under a chosen hash key).
    void insert_raw_for_test(uint64_t key, int32_t follower_pos) noexcept {
        if (!buckets_.empty()) insert_key(key ? key : 1ull, follower_pos);
    }

private:
    struct Bucket {
        uint64_t key = 0;
        uint32_t gen = 0;
        uint8_t count = 0;
        uint8_t head = 0;
        uint16_t pad = 0;
        std::array<int32_t, kMaxCandidatesCap> pos{};
    };

    void insert_key(uint64_t key, int32_t follower_pos) noexcept {
        const size_t base = static_cast<size_t>(key) & mask_;
        size_t victim = base;
        int32_t oldest_latest = std::numeric_limits<int32_t>::max();
        for (size_t step = 0; step < kMaxProbeSteps; ++step) {
            const size_t slot = (base + step) & mask_;
            Bucket& b = buckets_[slot];
            if (b.gen != generation_) {
                b.key = key;
                b.gen = generation_;
                b.count = 1u;
                b.head = static_cast<uint8_t>(1 % cfg_.max_candidates);
                b.pos[0] = follower_pos;
                return;
            }
            if (b.key == key) {
                // Append into bounded K-slot recency ring (avoid duplicating identical position).
                const int prev_idx = (static_cast<int>(b.head) + cfg_.max_candidates - 1) % cfg_.max_candidates;
                if (b.count > 0u && b.pos[static_cast<size_t>(prev_idx)] == follower_pos) return;
                b.pos[b.head] = follower_pos;
                b.head = static_cast<uint8_t>((static_cast<int>(b.head) + 1) % cfg_.max_candidates);
                if (static_cast<int>(b.count) < cfg_.max_candidates) ++b.count;
                return;
            }
            // Track least-recently-updated bucket in the bounded probe window for deterministic eviction.
            const int last_idx = (static_cast<int>(b.head) + cfg_.max_candidates - 1) % cfg_.max_candidates;
            const int32_t latest = b.pos[static_cast<size_t>(last_idx)];
            if (latest < oldest_latest) {
                oldest_latest = latest;
                victim = slot;
            }
        }
        // Probe window full: deterministically replace the stalest bucket (zero dynamic growth!).
        Bucket& b = buckets_[victim];
        b.key = key;
        b.gen = generation_;
        b.count = 1u;
        b.head = static_cast<uint8_t>(1 % cfg_.max_candidates);
        b.pos[0] = follower_pos;
    }

    const Bucket* find_bucket(uint64_t key) const noexcept {
        const size_t base = static_cast<size_t>(key) & mask_;
        for (size_t step = 0; step < kMaxProbeSteps; ++step) {
            const size_t slot = (base + step) & mask_;
            const Bucket& b = buckets_[slot];
            if (b.gen != generation_) return nullptr;
            if (b.key == key) return &b;
        }
        return nullptr;
    }

    static constexpr int kMaxAnchors = 32;
    struct Anchor {
        int32_t pos = 0;
        int32_t tok = 0;
    };

    bool anchors_match(const int32_t* hist, int len) const noexcept {
        for (int i = 0; i < anchor_count_; ++i) {
            const Anchor& a = anchors_[static_cast<size_t>(i)];
            if (a.pos < 0 || a.pos >= len || hist[a.pos] != a.tok) return false;
        }
        return true;
    }

    void record_anchors(const int32_t* hist, int len) noexcept {
        anchor_count_ = 0;
        if (!hist || len <= 0) return;
        if (len <= kMaxAnchors) {
            for (int p = 0; p < len; ++p) {
                anchors_[static_cast<size_t>(anchor_count_++)] = Anchor{p, hist[p]};
            }
            return;
        }
        // First 8 tokens, last 8 tokens, and 16 evenly strided interior tokens (O(1) bounded).
        for (int p = 0; p < 8; ++p) {
            anchors_[static_cast<size_t>(anchor_count_++)] = Anchor{p, hist[p]};
        }
        const int inner_start = 8;
        const int inner_span = len - 16;
        for (int i = 0; i < 16; ++i) {
            const int p = inner_start + static_cast<int>((static_cast<int64_t>(i) * inner_span) / 16);
            anchors_[static_cast<size_t>(anchor_count_++)] = Anchor{p, hist[p]};
        }
        for (int p = len - 8; p < len; ++p) {
            anchors_[static_cast<size_t>(anchor_count_++)] = Anchor{p, hist[p]};
        }
    }

    RankerConfig cfg_{};
    size_t mask_ = 0;
    std::vector<Bucket> buckets_;
    int indexed_ = 0;
    uint32_t generation_ = 1u;
    uint64_t epoch_ = 0u;
    uint64_t invalidations_ = 0u;
    int anchor_count_ = 0;
    std::array<Anchor, kMaxAnchors> anchors_{};
};

} // namespace b70::suffix_ranker
