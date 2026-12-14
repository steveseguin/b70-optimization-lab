#pragma once
// shared/xe2_host_cache.hpp — Pageable host-RAM prompt prefix cache with strict LRU byte budget.
// Zero SYCL dependency: safe in both SYCL device compilation and plain host g++ (-DB70_SHARED_HOST_ONLY).
//
// Host memory discipline:
//   - All cached state payloads live strictly in ordinary 4 KiB-aligned pageable RAM
//     (b70::PageAlignedBuffer<uint8_t> from shared/platform.hpp). ZERO sycl::malloc_host, ZERO mlock.
//   - Strict LRU eviction runs BEFORE allocating a new snapshot so total cached bytes NEVER exceed
//     max_bytes (B70_HOST_CACHE_MB * 1024 * 1024). Oversize snapshots skip cleanly with zero error.
//   - GDN/conv/PLE causal safety: a snapshot is only a valid prefix match when entry.tokens is a FULL
//     prefix of the incoming prompt (entry.tokens.size() <= n, never a midpoint inside a saved entry).

#include "platform.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <list>
#include <string>
#include <utility>
#include <vector>

namespace b70 {

// A sync submission failure can leave earlier async copies using the pageable
// snapshot buffer. Complete those copies before the rank exits and its caller
// can release the buffer or reset the graph. Do not replace the original error.
template <class Queue, class Submit>
void with_host_cache_copy_batch(Queue& q, Submit&& submit) {
    try {
        std::forward<Submit>(submit)();
        q.wait_and_throw();
    } catch (...) {
        try { q.wait(); } catch (...) {}
        throw;
    }
}

// Runtime arithmetic/format fingerprint that must match exactly to avoid cross-contamination.
struct HostCacheKey {
    int quality_mode = 0;        // QualityMode (Lossless=0, Balanced=1, Speed=2)
    bool q8_kv = false;          // KV format
    int moe_top_k = 0;           // active moe_top_k()
    bool has_df2 = false;        // DFlash-2 drafter attached
    bool has_mtp = false;        // MTP Layer-40 active
    bool esimd_hc_up = false;    // ::b70::esimd_hc_up_enabled()
    bool xebit4_int8 = false;    // ::b70::xebit4_int8_prefill_enabled()
    bool bf16_wire = false;      // TP > 1 BF16 wire vs FP32 wire
    int32_t decode_wire_req = 0; // DecodeWire (Auto/F32/BF16)

    bool operator==(const HostCacheKey&) const = default;
};

struct HostCacheEntry {
    HostCacheKey key{};
    std::vector<int32_t> tokens;
    int32_t next_tok = -1; // greedy next token after tokens[0..pos-1], or -1 if uncomputed
    int df2_valid_from = 0;
    int df2_ring_lo = 0;
    int df2_ring_hi = 0;
    std::vector<PageAlignedBuffer<uint8_t>> rank_blobs;
    size_t payload_bytes = 0;
};

struct HostCacheEnvConfig {
    bool enabled = false;
    bool prompt_only = false;
    bool protect_prompt = true;
    size_t max_bytes = 0;
    size_t min_tokens = 16;
    bool invalid_flag = false;
    std::string raw_flag;
    bool invalid_mb_flag = false;
    std::string raw_mb_flag;
    bool invalid_min_flag = false;
    std::string raw_min_flag;
    bool invalid_protect_flag = false;
    std::string raw_protect_flag;
};

inline HostCacheEnvConfig parse_host_cache_env(int wide_slots, bool serve_mode = true) {
    HostCacheEnvConfig cfg{};
    const char* raw = std::getenv("B70_HOST_CACHE");
    std::string mode = (raw && *raw) ? std::string(raw) : std::string("auto");
    for (char& c : mode) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    cfg.raw_flag = mode;

    bool want_enable = false;
    if (mode == "auto") {
        want_enable = (serve_mode && wide_slots == 1);
    } else if (mode == "1" || mode == "true" || mode == "on") {
        want_enable = (wide_slots == 1);
    } else if (mode == "0" || mode == "false" || mode == "off") {
        want_enable = false;
    } else {
        cfg.invalid_flag = true;
        want_enable = (serve_mode && wide_slots == 1);
    }

    long long mb = 1024;
    if (const char* mb_raw = std::getenv("B70_HOST_CACHE_MB"); mb_raw && *mb_raw) {
        errno = 0;
        char* end = nullptr;
        const long long parsed = std::strtoll(mb_raw, &end, 10);
        if (errno == 0 && end != mb_raw && *end == '\0') {
            mb = parsed;
        } else {
            cfg.invalid_mb_flag = true;
            cfg.raw_mb_flag = mb_raw;
        }
    }

    if (mb <= 0 || !want_enable) {
        cfg.enabled = false;
        cfg.max_bytes = 0;
    } else {
        constexpr size_t kMiB = size_t(1024) * size_t(1024);
        const uint64_t u_mb = static_cast<uint64_t>(mb);
        if (u_mb > static_cast<uint64_t>(std::numeric_limits<size_t>::max() / kMiB)) {
            cfg.max_bytes = std::numeric_limits<size_t>::max();
        } else {
            cfg.max_bytes = static_cast<size_t>(u_mb) * kMiB;
        }
        cfg.enabled = true;
    }

    size_t min_tok = 16;
    if (const char* min_raw = std::getenv("B70_HOST_CACHE_MIN"); min_raw && *min_raw) {
        errno = 0;
        char* end = nullptr;
        const long long parsed = std::strtoll(min_raw, &end, 10);
        if (errno == 0 && end != min_raw && *end == '\0' && parsed >= 1) {
            min_tok = static_cast<size_t>(parsed);
        } else {
            cfg.invalid_min_flag = true;
            cfg.raw_min_flag = min_raw;
        }
    }
    cfg.min_tokens = min_tok;
    // Steve Seguin, PR #286 (bba602154c). Only the literal "1" opts in.
    if (const char* mode = std::getenv("B70_QWEN4_HOST_CACHE_PROMPT_ONLY"))
        cfg.prompt_only = mode[0] == '1' && mode[1] == '\0';
    if (const char* value = std::getenv("B70_QWEN4_HOST_CACHE_PROTECT_PROMPT"); value && *value) {
        std::string flag(value);
        for (char& c : flag) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        if (flag == "0" || flag == "false" || flag == "off") {
            cfg.protect_prompt = false;
        } else if (flag != "auto" && flag != "1" && flag != "true" && flag != "on") {
            cfg.invalid_protect_flag = true;
            cfg.raw_protect_flag = value;
        }
    }
    return cfg;
}

class HostPrefixCache {
public:
    HostPrefixCache() = default;
    HostPrefixCache(bool enabled, size_t max_bytes, size_t min_tokens = 16) {
        configure(enabled, max_bytes, min_tokens);
    }

    void configure(bool enabled, size_t max_bytes, size_t min_tokens = 16) {
        enabled_ = enabled && (max_bytes > 0);
        max_bytes_ = enabled_ ? max_bytes : 0;
        min_tokens_ = std::max<size_t>(1, min_tokens);
        if (!enabled_) {
            clear();
            return;
        }
        evict_to_fit(0);
    }

    bool enabled() const noexcept { return enabled_; }
    size_t max_bytes() const noexcept { return max_bytes_; }
    size_t used_bytes() const noexcept { return used_bytes_; }
    size_t min_tokens() const noexcept { return min_tokens_; }
    size_t entry_count() const noexcept { return lru_.size(); }

    size_t hits() const noexcept { return hits_; }
    size_t misses() const noexcept { return misses_; }
    size_t evictions() const noexcept { return evictions_; }
    size_t skips_oversize() const noexcept { return skips_oversize_; }
    size_t skips_protected() const noexcept { return skips_protected_; }

    void clear() noexcept {
        lru_.clear();
        used_bytes_ = 0;
    }

    // Returns the longest saved entry matching `key` whose ENTIRE token sequence is a prefix of
    // `tokens[0..n)`. An exact match needs a next token unless the caller will evaluate a suffix.
    const HostCacheEntry* find_longest_prefix(const HostCacheKey& key, const int32_t* tokens, size_t n,
                                              bool touch = true, bool allow_exact_without_next = false) {
        if (!enabled_ || !tokens || n == 0) {
            ++misses_;
            return nullptr;
        }
        auto best_it = lru_.end();
        size_t best_len = 0;
        for (auto it = lru_.begin(); it != lru_.end(); ++it) {
            const size_t len = it->tokens.size();
            if (len <= best_len || len > n) continue;
            if (len == n && it->next_tok < 0 && !allow_exact_without_next) continue;
            if (!(it->key == key)) continue;
            if (std::equal(it->tokens.begin(), it->tokens.end(), tokens)) {
                best_it = it;
                best_len = len;
            }
        }
        if (best_it == lru_.end()) {
            ++misses_;
            return nullptr;
        }
        ++hits_;
        if (touch && best_it != lru_.begin()) {
            lru_.splice(lru_.begin(), lru_, best_it);
        }
        return &(*best_it);
    }

    // Checks eligibility & deduplication and performs strict LRU eviction BEFORE the caller
    // allocates `needed_bytes` of PageAlignedBuffer<uint8_t> for a new snapshot.
    // Reject oversize or conflicting saves before allocating or copying any snapshot data.
    bool prepare_slot(const HostCacheKey& key, const int32_t* tokens, size_t n, size_t needed_bytes,
                      int32_t next_tok = -1, size_t protected_prefix_len = 0) {
        if (!enabled_ || !tokens || n < min_tokens_ || needed_bytes == 0) return false;
        if (needed_bytes > max_bytes_) {
            ++skips_oversize_;
            return false;
        }
        for (auto it = lru_.begin(); it != lru_.end(); ++it) {
            if (it->tokens.size() == n && it->key == key &&
                std::equal(it->tokens.begin(), it->tokens.end(), tokens)) {
                // Generated history and a fresh prefill can have different state for
                // identical IDs. Recapture every rank with its newly computed token.
                if (next_tok >= 0 && it->next_tok != next_tok) {
                    used_bytes_ -= it->payload_bytes;
                    lru_.erase(it);
                    break;
                }
                if (it != lru_.begin()) lru_.splice(lru_.begin(), lru_, it);
                return false;
            }
        }
        return make_room(key, tokens, n, needed_bytes, protected_prefix_len);
    }

    // Inserts a prepared snapshot into the MRU front, enforcing max_bytes_ via LRU eviction.
    bool insert(HostCacheEntry&& entry, size_t protected_prefix_len = 0) {
        size_t total = 0;
        for (const auto& b : entry.rank_blobs) {
            if (b.count > std::numeric_limits<size_t>::max() - total) {
                ++skips_oversize_;
                return false;
            }
            total += b.count;
        }
        entry.payload_bytes = total;
        if (!enabled_ || entry.tokens.size() < min_tokens_ || total == 0) return false;
        if (total > max_bytes_) {
            ++skips_oversize_;
            return false;
        }
        auto prot_it = find_protected_prefix(entry.key, entry.tokens.data(), entry.tokens.size(), protected_prefix_len);
        if (prot_it != lru_.end() && total > max_bytes_ - prot_it->payload_bytes) {
            ++skips_protected_;
            return false;
        }
        for (auto it = lru_.begin(); it != lru_.end(); ++it) {
            if (it->key == entry.key && it->tokens == entry.tokens) {
                used_bytes_ -= it->payload_bytes;
                lru_.erase(it);
                break;
            }
        }
        if (!make_room(entry.key, entry.tokens.data(), entry.tokens.size(), total, protected_prefix_len))
            return false;
        lru_.push_front(std::move(entry));
        used_bytes_ += total;
        return true;
    }

private:
    std::list<HostCacheEntry>::iterator find_protected_prefix(const HostCacheKey& key, const int32_t* tokens, size_t n,
                                                              size_t protected_prefix_len) noexcept {
        if (protected_prefix_len == 0 || protected_prefix_len >= n) return lru_.end();
        return std::find_if(lru_.begin(), lru_.end(), [&](const HostCacheEntry& e) {
            return e.tokens.size() == protected_prefix_len && e.key == key &&
                   std::equal(e.tokens.begin(), e.tokens.end(), tokens);
        });
    }

    bool make_room(const HostCacheKey& key, const int32_t* tokens, size_t n, size_t needed_bytes,
                   size_t protected_prefix_len) noexcept {
        auto prot_it = find_protected_prefix(key, tokens, n, protected_prefix_len);
        if (prot_it != lru_.end()) {
            if (needed_bytes > max_bytes_ - prot_it->payload_bytes) {
                ++skips_protected_;
                return false;
            }
            // Both fit, so eviction from the back must stop before reaching this prompt.
            if (prot_it != lru_.begin()) lru_.splice(lru_.begin(), lru_, prot_it);
        }
        evict_to_fit(needed_bytes);
        return true;
    }

    void evict_to_fit(size_t needed_bytes) noexcept {
        while (!lru_.empty() &&
               (used_bytes_ > max_bytes_ || needed_bytes > (max_bytes_ - used_bytes_))) {
            used_bytes_ -= lru_.back().payload_bytes;
            lru_.pop_back();
            ++evictions_;
        }
    }

    bool enabled_ = false;
    size_t max_bytes_ = 0;
    size_t min_tokens_ = 16;
    size_t used_bytes_ = 0;
    size_t hits_ = 0;
    size_t misses_ = 0;
    size_t evictions_ = 0;
    size_t skips_oversize_ = 0;
    size_t skips_protected_ = 0;
    std::list<HostCacheEntry> lru_;
};

} // namespace b70
