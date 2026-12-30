#pragma once
// runtime/minicpmo_slice_cache.hpp — Wave CP (W75M5M-Host): opt-in, default-OFF, exact lossless
// per-session temporal slice embedding cache for MiniCpmOVisionEncoder (Wave 7 integration).
//
// Host-only pure C++20: zero SYCL, zero third-party deps, zero process-environment reads.
// Reuses b70::pckpt::Sha256 / b70::pckpt::Digest (runtime CPUID SHA-NI + portable scalar fallback).
//
// Safety & Isolation Invariants:
//   1. STRICT DEFAULT-OFF: SliceCacheConfig::enabled defaults to false. When disabled, lookup()
//      and put() return CacheStatus::Disabled immediately without mutating cache entries.
//   2. FAIL-CLOSED STATELESS HTTP ISOLATION: SliceCacheKey::session_id == 0 represents stateless
//      HTTP traffic and is unconditionally refused (CacheStatus::StatelessHttpRejected) on both
//      lookup() and put(). Cached slices never leak across session_id boundaries.
//   3. EXACT COMPOSITE KEYING: Every slice entry is keyed by exact post-resize pixel SHA-256,
//      slice geometry (width, height), SliceKind (Overview vs Refined), model_weights_sha256,
//      vision_weights_sha256, PrecisionMode, fast_fp16, proj_dim, and session_id.
//   4. STRICT BOUNDED MEMORY & O(1) LRU: Enforces both max_bytes and max_entries using an O(1)
//      std::list + std::unordered_map LRU. Byte accounting uses exact embedding payload bytes
//      (`embd.size() * sizeof(float)`), computed with overflow protection. A single entry whose
//      payload exceeds max_bytes (or when max_entries == 0) is rejected with OversizeRejected
//      WITHOUT evicting any existing valid entries.
//   5. BIT-EXACT PAYLOAD PRESERVATION: Float embedding payloads are copied via std::memcpy on
//      lookup hit to preserve exact IEEE-754 bit patterns (-0.0f, +0.0f, subnormals, etc.).
//   6. #790 SCOPE HONESTY: FrameCacheAccounting::is_fresh_full_detail() is true ONLY when
//      !cache_enabled, and scope_label() never conflates cached slices with fresh full detail.
//
// Lock Discipline:
//   - All mutable state (lru_, index_, current_bytes_, peak_bytes_, peak_entries_, and telemetry
//     counters) is guarded exclusively by `mu_`.
//   - `cfg_` is immutable after construction and may be read safely with or without `mu_`.
//   - Zero lock recursion: no public method calls another public method; internal helpers are
//     suffixed `_locked` and require `mu_` to be held by the caller.

#include "dense_prefix_ckpt.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <list>
#include <mutex>
#include <unordered_map>
#include <utility>
#include <vector>

namespace b70::minicpmo_slice_cache {

using Digest = b70::pckpt::Digest;

// Computes exact SHA-256 over a post-resize slice pixel buffer using b70::pckpt::Sha256
// (runtime CPUID SHA-NI acceleration when available, portable FIPS 180-4 scalar fallback
// otherwise or when `force_scalar` is true).
inline Digest compute_slice_pixel_sha256(const void* data, size_t byte_len, bool force_scalar = false) noexcept {
    b70::pckpt::Sha256 h(force_scalar);
    if (data != nullptr && byte_len > 0) {
        h.update(data, byte_len);
    }
    return h.finish();
}

inline bool sha_ni_supported() noexcept {
    return b70::pckpt::sha_ni_supported();
}

enum class SliceKind : uint8_t {
    Overview = 0,
    Refined = 1,
};

enum class PrecisionMode : uint8_t {
    Lossless = 0,
    Balanced = 1,
    Speed = 2,
};

enum class CacheStatus : uint8_t {
    Disabled = 0,
    StatelessHttpRejected = 1,
    InvalidKeyOrPayload = 2,
    OversizeRejected = 3,
    Miss = 4,
    Hit = 5,
    Stored = 6,
};

namespace detail {

inline uint64_t splitmix64(uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

inline uint64_t hash_combine_u64(uint64_t seed, uint64_t value) noexcept {
    return seed ^ (splitmix64(value) + 0x9e3779b97f4a7c15ull + (seed << 6) + (seed >> 2));
}

inline uint64_t load_u64_le(const uint8_t* p) noexcept {
    uint64_t v = 0;
    for (size_t i = 0; i < 8; ++i) {
        v |= static_cast<uint64_t>(p[i]) << (8u * i);
    }
    return v;
}

inline uint64_t hash_digest(uint64_t seed, const Digest& d) noexcept {
    for (size_t off = 0; off < d.size(); off += 8) {
        seed = hash_combine_u64(seed, load_u64_le(d.data() + off));
    }
    return seed;
}

} // namespace detail

struct SliceCacheKey {
    Digest pixel_sha256{};          // Exact SHA-256 of post-resize slice pixels
    uint32_t width = 0;             // Post-resize slice width in pixels
    uint32_t height = 0;            // Post-resize slice height in pixels
    SliceKind slice_kind = SliceKind::Refined;
    Digest model_weights_sha256{};  // Loaded LLM weights digest
    Digest vision_weights_sha256{}; // Loaded vision tower / projector weights digest
    PrecisionMode precision_mode = PrecisionMode::Lossless;
    bool fast_fp16 = false;
    uint32_t proj_dim = 0;
    uint64_t session_id = 0;        // 0 == stateless HTTP -> MUST BE REFUSED FAIL-CLOSED

    bool operator==(const SliceCacheKey&) const noexcept = default;
};

struct SliceCacheKeyHash {
    size_t operator()(const SliceCacheKey& k) const noexcept {
        uint64_t h = 0x517cc1b727220a95ull;
        h = detail::hash_digest(h, k.pixel_sha256);
        h = detail::hash_combine_u64(h, (static_cast<uint64_t>(k.width) << 32) | static_cast<uint64_t>(k.height));
        h = detail::hash_combine_u64(h, static_cast<uint64_t>(k.slice_kind));
        h = detail::hash_digest(h, k.model_weights_sha256);
        h = detail::hash_digest(h, k.vision_weights_sha256);
        h = detail::hash_combine_u64(h, static_cast<uint64_t>(k.precision_mode));
        h = detail::hash_combine_u64(h, k.fast_fp16 ? 1ull : 0ull);
        h = detail::hash_combine_u64(h, static_cast<uint64_t>(k.proj_dim));
        h = detail::hash_combine_u64(h, k.session_id);
        return static_cast<size_t>(h);
    }
};

// Exact bit-for-bit cached slice embedding payload.
// Byte accounting is defined as the exact embedding payload size: `embd.size() * sizeof(float)`.
struct SliceCachePayload {
    int32_t grid_x = 0;
    int32_t grid_y = 0;
    int32_t n_tokens = 0;
    std::vector<float> embd;

    // Overflow-safe exact embedding payload bytes (`embd.size() * sizeof(float)`).
    // Returns false and sets `out_bytes = 0` if the product would overflow `size_t`.
    bool checked_byte_size(size_t& out_bytes) const noexcept {
        if (embd.size() > std::numeric_limits<size_t>::max() / sizeof(float)) {
            out_bytes = 0;
            return false;
        }
        out_bytes = embd.size() * sizeof(float);
        return true;
    }

    // Exact embedding payload bytes (`embd.size() * sizeof(float)`), saturated to
    // `std::numeric_limits<size_t>::max()` on overflow.
    size_t byte_size() const noexcept {
        size_t bytes = 0;
        return checked_byte_size(bytes) ? bytes : std::numeric_limits<size_t>::max();
    }
};

struct SliceCacheConfig {
    bool enabled = false;                       // STRICT DEFAULT OFF
    size_t max_bytes = 64u * 1024u * 1024u;     // 64 MiB default cap
    size_t max_entries = 512u;                  // Default entry cap
};

struct SliceCacheStats {
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t evictions = 0;
    uint64_t oversize_rejections = 0;
    uint64_t stateless_http_rejections = 0;
    uint64_t invalid_rejections = 0;
    uint64_t disabled_bypasses = 0;
    size_t current_bytes = 0;
    size_t entry_count = 0;
    size_t peak_bytes = 0;
    size_t peak_entries = 0;
    size_t max_bytes = 0;
    size_t max_entries = 0;
    bool enabled = false;
};

// #790 scope honesty accounting for a single encoded frame.
// Never conflates cached slices (even cold cache-enabled frames) with fresh full detail.
struct FrameCacheAccounting {
    int total_slices = 0;
    int cached_slices = 0;
    int freshly_encoded_slices = 0;
    bool cache_enabled = false;

    const char* scope_label() const noexcept {
        if (!cache_enabled) {
            return "fresh_full_detail";
        }
        return cached_slices > 0 ? "exact_slice_cache_lossless" : "exact_slice_cache_lossless_cold";
    }

    bool is_fresh_full_detail() const noexcept {
        return !cache_enabled;
    }
};

class MiniCpmOSliceCache {
public:
    explicit MiniCpmOSliceCache(SliceCacheConfig cfg = {}) noexcept : cfg_(cfg) {}

    MiniCpmOSliceCache(const MiniCpmOSliceCache&) = delete;
    MiniCpmOSliceCache& operator=(const MiniCpmOSliceCache&) = delete;
    MiniCpmOSliceCache(MiniCpmOSliceCache&&) = delete;
    MiniCpmOSliceCache& operator=(MiniCpmOSliceCache&&) = delete;

    bool enabled() const noexcept { return cfg_.enabled; }
    const SliceCacheConfig& config() const noexcept { return cfg_; }

    CacheStatus lookup(const SliceCacheKey& key, SliceCachePayload& out) {
        std::lock_guard<std::mutex> lk(mu_);
        if (!cfg_.enabled) {
            ++disabled_bypasses_;
            return CacheStatus::Disabled;
        }
        if (key.session_id == 0) {
            ++stateless_http_rejections_;
            return CacheStatus::StatelessHttpRejected;
        }
        if (!key_geometry_valid(key)) {
            ++invalid_rejections_;
            return CacheStatus::InvalidKeyOrPayload;
        }

        const auto it = index_.find(key);
        if (it == index_.end()) {
            ++misses_;
            return CacheStatus::Miss;
        }

        const ListIter node_it = it->second;
        // Copy exact payload bit-for-bit before mutating LRU order or hit stats so any
        // std::bad_alloc leaves cache state and telemetry untouched.
        SliceCachePayload copy = clone_payload_bit_exact(node_it->payload);
        out = std::move(copy);

        // O(1) recency promotion to LRU head.
        lru_.splice(lru_.begin(), lru_, node_it);
        ++hits_;
        return CacheStatus::Hit;
    }

    CacheStatus put(const SliceCacheKey& key, SliceCachePayload payload) {
        std::lock_guard<std::mutex> lk(mu_);
        if (!cfg_.enabled) {
            ++disabled_bypasses_;
            return CacheStatus::Disabled;
        }
        if (key.session_id == 0) {
            ++stateless_http_rejections_;
            return CacheStatus::StatelessHttpRejected;
        }
        if (!key_and_payload_valid(key, payload)) {
            ++invalid_rejections_;
            return CacheStatus::InvalidKeyOrPayload;
        }

        size_t entry_bytes = 0;
        if (!payload.checked_byte_size(entry_bytes)) {
            ++oversize_rejections_;
            return CacheStatus::OversizeRejected;
        }
        if (cfg_.max_entries == 0 || entry_bytes > cfg_.max_bytes) {
            ++oversize_rejections_;
            return CacheStatus::OversizeRejected;
        }

        const auto existing = index_.find(key);
        if (existing != index_.end()) {
            const ListIter node_it = existing->second;
            const size_t old_bytes = node_it->entry_bytes;

            // Move updated node to LRU head before evicting tail entries (if the updated payload
            // grew) so the updated node itself is never evicted.
            lru_.splice(lru_.begin(), lru_, node_it);
            current_bytes_ -= old_bytes;

            while (lru_.size() > 1 && current_bytes_ > cfg_.max_bytes - entry_bytes) {
                evict_tail_locked();
            }

            node_it->payload = std::move(payload);
            node_it->entry_bytes = entry_bytes;
            current_bytes_ += entry_bytes;
            update_peaks_locked();
            return CacheStatus::Stored;
        }

        // Pre-allocate the list node before evicting existing entries.
        std::list<LruNode> staged;
        staged.emplace_back(LruNode{key, std::move(payload), entry_bytes});
        const ListIter staged_it = staged.begin();

        while (!lru_.empty() &&
               (lru_.size() >= cfg_.max_entries || current_bytes_ > cfg_.max_bytes - entry_bytes)) {
            evict_tail_locked();
        }

        // Insert into index_ before noexcept splice into lru_ so any allocation failure leaves
        // lru_, index_, and current_bytes_ strictly synchronized.
        index_.emplace(staged_it->key, staged_it);
        lru_.splice(lru_.begin(), staged, staged_it);
        current_bytes_ += entry_bytes;
        update_peaks_locked();
        return CacheStatus::Stored;
    }

    size_t invalidate_session(uint64_t session_id) {
        std::lock_guard<std::mutex> lk(mu_);
        if (session_id == 0 || lru_.empty()) {
            return 0;
        }
        size_t removed = 0;
        for (auto it = lru_.begin(); it != lru_.end(); ) {
            if (it->key.session_id == session_id) {
                index_.erase(it->key);
                current_bytes_ -= it->entry_bytes;
                it = lru_.erase(it);
                ++removed;
            } else {
                ++it;
            }
        }
        return removed;
    }

    size_t clear() {
        std::lock_guard<std::mutex> lk(mu_);
        const size_t cleared = lru_.size();
        index_.clear();
        lru_.clear();
        current_bytes_ = 0;
        return cleared;
    }

    SliceCacheStats stats() const {
        std::lock_guard<std::mutex> lk(mu_);
        SliceCacheStats s{};
        s.hits = hits_;
        s.misses = misses_;
        s.evictions = evictions_;
        s.oversize_rejections = oversize_rejections_;
        s.stateless_http_rejections = stateless_http_rejections_;
        s.invalid_rejections = invalid_rejections_;
        s.disabled_bypasses = disabled_bypasses_;
        s.current_bytes = current_bytes_;
        s.entry_count = lru_.size();
        s.peak_bytes = peak_bytes_;
        s.peak_entries = peak_entries_;
        s.max_bytes = cfg_.max_bytes;
        s.max_entries = cfg_.max_entries;
        s.enabled = cfg_.enabled;
        return s;
    }

private:
    struct LruNode {
        SliceCacheKey key;
        SliceCachePayload payload;
        size_t entry_bytes = 0;
    };

    using ListType = std::list<LruNode>;
    using ListIter = typename ListType::iterator;

    static bool key_geometry_valid(const SliceCacheKey& key) noexcept {
        return key.width > 0 && key.height > 0 && key.proj_dim > 0;
    }

    static bool key_and_payload_valid(const SliceCacheKey& key, const SliceCachePayload& payload) noexcept {
        if (!key_geometry_valid(key)) {
            return false;
        }
        if (payload.grid_x <= 0 || payload.grid_y <= 0 || payload.n_tokens <= 0) {
            return false;
        }
        const int64_t grid_tokens =
            static_cast<int64_t>(payload.grid_x) * static_cast<int64_t>(payload.grid_y);
        if (grid_tokens != static_cast<int64_t>(payload.n_tokens)) {
            return false;
        }
        const size_t n_tokens_sz = static_cast<size_t>(payload.n_tokens);
        const size_t proj_dim_sz = static_cast<size_t>(key.proj_dim);
        if (n_tokens_sz > std::numeric_limits<size_t>::max() / proj_dim_sz) {
            return false;
        }
        const size_t expected_floats = n_tokens_sz * proj_dim_sz;
        return payload.embd.size() == expected_floats;
    }

    static SliceCachePayload clone_payload_bit_exact(const SliceCachePayload& src) {
        SliceCachePayload dst{};
        dst.grid_x = src.grid_x;
        dst.grid_y = src.grid_y;
        dst.n_tokens = src.n_tokens;
        dst.embd.resize(src.embd.size());
        if (!src.embd.empty()) {
            std::memcpy(dst.embd.data(), src.embd.data(), src.embd.size() * sizeof(float));
        }
        return dst;
    }

    void evict_tail_locked() {
        const LruNode& tail = lru_.back();
        current_bytes_ -= tail.entry_bytes;
        index_.erase(tail.key);
        lru_.pop_back();
        ++evictions_;
    }

    void update_peaks_locked() noexcept {
        if (current_bytes_ > peak_bytes_) {
            peak_bytes_ = current_bytes_;
        }
        if (lru_.size() > peak_entries_) {
            peak_entries_ = lru_.size();
        }
    }

    const SliceCacheConfig cfg_;
    mutable std::mutex mu_;
    ListType lru_; // Front = MRU, Back = LRU
    std::unordered_map<SliceCacheKey, ListIter, SliceCacheKeyHash> index_;
    size_t current_bytes_ = 0;
    size_t peak_bytes_ = 0;
    size_t peak_entries_ = 0;
    uint64_t hits_ = 0;
    uint64_t misses_ = 0;
    uint64_t evictions_ = 0;
    uint64_t oversize_rejections_ = 0;
    uint64_t stateless_http_rejections_ = 0;
    uint64_t invalid_rejections_ = 0;
    uint64_t disabled_bypasses_ = 0;
};

} // namespace b70::minicpmo_slice_cache
