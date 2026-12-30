#pragma once
// runtime/muse_step_graph_cache.hpp — Stage 1 isolated, strictly opt-in (default-OFF),
// CPU-only Muse DFlash-2 Step-Graph LRU Cache state machine (#659).
// Pure C++20 stdlib header: zero SYCL/Level-Zero/GPU dependencies, zero disk I/O,
// zero edits to muse_glimmer_graph.hpp.
//
// Invariants enforced by construction:
//   1. Strictly opt-in (default-OFF): B70_MUSE_STEP_GRAPH_CACHE is disabled unless
//      explicitly set to a valid truthy token (1/true/on/yes) with valid capacity and
//      eviction mode; invalid env values fail closed (enabled=false, invalid_env=true).
//   2. Full 5-field position-invariant replay key prevents silent replay aliasing:
//        (row_count, all_logits_mode, topology_signature, mode_epoch, kv_layout_epoch).
//      Zero row_count or zero topology_signature/mode_epoch/kv_layout_epoch is rejected
//      fail-closed as InvalidKey.
//   3. B-Line #159 single-entry LRU eviction vs legacy ClearAll:
//        - Tracks strictly monotonic per-cache use_seq on every hit and capture publish.
//        - On capacity pressure, evicts ONLY the single oldest unpinned Live entry
//          (preserving max_entries-1 warm entries), ALWAYS waiting on ALL configured
//          owner compute queues via QueueDrainFence BEFORE invoking DestroyFn.
//        - EvictionMode::ClearAll is provided solely as a baseline comparator to measure
//          single-entry LRU against clear-all-at-64/128.
//   4. Pinned in-flight replay protection via move-only RAII GraphReplayLease:
//        - Any entry with active_leases > 0 cannot be evicted.
//        - If every resident entry is pinned when capacity is full, acquire_or_capture
//          returns CacheFullPinned with zero mutations and zero captures.
//   5. Fail-closed destroy retention:
//        - If DestroyFn returns false or throws, the drained handle is NEVER dropped or
//          leaked; it is moved into a pre-allocated pending_destroys_ record (noexcept,
//          zero-alloc) and counts against handle capacity until retry_pending_destroys()
//          reclaims it cleanly.
//        - If QueueDrainFence returns false or throws, the victim rolls back cleanly to
//          Live without destroying any handle.
//   6. Zero-allocation publication & atomic rollback:
//        - Entry node, LRU splice node, and fallback pending-destroy node are allocated
//          BEFORE invoking CaptureFn or releasing the mutex; final publication and
//          failure/exception rollback are strictly noexcept and zero-allocation.
//   7. Foreign-cache & stale-generation handle rejection:
//        - Every GraphReplayLease and StepGraphLeaseToken binds cache_instance_id and
//          cache_generation; cross-cache or stale-generation calls fail closed with zero
//          state mutations.
//   8. Serialized lifecycle via dedicated lifecycle_mu_:
//        - configure(), shutdown(), invalidate_all(), invalidate_stale_epochs(), and
//          retry_pending_destroys() serialize on lifecycle_mu_ (strict lock hierarchy
//          lifecycle_mu_ -> core_->mu_, never holding core_->mu_ across user callbacks).

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <limits>
#include <list>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace b70 {

namespace muse_step_graph_detail {

inline uint64_t next_step_graph_cache_instance_id() noexcept {
    static std::atomic<uint64_t> counter{0};
    return counter.fetch_add(1, std::memory_order_relaxed) + 1;
}

inline size_t hash_combine(size_t h, uint64_t v) noexcept {
    v ^= v >> 33;
    v *= 0xff51afd7ed558ccdull;
    v ^= v >> 33;
    v *= 0xc4ceb9fe1a85ec53ull;
    v ^= v >> 33;
    return h ^ (static_cast<size_t>(v) + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2));
}

inline std::string trim_ascii_lower(const char* raw) {
    if (!raw) return {};
    std::string_view sv(raw);
    while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.front()))) sv.remove_prefix(1);
    while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.back()))) sv.remove_suffix(1);
    std::string out;
    out.reserve(sv.size());
    for (char c : sv) out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    return out;
}

inline bool parse_strict_u32(const std::string& s, uint32_t& out) noexcept {
    if (s.empty()) return false;
    uint64_t acc = 0;
    for (char c : s) {
        if (c < '0' || c > '9') return false;
        acc = acc * 10u + static_cast<uint64_t>(c - '0');
        if (acc > std::numeric_limits<uint32_t>::max()) return false;
    }
    out = static_cast<uint32_t>(acc);
    return true;
}

} // namespace muse_step_graph_detail

inline constexpr uint32_t kMuseStepGraphDefaultMaxEntries = 64u;
inline constexpr uint32_t kMuseStepGraphMaxEntriesCap = 256u;

enum class StepGraphEvictionMode : uint8_t {
    LruSingleEntry = 0, // B-Line #159: drain all owner queues, evict ONLY 1 LRU unpinned entry
    ClearAll = 1        // Legacy clear-all-at-cap comparator baseline
};

enum class StepGraphDrainMode : uint8_t {
    FailIfPinned = 0,   // Fail closed immediately with BusyActiveLeases if any replay lease is live
    WaitForPinned = 1   // Block until active replay leases and in-flight ops drain to zero
};

enum class StepGraphCacheStatus : uint8_t {
    Ok = 0,
    CacheHit = 1,
    Captured = 2,
    Disabled = 3,
    InvalidConfig = 4,
    InvalidKey = 5,
    InvalidHandle = 6,
    ForeignCacheHandle = 7,
    StaleGeneration = 8,
    CacheFullPinned = 9,
    DrainFenceFailed = 10,
    CaptureFailed = 11,
    DestroyFailedRetained = 12,
    BusyActiveLeases = 13,
    PendingDestroysRemaining = 14,
    ShuttingDown = 15,
    AllocFailed = 16
};

inline constexpr const char* step_graph_status_name(StepGraphCacheStatus s) noexcept {
    switch (s) {
        case StepGraphCacheStatus::Ok: return "Ok";
        case StepGraphCacheStatus::CacheHit: return "CacheHit";
        case StepGraphCacheStatus::Captured: return "Captured";
        case StepGraphCacheStatus::Disabled: return "Disabled";
        case StepGraphCacheStatus::InvalidConfig: return "InvalidConfig";
        case StepGraphCacheStatus::InvalidKey: return "InvalidKey";
        case StepGraphCacheStatus::InvalidHandle: return "InvalidHandle";
        case StepGraphCacheStatus::ForeignCacheHandle: return "ForeignCacheHandle";
        case StepGraphCacheStatus::StaleGeneration: return "StaleGeneration";
        case StepGraphCacheStatus::CacheFullPinned: return "CacheFullPinned";
        case StepGraphCacheStatus::DrainFenceFailed: return "DrainFenceFailed";
        case StepGraphCacheStatus::CaptureFailed: return "CaptureFailed";
        case StepGraphCacheStatus::DestroyFailedRetained: return "DestroyFailedRetained";
        case StepGraphCacheStatus::BusyActiveLeases: return "BusyActiveLeases";
        case StepGraphCacheStatus::PendingDestroysRemaining: return "PendingDestroysRemaining";
        case StepGraphCacheStatus::ShuttingDown: return "ShuttingDown";
        case StepGraphCacheStatus::AllocFailed: return "AllocFailed";
    }
    return "Unknown";
}

// Position-invariant step-graph key. Changing ANY of the 5 fields yields a distinct key.
struct StepGraphKey {
    uint32_t row_count = 0;
    bool all_logits_mode = false;
    uint64_t topology_signature = 0;
    uint64_t mode_epoch = 0;
    uint64_t kv_layout_epoch = 0;

    bool operator==(const StepGraphKey&) const = default;

    bool valid() const noexcept {
        return row_count >= 1u &&
               topology_signature != 0u &&
               mode_epoch != 0u &&
               kv_layout_epoch != 0u;
    }
};

struct StepGraphKeyHash {
    size_t operator()(const StepGraphKey& k) const noexcept {
        size_t h = 0x517cc1b727220a95ull;
        h = muse_step_graph_detail::hash_combine(h, k.row_count);
        h = muse_step_graph_detail::hash_combine(h, k.all_logits_mode ? 1ull : 0ull);
        h = muse_step_graph_detail::hash_combine(h, k.topology_signature);
        h = muse_step_graph_detail::hash_combine(h, k.mode_epoch);
        h = muse_step_graph_detail::hash_combine(h, k.kv_layout_epoch);
        return h;
    }
};

struct StepGraphEnvConfig {
    bool enabled = false;
    bool invalid_env = false;
    uint32_t max_entries = kMuseStepGraphDefaultMaxEntries;
    StepGraphEvictionMode eviction_mode = StepGraphEvictionMode::LruSingleEntry;
};

// Pure opt-in env parser: default-OFF unless B70_MUSE_STEP_GRAPH_CACHE explicitly opts in
// AND optional max-entries/eviction settings are valid. Fails closed on invalid input.
inline StepGraphEnvConfig parse_muse_step_graph_cache_env(const char* raw_on,
                                                          const char* raw_max_entries,
                                                          const char* raw_evict) {
    StepGraphEnvConfig cfg{};
    const std::string on_s = muse_step_graph_detail::trim_ascii_lower(raw_on);
    if (on_s.empty() || on_s == "0" || on_s == "false" || on_s == "off" || on_s == "no") {
        cfg.enabled = false;
    } else if (on_s == "1" || on_s == "true" || on_s == "on" || on_s == "yes") {
        cfg.enabled = true;
    } else {
        cfg.enabled = false;
        cfg.invalid_env = true;
        return cfg;
    }

    const std::string cap_s = muse_step_graph_detail::trim_ascii_lower(raw_max_entries);
    if (!cap_s.empty()) {
        uint32_t parsed = 0;
        if (!muse_step_graph_detail::parse_strict_u32(cap_s, parsed) ||
            parsed < 1u || parsed > kMuseStepGraphMaxEntriesCap) {
            cfg.enabled = false;
            cfg.invalid_env = true;
            return cfg;
        }
        cfg.max_entries = parsed;
    }

    const std::string ev_s = muse_step_graph_detail::trim_ascii_lower(raw_evict);
    if (!ev_s.empty()) {
        if (ev_s == "lru" || ev_s == "lru_single" || ev_s == "single") {
            cfg.eviction_mode = StepGraphEvictionMode::LruSingleEntry;
        } else if (ev_s == "clear_all" || ev_s == "clearall") {
            cfg.eviction_mode = StepGraphEvictionMode::ClearAll;
        } else {
            cfg.enabled = false;
            cfg.invalid_env = true;
            return cfg;
        }
    }

    return cfg;
}

inline StepGraphEnvConfig parse_muse_step_graph_cache_env() {
    return parse_muse_step_graph_cache_env(
        std::getenv("B70_MUSE_STEP_GRAPH_CACHE"),
        std::getenv("B70_MUSE_STEP_GRAPH_CACHE_MAX_ENTRIES"),
        std::getenv("B70_MUSE_STEP_GRAPH_EVICT"));
}

struct StepGraphCacheConfig {
    bool enabled = false;
    uint32_t max_entries = kMuseStepGraphDefaultMaxEntries;
    StepGraphEvictionMode eviction_mode = StepGraphEvictionMode::LruSingleEntry;
    std::vector<uint64_t> owner_queue_ids;

    bool valid() const noexcept {
        if (!enabled) return true;
        if (max_entries < 1u || max_entries > kMuseStepGraphMaxEntriesCap) return false;
        if (owner_queue_ids.empty()) return false;
        for (uint64_t q : owner_queue_ids) {
            if (q == 0u) return false;
        }
        return true;
    }
};

struct StepGraphBackend {
    // Capture a step graph executable for `key` and write a non-zero opaque handle to `out_handle`.
    std::function<bool(const StepGraphKey& key, uint64_t& out_handle)> capture;
    // Wait until ALL owner compute queues have drained before any executable handle is destroyed.
    std::function<bool(const std::vector<uint64_t>& owner_queue_ids)> queue_drain_fence;
    // Destroy a drained executable handle. Returning false or throwing retains it fail-closed.
    std::function<bool(uint64_t handle)> destroy;
    // Optional fault-injection hook for CPU alloc-failure tests (runs before publish/evict pre-alloc).
    std::function<bool()> inject_prealloc_failure;

    bool valid() const noexcept {
        return static_cast<bool>(capture) &&
               static_cast<bool>(queue_drain_fence) &&
               static_cast<bool>(destroy);
    }
};

struct StepGraphCacheMetrics {
    uint64_t lookups = 0;
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t captures_succeeded = 0;
    uint64_t capture_failures = 0;
    uint64_t capture_exceptions = 0;
    uint64_t evictions = 0;
    uint64_t clear_all_batches = 0;
    uint64_t drain_fences_called = 0;
    uint64_t drain_fence_failures = 0;
    uint64_t drain_fence_exceptions = 0;
    uint64_t destroys_succeeded = 0;
    uint64_t destroy_failures = 0;
    uint64_t destroy_exceptions = 0;
    uint64_t pending_destroy_retries = 0;
    uint64_t full_pinned_rejections = 0;
    uint64_t foreign_handle_rejections = 0;
    uint64_t stale_generation_rejections = 0;
    uint64_t alloc_failures = 0;
    uint64_t resident_entries = 0;
    uint64_t active_leases = 0;
    uint64_t pending_destroys = 0;
    uint64_t generation = 0;
    bool enabled = false;
};

// Copyable identity token captured from a GraphReplayLease for cross-cache / stale-generation / ABA checks.
struct StepGraphLeaseToken {
    uint64_t cache_instance_id = 0;
    uint64_t cache_generation = 0;
    uint64_t entry_incarnation = 0;
    uint64_t handle = 0;
    StepGraphKey key{};

    bool valid() const noexcept {
        return cache_instance_id != 0u && cache_generation != 0u &&
               entry_incarnation != 0u && handle != 0u && key.valid();
    }
};

class MuseStepGraphCache;

namespace muse_step_graph_detail {

enum class EntryState : uint8_t {
    Capturing = 0,
    Live = 1,
    Evicting = 2
};

struct PendingDestroyRecord {
    uint64_t handle = 0;
    StepGraphKey key{};
    uint64_t failed_attempts = 0;
};

struct CacheEntry {
    StepGraphKey key{};
    uint64_t handle = 0;
    uint64_t entry_incarnation = 0;
    uint64_t use_seq = 0;
    uint64_t active_leases = 0;
    EntryState state = EntryState::Capturing;
    bool in_lru = false;
    std::list<std::shared_ptr<CacheEntry>>::iterator lru_it{};
};

struct CacheCore {
    const uint64_t instance_id = next_step_graph_cache_instance_id();

    mutable std::mutex mu;
    std::condition_variable state_cv;

    bool enabled = false;
    bool closing = false;
    uint64_t generation = 1;
    uint32_t max_entries = kMuseStepGraphDefaultMaxEntries;
    StepGraphEvictionMode eviction_mode = StepGraphEvictionMode::LruSingleEntry;
    std::vector<uint64_t> owner_queue_ids;
    StepGraphBackend backend{};

    uint64_t next_use_seq = 0;
    uint64_t next_entry_incarnation = 0;
    uint64_t active_leases_total = 0;
    uint64_t active_captures = 0;
    uint64_t evictions_in_flight = 0;

    std::unordered_map<StepGraphKey, std::shared_ptr<CacheEntry>, StepGraphKeyHash> entries;
    std::list<std::shared_ptr<CacheEntry>> lru_order; // front = LRU, back = MRU
    std::list<PendingDestroyRecord> pending_destroys;

    StepGraphCacheMetrics metrics{};

    void release_entry_lease_noexcept(const std::shared_ptr<CacheEntry>& entry) noexcept {
        if (!entry) return;
        std::lock_guard<std::mutex> lk(mu);
        if (entry->active_leases > 0) --entry->active_leases;
        if (active_leases_total > 0) --active_leases_total;
        metrics.active_leases = active_leases_total;
        state_cv.notify_all();
    }
};

} // namespace muse_step_graph_detail

// Move-only RAII lease pinning a resident step-graph executable while replay is in flight.
// While any GraphReplayLease for an entry is alive, eviction MUST skip that entry.
class GraphReplayLease {
public:
    GraphReplayLease() noexcept = default;
    GraphReplayLease(const GraphReplayLease&) = delete;
    GraphReplayLease& operator=(const GraphReplayLease&) = delete;

    GraphReplayLease(GraphReplayLease&& other) noexcept
        : core_(std::move(other.core_)),
          entry_(std::move(other.entry_)),
          cache_instance_id_(other.cache_instance_id_),
          cache_generation_(other.cache_generation_),
          entry_incarnation_(other.entry_incarnation_),
          handle_(other.handle_),
          key_(other.key_) {
        other.cache_instance_id_ = 0;
        other.cache_generation_ = 0;
        other.entry_incarnation_ = 0;
        other.handle_ = 0;
        other.key_ = {};
    }

    GraphReplayLease& operator=(GraphReplayLease&& other) noexcept {
        if (this != &other) {
            release();
            core_ = std::move(other.core_);
            entry_ = std::move(other.entry_);
            cache_instance_id_ = other.cache_instance_id_;
            cache_generation_ = other.cache_generation_;
            entry_incarnation_ = other.entry_incarnation_;
            handle_ = other.handle_;
            key_ = other.key_;
            other.cache_instance_id_ = 0;
            other.cache_generation_ = 0;
            other.entry_incarnation_ = 0;
            other.handle_ = 0;
            other.key_ = {};
        }
        return *this;
    }

    ~GraphReplayLease() noexcept {
        release();
    }

    bool valid() const noexcept {
        return core_ != nullptr && entry_ != nullptr && handle_ != 0u && entry_incarnation_ != 0u;
    }

    explicit operator bool() const noexcept { return valid(); }

    uint64_t handle() const noexcept { return handle_; }
    const StepGraphKey& key() const noexcept { return key_; }
    uint64_t cache_instance_id() const noexcept { return cache_instance_id_; }
    uint64_t cache_generation() const noexcept { return cache_generation_; }
    uint64_t entry_incarnation() const noexcept { return entry_incarnation_; }

    StepGraphLeaseToken token() const noexcept {
        if (!valid()) return {};
        return StepGraphLeaseToken{cache_instance_id_, cache_generation_, entry_incarnation_, handle_, key_};
    }

    void release() noexcept {
        if (core_ && entry_) {
            core_->release_entry_lease_noexcept(entry_);
        }
        entry_.reset();
        core_.reset();
        cache_instance_id_ = 0;
        cache_generation_ = 0;
        entry_incarnation_ = 0;
        handle_ = 0;
        key_ = {};
    }

private:
    friend class MuseStepGraphCache;

    GraphReplayLease(std::shared_ptr<muse_step_graph_detail::CacheCore> core,
                     std::shared_ptr<muse_step_graph_detail::CacheEntry> entry,
                     uint64_t instance_id,
                     uint64_t generation,
                     uint64_t entry_incarnation,
                     uint64_t handle,
                     const StepGraphKey& key) noexcept
        : core_(std::move(core)),
          entry_(std::move(entry)),
          cache_instance_id_(instance_id),
          cache_generation_(generation),
          entry_incarnation_(entry_incarnation),
          handle_(handle),
          key_(key) {}

    std::shared_ptr<muse_step_graph_detail::CacheCore> core_;
    std::shared_ptr<muse_step_graph_detail::CacheEntry> entry_;
    uint64_t cache_instance_id_ = 0;
    uint64_t cache_generation_ = 0;
    uint64_t entry_incarnation_ = 0;
    uint64_t handle_ = 0;
    StepGraphKey key_{};
};

class MuseStepGraphCache {
public:
    MuseStepGraphCache()
        : core_(std::make_shared<muse_step_graph_detail::CacheCore>()) {}

    MuseStepGraphCache(const MuseStepGraphCache&) = delete;
    MuseStepGraphCache& operator=(const MuseStepGraphCache&) = delete;
    MuseStepGraphCache(MuseStepGraphCache&&) = delete;
    MuseStepGraphCache& operator=(MuseStepGraphCache&&) = delete;

    ~MuseStepGraphCache() noexcept {
        try {
            (void)shutdown(StepGraphDrainMode::FailIfPinned);
        } catch (...) {
            // Destructor must remain noexcept.
        }
    }

    uint64_t instance_id() const noexcept { return core_->instance_id; }

    uint64_t generation() const noexcept {
        std::lock_guard<std::mutex> lk(core_->mu);
        return core_->generation;
    }

    bool enabled() const noexcept {
        std::lock_guard<std::mutex> lk(core_->mu);
        return core_->enabled && !core_->closing;
    }

    StepGraphCacheMetrics metrics() const noexcept {
        std::lock_guard<std::mutex> lk(core_->mu);
        StepGraphCacheMetrics m = core_->metrics;
        m.resident_entries = live_count_locked();
        m.active_leases = core_->active_leases_total;
        m.pending_destroys = core_->pending_destroys.size();
        m.generation = core_->generation;
        m.enabled = core_->enabled && !core_->closing;
        return m;
    }

    std::vector<uint64_t> pending_destroy_handles() const {
        std::lock_guard<std::mutex> lk(core_->mu);
        std::vector<uint64_t> out;
        out.reserve(core_->pending_destroys.size());
        for (const auto& r : core_->pending_destroys) out.push_back(r.handle);
        return out;
    }

    std::vector<StepGraphKey> live_keys_lru_order() const {
        std::lock_guard<std::mutex> lk(core_->mu);
        std::vector<StepGraphKey> out;
        out.reserve(core_->lru_order.size());
        for (const auto& e : core_->lru_order) {
            if (e && e->state == muse_step_graph_detail::EntryState::Live) {
                out.push_back(e->key);
            }
        }
        return out;
    }

    // Serialized by lifecycle_mu_. Drains and destroys existing entries before applying
    // the new configuration. Refuses fail-closed if active replay leases exist (in FailIfPinned),
    // if QueueDrainFence fails, or if pending_destroys cannot be reclaimed before switching backends.
    StepGraphCacheStatus configure(const StepGraphCacheConfig& cfg,
                                   StepGraphBackend backend,
                                   StepGraphDrainMode drain_mode = StepGraphDrainMode::FailIfPinned) {
        if (!cfg.valid()) return StepGraphCacheStatus::InvalidConfig;
        if (cfg.enabled && !backend.valid()) return StepGraphCacheStatus::InvalidConfig;

        std::vector<uint64_t> canonical_queues;
        if (cfg.enabled) {
            try {
                canonical_queues = canonicalize_queues(cfg.owner_queue_ids);
            } catch (...) {
                return StepGraphCacheStatus::AllocFailed;
            }
            if (canonical_queues.empty()) return StepGraphCacheStatus::InvalidConfig;
        }

        std::lock_guard<std::mutex> life_lk(lifecycle_mu_);

        // Quiesce and drain any existing resident/pending handles using the CURRENT backend.
        StepGraphCacheStatus drain_st = drain_and_clear_under_lifecycle_locked(drain_mode, /*mark_disabled=*/false);
        if (drain_st != StepGraphCacheStatus::Ok) {
            return drain_st;
        }

        {
            std::lock_guard<std::mutex> lk(core_->mu);
            if (!core_->pending_destroys.empty()) {
                return StepGraphCacheStatus::PendingDestroysRemaining;
            }
            // Pre-reserve hash buckets for bounded capacity before publishing config.
            if (cfg.enabled) {
                try {
                    const size_t reserve_n = static_cast<size_t>(cfg.max_entries) * 2u + 8u;
                    core_->entries.reserve(reserve_n);
                } catch (...) {
                    ++core_->metrics.alloc_failures;
                    return StepGraphCacheStatus::AllocFailed;
                }
            }
            core_->enabled = cfg.enabled;
            core_->closing = false;
            core_->max_entries = cfg.enabled ? cfg.max_entries : kMuseStepGraphDefaultMaxEntries;
            core_->eviction_mode = cfg.eviction_mode;
            core_->owner_queue_ids = std::move(canonical_queues);
            core_->backend = std::move(backend);
            ++core_->generation;
            core_->metrics.generation = core_->generation;
            core_->metrics.enabled = core_->enabled;
            core_->state_cv.notify_all();
        }
        return StepGraphCacheStatus::Ok;
    }

    // Serialized by lifecycle_mu_. Drains all owner compute queues and destroys all resident
    // entries. Any entry whose DestroyFn fails is retained in pending_destroys_ fail-closed.
    StepGraphCacheStatus shutdown(StepGraphDrainMode drain_mode = StepGraphDrainMode::FailIfPinned) {
        std::lock_guard<std::mutex> life_lk(lifecycle_mu_);
        return drain_and_clear_under_lifecycle_locked(drain_mode, /*mark_disabled=*/true);
    }

    // Retry destroying any handles retained fail-closed in pending_destroys_.
    // Serialized by lifecycle_mu_. Safe to call after shutdown() or while active.
    StepGraphCacheStatus retry_pending_destroys() {
        std::lock_guard<std::mutex> life_lk(lifecycle_mu_);
        return retry_pending_destroys_under_lifecycle_locked();
    }

    // Invalidate all currently unpinned (or drained) live entries without disabling the cache.
    StepGraphCacheStatus invalidate_all(StepGraphDrainMode drain_mode = StepGraphDrainMode::FailIfPinned) {
        std::lock_guard<std::mutex> life_lk(lifecycle_mu_);
        StepGraphCacheStatus st = drain_and_clear_under_lifecycle_locked(drain_mode, /*mark_disabled=*/false);
        if (st == StepGraphCacheStatus::Ok) {
            std::lock_guard<std::mutex> lk(core_->mu);
            ++core_->generation;
            core_->metrics.generation = core_->generation;
            core_->state_cv.notify_all();
        }
        return st;
    }

    // Evict only unpinned live entries whose mode_epoch < min_mode_epoch OR
    // kv_layout_epoch < min_kv_layout_epoch, waiting on ALL owner queues first.
    StepGraphCacheStatus invalidate_stale_epochs(uint64_t min_mode_epoch, uint64_t min_kv_layout_epoch) {
        std::lock_guard<std::mutex> life_lk(lifecycle_mu_);

        std::vector<std::shared_ptr<muse_step_graph_detail::CacheEntry>> victims;
        std::vector<uint64_t> queues_copy;
        StepGraphBackend backend_copy;
        std::list<muse_step_graph_detail::PendingDestroyRecord> spare_nodes;

        {
            std::unique_lock<std::mutex> lk(core_->mu);
            if (!core_->enabled || core_->closing) {
                return StepGraphCacheStatus::Disabled;
            }
            size_t candidate_count = 0;
            for (const auto& kv : core_->entries) {
                const auto& e = kv.second;
                if (e->state == muse_step_graph_detail::EntryState::Live &&
                    e->active_leases == 0 &&
                    (e->key.mode_epoch < min_mode_epoch || e->key.kv_layout_epoch < min_kv_layout_epoch)) {
                    ++candidate_count;
                }
            }
            if (candidate_count == 0) return StepGraphCacheStatus::Ok;

            // Pre-allocate fallback pending-destroy nodes and victim vector BEFORE mutating state.
            try {
                if (core_->backend.inject_prealloc_failure && core_->backend.inject_prealloc_failure()) {
                    ++core_->metrics.alloc_failures;
                    return StepGraphCacheStatus::AllocFailed;
                }
                victims.reserve(candidate_count);
                for (size_t i = 0; i < candidate_count; ++i) {
                    spare_nodes.emplace_back();
                }
                queues_copy = core_->owner_queue_ids;
                backend_copy = core_->backend;
            } catch (...) {
                ++core_->metrics.alloc_failures;
                return StepGraphCacheStatus::AllocFailed;
            }

            for (const auto& kv : core_->entries) {
                const auto& e = kv.second;
                if (e->state == muse_step_graph_detail::EntryState::Live &&
                    e->active_leases == 0 &&
                    (e->key.mode_epoch < min_mode_epoch || e->key.kv_layout_epoch < min_kv_layout_epoch)) {
                    e->state = muse_step_graph_detail::EntryState::Evicting;
                    victims.push_back(e);
                }
            }
            ++core_->evictions_in_flight;
        }

        return complete_victim_drain_and_destroy(
            std::move(victims), std::move(spare_nodes), queues_copy, backend_copy, /*is_clear_all_batch=*/false);
    }

    // Lookup or capture a step graph executable for `key`, returning a pinned RAII GraphReplayLease.
    // On hit: refreshes LRU order, pins entry, returns CacheHit (zero callbacks, zero allocations).
    // On miss: if at capacity, retries pending destroys, then executes B-Line #159 LRU single-entry
    // eviction (or ClearAll baseline) waiting on ALL owner queues before destroying the victim,
    // then captures and publishes with zero-alloc noexcept commit/rollback.
    StepGraphCacheStatus acquire_or_capture(const StepGraphKey& key, GraphReplayLease& out_lease) {
        out_lease.release();
        if (!key.valid()) return StepGraphCacheStatus::InvalidKey;

        for (;;) {
            // Pre-allocate all nodes needed for potential miss/capture/eviction OUTSIDE core_->mu!
            std::shared_ptr<muse_step_graph_detail::CacheEntry> new_entry;
            std::list<std::shared_ptr<muse_step_graph_detail::CacheEntry>> prealloc_lru_node;
            std::list<muse_step_graph_detail::PendingDestroyRecord> prealloc_pending_node;

            StepGraphBackend backend_copy;
            std::vector<uint64_t> queues_copy;
            uint64_t captured_gen = 0;

            bool need_evict = false;
            StepGraphEvictionMode evict_mode = StepGraphEvictionMode::LruSingleEntry;
            std::vector<std::shared_ptr<muse_step_graph_detail::CacheEntry>> evict_victims;
            std::list<muse_step_graph_detail::PendingDestroyRecord> evict_spare_nodes;

            // Step 1: Fast-path hit check & conflict wait under core_->mu.
            {
                std::unique_lock<std::mutex> lk(core_->mu);
                if (!core_->enabled) return StepGraphCacheStatus::Disabled;
                if (core_->closing) return StepGraphCacheStatus::ShuttingDown;

                auto it = core_->entries.find(key);
                if (it != core_->entries.end()) {
                    const auto& e = it->second;
                    if (e->state == muse_step_graph_detail::EntryState::Live) {
                        ++core_->metrics.lookups;
                        ++core_->metrics.hits;
                        e->use_seq = ++core_->next_use_seq;
                        if (e->in_lru) {
                            core_->lru_order.splice(core_->lru_order.end(), core_->lru_order, e->lru_it);
                        }
                        ++e->active_leases;
                        ++core_->active_leases_total;
                        core_->metrics.active_leases = core_->active_leases_total;
                        out_lease = GraphReplayLease(
                            core_, e, core_->instance_id, core_->generation, e->entry_incarnation, e->handle, e->key);
                        return StepGraphCacheStatus::CacheHit;
                    }
                    // Same key is currently Capturing or Evicting on another thread: wait and retry.
                    core_->state_cv.wait(lk, [&] {
                        if (core_->closing || !core_->enabled) return true;
                        auto cur = core_->entries.find(key);
                        if (cur == core_->entries.end()) return true;
                        return cur->second->state == muse_step_graph_detail::EntryState::Live;
                    });
                    continue;
                }
            }

            // Step 2: Miss path — pre-allocate capture & fallback structures OUTSIDE core_->mu.
            try {
                bool inject_fail = false;
                {
                    std::lock_guard<std::mutex> lk(core_->mu);
                    if (core_->backend.inject_prealloc_failure) {
                        inject_fail = core_->backend.inject_prealloc_failure();
                    }
                }
                if (inject_fail) {
                    std::lock_guard<std::mutex> lk(core_->mu);
                    ++core_->metrics.alloc_failures;
                    return StepGraphCacheStatus::AllocFailed;
                }
                new_entry = std::make_shared<muse_step_graph_detail::CacheEntry>();
                new_entry->key = key;
                new_entry->state = muse_step_graph_detail::EntryState::Capturing;
                prealloc_lru_node.push_back(new_entry);
                prealloc_pending_node.emplace_back();
            } catch (...) {
                std::lock_guard<std::mutex> lk(core_->mu);
                ++core_->metrics.alloc_failures;
                return StepGraphCacheStatus::AllocFailed;
            }

            // Step 3: Re-check under core_->mu, check capacity, and either select eviction victim(s)
            // OR insert Capturing placeholder.
            bool retry_loop = false;
            {
                std::unique_lock<std::mutex> lk(core_->mu);
                if (!core_->enabled) return StepGraphCacheStatus::Disabled;
                if (core_->closing) return StepGraphCacheStatus::ShuttingDown;

                auto it = core_->entries.find(key);
                if (it != core_->entries.end()) {
                    retry_loop = true;
                } else {
                    const size_t occupied = core_->entries.size() + core_->pending_destroys.size();
                    if (occupied >= core_->max_entries) {
                        // Capacity reached: select eviction victim(s) from Live unpinned entries.
                        evict_mode = core_->eviction_mode;

                        if (evict_mode == StepGraphEvictionMode::LruSingleEntry) {
                            std::shared_ptr<muse_step_graph_detail::CacheEntry> victim;
                            for (const auto& cand : core_->lru_order) {
                                if (cand && cand->state == muse_step_graph_detail::EntryState::Live &&
                                    cand->active_leases == 0) {
                                    if (!victim || cand->use_seq < victim->use_seq) {
                                        victim = cand;
                                    }
                                }
                            }
                            if (!victim) {
                                // If another eviction or capture is in flight, wait for it to finish before failing full.
                                if (core_->evictions_in_flight > 0 || core_->active_captures > 0) {
                                    const uint64_t ev_before = core_->evictions_in_flight;
                                    const uint64_t cap_before = core_->active_captures;
                                    core_->state_cv.wait(lk, [&] {
                                        return core_->closing || !core_->enabled ||
                                               core_->evictions_in_flight < ev_before ||
                                               core_->active_captures < cap_before;
                                    });
                                    retry_loop = true;
                                } else {
                                    ++core_->metrics.lookups;
                                    ++core_->metrics.misses;
                                    ++core_->metrics.full_pinned_rejections;
                                    return core_->pending_destroys.empty()
                                        ? StepGraphCacheStatus::CacheFullPinned
                                        : StepGraphCacheStatus::PendingDestroysRemaining;
                                }
                            } else {
                                // Reserve evict_victims and copy queues/backend BEFORE mutating victim state!
                                try {
                                    evict_victims.reserve(1);
                                    queues_copy = core_->owner_queue_ids;
                                    backend_copy = core_->backend;
                                } catch (...) {
                                    ++core_->metrics.alloc_failures;
                                    return StepGraphCacheStatus::AllocFailed;
                                }
                                victim->state = muse_step_graph_detail::EntryState::Evicting;
                                evict_victims.push_back(std::move(victim));
                                evict_spare_nodes.splice(evict_spare_nodes.end(), prealloc_pending_node);
                                ++core_->evictions_in_flight;
                                need_evict = true;
                            }
                        } else {
                            // ClearAll baseline: select ALL Live unpinned entries.
                            size_t unpinned_count = 0;
                            for (const auto& cand : core_->lru_order) {
                                if (cand && cand->state == muse_step_graph_detail::EntryState::Live &&
                                    cand->active_leases == 0) {
                                    ++unpinned_count;
                                }
                            }
                            if (unpinned_count == 0) {
                                if (core_->evictions_in_flight > 0 || core_->active_captures > 0) {
                                    const uint64_t ev_before = core_->evictions_in_flight;
                                    const uint64_t cap_before = core_->active_captures;
                                    core_->state_cv.wait(lk, [&] {
                                        return core_->closing || !core_->enabled ||
                                               core_->evictions_in_flight < ev_before ||
                                               core_->active_captures < cap_before;
                                    });
                                    retry_loop = true;
                                } else {
                                    ++core_->metrics.lookups;
                                    ++core_->metrics.misses;
                                    ++core_->metrics.full_pinned_rejections;
                                    return core_->pending_destroys.empty()
                                        ? StepGraphCacheStatus::CacheFullPinned
                                        : StepGraphCacheStatus::PendingDestroysRemaining;
                                }
                            } else {
                                // Pre-allocate spare pending-destroy nodes and copy queues/backend BEFORE mutating state!
                                try {
                                    evict_victims.reserve(unpinned_count);
                                    while (evict_spare_nodes.size() < unpinned_count) {
                                        evict_spare_nodes.emplace_back();
                                    }
                                    queues_copy = core_->owner_queue_ids;
                                    backend_copy = core_->backend;
                                } catch (...) {
                                    ++core_->metrics.alloc_failures;
                                    return StepGraphCacheStatus::AllocFailed;
                                }
                                for (const auto& cand : core_->lru_order) {
                                    if (cand && cand->state == muse_step_graph_detail::EntryState::Live &&
                                        cand->active_leases == 0) {
                                        cand->state = muse_step_graph_detail::EntryState::Evicting;
                                        evict_victims.push_back(cand);
                                    }
                                }
                                ++core_->evictions_in_flight;
                                need_evict = true;
                            }
                        }
                    } else {
                        // Room available: copy backend & queues BEFORE inserting Capturing placeholder
                        // so a throwing std::function/vector copy mutates zero cache state!
                        try {
                            backend_copy = core_->backend;
                            queues_copy = core_->owner_queue_ids;
                            auto [ins_it, inserted] = core_->entries.emplace(key, new_entry);
                            if (!inserted) {
                                retry_loop = true;
                            } else {
                                ++core_->metrics.lookups;
                                ++core_->metrics.misses;
                                ++core_->active_captures;
                                captured_gen = core_->generation;
                            }
                        } catch (...) {
                            ++core_->metrics.alloc_failures;
                            return StepGraphCacheStatus::AllocFailed;
                        }
                    }
                }
            }

            if (retry_loop) continue;

            if (need_evict) {
                StepGraphCacheStatus ev_st = complete_victim_drain_and_destroy(
                    std::move(evict_victims),
                    std::move(evict_spare_nodes),
                    queues_copy,
                    backend_copy,
                    evict_mode == StepGraphEvictionMode::ClearAll);
                if (ev_st != StepGraphCacheStatus::Ok) {
                    return ev_st;
                }
                // Eviction freed slot(s); loop to claim slot and capture `key`.
                continue;
            }

            // Step 4: Invoke CaptureFn OUTSIDE core_->mu.
            uint64_t new_handle = 0;
            bool capture_ok = false;
            bool capture_threw = false;
            try {
                capture_ok = backend_copy.capture(key, new_handle) && (new_handle != 0u);
            } catch (...) {
                capture_ok = false;
                capture_threw = true;
                // Do NOT zero new_handle: if backend wrote a nonzero partial handle before
                // returning false or throwing, we must destroy or retain it fail-closed!
            }

            if (!capture_ok) {
                bool partial_destroyed = false;
                bool partial_destroy_threw = false;
                const bool had_partial_handle = (new_handle != 0u);
                if (had_partial_handle) {
                    try {
                        partial_destroyed = backend_copy.destroy(new_handle);
                    } catch (...) {
                        partial_destroyed = false;
                        partial_destroy_threw = true;
                    }
                }
                // Zero-allocation noexcept rollback of Capturing placeholder (+ retain partial handle if destroy failed).
                std::lock_guard<std::mutex> lk(core_->mu);
                auto it = core_->entries.find(key);
                if (it != core_->entries.end() && it->second == new_entry) {
                    core_->entries.erase(it);
                }
                if (had_partial_handle) {
                    if (partial_destroyed) {
                        ++core_->metrics.destroys_succeeded;
                    } else {
                        ++core_->metrics.destroy_failures;
                        if (partial_destroy_threw) ++core_->metrics.destroy_exceptions;
                        prealloc_pending_node.front().handle = new_handle;
                        prealloc_pending_node.front().key = key;
                        prealloc_pending_node.front().failed_attempts = 1;
                        core_->pending_destroys.splice(core_->pending_destroys.end(), prealloc_pending_node);
                        core_->metrics.pending_destroys = core_->pending_destroys.size();
                    }
                }
                if (core_->active_captures > 0) --core_->active_captures;
                ++core_->metrics.capture_failures;
                if (capture_threw) ++core_->metrics.capture_exceptions;
                core_->state_cv.notify_all();
                return StepGraphCacheStatus::CaptureFailed;
            }

            // Step 5: Zero-allocation noexcept publication under core_->mu!
            bool aborted_by_shutdown = false;
            {
                std::lock_guard<std::mutex> lk(core_->mu);
                if (core_->closing || !core_->enabled || core_->generation != captured_gen) {
                    auto it = core_->entries.find(key);
                    if (it != core_->entries.end() && it->second == new_entry) {
                        core_->entries.erase(it);
                    }
                    aborted_by_shutdown = true;
                    // Keep active_captures incremented until we destroy `new_handle` below!
                } else {
                    new_entry->handle = new_handle;
                    new_entry->entry_incarnation = ++core_->next_entry_incarnation;
                    new_entry->state = muse_step_graph_detail::EntryState::Live;
                    new_entry->use_seq = ++core_->next_use_seq;
                    new_entry->active_leases = 1;
                    core_->lru_order.splice(core_->lru_order.end(), prealloc_lru_node);
                    auto lru_it = core_->lru_order.end();
                    --lru_it;
                    new_entry->lru_it = lru_it;
                    new_entry->in_lru = true;

                    ++core_->active_leases_total;
                    if (core_->active_captures > 0) --core_->active_captures;
                    ++core_->metrics.captures_succeeded;
                    core_->metrics.active_leases = core_->active_leases_total;
                    core_->metrics.resident_entries = live_count_locked();

                    out_lease = GraphReplayLease(
                        core_, new_entry, core_->instance_id, core_->generation,
                        new_entry->entry_incarnation, new_handle, key);
                    core_->state_cv.notify_all();
                    return StepGraphCacheStatus::Captured;
                }
            }

            // Capture succeeded right as shutdown/reconfigure started: never leak `new_handle`!
            if (aborted_by_shutdown) {
                bool destroyed = false;
                bool destroy_threw = false;
                try {
                    destroyed = backend_copy.destroy(new_handle);
                } catch (...) {
                    destroyed = false;
                    destroy_threw = true;
                }
                std::lock_guard<std::mutex> lk(core_->mu);
                if (destroyed) {
                    ++core_->metrics.destroys_succeeded;
                } else {
                    ++core_->metrics.destroy_failures;
                    if (destroy_threw) ++core_->metrics.destroy_exceptions;
                    prealloc_pending_node.front().handle = new_handle;
                    prealloc_pending_node.front().key = key;
                    prealloc_pending_node.front().failed_attempts = 1;
                    core_->pending_destroys.splice(core_->pending_destroys.end(), prealloc_pending_node);
                }
                if (core_->active_captures > 0) --core_->active_captures;
                core_->state_cv.notify_all();
                return StepGraphCacheStatus::ShuttingDown;
            }
        }
    }

    // Validate a GraphReplayLease against this cache instance and active generation.
    // Fails closed on foreign-cache or stale-generation handles with zero mutations.
    StepGraphCacheStatus validate_lease(const GraphReplayLease& lease) const noexcept {
        if (!lease.valid()) return StepGraphCacheStatus::InvalidHandle;
        std::lock_guard<std::mutex> lk(core_->mu);
        if (lease.cache_instance_id() != core_->instance_id) {
            ++core_->metrics.foreign_handle_rejections;
            return StepGraphCacheStatus::ForeignCacheHandle;
        }
        if (lease.cache_generation() != core_->generation) {
            ++core_->metrics.stale_generation_rejections;
            return StepGraphCacheStatus::StaleGeneration;
        }
        auto it = core_->entries.find(lease.key());
        if (it == core_->entries.end() ||
            it->second->state != muse_step_graph_detail::EntryState::Live ||
            it->second->handle != lease.handle() ||
            it->second->entry_incarnation != lease.entry_incarnation() ||
            it->second->active_leases == 0u) {
            return StepGraphCacheStatus::InvalidHandle;
        }
        return StepGraphCacheStatus::Ok;
    }

    // Validate a copyable StepGraphLeaseToken against this cache instance, generation,
    // monotonic entry incarnation (ABA guard), and active lease count.
    StepGraphCacheStatus validate_token(const StepGraphLeaseToken& tok) const noexcept {
        if (!tok.valid()) return StepGraphCacheStatus::InvalidHandle;
        std::lock_guard<std::mutex> lk(core_->mu);
        if (tok.cache_instance_id != core_->instance_id) {
            ++core_->metrics.foreign_handle_rejections;
            return StepGraphCacheStatus::ForeignCacheHandle;
        }
        if (tok.cache_generation != core_->generation) {
            ++core_->metrics.stale_generation_rejections;
            return StepGraphCacheStatus::StaleGeneration;
        }
        auto it = core_->entries.find(tok.key);
        if (it == core_->entries.end() ||
            it->second->state != muse_step_graph_detail::EntryState::Live ||
            it->second->handle != tok.handle ||
            it->second->entry_incarnation != tok.entry_incarnation ||
            it->second->active_leases == 0u) {
            return StepGraphCacheStatus::InvalidHandle;
        }
        return StepGraphCacheStatus::Ok;
    }

    // Release a lease only if it belongs to this cache and current generation.
    // Foreign-cache leases are rejected untouched (zero mutation to the foreign lease!).
    StepGraphCacheStatus release_lease(GraphReplayLease& lease) noexcept {
        if (!lease.valid()) return StepGraphCacheStatus::InvalidHandle;
        {
            std::lock_guard<std::mutex> lk(core_->mu);
            if (lease.cache_instance_id() != core_->instance_id) {
                ++core_->metrics.foreign_handle_rejections;
                return StepGraphCacheStatus::ForeignCacheHandle;
            }
            if (lease.cache_generation() != core_->generation) {
                ++core_->metrics.stale_generation_rejections;
                return StepGraphCacheStatus::StaleGeneration;
            }
        }
        lease.release();
        return StepGraphCacheStatus::Ok;
    }

private:
    static std::vector<uint64_t> canonicalize_queues(const std::vector<uint64_t>& raw) {
        std::vector<uint64_t> out = raw;
        std::sort(out.begin(), out.end());
        out.erase(std::unique(out.begin(), out.end()), out.end());
        return out;
    }

    uint64_t live_count_locked() const noexcept {
        uint64_t n = 0;
        for (const auto& kv : core_->entries) {
            if (kv.second && kv.second->state == muse_step_graph_detail::EntryState::Live) ++n;
        }
        return n;
    }

    StepGraphCacheStatus complete_victim_drain_and_destroy(
        std::vector<std::shared_ptr<muse_step_graph_detail::CacheEntry>> victims,
        std::list<muse_step_graph_detail::PendingDestroyRecord> spare_nodes,
        const std::vector<uint64_t>& queues_copy,
        const StepGraphBackend& backend_copy,
        bool is_clear_all_batch) noexcept {
        // 1. Wait on ALL owner compute queues BEFORE destroying ANY victim handle.
        bool fence_ok = false;
        bool fence_threw = false;
        try {
            fence_ok = backend_copy.queue_drain_fence(queues_copy);
        } catch (...) {
            fence_ok = false;
            fence_threw = true;
        }

        if (!fence_ok) {
            // Roll back all victims cleanly from Evicting -> Live (no handle destroyed!).
            std::lock_guard<std::mutex> lk(core_->mu);
            ++core_->metrics.drain_fences_called;
            ++core_->metrics.drain_fence_failures;
            if (fence_threw) ++core_->metrics.drain_fence_exceptions;
            for (const auto& v : victims) {
                if (v && v->state == muse_step_graph_detail::EntryState::Evicting) {
                    v->state = muse_step_graph_detail::EntryState::Live;
                }
            }
            if (core_->evictions_in_flight > 0) --core_->evictions_in_flight;
            core_->state_cv.notify_all();
            return StepGraphCacheStatus::DrainFenceFailed;
        }

        // 2. Drain fence succeeded: destroy each drained victim handle OUTSIDE core_->mu
        // with zero allocations and per-victim noexcept finalize.
        bool any_destroy_failed = false;
        {
            std::lock_guard<std::mutex> lk(core_->mu);
            ++core_->metrics.drain_fences_called;
            if (is_clear_all_batch) ++core_->metrics.clear_all_batches;
        }

        for (const auto& v : victims) {
            bool destroyed = false;
            bool threw = false;
            try {
                destroyed = backend_copy.destroy(v->handle);
            } catch (...) {
                destroyed = false;
                threw = true;
            }

            std::lock_guard<std::mutex> lk(core_->mu);
            if (v->in_lru) {
                core_->lru_order.erase(v->lru_it);
                v->in_lru = false;
            }
            auto it = core_->entries.find(v->key);
            if (it != core_->entries.end() && it->second == v) {
                core_->entries.erase(it);
            }
            ++core_->metrics.evictions;

            if (destroyed) {
                ++core_->metrics.destroys_succeeded;
            } else {
                any_destroy_failed = true;
                ++core_->metrics.destroy_failures;
                if (threw) ++core_->metrics.destroy_exceptions;
                // Move into pre-allocated spare node (strictly noexcept, zero-alloc!).
                auto node_it = spare_nodes.begin();
                node_it->handle = v->handle;
                node_it->key = v->key;
                node_it->failed_attempts = 1;
                core_->pending_destroys.splice(core_->pending_destroys.end(), spare_nodes, node_it);
            }
        }

        {
            std::lock_guard<std::mutex> lk(core_->mu);
            if (core_->evictions_in_flight > 0) --core_->evictions_in_flight;
            core_->metrics.resident_entries = live_count_locked();
            core_->metrics.pending_destroys = core_->pending_destroys.size();
            core_->state_cv.notify_all();
        }
        return any_destroy_failed ? StepGraphCacheStatus::DestroyFailedRetained
                                  : StepGraphCacheStatus::Ok;
    }

    StepGraphCacheStatus retry_pending_destroys_under_lifecycle_locked() {
        std::vector<uint64_t> handles_to_try;
        StepGraphBackend backend_copy;
        {
            std::lock_guard<std::mutex> lk(core_->mu);
            if (core_->pending_destroys.empty()) return StepGraphCacheStatus::Ok;
            if (!core_->backend.destroy) return StepGraphCacheStatus::PendingDestroysRemaining;
            try {
                backend_copy = core_->backend;
                handles_to_try.reserve(core_->pending_destroys.size());
                for (const auto& r : core_->pending_destroys) handles_to_try.push_back(r.handle);
            } catch (...) {
                ++core_->metrics.alloc_failures;
                return StepGraphCacheStatus::AllocFailed;
            }
        }

        bool any_failed = false;
        for (uint64_t h : handles_to_try) {
            bool ok = false;
            bool threw = false;
            try {
                ok = backend_copy.destroy(h);
            } catch (...) {
                ok = false;
                threw = true;
            }
            std::lock_guard<std::mutex> lk(core_->mu);
            ++core_->metrics.pending_destroy_retries;
            auto it = std::find_if(core_->pending_destroys.begin(), core_->pending_destroys.end(),
                                   [h](const auto& r) { return r.handle == h; });
            if (it != core_->pending_destroys.end()) {
                if (ok) {
                    core_->pending_destroys.erase(it);
                    ++core_->metrics.destroys_succeeded;
                } else {
                    any_failed = true;
                    ++it->failed_attempts;
                    ++core_->metrics.destroy_failures;
                    if (threw) ++core_->metrics.destroy_exceptions;
                }
            }
            core_->metrics.pending_destroys = core_->pending_destroys.size();
            core_->state_cv.notify_all();
        }
        return any_failed ? StepGraphCacheStatus::DestroyFailedRetained : StepGraphCacheStatus::Ok;
    }

    StepGraphCacheStatus drain_and_clear_under_lifecycle_locked(StepGraphDrainMode drain_mode,
                                                                bool mark_disabled) {
        std::vector<std::shared_ptr<muse_step_graph_detail::CacheEntry>> victims;
        std::list<muse_step_graph_detail::PendingDestroyRecord> spare_nodes;
        std::vector<uint64_t> queues_copy;
        StepGraphBackend backend_copy;

        {
            std::unique_lock<std::mutex> lk(core_->mu);
            if (drain_mode == StepGraphDrainMode::FailIfPinned) {
                if (core_->active_leases_total > 0) {
                    return StepGraphCacheStatus::BusyActiveLeases;
                }
                // Wait for any in-flight captures/evictions while temporarily blocking new acquires.
                core_->closing = true;
                core_->state_cv.notify_all();
                core_->state_cv.wait(lk, [&] {
                    return core_->active_captures == 0 && core_->evictions_in_flight == 0;
                });
                if (core_->active_leases_total > 0) {
                    core_->closing = false;
                    core_->state_cv.notify_all();
                    return StepGraphCacheStatus::BusyActiveLeases;
                }
            } else {
                core_->closing = true;
                core_->state_cv.notify_all();
                core_->state_cv.wait(lk, [&] {
                    return core_->active_leases_total == 0 &&
                           core_->active_captures == 0 &&
                           core_->evictions_in_flight == 0;
                });
            }

            const size_t n_live = core_->entries.size();
            if (n_live > 0) {
                try {
                    victims.reserve(n_live);
                    for (size_t i = 0; i < n_live; ++i) spare_nodes.emplace_back();
                    queues_copy = core_->owner_queue_ids;
                    backend_copy = core_->backend;
                } catch (...) {
                    core_->closing = false;
                    ++core_->metrics.alloc_failures;
                    core_->state_cv.notify_all();
                    return StepGraphCacheStatus::AllocFailed;
                }
                for (const auto& kv : core_->entries) {
                    kv.second->state = muse_step_graph_detail::EntryState::Evicting;
                    victims.push_back(kv.second);
                }
                ++core_->evictions_in_flight;
            }
        }

        StepGraphCacheStatus victim_st = StepGraphCacheStatus::Ok;
        if (!victims.empty()) {
            victim_st = complete_victim_drain_and_destroy(
                std::move(victims), std::move(spare_nodes), queues_copy, backend_copy, /*is_clear_all_batch=*/false);
            if (victim_st == StepGraphCacheStatus::DrainFenceFailed) {
                std::lock_guard<std::mutex> lk(core_->mu);
                core_->closing = false;
                core_->state_cv.notify_all();
                return StepGraphCacheStatus::DrainFenceFailed;
            }
        }

        StepGraphCacheStatus pending_st = retry_pending_destroys_under_lifecycle_locked();

        {
            std::lock_guard<std::mutex> lk(core_->mu);
            if (mark_disabled) {
                core_->enabled = false;
                core_->closing = false;
                ++core_->generation;
                core_->metrics.generation = core_->generation;
                core_->metrics.enabled = false;
            } else {
                core_->closing = false;
            }
            core_->metrics.resident_entries = live_count_locked();
            core_->metrics.pending_destroys = core_->pending_destroys.size();
            core_->state_cv.notify_all();
        }

        if (victim_st != StepGraphCacheStatus::Ok) return victim_st;
        return pending_st;
    }

    mutable std::mutex lifecycle_mu_;
    std::shared_ptr<muse_step_graph_detail::CacheCore> core_;
};

} // namespace b70
