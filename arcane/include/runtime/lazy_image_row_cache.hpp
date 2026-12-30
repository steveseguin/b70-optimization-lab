#pragma once
// runtime/lazy_image_row_cache.hpp — Strictly opt-in (default-OFF), bounded CPU-only state machine
// for lazy Muse/vision image-row materialization (#702). Pure C++20, zero SYCL/GPU dependencies,
// zero disk I/O, zero global cross-request screenshot cache.
//
// Invariants enforced by construction:
//   1. Strictly opt-in: disabled by default; allocates 0 resident rows/sources until explicitly enabled.
//   2. Full ImageIdentity (256-bit content SHA-256 + 256-bit projector identity + geometry + precision +
//      vision_epoch) is strictly decoupled from resident projected FP32 row buffers. Stable token-ID ranges
//      within a conversation survive row eviction so HostPrefixCache prefix tokens never churn.
//   3. Checked prefix-span ownership at the actual replay boundary:
//        - Images strictly before replay_boundary require 0 encodes and 0 projected-row allocations.
//        - Images straddling replay_boundary (start < replay_boundary < end) are detected explicitly and
//          marked required so partial-image suffix chunks always receive valid projected rows.
//        - Rollback replay (moving replay_boundary backward) lazily re-encodes only newly exposed spans.
//   4. Strictly REQUEST-LOCAL bounded source retention:
//        - Caps (per-request max_request_source_bytes AND global max_total_source_bytes) are checked
//          BEFORE allocating or copying any source bytes (0 allocations on rejected/oversized spans!).
//        - Sources are owned by deduplicated AccountedSource nodes guarded by RAII SourceRefLeases:
//          in-flight encoders take a zero-copy SourceRefLease on the same physical buffer (0 unbudgeted
//          copies, no double-counting) and physical bytes remain strictly accounted against BOTH per-request
//          and global caps until BOTH the span/session drops AND the last in-flight encoder releases!
//        - Releasing/resetting source buffers frees container memory (not cryptographic byte zeroization),
//          never touches a global cross-request screenshot cache, and never writes to disk.
//   5. Foreign-session rejection: every RequestSession is bound to its owning cache instance_id,
//      generation, and conversation_id; passing cache A's session to cache B (or a stale generation)
//      fails closed across ALL APIs with zero state mutations.
//   6. RowSlice lease ownership: every LazyImageRowSlice carries an RAII RowLease tied to the cache's
//      internal Core state. Eviction CANNOT evict or subtract resident_row_bytes while ANY RowSlice
//      or request pin remains alive (even across release_consumed_before, RequestSession close, async
//      cross-thread consumption, or shutdown()).
//   7. Exception-safe bounded budgets: all potentially allocating objects are preconstructed BEFORE
//      mutating counters or pins; RAII guards roll back reservations, active_encodes, pins, and
//      request-local sources cleanly on every exit (error, wrong size, cancel, or thrown exception).

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <list>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace b70 {

namespace lazy_image_detail {

inline constexpr int32_t kPictureTokenId0 = 1 << 29;
inline constexpr int32_t kPictureTokenIdEnd = 1 << 30;
inline constexpr uint32_t kMaxVisionEpoch = 0x3fffffffu;

inline uint64_t next_cache_instance_id() noexcept {
    static std::atomic<uint64_t> counter{0};
    return counter.fetch_add(1, std::memory_order_relaxed) + 1;
}

inline bool checked_add_u64(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    if (a > std::numeric_limits<uint64_t>::max() - b) return false;
    out = a + b;
    return true;
}

inline bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) return false;
    out = a * b;
    return true;
}

inline size_t hash_combine(size_t h, uint64_t v) noexcept {
    v ^= v >> 33;
    v *= 0xff51afd7ed558ccdull;
    v ^= v >> 33;
    v *= 0xc4ceb9fe1a85ec53ull;
    v ^= v >> 33;
    return h ^ (static_cast<size_t>(v) + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2));
}

inline uint64_t load_u64_le(const uint8_t* p) noexcept {
    uint64_t v = 0;
    for (size_t i = 0; i < 8; ++i) v |= static_cast<uint64_t>(p[i]) << (8u * i);
    return v;
}

} // namespace lazy_image_detail

// Full content + projector + geometry + precision + vision-epoch identity.
// Changing ANY field yields a distinct identity with zero silent aliasing.
struct LazyImageIdentity {
    std::array<uint8_t, 32> content_sha256{};
    std::array<uint8_t, 32> projector_sha256{};
    int32_t width = 0;
    int32_t height = 0;
    int32_t grid_w = 0;
    int32_t grid_h = 0;
    int32_t row_count = 0;
    int32_t embed_dim = 0;
    uint32_t precision_tag = 0; // 0=FP32, 1=BF16, 2=FP16, ...
    uint32_t vision_epoch = 1;  // 0 is reserved for text-only; image-bearing identities require >= 1

    bool operator==(const LazyImageIdentity&) const = default;

    bool valid() const noexcept {
        return width > 0 && height > 0 && grid_w > 0 && grid_h > 0 &&
               row_count > 0 && embed_dim > 0 &&
               vision_epoch >= 1u && vision_epoch <= lazy_image_detail::kMaxVisionEpoch;
    }

    bool checked_row_bytes(size_t& out_bytes) const noexcept {
        if (!valid()) return false;
        uint64_t floats = 0;
        uint64_t bytes = 0;
        if (!lazy_image_detail::checked_mul_u64(
                static_cast<uint64_t>(row_count), static_cast<uint64_t>(embed_dim), floats)) {
            return false;
        }
        if (!lazy_image_detail::checked_mul_u64(floats, sizeof(float), bytes)) {
            return false;
        }
        if (bytes == 0 || bytes > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
            return false;
        }
        out_bytes = static_cast<size_t>(bytes);
        return true;
    }
};

struct LazyImageIdentityHash {
    size_t operator()(const LazyImageIdentity& id) const noexcept {
        size_t h = 0x702A11CE5EED0001ull;
        for (size_t i = 0; i < 32; i += 8) {
            h = lazy_image_detail::hash_combine(h, lazy_image_detail::load_u64_le(id.content_sha256.data() + i));
            h = lazy_image_detail::hash_combine(h, lazy_image_detail::load_u64_le(id.projector_sha256.data() + i));
        }
        h = lazy_image_detail::hash_combine(h, (static_cast<uint64_t>(static_cast<uint32_t>(id.width)) << 32) |
                                                   static_cast<uint32_t>(id.height));
        h = lazy_image_detail::hash_combine(h, (static_cast<uint64_t>(static_cast<uint32_t>(id.grid_w)) << 32) |
                                                   static_cast<uint32_t>(id.grid_h));
        h = lazy_image_detail::hash_combine(h, (static_cast<uint64_t>(static_cast<uint32_t>(id.row_count)) << 32) |
                                                   static_cast<uint32_t>(id.embed_dim));
        h = lazy_image_detail::hash_combine(h, (static_cast<uint64_t>(id.precision_tag) << 32) | id.vision_epoch);
        return h;
    }
};

struct LazyImageRowCacheConfig {
    bool enabled = false;                          // STRICTLY OPT-IN (default OFF)
    size_t max_resident_row_bytes = 0;             // Global hard cap across all active conversations' FP32 rows
    size_t max_request_source_bytes = 0;           // Hard per-request cap on retained request-local source bytes
    size_t max_total_source_bytes = 0;             // Hard global cap across concurrent requests & in-flight encodes (0 => max_request_source_bytes)
    size_t max_identities_per_conversation = 4096; // Bounded identity table per conversation
    size_t max_spans_per_request = 1024;           // Bounded image spans per request
};

struct LazyImageRowCacheEnvResult {
    LazyImageRowCacheConfig config{};
    bool invalid_flag = false;
    std::string raw_flag;
    bool invalid_row_mb = false;
    std::string raw_row_mb;
    bool invalid_source_mb = false;
    std::string raw_source_mb;
};

// Pure opt-in env parser: NEVER enables unless B70_MUSE_LAZY_IMAGE_ROWS is explicitly 1/true/on
// and B70_MUSE_LAZY_IMAGE_ROW_MB / B70_MUSE_LAZY_IMAGE_SOURCE_MB are valid positive integers.
inline LazyImageRowCacheEnvResult parse_lazy_image_row_cache_env() {
    LazyImageRowCacheEnvResult res{};
    const char* raw_on = std::getenv("B70_MUSE_LAZY_IMAGE_ROWS");
    if (!raw_on || !*raw_on) return res;

    std::string flag(raw_on);
    for (char& c : flag) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    res.raw_flag = flag;
    if (flag == "0" || flag == "false" || flag == "off") return res;
    if (flag != "1" && flag != "true" && flag != "on") {
        res.invalid_flag = true;
        return res;
    }

    auto parse_pos_mb = [](const char* env_name, long long def_mb, bool& invalid, std::string& raw_out) -> long long {
        const char* raw = std::getenv(env_name);
        if (!raw || !*raw) return def_mb;
        errno = 0;
        char* end = nullptr;
        const long long v = std::strtoll(raw, &end, 10);
        if (errno == 0 && end != raw && *end == '\0' && v > 0) return v;
        invalid = true;
        raw_out = raw;
        return 0;
    };

    const long long row_mb = parse_pos_mb("B70_MUSE_LAZY_IMAGE_ROW_MB", 256, res.invalid_row_mb, res.raw_row_mb);
    if (res.invalid_row_mb) return res;
    const long long src_mb = parse_pos_mb("B70_MUSE_LAZY_IMAGE_SOURCE_MB", 64, res.invalid_source_mb, res.raw_source_mb);
    if (res.invalid_source_mb) return res;

    constexpr uint64_t kMiB = uint64_t(1024) * uint64_t(1024);
    uint64_t row_bytes = 0;
    uint64_t src_bytes = 0;
    if (!lazy_image_detail::checked_mul_u64(static_cast<uint64_t>(row_mb), kMiB, row_bytes) ||
        !lazy_image_detail::checked_mul_u64(static_cast<uint64_t>(src_mb), kMiB, src_bytes)) {
        return res;
    }
    if (row_bytes > static_cast<uint64_t>(std::numeric_limits<size_t>::max()) ||
        src_bytes > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        return res;
    }

    res.config.enabled = true;
    res.config.max_resident_row_bytes = static_cast<size_t>(row_bytes);
    res.config.max_request_source_bytes = static_cast<size_t>(src_bytes);
    res.config.max_total_source_bytes = static_cast<size_t>(src_bytes);
    return res;
}

enum class LazyImageStatus {
    Ok,
    Disabled,
    InvalidInput,
    OversizeImage,
    SourceBudgetExceeded,
    RowBudgetExceeded,
    MissingSource,
    EncodeFailed,
    InvalidEncodeOutput,
    Cancelled,
    IdentitySpaceExhausted,
    RequestClosed,
    ForeignSession,
};

struct LazyImageSpanRegistration {
    LazyImageStatus status = LazyImageStatus::Disabled;
    size_t span_index = 0;
    int32_t first_token_id = -1;
    int32_t row_count = 0;
    bool reused_identity = false;
};

struct LazyImageReplayPlan {
    LazyImageStatus status = LazyImageStatus::Disabled;
    size_t requested_replay_boundary = 0;
    size_t effective_replay_boundary = 0;
    size_t spans_total = 0;
    size_t spans_covered_by_prefix = 0;    // Strictly before replay_boundary: 0 encodes, 0 row allocs!
    size_t spans_straddling_boundary = 0;  // start < replay_boundary < end: requires suffix rows!
    size_t spans_after_boundary = 0;       // start >= replay_boundary: requires full rows!
    size_t spans_requiring_rows = 0;
};

struct LazyImageCacheStats {
    uint64_t identities_registered = 0;
    uint64_t identity_reuses = 0;
    uint64_t spans_skipped_prefix_covered = 0;
    uint64_t spans_straddling_handled = 0;
    uint64_t row_cache_hits = 0;
    uint64_t lazy_encodes_started = 0;
    uint64_t lazy_encodes_succeeded = 0;
    uint64_t lazy_encodes_failed = 0;
    uint64_t lazy_encodes_cancelled = 0;
    uint64_t lazy_encodes_exceptions = 0;
    uint64_t evictions = 0;
    uint64_t pinned_eviction_skips = 0;
    uint64_t oversize_rejections = 0;
    uint64_t row_budget_rejections = 0;
    uint64_t source_budget_rejections = 0;
    uint64_t missing_source_rejections = 0;
    uint64_t foreign_session_rejections = 0;
    uint64_t rollback_replans = 0;
    size_t resident_row_bytes = 0;     // Includes BOTH live LRU entries AND detached outstanding RowSlice leases!
    size_t reserved_row_bytes = 0;
    size_t peak_resident_row_bytes = 0;
    size_t resident_entry_count = 0;
    size_t pinned_entry_count = 0;
    size_t active_slice_leases = 0;
    size_t active_requests = 0;
    size_t active_encodes = 0;
    size_t active_request_source_bytes = 0;
    size_t peak_request_source_bytes = 0;
    size_t active_source_leases = 0;
};

// Encoder callback invoked ONLY lazily (outside mu_) when a missing image is actually needed at/after
// the replay boundary. Must populate `out_rows` with exactly `id.row_count * id.embed_dim` floats and
// return true on success.
using LazyImageEncoderFn = std::function<bool(const LazyImageIdentity& id,
                                              std::span<const uint8_t> source_bytes,
                                              std::vector<float>& out_rows)>;

// Optional deterministic allocation/boundary fault-injection hook for adversarial CPU testing.
using LazyImageAllocFaultFn = std::function<void(const char* site)>;

class LazyImageRowCache;

namespace lazy_image_detail {

struct RowKey {
    uint64_t conv_id = 0;
    LazyImageIdentity id{};
    bool operator==(const RowKey&) const = default;
};

struct RowKeyHash {
    size_t operator()(const RowKey& k) const noexcept {
        const size_t h = LazyImageIdentityHash{}(k.id);
        return hash_combine(h, k.conv_id);
    }
};

struct ResidentRowEntry {
    RowKey key{};
    std::shared_ptr<const std::vector<float>> rows;
    size_t row_bytes = 0;
    size_t pin_count = 0;
    size_t slice_leases = 0;
    bool detached = false; // true if shutdown() detached while a consumer still holds a RowSlice lease
};

struct CacheCore;

struct AccountedSource {
    std::vector<uint8_t> bytes;
    size_t size = 0;
    uint64_t owner_req_id = 0;
    size_t lease_count = 0; // deduplicated holder count (span slot + any in-flight encoders)
};

// Move-only RAII lease on an AccountedSource node inside CacheCore::live_sources.
// Physical bytes stay charged to CacheCore (and owner request while alive) until lease_count hits 0.
struct SourceRefLease {
    std::weak_ptr<CacheCore> core;
    std::list<AccountedSource>::iterator it{};
    bool active = false;

    SourceRefLease() noexcept = default;
    SourceRefLease(std::shared_ptr<CacheCore> c, std::list<AccountedSource>::iterator node) noexcept
        : core(std::move(c)), it(node), active(true) {}

    ~SourceRefLease() { reset(); }

    SourceRefLease(const SourceRefLease&) = delete;
    SourceRefLease& operator=(const SourceRefLease&) = delete;

    SourceRefLease(SourceRefLease&& other) noexcept
        : core(std::move(other.core)),
          it(other.it),
          active(std::exchange(other.active, false)) {}

    SourceRefLease& operator=(SourceRefLease&& other) noexcept {
        if (this != &other) {
            reset();
            core = std::move(other.core);
            it = other.it;
            active = std::exchange(other.active, false);
        }
        return *this;
    }

    explicit operator bool() const noexcept { return active; }

    size_t size() const noexcept { return active ? it->size : 0; }

    std::span<const uint8_t> span() const noexcept {
        if (!active) return {};
        return std::span<const uint8_t>(it->bytes.data(), it->bytes.size());
    }

    void detach_locked() noexcept {
        active = false;
        core.reset();
    }

    void reset() noexcept;
};

struct CacheCore {
    mutable std::mutex lifecycle_mu; // Serializes configure() & shutdown() cleanly outside mu!
    mutable std::mutex mu;
    std::condition_variable drain_cv;

    uint64_t instance_id = next_cache_instance_id();
    uint64_t generation = 0;

    LazyImageRowCacheConfig config{};
    size_t effective_total_source_cap = 0;
    bool enabled = false;
    bool stop = true;
    std::atomic<bool> cancel_all{false};

    uint64_t next_req_id = 0;
    size_t active_requests = 0;
    size_t active_encodes = 0;
    size_t active_slice_leases = 0;
    size_t active_source_leases = 0;
    size_t pending_free_source_bytes = 0; // Bytes detached to `to_free` but not yet physically freed!

    struct PromptSpan {
        LazyImageIdentity identity{};
        size_t row_bytes = 0;
        size_t prompt_start = 0;
        size_t prompt_end = 0;
        int32_t first_token_id = -1;
        bool covered_by_prefix = false;
        bool straddles_boundary = false;
        bool required = false;
        bool pinned = false;
        SourceRefLease source_lease{}; // STRICTLY REQUEST-LOCAL deduplicated lease; freed only when lease_count==0
    };

    struct RequestState {
        uint64_t req_id = 0;
        uint64_t conv_id = 0;
        bool planned = false;
        size_t replay_boundary = 0;
        size_t source_bytes = 0;
        std::vector<PromptSpan> spans;
    };

    struct ConversationState {
        int64_t next_token_id = kPictureTokenId0;
        std::unordered_map<LazyImageIdentity, int32_t, LazyImageIdentityHash> identity_to_first_id;
    };

    std::unordered_map<uint64_t, ConversationState> conversations;
    std::unordered_map<uint64_t, std::shared_ptr<RequestState>> requests;
    std::list<AccountedSource> live_sources;
    std::list<ResidentRowEntry> lru_rows;
    std::list<ResidentRowEntry> detached_rows; // entries held by outstanding RowSlice leases across shutdown()
    std::unordered_map<RowKey, std::list<ResidentRowEntry>::iterator, RowKeyHash> row_index;

    LazyImageCacheStats stats{};
    LazyImageAllocFaultFn alloc_fault_fn;

    // Phase A (WITH mu held): detaches lease and moves zero-refcount nodes into `to_free`.
    // CRITICAL: Keeps physical bytes CHARGED in active_request_source_bytes & req.source_bytes
    // until AFTER `to_free` buffers are physically freed outside mu!
    void detach_source_lease_locked(SourceRefLease& lease,
                                    std::list<AccountedSource>& to_free) noexcept {
        if (!lease.active) return;
        auto node = lease.it;
        lease.detach_locked();
        if (active_source_leases > 0) --active_source_leases;
        if (node->lease_count > 0) --node->lease_count;
        if (node->lease_count == 0) {
            pending_free_source_bytes += node->size;
            to_free.splice(to_free.end(), live_sources, node);
        }
    }

    // Phase B+C (OUTSIDE mu): physically frees every buffer in `to_free` FIRST, then locks mu
    // and releases the exact pending-free byte accounting so physical memory NEVER overshoots cap!
    void finish_freed_sources(std::list<AccountedSource>& to_free) noexcept {
        if (to_free.empty()) return;
        LazyImageAllocFaultFn hook;
        {
            std::lock_guard<std::mutex> lk(mu);
            hook = alloc_fault_fn;
        }
        if (hook) {
            try { hook("source_free_before_reclaim"); } catch (...) {}
        }
        // Physically free container buffers OUTSIDE mu BEFORE releasing byte accounting!
        for (auto& node : to_free) {
            std::vector<uint8_t>().swap(node.bytes); // noexcept physical buffer deallocation!
        }
        {
            std::lock_guard<std::mutex> lk(mu);
            for (const auto& node : to_free) {
                if (pending_free_source_bytes >= node.size) pending_free_source_bytes -= node.size;
                else pending_free_source_bytes = 0;
                if (stats.active_request_source_bytes >= node.size) {
                    stats.active_request_source_bytes -= node.size;
                } else {
                    stats.active_request_source_bytes = 0;
                }
                auto rit = requests.find(node.owner_req_id);
                if (rit != requests.end()) {
                    if (rit->second->source_bytes >= node.size) rit->second->source_bytes -= node.size;
                    else rit->second->source_bytes = 0;
                }
            }
        }
        to_free.clear();
        drain_cv.notify_all();
    }

    void release_slice_lease(std::list<ResidentRowEntry>::iterator entry_it) noexcept {
        {
            std::lock_guard<std::mutex> lk(mu);
            if (entry_it->slice_leases > 0) --entry_it->slice_leases;
            if (active_slice_leases > 0) --active_slice_leases;
            if (entry_it->detached && entry_it->slice_leases == 0 && entry_it->pin_count == 0) {
                stats.resident_row_bytes -= entry_it->row_bytes;
                detached_rows.erase(entry_it);
            }
        }
        drain_cv.notify_all();
    }
};

inline void SourceRefLease::reset() noexcept {
    if (!active) return;
    auto c = core.lock();
    if (!c) {
        detach_locked();
        return;
    }
    std::list<AccountedSource> to_free;
    {
        std::lock_guard<std::mutex> lk(c->mu);
        c->detach_source_lease_locked(*this, to_free);
    }
    c->finish_freed_sources(to_free);
}

// RAII lease owned by LazyImageRowSlice: pins the entry's resident bytes until the last consumer
// drops its slice, even across release_consumed_before, RequestSession close, async threads, or shutdown().
struct RowLease {
    std::weak_ptr<CacheCore> core;
    std::list<ResidentRowEntry>::iterator entry_it;
    std::shared_ptr<const std::vector<float>> rows;

    RowLease(std::shared_ptr<CacheCore> c,
             std::list<ResidentRowEntry>::iterator it,
             std::shared_ptr<const std::vector<float>> r) noexcept
        : core(std::move(c)), entry_it(it), rows(std::move(r)) {}

    ~RowLease() {
        if (auto c = core.lock()) {
            c->release_slice_lease(entry_it);
        }
    }

    RowLease(const RowLease&) = delete;
    RowLease& operator=(const RowLease&) = delete;
};

} // namespace lazy_image_detail

struct LazyImageRowSlice {
    size_t span_index = 0;
    size_t prompt_start = 0;   // prompt token index where this slice begins
    int32_t row_offset = 0;    // row offset inside the image [0, row_count)
    int32_t row_count = 0;     // number of rows for this chunk
    int32_t embed_dim = 0;
    bool materialized_lazily = false; // true if this acquisition triggered an encode
    std::shared_ptr<lazy_image_detail::RowLease> lease; // pins backing resident rows + budget until dropped!

    const float* data() const noexcept {
        if (!lease || !lease->rows || row_count <= 0 || embed_dim <= 0) return nullptr;
        return lease->rows->data() + static_cast<size_t>(row_offset) * static_cast<size_t>(embed_dim);
    }
};

struct LazyImageAcquireResult {
    LazyImageStatus status = LazyImageStatus::Disabled;
    std::vector<LazyImageRowSlice> slices;
};

class LazyImageRowCache {
public:
    using ConversationId = uint64_t;
    using RequestId = uint64_t;

    // Strictly request-local RAII handle bound to its owning cache instance_id, generation, and conversation_id.
    // Automatically releases ALL request pins and frees request-local source container references on exit.
    class RequestSession {
    public:
        RequestSession() = default;
        ~RequestSession() { close(); }

        RequestSession(const RequestSession&) = delete;
        RequestSession& operator=(const RequestSession&) = delete;

        RequestSession(RequestSession&& other) noexcept
            : cache_(std::exchange(other.cache_, nullptr)),
              instance_id_(std::exchange(other.instance_id_, 0)),
              generation_(std::exchange(other.generation_, 0)),
              req_id_(std::exchange(other.req_id_, 0)),
              conv_id_(std::exchange(other.conv_id_, 0)) {}

        RequestSession& operator=(RequestSession&& other) noexcept {
            if (this != &other) {
                close();
                cache_ = std::exchange(other.cache_, nullptr);
                instance_id_ = std::exchange(other.instance_id_, 0);
                generation_ = std::exchange(other.generation_, 0);
                req_id_ = std::exchange(other.req_id_, 0);
                conv_id_ = std::exchange(other.conv_id_, 0);
            }
            return *this;
        }

        bool valid() const noexcept { return cache_ != nullptr && instance_id_ != 0 && req_id_ != 0; }
        uint64_t cache_instance_id() const noexcept { return instance_id_; }
        uint64_t cache_generation() const noexcept { return generation_; }
        RequestId request_id() const noexcept { return req_id_; }
        ConversationId conversation_id() const noexcept { return conv_id_; }

        void close() noexcept {
            if (cache_ && req_id_ != 0) {
                cache_->end_request(instance_id_, generation_, req_id_);
            }
            cache_ = nullptr;
            instance_id_ = 0;
            generation_ = 0;
            req_id_ = 0;
            conv_id_ = 0;
        }

    private:
        friend class LazyImageRowCache;
        RequestSession(LazyImageRowCache* c, uint64_t inst, uint64_t gen, RequestId r, ConversationId conv) noexcept
            : cache_(c), instance_id_(inst), generation_(gen), req_id_(r), conv_id_(conv) {}

        LazyImageRowCache* cache_ = nullptr;
        uint64_t instance_id_ = 0;
        uint64_t generation_ = 0;
        RequestId req_id_ = 0;
        ConversationId conv_id_ = 0;
    };

    LazyImageRowCache() : core_(std::make_shared<lazy_image_detail::CacheCore>()) {}

    explicit LazyImageRowCache(const LazyImageRowCacheConfig& cfg)
        : core_(std::make_shared<lazy_image_detail::CacheCore>()) {
        configure(cfg);
    }

    ~LazyImageRowCache() {
        shutdown();
    }

    LazyImageRowCache(const LazyImageRowCache&) = delete;
    LazyImageRowCache& operator=(const LazyImageRowCache&) = delete;

    uint64_t instance_id() const noexcept { return core_->instance_id; }

    bool configure(const LazyImageRowCacheConfig& cfg) {
        std::lock_guard<std::mutex> life_lk(core_->lifecycle_mu);
        std::unique_lock<std::mutex> lk(core_->mu);
        shutdown_locked(lk);
        // Preserve detached resident bytes if any consumer still holds an outstanding RowSlice lease!
        const size_t detached_bytes = compute_detached_bytes_locked();
        const size_t live_src_bytes = compute_live_source_bytes_locked();
        core_->stats = LazyImageCacheStats{};
        core_->stats.resident_row_bytes = detached_bytes;
        core_->stats.peak_resident_row_bytes = detached_bytes;
        core_->stats.active_request_source_bytes = live_src_bytes;
        core_->stats.peak_request_source_bytes = live_src_bytes;
        core_->conversations.clear();
        core_->requests.clear();
        core_->lru_rows.clear();
        core_->row_index.clear();
        core_->alloc_fault_fn = {};
        core_->next_req_id = 0;

        core_->config = cfg;
        core_->config.max_identities_per_conversation = std::max<size_t>(1, core_->config.max_identities_per_conversation);
        core_->config.max_spans_per_request = std::max<size_t>(1, core_->config.max_spans_per_request);
        core_->effective_total_source_cap =
            (cfg.max_total_source_bytes > 0) ? cfg.max_total_source_bytes : cfg.max_request_source_bytes;

        core_->enabled = cfg.enabled && cfg.max_resident_row_bytes > 0 &&
                         cfg.max_request_source_bytes > 0 && core_->effective_total_source_cap > 0;
        core_->stop = !core_->enabled;
        core_->cancel_all.store(false, std::memory_order_release);
        return core_->enabled;
    }

    // Serialized via lifecycle_mu: disables new ops first, permits active old-generation
    // RequestSessions, in-flight encoders, and pending-free source drops to drain cleanly until
    // active_encodes == 0 && active_requests == 0 && pending_free_source_bytes == 0, THEN advances
    // generation_ and clears unleased resident rows. Any entry still held by an outstanding
    // LazyImageRowSlice is detached (never freed prematurely and NEVER subtracted from
    // resident_row_bytes until the consumer drops its slice!).
    void shutdown() noexcept {
        std::lock_guard<std::mutex> life_lk(core_->lifecycle_mu);
        std::unique_lock<std::mutex> lk(core_->mu);
        shutdown_locked(lk);
    }

    bool enabled() const noexcept {
        std::lock_guard<std::mutex> lk(core_->mu);
        return core_->enabled;
    }

    void set_allocation_fault_injector(LazyImageAllocFaultFn fn) {
        std::lock_guard<std::mutex> lk(core_->mu);
        core_->alloc_fault_fn = std::move(fn);
    }

    void request_cancel() noexcept {
        core_->cancel_all.store(true, std::memory_order_release);
    }

    void clear_cancel() noexcept {
        core_->cancel_all.store(false, std::memory_order_release);
    }

    // Drops a single conversation's identity table and unpinned/unleased resident rows.
    void evict_conversation(ConversationId conv_id) noexcept {
        std::lock_guard<std::mutex> lk(core_->mu);
        for (auto it = core_->lru_rows.begin(); it != core_->lru_rows.end(); ) {
            if (it->key.conv_id == conv_id && it->pin_count == 0 && it->slice_leases == 0) {
                core_->stats.resident_row_bytes -= it->row_bytes;
                core_->row_index.erase(it->key);
                it = core_->lru_rows.erase(it);
                ++core_->stats.evictions;
            } else {
                ++it;
            }
        }
        bool has_active_req = false;
        for (const auto& kv : core_->requests) {
            if (kv.second->conv_id == conv_id) {
                has_active_req = true;
                break;
            }
        }
        if (!has_active_req) {
            core_->conversations.erase(conv_id);
        }
    }

    // Opens a strictly request-local session bound to this cache's instance_id & current generation.
    RequestSession begin_request(ConversationId conv_id) {
        auto req_state = std::make_shared<lazy_image_detail::CacheCore::RequestState>();
        req_state->conv_id = conv_id;

        std::lock_guard<std::mutex> lk(core_->mu);
        if (!core_->enabled || core_->stop) return RequestSession{};
        if (core_->alloc_fault_fn) core_->alloc_fault_fn("begin_request_prealloc");

        const RequestId cand_id = core_->next_req_id + 1;
        auto conv_it = core_->conversations.find(conv_id);
        if (conv_it == core_->conversations.end()) {
            lazy_image_detail::CacheCore::ConversationState cs{};
            core_->conversations.emplace(conv_id, std::move(cs));
        }
        req_state->req_id = cand_id;
        auto [req_it, req_ok] = core_->requests.emplace(cand_id, std::move(req_state));
        if (!req_ok) return RequestSession{};

        core_->next_req_id = cand_id;
        ++core_->active_requests;
        core_->stats.active_requests = core_->active_requests;
        return RequestSession(this, core_->instance_id, core_->generation, cand_id, conv_id);
    }

    // Registers an image span in the current request at [prompt_start, prompt_start + id.row_count).
    // Enforces foreign-session check AND source-byte caps BEFORE allocating or copying any source bytes!
    LazyImageSpanRegistration register_span(const RequestSession& session,
                                            const LazyImageIdentity& id,
                                            size_t prompt_start,
                                            std::span<const uint8_t> source_bytes = {}) {
        LazyImageSpanRegistration out{};
        if (!session.valid()) {
            out.status = LazyImageStatus::RequestClosed;
            return out;
        }
        size_t row_bytes = 0;
        if (!id.valid() || !id.checked_row_bytes(row_bytes)) {
            out.status = LazyImageStatus::InvalidInput;
            return out;
        }
        uint64_t end_pos_u64 = 0;
        if (!lazy_image_detail::checked_add_u64(
                static_cast<uint64_t>(prompt_start), static_cast<uint64_t>(id.row_count), end_pos_u64)) {
            out.status = LazyImageStatus::InvalidInput;
            return out;
        }

        std::lock_guard<std::mutex> lk(core_->mu);
        if (!owns_session_locked(session)) {
            ++core_->stats.foreign_session_rejections;
            out.status = LazyImageStatus::ForeignSession;
            return out;
        }
        if (!core_->enabled || core_->stop) {
            out.status = LazyImageStatus::Disabled;
            return out;
        }
        auto req_it = core_->requests.find(session.request_id());
        if (req_it == core_->requests.end() || req_it->second->conv_id != session.conversation_id()) {
            out.status = LazyImageStatus::RequestClosed;
            return out;
        }
        auto& req = *req_it->second;
        if (req.spans.size() >= core_->config.max_spans_per_request) {
            out.status = LazyImageStatus::InvalidInput;
            return out;
        }

        // Check BOTH per-request AND global source budgets BEFORE any allocation or source byte copy!
        const size_t src_len = source_bytes.size();
        if (src_len > 0) {
            if (src_len > core_->config.max_request_source_bytes ||
                src_len > core_->config.max_request_source_bytes - req.source_bytes ||
                src_len > core_->effective_total_source_cap ||
                src_len > core_->effective_total_source_cap - core_->stats.active_request_source_bytes) {
                ++core_->stats.source_budget_rejections;
                out.status = LazyImageStatus::SourceBudgetExceeded;
                return out;
            }
        }

        const size_t span_end = static_cast<size_t>(end_pos_u64);
        for (const auto& existing : req.spans) {
            if (prompt_start < existing.prompt_end && span_end > existing.prompt_start) {
                out.status = LazyImageStatus::InvalidInput;
                return out;
            }
        }

        if (core_->alloc_fault_fn) core_->alloc_fault_fn("register_span_prealloc");

        // Allocate deduplicated AccountedSource node ONLY AFTER all cap & validity checks pass!
        std::list<lazy_image_detail::AccountedSource> pending_src;
        if (src_len > 0) {
            if (core_->alloc_fault_fn) core_->alloc_fault_fn("register_span_source_alloc");
            pending_src.emplace_back();
            pending_src.front().bytes.assign(source_bytes.begin(), source_bytes.end());
            pending_src.front().size = src_len;
            pending_src.front().owner_req_id = req.req_id;
            pending_src.front().lease_count = 1;
        }

        // Pre-reserve vector capacity BEFORE mutating conversation identity table for strong exception safety.
        req.spans.reserve(req.spans.size() + 1);

        auto& conv = core_->conversations.at(req.conv_id);
        int32_t first_id = -1;
        bool reused = false;
        auto id_it = conv.identity_to_first_id.find(id);
        if (id_it != conv.identity_to_first_id.end()) {
            first_id = id_it->second;
            reused = true;
        } else {
            if (conv.identity_to_first_id.size() >= core_->config.max_identities_per_conversation) {
                out.status = LazyImageStatus::IdentitySpaceExhausted;
                return out;
            }
            if (conv.next_token_id + static_cast<int64_t>(id.row_count) > lazy_image_detail::kPictureTokenIdEnd) {
                out.status = LazyImageStatus::IdentitySpaceExhausted;
                return out;
            }
            first_id = static_cast<int32_t>(conv.next_token_id);
            conv.identity_to_first_id.emplace(id, first_id);
            conv.next_token_id += id.row_count;
        }

        // Purely noexcept publication from here!
        lazy_image_detail::CacheCore::PromptSpan span{};
        span.identity = id;
        span.row_bytes = row_bytes;
        span.prompt_start = prompt_start;
        span.prompt_end = span_end;
        span.first_token_id = first_id;
        if (src_len > 0) {
            auto src_it = pending_src.begin();
            core_->live_sources.splice(core_->live_sources.end(), pending_src, src_it);
            span.source_lease = lazy_image_detail::SourceRefLease(core_, src_it);
            ++core_->active_source_leases;
            req.source_bytes += src_len;
            core_->stats.active_request_source_bytes += src_len;
            core_->stats.peak_request_source_bytes =
                std::max(core_->stats.peak_request_source_bytes, core_->stats.active_request_source_bytes);
        }

        const size_t idx = req.spans.size();
        req.spans.push_back(std::move(span));

        if (reused) ++core_->stats.identity_reuses;
        else ++core_->stats.identities_registered;

        out.status = LazyImageStatus::Ok;
        out.span_index = idx;
        out.first_token_id = first_id;
        out.row_count = id.row_count;
        out.reused_identity = reused;
        return out;
    }

    // Attaches (or replaces) request-local source bytes for a previously registered span.
    // Checks foreign-session AND BOTH per-request & global physical caps (including live in-flight
    // encoder SourceRefLeases and transient replacement peak) BEFORE allocating!
    LazyImageStatus attach_span_source(const RequestSession& session,
                                       size_t span_index,
                                       std::span<const uint8_t> source_bytes) {
        if (!session.valid()) return LazyImageStatus::RequestClosed;
        if (source_bytes.empty()) return LazyImageStatus::InvalidInput;

        std::list<lazy_image_detail::AccountedSource> to_free;
        {
            std::lock_guard<std::mutex> lk(core_->mu);
            if (!owns_session_locked(session)) {
                ++core_->stats.foreign_session_rejections;
                return LazyImageStatus::ForeignSession;
            }
            if (!core_->enabled || core_->stop) return LazyImageStatus::Disabled;
            auto req_it = core_->requests.find(session.request_id());
            if (req_it == core_->requests.end() || req_it->second->conv_id != session.conversation_id()) {
                return LazyImageStatus::RequestClosed;
            }
            auto& req = *req_it->second;
            if (span_index >= req.spans.size()) return LazyImageStatus::InvalidInput;

            // Physical bytes of any old buffer (and any in-flight encoder leases) coexist with new_sz
            // during strong-exception-safe allocation (and remain charged after replacement if an
            // in-flight encoder still holds a SourceRefLease on the old buffer!).
            const size_t new_sz = source_bytes.size();
            if (new_sz > core_->config.max_request_source_bytes ||
                new_sz > core_->config.max_request_source_bytes - req.source_bytes ||
                new_sz > core_->effective_total_source_cap ||
                new_sz > core_->effective_total_source_cap - core_->stats.active_request_source_bytes) {
                ++core_->stats.source_budget_rejections;
                return LazyImageStatus::SourceBudgetExceeded;
            }

            if (core_->alloc_fault_fn) core_->alloc_fault_fn("attach_source_alloc");
            std::list<lazy_image_detail::AccountedSource> pending_src;
            pending_src.emplace_back();
            pending_src.front().bytes.assign(source_bytes.begin(), source_bytes.end());
            pending_src.front().size = new_sz;
            pending_src.front().owner_req_id = req.req_id;
            pending_src.front().lease_count = 1;

            // Purely noexcept swap from here: splice new node, charge peak, release old span lease.
            auto new_it = pending_src.begin();
            core_->live_sources.splice(core_->live_sources.end(), pending_src, new_it);
            ++core_->active_source_leases;
            req.source_bytes += new_sz;
            core_->stats.active_request_source_bytes += new_sz;
            core_->stats.peak_request_source_bytes =
                std::max(core_->stats.peak_request_source_bytes, core_->stats.active_request_source_bytes);

            core_->detach_source_lease_locked(req.spans[span_index].source_lease, to_free);
            req.spans[span_index].source_lease = lazy_image_detail::SourceRefLease(core_, new_it);
        }
        core_->finish_freed_sources(to_free);
        return LazyImageStatus::Ok;
    }

    // Computes checked prefix-span ownership at `replay_boundary` (supports rollback to earlier boundary).
    LazyImageReplayPlan plan_replay(const RequestSession& session, size_t replay_boundary) {
        LazyImageReplayPlan plan{};
        plan.requested_replay_boundary = replay_boundary;
        plan.effective_replay_boundary = replay_boundary;
        if (!session.valid()) {
            plan.status = LazyImageStatus::RequestClosed;
            return plan;
        }

        std::lock_guard<std::mutex> lk(core_->mu);
        if (!owns_session_locked(session)) {
            ++core_->stats.foreign_session_rejections;
            plan.status = LazyImageStatus::ForeignSession;
            return plan;
        }
        if (!core_->enabled || core_->stop) {
            plan.status = LazyImageStatus::Disabled;
            return plan;
        }
        auto req_it = core_->requests.find(session.request_id());
        if (req_it == core_->requests.end() || req_it->second->conv_id != session.conversation_id()) {
            plan.status = LazyImageStatus::RequestClosed;
            return plan;
        }
        auto& req = *req_it->second;
        if (req.planned && replay_boundary < req.replay_boundary) {
            ++core_->stats.rollback_replans;
        }
        req.planned = true;
        req.replay_boundary = replay_boundary;

        plan.spans_total = req.spans.size();
        for (auto& span : req.spans) {
            if (span.prompt_end <= replay_boundary) {
                span.covered_by_prefix = true;
                span.straddles_boundary = false;
                span.required = false;
                ++plan.spans_covered_by_prefix;
                ++core_->stats.spans_skipped_prefix_covered;
            } else if (span.prompt_start < replay_boundary) {
                span.covered_by_prefix = false;
                span.straddles_boundary = true;
                span.required = true;
                ++plan.spans_straddling_boundary;
                ++plan.spans_requiring_rows;
                ++core_->stats.spans_straddling_handled;
            } else {
                span.covered_by_prefix = false;
                span.straddles_boundary = false;
                span.required = true;
                ++plan.spans_after_boundary;
                ++plan.spans_requiring_rows;
            }
        }
        plan.status = LazyImageStatus::Ok;
        return plan;
    }

    // Lazily acquires (and binds an RAII RowLease on every returned slice!) all projected row slices
    // intersecting prompt chunk [chunk_start, chunk_end).
    LazyImageAcquireResult acquire_rows_for_chunk(const RequestSession& session,
                                                  size_t chunk_start,
                                                  size_t chunk_end,
                                                  const LazyImageEncoderFn& encoder_fn) {
        LazyImageAcquireResult res{};
        if (!session.valid()) {
            res.status = LazyImageStatus::RequestClosed;
            return res;
        }

        struct SessionSnapshot {
            const LazyImageRowCache* cache = nullptr;
            uint64_t instance_id = 0;
            uint64_t generation = 0;
            RequestId req_id = 0;
            ConversationId conv_id = 0;
        };
        const SessionSnapshot snap{
            session.cache_, session.instance_id_, session.generation_,
            session.req_id_, session.conv_id_};

        struct NeedItem {
            size_t span_index = 0;
            LazyImageIdentity id{};
            size_t row_bytes = 0;
            size_t slice_prompt_start = 0;
            int32_t row_offset = 0;
            int32_t row_count = 0;
        };
        std::vector<NeedItem> needed;
        ConversationId conv_id = 0;
        {
            std::lock_guard<std::mutex> lk(core_->mu);
            if (!owns_snapshot_locked(snap.cache, snap.instance_id, snap.generation, snap.req_id)) {
                ++core_->stats.foreign_session_rejections;
                res.status = LazyImageStatus::ForeignSession;
                return res;
            }
            if (!core_->enabled || core_->stop) {
                res.status = LazyImageStatus::Disabled;
                return res;
            }
            if (chunk_start >= chunk_end) {
                res.status = LazyImageStatus::Ok;
                return res;
            }
            if (core_->cancel_all.load(std::memory_order_acquire)) {
                ++core_->stats.lazy_encodes_cancelled;
                res.status = LazyImageStatus::Cancelled;
                return res;
            }
            auto req_it = core_->requests.find(snap.req_id);
            if (req_it == core_->requests.end() || req_it->second->conv_id != snap.conv_id) {
                res.status = LazyImageStatus::RequestClosed;
                return res;
            }
            auto& req = *req_it->second;
            conv_id = req.conv_id;
            const size_t boundary = req.planned ? req.replay_boundary : 0;
            const size_t eff_start = std::max(chunk_start, boundary);
            if (eff_start >= chunk_end) {
                res.status = LazyImageStatus::Ok;
                return res;
            }
            for (size_t i = 0; i < req.spans.size(); ++i) {
                const auto& sp = req.spans[i];
                if (sp.prompt_end <= boundary) continue; // strictly prefix-covered: 0 encodes, 0 allocs!
                const size_t lo = std::max(sp.prompt_start, eff_start);
                const size_t hi = std::min(sp.prompt_end, chunk_end);
                if (lo >= hi) continue;
                NeedItem item{};
                item.span_index = i;
                item.id = sp.identity;
                item.row_bytes = sp.row_bytes;
                item.slice_prompt_start = lo;
                item.row_offset = static_cast<int32_t>(lo - sp.prompt_start);
                item.row_count = static_cast<int32_t>(hi - lo);
                needed.push_back(std::move(item));
            }
        }

        res.slices.reserve(needed.size());
        for (const auto& item : needed) {
            std::shared_ptr<lazy_image_detail::RowLease> lease;
            bool encoded_now = false;
            const LazyImageStatus st = acquire_or_encode_one(
                snap.cache, snap.instance_id, snap.generation, snap.req_id, conv_id,
                item.span_index, item.id, item.row_bytes,
                encoder_fn, lease, encoded_now);
            if (st != LazyImageStatus::Ok) {
                res.slices.clear();
                res.status = st;
                return res;
            }
            LazyImageRowSlice slice{};
            slice.span_index = item.span_index;
            slice.prompt_start = item.slice_prompt_start;
            slice.row_offset = item.row_offset;
            slice.row_count = item.row_count;
            slice.embed_dim = item.id.embed_dim;
            slice.materialized_lazily = encoded_now;
            slice.lease = std::move(lease);
            res.slices.push_back(std::move(slice));
        }

        res.status = LazyImageStatus::Ok;
        return res;
    }

    // Releases request-level pins (and optionally drops request-local span SourceRefLeases — frees
    // container memory once lease_count hits 0; if an in-flight encoder still holds a lease on the same
    // buffer, its physical bytes stay strictly accounted until the last encoder drops its lease!).
    // Outstanding LazyImageRowSlice leases STILL keep their backing resident rows pinned until dropped.
    LazyImageStatus release_consumed_before(const RequestSession& session,
                                            size_t consumed_pos,
                                            bool drop_sources = false) noexcept {
        if (!session.valid()) return LazyImageStatus::RequestClosed;
        std::list<lazy_image_detail::AccountedSource> to_free;
        {
            std::lock_guard<std::mutex> lk(core_->mu);
            if (!owns_session_locked(session)) {
                ++core_->stats.foreign_session_rejections;
                return LazyImageStatus::ForeignSession;
            }
            auto req_it = core_->requests.find(session.request_id());
            if (req_it == core_->requests.end() || req_it->second->conv_id != session.conversation_id()) {
                return LazyImageStatus::RequestClosed;
            }
            auto& req = *req_it->second;

            for (auto& sp : req.spans) {
                if (sp.prompt_end > consumed_pos) continue;
                if (sp.pinned) {
                    unpin_row_locked(lazy_image_detail::RowKey{req.conv_id, sp.identity});
                    sp.pinned = false;
                }
                if (drop_sources && sp.source_lease) {
                    core_->detach_source_lease_locked(sp.source_lease, to_free);
                }
            }
        }
        core_->finish_freed_sources(to_free);
        return LazyImageStatus::Ok;
    }

    bool has_resident_rows(ConversationId conv_id, const LazyImageIdentity& id) const noexcept {
        std::lock_guard<std::mutex> lk(core_->mu);
        return core_->row_index.find(lazy_image_detail::RowKey{conv_id, id}) != core_->row_index.end();
    }

    std::optional<int32_t> lookup_identity_token_id(ConversationId conv_id,
                                                    const LazyImageIdentity& id) const noexcept {
        std::lock_guard<std::mutex> lk(core_->mu);
        auto cit = core_->conversations.find(conv_id);
        if (cit == core_->conversations.end()) return std::nullopt;
        auto it = cit->second.identity_to_first_id.find(id);
        if (it == cit->second.identity_to_first_id.end()) return std::nullopt;
        return it->second;
    }

    LazyImageCacheStats stats() const noexcept {
        std::lock_guard<std::mutex> lk(core_->mu);
        LazyImageCacheStats s = core_->stats;
        s.resident_entry_count = core_->lru_rows.size() + core_->detached_rows.size();
        size_t pinned = 0;
        for (const auto& e : core_->lru_rows) {
            if (e.pin_count > 0 || e.slice_leases > 0) ++pinned;
        }
        for (const auto& e : core_->detached_rows) {
            if (e.pin_count > 0 || e.slice_leases > 0) ++pinned;
        }
        s.pinned_entry_count = pinned;
        s.active_slice_leases = core_->active_slice_leases;
        s.active_requests = core_->active_requests;
        s.active_encodes = core_->active_encodes;
        s.active_source_leases = core_->active_source_leases;
        return s;
    }

private:
    void shutdown_locked(std::unique_lock<std::mutex>& lk) noexcept {
        core_->stop = true;
        core_->enabled = false;
        core_->cancel_all.store(true, std::memory_order_release);
        // Drain active encodes, active old-generation RequestSessions, AND pending-free source buffers
        // BEFORE advancing generation_, so RequestSession::end_request() matches generation_ cleanly!
        core_->drain_cv.wait(lk, [&] {
            return core_->active_encodes == 0 &&
                   core_->active_requests == 0 &&
                   core_->pending_free_source_bytes == 0;
        });
        ++core_->generation;

        core_->row_index.clear();
        for (auto it = core_->lru_rows.begin(); it != core_->lru_rows.end(); ) {
            auto next = std::next(it);
            if (it->slice_leases > 0) {
                it->detached = true;
                // Noexcept splice moves the live node to detached_rows; its row_bytes stays accounted!
                core_->detached_rows.splice(core_->detached_rows.end(), core_->lru_rows, it);
            } else {
                core_->stats.resident_row_bytes -= it->row_bytes;
                core_->lru_rows.erase(it);
            }
            it = next;
        }
        core_->requests.clear();
        core_->conversations.clear();
        core_->stats.reserved_row_bytes = 0;
        core_->stats.resident_row_bytes = compute_detached_bytes_locked();
        core_->stats.active_request_source_bytes = compute_live_source_bytes_locked();
    }

    bool owns_snapshot_locked(const LazyImageRowCache* cache,
                              uint64_t inst_id,
                              uint64_t gen,
                              RequestId req_id) const noexcept {
        return cache == this &&
               inst_id != 0 &&
               inst_id == core_->instance_id &&
               gen == core_->generation &&
               req_id != 0;
    }

    bool owns_session_locked(const RequestSession& s) const noexcept {
        return s.valid() &&
               owns_snapshot_locked(s.cache_, s.instance_id_, s.generation_, s.req_id_);
    }

    size_t compute_detached_bytes_locked() const noexcept {
        size_t bytes = 0;
        for (const auto& e : core_->detached_rows) bytes += e.row_bytes;
        return bytes;
    }

    size_t compute_live_source_bytes_locked() const noexcept {
        size_t bytes = core_->pending_free_source_bytes;
        for (const auto& s : core_->live_sources) bytes += s.size;
        return bytes;
    }

    void unpin_row_locked(const lazy_image_detail::RowKey& rk) noexcept {
        auto it = core_->row_index.find(rk);
        if (it != core_->row_index.end() && it->second->pin_count > 0) {
            --it->second->pin_count;
        }
    }

    void end_request(uint64_t inst_id, uint64_t gen, RequestId req_id) noexcept {
        std::list<lazy_image_detail::AccountedSource> to_free;
        {
            std::lock_guard<std::mutex> lk(core_->mu);
            if (inst_id != core_->instance_id || gen != core_->generation) return;
            auto it = core_->requests.find(req_id);
            if (it == core_->requests.end()) return;
            auto& req = *it->second;
            for (auto& sp : req.spans) {
                if (sp.pinned) {
                    unpin_row_locked(lazy_image_detail::RowKey{req.conv_id, sp.identity});
                    sp.pinned = false;
                }
                // Detach span's SourceRefLease; keep bytes charged until physical buffer frees outside mu!
                core_->detach_source_lease_locked(sp.source_lease, to_free);
            }
            core_->requests.erase(it);
            if (core_->active_requests > 0) --core_->active_requests;
            core_->stats.active_requests = core_->active_requests;
        }
        core_->finish_freed_sources(to_free);
        core_->drain_cv.notify_all();
    }

    // Evicts UNPINNED and UNLEASED LRU rows from tail until `resident + reserved + need <= max_resident_row_bytes`.
    // NEVER evicts any entry with `pin_count > 0 || slice_leases > 0`; zero allocations (100% noexcept).
    bool make_row_room_and_reserve_locked(size_t need_bytes) noexcept {
        auto fits = [&]() noexcept -> bool {
            uint64_t used = 0;
            if (!lazy_image_detail::checked_add_u64(
                    core_->stats.resident_row_bytes, core_->stats.reserved_row_bytes, used)) {
                return false;
            }
            uint64_t total = 0;
            if (!lazy_image_detail::checked_add_u64(used, need_bytes, total)) {
                return false;
            }
            return total <= core_->config.max_resident_row_bytes;
        };

        while (!fits() && !core_->lru_rows.empty()) {
            bool evicted_one = false;
            for (auto rit = core_->lru_rows.rbegin(); rit != core_->lru_rows.rend(); ++rit) {
                if (rit->pin_count > 0 || rit->slice_leases > 0) {
                    ++core_->stats.pinned_eviction_skips;
                    continue;
                }
                auto fwd = std::next(rit).base();
                core_->stats.resident_row_bytes -= fwd->row_bytes;
                core_->row_index.erase(fwd->key);
                core_->lru_rows.erase(fwd);
                ++core_->stats.evictions;
                evicted_one = true;
                break;
            }
            if (!evicted_one) break;
        }
        if (!fits()) return false;
        core_->stats.reserved_row_bytes += need_bytes;
        return true;
    }

    LazyImageStatus acquire_or_encode_one(const LazyImageRowCache* snap_cache,
                                          uint64_t snap_inst,
                                          uint64_t snap_gen,
                                          RequestId snap_req_id,
                                          ConversationId conv_id,
                                          size_t span_index,
                                          const LazyImageIdentity& id,
                                          size_t row_bytes,
                                          const LazyImageEncoderFn& encoder_fn,
                                          std::shared_ptr<lazy_image_detail::RowLease>& out_lease,
                                          bool& encoded_now) {
        const lazy_image_detail::RowKey rk{conv_id, id};
        LazyImageAllocFaultFn alloc_fn;

        std::list<lazy_image_detail::ResidentRowEntry> pending_node;
        bool committed_reservation = false;
        bool threw_exc = false;

        struct EncodeReservationGuard {
            lazy_image_detail::CacheCore* core = nullptr;
            size_t reserved = 0;
            bool* committed = nullptr;
            bool* threw_exception = nullptr;
            bool armed = false;

            void arm(size_t bytes) noexcept {
                reserved = bytes;
                armed = true;
            }

            ~EncodeReservationGuard() {
                if (!armed) return;
                {
                    std::lock_guard<std::mutex> lk(core->mu);
                    if (!(*committed)) {
                        core->stats.reserved_row_bytes -= reserved;
                    }
                    if (*threw_exception) {
                        ++core->stats.lazy_encodes_exceptions;
                        ++core->stats.lazy_encodes_failed;
                    }
                    if (core->active_encodes > 0) --core->active_encodes;
                    core->stats.active_encodes = core->active_encodes;
                }
                core->drain_cv.notify_all();
            }
        } guard{core_.get(), 0, &committed_reservation, &threw_exc, false};

        // Declared AFTER `guard` so `~SourceRefLease()` ALWAYS releases accounted source bytes
        // BEFORE `guard` decrements `active_encodes` and wakes `shutdown()` / `configure()`!
        lazy_image_detail::SourceRefLease source_lease;

        // ---- Phase 1: Check resident cache hit; on miss, preconstruct & reserve budget ----
        {
            std::lock_guard<std::mutex> lk(core_->mu);
            if (!owns_snapshot_locked(snap_cache, snap_inst, snap_gen, snap_req_id)) {
                ++core_->stats.foreign_session_rejections;
                return LazyImageStatus::ForeignSession;
            }
            if (!core_->enabled || core_->stop) return LazyImageStatus::Disabled;
            if (core_->cancel_all.load(std::memory_order_acquire)) {
                ++core_->stats.lazy_encodes_cancelled;
                return LazyImageStatus::Cancelled;
            }
            auto req_it = core_->requests.find(snap_req_id);
            if (req_it == core_->requests.end() || req_it->second->conv_id != conv_id) {
                return LazyImageStatus::RequestClosed;
            }
            auto& req = *req_it->second;
            if (span_index >= req.spans.size()) return LazyImageStatus::InvalidInput;

            // Fast path: resident hit inside this conversation!
            auto hit = core_->row_index.find(rk);
            if (hit != core_->row_index.end()) {
                // Preconstruct RowLease BEFORE mutating pin_count / slice_leases!
                auto lease = std::make_shared<lazy_image_detail::RowLease>(core_, hit->second, hit->second->rows);
                if (hit->second != core_->lru_rows.begin()) {
                    core_->lru_rows.splice(core_->lru_rows.begin(), core_->lru_rows, hit->second);
                }
                if (!req.spans[span_index].pinned) {
                    hit->second->pin_count += 1;
                    req.spans[span_index].pinned = true;
                }
                hit->second->slice_leases += 1;
                core_->active_slice_leases += 1;
                ++core_->stats.row_cache_hits;
                out_lease = std::move(lease);
                encoded_now = false;
                return LazyImageStatus::Ok;
            }

            // Miss: verify oversize, encoder callback, and request-local source availability BEFORE reserving!
            if (row_bytes > core_->config.max_resident_row_bytes) {
                ++core_->stats.oversize_rejections;
                return LazyImageStatus::OversizeImage;
            }
            if (!encoder_fn) {
                ++core_->stats.lazy_encodes_failed;
                return LazyImageStatus::EncodeFailed;
            }
            if (!req.spans[span_index].source_lease || req.spans[span_index].source_lease.size() == 0) {
                ++core_->stats.missing_source_rejections;
                return LazyImageStatus::MissingSource;
            }

            // Preconstruct ALL potentially allocating objects BEFORE mutating counters or evicting!
            alloc_fn = core_->alloc_fault_fn;
            if (alloc_fn) alloc_fn("encode_prealloc");
            pending_node.emplace_back();
            pending_node.front().key = rk;
            pending_node.front().row_bytes = row_bytes;
            core_->row_index.reserve(core_->lru_rows.size() + core_->active_encodes + 2);

            if (!make_row_room_and_reserve_locked(row_bytes)) {
                ++core_->stats.row_budget_rejections;
                return LazyImageStatus::RowBudgetExceeded;
            }

            // Purely noexcept deduplicated SourceRefLease acquisition (0 extra copies, 0 double-counting).
            auto src_it = req.spans[span_index].source_lease.it;
            ++src_it->lease_count;
            ++core_->active_source_leases;
            source_lease = lazy_image_detail::SourceRefLease(core_, src_it);

            ++core_->active_encodes;
            core_->stats.active_encodes = core_->active_encodes;
            ++core_->stats.lazy_encodes_started;
            guard.arm(row_bytes);
        }

        // ---- Phase 2: Invoke lazy ViT+projector encoder OUTSIDE mu_ ----
        const size_t expected_floats = row_bytes / sizeof(float);
        auto encoded_vec = std::make_shared<std::vector<float>>();
        bool enc_ok = false;
        try {
            if (alloc_fn) alloc_fn("encode_buffer_alloc");
            if (core_->cancel_all.load(std::memory_order_acquire)) {
                std::lock_guard<std::mutex> lk(core_->mu);
                ++core_->stats.lazy_encodes_cancelled;
                return LazyImageStatus::Cancelled;
            }
            enc_ok = encoder_fn(id, source_lease.span(), *encoded_vec);
        } catch (...) {
            threw_exc = true;
            throw;
        }
        source_lease.reset();

        if (core_->cancel_all.load(std::memory_order_acquire)) {
            std::lock_guard<std::mutex> lk(core_->mu);
            ++core_->stats.lazy_encodes_cancelled;
            return LazyImageStatus::Cancelled;
        }
        if (!enc_ok) {
            std::lock_guard<std::mutex> lk(core_->mu);
            ++core_->stats.lazy_encodes_failed;
            return LazyImageStatus::EncodeFailed;
        }
        if (encoded_vec->size() != expected_floats) {
            std::lock_guard<std::mutex> lk(core_->mu);
            ++core_->stats.lazy_encodes_failed;
            return LazyImageStatus::InvalidEncodeOutput;
        }

        std::shared_ptr<const std::vector<float>> const_rows = std::move(encoded_vec);
        pending_node.front().rows = const_rows;

        // ---- Phase 3: Atomic publication + RowLease binding ----
        {
            std::lock_guard<std::mutex> lk(core_->mu);
            if (!owns_snapshot_locked(snap_cache, snap_inst, snap_gen, snap_req_id)) return LazyImageStatus::ForeignSession;
            if (!core_->enabled || core_->stop) return LazyImageStatus::Disabled;
            if (core_->cancel_all.load(std::memory_order_acquire)) {
                ++core_->stats.lazy_encodes_cancelled;
                return LazyImageStatus::Cancelled;
            }
            auto req_it = core_->requests.find(snap_req_id);
            if (req_it == core_->requests.end() || req_it->second->conv_id != conv_id) {
                return LazyImageStatus::RequestClosed;
            }
            auto& req = *req_it->second;
            if (span_index >= req.spans.size()) return LazyImageStatus::InvalidInput;

            auto existing = core_->row_index.find(rk);
            if (existing != core_->row_index.end()) {
                auto lease = std::make_shared<lazy_image_detail::RowLease>(core_, existing->second, existing->second->rows);
                core_->stats.reserved_row_bytes -= row_bytes;
                committed_reservation = true;
                if (existing->second != core_->lru_rows.begin()) {
                    core_->lru_rows.splice(core_->lru_rows.begin(), core_->lru_rows, existing->second);
                }
                if (!req.spans[span_index].pinned) {
                    existing->second->pin_count += 1;
                    req.spans[span_index].pinned = true;
                }
                existing->second->slice_leases += 1;
                core_->active_slice_leases += 1;
                ++core_->stats.lazy_encodes_succeeded;
                out_lease = std::move(lease);
                encoded_now = true;
                return LazyImageStatus::Ok;
            }

            // Preconstruct RowLease and map entry BEFORE noexcept splice!
            auto node_it = pending_node.begin();
            auto lease = std::make_shared<lazy_image_detail::RowLease>(core_, node_it, node_it->rows);
            auto [idx_it, inserted] = core_->row_index.emplace(rk, node_it);
            (void)idx_it;
            if (!inserted) return LazyImageStatus::EncodeFailed;

            // Purely noexcept publication via std::list::splice!
            core_->lru_rows.splice(core_->lru_rows.begin(), pending_node);
            core_->stats.reserved_row_bytes -= row_bytes;
            core_->stats.resident_row_bytes += row_bytes;
            core_->stats.peak_resident_row_bytes =
                std::max(core_->stats.peak_resident_row_bytes, core_->stats.resident_row_bytes);
            committed_reservation = true;

            if (!req.spans[span_index].pinned) {
                core_->lru_rows.front().pin_count += 1;
                req.spans[span_index].pinned = true;
            }
            core_->lru_rows.front().slice_leases += 1;
            core_->active_slice_leases += 1;
            ++core_->stats.lazy_encodes_succeeded;
            out_lease = std::move(lease);
            encoded_now = true;
            return LazyImageStatus::Ok;
        }
    }

    std::shared_ptr<lazy_image_detail::CacheCore> core_;
};

} // namespace b70
