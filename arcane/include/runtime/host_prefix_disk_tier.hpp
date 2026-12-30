#pragma once
// runtime/host_prefix_disk_tier.hpp — Strictly opt-in (default-OFF), bounded CPU-first disk spill tier
// for HostPrefixCache (#660). Pure C++20, zero SYCL/GPU dependencies, zero change to HostPrefixCache defaults.
//
// Invariants enforced by construction (preventing xe-serve #546 114 GiB RSS OOM & 120% idle CPU churn):
//   1. Strictly opt-in: disabled by default; spawns 0 threads and creates 0 files until explicitly enabled.
//   2. Dedup, quota, overflow-checked exact byte arithmetic, and reservation run BEFORE any flattening,
//      staging allocation, or file I/O.
//   3. Single bounded staging lease at a time (active_staging_leases <= 1, staging_bytes <= max_staging_bytes);
//      COW logical snapshots stream chunk-by-chunk directly from shared blocks without full-snapshot flattening.
//   4. Per-chunk + metadata XXH64 checksums (via b70::ram_integrity::xxh64) verified on every restore.
//   5. Cancellation & live-request pause checkpoints between items and chunks, with RAII rollback of byte
//      reservations, staging leases, and process-local .tmp.<pid>.* files on every failure or cancellation.
//   6. Event-driven sleeping background worker (std::condition_variable wait, zero polling / zero idle spin
//      when full or unchanged), pausing immediately on LiveRequestGuard arrival.
//   7. Superseded-ancestor pruning protects active readers, explicit protected prefixes, hot shared prefixes
//      (hit_count >= ancestor_prune_min_hits), and divergent branch points.

#include "platform.hpp"
#include "ram_integrity.hpp"
#include "xe2_host_cache.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <list>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

namespace b70 {

namespace disk_tier_detail {

inline constexpr uint64_t kFileMagic = 0x3036364330374241ull;   // "AB70C660" LE
inline constexpr uint64_t kFooterMagic = 0x444E453036364241ull; // "AB660END" LE
inline constexpr uint32_t kFormatVersion = 1u;
inline constexpr size_t kHeaderBytes = 104u;
inline constexpr size_t kFooterBytes = 16u;
inline constexpr uint64_t kMetaSeed = 0x660A11CE5EED0001ull;
inline constexpr uint64_t kChunkSeed = 0x660C40A55EED0002ull;
inline constexpr uint64_t kDigestSeed = 0x660D16E55EED0003ull;
inline constexpr uint64_t kTokenSeed = 0x66070CE45EED0004ull;

inline uint64_t current_pid() noexcept {
#ifdef _WIN32
    return static_cast<uint64_t>(::_getpid());
#else
    return static_cast<uint64_t>(::getpid());
#endif
}

inline bool checked_add(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    if (a > std::numeric_limits<uint64_t>::max() - b) return false;
    out = a + b;
    return true;
}

inline bool checked_mul(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) return false;
    out = a * b;
    return true;
}

inline void put_u32_le(uint8_t* dst, uint32_t v) noexcept {
    dst[0] = static_cast<uint8_t>(v & 0xFFu);
    dst[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    dst[2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
    dst[3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
}

inline void put_i32_le(uint8_t* dst, int32_t v) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    put_u32_le(dst, u);
}

inline void put_u64_le(uint8_t* dst, uint64_t v) noexcept {
    for (size_t i = 0; i < 8; ++i) dst[i] = static_cast<uint8_t>((v >> (8u * i)) & 0xFFu);
}

inline uint32_t get_u32_le(const uint8_t* src) noexcept {
    return uint32_t(src[0]) | (uint32_t(src[1]) << 8) | (uint32_t(src[2]) << 16) | (uint32_t(src[3]) << 24);
}

inline int32_t get_i32_le(const uint8_t* src) noexcept {
    const uint32_t u = get_u32_le(src);
    int32_t v = 0;
    std::memcpy(&v, &u, sizeof(v));
    return v;
}

inline uint64_t get_u64_le(const uint8_t* src) noexcept {
    uint64_t v = 0;
    for (size_t i = 0; i < 8; ++i) v |= (uint64_t(src[i]) << (8u * i));
    return v;
}

inline uint32_t pack_key_bits(const HostCacheKey& k) noexcept {
    uint32_t bits = 0;
    if (k.q8_kv) bits |= (1u << 0);
    if (k.has_df2) bits |= (1u << 1);
    if (k.has_mtp) bits |= (1u << 2);
    if (k.esimd_hc_up) bits |= (1u << 3);
    if (k.xebit4_int8) bits |= (1u << 4);
    if (k.bf16_wire) bits |= (1u << 5);
    return bits;
}

inline void unpack_key_bits(uint32_t bits, HostCacheKey& k) noexcept {
    k.q8_kv = (bits & (1u << 0)) != 0;
    k.has_df2 = (bits & (1u << 1)) != 0;
    k.has_mtp = (bits & (1u << 2)) != 0;
    k.esimd_hc_up = (bits & (1u << 3)) != 0;
    k.xebit4_int8 = (bits & (1u << 4)) != 0;
    k.bf16_wire = (bits & (1u << 5)) != 0;
}

inline uint64_t hash_tokens(const int32_t* tokens, size_t n) noexcept {
    if (!tokens || n == 0) return b70::ram_integrity::xxh64(nullptr, 0, kTokenSeed);
    return b70::ram_integrity::xxh64(tokens, n * sizeof(int32_t), kTokenSeed);
}

inline bool is_strict_prefix(const std::vector<int32_t>& a, const std::vector<int32_t>& b) noexcept {
    return a.size() < b.size() && std::equal(a.begin(), a.end(), b.begin());
}

inline bool is_prefix_of(const std::vector<int32_t>& a, const int32_t* tokens, size_t n) noexcept {
    return a.size() <= n && std::equal(a.begin(), a.end(), tokens);
}

inline bool write_all(std::ofstream& out, const void* data, size_t len) {
    if (len == 0) return true;
    out.write(static_cast<const char*>(data), static_cast<std::streamsize>(len));
    return static_cast<bool>(out);
}

inline bool read_all(std::ifstream& in, void* data, size_t len) {
    if (len == 0) return true;
    in.read(static_cast<char*>(data), static_cast<std::streamsize>(len));
    return static_cast<bool>(in) && static_cast<size_t>(in.gcount()) == len;
}

} // namespace disk_tier_detail

// Read-only COW block slice: multiple long logical snapshots can share the same base blocks
// without flattening them into contiguous RAM.
struct CowChunk {
    std::shared_ptr<const std::vector<uint8_t>> buffer;
    size_t offset = 0;
    size_t length = 0;

    bool valid() const noexcept {
        if (length == 0) return true;
        if (!buffer) return false;
        return offset <= buffer->size() && length <= (buffer->size() - offset);
    }

    const uint8_t* data() const noexcept {
        return (buffer && length > 0) ? (buffer->data() + offset) : nullptr;
    }
};

struct CowRankBlob {
    std::vector<CowChunk> chunks;

    bool checked_total_bytes(uint64_t& out) const noexcept {
        uint64_t total = 0;
        for (const auto& c : chunks) {
            if (!c.valid()) return false;
            if (!disk_tier_detail::checked_add(total, static_cast<uint64_t>(c.length), total)) return false;
        }
        out = total;
        return true;
    }
};

struct CowSnapshotRef {
    HostCacheKey key{};
    std::vector<int32_t> tokens;
    int32_t next_tok = -1;
    int df2_valid_from = 0;
    int df2_ring_lo = 0;
    int df2_ring_hi = 0;
    std::vector<CowRankBlob> ranks;
    bool explicit_protected = false;
    size_t protected_prefix_len = 0;
};

// Convenience bridge from a RAM HostCacheEntry to a COW snapshot reference.
inline CowSnapshotRef make_cow_snapshot_from_entry(const HostCacheEntry& entry,
                                                   bool explicit_protected = false,
                                                   size_t protected_prefix_len = 0) {
    CowSnapshotRef ref{};
    ref.key = entry.key;
    ref.tokens = entry.tokens;
    ref.next_tok = entry.next_tok;
    ref.df2_valid_from = entry.df2_valid_from;
    ref.df2_ring_lo = entry.df2_ring_lo;
    ref.df2_ring_hi = entry.df2_ring_hi;
    ref.explicit_protected = explicit_protected;
    ref.protected_prefix_len = protected_prefix_len;
    ref.ranks.reserve(entry.rank_blobs.size());
    for (const auto& blob : entry.rank_blobs) {
        CowRankBlob rb{};
        if (blob.count > 0 && blob.data()) {
            auto shared = std::make_shared<std::vector<uint8_t>>(blob.data(), blob.data() + blob.count);
            rb.chunks.push_back(CowChunk{std::move(shared), 0, blob.count});
        }
        ref.ranks.push_back(std::move(rb));
    }
    return ref;
}

struct HostPrefixDiskTierConfig {
    bool enabled = false;               // STRICTLY OPT-IN (default OFF)
    std::filesystem::path dir;          // Must be non-empty when enabled
    uint64_t max_disk_bytes = 0;        // Hard on-disk budget (committed + reserved <= max_disk_bytes)
    size_t max_staging_bytes = 0;       // Hard transient staging RAM budget per single lease
    size_t chunk_bytes = 64u * 1024u;   // Streaming chunk size for I/O, checksums, and cancel checkpoints
    size_t min_tokens = 16;
    size_t max_entries = 0;             // 0 = bounded by max_disk_bytes only
    size_t max_queue_depth = 128;       // Bounded background spill queue
    uint64_t ancestor_prune_min_hits = 2; // Hot shared prefixes with hits >= threshold survive ancestor pruning
    bool start_background_worker = true;
};

struct HostPrefixDiskTierEnvResult {
    HostPrefixDiskTierConfig config{};
    bool invalid_flag = false;
    std::string raw_flag;
    bool invalid_mb = false;
    std::string raw_mb;
    bool invalid_staging_mb = false;
    std::string raw_staging_mb;
};

// Pure opt-in env parser: NEVER enables disk tier unless B70_HOST_CACHE_DISK is explicitly 1/true/on,
// B70_HOST_CACHE_DISK_DIR is set, and B70_HOST_CACHE_DISK_MB > 0.
inline HostPrefixDiskTierEnvResult parse_host_prefix_disk_tier_env() {
    HostPrefixDiskTierEnvResult res{};
    const char* raw_on = std::getenv("B70_HOST_CACHE_DISK");
    if (!raw_on || !*raw_on) return res;

    std::string flag(raw_on);
    for (char& c : flag) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    res.raw_flag = flag;
    if (flag == "0" || flag == "false" || flag == "off") return res;
    if (flag != "1" && flag != "true" && flag != "on") {
        res.invalid_flag = true;
        return res;
    }

    const char* raw_dir = std::getenv("B70_HOST_CACHE_DISK_DIR");
    if (!raw_dir || !*raw_dir) return res;

    long long disk_mb = 0;
    if (const char* mb_raw = std::getenv("B70_HOST_CACHE_DISK_MB"); mb_raw && *mb_raw) {
        errno = 0;
        char* end = nullptr;
        const long long parsed = std::strtoll(mb_raw, &end, 10);
        if (errno == 0 && end != mb_raw && *end == '\0' && parsed > 0) {
            disk_mb = parsed;
        } else {
            res.invalid_mb = true;
            res.raw_mb = mb_raw;
            return res;
        }
    } else {
        return res;
    }

    long long staging_mb = 4;
    if (const char* st_raw = std::getenv("B70_HOST_CACHE_DISK_STAGING_MB"); st_raw && *st_raw) {
        errno = 0;
        char* end = nullptr;
        const long long parsed = std::strtoll(st_raw, &end, 10);
        if (errno == 0 && end != st_raw && *end == '\0' && parsed > 0) {
            staging_mb = parsed;
        } else {
            res.invalid_staging_mb = true;
            res.raw_staging_mb = st_raw;
            return res;
        }
    }

    constexpr uint64_t kMiB = uint64_t(1024) * uint64_t(1024);
    uint64_t max_disk = 0;
    uint64_t max_staging = 0;
    if (!disk_tier_detail::checked_mul(static_cast<uint64_t>(disk_mb), kMiB, max_disk)) return res;
    if (!disk_tier_detail::checked_mul(static_cast<uint64_t>(staging_mb), kMiB, max_staging)) return res;
    if (max_staging > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) return res;

    res.config.enabled = true;
    res.config.dir = std::filesystem::path(raw_dir);
    res.config.max_disk_bytes = max_disk;
    res.config.max_staging_bytes = static_cast<size_t>(max_staging);
    return res;
}

struct ExactDiskLayout {
    uint64_t tokens_bytes = 0;
    uint64_t rank_sizes_bytes = 0;
    uint64_t payload_bytes = 0;
    uint64_t chunk_size = 0;
    uint64_t chunk_digest_count = 0;
    uint64_t digests_bytes = 0;
    uint64_t total_file_bytes = 0;
    uint64_t stream_buf_bytes = 0;
    uint64_t staging_budget_bytes = 0;
};

// Pure checked byte-size calculation: runs BEFORE any allocation, flattening, or I/O.
inline std::optional<ExactDiskLayout> compute_exact_disk_layout(size_t token_count,
                                                                const std::vector<uint64_t>& rank_sizes,
                                                                size_t desired_chunk_bytes,
                                                                size_t max_staging_bytes) noexcept {
    using namespace disk_tier_detail;
    if (token_count == 0 || max_staging_bytes == 0 || desired_chunk_bytes == 0) return std::nullopt;

    ExactDiskLayout l{};
    if (!checked_mul(static_cast<uint64_t>(token_count), sizeof(int32_t), l.tokens_bytes)) return std::nullopt;
    if (!checked_mul(static_cast<uint64_t>(rank_sizes.size()), sizeof(uint64_t), l.rank_sizes_bytes)) return std::nullopt;

    uint64_t payload = 0;
    for (uint64_t rb : rank_sizes) {
        if (!checked_add(payload, rb, payload)) return std::nullopt;
    }
    if (payload == 0) return std::nullopt;
    l.payload_bytes = payload;

    // Metadata + header + footer overhead inside the transient staging budget.
    uint64_t fixed_meta = 0;
    if (!checked_add(kHeaderBytes, l.tokens_bytes, fixed_meta)) return std::nullopt;
    if (!checked_add(fixed_meta, l.rank_sizes_bytes, fixed_meta)) return std::nullopt;
    if (!checked_add(fixed_meta, kFooterBytes, fixed_meta)) return std::nullopt;
    if (fixed_meta >= static_cast<uint64_t>(max_staging_bytes)) return std::nullopt;

    const uint64_t avail_for_stream_and_digests = static_cast<uint64_t>(max_staging_bytes) - fixed_meta;
    uint64_t chunk_sz = std::min<uint64_t>(static_cast<uint64_t>(desired_chunk_bytes), avail_for_stream_and_digests);
    if (chunk_sz == 0) return std::nullopt;

    // Shrink chunk_sz if needed so stream_buf + chunk_digests fits strictly within max_staging_bytes.
    for (int iter = 0; iter < 4; ++iter) {
        const uint64_t n_chunks = payload / chunk_sz + ((payload % chunk_sz) != 0 ? 1u : 0u);
        uint64_t dig_bytes = 0;
        if (!checked_mul(n_chunks, sizeof(uint64_t), dig_bytes)) return std::nullopt;
        if (dig_bytes >= avail_for_stream_and_digests) return std::nullopt;
        const uint64_t max_stream = avail_for_stream_and_digests - dig_bytes;
        if (chunk_sz <= max_stream) {
            l.chunk_size = chunk_sz;
            l.chunk_digest_count = n_chunks;
            l.digests_bytes = dig_bytes;
            l.stream_buf_bytes = std::min<uint64_t>(chunk_sz, payload);
            break;
        }
        chunk_sz = max_stream;
        if (chunk_sz == 0) return std::nullopt;
    }
    if (l.chunk_size == 0) return std::nullopt;

    uint64_t total = fixed_meta;
    if (!checked_add(total, l.payload_bytes, total)) return std::nullopt;
    if (!checked_add(total, l.digests_bytes, total)) return std::nullopt;
    l.total_file_bytes = total;

    uint64_t staging = fixed_meta;
    if (!checked_add(staging, l.digests_bytes, staging)) return std::nullopt;
    if (!checked_add(staging, l.stream_buf_bytes, staging)) return std::nullopt;
    if (staging > static_cast<uint64_t>(max_staging_bytes)) return std::nullopt;
    l.staging_budget_bytes = staging;
    return l;
}

enum class DiskTierSpillStatus {
    Disabled,
    InvalidInput,
    DuplicateSkipped,
    OversizeSkipped,
    QuotaFullSkipped,
    QueueFullSkipped,
    PausedForLiveRequest,
    Cancelled,
    IoError,
    Committed,
    Queued,
};

enum class DiskTierRestoreStatus {
    Disabled,
    Miss,
    Corrupt,
    IoError,
    Ok,
};

struct DiskTierRestoreResult {
    DiskTierRestoreStatus status = DiskTierRestoreStatus::Miss;
    std::optional<HostCacheEntry> entry;
};

struct DiskTierStats {
    uint64_t spills_committed = 0;
    uint64_t spills_dedup_skipped = 0;
    uint64_t spills_oversize_skipped = 0;
    uint64_t spills_quota_skipped = 0;
    uint64_t spills_queue_skipped = 0;
    uint64_t spills_paused_live = 0;
    uint64_t spills_cancelled = 0;
    uint64_t spills_io_error = 0;
    uint64_t rollbacks = 0;
    uint64_t evictions = 0;
    uint64_t ancestors_pruned = 0;
    uint64_t protected_skips = 0;
    uint64_t restores_succeeded = 0;
    uint64_t restores_missed = 0;
    uint64_t restores_corrupt = 0;
    uint64_t payload_bytes_read = 0;
    uint64_t worker_wakeups = 0;
    uint64_t worker_noop_wakes = 0;
    uint64_t committed_disk_bytes = 0;
    uint64_t reserved_disk_bytes = 0;
    size_t current_staging_bytes = 0;
    size_t peak_staging_bytes = 0;
    size_t active_staging_leases = 0;
    size_t peak_staging_leases = 0;
    size_t entry_count = 0;
    size_t queued_count = 0;
};

// Fault-injection callback for deterministic CPU stress testing.
// Return false to inject a failure before chunk `chunk_index` (or finalize when chunk_index == SIZE_MAX).
using DiskTierFaultInjector = std::function<bool(size_t chunk_index, const std::filesystem::path& tmp_path)>;

class HostPrefixDiskTier {
public:
    class LiveRequestGuard {
    public:
        explicit LiveRequestGuard(HostPrefixDiskTier& tier) noexcept : tier_(&tier) {
            tier_->begin_live_request();
        }
        ~LiveRequestGuard() {
            if (tier_) tier_->end_live_request();
        }
        LiveRequestGuard(const LiveRequestGuard&) = delete;
        LiveRequestGuard& operator=(const LiveRequestGuard&) = delete;
        LiveRequestGuard(LiveRequestGuard&& other) noexcept : tier_(std::exchange(other.tier_, nullptr)) {}
        LiveRequestGuard& operator=(LiveRequestGuard&& other) noexcept {
            if (this != &other) {
                if (tier_) tier_->end_live_request();
                tier_ = std::exchange(other.tier_, nullptr);
            }
            return *this;
        }

    private:
        HostPrefixDiskTier* tier_ = nullptr;
    };

    HostPrefixDiskTier() = default;

    explicit HostPrefixDiskTier(const HostPrefixDiskTierConfig& cfg) {
        configure(cfg);
    }

    ~HostPrefixDiskTier() {
        shutdown();
    }

    HostPrefixDiskTier(const HostPrefixDiskTier&) = delete;
    HostPrefixDiskTier& operator=(const HostPrefixDiskTier&) = delete;

    bool configure(const HostPrefixDiskTierConfig& cfg) {
        shutdown();
        std::lock_guard<std::mutex> lk(mu_);
        config_ = cfg;
        config_.min_tokens = std::max<size_t>(1, config_.min_tokens);
        config_.chunk_bytes = std::max<size_t>(4096, config_.chunk_bytes);
        config_.max_queue_depth = std::max<size_t>(1, config_.max_queue_depth);
        enabled_ = cfg.enabled && !cfg.dir.empty() && cfg.max_disk_bytes > 0 && cfg.max_staging_bytes > 0;
        if (!enabled_) return false;

        std::error_code ec;
        std::filesystem::create_directories(config_.dir, ec);
        if (ec) {
            enabled_ = false;
            return false;
        }
        pid_ = disk_tier_detail::current_pid();
        tmp_prefix_ = ".tmp." + std::to_string(pid_) + ".";
        cleanup_process_temps_locked();
        stop_ = false;
        cancel_all_.store(false, std::memory_order_release);
        if (config_.start_background_worker) {
            worker_ = std::thread([this] { worker_loop(); });
        }
        return true;
    }

    void shutdown() noexcept {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            cancel_all_.store(true, std::memory_order_release);
            work_queue_.clear();
        }
        cv_.notify_all();
        idle_cv_.notify_all();
        if (worker_.joinable()) worker_.join();
        std::lock_guard<std::mutex> lk(mu_);
        cleanup_process_temps_locked();
        enabled_ = false;
    }

    bool enabled() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return enabled_;
    }

    const HostPrefixDiskTierConfig& config() const noexcept { return config_; }

    void set_fault_injector(DiskTierFaultInjector fn) {
        std::lock_guard<std::mutex> lk(mu_);
        fault_injector_ = std::move(fn);
    }

    void request_cancel_pending() noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        cancel_all_.store(true, std::memory_order_release);
        const size_t dropped = work_queue_.size();
        work_queue_.clear();
        stats_.spills_cancelled += dropped;
        idle_cv_.notify_all();
    }

    void clear_cancel() noexcept {
        cancel_all_.store(false, std::memory_order_release);
    }

    void begin_live_request() noexcept {
        live_requests_.fetch_add(1, std::memory_order_acq_rel);
    }

    void end_live_request() noexcept {
        const uint32_t prev = live_requests_.fetch_sub(1, std::memory_order_acq_rel);
        if (prev == 1) {
            std::lock_guard<std::mutex> lk(mu_);
            if (!work_queue_.empty()) cv_.notify_one();
        }
    }

    uint32_t active_live_requests() const noexcept {
        return live_requests_.load(std::memory_order_acquire);
    }

    // Synchronous spill (respects exact same dedup/quota/reservation/single-lease/checksum/rollback contract).
    DiskTierSpillStatus spill_sync(const CowSnapshotRef& snap) {
        return spill_item_internal(snap, /*from_worker=*/false);
    }

    // Asynchronous enqueue to event-driven background worker.
    // Performs fast pre-checks (enabled, queue bound, min_tokens, dedup, oversize) BEFORE queuing.
    DiskTierSpillStatus enqueue_spill(CowSnapshotRef snap) {
        std::lock_guard<std::mutex> lk(mu_);
        if (!enabled_) return DiskTierSpillStatus::Disabled;
        if (snap.tokens.size() < config_.min_tokens) return DiskTierSpillStatus::InvalidInput;

        std::vector<uint64_t> rank_sizes;
        if (!extract_rank_sizes(snap, rank_sizes)) return DiskTierSpillStatus::InvalidInput;

        const uint64_t thash = disk_tier_detail::hash_tokens(snap.tokens.data(), snap.tokens.size());
        if (is_exact_duplicate_locked(snap.key, thash, snap.tokens, snap.next_tok)) {
            ++stats_.spills_dedup_skipped;
            return DiskTierSpillStatus::DuplicateSkipped;
        }
        for (const auto& q : work_queue_) {
            if (q.key == snap.key && q.tokens == snap.tokens &&
                (snap.next_tok < 0 || q.next_tok == snap.next_tok)) {
                ++stats_.spills_dedup_skipped;
                return DiskTierSpillStatus::DuplicateSkipped;
            }
        }
        const auto layout = compute_exact_disk_layout(
            snap.tokens.size(), rank_sizes, config_.chunk_bytes, config_.max_staging_bytes);
        if (!layout.has_value() || layout->total_file_bytes > config_.max_disk_bytes) {
            ++stats_.spills_oversize_skipped;
            return DiskTierSpillStatus::OversizeSkipped;
        }
        if (work_queue_.size() >= config_.max_queue_depth) {
            ++stats_.spills_queue_skipped;
            return DiskTierSpillStatus::QueueFullSkipped;
        }
        work_queue_.push_back(std::move(snap));
        if (live_requests_.load(std::memory_order_acquire) == 0) {
            cv_.notify_one();
        }
        return DiskTierSpillStatus::Queued;
    }

    // Waits until the background worker has drained the queue (or paused for live requests).
    bool wait_until_idle(std::chrono::milliseconds timeout = std::chrono::milliseconds(10000)) {
        std::unique_lock<std::mutex> lk(mu_);
        return idle_cv_.wait_for(lk, timeout, [&] {
            return !worker_busy_ &&
                   (work_queue_.empty() || live_requests_.load(std::memory_order_acquire) > 0 || stop_);
        });
    }

    // Restores the longest matching prefix from disk with full header + per-chunk XXH64 verification.
    DiskTierRestoreResult restore_longest_prefix(const HostCacheKey& key,
                                                 const int32_t* tokens,
                                                 size_t n,
                                                 bool touch = true,
                                                 bool allow_exact_without_next = false) {
        DiskTierRestoreResult res{};
        uint64_t rec_id = 0;
        std::filesystem::path fpath;
        uint64_t expected_file_bytes = 0;
        std::vector<int32_t> expected_tokens;

        {
            std::lock_guard<std::mutex> lk(mu_);
            if (!enabled_) {
                res.status = DiskTierRestoreStatus::Disabled;
                return res;
            }
            if (!tokens || n == 0) {
                ++stats_.restores_missed;
                res.status = DiskTierRestoreStatus::Miss;
                return res;
            }
            auto best_it = records_.end();
            size_t best_len = 0;
            for (auto it = records_.begin(); it != records_.end(); ++it) {
                const size_t len = it->tokens.size();
                if (len <= best_len || len > n) continue;
                if (len == n && it->next_tok < 0 && !allow_exact_without_next) continue;
                if (!(it->key == key)) continue;
                if (disk_tier_detail::is_prefix_of(it->tokens, tokens, n)) {
                    best_it = it;
                    best_len = len;
                }
            }
            if (best_it == records_.end()) {
                ++stats_.restores_missed;
                res.status = DiskTierRestoreStatus::Miss;
                return res;
            }
            // Record divergent branch continuation even on lookup queries.
            if (best_it->tokens.size() < n) {
                observe_continuation_locked(*best_it, tokens[best_it->tokens.size()]);
            }
            best_it->active_readers += 1;
            rec_id = best_it->id;
            fpath = best_it->file_path;
            expected_file_bytes = best_it->file_bytes;
            expected_tokens = best_it->tokens;
        }

        HostCacheEntry restored{};
        const DiskTierRestoreStatus read_st = read_and_verify_file(
            fpath, key, expected_tokens, expected_file_bytes, restored);

        {
            std::lock_guard<std::mutex> lk(mu_);
            auto it = std::find_if(records_.begin(), records_.end(),
                                   [&](const DiskRecord& r) { return r.id == rec_id; });
            if (it != records_.end()) {
                if (it->active_readers > 0) --it->active_readers;
                if (read_st == DiskTierRestoreStatus::Ok) {
                    it->hit_count += 1;
                    if (touch && it != records_.begin()) records_.splice(records_.begin(), records_, it);
                    ++stats_.restores_succeeded;
                } else {
                    if (read_st == DiskTierRestoreStatus::Corrupt) ++stats_.restores_corrupt;
                    else ++stats_.restores_missed;
                    if (it->active_readers == 0) {
                        std::error_code ec;
                        std::filesystem::remove(it->file_path, ec);
                        stats_.committed_disk_bytes -= it->file_bytes;
                        records_.erase(it);
                    }
                }
            }
        }

        res.status = read_st;
        if (read_st == DiskTierRestoreStatus::Ok) res.entry = std::move(restored);
        return res;
    }

    // Lookup metadata presence (for testing pruning / branch / hot-prefix retention without mutating hits).
    bool contains_exact(const HostCacheKey& key, const std::vector<int32_t>& tokens) const {
        std::lock_guard<std::mutex> lk(mu_);
        const uint64_t th = disk_tier_detail::hash_tokens(tokens.data(), tokens.size());
        for (const auto& r : records_) {
            if (r.key == key && r.tokens_hash == th && r.tokens == tokens) return true;
        }
        return false;
    }

    // Return file path of an exact resident record (for tamper testing).
    std::optional<std::filesystem::path> file_path_for(const HostCacheKey& key,
                                                       const std::vector<int32_t>& tokens) const {
        std::lock_guard<std::mutex> lk(mu_);
        const uint64_t th = disk_tier_detail::hash_tokens(tokens.data(), tokens.size());
        for (const auto& r : records_) {
            if (r.key == key && r.tokens_hash == th && r.tokens == tokens) return r.file_path;
        }
        return std::nullopt;
    }

    // Unlink all persisted blobs owned by this tier and clear index (preserves stats).
    void clear_entries() {
        std::lock_guard<std::mutex> lk(mu_);
        for (auto it = records_.begin(); it != records_.end(); ) {
            if (it->active_readers == 0) {
                std::error_code ec;
                std::filesystem::remove(it->file_path, ec);
                stats_.committed_disk_bytes -= it->file_bytes;
                it = records_.erase(it);
            } else {
                ++it;
            }
        }
        cleanup_process_temps_locked();
    }

    DiskTierStats stats() const {
        std::lock_guard<std::mutex> lk(mu_);
        DiskTierStats s = stats_;
        s.entry_count = records_.size();
        s.queued_count = work_queue_.size();
        return s;
    }

    size_t count_process_temp_files() const {
        std::lock_guard<std::mutex> lk(mu_);
        if (config_.dir.empty() || tmp_prefix_.empty()) return 0;
        std::error_code ec;
        if (!std::filesystem::is_directory(config_.dir, ec)) return 0;
        size_t n = 0;
        for (const auto& ent : std::filesystem::directory_iterator(config_.dir, ec)) {
            if (ec) break;
            const std::string name = ent.path().filename().string();
            if (name.rfind(tmp_prefix_, 0) == 0) ++n;
        }
        return n;
    }

private:
    struct DiskRecord {
        uint64_t id = 0;
        HostCacheKey key{};
        std::vector<int32_t> tokens;
        uint64_t tokens_hash = 0;
        int32_t next_tok = -1;
        uint64_t file_bytes = 0;
        uint64_t payload_bytes = 0;
        std::filesystem::path file_path;
        uint64_t hit_count = 0;
        bool explicit_protected = false;
        bool divergent_branch = false;
        std::optional<int32_t> first_child_token;
        size_t active_readers = 0;
    };

    static bool extract_rank_sizes(const CowSnapshotRef& snap, std::vector<uint64_t>& out) noexcept {
        out.clear();
        out.reserve(snap.ranks.size());
        for (const auto& rb : snap.ranks) {
            uint64_t bytes = 0;
            if (!rb.checked_total_bytes(bytes)) return false;
            out.push_back(bytes);
        }
        return !out.empty();
    }

    bool is_exact_duplicate_locked(const HostCacheKey& key,
                                   uint64_t tokens_hash,
                                   const std::vector<int32_t>& tokens,
                                   int32_t next_tok) noexcept {
        for (auto it = records_.begin(); it != records_.end(); ++it) {
            if (it->tokens_hash == tokens_hash && it->key == key && it->tokens == tokens) {
                if (next_tok >= 0 && it->next_tok != next_tok) {
                    return false; // needs replacement with newly computed next_tok
                }
                if (it != records_.begin()) records_.splice(records_.begin(), records_, it);
                return true;
            }
        }
        return false;
    }

    static void observe_continuation_locked(DiskRecord& rec, int32_t next_token) noexcept {
        if (!rec.first_child_token.has_value()) {
            rec.first_child_token = next_token;
        } else if (*rec.first_child_token != next_token) {
            rec.divergent_branch = true;
        }
    }

    void cleanup_process_temps_locked() noexcept {
        if (config_.dir.empty() || tmp_prefix_.empty()) return;
        std::error_code ec;
        if (!std::filesystem::is_directory(config_.dir, ec)) return;
        for (const auto& ent : std::filesystem::directory_iterator(config_.dir, ec)) {
            if (ec) break;
            const std::string name = ent.path().filename().string();
            if (name.rfind(tmp_prefix_, 0) == 0) {
                std::error_code rm_ec;
                std::filesystem::remove(ent.path(), rm_ec);
            }
        }
    }

    // Evict from LRU tail until `committed + reserved + needed <= max_disk_bytes` (and count < max_entries).
    // Pass 1 evicts cold non-branch unprotected entries; Pass 2 evicts hot/branch entries that are NOT
    // explicit_protected. Entries with active_readers > 0 or explicit_protected are NEVER evicted.
    bool make_room_and_reserve_locked(uint64_t needed_bytes,
                                      const HostCacheKey& incoming_key,
                                      const std::vector<int32_t>& incoming_tokens,
                                      size_t protected_prefix_len) noexcept {
        // Protect a specifically named prefix matching HostPrefixCache::protected_prefix_len.
        if (protected_prefix_len > 0 && protected_prefix_len < incoming_tokens.size()) {
            for (auto& r : records_) {
                if (r.tokens.size() == protected_prefix_len && r.key == incoming_key &&
                    std::equal(r.tokens.begin(), r.tokens.end(), incoming_tokens.begin())) {
                    r.explicit_protected = true;
                    break;
                }
            }
        }

        auto fits = [&]() noexcept -> bool {
            uint64_t used = 0;
            if (!disk_tier_detail::checked_add(stats_.committed_disk_bytes, stats_.reserved_disk_bytes, used)) return false;
            uint64_t total = 0;
            if (!disk_tier_detail::checked_add(used, needed_bytes, total)) return false;
            if (total > config_.max_disk_bytes) return false;
            if (config_.max_entries > 0 && records_.size() >= config_.max_entries) return false;
            return true;
        };

        auto evict_pass = [&](bool allow_hot_or_branch) noexcept {
            while (!fits() && !records_.empty()) {
                bool evicted_one = false;
                for (auto rit = records_.rbegin(); rit != records_.rend(); ++rit) {
                    if (rit->active_readers > 0 || rit->explicit_protected) continue;
                    const bool hot_or_branch =
                        rit->divergent_branch || rit->hit_count >= config_.ancestor_prune_min_hits;
                    if (!allow_hot_or_branch && hot_or_branch) continue;
                    auto fwd = std::next(rit).base();
                    std::error_code ec;
                    std::filesystem::remove(fwd->file_path, ec);
                    stats_.committed_disk_bytes -= fwd->file_bytes;
                    records_.erase(fwd);
                    ++stats_.evictions;
                    evicted_one = true;
                    break;
                }
                if (!evicted_one) break;
            }
        };

        evict_pass(/*allow_hot_or_branch=*/false);
        if (!fits()) evict_pass(/*allow_hot_or_branch=*/true);
        if (!fits()) return false;

        stats_.reserved_disk_bytes += needed_bytes;
        return true;
    }

    // Prune superseded linear ancestors of `committed_id` while protecting active readers, explicit
    // protected prefixes, hot shared prefixes (hit_count >= ancestor_prune_min_hits), and divergent branches.
    void prune_superseded_ancestors_locked(uint64_t committed_id) noexcept {
        auto cit = std::find_if(records_.begin(), records_.end(),
                                [&](const DiskRecord& r) { return r.id == committed_id; });
        if (cit == records_.end()) return;
        const HostCacheKey ckey = cit->key;
        const std::vector<int32_t>& ctoks = cit->tokens;

        // Pass 1: update continuation tracking on all strict-prefix ancestors of C.
        for (auto& r : records_) {
            if (r.id == committed_id || !(r.key == ckey)) continue;
            if (disk_tier_detail::is_strict_prefix(r.tokens, ctoks)) {
                observe_continuation_locked(r, ctoks[r.tokens.size()]);
            }
        }

        // Pass 2: detect live sibling divergence (another resident entry B sharing ancestor A with a different continuation).
        for (auto& a : records_) {
            if (a.id == committed_id || !(a.key == ckey)) continue;
            if (!disk_tier_detail::is_strict_prefix(a.tokens, ctoks)) continue;
            const int32_t c_next = ctoks[a.tokens.size()];
            for (const auto& b : records_) {
                if (b.id == committed_id || b.id == a.id || !(b.key == ckey)) continue;
                if (disk_tier_detail::is_strict_prefix(a.tokens, b.tokens) &&
                    b.tokens[a.tokens.size()] != c_next) {
                    a.divergent_branch = true;
                    break;
                }
            }
        }

        // Pass 3: prune only cold, unprotected, non-branching linear ancestors with zero active readers.
        for (auto it = records_.begin(); it != records_.end(); ) {
            if (it->id == committed_id || !(it->key == ckey) ||
                !disk_tier_detail::is_strict_prefix(it->tokens, ctoks)) {
                ++it;
                continue;
            }
            if (it->active_readers > 0 ||
                it->explicit_protected ||
                it->divergent_branch ||
                it->hit_count >= config_.ancestor_prune_min_hits) {
                ++stats_.protected_skips;
                ++it;
                continue;
            }
            std::error_code ec;
            std::filesystem::remove(it->file_path, ec);
            stats_.committed_disk_bytes -= it->file_bytes;
            it = records_.erase(it);
            ++stats_.ancestors_pruned;
        }
    }

    DiskTierSpillStatus spill_item_internal(const CowSnapshotRef& snap, bool from_worker) {
        std::vector<uint64_t> rank_sizes;
        if (!extract_rank_sizes(snap, rank_sizes)) return DiskTierSpillStatus::InvalidInput;
        const uint64_t tokens_hash = disk_tier_detail::hash_tokens(snap.tokens.data(), snap.tokens.size());

        ExactDiskLayout layout{};
        uint64_t record_id = 0;
        std::filesystem::path tmp_path;
        std::filesystem::path final_path;
        DiskTierFaultInjector fault_fn;

        // ---- Phase 1: Dedup, exact byte check, quota eviction, byte reservation & single staging lease ----
        // ALL run BEFORE allocating any staging buffer or reading/flattening any COW payload bytes.
        {
            std::unique_lock<std::mutex> lk(mu_);
            if (!enabled_) return DiskTierSpillStatus::Disabled;
            if (snap.tokens.size() < config_.min_tokens) return DiskTierSpillStatus::InvalidInput;

            if (from_worker && live_requests_.load(std::memory_order_acquire) > 0) {
                ++stats_.spills_paused_live;
                return DiskTierSpillStatus::PausedForLiveRequest;
            }
            if (cancel_all_.load(std::memory_order_acquire)) {
                ++stats_.spills_cancelled;
                return DiskTierSpillStatus::Cancelled;
            }
            if (is_exact_duplicate_locked(snap.key, tokens_hash, snap.tokens, snap.next_tok)) {
                ++stats_.spills_dedup_skipped;
                return DiskTierSpillStatus::DuplicateSkipped;
            }
            const auto opt_layout = compute_exact_disk_layout(
                snap.tokens.size(), rank_sizes, config_.chunk_bytes, config_.max_staging_bytes);
            if (!opt_layout.has_value() || opt_layout->total_file_bytes > config_.max_disk_bytes) {
                ++stats_.spills_oversize_skipped;
                return DiskTierSpillStatus::OversizeSkipped;
            }
            layout = *opt_layout;

            // Enforce single staging lease at a time.
            lease_cv_.wait(lk, [&] {
                return stats_.active_staging_leases == 0 || stop_ || cancel_all_.load(std::memory_order_acquire);
            });
            if (stop_ || cancel_all_.load(std::memory_order_acquire)) {
                ++stats_.spills_cancelled;
                return DiskTierSpillStatus::Cancelled;
            }
            if (from_worker && live_requests_.load(std::memory_order_acquire) > 0) {
                ++stats_.spills_paused_live;
                return DiskTierSpillStatus::PausedForLiveRequest;
            }
            // Re-check dedup after potential wait.
            if (is_exact_duplicate_locked(snap.key, tokens_hash, snap.tokens, snap.next_tok)) {
                ++stats_.spills_dedup_skipped;
                return DiskTierSpillStatus::DuplicateSkipped;
            }

            // If replacing an existing record with the same (key, tokens) and new next_tok, account for it.
            // Reserve full bytes first (strict ceiling: committed + reserved <= max_disk_bytes even during rewrite).
            if (!make_room_and_reserve_locked(layout.total_file_bytes, snap.key, snap.tokens, snap.protected_prefix_len)) {
                ++stats_.spills_quota_skipped;
                return DiskTierSpillStatus::QuotaFullSkipped;
            }

            stats_.active_staging_leases = 1;
            stats_.peak_staging_leases = std::max(stats_.peak_staging_leases, stats_.active_staging_leases);
            stats_.current_staging_bytes = static_cast<size_t>(layout.staging_budget_bytes);
            stats_.peak_staging_bytes = std::max(stats_.peak_staging_bytes, stats_.current_staging_bytes);

            record_id = ++next_id_;
            const uint64_t tmp_seq = ++tmp_seq_;
            tmp_path = config_.dir / (tmp_prefix_ + std::to_string(tmp_seq) + ".b70c");
            final_path = config_.dir / ("entry_" + std::to_string(record_id) + ".b70c");
            fault_fn = fault_injector_;
        }

        // RAII guard guarantees exact reservation rollback, staging lease release, and .tmp unlink on EVERY exit.
        bool committed = false;
        std::ofstream out;
        struct SpillGuard {
            HostPrefixDiskTier* self;
            std::ofstream* out_ptr;
            const std::filesystem::path* tmp;
            uint64_t reserved;
            bool* committed_flag;
            ~SpillGuard() {
                if (out_ptr && out_ptr->is_open()) out_ptr->close();
                if (!(*committed_flag)) {
                    std::error_code ec;
                    std::filesystem::remove(*tmp, ec);
                }
                {
                    std::lock_guard<std::mutex> lk(self->mu_);
                    if (!(*committed_flag)) {
                        self->stats_.reserved_disk_bytes -= reserved;
                        ++self->stats_.rollbacks;
                    }
                    self->stats_.active_staging_leases = 0;
                    self->stats_.current_staging_bytes = 0;
                }
                self->lease_cv_.notify_one();
            }
        } guard{this, &out, &tmp_path, layout.total_file_bytes, &committed};

        // ---- Phase 2: Bounded chunked streaming serialization (NEVER flattens logical snapshot) ----
        using namespace disk_tier_detail;

        // Build little-endian metadata bytes (header + tokens + rank_sizes) and compute metadata XXH64.
        std::vector<uint8_t> meta_buf(kHeaderBytes + static_cast<size_t>(layout.tokens_bytes) +
                                      static_cast<size_t>(layout.rank_sizes_bytes));
        uint8_t* hdr = meta_buf.data();
        put_u64_le(hdr + 0, kFileMagic);
        put_u32_le(hdr + 8, kFormatVersion);
        put_u32_le(hdr + 12, 0u);
        put_i32_le(hdr + 16, snap.key.quality_mode);
        put_i32_le(hdr + 20, snap.key.moe_top_k);
        put_i32_le(hdr + 24, snap.key.decode_wire_req);
        put_u32_le(hdr + 28, pack_key_bits(snap.key));
        put_i32_le(hdr + 32, snap.next_tok);
        put_i32_le(hdr + 36, snap.df2_valid_from);
        put_i32_le(hdr + 40, snap.df2_ring_lo);
        put_i32_le(hdr + 44, snap.df2_ring_hi);
        put_u64_le(hdr + 48, static_cast<uint64_t>(snap.tokens.size()));
        put_u64_le(hdr + 56, static_cast<uint64_t>(rank_sizes.size()));
        put_u64_le(hdr + 64, layout.chunk_size);
        put_u64_le(hdr + 72, layout.payload_bytes);
        put_u64_le(hdr + 80, layout.total_file_bytes);
        put_u64_le(hdr + 88, layout.chunk_digest_count);
        put_u64_le(hdr + 96, 0ull); // metadata_xxh64 placeholder

        uint8_t* tok_dst = meta_buf.data() + kHeaderBytes;
        for (size_t i = 0; i < snap.tokens.size(); ++i) put_i32_le(tok_dst + i * 4u, snap.tokens[i]);
        uint8_t* rsz_dst = tok_dst + static_cast<size_t>(layout.tokens_bytes);
        for (size_t i = 0; i < rank_sizes.size(); ++i) put_u64_le(rsz_dst + i * 8u, rank_sizes[i]);

        const uint64_t meta_hash = b70::ram_integrity::xxh64(meta_buf.data(), meta_buf.size(), kMetaSeed);
        put_u64_le(hdr + 96, meta_hash);

        out.open(tmp_path, std::ios::binary | std::ios::trunc);
        if (!out) {
            std::lock_guard<std::mutex> lk(mu_);
            ++stats_.spills_io_error;
            return DiskTierSpillStatus::IoError;
        }
        if (!write_all(out, meta_buf.data(), meta_buf.size())) {
            std::lock_guard<std::mutex> lk(mu_);
            ++stats_.spills_io_error;
            return DiskTierSpillStatus::IoError;
        }

        // Stream all COW chunks across all ranks through one single bounded staging buffer.
        std::vector<uint8_t> stream_buf(static_cast<size_t>(layout.stream_buf_bytes));
        std::vector<uint64_t> digests;
        digests.reserve(static_cast<size_t>(layout.chunk_digest_count));

        size_t buf_fill = 0;
        size_t chunk_idx = 0;
        uint64_t bytes_read_this_spill = 0;

        auto flush_chunk = [&]() -> DiskTierSpillStatus {
            if (buf_fill == 0) return DiskTierSpillStatus::Committed;
            if (cancel_all_.load(std::memory_order_acquire)) {
                std::lock_guard<std::mutex> lk(mu_);
                ++stats_.spills_cancelled;
                return DiskTierSpillStatus::Cancelled;
            }
            if (from_worker && live_requests_.load(std::memory_order_acquire) > 0) {
                std::lock_guard<std::mutex> lk(mu_);
                ++stats_.spills_paused_live;
                return DiskTierSpillStatus::PausedForLiveRequest;
            }
            if (fault_fn && !fault_fn(chunk_idx, tmp_path)) {
                std::lock_guard<std::mutex> lk(mu_);
                ++stats_.spills_io_error;
                return DiskTierSpillStatus::IoError;
            }
            const uint64_t d = b70::ram_integrity::xxh64(
                stream_buf.data(), buf_fill, kChunkSeed ^ static_cast<uint64_t>(chunk_idx));
            digests.push_back(d);
            if (!write_all(out, stream_buf.data(), buf_fill)) {
                std::lock_guard<std::mutex> lk(mu_);
                ++stats_.spills_io_error;
                return DiskTierSpillStatus::IoError;
            }
            buf_fill = 0;
            ++chunk_idx;
            return DiskTierSpillStatus::Committed;
        };

        for (const auto& rb : snap.ranks) {
            for (const auto& cow : rb.chunks) {
                size_t rem = cow.length;
                size_t off = 0;
                const uint8_t* src = cow.data();
                while (rem > 0) {
                    const size_t space = stream_buf.size() - buf_fill;
                    const size_t take = std::min(space, rem);
                    std::memcpy(stream_buf.data() + buf_fill, src + off, take);
                    buf_fill += take;
                    off += take;
                    rem -= take;
                    bytes_read_this_spill += take;
                    if (buf_fill == stream_buf.size()) {
                        const auto st = flush_chunk();
                        if (st != DiskTierSpillStatus::Committed) {
                            std::lock_guard<std::mutex> lk(mu_);
                            stats_.payload_bytes_read += bytes_read_this_spill;
                            return st;
                        }
                    }
                }
            }
        }
        if (buf_fill > 0) {
            const auto st = flush_chunk();
            if (st != DiskTierSpillStatus::Committed) {
                std::lock_guard<std::mutex> lk(mu_);
                stats_.payload_bytes_read += bytes_read_this_spill;
                return st;
            }
        }

        if (digests.size() != static_cast<size_t>(layout.chunk_digest_count)) {
            std::lock_guard<std::mutex> lk(mu_);
            stats_.payload_bytes_read += bytes_read_this_spill;
            ++stats_.spills_io_error;
            return DiskTierSpillStatus::IoError;
        }

        // Write little-endian chunk digests + footer.
        std::vector<uint8_t> dig_buf(digests.size() * sizeof(uint64_t));
        for (size_t i = 0; i < digests.size(); ++i) put_u64_le(dig_buf.data() + i * 8u, digests[i]);
        const uint64_t digests_hash = b70::ram_integrity::xxh64(dig_buf.data(), dig_buf.size(), kDigestSeed);

        uint8_t footer[kFooterBytes];
        put_u64_le(footer + 0, digests_hash);
        put_u64_le(footer + 8, kFooterMagic);

        if (!write_all(out, dig_buf.data(), dig_buf.size()) || !write_all(out, footer, kFooterBytes)) {
            std::lock_guard<std::mutex> lk(mu_);
            stats_.payload_bytes_read += bytes_read_this_spill;
            ++stats_.spills_io_error;
            return DiskTierSpillStatus::IoError;
        }
        out.flush();
        if (!out) {
            std::lock_guard<std::mutex> lk(mu_);
            stats_.payload_bytes_read += bytes_read_this_spill;
            ++stats_.spills_io_error;
            return DiskTierSpillStatus::IoError;
        }
        out.close();

        // Final cancellation / live-request / fault checkpoint before atomic publish.
        if (cancel_all_.load(std::memory_order_acquire)) {
            std::lock_guard<std::mutex> lk(mu_);
            stats_.payload_bytes_read += bytes_read_this_spill;
            ++stats_.spills_cancelled;
            return DiskTierSpillStatus::Cancelled;
        }
        if (from_worker && live_requests_.load(std::memory_order_acquire) > 0) {
            std::lock_guard<std::mutex> lk(mu_);
            stats_.payload_bytes_read += bytes_read_this_spill;
            ++stats_.spills_paused_live;
            return DiskTierSpillStatus::PausedForLiveRequest;
        }
        if (fault_fn && !fault_fn(std::numeric_limits<size_t>::max(), tmp_path)) {
            std::lock_guard<std::mutex> lk(mu_);
            stats_.payload_bytes_read += bytes_read_this_spill;
            ++stats_.spills_io_error;
            return DiskTierSpillStatus::IoError;
        }

        std::error_code ren_ec;
        std::filesystem::rename(tmp_path, final_path, ren_ec);
        if (ren_ec) {
            std::lock_guard<std::mutex> lk(mu_);
            stats_.payload_bytes_read += bytes_read_this_spill;
            ++stats_.spills_io_error;
            return DiskTierSpillStatus::IoError;
        }

        // ---- Phase 3: Atomic metadata commit + superseded-ancestor pruning ----
        {
            std::lock_guard<std::mutex> lk(mu_);
            stats_.payload_bytes_read += bytes_read_this_spill;
            stats_.reserved_disk_bytes -= layout.total_file_bytes;
            stats_.committed_disk_bytes += layout.total_file_bytes;
            committed = true;

            // Remove any superseded exact-token entry (e.g. next_tok changed).
            for (auto it = records_.begin(); it != records_.end(); ++it) {
                if (it->tokens_hash == tokens_hash && it->key == snap.key && it->tokens == snap.tokens) {
                    if (it->active_readers == 0) {
                        std::error_code rm_ec;
                        std::filesystem::remove(it->file_path, rm_ec);
                        stats_.committed_disk_bytes -= it->file_bytes;
                        records_.erase(it);
                    }
                    break;
                }
            }

            DiskRecord rec{};
            rec.id = record_id;
            rec.key = snap.key;
            rec.tokens = snap.tokens;
            rec.tokens_hash = tokens_hash;
            rec.next_tok = snap.next_tok;
            rec.file_bytes = layout.total_file_bytes;
            rec.payload_bytes = layout.payload_bytes;
            rec.file_path = final_path;
            rec.explicit_protected = snap.explicit_protected;
            records_.push_front(std::move(rec));
            ++stats_.spills_committed;

            prune_superseded_ancestors_locked(record_id);
        }
        return DiskTierSpillStatus::Committed;
    }

    DiskTierRestoreStatus read_and_verify_file(const std::filesystem::path& fpath,
                                               const HostCacheKey& expected_key,
                                               const std::vector<int32_t>& expected_tokens,
                                               uint64_t expected_file_bytes,
                                               HostCacheEntry& out_entry) const {
        using namespace disk_tier_detail;
        std::error_code sz_ec;
        const uint64_t actual_size = std::filesystem::file_size(fpath, sz_ec);
        if (sz_ec) return DiskTierRestoreStatus::IoError;
        if (actual_size != expected_file_bytes || actual_size < kHeaderBytes + kFooterBytes) {
            return DiskTierRestoreStatus::Corrupt;
        }

        std::ifstream in(fpath, std::ios::binary);
        if (!in) return DiskTierRestoreStatus::IoError;

        uint8_t hdr[kHeaderBytes];
        if (!read_all(in, hdr, kHeaderBytes)) return DiskTierRestoreStatus::Corrupt;

        if (get_u64_le(hdr + 0) != kFileMagic || get_u32_le(hdr + 8) != kFormatVersion) {
            return DiskTierRestoreStatus::Corrupt;
        }

        HostCacheKey fkey{};
        fkey.quality_mode = get_i32_le(hdr + 16);
        fkey.moe_top_k = get_i32_le(hdr + 20);
        fkey.decode_wire_req = get_i32_le(hdr + 24);
        unpack_key_bits(get_u32_le(hdr + 28), fkey);
        if (!(fkey == expected_key)) return DiskTierRestoreStatus::Corrupt;

        const int32_t next_tok = get_i32_le(hdr + 32);
        const int df2_valid_from = get_i32_le(hdr + 36);
        const int df2_ring_lo = get_i32_le(hdr + 40);
        const int df2_ring_hi = get_i32_le(hdr + 44);
        const uint64_t token_count = get_u64_le(hdr + 48);
        const uint64_t rank_count = get_u64_le(hdr + 56);
        const uint64_t chunk_size = get_u64_le(hdr + 64);
        const uint64_t payload_bytes = get_u64_le(hdr + 72);
        const uint64_t total_file_bytes = get_u64_le(hdr + 80);
        const uint64_t chunk_digest_count = get_u64_le(hdr + 88);
        const uint64_t stored_meta_hash = get_u64_le(hdr + 96);

        if (total_file_bytes != actual_size || token_count != expected_tokens.size() ||
            rank_count == 0 || chunk_size == 0 || payload_bytes == 0) {
            return DiskTierRestoreStatus::Corrupt;
        }

        uint64_t tokens_bytes = 0, rank_sizes_bytes = 0, digests_bytes = 0;
        if (!checked_mul(token_count, sizeof(int32_t), tokens_bytes) ||
            !checked_mul(rank_count, sizeof(uint64_t), rank_sizes_bytes) ||
            !checked_mul(chunk_digest_count, sizeof(uint64_t), digests_bytes)) {
            return DiskTierRestoreStatus::Corrupt;
        }
        const uint64_t expected_chunks = payload_bytes / chunk_size + ((payload_bytes % chunk_size) != 0 ? 1u : 0u);
        if (chunk_digest_count != expected_chunks) return DiskTierRestoreStatus::Corrupt;

        uint64_t check_total = kHeaderBytes;
        if (!checked_add(check_total, tokens_bytes, check_total) ||
            !checked_add(check_total, rank_sizes_bytes, check_total) ||
            !checked_add(check_total, payload_bytes, check_total) ||
            !checked_add(check_total, digests_bytes, check_total) ||
            !checked_add(check_total, kFooterBytes, check_total) ||
            check_total != actual_size) {
            return DiskTierRestoreStatus::Corrupt;
        }

        std::vector<uint8_t> meta_buf(kHeaderBytes + static_cast<size_t>(tokens_bytes) +
                                      static_cast<size_t>(rank_sizes_bytes));
        std::memcpy(meta_buf.data(), hdr, kHeaderBytes);
        put_u64_le(meta_buf.data() + 96, 0ull);
        if (!read_all(in, meta_buf.data() + kHeaderBytes,
                      static_cast<size_t>(tokens_bytes + rank_sizes_bytes))) {
            return DiskTierRestoreStatus::Corrupt;
        }
        if (b70::ram_integrity::xxh64(meta_buf.data(), meta_buf.size(), kMetaSeed) != stored_meta_hash) {
            return DiskTierRestoreStatus::Corrupt;
        }

        std::vector<int32_t> toks(static_cast<size_t>(token_count));
        const uint8_t* tok_src = meta_buf.data() + kHeaderBytes;
        for (size_t i = 0; i < toks.size(); ++i) toks[i] = get_i32_le(tok_src + i * 4u);
        if (toks != expected_tokens) return DiskTierRestoreStatus::Corrupt;

        std::vector<uint64_t> rank_sizes(static_cast<size_t>(rank_count));
        const uint8_t* rsz_src = tok_src + static_cast<size_t>(tokens_bytes);
        uint64_t rank_sum = 0;
        for (size_t i = 0; i < rank_sizes.size(); ++i) {
            rank_sizes[i] = get_u64_le(rsz_src + i * 8u);
            if (!checked_add(rank_sum, rank_sizes[i], rank_sum)) return DiskTierRestoreStatus::Corrupt;
        }
        if (rank_sum != payload_bytes) return DiskTierRestoreStatus::Corrupt;

        // Read & verify digest table + footer first so we verify every chunk on the fly while streaming payload.
        const uint64_t payload_offset = kHeaderBytes + tokens_bytes + rank_sizes_bytes;
        const uint64_t digests_offset = payload_offset + payload_bytes;
        in.seekg(static_cast<std::streamoff>(digests_offset), std::ios::beg);
        if (!in) return DiskTierRestoreStatus::Corrupt;

        std::vector<uint8_t> dig_buf(static_cast<size_t>(digests_bytes));
        uint8_t footer[kFooterBytes];
        if (!read_all(in, dig_buf.data(), dig_buf.size()) || !read_all(in, footer, kFooterBytes)) {
            return DiskTierRestoreStatus::Corrupt;
        }
        if (get_u64_le(footer + 8) != kFooterMagic) return DiskTierRestoreStatus::Corrupt;
        if (b70::ram_integrity::xxh64(dig_buf.data(), dig_buf.size(), kDigestSeed) != get_u64_le(footer + 0)) {
            return DiskTierRestoreStatus::Corrupt;
        }

        // Stream payload back in bounded chunk_size reads and verify every chunk's XXH64.
        in.seekg(static_cast<std::streamoff>(payload_offset), std::ios::beg);
        if (!in) return DiskTierRestoreStatus::Corrupt;

        HostCacheEntry entry{};
        entry.key = fkey;
        entry.tokens = std::move(toks);
        entry.next_tok = next_tok;
        entry.df2_valid_from = df2_valid_from;
        entry.df2_ring_lo = df2_ring_lo;
        entry.df2_ring_hi = df2_ring_hi;
        entry.payload_bytes = static_cast<size_t>(payload_bytes);
        entry.rank_blobs.resize(rank_sizes.size());
        for (size_t r = 0; r < rank_sizes.size(); ++r) {
            entry.rank_blobs[r].resize(static_cast<size_t>(rank_sizes[r]));
        }

        std::vector<uint8_t> read_buf(static_cast<size_t>(std::min<uint64_t>(chunk_size, payload_bytes)));
        size_t r_idx = 0;
        size_t r_off = 0;
        uint64_t left = payload_bytes;
        for (size_t c = 0; c < static_cast<size_t>(chunk_digest_count); ++c) {
            const size_t want = static_cast<size_t>(std::min<uint64_t>(read_buf.size(), left));
            if (!read_all(in, read_buf.data(), want)) return DiskTierRestoreStatus::Corrupt;
            const uint64_t actual_hash = b70::ram_integrity::xxh64(
                read_buf.data(), want, kChunkSeed ^ static_cast<uint64_t>(c));
            const uint64_t expected_hash = get_u64_le(dig_buf.data() + c * 8u);
            if (actual_hash != expected_hash) return DiskTierRestoreStatus::Corrupt;

            size_t copy_off = 0;
            while (copy_off < want) {
                while (r_idx < entry.rank_blobs.size() && r_off == entry.rank_blobs[r_idx].count) {
                    ++r_idx;
                    r_off = 0;
                }
                if (r_idx >= entry.rank_blobs.size()) return DiskTierRestoreStatus::Corrupt;
                const size_t take = std::min(want - copy_off, entry.rank_blobs[r_idx].count - r_off);
                std::memcpy(entry.rank_blobs[r_idx].data() + r_off, read_buf.data() + copy_off, take);
                r_off += take;
                copy_off += take;
            }
            left -= want;
        }
        if (left != 0) return DiskTierRestoreStatus::Corrupt;

        out_entry = std::move(entry);
        return DiskTierRestoreStatus::Ok;
    }

    void worker_loop() {
        while (true) {
            CowSnapshotRef item{};
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&] {
                    return stop_ ||
                           (live_requests_.load(std::memory_order_acquire) == 0 && !work_queue_.empty());
                });
                if (stop_) break;
                ++stats_.worker_wakeups;
                if (work_queue_.empty() || live_requests_.load(std::memory_order_acquire) > 0) {
                    ++stats_.worker_noop_wakes;
                    continue;
                }
                item = std::move(work_queue_.front());
                work_queue_.pop_front();
                worker_busy_ = true;
            }

            const DiskTierSpillStatus st = spill_item_internal(item, /*from_worker=*/true);

            {
                std::lock_guard<std::mutex> lk(mu_);
                worker_busy_ = false;
                if (st == DiskTierSpillStatus::PausedForLiveRequest && !stop_) {
                    // Requeue at front; stays asleep until end_live_request() signals cv_.
                    work_queue_.push_front(std::move(item));
                }
                if (work_queue_.empty() || live_requests_.load(std::memory_order_acquire) > 0 || stop_) {
                    idle_cv_.notify_all();
                }
            }
        }
    }

    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::condition_variable idle_cv_;
    std::condition_variable lease_cv_;

    HostPrefixDiskTierConfig config_{};
    bool enabled_ = false;
    bool stop_ = false;
    bool worker_busy_ = false;
    std::atomic<bool> cancel_all_{false};
    std::atomic<uint32_t> live_requests_{0};

    uint64_t pid_ = 0;
    std::string tmp_prefix_;
    uint64_t next_id_ = 0;
    uint64_t tmp_seq_ = 0;

    std::list<DiskRecord> records_;
    std::deque<CowSnapshotRef> work_queue_;
    DiskTierStats stats_{};
    DiskTierFaultInjector fault_injector_;
    std::thread worker_;
};

} // namespace b70
