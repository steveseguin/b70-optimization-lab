#pragma once
// runtime/host_prefix_disk_tier.hpp — Strictly opt-in (default-OFF), bounded CPU-first disk spill tier
// for HostPrefixCache (#660). Pure C++20, zero SYCL/GPU dependencies, zero change to HostPrefixCache defaults.
//
// Invariants enforced by construction (preventing xe-serve #546 114 GiB RSS OOM & 120% idle CPU churn):
//   1. Strictly opt-in: disabled by default; spawns 0 threads and creates 0 files until explicitly enabled.
//   2. Owned unique per-instance scratch namespace: every configured instance owns a unique subdirectory
//      `b70_disktier_<pid>_<instance_id>_<nonce>/` inside `config.dir`, preventing cross-instance collisions
//      and leaving unrelated files in `config.dir` untouched.
//   3. Explicit teardown & reconfigure drain: destructor, shutdown(), and configure() drain all active
//      readers and writers, unlink all owned committed & temp files, remove the owned instance directory,
//      and reset live accounting cleanly (no persistent cross-restart recovery by default).
//   4. Dedup, quota, overflow-checked exact byte arithmetic, and reservation run BEFORE any flattening,
//      staging allocation, or file I/O. Unlink errors are strictly fail-closed: bytes are NEVER subtracted
//      from committed_disk_bytes if fs::remove() fails.
//   5. Single bounded staging lease at a time (active_staging_leases <= 1, staging_bytes <= max_staging_bytes);
//      COW logical snapshots stream chunk-by-chunk directly from shared blocks without full-snapshot flattening.
//   6. Bounded restore memory (`max_restore_bytes` concurrent admission cap) AND caller-expected identity
//      validation (artifact_id, model_id, session_id, rank_count, layout_hash) verified BEFORE allocating or
//      routing restored rank blobs, alongside header + per-chunk + footer XXH64 checksums.
//   7. Event-driven sleeping background worker (std::condition_variable wait, zero polling / zero idle spin
//      when empty, paused, or full & unchanged), pausing immediately on LiveRequestGuard arrival.
//   8. Superseded-ancestor pruning protects active readers, explicit protected prefixes, hot shared prefixes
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
inline constexpr uint32_t kFormatVersion = 2u;                  // v2 adds persisted DiskTierIdentity section
inline constexpr size_t kHeaderBytes = 128u;
inline constexpr size_t kFooterBytes = 16u;
inline constexpr size_t kMaxIdentityFieldBytes = 4096u;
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

inline uint64_t next_instance_id() noexcept {
    static std::atomic<uint64_t> counter{0};
    return counter.fetch_add(1, std::memory_order_relaxed) + 1;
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

// Caller-supplied artifact/model/session/rank identity persisted with every snapshot and validated
// BEFORE allocating or routing restored rank blobs.
struct DiskTierIdentity {
    std::string artifact_id; // e.g. GGUF/safetensors checkpoint digest or canonical artifact path ID
    std::string model_id;    // e.g. model architecture + quant fingerprint
    std::string session_id;  // e.g. server session / graph generation epoch
    uint32_t rank_count = 0; // expected rank count (0 on spill auto-fills from snap.ranks.size())
    uint64_t layout_hash = 0; // optional KV / recurrent-state geometry digest

    bool operator==(const DiskTierIdentity&) const = default;

    bool valid_lengths() const noexcept {
        return artifact_id.size() <= disk_tier_detail::kMaxIdentityFieldBytes &&
               model_id.size() <= disk_tier_detail::kMaxIdentityFieldBytes &&
               session_id.size() <= disk_tier_detail::kMaxIdentityFieldBytes;
    }

    uint64_t serialized_bytes() const noexcept {
        return static_cast<uint64_t>(artifact_id.size()) +
               static_cast<uint64_t>(model_id.size()) +
               static_cast<uint64_t>(session_id.size());
    }
};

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
    DiskTierIdentity identity{};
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
                                                   DiskTierIdentity identity = {},
                                                   bool explicit_protected = false,
                                                   size_t protected_prefix_len = 0) {
    CowSnapshotRef ref{};
    ref.key = entry.key;
    ref.identity = std::move(identity);
    if (ref.identity.rank_count == 0) {
        ref.identity.rank_count = static_cast<uint32_t>(entry.rank_blobs.size());
    }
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
    std::filesystem::path dir;          // Configured root; instance owns unique subdir inside this root
    uint64_t max_disk_bytes = 0;        // Hard on-disk budget (committed + reserved <= max_disk_bytes)
    size_t max_staging_bytes = 0;       // Hard transient staging RAM budget per single lease
    size_t max_restore_bytes = 0;       // Hard concurrent restore RAM admission cap (0 => bounded default)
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
    bool invalid_restore_mb = false;
    std::string raw_restore_mb;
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

    long long restore_mb = std::min<long long>(disk_mb, 64);
    if (const char* rs_raw = std::getenv("B70_HOST_CACHE_DISK_RESTORE_MB"); rs_raw && *rs_raw) {
        errno = 0;
        char* end = nullptr;
        const long long parsed = std::strtoll(rs_raw, &end, 10);
        if (errno == 0 && end != rs_raw && *end == '\0' && parsed > 0) {
            restore_mb = parsed;
        } else {
            res.invalid_restore_mb = true;
            res.raw_restore_mb = rs_raw;
            return res;
        }
    }

    constexpr uint64_t kMiB = uint64_t(1024) * uint64_t(1024);
    uint64_t max_disk = 0;
    uint64_t max_staging = 0;
    uint64_t max_restore = 0;
    if (!disk_tier_detail::checked_mul(static_cast<uint64_t>(disk_mb), kMiB, max_disk)) return res;
    if (!disk_tier_detail::checked_mul(static_cast<uint64_t>(staging_mb), kMiB, max_staging)) return res;
    if (!disk_tier_detail::checked_mul(static_cast<uint64_t>(restore_mb), kMiB, max_restore)) return res;
    if (max_staging > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) return res;
    if (max_restore > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) return res;

    res.config.enabled = true;
    res.config.dir = std::filesystem::path(raw_dir);
    res.config.max_disk_bytes = max_disk;
    res.config.max_staging_bytes = static_cast<size_t>(max_staging);
    res.config.max_restore_bytes = static_cast<size_t>(max_restore);
    return res;
}

struct ExactDiskLayout {
    uint64_t identity_bytes = 0;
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
                                                                size_t max_staging_bytes,
                                                                uint64_t identity_bytes = 0) noexcept {
    using namespace disk_tier_detail;
    if (token_count == 0 || max_staging_bytes == 0 || desired_chunk_bytes == 0) return std::nullopt;
    if (identity_bytes > 3u * kMaxIdentityFieldBytes) return std::nullopt;

    ExactDiskLayout l{};
    l.identity_bytes = identity_bytes;
    if (!checked_mul(static_cast<uint64_t>(token_count), sizeof(int32_t), l.tokens_bytes)) return std::nullopt;
    if (!checked_mul(static_cast<uint64_t>(rank_sizes.size()), sizeof(uint64_t), l.rank_sizes_bytes)) return std::nullopt;

    uint64_t payload = 0;
    for (uint64_t rb : rank_sizes) {
        if (!checked_add(payload, rb, payload)) return std::nullopt;
    }
    if (payload == 0) return std::nullopt;
    l.payload_bytes = payload;

    // Metadata + header + identity + footer overhead inside the transient staging budget.
    uint64_t fixed_meta = 0;
    if (!checked_add(kHeaderBytes, l.identity_bytes, fixed_meta)) return std::nullopt;
    if (!checked_add(fixed_meta, l.tokens_bytes, fixed_meta)) return std::nullopt;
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
    IdentityMismatch,
    RestoreBudgetExceeded,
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
    uint64_t unlink_failures = 0;
    uint64_t restores_succeeded = 0;
    uint64_t restores_missed = 0;
    uint64_t restores_corrupt = 0;
    uint64_t restores_identity_mismatch = 0;
    uint64_t restores_budget_rejected = 0;
    uint64_t payload_bytes_read = 0;
    uint64_t worker_wakeups = 0;
    uint64_t worker_noop_wakes = 0;
    uint64_t worker_exceptions = 0;
    uint64_t committed_disk_bytes = 0;
    uint64_t reserved_disk_bytes = 0;
    size_t current_staging_bytes = 0;
    size_t peak_staging_bytes = 0;
    size_t active_staging_leases = 0;
    size_t peak_staging_leases = 0;
    size_t active_restore_bytes = 0;
    size_t peak_restore_bytes = 0;
    size_t entry_count = 0;
    size_t queued_count = 0;
    size_t retained_temp_count = 0;
};

// Fault-injection callbacks for deterministic CPU stress testing.
// Return false to inject a failure before chunk `chunk_index` (or finalize when chunk_index == SIZE_MAX).
using DiskTierFaultInjector = std::function<bool(size_t chunk_index, const std::filesystem::path& tmp_path)>;
// Return false to simulate an OS unlink failure on `file_path` (for fail-closed quota tests).
using DiskTierUnlinkFaultInjector = std::function<bool(const std::filesystem::path& file_path)>;
// Optional hook invoked during restore read (outside mu_) to synchronize teardown/concurrency stress tests.
using DiskTierRestoreHook = std::function<void(const std::filesystem::path& file_path)>;
// Optional hook invoked at deterministic allocation/boundary checkpoints (may throw e.g. std::bad_alloc).
using DiskTierAllocFaultInjector = std::function<void(const char* site)>;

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

    // Configures or reconfigures this instance. Always drains active readers/writers and removes any
    // previous owned instance directory first. If cleanup of any previously owned file fails, retains
    // failed-file records/accounting and instance_dir_ ownership and refuses reuse/reconfiguration
    // (returning false) until a subsequent shutdown() or configure() cleanup succeeds.
    bool configure(const HostPrefixDiskTierConfig& cfg) {
        if (!shutdown()) return false;
        std::lock_guard<std::mutex> lk(mu_);
        stats_ = DiskTierStats{};
        records_.clear();
        retained_temps_.clear();
        work_queue_.clear();
        fault_injector_ = {};
        unlink_fault_injector_ = {};
        restore_hook_ = {};
        alloc_fault_injector_ = {};
        next_id_ = 0;
        tmp_seq_ = 0;
        evict_epoch_counter_ = 0;
        cleanup_pending_ = false;

        config_ = cfg;
        config_.min_tokens = std::max<size_t>(1, config_.min_tokens);
        config_.chunk_bytes = std::max<size_t>(4096, config_.chunk_bytes);
        config_.max_queue_depth = std::max<size_t>(1, config_.max_queue_depth);
        if (config_.max_restore_bytes == 0 && config_.max_disk_bytes > 0) {
            constexpr uint64_t kDefaultRestoreCap = uint64_t(64) * 1024u * 1024u;
            const uint64_t bounded = std::min<uint64_t>(config_.max_disk_bytes, kDefaultRestoreCap);
            config_.max_restore_bytes = static_cast<size_t>(
                std::min<uint64_t>(bounded, static_cast<uint64_t>(std::numeric_limits<size_t>::max())));
        }
        enabled_ = cfg.enabled && !cfg.dir.empty() && cfg.max_disk_bytes > 0 &&
                   cfg.max_staging_bytes > 0 && config_.max_restore_bytes > 0;
        if (!enabled_) return false;

        std::error_code ec;
        std::filesystem::create_directories(config_.dir, ec);
        if (ec) {
            enabled_ = false;
            return false;
        }

        pid_ = disk_tier_detail::current_pid();
        instance_id_ = disk_tier_detail::next_instance_id();
        tmp_prefix_ = ".tmp." + std::to_string(pid_) + "." + std::to_string(instance_id_) + ".";

        // Atomically claim a unique owned subdirectory under config_.dir.
        const auto now_ns = static_cast<uint64_t>(
            std::chrono::steady_clock::now().time_since_epoch().count());
        bool created_dir = false;
        for (uint64_t attempt = 0; attempt < 64; ++attempt) {
            const uint64_t nonce = now_ns ^ (instance_id_ * 0x9E3779B97F4A7C15ull) ^ (attempt * 0xBF58476D1CE4E5B9ull);
            const std::string sub = "b70_disktier_" + std::to_string(pid_) + "_" +
                                    std::to_string(instance_id_) + "_" + std::to_string(nonce);
            const std::filesystem::path cand = config_.dir / sub;
            std::error_code mk_ec;
            if (std::filesystem::create_directory(cand, mk_ec) && !mk_ec) {
                instance_dir_ = cand;
                created_dir = true;
                break;
            }
        }
        if (!created_dir) {
            enabled_ = false;
            return false;
        }

        stop_ = false;
        cancel_all_.store(false, std::memory_order_release);
        if (config_.start_background_worker) {
            try {
                worker_ = std::thread([this] { worker_loop(); });
            } catch (...) {
                stop_ = true;
                enabled_ = false;
                std::error_code rm_ec;
                std::filesystem::remove(instance_dir_, rm_ec);
                std::error_code ex_ec;
                if (rm_ec || std::filesystem::exists(instance_dir_, ex_ec) || ex_ec) {
                    cleanup_pending_ = true;
                } else {
                    instance_dir_.clear();
                    tmp_prefix_.clear();
                }
                throw;
            }
        }
        return true;
    }

    // Explicit teardown: signals stop, joins background worker, drains ALL active readers & sync writers,
    // and attempts to unlink all owned committed & temp files and remove the owned instance directory.
    // Fail-closed ownership retention: if unlinking any owned file or removing instance_dir_ fails,
    // keeps the failed-file records/accounting and instance_dir_ ownership intact and returns false
    // (refusing new configure() until a subsequent cleanup attempt succeeds; dtor is best-effort).
    bool shutdown() noexcept {
        std::thread to_join;
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            enabled_ = false;
            cancel_all_.store(true, std::memory_order_release);
            work_queue_.clear();
            if (worker_.joinable()) to_join = std::move(worker_);
        }
        cv_.notify_all();
        lease_cv_.notify_all();
        idle_cv_.notify_all();

        if (to_join.joinable()) to_join.join();

        std::unique_lock<std::mutex> lk(mu_);
        drain_cv_.wait(lk, [&] {
            return active_readers_total_ == 0 &&
                   active_sync_writers_ == 0 &&
                   stats_.active_staging_leases == 0 &&
                   !worker_busy_;
        });

        // Unlink every owned committed file; retain failed-file records and committed_disk_bytes fail-closed.
        for (auto it = records_.begin(); it != records_.end(); ) {
            if (unlink_file_locked(it->file_path)) {
                stats_.committed_disk_bytes -= it->file_bytes;
                it = records_.erase(it);
            } else {
                it->unusable = true;
                ++it;
            }
        }

        // Retry unlinking every retained failed temp file; keep reserved_disk_bytes accounted on failure.
        for (auto it = retained_temps_.begin(); it != retained_temps_.end(); ) {
            if (unlink_file_locked(it->file_path)) {
                stats_.reserved_disk_bytes -= it->reserved_bytes;
                it = retained_temps_.erase(it);
            } else {
                ++it;
            }
        }

        const bool extra_temps_clean = cleanup_process_temps_locked();
        stats_.current_staging_bytes = 0;
        stats_.active_staging_leases = 0;
        stats_.active_restore_bytes = 0;

        bool dir_clean = true;
        if (!instance_dir_.empty()) {
            if (records_.empty() && retained_temps_.empty() && extra_temps_clean) {
                std::error_code rm_ec;
                std::filesystem::remove(instance_dir_, rm_ec);
                std::error_code ex_ec;
                if (rm_ec || std::filesystem::exists(instance_dir_, ex_ec) || ex_ec) {
                    dir_clean = false;
                } else {
                    instance_dir_.clear();
                    tmp_prefix_.clear();
                }
            } else {
                dir_clean = false;
            }
        }

        const bool all_clean = records_.empty() && retained_temps_.empty() && extra_temps_clean && dir_clean;
        cleanup_pending_ = !all_clean;
        if (all_clean) {
            stats_.committed_disk_bytes = 0;
            stats_.reserved_disk_bytes = 0;
        }
        return all_clean;
    }

    bool enabled() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return enabled_;
    }

    bool has_pending_cleanup() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return cleanup_pending_ || !records_.empty() || !retained_temps_.empty() ||
               (!enabled_ && !instance_dir_.empty());
    }

    size_t retained_temp_count() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return retained_temps_.size();
    }

    const HostPrefixDiskTierConfig& config() const noexcept { return config_; }

    std::filesystem::path instance_dir() const {
        std::lock_guard<std::mutex> lk(mu_);
        return instance_dir_;
    }

    void set_fault_injector(DiskTierFaultInjector fn) {
        std::lock_guard<std::mutex> lk(mu_);
        fault_injector_ = std::move(fn);
    }

    void set_unlink_fault_injector(DiskTierUnlinkFaultInjector fn) {
        std::lock_guard<std::mutex> lk(mu_);
        unlink_fault_injector_ = std::move(fn);
    }

    void set_restore_hook(DiskTierRestoreHook fn) {
        std::lock_guard<std::mutex> lk(mu_);
        restore_hook_ = std::move(fn);
    }

    void set_allocation_fault_injector(DiskTierAllocFaultInjector fn) {
        std::lock_guard<std::mutex> lk(mu_);
        alloc_fault_injector_ = std::move(fn);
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
            if (!work_queue_.empty() && enabled_ && !stop_) cv_.notify_one();
        }
    }

    uint32_t active_live_requests() const noexcept {
        return live_requests_.load(std::memory_order_acquire);
    }

    // Synchronous spill (respects exact same dedup/quota/reservation/single-lease/checksum/rollback contract).
    DiskTierSpillStatus spill_sync(const CowSnapshotRef& snap) {
        struct SyncWriterGuard {
            HostPrefixDiskTier* self = nullptr;
            bool armed = false;
            void arm() noexcept { armed = true; }
            ~SyncWriterGuard() {
                if (!armed) return;
                {
                    std::lock_guard<std::mutex> lk(self->mu_);
                    if (self->active_sync_writers_ > 0) --self->active_sync_writers_;
                }
                self->drain_cv_.notify_all();
            }
        } sw_guard{this, false};
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (!enabled_ || stop_) return DiskTierSpillStatus::Disabled;
            ++active_sync_writers_;
            sw_guard.arm();
        }
        return spill_item_internal(snap, /*from_worker=*/false);
    }

    // Asynchronous enqueue to event-driven background worker.
    // Performs fast pre-checks (enabled, identity/input validity, queue bound, dedup, oversize) BEFORE queuing.
    DiskTierSpillStatus enqueue_spill(CowSnapshotRef snap) {
        std::lock_guard<std::mutex> lk(mu_);
        if (!enabled_ || stop_) return DiskTierSpillStatus::Disabled;
        if (snap.tokens.size() < config_.min_tokens) return DiskTierSpillStatus::InvalidInput;

        std::vector<uint64_t> rank_sizes;
        if (!extract_rank_sizes(snap, rank_sizes)) return DiskTierSpillStatus::InvalidInput;

        DiskTierIdentity norm_id = normalize_identity(snap.identity, rank_sizes.size());
        if (!norm_id.valid_lengths() || norm_id.rank_count != rank_sizes.size()) {
            return DiskTierSpillStatus::InvalidInput;
        }
        snap.identity = norm_id;

        const uint64_t thash = disk_tier_detail::hash_tokens(snap.tokens.data(), snap.tokens.size());
        if (is_exact_duplicate_locked(snap.key, snap.identity, thash, snap.tokens, snap.next_tok)) {
            ++stats_.spills_dedup_skipped;
            return DiskTierSpillStatus::DuplicateSkipped;
        }
        for (const auto& q : work_queue_) {
            if (q.key == snap.key && q.identity == snap.identity && q.tokens == snap.tokens &&
                (snap.next_tok < 0 || q.next_tok == snap.next_tok)) {
                ++stats_.spills_dedup_skipped;
                return DiskTierSpillStatus::DuplicateSkipped;
            }
        }
        const auto layout = compute_exact_disk_layout(
            snap.tokens.size(), rank_sizes, config_.chunk_bytes, config_.max_staging_bytes,
            snap.identity.serialized_bytes());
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

    // Restores the longest matching prefix from disk with:
    //   1. Caller-expected identity validation (artifact_id, model_id, session_id, rank_count, layout_hash)
    //      at BOTH index lookup and on-disk file metadata BEFORE allocating rank blobs;
    //   2. Concurrent restore RAM admission cap (`max_restore_bytes`) BEFORE allocating rank blobs;
    //   3. Header + per-chunk + footer XXH64 verification.
    DiskTierRestoreResult restore_longest_prefix(const HostCacheKey& key,
                                                 const int32_t* tokens,
                                                 size_t n,
                                                 bool touch = true,
                                                 bool allow_exact_without_next = false,
                                                 const DiskTierIdentity& expected_identity = {}) {
        DiskTierRestoreResult res{};
        uint64_t rec_id = 0;
        std::filesystem::path fpath;
        uint64_t expected_file_bytes = 0;
        uint64_t expected_payload_bytes = 0;
        uint64_t expected_chunk_size = 0;
        size_t restore_reservation = 0;
        std::vector<int32_t> expected_tokens;
        DiskTierIdentity match_identity;
        DiskTierRestoreHook hook_fn;
        DiskTierAllocFaultInjector alloc_fn;

        HostCacheEntry restored{};
        DiskTierRestoreStatus read_st = DiskTierRestoreStatus::IoError;
        bool read_completed = false;

        // Armed IMMEDIATELY upon incrementing active_restore_bytes / active_readers (no throwing ops in between).
        struct RestoreGuard {
            HostPrefixDiskTier* self = nullptr;
            uint64_t id = 0;
            size_t reservation = 0;
            bool touch_lru = false;
            DiskTierRestoreStatus* status_ptr = nullptr;
            bool* completed_ptr = nullptr;
            bool armed = false;

            void arm(uint64_t rec, size_t res_bytes) noexcept {
                id = rec;
                reservation = res_bytes;
                armed = true;
            }

            ~RestoreGuard() {
                if (!armed) return;
                {
                    std::lock_guard<std::mutex> lk(self->mu_);
                    self->stats_.active_restore_bytes -= reservation;
                    if (self->active_readers_total_ > 0) --self->active_readers_total_;
                    auto it = std::find_if(self->records_.begin(), self->records_.end(),
                                           [&](const DiskRecord& r) { return r.id == id; });
                    if (it != self->records_.end()) {
                        if (it->active_readers > 0) --it->active_readers;
                        if (*completed_ptr) {
                            const auto st = *status_ptr;
                            if (st == DiskTierRestoreStatus::Ok) {
                                it->hit_count += 1;
                                if (touch_lru && it != self->records_.begin()) {
                                    self->records_.splice(self->records_.begin(), self->records_, it);
                                }
                                ++self->stats_.restores_succeeded;
                            } else if (st == DiskTierRestoreStatus::IdentityMismatch) {
                                ++self->stats_.restores_identity_mismatch;
                                it->unusable = true;
                                if (it->active_readers == 0 && self->unlink_file_locked(it->file_path)) {
                                    self->stats_.committed_disk_bytes -= it->file_bytes;
                                    self->records_.erase(it);
                                }
                            } else {
                                if (st == DiskTierRestoreStatus::Corrupt) ++self->stats_.restores_corrupt;
                                else ++self->stats_.restores_missed;
                                it->unusable = true;
                                if (it->active_readers == 0 && self->unlink_file_locked(it->file_path)) {
                                    self->stats_.committed_disk_bytes -= it->file_bytes;
                                    self->records_.erase(it);
                                }
                            }
                        }
                    }
                }
                self->drain_cv_.notify_all();
            }
        } r_guard{this, 0, 0, touch, &read_st, &read_completed, false};

        {
            std::lock_guard<std::mutex> lk(mu_);
            if (!enabled_ || stop_) {
                res.status = DiskTierRestoreStatus::Disabled;
                return res;
            }
            if (!tokens || n == 0 || !expected_identity.valid_lengths()) {
                ++stats_.restores_missed;
                res.status = DiskTierRestoreStatus::Miss;
                return res;
            }
            auto best_it = records_.end();
            size_t best_len = 0;
            bool saw_identity_mismatch = false;

            for (auto it = records_.begin(); it != records_.end(); ++it) {
                if (it->unusable) continue;
                const size_t len = it->tokens.size();
                if (len > n) continue;
                if (len == n && it->next_tok < 0 && !allow_exact_without_next) continue;
                if (!(it->key == key)) continue;
                if (!disk_tier_detail::is_prefix_of(it->tokens, tokens, n)) continue;

                if (!identity_matches(it->identity, expected_identity)) {
                    saw_identity_mismatch = true;
                    continue;
                }
                if (len > best_len) {
                    best_it = it;
                    best_len = len;
                }
            }
            if (best_it == records_.end()) {
                if (saw_identity_mismatch) {
                    ++stats_.restores_identity_mismatch;
                    res.status = DiskTierRestoreStatus::IdentityMismatch;
                } else {
                    ++stats_.restores_missed;
                    res.status = DiskTierRestoreStatus::Miss;
                }
                return res;
            }

            // Bounded restore memory admission check BEFORE opening file or allocating rank blobs.
            uint64_t needed_u64 = 0;
            const uint64_t read_buf_u64 = std::min<uint64_t>(best_it->chunk_size, best_it->payload_bytes);
            if (!disk_tier_detail::checked_add(best_it->payload_bytes, read_buf_u64, needed_u64) ||
                needed_u64 > static_cast<uint64_t>(config_.max_restore_bytes)) {
                ++stats_.restores_budget_rejected;
                res.status = DiskTierRestoreStatus::RestoreBudgetExceeded;
                return res;
            }
            const size_t needed = static_cast<size_t>(needed_u64);
            if (needed > config_.max_restore_bytes - stats_.active_restore_bytes) {
                ++stats_.restores_budget_rejected;
                res.status = DiskTierRestoreStatus::RestoreBudgetExceeded;
                return res;
            }

            // Preconstruct ALL potentially allocating/throwing copies BEFORE mutating ANY counter!
            alloc_fn = alloc_fault_injector_;
            if (alloc_fn) alloc_fn("restore_precopy");
            fpath = best_it->file_path;
            expected_tokens = best_it->tokens;
            match_identity = expected_identity;
            hook_fn = restore_hook_;
            rec_id = best_it->id;
            expected_file_bytes = best_it->file_bytes;
            expected_payload_bytes = best_it->payload_bytes;
            expected_chunk_size = best_it->chunk_size;
            restore_reservation = needed;

            // Purely noexcept state mutations + immediate RAII guard arming.
            stats_.active_restore_bytes += needed;
            stats_.peak_restore_bytes = std::max(stats_.peak_restore_bytes, stats_.active_restore_bytes);
            best_it->active_readers += 1;
            active_readers_total_ += 1;
            r_guard.arm(rec_id, restore_reservation);

            if (best_it->tokens.size() < n) {
                observe_continuation_locked(*best_it, tokens[best_it->tokens.size()]);
            }
        }

        if (hook_fn) hook_fn(fpath);
        if (alloc_fn) alloc_fn("restore_read_buffers");
        read_st = read_and_verify_file(
            fpath, key, match_identity, expected_tokens, expected_file_bytes,
            expected_payload_bytes, expected_chunk_size, restored);
        read_completed = true;

        res.status = read_st;
        if (read_st == DiskTierRestoreStatus::Ok) res.entry = std::move(restored);
        return res;
    }

    // Lookup metadata presence (for testing pruning / branch / hot-prefix retention without mutating hits).
    bool contains_exact(const HostCacheKey& key,
                        const std::vector<int32_t>& tokens,
                        const DiskTierIdentity& identity = {}) const {
        std::lock_guard<std::mutex> lk(mu_);
        const uint64_t th = disk_tier_detail::hash_tokens(tokens.data(), tokens.size());
        for (const auto& r : records_) {
            if (!r.unusable && r.key == key && r.tokens_hash == th && r.tokens == tokens &&
                identity_matches(r.identity, identity)) {
                return true;
            }
        }
        return false;
    }

    // Return file path of an exact resident record (for tamper / identity-swap testing).
    std::optional<std::filesystem::path> file_path_for(const HostCacheKey& key,
                                                       const std::vector<int32_t>& tokens,
                                                       const DiskTierIdentity& identity = {}) const {
        std::lock_guard<std::mutex> lk(mu_);
        const uint64_t th = disk_tier_detail::hash_tokens(tokens.data(), tokens.size());
        for (const auto& r : records_) {
            if (!r.unusable && r.key == key && r.tokens_hash == th && r.tokens == tokens &&
                identity_matches(r.identity, identity)) {
                return r.file_path;
            }
        }
        return std::nullopt;
    }

    // Unlink all persisted blobs owned by this tier (fail-closed: keeps bytes accounted on unlink error).
    void clear_entries() {
        std::lock_guard<std::mutex> lk(mu_);
        for (auto it = records_.begin(); it != records_.end(); ) {
            if (it->active_readers == 0 && unlink_file_locked(it->file_path)) {
                stats_.committed_disk_bytes -= it->file_bytes;
                it = records_.erase(it);
            } else {
                ++it;
            }
        }
        for (auto it = retained_temps_.begin(); it != retained_temps_.end(); ) {
            if (unlink_file_locked(it->file_path)) {
                stats_.reserved_disk_bytes -= it->reserved_bytes;
                it = retained_temps_.erase(it);
            } else {
                ++it;
            }
        }
        cleanup_process_temps_locked();
    }

    DiskTierStats stats() const {
        std::lock_guard<std::mutex> lk(mu_);
        DiskTierStats s = stats_;
        size_t live_entries = 0;
        for (const auto& r : records_) {
            if (!r.unusable) ++live_entries;
        }
        s.entry_count = live_entries;
        s.queued_count = work_queue_.size();
        s.retained_temp_count = retained_temps_.size();
        return s;
    }

    size_t count_process_temp_files() const {
        std::lock_guard<std::mutex> lk(mu_);
        if (instance_dir_.empty() || tmp_prefix_.empty()) return 0;
        std::error_code ec;
        if (!std::filesystem::is_directory(instance_dir_, ec)) return 0;
        size_t n = 0;
        for (const auto& ent : std::filesystem::directory_iterator(instance_dir_, ec)) {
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
        DiskTierIdentity identity{};
        std::vector<int32_t> tokens;
        uint64_t tokens_hash = 0;
        int32_t next_tok = -1;
        uint64_t file_bytes = 0;
        uint64_t payload_bytes = 0;
        uint64_t chunk_size = 0;
        std::filesystem::path file_path;
        uint64_t hit_count = 0;
        uint64_t last_unlink_attempt_epoch = 0;
        bool explicit_protected = false;
        bool divergent_branch = false;
        bool unusable = false; // set if corrupt/replaced/mismatched/teardown-failed but unlink failed (bytes stay accounted!)
        std::optional<int32_t> first_child_token;
        size_t active_readers = 0;
    };

    struct RetainedTemp {
        std::filesystem::path file_path;
        uint64_t reserved_bytes = 0;
        uint64_t last_unlink_attempt_epoch = 0;
    };

    static DiskTierIdentity normalize_identity(DiskTierIdentity id, size_t actual_ranks) noexcept {
        if (id.rank_count == 0) id.rank_count = static_cast<uint32_t>(actual_ranks);
        return id;
    }

    // Exact match on artifact_id, model_id, session_id, layout_hash; rank_count must match whenever
    // caller specifies expected.rank_count > 0.
    static bool identity_matches(const DiskTierIdentity& stored, const DiskTierIdentity& expected) noexcept {
        if (stored.artifact_id != expected.artifact_id) return false;
        if (stored.model_id != expected.model_id) return false;
        if (stored.session_id != expected.session_id) return false;
        if (stored.layout_hash != expected.layout_hash) return false;
        if (expected.rank_count != 0 && stored.rank_count != expected.rank_count) return false;
        return true;
    }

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

    // Fail-closed file unlink: returns true ONLY when the file is confirmed removed (or already gone).
    // Returns false and increments unlink_failures on any injected, throwing, or OS unlink error.
    bool unlink_file_locked(const std::filesystem::path& p) noexcept {
        if (p.empty()) return true;
        if (unlink_fault_injector_) {
            bool allow_unlink = false;
            try {
                allow_unlink = unlink_fault_injector_(p);
            } catch (...) {
                allow_unlink = false;
            }
            if (!allow_unlink) {
                ++stats_.unlink_failures;
                return false;
            }
        }
        std::error_code ec;
        const bool removed = std::filesystem::remove(p, ec);
        if (ec) {
            ++stats_.unlink_failures;
            return false;
        }
        if (!removed) {
            std::error_code ex_ec;
            if (std::filesystem::exists(p, ex_ec) || ex_ec) {
                ++stats_.unlink_failures;
                return false;
            }
        }
        return true;
    }

    bool is_exact_duplicate_locked(const HostCacheKey& key,
                                   const DiskTierIdentity& identity,
                                   uint64_t tokens_hash,
                                   const std::vector<int32_t>& tokens,
                                   int32_t next_tok) noexcept {
        for (auto it = records_.begin(); it != records_.end(); ++it) {
            if (it->unusable) continue;
            if (it->tokens_hash == tokens_hash && it->key == key && it->identity == identity &&
                it->tokens == tokens) {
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

    bool cleanup_process_temps_locked() noexcept {
        if (instance_dir_.empty() || tmp_prefix_.empty()) return true;
        std::error_code ec;
        if (!std::filesystem::is_directory(instance_dir_, ec)) return !ec;
        bool all_clean = true;
        try {
            for (const auto& ent : std::filesystem::directory_iterator(instance_dir_, ec)) {
                if (ec) {
                    all_clean = false;
                    break;
                }
                const std::string name = ent.path().filename().string();
                if (name.rfind(tmp_prefix_, 0) != 0) continue;
                bool tracked = false;
                for (const auto& rt : retained_temps_) {
                    if (rt.file_path == ent.path()) {
                        tracked = true;
                        break;
                    }
                }
                if (tracked) {
                    all_clean = false;
                    continue;
                }
                if (!unlink_file_locked(ent.path())) {
                    all_clean = false;
                }
            }
        } catch (...) {
            all_clean = false;
        }
        return all_clean;
    }

    // Evict from LRU tail until `committed + reserved + needed <= max_disk_bytes` (and count < max_entries).
    // Strictly fail-closed AND zero-allocation noexcept: if unlink fails for a candidate, its bytes STAY
    // accounted and we mark its last_unlink_attempt_epoch rather than allocating or undercounting.
    bool make_room_and_reserve_locked(uint64_t needed_bytes,
                                      const HostCacheKey& incoming_key,
                                      const DiskTierIdentity& incoming_identity,
                                      const std::vector<int32_t>& incoming_tokens,
                                      size_t protected_prefix_len) noexcept {
        if (protected_prefix_len > 0 && protected_prefix_len < incoming_tokens.size()) {
            for (auto& r : records_) {
                if (!r.unusable && r.tokens.size() == protected_prefix_len && r.key == incoming_key &&
                    r.identity == incoming_identity &&
                    std::equal(r.tokens.begin(), r.tokens.end(), incoming_tokens.begin())) {
                    r.explicit_protected = true;
                    break;
                }
            }
        }

        auto live_count = [&]() noexcept -> size_t {
            size_t c = 0;
            for (const auto& r : records_) {
                if (!r.unusable) ++c;
            }
            return c;
        };

        auto fits = [&]() noexcept -> bool {
            uint64_t used = 0;
            if (!disk_tier_detail::checked_add(stats_.committed_disk_bytes, stats_.reserved_disk_bytes, used)) return false;
            uint64_t total = 0;
            if (!disk_tier_detail::checked_add(used, needed_bytes, total)) return false;
            if (total > config_.max_disk_bytes) return false;
            if (config_.max_entries > 0 && live_count() >= config_.max_entries) return false;
            return true;
        };

        const uint64_t pass_epoch = ++evict_epoch_counter_;

        // Pass 0a: retry reaping any retained failed temp files whose unlink had failed earlier.
        for (auto it = retained_temps_.begin(); it != retained_temps_.end() && !fits(); ) {
            if (it->last_unlink_attempt_epoch == pass_epoch) {
                ++it;
                continue;
            }
            if (unlink_file_locked(it->file_path)) {
                stats_.reserved_disk_bytes -= it->reserved_bytes;
                it = retained_temps_.erase(it);
            } else {
                it->last_unlink_attempt_epoch = pass_epoch;
                ++it;
            }
        }

        // Pass 0b: retry reaping any previously-unusable entries whose unlink had failed earlier.
        for (auto it = records_.begin(); it != records_.end() && !fits(); ) {
            if (!it->unusable || it->active_readers > 0 || it->last_unlink_attempt_epoch == pass_epoch) {
                ++it;
                continue;
            }
            if (unlink_file_locked(it->file_path)) {
                stats_.committed_disk_bytes -= it->file_bytes;
                it = records_.erase(it);
            } else {
                it->last_unlink_attempt_epoch = pass_epoch;
                ++it;
            }
        }

        auto evict_pass = [&](bool allow_hot_or_branch) noexcept {
            while (!fits() && !records_.empty()) {
                bool progressed = false;
                for (auto rit = records_.rbegin(); rit != records_.rend(); ++rit) {
                    if (rit->unusable || rit->active_readers > 0 || rit->explicit_protected ||
                        rit->last_unlink_attempt_epoch == pass_epoch) {
                        continue;
                    }
                    const bool hot_or_branch =
                        rit->divergent_branch || rit->hit_count >= config_.ancestor_prune_min_hits;
                    if (!allow_hot_or_branch && hot_or_branch) continue;
                    auto fwd = std::next(rit).base();
                    if (unlink_file_locked(fwd->file_path)) {
                        stats_.committed_disk_bytes -= fwd->file_bytes;
                        records_.erase(fwd);
                        ++stats_.evictions;
                        progressed = true;
                        break;
                    } else {
                        // Fail-closed: keep record & bytes accounted; skip it for the rest of this pass.
                        fwd->last_unlink_attempt_epoch = pass_epoch;
                        progressed = true;
                        break;
                    }
                }
                if (!progressed) break;
            }
        };

        evict_pass(/*allow_hot_or_branch=*/false);
        if (!fits()) evict_pass(/*allow_hot_or_branch=*/true);
        if (!fits()) return false;

        stats_.reserved_disk_bytes += needed_bytes;
        return true;
    }

    // Prune superseded linear ancestors of `committed_id` (matching key + identity) while protecting
    // active readers, explicit protected prefixes, hot shared prefixes, and divergent branches.
    // Strictly fail-closed on unlink error: bytes stay accounted if unlink fails.
    void prune_superseded_ancestors_locked(uint64_t committed_id) noexcept {
        auto cit = std::find_if(records_.begin(), records_.end(),
                                [&](const DiskRecord& r) { return r.id == committed_id; });
        if (cit == records_.end()) return;
        const HostCacheKey ckey = cit->key;
        const DiskTierIdentity cid = cit->identity;
        const std::vector<int32_t>& ctoks = cit->tokens;

        for (auto& r : records_) {
            if (r.unusable || r.id == committed_id || !(r.key == ckey) || !(r.identity == cid)) continue;
            if (disk_tier_detail::is_strict_prefix(r.tokens, ctoks)) {
                observe_continuation_locked(r, ctoks[r.tokens.size()]);
            }
        }

        for (auto& a : records_) {
            if (a.unusable || a.id == committed_id || !(a.key == ckey) || !(a.identity == cid)) continue;
            if (!disk_tier_detail::is_strict_prefix(a.tokens, ctoks)) continue;
            const int32_t c_next = ctoks[a.tokens.size()];
            for (const auto& b : records_) {
                if (b.unusable || b.id == committed_id || b.id == a.id || !(b.key == ckey) || !(b.identity == cid)) continue;
                if (disk_tier_detail::is_strict_prefix(a.tokens, b.tokens) &&
                    b.tokens[a.tokens.size()] != c_next) {
                    a.divergent_branch = true;
                    break;
                }
            }
        }

        for (auto it = records_.begin(); it != records_.end(); ) {
            if (it->unusable || it->id == committed_id || !(it->key == ckey) || !(it->identity == cid) ||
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
            if (unlink_file_locked(it->file_path)) {
                stats_.committed_disk_bytes -= it->file_bytes;
                it = records_.erase(it);
                ++stats_.ancestors_pruned;
            } else {
                // Fail-closed: keep bytes accounted if unlink fails!
                ++it;
            }
        }
    }

    DiskTierSpillStatus spill_item_internal(const CowSnapshotRef& snap, bool from_worker) {
        std::vector<uint64_t> rank_sizes;
        if (!extract_rank_sizes(snap, rank_sizes)) return DiskTierSpillStatus::InvalidInput;
        const DiskTierIdentity norm_id = normalize_identity(snap.identity, rank_sizes.size());
        if (!norm_id.valid_lengths() || norm_id.rank_count != rank_sizes.size()) {
            return DiskTierSpillStatus::InvalidInput;
        }
        const uint64_t tokens_hash = disk_tier_detail::hash_tokens(snap.tokens.data(), snap.tokens.size());

        ExactDiskLayout layout{};
        uint64_t record_id = 0;
        std::filesystem::path tmp_path;
        std::filesystem::path final_path;
        DiskTierFaultInjector fault_fn;
        DiskTierAllocFaultInjector alloc_fn;

        // Pre-allocate std::list nodes for BOTH atomic Phase-3 publication AND fail-closed temp retention
        // BEFORE acquiring any disk reservation or staging lease (guarantees noexcept splice on both paths!).
        std::list<DiskRecord> pending_rec_node;
        std::list<RetainedTemp> pending_temp_node;

        bool committed = false;
        bool tmp_created = false;
        std::ofstream out;

        // Armed IMMEDIATELY upon disk reservation & staging lease acquisition (zero throwing ops in between).
        // Fail-closed: if unlinking the partial temp file fails on rollback, retains reserved_disk_bytes and
        // splices pending_temp_node into retained_temps_ (100% noexcept) so quota is never undercounted.
        struct SpillGuard {
            HostPrefixDiskTier* self = nullptr;
            std::ofstream* out_ptr = nullptr;
            const std::filesystem::path* tmp = nullptr;
            uint64_t reserved = 0;
            bool* committed_flag = nullptr;
            bool* tmp_created_flag = nullptr;
            std::list<RetainedTemp>* pending_temp = nullptr;
            bool armed = false;

            void arm(uint64_t res_bytes) noexcept {
                reserved = res_bytes;
                armed = true;
            }

            ~SpillGuard() {
                if (!armed) return;
                if (out_ptr && out_ptr->is_open()) out_ptr->close();
                {
                    std::lock_guard<std::mutex> lk(self->mu_);
                    if (!(*committed_flag)) {
                        bool released = true;
                        if (*tmp_created_flag) {
                            released = self->unlink_file_locked(*tmp);
                        }
                        if (released) {
                            self->stats_.reserved_disk_bytes -= reserved;
                        } else if (pending_temp && !pending_temp->empty()) {
                            self->retained_temps_.splice(self->retained_temps_.end(), *pending_temp);
                        }
                        ++self->stats_.rollbacks;
                    }
                    self->stats_.active_staging_leases = 0;
                    self->stats_.current_staging_bytes = 0;
                }
                self->lease_cv_.notify_one();
                self->drain_cv_.notify_all();
            }
        } guard{this, &out, &tmp_path, 0, &committed, &tmp_created, &pending_temp_node, false};

        // ---- Phase 1: Dedup, exact byte check, preconstruction, quota reservation & single staging lease ----
        // ALL potentially allocating objects are constructed BEFORE mutating reservations or staging leases.
        {
            std::unique_lock<std::mutex> lk(mu_);
            if (!enabled_ || stop_) return DiskTierSpillStatus::Disabled;
            if (snap.tokens.size() < config_.min_tokens) return DiskTierSpillStatus::InvalidInput;

            if (from_worker && live_requests_.load(std::memory_order_acquire) > 0) {
                ++stats_.spills_paused_live;
                return DiskTierSpillStatus::PausedForLiveRequest;
            }
            if (cancel_all_.load(std::memory_order_acquire)) {
                ++stats_.spills_cancelled;
                return DiskTierSpillStatus::Cancelled;
            }
            if (is_exact_duplicate_locked(snap.key, norm_id, tokens_hash, snap.tokens, snap.next_tok)) {
                ++stats_.spills_dedup_skipped;
                return DiskTierSpillStatus::DuplicateSkipped;
            }
            const auto opt_layout = compute_exact_disk_layout(
                snap.tokens.size(), rank_sizes, config_.chunk_bytes, config_.max_staging_bytes,
                norm_id.serialized_bytes());
            if (!opt_layout.has_value() || opt_layout->total_file_bytes > config_.max_disk_bytes) {
                ++stats_.spills_oversize_skipped;
                return DiskTierSpillStatus::OversizeSkipped;
            }
            layout = *opt_layout;

            // Enforce single staging lease at a time.
            lease_cv_.wait(lk, [&] {
                return stats_.active_staging_leases == 0 || stop_ || cancel_all_.load(std::memory_order_acquire);
            });
            if (!enabled_ || stop_ || cancel_all_.load(std::memory_order_acquire)) {
                ++stats_.spills_cancelled;
                return DiskTierSpillStatus::Cancelled;
            }
            if (from_worker && live_requests_.load(std::memory_order_acquire) > 0) {
                ++stats_.spills_paused_live;
                return DiskTierSpillStatus::PausedForLiveRequest;
            }
            if (is_exact_duplicate_locked(snap.key, norm_id, tokens_hash, snap.tokens, snap.next_tok)) {
                ++stats_.spills_dedup_skipped;
                return DiskTierSpillStatus::DuplicateSkipped;
            }

            // Preconstruct ALL potentially allocating objects (paths, DiskRecord + list node,
            // RetainedTemp + list node, callback copies) BEFORE reserving bytes or incrementing leases!
            alloc_fn = alloc_fault_injector_;
            if (alloc_fn) alloc_fn("spill_prealloc");

            const uint64_t cand_record_id = next_id_ + 1;
            const uint64_t cand_tmp_seq = tmp_seq_ + 1;
            tmp_path = instance_dir_ / (tmp_prefix_ + std::to_string(cand_tmp_seq) + ".b70c");
            final_path = instance_dir_ / ("entry_" + std::to_string(cand_record_id) + ".b70c");
            fault_fn = fault_injector_;

            pending_rec_node.emplace_back();
            DiskRecord& pre_rec = pending_rec_node.front();
            pre_rec.id = cand_record_id;
            pre_rec.key = snap.key;
            pre_rec.identity = norm_id;
            pre_rec.tokens = snap.tokens;
            pre_rec.tokens_hash = tokens_hash;
            pre_rec.next_tok = snap.next_tok;
            pre_rec.file_bytes = layout.total_file_bytes;
            pre_rec.payload_bytes = layout.payload_bytes;
            pre_rec.chunk_size = layout.chunk_size;
            pre_rec.file_path = final_path;
            pre_rec.explicit_protected = snap.explicit_protected;

            pending_temp_node.emplace_back();
            RetainedTemp& pre_tmp = pending_temp_node.front();
            pre_tmp.file_path = tmp_path;
            pre_tmp.reserved_bytes = layout.total_file_bytes;

            // Purely noexcept quota eviction, reservation, lease acquisition, and immediate guard arming!
            if (!make_room_and_reserve_locked(layout.total_file_bytes, snap.key, norm_id,
                                              snap.tokens, snap.protected_prefix_len)) {
                ++stats_.spills_quota_skipped;
                return DiskTierSpillStatus::QuotaFullSkipped;
            }

            record_id = cand_record_id;
            next_id_ = cand_record_id;
            tmp_seq_ = cand_tmp_seq;
            stats_.active_staging_leases = 1;
            stats_.peak_staging_leases = std::max(stats_.peak_staging_leases, stats_.active_staging_leases);
            stats_.current_staging_bytes = static_cast<size_t>(layout.staging_budget_bytes);
            stats_.peak_staging_bytes = std::max(stats_.peak_staging_bytes, stats_.current_staging_bytes);
            guard.arm(layout.total_file_bytes);
        }

        // ---- Phase 2: Bounded chunked streaming serialization (NEVER flattens logical snapshot) ----
        using namespace disk_tier_detail;
        if (alloc_fn) alloc_fn("spill_phase2_buffers");

        std::vector<uint8_t> meta_buf(kHeaderBytes +
                                      static_cast<size_t>(layout.identity_bytes) +
                                      static_cast<size_t>(layout.tokens_bytes) +
                                      static_cast<size_t>(layout.rank_sizes_bytes));
        uint8_t* hdr = meta_buf.data();
        put_u64_le(hdr + 0, kFileMagic);
        put_u32_le(hdr + 8, kFormatVersion);
        put_u32_le(hdr + 12, norm_id.rank_count);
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
        put_u64_le(hdr + 96, norm_id.layout_hash);
        put_u32_le(hdr + 104, static_cast<uint32_t>(norm_id.artifact_id.size()));
        put_u32_le(hdr + 108, static_cast<uint32_t>(norm_id.model_id.size()));
        put_u32_le(hdr + 112, static_cast<uint32_t>(norm_id.session_id.size()));
        put_u32_le(hdr + 116, 0u);
        put_u64_le(hdr + 120, 0ull); // metadata_xxh64 placeholder

        uint8_t* id_dst = meta_buf.data() + kHeaderBytes;
        if (!norm_id.artifact_id.empty()) {
            std::memcpy(id_dst, norm_id.artifact_id.data(), norm_id.artifact_id.size());
            id_dst += norm_id.artifact_id.size();
        }
        if (!norm_id.model_id.empty()) {
            std::memcpy(id_dst, norm_id.model_id.data(), norm_id.model_id.size());
            id_dst += norm_id.model_id.size();
        }
        if (!norm_id.session_id.empty()) {
            std::memcpy(id_dst, norm_id.session_id.data(), norm_id.session_id.size());
            id_dst += norm_id.session_id.size();
        }

        uint8_t* tok_dst = id_dst;
        for (size_t i = 0; i < snap.tokens.size(); ++i) put_i32_le(tok_dst + i * 4u, snap.tokens[i]);
        uint8_t* rsz_dst = tok_dst + static_cast<size_t>(layout.tokens_bytes);
        for (size_t i = 0; i < rank_sizes.size(); ++i) put_u64_le(rsz_dst + i * 8u, rank_sizes[i]);

        const uint64_t meta_hash = b70::ram_integrity::xxh64(meta_buf.data(), meta_buf.size(), kMetaSeed);
        put_u64_le(hdr + 120, meta_hash);

        tmp_created = true;
        out.open(tmp_path, std::ios::binary | std::ios::trunc);
        if (!out || !write_all(out, meta_buf.data(), meta_buf.size())) {
            std::lock_guard<std::mutex> lk(mu_);
            ++stats_.spills_io_error;
            return DiskTierSpillStatus::IoError;
        }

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

        // ---- Phase 3: Purely noexcept atomic metadata publication (zero allocation after rename!) ----
        {
            std::lock_guard<std::mutex> lk(mu_);
            stats_.payload_bytes_read += bytes_read_this_spill;
            stats_.reserved_disk_bytes -= layout.total_file_bytes;
            stats_.committed_disk_bytes += layout.total_file_bytes;
            committed = true;

            // Remove any superseded exact-token entry (e.g. next_tok changed), fail-closed on unlink error.
            for (auto it = records_.begin(); it != records_.end(); ++it) {
                if (!it->unusable && it->tokens_hash == tokens_hash && it->key == snap.key &&
                    it->identity == norm_id && it->tokens == snap.tokens) {
                    if (it->active_readers == 0 && unlink_file_locked(it->file_path)) {
                        stats_.committed_disk_bytes -= it->file_bytes;
                        records_.erase(it);
                    } else {
                        it->unusable = true; // keep bytes accounted fail-closed!
                    }
                    break;
                }
            }

            records_.splice(records_.begin(), pending_rec_node);
            ++stats_.spills_committed;

            prune_superseded_ancestors_locked(record_id);
        }
        return DiskTierSpillStatus::Committed;
    }

    DiskTierRestoreStatus read_and_verify_file(const std::filesystem::path& fpath,
                                               const HostCacheKey& expected_key,
                                               const DiskTierIdentity& expected_identity,
                                               const std::vector<int32_t>& expected_tokens,
                                               uint64_t expected_file_bytes,
                                               uint64_t expected_payload_bytes,
                                               uint64_t expected_chunk_size,
                                               HostCacheEntry& out_entry) const {
        using namespace disk_tier_detail;
        std::error_code sz_ec;
        const uint64_t actual_size = std::filesystem::file_size(fpath, sz_ec);
        if (sz_ec) return DiskTierRestoreStatus::IoError;
        if (actual_size < kHeaderBytes + kFooterBytes) {
            return DiskTierRestoreStatus::Corrupt;
        }

        std::ifstream in(fpath, std::ios::binary);
        if (!in) return DiskTierRestoreStatus::IoError;

        uint8_t hdr[kHeaderBytes];
        if (!read_all(in, hdr, kHeaderBytes)) return DiskTierRestoreStatus::Corrupt;

        if (get_u64_le(hdr + 0) != kFileMagic || get_u32_le(hdr + 8) != kFormatVersion) {
            return DiskTierRestoreStatus::Corrupt;
        }

        const uint32_t hdr_rank_count = get_u32_le(hdr + 12);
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
        const uint64_t layout_hash = get_u64_le(hdr + 96);
        const uint32_t art_len = get_u32_le(hdr + 104);
        const uint32_t mod_len = get_u32_le(hdr + 108);
        const uint32_t ses_len = get_u32_le(hdr + 112);
        const uint64_t stored_meta_hash = get_u64_le(hdr + 120);

        if (art_len > kMaxIdentityFieldBytes || mod_len > kMaxIdentityFieldBytes || ses_len > kMaxIdentityFieldBytes) {
            return DiskTierRestoreStatus::Corrupt;
        }
        const uint64_t identity_bytes = uint64_t(art_len) + uint64_t(mod_len) + uint64_t(ses_len);
        if (total_file_bytes != actual_size || token_count != expected_tokens.size() ||
            rank_count == 0 || rank_count != hdr_rank_count || chunk_size == 0 || payload_bytes == 0) {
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
        if (!checked_add(check_total, identity_bytes, check_total) ||
            !checked_add(check_total, tokens_bytes, check_total) ||
            !checked_add(check_total, rank_sizes_bytes, check_total) ||
            !checked_add(check_total, payload_bytes, check_total) ||
            !checked_add(check_total, digests_bytes, check_total) ||
            !checked_add(check_total, kFooterBytes, check_total) ||
            check_total != actual_size) {
            return DiskTierRestoreStatus::Corrupt;
        }

        std::vector<uint8_t> meta_buf(kHeaderBytes + static_cast<size_t>(identity_bytes + tokens_bytes + rank_sizes_bytes));
        std::memcpy(meta_buf.data(), hdr, kHeaderBytes);
        put_u64_le(meta_buf.data() + 120, 0ull);
        if (!read_all(in, meta_buf.data() + kHeaderBytes,
                      static_cast<size_t>(identity_bytes + tokens_bytes + rank_sizes_bytes))) {
            return DiskTierRestoreStatus::Corrupt;
        }
        if (b70::ram_integrity::xxh64(meta_buf.data(), meta_buf.size(), kMetaSeed) != stored_meta_hash) {
            return DiskTierRestoreStatus::Corrupt;
        }

        // Validate persisted artifact/model/session/rank/layout identity BEFORE allocating rank blobs!
        const char* id_ptr = reinterpret_cast<const char*>(meta_buf.data() + kHeaderBytes);
        DiskTierIdentity file_id{};
        file_id.artifact_id.assign(id_ptr, art_len);
        id_ptr += art_len;
        file_id.model_id.assign(id_ptr, mod_len);
        id_ptr += mod_len;
        file_id.session_id.assign(id_ptr, ses_len);
        id_ptr += ses_len;
        file_id.rank_count = hdr_rank_count;
        file_id.layout_hash = layout_hash;
        if (!identity_matches(file_id, expected_identity)) {
            return DiskTierRestoreStatus::IdentityMismatch;
        }

        // Enforce admitted restore bounds & expected record size BEFORE allocating payload buffers.
        if (actual_size != expected_file_bytes || payload_bytes != expected_payload_bytes ||
            chunk_size != expected_chunk_size) {
            return DiskTierRestoreStatus::Corrupt;
        }

        std::vector<int32_t> toks(static_cast<size_t>(token_count));
        const uint8_t* tok_src = meta_buf.data() + kHeaderBytes + static_cast<size_t>(identity_bytes);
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

        const uint64_t payload_offset = kHeaderBytes + identity_bytes + tokens_bytes + rank_sizes_bytes;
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

    void worker_loop() noexcept {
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

            DiskTierSpillStatus st = DiskTierSpillStatus::IoError;
            bool caught_exception = false;
            try {
                st = spill_item_internal(item, /*from_worker=*/true);
            } catch (...) {
                caught_exception = true;
                st = DiskTierSpillStatus::IoError;
            }

            {
                std::lock_guard<std::mutex> lk(mu_);
                worker_busy_ = false;
                if (caught_exception) {
                    ++stats_.worker_exceptions;
                    ++stats_.spills_io_error;
                } else if (st == DiskTierSpillStatus::PausedForLiveRequest && !stop_) {
                    try {
                        work_queue_.push_front(std::move(item));
                    } catch (...) {
                        ++stats_.worker_exceptions;
                    }
                }
                if (work_queue_.empty() || live_requests_.load(std::memory_order_acquire) > 0 || stop_) {
                    idle_cv_.notify_all();
                }
            }
            drain_cv_.notify_all();
        }
    }

    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::condition_variable idle_cv_;
    std::condition_variable lease_cv_;
    std::condition_variable drain_cv_;

    HostPrefixDiskTierConfig config_{};
    bool enabled_ = false;
    bool stop_ = false;
    bool worker_busy_ = false;
    bool cleanup_pending_ = false;
    size_t active_readers_total_ = 0;
    size_t active_sync_writers_ = 0;
    std::atomic<bool> cancel_all_{false};
    std::atomic<uint32_t> live_requests_{0};

    uint64_t pid_ = 0;
    uint64_t instance_id_ = 0;
    std::filesystem::path instance_dir_;
    std::string tmp_prefix_;
    uint64_t next_id_ = 0;
    uint64_t tmp_seq_ = 0;
    uint64_t evict_epoch_counter_ = 0;

    std::list<DiskRecord> records_;
    std::list<RetainedTemp> retained_temps_;
    std::deque<CowSnapshotRef> work_queue_;
    DiskTierStats stats_{};
    DiskTierFaultInjector fault_injector_;
    DiskTierUnlinkFaultInjector unlink_fault_injector_;
    DiskTierRestoreHook restore_hook_;
    DiskTierAllocFaultInjector alloc_fault_injector_;
    std::thread worker_;
};

} // namespace b70
