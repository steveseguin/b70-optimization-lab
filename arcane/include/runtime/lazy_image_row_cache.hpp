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
//   4. Strictly REQUEST-LOCAL bounded source retention: raw image bytes live ONLY inside the active
//      RequestSession (capped by max_request_source_bytes), are wiped unconditionally when RequestSession
//      exits (including on error/cancel/exception), are NEVER stored in a global cross-request cache,
//      and are NEVER persisted to disk.
//   5. Strict per-conversation isolation: identities, token IDs, and resident projected rows are partitioned
//      by conversation_id (sharing only the global max_resident_row_bytes memory cap) — zero cross-conversation
//      or cross-request leakage even when two conversations submit identical screenshots.
//   6. Pinning through last consumer + exception-safe bounded budgets: all potentially allocating objects
//      (list nodes, row containers, keys, copies) are preconstructed BEFORE mutating counters or pins;
//      RAII guards roll back reservations, active_encodes, pins, and request-local sources on every exit
//      (error, wrong row count, cancel, or thrown exception) without stranding counters or hanging drain.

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
    bool enabled = false;                       // STRICTLY OPT-IN (default OFF)
    size_t max_resident_row_bytes = 0;          // Global hard cap across all active conversations' FP32 rows
    size_t max_request_source_bytes = 0;        // Hard cap on request-local retained source bytes per request
    size_t max_identities_per_conversation = 4096; // Bounded identity table per conversation
    size_t max_spans_per_request = 1024;        // Bounded image spans per request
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

struct LazyImageRowSlice {
    size_t span_index = 0;
    size_t prompt_start = 0;   // prompt token index where this slice begins
    int32_t row_offset = 0;    // row offset inside the image [0, row_count)
    int32_t row_count = 0;     // number of rows for this chunk
    int32_t embed_dim = 0;
    bool materialized_lazily = false; // true if this acquisition triggered an encode
    std::shared_ptr<const std::vector<float>> owner; // keeps backing FP32 buffer alive while held

    const float* data() const noexcept {
        if (!owner || row_count <= 0 || embed_dim <= 0) return nullptr;
        return owner->data() + static_cast<size_t>(row_offset) * static_cast<size_t>(embed_dim);
    }
};

struct LazyImageAcquireResult {
    LazyImageStatus status = LazyImageStatus::Disabled;
    std::vector<LazyImageRowSlice> slices;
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
    uint64_t rollback_replans = 0;
    size_t resident_row_bytes = 0;
    size_t reserved_row_bytes = 0;
    size_t peak_resident_row_bytes = 0;
    size_t resident_entry_count = 0;
    size_t pinned_entry_count = 0;
    size_t active_requests = 0;
    size_t active_encodes = 0;
    size_t active_request_source_bytes = 0;
    size_t peak_request_source_bytes = 0;
};

// Encoder callback invoked ONLY lazily (outside mu_) when a missing image is actually needed at/after
// the replay boundary. Must populate `out_rows` with exactly `id.row_count * id.embed_dim` floats and
// return true on success.
using LazyImageEncoderFn = std::function<bool(const LazyImageIdentity& id,
                                              std::span<const uint8_t> source_bytes,
                                              std::vector<float>& out_rows)>;

// Optional deterministic allocation/boundary fault-injection hook for adversarial CPU testing.
using LazyImageAllocFaultFn = std::function<void(const char* site)>;

class LazyImageRowCache {
public:
    using ConversationId = uint64_t;
    using RequestId = uint64_t;

    // Strictly request-local RAII handle: automatically releases ALL pins and wipes ALL request-local
    // retained source bytes on scope exit (normal return, error, cancel, or thrown exception).
    class RequestSession {
    public:
        RequestSession() = default;
        ~RequestSession() { close(); }

        RequestSession(const RequestSession&) = delete;
        RequestSession& operator=(const RequestSession&) = delete;

        RequestSession(RequestSession&& other) noexcept
            : cache_(std::exchange(other.cache_, nullptr)),
              req_id_(std::exchange(other.req_id_, 0)),
              conv_id_(std::exchange(other.conv_id_, 0)) {}

        RequestSession& operator=(RequestSession&& other) noexcept {
            if (this != &other) {
                close();
                cache_ = std::exchange(other.cache_, nullptr);
                req_id_ = std::exchange(other.req_id_, 0);
                conv_id_ = std::exchange(other.conv_id_, 0);
            }
            return *this;
        }

        bool valid() const noexcept { return cache_ != nullptr && req_id_ != 0; }
        RequestId request_id() const noexcept { return req_id_; }
        ConversationId conversation_id() const noexcept { return conv_id_; }

        void close() noexcept {
            if (cache_ && req_id_ != 0) {
                cache_->end_request(req_id_);
            }
            cache_ = nullptr;
            req_id_ = 0;
            conv_id_ = 0;
        }

    private:
        friend class LazyImageRowCache;
        RequestSession(LazyImageRowCache* c, RequestId r, ConversationId conv) noexcept
            : cache_(c), req_id_(r), conv_id_(conv) {}

        LazyImageRowCache* cache_ = nullptr;
        RequestId req_id_ = 0;
        ConversationId conv_id_ = 0;
    };

    LazyImageRowCache() = default;

    explicit LazyImageRowCache(const LazyImageRowCacheConfig& cfg) {
        configure(cfg);
    }

    ~LazyImageRowCache() {
        shutdown();
    }

    LazyImageRowCache(const LazyImageRowCache&) = delete;
    LazyImageRowCache& operator=(const LazyImageRowCache&) = delete;

    bool configure(const LazyImageRowCacheConfig& cfg) {
        shutdown();
        std::lock_guard<std::mutex> lk(mu_);
        stats_ = LazyImageCacheStats{};
        conversations_.clear();
        requests_.clear();
        lru_rows_.clear();
        row_index_.clear();
        alloc_fault_fn_ = {};
        next_req_id_ = 0;

        config_ = cfg;
        config_.max_identities_per_conversation = std::max<size_t>(1, config_.max_identities_per_conversation);
        config_.max_spans_per_request = std::max<size_t>(1, config_.max_spans_per_request);
        enabled_ = cfg.enabled && cfg.max_resident_row_bytes > 0 && cfg.max_request_source_bytes > 0;
        stop_ = !enabled_;
        cancel_all_.store(false, std::memory_order_release);
        return enabled_;
    }

    // Drains all active encodes and clears all resident rows & conversation tables.
    // Callers should close active RequestSessions before shutdown (or shutdown waits for active_encodes == 0).
    void shutdown() noexcept {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            enabled_ = false;
            cancel_all_.store(true, std::memory_order_release);
        }
        std::unique_lock<std::mutex> lk(mu_);
        drain_cv_.wait(lk, [&] { return active_encodes_ == 0 && active_requests_ == 0; });
        row_index_.clear();
        lru_rows_.clear();
        requests_.clear();
        conversations_.clear();
        stats_.resident_row_bytes = 0;
        stats_.reserved_row_bytes = 0;
        stats_.resident_entry_count = 0;
        stats_.pinned_entry_count = 0;
        stats_.active_request_source_bytes = 0;
    }

    bool enabled() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return enabled_;
    }

    void set_allocation_fault_injector(LazyImageAllocFaultFn fn) {
        std::lock_guard<std::mutex> lk(mu_);
        alloc_fault_fn_ = std::move(fn);
    }

    void request_cancel() noexcept {
        cancel_all_.store(true, std::memory_order_release);
    }

    void clear_cancel() noexcept {
        cancel_all_.store(false, std::memory_order_release);
    }

    // Drops a single conversation's identity table and unpinned resident rows (e.g. on session close).
    void evict_conversation(ConversationId conv_id) noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        for (auto it = lru_rows_.begin(); it != lru_rows_.end(); ) {
            if (it->key.conv_id == conv_id && it->pin_count == 0) {
                stats_.resident_row_bytes -= it->row_bytes;
                row_index_.erase(it->key);
                it = lru_rows_.erase(it);
                ++stats_.evictions;
            } else {
                ++it;
            }
        }
        bool has_active_req = false;
        for (const auto& kv : requests_) {
            if (kv.second->conv_id == conv_id) {
                has_active_req = true;
                break;
            }
        }
        if (!has_active_req) {
            conversations_.erase(conv_id);
        }
    }

    // Opens a strictly request-local session for `conv_id`.
    RequestSession begin_request(ConversationId conv_id) {
        // Preconstruct state before mutating active_requests_.
        auto req_state = std::make_shared<RequestState>();
        req_state->conv_id = conv_id;

        std::lock_guard<std::mutex> lk(mu_);
        if (!enabled_ || stop_) return RequestSession{};
        if (alloc_fault_fn_) alloc_fault_fn_("begin_request_prealloc");

        const RequestId cand_id = next_req_id_ + 1;
        // Ensure conversation state exists and requests_ map has entry before incrementing counters.
        auto conv_it = conversations_.find(conv_id);
        if (conv_it == conversations_.end()) {
            ConversationState cs{};
            auto [ins_it, ok] = conversations_.emplace(conv_id, std::move(cs));
            (void)ok;
            conv_it = ins_it;
        }
        req_state->req_id = cand_id;
        auto [req_it, req_ok] = requests_.emplace(cand_id, std::move(req_state));
        if (!req_ok) return RequestSession{};

        next_req_id_ = cand_id;
        ++active_requests_;
        stats_.active_requests = active_requests_;
        return RequestSession(this, cand_id, conv_id);
    }

    // Registers an image span in the current request at [prompt_start, prompt_start + id.row_count).
    // Decoupled from row materialization: performs ZERO ViT encodes and ZERO FP32 row allocations!
    // If `source_bytes` is non-empty, retains it strictly request-locally under max_request_source_bytes.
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

        // Preconstruct request-local source copy OUTSIDE mu_ (if provided).
        std::vector<uint8_t> src_copy;
        if (!source_bytes.empty()) {
            src_copy.assign(source_bytes.begin(), source_bytes.end());
        }

        std::lock_guard<std::mutex> lk(mu_);
        if (!enabled_ || stop_) {
            out.status = LazyImageStatus::Disabled;
            return out;
        }
        auto req_it = requests_.find(session.request_id());
        if (req_it == requests_.end()) {
            out.status = LazyImageStatus::RequestClosed;
            return out;
        }
        RequestState& req = *req_it->second;
        if (req.spans.size() >= config_.max_spans_per_request) {
            out.status = LazyImageStatus::InvalidInput;
            return out;
        }

        // Enforce strictly request-local source cap BEFORE mutating request state.
        if (!src_copy.empty()) {
            if (src_copy.size() > config_.max_request_source_bytes ||
                src_copy.size() > config_.max_request_source_bytes - req.source_bytes) {
                ++stats_.source_budget_rejections;
                out.status = LazyImageStatus::SourceBudgetExceeded;
                return out;
            }
        }

        // Check overlap with existing spans in this request (spans must occupy disjoint prompt ranges).
        const size_t span_end = static_cast<size_t>(end_pos_u64);
        for (const auto& existing : req.spans) {
            if (prompt_start < existing.prompt_end && span_end > existing.prompt_start) {
                out.status = LazyImageStatus::InvalidInput;
                return out;
            }
        }

        if (alloc_fault_fn_) alloc_fault_fn_("register_span_prealloc");

        // Pre-reserve vector capacity BEFORE mutating conversation identity table for strong exception safety.
        req.spans.reserve(req.spans.size() + 1);

        ConversationState& conv = conversations_.at(req.conv_id);
        int32_t first_id = -1;
        bool reused = false;
        auto id_it = conv.identity_to_first_id.find(id);
        if (id_it != conv.identity_to_first_id.end()) {
            first_id = id_it->second;
            reused = true;
        } else {
            if (conv.identity_to_first_id.size() >= config_.max_identities_per_conversation) {
                out.status = LazyImageStatus::IdentitySpaceExhausted;
                return out;
            }
            if (conv.next_token_id + static_cast<int64_t>(id.row_count) > lazy_image_detail::kPictureTokenIdEnd) {
                out.status = LazyImageStatus::IdentitySpaceExhausted;
                return out;
            }
            first_id = static_cast<int32_t>(conv.next_token_id);
            // Insert before advancing next_token_id so strong exception safety holds.
            conv.identity_to_first_id.emplace(id, first_id);
            conv.next_token_id += id.row_count;
        }

        // Prepare span and push into request (if push throws, roll back newly inserted identity if needed).
        PromptSpan span{};
        span.identity = id;
        span.row_bytes = row_bytes;
        span.prompt_start = prompt_start;
        span.prompt_end = span_end;
        span.first_token_id = first_id;
        span.source_bytes = std::move(src_copy);

        const size_t added_src = span.source_bytes.size();
        const size_t idx = req.spans.size();
        req.spans.push_back(std::move(span));

        // Purely noexcept accounting updates.
        if (reused) ++stats_.identity_reuses;
        else ++stats_.identities_registered;
        req.source_bytes += added_src;
        stats_.active_request_source_bytes += added_src;
        stats_.peak_request_source_bytes = std::max(stats_.peak_request_source_bytes, stats_.active_request_source_bytes);

        out.status = LazyImageStatus::Ok;
        out.span_index = idx;
        out.first_token_id = first_id;
        out.row_count = id.row_count;
        out.reused_identity = reused;
        return out;
    }

    // Attaches (or replaces) request-local source bytes for a previously registered span — e.g. ONLY
    // for spans after the replay boundary, or on rollback replay.
    LazyImageStatus attach_span_source(const RequestSession& session,
                                       size_t span_index,
                                       std::span<const uint8_t> source_bytes) {
        if (!session.valid()) return LazyImageStatus::RequestClosed;
        if (source_bytes.empty()) return LazyImageStatus::InvalidInput;

        std::vector<uint8_t> copy(source_bytes.begin(), source_bytes.end());
        std::lock_guard<std::mutex> lk(mu_);
        if (!enabled_ || stop_) return LazyImageStatus::Disabled;
        auto req_it = requests_.find(session.request_id());
        if (req_it == requests_.end()) return LazyImageStatus::RequestClosed;
        RequestState& req = *req_it->second;
        if (span_index >= req.spans.size()) return LazyImageStatus::InvalidInput;

        const size_t old_sz = req.spans[span_index].source_bytes.size();
        const size_t base_used = req.source_bytes - old_sz;
        if (copy.size() > config_.max_request_source_bytes ||
            copy.size() > config_.max_request_source_bytes - base_used) {
            ++stats_.source_budget_rejections;
            return LazyImageStatus::SourceBudgetExceeded;
        }
        req.spans[span_index].source_bytes.swap(copy);
        req.source_bytes = base_used + req.spans[span_index].source_bytes.size();
        stats_.active_request_source_bytes =
            (stats_.active_request_source_bytes - old_sz) + req.spans[span_index].source_bytes.size();
        stats_.peak_request_source_bytes = std::max(stats_.peak_request_source_bytes, stats_.active_request_source_bytes);
        return LazyImageStatus::Ok;
    }

    // Computes checked prefix-span ownership at `replay_boundary` (can also be called again with an
    // earlier boundary on rollback replay!).
    // - Spans with prompt_end <= replay_boundary are marked prefix-covered (0 encodes, 0 row allocs).
    // - Spans with prompt_start < replay_boundary < prompt_end are flagged as straddling the boundary
    //   and still marked required so their uncovered suffix [replay_boundary, prompt_end) gets real rows.
    // - Spans with prompt_start >= replay_boundary are marked required.
    LazyImageReplayPlan plan_replay(const RequestSession& session, size_t replay_boundary) {
        LazyImageReplayPlan plan{};
        plan.requested_replay_boundary = replay_boundary;
        plan.effective_replay_boundary = replay_boundary;
        if (!session.valid()) {
            plan.status = LazyImageStatus::RequestClosed;
            return plan;
        }

        std::lock_guard<std::mutex> lk(mu_);
        if (!enabled_ || stop_) {
            plan.status = LazyImageStatus::Disabled;
            return plan;
        }
        auto req_it = requests_.find(session.request_id());
        if (req_it == requests_.end()) {
            plan.status = LazyImageStatus::RequestClosed;
            return plan;
        }
        RequestState& req = *req_it->second;
        if (req.planned && replay_boundary < req.replay_boundary) {
            ++stats_.rollback_replans;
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
                ++stats_.spans_skipped_prefix_covered;
            } else if (span.prompt_start < replay_boundary) {
                span.covered_by_prefix = false;
                span.straddles_boundary = true;
                span.required = true;
                ++plan.spans_straddling_boundary;
                ++plan.spans_requiring_rows;
                ++stats_.spans_straddling_handled;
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

    // Lazily acquires (and pins through last consumer in this request) all projected row slices
    // intersecting prompt chunk [chunk_start, chunk_end).
    // - Completely ignores spans strictly before replay_boundary (0 encodes, 0 allocations).
    // - Lazily invokes `encoder_fn` OUTSIDE mu_ ONLY for missing spans intersecting this chunk.
    // - Exception-safe: preconstructs all objects before mutating counters; RAII guards roll back
    //   reservations and active_encodes on error, wrong size, cancel, or thrown exception.
    LazyImageAcquireResult acquire_rows_for_chunk(const RequestSession& session,
                                                  size_t chunk_start,
                                                  size_t chunk_end,
                                                  const LazyImageEncoderFn& encoder_fn) {
        LazyImageAcquireResult res{};
        if (!session.valid()) {
            res.status = LazyImageStatus::RequestClosed;
            return res;
        }
        if (chunk_start >= chunk_end) {
            res.status = LazyImageStatus::Ok;
            return res;
        }

        // Snapshot which required spans intersect [chunk_start, chunk_end) AND clip to [replay_boundary, ...).
        struct NeedItem {
            size_t span_index = 0;
            LazyImageIdentity id{};
            size_t row_bytes = 0;
            size_t slice_prompt_start = 0;
            int32_t row_offset = 0;
            int32_t row_count = 0;
            bool span_ends_at_or_before_chunk = false;
        };
        std::vector<NeedItem> needed;
        ConversationId conv_id = 0;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (!enabled_ || stop_) {
                res.status = LazyImageStatus::Disabled;
                return res;
            }
            if (cancel_all_.load(std::memory_order_acquire)) {
                ++stats_.lazy_encodes_cancelled;
                res.status = LazyImageStatus::Cancelled;
                return res;
            }
            auto req_it = requests_.find(session.request_id());
            if (req_it == requests_.end()) {
                res.status = LazyImageStatus::RequestClosed;
                return res;
            }
            RequestState& req = *req_it->second;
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
                item.span_ends_at_or_before_chunk = (hi >= sp.prompt_end);
                needed.push_back(std::move(item));
            }
        }

        res.slices.reserve(needed.size());
        for (const auto& item : needed) {
            std::shared_ptr<const std::vector<float>> owner;
            bool encoded_now = false;
            const LazyImageStatus st = acquire_or_encode_one(
                session.request_id(), conv_id, item.span_index, item.id, item.row_bytes,
                encoder_fn, owner, encoded_now);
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
            slice.owner = std::move(owner);
            res.slices.push_back(std::move(slice));
        }

        res.status = LazyImageStatus::Ok;
        return res;
    }

    // Releases pins (and optionally drops request-local source bytes if `drop_sources` is true) for all
    // spans whose last consumer was at or before `consumed_pos`. Keeps spans with prompt_end > consumed_pos
    // pinned so multi-chunk images cannot be evicted mid-consumption!
    void release_consumed_before(const RequestSession& session,
                                 size_t consumed_pos,
                                 bool drop_sources = false) noexcept {
        if (!session.valid()) return;
        std::lock_guard<std::mutex> lk(mu_);
        auto req_it = requests_.find(session.request_id());
        if (req_it == requests_.end()) return;
        RequestState& req = *req_it->second;

        for (size_t i = 0; i < req.spans.size(); ++i) {
            auto& sp = req.spans[i];
            if (sp.prompt_end > consumed_pos) continue;
            if (sp.pinned) {
                unpin_row_locked(RowKey{req.conv_id, sp.identity});
                sp.pinned = false;
            }
            if (drop_sources && !sp.source_bytes.empty()) {
                const size_t freed = sp.source_bytes.size();
                sp.source_bytes.clear();
                sp.source_bytes.shrink_to_fit();
                req.source_bytes -= freed;
                stats_.active_request_source_bytes -= freed;
            }
        }
    }

    // Query whether projected rows are currently resident for `(conv_id, id)` (for testing eviction/isolation).
    bool has_resident_rows(ConversationId conv_id, const LazyImageIdentity& id) const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return row_index_.find(RowKey{conv_id, id}) != row_index_.end();
    }

    // Query whether an identity is registered in `conv_id` and return its stable `first_token_id`.
    std::optional<int32_t> lookup_identity_token_id(ConversationId conv_id,
                                                    const LazyImageIdentity& id) const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        auto cit = conversations_.find(conv_id);
        if (cit == conversations_.end()) return std::nullopt;
        auto it = cit->second.identity_to_first_id.find(id);
        if (it == cit->second.identity_to_first_id.end()) return std::nullopt;
        return it->second;
    }

    LazyImageCacheStats stats() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        LazyImageCacheStats s = stats_;
        s.resident_entry_count = lru_rows_.size();
        size_t pinned = 0;
        for (const auto& e : lru_rows_) {
            if (e.pin_count > 0) ++pinned;
        }
        s.pinned_entry_count = pinned;
        s.active_requests = active_requests_;
        s.active_encodes = active_encodes_;
        return s;
    }

private:
    struct RowKey {
        ConversationId conv_id = 0;
        LazyImageIdentity id{};
        bool operator==(const RowKey&) const = default;
    };

    struct RowKeyHash {
        size_t operator()(const RowKey& k) const noexcept {
            const size_t h = LazyImageIdentityHash{}(k.id);
            return lazy_image_detail::hash_combine(h, k.conv_id);
        }
    };

    struct ResidentRowEntry {
        RowKey key{};
        std::shared_ptr<const std::vector<float>> rows;
        size_t row_bytes = 0;
        size_t pin_count = 0;
    };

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
        std::vector<uint8_t> source_bytes; // STRICTLY REQUEST-LOCAL!
    };

    struct RequestState {
        RequestId req_id = 0;
        ConversationId conv_id = 0;
        bool planned = false;
        size_t replay_boundary = 0;
        size_t source_bytes = 0;
        std::vector<PromptSpan> spans;
    };

    struct ConversationState {
        int64_t next_token_id = lazy_image_detail::kPictureTokenId0;
        std::unordered_map<LazyImageIdentity, int32_t, LazyImageIdentityHash> identity_to_first_id;
    };

    void unpin_row_locked(const RowKey& rk) noexcept {
        auto it = row_index_.find(rk);
        if (it != row_index_.end() && it->second->pin_count > 0) {
            --it->second->pin_count;
        }
    }

    void end_request(RequestId req_id) noexcept {
        {
            std::lock_guard<std::mutex> lk(mu_);
            auto it = requests_.find(req_id);
            if (it == requests_.end()) return;
            RequestState& req = *it->second;
            // Unpin every span held by this request and wipe all request-local source bytes!
            for (auto& sp : req.spans) {
                if (sp.pinned) {
                    unpin_row_locked(RowKey{req.conv_id, sp.identity});
                    sp.pinned = false;
                }
                sp.source_bytes.clear();
            }
            stats_.active_request_source_bytes -= req.source_bytes;
            req.source_bytes = 0;
            requests_.erase(it);
            if (active_requests_ > 0) --active_requests_;
            stats_.active_requests = active_requests_;
        }
        drain_cv_.notify_all();
    }

    // Evicts UNPINNED LRU rows from tail until `resident + reserved + need <= max_resident_row_bytes`.
    // Never evicts any pinned entry (`pin_count > 0`) and performs zero allocations (100% noexcept).
    bool make_row_room_and_reserve_locked(size_t need_bytes) noexcept {
        auto fits = [&]() noexcept -> bool {
            uint64_t used = 0;
            if (!lazy_image_detail::checked_add_u64(stats_.resident_row_bytes, stats_.reserved_row_bytes, used)) {
                return false;
            }
            uint64_t total = 0;
            if (!lazy_image_detail::checked_add_u64(used, need_bytes, total)) {
                return false;
            }
            return total <= config_.max_resident_row_bytes;
        };

        while (!fits() && !lru_rows_.empty()) {
            bool evicted_one = false;
            for (auto rit = lru_rows_.rbegin(); rit != lru_rows_.rend(); ++rit) {
                if (rit->pin_count > 0) {
                    ++stats_.pinned_eviction_skips;
                    continue;
                }
                auto fwd = std::next(rit).base();
                stats_.resident_row_bytes -= fwd->row_bytes;
                row_index_.erase(fwd->key);
                lru_rows_.erase(fwd);
                ++stats_.evictions;
                evicted_one = true;
                break;
            }
            if (!evicted_one) break;
        }
        if (!fits()) return false;
        stats_.reserved_row_bytes += need_bytes;
        return true;
    }

    LazyImageStatus acquire_or_encode_one(RequestId req_id,
                                          ConversationId conv_id,
                                          size_t span_index,
                                          const LazyImageIdentity& id,
                                          size_t row_bytes,
                                          const LazyImageEncoderFn& encoder_fn,
                                          std::shared_ptr<const std::vector<float>>& out_owner,
                                          bool& encoded_now) {
        const RowKey rk{conv_id, id};
        std::vector<uint8_t> source_copy;
        LazyImageAllocFaultFn alloc_fn;

        // Pre-allocate std::list node & bucket capacity BEFORE incrementing reserved_row_bytes_ / active_encodes_!
        std::list<ResidentRowEntry> pending_node;
        bool committed_reservation = false;

        // Armed IMMEDIATELY upon incrementing reserved_row_bytes_ and active_encodes_ (zero throwing ops between).
        struct EncodeReservationGuard {
            LazyImageRowCache* self = nullptr;
            size_t reserved = 0;
            bool* committed = nullptr;
            bool armed = false;
            bool* threw_exception = nullptr;

            void arm(size_t bytes) noexcept {
                reserved = bytes;
                armed = true;
            }

            ~EncodeReservationGuard() {
                if (!armed) return;
                {
                    std::lock_guard<std::mutex> lk(self->mu_);
                    if (!(*committed)) {
                        self->stats_.reserved_row_bytes -= reserved;
                    }
                    if (*threw_exception) {
                        ++self->stats_.lazy_encodes_exceptions;
                        ++self->stats_.lazy_encodes_failed;
                    }
                    if (self->active_encodes_ > 0) --self->active_encodes_;
                    self->stats_.active_encodes = self->active_encodes_;
                }
                self->drain_cv_.notify_all();
            }
        };

        bool threw_exc = false;
        EncodeReservationGuard guard{this, 0, &committed_reservation, false, &threw_exc};

        // ---- Phase 1: Check resident cache hit; on miss, preconstruct & reserve budget ----
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (!enabled_ || stop_) return LazyImageStatus::Disabled;
            if (cancel_all_.load(std::memory_order_acquire)) {
                ++stats_.lazy_encodes_cancelled;
                return LazyImageStatus::Cancelled;
            }
            auto req_it = requests_.find(req_id);
            if (req_it == requests_.end()) return LazyImageStatus::RequestClosed;
            RequestState& req = *req_it->second;
            if (span_index >= req.spans.size()) return LazyImageStatus::InvalidInput;

            // Fast path: resident hit inside this conversation!
            auto hit = row_index_.find(rk);
            if (hit != row_index_.end()) {
                if (hit->second != lru_rows_.begin()) {
                    lru_rows_.splice(lru_rows_.begin(), lru_rows_, hit->second);
                }
                if (!req.spans[span_index].pinned) {
                    hit->second->pin_count += 1;
                    req.spans[span_index].pinned = true;
                }
                ++stats_.row_cache_hits;
                out_owner = hit->second->rows;
                encoded_now = false;
                return LazyImageStatus::Ok;
            }

            // Miss: verify oversize, encoder callback, and request-local source availability BEFORE reserving!
            if (row_bytes > config_.max_resident_row_bytes) {
                ++stats_.oversize_rejections;
                return LazyImageStatus::OversizeImage;
            }
            if (!encoder_fn) {
                ++stats_.lazy_encodes_failed;
                return LazyImageStatus::EncodeFailed;
            }
            if (req.spans[span_index].source_bytes.empty()) {
                ++stats_.missing_source_rejections;
                return LazyImageStatus::MissingSource;
            }

            // Preconstruct ALL potentially allocating objects BEFORE mutating counters or evicting!
            alloc_fn = alloc_fault_fn_;
            if (alloc_fn) alloc_fn("encode_prealloc");
            source_copy = req.spans[span_index].source_bytes;
            pending_node.emplace_back();
            pending_node.front().key = rk;
            pending_node.front().row_bytes = row_bytes;
            // Pre-reserve unordered_map capacity so Phase-3 insert will not need to rehash/allocate.
            row_index_.reserve(lru_rows_.size() + active_encodes_ + 2);

            if (!make_row_room_and_reserve_locked(row_bytes)) {
                ++stats_.row_budget_rejections;
                return LazyImageStatus::RowBudgetExceeded;
            }

            // Purely noexcept counter increments + immediate RAII guard arming!
            ++active_encodes_;
            stats_.active_encodes = active_encodes_;
            ++stats_.lazy_encodes_started;
            guard.arm(row_bytes);
        }

        // ---- Phase 2: Invoke lazy ViT+projector encoder OUTSIDE mu_ ----
        const size_t expected_floats = row_bytes / sizeof(float);
        auto encoded_vec = std::make_shared<std::vector<float>>();
        bool enc_ok = false;
        try {
            if (alloc_fn) alloc_fn("encode_buffer_alloc");
            if (cancel_all_.load(std::memory_order_acquire)) {
                std::lock_guard<std::mutex> lk(mu_);
                ++stats_.lazy_encodes_cancelled;
                return LazyImageStatus::Cancelled;
            }
            enc_ok = encoder_fn(id, std::span<const uint8_t>(source_copy.data(), source_copy.size()), *encoded_vec);
        } catch (...) {
            threw_exc = true;
            throw;
        }

        if (cancel_all_.load(std::memory_order_acquire)) {
            std::lock_guard<std::mutex> lk(mu_);
            ++stats_.lazy_encodes_cancelled;
            return LazyImageStatus::Cancelled;
        }
        if (!enc_ok) {
            std::lock_guard<std::mutex> lk(mu_);
            ++stats_.lazy_encodes_failed;
            return LazyImageStatus::EncodeFailed;
        }
        if (encoded_vec->size() != expected_floats) {
            std::lock_guard<std::mutex> lk(mu_);
            ++stats_.lazy_encodes_failed;
            return LazyImageStatus::InvalidEncodeOutput;
        }

        std::shared_ptr<const std::vector<float>> const_rows = std::move(encoded_vec);
        pending_node.front().rows = const_rows;

        // ---- Phase 3: Atomic publication + pinning ----
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (!enabled_ || stop_) return LazyImageStatus::Disabled;
            if (cancel_all_.load(std::memory_order_acquire)) {
                ++stats_.lazy_encodes_cancelled;
                return LazyImageStatus::Cancelled;
            }
            auto req_it = requests_.find(req_id);
            if (req_it == requests_.end()) return LazyImageStatus::RequestClosed;
            RequestState& req = *req_it->second;
            if (span_index >= req.spans.size()) return LazyImageStatus::InvalidInput;

            // Handle benign concurrent duplicate encode within the same conversation cleanly.
            auto existing = row_index_.find(rk);
            if (existing != row_index_.end()) {
                stats_.reserved_row_bytes -= row_bytes;
                committed_reservation = true;
                if (existing->second != lru_rows_.begin()) {
                    lru_rows_.splice(lru_rows_.begin(), lru_rows_, existing->second);
                }
                if (!req.spans[span_index].pinned) {
                    existing->second->pin_count += 1;
                    req.spans[span_index].pinned = true;
                }
                ++stats_.lazy_encodes_succeeded;
                out_owner = existing->second->rows;
                encoded_now = true;
                return LazyImageStatus::Ok;
            }

            // Insert index handle first (before noexcept splice) so strong exception safety holds.
            auto node_it = pending_node.begin();
            auto [idx_it, inserted] = row_index_.emplace(rk, node_it);
            (void)idx_it;
            if (!inserted) return LazyImageStatus::EncodeFailed;

            // Purely noexcept publication via std::list::splice!
            lru_rows_.splice(lru_rows_.begin(), pending_node);
            stats_.reserved_row_bytes -= row_bytes;
            stats_.resident_row_bytes += row_bytes;
            stats_.peak_resident_row_bytes = std::max(stats_.peak_resident_row_bytes, stats_.resident_row_bytes);
            committed_reservation = true;

            if (!req.spans[span_index].pinned) {
                lru_rows_.front().pin_count += 1;
                req.spans[span_index].pinned = true;
            }
            ++stats_.lazy_encodes_succeeded;
            out_owner = lru_rows_.front().rows;
            encoded_now = true;
            return LazyImageStatus::Ok;
        }
    }

    mutable std::mutex mu_;
    std::condition_variable drain_cv_;

    LazyImageRowCacheConfig config_{};
    bool enabled_ = false;
    bool stop_ = true;
    std::atomic<bool> cancel_all_{false};

    RequestId next_req_id_ = 0;
    size_t active_requests_ = 0;
    size_t active_encodes_ = 0;

    std::unordered_map<ConversationId, ConversationState> conversations_;
    std::unordered_map<RequestId, std::shared_ptr<RequestState>> requests_;
    std::list<ResidentRowEntry> lru_rows_;
    std::unordered_map<RowKey, std::list<ResidentRowEntry>::iterator, RowKeyHash> row_index_;

    LazyImageCacheStats stats_{};
    LazyImageAllocFaultFn alloc_fault_fn_;
};

} // namespace b70
