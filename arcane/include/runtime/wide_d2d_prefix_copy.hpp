#pragma once
// runtime/wide_d2d_prefix_copy.hpp — Stage 1 isolated, strictly opt-in (default-OFF),
// CPU-only Qwen4 wide-serving live-slot FP16 KV + recurrent-checkpoint D2D prefix copy
// state machine (#636). Pure C++20 stdlib header: zero SYCL/GPU dependencies, zero disk
// I/O, zero edits to qwen4_graph.hpp.
//
// Invariants enforced by construction:
//   1. Strictly opt-in (default-OFF): B70_WIDE_D2D_PREFIX_COPY stays disabled unless
//      explicitly enabled with valid bounded max_slots and max_copy_bytes; invalid env
//      values fail closed (enabled=false, invalid_env=true).
//   2. Immutable prefix-span pinning on donor live slot via move-only RAII DonorPinLease:
//        - While a DonorPinLease is alive on a donor slot, mutations (begin_slot_mutation),
//          resets (reset_slot), and evictions (evict_slot) CANNOT mutate or reclaim the
//          donor slot's GPU buffers; in FailIfPinned mode they refuse with DonorPinnedBusy
//          and mark the donor ineligible for any new D2D clones.
//   3. Exact recurrent/SSM checkpoint alignment at the prefix boundary:
//        - Cloning requires BOTH donor.kv_tokens >= prefix_len (matching prefix_hash) AND
//          donor.has_recurrent_ckpt_at_prefix && donor.recurrent_ckpt_len == prefix_len!
//        - Any mismatch (mutating/canceled/evicted donor, mode_epoch/kv_epoch mismatch,
//          prefix hash mismatch, or missing/misaligned recurrent checkpoint) fails closed
//          immediately with FallbackToHostCache and submits 0 D2D copies!
//   4. Explicit compute + BCS producer/consumer fences:
//        - Waits on WaitDonorComputeFenceFn(donor_compute_fence_id) BEFORE reading donor VRAM.
//        - Submits SubmitD2DCopyFn(donor_kv, target_kv, kv_bytes, donor_rec, target_rec, rec_bytes,
//          out_bcs_fence_id) OUTSIDE core_->mu_.
//        - Waits on WaitBcsCopyDoneFn(bcs_fence_id) BEFORE reporting copy completion.
//        - Any fence/copy failure or thrown exception rolls back the donor pin cleanly!
//   5. Foreign-handle & stale-epoch rejection on DonorPinLease / DonorPinToken with zero
//      state mutations, dedicated lifecycle_mu_ serializing configure()/shutdown(), and
//      zero-allocation rollback.

#include <algorithm>
#include <atomic>
#include <cctype>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace b70 {

namespace wide_d2d_detail {

inline uint64_t next_d2d_copier_instance_id() noexcept {
    static std::atomic<uint64_t> counter{0};
    return counter.fetch_add(1, std::memory_order_relaxed) + 1;
}

inline bool checked_add_u64(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    if (a > std::numeric_limits<uint64_t>::max() - b) return false;
    out = a + b;
    return true;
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

inline bool parse_strict_u64(const std::string& s, uint64_t& out) noexcept {
    if (s.empty()) return false;
    uint64_t acc = 0;
    for (char c : s) {
        if (c < '0' || c > '9') return false;
        const uint64_t d = static_cast<uint64_t>(c - '0');
        if (acc > (std::numeric_limits<uint64_t>::max() - d) / 10u) return false;
        acc = acc * 10u + d;
    }
    out = acc;
    return true;
}

} // namespace wide_d2d_detail

inline constexpr uint32_t kWideD2DDefaultMaxSlots = 64u;
inline constexpr uint32_t kWideD2DHardMaxSlots = 256u;
inline constexpr uint64_t kWideD2DDefaultMaxCopyBytes = 1024ull << 20; // 1 GiB (fits 32K FP16 KV + GDN ckpt)
inline constexpr uint64_t kWideD2DHardMaxCopyBytes = 4096ull << 20;    // 4 GiB ceiling

enum class WideD2DDrainMode : uint8_t {
    FailIfPinned = 0,
    WaitForPinned = 1
};

enum class WideD2DStatus : uint8_t {
    Ok = 0,
    Disabled = 1,
    InvalidConfig = 2,
    InvalidRequest = 3,
    FallbackToHostCache = 4,
    CopyOversize = 5,
    DonorPinnedBusy = 6,
    InvalidHandle = 7,
    ForeignCopierHandle = 8,
    StaleEpoch = 9,
    DonorComputeFenceFailed = 10,
    D2DCopyFailed = 11,
    BcsCopyFenceFailed = 12,
    BusyActivePins = 13,
    ShuttingDown = 14,
    AllocFailed = 15
};

inline constexpr const char* wide_d2d_status_name(WideD2DStatus s) noexcept {
    switch (s) {
        case WideD2DStatus::Ok: return "Ok";
        case WideD2DStatus::Disabled: return "Disabled";
        case WideD2DStatus::InvalidConfig: return "InvalidConfig";
        case WideD2DStatus::InvalidRequest: return "InvalidRequest";
        case WideD2DStatus::FallbackToHostCache: return "FallbackToHostCache";
        case WideD2DStatus::CopyOversize: return "CopyOversize";
        case WideD2DStatus::DonorPinnedBusy: return "DonorPinnedBusy";
        case WideD2DStatus::InvalidHandle: return "InvalidHandle";
        case WideD2DStatus::ForeignCopierHandle: return "ForeignCopierHandle";
        case WideD2DStatus::StaleEpoch: return "StaleEpoch";
        case WideD2DStatus::DonorComputeFenceFailed: return "DonorComputeFenceFailed";
        case WideD2DStatus::D2DCopyFailed: return "D2DCopyFailed";
        case WideD2DStatus::BcsCopyFenceFailed: return "BcsCopyFenceFailed";
        case WideD2DStatus::BusyActivePins: return "BusyActivePins";
        case WideD2DStatus::ShuttingDown: return "ShuttingDown";
        case WideD2DStatus::AllocFailed: return "AllocFailed";
    }
    return "Unknown";
}

struct WideD2DEnvConfig {
    bool enabled = false;
    bool invalid_env = false;
    uint32_t max_slots = kWideD2DDefaultMaxSlots;
    uint64_t max_copy_bytes = kWideD2DDefaultMaxCopyBytes;
};

inline WideD2DEnvConfig parse_wide_d2d_prefix_copy_env(const char* raw_on,
                                                       const char* raw_max_slots,
                                                       const char* raw_max_mib) {
    WideD2DEnvConfig cfg{};
    const std::string on_s = wide_d2d_detail::trim_ascii_lower(raw_on);
    if (on_s.empty() || on_s == "0" || on_s == "false" || on_s == "off" || on_s == "no") {
        cfg.enabled = false;
    } else if (on_s == "1" || on_s == "true" || on_s == "on" || on_s == "yes") {
        cfg.enabled = true;
    } else {
        cfg.enabled = false;
        cfg.invalid_env = true;
        return cfg;
    }

    const std::string sl_s = wide_d2d_detail::trim_ascii_lower(raw_max_slots);
    if (!sl_s.empty()) {
        uint64_t v = 0;
        if (!wide_d2d_detail::parse_strict_u64(sl_s, v) || v < 2u || v > kWideD2DHardMaxSlots) {
            cfg.enabled = false;
            cfg.invalid_env = true;
            return cfg;
        }
        cfg.max_slots = static_cast<uint32_t>(v);
    }

    const std::string mib_s = wide_d2d_detail::trim_ascii_lower(raw_max_mib);
    if (!mib_s.empty()) {
        uint64_t mib = 0;
        if (!wide_d2d_detail::parse_strict_u64(mib_s, mib) ||
            mib < 1u || (mib << 20) > kWideD2DHardMaxCopyBytes) {
            cfg.enabled = false;
            cfg.invalid_env = true;
            return cfg;
        }
        cfg.max_copy_bytes = mib << 20;
    }

    return cfg;
}

inline WideD2DEnvConfig parse_wide_d2d_prefix_copy_env() {
    return parse_wide_d2d_prefix_copy_env(
        std::getenv("B70_WIDE_D2D_PREFIX_COPY"),
        std::getenv("B70_WIDE_D2D_MAX_SLOTS"),
        std::getenv("B70_WIDE_D2D_MAX_COPY_MIB"));
}

struct WideD2DPrefixCopyConfig {
    bool enabled = false;
    uint32_t max_slots = kWideD2DDefaultMaxSlots;
    uint64_t max_copy_bytes = kWideD2DDefaultMaxCopyBytes;

    bool valid() const noexcept {
        if (!enabled) return true;
        return max_slots >= 2u && max_slots <= kWideD2DHardMaxSlots &&
               max_copy_bytes >= 1u && max_copy_bytes <= kWideD2DHardMaxCopyBytes;
    }
};

struct WideD2DBackend {
    // Wait until donor slot's producer compute kernel has finished writing its prefix KV & ckpt.
    std::function<bool(uint64_t donor_compute_fence_id)> wait_donor_compute_done;
    // Submit D2D copy of both FP16 KV prefix span and exact recurrent/SSM checkpoint into target slot.
    std::function<bool(uint64_t donor_kv_handle, uint64_t target_kv_handle, uint64_t kv_bytes,
                       uint64_t donor_rec_handle, uint64_t target_rec_handle, uint64_t rec_bytes,
                       uint64_t& out_bcs_fence_id)>
        submit_d2d_copy;
    // Wait until D2D BCS copy completes before target slot compute reads cloned state.
    std::function<bool(uint64_t bcs_fence_id)> wait_bcs_copy_done;
    // Optional pre-alloc fault injection hook.
    std::function<bool()> inject_prealloc_failure;

    bool valid() const noexcept {
        return static_cast<bool>(wait_donor_compute_done) &&
               static_cast<bool>(submit_d2d_copy) &&
               static_cast<bool>(wait_bcs_copy_done);
    }
};

struct DonorSlotDescriptor {
    uint32_t slot_id = 0;
    uint64_t mode_epoch = 0;
    uint64_t kv_epoch = 0;
    uint64_t kv_gpu_handle = 0;
    uint64_t kv_tokens = 0;
    uint64_t prefix_len = 0;
    uint64_t prefix_hash = 0;
    uint64_t kv_prefix_bytes = 0;
    bool has_recurrent_ckpt_at_prefix = false;
    uint64_t recurrent_ckpt_len = 0;
    uint64_t recurrent_ckpt_gpu_handle = 0;
    uint64_t recurrent_ckpt_bytes = 0;
    uint64_t donor_compute_fence_id = 0; // 0 if already drained, >0 if compute fence pending
};

struct WideD2DCloneRequest {
    uint32_t donor_slot_id = 0;
    uint32_t target_slot_id = 0;
    uint64_t expected_mode_epoch = 0;
    uint64_t expected_kv_epoch = 0;
    uint64_t prefix_len = 0;
    uint64_t prefix_hash = 0;
    uint64_t target_kv_gpu_handle = 0;
    uint64_t target_rec_gpu_handle = 0;

    bool valid() const noexcept {
        return donor_slot_id != target_slot_id &&
               expected_mode_epoch >= 1u &&
               expected_kv_epoch >= 1u &&
               prefix_len >= 1u &&
               prefix_hash != 0u &&
               target_kv_gpu_handle != 0u &&
               target_rec_gpu_handle != 0u;
    }
};

struct WideD2DCloneReceipt {
    uint32_t donor_slot_id = 0;
    uint32_t target_slot_id = 0;
    uint64_t prefix_len = 0;
    uint64_t kv_bytes_copied = 0;
    uint64_t recurrent_bytes_copied = 0;
    uint64_t bcs_fence_id = 0;
};

struct DonorPinToken {
    uint64_t copier_instance_id = 0;
    uint64_t copier_epoch = 0;
    uint64_t donor_incarnation = 0;
    uint64_t pin_generation = 0;
    uint32_t donor_slot_id = 0;
    uint64_t prefix_len = 0;
    uint64_t prefix_hash = 0;

    bool valid() const noexcept {
        return copier_instance_id != 0u && copier_epoch != 0u &&
               donor_incarnation != 0u && pin_generation != 0u &&
               prefix_len != 0u && prefix_hash != 0u;
    }
};

struct WideD2DMetrics {
    uint64_t registered_donors = 0;
    uint64_t active_donor_pins = 0;
    uint64_t clones_succeeded = 0;
    uint64_t fallback_to_host_cache = 0;
    uint64_t kv_bytes_copied = 0;
    uint64_t recurrent_bytes_copied = 0;
    uint64_t oversize_rejections = 0;
    uint64_t donor_busy_rejections = 0;
    uint64_t donor_compute_fences_waited = 0;
    uint64_t donor_compute_fence_failures = 0;
    uint64_t donor_compute_fence_exceptions = 0;
    uint64_t d2d_copy_failures = 0;
    uint64_t d2d_copy_exceptions = 0;
    uint64_t bcs_fences_waited = 0;
    uint64_t bcs_fence_failures = 0;
    uint64_t bcs_fence_exceptions = 0;
    uint64_t foreign_handle_rejections = 0;
    uint64_t stale_epoch_rejections = 0;
    uint64_t alloc_failures = 0;
    uint64_t epoch = 0;
    bool enabled = false;
};

class WideD2DPrefixCopier;

namespace wide_d2d_detail {

struct DonorRecord {
    DonorSlotDescriptor desc{};
    uint64_t donor_incarnation = 0;
    uint64_t pin_generation = 0;
    bool alive = false;
    bool mutating = false;
    bool canceled_or_evicted = false;
    uint64_t active_pins = 0;
};

struct CopierCore {
    const uint64_t instance_id = next_d2d_copier_instance_id();

    mutable std::mutex mu;
    std::condition_variable state_cv;

    bool enabled = false;
    bool closing = false;
    uint64_t epoch = 1;
    uint32_t max_slots = 0;
    uint64_t max_copy_bytes = 0;
    uint64_t next_donor_incarnation = 0;
    uint64_t next_pin_generation = 0;
    uint64_t active_pins_total = 0;
    uint64_t inflight_copies = 0;

    WideD2DBackend backend{};
    std::unordered_map<uint32_t, std::shared_ptr<DonorRecord>> donors;
    WideD2DMetrics metrics{};

    void release_donor_pin_noexcept(const std::shared_ptr<DonorRecord>& rec) noexcept {
        if (!rec) return;
        std::lock_guard<std::mutex> lk(mu);
        if (rec->active_pins > 0) --rec->active_pins;
        if (active_pins_total > 0) --active_pins_total;
        metrics.active_donor_pins = active_pins_total;
        state_cv.notify_all();
    }
};

} // namespace wide_d2d_detail

// Move-only RAII pin holding a live donor slot's prefix KV + recurrent checkpoint immutable
// while D2D copy reads from it.
class DonorPinLease {
public:
    DonorPinLease() noexcept = default;
    DonorPinLease(const DonorPinLease&) = delete;
    DonorPinLease& operator=(const DonorPinLease&) = delete;

    DonorPinLease(DonorPinLease&& other) noexcept
        : core_(std::move(other.core_)),
          rec_(std::move(other.rec_)),
          copier_instance_id_(other.copier_instance_id_),
          copier_epoch_(other.copier_epoch_),
          donor_incarnation_(other.donor_incarnation_),
          pin_generation_(other.pin_generation_),
          donor_slot_id_(other.donor_slot_id_),
          prefix_len_(other.prefix_len_),
          prefix_hash_(other.prefix_hash_) {
        other.clear_fields_noexcept();
    }

    DonorPinLease& operator=(DonorPinLease&& other) noexcept {
        if (this != &other) {
            release();
            core_ = std::move(other.core_);
            rec_ = std::move(other.rec_);
            copier_instance_id_ = other.copier_instance_id_;
            copier_epoch_ = other.copier_epoch_;
            donor_incarnation_ = other.donor_incarnation_;
            pin_generation_ = other.pin_generation_;
            donor_slot_id_ = other.donor_slot_id_;
            prefix_len_ = other.prefix_len_;
            prefix_hash_ = other.prefix_hash_;
            other.clear_fields_noexcept();
        }
        return *this;
    }

    ~DonorPinLease() noexcept {
        release();
    }

    bool valid() const noexcept {
        return core_ != nullptr && rec_ != nullptr &&
               donor_incarnation_ != 0u && pin_generation_ != 0u && prefix_len_ != 0u;
    }

    explicit operator bool() const noexcept { return valid(); }

    uint64_t copier_instance_id() const noexcept { return copier_instance_id_; }
    uint64_t copier_epoch() const noexcept { return copier_epoch_; }
    uint64_t donor_incarnation() const noexcept { return donor_incarnation_; }
    uint64_t pin_generation() const noexcept { return pin_generation_; }
    uint32_t donor_slot_id() const noexcept { return donor_slot_id_; }
    uint64_t prefix_len() const noexcept { return prefix_len_; }
    uint64_t prefix_hash() const noexcept { return prefix_hash_; }

    DonorPinToken token() const noexcept {
        if (!valid()) return {};
        return DonorPinToken{
            copier_instance_id_, copier_epoch_, donor_incarnation_, pin_generation_,
            donor_slot_id_, prefix_len_, prefix_hash_};
    }

    void release() noexcept {
        if (core_ && rec_) {
            core_->release_donor_pin_noexcept(rec_);
        }
        rec_.reset();
        core_.reset();
        clear_fields_noexcept();
    }

private:
    friend class WideD2DPrefixCopier;

    DonorPinLease(std::shared_ptr<wide_d2d_detail::CopierCore> core,
                  std::shared_ptr<wide_d2d_detail::DonorRecord> rec,
                  uint64_t instance_id,
                  uint64_t epoch,
                  uint64_t donor_incarnation,
                  uint64_t pin_generation,
                  uint32_t donor_slot_id,
                  uint64_t prefix_len,
                  uint64_t prefix_hash) noexcept
        : core_(std::move(core)),
          rec_(std::move(rec)),
          copier_instance_id_(instance_id),
          copier_epoch_(epoch),
          donor_incarnation_(donor_incarnation),
          pin_generation_(pin_generation),
          donor_slot_id_(donor_slot_id),
          prefix_len_(prefix_len),
          prefix_hash_(prefix_hash) {}

    void clear_fields_noexcept() noexcept {
        copier_instance_id_ = 0;
        copier_epoch_ = 0;
        donor_incarnation_ = 0;
        pin_generation_ = 0;
        donor_slot_id_ = 0;
        prefix_len_ = 0;
        prefix_hash_ = 0;
    }

    std::shared_ptr<wide_d2d_detail::CopierCore> core_;
    std::shared_ptr<wide_d2d_detail::DonorRecord> rec_;
    uint64_t copier_instance_id_ = 0;
    uint64_t copier_epoch_ = 0;
    uint64_t donor_incarnation_ = 0;
    uint64_t pin_generation_ = 0;
    uint32_t donor_slot_id_ = 0;
    uint64_t prefix_len_ = 0;
    uint64_t prefix_hash_ = 0;
};

class WideD2DPrefixCopier {
public:
    WideD2DPrefixCopier()
        : core_(std::make_shared<wide_d2d_detail::CopierCore>()) {}

    WideD2DPrefixCopier(const WideD2DPrefixCopier&) = delete;
    WideD2DPrefixCopier& operator=(const WideD2DPrefixCopier&) = delete;

    ~WideD2DPrefixCopier() noexcept {
        try {
            (void)shutdown(WideD2DDrainMode::FailIfPinned);
        } catch (...) {
            // Destructor must remain noexcept.
        }
    }

    uint64_t instance_id() const noexcept { return core_->instance_id; }

    uint64_t epoch() const noexcept {
        std::lock_guard<std::mutex> lk(core_->mu);
        return core_->epoch;
    }

    bool enabled() const noexcept {
        std::lock_guard<std::mutex> lk(core_->mu);
        return core_->enabled && !core_->closing;
    }

    WideD2DMetrics metrics() const noexcept {
        std::lock_guard<std::mutex> lk(core_->mu);
        WideD2DMetrics m = core_->metrics;
        m.registered_donors = core_->donors.size();
        m.active_donor_pins = core_->active_pins_total;
        m.epoch = core_->epoch;
        m.enabled = core_->enabled && !core_->closing;
        return m;
    }

    // Serialized by lifecycle_mu_. Drains active pins/copies before installing new config.
    WideD2DStatus configure(const WideD2DPrefixCopyConfig& cfg,
                            WideD2DBackend backend,
                            WideD2DDrainMode drain_mode = WideD2DDrainMode::FailIfPinned) {
        if (!cfg.valid()) return WideD2DStatus::InvalidConfig;
        if (cfg.enabled && !backend.valid()) return WideD2DStatus::InvalidConfig;

        std::lock_guard<std::mutex> life_lk(lifecycle_mu_);
        WideD2DStatus drain_st = drain_under_lifecycle_locked(drain_mode, /*mark_disabled=*/false);
        if (drain_st != WideD2DStatus::Ok) return drain_st;

        std::lock_guard<std::mutex> lk(core_->mu);
        if (cfg.enabled) {
            try {
                if (backend.inject_prealloc_failure && backend.inject_prealloc_failure()) {
                    ++core_->metrics.alloc_failures;
                    return WideD2DStatus::AllocFailed;
                }
                core_->donors.reserve(static_cast<size_t>(cfg.max_slots) * 2u + 8u);
            } catch (...) {
                ++core_->metrics.alloc_failures;
                return WideD2DStatus::AllocFailed;
            }
        }
        core_->enabled = cfg.enabled;
        core_->closing = false;
        core_->max_slots = cfg.enabled ? cfg.max_slots : 0u;
        core_->max_copy_bytes = cfg.enabled ? cfg.max_copy_bytes : 0u;
        core_->backend = std::move(backend);
        ++core_->epoch;
        core_->state_cv.notify_all();
        return WideD2DStatus::Ok;
    }

    WideD2DStatus shutdown(WideD2DDrainMode drain_mode = WideD2DDrainMode::FailIfPinned) {
        std::lock_guard<std::mutex> life_lk(lifecycle_mu_);
        return drain_under_lifecycle_locked(drain_mode, /*mark_disabled=*/true);
    }

    // Publish or refresh a live donor slot descriptor (refuses if slot is currently pinned!).
    WideD2DStatus publish_donor_slot(const DonorSlotDescriptor& desc) {
        if (desc.kv_gpu_handle == 0u || desc.mode_epoch == 0u || desc.kv_epoch == 0u) {
            return WideD2DStatus::InvalidRequest;
        }
        std::shared_ptr<wide_d2d_detail::DonorRecord> fresh_rec;
        try {
            bool inject_fail = false;
            {
                std::lock_guard<std::mutex> lk(core_->mu);
                if (core_->backend.inject_prealloc_failure) inject_fail = core_->backend.inject_prealloc_failure();
            }
            if (inject_fail) {
                std::lock_guard<std::mutex> lk(core_->mu);
                ++core_->metrics.alloc_failures;
                return WideD2DStatus::AllocFailed;
            }
            fresh_rec = std::make_shared<wide_d2d_detail::DonorRecord>();
            fresh_rec->desc = desc;
            fresh_rec->alive = true;
        } catch (...) {
            std::lock_guard<std::mutex> lk(core_->mu);
            ++core_->metrics.alloc_failures;
            return WideD2DStatus::AllocFailed;
        }

        std::lock_guard<std::mutex> lk(core_->mu);
        if (!core_->enabled) return WideD2DStatus::Disabled;
        if (core_->closing) return WideD2DStatus::ShuttingDown;
        if (desc.slot_id >= core_->max_slots) return WideD2DStatus::InvalidRequest;

        auto it = core_->donors.find(desc.slot_id);
        if (it != core_->donors.end()) {
            if (it->second->active_pins > 0) {
                ++core_->metrics.donor_busy_rejections;
                return WideD2DStatus::DonorPinnedBusy;
            }
            it->second->desc = desc;
            it->second->donor_incarnation = ++core_->next_donor_incarnation;
            it->second->pin_generation = 0;
            it->second->alive = true;
            it->second->mutating = false;
            it->second->canceled_or_evicted = false;
            return WideD2DStatus::Ok;
        }
        try {
            fresh_rec->donor_incarnation = ++core_->next_donor_incarnation;
            core_->donors.emplace(desc.slot_id, std::move(fresh_rec));
        } catch (...) {
            ++core_->metrics.alloc_failures;
            return WideD2DStatus::AllocFailed;
        }
        return WideD2DStatus::Ok;
    }

    // Mark a donor slot as mutating / canceled / evicted. If any DonorPinLease is currently active
    // on that donor, refuses mutation fail-closed with DonorPinnedBusy (while marking the slot
    // ineligible for any new D2D clones!).
    WideD2DStatus begin_slot_mutation(uint32_t slot_id) noexcept {
        std::lock_guard<std::mutex> lk(core_->mu);
        auto it = core_->donors.find(slot_id);
        if (it == core_->donors.end()) return WideD2DStatus::Ok;
        it->second->mutating = true;
        if (it->second->active_pins > 0) {
            ++core_->metrics.donor_busy_rejections;
            return WideD2DStatus::DonorPinnedBusy;
        }
        return WideD2DStatus::Ok;
    }

    WideD2DStatus evict_or_cancel_slot(uint32_t slot_id) noexcept {
        std::lock_guard<std::mutex> lk(core_->mu);
        auto it = core_->donors.find(slot_id);
        if (it == core_->donors.end()) return WideD2DStatus::Ok;
        it->second->canceled_or_evicted = true;
        it->second->alive = false;
        if (it->second->active_pins > 0) {
            ++core_->metrics.donor_busy_rejections;
            return WideD2DStatus::DonorPinnedBusy;
        }
        core_->donors.erase(it);
        return WideD2DStatus::Ok;
    }

    // Acquire an explicit RAII DonorPinLease validating immutable prefix & exact recurrent alignment.
    WideD2DStatus pin_donor_prefix(const WideD2DCloneRequest& req, DonorPinLease& out_pin) noexcept {
        out_pin.release();
        if (!req.valid()) return WideD2DStatus::InvalidRequest;

        std::lock_guard<std::mutex> lk(core_->mu);
        if (!core_->enabled) return WideD2DStatus::Disabled;
        if (core_->closing) return WideD2DStatus::ShuttingDown;
        if (req.donor_slot_id >= core_->max_slots || req.target_slot_id >= core_->max_slots) {
            return WideD2DStatus::InvalidRequest;
        }

        auto it = core_->donors.find(req.donor_slot_id);
        if (it == core_->donors.end()) {
            ++core_->metrics.fallback_to_host_cache;
            return WideD2DStatus::FallbackToHostCache;
        }
        const auto& rec = it->second;
        const auto& d = rec->desc;

        // Fail closed cleanly to HostPrefixCache on ANY eligibility, epoch, or recurrent-boundary mismatch!
        const bool donor_eligible =
            rec->alive && !rec->mutating && !rec->canceled_or_evicted &&
            d.mode_epoch == req.expected_mode_epoch &&
            d.kv_epoch == req.expected_kv_epoch &&
            d.kv_tokens >= req.prefix_len &&
            d.prefix_len == req.prefix_len &&
            d.prefix_hash == req.prefix_hash &&
            d.kv_prefix_bytes >= 1u &&
            d.has_recurrent_ckpt_at_prefix &&
            d.recurrent_ckpt_len == req.prefix_len &&
            d.recurrent_ckpt_gpu_handle != 0u &&
            d.recurrent_ckpt_bytes >= 1u;

        if (!donor_eligible) {
            ++core_->metrics.fallback_to_host_cache;
            return WideD2DStatus::FallbackToHostCache;
        }

        uint64_t total_bytes = 0;
        if (!wide_d2d_detail::checked_add_u64(d.kv_prefix_bytes, d.recurrent_ckpt_bytes, total_bytes) ||
            total_bytes > core_->max_copy_bytes) {
            ++core_->metrics.oversize_rejections;
            return WideD2DStatus::CopyOversize;
        }

        if (rec->active_pins == 0u) {
            rec->pin_generation = ++core_->next_pin_generation;
        }
        ++rec->active_pins;
        ++core_->active_pins_total;
        core_->metrics.active_donor_pins = core_->active_pins_total;
        out_pin = DonorPinLease(
            core_, rec, core_->instance_id, core_->epoch,
            rec->donor_incarnation, rec->pin_generation,
            req.donor_slot_id, req.prefix_len, req.prefix_hash);
        return WideD2DStatus::Ok;
    }

    // End-to-end live-slot D2D prefix clone:
    //   1. Acquires RAII DonorPinLease (fails closed to FallbackToHostCache on any mismatch!).
    //   2. Copies backend inside try/catch BEFORE incrementing inflight_copies!
    //   3. Waits on WaitDonorComputeFenceFn if donor has pending compute fence.
    //   4. Submits D2D copy of FP16 KV prefix + aligned recurrent/SSM checkpoint; if submit fails
    //      or throws AFTER writing a nonzero partial bcs_fence_id, drains wait_bcs_copy_done BEFORE
    //      releasing the donor pin so donor VRAM is never unpinned with an in-flight BCS DMA!
    //   5. Waits on WaitBcsCopyDoneFn before releasing pin and returning WideD2DCloneReceipt.
    WideD2DStatus clone_prefix_d2d(const WideD2DCloneRequest& req, WideD2DCloneReceipt& out_receipt) {
        out_receipt = {};
        DonorPinLease pin;
        WideD2DStatus pin_st = pin_donor_prefix(req, pin);
        if (pin_st != WideD2DStatus::Ok) return pin_st;

        DonorSlotDescriptor d_copy{};
        WideD2DBackend backend_copy{};
        {
            std::lock_guard<std::mutex> lk(core_->mu);
            try {
                backend_copy = core_->backend;
            } catch (...) {
                ++core_->metrics.alloc_failures;
                return WideD2DStatus::AllocFailed;
            }
            d_copy = pin.rec_->desc;
            ++core_->inflight_copies;
        }

        // RAII guard ensures inflight_copies decrements and notifies on every exit path!
        struct InflightGuard {
            std::shared_ptr<wide_d2d_detail::CopierCore> core;
            ~InflightGuard() noexcept {
                if (core) {
                    std::lock_guard<std::mutex> lk(core->mu);
                    if (core->inflight_copies > 0) --core->inflight_copies;
                    core->state_cv.notify_all();
                }
            }
        } inflight_guard{core_};

        // Step 1: Wait on donor compute fence BEFORE reading donor VRAM!
        if (d_copy.donor_compute_fence_id != 0u) {
            bool ok = false;
            bool threw = false;
            try {
                ok = backend_copy.wait_donor_compute_done(d_copy.donor_compute_fence_id);
            } catch (...) {
                ok = false;
                threw = true;
            }
            std::lock_guard<std::mutex> lk(core_->mu);
            if (!ok) {
                ++core_->metrics.donor_compute_fence_failures;
                if (threw) ++core_->metrics.donor_compute_fence_exceptions;
                return WideD2DStatus::DonorComputeFenceFailed;
            }
            ++core_->metrics.donor_compute_fences_waited;
        }

        // Step 2: Submit D2D copy of KV prefix + aligned recurrent checkpoint OUTSIDE core_->mu!
        uint64_t bcs_fence_id = 0;
        bool copy_ok = false;
        bool copy_threw = false;
        try {
            copy_ok = backend_copy.submit_d2d_copy(
                          d_copy.kv_gpu_handle,
                          req.target_kv_gpu_handle,
                          d_copy.kv_prefix_bytes,
                          d_copy.recurrent_ckpt_gpu_handle,
                          req.target_rec_gpu_handle,
                          d_copy.recurrent_ckpt_bytes,
                          bcs_fence_id) &&
                      (bcs_fence_id != 0u);
        } catch (...) {
            copy_ok = false;
            copy_threw = true;
            // Do NOT zero bcs_fence_id: if backend submitted DMA and wrote a nonzero fence
            // before returning false or throwing, we MUST drain wait_bcs_copy_done while
            // DonorPinLease still protects donor VRAM!
        }
        if (!copy_ok) {
            if (bcs_fence_id != 0u) {
                bool partial_bcs_ok = false;
                bool partial_bcs_threw = false;
                try {
                    partial_bcs_ok = backend_copy.wait_bcs_copy_done(bcs_fence_id);
                } catch (...) {
                    partial_bcs_ok = false;
                    partial_bcs_threw = true;
                }
                std::lock_guard<std::mutex> lk(core_->mu);
                if (partial_bcs_ok) {
                    ++core_->metrics.bcs_fences_waited;
                } else {
                    ++core_->metrics.bcs_fence_failures;
                    if (partial_bcs_threw) ++core_->metrics.bcs_fence_exceptions;
                }
            }
            std::lock_guard<std::mutex> lk(core_->mu);
            ++core_->metrics.d2d_copy_failures;
            if (copy_threw) ++core_->metrics.d2d_copy_exceptions;
            return WideD2DStatus::D2DCopyFailed;
        }

        // Step 3: Wait on BCS D2D copy-done fence BEFORE returning receipt (donor stays pinned until done!).
        bool bcs_ok = false;
        bool bcs_threw = false;
        try {
            bcs_ok = backend_copy.wait_bcs_copy_done(bcs_fence_id);
        } catch (...) {
            bcs_ok = false;
            bcs_threw = true;
        }
        if (!bcs_ok) {
            std::lock_guard<std::mutex> lk(core_->mu);
            ++core_->metrics.bcs_fence_failures;
            if (bcs_threw) ++core_->metrics.bcs_fence_exceptions;
            return WideD2DStatus::BcsCopyFenceFailed;
        }

        {
            std::lock_guard<std::mutex> lk(core_->mu);
            ++core_->metrics.bcs_fences_waited;
            ++core_->metrics.clones_succeeded;
            core_->metrics.kv_bytes_copied += d_copy.kv_prefix_bytes;
            core_->metrics.recurrent_bytes_copied += d_copy.recurrent_ckpt_bytes;
        }

        out_receipt = WideD2DCloneReceipt{
            req.donor_slot_id,
            req.target_slot_id,
            req.prefix_len,
            d_copy.kv_prefix_bytes,
            d_copy.recurrent_ckpt_bytes,
            bcs_fence_id
        };
        return WideD2DStatus::Ok;
    }

    // Foreign-copier, stale-epoch, and monotonic donor_incarnation + pin_generation ABA validation.
    WideD2DStatus validate_pin(const DonorPinLease& pin) const noexcept {
        if (!pin.valid()) return WideD2DStatus::InvalidHandle;
        std::lock_guard<std::mutex> lk(core_->mu);
        if (pin.copier_instance_id() != core_->instance_id) {
            ++core_->metrics.foreign_handle_rejections;
            return WideD2DStatus::ForeignCopierHandle;
        }
        if (pin.copier_epoch() != core_->epoch) {
            ++core_->metrics.stale_epoch_rejections;
            return WideD2DStatus::StaleEpoch;
        }
        auto it = core_->donors.find(pin.donor_slot_id());
        if (it == core_->donors.end() ||
            it->second != pin.rec_ ||
            it->second->active_pins == 0u ||
            it->second->donor_incarnation != pin.donor_incarnation() ||
            it->second->pin_generation != pin.pin_generation()) {
            return WideD2DStatus::InvalidHandle;
        }
        return WideD2DStatus::Ok;
    }

    WideD2DStatus validate_token(const DonorPinToken& tok) const noexcept {
        if (!tok.valid()) return WideD2DStatus::InvalidHandle;
        std::lock_guard<std::mutex> lk(core_->mu);
        if (tok.copier_instance_id != core_->instance_id) {
            ++core_->metrics.foreign_handle_rejections;
            return WideD2DStatus::ForeignCopierHandle;
        }
        if (tok.copier_epoch != core_->epoch) {
            ++core_->metrics.stale_epoch_rejections;
            return WideD2DStatus::StaleEpoch;
        }
        auto it = core_->donors.find(tok.donor_slot_id);
        if (it == core_->donors.end() ||
            it->second->active_pins == 0u ||
            it->second->donor_incarnation != tok.donor_incarnation ||
            it->second->pin_generation != tok.pin_generation ||
            it->second->desc.prefix_len != tok.prefix_len ||
            it->second->desc.prefix_hash != tok.prefix_hash) {
            return WideD2DStatus::InvalidHandle;
        }
        return WideD2DStatus::Ok;
    }

    WideD2DStatus release_pin(DonorPinLease& pin) noexcept {
        if (!pin.valid()) return WideD2DStatus::InvalidHandle;
        {
            std::lock_guard<std::mutex> lk(core_->mu);
            if (pin.copier_instance_id() != core_->instance_id) {
                ++core_->metrics.foreign_handle_rejections;
                return WideD2DStatus::ForeignCopierHandle;
            }
            if (pin.copier_epoch() != core_->epoch) {
                ++core_->metrics.stale_epoch_rejections;
                return WideD2DStatus::StaleEpoch;
            }
        }
        pin.release();
        return WideD2DStatus::Ok;
    }

private:
    WideD2DStatus drain_under_lifecycle_locked(WideD2DDrainMode drain_mode, bool mark_disabled) {
        std::unique_lock<std::mutex> lk(core_->mu);
        if (drain_mode == WideD2DDrainMode::FailIfPinned) {
            if (core_->active_pins_total > 0) return WideD2DStatus::BusyActivePins;
            core_->closing = true;
            core_->state_cv.notify_all();
            core_->state_cv.wait(lk, [&] { return core_->inflight_copies == 0; });
            if (core_->active_pins_total > 0) {
                core_->closing = false;
                core_->state_cv.notify_all();
                return WideD2DStatus::BusyActivePins;
            }
        } else {
            core_->closing = true;
            core_->state_cv.notify_all();
            core_->state_cv.wait(lk, [&] {
                return core_->active_pins_total == 0 && core_->inflight_copies == 0;
            });
        }
        core_->donors.clear();
        if (mark_disabled) {
            core_->enabled = false;
            core_->closing = false;
            ++core_->epoch;
        } else {
            core_->closing = false;
        }
        core_->state_cv.notify_all();
        return WideD2DStatus::Ok;
    }

    mutable std::mutex lifecycle_mu_;
    std::shared_ptr<wide_d2d_detail::CopierCore> core_;
};

} // namespace b70
