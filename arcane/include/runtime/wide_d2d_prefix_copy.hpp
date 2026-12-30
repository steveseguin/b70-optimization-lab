#pragma once
// runtime/wide_d2d_prefix_copy.hpp — Stage 1 isolated, strictly opt-in (default-OFF),
// CPU-only Qwen4 wide-serving live-slot FP16 KV + recurrent-checkpoint D2D prefix copy
// state machine (#636). Pure C++20 stdlib header: zero SYCL/GPU dependencies, zero disk
// I/O, zero edits to qwen4_graph.hpp.
//
// Stage 1 Scope Clarification:
//   Explicitly distinguishes `RecurrentRestoreMode::GpuD2DRecurrentCopy` (both FP16 KV
//   prefix and aligned recurrent/SSM checkpoint copied D2D on GPU) from
//   `RecurrentRestoreMode::HostRecurrentRestore` (FP16 KV prefix copied D2D while recurrent
//   state is restored from host checkpoint).
//
// Invariants enforced by construction:
//   1. Strictly opt-in (default-OFF): B70_WIDE_D2D_PREFIX_COPY stays disabled unless
//      explicitly enabled with valid bounded max_slots and max_copy_bytes; invalid env
//      values fail closed (enabled=false, invalid_env=true).
//   2. Immutable prefix-span pinning on donor live slot via move-only RAII DonorPinLease,
//      PLUS exclusive target-slot write lease preventing concurrent clones to the same target
//      and rejecting donor-vs-target or KV-vs-recurrent handle/range aliasing.
//   3. Exact recurrent/SSM checkpoint alignment at the prefix boundary & capture provenance:
//      cloning requires mode_epoch/kv_epoch/prefix_hash match, kv_tokens >= prefix_len, and
//      (for GpuD2DRecurrentCopy) exact recurrent_ckpt_len == prefix_len; any mismatch fails
//      closed with FallbackToHostCache and submits 0 D2D copies.
//   4. Pre-allocated private per-transaction quarantine record BEFORE DMA submission:
//        - Guaranteed no-submit (`submit_d2d_copy` returns false with `bcs_fence_id == 0`,
//          no throw) releases donor pin & target lease cleanly with zero quarantine and restores
//          any previously detached target donor descriptor.
//        - Target-as-donor admission immediately invalidates/detaches any existing target donor
//          descriptor BEFORE any possible write, restoring it ONLY on proven guaranteed no-submit,
//          quarantining on unknown/failed completion, and atomically publishing a fresh target
//          donor identity only after fence + GPU recurrent copy complete.
//        - Failed/thrown `wait_bcs_copy_done` OR unknown post-submit failure (`bcs_fence_id == 0`
//          with throw or true return) splices the pre-allocated quarantine record (0-alloc noexcept)
//          pinning BOTH donor AND target slots & handles until `drain_quarantine()` confirms
//          either the specific BCS fence (`bcs_fence_id != 0`) or an explicit full GPU context
//          drain (`bcs_fence_id == 0`). Quarantine records remain visible, charged, pinned, and
//          epoch-bound inside core state throughout blocking drain callbacks (never detached into
//          an invisible local batch), refusing mutation/republish/evict/configure/shutdown/
//          alternate-slot handle reuse/host-fallback until confirmed drain completes!
//   5. Foreign-handle & stale-epoch rejection on DonorPinLease / DonorPinToken with zero
//      state mutations, dedicated lifecycle_mu_ serializing configure()/shutdown().

#include <algorithm>
#include <atomic>
#include <cctype>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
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

inline bool ranges_overlap_or_overflow(uint64_t base_a, uint64_t len_a,
                                       uint64_t base_b, uint64_t len_b) noexcept {
    if (base_a == 0u || base_b == 0u) return false;
    if (base_a == base_b) return true;
    uint64_t end_a = 0u, end_b = 0u;
    if (!checked_add_u64(base_a, std::max<uint64_t>(1u, len_a), end_a)) return true;
    if (!checked_add_u64(base_b, std::max<uint64_t>(1u, len_b), end_b)) return true;
    return base_a < end_b && base_b < end_a;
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
inline constexpr uint64_t kWideD2DDefaultMaxCopyBytes = 1024ull << 20; // 1 GiB
inline constexpr uint64_t kWideD2DHardMaxCopyBytes = 4096ull << 20;    // 4 GiB ceiling

enum class WideD2DDrainMode : uint8_t {
    FailIfPinned = 0,
    WaitForPinned = 1
};

enum class RecurrentRestoreMode : uint8_t {
    GpuD2DRecurrentCopy = 0,   // KV prefix + aligned recurrent/SSM checkpoint both copied D2D on GPU
    HostRecurrentRestore = 1   // KV prefix copied D2D; recurrent/SSM checkpoint restored from host cache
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
    AllocFailed = 15,
    TargetBusy = 16,
    HandleAliased = 17,
    SlotQuarantined = 18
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
        case WideD2DStatus::TargetBusy: return "TargetBusy";
        case WideD2DStatus::HandleAliased: return "HandleAliased";
        case WideD2DStatus::SlotQuarantined: return "SlotQuarantined";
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
        constexpr uint64_t kMaxUnshiftedMiB = std::numeric_limits<uint64_t>::max() >> 20;
        if (!wide_d2d_detail::parse_strict_u64(mib_s, mib) ||
            mib < 1u || mib > kMaxUnshiftedMiB || (mib << 20) > kWideD2DHardMaxCopyBytes) {
            cfg.enabled = false;
            cfg.invalid_env = true;
            return cfg;
        }
        cfg.max_copy_bytes = mib << 20;
    }

    return cfg;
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
    // Submit D2D copy of FP16 KV prefix span (and optional GPU recurrent checkpoint).
    // Contract:
    //   - Return false with out_bcs_fence_id == 0 (no throw): guaranteed NO DMA submitted.
    //   - Return true with out_bcs_fence_id != 0: DMA submitted; wait_bcs_copy_done(fence) must finish.
    //   - Throw (even if out_bcs_fence_id == 0) OR return false with out_bcs_fence_id != 0:
    //     completion is unknown / partial -> drained or quarantined!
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
    // Optional buffer capacities (0 = use exact kv_prefix_bytes / recurrent_ckpt_bytes).
    uint64_t kv_capacity_bytes = 0;
    uint64_t recurrent_capacity_bytes = 0;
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
    // Optional explicit capacities & recurrent restore mode (defaults preserve Stage 1 GPU D2D copy).
    uint64_t target_kv_capacity_bytes = 0;
    uint64_t target_rec_capacity_bytes = 0;
    RecurrentRestoreMode recurrent_mode = RecurrentRestoreMode::GpuD2DRecurrentCopy;

    bool valid() const noexcept {
        const bool rec_ok = (recurrent_mode == RecurrentRestoreMode::HostRecurrentRestore) ||
                            (target_rec_gpu_handle != 0u);
        return donor_slot_id != target_slot_id &&
               expected_mode_epoch >= 1u &&
               expected_kv_epoch >= 1u &&
               prefix_len >= 1u &&
               prefix_hash != 0u &&
               target_kv_gpu_handle != 0u &&
               rec_ok;
    }
};

struct WideD2DCloneReceipt {
    uint32_t donor_slot_id = 0;
    uint32_t target_slot_id = 0;
    uint64_t prefix_len = 0;
    uint64_t kv_bytes_copied = 0;
    uint64_t recurrent_bytes_copied = 0;
    uint64_t bcs_fence_id = 0;
    // Capture provenance recorded at copy time.
    uint64_t donor_incarnation = 0;
    uint64_t mode_epoch = 0;
    uint64_t kv_epoch = 0;
    uint64_t prefix_hash = 0;
    RecurrentRestoreMode recurrent_mode = RecurrentRestoreMode::GpuD2DRecurrentCopy;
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

struct WideD2DQuarantineEntry {
    uint32_t donor_slot_id = 0;
    uint32_t target_slot_id = 0;
    uint64_t donor_kv_handle = 0;
    uint64_t donor_rec_handle = 0;
    uint64_t target_kv_handle = 0;
    uint64_t target_rec_handle = 0;
    uint64_t bcs_fence_id = 0;       // 0 => completion_unknown (requires explicit full context drain!)
    bool completion_unknown = false; // true if post-submit throw yielded no fence ID
};

struct WideD2DMetrics {
    uint64_t registered_donors = 0;
    uint64_t active_donor_pins = 0;
    uint64_t active_target_writes = 0;
    uint64_t quarantined_dmas = 0;
    uint64_t clones_succeeded = 0;
    uint64_t fallback_to_host_cache = 0;
    uint64_t kv_bytes_copied = 0;
    uint64_t recurrent_bytes_copied = 0;
    uint64_t oversize_rejections = 0;
    uint64_t donor_busy_rejections = 0;
    uint64_t target_busy_rejections = 0;
    uint64_t alias_rejections = 0;
    uint64_t quarantined_rejections = 0;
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

struct QuarantineRecord {
    WideD2DQuarantineEntry entry{};
    uint64_t quarantine_id = 0;
    uint64_t copier_epoch = 0;
    uint64_t donor_incarnation = 0;
    uint64_t donor_kv_len = 0;
    uint64_t donor_rec_len = 0;
    uint64_t target_kv_len = 0;
    uint64_t target_rec_len = 0;
    uint64_t claim_ticket = 0; // non-zero while an active drain_quarantine() call owns this record
    bool draining = false;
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
    uint64_t next_quarantine_id = 0;
    uint64_t next_drain_ticket = 0;
    uint64_t active_pins_total = 0;
    uint64_t inflight_copies = 0;
    uint64_t active_quarantine_drains = 0;

    WideD2DBackend backend{};
    std::vector<std::shared_ptr<DonorRecord>> donors;       // pre-sized to max_slots (0-alloc hot path)
    std::vector<uint32_t> active_target_writes_by_slot;     // pre-sized to max_slots (0-alloc hot path)
    std::vector<uint32_t> quarantined_pins_by_slot;         // BOTH donor & target slot quarantine pins
    std::list<QuarantineRecord> quarantined_dmas;           // pre-allocated per-tx nodes spliced noexcept; never detached during drain!
    WideD2DMetrics metrics{};

    uint64_t registered_donors_locked() const noexcept {
        uint64_t count = 0u;
        for (const auto& d : donors) {
            if (d) ++count;
        }
        return count;
    }

    bool slot_is_quarantined_locked(uint32_t slot_id) const noexcept {
        return slot_id < quarantined_pins_by_slot.size() && quarantined_pins_by_slot[slot_id] > 0u;
    }

    bool range_is_quarantined_locked(uint64_t base, uint64_t len) const noexcept {
        if (base == 0u) return false;
        for (const auto& rec : quarantined_dmas) {
            const auto& q = rec.entry;
            if (ranges_overlap_or_overflow(base, len, q.donor_kv_handle, rec.donor_kv_len) ||
                ranges_overlap_or_overflow(base, len, q.donor_rec_handle, rec.donor_rec_len) ||
                ranges_overlap_or_overflow(base, len, q.target_kv_handle, rec.target_kv_len) ||
                ranges_overlap_or_overflow(base, len, q.target_rec_handle, rec.target_rec_len)) {
                return true;
            }
        }
        return false;
    }

    bool target_slot_busy_locked(uint32_t slot_id) const noexcept {
        return slot_id < active_target_writes_by_slot.size() && active_target_writes_by_slot[slot_id] > 0u;
    }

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

    // Returns false if target_slot_id has an active D2D write lease or undrained quarantined DMA!
    // Callers MUST check this before falling back to HostPrefixCache writes into target_slot_id!
    bool is_target_safe_for_host_fallback(uint32_t target_slot_id) const noexcept {
        std::lock_guard<std::mutex> lk(core_->mu);
        if (target_slot_id >= core_->max_slots) return false;
        return !core_->slot_is_quarantined_locked(target_slot_id) &&
               !core_->target_slot_busy_locked(target_slot_id);
    }

    bool is_slot_quarantined(uint32_t slot_id) const noexcept {
        std::lock_guard<std::mutex> lk(core_->mu);
        return core_->slot_is_quarantined_locked(slot_id);
    }

    WideD2DMetrics metrics() const noexcept {
        std::lock_guard<std::mutex> lk(core_->mu);
        WideD2DMetrics m = core_->metrics;
        m.registered_donors = core_->registered_donors_locked();
        m.active_donor_pins = core_->active_pins_total;
        m.quarantined_dmas = core_->quarantined_dmas.size();
        uint64_t active_targets = 0u;
        for (uint32_t v : core_->active_target_writes_by_slot) active_targets += v;
        m.active_target_writes = active_targets;
        m.epoch = core_->epoch;
        m.enabled = core_->enabled && !core_->closing;
        return m;
    }

    // Serialized by lifecycle_mu_. Drains active pins/copies; refuses if quarantined DMAs remain!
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
                core_->donors.assign(cfg.max_slots, nullptr);
                core_->active_target_writes_by_slot.assign(cfg.max_slots, 0u);
                core_->quarantined_pins_by_slot.assign(cfg.max_slots, 0u);
            } catch (...) {
                ++core_->metrics.alloc_failures;
                return WideD2DStatus::AllocFailed;
            }
        } else {
            core_->donors.clear();
            core_->active_target_writes_by_slot.clear();
            core_->quarantined_pins_by_slot.clear();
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

    // Publish or refresh a live donor slot descriptor (refuses if slot is pinned, active target, or quarantined!).
    WideD2DStatus publish_donor_slot(const DonorSlotDescriptor& desc) {
        if (desc.kv_gpu_handle == 0u || desc.mode_epoch == 0u || desc.kv_epoch == 0u) {
            return WideD2DStatus::InvalidRequest;
        }
        const uint64_t kv_cap = desc.kv_capacity_bytes ? desc.kv_capacity_bytes : desc.kv_prefix_bytes;
        const uint64_t rec_cap = desc.recurrent_capacity_bytes ? desc.recurrent_capacity_bytes : desc.recurrent_ckpt_bytes;
        if (desc.kv_capacity_bytes != 0u && desc.kv_capacity_bytes < desc.kv_prefix_bytes) {
            return WideD2DStatus::InvalidRequest;
        }
        if (desc.recurrent_capacity_bytes != 0u && desc.recurrent_capacity_bytes < desc.recurrent_ckpt_bytes) {
            return WideD2DStatus::InvalidRequest;
        }
        if (desc.recurrent_ckpt_gpu_handle != 0u &&
            wide_d2d_detail::ranges_overlap_or_overflow(desc.kv_gpu_handle, kv_cap,
                                                        desc.recurrent_ckpt_gpu_handle, rec_cap)) {
            std::lock_guard<std::mutex> lk(core_->mu);
            ++core_->metrics.alias_rejections;
            return WideD2DStatus::HandleAliased;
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
        if (desc.slot_id >= core_->max_slots || desc.slot_id >= core_->donors.size()) {
            return WideD2DStatus::InvalidRequest;
        }
        if (core_->slot_is_quarantined_locked(desc.slot_id) ||
            core_->range_is_quarantined_locked(desc.kv_gpu_handle, kv_cap) ||
            core_->range_is_quarantined_locked(desc.recurrent_ckpt_gpu_handle, rec_cap)) {
            ++core_->metrics.quarantined_rejections;
            return WideD2DStatus::SlotQuarantined;
        }
        if (core_->target_slot_busy_locked(desc.slot_id)) {
            ++core_->metrics.target_busy_rejections;
            return WideD2DStatus::TargetBusy;
        }

        auto& slot_rec = core_->donors[desc.slot_id];
        if (slot_rec) {
            if (slot_rec->active_pins > 0) {
                ++core_->metrics.donor_busy_rejections;
                return WideD2DStatus::DonorPinnedBusy;
            }
            slot_rec->desc = desc;
            slot_rec->donor_incarnation = ++core_->next_donor_incarnation;
            slot_rec->pin_generation = 0;
            slot_rec->alive = true;
            slot_rec->mutating = false;
            slot_rec->canceled_or_evicted = false;
            return WideD2DStatus::Ok;
        }
        fresh_rec->donor_incarnation = ++core_->next_donor_incarnation;
        slot_rec = std::move(fresh_rec);
        return WideD2DStatus::Ok;
    }

    // Mark a slot as mutating. Refuses fail-closed if pinned, quarantined, or active target!
    WideD2DStatus begin_slot_mutation(uint32_t slot_id) noexcept {
        std::lock_guard<std::mutex> lk(core_->mu);
        if (core_->slot_is_quarantined_locked(slot_id)) {
            if (slot_id < core_->donors.size() && core_->donors[slot_id]) {
                core_->donors[slot_id]->mutating = true;
            }
            ++core_->metrics.quarantined_rejections;
            return WideD2DStatus::SlotQuarantined;
        }
        if (core_->target_slot_busy_locked(slot_id)) {
            ++core_->metrics.target_busy_rejections;
            return WideD2DStatus::TargetBusy;
        }
        if (slot_id >= core_->donors.size() || !core_->donors[slot_id]) return WideD2DStatus::Ok;
        auto& rec = core_->donors[slot_id];
        rec->mutating = true;
        if (rec->active_pins > 0) {
            ++core_->metrics.donor_busy_rejections;
            return WideD2DStatus::DonorPinnedBusy;
        }
        return WideD2DStatus::Ok;
    }

    WideD2DStatus evict_or_cancel_slot(uint32_t slot_id) noexcept {
        std::lock_guard<std::mutex> lk(core_->mu);
        if (core_->slot_is_quarantined_locked(slot_id)) {
            if (slot_id < core_->donors.size() && core_->donors[slot_id]) {
                core_->donors[slot_id]->canceled_or_evicted = true;
                core_->donors[slot_id]->alive = false;
            }
            ++core_->metrics.quarantined_rejections;
            return WideD2DStatus::SlotQuarantined;
        }
        if (core_->target_slot_busy_locked(slot_id)) {
            ++core_->metrics.target_busy_rejections;
            return WideD2DStatus::TargetBusy;
        }
        if (slot_id >= core_->donors.size() || !core_->donors[slot_id]) return WideD2DStatus::Ok;
        auto& rec = core_->donors[slot_id];
        rec->canceled_or_evicted = true;
        rec->alive = false;
        if (rec->active_pins > 0) {
            ++core_->metrics.donor_busy_rejections;
            return WideD2DStatus::DonorPinnedBusy;
        }
        rec.reset();
        return WideD2DStatus::Ok;
    }

    // Acquire an explicit RAII DonorPinLease validating immutable prefix, capacity, aliasing,
    // quarantine status, and exact recurrent alignment.
    WideD2DStatus pin_donor_prefix(const WideD2DCloneRequest& req, DonorPinLease& out_pin) noexcept {
        out_pin.release();
        if (!req.valid()) return WideD2DStatus::InvalidRequest;

        std::lock_guard<std::mutex> lk(core_->mu);
        DetachedTargetDonor unused_detached{};
        return pin_donor_prefix_locked(req, out_pin, /*reserve_target=*/false, &unused_detached);
    }

    // End-to-end live-slot D2D prefix clone:
    //   1. Pre-allocates private quarantine node AND fresh target donor record OUTSIDE lock
    //      BEFORE DMA submission!
    //   2. Atomically pins donor, reserves exclusive target write lease, AND immediately
    //      invalidates/detaches any old target donor descriptor BEFORE any possible write!
    //   3. Copies backend inside try/catch BEFORE incrementing inflight_copies!
    //   4. Waits on WaitDonorComputeFenceFn before reading donor VRAM (guaranteed no-submit on fail
    //      restores any detached target donor descriptor cleanly).
    //   5. Submits D2D copy; on guaranteed no-submit (return false, fence==0, no throw) restores
    //      any detached target donor descriptor and releases donor pin & target lease with zero
    //      quarantine. On failed/thrown wait_bcs_copy_done OR unknown post-submit failure
    //      (fence==0 with throw or true return), keeps old target donor invalidated and splices
    //      the pre-allocated quarantine record (0-alloc noexcept) pinning BOTH donor & target
    //      slots/handles until drain_quarantine()!
    //   6. On full success, atomically publishes fresh target donor identity ONLY after BCS fence
    //      + GPU recurrent copy complete (HostRecurrentRestore leaves target unpublished until
    //      the caller completes host recurrent restore and calls publish_donor_slot()).
    WideD2DStatus clone_prefix_d2d(const WideD2DCloneRequest& req, WideD2DCloneReceipt& out_receipt) {
        out_receipt = {};
        if (!req.valid()) return WideD2DStatus::InvalidRequest;

        // Pre-allocate private per-transaction quarantine list node AND fresh target donor record
        // OUTSIDE lock BEFORE any mutation!
        std::list<wide_d2d_detail::QuarantineRecord> tx_qnode;
        std::shared_ptr<wide_d2d_detail::DonorRecord> fresh_target_rec;
        try {
            tx_qnode.emplace_back();
            if (req.recurrent_mode == RecurrentRestoreMode::GpuD2DRecurrentCopy) {
                fresh_target_rec = std::make_shared<wide_d2d_detail::DonorRecord>();
            }
        } catch (...) {
            std::lock_guard<std::mutex> lk(core_->mu);
            ++core_->metrics.alloc_failures;
            return WideD2DStatus::AllocFailed;
        }

        DonorPinLease pin;
        DonorSlotDescriptor d_copy{};
        WideD2DBackend backend_copy{};
        uint64_t donor_incarnation = 0u;
        uint64_t copy_epoch = 0u;
        DetachedTargetDonor detached_target{};
        {
            std::lock_guard<std::mutex> lk(core_->mu);
            WideD2DStatus pin_st = pin_donor_prefix_locked(
                req, pin, /*reserve_target=*/true, &detached_target);
            if (pin_st != WideD2DStatus::Ok) return pin_st;

            try {
                backend_copy = core_->backend;
            } catch (...) {
                // Proven guaranteed no-submit: restore detached target donor & roll back target lease.
                restore_detached_target_locked(req.target_slot_id, detached_target);
                if (req.target_slot_id < core_->active_target_writes_by_slot.size() &&
                    core_->active_target_writes_by_slot[req.target_slot_id] > 0u) {
                    --core_->active_target_writes_by_slot[req.target_slot_id];
                }
                ++core_->metrics.alloc_failures;
                return WideD2DStatus::AllocFailed;
            }
            d_copy = pin.rec_->desc;
            donor_incarnation = pin.donor_incarnation();
            copy_epoch = core_->epoch;
            ++core_->inflight_copies;
        }

        // RAII guard ensures target write lease & inflight_copies always release on exit!
        struct InflightAndTargetGuard {
            std::shared_ptr<wide_d2d_detail::CopierCore> core;
            uint32_t target_slot = 0u;
            ~InflightAndTargetGuard() noexcept {
                if (core) {
                    std::lock_guard<std::mutex> lk(core->mu);
                    if (target_slot < core->active_target_writes_by_slot.size() &&
                        core->active_target_writes_by_slot[target_slot] > 0u) {
                        --core->active_target_writes_by_slot[target_slot];
                    }
                    if (core->inflight_copies > 0) --core->inflight_copies;
                    core->state_cv.notify_all();
                }
            }
        } inflight_guard{core_, req.target_slot_id};

        const bool copy_rec_on_gpu = (req.recurrent_mode == RecurrentRestoreMode::GpuD2DRecurrentCopy);
        const uint64_t rec_donor_h = copy_rec_on_gpu ? d_copy.recurrent_ckpt_gpu_handle : 0u;
        const uint64_t rec_target_h = copy_rec_on_gpu ? req.target_rec_gpu_handle : 0u;
        const uint64_t rec_bytes = copy_rec_on_gpu ? d_copy.recurrent_ckpt_bytes : 0u;
        const uint64_t d_kv_len = d_copy.kv_capacity_bytes ? d_copy.kv_capacity_bytes : d_copy.kv_prefix_bytes;
        const uint64_t d_rec_len = copy_rec_on_gpu
            ? (d_copy.recurrent_capacity_bytes ? d_copy.recurrent_capacity_bytes : d_copy.recurrent_ckpt_bytes) : 0u;
        const uint64_t t_kv_len = req.target_kv_capacity_bytes ? req.target_kv_capacity_bytes : d_copy.kv_prefix_bytes;
        const uint64_t t_rec_len = copy_rec_on_gpu
            ? (req.target_rec_capacity_bytes ? req.target_rec_capacity_bytes : d_copy.recurrent_ckpt_bytes) : 0u;

        auto restore_detached_target_noexcept = [&]() noexcept {
            if (!detached_target.rec) return;
            std::lock_guard<std::mutex> lk(core_->mu);
            restore_detached_target_locked(req.target_slot_id, detached_target);
        };

        auto quarantine_both_noexcept = [&](uint64_t fence_id, bool completion_unknown) noexcept {
            std::lock_guard<std::mutex> lk(core_->mu);
            auto it = tx_qnode.begin();
            it->entry = WideD2DQuarantineEntry{
                req.donor_slot_id,
                req.target_slot_id,
                d_copy.kv_gpu_handle,
                rec_donor_h,
                req.target_kv_gpu_handle,
                rec_target_h,
                fence_id,
                completion_unknown,
            };
            it->quarantine_id = ++core_->next_quarantine_id;
            it->copier_epoch = copy_epoch;
            it->donor_incarnation = donor_incarnation;
            it->donor_kv_len = d_kv_len;
            it->donor_rec_len = d_rec_len;
            it->target_kv_len = t_kv_len;
            it->target_rec_len = t_rec_len;
            it->claim_ticket = 0u;
            it->draining = false;
            core_->quarantined_dmas.splice(core_->quarantined_dmas.end(), tx_qnode, it);
            if (req.donor_slot_id < core_->quarantined_pins_by_slot.size()) {
                ++core_->quarantined_pins_by_slot[req.donor_slot_id];
            }
            if (req.target_slot_id < core_->quarantined_pins_by_slot.size()) {
                ++core_->quarantined_pins_by_slot[req.target_slot_id];
            }
            core_->state_cv.notify_all();
        };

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
                // Proven guaranteed no-submit (failed before submit_d2d_copy): restore old target donor.
                restore_detached_target_locked(req.target_slot_id, detached_target);
                ++core_->metrics.donor_compute_fence_failures;
                if (threw) ++core_->metrics.donor_compute_fence_exceptions;
                return WideD2DStatus::DonorComputeFenceFailed;
            }
            ++core_->metrics.donor_compute_fences_waited;
        }

        // Step 2: Submit D2D copy OUTSIDE core_->mu!
        uint64_t bcs_fence_id = 0u;
        bool submit_returned = false;
        bool copy_threw = false;
        try {
            submit_returned = backend_copy.submit_d2d_copy(
                d_copy.kv_gpu_handle,
                req.target_kv_gpu_handle,
                d_copy.kv_prefix_bytes,
                rec_donor_h,
                rec_target_h,
                rec_bytes,
                bcs_fence_id);
        } catch (...) {
            submit_returned = false;
            copy_threw = true;
        }
        const bool copy_ok = submit_returned && (bcs_fence_id != 0u);
        if (!copy_ok) {
            if (bcs_fence_id != 0u) {
                // Partial DMA submitted with fence ID: target may be written -> old target donor
                // stays invalidated! Try to drain while donor & target are still held.
                bool partial_bcs_ok = false;
                bool partial_bcs_threw = false;
                try {
                    partial_bcs_ok = backend_copy.wait_bcs_copy_done(bcs_fence_id);
                } catch (...) {
                    partial_bcs_ok = false;
                    partial_bcs_threw = true;
                }
                if (partial_bcs_ok) {
                    std::lock_guard<std::mutex> lk(core_->mu);
                    ++core_->metrics.bcs_fences_waited;
                } else {
                    {
                        std::lock_guard<std::mutex> lk(core_->mu);
                        ++core_->metrics.bcs_fence_failures;
                        if (partial_bcs_threw) ++core_->metrics.bcs_fence_exceptions;
                    }
                    // Failed/thrown drain of partial DMA -> QUARANTINE BOTH donor & target!
                    quarantine_both_noexcept(bcs_fence_id, /*completion_unknown=*/false);
                }
            } else if (copy_threw || submit_returned) {
                // Post-submit throw OR true return with bcs_fence_id == 0: cannot prove DMA was not
                // enqueued -> keep old target donor invalidated and QUARANTINE BOTH until full drain!
                quarantine_both_noexcept(0u, /*completion_unknown=*/true);
            } else {
                // Proven guaranteed no-submit (return false, fence==0, !threw): restore old target donor!
                restore_detached_target_noexcept();
            }
            std::lock_guard<std::mutex> lk(core_->mu);
            ++core_->metrics.d2d_copy_failures;
            if (copy_threw) ++core_->metrics.d2d_copy_exceptions;
            return WideD2DStatus::D2DCopyFailed;
        }

        // Step 3: Wait on BCS D2D copy-done fence BEFORE returning receipt or publishing target!
        bool bcs_ok = false;
        bool bcs_threw = false;
        try {
            bcs_ok = backend_copy.wait_bcs_copy_done(bcs_fence_id);
        } catch (...) {
            bcs_ok = false;
            bcs_threw = true;
        }
        if (!bcs_ok) {
            {
                std::lock_guard<std::mutex> lk(core_->mu);
                ++core_->metrics.bcs_fence_failures;
                if (bcs_threw) ++core_->metrics.bcs_fence_exceptions;
            }
            // DMA may STILL be running on GPU -> old target donor stays invalidated and
            // QUARANTINE BOTH donor & target handles/slots!
            quarantine_both_noexcept(bcs_fence_id, /*completion_unknown=*/false);
            return WideD2DStatus::BcsCopyFenceFailed;
        }

        {
            std::lock_guard<std::mutex> lk(core_->mu);
            ++core_->metrics.bcs_fences_waited;
            ++core_->metrics.clones_succeeded;
            core_->metrics.kv_bytes_copied += d_copy.kv_prefix_bytes;
            core_->metrics.recurrent_bytes_copied += rec_bytes;

            // Atomically publish the fresh target donor identity ONLY after BCS fence + GPU
            // recurrent copy complete (0-alloc noexcept using pre-allocated fresh_target_rec).
            // In HostRecurrentRestore mode, target remains unpublished until host recurrent
            // restore completes and the caller explicitly publishes the slot.
            if (copy_rec_on_gpu && fresh_target_rec &&
                !core_->closing && core_->enabled &&
                req.target_slot_id < core_->donors.size()) {
                DonorSlotDescriptor td{};
                td.slot_id = req.target_slot_id;
                td.mode_epoch = d_copy.mode_epoch;
                td.kv_epoch = d_copy.kv_epoch;
                td.kv_gpu_handle = req.target_kv_gpu_handle;
                td.kv_tokens = req.prefix_len;
                td.prefix_len = req.prefix_len;
                td.prefix_hash = d_copy.prefix_hash;
                td.kv_prefix_bytes = d_copy.kv_prefix_bytes;
                td.has_recurrent_ckpt_at_prefix = true;
                td.recurrent_ckpt_len = req.prefix_len;
                td.recurrent_ckpt_gpu_handle = req.target_rec_gpu_handle;
                td.recurrent_ckpt_bytes = d_copy.recurrent_ckpt_bytes;
                td.donor_compute_fence_id = 0u; // BCS fence already waited & drained!
                td.kv_capacity_bytes = req.target_kv_capacity_bytes;
                td.recurrent_capacity_bytes = req.target_rec_capacity_bytes;

                fresh_target_rec->desc = td;
                fresh_target_rec->donor_incarnation = ++core_->next_donor_incarnation;
                fresh_target_rec->pin_generation = 0u;
                fresh_target_rec->alive = true;
                fresh_target_rec->mutating = false;
                fresh_target_rec->canceled_or_evicted = false;
                fresh_target_rec->active_pins = 0u;
                core_->donors[req.target_slot_id] = std::move(fresh_target_rec);
            }
        }

        out_receipt = WideD2DCloneReceipt{
            req.donor_slot_id,
            req.target_slot_id,
            req.prefix_len,
            d_copy.kv_prefix_bytes,
            rec_bytes,
            bcs_fence_id,
            donor_incarnation,
            d_copy.mode_epoch,
            d_copy.kv_epoch,
            d_copy.prefix_hash,
            req.recurrent_mode
        };
        return WideD2DStatus::Ok;
    }

    // Drain quarantined DMAs once their fence (`wait_fence_fn(bcs_fence_id)`) or explicit full GPU
    // context drain (`full_context_drain_fn()`, required for `completion_unknown == true` / fence==0)
    // confirms GPU quiescence! Records remain visible, charged, pinned, and epoch-bound in core
    // state throughout all blocking callbacks (never detached into an invisible local batch).
    // Fails closed on null/false/throwing callbacks with zero loss.
    size_t drain_quarantine(const std::function<bool(uint64_t)>& wait_fence_fn,
                            const std::function<bool()>& full_context_drain_fn = nullptr) {
        uint64_t drain_ticket = 0u;
        uint64_t drain_epoch = 0u;
        {
            std::lock_guard<std::mutex> lk(core_->mu);
            if (core_->quarantined_dmas.empty()) return 0u;
            drain_epoch = core_->epoch;
            const uint64_t candidate_ticket = ++core_->next_drain_ticket;
            size_t claimed = 0u;
            for (auto& rec : core_->quarantined_dmas) {
                if (rec.claim_ticket == 0u && rec.copier_epoch == drain_epoch) {
                    rec.claim_ticket = candidate_ticket;
                    rec.draining = true;
                    ++claimed;
                }
            }
            if (claimed == 0u) return 0u;
            drain_ticket = candidate_ticket;
            ++core_->active_quarantine_drains;
        }

        // RAII guard ensures any un-drained claimed records release their drain claim on exit
        // while staying visible, charged, and pinned inside core_->quarantined_dmas!
        struct DrainScopeGuard {
            std::shared_ptr<wide_d2d_detail::CopierCore> core;
            uint64_t ticket = 0u;
            ~DrainScopeGuard() noexcept {
                if (!core) return;
                std::lock_guard<std::mutex> lk(core->mu);
                for (auto& rec : core->quarantined_dmas) {
                    if (rec.claim_ticket == ticket) {
                        rec.claim_ticket = 0u;
                        rec.draining = false;
                    }
                }
                if (core->active_quarantine_drains > 0u) {
                    --core->active_quarantine_drains;
                }
                core->state_cv.notify_all();
            }
        } drain_guard{core_, drain_ticket};

        bool full_drain_attempted = false;
        bool full_drain_ok = false;
        size_t drained = 0u;
        uint64_t last_qid = 0u;

        for (;;) {
            uint64_t qid = 0u;
            uint64_t rec_epoch = 0u;
            WideD2DQuarantineEntry snap{};
            {
                std::lock_guard<std::mutex> lk(core_->mu);
                bool found = false;
                for (const auto& rec : core_->quarantined_dmas) {
                    if (rec.claim_ticket == drain_ticket && rec.quarantine_id > last_qid) {
                        qid = rec.quarantine_id;
                        rec_epoch = rec.copier_epoch;
                        snap = rec.entry;
                        found = true;
                        break;
                    }
                }
                if (!found) break;
                last_qid = qid;
            }

            bool entry_ok = false;
            if (snap.completion_unknown || snap.bcs_fence_id == 0u) {
                if (!full_drain_attempted) {
                    full_drain_attempted = true;
                    if (full_context_drain_fn) {
                        try { full_drain_ok = full_context_drain_fn(); }
                        catch (...) { full_drain_ok = false; }
                    }
                }
                entry_ok = full_drain_ok;
            } else {
                if (wait_fence_fn) {
                    try { entry_ok = wait_fence_fn(snap.bcs_fence_id); }
                    catch (...) { entry_ok = false; }
                }
                if (!entry_ok && full_context_drain_fn) {
                    if (!full_drain_attempted) {
                        full_drain_attempted = true;
                        try { full_drain_ok = full_context_drain_fn(); }
                        catch (...) { full_drain_ok = false; }
                    }
                    entry_ok = full_drain_ok;
                }
            }

            if (!entry_ok) {
                // Record stays in core_->quarantined_dmas (visible, charged, pinned) with zero loss!
                continue;
            }

            {
                std::lock_guard<std::mutex> lk(core_->mu);
                for (auto it = core_->quarantined_dmas.begin(); it != core_->quarantined_dmas.end(); ++it) {
                    if (it->quarantine_id == qid &&
                        it->claim_ticket == drain_ticket &&
                        it->copier_epoch == rec_epoch) {
                        if (it->entry.donor_slot_id < core_->quarantined_pins_by_slot.size() &&
                            core_->quarantined_pins_by_slot[it->entry.donor_slot_id] > 0u) {
                            --core_->quarantined_pins_by_slot[it->entry.donor_slot_id];
                        }
                        if (it->entry.target_slot_id < core_->quarantined_pins_by_slot.size() &&
                            core_->quarantined_pins_by_slot[it->entry.target_slot_id] > 0u) {
                            --core_->quarantined_pins_by_slot[it->entry.target_slot_id];
                        }
                        core_->quarantined_dmas.erase(it);
                        ++drained;
                        core_->state_cv.notify_all();
                        break;
                    }
                }
            }
        }

        return drained;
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
        if (pin.donor_slot_id() >= core_->donors.size()) {
            return WideD2DStatus::InvalidHandle;
        }
        const auto& rec = core_->donors[pin.donor_slot_id()];
        if (!rec ||
            rec != pin.rec_ ||
            rec->active_pins == 0u ||
            rec->donor_incarnation != pin.donor_incarnation() ||
            rec->pin_generation != pin.pin_generation()) {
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
        if (tok.donor_slot_id >= core_->donors.size()) {
            return WideD2DStatus::InvalidHandle;
        }
        const auto& rec = core_->donors[tok.donor_slot_id];
        if (!rec ||
            rec->active_pins == 0u ||
            rec->donor_incarnation != tok.donor_incarnation ||
            rec->pin_generation != tok.pin_generation ||
            rec->desc.prefix_len != tok.prefix_len ||
            rec->desc.prefix_hash != tok.prefix_hash) {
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
    struct DetachedTargetDonor {
        std::shared_ptr<wide_d2d_detail::DonorRecord> rec;
        bool was_alive = false;
        bool was_mutating = false;
        bool was_canceled_or_evicted = false;
    };

    void restore_detached_target_locked(uint32_t target_slot_id,
                                        DetachedTargetDonor& detached) noexcept {
        if (!detached.rec) return;
        if (!core_->closing && core_->enabled &&
            target_slot_id < core_->donors.size() &&
            !core_->donors[target_slot_id]) {
            detached.rec->alive = detached.was_alive;
            detached.rec->mutating = detached.was_mutating;
            detached.rec->canceled_or_evicted = detached.was_canceled_or_evicted;
            core_->donors[target_slot_id] = std::move(detached.rec);
        } else {
            detached.rec.reset();
        }
    }

    WideD2DStatus pin_donor_prefix_locked(const WideD2DCloneRequest& req,
                                          DonorPinLease& out_pin,
                                          bool reserve_target,
                                          DetachedTargetDonor* out_detached_target) noexcept {
        if (!core_->enabled) return WideD2DStatus::Disabled;
        if (core_->closing) return WideD2DStatus::ShuttingDown;
        if (req.donor_slot_id >= core_->max_slots || req.target_slot_id >= core_->max_slots ||
            req.donor_slot_id >= core_->donors.size() || req.target_slot_id >= core_->donors.size()) {
            return WideD2DStatus::InvalidRequest;
        }

        // Reject quarantined target/donor slots or target handles BEFORE touching donor!
        if (core_->slot_is_quarantined_locked(req.target_slot_id) ||
            core_->range_is_quarantined_locked(req.target_kv_gpu_handle, req.target_kv_capacity_bytes) ||
            core_->range_is_quarantined_locked(req.target_rec_gpu_handle, req.target_rec_capacity_bytes)) {
            ++core_->metrics.quarantined_rejections;
            return WideD2DStatus::SlotQuarantined;
        }
        if (core_->slot_is_quarantined_locked(req.donor_slot_id)) {
            ++core_->metrics.quarantined_rejections;
            return WideD2DStatus::SlotQuarantined;
        }
        // Reject concurrent writes to the same target slot, or writing to a slot currently pinned as a donor!
        if (reserve_target) {
            if (core_->target_slot_busy_locked(req.target_slot_id)) {
                ++core_->metrics.target_busy_rejections;
                return WideD2DStatus::TargetBusy;
            }
            const auto& tgt_as_donor = core_->donors[req.target_slot_id];
            if (tgt_as_donor && tgt_as_donor->active_pins > 0u) {
                ++core_->metrics.target_busy_rejections;
                return WideD2DStatus::TargetBusy;
            }
        }
        // Donor cannot be read while another clone is writing to it!
        if (core_->target_slot_busy_locked(req.donor_slot_id)) {
            ++core_->metrics.donor_busy_rejections;
            return WideD2DStatus::DonorPinnedBusy;
        }

        const auto& rec = core_->donors[req.donor_slot_id];
        if (!rec) {
            ++core_->metrics.fallback_to_host_cache;
            return WideD2DStatus::FallbackToHostCache;
        }
        const auto& d = rec->desc;

        const bool copy_rec_on_gpu = (req.recurrent_mode == RecurrentRestoreMode::GpuD2DRecurrentCopy);
        const bool rec_eligible = !copy_rec_on_gpu ||
            (d.has_recurrent_ckpt_at_prefix &&
             d.recurrent_ckpt_len == req.prefix_len &&
             d.recurrent_ckpt_gpu_handle != 0u &&
             d.recurrent_ckpt_bytes >= 1u);

        const bool donor_eligible =
            rec->alive && !rec->mutating && !rec->canceled_or_evicted &&
            d.mode_epoch == req.expected_mode_epoch &&
            d.kv_epoch == req.expected_kv_epoch &&
            d.kv_tokens >= req.prefix_len &&
            d.prefix_len == req.prefix_len &&
            d.prefix_hash == req.prefix_hash &&
            d.kv_prefix_bytes >= 1u &&
            rec_eligible;

        if (!donor_eligible) {
            ++core_->metrics.fallback_to_host_cache;
            return WideD2DStatus::FallbackToHostCache;
        }

        const uint64_t rec_bytes = copy_rec_on_gpu ? d.recurrent_ckpt_bytes : 0u;
        uint64_t total_bytes = 0u;
        if (!wide_d2d_detail::checked_add_u64(d.kv_prefix_bytes, rec_bytes, total_bytes) ||
            total_bytes > core_->max_copy_bytes) {
            ++core_->metrics.oversize_rejections;
            return WideD2DStatus::CopyOversize;
        }

        // Capacity checks when target capacities are explicitly provided.
        if (req.target_kv_capacity_bytes != 0u && req.target_kv_capacity_bytes < d.kv_prefix_bytes) {
            return WideD2DStatus::InvalidRequest;
        }
        if (copy_rec_on_gpu && req.target_rec_capacity_bytes != 0u &&
            req.target_rec_capacity_bytes < d.recurrent_ckpt_bytes) {
            return WideD2DStatus::InvalidRequest;
        }

        // Strict donor-vs-target and KV-vs-recurrent handle/interval alias rejection!
        const uint64_t d_kv_len = d.kv_capacity_bytes ? d.kv_capacity_bytes : d.kv_prefix_bytes;
        const uint64_t t_kv_len = req.target_kv_capacity_bytes ? req.target_kv_capacity_bytes : d.kv_prefix_bytes;
        const uint64_t d_rec_h = copy_rec_on_gpu ? d.recurrent_ckpt_gpu_handle : 0u;
        const uint64_t d_rec_len = copy_rec_on_gpu
            ? (d.recurrent_capacity_bytes ? d.recurrent_capacity_bytes : d.recurrent_ckpt_bytes) : 0u;
        const uint64_t t_rec_h = copy_rec_on_gpu ? req.target_rec_gpu_handle : 0u;
        const uint64_t t_rec_len = copy_rec_on_gpu
            ? (req.target_rec_capacity_bytes ? req.target_rec_capacity_bytes : d.recurrent_ckpt_bytes) : 0u;

        // Check resolved byte ranges against any active or draining quarantined DMAs!
        if (core_->range_is_quarantined_locked(d.kv_gpu_handle, d_kv_len) ||
            core_->range_is_quarantined_locked(d_rec_h, d_rec_len) ||
            core_->range_is_quarantined_locked(req.target_kv_gpu_handle, t_kv_len) ||
            core_->range_is_quarantined_locked(t_rec_h, t_rec_len)) {
            ++core_->metrics.quarantined_rejections;
            return WideD2DStatus::SlotQuarantined;
        }

        using wide_d2d_detail::ranges_overlap_or_overflow;
        const bool aliased =
            ranges_overlap_or_overflow(d.kv_gpu_handle, d_kv_len, req.target_kv_gpu_handle, t_kv_len) ||
            ranges_overlap_or_overflow(d.kv_gpu_handle, d_kv_len, t_rec_h, t_rec_len) ||
            ranges_overlap_or_overflow(d_rec_h, d_rec_len, req.target_kv_gpu_handle, t_kv_len) ||
            ranges_overlap_or_overflow(d_rec_h, d_rec_len, t_rec_h, t_rec_len) ||
            ranges_overlap_or_overflow(d.kv_gpu_handle, d_kv_len, d_rec_h, d_rec_len) ||
            ranges_overlap_or_overflow(req.target_kv_gpu_handle, t_kv_len, t_rec_h, t_rec_len);
        if (aliased) {
            ++core_->metrics.alias_rejections;
            return WideD2DStatus::HandleAliased;
        }

        if (rec->active_pins == 0u) {
            rec->pin_generation = ++core_->next_pin_generation;
        }
        ++rec->active_pins;
        ++core_->active_pins_total;
        core_->metrics.active_donor_pins = core_->active_pins_total;
        if (reserve_target) {
            ++core_->active_target_writes_by_slot[req.target_slot_id];
            // Immediately invalidate/detach target's old donor descriptor BEFORE any possible write!
            auto& tgt_slot = core_->donors[req.target_slot_id];
            if (tgt_slot) {
                if (out_detached_target) {
                    out_detached_target->was_alive = tgt_slot->alive;
                    out_detached_target->was_mutating = tgt_slot->mutating;
                    out_detached_target->was_canceled_or_evicted = tgt_slot->canceled_or_evicted;
                    out_detached_target->rec = std::move(tgt_slot);
                    out_detached_target->rec->alive = false;
                    out_detached_target->rec->canceled_or_evicted = true;
                } else {
                    tgt_slot->alive = false;
                    tgt_slot->canceled_or_evicted = true;
                    tgt_slot.reset();
                }
            }
        }
        out_pin = DonorPinLease(
            core_, rec, core_->instance_id, core_->epoch,
            rec->donor_incarnation, rec->pin_generation,
            req.donor_slot_id, req.prefix_len, req.prefix_hash);
        return WideD2DStatus::Ok;
    }

    WideD2DStatus drain_under_lifecycle_locked(WideD2DDrainMode drain_mode, bool mark_disabled) {
        std::unique_lock<std::mutex> lk(core_->mu);
        // Never allow configure/shutdown to tear down while quarantined DMAs exist or are draining!
        if (!core_->quarantined_dmas.empty() || core_->active_quarantine_drains > 0u) {
            ++core_->metrics.quarantined_rejections;
            return WideD2DStatus::SlotQuarantined;
        }
        if (drain_mode == WideD2DDrainMode::FailIfPinned) {
            if (core_->active_pins_total > 0) return WideD2DStatus::BusyActivePins;
            core_->closing = true;
            core_->state_cv.notify_all();
            core_->state_cv.wait(lk, [&] { return core_->inflight_copies == 0; });
            if (!core_->quarantined_dmas.empty() || core_->active_quarantine_drains > 0u) {
                core_->closing = false;
                core_->state_cv.notify_all();
                ++core_->metrics.quarantined_rejections;
                return WideD2DStatus::SlotQuarantined;
            }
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
            if (!core_->quarantined_dmas.empty() || core_->active_quarantine_drains > 0u) {
                core_->closing = false;
                core_->state_cv.notify_all();
                ++core_->metrics.quarantined_rejections;
                return WideD2DStatus::SlotQuarantined;
            }
        }
        for (auto& d : core_->donors) d.reset();
        if (mark_disabled) {
            core_->enabled = false;
            core_->closing = false;
            core_->donors.clear();
            core_->active_target_writes_by_slot.clear();
            core_->quarantined_pins_by_slot.clear();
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
