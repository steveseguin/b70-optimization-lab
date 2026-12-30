#pragma once
// runtime/vision_weight_stream_ring.hpp — Stage 1 isolated, strictly opt-in (default-OFF),
// CPU-only double-buffered pinned-staging ring oracle for vision weight streaming (#671).
// Pure C++20 stdlib header: zero SYCL/Level-Zero/GPU dependencies, zero disk I/O,
// zero edits to muse_glimmer_graph.hpp or muse_glimmer_vision.hpp.
//
// Invariants enforced by construction:
//   1. Strictly opt-in (default-OFF): B70_VISION_WEIGHT_STREAM_RING is disabled unless
//      explicitly enabled with valid bounded slot_count, slot_bytes, and max_scratch_bytes;
//      invalid env values fail closed (enabled=false, invalid_env=true).
//   2. Bounded N-slot GPU scratch ring + bounded pinned host slabs:
//        - Overflow-checked slot_count * slot_bytes <= max_scratch_bytes.
//        - Overflow-checked pinned_host_bytes + slab_bytes <= max_pinned_host_bytes.
//        - Oversize layers (layer_bytes > slot_bytes) are refused fail-closed BEFORE any
//          allocation or DMA submission.
//   3. Strict producer/consumer fences (zero overwrite-before-read, zero read-before-copy):
//        - Before a producer overwrites a previously used slot in ComputePending state,
//          it MUST invoke WaitComputeDoneFn(slot.compute_fence_id) and verify success.
//          On failure or exception, the slot rolls back to ComputePending without starting H2D!
//        - Before a consumer receives a valid ScratchSlotLease for a Ready slot, it MUST
//          invoke WaitBcsCopyDoneFn(slot.bcs_fence_id) and verify success.
//          On failure or exception, the slot rolls back to Ready without handing out a lease!
//   4. Move-only RAII ScratchSlotLease pinning:
//        - While a ScratchSlotLease is alive, the slot is InCompute and CANNOT be reclaimed,
//          overwritten, or freed.
//        - Explicit release_lease_with_compute_fence(lease, fence_id) (or armed RAII unwind)
//          transitions the slot to ComputePending(fence_id) so the next producer must wait.
//        - Unarmed RAII unwind safely releases the slot back to Free with zero leak.
//   5. Foreign-ring & stale-epoch handle/token rejection with zero state mutations.
//   6. Serialized lifecycle via dedicated lifecycle_mu_ (strict lock hierarchy
//      lifecycle_mu_ -> core_->mu_, never holding core_->mu_ across user callbacks).
//      Failed GPU/host frees are retained fail-closed in pending_gpu_frees_ /
//      pending_host_frees_ until retry_pending_frees() succeeds, and configure() refuses
//      to overwrite the backend while pending frees remain.
//   7. Zero-allocation publication & atomic rollback on oversize, H2D failure, fence failure,
//      pre-alloc fault, or thrown callback exception.

#include <algorithm>
#include <atomic>
#include <cctype>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <limits>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace b70 {

namespace vision_stream_detail {

inline uint64_t next_vision_stream_ring_instance_id() noexcept {
    static std::atomic<uint64_t> counter{0};
    return counter.fetch_add(1, std::memory_order_relaxed) + 1;
}

inline bool checked_add_u64(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    if (a > std::numeric_limits<uint64_t>::max() - b) return false;
    out = a + b;
    return true;
}

inline bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    if (a != 0u && b > std::numeric_limits<uint64_t>::max() / a) return false;
    out = a * b;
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

} // namespace vision_stream_detail

inline constexpr uint32_t kVisionStreamDefaultSlots = 2u;
inline constexpr uint32_t kVisionStreamMaxSlots = 8u;
inline constexpr uint64_t kVisionStreamDefaultSlotBytes = 32ull << 20;      // 32 MiB/slot
inline constexpr uint64_t kVisionStreamDefaultMaxScratchBytes = 64ull << 20; // 64 MiB total (2 x 32 MiB)
inline constexpr uint64_t kVisionStreamHardMaxScratchBytes = 256ull << 20;   // 256 MiB ceiling

enum class VisionStreamDrainMode : uint8_t {
    FailIfPinned = 0,
    WaitForPinned = 1
};

enum class VisionStreamStatus : uint8_t {
    Ok = 0,
    Disabled = 1,
    InvalidConfig = 2,
    InvalidLayer = 3,
    LayerOversize = 4,
    DuplicateLayer = 5,
    UnknownLayer = 6,
    HostBudgetExceeded = 7,
    LayerAlreadyResident = 8,
    RingBusyAllSlotsPinned = 9,
    SlotNotReady = 10,
    InvalidHandle = 11,
    ForeignRingHandle = 12,
    StaleEpoch = 13,
    InvalidFence = 14,
    GpuAllocFailed = 15,
    HostAllocFailed = 16,
    ComputeFenceFailed = 17,
    H2DCopyFailed = 18,
    BcsCopyFenceFailed = 19,
    FreeFailedRetained = 20,
    BusyActiveLeases = 21,
    PendingFreesRemaining = 22,
    ShuttingDown = 23,
    AllocFailed = 24
};

inline constexpr const char* vision_stream_status_name(VisionStreamStatus s) noexcept {
    switch (s) {
        case VisionStreamStatus::Ok: return "Ok";
        case VisionStreamStatus::Disabled: return "Disabled";
        case VisionStreamStatus::InvalidConfig: return "InvalidConfig";
        case VisionStreamStatus::InvalidLayer: return "InvalidLayer";
        case VisionStreamStatus::LayerOversize: return "LayerOversize";
        case VisionStreamStatus::DuplicateLayer: return "DuplicateLayer";
        case VisionStreamStatus::UnknownLayer: return "UnknownLayer";
        case VisionStreamStatus::HostBudgetExceeded: return "HostBudgetExceeded";
        case VisionStreamStatus::LayerAlreadyResident: return "LayerAlreadyResident";
        case VisionStreamStatus::RingBusyAllSlotsPinned: return "RingBusyAllSlotsPinned";
        case VisionStreamStatus::SlotNotReady: return "SlotNotReady";
        case VisionStreamStatus::InvalidHandle: return "InvalidHandle";
        case VisionStreamStatus::ForeignRingHandle: return "ForeignRingHandle";
        case VisionStreamStatus::StaleEpoch: return "StaleEpoch";
        case VisionStreamStatus::InvalidFence: return "InvalidFence";
        case VisionStreamStatus::GpuAllocFailed: return "GpuAllocFailed";
        case VisionStreamStatus::HostAllocFailed: return "HostAllocFailed";
        case VisionStreamStatus::ComputeFenceFailed: return "ComputeFenceFailed";
        case VisionStreamStatus::H2DCopyFailed: return "H2DCopyFailed";
        case VisionStreamStatus::BcsCopyFenceFailed: return "BcsCopyFenceFailed";
        case VisionStreamStatus::FreeFailedRetained: return "FreeFailedRetained";
        case VisionStreamStatus::BusyActiveLeases: return "BusyActiveLeases";
        case VisionStreamStatus::PendingFreesRemaining: return "PendingFreesRemaining";
        case VisionStreamStatus::ShuttingDown: return "ShuttingDown";
        case VisionStreamStatus::AllocFailed: return "AllocFailed";
    }
    return "Unknown";
}

struct VisionStreamEnvConfig {
    bool enabled = false;
    bool invalid_env = false;
    uint32_t slot_count = kVisionStreamDefaultSlots;
    uint64_t slot_bytes = kVisionStreamDefaultSlotBytes;
    uint64_t max_scratch_bytes = kVisionStreamDefaultMaxScratchBytes;
};

// Pure opt-in env parser: default-OFF unless B70_VISION_WEIGHT_STREAM_RING explicitly opts in
// AND bounded ring geometry satisfies slot_count * slot_bytes <= max_scratch_bytes.
inline VisionStreamEnvConfig parse_vision_weight_stream_ring_env(const char* raw_on,
                                                                 const char* raw_slots,
                                                                 const char* raw_slot_mib,
                                                                 const char* raw_max_mib) {
    VisionStreamEnvConfig cfg{};
    const std::string on_s = vision_stream_detail::trim_ascii_lower(raw_on);
    if (on_s.empty() || on_s == "0" || on_s == "false" || on_s == "off" || on_s == "no") {
        cfg.enabled = false;
    } else if (on_s == "1" || on_s == "true" || on_s == "on" || on_s == "yes") {
        cfg.enabled = true;
    } else {
        cfg.enabled = false;
        cfg.invalid_env = true;
        return cfg;
    }

    const std::string slots_s = vision_stream_detail::trim_ascii_lower(raw_slots);
    if (!slots_s.empty()) {
        uint64_t v = 0;
        if (!vision_stream_detail::parse_strict_u64(slots_s, v) ||
            v < 1u || v > kVisionStreamMaxSlots) {
            cfg.enabled = false;
            cfg.invalid_env = true;
            return cfg;
        }
        cfg.slot_count = static_cast<uint32_t>(v);
    }

    const std::string slot_mib_s = vision_stream_detail::trim_ascii_lower(raw_slot_mib);
    if (!slot_mib_s.empty()) {
        uint64_t mib = 0;
        if (!vision_stream_detail::parse_strict_u64(slot_mib_s, mib) ||
            mib < 1u || mib > (kVisionStreamHardMaxScratchBytes >> 20)) {
            cfg.enabled = false;
            cfg.invalid_env = true;
            return cfg;
        }
        cfg.slot_bytes = mib << 20;
    }

    const std::string max_mib_s = vision_stream_detail::trim_ascii_lower(raw_max_mib);
    if (!max_mib_s.empty()) {
        uint64_t mib = 0;
        if (!vision_stream_detail::parse_strict_u64(max_mib_s, mib) ||
            mib < 1u || mib > (kVisionStreamHardMaxScratchBytes >> 20)) {
            cfg.enabled = false;
            cfg.invalid_env = true;
            return cfg;
        }
        cfg.max_scratch_bytes = mib << 20;
    }

    uint64_t total_ring_bytes = 0;
    if (!vision_stream_detail::checked_mul_u64(cfg.slot_count, cfg.slot_bytes, total_ring_bytes) ||
        total_ring_bytes > cfg.max_scratch_bytes ||
        cfg.max_scratch_bytes > kVisionStreamHardMaxScratchBytes) {
        cfg.enabled = false;
        cfg.invalid_env = true;
        return cfg;
    }

    return cfg;
}

inline VisionStreamEnvConfig parse_vision_weight_stream_ring_env() {
    return parse_vision_weight_stream_ring_env(
        std::getenv("B70_VISION_WEIGHT_STREAM_RING"),
        std::getenv("B70_VISION_STREAM_SLOTS"),
        std::getenv("B70_VISION_STREAM_SLOT_MIB"),
        std::getenv("B70_VISION_STREAM_MAX_MIB"));
}

struct VisionStreamRingConfig {
    bool enabled = false;
    uint32_t slot_count = kVisionStreamDefaultSlots;
    uint64_t slot_bytes = kVisionStreamDefaultSlotBytes;
    uint64_t max_scratch_bytes = kVisionStreamDefaultMaxScratchBytes;
    uint64_t max_pinned_host_bytes = 0;

    bool valid() const noexcept {
        if (!enabled) return true;
        if (slot_count < 1u || slot_count > kVisionStreamMaxSlots) return false;
        if (slot_bytes == 0u || max_scratch_bytes == 0u) return false;
        if (max_scratch_bytes > kVisionStreamHardMaxScratchBytes) return false;
        uint64_t total_scratch = 0;
        if (!vision_stream_detail::checked_mul_u64(slot_count, slot_bytes, total_scratch)) return false;
        if (total_scratch > max_scratch_bytes) return false;
        if (max_pinned_host_bytes == 0u) return false;
        return true;
    }
};

struct VisionStreamBackend {
    // Allocate one GPU scratch slot of `slot_bytes`; must write non-zero `out_gpu_handle`.
    std::function<bool(uint32_t slot_index, uint64_t slot_bytes, uint64_t& out_gpu_handle)> alloc_gpu_slot;
    // Free one GPU scratch slot; returning false or throwing retains it fail-closed.
    std::function<bool(uint32_t slot_index, uint64_t gpu_handle)> free_gpu_slot;
    // Allocate one pinned host weight slab for `layer_id`; must write non-zero `out_host_handle`.
    std::function<bool(uint64_t layer_id, uint64_t bytes, uint64_t& out_host_handle)> alloc_pinned_host;
    // Free one pinned host weight slab; returning false or throwing retains it fail-closed.
    std::function<bool(uint64_t layer_id, uint64_t host_handle)> free_pinned_host;
    // Submit async BCS H2D copy from pinned host slab into GPU scratch slot; must write non-zero `out_bcs_fence_id`.
    std::function<bool(uint64_t host_handle, uint64_t gpu_slot_handle, uint64_t bytes, uint64_t& out_bcs_fence_id)>
        submit_h2d_copy;
    // Wait/synchronize until BCS copy `bcs_fence_id` has completed before compute reads the slot.
    std::function<bool(uint64_t bcs_fence_id)> wait_bcs_copy_done;
    // Wait/synchronize until GPU compute `compute_fence_id` has finished reading the slot before overwrite/free.
    std::function<bool(uint64_t compute_fence_id)> wait_compute_done;
    // Optional pre-allocation fault injection hook for CPU OOM tests.
    std::function<bool()> inject_prealloc_failure;

    bool valid() const noexcept {
        return static_cast<bool>(alloc_gpu_slot) &&
               static_cast<bool>(free_gpu_slot) &&
               static_cast<bool>(alloc_pinned_host) &&
               static_cast<bool>(free_pinned_host) &&
               static_cast<bool>(submit_h2d_copy) &&
               static_cast<bool>(wait_bcs_copy_done) &&
               static_cast<bool>(wait_compute_done);
    }
};

struct VisionStreamRingMetrics {
    uint64_t registered_slabs = 0;
    uint64_t pinned_host_bytes = 0;
    uint64_t gpu_scratch_bytes = 0;
    uint64_t prefetches_succeeded = 0;
    uint64_t acquires_succeeded = 0;
    uint64_t oversize_rejections = 0;
    uint64_t host_budget_rejections = 0;
    uint64_t ring_busy_rejections = 0;
    uint64_t compute_fences_waited = 0;
    uint64_t compute_fence_failures = 0;
    uint64_t compute_fence_exceptions = 0;
    uint64_t bcs_fences_waited = 0;
    uint64_t bcs_fence_failures = 0;
    uint64_t bcs_fence_exceptions = 0;
    uint64_t h2d_copy_failures = 0;
    uint64_t h2d_copy_exceptions = 0;
    uint64_t gpu_alloc_failures = 0;
    uint64_t host_alloc_failures = 0;
    uint64_t free_failures = 0;
    uint64_t free_exceptions = 0;
    uint64_t pending_gpu_frees = 0;
    uint64_t pending_host_frees = 0;
    uint64_t pending_host_free_bytes = 0;
    uint64_t quarantined_slots = 0;
    uint64_t foreign_handle_rejections = 0;
    uint64_t stale_epoch_rejections = 0;
    uint64_t alloc_failures = 0;
    uint64_t active_leases = 0;
    uint64_t epoch = 0;
    bool enabled = false;
};

struct ScratchSlotToken {
    uint64_t ring_instance_id = 0;
    uint64_t ring_epoch = 0;
    uint64_t lease_seq = 0;
    uint32_t slot_index = 0;
    uint64_t gpu_handle = 0;
    uint64_t layer_id = 0;
    uint64_t bytes = 0;

    bool valid() const noexcept {
        return ring_instance_id != 0u && ring_epoch != 0u && lease_seq != 0u &&
               gpu_handle != 0u && layer_id != 0u && bytes != 0u;
    }
};

class VisionWeightStreamRing;

namespace vision_stream_detail {

enum class SlotState : uint8_t {
    Free = 0,
    Copying = 1,
    Ready = 2,
    WaitingCopy = 3,
    InCompute = 4,
    ComputePending = 5,
    PendingBcsDrain = 6 // quarantined: partial nonzero bcs_fence_id from failed/thrown submit_h2d_copy
};

struct ScratchSlot {
    uint32_t slot_index = 0;
    uint64_t gpu_handle = 0;
    uint64_t capacity_bytes = 0;
    SlotState state = SlotState::Free;
    uint64_t layer_id = 0;
    uint64_t valid_bytes = 0;
    uint64_t bcs_fence_id = 0;
    uint64_t compute_fence_id = 0;
    uint64_t lease_seq = 0;
};

struct HostWeightSlab {
    uint64_t layer_id = 0;
    uint64_t host_handle = 0;
    uint64_t bytes = 0;
};

struct PendingGpuFree {
    uint32_t slot_index = 0;
    uint64_t gpu_handle = 0;
    uint64_t failed_attempts = 0;
};

struct PendingHostFree {
    uint64_t layer_id = 0;
    uint64_t host_handle = 0;
    uint64_t bytes = 0;
    uint64_t failed_attempts = 0;
};

struct RingCore {
    const uint64_t instance_id = next_vision_stream_ring_instance_id();

    mutable std::mutex mu;
    std::condition_variable state_cv;

    bool enabled = false;
    bool closing = false;
    uint64_t epoch = 1;
    uint32_t slot_count = 0;
    uint64_t slot_bytes = 0;
    uint64_t max_scratch_bytes = 0;
    uint64_t max_pinned_host_bytes = 0;
    uint64_t pinned_host_bytes = 0;
    uint64_t pending_host_free_bytes = 0;
    uint32_t next_slot_cursor = 0;
    uint64_t next_lease_seq = 0;

    uint64_t active_leases_total = 0;
    uint64_t inflight_ops = 0; // active prefetches / copy-waits / host-allocs

    VisionStreamBackend backend{};
    std::vector<ScratchSlot> slots;
    std::unordered_map<uint64_t, HostWeightSlab> slabs;
    std::list<PendingGpuFree> pending_gpu_frees;
    std::list<PendingHostFree> pending_host_frees;

    VisionStreamRingMetrics metrics{};

    void release_slot_lease_noexcept(uint32_t slot_index,
                                     uint64_t expected_lease_seq,
                                     uint64_t compute_fence_id) noexcept {
        std::lock_guard<std::mutex> lk(mu);
        if (slot_index < slots.size()) {
            auto& s = slots[slot_index];
            if (s.state == SlotState::InCompute && s.lease_seq == expected_lease_seq) {
                if (compute_fence_id != 0u) {
                    s.state = SlotState::ComputePending;
                    s.compute_fence_id = compute_fence_id;
                    s.bcs_fence_id = 0;
                } else {
                    s.state = SlotState::Free;
                    s.layer_id = 0;
                    s.valid_bytes = 0;
                    s.bcs_fence_id = 0;
                    s.compute_fence_id = 0;
                }
                if (active_leases_total > 0) --active_leases_total;
                metrics.active_leases = active_leases_total;
                state_cv.notify_all();
            }
        }
    }
};

} // namespace vision_stream_detail

// Move-only RAII lease pinning one GPU scratch slot while compute reads its streamed weight matrix.
// While alive, no producer can overwrite, reclaim, or free the slot.
class ScratchSlotLease {
public:
    ScratchSlotLease() noexcept = default;
    ScratchSlotLease(const ScratchSlotLease&) = delete;
    ScratchSlotLease& operator=(const ScratchSlotLease&) = delete;

    ScratchSlotLease(ScratchSlotLease&& other) noexcept
        : core_(std::move(other.core_)),
          ring_instance_id_(other.ring_instance_id_),
          ring_epoch_(other.ring_epoch_),
          slot_index_(other.slot_index_),
          gpu_handle_(other.gpu_handle_),
          layer_id_(other.layer_id_),
          bytes_(other.bytes_),
          lease_seq_(other.lease_seq_),
          armed_compute_fence_id_(other.armed_compute_fence_id_) {
        other.clear_fields_noexcept();
    }

    ScratchSlotLease& operator=(ScratchSlotLease&& other) noexcept {
        if (this != &other) {
            release();
            core_ = std::move(other.core_);
            ring_instance_id_ = other.ring_instance_id_;
            ring_epoch_ = other.ring_epoch_;
            slot_index_ = other.slot_index_;
            gpu_handle_ = other.gpu_handle_;
            layer_id_ = other.layer_id_;
            bytes_ = other.bytes_;
            lease_seq_ = other.lease_seq_;
            armed_compute_fence_id_ = other.armed_compute_fence_id_;
            other.clear_fields_noexcept();
        }
        return *this;
    }

    ~ScratchSlotLease() noexcept {
        release();
    }

    bool valid() const noexcept {
        return core_ != nullptr && gpu_handle_ != 0u && lease_seq_ != 0u;
    }

    explicit operator bool() const noexcept { return valid(); }

    uint64_t ring_instance_id() const noexcept { return ring_instance_id_; }
    uint64_t ring_epoch() const noexcept { return ring_epoch_; }
    uint32_t slot_index() const noexcept { return slot_index_; }
    uint64_t gpu_handle() const noexcept { return gpu_handle_; }
    uint64_t layer_id() const noexcept { return layer_id_; }
    uint64_t bytes() const noexcept { return bytes_; }

    // Arm a compute completion fence on this lease so RAII scope exit marks the slot
    // ComputePending(fence_id) even if the scope unwinds via exception after kernel launch.
    bool arm_compute_fence(uint64_t compute_fence_id) noexcept {
        if (!valid() || compute_fence_id == 0u) return false;
        armed_compute_fence_id_ = compute_fence_id;
        return true;
    }

    ScratchSlotToken token() const noexcept {
        if (!valid()) return {};
        return ScratchSlotToken{
            ring_instance_id_, ring_epoch_, lease_seq_, slot_index_, gpu_handle_, layer_id_, bytes_};
    }

    void release() noexcept {
        if (core_ && lease_seq_ != 0u) {
            core_->release_slot_lease_noexcept(slot_index_, lease_seq_, armed_compute_fence_id_);
        }
        core_.reset();
        clear_fields_noexcept();
    }

private:
    friend class VisionWeightStreamRing;

    ScratchSlotLease(std::shared_ptr<vision_stream_detail::RingCore> core,
                     uint64_t instance_id,
                     uint64_t epoch,
                     uint32_t slot_index,
                     uint64_t gpu_handle,
                     uint64_t layer_id,
                     uint64_t bytes,
                     uint64_t lease_seq) noexcept
        : core_(std::move(core)),
          ring_instance_id_(instance_id),
          ring_epoch_(epoch),
          slot_index_(slot_index),
          gpu_handle_(gpu_handle),
          layer_id_(layer_id),
          bytes_(bytes),
          lease_seq_(lease_seq),
          armed_compute_fence_id_(0) {}

    void release_with_fence_noexcept(uint64_t compute_fence_id) noexcept {
        if (core_ && lease_seq_ != 0u) {
            core_->release_slot_lease_noexcept(slot_index_, lease_seq_, compute_fence_id);
        }
        core_.reset();
        clear_fields_noexcept();
    }

    void clear_fields_noexcept() noexcept {
        ring_instance_id_ = 0;
        ring_epoch_ = 0;
        slot_index_ = 0;
        gpu_handle_ = 0;
        layer_id_ = 0;
        bytes_ = 0;
        lease_seq_ = 0;
        armed_compute_fence_id_ = 0;
    }

    std::shared_ptr<vision_stream_detail::RingCore> core_;
    uint64_t ring_instance_id_ = 0;
    uint64_t ring_epoch_ = 0;
    uint32_t slot_index_ = 0;
    uint64_t gpu_handle_ = 0;
    uint64_t layer_id_ = 0;
    uint64_t bytes_ = 0;
    uint64_t lease_seq_ = 0;
    uint64_t armed_compute_fence_id_ = 0;
};

class VisionWeightStreamRing {
public:
    VisionWeightStreamRing()
        : core_(std::make_shared<vision_stream_detail::RingCore>()) {}

    VisionWeightStreamRing(const VisionWeightStreamRing&) = delete;
    VisionWeightStreamRing& operator=(const VisionWeightStreamRing&) = delete;
    VisionWeightStreamRing(VisionWeightStreamRing&&) = delete;
    VisionWeightStreamRing& operator=(VisionWeightStreamRing&&) = delete;

    ~VisionWeightStreamRing() noexcept {
        try {
            (void)shutdown(VisionStreamDrainMode::FailIfPinned);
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

    VisionStreamRingMetrics metrics() const noexcept {
        std::lock_guard<std::mutex> lk(core_->mu);
        VisionStreamRingMetrics m = core_->metrics;
        m.registered_slabs = core_->slabs.size();
        m.pinned_host_bytes = core_->pinned_host_bytes;
        m.gpu_scratch_bytes = core_->slots.size() * core_->slot_bytes;
        m.pending_gpu_frees = core_->pending_gpu_frees.size();
        m.pending_host_frees = core_->pending_host_frees.size();
        m.pending_host_free_bytes = core_->pending_host_free_bytes;
        uint64_t q_slots = 0;
        for (const auto& s : core_->slots) {
            if (s.state == vision_stream_detail::SlotState::PendingBcsDrain) ++q_slots;
        }
        m.quarantined_slots = q_slots;
        m.active_leases = core_->active_leases_total;
        m.epoch = core_->epoch;
        m.enabled = core_->enabled && !core_->closing;
        return m;
    }

    std::vector<uint64_t> pending_gpu_free_handles() const {
        std::lock_guard<std::mutex> lk(core_->mu);
        std::vector<uint64_t> out;
        out.reserve(core_->pending_gpu_frees.size());
        for (const auto& r : core_->pending_gpu_frees) out.push_back(r.gpu_handle);
        return out;
    }

    std::vector<uint64_t> pending_host_free_handles() const {
        std::lock_guard<std::mutex> lk(core_->mu);
        std::vector<uint64_t> out;
        out.reserve(core_->pending_host_frees.size());
        for (const auto& r : core_->pending_host_frees) out.push_back(r.host_handle);
        return out;
    }

    // Serialized by lifecycle_mu_. Drains any existing ring, frees its GPU scratch slots and
    // pinned host slabs, and allocates the new bounded N-slot GPU scratch ring atomically.
    // Rolls back all partial GPU allocations if any slot allocation fails or throws.
    VisionStreamStatus configure(const VisionStreamRingConfig& cfg,
                                 VisionStreamBackend backend,
                                 VisionStreamDrainMode drain_mode = VisionStreamDrainMode::FailIfPinned) {
        if (!cfg.valid()) return VisionStreamStatus::InvalidConfig;
        if (cfg.enabled && !backend.valid()) return VisionStreamStatus::InvalidConfig;

        std::lock_guard<std::mutex> life_lk(lifecycle_mu_);

        VisionStreamStatus drain_st = drain_and_teardown_under_lifecycle_locked(drain_mode, /*mark_disabled=*/false);
        if (drain_st != VisionStreamStatus::Ok) {
            return drain_st;
        }

        {
            std::lock_guard<std::mutex> lk(core_->mu);
            if (!core_->pending_gpu_frees.empty() || !core_->pending_host_frees.empty()) {
                return VisionStreamStatus::PendingFreesRemaining;
            }
        }

        std::vector<vision_stream_detail::ScratchSlot> new_slots;
        std::list<vision_stream_detail::PendingGpuFree> rollback_nodes;
        if (cfg.enabled) {
            try {
                if (backend.inject_prealloc_failure && backend.inject_prealloc_failure()) {
                    std::lock_guard<std::mutex> lk(core_->mu);
                    ++core_->metrics.alloc_failures;
                    return VisionStreamStatus::AllocFailed;
                }
                new_slots.reserve(cfg.slot_count);
                for (uint32_t i = 0; i < cfg.slot_count; ++i) rollback_nodes.emplace_back();
            } catch (...) {
                std::lock_guard<std::mutex> lk(core_->mu);
                ++core_->metrics.alloc_failures;
                return VisionStreamStatus::AllocFailed;
            }

            // Allocate all GPU scratch slots OUTSIDE core_->mu; atomic rollback on any failure!
            bool alloc_ok = true;
            for (uint32_t i = 0; i < cfg.slot_count; ++i) {
                uint64_t h = 0;
                bool ok = false;
                try {
                    ok = backend.alloc_gpu_slot(i, cfg.slot_bytes, h) && (h != 0u);
                } catch (...) {
                    ok = false;
                    // Do NOT zero h: if backend wrote a nonzero partial GPU handle before
                    // returning false or throwing, include it in rollback free/retention!
                }
                if (!ok) {
                    if (h != 0u) {
                        vision_stream_detail::ScratchSlot partial{};
                        partial.slot_index = i;
                        partial.gpu_handle = h;
                        partial.capacity_bytes = cfg.slot_bytes;
                        partial.state = vision_stream_detail::SlotState::Free;
                        new_slots.push_back(partial);
                    }
                    alloc_ok = false;
                    break;
                }
                vision_stream_detail::ScratchSlot slot{};
                slot.slot_index = i;
                slot.gpu_handle = h;
                slot.capacity_bytes = cfg.slot_bytes;
                slot.state = vision_stream_detail::SlotState::Free;
                new_slots.push_back(slot);
            }

            if (!alloc_ok) {
                // Roll back already allocated (and any partial nonzero) slots cleanly,
                // retaining any failed free fail-closed!
                bool any_free_failed = false;
                for (const auto& s : new_slots) {
                    bool freed = false;
                    bool threw = false;
                    try {
                        freed = backend.free_gpu_slot(s.slot_index, s.gpu_handle);
                    } catch (...) {
                        freed = false;
                        threw = true;
                    }
                    if (!freed) {
                        any_free_failed = true;
                        std::lock_guard<std::mutex> lk(core_->mu);
                        ++core_->metrics.free_failures;
                        if (threw) ++core_->metrics.free_exceptions;
                        auto node_it = rollback_nodes.begin();
                        node_it->slot_index = s.slot_index;
                        node_it->gpu_handle = s.gpu_handle;
                        node_it->failed_attempts = 1;
                        core_->pending_gpu_frees.splice(core_->pending_gpu_frees.end(), rollback_nodes, node_it);
                    }
                }
                std::lock_guard<std::mutex> lk(core_->mu);
                if (any_free_failed) {
                    // Move backend noexcept so retry_pending_frees() can reclaim retained handles!
                    core_->backend = std::move(backend);
                }
                ++core_->metrics.gpu_alloc_failures;
                return VisionStreamStatus::GpuAllocFailed;
            }
        }

        // Zero-alloc noexcept commit of new ring configuration under core_->mu.
        {
            std::lock_guard<std::mutex> lk(core_->mu);
            core_->enabled = cfg.enabled;
            core_->closing = false;
            core_->slot_count = cfg.enabled ? cfg.slot_count : 0u;
            core_->slot_bytes = cfg.enabled ? cfg.slot_bytes : 0u;
            core_->max_scratch_bytes = cfg.enabled ? cfg.max_scratch_bytes : 0u;
            core_->max_pinned_host_bytes = cfg.enabled ? cfg.max_pinned_host_bytes : 0u;
            core_->pinned_host_bytes = 0;
            core_->pending_host_free_bytes = 0;
            core_->next_slot_cursor = 0;
            core_->slots = std::move(new_slots);
            core_->backend = std::move(backend);
            ++core_->epoch;
            core_->metrics.epoch = core_->epoch;
            core_->metrics.enabled = core_->enabled;
            core_->state_cv.notify_all();
        }
        return VisionStreamStatus::Ok;
    }

    // Serialized by lifecycle_mu_. Drains active leases/ops, waits on all pending compute/BCS
    // fences, frees all GPU scratch slots and pinned host slabs, and disables the ring.
    VisionStreamStatus shutdown(VisionStreamDrainMode drain_mode = VisionStreamDrainMode::FailIfPinned) {
        std::lock_guard<std::mutex> life_lk(lifecycle_mu_);
        return drain_and_teardown_under_lifecycle_locked(drain_mode, /*mark_disabled=*/true);
    }

    // Retry freeing any GPU scratch slots or pinned host slabs retained fail-closed.
    VisionStreamStatus retry_pending_frees() {
        std::lock_guard<std::mutex> life_lk(lifecycle_mu_);
        return retry_pending_frees_under_lifecycle_locked();
    }

    // Register a pinned host weight slab for `layer_id` (`bytes` <= slot_bytes, within host cap).
    // Fails closed on oversize layer BEFORE allocating a single byte!
    VisionStreamStatus register_host_slab(uint64_t layer_id, uint64_t bytes) {
        if (layer_id == 0u || bytes == 0u) return VisionStreamStatus::InvalidLayer;

        VisionStreamBackend backend_copy;
        uint64_t captured_epoch = 0;
        std::list<vision_stream_detail::PendingHostFree> rollback_free_node;

        try {
            bool inject_fail = false;
            {
                std::lock_guard<std::mutex> lk(core_->mu);
                if (core_->backend.inject_prealloc_failure) inject_fail = core_->backend.inject_prealloc_failure();
            }
            if (inject_fail) {
                std::lock_guard<std::mutex> lk(core_->mu);
                ++core_->metrics.alloc_failures;
                return VisionStreamStatus::AllocFailed;
            }
            rollback_free_node.emplace_back();
        } catch (...) {
            std::lock_guard<std::mutex> lk(core_->mu);
            ++core_->metrics.alloc_failures;
            return VisionStreamStatus::AllocFailed;
        }

        // Pre-validate capacity, oversize refusal, duplicate check, and pre-reserve map entry!
        {
            std::lock_guard<std::mutex> lk(core_->mu);
            if (!core_->enabled) return VisionStreamStatus::Disabled;
            if (core_->closing) return VisionStreamStatus::ShuttingDown;
            if (bytes > core_->slot_bytes) {
                ++core_->metrics.oversize_rejections;
                return VisionStreamStatus::LayerOversize;
            }
            if (core_->slabs.find(layer_id) != core_->slabs.end()) {
                return VisionStreamStatus::DuplicateLayer;
            }
            uint64_t next_host_bytes = 0;
            if (!vision_stream_detail::checked_add_u64(core_->pinned_host_bytes, bytes, next_host_bytes) ||
                next_host_bytes > core_->max_pinned_host_bytes) {
                ++core_->metrics.host_budget_rejections;
                return VisionStreamStatus::HostBudgetExceeded;
            }
            try {
                // Copy backend BEFORE mutating slabs / host byte budget / inflight_ops so a
                // throwing std::function copy leaves zero state mutated!
                backend_copy = core_->backend;
                // Pre-insert placeholder slab (host_handle == 0) so commit/rollback is zero-alloc noexcept!
                core_->slabs.emplace(layer_id, vision_stream_detail::HostWeightSlab{layer_id, 0u, bytes});
            } catch (...) {
                ++core_->metrics.alloc_failures;
                return VisionStreamStatus::AllocFailed;
            }
            core_->pinned_host_bytes = next_host_bytes;
            ++core_->inflight_ops;
            captured_epoch = core_->epoch;
        }

        // Allocate pinned host slab OUTSIDE core_->mu.
        uint64_t host_handle = 0;
        bool alloc_ok = false;
        try {
            alloc_ok = backend_copy.alloc_pinned_host(layer_id, bytes, host_handle) && (host_handle != 0u);
        } catch (...) {
            alloc_ok = false;
            // Do NOT zero host_handle: if backend wrote a nonzero partial handle before
            // returning false or throwing, free or retain it fail-closed below!
        }

        if (!alloc_ok) {
            bool partial_freed = false;
            bool partial_free_threw = false;
            const bool had_partial_handle = (host_handle != 0u);
            if (had_partial_handle) {
                try {
                    partial_freed = backend_copy.free_pinned_host(layer_id, host_handle);
                } catch (...) {
                    partial_freed = false;
                    partial_free_threw = true;
                }
            }
            // Zero-allocation noexcept rollback of placeholder (+ fail-closed retention of
            // any unfreeable partial host handle, keeping physical bytes charged in
            // pinned_host_bytes until retry_pending_frees() actually frees it!).
            std::lock_guard<std::mutex> lk(core_->mu);
            auto it = core_->slabs.find(layer_id);
            if (it != core_->slabs.end() && it->second.host_handle == 0u) {
                core_->slabs.erase(it);
            }
            if (had_partial_handle && !partial_freed) {
                ++core_->metrics.free_failures;
                if (partial_free_threw) ++core_->metrics.free_exceptions;
                rollback_free_node.front().layer_id = layer_id;
                rollback_free_node.front().host_handle = host_handle;
                rollback_free_node.front().bytes = bytes;
                rollback_free_node.front().failed_attempts = 1;
                core_->pending_host_frees.splice(core_->pending_host_frees.end(), rollback_free_node);
                core_->pending_host_free_bytes += bytes;
                // Keep `bytes` charged in core_->pinned_host_bytes until freed!
            } else {
                if (core_->pinned_host_bytes >= bytes) core_->pinned_host_bytes -= bytes;
            }
            if (core_->inflight_ops > 0) --core_->inflight_ops;
            ++core_->metrics.host_alloc_failures;
            core_->state_cv.notify_all();
            return VisionStreamStatus::HostAllocFailed;
        }

        // Zero-allocation noexcept commit (or rollback if shutdown raced).
        bool aborted_by_shutdown = false;
        {
            std::lock_guard<std::mutex> lk(core_->mu);
            if (core_->closing || !core_->enabled || core_->epoch != captured_epoch) {
                auto it = core_->slabs.find(layer_id);
                if (it != core_->slabs.end() && it->second.host_handle == 0u) {
                    core_->slabs.erase(it);
                }
                // Keep `bytes` charged in pinned_host_bytes until free_pinned_host succeeds below!
                aborted_by_shutdown = true;
            } else {
                auto it = core_->slabs.find(layer_id);
                if (it != core_->slabs.end()) {
                    it->second.host_handle = host_handle;
                }
                if (core_->inflight_ops > 0) --core_->inflight_ops;
                core_->state_cv.notify_all();
                return VisionStreamStatus::Ok;
            }
        }

        if (aborted_by_shutdown) {
            bool freed = false;
            bool threw = false;
            try {
                freed = backend_copy.free_pinned_host(layer_id, host_handle);
            } catch (...) {
                freed = false;
                threw = true;
            }
            std::lock_guard<std::mutex> lk(core_->mu);
            if (!freed) {
                ++core_->metrics.free_failures;
                if (threw) ++core_->metrics.free_exceptions;
                rollback_free_node.front().layer_id = layer_id;
                rollback_free_node.front().host_handle = host_handle;
                rollback_free_node.front().bytes = bytes;
                rollback_free_node.front().failed_attempts = 1;
                core_->pending_host_frees.splice(core_->pending_host_frees.end(), rollback_free_node);
                core_->pending_host_free_bytes += bytes;
            } else {
                if (core_->pinned_host_bytes >= bytes) core_->pinned_host_bytes -= bytes;
            }
            if (core_->inflight_ops > 0) --core_->inflight_ops;
            core_->state_cv.notify_all();
            return VisionStreamStatus::ShuttingDown;
        }
        return VisionStreamStatus::Ok;
    }

    // Producer step: stream registered pinned host slab `layer_id` into an available GPU scratch
    // slot via BCS H2D DMA. If reusing a ComputePending slot, ALWAYS waits on WaitComputeDoneFn
    // BEFORE submitting H2D copy (preventing overwrite-before-compute-reads-done!).
    VisionStreamStatus prefetch_layer(uint64_t layer_id, uint32_t& out_slot_index) {
        out_slot_index = 0;
        if (layer_id == 0u) return VisionStreamStatus::InvalidLayer;

        uint32_t chosen_slot = 0;
        uint64_t gpu_handle = 0;
        uint64_t host_handle = 0;
        uint64_t bytes = 0;
        uint64_t old_compute_fence = 0;
        uint64_t old_bcs_drain_fence = 0;
        uint64_t old_layer_id = 0;
        uint64_t old_valid_bytes = 0;
        bool had_compute_fence = false;
        bool had_pending_bcs_drain = false;
        uint64_t captured_epoch = 0;
        VisionStreamBackend backend_copy;

        {
            std::lock_guard<std::mutex> lk(core_->mu);
            if (!core_->enabled) return VisionStreamStatus::Disabled;
            if (core_->closing) return VisionStreamStatus::ShuttingDown;

            auto sit = core_->slabs.find(layer_id);
            if (sit == core_->slabs.end() || sit->second.host_handle == 0u) {
                return VisionStreamStatus::UnknownLayer;
            }
            if (sit->second.bytes > core_->slot_bytes) {
                ++core_->metrics.oversize_rejections;
                return VisionStreamStatus::LayerOversize;
            }
            host_handle = sit->second.host_handle;
            bytes = sit->second.bytes;

            // Refuse duplicate concurrent residency of the same layer in Ready/Copying/WaitingCopy/InCompute.
            for (const auto& s : core_->slots) {
                if (s.layer_id == layer_id &&
                    (s.state == vision_stream_detail::SlotState::Copying ||
                     s.state == vision_stream_detail::SlotState::Ready ||
                     s.state == vision_stream_detail::SlotState::WaitingCopy ||
                     s.state == vision_stream_detail::SlotState::InCompute)) {
                    return VisionStreamStatus::LayerAlreadyResident;
                }
            }

            // Pick next available Free or ComputePending slot in round-robin order;
            // if none, select a quarantined PendingBcsDrain slot so we drain its BCS fence
            // strictly before reusing/overwriting it!
            bool found = false;
            const uint32_t n = static_cast<uint32_t>(core_->slots.size());
            for (uint32_t step = 0; step < n; ++step) {
                const uint32_t idx = (core_->next_slot_cursor + step) % n;
                const auto& s = core_->slots[idx];
                if (s.state == vision_stream_detail::SlotState::Free ||
                    s.state == vision_stream_detail::SlotState::ComputePending) {
                    chosen_slot = idx;
                    found = true;
                    break;
                }
            }
            if (!found) {
                for (uint32_t step = 0; step < n; ++step) {
                    const uint32_t idx = (core_->next_slot_cursor + step) % n;
                    const auto& s = core_->slots[idx];
                    if (s.state == vision_stream_detail::SlotState::PendingBcsDrain) {
                        chosen_slot = idx;
                        found = true;
                        break;
                    }
                }
            }
            if (!found) {
                ++core_->metrics.ring_busy_rejections;
                return VisionStreamStatus::RingBusyAllSlotsPinned;
            }
            // Copy backend BEFORE mutating slot state, cursor, or inflight_ops!
            try {
                backend_copy = core_->backend;
            } catch (...) {
                ++core_->metrics.alloc_failures;
                return VisionStreamStatus::AllocFailed;
            }
            auto& s = core_->slots[chosen_slot];
            gpu_handle = s.gpu_handle;
            had_compute_fence = (s.state == vision_stream_detail::SlotState::ComputePending);
            had_pending_bcs_drain = (s.state == vision_stream_detail::SlotState::PendingBcsDrain);
            old_compute_fence = s.compute_fence_id;
            old_bcs_drain_fence = s.bcs_fence_id;
            old_layer_id = s.layer_id;
            old_valid_bytes = s.valid_bytes;
            s.state = vision_stream_detail::SlotState::Copying;
            s.layer_id = layer_id;
            s.valid_bytes = bytes;
            core_->next_slot_cursor = (chosen_slot + 1u) % n;
            ++core_->inflight_ops;
            captured_epoch = core_->epoch;
        }

        // Step 1a: If reclaiming a quarantined PendingBcsDrain slot, MUST drain its prior
        // partial BCS DMA fence BEFORE overwriting GPU scratch!
        if (had_pending_bcs_drain && old_bcs_drain_fence != 0u) {
            bool drained = false;
            bool drain_threw = false;
            try {
                drained = backend_copy.wait_bcs_copy_done(old_bcs_drain_fence);
            } catch (...) {
                drained = false;
                drain_threw = true;
            }
            if (!drained) {
                // Keep slot quarantined fail-closed with its pending BCS fence! Zero H2D submitted!
                std::lock_guard<std::mutex> lk(core_->mu);
                ++core_->metrics.bcs_fence_failures;
                if (drain_threw) ++core_->metrics.bcs_fence_exceptions;
                if (core_->epoch == captured_epoch && chosen_slot < core_->slots.size()) {
                    auto& s = core_->slots[chosen_slot];
                    s.state = vision_stream_detail::SlotState::PendingBcsDrain;
                    s.bcs_fence_id = old_bcs_drain_fence;
                    s.compute_fence_id = 0;
                    s.layer_id = 0;
                    s.valid_bytes = 0;
                }
                if (core_->inflight_ops > 0) --core_->inflight_ops;
                core_->state_cv.notify_all();
                return VisionStreamStatus::BcsCopyFenceFailed;
            }
            std::lock_guard<std::mutex> lk(core_->mu);
            ++core_->metrics.bcs_fences_waited;
        }

        // Step 1b: Wait for prior consumer compute kernel BEFORE overwriting the slot!
        if (had_compute_fence) {
            bool compute_done = false;
            bool compute_threw = false;
            try {
                compute_done = backend_copy.wait_compute_done(old_compute_fence);
            } catch (...) {
                compute_done = false;
                compute_threw = true;
            }
            if (!compute_done) {
                // Roll back cleanly to ComputePending with original fence! Zero H2D submitted!
                std::lock_guard<std::mutex> lk(core_->mu);
                ++core_->metrics.compute_fence_failures;
                if (compute_threw) ++core_->metrics.compute_fence_exceptions;
                if (core_->epoch == captured_epoch && chosen_slot < core_->slots.size()) {
                    auto& s = core_->slots[chosen_slot];
                    s.state = vision_stream_detail::SlotState::ComputePending;
                    s.compute_fence_id = old_compute_fence;
                    s.layer_id = old_layer_id;
                    s.valid_bytes = old_valid_bytes;
                }
                if (core_->inflight_ops > 0) --core_->inflight_ops;
                core_->state_cv.notify_all();
                return VisionStreamStatus::ComputeFenceFailed;
            }
            std::lock_guard<std::mutex> lk(core_->mu);
            ++core_->metrics.compute_fences_waited;
        }

        // Step 2: Submit async BCS H2D copy OUTSIDE core_->mu.
        uint64_t bcs_fence_id = 0;
        bool copy_ok = false;
        bool copy_threw = false;
        try {
            copy_ok = backend_copy.submit_h2d_copy(host_handle, gpu_handle, bytes, bcs_fence_id) &&
                      (bcs_fence_id != 0u);
        } catch (...) {
            copy_ok = false;
            copy_threw = true;
            // Do NOT zero bcs_fence_id: if async BCS DMA was submitted before returning
            // false or throwing, quarantine the slot in PendingBcsDrain until drained!
        }

        if (!copy_ok) {
            std::lock_guard<std::mutex> lk(core_->mu);
            ++core_->metrics.h2d_copy_failures;
            if (copy_threw) ++core_->metrics.h2d_copy_exceptions;
            if (core_->epoch == captured_epoch && chosen_slot < core_->slots.size()) {
                auto& s = core_->slots[chosen_slot];
                s.layer_id = 0;
                s.valid_bytes = 0;
                s.compute_fence_id = 0;
                if (bcs_fence_id != 0u) {
                    // Fail-closed quarantine: non-consumable and non-overwritable until
                    // wait_bcs_copy_done(bcs_fence_id) succeeds!
                    s.state = vision_stream_detail::SlotState::PendingBcsDrain;
                    s.bcs_fence_id = bcs_fence_id;
                } else {
                    s.state = vision_stream_detail::SlotState::Free;
                    s.bcs_fence_id = 0;
                }
            }
            if (core_->inflight_ops > 0) --core_->inflight_ops;
            core_->state_cv.notify_all();
            return VisionStreamStatus::H2DCopyFailed;
        }

        // Step 3: Zero-allocation noexcept publish of Ready slot with BCS fence ID.
        {
            std::lock_guard<std::mutex> lk(core_->mu);
            if (core_->epoch == captured_epoch && chosen_slot < core_->slots.size()) {
                auto& s = core_->slots[chosen_slot];
                s.state = vision_stream_detail::SlotState::Ready;
                s.layer_id = layer_id;
                s.valid_bytes = bytes;
                s.bcs_fence_id = bcs_fence_id;
                s.compute_fence_id = 0;
            }
            ++core_->metrics.prefetches_succeeded;
            if (core_->inflight_ops > 0) --core_->inflight_ops;
            core_->state_cv.notify_all();
        }
        out_slot_index = chosen_slot;
        return VisionStreamStatus::Ok;
    }

    // Consumer step: wait for BCS H2D copy completion (`WaitBcsCopyDoneFn`) and acquire a
    // pinned move-only RAII ScratchSlotLease for `layer_id`.
    VisionStreamStatus acquire_ready_slot(uint64_t layer_id, ScratchSlotLease& out_lease) {
        out_lease.release();
        if (layer_id == 0u) return VisionStreamStatus::InvalidLayer;

        uint32_t chosen_slot = 0;
        uint64_t gpu_handle = 0;
        uint64_t bytes = 0;
        uint64_t bcs_fence_id = 0;
        uint64_t captured_epoch = 0;
        VisionStreamBackend backend_copy;

        {
            std::lock_guard<std::mutex> lk(core_->mu);
            if (!core_->enabled) return VisionStreamStatus::Disabled;
            if (core_->closing) return VisionStreamStatus::ShuttingDown;

            bool found = false;
            for (const auto& s : core_->slots) {
                if (s.state == vision_stream_detail::SlotState::Ready && s.layer_id == layer_id) {
                    chosen_slot = s.slot_index;
                    found = true;
                    break;
                }
            }
            if (!found) return VisionStreamStatus::SlotNotReady;

            // Copy backend BEFORE mutating slot state or inflight_ops!
            try {
                backend_copy = core_->backend;
            } catch (...) {
                ++core_->metrics.alloc_failures;
                return VisionStreamStatus::AllocFailed;
            }
            auto& s = core_->slots[chosen_slot];
            gpu_handle = s.gpu_handle;
            bytes = s.valid_bytes;
            bcs_fence_id = s.bcs_fence_id;
            s.state = vision_stream_detail::SlotState::WaitingCopy;
            ++core_->inflight_ops;
            captured_epoch = core_->epoch;
        }

        // Wait on BCS copy-done fence OUTSIDE core_->mu BEFORE exposing slot to compute!
        bool copy_done = false;
        bool copy_threw = false;
        try {
            copy_done = backend_copy.wait_bcs_copy_done(bcs_fence_id);
        } catch (...) {
            copy_done = false;
            copy_threw = true;
        }

        if (!copy_done) {
            std::lock_guard<std::mutex> lk(core_->mu);
            ++core_->metrics.bcs_fence_failures;
            if (copy_threw) ++core_->metrics.bcs_fence_exceptions;
            if (core_->epoch == captured_epoch && chosen_slot < core_->slots.size()) {
                auto& s = core_->slots[chosen_slot];
                s.state = vision_stream_detail::SlotState::Ready;
            }
            if (core_->inflight_ops > 0) --core_->inflight_ops;
            core_->state_cv.notify_all();
            return VisionStreamStatus::BcsCopyFenceFailed;
        }

        // Zero-allocation noexcept lease publication under core_->mu.
        {
            std::lock_guard<std::mutex> lk(core_->mu);
            ++core_->metrics.bcs_fences_waited;
            if (core_->closing || !core_->enabled || core_->epoch != captured_epoch) {
                if (core_->epoch == captured_epoch && chosen_slot < core_->slots.size()) {
                    auto& s = core_->slots[chosen_slot];
                    s.state = vision_stream_detail::SlotState::Free;
                    s.layer_id = 0;
                    s.valid_bytes = 0;
                    s.bcs_fence_id = 0;
                }
                if (core_->inflight_ops > 0) --core_->inflight_ops;
                core_->state_cv.notify_all();
                return VisionStreamStatus::ShuttingDown;
            }
            auto& s = core_->slots[chosen_slot];
            s.state = vision_stream_detail::SlotState::InCompute;
            s.bcs_fence_id = 0;
            s.lease_seq = ++core_->next_lease_seq;
            ++core_->active_leases_total;
            ++core_->metrics.acquires_succeeded;
            core_->metrics.active_leases = core_->active_leases_total;
            if (core_->inflight_ops > 0) --core_->inflight_ops;

            out_lease = ScratchSlotLease(
                core_, core_->instance_id, core_->epoch, chosen_slot, gpu_handle, layer_id, bytes, s.lease_seq);
            core_->state_cv.notify_all();
        }
        return VisionStreamStatus::Ok;
    }

    // Validate an active ScratchSlotLease against this ring instance and active epoch.
    // Rejects foreign-ring or stale-epoch leases fail-closed with zero state mutations.
    VisionStreamStatus validate_lease(const ScratchSlotLease& lease) const noexcept {
        if (!lease.valid()) return VisionStreamStatus::InvalidHandle;
        std::lock_guard<std::mutex> lk(core_->mu);
        if (lease.ring_instance_id() != core_->instance_id) {
            ++core_->metrics.foreign_handle_rejections;
            return VisionStreamStatus::ForeignRingHandle;
        }
        if (lease.ring_epoch() != core_->epoch) {
            ++core_->metrics.stale_epoch_rejections;
            return VisionStreamStatus::StaleEpoch;
        }
        if (lease.slot_index() >= core_->slots.size()) return VisionStreamStatus::InvalidHandle;
        const auto& s = core_->slots[lease.slot_index()];
        if (s.state != vision_stream_detail::SlotState::InCompute ||
            s.gpu_handle != lease.gpu_handle() ||
            s.lease_seq != lease.lease_seq_) {
            return VisionStreamStatus::InvalidHandle;
        }
        return VisionStreamStatus::Ok;
    }

    // Validate a copyable ScratchSlotToken against this ring instance, active epoch,
    // and monotonic lease_seq (ABA guard against same-epoch slot+layer+handle reuse).
    VisionStreamStatus validate_token(const ScratchSlotToken& tok) const noexcept {
        if (!tok.valid()) return VisionStreamStatus::InvalidHandle;
        std::lock_guard<std::mutex> lk(core_->mu);
        if (tok.ring_instance_id != core_->instance_id) {
            ++core_->metrics.foreign_handle_rejections;
            return VisionStreamStatus::ForeignRingHandle;
        }
        if (tok.ring_epoch != core_->epoch) {
            ++core_->metrics.stale_epoch_rejections;
            return VisionStreamStatus::StaleEpoch;
        }
        if (tok.slot_index >= core_->slots.size()) return VisionStreamStatus::InvalidHandle;
        const auto& s = core_->slots[tok.slot_index];
        if (s.state != vision_stream_detail::SlotState::InCompute ||
            s.gpu_handle != tok.gpu_handle ||
            s.layer_id != tok.layer_id ||
            s.lease_seq != tok.lease_seq) {
            return VisionStreamStatus::InvalidHandle;
        }
        return VisionStreamStatus::Ok;
    }

    // Release a ScratchSlotLease with a mandatory non-zero `compute_fence_id` so the next
    // producer MUST wait on WaitComputeDoneFn(compute_fence_id) before overwriting the slot.
    // Foreign-ring and stale-epoch leases are rejected untouched!
    VisionStreamStatus release_lease_with_compute_fence(ScratchSlotLease& lease,
                                                        uint64_t compute_fence_id) noexcept {
        if (!lease.valid()) return VisionStreamStatus::InvalidHandle;
        {
            std::lock_guard<std::mutex> lk(core_->mu);
            if (lease.ring_instance_id() != core_->instance_id) {
                ++core_->metrics.foreign_handle_rejections;
                return VisionStreamStatus::ForeignRingHandle;
            }
            if (lease.ring_epoch() != core_->epoch) {
                ++core_->metrics.stale_epoch_rejections;
                return VisionStreamStatus::StaleEpoch;
            }
        }
        if (compute_fence_id == 0u) return VisionStreamStatus::InvalidFence;
        lease.release_with_fence_noexcept(compute_fence_id);
        return VisionStreamStatus::Ok;
    }

private:
    VisionStreamStatus retry_pending_frees_under_lifecycle_locked() {
        std::vector<std::pair<uint32_t, uint64_t>> gpu_to_try;
        std::vector<std::pair<uint64_t, uint64_t>> host_to_try;
        VisionStreamBackend backend_copy;

        {
            std::lock_guard<std::mutex> lk(core_->mu);
            if (core_->pending_gpu_frees.empty() && core_->pending_host_frees.empty()) {
                return VisionStreamStatus::Ok;
            }
            try {
                backend_copy = core_->backend;
                gpu_to_try.reserve(core_->pending_gpu_frees.size());
                for (const auto& r : core_->pending_gpu_frees) gpu_to_try.emplace_back(r.slot_index, r.gpu_handle);
                host_to_try.reserve(core_->pending_host_frees.size());
                for (const auto& r : core_->pending_host_frees) host_to_try.emplace_back(r.layer_id, r.host_handle);
            } catch (...) {
                ++core_->metrics.alloc_failures;
                return VisionStreamStatus::AllocFailed;
            }
        }

        bool any_failed = false;
        for (const auto& [slot_idx, h] : gpu_to_try) {
            bool ok = false;
            bool threw = false;
            try {
                ok = backend_copy.free_gpu_slot && backend_copy.free_gpu_slot(slot_idx, h);
            } catch (...) {
                ok = false;
                threw = true;
            }
            std::lock_guard<std::mutex> lk(core_->mu);
            auto it = std::find_if(core_->pending_gpu_frees.begin(), core_->pending_gpu_frees.end(),
                                   [h](const auto& r) { return r.gpu_handle == h; });
            if (it != core_->pending_gpu_frees.end()) {
                if (ok) {
                    core_->pending_gpu_frees.erase(it);
                } else {
                    any_failed = true;
                    ++it->failed_attempts;
                    ++core_->metrics.free_failures;
                    if (threw) ++core_->metrics.free_exceptions;
                }
            }
        }

        for (const auto& [layer_id, h] : host_to_try) {
            bool ok = false;
            bool threw = false;
            try {
                ok = backend_copy.free_pinned_host && backend_copy.free_pinned_host(layer_id, h);
            } catch (...) {
                ok = false;
                threw = true;
            }
            std::lock_guard<std::mutex> lk(core_->mu);
            auto it = std::find_if(core_->pending_host_frees.begin(), core_->pending_host_frees.end(),
                                   [h](const auto& r) { return r.host_handle == h; });
            if (it != core_->pending_host_frees.end()) {
                if (ok) {
                    const uint64_t freed_bytes = it->bytes;
                    if (core_->pending_host_free_bytes >= freed_bytes) {
                        core_->pending_host_free_bytes -= freed_bytes;
                    }
                    if (core_->pinned_host_bytes >= freed_bytes) {
                        core_->pinned_host_bytes -= freed_bytes;
                    }
                    core_->pending_host_frees.erase(it);
                } else {
                    any_failed = true;
                    ++it->failed_attempts;
                    ++core_->metrics.free_failures;
                    if (threw) ++core_->metrics.free_exceptions;
                }
            }
        }

        return any_failed ? VisionStreamStatus::FreeFailedRetained : VisionStreamStatus::Ok;
    }

    VisionStreamStatus drain_and_teardown_under_lifecycle_locked(VisionStreamDrainMode drain_mode,
                                                                 bool mark_disabled) {
        std::vector<uint64_t> compute_fences;
        std::vector<uint64_t> bcs_fences;
        std::vector<std::pair<uint32_t, uint64_t>> gpu_slots_to_free;
        struct HostSlabFreeItem {
            uint64_t layer_id = 0;
            uint64_t host_handle = 0;
            uint64_t bytes = 0;
        };
        std::vector<HostSlabFreeItem> host_slabs_to_free;
        std::list<vision_stream_detail::PendingGpuFree> spare_gpu_nodes;
        std::list<vision_stream_detail::PendingHostFree> spare_host_nodes;
        VisionStreamBackend backend_copy;

        {
            std::unique_lock<std::mutex> lk(core_->mu);
            if (drain_mode == VisionStreamDrainMode::FailIfPinned) {
                if (core_->active_leases_total > 0) {
                    return VisionStreamStatus::BusyActiveLeases;
                }
                core_->closing = true;
                core_->state_cv.notify_all();
                core_->state_cv.wait(lk, [&] { return core_->inflight_ops == 0; });
                if (core_->active_leases_total > 0) {
                    core_->closing = false;
                    core_->state_cv.notify_all();
                    return VisionStreamStatus::BusyActiveLeases;
                }
            } else {
                core_->closing = true;
                core_->state_cv.notify_all();
                core_->state_cv.wait(lk, [&] {
                    return core_->active_leases_total == 0 && core_->inflight_ops == 0;
                });
            }

            try {
                backend_copy = core_->backend;
                for (const auto& s : core_->slots) {
                    if (s.state == vision_stream_detail::SlotState::ComputePending && s.compute_fence_id != 0u) {
                        compute_fences.push_back(s.compute_fence_id);
                    }
                    if ((s.state == vision_stream_detail::SlotState::Ready ||
                         s.state == vision_stream_detail::SlotState::PendingBcsDrain) &&
                        s.bcs_fence_id != 0u) {
                        bcs_fences.push_back(s.bcs_fence_id);
                    }
                    if (s.gpu_handle != 0u) {
                        gpu_slots_to_free.emplace_back(s.slot_index, s.gpu_handle);
                        spare_gpu_nodes.emplace_back();
                    }
                }
                for (const auto& kv : core_->slabs) {
                    if (kv.second.host_handle != 0u) {
                        host_slabs_to_free.push_back(HostSlabFreeItem{
                            kv.second.layer_id, kv.second.host_handle, kv.second.bytes});
                        spare_host_nodes.emplace_back();
                    }
                }
            } catch (...) {
                core_->closing = false;
                ++core_->metrics.alloc_failures;
                core_->state_cv.notify_all();
                return VisionStreamStatus::AllocFailed;
            }
        }

        // 1. Drain all outstanding compute and BCS fences (including quarantined PendingBcsDrain!)
        //    BEFORE freeing ANY GPU slot or pinned host slab!
        for (uint64_t f : compute_fences) {
            bool ok = false;
            bool threw = false;
            try {
                ok = backend_copy.wait_compute_done && backend_copy.wait_compute_done(f);
            } catch (...) {
                ok = false;
                threw = true;
            }
            std::lock_guard<std::mutex> lk(core_->mu);
            if (!ok) {
                ++core_->metrics.compute_fence_failures;
                if (threw) ++core_->metrics.compute_fence_exceptions;
                core_->closing = false;
                core_->state_cv.notify_all();
                return VisionStreamStatus::ComputeFenceFailed;
            }
            ++core_->metrics.compute_fences_waited;
        }

        for (uint64_t f : bcs_fences) {
            bool ok = false;
            bool threw = false;
            try {
                ok = backend_copy.wait_bcs_copy_done && backend_copy.wait_bcs_copy_done(f);
            } catch (...) {
                ok = false;
                threw = true;
            }
            std::lock_guard<std::mutex> lk(core_->mu);
            if (!ok) {
                ++core_->metrics.bcs_fence_failures;
                if (threw) ++core_->metrics.bcs_fence_exceptions;
                core_->closing = false;
                core_->state_cv.notify_all();
                return VisionStreamStatus::BcsCopyFenceFailed;
            }
            ++core_->metrics.bcs_fences_waited;
        }

        // 2. Clear live tables under core_->mu (noexcept) BEFORE freeing handles outside core_->mu.
        //    Preserve pending_host_free_bytes in pinned_host_bytes until those handles actually free!
        {
            std::lock_guard<std::mutex> lk(core_->mu);
            core_->slots.clear();
            core_->slabs.clear();
            core_->pinned_host_bytes = core_->pending_host_free_bytes;
            core_->slot_count = 0;
            core_->slot_bytes = 0;
            core_->next_slot_cursor = 0;
        }

        // 3. Free all GPU scratch slots & pinned host slabs OUTSIDE core_->mu; retain any failed free!
        bool any_free_failed = false;
        for (const auto& [slot_idx, h] : gpu_slots_to_free) {
            bool freed = false;
            bool threw = false;
            try {
                freed = backend_copy.free_gpu_slot && backend_copy.free_gpu_slot(slot_idx, h);
            } catch (...) {
                freed = false;
                threw = true;
            }
            if (!freed) {
                any_free_failed = true;
                std::lock_guard<std::mutex> lk(core_->mu);
                ++core_->metrics.free_failures;
                if (threw) ++core_->metrics.free_exceptions;
                auto node_it = spare_gpu_nodes.begin();
                node_it->slot_index = slot_idx;
                node_it->gpu_handle = h;
                node_it->failed_attempts = 1;
                core_->pending_gpu_frees.splice(core_->pending_gpu_frees.end(), spare_gpu_nodes, node_it);
            }
        }

        for (const auto& item : host_slabs_to_free) {
            bool freed = false;
            bool threw = false;
            try {
                freed = backend_copy.free_pinned_host &&
                        backend_copy.free_pinned_host(item.layer_id, item.host_handle);
            } catch (...) {
                freed = false;
                threw = true;
            }
            if (!freed) {
                any_free_failed = true;
                std::lock_guard<std::mutex> lk(core_->mu);
                ++core_->metrics.free_failures;
                if (threw) ++core_->metrics.free_exceptions;
                auto node_it = spare_host_nodes.begin();
                node_it->layer_id = item.layer_id;
                node_it->host_handle = item.host_handle;
                node_it->bytes = item.bytes;
                node_it->failed_attempts = 1;
                core_->pending_host_frees.splice(core_->pending_host_frees.end(), spare_host_nodes, node_it);
                core_->pending_host_free_bytes += item.bytes;
                core_->pinned_host_bytes += item.bytes;
            }
        }

        VisionStreamStatus retry_st = retry_pending_frees_under_lifecycle_locked();

        {
            std::lock_guard<std::mutex> lk(core_->mu);
            if (mark_disabled) {
                core_->enabled = false;
                core_->closing = false;
                ++core_->epoch;
                core_->metrics.epoch = core_->epoch;
                core_->metrics.enabled = false;
            } else {
                core_->closing = false;
            }
            core_->state_cv.notify_all();
        }

        if (any_free_failed) return VisionStreamStatus::FreeFailedRetained;
        return retry_st;
    }

    mutable std::mutex lifecycle_mu_;
    std::shared_ptr<vision_stream_detail::RingCore> core_;
};

} // namespace b70
