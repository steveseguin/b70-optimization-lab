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
//   2. Allocator-issued immutable physical backing identity `(allocation_id, rank_id, context_id)`
//      (non-zero `allocation_id`) alongside `device_handle` and `[offset_bytes, offset_bytes + size_bytes)`
//      with global active read/write interval ownership across ALL live published donors, ALL
//      in-flight D2D clones, ALL external `TargetMutationLease`s (published OR unpublished slots!),
//      and ALL quarantined intervals (catching logical handle aliases pointing to the same physical
//      allocation and preventing cross-slot overlapping target writes or destination-over-donor writes).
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
//          pinning BOTH donor AND target slots & physical/logical intervals until `drain_quarantine()`
//          confirms either the specific BCS fence (`bcs_fence_id != 0`) or an explicit full GPU
//          context drain (`bcs_fence_id == 0`). Quarantine records remain visible, charged, pinned,
//          and epoch-bound inside core state throughout blocking drain callbacks (never detached
//          into an invisible local batch), refusing mutation/republish/evict/configure/shutdown/
//          alternate-slot handle or physical-backing reuse/host-fallback until confirmed drain completes!
//   5. Foreign-handle & stale-epoch rejection on DonorPinLease / DonorPinToken / TargetMutationLease
//      with zero state mutations, dedicated lifecycle_mu_ serializing configure()/shutdown().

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

// Allocator-issued immutable physical backing identity + byte interval.
// `allocation_id == 0` is ALWAYS rejected fail-closed for any active buffer range.
struct WideD2DBufferRange {
    uint64_t allocation_id = 0; // allocator-issued immutable physical allocation ID (MUST be != 0)
    uint32_t rank_id = 0;       // physical GPU rank ID
    uint64_t context_id = 0;    // GPU context / address-space ID
    uint64_t device_handle = 0; // logical device handle / base pointer (MUST be != 0)
    uint64_t offset_bytes = 0;  // byte offset within allocation
    uint64_t size_bytes = 0;    // byte length of interval

    bool empty() const noexcept {
        return allocation_id == 0u && device_handle == 0u &&
               offset_bytes == 0u && size_bytes == 0u;
    }

    bool valid(uint64_t required_min_bytes = 1u) const noexcept {
        if (allocation_id == 0u || device_handle == 0u) return false;
        if (size_bytes == 0u || size_bytes < required_min_bytes) return false;
        uint64_t end_off = 0u, va_base = 0u, va_end = 0u;
        if (!wide_d2d_detail::checked_add_u64(offset_bytes, size_bytes, end_off)) return false;
        if (!wide_d2d_detail::checked_add_u64(device_handle, offset_bytes, va_base)) return false;
        if (!wide_d2d_detail::checked_add_u64(va_base, size_bytes, va_end)) return false;
        return true;
    }
};

namespace wide_d2d_detail {

// Two non-empty buffer intervals alias/overlap whenever:
//   1. They share the same physical backing `(allocation_id, rank_id, context_id)` AND their
//      `[offset_bytes, offset_bytes + size_bytes)` intervals overlap (even under distinct logical
//      `device_handle` aliases!), OR
//   2. They share the same `device_handle` AND their `[offset_bytes, offset_bytes + size_bytes)`
//      intervals overlap, OR
//   3. Within the same `(rank_id, context_id)`, their virtual intervals
//      `[device_handle + offset_bytes, device_handle + offset_bytes + size_bytes)` overlap, OR
//   4. Either range is malformed (missing `allocation_id`, `device_handle`, or zero `size_bytes`)
//      or overflows uint64_t (strict fail-closed, no 1-byte fallback!).
inline bool buffer_ranges_alias_or_overflow(const WideD2DBufferRange& a,
                                            const WideD2DBufferRange& b) noexcept {
    if (a.empty() || b.empty()) return false;
    if (a.allocation_id == 0u || b.allocation_id == 0u ||
        a.device_handle == 0u || b.device_handle == 0u ||
        a.size_bytes == 0u || b.size_bytes == 0u) {
        return true;
    }
    uint64_t end_off_a = 0u, end_off_b = 0u;
    if (!checked_add_u64(a.offset_bytes, a.size_bytes, end_off_a) ||
        !checked_add_u64(b.offset_bytes, b.size_bytes, end_off_b)) {
        return true;
    }
    const bool offsets_overlap = (a.offset_bytes < end_off_b) && (b.offset_bytes < end_off_a);

    if (a.allocation_id == b.allocation_id &&
        a.rank_id == b.rank_id &&
        a.context_id == b.context_id) {
        if (offsets_overlap) return true;
    }

    if (a.device_handle == b.device_handle && offsets_overlap) {
        return true;
    }

    uint64_t va_a = 0u, va_end_a = 0u, va_b = 0u, va_end_b = 0u;
    if (!checked_add_u64(a.device_handle, a.offset_bytes, va_a) ||
        !checked_add_u64(va_a, a.size_bytes, va_end_a) ||
        !checked_add_u64(b.device_handle, b.offset_bytes, va_b) ||
        !checked_add_u64(va_b, b.size_bytes, va_end_b)) {
        return true;
    }
    if (a.rank_id == b.rank_id && a.context_id == b.context_id) {
        if (va_a < va_end_b && va_b < va_end_a) return true;
    }
    return false;
}

// Strict fail-closed containment check: `inner` must be valid, `outer` must be valid, they must
// share the exact immutable physical backing `(allocation_id, rank_id, context_id)`, and `inner`'s
// byte interval `[offset_bytes, offset_bytes + size_bytes)` (and virtual interval) must lie
// completely within `outer`'s interval without overflow.
inline bool buffer_range_contained_in(const WideD2DBufferRange& inner,
                                      const WideD2DBufferRange& outer) noexcept {
    if (!inner.valid(1u) || !outer.valid(1u)) return false;
    if (inner.allocation_id != outer.allocation_id ||
        inner.rank_id != outer.rank_id ||
        inner.context_id != outer.context_id) {
        return false;
    }
    uint64_t inner_end = 0u, outer_end = 0u;
    if (!checked_add_u64(inner.offset_bytes, inner.size_bytes, inner_end) ||
        !checked_add_u64(outer.offset_bytes, outer.size_bytes, outer_end)) {
        return false;
    }
    if (inner.offset_bytes < outer.offset_bytes || inner_end > outer_end) {
        return false;
    }
    uint64_t inner_va = 0u, inner_va_end = 0u, outer_va = 0u, outer_va_end = 0u;
    if (!checked_add_u64(inner.device_handle, inner.offset_bytes, inner_va) ||
        !checked_add_u64(inner_va, inner.size_bytes, inner_va_end) ||
        !checked_add_u64(outer.device_handle, outer.offset_bytes, outer_va) ||
        !checked_add_u64(outer_va, outer.size_bytes, outer_va_end)) {
        return false;
    }
    if (inner.device_handle != outer.device_handle &&
        (inner_va < outer_va || inner_va_end > outer_va_end)) {
        return false;
    }
    return true;
}

inline bool resolve_buffer_range(const WideD2DBufferRange& raw,
                                 uint64_t legacy_handle,
                                 uint64_t legacy_capacity,
                                 uint64_t min_bytes,
                                 WideD2DBufferRange& out) noexcept {
    out = {};
    if (raw.allocation_id == 0u) return false;
    const uint64_t h = (raw.device_handle != 0u) ? raw.device_handle : legacy_handle;
    if (h == 0u) return false;
    if (raw.device_handle != 0u && legacy_handle != 0u && raw.device_handle != legacy_handle) {
        return false;
    }
    if (raw.size_bytes != 0u && legacy_capacity != 0u && raw.size_bytes != legacy_capacity) {
        return false;
    }
    const uint64_t resolved_size = (raw.size_bytes != 0u)
        ? raw.size_bytes
        : ((legacy_capacity != 0u) ? legacy_capacity : min_bytes);
    if (resolved_size < min_bytes || resolved_size == 0u) return false;

    out = WideD2DBufferRange{
        raw.allocation_id,
        raw.rank_id,
        raw.context_id,
        h,
        raw.offset_bytes,
        resolved_size
    };
    return out.valid(min_bytes);
}

} // namespace wide_d2d_detail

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
    // Required allocator-issued immutable physical backing + byte intervals (`allocation_id != 0`).
    WideD2DBufferRange kv_range{};
    WideD2DBufferRange recurrent_range{};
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
    // Required allocator-issued immutable physical backing + byte intervals (`allocation_id != 0`).
    WideD2DBufferRange target_kv_range{};
    WideD2DBufferRange target_rec_range{};

    bool valid() const noexcept {
        if (donor_slot_id == target_slot_id ||
            expected_mode_epoch < 1u ||
            expected_kv_epoch < 1u ||
            prefix_len < 1u ||
            prefix_hash == 0u) {
            return false;
        }
        WideD2DBufferRange resolved_kv{};
        if (!wide_d2d_detail::resolve_buffer_range(
                target_kv_range, target_kv_gpu_handle, target_kv_capacity_bytes, 1u, resolved_kv)) {
            return false;
        }
        if (recurrent_mode == RecurrentRestoreMode::GpuD2DRecurrentCopy) {
            WideD2DBufferRange resolved_rec{};
            if (!wide_d2d_detail::resolve_buffer_range(
                    target_rec_range, target_rec_gpu_handle, target_rec_capacity_bytes, 1u, resolved_rec)) {
                return false;
            }
        } else if (!target_rec_range.empty() || target_rec_gpu_handle != 0u) {
            WideD2DBufferRange resolved_rec{};
            if (!wide_d2d_detail::resolve_buffer_range(
                    target_rec_range, target_rec_gpu_handle, target_rec_capacity_bytes, 1u, resolved_rec)) {
                return false;
            }
        }
        return true;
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
    uint64_t active_mutation_leases = 0;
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
class TargetMutationLease;

namespace wide_d2d_detail {

struct DonorRecord {
    DonorSlotDescriptor desc{};
    WideD2DBufferRange kv_range{};
    WideD2DBufferRange rec_range{};
    uint64_t donor_incarnation = 0;
    uint64_t pin_generation = 0;
    bool alive = false;
    bool mutating = false;
    bool canceled_or_evicted = false;
    uint64_t active_pins = 0;
};

struct QuarantineRecord {
    WideD2DQuarantineEntry entry{};
    WideD2DBufferRange donor_kv_range{};
    WideD2DBufferRange donor_rec_range{};
    WideD2DBufferRange target_kv_range{};
    WideD2DBufferRange target_rec_range{};
    uint64_t quarantine_id = 0;
    uint64_t copier_epoch = 0;
    uint64_t donor_incarnation = 0;
    uint64_t claim_ticket = 0; // non-zero while an active drain_quarantine() call owns this record
    bool draining = false;
    bool has_donor_slot = true; // false for quarantined external TargetMutationLease (target-only)
};

struct ActiveWriteReservation {
    uint64_t reservation_id = 0;
    uint64_t copier_epoch = 0;
    uint32_t target_slot_id = 0;
    WideD2DBufferRange kv_range{};
    WideD2DBufferRange rec_range{};
    bool is_external_mutation = false; // true = TargetMutationLease, false = clone_prefix_d2d
    std::list<QuarantineRecord> prealloc_qnode; // pre-allocated 0-alloc noexcept quarantine node for uncertain failure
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
    uint64_t next_write_reservation_id = 0;
    uint64_t next_quarantine_id = 0;
    uint64_t next_drain_ticket = 0;
    uint64_t active_pins_total = 0;
    uint64_t inflight_copies = 0;
    uint64_t active_mutation_leases_total = 0;
    uint64_t active_quarantine_drains = 0;

    WideD2DBackend backend{};
    std::vector<std::shared_ptr<DonorRecord>> donors;          // pre-sized to max_slots (0-alloc hot path)
    std::vector<uint32_t> active_target_writes_by_slot;        // pre-sized to max_slots (clone + TargetMutationLease)
    std::vector<uint32_t> quarantined_pins_by_slot;            // BOTH donor & target slot quarantine pins
    std::list<ActiveWriteReservation> active_write_leases;     // unified active write intervals (clone + TargetMutationLease)
    std::list<QuarantineRecord> quarantined_dmas;              // pre-allocated per-tx nodes spliced noexcept; never detached during drain!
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

    bool range_is_quarantined_locked(const WideD2DBufferRange& r) const noexcept {
        if (r.empty()) return false;
        for (const auto& rec : quarantined_dmas) {
            if (buffer_ranges_alias_or_overflow(r, rec.donor_kv_range) ||
                buffer_ranges_alias_or_overflow(r, rec.donor_rec_range) ||
                buffer_ranges_alias_or_overflow(r, rec.target_kv_range) ||
                buffer_ranges_alias_or_overflow(r, rec.target_rec_range)) {
                return true;
            }
        }
        return false;
    }

    bool range_has_other_active_write_locked(uint64_t exempt_reservation_id,
                                             const WideD2DBufferRange& r) const noexcept {
        if (r.empty()) return false;
        for (const auto& w : active_write_leases) {
            if (w.reservation_id == exempt_reservation_id) continue;
            if (buffer_ranges_alias_or_overflow(r, w.kv_range) ||
                buffer_ranges_alias_or_overflow(r, w.rec_range)) {
                return true;
            }
        }
        return false;
    }

    bool range_has_active_write_locked(const WideD2DBufferRange& r) const noexcept {
        return range_has_other_active_write_locked(0u, r);
    }

    bool range_aliases_other_donor_locked(uint32_t exempt_slot_id,
                                          const WideD2DBufferRange& kv_r,
                                          const WideD2DBufferRange& rec_r) const noexcept {
        for (uint32_t s = 0u; s < donors.size(); ++s) {
            if (s == exempt_slot_id) continue;
            const auto& other = donors[s];
            if (!other) continue;
            if (!other->alive && other->active_pins == 0u) continue;
            if (buffer_ranges_alias_or_overflow(kv_r, other->kv_range) ||
                buffer_ranges_alias_or_overflow(kv_r, other->rec_range) ||
                buffer_ranges_alias_or_overflow(rec_r, other->kv_range) ||
                buffer_ranges_alias_or_overflow(rec_r, other->rec_range)) {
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

    void release_write_reservation_noexcept(uint64_t reservation_id,
                                            uint32_t target_slot_id,
                                            bool is_external_mutation) noexcept {
        std::lock_guard<std::mutex> lk(mu);
        bool erased = false;
        for (auto it = active_write_leases.begin(); it != active_write_leases.end(); ++it) {
            if (it->reservation_id == reservation_id) {
                active_write_leases.erase(it);
                erased = true;
                break;
            }
        }
        if (erased) {
            if (target_slot_id < active_target_writes_by_slot.size() &&
                active_target_writes_by_slot[target_slot_id] > 0u) {
                --active_target_writes_by_slot[target_slot_id];
            }
            if (is_external_mutation && active_mutation_leases_total > 0u) {
                --active_mutation_leases_total;
            }
            state_cv.notify_all();
        }
    }

    // Atomically (0-alloc noexcept) transition an active external target mutation reservation
    // into quarantine on uncertain/failed/uncompleted exit so the slot and its physical/logical
    // intervals remain blocked until drain_quarantine() proves GPU quiescence!
    bool quarantine_write_reservation_noexcept(uint64_t reservation_id,
                                               uint32_t target_slot_id,
                                               uint64_t fence_id,
                                               bool completion_unknown) noexcept {
        std::lock_guard<std::mutex> lk(mu);
        for (auto it = active_write_leases.begin(); it != active_write_leases.end(); ++it) {
            if (it->reservation_id == reservation_id && it->is_external_mutation) {
                if (!it->prealloc_qnode.empty()) {
                    auto qit = it->prealloc_qnode.begin();
                    qit->entry = WideD2DQuarantineEntry{
                        target_slot_id,
                        target_slot_id,
                        0u,
                        0u,
                        it->kv_range.device_handle,
                        it->rec_range.empty() ? 0u : it->rec_range.device_handle,
                        fence_id,
                        completion_unknown || (fence_id == 0u),
                    };
                    qit->donor_kv_range = {};
                    qit->donor_rec_range = {};
                    qit->target_kv_range = it->kv_range;
                    qit->target_rec_range = it->rec_range;
                    qit->quarantine_id = ++next_quarantine_id;
                    qit->copier_epoch = it->copier_epoch;
                    qit->donor_incarnation = 0u;
                    qit->claim_ticket = 0u;
                    qit->draining = false;
                    qit->has_donor_slot = false;
                    quarantined_dmas.splice(quarantined_dmas.end(), it->prealloc_qnode, qit);
                    if (target_slot_id < quarantined_pins_by_slot.size()) {
                        ++quarantined_pins_by_slot[target_slot_id];
                    }
                }
                active_write_leases.erase(it);
                if (target_slot_id < active_target_writes_by_slot.size() &&
                    active_target_writes_by_slot[target_slot_id] > 0u) {
                    --active_target_writes_by_slot[target_slot_id];
                }
                if (active_mutation_leases_total > 0u) {
                    --active_mutation_leases_total;
                }
                state_cv.notify_all();
                return true;
            }
        }
        return false;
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

// Move-only RAII exclusive write-interval + slot ownership lease for ANY target slot
// (whether currently published as a donor OR unpublished!). Shares the exact same unified
// slot + interval write-ownership table as `clone_prefix_d2d`, so external target mutations,
// `clone_prefix_d2d`, `publish_donor_slot`, and `pin_donor_prefix` mutually exclude cleanly.
//
// Fail-closed destruction invariant:
//   If a TargetMutationLease is destroyed (e.g. exception unwind or uncompleted scope exit)
//   without explicit completion via `complete_target_mutation_with_fence`,
//   `publish_donor_slot_with_lease`, or `release_target_mutation_lease` (guaranteed no-submit),
//   the destructor NEVER silently clears the reservation — it atomically quarantines the slot
//   and its physical/logical intervals (`completion_unknown = true`, 0-alloc noexcept) until
//   `drain_quarantine()` confirms full GPU quiescence!
class TargetMutationLease {
public:
    TargetMutationLease() noexcept = default;
    TargetMutationLease(const TargetMutationLease&) = delete;
    TargetMutationLease& operator=(const TargetMutationLease&) = delete;

    TargetMutationLease(TargetMutationLease&& other) noexcept
        : core_(std::move(other.core_)),
          copier_instance_id_(other.copier_instance_id_),
          copier_epoch_(other.copier_epoch_),
          reservation_id_(other.reservation_id_),
          target_slot_id_(other.target_slot_id_),
          kv_range_(other.kv_range_),
          rec_range_(other.rec_range_) {
        other.clear_fields_noexcept();
    }

    TargetMutationLease& operator=(TargetMutationLease&& other) noexcept {
        if (this != &other) {
            quarantine_uncertain_noexcept(0u, /*completion_unknown=*/true);
            core_ = std::move(other.core_);
            copier_instance_id_ = other.copier_instance_id_;
            copier_epoch_ = other.copier_epoch_;
            reservation_id_ = other.reservation_id_;
            target_slot_id_ = other.target_slot_id_;
            kv_range_ = other.kv_range_;
            rec_range_ = other.rec_range_;
            other.clear_fields_noexcept();
        }
        return *this;
    }

    ~TargetMutationLease() noexcept {
        quarantine_uncertain_noexcept(0u, /*completion_unknown=*/true);
    }

    bool valid() const noexcept {
        return core_ != nullptr && copier_instance_id_ != 0u &&
               copier_epoch_ != 0u && reservation_id_ != 0u;
    }

    explicit operator bool() const noexcept { return valid(); }

    uint64_t copier_instance_id() const noexcept { return copier_instance_id_; }
    uint64_t copier_epoch() const noexcept { return copier_epoch_; }
    uint64_t reservation_id() const noexcept { return reservation_id_; }
    uint32_t target_slot_id() const noexcept { return target_slot_id_; }
    const WideD2DBufferRange& kv_range() const noexcept { return kv_range_; }
    const WideD2DBufferRange& rec_range() const noexcept { return rec_range_; }

private:
    friend class WideD2DPrefixCopier;

    TargetMutationLease(std::shared_ptr<wide_d2d_detail::CopierCore> core,
                        uint64_t instance_id,
                        uint64_t epoch,
                        uint64_t reservation_id,
                        uint32_t target_slot_id,
                        const WideD2DBufferRange& kv_range,
                        const WideD2DBufferRange& rec_range) noexcept
        : core_(std::move(core)),
          copier_instance_id_(instance_id),
          copier_epoch_(epoch),
          reservation_id_(reservation_id),
          target_slot_id_(target_slot_id),
          kv_range_(kv_range),
          rec_range_(rec_range) {}

    void release_confirmed_noexcept() noexcept {
        if (core_ && reservation_id_ != 0u) {
            core_->release_write_reservation_noexcept(
                reservation_id_, target_slot_id_, /*is_external_mutation=*/true);
        }
        core_.reset();
        clear_fields_noexcept();
    }

    void quarantine_uncertain_noexcept(uint64_t fence_id, bool completion_unknown) noexcept {
        if (core_ && reservation_id_ != 0u) {
            (void)core_->quarantine_write_reservation_noexcept(
                reservation_id_, target_slot_id_, fence_id, completion_unknown);
        }
        core_.reset();
        clear_fields_noexcept();
    }

    void disarm_after_transfer_noexcept() noexcept {
        core_.reset();
        clear_fields_noexcept();
    }

    void clear_fields_noexcept() noexcept {
        copier_instance_id_ = 0;
        copier_epoch_ = 0;
        reservation_id_ = 0;
        target_slot_id_ = 0;
        kv_range_ = {};
        rec_range_ = {};
    }

    std::shared_ptr<wide_d2d_detail::CopierCore> core_;
    uint64_t copier_instance_id_ = 0;
    uint64_t copier_epoch_ = 0;
    uint64_t reservation_id_ = 0;
    uint32_t target_slot_id_ = 0;
    WideD2DBufferRange kv_range_{};
    WideD2DBufferRange rec_range_{};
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

    // Returns false if target_slot_id has an active D2D/mutation write lease or undrained quarantined DMA!
    // Callers MUST check this before falling back to HostPrefixCache writes into target_slot_id!
    bool is_target_safe_for_host_fallback(uint32_t target_slot_id) const noexcept {
        std::lock_guard<std::mutex> lk(core_->mu);
        if (target_slot_id >= core_->max_slots) return false;
        return !core_->slot_is_quarantined_locked(target_slot_id) &&
               !core_->target_slot_busy_locked(target_slot_id);
    }

    bool is_target_safe_for_host_fallback(uint32_t target_slot_id,
                                          const WideD2DBufferRange& kv_range,
                                          const WideD2DBufferRange& rec_range = {}) const noexcept {
        if (!kv_range.valid(1u)) return false;
        if (!rec_range.empty() && !rec_range.valid(1u)) return false;
        std::lock_guard<std::mutex> lk(core_->mu);
        if (target_slot_id >= core_->max_slots) return false;
        return !core_->slot_is_quarantined_locked(target_slot_id) &&
               !core_->target_slot_busy_locked(target_slot_id) &&
               !core_->range_is_quarantined_locked(kv_range) &&
               !core_->range_is_quarantined_locked(rec_range) &&
               !core_->range_has_active_write_locked(kv_range) &&
               !core_->range_has_active_write_locked(rec_range);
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
        m.active_mutation_leases = core_->active_mutation_leases_total;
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

    // Publish or refresh a live donor slot descriptor (refuses if slot is pinned, active target,
    // quarantined, missing allocator-issued allocation_id, or aliasing any active write or live donor!).
    WideD2DStatus publish_donor_slot(const DonorSlotDescriptor& desc) {
        if (desc.mode_epoch == 0u || desc.kv_epoch == 0u) {
            return WideD2DStatus::InvalidRequest;
        }
        WideD2DBufferRange kv_range{};
        if (!wide_d2d_detail::resolve_buffer_range(
                desc.kv_range, desc.kv_gpu_handle, desc.kv_capacity_bytes,
                desc.kv_prefix_bytes, kv_range)) {
            return WideD2DStatus::InvalidRequest;
        }
        WideD2DBufferRange rec_range{};
        const bool has_rec = desc.has_recurrent_ckpt_at_prefix ||
                             desc.recurrent_ckpt_gpu_handle != 0u ||
                             !desc.recurrent_range.empty();
        if (has_rec) {
            if (!wide_d2d_detail::resolve_buffer_range(
                    desc.recurrent_range, desc.recurrent_ckpt_gpu_handle, desc.recurrent_capacity_bytes,
                    desc.recurrent_ckpt_bytes, rec_range)) {
                return WideD2DStatus::InvalidRequest;
            }
            if (wide_d2d_detail::buffer_ranges_alias_or_overflow(kv_range, rec_range)) {
                std::lock_guard<std::mutex> lk(core_->mu);
                ++core_->metrics.alias_rejections;
                return WideD2DStatus::HandleAliased;
            }
        }

        DonorSlotDescriptor normalized_desc = desc;
        normalized_desc.kv_gpu_handle = kv_range.device_handle;
        normalized_desc.kv_range = kv_range;
        if (has_rec) {
            normalized_desc.recurrent_ckpt_gpu_handle = rec_range.device_handle;
            normalized_desc.recurrent_range = rec_range;
        } else {
            normalized_desc.recurrent_ckpt_gpu_handle = 0u;
            normalized_desc.recurrent_range = {};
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
            fresh_rec->desc = normalized_desc;
            fresh_rec->kv_range = kv_range;
            fresh_rec->rec_range = rec_range;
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
            core_->range_is_quarantined_locked(kv_range) ||
            core_->range_is_quarantined_locked(rec_range)) {
            ++core_->metrics.quarantined_rejections;
            return WideD2DStatus::SlotQuarantined;
        }
        if (core_->target_slot_busy_locked(desc.slot_id)) {
            ++core_->metrics.target_busy_rejections;
            return WideD2DStatus::TargetBusy;
        }
        // Reject publishing a third slot whose KV/recurrent interval aliases ANY active write
        // (in-flight clone target OR TargetMutationLease) OR ANY other live/pinned donor slot!
        if (core_->range_has_active_write_locked(kv_range) ||
            core_->range_has_active_write_locked(rec_range) ||
            core_->range_aliases_other_donor_locked(desc.slot_id, kv_range, rec_range)) {
            ++core_->metrics.alias_rejections;
            return WideD2DStatus::HandleAliased;
        }

        auto& slot_rec = core_->donors[desc.slot_id];
        if (slot_rec) {
            if (slot_rec->active_pins > 0) {
                ++core_->metrics.donor_busy_rejections;
                return WideD2DStatus::DonorPinnedBusy;
            }
            if (slot_rec->mutating) {
                ++core_->metrics.target_busy_rejections;
                return WideD2DStatus::TargetBusy;
            }
            slot_rec->desc = normalized_desc;
            slot_rec->kv_range = kv_range;
            slot_rec->rec_range = rec_range;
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

    // Acquire an explicit RAII TargetMutationLease holding exclusive slot + interval write
    // ownership for ANY target slot (whether currently published as a donor OR unpublished!).
    // Shares the exact same write-ownership table as clone_prefix_d2d().
    // Rejects zero/unknown size_bytes (kv_range.size_bytes == 0 or non-empty rec_range.size_bytes == 0)
    // and pre-allocates a quarantine node so uncertain failures never drop write ownership.
    WideD2DStatus acquire_target_mutation_lease(uint32_t target_slot_id,
                                                const WideD2DBufferRange& kv_range,
                                                const WideD2DBufferRange& rec_range,
                                                TargetMutationLease& out_lease) {
        if (out_lease.valid()) return WideD2DStatus::InvalidRequest;
        if (!kv_range.valid(1u)) return WideD2DStatus::InvalidRequest;
        if (!rec_range.empty()) {
            if (!rec_range.valid(1u)) return WideD2DStatus::InvalidRequest;
            if (wide_d2d_detail::buffer_ranges_alias_or_overflow(kv_range, rec_range)) {
                std::lock_guard<std::mutex> lk(core_->mu);
                ++core_->metrics.alias_rejections;
                return WideD2DStatus::HandleAliased;
            }
        }

        // Pre-allocate write reservation list node AND its private quarantine node OUTSIDE lock
        // so both normal commit AND uncertain-failure quarantine are 100% 0-alloc noexcept!
        std::list<wide_d2d_detail::ActiveWriteReservation> tx_wnode;
        try {
            tx_wnode.emplace_back();
            tx_wnode.front().prealloc_qnode.emplace_back();
        } catch (...) {
            std::lock_guard<std::mutex> lk(core_->mu);
            ++core_->metrics.alloc_failures;
            return WideD2DStatus::AllocFailed;
        }

        std::lock_guard<std::mutex> lk(core_->mu);
        if (!core_->enabled) return WideD2DStatus::Disabled;
        if (core_->closing) return WideD2DStatus::ShuttingDown;
        if (target_slot_id >= core_->max_slots || target_slot_id >= core_->donors.size()) {
            return WideD2DStatus::InvalidRequest;
        }
        if (core_->slot_is_quarantined_locked(target_slot_id) ||
            core_->range_is_quarantined_locked(kv_range) ||
            core_->range_is_quarantined_locked(rec_range)) {
            ++core_->metrics.quarantined_rejections;
            return WideD2DStatus::SlotQuarantined;
        }
        if (core_->target_slot_busy_locked(target_slot_id)) {
            ++core_->metrics.target_busy_rejections;
            return WideD2DStatus::TargetBusy;
        }
        if (core_->donors[target_slot_id]) {
            if (core_->donors[target_slot_id]->active_pins > 0u) {
                ++core_->metrics.donor_busy_rejections;
                return WideD2DStatus::DonorPinnedBusy;
            }
            if (core_->donors[target_slot_id]->mutating) {
                ++core_->metrics.target_busy_rejections;
                return WideD2DStatus::TargetBusy;
            }
        }
        if (core_->range_has_active_write_locked(kv_range) ||
            core_->range_has_active_write_locked(rec_range) ||
            core_->range_aliases_other_donor_locked(target_slot_id, kv_range, rec_range)) {
            ++core_->metrics.alias_rejections;
            return WideD2DStatus::HandleAliased;
        }

        // Invalidate/detach any existing unpinned donor descriptor on target_slot_id BEFORE write!
        if (core_->donors[target_slot_id]) {
            core_->donors[target_slot_id]->mutating = true;
            core_->donors[target_slot_id]->alive = false;
            core_->donors[target_slot_id]->canceled_or_evicted = true;
            core_->donors[target_slot_id].reset();
        }

        const uint64_t res_id = ++core_->next_write_reservation_id;
        auto it = tx_wnode.begin();
        it->reservation_id = res_id;
        it->copier_epoch = core_->epoch;
        it->target_slot_id = target_slot_id;
        it->kv_range = kv_range;
        it->rec_range = rec_range;
        it->is_external_mutation = true;
        core_->active_write_leases.splice(core_->active_write_leases.end(), tx_wnode, it);
        ++core_->active_target_writes_by_slot[target_slot_id];
        ++core_->active_mutation_leases_total;
        out_lease = TargetMutationLease(
            core_, core_->instance_id, core_->epoch, res_id,
            target_slot_id, kv_range, rec_range);
        return WideD2DStatus::Ok;
    }

    WideD2DStatus validate_target_mutation_lease(const TargetMutationLease& lease) const noexcept {
        if (!lease.valid()) return WideD2DStatus::InvalidHandle;
        std::lock_guard<std::mutex> lk(core_->mu);
        if (lease.copier_instance_id() != core_->instance_id) {
            ++core_->metrics.foreign_handle_rejections;
            return WideD2DStatus::ForeignCopierHandle;
        }
        if (lease.copier_epoch() != core_->epoch) {
            ++core_->metrics.stale_epoch_rejections;
            return WideD2DStatus::StaleEpoch;
        }
        for (const auto& w : core_->active_write_leases) {
            if (w.reservation_id == lease.reservation_id() &&
                w.target_slot_id == lease.target_slot_id() &&
                w.is_external_mutation) {
                return WideD2DStatus::Ok;
            }
        }
        return WideD2DStatus::InvalidHandle;
    }

    // Wait on the external mutation's completion fence while KEEPING the write reservation HELD!
    // Releases the reservation ONLY when `wait_fence_fn(fence_id)` returns `true`.
    // On zero fence, null callback, false return, or exception (uncertain failure!), atomically
    // transitions the reservation into quarantine (0-alloc noexcept) pinning the slot and its
    // physical/logical intervals until `drain_quarantine()` confirms quiescence!
    WideD2DStatus complete_target_mutation_with_fence(
        TargetMutationLease& lease,
        uint64_t fence_id,
        const std::function<bool(uint64_t)>& wait_fence_fn) {
        const WideD2DStatus v_st = validate_target_mutation_lease(lease);
        if (v_st != WideD2DStatus::Ok) return v_st;

        if (fence_id == 0u || !wait_fence_fn) {
            {
                std::lock_guard<std::mutex> lk(core_->mu);
                ++core_->metrics.bcs_fence_failures;
            }
            lease.quarantine_uncertain_noexcept(0u, /*completion_unknown=*/true);
            return WideD2DStatus::BcsCopyFenceFailed;
        }

        bool ok = false;
        bool threw = false;
        try {
            ok = wait_fence_fn(fence_id);
        } catch (...) {
            ok = false;
            threw = true;
        }

        if (!ok) {
            {
                std::lock_guard<std::mutex> lk(core_->mu);
                ++core_->metrics.bcs_fence_failures;
                if (threw) ++core_->metrics.bcs_fence_exceptions;
            }
            lease.quarantine_uncertain_noexcept(fence_id, /*completion_unknown=*/false);
            return WideD2DStatus::BcsCopyFenceFailed;
        }

        {
            std::lock_guard<std::mutex> lk(core_->mu);
            ++core_->metrics.bcs_fences_waited;
        }
        lease.release_confirmed_noexcept();
        return WideD2DStatus::Ok;
    }

    // Explicitly transition an active external target mutation into quarantine on uncertain failure
    // (e.g. post-submit throw or unknown status). 0-alloc noexcept; keeps slot & intervals blocked
    // until `drain_quarantine()` confirms fence (if fence_id != 0) or full context drain (fence_id == 0).
    WideD2DStatus quarantine_target_mutation(TargetMutationLease& lease,
                                             uint64_t fence_id = 0u) noexcept {
        const WideD2DStatus v_st = validate_target_mutation_lease(lease);
        if (v_st != WideD2DStatus::Ok) return v_st;
        lease.quarantine_uncertain_noexcept(fence_id, /*completion_unknown=*/(fence_id == 0u));
        return WideD2DStatus::Ok;
    }

    // Atomically complete a fenced external target mutation AND publish its resulting donor
    // descriptor under the writer's explicit completion authority (`lease` + `wait_fence_fn`).
    // Never clears the reservation early on uncertain/failed wait (quarantines instead!).
    WideD2DStatus publish_donor_slot_with_lease(
        const DonorSlotDescriptor& desc,
        TargetMutationLease& lease,
        uint64_t fence_id,
        const std::function<bool(uint64_t)>& wait_fence_fn) {
        const WideD2DStatus v_st = validate_target_mutation_lease(lease);
        if (v_st != WideD2DStatus::Ok) return v_st;
        if (desc.slot_id != lease.target_slot_id() || desc.mode_epoch == 0u || desc.kv_epoch == 0u) {
            return WideD2DStatus::InvalidRequest;
        }

        WideD2DBufferRange kv_range{};
        if (!wide_d2d_detail::resolve_buffer_range(
                desc.kv_range, desc.kv_gpu_handle, desc.kv_capacity_bytes,
                desc.kv_prefix_bytes, kv_range)) {
            return WideD2DStatus::InvalidRequest;
        }
        WideD2DBufferRange rec_range{};
        const bool has_rec = desc.has_recurrent_ckpt_at_prefix ||
                             desc.recurrent_ckpt_gpu_handle != 0u ||
                             !desc.recurrent_range.empty();
        if (has_rec) {
            if (!wide_d2d_detail::resolve_buffer_range(
                    desc.recurrent_range, desc.recurrent_ckpt_gpu_handle, desc.recurrent_capacity_bytes,
                    desc.recurrent_ckpt_bytes, rec_range)) {
                return WideD2DStatus::InvalidRequest;
            }
            if (wide_d2d_detail::buffer_ranges_alias_or_overflow(kv_range, rec_range)) {
                std::lock_guard<std::mutex> lk(core_->mu);
                ++core_->metrics.alias_rejections;
                return WideD2DStatus::HandleAliased;
            }
        }

        DonorSlotDescriptor normalized_desc = desc;
        normalized_desc.kv_gpu_handle = kv_range.device_handle;
        normalized_desc.kv_range = kv_range;
        if (has_rec) {
            normalized_desc.recurrent_ckpt_gpu_handle = rec_range.device_handle;
            normalized_desc.recurrent_range = rec_range;
        } else {
            normalized_desc.recurrent_ckpt_gpu_handle = 0u;
            normalized_desc.recurrent_range = {};
        }

        // Verify authoritative lease interval coverage (exact immutable (allocation_id, rank_id,
        // context_id) + overflow-checked [offset, offset + size) containment for KV and any
        // published recurrent plane) AND compatibility against other active writers/donors
        // FAIL-CLOSED BEFORE allocating or invoking `wait_fence_fn`, keeping `lease` VALID on failure!
        {
            std::lock_guard<std::mutex> lk(core_->mu);
            if (!core_->enabled) return WideD2DStatus::Disabled;
            if (core_->closing) return WideD2DStatus::ShuttingDown;

            const wide_d2d_detail::ActiveWriteReservation* active_res = nullptr;
            for (const auto& w : core_->active_write_leases) {
                if (w.reservation_id == lease.reservation_id() &&
                    w.target_slot_id == desc.slot_id &&
                    w.is_external_mutation) {
                    active_res = &w;
                    break;
                }
            }
            if (!active_res) return WideD2DStatus::InvalidHandle;

            if (!wide_d2d_detail::buffer_range_contained_in(kv_range, active_res->kv_range)) {
                return WideD2DStatus::InvalidRequest;
            }
            if (has_rec &&
                !wide_d2d_detail::buffer_range_contained_in(rec_range, active_res->rec_range)) {
                return WideD2DStatus::InvalidRequest;
            }

            if (core_->slot_is_quarantined_locked(desc.slot_id) ||
                core_->range_is_quarantined_locked(kv_range) ||
                core_->range_is_quarantined_locked(rec_range)) {
                ++core_->metrics.quarantined_rejections;
                return WideD2DStatus::SlotQuarantined;
            }
            if (core_->range_has_other_active_write_locked(lease.reservation_id(), kv_range) ||
                core_->range_has_other_active_write_locked(lease.reservation_id(), rec_range) ||
                core_->range_aliases_other_donor_locked(desc.slot_id, kv_range, rec_range)) {
                ++core_->metrics.alias_rejections;
                return WideD2DStatus::HandleAliased;
            }
        }

        std::shared_ptr<wide_d2d_detail::DonorRecord> fresh_rec;
        try {
            fresh_rec = std::make_shared<wide_d2d_detail::DonorRecord>();
            fresh_rec->desc = normalized_desc;
            fresh_rec->kv_range = kv_range;
            fresh_rec->rec_range = rec_range;
            fresh_rec->alive = true;
        } catch (...) {
            std::lock_guard<std::mutex> lk(core_->mu);
            ++core_->metrics.alloc_failures;
            return WideD2DStatus::AllocFailed;
        }

        // Wait on completion fence OUTSIDE core_->mu while lease reservation remains HELD!
        if (fence_id == 0u || !wait_fence_fn) {
            {
                std::lock_guard<std::mutex> lk(core_->mu);
                ++core_->metrics.bcs_fence_failures;
            }
            lease.quarantine_uncertain_noexcept(0u, /*completion_unknown=*/true);
            return WideD2DStatus::BcsCopyFenceFailed;
        }
        bool ok = false;
        bool threw = false;
        try {
            ok = wait_fence_fn(fence_id);
        } catch (...) {
            ok = false;
            threw = true;
        }
        if (!ok) {
            {
                std::lock_guard<std::mutex> lk(core_->mu);
                ++core_->metrics.bcs_fence_failures;
                if (threw) ++core_->metrics.bcs_fence_exceptions;
            }
            lease.quarantine_uncertain_noexcept(fence_id, /*completion_unknown=*/false);
            return WideD2DStatus::BcsCopyFenceFailed;
        }

        // Atomically release writer reservation AND install fresh donor record in ONE lock!
        std::lock_guard<std::mutex> lk(core_->mu);
        ++core_->metrics.bcs_fences_waited;
        bool found_lease = false;
        for (auto it = core_->active_write_leases.begin();
             it != core_->active_write_leases.end(); ++it) {
            if (it->reservation_id == lease.reservation_id() &&
                it->target_slot_id == desc.slot_id &&
                it->is_external_mutation) {
                core_->active_write_leases.erase(it);
                found_lease = true;
                break;
            }
        }
        if (!found_lease) return WideD2DStatus::InvalidHandle;

        if (desc.slot_id < core_->active_target_writes_by_slot.size() &&
            core_->active_target_writes_by_slot[desc.slot_id] > 0u) {
            --core_->active_target_writes_by_slot[desc.slot_id];
        }
        if (core_->active_mutation_leases_total > 0u) {
            --core_->active_mutation_leases_total;
        }
        lease.disarm_after_transfer_noexcept();

        if (!core_->closing && core_->enabled && desc.slot_id < core_->donors.size() &&
            !core_->slot_is_quarantined_locked(desc.slot_id) &&
            !core_->range_is_quarantined_locked(kv_range) &&
            !core_->range_is_quarantined_locked(rec_range) &&
            !core_->range_has_active_write_locked(kv_range) &&
            !core_->range_has_active_write_locked(rec_range) &&
            !core_->range_aliases_other_donor_locked(desc.slot_id, kv_range, rec_range)) {
            fresh_rec->donor_incarnation = ++core_->next_donor_incarnation;
            core_->donors[desc.slot_id] = std::move(fresh_rec);
            core_->state_cv.notify_all();
            return WideD2DStatus::Ok;
        }
        core_->state_cv.notify_all();
        return core_->closing ? WideD2DStatus::ShuttingDown : WideD2DStatus::HandleAliased;
    }

    // Explicit release ONLY for proven guaranteed no-submit external mutations.
    // For submitted GPU mutations, callers MUST use `complete_target_mutation_with_fence`,
    // `publish_donor_slot_with_lease`, or `quarantine_target_mutation`!
    WideD2DStatus release_target_mutation_lease(TargetMutationLease& lease) noexcept {
        const WideD2DStatus v_st = validate_target_mutation_lease(lease);
        if (v_st != WideD2DStatus::Ok) return v_st;
        lease.release_confirmed_noexcept();
        return WideD2DStatus::Ok;
    }

    // Legacy unleased slot mutation API — RETIRED / FAIL-CLOSED!
    // Unpublished, out-of-range, and unleased slots MUST NOT return Ok without acquiring an
    // explicit common interval write lease via `acquire_target_mutation_lease(...)`!
    WideD2DStatus begin_slot_mutation(uint32_t slot_id) noexcept {
        std::lock_guard<std::mutex> lk(core_->mu);
        if (!core_->enabled) return WideD2DStatus::Disabled;
        if (core_->closing) return WideD2DStatus::ShuttingDown;
        if (slot_id >= core_->max_slots || slot_id >= core_->donors.size()) {
            return WideD2DStatus::InvalidRequest;
        }
        if (core_->slot_is_quarantined_locked(slot_id)) {
            ++core_->metrics.quarantined_rejections;
            return WideD2DStatus::SlotQuarantined;
        }
        if (core_->target_slot_busy_locked(slot_id)) {
            ++core_->metrics.target_busy_rejections;
            return WideD2DStatus::TargetBusy;
        }
        if (core_->donors[slot_id] && core_->donors[slot_id]->active_pins > 0u) {
            ++core_->metrics.donor_busy_rejections;
            return WideD2DStatus::DonorPinnedBusy;
        }
        return WideD2DStatus::InvalidRequest;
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

        // Pre-allocate private per-transaction quarantine list node, active write reservation node,
        // AND fresh target donor record OUTSIDE lock BEFORE any mutation!
        std::list<wide_d2d_detail::QuarantineRecord> tx_qnode;
        std::list<wide_d2d_detail::ActiveWriteReservation> tx_wnode;
        std::shared_ptr<wide_d2d_detail::DonorRecord> fresh_target_rec;
        try {
            tx_qnode.emplace_back();
            tx_wnode.emplace_back();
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
        WideD2DBufferRange d_kv_range{};
        WideD2DBufferRange d_rec_range{};
        WideD2DBufferRange t_kv_range{};
        WideD2DBufferRange t_rec_range{};
        WideD2DBackend backend_copy{};
        uint64_t donor_incarnation = 0u;
        uint64_t copy_epoch = 0u;
        uint64_t write_reservation_id = 0u;
        DetachedTargetDonor detached_target{};
        {
            std::lock_guard<std::mutex> lk(core_->mu);
            WideD2DStatus pin_st = pin_donor_prefix_locked(
                req, pin, /*reserve_target=*/true, &detached_target,
                &tx_wnode, &write_reservation_id,
                &d_kv_range, &d_rec_range, &t_kv_range, &t_rec_range);
            if (pin_st != WideD2DStatus::Ok) return pin_st;

            try {
                backend_copy = core_->backend;
            } catch (...) {
                // Proven guaranteed no-submit: restore detached target donor & roll back target lease.
                restore_detached_target_locked(req.target_slot_id, detached_target);
                for (auto it = core_->active_write_leases.begin();
                     it != core_->active_write_leases.end(); ++it) {
                    if (it->reservation_id == write_reservation_id) {
                        core_->active_write_leases.erase(it);
                        break;
                    }
                }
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

        // RAII guard ensures active write reservation, target write lease & inflight_copies
        // always release on exit!
        struct InflightAndTargetGuard {
            std::shared_ptr<wide_d2d_detail::CopierCore> core;
            uint64_t write_res_id = 0u;
            uint32_t target_slot = 0u;
            ~InflightAndTargetGuard() noexcept {
                if (core) {
                    std::lock_guard<std::mutex> lk(core->mu);
                    for (auto it = core->active_write_leases.begin();
                         it != core->active_write_leases.end(); ++it) {
                        if (it->reservation_id == write_res_id) {
                            core->active_write_leases.erase(it);
                            break;
                        }
                    }
                    if (target_slot < core->active_target_writes_by_slot.size() &&
                        core->active_target_writes_by_slot[target_slot] > 0u) {
                        --core->active_target_writes_by_slot[target_slot];
                    }
                    if (core->inflight_copies > 0) --core->inflight_copies;
                    core->state_cv.notify_all();
                }
            }
        } inflight_guard{core_, write_reservation_id, req.target_slot_id};

        const bool copy_rec_on_gpu = (req.recurrent_mode == RecurrentRestoreMode::GpuD2DRecurrentCopy);
        const uint64_t kv_donor_addr = d_kv_range.device_handle + d_kv_range.offset_bytes;
        const uint64_t kv_target_addr = t_kv_range.device_handle + t_kv_range.offset_bytes;
        const uint64_t rec_donor_addr = copy_rec_on_gpu
            ? (d_rec_range.device_handle + d_rec_range.offset_bytes) : 0u;
        const uint64_t rec_target_addr = copy_rec_on_gpu
            ? (t_rec_range.device_handle + t_rec_range.offset_bytes) : 0u;
        const uint64_t rec_bytes = copy_rec_on_gpu ? d_copy.recurrent_ckpt_bytes : 0u;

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
                d_kv_range.device_handle,
                copy_rec_on_gpu ? d_rec_range.device_handle : 0u,
                t_kv_range.device_handle,
                copy_rec_on_gpu ? t_rec_range.device_handle : 0u,
                fence_id,
                completion_unknown,
            };
            it->donor_kv_range = d_kv_range;
            it->donor_rec_range = copy_rec_on_gpu ? d_rec_range : WideD2DBufferRange{};
            it->target_kv_range = t_kv_range;
            it->target_rec_range = copy_rec_on_gpu ? t_rec_range : WideD2DBufferRange{};
            it->quarantine_id = ++core_->next_quarantine_id;
            it->copier_epoch = copy_epoch;
            it->donor_incarnation = donor_incarnation;
            it->claim_ticket = 0u;
            it->draining = false;
            it->has_donor_slot = true;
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
                kv_donor_addr,
                kv_target_addr,
                d_copy.kv_prefix_bytes,
                rec_donor_addr,
                rec_target_addr,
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
                td.kv_gpu_handle = t_kv_range.device_handle;
                td.kv_tokens = req.prefix_len;
                td.prefix_len = req.prefix_len;
                td.prefix_hash = d_copy.prefix_hash;
                td.kv_prefix_bytes = d_copy.kv_prefix_bytes;
                td.has_recurrent_ckpt_at_prefix = true;
                td.recurrent_ckpt_len = req.prefix_len;
                td.recurrent_ckpt_gpu_handle = t_rec_range.device_handle;
                td.recurrent_ckpt_bytes = d_copy.recurrent_ckpt_bytes;
                td.donor_compute_fence_id = 0u; // BCS fence already waited & drained!
                td.kv_capacity_bytes = t_kv_range.size_bytes;
                td.recurrent_capacity_bytes = t_rec_range.size_bytes;
                td.kv_range = t_kv_range;
                td.recurrent_range = t_rec_range;

                fresh_target_rec->desc = td;
                fresh_target_rec->kv_range = t_kv_range;
                fresh_target_rec->rec_range = t_rec_range;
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
                        if (it->has_donor_slot &&
                            it->entry.donor_slot_id < core_->quarantined_pins_by_slot.size() &&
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

    WideD2DStatus pin_donor_prefix_locked(
        const WideD2DCloneRequest& req,
        DonorPinLease& out_pin,
        bool reserve_target,
        DetachedTargetDonor* out_detached_target,
        std::list<wide_d2d_detail::ActiveWriteReservation>* tx_wnode = nullptr,
        uint64_t* out_write_reservation_id = nullptr,
        WideD2DBufferRange* out_donor_kv_range = nullptr,
        WideD2DBufferRange* out_donor_rec_range = nullptr,
        WideD2DBufferRange* out_target_kv_range = nullptr,
        WideD2DBufferRange* out_target_rec_range = nullptr) noexcept {
        if (!core_->enabled) return WideD2DStatus::Disabled;
        if (core_->closing) return WideD2DStatus::ShuttingDown;
        if (req.donor_slot_id >= core_->max_slots || req.target_slot_id >= core_->max_slots ||
            req.donor_slot_id >= core_->donors.size() || req.target_slot_id >= core_->donors.size()) {
            return WideD2DStatus::InvalidRequest;
        }

        const bool copy_rec_on_gpu = (req.recurrent_mode == RecurrentRestoreMode::GpuD2DRecurrentCopy);
        WideD2DBufferRange probe_t_kv{};
        if (!wide_d2d_detail::resolve_buffer_range(
                req.target_kv_range, req.target_kv_gpu_handle, req.target_kv_capacity_bytes,
                1u, probe_t_kv)) {
            return WideD2DStatus::InvalidRequest;
        }
        WideD2DBufferRange probe_t_rec{};
        if (copy_rec_on_gpu) {
            if (!wide_d2d_detail::resolve_buffer_range(
                    req.target_rec_range, req.target_rec_gpu_handle, req.target_rec_capacity_bytes,
                    1u, probe_t_rec)) {
                return WideD2DStatus::InvalidRequest;
            }
        } else if (!req.target_rec_range.empty() || req.target_rec_gpu_handle != 0u) {
            if (!wide_d2d_detail::resolve_buffer_range(
                    req.target_rec_range, req.target_rec_gpu_handle, req.target_rec_capacity_bytes,
                    1u, probe_t_rec)) {
                return WideD2DStatus::InvalidRequest;
            }
        }

        // Reject quarantined target/donor slots or target ranges BEFORE touching donor!
        if (core_->slot_is_quarantined_locked(req.target_slot_id) ||
            core_->range_is_quarantined_locked(probe_t_kv) ||
            core_->range_is_quarantined_locked(probe_t_rec)) {
            ++core_->metrics.quarantined_rejections;
            return WideD2DStatus::SlotQuarantined;
        }
        if (core_->slot_is_quarantined_locked(req.donor_slot_id)) {
            ++core_->metrics.quarantined_rejections;
            return WideD2DStatus::SlotQuarantined;
        }
        // Reject concurrent writes to the same target slot, or writing to a slot currently pinned
        // or marked mutating as a donor!
        if (reserve_target) {
            if (core_->target_slot_busy_locked(req.target_slot_id)) {
                ++core_->metrics.target_busy_rejections;
                return WideD2DStatus::TargetBusy;
            }
            const auto& tgt_as_donor = core_->donors[req.target_slot_id];
            if (tgt_as_donor && (tgt_as_donor->active_pins > 0u || tgt_as_donor->mutating)) {
                ++core_->metrics.target_busy_rejections;
                return WideD2DStatus::TargetBusy;
            }
        }
        // Donor cannot be read while another clone or TargetMutationLease is writing to it!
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

        const bool rec_eligible = !copy_rec_on_gpu ||
            (d.has_recurrent_ckpt_at_prefix &&
             d.recurrent_ckpt_len == req.prefix_len &&
             !rec->rec_range.empty() &&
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

        // Resolve full target ranges with donor's required prefix/recurrent byte counts and validate capacity/overflow.
        WideD2DBufferRange t_kv_range{};
        if (!wide_d2d_detail::resolve_buffer_range(
                req.target_kv_range, req.target_kv_gpu_handle, req.target_kv_capacity_bytes,
                d.kv_prefix_bytes, t_kv_range)) {
            return WideD2DStatus::InvalidRequest;
        }
        WideD2DBufferRange t_rec_range{};
        if (copy_rec_on_gpu) {
            if (!wide_d2d_detail::resolve_buffer_range(
                    req.target_rec_range, req.target_rec_gpu_handle, req.target_rec_capacity_bytes,
                    d.recurrent_ckpt_bytes, t_rec_range)) {
                return WideD2DStatus::InvalidRequest;
            }
        }
        const WideD2DBufferRange d_kv_range = rec->kv_range;
        const WideD2DBufferRange d_rec_range = copy_rec_on_gpu ? rec->rec_range : WideD2DBufferRange{};

        // Check resolved physical/logical ranges against ALL active/draining quarantined DMAs!
        if (core_->range_is_quarantined_locked(d_kv_range) ||
            core_->range_is_quarantined_locked(d_rec_range) ||
            core_->range_is_quarantined_locked(t_kv_range) ||
            core_->range_is_quarantined_locked(t_rec_range)) {
            ++core_->metrics.quarantined_rejections;
            return WideD2DStatus::SlotQuarantined;
        }

        // Strict donor-vs-target and KV-vs-recurrent physical backing + handle/interval alias rejection!
        using wide_d2d_detail::buffer_ranges_alias_or_overflow;
        const bool self_aliased =
            buffer_ranges_alias_or_overflow(d_kv_range, t_kv_range) ||
            buffer_ranges_alias_or_overflow(d_kv_range, t_rec_range) ||
            buffer_ranges_alias_or_overflow(d_rec_range, t_kv_range) ||
            buffer_ranges_alias_or_overflow(d_rec_range, t_rec_range) ||
            buffer_ranges_alias_or_overflow(d_kv_range, d_rec_range) ||
            buffer_ranges_alias_or_overflow(t_kv_range, t_rec_range);
        if (self_aliased) {
            ++core_->metrics.alias_rejections;
            return WideD2DStatus::HandleAliased;
        }

        // Global active write-interval ownership check across ALL in-flight clones AND external
        // TargetMutationLeases (rejects distinct logical slots aliasing overlapping physical targets
        // OR reading a donor aliasing an active destination!).
        if (core_->range_has_active_write_locked(d_kv_range) ||
            core_->range_has_active_write_locked(d_rec_range) ||
            core_->range_has_active_write_locked(t_kv_range) ||
            core_->range_has_active_write_locked(t_rec_range)) {
            ++core_->metrics.alias_rejections;
            return WideD2DStatus::HandleAliased;
        }

        // Prevent a destination write from overlapping ANY live/pinned third published donor slot
        // (even under a different slot ID or distinct logical device_handle!).
        if (reserve_target &&
            core_->range_aliases_other_donor_locked(req.target_slot_id, t_kv_range, t_rec_range)) {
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
            const uint64_t res_id = ++core_->next_write_reservation_id;
            if (tx_wnode && !tx_wnode->empty()) {
                auto it = tx_wnode->begin();
                it->reservation_id = res_id;
                it->copier_epoch = core_->epoch;
                it->target_slot_id = req.target_slot_id;
                it->kv_range = t_kv_range;
                it->rec_range = t_rec_range;
                it->is_external_mutation = false;
                core_->active_write_leases.splice(core_->active_write_leases.end(), *tx_wnode, it);
            }
            if (out_write_reservation_id) *out_write_reservation_id = res_id;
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
        if (out_donor_kv_range) *out_donor_kv_range = d_kv_range;
        if (out_donor_rec_range) *out_donor_rec_range = d_rec_range;
        if (out_target_kv_range) *out_target_kv_range = t_kv_range;
        if (out_target_rec_range) *out_target_rec_range = t_rec_range;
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
            if (core_->active_pins_total > 0 || core_->active_mutation_leases_total > 0) {
                return WideD2DStatus::BusyActivePins;
            }
            core_->closing = true;
            core_->state_cv.notify_all();
            core_->state_cv.wait(lk, [&] { return core_->inflight_copies == 0; });
            if (!core_->quarantined_dmas.empty() || core_->active_quarantine_drains > 0u) {
                core_->closing = false;
                core_->state_cv.notify_all();
                ++core_->metrics.quarantined_rejections;
                return WideD2DStatus::SlotQuarantined;
            }
            if (core_->active_pins_total > 0 || core_->active_mutation_leases_total > 0) {
                core_->closing = false;
                core_->state_cv.notify_all();
                return WideD2DStatus::BusyActivePins;
            }
        } else {
            core_->closing = true;
            core_->state_cv.notify_all();
            core_->state_cv.wait(lk, [&] {
                return core_->active_pins_total == 0 &&
                       core_->inflight_copies == 0 &&
                       core_->active_mutation_leases_total == 0;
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
