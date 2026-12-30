#pragma once
// runtime/host_kv_layer_stage.hpp — Stage 1 isolated, strictly opt-in (default-OFF),
// CPU-only host-backed Muse global KV layer-once staging oracle (#670).
// Pure C++20 stdlib header: zero SYCL/Level-Zero/GPU dependencies, zero disk I/O,
// zero edits to muse_glimmer_graph.hpp.
//
// Invariants enforced by construction:
//   1. Strictly opt-in (default-OFF): B70_HOST_KV_LAYER_STAGE is disabled unless
//      explicitly enabled with a bounded max_scratch_bytes ceiling; invalid env values
//      fail closed (enabled=false, invalid_env=true).
//   2. Single reusable per-card GPU scratch buffer (<= max_scratch_bytes):
//        - Refuses oversize layers (bytes > max_scratch_bytes) fail-closed BEFORE
//          touching fences or submitting DMA.
//        - Saves 12/13 (92.3%) of Muse global KV VRAM when host-backed KV is admitted.
//   3. Strictly host-authoritative invalidation:
//        - Any notify_kv_append(layer_id, ...), notify_kv_rollback(...),
//          notify_kv_reset(), or bump_kv_epoch() IMMEDIATELY invalidates staged scratch
//          metadata so no subsequent consumer can ever read stale KV.
//        - If a LayerStageLease is active in-flight when invalidation arrives, the
//          active lease remains pinned until released with its compute fence, while
//          staged_valid is cleared so the next stage MUST wait on compute_fence AND
//          re-copy fresh authoritative host KV.
//   4. Layer-once reuse across prefill query blocks:
//        - Re-acquiring the exact same unmutated (layer_id, host_kv_handle, kv_epoch,
//          layer_version, token_count, bytes) hits directly in GPU scratch with 0 extra
//          PCIe H2D copies.
//   5. Explicit compute-done & BCS-copy-done fences:
//        - Overwriting the shared scratch with a different or invalidated layer MUST
//          wait on WaitComputeDoneFn(pending_compute_fence_id) FIRST. On failure/throw,
//          the fence is preserved and zero H2D overwrite occurs.
//        - Returning a LayerStageLease on a freshly copied layer MUST wait on
//          WaitBcsCopyDoneFn(bcs_fence_id) FIRST. On failure/throw, no lease is issued.
//   6. Move-only RAII LayerStageLease pinning, foreign-stager & stale-epoch handle/token
//      rejection (zero state mutations), lifecycle_mu_ serialized configure()/shutdown(),
//      and fail-closed GPU scratch free retention + retry_pending_frees().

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

namespace host_kv_stage_detail {

inline uint64_t next_host_kv_stager_instance_id() noexcept {
    static std::atomic<uint64_t> counter{0};
    return counter.fetch_add(1, std::memory_order_relaxed) + 1;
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

} // namespace host_kv_stage_detail

inline constexpr uint64_t kHostKvStageDefaultMaxScratchBytes = 256ull << 20; // 256 MiB (256K FP16 / ~512K Q8_0)
inline constexpr uint64_t kHostKvStageHardMaxScratchBytes = 2048ull << 20;   // 2 GiB hard ceiling

enum class HostKvStageDrainMode : uint8_t {
    FailIfPinned = 0,
    WaitForPinned = 1
};

enum class HostKvStageStatus : uint8_t {
    Ok = 0,
    StagedFresh = 1,
    ReusedStaged = 2,
    Disabled = 3,
    InvalidConfig = 4,
    InvalidRequest = 5,
    LayerOversize = 6,
    ScratchBusyPinned = 7,
    InvalidHandle = 8,
    ForeignStagerHandle = 9,
    StaleEpoch = 10,
    InvalidFence = 11,
    GpuAllocFailed = 12,
    ComputeFenceFailed = 13,
    H2DCopyFailed = 14,
    BcsCopyFenceFailed = 15,
    FreeFailedRetained = 16,
    BusyActiveLeases = 17,
    PendingFreesRemaining = 18,
    ShuttingDown = 19,
    AllocFailed = 20
};

inline constexpr const char* host_kv_stage_status_name(HostKvStageStatus s) noexcept {
    switch (s) {
        case HostKvStageStatus::Ok: return "Ok";
        case HostKvStageStatus::StagedFresh: return "StagedFresh";
        case HostKvStageStatus::ReusedStaged: return "ReusedStaged";
        case HostKvStageStatus::Disabled: return "Disabled";
        case HostKvStageStatus::InvalidConfig: return "InvalidConfig";
        case HostKvStageStatus::InvalidRequest: return "InvalidRequest";
        case HostKvStageStatus::LayerOversize: return "LayerOversize";
        case HostKvStageStatus::ScratchBusyPinned: return "ScratchBusyPinned";
        case HostKvStageStatus::InvalidHandle: return "InvalidHandle";
        case HostKvStageStatus::ForeignStagerHandle: return "ForeignStagerHandle";
        case HostKvStageStatus::StaleEpoch: return "StaleEpoch";
        case HostKvStageStatus::InvalidFence: return "InvalidFence";
        case HostKvStageStatus::GpuAllocFailed: return "GpuAllocFailed";
        case HostKvStageStatus::ComputeFenceFailed: return "ComputeFenceFailed";
        case HostKvStageStatus::H2DCopyFailed: return "H2DCopyFailed";
        case HostKvStageStatus::BcsCopyFenceFailed: return "BcsCopyFenceFailed";
        case HostKvStageStatus::FreeFailedRetained: return "FreeFailedRetained";
        case HostKvStageStatus::BusyActiveLeases: return "BusyActiveLeases";
        case HostKvStageStatus::PendingFreesRemaining: return "PendingFreesRemaining";
        case HostKvStageStatus::ShuttingDown: return "ShuttingDown";
        case HostKvStageStatus::AllocFailed: return "AllocFailed";
    }
    return "Unknown";
}

struct HostKvStageEnvConfig {
    bool enabled = false;
    bool invalid_env = false;
    uint64_t max_scratch_bytes = kHostKvStageDefaultMaxScratchBytes;
};

// Pure opt-in env parser: default-OFF unless B70_HOST_KV_LAYER_STAGE explicitly opts in
// AND optional B70_HOST_KV_STAGE_MAX_MIB is within [1, 2048]. Fails closed on invalid input.
inline HostKvStageEnvConfig parse_host_kv_layer_stage_env(const char* raw_on,
                                                          const char* raw_max_mib) {
    HostKvStageEnvConfig cfg{};
    const std::string on_s = host_kv_stage_detail::trim_ascii_lower(raw_on);
    if (on_s.empty() || on_s == "0" || on_s == "false" || on_s == "off" || on_s == "no") {
        cfg.enabled = false;
    } else if (on_s == "1" || on_s == "true" || on_s == "on" || on_s == "yes") {
        cfg.enabled = true;
    } else {
        cfg.enabled = false;
        cfg.invalid_env = true;
        return cfg;
    }

    const std::string mib_s = host_kv_stage_detail::trim_ascii_lower(raw_max_mib);
    if (!mib_s.empty()) {
        uint64_t mib = 0;
        if (!host_kv_stage_detail::parse_strict_u64(mib_s, mib) ||
            mib < 1u || mib > (kHostKvStageHardMaxScratchBytes >> 20)) {
            cfg.enabled = false;
            cfg.invalid_env = true;
            return cfg;
        }
        cfg.max_scratch_bytes = mib << 20;
    }

    return cfg;
}

inline HostKvStageEnvConfig parse_host_kv_layer_stage_env() {
    return parse_host_kv_layer_stage_env(
        std::getenv("B70_HOST_KV_LAYER_STAGE"),
        std::getenv("B70_HOST_KV_STAGE_MAX_MIB"));
}

struct HostKvLayerStageConfig {
    bool enabled = false;
    uint64_t max_scratch_bytes = kHostKvStageDefaultMaxScratchBytes;

    bool valid() const noexcept {
        if (!enabled) return true;
        return max_scratch_bytes >= 1u && max_scratch_bytes <= kHostKvStageHardMaxScratchBytes;
    }
};

struct HostKvLayerStageBackend {
    // Allocate the single reusable per-card device scratch buffer of `bytes`.
    std::function<bool(uint64_t bytes, uint64_t& out_gpu_scratch_handle)> alloc_gpu_scratch;
    // Free the reusable device scratch buffer; false/throw retains it fail-closed.
    std::function<bool(uint64_t gpu_scratch_handle)> free_gpu_scratch;
    // Submit async BCS H2D copy of authoritative host KV into the reusable GPU scratch buffer.
    std::function<bool(uint64_t host_kv_handle, uint64_t gpu_scratch_handle, uint64_t bytes, uint64_t& out_bcs_fence_id)>
        submit_h2d_copy;
    // Wait until BCS copy `bcs_fence_id` completes before compute reads the staged KV layer.
    std::function<bool(uint64_t bcs_fence_id)> wait_bcs_copy_done;
    // Wait until prior compute `compute_fence_id` finishes reading scratch before overwriting/freeing.
    std::function<bool(uint64_t compute_fence_id)> wait_compute_done;
    // Optional pre-allocation fault injection hook for CPU OOM tests.
    std::function<bool()> inject_prealloc_failure;

    bool valid() const noexcept {
        return static_cast<bool>(alloc_gpu_scratch) &&
               static_cast<bool>(free_gpu_scratch) &&
               static_cast<bool>(submit_h2d_copy) &&
               static_cast<bool>(wait_bcs_copy_done) &&
               static_cast<bool>(wait_compute_done);
    }
};

struct HostKvStageRequest {
    uint32_t layer_id = 0;          // 0-based Muse global layer index
    uint64_t host_kv_handle = 0;    // non-zero authoritative host KV buffer handle for this layer
    uint64_t token_count = 0;       // active context tokens (>= 1)
    uint64_t bytes = 0;             // exact K+V bytes for `layer_id` at `token_count` (>= 1)
    uint64_t expected_kv_epoch = 0; // must match stager's authoritative kv_epoch()

    bool valid() const noexcept {
        return host_kv_handle != 0u && token_count >= 1u && bytes >= 1u && expected_kv_epoch >= 1u;
    }
};

struct HostKvLayerStageMetrics {
    uint64_t scratch_capacity_bytes = 0;
    uint64_t fresh_stages = 0;
    uint64_t reuse_hits = 0;
    uint64_t h2d_bytes_copied = 0;
    uint64_t h2d_bytes_saved_by_reuse = 0;
    uint64_t invalidations_append = 0;
    uint64_t invalidations_rollback = 0;
    uint64_t invalidations_reset = 0;
    uint64_t invalidations_epoch_bump = 0;
    uint64_t oversize_rejections = 0;
    uint64_t busy_pinned_rejections = 0;
    uint64_t compute_fences_waited = 0;
    uint64_t compute_fence_failures = 0;
    uint64_t compute_fence_exceptions = 0;
    uint64_t bcs_fences_waited = 0;
    uint64_t bcs_fence_failures = 0;
    uint64_t bcs_fence_exceptions = 0;
    uint64_t h2d_copy_failures = 0;
    uint64_t h2d_copy_exceptions = 0;
    uint64_t gpu_alloc_failures = 0;
    uint64_t free_failures = 0;
    uint64_t free_exceptions = 0;
    uint64_t pending_gpu_frees = 0;
    uint64_t foreign_handle_rejections = 0;
    uint64_t stale_epoch_rejections = 0;
    uint64_t alloc_failures = 0;
    uint64_t active_leases = 0;
    uint64_t config_epoch = 0;
    uint64_t kv_epoch = 0;
    bool staged_valid = false;
    bool enabled = false;
};

struct LayerStageToken {
    uint64_t stager_instance_id = 0;
    uint64_t config_epoch = 0;
    uint64_t kv_epoch = 0;
    uint64_t lease_seq = 0;
    uint32_t layer_id = 0;
    uint64_t gpu_scratch_handle = 0;
    uint64_t bytes = 0;

    bool valid() const noexcept {
        return stager_instance_id != 0u && config_epoch != 0u && kv_epoch != 0u &&
               lease_seq != 0u && gpu_scratch_handle != 0u && bytes != 0u;
    }
};

class HostKvLayerStager;

namespace host_kv_stage_detail {

struct PendingScratchFree {
    uint64_t gpu_scratch_handle = 0;
    uint64_t failed_attempts = 0;
};

struct StagerCore {
    const uint64_t instance_id = next_host_kv_stager_instance_id();

    mutable std::mutex mu;
    std::condition_variable state_cv;

    bool enabled = false;
    bool closing = false;
    uint64_t config_epoch = 1;
    uint64_t kv_epoch = 1;

    uint64_t scratch_capacity_bytes = 0;
    uint64_t gpu_scratch_handle = 0;

    // Staged layer metadata (authoritative match required for zero-copy reuse!).
    bool staged_valid = false;
    uint32_t staged_layer_id = 0;
    uint64_t staged_host_kv_handle = 0;
    uint64_t staged_kv_epoch = 0;
    uint64_t staged_layer_version = 0;
    uint64_t staged_token_count = 0;
    uint64_t staged_bytes = 0;

    // Synchronization state for the single reusable scratch buffer.
    bool stage_op_in_flight = false;
    bool lease_active = false;
    uint64_t active_lease_seq = 0;
    uint64_t next_lease_seq = 0;
    uint64_t pending_compute_fence_id = 0; // non-zero -> MUST call wait_compute_done before overwrite/free!
    uint64_t pending_bcs_fence_id = 0;     // non-zero -> MUST call wait_bcs_copy_done before read/free!

    std::unordered_map<uint32_t, uint64_t> layer_versions;
    std::list<PendingScratchFree> pending_gpu_frees;
    HostKvLayerStageBackend backend{};
    HostKvLayerStageMetrics metrics{};

    uint64_t layer_version_locked(uint32_t layer_id) const noexcept {
        auto it = layer_versions.find(layer_id);
        return (it == layer_versions.end()) ? 1u : it->second;
    }

    void release_lease_noexcept(uint64_t expected_seq, uint64_t compute_fence_id) noexcept {
        std::lock_guard<std::mutex> lk(mu);
        if (lease_active && active_lease_seq == expected_seq) {
            lease_active = false;
            active_lease_seq = 0;
            if (compute_fence_id != 0u) {
                pending_compute_fence_id = compute_fence_id;
            }
            metrics.active_leases = 0;
            state_cv.notify_all();
        }
    }
};

} // namespace host_kv_stage_detail

// Move-only RAII lease pinning the single reusable device scratch buffer while GPU compute
// attends over the staged global KV layer. While alive, no new layer can overwrite the scratch.
class LayerStageLease {
public:
    LayerStageLease() noexcept = default;
    LayerStageLease(const LayerStageLease&) = delete;
    LayerStageLease& operator=(const LayerStageLease&) = delete;

    LayerStageLease(LayerStageLease&& other) noexcept
        : core_(std::move(other.core_)),
          stager_instance_id_(other.stager_instance_id_),
          config_epoch_(other.config_epoch_),
          kv_epoch_(other.kv_epoch_),
          layer_id_(other.layer_id_),
          gpu_scratch_handle_(other.gpu_scratch_handle_),
          token_count_(other.token_count_),
          bytes_(other.bytes_),
          lease_seq_(other.lease_seq_),
          armed_compute_fence_id_(other.armed_compute_fence_id_) {
        other.clear_fields_noexcept();
    }

    LayerStageLease& operator=(LayerStageLease&& other) noexcept {
        if (this != &other) {
            release();
            core_ = std::move(other.core_);
            stager_instance_id_ = other.stager_instance_id_;
            config_epoch_ = other.config_epoch_;
            kv_epoch_ = other.kv_epoch_;
            layer_id_ = other.layer_id_;
            gpu_scratch_handle_ = other.gpu_scratch_handle_;
            token_count_ = other.token_count_;
            bytes_ = other.bytes_;
            lease_seq_ = other.lease_seq_;
            armed_compute_fence_id_ = other.armed_compute_fence_id_;
            other.clear_fields_noexcept();
        }
        return *this;
    }

    ~LayerStageLease() noexcept {
        release();
    }

    bool valid() const noexcept {
        return core_ != nullptr && gpu_scratch_handle_ != 0u && lease_seq_ != 0u;
    }

    explicit operator bool() const noexcept { return valid(); }

    uint64_t stager_instance_id() const noexcept { return stager_instance_id_; }
    uint64_t config_epoch() const noexcept { return config_epoch_; }
    uint64_t kv_epoch() const noexcept { return kv_epoch_; }
    uint32_t layer_id() const noexcept { return layer_id_; }
    uint64_t gpu_scratch_handle() const noexcept { return gpu_scratch_handle_; }
    uint64_t token_count() const noexcept { return token_count_; }
    uint64_t bytes() const noexcept { return bytes_; }

    bool arm_compute_fence(uint64_t compute_fence_id) noexcept {
        if (!valid() || compute_fence_id == 0u) return false;
        armed_compute_fence_id_ = compute_fence_id;
        return true;
    }

    LayerStageToken token() const noexcept {
        if (!valid()) return {};
        return LayerStageToken{
            stager_instance_id_, config_epoch_, kv_epoch_, lease_seq_,
            layer_id_, gpu_scratch_handle_, bytes_};
    }

    void release() noexcept {
        if (core_ && lease_seq_ != 0u) {
            core_->release_lease_noexcept(lease_seq_, armed_compute_fence_id_);
        }
        core_.reset();
        clear_fields_noexcept();
    }

private:
    friend class HostKvLayerStager;

    LayerStageLease(std::shared_ptr<host_kv_stage_detail::StagerCore> core,
                    uint64_t instance_id,
                    uint64_t config_epoch,
                    uint64_t kv_epoch,
                    uint32_t layer_id,
                    uint64_t gpu_scratch_handle,
                    uint64_t token_count,
                    uint64_t bytes,
                    uint64_t lease_seq) noexcept
        : core_(std::move(core)),
          stager_instance_id_(instance_id),
          config_epoch_(config_epoch),
          kv_epoch_(kv_epoch),
          layer_id_(layer_id),
          gpu_scratch_handle_(gpu_scratch_handle),
          token_count_(token_count),
          bytes_(bytes),
          lease_seq_(lease_seq),
          armed_compute_fence_id_(0) {}

    void release_with_fence_noexcept(uint64_t compute_fence_id) noexcept {
        if (core_ && lease_seq_ != 0u) {
            core_->release_lease_noexcept(lease_seq_, compute_fence_id);
        }
        core_.reset();
        clear_fields_noexcept();
    }

    void clear_fields_noexcept() noexcept {
        stager_instance_id_ = 0;
        config_epoch_ = 0;
        kv_epoch_ = 0;
        layer_id_ = 0;
        gpu_scratch_handle_ = 0;
        token_count_ = 0;
        bytes_ = 0;
        lease_seq_ = 0;
        armed_compute_fence_id_ = 0;
    }

    std::shared_ptr<host_kv_stage_detail::StagerCore> core_;
    uint64_t stager_instance_id_ = 0;
    uint64_t config_epoch_ = 0;
    uint64_t kv_epoch_ = 0;
    uint32_t layer_id_ = 0;
    uint64_t gpu_scratch_handle_ = 0;
    uint64_t token_count_ = 0;
    uint64_t bytes_ = 0;
    uint64_t lease_seq_ = 0;
    uint64_t armed_compute_fence_id_ = 0;
};

class HostKvLayerStager {
public:
    HostKvLayerStager()
        : core_(std::make_shared<host_kv_stage_detail::StagerCore>()) {}

    HostKvLayerStager(const HostKvLayerStager&) = delete;
    HostKvLayerStager& operator=(const HostKvLayerStager&) = delete;
    HostKvLayerStager(HostKvLayerStager&&) = delete;
    HostKvLayerStager& operator=(HostKvLayerStager&&) = delete;

    ~HostKvLayerStager() noexcept {
        try {
            (void)shutdown(HostKvStageDrainMode::FailIfPinned);
        } catch (...) {
            // Destructor must remain noexcept.
        }
    }

    uint64_t instance_id() const noexcept { return core_->instance_id; }

    uint64_t config_epoch() const noexcept {
        std::lock_guard<std::mutex> lk(core_->mu);
        return core_->config_epoch;
    }

    uint64_t kv_epoch() const noexcept {
        std::lock_guard<std::mutex> lk(core_->mu);
        return core_->kv_epoch;
    }

    bool enabled() const noexcept {
        std::lock_guard<std::mutex> lk(core_->mu);
        return core_->enabled && !core_->closing;
    }

    HostKvLayerStageMetrics metrics() const noexcept {
        std::lock_guard<std::mutex> lk(core_->mu);
        HostKvLayerStageMetrics m = core_->metrics;
        m.scratch_capacity_bytes = core_->scratch_capacity_bytes;
        m.pending_gpu_frees = core_->pending_gpu_frees.size();
        m.active_leases = core_->lease_active ? 1u : 0u;
        m.config_epoch = core_->config_epoch;
        m.kv_epoch = core_->kv_epoch;
        m.staged_valid = core_->staged_valid;
        m.enabled = core_->enabled && !core_->closing;
        return m;
    }

    std::vector<uint64_t> pending_gpu_free_handles() const {
        std::lock_guard<std::mutex> lk(core_->mu);
        std::vector<uint64_t> out;
        out.reserve(core_->pending_gpu_frees.size());
        for (const auto& r : core_->pending_gpu_frees) out.push_back(r.gpu_scratch_handle);
        return out;
    }

    // Serialized by lifecycle_mu_. Drains any existing scratch buffer, frees it, and
    // allocates the new single reusable per-card GPU scratch buffer (<= max_scratch_bytes).
    HostKvStageStatus configure(const HostKvLayerStageConfig& cfg,
                                HostKvLayerStageBackend backend,
                                HostKvStageDrainMode drain_mode = HostKvStageDrainMode::FailIfPinned) {
        if (!cfg.valid()) return HostKvStageStatus::InvalidConfig;
        if (cfg.enabled && !backend.valid()) return HostKvStageStatus::InvalidConfig;

        std::lock_guard<std::mutex> life_lk(lifecycle_mu_);

        HostKvStageStatus drain_st = drain_and_teardown_under_lifecycle_locked(drain_mode, /*mark_disabled=*/false);
        if (drain_st != HostKvStageStatus::Ok) {
            return drain_st;
        }

        {
            std::lock_guard<std::mutex> lk(core_->mu);
            if (!core_->pending_gpu_frees.empty()) {
                return HostKvStageStatus::PendingFreesRemaining;
            }
        }

        uint64_t new_gpu_handle = 0;
        std::list<host_kv_stage_detail::PendingScratchFree> rollback_node;
        if (cfg.enabled) {
            try {
                if (backend.inject_prealloc_failure && backend.inject_prealloc_failure()) {
                    std::lock_guard<std::mutex> lk(core_->mu);
                    ++core_->metrics.alloc_failures;
                    return HostKvStageStatus::AllocFailed;
                }
                rollback_node.emplace_back();
            } catch (...) {
                std::lock_guard<std::mutex> lk(core_->mu);
                ++core_->metrics.alloc_failures;
                return HostKvStageStatus::AllocFailed;
            }
            bool alloc_ok = false;
            try {
                alloc_ok = backend.alloc_gpu_scratch(cfg.max_scratch_bytes, new_gpu_handle) &&
                           (new_gpu_handle != 0u);
            } catch (...) {
                alloc_ok = false;
                // Do NOT zero new_gpu_handle: if backend wrote a nonzero partial handle
                // before returning false or throwing, free or retain it fail-closed below!
            }
            if (!alloc_ok) {
                if (new_gpu_handle != 0u) {
                    bool freed = false;
                    bool free_threw = false;
                    try {
                        freed = backend.free_gpu_scratch && backend.free_gpu_scratch(new_gpu_handle);
                    } catch (...) {
                        freed = false;
                        free_threw = true;
                    }
                    if (!freed) {
                        std::lock_guard<std::mutex> lk(core_->mu);
                        ++core_->metrics.free_failures;
                        if (free_threw) ++core_->metrics.free_exceptions;
                        rollback_node.front().gpu_scratch_handle = new_gpu_handle;
                        rollback_node.front().failed_attempts = 1;
                        core_->pending_gpu_frees.splice(core_->pending_gpu_frees.end(), rollback_node);
                        // Move backend noexcept so retry_pending_frees() can reclaim this handle!
                        core_->backend = std::move(backend);
                    }
                }
                std::lock_guard<std::mutex> lk(core_->mu);
                ++core_->metrics.gpu_alloc_failures;
                return HostKvStageStatus::GpuAllocFailed;
            }
        }

        // Zero-alloc noexcept commit of new configuration under core_->mu.
        {
            std::lock_guard<std::mutex> lk(core_->mu);
            core_->enabled = cfg.enabled;
            core_->closing = false;
            core_->scratch_capacity_bytes = cfg.enabled ? cfg.max_scratch_bytes : 0u;
            core_->gpu_scratch_handle = new_gpu_handle;
            core_->staged_valid = false;
            core_->pending_compute_fence_id = 0;
            core_->pending_bcs_fence_id = 0;
            core_->layer_versions.clear();
            core_->backend = std::move(backend);
            ++core_->config_epoch;
            ++core_->kv_epoch;
            core_->state_cv.notify_all();
        }
        return HostKvStageStatus::Ok;
    }

    // Serialized by lifecycle_mu_. Drains active leases/fences, frees GPU scratch, disables stager.
    HostKvStageStatus shutdown(HostKvStageDrainMode drain_mode = HostKvStageDrainMode::FailIfPinned) {
        std::lock_guard<std::mutex> life_lk(lifecycle_mu_);
        return drain_and_teardown_under_lifecycle_locked(drain_mode, /*mark_disabled=*/true);
    }

    // Retry freeing any GPU scratch handles retained fail-closed after a prior free failure.
    HostKvStageStatus retry_pending_frees() {
        std::lock_guard<std::mutex> life_lk(lifecycle_mu_);
        return retry_pending_frees_under_lifecycle_locked();
    }

    // Strictly host-authoritative notifications:
    // Appending new KV rows to `layer_id` on host immediately invalidates staged scratch if it
    // held `layer_id` (and bumps `layer_id`'s version).
    HostKvStageStatus notify_kv_append(uint32_t layer_id) noexcept {
        std::lock_guard<std::mutex> lk(core_->mu);
        if (!core_->enabled) return HostKvStageStatus::Disabled;
        try {
            auto& ver = core_->layer_versions[layer_id];
            ver = (ver == 0u) ? 2u : (ver + 1u);
        } catch (...) {
            // Even on map alloc failure, fail closed by invalidating staged scratch & bumping kv_epoch!
            core_->staged_valid = false;
            ++core_->kv_epoch;
            ++core_->metrics.alloc_failures;
            ++core_->metrics.invalidations_append;
            return HostKvStageStatus::AllocFailed;
        }
        if (core_->staged_valid && core_->staged_layer_id == layer_id) {
            core_->staged_valid = false;
            ++core_->metrics.invalidations_append;
        }
        return HostKvStageStatus::Ok;
    }

    // Host KV rollback immediately bumps kv_epoch and invalidates any staged layer.
    uint64_t notify_kv_rollback() noexcept {
        std::lock_guard<std::mutex> lk(core_->mu);
        core_->staged_valid = false;
        ++core_->kv_epoch;
        ++core_->metrics.invalidations_rollback;
        return core_->kv_epoch;
    }

    // Host KV reset immediately bumps kv_epoch, clears layer versions, and invalidates staged layer.
    uint64_t notify_kv_reset() noexcept {
        std::lock_guard<std::mutex> lk(core_->mu);
        core_->staged_valid = false;
        core_->layer_versions.clear();
        ++core_->kv_epoch;
        ++core_->metrics.invalidations_reset;
        return core_->kv_epoch;
    }

    // Explicit epoch bump immediately invalidates any staged layer.
    uint64_t bump_kv_epoch() noexcept {
        std::lock_guard<std::mutex> lk(core_->mu);
        core_->staged_valid = false;
        ++core_->kv_epoch;
        ++core_->metrics.invalidations_epoch_bump;
        return core_->kv_epoch;
    }

    // Stage `req.layer_id` from authoritative host KV into the single reusable GPU scratch
    // buffer (or reuse it zero-copy if already validly staged at the exact same kv_epoch,
    // layer_version, host_kv_handle, token_count, and bytes).
    // Returns ReusedStaged (0 PCIe H2D copies) or StagedFresh (after WaitComputeDone + H2D + WaitBcsCopyDone).
    HostKvStageStatus stage_or_reuse_layer(const HostKvStageRequest& req, LayerStageLease& out_lease) {
        out_lease.release();
        if (!req.valid()) return HostKvStageStatus::InvalidRequest;

        uint64_t gpu_handle = 0;
        uint64_t wait_compute_fence = 0;
        uint64_t wait_bcs_fence = 0;
        uint64_t captured_cfg_epoch = 0;
        uint64_t captured_kv_epoch = 0;
        uint64_t captured_layer_ver = 0;
        HostKvLayerStageBackend backend_copy;

        {
            std::lock_guard<std::mutex> lk(core_->mu);
            if (!core_->enabled) return HostKvStageStatus::Disabled;
            if (core_->closing) return HostKvStageStatus::ShuttingDown;
            if (req.expected_kv_epoch != core_->kv_epoch) {
                ++core_->metrics.stale_epoch_rejections;
                return HostKvStageStatus::StaleEpoch;
            }
            if (req.bytes > core_->scratch_capacity_bytes) {
                ++core_->metrics.oversize_rejections;
                return HostKvStageStatus::LayerOversize;
            }
            if (core_->lease_active || core_->stage_op_in_flight) {
                ++core_->metrics.busy_pinned_rejections;
                return HostKvStageStatus::ScratchBusyPinned;
            }

            const uint64_t cur_ver = core_->layer_version_locked(req.layer_id);

            // Fast-path: exact same unmutated layer already validly staged in GPU scratch!
            if (core_->staged_valid &&
                core_->staged_layer_id == req.layer_id &&
                core_->staged_host_kv_handle == req.host_kv_handle &&
                core_->staged_kv_epoch == core_->kv_epoch &&
                core_->staged_layer_version == cur_ver &&
                core_->staged_token_count == req.token_count &&
                core_->staged_bytes == req.bytes &&
                core_->pending_bcs_fence_id == 0u) {
                core_->lease_active = true;
                core_->active_lease_seq = ++core_->next_lease_seq;
                ++core_->metrics.reuse_hits;
                core_->metrics.h2d_bytes_saved_by_reuse += req.bytes;
                core_->metrics.active_leases = 1;
                out_lease = LayerStageLease(
                    core_,
                    core_->instance_id,
                    core_->config_epoch,
                    core_->kv_epoch,
                    req.layer_id,
                    core_->gpu_scratch_handle,
                    req.token_count,
                    req.bytes,
                    core_->active_lease_seq);
                return HostKvStageStatus::ReusedStaged;
            }

            // Miss / invalidated / different layer: copy backend BEFORE claiming
            // stage_op_in_flight so a throwing std::function copy mutates zero state!
            try {
                backend_copy = core_->backend;
            } catch (...) {
                ++core_->metrics.alloc_failures;
                return HostKvStageStatus::AllocFailed;
            }
            core_->stage_op_in_flight = true;
            gpu_handle = core_->gpu_scratch_handle;
            wait_compute_fence = core_->pending_compute_fence_id;
            wait_bcs_fence = core_->pending_bcs_fence_id;
            captured_cfg_epoch = core_->config_epoch;
            captured_kv_epoch = core_->kv_epoch;
            captured_layer_ver = cur_ver;
        }

        // Step 1a: If a prior failed/thrown submit_h2d_copy or wait_bcs left a quarantined
        // pending_bcs_fence_id on the scratch buffer, drain it strictly BEFORE overwriting scratch!
        if (wait_bcs_fence != 0u) {
            bool prev_bcs_done = false;
            bool prev_bcs_threw = false;
            try {
                prev_bcs_done = backend_copy.wait_bcs_copy_done(wait_bcs_fence);
            } catch (...) {
                prev_bcs_done = false;
                prev_bcs_threw = true;
            }
            if (!prev_bcs_done) {
                std::lock_guard<std::mutex> lk(core_->mu);
                ++core_->metrics.bcs_fence_failures;
                if (prev_bcs_threw) ++core_->metrics.bcs_fence_exceptions;
                core_->staged_valid = false;
                core_->stage_op_in_flight = false;
                core_->state_cv.notify_all();
                return HostKvStageStatus::BcsCopyFenceFailed;
            }
            std::lock_guard<std::mutex> lk(core_->mu);
            ++core_->metrics.bcs_fences_waited;
            if (core_->pending_bcs_fence_id == wait_bcs_fence) {
                core_->pending_bcs_fence_id = 0;
            }
        }

        // Step 1b: Wait on prior consumer's compute-done fence BEFORE overwriting GPU scratch!
        if (wait_compute_fence != 0u) {
            bool compute_done = false;
            bool compute_threw = false;
            try {
                compute_done = backend_copy.wait_compute_done(wait_compute_fence);
            } catch (...) {
                compute_done = false;
                compute_threw = true;
            }
            if (!compute_done) {
                std::lock_guard<std::mutex> lk(core_->mu);
                ++core_->metrics.compute_fence_failures;
                if (compute_threw) ++core_->metrics.compute_fence_exceptions;
                core_->stage_op_in_flight = false;
                core_->state_cv.notify_all();
                return HostKvStageStatus::ComputeFenceFailed;
            }
            std::lock_guard<std::mutex> lk(core_->mu);
            ++core_->metrics.compute_fences_waited;
            if (core_->pending_compute_fence_id == wait_compute_fence) {
                core_->pending_compute_fence_id = 0;
            }
        }

        // Step 2: Submit async BCS H2D copy from authoritative host KV into reusable scratch!
        uint64_t bcs_fence_id = 0;
        bool copy_ok = false;
        bool copy_threw = false;
        try {
            copy_ok = backend_copy.submit_h2d_copy(req.host_kv_handle, gpu_handle, req.bytes, bcs_fence_id) &&
                      (bcs_fence_id != 0u);
        } catch (...) {
            copy_ok = false;
            copy_threw = true;
            // Do NOT zero bcs_fence_id: if async BCS DMA was submitted before returning
            // false or throwing, quarantine pending_bcs_fence_id fail-closed until drained!
        }

        if (!copy_ok) {
            // Scratch may have been partially touched -> mark staged_valid = false and
            // preserve any nonzero partial bcs_fence_id fail-closed!
            std::lock_guard<std::mutex> lk(core_->mu);
            core_->staged_valid = false;
            if (bcs_fence_id != 0u) {
                core_->pending_bcs_fence_id = bcs_fence_id;
            }
            core_->stage_op_in_flight = false;
            ++core_->metrics.h2d_copy_failures;
            if (copy_threw) ++core_->metrics.h2d_copy_exceptions;
            core_->state_cv.notify_all();
            return HostKvStageStatus::H2DCopyFailed;
        }

        {
            std::lock_guard<std::mutex> lk(core_->mu);
            core_->staged_valid = false; // Not valid until BCS copy completes!
            core_->pending_bcs_fence_id = bcs_fence_id;
        }

        // Step 3: Wait on BCS copy-done fence BEFORE exposing scratch to compute!
        bool bcs_done = false;
        bool bcs_threw = false;
        try {
            bcs_done = backend_copy.wait_bcs_copy_done(bcs_fence_id);
        } catch (...) {
            bcs_done = false;
            bcs_threw = true;
        }

        if (!bcs_done) {
            std::lock_guard<std::mutex> lk(core_->mu);
            core_->staged_valid = false;
            core_->stage_op_in_flight = false;
            ++core_->metrics.bcs_fence_failures;
            if (bcs_threw) ++core_->metrics.bcs_fence_exceptions;
            core_->state_cv.notify_all();
            return HostKvStageStatus::BcsCopyFenceFailed;
        }

        // Step 4: Zero-allocation noexcept publish + pin lease (verify no concurrent invalidation/shutdown!).
        {
            std::lock_guard<std::mutex> lk(core_->mu);
            ++core_->metrics.bcs_fences_waited;
            if (core_->pending_bcs_fence_id == bcs_fence_id) {
                core_->pending_bcs_fence_id = 0;
            }
            if (core_->closing || !core_->enabled || core_->config_epoch != captured_cfg_epoch) {
                core_->staged_valid = false;
                core_->stage_op_in_flight = false;
                core_->state_cv.notify_all();
                return HostKvStageStatus::ShuttingDown;
            }
            // If host KV was mutated/invalidated while H2D was in flight, refuse stale data fail-closed!
            if (core_->kv_epoch != captured_kv_epoch ||
                core_->layer_version_locked(req.layer_id) != captured_layer_ver) {
                core_->staged_valid = false;
                core_->stage_op_in_flight = false;
                ++core_->metrics.stale_epoch_rejections;
                core_->state_cv.notify_all();
                return HostKvStageStatus::StaleEpoch;
            }

            core_->staged_valid = true;
            core_->staged_layer_id = req.layer_id;
            core_->staged_host_kv_handle = req.host_kv_handle;
            core_->staged_kv_epoch = captured_kv_epoch;
            core_->staged_layer_version = captured_layer_ver;
            core_->staged_token_count = req.token_count;
            core_->staged_bytes = req.bytes;

            core_->stage_op_in_flight = false;
            core_->lease_active = true;
            core_->active_lease_seq = ++core_->next_lease_seq;

            ++core_->metrics.fresh_stages;
            core_->metrics.h2d_bytes_copied += req.bytes;
            core_->metrics.active_leases = 1;

            out_lease = LayerStageLease(
                core_,
                core_->instance_id,
                core_->config_epoch,
                core_->kv_epoch,
                req.layer_id,
                core_->gpu_scratch_handle,
                req.token_count,
                req.bytes,
                core_->active_lease_seq);
            core_->state_cv.notify_all();
        }
        return HostKvStageStatus::StagedFresh;
    }

    // Validate an active LayerStageLease against this stager, config_epoch, and kv_epoch.
    HostKvStageStatus validate_lease(const LayerStageLease& lease) const noexcept {
        if (!lease.valid()) return HostKvStageStatus::InvalidHandle;
        std::lock_guard<std::mutex> lk(core_->mu);
        if (lease.stager_instance_id() != core_->instance_id) {
            ++core_->metrics.foreign_handle_rejections;
            return HostKvStageStatus::ForeignStagerHandle;
        }
        if (lease.config_epoch() != core_->config_epoch || lease.kv_epoch() != core_->kv_epoch) {
            ++core_->metrics.stale_epoch_rejections;
            return HostKvStageStatus::StaleEpoch;
        }
        if (!core_->lease_active ||
            core_->active_lease_seq != lease.lease_seq_ ||
            !core_->staged_valid ||
            core_->staged_layer_id != lease.layer_id() ||
            core_->gpu_scratch_handle != lease.gpu_scratch_handle()) {
            return HostKvStageStatus::InvalidHandle;
        }
        return HostKvStageStatus::Ok;
    }

    // Validate a copyable LayerStageToken against this stager, config_epoch, kv_epoch,
    // and monotonic lease_seq (ABA guard against same-epoch scratch/layer reuse!).
    HostKvStageStatus validate_token(const LayerStageToken& tok) const noexcept {
        if (!tok.valid()) return HostKvStageStatus::InvalidHandle;
        std::lock_guard<std::mutex> lk(core_->mu);
        if (tok.stager_instance_id != core_->instance_id) {
            ++core_->metrics.foreign_handle_rejections;
            return HostKvStageStatus::ForeignStagerHandle;
        }
        if (tok.config_epoch != core_->config_epoch || tok.kv_epoch != core_->kv_epoch) {
            ++core_->metrics.stale_epoch_rejections;
            return HostKvStageStatus::StaleEpoch;
        }
        if (!core_->lease_active ||
            core_->active_lease_seq != tok.lease_seq ||
            !core_->staged_valid ||
            core_->staged_layer_id != tok.layer_id ||
            core_->gpu_scratch_handle != tok.gpu_scratch_handle) {
            return HostKvStageStatus::InvalidHandle;
        }
        return HostKvStageStatus::Ok;
    }

    // Release a LayerStageLease with a mandatory non-zero `compute_fence_id` so the next
    // overwrite/teardown MUST wait on WaitComputeDoneFn(compute_fence_id).
    // Foreign-stager and stale-config-epoch leases are rejected untouched!
    // Note: if kv_epoch bumped while this lease was already in-flight, releasing with its
    // compute_fence_id is STILL allowed so the active GPU compute fence is cleanly recorded!
    HostKvStageStatus release_lease_with_compute_fence(LayerStageLease& lease,
                                                       uint64_t compute_fence_id) noexcept {
        if (!lease.valid()) return HostKvStageStatus::InvalidHandle;
        {
            std::lock_guard<std::mutex> lk(core_->mu);
            if (lease.stager_instance_id() != core_->instance_id) {
                ++core_->metrics.foreign_handle_rejections;
                return HostKvStageStatus::ForeignStagerHandle;
            }
            if (lease.config_epoch() != core_->config_epoch) {
                ++core_->metrics.stale_epoch_rejections;
                return HostKvStageStatus::StaleEpoch;
            }
        }
        if (compute_fence_id == 0u) return HostKvStageStatus::InvalidFence;
        lease.release_with_fence_noexcept(compute_fence_id);
        return HostKvStageStatus::Ok;
    }

private:
    HostKvStageStatus retry_pending_frees_under_lifecycle_locked() {
        std::vector<uint64_t> handles;
        HostKvLayerStageBackend backend_copy;
        {
            std::lock_guard<std::mutex> lk(core_->mu);
            if (core_->pending_gpu_frees.empty()) return HostKvStageStatus::Ok;
            try {
                backend_copy = core_->backend;
                handles.reserve(core_->pending_gpu_frees.size());
                for (const auto& r : core_->pending_gpu_frees) handles.push_back(r.gpu_scratch_handle);
            } catch (...) {
                ++core_->metrics.alloc_failures;
                return HostKvStageStatus::AllocFailed;
            }
        }

        bool any_failed = false;
        for (uint64_t h : handles) {
            bool ok = false;
            bool threw = false;
            try {
                ok = backend_copy.free_gpu_scratch && backend_copy.free_gpu_scratch(h);
            } catch (...) {
                ok = false;
                threw = true;
            }
            std::lock_guard<std::mutex> lk(core_->mu);
            auto it = std::find_if(core_->pending_gpu_frees.begin(), core_->pending_gpu_frees.end(),
                                   [h](const auto& r) { return r.gpu_scratch_handle == h; });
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
        return any_failed ? HostKvStageStatus::FreeFailedRetained : HostKvStageStatus::Ok;
    }

    HostKvStageStatus drain_and_teardown_under_lifecycle_locked(HostKvStageDrainMode drain_mode,
                                                                bool mark_disabled) {
        uint64_t compute_fence = 0;
        uint64_t bcs_fence = 0;
        uint64_t gpu_handle = 0;
        std::list<host_kv_stage_detail::PendingScratchFree> spare_node;
        HostKvLayerStageBackend backend_copy;

        {
            std::unique_lock<std::mutex> lk(core_->mu);
            if (drain_mode == HostKvStageDrainMode::FailIfPinned) {
                if (core_->lease_active) return HostKvStageStatus::BusyActiveLeases;
                core_->closing = true;
                core_->state_cv.notify_all();
                core_->state_cv.wait(lk, [&] { return !core_->stage_op_in_flight; });
                if (core_->lease_active) {
                    core_->closing = false;
                    core_->state_cv.notify_all();
                    return HostKvStageStatus::BusyActiveLeases;
                }
            } else {
                core_->closing = true;
                core_->state_cv.notify_all();
                core_->state_cv.wait(lk, [&] { return !core_->lease_active && !core_->stage_op_in_flight; });
            }

            compute_fence = core_->pending_compute_fence_id;
            bcs_fence = core_->pending_bcs_fence_id;
            gpu_handle = core_->gpu_scratch_handle;
            try {
                backend_copy = core_->backend;
                if (gpu_handle != 0u) {
                    spare_node.emplace_back();
                }
            } catch (...) {
                core_->closing = false;
                ++core_->metrics.alloc_failures;
                core_->state_cv.notify_all();
                return HostKvStageStatus::AllocFailed;
            }
        }

        // 1. Drain pending compute & BCS fences BEFORE freeing GPU scratch!
        if (compute_fence != 0u) {
            bool ok = false;
            bool threw = false;
            try {
                ok = backend_copy.wait_compute_done && backend_copy.wait_compute_done(compute_fence);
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
                return HostKvStageStatus::ComputeFenceFailed;
            }
            ++core_->metrics.compute_fences_waited;
            core_->pending_compute_fence_id = 0;
        }

        if (bcs_fence != 0u) {
            bool ok = false;
            bool threw = false;
            try {
                ok = backend_copy.wait_bcs_copy_done && backend_copy.wait_bcs_copy_done(bcs_fence);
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
                return HostKvStageStatus::BcsCopyFenceFailed;
            }
            ++core_->metrics.bcs_fences_waited;
            core_->pending_bcs_fence_id = 0;
        }

        // 2. Clear live scratch state under core_->mu, then free GPU scratch OUTSIDE core_->mu.
        {
            std::lock_guard<std::mutex> lk(core_->mu);
            core_->staged_valid = false;
            core_->gpu_scratch_handle = 0;
            core_->scratch_capacity_bytes = 0;
            core_->layer_versions.clear();
        }

        bool free_failed = false;
        if (gpu_handle != 0u) {
            bool freed = false;
            bool threw = false;
            try {
                freed = backend_copy.free_gpu_scratch && backend_copy.free_gpu_scratch(gpu_handle);
            } catch (...) {
                freed = false;
                threw = true;
            }
            if (!freed) {
                free_failed = true;
                std::lock_guard<std::mutex> lk(core_->mu);
                ++core_->metrics.free_failures;
                if (threw) ++core_->metrics.free_exceptions;
                spare_node.front().gpu_scratch_handle = gpu_handle;
                spare_node.front().failed_attempts = 1;
                core_->pending_gpu_frees.splice(core_->pending_gpu_frees.end(), spare_node);
            }
        }

        HostKvStageStatus retry_st = retry_pending_frees_under_lifecycle_locked();

        {
            std::lock_guard<std::mutex> lk(core_->mu);
            if (mark_disabled) {
                core_->enabled = false;
                core_->closing = false;
                ++core_->config_epoch;
                ++core_->kv_epoch;
            } else {
                core_->closing = false;
            }
            core_->state_cv.notify_all();
        }

        if (free_failed) return HostKvStageStatus::FreeFailedRetained;
        return retry_st;
    }

    mutable std::mutex lifecycle_mu_;
    std::shared_ptr<host_kv_stage_detail::StagerCore> core_;
};

} // namespace b70
