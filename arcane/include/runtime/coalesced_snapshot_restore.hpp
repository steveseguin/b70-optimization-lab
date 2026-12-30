#pragma once
// runtime/coalesced_snapshot_restore.hpp — Stage 1 isolated, strictly opt-in (default-OFF),
// pure C++20 Coalesced Base Snapshot Restore Planner & Oracle (#588).
//
// Pure C++20 stdlib header (zero SYCL, zero GPU TU coupling, zero disk I/O).
//
// Addresses the uncoalesced per-layer H2D submission overhead audited in Arcane's host-prefix
// restore paths (e.g., muse_glimmer_graph.hpp:2092-2122 where TP ranks r>=1 or unstaged paths
// emit ~182-364 individual pageable q.memcpy calls per rank, and sequential CPU checksum checks).
//
// Key invariants enforced by construction:
//   1. Strictly default-OFF (`B70_COALESCED_SNAPSHOT_RESTORE=0` default); core planner/executor
//      never reads env vars.
//   2. Strictly bounded staging cap (`stage_cap_bytes`): packs arbitrary per-layer/per-slice
//      `(src_off, dst_ptr, twin_ptr, bytes)` descriptors across ALL TP ranks into contiguous
//      staging batches <= `stage_cap_bytes`, splitting large slices cleanly with overflow-safe math.
//   3. Exact byte & parallel chunked CRC32C verification:
//      - Verifies every chunk digest BEFORE committing live session metadata.
//      - Zero-loss atomic rollback on CRC mismatch (previous live session remains untouched!).
//   4. Partial-DMA fence quarantine on H2D/scatter failure or cancellation:
//      - Pre-allocated `std::list` quarantine nodes BEFORE issuing any DMA (0 heap allocs on unwind).
//      - Callbacks copied into locals before mutating state.
//      - Failed frees retain and charge `pending_failed_free_stage_bytes` against staging budget.
//      - Nonzero partial DMA fences are quarantined before any staging overwrite or buffer free.
//   5. Monotonic `session_epoch` / `restore_seq` ABA guards:
//      - Stale or superseded restore completions NEVER commit over a newer session!

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <list>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace b70::snapshot_restore {

// ---- Default-OFF feature gate (B70_COALESCED_SNAPSHOT_RESTORE) ----
struct CoalescedRestoreEnvConfig {
    bool enabled = false;
    bool invalid_env = false;
    uint64_t stage_cap_bytes = 16ull << 20; // 16 MiB default staging cap
};

inline CoalescedRestoreEnvConfig parse_coalesced_restore_env(const char* raw_on,
                                                             const char* raw_stage_mb = nullptr) noexcept {
    CoalescedRestoreEnvConfig cfg{};
    auto trim_lower = [](const char* raw) -> std::string {
        if (!raw) return {};
        std::string_view sv(raw);
        while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.front()))) sv.remove_prefix(1);
        while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.back()))) sv.remove_suffix(1);
        std::string out;
        out.reserve(sv.size());
        for (char c : sv) out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
        return out;
    };
    const std::string s = trim_lower(raw_on);
    if (s.empty() || s == "0" || s == "false" || s == "off" || s == "no") {
        cfg.enabled = false;
    } else if (s == "1" || s == "true" || s == "on" || s == "yes") {
        cfg.enabled = true;
    } else {
        cfg.enabled = false;
        cfg.invalid_env = true;
        return cfg;
    }
    const std::string mb_s = trim_lower(raw_stage_mb);
    if (!mb_s.empty()) {
        uint64_t mb = 0;
        for (char c : mb_s) {
            if (c < '0' || c > '9') {
                cfg.enabled = false;
                cfg.invalid_env = true;
                return cfg;
            }
            mb = mb * 10u + static_cast<uint64_t>(c - '0');
            if (mb > 512u) {
                cfg.enabled = false;
                cfg.invalid_env = true;
                return cfg;
            }
        }
        if (mb == 0u) {
            cfg.enabled = false;
            cfg.invalid_env = true;
            return cfg;
        }
        cfg.stage_cap_bytes = mb << 20;
    }
    return cfg;
}

inline CoalescedRestoreEnvConfig parse_coalesced_restore_env() noexcept {
    return parse_coalesced_restore_env(
        std::getenv("B70_COALESCED_SNAPSHOT_RESTORE"),
        std::getenv("B70_COALESCED_RESTORE_STAGE_MB"));
}

// ---- Portable Castagnoli CRC32C (0x82F63B78 reflected) ----
inline uint32_t crc32c_update(uint32_t crc, const uint8_t* data, size_t n) noexcept {
    uint32_t c = ~crc;
    for (size_t i = 0; i < n; ++i) {
        c ^= data[i];
        for (int b = 0; b < 8; ++b) {
            const uint32_t mask = -(c & 1u);
            c = (c >> 1) ^ (0x82F63B78u & mask);
        }
    }
    return ~c;
}

inline uint32_t crc32c_bytes(const uint8_t* data, size_t n) noexcept {
    return crc32c_update(0u, data, n);
}

// ---- Coalesced Restore Plan Descriptors ----
struct RestoreSlice {
    uint32_t rank = 0;
    uint32_t layer = 0;
    uint64_t src_offset = 0;
    uint8_t* dst_primary = nullptr;
    uint8_t* dst_twin = nullptr; // optional mirrored SWA twin destination
    uint64_t bytes = 0;
};

struct CoalescedSubSlice {
    uint64_t src_offset = 0;
    uint64_t stage_offset = 0;
    uint8_t* dst_primary = nullptr;
    uint8_t* dst_twin = nullptr;
    uint64_t bytes = 0;
    uint32_t layer = 0;
};

struct CoalescedBatch {
    uint32_t rank = 0;
    uint32_t batch_idx = 0;
    uint64_t total_bytes = 0; // <= stage_cap_bytes
    std::vector<CoalescedSubSlice> subslices;
};

struct CoalescedRestorePlan {
    uint64_t stage_cap_bytes = 0;
    uint64_t total_payload_bytes = 0;
    uint64_t naive_h2d_submissions = 0;      // per-slice primary + twin count
    uint64_t coalesced_h2d_submissions = 0;  // number of bounded coalesced H2D transfers
    std::vector<CoalescedBatch> batches;
};

// Build a strictly bounded coalesced restore plan across all ranks.
// Splits any individual slice > stage_cap_bytes into bounded chunks; enforces overflow-safe bounds.
inline CoalescedRestorePlan build_coalesced_restore_plan(const std::vector<RestoreSlice>& slices,
                                                         uint64_t blob_bytes,
                                                         uint64_t stage_cap_bytes) {
    if (stage_cap_bytes == 0u) {
        throw std::invalid_argument("build_coalesced_restore_plan: stage_cap_bytes must be > 0");
    }
    CoalescedRestorePlan plan{};
    plan.stage_cap_bytes = stage_cap_bytes;

    // Group slices by rank preserving per-rank deterministic layer order.
    std::vector<uint32_t> ranks;
    for (const auto& sl : slices) {
        if (sl.bytes == 0u) continue;
        if (!sl.dst_primary) {
            throw std::invalid_argument("build_coalesced_restore_plan: null dst_primary for nonzero slice");
        }
        if (sl.src_offset > blob_bytes || sl.bytes > blob_bytes - sl.src_offset) {
            throw std::out_of_range("build_coalesced_restore_plan: slice out of snapshot blob bounds");
        }
        if (std::find(ranks.begin(), ranks.end(), sl.rank) == ranks.end()) {
            ranks.push_back(sl.rank);
        }
        ++plan.naive_h2d_submissions;
        if (sl.dst_twin) ++plan.naive_h2d_submissions;
        if (plan.total_payload_bytes > std::numeric_limits<uint64_t>::max() - sl.bytes) {
            throw std::overflow_error("build_coalesced_restore_plan: total_payload_bytes overflow");
        }
        plan.total_payload_bytes += sl.bytes;
    }
    std::sort(ranks.begin(), ranks.end());

    for (uint32_t r : ranks) {
        uint32_t batch_idx = 0;
        CoalescedBatch cur{r, batch_idx, 0u, {}};
        auto flush_batch = [&] {
            if (!cur.subslices.empty()) {
                plan.batches.push_back(std::move(cur));
                ++plan.coalesced_h2d_submissions;
                ++batch_idx;
                cur = CoalescedBatch{r, batch_idx, 0u, {}};
            }
        };

        for (const auto& sl : slices) {
            if (sl.rank != r || sl.bytes == 0u) continue;
            uint64_t off = 0;
            while (off < sl.bytes) {
                if (cur.total_bytes == stage_cap_bytes) flush_batch();
                const uint64_t room = stage_cap_bytes - cur.total_bytes;
                const uint64_t take = std::min(room, sl.bytes - off);
                cur.subslices.push_back(CoalescedSubSlice{
                    sl.src_offset + off,
                    cur.total_bytes,
                    sl.dst_primary + off,
                    sl.dst_twin ? (sl.dst_twin + off) : nullptr,
                    take,
                    sl.layer
                });
                cur.total_bytes += take;
                off += take;
            }
        }
        flush_batch();
    }
    return plan;
}

// Compute per-batch expected CRC32C digests from the snapshot blob (parallelized across chunks when >1 batch).
inline std::vector<uint32_t> compute_batch_crc32c(const CoalescedRestorePlan& plan,
                                                  const uint8_t* blob,
                                                  uint64_t blob_bytes,
                                                  uint32_t max_threads = 4) {
    const size_t nb = plan.batches.size();
    std::vector<uint32_t> out(nb, 0u);
    if (nb == 0u) return out;
    if (!blob) throw std::invalid_argument("compute_batch_crc32c: null blob");

    auto hash_batch = [&](size_t bi) {
        uint32_t crc = 0u;
        for (const auto& sub : plan.batches[bi].subslices) {
            if (sub.src_offset > blob_bytes || sub.bytes > blob_bytes - sub.src_offset) {
                throw std::out_of_range("compute_batch_crc32c: subslice out of bounds");
            }
            crc = crc32c_update(crc, blob + sub.src_offset, static_cast<size_t>(sub.bytes));
        }
        out[bi] = crc;
    };

    const uint32_t n_threads = std::min<uint32_t>(std::max<uint32_t>(1u, max_threads), static_cast<uint32_t>(nb));
    if (n_threads <= 1u) {
        for (size_t i = 0; i < nb; ++i) hash_batch(i);
        return out;
    }
    std::atomic<size_t> next_idx{0u};
    std::vector<std::thread> workers;
    workers.reserve(n_threads);
    for (uint32_t t = 0; t < n_threads; ++t) {
        workers.emplace_back([&] {
            for (;;) {
                const size_t bi = next_idx.fetch_add(1u, std::memory_order_relaxed);
                if (bi >= nb) break;
                hash_batch(bi);
            }
        });
    }
    for (auto& w : workers) w.join();
    return out;
}

// ---- Restore Execution, Quarantined Partial-DMA Fences, Zero-Loss Rollback & Session Epoch ABA ----
enum class RestoreStatus : uint8_t {
    Committed = 0,
    CrcMismatchRolledBack = 1,
    StaleSessionEpoch = 2,
    CancelledFenceQuarantined = 3,
    DmaFailedFenceQuarantined = 4,
    StagingBudgetExhausted = 5
};

struct QuarantinedStageBuffer {
    uint64_t fence_id = 0;
    uint64_t restore_seq = 0;
    uint64_t bytes = 0;
    bool free_failed = false;
    std::vector<uint8_t> buffer; // owned alive until DMA fence completes + free succeeds!
};

struct SessionSnapshotState {
    uint64_t session_epoch = 0;
    uint64_t committed_restore_seq = 0;
    uint64_t active_prefix_tokens = 0;
    uint32_t active_snapshot_id = 0;
};

struct RestoreResult {
    RestoreStatus status = RestoreStatus::Committed;
    uint64_t restore_seq = 0;
    uint64_t batches_transferred = 0;
    uint64_t bytes_transferred = 0;
    uint64_t quarantined_fences = 0;
};

// Stage 1 coalesced restore coordinator with:
//   - bounded staging pool & pending failed-free byte charging,
//   - pre-allocated std::list quarantine nodes (0 heap allocs on DMA failure/cancel unwind),
//   - copy-callbacks-before-mutating discipline,
//   - parallel batch CRC32C verification BEFORE session commit (zero-loss rollback on mismatch),
//   - monotonic session_epoch / restore_seq ABA guards.
class CoalescedRestoreCoordinator {
public:
    using H2dScatterFn = std::function<uint64_t(const CoalescedBatch& batch, const uint8_t* stage_ptr)>;
    using WaitFenceFn = std::function<void(uint64_t fence_id)>;
    using FreeStageFn = std::function<void(uint64_t fence_id, uint64_t bytes)>;

    explicit CoalescedRestoreCoordinator(uint64_t max_staging_bytes, size_t prealloc_quarantine_nodes = 16)
        : max_staging_bytes_(max_staging_bytes) {
        if (max_staging_bytes_ == 0u) {
            throw std::invalid_argument("CoalescedRestoreCoordinator: max_staging_bytes must be > 0");
        }
        for (size_t i = 0; i < prealloc_quarantine_nodes; ++i) {
            spare_quarantine_nodes_.emplace_back();
        }
    }

    // Advance session epoch (invalidating any in-flight restore started under an older epoch).
    uint64_t begin_new_session_epoch(uint32_t snapshot_id, uint64_t prefix_tokens) noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        ++state_.session_epoch;
        state_.active_snapshot_id = snapshot_id;
        state_.active_prefix_tokens = prefix_tokens;
        return state_.session_epoch;
    }

    SessionSnapshotState current_state() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return state_;
    }

    uint64_t pending_failed_free_bytes() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return pending_failed_free_bytes_;
    }

    size_t quarantined_count() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return quarantined_.size();
    }

    // Execute a coalesced snapshot restore under `expected_epoch`.
    // 1. Verifies staging budget (charging pending_failed_free_bytes_!).
    // 2. Verifies per-batch CRC32C in parallel BEFORE issuing ANY GPU writes -> zero-loss rollback on mismatch!
    // 3. Packs each batch into a bounded contiguous staging buffer, submits H2D+scatter, waits fence.
    //    If cancel_flag triggers or H2D/wait fails while a nonzero fence is in flight, splices the staging
    //    buffer into quarantine using a pre-allocated std::list node (0 heap allocs on unwind!).
    // 4. Commits new session metadata ONLY if session_epoch STILL matches expected_epoch (ABA guard!).
    RestoreResult execute_restore(const CoalescedRestorePlan& plan,
                                  const uint8_t* blob,
                                  uint64_t blob_bytes,
                                  const std::vector<uint32_t>& expected_batch_crcs,
                                  uint64_t expected_epoch,
                                  uint32_t target_snapshot_id,
                                  uint64_t target_prefix_tokens,
                                  H2dScatterFn h2d_scatter_fn,
                                  WaitFenceFn wait_fence_fn,
                                  const std::atomic<bool>* cancel_flag = nullptr,
                                  uint32_t crc_threads = 4) {
        // Copy callbacks up front before mutating any state.
        H2dScatterFn scatter_cb = std::move(h2d_scatter_fn);
        WaitFenceFn wait_cb = std::move(wait_fence_fn);

        RestoreResult res{};
        uint64_t restore_seq = 0;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (state_.session_epoch != expected_epoch) {
                res.status = RestoreStatus::StaleSessionEpoch;
                return res;
            }
            if (plan.stage_cap_bytes > max_staging_bytes_ ||
                pending_failed_free_bytes_ > max_staging_bytes_ - plan.stage_cap_bytes) {
                res.status = RestoreStatus::StagingBudgetExhausted;
                return res;
            }
            restore_seq = ++next_restore_seq_;
            res.restore_seq = restore_seq;
        }

        // Pre-verify parallel chunked CRC32C BEFORE touching any GPU destination buffer!
        if (expected_batch_crcs.size() != plan.batches.size()) {
            res.status = RestoreStatus::CrcMismatchRolledBack;
            return res;
        }
        const auto actual_crcs = compute_batch_crc32c(plan, blob, blob_bytes, crc_threads);
        for (size_t i = 0; i < actual_crcs.size(); ++i) {
            if (actual_crcs[i] != expected_batch_crcs[i]) {
                res.status = RestoreStatus::CrcMismatchRolledBack;
                return res;
            }
        }

        // Allocate staging buffer + guarantee at least 1 pre-allocated quarantine node BEFORE any DMA!
        std::vector<uint8_t> stage(static_cast<size_t>(plan.stage_cap_bytes));
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (spare_quarantine_nodes_.empty()) {
                spare_quarantine_nodes_.emplace_back();
            }
        }

        for (const auto& batch : plan.batches) {
            if (cancel_flag && cancel_flag->load(std::memory_order_acquire)) {
                res.status = RestoreStatus::CancelledFenceQuarantined;
                return res;
            }
            // Coalesce batch subslices contiguously into bounded staging buffer.
            for (const auto& sub : batch.subslices) {
                std::memcpy(stage.data() + sub.stage_offset, blob + sub.src_offset, static_cast<size_t>(sub.bytes));
            }

            uint64_t fence_id = 0;
            bool submit_ok = false;
            try {
                fence_id = scatter_cb ? scatter_cb(batch, stage.data()) : 0u;
                submit_ok = true;
            } catch (...) {
                submit_ok = false;
            }

            if (!submit_ok) {
                if (fence_id != 0u) {
                    quarantine_stage_noexcept(fence_id, restore_seq, std::move(stage));
                    res.quarantined_fences = 1;
                }
                res.status = RestoreStatus::DmaFailedFenceQuarantined;
                return res;
            }

            // Wait on submitted DMA fence (even if cancelled mid-batch, NEVER reuse/free stage until fenced!).
            bool wait_ok = false;
            try {
                if (wait_cb && fence_id != 0u) wait_cb(fence_id);
                wait_ok = true;
            } catch (...) {
                wait_ok = false;
            }
            if (!wait_ok) {
                quarantine_stage_noexcept(fence_id, restore_seq, std::move(stage));
                res.quarantined_fences = 1;
                res.status = (cancel_flag && cancel_flag->load(std::memory_order_acquire))
                                 ? RestoreStatus::CancelledFenceQuarantined
                                 : RestoreStatus::DmaFailedFenceQuarantined;
                return res;
            }

            ++res.batches_transferred;
            res.bytes_transferred += batch.total_bytes;

            // Check for concurrent session-epoch supersession after fence completed cleanly.
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (state_.session_epoch != expected_epoch) {
                    res.status = RestoreStatus::StaleSessionEpoch;
                    return res;
                }
            }
        }

        // Atomic commit guarded by monotonic session_epoch ABA check!
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (state_.session_epoch != expected_epoch) {
                res.status = RestoreStatus::StaleSessionEpoch;
                return res;
            }
            ++state_.session_epoch;
            state_.committed_restore_seq = restore_seq;
            state_.active_snapshot_id = target_snapshot_id;
            state_.active_prefix_tokens = target_prefix_tokens;
        }
        res.status = RestoreStatus::Committed;
        return res;
    }

    // Reclaim quarantined staging buffers once their DMA fences complete & free_fn succeeds.
    // Failed frees keep the buffer quarantined and charge `pending_failed_free_bytes_`!
    size_t try_reclaim_quarantined(WaitFenceFn wait_fn, FreeStageFn free_fn) noexcept {
        WaitFenceFn wait_cb = std::move(wait_fn);
        FreeStageFn free_cb = std::move(free_fn);

        std::list<QuarantinedStageBuffer> pending;
        {
            std::lock_guard<std::mutex> lk(mu_);
            pending.splice(pending.end(), quarantined_);
        }
        size_t freed = 0;
        std::list<QuarantinedStageBuffer> keep;
        for (auto it = pending.begin(); it != pending.end();) {
            auto next = std::next(it);
            bool ok = false;
            try {
                if (wait_cb && it->fence_id != 0u) wait_cb(it->fence_id);
                if (free_cb) free_cb(it->fence_id, it->bytes);
                ok = true;
            } catch (...) {
                ok = false;
            }
            if (ok) {
                std::lock_guard<std::mutex> lk(mu_);
                if (it->free_failed && pending_failed_free_bytes_ >= it->bytes) {
                    pending_failed_free_bytes_ -= it->bytes;
                }
                it->buffer.clear();
                it->fence_id = 0u;
                it->bytes = 0u;
                it->free_failed = false;
                spare_quarantine_nodes_.splice(spare_quarantine_nodes_.end(), pending, it);
                ++freed;
            } else {
                if (!it->free_failed) {
                    it->free_failed = true;
                    std::lock_guard<std::mutex> lk(mu_);
                    pending_failed_free_bytes_ += it->bytes;
                }
                keep.splice(keep.end(), pending, it);
            }
            it = next;
        }
        if (!keep.empty()) {
            std::lock_guard<std::mutex> lk(mu_);
            quarantined_.splice(quarantined_.end(), keep);
        }
        return freed;
    }

private:
    void quarantine_stage_noexcept(uint64_t fence_id, uint64_t restore_seq, std::vector<uint8_t>&& stage) noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        const uint64_t nbytes = static_cast<uint64_t>(stage.size());
        if (!spare_quarantine_nodes_.empty()) {
            auto it = spare_quarantine_nodes_.begin();
            it->fence_id = fence_id;
            it->restore_seq = restore_seq;
            it->bytes = nbytes;
            it->free_failed = false;
            it->buffer = std::move(stage);
            quarantined_.splice(quarantined_.end(), spare_quarantine_nodes_, it);
        }
    }

    uint64_t max_staging_bytes_ = 0;
    mutable std::mutex mu_;
    SessionSnapshotState state_{};
    uint64_t next_restore_seq_ = 0;
    uint64_t pending_failed_free_bytes_ = 0;
    std::list<QuarantinedStageBuffer> spare_quarantine_nodes_;
    std::list<QuarantinedStageBuffer> quarantined_;
};

} // namespace b70::snapshot_restore
