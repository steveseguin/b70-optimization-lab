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
//   3. Exact byte & parallel chunked CRC32C verification BEFORE any GPU H2D submission.
//   4. Operation-owned preallocated `ScatterProgressSink` + private per-op quarantine ticket:
//      - `scatter_cb` records every submitted slice fence (or `completion_unknown`) into the
//        pre-reserved `ScatterProgressSink` BEFORE throwing on a later slice — NEVER losing
//        partial-submit fences!
//      - Each `execute_restore` owns its OWN private pre-allocated `std::list` quarantine ticket
//        (never racing on a shared spare node across concurrent restores!), splicing O(1) noexcept.
//   5. Strict total staging budget enforcement:
//      - Charges ALL active + quarantined + pending-failed-free stage bytes against
//        `max_staging_bytes_` BEFORE stage allocation (`StagingBudgetExhausted` on overcommit for
//        BOTH sequential quarantined + new AND concurrent restores!).
//      - Releases budget ONLY after proven `wait_cb` on every fence AND proven `free_cb`!
//   6. Final-wait cancel & live destination protection:
//      - Re-checks `cancel_flag`, `session_epoch`, and active `LiveReadLease` count AFTER the
//        final `wait_cb` right BEFORE atomic commit!
//      - Writes land in isolated shadow destinations; `commit_publish_fn` runs ONLY when uncancelled,
//        epoch-current, and zero live readers hold leases — so cancelled/stale/failed restores NEVER
//        corrupt live destination bytes!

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
    uint8_t* dst_primary = nullptr; // isolated shadow destination primary buffer
    uint8_t* dst_twin = nullptr;    // optional isolated shadow mirrored SWA twin destination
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

inline CoalescedRestorePlan build_coalesced_restore_plan(const std::vector<RestoreSlice>& slices,
                                                         uint64_t blob_bytes,
                                                         uint64_t stage_cap_bytes) {
    if (stage_cap_bytes == 0u) {
        throw std::invalid_argument("build_coalesced_restore_plan: stage_cap_bytes must be > 0");
    }
    CoalescedRestorePlan plan{};
    plan.stage_cap_bytes = stage_cap_bytes;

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

// Operation-owned preallocated fence/progress sink passed into H2dScatterFn so partial slice
// submissions are recorded BEFORE a subsequent slice can throw (#588 hole a), AND explicit
// synchronous completion is distinguished from async/unknown work (#588 Wave BV)!
struct ScatterProgressSink {
    std::vector<uint64_t> submitted_fences; // pre-reserved BEFORE scatter_cb runs!
    bool any_submitted = false;
    bool completion_unknown = false;
    bool sync_completed = false; // set ONLY when scatter_cb completed synchronously with 0 async fences

    void reset_keep_capacity() noexcept {
        submitted_fences.clear();
        any_submitted = false;
        completion_unknown = false;
        sync_completed = false;
    }

    void record_submitted_fence(uint64_t fence_id) noexcept {
        any_submitted = true;
        sync_completed = false;
        if (fence_id != 0u && submitted_fences.size() < submitted_fences.capacity()) {
            submitted_fences.push_back(fence_id);
        } else {
            completion_unknown = true;
        }
    }

    void mark_unknown_submission() noexcept {
        any_submitted = true;
        sync_completed = false;
        completion_unknown = true;
    }

    void mark_sync_completed() noexcept {
        if (submitted_fences.empty() && !completion_unknown) {
            sync_completed = true;
        }
    }

    bool has_pending_work() const noexcept {
        return any_submitted || completion_unknown || !submitted_fences.empty();
    }

    bool has_async_or_unknown() const noexcept {
        return !submitted_fences.empty() || completion_unknown || !sync_completed;
    }
};

enum class RestoreStatus : uint8_t {
    Committed = 0,
    CrcMismatchRolledBack = 1,
    StaleSessionEpoch = 2,
    CancelledRolledBack = 3,
    CancelledFenceQuarantined = 4,
    DmaFailedFenceQuarantined = 5,
    StagingBudgetExhausted = 6,
    LiveDestinationBusy = 7,
    InvalidPublishCallback = 8,
    PublishFailedRolledBack = 9
};

struct QuarantinedStageBuffer {
    std::vector<uint64_t> fences; // all unwaited nonzero fences submitted from this stage buffer
    bool completion_unknown = false;
    uint64_t restore_seq = 0;
    uint64_t bytes = 0;
    bool free_failed = false;
    std::vector<uint8_t> buffer; // owned alive until ALL fences complete AND free succeeds!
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

class CoalescedRestoreCoordinator {
public:
    using H2dScatterFn = std::function<uint64_t(const CoalescedBatch& batch,
                                                const uint8_t* stage_ptr,
                                                ScatterProgressSink& progress)>;
    using WaitFenceFn = std::function<void(uint64_t fence_id)>;
    using FreeStageFn = std::function<void(uint64_t fence_id, uint64_t bytes)>;
    // Required atomic shadow->live publish callback: returns true on atomic commit, false or throw
    // on failure (with no partial swap — coordinator rolls back metadata cleanly!).
    using PublishCommitFn = std::function<bool()>;

    // Move-only RAII lease protecting live destination buffers from atomic commit-swap while
    // any active reader is inspecting the current live snapshot!
    class LiveReadLease {
    public:
        LiveReadLease() = default;
        LiveReadLease(const LiveReadLease&) = delete;
        LiveReadLease& operator=(const LiveReadLease&) = delete;
        LiveReadLease(LiveReadLease&& o) noexcept : owner_(o.owner_), epoch_(o.epoch_) {
            o.owner_ = nullptr;
            o.epoch_ = 0u;
        }
        LiveReadLease& operator=(LiveReadLease&& o) noexcept {
            if (this != &o) {
                release();
                owner_ = o.owner_;
                epoch_ = o.epoch_;
                o.owner_ = nullptr;
                o.epoch_ = 0u;
            }
            return *this;
        }
        ~LiveReadLease() { release(); }

        bool valid() const noexcept { return owner_ != nullptr; }
        uint64_t session_epoch() const noexcept { return epoch_; }
        void release() noexcept {
            if (owner_) {
                owner_->release_live_read_lease_noexcept();
                owner_ = nullptr;
                epoch_ = 0u;
            }
        }

    private:
        friend class CoalescedRestoreCoordinator;
        LiveReadLease(CoalescedRestoreCoordinator* owner, uint64_t ep) noexcept
            : owner_(owner), epoch_(ep) {}
        CoalescedRestoreCoordinator* owner_ = nullptr;
        uint64_t epoch_ = 0u;
    };

    explicit CoalescedRestoreCoordinator(uint64_t max_staging_bytes)
        : max_staging_bytes_(max_staging_bytes) {
        if (max_staging_bytes_ == 0u) {
            throw std::invalid_argument("CoalescedRestoreCoordinator: max_staging_bytes must be > 0");
        }
    }

    LiveReadLease acquire_live_read_lease() noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        ++live_read_leases_;
        return LiveReadLease(this, state_.session_epoch);
    }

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

    uint64_t active_staged_bytes() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return active_staged_bytes_;
    }

    uint64_t quarantined_stage_bytes() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return quarantined_stage_bytes_;
    }

    uint64_t charged_staging_bytes() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return active_staged_bytes_ + quarantined_stage_bytes_;
    }

    uint64_t pending_failed_free_bytes() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return pending_failed_free_bytes_;
    }

    size_t quarantined_count() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return quarantined_.size();
    }

    // Execute a coalesced snapshot restore under `expected_epoch`:
    //   1. Charges `plan.stage_cap_bytes` against `max_staging_bytes_` (counting active +
    //      quarantined + pending-failed-free bytes!) BEFORE allocating `stage`.
    //   2. Pre-verifies parallel chunked CRC32C BEFORE touching any GPU destination buffer.
    //   3. Allocates `stage`, a PRIVATE per-op `std::list` quarantine ticket (never shared!),
    //      and a pre-reserved `ScatterProgressSink` BEFORE any DMA submission.
    //   4. On partial-submit throw OR wait failure, quarantines `stage` fail-closed via the
    //      private ticket (0 heap allocs), transferring budget from active -> quarantined so
    //      quarantined bytes remain charged until proven wait + free!
    //   5. AFTER the final `wait_cb`, re-checks `cancel_flag`, `session_epoch`, and
    //      `live_read_leases_ == 0` right BEFORE calling `commit_publish_fn` & advancing epoch!
    RestoreResult execute_restore(const CoalescedRestorePlan& plan,
                                  const uint8_t* blob,
                                  uint64_t blob_bytes,
                                  const std::vector<uint32_t>& expected_batch_crcs,
                                  uint64_t expected_epoch,
                                  uint32_t target_snapshot_id,
                                  uint64_t target_prefix_tokens,
                                  H2dScatterFn h2d_scatter_fn,
                                  WaitFenceFn wait_fence_fn,
                                  PublishCommitFn commit_publish_fn,
                                  const std::atomic<bool>* cancel_flag = nullptr,
                                  uint32_t crc_threads = 4) {
        H2dScatterFn scatter_cb = std::move(h2d_scatter_fn);
        WaitFenceFn wait_cb = std::move(wait_fence_fn);
        PublishCommitFn publish_cb = std::move(commit_publish_fn);

        RestoreResult res{};
        // Hole (b) fix (#588 Wave BV): REQUIRE non-null atomic commit_publish_fn up front so
        // metadata can NEVER be committed without publishing isolated shadow destinations!
        if (!publish_cb) {
            res.status = RestoreStatus::InvalidPublishCallback;
            return res;
        }
        uint64_t restore_seq = 0;

        // RAII guard releasing active_staged_bytes_ on ANY return or exception unless transferred to quarantine!
        struct ActiveBudgetGuard {
            CoalescedRestoreCoordinator* self = nullptr;
            uint64_t bytes = 0;
            bool released = true;
            void arm(CoalescedRestoreCoordinator* s, uint64_t b) noexcept {
                self = s;
                bytes = b;
                released = false;
            }
            void mark_transferred() noexcept { released = true; }
            ~ActiveBudgetGuard() {
                if (!released && self) {
                    std::lock_guard<std::mutex> lk(self->mu_);
                    if (self->active_staged_bytes_ >= bytes) self->active_staged_bytes_ -= bytes;
                }
            }
        } budget_guard;

        {
            std::lock_guard<std::mutex> lk(mu_);
            if (state_.session_epoch != expected_epoch) {
                res.status = RestoreStatus::StaleSessionEpoch;
                return res;
            }
            const uint64_t currently_charged = active_staged_bytes_ + quarantined_stage_bytes_;
            if (plan.stage_cap_bytes > max_staging_bytes_ ||
                currently_charged > max_staging_bytes_ - plan.stage_cap_bytes) {
                res.status = RestoreStatus::StagingBudgetExhausted;
                return res;
            }
            active_staged_bytes_ += plan.stage_cap_bytes;
            budget_guard.arm(this, plan.stage_cap_bytes);
            restore_seq = ++next_restore_seq_;
            res.restore_seq = restore_seq;
        }

        // Pre-verify parallel chunked CRC32C BEFORE allocating stage or issuing ANY GPU write!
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

        // Pre-allocate: (1) bounded staging buffer, (2) PRIVATE per-op quarantine std::list node,
        // and (3) pre-reserved ScatterProgressSink BEFORE any DMA begins!
        size_t max_subslices = 2u;
        for (const auto& b : plan.batches) {
            if (b.subslices.size() + 2u > max_subslices) max_subslices = b.subslices.size() + 2u;
        }
        std::vector<uint8_t> stage(static_cast<size_t>(plan.stage_cap_bytes));
        std::list<QuarantinedStageBuffer> private_ticket(1);
        ScatterProgressSink progress;
        progress.submitted_fences.reserve(max_subslices);

        auto quarantine_private_noexcept = [&](bool unknown_flag) noexcept {
            budget_guard.mark_transferred();
            quarantine_stage_private_noexcept(
                private_ticket, std::move(progress.submitted_fences),
                unknown_flag || progress.completion_unknown,
                restore_seq, plan.stage_cap_bytes, std::move(stage));
            res.quarantined_fences = 1u;
        };

        for (const auto& batch : plan.batches) {
            if (cancel_flag && cancel_flag->load(std::memory_order_acquire)) {
                res.status = RestoreStatus::CancelledRolledBack;
                return res;
            }
            for (const auto& sub : batch.subslices) {
                std::memcpy(stage.data() + sub.stage_offset, blob + sub.src_offset, static_cast<size_t>(sub.bytes));
            }

            progress.reset_keep_capacity();
            uint64_t ret_fence = 0u;
            bool submit_ok = false;
            try {
                ret_fence = scatter_cb ? scatter_cb(batch, stage.data(), progress) : 0u;
                submit_ok = true;
            } catch (...) {
                submit_ok = false;
            }

            if (!submit_ok) {
                // Hole (a) fix: if ANY earlier slice submitted a fence OR marked unknown before throw,
                // quarantine `stage` fail-closed via private_ticket (0 heap allocs)!
                if (progress.has_pending_work() || ret_fence != 0u) {
                    if (ret_fence != 0u) progress.record_submitted_fence(ret_fence);
                    quarantine_private_noexcept(/*unknown_flag=*/true);
                }
                res.status = RestoreStatus::DmaFailedFenceQuarantined;
                return res;
            }

            // Collect returned fence into progress (if distinct from already-recorded fences).
            if (ret_fence != 0u) {
                bool dup = false;
                for (uint64_t f : progress.submitted_fences) {
                    if (f == ret_fence) { dup = true; break; }
                }
                if (!dup) progress.record_submitted_fence(ret_fence);
            }

            // Hole (a) fix (#588 Wave BV): distinguish explicit sync completion (`sync_completed == true`
            // with 0 fences and `!completion_unknown`) from async/unknown work!
            // If ANY async fence or completion_unknown exists (or sync_completed was not proven),
            // REQUIRE a non-null wait_cb — blank wait_cb FAILS CLOSED and quarantines stage!
            bool wait_ok = false;
            size_t waited_idx = 0;
            if (!progress.has_async_or_unknown()) {
                wait_ok = true; // explicit synchronous completion with zero async fences
            } else if (!wait_cb) {
                wait_ok = false; // blank wait_cb with async/unknown fence -> MUST fail closed & quarantine!
            } else {
                wait_ok = true;
                try {
                    for (; waited_idx < progress.submitted_fences.size(); ++waited_idx) {
                        wait_cb(progress.submitted_fences[waited_idx]);
                    }
                    if (progress.completion_unknown || progress.submitted_fences.empty()) {
                        wait_cb(0u);
                    }
                } catch (...) {
                    wait_ok = false;
                }
            }

            if (!wait_ok) {
                // Erase already-completed fences in place (noexcept, 0 allocs) and quarantine remaining!
                if (waited_idx > 0u) {
                    progress.submitted_fences.erase(
                        progress.submitted_fences.begin(),
                        progress.submitted_fences.begin() + static_cast<std::ptrdiff_t>(waited_idx));
                }
                quarantine_private_noexcept(/*unknown_flag=*/true);
                res.status = (cancel_flag && cancel_flag->load(std::memory_order_acquire))
                                 ? RestoreStatus::CancelledFenceQuarantined
                                 : RestoreStatus::DmaFailedFenceQuarantined;
                return res;
            }

            ++res.batches_transferred;
            res.bytes_transferred += batch.total_bytes;

            // Hole (c) fix: check cancel AND session_epoch AFTER every wait (including the final batch wait)!
            if (cancel_flag && cancel_flag->load(std::memory_order_acquire)) {
                res.status = RestoreStatus::CancelledRolledBack;
                return res;
            }
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (state_.session_epoch != expected_epoch) {
                    res.status = RestoreStatus::StaleSessionEpoch;
                    return res;
                }
            }
        }

        // Atomic post-final-wait commit gate: re-verify cancel_flag, session_epoch, AND live_read_leases_ == 0
        // BEFORE publishing shadow destinations to live!
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (cancel_flag && cancel_flag->load(std::memory_order_acquire)) {
                res.status = RestoreStatus::CancelledRolledBack;
                return res;
            }
            if (state_.session_epoch != expected_epoch) {
                res.status = RestoreStatus::StaleSessionEpoch;
                return res;
            }
            if (live_read_leases_ > 0u) {
                res.status = RestoreStatus::LiveDestinationBusy;
                return res;
            }
            bool publish_ok = false;
            try {
                publish_ok = publish_cb();
            } catch (...) {
                publish_ok = false;
            }
            if (!publish_ok) {
                res.status = RestoreStatus::PublishFailedRolledBack;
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

    // Reclaim quarantined staging buffers ONLY after BOTH proven wait_cb on every pending fence
    // AND proven free_cb succeed! Blank wait_cb FAILS CLOSED whenever fences/completion_unknown exist!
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
            const bool needs_wait = it->completion_unknown || !it->fences.empty();
            bool wait_ok = !needs_wait;
            if (needs_wait && wait_cb) {
                wait_ok = true;
                try {
                    for (uint64_t fid : it->fences) {
                        if (fid != 0u) wait_cb(fid);
                    }
                    if (it->completion_unknown || it->fences.empty()) {
                        wait_cb(0u);
                    }
                } catch (...) {
                    wait_ok = false;
                }
            }
            if (!wait_ok) {
                keep.splice(keep.end(), pending, it);
                it = next;
                continue;
            }

            // All fences proven complete -> attempt stage free!
            bool free_ok = true;
            const uint64_t primary_fid = it->fences.empty() ? 0u : it->fences.front();
            try {
                if (free_cb) free_cb(primary_fid, it->bytes);
            } catch (...) {
                free_ok = false;
            }
            if (free_ok) {
                std::lock_guard<std::mutex> lk(mu_);
                if (quarantined_stage_bytes_ >= it->bytes) quarantined_stage_bytes_ -= it->bytes;
                if (it->free_failed && pending_failed_free_bytes_ >= it->bytes) {
                    pending_failed_free_bytes_ -= it->bytes;
                }
                pending.erase(it);
                ++freed;
            } else {
                // Fence drained, free failed: keep quarantined & charge pending_failed_free_bytes_!
                it->fences.clear();
                it->completion_unknown = false;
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
    void release_live_read_lease_noexcept() noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        if (live_read_leases_ > 0u) --live_read_leases_;
    }

    // Strictly O(1) noexcept splice using this operation's PRIVATE pre-allocated ticket!
    // Atomically moves `charged_bytes` from `active_staged_bytes_` -> `quarantined_stage_bytes_`!
    void quarantine_stage_private_noexcept(std::list<QuarantinedStageBuffer>& private_ticket,
                                           std::vector<uint64_t>&& fences,
                                           bool completion_unknown,
                                           uint64_t restore_seq,
                                           uint64_t charged_bytes,
                                           std::vector<uint8_t>&& stage) noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        if (active_staged_bytes_ >= charged_bytes) active_staged_bytes_ -= charged_bytes;
        quarantined_stage_bytes_ += charged_bytes;
        auto it = private_ticket.begin();
        it->fences = std::move(fences);
        it->completion_unknown = completion_unknown;
        it->restore_seq = restore_seq;
        it->bytes = charged_bytes;
        it->free_failed = false;
        it->buffer = std::move(stage);
        quarantined_.splice(quarantined_.end(), private_ticket, it);
    }

    uint64_t max_staging_bytes_ = 0;
    mutable std::mutex mu_;
    SessionSnapshotState state_{};
    uint64_t next_restore_seq_ = 0;
    uint64_t active_staged_bytes_ = 0;
    uint64_t quarantined_stage_bytes_ = 0;
    uint64_t pending_failed_free_bytes_ = 0;
    uint64_t live_read_leases_ = 0;
    std::list<QuarantinedStageBuffer> quarantined_;
};

} // namespace b70::snapshot_restore
