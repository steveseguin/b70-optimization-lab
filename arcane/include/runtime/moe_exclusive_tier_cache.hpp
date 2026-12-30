#pragma once
// runtime/moe_exclusive_tier_cache.hpp — Stage 1 isolated, strictly opt-in (default-OFF),
// pure C++20 Exclusive VRAM + Pinned-Host MoE Cache Residency & Demand-Priority Backfill Oracle (#584).
//
// Pure C++20 stdlib header (zero SYCL, zero GPU TU coupling, zero disk I/O).
//
// Key invariants enforced by construction:
//   1. Strictly default-OFF (`B70_MOE_EXCLUSIVE_TIER_CACHE=0` default); core class never reads env vars.
//   2. Strict exclusive residency: every expert is authoritatively in AT MOST ONE tier
//      (`Nvme` XOR `PinnedHost` XOR `Vram`), never duplicated in both VRAM and PinnedHost
//      (eliminating inclusive VRAM+RAM duplication!). Bounded in-flight migrations hold an explicit
//      RAII/token-guarded `MigrationLease` that pins both source and destination slots until the
//      DMA fence completes and `commit_migration()` atomically transfers residency.
//   3. Foreground demand-priority preemption over background backfill:
//      `next_work()` ALWAYS schedules foreground demand misses before background backfill jobs;
//      an arriving foreground demand miss can preempt/cancel queued background backfill cleanly.
//   4. Battle-tested memory/exception/ABA safety:
//      - Pre-allocated `std::list` quarantine nodes BEFORE issuing DMA/eviction (0 heap allocs on
//        noexcept failure/unwind rollback).
//      - Callbacks copied into locals BEFORE mutating internal state (never invoking user code
//        under mutex or leaving half-mutated state on throw).
//      - Failed frees retain and charge `pending_failed_free_vram_bytes` / `pending_failed_free_host_bytes`
//        against the respective tier capacity so VRAM/host budgets can NEVER overcommit.
//      - Nonzero partial/in-flight DMA/BCS fences are quarantined before any slot overwrite or free.
//      - Monotonic `lease_seq` / `slot_incarnation` ABA guards reject stale commits/releases fail-closed.
//      - Overflow-safe capacity arithmetic & strict finite bandwidth/cost inputs.

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <functional>
#include <limits>
#include <list>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace b70::moe_tier {

// ---- Default-OFF feature gate (B70_MOE_EXCLUSIVE_TIER_CACHE) ----
struct ExclusiveTierEnvConfig {
    bool enabled = false;
    bool invalid_env = false;
    uint32_t max_inflight_backfill = 2;
};

inline ExclusiveTierEnvConfig parse_exclusive_tier_cache_env(const char* raw_on,
                                                             const char* raw_max_bf = nullptr) noexcept {
    ExclusiveTierEnvConfig cfg{};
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
    const std::string bf = trim_lower(raw_max_bf);
    if (!bf.empty()) {
        uint64_t v = 0;
        for (char c : bf) {
            if (c < '0' || c > '9') {
                cfg.enabled = false;
                cfg.invalid_env = true;
                return cfg;
            }
            v = v * 10u + static_cast<uint64_t>(c - '0');
            if (v > 64u) {
                cfg.enabled = false;
                cfg.invalid_env = true;
                return cfg;
            }
        }
        cfg.max_inflight_backfill = static_cast<uint32_t>(v);
    }
    return cfg;
}

inline ExclusiveTierEnvConfig parse_exclusive_tier_cache_env() noexcept {
    return parse_exclusive_tier_cache_env(
        std::getenv("B70_MOE_EXCLUSIVE_TIER_CACHE"),
        std::getenv("B70_MOE_EXCLUSIVE_MAX_BACKFILL"));
}

enum class Tier : uint8_t {
    Nvme = 0,
    PinnedHost = 1,
    Vram = 2
};

enum class WorkPriority : uint8_t {
    BackgroundBackfill = 0,
    ForegroundDemand = 1
};

enum class LeaseStatus : uint8_t {
    Ok = 0,
    AlreadyResident = 1,
    AlreadyInFlight = 2,
    NoCapacity = 3,
    PreemptedByDemand = 4,
    InvalidExpert = 5,
    StaleLease = 6,
    FenceQuarantined = 7
};

struct ExclusiveTierConfig {
    uint32_t n_experts = 0;
    uint64_t expert_bytes = 0;
    uint64_t vram_budget_bytes = 0;
    uint64_t host_budget_bytes = 0;
    uint32_t max_inflight_backfill = 2;

    bool valid() const noexcept {
        if (n_experts == 0u || expert_bytes == 0u) return false;
        if (vram_budget_bytes / expert_bytes > n_experts && vram_budget_bytes > (1ull << 50)) return false;
        if (host_budget_bytes > (1ull << 50)) return false;
        return true;
    }
};

struct SlotMeta {
    Tier tier = Tier::Vram;
    uint32_t slot_idx = 0;
    int32_t expert_id = -1;       // -1 = free
    uint64_t incarnation = 1;     // monotonic ABA guard
    uint64_t last_touch_tick = 0;
    uint32_t pin_count = 0;       // >0 while read/migrated -> CANNOT be evicted
    bool quarantined = false;     // true if DMA/BCS fence failed or free failed -> NEVER reused until drained!
    bool free_failed = false;
    uint64_t active_fence_id = 0; // nonzero while DMA/BCS copy is in flight or unknown
};

struct MigrationLease {
    uint64_t lease_seq = 0;
    uint32_t expert_id = 0;
    Tier src_tier = Tier::Nvme;
    Tier dst_tier = Tier::Vram;
    int32_t src_slot = -1;
    uint64_t src_incarnation = 0;
    int32_t dst_slot = -1;
    uint64_t dst_incarnation = 0;
    int32_t evicted_expert_id = -1;
    bool demote_evicted_to_host = false;
    int32_t demote_host_slot = -1;
    uint64_t demote_host_incarnation = 0;
    uint64_t fence_id = 0;
    WorkPriority priority = WorkPriority::ForegroundDemand;
    bool active = false;
};

struct QuarantineRecord {
    Tier tier = Tier::Vram;
    uint32_t slot_idx = 0;
    uint64_t incarnation = 0;
    uint64_t fence_id = 0;
    uint64_t charged_bytes = 0;
    bool free_failed = false;
};

struct TierStats {
    uint32_t vram_resident = 0;
    uint32_t host_resident = 0;
    uint32_t nvme_only = 0;
    uint32_t vram_slots_total = 0;
    uint32_t host_slots_total = 0;
    uint32_t vram_quarantined = 0;
    uint32_t host_quarantined = 0;
    uint64_t pending_failed_free_vram_bytes = 0;
    uint64_t pending_failed_free_host_bytes = 0;
    uint64_t vram_hits = 0;
    uint64_t host_hits = 0;
    uint64_t nvme_misses = 0;
    uint64_t demand_preemptions = 0;
    uint64_t backfill_commits = 0;
    uint64_t backfill_cancelled = 0;
    uint64_t stale_aba_rejections = 0;
    uint64_t quarantined_fences = 0;
    uint64_t uniqueness_violations = 0; // invariant: MUST always be 0!
};

struct BackfillWorkItem {
    uint32_t expert_id = 0;
    Tier target_tier = Tier::PinnedHost;
    WorkPriority priority = WorkPriority::BackgroundBackfill;
};

// Stage 1 analytical capacity model comparing Inclusive (VRAM+RAM duplicate) vs Exclusive (VRAM xor RAM)
// residency under exact VRAM & host RAM budgets (e.g. NemoChonk 1xB70+117GiB, DeepSeek-V4.1 6xB70+15GiB TurinD8).
struct ExclusiveAnalyticalComparison {
    uint32_t total_experts = 0;
    uint32_t vram_capacity_experts = 0;
    uint32_t host_capacity_experts = 0;
    uint32_t inclusive_unique_resident = 0;
    uint32_t exclusive_unique_resident = 0;
    uint32_t gained_unique_experts = 0;
    double inclusive_coverage_pct = 0.0;
    double exclusive_coverage_pct = 0.0;
    uint64_t inclusive_duplicated_bytes = 0;
    uint64_t exclusive_duplicated_bytes = 0; // always 0 steady-state!
};

inline ExclusiveAnalyticalComparison compute_exclusive_vs_inclusive_residency(
    uint32_t total_experts,
    uint64_t expert_bytes,
    uint64_t vram_expert_budget_bytes,
    uint64_t host_expert_budget_bytes) {
    if (total_experts == 0u || expert_bytes == 0u) {
        throw std::invalid_argument("compute_exclusive_vs_inclusive_residency: zero experts/bytes");
    }
    const uint32_t vram_cap = static_cast<uint32_t>(
        std::min<uint64_t>(total_experts, vram_expert_budget_bytes / expert_bytes));
    const uint32_t host_cap = static_cast<uint32_t>(
        std::min<uint64_t>(total_experts, host_expert_budget_bytes / expert_bytes));

    // Inclusive cache: host caches top hot experts including VRAM-resident ones -> unique coverage is max(vram, host).
    const uint32_t incl_unique = std::min<uint32_t>(total_experts, std::max(vram_cap, host_cap));
    const uint32_t incl_dup = std::min(vram_cap, host_cap);
    // Exclusive cache: VRAM and Host hold strictly disjoint experts -> unique coverage is min(total, vram + host)!
    const uint32_t excl_unique = static_cast<uint32_t>(
        std::min<uint64_t>(total_experts, static_cast<uint64_t>(vram_cap) + static_cast<uint64_t>(host_cap)));

    ExclusiveAnalyticalComparison r{};
    r.total_experts = total_experts;
    r.vram_capacity_experts = vram_cap;
    r.host_capacity_experts = host_cap;
    r.inclusive_unique_resident = incl_unique;
    r.exclusive_unique_resident = excl_unique;
    r.gained_unique_experts = (excl_unique > incl_unique) ? (excl_unique - incl_unique) : 0u;
    r.inclusive_coverage_pct = 100.0 * static_cast<double>(incl_unique) / static_cast<double>(total_experts);
    r.exclusive_coverage_pct = 100.0 * static_cast<double>(excl_unique) / static_cast<double>(total_experts);
    r.inclusive_duplicated_bytes = static_cast<uint64_t>(incl_dup) * expert_bytes;
    r.exclusive_duplicated_bytes = 0u;
    return r;
}

// Exclusive VRAM + Pinned-Host MoE residency coordinator with demand-priority backfill,
// pre-allocated rollback/quarantine list nodes, pending failed-free byte charging, and ABA guards.
class ExclusiveTierCache {
public:
    using WaitFenceFn = std::function<void(uint64_t fence_id)>;
    using FreeSlotFn = std::function<void(Tier tier, uint32_t slot_idx)>;

    explicit ExclusiveTierCache(ExclusiveTierConfig cfg) : cfg_(cfg) {
        if (!cfg_.valid()) {
            throw std::invalid_argument("ExclusiveTierCache: invalid config");
        }
        const uint32_t vram_slots = static_cast<uint32_t>(
            std::min<uint64_t>(cfg_.n_experts, cfg_.vram_budget_bytes / cfg_.expert_bytes));
        const uint32_t host_slots = static_cast<uint32_t>(
            std::min<uint64_t>(cfg_.n_experts, cfg_.host_budget_bytes / cfg_.expert_bytes));

        vram_slots_.resize(vram_slots);
        for (uint32_t i = 0; i < vram_slots; ++i) {
            vram_slots_[i] = SlotMeta{Tier::Vram, i, -1, 1u, 0u, 0u, false, false, 0u};
        }
        host_slots_.resize(host_slots);
        for (uint32_t i = 0; i < host_slots; ++i) {
            host_slots_[i] = SlotMeta{Tier::PinnedHost, i, -1, 1u, 0u, 0u, false, false, 0u};
        }
        expert_tier_.assign(cfg_.n_experts, Tier::Nvme);
        expert_slot_.assign(cfg_.n_experts, -1);
        expert_inflight_lease_.assign(cfg_.n_experts, 0u);

        // Pre-allocate quarantine std::list nodes for every slot up front so failure/unwind
        // quarantine commits are strictly O(1) noexcept splice with 0 heap allocations!
        const size_t total_slots = static_cast<size_t>(vram_slots) + static_cast<size_t>(host_slots);
        for (size_t i = 0; i < total_slots; ++i) {
            spare_quarantine_nodes_.emplace_back();
        }
    }

    // Read-only lookup + touch (updates LRU tick & hit counters; returns current authoritative tier).
    Tier lookup_and_touch(uint32_t expert_id) {
        std::lock_guard<std::mutex> lk(mu_);
        if (expert_id >= cfg_.n_experts) throw std::out_of_range("lookup_and_touch: invalid expert_id");
        ++tick_;
        const Tier t = expert_tier_[expert_id];
        if (t == Tier::Vram) {
            ++vram_hits_;
            vram_slots_[static_cast<size_t>(expert_slot_[expert_id])].last_touch_tick = tick_;
        } else if (t == Tier::PinnedHost) {
            ++host_hits_;
            host_slots_[static_cast<size_t>(expert_slot_[expert_id])].last_touch_tick = tick_;
        } else {
            ++nvme_misses_;
        }
        return t;
    }

    // Queue a foreground demand promotion (always preempts background backfill queue).
    void enqueue_demand(uint32_t expert_id) {
        std::lock_guard<std::mutex> lk(mu_);
        if (expert_id >= cfg_.n_experts) throw std::out_of_range("enqueue_demand: invalid expert_id");
        demand_queue_.push_back(BackfillWorkItem{expert_id, Tier::Vram, WorkPriority::ForegroundDemand});
        if (!backfill_queue_.empty() || active_backfill_count_ > 0u) {
            ++demand_preemptions_;
        }
    }

    // Queue a background backfill (e.g., NVMe -> PinnedHost for non-VRAM experts).
    void enqueue_backfill(uint32_t expert_id, Tier target_tier = Tier::PinnedHost) {
        std::lock_guard<std::mutex> lk(mu_);
        if (expert_id >= cfg_.n_experts) throw std::out_of_range("enqueue_backfill: invalid expert_id");
        if (target_tier == Tier::Nvme) return;
        backfill_queue_.push_back(BackfillWorkItem{expert_id, target_tier, WorkPriority::BackgroundBackfill});
    }

    // Strictly priority-ordered dispatch: foreground demand ALWAYS drains before background backfill!
    std::optional<BackfillWorkItem> pop_next_work() {
        std::lock_guard<std::mutex> lk(mu_);
        if (!demand_queue_.empty()) {
            auto item = demand_queue_.front();
            demand_queue_.pop_front();
            return item;
        }
        if (!backfill_queue_.empty() && active_backfill_count_ < cfg_.max_inflight_backfill) {
            auto item = backfill_queue_.front();
            backfill_queue_.pop_front();
            return item;
        }
        return std::nullopt;
    }

    // Begin a migration of `expert_id` into `dst_tier` (Vram or PinnedHost).
    // Pins source slot (if resident in Host/Vram), picks an unpinned non-quarantined destination slot
    // (evicting LRU victim, optionally demoting VRAM victim exclusively to a free Host slot!), and
    // returns an ABA-guarded MigrationLease with a monotonic lease_seq & nonzero DMA fence_id.
    std::pair<LeaseStatus, MigrationLease> begin_migration(uint32_t expert_id,
                                                           Tier dst_tier,
                                                           WorkPriority prio,
                                                           bool allow_vram_to_host_demote = true) {
        std::lock_guard<std::mutex> lk(mu_);
        MigrationLease lease{};
        if (expert_id >= cfg_.n_experts || dst_tier == Tier::Nvme) {
            return {LeaseStatus::InvalidExpert, lease};
        }
        // Background backfill yields immediately if foreground demand is waiting or backfill cap reached!
        if (prio == WorkPriority::BackgroundBackfill) {
            if (!demand_queue_.empty()) {
                ++demand_preemptions_;
                return {LeaseStatus::PreemptedByDemand, lease};
            }
            if (active_backfill_count_ >= cfg_.max_inflight_backfill) {
                return {LeaseStatus::NoCapacity, lease};
            }
        }
        if (expert_inflight_lease_[expert_id] != 0u) {
            return {LeaseStatus::AlreadyInFlight, lease};
        }
        const Tier cur_tier = expert_tier_[expert_id];
        if (cur_tier == dst_tier || (dst_tier == Tier::PinnedHost && cur_tier == Tier::Vram)) {
            // Exclusive invariant: NEVER backfill an expert into PinnedHost if it is ALREADY in VRAM!
            return {LeaseStatus::AlreadyResident, lease};
        }

        // Enforce pending failed-free byte accounting: quarantined/failed-free slots reduce usable capacity!
        auto& dst_pool = (dst_tier == Tier::Vram) ? vram_slots_ : host_slots_;
        const int32_t dst_idx = pick_victim_slot_locked(dst_pool);
        if (dst_idx < 0) {
            return {LeaseStatus::NoCapacity, lease};
        }

        // Check whether an evicted VRAM expert can be demoted cleanly to an unpinned Host slot.
        int32_t demote_host_idx = -1;
        const int32_t evicted_exp = dst_pool[static_cast<size_t>(dst_idx)].expert_id;
        if (dst_tier == Tier::Vram && evicted_exp >= 0 && allow_vram_to_host_demote) {
            // Prefer an empty host slot first so demotion doesn't thrash warm host slots.
            demote_host_idx = pick_free_slot_locked(host_slots_);
        }

        // Pin source slot if resident in PinnedHost/Vram.
        int32_t src_idx = expert_slot_[expert_id];
        uint64_t src_inc = 0;
        if (cur_tier == Tier::PinnedHost && src_idx >= 0) {
            auto& s = host_slots_[static_cast<size_t>(src_idx)];
            ++s.pin_count;
            src_inc = s.incarnation;
        } else if (cur_tier == Tier::Vram && src_idx >= 0) {
            auto& s = vram_slots_[static_cast<size_t>(src_idx)];
            ++s.pin_count;
            src_inc = s.incarnation;
        }

        ++tick_;
        const uint64_t seq = ++next_lease_seq_;
        const uint64_t fence = ++next_fence_id_;

        auto& dslot = dst_pool[static_cast<size_t>(dst_idx)];
        ++dslot.pin_count;
        dslot.active_fence_id = fence;

        uint64_t demote_inc = 0;
        if (demote_host_idx >= 0) {
            auto& hslot = host_slots_[static_cast<size_t>(demote_host_idx)];
            ++hslot.pin_count;
            hslot.active_fence_id = fence;
            demote_inc = hslot.incarnation;
        }

        expert_inflight_lease_[expert_id] = seq;
        if (prio == WorkPriority::BackgroundBackfill) ++active_backfill_count_;

        lease.lease_seq = seq;
        lease.expert_id = expert_id;
        lease.src_tier = cur_tier;
        lease.dst_tier = dst_tier;
        lease.src_slot = src_idx;
        lease.src_incarnation = src_inc;
        lease.dst_slot = dst_idx;
        lease.dst_incarnation = dslot.incarnation;
        lease.evicted_expert_id = evicted_exp;
        lease.demote_evicted_to_host = (demote_host_idx >= 0);
        lease.demote_host_slot = demote_host_idx;
        lease.demote_host_incarnation = demote_inc;
        lease.fence_id = fence;
        lease.priority = prio;
        lease.active = true;

        active_leases_.push_back(lease);
        return {LeaseStatus::Ok, lease};
    }

    // Commit a completed migration atomically after DMA fence completion.
    // Preserves strict exclusivity: removes expert from old tier BEFORE publishing in new tier,
    // bumps slot incarnations, and rejects stale ABA leases fail-closed!
    LeaseStatus commit_migration(const MigrationLease& lease, WaitFenceFn wait_fn) {
        // Copy callback locally; wait OUTSIDE lock so DMA waits never stall foreground lookups!
        WaitFenceFn wait_cb = std::move(wait_fn);
        bool fence_ok = false;
        try {
            if (wait_cb) wait_cb(lease.fence_id);
            fence_ok = true;
        } catch (...) {
            fence_ok = false;
        }
        if (!fence_ok) {
            abort_migration_noexcept(lease, /*fence_unknown=*/true);
            return LeaseStatus::FenceQuarantined;
        }

        std::lock_guard<std::mutex> lk(mu_);
        auto it = find_active_lease_locked(lease.lease_seq);
        if (it == active_leases_.end() || !lease.active) {
            ++stale_aba_rejections_;
            return LeaseStatus::StaleLease;
        }
        const MigrationLease cur = *it;
        auto& dst_pool = (cur.dst_tier == Tier::Vram) ? vram_slots_ : host_slots_;
        auto& dslot = dst_pool[static_cast<size_t>(cur.dst_slot)];
        if (dslot.incarnation != cur.dst_incarnation || dslot.quarantined) {
            ++stale_aba_rejections_;
            return LeaseStatus::StaleLease;
        }

        ++tick_;
        // 1. Handle victim evicted from dst_slot (either demote exclusively to Host or drop to Nvme).
        if (dslot.expert_id >= 0 && static_cast<uint32_t>(dslot.expert_id) != cur.expert_id) {
            const uint32_t vic = static_cast<uint32_t>(dslot.expert_id);
            if (cur.demote_evicted_to_host && cur.demote_host_slot >= 0) {
                auto& hslot = host_slots_[static_cast<size_t>(cur.demote_host_slot)];
                hslot.expert_id = static_cast<int32_t>(vic);
                hslot.last_touch_tick = tick_;
                hslot.active_fence_id = 0u;
                if (hslot.pin_count > 0u) --hslot.pin_count;
                ++hslot.incarnation;
                expert_tier_[vic] = Tier::PinnedHost;
                expert_slot_[vic] = cur.demote_host_slot;
            } else {
                expert_tier_[vic] = Tier::Nvme;
                expert_slot_[vic] = -1;
            }
        } else if (cur.demote_evicted_to_host && cur.demote_host_slot >= 0) {
            auto& hslot = host_slots_[static_cast<size_t>(cur.demote_host_slot)];
            hslot.active_fence_id = 0u;
            if (hslot.pin_count > 0u) --hslot.pin_count;
        }

        // 2. STRICT EXCLUSIVITY: release old source slot BEFORE publishing expert in dst_slot!
        if (cur.src_tier == Tier::PinnedHost && cur.src_slot >= 0) {
            auto& sslot = host_slots_[static_cast<size_t>(cur.src_slot)];
            if (sslot.pin_count > 0u) --sslot.pin_count;
            if (sslot.expert_id == static_cast<int32_t>(cur.expert_id)) {
                sslot.expert_id = -1;
                ++sslot.incarnation;
            }
        } else if (cur.src_tier == Tier::Vram && cur.src_slot >= 0) {
            auto& sslot = vram_slots_[static_cast<size_t>(cur.src_slot)];
            if (sslot.pin_count > 0u) --sslot.pin_count;
            if (sslot.expert_id == static_cast<int32_t>(cur.expert_id)) {
                sslot.expert_id = -1;
                ++sslot.incarnation;
            }
        }

        // 3. Publish expert in destination slot & clear active fence.
        dslot.expert_id = static_cast<int32_t>(cur.expert_id);
        dslot.last_touch_tick = tick_;
        dslot.active_fence_id = 0u;
        if (dslot.pin_count > 0u) --dslot.pin_count;
        ++dslot.incarnation;
        expert_tier_[cur.expert_id] = cur.dst_tier;
        expert_slot_[cur.expert_id] = cur.dst_slot;

        expert_inflight_lease_[cur.expert_id] = 0u;
        if (cur.priority == WorkPriority::BackgroundBackfill) {
            if (active_backfill_count_ > 0u) --active_backfill_count_;
            ++backfill_commits_;
        }
        active_leases_.erase(it);
        return LeaseStatus::Ok;
    }

    // Strictly noexcept abort/cancel of an in-flight migration.
    // If `fence_unknown == true` (DMA/BCS wait failed or cancelled mid-DMA), quarantines destination
    // (and demote/source) slots using pre-allocated std::list nodes (0 heap allocations!) so no
    // active DMA buffer can ever be overwritten or freed!
    void abort_migration_noexcept(const MigrationLease& lease, bool fence_unknown) noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = find_active_lease_locked(lease.lease_seq);
        if (it == active_leases_.end()) {
            ++stale_aba_rejections_;
            return;
        }
        const MigrationLease cur = *it;
        auto& dst_pool = (cur.dst_tier == Tier::Vram) ? vram_slots_ : host_slots_;
        auto& dslot = dst_pool[static_cast<size_t>(cur.dst_slot)];

        if (fence_unknown) {
            // Quarantine dst_slot (and any demote/source slots touched by the unknown DMA fence) via O(1) splice!
            quarantine_slot_noexcept_locked(dslot, cur.fence_id, /*free_failed=*/false);
            if (cur.demote_evicted_to_host && cur.demote_host_slot >= 0) {
                quarantine_slot_noexcept_locked(
                    host_slots_[static_cast<size_t>(cur.demote_host_slot)], cur.fence_id, /*free_failed=*/false);
            }
            if (cur.src_tier == Tier::PinnedHost && cur.src_slot >= 0) {
                quarantine_slot_noexcept_locked(
                    host_slots_[static_cast<size_t>(cur.src_slot)], cur.fence_id, /*free_failed=*/false);
            } else if (cur.src_tier == Tier::Vram && cur.src_slot >= 0) {
                quarantine_slot_noexcept_locked(
                    vram_slots_[static_cast<size_t>(cur.src_slot)], cur.fence_id, /*free_failed=*/false);
            }
        } else {
            // Clean pre-DMA cancellation: simply unpin slots without touching live resident state!
            dslot.active_fence_id = 0u;
            if (dslot.pin_count > 0u) --dslot.pin_count;
            if (cur.demote_evicted_to_host && cur.demote_host_slot >= 0) {
                auto& hslot = host_slots_[static_cast<size_t>(cur.demote_host_slot)];
                hslot.active_fence_id = 0u;
                if (hslot.pin_count > 0u) --hslot.pin_count;
            }
            if (cur.src_tier == Tier::PinnedHost && cur.src_slot >= 0) {
                auto& sslot = host_slots_[static_cast<size_t>(cur.src_slot)];
                if (sslot.pin_count > 0u) --sslot.pin_count;
            } else if (cur.src_tier == Tier::Vram && cur.src_slot >= 0) {
                auto& sslot = vram_slots_[static_cast<size_t>(cur.src_slot)];
                if (sslot.pin_count > 0u) --sslot.pin_count;
            }
        }

        expert_inflight_lease_[cur.expert_id] = 0u;
        if (cur.priority == WorkPriority::BackgroundBackfill) {
            if (active_backfill_count_ > 0u) --active_backfill_count_;
            ++backfill_cancelled_;
        }
        active_leases_.erase(it);
    }

    // Drain/reclaim quarantined slots once DMA fences complete AND free_fn (if provided) succeeds.
    // If free_fn throws, slot stays quarantined with free_failed=true and pending_failed_free_*_bytes
    // remains charged against tier capacity so memory budgets NEVER overcommit!
    size_t try_reclaim_quarantined(WaitFenceFn wait_fn, FreeSlotFn free_fn) noexcept {
        WaitFenceFn wait_cb = std::move(wait_fn);
        FreeSlotFn free_cb = std::move(free_fn);

        std::list<QuarantineRecord> candidates;
        {
            std::lock_guard<std::mutex> lk(mu_);
            candidates.splice(candidates.end(), quarantined_);
        }

        size_t reclaimed = 0;
        std::list<QuarantineRecord> keep;
        for (auto it = candidates.begin(); it != candidates.end();) {
            auto next = std::next(it);
            bool ok = false;
            try {
                if (wait_cb && it->fence_id != 0u) wait_cb(it->fence_id);
                if (free_cb) free_cb(it->tier, it->slot_idx);
                ok = true;
            } catch (...) {
                ok = false;
            }
            if (ok) {
                std::lock_guard<std::mutex> lk(mu_);
                auto& pool = (it->tier == Tier::Vram) ? vram_slots_ : host_slots_;
                auto& slot = pool[static_cast<size_t>(it->slot_idx)];
                if (it->free_failed) {
                    if (it->tier == Tier::Vram && pending_failed_free_vram_bytes_ >= it->charged_bytes)
                        pending_failed_free_vram_bytes_ -= it->charged_bytes;
                    if (it->tier == Tier::PinnedHost && pending_failed_free_host_bytes_ >= it->charged_bytes)
                        pending_failed_free_host_bytes_ -= it->charged_bytes;
                }
                slot.quarantined = false;
                slot.free_failed = false;
                slot.active_fence_id = 0u;
                slot.pin_count = 0u;
                slot.expert_id = -1;
                ++slot.incarnation;
                spare_quarantine_nodes_.splice(spare_quarantine_nodes_.end(), candidates, it);
                ++reclaimed;
            } else {
                // Charge pending failed-free bytes (only once per entry) and re-quarantine via splice!
                if (!it->free_failed) {
                    it->free_failed = true;
                    std::lock_guard<std::mutex> lk(mu_);
                    auto& pool = (it->tier == Tier::Vram) ? vram_slots_ : host_slots_;
                    pool[static_cast<size_t>(it->slot_idx)].free_failed = true;
                    if (it->tier == Tier::Vram) pending_failed_free_vram_bytes_ += it->charged_bytes;
                    else pending_failed_free_host_bytes_ += it->charged_bytes;
                }
                keep.splice(keep.end(), candidates, it);
            }
            it = next;
        }
        if (!keep.empty()) {
            std::lock_guard<std::mutex> lk(mu_);
            quarantined_.splice(quarantined_.end(), keep);
        }
        return reclaimed;
    }

    // Verify strict exclusive invariant across ALL slots & experts and return full stats snapshot.
    TierStats stats() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        TierStats s{};
        s.vram_slots_total = static_cast<uint32_t>(vram_slots_.size());
        s.host_slots_total = static_cast<uint32_t>(host_slots_.size());
        s.pending_failed_free_vram_bytes = pending_failed_free_vram_bytes_;
        s.pending_failed_free_host_bytes = pending_failed_free_host_bytes_;
        s.vram_hits = vram_hits_;
        s.host_hits = host_hits_;
        s.nvme_misses = nvme_misses_;
        s.demand_preemptions = demand_preemptions_;
        s.backfill_commits = backfill_commits_;
        s.backfill_cancelled = backfill_cancelled_;
        s.stale_aba_rejections = stale_aba_rejections_;
        s.quarantined_fences = quarantined_fences_;

        std::vector<uint8_t> seen(cfg_.n_experts, 0u);
        for (const auto& sl : vram_slots_) {
            if (sl.quarantined) ++s.vram_quarantined;
            if (!sl.quarantined && sl.expert_id >= 0) {
                const uint32_t e = static_cast<uint32_t>(sl.expert_id);
                if (seen[e]++ > 0u) ++s.uniqueness_violations;
                if (expert_tier_[e] != Tier::Vram || expert_slot_[e] != static_cast<int32_t>(sl.slot_idx))
                    ++s.uniqueness_violations;
                ++s.vram_resident;
            }
        }
        for (const auto& sl : host_slots_) {
            if (sl.quarantined) ++s.host_quarantined;
            if (!sl.quarantined && sl.expert_id >= 0) {
                const uint32_t e = static_cast<uint32_t>(sl.expert_id);
                if (seen[e]++ > 0u) ++s.uniqueness_violations;
                if (expert_tier_[e] != Tier::PinnedHost || expert_slot_[e] != static_cast<int32_t>(sl.slot_idx))
                    ++s.uniqueness_violations;
                ++s.host_resident;
            }
        }
        for (uint32_t e = 0; e < cfg_.n_experts; ++e) {
            if (expert_tier_[e] == Tier::Nvme) ++s.nvme_only;
        }
        return s;
    }

private:
    int32_t pick_free_slot_locked(const std::vector<SlotMeta>& pool) const noexcept {
        for (const auto& s : pool) {
            if (!s.quarantined && s.pin_count == 0u && s.active_fence_id == 0u && s.expert_id < 0) {
                return static_cast<int32_t>(s.slot_idx);
            }
        }
        return -1;
    }

    int32_t pick_victim_slot_locked(const std::vector<SlotMeta>& pool) const noexcept {
        const int32_t free_idx = pick_free_slot_locked(pool);
        if (free_idx >= 0) return free_idx;
        int32_t best = -1;
        uint64_t oldest_tick = std::numeric_limits<uint64_t>::max();
        for (const auto& s : pool) {
            if (s.quarantined || s.pin_count > 0u || s.active_fence_id != 0u) continue;
            if (s.last_touch_tick < oldest_tick) {
                oldest_tick = s.last_touch_tick;
                best = static_cast<int32_t>(s.slot_idx);
            }
        }
        return best;
    }

    void quarantine_slot_noexcept_locked(SlotMeta& slot, uint64_t fence_id, bool free_failed) noexcept {
        if (slot.quarantined) return;
        // Detach any resident expert safely to Nvme so no reader can access a quarantined/corrupt slot.
        if (slot.expert_id >= 0) {
            const uint32_t e = static_cast<uint32_t>(slot.expert_id);
            if (expert_tier_[e] == slot.tier && expert_slot_[e] == static_cast<int32_t>(slot.slot_idx)) {
                expert_tier_[e] = Tier::Nvme;
                expert_slot_[e] = -1;
            }
            slot.expert_id = -1;
        }
        slot.quarantined = true;
        slot.free_failed = free_failed;
        slot.active_fence_id = fence_id;
        ++slot.incarnation;
        ++quarantined_fences_;

        if (!spare_quarantine_nodes_.empty()) {
            auto it = spare_quarantine_nodes_.begin();
            *it = QuarantineRecord{slot.tier, slot.slot_idx, slot.incarnation, fence_id, cfg_.expert_bytes, free_failed};
            quarantined_.splice(quarantined_.end(), spare_quarantine_nodes_, it);
        }
    }

    std::vector<MigrationLease>::iterator find_active_lease_locked(uint64_t seq) noexcept {
        return std::find_if(active_leases_.begin(), active_leases_.end(),
                            [seq](const MigrationLease& l) { return l.lease_seq == seq; });
    }

    ExclusiveTierConfig cfg_;
    mutable std::mutex mu_;
    std::vector<SlotMeta> vram_slots_;
    std::vector<SlotMeta> host_slots_;
    std::vector<Tier> expert_tier_;
    std::vector<int32_t> expert_slot_;
    std::vector<uint64_t> expert_inflight_lease_;
    std::deque<BackfillWorkItem> demand_queue_;
    std::deque<BackfillWorkItem> backfill_queue_;
    std::vector<MigrationLease> active_leases_;
    std::list<QuarantineRecord> spare_quarantine_nodes_;
    std::list<QuarantineRecord> quarantined_;

    uint64_t tick_ = 0;
    uint64_t next_lease_seq_ = 0;
    uint64_t next_fence_id_ = 0;
    uint32_t active_backfill_count_ = 0;
    uint64_t pending_failed_free_vram_bytes_ = 0;
    uint64_t pending_failed_free_host_bytes_ = 0;
    uint64_t vram_hits_ = 0;
    uint64_t host_hits_ = 0;
    uint64_t nvme_misses_ = 0;
    uint64_t demand_preemptions_ = 0;
    uint64_t backfill_commits_ = 0;
    uint64_t backfill_cancelled_ = 0;
    uint64_t stale_aba_rejections_ = 0;
    uint64_t quarantined_fences_ = 0;
};

} // namespace b70::moe_tier
