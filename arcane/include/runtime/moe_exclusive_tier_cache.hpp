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
//      (eliminating inclusive VRAM+RAM duplication!).
//   3. Concurrent victim-read safety (RAII ReadLease + pre-overwrite victim detachment):
//      - Readers acquire an RAII `ReadLease` that pins the resident slot (`read_pin_count > 0`);
//        `begin_migration()` NEVER evicts or overwrites a slot while ANY reader holds a `ReadLease`.
//      - Once an unpinned victim slot A is chosen for overwrite by B, victim A is IMMEDIATELY
//        detached (`evicting=true`, `expert_tier_[A]=Nvme`, `expert_slot_[A]=-1`, `slot.expert_id=-1`,
//        `++incarnation`) BEFORE DMA overwrite begins — so `lookup_and_touch(A)` and
//        `acquire_read_lease(A)` NEVER expose partially overwritten bytes of A during DMA or
//        after cancellation/abort!
//   4. Strong exception safety & 0-alloc splice discipline:
//      - `active_leases_` is a `std::list<MigrationLease>` backed by `spare_lease_nodes_`.
//      - `begin_migration()` ensures a spare lease node exists BEFORE mutating ANY pin, map,
//        evicting flag, or counter; if host `std::bad_alloc` occurs, ZERO state is mutated!
//      - Once pre-allocated, `begin_migration()`, `commit_migration()`, and `abort_migration_noexcept()`
//        splice lease & quarantine nodes in O(1) with 0 heap allocations.
//   5. Foreground demand-priority preemption, pending failed-free byte charging, quarantine of
//      nonzero partial DMA/BCS fences, and monotonic `lease_seq` / `slot_incarnation` ABA guards.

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
    uint32_t prealloc_lease_nodes = 0; // 0 = auto (vram_slots + host_slots); set explicitly in fault-injection tests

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
    int32_t expert_id = -1;       // -1 = free / detached during overwrite
    uint64_t incarnation = 1;     // monotonic slot write/ABA guard
    uint64_t read_epoch = 1;      // stable across source migration while read_pin_count > 0; bumped ONLY when read_pin_count == 0!
    uint64_t last_touch_tick = 0;
    uint32_t mig_pin_count = 0;   // >0 while migration DMA holds this slot
    uint32_t read_pin_count = 0;  // active RAII ReadLease holders on this slot
    bool evicting = false;        // true while DMA overwrite is in flight -> NEVER readable
    bool quarantined = false;     // true if DMA/BCS fence failed or free failed -> NEVER reused until drained!
    bool free_failed = false;
    uint64_t active_fence_id = 0; // nonzero while DMA/BCS copy is in flight or unknown

    uint32_t total_pins() const noexcept { return mig_pin_count + read_pin_count; }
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
    uint32_t active_read_leases = 0;
    uint32_t active_migrations = 0;
    uint32_t active_backfills = 0;
    uint32_t total_slot_pins = 0;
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
// residency under exact VRAM & host RAM budgets.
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

    const uint32_t incl_unique = std::min<uint32_t>(total_experts, std::max(vram_cap, host_cap));
    const uint32_t incl_dup = std::min(vram_cap, host_cap);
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

class ExclusiveTierCache {
public:
    using WaitFenceFn = std::function<void(uint64_t fence_id)>;
    using FreeSlotFn = std::function<void(Tier tier, uint32_t slot_idx)>;

    // Move-only RAII read lease pinning a resident VRAM or PinnedHost slot so no migration can
    // evict or overwrite the slot while any reader holds a live ReadLease.
    class ReadLease {
    public:
        ReadLease() = default;
        ReadLease(const ReadLease&) = delete;
        ReadLease& operator=(const ReadLease&) = delete;
        ReadLease(ReadLease&& o) noexcept
            : owner_(o.owner_), expert_id_(o.expert_id_), tier_(o.tier_),
              slot_idx_(o.slot_idx_), slot_read_epoch_(o.slot_read_epoch_) {
            o.owner_ = nullptr;
            o.tier_ = Tier::Nvme;
            o.slot_idx_ = -1;
            o.slot_read_epoch_ = 0u;
        }
        ReadLease& operator=(ReadLease&& o) noexcept {
            if (this != &o) {
                release();
                owner_ = o.owner_;
                expert_id_ = o.expert_id_;
                tier_ = o.tier_;
                slot_idx_ = o.slot_idx_;
                slot_read_epoch_ = o.slot_read_epoch_;
                o.owner_ = nullptr;
                o.tier_ = Tier::Nvme;
                o.slot_idx_ = -1;
                o.slot_read_epoch_ = 0u;
            }
            return *this;
        }
        ~ReadLease() { release(); }

        bool valid() const noexcept { return owner_ != nullptr && slot_idx_ >= 0 && tier_ != Tier::Nvme; }
        Tier tier() const noexcept { return tier_; }
        int32_t slot_idx() const noexcept { return slot_idx_; }
        uint32_t expert_id() const noexcept { return expert_id_; }
        uint64_t slot_read_epoch() const noexcept { return slot_read_epoch_; }

        void release() noexcept {
            if (owner_ && slot_idx_ >= 0 && tier_ != Tier::Nvme) {
                owner_->release_read_lease_noexcept(tier_, slot_idx_, slot_read_epoch_);
            }
            owner_ = nullptr;
            tier_ = Tier::Nvme;
            slot_idx_ = -1;
            slot_read_epoch_ = 0u;
        }

    private:
        friend class ExclusiveTierCache;
        ReadLease(ExclusiveTierCache* owner, uint32_t exp, Tier tier, int32_t slot, uint64_t read_epoch) noexcept
            : owner_(owner), expert_id_(exp), tier_(tier), slot_idx_(slot), slot_read_epoch_(read_epoch) {}

        ExclusiveTierCache* owner_ = nullptr;
        uint32_t expert_id_ = 0u;
        Tier tier_ = Tier::Nvme;
        int32_t slot_idx_ = -1;
        uint64_t slot_read_epoch_ = 0u;
    };

    explicit ExclusiveTierCache(ExclusiveTierConfig cfg, bool prealloc_leases = true) : cfg_(cfg) {
        if (!cfg_.valid()) {
            throw std::invalid_argument("ExclusiveTierCache: invalid config");
        }
        const uint32_t vram_slots = static_cast<uint32_t>(
            std::min<uint64_t>(cfg_.n_experts, cfg_.vram_budget_bytes / cfg_.expert_bytes));
        const uint32_t host_slots = static_cast<uint32_t>(
            std::min<uint64_t>(cfg_.n_experts, cfg_.host_budget_bytes / cfg_.expert_bytes));

        vram_slots_.resize(vram_slots);
        for (uint32_t i = 0; i < vram_slots; ++i) {
            vram_slots_[i] = SlotMeta{Tier::Vram, i, -1, 1u, 1u, 0u, 0u, 0u, false, false, false, 0u};
        }
        host_slots_.resize(host_slots);
        for (uint32_t i = 0; i < host_slots; ++i) {
            host_slots_[i] = SlotMeta{Tier::PinnedHost, i, -1, 1u, 1u, 0u, 0u, 0u, false, false, false, 0u};
        }
        expert_tier_.assign(cfg_.n_experts, Tier::Nvme);
        expert_slot_.assign(cfg_.n_experts, -1);
        expert_inflight_lease_.assign(cfg_.n_experts, 0u);

        const size_t total_slots = static_cast<size_t>(vram_slots) + static_cast<size_t>(host_slots);
        for (size_t i = 0; i < total_slots; ++i) {
            spare_quarantine_nodes_.emplace_back();
        }
        if (prealloc_leases) {
            const size_t n_lease_nodes = cfg_.prealloc_lease_nodes
                ? static_cast<size_t>(cfg_.prealloc_lease_nodes)
                : std::max<size_t>(total_slots, 4u);
            for (size_t i = 0; i < n_lease_nodes; ++i) {
                spare_lease_nodes_.emplace_back();
            }
        }
    }

    // Acquire an RAII read lease on `expert_id`. If resident in Vram or PinnedHost (and not
    // evicting/quarantined), pins the slot so no migration can overwrite it until the lease drops!
    ReadLease acquire_read_lease(uint32_t expert_id) {
        std::lock_guard<std::mutex> lk(mu_);
        if (expert_id >= cfg_.n_experts) throw std::out_of_range("acquire_read_lease: invalid expert_id");
        ++tick_;
        const Tier t = expert_tier_[expert_id];
        const int32_t idx = expert_slot_[expert_id];
        if ((t == Tier::Vram || t == Tier::PinnedHost) && idx >= 0) {
            auto& pool = (t == Tier::Vram) ? vram_slots_ : host_slots_;
            auto& sl = pool[static_cast<size_t>(idx)];
            if (!sl.quarantined && !sl.evicting && sl.expert_id == static_cast<int32_t>(expert_id)) {
                sl.last_touch_tick = tick_;
                ++sl.read_pin_count;
                if (t == Tier::Vram) ++vram_hits_;
                else ++host_hits_;
                return ReadLease(this, expert_id, t, idx, sl.read_epoch);
            }
        }
        ++nvme_misses_;
        return ReadLease{};
    }

    // Read-only lookup + touch (returns Tier::Nvme if expert is detached/evicting/quarantined).
    Tier lookup_and_touch(uint32_t expert_id) {
        std::lock_guard<std::mutex> lk(mu_);
        if (expert_id >= cfg_.n_experts) throw std::out_of_range("lookup_and_touch: invalid expert_id");
        ++tick_;
        const Tier t = expert_tier_[expert_id];
        const int32_t idx = expert_slot_[expert_id];
        if (t == Tier::Vram && idx >= 0) {
            auto& sl = vram_slots_[static_cast<size_t>(idx)];
            if (!sl.quarantined && !sl.evicting && sl.expert_id == static_cast<int32_t>(expert_id)) {
                ++vram_hits_;
                sl.last_touch_tick = tick_;
                return Tier::Vram;
            }
        } else if (t == Tier::PinnedHost && idx >= 0) {
            auto& sl = host_slots_[static_cast<size_t>(idx)];
            if (!sl.quarantined && !sl.evicting && sl.expert_id == static_cast<int32_t>(expert_id)) {
                ++host_hits_;
                sl.last_touch_tick = tick_;
                return Tier::PinnedHost;
            }
        }
        ++nvme_misses_;
        return Tier::Nvme;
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
    // Strong exception safety: pre-allocates/reserves the std::list lease node BEFORE mutating
    // ANY pin, map, evicting flag, or counter! If `std::bad_alloc` throws, ZERO state changes!
    // Victim safety: refuses any slot with active ReadLeases (`read_pin_count > 0`), and
    // IMMEDIATELY detaches the chosen unpinned victim A BEFORE DMA overwrite begins so lookup()
    // NEVER exposes partially overwritten bytes of A during DMA or after cancellation/abort!
    std::pair<LeaseStatus, MigrationLease> begin_migration(uint32_t expert_id,
                                                           Tier dst_tier,
                                                           WorkPriority prio,
                                                           bool allow_vram_to_host_demote = true) {
        std::lock_guard<std::mutex> lk(mu_);
        MigrationLease lease{};
        if (expert_id >= cfg_.n_experts || dst_tier == Tier::Nvme) {
            return {LeaseStatus::InvalidExpert, lease};
        }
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
            return {LeaseStatus::AlreadyResident, lease};
        }

        // Pick an unpinned (read_pin_count == 0, pin_count == 0), non-quarantined, non-evicting slot!
        auto& dst_pool = (dst_tier == Tier::Vram) ? vram_slots_ : host_slots_;
        const int32_t dst_idx = pick_victim_slot_locked(dst_pool);
        if (dst_idx < 0) {
            return {LeaseStatus::NoCapacity, lease};
        }

        int32_t demote_host_idx = -1;
        const int32_t evicted_exp = dst_pool[static_cast<size_t>(dst_idx)].expert_id;
        if (dst_tier == Tier::Vram && evicted_exp >= 0 && allow_vram_to_host_demote) {
            demote_host_idx = pick_free_slot_locked(host_slots_);
        }

        // STRONG EXCEPTION SAFETY: allocate spare std::list lease node BEFORE ANY state mutation!
        if (spare_lease_nodes_.empty()) {
            spare_lease_nodes_.emplace_back(); // may throw std::bad_alloc -> ZERO state mutated!
        }

        // ---- Strictly noexcept commit block from here down (0 heap allocations!) ----
        int32_t src_idx = expert_slot_[expert_id];
        uint64_t src_inc = 0;
        if (cur_tier == Tier::PinnedHost && src_idx >= 0) {
            auto& s = host_slots_[static_cast<size_t>(src_idx)];
            ++s.mig_pin_count;
            src_inc = s.incarnation;
        } else if (cur_tier == Tier::Vram && src_idx >= 0) {
            auto& s = vram_slots_[static_cast<size_t>(src_idx)];
            ++s.mig_pin_count;
            src_inc = s.incarnation;
        }

        ++tick_;
        const uint64_t seq = ++next_lease_seq_;
        const uint64_t fence = ++next_fence_id_;

        auto& dslot = dst_pool[static_cast<size_t>(dst_idx)];
        // IMMEDIATELY detach victim A BEFORE DMA overwrite begins so no reader/lookup can ever
        // observe partially overwritten bytes of A during DMA or after cancel/abort!
        if (evicted_exp >= 0) {
            const uint32_t vic = static_cast<uint32_t>(evicted_exp);
            if (expert_tier_[vic] == dst_tier && expert_slot_[vic] == dst_idx) {
                expert_tier_[vic] = Tier::Nvme;
                expert_slot_[vic] = -1;
            }
            dslot.expert_id = -1;
        }
        dslot.evicting = true;
        ++dslot.incarnation;
        ++dslot.mig_pin_count;
        dslot.active_fence_id = fence;

        uint64_t demote_inc = 0;
        if (demote_host_idx >= 0) {
            auto& hslot = host_slots_[static_cast<size_t>(demote_host_idx)];
            hslot.evicting = true;
            ++hslot.incarnation;
            ++hslot.mig_pin_count;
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

        auto node_it = spare_lease_nodes_.begin();
        *node_it = lease;
        active_leases_.splice(active_leases_.end(), spare_lease_nodes_, node_it);
        return {LeaseStatus::Ok, lease};
    }

    // Commit a completed migration atomically after DMA fence completion.
    LeaseStatus commit_migration(const MigrationLease& lease, WaitFenceFn wait_fn) {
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
        // 1. If evicted victim A was demoted to Host, publish A exclusively in demote_host_slot!
        //    (Otherwise victim A was already detached to Nvme before DMA overwrite began.)
        if (cur.evicted_expert_id >= 0 && cur.demote_evicted_to_host && cur.demote_host_slot >= 0) {
            const uint32_t vic = static_cast<uint32_t>(cur.evicted_expert_id);
            auto& hslot = host_slots_[static_cast<size_t>(cur.demote_host_slot)];
            hslot.evicting = false;
            hslot.active_fence_id = 0u;
            if (hslot.mig_pin_count > 0u) --hslot.mig_pin_count;
            if (expert_tier_[vic] == Tier::Nvme && expert_inflight_lease_[vic] == 0u) {
                hslot.expert_id = static_cast<int32_t>(vic);
                hslot.last_touch_tick = tick_;
                ++hslot.incarnation;
                if (hslot.read_pin_count == 0u) ++hslot.read_epoch;
                expert_tier_[vic] = Tier::PinnedHost;
                expert_slot_[vic] = cur.demote_host_slot;
            }
        } else if (cur.demote_evicted_to_host && cur.demote_host_slot >= 0) {
            auto& hslot = host_slots_[static_cast<size_t>(cur.demote_host_slot)];
            hslot.evicting = false;
            hslot.active_fence_id = 0u;
            if (hslot.mig_pin_count > 0u) --hslot.mig_pin_count;
        }

        // 2. STRICT EXCLUSIVITY: detach old source slot BEFORE publishing expert in dst_slot!
        //    IMPORTANT (#584): NEVER bump `sslot.read_epoch` while `sslot.read_pin_count > 0`, so
        //    any active source ReadLease still cleanly decrements `read_pin_count` on destruction
        //    and `sslot` stays protected from reuse until ALL source readers drain!
        if (cur.src_tier == Tier::PinnedHost && cur.src_slot >= 0) {
            auto& sslot = host_slots_[static_cast<size_t>(cur.src_slot)];
            if (sslot.mig_pin_count > 0u) --sslot.mig_pin_count;
            if (sslot.expert_id == static_cast<int32_t>(cur.expert_id)) {
                sslot.expert_id = -1;
                ++sslot.incarnation;
                if (sslot.read_pin_count == 0u) ++sslot.read_epoch;
            }
        } else if (cur.src_tier == Tier::Vram && cur.src_slot >= 0) {
            auto& sslot = vram_slots_[static_cast<size_t>(cur.src_slot)];
            if (sslot.mig_pin_count > 0u) --sslot.mig_pin_count;
            if (sslot.expert_id == static_cast<int32_t>(cur.expert_id)) {
                sslot.expert_id = -1;
                ++sslot.incarnation;
                if (sslot.read_pin_count == 0u) ++sslot.read_epoch;
            }
        }

        // 3. Publish expert in destination slot & clear evicting/fence.
        dslot.expert_id = static_cast<int32_t>(cur.expert_id);
        dslot.last_touch_tick = tick_;
        dslot.evicting = false;
        dslot.active_fence_id = 0u;
        if (dslot.mig_pin_count > 0u) --dslot.mig_pin_count;
        ++dslot.incarnation;
        if (dslot.read_pin_count == 0u) ++dslot.read_epoch;
        expert_tier_[cur.expert_id] = cur.dst_tier;
        expert_slot_[cur.expert_id] = cur.dst_slot;

        expert_inflight_lease_[cur.expert_id] = 0u;
        if (cur.priority == WorkPriority::BackgroundBackfill) {
            if (active_backfill_count_ > 0u) --active_backfill_count_;
            ++backfill_commits_;
        }
        spare_lease_nodes_.splice(spare_lease_nodes_.end(), active_leases_, it);
        return LeaseStatus::Ok;
    }

    // Strictly noexcept abort/cancel of an in-flight migration (0 heap allocations!).
    // Victim A was already detached before DMA overwrite began, so cancel leaves dst_slot
    // invalid/empty (or quarantined) — NEVER exposing partially overwritten bytes of victim A!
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
            if (dslot.mig_pin_count > 0u) --dslot.mig_pin_count;
            quarantine_slot_noexcept_locked(dslot, cur.fence_id, /*free_failed=*/false);
            if (cur.demote_evicted_to_host && cur.demote_host_slot >= 0) {
                auto& hslot = host_slots_[static_cast<size_t>(cur.demote_host_slot)];
                if (hslot.mig_pin_count > 0u) --hslot.mig_pin_count;
                quarantine_slot_noexcept_locked(hslot, cur.fence_id, /*free_failed=*/false);
            }
            if (cur.src_tier == Tier::PinnedHost && cur.src_slot >= 0) {
                auto& sslot = host_slots_[static_cast<size_t>(cur.src_slot)];
                if (sslot.mig_pin_count > 0u) --sslot.mig_pin_count;
                quarantine_slot_noexcept_locked(sslot, cur.fence_id, /*free_failed=*/false);
            } else if (cur.src_tier == Tier::Vram && cur.src_slot >= 0) {
                auto& sslot = vram_slots_[static_cast<size_t>(cur.src_slot)];
                if (sslot.mig_pin_count > 0u) --sslot.mig_pin_count;
                quarantine_slot_noexcept_locked(sslot, cur.fence_id, /*free_failed=*/false);
            }
        } else {
            // dst_slot stays detached (expert_id == -1) so overwritten bytes are NEVER exposed as victim A!
            dslot.evicting = false;
            dslot.active_fence_id = 0u;
            if (dslot.mig_pin_count > 0u) --dslot.mig_pin_count;
            ++dslot.incarnation;
            if (cur.demote_evicted_to_host && cur.demote_host_slot >= 0) {
                auto& hslot = host_slots_[static_cast<size_t>(cur.demote_host_slot)];
                hslot.evicting = false;
                hslot.active_fence_id = 0u;
                if (hslot.mig_pin_count > 0u) --hslot.mig_pin_count;
                ++hslot.incarnation;
            }
            if (cur.src_tier == Tier::PinnedHost && cur.src_slot >= 0) {
                auto& sslot = host_slots_[static_cast<size_t>(cur.src_slot)];
                if (sslot.mig_pin_count > 0u) --sslot.mig_pin_count;
            } else if (cur.src_tier == Tier::Vram && cur.src_slot >= 0) {
                auto& sslot = vram_slots_[static_cast<size_t>(cur.src_slot)];
                if (sslot.mig_pin_count > 0u) --sslot.mig_pin_count;
            }
        }

        expert_inflight_lease_[cur.expert_id] = 0u;
        if (cur.priority == WorkPriority::BackgroundBackfill) {
            if (active_backfill_count_ > 0u) --active_backfill_count_;
            ++backfill_cancelled_;
        }
        spare_lease_nodes_.splice(spare_lease_nodes_.end(), active_leases_, it);
    }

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
            // 1. Wait for migration DMA fence first (fail closed if fence nonzero and wait_cb missing or throws!).
            bool wait_ok = false;
            if (it->fence_id == 0u) {
                wait_ok = true;
            } else if (wait_cb) {
                try {
                    wait_cb(it->fence_id);
                    wait_ok = true;
                } catch (...) {
                    wait_ok = false;
                }
            }
            if (!wait_ok) {
                keep.splice(keep.end(), candidates, it);
                it = next;
                continue;
            }
            it->fence_id = 0u; // DMA fence proven complete

            // 2. (#584 Wave BV): NEVER free or reclaim a quarantined source slot while active source
            //    ReadLeases still pin it (`read_pin_count > 0` or `mig_pin_count > 0`)!
            {
                std::lock_guard<std::mutex> lk(mu_);
                const auto& pool = (it->tier == Tier::Vram) ? vram_slots_ : host_slots_;
                const auto& slot = pool[static_cast<size_t>(it->slot_idx)];
                if (slot.read_pin_count > 0u || slot.mig_pin_count > 0u) {
                    keep.splice(keep.end(), candidates, it);
                    it = next;
                    continue;
                }
            }

            // 3. Both DMA fence AND all active readers have drained -> safe to invoke free_cb!
            bool free_ok = false;
            try {
                if (free_cb) free_cb(it->tier, it->slot_idx);
                free_ok = true;
            } catch (...) {
                free_ok = false;
            }
            if (free_ok) {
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
                slot.evicting = false;
                slot.free_failed = false;
                slot.active_fence_id = 0u;
                slot.expert_id = -1;
                ++slot.incarnation;
                if (slot.read_pin_count == 0u) ++slot.read_epoch;
                spare_quarantine_nodes_.splice(spare_quarantine_nodes_.end(), candidates, it);
                ++reclaimed;
            } else {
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

    TierStats stats() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        TierStats s{};
        s.vram_slots_total = static_cast<uint32_t>(vram_slots_.size());
        s.host_slots_total = static_cast<uint32_t>(host_slots_.size());
        s.active_migrations = static_cast<uint32_t>(active_leases_.size());
        s.active_backfills = active_backfill_count_;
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
            s.active_read_leases += sl.read_pin_count;
            s.total_slot_pins += sl.total_pins();
            if (sl.quarantined) ++s.vram_quarantined;
            if (!sl.quarantined && !sl.evicting && sl.expert_id >= 0) {
                const uint32_t e = static_cast<uint32_t>(sl.expert_id);
                if (seen[e]++ > 0u) ++s.uniqueness_violations;
                if (expert_tier_[e] != Tier::Vram || expert_slot_[e] != static_cast<int32_t>(sl.slot_idx))
                    ++s.uniqueness_violations;
                ++s.vram_resident;
            }
        }
        for (const auto& sl : host_slots_) {
            s.active_read_leases += sl.read_pin_count;
            s.total_slot_pins += sl.total_pins();
            if (sl.quarantined) ++s.host_quarantined;
            if (!sl.quarantined && !sl.evicting && sl.expert_id >= 0) {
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
    void release_read_lease_noexcept(Tier tier, int32_t slot_idx, uint64_t expected_read_epoch) noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        auto& pool = (tier == Tier::Vram) ? vram_slots_ : host_slots_;
        if (slot_idx < 0 || static_cast<size_t>(slot_idx) >= pool.size()) return;
        auto& sl = pool[static_cast<size_t>(slot_idx)];
        if (sl.read_epoch != expected_read_epoch) return;
        if (sl.read_pin_count > 0u) --sl.read_pin_count;
        if (sl.read_pin_count == 0u && sl.expert_id < 0 && !sl.quarantined) {
            ++sl.read_epoch;
        }
    }

    int32_t pick_free_slot_locked(const std::vector<SlotMeta>& pool) const noexcept {
        for (const auto& s : pool) {
            if (!s.quarantined && !s.evicting && s.mig_pin_count == 0u && s.read_pin_count == 0u &&
                s.active_fence_id == 0u && s.expert_id < 0) {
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
            if (s.quarantined || s.evicting || s.mig_pin_count > 0u || s.read_pin_count > 0u ||
                s.active_fence_id != 0u) {
                continue;
            }
            if (s.last_touch_tick < oldest_tick) {
                oldest_tick = s.last_touch_tick;
                best = static_cast<int32_t>(s.slot_idx);
            }
        }
        return best;
    }

    void quarantine_slot_noexcept_locked(SlotMeta& slot, uint64_t fence_id, bool free_failed) noexcept {
        if (slot.quarantined) return;
        if (slot.expert_id >= 0) {
            const uint32_t e = static_cast<uint32_t>(slot.expert_id);
            if (expert_tier_[e] == slot.tier && expert_slot_[e] == static_cast<int32_t>(slot.slot_idx)) {
                expert_tier_[e] = Tier::Nvme;
                expert_slot_[e] = -1;
            }
            slot.expert_id = -1;
        }
        slot.quarantined = true;
        slot.evicting = false;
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

    std::list<MigrationLease>::iterator find_active_lease_locked(uint64_t seq) noexcept {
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
    std::list<MigrationLease> spare_lease_nodes_;
    std::list<MigrationLease> active_leases_;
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
