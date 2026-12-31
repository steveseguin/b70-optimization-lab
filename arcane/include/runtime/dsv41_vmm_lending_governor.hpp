#pragma once
// runtime/dsv41_vmm_lending_governor.hpp — Stage 1 CPU-only Fake VMM Capacity & Ownership Oracle
// for DeepSeek-V4.1 Uncommitted FP16 KV -> Offloaded Expert Cache 2 MiB VMM Lending (#669).
// Pure C++20, strictly opt-in (default-OFF), zero SYCL / Level Zero runtime dependencies,
// zero edits to deepseek41_graph.hpp or xe2_vmm_kv.hpp.
//
// Invariants enforced by construction:
//   1. Strictly opt-in (default OFF) via parse_dsv41_vmm_lending_env(); bypassed on resident (non-offload) lanes.
//   2. Explicit rank-local 2 MiB page state machine + active map ledger:
//        Free <-> Lent -> Loaded -> Published -> Removing -> Free -> KvCommitted
//      Every lend attempt consumes a unique monotonic va_epoch immediately (never only on commit).
//      An explicit map ledger tracks every currently mapped (page_id, va_epoch) pair; failed unmaps
//      retain exact (page_id, va_epoch) identity in Removing + active_map_ledger until a retry unmap
//      succeeds (NEVER zeroes va_epoch while mapped!). Every transition bumps monotonic page_epoch;
//      stale (page_id, page_epoch) or (slot_id, va_epoch) accesses/publications fail closed with StaleEpoch.
//   3. Strict exclusions: NEVER lends OR grows KV into protected staging buffers, live draft state,
//      or emergency KV reserve (physical_non_kv_floor enforced separately during BOTH lending AND KV
//      growth!), and NEVER revokes permanent hot-expert floor slots.
//   4. Batch pinning + dual producer fence verification + quiescent boundary resize/teardown:
//        - pin_routed_expert_batch() atomically pins ALL routed expert IDs for an active batch via RAII
//          ExpertBatchPinLease (bound to governor_instance_id + generation + PoolCore weak_ptr).
//        - Revocation/unmap/reclaim AND shutdown()/configure()/restart() REFUSE unless at a quiescent
//          committed batch boundary AND pin_count == 0 AND BOTH compute_fence AND bcs_fence have completed!
//        - shutdown()/configure()/restart() unmap all Published/Removing pages before clearing, retaining
//          failed-unmap ownership in Removing + active_map_ledger until retry succeeds.
//        - Every page reclaimed into KvCommitted is explicitly zeroed on alloc (zeroed_for_kv == true,
//          content_tag == 0) with exception-safe RAII rollback on false OR throw!
//   5. Grow/reclaim hysteresis + fail-closed atomic rollback:
//        - Partial map/load/import failure rolls back newly touched pages cleanly to Free (epoch bumped!).
//        - Partial unmap failure leaves un-unmapped pages in Removing (NEVER hands a possibly mapped page
//          to KvCommitted or Free, preserving in-flight ownership and fallback!).
//   6. Foreign-governor handle rejection: handles bind governor_instance_id + generation; cross-governor
//      or stale-generation handles fail closed across ALL APIs with ForeignGovernor.

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace b70::dsv41_vmm_lend {

inline constexpr uint64_t kVmmPageBytes = uint64_t(2) << 20; // 2 MiB (matches xe2_vmm_kv.hpp min_page)
inline constexpr uint64_t kPoisonTag = 0xDEAD0669BEEF0669ull;
inline constexpr uint32_t kInvalidPage = std::numeric_limits<uint32_t>::max();
inline constexpr uint32_t kInvalidSlot = std::numeric_limits<uint32_t>::max();

enum class VmmPageState : uint8_t {
    Free = 0,
    Lent = 1,
    Loaded = 2,
    Published = 3,
    Removing = 4,
    KvCommitted = 5,
};

enum class VmmLendStatus {
    Ok,
    Disabled,
    ResidentLaneNoOffload,
    InvalidInput,
    ForeignGovernor,
    NotQuiescent,
    NoHeadroom,
    HotFloorProtected,
    SlotPinned,
    FenceNotCompleted,
    StaleEpoch,
    SlotNotPublished,
    MapFailed,
    LoadFailed,
    ImportFailed,
    UnmapFailed,
    ZeroFailed,
    Cancelled,
};

struct VmmLendingEnvResult {
    bool enabled = false; // STRICTLY OPT-IN (default OFF)
    uint32_t emergency_reserve_pages = 4;
    uint32_t grow_hysteresis_pages = 2;
    bool invalid_flag = false;
    std::string raw_flag;
    bool invalid_param = false;
    std::string raw_param;
};

inline std::optional<std::string> read_vmm_lend_env_opt(const char* name) {
#ifdef _WIN32
    char buf[256];
    std::size_t required = 0;
    if (::getenv_s(&required, buf, sizeof(buf), name) != 0 || required == 0 || buf[0] == '\0') {
        return std::nullopt;
    }
    return std::string(buf);
#else
    const char* raw = std::getenv(name);
    if (!raw || !*raw) return std::nullopt;
    return std::string(raw);
#endif
}

inline VmmLendingEnvResult parse_dsv41_vmm_lending_env() {
    VmmLendingEnvResult res{};
    const auto raw_on = read_vmm_lend_env_opt("B70_DSV41_VMM_LEND");
    if (!raw_on.has_value()) return res;

    std::string flag = *raw_on;
    for (char& c : flag) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    res.raw_flag = flag;
    if (flag == "0" || flag == "false" || flag == "off") return res;
    if (flag != "1" && flag != "true" && flag != "on") {
        res.invalid_flag = true;
        return res;
    }

    auto parse_u32 = [&](const char* name, uint32_t lo, uint32_t hi, uint32_t def_v) -> uint32_t {
        const auto raw = read_vmm_lend_env_opt(name);
        if (!raw.has_value()) return def_v;
        errno = 0;
        char* end = nullptr;
        const long long v = std::strtoll(raw->c_str(), &end, 10);
        if (errno == 0 && end != raw->c_str() && *end == '\0' && v >= lo && v <= hi) return static_cast<uint32_t>(v);
        res.invalid_param = true;
        res.raw_param = std::string(name) + "=" + *raw;
        return def_v;
    };

    res.emergency_reserve_pages = parse_u32("B70_DSV41_VMM_LEND_RESERVE_PAGES", 1, 1024, 4);
    res.grow_hysteresis_pages = parse_u32("B70_DSV41_VMM_LEND_HYSTERESIS_PAGES", 0, 1024, 2);
    if (res.invalid_param) return res;
    res.enabled = true;
    return res;
}

struct VmmLendingConfig {
    bool enabled = false;                 // STRICTLY OPT-IN (default OFF)
    bool rank_offloads = false;           // false on 6-card fully resident control -> lending bypassed!
    uint32_t rank_id = 0;
    uint32_t total_kv_vmm_pages = 0;      // Total 2 MiB VMM pages reserved for FP16 KV on this rank
    uint32_t initial_kv_committed = 0;    // Initially committed live KV pages (NEVER lent!)
    uint32_t staging_protected_pages = 2; // Protected staging/draft/emergency exclusions (NEVER lent!)
    uint32_t draft_protected_pages = 1;
    uint32_t emergency_reserve_pages = 4;
    uint32_t grow_hysteresis_pages = 2;   // Min free headroom above reserve before lending a new slot
    uint32_t pages_per_expert_slot = 5;   // e.g. 5 x 2 MiB = 10 MiB for IQ2_XXS, 6 x 2 MiB for mixed UD-IQ2_XXS
    uint32_t permanent_hot_floor_slots = 4; // Permanent hot experts (Tier-0 floor; NEVER revocable!)
    bool abort_on_unclean_teardown = true;  // Fail-loud if destructor exits with live mappings & no handler!
};

// Fake VMM / DMA operations interface for deterministic CPU fault injection.
struct FakeVmmOps {
    std::function<bool(uint32_t page_id, uint64_t va_epoch)> map_page;
    std::function<bool(uint32_t page_id, uint64_t va_epoch)> unmap_page;
    std::function<bool(uint32_t page_id)> zero_page;
    std::function<bool(uint32_t expert_id, uint32_t slot_id, uint32_t page_id)> load_expert_page;
    std::function<bool(uint32_t slot_id, uint64_t va_epoch)> import_handle;
    std::function<void(uint32_t slot_id, uint64_t va_epoch)> release_handle; // Explicit external handle release on rollback/revocation/teardown!
    std::function<void(uint32_t remaining_mapped_pages, VmmLendStatus status)> on_unclean_teardown; // Explicit teardown drain violation hook!
    std::function<void(const char* site)> alloc_fault; // Optional deterministic allocation-fault hook
};

struct VmmPageToken {
    uint32_t page_id = kInvalidPage;
    uint64_t page_epoch = 0;
    uint64_t va_epoch = 0;
};

struct PublishedSlotHandle {
    uint64_t governor_instance_id = 0;
    uint64_t governor_generation = 0;
    uint32_t slot_id = kInvalidSlot;
    uint32_t expert_id = kInvalidSlot;
    uint64_t va_epoch = 0;
    bool permanent_hot = false;
    bool valid() const noexcept { return governor_instance_id != 0 && slot_id != kInvalidSlot && va_epoch != 0; }
};

struct VmmGovernorStats {
    uint32_t total_kv_vmm_pages = 0;
    uint32_t kv_committed_pages = 0;
    uint32_t free_pages = 0;
    uint32_t lent_pages = 0;
    uint32_t loaded_pages = 0;
    uint32_t published_pages = 0;
    uint32_t removing_pages = 0;
    uint32_t mapped_pages = 0; // Exact size of active_map_ledger (all pages currently mapped in VMM!)
    uint32_t permanent_hot_slots = 0;
    uint32_t lent_published_slots = 0;
    uint32_t active_batch_pins = 0;
    uint64_t completed_compute_fence = 0;
    uint64_t completed_bcs_fence = 0;
    uint64_t total_slots_lent = 0;
    uint64_t total_slots_revoked = 0;
    uint64_t total_kv_pages_zeroed = 0;
    uint64_t partial_failure_rollbacks = 0;
    uint64_t unmap_failure_retentions = 0;
    uint64_t pinned_revocation_refusals = 0;
    uint64_t unfenced_revocation_refusals = 0;
    uint64_t non_quiescent_refusals = 0;
    uint64_t hot_floor_refusals = 0;
    uint64_t stale_epoch_rejections = 0;
    uint64_t foreign_handle_rejections = 0;
    uint64_t no_headroom_refusals = 0;
    uint64_t external_handles_released = 0;
    uint64_t unclean_teardown_violations = 0;
};

namespace detail {

inline uint64_t next_governor_instance_id() noexcept {
    static std::atomic<uint64_t> counter{0};
    return counter.fetch_add(1, std::memory_order_relaxed) + 1;
}

struct PageRecord {
    uint32_t page_id = kInvalidPage;
    VmmPageState state = VmmPageState::Free;
    uint64_t page_epoch = 1;
    uint64_t va_epoch = 0;
    uint32_t slot_id = kInvalidSlot;
    uint32_t batch_pins = 0;
    uint64_t compute_fence_seq = 0;
    uint64_t bcs_fence_seq = 0;
    bool zeroed_for_kv = false;
    uint64_t content_tag = kPoisonTag;
};

struct LentSlotRecord {
    uint32_t slot_id = kInvalidSlot;
    uint32_t expert_id = kInvalidSlot;
    uint64_t va_epoch = 0;
    bool permanent_hot = false;
    bool published = false;
    bool removing = false;
    bool handle_imported = false; // True iff ops.import_handle succeeded and has not yet been released!
    uint32_t batch_pins = 0;
    uint64_t compute_fence_seq = 0;
    uint64_t bcs_fence_seq = 0;
    uint64_t last_used_seq = 0;
    std::vector<uint32_t> pages; // Empty for permanent_hot (backed by Tier-0, NOT lent KV pages!)
};

struct GovernorCore {
    mutable std::mutex mu;
    uint64_t instance_id = next_governor_instance_id();
    uint64_t generation = 0;
    VmmLendingConfig config{};
    FakeVmmOps ops{};
    bool enabled = false;
    bool in_active_batch = false;
    std::atomic<bool> cancel_all{false};

    uint64_t next_va_epoch = 1;
    uint64_t use_clock = 0;
    uint64_t completed_compute_fence = 0;
    uint64_t completed_bcs_fence = 0;
    uint32_t active_batch_leases = 0;

    std::vector<PageRecord> pages;
    std::unordered_map<uint32_t, LentSlotRecord> slots; // slot_id -> record
    // Fixed zero-alloc per-page map ledger sized at configure(): 0 == unmapped, >0 == exact mapped va_epoch!
    std::vector<uint64_t> mapped_va_by_page;
    size_t mapped_page_count = 0;
    uint32_t next_lent_slot_id = 0;
    VmmGovernorStats stats{};

    void record_mapped_locked(uint32_t pid, uint64_t va_ep) noexcept {
        if (pid < mapped_va_by_page.size()) {
            if (mapped_va_by_page[pid] == 0 && va_ep != 0) ++mapped_page_count;
            mapped_va_by_page[pid] = va_ep;
        }
    }

    void clear_mapped_locked(uint32_t pid) noexcept {
        if (pid < mapped_va_by_page.size() && mapped_va_by_page[pid] != 0) {
            mapped_va_by_page[pid] = 0;
            if (mapped_page_count > 0) --mapped_page_count;
        }
    }

    bool is_page_mapped_locked(uint32_t pid) const noexcept {
        return pid < mapped_va_by_page.size() && mapped_va_by_page[pid] != 0;
    }

    void release_batch_pin(uint64_t gen,
                           const std::vector<uint32_t>& slot_ids,
                           const std::vector<VmmPageToken>& page_tokens) noexcept {
        std::lock_guard<std::mutex> lk(mu);
        if (gen != generation) return;
        for (uint32_t sid : slot_ids) {
            auto it = slots.find(sid);
            if (it != slots.end() && it->second.batch_pins > 0) --it->second.batch_pins;
        }
        for (const auto& pt : page_tokens) {
            if (pt.page_id < pages.size() && pages[pt.page_id].page_epoch == pt.page_epoch &&
                pages[pt.page_id].batch_pins > 0) {
                --pages[pt.page_id].batch_pins;
            }
        }
        if (active_batch_leases > 0) --active_batch_leases;
        stats.active_batch_pins = active_batch_leases;
    }
};

struct BatchPinBody {
    std::weak_ptr<GovernorCore> core;
    uint64_t governor_instance_id = 0;
    uint64_t governor_generation = 0;
    std::vector<uint32_t> slot_ids;
    std::vector<VmmPageToken> page_tokens;

    BatchPinBody(std::shared_ptr<GovernorCore> c,
                 uint64_t inst,
                 uint64_t gen,
                 std::vector<uint32_t> sids,
                 std::vector<VmmPageToken> pts) noexcept
        : core(std::move(c)),
          governor_instance_id(inst),
          governor_generation(gen),
          slot_ids(std::move(sids)),
          page_tokens(std::move(pts)) {}

    ~BatchPinBody() {
        if (auto c = core.lock()) {
            c->release_batch_pin(governor_generation, slot_ids, page_tokens);
        }
    }

    BatchPinBody(const BatchPinBody&) = delete;
    BatchPinBody& operator=(const BatchPinBody&) = delete;
};

} // namespace detail

class Dsv41VmmLendingGovernor;

// RAII batch pin lease holding pins on ALL routed expert slots + backing 2 MiB pages for an active call.
class ExpertBatchPinLease {
public:
    ExpertBatchPinLease() = default;
    bool valid() const noexcept { return body_ != nullptr; }
    uint64_t governor_instance_id() const noexcept { return body_ ? body_->governor_instance_id : 0; }
    uint64_t governor_generation() const noexcept { return body_ ? body_->governor_generation : 0; }
    size_t pinned_slot_count() const noexcept { return body_ ? body_->slot_ids.size() : 0; }
    size_t pinned_page_count() const noexcept { return body_ ? body_->page_tokens.size() : 0; }
    void reset() noexcept { body_.reset(); }

private:
    friend class Dsv41VmmLendingGovernor;
    explicit ExpertBatchPinLease(std::shared_ptr<detail::BatchPinBody> b) noexcept : body_(std::move(b)) {}
    std::shared_ptr<detail::BatchPinBody> body_;
};

struct BatchPinResult {
    VmmLendStatus status = VmmLendStatus::Disabled;
    ExpertBatchPinLease lease{};
};

struct LendSlotResult {
    VmmLendStatus status = VmmLendStatus::Disabled;
    PublishedSlotHandle handle{};
    std::vector<VmmPageToken> page_tokens;
};

class Dsv41VmmLendingGovernor {
public:
    Dsv41VmmLendingGovernor() : core_(std::make_shared<detail::GovernorCore>()) {}

    explicit Dsv41VmmLendingGovernor(const VmmLendingConfig& cfg, FakeVmmOps ops = {})
        : core_(std::make_shared<detail::GovernorCore>()) {
        configure(cfg, std::move(ops));
    }

    ~Dsv41VmmLendingGovernor() noexcept {
        const VmmLendStatus st = shutdown();
        uint32_t remaining_mapped = 0;
        uint32_t remaining_leases = 0;
        std::function<void(uint32_t, VmmLendStatus)> cb;
        bool abort_unclean = true;
        {
            std::lock_guard<std::mutex> lk(core_->mu);
            remaining_mapped = static_cast<uint32_t>(core_->mapped_page_count);
            remaining_leases = core_->active_batch_leases;
            if (st == VmmLendStatus::Ok && remaining_mapped == 0 && remaining_leases == 0) {
                return;
            }
            ++core_->stats.unclean_teardown_violations;
            cb = std::move(core_->ops.on_unclean_teardown); // noexcept move (zero alloc in destructor!)
            abort_unclean = core_->config.abort_on_unclean_teardown;
        }
        // Explicit drain/ownership discipline: NEVER silently drop live device mappings on teardown!
        if (cb) {
            try {
                cb(remaining_mapped, st);
            } catch (...) {
            }
        } else if (abort_unclean) {
            std::terminate();
        }
    }

    Dsv41VmmLendingGovernor(const Dsv41VmmLendingGovernor&) = delete;
    Dsv41VmmLendingGovernor& operator=(const Dsv41VmmLendingGovernor&) = delete;

    uint64_t instance_id() const noexcept { return core_->instance_id; }

    // Quiescently tears down any live state (refusing while active batch/leases/incomplete fences
    // exist, and unmapping all Published/Removing pages — retaining failed-unmap ownership in
    // active_map_ledger until retry succeeds!) before installing `cfg` and `ops`.
    VmmLendStatus try_configure(const VmmLendingConfig& cfg, FakeVmmOps ops = {}) {
        std::lock_guard<std::mutex> lk(core_->mu);
        const VmmLendStatus td = quiescent_teardown_locked(/*cancel_flag_on_done=*/false);
        if (td != VmmLendStatus::Ok) return td;

        // Validate new config BEFORE mutating state (after clean teardown, keep disabled on invalid cfg).
        const uint64_t phys_floor =
            uint64_t(cfg.staging_protected_pages) +
            uint64_t(cfg.draft_protected_pages) +
            uint64_t(cfg.emergency_reserve_pages);

        core_->stats = VmmGovernorStats{};
        core_->active_batch_leases = 0;
        core_->completed_compute_fence = 0;
        core_->completed_bcs_fence = 0;
        core_->use_clock = 0;
        core_->config = cfg;
        core_->ops = std::move(ops);

        if (!cfg.enabled) {
            return VmmLendStatus::Disabled;
        }
        if (!cfg.rank_offloads) {
            return VmmLendStatus::ResidentLaneNoOffload;
        }
        if (cfg.total_kv_vmm_pages == 0 || cfg.pages_per_expert_slot == 0) {
            return VmmLendStatus::InvalidInput;
        }
        if (uint64_t(cfg.initial_kv_committed) + phys_floor > uint64_t(cfg.total_kv_vmm_pages)) {
            return VmmLendStatus::NoHeadroom;
        }

        // Preconstruct physical 2 MiB KV page table, fixed zero-alloc map ledger, & permanent hot-expert floor!
        core_->pages.resize(cfg.total_kv_vmm_pages);
        core_->mapped_va_by_page.assign(cfg.total_kv_vmm_pages, 0);
        core_->mapped_page_count = 0;
        for (uint32_t i = 0; i < cfg.total_kv_vmm_pages; ++i) {
            auto& p = core_->pages[i];
            p.page_id = i;
            p.page_epoch = 1;
            if (i < cfg.initial_kv_committed) {
                p.state = VmmPageState::KvCommitted;
                p.zeroed_for_kv = true;
                p.content_tag = 0;
                p.va_epoch = ++core_->next_va_epoch;
            } else {
                p.state = VmmPageState::Free;
                p.zeroed_for_kv = false;
                p.content_tag = kPoisonTag;
            }
        }

        // Register permanent hot-expert floor slots (slots 0..permanent_hot_floor_slots-1; NEVER revocable!).
        for (uint32_t s = 0; s < cfg.permanent_hot_floor_slots; ++s) {
            detail::LentSlotRecord rec{};
            rec.slot_id = s;
            rec.expert_id = s;
            rec.va_epoch = ++core_->next_va_epoch;
            rec.permanent_hot = true;
            rec.published = true;
            core_->slots.emplace(s, std::move(rec));
        }
        core_->next_lent_slot_id = cfg.permanent_hot_floor_slots;
        core_->enabled = true;
        refresh_counts_locked();
        return VmmLendStatus::Ok;
    }

    bool configure(const VmmLendingConfig& cfg, FakeVmmOps ops = {}) {
        return try_configure(cfg, std::move(ops)) == VmmLendStatus::Ok;
    }

    // Quiescent clean restart (refuses if active batch/lease/incomplete fence or unmap fails;
    // increments generation on success so all prior handles become stale ForeignGovernor!).
    VmmLendStatus try_restart(uint32_t new_initial_kv_committed) {
        VmmLendingConfig cfg_copy;
        FakeVmmOps ops_copy;
        {
            std::lock_guard<std::mutex> lk(core_->mu);
            cfg_copy = core_->config;
            ops_copy = core_->ops;
        }
        cfg_copy.initial_kv_committed = new_initial_kv_committed;
        return try_configure(cfg_copy, std::move(ops_copy));
    }

    bool restart(uint32_t new_initial_kv_committed) {
        return try_restart(new_initial_kv_committed) == VmmLendStatus::Ok;
    }

    // Quiescent shutdown: refuses while active batch/leases or incomplete compute/BCS fences exist,
    // releases imported external handles and unmaps all Published/Removing pages before clearing, and
    // retains failed-unmap ownership in Removing + active_map_ledger until retry_removing_pages() + shutdown() succeeds!
    VmmLendStatus shutdown() noexcept {
        std::lock_guard<std::mutex> lk(core_->mu);
        return quiescent_teardown_locked(/*cancel_flag_on_done=*/true);
    }

    // Explicit teardown drain entry point (nodiscard wrapper over quiescent shutdown).
    [[nodiscard]] VmmLendStatus drain_for_teardown() noexcept {
        return shutdown();
    }

    // Read-only active map ledger & drain-state queries for ownership verification.
    bool is_drained() const noexcept {
        std::lock_guard<std::mutex> lk(core_->mu);
        return core_->mapped_page_count == 0 && core_->active_batch_leases == 0 && !core_->in_active_batch;
    }

    size_t mapped_page_count() const noexcept {
        std::lock_guard<std::mutex> lk(core_->mu);
        return core_->mapped_page_count;
    }

    std::optional<uint64_t> mapped_va_epoch(uint32_t page_id) const noexcept {
        std::lock_guard<std::mutex> lk(core_->mu);
        if (page_id >= core_->mapped_va_by_page.size() || core_->mapped_va_by_page[page_id] == 0) {
            return std::nullopt;
        }
        return core_->mapped_va_by_page[page_id];
    }

    bool enabled() const noexcept {
        std::lock_guard<std::mutex> lk(core_->mu);
        return core_->enabled;
    }

    void request_cancel() noexcept { core_->cancel_all.store(true, std::memory_order_release); }
    void clear_cancel() noexcept { core_->cancel_all.store(false, std::memory_order_release); }

    void set_active_batch(bool active) noexcept {
        std::lock_guard<std::mutex> lk(core_->mu);
        core_->in_active_batch = active;
    }

    void advance_completed_fences(uint64_t compute_seq, uint64_t bcs_seq) noexcept {
        std::lock_guard<std::mutex> lk(core_->mu);
        core_->completed_compute_fence = std::max(core_->completed_compute_fence, compute_seq);
        core_->completed_bcs_fence = std::max(core_->completed_bcs_fence, bcs_seq);
        core_->stats.completed_compute_fence = core_->completed_compute_fence;
        core_->stats.completed_bcs_fence = core_->completed_bcs_fence;
    }

    // Returns the handle for one of the permanent Tier-0 hot-expert floor slots (for testing hot-floor protection).
    std::optional<PublishedSlotHandle> hot_floor_slot_handle(uint32_t slot_id) const {
        std::lock_guard<std::mutex> lk(core_->mu);
        if (!core_->enabled) return std::nullopt;
        auto it = core_->slots.find(slot_id);
        if (it == core_->slots.end() || !it->second.permanent_hot) return std::nullopt;
        return PublishedSlotHandle{core_->instance_id, core_->generation, it->second.slot_id,
                                   it->second.expert_id, it->second.va_epoch, true};
    }

    // Lends `pages_per_expert_slot` uncommitted Free 2 MiB pages into a new expert cache slot:
    //   Free -> Lent (map_page) -> Loaded (load_expert_page) -> Published (import_handle).
    // Strictly enforces:
    //   - quiescent boundary,
    //   - protected exclusions (live KV + staging + draft + emergency reserve + grow hysteresis),
    //   - atomic rollback to Free (epoch bumped!) on partial map/load/import failure or cancel!
    LendSlotResult lend_expert_slot(uint32_t expert_id, const std::atomic<bool>* cancel_flag = nullptr) {
        LendSlotResult res{};
        std::lock_guard<std::mutex> lk(core_->mu);
        if (!core_->config.enabled) {
            res.status = VmmLendStatus::Disabled;
            return res;
        }
        if (!core_->config.rank_offloads) {
            res.status = VmmLendStatus::ResidentLaneNoOffload;
            return res;
        }
        if (!core_->enabled) {
            res.status = VmmLendStatus::Disabled;
            return res;
        }
        if (core_->in_active_batch || core_->active_batch_leases > 0) {
            ++core_->stats.non_quiescent_refusals;
            res.status = VmmLendStatus::NotQuiescent;
            return res;
        }
        if (core_->cancel_all.load(std::memory_order_acquire) ||
            (cancel_flag && cancel_flag->load(std::memory_order_acquire))) {
            res.status = VmmLendStatus::Cancelled;
            return res;
        }

        // Compute protected physical non-KV exclusion floor + grow hysteresis BEFORE allocating or selecting any pages!
        const uint32_t need = core_->config.pages_per_expert_slot;
        const uint64_t protected_floor =
            physical_non_kv_floor_locked() + uint64_t(core_->config.grow_hysteresis_pages);

        uint64_t free_count = 0;
        for (const auto& p : core_->pages) {
            if (p.state == VmmPageState::Free && !core_->is_page_mapped_locked(p.page_id)) {
                ++free_count;
            }
        }
        if (free_count < protected_floor + need) {
            ++core_->stats.no_headroom_refusals;
            res.status = VmmLendStatus::NoHeadroom;
            return res;
        }

        // Boundary 1 & Boundary 2:
        // Preallocate ALL potentially throwing objects (slot page list, fixed rollback array, output tokens,
        // and unpublished LentSlotRecord node inside core_->slots) BEFORE invoking map_page() or import_handle()!
        // Guarantees:
        //   - ZERO heap allocations between map_page() success and ledger/rollback recording (noexcept!),
        //   - ZERO heap allocations after import_handle() succeeds through final publication (noexcept!),
        //   - If anything fails/throws after import_handle() succeeds, explicit release_handle() + page unmap
        //     rollback runs unconditionally so zero imported handles or device mappings can leak!
        if (core_->ops.alloc_fault) core_->ops.alloc_fault("lend_prealloc");
        const uint32_t cand_slot = core_->next_lent_slot_id;
        const uint64_t va_ep = ++core_->next_va_epoch;

        detail::LentSlotRecord rec{};
        rec.slot_id = cand_slot;
        rec.expert_id = expert_id;
        rec.va_epoch = va_ep;
        rec.permanent_hot = false;
        rec.published = false; // stays unpublished until strictly noexcept commit after import_handle()!
        rec.handle_imported = false;
        rec.pages.reserve(need);
        for (const auto& p : core_->pages) {
            if (rec.pages.size() == need) break;
            if (p.state == VmmPageState::Free && !core_->is_page_mapped_locked(p.page_id)) {
                rec.pages.push_back(p.page_id);
            }
        }
        std::vector<uint32_t> mapped(need, kInvalidPage);
        size_t mapped_count = 0;
        std::vector<VmmPageToken> tokens(need);

        if (core_->ops.alloc_fault) core_->ops.alloc_fault("lend_slot_prealloc");
        auto [slot_it, slot_inserted] = core_->slots.emplace(cand_slot, std::move(rec));
        if (!slot_inserted) {
            res.status = VmmLendStatus::InvalidInput;
            return res;
        }

        bool handle_imported = false;
        bool committed = false;
        struct LendRollbackGuard {
            Dsv41VmmLendingGovernor* self;
            std::vector<uint32_t>* mapped;
            size_t* mapped_count;
            uint32_t cand_slot;
            uint64_t va_ep;
            std::unordered_map<uint32_t, detail::LentSlotRecord>::iterator slot_it;
            bool* handle_imported;
            bool* committed;
            ~LendRollbackGuard() noexcept {
                if (*committed) return;
                // Release imported external handle FIRST (if import_handle already succeeded) before unmapping pages!
                if (*handle_imported) {
                    *handle_imported = false;
                    if (self->core_->ops.release_handle) {
                        try {
                            self->core_->ops.release_handle(cand_slot, va_ep);
                        } catch (...) {
                        }
                        ++self->core_->stats.external_handles_released;
                    }
                }
                self->core_->slots.erase(slot_it); // noexcept!
                for (size_t i = 0; i < *mapped_count; ++i) {
                    const uint32_t pid = (*mapped)[i];
                    auto& p = self->core_->pages[pid];
                    bool unmapped_ok = true;
                    if (self->core_->ops.unmap_page) {
                        try {
                            unmapped_ok = self->core_->ops.unmap_page(pid, va_ep);
                        } catch (...) {
                            unmapped_ok = false;
                        }
                    }
                    ++p.page_epoch;
                    p.slot_id = kInvalidSlot;
                    p.content_tag = kPoisonTag;
                    p.zeroed_for_kv = false;
                    if (unmapped_ok) {
                        self->core_->clear_mapped_locked(pid); // zero-alloc noexcept!
                        p.va_epoch = 0;
                        p.state = VmmPageState::Free;
                    } else {
                        // Fail-closed: NEVER return an un-unmapped page to Free and NEVER zero va_epoch
                        // while still mapped! Retain exact (pid, va_ep) identity in Removing + fixed ledger!
                        p.va_epoch = va_ep;
                        p.state = VmmPageState::Removing;
                        ++self->core_->stats.unmap_failure_retentions;
                    }
                }
                ++self->core_->stats.partial_failure_rollbacks;
                self->refresh_counts_locked();
            }
        } guard{this, &mapped, &mapped_count, cand_slot, va_ep, slot_it, &handle_imported, &committed};

        // Step 1: Free -> Lent (map_page). Zero allocations from here through final return!
        // Immediately record in preallocated rollback array + fixed zero-alloc map ledger!
        for (uint32_t pid : slot_it->second.pages) {
            if (core_->cancel_all.load(std::memory_order_acquire) ||
                (cancel_flag && cancel_flag->load(std::memory_order_acquire))) {
                res.status = VmmLendStatus::Cancelled;
                return res;
            }
            if (core_->ops.map_page && !core_->ops.map_page(pid, va_ep)) {
                res.status = VmmLendStatus::MapFailed;
                return res;
            }
            // Purely noexcept, zero-allocation recording immediately upon map_page() success!
            mapped[mapped_count++] = pid;
            core_->record_mapped_locked(pid, va_ep);
            auto& p = core_->pages[pid];
            p.state = VmmPageState::Lent;
            ++p.page_epoch;
            p.va_epoch = va_ep;
            p.slot_id = cand_slot;
            p.zeroed_for_kv = false;
        }

        // Step 2: Lent -> Loaded (load_expert_page)
        for (size_t i = 0; i < mapped_count; ++i) {
            const uint32_t pid = mapped[i];
            if (core_->cancel_all.load(std::memory_order_acquire) ||
                (cancel_flag && cancel_flag->load(std::memory_order_acquire))) {
                res.status = VmmLendStatus::Cancelled;
                return res;
            }
            if (core_->ops.load_expert_page && !core_->ops.load_expert_page(expert_id, cand_slot, pid)) {
                res.status = VmmLendStatus::LoadFailed;
                return res;
            }
            auto& p = core_->pages[pid];
            p.state = VmmPageState::Loaded;
            ++p.page_epoch;
            p.content_tag = (uint64_t(expert_id) << 32) | uint64_t(pid);
        }

        // Step 3: Loaded -> Published (import_handle). Everything AFTER import_handle() is strictly noexcept!
        if (core_->ops.alloc_fault) core_->ops.alloc_fault("lend_pre_import");
        if (core_->ops.import_handle) {
            if (!core_->ops.import_handle(cand_slot, va_ep)) {
                res.status = VmmLendStatus::ImportFailed;
                return res;
            }
            handle_imported = true;
        }
        // Optional fault-injection hook verifying explicit release_handle rollback if publication ever faults.
        if (core_->ops.alloc_fault) core_->ops.alloc_fault("lend_post_import");

        // ---- Strictly noexcept, zero-allocation publication boundary ----
        for (size_t i = 0; i < mapped_count; ++i) {
            const uint32_t pid = mapped[i];
            auto& p = core_->pages[pid];
            p.state = VmmPageState::Published;
            ++p.page_epoch;
            tokens[i] = VmmPageToken{pid, p.page_epoch, p.va_epoch};
        }
        slot_it->second.handle_imported = handle_imported;
        slot_it->second.published = true;
        slot_it->second.last_used_seq = ++core_->use_clock;
        core_->next_lent_slot_id = cand_slot + 1;
        ++core_->stats.total_slots_lent;
        committed = true;
        refresh_counts_locked();

        res.status = VmmLendStatus::Ok;
        res.handle = PublishedSlotHandle{core_->instance_id, core_->generation, cand_slot, expert_id, va_ep, false};
        res.page_tokens = std::move(tokens);
        return res;
    }

    // Atomically pins ALL routed expert slots for an active call via RAII ExpertBatchPinLease!
    // Rejects foreign handles, stale VA epochs, and non-Published slots cleanly with zero partial pins.
    BatchPinResult pin_routed_expert_batch(std::span<const PublishedSlotHandle> handles) {
        BatchPinResult res{};
        std::lock_guard<std::mutex> lk(core_->mu);
        if (!core_->enabled) {
            res.status = VmmLendStatus::Disabled;
            return res;
        }
        if (handles.empty()) {
            res.status = VmmLendStatus::InvalidInput;
            return res;
        }

        std::vector<uint32_t> slot_ids;
        std::vector<VmmPageToken> page_tokens;
        slot_ids.reserve(handles.size());
        page_tokens.reserve(handles.size() * core_->config.pages_per_expert_slot);

        // Validate ALL handles & preconstruct pin lists BEFORE mutating any pin counts!
        for (const auto& h : handles) {
            if (!owns_handle_locked(h)) {
                ++core_->stats.foreign_handle_rejections;
                res.status = VmmLendStatus::ForeignGovernor;
                return res;
            }
            auto it = core_->slots.find(h.slot_id);
            if (it == core_->slots.end() || it->second.va_epoch != h.va_epoch) {
                ++core_->stats.stale_epoch_rejections;
                res.status = VmmLendStatus::StaleEpoch;
                return res;
            }
            if (!it->second.published || it->second.removing) {
                res.status = VmmLendStatus::SlotNotPublished;
                return res;
            }
            slot_ids.push_back(h.slot_id);
            for (uint32_t pid : it->second.pages) {
                const auto& p = core_->pages[pid];
                if (p.state != VmmPageState::Published || p.va_epoch != h.va_epoch) {
                    ++core_->stats.stale_epoch_rejections;
                    res.status = VmmLendStatus::StaleEpoch;
                    return res;
                }
                page_tokens.push_back(VmmPageToken{pid, p.page_epoch, p.va_epoch});
            }
        }

        auto body = std::make_shared<detail::BatchPinBody>(
            core_, core_->instance_id, core_->generation, std::move(slot_ids), std::move(page_tokens));

        // Purely noexcept, zero-allocation pin increments!
        for (uint32_t sid : body->slot_ids) {
            auto sit = core_->slots.find(sid);
            if (sit != core_->slots.end()) {
                ++sit->second.batch_pins;
                sit->second.last_used_seq = ++core_->use_clock;
            }
        }
        for (const auto& pt : body->page_tokens) {
            ++core_->pages[pt.page_id].batch_pins;
        }
        ++core_->active_batch_leases;
        core_->stats.active_batch_pins = core_->active_batch_leases;

        res.status = VmmLendStatus::Ok;
        res.lease = ExpertBatchPinLease(std::move(body));
        return res;
    }

    // Records compute & BCS producer fence sequence numbers referencing a published slot.
    VmmLendStatus record_producer_fences(const PublishedSlotHandle& h, uint64_t compute_seq, uint64_t bcs_seq) {
        std::lock_guard<std::mutex> lk(core_->mu);
        if (!core_->enabled) return VmmLendStatus::Disabled;
        if (!owns_handle_locked(h)) {
            ++core_->stats.foreign_handle_rejections;
            return VmmLendStatus::ForeignGovernor;
        }
        auto it = core_->slots.find(h.slot_id);
        if (it == core_->slots.end() || it->second.va_epoch != h.va_epoch) {
            ++core_->stats.stale_epoch_rejections;
            return VmmLendStatus::StaleEpoch;
        }
        if (!it->second.published || it->second.removing) return VmmLendStatus::SlotNotPublished;

        it->second.compute_fence_seq = std::max(it->second.compute_fence_seq, compute_seq);
        it->second.bcs_fence_seq = std::max(it->second.bcs_fence_seq, bcs_seq);
        for (uint32_t pid : it->second.pages) {
            auto& p = core_->pages[pid];
            p.compute_fence_seq = std::max(p.compute_fence_seq, compute_seq);
            p.bcs_fence_seq = std::max(p.bcs_fence_seq, bcs_seq);
        }
        return VmmLendStatus::Ok;
    }

    // Validates a page token (rejecting stale page_epoch / va_epoch ABA access!).
    VmmLendStatus validate_page_token(const VmmPageToken& tok) const {
        std::lock_guard<std::mutex> lk(core_->mu);
        if (!core_->enabled) return VmmLendStatus::Disabled;
        if (tok.page_id >= core_->pages.size()) {
            ++core_->stats.stale_epoch_rejections;
            return VmmLendStatus::StaleEpoch;
        }
        const auto& p = core_->pages[tok.page_id];
        if (p.page_epoch != tok.page_epoch || p.va_epoch != tok.va_epoch || p.state != VmmPageState::Published) {
            ++core_->stats.stale_epoch_rejections;
            return VmmLendStatus::StaleEpoch;
        }
        return VmmLendStatus::Ok;
    }

    // Revokes a lent expert slot (Published -> Removing -> unmap_page -> Free) ONLY when:
    //   - NOT a permanent hot-expert floor slot (HotFloorProtected),
    //   - at a quiescent batch boundary (NotQuiescent),
    //   - unpinned (SlotPinned),
    //   - BOTH compute AND BCS producer fences have completed (FenceNotCompleted)!
    // On partial unmap failure, un-unmapped pages stay in Removing (fail-closed: NEVER handed to Free/KV!).
    VmmLendStatus revoke_lent_slot(const PublishedSlotHandle& h) {
        std::lock_guard<std::mutex> lk(core_->mu);
        if (!core_->enabled) return VmmLendStatus::Disabled;
        if (!owns_handle_locked(h)) {
            ++core_->stats.foreign_handle_rejections;
            return VmmLendStatus::ForeignGovernor;
        }
        auto it = core_->slots.find(h.slot_id);
        if (it == core_->slots.end() || it->second.va_epoch != h.va_epoch) {
            ++core_->stats.stale_epoch_rejections;
            return VmmLendStatus::StaleEpoch;
        }
        return revoke_slot_locked(it);
    }

    // Retries unmapping any pages stuck in `Removing` from an earlier partial unmap failure,
    // passing the exact retained `(page_id, va_epoch)` identity from the map ledger!
    VmmLendStatus retry_removing_pages() {
        std::lock_guard<std::mutex> lk(core_->mu);
        if (!core_->enabled && core_->mapped_page_count == 0) return VmmLendStatus::Disabled;
        return retry_removing_pages_locked();
    }

    // Grows live committed KV to `target_kv_pages` (or shrinks at quiescent boundary),
    // strictly enforcing the physical staging/draft/emergency exclusion floor (grow_kv can NEVER
    // reclaim protected staging/draft/emergency pages!), reclaiming LRU unpinned fence-completed
    // lent expert slots as needed, and ZEROING every newly committed KV page with exception-safe
    // RAII rollback on false OR throw!
    VmmLendStatus grow_kv_committed(uint32_t target_kv_pages) {
        std::lock_guard<std::mutex> lk(core_->mu);
        if (!core_->enabled) return VmmLendStatus::Disabled;
        const uint64_t phys_floor = physical_non_kv_floor_locked();
        if (uint64_t(target_kv_pages) + phys_floor > uint64_t(core_->config.total_kv_vmm_pages)) {
            ++core_->stats.no_headroom_refusals;
            return VmmLendStatus::NoHeadroom;
        }

        uint32_t cur_kv = 0;
        for (const auto& p : core_->pages) {
            if (p.state == VmmPageState::KvCommitted) ++cur_kv;
        }
        if (target_kv_pages <= cur_kv) {
            // Shrink committed KV cleanly at quiescent boundary -> returns pages to Free (poisoned, epoch bumped!).
            if (target_kv_pages < cur_kv) {
                if (core_->in_active_batch || core_->active_batch_leases > 0) {
                    ++core_->stats.non_quiescent_refusals;
                    return VmmLendStatus::NotQuiescent;
                }
                uint32_t to_shrink = cur_kv - target_kv_pages;
                for (auto rit = core_->pages.rbegin(); rit != core_->pages.rend() && to_shrink > 0; ++rit) {
                    if (rit->state != VmmPageState::KvCommitted) continue;
                    rit->state = VmmPageState::Free;
                    ++rit->page_epoch;
                    rit->va_epoch = 0;
                    rit->zeroed_for_kv = false;
                    rit->content_tag = kPoisonTag;
                    --to_shrink;
                }
                refresh_counts_locked();
            }
            return VmmLendStatus::Ok;
        }

        if (core_->in_active_batch || core_->active_batch_leases > 0) {
            ++core_->stats.non_quiescent_refusals;
            return VmmLendStatus::NotQuiescent;
        }

        const uint32_t need_more_kv = target_kv_pages - cur_kv;
        const uint64_t required_free_before_zero = uint64_t(need_more_kv) + phys_floor;
        auto count_free = [&]() -> uint64_t {
            uint64_t f = 0;
            for (const auto& p : core_->pages) {
                if (p.state == VmmPageState::Free && !core_->is_page_mapped_locked(p.page_id)) {
                    ++f;
                }
            }
            return f;
        };

        // Reclaim LRU lent slots until enough Free pages exist ABOVE physical non-KV exclusion floor
        // (NEVER touching permanent_hot_floor or staging/draft/emergency reserve!).
        while (count_free() < required_free_before_zero) {
            auto victim = core_->slots.end();
            for (auto it = core_->slots.begin(); it != core_->slots.end(); ++it) {
                if (it->second.permanent_hot || !it->second.published) continue;
                if (victim == core_->slots.end() || it->second.last_used_seq < victim->second.last_used_seq) {
                    victim = it;
                }
            }
            if (victim == core_->slots.end()) {
                ++core_->stats.no_headroom_refusals;
                return VmmLendStatus::NoHeadroom;
            }
            const VmmLendStatus rst = revoke_slot_locked(victim);
            if (rst != VmmLendStatus::Ok) return rst;
        }

        // Zero-on-alloc every newly committed KV page with exception-safe RAII rollback (false OR throw)!
        std::vector<uint32_t> newly_zeroed;
        newly_zeroed.reserve(need_more_kv);
        bool zero_committed = false;
        struct ZeroRollbackGuard {
            Dsv41VmmLendingGovernor* self;
            std::vector<uint32_t>* newly_zeroed;
            bool* committed;
            ~ZeroRollbackGuard() noexcept {
                if (*committed) return;
                for (uint32_t zp : *newly_zeroed) {
                    auto& pg = self->core_->pages[zp];
                    pg.state = VmmPageState::Free;
                    pg.zeroed_for_kv = false;
                    pg.content_tag = kPoisonTag;
                    pg.va_epoch = 0;
                    ++pg.page_epoch;
                }
                ++self->core_->stats.partial_failure_rollbacks;
                self->refresh_counts_locked();
            }
        } zguard{this, &newly_zeroed, &zero_committed};

        for (auto& p : core_->pages) {
            if (newly_zeroed.size() == need_more_kv) break;
            if (p.state != VmmPageState::Free) continue;
            if (core_->is_page_mapped_locked(p.page_id)) continue;
            if (core_->ops.zero_page && !core_->ops.zero_page(p.page_id)) {
                return VmmLendStatus::ZeroFailed;
            }
            p.state = VmmPageState::KvCommitted;
            p.zeroed_for_kv = true;
            p.content_tag = 0; // explicitly zeroed before exposing to KV!
            ++p.page_epoch;
            p.va_epoch = ++core_->next_va_epoch;
            newly_zeroed.push_back(p.page_id);
        }

        core_->stats.total_kv_pages_zeroed += newly_zeroed.size();
        zero_committed = true;
        refresh_counts_locked();
        return VmmLendStatus::Ok;
    }

    // Verifies that every KvCommitted page is explicitly zeroed_for_kv and content_tag == 0.
    bool all_kv_committed_pages_zeroed() const {
        std::lock_guard<std::mutex> lk(core_->mu);
        for (const auto& p : core_->pages) {
            if (p.state == VmmPageState::KvCommitted && (!p.zeroed_for_kv || p.content_tag != 0)) {
                return false;
            }
        }
        return true;
    }

    VmmPageState page_state(uint32_t page_id) const {
        std::lock_guard<std::mutex> lk(core_->mu);
        return core_->pages.at(page_id).state;
    }

    VmmGovernorStats stats() const noexcept {
        std::lock_guard<std::mutex> lk(core_->mu);
        return core_->stats;
    }

private:
    uint64_t physical_non_kv_floor_locked() const noexcept {
        return uint64_t(core_->config.staging_protected_pages) +
               uint64_t(core_->config.draft_protected_pages) +
               uint64_t(core_->config.emergency_reserve_pages);
    }

    bool owns_handle_locked(const PublishedSlotHandle& h) const noexcept {
        return h.valid() &&
               h.governor_instance_id == core_->instance_id &&
               h.governor_generation == core_->generation;
    }

    VmmLendStatus retry_removing_pages_locked() noexcept {
        bool any_failed = false;
        for (auto& p : core_->pages) {
            if (p.state != VmmPageState::Removing) continue;
            const uint64_t mapped_va = p.va_epoch;
            bool ok = true;
            if (core_->ops.unmap_page) {
                try {
                    ok = core_->ops.unmap_page(p.page_id, mapped_va);
                } catch (...) {
                    ok = false;
                }
            }
            if (!ok) {
                any_failed = true;
                continue;
            }
            core_->clear_mapped_locked(p.page_id);
            p.state = VmmPageState::Free;
            ++p.page_epoch;
            p.va_epoch = 0;
            p.slot_id = kInvalidSlot;
            p.content_tag = kPoisonTag;
            p.zeroed_for_kv = false;
        }
        refresh_counts_locked();
        return any_failed ? VmmLendStatus::UnmapFailed : VmmLendStatus::Ok;
    }

    // Quiescent teardown used by shutdown(), try_configure(), and try_restart():
    //   1. Refuse if active batch / active pin leases or incomplete compute/BCS fences exist!
    //   2. Unmap ALL Published lent slots and ALL Removing pages via exact (page_id, va_epoch)!
    //   3. If ANY unmap fails, retain failed-unmap ownership in Removing + active_map_ledger
    //      and fail closed with UnmapFailed (NEVER drop/orphan live VMM mappings)!
    //   4. Once active_map_ledger is empty, advance generation & clear state cleanly!
    VmmLendStatus quiescent_teardown_locked(bool cancel_flag_on_done) noexcept {
        if (!core_->enabled && core_->mapped_page_count == 0 &&
            core_->slots.empty() && core_->pages.empty()) {
            core_->cancel_all.store(cancel_flag_on_done, std::memory_order_release);
            return VmmLendStatus::Ok;
        }

        if (core_->in_active_batch || core_->active_batch_leases > 0) {
            ++core_->stats.non_quiescent_refusals;
            return VmmLendStatus::NotQuiescent;
        }
        for (const auto& kv : core_->slots) {
            const auto& s = kv.second;
            if (s.batch_pins > 0) {
                ++core_->stats.pinned_revocation_refusals;
                return VmmLendStatus::SlotPinned;
            }
            if (!s.permanent_hot &&
                (core_->completed_compute_fence < s.compute_fence_seq ||
                 core_->completed_bcs_fence < s.bcs_fence_seq)) {
                ++core_->stats.unfenced_revocation_refusals;
                return VmmLendStatus::FenceNotCompleted;
            }
        }
        for (const auto& p : core_->pages) {
            if (p.batch_pins > 0) {
                ++core_->stats.pinned_revocation_refusals;
                return VmmLendStatus::SlotPinned;
            }
            if ((p.state == VmmPageState::Published || p.state == VmmPageState::Removing) &&
                (core_->completed_compute_fence < p.compute_fence_seq ||
                 core_->completed_bcs_fence < p.bcs_fence_seq)) {
                ++core_->stats.unfenced_revocation_refusals;
                return VmmLendStatus::FenceNotCompleted;
            }
        }

        // First retry any previously stuck Removing pages.
        bool any_unmap_failed = (retry_removing_pages_locked() != VmmLendStatus::Ok);

        // Next revoke & unmap every Published lent slot (zero-alloc loop: revoke_slot_locked erases `next_it`!).
        for (;;) {
            auto next_it = core_->slots.end();
            for (auto it = core_->slots.begin(); it != core_->slots.end(); ++it) {
                if (!it->second.permanent_hot) {
                    next_it = it;
                    break;
                }
            }
            if (next_it == core_->slots.end()) break;
            const VmmLendStatus rst = revoke_slot_locked(next_it);
            if (rst == VmmLendStatus::UnmapFailed) {
                any_unmap_failed = true;
            } else if (rst != VmmLendStatus::Ok) {
                return rst;
            }
        }

        if (any_unmap_failed || core_->mapped_page_count != 0) {
            // Fail-closed: retain Removing pages & fixed map ledger until retry unmap succeeds!
            refresh_counts_locked();
            return VmmLendStatus::UnmapFailed;
        }

        ++core_->generation;
        core_->enabled = false;
        core_->in_active_batch = false;
        core_->cancel_all.store(cancel_flag_on_done, std::memory_order_release);
        core_->slots.clear();
        core_->pages.clear();
        core_->mapped_va_by_page.clear();
        core_->mapped_page_count = 0;
        core_->active_batch_leases = 0;
        refresh_counts_locked();
        return VmmLendStatus::Ok;
    }

    VmmLendStatus revoke_slot_locked(std::unordered_map<uint32_t, detail::LentSlotRecord>::iterator it) noexcept {
        auto& s = it->second;
        if (s.permanent_hot) {
            ++core_->stats.hot_floor_refusals;
            return VmmLendStatus::HotFloorProtected;
        }
        if (core_->in_active_batch || core_->active_batch_leases > 0) {
            ++core_->stats.non_quiescent_refusals;
            return VmmLendStatus::NotQuiescent;
        }
        if (s.batch_pins > 0) {
            ++core_->stats.pinned_revocation_refusals;
            return VmmLendStatus::SlotPinned;
        }
        for (uint32_t pid : s.pages) {
            if (core_->pages[pid].batch_pins > 0) {
                ++core_->stats.pinned_revocation_refusals;
                return VmmLendStatus::SlotPinned;
            }
        }
        // Verify BOTH compute AND BCS producer fences completed BEFORE unmapping!
        if (core_->completed_compute_fence < s.compute_fence_seq ||
            core_->completed_bcs_fence < s.bcs_fence_seq) {
            ++core_->stats.unfenced_revocation_refusals;
            return VmmLendStatus::FenceNotCompleted;
        }
        for (uint32_t pid : s.pages) {
            const auto& p = core_->pages[pid];
            if (core_->completed_compute_fence < p.compute_fence_seq ||
                core_->completed_bcs_fence < p.bcs_fence_seq) {
                ++core_->stats.unfenced_revocation_refusals;
                return VmmLendStatus::FenceNotCompleted;
            }
        }

        // Transition Published -> Removing BEFORE release/unmap calls (prevents any new publication/pin!).
        s.published = false;
        s.removing = true;
        // Release imported external handle FIRST (exactly once per imported slot) before unmapping backing pages!
        if (s.handle_imported) {
            s.handle_imported = false;
            if (core_->ops.release_handle) {
                try {
                    core_->ops.release_handle(s.slot_id, s.va_epoch);
                } catch (...) {
                }
                ++core_->stats.external_handles_released;
            }
        }
        bool any_unmap_failed = false;
        for (uint32_t pid : s.pages) {
            auto& p = core_->pages[pid];
            const uint64_t mapped_va = p.va_epoch;
            p.state = VmmPageState::Removing;
            ++p.page_epoch;
            bool ok = true;
            if (core_->ops.unmap_page) {
                try {
                    ok = core_->ops.unmap_page(pid, mapped_va);
                } catch (...) {
                    ok = false;
                }
            }
            if (ok) {
                core_->clear_mapped_locked(pid);
                p.state = VmmPageState::Free;
                ++p.page_epoch;
                p.va_epoch = 0;
                p.slot_id = kInvalidSlot;
                p.content_tag = kPoisonTag;
                p.zeroed_for_kv = false;
            } else {
                // Fail-closed: retain exact (pid, mapped_va) in Removing + active_map_ledger
                // until retry_removing_pages() succeeds!
                p.va_epoch = mapped_va;
                any_unmap_failed = true;
                ++core_->stats.unmap_failure_retentions;
            }
        }

        core_->slots.erase(it);
        ++core_->stats.total_slots_revoked;
        refresh_counts_locked();
        return any_unmap_failed ? VmmLendStatus::UnmapFailed : VmmLendStatus::Ok;
    }

    void refresh_counts_locked() noexcept {
        auto& st = core_->stats;
        st.total_kv_vmm_pages = static_cast<uint32_t>(core_->pages.size());
        st.kv_committed_pages = st.free_pages = st.lent_pages = st.loaded_pages =
            st.published_pages = st.removing_pages = 0;
        for (const auto& p : core_->pages) {
            switch (p.state) {
                case VmmPageState::Free:        ++st.free_pages; break;
                case VmmPageState::Lent:        ++st.lent_pages; break;
                case VmmPageState::Loaded:      ++st.loaded_pages; break;
                case VmmPageState::Published:   ++st.published_pages; break;
                case VmmPageState::Removing:    ++st.removing_pages; break;
                case VmmPageState::KvCommitted: ++st.kv_committed_pages; break;
            }
        }
        st.mapped_pages = static_cast<uint32_t>(core_->mapped_page_count);
        st.permanent_hot_slots = st.lent_published_slots = 0;
        for (const auto& kv : core_->slots) {
            if (kv.second.permanent_hot) ++st.permanent_hot_slots;
            else if (kv.second.published) ++st.lent_published_slots;
        }
        st.active_batch_pins = core_->active_batch_leases;
    }

    std::shared_ptr<detail::GovernorCore> core_;
};

} // namespace b70::dsv41_vmm_lend
