#pragma once
// runtime/dma_quarantine.hpp — Unified, exception-safe, context-bound DMA & device
// allocation quarantine + retry helper (issue #667).
//
// Pure C++20 stdlib header (zero SYCL, zero env reads, zero GPU TU coupling).
// Included directly by DeviceContext (device.hpp), FastLoaderLifetime / HostSourceCopyGuard
// (muse_glimmer_loader.hpp), and CPU sanitizer tests (test_muse_2r_loader_cpu.cpp) so tests
// exercise the EXACT production ownership, quarantine, retry, and retirement logic.
//
// Key memory-safety invariants:
//   1. Pre-allocated std::list quarantine nodes BEFORE DMA submission:
//        - EntryTicket / HostOwnerTicket allocate their std::list node BEFORE DMA starts.
//        - On DMA failure, unknown completion, or failed free, commit_*_noexcept() uses
//          std::list::splice() (O(1), 0 heap allocations, strictly noexcept) — NEVER
//          destroying a live DMA host owner or forgetting a pointer on std::bad_alloc!
//   2. Strict owning-context binding (owner_ctx_id):
//        - Every device allocation quarantine entry records the monotonic context ID of
//          the owning DeviceContext.
//        - try_release_for_context(ctx_id, ...) ONLY inspects and frees entries matching
//          ctx_id (never freeing pointers owned by a foreign context).
//   3. Explicit fail-closed process-retirement:
//        - If a context is being destroyed (retire_on_fail=true) and wait or free fails,
//          remaining entries for that context are marked process_retired=true so no future
//          context can ever attempt to free them across context boundaries; pointers stay
//          safely quarantined until process exit.

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <list>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <utility>
#include <vector>

namespace b70::dma {

inline constexpr uint64_t kAnyHostContextId = 0u;

inline uint64_t next_context_id() noexcept {
    static std::atomic<uint64_t> seq{1u};
    return seq.fetch_add(1u, std::memory_order_relaxed);
}

struct QuarantineEntry {
    void* ptr = nullptr;
    uint64_t owner_ctx_id = kAnyHostContextId;
    bool is_source = true;
    bool free_failed = false;
    bool process_retired = false;
};

// Pre-allocated single-node ticket for an entry (allocated BEFORE DMA submission).
struct EntryTicket {
    std::list<QuarantineEntry> node;

    bool armed() const noexcept { return !node.empty() && node.front().ptr != nullptr; }
    void reset() noexcept { node.clear(); }
};

// Pre-allocated single-node ticket for a host shared_ptr owner (allocated BEFORE DMA submission),
// strictly bound to its owning context ID so foreign contexts never drop another context's host source!
struct HostOwnerEntry {
    std::shared_ptr<void> owner;
    uint64_t owner_ctx_id = kAnyHostContextId;
};

struct HostOwnerTicket {
    std::list<HostOwnerEntry> node;

    bool armed() const noexcept { return !node.empty() && node.front().owner != nullptr; }
    void reset() noexcept { node.clear(); }
};

// Pre-allocate spare std::list<QuarantineEntry> nodes up to `needed` (call BEFORE DMA / allocation).
inline void reserve_quarantine_nodes(std::list<QuarantineEntry>& spare_nodes, size_t needed) {
    while (spare_nodes.size() < needed) {
        spare_nodes.emplace_back();
    }
}

// Unified pre-reservation helper for ANY tracked USM allocation (alloc_dev, alloc_dev_aligned,
// alloc_host_pinned, or optional picture_slab): reserves BOTH `allocs` vector capacity AND matching
// `spare_nodes` quarantine std::list nodes BEFORE allocation so registration and emergency teardown
// quarantine splice are strictly 0-alloc noexcept under std::bad_alloc (#667).
inline void reserve_alloc_tracking_slots(std::vector<void*>& allocs,
                                         std::list<QuarantineEntry>& spare_nodes,
                                         size_t extra = 1) {
    if (extra > std::numeric_limits<size_t>::max() - allocs.size()) {
        throw std::length_error("b70::dma::reserve_alloc_tracking_slots: size overflow");
    }
    const size_t target = allocs.size() + extra;
    reserve_quarantine_nodes(spare_nodes, target);
    allocs.reserve(target);
}

// Transfer tracked USM allocations from `src` to `dst` (same owning context) while preserving
// matching `spare_nodes` capacity BEFORE mutating either vector (#667).
inline void adopt_alloc_tracking_slots(std::vector<void*>& dst_allocs,
                                       std::list<QuarantineEntry>& dst_spare_nodes,
                                       std::vector<void*>& src_allocs,
                                       std::list<QuarantineEntry>& src_spare_nodes) {
    if (src_allocs.empty()) return;
    if (src_allocs.size() > std::numeric_limits<size_t>::max() - dst_allocs.size()) {
        throw std::length_error("b70::dma::adopt_alloc_tracking_slots: size overflow");
    }
    const size_t target = dst_allocs.size() + src_allocs.size();
    const size_t src_spares = src_spare_nodes.size();
    if (dst_spare_nodes.size() + src_spares < target) {
        reserve_quarantine_nodes(dst_spare_nodes, target - src_spares);
    }
    dst_allocs.reserve(target);
    dst_spare_nodes.splice(dst_spare_nodes.end(), src_spare_nodes);
    dst_allocs.insert(dst_allocs.end(), src_allocs.begin(), src_allocs.end());
    src_allocs.clear();
}

class DmaQuarantine {
public:
    // Allocate an EntryTicket BEFORE issuing DMA. May throw std::bad_alloc before DMA begins.
    static EntryTicket prepare_entry(void* ptr, bool is_source, uint64_t owner_ctx_id = kAnyHostContextId) {
        EntryTicket t;
        if (ptr) {
            t.node.push_back(QuarantineEntry{ptr, owner_ctx_id, is_source, false, false});
        }
        return t;
    }

    // Allocate a HostOwnerTicket BEFORE issuing DMA. May throw std::bad_alloc before DMA begins;
    // once constructed, committing to quarantine is strictly noexcept with 0 heap allocations.
    template <class T>
    static HostOwnerTicket prepare_host_owner(std::shared_ptr<T> owner,
                                              uint64_t owner_ctx_id = kAnyHostContextId) {
        HostOwnerTicket t;
        if (owner) {
            t.node.push_back(HostOwnerEntry{std::static_pointer_cast<void>(std::move(owner)), owner_ctx_id});
        }
        return t;
    }

    // Strictly noexcept O(1) splice commit of a pre-allocated EntryTicket (0 heap allocations!).
    void commit_entry_noexcept(EntryTicket& ticket, bool free_failed, bool process_retired = false) noexcept {
        if (ticket.node.empty()) return;
        QuarantineEntry& cand = ticket.node.front();
        if (!cand.ptr) {
            ticket.node.clear();
            return;
        }
        cand.free_failed = cand.free_failed || free_failed;
        cand.process_retired = cand.process_retired || process_retired;
        std::lock_guard<std::mutex> lk(mu_);
        for (auto& e : entries_) {
            if (e.ptr == cand.ptr && e.is_source == cand.is_source && e.owner_ctx_id == cand.owner_ctx_id) {
                e.free_failed = e.free_failed || cand.free_failed;
                e.process_retired = e.process_retired || cand.process_retired;
                ticket.node.clear();
                return;
            }
        }
        entries_.splice(entries_.end(), ticket.node);
    }

    // Strictly noexcept O(1) splice commit using a pre-allocated node from `spare_nodes`.
    // Falls back to allocating a node only if caller did not pre-reserve enough nodes.
    bool commit_from_pool_noexcept(std::list<QuarantineEntry>& spare_nodes,
                                   void* ptr,
                                   bool is_source,
                                   uint64_t owner_ctx_id,
                                   bool free_failed,
                                   bool process_retired = false) noexcept {
        if (!ptr) return true;
        std::lock_guard<std::mutex> lk(mu_);
        for (auto& e : entries_) {
            if (e.ptr == ptr && e.is_source == is_source && e.owner_ctx_id == owner_ctx_id) {
                e.free_failed = e.free_failed || free_failed;
                e.process_retired = e.process_retired || process_retired;
                return true;
            }
        }
        if (!spare_nodes.empty()) {
            auto it = spare_nodes.begin();
            *it = QuarantineEntry{ptr, owner_ctx_id, is_source, free_failed, process_retired};
            entries_.splice(entries_.end(), spare_nodes, it);
            return true;
        }
        try {
            entries_.push_back(QuarantineEntry{ptr, owner_ctx_id, is_source, free_failed, process_retired});
            return true;
        } catch (...) {
            return false;
        }
    }

    // Strictly noexcept O(1) splice commit of a pre-allocated HostOwnerTicket (0 heap allocations!).
    // Guarantees the shared_ptr host DMA source buffer is NEVER destroyed on bad_alloc!
    void commit_host_owner_noexcept(HostOwnerTicket& ticket) noexcept {
        if (ticket.node.empty()) return;
        if (!ticket.node.front().owner) {
            ticket.node.clear();
            return;
        }
        std::lock_guard<std::mutex> lk(mu_);
        host_owners_.splice(host_owners_.end(), ticket.node);
    }

    // Convenience fallback for paths without a pre-allocated ticket (e.g., unexpected non-DMA retain).
    void retain(void* ptr, bool is_source, bool free_failed,
                uint64_t owner_ctx_id = kAnyHostContextId, bool process_retired = false) noexcept {
        if (!ptr) return;
        try {
            EntryTicket t = prepare_entry(ptr, is_source, owner_ctx_id);
            commit_entry_noexcept(t, free_failed, process_retired);
        } catch (...) {}
    }

    // Mark matching entries belonging to `owner_ctx_id` as process-retired (fail-closed across teardown).
    size_t retire_context_noexcept(uint64_t owner_ctx_id,
                                   bool include_sources = false,
                                   bool include_dests = true) noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        size_t n = 0;
        for (auto& e : entries_) {
            const bool kind_match = (e.is_source && include_sources) || (!e.is_source && include_dests);
            if (kind_match && e.owner_ctx_id == owner_ctx_id && !e.process_retired) {
                e.process_retired = true;
                ++n;
            }
        }
        return n;
    }

    // Context-bound retry: ONLY inspects entries matching `owner_ctx_id` and requested kind(s)
    // (and not process_retired). Uses std::list::splice exclusively (0 heap allocs during retry!).
    template <class WaitFn, class FreeFn>
    size_t try_release_for_context(uint64_t owner_ctx_id,
                                   bool already_synced,
                                   WaitFn&& wait_fn,
                                   FreeFn&& free_fn,
                                   bool release_host_owners = false,
                                   bool include_sources = true,
                                   bool include_dests = true) noexcept {
        if (!already_synced) {
            try {
                wait_fn();
            } catch (...) {
                return 0;
            }
        }
        std::list<QuarantineEntry> pending;
        std::list<HostOwnerEntry> owners_to_drop;
        {
            std::lock_guard<std::mutex> lk(mu_);
            for (auto it = entries_.begin(); it != entries_.end();) {
                auto next = std::next(it);
                const bool kind_match = (it->is_source && include_sources) || (!it->is_source && include_dests);
                if (!it->process_retired && kind_match && it->owner_ctx_id == owner_ctx_id) {
                    pending.splice(pending.end(), entries_, it);
                }
                it = next;
            }
            if (release_host_owners) {
                // Context-bound host owner release: ONLY drop host owners belonging to owner_ctx_id!
                for (auto it = host_owners_.begin(); it != host_owners_.end();) {
                    auto next = std::next(it);
                    if (it->owner_ctx_id == owner_ctx_id) {
                        owners_to_drop.splice(owners_to_drop.end(), host_owners_, it);
                    }
                    it = next;
                }
            }
        }
        // Drop host owners outside the lock after completion is established.
        owners_to_drop.clear();

        size_t freed = 0;
        std::list<QuarantineEntry> keep;
        for (auto it = pending.begin(); it != pending.end();) {
            auto next = std::next(it);
            try {
                free_fn(it->ptr, it->is_source);
                ++freed;
                pending.erase(it);
            } catch (...) {
                it->free_failed = true;
                keep.splice(keep.end(), pending, it);
            }
            it = next;
        }
        if (!keep.empty()) {
            std::lock_guard<std::mutex> lk(mu_);
            entries_.splice(entries_.end(), keep);
        }
        return freed;
    }

    // Release all non-retired entries belonging to `owner_ctx_id` (default kAnyHostContextId for
    // single-context / host-only tests) AND host owners once `wait_fn()` establishes completion.
    template <class WaitFn, class FreeFn>
    size_t try_release(WaitFn&& wait_fn, FreeFn&& free_fn,
                       uint64_t owner_ctx_id = kAnyHostContextId) noexcept {
        return try_release_for_context(
            owner_ctx_id, /*already_synced=*/false,
            std::forward<WaitFn>(wait_fn), std::forward<FreeFn>(free_fn),
            /*release_host_owners=*/true,
            /*include_sources=*/true, /*include_dests=*/true);
    }

    size_t count(bool is_source) const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        size_t n = 0;
        for (const auto& e : entries_) if (e.is_source == is_source) ++n;
        return n;
    }

    size_t count_for_context(uint64_t owner_ctx_id,
                             bool include_sources = true,
                             bool include_dests = true,
                             bool include_retired = true) const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        size_t n = 0;
        for (const auto& e : entries_) {
            const bool kind_match = (e.is_source && include_sources) || (!e.is_source && include_dests);
            if (kind_match && e.owner_ctx_id == owner_ctx_id && (include_retired || !e.process_retired)) {
                ++n;
            }
        }
        return n;
    }

    size_t retired_count() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        size_t n = 0;
        for (const auto& e : entries_) if (e.process_retired) ++n;
        return n;
    }

    size_t failed_free_count() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        size_t n = 0;
        for (const auto& e : entries_) if (e.free_failed) ++n;
        return n;
    }

    size_t total_entries() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return entries_.size();
    }

    size_t host_owner_count() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return host_owners_.size();
    }

    size_t host_owner_count_for_context(uint64_t owner_ctx_id) const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        size_t n = 0;
        for (const auto& h : host_owners_) if (h.owner_ctx_id == owner_ctx_id) ++n;
        return n;
    }

    bool contains(const void* ptr, bool is_source) const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        for (const auto& e : entries_) {
            if (e.ptr == ptr && e.is_source == is_source) return true;
        }
        return false;
    }

    bool contains_for_context(const void* ptr, bool is_source, uint64_t owner_ctx_id) const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        for (const auto& e : entries_) {
            if (e.ptr == ptr && e.is_source == is_source && e.owner_ctx_id == owner_ctx_id) return true;
        }
        return false;
    }

    bool is_retired(const void* ptr, bool is_source, uint64_t owner_ctx_id) const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        for (const auto& e : entries_) {
            if (e.ptr == ptr && e.is_source == is_source && e.owner_ctx_id == owner_ctx_id) {
                return e.process_retired;
            }
        }
        return false;
    }

    static DmaQuarantine& global() {
        static DmaQuarantine q;
        return q;
    }

private:
    mutable std::mutex mu_;
    std::list<QuarantineEntry> entries_;
    std::list<HostOwnerEntry> host_owners_;
};

struct ReleaseDeviceAllocsResult {
    bool synced = false;
    size_t freed_live = 0;
    size_t freed_quarantined_retry = 0;
    size_t quarantined_now = 0;
    size_t retired_now = 0;
    size_t lost_on_oom = 0;
};

// Unified production context-bound device-allocation teardown & quarantine retry helper.
// Called directly by DeviceContext::release_allocs_safe() AND by CPU sanitizer tests.
//   - If wait_fn() fails: marks completion_unknown=true, splices all `allocs` into `quarantine`
//     using pre-allocated `spare_nodes` (noexcept, 0 heap allocs when pre-reserved), and retires
//     all entries of `owner_ctx_id` if `retire_on_fail` is true (e.g., context destruction).
//   - If wait_fn() succeeds: marks completion_unknown=false, frees `allocs` (splicing any failed
//     free into `quarantine`), retries any prior non-retired quarantined entries belonging STRICTLY
//     to `owner_ctx_id`, and if `retire_on_fail` is true retires any still-unfreed entries of
//     `owner_ctx_id` so no later context can ever free foreign pointers.
template <class WaitQueueFn, class FreeDeviceFn>
inline ReleaseDeviceAllocsResult release_device_allocs_safe(
    std::vector<void*>& allocs,
    std::list<QuarantineEntry>& spare_nodes,
    uint64_t owner_ctx_id,
    bool& completion_unknown,
    WaitQueueFn&& wait_fn,
    FreeDeviceFn&& free_fn,
    DmaQuarantine& quarantine,
    bool retire_on_fail = false) noexcept {
    ReleaseDeviceAllocsResult res{};
    const bool has_prior_quarantined = (quarantine.count_for_context(
        owner_ctx_id, /*include_sources=*/false, /*include_dests=*/true, /*include_retired=*/false) > 0u);
    if (allocs.empty() && !has_prior_quarantined) {
        return res;
    }

    try {
        wait_fn();
        res.synced = true;
    } catch (...) {
        res.synced = false;
    }

    if (!res.synced) {
        completion_unknown = true;
        for (void* p : allocs) {
            if (!p) continue;
            if (quarantine.commit_from_pool_noexcept(
                    spare_nodes, p, /*is_source=*/false, owner_ctx_id,
                    /*free_failed=*/false, /*process_retired=*/retire_on_fail)) {
                ++res.quarantined_now;
                if (retire_on_fail) ++res.retired_now;
            } else {
                ++res.lost_on_oom;
            }
        }
        allocs.clear();
        if (retire_on_fail) {
            res.retired_now += quarantine.retire_context_noexcept(
                owner_ctx_id, /*include_sources=*/false, /*include_dests=*/true);
        }
        return res;
    }

    completion_unknown = false;
    // First, retry any PRIOR non-retired device entries belonging strictly to owner_ctx_id
    // (so a live pointer whose free_fn() throws below is not redundantly re-tried in the same call).
    if (has_prior_quarantined) {
        res.freed_quarantined_retry = quarantine.try_release_for_context(
            owner_ctx_id, /*already_synced=*/true,
            wait_fn,
            [&](void* p, bool) { free_fn(p); },
            /*release_host_owners=*/false,
            /*include_sources=*/false,
            /*include_dests=*/true);
    }

    for (void* p : allocs) {
        if (!p) continue;
        try {
            free_fn(p);
            ++res.freed_live;
        } catch (...) {
            if (quarantine.commit_from_pool_noexcept(
                    spare_nodes, p, /*is_source=*/false, owner_ctx_id,
                    /*free_failed=*/true, /*process_retired=*/retire_on_fail)) {
                ++res.quarantined_now;
                if (retire_on_fail) ++res.retired_now;
            } else {
                ++res.lost_on_oom;
            }
        }
    }
    allocs.clear();

    if (retire_on_fail) {
        res.retired_now += quarantine.retire_context_noexcept(
            owner_ctx_id, /*include_sources=*/false, /*include_dests=*/true);
    }
    return res;
}

} // namespace b70::dma
