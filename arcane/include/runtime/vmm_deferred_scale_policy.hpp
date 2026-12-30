#pragma once
// arcane/include/runtime/vmm_deferred_scale_policy.hpp
// Issue #244: Gemma-4 wide Q8_0 KV deferred FP16 scale-plane residency policy & CPU oracle.
//
// Motivation:
//   In current arcane/src/models/gemma4_graph.hpp (L912-918, L2800-2851), VMM paged KV
//   defers physical backing ONLY for `k_q8` and `v_q8`, while `k_sc` and `v_sc` FP16 scale
//   planes are still unconditionally eagerly allocated via `d.alloc_dev<sycl::half>(sc_elems)`
//   across all `wide_slots * slot_ctx` rows (wasting 1.0-5.0 GiB on idle wide slots even
//   with #242 SWA ring active, and up to 55 GiB without SWA ring on Gemma-4-31B!).
//
// Day-1 Memory-Safety & Concurrency Invariants:
//   1. Strictly default-OFF (`B70_GEMMA4_VMM_DEFERRED_SCALES=0` default); zero hidden getenv().
//   2. Page-aligned per-slot scale VA strides (2 MiB VMM page granularity) so slots commit and
//      unmap independently with zero cross-slot aliasing.
//   3. Monotonic `slot_incarnation` ABA tokens + RAII `SlotReadLease` blocking release while
//      in-flight readers hold a slot.
//   4. Pre-allocated `std::list` quarantine nodes (0-alloc noexcept splice) + strict
//      partial-alloc rollback, failed-unmap / failed-free quarantine, and
//      `pending_failed_free_vram_bytes` budget charging (zero silent leaks!).
//   5. Callbacks copied under lock and invoked outside `mu_`; null callbacks fail closed.

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <list>
#include <mutex>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace b70::vmm_deferred_scale {

inline constexpr uint64_t kDefaultVmmPageBytes = uint64_t{2} << 20; // 2 MiB Level Zero VMM page

// Strictly default-OFF env parser for B70_GEMMA4_VMM_DEFERRED_SCALES.
inline bool parse_vmm_deferred_scales_env(const char* raw) noexcept {
    if (!raw || !*raw) return false;
    std::string s(raw);
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s == "1" || s == "on" || s == "true" || s == "yes";
}

inline constexpr uint64_t align_up_u64(uint64_t value, uint64_t align) noexcept {
    if (align <= 1u) return value;
    const uint64_t rem = value % align;
    return rem == 0u ? value : (value + (align - rem));
}

struct ScalePoolGeometry {
    uint32_t n_kv_owner_layers = 4;   // KV-owning layers in this scale pool (e.g. 4/5/10 global layers)
    uint32_t kv_dim = 1024;           // n_kv_heads * head_dim (must be multiple of 32 for Q8_0)
    uint32_t slot_ctx = 131072;       // configured rows per slot
    uint32_t wide_slots = 8;          // configured wide slots
    uint64_t vmm_page_bytes = kDefaultVmmPageBytes;

    bool valid() const noexcept {
        return n_kv_owner_layers > 0u && kv_dim >= 32u && (kv_dim % 32u) == 0u &&
               slot_ctx > 0u && wide_slots > 0u && vmm_page_bytes >= 4096u;
    }

    // Bytes for ONE plane (K or V) of ONE layer for ONE token row: (kv_dim / 32) * sizeof(fp16).
    uint64_t scale_row_bytes_per_plane() const noexcept {
        return static_cast<uint64_t>(kv_dim / 32u) * 2u;
    }

    // Bytes for BOTH K+V planes across all layers in this pool for ONE token row.
    uint64_t scale_row_bytes_all_planes() const noexcept {
        return uint64_t{2} * n_kv_owner_layers * scale_row_bytes_per_plane();
    }

    // Eager static allocation across all wide slots (current gemma4_graph.hpp:914-917).
    uint64_t eager_static_bytes() const noexcept {
        return scale_row_bytes_all_planes() * slot_ctx * wide_slots;
    }

    // Per-slot page-aligned VA stride for ONE (layer, K-or-V) buffer.
    uint64_t per_slot_va_stride_bytes() const noexcept {
        return align_up_u64(static_cast<uint64_t>(slot_ctx) * scale_row_bytes_per_plane(), vmm_page_bytes);
    }

    uint32_t pages_per_slot_per_plane() const noexcept {
        return static_cast<uint32_t>(per_slot_va_stride_bytes() / vmm_page_bytes);
    }

    // Total physical scale bytes committed for ONE active slot at `live_rows` across all layers K+V.
    uint64_t deferred_slot_physical_bytes(uint32_t live_rows) const noexcept {
        if (live_rows == 0u) return 0u;
        const uint32_t clamped = std::min(live_rows, slot_ctx);
        const uint64_t needed_per_plane = static_cast<uint64_t>(clamped) * scale_row_bytes_per_plane();
        const uint64_t pages = align_up_u64(needed_per_plane, vmm_page_bytes) / vmm_page_bytes;
        return uint64_t{2} * n_kv_owner_layers * pages * vmm_page_bytes;
    }
};

struct SlotToken {
    uint32_t slot = 0;
    uint64_t incarnation = 0;
};

struct ScaleVmmCallbacks {
    // Allocate + map one physical VMM scale page for `(slot, page_idx)`; return nonzero phys handle (0 or throw = fail).
    std::function<uint64_t(uint32_t slot, uint32_t page_idx, uint64_t bytes)> map_page;
    // Unmap a previously mapped VMM scale page (false or throw = unmap failed -> quarantine!).
    std::function<bool(uint32_t slot, uint32_t page_idx, uint64_t phys_handle, uint64_t bytes)> unmap_page;
    // Free physical VRAM handle after unmap (false or throw = failed free -> retain & charge budget!).
    std::function<bool(uint64_t phys_handle, uint64_t bytes)> free_phys;
};

struct QuarantineEntry {
    uint32_t slot = 0;
    uint32_t page_idx = 0;
    uint64_t phys_handle = 0;
    uint64_t bytes = 0;
    bool unmap_failed = false;
    bool free_failed = false;
};

struct PolicyOracleConfig {
    bool enabled = false;                   // Strictly default-OFF
    ScalePoolGeometry geom{};
    uint64_t vram_budget_bytes = uint64_t{1} << 30;
    uint32_t prealloc_spare_nodes = 128u;
};

struct OracleStats {
    uint64_t active_slots = 0;
    uint64_t active_read_leases = 0;
    uint64_t live_committed_vram_bytes = 0;
    uint64_t pending_failed_free_vram_bytes = 0;
    uint64_t quarantined_entries = 0;
    uint64_t stale_token_rejections = 0;
    uint64_t budget_rejections = 0;
    uint64_t partial_commit_rollbacks = 0;
};

class DeferredScaleResidencyOracle {
public:
    class SlotReadLease {
    public:
        SlotReadLease() = default;
        SlotReadLease(const SlotReadLease&) = delete;
        SlotReadLease& operator=(const SlotReadLease&) = delete;
        SlotReadLease(SlotReadLease&& o) noexcept
            : owner_(o.owner_), slot_(o.slot_), incarnation_(o.incarnation_) {
            o.owner_ = nullptr;
            o.slot_ = 0;
            o.incarnation_ = 0;
        }
        SlotReadLease& operator=(SlotReadLease&& o) noexcept {
            if (this != &o) {
                release();
                owner_ = o.owner_;
                slot_ = o.slot_;
                incarnation_ = o.incarnation_;
                o.owner_ = nullptr;
                o.slot_ = 0;
                o.incarnation_ = 0;
            }
            return *this;
        }
        ~SlotReadLease() { release(); }

        bool valid() const noexcept { return owner_ != nullptr && incarnation_ != 0u; }
        uint32_t slot() const noexcept { return slot_; }
        uint64_t incarnation() const noexcept { return incarnation_; }

        void release() noexcept {
            if (owner_ && incarnation_ != 0u) {
                owner_->release_read_lease_noexcept(slot_, incarnation_);
            }
            owner_ = nullptr;
            slot_ = 0;
            incarnation_ = 0;
        }

    private:
        friend class DeferredScaleResidencyOracle;
        SlotReadLease(DeferredScaleResidencyOracle* owner, uint32_t slot, uint64_t inc) noexcept
            : owner_(owner), slot_(slot), incarnation_(inc) {}
        DeferredScaleResidencyOracle* owner_ = nullptr;
        uint32_t slot_ = 0;
        uint64_t incarnation_ = 0;
    };

    DeferredScaleResidencyOracle(PolicyOracleConfig cfg, ScaleVmmCallbacks cb)
        : cfg_(cfg), cb_(std::move(cb)) {
        if (!cfg_.geom.valid()) {
            throw std::invalid_argument("DeferredScaleResidencyOracle: invalid ScalePoolGeometry");
        }
        if (!cb_.map_page || !cb_.unmap_page || !cb_.free_phys) {
            throw std::invalid_argument("DeferredScaleResidencyOracle: all ScaleVmmCallbacks must be non-null");
        }
        page_bundle_bytes_ = uint64_t{2} * cfg_.geom.n_kv_owner_layers * cfg_.geom.vmm_page_bytes;
        slots_.resize(cfg_.geom.wide_slots);
        ensure_spare_nodes_locked(cfg_.prealloc_spare_nodes);
    }

    uint64_t page_bundle_bytes() const noexcept { return page_bundle_bytes_; }

    // Acquire an idle wide slot with a fresh monotonic incarnation token (0 physical pages mapped!).
    bool acquire_slot(uint32_t slot, SlotToken& out_token) {
        std::lock_guard<std::mutex> lk(mu_);
        if (slot >= slots_.size()) return false;
        auto& s = slots_[slot];
        if (s.active || s.releasing || s.committing || s.quarantined_unmap_pins > 0u) return false;
        s.active = true;
        s.incarnation = ++next_incarnation_;
        s.committed_pages.clear();
        s.committed_rows = 0u;
        out_token = SlotToken{slot, s.incarnation};
        return true;
    }

    SlotReadLease acquire_read_lease(const SlotToken& tok) noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        auto* s = validate_token_locked(tok);
        if (!s || s->releasing) return SlotReadLease{};
        ++s->active_read_leases;
        return SlotReadLease(this, tok.slot, tok.incarnation);
    }

    // Commit deferred scale pages up to `end_pos` for `tok` (0 physical bytes on untouched slots!).
    // On partial failure mid-commit: rolls back all newly mapped pages outside lock and quarantines
    // any page whose rollback unmap/free fails (charging `pending_failed_free_vram_bytes`!).
    bool commit_rows(const SlotToken& tok, uint32_t end_pos) {
        ScaleVmmCallbacks cb_copy;
        uint32_t start_page = 0;
        uint32_t target_pages = 0;
        uint64_t need_bytes = 0;

        {
            std::lock_guard<std::mutex> lk(mu_);
            auto* s = validate_token_locked(tok);
            if (!s || s->releasing || s->committing) return false;
            if (end_pos > cfg_.geom.slot_ctx) return false;
            if (end_pos <= s->committed_rows) return true;

            const uint64_t need_per_plane =
                static_cast<uint64_t>(end_pos) * cfg_.geom.scale_row_bytes_per_plane();
            target_pages = static_cast<uint32_t>(
                align_up_u64(need_per_plane, cfg_.geom.vmm_page_bytes) / cfg_.geom.vmm_page_bytes);
            start_page = static_cast<uint32_t>(s->committed_pages.size());
            if (target_pages <= start_page) {
                s->committed_rows = std::max(s->committed_rows, end_pos);
                return true;
            }

            const uint32_t delta_pages = target_pages - start_page;
            need_bytes = static_cast<uint64_t>(delta_pages) * page_bundle_bytes_;
            if (total_charged_vram_bytes_locked() + need_bytes > cfg_.vram_budget_bytes) {
                ++stats_.budget_rejections;
                return false;
            }

            ensure_spare_nodes_locked(delta_pages + 4u);
            reserved_inflight_vram_bytes_ += need_bytes;
            s->committing = true;
            cb_copy = cb_;
        }

        // Map new pages OUTSIDE `mu_`.
        struct MappedPage {
            uint32_t page_idx = 0;
            uint64_t handle = 0;
        };
        std::vector<MappedPage> mapped;
        mapped.reserve(target_pages - start_page);
        bool all_ok = true;
        for (uint32_t p = start_page; p < target_pages; ++p) {
            uint64_t h = 0;
            try {
                h = cb_copy.map_page(tok.slot, p, page_bundle_bytes_);
            } catch (...) {
                h = 0;
            }
            if (h == 0u) {
                all_ok = false;
                break;
            }
            mapped.push_back(MappedPage{p, h});
        }

        if (!all_ok) {
            // Roll back all newly mapped pages OUTSIDE `mu_`; quarantine any failed rollback!
            std::vector<QuarantineEntry> qlist;
            for (auto it = mapped.rbegin(); it != mapped.rend(); ++it) {
                bool unmapped = false;
                try {
                    unmapped = cb_copy.unmap_page(tok.slot, it->page_idx, it->handle, page_bundle_bytes_);
                } catch (...) {
                    unmapped = false;
                }
                if (!unmapped) {
                    qlist.push_back(QuarantineEntry{
                        tok.slot, it->page_idx, it->handle, page_bundle_bytes_, true, false});
                    continue;
                }
                bool freed = false;
                try {
                    freed = cb_copy.free_phys(it->handle, page_bundle_bytes_);
                } catch (...) {
                    freed = false;
                }
                if (!freed) {
                    qlist.push_back(QuarantineEntry{
                        tok.slot, it->page_idx, it->handle, page_bundle_bytes_, false, true});
                }
            }

            std::lock_guard<std::mutex> lk(mu_);
            reserved_inflight_vram_bytes_ -= need_bytes;
            slots_[tok.slot].committing = false;
            ++stats_.partial_commit_rollbacks;
            for (const auto& qe : qlist) {
                if (qe.unmap_failed) ++slots_[tok.slot].quarantined_unmap_pins;
                splice_quarantine_noexcept_locked(qe);
                stats_.pending_failed_free_vram_bytes += qe.bytes;
            }
            return false;
        }

        // Commit succeeded -> publish newly mapped pages under lock.
        std::lock_guard<std::mutex> lk(mu_);
        reserved_inflight_vram_bytes_ -= need_bytes;
        auto& s = slots_[tok.slot];
        s.committing = false;
        for (const auto& mp : mapped) s.committed_pages.push_back(mp.handle);
        const uint64_t cap_rows =
            (static_cast<uint64_t>(s.committed_pages.size()) * cfg_.geom.vmm_page_bytes) /
            cfg_.geom.scale_row_bytes_per_plane();
        s.committed_rows = static_cast<uint32_t>(std::min<uint64_t>(cfg_.geom.slot_ctx, cap_rows));
        stats_.live_committed_vram_bytes += need_bytes;
        return true;
    }

    // Release an active slot, unmapping & freeing all committed scale pages outside `mu_`.
    // Refuses fail-closed while active read leases or in-flight commits exist.
    bool release_slot(const SlotToken& tok) {
        ScaleVmmCallbacks cb_copy;
        std::vector<uint64_t> pages_to_release;
        uint64_t released_bytes = 0;

        {
            std::lock_guard<std::mutex> lk(mu_);
            auto* s = validate_token_locked(tok);
            if (!s || s->releasing || s->committing || s->active_read_leases > 0u) return false;
            ensure_spare_nodes_locked(s->committed_pages.size() + 4u);
            s->releasing = true;
            pages_to_release = std::move(s->committed_pages);
            s->committed_pages.clear();
            s->committed_rows = 0u;
            released_bytes = static_cast<uint64_t>(pages_to_release.size()) * page_bundle_bytes_;
            stats_.live_committed_vram_bytes -= released_bytes;
            // Hold bytes in inflight reservation while unmapping/freeing outside `mu_` so concurrent
            // commits cannot overshoot budget before physical memory is actually freed!
            reserved_inflight_vram_bytes_ += released_bytes;
            cb_copy = cb_;
        }

        std::vector<QuarantineEntry> qlist;
        for (uint32_t p = 0; p < static_cast<uint32_t>(pages_to_release.size()); ++p) {
            const uint64_t h = pages_to_release[p];
            bool unmapped = false;
            try {
                unmapped = cb_copy.unmap_page(tok.slot, p, h, page_bundle_bytes_);
            } catch (...) {
                unmapped = false;
            }
            if (!unmapped) {
                qlist.push_back(QuarantineEntry{tok.slot, p, h, page_bundle_bytes_, true, false});
                continue;
            }
            bool freed = false;
            try {
                freed = cb_copy.free_phys(h, page_bundle_bytes_);
            } catch (...) {
                freed = false;
            }
            if (!freed) {
                qlist.push_back(QuarantineEntry{tok.slot, p, h, page_bundle_bytes_, false, true});
            }
        }

        std::lock_guard<std::mutex> lk(mu_);
        reserved_inflight_vram_bytes_ -= released_bytes;
        auto& s = slots_[tok.slot];
        s.active = false;
        s.releasing = false;
        s.incarnation = ++next_incarnation_; // invalidate old SlotToken permanently!
        for (const auto& qe : qlist) {
            if (qe.unmap_failed) ++s.quarantined_unmap_pins;
            splice_quarantine_noexcept_locked(qe);
            stats_.pending_failed_free_vram_bytes += qe.bytes;
        }
        return true;
    }

    // Drain quarantined failed unmaps & failed physical frees once `wait_fence_fn()` confirms
    // GPU queue quiescence. Fails closed on null/empty wait callback!
    template <class WaitFenceFn>
    size_t drain_quarantine(WaitFenceFn&& wait_fence_fn) {
        ScaleVmmCallbacks cb_copy;
        std::list<QuarantineEntry> batch;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (quarantine_.empty()) return 0u;
            batch.splice(batch.end(), quarantine_);
            cb_copy = cb_;
        }

        bool has_wait = true;
        if constexpr (std::is_convertible_v<WaitFenceFn, bool>) {
            has_wait = static_cast<bool>(wait_fence_fn);
        }
        bool fence_ready = false;
        if (has_wait) {
            try { fence_ready = wait_fence_fn(); }
            catch (...) { fence_ready = false; }
        }
        if (!fence_ready) {
            std::lock_guard<std::mutex> lk(mu_);
            quarantine_.splice(quarantine_.end(), batch);
            return 0u;
        }

        size_t drained = 0;
        std::list<QuarantineEntry> keep;
        for (auto it = batch.begin(); it != batch.end();) {
            auto next = std::next(it);
            if (it->unmap_failed) {
                bool unmapped = false;
                try {
                    unmapped = cb_copy.unmap_page(it->slot, it->page_idx, it->phys_handle, it->bytes);
                } catch (...) {
                    unmapped = false;
                }
                if (!unmapped) {
                    keep.splice(keep.end(), batch, it);
                    it = next;
                    continue;
                }
                it->unmap_failed = false;
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    if (it->slot < slots_.size() && slots_[it->slot].quarantined_unmap_pins > 0u) {
                        --slots_[it->slot].quarantined_unmap_pins;
                    }
                }
            }
            bool freed = false;
            try {
                freed = cb_copy.free_phys(it->phys_handle, it->bytes);
            } catch (...) {
                freed = false;
            }
            if (!freed) {
                it->free_failed = true;
                keep.splice(keep.end(), batch, it);
                it = next;
                continue;
            }
            {
                std::lock_guard<std::mutex> lk(mu_);
                stats_.pending_failed_free_vram_bytes -= it->bytes;
            }
            ++drained;
            batch.erase(it);
            it = next;
        }

        if (!keep.empty()) {
            std::lock_guard<std::mutex> lk(mu_);
            quarantine_.splice(quarantine_.end(), keep);
        }
        return drained;
    }

    OracleStats stats() const {
        std::lock_guard<std::mutex> lk(mu_);
        OracleStats s = stats_;
        s.active_slots = 0;
        s.active_read_leases = 0;
        for (const auto& sl : slots_) {
            if (sl.active) ++s.active_slots;
            s.active_read_leases += sl.active_read_leases;
        }
        s.quarantined_entries = quarantine_.size();
        return s;
    }

    size_t spare_node_count() const {
        std::lock_guard<std::mutex> lk(mu_);
        return spare_nodes_.size();
    }

private:
    struct SlotState {
        bool active = false;
        bool committing = false;
        bool releasing = false;
        uint64_t incarnation = 0;
        uint32_t active_read_leases = 0;
        uint32_t quarantined_unmap_pins = 0;
        uint32_t committed_rows = 0;
        std::vector<uint64_t> committed_pages;
    };

    SlotState* validate_token_locked(const SlotToken& tok) noexcept {
        if (tok.slot >= slots_.size() || tok.incarnation == 0u ||
            !slots_[tok.slot].active || slots_[tok.slot].incarnation != tok.incarnation) {
            ++stats_.stale_token_rejections;
            return nullptr;
        }
        return &slots_[tok.slot];
    }

    void release_read_lease_noexcept(uint32_t slot, uint64_t expected_inc) noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        if (slot >= slots_.size() || slots_[slot].incarnation != expected_inc) return;
        if (slots_[slot].active_read_leases > 0u) --slots_[slot].active_read_leases;
    }

    void ensure_spare_nodes_locked(size_t needed) {
        while (spare_nodes_.size() < needed) spare_nodes_.emplace_back();
    }

    void splice_quarantine_noexcept_locked(const QuarantineEntry& qe) noexcept {
        if (!spare_nodes_.empty()) {
            auto it = spare_nodes_.begin();
            *it = qe;
            quarantine_.splice(quarantine_.end(), spare_nodes_, it);
            return;
        }
        try { quarantine_.push_back(qe); } catch (...) {}
    }

    uint64_t total_charged_vram_bytes_locked() const noexcept {
        return stats_.live_committed_vram_bytes + stats_.pending_failed_free_vram_bytes +
               reserved_inflight_vram_bytes_;
    }

    PolicyOracleConfig cfg_{};
    ScaleVmmCallbacks cb_{};
    uint64_t page_bundle_bytes_ = 0;
    mutable std::mutex mu_;
    std::vector<SlotState> slots_;
    std::list<QuarantineEntry> spare_nodes_;
    std::list<QuarantineEntry> quarantine_;
    OracleStats stats_{};
    uint64_t reserved_inflight_vram_bytes_ = 0;
    uint64_t next_incarnation_ = 0;
};

} // namespace b70::vmm_deferred_scale
