#pragma once
// arcane/include/runtime/vmm_deferred_scale_policy.hpp
// Issue #244: Gemma-4 wide Q8_0 KV deferred FP16 scale-plane residency policy & CPU oracle.
//
// Motivation:
//   In current arcane/src/models/gemma4_graph.hpp (L912-918, L2800-2851), VMM paged KV
//   defers physical backing ONLY for `k_q8` and `v_q8`, while `k_sc` and `v_sc` FP16 scale
//   planes are still unconditionally eagerly allocated via `d.alloc_dev<sycl::half>(sc_elems)`
//   across all `wide_slots * slot_ctx` rows (estimated 1.0-5.0 GiB idle-slot allocation even
//   with #242 SWA ring active, and up to 55 GiB without SWA ring on Gemma-4-31B).
//
// Day-1 Memory-Safety & Concurrency Invariants:
//   1. Strictly default-OFF (`B70_GEMMA4_VMM_DEFERRED_SCALES=0` default); zero hidden getenv().
//   2. Page-aligned per-slot scale VA strides (2 MiB VMM page granularity) so slots commit and
//      unmap independently with zero cross-slot aliasing.
//   3. Strict VA `(slot, page_idx)` exclusivity: any page whose unmap fails during rollback or
//      release is pinned in `page_quarantined[page_idx]`, blocking remapping, conflicting reads,
//      and slot reuse on that `(slot, page_idx)` until `drain_quarantine()` succeeds.
//   4. Private per-transaction quarantine nodes (`std::list<QuarantineEntry>`) and working vectors
//      are pre-allocated OUTSIDE `mu_` BEFORE mutating any state or charging budget; all rollback
//      and quarantine splices after mutation are strictly 0-alloc `noexcept` (zero shared spare
//      pool races, zero silently swallowed OOM tracking losses!).
//   5. Callbacks are immutable (`const ScaleVmmCallbacks cb_`) after construction and invoked
//      strictly outside `mu_`; null callbacks fail closed.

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
inline constexpr uint64_t kMinVmmPageBytes = uint64_t{4} << 10;     // 4 KiB floor
inline constexpr uint64_t kMaxVmmPageBytes = uint64_t{1} << 30;     // 1 GiB ceiling
inline constexpr uint32_t kMaxKvOwnerLayers = 1024u;
inline constexpr uint32_t kMaxKvDim = 65536u;
inline constexpr uint32_t kMaxSlotCtx = 16777216u;
inline constexpr uint32_t kMaxWideSlots = 1024u;

// Strictly default-OFF env parser for B70_GEMMA4_VMM_DEFERRED_SCALES.
inline bool parse_vmm_deferred_scales_env(const char* raw) noexcept {
    if (!raw || !*raw) return false;
    std::string s(raw);
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s == "1" || s == "on" || s == "true" || s == "yes";
}

inline constexpr bool is_power_of_two_u64(uint64_t v) noexcept {
    return v != 0u && (v & (v - 1u)) == 0u;
}

inline constexpr bool checked_add_u64(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    if (a > std::numeric_limits<uint64_t>::max() - b) return false;
    out = a + b;
    return true;
}

inline constexpr bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    if (a != 0u && b > std::numeric_limits<uint64_t>::max() / a) return false;
    out = a * b;
    return true;
}

inline constexpr bool checked_align_up_u64(uint64_t value, uint64_t align, uint64_t& out) noexcept {
    if (align == 0u) return false;
    if (align == 1u) { out = value; return true; }
    const uint64_t rem = value % align;
    if (rem == 0u) { out = value; return true; }
    return checked_add_u64(value, align - rem, out);
}

inline constexpr uint64_t align_up_u64(uint64_t value, uint64_t align) noexcept {
    uint64_t out = 0u;
    return checked_align_up_u64(value, align, out) ? out : std::numeric_limits<uint64_t>::max();
}

struct ScalePoolGeometry {
    uint32_t n_kv_owner_layers = 4;   // KV-owning layers in this scale pool (e.g. 4/5/10 global layers)
    uint32_t kv_dim = 1024;           // n_kv_heads * head_dim (must be multiple of 32 for Q8_0)
    uint32_t slot_ctx = 131072;       // configured rows per slot
    uint32_t wide_slots = 8;          // configured wide slots
    uint64_t vmm_page_bytes = kDefaultVmmPageBytes;

    bool valid() const noexcept {
        if (n_kv_owner_layers == 0u || n_kv_owner_layers > kMaxKvOwnerLayers) return false;
        if (kv_dim < 32u || kv_dim > kMaxKvDim || (kv_dim % 32u) != 0u) return false;
        if (slot_ctx == 0u || slot_ctx > kMaxSlotCtx) return false;
        if (wide_slots == 0u || wide_slots > kMaxWideSlots) return false;
        if (vmm_page_bytes < kMinVmmPageBytes || vmm_page_bytes > kMaxVmmPageBytes ||
            !is_power_of_two_u64(vmm_page_bytes)) {
            return false;
        }
        uint64_t planes = 0u, bundle = 0u, raw_stride = 0u, va_stride = 0u, eager_row = 0u, eager_slot = 0u, eager_all = 0u;
        const uint64_t row_per_plane = static_cast<uint64_t>(kv_dim / 32u) * 2u;
        if (!checked_mul_u64(2u, n_kv_owner_layers, planes)) return false;
        if (!checked_mul_u64(planes, vmm_page_bytes, bundle) || bundle == 0u) return false;
        if (!checked_mul_u64(slot_ctx, row_per_plane, raw_stride)) return false;
        if (!checked_align_up_u64(raw_stride, vmm_page_bytes, va_stride)) return false;
        if (va_stride / vmm_page_bytes > std::numeric_limits<uint32_t>::max()) return false;
        if (!checked_mul_u64(planes, row_per_plane, eager_row)) return false;
        if (!checked_mul_u64(eager_row, slot_ctx, eager_slot)) return false;
        if (!checked_mul_u64(eager_slot, wide_slots, eager_all)) return false;
        return true;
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

    // Per-plane bundled physical bytes committed for ONE active slot at `live_rows`
    // (each of the 2 * n_kv_owner_layers planes rounds up independently to vmm_page_bytes).
    uint64_t deferred_slot_physical_bytes(uint32_t live_rows) const noexcept {
        if (live_rows == 0u) return 0u;
        const uint32_t clamped = std::min(live_rows, slot_ctx);
        const uint64_t needed_per_plane = static_cast<uint64_t>(clamped) * scale_row_bytes_per_plane();
        const uint64_t pages = align_up_u64(needed_per_plane, vmm_page_bytes) / vmm_page_bytes;
        return uint64_t{2} * n_kv_owner_layers * pages * vmm_page_bytes;
    }

    // Packed per-slot scale extent physical bytes committed for ONE active slot at `live_rows`
    // (all layers' K+V scales for a row block share one contiguous 2 MiB-aligned VMM extent).
    uint64_t packed_slot_physical_bytes(uint32_t live_rows) const noexcept {
        if (live_rows == 0u) return 0u;
        const uint32_t clamped = std::min(live_rows, slot_ctx);
        const uint64_t raw_bytes = static_cast<uint64_t>(clamped) * scale_row_bytes_all_planes();
        return align_up_u64(raw_bytes, vmm_page_bytes);
    }
};

struct SlotToken {
    uint32_t slot = 0;
    uint64_t incarnation = 0;
};

struct ScaleVmmCallbacks {
    // Allocate + map one physical VMM scale page for `(slot, page_idx)`; return nonzero phys handle (0 or throw = fail).
    std::function<uint64_t(uint32_t slot, uint32_t page_idx, uint64_t bytes)> map_page;
    // Unmap a previously mapped VMM scale page (false or throw = unmap failed -> quarantine VA!).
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
};

struct OracleStats {
    uint64_t active_slots = 0;
    uint64_t active_read_leases = 0;
    uint64_t live_committed_vram_bytes = 0;
    uint64_t pending_failed_free_vram_bytes = 0;
    uint64_t quarantined_entries = 0;
    uint64_t stale_token_rejections = 0;
    uint64_t quarantined_va_rejections = 0;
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
            : owner_(o.owner_), slot_(o.slot_), incarnation_(o.incarnation_),
              committed_pages_(o.committed_pages_), committed_rows_(o.committed_rows_) {
            o.owner_ = nullptr;
            o.slot_ = 0;
            o.incarnation_ = 0;
            o.committed_pages_ = 0;
            o.committed_rows_ = 0;
        }
        SlotReadLease& operator=(SlotReadLease&& o) noexcept {
            if (this != &o) {
                release();
                owner_ = o.owner_;
                slot_ = o.slot_;
                incarnation_ = o.incarnation_;
                committed_pages_ = o.committed_pages_;
                committed_rows_ = o.committed_rows_;
                o.owner_ = nullptr;
                o.slot_ = 0;
                o.incarnation_ = 0;
                o.committed_pages_ = 0;
                o.committed_rows_ = 0;
            }
            return *this;
        }
        ~SlotReadLease() { release(); }

        bool valid() const noexcept { return owner_ != nullptr && incarnation_ != 0u && committed_pages_ > 0u; }
        uint32_t slot() const noexcept { return slot_; }
        uint64_t incarnation() const noexcept { return incarnation_; }
        uint32_t committed_pages() const noexcept { return committed_pages_; }
        uint32_t committed_rows() const noexcept { return committed_rows_; }

        void release() noexcept {
            if (owner_ && incarnation_ != 0u) {
                owner_->release_read_lease_noexcept(slot_, incarnation_);
            }
            owner_ = nullptr;
            slot_ = 0;
            incarnation_ = 0;
            committed_pages_ = 0;
            committed_rows_ = 0;
        }

    private:
        friend class DeferredScaleResidencyOracle;
        SlotReadLease(DeferredScaleResidencyOracle* owner, uint32_t slot, uint64_t inc,
                      uint32_t committed_pages, uint32_t committed_rows) noexcept
            : owner_(owner), slot_(slot), incarnation_(inc),
              committed_pages_(committed_pages), committed_rows_(committed_rows) {}
        DeferredScaleResidencyOracle* owner_ = nullptr;
        uint32_t slot_ = 0;
        uint64_t incarnation_ = 0;
        uint32_t committed_pages_ = 0;
        uint32_t committed_rows_ = 0;
    };

    DeferredScaleResidencyOracle(PolicyOracleConfig cfg, ScaleVmmCallbacks cb)
        : cfg_(cfg), cb_(std::move(cb)) {
        if (!cfg_.geom.valid()) {
            throw std::invalid_argument("DeferredScaleResidencyOracle: invalid ScalePoolGeometry");
        }
        if (!cb_.map_page || !cb_.unmap_page || !cb_.free_phys) {
            throw std::invalid_argument("DeferredScaleResidencyOracle: all ScaleVmmCallbacks must be non-null");
        }
        uint64_t planes = 0u;
        if (!checked_mul_u64(2u, cfg_.geom.n_kv_owner_layers, planes) ||
            !checked_mul_u64(planes, cfg_.geom.vmm_page_bytes, page_bundle_bytes_) ||
            page_bundle_bytes_ == 0u) {
            throw std::overflow_error("DeferredScaleResidencyOracle: page_bundle_bytes overflow");
        }
        const uint32_t max_pages = cfg_.geom.pages_per_slot_per_plane();
        slots_.resize(cfg_.geom.wide_slots);
        for (auto& s : slots_) {
            // Pre-reserve per-slot page vectors ONCE so hot commit/release never allocates under lock!
            s.committed_pages.reserve(max_pages);
            s.page_quarantined.assign(max_pages, 0u);
        }
    }

    uint64_t page_bundle_bytes() const noexcept { return page_bundle_bytes_; }

    bool is_va_quarantined(uint32_t slot, uint32_t page_idx) const {
        std::lock_guard<std::mutex> lk(mu_);
        if (slot >= slots_.size() || page_idx >= slots_[slot].page_quarantined.size()) return false;
        return slots_[slot].page_quarantined[page_idx] != 0u;
    }

    // Acquire an idle wide slot with a fresh monotonic incarnation token (0 physical pages mapped!).
    // Refuses while any VA page of the slot remains quarantined from a failed unmap.
    bool acquire_slot(uint32_t slot, SlotToken& out_token) {
        std::lock_guard<std::mutex> lk(mu_);
        if (slot >= slots_.size()) return false;
        auto& s = slots_[slot];
        if (s.active || s.releasing || s.committing || s.quarantined_unmap_pins > 0u) return false;
        s.active = true;
        s.incarnation = ++next_incarnation_;
        s.committed_pages.clear(); // keeps pre-reserved capacity
        s.committed_rows = 0u;
        out_token = SlotToken{slot, s.incarnation};
        return true;
    }

    // Refuses conflicting reads if slot is invalid, releasing, committing, uncommitted (0 pages),
    // or has quarantined VA unmap pins! Snapshots committed_pages & committed_rows so active
    // readers only ever access [0, start_page), strictly disjoint from future partial-commit rollback!
    SlotReadLease acquire_read_lease(const SlotToken& tok) noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        auto* s = validate_token_locked(tok);
        if (!s || s->releasing || s->committing) return SlotReadLease{};
        if (s->quarantined_unmap_pins > 0u) {
            ++stats_.quarantined_va_rejections;
            return SlotReadLease{};
        }
        if (s->committed_pages.empty() || s->committed_rows == 0u) return SlotReadLease{};
        ++s->active_read_leases;
        return SlotReadLease(this, tok.slot, tok.incarnation,
                             static_cast<uint32_t>(s->committed_pages.size()), s->committed_rows);
    }

    // Commit deferred scale pages up to `end_pos` for `tok` (0 physical bytes on untouched slots!).
    // Enforces VA `(slot, page_idx)` exclusivity (refuses if any target page is quarantined) and
    // pre-allocates private per-transaction quarantine nodes + buffers BEFORE mutating any state!
    bool commit_rows(const SlotToken& tok, uint32_t end_pos) {
        uint32_t start_page = 0;
        uint32_t target_pages = 0;
        uint32_t delta_pages = 0;

        // Phase 1 (read-only under lock): inspect required delta pages without mutating state.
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
            if (range_has_quarantined_va_locked(*s, start_page, target_pages)) {
                ++stats_.quarantined_va_rejections;
                return false;
            }
            delta_pages = target_pages - start_page;
            uint64_t need_bytes = 0u, charged = 0u, next_total = 0u;
            if (!checked_mul_u64(delta_pages, page_bundle_bytes_, need_bytes) ||
                !total_charged_vram_bytes_locked(charged) ||
                !checked_add_u64(charged, need_bytes, next_total) ||
                next_total > cfg_.vram_budget_bytes) {
                ++stats_.budget_rejections;
                return false;
            }
        }

        // Phase 2 (OUTSIDE lock, BEFORE mutating ANY state or charging budget):
        // Pre-allocate private per-transaction working vector AND private quarantine list nodes!
        struct MappedPage {
            uint32_t page_idx = 0;
            uint64_t handle = 0;
        };
        std::vector<MappedPage> mapped;
        mapped.reserve(delta_pages);
        std::list<QuarantineEntry> tx_qnodes;
        for (uint32_t i = 0; i < delta_pages; ++i) {
            tx_qnodes.emplace_back();
        }
        std::list<QuarantineEntry> tx_failed;

        // Phase 3 (re-validate under lock & atomically transition to committing — strictly noexcept!).
        uint64_t need_bytes = 0;
        {
            std::lock_guard<std::mutex> lk(mu_);
            auto* s = validate_token_locked(tok);
            if (!s || s->releasing || s->committing) return false;
            if (static_cast<uint32_t>(s->committed_pages.size()) != start_page) return false;
            if (range_has_quarantined_va_locked(*s, start_page, target_pages)) {
                ++stats_.quarantined_va_rejections;
                return false;
            }
            uint64_t charged = 0u, next_total = 0u;
            if (!checked_mul_u64(delta_pages, page_bundle_bytes_, need_bytes) ||
                !total_charged_vram_bytes_locked(charged) ||
                !checked_add_u64(charged, need_bytes, next_total) ||
                next_total > cfg_.vram_budget_bytes) {
                ++stats_.budget_rejections;
                return false;
            }
            reserved_inflight_vram_bytes_ += need_bytes;
            s->committing = true;
        }

        // Phase 4 (outside lock, immutable `cb_`, ZERO allocations after mutation!):
        bool all_ok = true;
        for (uint32_t p = start_page; p < target_pages; ++p) {
            uint64_t h = 0;
            try {
                h = cb_.map_page(tok.slot, p, page_bundle_bytes_);
            } catch (...) {
                h = 0;
            }
            if (h == 0u) {
                all_ok = false;
                break;
            }
            mapped.push_back(MappedPage{p, h}); // pre-reserved -> 0 alloc
        }

        if (!all_ok) {
            // Roll back in reverse using private pre-allocated `tx_qnodes` (100% noexcept, 0 alloc!).
            for (auto it = mapped.rbegin(); it != mapped.rend(); ++it) {
                bool unmapped = false;
                try {
                    unmapped = cb_.unmap_page(tok.slot, it->page_idx, it->handle, page_bundle_bytes_);
                } catch (...) {
                    unmapped = false;
                }
                if (!unmapped) {
                    append_quarantine_from_tx_noexcept(
                        tx_qnodes, tx_failed,
                        QuarantineEntry{tok.slot, it->page_idx, it->handle, page_bundle_bytes_, true, false});
                    continue;
                }
                bool freed = false;
                try {
                    freed = cb_.free_phys(it->handle, page_bundle_bytes_);
                } catch (...) {
                    freed = false;
                }
                if (!freed) {
                    append_quarantine_from_tx_noexcept(
                        tx_qnodes, tx_failed,
                        QuarantineEntry{tok.slot, it->page_idx, it->handle, page_bundle_bytes_, false, true});
                }
            }

            std::lock_guard<std::mutex> lk(mu_);
            reserved_inflight_vram_bytes_ -= need_bytes;
            auto& s = slots_[tok.slot];
            s.committing = false;
            ++stats_.partial_commit_rollbacks;
            for (const auto& qe : tx_failed) {
                if (qe.unmap_failed) {
                    s.page_quarantined[qe.page_idx] = 1u;
                    ++s.quarantined_unmap_pins;
                }
                stats_.pending_failed_free_vram_bytes += qe.bytes;
            }
            quarantine_.splice(quarantine_.end(), tx_failed); // 100% noexcept, 0 alloc, 0 lost tracking!
            return false;
        }

        // Phase 5 (publish committed pages under lock — `committed_pages` pre-reserved -> 0 alloc!).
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
    // Pre-allocates private per-transaction buffers & quarantine nodes BEFORE mutating state.
    bool release_slot(const SlotToken& tok) {
        size_t n_pages = 0;
        {
            std::lock_guard<std::mutex> lk(mu_);
            auto* s = validate_token_locked(tok);
            if (!s || s->releasing || s->committing || s->active_read_leases > 0u) return false;
            n_pages = s->committed_pages.size();
        }

        // Pre-allocate private per-transaction working vector & quarantine nodes OUTSIDE lock!
        std::vector<uint64_t> pages_to_release;
        pages_to_release.reserve(n_pages);
        std::list<QuarantineEntry> tx_qnodes;
        for (size_t i = 0; i < n_pages; ++i) {
            tx_qnodes.emplace_back();
        }
        std::list<QuarantineEntry> tx_failed;

        uint64_t released_bytes = 0;
        {
            std::lock_guard<std::mutex> lk(mu_);
            auto* s = validate_token_locked(tok);
            if (!s || s->releasing || s->committing || s->active_read_leases > 0u) return false;
            if (s->committed_pages.size() != n_pages) return false; // concurrent state change; caller may retry
            s->releasing = true;
            for (uint64_t h : s->committed_pages) pages_to_release.push_back(h); // pre-reserved -> 0 alloc
            s->committed_pages.clear(); // keeps pre-reserved capacity
            s->committed_rows = 0u;
            released_bytes = static_cast<uint64_t>(pages_to_release.size()) * page_bundle_bytes_;
            stats_.live_committed_vram_bytes -= released_bytes;
            // Hold bytes in inflight reservation until physical memory is actually freed!
            reserved_inflight_vram_bytes_ += released_bytes;
        }

        for (uint32_t p = 0; p < static_cast<uint32_t>(pages_to_release.size()); ++p) {
            const uint64_t h = pages_to_release[p];
            bool unmapped = false;
            try {
                unmapped = cb_.unmap_page(tok.slot, p, h, page_bundle_bytes_);
            } catch (...) {
                unmapped = false;
            }
            if (!unmapped) {
                append_quarantine_from_tx_noexcept(
                    tx_qnodes, tx_failed,
                    QuarantineEntry{tok.slot, p, h, page_bundle_bytes_, true, false});
                continue;
            }
            bool freed = false;
            try {
                freed = cb_.free_phys(h, page_bundle_bytes_);
            } catch (...) {
                freed = false;
            }
            if (!freed) {
                append_quarantine_from_tx_noexcept(
                    tx_qnodes, tx_failed,
                    QuarantineEntry{tok.slot, p, h, page_bundle_bytes_, false, true});
            }
        }

        std::lock_guard<std::mutex> lk(mu_);
        reserved_inflight_vram_bytes_ -= released_bytes;
        auto& s = slots_[tok.slot];
        s.active = false;
        s.releasing = false;
        s.incarnation = ++next_incarnation_; // invalidate old SlotToken permanently!
        for (const auto& qe : tx_failed) {
            if (qe.unmap_failed) {
                s.page_quarantined[qe.page_idx] = 1u;
                ++s.quarantined_unmap_pins;
            }
            stats_.pending_failed_free_vram_bytes += qe.bytes;
        }
        quarantine_.splice(quarantine_.end(), tx_failed); // 100% noexcept, 0 alloc, 0 lost tracking!
        return true;
    }

    // Drain quarantined failed unmaps & failed physical frees once `wait_fence_fn()` confirms
    // GPU queue quiescence. Checks `wait_fence_fn` BEFORE splicing `quarantine_`; fails closed on null!
    template <class WaitFenceFn>
    size_t drain_quarantine(WaitFenceFn&& wait_fence_fn) {
        if constexpr (std::is_convertible_v<WaitFenceFn, bool>) {
            if (!static_cast<bool>(wait_fence_fn)) return 0u;
        }

        std::list<QuarantineEntry> batch;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (quarantine_.empty()) return 0u;
            batch.splice(batch.end(), quarantine_); // 100% noexcept; `cb_` is immutable so no copy needed!
        }

        bool fence_ready = false;
        try { fence_ready = wait_fence_fn(); }
        catch (...) { fence_ready = false; }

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
                    unmapped = cb_.unmap_page(it->slot, it->page_idx, it->phys_handle, it->bytes);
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
                    if (it->slot < slots_.size()) {
                        auto& s = slots_[it->slot];
                        if (it->page_idx < s.page_quarantined.size()) {
                            s.page_quarantined[it->page_idx] = 0u;
                        }
                        if (s.quarantined_unmap_pins > 0u) --s.quarantined_unmap_pins;
                    }
                }
            }
            bool freed = false;
            try {
                freed = cb_.free_phys(it->phys_handle, it->bytes);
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
        std::vector<uint8_t> page_quarantined; // per-(slot, page_idx) VA exclusivity pin
    };

    static void append_quarantine_from_tx_noexcept(std::list<QuarantineEntry>& tx_pool,
                                                   std::list<QuarantineEntry>& tx_failed,
                                                   const QuarantineEntry& qe) noexcept {
        auto it = tx_pool.begin();
        *it = qe;
        tx_failed.splice(tx_failed.end(), tx_pool, it);
    }

    static bool range_has_quarantined_va_locked(const SlotState& s,
                                                uint32_t start_page,
                                                uint32_t target_pages) noexcept {
        const uint32_t lim = std::min<uint32_t>(target_pages, static_cast<uint32_t>(s.page_quarantined.size()));
        for (uint32_t p = start_page; p < lim; ++p) {
            if (s.page_quarantined[p] != 0u) return true;
        }
        return false;
    }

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

    bool total_charged_vram_bytes_locked(uint64_t& out) const noexcept {
        uint64_t t1 = 0u;
        return checked_add_u64(stats_.live_committed_vram_bytes, stats_.pending_failed_free_vram_bytes, t1) &&
               checked_add_u64(t1, reserved_inflight_vram_bytes_, out);
    }

    const PolicyOracleConfig cfg_;
    const ScaleVmmCallbacks cb_;
    uint64_t page_bundle_bytes_ = 0;
    mutable std::mutex mu_;
    std::vector<SlotState> slots_;
    std::list<QuarantineEntry> quarantine_;
    OracleStats stats_{};
    uint64_t reserved_inflight_vram_bytes_ = 0;
    uint64_t next_incarnation_ = 0;
};

} // namespace b70::vmm_deferred_scale
