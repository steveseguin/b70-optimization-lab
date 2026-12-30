#pragma once
// arcane/include/runtime/qwen4_paged_kv_slot_policy.hpp
// Issue #219: Qwen4 paged KV per-width VmmGroup + page-aligned slot_stride_rows policy & CPU oracle.
//
// Motivation:
//   In current arcane/src/models/qwen4_graph.hpp (L2671-2698, L11632-11648, L13148-13155),
//   VMM paged KV drops to a flat `n == 1` reservation whenever:
//     (A) `!same_width` (ALWAYS true on TP2+MTP where 10 trunk QSA layers have row=512 B and
//         replicated blk.40 MTP has row=1024 B), OR
//     (B) `(slot_ctx * max_row) % 2 MiB != 0` (any unaligned slot_ctx such as 131071).
//   Under `n == 1`, a 1K-token request in slot `S - 1` commits `(slot * slot_ctx + end_pos) * row`
//   across all `S - 1` preceding idle slots (1,196 MiB at 32K/S4 up to 47,660 MiB at 128K/S32
//   on TP2+MTP) and pins those pages until whole-graph `reset()`.
//
// Design & Day-1 Memory-Safety Invariants:
//   1. Strictly default-OFF (`B70_QWEN4_VMM_PER_WIDTH_GROUPS=0`); zero hidden std::getenv().
//   2. Groups KV layers deterministically by exact `row_bytes` (matching `std::map<size_t, VmmGroup>`)
//      and page-aligns each group's per-slot VA stride (`slot_stride_rows = align_up(slot_ctx*row, page)/row`),
//      so independent per-slot commit and release hold for BOTH mixed-width TP2+MTP AND arbitrary
//      unaligned `slot_ctx` (e.g. 131071).
//   3. Strict VA `(group_idx, slot, page_idx)` exclusivity tracked in oracle & verified by backend.
//   4. Immutable `const Qwen4VmmCallbacks cb_`, pre-reserved per-(slot, group) vectors, and private
//      per-transaction `std::list<QuarantineEntry>` nodes allocated OUTSIDE `mu_` BEFORE mutating any
//      state or charging budget — all rollback, release, and drain splices are 0-alloc `noexcept`.
//   5. Monotonic `SlotToken` ABA guards, RAII `SlotReadLease`, strict `pending_failed_free_vram_bytes`
//      budget charging, and fail-closed null callbacks / blank `wait_fence_fn`.

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <list>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace b70::qwen4_paged_kv {

inline constexpr uint64_t kDefaultVmmPageBytes = uint64_t{2} << 20; // 2 MiB Level Zero VMM page
inline constexpr uint64_t kMinVmmPageBytes = uint64_t{4} << 10;     // 4 KiB floor
inline constexpr uint64_t kMaxVmmPageBytes = uint64_t{1} << 30;     // 1 GiB ceiling
inline constexpr uint32_t kMaxLayers = 1024u;
inline constexpr uint32_t kMaxRowBytes = 65536u;
inline constexpr uint32_t kMaxSlotCtx = 16777216u;
inline constexpr uint32_t kMaxWideSlots = 1024u;

inline bool parse_qwen4_per_width_vmm_env(const char* raw) noexcept {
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

struct WidthGroupSpec {
    uint32_t group_idx = 0;
    uint32_t row_bytes = 0;         // bytes per token row for ONE plane (K or V)
    uint32_t layer_count = 0;       // number of layers sharing this exact row_bytes
    uint64_t slot_va_bytes = 0;     // 2 MiB-aligned VA stride per slot per plane
    uint32_t slot_stride_rows = 0;  // exact integer slot_va_bytes / row_bytes
    uint32_t pages_per_slot = 0;    // slot_va_bytes / page_bytes
    uint64_t page_bundle_bytes = 0; // 2 (K+V) * layer_count * page_bytes
};

struct Qwen4KvGeometry {
    std::vector<uint32_t> layer_row_bytes; // per-layer single-plane (K or V) bytes per row
    uint32_t wide_slots = 4;
    uint32_t slot_ctx = 32768;
    uint64_t page_bytes = kDefaultVmmPageBytes;

    bool valid() const noexcept {
        if (layer_row_bytes.empty() || layer_row_bytes.size() > kMaxLayers) return false;
        if (wide_slots == 0u || wide_slots > kMaxWideSlots) return false;
        if (slot_ctx == 0u || slot_ctx > kMaxSlotCtx) return false;
        if (page_bytes < kMinVmmPageBytes || page_bytes > kMaxVmmPageBytes ||
            !is_power_of_two_u64(page_bytes)) {
            return false;
        }
        uint64_t total_planes = 0u, max_bundle = 0u;
        if (!checked_mul_u64(2u, layer_row_bytes.size(), total_planes) ||
            !checked_mul_u64(total_planes, page_bytes, max_bundle) || max_bundle == 0u) {
            return false;
        }
        for (uint32_t r : layer_row_bytes) {
            if (r == 0u || r > kMaxRowBytes || (page_bytes % r) != 0u) return false;
            uint64_t raw_stride = 0u, va_stride = 0u;
            if (!checked_mul_u64(slot_ctx, r, raw_stride) ||
                !checked_align_up_u64(raw_stride, page_bytes, va_stride)) {
                return false;
            }
            if (va_stride / page_bytes > std::numeric_limits<uint32_t>::max()) return false;
        }
        return true;
    }

    bool same_width() const noexcept {
        if (layer_row_bytes.empty()) return false;
        const uint32_t first = layer_row_bytes.front();
        for (uint32_t r : layer_row_bytes) {
            if (r != first) return false;
        }
        return true;
    }

    uint32_t max_row_bytes() const noexcept {
        uint32_t m = 0u;
        for (uint32_t r : layer_row_bytes) m = std::max(m, r);
        return m;
    }

    // Mirrors qwen4_graph.hpp:2673-2693: drops into n == 1 flat reservation iff !same_width or
    // (slot_ctx * max_row) % page_bytes != 0.
    bool legacy_falls_back_to_flat_n1() const noexcept {
        if (!valid() || wide_slots <= 1u) return false;
        const uint64_t stride = static_cast<uint64_t>(slot_ctx) * static_cast<uint64_t>(max_row_bytes());
        return !same_width() || (stride % page_bytes) != 0u;
    }

    // Exact physically committed bytes in legacy n == 1 flat reservation when a request of `end_pos`
    // tokens runs in `slot` (each plane commits align_up((slot * slot_ctx + end_pos) * row, page_bytes)).
    uint64_t legacy_flat_committed_bytes(uint32_t slot, uint32_t end_pos) const noexcept {
        if (!valid() || slot >= wide_slots || end_pos == 0u) return 0u;
        const uint32_t clamped = std::min(end_pos, slot_ctx);
        const uint64_t flat_rows = static_cast<uint64_t>(slot) * slot_ctx + clamped;
        uint64_t total = 0u;
        for (uint32_t row : layer_row_bytes) {
            const uint64_t per_plane = align_up_u64(flat_rows * row, page_bytes);
            total += uint64_t{2} * per_plane;
        }
        return total;
    }

    // Exact live useful KV payload bytes for `end_pos` tokens in one slot (before page rounding).
    uint64_t live_useful_bytes(uint32_t end_pos) const noexcept {
        if (!valid() || end_pos == 0u) return 0u;
        const uint32_t clamped = std::min(end_pos, slot_ctx);
        uint64_t total = 0u;
        for (uint32_t row : layer_row_bytes) {
            total += uint64_t{2} * static_cast<uint64_t>(clamped) * row;
        }
        return total;
    }

    // Build deterministic per-width VMM groups sorted by `row_bytes` (eliminates both Trigger A and Trigger B).
    std::vector<WidthGroupSpec> build_width_groups() const {
        if (!valid()) throw std::invalid_argument("Qwen4KvGeometry: invalid geometry");
        std::map<uint32_t, uint32_t> counts;
        for (uint32_t r : layer_row_bytes) ++counts[r];
        std::vector<WidthGroupSpec> groups;
        groups.reserve(counts.size());
        uint32_t idx = 0u;
        for (const auto& [row, n_layers] : counts) {
            WidthGroupSpec g{};
            g.group_idx = idx++;
            g.row_bytes = row;
            g.layer_count = n_layers;
            g.slot_va_bytes = align_up_u64(static_cast<uint64_t>(slot_ctx) * row, page_bytes);
            g.slot_stride_rows = static_cast<uint32_t>(g.slot_va_bytes / row);
            g.pages_per_slot = static_cast<uint32_t>(g.slot_va_bytes / page_bytes);
            g.page_bundle_bytes = uint64_t{2} * static_cast<uint64_t>(n_layers) * page_bytes;
            groups.push_back(g);
        }
        return groups;
    }

    // Exact physically committed bytes for ONE active slot at `end_pos` under per-width VMM groups.
    uint64_t per_slot_committed_bytes(uint32_t end_pos) const {
        if (!valid() || end_pos == 0u) return 0u;
        const uint32_t clamped = std::min(end_pos, slot_ctx);
        const auto groups = build_width_groups();
        uint64_t total = 0u;
        for (const auto& g : groups) {
            const uint64_t pages = align_up_u64(static_cast<uint64_t>(clamped) * g.row_bytes, page_bytes) / page_bytes;
            total += pages * g.page_bundle_bytes;
        }
        return total;
    }
};

struct SlotToken {
    uint32_t slot = 0;
    uint64_t incarnation = 0;
};

struct Qwen4VmmCallbacks {
    // Map one physical bundle for `(group_idx, slot, page_idx)`; return nonzero phys handle (0 or throw = fail).
    std::function<uint64_t(uint32_t group_idx, uint32_t slot, uint32_t page_idx, uint64_t bytes)> map_page;
    // Unmap previously mapped `(group_idx, slot, page_idx)`; false or throw = unmap failed -> quarantine VA!
    std::function<bool(uint32_t group_idx, uint32_t slot, uint32_t page_idx, uint64_t phys_handle, uint64_t bytes)> unmap_page;
    // Free physical VRAM handle after unmap; false or throw = failed free -> retain & charge budget!
    std::function<bool(uint64_t phys_handle, uint64_t bytes)> free_phys;
};

struct QuarantineEntry {
    uint32_t group_idx = 0;
    uint32_t slot = 0;
    uint32_t page_idx = 0;
    uint64_t phys_handle = 0;
    uint64_t bytes = 0;
    bool unmap_failed = false;
    bool free_failed = false;
};

struct PolicyConfig {
    bool enabled = false; // Strictly default-OFF
    Qwen4KvGeometry geom{};
    uint64_t vram_budget_bytes = uint64_t{4} << 30;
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

class Qwen4PerWidthVmmOracle {
public:
    class SlotReadLease {
    public:
        SlotReadLease() = default;
        SlotReadLease(const SlotReadLease&) = delete;
        SlotReadLease& operator=(const SlotReadLease&) = delete;
        SlotReadLease(SlotReadLease&& o) noexcept
            : owner_(o.owner_), slot_(o.slot_), incarnation_(o.incarnation_),
              committed_rows_(o.committed_rows_) {
            o.owner_ = nullptr;
            o.slot_ = 0;
            o.incarnation_ = 0;
            o.committed_rows_ = 0;
        }
        SlotReadLease& operator=(SlotReadLease&& o) noexcept {
            if (this != &o) {
                release();
                owner_ = o.owner_;
                slot_ = o.slot_;
                incarnation_ = o.incarnation_;
                committed_rows_ = o.committed_rows_;
                o.owner_ = nullptr;
                o.slot_ = 0;
                o.incarnation_ = 0;
                o.committed_rows_ = 0;
            }
            return *this;
        }
        ~SlotReadLease() { release(); }

        bool valid() const noexcept { return owner_ != nullptr && incarnation_ != 0u && committed_rows_ > 0u; }
        uint32_t slot() const noexcept { return slot_; }
        uint64_t incarnation() const noexcept { return incarnation_; }
        uint32_t committed_rows() const noexcept { return committed_rows_; }

        void release() noexcept {
            if (owner_ && incarnation_ != 0u) {
                owner_->release_read_lease_noexcept(slot_, incarnation_);
            }
            owner_ = nullptr;
            slot_ = 0;
            incarnation_ = 0;
            committed_rows_ = 0;
        }

    private:
        friend class Qwen4PerWidthVmmOracle;
        SlotReadLease(Qwen4PerWidthVmmOracle* owner, uint32_t slot, uint64_t inc, uint32_t committed_rows) noexcept
            : owner_(owner), slot_(slot), incarnation_(inc), committed_rows_(committed_rows) {}
        Qwen4PerWidthVmmOracle* owner_ = nullptr;
        uint32_t slot_ = 0;
        uint64_t incarnation_ = 0;
        uint32_t committed_rows_ = 0;
    };

    Qwen4PerWidthVmmOracle(PolicyConfig cfg, Qwen4VmmCallbacks cb)
        : cfg_(std::move(cfg)), cb_(std::move(cb)), groups_(cfg_.geom.build_width_groups()) {
        if (!cb_.map_page || !cb_.unmap_page || !cb_.free_phys) {
            throw std::invalid_argument("Qwen4PerWidthVmmOracle: all Qwen4VmmCallbacks must be non-null");
        }
        slots_.resize(cfg_.geom.wide_slots);
        for (auto& s : slots_) {
            s.group_pages.resize(groups_.size());
            s.group_page_quarantined.resize(groups_.size());
            for (size_t g = 0; g < groups_.size(); ++g) {
                s.group_pages[g].reserve(groups_[g].pages_per_slot);
                s.group_page_quarantined[g].assign(groups_[g].pages_per_slot, 0u);
            }
        }
    }

    const std::vector<WidthGroupSpec>& width_groups() const noexcept { return groups_; }

    bool is_va_quarantined(uint32_t group_idx, uint32_t slot, uint32_t page_idx) const {
        std::lock_guard<std::mutex> lk(mu_);
        if (slot >= slots_.size() || group_idx >= groups_.size() ||
            page_idx >= slots_[slot].group_page_quarantined[group_idx].size()) {
            return false;
        }
        return slots_[slot].group_page_quarantined[group_idx][page_idx] != 0u;
    }

    uint64_t slot_committed_bytes(uint32_t slot) const {
        std::lock_guard<std::mutex> lk(mu_);
        if (slot >= slots_.size()) return 0u;
        uint64_t total = 0u;
        for (size_t g = 0; g < groups_.size(); ++g) {
            total += static_cast<uint64_t>(slots_[slot].group_pages[g].size()) * groups_[g].page_bundle_bytes;
        }
        return total;
    }

    bool acquire_slot(uint32_t slot, SlotToken& out_token) {
        std::lock_guard<std::mutex> lk(mu_);
        if (slot >= slots_.size()) return false;
        auto& s = slots_[slot];
        if (s.active || s.releasing || s.committing || s.quarantined_unmap_pins > 0u) return false;
        s.active = true;
        s.incarnation = ++next_incarnation_;
        for (auto& gp : s.group_pages) gp.clear(); // keeps pre-reserved capacity
        s.committed_rows = 0u;
        out_token = SlotToken{slot, s.incarnation};
        return true;
    }

    SlotReadLease acquire_read_lease(const SlotToken& tok) noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        auto* s = validate_token_locked(tok);
        if (!s || s->releasing || s->committing) return SlotReadLease{};
        if (s->quarantined_unmap_pins > 0u) {
            ++stats_.quarantined_va_rejections;
            return SlotReadLease{};
        }
        if (s->committed_rows == 0u) return SlotReadLease{};
        bool has_any_pages = false;
        for (const auto& gp : s->group_pages) {
            if (!gp.empty()) { has_any_pages = true; break; }
        }
        if (!has_any_pages) return SlotReadLease{};
        ++s->active_read_leases;
        return SlotReadLease(this, tok.slot, tok.incarnation, s->committed_rows);
    }

    // Atomically commit per-slot pages across ALL width groups up to `end_pos` (0 bytes on untouched slots!).
    // Pre-allocates private per-transaction plan & quarantine nodes OUTSIDE `mu_` BEFORE mutating state.
    bool commit_rows(const SlotToken& tok, uint32_t end_pos) {
        struct PagePlan {
            uint32_t group_idx = 0;
            uint32_t page_idx = 0;
            uint64_t bytes = 0;
        };

        std::vector<uint32_t> start_pages(groups_.size(), 0u);
        std::vector<uint32_t> target_pages(groups_.size(), 0u);
        size_t total_delta_pages = 0u;
        uint64_t est_need_bytes = 0u;

        // Phase 1 (read-only under lock): compute required delta pages across every width group.
        {
            std::lock_guard<std::mutex> lk(mu_);
            auto* s = validate_token_locked(tok);
            if (!s || s->releasing || s->committing) return false;
            if (end_pos > cfg_.geom.slot_ctx) return false;
            if (end_pos <= s->committed_rows) return true;

            for (size_t g = 0; g < groups_.size(); ++g) {
                const uint64_t need_per_plane = static_cast<uint64_t>(end_pos) * groups_[g].row_bytes;
                const uint32_t tgt = static_cast<uint32_t>(
                    align_up_u64(need_per_plane, cfg_.geom.page_bytes) / cfg_.geom.page_bytes);
                const uint32_t st = static_cast<uint32_t>(s->group_pages[g].size());
                start_pages[g] = st;
                target_pages[g] = std::max(st, tgt);
                if (target_pages[g] > st) {
                    if (range_has_quarantined_va_locked(*s, static_cast<uint32_t>(g), st, target_pages[g])) {
                        ++stats_.quarantined_va_rejections;
                        return false;
                    }
                    const uint32_t delta = target_pages[g] - st;
                    uint64_t grp_bytes = 0u, next_est = 0u;
                    if (!checked_mul_u64(delta, groups_[g].page_bundle_bytes, grp_bytes) ||
                        !checked_add_u64(est_need_bytes, grp_bytes, next_est)) {
                        ++stats_.budget_rejections;
                        return false;
                    }
                    total_delta_pages += delta;
                    est_need_bytes = next_est;
                }
            }
            if (total_delta_pages == 0u) {
                s->committed_rows = std::max(s->committed_rows, end_pos);
                return true;
            }
            uint64_t charged = 0u, next_total = 0u;
            if (!total_charged_vram_bytes_locked(charged) ||
                !checked_add_u64(charged, est_need_bytes, next_total) ||
                next_total > cfg_.vram_budget_bytes) {
                ++stats_.budget_rejections;
                return false;
            }
        }

        // Phase 2 (OUTSIDE lock, BEFORE any state mutation or budget charge):
        // Pre-allocate private per-transaction plan, mapped-results vector, and quarantine nodes!
        std::vector<PagePlan> plan;
        plan.reserve(total_delta_pages);
        for (size_t g = 0; g < groups_.size(); ++g) {
            for (uint32_t p = start_pages[g]; p < target_pages[g]; ++p) {
                plan.push_back(PagePlan{static_cast<uint32_t>(g), p, groups_[g].page_bundle_bytes});
            }
        }
        struct MappedPage {
            uint32_t group_idx = 0;
            uint32_t page_idx = 0;
            uint64_t handle = 0;
            uint64_t bytes = 0;
        };
        std::vector<MappedPage> mapped;
        mapped.reserve(total_delta_pages);
        std::list<QuarantineEntry> tx_qnodes;
        for (size_t i = 0; i < total_delta_pages; ++i) tx_qnodes.emplace_back();
        std::list<QuarantineEntry> tx_failed;

        // Phase 3 (re-validate under lock & enter committing state — strictly noexcept!).
        {
            std::lock_guard<std::mutex> lk(mu_);
            auto* s = validate_token_locked(tok);
            if (!s || s->releasing || s->committing) return false;
            for (size_t g = 0; g < groups_.size(); ++g) {
                if (static_cast<uint32_t>(s->group_pages[g].size()) != start_pages[g]) return false;
                if (range_has_quarantined_va_locked(*s, static_cast<uint32_t>(g), start_pages[g], target_pages[g])) {
                    ++stats_.quarantined_va_rejections;
                    return false;
                }
            }
            uint64_t charged = 0u, next_total = 0u;
            if (!total_charged_vram_bytes_locked(charged) ||
                !checked_add_u64(charged, est_need_bytes, next_total) ||
                next_total > cfg_.vram_budget_bytes) {
                ++stats_.budget_rejections;
                return false;
            }
            reserved_inflight_vram_bytes_ += est_need_bytes;
            s->committing = true;
        }

        // Phase 4 (outside lock, immutable `cb_`, ZERO allocations after mutation!).
        bool all_ok = true;
        for (const auto& pp : plan) {
            uint64_t h = 0u;
            try {
                h = cb_.map_page(pp.group_idx, tok.slot, pp.page_idx, pp.bytes);
            } catch (...) {
                h = 0u;
            }
            if (h == 0u) {
                all_ok = false;
                break;
            }
            mapped.push_back(MappedPage{pp.group_idx, pp.page_idx, h, pp.bytes}); // pre-reserved -> 0 alloc
        }

        if (!all_ok) {
            for (auto it = mapped.rbegin(); it != mapped.rend(); ++it) {
                bool unmapped = false;
                try {
                    unmapped = cb_.unmap_page(it->group_idx, tok.slot, it->page_idx, it->handle, it->bytes);
                } catch (...) {
                    unmapped = false;
                }
                if (!unmapped) {
                    append_quarantine_from_tx_noexcept(
                        tx_qnodes, tx_failed,
                        QuarantineEntry{it->group_idx, tok.slot, it->page_idx, it->handle, it->bytes, true, false});
                    continue;
                }
                bool freed = false;
                try {
                    freed = cb_.free_phys(it->handle, it->bytes);
                } catch (...) {
                    freed = false;
                }
                if (!freed) {
                    append_quarantine_from_tx_noexcept(
                        tx_qnodes, tx_failed,
                        QuarantineEntry{it->group_idx, tok.slot, it->page_idx, it->handle, it->bytes, false, true});
                }
            }

            std::lock_guard<std::mutex> lk(mu_);
            reserved_inflight_vram_bytes_ -= est_need_bytes;
            auto& s = slots_[tok.slot];
            s.committing = false;
            ++stats_.partial_commit_rollbacks;
            for (const auto& qe : tx_failed) {
                if (qe.unmap_failed) {
                    s.group_page_quarantined[qe.group_idx][qe.page_idx] = 1u;
                    ++s.quarantined_unmap_pins;
                }
                stats_.pending_failed_free_vram_bytes += qe.bytes;
            }
            quarantine_.splice(quarantine_.end(), tx_failed); // 100% noexcept, 0 alloc!
            return false;
        }

        // Phase 5 (publish committed pages under lock — pre-reserved -> 0 alloc!).
        std::lock_guard<std::mutex> lk(mu_);
        reserved_inflight_vram_bytes_ -= est_need_bytes;
        auto& s = slots_[tok.slot];
        s.committing = false;
        for (const auto& mp : mapped) s.group_pages[mp.group_idx].push_back(mp.handle);
        s.committed_rows = std::max(s.committed_rows, end_pos);
        stats_.live_committed_vram_bytes += est_need_bytes;
        return true;
    }

    // Independently release ONLY `tok.slot` across all width groups (never touches other active slots!).
    bool release_slot(const SlotToken& tok) {
        size_t total_pages = 0u;
        {
            std::lock_guard<std::mutex> lk(mu_);
            auto* s = validate_token_locked(tok);
            if (!s || s->releasing || s->committing || s->active_read_leases > 0u) return false;
            for (const auto& gp : s->group_pages) total_pages += gp.size();
        }

        struct RelPage {
            uint32_t group_idx = 0;
            uint32_t page_idx = 0;
            uint64_t handle = 0;
            uint64_t bytes = 0;
        };
        std::vector<RelPage> pages_to_release;
        pages_to_release.reserve(total_pages);
        std::list<QuarantineEntry> tx_qnodes;
        for (size_t i = 0; i < total_pages; ++i) tx_qnodes.emplace_back();
        std::list<QuarantineEntry> tx_failed;

        uint64_t released_bytes = 0u;
        {
            std::lock_guard<std::mutex> lk(mu_);
            auto* s = validate_token_locked(tok);
            if (!s || s->releasing || s->committing || s->active_read_leases > 0u) return false;
            size_t cur_pages = 0u;
            for (const auto& gp : s->group_pages) cur_pages += gp.size();
            if (cur_pages != total_pages) return false;
            s->releasing = true;
            for (size_t g = 0; g < groups_.size(); ++g) {
                for (uint32_t p = 0; p < static_cast<uint32_t>(s->group_pages[g].size()); ++p) {
                    pages_to_release.push_back(RelPage{
                        static_cast<uint32_t>(g), p, s->group_pages[g][p], groups_[g].page_bundle_bytes});
                    released_bytes += groups_[g].page_bundle_bytes;
                }
                s->group_pages[g].clear(); // keeps pre-reserved capacity
            }
            s->committed_rows = 0u;
            stats_.live_committed_vram_bytes -= released_bytes;
            reserved_inflight_vram_bytes_ += released_bytes;
        }

        for (const auto& rp : pages_to_release) {
            bool unmapped = false;
            try {
                unmapped = cb_.unmap_page(rp.group_idx, tok.slot, rp.page_idx, rp.handle, rp.bytes);
            } catch (...) {
                unmapped = false;
            }
            if (!unmapped) {
                append_quarantine_from_tx_noexcept(
                    tx_qnodes, tx_failed,
                    QuarantineEntry{rp.group_idx, tok.slot, rp.page_idx, rp.handle, rp.bytes, true, false});
                continue;
            }
            bool freed = false;
            try {
                freed = cb_.free_phys(rp.handle, rp.bytes);
            } catch (...) {
                freed = false;
            }
            if (!freed) {
                append_quarantine_from_tx_noexcept(
                    tx_qnodes, tx_failed,
                    QuarantineEntry{rp.group_idx, tok.slot, rp.page_idx, rp.handle, rp.bytes, false, true});
            }
        }

        std::lock_guard<std::mutex> lk(mu_);
        reserved_inflight_vram_bytes_ -= released_bytes;
        auto& s = slots_[tok.slot];
        s.active = false;
        s.releasing = false;
        s.incarnation = ++next_incarnation_;
        for (const auto& qe : tx_failed) {
            if (qe.unmap_failed) {
                s.group_page_quarantined[qe.group_idx][qe.page_idx] = 1u;
                ++s.quarantined_unmap_pins;
            }
            stats_.pending_failed_free_vram_bytes += qe.bytes;
        }
        quarantine_.splice(quarantine_.end(), tx_failed); // 100% noexcept, 0 alloc!
        return true;
    }

    template <class WaitFenceFn>
    size_t drain_quarantine(WaitFenceFn&& wait_fence_fn) {
        if constexpr (std::is_convertible_v<WaitFenceFn, bool>) {
            if (!static_cast<bool>(wait_fence_fn)) return 0u;
        }

        std::list<QuarantineEntry> batch;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (quarantine_.empty()) return 0u;
            batch.splice(batch.end(), quarantine_);
        }

        bool fence_ready = false;
        try { fence_ready = wait_fence_fn(); }
        catch (...) { fence_ready = false; }

        if (!fence_ready) {
            std::lock_guard<std::mutex> lk(mu_);
            quarantine_.splice(quarantine_.end(), batch);
            return 0u;
        }

        size_t drained = 0u;
        std::list<QuarantineEntry> keep;
        for (auto it = batch.begin(); it != batch.end();) {
            auto next = std::next(it);
            if (it->unmap_failed) {
                bool unmapped = false;
                try {
                    unmapped = cb_.unmap_page(it->group_idx, it->slot, it->page_idx, it->phys_handle, it->bytes);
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
                    if (it->slot < slots_.size() && it->group_idx < groups_.size()) {
                        auto& s = slots_[it->slot];
                        if (it->page_idx < s.group_page_quarantined[it->group_idx].size()) {
                            s.group_page_quarantined[it->group_idx][it->page_idx] = 0u;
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
        s.active_slots = 0u;
        s.active_read_leases = 0u;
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
        std::vector<std::vector<uint64_t>> group_pages;
        std::vector<std::vector<uint8_t>> group_page_quarantined;
    };

    static void append_quarantine_from_tx_noexcept(std::list<QuarantineEntry>& tx_pool,
                                                   std::list<QuarantineEntry>& tx_failed,
                                                   const QuarantineEntry& qe) noexcept {
        auto it = tx_pool.begin();
        *it = qe;
        tx_failed.splice(tx_failed.end(), tx_pool, it);
    }

    static bool range_has_quarantined_va_locked(const SlotState& s,
                                                uint32_t group_idx,
                                                uint32_t start_page,
                                                uint32_t target_pages) noexcept {
        const auto& qv = s.group_page_quarantined[group_idx];
        const uint32_t lim = std::min<uint32_t>(target_pages, static_cast<uint32_t>(qv.size()));
        for (uint32_t p = start_page; p < lim; ++p) {
            if (qv[p] != 0u) return true;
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

    const PolicyConfig cfg_;
    const Qwen4VmmCallbacks cb_;
    const std::vector<WidthGroupSpec> groups_;
    mutable std::mutex mu_;
    std::vector<SlotState> slots_;
    std::list<QuarantineEntry> quarantine_;
    OracleStats stats_{};
    uint64_t reserved_inflight_vram_bytes_ = 0u;
    uint64_t next_incarnation_ = 0u;
};

} // namespace b70::qwen4_paged_kv
