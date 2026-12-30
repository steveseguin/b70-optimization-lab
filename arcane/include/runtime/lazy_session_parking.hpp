#pragma once
// runtime/lazy_session_parking.hpp — Lazy Incremental Muse Session Parking
// (Stage 1 CPU Oracle & Screen, issue #635; upstream xe-serve #435 lineage_parking.hpp pattern).
//
// Pure C++20 stdlib header (zero SYCL, zero env reads in core coordinator, zero GPU TU coupling).
//
// Core idea:
//   Instead of eagerly D2H-copying an inactive Muse session's entire global full-attention KV cache
//   plus mirrored SWA ring the instant it goes idle, lazy parking leaves all KV rows resident in
//   VRAM (`ParkedInVram` -> 0 bytes D2H on park, 0 bytes H2D on fast resume when un-overwritten!).
//   ONLY when another active request actually needs to overwrite a specific global KV page (or SWA
//   ring slot) does the coordinator perform a bounded incremental delta D2H spill of JUST those
//   overwritten global rows (and exact dual-half SWA ring preservation when SWA slot is reclaimed).
//
// Exact Muse-1.5-30B geometry:
//   - 52 layers total = 13 global full-attention layers + 39 SWA layers.
//   - Mirrored SWA ring: W = 2048, cap = next_pow2(2048 + 256) = 4096 -> 8192 mirrored ring rows
//     (`lower [0, 4096)` + `upper_mirror [4096, 8192)`).
//   - n_kv_heads = 2, head_dim = 128 -> FP16 K+V = 1024 B/tok/layer aggregate (512 B/tok/layer/rank TP2).
//   - Mirrored SWA ring size = 39 * 8192 * 1024 B = 327,155,712 B = 312.0 MiB aggregate (156.0 MiB/rank TP2).
//
// Day-1 Memory-Safety & Concurrency Invariants:
//   1. Default-OFF runtime toggle (`B70_LAZY_SESSION_PARKING=0` default); core class never reads env vars.
//   2. Pre-allocated `std::list` rollback & quarantine nodes BEFORE any DMA / state mutation so
//      failure quarantine splice is strictly 0-alloc noexcept under host std::bad_alloc.
//   3. Copy callbacks (`CopyD2HFn` / `CopyH2DFn` / `AllocHostFn` / `FreeHostFn`) are copied under lock
//      and invoked BEFORE committing mutating state transitions (and never while holding `mu_`).
//   4. Nonzero partial/failed DMA/BCS fences are QUARANTINED BEFORE ANY overwrite or free:
//      - Physical VRAM page / SWA slot stays `Quarantined` (never handed to another active request!)
//        and charges `pending_failed_free_vram_bytes` until fence completion is established.
//      - Host spill buffer stays retained and charges `pending_failed_free_host_bytes` until fence
//        completion + successful host free (failed host free keeps charging host budget!).
//   5. Monotonic `session_incarnation` & `lease_seq` ABA guards reject every stale handle fail-closed.
//   6. Explicit dual-half SWA ring (`lower_half_hash` == `upper_mirror_half_hash`) preservation & check.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <limits>
#include <list>
#include <mutex>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace b70::parking {

// ---- Default-OFF feature gate (B70_LAZY_SESSION_PARKING) ----
inline bool parse_lazy_session_parking(const char* value, bool default_on = false) noexcept {
    if (!value) return default_on;
    std::string_view s(value);
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t' || s.front() == '\n' || s.front() == '\r'))
        s.remove_prefix(1);
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\n' || s.back() == '\r'))
        s.remove_suffix(1);
    if (s.empty()) return default_on;
    if (s == "1" || s == "true" || s == "on" || s == "yes") return true;
    if (s == "0" || s == "false" || s == "off" || s == "no") return false;
    return default_on;
}

inline bool parse_lazy_session_parking_env() noexcept {
    return parse_lazy_session_parking(std::getenv("B70_LAZY_SESSION_PARKING"), /*default_on=*/false);
}

// ---- Exact Muse-1.5-30B KV & Mirrored SWA Ring Geometry ----
struct MuseKvGeometry {
    uint32_t n_layers = 52;
    uint32_t n_global_layers = 13;
    uint32_t n_swa_layers = 39;
    uint32_t swa_window = 2048;
    uint32_t swa_cap = 4096;        // next_pow2(2048 + 256)
    uint32_t swa_ring_rows = 8192;  // mirrored dual-half ring: [0, 4096) + [4096, 8192)
    uint32_t n_kv_heads = 2;
    uint32_t head_dim = 128;
    uint32_t kv_elem_bytes = 2;     // FP16 = 2 bytes; Q8_0 override via bytes_per_tok_layer_override
    uint32_t tp_ranks = 2;
    uint32_t page_tokens = 256;     // global full-attention KV page granularity

    uint64_t bytes_per_tok_layer_agg() const noexcept {
        // K + V tensors across all KV heads.
        return static_cast<uint64_t>(2u) * n_kv_heads * head_dim * kv_elem_bytes;
    }
    uint64_t bytes_per_tok_layer_rank() const noexcept {
        return bytes_per_tok_layer_agg() / std::max<uint32_t>(tp_ranks, 1u);
    }
    uint64_t global_page_bytes_agg() const noexcept {
        return static_cast<uint64_t>(n_global_layers) * page_tokens * bytes_per_tok_layer_agg();
    }
    uint64_t global_page_bytes_rank() const noexcept {
        return global_page_bytes_agg() / std::max<uint32_t>(tp_ranks, 1u);
    }
    uint64_t global_kv_bytes_agg(uint32_t seq_len) const noexcept {
        return static_cast<uint64_t>(n_global_layers) * seq_len * bytes_per_tok_layer_agg();
    }
    uint64_t global_kv_bytes_rank(uint32_t seq_len) const noexcept {
        return global_kv_bytes_agg(seq_len) / std::max<uint32_t>(tp_ranks, 1u);
    }
    // Exact mirrored 8192-row SWA ring bytes: 39 * 8192 * 1024 = 327,155,712 B = 312.0 MiB agg (156.0 MiB/rank TP2).
    uint64_t swa_ring_bytes_agg() const noexcept {
        return static_cast<uint64_t>(n_swa_layers) * swa_ring_rows * bytes_per_tok_layer_agg();
    }
    uint64_t swa_ring_bytes_rank() const noexcept {
        return swa_ring_bytes_agg() / std::max<uint32_t>(tp_ranks, 1u);
    }
    uint64_t swa_half_bytes_agg() const noexcept {
        return swa_ring_bytes_agg() / 2u;
    }
};

// Monotonic ABA-safe session handle.
struct SessionHandle {
    uint64_t session_id = 0;
    uint64_t session_incarnation = 0;
    uint64_t lease_seq = 0;
};

enum class SessionState : uint8_t {
    Active = 0,
    Parked = 1,
    Resuming = 2,
    Evicted = 3,
    Closed = 4,
};

enum class PageResidency : uint8_t {
    LiveInVram = 0,       // owned by active session in VRAM
    ParkedInVram = 1,     // parked session; still resident in VRAM (0 bytes D2H!)
    SpilledToHost = 2,    // overwritten in VRAM; saved incrementally to host RAM
    Quarantined = 3,      // DMA/BCS fence failed or unknown; cannot overwrite or reuse
};

// Explicit dual-half mirrored SWA ring snapshot descriptor ([0, cap) + [cap, 2*cap)).
struct SwaRingState {
    int32_t vram_swa_slot = -1; // >= 0 if resident in VRAM
    PageResidency residency = PageResidency::LiveInVram;
    uint64_t lower_half_fingerprint = 0;        // rows [0, swa_cap)
    uint64_t upper_mirror_half_fingerprint = 0; // rows [swa_cap, 2*swa_cap) — MUST equal lower_half_fingerprint
    uint64_t host_buf_id = 0;                   // nonzero when spilled to host
    uint64_t spilled_bytes = 0;
    uint32_t h2d_source_pins = 0;               // active failed/undrained H2D fences still reading host_buf_id
    bool dual_half_mirror_verified() const noexcept {
        return lower_half_fingerprint != 0u && lower_half_fingerprint == upper_mirror_half_fingerprint;
    }
};

struct GlobalPageMeta {
    uint32_t logical_page_idx = 0;
    int32_t vram_page_id = -1;   // >= 0 when resident in VRAM
    PageResidency residency = PageResidency::LiveInVram;
    uint64_t content_fingerprint = 0;
    uint64_t host_buf_id = 0;
    uint64_t bytes = 0;
    uint32_t h2d_source_pins = 0; // active failed/undrained H2D fences still reading host_buf_id
};

// DMA/BCS transfer result returned by injected copy callbacks (0 = clean completion; nonzero = partial/failed fence).
struct DmaResult {
    int32_t status = 0; // 0 = OK; nonzero = partial/failed DMA/BCS fence -> MUST quarantine!
    uint64_t partial_fence_id = 0;
};

struct ParkingCallbacks {
    // Allocate a host buffer of `bytes` and return a nonzero buffer ID (0 or throw = host OOM).
    std::function<uint64_t(uint64_t bytes)> alloc_host;
    // Free a previously allocated host buffer (return false or throw = failed free -> retain & charge!).
    std::function<bool(uint64_t host_buf_id, uint64_t bytes)> free_host;
    // D2H copy of a single global KV page or dual-half SWA ring.
    std::function<DmaResult(uint64_t host_buf_id, int32_t vram_slot_or_page, uint64_t bytes, bool is_swa)> copy_d2h;
    // H2D restore of a single global KV page or dual-half SWA ring.
    std::function<DmaResult(int32_t vram_slot_or_page, uint64_t host_buf_id, uint64_t bytes, bool is_swa)> copy_h2d;
};

struct QuarantineRecord {
    uint64_t fence_id = 0;             // 0 when completion_unknown == true (never fabricated!)
    uint64_t host_buf_id = 0;          // nonzero when quarantine owns host free directly
    uint64_t host_bytes = 0;
    int32_t vram_id = -1;              // physical global page id or SWA slot id
    uint64_t vram_bytes = 0;
    bool is_swa = false;
    bool dma_unknown = false;          // true if DMA/BCS fence has not yet drained
    bool completion_unknown = false;   // true if post-throw/null fence_id -> requires explicit full drain (wait(0))
    bool free_failed = false;          // true if free_host failed after DMA drained
    // Failed-resume H2D source read-pin ref: keeps session-owned host source pinned against close/re-resume/free
    // until this H2D fence drains, then unpins so the session releases the source strictly ONCE!
    bool is_h2d_source_pin = false;
    uint64_t source_session_id = 0;
    uint64_t source_incarnation = 0;
    uint32_t source_logical_page_idx = 0;
    uint64_t pinned_source_host_buf_id = 0;
    uint64_t pinned_source_bytes = 0;
};

struct ParkingConfig {
    MuseKvGeometry geom{};
    uint32_t vram_global_page_pool = 256; // physical global KV pages in VRAM
    uint32_t vram_swa_slot_pool = 4;      // physical mirrored 8192-row SWA slots in VRAM
    uint64_t host_budget_bytes = uint64_t(4) << 30; // 4 GiB host spill budget
    uint32_t prealloc_spare_nodes = 128;  // pre-allocated std::list quarantine nodes
};

struct ParkingStats {
    uint64_t active_sessions = 0;
    uint64_t parked_sessions = 0;
    uint64_t active_read_leases = 0;
    uint64_t total_parks = 0;
    uint64_t zero_copy_resumes = 0;
    uint64_t delta_resumes = 0;
    uint64_t d2h_bytes_written = 0;
    uint64_t h2d_bytes_restored = 0;
    uint64_t global_pages_spilled = 0;
    uint64_t swa_rings_spilled = 0;
    uint64_t live_host_spill_bytes = 0;
    uint64_t pinned_h2d_source_host_bytes = 0;
    uint64_t pending_failed_free_host_bytes = 0;
    uint64_t pending_failed_free_vram_bytes = 0;
    uint64_t quarantined_entries = 0;
    uint64_t stale_handle_rejections = 0;
};

struct ResumeReport {
    bool ok = false;
    bool zero_copy = false;
    SessionHandle new_handle{};
    uint32_t pages_already_in_vram = 0;
    uint32_t pages_restored_h2d = 0;
    bool swa_restored_h2d = false;
    bool swa_dual_half_verified = false;
    uint64_t h2d_bytes = 0;
};

struct ReclaimReport {
    bool ok = false;
    int32_t reclaimed_vram_id = -1;
    bool triggered_delta_d2h = false;
    bool quarantined_on_dma_fail = false;
    uint64_t d2h_bytes = 0;
};

class LazySessionParkingCoordinator {
public:
    // Move-only RAII read lease pinning an active session so park_session() / close_session()
    // cannot move or free VRAM pages while an active reader holds a lease. Bound to immutable
    // `session_incarnation` so lease_seq updates never strand the pin (#635 Wave BV self-audit).
    class SessionReadLease {
    public:
        SessionReadLease() = default;
        SessionReadLease(const SessionReadLease&) = delete;
        SessionReadLease& operator=(const SessionReadLease&) = delete;
        SessionReadLease(SessionReadLease&& o) noexcept
            : owner_(o.owner_), session_id_(o.session_id_), incarnation_(o.incarnation_) {
            o.owner_ = nullptr;
            o.session_id_ = 0u;
            o.incarnation_ = 0u;
        }
        SessionReadLease& operator=(SessionReadLease&& o) noexcept {
            if (this != &o) {
                release();
                owner_ = o.owner_;
                session_id_ = o.session_id_;
                incarnation_ = o.incarnation_;
                o.owner_ = nullptr;
                o.session_id_ = 0u;
                o.incarnation_ = 0u;
            }
            return *this;
        }
        ~SessionReadLease() { release(); }

        bool valid() const noexcept { return owner_ != nullptr && session_id_ != 0u; }
        uint64_t session_id() const noexcept { return session_id_; }
        uint64_t session_incarnation() const noexcept { return incarnation_; }

        void release() noexcept {
            if (owner_ && session_id_ != 0u) {
                owner_->release_session_read_lease_noexcept(session_id_, incarnation_);
            }
            owner_ = nullptr;
            session_id_ = 0u;
            incarnation_ = 0u;
        }

    private:
        friend class LazySessionParkingCoordinator;
        SessionReadLease(LazySessionParkingCoordinator* owner, uint64_t sid, uint64_t inc) noexcept
            : owner_(owner), session_id_(sid), incarnation_(inc) {}

        LazySessionParkingCoordinator* owner_ = nullptr;
        uint64_t session_id_ = 0u;
        uint64_t incarnation_ = 0u;
    };

    LazySessionParkingCoordinator(ParkingConfig cfg, ParkingCallbacks cb)
        : cfg_(cfg), cb_(std::move(cb)) {
        if (cfg_.vram_global_page_pool == 0u || cfg_.vram_swa_slot_pool == 0u) {
            throw std::invalid_argument("LazySessionParkingCoordinator: VRAM pool sizes must be >= 1");
        }
        if (cfg_.geom.swa_ring_rows != 2u * cfg_.geom.swa_cap) {
            throw std::invalid_argument("LazySessionParkingCoordinator: SWA ring must be 2 * swa_cap mirrored rows");
        }
        // Fail closed up front if any required DMA/host callback is null (never fake zero-copy success!).
        if (!cb_.alloc_host || !cb_.free_host || !cb_.copy_d2h || !cb_.copy_h2d) {
            throw std::invalid_argument("LazySessionParkingCoordinator: all ParkingCallbacks must be non-null");
        }
        vram_pages_.resize(cfg_.vram_global_page_pool);
        for (uint32_t i = 0; i < cfg_.vram_global_page_pool; ++i) {
            vram_pages_[i].vram_id = static_cast<int32_t>(i);
        }
        vram_swa_slots_.resize(cfg_.vram_swa_slot_pool);
        for (uint32_t i = 0; i < cfg_.vram_swa_slot_pool; ++i) {
            vram_swa_slots_[i].vram_id = static_cast<int32_t>(i);
        }
        ensure_spare_nodes_locked(cfg_.prealloc_spare_nodes);
    }

    // Acquire an RAII read lease on an Active session; prevents parking or closing until released!
    SessionReadLease acquire_session_read_lease(const SessionHandle& handle) noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        auto* rec = validate_handle_locked(handle, SessionState::Active);
        if (!rec) return SessionReadLease{};
        ++rec->active_read_leases;
        return SessionReadLease(this, rec->session_id, rec->incarnation);
    }

    // Create an active Muse session occupying `n_global_pages` physical global KV pages + 1 mirrored SWA slot.
    SessionHandle create_active_session(uint64_t session_id,
                                        uint32_t n_global_pages,
                                        uint64_t swa_mirror_fingerprint) {
        if (session_id == 0u || swa_mirror_fingerprint == 0u) {
            throw std::invalid_argument("create_active_session: nonzero session_id and SWA fingerprint required");
        }
        std::lock_guard<std::mutex> lk(mu_);
        ensure_spare_nodes_locked(n_global_pages + 4u);

        auto it = sessions_.find(session_id);
        if (it != sessions_.end() && (it->second.state == SessionState::Active || it->second.state == SessionState::Parked)) {
            throw std::invalid_argument("create_active_session: session_id already live");
        }

        // Find 1 free physical SWA slot and `n_global_pages` free physical global KV pages.
        int32_t free_swa = find_free_swa_slot_locked();
        if (free_swa < 0) {
            throw std::runtime_error("create_active_session: no free VRAM SWA slot (reclaim parked slot first)");
        }
        std::vector<int32_t> free_pages;
        free_pages.reserve(n_global_pages);
        for (uint32_t i = 0; i < vram_pages_.size() && free_pages.size() < n_global_pages; ++i) {
            if (vram_pages_[i].state == PhysSlotState::Free) {
                free_pages.push_back(static_cast<int32_t>(i));
            }
        }
        if (free_pages.size() < n_global_pages) {
            throw std::runtime_error("create_active_session: insufficient free VRAM global pages");
        }

        const uint64_t inc = ++next_incarnation_;
        const uint64_t seq = ++next_lease_seq_;

        SessionRecord rec{};
        rec.session_id = session_id;
        rec.incarnation = inc;
        rec.lease_seq = seq;
        rec.state = SessionState::Active;
        rec.swa.vram_swa_slot = free_swa;
        rec.swa.residency = PageResidency::LiveInVram;
        rec.swa.lower_half_fingerprint = swa_mirror_fingerprint;
        rec.swa.upper_mirror_half_fingerprint = swa_mirror_fingerprint;

        const uint64_t pbytes = cfg_.geom.global_page_bytes_agg();
        rec.global_pages.reserve(n_global_pages);
        for (uint32_t p = 0; p < n_global_pages; ++p) {
            const int32_t phys = free_pages[p];
            vram_pages_[static_cast<size_t>(phys)].state = PhysSlotState::ActiveOwned;
            vram_pages_[static_cast<size_t>(phys)].owner_session_id = session_id;
            vram_pages_[static_cast<size_t>(phys)].owner_incarnation = inc;
            vram_pages_[static_cast<size_t>(phys)].logical_page_idx = p;

            GlobalPageMeta pm{};
            pm.logical_page_idx = p;
            pm.vram_page_id = phys;
            pm.residency = PageResidency::LiveInVram;
            pm.content_fingerprint = (session_id * 0x9E3779B97F4A7C15ULL) ^ (inc << 16) ^ (p + 1u);
            pm.bytes = pbytes;
            rec.global_pages.push_back(pm);
        }

        vram_swa_slots_[static_cast<size_t>(free_swa)].state = PhysSlotState::ActiveOwned;
        vram_swa_slots_[static_cast<size_t>(free_swa)].owner_session_id = session_id;
        vram_swa_slots_[static_cast<size_t>(free_swa)].owner_incarnation = inc;

        sessions_[session_id] = std::move(rec);
        return SessionHandle{session_id, inc, seq};
    }

    // Lazily park an active session: ZERO bytes D2H! Leaves all global KV pages + mirrored SWA ring
    // resident in VRAM (`ParkedInVram`) until another active request actually overwrites a page/slot.
    bool park_session(const SessionHandle& handle, SessionHandle* out_parked_handle = nullptr) {
        std::lock_guard<std::mutex> lk(mu_);
        auto* rec = validate_handle_locked(handle, SessionState::Active);
        if (!rec) return false;
        if (rec->active_read_leases > 0u) return false; // cannot park while active readers hold lease!
        if (!rec->swa.dual_half_mirror_verified()) return false;

        rec->lease_seq = ++next_lease_seq_;
        rec->state = SessionState::Parked;
        rec->park_order = ++next_park_order_;

        for (auto& pm : rec->global_pages) {
            if (pm.residency == PageResidency::LiveInVram && pm.vram_page_id >= 0) {
                pm.residency = PageResidency::ParkedInVram;
                vram_pages_[static_cast<size_t>(pm.vram_page_id)].state = PhysSlotState::ParkedResident;
            }
        }
        if (rec->swa.residency == PageResidency::LiveInVram && rec->swa.vram_swa_slot >= 0) {
            rec->swa.residency = PageResidency::ParkedInVram;
            vram_swa_slots_[static_cast<size_t>(rec->swa.vram_swa_slot)].state = PhysSlotState::ParkedResident;
        }
        ++stats_.total_parks;
        if (out_parked_handle) {
            *out_parked_handle = SessionHandle{rec->session_id, rec->incarnation, rec->lease_seq};
        }
        return true;
    }

    // Incremental overwrite-triggered delta D2H: reclaim ONE physical global KV page currently held by
    // a parked session (`ParkedResident`) so another active request can overwrite it!
    //   - Spills ONLY this single page (`global_page_bytes_agg`), NEVER the rest of the parked session!
    //   - Copies callbacks BEFORE state mutation and executes alloc_host + copy_d2h outside `mu_`.
    //   - On nonzero DMA/BCS fence or exception: QUARANTINES both the physical VRAM page AND the host
    //     buffer using pre-allocated std::list nodes BEFORE any overwrite or free, charging both
    //     `pending_failed_free_host_bytes` and `pending_failed_free_vram_bytes`!
    ReclaimReport reclaim_one_parked_global_page(int32_t preferred_vram_page = -1) {
        ReclaimReport rep{};
        ParkingCallbacks cb_copy;
        uint64_t target_session_id = 0;
        uint64_t target_inc = 0;
        uint32_t target_logical_page = 0;
        int32_t phys_id = -1;
        uint64_t page_bytes = cfg_.geom.global_page_bytes_agg();

        {
            std::lock_guard<std::mutex> lk(mu_);
            ensure_spare_nodes_locked(4u);

            // Pick preferred or oldest-parked resident global page.
            if (preferred_vram_page >= 0 && static_cast<size_t>(preferred_vram_page) < vram_pages_.size()) {
                const auto& vp = vram_pages_[static_cast<size_t>(preferred_vram_page)];
                if (vp.state == PhysSlotState::ParkedResident) {
                    phys_id = preferred_vram_page;
                }
            }
            if (phys_id < 0) {
                uint64_t best_order = std::numeric_limits<uint64_t>::max();
                for (const auto& vp : vram_pages_) {
                    if (vp.state != PhysSlotState::ParkedResident) continue;
                    auto sit = sessions_.find(vp.owner_session_id);
                    if (sit != sessions_.end() && sit->second.incarnation == vp.owner_incarnation &&
                        sit->second.park_order < best_order) {
                        best_order = sit->second.park_order;
                        phys_id = vp.vram_id;
                    }
                }
            }
            if (phys_id < 0) return rep;

            // Strict host budget check INCLUDING retained pending_failed_free_host_bytes & in-flight reservations!
            if (total_charged_host_bytes_locked() + page_bytes > cfg_.host_budget_bytes) {
                return rep;
            }
            reserved_inflight_host_bytes_ += page_bytes;

            auto& vp = vram_pages_[static_cast<size_t>(phys_id)];
            vp.state = PhysSlotState::DmaInFlight;
            target_session_id = vp.owner_session_id;
            target_inc = vp.owner_incarnation;
            target_logical_page = vp.logical_page_idx;
            cb_copy = cb_; // copy callbacks BEFORE unlocking / state mutation!
        }

        // Execute host allocation + incremental delta D2H OUTSIDE mutex!
        uint64_t host_buf = 0;
        DmaResult dma{0, 0};
        bool dma_ok = false;
        try {
            host_buf = cb_copy.alloc_host ? cb_copy.alloc_host(page_bytes) : 0u;
            if (host_buf != 0u) {
                if (!cb_copy.copy_d2h) {
                    dma = DmaResult{-1, 0};
                    dma_ok = false;
                } else {
                    dma = cb_copy.copy_d2h(host_buf, phys_id, page_bytes, /*is_swa=*/false);
                    dma_ok = (dma.status == 0);
                }
            }
        } catch (...) {
            dma.status = -1;
            dma_ok = false;
        }

        std::lock_guard<std::mutex> lk(mu_);
        reserved_inflight_host_bytes_ -= page_bytes;
        auto& vp = vram_pages_[static_cast<size_t>(phys_id)];

        if (!dma_ok) {
            if (host_buf == 0u) {
                // Host allocation failed BEFORE DMA submission -> restore page back to ParkedResident safely!
                vp.state = PhysSlotState::ParkedResident;
                return rep;
            }
            // Nonzero DMA/BCS fence -> QUARANTINE VRAM page + host buffer BEFORE ANY overwrite or free!
            vp.state = PhysSlotState::Quarantined;
            auto sit = sessions_.find(target_session_id);
            if (sit != sessions_.end() && sit->second.incarnation == target_inc &&
                target_logical_page < sit->second.global_pages.size()) {
                sit->second.global_pages[target_logical_page].residency = PageResidency::Quarantined;
            }
            QuarantineRecord qrec{};
            qrec.fence_id = dma.partial_fence_id;
            qrec.host_buf_id = host_buf;
            qrec.host_bytes = page_bytes;
            qrec.vram_id = phys_id;
            qrec.vram_bytes = page_bytes;
            qrec.is_swa = false;
            qrec.dma_unknown = true;
            qrec.completion_unknown = (dma.partial_fence_id == 0u);
            splice_quarantine_noexcept_locked(qrec);
            stats_.pending_failed_free_host_bytes += page_bytes;
            stats_.pending_failed_free_vram_bytes += page_bytes;
            rep.quarantined_on_dma_fail = true;
            return rep;
        }

        // Clean D2H completion -> commit incremental page spill and mark physical VRAM page Free for overwrite!
        auto sit = sessions_.find(target_session_id);
        if (sit != sessions_.end() && sit->second.incarnation == target_inc &&
            target_logical_page < sit->second.global_pages.size()) {
            auto& pm = sit->second.global_pages[target_logical_page];
            pm.vram_page_id = -1;
            pm.residency = PageResidency::SpilledToHost;
            pm.host_buf_id = host_buf;
            pm.bytes = page_bytes;
        }
        vp.state = PhysSlotState::Free;
        vp.owner_session_id = 0;
        vp.owner_incarnation = 0;
        vp.logical_page_idx = 0;

        stats_.d2h_bytes_written += page_bytes;
        stats_.global_pages_spilled += 1u;
        stats_.live_host_spill_bytes += page_bytes;

        rep.ok = true;
        rep.reclaimed_vram_id = phys_id;
        rep.triggered_delta_d2h = true;
        rep.d2h_bytes = page_bytes;
        return rep;
    }

    // Reclaim ONE physical mirrored 8192-row SWA ring slot (`312 MiB` agg / `156 MiB/rank` TP2 FP16),
    // explicitly preserving BOTH halves (`[0, cap)` + `[cap, 2*cap)`) atomically.
    ReclaimReport reclaim_one_parked_swa_slot(int32_t preferred_swa_slot = -1) {
        ReclaimReport rep{};
        ParkingCallbacks cb_copy;
        uint64_t target_session_id = 0;
        uint64_t target_inc = 0;
        int32_t swa_id = -1;
        const uint64_t swa_bytes = cfg_.geom.swa_ring_bytes_agg();

        {
            std::lock_guard<std::mutex> lk(mu_);
            ensure_spare_nodes_locked(4u);

            if (preferred_swa_slot >= 0 && static_cast<size_t>(preferred_swa_slot) < vram_swa_slots_.size()) {
                if (vram_swa_slots_[static_cast<size_t>(preferred_swa_slot)].state == PhysSlotState::ParkedResident) {
                    swa_id = preferred_swa_slot;
                }
            }
            if (swa_id < 0) {
                uint64_t best_order = std::numeric_limits<uint64_t>::max();
                for (const auto& sv : vram_swa_slots_) {
                    if (sv.state != PhysSlotState::ParkedResident) continue;
                    auto sit = sessions_.find(sv.owner_session_id);
                    if (sit != sessions_.end() && sit->second.incarnation == sv.owner_incarnation &&
                        sit->second.park_order < best_order) {
                        best_order = sit->second.park_order;
                        swa_id = sv.vram_id;
                    }
                }
            }
            if (swa_id < 0) return rep;
            if (total_charged_host_bytes_locked() + swa_bytes > cfg_.host_budget_bytes) {
                return rep;
            }
            auto& sv = vram_swa_slots_[static_cast<size_t>(swa_id)];
            auto sit = sessions_.find(sv.owner_session_id);
            if (sit == sessions_.end() || !sit->second.swa.dual_half_mirror_verified()) {
                return rep;
            }
            reserved_inflight_host_bytes_ += swa_bytes;
            sv.state = PhysSlotState::DmaInFlight;
            target_session_id = sv.owner_session_id;
            target_inc = sv.owner_incarnation;
            cb_copy = cb_;
        }

        uint64_t host_buf = 0;
        DmaResult dma{0, 0};
        bool dma_ok = false;
        try {
            host_buf = cb_copy.alloc_host ? cb_copy.alloc_host(swa_bytes) : 0u;
            if (host_buf != 0u) {
                if (!cb_copy.copy_d2h) {
                    dma = DmaResult{-1, 0};
                    dma_ok = false;
                } else {
                    dma = cb_copy.copy_d2h(host_buf, swa_id, swa_bytes, /*is_swa=*/true);
                    dma_ok = (dma.status == 0);
                }
            }
        } catch (...) {
            dma.status = -1;
            dma_ok = false;
        }

        std::lock_guard<std::mutex> lk(mu_);
        reserved_inflight_host_bytes_ -= swa_bytes;
        auto& sv = vram_swa_slots_[static_cast<size_t>(swa_id)];

        if (!dma_ok) {
            if (host_buf == 0u) {
                sv.state = PhysSlotState::ParkedResident;
                return rep;
            }
            sv.state = PhysSlotState::Quarantined;
            auto sit = sessions_.find(target_session_id);
            if (sit != sessions_.end() && sit->second.incarnation == target_inc) {
                sit->second.swa.residency = PageResidency::Quarantined;
            }
            QuarantineRecord qrec{};
            qrec.fence_id = dma.partial_fence_id;
            qrec.host_buf_id = host_buf;
            qrec.host_bytes = swa_bytes;
            qrec.vram_id = swa_id;
            qrec.vram_bytes = swa_bytes;
            qrec.is_swa = true;
            qrec.dma_unknown = true;
            qrec.completion_unknown = (dma.partial_fence_id == 0u);
            splice_quarantine_noexcept_locked(qrec);
            stats_.pending_failed_free_host_bytes += swa_bytes;
            stats_.pending_failed_free_vram_bytes += swa_bytes;
            rep.quarantined_on_dma_fail = true;
            return rep;
        }

        auto sit = sessions_.find(target_session_id);
        if (sit != sessions_.end() && sit->second.incarnation == target_inc) {
            sit->second.swa.vram_swa_slot = -1;
            sit->second.swa.residency = PageResidency::SpilledToHost;
            sit->second.swa.host_buf_id = host_buf;
            sit->second.swa.spilled_bytes = swa_bytes;
        }
        sv.state = PhysSlotState::Free;
        sv.owner_session_id = 0;
        sv.owner_incarnation = 0;

        stats_.d2h_bytes_written += swa_bytes;
        stats_.swa_rings_spilled += 1u;
        stats_.live_host_spill_bytes += swa_bytes;

        rep.ok = true;
        rep.reclaimed_vram_id = swa_id;
        rep.triggered_delta_d2h = true;
        rep.d2h_bytes = swa_bytes;
        return rep;
    }

    // Resume a parked session:
    //   - If NO global KV pages and NO SWA slot were overwritten: ZERO-COPY instant resume (0 bytes H2D!).
    //   - If some pages/SWA were overwritten: restores ONLY those spilled pages + SWA dual-half ring H2D,
    //     leaving un-overwritten pages resident in VRAM!
    //   - Rejects stale `(session_incarnation, lease_seq)` handles fail-closed!
    //   - On H2D DMA failure: quarantines failed fence + rolls back cleanly without losing host spill!
    ResumeReport resume_session(const SessionHandle& handle) {
        ResumeReport rep{};
        ParkingCallbacks cb_copy;
        struct RestoreItem {
            bool is_swa = false;
            uint32_t logical_page_idx = 0;
            int32_t dst_vram_id = -1;
            uint64_t host_buf_id = 0;
            uint64_t bytes = 0;
        };
        std::vector<RestoreItem> restore_items;
        uint64_t target_inc = 0;
        uint32_t already_in_vram = 0;

        {
            std::lock_guard<std::mutex> lk(mu_);
            auto* rec = validate_handle_locked(handle, SessionState::Parked);
            if (!rec) return rep;
            if (!rec->swa.dual_half_mirror_verified()) return rep;
            // Fail closed if any page or SWA slot is currently quarantined, has an in-flight D2H DMA,
            // or has an undrained failed-H2D source read-pin (cannot re-resume until old H2D fence drains!).
            if (rec->swa.residency == PageResidency::Quarantined || rec->swa.h2d_source_pins > 0u) return rep;
            if (rec->swa.vram_swa_slot >= 0 &&
                vram_swa_slots_[static_cast<size_t>(rec->swa.vram_swa_slot)].state == PhysSlotState::DmaInFlight) {
                return rep;
            }
            for (const auto& pm : rec->global_pages) {
                if (pm.residency == PageResidency::Quarantined || pm.h2d_source_pins > 0u) return rep;
                if (pm.vram_page_id >= 0 &&
                    vram_pages_[static_cast<size_t>(pm.vram_page_id)].state == PhysSlotState::DmaInFlight) {
                    return rep;
                }
            }

            ensure_spare_nodes_locked(rec->global_pages.size() + 4u);

            // Collect needed VRAM destinations for spilled pages & spilled SWA slot.
            uint32_t need_pages = 0;
            for (const auto& pm : rec->global_pages) {
                if (pm.residency == PageResidency::SpilledToHost) ++need_pages;
                else if (pm.residency == PageResidency::ParkedInVram) ++already_in_vram;
            }
            const bool need_swa = (rec->swa.residency == PageResidency::SpilledToHost);

            int32_t swa_dst = -1;
            if (need_swa) {
                swa_dst = find_free_swa_slot_locked();
                if (swa_dst < 0) return rep;
            }
            std::vector<int32_t> page_dsts;
            page_dsts.reserve(need_pages);
            for (uint32_t i = 0; i < vram_pages_.size() && page_dsts.size() < need_pages; ++i) {
                if (vram_pages_[i].state == PhysSlotState::Free) {
                    page_dsts.push_back(static_cast<int32_t>(i));
                }
            }
            if (page_dsts.size() < need_pages) return rep;

            // FAST PATH: Zero-copy resume (0 bytes H2D!) when NOTHING was overwritten!
            if (need_pages == 0u && !need_swa) {
                rec->lease_seq = ++next_lease_seq_;
                rec->state = SessionState::Active;
                for (auto& pm : rec->global_pages) {
                    pm.residency = PageResidency::LiveInVram;
                    vram_pages_[static_cast<size_t>(pm.vram_page_id)].state = PhysSlotState::ActiveOwned;
                }
                rec->swa.residency = PageResidency::LiveInVram;
                vram_swa_slots_[static_cast<size_t>(rec->swa.vram_swa_slot)].state = PhysSlotState::ActiveOwned;
                ++stats_.zero_copy_resumes;

                rep.ok = true;
                rep.zero_copy = true;
                rep.new_handle = SessionHandle{rec->session_id, rec->incarnation, rec->lease_seq};
                rep.pages_already_in_vram = already_in_vram;
                rep.swa_dual_half_verified = rec->swa.dual_half_mirror_verified();
                return rep;
            }

            // Pin resident pages & mark session Resuming so no concurrent reclaim/resume/close can race!
            rec->state = SessionState::Resuming;
            for (const auto& pm : rec->global_pages) {
                if (pm.residency == PageResidency::ParkedInVram && pm.vram_page_id >= 0) {
                    vram_pages_[static_cast<size_t>(pm.vram_page_id)].state = PhysSlotState::ActiveOwned;
                }
            }
            if (rec->swa.residency == PageResidency::ParkedInVram && rec->swa.vram_swa_slot >= 0) {
                vram_swa_slots_[static_cast<size_t>(rec->swa.vram_swa_slot)].state = PhysSlotState::ActiveOwned;
            }

            // Reserve destination VRAM slots as DmaInFlight and copy callbacks BEFORE unlocking!
            size_t d_idx = 0;
            for (const auto& pm : rec->global_pages) {
                if (pm.residency == PageResidency::SpilledToHost) {
                    const int32_t dst = page_dsts[d_idx++];
                    vram_pages_[static_cast<size_t>(dst)].state = PhysSlotState::DmaInFlight;
                    restore_items.push_back(RestoreItem{false, pm.logical_page_idx, dst, pm.host_buf_id, pm.bytes});
                }
            }
            if (need_swa) {
                vram_swa_slots_[static_cast<size_t>(swa_dst)].state = PhysSlotState::DmaInFlight;
                restore_items.push_back(
                    RestoreItem{true, 0u, swa_dst, rec->swa.host_buf_id, rec->swa.spilled_bytes});
            }
            target_inc = rec->incarnation;
            cb_copy = cb_;
        }

        // Perform H2D restores OUTSIDE `mu_`.
        bool all_ok = true;
        size_t failed_at = restore_items.size();
        DmaResult fail_dma{0, 0};
        for (size_t i = 0; i < restore_items.size(); ++i) {
            const auto& item = restore_items[i];
            try {
                const DmaResult r = cb_copy.copy_h2d
                    ? cb_copy.copy_h2d(item.dst_vram_id, item.host_buf_id, item.bytes, item.is_swa)
                    : DmaResult{-1, 0};
                if (r.status != 0) {
                    all_ok = false;
                    failed_at = i;
                    fail_dma = r;
                    break;
                }
            } catch (...) {
                all_ok = false;
                failed_at = i;
                fail_dma = DmaResult{-1, 0};
                break;
            }
        }

        if (!all_ok) {
            // Rollback cleanly: quarantine the failed destination + keep host spill intact (never free host spill
            // while H2D fence is unknown!), revert session back to Parked, and release untouched destination slots!
            std::lock_guard<std::mutex> lk(mu_);
            auto sit = sessions_.find(handle.session_id);
            if (sit != sessions_.end() && sit->second.incarnation == target_inc) {
                auto& rec = sit->second;
                rec.state = SessionState::Parked;
                for (const auto& pm : rec.global_pages) {
                    if (pm.residency == PageResidency::ParkedInVram && pm.vram_page_id >= 0) {
                        vram_pages_[static_cast<size_t>(pm.vram_page_id)].state = PhysSlotState::ParkedResident;
                    }
                }
                if (rec.swa.residency == PageResidency::ParkedInVram && rec.swa.vram_swa_slot >= 0) {
                    vram_swa_slots_[static_cast<size_t>(rec.swa.vram_swa_slot)].state = PhysSlotState::ParkedResident;
                }
            }
            for (size_t i = 0; i < restore_items.size(); ++i) {
                const auto& item = restore_items[i];
                if (i == failed_at) {
                    if (item.is_swa) vram_swa_slots_[static_cast<size_t>(item.dst_vram_id)].state = PhysSlotState::Quarantined;
                    else vram_pages_[static_cast<size_t>(item.dst_vram_id)].state = PhysSlotState::Quarantined;
                    // Bind an explicit per-source H2D read-pin ref so close_session(), re-resume, and
                    // free_host() are blocked until the failed/unknown H2D fence drains!
                    bool pinned_source = false;
                    if (sit != sessions_.end() && sit->second.incarnation == target_inc) {
                        auto& rec = sit->second;
                        if (item.is_swa) {
                            ++rec.swa.h2d_source_pins;
                            pinned_source = true;
                        } else if (item.logical_page_idx < rec.global_pages.size()) {
                            ++rec.global_pages[item.logical_page_idx].h2d_source_pins;
                            pinned_source = true;
                        }
                    }
                    QuarantineRecord qrec{};
                    qrec.fence_id = fail_dma.partial_fence_id; // 0 if unknown -> never fabricate!
                    qrec.host_buf_id = 0;                      // owned by Parked session; live_host_spill_bytes stays charged
                    qrec.host_bytes = 0;
                    qrec.vram_id = item.dst_vram_id;
                    qrec.vram_bytes = item.bytes;
                    qrec.is_swa = item.is_swa;
                    qrec.dma_unknown = true;
                    qrec.completion_unknown = (fail_dma.partial_fence_id == 0u);
                    if (pinned_source) {
                        qrec.is_h2d_source_pin = true;
                        qrec.source_session_id = handle.session_id;
                        qrec.source_incarnation = target_inc;
                        qrec.source_logical_page_idx = item.logical_page_idx;
                        qrec.pinned_source_host_buf_id = item.host_buf_id;
                        qrec.pinned_source_bytes = item.bytes;
                        stats_.pinned_h2d_source_host_bytes += item.bytes;
                    }
                    splice_quarantine_noexcept_locked(qrec);
                    stats_.pending_failed_free_vram_bytes += item.bytes;
                } else {
                    if (item.is_swa) vram_swa_slots_[static_cast<size_t>(item.dst_vram_id)].state = PhysSlotState::Free;
                    else vram_pages_[static_cast<size_t>(item.dst_vram_id)].state = PhysSlotState::Free;
                }
            }
            return rep;
        }

        // All H2D transfers completed cleanly: free host spill buffers OUTSIDE mutex (retaining & charging any
        // failed host frees!), then commit resumed state under mutex.
        struct FreeOutcome {
            uint64_t host_buf_id = 0;
            uint64_t bytes = 0;
            bool freed = false;
        };
        std::vector<FreeOutcome> free_outcomes;
        free_outcomes.reserve(restore_items.size());
        for (const auto& item : restore_items) {
            bool freed = false;
            if (cb_copy.free_host) {
                try {
                    freed = cb_copy.free_host(item.host_buf_id, item.bytes);
                } catch (...) {
                    freed = false;
                }
            }
            free_outcomes.push_back(FreeOutcome{item.host_buf_id, item.bytes, freed});
        }

        std::lock_guard<std::mutex> lk(mu_);
        auto sit = sessions_.find(handle.session_id);
        if (sit == sessions_.end() || sit->second.incarnation != target_inc) return rep;
        auto& rec = sit->second;

        rec.lease_seq = ++next_lease_seq_;
        rec.state = SessionState::Active;
        for (auto& pm : rec.global_pages) {
            if (pm.residency == PageResidency::ParkedInVram) {
                pm.residency = PageResidency::LiveInVram;
                vram_pages_[static_cast<size_t>(pm.vram_page_id)].state = PhysSlotState::ActiveOwned;
            }
        }
        if (rec.swa.residency == PageResidency::ParkedInVram) {
            rec.swa.residency = PageResidency::LiveInVram;
            vram_swa_slots_[static_cast<size_t>(rec.swa.vram_swa_slot)].state = PhysSlotState::ActiveOwned;
        }

        uint64_t restored_bytes = 0;
        uint32_t restored_pages = 0;
        bool restored_swa = false;
        for (size_t i = 0; i < restore_items.size(); ++i) {
            const auto& item = restore_items[i];
            const auto& fo = free_outcomes[i];
            restored_bytes += item.bytes;
            stats_.live_host_spill_bytes -= item.bytes;

            if (!fo.freed) {
                // Failed host free: MUST retain in quarantine & charge pending_failed_free_host_bytes!
                QuarantineRecord qrec{};
                qrec.fence_id = 0;
                qrec.host_buf_id = fo.host_buf_id;
                qrec.host_bytes = fo.bytes;
                qrec.vram_id = -1;
                qrec.vram_bytes = 0;
                qrec.is_swa = item.is_swa;
                qrec.dma_unknown = false;
                qrec.free_failed = true;
                splice_quarantine_noexcept_locked(qrec);
                stats_.pending_failed_free_host_bytes += fo.bytes;
            }

            if (item.is_swa) {
                restored_swa = true;
                rec.swa.vram_swa_slot = item.dst_vram_id;
                rec.swa.residency = PageResidency::LiveInVram;
                rec.swa.host_buf_id = 0;
                rec.swa.spilled_bytes = 0;
                auto& sv = vram_swa_slots_[static_cast<size_t>(item.dst_vram_id)];
                sv.state = PhysSlotState::ActiveOwned;
                sv.owner_session_id = rec.session_id;
                sv.owner_incarnation = rec.incarnation;
            } else {
                ++restored_pages;
                auto& pm = rec.global_pages[item.logical_page_idx];
                pm.vram_page_id = item.dst_vram_id;
                pm.residency = PageResidency::LiveInVram;
                pm.host_buf_id = 0;
                auto& vp = vram_pages_[static_cast<size_t>(item.dst_vram_id)];
                vp.state = PhysSlotState::ActiveOwned;
                vp.owner_session_id = rec.session_id;
                vp.owner_incarnation = rec.incarnation;
                vp.logical_page_idx = item.logical_page_idx;
            }
        }

        stats_.h2d_bytes_restored += restored_bytes;
        ++stats_.delta_resumes;

        rep.ok = true;
        rep.zero_copy = false;
        rep.new_handle = SessionHandle{rec.session_id, rec.incarnation, rec.lease_seq};
        rep.pages_already_in_vram = already_in_vram;
        rep.pages_restored_h2d = restored_pages;
        rep.swa_restored_h2d = restored_swa;
        rep.swa_dual_half_verified = rec.swa.dual_half_mirror_verified();
        rep.h2d_bytes = restored_bytes;
        return rep;
    }

    // Close an active or parked session, releasing VRAM pages/SWA slot & freeing any spilled host buffers
    // (retaining & charging any failed host frees in quarantine!).
    bool close_session(const SessionHandle& handle) {
        ParkingCallbacks cb_copy;
        std::vector<std::pair<uint64_t, uint64_t>> host_to_free;
        {
            std::lock_guard<std::mutex> lk(mu_);
            auto it = sessions_.find(handle.session_id);
            if (it == sessions_.end() || it->second.incarnation != handle.session_incarnation ||
                it->second.lease_seq != handle.lease_seq ||
                (it->second.state != SessionState::Active && it->second.state != SessionState::Parked)) {
                ++stats_.stale_handle_rejections;
                return false;
            }
            auto& rec = it->second;
            if (rec.active_read_leases > 0u) return false; // cannot close while active readers hold lease!
            // Fail closed if any page/SWA slot of this session currently has an in-flight DMA
            // or an undrained failed-H2D source read-pin (never free host source before old H2D fence drains!).
            if (rec.swa.h2d_source_pins > 0u) return false;
            if (rec.swa.vram_swa_slot >= 0 &&
                vram_swa_slots_[static_cast<size_t>(rec.swa.vram_swa_slot)].state == PhysSlotState::DmaInFlight) {
                return false;
            }
            for (const auto& pm : rec.global_pages) {
                if (pm.h2d_source_pins > 0u) return false;
                if (pm.vram_page_id >= 0 &&
                    vram_pages_[static_cast<size_t>(pm.vram_page_id)].state == PhysSlotState::DmaInFlight) {
                    return false;
                }
            }
            ensure_spare_nodes_locked(rec.global_pages.size() + 4u);
            for (auto& pm : rec.global_pages) {
                if ((pm.residency == PageResidency::LiveInVram || pm.residency == PageResidency::ParkedInVram) &&
                    pm.vram_page_id >= 0) {
                    auto& vp = vram_pages_[static_cast<size_t>(pm.vram_page_id)];
                    if (vp.state != PhysSlotState::Quarantined) {
                        vp.state = PhysSlotState::Free;
                        vp.owner_session_id = 0;
                        vp.owner_incarnation = 0;
                    }
                    pm.vram_page_id = -1;
                } else if (pm.residency == PageResidency::SpilledToHost && pm.host_buf_id != 0u) {
                    host_to_free.emplace_back(pm.host_buf_id, pm.bytes);
                    stats_.live_host_spill_bytes -= pm.bytes;
                    pm.host_buf_id = 0;
                }
            }
            if ((rec.swa.residency == PageResidency::LiveInVram || rec.swa.residency == PageResidency::ParkedInVram) &&
                rec.swa.vram_swa_slot >= 0) {
                auto& sv = vram_swa_slots_[static_cast<size_t>(rec.swa.vram_swa_slot)];
                if (sv.state != PhysSlotState::Quarantined) {
                    sv.state = PhysSlotState::Free;
                    sv.owner_session_id = 0;
                    sv.owner_incarnation = 0;
                }
                rec.swa.vram_swa_slot = -1;
            } else if (rec.swa.residency == PageResidency::SpilledToHost && rec.swa.host_buf_id != 0u) {
                host_to_free.emplace_back(rec.swa.host_buf_id, rec.swa.spilled_bytes);
                stats_.live_host_spill_bytes -= rec.swa.spilled_bytes;
                rec.swa.host_buf_id = 0;
            }
            rec.state = SessionState::Closed;
            rec.lease_seq = ++next_lease_seq_;
            cb_copy = cb_;
        }

        std::vector<std::pair<uint64_t, uint64_t>> failed_frees;
        for (const auto& [bid, bytes] : host_to_free) {
            bool freed = false;
            if (cb_copy.free_host) {
                try { freed = cb_copy.free_host(bid, bytes); }
                catch (...) { freed = false; }
            }
            if (!freed) failed_frees.emplace_back(bid, bytes);
        }
        if (!failed_frees.empty()) {
            std::lock_guard<std::mutex> lk(mu_);
            for (const auto& [bid, bytes] : failed_frees) {
                QuarantineRecord qrec{};
                qrec.host_buf_id = bid;
                qrec.host_bytes = bytes;
                qrec.free_failed = true;
                splice_quarantine_noexcept_locked(qrec);
                stats_.pending_failed_free_host_bytes += bytes;
            }
        }
        return true;
    }

    // Drain quarantined DMA/BCS fences & failed host frees once `wait_fence_fn(fence_id)` establishes
    // completion. Uses 0-alloc std::list::splice internally and keeps charging `pending_failed_free_host_bytes`
    // for any entry whose host free still fails!
    template <class WaitFenceFn>
    size_t drain_quarantine(WaitFenceFn&& wait_fence_fn) {
        ParkingCallbacks cb_copy;
        std::list<QuarantineRecord> batch;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (quarantine_.empty()) return 0u;
            batch.splice(batch.end(), quarantine_);
            cb_copy = cb_;
        }

        size_t drained = 0;
        std::list<QuarantineRecord> keep;
        for (auto it = batch.begin(); it != batch.end();) {
            auto next = std::next(it);
            bool fence_done = true;
            if (it->dma_unknown) {
                fence_done = false;
                bool has_wait = true;
                if constexpr (std::is_convertible_v<WaitFenceFn, bool>) {
                    has_wait = static_cast<bool>(wait_fence_fn);
                }
                if (has_wait) {
                    // When completion_unknown == true, fence_id is explicitly 0 (never fabricated),
                    // requiring the caller's wait callback to confirm a full queue/device drain!
                    const uint64_t query_fence = it->completion_unknown ? 0u : it->fence_id;
                    try { fence_done = wait_fence_fn(query_fence); }
                    catch (...) { fence_done = false; }
                }
            }
            if (!fence_done) {
                keep.splice(keep.end(), batch, it);
                it = next;
                continue;
            }
            // Fence is confirmed complete -> release VRAM page/slot if held and unpin any H2D host source!
            if (it->vram_id >= 0 || it->is_h2d_source_pin) {
                std::lock_guard<std::mutex> lk(mu_);
                if (it->vram_id >= 0) {
                    if (it->is_swa) {
                        auto& sv = vram_swa_slots_[static_cast<size_t>(it->vram_id)];
                        sv.state = PhysSlotState::Free;
                        sv.owner_session_id = 0;
                        sv.owner_incarnation = 0;
                    } else {
                        auto& vp = vram_pages_[static_cast<size_t>(it->vram_id)];
                        vp.state = PhysSlotState::Free;
                        vp.owner_session_id = 0;
                        vp.owner_incarnation = 0;
                    }
                    stats_.pending_failed_free_vram_bytes -= it->vram_bytes;
                    it->vram_id = -1;
                    it->vram_bytes = 0;
                }
                if (it->is_h2d_source_pin) {
                    auto sit = sessions_.find(it->source_session_id);
                    if (sit != sessions_.end() && sit->second.incarnation == it->source_incarnation) {
                        auto& rec = sit->second;
                        if (it->is_swa) {
                            if (rec.swa.h2d_source_pins > 0u) --rec.swa.h2d_source_pins;
                        } else if (it->source_logical_page_idx < rec.global_pages.size()) {
                            auto& pm = rec.global_pages[it->source_logical_page_idx];
                            if (pm.h2d_source_pins > 0u) --pm.h2d_source_pins;
                        }
                    }
                    stats_.pinned_h2d_source_host_bytes -= it->pinned_source_bytes;
                    it->is_h2d_source_pin = false;
                    it->pinned_source_host_buf_id = 0;
                    it->pinned_source_bytes = 0;
                }
                it->dma_unknown = false;
                it->completion_unknown = false;
            }
            if (it->host_buf_id != 0u) {
                bool freed = false;
                if (cb_copy.free_host) {
                    try { freed = cb_copy.free_host(it->host_buf_id, it->host_bytes); }
                    catch (...) { freed = false; }
                }
                if (!freed) {
                    it->free_failed = true;
                    keep.splice(keep.end(), batch, it);
                    it = next;
                    continue;
                }
                std::lock_guard<std::mutex> lk(mu_);
                stats_.pending_failed_free_host_bytes -= it->host_bytes;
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

    ParkingStats stats() const {
        std::lock_guard<std::mutex> lk(mu_);
        ParkingStats s = stats_;
        s.active_sessions = 0;
        s.parked_sessions = 0;
        s.active_read_leases = 0;
        for (const auto& [_, rec] : sessions_) {
            if (rec.state == SessionState::Active) ++s.active_sessions;
            else if (rec.state == SessionState::Parked) ++s.parked_sessions;
            s.active_read_leases += rec.active_read_leases;
        }
        s.quarantined_entries = quarantine_.size();
        return s;
    }

    size_t spare_node_count() const {
        std::lock_guard<std::mutex> lk(mu_);
        return spare_nodes_.size();
    }

    // Analytical Stage 1 screen: compare eager full-snapshot parking vs lazy incremental parking
    // across overwrite ratios (`0%, 25%, 50%, 100%`) and context lengths (`8K, 32K, 128K`).
    struct AnalyticalScreenRow {
        uint32_t ctx_tokens = 0;
        double overwrite_fraction = 0.0;
        bool swa_reclaimed = false;
        uint64_t eager_d2h_bytes_agg = 0;
        uint64_t lazy_d2h_bytes_agg = 0;
        double d2h_savings_pct = 0.0;
        double eager_ms_at_pcie_gbps = 0.0;
        double lazy_ms_at_pcie_gbps = 0.0;
    };

    static AnalyticalScreenRow compute_analytical_screen(const MuseKvGeometry& g,
                                                         uint32_t ctx_tokens,
                                                         double overwrite_fraction,
                                                         bool swa_reclaimed,
                                                         double pcie_d2h_gbps_agg = 24.0) {
        AnalyticalScreenRow row{};
        row.ctx_tokens = ctx_tokens;
        row.overwrite_fraction = std::clamp(overwrite_fraction, 0.0, 1.0);
        row.swa_reclaimed = swa_reclaimed;
        const uint64_t global_bytes = g.global_kv_bytes_agg(ctx_tokens);
        const uint64_t swa_bytes = g.swa_ring_bytes_agg();
        row.eager_d2h_bytes_agg = global_bytes + swa_bytes;
        const uint64_t lazy_global = static_cast<uint64_t>(
            static_cast<double>(global_bytes) * row.overwrite_fraction + 0.5);
        row.lazy_d2h_bytes_agg = lazy_global + (swa_reclaimed ? swa_bytes : 0ull);
        row.d2h_savings_pct = row.eager_d2h_bytes_agg > 0u
            ? 100.0 * (1.0 - static_cast<double>(row.lazy_d2h_bytes_agg) / static_cast<double>(row.eager_d2h_bytes_agg))
            : 0.0;
        const double bytes_per_ms = pcie_d2h_gbps_agg * 1e6; // GB/s == 1e6 B/ms
        row.eager_ms_at_pcie_gbps = static_cast<double>(row.eager_d2h_bytes_agg) / bytes_per_ms;
        row.lazy_ms_at_pcie_gbps = static_cast<double>(row.lazy_d2h_bytes_agg) / bytes_per_ms;
        return row;
    }

private:
    enum class PhysSlotState : uint8_t {
        Free = 0,
        ActiveOwned = 1,
        ParkedResident = 2,
        DmaInFlight = 3,
        Quarantined = 4,
    };

    struct PhysSlot {
        int32_t vram_id = -1;
        PhysSlotState state = PhysSlotState::Free;
        uint64_t owner_session_id = 0;
        uint64_t owner_incarnation = 0;
        uint32_t logical_page_idx = 0;
    };

    struct SessionRecord {
        uint64_t session_id = 0;
        uint64_t incarnation = 0;
        uint64_t lease_seq = 0;
        uint64_t park_order = 0;
        uint32_t active_read_leases = 0;
        SessionState state = SessionState::Closed;
        SwaRingState swa{};
        std::vector<GlobalPageMeta> global_pages;
    };

    void release_session_read_lease_noexcept(uint64_t session_id, uint64_t expected_inc) noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = sessions_.find(session_id);
        if (it == sessions_.end() || it->second.incarnation != expected_inc) return;
        if (it->second.active_read_leases > 0u) --it->second.active_read_leases;
    }

    void ensure_spare_nodes_locked(size_t needed) {
        while (spare_nodes_.size() < needed) {
            spare_nodes_.emplace_back();
        }
    }

    void splice_quarantine_noexcept_locked(const QuarantineRecord& rec) noexcept {
        if (!spare_nodes_.empty()) {
            auto it = spare_nodes_.begin();
            *it = rec;
            quarantine_.splice(quarantine_.end(), spare_nodes_, it);
            return;
        }
        try {
            quarantine_.push_back(rec);
        } catch (...) {}
    }

    uint64_t total_charged_host_bytes_locked() const noexcept {
        return stats_.live_host_spill_bytes + stats_.pending_failed_free_host_bytes + reserved_inflight_host_bytes_;
    }

    int32_t find_free_swa_slot_locked() const noexcept {
        for (const auto& s : vram_swa_slots_) {
            if (s.state == PhysSlotState::Free) return s.vram_id;
        }
        return -1;
    }

    SessionRecord* validate_handle_locked(const SessionHandle& h, SessionState expected) noexcept {
        auto it = sessions_.find(h.session_id);
        if (it == sessions_.end() || it->second.incarnation != h.session_incarnation ||
            it->second.lease_seq != h.lease_seq || it->second.state != expected) {
            ++stats_.stale_handle_rejections;
            return nullptr;
        }
        return &it->second;
    }

    ParkingConfig cfg_{};
    ParkingCallbacks cb_{};
    mutable std::mutex mu_;
    std::vector<PhysSlot> vram_pages_;
    std::vector<PhysSlot> vram_swa_slots_;
    std::unordered_map<uint64_t, SessionRecord> sessions_;
    std::list<QuarantineRecord> spare_nodes_;
    std::list<QuarantineRecord> quarantine_;
    ParkingStats stats_{};
    uint64_t reserved_inflight_host_bytes_ = 0;
    uint64_t next_incarnation_ = 0;
    uint64_t next_lease_seq_ = 0;
    uint64_t next_park_order_ = 0;
};

} // namespace b70::parking
