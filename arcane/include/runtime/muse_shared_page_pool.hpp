#pragma once
// runtime/muse_shared_page_pool.hpp — Stage 1 CPU-only Muse Global KV Shared Live-Page Pool
// & Lineage Simulator (#664). Pure C++20, strictly opt-in (default-OFF), zero SYCL/GPU dependencies,
// zero disk I/O, zero edits to muse_glimmer_graph.hpp, zero environment lookups inside headers.
//
// Models Muse Glimmer 1.5's exact split KV geometry honestly (52 layers = 13 Global + 39 SWA):
//   - Physical 64-row pages cover the 13 GLOBAL attention layers ONLY;
//   - Per-slot local SWA explicitly distinguishes:
//       * 78 MiB logical window bytes (39 layers x 2048 rows x FP16 KV), vs
//       * 312 MiB physical mirrored-ring bytes (39 layers x ring_rows(2048)=8192 x FP16 KV, TP1 FP16),
//     plus per-slot DFlash-2 assistant KV and pending-logits/scratch overhead (16 MiB),
//     accounted SEPARATELY (honest math, NO 1M FP16-fit promise on a single 24 GiB card!).
//   - On RAM preemption, local SWA/DF2 host spill bytes are explicitly charged against the bounded
//     host RAM cap (or, in explicit ReconstructOnResume mode, resume fails closed without validated
//     reconstruction — never silently assuming 0 host RAM / 0 cost!).
//
// Invariants enforced by construction:
//   1. Strictly opt-in (default OFF) via pure string parser parse_muse_shared_page_pool_env().
//   2. Session handles bind (pool_instance_id, session_id, pool_config_gen); foreign or stale handles
//      fail closed across ALL APIs with ForeignSession and zero state mutations.
//   3. PageAddress binds (pool_instance_id, pool_config_gen, page_id, alloc_incarnation, committed_rows);
//      ALL five fields are validated on every address lookup / pin / read / attach so stale addresses
//      from a prior configure() generation OR a foreign pool instance fail closed (immune to ABA).
//   4. Refcounted physical pages + COW fork-on-write for shared-prefix branches + poison-on-free
//      (kPoisonMarker written to every freed page before returning to freelist).
//   5. RAII PagePinLease tied to std::weak_ptr<PoolCore> with pre-allocated tracking groups and
//      armed-only-after-publication semantics:
//      - NEVER destroys a shared_ptr pin body/group/payload while holding core_->mu;
//      - shutdown() is strictly 0-alloc noexcept (intrusive list splice, no heap allocations);
//      - Every read lease is strictly bounded to committed_rows (never exposing speculative writes).
//   6. Staged COW/snapshot writes in append_rows(): mutations are staged off-page and committed
//      atomically ONLY after the entire transaction succeeds; physical COW/retained snapshot bytes
//      are accurately charged in stats.retained_cow_bytes and stats.live_global_kv_bytes until
//      all retaining leases drop.
//   7. Bounded preemption-to-RAM fallback & resume + honest 3-way architecture footprint comparison
//      (shared_page_pool vs static_slot_reservation vs sequential_parking).

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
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

namespace b70::muse_pages {

inline constexpr uint32_t kPageRows = 64u;
inline constexpr uint32_t kMuseTotalLayers = 52u;
inline constexpr uint32_t kMuseGlobalLayers = 13u;
inline constexpr uint32_t kMuseSwaLayers = 39u;
inline constexpr uint32_t kMuseKvHeads = 2u;
inline constexpr uint32_t kMuseHeadDim = 128u;
inline constexpr uint32_t kMuseSwaWindow = 2048u;
inline constexpr uint32_t kMuseSwaRingPad = 256u; // Mirrors gemma4_swa_kv_ring.hpp: cap = next_pow2(W + 256)
inline constexpr uint64_t kPoisonMarker = 0xDEAD6640BEEF6640ull;
inline constexpr uint32_t kInvalidPhysPage = std::numeric_limits<uint32_t>::max();

enum class GlobalKvPrecision : uint8_t {
    Fp16 = 0, // 13 * 2(KV) * 2(H) * 128(HD) * 2B = 13,312 B/row -> 851,968 B (832 KiB)/64-row page
    Q8_0 = 1, // 13 * 2(KV) * (256/32 * 34B)      =  7,072 B/row -> 452,608 B (442 KiB)/64-row page
    Fp4  = 2, // 13 * 2(KV) * (128B + 16B scale) =  3,744 B/row -> 239,616 B (234 KiB)/64-row page
};

inline constexpr uint64_t global_row_bytes(GlobalKvPrecision prec) noexcept {
    switch (prec) {
        case GlobalKvPrecision::Fp16: return uint64_t(kMuseGlobalLayers) * 2u * kMuseKvHeads * kMuseHeadDim * 2u; // 13,312
        case GlobalKvPrecision::Q8_0: return uint64_t(kMuseGlobalLayers) * 2u * (8u * 34u);                        //  7,072
        case GlobalKvPrecision::Fp4:  return uint64_t(kMuseGlobalLayers) * 2u * (128u + 16u);                      //  3,744
    }
    return 13312u;
}

inline constexpr uint64_t global_page_bytes(GlobalKvPrecision prec) noexcept {
    return global_row_bytes(prec) * uint64_t(kPageRows);
}

inline constexpr uint32_t next_pow2_u32(uint32_t v) noexcept {
    uint32_t p = 1u;
    while (p < v && p < (1u << 30)) p <<= 1u;
    return p;
}

// Mirrors gemma4_swa_kv_ring.hpp:45-53 (`cap = next_pow2(W + 256)`, `ring_rows = 2 * cap`).
// For W = 2048: cap = next_pow2(2304) = 4096, ring_rows(2048) = 8192.
inline constexpr uint64_t swa_mirrored_ring_cap(uint32_t swa_window = kMuseSwaWindow) noexcept {
    if (swa_window == 0u) return 0u;
    return static_cast<uint64_t>(next_pow2_u32(swa_window + kMuseSwaRingPad));
}

inline constexpr uint64_t swa_mirrored_ring_rows(uint32_t swa_window = kMuseSwaWindow) noexcept {
    return 2ull * swa_mirrored_ring_cap(swa_window);
}

// TP1 FP16 SWA KV bytes per row across all 39 SWA layers: 39 * 2(KV) * 2(H) * 128(HD) * 2B = 39,936 B/row.
inline constexpr uint64_t swa_row_bytes() noexcept {
    return uint64_t(kMuseSwaLayers) * 2u * kMuseKvHeads * kMuseHeadDim * 2u;
}

// Logical SWA window bytes per live slot (39 layers x 2048 logical rows x FP16 KV) = 81,788,928 B (78 MiB).
inline constexpr uint64_t swa_logical_window_bytes_per_slot(uint32_t swa_window = kMuseSwaWindow) noexcept {
    return uint64_t(swa_window) * swa_row_bytes();
}

// Physical SWA mirrored-ring VRAM bytes per live slot (39 layers x ring_rows(2048)=8192 x FP16 KV)
// = 327,155,712 B (312 MiB/slot TP1 FP16).
inline constexpr uint64_t swa_physical_ring_bytes_per_slot(uint32_t swa_window = kMuseSwaWindow) noexcept {
    return swa_mirrored_ring_rows(swa_window) * swa_row_bytes();
}

inline constexpr uint64_t default_swa_logical_window_bytes_per_slot() noexcept {
    return swa_logical_window_bytes_per_slot(kMuseSwaWindow); // 78 MiB
}

// Default VRAM budget per live slot uses the actual physical mirrored SWA ring (312 MiB/slot TP1 FP16).
inline constexpr uint64_t default_swa_ring_bytes_per_slot() noexcept {
    return swa_physical_ring_bytes_per_slot(kMuseSwaWindow); // 312 MiB
}

// Conservative default per-slot DF2 assistant KV + pending-logits ring & scratch overhead (16 MiB).
inline constexpr uint64_t default_df2_and_logits_bytes_per_slot() noexcept {
    return uint64_t(16) * 1024u * 1024u;
}

enum class PreemptLocalStateMode : uint8_t {
    // Default honest policy: charge logical SWA window + DF2/logits state into bounded host RAM spill cap.
    SpillToHostRam = 0,
    // Explicit opt-in discard policy: local SWA/DF2 state is NOT spilled to RAM, so resume_session_from_ram()
    // FAILS CLOSED unless an explicit reconstruction callback validates & rebuilds local SWA/DF2 state!
    ReconstructOnResume = 1,
};

namespace detail {

inline uint64_t next_pool_instance_id() noexcept {
    static std::atomic<uint64_t> counter{0};
    return counter.fetch_add(1, std::memory_order_relaxed) + 1;
}

inline bool checked_add_u64(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    if (a > std::numeric_limits<uint64_t>::max() - b) return false;
    out = a + b;
    return true;
}

inline bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) return false;
    out = a * b;
    return true;
}

} // namespace detail

struct MuseSharedPagePoolConfig {
    bool enabled = false;                                                                // STRICTLY OPT-IN (default OFF)
    uint32_t max_physical_pages = 0;                                                     // Total physical 64-row global KV pages
    GlobalKvPrecision precision = GlobalKvPrecision::Q8_0;                               // Global KV precision for byte accounting
    uint64_t max_ram_spill_bytes = 0;                                                    // Bounded host RAM preemption/spill cap
    uint64_t local_swa_logical_bytes_per_slot = default_swa_logical_window_bytes_per_slot(); // 78 MiB logical SWA window
    uint64_t local_swa_bytes_per_slot = default_swa_ring_bytes_per_slot();               // 312 MiB physical mirrored SWA ring in VRAM
    uint64_t local_df2_logits_bytes_per_slot = default_df2_and_logits_bytes_per_slot();  // 16 MiB DF2 + pending logits
    PreemptLocalStateMode preempt_local_mode = PreemptLocalStateMode::SpillToHostRam;    // Never silently 0-cost on preempt!
    bool shuffle_freelist = false;                                                       // Deterministic non-contiguous physical IDs
    uint64_t shuffle_seed = 0x664A11CE5EED0001ull;
};

inline uint64_t compute_preempt_local_spill_bytes(const MuseSharedPagePoolConfig& cfg,
                                                  size_t total_rows) noexcept {
    if (cfg.preempt_local_mode == PreemptLocalStateMode::ReconstructOnResume) {
        return 0u;
    }
    const uint64_t valid_swa_rows = static_cast<uint64_t>(std::min<size_t>(total_rows, kMuseSwaWindow));
    uint64_t swa_spill = 0;
    if (valid_swa_rows == kMuseSwaWindow) {
        swa_spill = cfg.local_swa_logical_bytes_per_slot;
    } else if (valid_swa_rows > 0) {
        const uint64_t full = cfg.local_swa_logical_bytes_per_slot;
        const uint64_t q = full / kMuseSwaWindow;
        const uint64_t r = full % kMuseSwaWindow;
        swa_spill = q * valid_swa_rows + ((r * valid_swa_rows + kMuseSwaWindow - 1u) / kMuseSwaWindow);
    }
    uint64_t total_local = 0;
    if (!detail::checked_add_u64(swa_spill, cfg.local_df2_logits_bytes_per_slot, total_local)) {
        return std::numeric_limits<uint64_t>::max();
    }
    return total_local;
}

struct MuseSharedPagePoolEnvResult {
    MuseSharedPagePoolConfig config{};
    bool invalid_flag = false;
    std::string raw_flag;
    bool invalid_param = false;
    std::string raw_param;
};

// Pure opt-in env parser (zero environment-variable syscalls in header; caller supplies raw strings).
// NEVER enables shared page pool unless raw_on is 1/true/on.
inline MuseSharedPagePoolEnvResult parse_muse_shared_page_pool_env(
    const char* raw_on,
    const char* raw_max_pages = nullptr,
    const char* raw_ram_mb = nullptr) {
    MuseSharedPagePoolEnvResult res{};
    if (!raw_on || !*raw_on) return res;

    std::string flag(raw_on);
    for (char& c : flag) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    res.raw_flag = flag;
    if (flag == "0" || flag == "false" || flag == "off") return res;
    if (flag != "1" && flag != "true" && flag != "on") {
        res.invalid_flag = true;
        return res;
    }

    auto parse_pos = [&](const char* name, const char* raw, uint64_t lo, uint64_t hi, uint64_t def_val) -> uint64_t {
        if (!raw || !*raw) return def_val;
        uint64_t v = 0;
        bool ok = true;
        for (const char* p = raw; *p != '\0'; ++p) {
            if (*p < '0' || *p > '9') {
                ok = false;
                break;
            }
            const uint64_t d = static_cast<uint64_t>(*p - '0');
            if (v > (std::numeric_limits<uint64_t>::max() - d) / 10u) {
                ok = false;
                break;
            }
            v = v * 10u + d;
        }
        if (ok && v >= lo && v <= hi) {
            return v;
        }
        res.invalid_param = true;
        res.raw_param = std::string(name) + "=" + raw;
        return def_val;
    };

    const uint64_t pages = parse_pos("B70_MUSE_SHARED_PAGES_MAX", raw_max_pages, 1, 1u << 20, 4096);
    const uint64_t ram_mb = parse_pos("B70_MUSE_SHARED_PAGES_RAM_MB", raw_ram_mb, 0, 1u << 20, 1024);
    if (res.invalid_param) return res;

    uint64_t ram_bytes = 0;
    if (!detail::checked_mul_u64(ram_mb, uint64_t(1024) * 1024u, ram_bytes)) {
        res.invalid_param = true;
        return res;
    }

    res.config.enabled = true;
    res.config.max_physical_pages = static_cast<uint32_t>(pages);
    res.config.max_ram_spill_bytes = ram_bytes;
    return res;
}

enum class PagePoolStatus {
    Ok,
    Disabled,
    InvalidInput,
    ForeignSession,
    ForeignPageAddress,
    SessionClosed,
    SessionPreempted,
    SessionNotPreempted,
    OutOfPages,
    PagePinned,
    StalePageEpoch,
    RamSpillBudgetExceeded,
    LocalStateReconstructionRequired,
    LocalStateReconstructionFailed,
    CopyFailed,
    Cancelled,
};

// Fully bound physical page address immune to cross-configure and foreign-pool ABA reuse:
// (pool_instance_id, pool_config_gen, page_id, alloc_incarnation, committed_rows).
struct PageAddress {
    uint64_t pool_instance_id = 0;
    uint64_t pool_config_gen = 0;
    uint32_t page_id = kInvalidPhysPage;
    uint64_t alloc_incarnation = 0;
    uint32_t committed_rows = 0;

    bool valid() const noexcept {
        return pool_instance_id != 0 &&
               pool_config_gen != 0 &&
               page_id != kInvalidPhysPage &&
               alloc_incarnation != 0 &&
               committed_rows > 0 &&
               committed_rows <= kPageRows;
    }
};

struct SwaRingState {
    size_t total_rows = 0;
    uint32_t valid_window_rows = 0;  // min(total_rows, 2048)
    uint32_t ring_write_head = 0;    // total_rows % 2048
    uint32_t physical_ring_rows = 0; // ring_rows(2048) = 8192
    bool wrapped = false;            // total_rows > 2048
};

struct SessionSnapshot {
    uint64_t session_id = 0;
    size_t total_rows = 0;
    size_t logical_pages = 0;
    bool preempted = false;
    bool local_state_needs_reconstruction = false;
    uint64_t ram_spill_global_kv_bytes = 0;
    uint64_t ram_spill_local_swa_df2_bytes = 0;
    SwaRingState swa{};
};

struct PagePoolStats {
    uint32_t total_physical_pages = 0;
    uint32_t free_physical_pages = 0;
    uint32_t allocated_physical_pages = 0;
    uint32_t retained_cow_pages = 0;
    uint32_t detached_shutdown_pages = 0;
    uint32_t pinned_physical_pages = 0;
    uint32_t active_live_sessions = 0;
    uint32_t preempted_sessions = 0;
    uint64_t page_bytes = 0;
    // Live global KV bytes = allocated_physical_pages * page_bytes + retained_cow_bytes + detached_shutdown_bytes.
    uint64_t live_global_kv_bytes = 0;
    uint64_t peak_live_global_kv_bytes = 0;
    // Physical COW/snapshot bytes retained by active read leases after in-place tail mutation/shrink.
    uint64_t retained_cow_bytes = 0;
    uint64_t peak_retained_cow_bytes = 0;
    // Local per-slot SWA/DF2 VRAM accounting — explicitly separates 78 MiB logical vs 312 MiB physical mirrored ring!
    uint64_t live_local_swa_logical_bytes = 0;
    uint64_t live_local_swa_physical_bytes = 0;
    uint64_t live_local_df2_logits_bytes = 0;
    uint64_t live_local_slot_bytes = 0; // live_local_swa_physical_bytes + live_local_df2_logits_bytes
    // Bounded host RAM spill accounting — explicitly includes local SWA/DF2 host spill bytes!
    uint64_t ram_spill_global_kv_bytes = 0;
    uint64_t ram_spill_local_swa_df2_bytes = 0;
    uint64_t ram_spill_bytes = 0;
    uint64_t peak_ram_spill_bytes = 0;
    uint64_t active_pin_leases = 0;
    uint64_t total_page_allocs = 0;
    uint64_t total_page_frees = 0;
    uint64_t total_page_poisons = 0;
    uint64_t total_cow_splits = 0;
    uint64_t total_preemptions = 0;
    uint64_t total_resumes = 0;
    uint64_t out_of_pages_refusals = 0;
    uint64_t pinned_eviction_refusals = 0;
    uint64_t stale_epoch_rejections = 0;
    uint64_t stale_config_gen_rejections = 0;
    uint64_t foreign_address_rejections = 0;
    uint64_t foreign_session_rejections = 0;
    uint64_t copy_failures_rolled_back = 0;
    uint64_t cancels_rolled_back = 0;
};

// Honest 3-way Muse KV footprint comparison report (shared_page_pool vs static_slot_reservation vs sequential_parking).
struct ArchitectureFootprint {
    std::string mode;
    uint64_t vram_global_kv_bytes = 0;
    uint64_t vram_unique_useful_bytes = 0;
    uint64_t vram_fragmentation_bytes = 0;
    uint64_t vram_local_swa_logical_bytes = 0;  // 78 MiB/slot logical SWA window (informational)
    uint64_t vram_local_swa_physical_bytes = 0; // 312 MiB/slot physical mirrored SWA ring (actual VRAM!)
    uint64_t vram_local_df2_logits_bytes = 0;   // 16 MiB/slot DF2 + pending logits
    uint64_t vram_local_swa_df2_bytes = 0;      // vram_local_swa_physical_bytes + vram_local_df2_logits_bytes
    uint64_t vram_total_kv_bytes = 0;
    uint64_t ram_spill_bytes = 0;
    bool fits_vram_budget = false;
};

struct MuseKvArchitectureComparison {
    GlobalKvPrecision precision = GlobalKvPrecision::Q8_0;
    uint64_t target_vram_kv_budget = 0;
    ArchitectureFootprint shared_page_pool{};
    ArchitectureFootprint static_slot_reservation{};
    ArchitectureFootprint sequential_parking{};
};

// Computes honest footprint comparison for a given set of active session lengths, shared prefix rows,
// static max_ctx per slot, precision, and target VRAM KV budget (NEVER fabricates 1M FP16 fit!).
inline MuseKvArchitectureComparison compare_muse_kv_architectures(
    std::span<const size_t> session_lengths,
    size_t shared_prefix_rows,
    size_t static_max_ctx_per_slot,
    GlobalKvPrecision prec,
    uint64_t target_vram_kv_budget,
    uint64_t local_swa_physical_bytes_per_slot = default_swa_ring_bytes_per_slot(),
    uint64_t local_df2_logits_bytes_per_slot = default_df2_and_logits_bytes_per_slot(),
    uint64_t local_swa_logical_bytes_per_slot = default_swa_logical_window_bytes_per_slot()) {
    MuseKvArchitectureComparison cmp{};
    cmp.precision = prec;
    cmp.target_vram_kv_budget = target_vram_kv_budget;

    const uint64_t row_b = global_row_bytes(prec);
    const uint64_t page_b = global_page_bytes(prec);
    const uint64_t local_phys_per_slot = local_swa_physical_bytes_per_slot + local_df2_logits_bytes_per_slot;
    const size_t n = session_lengths.size();

    // Shared prefix full pages (only whole 64-row pages are shared across all sessions covering shared_prefix_rows).
    const size_t shared_full_pages = shared_prefix_rows / kPageRows;
    size_t sessions_sharing = 0;
    for (size_t len : session_lengths) {
        if (len >= shared_full_pages * kPageRows && shared_full_pages > 0) ++sessions_sharing;
    }

    uint64_t unique_pages = (sessions_sharing > 0) ? shared_full_pages : 0u;
    uint64_t unique_useful_rows = (sessions_sharing > 0) ? (uint64_t(shared_full_pages) * kPageRows) : 0u;
    uint64_t frag_rows = 0;
    size_t max_len = 0;
    size_t max_len_idx = 0;
    uint64_t sum_all_rows = 0;

    for (size_t idx = 0; idx < n; ++idx) {
        const size_t len = session_lengths[idx];
        if (len > max_len) {
            max_len = len;
            max_len_idx = idx;
        }
        sum_all_rows += len;
        const size_t total_p = (len + kPageRows - 1u) / kPageRows;
        const size_t own_p = (sessions_sharing > 0 && len >= shared_full_pages * kPageRows)
                                 ? (total_p - shared_full_pages)
                                 : total_p;
        unique_pages += own_p;
        const size_t own_rows = (sessions_sharing > 0 && len >= shared_full_pages * kPageRows)
                                    ? (len - shared_full_pages * kPageRows)
                                    : len;
        unique_useful_rows += own_rows;
        const size_t rem = len % kPageRows;
        if (rem != 0) frag_rows += (kPageRows - rem);
    }

    // 1. Shared live-page pool
    auto& sp = cmp.shared_page_pool;
    sp.mode = "shared_page_pool";
    sp.vram_global_kv_bytes = unique_pages * page_b;
    sp.vram_unique_useful_bytes = unique_useful_rows * row_b;
    sp.vram_fragmentation_bytes = frag_rows * row_b;
    sp.vram_local_swa_logical_bytes = uint64_t(n) * local_swa_logical_bytes_per_slot;
    sp.vram_local_swa_physical_bytes = uint64_t(n) * local_swa_physical_bytes_per_slot;
    sp.vram_local_df2_logits_bytes = uint64_t(n) * local_df2_logits_bytes_per_slot;
    sp.vram_local_swa_df2_bytes = uint64_t(n) * local_phys_per_slot;
    sp.vram_total_kv_bytes = sp.vram_global_kv_bytes + sp.vram_local_swa_df2_bytes;
    sp.ram_spill_bytes = 0;
    sp.fits_vram_budget = (sp.vram_total_kv_bytes <= target_vram_kv_budget);

    // 2. Static per-slot full-context reservation
    auto& st = cmp.static_slot_reservation;
    st.mode = "static_slot_reservation";
    const uint64_t static_rows_per_slot = static_max_ctx_per_slot;
    st.vram_global_kv_bytes = uint64_t(n) * static_rows_per_slot * row_b;
    st.vram_unique_useful_bytes = sum_all_rows * row_b;
    st.vram_fragmentation_bytes =
        (st.vram_global_kv_bytes >= st.vram_unique_useful_bytes)
            ? (st.vram_global_kv_bytes - st.vram_unique_useful_bytes)
            : 0u;
    st.vram_local_swa_logical_bytes = uint64_t(n) * local_swa_logical_bytes_per_slot;
    st.vram_local_swa_physical_bytes = uint64_t(n) * local_swa_physical_bytes_per_slot;
    st.vram_local_df2_logits_bytes = uint64_t(n) * local_df2_logits_bytes_per_slot;
    st.vram_local_swa_df2_bytes = uint64_t(n) * local_phys_per_slot;
    st.vram_total_kv_bytes = st.vram_global_kv_bytes + st.vram_local_swa_df2_bytes;
    st.ram_spill_bytes = 0;
    st.fits_vram_budget = (st.vram_total_kv_bytes <= target_vram_kv_budget);

    // 3. Sequential parking (1 live request in VRAM, N-1 parked in host RAM with logical SWA + DF2 spill!)
    auto& sq = cmp.sequential_parking;
    sq.mode = "sequential_parking";
    const uint64_t live_pages = (max_len + kPageRows - 1u) / kPageRows;
    sq.vram_global_kv_bytes = live_pages * page_b;
    sq.vram_unique_useful_bytes = uint64_t(max_len) * row_b;
    sq.vram_fragmentation_bytes = (max_len % kPageRows) ? ((kPageRows - (max_len % kPageRows)) * row_b) : 0u;
    sq.vram_local_swa_logical_bytes = (n > 0) ? local_swa_logical_bytes_per_slot : 0u;
    sq.vram_local_swa_physical_bytes = (n > 0) ? local_swa_physical_bytes_per_slot : 0u;
    sq.vram_local_df2_logits_bytes = (n > 0) ? local_df2_logits_bytes_per_slot : 0u;
    sq.vram_local_swa_df2_bytes = (n > 0) ? local_phys_per_slot : 0u;
    sq.vram_total_kv_bytes = sq.vram_global_kv_bytes + sq.vram_local_swa_df2_bytes;

    MuseSharedPagePoolConfig spill_cfg{};
    spill_cfg.local_swa_logical_bytes_per_slot = local_swa_logical_bytes_per_slot;
    spill_cfg.local_df2_logits_bytes_per_slot = local_df2_logits_bytes_per_slot;
    spill_cfg.preempt_local_mode = PreemptLocalStateMode::SpillToHostRam;
    uint64_t parked_ram = 0;
    for (size_t idx = 0; idx < n; ++idx) {
        if (idx == max_len_idx) continue;
        parked_ram += uint64_t(session_lengths[idx]) * row_b;
        parked_ram += compute_preempt_local_spill_bytes(spill_cfg, session_lengths[idx]);
    }
    sq.ram_spill_bytes = parked_ram;
    sq.fits_vram_budget = (sq.vram_total_kv_bytes <= target_vram_kv_budget);

    return cmp;
}

// Optional callback for simulating page copy/write faults during append/COW/resume (return false or throw to fail).
using PageCopyHookFn = std::function<bool(uint32_t page_id, uint64_t alloc_incarnation, bool is_cow_split)>;
// Optional callback for explicit local SWA/DF2 reconstruction validation on resume in ReconstructOnResume mode.
using LocalStateReconstructHookFn = std::function<bool(uint64_t session_id, size_t total_rows, uint32_t valid_swa_rows)>;
// Optional deterministic allocation fault injector for adversarial exception-safety tests.
using PageAllocFaultFn = std::function<void(const char* site)>;

namespace detail {

struct PagePayload {
    std::array<uint64_t, kPageRows> row_tokens{};
    PagePayload() noexcept { row_tokens.fill(kPoisonMarker); }
};

enum class PinGroupState : uint8_t {
    Attached = 0,         // Attached to core_->pages[page_id].pin_group
    RetainedCow = 1,      // Detached onto retained COW snapshot list (charged in retained_cow_bytes)
    ShutdownDetached = 2, // Detached by shutdown() onto detached shutdown list (charged in detached_shutdown_bytes)
    Released = 3,         // Last lease dropped; unlinked from all lists
};

// Pre-allocated tracking node shared by all PagePinLeases pinned to the same physical payload version.
// Intrusively linked under PoolCore::mu -> 0-alloc transition on COW retention and shutdown()!
struct PagePinGroup {
    uint64_t pool_config_gen = 0;
    uint32_t page_id = kInvalidPhysPage;
    uint64_t alloc_incarnation = 0;
    uint64_t page_bytes = 0;
    uint32_t active_leases = 0;
    PinGroupState state = PinGroupState::Attached;
    PagePinGroup* prev = nullptr;
    PagePinGroup* next = nullptr;
};

struct PhysicalPage {
    uint32_t page_id = kInvalidPhysPage;
    uint64_t alloc_incarnation = 0; // monotonic across entire pool lifetime; 0 when free/poisoned
    uint32_t committed_rows = 0;    // [0, kPageRows]; committed valid row watermark
    uint32_t refcount = 0;
    uint32_t pin_leases = 0;
    bool allocated = false;
    bool poisoned = true;
    std::shared_ptr<PagePayload> payload;
    std::shared_ptr<PagePinGroup> pin_group; // non-null iff pin_leases > 0 on current payload
};

struct SessionState {
    uint64_t session_id = 0;
    size_t total_rows = 0;
    bool preempted = false;
    bool local_state_needs_reconstruction = false;
    std::vector<PageAddress> page_table; // Logical page idx -> bound 5-tuple PageAddress
    // Bounded host RAM spill storage when preempted (strictly accounted under max_ram_spill_bytes).
    std::vector<uint64_t> ram_spilled_rows;
    uint64_t ram_spill_global_kv_bytes = 0;
    uint64_t ram_spill_local_swa_df2_bytes = 0;
    uint64_t ram_spill_bytes = 0;
};

inline void link_group_locked(PagePinGroup*& head, PagePinGroup* node) noexcept {
    node->prev = nullptr;
    node->next = head;
    if (head) head->prev = node;
    head = node;
}

inline void unlink_group_locked(PagePinGroup*& head, PagePinGroup* node) noexcept {
    if (node->prev) node->prev->next = node->next;
    else if (head == node) head = node->next;
    if (node->next) node->next->prev = node->prev;
    node->prev = nullptr;
    node->next = nullptr;
}

struct PoolCore {
    mutable std::mutex mu;
    std::condition_variable drain_cv;

    uint64_t instance_id = next_pool_instance_id();
    uint64_t config_gen = 0;            // Monotonic across configure() & shutdown(), never resets
    uint64_t next_alloc_incarnation = 0; // Monotonic across entire pool lifetime, never resets
    MuseSharedPagePoolConfig config{};
    bool enabled = false;
    bool stop = true;
    std::atomic<bool> cancel_all{false};

    uint64_t next_session_id = 0;
    uint64_t page_bytes = 0;
    uint64_t local_swa_logical_bytes = 0;
    uint64_t local_swa_physical_bytes = 0;
    uint64_t local_df2_logits_bytes = 0;
    uint64_t local_slot_bytes = 0;

    std::vector<PhysicalPage> pages;
    std::vector<uint32_t> freelist;
    std::unordered_map<uint64_t, SessionState> sessions;

    // Intrusive lists of live unattached pin groups (0-alloc splice/unlink under mu!).
    // Lifetime of each PagePinGroup is guaranteed by the live PageLeaseBody objects holding shared_ptr<PagePinGroup>.
    PagePinGroup* retained_cow_head = nullptr;
    uint32_t retained_cow_group_count = 0;
    uint64_t retained_cow_bytes = 0;

    PagePinGroup* detached_shutdown_head = nullptr;
    uint32_t detached_shutdown_group_count = 0;
    uint64_t detached_shutdown_bytes = 0;

    PagePoolStats stats{};
    PageAllocFaultFn alloc_fault_fn;

    uint64_t count_unattached_leases_locked() const noexcept {
        uint64_t n = 0;
        for (const auto* g = retained_cow_head; g != nullptr; g = g->next) n += g->active_leases;
        for (const auto* g = detached_shutdown_head; g != nullptr; g = g->next) n += g->active_leases;
        return n;
    }

    uint32_t live_unattached_versions_locked() const noexcept {
        return retained_cow_group_count + detached_shutdown_group_count;
    }

    // Admissible physical pages remaining under the hard global physical page & VRAM byte cap:
    //   allocated_physical_pages + retained_cow_group_count + detached_shutdown_group_count <= total_physical_pages
    //   AND live_global_kv_bytes <= total_physical_pages * page_bytes.
    uint32_t admissible_free_pages_locked() const noexcept {
        if (!enabled || stop || stats.total_physical_pages == 0 || page_bytes == 0) return 0u;
        const uint64_t total_cap = stats.total_physical_pages;
        const uint64_t used_versions =
            uint64_t(stats.allocated_physical_pages) + uint64_t(live_unattached_versions_locked());
        if (used_versions >= total_cap) return 0u;
        const uint64_t by_pages = total_cap - used_versions;

        uint64_t max_bytes = 0;
        if (!checked_mul_u64(total_cap, page_bytes, max_bytes)) return 0u;
        if (stats.live_global_kv_bytes >= max_bytes) return 0u;
        const uint64_t by_bytes = (max_bytes - stats.live_global_kv_bytes) / page_bytes;

        const uint64_t avail = std::min<uint64_t>(std::min<uint64_t>(by_pages, by_bytes), uint64_t(freelist.size()));
        return static_cast<uint32_t>(avail);
    }

    void sync_budget_stats_locked() noexcept {
        stats.retained_cow_pages = retained_cow_group_count;
        stats.detached_shutdown_pages = detached_shutdown_group_count;
        stats.retained_cow_bytes = retained_cow_bytes;
        stats.free_physical_pages = admissible_free_pages_locked();
    }

    void update_live_local_bytes_locked() noexcept {
        const uint64_t n = static_cast<uint64_t>(stats.active_live_sessions);
        stats.live_local_swa_logical_bytes = n * local_swa_logical_bytes;
        stats.live_local_swa_physical_bytes = n * local_swa_physical_bytes;
        stats.live_local_df2_logits_bytes = n * local_df2_logits_bytes;
        stats.live_local_slot_bytes = n * local_slot_bytes;
    }

    void release_live_pin(const std::shared_ptr<PagePinGroup>& grp) noexcept {
        // Declared BEFORE lock_guard so any moved PagePinGroup ref is dropped strictly AFTER mu unlocks!
        std::shared_ptr<PagePinGroup> deferred_group_drop;
        {
            std::lock_guard<std::mutex> lk(mu);
            if (stats.active_pin_leases > 0) --stats.active_pin_leases;
            if (grp) {
                if (grp->active_leases > 1) {
                    --grp->active_leases;
                    if (grp->state == PinGroupState::Attached &&
                        grp->pool_config_gen == config_gen &&
                        grp->page_id < pages.size() &&
                        pages[grp->page_id].alloc_incarnation == grp->alloc_incarnation &&
                        pages[grp->page_id].pin_group.get() == grp.get()) {
                        pages[grp->page_id].pin_leases = grp->active_leases;
                    }
                } else {
                    grp->active_leases = 0;
                    if (grp->state == PinGroupState::Attached) {
                        if (grp->pool_config_gen == config_gen &&
                            grp->page_id < pages.size() &&
                            pages[grp->page_id].alloc_incarnation == grp->alloc_incarnation &&
                            pages[grp->page_id].pin_group.get() == grp.get()) {
                            pages[grp->page_id].pin_leases = 0;
                            deferred_group_drop = std::move(pages[grp->page_id].pin_group);
                        }
                        grp->state = PinGroupState::Released;
                    } else if (grp->state == PinGroupState::RetainedCow) {
                        unlink_group_locked(retained_cow_head, grp.get());
                        if (retained_cow_group_count > 0) --retained_cow_group_count;
                        if (retained_cow_bytes >= grp->page_bytes) retained_cow_bytes -= grp->page_bytes;
                        if (stats.live_global_kv_bytes >= grp->page_bytes) {
                            stats.live_global_kv_bytes -= grp->page_bytes;
                        }
                        grp->state = PinGroupState::Released;
                        sync_budget_stats_locked();
                    } else if (grp->state == PinGroupState::ShutdownDetached) {
                        unlink_group_locked(detached_shutdown_head, grp.get());
                        if (detached_shutdown_group_count > 0) --detached_shutdown_group_count;
                        if (detached_shutdown_bytes >= grp->page_bytes) detached_shutdown_bytes -= grp->page_bytes;
                        if (stats.live_global_kv_bytes >= grp->page_bytes) {
                            stats.live_global_kv_bytes -= grp->page_bytes;
                        }
                        grp->state = PinGroupState::Released;
                        sync_budget_stats_locked();
                    }
                }
            }
        }
        drain_cv.notify_all();
    }
};

struct PageLeaseBody {
    std::weak_ptr<PoolCore> core;
    PageAddress addr{};
    std::shared_ptr<const PagePayload> payload;
    std::shared_ptr<PagePinGroup> group;
    bool armed = false; // Armed ONLY AFTER pin publication succeeds!

    PageLeaseBody() noexcept = default;

    ~PageLeaseBody() noexcept {
        if (!armed) return;
        if (auto c = core.lock()) {
            c->release_live_pin(group);
        }
    }

    PageLeaseBody(const PageLeaseBody&) = delete;
    PageLeaseBody& operator=(const PageLeaseBody&) = delete;
};

} // namespace detail

class MuseSharedPagePool;

// RAII pin lease tied to PoolCore via weak_ptr: prevents eviction/preemption/subtraction of the pinned
// physical page for as long as the consumer holds it (safe across release, async thread, shutdown, dtor!),
// and strictly bounds every read to committed_rows!
class PagePinLease {
public:
    PagePinLease() = default;
    bool valid() const noexcept { return body_ != nullptr && body_->armed && body_->payload != nullptr; }
    PageAddress address() const noexcept { return body_ ? body_->addr : PageAddress{}; }
    uint32_t page_id() const noexcept { return body_ ? body_->addr.page_id : kInvalidPhysPage; }
    uint64_t alloc_incarnation() const noexcept { return body_ ? body_->addr.alloc_incarnation : 0; }
    uint32_t committed_rows() const noexcept { return body_ ? body_->addr.committed_rows : 0; }

    // Strictly bounded read: rejects row_in_page >= committed_rows (never exposes speculative uncommitted rows!).
    uint64_t row_token(uint32_t row_in_page) const {
        if (!valid() || row_in_page >= body_->addr.committed_rows) {
            throw std::out_of_range("muse_pages: row_in_page out of committed_rows range or empty lease");
        }
        return body_->payload->row_tokens[row_in_page];
    }

    // Read-only view of the underlying pinned backing page array (for verifying zero speculative byte exposure).
    std::span<const uint64_t, kPageRows> raw_backing_rows() const {
        if (!valid()) {
            throw std::out_of_range("muse_pages: empty lease");
        }
        return std::span<const uint64_t, kPageRows>(body_->payload->row_tokens);
    }

    void reset() noexcept { body_.reset(); }

private:
    friend class MuseSharedPagePool;
    explicit PagePinLease(std::shared_ptr<detail::PageLeaseBody> b) noexcept : body_(std::move(b)) {}
    std::shared_ptr<detail::PageLeaseBody> body_;
};

struct PagePinResult {
    PagePoolStatus status = PagePoolStatus::Disabled;
    PagePinLease lease{};
};

// Session handle bound to owning pool instance_id, config_gen, and session_id.
// Foreign or stale-generation handles fail closed across ALL pool APIs!
class MuseSessionHandle {
public:
    MuseSessionHandle() = default;
    bool valid() const noexcept { return pool_ != nullptr && pool_instance_id_ != 0 && session_id_ != 0; }
    uint64_t pool_instance_id() const noexcept { return pool_instance_id_; }
    uint64_t pool_config_gen() const noexcept { return pool_config_gen_; }
    uint64_t session_id() const noexcept { return session_id_; }

private:
    friend class MuseSharedPagePool;
    MuseSessionHandle(const MuseSharedPagePool* p, uint64_t inst, uint64_t gen, uint64_t sid) noexcept
        : pool_(p), pool_instance_id_(inst), pool_config_gen_(gen), session_id_(sid) {}

    const MuseSharedPagePool* pool_ = nullptr;
    uint64_t pool_instance_id_ = 0;
    uint64_t pool_config_gen_ = 0;
    uint64_t session_id_ = 0;
};

struct SessionCreateResult {
    PagePoolStatus status = PagePoolStatus::Disabled;
    MuseSessionHandle handle{};
};

class MuseSharedPagePool {
public:
    MuseSharedPagePool() : core_(std::make_shared<detail::PoolCore>()) {}

    explicit MuseSharedPagePool(const MuseSharedPagePoolConfig& cfg)
        : core_(std::make_shared<detail::PoolCore>()) {
        configure(cfg);
    }

    ~MuseSharedPagePool() {
        shutdown();
    }

    MuseSharedPagePool(const MuseSharedPagePool&) = delete;
    MuseSharedPagePool& operator=(const MuseSharedPagePool&) = delete;

    uint64_t instance_id() const noexcept { return core_->instance_id; }

    uint64_t config_gen() const noexcept {
        std::lock_guard<std::mutex> lk(core_->mu);
        return core_->config_gen;
    }

    bool configure(const MuseSharedPagePoolConfig& cfg,
                   const std::function<void()>& prealloc_hook = {}) {
        // Preconstruct pages & payloads outside ALL locks so heavy alloc never holds lifecycle_mu_ or core_->mu,
        // and any swapped/unused shared_ptrs destroy strictly AFTER unlocking!
        const bool will_enable = cfg.enabled && cfg.max_physical_pages > 0;
        const uint64_t new_page_bytes = global_page_bytes(cfg.precision);
        uint64_t new_budget_bytes = 0;
        if (will_enable && !detail::checked_mul_u64(uint64_t(cfg.max_physical_pages), new_page_bytes, new_budget_bytes)) {
            return false;
        }

        std::vector<detail::PhysicalPage> new_pages;
        std::vector<uint32_t> new_freelist;
        if (will_enable) {
            new_pages.resize(cfg.max_physical_pages);
            new_freelist.resize(cfg.max_physical_pages);
            for (uint32_t i = 0; i < cfg.max_physical_pages; ++i) {
                new_pages[i].page_id = i;
                new_pages[i].alloc_incarnation = 0;
                new_pages[i].committed_rows = 0;
                new_pages[i].allocated = false;
                new_pages[i].poisoned = true;
                new_pages[i].payload = std::make_shared<detail::PagePayload>();
                new_freelist[i] = cfg.max_physical_pages - 1u - i; // pop_back gives 0, 1, 2...
            }
            if (cfg.shuffle_freelist && new_freelist.size() > 1) {
                uint64_t x = cfg.shuffle_seed ? cfg.shuffle_seed : 0x664A11CE5EED0001ull;
                for (size_t i = new_freelist.size() - 1; i > 0; --i) {
                    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
                    const size_t j = static_cast<size_t>((x * 0x2545F4914F6CDD1Dull) % (i + 1));
                    std::swap(new_freelist[i], new_freelist[j]);
                }
            }
        }
        if (prealloc_hook) prealloc_hook();

        // Declared BEFORE locks so swapped old state drops strictly AFTER unlocking lifecycle_mu_ & core_->mu!
        std::vector<detail::PhysicalPage> old_pages;
        std::vector<uint32_t> old_freelist;
        std::unordered_map<uint64_t, detail::SessionState> old_sessions;
        PageAllocFaultFn old_fault_fn;

        {
            // Strict lock order: lifecycle_mu_ -> core_->mu (never inverted; lease release only locks core_->mu).
            std::lock_guard<std::mutex> life_lk(lifecycle_mu_);
            std::lock_guard<std::mutex> lk(core_->mu);

            if (will_enable) {
                // Account ALL still-live physical versions (already retained/detached PLUS any currently attached
                // pin groups that this reconfigure would displace into ShutdownDetached) BEFORE committing!
                uint64_t displaced_groups = 0;
                uint64_t displaced_bytes = 0;
                for (const auto& p : core_->pages) {
                    if (p.pin_group != nullptr) {
                        ++displaced_groups;
                        displaced_bytes += p.pin_group->page_bytes;
                    }
                }
                const uint64_t total_carried_versions =
                    uint64_t(core_->live_unattached_versions_locked()) + displaced_groups;
                uint64_t total_carried_bytes = 0;
                if (!detail::checked_add_u64(core_->retained_cow_bytes + core_->detached_shutdown_bytes,
                                             displaced_bytes, total_carried_bytes) ||
                    total_carried_versions > uint64_t(cfg.max_physical_pages) ||
                    total_carried_bytes > new_budget_bytes) {
                    // Fail closed without mutating or stranding any live pool state!
                    return false;
                }
            }

            // Atomically detach any currently-attached pin groups & clear displaced state (0-alloc noexcept!).
            detach_and_clear_pages_locked(old_pages, old_freelist, old_sessions, old_fault_fn);

            const uint64_t retained_bytes = core_->retained_cow_bytes;
            const uint64_t detached_bytes = core_->detached_shutdown_bytes;
            const uint64_t carried_bytes = retained_bytes + detached_bytes;
            const uint64_t carried_leases = core_->count_unattached_leases_locked();

            core_->stats = PagePoolStats{};
            core_->stats.live_global_kv_bytes = carried_bytes;
            core_->stats.peak_live_global_kv_bytes = carried_bytes;
            core_->stats.retained_cow_bytes = retained_bytes;
            core_->stats.peak_retained_cow_bytes = retained_bytes;
            core_->stats.active_pin_leases = carried_leases;

            core_->next_session_id = 0;
            core_->config = cfg;
            core_->page_bytes = new_page_bytes;
            core_->local_swa_logical_bytes = cfg.local_swa_logical_bytes_per_slot;
            core_->local_swa_physical_bytes = cfg.local_swa_bytes_per_slot;
            core_->local_df2_logits_bytes = cfg.local_df2_logits_bytes_per_slot;
            core_->local_slot_bytes = cfg.local_swa_bytes_per_slot + cfg.local_df2_logits_bytes_per_slot;
            core_->enabled = will_enable;
            core_->stop = !will_enable;
            core_->cancel_all.store(false, std::memory_order_release);

            if (!will_enable) {
                core_->sync_budget_stats_locked();
                return false;
            }

            core_->pages.swap(new_pages);
            core_->freelist.swap(new_freelist);
            core_->stats.total_physical_pages = cfg.max_physical_pages;
            core_->stats.page_bytes = core_->page_bytes;
            core_->sync_budget_stats_locked();
        }
        core_->drain_cv.notify_all();
        return true;
    }

    // Tears down pool safely: strictly 0-alloc noexcept!
    // - Serializes with configure() via lifecycle_mu_ (strict order lifecycle_mu_ -> core_->mu);
    // - Poisons & frees all unleased pages;
    // - Any page still held by an outstanding PagePinLease is transitioned via 0-alloc intrusive
    //   list splice to ShutdownDetached (bytes stay accounted until consumer drops lease);
    // - NEVER destroys any shared_ptr while holding core_->mu (zero re-entrant deadlock!).
    void shutdown() noexcept {
        // Declared BEFORE locks so all shared_ptrs & containers destroy strictly AFTER unlock!
        std::vector<detail::PhysicalPage> old_pages;
        std::vector<uint32_t> old_freelist;
        std::unordered_map<uint64_t, detail::SessionState> old_sessions;
        PageAllocFaultFn old_fault_fn;

        {
            std::lock_guard<std::mutex> life_lk(lifecycle_mu_);
            std::lock_guard<std::mutex> lk(core_->mu);
            detach_and_clear_pages_locked(old_pages, old_freelist, old_sessions, old_fault_fn);
        }
        core_->drain_cv.notify_all();
    }

    bool enabled() const noexcept {
        std::lock_guard<std::mutex> lk(core_->mu);
        return core_->enabled;
    }

    void set_allocation_fault_injector(PageAllocFaultFn fn) {
        PageAllocFaultFn old_fn;
        {
            std::lock_guard<std::mutex> lk(core_->mu);
            old_fn = std::move(core_->alloc_fault_fn);
            core_->alloc_fault_fn = std::move(fn);
        }
    }

    void request_cancel() noexcept { core_->cancel_all.store(true, std::memory_order_release); }
    void clear_cancel() noexcept { core_->cancel_all.store(false, std::memory_order_release); }

    SessionCreateResult create_session() {
        SessionCreateResult res{};
        std::lock_guard<std::mutex> lk(core_->mu);
        if (!core_->enabled || core_->stop) {
            res.status = PagePoolStatus::Disabled;
            return res;
        }
        if (core_->alloc_fault_fn) core_->alloc_fault_fn("create_session_prealloc");
        const uint64_t sid = core_->next_session_id + 1;
        detail::SessionState st{};
        st.session_id = sid;
        core_->sessions.emplace(sid, std::move(st));
        core_->next_session_id = sid;
        ++core_->stats.active_live_sessions;
        core_->update_live_local_bytes_locked();

        res.status = PagePoolStatus::Ok;
        res.handle = MuseSessionHandle(this, core_->instance_id, core_->config_gen, sid);
        return res;
    }

    // COW shared-prefix fork: creates child session sharing all parent physical pages (0 pages copied!).
    SessionCreateResult fork_session(const MuseSessionHandle& parent) {
        SessionCreateResult res{};
        std::lock_guard<std::mutex> lk(core_->mu);
        if (!owns_session_locked(parent)) {
            ++core_->stats.foreign_session_rejections;
            res.status = PagePoolStatus::ForeignSession;
            return res;
        }
        if (!core_->enabled || core_->stop) {
            res.status = PagePoolStatus::Disabled;
            return res;
        }
        auto pit = core_->sessions.find(parent.session_id());
        if (pit == core_->sessions.end()) {
            res.status = PagePoolStatus::SessionClosed;
            return res;
        }
        if (pit->second.preempted) {
            res.status = PagePoolStatus::SessionPreempted;
            return res;
        }
        // Validate every parent PageAddress before attaching to child!
        for (const auto& addr : pit->second.page_table) {
            const PagePoolStatus v = validate_page_address_locked(addr);
            if (v != PagePoolStatus::Ok) {
                res.status = v;
                return res;
            }
        }
        if (core_->alloc_fault_fn) core_->alloc_fault_fn("fork_session_prealloc");

        // Preconstruct child session table BEFORE mutating any refcount!
        const uint64_t cid = core_->next_session_id + 1;
        detail::SessionState child{};
        child.session_id = cid;
        child.total_rows = pit->second.total_rows;
        child.page_table = pit->second.page_table;
        auto [cit, inserted] = core_->sessions.emplace(cid, std::move(child));
        if (!inserted) {
            res.status = PagePoolStatus::InvalidInput;
            return res;
        }

        // Purely noexcept refcount increments!
        for (const auto& addr : cit->second.page_table) {
            ++core_->pages[addr.page_id].refcount;
        }
        core_->next_session_id = cid;
        ++core_->stats.active_live_sessions;
        core_->update_live_local_bytes_locked();

        res.status = PagePoolStatus::Ok;
        res.handle = MuseSessionHandle(this, core_->instance_id, core_->config_gen, cid);
        return res;
    }

    // Appends `row_tokens` to `session`, allocating physical 64-row pages dynamically and performing
    // COW fork-on-write if modifying a shared partial tail page.
    // All tail mutations & new-page links are STAGED off-page until the ENTIRE transaction succeeds:
    // - Never exposes speculative uncommitted writes on a pinned page (logical OR raw backing bytes)!
    // - Accurately charges physical COW/retained bytes when replacing an actively leased tail payload!
    // - Atomic rollback on OutOfPages, CopyFailed, Cancelled, or thrown exception (0 leaked pages!).
    PagePoolStatus append_rows(const MuseSessionHandle& session,
                               std::span<const uint64_t> row_tokens,
                               const PageCopyHookFn& copy_hook = {},
                               const std::atomic<bool>* cancel_flag = nullptr) {
        // Declared BEFORE lock so any swapped payloads/groups drop strictly AFTER unlocking core_->mu!
        std::shared_ptr<detail::PagePayload> deferred_old_tail_payload;
        std::shared_ptr<detail::PagePinGroup> deferred_old_tail_group;
        std::shared_ptr<detail::PagePayload> deferred_staged_tail_payload;
        std::vector<std::shared_ptr<detail::PagePayload>> deferred_unused_payloads;

        std::lock_guard<std::mutex> lk(core_->mu);
        if (!owns_session_locked(session)) {
            ++core_->stats.foreign_session_rejections;
            return PagePoolStatus::ForeignSession;
        }
        if (!core_->enabled || core_->stop) return PagePoolStatus::Disabled;
        auto sit = core_->sessions.find(session.session_id());
        if (sit == core_->sessions.end()) return PagePoolStatus::SessionClosed;
        auto& st = sit->second;
        if (st.preempted) return PagePoolStatus::SessionPreempted;
        if (row_tokens.empty()) return PagePoolStatus::Ok;
        if (core_->cancel_all.load(std::memory_order_acquire) ||
            (cancel_flag && cancel_flag->load(std::memory_order_acquire))) {
            ++core_->stats.cancels_rolled_back;
            return PagePoolStatus::Cancelled;
        }

        const size_t old_rows = st.total_rows;
        const size_t new_rows = old_rows + row_tokens.size();
        const size_t old_pages = st.page_table.size();
        const size_t new_pages = (new_rows + kPageRows - 1u) / kPageRows;
        const size_t tail_rem = old_rows % kPageRows;
        const bool has_old_tail = (tail_rem != 0 && old_pages > 0);

        if (has_old_tail) {
            const PagePoolStatus v = validate_page_address_locked(st.page_table.back());
            if (v != PagePoolStatus::Ok) return v;
        }

        const PageAddress old_tail_addr = has_old_tail ? st.page_table.back() : PageAddress{};
        const bool need_cow_tail = has_old_tail && (core_->pages[old_tail_addr.page_id].refcount > 1);
        const bool tail_in_place_leased =
            has_old_tail && !need_cow_tail && (core_->pages[old_tail_addr.page_id].pin_leases > 0);
        const size_t pages_to_alloc = (new_pages - old_pages) + (need_cow_tail ? 1u : 0u);
        // Include in-place leased-tail COW snapshot in the hard physical page/VRAM budget check
        // BEFORE allocating ANY staging buffer or new page!
        const size_t extra_phys_versions = pages_to_alloc + (tail_in_place_leased ? 1u : 0u);

        if (extra_phys_versions > core_->admissible_free_pages_locked() ||
            pages_to_alloc > core_->freelist.size()) {
            ++core_->stats.out_of_pages_refusals;
            return PagePoolStatus::OutOfPages;
        }

        // Pre-allocate ALL required metadata & payload buffers BEFORE mutating freelist, refcounts, or payloads!
        if (core_->alloc_fault_fn) core_->alloc_fault_fn("append_rows_prealloc");
        st.page_table.reserve(new_pages);

        if (tail_in_place_leased) {
            if (core_->alloc_fault_fn) core_->alloc_fault_fn("append_tail_cow_alloc");
            deferred_staged_tail_payload = std::make_shared<detail::PagePayload>();
        }

        deferred_unused_payloads.reserve(pages_to_alloc);
        for (size_t i = 0; i < pages_to_alloc; ++i) {
            if (core_->alloc_fault_fn) core_->alloc_fault_fn("append_new_page_payload_alloc");
            deferred_unused_payloads.push_back(std::make_shared<detail::PagePayload>());
        }

        std::vector<uint32_t> newly_alloced;
        newly_alloced.reserve(pages_to_alloc);
        std::vector<PageAddress> staged_new_addrs;
        staged_new_addrs.reserve(new_pages - old_pages);

        // RAII rollback guard: since existing tail & session state are NOT mutated until final commit,
        // rollback ONLY frees & poisons any newly allocated physical pages!
        bool committed = false;
        struct AppendRollbackGuard {
            MuseSharedPagePool* self;
            std::vector<uint32_t>* newly_alloced;
            bool* committed;

            ~AppendRollbackGuard() noexcept {
                if (*committed) return;
                for (uint32_t pid : *newly_alloced) {
                    self->free_and_poison_page_locked(pid);
                }
            }
        } guard{this, &newly_alloced, &committed};

        size_t payload_cursor = 0;
        size_t tok_cursor = 0;

        // Stage Step 1: Prepare existing partial tail page OFF-PAGE (zero live mutations yet!).
        PageAddress staged_cow_addr{};
        std::array<uint64_t, kPageRows> staged_tail_tokens{};
        uint32_t staged_tail_committed = 0;

        if (has_old_tail) {
            const size_t fill = std::min(size_t(kPageRows - tail_rem), row_tokens.size());
            staged_tail_committed = static_cast<uint32_t>(tail_rem + fill);
            const auto& src = core_->pages[old_tail_addr.page_id];

            if (need_cow_tail) {
                const uint32_t cow_pid = alloc_page_locked(std::move(deferred_unused_payloads[payload_cursor++]),
                                                           staged_tail_committed);
                newly_alloced.push_back(cow_pid);
                auto& dst = core_->pages[cow_pid];
                for (size_t r = 0; r < tail_rem; ++r) dst.payload->row_tokens[r] = src.payload->row_tokens[r];
                for (size_t r = 0; r < fill; ++r) dst.payload->row_tokens[tail_rem + r] = row_tokens[tok_cursor++];
                // Remaining rows [staged_tail_committed, kPageRows) stay kPoisonMarker.
                if (copy_hook && !copy_hook(cow_pid, dst.alloc_incarnation, /*is_cow_split=*/true)) {
                    ++core_->stats.copy_failures_rolled_back;
                    return PagePoolStatus::CopyFailed;
                }
                if (core_->cancel_all.load(std::memory_order_acquire) ||
                    (cancel_flag && cancel_flag->load(std::memory_order_acquire))) {
                    ++core_->stats.cancels_rolled_back;
                    return PagePoolStatus::Cancelled;
                }
                staged_cow_addr = make_page_address_locked(cow_pid, dst.alloc_incarnation, staged_tail_committed);
            } else {
                // Stage off-page: NEVER write speculative rows into src.payload until ENTIRE tx commits!
                staged_tail_tokens.fill(kPoisonMarker);
                for (size_t r = 0; r < tail_rem; ++r) staged_tail_tokens[r] = src.payload->row_tokens[r];
                for (size_t r = 0; r < fill; ++r) staged_tail_tokens[tail_rem + r] = row_tokens[tok_cursor++];
                if (tail_in_place_leased) {
                    deferred_staged_tail_payload->row_tokens = staged_tail_tokens;
                }
                if (copy_hook && !copy_hook(src.page_id, src.alloc_incarnation, /*is_cow_split=*/false)) {
                    ++core_->stats.copy_failures_rolled_back;
                    return PagePoolStatus::CopyFailed;
                }
                if (core_->cancel_all.load(std::memory_order_acquire) ||
                    (cancel_flag && cancel_flag->load(std::memory_order_acquire))) {
                    ++core_->stats.cancels_rolled_back;
                    return PagePoolStatus::Cancelled;
                }
            }
        }

        // Stage Step 2: Allocate and populate any brand-new pages.
        while (tok_cursor < row_tokens.size()) {
            const size_t fill = std::min(size_t(kPageRows), row_tokens.size() - tok_cursor);
            const uint32_t pid = alloc_page_locked(std::move(deferred_unused_payloads[payload_cursor++]),
                                                   static_cast<uint32_t>(fill));
            newly_alloced.push_back(pid);
            auto& p = core_->pages[pid];
            for (size_t r = 0; r < fill; ++r) {
                p.payload->row_tokens[r] = row_tokens[tok_cursor++];
            }
            if (copy_hook && !copy_hook(pid, p.alloc_incarnation, /*is_cow_split=*/false)) {
                ++core_->stats.copy_failures_rolled_back;
                return PagePoolStatus::CopyFailed;
            }
            if (core_->cancel_all.load(std::memory_order_acquire) ||
                (cancel_flag && cancel_flag->load(std::memory_order_acquire))) {
                ++core_->stats.cancels_rolled_back;
                return PagePoolStatus::Cancelled;
            }
            staged_new_addrs.push_back(
                make_page_address_locked(pid, p.alloc_incarnation, static_cast<uint32_t>(fill)));
        }

        // Final Commit Point (100% noexcept — ALL allocations, copy_hooks, and cancel checks succeeded!):
        if (has_old_tail) {
            if (need_cow_tail) {
                --core_->pages[old_tail_addr.page_id].refcount;
                st.page_table.back() = staged_cow_addr;
                ++core_->stats.total_cow_splits;
            } else {
                auto& tail_p = core_->pages[old_tail_addr.page_id];
                const bool overwrote_prior_rows = (tail_rem < tail_p.committed_rows);
                if (tail_in_place_leased) {
                    // Transition existing lease group to RetainedCow & charge physical COW/retained bytes!
                    retain_cow_pin_group_locked(tail_p, deferred_old_tail_group);
                    deferred_old_tail_payload = std::move(tail_p.payload);
                    tail_p.payload = std::move(deferred_staged_tail_payload);
                } else {
                    tail_p.payload->row_tokens = staged_tail_tokens;
                }
                if (overwrote_prior_rows) {
                    // Destructive overwrite of previously committed rows (e.g., child truncated while shared,
                    // then sibling freed, then child appended different rows) MUST advance content version!
                    tail_p.alloc_incarnation = ++core_->next_alloc_incarnation;
                    st.page_table.back().alloc_incarnation = tail_p.alloc_incarnation;
                }
                tail_p.committed_rows = staged_tail_committed;
                st.page_table.back().committed_rows = staged_tail_committed;
            }
        }
        for (const auto& addr : staged_new_addrs) {
            st.page_table.push_back(addr); // capacity reserved above -> noexcept!
        }
        st.total_rows = new_rows;
        committed = true;
        return PagePoolStatus::Ok;
    }

    // Truncates session back to `new_total_rows` (partial accept / rollback / cancel), freeing &
    // poisoning any physical pages whose refcount drops to 0. Refuses PagePinned if a page being
    // freed is currently held by a PagePinLease!
    PagePoolStatus rollback_rows(const MuseSessionHandle& session, size_t new_total_rows) {
        std::shared_ptr<detail::PagePayload> deferred_old_tail_payload;
        std::shared_ptr<detail::PagePinGroup> deferred_old_tail_group;
        std::shared_ptr<detail::PagePayload> staged_shrunk_payload;

        std::lock_guard<std::mutex> lk(core_->mu);
        if (!owns_session_locked(session)) {
            ++core_->stats.foreign_session_rejections;
            return PagePoolStatus::ForeignSession;
        }
        if (!core_->enabled || core_->stop) return PagePoolStatus::Disabled;
        auto sit = core_->sessions.find(session.session_id());
        if (sit == core_->sessions.end()) return PagePoolStatus::SessionClosed;
        auto& st = sit->second;
        if (st.preempted) return PagePoolStatus::SessionPreempted;
        if (new_total_rows > st.total_rows) return PagePoolStatus::InvalidInput;
        if (new_total_rows == st.total_rows) return PagePoolStatus::Ok;

        const size_t keep_pages = (new_total_rows + kPageRows - 1u) / kPageRows;
        // Fail closed BEFORE mutating if any page that would reach refcount==0 is currently pinned!
        for (size_t i = keep_pages; i < st.page_table.size(); ++i) {
            const auto& p = core_->pages[st.page_table[i].page_id];
            if (p.refcount == 1 && p.pin_leases > 0) {
                ++core_->stats.pinned_eviction_refusals;
                return PagePoolStatus::PagePinned;
            }
        }

        // If shrinking within an exclusive partial tail page that has active read leases, pre-allocate
        // a COW payload BEFORE mutating anything so existing lease holders keep their immutable snapshot!
        const bool shrinking_tail = (keep_pages > 0 && keep_pages <= st.page_table.size());
        uint32_t new_tail_rows = 0;
        bool cow_shrunk_tail = false;
        if (shrinking_tail) {
            const size_t rem = new_total_rows % kPageRows;
            new_tail_rows = static_cast<uint32_t>(rem == 0 ? kPageRows : rem);
            auto& tail_addr = st.page_table[keep_pages - 1u];
            auto& tail_p = core_->pages[tail_addr.page_id];
            if (tail_p.refcount == 1 && new_tail_rows < tail_p.committed_rows && tail_p.pin_leases > 0) {
                // Enforce global physical page/VRAM budget BEFORE allocating rollback COW staging buffer!
                if (core_->admissible_free_pages_locked() < 1u) {
                    ++core_->stats.out_of_pages_refusals;
                    return PagePoolStatus::OutOfPages;
                }
                if (core_->alloc_fault_fn) core_->alloc_fault_fn("rollback_tail_cow_alloc");
                staged_shrunk_payload = std::make_shared<detail::PagePayload>();
                for (uint32_t r = 0; r < new_tail_rows; ++r) {
                    staged_shrunk_payload->row_tokens[r] = tail_p.payload->row_tokens[r];
                }
                cow_shrunk_tail = true;
            }
        }

        // Purely noexcept commit:
        for (size_t i = keep_pages; i < st.page_table.size(); ++i) {
            release_page_ref_locked(st.page_table[i].page_id);
        }
        st.page_table.resize(keep_pages);

        if (shrinking_tail) {
            auto& tail_addr = st.page_table[keep_pages - 1u];
            auto& tail_p = core_->pages[tail_addr.page_id];
            tail_addr.committed_rows = new_tail_rows;
            if (tail_p.refcount == 1 && new_tail_rows < tail_p.committed_rows) {
                if (cow_shrunk_tail) {
                    retain_cow_pin_group_locked(tail_p, deferred_old_tail_group);
                    deferred_old_tail_payload = std::move(tail_p.payload);
                    tail_p.payload = std::move(staged_shrunk_payload);
                } else {
                    for (uint32_t r = new_tail_rows; r < kPageRows; ++r) {
                        tail_p.payload->row_tokens[r] = kPoisonMarker;
                    }
                }
                // Advance monotonic content/version identity on destructive rollback so ANY previously
                // saved raw PageAddress fails closed even if subsequent appends reuse the same page_id!
                tail_p.alloc_incarnation = ++core_->next_alloc_incarnation;
                tail_p.committed_rows = new_tail_rows;
                tail_addr.alloc_incarnation = tail_p.alloc_incarnation;
            }
        }

        st.total_rows = new_total_rows;
        return PagePoolStatus::Ok;
    }

    // Pins logical page `logical_page_idx` of `session`, returning an RAII PagePinLease.
    PagePinResult pin_logical_page(const MuseSessionHandle& session, size_t logical_page_idx) {
        // Declared BEFORE lock so any allocated body/group drops strictly AFTER unlocking core_->mu!
        std::shared_ptr<detail::PageLeaseBody> deferred_body;
        std::shared_ptr<detail::PagePinGroup> deferred_group;
        PagePinResult res{};
        {
            std::unique_lock<std::mutex> lk(core_->mu);
            if (!owns_session_locked(session)) {
                ++core_->stats.foreign_session_rejections;
                res.status = PagePoolStatus::ForeignSession;
                return res;
            }
            if (!core_->enabled || core_->stop) {
                res.status = PagePoolStatus::Disabled;
                return res;
            }
            auto sit = core_->sessions.find(session.session_id());
            if (sit == core_->sessions.end()) {
                res.status = PagePoolStatus::SessionClosed;
                return res;
            }
            if (sit->second.preempted) {
                res.status = PagePoolStatus::SessionPreempted;
                return res;
            }
            if (logical_page_idx >= sit->second.page_table.size()) {
                res.status = PagePoolStatus::InvalidInput;
                return res;
            }
            const PageAddress addr = sit->second.page_table[logical_page_idx];
            res = pin_physical_page_locked(addr, deferred_body, deferred_group);
        }
        return res;
    }

    // Pins a physical page by full 5-tuple PageAddress — rejects foreign pool, stale configure() gen,
    // stale alloc_incarnation, or out-of-range committed_rows fail-closed!
    PagePinResult pin_physical_page(const PageAddress& addr) {
        std::shared_ptr<detail::PageLeaseBody> deferred_body;
        std::shared_ptr<detail::PagePinGroup> deferred_group;
        PagePinResult res{};
        {
            std::unique_lock<std::mutex> lk(core_->mu);
            if (!core_->enabled || core_->stop) {
                res.status = PagePoolStatus::Disabled;
                return res;
            }
            res = pin_physical_page_locked(addr, deferred_body, deferred_group);
        }
        return res;
    }

    // Validates all 5 fields of a PageAddress fail-closed (for explicit lookup / attach checks).
    PagePoolStatus validate_page_address(const PageAddress& addr) const {
        std::lock_guard<std::mutex> lk(core_->mu);
        if (!core_->enabled || core_->stop) return PagePoolStatus::Disabled;
        return validate_page_address_locked(addr);
    }

    // Direct physical read by full 5-tuple PageAddress (validates all 5 fields + row_in_page < committed_rows!).
    PagePoolStatus read_physical_row_token(const PageAddress& addr, uint32_t row_in_page, uint64_t& out_tok) const {
        std::lock_guard<std::mutex> lk(core_->mu);
        if (!core_->enabled || core_->stop) return PagePoolStatus::Disabled;
        const PagePoolStatus v = validate_page_address_locked(addr);
        if (v != PagePoolStatus::Ok) return v;
        if (row_in_page >= addr.committed_rows) return PagePoolStatus::InvalidInput;
        out_tok = core_->pages[addr.page_id].payload->row_tokens[row_in_page];
        return PagePoolStatus::Ok;
    }

    // Reads row token at `row_idx` inside `session` (validating all 5 PageAddress fields!).
    PagePoolStatus read_row_token(const MuseSessionHandle& session, size_t row_idx, uint64_t& out_tok) const {
        std::lock_guard<std::mutex> lk(core_->mu);
        if (!owns_session_locked(session)) {
            ++core_->stats.foreign_session_rejections;
            return PagePoolStatus::ForeignSession;
        }
        if (!core_->enabled || core_->stop) return PagePoolStatus::Disabled;
        auto sit = core_->sessions.find(session.session_id());
        if (sit == core_->sessions.end()) return PagePoolStatus::SessionClosed;
        const auto& st = sit->second;
        if (st.preempted) return PagePoolStatus::SessionPreempted;
        if (row_idx >= st.total_rows) return PagePoolStatus::InvalidInput;
        const PageAddress addr = st.page_table[row_idx / kPageRows];
        const PagePoolStatus v = validate_page_address_locked(addr);
        if (v != PagePoolStatus::Ok) return v;
        const uint32_t row_in_page = static_cast<uint32_t>(row_idx % kPageRows);
        if (row_in_page >= addr.committed_rows) return PagePoolStatus::InvalidInput;
        out_tok = core_->pages[addr.page_id].payload->row_tokens[row_in_page];
        return PagePoolStatus::Ok;
    }

    // Returns the full 5-tuple PageAddress of a session's logical page (validating before returning!).
    PagePoolStatus logical_page_address(const MuseSessionHandle& session,
                                        size_t logical_page_idx,
                                        PageAddress& out_addr) const {
        std::lock_guard<std::mutex> lk(core_->mu);
        if (!owns_session_locked(session)) {
            ++core_->stats.foreign_session_rejections;
            return PagePoolStatus::ForeignSession;
        }
        if (!core_->enabled || core_->stop) return PagePoolStatus::Disabled;
        auto sit = core_->sessions.find(session.session_id());
        if (sit == core_->sessions.end()) return PagePoolStatus::SessionClosed;
        if (sit->second.preempted) return PagePoolStatus::SessionPreempted;
        if (logical_page_idx >= sit->second.page_table.size()) return PagePoolStatus::InvalidInput;
        const PageAddress addr = sit->second.page_table[logical_page_idx];
        const PagePoolStatus v = validate_page_address_locked(addr);
        if (v != PagePoolStatus::Ok) return v;
        out_addr = addr;
        return PagePoolStatus::Ok;
    }

    // Inspects whether a physical page is currently poisoned with kPoisonMarker (for freed-page poison verification).
    bool is_physical_page_poisoned(uint32_t page_id) const {
        std::lock_guard<std::mutex> lk(core_->mu);
        if (page_id >= core_->pages.size()) return false;
        const auto& p = core_->pages[page_id];
        if (!p.poisoned || p.allocated || p.alloc_incarnation != 0 || p.committed_rows != 0 || !p.payload) {
            return false;
        }
        for (uint64_t v : p.payload->row_tokens) {
            if (v != kPoisonMarker) return false;
        }
        return true;
    }

    // Bounded preemption-to-RAM fallback:
    // - Copies session's global KV rows into bounded RAM spill budget;
    // - Charges local SWA/DF2 host spill bytes (SpillToHostRam, default) OR marks explicit
    //   local_state_needs_reconstruction (ReconstructOnResume) — NEVER silently 0 cost!
    // - Releases physical VRAM pages (poisons freed pages) & live SWA/DF2 VRAM slot reservation.
    // - Refuses PagePinned if ANY page is pinned!
    PagePoolStatus preempt_session_to_ram(const MuseSessionHandle& session) {
        std::lock_guard<std::mutex> lk(core_->mu);
        if (!owns_session_locked(session)) {
            ++core_->stats.foreign_session_rejections;
            return PagePoolStatus::ForeignSession;
        }
        if (!core_->enabled || core_->stop) return PagePoolStatus::Disabled;
        auto sit = core_->sessions.find(session.session_id());
        if (sit == core_->sessions.end()) return PagePoolStatus::SessionClosed;
        auto& st = sit->second;
        if (st.preempted) return PagePoolStatus::SessionPreempted;

        // Check pin leases & validate addresses FIRST (cannot preempt while any page is pinned!).
        for (const auto& addr : st.page_table) {
            const PagePoolStatus v = validate_page_address_locked(addr);
            if (v != PagePoolStatus::Ok) return v;
            if (core_->pages[addr.page_id].pin_leases > 0) {
                ++core_->stats.pinned_eviction_refusals;
                return PagePoolStatus::PagePinned;
            }
        }

        // Compute global KV + local SWA/DF2 host spill bytes with overflow checks!
        uint64_t global_spill_bytes = 0;
        if (!detail::checked_mul_u64(uint64_t(st.total_rows), global_row_bytes(core_->config.precision),
                                     global_spill_bytes)) {
            return PagePoolStatus::RamSpillBudgetExceeded;
        }
        const uint64_t local_spill_bytes = compute_preempt_local_spill_bytes(core_->config, st.total_rows);
        uint64_t total_spill_bytes = 0;
        if (!detail::checked_add_u64(global_spill_bytes, local_spill_bytes, total_spill_bytes)) {
            return PagePoolStatus::RamSpillBudgetExceeded;
        }
        if (total_spill_bytes > core_->config.max_ram_spill_bytes ||
            total_spill_bytes > core_->config.max_ram_spill_bytes - core_->stats.ram_spill_bytes) {
            return PagePoolStatus::RamSpillBudgetExceeded;
        }

        if (core_->alloc_fault_fn) core_->alloc_fault_fn("preempt_ram_alloc");
        std::vector<uint64_t> spilled;
        spilled.reserve(st.total_rows);
        for (size_t r = 0; r < st.total_rows; ++r) {
            const auto& p = core_->pages[st.page_table[r / kPageRows].page_id];
            spilled.push_back(p.payload->row_tokens[r % kPageRows]);
        }

        // Purely noexcept transition: release VRAM pages & live slot, publish RAM spill!
        for (const auto& addr : st.page_table) {
            release_page_ref_locked(addr.page_id);
        }
        st.page_table.clear();
        st.ram_spilled_rows = std::move(spilled);
        st.ram_spill_global_kv_bytes = global_spill_bytes;
        st.ram_spill_local_swa_df2_bytes = local_spill_bytes;
        st.ram_spill_bytes = total_spill_bytes;
        st.local_state_needs_reconstruction =
            (core_->config.preempt_local_mode == PreemptLocalStateMode::ReconstructOnResume);
        st.preempted = true;

        core_->stats.ram_spill_global_kv_bytes += global_spill_bytes;
        core_->stats.ram_spill_local_swa_df2_bytes += local_spill_bytes;
        core_->stats.ram_spill_bytes += total_spill_bytes;
        core_->stats.peak_ram_spill_bytes = std::max(core_->stats.peak_ram_spill_bytes, core_->stats.ram_spill_bytes);
        if (core_->stats.active_live_sessions > 0) --core_->stats.active_live_sessions;
        ++core_->stats.preempted_sessions;
        ++core_->stats.total_preemptions;
        core_->update_live_local_bytes_locked();
        return PagePoolStatus::Ok;
    }

    // Resumes a preempted session from RAM back into freshly allocated physical VRAM pages.
    // If preempted in ReconstructOnResume mode, requires an explicit LocalStateReconstructHookFn
    // that validates/reconstructs local SWA/DF2 state (fails closed otherwise!).
    PagePoolStatus resume_session_from_ram(const MuseSessionHandle& session,
                                           const PageCopyHookFn& copy_hook = {},
                                           const LocalStateReconstructHookFn& reconstruct_hook = {}) {
        std::vector<std::shared_ptr<detail::PagePayload>> deferred_unused_payloads;
        std::lock_guard<std::mutex> lk(core_->mu);
        if (!owns_session_locked(session)) {
            ++core_->stats.foreign_session_rejections;
            return PagePoolStatus::ForeignSession;
        }
        if (!core_->enabled || core_->stop) return PagePoolStatus::Disabled;
        auto sit = core_->sessions.find(session.session_id());
        if (sit == core_->sessions.end()) return PagePoolStatus::SessionClosed;
        auto& st = sit->second;
        if (!st.preempted) return PagePoolStatus::SessionNotPreempted;

        if (st.local_state_needs_reconstruction && !reconstruct_hook) {
            return PagePoolStatus::LocalStateReconstructionRequired;
        }

        const size_t need_pages = (st.total_rows + kPageRows - 1u) / kPageRows;
        if (need_pages > core_->admissible_free_pages_locked() || need_pages > core_->freelist.size()) {
            ++core_->stats.out_of_pages_refusals;
            return PagePoolStatus::OutOfPages;
        }

        if (core_->alloc_fault_fn) core_->alloc_fault_fn("resume_ram_alloc");
        std::vector<PageAddress> new_table;
        new_table.reserve(need_pages);
        deferred_unused_payloads.reserve(need_pages);
        for (size_t i = 0; i < need_pages; ++i) {
            deferred_unused_payloads.push_back(std::make_shared<detail::PagePayload>());
        }

        std::vector<uint32_t> alloced;
        alloced.reserve(need_pages);
        bool committed = false;
        struct ResumeGuard {
            MuseSharedPagePool* self;
            std::vector<uint32_t>* alloced;
            bool* committed;
            ~ResumeGuard() noexcept {
                if (*committed) return;
                for (uint32_t pid : *alloced) self->free_and_poison_page_locked(pid);
            }
        } guard{this, &alloced, &committed};

        for (size_t p_idx = 0; p_idx < need_pages; ++p_idx) {
            const size_t base = p_idx * kPageRows;
            const size_t fill = std::min(size_t(kPageRows), st.total_rows - base);
            const uint32_t pid = alloc_page_locked(std::move(deferred_unused_payloads[p_idx]),
                                                   static_cast<uint32_t>(fill));
            alloced.push_back(pid);
            auto& p = core_->pages[pid];
            for (size_t r = 0; r < fill; ++r) p.payload->row_tokens[r] = st.ram_spilled_rows[base + r];
            if (copy_hook && !copy_hook(pid, p.alloc_incarnation, /*is_cow_split=*/false)) {
                ++core_->stats.copy_failures_rolled_back;
                return PagePoolStatus::CopyFailed;
            }
            new_table.push_back(make_page_address_locked(pid, p.alloc_incarnation, static_cast<uint32_t>(fill)));
        }

        if (st.local_state_needs_reconstruction) {
            const uint32_t valid_swa = static_cast<uint32_t>(std::min<size_t>(st.total_rows, kMuseSwaWindow));
            if (!reconstruct_hook(st.session_id, st.total_rows, valid_swa)) {
                return PagePoolStatus::LocalStateReconstructionFailed;
            }
        }

        st.page_table = std::move(new_table);
        core_->stats.ram_spill_global_kv_bytes -= st.ram_spill_global_kv_bytes;
        core_->stats.ram_spill_local_swa_df2_bytes -= st.ram_spill_local_swa_df2_bytes;
        core_->stats.ram_spill_bytes -= st.ram_spill_bytes;
        st.ram_spill_global_kv_bytes = 0;
        st.ram_spill_local_swa_df2_bytes = 0;
        st.ram_spill_bytes = 0;
        st.ram_spilled_rows.clear();
        st.local_state_needs_reconstruction = false;
        st.preempted = false;
        if (core_->stats.preempted_sessions > 0) --core_->stats.preempted_sessions;
        ++core_->stats.active_live_sessions;
        ++core_->stats.total_resumes;
        core_->update_live_local_bytes_locked();
        committed = true;
        return PagePoolStatus::Ok;
    }

    // Frees a session, decrementing refcounts and poisoning every freed physical page.
    // Refuses PagePinned if any exclusive page of this session still has a live PagePinLease!
    PagePoolStatus free_session(const MuseSessionHandle& session) {
        std::lock_guard<std::mutex> lk(core_->mu);
        if (!owns_session_locked(session)) {
            ++core_->stats.foreign_session_rejections;
            return PagePoolStatus::ForeignSession;
        }
        auto sit = core_->sessions.find(session.session_id());
        if (sit == core_->sessions.end()) return PagePoolStatus::SessionClosed;
        auto& st = sit->second;

        if (!st.preempted) {
            for (const auto& addr : st.page_table) {
                const auto& p = core_->pages[addr.page_id];
                if (p.refcount == 1 && p.pin_leases > 0) {
                    ++core_->stats.pinned_eviction_refusals;
                    return PagePoolStatus::PagePinned;
                }
            }
            for (const auto& addr : st.page_table) {
                release_page_ref_locked(addr.page_id);
            }
            if (core_->stats.active_live_sessions > 0) --core_->stats.active_live_sessions;
        } else {
            core_->stats.ram_spill_global_kv_bytes -= st.ram_spill_global_kv_bytes;
            core_->stats.ram_spill_local_swa_df2_bytes -= st.ram_spill_local_swa_df2_bytes;
            core_->stats.ram_spill_bytes -= st.ram_spill_bytes;
            if (core_->stats.preempted_sessions > 0) --core_->stats.preempted_sessions;
        }
        core_->sessions.erase(sit);
        core_->update_live_local_bytes_locked();
        return PagePoolStatus::Ok;
    }

    PagePoolStatus session_snapshot(const MuseSessionHandle& session, SessionSnapshot& out) const {
        std::lock_guard<std::mutex> lk(core_->mu);
        if (!owns_session_locked(session)) {
            ++core_->stats.foreign_session_rejections;
            return PagePoolStatus::ForeignSession;
        }
        auto sit = core_->sessions.find(session.session_id());
        if (sit == core_->sessions.end()) return PagePoolStatus::SessionClosed;
        const auto& st = sit->second;
        out.session_id = st.session_id;
        out.total_rows = st.total_rows;
        out.logical_pages = st.page_table.size();
        out.preempted = st.preempted;
        out.local_state_needs_reconstruction = st.local_state_needs_reconstruction;
        out.ram_spill_global_kv_bytes = st.ram_spill_global_kv_bytes;
        out.ram_spill_local_swa_df2_bytes = st.ram_spill_local_swa_df2_bytes;
        out.swa.total_rows = st.total_rows;
        out.swa.valid_window_rows = static_cast<uint32_t>(std::min<size_t>(st.total_rows, kMuseSwaWindow));
        out.swa.ring_write_head = static_cast<uint32_t>(st.total_rows % kMuseSwaWindow);
        out.swa.physical_ring_rows = static_cast<uint32_t>(swa_mirrored_ring_rows(kMuseSwaWindow));
        out.swa.wrapped = (st.total_rows > kMuseSwaWindow);
        return PagePoolStatus::Ok;
    }

    PagePoolStats stats() const noexcept {
        std::lock_guard<std::mutex> lk(core_->mu);
        PagePoolStats s = core_->stats;
        s.retained_cow_pages = core_->retained_cow_group_count;
        s.detached_shutdown_pages = core_->detached_shutdown_group_count;
        s.free_physical_pages = core_->admissible_free_pages_locked();
        uint32_t pinned = core_->detached_shutdown_group_count + core_->retained_cow_group_count;
        for (const auto& p : core_->pages) {
            if (p.allocated && p.pin_leases > 0) ++pinned;
        }
        s.pinned_physical_pages = pinned;
        return s;
    }

private:
    void detach_and_clear_pages_locked(
        std::vector<detail::PhysicalPage>& old_pages,
        std::vector<uint32_t>& old_freelist,
        std::unordered_map<uint64_t, detail::SessionState>& old_sessions,
        PageAllocFaultFn& old_fault_fn) noexcept {
        core_->stop = true;
        core_->enabled = false;
        ++core_->config_gen;
        core_->cancel_all.store(true, std::memory_order_release);

        for (auto& p : core_->pages) {
            if (p.pin_group != nullptr) {
                // 0-alloc intrusive transition: Attached -> ShutdownDetached!
                detail::PagePinGroup* grp = p.pin_group.get();
                grp->state = detail::PinGroupState::ShutdownDetached;
                detail::link_group_locked(core_->detached_shutdown_head, grp);
                ++core_->detached_shutdown_group_count;
                core_->detached_shutdown_bytes += grp->page_bytes;
            } else if (p.allocated && p.payload != nullptr) {
                // Guaranteed uniquely owned when pin_group == nullptr under core_->mu.
                p.payload->row_tokens.fill(kPoisonMarker);
            }
            p.allocated = false;
            p.poisoned = true;
            p.alloc_incarnation = 0;
            p.committed_rows = 0;
            p.refcount = 0;
            p.pin_leases = 0;
        }

        old_pages.swap(core_->pages);
        old_freelist.swap(core_->freelist);
        old_sessions.swap(core_->sessions);
        old_fault_fn.swap(core_->alloc_fault_fn);

        core_->stats.total_physical_pages = 0;
        core_->stats.allocated_physical_pages = 0;
        core_->stats.active_live_sessions = 0;
        core_->stats.preempted_sessions = 0;
        core_->stats.live_local_swa_logical_bytes = 0;
        core_->stats.live_local_swa_physical_bytes = 0;
        core_->stats.live_local_df2_logits_bytes = 0;
        core_->stats.live_local_slot_bytes = 0;
        core_->stats.ram_spill_global_kv_bytes = 0;
        core_->stats.ram_spill_local_swa_df2_bytes = 0;
        core_->stats.ram_spill_bytes = 0;
        core_->stats.live_global_kv_bytes = core_->detached_shutdown_bytes + core_->retained_cow_bytes;
        core_->stats.active_pin_leases = core_->count_unattached_leases_locked();
        core_->sync_budget_stats_locked();
    }
    bool owns_session_locked(const MuseSessionHandle& h) const noexcept {
        return h.valid() &&
               h.pool_ == this &&
               h.pool_instance_id_ == core_->instance_id &&
               h.pool_config_gen_ == core_->config_gen;
    }

    PageAddress make_page_address_locked(uint32_t page_id,
                                         uint64_t alloc_incarnation,
                                         uint32_t committed_rows) const noexcept {
        return PageAddress{core_->instance_id, core_->config_gen, page_id, alloc_incarnation, committed_rows};
    }

    PagePoolStatus validate_page_address_locked(const PageAddress& addr) const noexcept {
        if (!addr.valid()) {
            ++core_->stats.stale_epoch_rejections;
            return PagePoolStatus::StalePageEpoch;
        }
        if (addr.pool_instance_id != core_->instance_id) {
            ++core_->stats.foreign_address_rejections;
            return PagePoolStatus::ForeignPageAddress;
        }
        if (addr.pool_config_gen != core_->config_gen) {
            ++core_->stats.stale_config_gen_rejections;
            ++core_->stats.stale_epoch_rejections;
            return PagePoolStatus::StalePageEpoch;
        }
        if (addr.page_id >= core_->pages.size()) {
            ++core_->stats.stale_epoch_rejections;
            return PagePoolStatus::StalePageEpoch;
        }
        const auto& p = core_->pages[addr.page_id];
        if (!p.allocated || p.poisoned || p.alloc_incarnation != addr.alloc_incarnation ||
            addr.committed_rows > p.committed_rows) {
            ++core_->stats.stale_epoch_rejections;
            return PagePoolStatus::StalePageEpoch;
        }
        return PagePoolStatus::Ok;
    }

    void retain_cow_pin_group_locked(detail::PhysicalPage& p,
                                     std::shared_ptr<detail::PagePinGroup>& deferred_group_drop) noexcept {
        if (p.pin_group == nullptr) return;
        detail::PagePinGroup* grp = p.pin_group.get();
        grp->state = detail::PinGroupState::RetainedCow;
        detail::link_group_locked(core_->retained_cow_head, grp);
        ++core_->retained_cow_group_count;
        core_->retained_cow_bytes += grp->page_bytes;
        core_->stats.retained_cow_bytes = core_->retained_cow_bytes;
        core_->stats.peak_retained_cow_bytes =
            std::max(core_->stats.peak_retained_cow_bytes, core_->stats.retained_cow_bytes);
        core_->stats.live_global_kv_bytes += grp->page_bytes;
        core_->stats.peak_live_global_kv_bytes =
            std::max(core_->stats.peak_live_global_kv_bytes, core_->stats.live_global_kv_bytes);
        deferred_group_drop = std::move(p.pin_group);
        p.pin_leases = 0;
        core_->sync_budget_stats_locked();
    }

    uint32_t alloc_page_locked(std::shared_ptr<detail::PagePayload> payload,
                               uint32_t initial_committed_rows) noexcept {
        const uint32_t pid = core_->freelist.back();
        core_->freelist.pop_back();
        auto& p = core_->pages[pid];
        p.allocated = true;
        p.poisoned = false;
        p.refcount = 1;
        p.pin_leases = 0;
        p.pin_group.reset();
        p.alloc_incarnation = ++core_->next_alloc_incarnation;
        p.committed_rows = initial_committed_rows;
        p.payload = std::move(payload);

        ++core_->stats.allocated_physical_pages;
        ++core_->stats.total_page_allocs;
        core_->stats.live_global_kv_bytes += core_->page_bytes;
        core_->stats.peak_live_global_kv_bytes =
            std::max(core_->stats.peak_live_global_kv_bytes, core_->stats.live_global_kv_bytes);
        core_->sync_budget_stats_locked();
        return pid;
    }

    void free_and_poison_page_locked(uint32_t pid) noexcept {
        auto& p = core_->pages[pid];
        if (!p.allocated) return;
        p.allocated = false;
        p.refcount = 0;
        p.pin_leases = 0;
        p.pin_group.reset();
        p.alloc_incarnation = 0; // Invalidate incarnation BEFORE returning to freelist to defeat ABA!
        p.committed_rows = 0;
        if (p.payload != nullptr) {
            // Guaranteed uniquely owned because pinned pages cannot be freed and COW leases hold their own snapshot.
            p.payload->row_tokens.fill(kPoisonMarker);
        }
        p.poisoned = true;
        core_->freelist.push_back(pid);

        if (core_->stats.allocated_physical_pages > 0) --core_->stats.allocated_physical_pages;
        ++core_->stats.total_page_frees;
        ++core_->stats.total_page_poisons;
        if (core_->stats.live_global_kv_bytes >= core_->page_bytes) {
            core_->stats.live_global_kv_bytes -= core_->page_bytes;
        }
        core_->sync_budget_stats_locked();
    }

    void release_page_ref_locked(uint32_t pid) noexcept {
        auto& p = core_->pages[pid];
        if (p.refcount > 1) {
            --p.refcount;
        } else {
            free_and_poison_page_locked(pid);
        }
    }

    PagePinResult pin_physical_page_locked(const PageAddress& addr,
                                           std::shared_ptr<detail::PageLeaseBody>& deferred_body,
                                           std::shared_ptr<detail::PagePinGroup>& deferred_group) {
        const PagePoolStatus v = validate_page_address_locked(addr);
        if (v != PagePoolStatus::Ok) {
            return {v, {}};
        }
        auto& p = core_->pages[addr.page_id];

        // Step 1: Pre-allocate ALL tracking & body nodes BEFORE mutating ANY state!
        // Any thrown exception unwinds core_->mu FIRST, then drops unarmed deferred_body/deferred_group!
        if (core_->alloc_fault_fn) core_->alloc_fault_fn("pin_body_alloc");
        deferred_body = std::make_shared<detail::PageLeaseBody>();

        if (core_->alloc_fault_fn) core_->alloc_fault_fn("pin_tracking_alloc");
        if (p.pin_group == nullptr) {
            deferred_group = std::make_shared<detail::PagePinGroup>();
            deferred_group->pool_config_gen = core_->config_gen;
            deferred_group->page_id = addr.page_id;
            deferred_group->alloc_incarnation = p.alloc_incarnation;
            deferred_group->page_bytes = core_->page_bytes;
            deferred_group->active_leases = 0;
            deferred_group->state = detail::PinGroupState::Attached;
        }

        // Step 2: 100% noexcept pin publication + arming ONLY after publication succeeds!
        if (p.pin_group == nullptr) {
            p.pin_group = std::move(deferred_group);
        }
        ++p.pin_group->active_leases;
        p.pin_leases = p.pin_group->active_leases;
        ++core_->stats.active_pin_leases;

        deferred_body->core = core_;
        deferred_body->addr = addr;
        deferred_body->payload = p.payload;
        deferred_body->group = p.pin_group;
        deferred_body->armed = true;

        return {PagePoolStatus::Ok, PagePinLease(std::move(deferred_body))};
    }

    std::mutex lifecycle_mu_; // Serializes configure() & shutdown() (strict order: lifecycle_mu_ -> core_->mu)
    std::shared_ptr<detail::PoolCore> core_;
};

} // namespace b70::muse_pages
