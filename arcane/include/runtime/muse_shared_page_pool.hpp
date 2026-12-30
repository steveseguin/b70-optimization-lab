#pragma once
// runtime/muse_shared_page_pool.hpp — Stage 1 CPU-only Muse Global KV Shared Live-Page Pool
// & Lineage Simulator (#664). Pure C++20, strictly opt-in (default-OFF), zero SYCL/GPU dependencies,
// zero disk I/O, zero edits to muse_glimmer_graph.hpp.
//
// Models Muse Glimmer 1.5's exact split KV geometry honestly (52 layers = 13 Global + 39 SWA):
//   - Physical 64-row pages cover the 13 GLOBAL attention layers ONLY;
//   - Per-slot local SWA (39 layers x 2048-row ring), DFlash-2 assistant KV, and pending-logits/scratch
//     overhead are accounted SEPARATELY (honest math, NO 1M FP16-fit promise on a single 24 GiB card!).
//
// Invariants enforced by construction (applying all Wave AO-AT audit lessons from day 1):
//   1. Strictly opt-in (default OFF) via parse_muse_shared_page_pool_env().
//   2. Session handles bind (pool_instance_id, session_id, pool_generation); foreign or stale handles
//      fail closed across ALL APIs with ForeignSession and zero state mutations.
//   3. Monotonic per-page page_epoch bumped on every alloc, free, poison, and reuse; stale (phys_id,
//      old_epoch) accesses fail closed with StalePageEpoch (immune to ABA reuse bugs).
//   4. Refcounted physical pages + COW fork-on-write for shared-prefix branches + poison-on-free
//      (kPoisonMarker written to every freed page before returning to freelist).
//   5. RAII PagePinLease tied to std::weak_ptr<PoolCore>: pinned pages CANNOT be evicted, preempted,
//      or subtracted from live_page_bytes while ANY consumer holds an outstanding lease — even across
//      session release, preemption attempts, async cross-thread consumption, shutdown(), or pool dtor!
//   6. Exception-safe preconstruction + atomic rollback on out-of-pages, cancellation, or injected
//      copy/alloc failure (0 leaked pages, 0 stranded pins, 0 corrupted refcounts).
//   7. Bounded preemption-to-RAM fallback & resume + honest 3-way architecture footprint comparison
//      (shared_page_pool vs static_slot_reservation vs sequential_parking).

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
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

// Per-slot local SWA KV ring (39 layers x 2048 rows x F16 KV) = 81,788,928 B (78 MiB).
inline constexpr uint64_t default_swa_ring_bytes_per_slot() noexcept {
    return uint64_t(kMuseSwaLayers) * uint64_t(kMuseSwaWindow) * 2u * kMuseKvHeads * kMuseHeadDim * 2u;
}

// Conservative default per-slot DF2 assistant KV + pending-logits ring & scratch overhead (16 MiB).
inline constexpr uint64_t default_df2_and_logits_bytes_per_slot() noexcept {
    return uint64_t(16) * 1024u * 1024u;
}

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
    bool enabled = false;                                                     // STRICTLY OPT-IN (default OFF)
    uint32_t max_physical_pages = 0;                                          // Total physical 64-row global KV pages
    GlobalKvPrecision precision = GlobalKvPrecision::Q8_0;                    // Global KV precision for byte accounting
    uint64_t max_ram_spill_bytes = 0;                                         // Bounded host RAM preemption/spill cap
    uint64_t local_swa_bytes_per_slot = default_swa_ring_bytes_per_slot();    // Accounted separately per live slot
    uint64_t local_df2_logits_bytes_per_slot = default_df2_and_logits_bytes_per_slot();
    bool shuffle_freelist = false;                                            // Deterministic non-contiguous physical IDs
    uint64_t shuffle_seed = 0x664A11CE5EED0001ull;
};

struct MuseSharedPagePoolEnvResult {
    MuseSharedPagePoolConfig config{};
    bool invalid_flag = false;
    std::string raw_flag;
    bool invalid_param = false;
    std::string raw_param;
};

// Pure opt-in env parser: NEVER enables shared page pool unless B70_MUSE_SHARED_PAGES is 1/true/on.
inline MuseSharedPagePoolEnvResult parse_muse_shared_page_pool_env() {
    MuseSharedPagePoolEnvResult res{};
    const char* raw_on = std::getenv("B70_MUSE_SHARED_PAGES");
    if (!raw_on || !*raw_on) return res;

    std::string flag(raw_on);
    for (char& c : flag) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    res.raw_flag = flag;
    if (flag == "0" || flag == "false" || flag == "off") return res;
    if (flag != "1" && flag != "true" && flag != "on") {
        res.invalid_flag = true;
        return res;
    }

    auto parse_pos = [&](const char* name, uint64_t lo, uint64_t hi, uint64_t def_val) -> uint64_t {
        const char* raw = std::getenv(name);
        if (!raw || !*raw) return def_val;
        errno = 0;
        char* end = nullptr;
        const long long v = std::strtoll(raw, &end, 10);
        if (errno == 0 && end != raw && *end == '\0' && v >= 0 &&
            static_cast<uint64_t>(v) >= lo && static_cast<uint64_t>(v) <= hi) {
            return static_cast<uint64_t>(v);
        }
        res.invalid_param = true;
        res.raw_param = std::string(name) + "=" + raw;
        return def_val;
    };

    const uint64_t pages = parse_pos("B70_MUSE_SHARED_PAGES_MAX", 1, 1u << 20, 4096);
    const uint64_t ram_mb = parse_pos("B70_MUSE_SHARED_PAGES_RAM_MB", 0, 1u << 20, 1024);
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
    SessionClosed,
    SessionPreempted,
    SessionNotPreempted,
    OutOfPages,
    PagePinned,
    StalePageEpoch,
    RamSpillBudgetExceeded,
    CopyFailed,
    Cancelled,
};

struct PageAddress {
    uint32_t phys_id = kInvalidPhysPage;
    uint64_t page_epoch = 0;
    bool valid() const noexcept { return phys_id != kInvalidPhysPage && page_epoch != 0; }
};

struct SwaRingState {
    size_t total_rows = 0;
    uint32_t valid_window_rows = 0; // min(total_rows, 2048)
    uint32_t ring_write_head = 0;   // total_rows % 2048
    bool wrapped = false;           // total_rows > 2048
};

struct SessionSnapshot {
    uint64_t session_id = 0;
    size_t total_rows = 0;
    size_t logical_pages = 0;
    bool preempted = false;
    SwaRingState swa{};
};

struct PagePoolStats {
    uint32_t total_physical_pages = 0;
    uint32_t free_physical_pages = 0;
    uint32_t allocated_physical_pages = 0;
    uint32_t pinned_physical_pages = 0;
    uint32_t active_live_sessions = 0;
    uint32_t preempted_sessions = 0;
    uint64_t page_bytes = 0;
    uint64_t live_global_kv_bytes = 0;      // Includes live allocated pages + detached leased pages across shutdown()
    uint64_t peak_live_global_kv_bytes = 0;
    uint64_t live_local_slot_bytes = 0;     // active_live_sessions * (SWA + DF2/logits) — strictly separate!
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
    uint64_t vram_local_swa_df2_bytes = 0;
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
    uint64_t local_swa_bytes_per_slot = default_swa_ring_bytes_per_slot(),
    uint64_t local_df2_logits_bytes_per_slot = default_df2_and_logits_bytes_per_slot()) {
    MuseKvArchitectureComparison cmp{};
    cmp.precision = prec;
    cmp.target_vram_kv_budget = target_vram_kv_budget;

    const uint64_t row_b = global_row_bytes(prec);
    const uint64_t page_b = global_page_bytes(prec);
    const uint64_t local_per_slot = local_swa_bytes_per_slot + local_df2_logits_bytes_per_slot;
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
    uint64_t sum_all_rows = 0;

    for (size_t len : session_lengths) {
        max_len = std::max(max_len, len);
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
    sp.vram_local_swa_df2_bytes = uint64_t(n) * local_per_slot;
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
    st.vram_local_swa_df2_bytes = uint64_t(n) * local_per_slot;
    st.vram_total_kv_bytes = st.vram_global_kv_bytes + st.vram_local_swa_df2_bytes;
    st.ram_spill_bytes = 0;
    st.fits_vram_budget = (st.vram_total_kv_bytes <= target_vram_kv_budget);

    // 3. Sequential parking (1 live request in VRAM, N-1 parked in host RAM)
    auto& sq = cmp.sequential_parking;
    sq.mode = "sequential_parking";
    const uint64_t live_pages = (max_len + kPageRows - 1u) / kPageRows;
    sq.vram_global_kv_bytes = live_pages * page_b;
    sq.vram_unique_useful_bytes = uint64_t(max_len) * row_b;
    sq.vram_fragmentation_bytes = (max_len % kPageRows) ? ((kPageRows - (max_len % kPageRows)) * row_b) : 0u;
    sq.vram_local_swa_df2_bytes = (n > 0) ? local_per_slot : 0u;
    sq.vram_total_kv_bytes = sq.vram_global_kv_bytes + sq.vram_local_swa_df2_bytes;
    const uint64_t parked_rows = (sum_all_rows >= max_len) ? (sum_all_rows - max_len) : 0u;
    sq.ram_spill_bytes = parked_rows * row_b + ((n > 1) ? uint64_t(n - 1) * local_per_slot : 0u);
    sq.fits_vram_budget = (sq.vram_total_kv_bytes <= target_vram_kv_budget);

    return cmp;
}

// Optional callback for simulating page copy/write faults during append/COW/resume (return false or throw to fail).
using PageCopyHookFn = std::function<bool(uint32_t phys_id, uint64_t page_epoch, bool is_cow_split)>;
// Optional deterministic allocation fault injector for adversarial exception-safety tests.
using PageAllocFaultFn = std::function<void(const char* site)>;

namespace detail {

struct PagePayload {
    std::array<uint64_t, kPageRows> row_tokens{};
    PagePayload() { row_tokens.fill(kPoisonMarker); }
};

struct PhysicalPage {
    uint32_t phys_id = kInvalidPhysPage;
    uint64_t page_epoch = 1; // monotonic; bumped on every alloc/free/poison/reuse
    uint32_t refcount = 0;
    uint32_t pin_leases = 0;
    bool allocated = false;
    bool poisoned = true;
    std::shared_ptr<PagePayload> payload;
};

struct DetachedPageLease {
    uint32_t phys_id = kInvalidPhysPage;
    uint64_t page_epoch = 0;
    uint32_t lease_count = 0;
    uint64_t bytes = 0;
    std::shared_ptr<const PagePayload> payload;
};

struct SessionState {
    uint64_t session_id = 0;
    size_t total_rows = 0;
    bool preempted = false;
    std::vector<PageAddress> page_table; // Logical page idx -> (phys_id, page_epoch)
    // Bounded host RAM spill storage when preempted (strictly accounted under max_ram_spill_bytes).
    std::vector<uint64_t> ram_spilled_rows;
    uint64_t ram_spill_bytes = 0;
};

struct PoolCore {
    mutable std::mutex mu;
    std::condition_variable drain_cv;

    uint64_t instance_id = next_pool_instance_id();
    uint64_t generation = 0;
    MuseSharedPagePoolConfig config{};
    bool enabled = false;
    bool stop = true;
    std::atomic<bool> cancel_all{false};

    uint64_t next_session_id = 0;
    uint64_t page_bytes = 0;
    uint64_t local_slot_bytes = 0;

    std::vector<PhysicalPage> pages;
    std::vector<uint32_t> freelist;
    std::unordered_map<uint64_t, SessionState> sessions;
    std::unordered_map<uint64_t, DetachedPageLease> detached_leases;
    uint64_t next_detached_id = 0;

    PagePoolStats stats{};
    PageAllocFaultFn alloc_fault_fn;

    void release_live_pin(uint32_t phys_id, uint64_t expected_epoch, uint64_t detached_id) noexcept {
        {
            std::lock_guard<std::mutex> lk(mu);
            if (stats.active_pin_leases > 0) --stats.active_pin_leases;
            if (detached_id != 0) {
                auto dit = detached_leases.find(detached_id);
                if (dit != detached_leases.end()) {
                    if (dit->second.lease_count > 1) {
                        --dit->second.lease_count;
                    } else {
                        if (stats.live_global_kv_bytes >= dit->second.bytes) {
                            stats.live_global_kv_bytes -= dit->second.bytes;
                        }
                        detached_leases.erase(dit);
                    }
                }
            } else if (phys_id < pages.size() && pages[phys_id].page_epoch == expected_epoch) {
                if (pages[phys_id].pin_leases > 0) --pages[phys_id].pin_leases;
            }
        }
        drain_cv.notify_all();
    }
};

struct PageLeaseBody {
    std::weak_ptr<PoolCore> core;
    uint32_t phys_id = kInvalidPhysPage;
    uint64_t page_epoch = 0;
    uint64_t detached_id = 0; // non-zero if shutdown() detached this lease while consumer still held it
    std::shared_ptr<const PagePayload> payload;

    PageLeaseBody(std::shared_ptr<PoolCore> c,
                  uint32_t pid,
                  uint64_t ep,
                  std::shared_ptr<const PagePayload> pl) noexcept
        : core(std::move(c)), phys_id(pid), page_epoch(ep), payload(std::move(pl)) {}

    ~PageLeaseBody() {
        if (auto c = core.lock()) {
            c->release_live_pin(phys_id, page_epoch, detached_id);
        }
    }

    PageLeaseBody(const PageLeaseBody&) = delete;
    PageLeaseBody& operator=(const PageLeaseBody&) = delete;
};

} // namespace detail

class MuseSharedPagePool;

// RAII pin lease tied to PoolCore via weak_ptr: prevents eviction/preemption/subtraction of the pinned
// physical page for as long as the consumer holds it (safe across release, async thread, shutdown, dtor!).
class PagePinLease {
public:
    PagePinLease() = default;
    bool valid() const noexcept { return body_ != nullptr && body_->payload != nullptr; }
    uint32_t phys_id() const noexcept { return body_ ? body_->phys_id : kInvalidPhysPage; }
    uint64_t page_epoch() const noexcept { return body_ ? body_->page_epoch : 0; }

    uint64_t row_token(uint32_t row_in_page) const {
        if (!valid() || row_in_page >= kPageRows) {
            throw std::out_of_range("muse_pages: row_in_page out of range or empty lease");
        }
        return body_->payload->row_tokens[row_in_page];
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

// Session handle bound to owning pool instance_id, generation, and session_id.
// Foreign or stale-generation handles fail closed across ALL pool APIs!
class MuseSessionHandle {
public:
    MuseSessionHandle() = default;
    bool valid() const noexcept { return pool_ != nullptr && pool_instance_id_ != 0 && session_id_ != 0; }
    uint64_t pool_instance_id() const noexcept { return pool_instance_id_; }
    uint64_t pool_generation() const noexcept { return pool_generation_; }
    uint64_t session_id() const noexcept { return session_id_; }

private:
    friend class MuseSharedPagePool;
    MuseSessionHandle(const MuseSharedPagePool* p, uint64_t inst, uint64_t gen, uint64_t sid) noexcept
        : pool_(p), pool_instance_id_(inst), pool_generation_(gen), session_id_(sid) {}

    const MuseSharedPagePool* pool_ = nullptr;
    uint64_t pool_instance_id_ = 0;
    uint64_t pool_generation_ = 0;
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

    bool configure(const MuseSharedPagePoolConfig& cfg) {
        shutdown();
        std::lock_guard<std::mutex> lk(core_->mu);
        const uint64_t detached_bytes = compute_detached_bytes_locked();
        const uint64_t detached_leases_n = core_->detached_leases.size();

        core_->stats = PagePoolStats{};
        core_->stats.live_global_kv_bytes = detached_bytes;
        core_->stats.peak_live_global_kv_bytes = detached_bytes;
        core_->stats.active_pin_leases = detached_leases_n;
        core_->sessions.clear();
        core_->pages.clear();
        core_->freelist.clear();
        core_->alloc_fault_fn = {};
        core_->next_session_id = 0;
        ++core_->generation;

        core_->config = cfg;
        core_->page_bytes = global_page_bytes(cfg.precision);
        core_->local_slot_bytes = cfg.local_swa_bytes_per_slot + cfg.local_df2_logits_bytes_per_slot;
        core_->enabled = cfg.enabled && cfg.max_physical_pages > 0;
        core_->stop = !core_->enabled;
        core_->cancel_all.store(false, std::memory_order_release);
        if (!core_->enabled) return false;

        // Preconstruct all physical pages poisoned with kPoisonMarker and monotonic initial epoch=1.
        core_->pages.resize(cfg.max_physical_pages);
        core_->freelist.resize(cfg.max_physical_pages);
        for (uint32_t i = 0; i < cfg.max_physical_pages; ++i) {
            core_->pages[i].phys_id = i;
            core_->pages[i].page_epoch = 1;
            core_->pages[i].allocated = false;
            core_->pages[i].poisoned = true;
            core_->pages[i].payload = std::make_shared<detail::PagePayload>();
            core_->freelist[i] = cfg.max_physical_pages - 1u - i; // pop_back gives 0, 1, 2...
        }
        if (cfg.shuffle_freelist && core_->freelist.size() > 1) {
            uint64_t x = cfg.shuffle_seed ? cfg.shuffle_seed : 0x664A11CE5EED0001ull;
            for (size_t i = core_->freelist.size() - 1; i > 0; --i) {
                x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
                const size_t j = static_cast<size_t>((x * 0x2545F4914F6CDD1Dull) % (i + 1));
                std::swap(core_->freelist[i], core_->freelist[j]);
            }
        }
        core_->stats.total_physical_pages = cfg.max_physical_pages;
        core_->stats.free_physical_pages = cfg.max_physical_pages;
        core_->stats.page_bytes = core_->page_bytes;
        return true;
    }

    // Tears down pool safely: poisons & frees all unleased pages; any page still held by an outstanding
    // PagePinLease is detached (never freed prematurely, bytes stay accounted until consumer drops lease,
    // zero deadlock on same-thread shutdown!).
    void shutdown() noexcept {
        std::lock_guard<std::mutex> lk(core_->mu);
        core_->stop = true;
        core_->enabled = false;
        ++core_->generation;
        core_->cancel_all.store(true, std::memory_order_release);

        // Detach any live pin-leased pages, deduplicating multiple leases on the same physical page!
        std::unordered_map<uint32_t, uint64_t> phys_to_did;
        for (auto& body_kv : active_leases_) {
            if (auto b = body_kv.second.lock()) {
                if (b->detached_id == 0 && b->phys_id < core_->pages.size() &&
                    core_->pages[b->phys_id].page_epoch == b->page_epoch) {
                    auto pit = phys_to_did.find(b->phys_id);
                    if (pit == phys_to_did.end()) {
                        const uint64_t did = ++core_->next_detached_id;
                        phys_to_did.emplace(b->phys_id, did);
                        b->detached_id = did;
                        core_->detached_leases.emplace(
                            did, detail::DetachedPageLease{b->phys_id, b->page_epoch, 1u, core_->page_bytes, b->payload});
                    } else {
                        b->detached_id = pit->second;
                        ++core_->detached_leases.at(pit->second).lease_count;
                    }
                }
            }
        }
        active_leases_.clear();

        for (auto& p : core_->pages) {
            if (p.allocated) {
                // Only mutate payload if no external consumer shares it!
                if (p.payload && p.payload.use_count() == 1) {
                    p.payload->row_tokens.fill(kPoisonMarker);
                } else {
                    p.payload.reset();
                }
                p.allocated = false;
                p.poisoned = true;
                p.refcount = 0;
                p.pin_leases = 0;
                ++p.page_epoch;
            }
        }
        core_->sessions.clear();
        core_->freelist.clear();
        core_->pages.clear();
        core_->stats.allocated_physical_pages = 0;
        core_->stats.free_physical_pages = 0;
        core_->stats.active_live_sessions = 0;
        core_->stats.preempted_sessions = 0;
        core_->stats.live_local_slot_bytes = 0;
        core_->stats.ram_spill_bytes = 0;
        core_->stats.live_global_kv_bytes = compute_detached_bytes_locked();
    }

    bool enabled() const noexcept {
        std::lock_guard<std::mutex> lk(core_->mu);
        return core_->enabled;
    }

    void set_allocation_fault_injector(PageAllocFaultFn fn) {
        std::lock_guard<std::mutex> lk(core_->mu);
        core_->alloc_fault_fn = std::move(fn);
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
        core_->stats.live_local_slot_bytes = uint64_t(core_->stats.active_live_sessions) * core_->local_slot_bytes;

        res.status = PagePoolStatus::Ok;
        res.handle = MuseSessionHandle(this, core_->instance_id, core_->generation, sid);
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
            ++core_->pages[addr.phys_id].refcount;
        }
        core_->next_session_id = cid;
        ++core_->stats.active_live_sessions;
        core_->stats.live_local_slot_bytes = uint64_t(core_->stats.active_live_sessions) * core_->local_slot_bytes;

        res.status = PagePoolStatus::Ok;
        res.handle = MuseSessionHandle(this, core_->instance_id, core_->generation, cid);
        return res;
    }

    // Appends `row_tokens` to `session`, allocating physical 64-row pages dynamically and performing
    // COW fork-on-write if modifying a shared partial tail page.
    // Atomic rollback on OutOfPages, CopyFailed, Cancelled, or thrown exception (0 leaked pages!).
    PagePoolStatus append_rows(const MuseSessionHandle& session,
                               std::span<const uint64_t> row_tokens,
                               const PageCopyHookFn& copy_hook = {},
                               const std::atomic<bool>* cancel_flag = nullptr) {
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

        const bool need_cow_tail = (tail_rem != 0) && (old_pages > 0) &&
                                   (core_->pages[st.page_table.back().phys_id].refcount > 1);
        const size_t pages_to_alloc = (new_pages - old_pages) + (need_cow_tail ? 1u : 0u);

        if (pages_to_alloc > core_->freelist.size()) {
            ++core_->stats.out_of_pages_refusals;
            return PagePoolStatus::OutOfPages;
        }

        // Preconstruct allocating metadata & payload buffers BEFORE mutating freelist or refcounts!
        if (core_->alloc_fault_fn) core_->alloc_fault_fn("append_rows_prealloc");
        st.page_table.reserve(new_pages);
        std::vector<uint32_t> newly_alloced;
        newly_alloced.reserve(pages_to_alloc);
        std::vector<std::shared_ptr<detail::PagePayload>> new_payloads;
        new_payloads.reserve(pages_to_alloc);
        for (size_t i = 0; i < pages_to_alloc; ++i) {
            new_payloads.push_back(std::make_shared<detail::PagePayload>());
        }

        // Also prepare a private copy if mutating an unshared tail page that currently has an external pin lease
        // so live PagePinLease readers never observe torn writes!
        std::shared_ptr<detail::PagePayload> tail_unshared_copy;
        const bool tail_in_place_leased =
            (tail_rem != 0) && !need_cow_tail && old_pages > 0 &&
            core_->pages[st.page_table.back().phys_id].pin_leases > 0;
        if (tail_in_place_leased) {
            tail_unshared_copy = std::make_shared<detail::PagePayload>(
                *core_->pages[st.page_table.back().phys_id].payload);
        }

        // Save tail backup for atomic rollback in case copy_hook fails or throws!
        const bool has_old_tail = (tail_rem != 0 && old_pages > 0);
        const PageAddress old_tail_addr = has_old_tail ? st.page_table.back() : PageAddress{};
        std::array<uint64_t, kPageRows> old_tail_backup{};
        if (has_old_tail && !need_cow_tail && !tail_in_place_leased) {
            old_tail_backup = core_->pages[old_tail_addr.phys_id].payload->row_tokens;
        }

        // RAII rollback guard guarantees 0 leaked physical pages and unchanged session state on ANY failure!
        bool committed = false;
        bool cow_done = false;
        struct AppendRollbackGuard {
            MuseSharedPagePool* self;
            detail::SessionState* st;
            size_t old_rows;
            size_t old_pages;
            bool has_old_tail;
            bool need_cow_tail;
            bool tail_in_place_leased;
            PageAddress old_tail_addr;
            const std::array<uint64_t, kPageRows>* old_tail_backup;
            std::vector<uint32_t>* newly_alloced;
            bool* committed;
            bool* cow_done;

            ~AppendRollbackGuard() {
                if (*committed) return;
                // Restore session table & tail page cleanly!
                st->total_rows = old_rows;
                st->page_table.resize(old_pages);
                if (*cow_done && has_old_tail) {
                    st->page_table.back() = old_tail_addr;
                    ++self->core_->pages[old_tail_addr.phys_id].refcount;
                } else if (has_old_tail && !need_cow_tail && !tail_in_place_leased) {
                    self->core_->pages[old_tail_addr.phys_id].payload->row_tokens = *old_tail_backup;
                }
                for (uint32_t pid : *newly_alloced) {
                    self->free_and_poison_page_locked(pid);
                }
            }
        } guard{this, &st, old_rows, old_pages, has_old_tail, need_cow_tail, tail_in_place_leased,
                old_tail_addr, &old_tail_backup, &newly_alloced, &committed, &cow_done};

        size_t payload_cursor = 0;
        size_t tok_cursor = 0;

        // Step 1: Handle existing partial tail page (either COW split or in-place append).
        if (has_old_tail) {
            const size_t fill = std::min(size_t(kPageRows - tail_rem), row_tokens.size());
            if (need_cow_tail) {
                const uint32_t cow_pid = alloc_page_locked(std::move(new_payloads[payload_cursor++]));
                newly_alloced.push_back(cow_pid);
                auto& dst = core_->pages[cow_pid];
                const auto& src = core_->pages[old_tail_addr.phys_id];
                for (size_t r = 0; r < tail_rem; ++r) dst.payload->row_tokens[r] = src.payload->row_tokens[r];
                for (size_t r = 0; r < fill; ++r) dst.payload->row_tokens[tail_rem + r] = row_tokens[tok_cursor++];
                if (copy_hook && !copy_hook(cow_pid, dst.page_epoch, /*is_cow_split=*/true)) {
                    ++core_->stats.copy_failures_rolled_back;
                    return PagePoolStatus::CopyFailed;
                }
                if (core_->cancel_all.load(std::memory_order_acquire) ||
                    (cancel_flag && cancel_flag->load(std::memory_order_acquire))) {
                    ++core_->stats.cancels_rolled_back;
                    return PagePoolStatus::Cancelled;
                }
                --core_->pages[old_tail_addr.phys_id].refcount;
                st.page_table.back() = PageAddress{cow_pid, dst.page_epoch};
                cow_done = true;
                ++core_->stats.total_cow_splits;
            } else {
                auto& tail_p = core_->pages[old_tail_addr.phys_id];
                if (tail_in_place_leased) {
                    for (size_t r = 0; r < fill; ++r) tail_unshared_copy->row_tokens[tail_rem + r] = row_tokens[tok_cursor++];
                } else {
                    for (size_t r = 0; r < fill; ++r) tail_p.payload->row_tokens[tail_rem + r] = row_tokens[tok_cursor++];
                }
                if (copy_hook && !copy_hook(tail_p.phys_id, tail_p.page_epoch, /*is_cow_split=*/false)) {
                    ++core_->stats.copy_failures_rolled_back;
                    return PagePoolStatus::CopyFailed;
                }
                if (core_->cancel_all.load(std::memory_order_acquire) ||
                    (cancel_flag && cancel_flag->load(std::memory_order_acquire))) {
                    ++core_->stats.cancels_rolled_back;
                    return PagePoolStatus::Cancelled;
                }
                if (tail_in_place_leased) {
                    tail_p.payload = std::move(tail_unshared_copy);
                }
            }
        }

        // Step 2: Allocate and populate any brand-new pages.
        while (tok_cursor < row_tokens.size()) {
            const uint32_t pid = alloc_page_locked(std::move(new_payloads[payload_cursor++]));
            newly_alloced.push_back(pid);
            auto& p = core_->pages[pid];
            const size_t fill = std::min(size_t(kPageRows), row_tokens.size() - tok_cursor);
            for (size_t r = 0; r < fill; ++r) {
                p.payload->row_tokens[r] = row_tokens[tok_cursor++];
            }
            if (copy_hook && !copy_hook(pid, p.page_epoch, /*is_cow_split=*/false)) {
                ++core_->stats.copy_failures_rolled_back;
                return PagePoolStatus::CopyFailed;
            }
            if (core_->cancel_all.load(std::memory_order_acquire) ||
                (cancel_flag && cancel_flag->load(std::memory_order_acquire))) {
                ++core_->stats.cancels_rolled_back;
                return PagePoolStatus::Cancelled;
            }
            st.page_table.push_back(PageAddress{pid, p.page_epoch});
        }

        st.total_rows = new_rows;
        committed = true;
        return PagePoolStatus::Ok;
    }

    // Truncates session back to `new_total_rows` (partial accept / rollback / cancel), freeing &
    // poisoning any physical pages whose refcount drops to 0. Refuses PagePinned if a page being
    // freed is currently held by a PagePinLease!
    PagePoolStatus rollback_rows(const MuseSessionHandle& session, size_t new_total_rows) {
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
            const auto& p = core_->pages[st.page_table[i].phys_id];
            if (p.refcount == 1 && p.pin_leases > 0) {
                ++core_->stats.pinned_eviction_refusals;
                return PagePoolStatus::PagePinned;
            }
        }
        for (size_t i = keep_pages; i < st.page_table.size(); ++i) {
            release_page_ref_locked(st.page_table[i].phys_id);
        }
        st.page_table.resize(keep_pages);
        st.total_rows = new_total_rows;
        return PagePoolStatus::Ok;
    }

    // Pins logical page `logical_page_idx` of `session`, returning an RAII PagePinLease.
    PagePinResult pin_logical_page(const MuseSessionHandle& session, size_t logical_page_idx) {
        PagePinResult res{};
        std::lock_guard<std::mutex> lk(core_->mu);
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
        return pin_physical_page_locked(addr);
    }

    // Pins a physical page by (phys_id, expected_epoch) — rejects stale ABA epochs with StalePageEpoch!
    PagePinResult pin_physical_page(const PageAddress& addr) {
        std::lock_guard<std::mutex> lk(core_->mu);
        if (!core_->enabled || core_->stop) return {PagePoolStatus::Disabled, {}};
        return pin_physical_page_locked(addr);
    }

    // Reads row token at `row_idx` inside `session` (verifying page_epoch match!).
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
        const auto& p = core_->pages[addr.phys_id];
        if (!p.allocated || p.page_epoch != addr.page_epoch || p.poisoned) {
            ++core_->stats.stale_epoch_rejections;
            return PagePoolStatus::StalePageEpoch;
        }
        out_tok = p.payload->row_tokens[row_idx % kPageRows];
        return PagePoolStatus::Ok;
    }

    // Returns the PageAddress of a session's logical page (for testing shuffled phys IDs & stale epochs).
    PagePoolStatus logical_page_address(const MuseSessionHandle& session,
                                        size_t logical_page_idx,
                                        PageAddress& out_addr) const {
        std::lock_guard<std::mutex> lk(core_->mu);
        if (!owns_session_locked(session)) {
            ++core_->stats.foreign_session_rejections;
            return PagePoolStatus::ForeignSession;
        }
        auto sit = core_->sessions.find(session.session_id());
        if (sit == core_->sessions.end()) return PagePoolStatus::SessionClosed;
        if (sit->second.preempted) return PagePoolStatus::SessionPreempted;
        if (logical_page_idx >= sit->second.page_table.size()) return PagePoolStatus::InvalidInput;
        out_addr = sit->second.page_table[logical_page_idx];
        return PagePoolStatus::Ok;
    }

    // Inspects whether a physical page is currently poisoned with kPoisonMarker (for freed-page poison verification).
    bool is_physical_page_poisoned(uint32_t phys_id) const {
        std::lock_guard<std::mutex> lk(core_->mu);
        if (phys_id >= core_->pages.size()) return false;
        const auto& p = core_->pages[phys_id];
        if (!p.poisoned || p.allocated || !p.payload) return false;
        for (uint64_t v : p.payload->row_tokens) {
            if (v != kPoisonMarker) return false;
        }
        return true;
    }

    // Bounded preemption-to-RAM fallback: copies session's rows into bounded RAM spill budget,
    // releases its physical VRAM pages (poisons freed pages, freeing space for other live requests!),
    // and releases its live SWA/DF2 VRAM slot reservation. Refuses PagePinned if ANY page is pinned!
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

        // Check pin leases FIRST (cannot preempt while any page is pinned!).
        for (const auto& addr : st.page_table) {
            if (core_->pages[addr.phys_id].pin_leases > 0) {
                ++core_->stats.pinned_eviction_refusals;
                return PagePoolStatus::PagePinned;
            }
        }

        // Check bounded RAM spill budget BEFORE allocating spill buffer!
        const uint64_t spill_bytes = uint64_t(st.total_rows) * global_row_bytes(core_->config.precision);
        if (spill_bytes > core_->config.max_ram_spill_bytes ||
            spill_bytes > core_->config.max_ram_spill_bytes - core_->stats.ram_spill_bytes) {
            return PagePoolStatus::RamSpillBudgetExceeded;
        }

        if (core_->alloc_fault_fn) core_->alloc_fault_fn("preempt_ram_alloc");
        std::vector<uint64_t> spilled;
        spilled.reserve(st.total_rows);
        for (size_t r = 0; r < st.total_rows; ++r) {
            const auto& p = core_->pages[st.page_table[r / kPageRows].phys_id];
            spilled.push_back(p.payload->row_tokens[r % kPageRows]);
        }

        // Purely noexcept transition: release VRAM pages & live slot, publish RAM spill!
        for (const auto& addr : st.page_table) {
            release_page_ref_locked(addr.phys_id);
        }
        st.page_table.clear();
        st.ram_spilled_rows = std::move(spilled);
        st.ram_spill_bytes = spill_bytes;
        st.preempted = true;

        core_->stats.ram_spill_bytes += spill_bytes;
        core_->stats.peak_ram_spill_bytes = std::max(core_->stats.peak_ram_spill_bytes, core_->stats.ram_spill_bytes);
        if (core_->stats.active_live_sessions > 0) --core_->stats.active_live_sessions;
        ++core_->stats.preempted_sessions;
        ++core_->stats.total_preemptions;
        core_->stats.live_local_slot_bytes = uint64_t(core_->stats.active_live_sessions) * core_->local_slot_bytes;
        return PagePoolStatus::Ok;
    }

    // Resumes a preempted session from RAM back into freshly allocated physical VRAM pages (atomic rollback on OutOfPages!).
    PagePoolStatus resume_session_from_ram(const MuseSessionHandle& session,
                                           const PageCopyHookFn& copy_hook = {}) {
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

        const size_t need_pages = (st.total_rows + kPageRows - 1u) / kPageRows;
        if (need_pages > core_->freelist.size()) {
            ++core_->stats.out_of_pages_refusals;
            return PagePoolStatus::OutOfPages;
        }

        if (core_->alloc_fault_fn) core_->alloc_fault_fn("resume_ram_alloc");
        std::vector<PageAddress> new_table;
        new_table.reserve(need_pages);
        std::vector<std::shared_ptr<detail::PagePayload>> payloads;
        payloads.reserve(need_pages);
        for (size_t i = 0; i < need_pages; ++i) payloads.push_back(std::make_shared<detail::PagePayload>());

        std::vector<uint32_t> alloced;
        alloced.reserve(need_pages);
        bool committed = false;
        struct ResumeGuard {
            MuseSharedPagePool* self;
            std::vector<uint32_t>* alloced;
            bool* committed;
            ~ResumeGuard() {
                if (*committed) return;
                for (uint32_t pid : *alloced) self->free_and_poison_page_locked(pid);
            }
        } guard{this, &alloced, &committed};

        for (size_t p_idx = 0; p_idx < need_pages; ++p_idx) {
            const uint32_t pid = alloc_page_locked(std::move(payloads[p_idx]));
            alloced.push_back(pid);
            auto& p = core_->pages[pid];
            const size_t base = p_idx * kPageRows;
            const size_t fill = std::min(size_t(kPageRows), st.total_rows - base);
            for (size_t r = 0; r < fill; ++r) p.payload->row_tokens[r] = st.ram_spilled_rows[base + r];
            if (copy_hook && !copy_hook(pid, p.page_epoch, /*is_cow_split=*/false)) {
                ++core_->stats.copy_failures_rolled_back;
                return PagePoolStatus::CopyFailed;
            }
            new_table.push_back(PageAddress{pid, p.page_epoch});
        }

        st.page_table = std::move(new_table);
        core_->stats.ram_spill_bytes -= st.ram_spill_bytes;
        st.ram_spill_bytes = 0;
        st.ram_spilled_rows.clear();
        st.preempted = false;
        if (core_->stats.preempted_sessions > 0) --core_->stats.preempted_sessions;
        ++core_->stats.active_live_sessions;
        ++core_->stats.total_resumes;
        core_->stats.live_local_slot_bytes = uint64_t(core_->stats.active_live_sessions) * core_->local_slot_bytes;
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
                const auto& p = core_->pages[addr.phys_id];
                if (p.refcount == 1 && p.pin_leases > 0) {
                    ++core_->stats.pinned_eviction_refusals;
                    return PagePoolStatus::PagePinned;
                }
            }
            for (const auto& addr : st.page_table) {
                release_page_ref_locked(addr.phys_id);
            }
            if (core_->stats.active_live_sessions > 0) --core_->stats.active_live_sessions;
        } else {
            core_->stats.ram_spill_bytes -= st.ram_spill_bytes;
            if (core_->stats.preempted_sessions > 0) --core_->stats.preempted_sessions;
        }
        core_->sessions.erase(sit);
        core_->stats.live_local_slot_bytes = uint64_t(core_->stats.active_live_sessions) * core_->local_slot_bytes;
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
        out.swa.total_rows = st.total_rows;
        out.swa.valid_window_rows = static_cast<uint32_t>(std::min<size_t>(st.total_rows, kMuseSwaWindow));
        out.swa.ring_write_head = static_cast<uint32_t>(st.total_rows % kMuseSwaWindow);
        out.swa.wrapped = (st.total_rows > kMuseSwaWindow);
        return PagePoolStatus::Ok;
    }

    PagePoolStats stats() const noexcept {
        std::lock_guard<std::mutex> lk(core_->mu);
        PagePoolStats s = core_->stats;
        uint32_t pinned = static_cast<uint32_t>(core_->detached_leases.size());
        for (const auto& p : core_->pages) {
            if (p.allocated && p.pin_leases > 0) ++pinned;
        }
        s.pinned_physical_pages = pinned;
        return s;
    }

private:
    bool owns_session_locked(const MuseSessionHandle& h) const noexcept {
        return h.valid() &&
               h.pool_ == this &&
               h.pool_instance_id_ == core_->instance_id &&
               h.pool_generation_ == core_->generation;
    }

    uint64_t compute_detached_bytes_locked() const noexcept {
        uint64_t b = 0;
        for (const auto& kv : core_->detached_leases) b += kv.second.bytes;
        return b;
    }

    uint32_t alloc_page_locked(std::shared_ptr<detail::PagePayload> payload) noexcept {
        const uint32_t pid = core_->freelist.back();
        core_->freelist.pop_back();
        auto& p = core_->pages[pid];
        p.allocated = true;
        p.poisoned = false;
        p.refcount = 1;
        p.pin_leases = 0;
        ++p.page_epoch;
        p.payload = std::move(payload);

        --core_->stats.free_physical_pages;
        ++core_->stats.allocated_physical_pages;
        ++core_->stats.total_page_allocs;
        core_->stats.live_global_kv_bytes += core_->page_bytes;
        core_->stats.peak_live_global_kv_bytes =
            std::max(core_->stats.peak_live_global_kv_bytes, core_->stats.live_global_kv_bytes);
        return pid;
    }

    void free_and_poison_page_locked(uint32_t pid) noexcept {
        auto& p = core_->pages[pid];
        if (!p.allocated) return;
        p.allocated = false;
        p.refcount = 0;
        p.pin_leases = 0;
        ++p.page_epoch; // bump epoch BEFORE returning to freelist to defeat ABA!
        if (p.payload && p.payload.use_count() == 1) {
            p.payload->row_tokens.fill(kPoisonMarker);
        } else {
            p.payload = std::make_shared<detail::PagePayload>(); // already filled with kPoisonMarker
        }
        p.poisoned = true;
        core_->freelist.push_back(pid);

        if (core_->stats.allocated_physical_pages > 0) --core_->stats.allocated_physical_pages;
        ++core_->stats.free_physical_pages;
        ++core_->stats.total_page_frees;
        ++core_->stats.total_page_poisons;
        if (core_->stats.live_global_kv_bytes >= core_->page_bytes) {
            core_->stats.live_global_kv_bytes -= core_->page_bytes;
        }
    }

    void release_page_ref_locked(uint32_t pid) noexcept {
        auto& p = core_->pages[pid];
        if (p.refcount > 1) {
            --p.refcount;
        } else {
            free_and_poison_page_locked(pid);
        }
    }

    PagePinResult pin_physical_page_locked(const PageAddress& addr) {
        if (!addr.valid() || addr.phys_id >= core_->pages.size()) {
            ++core_->stats.stale_epoch_rejections;
            return {PagePoolStatus::StalePageEpoch, {}};
        }
        auto& p = core_->pages[addr.phys_id];
        if (!p.allocated || p.poisoned || p.page_epoch != addr.page_epoch) {
            ++core_->stats.stale_epoch_rejections;
            return {PagePoolStatus::StalePageEpoch, {}};
        }
        // Preconstruct lease body BEFORE incrementing pin_leases!
        auto body = std::make_shared<detail::PageLeaseBody>(core_, addr.phys_id, addr.page_epoch, p.payload);
        const uint64_t key = ++lease_track_seq_;
        active_leases_.emplace(key, body);
        // Prune expired weak_ptrs lazily to keep active_leases_ bounded.
        if (active_leases_.size() > 64 && (key & 31u) == 0) {
            for (auto it = active_leases_.begin(); it != active_leases_.end(); ) {
                if (it->second.expired()) it = active_leases_.erase(it);
                else ++it;
            }
        }
        ++p.pin_leases;
        ++core_->stats.active_pin_leases;
        return {PagePoolStatus::Ok, PagePinLease(std::move(body))};
    }

    std::shared_ptr<detail::PoolCore> core_;
    std::unordered_map<uint64_t, std::weak_ptr<detail::PageLeaseBody>> active_leases_;
    uint64_t lease_track_seq_ = 0;
};

} // namespace b70::muse_pages
