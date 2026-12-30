#pragma once
// runtime/tp_exchange_prefetch_pacer.hpp — Stage 1 isolated, strictly opt-in (default-OFF),
// CPU-only Muse TP exchange-window weight prefetch pacer oracle (#653).
// Pure C++20 stdlib header: zero SYCL/GPU dependencies, zero disk I/O, zero GPU edits.
//
// Incorporates B-Line v1.5.9 #134 hardening from day 1:
//   1. Strictly opt-in (default-OFF): B70_TP_EXCHANGE_PREFETCH_PACER stays disabled unless
//      explicitly enabled with valid bounded L2 budget (<= 18 MiB conservative BMG cap)
//      and wait ceiling; invalid env values fail closed (enabled=false, invalid_env=true).
//   2. 64-bit overflow-safe pacing accumulator & due-time arithmetic:
//        - Exact overflow-safe 64-bit multiply-divide (`mul_div_u64_ceil`) and saturating/
//          checked addition (`checked_add_u64`) prevent 32-bit wraparound and uint64_t
//          wraparound even near UINT64_MAX timestamps or multi-gigabyte byte accumulators.
//   3. Strict bounded wait ceilings:
//        - Wait duration is checked against `max_wait_ns` (capped <= kHardMaxWaitNs = 5 ms)
//          so a slow rate or oversized slice can NEVER stall a decode exchange window.
//   4. Fail-closed rejection of non-positive rates, shapes, or zero budget:
//        - Zero rate, zero L2 budget, > 18 MiB L2 budget, zero rows/cols/bytes, or zero
//          window duration all fail closed with zero state mutations.
//   5. Strict layer-format guard preventing INT4 correction allocation on non-INT4 layers:
//        - `plan_int4_correction()` ONLY permits INT4 correction metadata allocation for
//          `PrefetchLayerFormat::Int4Packed`; Q4_K, Q8_0, BF16, FP16, FP32, and Unknown
//          are refused fail-closed (`NonInt4CorrectionForbidden`) with 0 bytes allocated.
//   6. Foreign-pacer & stale-epoch ticket/token rejection (zero mutations), dedicated
//      `lifecycle_mu_` serializing configure()/shutdown(), and zero-allocation hot pacing
//      decisions (`plan_and_pace` performs 0 heap allocations!).

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <mutex>
#include <string>
#include <string_view>

namespace b70 {

namespace tp_prefetch_detail {

inline uint64_t next_pacer_instance_id() noexcept {
    static std::atomic<uint64_t> counter{0};
    return counter.fetch_add(1, std::memory_order_relaxed) + 1;
}

inline bool checked_add_u64(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    if (a > std::numeric_limits<uint64_t>::max() - b) return false;
    out = a + b;
    return true;
}

inline bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    if (a != 0u && b > std::numeric_limits<uint64_t>::max() / a) return false;
    out = a * b;
    return true;
}

// Portable, overflow-safe ceil(a * b / d) for uint64_t without requiring __uint128_t.
// Returns false iff d == 0 or the exact quotient exceeds UINT64_MAX.
inline bool mul_div_u64_ceil(uint64_t a, uint64_t b, uint64_t d, uint64_t& out) noexcept {
    if (d == 0u) return false;
    if (a == 0u || b == 0u) {
        out = 0u;
        return true;
    }
    // Split a = q_a * d + r_a so a * b / d = q_a * b + (r_a * b) / d.
    // Fast path when a * b fits in uint64_t:
    if (a <= std::numeric_limits<uint64_t>::max() / b) {
        const uint64_t prod = a * b;
        const uint64_t q = prod / d;
        const uint64_t r = prod % d;
        if (r != 0u) {
            if (q == std::numeric_limits<uint64_t>::max()) return false;
            out = q + 1u;
        } else {
            out = q;
        }
        return true;
    }
    // General exact 128-bit emulation using two 64-bit halves (works on MSVC, GCC, Clang):
    const uint64_t a_lo = a & 0xffffffffull;
    const uint64_t a_hi = a >> 32u;
    const uint64_t b_lo = b & 0xffffffffull;
    const uint64_t b_hi = b >> 32u;

    const uint64_t p0 = a_lo * b_lo;
    const uint64_t p1 = a_lo * b_hi;
    const uint64_t p2 = a_hi * b_lo;
    const uint64_t p3 = a_hi * b_hi;

    const uint64_t mid = (p0 >> 32u) + (p1 & 0xffffffffull) + (p2 & 0xffffffffull);
    const uint64_t hi = p3 + (p1 >> 32u) + (p2 >> 32u) + (mid >> 32u);
    const uint64_t lo = (p0 & 0xffffffffull) | (mid << 32u);

    // If hi >= d, exact quotient >= 2^64 -> overflow!
    if (hi >= d) return false;

    // Bitwise restoring 128/64 division (64 iterations, branchless/deterministic, 0 allocations).
    uint64_t rem = hi;
    uint64_t quot = 0u;
    for (int i = 63; i >= 0; --i) {
        const uint64_t bit = (lo >> static_cast<unsigned>(i)) & 1ull;
        const bool rem_msb = (rem >> 63u) != 0u;
        rem = (rem << 1u) | bit;
        if (rem_msb || rem >= d) {
            rem -= d;
            quot |= (1ull << static_cast<unsigned>(i));
        }
    }
    if (rem != 0u) {
        if (quot == std::numeric_limits<uint64_t>::max()) return false;
        ++quot;
    }
    out = quot;
    return true;
}

inline std::string trim_ascii_lower(const char* raw) {
    if (!raw) return {};
    std::string_view sv(raw);
    while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.front()))) sv.remove_prefix(1);
    while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.back()))) sv.remove_suffix(1);
    std::string out;
    out.reserve(sv.size());
    for (char c : sv) out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    return out;
}

inline bool parse_strict_u64(const std::string& s, uint64_t& out) noexcept {
    if (s.empty()) return false;
    uint64_t acc = 0;
    for (char c : s) {
        if (c < '0' || c > '9') return false;
        const uint64_t d = static_cast<uint64_t>(c - '0');
        if (acc > (std::numeric_limits<uint64_t>::max() - d) / 10u) return false;
        acc = acc * 10u + d;
    }
    out = acc;
    return true;
}

} // namespace tp_prefetch_detail

// Conservative BMG L2 hard ceiling: 18 MiB (prevents L2 thrash across BMG-G21 and BMG-G31).
inline constexpr uint64_t kTpPrefetchHardMaxL2BudgetBytes = 18ull << 20;
inline constexpr uint64_t kTpPrefetchHardMaxL2BudgetMiB = kTpPrefetchHardMaxL2BudgetBytes >> 20;
inline constexpr uint64_t kTpPrefetchDefaultL2BudgetBytes = 12ull << 20;
inline constexpr uint64_t kTpPrefetchDefaultMaxWaitNs = 200'000ull; // 200 us
inline constexpr uint64_t kTpPrefetchHardMaxWaitNs = 5'000'000ull;  // 5 ms hard wait ceiling

enum class PrefetchLayerFormat : uint8_t {
    Unknown = 0,
    Int4Packed = 1, // ONLY format eligible for INT4 correction metadata allocation
    Q4K = 2,
    Q8_0 = 3,
    Bf16 = 4,
    Fp16 = 5,
    Fp32 = 6
};

enum class TpPrefetchPacerStatus : uint8_t {
    Ok = 0,
    Disabled = 1,
    InvalidConfig = 2,
    InvalidRequest = 3,
    NoActiveWindow = 4,
    BudgetExhausted = 5,
    WaitCeilingExceeded = 6,
    NonInt4CorrectionForbidden = 7,
    ForeignPacerHandle = 8,
    StaleEpoch = 9,
    InvalidTicket = 10,
    Overflow = 11,
    TicketExpired = 12
};

inline constexpr const char* tp_prefetch_status_name(TpPrefetchPacerStatus s) noexcept {
    switch (s) {
        case TpPrefetchPacerStatus::Ok: return "Ok";
        case TpPrefetchPacerStatus::Disabled: return "Disabled";
        case TpPrefetchPacerStatus::InvalidConfig: return "InvalidConfig";
        case TpPrefetchPacerStatus::InvalidRequest: return "InvalidRequest";
        case TpPrefetchPacerStatus::NoActiveWindow: return "NoActiveWindow";
        case TpPrefetchPacerStatus::BudgetExhausted: return "BudgetExhausted";
        case TpPrefetchPacerStatus::WaitCeilingExceeded: return "WaitCeilingExceeded";
        case TpPrefetchPacerStatus::NonInt4CorrectionForbidden: return "NonInt4CorrectionForbidden";
        case TpPrefetchPacerStatus::ForeignPacerHandle: return "ForeignPacerHandle";
        case TpPrefetchPacerStatus::StaleEpoch: return "StaleEpoch";
        case TpPrefetchPacerStatus::InvalidTicket: return "InvalidTicket";
        case TpPrefetchPacerStatus::Overflow: return "Overflow";
        case TpPrefetchPacerStatus::TicketExpired: return "TicketExpired";
    }
    return "Unknown";
}

struct TpPrefetchEnvConfig {
    bool enabled = false;
    bool invalid_env = false;
    uint64_t l2_budget_bytes = kTpPrefetchDefaultL2BudgetBytes;
    uint64_t max_wait_ns = kTpPrefetchDefaultMaxWaitNs;
};

// Pure opt-in env parser: default-OFF unless B70_TP_EXCHANGE_PREFETCH_PACER explicitly opts in.
inline TpPrefetchEnvConfig parse_tp_exchange_prefetch_env(const char* raw_on,
                                                          const char* raw_max_mib,
                                                          const char* raw_max_wait_us) {
    TpPrefetchEnvConfig cfg{};
    const std::string on_s = tp_prefetch_detail::trim_ascii_lower(raw_on);
    if (on_s.empty() || on_s == "0" || on_s == "false" || on_s == "off" || on_s == "no") {
        cfg.enabled = false;
    } else if (on_s == "1" || on_s == "true" || on_s == "on" || on_s == "yes") {
        cfg.enabled = true;
    } else {
        cfg.enabled = false;
        cfg.invalid_env = true;
        return cfg;
    }

    const std::string mib_s = tp_prefetch_detail::trim_ascii_lower(raw_max_mib);
    if (!mib_s.empty()) {
        uint64_t mib = 0;
        constexpr uint64_t kMaxShiftableMib = std::numeric_limits<uint64_t>::max() >> 20;
        if (!tp_prefetch_detail::parse_strict_u64(mib_s, mib) ||
            mib < 1u || mib > kMaxShiftableMib || mib > kTpPrefetchHardMaxL2BudgetMiB) {
            cfg.enabled = false;
            cfg.invalid_env = true;
            return cfg;
        }
        cfg.l2_budget_bytes = mib << 20;
    }

    const std::string wait_s = tp_prefetch_detail::trim_ascii_lower(raw_max_wait_us);
    if (!wait_s.empty()) {
        uint64_t us = 0;
        if (!tp_prefetch_detail::parse_strict_u64(wait_s, us) ||
            us < 1u || us > (kTpPrefetchHardMaxWaitNs / 1000ull)) {
            cfg.enabled = false;
            cfg.invalid_env = true;
            return cfg;
        }
        cfg.max_wait_ns = us * 1000ull;
    }

    return cfg;
}

struct TpPrefetchPacerConfig {
    bool enabled = false;
    uint64_t rate_bytes_per_sec = 0; // calibrated target prefetch rate (> 0 when enabled)
    uint64_t l2_budget_bytes = kTpPrefetchDefaultL2BudgetBytes;
    uint64_t max_slice_bytes = kTpPrefetchDefaultL2BudgetBytes;
    uint64_t max_wait_ns = kTpPrefetchDefaultMaxWaitNs;

    bool valid() const noexcept {
        if (!enabled) return true;
        if (rate_bytes_per_sec == 0u) return false;
        if (l2_budget_bytes == 0u || l2_budget_bytes > kTpPrefetchHardMaxL2BudgetBytes) return false;
        if (max_slice_bytes == 0u || max_slice_bytes > l2_budget_bytes) return false;
        if (max_wait_ns == 0u || max_wait_ns > kTpPrefetchHardMaxWaitNs) return false;
        return true;
    }
};

struct PrefetchSliceRequest {
    uint32_t layer_id = 0;
    PrefetchLayerFormat format = PrefetchLayerFormat::Unknown;
    uint32_t rows = 0;
    uint32_t cols = 0;
    uint64_t requested_bytes = 0;
    uint64_t now_ns = 0;
    bool allow_partial_clamp = false;
    uint64_t expected_window_seq = 0;
    uint64_t expected_epoch = 0;

    bool valid() const noexcept {
        return format != PrefetchLayerFormat::Unknown && rows >= 1u && cols >= 1u &&
               requested_bytes >= 1u && expected_window_seq != 0u && expected_epoch != 0u;
    }
};

struct PrefetchWindowTicket {
    uint64_t pacer_instance_id = 0;
    uint64_t pacer_epoch = 0;
    uint64_t window_seq = 0;
    uint64_t ticket_seq = 0;
    uint32_t layer_id = 0;
    PrefetchLayerFormat format = PrefetchLayerFormat::Unknown;
    uint64_t granted_bytes = 0;
    uint64_t pace_wait_ns = 0;
    uint64_t due_time_ns = 0;

    bool valid() const noexcept {
        return pacer_instance_id != 0u && pacer_epoch != 0u &&
               window_seq != 0u && ticket_seq != 0u && granted_bytes != 0u;
    }
};

struct Int4CorrectionAllocation {
    uint64_t pacer_instance_id = 0;
    uint64_t pacer_epoch = 0;
    uint64_t correction_seq = 0;
    uint32_t layer_id = 0;
    uint64_t correction_bytes = 0;

    bool valid() const noexcept {
        return pacer_instance_id != 0u && pacer_epoch != 0u &&
               correction_seq != 0u && correction_bytes != 0u;
    }
};

struct TpPrefetchPacerMetrics {
    uint64_t windows_opened = 0;
    uint64_t slices_paced = 0;
    uint64_t total_bytes_paced = 0;
    uint64_t total_wait_ns_accum = 0;
    uint64_t budget_rejections = 0;
    uint64_t wait_ceiling_rejections = 0;
    uint64_t overflow_rejections = 0;
    uint64_t non_int4_correction_rejections = 0;
    uint64_t int4_corrections_granted = 0;
    uint64_t total_int4_correction_bytes = 0;
    uint64_t foreign_handle_rejections = 0;
    uint64_t stale_epoch_rejections = 0;
    uint64_t stale_timestamp_rejections = 0;
    uint64_t expired_ticket_rejections = 0;
    uint64_t window_bytes_used = 0;
    uint64_t active_window_seq = 0;
    uint64_t epoch = 0;
    bool enabled = false;
};

class TpExchangePrefetchPacer {
public:
    TpExchangePrefetchPacer() noexcept
        : instance_id_(tp_prefetch_detail::next_pacer_instance_id()) {}

    TpExchangePrefetchPacer(const TpExchangePrefetchPacer&) = delete;
    TpExchangePrefetchPacer& operator=(const TpExchangePrefetchPacer&) = delete;

    uint64_t instance_id() const noexcept { return instance_id_; }

    uint64_t epoch() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return epoch_;
    }

    bool enabled() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return enabled_;
    }

    TpPrefetchPacerMetrics metrics() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        TpPrefetchPacerMetrics m = metrics_;
        m.window_bytes_used = window_bytes_used_;
        m.active_window_seq = active_window_seq_;
        m.epoch = epoch_;
        m.enabled = enabled_;
        return m;
    }

    // Serialized by lifecycle_mu_. Validates config fail-closed, resets window state, bumps epoch.
    TpPrefetchPacerStatus configure(const TpPrefetchPacerConfig& cfg) noexcept {
        if (!cfg.valid()) return TpPrefetchPacerStatus::InvalidConfig;
        std::lock_guard<std::mutex> life_lk(lifecycle_mu_);
        std::lock_guard<std::mutex> lk(mu_);
        enabled_ = cfg.enabled;
        cfg_ = cfg;
        active_window_seq_ = 0;
        window_budget_bytes_ = 0;
        window_bytes_used_ = 0;
        window_start_ns_ = 0;
        window_deadline_ns_ = 0;
        window_pacing_due_ns_ = 0;
        window_first_ticket_seq_ = next_ticket_seq_ + 1u;
        epoch_first_correction_seq_ = next_correction_seq_ + 1u;
        ++epoch_;
        return TpPrefetchPacerStatus::Ok;
    }

    // Serialized by lifecycle_mu_. Disables pacer, clears active window, bumps epoch.
    TpPrefetchPacerStatus shutdown() noexcept {
        std::lock_guard<std::mutex> life_lk(lifecycle_mu_);
        std::lock_guard<std::mutex> lk(mu_);
        enabled_ = false;
        active_window_seq_ = 0;
        window_budget_bytes_ = 0;
        window_bytes_used_ = 0;
        window_start_ns_ = 0;
        window_deadline_ns_ = 0;
        window_pacing_due_ns_ = 0;
        window_first_ticket_seq_ = next_ticket_seq_ + 1u;
        epoch_first_correction_seq_ = next_correction_seq_ + 1u;
        ++epoch_;
        return TpPrefetchPacerStatus::Ok;
    }

    // Explicitly close the active exchange window so any tickets from that window
    // immediately fail validation even before the next window opens.
    TpPrefetchPacerStatus close_exchange_window() noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        if (!enabled_) return TpPrefetchPacerStatus::Disabled;
        active_window_seq_ = 0;
        window_budget_bytes_ = 0;
        window_bytes_used_ = 0;
        window_start_ns_ = 0;
        window_deadline_ns_ = 0;
        window_pacing_due_ns_ = 0;
        window_first_ticket_seq_ = next_ticket_seq_ + 1u;
        return TpPrefetchPacerStatus::Ok;
    }

    // Open a bounded TP exchange idle window (`window_duration_ns` > 0, <= max_wait_ns).
    // Returns both the active window_seq and pacer epoch atomically. Zero heap allocations!
    TpPrefetchPacerStatus begin_exchange_window(uint64_t now_ns,
                                                uint64_t window_duration_ns,
                                                uint64_t& out_window_seq,
                                                uint64_t& out_epoch) noexcept {
        out_window_seq = 0;
        out_epoch = 0;
        if (window_duration_ns == 0u) return TpPrefetchPacerStatus::InvalidRequest;

        std::lock_guard<std::mutex> lk(mu_);
        if (!enabled_) return TpPrefetchPacerStatus::Disabled;
        if (window_duration_ns > cfg_.max_wait_ns) {
            ++metrics_.wait_ceiling_rejections;
            return TpPrefetchPacerStatus::WaitCeilingExceeded;
        }
        uint64_t deadline_ns = 0;
        if (!tp_prefetch_detail::checked_add_u64(now_ns, window_duration_ns, deadline_ns)) {
            ++metrics_.overflow_rejections;
            return TpPrefetchPacerStatus::Overflow;
        }

        // Compute max bytes readable at calibrated rate within this exchange window, capped by L2 budget.
        uint64_t rate_cap_bytes = 0;
        if (!tp_prefetch_detail::mul_div_u64_ceil(cfg_.rate_bytes_per_sec, window_duration_ns, 1'000'000'000ull, rate_cap_bytes)) {
            // Very large rate*window_duration -> safely clamp to L2 budget ceiling!
            rate_cap_bytes = cfg_.l2_budget_bytes;
        }
        const uint64_t effective_budget = std::min(cfg_.l2_budget_bytes, rate_cap_bytes);
        if (effective_budget == 0u) {
            ++metrics_.budget_rejections;
            return TpPrefetchPacerStatus::BudgetExhausted;
        }

        active_window_seq_ = ++next_window_seq_;
        window_first_ticket_seq_ = next_ticket_seq_ + 1u;
        window_budget_bytes_ = effective_budget;
        window_bytes_used_ = 0;
        window_start_ns_ = now_ns;
        window_deadline_ns_ = deadline_ns;
        window_pacing_due_ns_ = now_ns;
        ++metrics_.windows_opened;
        out_window_seq = active_window_seq_;
        out_epoch = epoch_;
        return TpPrefetchPacerStatus::Ok;
    }

    TpPrefetchPacerStatus begin_exchange_window(uint64_t now_ns,
                                                uint64_t window_duration_ns,
                                                uint64_t& out_window_seq) noexcept {
        uint64_t ignored_epoch = 0;
        return begin_exchange_window(now_ns, window_duration_ns, out_window_seq, ignored_epoch);
    }

    // Hot-path zero-allocation pacing decision: validates window/epoch binding, monotonic
    // timestamp bounds, shape/budget/ceiling/overflow and issues a PrefetchWindowTicket
    // with exact 64-bit overflow-safe due_time_ns!
    TpPrefetchPacerStatus plan_and_pace(const PrefetchSliceRequest& req,
                                        PrefetchWindowTicket& out_ticket) noexcept {
        out_ticket = {};
        if (!req.valid()) return TpPrefetchPacerStatus::InvalidRequest;

        std::lock_guard<std::mutex> lk(mu_);
        if (!enabled_) return TpPrefetchPacerStatus::Disabled;
        if (active_window_seq_ == 0u) return TpPrefetchPacerStatus::NoActiveWindow;

        // Strict window_seq & epoch binding: reject stale/out-of-order requests from prior windows/epochs
        // fail-closed without mutating the active window's budget or pacing cursor!
        if (req.expected_epoch != epoch_ || req.expected_window_seq != active_window_seq_) {
            ++metrics_.stale_epoch_rejections;
            return TpPrefetchPacerStatus::StaleEpoch;
        }
        // Reject timestamps predating the active window open instead of clamping now_ns forward.
        if (req.now_ns < window_start_ns_) {
            ++metrics_.stale_timestamp_rejections;
            return TpPrefetchPacerStatus::StaleEpoch;
        }
        // Reject requests arriving at or after the active window deadline immediately.
        if (req.now_ns >= window_deadline_ns_) {
            ++metrics_.wait_ceiling_rejections;
            return TpPrefetchPacerStatus::WaitCeilingExceeded;
        }

        if (window_bytes_used_ >= window_budget_bytes_) {
            ++metrics_.budget_rejections;
            return TpPrefetchPacerStatus::BudgetExhausted;
        }
        const uint64_t remaining_budget = window_budget_bytes_ - window_bytes_used_;
        const uint64_t cap = std::min(remaining_budget, cfg_.max_slice_bytes);

        uint64_t grant_bytes = req.requested_bytes;
        if (grant_bytes > cap) {
            if (!req.allow_partial_clamp) {
                ++metrics_.budget_rejections;
                return TpPrefetchPacerStatus::BudgetExhausted;
            }
            grant_bytes = cap;
        }
        if (grant_bytes == 0u) {
            ++metrics_.budget_rejections;
            return TpPrefetchPacerStatus::BudgetExhausted;
        }

        // Exact 64-bit overflow-safe duration = ceil(grant_bytes * 1e9 / rate_bytes_per_sec).
        uint64_t slice_wait_ns = 0;
        if (!tp_prefetch_detail::mul_div_u64_ceil(grant_bytes, 1'000'000'000ull, cfg_.rate_bytes_per_sec, slice_wait_ns)) {
            ++metrics_.overflow_rejections;
            return TpPrefetchPacerStatus::Overflow;
        }

        // Pacing base is max(req.now_ns, window_pacing_due_ns_) so back-to-back slices serialize cleanly.
        const uint64_t base_ns = std::max(req.now_ns, window_pacing_due_ns_);
        uint64_t due_ns = 0;
        if (!tp_prefetch_detail::checked_add_u64(base_ns, slice_wait_ns, due_ns)) {
            ++metrics_.overflow_rejections;
            return TpPrefetchPacerStatus::Overflow;
        }

        const uint64_t total_wait_from_now = (due_ns >= req.now_ns) ? (due_ns - req.now_ns) : 0u;
        if (total_wait_from_now > cfg_.max_wait_ns || due_ns > window_deadline_ns_) {
            ++metrics_.wait_ceiling_rejections;
            return TpPrefetchPacerStatus::WaitCeilingExceeded;
        }

        // Overflow-safe accumulator updates.
        uint64_t next_window_used = 0;
        uint64_t next_total_bytes = 0;
        uint64_t next_total_wait = 0;
        if (!tp_prefetch_detail::checked_add_u64(window_bytes_used_, grant_bytes, next_window_used) ||
            !tp_prefetch_detail::checked_add_u64(metrics_.total_bytes_paced, grant_bytes, next_total_bytes) ||
            !tp_prefetch_detail::checked_add_u64(metrics_.total_wait_ns_accum, slice_wait_ns, next_total_wait)) {
            ++metrics_.overflow_rejections;
            return TpPrefetchPacerStatus::Overflow;
        }

        window_bytes_used_ = next_window_used;
        window_pacing_due_ns_ = due_ns;
        metrics_.total_bytes_paced = next_total_bytes;
        metrics_.total_wait_ns_accum = next_total_wait;
        ++metrics_.slices_paced;
        const uint64_t tseq = ++next_ticket_seq_;

        out_ticket = PrefetchWindowTicket{
            instance_id_,
            epoch_,
            active_window_seq_,
            tseq,
            req.layer_id,
            req.format,
            grant_bytes,
            total_wait_from_now,
            due_ns
        };
        return TpPrefetchPacerStatus::Ok;
    }

    // Strict layer-format guard (B-Line v1.5.9 #134):
    // Refuses INT4 correction metadata allocation on ANY non-INT4 layer (Q4_K, Q8_0, BF16,
    // FP16, FP32, Unknown) with 0 bytes allocated!
    TpPrefetchPacerStatus plan_int4_correction(uint32_t layer_id,
                                               PrefetchLayerFormat format,
                                               uint64_t num_groups,
                                               uint64_t bytes_per_group,
                                               Int4CorrectionAllocation& out_alloc) noexcept {
        out_alloc = {};
        std::lock_guard<std::mutex> lk(mu_);
        if (!enabled_) return TpPrefetchPacerStatus::Disabled;
        if (format != PrefetchLayerFormat::Int4Packed) {
            ++metrics_.non_int4_correction_rejections;
            return TpPrefetchPacerStatus::NonInt4CorrectionForbidden;
        }
        if (num_groups == 0u || bytes_per_group == 0u) {
            return TpPrefetchPacerStatus::InvalidRequest;
        }
        uint64_t corr_bytes = 0;
        if (!tp_prefetch_detail::checked_mul_u64(num_groups, bytes_per_group, corr_bytes)) {
            ++metrics_.overflow_rejections;
            return TpPrefetchPacerStatus::Overflow;
        }
        uint64_t next_total = 0;
        if (!tp_prefetch_detail::checked_add_u64(metrics_.total_int4_correction_bytes, corr_bytes, next_total)) {
            ++metrics_.overflow_rejections;
            return TpPrefetchPacerStatus::Overflow;
        }
        ++metrics_.int4_corrections_granted;
        metrics_.total_int4_correction_bytes = next_total;
        const uint64_t cseq = ++next_correction_seq_;
        out_alloc = Int4CorrectionAllocation{instance_id_, epoch_, cseq, layer_id, corr_bytes};
        return TpPrefetchPacerStatus::Ok;
    }

    // Validate a PrefetchWindowTicket against this pacer instance, active epoch,
    // active window_seq, monotonic ticket_seq range, and monotonic now_ns deadline
    // (anti-forgery, ABA, and strict fail-closed expiry before close_exchange_window!).
    TpPrefetchPacerStatus validate_ticket(const PrefetchWindowTicket& ticket,
                                          uint64_t now_ns) const noexcept {
        if (!ticket.valid()) return TpPrefetchPacerStatus::InvalidTicket;
        std::lock_guard<std::mutex> lk(mu_);
        if (ticket.pacer_instance_id != instance_id_) {
            ++metrics_.foreign_handle_rejections;
            return TpPrefetchPacerStatus::ForeignPacerHandle;
        }
        if (ticket.pacer_epoch != epoch_) {
            ++metrics_.stale_epoch_rejections;
            return TpPrefetchPacerStatus::StaleEpoch;
        }
        if (active_window_seq_ == 0u || ticket.window_seq != active_window_seq_) {
            ++metrics_.stale_epoch_rejections;
            return TpPrefetchPacerStatus::StaleEpoch;
        }
        if (ticket.ticket_seq < window_first_ticket_seq_ || ticket.ticket_seq > next_ticket_seq_) {
            return TpPrefetchPacerStatus::InvalidTicket;
        }
        if (ticket.due_time_ns <= window_start_ns_ || ticket.due_time_ns > window_deadline_ns_) {
            return TpPrefetchPacerStatus::InvalidTicket;
        }
        if (now_ns < window_start_ns_) {
            ++metrics_.stale_timestamp_rejections;
            return TpPrefetchPacerStatus::StaleEpoch;
        }
        if (now_ns >= ticket.due_time_ns || now_ns >= window_deadline_ns_) {
            ++metrics_.expired_ticket_rejections;
            return TpPrefetchPacerStatus::TicketExpired;
        }
        return TpPrefetchPacerStatus::Ok;
    }

    // Validate an Int4CorrectionAllocation handle against this pacer instance, active epoch,
    // and monotonic correction_seq range (anti-forgery & ABA guard!).
    TpPrefetchPacerStatus validate_correction(const Int4CorrectionAllocation& alloc) const noexcept {
        if (!alloc.valid()) {
            return TpPrefetchPacerStatus::InvalidTicket;
        }
        std::lock_guard<std::mutex> lk(mu_);
        if (alloc.pacer_instance_id != instance_id_) {
            ++metrics_.foreign_handle_rejections;
            return TpPrefetchPacerStatus::ForeignPacerHandle;
        }
        if (alloc.pacer_epoch != epoch_) {
            ++metrics_.stale_epoch_rejections;
            return TpPrefetchPacerStatus::StaleEpoch;
        }
        if (alloc.correction_seq < epoch_first_correction_seq_ || alloc.correction_seq > next_correction_seq_) {
            return TpPrefetchPacerStatus::InvalidTicket;
        }
        return TpPrefetchPacerStatus::Ok;
    }

private:
    const uint64_t instance_id_;
    mutable std::mutex lifecycle_mu_;
    mutable std::mutex mu_;

    bool enabled_ = false;
    uint64_t epoch_ = 1;
    TpPrefetchPacerConfig cfg_{};

    uint64_t next_window_seq_ = 0;
    uint64_t active_window_seq_ = 0;
    uint64_t next_ticket_seq_ = 0;
    uint64_t window_first_ticket_seq_ = 1;
    uint64_t next_correction_seq_ = 0;
    uint64_t epoch_first_correction_seq_ = 1;
    uint64_t window_budget_bytes_ = 0;
    uint64_t window_bytes_used_ = 0;
    uint64_t window_start_ns_ = 0;
    uint64_t window_deadline_ns_ = 0;
    uint64_t window_pacing_due_ns_ = 0;

    mutable TpPrefetchPacerMetrics metrics_{};
};

} // namespace b70
