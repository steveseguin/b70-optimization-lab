#pragma once
// runtime/moe_bigrabbit_scheduler.hpp — Strictly opt-in (default-OFF), zero-allocation CPU-only
// expert-cache-aware right-sized batching scheduler policy (#583 BigRabbit).
// Pure C++20 stdlib-only: ZERO SYCL/GPU dependencies, ZERO edits to any runtime/graph TU.
//
// Core invariants enforced by construction:
//   1. Strict NO-OP when `enabled == false` OR `any_offload == false`:
//        Fully resident lanes (e.g., 6-card fully resident DeepSeek-V4.1) are 100% unaffected and
//        pass through up to `hard_max_width` with zero throttling and zero state mutation.
//   2. Expert-cache / KV VRAM contention modeling:
//        Computes exact routed expert working-set union (via 384-bit bitmap popcount when supplied,
//        or deterministic sublinear overlap model otherwise), dynamically shrinks the resident
//        expert budget as active KV grows, and evaluates a measured GPU-compute + offloaded-expert
//        transfer roofline across candidate widths {1, 2, 4, 8, ...}.
//   3. Right-sized selection + hard bounds:
//        Picks the SMALLEST feasible candidate width maximizing predicted completed-token rate
//        (tokens/sec) subject to hard VRAM / KV / batch-token capacity limits and starvation/age
//        fairness floors.
//   4. Anti-thrash hysteresis & stability window:
//        Requires relative throughput margin, dwell cooldown, and consecutive confirmation steps
//        before changing width for throughput reasons; hard capacity violations downsize
//        immediately without waiting for hysteresis.
//   5. Zero-allocation hot decision path & fail-closed malformed-input handling:
//        All decision scratch state uses fixed-capacity stack/member arrays (0 heap allocations in
//        `decide()`). Malformed configs or inputs (NaN/Inf/negative curves, zero slot bytes, empty
//        valid candidates) fail closed or clamp cleanly without corrupting live scheduler state.

#include <algorithm>
#include <array>
#include <bit>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <mutex>
#include <span>
#include <string>

namespace b70 {

namespace bigrabbit_detail {

inline constexpr size_t kMaxTrackedRequests = 64;
inline constexpr size_t kMaxCandidates = 16;
inline constexpr size_t kExpertBitmapWords = 6; // 6 * 64 = 384 experts (exact DeepSeek-V4.1 kExperts)
inline constexpr uint32_t kMaxBitmapExperts = static_cast<uint32_t>(kExpertBitmapWords * 64u);

inline bool is_finite_nonneg(double v) noexcept {
    return std::isfinite(v) && v >= 0.0;
}

inline bool is_finite_pos(double v) noexcept {
    return std::isfinite(v) && v > 0.0;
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

inline uint32_t popcount_bitmap(const std::array<uint64_t, kExpertBitmapWords>& bm) noexcept {
    uint32_t total = 0;
    for (uint64_t w : bm) total += static_cast<uint32_t>(std::popcount(w));
    return total;
}

inline bool bitmap_any(const std::array<uint64_t, kExpertBitmapWords>& bm) noexcept {
    uint64_t acc = 0;
    for (uint64_t w : bm) acc |= w;
    return acc != 0;
}

inline uint32_t popcount_added(const std::array<uint64_t, kExpertBitmapWords>& current,
                               const std::array<uint64_t, kExpertBitmapWords>& cand) noexcept {
    uint32_t added = 0;
    for (size_t i = 0; i < kExpertBitmapWords; ++i) {
        added += static_cast<uint32_t>(std::popcount(cand[i] & ~current[i]));
    }
    return added;
}

inline void or_bitmap(std::array<uint64_t, kExpertBitmapWords>& dst,
                      const std::array<uint64_t, kExpertBitmapWords>& src) noexcept {
    for (size_t i = 0; i < kExpertBitmapWords; ++i) dst[i] |= src[i];
}

} // namespace bigrabbit_detail

// 384-expert working-set bitmap helper (exact match for DeepSeek-V4.1 kExperts=384).
struct BigRabbitExpertBitmap {
    std::array<uint64_t, bigrabbit_detail::kExpertBitmapWords> words{};

    void clear() noexcept { words.fill(0); }

    void set(uint32_t expert_id) noexcept {
        if (expert_id < bigrabbit_detail::kMaxBitmapExperts) {
            words[expert_id / 64u] |= (uint64_t{1} << (expert_id % 64u));
        }
    }

    bool test(uint32_t expert_id) const noexcept {
        if (expert_id >= bigrabbit_detail::kMaxBitmapExperts) return false;
        return ((words[expert_id / 64u] >> (expert_id % 64u)) & uint64_t{1}) != 0;
    }

    uint32_t count() const noexcept { return bigrabbit_detail::popcount_bitmap(words); }
    bool empty() const noexcept { return !bigrabbit_detail::bitmap_any(words); }
};

struct BigRabbitRequest {
    uint64_t request_id = 0;
    uint64_t context_tokens = 0;         // Current KV context length of this request
    uint32_t wait_steps = 0;             // Consecutive steps waited without being scheduled
    uint32_t arrival_step = 0;           // Monotonic arrival step (tie-breaker)
    uint32_t estimated_unique_experts = 0; // Fallback unique expert count when expert_bitmap is empty
    uint32_t decode_tokens_this_step = 1;  // Usually 1 (or >1 if speculative/accepted tokens per step)
    BigRabbitExpertBitmap expert_bitmap{}; // Optional exact routed working-set bitmap (up to 384 experts)
};

// Measured hardware & VRAM contention parameters for offloaded MoE decode.
struct BigRabbitServiceModel {
    // VRAM / expert-cache geometry
    uint64_t vram_pool_bytes = 0;         // Total VRAM budget shared between KV and offloaded expert cache
    uint64_t reserved_overhead_bytes = 0; // Non-KV/non-expert fixed reserve (activations, scratch, graphs)
    uint64_t kv_bytes_per_token = 0;      // Effective KV bytes per token across layers/ranks for this pool
    uint64_t bytes_per_expert_slot = 0;   // Complete expert slot footprint in bytes (e.g., 5x2MiB = 10MiB)
    uint32_t total_experts = 384;         // Model total experts per layer (e.g., 384 for DeepSeek-V4.1)
    uint32_t pinned_hot_experts = 0;      // Permanent hot-expert floor (never evicted by KV)
    double fallback_pairwise_overlap = 0.25; // Used only when expert_bitmap is empty ([0.0, 1.0])

    // Measured service-time roofline curves (milliseconds)
    double gpu_fixed_step_ms = 8.0;       // Base step latency (dispatch + shared/dense layers)
    double gpu_per_token_ms = 0.8;        // Marginal GPU compute latency per active decode token
    double gpu_per_kv_ktok_ms = 0.15;     // Marginal KV attention latency per 1K active context tokens
    double expert_miss_transfer_ms = 0.45; // H2D transfer stall per missed offloaded expert
    double overlap_hide_fraction = 0.25;  // Fraction of compute_ms that can hide expert H2D transfer ([0, 1))
};

struct BigRabbitConfig {
    bool enabled = false;                 // STRICTLY OPT-IN (default OFF)
    bool any_offload = false;             // Strict NO-OP when false (fully resident lanes untouched!)

    // Candidate active batch widths (sorted positive, truncated at candidate_count)
    std::array<uint32_t, bigrabbit_detail::kMaxCandidates> candidate_widths{
        1, 2, 4, 8, 16, 32, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    size_t candidate_count = 6;

    // Hard capacity limits
    uint32_t hard_max_width = 8;
    uint64_t max_active_kv_tokens = 262144; // Hard cap on sum(context_tokens) of active subset
    uint32_t max_batch_tokens = 64;         // Hard cap on sum(decode_tokens_this_step)

    // Fairness / starvation bounds
    uint32_t age_starvation_threshold = 8; // Requests with wait_steps >= threshold MUST be prioritized
    uint32_t min_fair_width = 1;           // Lower bound on width when active requests exist (clamped to feasible)
    bool affinity_pack_non_starving = true; // Greedy expert-union minimization after admitting starving requests

    // Hysteresis & stability window (anti-thrash)
    double grow_hysteresis_rel = 0.05;     // Require >= +5% predicted tok/s to grow width
    double shrink_hysteresis_rel = 0.03;   // Require >= +3% predicted tok/s to shrink width
    double tie_epsilon_rel = 1e-6;         // Ties within epsilon pick the SMALLER width
    uint32_t stability_confirm_steps = 2;  // Consecutive steps a new width must win before committing
    uint32_t min_dwell_steps = 3;          // Minimum steps between throughput-driven resizes

    BigRabbitServiceModel model{};
};

struct BigRabbitEnvResult {
    BigRabbitConfig config{};
    bool invalid_flag = false;
    std::string raw_flag;
    bool invalid_max_width = false;
    std::string raw_max_width;
};

// Pure opt-in env parser: NEVER enables unless B70_BIGRABBIT_SCHED is explicitly 1/true/on.
inline BigRabbitEnvResult parse_bigrabbit_env() {
    BigRabbitEnvResult res{};
    const char* raw = std::getenv("B70_BIGRABBIT_SCHED");
    if (!raw || !*raw) return res;

    std::string flag(raw);
    for (char& c : flag) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    res.raw_flag = flag;
    if (flag == "0" || flag == "false" || flag == "off") return res;
    if (flag != "1" && flag != "true" && flag != "on") {
        res.invalid_flag = true;
        return res;
    }

    if (const char* raw_mw = std::getenv("B70_BIGRABBIT_MAX_WIDTH"); raw_mw && *raw_mw) {
        errno = 0;
        char* end = nullptr;
        const long long v = std::strtoll(raw_mw, &end, 10);
        if (errno == 0 && end != raw_mw && *end == '\0' &&
            v >= 1 && v <= static_cast<long long>(bigrabbit_detail::kMaxTrackedRequests)) {
            res.config.hard_max_width = static_cast<uint32_t>(v);
        } else {
            res.invalid_max_width = true;
            res.raw_max_width = raw_mw;
            return res;
        }
    }

    res.config.enabled = true;
    return res;
}

enum class BigRabbitStatus {
    Ok,
    DisabledNoOp,
    ResidentNoOp,
    InvalidConfig,
    InvalidInput,
    NoFeasibleCandidate,
};

enum class BigRabbitResizeAction {
    None,
    InitialSelect,
    HoldHysteresis,
    HoldDwell,
    PendingConfirm,
    GrowCommitted,
    ShrinkCommitted,
    HardCapacityClamp,
    FairnessFloorOverride,
    ResidentPassThrough,
    DisabledPassThrough,
};

struct BigRabbitCandidateEval {
    uint32_t width = 0;
    bool feasible = false;
    uint32_t starving_admitted = 0;
    uint32_t union_experts = 0;
    uint32_t resident_expert_budget = 0;
    uint32_t missed_experts = 0;
    uint64_t active_kv_tokens = 0;
    uint64_t active_kv_bytes = 0;
    bool mixed_expert_coverage = false;
    double predicted_compute_ms = 0.0;
    double predicted_transfer_ms = 0.0;
    double predicted_step_ms = 0.0;
    double predicted_tokens_per_sec = 0.0;
};

// Fixed-capacity decision output: ZERO heap allocations on the hot scheduling path!
struct BigRabbitDecision {
    BigRabbitStatus status = BigRabbitStatus::DisabledNoOp;
    BigRabbitResizeAction action = BigRabbitResizeAction::DisabledPassThrough;
    uint32_t chosen_width = 0;
    uint32_t best_unconstrained_width = 0;
    uint32_t starving_total = 0;
    uint32_t eligible_starving_total = 0;
    uint32_t individually_blocked_count = 0;
    uint32_t starving_admitted = 0;
    uint32_t union_experts = 0;
    uint32_t resident_expert_budget = 0;
    uint32_t missed_experts = 0;
    uint64_t active_kv_tokens = 0;
    bool mixed_expert_coverage = false;
    double predicted_step_ms = 0.0;
    double predicted_tokens_per_sec = 0.0;

    size_t selected_count = 0;
    std::array<uint64_t, bigrabbit_detail::kMaxTrackedRequests> selected_ids{};

    size_t candidate_eval_count = 0;
    std::array<BigRabbitCandidateEval, bigrabbit_detail::kMaxCandidates> candidate_evals{};
};

struct BigRabbitStats {
    uint64_t decisions_total = 0;
    uint64_t noop_disabled_decisions = 0;
    uint64_t noop_resident_decisions = 0;
    uint64_t invalid_input_rejections = 0;
    uint64_t no_feasible_rejections = 0;
    uint64_t resizes_grow = 0;
    uint64_t resizes_shrink = 0;
    uint64_t resizes_hard_clamp = 0;
    uint64_t hysteresis_holds = 0;
    uint64_t dwell_holds = 0;
    uint64_t confirm_waits = 0;
    uint64_t starving_requests_prioritized = 0;
    uint32_t current_width = 0;
    uint32_t pending_target_width = 0;
    uint32_t pending_confirm_steps = 0;
    uint64_t steps_since_last_resize = 0;
};

class MoeBigRabbitScheduler {
public:
    MoeBigRabbitScheduler() = default;

    explicit MoeBigRabbitScheduler(const BigRabbitConfig& cfg) {
        (void)configure(cfg);
    }

    MoeBigRabbitScheduler(const MoeBigRabbitScheduler&) = delete;
    MoeBigRabbitScheduler& operator=(const MoeBigRabbitScheduler&) = delete;

    // Validates and installs configuration atomically; on invalid config, leaves existing state
    // untouched (strong rollback guarantee!) and returns false.
    bool configure(const BigRabbitConfig& cfg) noexcept {
        BigRabbitConfig clean{};
        if (!validate_and_normalize_config(cfg, clean)) {
            return false;
        }
        std::lock_guard<std::mutex> lk(mu_);
        cfg_ = clean;
        configured_ = true;
        reset_hysteresis_locked();
        stats_ = BigRabbitStats{};
        return true;
    }

    void reset_state() noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        reset_hysteresis_locked();
        stats_.current_width = 0;
        stats_.pending_target_width = 0;
        stats_.pending_confirm_steps = 0;
        stats_.steps_since_last_resize = 0;
    }

    bool enabled() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return configured_ && cfg_.enabled;
    }

    bool active_offload_mode() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return configured_ && cfg_.enabled && cfg_.any_offload;
    }

    BigRabbitConfig config() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return cfg_;
    }

    BigRabbitStats stats() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        BigRabbitStats s = stats_;
        s.current_width = current_width_;
        s.pending_target_width = pending_target_width_;
        s.pending_confirm_steps = pending_confirm_steps_;
        s.steps_since_last_resize = steps_since_last_resize_;
        return s;
    }

    // Zero-allocation hot decision path!
    // `external_pinned_kv_bytes` accounts for KV already committed on GPU for other parked/resident
    // requests outside the active decode subset (0 if KV is counted purely over the active subset).
    BigRabbitDecision decide(std::span<const BigRabbitRequest> active_requests,
                             uint64_t external_pinned_kv_bytes = 0) noexcept {
        BigRabbitDecision out{};
        std::lock_guard<std::mutex> lk(mu_);
        ++stats_.decisions_total;

        // 1. Default-OFF disabled NO-OP path: pass through up to hard_max_width with 0 throttling!
        if (!configured_ || !cfg_.enabled) {
            ++stats_.noop_disabled_decisions;
            return build_passthrough_locked(
                active_requests, BigRabbitStatus::DisabledNoOp, BigRabbitResizeAction::DisabledPassThrough);
        }

        // 2. Fully resident NO-OP path (any_offload == false): 100% untouched!
        if (!cfg_.any_offload) {
            ++stats_.noop_resident_decisions;
            return build_passthrough_locked(
                active_requests, BigRabbitStatus::ResidentNoOp, BigRabbitResizeAction::ResidentPassThrough);
        }

        // 3. Validate active request inputs (fail-closed without mutating hysteresis state!).
        if (active_requests.empty()) {
            out.status = BigRabbitStatus::Ok;
            out.action = BigRabbitResizeAction::None;
            out.chosen_width = 0;
            return out;
        }
        if (active_requests.size() > bigrabbit_detail::kMaxTrackedRequests) {
            ++stats_.invalid_input_rejections;
            out.status = BigRabbitStatus::InvalidInput;
            out.action = BigRabbitResizeAction::None;
            return out;
        }
        for (size_t i = 0; i < active_requests.size(); ++i) {
            const auto& r = active_requests[i];
            if (r.request_id == 0 || r.decode_tokens_this_step == 0) {
                ++stats_.invalid_input_rejections;
                out.status = BigRabbitStatus::InvalidInput;
                out.action = BigRabbitResizeAction::None;
                return out;
            }
            for (size_t j = 0; j < i; ++j) {
                if (active_requests[j].request_id == r.request_id) {
                    ++stats_.invalid_input_rejections;
                    out.status = BigRabbitStatus::InvalidInput;
                    out.action = BigRabbitResizeAction::None;
                    return out;
                }
            }
        }

        const size_t n = active_requests.size();

        // Classify individually feasible requests BEFORE packing so a single individually-blocked
        // aged request (e.g. context > max_active_kv_tokens) cannot starve feasible work indefinitely!
        std::array<bool, bigrabbit_detail::kMaxTrackedRequests> eligible{};
        size_t eligible_count = 0;
        uint32_t starving_total = 0;
        uint32_t eligible_starving_total = 0;
        uint32_t blocked_count = 0;
        for (size_t i = 0; i < n; ++i) {
            const bool is_starving = active_requests[i].wait_steps >= cfg_.age_starvation_threshold;
            if (is_starving) ++starving_total;
            const bool ok = is_request_individually_feasible_locked(active_requests[i], external_pinned_kv_bytes);
            eligible[i] = ok;
            if (ok) {
                ++eligible_count;
                if (is_starving) ++eligible_starving_total;
            } else {
                ++blocked_count;
            }
        }
        out.starving_total = starving_total;
        out.eligible_starving_total = eligible_starving_total;
        out.individually_blocked_count = blocked_count;

        if (eligible_count == 0) {
            ++stats_.no_feasible_rejections;
            out.status = BigRabbitStatus::NoFeasibleCandidate;
            out.action = BigRabbitResizeAction::None;
            return out;
        }

        const uint32_t max_possible_w = static_cast<uint32_t>(std::min<size_t>(
            eligible_count,
            std::min<size_t>(static_cast<size_t>(cfg_.hard_max_width),
                             static_cast<size_t>(cfg_.max_batch_tokens))));

        // Desired fairness floor (clamped to feasible request/batch limits; supports non-power-of-two widths!).
        const uint32_t raw_fair_floor =
            (eligible_starving_total > 0)
                ? std::min<uint32_t>(max_possible_w, std::max<uint32_t>(1u, cfg_.min_fair_width))
                : 1u;

        // Build deduplicated sorted candidate width list bounded by max_possible_w.
        // Always include non-power-of-two fairness widths (raw_fair_floor, eligible_starving_total clamped,
        // max_possible_w) AND current_width_ so fairness and hysteresis evaluate exact feasible widths!
        std::array<uint32_t, bigrabbit_detail::kMaxCandidates> widths{};
        size_t width_count = 0;
        auto push_width = [&](uint32_t w) noexcept {
            if (w == 0 || w > max_possible_w || width_count >= bigrabbit_detail::kMaxCandidates) return;
            for (size_t i = 0; i < width_count; ++i) {
                if (widths[i] == w) return;
            }
            widths[width_count++] = w;
        };

        // Insert critical non-power-of-two / fairness / current widths FIRST so they are never crowded out!
        push_width(1u);
        push_width(max_possible_w);
        if (eligible_starving_total > 0) {
            push_width(raw_fair_floor);
            push_width(std::min<uint32_t>(max_possible_w, eligible_starving_total));
        }
        if (current_width_ > 0 && current_width_ <= max_possible_w) {
            push_width(current_width_);
        }
        for (size_t i = 0; i < cfg_.candidate_count; ++i) {
            if (cfg_.candidate_widths[i] <= max_possible_w) {
                push_width(cfg_.candidate_widths[i]);
            }
        }
        std::sort(widths.begin(), widths.begin() + static_cast<std::ptrdiff_t>(width_count));

        // Evaluate every candidate width using fixed stack scratch (ZERO heap allocations!).
        std::array<std::array<size_t, bigrabbit_detail::kMaxTrackedRequests>, bigrabbit_detail::kMaxCandidates>
            cand_indices{};

        bool any_feasible = false;
        uint32_t max_feasible_width = 0;
        for (size_t ci = 0; ci < width_count; ++ci) {
            const uint32_t w = widths[ci];
            BigRabbitCandidateEval ev{};
            select_and_evaluate_candidate_locked(
                active_requests, eligible, w, external_pinned_kv_bytes, cand_indices[ci], ev);
            out.candidate_evals[ci] = ev;
            if (ev.feasible) {
                any_feasible = true;
                if (w > max_feasible_width) max_feasible_width = w;
            }
        }

        // If raw_fair_floor > max_feasible_width (e.g., collective VRAM/KV cap blocked width=4 while
        // non-power-of-two width=3 fits!), probe downward from raw_fair_floor - 1 to find the exact
        // largest feasible fairness width and include it in candidate evaluation!
        if (eligible_starving_total > 0 && max_feasible_width < raw_fair_floor &&
            width_count < bigrabbit_detail::kMaxCandidates) {
            for (uint32_t probe_w = raw_fair_floor - 1u; probe_w > max_feasible_width; --probe_w) {
                bool already = false;
                for (size_t ci = 0; ci < width_count; ++ci) {
                    if (widths[ci] == probe_w) {
                        already = true;
                        break;
                    }
                }
                if (already) continue;
                BigRabbitCandidateEval ev{};
                std::array<size_t, bigrabbit_detail::kMaxTrackedRequests> tmp_idx{};
                select_and_evaluate_candidate_locked(
                    active_requests, eligible, probe_w, external_pinned_kv_bytes, tmp_idx, ev);
                if (ev.feasible) {
                    const size_t pos = width_count++;
                    widths[pos] = probe_w;
                    cand_indices[pos] = tmp_idx;
                    out.candidate_evals[pos] = ev;
                    any_feasible = true;
                    max_feasible_width = probe_w;
                    break;
                }
            }
        }
        out.candidate_eval_count = width_count;

        if (!any_feasible) {
            ++stats_.no_feasible_rejections;
            out.status = BigRabbitStatus::NoFeasibleCandidate;
            out.action = BigRabbitResizeAction::None;
            return out;
        }

        // Effective feasible fairness width floor: largest feasible width up to raw_fair_floor!
        const uint32_t eff_fair_floor =
            (eligible_starving_total > 0) ? std::min<uint32_t>(raw_fair_floor, max_feasible_width) : 1u;

        size_t best_idx = 0;
        bool best_set = false;
        bool best_meets_fair_floor = false;
        for (size_t ci = 0; ci < width_count; ++ci) {
            const auto& ev = out.candidate_evals[ci];
            if (!ev.feasible) continue;

            const bool meets_floor = (ev.width >= eff_fair_floor) || (eligible_starving_total == 0);
            if (!best_set) {
                best_set = true;
                best_idx = ci;
                best_meets_fair_floor = meets_floor;
                continue;
            }
            if (meets_floor && !best_meets_fair_floor) {
                best_idx = ci;
                best_meets_fair_floor = true;
                continue;
            }
            if (!meets_floor && best_meets_fair_floor) {
                continue;
            }

            // Pick SMALLEST width maximizing predicted_tokens_per_sec (ties within tie_epsilon_rel keep smaller width!).
            const double best_tps = out.candidate_evals[best_idx].predicted_tokens_per_sec;
            const double margin = best_tps * cfg_.tie_epsilon_rel;
            if (ev.predicted_tokens_per_sec > best_tps + margin) {
                best_idx = ci;
            } else if (ev.predicted_tokens_per_sec >= best_tps - margin &&
                       ev.width < out.candidate_evals[best_idx].width) {
                best_idx = ci;
            }
        }

        const uint32_t best_w = out.candidate_evals[best_idx].width;
        out.best_unconstrained_width = best_w;

        // Apply hard-capacity clamp, fairness-before-hysteresis override, then throughput hysteresis & dwell!
        size_t chosen_idx = best_idx;
        BigRabbitResizeAction action = BigRabbitResizeAction::None;

        // Locate current_width_ among evaluated candidates (if present & feasible).
        bool current_found = false;
        size_t current_idx = 0;
        if (current_width_ > 0) {
            for (size_t ci = 0; ci < width_count; ++ci) {
                if (widths[ci] == current_width_) {
                    current_found = true;
                    current_idx = ci;
                    break;
                }
            }
        }

        if (current_width_ == 0) {
            // Initial selection.
            current_width_ = best_w;
            pending_target_width_ = 0;
            pending_confirm_steps_ = 0;
            steps_since_last_resize_ = 0;
            chosen_idx = best_idx;
            action = BigRabbitResizeAction::InitialSelect;
        } else if (current_width_ > max_possible_w) {
            // Fewer eligible requests/tokens than current_width_ — shrink cleanly to best feasible.
            current_width_ = best_w;
            pending_target_width_ = 0;
            pending_confirm_steps_ = 0;
            steps_since_last_resize_ = 0;
            chosen_idx = best_idx;
            action = BigRabbitResizeAction::ShrinkCommitted;
            ++stats_.resizes_shrink;
        } else if (!current_found || !out.candidate_evals[current_idx].feasible) {
            // Hard capacity limit violated at current_width_ -> immediate fail-safe clamp!
            current_width_ = best_w;
            pending_target_width_ = 0;
            pending_confirm_steps_ = 0;
            steps_since_last_resize_ = 0;
            chosen_idx = best_idx;
            action = BigRabbitResizeAction::HardCapacityClamp;
            ++stats_.resizes_hard_clamp;
        } else if (eligible_starving_total > 0 && current_width_ < eff_fair_floor && best_w >= eff_fair_floor) {
            // Fairness-before-hysteresis: eligible aged demand MUST override throughput dwell & hysteresis!
            current_width_ = best_w;
            pending_target_width_ = 0;
            pending_confirm_steps_ = 0;
            steps_since_last_resize_ = 0;
            chosen_idx = best_idx;
            action = BigRabbitResizeAction::FairnessFloorOverride;
            ++stats_.resizes_grow;
        } else if (best_w == current_width_) {
            // Best width equals current width -> steady state!
            pending_target_width_ = 0;
            pending_confirm_steps_ = 0;
            ++steps_since_last_resize_;
            chosen_idx = current_idx;
            action = BigRabbitResizeAction::None;
        } else {
            // Throughput-driven resize proposal: check hysteresis margin, dwell window, and confirm window!
            const double cur_tps = out.candidate_evals[current_idx].predicted_tokens_per_sec;
            const double prop_tps = out.candidate_evals[best_idx].predicted_tokens_per_sec;
            const bool is_grow = (best_w > current_width_);
            const double req_rel = is_grow ? cfg_.grow_hysteresis_rel : cfg_.shrink_hysteresis_rel;
            const bool clears_hysteresis = (cur_tps <= 0.0) || (prop_tps >= cur_tps * (1.0 + req_rel));

            if (!clears_hysteresis) {
                pending_target_width_ = 0;
                pending_confirm_steps_ = 0;
                ++steps_since_last_resize_;
                ++stats_.hysteresis_holds;
                chosen_idx = current_idx;
                action = BigRabbitResizeAction::HoldHysteresis;
            } else if (steps_since_last_resize_ < cfg_.min_dwell_steps) {
                // Still inside cooldown dwell window -> hold current width!
                pending_target_width_ = best_w;
                pending_confirm_steps_ = 0;
                ++steps_since_last_resize_;
                ++stats_.dwell_holds;
                chosen_idx = current_idx;
                action = BigRabbitResizeAction::HoldDwell;
            } else {
                // Outside dwell window & clears hysteresis: require stability_confirm_steps consecutive wins.
                if (pending_target_width_ == best_w) {
                    ++pending_confirm_steps_;
                } else {
                    pending_target_width_ = best_w;
                    pending_confirm_steps_ = 1;
                }

                if (pending_confirm_steps_ >= cfg_.stability_confirm_steps) {
                    current_width_ = best_w;
                    pending_target_width_ = 0;
                    pending_confirm_steps_ = 0;
                    steps_since_last_resize_ = 0;
                    chosen_idx = best_idx;
                    if (is_grow) {
                        action = BigRabbitResizeAction::GrowCommitted;
                        ++stats_.resizes_grow;
                    } else {
                        action = BigRabbitResizeAction::ShrinkCommitted;
                        ++stats_.resizes_shrink;
                    }
                } else {
                    ++steps_since_last_resize_;
                    ++stats_.confirm_waits;
                    chosen_idx = current_idx;
                    action = BigRabbitResizeAction::PendingConfirm;
                }
            }
        }

        const auto& chosen_ev = out.candidate_evals[chosen_idx];
        out.status = BigRabbitStatus::Ok;
        out.action = action;
        out.chosen_width = chosen_ev.width;
        out.starving_admitted = chosen_ev.starving_admitted;
        out.union_experts = chosen_ev.union_experts;
        out.resident_expert_budget = chosen_ev.resident_expert_budget;
        out.missed_experts = chosen_ev.missed_experts;
        out.active_kv_tokens = chosen_ev.active_kv_tokens;
        out.mixed_expert_coverage = chosen_ev.mixed_expert_coverage;
        out.predicted_step_ms = chosen_ev.predicted_step_ms;
        out.predicted_tokens_per_sec = chosen_ev.predicted_tokens_per_sec;
        out.selected_count = chosen_ev.width;
        for (size_t i = 0; i < chosen_ev.width; ++i) {
            out.selected_ids[i] = active_requests[cand_indices[chosen_idx][i]].request_id;
        }
        stats_.starving_requests_prioritized += chosen_ev.starving_admitted;
        return out;
    }

private:
    static bool validate_and_normalize_config(const BigRabbitConfig& in,
                                              BigRabbitConfig& out) noexcept {
        if (in.hard_max_width == 0 || in.hard_max_width > bigrabbit_detail::kMaxTrackedRequests) return false;
        if (in.max_batch_tokens == 0 || in.max_active_kv_tokens == 0) return false;
        if (in.min_fair_width == 0) return false;
        if (!bigrabbit_detail::is_finite_nonneg(in.grow_hysteresis_rel) ||
            !bigrabbit_detail::is_finite_nonneg(in.shrink_hysteresis_rel) ||
            !bigrabbit_detail::is_finite_nonneg(in.tie_epsilon_rel)) {
            return false;
        }
        if (in.stability_confirm_steps == 0) return false;

        // When offload scheduling is active, validate the entire service/VRAM model strictly.
        if (in.enabled && in.any_offload) {
            const auto& m = in.model;
            if (m.vram_pool_bytes == 0 || m.bytes_per_expert_slot == 0 || m.total_experts == 0) return false;
            if (m.reserved_overhead_bytes >= m.vram_pool_bytes) return false;
            if (m.pinned_hot_experts > m.total_experts) return false;
            uint64_t hot_bytes = 0;
            uint64_t min_req_bytes = 0;
            if (!bigrabbit_detail::checked_mul_u64(
                    static_cast<uint64_t>(m.pinned_hot_experts), m.bytes_per_expert_slot, hot_bytes) ||
                !bigrabbit_detail::checked_add_u64(m.reserved_overhead_bytes, hot_bytes, min_req_bytes) ||
                min_req_bytes > m.vram_pool_bytes) {
                return false;
            }
            if (!bigrabbit_detail::is_finite_nonneg(m.fallback_pairwise_overlap) ||
                m.fallback_pairwise_overlap > 1.0) {
                return false;
            }
            if (!bigrabbit_detail::is_finite_pos(m.gpu_fixed_step_ms) ||
                !bigrabbit_detail::is_finite_nonneg(m.gpu_per_token_ms) ||
                !bigrabbit_detail::is_finite_nonneg(m.gpu_per_kv_ktok_ms) ||
                !bigrabbit_detail::is_finite_nonneg(m.expert_miss_transfer_ms) ||
                !bigrabbit_detail::is_finite_nonneg(m.overlap_hide_fraction) ||
                m.overlap_hide_fraction >= 1.0) {
                return false;
            }
        }

        out = in;
        // Deduplicate & sort valid positive candidate widths <= hard_max_width.
        const size_t raw_cnt = std::min<size_t>(in.candidate_count, bigrabbit_detail::kMaxCandidates);
        std::array<uint32_t, bigrabbit_detail::kMaxCandidates> dedup{};
        size_t cnt = 0;
        for (size_t i = 0; i < raw_cnt; ++i) {
            const uint32_t w = in.candidate_widths[i];
            if (w == 0 || w > in.hard_max_width) continue;
            bool exists = false;
            for (size_t j = 0; j < cnt; ++j) {
                if (dedup[j] == w) {
                    exists = true;
                    break;
                }
            }
            if (!exists && cnt < bigrabbit_detail::kMaxCandidates) {
                dedup[cnt++] = w;
            }
        }
        if (cnt == 0) {
            // If caller passed no widths <= hard_max_width, fail closed when offload is enabled!
            if (in.enabled && in.any_offload) return false;
            dedup[cnt++] = 1u;
        }
        std::sort(dedup.begin(), dedup.begin() + static_cast<std::ptrdiff_t>(cnt));
        out.candidate_widths = dedup;
        out.candidate_count = cnt;
        out.min_fair_width = std::min<uint32_t>(out.min_fair_width, out.hard_max_width);
        return true;
    }

    void reset_hysteresis_locked() noexcept {
        current_width_ = 0;
        pending_target_width_ = 0;
        pending_confirm_steps_ = 0;
        steps_since_last_resize_ = 0;
    }

    BigRabbitDecision build_passthrough_locked(std::span<const BigRabbitRequest> active_requests,
                                               BigRabbitStatus st,
                                               BigRabbitResizeAction act) const noexcept {
        BigRabbitDecision out{};
        out.status = st;
        out.action = act;
        const size_t cap = std::min<size_t>(
            active_requests.size(),
            std::min<size_t>(
                bigrabbit_detail::kMaxTrackedRequests,
                configured_ ? static_cast<size_t>(cfg_.hard_max_width) : bigrabbit_detail::kMaxTrackedRequests));
        out.chosen_width = static_cast<uint32_t>(cap);
        out.best_unconstrained_width = out.chosen_width;
        out.selected_count = cap;
        for (size_t i = 0; i < cap; ++i) {
            out.selected_ids[i] = active_requests[i].request_id;
        }
        return out;
    }

    // Deterministic priority comparator (higher priority first):
    //   1. Starving requests (wait_steps >= age_starvation_threshold) first
    //   2. Larger wait_steps first
    //   3. Earlier arrival_step first
    //   4. Smaller request_id first (strict total order!)
    bool higher_priority_locked(const BigRabbitRequest& a, const BigRabbitRequest& b) const noexcept {
        const bool a_starve = a.wait_steps >= cfg_.age_starvation_threshold;
        const bool b_starve = b.wait_steps >= cfg_.age_starvation_threshold;
        if (a_starve != b_starve) return a_starve;
        if (a.wait_steps != b.wait_steps) return a.wait_steps > b.wait_steps;
        if (a.arrival_step != b.arrival_step) return a.arrival_step < b.arrival_step;
        return a.request_id < b.request_id;
    }

    bool fits_collective_caps_locked(uint64_t kv_tokens,
                                     uint64_t batch_tokens,
                                     uint64_t external_pinned_kv_bytes) const noexcept {
        if (batch_tokens == 0 || batch_tokens > cfg_.max_batch_tokens) return false;
        if (kv_tokens > cfg_.max_active_kv_tokens) return false;
        const auto& m = cfg_.model;
        uint64_t subset_kv_bytes = 0;
        uint64_t total_kv_bytes = 0;
        uint64_t hot_floor_bytes = 0;
        uint64_t mandatory_bytes = 0;
        uint64_t min_vram_required = 0;
        if (!bigrabbit_detail::checked_mul_u64(kv_tokens, m.kv_bytes_per_token, subset_kv_bytes)) return false;
        if (!bigrabbit_detail::checked_add_u64(subset_kv_bytes, external_pinned_kv_bytes, total_kv_bytes)) return false;
        if (!bigrabbit_detail::checked_mul_u64(
                static_cast<uint64_t>(m.pinned_hot_experts), m.bytes_per_expert_slot, hot_floor_bytes)) {
            return false;
        }
        if (!bigrabbit_detail::checked_add_u64(m.reserved_overhead_bytes, total_kv_bytes, mandatory_bytes)) return false;
        if (!bigrabbit_detail::checked_add_u64(mandatory_bytes, hot_floor_bytes, min_vram_required)) return false;
        return min_vram_required <= m.vram_pool_bytes;
    }

    bool is_request_individually_feasible_locked(const BigRabbitRequest& r,
                                                 uint64_t external_pinned_kv_bytes) const noexcept {
        return fits_collective_caps_locked(r.context_tokens, r.decode_tokens_this_step, external_pinned_kv_bytes);
    }

    void select_and_evaluate_candidate_locked(
        std::span<const BigRabbitRequest> active_requests,
        const std::array<bool, bigrabbit_detail::kMaxTrackedRequests>& eligible,
        uint32_t width,
        uint64_t external_pinned_kv_bytes,
        std::array<size_t, bigrabbit_detail::kMaxTrackedRequests>& out_indices,
        BigRabbitCandidateEval& ev) const noexcept {
        ev = BigRabbitCandidateEval{};
        ev.width = width;
        const size_t n = active_requests.size();
        if (width == 0 || width > n) return;

        // Step A: Build deterministic priority order ONLY over individually-feasible requests (0 allocations!).
        std::array<size_t, bigrabbit_detail::kMaxTrackedRequests> order{};
        std::array<bool, bigrabbit_detail::kMaxTrackedRequests> picked{};
        size_t elig_n = 0;
        for (size_t i = 0; i < n; ++i) {
            if (eligible[i]) order[elig_n++] = i;
        }
        if (width > elig_n) return;

        std::sort(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(elig_n),
                  [&](size_t ia, size_t ib) noexcept {
                      return higher_priority_locked(active_requests[ia], active_requests[ib]);
                  });

        std::array<uint64_t, bigrabbit_detail::kExpertBitmapWords> union_bm{};
        size_t sel_cnt = 0;
        uint32_t starving_admitted = 0;
        uint64_t cur_kv = 0;
        uint64_t cur_batch = 0;

        auto can_add_request = [&](const BigRabbitRequest& r) noexcept -> bool {
            uint64_t next_kv = 0, next_batch = 0;
            if (!bigrabbit_detail::checked_add_u64(cur_kv, r.context_tokens, next_kv)) return false;
            if (!bigrabbit_detail::checked_add_u64(cur_batch, r.decode_tokens_this_step, next_batch)) return false;
            return fits_collective_caps_locked(next_kv, next_batch, external_pinned_kv_bytes);
        };

        // Step B: Admit collectively-fitting starving requests FIRST (fairness/age floor!).
        for (size_t oi = 0; oi < elig_n && sel_cnt < width; ++oi) {
            const size_t idx = order[oi];
            const auto& r = active_requests[idx];
            if (r.wait_steps < cfg_.age_starvation_threshold) break;
            if (!can_add_request(r)) continue; // Collective cap skip: try next fitting aged/feasible request!
            picked[idx] = true;
            out_indices[sel_cnt++] = idx;
            ++starving_admitted;
            cur_kv += r.context_tokens;
            cur_batch += r.decode_tokens_this_step;
            bigrabbit_detail::or_bitmap(union_bm, r.expert_bitmap.words);
        }

        // Step C: Fill remaining slots up to `width` from collectively-fitting eligible requests:
        //   - When affinity_pack_non_starving is enabled and at least one request is already selected,
        //     evaluate marginal added experts CONSERVATIVELY for BOTH bitmap and empty-bitmap requests
        //     (NEVER treat an empty-bitmap request with estimated_unique_experts > 0 as 0 marginal!).
        const double keep_new = 1.0 - cfg_.model.fallback_pairwise_overlap;
        while (sel_cnt < width) {
            size_t best_oi = elig_n;
            uint32_t best_added = std::numeric_limits<uint32_t>::max();
            for (size_t oi = 0; oi < elig_n; ++oi) {
                const size_t idx = order[oi];
                if (picked[idx]) continue;
                const auto& r = active_requests[idx];
                if (!can_add_request(r)) continue;
                if (!cfg_.affinity_pack_non_starving || sel_cnt == 0) {
                    best_oi = oi;
                    break;
                }
                uint32_t added = 0;
                if (!r.expert_bitmap.empty()) {
                    added = bigrabbit_detail::popcount_added(union_bm, r.expert_bitmap.words);
                } else {
                    const double est_add = static_cast<double>(r.estimated_unique_experts) * keep_new;
                    added = static_cast<uint32_t>(std::ceil(std::max(0.0, est_add)));
                }
                if (added < best_added) {
                    best_added = added;
                    best_oi = oi;
                    if (added == 0) break; // Optimal zero-marginal-expert match!
                }
            }
            if (best_oi >= elig_n) break;
            const size_t idx = order[best_oi];
            const auto& r = active_requests[idx];
            picked[idx] = true;
            out_indices[sel_cnt++] = idx;
            cur_kv += r.context_tokens;
            cur_batch += r.decode_tokens_this_step;
            bigrabbit_detail::or_bitmap(union_bm, r.expert_bitmap.words);
        }

        if (sel_cnt != width) return; // Could not assemble `width` collectively-feasible requests!

        // Step D: Compute exact VRAM & resident expert budget for the verified feasible subset.
        const uint64_t active_kv_tokens = cur_kv;
        const uint64_t batch_tokens = cur_batch;
        const auto& m = cfg_.model;
        const uint64_t subset_kv_bytes = active_kv_tokens * m.kv_bytes_per_token;
        const uint64_t total_kv_bytes = subset_kv_bytes + external_pinned_kv_bytes;
        const uint64_t mandatory_bytes = m.reserved_overhead_bytes + total_kv_bytes;
        const uint64_t avail_expert_bytes = m.vram_pool_bytes - mandatory_bytes;
        const uint64_t raw_slots = avail_expert_bytes / m.bytes_per_expert_slot;
        const uint32_t resident_budget = static_cast<uint32_t>(std::min<uint64_t>(
            static_cast<uint64_t>(m.total_experts),
            std::max<uint64_t>(static_cast<uint64_t>(m.pinned_hot_experts), raw_slots)));

        // Step E: Compute routed expert working-set union distinguishing exact vs mixed vs fallback coverage!
        //   - Start with exact union of all selected requests that provide non-empty bitmaps.
        //   - Add conservative overlap-adjusted estimates for EVERY selected request with an empty bitmap
        //     (never zeroing out unknown-bitmap estimates just because another request had a bitmap!).
        size_t sel_with_bm = 0;
        size_t sel_without_bm = 0;
        double est_union = static_cast<double>(bigrabbit_detail::popcount_bitmap(union_bm));
        for (size_t i = 0; i < sel_cnt; ++i) {
            const auto& r = active_requests[out_indices[i]];
            if (!r.expert_bitmap.empty()) {
                ++sel_with_bm;
            } else {
                ++sel_without_bm;
                const double u = static_cast<double>(r.estimated_unique_experts);
                est_union = (est_union == 0.0) ? u : (est_union + u * keep_new);
            }
        }
        const double clamped_union = std::min<double>(
            static_cast<double>(m.total_experts), std::max(0.0, est_union));
        const uint32_t union_experts = static_cast<uint32_t>(std::llround(clamped_union));

        const uint32_t missed_experts =
            (union_experts > resident_budget) ? (union_experts - resident_budget) : 0u;

        // Step F: Evaluate measured GPU compute + offloaded-expert transfer roofline.
        const double compute_ms =
            m.gpu_fixed_step_ms +
            static_cast<double>(batch_tokens) * m.gpu_per_token_ms +
            (static_cast<double>(active_kv_tokens) / 1000.0) * m.gpu_per_kv_ktok_ms;
        const double transfer_ms = static_cast<double>(missed_experts) * m.expert_miss_transfer_ms;
        const double hidden_ms = std::min<double>(transfer_ms, compute_ms * m.overlap_hide_fraction);
        const double step_ms = compute_ms + (transfer_ms - hidden_ms);
        if (!bigrabbit_detail::is_finite_pos(step_ms)) return;

        const double tps = static_cast<double>(batch_tokens) * 1000.0 / step_ms;
        if (!bigrabbit_detail::is_finite_nonneg(tps)) return;

        ev.feasible = true;
        ev.starving_admitted = starving_admitted;
        ev.union_experts = union_experts;
        ev.resident_expert_budget = resident_budget;
        ev.missed_experts = missed_experts;
        ev.active_kv_tokens = active_kv_tokens;
        ev.active_kv_bytes = total_kv_bytes;
        ev.mixed_expert_coverage = (sel_with_bm > 0 && sel_without_bm > 0);
        ev.predicted_compute_ms = compute_ms;
        ev.predicted_transfer_ms = transfer_ms;
        ev.predicted_step_ms = step_ms;
        ev.predicted_tokens_per_sec = tps;
    }

    mutable std::mutex mu_;
    bool configured_ = false;
    BigRabbitConfig cfg_{};
    uint32_t current_width_ = 0;
    uint32_t pending_target_width_ = 0;
    uint32_t pending_confirm_steps_ = 0;
    uint64_t steps_since_last_resize_ = 0;
    BigRabbitStats stats_{};
};

} // namespace b70
