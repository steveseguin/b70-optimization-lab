#pragma once
// runtime/dsv41_shadow_eviction.hpp — Strictly opt-in (default-OFF), pure C++20 CPU-only shadow
// comparator & frequency-aware probation eviction policy for DeepSeek-V4.1 offloaded experts (#643).
// Zero SYCL/GPU dependencies, zero POSIX-only headers, zero changes to production LRU defaults or
// deepseek41_graph.hpp.
//
// Matches Arcane's exact offload call semantics (dsv41_expert_tier.hpp + deepseek41_graph.hpp):
//   - Per-(rank, layer) probation pool up to kMaxProbationSlots (64, matching used_prob_mask width);
//   - Multi-hit grouping per call (DistinctOnce vs RowWeighted hit accounting), ascending distinct-expert
//     staging/promotion order (matching split_dsv41_offload_hits std::stable_sort by local_expert);
//   - Permanent Tier-0 VRAM experts (ExpertTierClass::Tier0Vram) never enter or touch probation slots;
//   - Protected-slot exclusion: slots in used_prob_mask (read by this call's resident hits OR filled
//     earlier in the same call) are NEVER selected as eviction victims;
//   - Atomic victim selection & assignment + RAII PromotionGuard rollback on DMA failure, cancellation,
//     or exception (cleanly invalidating every un-committed slot without stale aliases);
//   - Zero-side-effect ShadowEvictionComparator replaying identical per-(rank, layer) hit traces across
//     incumbent LRU vs frequency-first policies, half-lives {16, 32, 64, 256}, and hit weightings,
//     reporting DISTINCT transfer misses and Tier-2 bytes separately from route-hit counts alongside
//     honest per-phase metrics.

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace b70::dsv41_shadow {

inline constexpr size_t kMaxProbationSlots = 64u;
inline constexpr size_t kMaxLocalExperts = 512u;
inline constexpr size_t kNoSlot = std::numeric_limits<size_t>::max();
inline constexpr uint32_t kNoExpert = std::numeric_limits<uint32_t>::max();

// Mirrors b70::dsv41_tier::TierKind without pulling POSIX-only file/mmap headers.
enum class ExpertTierClass : uint8_t {
    Tier0Vram = 0,
    Tier1Ram = 1,
    Tier2Nvme = 2,
};

enum class EvictionPolicy : uint8_t {
    IncumbentLru = 0,
    FreqFirstLruTie = 1,
};

enum class HitWeightMode : uint8_t {
    DistinctOnce = 0,
    RowWeighted = 1,
};

struct ExpertPlacement {
    ExpertTierClass tier = ExpertTierClass::Tier1Ram;
    uint64_t expert_bytes = 0;
};

struct RoutedExpertHit {
    uint32_t local_expert = 0;
    uint32_t token_row = 0;
};

struct ShadowEvictionEnvConfig {
    bool enabled = false; // STRICTLY OPT-IN (default OFF)
    uint32_t half_life_calls = 64;
    HitWeightMode weight_mode = HitWeightMode::DistinctOnce;
    bool invalid_flag = false;
    std::string raw_flag;
    bool invalid_half_life = false;
    std::string raw_half_life;
    bool invalid_weight = false;
    std::string raw_weight;
};

// Pure opt-in env parser: NEVER enables shadow eviction unless B70_DSV41_SHADOW_EVICT is 1/true/on.
inline ShadowEvictionEnvConfig parse_dsv41_shadow_eviction_env() {
    ShadowEvictionEnvConfig res{};
    const char* raw_on = std::getenv("B70_DSV41_SHADOW_EVICT");
    if (!raw_on || !*raw_on) return res;

    std::string flag(raw_on);
    for (char& c : flag) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    res.raw_flag = flag;
    if (flag == "0" || flag == "false" || flag == "off") return res;
    if (flag != "1" && flag != "true" && flag != "on") {
        res.invalid_flag = true;
        return res;
    }

    if (const char* hl_raw = std::getenv("B70_DSV41_SHADOW_HALF_LIFE"); hl_raw && *hl_raw) {
        errno = 0;
        char* end = nullptr;
        const long long parsed = std::strtoll(hl_raw, &end, 10);
        if (errno == 0 && end != hl_raw && *end == '\0' && parsed > 0 &&
            parsed <= static_cast<long long>(std::numeric_limits<uint32_t>::max())) {
            res.half_life_calls = static_cast<uint32_t>(parsed);
        } else {
            res.invalid_half_life = true;
            res.raw_half_life = hl_raw;
            return res;
        }
    }

    if (const char* w_raw = std::getenv("B70_DSV41_SHADOW_WEIGHT"); w_raw && *w_raw) {
        std::string w(w_raw);
        for (char& c : w) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        if (w == "distinct" || w == "distinct_once") {
            res.weight_mode = HitWeightMode::DistinctOnce;
        } else if (w == "row" || w == "row_weighted") {
            res.weight_mode = HitWeightMode::RowWeighted;
        } else {
            res.invalid_weight = true;
            res.raw_weight = w_raw;
            return res;
        }
    }

    res.enabled = true;
    return res;
}

struct ProbationPolicyConfig {
    EvictionPolicy policy = EvictionPolicy::IncumbentLru;
    HitWeightMode weight_mode = HitWeightMode::RowWeighted;
    uint32_t half_life_calls = 256; // decay_half() every half_life_calls calls (0 = no decay)
    uint32_t promote_threshold = 1; // matches Wave-23J B70_MOE_DEC_PROMOTE default = 1
    // When true under IncumbentLru, matches current pick_dsv41_promotion exact behavior (refuses if global
    // LRU slot is protected rather than scanning for another unprotected slot). FreqFirstLruTie ALWAYS
    // filters protected slots before picking the lowest-frequency unprotected victim.
    bool strict_incumbent_victim_mask = false;
};

struct EvictionMetrics {
    uint64_t calls = 0;
    uint64_t total_route_hits = 0;
    uint64_t tier0_route_hits = 0;
    uint64_t tier0_distinct_hits = 0;
    uint64_t probation_route_hits = 0;
    uint64_t probation_distinct_hits = 0;
    uint64_t route_misses = 0;
    uint64_t distinct_transfer_misses = 0; // Strictly separate from route_misses!
    uint64_t tier1_distinct_misses = 0;
    uint64_t tier2_distinct_misses = 0;
    uint64_t tier1_transfer_bytes = 0;
    uint64_t tier2_transfer_bytes = 0;
    uint64_t promotions_attempted = 0;
    uint64_t promotions_committed = 0;
    uint64_t promotions_refused_protected = 0;
    uint64_t promotions_rolled_back = 0;
    uint64_t evictions = 0;
    uint64_t decays = 0;

    void add(const EvictionMetrics& o) noexcept {
        calls += o.calls;
        total_route_hits += o.total_route_hits;
        tier0_route_hits += o.tier0_route_hits;
        tier0_distinct_hits += o.tier0_distinct_hits;
        probation_route_hits += o.probation_route_hits;
        probation_distinct_hits += o.probation_distinct_hits;
        route_misses += o.route_misses;
        distinct_transfer_misses += o.distinct_transfer_misses;
        tier1_distinct_misses += o.tier1_distinct_misses;
        tier2_distinct_misses += o.tier2_distinct_misses;
        tier1_transfer_bytes += o.tier1_transfer_bytes;
        tier2_transfer_bytes += o.tier2_transfer_bytes;
        promotions_attempted += o.promotions_attempted;
        promotions_committed += o.promotions_committed;
        promotions_refused_protected += o.promotions_refused_protected;
        promotions_rolled_back += o.promotions_rolled_back;
        evictions += o.evictions;
        decays += o.decays;
    }
};

enum class CallTransferStatus {
    Ok,
    TransferFailed,
    Cancelled,
};

// Optional transfer hook invoked for each promoted expert during execute_call():
// returns true on successful DMA copy, false on DMA failure (triggers rollback invalidation).
using TransferCommitFn = std::function<bool(uint32_t local_expert, size_t probation_slot)>;

struct CallExecutionResult {
    CallTransferStatus status = CallTransferStatus::Ok;
    uint64_t used_prob_mask = 0;
    size_t promoted_count = 0;
    std::array<size_t, kMaxProbationSlots> promoted_slots{};
    EvictionMetrics delta{};
};

// Single (rank, layer) probation eviction pool with protected-slot exclusion, atomic victim assignment,
// and exception-safe RAII rollback on DMA failure or cancellation.
class ProbationEvictionPool {
public:
    ProbationEvictionPool(uint32_t n_local_experts,
                          size_t probation_slots,
                          std::vector<ExpertPlacement> placements,
                          ProbationPolicyConfig cfg = {})
        : n_local_(n_local_experts),
          cfg_(cfg),
          placements_(std::move(placements)),
          scores_(n_local_experts, 0u),
          resident_(n_local_experts, kNoSlot),
          slots_(probation_slots) {
        if (n_local_ == 0 || n_local_ > kMaxLocalExperts) {
            throw std::invalid_argument("dsv41_shadow: n_local_experts must be 1..512");
        }
        if (probation_slots > kMaxProbationSlots) {
            throw std::invalid_argument("dsv41_shadow: probation_slots must be 0..64");
        }
        if (placements_.size() != n_local_) {
            throw std::invalid_argument("dsv41_shadow: placements size must equal n_local_experts");
        }
    }

    // RAII rollback guard for multi-expert promotions in a single call: zero heap allocations,
    // unconditionally invalidates every uncommitted slot promoted in this call on error/cancel/throw.
    class PromotionGuard {
    public:
        explicit PromotionGuard(ProbationEvictionPool& pool) noexcept : pool_(&pool) {}
        ~PromotionGuard() {
            if (!committed_ && pool_) {
                for (size_t i = 0; i < count_; ++i) {
                    pool_->invalidate_slot(slots_[i]);
                }
                pool_->metrics_.promotions_rolled_back += count_;
            }
        }
        PromotionGuard(const PromotionGuard&) = delete;
        PromotionGuard& operator=(const PromotionGuard&) = delete;

        void track(size_t slot) noexcept {
            if (count_ < kMaxProbationSlots) {
                slots_[count_++] = slot;
            }
        }

        void commit() noexcept { committed_ = true; }
        size_t count() const noexcept { return count_; }
        const std::array<size_t, kMaxProbationSlots>& slots() const noexcept { return slots_; }

    private:
        ProbationEvictionPool* pool_ = nullptr;
        std::array<size_t, kMaxProbationSlots> slots_{};
        size_t count_ = 0;
        bool committed_ = false;
    };

    uint32_t n_local() const noexcept { return n_local_; }
    size_t probation_slots() const noexcept { return slots_.size(); }
    const ProbationPolicyConfig& policy_config() const noexcept { return cfg_; }
    const EvictionMetrics& metrics() const noexcept { return metrics_; }

    uint32_t score(uint32_t le) const {
        if (le >= n_local_) throw std::out_of_range("dsv41_shadow: local_expert out of range");
        return scores_[le];
    }

    size_t slot_for(uint32_t le) const {
        if (le >= n_local_) throw std::out_of_range("dsv41_shadow: local_expert out of range");
        return resident_[le];
    }

    uint32_t expert_in_slot(size_t slot) const {
        return slots_.at(slot).expert;
    }

    ExpertTierClass tier_of(uint32_t le) const {
        if (le >= n_local_) throw std::out_of_range("dsv41_shadow: local_expert out of range");
        return placements_[le].tier;
    }

    bool should_promote(uint32_t le) const {
        if (le >= n_local_) return false;
        return placements_[le].tier != ExpertTierClass::Tier0Vram &&
               !slots_.empty() &&
               resident_[le] == kNoSlot &&
               scores_[le] >= cfg_.promote_threshold;
    }

    void decay_half() noexcept {
        for (uint32_t& s : scores_) s /= 2u;
        ++metrics_.decays;
    }

    // Selects a victim probation slot without mutating any state.
    // NEVER selects any slot whose bit is set in `used_mask`.
    // Returns kNoSlot if slots_ is empty or no eligible unprotected victim exists.
    size_t select_victim_slot(uint64_t used_mask) const noexcept {
        if (slots_.empty()) return kNoSlot;

        if (cfg_.policy == EvictionPolicy::IncumbentLru && cfg_.strict_incumbent_victim_mask) {
            // Exact incumbent DecayedLfuTracker::victim_slot() + pick_dsv41_promotion mask check.
            size_t victim = 0;
            for (size_t s = 0; s < slots_.size(); ++s) {
                if (slots_[s].expert == kNoExpert) {
                    victim = s;
                    break;
                }
                if (slots_[s].last_use < slots_[victim].last_use) victim = s;
            }
            if (((used_mask >> victim) & 1ull) != 0ull) return kNoSlot;
            return victim;
        }

        // First preference: lowest-index unprotected empty slot.
        for (size_t s = 0; s < slots_.size(); ++s) {
            if (((used_mask >> s) & 1ull) != 0ull) continue;
            if (slots_[s].expert == kNoExpert) return s;
        }

        // Second preference: unprotected occupied slot according to policy.
        size_t victim = kNoSlot;
        for (size_t s = 0; s < slots_.size(); ++s) {
            if (((used_mask >> s) & 1ull) != 0ull) continue;
            if (victim == kNoSlot) {
                victim = s;
                continue;
            }
            if (cfg_.policy == EvictionPolicy::FreqFirstLruTie) {
                const uint32_t sc_s = scores_[slots_[s].expert];
                const uint32_t sc_v = scores_[slots_[victim].expert];
                if (sc_s < sc_v || (sc_s == sc_v && slots_[s].last_use < slots_[victim].last_use)) {
                    victim = s;
                }
            } else {
                if (slots_[s].last_use < slots_[victim].last_use) {
                    victim = s;
                }
            }
        }
        return victim;
    }

    // Atomically selects an unprotected victim and assigns `le` to that EXACT slot, updating `used_mask`.
    // Refuses cleanly (returning kNoSlot with ZERO state mutations) if `le` is Tier0Vram, already resident,
    // below threshold, or all slots are protected in `used_mask`.
    size_t pick_and_assign(uint32_t le, uint64_t& used_mask) noexcept {
        if (le >= n_local_ || !should_promote(le)) return kNoSlot;
        const size_t victim = select_victim_slot(used_mask);
        if (victim == kNoSlot || victim >= kMaxProbationSlots || (((used_mask >> victim) & 1ull) != 0ull)) {
            ++metrics_.promotions_refused_protected;
            return kNoSlot;
        }
        // Atomic eviction + assignment into the exact chosen victim slot.
        if (slots_[victim].expert != kNoExpert) {
            resident_[slots_[victim].expert] = kNoSlot;
            ++metrics_.evictions;
        }
        resident_[le] = victim;
        slots_[victim] = Slot{le, ++clock_};
        used_mask |= (uint64_t{1} << victim);
        return victim;
    }

    void invalidate_slot(size_t slot) noexcept {
        if (slot >= slots_.size()) return;
        Slot& s = slots_[slot];
        if (s.expert != kNoExpert) {
            if (s.expert < n_local_ && resident_[s.expert] == slot) {
                resident_[s.expert] = kNoSlot;
            }
            s = Slot{};
        }
    }

    // Executes one routed-expert call matching Arcane's exact multi-hit grouping, ascending distinct-expert
    // staging/promotion order, protected-slot mask, optional transfer/cancel rollback, and periodic decay.
    CallExecutionResult execute_call(std::span<const RoutedExpertHit> hits,
                                     const TransferCommitFn& transfer_fn = {},
                                     const std::atomic<bool>* cancel_flag = nullptr) {
        // Validate ALL inputs BEFORE mutating any state (strong exception safety).
        std::array<uint32_t, kMaxLocalExperts> counts{};
        for (const auto& h : hits) {
            if (h.local_expert >= n_local_) {
                throw std::invalid_argument("dsv41_shadow: routed hit local_expert out of range");
            }
            ++counts[h.local_expert];
        }

        CallExecutionResult res{};
        EvictionMetrics d{};
        d.calls = 1;
        d.total_route_hits = hits.size();

        // 1. Observe hits once per distinct expert (DistinctOnce vs RowWeighted) & touch resident probation hits.
        std::array<uint32_t, kMaxLocalExperts> distinct_misses{};
        size_t n_distinct_misses = 0;

        for (uint32_t le = 0; le < n_local_; ++le) {
            const uint32_t c = counts[le];
            if (c == 0) continue;

            const uint32_t add = (cfg_.weight_mode == HitWeightMode::DistinctOnce) ? 1u : c;
            scores_[le] += std::min(add, std::numeric_limits<uint32_t>::max() - scores_[le]);

            if (placements_[le].tier == ExpertTierClass::Tier0Vram) {
                d.tier0_route_hits += c;
                d.tier0_distinct_hits += 1;
                continue;
            }
            const size_t ps = resident_[le];
            if (ps != kNoSlot && ps < kMaxProbationSlots) {
                slots_[ps].last_use = ++clock_;
                res.used_prob_mask |= (uint64_t{1} << ps);
                d.probation_route_hits += c;
                d.probation_distinct_hits += 1;
                continue;
            }

            // Distinct miss (already in exact ascending local_expert order!).
            distinct_misses[n_distinct_misses++] = le;
            d.route_misses += c;
            d.distinct_transfer_misses += 1;
            if (placements_[le].tier == ExpertTierClass::Tier2Nvme) {
                d.tier2_distinct_misses += 1;
                d.tier2_transfer_bytes += placements_[le].expert_bytes;
            } else {
                d.tier1_distinct_misses += 1;
                d.tier1_transfer_bytes += placements_[le].expert_bytes;
            }
        }

        // 2. Stage & promote missing experts in ascending local_expert order with RAII rollback guard!
        {
            PromotionGuard guard(*this);
            for (size_t i = 0; i < n_distinct_misses; ++i) {
                if (cancel_flag && cancel_flag->load(std::memory_order_acquire)) {
                    res.status = CallTransferStatus::Cancelled;
                    // Guard destructor invalidates all slots promoted earlier in this call!
                    finalize_call_metrics_and_decay(d);
                    res.delta = d;
                    return res;
                }
                const uint32_t le = distinct_misses[i];
                if (!should_promote(le)) continue;
                ++d.promotions_attempted;
                const size_t ps = pick_and_assign(le, res.used_prob_mask);
                if (ps == kNoSlot) {
                    ++d.promotions_refused_protected;
                    continue;
                }
                guard.track(ps);
                if (transfer_fn) {
                    const bool ok = transfer_fn(le, ps);
                    if (!ok || (cancel_flag && cancel_flag->load(std::memory_order_acquire))) {
                        res.status = (cancel_flag && cancel_flag->load(std::memory_order_acquire))
                                         ? CallTransferStatus::Cancelled
                                         : CallTransferStatus::TransferFailed;
                        // Guard destructor invalidates ALL slots promoted in this call!
                        finalize_call_metrics_and_decay(d);
                        res.delta = d;
                        return res;
                    }
                }
            }
            guard.commit();
            res.promoted_count = guard.count();
            res.promoted_slots = guard.slots();
            d.promotions_committed += guard.count();
        }

        finalize_call_metrics_and_decay(d);
        res.delta = d;
        return res;
    }

    // Snapshot of resident slot assignments (for proving zero shadow interference with live state).
    std::vector<uint32_t> slot_snapshot() const {
        std::vector<uint32_t> out(slots_.size(), kNoExpert);
        for (size_t i = 0; i < slots_.size(); ++i) out[i] = slots_[i].expert;
        return out;
    }

private:
    struct Slot {
        uint32_t expert = kNoExpert;
        uint64_t last_use = 0;
    };

    void finalize_call_metrics_and_decay(EvictionMetrics& d) noexcept {
        ++step_calls_;
        if (cfg_.half_life_calls > 0 && (step_calls_ % cfg_.half_life_calls) == 0) {
            decay_half();
            d.decays += 1;
        }
        // Evictions and refused_protected were already incremented inside pick_and_assign on metrics_;
        // avoid double-counting those two fields when folding d into metrics_.
        metrics_.calls += d.calls;
        metrics_.total_route_hits += d.total_route_hits;
        metrics_.tier0_route_hits += d.tier0_route_hits;
        metrics_.tier0_distinct_hits += d.tier0_distinct_hits;
        metrics_.probation_route_hits += d.probation_route_hits;
        metrics_.probation_distinct_hits += d.probation_distinct_hits;
        metrics_.route_misses += d.route_misses;
        metrics_.distinct_transfer_misses += d.distinct_transfer_misses;
        metrics_.tier1_distinct_misses += d.tier1_distinct_misses;
        metrics_.tier2_distinct_misses += d.tier2_distinct_misses;
        metrics_.tier1_transfer_bytes += d.tier1_transfer_bytes;
        metrics_.tier2_transfer_bytes += d.tier2_transfer_bytes;
        metrics_.promotions_attempted += d.promotions_attempted;
        metrics_.promotions_committed += d.promotions_committed;
    }

    uint32_t n_local_ = 0;
    ProbationPolicyConfig cfg_{};
    std::vector<ExpertPlacement> placements_;
    std::vector<uint32_t> scores_;
    std::vector<size_t> resident_;
    std::vector<Slot> slots_;
    uint64_t clock_ = 0;
    uint64_t step_calls_ = 0;
    EvictionMetrics metrics_{};
};

// Descriptor for one policy arm inside ShadowEvictionComparator.
struct ShadowArmSpec {
    std::string name;
    ProbationPolicyConfig config{};
};

struct ShadowArmReport {
    std::string name;
    ProbationPolicyConfig config{};
    EvictionMetrics total{};
    std::map<std::string, EvictionMetrics> by_phase;
};

// Strictly opt-in, zero-side-effect multi-rank / multi-layer shadow comparator.
// Replays identical const hit traces across incumbent LRU and candidate frequency-first policies
// (e.g. half-lives {16, 32, 64, 256} x {DistinctOnce, RowWeighted}) with full rank/layer isolation
// and honest per-phase breakdown. Thread-safe for concurrent rank/layer trace observation.
class ShadowEvictionComparator {
public:
    ShadowEvictionComparator() = default;

    bool configure(bool enabled,
                   uint32_t n_ranks,
                   uint32_t n_layers,
                   uint32_t n_local_experts,
                   size_t probation_slots,
                   const std::vector<std::vector<std::vector<ExpertPlacement>>>& placements_by_rank_layer,
                   const std::vector<ShadowArmSpec>& arms) {
        std::lock_guard<std::mutex> lk(mu_);
        enabled_ = false;
        arms_.clear();
        if (!enabled) return false;
        if (n_ranks == 0 || n_layers == 0 || n_local_experts == 0 || n_local_experts > kMaxLocalExperts ||
            probation_slots > kMaxProbationSlots || arms.empty()) {
            throw std::invalid_argument("dsv41_shadow: invalid comparator dimensions");
        }
        if (placements_by_rank_layer.size() != n_ranks) {
            throw std::invalid_argument("dsv41_shadow: placements rank count mismatch");
        }
        for (uint32_t r = 0; r < n_ranks; ++r) {
            if (placements_by_rank_layer[r].size() != n_layers) {
                throw std::invalid_argument("dsv41_shadow: placements layer count mismatch");
            }
            for (uint32_t l = 0; l < n_layers; ++l) {
                if (placements_by_rank_layer[r][l].size() != n_local_experts) {
                    throw std::invalid_argument("dsv41_shadow: placements local expert count mismatch");
                }
            }
        }

        // Preconstruct ALL arms and pools before publishing (strong exception safety).
        std::vector<ArmState> built;
        built.reserve(arms.size());
        for (const auto& spec : arms) {
            ArmState st{};
            st.spec = spec;
            st.pools.reserve(size_t(n_ranks) * size_t(n_layers));
            for (uint32_t r = 0; r < n_ranks; ++r) {
                for (uint32_t l = 0; l < n_layers; ++l) {
                    st.pools.push_back(std::make_unique<ProbationEvictionPool>(
                        n_local_experts, probation_slots, placements_by_rank_layer[r][l], spec.config));
                }
            }
            built.push_back(std::move(st));
        }

        n_ranks_ = n_ranks;
        n_layers_ = n_layers;
        arms_ = std::move(built);
        enabled_ = true;
        return true;
    }

    // Convenience uniform-placement overload for single-layer or symmetric multi-(rank,layer) sweeps.
    bool configure_uniform(bool enabled,
                           uint32_t n_ranks,
                           uint32_t n_layers,
                           uint32_t n_local_experts,
                           size_t probation_slots,
                           const std::vector<ExpertPlacement>& uniform_placements,
                           const std::vector<ShadowArmSpec>& arms) {
        std::vector<std::vector<std::vector<ExpertPlacement>>> grid(
            n_ranks, std::vector<std::vector<ExpertPlacement>>(n_layers, uniform_placements));
        return configure(enabled, n_ranks, n_layers, n_local_experts, probation_slots, grid, arms);
    }

    bool enabled() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return enabled_;
    }

    // Strictly read-only observation of a routed-expert call on (rank, layer) under `phase_label`.
    // Zero side effects on any live production pool or caller buffers.
    void observe_call(uint32_t rank,
                      uint32_t layer,
                      std::span<const RoutedExpertHit> hits,
                      const std::string& phase_label = "default") {
        std::lock_guard<std::mutex> lk(mu_);
        if (!enabled_) return;
        if (rank >= n_ranks_ || layer >= n_layers_) {
            throw std::out_of_range("dsv41_shadow: rank or layer out of range");
        }
        const size_t idx = size_t(rank) * size_t(n_layers_) + size_t(layer);
        for (auto& arm : arms_) {
            const auto res = arm.pools[idx]->execute_call(hits);
            arm.by_phase[phase_label].add(res.delta);
        }
    }

    std::vector<ShadowArmReport> reports() const {
        std::lock_guard<std::mutex> lk(mu_);
        std::vector<ShadowArmReport> out;
        out.reserve(arms_.size());
        for (const auto& arm : arms_) {
            ShadowArmReport rep{};
            rep.name = arm.spec.name;
            rep.config = arm.spec.config;
            for (const auto& p : arm.pools) {
                rep.total.add(p->metrics());
            }
            rep.by_phase = arm.by_phase;
            out.push_back(std::move(rep));
        }
        return out;
    }

    // Direct read-only inspection of one arm's (rank, layer) pool for rank/layer isolation verification.
    std::vector<uint32_t> arm_slot_snapshot(size_t arm_index, uint32_t rank, uint32_t layer) const {
        std::lock_guard<std::mutex> lk(mu_);
        if (arm_index >= arms_.size() || rank >= n_ranks_ || layer >= n_layers_) {
            throw std::out_of_range("dsv41_shadow: snapshot index out of range");
        }
        return arms_[arm_index].pools[size_t(rank) * size_t(n_layers_) + size_t(layer)]->slot_snapshot();
    }

private:
    struct ArmState {
        ShadowArmSpec spec{};
        std::vector<std::unique_ptr<ProbationEvictionPool>> pools;
        std::map<std::string, EvictionMetrics> by_phase;
    };

    mutable std::mutex mu_;
    bool enabled_ = false;
    uint32_t n_ranks_ = 0;
    uint32_t n_layers_ = 0;
    std::vector<ArmState> arms_;
};

// Standard #643 shadow comparison sweep matrix: incumbent LRU + FreqFirst across
// half-lives {16, 32, 64, 256} x {DistinctOnce, RowWeighted}.
inline std::vector<ShadowArmSpec> make_standard_643_sweep_arms() {
    std::vector<ShadowArmSpec> arms;
    arms.push_back({"incumbent_lru_row_hl256",
                    {EvictionPolicy::IncumbentLru, HitWeightMode::RowWeighted, 256u, 1u, true}});
    arms.push_back({"lru_protected_distinct_hl256",
                    {EvictionPolicy::IncumbentLru, HitWeightMode::DistinctOnce, 256u, 1u, false}});
    for (uint32_t hl : {16u, 32u, 64u, 256u}) {
        arms.push_back({"freq_distinct_hl" + std::to_string(hl),
                        {EvictionPolicy::FreqFirstLruTie, HitWeightMode::DistinctOnce, hl, 1u, false}});
        arms.push_back({"freq_row_hl" + std::to_string(hl),
                        {EvictionPolicy::FreqFirstLruTie, HitWeightMode::RowWeighted, hl, 1u, false}});
    }
    return arms;
}

} // namespace b70::dsv41_shadow
