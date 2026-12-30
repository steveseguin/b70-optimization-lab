#pragma once
// runtime/dsv41_shadow_eviction.hpp — Strictly opt-in (default-OFF), pure C++20 CPU-only shadow
// comparator & frequency-aware probation eviction policy for DeepSeek-V4.1 offloaded experts (#643).
// Zero SYCL/GPU dependencies, zero POSIX-only headers, zero process-env lookups (header kernel-gate
// pure), zero changes to production LRU defaults or deepseek41_graph.hpp.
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
//   - Strict post-rollback per-call delta capture (`after_snapshot - before_snapshot`) via outer RAII
//     scope guard guaranteeing `sum(phase_deltas) == cumulative` identically across ALL metric fields
//     on every path (Ok, TransferFailed, Cancelled, throw, and sequence-reset boundaries);
//   - Warm Tier-0/1/2 placement & resident probation seeding API + production sequence reset-halves
//     boundary handling (probation slots remain resident while scores halve, matching begin_reset());
//   - Zero-side-effect ShadowEvictionComparator replaying identical per-(rank, layer) hit traces across
//     incumbent LRU vs frequency-first policies, half-lives {16, 32, 64, 256}, and hit weightings,
//     reporting DISTINCT transfer misses and Tier-2 bytes separately from route-hit counts alongside
//     honest per-phase metrics.

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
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

// Pure opt-in configuration parser (header kernel-gate pure: caller supplies raw strings).
// NEVER enables shadow eviction unless raw_flag is 1/true/on (case-insensitive).
inline ShadowEvictionEnvConfig parse_dsv41_shadow_eviction_config(
    const char* raw_on,
    const char* raw_half_life = nullptr,
    const char* raw_weight = nullptr) {
    ShadowEvictionEnvConfig res{};
    if (!raw_on || !*raw_on) return res;

    std::string flag(raw_on);
    for (char& c : flag) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    res.raw_flag = flag;
    if (flag == "0" || flag == "false" || flag == "off") return res;
    if (flag != "1" && flag != "true" && flag != "on") {
        res.invalid_flag = true;
        return res;
    }

    if (raw_half_life && *raw_half_life) {
        const std::string_view sv(raw_half_life);
        uint32_t parsed = 0;
        const auto [ptr, ec] = std::from_chars(sv.data(), sv.data() + sv.size(), parsed);
        if (ec == std::errc{} && ptr == sv.data() + sv.size() && parsed > 0u) {
            res.half_life_calls = parsed;
        } else {
            res.invalid_half_life = true;
            res.raw_half_life = raw_half_life;
            return res;
        }
    }

    if (raw_weight && *raw_weight) {
        std::string w(raw_weight);
        for (char& c : w) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        if (w == "distinct" || w == "distinct_once") {
            res.weight_mode = HitWeightMode::DistinctOnce;
        } else if (w == "row" || w == "row_weighted") {
            res.weight_mode = HitWeightMode::RowWeighted;
        } else {
            res.invalid_weight = true;
            res.raw_weight = raw_weight;
            return res;
        }
    }

    res.enabled = true;
    return res;
}

// Convenience alias accepting raw string values (zero process-environment lookups in header).
inline ShadowEvictionEnvConfig parse_dsv41_shadow_eviction_env(
    const char* raw_on,
    const char* raw_half_life = nullptr,
    const char* raw_weight = nullptr) {
    return parse_dsv41_shadow_eviction_config(raw_on, raw_half_life, raw_weight);
}

// Warm Tier-0/1/2 placement specification for seeding incumbent hotness profiles before replay.
// Mirrors DeepSeek-V4.1 warm placement (dsv41_offload_hotness + plan_tiers):
//   - Pinned Tier-0 experts are placed into Tier0Vram first, followed by highest warm_scores
//     (tie-breaking by ascending local_expert, matching dsv41_offload_hotness) up to tier0_slots;
//   - Pinned Tier-1 experts are placed into Tier1Ram next, followed by highest remaining
//     warm_scores up to tier1_slots;
//   - All remaining experts are placed into Tier2Nvme.
struct WarmTierPlacementSpec {
    uint32_t n_local_experts = 0;
    uint64_t expert_bytes = 0;
    std::vector<uint64_t> per_expert_bytes; // optional; if non-empty, size must equal n_local_experts
    uint32_t tier0_slots = 0;
    uint32_t tier1_slots = 0;
    std::vector<uint32_t> warm_scores;      // optional; if non-empty, size must equal n_local_experts
    std::vector<uint32_t> pinned_tier0_experts;
    std::vector<uint32_t> pinned_tier1_experts;
};

inline std::vector<ExpertPlacement> build_warm_tier_placements(const WarmTierPlacementSpec& spec) {
    if (spec.n_local_experts == 0 || spec.n_local_experts > kMaxLocalExperts) {
        throw std::invalid_argument("dsv41_shadow: warm spec n_local_experts must be 1..512");
    }
    if (!spec.per_expert_bytes.empty() && spec.per_expert_bytes.size() != spec.n_local_experts) {
        throw std::invalid_argument("dsv41_shadow: warm spec per_expert_bytes size mismatch");
    }
    if (!spec.warm_scores.empty() && spec.warm_scores.size() != spec.n_local_experts) {
        throw std::invalid_argument("dsv41_shadow: warm spec warm_scores size mismatch");
    }
    if (spec.pinned_tier0_experts.size() > spec.tier0_slots) {
        throw std::invalid_argument("dsv41_shadow: pinned_tier0_experts exceeds tier0_slots");
    }
    if (spec.pinned_tier1_experts.size() > spec.tier1_slots) {
        throw std::invalid_argument("dsv41_shadow: pinned_tier1_experts exceeds tier1_slots");
    }

    std::vector<ExpertPlacement> out(spec.n_local_experts);
    for (uint32_t le = 0; le < spec.n_local_experts; ++le) {
        out[le].tier = ExpertTierClass::Tier2Nvme;
        out[le].expert_bytes = spec.per_expert_bytes.empty() ? spec.expert_bytes : spec.per_expert_bytes[le];
    }

    std::array<uint8_t, kMaxLocalExperts> assigned{}; // 0=unassigned, 1=Tier0, 2=Tier1
    uint32_t used_t0 = 0;
    uint32_t used_t1 = 0;

    for (uint32_t le : spec.pinned_tier0_experts) {
        if (le >= spec.n_local_experts) {
            throw std::invalid_argument("dsv41_shadow: pinned_tier0 expert out of range");
        }
        if (assigned[le] != 0) {
            throw std::invalid_argument("dsv41_shadow: duplicate pinned_tier0 expert");
        }
        assigned[le] = 1;
        out[le].tier = ExpertTierClass::Tier0Vram;
        ++used_t0;
    }

    for (uint32_t le : spec.pinned_tier1_experts) {
        if (le >= spec.n_local_experts) {
            throw std::invalid_argument("dsv41_shadow: pinned_tier1 expert out of range");
        }
        if (assigned[le] != 0) {
            throw std::invalid_argument("dsv41_shadow: pinned_tier1 expert conflicts or duplicates");
        }
        assigned[le] = 2;
        out[le].tier = ExpertTierClass::Tier1Ram;
        ++used_t1;
    }

    std::vector<uint32_t> order(spec.n_local_experts);
    std::iota(order.begin(), order.end(), 0u);
    std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
        const uint32_t sa = spec.warm_scores.empty() ? 0u : spec.warm_scores[a];
        const uint32_t sb = spec.warm_scores.empty() ? 0u : spec.warm_scores[b];
        if (sa != sb) return sa > sb;
        return a < b;
    });

    for (uint32_t le : order) {
        if (assigned[le] != 0) continue;
        if (used_t0 < spec.tier0_slots) {
            assigned[le] = 1;
            out[le].tier = ExpertTierClass::Tier0Vram;
            ++used_t0;
        } else if (used_t1 < spec.tier1_slots) {
            assigned[le] = 2;
            out[le].tier = ExpertTierClass::Tier1Ram;
            ++used_t1;
        }
    }

    return out;
}

struct WarmResidentEntry {
    uint32_t local_expert = kNoExpert;
    uint32_t initial_score = 0; // if > 0, overrides scores_[local_expert] after initial_scores
};

// Complete warm initial state seed for a ProbationEvictionPool (applied before replay, zero metric skew).
struct WarmPoolSeed {
    // Optional replacement Tier0/Tier1/Tier2 placements (empty = keep existing placements).
    std::vector<ExpertPlacement> placements;
    // Optional initial decayed LFU scores per local expert (empty = zero all scores).
    std::vector<uint32_t> initial_scores;
    // Optional warm resident probation experts in oldest-to-newest LRU order
    // (each must be non-Tier0Vram, distinct, < n_local; count <= probation_slots).
    std::vector<WarmResidentEntry> resident_probation;
};

struct ProbationPolicyConfig {
    EvictionPolicy policy = EvictionPolicy::IncumbentLru;
    HitWeightMode weight_mode = HitWeightMode::RowWeighted;
    uint32_t half_life_calls = 256; // decay_half() every half_life_calls calls (0 = no periodic decay)
    uint32_t promote_threshold = 1; // matches Wave-23J B70_MOE_DEC_PROMOTE default = 1
    // When true under IncumbentLru, matches current pick_dsv41_promotion exact behavior (refuses if global
    // LRU slot is protected rather than scanning for another unprotected slot). FreqFirstLruTie ALWAYS
    // filters protected slots before picking the lowest-frequency unprotected victim.
    bool strict_incumbent_victim_mask = false;
    // Mirrors DeepSeek41::begin_reset(): halve all decayed hit scores at sequence reset boundaries
    // while keeping probation slots resident. Set false only for A/B comparison arms.
    bool halve_on_sequence_reset = true;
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
    uint64_t attempted_bytes = 0;          // Promotion transfer bytes attempted
    uint64_t completed_bytes = 0;          // Promotion transfer bytes whose copy succeeded
    uint64_t promotions_attempted = 0;
    uint64_t promotions_committed = 0;
    uint64_t promotions_refused_protected = 0;
    uint64_t promotions_rolled_back = 0;
    uint64_t transfer_throws = 0;          // Exceptions thrown by TransferCommitFn
    uint64_t evictions = 0;
    uint64_t decays = 0;
    uint64_t sequence_resets = 0;          // Explicit sequence reset-half boundaries applied

    bool operator==(const EvictionMetrics&) const noexcept = default;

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
        attempted_bytes += o.attempted_bytes;
        completed_bytes += o.completed_bytes;
        promotions_attempted += o.promotions_attempted;
        promotions_committed += o.promotions_committed;
        promotions_refused_protected += o.promotions_refused_protected;
        promotions_rolled_back += o.promotions_rolled_back;
        transfer_throws += o.transfer_throws;
        evictions += o.evictions;
        decays += o.decays;
        sequence_resets += o.sequence_resets;
    }

    EvictionMetrics sub(const EvictionMetrics& o) const noexcept {
        EvictionMetrics r{};
        r.calls = calls - o.calls;
        r.total_route_hits = total_route_hits - o.total_route_hits;
        r.tier0_route_hits = tier0_route_hits - o.tier0_route_hits;
        r.tier0_distinct_hits = tier0_distinct_hits - o.tier0_distinct_hits;
        r.probation_route_hits = probation_route_hits - o.probation_route_hits;
        r.probation_distinct_hits = probation_distinct_hits - o.probation_distinct_hits;
        r.route_misses = route_misses - o.route_misses;
        r.distinct_transfer_misses = distinct_transfer_misses - o.distinct_transfer_misses;
        r.tier1_distinct_misses = tier1_distinct_misses - o.tier1_distinct_misses;
        r.tier2_distinct_misses = tier2_distinct_misses - o.tier2_distinct_misses;
        r.tier1_transfer_bytes = tier1_transfer_bytes - o.tier1_transfer_bytes;
        r.tier2_transfer_bytes = tier2_transfer_bytes - o.tier2_transfer_bytes;
        r.attempted_bytes = attempted_bytes - o.attempted_bytes;
        r.completed_bytes = completed_bytes - o.completed_bytes;
        r.promotions_attempted = promotions_attempted - o.promotions_attempted;
        r.promotions_committed = promotions_committed - o.promotions_committed;
        r.promotions_refused_protected = promotions_refused_protected - o.promotions_refused_protected;
        r.promotions_rolled_back = promotions_rolled_back - o.promotions_rolled_back;
        r.transfer_throws = transfer_throws - o.transfer_throws;
        r.evictions = evictions - o.evictions;
        r.decays = decays - o.decays;
        r.sequence_resets = sequence_resets - o.sequence_resets;
        return r;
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
// exception-safe RAII rollback on DMA failure or cancellation, warm placement/residency seeding,
// production sequence reset-halves support, and exact post-rollback delta reconciliation.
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
        ~PromotionGuard() noexcept {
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
    const EvictionMetrics& last_call_delta() const noexcept { return last_call_delta_; }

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

    // Validates a WarmPoolSeed without mutating any pool state (strong exception safety).
    void validate_warm_seed(const WarmPoolSeed& seed) const {
        if (!seed.placements.empty() && seed.placements.size() != n_local_) {
            throw std::invalid_argument("dsv41_shadow: warm seed placements size mismatch");
        }
        if (!seed.initial_scores.empty() && seed.initial_scores.size() != n_local_) {
            throw std::invalid_argument("dsv41_shadow: warm seed initial_scores size mismatch");
        }
        if (seed.resident_probation.size() > slots_.size()) {
            throw std::invalid_argument("dsv41_shadow: warm seed resident_probation exceeds probation_slots");
        }
        const std::vector<ExpertPlacement>& eff_placements =
            seed.placements.empty() ? placements_ : seed.placements;
        std::array<bool, kMaxLocalExperts> seen{};
        for (const auto& entry : seed.resident_probation) {
            if (entry.local_expert >= n_local_) {
                throw std::invalid_argument("dsv41_shadow: warm seed resident expert out of range");
            }
            if (eff_placements[entry.local_expert].tier == ExpertTierClass::Tier0Vram) {
                throw std::invalid_argument("dsv41_shadow: Tier0Vram expert cannot be seeded into probation");
            }
            if (seen[entry.local_expert]) {
                throw std::invalid_argument("dsv41_shadow: duplicate expert in warm resident_probation");
            }
            seen[entry.local_expert] = true;
        }
    }

    // Seeds warm Tier 0/1/2 placements, initial warm scores, and/or pre-resident probation experts
    // in oldest-to-newest LRU order before replay. Does not mutate cumulative metrics (zero skew).
    void seed_warm_state(const WarmPoolSeed& seed) {
        validate_warm_seed(seed);

        if (!seed.placements.empty()) {
            placements_ = seed.placements;
        }
        std::fill(resident_.begin(), resident_.end(), kNoSlot);
        std::fill(slots_.begin(), slots_.end(), Slot{});
        if (!seed.initial_scores.empty()) {
            scores_ = seed.initial_scores;
        } else {
            std::fill(scores_.begin(), scores_.end(), 0u);
        }

        for (size_t s = 0; s < seed.resident_probation.size(); ++s) {
            const auto& entry = seed.resident_probation[s];
            resident_[entry.local_expert] = s;
            slots_[s] = Slot{entry.local_expert, ++clock_};
            if (entry.initial_score > 0u) {
                scores_[entry.local_expert] = entry.initial_score;
            }
        }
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

    // Production sequence reset-half boundary (mirrors DeepSeek41::begin_reset()):
    // Probation slots remain resident across sequences; all decayed hit scores halve (when
    // cfg_.halve_on_sequence_reset is true) so the next sequence/half adapts promptly.
    // Returns the exact post-reset metrics delta computed from (after - before).
    EvictionMetrics sequence_reset_half() noexcept {
        const EvictionMetrics before = metrics_;
        if (cfg_.halve_on_sequence_reset) {
            decay_half();
        }
        ++metrics_.sequence_resets;
        last_call_delta_ = metrics_.sub(before);
        return last_call_delta_;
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
    // Per-call delta (in res.delta, *out_delta, and last_call_delta()) is strictly computed from
    // (after_snapshot - before_snapshot) AFTER all cleanup, rollback, and decay complete — including
    // when transfer_fn fails, cancels, or throws an exception.
    CallExecutionResult execute_call(std::span<const RoutedExpertHit> hits,
                                     const TransferCommitFn& transfer_fn = {},
                                     const std::atomic<bool>* cancel_flag = nullptr,
                                     EvictionMetrics* out_delta = nullptr) {
        // Validate ALL inputs BEFORE mutating any state (strong exception safety).
        std::array<uint32_t, kMaxLocalExperts> counts{};
        for (const auto& h : hits) {
            if (h.local_expert >= n_local_) {
                throw std::invalid_argument("dsv41_shadow: routed hit local_expert out of range");
            }
            ++counts[h.local_expert];
        }

        CallExecutionResult res{};
        const EvictionMetrics before = metrics_;

        // Outer scope guard runs AFTER PromotionGuard rollback on EVERY exit path (Ok, TransferFailed,
        // Cancelled, and exception unwind), ensuring 100% exact delta-to-cumulative reconciliation.
        struct CallFinalizeGuard {
            ProbationEvictionPool* pool = nullptr;
            EvictionMetrics before_snap{};
            EvictionMetrics* res_delta = nullptr;
            EvictionMetrics* ext_delta = nullptr;

            ~CallFinalizeGuard() noexcept {
                if (!pool) return;
                ++pool->step_calls_;
                if (pool->cfg_.half_life_calls > 0u &&
                    (pool->step_calls_ % pool->cfg_.half_life_calls) == 0u) {
                    pool->decay_half();
                }
                const EvictionMetrics delta = pool->metrics_.sub(before_snap);
                pool->last_call_delta_ = delta;
                if (res_delta) *res_delta = delta;
                if (ext_delta) *ext_delta = delta;
            }
        };

        {
            CallFinalizeGuard finalize_guard{this, before, &res.delta, out_delta};

            metrics_.calls += 1u;
            metrics_.total_route_hits += hits.size();

            // 1. Observe hits once per distinct expert (DistinctOnce vs RowWeighted) & touch resident probation hits.
            std::array<uint32_t, kMaxLocalExperts> distinct_misses{};
            size_t n_distinct_misses = 0;

            for (uint32_t le = 0; le < n_local_; ++le) {
                const uint32_t c = counts[le];
                if (c == 0) continue;

                const uint32_t add = (cfg_.weight_mode == HitWeightMode::DistinctOnce) ? 1u : c;
                scores_[le] += std::min(add, std::numeric_limits<uint32_t>::max() - scores_[le]);

                if (placements_[le].tier == ExpertTierClass::Tier0Vram) {
                    metrics_.tier0_route_hits += c;
                    metrics_.tier0_distinct_hits += 1u;
                    continue;
                }
                const size_t ps = resident_[le];
                if (ps != kNoSlot && ps < kMaxProbationSlots) {
                    slots_[ps].last_use = ++clock_;
                    res.used_prob_mask |= (uint64_t{1} << ps);
                    metrics_.probation_route_hits += c;
                    metrics_.probation_distinct_hits += 1u;
                    continue;
                }

                // Distinct miss (already in exact ascending local_expert order!).
                distinct_misses[n_distinct_misses++] = le;
                metrics_.route_misses += c;
                metrics_.distinct_transfer_misses += 1u;
                if (placements_[le].tier == ExpertTierClass::Tier2Nvme) {
                    metrics_.tier2_distinct_misses += 1u;
                    metrics_.tier2_transfer_bytes += placements_[le].expert_bytes;
                } else {
                    metrics_.tier1_distinct_misses += 1u;
                    metrics_.tier1_transfer_bytes += placements_[le].expert_bytes;
                }
            }

            // 2. Stage & promote missing experts in ascending local_expert order with RAII rollback guard!
            {
                PromotionGuard guard(*this);
                for (size_t i = 0; i < n_distinct_misses; ++i) {
                    if (cancel_flag && cancel_flag->load(std::memory_order_acquire)) {
                        res.status = CallTransferStatus::Cancelled;
                        break;
                    }
                    const uint32_t le = distinct_misses[i];
                    if (!should_promote(le)) continue;
                    ++metrics_.promotions_attempted;
                    const size_t ps = pick_and_assign(le, res.used_prob_mask);
                    if (ps == kNoSlot) {
                        continue;
                    }
                    guard.track(ps);
                    const uint64_t expert_bytes = placements_[le].expert_bytes;
                    metrics_.attempted_bytes += expert_bytes;
                    if (transfer_fn) {
                        bool ok = false;
                        try {
                            ok = transfer_fn(le, ps);
                        } catch (...) {
                            ++metrics_.transfer_throws;
                            throw;
                        }
                        if (ok) {
                            metrics_.completed_bytes += expert_bytes;
                        }
                        const bool cancelled =
                            cancel_flag && cancel_flag->load(std::memory_order_acquire);
                        if (!ok || cancelled) {
                            res.status = cancelled ? CallTransferStatus::Cancelled
                                                   : CallTransferStatus::TransferFailed;
                            break;
                        }
                    } else {
                        metrics_.completed_bytes += expert_bytes;
                    }
                }
                if (res.status == CallTransferStatus::Ok) {
                    guard.commit();
                    res.promoted_count = guard.count();
                    res.promoted_slots = guard.slots();
                    metrics_.promotions_committed += guard.count();
                }
            } // PromotionGuard rolls back uncommitted slots & updates promotions_rolled_back here.
        } // CallFinalizeGuard runs decay (if due) & captures exact (after - before) delta here.

        return res;
    }

    // Read-only snapshots for verifying zero shadow interference, warm seeding, and reset-halves.
    std::vector<uint32_t> slot_snapshot() const {
        std::vector<uint32_t> out(slots_.size(), kNoExpert);
        for (size_t i = 0; i < slots_.size(); ++i) out[i] = slots_[i].expert;
        return out;
    }

    std::vector<uint32_t> score_snapshot() const {
        return scores_;
    }

    std::vector<ExpertTierClass> tier_snapshot() const {
        std::vector<ExpertTierClass> out(n_local_);
        for (uint32_t i = 0; i < n_local_; ++i) out[i] = placements_[i].tier;
        return out;
    }

private:
    struct Slot {
        uint32_t expert = kNoExpert;
        uint64_t last_use = 0;
    };

    uint32_t n_local_ = 0;
    ProbationPolicyConfig cfg_{};
    std::vector<ExpertPlacement> placements_;
    std::vector<uint32_t> scores_;
    std::vector<size_t> resident_;
    std::vector<Slot> slots_;
    uint64_t clock_ = 0;
    uint64_t step_calls_ = 0;
    EvictionMetrics metrics_{};
    EvictionMetrics last_call_delta_{};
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

    EvictionMetrics sum_phases() const noexcept {
        EvictionMetrics sum{};
        for (const auto& [_, m] : by_phase) {
            sum.add(m);
        }
        return sum;
    }

    bool phases_reconcile() const noexcept {
        return sum_phases() == total;
    }
};

// Strictly opt-in, zero-side-effect multi-rank / multi-layer shadow comparator.
// Replays identical const hit traces across incumbent LRU and candidate frequency-first policies
// (e.g. half-lives {16, 32, 64, 256} x {DistinctOnce, RowWeighted}) with full rank/layer isolation,
// warm Tier-0/1/2 placement & probation seeding, production sequence reset-halves boundaries, and
// honest per-phase breakdown reconciling 100% identically with cumulative totals.
// Thread-safe for concurrent rank/layer trace observation.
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

    // Seeds warm Tier placement, scores, and/or resident probation experts on one (rank, layer) lane
    // identically across all arms (strong exception safety: validates all arms before mutating).
    bool seed_warm_state(uint32_t rank, uint32_t layer, const WarmPoolSeed& seed) {
        std::lock_guard<std::mutex> lk(mu_);
        if (!enabled_) return false;
        if (rank >= n_ranks_ || layer >= n_layers_) {
            throw std::out_of_range("dsv41_shadow: rank or layer out of range");
        }
        const size_t idx = size_t(rank) * size_t(n_layers_) + size_t(layer);
        for (const auto& arm : arms_) {
            arm.pools[idx]->validate_warm_seed(seed);
        }
        for (auto& arm : arms_) {
            arm.pools[idx]->seed_warm_state(seed);
        }
        return true;
    }

    // Seeds identical warm state across ALL (rank, layer) lanes of ALL arms.
    bool seed_warm_state_uniform(const WarmPoolSeed& seed) {
        std::lock_guard<std::mutex> lk(mu_);
        if (!enabled_) return false;
        for (const auto& arm : arms_) {
            for (const auto& p : arm.pools) {
                p->validate_warm_seed(seed);
            }
        }
        for (auto& arm : arms_) {
            for (auto& p : arm.pools) {
                p->seed_warm_state(seed);
            }
        }
        return true;
    }

    // Convenience helper: builds warm Tier-0/1/2 placements from `spec` and seeds one (rank, layer) lane
    // (optionally also seeding `spec.warm_scores` and warm resident probation entries).
    bool seed_warm_tiers(uint32_t rank,
                         uint32_t layer,
                         const WarmTierPlacementSpec& spec,
                         bool seed_scores = false,
                         const std::vector<WarmResidentEntry>& resident_probation = {}) {
        WarmPoolSeed seed{};
        seed.placements = build_warm_tier_placements(spec);
        if (seed_scores) seed.initial_scores = spec.warm_scores;
        seed.resident_probation = resident_probation;
        return seed_warm_state(rank, layer, seed);
    }

    // Convenience helper: builds warm Tier-0/1/2 placements from `spec` and seeds all (rank, layer) lanes.
    bool seed_warm_tiers_uniform(const WarmTierPlacementSpec& spec,
                                 bool seed_scores = false,
                                 const std::vector<WarmResidentEntry>& resident_probation = {}) {
        WarmPoolSeed seed{};
        seed.placements = build_warm_tier_placements(spec);
        if (seed_scores) seed.initial_scores = spec.warm_scores;
        seed.resident_probation = resident_probation;
        return seed_warm_state_uniform(seed);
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

    // Production sequence reset-half boundary across ALL (rank, layer) lanes (mirrors DeepSeek41::begin_reset()):
    // Probation slots remain resident; all hit scores halve on arms with halve_on_sequence_reset=true.
    // Exact post-reset deltas are folded into `by_phase[phase_label]` so sum(by_phase) == total always holds.
    void observe_sequence_reset(const std::string& phase_label = "sequence_reset") {
        std::lock_guard<std::mutex> lk(mu_);
        if (!enabled_) return;
        for (auto& arm : arms_) {
            for (auto& p : arm.pools) {
                arm.by_phase[phase_label].add(p->sequence_reset_half());
            }
        }
    }

    // Single-(rank, layer) sequence reset-half boundary preserving full rank/layer isolation.
    void observe_sequence_reset_lane(uint32_t rank,
                                     uint32_t layer,
                                     const std::string& phase_label = "sequence_reset") {
        std::lock_guard<std::mutex> lk(mu_);
        if (!enabled_) return;
        if (rank >= n_ranks_ || layer >= n_layers_) {
            throw std::out_of_range("dsv41_shadow: rank or layer out of range");
        }
        const size_t idx = size_t(rank) * size_t(n_layers_) + size_t(layer);
        for (auto& arm : arms_) {
            arm.by_phase[phase_label].add(arm.pools[idx]->sequence_reset_half());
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

    // Direct read-only inspection of one arm's (rank, layer) pool for rank/layer isolation,
    // warm seeding, and sequence reset-half verification.
    std::vector<uint32_t> arm_slot_snapshot(size_t arm_index, uint32_t rank, uint32_t layer) const {
        std::lock_guard<std::mutex> lk(mu_);
        if (arm_index >= arms_.size() || rank >= n_ranks_ || layer >= n_layers_) {
            throw std::out_of_range("dsv41_shadow: snapshot index out of range");
        }
        return arms_[arm_index].pools[size_t(rank) * size_t(n_layers_) + size_t(layer)]->slot_snapshot();
    }

    std::vector<uint32_t> arm_score_snapshot(size_t arm_index, uint32_t rank, uint32_t layer) const {
        std::lock_guard<std::mutex> lk(mu_);
        if (arm_index >= arms_.size() || rank >= n_ranks_ || layer >= n_layers_) {
            throw std::out_of_range("dsv41_shadow: snapshot index out of range");
        }
        return arms_[arm_index].pools[size_t(rank) * size_t(n_layers_) + size_t(layer)]->score_snapshot();
    }

    std::vector<ExpertTierClass> arm_tier_snapshot(size_t arm_index, uint32_t rank, uint32_t layer) const {
        std::lock_guard<std::mutex> lk(mu_);
        if (arm_index >= arms_.size() || rank >= n_ranks_ || layer >= n_layers_) {
            throw std::out_of_range("dsv41_shadow: snapshot index out of range");
        }
        return arms_[arm_index].pools[size_t(rank) * size_t(n_layers_) + size_t(layer)]->tier_snapshot();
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
                    {EvictionPolicy::IncumbentLru, HitWeightMode::RowWeighted, 256u, 1u, true, true}});
    arms.push_back({"lru_protected_distinct_hl256",
                    {EvictionPolicy::IncumbentLru, HitWeightMode::DistinctOnce, 256u, 1u, false, true}});
    for (uint32_t hl : {16u, 32u, 64u, 256u}) {
        arms.push_back({"freq_distinct_hl" + std::to_string(hl),
                        {EvictionPolicy::FreqFirstLruTie, HitWeightMode::DistinctOnce, hl, 1u, false, true}});
        arms.push_back({"freq_row_hl" + std::to_string(hl),
                        {EvictionPolicy::FreqFirstLruTie, HitWeightMode::RowWeighted, hl, 1u, false, true}});
    }
    return arms;
}

} // namespace b70::dsv41_shadow
