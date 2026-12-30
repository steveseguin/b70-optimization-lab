// Issue #643: DeepSeek-V4.1 shadow frequency-aware probation eviction & safety CPU stress gate
// (arcane/include/runtime/dsv41_shadow_eviction.hpp).
// Pure C++20 host test — zero SYCL, zero GPU, zero model file, zero production LRU edits.
//
//   g++ -std=c++20 -O2 -g -Wall -Wextra -Werror -pthread -fsanitize=address,undefined
//       -fno-sanitize-recover=all -Iarcane/include -Iarcane/include/runtime
//       arcane/tests/test_dsv41_shadow_eviction_643_cpu.cpp -o /tmp/test_dsv41_shadow_eviction_643_cpu
//   /tmp/test_dsv41_shadow_eviction_643_cpu

#include "runtime/dsv41_shadow_eviction.hpp"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace b70::dsv41_shadow;

std::atomic<int> g_checks{0};
std::atomic<int> g_failures{0};

#define CHECK(expr)                                                           \
    do {                                                                      \
        g_checks.fetch_add(1, std::memory_order_relaxed);                     \
        if (!(expr)) {                                                        \
            g_failures.fetch_add(1, std::memory_order_relaxed);               \
            std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #expr);      \
        }                                                                     \
    } while (0)

void set_env_var(const char* name, const char* value) {
#ifdef _WIN32
    _putenv_s(name, value ? value : "");
#else
    if (value && *value) ::setenv(name, value, 1);
    else ::unsetenv(name);
#endif
}

ShadowEvictionEnvConfig read_shadow_env_from_process() {
    return parse_dsv41_shadow_eviction_config(std::getenv("B70_DSV41_SHADOW_EVICT"),
                                              std::getenv("B70_DSV41_SHADOW_HALF_LIFE"),
                                              std::getenv("B70_DSV41_SHADOW_WEIGHT"));
}

// Field-by-field reconciliation check across ALL 22 EvictionMetrics counters.
void check_metrics_exact_equal(const EvictionMetrics& a, const EvictionMetrics& b) {
    CHECK(a == b);
    CHECK(a.calls == b.calls);
    CHECK(a.total_route_hits == b.total_route_hits);
    CHECK(a.tier0_route_hits == b.tier0_route_hits);
    CHECK(a.tier0_distinct_hits == b.tier0_distinct_hits);
    CHECK(a.probation_route_hits == b.probation_route_hits);
    CHECK(a.probation_distinct_hits == b.probation_distinct_hits);
    CHECK(a.route_misses == b.route_misses);
    CHECK(a.distinct_transfer_misses == b.distinct_transfer_misses);
    CHECK(a.tier1_distinct_misses == b.tier1_distinct_misses);
    CHECK(a.tier2_distinct_misses == b.tier2_distinct_misses);
    CHECK(a.tier1_transfer_bytes == b.tier1_transfer_bytes);
    CHECK(a.tier2_transfer_bytes == b.tier2_transfer_bytes);
    CHECK(a.attempted_bytes == b.attempted_bytes);
    CHECK(a.completed_bytes == b.completed_bytes);
    CHECK(a.promotions_attempted == b.promotions_attempted);
    CHECK(a.promotions_committed == b.promotions_committed);
    CHECK(a.promotions_refused_protected == b.promotions_refused_protected);
    CHECK(a.promotions_rolled_back == b.promotions_rolled_back);
    CHECK(a.transfer_throws == b.transfer_throws);
    CHECK(a.evictions == b.evictions);
    CHECK(a.decays == b.decays);
    CHECK(a.sequence_resets == b.sequence_resets);
}

std::vector<ExpertPlacement> make_placements(uint32_t n_local,
                                             uint32_t n_tier0 = 0,
                                             uint32_t tier2_start = 64,
                                             uint64_t bytes_per_expert = 4096u * 1024u) {
    std::vector<ExpertPlacement> p(n_local);
    for (uint32_t i = 0; i < n_local; ++i) {
        p[i].expert_bytes = bytes_per_expert;
        if (i < n_tier0) p[i].tier = ExpertTierClass::Tier0Vram;
        else if (i >= tier2_start) p[i].tier = ExpertTierClass::Tier2Nvme;
        else p[i].tier = ExpertTierClass::Tier1Ram;
    }
    return p;
}

void test_default_off_opt_in_and_env_contract() {
    ShadowEvictionComparator cmp;
    CHECK(!cmp.enabled());
    // Observing, resetting, or seeding while disabled is a pure no-op.
    const RoutedExpertHit h{0, 0};
    cmp.observe_call(0, 0, std::span<const RoutedExpertHit>(&h, 1));
    cmp.observe_sequence_reset("disabled_reset");
    cmp.observe_sequence_reset_lane(0, 0, "disabled_lane_reset");
    CHECK(!cmp.seed_warm_state_uniform(WarmPoolSeed{}));
    CHECK(cmp.reports().empty());

    set_env_var("B70_DSV41_SHADOW_EVICT", nullptr);
    set_env_var("B70_DSV41_SHADOW_HALF_LIFE", nullptr);
    set_env_var("B70_DSV41_SHADOW_WEIGHT", nullptr);
    CHECK(!read_shadow_env_from_process().enabled);

    set_env_var("B70_DSV41_SHADOW_EVICT", "0");
    CHECK(!read_shadow_env_from_process().enabled);

    set_env_var("B70_DSV41_SHADOW_EVICT", "bogus");
    const auto bad = read_shadow_env_from_process();
    CHECK(!bad.enabled && bad.invalid_flag);

    set_env_var("B70_DSV41_SHADOW_EVICT", "1");
    set_env_var("B70_DSV41_SHADOW_HALF_LIFE", "0");
    const auto bad_hl = read_shadow_env_from_process();
    CHECK(!bad_hl.enabled && bad_hl.invalid_half_life);

    // Direct pure string parsing (zero getenv in header) for negative/overflow/junk/bad weight.
    CHECK(!parse_dsv41_shadow_eviction_config("1", "-5", "distinct").enabled);
    CHECK(parse_dsv41_shadow_eviction_config("1", "-5", "distinct").invalid_half_life);
    CHECK(parse_dsv41_shadow_eviction_config("1", "32x", "distinct").invalid_half_life);
    CHECK(parse_dsv41_shadow_eviction_config("1", "99999999999999", "distinct").invalid_half_life);
    CHECK(parse_dsv41_shadow_eviction_config("1", "32", "bogus_weight").invalid_weight);
    const auto direct_ok = parse_dsv41_shadow_eviction_env("TRUE", "64", "DISTINCT_ONCE");
    CHECK(direct_ok.enabled && direct_ok.half_life_calls == 64u &&
          direct_ok.weight_mode == HitWeightMode::DistinctOnce);

    set_env_var("B70_DSV41_SHADOW_HALF_LIFE", "32");
    set_env_var("B70_DSV41_SHADOW_WEIGHT", "row");
    const auto ok = read_shadow_env_from_process();
    CHECK(ok.enabled);
    CHECK(ok.half_life_calls == 32u);
    CHECK(ok.weight_mode == HitWeightMode::RowWeighted);

    set_env_var("B70_DSV41_SHADOW_EVICT", nullptr);
    set_env_var("B70_DSV41_SHADOW_HALF_LIFE", nullptr);
    set_env_var("B70_DSV41_SHADOW_WEIGHT", nullptr);
}

// Reproduces BOTH #643 synthetic counterexamples honestly to the EXACT miss count:
//   1. Hot+scan (3 hot experts + 5 cold scan experts per 8-step cycle, 64 rounds = 512 calls, 4 slots):
//      Incumbent LRU = 512/512 misses vs Freq-first = 326/512 misses!
//   2. Phase-shift 0..3 -> 4..7 (64 calls of 0..3 then 64 calls of 4..7 = 128 calls, 4 slots, half-life=32):
//      Incumbent LRU = 8/128 misses vs Freq-first = 28/128 misses!
void test_both_643_counterexamples_exact() {
    // Counterexample 1: Hot + scan (LRU 512/512 vs Freq-first 326/512)
    {
        // 3 hot experts (0,1,2) + 320 unique cold scan experts (3..322), all Tier2Nvme (4 MiB each).
        const auto placements = make_placements(384, /*n_tier0=*/0, /*tier2_start=*/0, 4u * 1024u * 1024u);
        std::vector<ShadowArmSpec> arms = {
            {"lru_hl256", {EvictionPolicy::IncumbentLru, HitWeightMode::DistinctOnce, 256u, 1u, false}},
            {"freq_hl256", {EvictionPolicy::FreqFirstLruTie, HitWeightMode::DistinctOnce, 256u, 1u, false}},
        };
        ShadowEvictionComparator cmp;
        CHECK(cmp.configure_uniform(true, 1, 1, 384, 4, placements, arms));

        uint32_t next_cold = 3;
        for (uint32_t round = 0; round < 64; ++round) {
            for (uint32_t h = 0; h < 3; ++h) {
                const RoutedExpertHit hit{h, 0};
                cmp.observe_call(0, 0, std::span<const RoutedExpertHit>(&hit, 1), "hot_scan");
            }
            for (uint32_t s = 0; s < 5; ++s) {
                const RoutedExpertHit hit{next_cold++, 0};
                cmp.observe_call(0, 0, std::span<const RoutedExpertHit>(&hit, 1), "hot_scan");
            }
        }
        const auto reps = cmp.reports();
        CHECK(reps.size() == 2);
        CHECK(reps[0].total.calls == 512);
        CHECK(reps[0].total.distinct_transfer_misses == 512);
        CHECK(reps[0].total.tier2_transfer_bytes == uint64_t(512) * 4u * 1024u * 1024u);
        CHECK(reps[1].total.calls == 512);
        CHECK(reps[1].total.distinct_transfer_misses == 326);
        CHECK(reps[1].total.tier2_transfer_bytes == uint64_t(326) * 4u * 1024u * 1024u);
        for (const auto& rep : reps) {
            check_metrics_exact_equal(rep.sum_phases(), rep.total);
            CHECK(rep.phases_reconcile());
        }
    }

    // Counterexample 2: Phase shift 0..3 -> 4..7 (LRU 8/128 vs Freq-first 28/128)
    {
        const auto placements = make_placements(16, /*n_tier0=*/0, /*tier2_start=*/0, 2u * 1024u * 1024u);
        std::vector<ShadowArmSpec> arms = {
            {"lru_hl32", {EvictionPolicy::IncumbentLru, HitWeightMode::DistinctOnce, 32u, 1u, false}},
            {"freq_hl32", {EvictionPolicy::FreqFirstLruTie, HitWeightMode::DistinctOnce, 32u, 1u, false}},
        };
        ShadowEvictionComparator cmp;
        CHECK(cmp.configure_uniform(true, 1, 1, 16, 4, placements, arms));

        for (uint32_t i = 0; i < 64; ++i) {
            const RoutedExpertHit hit{i & 3u, 0};
            cmp.observe_call(0, 0, std::span<const RoutedExpertHit>(&hit, 1), "phase_A_0_3");
        }
        for (uint32_t i = 0; i < 64; ++i) {
            const RoutedExpertHit hit{4u + (i & 3u), 0};
            cmp.observe_call(0, 0, std::span<const RoutedExpertHit>(&hit, 1), "phase_B_4_7");
        }

        const auto reps = cmp.reports();
        CHECK(reps.size() == 2);
        CHECK(reps[0].total.calls == 128);
        CHECK(reps[0].total.distinct_transfer_misses == 8);
        CHECK(reps[1].total.calls == 128);
        CHECK(reps[1].total.distinct_transfer_misses == 28);
        // Honest per-phase tracking exposes the phase-shift regression clearly!
        CHECK(reps[0].by_phase.at("phase_A_0_3").distinct_transfer_misses == 4);
        CHECK(reps[0].by_phase.at("phase_B_4_7").distinct_transfer_misses == 4);
        CHECK(reps[1].by_phase.at("phase_A_0_3").distinct_transfer_misses == 4);
        CHECK(reps[1].by_phase.at("phase_B_4_7").distinct_transfer_misses == 24);
        for (const auto& rep : reps) {
            check_metrics_exact_equal(rep.sum_phases(), rep.total);
            CHECK(rep.phases_reconcile());
        }
    }
}

// Sweeps half-lives {16, 32, 64, 256} x {DistinctOnce, RowWeighted} across multi-hit
// code/math/prose/phase-flip/reset traces and verifies distinct transfer misses & Tier2 bytes
// are strictly separated from route-hit counts AND all phase deltas reconcile 100% with totals.
void test_half_life_and_weighting_sweep_multi_hit_traces() {
    // 64 local experts: 0..3 Tier0Vram, 4..31 Tier1Ram (1 MiB), 32..63 Tier2Nvme (4 MiB).
    std::vector<ExpertPlacement> pl(64);
    for (uint32_t i = 0; i < 64; ++i) {
        if (i < 4) pl[i] = {ExpertTierClass::Tier0Vram, 4u * 1024u * 1024u};
        else if (i < 32) pl[i] = {ExpertTierClass::Tier1Ram, 1u * 1024u * 1024u};
        else pl[i] = {ExpertTierClass::Tier2Nvme, 4u * 1024u * 1024u};
    }

    const auto arms = make_standard_643_sweep_arms();
    CHECK(arms.size() == 10); // 2 LRU baselines + 4 half-lives x 2 weight modes

    ShadowEvictionComparator cmp;
    CHECK(cmp.configure_uniform(true, 1, 1, 64, 6, pl, arms));

    auto run_phase = [&](const std::string& label, uint32_t steps, uint32_t hot_base, uint32_t scan_base) {
        for (uint32_t t = 0; t < steps; ++t) {
            std::vector<RoutedExpertHit> batch;
            // Multi-hit batch: 3 tokens hit Tier0 experts 0 & 1, 3 tokens hit hot expert, 1 token hits cold scan.
            batch.push_back({0u, 0u});
            batch.push_back({0u, 1u});
            batch.push_back({1u, 2u});
            const uint32_t hot_e = hot_base + (t % 4u);
            batch.push_back({hot_e, 3u});
            batch.push_back({hot_e, 4u});
            batch.push_back({hot_e, 5u}); // 3 route hits for ONE distinct expert!
            const uint32_t scan_e = scan_base + (t % 12u);
            batch.push_back({scan_e, 6u});
            cmp.observe_call(0, 0, batch, label);
        }
    };

    run_phase("code", 48, 32, 44);
    run_phase("math", 48, 36, 16);
    run_phase("prose", 48, 40, 48);
    run_phase("phase_flip", 48, 32, 20);
    run_phase("reset_burst", 32, 8, 44);

    const auto reps = cmp.reports();
    CHECK(reps.size() == arms.size());
    for (const auto& rep : reps) {
        CHECK(rep.total.calls == 224);
        CHECK(rep.total.total_route_hits == 224u * 7u);
        // Tier-0 hits are always 3 route hits & 2 distinct hits per call, NEVER promoted into probation!
        CHECK(rep.total.tier0_route_hits == 224u * 3u);
        CHECK(rep.total.tier0_distinct_hits == 224u * 2u);
        // Multi-hit batch proves route_misses >= distinct_transfer_misses (strictly separated!).
        CHECK(rep.total.route_misses > rep.total.distinct_transfer_misses);
        CHECK(rep.total.distinct_transfer_misses == rep.total.tier1_distinct_misses + rep.total.tier2_distinct_misses);
        CHECK(rep.total.tier1_transfer_bytes == rep.total.tier1_distinct_misses * (1u * 1024u * 1024u));
        CHECK(rep.total.tier2_transfer_bytes == rep.total.tier2_distinct_misses * (4u * 1024u * 1024u));
        CHECK(rep.by_phase.size() == 5);
        CHECK(rep.total.evictions > 0u);
        // Full 22-field reconciliation across ALL 5 phases!
        check_metrics_exact_equal(rep.sum_phases(), rep.total);
        CHECK(rep.phases_reconcile());
        // Shorter half-life must perform more decays than longer half-life.
        if (rep.config.half_life_calls == 16u) CHECK(rep.total.decays == 224u / 16u);
        if (rep.config.half_life_calls == 32u) CHECK(rep.total.decays == 224u / 32u);
        if (rep.config.half_life_calls == 64u) CHECK(rep.total.decays == 224u / 64u);
        if (rep.config.half_life_calls == 256u) CHECK(rep.total.decays == 0u);
    }

    // Verify DistinctOnce vs RowWeighted diverges on a weighted-burst trace!
    {
        const auto pl2 = make_placements(16, 0, 0, 1024u);
        std::vector<ShadowArmSpec> w_arms = {
            {"freq_distinct", {EvictionPolicy::FreqFirstLruTie, HitWeightMode::DistinctOnce, 64u, 1u, false}},
            {"freq_row", {EvictionPolicy::FreqFirstLruTie, HitWeightMode::RowWeighted, 64u, 1u, false}},
        };
        ShadowEvictionComparator wcmp;
        CHECK(wcmp.configure_uniform(true, 1, 1, 16, 2, pl2, w_arms));
        // Call 0: expert 0 gets 8 token rows (RowWeighted score=8, DistinctOnce score=1).
        std::vector<RoutedExpertHit> burst0;
        for (uint32_t r = 0; r < 8; ++r) burst0.push_back({0u, r});
        wcmp.observe_call(0, 0, burst0, "burst");
        // Calls 1..2: expert 1 gets 1 row twice (RowWeighted score=2, DistinctOnce score=2).
        const RoutedExpertHit h1{1u, 0u};
        wcmp.observe_call(0, 0, std::span<const RoutedExpertHit>(&h1, 1), "burst");
        wcmp.observe_call(0, 0, std::span<const RoutedExpertHit>(&h1, 1), "burst");
        // Call 3: expert 2 misses -> under DistinctOnce (0:score=1 vs 1:score=2) evicts 0;
        // under RowWeighted (0:score=8 vs 1:score=2) evicts 1!
        const RoutedExpertHit h2{2u, 0u};
        wcmp.observe_call(0, 0, std::span<const RoutedExpertHit>(&h2, 1), "burst");
        const auto snap_dist = wcmp.arm_slot_snapshot(0, 0, 0);
        const auto snap_row = wcmp.arm_slot_snapshot(1, 0, 0);
        CHECK(snap_dist[0] == 2u && snap_dist[1] == 1u); // DistinctOnce evicted expert 0
        CHECK(snap_row[0] == 0u && snap_row[1] == 2u);   // RowWeighted kept expert 0, evicted expert 1!
        for (const auto& rep : wcmp.reports()) {
            check_metrics_exact_equal(rep.sum_phases(), rep.total);
        }
    }
}

// Auditor test (a.1): One-slot cold `expert 0 -> expert 1` test asserting:
//   - `cumulative.evictions == 1` AND `sum(phase_deltas.evictions) == 1`
//   - full 22-field `sum(deltas) == cumulative` reconciliation on both pool & comparator.
void test_one_slot_cold_eviction_delta_reconciliation() {
    constexpr uint64_t kBytes = 4096u;
    const auto pl = make_placements(4, /*n_tier0=*/0, /*tier2_start=*/0, kBytes);

    // 1. Direct ProbationEvictionPool check
    {
        ProbationEvictionPool pool(4, 1, pl, {EvictionPolicy::FreqFirstLruTie, HitWeightMode::DistinctOnce, 64u, 1u, false});
        const RoutedExpertHit h0{0u, 0u};
        const RoutedExpertHit h1{1u, 0u};

        const auto r0 = pool.execute_call(std::span<const RoutedExpertHit>(&h0, 1));
        CHECK(r0.status == CallTransferStatus::Ok);
        CHECK(r0.delta.evictions == 0u);
        CHECK(r0.delta.attempted_bytes == kBytes);
        CHECK(r0.delta.completed_bytes == kBytes);
        check_metrics_exact_equal(r0.delta, pool.last_call_delta());
        check_metrics_exact_equal(r0.delta, pool.metrics());

        const auto before_1 = pool.metrics();
        const auto r1 = pool.execute_call(std::span<const RoutedExpertHit>(&h1, 1));
        CHECK(r1.status == CallTransferStatus::Ok);
        CHECK(r1.delta.evictions == 1u);
        CHECK(r1.delta.attempted_bytes == kBytes);
        CHECK(r1.delta.completed_bytes == kBytes);
        check_metrics_exact_equal(r1.delta, pool.metrics().sub(before_1));
        check_metrics_exact_equal(r1.delta, pool.last_call_delta());

        EvictionMetrics sum{};
        sum.add(r0.delta);
        sum.add(r1.delta);
        CHECK(pool.metrics().evictions == 1u);
        CHECK(sum.evictions == 1u);
        check_metrics_exact_equal(sum, pool.metrics());
    }

    // 2. ShadowEvictionComparator across both IncumbentLru & FreqFirstLruTie across 2 phases
    {
        std::vector<ShadowArmSpec> arms = {
            {"incumbent_lru", {EvictionPolicy::IncumbentLru, HitWeightMode::RowWeighted, 256u, 1u, true}},
            {"freq_first", {EvictionPolicy::FreqFirstLruTie, HitWeightMode::DistinctOnce, 256u, 1u, false}},
        };
        ShadowEvictionComparator cmp;
        CHECK(cmp.configure_uniform(true, 1, 1, 4, 1, pl, arms));

        const RoutedExpertHit h0{0u, 0u};
        const RoutedExpertHit h1{1u, 0u};
        cmp.observe_call(0, 0, std::span<const RoutedExpertHit>(&h0, 1), "cold_fill");
        cmp.observe_call(0, 0, std::span<const RoutedExpertHit>(&h1, 1), "evict_step");

        const auto reps = cmp.reports();
        CHECK(reps.size() == 2u);
        for (const auto& rep : reps) {
            const auto phase_sum = rep.sum_phases();
            CHECK(rep.total.evictions == 1u);
            CHECK(phase_sum.evictions == 1u);
            CHECK(rep.by_phase.at("cold_fill").evictions == 0u);
            CHECK(rep.by_phase.at("evict_step").evictions == 1u);
            CHECK(rep.total.attempted_bytes == 2u * kBytes);
            CHECK(rep.total.completed_bytes == 2u * kBytes);
            CHECK(rep.phases_reconcile());
            check_metrics_exact_equal(phase_sum, rep.total);
        }
    }
}

// Auditor test (a.2): Throw, DMA failure, cancellation, refusal, eviction & periodic decay
// reconciliation test asserting EVERY metric field (`evictions`, `attempted_bytes`, `completed_bytes`,
// `promotions_refused_protected`, `transfer_throws`, `promotions_rolled_back`, `decays`, etc.) in the
// per-call delta reconciles 100% identically with the cumulative totals delta AND sum(deltas) == total.
void test_throw_and_rollback_metrics_reconciliation() {
    // 16 experts: 0 = Tier0Vram (0B), 1..7 = Tier1Ram (1024 B), 8..15 = Tier2Nvme (4096 B).
    std::vector<ExpertPlacement> pl(16);
    pl[0] = {ExpertTierClass::Tier0Vram, 4096u};
    for (uint32_t i = 1; i < 8; ++i) pl[i] = {ExpertTierClass::Tier1Ram, 1024u};
    for (uint32_t i = 8; i < 16; ++i) pl[i] = {ExpertTierClass::Tier2Nvme, 4096u};

    // 2 probation slots, half_life_calls = 4 (so Call 4 triggers periodic decay!).
    ProbationEvictionPool pool(
        16, 2, pl, {EvictionPolicy::FreqFirstLruTie, HitWeightMode::DistinctOnce, 4u, 1u, false});

    EvictionMetrics running_sum{};

    // Call 1: Fill slots 0 & 1 with experts 1 (1024 B) & 8 (4096 B).
    {
        const auto before = pool.metrics();
        const std::vector<RoutedExpertHit> hits = {{0u, 0u}, {1u, 1u}, {8u, 2u}};
        EvictionMetrics ext_delta{};
        const auto res = pool.execute_call(hits, {}, nullptr, &ext_delta);
        CHECK(res.status == CallTransferStatus::Ok);
        CHECK(res.promoted_count == 2u);
        CHECK(res.delta.evictions == 0u);
        CHECK(res.delta.attempted_bytes == 5120u);
        CHECK(res.delta.completed_bytes == 5120u);
        CHECK(res.delta.promotions_committed == 2u);
        CHECK(res.delta.promotions_rolled_back == 0u);
        CHECK(res.delta.transfer_throws == 0u);
        check_metrics_exact_equal(res.delta, pool.metrics().sub(before));
        check_metrics_exact_equal(res.delta, ext_delta);
        check_metrics_exact_equal(res.delta, pool.last_call_delta());
        running_sum.add(res.delta);
        check_metrics_exact_equal(running_sum, pool.metrics());
    }

    // Call 2: Read resident expert 1 (protects slot 0), miss on experts 2 (evicts slot 1) & 9 (refused!).
    {
        const auto before = pool.metrics();
        const std::vector<RoutedExpertHit> hits = {{1u, 0u}, {2u, 1u}, {9u, 2u}};
        const auto res = pool.execute_call(hits);
        CHECK(res.status == CallTransferStatus::Ok);
        CHECK(res.promoted_count == 1u);
        CHECK(res.delta.evictions == 1u);
        CHECK(res.delta.promotions_attempted == 2u);
        CHECK(res.delta.promotions_committed == 1u);
        CHECK(res.delta.promotions_refused_protected == 1u);
        CHECK(res.delta.attempted_bytes == 1024u);
        CHECK(res.delta.completed_bytes == 1024u);
        check_metrics_exact_equal(res.delta, pool.metrics().sub(before));
        check_metrics_exact_equal(res.delta, pool.last_call_delta());
        running_sum.add(res.delta);
        check_metrics_exact_equal(running_sum, pool.metrics());
    }

    // Call 3: Mid-transfer DMA return-false failure after 2 evictions and 1 completed transfer (expert 3 succeeds,
    // expert 10 returns false) -> BOTH slots rolled back!
    {
        const auto before = pool.metrics();
        const std::vector<RoutedExpertHit> hits = {{3u, 0u}, {10u, 1u}};
        const auto res = pool.execute_call(hits, [](uint32_t le, size_t) { return le != 10u; });
        CHECK(res.status == CallTransferStatus::TransferFailed);
        CHECK(res.promoted_count == 0u);
        CHECK(res.delta.evictions == 2u);
        CHECK(res.delta.attempted_bytes == 5120u);
        CHECK(res.delta.completed_bytes == 1024u); // expert 3 copied, expert 10 failed!
        CHECK(res.delta.promotions_attempted == 2u);
        CHECK(res.delta.promotions_committed == 0u);
        CHECK(res.delta.promotions_rolled_back == 2u);
        CHECK(res.delta.transfer_throws == 0u);
        CHECK(pool.slot_for(3) == kNoSlot && pool.slot_for(10) == kNoSlot);
        CHECK(pool.expert_in_slot(0) == kNoExpert && pool.expert_in_slot(1) == kNoExpert);
        check_metrics_exact_equal(res.delta, pool.metrics().sub(before));
        check_metrics_exact_equal(res.delta, pool.last_call_delta());
        running_sum.add(res.delta);
        check_metrics_exact_equal(running_sum, pool.metrics());
    }

    // Call 4: Refill both slots with experts 1 & 8 (also hits step_calls_ == 4 -> periodic decay!).
    {
        const auto before = pool.metrics();
        const std::vector<RoutedExpertHit> hits = {{1u, 0u}, {8u, 1u}};
        const auto res = pool.execute_call(hits);
        CHECK(res.status == CallTransferStatus::Ok);
        CHECK(res.delta.decays == 1u);
        CHECK(res.delta.evictions == 0u);
        check_metrics_exact_equal(res.delta, pool.metrics().sub(before));
        running_sum.add(res.delta);
        check_metrics_exact_equal(running_sum, pool.metrics());
    }

    // Call 5: Mid-transfer EXCEPTION THROW after 2 evictions and 1 completed transfer (expert 4 succeeds,
    // expert 11 throws std::runtime_error) -> BOTH slots rolled back, transfer_throws == 1, AND out_delta +
    // pool.last_call_delta() reconcile 100% identically with pool.metrics().sub(before)!
    {
        const auto before = pool.metrics();
        EvictionMetrics throw_delta{};
        bool caught = false;
        try {
            const std::vector<RoutedExpertHit> hits = {{4u, 0u}, {11u, 1u}};
            (void)pool.execute_call(
                hits,
                [](uint32_t le, size_t) -> bool {
                    if (le == 11u) throw std::runtime_error("mid-transfer DMA throw");
                    return true;
                },
                nullptr,
                &throw_delta);
        } catch (const std::runtime_error&) {
            caught = true;
        }
        CHECK(caught);
        const auto expected_delta = pool.metrics().sub(before);
        CHECK(throw_delta.calls == 1u);
        CHECK(throw_delta.evictions == 2u);
        CHECK(throw_delta.attempted_bytes == 5120u);
        CHECK(throw_delta.completed_bytes == 1024u);
        CHECK(throw_delta.promotions_attempted == 2u);
        CHECK(throw_delta.promotions_committed == 0u);
        CHECK(throw_delta.promotions_rolled_back == 2u);
        CHECK(throw_delta.transfer_throws == 1u);
        CHECK(pool.slot_for(4) == kNoSlot && pool.slot_for(11) == kNoSlot);
        CHECK(pool.expert_in_slot(0) == kNoExpert && pool.expert_in_slot(1) == kNoExpert);
        check_metrics_exact_equal(throw_delta, expected_delta);
        check_metrics_exact_equal(throw_delta, pool.last_call_delta());
        running_sum.add(throw_delta);
        check_metrics_exact_equal(running_sum, pool.metrics());
    }

    // Call 6 + 7 + 8: Refill slot 0, cancel mid-transfer on call 7, then throw ON A PERIODIC DECAY BOUNDARY (Call 8)!
    {
        const auto b6 = pool.metrics();
        const RoutedExpertHit h1{1u, 0u};
        const auto r6 = pool.execute_call(std::span<const RoutedExpertHit>(&h1, 1));
        CHECK(r6.status == CallTransferStatus::Ok);
        check_metrics_exact_equal(r6.delta, pool.metrics().sub(b6));
        running_sum.add(r6.delta);
        check_metrics_exact_equal(running_sum, pool.metrics());

        // Call 7: read resident expert 1 (protected), cancel during expert 5 before expert 12 runs.
        const auto b7 = pool.metrics();
        std::atomic<bool> cancel{false};
        const std::vector<RoutedExpertHit> hits7 = {{1u, 0u}, {5u, 1u}, {12u, 2u}};
        const auto r7 = pool.execute_call(
            hits7,
            [&](uint32_t le, size_t) {
                if (le == 5u) cancel.store(true, std::memory_order_release);
                return true;
            },
            &cancel);
        CHECK(r7.status == CallTransferStatus::Cancelled);
        CHECK(r7.delta.attempted_bytes == 1024u);
        CHECK(r7.delta.completed_bytes == 1024u);
        CHECK(r7.delta.promotions_rolled_back == 1u);
        CHECK(r7.delta.promotions_committed == 0u);
        CHECK(pool.slot_for(1) == 0u);
        check_metrics_exact_equal(r7.delta, pool.metrics().sub(b7));
        running_sum.add(r7.delta);
        check_metrics_exact_equal(running_sum, pool.metrics());

        // Call 8 (step_calls_ == 8 -> triggers periodic decay inside CallFinalizeGuard even on throw!):
        const auto b8 = pool.metrics();
        EvictionMetrics d8{};
        bool caught8 = false;
        try {
            const std::vector<RoutedExpertHit> hits8 = {{6u, 0u}};
            (void)pool.execute_call(
                hits8,
                [](uint32_t, size_t) -> bool { throw std::runtime_error("throw on decay step"); },
                nullptr,
                &d8);
        } catch (const std::runtime_error&) {
            caught8 = true;
        }
        CHECK(caught8);
        CHECK(d8.transfer_throws == 1u);
        CHECK(d8.promotions_rolled_back == 1u);
        CHECK(d8.attempted_bytes == 1024u);
        CHECK(d8.completed_bytes == 0u);
        CHECK(d8.decays == 1u);
        check_metrics_exact_equal(d8, pool.metrics().sub(b8));
        check_metrics_exact_equal(d8, pool.last_call_delta());
        running_sum.add(d8);
        check_metrics_exact_equal(running_sum, pool.metrics());
    }

    // Final cumulative sanity + full 22-field sum == cumulative check!
    const auto& cum = pool.metrics();
    CHECK(cum.calls == 8u);
    CHECK(cum.evictions == 5u);
    CHECK(cum.attempted_bytes > cum.completed_bytes);
    CHECK(cum.promotions_refused_protected == 1u);
    CHECK(cum.promotions_rolled_back == 6u);
    CHECK(cum.transfer_throws == 2u);
    CHECK(cum.decays == 2u);
    check_metrics_exact_equal(running_sum, cum);
}

// Auditor test (b): Warm Tier placement seeding + production sequence reset-halves replay
// AND exact delta-sum == cumulative metric reconciliation across both halves!
void test_warm_tier_seeding_and_sequence_reset_halves() {
    // 1. Validate build_warm_tier_placements ordering, pins, and fail-closed validation.
    {
        WarmTierPlacementSpec spec{};
        spec.n_local_experts = 16;
        spec.expert_bytes = 2048u;
        spec.tier0_slots = 2;
        spec.tier1_slots = 4;
        spec.warm_scores.assign(16, 0u);
        spec.warm_scores[10] = 200u;
        spec.warm_scores[11] = 180u;
        spec.warm_scores[12] = 80u;
        spec.warm_scores[13] = 60u;
        spec.warm_scores[14] = 40u;
        spec.warm_scores[15] = 40u; // tie with 14 -> ascending ID puts 14 before 15

        const auto pl = build_warm_tier_placements(spec);
        CHECK(pl.size() == 16u);
        CHECK(pl[10].tier == ExpertTierClass::Tier0Vram);
        CHECK(pl[11].tier == ExpertTierClass::Tier0Vram);
        CHECK(pl[12].tier == ExpertTierClass::Tier1Ram);
        CHECK(pl[13].tier == ExpertTierClass::Tier1Ram);
        CHECK(pl[14].tier == ExpertTierClass::Tier1Ram);
        CHECK(pl[15].tier == ExpertTierClass::Tier1Ram);
        for (uint32_t i = 0; i < 10; ++i) CHECK(pl[i].tier == ExpertTierClass::Tier2Nvme);

        // Pinned Tier-0 expert overrides warm score ranking.
        WarmTierPlacementSpec pinned = spec;
        pinned.pinned_tier0_experts = {7u};
        pinned.pinned_tier1_experts = {3u};
        const auto pl_pin = build_warm_tier_placements(pinned);
        CHECK(pl_pin[7].tier == ExpertTierClass::Tier0Vram);  // pinned Tier 0
        CHECK(pl_pin[10].tier == ExpertTierClass::Tier0Vram); // top remaining score
        CHECK(pl_pin[3].tier == ExpertTierClass::Tier1Ram);   // pinned Tier 1
        CHECK(pl_pin[11].tier == ExpertTierClass::Tier1Ram);  // next remaining score
        CHECK(pl_pin[12].tier == ExpertTierClass::Tier1Ram);
        CHECK(pl_pin[13].tier == ExpertTierClass::Tier1Ram);
        CHECK(pl_pin[14].tier == ExpertTierClass::Tier2Nvme);

        // Fail-closed validation: conflicting pins or Tier0 seeded into probation throw without mutating state.
        bool bad_conflict = false;
        try {
            WarmTierPlacementSpec bad = spec;
            bad.pinned_tier0_experts = {5u};
            bad.pinned_tier1_experts = {5u};
            (void)build_warm_tier_placements(bad);
        } catch (const std::invalid_argument&) {
            bad_conflict = true;
        }
        CHECK(bad_conflict);

        ProbationEvictionPool pool(16, 4, pl);
        bool bad_t0_prob = false;
        try {
            WarmPoolSeed bad_seed{};
            bad_seed.resident_probation = {{10u, 50u}}; // expert 10 is Tier0Vram!
            pool.seed_warm_state(bad_seed);
        } catch (const std::invalid_argument&) {
            bad_t0_prob = true;
        }
        CHECK(bad_t0_prob);
        CHECK(pool.slot_for(10) == kNoSlot);
        for (uint32_t e : pool.slot_snapshot()) CHECK(e == kNoExpert);
    }

    // 2. Full warm Tier seeding + warm resident probation + two-half sequence reset replay!
    {
        WarmTierPlacementSpec spec{};
        spec.n_local_experts = 16;
        spec.expert_bytes = 4096u;
        spec.tier0_slots = 2; // experts 10, 11 -> Tier0Vram
        spec.tier1_slots = 4; // experts 12, 13, 14, 15 -> Tier1Ram
        spec.warm_scores.assign(16, 0u);
        spec.warm_scores[10] = 200u;
        spec.warm_scores[11] = 180u;
        spec.warm_scores[12] = 16u;
        spec.warm_scores[13] = 16u;
        spec.warm_scores[14] = 16u;
        spec.warm_scores[15] = 16u;

        // Cold default placements initially, then replaced via warm seeding API before replay!
        const auto cold_pl = make_placements(16, 0, 0, 4096u);
        std::vector<ShadowArmSpec> arms = {
            {"incumbent_lru_reset",
             {EvictionPolicy::IncumbentLru, HitWeightMode::DistinctOnce, 256u, 1u, false, /*halve_on_sequence_reset=*/true}},
            {"freq_reset_halves",
             {EvictionPolicy::FreqFirstLruTie, HitWeightMode::DistinctOnce, 256u, 1u, false, /*halve_on_sequence_reset=*/true}},
            {"freq_no_reset",
             {EvictionPolicy::FreqFirstLruTie, HitWeightMode::DistinctOnce, 256u, 1u, false, /*halve_on_sequence_reset=*/false}},
        };

        ShadowEvictionComparator cmp;
        CHECK(cmp.configure_uniform(true, 1, 1, 16, 4, cold_pl, arms));

        // Seed incumbent warm Tier 0/1/2 placement + warm scores + warm resident probation slots [12, 13, 14, 15].
        const std::vector<WarmResidentEntry> warm_res = {
            {12u, 16u}, {13u, 16u}, {14u, 16u}, {15u, 16u},
        };
        CHECK(cmp.seed_warm_tiers_uniform(spec, /*seed_scores=*/true, warm_res));

        // Verify warm state seeded identically across ALL arms with ZERO metric distortion!
        for (size_t a = 0; a < arms.size(); ++a) {
            const auto tiers = cmp.arm_tier_snapshot(a, 0, 0);
            CHECK(tiers[10] == ExpertTierClass::Tier0Vram);
            CHECK(tiers[11] == ExpertTierClass::Tier0Vram);
            CHECK(tiers[12] == ExpertTierClass::Tier1Ram);
            CHECK(tiers[15] == ExpertTierClass::Tier1Ram);
            CHECK(tiers[0] == ExpertTierClass::Tier2Nvme);
            const auto slots = cmp.arm_slot_snapshot(a, 0, 0);
            CHECK(slots == std::vector<uint32_t>({12u, 13u, 14u, 15u}));
            const auto scores = cmp.arm_score_snapshot(a, 0, 0);
            CHECK(scores[12] == 16u && scores[15] == 16u);
        }
        for (const auto& rep : cmp.reports()) {
            check_metrics_exact_equal(rep.total, EvictionMetrics{});
            CHECK(rep.phases_reconcile());
        }

        // HALF 1: 32 calls hitting Tier0 {10, 11} + warm resident probation {12, 13, 14, 15}.
        // Zero misses because Tier0 & warm resident probation are already warm!
        for (uint32_t t = 0; t < 32; ++t) {
            const std::vector<RoutedExpertHit> hits = {
                {10u, 0u},
                {11u, 1u},
                {12u + (t & 3u), 2u},
            };
            cmp.observe_call(0, 0, hits, "half_1");
        }
        for (size_t a = 0; a < arms.size(); ++a) {
            const auto scores = cmp.arm_score_snapshot(a, 0, 0);
            CHECK(scores[12] == 24u && scores[13] == 24u && scores[14] == 24u && scores[15] == 24u);
        }

        // PRODUCTION SEQUENCE RESET BOUNDARY (matches DeepSeek41::begin_reset()):
        // Probation slots STAY RESIDENT; hit scores halve on arms with halve_on_sequence_reset=true!
        cmp.observe_sequence_reset("sequence_reset");

        for (size_t a = 0; a < arms.size(); ++a) {
            // Probation slots MUST remain resident across sequence reset!
            CHECK(cmp.arm_slot_snapshot(a, 0, 0) == std::vector<uint32_t>({12u, 13u, 14u, 15u}));
            const auto scores = cmp.arm_score_snapshot(a, 0, 0);
            if (a < 2u) {
                CHECK(scores[12] == 12u && scores[13] == 12u && scores[14] == 12u && scores[15] == 12u);
            } else {
                CHECK(scores[12] == 24u && scores[13] == 24u && scores[14] == 24u && scores[15] == 24u);
            }
        }

        // HALF 2: Workload shifts to Tier2 working set {0, 1, 2, 3} for 80 calls (20 rounds).
        for (uint32_t t = 0; t < 80; ++t) {
            const std::vector<RoutedExpertHit> hits = {
                {10u, 0u},
                {t & 3u, 1u},
            };
            cmp.observe_call(0, 0, hits, "half_2");
        }

        const auto reps = cmp.reports();
        CHECK(reps.size() == 3u);

        // Half 1 had ZERO misses on every arm thanks to warm seeding!
        for (const auto& rep : reps) {
            CHECK(rep.by_phase.at("half_1").calls == 32u);
            CHECK(rep.by_phase.at("half_1").distinct_transfer_misses == 0u);
            CHECK(rep.by_phase.at("half_1").evictions == 0u);
            CHECK(rep.by_phase.at("half_1").tier0_distinct_hits == 64u);
            CHECK(rep.by_phase.at("half_1").probation_distinct_hits == 32u);
            CHECK(rep.by_phase.at("sequence_reset").sequence_resets == 1u);
            CHECK(rep.by_phase.at("half_2").calls == 80u);
            // Full 22-field reconciliation across half_1 + sequence_reset + half_2 == total!
            check_metrics_exact_equal(rep.sum_phases(), rep.total);
            CHECK(rep.phases_reconcile());
        }

        // Sequence reset-halves measurably reduces Half-2 adaptation misses for FreqFirst
        // (scores halved 24 -> 12 so new Half-2 working set takes over in half the time!).
        CHECK(reps[0].total.decays == 1u && reps[0].total.sequence_resets == 1u);
        CHECK(reps[1].total.decays == 1u && reps[1].total.sequence_resets == 1u);
        CHECK(reps[2].total.decays == 0u && reps[2].total.sequence_resets == 1u);
        CHECK(reps[1].by_phase.at("half_2").distinct_transfer_misses <
              reps[2].by_phase.at("half_2").distinct_transfer_misses);
        CHECK(reps[1].by_phase.at("half_2").tier2_transfer_bytes <
              reps[2].by_phase.at("half_2").tier2_transfer_bytes);
        CHECK(reps[0].by_phase.at("half_2").distinct_transfer_misses == 4u);
    }

    // 3. Multi-(rank, layer) lane-isolated sequence reset + reconciliation check.
    {
        const auto pl = make_placements(8, 1, 4, 1024u);
        std::vector<ShadowArmSpec> arms = {
            {"freq_reset", {EvictionPolicy::FreqFirstLruTie, HitWeightMode::DistinctOnce, 256u, 1u, false, true}},
        };
        ShadowEvictionComparator cmp;
        CHECK(cmp.configure_uniform(true, /*ranks=*/2, /*layers=*/2, 8, 2, pl, arms));
        const std::vector<RoutedExpertHit> hits = {{1u, 0u}, {4u, 1u}};
        for (uint32_t i = 0; i < 6; ++i) {
            cmp.observe_call(0, 0, hits, "half_1");
            cmp.observe_call(1, 1, hits, "half_1");
        }
        // Reset ONLY lane (0, 0) — lane (1, 1) scores MUST stay untouched!
        cmp.observe_sequence_reset_lane(0, 0, "lane_reset");
        CHECK(cmp.arm_score_snapshot(0, 0, 0)[1] == 3u); // halved 6 -> 3
        CHECK(cmp.arm_score_snapshot(0, 1, 1)[1] == 6u); // untouched!
        const auto reps = cmp.reports();
        CHECK(reps[0].total.sequence_resets == 1u);
        CHECK(reps[0].total.decays == 1u);
        check_metrics_exact_equal(reps[0].sum_phases(), reps[0].total);
        CHECK(reps[0].phases_reconcile());
    }
}

// Exhaustive safety & invariant gate:
//   - all-protected slots (clean refusal, zero mutation)
//   - Tier0 untouched
//   - repeated use & multi-expert call protection
//   - atomic victim assignment & exact tie-breaking
//   - cancellation & failed DMA rollback invalidation
//   - throwing transfer callback rollback
//   - rank/layer isolation & zero shadow interference with live LRU state (plus TSan concurrency!)
void test_safety_protected_slots_tier0_rollback_and_isolation() {
    // 1. All-protected slots, Tier0 untouched, multi-expert call, atomic assignment!
    {
        // Experts 0,1 = Tier0Vram; experts 2..15 = Tier2Nvme; 3 probation slots.
        const auto pl = make_placements(16, /*n_tier0=*/2, /*tier2_start=*/2, 1024u);
        ProbationEvictionPool pool(16, 3, pl, {EvictionPolicy::FreqFirstLruTie, HitWeightMode::DistinctOnce, 64u, 1u, false});

        // Tier0 experts NEVER promote into probation.
        const std::vector<RoutedExpertHit> t0_call = {{0u, 0u}, {1u, 1u}, {0u, 2u}};
        const auto r_t0 = pool.execute_call(t0_call);
        CHECK(r_t0.status == CallTransferStatus::Ok);
        CHECK(r_t0.promoted_count == 0);
        CHECK(pool.slot_for(0) == kNoSlot && pool.slot_for(1) == kNoSlot);
        CHECK(r_t0.delta.tier0_route_hits == 3 && r_t0.delta.tier0_distinct_hits == 2);
        CHECK(r_t0.delta.distinct_transfer_misses == 0);

        // Fill all 3 probation slots in a single multi-expert call with 4 distinct missing experts (2,3,4,5):
        // Slots 0,1,2 get 2,3,4 in ascending order; expert 5 finds ALL 3 slots protected in used_prob_mask -> clean refusal!
        const std::vector<RoutedExpertHit> multi_call = {{5u, 0u}, {3u, 1u}, {2u, 2u}, {4u, 3u}, {3u, 4u}};
        const auto r_multi = pool.execute_call(multi_call);
        CHECK(r_multi.status == CallTransferStatus::Ok);
        CHECK(r_multi.promoted_count == 3);
        CHECK(r_multi.used_prob_mask == 0b111ull);
        CHECK(pool.slot_for(2) == 0 && pool.slot_for(3) == 1 && pool.slot_for(4) == 2);
        CHECK(pool.slot_for(5) == kNoSlot); // refused cleanly because all 3 slots were filled in this call!
        CHECK(pool.metrics().promotions_refused_protected == 1);

        // Next call reads all 3 resident experts (2,3,4) AND misses on expert 6:
        // All 3 slots are read in this call -> used_prob_mask == 0b111 -> expert 6 MUST be refused cleanly!
        const std::vector<RoutedExpertHit> all_prot = {{2u, 0u}, {3u, 1u}, {4u, 2u}, {6u, 3u}};
        const auto snap_before = pool.slot_snapshot();
        const auto r_prot = pool.execute_call(all_prot);
        CHECK(r_prot.status == CallTransferStatus::Ok);
        CHECK(r_prot.promoted_count == 0);
        CHECK(r_prot.used_prob_mask == 0b111ull);
        CHECK(pool.slot_snapshot() == snap_before); // ZERO mutation when all slots protected!
        CHECK(pool.slot_for(6) == kNoSlot);
        CHECK(pool.metrics().promotions_refused_protected == 2);

        // Repeated use builds score on expert 2 (score 3) and expert 4 (score 3), leaving expert 3 at score 2.
        // Next call protects slot 1 (reads expert 3) and misses on expert 7:
        // Even though expert 3 has the lowest score (2), slot 1 is PROTECTED -> MUST NOT evict slot 1;
        // instead evicts lowest-score UNPROTECTED slot with LRU tie-break (slot 0 = expert 2)!
        const RoutedExpertHit h2{2u, 0u}, h4{4u, 0u};
        CHECK(pool.execute_call(std::span<const RoutedExpertHit>(&h2, 1)).status == CallTransferStatus::Ok);
        CHECK(pool.execute_call(std::span<const RoutedExpertHit>(&h4, 1)).status == CallTransferStatus::Ok);
        const std::vector<RoutedExpertHit> prot_low = {{3u, 0u}, {7u, 1u}};
        const auto r_pl = pool.execute_call(prot_low);
        CHECK(r_pl.status == CallTransferStatus::Ok);
        CHECK(r_pl.promoted_count == 1);
        CHECK(r_pl.delta.evictions == 1u);
        CHECK(pool.slot_for(3) == 1); // protected lowest-score slot stayed untouched!
        CHECK(pool.slot_for(7) == 0); // atomic assignment into LRU-tie victim slot 0!
        CHECK(pool.slot_for(2) == kNoSlot);
        CHECK(pool.slot_for(4) == 2);
    }

    // 2. Failed DMA transfer, cancellation, and throwing transfer callback rollback!
    {
        const auto pl = make_placements(16, 1, 1, 2048u);
        ProbationEvictionPool pool(16, 3, pl, {EvictionPolicy::FreqFirstLruTie, HitWeightMode::DistinctOnce, 64u, 1u, false});

        // Pre-populate slot 0 with expert 1 (committed cleanly).
        const RoutedExpertHit h1{1u, 0u};
        CHECK(pool.execute_call(std::span<const RoutedExpertHit>(&h1, 1)).status == CallTransferStatus::Ok);
        CHECK(pool.slot_for(1) == 0);

        // Call promotes experts 2 (slot 1) and 3 (slot 2), fails DMA on expert 3 -> BOTH slots 1 and 2 invalidated,
        // while slot 0 (expert 1, already committed & protected by read) stays intact!
        const std::vector<RoutedExpertHit> fail_call = {{1u, 0u}, {2u, 1u}, {3u, 2u}};
        const auto rf = pool.execute_call(fail_call, [](uint32_t le, size_t) { return le != 3u; });
        CHECK(rf.status == CallTransferStatus::TransferFailed);
        CHECK(pool.slot_for(1) == 0);
        CHECK(pool.slot_for(2) == kNoSlot && pool.expert_in_slot(1) == kNoExpert);
        CHECK(pool.slot_for(3) == kNoSlot && pool.expert_in_slot(2) == kNoExpert);
        CHECK(pool.metrics().promotions_rolled_back == 2);
        CHECK(rf.delta.promotions_rolled_back == 2);

        // Mid-call cancellation invalidates all slots promoted in this call!
        std::atomic<bool> cancel{false};
        const auto rc = pool.execute_call(
            fail_call,
            [&](uint32_t le, size_t) {
                if (le == 2u) cancel.store(true, std::memory_order_release);
                return true;
            },
            &cancel);
        CHECK(rc.status == CallTransferStatus::Cancelled);
        CHECK(rc.delta.promotions_rolled_back == 1);
        CHECK(pool.slot_for(1) == 0);
        CHECK(pool.slot_for(2) == kNoSlot && pool.expert_in_slot(1) == kNoExpert);
        CHECK(pool.slot_for(3) == kNoSlot && pool.expert_in_slot(2) == kNoExpert);

        // Throwing transfer callback rolls back cleanly via PromotionGuard!
        const auto before_throw = pool.metrics();
        EvictionMetrics throw_delta{};
        bool caught = false;
        try {
            (void)pool.execute_call(
                fail_call,
                [](uint32_t le, size_t) -> bool {
                    if (le == 3u) throw std::runtime_error("DMA copy threw");
                    return true;
                },
                nullptr,
                &throw_delta);
        } catch (const std::runtime_error&) {
            caught = true;
        }
        CHECK(caught);
        CHECK(throw_delta.transfer_throws == 1u);
        CHECK(throw_delta.promotions_rolled_back == 2u);
        check_metrics_exact_equal(throw_delta, pool.metrics().sub(before_throw));
        CHECK(pool.slot_for(1) == 0);
        CHECK(pool.slot_for(2) == kNoSlot && pool.expert_in_slot(1) == kNoExpert);
        CHECK(pool.slot_for(3) == kNoSlot && pool.expert_in_slot(2) == kNoExpert);

        // Invalid hit local_expert throws BEFORE mutating any score, slot, or metric!
        const uint32_t score1_before = pool.score(1);
        const auto metrics_before_bad = pool.metrics();
        bool bad_caught = false;
        try {
            const std::vector<RoutedExpertHit> bad_call = {{1u, 0u}, {99u, 1u}};
            (void)pool.execute_call(bad_call);
        } catch (const std::invalid_argument&) {
            bad_caught = true;
        }
        CHECK(bad_caught);
        CHECK(pool.score(1) == score1_before);
        CHECK(pool.slot_for(1) == 0);
        check_metrics_exact_equal(pool.metrics(), metrics_before_bad);
    }

    // 3. Rank/layer isolation, zero shadow interference with live LRU pool, and multi-thread TSan stress!
    {
        const auto pl = make_placements(32, 2, 16, 4096u);
        ProbationEvictionPool live_lru(32, 4, pl, {EvictionPolicy::IncumbentLru, HitWeightMode::RowWeighted, 256u, 1u, true});
        ProbationEvictionPool live_lru_ref(32, 4, pl, {EvictionPolicy::IncumbentLru, HitWeightMode::RowWeighted, 256u, 1u, true});

        ShadowEvictionComparator shadow;
        const auto arms = make_standard_643_sweep_arms();
        CHECK(shadow.configure_uniform(true, /*ranks=*/2, /*layers=*/4, 32, 4, pl, arms));

        // Feed rank 0 / layer 0 traffic alongside live_lru; verify live_lru matches live_lru_ref bit-for-bit!
        for (uint32_t step = 0; step < 64; ++step) {
            const std::vector<RoutedExpertHit> hits = {
                {0u, 0u},
                {2u + (step % 5u), 1u},
                {16u + (step % 9u), 2u},
            };
            const auto r_live = live_lru.execute_call(hits);
            const auto r_ref = live_lru_ref.execute_call(hits);
            shadow.observe_call(0, 0, hits, "r0_l0");
            CHECK(r_live.used_prob_mask == r_ref.used_prob_mask);
            CHECK(live_lru.slot_snapshot() == live_lru_ref.slot_snapshot());
        }

        // Verify rank/layer isolation: rank 1 / layer 3 has NEVER received calls -> all slots still empty!
        const auto empty_snap = shadow.arm_slot_snapshot(0, 1, 3);
        for (uint32_t e : empty_snap) CHECK(e == kNoExpert);

        // Multi-threaded concurrent observation + sequence resets across 4 (rank, layer) lanes (TSan clean!).
        std::vector<std::thread> workers;
        for (uint32_t r = 0; r < 2; ++r) {
            for (uint32_t l = 1; l < 3; ++l) {
                workers.emplace_back([&, r, l] {
                    for (uint32_t t = 0; t < 40; ++t) {
                        const std::vector<RoutedExpertHit> hits = {
                            {2u + ((t + r * 3u + l) % 6u), 0u},
                            {16u + ((t + l * 5u) % 10u), 1u},
                        };
                        shadow.observe_call(r, l, hits, "concurrent");
                        if (t == 19u) {
                            shadow.observe_sequence_reset_lane(r, l, "concurrent_reset");
                        }
                    }
                });
            }
        }
        for (auto& th : workers) th.join();

        const auto reps = shadow.reports();
        for (const auto& rep : reps) {
            CHECK(rep.total.calls == 64u + 4u * 40u);
            CHECK(rep.total.sequence_resets == 4u);
            check_metrics_exact_equal(rep.sum_phases(), rep.total);
            CHECK(rep.phases_reconcile());
        }
        // Rank 1 / layer 3 STILL untouched after concurrent writes to layers 1 & 2!
        for (uint32_t e : shadow.arm_slot_snapshot(0, 1, 3)) CHECK(e == kNoExpert);
    }
}

} // namespace

int main() {
    test_default_off_opt_in_and_env_contract();
    test_both_643_counterexamples_exact();
    test_half_life_and_weighting_sweep_multi_hit_traces();
    test_one_slot_cold_eviction_delta_reconciliation();
    test_throw_and_rollback_metrics_reconciliation();
    test_warm_tier_seeding_and_sequence_reset_halves();
    test_safety_protected_slots_tier0_rollback_and_isolation();

    const int checks = g_checks.load(std::memory_order_relaxed);
    const int failures = g_failures.load(std::memory_order_relaxed);
    std::printf("DSV41_SHADOW_EVICTION_643_CPU %s checks=%d failures=%d\n",
                failures == 0 ? "PASS" : "FAIL", checks, failures);
    return failures == 0 ? 0 : 1;
}
