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
    // Observing while disabled is a pure no-op.
    const RoutedExpertHit h{0, 0};
    cmp.observe_call(0, 0, std::span<const RoutedExpertHit>(&h, 1));
    CHECK(cmp.reports().empty());

    set_env_var("B70_DSV41_SHADOW_EVICT", nullptr);
    set_env_var("B70_DSV41_SHADOW_HALF_LIFE", nullptr);
    set_env_var("B70_DSV41_SHADOW_WEIGHT", nullptr);
    CHECK(!parse_dsv41_shadow_eviction_env().enabled);

    set_env_var("B70_DSV41_SHADOW_EVICT", "0");
    CHECK(!parse_dsv41_shadow_eviction_env().enabled);

    set_env_var("B70_DSV41_SHADOW_EVICT", "bogus");
    const auto bad = parse_dsv41_shadow_eviction_env();
    CHECK(!bad.enabled && bad.invalid_flag);

    set_env_var("B70_DSV41_SHADOW_EVICT", "1");
    set_env_var("B70_DSV41_SHADOW_HALF_LIFE", "0");
    const auto bad_hl = parse_dsv41_shadow_eviction_env();
    CHECK(!bad_hl.enabled && bad_hl.invalid_half_life);

    set_env_var("B70_DSV41_SHADOW_HALF_LIFE", "32");
    set_env_var("B70_DSV41_SHADOW_WEIGHT", "row");
    const auto ok = parse_dsv41_shadow_eviction_env();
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
    }
}

// Sweeps half-lives {16, 32, 64, 256} x {DistinctOnce, RowWeighted} across multi-hit
// code/math/prose/phase-flip/reset traces and verifies distinct transfer misses & Tier2 bytes
// are strictly separated from route-hit counts.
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
            // Multi-hit batch: 4 tokens hit Tier0 expert 0, 3 tokens hit hot Tier2 expert, 1 token hits cold scan.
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
        CHECK(pool.slot_for(1) == 0);
        CHECK(pool.slot_for(2) == kNoSlot && pool.expert_in_slot(1) == kNoExpert);
        CHECK(pool.slot_for(3) == kNoSlot && pool.expert_in_slot(2) == kNoExpert);

        // Throwing transfer callback rolls back cleanly via PromotionGuard!
        bool caught = false;
        try {
            (void)pool.execute_call(fail_call, [](uint32_t le, size_t) -> bool {
                if (le == 3u) throw std::runtime_error("DMA copy threw");
                return true;
            });
        } catch (const std::runtime_error&) {
            caught = true;
        }
        CHECK(caught);
        CHECK(pool.slot_for(1) == 0);
        CHECK(pool.slot_for(2) == kNoSlot && pool.expert_in_slot(1) == kNoExpert);
        CHECK(pool.slot_for(3) == kNoSlot && pool.expert_in_slot(2) == kNoExpert);

        // Invalid hit local_expert throws BEFORE mutating any score or slot!
        const uint32_t score1_before = pool.score(1);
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

        // Multi-threaded concurrent observation across 4 (rank, layer) lanes (TSan clean!).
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
                    }
                });
            }
        }
        for (auto& th : workers) th.join();

        const auto reps = shadow.reports();
        for (const auto& rep : reps) {
            CHECK(rep.total.calls == 64u + 4u * 40u);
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
    test_safety_protected_slots_tier0_rollback_and_isolation();

    const int checks = g_checks.load(std::memory_order_relaxed);
    const int failures = g_failures.load(std::memory_order_relaxed);
    std::printf("DSV41_SHADOW_EVICTION_643_CPU %s checks=%d failures=%d\n",
                failures == 0 ? "PASS" : "FAIL", checks, failures);
    return failures == 0 ? 0 : 1;
}
