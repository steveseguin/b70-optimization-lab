// Host-only CPU test & Stage 1 screen for runtime/moe_exclusive_tier_cache.hpp (issue #584).
// Verifies strict VRAM xor PinnedHost xor NVMe exclusivity, foreground demand preemption over
// background backfill, pre-allocated quarantine splices, pending failed-free byte charging,
// monotonic lease_seq/incarnation ABA guards, and 4-thread TSan concurrency.
//
// Build: g++ / clang++ -O2 -std=c++20 -Wall -Wextra -Werror -pthread -fsanitize=address,undefined
//        -Iarcane/include -Iarcane/include/runtime arcane/tests/test_moe_exclusive_tier_cache_584_cpu.cpp
#include "runtime/moe_exclusive_tier_cache.hpp"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <thread>
#include <vector>

namespace {

int g_checks = 0;
int g_failures = 0;

void check(bool ok, const char* msg) {
    ++g_checks;
    if (!ok) {
        ++g_failures;
        std::fprintf(stderr, "FAIL: %s\n", msg);
    }
}

void test_env_and_validation() {
    using namespace b70::moe_tier;
    auto c0 = parse_exclusive_tier_cache_env(nullptr, nullptr);
    check(!c0.enabled && !c0.invalid_env, "#584 env: nullptr defaults OFF");
    auto c1 = parse_exclusive_tier_cache_env("0", "4");
    check(!c1.enabled && !c1.invalid_env && c1.max_inflight_backfill == 4u, "#584 env: explicit OFF");
    auto c2 = parse_exclusive_tier_cache_env("1", "3");
    check(c2.enabled && !c2.invalid_env && c2.max_inflight_backfill == 3u, "#584 env: explicit ON");
    auto b1 = parse_exclusive_tier_cache_env("maybe", nullptr);
    check(!b1.enabled && b1.invalid_env, "#584 env: invalid flag fails closed");
    auto b2 = parse_exclusive_tier_cache_env("1", "999");
    check(!b2.enabled && b2.invalid_env, "#584 env: out-of-range backfill cap fails closed");

    bool threw = false;
    try { ExclusiveTierCache bad(ExclusiveTierConfig{0, 1024, 4096, 4096, 2}); }
    catch (const std::invalid_argument&) { threw = true; }
    check(threw, "#584 validation: zero experts rejected");
}

void test_exclusive_residency_and_demand_preemption() {
    using namespace b70::moe_tier;
    // 16 experts, 1 MiB each; VRAM holds 4, Host holds 4 (total unique exclusive = 8, NEVER duplicated!).
    ExclusiveTierCache cache(ExclusiveTierConfig{16u, 1ull << 20, 4ull << 20, 4ull << 20, 2u});

    // 1. Backfill experts 0..3 into PinnedHost.
    for (uint32_t e = 0; e < 4; ++e) {
        auto [st, lease] = cache.begin_migration(e, Tier::PinnedHost, WorkPriority::BackgroundBackfill);
        check(st == LeaseStatus::Ok && lease.dst_tier == Tier::PinnedHost, "#584 excl: host backfill begins");
        check(cache.commit_migration(lease, [](uint64_t) {}) == LeaseStatus::Ok, "#584 excl: host backfill commits");
    }
    auto s1 = cache.stats();
    check(s1.vram_resident == 0 && s1.host_resident == 4 && s1.uniqueness_violations == 0,
          "#584 excl: 4 experts in Host, 0 in VRAM, 0 duplicates");

    // 2. Promote expert 0 from PinnedHost -> VRAM: MUST remove expert 0 from PinnedHost (strict XOR!).
    {
        auto [st, lease] = cache.begin_migration(0u, Tier::Vram, WorkPriority::ForegroundDemand);
        check(st == LeaseStatus::Ok && lease.src_tier == Tier::PinnedHost && lease.dst_tier == Tier::Vram,
              "#584 excl: promote 0 Host->VRAM");
        check(cache.commit_migration(lease, [](uint64_t) {}) == LeaseStatus::Ok, "#584 excl: commit 0->VRAM");
    }
    auto s2 = cache.stats();
    check(s2.vram_resident == 1 && s2.host_resident == 3 && s2.uniqueness_violations == 0,
          "#584 excl: promoting 0 Host->VRAM freed its Host slot (1 VRAM + 3 Host, 0 dup)");
    check(cache.lookup_and_touch(0u) == Tier::Vram, "#584 excl: expert 0 hits in VRAM");

    // 3. Attempting to backfill expert 0 (already in VRAM!) into PinnedHost MUST refuse AlreadyResident!
    {
        auto [st, _] = cache.begin_migration(0u, Tier::PinnedHost, WorkPriority::BackgroundBackfill);
        check(st == LeaseStatus::AlreadyResident, "#584 excl: refuses duplicating VRAM expert into Host");
    }

    // 4. Fill remaining 3 VRAM slots with experts 4, 5, 6, then promote 7 -> evicts LRU VRAM expert
    //    and demotes it exclusively into the free PinnedHost slot (0 duplicates!).
    for (uint32_t e : {4u, 5u, 6u}) {
        auto [st, l] = cache.begin_migration(e, Tier::Vram, WorkPriority::ForegroundDemand);
        check(st == LeaseStatus::Ok && cache.commit_migration(l, [](uint64_t) {}) == LeaseStatus::Ok,
              "#584 excl: fill VRAM slots");
    }
    // Touch 4, 5, 6 so expert 0 is the oldest LRU in VRAM.
    (void)cache.lookup_and_touch(4u);
    (void)cache.lookup_and_touch(5u);
    (void)cache.lookup_and_touch(6u);
    {
        auto [st, l] = cache.begin_migration(7u, Tier::Vram, WorkPriority::ForegroundDemand, true);
        check(st == LeaseStatus::Ok && l.evicted_expert_id == 0 && l.demote_evicted_to_host,
              "#584 excl: evicting VRAM LRU 0 demotes exclusively to free Host slot");
        check(cache.commit_migration(l, [](uint64_t) {}) == LeaseStatus::Ok, "#584 excl: demote commit ok");
    }
    auto s3 = cache.stats();
    check(s3.vram_resident == 4 && s3.host_resident == 4 && s3.uniqueness_violations == 0,
          "#584 excl: full 8/16 unique resident (4 VRAM + 4 Host, 0 duplicates!)");
    check(cache.lookup_and_touch(0u) == Tier::PinnedHost && cache.lookup_and_touch(7u) == Tier::Vram,
          "#584 excl: evicted 0 moved to Host, promoted 7 moved to VRAM");

    // 5. Foreground demand-priority preemption over background backfill queue.
    cache.enqueue_backfill(8u, Tier::PinnedHost);
    cache.enqueue_backfill(9u, Tier::PinnedHost);
    cache.enqueue_demand(10u);

    // Background migration MUST yield PreemptedByDemand while demand queue is non-empty!
    {
        auto [st, _] = cache.begin_migration(8u, Tier::PinnedHost, WorkPriority::BackgroundBackfill);
        check(st == LeaseStatus::PreemptedByDemand, "#584 preemption: background backfill yields to queued demand");
    }
    auto w0 = cache.pop_next_work();
    check(w0.has_value() && w0->priority == WorkPriority::ForegroundDemand && w0->expert_id == 10u,
          "#584 preemption: pop_next_work drains foreground demand BEFORE background backfill");
    auto w1 = cache.pop_next_work();
    check(w1.has_value() && w1->priority == WorkPriority::BackgroundBackfill && w1->expert_id == 8u,
          "#584 preemption: background backfill resumes once demand queue drains");
}

void test_fence_quarantine_failed_free_bytes_and_aba() {
    using namespace b70::moe_tier;
    ExclusiveTierCache cache(ExclusiveTierConfig{8u, 2ull << 20, 4ull << 20, 4ull << 20, 2u}); // 2 VRAM, 2 Host (2 MiB each)

    // 1. DMA fence failure during commit quarantines destination slot & refuses reuse until fence drains!
    auto [st0, lease0] = cache.begin_migration(0u, Tier::Vram, WorkPriority::ForegroundDemand);
    check(st0 == LeaseStatus::Ok, "#584 fence: begin 0->VRAM");
    const auto c_fail = cache.commit_migration(lease0, [](uint64_t) { throw std::runtime_error("DMA fence timeout"); });
    check(c_fail == LeaseStatus::FenceQuarantined, "#584 fence: failed DMA wait quarantines slot");
    auto st_after = cache.stats();
    check(st_after.vram_quarantined == 1 && st_after.vram_resident == 0 && st_after.uniqueness_violations == 0,
          "#584 fence: 1 VRAM slot quarantined, expert stays safely detached");

    // 2. Stale ABA replay of already-aborted lease0 MUST fail closed with StaleLease!
    check(cache.commit_migration(lease0, [](uint64_t) {}) == LeaseStatus::StaleLease,
          "#584 aba: stale lease replay rejected fail-closed");
    check(cache.stats().stale_aba_rejections >= 1u, "#584 aba: rejection counter incremented");

    // 3. Reclaim with failing free_fn MUST keep slot quarantined AND charge pending_failed_free_vram_bytes!
    const size_t r0 = cache.try_reclaim_quarantined(
        [](uint64_t) {},
        [](Tier, uint32_t) { throw std::runtime_error("free failed"); });
    check(r0 == 0u, "#584 failed-free: failed free does not reclaim slot");
    auto st_ff = cache.stats();
    check(st_ff.vram_quarantined == 1 && st_ff.pending_failed_free_vram_bytes == (2ull << 20),
          "#584 failed-free: 2 MiB charged to pending_failed_free_vram_bytes");

    // Fill the only remaining unquarantined VRAM slot (1 of 2); attempting a 2nd concurrent VRAM migration fails NoCapacity!
    auto [st1, lease1] = cache.begin_migration(1u, Tier::Vram, WorkPriority::ForegroundDemand);
    check(st1 == LeaseStatus::Ok, "#584 failed-free: remaining 1 unquarantined slot usable");
    auto [st2, _] = cache.begin_migration(2u, Tier::Vram, WorkPriority::ForegroundDemand);
    check(st2 == LeaseStatus::NoCapacity, "#584 failed-free: quarantined slot cannot be overwritten/reused!");
    check(cache.commit_migration(lease1, [](uint64_t) {}) == LeaseStatus::Ok, "#584 failed-free: commit 1 ok");

    // 4. Once free succeeds, slot reclaims cleanly and pending_failed_free_vram_bytes drops back to 0!
    const size_t r1 = cache.try_reclaim_quarantined([](uint64_t) {}, [](Tier, uint32_t) {});
    check(r1 == 1u && cache.stats().vram_quarantined == 0 && cache.stats().pending_failed_free_vram_bytes == 0u,
          "#584 failed-free: retry reclaimed slot and cleared pending failed-free bytes");
}

void test_analytical_screen_nemochonk_and_dsv41_turind8() {
    using namespace b70::moe_tier;
    constexpr uint64_t kGiB = 1ull << 30;
    // 1. NemoChonk-Nano-95B-A7B: 14,336 experts (44.6 GiB -> ~3.3408 MiB/expert = 47,888,883,712 / 14,336).
    constexpr uint32_t kNemoExperts = 14336u;
    constexpr uint64_t kNemoExpBytes = (44600ull * (1ull << 20)) / kNemoExperts; // ~3.26 MiB
    const auto nemo_117g = compute_exclusive_vs_inclusive_residency(
        kNemoExperts, kNemoExpBytes, 24400ull << 20, 44600ull << 20);
    const auto nemo_24g_host = compute_exclusive_vs_inclusive_residency(
        kNemoExperts, kNemoExpBytes, 24400ull << 20, 20200ull << 20);
    // 2. DeepSeek-V4.1 on 6x B70 + TurinD8 15 GiB host RAM (strictly bounded! ~9 GiB safe Tier-1 RAM after OS/bounce):
    //    ~61 MoE layers x 256 experts = 15,616 experts (~220 GiB Q4/MXFP4 -> ~14.76 MiB/expert; 6x B70 VRAM ~156 GiB).
    constexpr uint32_t kDsvExperts = 15616u;
    constexpr uint64_t kDsvExpBytes = (220ull * kGiB) / kDsvExperts;
    const auto dsv_turin15g = compute_exclusive_vs_inclusive_residency(
        kDsvExperts, kDsvExpBytes, 156ull * kGiB, 9ull * kGiB);

    std::printf("=== #584 Exclusive vs Inclusive MoE Tier Residency Analytical Screen ===\n");
    std::printf("  NemoChonk 1xB70 + 117GiB host (24.4GiB VRAM, 44.6GiB RAM): incl=%u (%.1f%%, dup=%.2fGiB) | excl=%u (%.1f%%, dup=0)\n",
                nemo_117g.inclusive_unique_resident, nemo_117g.inclusive_coverage_pct,
                static_cast<double>(nemo_117g.inclusive_duplicated_bytes) / double(kGiB),
                nemo_117g.exclusive_unique_resident, nemo_117g.exclusive_coverage_pct);
    std::printf("  NemoChonk 1xB70 + 20.2GiB RAM (tight host):                incl=%u (%.1f%%, dup=%.2fGiB) | excl=%u (%.1f%%, +%u unique!)\n",
                nemo_24g_host.inclusive_unique_resident, nemo_24g_host.inclusive_coverage_pct,
                static_cast<double>(nemo_24g_host.inclusive_duplicated_bytes) / double(kGiB),
                nemo_24g_host.exclusive_unique_resident, nemo_24g_host.exclusive_coverage_pct,
                nemo_24g_host.gained_unique_experts);
    std::printf("  DSV4.1 6xB70 + TurinD8 15GiB host (156GiB VRAM, 9GiB T1):  incl=%u (%.1f%%, dup=%.2fGiB) | excl=%u (%.1f%%, +%u unique!)\n",
                dsv_turin15g.inclusive_unique_resident, dsv_turin15g.inclusive_coverage_pct,
                static_cast<double>(dsv_turin15g.inclusive_duplicated_bytes) / double(kGiB),
                dsv_turin15g.exclusive_unique_resident, dsv_turin15g.exclusive_coverage_pct,
                dsv_turin15g.gained_unique_experts);

    check(nemo_117g.inclusive_duplicated_bytes > (23ull * kGiB) && nemo_117g.exclusive_duplicated_bytes == 0u,
          "#584 analytical: NemoChonk exclusive eliminates >23 GiB of VRAM+RAM duplication");
    check(nemo_24g_host.gained_unique_experts > 6000u && nemo_24g_host.exclusive_coverage_pct > 99.9,
          "#584 analytical: NemoChonk tight-host reaches 100% unique coverage exclusively");
    check(dsv_turin15g.gained_unique_experts > 600u && dsv_turin15g.exclusive_duplicated_bytes == 0u,
          "#584 analytical: DSV4.1 TurinD8 15GiB host turns 9GiB Tier-1 into 100% unique non-VRAM experts");
}

void test_concurrent_tsan() {
    using namespace b70::moe_tier;
    ExclusiveTierCache cache(ExclusiveTierConfig{64u, 1ull << 20, 12ull << 20, 16ull << 20, 4u});
    std::atomic<uint64_t> commits{0};
    std::vector<std::thread> threads;
    for (int t = 0; t < 4; ++t) {
        threads.emplace_back([&, t] {
            for (int iter = 0; iter < 60; ++iter) {
                const uint32_t e = static_cast<uint32_t>((t * 17 + iter * 7) % 64);
                (void)cache.lookup_and_touch(e);
                const Tier dst = ((t + iter) & 1) ? Tier::Vram : Tier::PinnedHost;
                const WorkPriority pr = (dst == Tier::Vram) ? WorkPriority::ForegroundDemand : WorkPriority::BackgroundBackfill;
                auto [st, lease] = cache.begin_migration(e, dst, pr);
                if (st == LeaseStatus::Ok) {
                    if ((iter % 19) == 0) {
                        cache.abort_migration_noexcept(lease, /*fence_unknown=*/true);
                        cache.try_reclaim_quarantined([](uint64_t) {}, [](Tier, uint32_t) {});
                    } else if (cache.commit_migration(lease, [](uint64_t) {}) == LeaseStatus::Ok) {
                        commits.fetch_add(1u, std::memory_order_relaxed);
                    }
                }
            }
        });
    }
    for (auto& th : threads) th.join();
    cache.try_reclaim_quarantined([](uint64_t) {}, [](Tier, uint32_t) {});
    const auto st = cache.stats();
    check(commits.load() > 20u && st.uniqueness_violations == 0u &&
              st.vram_quarantined == 0u && st.host_quarantined == 0u,
          "#584 tsan-concurrent: 4-thread migrations/quarantines preserve 0 uniqueness violations");
}

} // namespace

int main() {
    try {
        test_env_and_validation();
        test_exclusive_residency_and_demand_preemption();
        test_fence_quarantine_failed_free_bytes_and_aba();
        test_analytical_screen_nemochonk_and_dsv41_turind8();
        test_concurrent_tsan();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "UNEXPECTED EXCEPTION: %s\n", e.what());
        ++g_failures;
    }
    if (g_failures == 0) {
        std::printf("CPU_MOE_EXCLUSIVE_TIER_CACHE_584 PASS checks=%d failures=%d\n", g_checks, g_failures);
        return 0;
    }
    std::printf("CPU_MOE_EXCLUSIVE_TIER_CACHE_584 FAIL checks=%d failures=%d\n", g_checks, g_failures);
    return 1;
}
