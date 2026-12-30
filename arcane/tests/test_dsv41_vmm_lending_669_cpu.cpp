// Issue #669 Stage 1: CPU-only DeepSeek-V4.1 2 MiB VMM KV -> Expert Cache Lending Fake VMM
// Ownership Oracle & Adversarial Stress Gate (arcane/include/runtime/dsv41_vmm_lending_governor.hpp).
// Pure C++20 host test — zero SYCL, zero Level Zero, zero GPU, zero edits to deepseek41_graph.hpp.
//
//   g++ -std=c++20 -O2 -g -Wall -Wextra -Werror -pthread -fsanitize=address,undefined
//       -fno-sanitize-recover=all -Iarcane/include -Iarcane/include/runtime
//       arcane/tests/test_dsv41_vmm_lending_669_cpu.cpp -o /tmp/test_dsv41_vmm_lending_669_cpu
//   /tmp/test_dsv41_vmm_lending_669_cpu

#include "runtime/dsv41_vmm_lending_governor.hpp"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace b70::dsv41_vmm_lend;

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

VmmLendingConfig make_4card_128k_cfg(uint32_t total_pages = 40, uint32_t init_kv = 2) {
    VmmLendingConfig cfg{};
    cfg.enabled = true;
    cfg.rank_offloads = true;
    cfg.rank_id = 0;
    cfg.total_kv_vmm_pages = total_pages;
    cfg.initial_kv_committed = init_kv;
    cfg.staging_protected_pages = 2;
    cfg.draft_protected_pages = 1;
    cfg.emergency_reserve_pages = 4;
    cfg.grow_hysteresis_pages = 2;
    cfg.pages_per_expert_slot = 5; // IQ2_XXS complete gate+up+down = 8.701 MiB -> 5 x 2 MiB pages
    cfg.permanent_hot_floor_slots = 4;
    return cfg;
}

void test_default_off_env_and_6card_resident_bypass() {
    Dsv41VmmLendingGovernor def_gov;
    CHECK(!def_gov.enabled());
    CHECK(def_gov.lend_expert_slot(10).status == VmmLendStatus::Disabled);

    // 6-card fully resident control (rank_offloads=false): lending MUST stay bypassed!
    VmmLendingConfig res_cfg = make_4card_128k_cfg();
    res_cfg.rank_offloads = false;
    Dsv41VmmLendingGovernor res_gov;
    CHECK(!res_gov.configure(res_cfg));
    CHECK(!res_gov.enabled());
    CHECK(res_gov.lend_expert_slot(10).status == VmmLendStatus::ResidentLaneNoOffload);

    set_env_var("B70_DSV41_VMM_LEND", nullptr);
    set_env_var("B70_DSV41_VMM_LEND_RESERVE_PAGES", nullptr);
    set_env_var("B70_DSV41_VMM_LEND_HYSTERESIS_PAGES", nullptr);
    CHECK(!parse_dsv41_vmm_lending_env().enabled);

    set_env_var("B70_DSV41_VMM_LEND", "bogus");
    CHECK(parse_dsv41_vmm_lending_env().invalid_flag);

    set_env_var("B70_DSV41_VMM_LEND", "1");
    set_env_var("B70_DSV41_VMM_LEND_RESERVE_PAGES", "6");
    set_env_var("B70_DSV41_VMM_LEND_HYSTERESIS_PAGES", "3");
    const auto ok = parse_dsv41_vmm_lending_env();
    CHECK(ok.enabled && ok.emergency_reserve_pages == 6u && ok.grow_hysteresis_pages == 3u);

    set_env_var("B70_DSV41_VMM_LEND", nullptr);
    set_env_var("B70_DSV41_VMM_LEND_RESERVE_PAGES", nullptr);
    set_env_var("B70_DSV41_VMM_LEND_HYSTERESIS_PAGES", nullptr);
}

// Growth, shrink, prefix restore, restart, no-headroom hysteresis, hot-floor protection,
// and zero-on-alloc for every reclaimed KV page!
void test_growth_shrink_prefix_restore_restart_and_hot_floor() {
    // 40 total pages, 2 initially KvCommitted -> 38 Free.
    // Protected floor + hysteresis = 2(staging) + 1(draft) + 4(reserve) + 2(hysteresis) = 9 pages.
    // Max lendable pages = 38 - 9 = 29 -> 5 whole 5-page IQ2_XXS expert slots (25 pages lent, 13 Free left).
    Dsv41VmmLendingGovernor gov(make_4card_128k_cfg(40, 2));
    CHECK(gov.enabled());
    CHECK(gov.all_kv_committed_pages_zeroed());

    std::vector<LendSlotResult> lent;
    for (uint32_t i = 0; i < 5; ++i) {
        auto r = gov.lend_expert_slot(100 + i);
        CHECK(r.status == VmmLendStatus::Ok && r.handle.valid());
        CHECK(r.page_tokens.size() == 5u);
        lent.push_back(std::move(r));
    }
    // 6th slot needs 5 pages + 9 protected_floor = 14 > 13 Free -> NoHeadroom (protected exclusions intact!).
    CHECK(gov.lend_expert_slot(105).status == VmmLendStatus::NoHeadroom);
    {
        const auto st = gov.stats();
        CHECK(st.kv_committed_pages == 2u);
        CHECK(st.published_pages == 25u);
        CHECK(st.free_pages == 13u);
        CHECK(st.permanent_hot_slots == 4u);
        CHECK(st.lent_published_slots == 5u);
        CHECK(st.no_headroom_refusals == 1u);
    }

    // Permanent hot-expert floor slot CANNOT be revoked!
    const auto hot0 = gov.hot_floor_slot_handle(0);
    CHECK(hot0.has_value() && hot0->permanent_hot);
    CHECK(gov.revoke_lent_slot(*hot0) == VmmLendStatus::HotFloorProtected);
    CHECK(gov.stats().hot_floor_refusals == 1u);

    // Prefix restore / KV growth from 2 -> 30 committed KV pages:
    // Automatically reclaims 3 LRU lent slots (15 pages + 13 Free = 28 >= 28 needed), ZEROES all 28 new KV pages!
    CHECK(gov.grow_kv_committed(30) == VmmLendStatus::Ok);
    CHECK(gov.all_kv_committed_pages_zeroed());
    {
        const auto st = gov.stats();
        CHECK(st.kv_committed_pages == 30u);
        CHECK(st.lent_published_slots == 2u); // 3 revoked, 2 survived!
        CHECK(st.permanent_hot_slots == 4u);  // hot floor untouched!
        CHECK(st.total_kv_pages_zeroed == 28u);
    }
    // Revoked slot 0's page tokens & handle MUST now fail closed with StaleEpoch!
    CHECK(gov.validate_page_token(lent[0].page_tokens[0]) == VmmLendStatus::StaleEpoch);
    CHECK(gov.revoke_lent_slot(lent[0].handle) == VmmLendStatus::StaleEpoch);

    // Shrink KV back down 30 -> 2 -> frees 28 pages cleanly so lending can regrow!
    CHECK(gov.grow_kv_committed(2) == VmmLendStatus::Ok);
    CHECK(gov.stats().kv_committed_pages == 2u);
    CHECK(gov.lend_expert_slot(200).status == VmmLendStatus::Ok);

    // Restart bumps generation -> ALL prior handles from previous generation fail closed as ForeignGovernor!
    CHECK(gov.restart(4));
    CHECK(gov.stats().kv_committed_pages == 4u);
    CHECK(gov.stats().lent_published_slots == 0u);
    CHECK(gov.revoke_lent_slot(lent[4].handle) == VmmLendStatus::ForeignGovernor);
    gov.shutdown();
}

// Batch pinning, non-quiescent refusal, dual compute + BCS producer fence verification,
// partial map/load/import/unmap/zero failure rollbacks, stale epoch & foreign-governor rejection, and TSan!
void test_pins_dual_fences_fault_rollbacks_foreign_and_tsan() {
    // 1. Batch pinning + non-quiescent refusal + dual compute & BCS fence verification!
    {
        Dsv41VmmLendingGovernor gov(make_4card_128k_cfg(30, 2));
        auto s0 = gov.lend_expert_slot(50);
        auto s1 = gov.lend_expert_slot(51);
        CHECK(s0.status == VmmLendStatus::Ok && s1.status == VmmLendStatus::Ok);
        const auto hot0 = *gov.hot_floor_slot_handle(0);

        // Pin batch of 3 routed experts (hot0 + lent s0 + lent s1) atomically!
        const std::vector<PublishedSlotHandle> batch = {hot0, s0.handle, s1.handle};
        auto pin = gov.pin_routed_expert_batch(batch);
        CHECK(pin.status == VmmLendStatus::Ok && pin.lease.valid());
        CHECK(pin.lease.pinned_slot_count() == 3u);
        CHECK(pin.lease.pinned_page_count() == 10u); // 5 + 5 lent pages (hot0 is Tier-0!)

        // Cannot lend, revoke, or resize KV while batch pin lease is active!
        CHECK(gov.lend_expert_slot(52).status == VmmLendStatus::NotQuiescent);
        CHECK(gov.revoke_lent_slot(s0.handle) == VmmLendStatus::NotQuiescent);
        CHECK(gov.grow_kv_committed(25) == VmmLendStatus::NotQuiescent);

        // Record BOTH compute fence (seq 10) and BCS copy fence (seq 7) on s0, then release batch pin.
        CHECK(gov.record_producer_fences(s0.handle, /*compute=*/10, /*bcs=*/7) == VmmLendStatus::Ok);
        pin.lease.reset();

        // Active batch flag also blocks revocation (NotQuiescent).
        gov.set_active_batch(true);
        CHECK(gov.revoke_lent_slot(s0.handle) == VmmLendStatus::NotQuiescent);
        gov.set_active_batch(false);

        // Compute complete (10) but BCS incomplete (6 < 7) -> MUST REFUSE FenceNotCompleted!
        gov.advance_completed_fences(10, 6);
        CHECK(gov.revoke_lent_slot(s0.handle) == VmmLendStatus::FenceNotCompleted);

        // BCS complete (7) but test another slot with compute incomplete -> MUST REFUSE FenceNotCompleted!
        CHECK(gov.record_producer_fences(s1.handle, /*compute=*/15, /*bcs=*/7) == VmmLendStatus::Ok);
        gov.advance_completed_fences(10, 7);
        CHECK(gov.revoke_lent_slot(s1.handle) == VmmLendStatus::FenceNotCompleted);

        // s0 now has BOTH compute(10>=10) AND BCS(7>=7) complete -> revocation succeeds!
        CHECK(gov.revoke_lent_slot(s0.handle) == VmmLendStatus::Ok);
        CHECK(gov.validate_page_token(s0.page_tokens[0]) == VmmLendStatus::StaleEpoch);
        gov.shutdown();
    }

    // 2. Partial map / load / import / cancel / unmap / zero failure fail-closed rollbacks!
    {
        std::atomic<int> map_fail_at{-1};
        std::atomic<int> load_fail_at{-1};
        std::atomic<bool> import_fail{false};
        std::atomic<int> unmap_fail_at{-1};
        std::atomic<int> zero_fail_at{-1};
        std::atomic<int> map_calls{0}, load_calls{0}, unmap_calls{0}, zero_calls{0};

        FakeVmmOps ops{};
        ops.map_page = [&](uint32_t, uint64_t) { return map_calls.fetch_add(1) != map_fail_at.load(); };
        ops.load_expert_page = [&](uint32_t, uint32_t, uint32_t) { return load_calls.fetch_add(1) != load_fail_at.load(); };
        ops.import_handle = [&](uint32_t, uint64_t) { return !import_fail.load(); };
        ops.unmap_page = [&](uint32_t, uint64_t) { return unmap_calls.fetch_add(1) != unmap_fail_at.load(); };
        ops.zero_page = [&](uint32_t) { return zero_calls.fetch_add(1) != zero_fail_at.load(); };

        Dsv41VmmLendingGovernor gov(make_4card_128k_cfg(25, 2), ops);
        const uint32_t free0 = gov.stats().free_pages;

        // (a) Partial map failure on 3rd page -> rolls back pages 0..1 to Free cleanly!
        map_calls = 0; map_fail_at = 2;
        CHECK(gov.lend_expert_slot(60).status == VmmLendStatus::MapFailed);
        CHECK(gov.stats().free_pages == free0 && gov.stats().lent_published_slots == 0);
        map_fail_at = -1;

        // (b) Partial load failure on 4th page -> unmaps & rolls back all 5 pages to Free cleanly!
        load_calls = 0; load_fail_at = 3;
        CHECK(gov.lend_expert_slot(61).status == VmmLendStatus::LoadFailed);
        CHECK(gov.stats().free_pages == free0 && gov.stats().lent_published_slots == 0);
        load_fail_at = -1;

        // (c) Import failure after all 5 pages loaded -> unmaps & rolls back all 5 pages to Free cleanly!
        import_fail = true;
        CHECK(gov.lend_expert_slot(62).status == VmmLendStatus::ImportFailed);
        CHECK(gov.stats().free_pages == free0 && gov.stats().lent_published_slots == 0);
        import_fail = false;

        // (d) Cancellation mid-lend -> rolls back all pages to Free cleanly!
        gov.request_cancel();
        CHECK(gov.lend_expert_slot(63).status == VmmLendStatus::Cancelled);
        gov.clear_cancel();
        CHECK(gov.stats().free_pages == free0);

        // (e) Partial unmap failure on revocation: 1 page stays fail-closed in Removing (NEVER handed to KV!),
        //     4 unmapped pages return to Free; retry_removing_pages() recovers once unmap succeeds!
        auto ok_slot = gov.lend_expert_slot(64);
        CHECK(ok_slot.status == VmmLendStatus::Ok);
        unmap_calls = 0; unmap_fail_at = 2;
        CHECK(gov.revoke_lent_slot(ok_slot.handle) == VmmLendStatus::UnmapFailed);
        CHECK(gov.stats().removing_pages == 1u);
        CHECK(gov.stats().free_pages == free0 - 1u);
        CHECK(gov.stats().unmap_failure_retentions >= 1u);
        // Retry while unmap is fixed -> Removing page returns cleanly to Free!
        unmap_fail_at = -1;
        CHECK(gov.retry_removing_pages() == VmmLendStatus::Ok);
        CHECK(gov.stats().removing_pages == 0u && gov.stats().free_pages == free0);

        // (f) Zero-page failure during grow_kv_committed -> atomic rollback, 0 unzeroed pages committed!
        zero_calls = 0; zero_fail_at = 2;
        CHECK(gov.grow_kv_committed(6) == VmmLendStatus::ZeroFailed);
        CHECK(gov.stats().kv_committed_pages == 2u);
        CHECK(gov.all_kv_committed_pages_zeroed());
        zero_fail_at = -1;
        CHECK(gov.grow_kv_committed(6) == VmmLendStatus::Ok);
        CHECK(gov.stats().kv_committed_pages == 6u && gov.all_kv_committed_pages_zeroed());
        gov.shutdown();
    }

    // 3. Two-governor foreign-handle rejection across ALL APIs with zero state mutations!
    {
        Dsv41VmmLendingGovernor gov_a(make_4card_128k_cfg(25, 2));
        Dsv41VmmLendingGovernor gov_b(make_4card_128k_cfg(25, 2));
        auto sa = gov_a.lend_expert_slot(70);
        auto sb = gov_b.lend_expert_slot(71);
        CHECK(sa.status == VmmLendStatus::Ok && sb.status == VmmLendStatus::Ok);
        const auto st_b0 = gov_b.stats();

        const std::vector<PublishedSlotHandle> foreign_batch = {sa.handle};
        CHECK(gov_b.pin_routed_expert_batch(foreign_batch).status == VmmLendStatus::ForeignGovernor);
        CHECK(gov_b.record_producer_fences(sa.handle, 1, 1) == VmmLendStatus::ForeignGovernor);
        CHECK(gov_b.revoke_lent_slot(sa.handle) == VmmLendStatus::ForeignGovernor);

        const auto st_b1 = gov_b.stats();
        CHECK(st_b1.foreign_handle_rejections == st_b0.foreign_handle_rejections + 3u);
        CHECK(st_b1.lent_published_slots == st_b0.lent_published_slots);
        CHECK(st_b1.free_pages == st_b0.free_pages);
        gov_a.shutdown();
        gov_b.shutdown();
    }

    // 4. Multi-thread TSan concurrency stress: 6 threads pinning, advancing fences, validating tokens!
    {
        Dsv41VmmLendingGovernor gov(make_4card_128k_cfg(40, 2));
        auto s0 = gov.lend_expert_slot(80);
        auto s1 = gov.lend_expert_slot(81);
        CHECK(s0.status == VmmLendStatus::Ok && s1.status == VmmLendStatus::Ok);

        std::vector<std::thread> threads;
        for (uint64_t t = 0; t < 6; ++t) {
            threads.emplace_back([&, t] {
                for (uint64_t r = 1; r <= 30; ++r) {
                    const std::vector<PublishedSlotHandle> b = {s0.handle, s1.handle};
                    auto p = gov.pin_routed_expert_batch(b);
                    CHECK(p.status == VmmLendStatus::Ok);
                    CHECK(gov.record_producer_fences(s0.handle, t * 100 + r, t * 100 + r) == VmmLendStatus::Ok);
                    CHECK(gov.validate_page_token(s0.page_tokens[0]) == VmmLendStatus::Ok);
                    gov.advance_completed_fences(t * 100 + r, t * 100 + r);
                }
            });
        }
        for (auto& th : threads) th.join();
        CHECK(gov.stats().active_batch_pins == 0u);
        gov.advance_completed_fences(1000, 1000);
        CHECK(gov.revoke_lent_slot(s0.handle) == VmmLendStatus::Ok);
        CHECK(gov.revoke_lent_slot(s1.handle) == VmmLendStatus::Ok);
        gov.shutdown();
    }
}

} // namespace

int main() {
    test_default_off_env_and_6card_resident_bypass();
    test_growth_shrink_prefix_restore_restart_and_hot_floor();
    test_pins_dual_fences_fault_rollbacks_foreign_and_tsan();

    const int checks = g_checks.load(std::memory_order_relaxed);
    const int failures = g_failures.load(std::memory_order_relaxed);
    std::printf("DSV41_VMM_LENDING_669_CPU %s checks=%d failures=%d\n",
                failures == 0 ? "PASS" : "FAIL", checks, failures);
    return failures == 0 ? 0 : 1;
}
