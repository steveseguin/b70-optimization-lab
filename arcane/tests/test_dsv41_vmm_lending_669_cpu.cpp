// Issue #669 Stage 1: CPU-only DeepSeek-V4.1 2 MiB VMM KV -> Expert Cache Lending Fake VMM
// Ownership Oracle & Adversarial Stress Gate (arcane/include/runtime/dsv41_vmm_lending_governor.hpp).
// Pure C++20 host test — zero SYCL, zero Level Zero, zero GPU, zero edits to deepseek41_graph.hpp.
//
//   g++ -std=c++20 -O2 -g -Wall -Wextra -Werror -pthread -fsanitize=address,undefined
//       -fno-sanitize-recover=all -Iarcane/include -Iarcane/include/runtime
//       arcane/tests/test_dsv41_vmm_lending_669_cpu.cpp -o /tmp/test_dsv41_vmm_lending_669_cpu
//   /tmp/test_dsv41_vmm_lending_669_cpu

#include "runtime/dsv41_vmm_lending_governor.hpp"

#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <new>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

// Thread-local scoped global operator new allocation-fault injector for proving zero-allocation,
// strictly-noexcept post-map and post-import boundaries under real `std::bad_alloc` faults.
namespace alloc_fault_detail {

thread_local bool g_armed = false;
thread_local int g_fail_after = 0;
thread_local int g_alloc_count = 0;
thread_local int g_fail_count = 0;

struct ScopedAllocFault {
    bool prev_armed;
    int prev_fail_after;
    int prev_alloc_count;
    int prev_fail_count;

    explicit ScopedAllocFault(int fail_after = 0, bool arm_now = true) noexcept
        : prev_armed(g_armed),
          prev_fail_after(g_fail_after),
          prev_alloc_count(g_alloc_count),
          prev_fail_count(g_fail_count) {
        g_fail_after = fail_after;
        g_alloc_count = 0;
        g_fail_count = 0;
        g_armed = arm_now;
    }

    ~ScopedAllocFault() noexcept {
        g_armed = prev_armed;
        g_fail_after = prev_fail_after;
        g_alloc_count = prev_alloc_count;
        g_fail_count = prev_fail_count;
    }

    ScopedAllocFault(const ScopedAllocFault&) = delete;
    ScopedAllocFault& operator=(const ScopedAllocFault&) = delete;

    static void arm(int fail_after = 0) noexcept {
        g_fail_after = fail_after;
        g_alloc_count = 0;
        g_fail_count = 0;
        g_armed = true;
    }
    static void disarm() noexcept { g_armed = false; }
    static int alloc_count() noexcept { return g_alloc_count; }
    static int fail_count() noexcept { return g_fail_count; }
};

inline void* checked_alloc(std::size_t n) {
    if (g_armed) {
        ++g_alloc_count;
        if (g_fail_after <= 0) {
            ++g_fail_count;
            throw std::bad_alloc();
        }
        --g_fail_after;
    }
    void* p = std::malloc(n == 0 ? 1 : n);
    if (!p) throw std::bad_alloc();
    return p;
}

} // namespace alloc_fault_detail

void* operator new(std::size_t n) {
    return alloc_fault_detail::checked_alloc(n);
}
void* operator new[](std::size_t n) {
    return alloc_fault_detail::checked_alloc(n);
}
void* operator new(std::size_t n, const std::nothrow_t&) noexcept {
    try {
        return alloc_fault_detail::checked_alloc(n);
    } catch (...) {
        return nullptr;
    }
}
void* operator new[](std::size_t n, const std::nothrow_t&) noexcept {
    try {
        return alloc_fault_detail::checked_alloc(n);
    } catch (...) {
        return nullptr;
    }
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, const std::nothrow_t&) noexcept { std::free(p); }
void operator delete[](void* p, const std::nothrow_t&) noexcept { std::free(p); }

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

    // Prefix restore / KV growth from 2 -> 25 committed KV pages:
    // Physical non-KV exclusion floor is 2(staging) + 1(draft) + 4(emergency) = 7 pages.
    // Need 23 more KV pages + 7 protected free = 30 Free; currently 13 Free -> reclaims 4 LRU lent slots
    // (+20 pages = 33 Free >= 30), leaves 1 lent slot surviving + 10 Free >= 7 protected, ZEROES all 23 new KV pages!
    CHECK(gov.grow_kv_committed(25) == VmmLendStatus::Ok);
    CHECK(gov.all_kv_committed_pages_zeroed());
    {
        const auto st = gov.stats();
        CHECK(st.kv_committed_pages == 25u);
        CHECK(st.lent_published_slots == 1u); // 4 revoked, 1 survived!
        CHECK(st.free_pages == 10u);          // >= 7 physical exclusion floor!
        CHECK(st.permanent_hot_slots == 4u);  // hot floor untouched!
        CHECK(st.total_kv_pages_zeroed == 23u);
    }
    // Attempting to grow KV past total - physical_non_kv_floor (40 - 7 = 33 -> 34 fails!)
    // MUST refuse NoHeadroom without reclaiming protected staging/draft/emergency pages!
    CHECK(gov.grow_kv_committed(34) == VmmLendStatus::NoHeadroom);
    CHECK(gov.stats().kv_committed_pages == 25u);
    CHECK(gov.stats().lent_published_slots == 1u);

    // Revoked slot 0's page tokens & handle MUST now fail closed with StaleEpoch!
    CHECK(gov.validate_page_token(lent[0].page_tokens[0]) == VmmLendStatus::StaleEpoch);
    CHECK(gov.revoke_lent_slot(lent[0].handle) == VmmLendStatus::StaleEpoch);

    // Shrink KV back down 25 -> 2 -> frees 23 pages cleanly so lending can regrow!
    CHECK(gov.grow_kv_committed(2) == VmmLendStatus::Ok);
    CHECK(gov.stats().kv_committed_pages == 2u);
    CHECK(gov.lend_expert_slot(200).status == VmmLendStatus::Ok);

    // Restart bumps generation -> unmaps live lent slots cleanly and invalidates prior handles as ForeignGovernor!
    CHECK(gov.restart(4));
    CHECK(gov.stats().kv_committed_pages == 4u);
    CHECK(gov.stats().lent_published_slots == 0u);
    CHECK(gov.mapped_page_count() == 0u);
    CHECK(gov.revoke_lent_slot(lent[4].handle) == VmmLendStatus::ForeignGovernor);
    CHECK(gov.shutdown() == VmmLendStatus::Ok);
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
        CHECK(gov.grow_kv_committed(20) == VmmLendStatus::NotQuiescent);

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
        // Complete s1's compute fence before quiescent shutdown!
        gov.advance_completed_fences(15, 7);
        CHECK(gov.shutdown() == VmmLendStatus::Ok);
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
        CHECK(gov.shutdown() == VmmLendStatus::Ok);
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
        CHECK(gov_a.shutdown() == VmmLendStatus::Ok);
        CHECK(gov_b.shutdown() == VmmLendStatus::Ok);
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
        CHECK(gov.shutdown() == VmmLendStatus::Ok);
    }
}

// Wave AX post-audit hardening regressions:
//   (a) Explicit external + internal (page, va_epoch) map ledger, unique monotonic va_epoch per lend attempt,
//       exact (page, va_epoch) retention on failed unmap (even during rollback unwind!) until retry succeeds,
//       and BOTH false AND throw faults at every map / load / import / unmap boundary + retry!
//   (b) Quiescent shutdown() / configure() / restart(): refuses while active lease or incomplete compute/BCS
//       fence exists, unmaps all Published/Removing pages before clearing, and retains failed-unmap ownership!
//   (c) Physical staging/draft/emergency exclusion floor enforced on KV growth + exception-safe throwing
//       zero_page RAII rollback!
void test_wave_ax_map_ledger_quiescent_teardown_and_throwing_zero() {
    // External Fake VMM Ledger strictly checking:
    //   - no double-mapping of the same page_id,
    //   - every map_page uses a strictly monotonic, never-reused va_epoch per attempt,
    //   - every unmap_page MUST supply the exact (page_id, va_epoch) currently mapped in the ledger!
    struct FakeVmmLedger {
        std::map<uint32_t, uint64_t> mapped; // page_id -> va_epoch
        std::set<uint64_t> seen_attempt_epochs;
        int map_false_at = -1, map_throw_at = -1, map_calls = 0;
        int load_false_at = -1, load_throw_at = -1, load_calls = 0;
        bool import_false = false, import_throw = false;
        int unmap_false_at = -1, unmap_throw_at = -1, unmap_calls = 0;
        int zero_false_at = -1, zero_throw_at = -1, zero_calls = 0;
        int bad_unmap_mismatches = 0;
        int double_map_violations = 0;

        FakeVmmOps ops() {
            FakeVmmOps o{};
            o.map_page = [this](uint32_t pid, uint64_t va_ep) -> bool {
                const int c = map_calls++;
                if (c == map_throw_at) throw std::runtime_error("map_page threw");
                if (c == map_false_at) return false;
                if (mapped.count(pid)) {
                    ++double_map_violations;
                    return false;
                }
                mapped[pid] = va_ep;
                seen_attempt_epochs.insert(va_ep);
                return true;
            };
            o.load_expert_page = [this](uint32_t, uint32_t, uint32_t pid) -> bool {
                const int c = load_calls++;
                if (c == load_throw_at) throw std::runtime_error("load_expert_page threw");
                if (c == load_false_at) return false;
                return mapped.count(pid) == 1u;
            };
            o.import_handle = [this](uint32_t, uint64_t) -> bool {
                if (import_throw) throw std::runtime_error("import_handle threw");
                return !import_false;
            };
            o.unmap_page = [this](uint32_t pid, uint64_t va_ep) -> bool {
                const int c = unmap_calls++;
                if (c == unmap_throw_at) throw std::runtime_error("unmap_page threw");
                if (c == unmap_false_at) return false;
                auto it = mapped.find(pid);
                if (it == mapped.end() || it->second != va_ep || va_ep == 0) {
                    ++bad_unmap_mismatches;
                    return false;
                }
                mapped.erase(it);
                return true;
            };
            o.zero_page = [this](uint32_t) -> bool {
                const int c = zero_calls++;
                if (c == zero_throw_at) throw std::runtime_error("zero_page threw");
                if (c == zero_false_at) return false;
                return true;
            };
            return o;
        }

        void verify_matches(const Dsv41VmmLendingGovernor& gov) const {
            CHECK(double_map_violations == 0);
            CHECK(bad_unmap_mismatches == 0);
            CHECK(gov.mapped_page_count() == mapped.size());
            CHECK(gov.stats().mapped_pages == mapped.size());
            for (const auto& [pid, va] : mapped) {
                const auto got = gov.mapped_va_epoch(pid);
                CHECK(got.has_value() && *got == va && *got != 0);
            }
        }
    };

    // ---- (a) Map ledger, unique va_epoch per attempt, false/throw at every boundary + failed-unmap rollback retry ----
    {
        FakeVmmLedger ledger;
        Dsv41VmmLendingGovernor gov(make_4card_128k_cfg(30, 2), ledger.ops());
        const uint32_t free0 = gov.stats().free_pages;

        // 1. map_page throws on 3rd page -> rolls back 2 mapped pages cleanly with unique va_epoch!
        ledger.map_calls = 0; ledger.map_throw_at = 2;
        bool caught = false;
        try { (void)gov.lend_expert_slot(10); } catch (const std::runtime_error&) { caught = true; }
        CHECK(caught);
        ledger.map_throw_at = -1;
        ledger.verify_matches(gov);
        CHECK(ledger.mapped.empty() && gov.stats().free_pages == free0);

        // 2. load_expert_page throws on 3rd page AND unmap_page FAILS on 2nd rollback page!
        //    The failed-unmap page MUST stay in Removing with its EXACT non-zero va_epoch in BOTH ledgers!
        ledger.load_calls = 0; ledger.load_throw_at = 2;
        ledger.unmap_calls = 0; ledger.unmap_false_at = 1;
        caught = false;
        try { (void)gov.lend_expert_slot(11); } catch (const std::runtime_error&) { caught = true; }
        CHECK(caught);
        ledger.load_throw_at = -1;
        ledger.unmap_false_at = -1;
        CHECK(ledger.mapped.size() == 1u);
        CHECK(gov.stats().removing_pages == 1u);
        ledger.verify_matches(gov);
        const uint32_t stuck_pid = ledger.mapped.begin()->first;
        const uint64_t stuck_va = ledger.mapped.begin()->second;
        CHECK(stuck_va != 0);

        // Retry while unmap throws -> STILL retains exact (stuck_pid, stuck_va)!
        ledger.unmap_calls = 0; ledger.unmap_throw_at = 0;
        CHECK(gov.retry_removing_pages() == VmmLendStatus::UnmapFailed);
        ledger.unmap_throw_at = -1;
        ledger.verify_matches(gov);
        CHECK(gov.mapped_va_epoch(stuck_pid) == std::optional<uint64_t>(stuck_va));

        // Retry succeeds -> unmaps exact (stuck_pid, stuck_va) and restores free0!
        CHECK(gov.retry_removing_pages() == VmmLendStatus::Ok);
        ledger.verify_matches(gov);
        CHECK(ledger.mapped.empty() && gov.stats().free_pages == free0);

        // 3. import_handle throws -> rolls back all 5 pages cleanly; subsequent lend gets a brand-new va_epoch!
        ledger.import_throw = true;
        caught = false;
        try { (void)gov.lend_expert_slot(12); } catch (const std::runtime_error&) { caught = true; }
        CHECK(caught);
        ledger.import_throw = false;
        ledger.verify_matches(gov);
        CHECK(ledger.mapped.empty());

        const size_t epochs_before = ledger.seen_attempt_epochs.size();
        auto s_ok = gov.lend_expert_slot(13);
        CHECK(s_ok.status == VmmLendStatus::Ok);
        CHECK(ledger.seen_attempt_epochs.size() == epochs_before + 1u); // strictly unique new va_epoch!
        CHECK(ledger.mapped.size() == 5u);
        ledger.verify_matches(gov);

        // Clean quiescent shutdown unmaps all 5 pages cleanly!
        CHECK(gov.shutdown() == VmmLendStatus::Ok);
        ledger.verify_matches(gov);
        CHECK(ledger.mapped.empty());
    }

    // ---- (b) Quiescent shutdown() / configure() / restart() refusals & unmap cleanup ----
    {
        FakeVmmLedger ledger;
        Dsv41VmmLendingGovernor gov(make_4card_128k_cfg(30, 2), ledger.ops());
        auto s0 = gov.lend_expert_slot(20);
        CHECK(s0.status == VmmLendStatus::Ok);
        CHECK(ledger.mapped.size() == 5u);

        // 1. Active batch lease -> shutdown(), try_restart(), try_configure() MUST all refuse NotQuiescent!
        const std::vector<PublishedSlotHandle> batch = {s0.handle};
        auto pin = gov.pin_routed_expert_batch(batch);
        CHECK(pin.status == VmmLendStatus::Ok);
        CHECK(gov.shutdown() == VmmLendStatus::NotQuiescent);
        CHECK(gov.try_restart(2) == VmmLendStatus::NotQuiescent);
        CHECK(gov.try_configure(make_4card_128k_cfg(30, 2), ledger.ops()) == VmmLendStatus::NotQuiescent);
        CHECK(gov.enabled() && ledger.mapped.size() == 5u);

        // Record incomplete compute & BCS fences, then release lease!
        CHECK(gov.record_producer_fences(s0.handle, /*compute=*/10, /*bcs=*/7) == VmmLendStatus::Ok);
        pin.lease.reset();

        // 2. Incomplete BCS fence -> shutdown(), try_restart(), try_configure() MUST refuse FenceNotCompleted!
        gov.advance_completed_fences(10, 6);
        CHECK(gov.shutdown() == VmmLendStatus::FenceNotCompleted);
        CHECK(gov.try_restart(2) == VmmLendStatus::FenceNotCompleted);
        CHECK(gov.try_configure(make_4card_128k_cfg(30, 2), ledger.ops()) == VmmLendStatus::FenceNotCompleted);
        CHECK(gov.enabled() && ledger.mapped.size() == 5u);

        // 3. Complete fences, then inject unmap failure during try_restart() -> fails closed UnmapFailed,
        //    retaining the failed-unmap page in Removing + ledger until retry succeeds!
        gov.advance_completed_fences(10, 7);
        ledger.unmap_calls = 0; ledger.unmap_false_at = 2;
        CHECK(gov.try_restart(4) == VmmLendStatus::UnmapFailed);
        ledger.unmap_false_at = -1;
        CHECK(ledger.mapped.size() == 1u);
        CHECK(gov.stats().removing_pages == 1u);
        ledger.verify_matches(gov);

        // Shutdown also fails while unmap fails, then succeeds once unmap recovers!
        ledger.unmap_calls = 0; ledger.unmap_false_at = 0;
        CHECK(gov.shutdown() == VmmLendStatus::UnmapFailed);
        CHECK(ledger.mapped.size() == 1u);
        ledger.unmap_false_at = -1;

        CHECK(gov.try_restart(4) == VmmLendStatus::Ok);
        ledger.verify_matches(gov);
        CHECK(ledger.mapped.empty() && gov.stats().kv_committed_pages == 4u);
        CHECK(gov.shutdown() == VmmLendStatus::Ok);
    }

    // ---- (c) Physical exclusion floor on KV growth + throwing zero_page RAII rollback ----
    {
        FakeVmmLedger ledger;
        // total=20, init_kv=2, physical_non_kv_floor = 2(staging) + 1(draft) + 4(emergency) = 7 -> max KV = 13!
        Dsv41VmmLendingGovernor gov(make_4card_128k_cfg(20, 2), ledger.ops());

        // initial_kv_committed exceeding total - floor fails closed in try_configure!
        {
            Dsv41VmmLendingGovernor bad;
            CHECK(bad.try_configure(make_4card_128k_cfg(20, 14)) == VmmLendStatus::NoHeadroom);
            CHECK(!bad.enabled());
        }

        // grow_kv_committed(14) exceeds 20 - 7 = 13 -> MUST fail NoHeadroom!
        CHECK(gov.grow_kv_committed(14) == VmmLendStatus::NoHeadroom);
        CHECK(gov.stats().kv_committed_pages == 2u);

        // Throwing zero_page on 3rd page -> RAII rolls back pages 0..1 cleanly to Free, 0 unzeroed pages!
        ledger.zero_calls = 0; ledger.zero_throw_at = 2;
        bool caught = false;
        try { (void)gov.grow_kv_committed(8); } catch (const std::runtime_error&) { caught = true; }
        CHECK(caught);
        ledger.zero_throw_at = -1;
        CHECK(gov.stats().kv_committed_pages == 2u);
        CHECK(gov.stats().total_kv_pages_zeroed == 0u);
        CHECK(gov.all_kv_committed_pages_zeroed());

        // False zero_page on 2nd page -> also rolls back cleanly!
        ledger.zero_calls = 0; ledger.zero_false_at = 1;
        CHECK(gov.grow_kv_committed(8) == VmmLendStatus::ZeroFailed);
        ledger.zero_false_at = -1;
        CHECK(gov.stats().kv_committed_pages == 2u);
        CHECK(gov.stats().total_kv_pages_zeroed == 0u);

        // Clean growth to exact max boundary 13 (leaving 7 protected free pages!) succeeds!
        CHECK(gov.grow_kv_committed(13) == VmmLendStatus::Ok);
        CHECK(gov.stats().kv_committed_pages == 13u);
        CHECK(gov.stats().free_pages == 7u);
        CHECK(gov.stats().total_kv_pages_zeroed == 11u);
        CHECK(gov.all_kv_committed_pages_zeroed());
        CHECK(gov.shutdown() == VmmLendStatus::Ok);
    }

    // ---- (d) Wave AZ: zero-alloc fixed per-page ledger & noexcept post-import publication fault tests ----
    {
        FakeVmmLedger ledger;
        std::string fault_site;
        int import_calls = 0;
        auto ops = ledger.ops();
        auto orig_import = ops.import_handle;
        ops.import_handle = [&](uint32_t sid, uint64_t va_ep) -> bool {
            ++import_calls;
            return orig_import(sid, va_ep);
        };
        ops.alloc_fault = [&](const char* site) {
            if (!fault_site.empty() && fault_site == site) {
                throw std::bad_alloc();
            }
        };

        Dsv41VmmLendingGovernor gov(make_4card_128k_cfg(30, 2), ops);
        const uint32_t free0 = gov.stats().free_pages;

        // 1. Pre-map allocation faults ("lend_prealloc", "lend_slot_prealloc") -> 0 maps, 0 imports, 0 slot leaks!
        for (const char* site : {"lend_prealloc", "lend_slot_prealloc"}) {
            fault_site = site;
            ledger.map_calls = 0;
            import_calls = 0;
            bool caught = false;
            try { (void)gov.lend_expert_slot(50); } catch (const std::bad_alloc&) { caught = true; }
            CHECK(caught);
            CHECK(ledger.map_calls == 0);
            CHECK(import_calls == 0);
            CHECK(ledger.mapped.empty() && gov.mapped_page_count() == 0u);
            CHECK(gov.stats().free_pages == free0 && gov.stats().lent_published_slots == 0u);
        }

        // 2. Post-map / pre-import allocation fault ("lend_pre_import") -> rolls back all 5 mapped pages
        //    AND pre-inserted unpublished slot cleanly via zero-alloc fixed ledger (0 imports called)!
        fault_site = "lend_pre_import";
        import_calls = 0;
        bool caught = false;
        try { (void)gov.lend_expert_slot(51); } catch (const std::bad_alloc&) { caught = true; }
        CHECK(caught);
        CHECK(import_calls == 0);
        ledger.verify_matches(gov);
        CHECK(ledger.mapped.empty() && gov.stats().free_pages == free0);
        CHECK(gov.stats().lent_published_slots == 0u);

        // 3. Post-map / pre-import fault + unmap failure on 1 rollback page -> exact (pid, va_epoch)
        //    retained in Removing + fixed ledger until retry_removing_pages() succeeds!
        ledger.unmap_calls = 0; ledger.unmap_false_at = 3;
        caught = false;
        try { (void)gov.lend_expert_slot(52); } catch (const std::bad_alloc&) { caught = true; }
        CHECK(caught);
        fault_site.clear();
        ledger.unmap_false_at = -1;
        CHECK(ledger.mapped.size() == 1u && gov.stats().removing_pages == 1u);
        ledger.verify_matches(gov);
        CHECK(gov.retry_removing_pages() == VmmLendStatus::Ok);
        ledger.verify_matches(gov);
        CHECK(ledger.mapped.empty() && gov.stats().free_pages == free0);

        // 4. Clean lend succeeds with noexcept publication after import_handle()!
        auto ok = gov.lend_expert_slot(53);
        CHECK(ok.status == VmmLendStatus::Ok && ok.page_tokens.size() == 5u);
        CHECK(import_calls == 1);
        ledger.verify_matches(gov);
        CHECK(gov.shutdown() == VmmLendStatus::Ok);
        ledger.verify_matches(gov);
    }
}

// Wave DB final #669 allocation-fault boundary & teardown ownership discipline oracle:
//   1. Boundary 1: real scoped `operator new` `std::bad_alloc` armed inside `map_page` for EVERY page
//      k in 0..4 proves strictly 0 heap allocations occur after `map_page` returns true through commit,
//      exhaustive pre-map `bad_alloc` sweep leaves 0 mapped/orphaned pages, and mid-batch `bad_alloc`
//      inside `map_page` rolls back all prior mapped pages with 0 allocations during unwind!
//   2. Boundary 2: real `operator new` `std::bad_alloc` armed inside `import_handle` proves strictly
//      noexcept zero-alloc publication, AND post-import fault invokes explicit `release_handle` BEFORE
//      unmapping pages (1:1 `import_handle` <-> `release_handle` lifecycle with 0 leaked handles!).
//   3. Boundary 3: explicit drain & ownership discipline on teardown — clean RAII teardown drains all
//      quiescent mappings & handles, while unclean teardown (incomplete fence / active lease / failed
//      unmap) NEVER silently drops live device mappings and fires `on_unclean_teardown` loudly!
//   4. Zero-page post-alloc boundary: `grow_kv_committed()` performs 0 allocations after `zero_page`!
void test_wave_db_real_bad_alloc_boundaries_and_teardown_discipline() {
    using alloc_fault_detail::ScopedAllocFault;

    // Zero-allocation fixed-capacity fake VMM + external handle ledger so callbacks NEVER allocate
    // while `ScopedAllocFault` is armed (measuring strictly Dsv41VmmLendingGovernor's own allocations!).
    struct ZeroAllocVmmLedger {
        enum : size_t {
            kMaxPages = 64,
            kMaxSlots = 256,
        };

        std::array<uint64_t, kMaxPages> mapped_va{};
        std::array<uint64_t, kMaxSlots> imported_va{};
        size_t mapped_count = 0;
        size_t live_imported_count = 0;

        int map_calls = 0;
        int unmap_calls = 0;
        int import_calls = 0;
        int release_calls = 0;
        int zero_calls = 0;

        int arm_fault_on_map_call = -1;
        int throw_bad_alloc_on_map_call = -1;
        bool arm_fault_on_import = false;
        bool throw_post_import_fault = false;
        int unmap_false_at = -1;
        int arm_fault_on_zero_call = -1;

        int double_map_violations = 0;
        int bad_unmap_mismatches = 0;
        int bad_release_mismatches = 0;
        bool saw_release_while_pages_still_mapped = false;

        int unclean_teardown_calls = 0;
        uint32_t last_unclean_remaining_mapped = 0;
        VmmLendStatus last_unclean_status = VmmLendStatus::Ok;

        FakeVmmOps ops() {
            FakeVmmOps o{};
            o.map_page = [this](uint32_t pid, uint64_t va_ep) -> bool {
                const int c = map_calls++;
                if (c == throw_bad_alloc_on_map_call) {
                    ScopedAllocFault::arm(0); // Also verify rollback unwind does 0 allocations!
                    throw std::bad_alloc();
                }
                if (pid >= kMaxPages || va_ep == 0 || mapped_va[pid] != 0) {
                    ++double_map_violations;
                    return false;
                }
                mapped_va[pid] = va_ep;
                ++mapped_count;
                if (c == arm_fault_on_map_call) {
                    ScopedAllocFault::arm(0);
                }
                return true;
            };
            o.load_expert_page = [this](uint32_t, uint32_t, uint32_t pid) -> bool {
                return pid < kMaxPages && mapped_va[pid] != 0;
            };
            o.import_handle = [this](uint32_t sid, uint64_t va_ep) -> bool {
                ++import_calls;
                if (sid >= kMaxSlots || va_ep == 0 || imported_va[sid] != 0) {
                    ++bad_release_mismatches;
                    return false;
                }
                imported_va[sid] = va_ep;
                ++live_imported_count;
                if (arm_fault_on_import) {
                    ScopedAllocFault::arm(0);
                }
                return true;
            };
            o.release_handle = [this](uint32_t sid, uint64_t va_ep) {
                ++release_calls;
                if (mapped_count > 0) {
                    saw_release_while_pages_still_mapped = true;
                }
                if (sid >= kMaxSlots || va_ep == 0 || imported_va[sid] != va_ep) {
                    ++bad_release_mismatches;
                    return;
                }
                imported_va[sid] = 0;
                if (live_imported_count > 0) --live_imported_count;
            };
            o.unmap_page = [this](uint32_t pid, uint64_t va_ep) -> bool {
                const int c = unmap_calls++;
                if (c == unmap_false_at) return false;
                if (pid >= kMaxPages || va_ep == 0 || mapped_va[pid] != va_ep) {
                    ++bad_unmap_mismatches;
                    return false;
                }
                mapped_va[pid] = 0;
                if (mapped_count > 0) --mapped_count;
                return true;
            };
            o.zero_page = [this](uint32_t) -> bool {
                const int c = zero_calls++;
                if (c == arm_fault_on_zero_call) {
                    ScopedAllocFault::arm(0);
                }
                return true;
            };
            o.alloc_fault = [this](const char* site) {
                if (throw_post_import_fault && site != nullptr &&
                    site[0] == 'l' && site[5] == 'p' && site[6] == 'o') { // "lend_post_import" zero-alloc match!
                    throw std::bad_alloc();
                }
            };
            o.on_unclean_teardown = [this](uint32_t remaining_mapped, VmmLendStatus st) {
                ++unclean_teardown_calls;
                last_unclean_remaining_mapped = remaining_mapped;
                last_unclean_status = st;
            };
            return o;
        }

        void verify_matches(const Dsv41VmmLendingGovernor& gov) const {
            CHECK(double_map_violations == 0);
            CHECK(bad_unmap_mismatches == 0);
            CHECK(bad_release_mismatches == 0);
            CHECK(gov.mapped_page_count() == mapped_count);
            CHECK(gov.stats().mapped_pages == mapped_count);
            for (uint32_t pid = 0; pid < kMaxPages; ++pid) {
                if (mapped_va[pid] != 0) {
                    const auto got = gov.mapped_va_epoch(pid);
                    CHECK(got.has_value() && *got == mapped_va[pid]);
                }
            }
        }
    };

    // ---- 1. Boundary 1: arm real `bad_alloc` inside `map_page` at EVERY page k in 0..4 ----
    {
        ZeroAllocVmmLedger ledger;
        Dsv41VmmLendingGovernor gov(make_4card_128k_cfg(30, 2), ledger.ops());
        for (int arm_k = 0; arm_k < 5; ++arm_k) {
            ledger.map_calls = 0;
            ledger.arm_fault_on_map_call = arm_k;
            int allocs_after_map = -1;
            int fails_after_map = -1;
            LendSlotResult r{};
            {
                ScopedAllocFault scope(0, /*arm_now=*/false);
                r = gov.lend_expert_slot(300u + static_cast<uint32_t>(arm_k));
                allocs_after_map = ScopedAllocFault::alloc_count();
                fails_after_map = ScopedAllocFault::fail_count();
                ScopedAllocFault::disarm();
            }
            ledger.arm_fault_on_map_call = -1;
            CHECK(r.status == VmmLendStatus::Ok);
            CHECK(r.page_tokens.size() == 5u);
            CHECK(allocs_after_map == 0);
            CHECK(fails_after_map == 0);
            CHECK(ledger.mapped_count == 5u);
            CHECK(ledger.live_imported_count == 1u);
            CHECK(!gov.is_drained());
            ledger.verify_matches(gov);

            CHECK(gov.revoke_lent_slot(r.handle) == VmmLendStatus::Ok);
            CHECK(ledger.mapped_count == 0u);
            CHECK(ledger.live_imported_count == 0u);
            CHECK(gov.is_drained());
            ledger.verify_matches(gov);
        }
        CHECK(gov.drain_for_teardown() == VmmLendStatus::Ok);
        CHECK(gov.is_drained());
        CHECK(ledger.unclean_teardown_calls == 0);
    }

    // ---- 2. Boundary 1: exhaustive pre-map `operator new` `bad_alloc` sweep + mid-batch map throw ----
    {
        ZeroAllocVmmLedger ledger;
        Dsv41VmmLendingGovernor gov(make_4card_128k_cfg(30, 2), ledger.ops());
        const uint32_t free0 = gov.stats().free_pages;

        int pre_map_bad_allocs = 0;
        bool eventually_succeeded = false;
        for (int fail_after = 0; fail_after < 20; ++fail_after) {
            ledger.map_calls = 0;
            ledger.import_calls = 0;
            ledger.release_calls = 0;
            bool threw = false;
            LendSlotResult r{};
            {
                ScopedAllocFault scope(fail_after, /*arm_now=*/true);
                try {
                    r = gov.lend_expert_slot(400u + static_cast<uint32_t>(fail_after));
                } catch (const std::bad_alloc&) {
                    threw = true;
                }
                ScopedAllocFault::disarm();
            }
            if (threw) {
                ++pre_map_bad_allocs;
                // Must NEVER map a page or import a handle when pre-map allocation throws!
                CHECK(ledger.map_calls == 0);
                CHECK(ledger.import_calls == 0);
                CHECK(ledger.release_calls == 0);
                CHECK(ledger.mapped_count == 0u);
                CHECK(gov.mapped_page_count() == 0u);
                CHECK(gov.stats().lent_pages == 0u);
                CHECK(gov.stats().published_pages == 0u);
                CHECK(gov.stats().lent_published_slots == 0u);
                CHECK(gov.stats().free_pages == free0);
            } else {
                CHECK(r.status == VmmLendStatus::Ok);
                CHECK(ledger.mapped_count == 5u && ledger.live_imported_count == 1u);
                CHECK(gov.revoke_lent_slot(r.handle) == VmmLendStatus::Ok);
                eventually_succeeded = true;
                break;
            }
        }
        CHECK(pre_map_bad_allocs >= 3); // rec.pages, mapped, tokens, slots.emplace all exercised!
        CHECK(eventually_succeeded);
        ledger.verify_matches(gov);

        // Mid-batch `bad_alloc` thrown inside `map_page` on page k=1..4 -> rollback unmaps all k prior pages
        // with ZERO heap allocations during rollback unwind!
        for (int fail_k = 1; fail_k < 5; ++fail_k) {
            ledger.map_calls = 0;
            ledger.unmap_calls = 0;
            ledger.import_calls = 0;
            ledger.throw_bad_alloc_on_map_call = fail_k;
            bool threw = false;
            int rollback_allocs = -1;
            {
                ScopedAllocFault scope(0, /*arm_now=*/false);
                try {
                    (void)gov.lend_expert_slot(450u + static_cast<uint32_t>(fail_k));
                } catch (const std::bad_alloc&) {
                    threw = true;
                }
                rollback_allocs = ScopedAllocFault::alloc_count();
                ScopedAllocFault::disarm();
            }
            ledger.throw_bad_alloc_on_map_call = -1;
            CHECK(threw);
            CHECK(rollback_allocs == 0);
            CHECK(ledger.unmap_calls == fail_k);
            CHECK(ledger.import_calls == 0);
            CHECK(ledger.mapped_count == 0u);
            CHECK(ledger.live_imported_count == 0u);
            CHECK(gov.mapped_page_count() == 0u);
            CHECK(gov.stats().lent_pages == 0u);
            CHECK(gov.stats().free_pages == free0);
            ledger.verify_matches(gov);
        }
        CHECK(gov.drain_for_teardown() == VmmLendStatus::Ok);
    }

    // ---- 3. Boundary 2: post-import zero-alloc publication + explicit release_handle rollback ----
    {
        ZeroAllocVmmLedger ledger;
        Dsv41VmmLendingGovernor gov(make_4card_128k_cfg(40, 2), ledger.ops());
        const uint32_t free0 = gov.stats().free_pages;

        // (a) Arm `bad_alloc` inside `import_handle` right before returning true -> noexcept commit succeeds!
        ledger.arm_fault_on_import = true;
        int allocs_after_import = -1;
        LendSlotResult ok_slot{};
        {
            ScopedAllocFault scope(0, /*arm_now=*/false);
            ok_slot = gov.lend_expert_slot(500);
            allocs_after_import = ScopedAllocFault::alloc_count();
            ScopedAllocFault::disarm();
        }
        ledger.arm_fault_on_import = false;
        CHECK(ok_slot.status == VmmLendStatus::Ok);
        CHECK(allocs_after_import == 0);
        CHECK(ledger.live_imported_count == 1u);
        CHECK(gov.revoke_lent_slot(ok_slot.handle) == VmmLendStatus::Ok);
        CHECK(ledger.live_imported_count == 0u);
        CHECK(gov.stats().external_handles_released == 1u);
        ledger.verify_matches(gov);

        // (b) Post-import publication fault ("lend_post_import") while `operator new` is armed ->
        //     rollback calls `release_handle` BEFORE unmapping all 5 pages with ZERO allocations!
        ledger.arm_fault_on_import = true;
        ledger.throw_post_import_fault = true;
        ledger.saw_release_while_pages_still_mapped = false;
        const int rel_before = ledger.release_calls;
        bool caught = false;
        int rollback_allocs = -1;
        {
            ScopedAllocFault scope(0, /*arm_now=*/false);
            try {
                (void)gov.lend_expert_slot(501);
            } catch (const std::bad_alloc&) {
                caught = true;
            }
            rollback_allocs = ScopedAllocFault::alloc_count();
            ScopedAllocFault::disarm();
        }
        ledger.arm_fault_on_import = false;
        ledger.throw_post_import_fault = false;
        CHECK(caught);
        CHECK(rollback_allocs == 0);
        CHECK(ledger.release_calls == rel_before + 1);
        CHECK(ledger.saw_release_while_pages_still_mapped);
        CHECK(ledger.live_imported_count == 0u);
        CHECK(ledger.mapped_count == 0u);
        CHECK(gov.mapped_page_count() == 0u);
        CHECK(gov.stats().free_pages == free0);
        CHECK(gov.stats().lent_published_slots == 0u);
        CHECK(gov.stats().external_handles_released == 2u);
        ledger.verify_matches(gov);

        // (c) Multi-slot lend + LRU KV-grow reclaim + shutdown -> exact 1:1 import <-> release balance!
        for (uint32_t i = 0; i < 4; ++i) {
            CHECK(gov.lend_expert_slot(510 + i).status == VmmLendStatus::Ok);
        }
        CHECK(ledger.live_imported_count == 4u);
        CHECK(gov.grow_kv_committed(25) == VmmLendStatus::Ok);
        CHECK(ledger.live_imported_count == gov.stats().lent_published_slots);
        CHECK(gov.drain_for_teardown() == VmmLendStatus::Ok);
        CHECK(ledger.live_imported_count == 0u);
        CHECK(ledger.mapped_count == 0u);
        CHECK(ledger.import_calls == ledger.release_calls);
        ledger.verify_matches(gov);
    }

    // ---- 4. Boundary 3: explicit drain & ownership discipline on teardown ----
    // (a) Clean RAII teardown (no manual shutdown call): drains all quiescent slots & handles cleanly!
    {
        ZeroAllocVmmLedger ledger;
        {
            Dsv41VmmLendingGovernor gov(make_4card_128k_cfg(30, 2), ledger.ops());
            auto s0 = gov.lend_expert_slot(600);
            auto s1 = gov.lend_expert_slot(601);
            CHECK(s0.status == VmmLendStatus::Ok && s1.status == VmmLendStatus::Ok);
            CHECK(gov.record_producer_fences(s0.handle, 5, 3) == VmmLendStatus::Ok);
            gov.advance_completed_fences(5, 3);
            CHECK(ledger.mapped_count == 10u && ledger.live_imported_count == 2u);
            // Destructor runs here -> must explicitly release both handles and unmap all 10 pages!
        }
        CHECK(ledger.unclean_teardown_calls == 0);
        CHECK(ledger.mapped_count == 0u);
        CHECK(ledger.live_imported_count == 0u);
        CHECK(ledger.bad_unmap_mismatches == 0);
        CHECK(ledger.bad_release_mismatches == 0);
    }

    // (b) Unclean RAII teardown with incomplete fence -> fires `on_unclean_teardown(5, FenceNotCompleted)`!
    {
        ZeroAllocVmmLedger ledger;
        {
            Dsv41VmmLendingGovernor gov(make_4card_128k_cfg(30, 2), ledger.ops());
            auto s0 = gov.lend_expert_slot(610);
            CHECK(s0.status == VmmLendStatus::Ok);
            CHECK(gov.record_producer_fences(s0.handle, /*compute=*/42, /*bcs=*/0) == VmmLendStatus::Ok);
            // Destroy without completing compute fence 42 -> must NOT silently drop 5 live mappings!
        }
        CHECK(ledger.unclean_teardown_calls == 1);
        CHECK(ledger.last_unclean_remaining_mapped == 5u);
        CHECK(ledger.last_unclean_status == VmmLendStatus::FenceNotCompleted);
    }

    // (c) Unclean RAII teardown with active batch pin lease -> fires `on_unclean_teardown(5, NotQuiescent)`!
    {
        ZeroAllocVmmLedger ledger;
        ExpertBatchPinLease dangling_lease;
        {
            Dsv41VmmLendingGovernor gov(make_4card_128k_cfg(30, 2), ledger.ops());
            auto s0 = gov.lend_expert_slot(620);
            CHECK(s0.status == VmmLendStatus::Ok);
            const std::vector<PublishedSlotHandle> batch = {s0.handle};
            auto pin = gov.pin_routed_expert_batch(batch);
            CHECK(pin.status == VmmLendStatus::Ok);
            dangling_lease = std::move(pin.lease);
            // Destroy governor while lease is still held!
        }
        CHECK(ledger.unclean_teardown_calls == 1);
        CHECK(ledger.last_unclean_remaining_mapped == 5u);
        CHECK(ledger.last_unclean_status == VmmLendStatus::NotQuiescent);
        // Releasing expired lease afterwards must remain safe (weak_ptr prevents UAF)!
        dangling_lease.reset();
        CHECK(!dangling_lease.valid());
    }

    // (d) Unclean RAII teardown with partial unmap failure -> releases handle & fires `on_unclean_teardown(1, UnmapFailed)`!
    {
        ZeroAllocVmmLedger ledger;
        {
            Dsv41VmmLendingGovernor gov(make_4card_128k_cfg(30, 2), ledger.ops());
            auto s0 = gov.lend_expert_slot(630);
            CHECK(s0.status == VmmLendStatus::Ok);
            ledger.unmap_calls = 0;
            ledger.unmap_false_at = 2;
            // Destructor unmaps 4/5 pages, releases external handle, and reports 1 stuck page loudly!
        }
        CHECK(ledger.unclean_teardown_calls == 1);
        CHECK(ledger.last_unclean_remaining_mapped == 1u);
        CHECK(ledger.last_unclean_status == VmmLendStatus::UnmapFailed);
        CHECK(ledger.live_imported_count == 0u);
        CHECK(ledger.mapped_count == 1u);
    }

    // ---- 5. Zero-page post-alloc boundary in `grow_kv_committed()` ----
    {
        ZeroAllocVmmLedger ledger;
        Dsv41VmmLendingGovernor gov(make_4card_128k_cfg(25, 2), ledger.ops());
        ledger.zero_calls = 0;
        ledger.arm_fault_on_zero_call = 0;
        int allocs_after_zero = -1;
        VmmLendStatus st = VmmLendStatus::Disabled;
        {
            ScopedAllocFault scope(0, /*arm_now=*/false);
            st = gov.grow_kv_committed(8);
            allocs_after_zero = ScopedAllocFault::alloc_count();
            ScopedAllocFault::disarm();
        }
        ledger.arm_fault_on_zero_call = -1;
        CHECK(st == VmmLendStatus::Ok);
        CHECK(allocs_after_zero == 0);
        CHECK(gov.stats().kv_committed_pages == 8u);
        CHECK(gov.all_kv_committed_pages_zeroed());
        CHECK(gov.drain_for_teardown() == VmmLendStatus::Ok);
        CHECK(gov.is_drained());
    }
}

} // namespace

int main() {
    test_default_off_env_and_6card_resident_bypass();
    test_growth_shrink_prefix_restore_restart_and_hot_floor();
    test_pins_dual_fences_fault_rollbacks_foreign_and_tsan();
    test_wave_ax_map_ledger_quiescent_teardown_and_throwing_zero();
    test_wave_db_real_bad_alloc_boundaries_and_teardown_discipline();

    const int checks = g_checks.load(std::memory_order_relaxed);
    const int failures = g_failures.load(std::memory_order_relaxed);
    std::printf("DSV41_VMM_LENDING_669_CPU %s checks=%d failures=%d\n",
                failures == 0 ? "PASS" : "FAIL", checks, failures);
    return failures == 0 ? 0 : 1;
}
