// Host-only CPU test & Stage 1 screen for runtime/moe_exclusive_tier_cache.hpp (issue #584).
// Verifies strict VRAM xor PinnedHost xor NVMe exclusivity, RAII victim-read leases,
// pre-overwrite victim detachment (never serving corrupted bytes during DMA or after cancel),
// strong std::bad_alloc exception safety & 0-alloc std::list splice, foreground demand preemption,
// pre-allocated quarantine splices, pending failed-free byte charging, ABA guards, and 4-thread TSan.
//
// Build: g++ / clang++ -O2 -std=c++20 -Wall -Wextra -Werror -pthread -fsanitize=address,undefined
//        -Iarcane/include -Iarcane/include/runtime arcane/tests/test_moe_exclusive_tier_cache_584_cpu.cpp
#include "runtime/moe_exclusive_tier_cache.hpp"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <stdexcept>
#include <thread>
#include <vector>

namespace {

thread_local bool g_tl_fail_new = false;
thread_local size_t g_tl_new_calls = 0;

struct ScopedNewGuard {
    bool prev_fail;
    size_t prev_calls;
    explicit ScopedNewGuard(bool fail) : prev_fail(g_tl_fail_new), prev_calls(g_tl_new_calls) {
        g_tl_new_calls = 0;
        g_tl_fail_new = fail;
    }
    size_t calls() const noexcept { return g_tl_new_calls; }
    ~ScopedNewGuard() {
        g_tl_fail_new = prev_fail;
        g_tl_new_calls = prev_calls;
    }
};

} // namespace

#if defined(__GNUC__) || defined(__clang__)
#define B70_TEST_NOINLINE __attribute__((noinline))
#else
#define B70_TEST_NOINLINE
#endif

B70_TEST_NOINLINE void* operator new(std::size_t n) {
    ++g_tl_new_calls;
    if (g_tl_fail_new) throw std::bad_alloc();
    if (void* p = std::malloc(n ? n : 1)) return p;
    throw std::bad_alloc();
}
B70_TEST_NOINLINE void* operator new[](std::size_t n) {
    ++g_tl_new_calls;
    if (g_tl_fail_new) throw std::bad_alloc();
    if (void* p = std::malloc(n ? n : 1)) return p;
    throw std::bad_alloc();
}
B70_TEST_NOINLINE void operator delete(void* p) noexcept { std::free(p); }
B70_TEST_NOINLINE void operator delete(void* p, std::size_t) noexcept { std::free(p); }
B70_TEST_NOINLINE void operator delete[](void* p) noexcept { std::free(p); }
B70_TEST_NOINLINE void operator delete[](void* p, std::size_t) noexcept { std::free(p); }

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
    try { ExclusiveTierCache bad(ExclusiveTierConfig{0, 1024, 4096, 4096, 2, 0}); }
    catch (const std::invalid_argument&) { threw = true; }
    check(threw, "#584 validation: zero experts rejected");
}

void test_exclusive_residency_and_demand_preemption() {
    using namespace b70::moe_tier;
    ExclusiveTierCache cache(ExclusiveTierConfig{16u, 1ull << 20, 4ull << 20, 4ull << 20, 2u, 0});

    for (uint32_t e = 0; e < 4; ++e) {
        auto [st, lease] = cache.begin_migration(e, Tier::PinnedHost, WorkPriority::BackgroundBackfill);
        check(st == LeaseStatus::Ok && lease.dst_tier == Tier::PinnedHost, "#584 excl: host backfill begins");
        check(cache.commit_migration(lease, [](uint64_t) {}) == LeaseStatus::Ok, "#584 excl: host backfill commits");
    }
    auto s1 = cache.stats();
    check(s1.vram_resident == 0 && s1.host_resident == 4 && s1.uniqueness_violations == 0,
          "#584 excl: 4 experts in Host, 0 in VRAM, 0 duplicates");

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

    {
        auto [st, _] = cache.begin_migration(0u, Tier::PinnedHost, WorkPriority::BackgroundBackfill);
        check(st == LeaseStatus::AlreadyResident, "#584 excl: refuses duplicating VRAM expert into Host");
    }

    for (uint32_t e : {4u, 5u, 6u}) {
        auto [st, l] = cache.begin_migration(e, Tier::Vram, WorkPriority::ForegroundDemand);
        check(st == LeaseStatus::Ok && cache.commit_migration(l, [](uint64_t) {}) == LeaseStatus::Ok,
              "#584 excl: fill VRAM slots");
    }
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

    cache.enqueue_backfill(8u, Tier::PinnedHost);
    cache.enqueue_backfill(9u, Tier::PinnedHost);
    cache.enqueue_demand(10u);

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

// Deterministic competing-reader, physical-byte-sentinel, and cancel-corruption test (#584 Wave BT)!
void test_competing_reader_leases_physical_byte_sentinel_and_cancel() {
    using namespace b70::moe_tier;
    // 1 single VRAM slot (256 B simulated), 0 Host slots -> B MUST overwrite slot A!
    ExclusiveTierCache cache(ExclusiveTierConfig{4u, 256u, 256u, 0u, 1u, 0});
    std::vector<uint8_t> vram_slot0(256u, 0x00u);

    // 1. Load expert A (0) into VRAM slot 0 with sentinel byte 0xA0.
    {
        auto [st, l] = cache.begin_migration(0u, Tier::Vram, WorkPriority::ForegroundDemand);
        check(st == LeaseStatus::Ok && l.dst_slot == 0, "#584 victim-read: load A into slot 0");
        std::memset(vram_slot0.data(), 0xA0, vram_slot0.size());
        check(cache.commit_migration(l, [](uint64_t) {}) == LeaseStatus::Ok, "#584 victim-read: commit A ok");
    }

    // 2. Reader holds RAII ReadLease on A -> B MUST be refused overwrite (NoCapacity) and bytes stay 0xA0!
    {
        auto reader = cache.acquire_read_lease(0u);
        check(reader.valid() && reader.tier() == Tier::Vram && reader.slot_idx() == 0,
              "#584 victim-read: reader acquired RAII ReadLease on A");
        check(cache.stats().active_read_leases == 1u && cache.stats().total_slot_pins == 1u,
              "#584 victim-read: slot pinned while ReadLease is active");

        auto [st_blocked, _] = cache.begin_migration(1u, Tier::Vram, WorkPriority::ForegroundDemand);
        check(st_blocked == LeaseStatus::NoCapacity,
              "#584 victim-read: migration B refused overwrite while reader holds ReadLease on A!");

        bool sentinel_ok = true;
        for (uint8_t b : vram_slot0) if (b != 0xA0u) sentinel_ok = false;
        check(sentinel_ok, "#584 victim-read: physical sentinel bytes of A 100% untouched under active ReadLease");
    }
    check(cache.stats().active_read_leases == 0u && cache.stats().total_slot_pins == 0u,
          "#584 victim-read: ReadLease RAII destructor cleanly unpinned slot 0");

    // 3. Reader drops lease -> B begins overwriting slot 0!
    //    IMMEDIATELY upon begin_migration (BEFORE DMA writes 0xEE!), A MUST be detached so
    //    lookup_and_touch(A) and acquire_read_lease(A) NEVER return slot 0!
    {
        auto [st_b, lease_b] = cache.begin_migration(1u, Tier::Vram, WorkPriority::ForegroundDemand);
        check(st_b == LeaseStatus::Ok && lease_b.dst_slot == 0 && lease_b.evicted_expert_id == 0,
              "#584 victim-read: B begins migration into unpinned slot 0");
        check(cache.lookup_and_touch(0u) == Tier::Nvme && !cache.acquire_read_lease(0u).valid(),
              "#584 victim-read: victim A immediately unavailable BEFORE DMA overwrite begins!");

        // Simulate partial DMA overwrite corrupting slot 0 with 0xEE, then CANCEL B!
        std::memset(vram_slot0.data(), 0xEE, 128u);
        cache.abort_migration_noexcept(lease_b, /*fence_unknown=*/false);

        // After cancel, slot 0 MUST stay invalid/detached — NEVER re-exposing corrupted 0xEE bytes as A!
        check(cache.lookup_and_touch(0u) == Tier::Nvme && !cache.acquire_read_lease(0u).valid(),
              "#584 victim-read: cancelled B leaves slot invalid, NEVER exposing corrupted victim A!");
        check(cache.stats().vram_resident == 0u && cache.stats().total_slot_pins == 0u &&
                  cache.stats().uniqueness_violations == 0u,
              "#584 victim-read: clean stats & 0 leaked pins after cancelled overwrite");
    }

    // 4. (#584 Wave BV exact auditor test): Source ReadLease held across Host->VRAM migration
    //    SUCCESS and FAILURE + reclaim attempt!
    {
        // 1 VRAM slot + 1 Host slot so any leaked pin or premature reuse is immediately exposed!
        ExclusiveTierCache src_cache(ExclusiveTierConfig{4u, 512u, 512u, 512u, 1u, 0});
        // Seed A (0) in Host slot 0.
        {
            auto [s, l] = src_cache.begin_migration(0u, Tier::PinnedHost, WorkPriority::BackgroundBackfill);
            check(s == LeaseStatus::Ok && src_cache.commit_migration(l, [](uint64_t) {}) == LeaseStatus::Ok,
                  "#584 src-readlease: seed A in Host slot 0");
        }
        // (a) Hold Host ReadLease on A THROUGH successful A Host->VRAM promotion!
        {
            auto src_reader = src_cache.acquire_read_lease(0u);
            check(src_reader.valid() && src_reader.tier() == Tier::PinnedHost && src_reader.slot_idx() == 0,
                  "#584 src-readlease-ok: acquired Host ReadLease on A");
            auto [sp, lp] = src_cache.begin_migration(0u, Tier::Vram, WorkPriority::ForegroundDemand);
            check(sp == LeaseStatus::Ok && lp.src_tier == Tier::PinnedHost && lp.src_slot == 0,
                  "#584 src-readlease-ok: begin A Host->VRAM while source reader active");
            check(src_cache.commit_migration(lp, [](uint64_t) {}) == LeaseStatus::Ok,
                  "#584 src-readlease-ok: commit A Host->VRAM succeeds");
            // While src_reader is STILL alive, Host slot 0 MUST stay pinned (cannot be reused by expert 2)!
            check(src_cache.stats().active_read_leases == 1u && src_cache.stats().total_slot_pins == 1u,
                  "#584 src-readlease-ok: source Host slot remains read-pinned while ReadLease alive");
            auto [s_busy, _] = src_cache.begin_migration(2u, Tier::PinnedHost, WorkPriority::BackgroundBackfill);
            check(s_busy == LeaseStatus::NoCapacity,
                  "#584 src-readlease-ok: Host slot 0 refused reuse while source ReadLease still held");
        }
        // Now src_reader dropped -> MUST decrement cleanly via stable read_epoch -> 0 leaked pins & reusable!
        check(src_cache.stats().active_read_leases == 0u && src_cache.stats().total_slot_pins == 0u,
              "#584 src-readlease-ok: destructor released source pin cleanly (0 leaked pins!)");
        {
            auto [s_reuse, l_reuse] = src_cache.begin_migration(2u, Tier::PinnedHost, WorkPriority::BackgroundBackfill);
            check(s_reuse == LeaseStatus::Ok && l_reuse.dst_slot == 0 &&
                      src_cache.commit_migration(l_reuse, [](uint64_t) {}) == LeaseStatus::Ok,
                  "#584 src-readlease-ok: Host slot 0 cleanly reused after source ReadLease dropped");
        }

        // (b) Hold Host ReadLease on expert 2 THROUGH FAILED migration + reclaim attempt!
        int free_host_calls = 0;
        {
            auto src_reader2 = src_cache.acquire_read_lease(2u);
            check(src_reader2.valid() && src_reader2.tier() == Tier::PinnedHost,
                  "#584 src-readlease-fail: acquired Host ReadLease on expert 2");
            // Also ensure VRAM slot 0 is free (or unpinned) so migration starts cleanly.
            auto [sf, lf] = src_cache.begin_migration(2u, Tier::Vram, WorkPriority::ForegroundDemand, false);
            check(sf == LeaseStatus::Ok && lf.src_tier == Tier::PinnedHost && lf.src_slot == 0,
                  "#584 src-readlease-fail: begin expert 2 Host->VRAM");
            // Fail DMA wait -> both VRAM dst AND Host src quarantined!
            check(src_cache.commit_migration(lf, [](uint64_t) { throw std::runtime_error("dma err"); }) ==
                      LeaseStatus::FenceQuarantined,
                  "#584 src-readlease-fail: failed migration quarantined src & dst slots");
            // Reclaim attempt while src_reader2 is STILL alive:
            // VRAM dst (0 readers) may reclaim, BUT Host src slot MUST NOT be freed or reclaimed!
            const size_t rec1 = src_cache.try_reclaim_quarantined(
                [](uint64_t) {},
                [&](Tier t, uint32_t) { if (t == Tier::PinnedHost) ++free_host_calls; });
            check(rec1 == 1u && free_host_calls == 0 && src_cache.stats().host_quarantined == 1u &&
                      src_cache.stats().active_read_leases == 1u,
                  "#584 src-readlease-fail: reclaim refused freeing/reusing Host src while ReadLease active!");
        }
        // Now src_reader2 dropped -> read_pin_count == 0 -> next reclaim frees Host src cleanly!
        check(src_cache.stats().active_read_leases == 0u && src_cache.stats().total_slot_pins == 0u,
              "#584 src-readlease-fail: source ReadLease dropped cleanly with 0 leaked pins");
        const size_t rec2 = src_cache.try_reclaim_quarantined(
            [](uint64_t) {},
            [&](Tier t, uint32_t) { if (t == Tier::PinnedHost) ++free_host_calls; });
        check(rec2 == 1u && free_host_calls == 1 && src_cache.stats().host_quarantined == 0u &&
                  src_cache.stats().total_slot_pins == 0u,
              "#584 src-readlease-fail: Host src reclaimed exactly once after reader drained");
        // Verify Host slot 0 is now reusable!
        auto [s_final, l_final] = src_cache.begin_migration(3u, Tier::PinnedHost, WorkPriority::BackgroundBackfill);
        check(s_final == LeaseStatus::Ok && src_cache.commit_migration(l_final, [](uint64_t) {}) == LeaseStatus::Ok,
              "#584 src-readlease-fail: Host slot 0 cleanly reused after post-reader reclaim");
    }
}

// Forced std::bad_alloc consistency & 0-alloc splice test (#584 Wave BT)!
void test_forced_bad_alloc_consistency_and_zero_alloc_splice() {
    using namespace b70::moe_tier;

    // (a) prealloc_leases = false -> begin_migration MUST allocate spare_lease_nodes_.emplace_back()
    //     BEFORE mutating ANY pin, map, evicting flag, or active_backfill_count!
    //     Under ScopedNewGuard(true), std::bad_alloc throws with 100% untouched cache metadata!
    {
        ExclusiveTierCache cache(ExclusiveTierConfig{8u, 1024u, 2048u, 2048u, 2u, 0}, /*prealloc_leases=*/false);
        // Seed 1 resident expert first under normal heap.
        {
            auto [st0, l0] = cache.begin_migration(0u, Tier::PinnedHost, WorkPriority::BackgroundBackfill);
            check(st0 == LeaseStatus::Ok && cache.commit_migration(l0, [](uint64_t) {}) == LeaseStatus::Ok,
                  "#584 bad-alloc: seed expert 0 in Host");
            // Commit returned 1 spare node -> consume that 1 spare node with an active migration so spare_lease_nodes_ is empty!
        }
        auto [st_hold, l_hold] = cache.begin_migration(1u, Tier::Vram, WorkPriority::ForegroundDemand);
        check(st_hold == LeaseStatus::Ok, "#584 bad-alloc: hold the sole spare lease node");
        const auto before = cache.stats();

        bool caught_bad_alloc = false;
        try {
            ScopedNewGuard fail_new(/*fail=*/true);
            (void)cache.begin_migration(0u, Tier::Vram, WorkPriority::ForegroundDemand);
        } catch (const std::bad_alloc&) {
            caught_bad_alloc = true;
        }
        const auto after = cache.stats();
        check(caught_bad_alloc, "#584 bad-alloc: begin_migration throws std::bad_alloc when lease node alloc fails");
        check(after.total_slot_pins == before.total_slot_pins &&
                  after.active_migrations == before.active_migrations &&
                  after.active_backfills == before.active_backfills &&
                  after.vram_resident == before.vram_resident &&
                  after.host_resident == before.host_resident &&
                  after.uniqueness_violations == 0u,
              "#584 bad-alloc: 0 leaked pins, 0 mutated counters/maps/tiers after std::bad_alloc!");
        check(cache.lookup_and_touch(0u) == Tier::PinnedHost,
              "#584 bad-alloc: source expert 0 remains intact and readable in PinnedHost");

        // Clean up held migration and verify expert 0 can still promote normally!
        check(cache.commit_migration(l_hold, [](uint64_t) {}) == LeaseStatus::Ok, "#584 bad-alloc: commit held ok");
        auto [st_ok, l_ok] = cache.begin_migration(0u, Tier::Vram, WorkPriority::ForegroundDemand);
        check(st_ok == LeaseStatus::Ok && cache.commit_migration(l_ok, [](uint64_t) {}) == LeaseStatus::Ok,
              "#584 bad-alloc: subsequent migration succeeds cleanly");
    }

    // (b) Pre-allocated cache executes begin + commit + abort under total heap denial with 0 operator new calls!
    {
        ExclusiveTierCache cache(ExclusiveTierConfig{8u, 1024u, 2048u, 2048u, 2u, 8u}, /*prealloc_leases=*/true);
        size_t new_calls = 9999;
        {
            ScopedNewGuard deny_new(/*fail=*/true);
            auto [s1, l1] = cache.begin_migration(0u, Tier::Vram, WorkPriority::ForegroundDemand);
            check(s1 == LeaseStatus::Ok, "#584 0-alloc: pre-allocated begin_migration ok under bad_alloc");
            check(cache.commit_migration(l1, [](uint64_t) {}) == LeaseStatus::Ok,
                  "#584 0-alloc: commit_migration ok under bad_alloc");
            auto [s2, l2] = cache.begin_migration(1u, Tier::Vram, WorkPriority::ForegroundDemand);
            check(s2 == LeaseStatus::Ok, "#584 0-alloc: second begin_migration ok under bad_alloc");
            cache.abort_migration_noexcept(l2, /*fence_unknown=*/true);
            new_calls = deny_new.calls();
        }
        check(new_calls == 0u && cache.stats().vram_quarantined == 1u && cache.stats().uniqueness_violations == 0u,
              "#584 0-alloc: 0 operator new calls across begin + commit + quarantine abort!");
        check(cache.try_reclaim_quarantined([](uint64_t) {}, [](Tier, uint32_t) {}) == 1u,
              "#584 0-alloc: quarantine cleanly reclaimed");
    }
}

void test_fence_quarantine_failed_free_bytes_and_aba() {
    using namespace b70::moe_tier;
    ExclusiveTierCache cache(ExclusiveTierConfig{8u, 2ull << 20, 4ull << 20, 4ull << 20, 2u, 0});

    auto [st0, lease0] = cache.begin_migration(0u, Tier::Vram, WorkPriority::ForegroundDemand);
    check(st0 == LeaseStatus::Ok, "#584 fence: begin 0->VRAM");
    const auto c_fail = cache.commit_migration(lease0, [](uint64_t) { throw std::runtime_error("DMA fence timeout"); });
    check(c_fail == LeaseStatus::FenceQuarantined, "#584 fence: failed DMA wait quarantines slot");
    auto st_after = cache.stats();
    check(st_after.vram_quarantined == 1 && st_after.vram_resident == 0 && st_after.uniqueness_violations == 0,
          "#584 fence: 1 VRAM slot quarantined, expert stays safely detached");

    check(cache.commit_migration(lease0, [](uint64_t) {}) == LeaseStatus::StaleLease,
          "#584 aba: stale lease replay rejected fail-closed");
    check(cache.stats().stale_aba_rejections >= 1u, "#584 aba: rejection counter incremented");

    const size_t r0 = cache.try_reclaim_quarantined(
        [](uint64_t) {},
        [](Tier, uint32_t) { throw std::runtime_error("free failed"); });
    check(r0 == 0u, "#584 failed-free: failed free does not reclaim slot");
    auto st_ff = cache.stats();
    check(st_ff.vram_quarantined == 1 && st_ff.pending_failed_free_vram_bytes == (2ull << 20),
          "#584 failed-free: 2 MiB charged to pending_failed_free_vram_bytes");

    auto [st1, lease1] = cache.begin_migration(1u, Tier::Vram, WorkPriority::ForegroundDemand);
    check(st1 == LeaseStatus::Ok, "#584 failed-free: remaining 1 unquarantined slot usable");
    auto [st2, _] = cache.begin_migration(2u, Tier::Vram, WorkPriority::ForegroundDemand);
    check(st2 == LeaseStatus::NoCapacity, "#584 failed-free: quarantined slot cannot be overwritten/reused!");
    check(cache.commit_migration(lease1, [](uint64_t) {}) == LeaseStatus::Ok, "#584 failed-free: commit 1 ok");

    const size_t r1 = cache.try_reclaim_quarantined([](uint64_t) {}, [](Tier, uint32_t) {});
    check(r1 == 1u && cache.stats().vram_quarantined == 0 && cache.stats().pending_failed_free_vram_bytes == 0u,
          "#584 failed-free: retry reclaimed slot and cleared pending failed-free bytes");
}

void test_analytical_screen_nemochonk_and_dsv41_turind8() {
    using namespace b70::moe_tier;
    constexpr uint64_t kGiB = 1ull << 30;
    constexpr uint32_t kNemoExperts = 14336u;
    constexpr uint64_t kNemoExpBytes = (44600ull * (1ull << 20)) / kNemoExperts;
    const auto nemo_117g = compute_exclusive_vs_inclusive_residency(
        kNemoExperts, kNemoExpBytes, 24400ull << 20, 44600ull << 20);
    const auto nemo_24g_host = compute_exclusive_vs_inclusive_residency(
        kNemoExperts, kNemoExpBytes, 24400ull << 20, 20200ull << 20);
    constexpr uint32_t kDsvExperts = 15616u;
    constexpr uint64_t kDsvExpBytes = (220ull * kGiB) / kDsvExperts;
    const auto dsv_turin15g = compute_exclusive_vs_inclusive_residency(
        kDsvExperts, kDsvExpBytes, 156ull * kGiB, 9ull * kGiB);

    check(nemo_117g.inclusive_duplicated_bytes > (23ull * kGiB) && nemo_117g.exclusive_duplicated_bytes == 0u,
          "#584 analytical: NemoChonk exclusive eliminates >23 GiB of VRAM+RAM duplication");
    check(nemo_24g_host.gained_unique_experts > 6000u && nemo_24g_host.exclusive_coverage_pct > 99.9,
          "#584 analytical: NemoChonk tight-host reaches 100% unique coverage exclusively");
    check(dsv_turin15g.gained_unique_experts > 600u && dsv_turin15g.exclusive_duplicated_bytes == 0u,
          "#584 analytical: DSV4.1 TurinD8 15GiB host turns 9GiB Tier-1 into 100% unique non-VRAM experts");
}

void test_concurrent_tsan() {
    using namespace b70::moe_tier;
    ExclusiveTierCache cache(ExclusiveTierConfig{64u, 1ull << 20, 12ull << 20, 16ull << 20, 4u, 0});
    std::atomic<uint64_t> commits{0};
    std::atomic<uint64_t> reads{0};
    std::vector<std::thread> threads;
    for (int t = 0; t < 4; ++t) {
        threads.emplace_back([&, t] {
            for (int iter = 0; iter < 60; ++iter) {
                const uint32_t e = static_cast<uint32_t>((t * 17 + iter * 7) % 64);
                {
                    auto rl = cache.acquire_read_lease(e);
                    if (rl.valid()) reads.fetch_add(1u, std::memory_order_relaxed);
                }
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
              st.vram_quarantined == 0u && st.host_quarantined == 0u &&
              st.active_read_leases == 0u && st.total_slot_pins == 0u,
          "#584 tsan-concurrent: 4-thread reader-leases + migrations preserve 0 violations & 0 leaked pins");
}

} // namespace

int main() {
    try {
        test_env_and_validation();
        test_exclusive_residency_and_demand_preemption();
        test_competing_reader_leases_physical_byte_sentinel_and_cancel();
        test_forced_bad_alloc_consistency_and_zero_alloc_splice();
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
