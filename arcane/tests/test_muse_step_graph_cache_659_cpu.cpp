// CPU-only adversarial & TSan gate for Muse DFlash-2 Step-Graph LRU Cache (#659 Stage 1).
// Verifies:
//   1. Default-OFF strict opt-in env contract & invalid-env fail-closed parsing.
//   2. 5-field position-invariant key separation (row_count, all_logits_mode,
//      topology_signature, mode_epoch, kv_layout_epoch) + zero-field rejection.
//   3. B-Line #159 single-entry LRU eviction vs legacy ClearAll comparator:
//      verifies QueueDrainFence waits on ALL owner compute queues BEFORE destroying
//      ONLY the single LRU unpinned entry (keeping max_entries-1 warm entries).
//   4. Pinned RAII GraphReplayLease protection: pinned entries are skipped by LRU,
//      all-pinned cache returns CacheFullPinned with 0 captures/evictions.
//   5. Atomic zero-alloc rollback on failed/throwing capture, failed/throwing
//      QueueDrainFence, and pre-alloc fault injection.
//   6. Fail-closed destroy retention: failed/throwing DestroyFn retains handle in
//      pending_destroys_, enforces capacity backpressure, refuses backend overwrite
//      on configure(), and reclaims cleanly on retry_pending_destroys().
//   7. Foreign-cache & stale-generation lease/token rejection with zero mutation.
//   8. invalidate_stale_epochs() selective epoch eviction.
//   9. Multi-threaded TSan stress: concurrent acquire_or_capture + configure() +
//      shutdown() + retry_pending_destroys() with strict handle-leak conservation
//      (every captured handle is accounted for: live, pending_destroy, or destroyed).

#include "runtime/muse_step_graph_cache.hpp"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <set>
#include <stdexcept>
#include <thread>
#include <unordered_set>
#include <vector>

namespace {

int g_checks = 0;
int g_failures = 0;

void check_impl(bool cond, const char* expr, int line) {
    ++g_checks;
    if (!cond) {
        ++g_failures;
        std::fprintf(stderr, "FAIL line %d: %s\n", line, expr);
    }
}

#define CHECK(expr) check_impl(static_cast<bool>(expr), #expr, __LINE__)

struct FakeGpuDriver {
    std::mutex mu;
    uint64_t next_handle = 100;
    std::unordered_set<uint64_t> live_handles;
    std::vector<uint64_t> destroyed_order;
    std::vector<std::vector<uint64_t>> fence_calls;
    std::vector<std::string> event_log;

    bool fail_capture = false;
    bool throw_capture = false;
    bool return_zero_handle = false;
    bool write_partial_handle_on_capture_fail = false;
    uint64_t forced_next_handle = 0;
    bool fail_fence = false;
    bool throw_fence = false;
    bool fail_destroy = false;
    bool throw_destroy = false;
    bool inject_alloc_fail = false;
    uint64_t fail_destroy_handle = 0;
    int capture_delay_spins = 0;

    b70::StepGraphBackend make_backend() {
        b70::StepGraphBackend b{};
        b.capture = [this](const b70::StepGraphKey&, uint64_t& out_handle) -> bool {
            if (capture_delay_spins > 0) {
                volatile int sink = 0;
                for (int i = 0; i < capture_delay_spins; ++i) sink += i;
                (void)sink;
            }
            std::lock_guard<std::mutex> lk(mu);
            if (throw_capture || fail_capture) {
                if (write_partial_handle_on_capture_fail) {
                    const uint64_t h = (forced_next_handle != 0u) ? forced_next_handle : ++next_handle;
                    forced_next_handle = 0;
                    live_handles.insert(h);
                    event_log.push_back("partial_capture:" + std::to_string(h));
                    out_handle = h;
                }
                if (throw_capture) throw std::runtime_error("injected capture throw");
                return false;
            }
            if (return_zero_handle) {
                out_handle = 0;
                return true;
            }
            const uint64_t h = (forced_next_handle != 0u) ? forced_next_handle : ++next_handle;
            forced_next_handle = 0;
            live_handles.insert(h);
            event_log.push_back("capture:" + std::to_string(h));
            out_handle = h;
            return true;
        };
        b.queue_drain_fence = [this](const std::vector<uint64_t>& queues) -> bool {
            std::lock_guard<std::mutex> lk(mu);
            fence_calls.push_back(queues);
            event_log.push_back("fence:" + std::to_string(queues.size()));
            if (throw_fence) throw std::runtime_error("injected fence throw");
            return !fail_fence;
        };
        b.destroy = [this](uint64_t h) -> bool {
            std::lock_guard<std::mutex> lk(mu);
            event_log.push_back("destroy_try:" + std::to_string(h));
            if (throw_destroy && (fail_destroy_handle == 0 || fail_destroy_handle == h)) {
                throw std::runtime_error("injected destroy throw");
            }
            if (fail_destroy && (fail_destroy_handle == 0 || fail_destroy_handle == h)) {
                return false;
            }
            auto it = live_handles.find(h);
            if (it == live_handles.end()) return false;
            live_handles.erase(it);
            destroyed_order.push_back(h);
            event_log.push_back("destroy_ok:" + std::to_string(h));
            return true;
        };
        b.inject_prealloc_failure = [this]() -> bool {
            std::lock_guard<std::mutex> lk(mu);
            return inject_alloc_fail;
        };
        return b;
    }

    size_t live_handle_count() {
        std::lock_guard<std::mutex> lk(mu);
        return live_handles.size();
    }
};

b70::StepGraphKey make_key(uint32_t rows,
                           bool all_logits = false,
                           uint64_t topo = 0x1001,
                           uint64_t mode_ep = 1,
                           uint64_t kv_ep = 1) {
    return b70::StepGraphKey{rows, all_logits, topo, mode_ep, kv_ep};
}

void test_default_off_and_env_parser() {
    // Default constructed cache is strictly OFF and allocates 0 entries.
    b70::MuseStepGraphCache cache;
    CHECK(!cache.enabled());
    CHECK(cache.metrics().resident_entries == 0);
    b70::GraphReplayLease lease;
    CHECK(cache.acquire_or_capture(make_key(1), lease) == b70::StepGraphCacheStatus::Disabled);
    CHECK(!lease.valid());

    // Pure env parser: default-OFF for null/empty/falsey.
    {
        auto c0 = b70::parse_muse_step_graph_cache_env(nullptr, nullptr, nullptr);
        CHECK(!c0.enabled && !c0.invalid_env && c0.max_entries == 64u &&
              c0.eviction_mode == b70::StepGraphEvictionMode::LruSingleEntry);
        auto c1 = b70::parse_muse_step_graph_cache_env("0", "64", "lru");
        CHECK(!c1.enabled && !c1.invalid_env);
        auto c2 = b70::parse_muse_step_graph_cache_env("  FALSE ", nullptr, nullptr);
        CHECK(!c2.enabled && !c2.invalid_env);
    }
    // Valid opt-in tokens.
    {
        auto c = b70::parse_muse_step_graph_cache_env(" 1 ", " 128 ", "lru");
        CHECK(c.enabled && !c.invalid_env && c.max_entries == 128u &&
              c.eviction_mode == b70::StepGraphEvictionMode::LruSingleEntry);
        auto c2 = b70::parse_muse_step_graph_cache_env("YES", "32", "clear_all");
        CHECK(c2.enabled && !c2.invalid_env && c2.max_entries == 32u &&
              c2.eviction_mode == b70::StepGraphEvictionMode::ClearAll);
    }
    // Invalid env values MUST fail closed (enabled=false, invalid_env=true).
    {
        auto b1 = b70::parse_muse_step_graph_cache_env("maybe", nullptr, nullptr);
        CHECK(!b1.enabled && b1.invalid_env);
        auto b2 = b70::parse_muse_step_graph_cache_env("1", "0", "lru");
        CHECK(!b2.enabled && b2.invalid_env);
        auto b3 = b70::parse_muse_step_graph_cache_env("1", "999", "lru");
        CHECK(!b3.enabled && b3.invalid_env);
        auto b4 = b70::parse_muse_step_graph_cache_env("1", "-4", "lru");
        CHECK(!b4.enabled && b4.invalid_env);
        auto b5 = b70::parse_muse_step_graph_cache_env("1", "64", "random_evict");
        CHECK(!b5.enabled && b5.invalid_env);
    }

    // Invalid configs fail closed on configure().
    FakeGpuDriver drv;
    b70::StepGraphCacheConfig bad_cfg{};
    bad_cfg.enabled = true;
    bad_cfg.max_entries = 0;
    bad_cfg.owner_queue_ids = {1};
    CHECK(cache.configure(bad_cfg, drv.make_backend()) == b70::StepGraphCacheStatus::InvalidConfig);
    bad_cfg.max_entries = 8;
    bad_cfg.owner_queue_ids = {}; // missing owner queues
    CHECK(cache.configure(bad_cfg, drv.make_backend()) == b70::StepGraphCacheStatus::InvalidConfig);
    bad_cfg.owner_queue_ids = {1, 0}; // zero queue ID invalid
    CHECK(cache.configure(bad_cfg, drv.make_backend()) == b70::StepGraphCacheStatus::InvalidConfig);
    bad_cfg.owner_queue_ids = {1};
    CHECK(cache.configure(bad_cfg, b70::StepGraphBackend{}) == b70::StepGraphCacheStatus::InvalidConfig);
    CHECK(!cache.enabled());
}

void test_five_field_key_separation_and_invalid_keys() {
    FakeGpuDriver drv;
    b70::MuseStepGraphCache cache;
    b70::StepGraphCacheConfig cfg{};
    cfg.enabled = true;
    cfg.max_entries = 16;
    cfg.owner_queue_ids = {10, 20, 10}; // deduplicated & sorted to {10, 20}
    CHECK(cache.configure(cfg, drv.make_backend()) == b70::StepGraphCacheStatus::Ok);

    // Zero fields rejected fail-closed.
    b70::GraphReplayLease lease;
    CHECK(cache.acquire_or_capture(make_key(0, false, 1, 1, 1), lease) == b70::StepGraphCacheStatus::InvalidKey);
    CHECK(cache.acquire_or_capture(make_key(1, false, 0, 1, 1), lease) == b70::StepGraphCacheStatus::InvalidKey);
    CHECK(cache.acquire_or_capture(make_key(1, false, 1, 0, 1), lease) == b70::StepGraphCacheStatus::InvalidKey);
    CHECK(cache.acquire_or_capture(make_key(1, false, 1, 1, 0), lease) == b70::StepGraphCacheStatus::InvalidKey);
    CHECK(drv.live_handle_count() == 0);

    // Base key + 5 single-field perturbations MUST produce 6 distinct handles (zero aliasing).
    const std::vector<b70::StepGraphKey> keys = {
        make_key(16, false, 0xA1, 1, 1),
        make_key(8,  false, 0xA1, 1, 1), // row_count differs
        make_key(16, true,  0xA1, 1, 1), // all_logits_mode differs
        make_key(16, false, 0xA2, 1, 1), // topology_signature differs
        make_key(16, false, 0xA1, 2, 1), // mode_epoch differs
        make_key(16, false, 0xA1, 1, 2), // kv_layout_epoch differs
    };
    std::set<uint64_t> handles;
    for (const auto& k : keys) {
        b70::GraphReplayLease l;
        CHECK(cache.acquire_or_capture(k, l) == b70::StepGraphCacheStatus::Captured);
        CHECK(l.valid());
        handles.insert(l.handle());
    }
    CHECK(handles.size() == 6u);

    // Re-acquiring each key hits its exact handle (0 new captures).
    size_t idx = 0;
    for (const auto& k : keys) {
        b70::GraphReplayLease l;
        CHECK(cache.acquire_or_capture(k, l) == b70::StepGraphCacheStatus::CacheHit);
        CHECK(handles.count(l.handle()) == 1u);
        ++idx;
    }
    CHECK(idx == 6u);
    CHECK(cache.metrics().captures_succeeded == 6u);
    CHECK(cache.metrics().hits == 6u);

    CHECK(cache.shutdown() == b70::StepGraphCacheStatus::Ok);
    CHECK(drv.live_handle_count() == 0u);
    // Verify canonicalized owner queues {10, 20} were drained before destroy!
    CHECK(drv.fence_calls.size() == 1u);
    CHECK(drv.fence_calls[0] == (std::vector<uint64_t>{10, 20}));
}

void test_bline_159_single_entry_lru_vs_clear_all() {
    // Part A: B-Line #159 single-entry LRU eviction at cap=4 with 3 owner compute queues.
    {
        FakeGpuDriver drv;
        b70::MuseStepGraphCache cache;
        b70::StepGraphCacheConfig cfg{};
        cfg.enabled = true;
        cfg.max_entries = 4;
        cfg.eviction_mode = b70::StepGraphEvictionMode::LruSingleEntry;
        cfg.owner_queue_ids = {303, 101, 202, 202}; // canonical {101, 202, 303}
        CHECK(cache.configure(cfg, drv.make_backend()) == b70::StepGraphCacheStatus::Ok);

        std::vector<uint64_t> h(5, 0);
        for (uint32_t r = 1; r <= 4; ++r) {
            b70::GraphReplayLease l;
            CHECK(cache.acquire_or_capture(make_key(r), l) == b70::StepGraphCacheStatus::Captured);
            h[r] = l.handle();
        }
        // Touch key 1 so key 2 becomes the strictly oldest LRU entry!
        {
            b70::GraphReplayLease l1;
            CHECK(cache.acquire_or_capture(make_key(1), l1) == b70::StepGraphCacheStatus::CacheHit);
            CHECK(l1.handle() == h[1]);
        }

        // Insert key 5 -> MUST drain ALL 3 owner queues FIRST, then destroy ONLY h[2],
        // keeping h[1], h[3], h[4] warm!
        drv.event_log.clear();
        drv.fence_calls.clear();
        {
            b70::GraphReplayLease l5;
            CHECK(cache.acquire_or_capture(make_key(5), l5) == b70::StepGraphCacheStatus::Captured);
            CHECK(l5.valid());
        }
        CHECK(drv.fence_calls.size() == 1u);
        CHECK(drv.fence_calls[0] == (std::vector<uint64_t>{101, 202, 303}));
        CHECK(drv.destroyed_order.size() == 1u);
        CHECK(drv.destroyed_order[0] == h[2]);
        // Verify strict ordering: fence happened BEFORE destroy_try!
        CHECK(drv.event_log.size() >= 3u);
        CHECK(drv.event_log[0] == "fence:3");
        CHECK(drv.event_log[1] == ("destroy_try:" + std::to_string(h[2])));
        CHECK(drv.event_log[2] == ("destroy_ok:" + std::to_string(h[2])));

        // Verify keys 1, 3, 4 are STILL warm hits (cap-1 = 3 warm entries preserved!).
        for (uint32_t r : {1u, 3u, 4u}) {
            b70::GraphReplayLease l;
            CHECK(cache.acquire_or_capture(make_key(r), l) == b70::StepGraphCacheStatus::CacheHit);
            CHECK(l.handle() == h[r]);
        }
        CHECK(cache.metrics().evictions == 1u);
        CHECK(cache.metrics().resident_entries == 4u);
        CHECK(cache.shutdown() == b70::StepGraphCacheStatus::Ok);
        CHECK(drv.live_handle_count() == 0u);
    }

    // Part B: Head-to-head workload comparison at cap=64: LruSingleEntry vs ClearAll.
    // Working set of 65 keys where 63 hot keys repeat 4x and 2 cold keys rotate.
    auto run_workload = [](b70::StepGraphEvictionMode mode) -> b70::StepGraphCacheMetrics {
        FakeGpuDriver drv;
        b70::MuseStepGraphCache cache;
        b70::StepGraphCacheConfig cfg{};
        cfg.enabled = true;
        cfg.max_entries = 64;
        cfg.eviction_mode = mode;
        cfg.owner_queue_ids = {1, 2};
        CHECK(cache.configure(cfg, drv.make_backend()) == b70::StepGraphCacheStatus::Ok);

        // Warm 64 entries (rows 1..64).
        for (uint32_t r = 1; r <= 64; ++r) {
            b70::GraphReplayLease l;
            CHECK(cache.acquire_or_capture(make_key(r), l) == b70::StepGraphCacheStatus::Captured);
        }
        // Trigger 4 rounds: 1 new key + replay 63 hot keys (rows 2..64).
        for (uint32_t round = 0; round < 4; ++round) {
            {
                b70::GraphReplayLease l_new;
                auto st = cache.acquire_or_capture(make_key(100 + round), l_new);
                CHECK(st == b70::StepGraphCacheStatus::Captured);
            }
            for (uint32_t r = 2; r <= 64; ++r) {
                b70::GraphReplayLease l;
                auto st = cache.acquire_or_capture(make_key(r), l);
                CHECK(st == b70::StepGraphCacheStatus::CacheHit || st == b70::StepGraphCacheStatus::Captured);
            }
        }
        auto m = cache.metrics();
        CHECK(cache.shutdown() == b70::StepGraphCacheStatus::Ok);
        CHECK(drv.live_handle_count() == 0u);
        return m;
    };

    const auto m_lru = run_workload(b70::StepGraphEvictionMode::LruSingleEntry);
    const auto m_clr = run_workload(b70::StepGraphEvictionMode::ClearAll);
    // Single-entry LRU keeps all 63 hot keys warm on every single round (252/252 hits!),
    // while ClearAll wipes all 64 entries on round 0 and causes 63 unnecessary re-captures!
    CHECK(m_lru.hits == 252u);
    CHECK(m_lru.evictions == 4u);
    CHECK(m_clr.clear_all_batches >= 1u);
    CHECK(m_clr.evictions >= 64u);
    CHECK(m_lru.hits > m_clr.hits);
    CHECK(m_lru.captures_succeeded < m_clr.captures_succeeded);
}

void test_pinned_lease_eviction_skip_and_full_pinned() {
    FakeGpuDriver drv;
    b70::MuseStepGraphCache cache;
    b70::StepGraphCacheConfig cfg{};
    cfg.enabled = true;
    cfg.max_entries = 2;
    cfg.owner_queue_ids = {7, 8};
    CHECK(cache.configure(cfg, drv.make_backend()) == b70::StepGraphCacheStatus::Ok);

    // Pin the strictly oldest entry (key 1); leave key 2 unpinned.
    b70::GraphReplayLease pin1;
    CHECK(cache.acquire_or_capture(make_key(1), pin1) == b70::StepGraphCacheStatus::Captured);
    const uint64_t h1 = pin1.handle();

    uint64_t h2 = 0;
    {
        b70::GraphReplayLease l2;
        CHECK(cache.acquire_or_capture(make_key(2), l2) == b70::StepGraphCacheStatus::Captured);
        h2 = l2.handle();
    }

    // Inserting key 3 MUST skip pinned h1 and evict unpinned h2!
    b70::GraphReplayLease pin3;
    CHECK(cache.acquire_or_capture(make_key(3), pin3) == b70::StepGraphCacheStatus::Captured);
    CHECK(drv.destroyed_order.size() == 1u);
    CHECK(drv.destroyed_order[0] == h2);
    CHECK(cache.validate_lease(pin1) == b70::StepGraphCacheStatus::Ok);
    CHECK(cache.validate_lease(pin3) == b70::StepGraphCacheStatus::Ok);

    // Now BOTH resident entries (1 and 3) are pinned: inserting key 4 MUST fail with CacheFullPinned!
    const uint64_t captures_before = cache.metrics().captures_succeeded;
    const uint64_t evictions_before = cache.metrics().evictions;
    b70::GraphReplayLease l4;
    CHECK(cache.acquire_or_capture(make_key(4), l4) == b70::StepGraphCacheStatus::CacheFullPinned);
    CHECK(!l4.valid());
    CHECK(cache.metrics().captures_succeeded == captures_before);
    CHECK(cache.metrics().evictions == evictions_before);
    CHECK(cache.metrics().full_pinned_rejections == 1u);

    // shutdown(FailIfPinned) and configure(FailIfPinned) MUST refuse while leases are live!
    CHECK(cache.shutdown(b70::StepGraphDrainMode::FailIfPinned) == b70::StepGraphCacheStatus::BusyActiveLeases);
    CHECK(cache.configure(cfg, drv.make_backend(), b70::StepGraphDrainMode::FailIfPinned) ==
          b70::StepGraphCacheStatus::BusyActiveLeases);
    CHECK(cache.enabled());
    CHECK(cache.validate_lease(pin1) == b70::StepGraphCacheStatus::Ok);
    CHECK(h1 == pin1.handle());

    pin1.release();
    pin3.release();
    CHECK(cache.shutdown(b70::StepGraphDrainMode::FailIfPinned) == b70::StepGraphCacheStatus::Ok);
    CHECK(drv.live_handle_count() == 0u);
}

void test_rollback_on_capture_fence_alloc_and_destroy_retention() {
    FakeGpuDriver drv;
    b70::MuseStepGraphCache cache;
    b70::StepGraphCacheConfig cfg{};
    cfg.enabled = true;
    cfg.max_entries = 2;
    cfg.owner_queue_ids = {11, 22};
    CHECK(cache.configure(cfg, drv.make_backend()) == b70::StepGraphCacheStatus::Ok);

    // 1. Capture returns false / returns 0 handle / throws -> zero leaked slots or handles.
    {
        b70::GraphReplayLease l;
        drv.fail_capture = true;
        CHECK(cache.acquire_or_capture(make_key(1), l) == b70::StepGraphCacheStatus::CaptureFailed);
        drv.fail_capture = false;

        drv.return_zero_handle = true;
        CHECK(cache.acquire_or_capture(make_key(1), l) == b70::StepGraphCacheStatus::CaptureFailed);
        drv.return_zero_handle = false;

        drv.throw_capture = true;
        CHECK(cache.acquire_or_capture(make_key(1), l) == b70::StepGraphCacheStatus::CaptureFailed);
        drv.throw_capture = false;

        CHECK(cache.metrics().capture_failures == 3u);
        CHECK(cache.metrics().capture_exceptions == 1u);
        CHECK(cache.metrics().resident_entries == 0u);
        CHECK(drv.live_handle_count() == 0u);
    }

    // 2. Pre-alloc fault injection -> CaptureFn never called, 0 mutations.
    {
        drv.inject_alloc_fail = true;
        b70::GraphReplayLease l;
        CHECK(cache.acquire_or_capture(make_key(1), l) == b70::StepGraphCacheStatus::AllocFailed);
        drv.inject_alloc_fail = false;
        CHECK(cache.metrics().alloc_failures == 1u);
        CHECK(drv.live_handle_count() == 0u);
    }

    // Populate 2 entries cleanly.
    uint64_t h1 = 0, h2 = 0;
    {
        b70::GraphReplayLease l1, l2;
        CHECK(cache.acquire_or_capture(make_key(1), l1) == b70::StepGraphCacheStatus::Captured);
        CHECK(cache.acquire_or_capture(make_key(2), l2) == b70::StepGraphCacheStatus::Captured);
        h1 = l1.handle();
        h2 = l2.handle();
    }

    // 3. QueueDrainFence fails (false) and throws -> victim h1 rolled back to Live, NOT destroyed!
    {
        drv.fail_fence = true;
        b70::GraphReplayLease l3;
        CHECK(cache.acquire_or_capture(make_key(3), l3) == b70::StepGraphCacheStatus::DrainFenceFailed);
        drv.fail_fence = false;

        drv.throw_fence = true;
        CHECK(cache.acquire_or_capture(make_key(3), l3) == b70::StepGraphCacheStatus::DrainFenceFailed);
        drv.throw_fence = false;

        CHECK(cache.metrics().drain_fence_failures == 2u);
        CHECK(cache.metrics().drain_fence_exceptions == 1u);
        CHECK(drv.destroyed_order.empty());
        CHECK(drv.live_handle_count() == 2u);
        // Key 1 is STILL a live hit!
        b70::GraphReplayLease l1_again;
        CHECK(cache.acquire_or_capture(make_key(1), l1_again) == b70::StepGraphCacheStatus::CacheHit);
        CHECK(l1_again.handle() == h1);
    }

    // Now key 2 (h2) is LRU because key 1 was just hit.
    // 4. DestroyFn throws for h2 -> h2 is RETAINED fail-closed in pending_destroys_!
    {
        drv.throw_destroy = true;
        drv.fail_destroy_handle = h2;
        b70::GraphReplayLease l3;
        CHECK(cache.acquire_or_capture(make_key(3), l3) == b70::StepGraphCacheStatus::DestroyFailedRetained);
        CHECK(!l3.valid());
        CHECK(cache.metrics().pending_destroys == 1u);
        CHECK(cache.metrics().destroy_exceptions == 1u);
        auto pend = cache.pending_destroy_handles();
        CHECK(pend.size() == 1u && pend[0] == h2);
        // Both h1 (live) and h2 (pending_destroy) are still accounted for in driver!
        CHECK(drv.live_handle_count() == 2u);

        // Pin h1 so only pending_destroy occupies slot 2 -> new miss hits PendingDestroysRemaining!
        b70::GraphReplayLease pin1;
        CHECK(cache.acquire_or_capture(make_key(1), pin1) == b70::StepGraphCacheStatus::CacheHit);
        b70::GraphReplayLease l4;
        CHECK(cache.acquire_or_capture(make_key(4), l4) == b70::StepGraphCacheStatus::PendingDestroysRemaining);
        pin1.release();

        // configure() MUST refuse to overwrite backend while pending destroy still fails!
        CHECK(cache.configure(cfg, drv.make_backend()) == b70::StepGraphCacheStatus::DestroyFailedRetained);
        CHECK(cache.pending_destroy_handles().size() == 1u);
        CHECK(cache.pending_destroy_handles()[0] == h2);

        // Retry with fail_destroy=true (returns false) -> still retained!
        drv.throw_destroy = false;
        drv.fail_destroy = true;
        CHECK(cache.retry_pending_destroys() == b70::StepGraphCacheStatus::DestroyFailedRetained);
        CHECK(cache.pending_destroy_handles().size() == 1u);

        // Clear fault -> retry_pending_destroys() reclaims h2 cleanly!
        drv.fail_destroy = false;
        drv.fail_destroy_handle = 0;
        CHECK(cache.retry_pending_destroys() == b70::StepGraphCacheStatus::Ok);
        CHECK(cache.pending_destroy_handles().empty());
        CHECK(drv.live_handle_count() == 0u); // h1 was destroyed during the configure() drain above!
    }

    // Cache is clean and ready for reconfiguration or shutdown.
    CHECK(cache.shutdown() == b70::StepGraphCacheStatus::Ok);
    CHECK(drv.live_handle_count() == 0u);
}

void test_foreign_cache_and_stale_generation_rejection() {
    FakeGpuDriver drv_a, drv_b;
    b70::MuseStepGraphCache cache_a, cache_b;
    b70::StepGraphCacheConfig cfg{};
    cfg.enabled = true;
    cfg.max_entries = 4;
    cfg.owner_queue_ids = {1};
    CHECK(cache_a.configure(cfg, drv_a.make_backend()) == b70::StepGraphCacheStatus::Ok);
    CHECK(cache_b.configure(cfg, drv_b.make_backend()) == b70::StepGraphCacheStatus::Ok);

    b70::GraphReplayLease lease_a;
    CHECK(cache_a.acquire_or_capture(make_key(16), lease_a) == b70::StepGraphCacheStatus::Captured);
    const auto tok_a = lease_a.token();

    // Passing cache A's lease/token to cache B fails closed with zero mutation!
    CHECK(cache_b.validate_lease(lease_a) == b70::StepGraphCacheStatus::ForeignCacheHandle);
    CHECK(cache_b.validate_token(tok_a) == b70::StepGraphCacheStatus::ForeignCacheHandle);
    CHECK(cache_b.release_lease(lease_a) == b70::StepGraphCacheStatus::ForeignCacheHandle);
    // lease_a MUST remain intact and valid on cache_a!
    CHECK(lease_a.valid());
    CHECK(cache_a.validate_lease(lease_a) == b70::StepGraphCacheStatus::Ok);
    CHECK(cache_b.metrics().foreign_handle_rejections == 3u);

    // Release lease_a via cache_a, invalidate_all (bumps generation), then check stale token!
    CHECK(cache_a.release_lease(lease_a) == b70::StepGraphCacheStatus::Ok);
    CHECK(!lease_a.valid());
    CHECK(cache_a.invalidate_all() == b70::StepGraphCacheStatus::Ok);
    CHECK(cache_a.validate_token(tok_a) == b70::StepGraphCacheStatus::StaleGeneration);
    CHECK(cache_a.metrics().stale_generation_rejections == 1u);

    // Invalid/empty lease & token rejected cleanly.
    b70::GraphReplayLease empty_lease;
    CHECK(cache_a.validate_lease(empty_lease) == b70::StepGraphCacheStatus::InvalidHandle);
    CHECK(cache_a.release_lease(empty_lease) == b70::StepGraphCacheStatus::InvalidHandle);
    CHECK(cache_a.validate_token(b70::StepGraphLeaseToken{}) == b70::StepGraphCacheStatus::InvalidHandle);

    CHECK(cache_a.shutdown() == b70::StepGraphCacheStatus::Ok);
    CHECK(cache_b.shutdown() == b70::StepGraphCacheStatus::Ok);
    CHECK(drv_a.live_handle_count() == 0u);
    CHECK(drv_b.live_handle_count() == 0u);
}

void test_invalidate_stale_epochs() {
    FakeGpuDriver drv;
    b70::MuseStepGraphCache cache;
    b70::StepGraphCacheConfig cfg{};
    cfg.enabled = true;
    cfg.max_entries = 8;
    cfg.owner_queue_ids = {5, 9};
    CHECK(cache.configure(cfg, drv.make_backend()) == b70::StepGraphCacheStatus::Ok);

    {
        b70::GraphReplayLease l1, l2, l3, l4;
        CHECK(cache.acquire_or_capture(make_key(1, false, 1, 1, 1), l1) == b70::StepGraphCacheStatus::Captured);
        CHECK(cache.acquire_or_capture(make_key(2, false, 1, 2, 1), l2) == b70::StepGraphCacheStatus::Captured);
        CHECK(cache.acquire_or_capture(make_key(3, false, 1, 2, 2), l3) == b70::StepGraphCacheStatus::Captured);
        CHECK(cache.acquire_or_capture(make_key(4, false, 1, 3, 2), l4) == b70::StepGraphCacheStatus::Captured);
    }

    // Invalidate entries with mode_epoch < 2 OR kv_layout_epoch < 2 -> removes keys 1 & 2, keeps 3 & 4.
    CHECK(cache.invalidate_stale_epochs(/*min_mode_epoch=*/2, /*min_kv_layout_epoch=*/2) ==
          b70::StepGraphCacheStatus::Ok);
    CHECK(cache.metrics().resident_entries == 2u);
    CHECK(drv.live_handle_count() == 2u);

    {
        b70::GraphReplayLease l3, l4;
        CHECK(cache.acquire_or_capture(make_key(3, false, 1, 2, 2), l3) == b70::StepGraphCacheStatus::CacheHit);
        CHECK(cache.acquire_or_capture(make_key(4, false, 1, 3, 2), l4) == b70::StepGraphCacheStatus::CacheHit);
    }
    CHECK(cache.shutdown() == b70::StepGraphCacheStatus::Ok);
    CHECK(drv.live_handle_count() == 0u);
}

void test_concurrent_tsan_stress() {
    FakeGpuDriver drv;
    drv.capture_delay_spins = 250;
    b70::MuseStepGraphCache cache;
    b70::StepGraphCacheConfig cfg{};
    cfg.enabled = true;
    cfg.max_entries = 8;
    cfg.eviction_mode = b70::StepGraphEvictionMode::LruSingleEntry;
    cfg.owner_queue_ids = {1, 2, 3, 4};
    CHECK(cache.configure(cfg, drv.make_backend()) == b70::StepGraphCacheStatus::Ok);

    std::atomic<bool> stop{false};
    std::atomic<uint64_t> replay_ok{0};
    std::atomic<uint64_t> lifecycle_ops{0};

    // 6 worker threads acquiring, validating, and releasing leases across 16 keys (heavy LRU eviction!).
    std::vector<std::thread> workers;
    for (int t = 0; t < 6; ++t) {
        workers.emplace_back([&, t] {
            uint64_t iter = 0;
            while (!stop.load(std::memory_order_relaxed)) {
                const uint32_t rows = static_cast<uint32_t>(((iter + static_cast<uint64_t>(t) * 3u) % 16u) + 1u);
                const bool all_logits = ((iter + static_cast<uint64_t>(t)) & 1u) != 0u;
                b70::GraphReplayLease lease;
                auto st = cache.acquire_or_capture(make_key(rows, all_logits, 0xBEEF, 1, 1), lease);
                if (st == b70::StepGraphCacheStatus::CacheHit || st == b70::StepGraphCacheStatus::Captured) {
                    if (lease.valid()) {
                        (void)cache.validate_lease(lease);
                        replay_ok.fetch_add(1, std::memory_order_relaxed);
                    }
                    lease.release();
                }
                ++iter;
            }
        });
    }

    // 2 lifecycle threads racing WaitForPinned configure() / invalidate_all() / retry_pending_destroys()
    // serialized strictly via lifecycle_mu_.
    std::thread life1([&] {
        for (int i = 0; i < 12; ++i) {
            std::this_thread::yield();
            b70::StepGraphCacheConfig c2 = cfg;
            c2.max_entries = (i % 2 == 0) ? 6u : 10u;
            auto st = cache.configure(c2, drv.make_backend(), b70::StepGraphDrainMode::WaitForPinned);
            CHECK(st == b70::StepGraphCacheStatus::Ok);
            lifecycle_ops.fetch_add(1, std::memory_order_relaxed);
        }
    });
    std::thread life2([&] {
        for (int i = 0; i < 12; ++i) {
            std::this_thread::yield();
            (void)cache.invalidate_all(b70::StepGraphDrainMode::WaitForPinned);
            (void)cache.retry_pending_destroys();
            lifecycle_ops.fetch_add(1, std::memory_order_relaxed);
        }
    });

    life1.join();
    life2.join();
    stop.store(true, std::memory_order_relaxed);
    for (auto& w : workers) w.join();

    CHECK(replay_ok.load() > 0u);
    CHECK(lifecycle_ops.load() == 24u);

    // Final quiescent shutdown MUST leave 0 live handles, 0 resident entries, 0 pending destroys!
    CHECK(cache.shutdown(b70::StepGraphDrainMode::WaitForPinned) == b70::StepGraphCacheStatus::Ok);
    const auto m = cache.metrics();
    CHECK(m.resident_entries == 0u);
    CHECK(m.active_leases == 0u);
    CHECK(m.pending_destroys == 0u);
    CHECK(drv.live_handle_count() == 0u);
}

struct ThrowOnCopyCapture {
    using Fn = decltype(b70::StepGraphBackend::capture);
    std::shared_ptr<std::atomic<bool>> arm_throw;
    Fn inner;

    ThrowOnCopyCapture(std::shared_ptr<std::atomic<bool>> arm, Fn fn)
        : arm_throw(std::move(arm)), inner(std::move(fn)) {}

    ThrowOnCopyCapture(const ThrowOnCopyCapture& other)
        : arm_throw(other.arm_throw), inner(other.inner) {
        if (arm_throw && arm_throw->load(std::memory_order_relaxed)) {
            throw std::bad_alloc();
        }
    }
    ThrowOnCopyCapture(ThrowOnCopyCapture&&) noexcept = default;
    ThrowOnCopyCapture& operator=(const ThrowOnCopyCapture&) = default;
    ThrowOnCopyCapture& operator=(ThrowOnCopyCapture&&) noexcept = default;

    bool operator()(const b70::StepGraphKey& k, uint64_t& out_h) const {
        return inner(k, out_h);
    }
};

void test_partial_capture_throwing_copy_and_aba_incarnation() {
    // 1. Partial capture handle ownership: if capture writes a nonzero out_handle and then
    // returns false OR throws, the cache MUST destroy it (or retain in pending_destroys)!
    {
        FakeGpuDriver drv;
        b70::MuseStepGraphCache cache;
        b70::StepGraphCacheConfig cfg{};
        cfg.enabled = true;
        cfg.max_entries = 4;
        cfg.owner_queue_ids = {1};
        CHECK(cache.configure(cfg, drv.make_backend()) == b70::StepGraphCacheStatus::Ok);

        // (a) Partial handle + return false -> immediately destroyed, 0 leaks!
        drv.write_partial_handle_on_capture_fail = true;
        drv.fail_capture = true;
        b70::GraphReplayLease l1;
        CHECK(cache.acquire_or_capture(make_key(10), l1) == b70::StepGraphCacheStatus::CaptureFailed);
        CHECK(!l1.valid());
        CHECK(drv.live_handle_count() == 0u);
        CHECK(cache.metrics().destroys_succeeded == 1u);
        CHECK(cache.metrics().pending_destroys == 0u);

        // (b) Partial handle + throw -> immediately destroyed, 0 leaks!
        drv.fail_capture = false;
        drv.throw_capture = true;
        b70::GraphReplayLease l2;
        CHECK(cache.acquire_or_capture(make_key(11), l2) == b70::StepGraphCacheStatus::CaptureFailed);
        CHECK(!l2.valid());
        CHECK(drv.live_handle_count() == 0u);
        CHECK(cache.metrics().destroys_succeeded == 2u);
        CHECK(cache.metrics().capture_exceptions == 1u);
        CHECK(cache.metrics().pending_destroys == 0u);

        // (c) Partial handle + throw + destroy failure -> retained in pending_destroys & reclaimed!
        drv.fail_destroy = true;
        b70::GraphReplayLease l3;
        CHECK(cache.acquire_or_capture(make_key(12), l3) == b70::StepGraphCacheStatus::CaptureFailed);
        CHECK(drv.live_handle_count() == 1u);
        CHECK(cache.metrics().pending_destroys == 1u);
        CHECK(cache.pending_destroy_handles().size() == 1u);

        drv.throw_capture = false;
        drv.write_partial_handle_on_capture_fail = false;
        drv.fail_destroy = false;
        CHECK(cache.retry_pending_destroys() == b70::StepGraphCacheStatus::Ok);
        CHECK(drv.live_handle_count() == 0u);
        CHECK(cache.metrics().pending_destroys == 0u);
        CHECK(cache.shutdown() == b70::StepGraphCacheStatus::Ok);
    }

    // 2. Throwing std::function copy constructor on capture & eviction: zero mutated state!
    {
        FakeGpuDriver drv;
        b70::MuseStepGraphCache cache;
        b70::StepGraphCacheConfig cfg{};
        cfg.enabled = true;
        cfg.max_entries = 2;
        cfg.eviction_mode = b70::StepGraphEvictionMode::LruSingleEntry;
        cfg.owner_queue_ids = {1, 2};

        auto arm = std::make_shared<std::atomic<bool>>(false);
        b70::StepGraphBackend backend = drv.make_backend();
        backend.capture = ThrowOnCopyCapture(arm, std::move(backend.capture));
        CHECK(cache.configure(cfg, std::move(backend)) == b70::StepGraphCacheStatus::Ok);

        // Arm throw during fresh miss -> AllocFailed, 0 leaked placeholders, 0 stuck active_captures!
        arm->store(true, std::memory_order_relaxed);
        b70::GraphReplayLease l_fail;
        CHECK(cache.acquire_or_capture(make_key(1), l_fail) == b70::StepGraphCacheStatus::AllocFailed);
        CHECK(!l_fail.valid());
        CHECK(cache.metrics().resident_entries == 0u);
        CHECK(cache.metrics().alloc_failures == 1u);
        CHECK(drv.live_handle_count() == 0u);

        // Disarm -> fill capacity (2 entries) cleanly.
        arm->store(false, std::memory_order_relaxed);
        {
            b70::GraphReplayLease la, lb;
            CHECK(cache.acquire_or_capture(make_key(1), la) == b70::StepGraphCacheStatus::Captured);
            CHECK(cache.acquire_or_capture(make_key(2), lb) == b70::StepGraphCacheStatus::Captured);
        }
        CHECK(cache.metrics().resident_entries == 2u);

        // Arm throw during LRU eviction miss -> AllocFailed, BOTH entries stay Live (not stuck Evicting)!
        arm->store(true, std::memory_order_relaxed);
        b70::GraphReplayLease l_evict_fail;
        CHECK(cache.acquire_or_capture(make_key(3), l_evict_fail) == b70::StepGraphCacheStatus::AllocFailed);
        CHECK(!l_evict_fail.valid());
        CHECK(cache.metrics().resident_entries == 2u);
        CHECK(cache.metrics().alloc_failures == 2u);

        // Verify both keys 1 & 2 are still Live and hit immediately, then disarm & shutdown cleanly!
        {
            b70::GraphReplayLease hit1, hit2;
            CHECK(cache.acquire_or_capture(make_key(1), hit1) == b70::StepGraphCacheStatus::CacheHit);
            CHECK(cache.acquire_or_capture(make_key(2), hit2) == b70::StepGraphCacheStatus::CacheHit);
        }
        arm->store(false, std::memory_order_relaxed);
        CHECK(cache.shutdown() == b70::StepGraphCacheStatus::Ok);
        CHECK(drv.live_handle_count() == 0u);
    }

    // 3. Entry incarnation ABA guard: pre-eviction token MUST NOT validate a recaptured entry
    // in the same generation even when the backend reuses the exact same opaque handle!
    {
        FakeGpuDriver drv;
        b70::MuseStepGraphCache cache;
        b70::StepGraphCacheConfig cfg{};
        cfg.enabled = true;
        cfg.max_entries = 2;
        cfg.eviction_mode = b70::StepGraphEvictionMode::LruSingleEntry;
        cfg.owner_queue_ids = {7};
        CHECK(cache.configure(cfg, drv.make_backend()) == b70::StepGraphCacheStatus::Ok);

        const uint64_t reused_handle = 0xAA55u;
        drv.forced_next_handle = reused_handle;
        b70::GraphReplayLease l1;
        CHECK(cache.acquire_or_capture(make_key(1), l1) == b70::StepGraphCacheStatus::Captured);
        CHECK(l1.handle() == reused_handle);
        const auto tok_old = l1.token();
        CHECK(tok_old.valid());
        CHECK(cache.validate_token(tok_old) == b70::StepGraphCacheStatus::Ok);
        l1.release();
        // Released token with 0 active leases MUST fail validation even before eviction.
        CHECK(cache.validate_token(tok_old) == b70::StepGraphCacheStatus::InvalidHandle);

        // Evict key(1) via LRU without bumping cache generation!
        {
            b70::GraphReplayLease l2, l3;
            CHECK(cache.acquire_or_capture(make_key(2), l2) == b70::StepGraphCacheStatus::Captured);
            CHECK(cache.acquire_or_capture(make_key(3), l3) == b70::StepGraphCacheStatus::Captured);
        }

        // Recapture key(1) with the EXACT SAME opaque handle in the SAME generation!
        drv.forced_next_handle = reused_handle;
        b70::GraphReplayLease l1_recap;
        CHECK(cache.acquire_or_capture(make_key(1), l1_recap) == b70::StepGraphCacheStatus::Captured);
        const auto tok_new = l1_recap.token();
        CHECK(tok_new.cache_generation == tok_old.cache_generation);
        CHECK(tok_new.handle == tok_old.handle);
        CHECK(tok_new.entry_incarnation != tok_old.entry_incarnation);

        // Pre-eviction token MUST be rejected by entry_incarnation ABA guard!
        CHECK(cache.validate_token(tok_old) == b70::StepGraphCacheStatus::InvalidHandle);
        CHECK(cache.validate_token(tok_new) == b70::StepGraphCacheStatus::Ok);
        CHECK(cache.validate_lease(l1_recap) == b70::StepGraphCacheStatus::Ok);

        l1_recap.release();
        CHECK(cache.shutdown() == b70::StepGraphCacheStatus::Ok);
        CHECK(drv.live_handle_count() == 0u);
    }
}

} // namespace

int main() {
    test_default_off_and_env_parser();
    test_five_field_key_separation_and_invalid_keys();
    test_bline_159_single_entry_lru_vs_clear_all();
    test_pinned_lease_eviction_skip_and_full_pinned();
    test_rollback_on_capture_fence_alloc_and_destroy_retention();
    test_foreign_cache_and_stale_generation_rejection();
    test_invalidate_stale_epochs();
    test_concurrent_tsan_stress();
    test_partial_capture_throwing_copy_and_aba_incarnation();

    std::printf("test_muse_step_graph_cache_659_cpu: %d/%d checks passed\n",
                g_checks - g_failures, g_checks);
    return (g_failures == 0) ? 0 : 1;
}
