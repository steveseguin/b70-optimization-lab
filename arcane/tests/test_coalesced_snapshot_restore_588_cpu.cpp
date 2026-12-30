// Host-only CPU test & Stage 1 screen for runtime/coalesced_snapshot_restore.hpp (issue #588).
// Verifies:
//   - Bounded coalesced staging cap & Muse 52L TP2 364 -> 6..12 H2D reduction
//   - Parallel CRC32C zero-loss rollback
//   - Hole (a): Partial-submit throw records slice-1 fence into preallocated ScatterProgressSink and quarantines stage!
//   - Hole (b): Sequential 16 MiB quarantined + 16 MiB new vs 16 MiB cap refuses StagingBudgetExhausted,
//               concurrent 16 MiB + 16 MiB vs 16 MiB cap refuses StagingBudgetExhausted, and private per-op
//               quarantine tickets never contend across concurrent restores!
//   - Hole (c): Final-wait cancel & live destination byte-sentinel protection (RAII LiveReadLease + shadow publish)!
//   - Wave BV: Blank wait_cb with recorded async fence fails closed & quarantines (and blank wait_cb in reclaim
//              refuses freeing!), blank commit_publish_fn refused fail-closed, and throwing/false commit_publish_fn
//              rolls back metadata cleanly!
//   - 4-thread TSan concurrency stress.
//
// Build: g++ / clang++ -O2 -std=c++20 -Wall -Wextra -Werror -pthread -fsanitize=address,undefined
//        -Iarcane/include -Iarcane/include/runtime arcane/tests/test_coalesced_snapshot_restore_588_cpu.cpp
#include "runtime/coalesced_snapshot_restore.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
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

void test_env_and_plan_bounds() {
    using namespace b70::snapshot_restore;
    auto c0 = parse_coalesced_restore_env(nullptr, nullptr);
    check(!c0.enabled && !c0.invalid_env && c0.stage_cap_bytes == (16ull << 20), "#588 env: default OFF, 16 MiB cap");
    auto c1 = parse_coalesced_restore_env("1", "32");
    check(c1.enabled && !c1.invalid_env && c1.stage_cap_bytes == (32ull << 20), "#588 env: ON 32 MiB");
    auto b1 = parse_coalesced_restore_env("auto", nullptr);
    check(!b1.enabled && b1.invalid_env, "#588 env: invalid flag fails closed");
    auto b2 = parse_coalesced_restore_env("1", "0");
    check(!b2.enabled && b2.invalid_env, "#588 env: 0 MiB stage fails closed");

    uint8_t dummy[8]{};
    bool threw = false;
    try { (void)build_coalesced_restore_plan({RestoreSlice{0, 0, 100, dummy, nullptr, 16}}, 64, 1024); }
    catch (const std::out_of_range&) { threw = true; }
    check(threw, "#588 plan: OOB slice rejected");

    threw = false;
    try { (void)build_coalesced_restore_plan({RestoreSlice{0, 0, 0, nullptr, nullptr, 16}}, 64, 1024); }
    catch (const std::invalid_argument&) { threw = true; }
    check(threw, "#588 plan: null dst_primary rejected");
}

void test_coalesced_muse_like_restore_parity_and_crc_rollback() {
    using namespace b70::snapshot_restore;
    constexpr uint32_t kRanks = 2;
    constexpr uint32_t kLayers = 52;
    constexpr uint64_t kGlobalSliceBytes = 4096;
    constexpr uint64_t kSwaSliceBytes = 1024;
    constexpr uint64_t kStageCap = 65536;

    std::vector<uint8_t> blob;
    std::vector<std::vector<uint8_t>> dst_primary_bufs;
    std::vector<std::vector<uint8_t>> dst_twin_bufs;
    std::vector<RestoreSlice> slices;

    uint64_t cur_off = 0;
    for (uint32_t r = 0; r < kRanks; ++r) {
        for (uint32_t l = 0; l < kLayers; ++l) {
            const bool is_swa = (l % 4 != 3);
            const uint64_t sz = is_swa ? kSwaSliceBytes : kGlobalSliceBytes;
            for (int kv = 0; kv < 2; ++kv) {
                dst_primary_bufs.emplace_back(static_cast<size_t>(sz), 0xCCu);
                dst_twin_bufs.emplace_back(is_swa ? static_cast<size_t>(sz) : 0u, 0xDDu);
                cur_off += sz;
            }
        }
    }
    blob.resize(static_cast<size_t>(cur_off));
    for (size_t i = 0; i < blob.size(); ++i) blob[i] = static_cast<uint8_t>((i * 131u + 17u) & 0xFFu);

    size_t idx = 0;
    uint64_t off = 0;
    for (uint32_t r = 0; r < kRanks; ++r) {
        for (uint32_t l = 0; l < kLayers; ++l) {
            const bool is_swa = (l % 4 != 3);
            const uint64_t sz = is_swa ? kSwaSliceBytes : kGlobalSliceBytes;
            for (int kv = 0; kv < 2; ++kv) {
                slices.push_back(RestoreSlice{
                    r, l, off,
                    dst_primary_bufs[idx].data(),
                    is_swa ? dst_twin_bufs[idx].data() : nullptr,
                    sz
                });
                off += sz;
                ++idx;
            }
        }
    }

    const auto plan = build_coalesced_restore_plan(slices, blob.size(), kStageCap);
    check(plan.naive_h2d_submissions == 364u, "#588 plan: exact 364 naive H2D submissions (182/rank)");
    check(plan.coalesced_h2d_submissions <= 12u, "#588 plan: collapsed to <=12 bounded coalesced batches");
    for (const auto& b : plan.batches) {
        check(b.total_bytes <= kStageCap && b.total_bytes > 0u, "#588 plan: every batch strictly <= stage_cap_bytes");
    }

    const auto crc_serial = compute_batch_crc32c(plan, blob.data(), blob.size(), 1u);
    const auto crc_par = compute_batch_crc32c(plan, blob.data(), blob.size(), 4u);
    check(crc_serial == crc_par && !crc_par.empty(), "#588 crc: parallel 4-thread CRC32C matches serial bit-for-bit");

    CoalescedRestoreCoordinator coord(/*max_staging_bytes=*/2u * kStageCap);
    const uint64_t ep0 = coord.begin_new_session_epoch(/*snapshot_id=*/10u, /*prefix_tokens=*/1024u);

    {
        auto bad_blob = blob;
        bad_blob[bad_blob.size() / 2] ^= 0x01u;
        int scatter_calls = 0;
        const auto res = coord.execute_restore(
            plan, bad_blob.data(), bad_blob.size(), crc_par, ep0, 20u, 8192u,
            [&](const CoalescedBatch&, const uint8_t*, ScatterProgressSink&) -> uint64_t { ++scatter_calls; return 1u; },
            [](uint64_t) {},
            []() { return true; });
        check(res.status == RestoreStatus::CrcMismatchRolledBack && scatter_calls == 0,
              "#588 crc-rollback: 1-bit corruption aborted BEFORE any GPU H2D write!");
        const auto st = coord.current_state();
        check(st.session_epoch == ep0 && st.active_snapshot_id == 10u && st.active_prefix_tokens == 1024u,
              "#588 crc-rollback: prior live session metadata untouched");
    }

    {
        uint64_t next_fence = 100;
        bool published = false;
        const auto res = coord.execute_restore(
            plan, blob.data(), blob.size(), crc_par, ep0, 20u, 8192u,
            [&](const CoalescedBatch& b, const uint8_t* stage_ptr, ScatterProgressSink& prog) -> uint64_t {
                for (const auto& sub : b.subslices) {
                    std::memcpy(sub.dst_primary, stage_ptr + sub.stage_offset, static_cast<size_t>(sub.bytes));
                    if (sub.dst_twin) {
                        std::memcpy(sub.dst_twin, stage_ptr + sub.stage_offset, static_cast<size_t>(sub.bytes));
                    }
                }
                const uint64_t f = ++next_fence;
                prog.record_submitted_fence(f);
                return f;
            },
            [](uint64_t) {},
            [&]() { published = true; return true; });
        check(res.status == RestoreStatus::Committed && published && res.batches_transferred == plan.batches.size() &&
                  res.bytes_transferred == plan.total_payload_bytes && coord.charged_staging_bytes() == 0u,
              "#588 restore: coalesced restore committed all batches and released staging budget");

        bool all_exact = true;
        for (const auto& sl : slices) {
            if (std::memcmp(sl.dst_primary, blob.data() + sl.src_offset, static_cast<size_t>(sl.bytes)) != 0)
                all_exact = false;
            if (sl.dst_twin &&
                std::memcmp(sl.dst_twin, blob.data() + sl.src_offset, static_cast<size_t>(sl.bytes)) != 0)
                all_exact = false;
        }
        check(all_exact, "#588 restore: 100% byte-exact parity across all 208 primary + 156 twin slices!");
    }
}

void test_wave_bt_and_bv_fail_closed_holes() {
    using namespace b70::snapshot_restore;
    constexpr uint64_t kCap16M = 16ull << 20;
    constexpr uint64_t kPayload = 4096;
    std::vector<uint8_t> blob(kPayload, 0x5Au);
    std::vector<uint8_t> live_dest(kPayload, 0xA5u);
    std::vector<uint8_t> shadow_dest(kPayload, 0x00u);

    const auto plan = build_coalesced_restore_plan(
        {RestoreSlice{0, 0, 0, shadow_dest.data(), nullptr, 2048},
         RestoreSlice{0, 1, 2048, shadow_dest.data() + 2048, nullptr, 2048}},
        blob.size(), kCap16M);
    const auto crcs = compute_batch_crc32c(plan, blob.data(), blob.size(), 1u);

    CoalescedRestoreCoordinator coord(/*max_staging_bytes=*/kCap16M);
    const uint64_t ep0 = coord.begin_new_session_epoch(1u, 128u);

    // ---- Wave BV Hole (b1): Blank commit_publish_fn MUST fail closed up front (0 DMA, 0 state change)! ----
    {
        int scatter_calls = 0;
        const auto r_blank_pub = coord.execute_restore(
            plan, blob.data(), blob.size(), crcs, ep0, 2u, 256u,
            [&](const CoalescedBatch&, const uint8_t*, ScatterProgressSink& p) -> uint64_t {
                ++scatter_calls; p.mark_sync_completed(); return 0u;
            },
            [](uint64_t) {},
            /*commit_publish_fn=*/nullptr);
        check(r_blank_pub.status == RestoreStatus::InvalidPublishCallback && scatter_calls == 0 &&
                  coord.current_state().session_epoch == ep0 && coord.charged_staging_bytes() == 0u,
              "#588 bv-publish: blank commit_publish_fn rejected fail-closed before DMA");
    }

    // ---- Wave BV Hole (b2): Throwing & false-returning commit_publish_fn roll back metadata cleanly! ----
    {
        const auto r_throw_pub = coord.execute_restore(
            plan, blob.data(), blob.size(), crcs, ep0, 2u, 256u,
            [&](const CoalescedBatch& b, const uint8_t* sp, ScatterProgressSink& p) -> uint64_t {
                for (const auto& s : b.subslices) std::memcpy(s.dst_primary, sp + s.stage_offset, size_t(s.bytes));
                p.mark_sync_completed();
                return 0u;
            },
            /*wait_fence_fn=*/nullptr, // explicitly allowed ONLY when sync_completed==true && 0 fences!
            []() -> bool { throw std::runtime_error("atomic swap failed"); });
        check(r_throw_pub.status == RestoreStatus::PublishFailedRolledBack &&
                  coord.current_state().session_epoch == ep0 && coord.current_state().active_snapshot_id == 1u &&
                  coord.charged_staging_bytes() == 0u,
              "#588 bv-publish: throwing commit_publish_fn rolls back metadata cleanly (and sync_completed allows null wait)");

        const auto r_false_pub = coord.execute_restore(
            plan, blob.data(), blob.size(), crcs, ep0, 2u, 256u,
            [&](const CoalescedBatch&, const uint8_t*, ScatterProgressSink& p) -> uint64_t {
                p.mark_sync_completed();
                return 0u;
            },
            nullptr,
            []() -> bool { return false; });
        check(r_false_pub.status == RestoreStatus::PublishFailedRolledBack &&
                  coord.current_state().session_epoch == ep0 && coord.current_state().active_snapshot_id == 1u,
              "#588 bv-publish: false-returning commit_publish_fn rolls back metadata cleanly");
    }

    // ---- Wave BV Hole (a): Blank wait_cb with recorded async fence MUST fail closed & quarantine! ----
    //      AND blank wait_cb in try_reclaim_quarantined MUST refuse freeing!
    {
        bool published = false;
        const auto r_blank_wait = coord.execute_restore(
            plan, blob.data(), blob.size(), crcs, ep0, 2u, 256u,
            [&](const CoalescedBatch&, const uint8_t*, ScatterProgressSink& prog) -> uint64_t {
                prog.record_submitted_fence(612u);
                return 612u;
            },
            /*wait_fence_fn=*/nullptr,
            [&]() { published = true; return true; });
        check(r_blank_wait.status == RestoreStatus::DmaFailedFenceQuarantined && !published &&
                  coord.quarantined_count() == 1u && coord.charged_staging_bytes() == kCap16M,
              "#588 bv-wait: blank wait_cb with recorded fence 612 fails closed & quarantines stage!");

        int free_calls = 0;
        const size_t rec_blank = coord.try_reclaim_quarantined(
            /*wait_fn=*/nullptr,
            [&](uint64_t, uint64_t) { ++free_calls; });
        check(rec_blank == 0u && free_calls == 0 && coord.quarantined_count() == 1u &&
                  coord.charged_staging_bytes() == kCap16M,
              "#588 bv-wait: blank wait_cb in try_reclaim_quarantined refuses freeing quarantined stage!");

        // Providing real wait_cb drains fence 612 and frees cleanly!
        uint64_t waited = 0;
        check(coord.try_reclaim_quarantined(
                  [&](uint64_t f) { if (f == 612u) waited = f; },
                  [&](uint64_t, uint64_t) { ++free_calls; }) == 1u &&
                  waited == 612u && free_calls == 1 && coord.charged_staging_bytes() == 0u,
              "#588 bv-wait: non-null wait_cb drains fence 612 and releases staging budget");
    }

    // ---- Hole (a): Partial-submit throw inside scatter_cb! ----
    {
        bool published = false;
        const auto r_partial = coord.execute_restore(
            plan, blob.data(), blob.size(), crcs, ep0, 2u, 256u,
            [&](const CoalescedBatch& b, const uint8_t* sp, ScatterProgressSink& prog) -> uint64_t {
                std::memcpy(b.subslices[0].dst_primary, sp + b.subslices[0].stage_offset,
                            static_cast<size_t>(b.subslices[0].bytes));
                prog.record_submitted_fence(777u);
                throw std::runtime_error("slice 2 scatter failed after slice 1 submitted!");
            },
            [](uint64_t) {},
            [&]() { published = true; std::memcpy(live_dest.data(), shadow_dest.data(), kPayload); return true; });

        check(r_partial.status == RestoreStatus::DmaFailedFenceQuarantined &&
                  r_partial.quarantined_fences == 1u && !published,
              "#588 hole-a: partial-submit throw quarantined stage fail-closed and did NOT publish");
        check(coord.quarantined_count() == 1u && coord.quarantined_stage_bytes() == kCap16M &&
                  coord.charged_staging_bytes() == kCap16M,
              "#588 hole-a/b: 16 MiB quarantined stage immediately charged against 16 MiB cap!");
        bool live_intact = true;
        for (uint8_t b : live_dest) if (b != 0xA5u) live_intact = false;
        check(live_intact, "#588 hole-a/c: live destination 0xA5 sentinel 100% untouched on partial-submit throw");
    }

    // ---- Hole (b1): Sequential 16 MiB quarantined + 16 MiB new vs 16 MiB cap MUST REFUSE! ----
    {
        const auto r_seq_over = coord.execute_restore(
            plan, blob.data(), blob.size(), crcs, ep0, 3u, 512u,
            [](const CoalescedBatch&, const uint8_t*, ScatterProgressSink&) -> uint64_t { return 1u; },
            [](uint64_t) {},
            []() { return true; });
        check(r_seq_over.status == RestoreStatus::StagingBudgetExhausted,
              "#588 hole-b: sequential 16 MiB quarantined + 16 MiB new vs 16 MiB cap refused fail-closed!");
    }

    // Reclaim MUST prove BOTH wait_cb(777) AND free_cb succeed before releasing 16 MiB budget!
    {
        uint64_t waited_fid = 0;
        check(coord.try_reclaim_quarantined(
                  [&](uint64_t f) { if (f == 777u) waited_fid = f; throw std::runtime_error("fence 777 still busy"); },
                  [](uint64_t, uint64_t) {}) == 0u &&
                  coord.charged_staging_bytes() == kCap16M && waited_fid == 777u,
              "#588 hole-a/b: reclaim waited on exact partial-submit fence 777 and kept budget charged on wait fail");

        check(coord.try_reclaim_quarantined(
                  [](uint64_t) {},
                  [](uint64_t, uint64_t) { throw std::runtime_error("free failed"); }) == 0u &&
                  coord.pending_failed_free_bytes() == kCap16M && coord.charged_staging_bytes() == kCap16M,
              "#588 hole-b: failed free keeps 16 MiB charged in pending_failed_free_bytes");
        check(coord.execute_restore(
                  plan, blob.data(), blob.size(), crcs, ep0, 3u, 512u,
                  [](const CoalescedBatch&, const uint8_t*, ScatterProgressSink&) -> uint64_t { return 1u; },
                  [](uint64_t) {},
                  []() { return true; }).status == RestoreStatus::StagingBudgetExhausted,
              "#588 hole-b: budget stays blocked while failed-free bytes pending");

        check(coord.try_reclaim_quarantined([](uint64_t) {}, [](uint64_t, uint64_t) {}) == 1u &&
                  coord.charged_staging_bytes() == 0u && coord.pending_failed_free_bytes() == 0u &&
                  coord.quarantined_count() == 0u,
              "#588 hole-b: budget released ONLY after proven wait + free!");
    }

    // ---- Hole (b2): Concurrent 16 MiB + 16 MiB vs 16 MiB cap MUST REFUSE the 2nd restore! ----
    {
        std::mutex m;
        std::condition_variable cv;
        bool first_in_scatter = false;
        bool release_first = false;
        RestoreStatus second_status = RestoreStatus::Committed;

        std::thread t1([&] {
            (void)coord.execute_restore(
                plan, blob.data(), blob.size(), crcs, ep0, 10u, 100u,
                [&](const CoalescedBatch&, const uint8_t*, ScatterProgressSink& prog) -> uint64_t {
                    {
                        std::lock_guard<std::mutex> lk(m);
                        first_in_scatter = true;
                    }
                    cv.notify_one();
                    std::unique_lock<std::mutex> lk(m);
                    cv.wait(lk, [&] { return release_first; });
                    prog.record_submitted_fence(901u);
                    return 901u;
                },
                [](uint64_t) {},
                []() { return true; });
        });

        {
            std::unique_lock<std::mutex> lk(m);
            cv.wait(lk, [&] { return first_in_scatter; });
        }
        check(coord.active_staged_bytes() == kCap16M && coord.charged_staging_bytes() == kCap16M,
              "#588 hole-b: first active restore charges 16 MiB immediately");
        second_status = coord.execute_restore(
            plan, blob.data(), blob.size(), crcs, ep0, 11u, 110u,
            [](const CoalescedBatch&, const uint8_t*, ScatterProgressSink&) -> uint64_t { return 1u; },
            [](uint64_t) {},
            []() { return true; }).status;
        {
            std::lock_guard<std::mutex> lk(m);
            release_first = true;
        }
        cv.notify_one();
        t1.join();
        check(second_status == RestoreStatus::StagingBudgetExhausted && coord.charged_staging_bytes() == 0u,
              "#588 hole-b: concurrent 16 MiB + 16 MiB vs 16 MiB cap refused fail-closed with 0 leaked bytes!");
    }

    // ---- Hole (c): Final-wait cancel & LiveReadLease live destination byte sentinel! ----
    {
        const uint64_t ep_c = coord.current_state().session_epoch;
        const uint32_t snap_before = coord.current_state().active_snapshot_id;
        std::atomic<bool> cancel{false};
        bool published = false;

        const auto r_final_cancel = coord.execute_restore(
            plan, blob.data(), blob.size(), crcs, ep_c, 88u, 888u,
            [&](const CoalescedBatch& b, const uint8_t* sp, ScatterProgressSink& prog) -> uint64_t {
                for (const auto& sub : b.subslices) {
                    std::memcpy(sub.dst_primary, sp + sub.stage_offset, static_cast<size_t>(sub.bytes));
                }
                prog.record_submitted_fence(444u);
                return 444u;
            },
            [&](uint64_t) { cancel.store(true, std::memory_order_release); },
            [&]() { published = true; std::memcpy(live_dest.data(), shadow_dest.data(), kPayload); return true; },
            &cancel, 1u);

        check(r_final_cancel.status == RestoreStatus::CancelledRolledBack && !published &&
                  coord.current_state().session_epoch == ep_c &&
                  coord.current_state().active_snapshot_id == snap_before,
              "#588 hole-c: cancel during final wait_cb aborts BEFORE commit (never commits cancelled restore!)");
        bool live_intact = true;
        for (uint8_t b : live_dest) if (b != 0xA5u) live_intact = false;
        check(live_intact, "#588 hole-c: live destination 0xA5 sentinel 100% untouched on final-wait cancel!");

        {
            auto live_lease = coord.acquire_live_read_lease();
            check(live_lease.valid(), "#588 hole-c: acquired LiveReadLease on live destination");
            const auto r_busy = coord.execute_restore(
                plan, blob.data(), blob.size(), crcs, ep_c, 89u, 899u,
                [&](const CoalescedBatch& b, const uint8_t* sp, ScatterProgressSink& prog) -> uint64_t {
                    for (const auto& sub : b.subslices) {
                        std::memcpy(sub.dst_primary, sp + sub.stage_offset, static_cast<size_t>(sub.bytes));
                    }
                    prog.record_submitted_fence(445u);
                    return 445u;
                },
                [](uint64_t) {},
                [&]() { published = true; std::memcpy(live_dest.data(), shadow_dest.data(), kPayload); return true; },
                nullptr, 1u);
            check(r_busy.status == RestoreStatus::LiveDestinationBusy && !published,
                  "#588 hole-c: active LiveReadLease blocks commit-publish fail-closed");
            live_intact = true;
            for (uint8_t b : live_dest) if (b != 0xA5u) live_intact = false;
            check(live_intact, "#588 hole-c: live destination 0xA5 sentinel untouched while reader holds lease");
        }

        const auto r_ok = coord.execute_restore(
            plan, blob.data(), blob.size(), crcs, ep_c, 90u, 900u,
            [&](const CoalescedBatch& b, const uint8_t* sp, ScatterProgressSink& prog) -> uint64_t {
                for (const auto& sub : b.subslices) {
                    std::memcpy(sub.dst_primary, sp + sub.stage_offset, static_cast<size_t>(sub.bytes));
                }
                prog.record_submitted_fence(446u);
                return 446u;
            },
            [](uint64_t) {},
            [&]() { published = true; std::memcpy(live_dest.data(), shadow_dest.data(), kPayload); return true; },
            nullptr, 1u);
        check(r_ok.status == RestoreStatus::Committed && published &&
                  std::memcmp(live_dest.data(), blob.data(), kPayload) == 0,
              "#588 hole-c: clean restore atomically publishes shadow -> live once uncancelled & unleased!");
    }
}

void test_concurrent_tsan() {
    using namespace b70::snapshot_restore;
    std::vector<uint8_t> blob(8192, 0x33u);
    CoalescedRestoreCoordinator coord(16384);
    std::atomic<int> committed{0}, stale{0}, oom{0}, qfail{0};
    std::vector<std::thread> threads;
    for (int t = 0; t < 4; ++t) {
        threads.emplace_back([&, t] {
            std::vector<uint8_t> shadow(8192, 0);
            const auto plan = build_coalesced_restore_plan(
                {RestoreSlice{0, 0, 0, shadow.data(), nullptr, 8192}}, blob.size(), 2048);
            const auto crcs = compute_batch_crc32c(plan, blob.data(), blob.size(), 2u);
            for (int i = 0; i < 15; ++i) {
                const uint64_t ep = coord.current_state().session_epoch;
                const bool inject_fail = ((t + i) % 13 == 0);
                const auto res = coord.execute_restore(
                    plan, blob.data(), blob.size(), crcs, ep, static_cast<uint32_t>(t * 100 + i), 512u,
                    [&](const CoalescedBatch& b, const uint8_t* sp, ScatterProgressSink& prog) -> uint64_t {
                        for (const auto& s : b.subslices)
                            std::memcpy(s.dst_primary, sp + s.stage_offset, static_cast<size_t>(s.bytes));
                        prog.record_submitted_fence(static_cast<uint64_t>(t * 1000 + i + 1));
                        if (inject_fail) throw std::runtime_error("concurrent partial fail");
                        return static_cast<uint64_t>(t * 1000 + i + 1);
                    },
                    [](uint64_t) {},
                    []() { return true; },
                    nullptr, 2u);
                if (res.status == RestoreStatus::Committed) committed.fetch_add(1, std::memory_order_relaxed);
                else if (res.status == RestoreStatus::StaleSessionEpoch) stale.fetch_add(1, std::memory_order_relaxed);
                else if (res.status == RestoreStatus::StagingBudgetExhausted) oom.fetch_add(1, std::memory_order_relaxed);
                else if (res.status == RestoreStatus::DmaFailedFenceQuarantined) {
                    qfail.fetch_add(1, std::memory_order_relaxed);
                    coord.try_reclaim_quarantined([](uint64_t) {}, [](uint64_t, uint64_t) {});
                }
            }
        });
    }
    for (auto& th : threads) th.join();
    coord.try_reclaim_quarantined([](uint64_t) {}, [](uint64_t, uint64_t) {});
    check(committed.load() > 0 && (committed.load() + stale.load() + oom.load() + qfail.load()) == 60 &&
              coord.charged_staging_bytes() == 0u && coord.quarantined_count() == 0u,
          "#588 tsan-concurrent: 4-thread racing restores & private quarantine tickets cleanly settle with 0 leaked bytes");
}

} // namespace

int main() {
    try {
        test_env_and_plan_bounds();
        test_coalesced_muse_like_restore_parity_and_crc_rollback();
        test_wave_bt_and_bv_fail_closed_holes();
        test_concurrent_tsan();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "UNEXPECTED EXCEPTION: %s\n", e.what());
        ++g_failures;
    }
    if (g_failures == 0) {
        std::printf("CPU_COALESCED_SNAPSHOT_RESTORE_588 PASS checks=%d failures=%d\n", g_checks, g_failures);
        return 0;
    }
    std::printf("CPU_COALESCED_SNAPSHOT_RESTORE_588 FAIL checks=%d failures=%d\n", g_checks, g_failures);
    return 1;
}
