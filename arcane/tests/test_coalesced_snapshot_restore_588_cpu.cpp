// Host-only CPU test & Stage 1 screen for runtime/coalesced_snapshot_restore.hpp (issue #588).
// Verifies bounded coalesced staging cap, multi-rank H2D submission reduction, exact byte &
// mirrored-twin parity, parallel CRC32C zero-loss rollback, partial-DMA fence quarantine,
// pending failed-free byte charging, session_epoch ABA guards, and 4-thread TSan concurrency.
//
// Build: g++ / clang++ -O2 -std=c++20 -Wall -Wextra -Werror -pthread -fsanitize=address,undefined
//        -Iarcane/include -Iarcane/include/runtime arcane/tests/test_coalesced_snapshot_restore_588_cpu.cpp
#include "runtime/coalesced_snapshot_restore.hpp"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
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

    // Out-of-bounds slice must fail closed!
    uint8_t dummy[8]{};
    bool threw = false;
    try {
        (void)build_coalesced_restore_plan({RestoreSlice{0, 0, 100, dummy, nullptr, 16}}, 64, 1024);
    } catch (const std::out_of_range&) { threw = true; }
    check(threw, "#588 plan: OOB slice rejected");

    threw = false;
    try {
        (void)build_coalesced_restore_plan({RestoreSlice{0, 0, 0, nullptr, nullptr, 16}}, 64, 1024);
    } catch (const std::invalid_argument&) { threw = true; }
    check(threw, "#588 plan: null dst_primary rejected");
}

void test_coalesced_muse_like_restore_parity_and_crc_rollback() {
    using namespace b70::snapshot_restore;
    // Simulate a Muse-like 2-rank TP2 snapshot: 52 layers per rank (13 global + 39 mirrored SWA with twin),
    // K + V per layer = 104 slices/rank (182 naive H2D copies/rank -> 364 total naive H2D submissions!).
    constexpr uint32_t kRanks = 2;
    constexpr uint32_t kLayers = 52;
    constexpr uint64_t kGlobalSliceBytes = 4096; // scaled for fast ASan+TSan execution
    constexpr uint64_t kSwaSliceBytes = 1024;
    constexpr uint64_t kStageCap = 65536; // 64 KiB bounded staging cap

    std::vector<uint8_t> blob;
    std::vector<std::vector<uint8_t>> dst_primary_bufs;
    std::vector<std::vector<uint8_t>> dst_twin_bufs;
    std::vector<RestoreSlice> slices;

    uint64_t cur_off = 0;
    for (uint32_t r = 0; r < kRanks; ++r) {
        for (uint32_t l = 0; l < kLayers; ++l) {
            const bool is_swa = (l % 4 != 3); // 39 SWA, 13 global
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
    std::printf("=== #588 Coalesced Snapshot Restore Plan (Muse 52L TP2 scaled) ===\n");
    std::printf("  naive_h2d=%llu -> coalesced_h2d=%llu (%.1fx fewer H2D calls) | payload=%llu B | cap=%llu B\n",
                static_cast<unsigned long long>(plan.naive_h2d_submissions),
                static_cast<unsigned long long>(plan.coalesced_h2d_submissions),
                static_cast<double>(plan.naive_h2d_submissions) / static_cast<double>(plan.coalesced_h2d_submissions),
                static_cast<unsigned long long>(plan.total_payload_bytes),
                static_cast<unsigned long long>(plan.stage_cap_bytes));
    check(plan.naive_h2d_submissions == 364u, "#588 plan: exact 364 naive H2D submissions (182/rank)");
    check(plan.coalesced_h2d_submissions <= 12u, "#588 plan: collapsed to <=12 bounded coalesced batches");
    for (const auto& b : plan.batches) {
        check(b.total_bytes <= kStageCap && b.total_bytes > 0u, "#588 plan: every batch strictly <= stage_cap_bytes");
    }

    // Parallel CRC32C MUST match single-threaded CRC32C identically!
    const auto crc_serial = compute_batch_crc32c(plan, blob.data(), blob.size(), 1u);
    const auto crc_par = compute_batch_crc32c(plan, blob.data(), blob.size(), 4u);
    check(crc_serial == crc_par && !crc_par.empty(), "#588 crc: parallel 4-thread CRC32C matches serial bit-for-bit");

    CoalescedRestoreCoordinator coord(/*max_staging_bytes=*/2u * kStageCap);
    const uint64_t ep0 = coord.begin_new_session_epoch(/*snapshot_id=*/10u, /*prefix_tokens=*/1024u);

    // 1. CRC mismatch (single flipped bit in snapshot blob) -> ZERO-LOSS ROLLBACK, 0 H2D calls issued!
    {
        auto bad_blob = blob;
        bad_blob[bad_blob.size() / 2] ^= 0x01u;
        int scatter_calls = 0;
        const auto res = coord.execute_restore(
            plan, bad_blob.data(), bad_blob.size(), crc_par, ep0, 20u, 8192u,
            [&](const CoalescedBatch&, const uint8_t*) -> uint64_t { ++scatter_calls; return 1u; },
            [](uint64_t) {});
        check(res.status == RestoreStatus::CrcMismatchRolledBack && scatter_calls == 0,
              "#588 crc-rollback: 1-bit corruption aborted BEFORE any GPU H2D write!");
        const auto st = coord.current_state();
        check(st.session_epoch == ep0 && st.active_snapshot_id == 10u && st.active_prefix_tokens == 1024u,
              "#588 crc-rollback: prior live session metadata untouched");
    }

    // 2. Clean coalesced restore -> bit-exact parity on EVERY primary AND mirrored twin slice!
    {
        uint64_t next_fence = 100;
        const auto res = coord.execute_restore(
            plan, blob.data(), blob.size(), crc_par, ep0, 20u, 8192u,
            [&](const CoalescedBatch& b, const uint8_t* stage_ptr) -> uint64_t {
                for (const auto& sub : b.subslices) {
                    std::memcpy(sub.dst_primary, stage_ptr + sub.stage_offset, static_cast<size_t>(sub.bytes));
                    if (sub.dst_twin) {
                        std::memcpy(sub.dst_twin, stage_ptr + sub.stage_offset, static_cast<size_t>(sub.bytes));
                    }
                }
                return ++next_fence;
            },
            [](uint64_t) {});
        check(res.status == RestoreStatus::Committed && res.batches_transferred == plan.batches.size() &&
                  res.bytes_transferred == plan.total_payload_bytes,
              "#588 restore: coalesced restore committed all batches and bytes");
        const auto st = coord.current_state();
        check(st.session_epoch == ep0 + 1u && st.active_snapshot_id == 20u && st.active_prefix_tokens == 8192u,
              "#588 restore: session metadata atomically advanced");

        // Verify byte-for-byte identity of EVERY primary and twin destination buffer against source blob!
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

void test_partial_dma_quarantine_failed_free_budget_and_aba() {
    using namespace b70::snapshot_restore;
    constexpr uint64_t kCap = 4096;
    std::vector<uint8_t> blob(16384, 0x5Au);
    std::vector<uint8_t> dst(16384, 0x00u);
    const auto plan = build_coalesced_restore_plan({RestoreSlice{0, 0, 0, dst.data(), nullptr, 16384}}, blob.size(), kCap);
    const auto crcs = compute_batch_crc32c(plan, blob.data(), blob.size(), 2u);

    // Staging budget = exactly 1 * kCap (4096 B) so a quarantined failed-free staging buffer MUST block new restores!
    CoalescedRestoreCoordinator coord(kCap, 4);
    const uint64_t ep = coord.begin_new_session_epoch(1u, 128u);

    // 1. DMA wait fails on batch 2 -> quarantines stage buffer with nonzero fence!
    int batch_seen = 0;
    const auto r_fail = coord.execute_restore(
        plan, blob.data(), blob.size(), crcs, ep, 2u, 256u,
        [&](const CoalescedBatch&, const uint8_t*) -> uint64_t { return static_cast<uint64_t>(++batch_seen); },
        [&](uint64_t fid) { if (fid == 2u) throw std::runtime_error("H2D fence lost"); });
    check(r_fail.status == RestoreStatus::DmaFailedFenceQuarantined && r_fail.quarantined_fences == 1u,
          "#588 dma-quarantine: failed batch fence quarantined staging buffer");
    check(coord.quarantined_count() == 1u && coord.current_state().active_snapshot_id == 1u,
          "#588 dma-quarantine: session rolled back and 1 buffer held in quarantine");

    // 2. Reclaim with failing free_fn charges pending_failed_free_bytes == kCap -> blocks next restore fail-closed!
    check(coord.try_reclaim_quarantined([](uint64_t) {}, [](uint64_t, uint64_t) { throw std::runtime_error("free err"); }) == 0u,
          "#588 failed-free: stays quarantined on free failure");
    check(coord.pending_failed_free_bytes() == kCap, "#588 failed-free: charged kCap against staging budget");
    const auto r_oom = coord.execute_restore(
        plan, blob.data(), blob.size(), crcs, ep, 2u, 256u,
        [](const CoalescedBatch&, const uint8_t*) -> uint64_t { return 1u; },
        [](uint64_t) {});
    check(r_oom.status == RestoreStatus::StagingBudgetExhausted,
          "#588 failed-free: StagingBudgetExhausted refuses overcommit while failed-free bytes pending");

    // 3. Retry reclaim succeeds -> frees buffer, clears pending bytes!
    check(coord.try_reclaim_quarantined([](uint64_t) {}, [](uint64_t, uint64_t) {}) == 1u &&
              coord.pending_failed_free_bytes() == 0u && coord.quarantined_count() == 0u,
          "#588 failed-free: retry reclaimed buffer and restored staging budget");

    // 4. Mid-restore session_epoch supersession (ABA guard!) -> StaleSessionEpoch, NEVER overwrites newer session!
    const uint64_t ep_stale = coord.current_state().session_epoch;
    int seen2 = 0;
    const auto r_aba = coord.execute_restore(
        plan, blob.data(), blob.size(), crcs, ep_stale, 99u, 9999u,
        [&](const CoalescedBatch&, const uint8_t*) -> uint64_t {
            if (++seen2 == 1) {
                // Concurrent session switch advances epoch while batch 1 is in flight!
                coord.begin_new_session_epoch(77u, 777u);
            }
            return static_cast<uint64_t>(seen2);
        },
        [](uint64_t) {});
    check(r_aba.status == RestoreStatus::StaleSessionEpoch &&
              coord.current_state().active_snapshot_id == 77u &&
              coord.current_state().active_prefix_tokens == 777u,
          "#588 aba: superseded restore rejected fail-closed and never overwrote newer session 77");

    // 5. Cancellation flag mid-restore while fence wait fails -> CancelledFenceQuarantined!
    const uint64_t ep_c = coord.current_state().session_epoch;
    std::atomic<bool> cancel{false};
    const auto r_can = coord.execute_restore(
        plan, blob.data(), blob.size(), crcs, ep_c, 88u, 888u,
        [&](const CoalescedBatch&, const uint8_t*) -> uint64_t {
            cancel.store(true, std::memory_order_release);
            return 555u;
        },
        [](uint64_t) { throw std::runtime_error("cancelled fence wait failed"); },
        &cancel);
    check(r_can.status == RestoreStatus::CancelledFenceQuarantined && coord.quarantined_count() == 1u,
          "#588 cancel: cancelled restore with unknown fence quarantines stage buffer");
    check(coord.try_reclaim_quarantined([](uint64_t) {}, [](uint64_t, uint64_t) {}) == 1u,
          "#588 cancel: reclaimed cleanly once fence drained");
}

void test_concurrent_tsan() {
    using namespace b70::snapshot_restore;
    std::vector<uint8_t> blob(8192, 0x33u);
    CoalescedRestoreCoordinator coord(16384, 16);
    std::atomic<int> committed{0}, stale{0};
    std::vector<std::thread> threads;
    for (int t = 0; t < 4; ++t) {
        threads.emplace_back([&, t] {
            std::vector<uint8_t> dst(8192, 0);
            const auto plan = build_coalesced_restore_plan({RestoreSlice{0, 0, 0, dst.data(), nullptr, 8192}}, blob.size(), 2048);
            const auto crcs = compute_batch_crc32c(plan, blob.data(), blob.size(), 2u);
            for (int i = 0; i < 15; ++i) {
                const uint64_t ep = coord.current_state().session_epoch;
                const auto res = coord.execute_restore(
                    plan, blob.data(), blob.size(), crcs, ep, static_cast<uint32_t>(t * 100 + i), 512u,
                    [](const CoalescedBatch& b, const uint8_t* sp) -> uint64_t {
                        for (const auto& s : b.subslices)
                            std::memcpy(s.dst_primary, sp + s.stage_offset, static_cast<size_t>(s.bytes));
                        return 1u;
                    },
                    [](uint64_t) {}, nullptr, 2u);
                if (res.status == RestoreStatus::Committed) committed.fetch_add(1, std::memory_order_relaxed);
                else if (res.status == RestoreStatus::StaleSessionEpoch) stale.fetch_add(1, std::memory_order_relaxed);
            }
        });
    }
    for (auto& th : threads) th.join();
    check(committed.load() > 0 && (committed.load() + stale.load()) == 60,
          "#588 tsan-concurrent: 4-thread racing restores cleanly commit or fail-closed StaleSessionEpoch");
}

} // namespace

int main() {
    try {
        test_env_and_plan_bounds();
        test_coalesced_muse_like_restore_parity_and_crc_rollback();
        test_partial_dma_quarantine_failed_free_budget_and_aba();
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
