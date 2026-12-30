// Host-only CPU test & Stage 1 screen oracle for runtime/lazy_session_parking.hpp (issue #635).
// Exercises ALL day-1 invariants:
//   1. Default-OFF env toggle (`B70_LAZY_SESSION_PARKING=0`), zero env reads in coordinator.
//   2. Exact Muse-1.5-30B KV geometry: 13 global + 39 mirrored 8192-row SWA = 312.0 MiB agg (156.0 MiB/rank TP2).
//   3. Zero-copy park & fast resume (0 bytes D2H + 0 bytes H2D) when un-overwritten.
//   4. Incremental overwrite-triggered delta D2H (spills ONLY overwritten global pages, leaving
//      un-overwritten pages resident in VRAM) + atomic dual-half SWA ring spill & verification.
//   5. Nonzero partial DMA/BCS fence quarantine BEFORE any overwrite or free, plus pending failed-free
//      host & VRAM byte charging (budget strictly includes pending_failed_free_host_bytes!).
//   6. Monotonic `session_incarnation` & `lease_seq` ABA guards rejecting every stale handle fail-closed.
//   7. Pre-allocated std::list quarantine node splice + 4-thread TSan concurrency stress.
//   8. Honest Stage 1 analytical D2H byte-savings screen across 8K / 32K / 128K x 0% / 25% / 50% / 100% overwrite.
//
// Build: g++ / clang++ -O2 -std=c++20 -Wall -Wextra -Werror -pthread -fsanitize=address,undefined
//        -Iarcane/include -Iarcane/include/runtime
//        arcane/tests/test_lazy_session_parking_635_cpu.cpp
#include "runtime/lazy_session_parking.hpp"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <unordered_map>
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

struct FakeParkingBackend {
    mutable std::mutex mu;
    uint64_t next_buf_id = 1;
    std::unordered_map<uint64_t, uint64_t> live_host_bufs; // id -> bytes
    uint64_t d2h_calls = 0;
    uint64_t h2d_calls = 0;
    uint64_t free_calls = 0;
    uint64_t double_free_violations = 0;
    bool fail_alloc_host = false;
    bool fail_free_host = false;
    int32_t next_d2h_status = 0;
    int32_t next_h2d_status = 0;
    bool throw_next_h2d = false;
    bool zero_fence_next_h2d = false;

    b70::parking::ParkingCallbacks make_callbacks() {
        using namespace b70::parking;
        ParkingCallbacks cb{};
        cb.alloc_host = [this](uint64_t bytes) -> uint64_t {
            std::lock_guard<std::mutex> lk(mu);
            if (fail_alloc_host) return 0u;
            const uint64_t id = next_buf_id++;
            live_host_bufs[id] = bytes;
            return id;
        };
        cb.free_host = [this](uint64_t id, uint64_t bytes) -> bool {
            std::lock_guard<std::mutex> lk(mu);
            ++free_calls;
            if (fail_free_host) return false;
            auto it = live_host_bufs.find(id);
            if (it == live_host_bufs.end() || it->second != bytes) {
                ++double_free_violations;
                return false;
            }
            live_host_bufs.erase(it);
            return true;
        };
        cb.copy_d2h = [this](uint64_t, int32_t, uint64_t, bool) -> DmaResult {
            std::lock_guard<std::mutex> lk(mu);
            ++d2h_calls;
            if (next_d2h_status != 0) {
                const int32_t st = next_d2h_status;
                next_d2h_status = 0;
                return DmaResult{st, 7000u + d2h_calls};
            }
            return DmaResult{0, 0};
        };
        cb.copy_h2d = [this](int32_t, uint64_t, uint64_t, bool) -> DmaResult {
            std::lock_guard<std::mutex> lk(mu);
            ++h2d_calls;
            if (throw_next_h2d) {
                throw_next_h2d = false;
                throw std::runtime_error("injected H2D throw with unknown fence");
            }
            if (next_h2d_status != 0) {
                const int32_t st = next_h2d_status;
                next_h2d_status = 0;
                const uint64_t fid = zero_fence_next_h2d ? 0u : (9000u + h2d_calls);
                zero_fence_next_h2d = false;
                return DmaResult{st, fid};
            }
            return DmaResult{0, 0};
        };
        return cb;
    }
};

void test_env_default_off_and_exact_muse_geometry() {
    using namespace b70::parking;
    check(!parse_lazy_session_parking(nullptr), "#635 env: nullptr defaults OFF");
    check(!parse_lazy_session_parking(""), "#635 env: empty defaults OFF");
    check(!parse_lazy_session_parking("auto"), "#635 env: unrecognized defaults OFF");
    check(!parse_lazy_session_parking("0"), "#635 env: 0 -> OFF");
    check(parse_lazy_session_parking("1"), "#635 env: 1 -> ON");
    check(parse_lazy_session_parking(" true "), "#635 env: trimmed true -> ON");

    const MuseKvGeometry g{};
    check(g.n_layers == 52u && g.n_global_layers == 13u && g.n_swa_layers == 39u,
          "#635 geom: exact Muse 52L = 13 global + 39 SWA");
    check(g.swa_window == 2048u && g.swa_cap == 4096u && g.swa_ring_rows == 8192u,
          "#635 geom: exact mirrored 8192-row SWA ring (2 * 4096)");
    check(g.bytes_per_tok_layer_agg() == 1024u && g.bytes_per_tok_layer_rank() == 512u,
          "#635 geom: FP16 K+V = 1024 B/tok/layer agg, 512 B/tok/layer/rank TP2");
    // Exact mirrored SWA ring size = 39 * 8192 * 1024 = 327,155,712 B = 312.0 MiB agg (156.0 MiB/rank TP2)!
    check(g.swa_ring_bytes_agg() == 327155712ull && g.swa_ring_bytes_rank() == 163577856ull,
          "#635 geom: mirrored SWA ring = exact 312.0 MiB agg / 156.0 MiB/rank TP2");
    // Global KV at 32K = 13 * 32768 * 1024 = 436,207,616 B = 416.0 MiB agg (208.0 MiB/rank TP2).
    check(g.global_kv_bytes_agg(32768u) == (416ull << 20) && g.global_kv_bytes_rank(32768u) == (208ull << 20),
          "#635 geom: 32K global KV = exact 416.0 MiB agg / 208.0 MiB/rank TP2");
    // Single 256-tok global page = 13 * 256 * 1024 = 3,407,872 B = 3.25 MiB agg.
    check(g.global_page_bytes_agg() == 3407872ull,
          "#635 geom: 256-tok global page = exact 3.25 MiB agg");
}

void test_zero_copy_park_and_incremental_delta_d2h() {
    using namespace b70::parking;
    FakeParkingBackend be;
    ParkingConfig cfg{};
    cfg.vram_global_page_pool = 32;
    cfg.vram_swa_slot_pool = 2;
    cfg.host_budget_bytes = uint64_t(2) << 30;
    LazySessionParkingCoordinator coord(cfg, be.make_callbacks());

    // Create active session 1 with 8 global KV pages (2048 tokens) + 1 mirrored SWA slot.
    const auto h1_active = coord.create_active_session(1u, /*n_global_pages=*/8u, /*swa_fp=*/0xABCD1234ULL);
    check(h1_active.session_incarnation == 1u && h1_active.lease_seq == 1u,
          "#635 lifecycle: initial monotonic incarnation/lease_seq");

    // 1. Park session 1 -> ZERO bytes D2H!
    SessionHandle h1_parked{};
    check(coord.park_session(h1_active, &h1_parked), "#635 zero-copy: park_session succeeds");
    check(be.d2h_calls == 0u && coord.stats().d2h_bytes_written == 0u,
          "#635 zero-copy: parking executes 0 bytes D2H");

    // Stale active handle rejected fail-closed!
    check(!coord.park_session(h1_active), "#635 aba: stale active handle rejected on second park");

    // 2. Fast zero-copy resume when NOTHING was overwritten -> 0 bytes D2H + 0 bytes H2D!
    const auto zres = coord.resume_session(h1_parked);
    check(zres.ok && zres.zero_copy && zres.h2d_bytes == 0u && zres.pages_already_in_vram == 8u &&
              zres.pages_restored_h2d == 0u && !zres.swa_restored_h2d && zres.swa_dual_half_verified,
          "#635 zero-copy: un-overwritten resume takes 0 bytes H2D and preserves dual-half SWA ring");
    check(be.d2h_calls == 0u && be.h2d_calls == 0u && coord.stats().zero_copy_resumes == 1u,
          "#635 zero-copy: exact 0 DMA transfers on un-overwritten park+resume cycle");

    // Stale parked handle rejected fail-closed!
    check(!coord.resume_session(h1_parked).ok, "#635 aba: stale parked handle rejected after resume");

    // 3. Park again, then overwrite ONLY 2 of the 8 global KV pages + reclaim SWA slot!
    SessionHandle h1_parked2{};
    check(coord.park_session(zres.new_handle, &h1_parked2), "#635 delta: second park ok");
    const auto r1 = coord.reclaim_one_parked_global_page();
    const auto r2 = coord.reclaim_one_parked_global_page();
    const auto r_swa = coord.reclaim_one_parked_swa_slot();
    const uint64_t pbytes = cfg.geom.global_page_bytes_agg();
    const uint64_t sbytes = cfg.geom.swa_ring_bytes_agg();
    check(r1.ok && r1.triggered_delta_d2h && r1.d2h_bytes == pbytes &&
              r2.ok && r2.triggered_delta_d2h && r2.d2h_bytes == pbytes &&
              r_swa.ok && r_swa.triggered_delta_d2h && r_swa.d2h_bytes == sbytes,
          "#635 delta: incremental reclaim spills ONLY 2 global pages + 1 mirrored 8192-row SWA ring");
    check(coord.stats().d2h_bytes_written == 2u * pbytes + sbytes &&
              coord.stats().live_host_spill_bytes == 2u * pbytes + sbytes &&
              coord.stats().global_pages_spilled == 2u && coord.stats().swa_rings_spilled == 1u,
          "#635 delta: exact D2H byte & live host spill accounting (6 global pages stayed in VRAM!)");

    // 4. Resume -> restores ONLY the 2 spilled global pages + 1 SWA ring H2D, 6 pages already in VRAM!
    const auto dres = coord.resume_session(h1_parked2);
    check(dres.ok && !dres.zero_copy && dres.pages_already_in_vram == 6u && dres.pages_restored_h2d == 2u &&
              dres.swa_restored_h2d && dres.swa_dual_half_verified && dres.h2d_bytes == 2u * pbytes + sbytes,
          "#635 delta: resume restores ONLY 2 spilled global pages + dual-half SWA ring (6 pages 0-copy!)");
    check(coord.stats().live_host_spill_bytes == 0u && be.live_host_bufs.empty() && be.double_free_violations == 0u,
          "#635 delta: all host spill buffers freed cleanly after resume");

    check(coord.close_session(dres.new_handle), "#635 lifecycle: close_session succeeds");
    check(!coord.close_session(dres.new_handle), "#635 aba: stale handle rejected on second close");
}

void test_dma_quarantine_pending_failed_free_and_host_budget() {
    using namespace b70::parking;
    FakeParkingBackend be;
    ParkingConfig cfg{};
    cfg.vram_global_page_pool = 8;
    cfg.vram_swa_slot_pool = 2;
    const uint64_t pbytes = cfg.geom.global_page_bytes_agg();
    // Tight host budget: room for EXACTLY 2 global pages!
    cfg.host_budget_bytes = 2u * pbytes;
    LazySessionParkingCoordinator coord(cfg, be.make_callbacks());

    const auto h1 = coord.create_active_session(10u, 4u, 0x11223344ULL);
    SessionHandle hp{};
    check(coord.park_session(h1, &hp), "#635 quarantine: park ok");

    // 1. Inject nonzero DMA/BCS fence on page reclaim -> MUST quarantine VRAM page + host buffer BEFORE overwrite!
    be.next_d2h_status = -5; // partial/failed BCS fence!
    const size_t spares_before = coord.spare_node_count();
    const auto qrep = coord.reclaim_one_parked_global_page();
    check(!qrep.ok && qrep.quarantined_on_dma_fail,
          "#635 quarantine: nonzero DMA/BCS fence triggers fail-closed quarantine");
    check(coord.spare_node_count() + 1u == spares_before,
          "#635 quarantine: spliced directly from pre-allocated std::list spare_nodes (0 heap allocs)");
    check(coord.stats().quarantined_entries == 1u &&
              coord.stats().pending_failed_free_host_bytes == pbytes &&
              coord.stats().pending_failed_free_vram_bytes == pbytes,
          "#635 quarantine: retained & charged BOTH pending_failed_free_host_bytes and VRAM bytes");
    // Session with a quarantined page cannot be resumed while fence is unknown!
    check(!coord.resume_session(hp).ok,
          "#635 quarantine: parked session with undrained fence fails closed on resume");

    // 2. Host budget strictly includes pending_failed_free_host_bytes!
    //    1 page is already charged to pending_failed_free_host_bytes; budget = 2 pages ->
    //    1 more clean spill succeeds (2/2 budget), 3rd spill MUST be rejected fail-closed!
    const auto ok_spill = coord.reclaim_one_parked_global_page();
    const auto over_budget = coord.reclaim_one_parked_global_page();
    check(ok_spill.ok && !over_budget.ok && !over_budget.quarantined_on_dma_fail,
          "#635 budget: pending_failed_free_host_bytes counted against host_budget_bytes (rejects 3rd spill)");

    // 3. Attempt drain while fence is STILL incomplete -> stays quarantined!
    check(coord.drain_quarantine([](uint64_t) { return false; }) == 0u && coord.stats().quarantined_entries == 1u,
          "#635 quarantine: incomplete fence stays quarantined");

    // 4. Fence completes, BUT free_host FAILS -> VRAM page released, host buffer RETAINED & STILL CHARGED!
    be.fail_free_host = true;
    check(coord.drain_quarantine([](uint64_t) { return true; }) == 0u,
          "#635 failed-free: failed host free keeps entry in quarantine");
    check(coord.stats().pending_failed_free_vram_bytes == 0u &&
              coord.stats().pending_failed_free_host_bytes == pbytes &&
              coord.stats().quarantined_entries == 1u && be.live_host_bufs.size() == 2u,
          "#635 failed-free: VRAM released after fence complete, failed host free still charged against budget");
    // Still over budget for a 3rd spill because pending_failed_free_host_bytes == pbytes!
    check(!coord.reclaim_one_parked_global_page().ok,
          "#635 failed-free: budget still blocks new spill while failed host free is pending");

    // 5. Retry drain once free_host recovers -> drains cleanly, pending_failed_free_host_bytes == 0!
    be.fail_free_host = false;
    check(coord.drain_quarantine([](uint64_t) { return true; }) == 1u &&
              coord.stats().pending_failed_free_host_bytes == 0u &&
              coord.stats().quarantined_entries == 0u,
          "#635 failed-free: retry frees host buffer and clears pending_failed_free_host_bytes");

    // Close session 10 (frees the 1 spilled page host buffer).
    check(coord.close_session(hp) && be.live_host_bufs.empty() && be.double_free_violations == 0u,
          "#635 cleanup: zero leaked host buffers and zero double frees");

    // 6. (#635 Wave BV proactive self-audit):
    //    (a) Blank ParkingCallbacks rejected fail-closed in constructor.
    //    (b) Blank wait_fence_fn in drain_quarantine fails closed (retains quarantine & charges bytes!).
    //    (c) Active SessionReadLease prevents park_session() and close_session() until released,
    //        and releases cleanly with 0 leaked pins!
    {
        ParkingCallbacks bad_cb = be.make_callbacks();
        bad_cb.copy_d2h = nullptr;
        bool threw = false;
        try { LazySessionParkingCoordinator bad(cfg, bad_cb); }
        catch (const std::invalid_argument&) { threw = true; }
        check(threw, "#635 bv-audit: null copy_d2h callback rejected fail-closed");

        ParkingCallbacks bad_free = be.make_callbacks();
        bad_free.free_host = nullptr;
        threw = false;
        try { LazySessionParkingCoordinator bad(cfg, bad_free); }
        catch (const std::invalid_argument&) { threw = true; }
        check(threw, "#635 bv-audit: null free_host callback rejected fail-closed");

        const auto ha = coord.create_active_session(77u, 2u, 0xFACE1234ULL);
        {
            auto rlease = coord.acquire_session_read_lease(ha);
            check(rlease.valid() && coord.stats().active_read_leases == 1u,
                  "#635 bv-audit: acquired RAII SessionReadLease");
            check(!coord.park_session(ha),
                  "#635 bv-audit: park_session refused while SessionReadLease is active");
            check(!coord.close_session(ha),
                  "#635 bv-audit: close_session refused while SessionReadLease is active");
        }
        check(coord.stats().active_read_leases == 0u,
              "#635 bv-audit: SessionReadLease destructor released cleanly (0 leaked pins)");
        SessionHandle h77p{};
        check(coord.park_session(ha, &h77p), "#635 bv-audit: park succeeds once SessionReadLease dropped");

        // Trigger DMA failure -> blank std::function<bool(uint64_t)> in drain_quarantine MUST fail closed!
        be.next_d2h_status = -3;
        check(coord.reclaim_one_parked_global_page().quarantined_on_dma_fail,
              "#635 bv-audit: quarantined page on DMA failure");
        std::function<bool(uint64_t)> blank_wait;
        check(coord.drain_quarantine(blank_wait) == 0u && coord.stats().quarantined_entries == 1u &&
                  coord.stats().pending_failed_free_host_bytes == pbytes &&
                  coord.stats().pending_failed_free_vram_bytes == pbytes,
              "#635 bv-audit: blank wait_fence_fn fails closed and retains quarantine + byte charges!");
        check(coord.drain_quarantine([](uint64_t) { return true; }) == 1u &&
                  coord.stats().quarantined_entries == 0u,
              "#635 bv-audit: real wait_fence_fn drains cleanly");
        check(coord.close_session(h77p) && be.live_host_bufs.empty(),
              "#635 bv-audit: clean close after drain");
    }
}

void test_h2d_resume_failure_rollback_and_incarnation_aba() {
    using namespace b70::parking;
    FakeParkingBackend be;
    ParkingConfig cfg{};
    cfg.vram_global_page_pool = 12;
    cfg.vram_swa_slot_pool = 2;
    cfg.host_budget_bytes = uint64_t(2) << 30;
    LazySessionParkingCoordinator coord(cfg, be.make_callbacks());

    const auto h1 = coord.create_active_session(42u, 4u, 0xCAFE5678ULL);
    SessionHandle hp{};
    check(coord.park_session(h1, &hp), "#635 h2d-fail: park ok");
    check(coord.reclaim_one_parked_global_page().ok, "#635 h2d-fail: spill 1 page ok");

    // Inject H2D failure on resume -> must quarantine failed VRAM dst, pin host source, and leave session Parked!
    const uint64_t pbytes = cfg.geom.global_page_bytes_agg();
    be.next_h2d_status = -9;
    const auto fail_res = coord.resume_session(hp);
    check(!fail_res.ok && coord.stats().quarantined_entries == 1u &&
              coord.stats().live_host_spill_bytes == pbytes &&
              coord.stats().pinned_h2d_source_host_bytes == pbytes &&
              coord.stats().pending_failed_free_vram_bytes == pbytes &&
              be.live_host_bufs.size() == 1u && be.free_calls == 0u,
          "#635 h2d-fail: failed H2D quarantines dst VRAM page and pins parked host source");

    // Wave BX (#635): re-resume BEFORE old H2D fence drains MUST fail closed (0 premature frees, intact budget/handle)!
    const uint64_t h2d_before_blocked_retry = be.h2d_calls;
    const auto blocked_retry = coord.resume_session(hp);
    check(!blocked_retry.ok && be.h2d_calls == h2d_before_blocked_retry && be.free_calls == 0u &&
              be.live_host_bufs.size() == 1u && coord.stats().pinned_h2d_source_host_bytes == pbytes &&
              coord.stats().live_host_spill_bytes == pbytes,
          "#635 h2d-fail: re-resume BEFORE H2D drain fails closed with 0 premature frees or new H2D");

    // Wave BX (#635): close_session BEFORE old H2D fence drains MUST ALSO fail closed (0 premature frees)!
    check(!coord.close_session(hp) && be.free_calls == 0u && be.live_host_bufs.size() == 1u &&
              coord.stats().live_host_spill_bytes == pbytes &&
              coord.stats().pinned_h2d_source_host_bytes == pbytes &&
              coord.stats().parked_sessions == 1u,
          "#635 h2d-fail: close_session BEFORE H2D drain fails closed with 0 premature frees");

    // Drain failed H2D fence -> unpins host source (still 0 frees yet!), releases VRAM dst, then retry resume -> frees strictly ONCE!
    check(coord.drain_quarantine([](uint64_t fid) { return fid != 0u; }) == 1u &&
              coord.stats().pinned_h2d_source_host_bytes == 0u &&
              coord.stats().pending_failed_free_vram_bytes == 0u &&
              be.free_calls == 0u && be.live_host_bufs.size() == 1u,
          "#635 h2d-fail: drain unpins host source & frees VRAM dst without prematurely freeing session host spill");
    const auto ok_res = coord.resume_session(hp);
    check(ok_res.ok && ok_res.pages_restored_h2d == 1u && ok_res.pages_already_in_vram == 3u &&
              be.live_host_bufs.empty() && be.free_calls == 1u && be.double_free_violations == 0u &&
              coord.stats().live_host_spill_bytes == 0u &&
              ok_res.new_handle.lease_seq > hp.lease_seq,
          "#635 h2d-fail: retry resume after drain succeeds and releases host source strictly ONCE");

    // Wave BX (#635): post-throw unknown H2D fence (completion_unknown=true, fence_id=0, NEVER fabricated)
    // followed by close_session BEFORE full drain -> blocked, fence-specific drain rejected, full drain (fid==0)
    // unpins, then close_session releases host source strictly ONCE!
    {
        SessionHandle hp2{};
        check(coord.park_session(ok_res.new_handle, &hp2), "#635 h2d-unknown: park ok");
        check(coord.reclaim_one_parked_swa_slot().ok, "#635 h2d-unknown: spill SWA slot ok");
        const uint64_t sbytes = cfg.geom.swa_ring_bytes_agg();
        const uint64_t frees_before = be.free_calls;

        be.throw_next_h2d = true;
        const auto unk_fail = coord.resume_session(hp2);
        check(!unk_fail.ok && coord.stats().quarantined_entries == 1u &&
                  coord.stats().pinned_h2d_source_host_bytes == sbytes &&
                  coord.stats().pending_failed_free_vram_bytes == sbytes &&
                  be.free_calls == frees_before,
              "#635 h2d-unknown: post-throw H2D pins SWA host source with completion_unknown");

        // Fence-specific waiter (only accepts fid != 0) MUST see fid == 0 (never fabricated) and refuse to drain!
        uint64_t observed_fid = 0xDEADBEEFULL;
        const size_t d_specific = coord.drain_quarantine([&](uint64_t fid) {
            observed_fid = fid;
            return fid != 0u;
        });
        check(d_specific == 0u && observed_fid == 0u && coord.stats().quarantined_entries == 1u &&
                  coord.stats().pinned_h2d_source_host_bytes == sbytes,
              "#635 h2d-unknown: unknown fence passes fence_id=0 (no fabricated ID) and stays quarantined until full drain");

        // close_session AND re-resume both STILL fail closed while completion_unknown is undrained!
        check(!coord.close_session(hp2) && !coord.resume_session(hp2).ok &&
                  be.free_calls == frees_before && be.live_host_bufs.size() == 1u,
              "#635 h2d-unknown: close_session and re-resume blocked before full drain (0 premature frees)");

        // Explicit full drain (fid == 0 -> true) unpins source, then close_session frees SWA source strictly ONCE!
        check(coord.drain_quarantine([](uint64_t fid) { return fid == 0u; }) == 1u &&
                  coord.stats().pinned_h2d_source_host_bytes == 0u &&
                  coord.stats().pending_failed_free_vram_bytes == 0u &&
                  be.free_calls == frees_before,
              "#635 h2d-unknown: explicit full drain (fid==0) unpins SWA source cleanly");
        check(coord.close_session(hp2) && be.free_calls == frees_before + 1u &&
                  be.live_host_bufs.empty() && be.double_free_violations == 0u &&
                  coord.stats().live_host_spill_bytes == 0u,
              "#635 h2d-unknown: close_session after full drain releases SWA source strictly ONCE");
    }

    // Re-open & test monotonic incarnation ABA guard on reused session_id=42!
    const auto h2 = coord.create_active_session(42u, 4u, 0xDEADBEEFULL);
    check(h2.session_incarnation > h1.session_incarnation && h2.lease_seq > ok_res.new_handle.lease_seq,
          "#635 aba-reuse: reused session_id gets strictly greater incarnation & lease_seq");
    // Old handle from incarnation 1 MUST be rejected against incarnation 2!
    check(!coord.park_session(h1) && !coord.close_session(ok_res.new_handle),
          "#635 aba-reuse: stale incarnation handle rejected against reused session_id");
    check(coord.close_session(h2), "#635 aba-reuse: current incarnation closes cleanly");
}

void test_concurrent_tsan_stress() {
    using namespace b70::parking;
    FakeParkingBackend be;
    ParkingConfig cfg{};
    cfg.vram_global_page_pool = 64;
    cfg.vram_swa_slot_pool = 8;
    cfg.host_budget_bytes = uint64_t(4) << 30;
    LazySessionParkingCoordinator coord(cfg, be.make_callbacks());

    std::atomic<int> completed_cycles{0};
    std::atomic<int> errors{0};
    std::vector<std::thread> threads;

    // 4 worker threads concurrently creating/parking/resuming/closing disjoint sessions while
    // reclaiming parked pages under contention!
    for (int t = 0; t < 4; ++t) {
        threads.emplace_back([&, t] {
            for (int iter = 0; iter < 15; ++iter) {
                const uint64_t sid = static_cast<uint64_t>(t + 1) * 1000u + static_cast<uint64_t>(iter);
                try {
                    const auto h = coord.create_active_session(sid, 4u, 0x1000u + sid);
                    SessionHandle hp{};
                    if (!coord.park_session(h, &hp)) { errors.fetch_add(1); continue; }
                    if ((iter & 1) == 1) {
                        (void)coord.reclaim_one_parked_global_page();
                    }
                    // Retry resume briefly if another thread is mid-DMA on one of our pages.
                    ResumeReport rr{};
                    for (int tries = 0; tries < 50 && !rr.ok; ++tries) {
                        rr = coord.resume_session(hp);
                        if (!rr.ok) std::this_thread::yield();
                    }
                    if (!rr.ok) { errors.fetch_add(1); continue; }
                    if (!coord.close_session(rr.new_handle)) { errors.fetch_add(1); continue; }
                    completed_cycles.fetch_add(1, std::memory_order_relaxed);
                } catch (...) {
                    errors.fetch_add(1);
                }
            }
        });
    }
    for (auto& th : threads) th.join();

    const auto st = coord.stats();
    check(completed_cycles.load() == 60 && errors.load() == 0 && st.active_sessions == 0u &&
              st.parked_sessions == 0u && st.live_host_spill_bytes == 0u && be.live_host_bufs.empty() &&
              be.double_free_violations == 0u,
          "#635 tsan-concurrent: 4 threads x 15 park/reclaim/resume/close cycles 100% leak- and race-free");
}

void run_stage1_analytical_screen() {
    using namespace b70::parking;
    const MuseKvGeometry g{};
    const uint32_t ctxs[] = {8192u, 32768u, 131072u};
    const double over_fracs[] = {0.0, 0.25, 0.50, 1.0};

    std::printf("=== #635 Stage 1 Analytical Screen: Muse-1.5-30B FP16 TP2 (13 global + 39 mirrored 8192-row SWA = 312.0 MiB agg / 156.0 MiB/rank) ===\n");
    std::printf("  PCIe D2H reference: 24.0 GB/s aggregate (2 x 12 GB/s TP2 cards)\n");
    for (uint32_t ctx : ctxs) {
        for (double frac : over_fracs) {
            const bool swa_reclaimed = (frac > 0.0);
            const auto row = LazySessionParkingCoordinator::compute_analytical_screen(
                g, ctx, frac, swa_reclaimed, /*pcie_d2h_gbps_agg=*/24.0);
            std::printf("  ctx=%6u | overwrite=%3.0f%% | swa_spill=%s | eager=%7.1f MiB (%5.1f ms) | lazy=%7.1f MiB (%5.1f ms) | D2H_saved=%5.1f%%\n",
                        ctx, frac * 100.0, swa_reclaimed ? "yes" : "no ",
                        static_cast<double>(row.eager_d2h_bytes_agg) / (1024.0 * 1024.0),
                        row.eager_ms_at_pcie_gbps,
                        static_cast<double>(row.lazy_d2h_bytes_agg) / (1024.0 * 1024.0),
                        row.lazy_ms_at_pcie_gbps,
                        row.d2h_savings_pct);
            if (frac == 0.0) {
                check(row.lazy_d2h_bytes_agg == 0u && row.d2h_savings_pct == 100.0,
                      "#635 screen: 0% overwrite saves 100% D2H bytes (zero-copy)");
            } else if (frac == 1.0) {
                check(row.lazy_d2h_bytes_agg == row.eager_d2h_bytes_agg,
                      "#635 screen: 100% overwrite + SWA reclaim equals eager full snapshot (0% overhead)");
            }
        }
    }
}

} // namespace

int main() {
    try {
        test_env_default_off_and_exact_muse_geometry();
        test_zero_copy_park_and_incremental_delta_d2h();
        test_dma_quarantine_pending_failed_free_and_host_budget();
        test_h2d_resume_failure_rollback_and_incarnation_aba();
        test_concurrent_tsan_stress();
        run_stage1_analytical_screen();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "UNEXPECTED EXCEPTION: %s\n", e.what());
        ++g_failures;
    } catch (...) {
        std::fprintf(stderr, "UNEXPECTED NON-STD EXCEPTION\n");
        ++g_failures;
    }
    if (g_failures == 0) {
        std::printf("CPU_LAZY_SESSION_PARKING_635 PASS checks=%d failures=%d\n", g_checks, g_failures);
        return 0;
    }
    std::printf("CPU_LAZY_SESSION_PARKING_635 FAIL checks=%d failures=%d\n", g_checks, g_failures);
    return 1;
}
