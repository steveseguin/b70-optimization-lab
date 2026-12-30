// arcane/tests/test_vmm_deferred_scale_244_cpu.cpp
// Issue #244: CPU oracle & sanitizer tests for Gemma-4 wide Q8_0 KV deferred scale-plane residency,
// including strict VA (slot, page_idx) exclusivity, private per-transaction quarantine nodes,
// packed vs per-plane bundled geometry checks, and 4-thread TSan stress.

#include "runtime/vmm_deferred_scale_policy.hpp"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <future>
#include <map>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

using namespace b70::vmm_deferred_scale;

std::atomic<int> g_checks{0};
std::atomic<int> g_failures{0};

void check(bool cond, const char* msg) {
    g_checks.fetch_add(1, std::memory_order_relaxed);
    if (!cond) {
        g_failures.fetch_add(1, std::memory_order_relaxed);
        std::fprintf(stderr, "[FAIL] %s\n", msg);
    }
}

struct FakeVmmScaleBackend {
    mutable std::mutex mu;
    uint64_t next_handle = 100;
    std::unordered_map<uint64_t, uint64_t> live_phys;               // phys_handle -> bytes
    std::map<std::pair<uint32_t, uint32_t>, uint64_t> mapped_va;    // (slot, page_idx) -> phys_handle
    uint64_t map_calls = 0;
    uint64_t unmap_calls = 0;
    uint64_t free_calls = 0;
    uint64_t va_exclusivity_violations = 0;
    uint64_t double_free_violations = 0;
    int fail_map_on_call = 0;   // 1-indexed call number to fail map_page
    bool fail_unmap = false;
    bool fail_free = false;
    std::function<void(uint32_t, uint32_t)> on_map_hook;

    ScaleVmmCallbacks make_callbacks() {
        ScaleVmmCallbacks cb{};
        cb.map_page = [this](uint32_t slot, uint32_t page_idx, uint64_t bytes) -> uint64_t {
            std::function<void(uint32_t, uint32_t)> hook;
            {
                std::lock_guard<std::mutex> lk(mu);
                hook = on_map_hook;
            }
            if (hook) hook(slot, page_idx);
            std::lock_guard<std::mutex> lk(mu);
            ++map_calls;
            const auto key = std::make_pair(slot, page_idx);
            // Enforce strict VA (slot, page_idx) exclusivity in backend as well as oracle!
            if (mapped_va.count(key) != 0u) {
                ++va_exclusivity_violations;
                return 0u;
            }
            if (fail_map_on_call > 0 && static_cast<int>(map_calls) == fail_map_on_call) {
                return 0u;
            }
            const uint64_t h = next_handle++;
            live_phys[h] = bytes;
            mapped_va[key] = h;
            return h;
        };
        cb.unmap_page = [this](uint32_t slot, uint32_t page_idx, uint64_t h, uint64_t) -> bool {
            std::lock_guard<std::mutex> lk(mu);
            ++unmap_calls;
            if (fail_unmap) return false;
            const auto key = std::make_pair(slot, page_idx);
            auto it = mapped_va.find(key);
            if (it == mapped_va.end() || it->second != h) {
                ++va_exclusivity_violations;
                return false;
            }
            mapped_va.erase(it);
            return true;
        };
        cb.free_phys = [this](uint64_t h, uint64_t bytes) -> bool {
            std::lock_guard<std::mutex> lk(mu);
            ++free_calls;
            if (fail_free) return false;
            auto it = live_phys.find(h);
            if (it == live_phys.end() || it->second != bytes) {
                ++double_free_violations;
                return false;
            }
            live_phys.erase(it);
            return true;
        };
        return cb;
    }
};

void test_default_off_and_gemma4_geometry() {
    PolicyOracleConfig def{};
    check(!def.enabled, "#244: PolicyOracleConfig defaults strictly OFF");
    check(!parse_vmm_deferred_scales_env(nullptr), "#244: env nullptr -> OFF");
    check(!parse_vmm_deferred_scales_env(""), "#244: env empty -> OFF");
    check(!parse_vmm_deferred_scales_env("0"), "#244: env 0 -> OFF");
    check(!parse_vmm_deferred_scales_env("auto"), "#244: env auto -> OFF");
    check(parse_vmm_deferred_scales_env("1"), "#244: env 1 -> ON");
    check(parse_vmm_deferred_scales_env("true"), "#244: env true -> ON");

    // Gemma-4-E4B global (4 full layers, kv_dim=1024 -> 512 B/tok all-planes):
    // 4K rows: packed = 2 MiB vs per-plane bundled = 16 MiB!
    ScalePoolGeometry ge4b{};
    ge4b.n_kv_owner_layers = 4;
    ge4b.kv_dim = 1024;
    ge4b.slot_ctx = 131072;
    ge4b.wide_slots = 16;
    check(ge4b.eager_static_bytes() == (uint64_t{1} << 30), "#244: E4B 16x128K eager global scales == 1.00 GiB");
    check(ge4b.packed_slot_physical_bytes(4096u) == (uint64_t{2} << 20),
          "#244: E4B 4K packed per-slot scale extent == 2 MiB");
    check(ge4b.deferred_slot_physical_bytes(4096u) == (uint64_t{16} << 20),
          "#244: E4B 4K per-plane bundled VMM == 16 MiB");

    // Gemma-4-31B global (10 full layers, kv_dim=2048 -> 2560 B/tok all-planes):
    // 4K rows: packed = 10 MiB vs per-plane bundled = 40 MiB!
    ScalePoolGeometry g31{};
    g31.n_kv_owner_layers = 10;
    g31.kv_dim = 2048;
    g31.slot_ctx = 131072;
    g31.wide_slots = 16;
    check(g31.scale_row_bytes_per_plane() == 128u && g31.scale_row_bytes_all_planes() == 2560u,
          "#244: Gemma-4-31B global Q8 scale row bytes exact");
    check(g31.eager_static_bytes() == (uint64_t{5} << 30),
          "#244: Gemma-4-31B 16x128K eager global scale planes == 5.00 GiB");
    check(g31.packed_slot_physical_bytes(4096u) == (uint64_t{10} << 20),
          "#244: Gemma-4-31B 4K packed per-slot scale extent == 10 MiB");
    check(g31.deferred_slot_physical_bytes(4096u) == (uint64_t{40} << 20),
          "#244: Gemma-4-31B 4K per-plane bundled VMM == 40 MiB");

    // Null callbacks rejected fail-closed.
    FakeVmmScaleBackend be;
    ScaleVmmCallbacks bad = be.make_callbacks();
    bad.unmap_page = nullptr;
    bool threw = false;
    try { DeferredScaleResidencyOracle o(def, bad); }
    catch (const std::invalid_argument&) { threw = true; }
    check(threw, "#244: null unmap_page callback rejected fail-closed");

    // Huge page_size (e.g. 2^63 with n_kv_owner_layers=4 -> naive 2*4*2^63 wraps to 0!) MUST fail closed!
    PolicyOracleConfig overflow_cfg{};
    overflow_cfg.geom.n_kv_owner_layers = 4;
    overflow_cfg.geom.kv_dim = 1024;
    overflow_cfg.geom.slot_ctx = 1024;
    overflow_cfg.geom.wide_slots = 4;
    overflow_cfg.geom.vmm_page_bytes = uint64_t{1} << 63;
    check(!overflow_cfg.geom.valid(), "#244 overflow: huge page_size=2^63 rejected by geom.valid()");
    bool threw_ovf = false;
    try { DeferredScaleResidencyOracle o(overflow_cfg, be.make_callbacks()); }
    catch (const std::invalid_argument&) { threw_ovf = true; }
    check(threw_ovf, "#244 overflow: huge page_size=2^63 rejected fail-closed in constructor");

    // Non-power-of-two page_size rejected fail-closed.
    overflow_cfg.geom.vmm_page_bytes = (uint64_t{3} << 20);
    check(!overflow_cfg.geom.valid(), "#244 overflow: non-power-of-two page_size rejected");
}

void test_lease_during_commit_barrier_and_zero_committed_refusal() {
    FakeVmmScaleBackend be;
    PolicyOracleConfig cfg{};
    cfg.enabled = true;
    cfg.geom.n_kv_owner_layers = 4; // 16 MiB bundle, 32768 rows/page
    cfg.geom.kv_dim = 1024;
    cfg.geom.slot_ctx = 131072;
    cfg.geom.wide_slots = 4;
    cfg.vram_budget_bytes = uint64_t{256} << 20;

    DeferredScaleResidencyOracle oracle(cfg, be.make_callbacks());
    SlotToken tok0{};
    check(oracle.acquire_slot(0, tok0), "#244 lease: acquire slot 0");

    // 1. Read lease on 0-committed slot MUST be refused!
    {
        auto zero_lease = oracle.acquire_read_lease(tok0);
        check(!zero_lease.valid(), "#244 lease: acquire_read_lease refused on 0-committed slot");
    }

    // 2. Commit page 0 (32768 rows), acquire reader lease0 (snapshots committed_pages=1, committed_rows=32768).
    check(oracle.commit_rows(tok0, 32768u), "#244 lease: commit page 0");
    auto lease0 = oracle.acquire_read_lease(tok0);
    check(lease0.valid() && lease0.committed_pages() == 1u && lease0.committed_rows() == 32768u,
          "#244 lease: lease0 snapshots old committed page=1 / rows=32768");

    // 3. Start concurrent commit extending pages 1..2 (98304 rows); block inside map_page(page=1),
    //    then fail on page 2 so rollback unmaps ONLY page 1 (NEVER page 0 held by lease0!).
    std::promise<void> entered_map1;
    std::promise<void> resume_map1;
    auto resume_fut = resume_map1.get_future().share();
    be.fail_map_on_call = 3; // call 1 = page0 (done), call 2 = page1 (OK), call 3 = page2 (FAIL!)
    be.on_map_hook = [&](uint32_t, uint32_t p) {
        if (p == 1u) {
            entered_map1.set_value();
            resume_fut.wait();
        }
    };

    bool commit_ok = true;
    std::thread committer([&]() {
        commit_ok = oracle.commit_rows(tok0, 98304u);
    });
    entered_map1.get_future().wait();

    // While commit_rows is in-flight (`committing == true`):
    //   - New acquire_read_lease MUST be refused!
    //   - release_slot MUST be refused!
    {
        auto blocked_lease = oracle.acquire_read_lease(tok0);
        check(!blocked_lease.valid(), "#244 lease: acquire_read_lease refused while committing==true");
    }
    check(!oracle.release_slot(tok0), "#244 lease: release_slot refused while committing==true");

    // Resume commit -> page 1 maps OK, page 2 fails -> rollback unmaps ONLY page 1, leaving page 0 intact!
    resume_map1.set_value();
    committer.join();
    be.on_map_hook = nullptr;

    check(!commit_ok, "#244 lease: partial extension to page 2 failed cleanly");
    check(be.mapped_va.count({0, 0}) == 1u && be.mapped_va.count({0, 1}) == 0u &&
              be.va_exclusivity_violations == 0u && be.double_free_violations == 0u &&
              oracle.stats().live_committed_vram_bytes == (uint64_t{16} << 20),
          "#244 lease: partial-commit rollback ONLY unmapped new page 1; reader's page 0 stayed mapped!");

    // Drop lease0 -> release_slot now cleanly unmaps page 0!
    lease0.release();
    check(oracle.release_slot(tok0) && be.mapped_va.empty() && be.live_phys.empty(),
          "#244 lease: after lease0 drops, release_slot cleanly frees page 0");
}

void test_va_exclusivity_on_partial_rollback_retry() {
    // Exact auditor scenario:
    //   map(slot=0, page=0) OK -> map(slot=0, page=1) FAIL -> rollback unmap(slot=0, page=0) FAIL ->
    //   retry commit with SAME active token and plenty of spare budget MUST REFUSE until drain succeeds,
    //   and conflicting read lease MUST ALSO REFUSE; once drain succeeds, retry commit SUCCEEDS with 0 VA violations!
    FakeVmmScaleBackend be;
    PolicyOracleConfig cfg{};
    cfg.enabled = true;
    cfg.geom.n_kv_owner_layers = 4; // 16 MiB per page bundle
    cfg.geom.kv_dim = 1024;
    cfg.geom.slot_ctx = 131072;     // 4 pages per slot (32768 rows per 2 MiB page)
    cfg.geom.wide_slots = 4;
    cfg.vram_budget_bytes = uint64_t{256} << 20; // Plenty of spare budget!

    DeferredScaleResidencyOracle oracle(cfg, be.make_callbacks());
    SlotToken tok0{};
    check(oracle.acquire_slot(0, tok0), "#244 VA: acquire slot 0");

    // Map page 0 OK (call 1), fail page 1 (call 2), fail rollback unmap of page 0!
    be.fail_map_on_call = 2;
    be.fail_unmap = true;
    check(!oracle.commit_rows(tok0, 65536u), "#244 VA: 2-page commit fails on page 1 with failed rollback unmap0");
    check(oracle.is_va_quarantined(0, 0) && !oracle.is_va_quarantined(0, 1),
          "#244 VA: (slot=0, page=0) marked quarantined while (slot=0, page=1) is clean");
    check(oracle.stats().quarantined_entries == 1u &&
              oracle.stats().pending_failed_free_vram_bytes == (uint64_t{16} << 20) &&
              be.mapped_va.count({0, 0}) == 1u,
          "#244 VA: failed rollback unmap quarantined and still mapped in backend");

    // Retry SAME token with plenty of spare budget: MUST REFUSE without calling map_page!
    be.fail_map_on_call = 0;
    const uint64_t map_calls_before = be.map_calls;
    check(!oracle.commit_rows(tok0, 32768u),
          "#244 VA: retry 1-page commit on quarantined (0,0) with spare budget REFUSED");
    check(!oracle.commit_rows(tok0, 65536u),
          "#244 VA: retry 2-page commit overlapping quarantined (0,0) with spare budget REFUSED");
    check(be.map_calls == map_calls_before && be.va_exclusivity_violations == 0u,
          "#244 VA: zero map_page calls attempted while (0,0) quarantined");
    {
        auto lease = oracle.acquire_read_lease(tok0);
        check(!lease.valid(), "#244 VA: conflicting read lease refused while slot has quarantined unmap pin");
    }
    check(oracle.stats().quarantined_va_rejections >= 3u, "#244 VA: quarantined_va_rejections accounted");

    // Drain fails while unmap still fails -> (0,0) stays quarantined and retry still refused!
    check(oracle.drain_quarantine([] { return true; }) == 0u && oracle.is_va_quarantined(0, 0),
          "#244 VA: failed drain keeps (0,0) quarantined");
    check(!oracle.commit_rows(tok0, 32768u), "#244 VA: retry still refused after failed drain");

    // Now allow unmap -> drain succeeds -> VA (0,0) exclusivity cleared -> retry with SAME token SUCCEEDS!
    be.fail_unmap = false;
    check(oracle.drain_quarantine([] { return true; }) == 1u &&
              !oracle.is_va_quarantined(0, 0) &&
              oracle.stats().pending_failed_free_vram_bytes == 0u &&
              be.mapped_va.empty() && be.live_phys.empty(),
          "#244 VA: drain unmaps & frees (0,0) cleanly");

    check(oracle.commit_rows(tok0, 65536u) &&
              oracle.stats().live_committed_vram_bytes == (uint64_t{32} << 20) &&
              be.mapped_va.size() == 2u && be.va_exclusivity_violations == 0u,
          "#244 VA: retry with SAME token succeeds cleanly after drain with 0 VA violations");

    check(oracle.release_slot(tok0) && be.mapped_va.empty() && be.live_phys.empty() &&
              be.va_exclusivity_violations == 0u && be.double_free_violations == 0u,
          "#244 VA: clean release leaves 0 mapped VAs, 0 leaks, 0 violations");
}

void test_partial_alloc_rollback_quarantine_and_aba() {
    FakeVmmScaleBackend be;
    PolicyOracleConfig cfg{};
    cfg.enabled = true;
    cfg.geom.n_kv_owner_layers = 4; // Gemma-4-E4B global (4 layers, kv_dim=1024 -> 64 B/row/plane)
    cfg.geom.kv_dim = 1024;
    cfg.geom.slot_ctx = 131072;     // 131072 * 64 B = 8 MiB/plane = 4 pages of 2 MiB
    cfg.geom.wide_slots = 8;
    // Bundle per page = 2 * 4 * 2 MiB = 16 MiB. Budget = 4 bundles = 64 MiB.
    cfg.vram_budget_bytes = uint64_t{64} << 20;

    DeferredScaleResidencyOracle oracle(cfg, be.make_callbacks());
    check(oracle.page_bundle_bytes() == (uint64_t{16} << 20), "#244: E4B global scale bundle = 16 MiB");

    SlotToken tok0{};
    check(oracle.acquire_slot(0, tok0) && oracle.stats().live_committed_vram_bytes == 0u,
          "#244: acquire_slot commits 0 physical bytes until rows are written");

    // Partial commit failure on 3rd page (want 3 pages = 98304 rows), with rollback free_phys failing!
    be.fail_map_on_call = 3;
    be.fail_free = true;
    check(!oracle.commit_rows(tok0, 98304u), "#244: partial commit fails cleanly on 3rd page OOM");
    check(oracle.stats().partial_commit_rollbacks == 1u &&
              oracle.stats().live_committed_vram_bytes == 0u &&
              oracle.stats().quarantined_entries == 2u &&
              oracle.stats().pending_failed_free_vram_bytes == (uint64_t{32} << 20) &&
              be.mapped_va.empty(),
          "#244: failed rollback frees quarantined via private tx nodes & charged to pending_failed_free_vram_bytes");

    // Budget is 64 MiB, 32 MiB is pending_failed_free -> 3-page commit (48 MiB) MUST be rejected by budget!
    be.fail_map_on_call = 0;
    be.fail_free = false;
    check(!oracle.commit_rows(tok0, 98304u) && oracle.stats().budget_rejections == 1u,
          "#244: pending_failed_free_vram_bytes strictly counted against vram_budget_bytes");

    // Blank wait_fence_fn MUST fail closed!
    std::function<bool()> blank_wait;
    check(oracle.drain_quarantine(blank_wait) == 0u && oracle.stats().quarantined_entries == 2u,
          "#244: blank wait_fence_fn fails closed in drain_quarantine");

    // Valid drain frees both rolled-back pages -> pending_failed_free_vram_bytes == 0!
    check(oracle.drain_quarantine([] { return true; }) == 2u &&
              oracle.stats().pending_failed_free_vram_bytes == 0u &&
              oracle.stats().quarantined_entries == 0u && be.live_phys.empty(),
          "#244: drain_quarantine recovers failed frees cleanly with 0 leaks");

    // Commit 2 pages (65536 rows = 32 MiB), hold RAII read lease -> release_slot blocked until dropped!
    check(oracle.commit_rows(tok0, 65536u) && oracle.stats().live_committed_vram_bytes == (uint64_t{32} << 20),
          "#244: 2-page commit succeeds cleanly");
    {
        auto lease = oracle.acquire_read_lease(tok0);
        check(lease.valid() && oracle.stats().active_read_leases == 1u, "#244: SlotReadLease acquired");
        check(!oracle.release_slot(tok0), "#244: release_slot blocked while SlotReadLease active");
    }
    check(oracle.stats().active_read_leases == 0u, "#244: SlotReadLease released cleanly");

    // Release with failing unmap -> slot pinned against reuse until unmap drains!
    be.fail_unmap = true;
    check(oracle.release_slot(tok0) && oracle.stats().quarantined_entries == 2u &&
              oracle.stats().pending_failed_free_vram_bytes == (uint64_t{32} << 20),
          "#244: failed unmap quarantines pages and charges pending_failed_free_vram_bytes");

    SlotToken reused{};
    check(!oracle.acquire_slot(0, reused), "#244: slot with undrained failed unmap cannot be reused!");
    // Old token rejected fail-closed (ABA guard)!
    check(!oracle.commit_rows(tok0, 1024u) && oracle.stats().stale_token_rejections >= 1u,
          "#244: stale SlotToken rejected after release");

    be.fail_unmap = false;
    check(oracle.drain_quarantine([] { return true; }) == 2u &&
              oracle.stats().pending_failed_free_vram_bytes == 0u &&
              be.mapped_va.empty() && be.live_phys.empty() &&
              be.va_exclusivity_violations == 0u && be.double_free_violations == 0u,
          "#244: unmap retry + free drains cleanly with 0 leaks / 0 double frees / 0 VA violations");
    check(oracle.acquire_slot(0, reused) && reused.incarnation > tok0.incarnation,
          "#244: slot reusable with strictly greater incarnation after unmap drain");
    check(oracle.release_slot(reused), "#244: clean final release");
}

void test_concurrent_tsan() {
    FakeVmmScaleBackend be;
    PolicyOracleConfig cfg{};
    cfg.enabled = true;
    cfg.geom.n_kv_owner_layers = 4;
    cfg.geom.kv_dim = 1024;
    cfg.geom.slot_ctx = 131072;
    cfg.geom.wide_slots = 8;
    cfg.vram_budget_bytes = uint64_t{1} << 30;
    DeferredScaleResidencyOracle oracle(cfg, be.make_callbacks());

    std::atomic<int> errors{0};
    std::vector<std::thread> threads;
    for (uint32_t t = 0; t < 4u; ++t) {
        threads.emplace_back([&, t]() {
            for (int iter = 0; iter < 16; ++iter) {
                SlotToken tok{};
                if (!oracle.acquire_slot(t, tok)) { errors.fetch_add(1); continue; }
                if (!oracle.commit_rows(tok, 32768u)) { errors.fetch_add(1); }
                {
                    auto lease = oracle.acquire_read_lease(tok);
                    if (!lease.valid()) errors.fetch_add(1);
                }
                if (!oracle.release_slot(tok)) { errors.fetch_add(1); }
            }
        });
    }
    for (auto& th : threads) th.join();

    const auto st = oracle.stats();
    check(errors.load() == 0 && st.active_slots == 0u && st.live_committed_vram_bytes == 0u &&
              st.pending_failed_free_vram_bytes == 0u && be.mapped_va.empty() && be.live_phys.empty() &&
              be.va_exclusivity_violations == 0u && be.double_free_violations == 0u,
          "#244 tsan: 4 threads x 16 acquire/commit/lease/release cycles race-, leak-, and VA-violation-free");
}

} // namespace

int main() {
    test_default_off_and_gemma4_geometry();
    test_lease_during_commit_barrier_and_zero_committed_refusal();
    test_va_exclusivity_on_partial_rollback_retry();
    test_partial_alloc_rollback_quarantine_and_aba();
    test_concurrent_tsan();

    const int checks = g_checks.load(std::memory_order_acquire);
    const int failures = g_failures.load(std::memory_order_acquire);
    if (failures == 0) {
        std::printf("VMM_DEFERRED_SCALE_244 PASS checks=%d failures=0\n", checks);
        return 0;
    }
    std::fprintf(stderr, "VMM_DEFERRED_SCALE_244 FAIL checks=%d failures=%d\n", checks, failures);
    return 1;
}
