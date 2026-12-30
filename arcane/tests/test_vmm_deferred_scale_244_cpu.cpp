// arcane/tests/test_vmm_deferred_scale_244_cpu.cpp
// Issue #244: CPU oracle & sanitizer tests for Gemma-4 wide Q8_0 KV deferred scale-plane residency.

#include "runtime/vmm_deferred_scale_policy.hpp"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {

using namespace b70::vmm_deferred_scale;

int g_checks = 0;
int g_failures = 0;

void check(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) {
        ++g_failures;
        std::fprintf(stderr, "[FAIL] %s\n", msg);
    }
}

struct FakeVmmScaleBackend {
    mutable std::mutex mu;
    uint64_t next_handle = 100;
    std::unordered_map<uint64_t, uint64_t> live_phys; // handle -> bytes
    uint64_t map_calls = 0;
    uint64_t unmap_calls = 0;
    uint64_t free_calls = 0;
    uint64_t double_free_violations = 0;
    int fail_map_on_call = 0;   // 1-indexed call number to fail map_page
    bool fail_unmap = false;
    bool fail_free = false;

    ScaleVmmCallbacks make_callbacks() {
        ScaleVmmCallbacks cb{};
        cb.map_page = [this](uint32_t, uint32_t, uint64_t bytes) -> uint64_t {
            std::lock_guard<std::mutex> lk(mu);
            ++map_calls;
            if (fail_map_on_call > 0 && static_cast<int>(map_calls) == fail_map_on_call) {
                return 0u;
            }
            const uint64_t h = next_handle++;
            live_phys[h] = bytes;
            return h;
        };
        cb.unmap_page = [this](uint32_t, uint32_t, uint64_t, uint64_t) -> bool {
            std::lock_guard<std::mutex> lk(mu);
            ++unmap_calls;
            return !fail_unmap;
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

    // Verify exact Gemma-4-31B global layers (10 full layers, 4 KV heads x 512 HD = 2048 kv_dim):
    // scale_row_bytes_per_plane = 2048/32 * 2 = 128 B; K+V across 10 layers = 2560 B/tok.
    // At slots=16, ctx=128K (131072): eager static = 2560 * 131072 * 16 = 5.00 GiB!
    ScalePoolGeometry g31{};
    g31.n_kv_owner_layers = 10;
    g31.kv_dim = 2048;
    g31.slot_ctx = 131072;
    g31.wide_slots = 16;
    check(g31.scale_row_bytes_per_plane() == 128u && g31.scale_row_bytes_all_planes() == 2560u,
          "#244: Gemma-4-31B global Q8 scale row bytes exact");
    check(g31.eager_static_bytes() == (uint64_t{5} << 30),
          "#244: Gemma-4-31B 16x128K eager global scale planes == 5.00 GiB!");
    // 1 active slot at 4K rows needs only 1 VMM 2 MiB page per plane = 2 * 10 * 2 MiB = 40 MiB!
    check(g31.deferred_slot_physical_bytes(4096u) == (uint64_t{40} << 20),
          "#244: deferred 1 active 4K slot commits only 40 MiB vs 5.00 GiB eager (99.2% saved)");

    // Null callbacks rejected fail-closed.
    FakeVmmScaleBackend be;
    ScaleVmmCallbacks bad = be.make_callbacks();
    bad.unmap_page = nullptr;
    bool threw = false;
    try { DeferredScaleResidencyOracle o(def, bad); }
    catch (const std::invalid_argument&) { threw = true; }
    check(threw, "#244: null unmap_page callback rejected fail-closed");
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

    // Partial commit failure on 3rd page (want 3 pages = 98304 rows), with rollback free_phys failing on 1 page!
    be.fail_map_on_call = 3;
    be.fail_free = true;
    const size_t spares_before = oracle.spare_node_count();
    check(!oracle.commit_rows(tok0, 98304u), "#244: partial commit fails cleanly on 3rd page OOM");
    check(oracle.stats().partial_commit_rollbacks == 1u &&
              oracle.stats().live_committed_vram_bytes == 0u &&
              oracle.stats().quarantined_entries == 2u &&
              oracle.stats().pending_failed_free_vram_bytes == (uint64_t{32} << 20) &&
              oracle.spare_node_count() + 2u == spares_before,
          "#244: failed rollback frees quarantined via spare nodes & charged to pending_failed_free_vram_bytes");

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
              be.live_phys.empty() && be.double_free_violations == 0u,
          "#244: unmap retry + free drains cleanly with 0 leaks / 0 double frees");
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
              st.pending_failed_free_vram_bytes == 0u && be.live_phys.empty() &&
              be.double_free_violations == 0u,
          "#244 tsan: 4 threads x 16 acquire/commit/lease/release cycles race- and leak-free");
}

} // namespace

int main() {
    test_default_off_and_gemma4_geometry();
    test_partial_alloc_rollback_quarantine_and_aba();
    test_concurrent_tsan();

    if (g_failures == 0) {
        std::printf("VMM_DEFERRED_SCALE_244 PASS checks=%d failures=0\n", g_checks);
        return 0;
    }
    std::fprintf(stderr, "VMM_DEFERRED_SCALE_244 FAIL checks=%d failures=%d\n", g_checks, g_failures);
    return 1;
}
