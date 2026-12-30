// arcane/tests/test_qwen4_paged_kv_slot_219_cpu.cpp
// Issue #219: CPU oracle & sanitizer tests for Qwen4 per-width VmmGroup + page-aligned slot_stride_rows.

#include "runtime/qwen4_paged_kv_slot_policy.hpp"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <future>
#include <map>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace {

using namespace b70::qwen4_paged_kv;

std::atomic<int> g_checks{0};
std::atomic<int> g_failures{0};

void check(bool cond, const char* msg) {
    g_checks.fetch_add(1, std::memory_order_relaxed);
    if (!cond) {
        g_failures.fetch_add(1, std::memory_order_relaxed);
        std::fprintf(stderr, "[FAIL] %s\n", msg);
    }
}

struct FakeQwen4VmmBackend {
    mutable std::mutex mu;
    uint64_t next_handle = 1000u;
    std::unordered_map<uint64_t, uint64_t> live_phys;
    std::map<std::tuple<uint32_t, uint32_t, uint32_t>, uint64_t> mapped_va; // (group, slot, page) -> handle
    uint64_t map_calls = 0u;
    uint64_t va_exclusivity_violations = 0u;
    uint64_t double_free_violations = 0u;
    int fail_map_on_call = 0;
    bool fail_unmap = false;
    bool fail_free = false;
    std::function<void(uint32_t, uint32_t, uint32_t)> on_map_hook;

    Qwen4VmmCallbacks make_callbacks() {
        Qwen4VmmCallbacks cb{};
        cb.map_page = [this](uint32_t g, uint32_t slot, uint32_t page, uint64_t bytes) -> uint64_t {
            std::function<void(uint32_t, uint32_t, uint32_t)> hook;
            {
                std::lock_guard<std::mutex> lk(mu);
                hook = on_map_hook;
            }
            if (hook) hook(g, slot, page);
            std::lock_guard<std::mutex> lk(mu);
            ++map_calls;
            const auto key = std::make_tuple(g, slot, page);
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
        cb.unmap_page = [this](uint32_t g, uint32_t slot, uint32_t page, uint64_t h, uint64_t) -> bool {
            std::lock_guard<std::mutex> lk(mu);
            if (fail_unmap) return false;
            const auto key = std::make_tuple(g, slot, page);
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

Qwen4KvGeometry make_tp2_mtp_geom(uint32_t slots, uint32_t slot_ctx) {
    Qwen4KvGeometry g{};
    // 10 sharded trunk QSA layers (row=512 B/plane) + 1 replicated blk.40 MTP layer (row=1024 B/plane)
    g.layer_row_bytes.assign(10u, 512u);
    g.layer_row_bytes.push_back(1024u);
    g.wide_slots = slots;
    g.slot_ctx = slot_ctx;
    return g;
}

Qwen4KvGeometry make_1x_geom(uint32_t slots, uint32_t slot_ctx) {
    Qwen4KvGeometry g{};
    g.layer_row_bytes.assign(11u, 1024u);
    g.wide_slots = slots;
    g.slot_ctx = slot_ctx;
    return g;
}

void test_default_off_and_exact_overcommit_math() {
    PolicyConfig def{};
    check(!def.enabled, "#219: PolicyConfig defaults strictly OFF");
    check(!parse_qwen4_per_width_vmm_env(nullptr), "#219: env nullptr -> OFF");
    check(!parse_qwen4_per_width_vmm_env("0"), "#219: env 0 -> OFF");
    check(!parse_qwen4_per_width_vmm_env("auto"), "#219: env auto -> OFF");
    check(parse_qwen4_per_width_vmm_env("1"), "#219: env 1 -> ON");
    check(parse_qwen4_per_width_vmm_env("true"), "#219: env true -> ON");

    // Trigger A: TP2+MTP mixed widths (512 B trunk vs 1024 B MTP) ALWAYS triggers legacy flat n==1!
    const auto g32_s4 = make_tp2_mtp_geom(4u, 32768u);
    check(!g32_s4.same_width() && g32_s4.legacy_falls_back_to_flat_n1(),
          "#219: TP2+MTP 32K/S4 triggers legacy flat n==1");
    // Exact page-rounded flat commit for 1K tok in slot 3:
    //   10 trunk * 2 * align_up((3*32768+1024)*512, 2MiB) = 20 * 50 MiB = 1,000 MiB
    //   1 MTP    * 2 * align_up((3*32768+1024)*1024, 2MiB) = 2 * 98 MiB = 196 MiB
    //   Total = 1,196 MiB (1.16797 GiB) vs 44 MiB per-slot (12 MiB live useful)!
    check(g32_s4.legacy_flat_committed_bytes(3u, 1024u) == (uint64_t{1196} << 20),
          "#219: TP2+MTP 32K/S4 legacy flat commit == exact 1,196 MiB");
    check(g32_s4.per_slot_committed_bytes(1024u) == (uint64_t{44} << 20),
          "#219: TP2+MTP per-slot 1K commit == exact 44 MiB");
    check(g32_s4.live_useful_bytes(1024u) == (uint64_t{12} << 20),
          "#219: TP2+MTP 1K live useful bytes == exact 12 MiB");

    const auto g128_s32 = make_tp2_mtp_geom(32u, 131072u);
    check(g128_s32.legacy_flat_committed_bytes(31u, 1024u) == (uint64_t{47660} << 20),
          "#219: TP2+MTP 128K/S32 legacy flat commit == exact 47,660 MiB (46.54297 GiB)");

    // 1x B70 aligned slot_ctx=131072 is ALREADY 2 MiB-aligned (1024*131072 = 128 MiB -> NO flat fallback!),
    // whereas unaligned slot_ctx=131071 IS NOT 2 MiB-aligned -> triggers flat fallback unless slot_stride_rows is padded!
    const auto g1x_aligned = make_1x_geom(8u, 131072u);
    check(g1x_aligned.same_width() && !g1x_aligned.legacy_falls_back_to_flat_n1(),
          "#219: 1x B70 slot_ctx=131072 is already 2 MiB-aligned");
    const auto g1x_unaligned = make_1x_geom(8u, 131071u);
    check(g1x_unaligned.same_width() && g1x_unaligned.legacy_falls_back_to_flat_n1(),
          "#219: 1x B70 unaligned slot_ctx=131071 triggers legacy flat n==1");
    const auto unaligned_groups = g1x_unaligned.build_width_groups();
    check(unaligned_groups.size() == 1u && unaligned_groups[0].slot_stride_rows == 131072u &&
              unaligned_groups[0].slot_va_bytes == (uint64_t{128} << 20),
          "#219: page-aligned slot_stride_rows pads 131071 -> 131072 (exact 128 MiB VA stride)");
    check(g1x_unaligned.legacy_flat_committed_bytes(7u, 1024u) == (uint64_t{19756} << 20),
          "#219: 1x B70 unaligned 131071/S8 legacy flat commit == exact 19,756 MiB");

    // Proactive #219 overflow guard: huge page_bytes = 2^63 must fail closed!
    Qwen4KvGeometry ovf = make_tp2_mtp_geom(4u, 1024u);
    ovf.page_bytes = uint64_t{1} << 63;
    check(!ovf.valid(), "#219 overflow: huge page_bytes=2^63 rejected by geom.valid()");
}

void test_proactive_lease_during_commit_and_zero_committed() {
    FakeQwen4VmmBackend be;
    PolicyConfig cfg{};
    cfg.enabled = true;
    cfg.geom = make_tp2_mtp_geom(4u, 32768u);
    cfg.vram_budget_bytes = uint64_t{512} << 20;
    Qwen4PerWidthVmmOracle oracle(cfg, be.make_callbacks());

    SlotToken tok0{};
    check(oracle.acquire_slot(0u, tok0), "#219 lease: acquire slot 0");
    {
        auto zero_lease = oracle.acquire_read_lease(tok0);
        check(!zero_lease.valid(), "#219 lease: acquire_read_lease refused on 0-committed slot");
    }
    check(oracle.commit_rows(tok0, 1024u), "#219 lease: commit initial 1K rows");
    auto lease0 = oracle.acquire_read_lease(tok0);
    check(lease0.valid() && lease0.committed_rows() == 1024u, "#219 lease: lease0 snapshots committed_rows=1024");

    // Extend to 8192 rows (group 0 needs page 1, group 1 needs pages 1..3); pause on group 0 page 1, fail next!
    std::promise<void> in_map;
    std::promise<void> resume_map;
    auto resume_fut = resume_map.get_future().share();
    be.fail_map_on_call = static_cast<int>(be.map_calls) + 2;
    be.on_map_hook = [&](uint32_t g, uint32_t, uint32_t p) {
        if (g == 0u && p == 1u) {
            in_map.set_value();
            resume_fut.wait();
        }
    };
    bool ok = true;
    std::thread th([&]() { ok = oracle.commit_rows(tok0, 8192u); });
    in_map.get_future().wait();
    {
        auto blocked = oracle.acquire_read_lease(tok0);
        check(!blocked.valid(), "#219 lease: acquire_read_lease refused while committing==true");
    }
    check(!oracle.release_slot(tok0), "#219 lease: release_slot refused while committing==true");
    resume_map.set_value();
    th.join();
    be.on_map_hook = nullptr;

    check(!ok && be.mapped_va.count({0u, 0u, 0u}) == 1u && be.mapped_va.count({1u, 0u, 0u}) == 1u &&
              be.mapped_va.count({0u, 0u, 1u}) == 0u && be.va_exclusivity_violations == 0u,
          "#219 lease: partial rollback unmaps ONLY newly mapped pages, keeping reader's page 0 intact");
    lease0.release();
    check(oracle.release_slot(tok0) && be.mapped_va.empty() && be.live_phys.empty(),
          "#219 lease: clean release after lease0 drops");
}

void test_tp2_mtp_independent_slot_commit_release_and_va_exclusivity() {
    FakeQwen4VmmBackend be;
    PolicyConfig cfg{};
    cfg.enabled = true;
    cfg.geom = make_tp2_mtp_geom(32u, 131072u);
    // Tight 256 MiB budget — impossible under legacy 47,660 MiB flat commit, effortless with per-width VmmGroups!
    cfg.vram_budget_bytes = uint64_t{256} << 20;

    Qwen4PerWidthVmmOracle oracle(cfg, be.make_callbacks());
    check(oracle.width_groups().size() == 2u &&
              oracle.width_groups()[0].row_bytes == 512u && oracle.width_groups()[0].layer_count == 10u &&
              oracle.width_groups()[1].row_bytes == 1024u && oracle.width_groups()[1].layer_count == 1u,
          "#219: TP2+MTP splits cleanly into 2 per-width VmmGroups (512B x 10, 1024B x 1)");

    // Acquire HIGHEST slot 31 directly without touching slots 0..30!
    SlotToken tok31{}, tok0{};
    check(oracle.acquire_slot(31u, tok31) && oracle.acquire_slot(0u, tok0), "#219: acquire slot 31 and slot 0");
    check(oracle.commit_rows(tok31, 1024u), "#219: slot 31 1K commit succeeds under tight 256 MiB budget");
    check(oracle.slot_committed_bytes(31u) == (uint64_t{44} << 20) &&
              oracle.slot_committed_bytes(0u) == 0u &&
              oracle.stats().live_committed_vram_bytes == (uint64_t{44} << 20),
          "#219: slot 31 commits ONLY 44 MiB (slots 0..30 remain 0 MiB!)");

    // Cross-group partial commit failure on slot 0:
    // Group 0 (512 B, 1 page = 40 MiB) maps OK on call #3; Group 1 (1024 B, 1 page = 4 MiB) fails on call #4;
    // rollback unmap of (group=0, slot=0, page=0) FAILS -> VA (0, 0, 0) quarantined!
    be.fail_map_on_call = static_cast<int>(be.map_calls) + 2;
    be.fail_unmap = true;
    check(!oracle.commit_rows(tok0, 1024u), "#219 VA: cross-group partial commit fails on group 1");
    check(oracle.is_va_quarantined(0u, 0u, 0u) && !oracle.is_va_quarantined(1u, 0u, 0u) &&
              oracle.stats().pending_failed_free_vram_bytes == (uint64_t{40} << 20),
          "#219 VA: failed rollback unmap quarantines (group=0, slot=0, page=0) & charges 40 MiB");

    // Retry same tok0 with plenty of spare budget -> MUST REFUSE until drain!
    be.fail_map_on_call = 0;
    const uint64_t maps_before = be.map_calls;
    check(!oracle.commit_rows(tok0, 1024u) && be.map_calls == maps_before &&
              be.va_exclusivity_violations == 0u,
          "#219 VA: retry on quarantined (0,0,0) refused with 0 map_page calls & 0 VA violations");
    {
        auto bad_lease = oracle.acquire_read_lease(tok0);
        check(!bad_lease.valid(), "#219 VA: conflicting read lease refused on quarantined slot 0");
    }

    // Slot 31 remains completely unaffected and readable/releasable independently!
    {
        auto lease31 = oracle.acquire_read_lease(tok31);
        check(lease31.valid() && !oracle.release_slot(tok31),
              "#219: RAII SlotReadLease on slot 31 blocks release independently of slot 0");
    }
    be.fail_unmap = false;
    check(oracle.release_slot(tok31) && oracle.slot_committed_bytes(31u) == 0u &&
              oracle.stats().live_committed_vram_bytes == 0u,
          "#219: independent release_slot(31) returns all 44 MiB to 0 MiB immediately");

    // Blank wait_fence_fn fails closed; valid drain unmaps & frees (0,0,0), then tok0 retry succeeds!
    std::function<bool()> blank_wait;
    check(oracle.drain_quarantine(blank_wait) == 0u && oracle.is_va_quarantined(0u, 0u, 0u),
          "#219: blank wait_fence_fn fails closed");
    check(oracle.drain_quarantine([] { return true; }) == 1u &&
              !oracle.is_va_quarantined(0u, 0u, 0u) &&
              oracle.stats().pending_failed_free_vram_bytes == 0u,
          "#219: drain clears (0,0,0) quarantine and recovers 40 MiB");
    check(oracle.commit_rows(tok0, 1024u) && oracle.slot_committed_bytes(0u) == (uint64_t{44} << 20),
          "#219 VA: retry on same tok0 succeeds cleanly after drain");
    check(oracle.release_slot(tok0) && !oracle.commit_rows(tok0, 512u),
          "#219: release_slot invalidates stale tok0 (ABA guard)");
    check(be.mapped_va.empty() && be.live_phys.empty() &&
              be.va_exclusivity_violations == 0u && be.double_free_violations == 0u,
          "#219: 0 mapped VAs, 0 leaks, 0 VA violations, 0 double frees");
}

void test_unaligned_slot_ctx_131071_and_tsan() {
    FakeQwen4VmmBackend be;
    PolicyConfig cfg{};
    cfg.enabled = true;
    cfg.geom = make_1x_geom(8u, 131071u); // Unaligned slot_ctx=131071!
    cfg.vram_budget_bytes = uint64_t{2} << 30;
    Qwen4PerWidthVmmOracle oracle(cfg, be.make_callbacks());

    std::atomic<int> errs{0};
    std::vector<std::thread> threads;
    for (uint32_t t = 0; t < 4u; ++t) {
        threads.emplace_back([&, t]() {
            for (int iter = 0; iter < 12; ++iter) {
                SlotToken tok{};
                if (!oracle.acquire_slot(t + 4u, tok)) { errs.fetch_add(1); continue; }
                if (!oracle.commit_rows(tok, 2048u)) { errs.fetch_add(1); }
                {
                    auto lease = oracle.acquire_read_lease(tok);
                    if (!lease.valid()) errs.fetch_add(1);
                }
                if (!oracle.release_slot(tok)) { errs.fetch_add(1); }
            }
        });
    }
    for (auto& th : threads) th.join();

    const auto st = oracle.stats();
    check(errs.load() == 0 && st.active_slots == 0u && st.live_committed_vram_bytes == 0u &&
              st.pending_failed_free_vram_bytes == 0u && be.mapped_va.empty() && be.live_phys.empty() &&
              be.va_exclusivity_violations == 0u && be.double_free_violations == 0u,
          "#219 tsan: unaligned slot_ctx=131071 4-thread acquire/commit/lease/release clean");
}

} // namespace

int main() {
    test_default_off_and_exact_overcommit_math();
    test_proactive_lease_during_commit_and_zero_committed();
    test_tp2_mtp_independent_slot_commit_release_and_va_exclusivity();
    test_unaligned_slot_ctx_131071_and_tsan();

    const int checks = g_checks.load(std::memory_order_acquire);
    const int failures = g_failures.load(std::memory_order_acquire);
    if (failures == 0) {
        std::printf("QWEN4_PAGED_KV_SLOT_219 PASS checks=%d failures=0\n", checks);
        return 0;
    }
    std::fprintf(stderr, "QWEN4_PAGED_KV_SLOT_219 FAIL checks=%d failures=%d\n", checks, failures);
    return 1;
}
