// CPU-only adversarial & TSan gate for Host-Backed Muse Global KV Layer-Once Stager (#670 Stage 1).
// Verifies:
//   1. Default-OFF strict opt-in env parser + bounded max_scratch_bytes config validation.
//   2. Layer-once multi-query-block reuse: staging layer L once copies H2D once, then
//      16 sequential prefill query blocks hit GPU scratch with 0 repeat H2D copies!
//   3. Strict host-authoritative invalidation: notify_kv_append(L), notify_kv_rollback(),
//      notify_kv_reset(), and bump_kv_epoch() IMMEDIATELY invalidate staged scratch (and
//      invalidation while a lease is active still enforces compute fence before fresh copy!).
//   4. Explicit producer/consumer fence ordering: WaitComputeDoneFn MUST run BEFORE H2D
//      overwrite of the shared scratch; WaitBcsCopyDoneFn MUST run BEFORE lease return.
//   5. Move-only RAII LayerStageLease pinning: busy scratch rejects concurrent stage with
//      ScratchBusyPinned and refuses FailIfPinned shutdown/configure.
//   6. Fail-closed refusal on oversize layer (bytes > max_scratch_bytes), H2D failure/throw,
//      compute-fence failure/throw, BCS-fence failure/throw, GPU alloc failure/throw,
//      pre-alloc fault, and failed GPU scratch free retention + retry_pending_frees().
//   7. Foreign-stager & stale-epoch lease/token rejection with zero state mutations.
//   8. Multi-threaded TSan stress: concurrent staging/reuse + host-authoritative
//      invalidations + WaitForPinned configure()/shutdown() serialized via lifecycle_mu_.

#include "runtime/host_kv_layer_stage.hpp"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

namespace {

std::atomic<int> g_checks{0};
std::atomic<int> g_failures{0};

void check_impl(bool cond, const char* expr, int line) {
    g_checks.fetch_add(1, std::memory_order_relaxed);
    if (!cond) {
        g_failures.fetch_add(1, std::memory_order_relaxed);
        std::fprintf(stderr, "FAIL line %d: %s\n", line, expr);
    }
}

#define CHECK(expr) check_impl(static_cast<bool>(expr), #expr, __LINE__)

struct FakeKvDriver {
    std::mutex mu;
    uint64_t next_scratch_h = 2000;
    uint64_t next_bcs_fence = 6000;
    std::unordered_set<uint64_t> live_scratch_handles;
    std::vector<std::string> event_log;

    bool fail_alloc = false;
    bool throw_alloc = false;
    bool write_partial_scratch_handle_on_fail = false;
    bool fail_h2d = false;
    bool throw_h2d = false;
    bool write_partial_bcs_fence_on_h2d_fail = false;
    bool fail_bcs = false;
    bool throw_bcs = false;
    bool fail_compute = false;
    bool throw_compute = false;
    bool fail_free = false;
    bool throw_free = false;
    bool inject_prealloc = false;

    b70::HostKvLayerStageBackend make_backend() {
        b70::HostKvLayerStageBackend b{};
        b.alloc_gpu_scratch = [this](uint64_t bytes, uint64_t& out_h) -> bool {
            std::lock_guard<std::mutex> lk(mu);
            if (throw_alloc || fail_alloc) {
                if (write_partial_scratch_handle_on_fail) {
                    const uint64_t h = ++next_scratch_h;
                    live_scratch_handles.insert(h);
                    event_log.push_back("partial_alloc_scratch:" + std::to_string(h));
                    out_h = h;
                }
                if (throw_alloc) throw std::runtime_error("injected scratch alloc throw");
                return false;
            }
            const uint64_t h = ++next_scratch_h;
            live_scratch_handles.insert(h);
            event_log.push_back("alloc_scratch:" + std::to_string(bytes));
            out_h = h;
            return true;
        };
        b.free_gpu_scratch = [this](uint64_t h) -> bool {
            std::lock_guard<std::mutex> lk(mu);
            event_log.push_back("free_scratch_try:" + std::to_string(h));
            if (throw_free) throw std::runtime_error("injected scratch free throw");
            if (fail_free) return false;
            auto it = live_scratch_handles.find(h);
            if (it == live_scratch_handles.end()) return false;
            live_scratch_handles.erase(it);
            return true;
        };
        b.submit_h2d_copy = [this](uint64_t host_h, uint64_t gpu_h, uint64_t bytes, uint64_t& out_fence) -> bool {
            std::lock_guard<std::mutex> lk(mu);
            event_log.push_back("h2d:" + std::to_string(host_h) + "->" + std::to_string(gpu_h) + ":" + std::to_string(bytes));
            if (throw_h2d || fail_h2d) {
                if (write_partial_bcs_fence_on_h2d_fail) {
                    out_fence = ++next_bcs_fence;
                    event_log.push_back("partial_bcs_fence:" + std::to_string(out_fence));
                }
                if (throw_h2d) throw std::runtime_error("injected h2d throw");
                return false;
            }
            if (live_scratch_handles.count(gpu_h) == 0) return false;
            out_fence = ++next_bcs_fence;
            return true;
        };
        b.wait_bcs_copy_done = [this](uint64_t f) -> bool {
            std::lock_guard<std::mutex> lk(mu);
            event_log.push_back("wait_bcs:" + std::to_string(f));
            if (throw_bcs) throw std::runtime_error("injected bcs throw");
            return !fail_bcs;
        };
        b.wait_compute_done = [this](uint64_t f) -> bool {
            std::lock_guard<std::mutex> lk(mu);
            event_log.push_back("wait_compute:" + std::to_string(f));
            if (throw_compute) throw std::runtime_error("injected compute throw");
            return !fail_compute;
        };
        b.inject_prealloc_failure = [this]() -> bool {
            std::lock_guard<std::mutex> lk(mu);
            return inject_prealloc;
        };
        return b;
    }

    size_t live_scratch_count() {
        std::lock_guard<std::mutex> lk(mu);
        return live_scratch_handles.size();
    }
};

void test_default_off_and_env_parser() {
    b70::HostKvLayerStager stager;
    CHECK(!stager.enabled());
    CHECK(stager.metrics().scratch_capacity_bytes == 0u);
    b70::LayerStageLease lease;
    CHECK(stager.stage_or_reuse_layer({0, 100, 131072, 128ull << 20, stager.kv_epoch()}, lease) ==
          b70::HostKvStageStatus::Disabled);

    // Pure env parser: strictly default-OFF.
    {
        auto c0 = b70::parse_host_kv_layer_stage_env(nullptr, nullptr);
        CHECK(!c0.enabled && !c0.invalid_env && c0.max_scratch_bytes == (256ull << 20));
        auto c1 = b70::parse_host_kv_layer_stage_env("0", "512");
        CHECK(!c1.enabled && !c1.invalid_env);
        auto c2 = b70::parse_host_kv_layer_stage_env(" true ", " 512 ");
        CHECK(c2.enabled && !c2.invalid_env && c2.max_scratch_bytes == (512ull << 20));
    }
    // Invalid env inputs fail closed!
    {
        auto b1 = b70::parse_host_kv_layer_stage_env("always", nullptr);
        CHECK(!b1.enabled && b1.invalid_env);
        auto b2 = b70::parse_host_kv_layer_stage_env("1", "0");
        CHECK(!b2.enabled && b2.invalid_env);
        auto b3 = b70::parse_host_kv_layer_stage_env("1", "4096"); // > 2048 MiB ceiling!
        CHECK(!b3.enabled && b3.invalid_env);
    }

    // Invalid configs fail closed on configure().
    FakeKvDriver drv;
    b70::HostKvLayerStageConfig bad{};
    bad.enabled = true;
    bad.max_scratch_bytes = 0;
    CHECK(stager.configure(bad, drv.make_backend()) == b70::HostKvStageStatus::InvalidConfig);
    bad.max_scratch_bytes = 3000ull << 20;
    CHECK(stager.configure(bad, drv.make_backend()) == b70::HostKvStageStatus::InvalidConfig);
    bad.max_scratch_bytes = 256ull << 20;
    CHECK(stager.configure(bad, b70::HostKvLayerStageBackend{}) == b70::HostKvStageStatus::InvalidConfig);
    CHECK(drv.live_scratch_count() == 0u);
}

void test_layer_once_reuse_fences_and_host_invalidation() {
    FakeKvDriver drv;
    b70::HostKvLayerStager stager;
    b70::HostKvLayerStageConfig cfg{};
    cfg.enabled = true;
    cfg.max_scratch_bytes = 256ull << 20; // 256 MiB (fits 256K FP16 or 256K Q8_0 per layer)
    CHECK(stager.configure(cfg, drv.make_backend()) == b70::HostKvStageStatus::Ok);
    CHECK(drv.live_scratch_count() == 1u);

    const uint64_t layer0_bytes = 128ull << 20; // 128K FP16 global layer = 128 MiB
    const uint64_t ep0 = stager.kv_epoch();

    // Oversize layer (512 MiB > 256 MiB) MUST fail closed BEFORE touching DMA!
    {
        b70::LayerStageLease bad_l;
        CHECK(stager.stage_or_reuse_layer({0, 100, 524288, 512ull << 20, ep0}, bad_l) ==
              b70::HostKvStageStatus::LayerOversize);
        CHECK(!bad_l.valid());
        CHECK(stager.metrics().oversize_rejections == 1u);
    }

    // Query block 0 on layer 0: stages fresh via H2D + WaitBcsCopyDone!
    drv.event_log.clear();
    {
        b70::LayerStageLease l0;
        CHECK(stager.stage_or_reuse_layer({0, 100, 131072, layer0_bytes, ep0}, l0) ==
              b70::HostKvStageStatus::StagedFresh);
        CHECK(l0.valid() && l0.layer_id() == 0u && l0.bytes() == layer0_bytes);
        CHECK(drv.event_log.size() == 2u);
        CHECK(drv.event_log[0].rfind("h2d:100->", 0) == 0);
        CHECK(drv.event_log[1].rfind("wait_bcs:", 0) == 0);

        // While lease is pinned, concurrent stage attempt MUST refuse ScratchBusyPinned!
        b70::LayerStageLease concurrent_l;
        CHECK(stager.stage_or_reuse_layer({1, 101, 131072, layer0_bytes, ep0}, concurrent_l) ==
              b70::HostKvStageStatus::ScratchBusyPinned);
        CHECK(stager.shutdown(b70::HostKvStageDrainMode::FailIfPinned) ==
              b70::HostKvStageStatus::BusyActiveLeases);

        CHECK(stager.release_lease_with_compute_fence(l0, 0u) == b70::HostKvStageStatus::InvalidFence);
        CHECK(stager.release_lease_with_compute_fence(l0, 301u) == b70::HostKvStageStatus::Ok);
    }

    // Query blocks 1..15 on the SAME layer 0 (unmutated): MUST reuse GPU scratch with 0 H2D copies!
    drv.event_log.clear();
    for (int qb = 1; qb < 16; ++qb) {
        b70::LayerStageLease l;
        CHECK(stager.stage_or_reuse_layer({0, 100, 131072, layer0_bytes, ep0}, l) ==
              b70::HostKvStageStatus::ReusedStaged);
        CHECK(l.valid());
        CHECK(stager.release_lease_with_compute_fence(l, 301u + static_cast<uint64_t>(qb)) ==
              b70::HostKvStageStatus::Ok);
    }
    CHECK(drv.event_log.empty()); // ZERO PCIe H2D traffic across 15 repeat query blocks!
    CHECK(stager.metrics().fresh_stages == 1u);
    CHECK(stager.metrics().reuse_hits == 15u);
    CHECK(stager.metrics().h2d_bytes_copied == layer0_bytes);
    CHECK(stager.metrics().h2d_bytes_saved_by_reuse == 15u * layer0_bytes);

    // Switch to layer 1 -> MUST call wait_compute_done(316) STRICTLY BEFORE H2D overwrite!
    drv.event_log.clear();
    {
        b70::LayerStageLease l1;
        CHECK(stager.stage_or_reuse_layer({1, 101, 131072, layer0_bytes, ep0}, l1) ==
              b70::HostKvStageStatus::StagedFresh);
        CHECK(drv.event_log.size() == 3u);
        CHECK(drv.event_log[0] == "wait_compute:316");
        CHECK(drv.event_log[1].rfind("h2d:101->", 0) == 0);
        CHECK(drv.event_log[2].rfind("wait_bcs:", 0) == 0);

        // Host KV append on layer 1 WHILE l1 is still in-flight!
        CHECK(stager.notify_kv_append(1) == b70::HostKvStageStatus::Ok);
        CHECK(!stager.metrics().staged_valid);
        // Releasing active lease with compute fence 401 records fence cleanly.
        CHECK(l1.arm_compute_fence(401u));
        l1.release();
    }

    // Re-acquiring layer 1 after append MUST wait_compute:401 AND re-copy fresh authoritative host KV!
    drv.event_log.clear();
    {
        b70::LayerStageLease l1_fresh;
        CHECK(stager.stage_or_reuse_layer({1, 101, 131072, layer0_bytes, ep0}, l1_fresh) ==
              b70::HostKvStageStatus::StagedFresh);
        CHECK(drv.event_log.size() == 3u);
        CHECK(drv.event_log[0] == "wait_compute:401");
        CHECK(drv.event_log[1].rfind("h2d:101->", 0) == 0);
        CHECK(stager.release_lease_with_compute_fence(l1_fresh, 402u) == b70::HostKvStageStatus::Ok);
    }

    // notify_kv_rollback(), notify_kv_reset(), bump_kv_epoch() MUST invalidate immediately & reject old epoch!
    const uint64_t ep1 = stager.notify_kv_rollback();
    CHECK(ep1 == ep0 + 1u);
    CHECK(!stager.metrics().staged_valid);
    {
        b70::LayerStageLease stale_l;
        CHECK(stager.stage_or_reuse_layer({1, 101, 131072, layer0_bytes, ep0}, stale_l) ==
              b70::HostKvStageStatus::StaleEpoch);
    }
    const uint64_t ep2 = stager.notify_kv_reset();
    CHECK(ep2 == ep1 + 1u);
    const uint64_t ep3 = stager.bump_kv_epoch();
    CHECK(ep3 == ep2 + 1u);

    // Shutdown waits on pending compute fence 402 BEFORE freeing GPU scratch!
    drv.event_log.clear();
    CHECK(stager.shutdown() == b70::HostKvStageStatus::Ok);
    CHECK(drv.event_log.size() == 2u);
    CHECK(drv.event_log[0] == "wait_compute:402");
    CHECK(drv.event_log[1].rfind("free_scratch_try:", 0) == 0);
    CHECK(drv.live_scratch_count() == 0u);
}

void test_rollbacks_free_retention_and_foreign_rejection() {
    FakeKvDriver drv;
    b70::HostKvLayerStager stager;
    b70::HostKvLayerStageConfig cfg{};
    cfg.enabled = true;
    cfg.max_scratch_bytes = 64ull << 20;

    // Alloc failures & pre-alloc fault injection -> 0 leaked handles.
    drv.inject_prealloc = true;
    CHECK(stager.configure(cfg, drv.make_backend()) == b70::HostKvStageStatus::AllocFailed);
    drv.inject_prealloc = false;
    drv.fail_alloc = true;
    CHECK(stager.configure(cfg, drv.make_backend()) == b70::HostKvStageStatus::GpuAllocFailed);
    drv.fail_alloc = false;
    drv.throw_alloc = true;
    CHECK(stager.configure(cfg, drv.make_backend()) == b70::HostKvStageStatus::GpuAllocFailed);
    drv.throw_alloc = false;
    CHECK(drv.live_scratch_count() == 0u);

    CHECK(stager.configure(cfg, drv.make_backend()) == b70::HostKvStageStatus::Ok);
    const uint64_t ep = stager.kv_epoch();

    // H2D failure & throw -> scratch remains unvalidated, 0 leases leaked.
    b70::LayerStageLease l;
    drv.fail_h2d = true;
    CHECK(stager.stage_or_reuse_layer({0, 10, 1024, 32ull << 20, ep}, l) == b70::HostKvStageStatus::H2DCopyFailed);
    drv.fail_h2d = false;
    drv.throw_h2d = true;
    CHECK(stager.stage_or_reuse_layer({0, 10, 1024, 32ull << 20, ep}, l) == b70::HostKvStageStatus::H2DCopyFailed);
    drv.throw_h2d = false;
    CHECK(!stager.metrics().staged_valid);

    // BCS wait failure & throw -> no lease returned, staged_valid=false.
    drv.fail_bcs = true;
    CHECK(stager.stage_or_reuse_layer({0, 10, 1024, 32ull << 20, ep}, l) == b70::HostKvStageStatus::BcsCopyFenceFailed);
    drv.fail_bcs = false;
    drv.throw_bcs = true;
    CHECK(stager.stage_or_reuse_layer({0, 10, 1024, 32ull << 20, ep}, l) == b70::HostKvStageStatus::BcsCopyFenceFailed);
    drv.throw_bcs = false;
    CHECK(!l.valid() && !stager.metrics().staged_valid);

    // Stage cleanly, release with compute fence 999, then inject compute-fence failure/throw on layer 1!
    CHECK(stager.stage_or_reuse_layer({0, 10, 1024, 32ull << 20, ep}, l) == b70::HostKvStageStatus::StagedFresh);
    const auto tok_valid = l.token();

    // Foreign-stager rejection with zero mutation!
    FakeKvDriver drv_b;
    b70::HostKvLayerStager stager_b;
    CHECK(stager_b.configure(cfg, drv_b.make_backend()) == b70::HostKvStageStatus::Ok);
    CHECK(stager_b.validate_lease(l) == b70::HostKvStageStatus::ForeignStagerHandle);
    CHECK(stager_b.validate_token(tok_valid) == b70::HostKvStageStatus::ForeignStagerHandle);
    CHECK(stager_b.release_lease_with_compute_fence(l, 77u) == b70::HostKvStageStatus::ForeignStagerHandle);
    CHECK(l.valid());
    CHECK(stager.validate_lease(l) == b70::HostKvStageStatus::Ok);
    CHECK(stager_b.metrics().foreign_handle_rejections == 3u);
    CHECK(stager_b.shutdown() == b70::HostKvStageStatus::Ok);

    CHECK(stager.release_lease_with_compute_fence(l, 999u) == b70::HostKvStageStatus::Ok);

    drv.fail_compute = true;
    CHECK(stager.stage_or_reuse_layer({1, 11, 1024, 32ull << 20, ep}, l) == b70::HostKvStageStatus::ComputeFenceFailed);
    drv.fail_compute = false;
    drv.throw_compute = true;
    CHECK(stager.stage_or_reuse_layer({1, 11, 1024, 32ull << 20, ep}, l) == b70::HostKvStageStatus::ComputeFenceFailed);
    drv.throw_compute = false;

    // Free failure/throw on shutdown retains GPU scratch handle fail-closed!
    drv.throw_free = true;
    CHECK(stager.shutdown() == b70::HostKvStageStatus::FreeFailedRetained);
    CHECK(stager.pending_gpu_free_handles().size() == 1u);
    CHECK(drv.live_scratch_count() == 1u);
    CHECK(stager.validate_token(tok_valid) == b70::HostKvStageStatus::StaleEpoch);

    // configure() refuses to overwrite backend while pending GPU free fails!
    CHECK(stager.configure(cfg, drv.make_backend()) == b70::HostKvStageStatus::FreeFailedRetained);
    CHECK(stager.pending_gpu_free_handles().size() == 1u);

    // Clear fault -> retry_pending_frees() reclaims handle cleanly!
    drv.throw_free = false;
    CHECK(stager.retry_pending_frees() == b70::HostKvStageStatus::Ok);
    CHECK(stager.pending_gpu_free_handles().empty());
    CHECK(drv.live_scratch_count() == 0u);
}

void test_concurrent_tsan_stress() {
    FakeKvDriver drv;
    b70::HostKvLayerStager stager;
    b70::HostKvLayerStageConfig cfg{};
    cfg.enabled = true;
    cfg.max_scratch_bytes = 64ull << 20;
    CHECK(stager.configure(cfg, drv.make_backend()) == b70::HostKvStageStatus::Ok);

    std::atomic<bool> stop{false};
    std::atomic<uint64_t> fence_gen{100};
    std::atomic<uint64_t> ok_ops{0};

    // 4 worker threads staging/reusing across 4 layers + occasional host-authoritative appends.
    std::vector<std::thread> workers;
    for (int t = 0; t < 4; ++t) {
        workers.emplace_back([&, t] {
            uint64_t iter = 0;
            while (!stop.load(std::memory_order_relaxed)) {
                const uint32_t layer = static_cast<uint32_t>((iter + static_cast<uint64_t>(t)) % 4u);
                const uint64_t ep = stager.kv_epoch();
                b70::LayerStageLease lease;
                auto st = stager.stage_or_reuse_layer({layer, 500u + layer, 8192, 16ull << 20, ep}, lease);
                if (st == b70::HostKvStageStatus::StagedFresh || st == b70::HostKvStageStatus::ReusedStaged) {
                    if (lease.valid()) {
                        (void)stager.validate_lease(lease);
                        const uint64_t f = fence_gen.fetch_add(1, std::memory_order_relaxed);
                        (void)stager.release_lease_with_compute_fence(lease, f);
                        ok_ops.fetch_add(1, std::memory_order_relaxed);
                    }
                }
                if ((iter % 17u) == 0u) {
                    (void)stager.notify_kv_append(layer);
                }
                ++iter;
            }
        });
    }

    // Lifecycle thread racing WaitForPinned configure() + notify_kv_rollback().
    std::thread life([&] {
        for (int i = 0; i < 10; ++i) {
            std::this_thread::yield();
            (void)stager.notify_kv_rollback();
            b70::HostKvLayerStageConfig c2 = cfg;
            c2.max_scratch_bytes = (i % 2 == 0) ? (32ull << 20) : (64ull << 20);
            auto st = stager.configure(c2, drv.make_backend(), b70::HostKvStageDrainMode::WaitForPinned);
            CHECK(st == b70::HostKvStageStatus::Ok);
        }
    });

    life.join();
    stop.store(true, std::memory_order_relaxed);
    for (auto& w : workers) w.join();

    CHECK(stager.shutdown(b70::HostKvStageDrainMode::WaitForPinned) == b70::HostKvStageStatus::Ok);
    CHECK(stager.metrics().active_leases == 0u);
    CHECK(stager.metrics().pending_gpu_frees == 0u);
    CHECK(drv.live_scratch_count() == 0u);
    CHECK(ok_ops.load() > 0u);
}

struct ThrowOnCopyH2D {
    using Fn = decltype(b70::HostKvLayerStageBackend::submit_h2d_copy);
    std::shared_ptr<std::atomic<bool>> arm_throw;
    Fn inner;

    ThrowOnCopyH2D(std::shared_ptr<std::atomic<bool>> arm, Fn fn)
        : arm_throw(std::move(arm)), inner(std::move(fn)) {}

    ThrowOnCopyH2D(const ThrowOnCopyH2D& other)
        : arm_throw(other.arm_throw), inner(other.inner) {
        if (arm_throw && arm_throw->load(std::memory_order_relaxed)) {
            throw std::bad_alloc();
        }
    }
    ThrowOnCopyH2D(ThrowOnCopyH2D&&) noexcept = default;
    ThrowOnCopyH2D& operator=(const ThrowOnCopyH2D&) = default;
    ThrowOnCopyH2D& operator=(ThrowOnCopyH2D&&) noexcept = default;

    bool operator()(uint64_t host_h, uint64_t gpu_h, uint64_t bytes, uint64_t& out_f) const {
        return inner(host_h, gpu_h, bytes, out_f);
    }
};

void test_partial_alloc_throwing_copy_and_aba_lease_seq() {
    // 1. Partial GPU scratch handle retention in configure() (return-false, throw, free-fail)!
    {
        FakeKvDriver drv;
        b70::HostKvLayerStager stager;
        b70::HostKvLayerStageConfig cfg{};
        cfg.enabled = true;
        cfg.max_scratch_bytes = 64ull << 20;

        drv.write_partial_scratch_handle_on_fail = true;
        drv.fail_alloc = true;
        CHECK(stager.configure(cfg, drv.make_backend()) == b70::HostKvStageStatus::GpuAllocFailed);
        CHECK(drv.live_scratch_count() == 0u);
        CHECK(stager.pending_gpu_free_handles().empty());

        drv.fail_alloc = false;
        drv.throw_alloc = true;
        CHECK(stager.configure(cfg, drv.make_backend()) == b70::HostKvStageStatus::GpuAllocFailed);
        CHECK(drv.live_scratch_count() == 0u);
        CHECK(stager.pending_gpu_free_handles().empty());

        drv.fail_free = true;
        CHECK(stager.configure(cfg, drv.make_backend()) == b70::HostKvStageStatus::GpuAllocFailed);
        CHECK(drv.live_scratch_count() == 1u);
        CHECK(stager.pending_gpu_free_handles().size() == 1u);

        drv.fail_free = false;
        drv.throw_alloc = false;
        drv.write_partial_scratch_handle_on_fail = false;
        CHECK(stager.retry_pending_frees() == b70::HostKvStageStatus::Ok);
        CHECK(drv.live_scratch_count() == 0u);
        CHECK(stager.pending_gpu_free_handles().empty());
    }

    // 2. Throwing std::function copy constructor in stage_or_reuse_layer(): zero leaked stage_op_in_flight!
    {
        FakeKvDriver drv;
        b70::HostKvLayerStager stager;
        b70::HostKvLayerStageConfig cfg{};
        cfg.enabled = true;
        cfg.max_scratch_bytes = 64ull << 20;

        auto arm = std::make_shared<std::atomic<bool>>(false);
        auto backend = drv.make_backend();
        backend.submit_h2d_copy = ThrowOnCopyH2D(arm, std::move(backend.submit_h2d_copy));
        CHECK(stager.configure(cfg, std::move(backend)) == b70::HostKvStageStatus::Ok);
        const uint64_t ep = stager.kv_epoch();

        arm->store(true, std::memory_order_relaxed);
        b70::LayerStageLease l_fail;
        CHECK(stager.stage_or_reuse_layer({0, 100, 4096, 16ull << 20, ep}, l_fail) ==
              b70::HostKvStageStatus::AllocFailed);
        CHECK(!l_fail.valid());
        CHECK(stager.metrics().alloc_failures == 1u);

        // Disarm -> immediate fresh stage & clean shutdown prove stage_op_in_flight was NOT leaked!
        arm->store(false, std::memory_order_relaxed);
        b70::LayerStageLease l_ok;
        CHECK(stager.stage_or_reuse_layer({0, 100, 4096, 16ull << 20, ep}, l_ok) ==
              b70::HostKvStageStatus::StagedFresh);
        CHECK(stager.release_lease_with_compute_fence(l_ok, 88u) == b70::HostKvStageStatus::Ok);
        CHECK(stager.shutdown() == b70::HostKvStageStatus::Ok);
        CHECK(drv.live_scratch_count() == 0u);
    }

    // 3. Monotonic lease_seq ABA guard on LayerStageToken across same-epoch scratch/layer reuse!
    {
        FakeKvDriver drv;
        b70::HostKvLayerStager stager;
        b70::HostKvLayerStageConfig cfg{};
        cfg.enabled = true;
        cfg.max_scratch_bytes = 64ull << 20;
        CHECK(stager.configure(cfg, drv.make_backend()) == b70::HostKvStageStatus::Ok);
        const uint64_t ep = stager.kv_epoch();

        b70::LayerStageLease l1;
        CHECK(stager.stage_or_reuse_layer({0, 100, 4096, 16ull << 20, ep}, l1) ==
              b70::HostKvStageStatus::StagedFresh);
        const auto tok1 = l1.token();
        CHECK(tok1.valid());
        CHECK(stager.validate_token(tok1) == b70::HostKvStageStatus::Ok);
        CHECK(stager.release_lease_with_compute_fence(l1, 91u) == b70::HostKvStageStatus::Ok);
        // Released token with no active lease MUST fail validation immediately!
        CHECK(stager.validate_token(tok1) == b70::HostKvStageStatus::InvalidHandle);

        // Reuse exact same layer 0, gpu_scratch_handle, config_epoch, kv_epoch -> new lease_seq!
        b70::LayerStageLease l2;
        CHECK(stager.stage_or_reuse_layer({0, 100, 4096, 16ull << 20, ep}, l2) ==
              b70::HostKvStageStatus::ReusedStaged);
        const auto tok2 = l2.token();
        CHECK(tok2.config_epoch == tok1.config_epoch);
        CHECK(tok2.kv_epoch == tok1.kv_epoch);
        CHECK(tok2.layer_id == tok1.layer_id);
        CHECK(tok2.gpu_scratch_handle == tok1.gpu_scratch_handle);
        CHECK(tok2.lease_seq != tok1.lease_seq);

        // Old token MUST be rejected by lease_seq ABA guard while new token passes!
        CHECK(stager.validate_token(tok1) == b70::HostKvStageStatus::InvalidHandle);
        CHECK(stager.validate_token(tok2) == b70::HostKvStageStatus::Ok);

        CHECK(stager.release_lease_with_compute_fence(l2, 92u) == b70::HostKvStageStatus::Ok);
        CHECK(stager.shutdown() == b70::HostKvStageStatus::Ok);
        CHECK(drv.live_scratch_count() == 0u);
    }
}

void test_partial_bcs_fence_quarantine() {
    FakeKvDriver drv;
    b70::HostKvLayerStager stager;
    b70::HostKvLayerStageConfig cfg{};
    cfg.enabled = true;
    cfg.max_scratch_bytes = 64ull << 20;
    CHECK(stager.configure(cfg, drv.make_backend()) == b70::HostKvStageStatus::Ok);
    const uint64_t ep = stager.kv_epoch();

    // (a) submit_h2d_copy writes nonzero bcs_fence_id then returns false -> scratch quarantined!
    drv.write_partial_bcs_fence_on_h2d_fail = true;
    drv.fail_h2d = true;
    b70::LayerStageLease l;
    CHECK(stager.stage_or_reuse_layer({0, 100, 4096, 16ull << 20, ep}, l) ==
          b70::HostKvStageStatus::H2DCopyFailed);
    CHECK(!l.valid() && !stager.metrics().staged_valid);

    // Pause BCS completion: next stage MUST NOT overwrite scratch & shutdown MUST NOT free scratch!
    drv.fail_h2d = false;
    drv.write_partial_bcs_fence_on_h2d_fail = false;
    drv.fail_bcs = true;
    drv.event_log.clear();
    CHECK(stager.stage_or_reuse_layer({1, 101, 4096, 16ull << 20, ep}, l) ==
          b70::HostKvStageStatus::BcsCopyFenceFailed);
    CHECK(drv.event_log.size() == 1u && drv.event_log[0].rfind("wait_bcs:", 0) == 0);
    CHECK(stager.shutdown() == b70::HostKvStageStatus::BcsCopyFenceFailed);
    CHECK(drv.live_scratch_count() == 1u);

    // Unpause BCS completion: next stage drains prior partial fence strictly BEFORE fresh H2D!
    drv.fail_bcs = false;
    drv.event_log.clear();
    CHECK(stager.stage_or_reuse_layer({1, 101, 4096, 16ull << 20, ep}, l) ==
          b70::HostKvStageStatus::StagedFresh);
    CHECK(drv.event_log.size() == 3u);
    CHECK(drv.event_log[0].rfind("wait_bcs:", 0) == 0);
    CHECK(drv.event_log[1].rfind("h2d:101->", 0) == 0);
    CHECK(drv.event_log[2].rfind("wait_bcs:", 0) == 0);
    l.release();

    // (b) submit_h2d_copy writes nonzero bcs_fence_id then throws -> shutdown blocked until drained!
    drv.write_partial_bcs_fence_on_h2d_fail = true;
    drv.throw_h2d = true;
    CHECK(stager.stage_or_reuse_layer({2, 102, 4096, 16ull << 20, ep}, l) ==
          b70::HostKvStageStatus::H2DCopyFailed);
    drv.throw_h2d = false;
    drv.write_partial_bcs_fence_on_h2d_fail = false;
    drv.fail_bcs = true;
    CHECK(stager.shutdown() == b70::HostKvStageStatus::BcsCopyFenceFailed);
    CHECK(drv.live_scratch_count() == 1u);

    drv.fail_bcs = false;
    drv.event_log.clear();
    CHECK(stager.shutdown() == b70::HostKvStageStatus::Ok);
    CHECK(drv.event_log.size() == 2u);
    CHECK(drv.event_log[0].rfind("wait_bcs:", 0) == 0);
    CHECK(drv.event_log[1].rfind("free_scratch_try:", 0) == 0);
    CHECK(drv.live_scratch_count() == 0u);
}

} // namespace

int main() {
    test_default_off_and_env_parser();
    test_layer_once_reuse_fences_and_host_invalidation();
    test_rollbacks_free_retention_and_foreign_rejection();
    test_concurrent_tsan_stress();
    test_partial_alloc_throwing_copy_and_aba_lease_seq();
    test_partial_bcs_fence_quarantine();

    const int checks = g_checks.load();
    const int fails = g_failures.load();
    std::printf("test_host_kv_layer_stage_670_cpu: %d/%d checks passed\n",
                checks - fails, checks);
    return (fails == 0) ? 0 : 1;
}
