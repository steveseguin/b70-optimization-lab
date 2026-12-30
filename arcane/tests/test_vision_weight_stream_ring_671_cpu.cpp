// CPU-only adversarial & TSan gate for Vision Weight Streaming Double-Buffered Ring (#671 Stage 1).
// Verifies:
//   1. Default-OFF strict opt-in env parser + bounded geometry & overflow-checked ring config.
//   2. Fail-closed oversize layer refusal (layer_bytes > slot_bytes) & host budget refusal
//      BEFORE allocating a single byte.
//   3. Strict double-buffered producer/consumer fence ordering:
//        - WaitBcsCopyDoneFn MUST execute before consumer acquires ScratchSlotLease.
//        - WaitComputeDoneFn MUST execute before producer overwrites a ComputePending slot
//          (proving zero overwrite-before-compute-reads-done!).
//   4. Move-only RAII ScratchSlotLease pinning:
//        - Active InCompute slot CANNOT be overwritten; when all slots are pinned,
//          prefetch_layer returns RingBusyAllSlotsPinned with 0 DMA submissions.
//        - Both explicit release_lease_with_compute_fence() AND armed RAII unwind enforce
//          ComputePending fence wait; unarmed RAII unwind frees slot cleanly.
//   5. Fail-closed atomic rollback on H2D failure/throw, WaitComputeDone failure/throw,
//      WaitBcsCopyDone failure/throw, partial GPU slot alloc failure/throw, host alloc
//      failure/throw, and pre-alloc fault injection.
//   6. Fail-closed free retention (pending_gpu_frees / pending_host_frees), configure()
//      backend-overwrite refusal, and retry_pending_frees() recovery.
//   7. Foreign-ring & stale-epoch handle/token rejection with zero state mutations.
//   8. Multi-threaded TSan stress: concurrent producer/consumer double-buffered pipeline +
//      WaitForPinned configure()/shutdown() serialized via lifecycle_mu_ with 0 handle leaks.

#include "runtime/vision_weight_stream_ring.hpp"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <limits>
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

struct FakeStreamDriver {
    std::mutex mu;
    uint64_t next_gpu_h = 1000;
    uint64_t next_host_h = 5000;
    uint64_t next_bcs_fence = 9000;
    std::unordered_set<uint64_t> live_gpu_handles;
    std::unordered_set<uint64_t> live_host_handles;
    std::vector<std::string> event_log;

    int fail_gpu_alloc_on_slot = -1;
    bool throw_gpu_alloc = false;
    bool write_partial_gpu_handle_on_fail = false;
    bool fail_host_alloc = false;
    bool throw_host_alloc = false;
    bool write_partial_host_handle_on_fail = false;
    bool fail_h2d = false;
    bool throw_h2d = false;
    bool write_partial_bcs_fence_on_h2d_fail = false;
    bool fail_bcs_wait = false;
    bool throw_bcs_wait = false;
    bool fail_compute_wait = false;
    bool throw_compute_wait = false;
    bool fail_gpu_free = false;
    bool throw_gpu_free = false;
    bool fail_host_free = false;
    bool throw_host_free = false;
    bool inject_alloc_fail = false;

    b70::VisionStreamBackend make_backend() {
        b70::VisionStreamBackend b{};
        b.alloc_gpu_slot = [this](uint32_t idx, uint64_t bytes, uint64_t& out_h) -> bool {
            std::lock_guard<std::mutex> lk(mu);
            if (static_cast<int>(idx) == fail_gpu_alloc_on_slot) {
                if (write_partial_gpu_handle_on_fail) {
                    const uint64_t h = ++next_gpu_h;
                    live_gpu_handles.insert(h);
                    event_log.push_back("partial_alloc_gpu:" + std::to_string(idx) + ":" + std::to_string(h));
                    out_h = h;
                }
                if (throw_gpu_alloc) throw std::runtime_error("injected gpu alloc throw");
                return false;
            }
            const uint64_t h = ++next_gpu_h;
            live_gpu_handles.insert(h);
            event_log.push_back("alloc_gpu:" + std::to_string(idx) + ":" + std::to_string(bytes));
            out_h = h;
            return true;
        };
        b.free_gpu_slot = [this](uint32_t idx, uint64_t h) -> bool {
            std::lock_guard<std::mutex> lk(mu);
            event_log.push_back("free_gpu_try:" + std::to_string(idx) + ":" + std::to_string(h));
            if (throw_gpu_free) throw std::runtime_error("injected gpu free throw");
            if (fail_gpu_free) return false;
            auto it = live_gpu_handles.find(h);
            if (it == live_gpu_handles.end()) return false;
            live_gpu_handles.erase(it);
            return true;
        };
        b.alloc_pinned_host = [this](uint64_t layer_id, uint64_t bytes, uint64_t& out_h) -> bool {
            std::lock_guard<std::mutex> lk(mu);
            if (throw_host_alloc || fail_host_alloc) {
                if (write_partial_host_handle_on_fail) {
                    const uint64_t h = ++next_host_h;
                    live_host_handles.insert(h);
                    event_log.push_back("partial_alloc_host:" + std::to_string(layer_id) + ":" + std::to_string(h));
                    out_h = h;
                }
                if (throw_host_alloc) throw std::runtime_error("injected host alloc throw");
                return false;
            }
            const uint64_t h = ++next_host_h;
            live_host_handles.insert(h);
            event_log.push_back("alloc_host:" + std::to_string(layer_id) + ":" + std::to_string(bytes));
            out_h = h;
            return true;
        };
        b.free_pinned_host = [this](uint64_t layer_id, uint64_t h) -> bool {
            std::lock_guard<std::mutex> lk(mu);
            event_log.push_back("free_host_try:" + std::to_string(layer_id) + ":" + std::to_string(h));
            if (throw_host_free) throw std::runtime_error("injected host free throw");
            if (fail_host_free) return false;
            auto it = live_host_handles.find(h);
            if (it == live_host_handles.end()) return false;
            live_host_handles.erase(it);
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
            if (live_host_handles.count(host_h) == 0 || live_gpu_handles.count(gpu_h) == 0) return false;
            out_fence = ++next_bcs_fence;
            return true;
        };
        b.wait_bcs_copy_done = [this](uint64_t fence_id) -> bool {
            std::lock_guard<std::mutex> lk(mu);
            event_log.push_back("wait_bcs:" + std::to_string(fence_id));
            if (throw_bcs_wait) throw std::runtime_error("injected bcs wait throw");
            return !fail_bcs_wait;
        };
        b.wait_compute_done = [this](uint64_t fence_id) -> bool {
            std::lock_guard<std::mutex> lk(mu);
            event_log.push_back("wait_compute:" + std::to_string(fence_id));
            if (throw_compute_wait) throw std::runtime_error("injected compute wait throw");
            return !fail_compute_wait;
        };
        b.inject_prealloc_failure = [this]() -> bool {
            std::lock_guard<std::mutex> lk(mu);
            return inject_alloc_fail;
        };
        return b;
    }

    size_t live_gpu_count() {
        std::lock_guard<std::mutex> lk(mu);
        return live_gpu_handles.size();
    }
    size_t live_host_count() {
        std::lock_guard<std::mutex> lk(mu);
        return live_host_handles.size();
    }
};

void test_default_off_and_env_config() {
    b70::VisionWeightStreamRing ring;
    CHECK(!ring.enabled());
    CHECK(ring.metrics().gpu_scratch_bytes == 0u);
    CHECK(ring.register_host_slab(1, 1024) == b70::VisionStreamStatus::Disabled);
    uint32_t slot = 99;
    CHECK(ring.prefetch_layer(1, slot) == b70::VisionStreamStatus::Disabled);

    // Pure env parser: strictly default-OFF.
    {
        auto c0 = b70::parse_vision_weight_stream_ring_env(nullptr, nullptr, nullptr, nullptr);
        CHECK(!c0.enabled && !c0.invalid_env && c0.slot_count == 2u &&
              c0.slot_bytes == (32ull << 20) && c0.max_scratch_bytes == (64ull << 20));
        auto c1 = b70::parse_vision_weight_stream_ring_env("0", "2", "26", "52");
        CHECK(!c1.enabled && !c1.invalid_env);
        auto c2 = b70::parse_vision_weight_stream_ring_env(" 1 ", " 2 ", " 28 ", " 64 ");
        CHECK(c2.enabled && !c2.invalid_env && c2.slot_count == 2u &&
              c2.slot_bytes == (28ull << 20) && c2.max_scratch_bytes == (64ull << 20));
    }
    // Invalid env tokens & oversize ring totals fail closed!
    {
        auto b1 = b70::parse_vision_weight_stream_ring_env("yesplease", nullptr, nullptr, nullptr);
        CHECK(!b1.enabled && b1.invalid_env);
        auto b2 = b70::parse_vision_weight_stream_ring_env("1", "0", "32", "64");
        CHECK(!b2.enabled && b2.invalid_env);
        auto b3 = b70::parse_vision_weight_stream_ring_env("1", "2", "40", "64"); // 80 MiB > 64 MiB!
        CHECK(!b3.enabled && b3.invalid_env);
        auto b4 = b70::parse_vision_weight_stream_ring_env("1", "2", "32", "512"); // > 256 MiB hard cap!
        CHECK(!b4.enabled && b4.invalid_env);
    }

    // Invalid configs fail closed on configure().
    FakeStreamDriver drv;
    b70::VisionStreamRingConfig bad{};
    bad.enabled = true;
    bad.slot_count = 2;
    bad.slot_bytes = 36ull << 20;
    bad.max_scratch_bytes = 64ull << 20; // 72 MiB > 64 MiB!
    bad.max_pinned_host_bytes = 256ull << 20;
    CHECK(ring.configure(bad, drv.make_backend()) == b70::VisionStreamStatus::InvalidConfig);
    bad.slot_bytes = std::numeric_limits<uint64_t>::max(); // overflow check!
    CHECK(ring.configure(bad, drv.make_backend()) == b70::VisionStreamStatus::InvalidConfig);
    bad.slot_bytes = 32ull << 20;
    bad.max_pinned_host_bytes = 0; // unbounded pinned host refused!
    CHECK(ring.configure(bad, drv.make_backend()) == b70::VisionStreamStatus::InvalidConfig);
    bad.max_pinned_host_bytes = 128ull << 20;
    CHECK(ring.configure(bad, b70::VisionStreamBackend{}) == b70::VisionStreamStatus::InvalidConfig);
    CHECK(drv.live_gpu_count() == 0u);
}

void test_oversize_layer_and_host_budget_refusal() {
    FakeStreamDriver drv;
    b70::VisionWeightStreamRing ring;
    b70::VisionStreamRingConfig cfg{};
    cfg.enabled = true;
    cfg.slot_count = 2;
    cfg.slot_bytes = 32ull << 20;        // 32 MiB per slot
    cfg.max_scratch_bytes = 64ull << 20; // 64 MiB bounded double buffer
    cfg.max_pinned_host_bytes = 40ull << 20;
    CHECK(ring.configure(cfg, drv.make_backend()) == b70::VisionStreamStatus::Ok);
    CHECK(ring.metrics().gpu_scratch_bytes == (64ull << 20));
    CHECK(drv.live_gpu_count() == 2u);

    // Oversize layer (e.g. unsplit 52 MiB BF16 mm.2.weight > 32 MiB slot!) MUST fail closed with 0 host alloc!
    CHECK(ring.register_host_slab(100, 52ull << 20) == b70::VisionStreamStatus::LayerOversize);
    CHECK(drv.live_host_count() == 0u);
    CHECK(ring.metrics().oversize_rejections == 1u);

    // Valid 26 MiB layer (BF16 ffn_up or row-strip mm.2 half) succeeds.
    CHECK(ring.register_host_slab(1, 26ull << 20) == b70::VisionStreamStatus::Ok);
    CHECK(drv.live_host_count() == 1u);
    CHECK(ring.metrics().pinned_host_bytes == (26ull << 20));

    // Duplicate layer_id rejected with 0 alloc.
    CHECK(ring.register_host_slab(1, 14ull << 20) == b70::VisionStreamStatus::DuplicateLayer);
    CHECK(drv.live_host_count() == 1u);

    // Second 26 MiB layer exceeds 40 MiB pinned host cap -> HostBudgetExceeded with 0 alloc!
    CHECK(ring.register_host_slab(2, 26ull << 20) == b70::VisionStreamStatus::HostBudgetExceeded);
    CHECK(drv.live_host_count() == 1u);
    CHECK(ring.metrics().host_budget_rejections == 1u);

    // 14 MiB layer (Q8_0 ffn_down) fits exactly inside remaining 14 MiB!
    CHECK(ring.register_host_slab(2, 14ull << 20) == b70::VisionStreamStatus::Ok);
    CHECK(ring.metrics().pinned_host_bytes == (40ull << 20));
    CHECK(drv.live_host_count() == 2u);

    CHECK(ring.shutdown() == b70::VisionStreamStatus::Ok);
    CHECK(drv.live_gpu_count() == 0u);
    CHECK(drv.live_host_count() == 0u);
}

void test_double_buffer_fences_and_pinned_slot_protection() {
    FakeStreamDriver drv;
    b70::VisionWeightStreamRing ring;
    b70::VisionStreamRingConfig cfg{};
    cfg.enabled = true;
    cfg.slot_count = 2;
    cfg.slot_bytes = 32ull << 20;
    cfg.max_scratch_bytes = 64ull << 20;
    cfg.max_pinned_host_bytes = 128ull << 20;
    CHECK(ring.configure(cfg, drv.make_backend()) == b70::VisionStreamStatus::Ok);

    for (uint64_t l = 1; l <= 4; ++l) {
        CHECK(ring.register_host_slab(l, 16ull << 20) == b70::VisionStreamStatus::Ok);
    }

    // Prefetch layer 1 into slot 0 and layer 2 into slot 1.
    uint32_t s1 = 99, s2 = 99, s3 = 99;
    CHECK(ring.prefetch_layer(1, s1) == b70::VisionStreamStatus::Ok);
    CHECK(s1 == 0u);
    CHECK(ring.prefetch_layer(2, s2) == b70::VisionStreamStatus::Ok);
    CHECK(s2 == 1u);

    // Both slots are Ready -> prefetching layer 3 MUST refuse (RingBusyAllSlotsPinned)!
    CHECK(ring.prefetch_layer(3, s3) == b70::VisionStreamStatus::RingBusyAllSlotsPinned);
    CHECK(ring.metrics().ring_busy_rejections == 1u);

    // Acquire layer 1 (waits BCS copy fence!) and layer 2 -> both now pinned InCompute!
    b70::ScratchSlotLease lease1, lease2;
    CHECK(ring.acquire_ready_slot(1, lease1) == b70::VisionStreamStatus::Ok);
    CHECK(lease1.valid() && lease1.slot_index() == 0u && lease1.layer_id() == 1u);
    CHECK(ring.acquire_ready_slot(2, lease2) == b70::VisionStreamStatus::Ok);
    CHECK(lease2.valid() && lease2.slot_index() == 1u && lease2.layer_id() == 2u);
    CHECK(ring.metrics().bcs_fences_waited == 2u);

    // While both leases are pinned, prefetch MUST fail closed AND shutdown(FailIfPinned) MUST refuse!
    CHECK(ring.prefetch_layer(3, s3) == b70::VisionStreamStatus::RingBusyAllSlotsPinned);
    CHECK(ring.shutdown(b70::VisionStreamDrainMode::FailIfPinned) == b70::VisionStreamStatus::BusyActiveLeases);
    CHECK(ring.enabled());

    // Release lease1 with explicit compute_fence_id=777 (zero fence rejected!).
    CHECK(ring.release_lease_with_compute_fence(lease1, 0u) == b70::VisionStreamStatus::InvalidFence);
    CHECK(lease1.valid());
    CHECK(ring.release_lease_with_compute_fence(lease1, 777u) == b70::VisionStreamStatus::Ok);
    CHECK(!lease1.valid());

    // Prefetch layer 3 into slot 0 -> MUST call wait_compute_done(777) STRICTLY BEFORE h2d copy!
    drv.event_log.clear();
    CHECK(ring.prefetch_layer(3, s3) == b70::VisionStreamStatus::Ok);
    CHECK(s3 == 0u);
    CHECK(drv.event_log.size() == 2u);
    CHECK(drv.event_log[0] == "wait_compute:777");
    CHECK(drv.event_log[1].rfind("h2d:", 0) == 0);
    CHECK(ring.metrics().compute_fences_waited == 1u);

    // Arm compute_fence_id=888 on lease2 and let RAII destructor unwind -> slot 1 enters ComputePending(888)!
    CHECK(lease2.arm_compute_fence(888u));
    lease2.release();
    drv.event_log.clear();
    uint32_t s4 = 99;
    CHECK(ring.prefetch_layer(4, s4) == b70::VisionStreamStatus::Ok);
    CHECK(s4 == 1u);
    CHECK(drv.event_log.size() == 2u);
    CHECK(drv.event_log[0] == "wait_compute:888");
    CHECK(drv.event_log[1].rfind("h2d:", 0) == 0);

    // Acquire layer 3 and unwind unarmed (no compute submitted) -> slot 0 becomes Free directly!
    {
        b70::ScratchSlotLease lease3;
        CHECK(ring.acquire_ready_slot(3, lease3) == b70::VisionStreamStatus::Ok);
    }
    // Shutdown drains remaining Ready BCS fence on slot 1 (layer 4) before freeing all handles!
    drv.event_log.clear();
    CHECK(ring.shutdown() == b70::VisionStreamStatus::Ok);
    CHECK(!drv.event_log.empty());
    CHECK(drv.event_log[0].rfind("wait_bcs:", 0) == 0);
    CHECK(drv.live_gpu_count() == 0u);
    CHECK(drv.live_host_count() == 0u);
}

void test_atomic_rollbacks_and_pending_free_retention() {
    FakeStreamDriver drv;
    b70::VisionWeightStreamRing ring;
    b70::VisionStreamRingConfig cfg{};
    cfg.enabled = true;
    cfg.slot_count = 3;
    cfg.slot_bytes = 16ull << 20;
    cfg.max_scratch_bytes = 48ull << 20;
    cfg.max_pinned_host_bytes = 64ull << 20;

    // 1. Partial GPU slot allocation failure (slot 2 throws) -> slots 0 and 1 rolled back cleanly!
    drv.fail_gpu_alloc_on_slot = 2;
    drv.throw_gpu_alloc = true;
    CHECK(ring.configure(cfg, drv.make_backend()) == b70::VisionStreamStatus::GpuAllocFailed);
    CHECK(!ring.enabled());
    CHECK(drv.live_gpu_count() == 0u);
    drv.fail_gpu_alloc_on_slot = -1;
    drv.throw_gpu_alloc = false;

    // 2. Pre-alloc fault injection on configure() -> 0 GPU allocs!
    drv.inject_alloc_fail = true;
    CHECK(ring.configure(cfg, drv.make_backend()) == b70::VisionStreamStatus::AllocFailed);
    CHECK(drv.live_gpu_count() == 0u);
    drv.inject_alloc_fail = false;

    // Configure cleanly with 2 slots.
    cfg.slot_count = 2;
    CHECK(ring.configure(cfg, drv.make_backend()) == b70::VisionStreamStatus::Ok);

    // 3. Host slab alloc failure/throw -> 0 leaked host bytes or slabs.
    drv.fail_host_alloc = true;
    CHECK(ring.register_host_slab(1, 8ull << 20) == b70::VisionStreamStatus::HostAllocFailed);
    drv.fail_host_alloc = false;
    drv.throw_host_alloc = true;
    CHECK(ring.register_host_slab(1, 8ull << 20) == b70::VisionStreamStatus::HostAllocFailed);
    drv.throw_host_alloc = false;
    CHECK(ring.metrics().pinned_host_bytes == 0u);
    CHECK(drv.live_host_count() == 0u);

    CHECK(ring.register_host_slab(1, 8ull << 20) == b70::VisionStreamStatus::Ok);
    CHECK(ring.register_host_slab(2, 8ull << 20) == b70::VisionStreamStatus::Ok);

    // 4. H2D copy failure & throw -> slot rolls back to Free cleanly.
    uint32_t s = 99;
    drv.fail_h2d = true;
    CHECK(ring.prefetch_layer(1, s) == b70::VisionStreamStatus::H2DCopyFailed);
    drv.fail_h2d = false;
    drv.throw_h2d = true;
    CHECK(ring.prefetch_layer(1, s) == b70::VisionStreamStatus::H2DCopyFailed);
    drv.throw_h2d = false;
    CHECK(ring.metrics().h2d_copy_failures == 2u);
    CHECK(ring.metrics().h2d_copy_exceptions == 1u);

    // 5. Prefetch layer 1 succeeds; BCS wait failure & throw roll slot back to Ready!
    CHECK(ring.prefetch_layer(1, s) == b70::VisionStreamStatus::Ok);
    b70::ScratchSlotLease l1;
    drv.fail_bcs_wait = true;
    CHECK(ring.acquire_ready_slot(1, l1) == b70::VisionStreamStatus::BcsCopyFenceFailed);
    drv.fail_bcs_wait = false;
    drv.throw_bcs_wait = true;
    CHECK(ring.acquire_ready_slot(1, l1) == b70::VisionStreamStatus::BcsCopyFenceFailed);
    drv.throw_bcs_wait = false;
    CHECK(!l1.valid());
    // Retry succeeds because slot stayed Ready!
    CHECK(ring.acquire_ready_slot(1, l1) == b70::VisionStreamStatus::Ok);
    CHECK(ring.release_lease_with_compute_fence(l1, 555u) == b70::VisionStreamStatus::Ok);

    // 6. Compute fence failure & throw on slot reuse (use 1-slot ring or fill slot 1 first).
    CHECK(ring.prefetch_layer(2, s) == b70::VisionStreamStatus::Ok); // takes slot 1 (Free)
    CHECK(ring.register_host_slab(3, 8ull << 20) == b70::VisionStreamStatus::Ok);
    drv.fail_compute_wait = true;
    CHECK(ring.prefetch_layer(3, s) == b70::VisionStreamStatus::ComputeFenceFailed); // slot 0 ComputePending(555)
    drv.fail_compute_wait = false;
    drv.throw_compute_wait = true;
    CHECK(ring.prefetch_layer(3, s) == b70::VisionStreamStatus::ComputeFenceFailed);
    drv.throw_compute_wait = false;
    CHECK(ring.metrics().compute_fence_failures == 2u);
    CHECK(ring.metrics().compute_fence_exceptions == 1u);

    // 7. Fail-closed free retention on shutdown() when GPU/host frees throw -> retained, NOT leaked!
    drv.throw_gpu_free = true;
    drv.throw_host_free = true;
    CHECK(ring.shutdown() == b70::VisionStreamStatus::FreeFailedRetained);
    CHECK(ring.pending_gpu_free_handles().size() == 2u);
    CHECK(ring.pending_host_free_handles().size() == 3u);
    CHECK(drv.live_gpu_count() == 2u);
    CHECK(drv.live_host_count() == 3u);

    // configure() MUST refuse to overwrite backend while pending frees still fail!
    CHECK(ring.configure(cfg, drv.make_backend()) == b70::VisionStreamStatus::FreeFailedRetained);
    CHECK(ring.pending_gpu_free_handles().size() == 2u);
    CHECK(ring.pending_host_free_handles().size() == 3u);

    // Clear faults -> retry_pending_frees() reclaims every single GPU and host handle!
    drv.throw_gpu_free = false;
    drv.throw_host_free = false;
    CHECK(ring.retry_pending_frees() == b70::VisionStreamStatus::Ok);
    CHECK(ring.pending_gpu_free_handles().empty());
    CHECK(ring.pending_host_free_handles().empty());
    CHECK(drv.live_gpu_count() == 0u);
    CHECK(drv.live_host_count() == 0u);
}

void test_foreign_ring_and_stale_epoch_rejection() {
    FakeStreamDriver drv_a, drv_b;
    b70::VisionWeightStreamRing ring_a, ring_b;
    b70::VisionStreamRingConfig cfg{};
    cfg.enabled = true;
    cfg.slot_count = 2;
    cfg.slot_bytes = 16ull << 20;
    cfg.max_scratch_bytes = 32ull << 20;
    cfg.max_pinned_host_bytes = 32ull << 20;
    CHECK(ring_a.configure(cfg, drv_a.make_backend()) == b70::VisionStreamStatus::Ok);
    CHECK(ring_b.configure(cfg, drv_b.make_backend()) == b70::VisionStreamStatus::Ok);

    CHECK(ring_a.register_host_slab(1, 8ull << 20) == b70::VisionStreamStatus::Ok);
    uint32_t s = 99;
    CHECK(ring_a.prefetch_layer(1, s) == b70::VisionStreamStatus::Ok);
    b70::ScratchSlotLease lease_a;
    CHECK(ring_a.acquire_ready_slot(1, lease_a) == b70::VisionStreamStatus::Ok);
    const auto tok_a = lease_a.token();

    // Cross-ring validation and release MUST fail closed with ZERO mutation to lease_a!
    CHECK(ring_b.validate_lease(lease_a) == b70::VisionStreamStatus::ForeignRingHandle);
    CHECK(ring_b.validate_token(tok_a) == b70::VisionStreamStatus::ForeignRingHandle);
    CHECK(ring_b.release_lease_with_compute_fence(lease_a, 42u) == b70::VisionStreamStatus::ForeignRingHandle);
    CHECK(lease_a.valid());
    CHECK(ring_a.validate_lease(lease_a) == b70::VisionStreamStatus::Ok);
    CHECK(ring_b.metrics().foreign_handle_rejections == 3u);

    // Release lease_a, shutdown ring_a (bumps epoch), then verify stale token rejected!
    CHECK(ring_a.release_lease_with_compute_fence(lease_a, 42u) == b70::VisionStreamStatus::Ok);
    CHECK(ring_a.shutdown() == b70::VisionStreamStatus::Ok);
    CHECK(ring_a.validate_token(tok_a) == b70::VisionStreamStatus::StaleEpoch);
    CHECK(ring_a.metrics().stale_epoch_rejections == 1u);

    CHECK(ring_b.shutdown() == b70::VisionStreamStatus::Ok);
    CHECK(drv_a.live_gpu_count() == 0u && drv_a.live_host_count() == 0u);
    CHECK(drv_b.live_gpu_count() == 0u && drv_b.live_host_count() == 0u);
}

void test_concurrent_tsan_stress() {
    FakeStreamDriver drv;
    b70::VisionWeightStreamRing ring;
    b70::VisionStreamRingConfig cfg{};
    cfg.enabled = true;
    cfg.slot_count = 2;
    cfg.slot_bytes = 16ull << 20;
    cfg.max_scratch_bytes = 32ull << 20;
    cfg.max_pinned_host_bytes = 128ull << 20;
    CHECK(ring.configure(cfg, drv.make_backend()) == b70::VisionStreamStatus::Ok);

    std::atomic<bool> stop{false};
    std::atomic<uint64_t> fence_gen{100};
    std::atomic<uint64_t> completed_steps{0};

    // 4 worker threads running register + prefetch + acquire + validate + release_with_compute_fence.
    std::vector<std::thread> workers;
    for (int t = 0; t < 4; ++t) {
        workers.emplace_back([&, t] {
            uint64_t iter = 0;
            while (!stop.load(std::memory_order_relaxed)) {
                const uint64_t layer = ((iter + static_cast<uint64_t>(t)) % 6u) + 1u;
                (void)ring.register_host_slab(layer, 8ull << 20);
                uint32_t slot = 0;
                auto pst = ring.prefetch_layer(layer, slot);
                if (pst == b70::VisionStreamStatus::Ok) {
                    b70::ScratchSlotLease lease;
                    if (ring.acquire_ready_slot(layer, lease) == b70::VisionStreamStatus::Ok && lease.valid()) {
                        (void)ring.validate_lease(lease);
                        const uint64_t f = fence_gen.fetch_add(1, std::memory_order_relaxed);
                        (void)ring.release_lease_with_compute_fence(lease, f);
                        completed_steps.fetch_add(1, std::memory_order_relaxed);
                    }
                }
                ++iter;
            }
        });
    }

    // Lifecycle thread racing WaitForPinned configure() serialized via lifecycle_mu_.
    std::thread life([&] {
        for (int i = 0; i < 10; ++i) {
            std::this_thread::yield();
            b70::VisionStreamRingConfig c2 = cfg;
            c2.slot_count = (i % 2 == 0) ? 2u : 3u;
            c2.max_scratch_bytes = 48ull << 20;
            auto st = ring.configure(c2, drv.make_backend(), b70::VisionStreamDrainMode::WaitForPinned);
            CHECK(st == b70::VisionStreamStatus::Ok);
        }
    });

    life.join();
    stop.store(true, std::memory_order_relaxed);
    for (auto& w : workers) w.join();

    CHECK(ring.shutdown(b70::VisionStreamDrainMode::WaitForPinned) == b70::VisionStreamStatus::Ok);
    const auto m = ring.metrics();
    CHECK(m.active_leases == 0u);
    CHECK(m.pending_gpu_frees == 0u);
    CHECK(m.pending_host_frees == 0u);
    CHECK(m.registered_slabs == 0u);
    CHECK(m.pinned_host_bytes == 0u);
    CHECK(drv.live_gpu_count() == 0u);
    CHECK(drv.live_host_count() == 0u);
    CHECK(completed_steps.load() > 0u);
}

struct ThrowOnCopyHostAlloc {
    using Fn = decltype(b70::VisionStreamBackend::alloc_pinned_host);
    std::shared_ptr<std::atomic<bool>> arm_throw;
    Fn inner;

    ThrowOnCopyHostAlloc(std::shared_ptr<std::atomic<bool>> arm, Fn fn)
        : arm_throw(std::move(arm)), inner(std::move(fn)) {}

    ThrowOnCopyHostAlloc(const ThrowOnCopyHostAlloc& other)
        : arm_throw(other.arm_throw), inner(other.inner) {
        if (arm_throw && arm_throw->load(std::memory_order_relaxed)) {
            throw std::bad_alloc();
        }
    }
    ThrowOnCopyHostAlloc(ThrowOnCopyHostAlloc&&) noexcept = default;
    ThrowOnCopyHostAlloc& operator=(const ThrowOnCopyHostAlloc&) = default;
    ThrowOnCopyHostAlloc& operator=(ThrowOnCopyHostAlloc&&) noexcept = default;

    bool operator()(uint64_t layer_id, uint64_t bytes, uint64_t& out_h) const {
        return inner(layer_id, bytes, out_h);
    }
};

void test_partial_alloc_throwing_copy_and_aba_lease_seq() {
    // 1. Partial GPU slot alloc handle ownership (configure): return false, throw, and free-fail retention!
    {
        FakeStreamDriver drv;
        b70::VisionWeightStreamRing ring;
        b70::VisionStreamRingConfig cfg{};
        cfg.enabled = true;
        cfg.slot_count = 2;
        cfg.slot_bytes = 16ull << 20;
        cfg.max_scratch_bytes = 32ull << 20;
        cfg.max_pinned_host_bytes = 64ull << 20;

        // (a) Slot 1 writes nonzero handle and returns false -> both slot 0 & partial slot 1 freed!
        drv.fail_gpu_alloc_on_slot = 1;
        drv.write_partial_gpu_handle_on_fail = true;
        CHECK(ring.configure(cfg, drv.make_backend()) == b70::VisionStreamStatus::GpuAllocFailed);
        CHECK(drv.live_gpu_count() == 0u);
        CHECK(ring.metrics().pending_gpu_frees == 0u);

        // (b) Slot 1 writes nonzero handle and throws -> both slot 0 & partial slot 1 freed!
        drv.throw_gpu_alloc = true;
        CHECK(ring.configure(cfg, drv.make_backend()) == b70::VisionStreamStatus::GpuAllocFailed);
        CHECK(drv.live_gpu_count() == 0u);
        CHECK(ring.metrics().pending_gpu_frees == 0u);

        // (c) Slot 1 writes nonzero handle, throws, AND free_gpu_slot fails -> BOTH retained & reclaimed!
        drv.fail_gpu_free = true;
        CHECK(ring.configure(cfg, drv.make_backend()) == b70::VisionStreamStatus::GpuAllocFailed);
        CHECK(drv.live_gpu_count() == 2u);
        CHECK(ring.pending_gpu_free_handles().size() == 2u);

        drv.fail_gpu_free = false;
        drv.throw_gpu_alloc = false;
        drv.fail_gpu_alloc_on_slot = -1;
        drv.write_partial_gpu_handle_on_fail = false;
        CHECK(ring.retry_pending_frees() == b70::VisionStreamStatus::Ok);
        CHECK(drv.live_gpu_count() == 0u);
        CHECK(ring.pending_gpu_free_handles().empty());
    }

    // 2. Partial host slab alloc handle ownership (register_host_slab): return false, throw, and free-fail!
    {
        FakeStreamDriver drv;
        b70::VisionWeightStreamRing ring;
        b70::VisionStreamRingConfig cfg{};
        cfg.enabled = true;
        cfg.slot_count = 2;
        cfg.slot_bytes = 16ull << 20;
        cfg.max_scratch_bytes = 32ull << 20;
        cfg.max_pinned_host_bytes = 64ull << 20;
        CHECK(ring.configure(cfg, drv.make_backend()) == b70::VisionStreamStatus::Ok);

        // (a) Partial host handle + return false -> freed, 0 budget leaked!
        drv.write_partial_host_handle_on_fail = true;
        drv.fail_host_alloc = true;
        CHECK(ring.register_host_slab(1, 8ull << 20) == b70::VisionStreamStatus::HostAllocFailed);
        CHECK(drv.live_host_count() == 0u);
        CHECK(ring.metrics().pinned_host_bytes == 0u);
        CHECK(ring.metrics().pending_host_frees == 0u);

        // (b) Partial host handle + throw -> freed, 0 budget leaked!
        drv.fail_host_alloc = false;
        drv.throw_host_alloc = true;
        CHECK(ring.register_host_slab(1, 8ull << 20) == b70::VisionStreamStatus::HostAllocFailed);
        CHECK(drv.live_host_count() == 0u);
        CHECK(ring.metrics().pinned_host_bytes == 0u);

        // (c) Partial host handle + throw + free_pinned_host failure -> retained & charged in budget until reclaimed!
        drv.fail_host_free = true;
        CHECK(ring.register_host_slab(1, 8ull << 20) == b70::VisionStreamStatus::HostAllocFailed);
        CHECK(drv.live_host_count() == 1u);
        CHECK(ring.metrics().pinned_host_bytes == (8ull << 20));
        CHECK(ring.metrics().pending_host_free_bytes == (8ull << 20));
        CHECK(ring.pending_host_free_handles().size() == 1u);

        drv.fail_host_free = false;
        drv.throw_host_alloc = false;
        drv.write_partial_host_handle_on_fail = false;
        CHECK(ring.retry_pending_frees() == b70::VisionStreamStatus::Ok);
        CHECK(drv.live_host_count() == 0u);
        CHECK(ring.metrics().pinned_host_bytes == 0u);
        CHECK(ring.metrics().pending_host_free_bytes == 0u);
        CHECK(ring.shutdown() == b70::VisionStreamStatus::Ok);
        CHECK(drv.live_gpu_count() == 0u);
    }

    // 3. Throwing std::function copy constructor on register_host_slab / prefetch_layer / acquire_ready_slot!
    {
        FakeStreamDriver drv;
        b70::VisionWeightStreamRing ring;
        b70::VisionStreamRingConfig cfg{};
        cfg.enabled = true;
        cfg.slot_count = 2;
        cfg.slot_bytes = 16ull << 20;
        cfg.max_scratch_bytes = 32ull << 20;
        cfg.max_pinned_host_bytes = 64ull << 20;

        auto arm = std::make_shared<std::atomic<bool>>(false);
        b70::VisionStreamBackend backend = drv.make_backend();
        backend.alloc_pinned_host = ThrowOnCopyHostAlloc(arm, std::move(backend.alloc_pinned_host));
        CHECK(ring.configure(cfg, std::move(backend)) == b70::VisionStreamStatus::Ok);

        // (a) register_host_slab copy throw -> AllocFailed, 0 leaked slab/budget/inflight_ops!
        arm->store(true, std::memory_order_relaxed);
        CHECK(ring.register_host_slab(1, 8ull << 20) == b70::VisionStreamStatus::AllocFailed);
        CHECK(ring.metrics().registered_slabs == 0u);
        CHECK(ring.metrics().pinned_host_bytes == 0u);
        CHECK(ring.metrics().alloc_failures == 1u);

        // Disarm -> register succeeds cleanly!
        arm->store(false, std::memory_order_relaxed);
        CHECK(ring.register_host_slab(1, 8ull << 20) == b70::VisionStreamStatus::Ok);

        // (b) prefetch_layer copy throw -> AllocFailed, slot stays Free, cursor untouched!
        arm->store(true, std::memory_order_relaxed);
        uint32_t slot = 99;
        CHECK(ring.prefetch_layer(1, slot) == b70::VisionStreamStatus::AllocFailed);
        CHECK(ring.metrics().alloc_failures == 2u);

        // Disarm -> prefetch succeeds cleanly into slot 0!
        arm->store(false, std::memory_order_relaxed);
        CHECK(ring.prefetch_layer(1, slot) == b70::VisionStreamStatus::Ok);
        CHECK(slot == 0u);

        // (c) acquire_ready_slot copy throw -> AllocFailed, slot stays Ready!
        arm->store(true, std::memory_order_relaxed);
        b70::ScratchSlotLease lease;
        CHECK(ring.acquire_ready_slot(1, lease) == b70::VisionStreamStatus::AllocFailed);
        CHECK(!lease.valid());
        CHECK(ring.metrics().alloc_failures == 3u);

        // Disarm -> acquire succeeds cleanly, release, and shutdown!
        arm->store(false, std::memory_order_relaxed);
        CHECK(ring.acquire_ready_slot(1, lease) == b70::VisionStreamStatus::Ok);
        CHECK(lease.valid());
        CHECK(ring.release_lease_with_compute_fence(lease, 77u) == b70::VisionStreamStatus::Ok);
        CHECK(ring.shutdown() == b70::VisionStreamStatus::Ok);
        CHECK(drv.live_gpu_count() == 0u && drv.live_host_count() == 0u);
    }

    // 4. ScratchSlotToken monotonic lease_seq ABA guard (same slot + layer + gpu_handle + epoch)!
    {
        FakeStreamDriver drv;
        b70::VisionWeightStreamRing ring;
        b70::VisionStreamRingConfig cfg{};
        cfg.enabled = true;
        cfg.slot_count = 2;
        cfg.slot_bytes = 16ull << 20;
        cfg.max_scratch_bytes = 32ull << 20;
        cfg.max_pinned_host_bytes = 64ull << 20;
        CHECK(ring.configure(cfg, drv.make_backend()) == b70::VisionStreamStatus::Ok);
        CHECK(ring.register_host_slab(1, 8ull << 20) == b70::VisionStreamStatus::Ok);
        CHECK(ring.register_host_slab(2, 8ull << 20) == b70::VisionStreamStatus::Ok);

        uint32_t s1 = 99;
        CHECK(ring.prefetch_layer(1, s1) == b70::VisionStreamStatus::Ok);
        CHECK(s1 == 0u);
        b70::ScratchSlotLease l1;
        CHECK(ring.acquire_ready_slot(1, l1) == b70::VisionStreamStatus::Ok);
        const auto tok1 = l1.token();
        CHECK(tok1.valid());
        CHECK(ring.validate_token(tok1) == b70::VisionStreamStatus::Ok);
        CHECK(ring.release_lease_with_compute_fence(l1, 55u) == b70::VisionStreamStatus::Ok);

        // Advance round-robin cursor across slot 1 with layer 2 so layer 1 wraps back onto slot 0!
        uint32_t s_mid = 99;
        CHECK(ring.prefetch_layer(2, s_mid) == b70::VisionStreamStatus::Ok);
        CHECK(s_mid == 1u);
        b70::ScratchSlotLease l_mid;
        CHECK(ring.acquire_ready_slot(2, l_mid) == b70::VisionStreamStatus::Ok);
        CHECK(ring.release_lease_with_compute_fence(l_mid, 56u) == b70::VisionStreamStatus::Ok);

        // Reuse the EXACT SAME slot 0, layer 1, gpu_handle, and ring_epoch!
        uint32_t s2 = 99;
        CHECK(ring.prefetch_layer(1, s2) == b70::VisionStreamStatus::Ok);
        CHECK(s2 == s1);
        b70::ScratchSlotLease l2;
        CHECK(ring.acquire_ready_slot(1, l2) == b70::VisionStreamStatus::Ok);
        const auto tok2 = l2.token();
        CHECK(tok2.ring_epoch == tok1.ring_epoch);
        CHECK(tok2.slot_index == tok1.slot_index);
        CHECK(tok2.gpu_handle == tok1.gpu_handle);
        CHECK(tok2.layer_id == tok1.layer_id);
        CHECK(tok2.lease_seq != tok1.lease_seq);

        // Old token MUST be rejected by lease_seq ABA guard!
        CHECK(ring.validate_token(tok1) == b70::VisionStreamStatus::InvalidHandle);
        CHECK(ring.validate_token(tok2) == b70::VisionStreamStatus::Ok);

        CHECK(ring.release_lease_with_compute_fence(l2, 57u) == b70::VisionStreamStatus::Ok);
        CHECK(ring.shutdown() == b70::VisionStreamStatus::Ok);
        CHECK(drv.live_gpu_count() == 0u && drv.live_host_count() == 0u);
    }
}

void test_pending_host_budget_cap_and_partial_bcs_quarantine() {
    // 1. Cap=16 MiB failed-partial-free budget enforcement: pending physical host bytes
    //    MUST stay charged in pinned_host_bytes until retry_pending_frees() succeeds!
    {
        FakeStreamDriver drv;
        b70::VisionWeightStreamRing ring;
        b70::VisionStreamRingConfig cfg{};
        cfg.enabled = true;
        cfg.slot_count = 2;
        cfg.slot_bytes = 16ull << 20;
        cfg.max_scratch_bytes = 32ull << 20;
        cfg.max_pinned_host_bytes = 16ull << 20; // exact 16 MiB cap!
        CHECK(ring.configure(cfg, drv.make_backend()) == b70::VisionStreamStatus::Ok);

        drv.write_partial_host_handle_on_fail = true;
        drv.fail_host_alloc = true;
        drv.fail_host_free = true;
        CHECK(ring.register_host_slab(1, 16ull << 20) == b70::VisionStreamStatus::HostAllocFailed);
        CHECK(drv.live_host_count() == 1u);
        CHECK(ring.metrics().pinned_host_bytes == (16ull << 20));
        CHECK(ring.metrics().pending_host_free_bytes == (16ull << 20));

        // Second 16 MiB registration MUST fail closed with HostBudgetExceeded (NO 32 MiB cap bypass!).
        drv.fail_host_alloc = false;
        CHECK(ring.register_host_slab(2, 16ull << 20) == b70::VisionStreamStatus::HostBudgetExceeded);
        CHECK(drv.live_host_count() == 1u);
        CHECK(ring.metrics().host_budget_rejections == 1u);

        // Once retry_pending_frees() succeeds, budget drops to 0 and layer 2 registers cleanly!
        drv.fail_host_free = false;
        drv.write_partial_host_handle_on_fail = false;
        CHECK(ring.retry_pending_frees() == b70::VisionStreamStatus::Ok);
        CHECK(drv.live_host_count() == 0u);
        CHECK(ring.metrics().pinned_host_bytes == 0u);
        CHECK(ring.metrics().pending_host_free_bytes == 0u);
        CHECK(ring.register_host_slab(2, 16ull << 20) == b70::VisionStreamStatus::Ok);
        CHECK(ring.metrics().pinned_host_bytes == (16ull << 20));
        CHECK(ring.shutdown() == b70::VisionStreamStatus::Ok);
        CHECK(drv.live_gpu_count() == 0u && drv.live_host_count() == 0u);
    }

    // 2. Partial nonzero bcs_fence_id quarantine on prefetch_layer return-false AND throw:
    //    blocks consumption, blocks overwrite on next prefetch, AND blocks GPU/host free on shutdown
    //    until wait_bcs_copy_done(partial_fence) succeeds!
    {
        FakeStreamDriver drv;
        b70::VisionWeightStreamRing ring;
        b70::VisionStreamRingConfig cfg{};
        cfg.enabled = true;
        cfg.slot_count = 2;
        cfg.slot_bytes = 16ull << 20;
        cfg.max_scratch_bytes = 32ull << 20;
        cfg.max_pinned_host_bytes = 64ull << 20;
        CHECK(ring.configure(cfg, drv.make_backend()) == b70::VisionStreamStatus::Ok);
        CHECK(ring.register_host_slab(1, 8ull << 20) == b70::VisionStreamStatus::Ok);
        CHECK(ring.register_host_slab(2, 8ull << 20) == b70::VisionStreamStatus::Ok);

        // Quarantine slot 0 via return-false with partial nonzero bcs_fence_id!
        drv.write_partial_bcs_fence_on_h2d_fail = true;
        drv.fail_h2d = true;
        uint32_t s = 99;
        CHECK(ring.prefetch_layer(1, s) == b70::VisionStreamStatus::H2DCopyFailed);
        CHECK(ring.metrics().quarantined_slots == 1u);

        // Quarantine slot 1 via throw with partial nonzero bcs_fence_id!
        drv.fail_h2d = false;
        drv.throw_h2d = true;
        CHECK(ring.prefetch_layer(2, s) == b70::VisionStreamStatus::H2DCopyFailed);
        CHECK(ring.metrics().quarantined_slots == 2u);

        // Neither quarantined slot is consumable!
        b70::ScratchSlotLease lease;
        CHECK(ring.acquire_ready_slot(1, lease) == b70::VisionStreamStatus::SlotNotReady);
        CHECK(ring.acquire_ready_slot(2, lease) == b70::VisionStreamStatus::SlotNotReady);

        // Pause BCS completion: next prefetch MUST NOT overwrite, shutdown MUST NOT free GPU or host!
        drv.throw_h2d = false;
        drv.write_partial_bcs_fence_on_h2d_fail = false;
        drv.fail_bcs_wait = true;
        drv.event_log.clear();
        CHECK(ring.prefetch_layer(1, s) == b70::VisionStreamStatus::BcsCopyFenceFailed);
        CHECK(drv.event_log.size() == 1u);
        CHECK(drv.event_log[0].rfind("wait_bcs:", 0) == 0); // ZERO h2d overwrite!
        CHECK(ring.metrics().quarantined_slots == 2u);

        drv.event_log.clear();
        CHECK(ring.shutdown() == b70::VisionStreamStatus::BcsCopyFenceFailed);
        CHECK(drv.live_gpu_count() == 2u);
        CHECK(drv.live_host_count() == 2u);
        CHECK(ring.metrics().quarantined_slots == 2u);

        // Unpause BCS completion: prefetch drains quarantined slot 0 BEFORE submitting fresh H2D!
        drv.fail_bcs_wait = false;
        drv.event_log.clear();
        CHECK(ring.prefetch_layer(1, s) == b70::VisionStreamStatus::Ok);
        CHECK(drv.event_log.size() == 2u);
        CHECK(drv.event_log[0].rfind("wait_bcs:", 0) == 0);
        CHECK(drv.event_log[1].rfind("h2d:", 0) == 0);
        CHECK(ring.metrics().quarantined_slots == 1u);

        // Shutdown drains remaining quarantined slot 1 + ready slot 0 BEFORE freeing GPU & host!
        drv.event_log.clear();
        CHECK(ring.shutdown() == b70::VisionStreamStatus::Ok);
        CHECK(drv.live_gpu_count() == 0u && drv.live_host_count() == 0u);
        CHECK(drv.event_log.size() >= 6u);
        CHECK(drv.event_log[0].rfind("wait_bcs:", 0) == 0);
        CHECK(drv.event_log[1].rfind("wait_bcs:", 0) == 0);
    }
}

} // namespace

int main() {
    test_default_off_and_env_config();
    test_oversize_layer_and_host_budget_refusal();
    test_double_buffer_fences_and_pinned_slot_protection();
    test_atomic_rollbacks_and_pending_free_retention();
    test_foreign_ring_and_stale_epoch_rejection();
    test_concurrent_tsan_stress();
    test_partial_alloc_throwing_copy_and_aba_lease_seq();
    test_pending_host_budget_cap_and_partial_bcs_quarantine();

    const int checks = g_checks.load();
    const int fails = g_failures.load();
    std::printf("test_vision_weight_stream_ring_671_cpu: %d/%d checks passed\n",
                checks - fails, checks);
    return (fails == 0) ? 0 : 1;
}
