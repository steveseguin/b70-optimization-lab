// CPU-only adversarial & TSan gate for Qwen4 Wide Live-Slot D2D Prefix Copy (#636 Stage 1).
// Verifies:
//   1. Default-OFF strict opt-in env parser + bounded max_slots & max_copy_bytes config.
//   2. Immutable prefix-span DonorPinLease + exclusive target write lease preventing concurrent
//      duplicate target writes, donor mutation/eviction/reset during copy, and donor-vs-target
//      or KV-vs-recurrent handle/range aliasing.
//   3. Exact recurrent/SSM checkpoint alignment at prefix boundary + GpuD2DRecurrentCopy vs
//      HostRecurrentRestore capture provenance + fail-closed FallbackToHostCache.
//   4. Explicit donor compute-done & BCS D2D copy-done fence ordering + pre-allocated quarantine
//      of BOTH donor AND target handles/slots on failed/thrown wait_bcs_copy_done OR unknown
//      post-submit throw with bcs_fence_id==0 (refusing mutation/evict/shutdown/host-fallback
//      until confirmed fence or explicit full context drain!).
//   5. Foreign-copier & stale-epoch pin/token rejection + monotonic ABA incarnation guards.
//   6. Multi-threaded TSan stress racing concurrent clones, donor mutations/publishes, and
//      WaitForPinned configure()/shutdown() serialized via lifecycle_mu_.

#include "runtime/wide_d2d_prefix_copy.hpp"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <future>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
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

// Non-overlapping well-spaced GPU base addresses & allocator-issued physical backing IDs.
constexpr uint32_t kDefaultRankId = 0u;
constexpr uint64_t kDefaultContextId = 1u;
constexpr uint64_t kSlotStride = 0x100000000ull; // 4 GiB
constexpr uint64_t donor_kv_addr(uint32_t slot) noexcept { return 0x1000000000ull + slot * kSlotStride; }
constexpr uint64_t donor_rec_addr(uint32_t slot) noexcept { return 0x2000000000ull + slot * kSlotStride; }
constexpr uint64_t target_kv_addr(uint32_t slot) noexcept { return 0x3000000000ull + slot * kSlotStride; }
constexpr uint64_t target_rec_addr(uint32_t slot) noexcept { return 0x4000000000ull + slot * kSlotStride; }

constexpr uint64_t donor_kv_alloc_id(uint32_t slot) noexcept { return 0x10000ull + slot; }
constexpr uint64_t donor_rec_alloc_id(uint32_t slot) noexcept { return 0x20000ull + slot; }
constexpr uint64_t target_kv_alloc_id(uint32_t slot) noexcept { return 0x30000ull + slot; }
constexpr uint64_t target_rec_alloc_id(uint32_t slot) noexcept { return 0x40000ull + slot; }

b70::WideD2DBufferRange make_range(uint64_t alloc_id, uint64_t handle,
                                   uint64_t offset = 0u, uint64_t size = 0u,
                                   uint32_t rank_id = kDefaultRankId,
                                   uint64_t context_id = kDefaultContextId) noexcept {
    return b70::WideD2DBufferRange{alloc_id, rank_id, context_id, handle, offset, size};
}

struct FakeD2DDriver {
    std::mutex mu;
    uint64_t next_bcs_fence = 4000;
    std::vector<std::string> event_log;
    std::atomic<int> submit_calls{0};

    bool fail_donor_compute = false;
    bool throw_donor_compute = false;
    bool fail_d2d = false;
    bool throw_d2d = false;
    bool write_partial_bcs_fence_on_d2d_fail = false;
    bool fail_bcs = false;
    bool throw_bcs = false;
    bool inject_alloc_fail = false;
    std::function<void()> on_submit_d2d_hook;
    std::function<void()> on_wait_bcs_hook;

    b70::WideD2DBackend make_backend() {
        b70::WideD2DBackend b{};
        b.wait_donor_compute_done = [this](uint64_t f) -> bool {
            std::lock_guard<std::mutex> lk(mu);
            event_log.push_back("wait_donor_compute:" + std::to_string(f));
            if (throw_donor_compute) throw std::runtime_error("injected donor compute throw");
            return !fail_donor_compute;
        };
        b.submit_d2d_copy = [this](uint64_t dkv, uint64_t tkv, uint64_t kvb,
                                   uint64_t drec, uint64_t trec, uint64_t recb,
                                   uint64_t& out_f) -> bool {
            submit_calls.fetch_add(1, std::memory_order_relaxed);
            std::function<void()> submit_hook;
            {
                std::lock_guard<std::mutex> lk(mu);
                submit_hook = on_submit_d2d_hook;
            }
            if (submit_hook) submit_hook();
            std::lock_guard<std::mutex> lk(mu);
            event_log.push_back("d2d:" + std::to_string(dkv) + "->" + std::to_string(tkv) +
                                ":" + std::to_string(kvb) + "+" + std::to_string(drec) +
                                "->" + std::to_string(trec) + ":" + std::to_string(recb));
            if (throw_d2d || fail_d2d) {
                if (write_partial_bcs_fence_on_d2d_fail) {
                    out_f = ++next_bcs_fence;
                    event_log.push_back("partial_bcs_fence:" + std::to_string(out_f));
                }
                if (throw_d2d) throw std::runtime_error("injected d2d copy throw");
                return false;
            }
            out_f = ++next_bcs_fence;
            return true;
        };
        b.wait_bcs_copy_done = [this](uint64_t f) -> bool {
            std::function<void()> hook;
            {
                std::lock_guard<std::mutex> lk(mu);
                event_log.push_back("wait_bcs:" + std::to_string(f));
                hook = on_wait_bcs_hook;
                if (throw_bcs) throw std::runtime_error("injected bcs throw");
                if (fail_bcs) return false;
            }
            if (hook) hook();
            return true;
        };
        b.inject_prealloc_failure = [this]() -> bool {
            std::lock_guard<std::mutex> lk(mu);
            return inject_alloc_fail;
        };
        return b;
    }
};

b70::DonorSlotDescriptor make_donor_8k(uint32_t slot_id, uint64_t mode_ep = 1, uint64_t kv_ep = 1) {
    b70::DonorSlotDescriptor d{};
    d.slot_id = slot_id;
    d.mode_epoch = mode_ep;
    d.kv_epoch = kv_ep;
    d.kv_gpu_handle = donor_kv_addr(slot_id);
    d.kv_tokens = 8192;
    d.prefix_len = 8192;
    d.prefix_hash = 0xfeedface12345678ull;
    d.kv_prefix_bytes = 160ull << 20; // 8K Qwen4 FP16 KV = 160 MiB
    d.has_recurrent_ckpt_at_prefix = true;
    d.recurrent_ckpt_len = 8192;
    d.recurrent_ckpt_gpu_handle = donor_rec_addr(slot_id);
    d.recurrent_ckpt_bytes = 65863680ull; // ~62.81 MiB FP32 GDN ckpt
    d.donor_compute_fence_id = 700u + slot_id;
    d.kv_range = make_range(donor_kv_alloc_id(slot_id), d.kv_gpu_handle, 0u, d.kv_prefix_bytes);
    d.recurrent_range = make_range(donor_rec_alloc_id(slot_id), d.recurrent_ckpt_gpu_handle, 0u, d.recurrent_ckpt_bytes);
    return d;
}

b70::WideD2DCloneRequest make_req_8k(uint32_t donor, uint32_t target,
                                     uint64_t mode_ep = 1, uint64_t kv_ep = 1) {
    b70::WideD2DCloneRequest r{};
    r.donor_slot_id = donor;
    r.target_slot_id = target;
    r.expected_mode_epoch = mode_ep;
    r.expected_kv_epoch = kv_ep;
    r.prefix_len = 8192;
    r.prefix_hash = 0xfeedface12345678ull;
    r.target_kv_gpu_handle = target_kv_addr(target);
    r.target_rec_gpu_handle = target_rec_addr(target);
    r.target_kv_range = make_range(target_kv_alloc_id(target), r.target_kv_gpu_handle, 0u, 0u);
    r.target_rec_range = make_range(target_rec_alloc_id(target), r.target_rec_gpu_handle, 0u, 0u);
    return r;
}

void test_default_off_and_env_parser() {
    b70::WideD2DPrefixCopier copier;
    CHECK(!copier.enabled());
    b70::WideD2DCloneReceipt rcpt{};
    CHECK(copier.clone_prefix_d2d(make_req_8k(0, 1), rcpt) == b70::WideD2DStatus::Disabled);

    auto c0 = b70::parse_wide_d2d_prefix_copy_env(nullptr, nullptr, nullptr);
    CHECK(!c0.enabled && !c0.invalid_env && c0.max_slots == 64u && c0.max_copy_bytes == (1024ull << 20));
    auto c1 = b70::parse_wide_d2d_prefix_copy_env("1", "32", "768");
    CHECK(c1.enabled && !c1.invalid_env && c1.max_slots == 32u && c1.max_copy_bytes == (768ull << 20));

    auto b1 = b70::parse_wide_d2d_prefix_copy_env("maybe", nullptr, nullptr);
    CHECK(!b1.enabled && b1.invalid_env);
    auto b2 = b70::parse_wide_d2d_prefix_copy_env("1", "1", "512");
    CHECK(!b2.enabled && b2.invalid_env);
    auto b3 = b70::parse_wide_d2d_prefix_copy_env("1", "16", "9999");
    CHECK(!b3.enabled && b3.invalid_env);

    // Pre-shift overflow check: (1ULL << 44) + 1 would naively wrap to 1 MiB after `<< 20`!
    const std::string wrap_1mib = std::to_string((uint64_t{1} << 44) + 1u);
    auto b_wrap1 = b70::parse_wide_d2d_prefix_copy_env("1", "16", wrap_1mib.c_str());
    CHECK(!b_wrap1.enabled && b_wrap1.invalid_env);
    const std::string wrap_0mib = std::to_string(uint64_t{1} << 44);
    auto b_wrap0 = b70::parse_wide_d2d_prefix_copy_env("1", "16", wrap_0mib.c_str());
    CHECK(!b_wrap0.enabled && b_wrap0.invalid_env);
    const std::string exact_max_mib = std::to_string(b70::kWideD2DHardMaxCopyBytes >> 20);
    auto c_max = b70::parse_wide_d2d_prefix_copy_env("1", "16", exact_max_mib.c_str());
    CHECK(c_max.enabled && !c_max.invalid_env && c_max.max_copy_bytes == b70::kWideD2DHardMaxCopyBytes);
}

void test_pin_protection_recurrent_alignment_and_provenance() {
    FakeD2DDriver drv;
    b70::WideD2DPrefixCopier copier;
    b70::WideD2DPrefixCopyConfig cfg{};
    cfg.enabled = true;
    cfg.max_slots = 8;
    cfg.max_copy_bytes = 768ull << 20;
    CHECK(copier.configure(cfg, drv.make_backend()) == b70::WideD2DStatus::Ok);
    CHECK(copier.publish_donor_slot(make_donor_8k(0)) == b70::WideD2DStatus::Ok);

    // 1. Clean 8K live-slot D2D clone (GpuD2DRecurrentCopy): exact fence order & provenance!
    auto req = make_req_8k(0, 1);
    b70::WideD2DCloneReceipt rcpt{};
    drv.event_log.clear();
    CHECK(copier.clone_prefix_d2d(req, rcpt) == b70::WideD2DStatus::Ok);
    CHECK(rcpt.kv_bytes_copied == (160ull << 20));
    CHECK(rcpt.recurrent_bytes_copied == 65863680ull);
    CHECK(rcpt.donor_incarnation >= 1u && rcpt.mode_epoch == 1u && rcpt.kv_epoch == 1u &&
          rcpt.prefix_hash == 0xfeedface12345678ull &&
          rcpt.recurrent_mode == b70::RecurrentRestoreMode::GpuD2DRecurrentCopy);
    CHECK(drv.event_log.size() == 3u);
    CHECK(drv.event_log[0] == "wait_donor_compute:700");
    CHECK(drv.event_log[2].rfind("wait_bcs:", 0) == 0);
    CHECK(copier.metrics().active_donor_pins == 0u);

    // 2. HostRecurrentRestore mode: copies KV D2D only (rec_bytes=0) and records mode provenance!
    auto host_rec_req = make_req_8k(0, 2);
    host_rec_req.recurrent_mode = b70::RecurrentRestoreMode::HostRecurrentRestore;
    host_rec_req.target_rec_gpu_handle = 0u;
    host_rec_req.target_rec_range = {};
    CHECK(copier.clone_prefix_d2d(host_rec_req, rcpt) == b70::WideD2DStatus::Ok);
    CHECK(rcpt.kv_bytes_copied == (160ull << 20) && rcpt.recurrent_bytes_copied == 0u &&
          rcpt.recurrent_mode == b70::RecurrentRestoreMode::HostRecurrentRestore);

    // 3. Active DonorPinLease blocks donor mutation, republish, eviction, AND FailIfPinned shutdown!
    b70::DonorPinLease pin;
    CHECK(copier.pin_donor_prefix(req, pin) == b70::WideD2DStatus::Ok);
    CHECK(pin.valid() && copier.metrics().active_donor_pins == 1u);
    CHECK(copier.begin_slot_mutation(0) == b70::WideD2DStatus::DonorPinnedBusy);
    CHECK(copier.publish_donor_slot(make_donor_8k(0)) == b70::WideD2DStatus::DonorPinnedBusy);
    CHECK(copier.evict_or_cancel_slot(0) == b70::WideD2DStatus::DonorPinnedBusy);
    CHECK(copier.shutdown(b70::WideD2DDrainMode::FailIfPinned) == b70::WideD2DStatus::BusyActivePins);
    CHECK(copier.clone_prefix_d2d(req, rcpt) == b70::WideD2DStatus::FallbackToHostCache);
    pin.release();
    CHECK(copier.metrics().active_donor_pins == 0u);

    // 4. Fail-closed fallback on mismatch conditions (0 D2D copies submitted!):
    drv.event_log.clear();
    auto no_rec = make_donor_8k(2);
    no_rec.has_recurrent_ckpt_at_prefix = false;
    CHECK(copier.publish_donor_slot(no_rec) == b70::WideD2DStatus::Ok);
    CHECK(copier.clone_prefix_d2d(make_req_8k(2, 1), rcpt) == b70::WideD2DStatus::FallbackToHostCache);

    auto mis_rec = make_donor_8k(3);
    mis_rec.recurrent_ckpt_len = 4096;
    CHECK(copier.publish_donor_slot(mis_rec) == b70::WideD2DStatus::Ok);
    CHECK(copier.clone_prefix_d2d(make_req_8k(3, 1), rcpt) == b70::WideD2DStatus::FallbackToHostCache);

    CHECK(copier.publish_donor_slot(make_donor_8k(4, /*mode_ep=*/2, /*kv_ep=*/1)) == b70::WideD2DStatus::Ok);
    CHECK(copier.clone_prefix_d2d(make_req_8k(4, 1), rcpt) == b70::WideD2DStatus::FallbackToHostCache);

    auto r4_hash = make_req_8k(4, 1, 2, 1);
    r4_hash.prefix_hash = 0xdeadbeefull;
    CHECK(copier.clone_prefix_d2d(r4_hash, rcpt) == b70::WideD2DStatus::FallbackToHostCache);

    auto big = make_donor_8k(5);
    big.kv_prefix_bytes = 900ull << 20;
    big.kv_range.size_bytes = 900ull << 20;
    CHECK(copier.publish_donor_slot(big) == b70::WideD2DStatus::Ok);
    CHECK(copier.clone_prefix_d2d(make_req_8k(5, 1), rcpt) == b70::WideD2DStatus::CopyOversize);
    CHECK(drv.event_log.empty());

    CHECK(copier.shutdown() == b70::WideD2DStatus::Ok);
}

void test_donor_target_quarantine_aliasing_and_exclusive_target_lease() {
    FakeD2DDriver drv;
    b70::WideD2DPrefixCopier copier;
    b70::WideD2DPrefixCopyConfig cfg{};
    cfg.enabled = true;
    cfg.max_slots = 6;
    cfg.max_copy_bytes = 512ull << 20;
    CHECK(copier.configure(cfg, drv.make_backend()) == b70::WideD2DStatus::Ok);
    CHECK(copier.publish_donor_slot(make_donor_8k(0)) == b70::WideD2DStatus::Ok);
    CHECK(copier.publish_donor_slot(make_donor_8k(2)) == b70::WideD2DStatus::Ok);

    b70::WideD2DCloneReceipt rcpt{};

    // 1. Donor/target handle & byte-range alias refusal (even with distinct slot IDs 0 vs 1!):
    drv.event_log.clear();
    {
        auto alias_eq = make_req_8k(0, 1);
        alias_eq.target_kv_gpu_handle = donor_kv_addr(0); // identical base handle!
        alias_eq.target_kv_range.device_handle = donor_kv_addr(0);
        CHECK(copier.clone_prefix_d2d(alias_eq, rcpt) == b70::WideD2DStatus::HandleAliased);

        auto alias_overlap = make_req_8k(0, 1);
        alias_overlap.target_kv_gpu_handle = donor_kv_addr(0) + (64ull << 20); // overlaps 160 MiB donor KV!
        alias_overlap.target_kv_range.device_handle = alias_overlap.target_kv_gpu_handle;
        CHECK(copier.clone_prefix_d2d(alias_overlap, rcpt) == b70::WideD2DStatus::HandleAliased);

        auto alias_cross = make_req_8k(0, 1);
        alias_cross.target_rec_gpu_handle = donor_kv_addr(0) + 4096u; // target rec overlaps donor KV!
        alias_cross.target_rec_range.device_handle = alias_cross.target_rec_gpu_handle;
        CHECK(copier.clone_prefix_d2d(alias_cross, rcpt) == b70::WideD2DStatus::HandleAliased);

        auto alias_self_target = make_req_8k(0, 1);
        alias_self_target.target_rec_gpu_handle = alias_self_target.target_kv_gpu_handle + 1024u;
        alias_self_target.target_rec_range.device_handle = alias_self_target.target_rec_gpu_handle;
        CHECK(copier.clone_prefix_d2d(alias_self_target, rcpt) == b70::WideD2DStatus::HandleAliased);

        // Insufficient target capacity rejected fail-closed.
        auto small_cap = make_req_8k(0, 1);
        small_cap.target_kv_capacity_bytes = (64ull << 20); // < 160 MiB!
        CHECK(copier.clone_prefix_d2d(small_cap, rcpt) == b70::WideD2DStatus::InvalidRequest);
    }
    CHECK(drv.event_log.empty());
    CHECK(copier.metrics().alias_rejections == 4u);

    // 2. Concurrent duplicate target refusal (exclusive target write lease!):
    {
        std::promise<void> in_bcs;
        std::promise<void> release_bcs;
        auto rel_fut = release_bcs.get_future().share();
        drv.on_wait_bcs_hook = [&]() {
            in_bcs.set_value();
            rel_fut.wait();
        };

        b70::WideD2DCloneReceipt r1{};
        std::thread t1([&]() {
            CHECK(copier.clone_prefix_d2d(make_req_8k(0, 1), r1) == b70::WideD2DStatus::Ok);
        });
        in_bcs.get_future().wait();

        // While slot 1 is an active D2D target:
        //   - Second concurrent clone to target slot 1 (even from different donor slot 2) -> TargetBusy!
        //   - Host fallback check on slot 1 -> FALSE!
        //   - Publishing/mutating slot 1 -> TargetBusy!
        b70::WideD2DCloneReceipt r2{};
        CHECK(copier.clone_prefix_d2d(make_req_8k(2, 1), r2) == b70::WideD2DStatus::TargetBusy);
        CHECK(!copier.is_target_safe_for_host_fallback(1));
        CHECK(copier.begin_slot_mutation(1) == b70::WideD2DStatus::TargetBusy);
        CHECK(copier.metrics().target_busy_rejections >= 2u);

        release_bcs.set_value();
        t1.join();
        drv.on_wait_bcs_hook = nullptr;
        CHECK(copier.is_target_safe_for_host_fallback(1));
    }

    // 3. Failed/thrown wait_bcs_copy_done MUST quarantine BOTH donor (0) AND target (1)!
    drv.fail_bcs = true;
    CHECK(copier.clone_prefix_d2d(make_req_8k(0, 1), rcpt) == b70::WideD2DStatus::BcsCopyFenceFailed);
    drv.fail_bcs = false;

    CHECK(copier.is_slot_quarantined(0) && copier.is_slot_quarantined(1));
    CHECK(!copier.is_target_safe_for_host_fallback(1));
    CHECK(copier.metrics().quarantined_dmas == 1u);
    // Refuses donor mutation, republish, eviction, target reuse, AND shutdown until drained!
    CHECK(copier.begin_slot_mutation(0) == b70::WideD2DStatus::SlotQuarantined);
    CHECK(copier.evict_or_cancel_slot(0) == b70::WideD2DStatus::SlotQuarantined);
    CHECK(copier.publish_donor_slot(make_donor_8k(0)) == b70::WideD2DStatus::SlotQuarantined);
    CHECK(copier.clone_prefix_d2d(make_req_8k(2, 1), rcpt) == b70::WideD2DStatus::SlotQuarantined);
    CHECK(copier.shutdown(b70::WideD2DDrainMode::FailIfPinned) == b70::WideD2DStatus::SlotQuarantined);
    CHECK(copier.shutdown(b70::WideD2DDrainMode::WaitForPinned) == b70::WideD2DStatus::SlotQuarantined);

    // Null/failing drain fails closed!
    CHECK(copier.drain_quarantine(nullptr, nullptr) == 0u);
    CHECK(copier.drain_quarantine([](uint64_t) { return false; }, nullptr) == 0u);
    CHECK(copier.metrics().quarantined_dmas == 1u);

    // Confirmed fence drain releases BOTH donor (0) AND target (1)!
    uint64_t drained_fence = 0u;
    CHECK(copier.drain_quarantine([&](uint64_t f) { drained_fence = f; return f != 0u; }) == 1u);
    CHECK(drained_fence != 0u && !copier.is_slot_quarantined(0) && !copier.is_slot_quarantined(1));
    CHECK(copier.is_target_safe_for_host_fallback(1));
    CHECK(copier.publish_donor_slot(make_donor_8k(0)) == b70::WideD2DStatus::Ok);

    // 4. Post-submit throw with bcs_fence_id == 0 (UNKNOWN completion!):
    //    MUST quarantine BOTH donor & target and require explicit full_context_drain_fn (fence wait alone NOT enough)!
    drv.throw_d2d = true;
    drv.write_partial_bcs_fence_on_d2d_fail = false;
    CHECK(copier.clone_prefix_d2d(make_req_8k(0, 3), rcpt) == b70::WideD2DStatus::D2DCopyFailed);
    drv.throw_d2d = false;
    CHECK(copier.is_slot_quarantined(0) && copier.is_slot_quarantined(3));
    CHECK(!copier.is_target_safe_for_host_fallback(3));
    // Fence-only callback CANNOT drain completion_unknown (bcs_fence_id==0)!
    CHECK(copier.drain_quarantine([](uint64_t) { return true; }, nullptr) == 0u);
    CHECK(copier.is_slot_quarantined(0) && copier.is_slot_quarantined(3));
    // Explicit full GPU context drain clears completion_unknown cleanly!
    bool full_drained = false;
    CHECK(copier.drain_quarantine(nullptr, [&]() { full_drained = true; return true; }) == 1u);
    CHECK(full_drained && !copier.is_slot_quarantined(0) && !copier.is_slot_quarantined(3));
    CHECK(copier.is_target_safe_for_host_fallback(3));

    // 5. Guaranteed no-submit (submit_d2d_copy returns false with bcs_fence_id==0, NO throw) -> ZERO quarantine!
    drv.fail_d2d = true;
    drv.write_partial_bcs_fence_on_d2d_fail = false;
    CHECK(copier.clone_prefix_d2d(make_req_8k(0, 3), rcpt) == b70::WideD2DStatus::D2DCopyFailed);
    drv.fail_d2d = false;
    CHECK(!copier.is_slot_quarantined(0) && !copier.is_slot_quarantined(3));
    CHECK(copier.metrics().quarantined_dmas == 0u);

    CHECK(copier.shutdown() == b70::WideD2DStatus::Ok);
}

void test_rollbacks_and_foreign_handle_rejection() {
    FakeD2DDriver drv_a, drv_b;
    b70::WideD2DPrefixCopier copier_a, copier_b;
    b70::WideD2DPrefixCopyConfig cfg{};
    cfg.enabled = true;
    cfg.max_slots = 4;
    cfg.max_copy_bytes = 512ull << 20;
    CHECK(copier_a.configure(cfg, drv_a.make_backend()) == b70::WideD2DStatus::Ok);
    CHECK(copier_b.configure(cfg, drv_b.make_backend()) == b70::WideD2DStatus::Ok);
    CHECK(copier_a.publish_donor_slot(make_donor_8k(0)) == b70::WideD2DStatus::Ok);

    auto req = make_req_8k(0, 1);
    b70::WideD2DCloneReceipt rcpt{};

    // Donor compute fence failures happen BEFORE DMA submission -> zero quarantine!
    drv_a.fail_donor_compute = true;
    CHECK(copier_a.clone_prefix_d2d(req, rcpt) == b70::WideD2DStatus::DonorComputeFenceFailed);
    drv_a.fail_donor_compute = false;
    drv_a.throw_donor_compute = true;
    CHECK(copier_a.clone_prefix_d2d(req, rcpt) == b70::WideD2DStatus::DonorComputeFenceFailed);
    drv_a.throw_donor_compute = false;
    CHECK(copier_a.metrics().active_donor_pins == 0u && copier_a.metrics().quarantined_dmas == 0u);

    // Foreign-copier & stale-epoch pin/token rejection with ZERO mutation to pin_a!
    b70::DonorPinLease pin_a;
    CHECK(copier_a.pin_donor_prefix(req, pin_a) == b70::WideD2DStatus::Ok);
    const auto tok_a = pin_a.token();
    CHECK(copier_b.validate_pin(pin_a) == b70::WideD2DStatus::ForeignCopierHandle);
    CHECK(copier_b.validate_token(tok_a) == b70::WideD2DStatus::ForeignCopierHandle);
    CHECK(copier_b.release_pin(pin_a) == b70::WideD2DStatus::ForeignCopierHandle);
    CHECK(pin_a.valid());
    CHECK(copier_a.validate_pin(pin_a) == b70::WideD2DStatus::Ok);
    CHECK(copier_a.release_pin(pin_a) == b70::WideD2DStatus::Ok);
    CHECK(copier_a.shutdown() == b70::WideD2DStatus::Ok);
    CHECK(copier_a.validate_token(tok_a) == b70::WideD2DStatus::StaleEpoch);
    CHECK(copier_b.shutdown() == b70::WideD2DStatus::Ok);
}

void test_concurrent_tsan_stress() {
    FakeD2DDriver drv;
    b70::WideD2DPrefixCopier copier;
    b70::WideD2DPrefixCopyConfig cfg{};
    cfg.enabled = true;
    cfg.max_slots = 8;
    cfg.max_copy_bytes = 512ull << 20;
    CHECK(copier.configure(cfg, drv.make_backend()) == b70::WideD2DStatus::Ok);

    std::atomic<bool> stop{false};
    std::atomic<uint64_t> clones_ok{0};

    std::vector<std::thread> workers;
    for (int t = 0; t < 4; ++t) {
        workers.emplace_back([&, t] {
            uint64_t iter = 0;
            while (!stop.load(std::memory_order_relaxed)) {
                const uint32_t donor = static_cast<uint32_t>((iter + static_cast<uint64_t>(t)) % 4u);
                const uint32_t target = 4u + static_cast<uint32_t>(t);
                (void)copier.publish_donor_slot(make_donor_8k(donor));
                b70::WideD2DCloneReceipt rcpt{};
                auto st = copier.clone_prefix_d2d(make_req_8k(donor, target), rcpt);
                if (st == b70::WideD2DStatus::Ok) {
                    clones_ok.fetch_add(1, std::memory_order_relaxed);
                }
                if ((iter % 11u) == 0u) {
                    (void)copier.begin_slot_mutation(donor);
                }
                ++iter;
            }
        });
    }

    std::thread life([&] {
        for (int i = 0; i < 10; ++i) {
            std::this_thread::yield();
            CHECK(copier.configure(cfg, drv.make_backend(), b70::WideD2DDrainMode::WaitForPinned) ==
                  b70::WideD2DStatus::Ok);
        }
    });

    life.join();
    stop.store(true, std::memory_order_relaxed);
    for (auto& w : workers) w.join();

    CHECK(copier.shutdown(b70::WideD2DDrainMode::WaitForPinned) == b70::WideD2DStatus::Ok);
    CHECK(copier.metrics().active_donor_pins == 0u);
    CHECK(copier.metrics().active_target_writes == 0u);
    CHECK(copier.metrics().quarantined_dmas == 0u);
    CHECK(clones_ok.load() > 0u);
}

struct ThrowOnCopyWaitBcs {
    using Fn = decltype(b70::WideD2DBackend::wait_bcs_copy_done);
    std::shared_ptr<std::atomic<bool>> arm_throw;
    Fn inner;

    ThrowOnCopyWaitBcs(std::shared_ptr<std::atomic<bool>> arm, Fn fn)
        : arm_throw(std::move(arm)), inner(std::move(fn)) {}

    ThrowOnCopyWaitBcs(const ThrowOnCopyWaitBcs& other)
        : arm_throw(other.arm_throw), inner(other.inner) {
        if (arm_throw && arm_throw->load(std::memory_order_relaxed)) {
            throw std::bad_alloc();
        }
    }
    ThrowOnCopyWaitBcs(ThrowOnCopyWaitBcs&&) noexcept = default;
    ThrowOnCopyWaitBcs& operator=(const ThrowOnCopyWaitBcs&) = default;
    ThrowOnCopyWaitBcs& operator=(ThrowOnCopyWaitBcs&&) noexcept = default;

    bool operator()(uint64_t f) const {
        return inner(f);
    }
};

void test_partial_bcs_fence_throwing_copy_and_aba_incarnation() {
    const auto req = make_req_8k(0, 1);

    // 1. Partial BCS fence drain on submit_d2d_copy return-false & throw:
    {
        FakeD2DDriver drv;
        b70::WideD2DPrefixCopier copier;
        b70::WideD2DPrefixCopyConfig cfg{};
        cfg.enabled = true;
        cfg.max_slots = 4;
        cfg.max_copy_bytes = 512ull << 20;
        CHECK(copier.configure(cfg, drv.make_backend()) == b70::WideD2DStatus::Ok);
        CHECK(copier.publish_donor_slot(make_donor_8k(0)) == b70::WideD2DStatus::Ok);

        uint64_t pins_seen_during_bcs_wait = 0;
        drv.on_wait_bcs_hook = [&]() {
            pins_seen_during_bcs_wait = copier.metrics().active_donor_pins;
        };

        drv.write_partial_bcs_fence_on_d2d_fail = true;
        drv.fail_d2d = true;
        drv.event_log.clear();
        b70::WideD2DCloneReceipt rcpt{};
        CHECK(copier.clone_prefix_d2d(req, rcpt) == b70::WideD2DStatus::D2DCopyFailed);
        CHECK(pins_seen_during_bcs_wait == 1u);
        CHECK(copier.metrics().active_donor_pins == 0u && copier.metrics().quarantined_dmas == 0u);
        CHECK(copier.metrics().bcs_fences_waited == 1u);

        pins_seen_during_bcs_wait = 0;
        drv.fail_d2d = false;
        drv.throw_d2d = true;
        drv.event_log.clear();
        CHECK(copier.clone_prefix_d2d(req, rcpt) == b70::WideD2DStatus::D2DCopyFailed);
        CHECK(pins_seen_during_bcs_wait == 1u);
        CHECK(copier.metrics().active_donor_pins == 0u && copier.metrics().quarantined_dmas == 0u);
        CHECK(copier.metrics().bcs_fences_waited == 2u);
        CHECK(copier.metrics().d2d_copy_exceptions == 1u);

        drv.on_wait_bcs_hook = nullptr;
        CHECK(copier.shutdown() == b70::WideD2DStatus::Ok);
    }

    // 2. Throwing std::function copy constructor in clone_prefix_d2d(): zero leaked pins/target/inflight!
    {
        FakeD2DDriver drv;
        b70::WideD2DPrefixCopier copier;
        b70::WideD2DPrefixCopyConfig cfg{};
        cfg.enabled = true;
        cfg.max_slots = 4;
        cfg.max_copy_bytes = 512ull << 20;

        auto arm = std::make_shared<std::atomic<bool>>(false);
        auto backend = drv.make_backend();
        backend.wait_bcs_copy_done = ThrowOnCopyWaitBcs(arm, std::move(backend.wait_bcs_copy_done));
        CHECK(copier.configure(cfg, std::move(backend)) == b70::WideD2DStatus::Ok);
        CHECK(copier.publish_donor_slot(make_donor_8k(0)) == b70::WideD2DStatus::Ok);

        arm->store(true, std::memory_order_relaxed);
        b70::WideD2DCloneReceipt rcpt{};
        CHECK(copier.clone_prefix_d2d(req, rcpt) == b70::WideD2DStatus::AllocFailed);
        CHECK(copier.metrics().active_donor_pins == 0u && copier.metrics().active_target_writes == 0u);
        CHECK(copier.metrics().alloc_failures == 1u);

        arm->store(false, std::memory_order_relaxed);
        CHECK(copier.clone_prefix_d2d(req, rcpt) == b70::WideD2DStatus::Ok);
        CHECK(copier.shutdown() == b70::WideD2DStatus::Ok);
    }

    // 3. Monotonic donor_incarnation + pin_generation ABA guard on same-epoch slot reuse!
    {
        FakeD2DDriver drv;
        b70::WideD2DPrefixCopier copier;
        b70::WideD2DPrefixCopyConfig cfg{};
        cfg.enabled = true;
        cfg.max_slots = 4;
        cfg.max_copy_bytes = 512ull << 20;
        CHECK(copier.configure(cfg, drv.make_backend()) == b70::WideD2DStatus::Ok);
        CHECK(copier.publish_donor_slot(make_donor_8k(0)) == b70::WideD2DStatus::Ok);

        b70::DonorPinLease p1;
        CHECK(copier.pin_donor_prefix(req, p1) == b70::WideD2DStatus::Ok);
        const auto tok1 = p1.token();
        CHECK(tok1.valid() && copier.validate_token(tok1) == b70::WideD2DStatus::Ok);
        CHECK(copier.release_pin(p1) == b70::WideD2DStatus::Ok);
        CHECK(copier.validate_token(tok1) == b70::WideD2DStatus::InvalidHandle);

        b70::DonorPinLease p2;
        CHECK(copier.pin_donor_prefix(req, p2) == b70::WideD2DStatus::Ok);
        const auto tok2 = p2.token();
        CHECK(tok2.copier_epoch == tok1.copier_epoch &&
              tok2.donor_incarnation == tok1.donor_incarnation &&
              tok2.pin_generation != tok1.pin_generation);
        CHECK(copier.validate_token(tok1) == b70::WideD2DStatus::InvalidHandle);
        CHECK(copier.validate_token(tok2) == b70::WideD2DStatus::Ok);
        CHECK(copier.release_pin(p2) == b70::WideD2DStatus::Ok);

        CHECK(copier.publish_donor_slot(make_donor_8k(0)) == b70::WideD2DStatus::Ok);
        b70::DonorPinLease p3;
        CHECK(copier.pin_donor_prefix(req, p3) == b70::WideD2DStatus::Ok);
        const auto tok3 = p3.token();
        CHECK(tok3.donor_incarnation != tok1.donor_incarnation &&
              tok3.pin_generation != tok2.pin_generation);
        CHECK(copier.validate_token(tok1) == b70::WideD2DStatus::InvalidHandle);
        CHECK(copier.validate_token(tok2) == b70::WideD2DStatus::InvalidHandle);
        CHECK(copier.validate_token(tok3) == b70::WideD2DStatus::Ok);
        CHECK(copier.release_pin(p3) == b70::WideD2DStatus::Ok);
        CHECK(copier.shutdown() == b70::WideD2DStatus::Ok);
    }
}

void test_mid_drain_visibility_and_lifecycle_serialization() {
    FakeD2DDriver drv;
    b70::WideD2DPrefixCopier copier;
    b70::WideD2DPrefixCopyConfig cfg{};
    cfg.enabled = true;
    cfg.max_slots = 6;
    cfg.max_copy_bytes = 512ull << 20;
    CHECK(copier.configure(cfg, drv.make_backend()) == b70::WideD2DStatus::Ok);
    CHECK(copier.publish_donor_slot(make_donor_8k(0)) == b70::WideD2DStatus::Ok);
    CHECK(copier.publish_donor_slot(make_donor_8k(2)) == b70::WideD2DStatus::Ok);

    // Trigger quarantine on 0 -> 1 via failed wait_bcs_copy_done.
    b70::WideD2DCloneReceipt rcpt{};
    drv.fail_bcs = true;
    CHECK(copier.clone_prefix_d2d(make_req_8k(0, 1), rcpt) == b70::WideD2DStatus::BcsCopyFenceFailed);
    drv.fail_bcs = false;

    CHECK(copier.metrics().quarantined_dmas == 1u);
    CHECK(copier.is_slot_quarantined(0) && copier.is_slot_quarantined(1));
    CHECK(!copier.is_target_safe_for_host_fallback(1));

    // Pause mid-drain inside blocking wait_fence_fn, then fail the fence!
    std::promise<void> entered_drain;
    std::promise<void> release_drain;
    auto release_fut = release_drain.get_future().share();
    std::atomic<uint64_t> observed_fence{0u};
    std::atomic<size_t> failed_drain_count{99u};

    std::thread drain_thr([&]() {
        const size_t n = copier.drain_quarantine(
            [&](uint64_t fence_id) -> bool {
                observed_fence.store(fence_id, std::memory_order_relaxed);
                entered_drain.set_value();
                release_fut.wait();
                return false; // Fail the fence!
            },
            nullptr);
        failed_drain_count.store(n, std::memory_order_release);
    });

    entered_drain.get_future().wait();

    // WHILE DRAINING IS IN PROGRESS:
    //   1. Accounting/stats still show the draining record as quarantined & pinned!
    CHECK(copier.metrics().quarantined_dmas == 1u);
    CHECK(copier.is_slot_quarantined(0) && copier.is_slot_quarantined(1));
    CHECK(!copier.is_target_safe_for_host_fallback(1));

    //   2. shutdown() and configure() MUST be rejected with SlotQuarantined!
    CHECK(copier.shutdown(b70::WideD2DDrainMode::FailIfPinned) == b70::WideD2DStatus::SlotQuarantined);
    CHECK(copier.shutdown(b70::WideD2DDrainMode::WaitForPinned) == b70::WideD2DStatus::SlotQuarantined);
    CHECK(copier.configure(cfg, drv.make_backend(), b70::WideD2DDrainMode::FailIfPinned) ==
          b70::WideD2DStatus::SlotQuarantined);
    CHECK(copier.configure(cfg, drv.make_backend(), b70::WideD2DDrainMode::WaitForPinned) ==
          b70::WideD2DStatus::SlotQuarantined);

    //   3. Alternate-slot same-handle AND same-physical-backing reuse MUST be rejected
    //      (for both donor & target handles, even under distinct logical device_handle aliases)!
    auto alt_pub_tgt_kv = make_donor_8k(4);
    alt_pub_tgt_kv.kv_gpu_handle = target_kv_addr(1); // same handle as quarantined target 1!
    alt_pub_tgt_kv.kv_range.device_handle = target_kv_addr(1);
    CHECK(copier.publish_donor_slot(alt_pub_tgt_kv) == b70::WideD2DStatus::SlotQuarantined);

    // Distinct logical device_handle, SAME physical backing (allocation_id, rank_id, context_id)!
    auto alt_pub_tgt_phys_alias = make_donor_8k(4);
    alt_pub_tgt_phys_alias.kv_gpu_handle = 0x7700000000ull;
    alt_pub_tgt_phys_alias.kv_range = make_range(
        target_kv_alloc_id(1), alt_pub_tgt_phys_alias.kv_gpu_handle, 0u, 160ull << 20);
    CHECK(copier.publish_donor_slot(alt_pub_tgt_phys_alias) == b70::WideD2DStatus::SlotQuarantined);

    auto alt_pub_donor_kv = make_donor_8k(4);
    alt_pub_donor_kv.kv_gpu_handle = donor_kv_addr(0); // same handle as quarantined donor 0!
    alt_pub_donor_kv.kv_range.device_handle = donor_kv_addr(0);
    CHECK(copier.publish_donor_slot(alt_pub_donor_kv) == b70::WideD2DStatus::SlotQuarantined);

    auto alt_clone_tgt_kv = make_req_8k(2, 5);
    alt_clone_tgt_kv.target_kv_gpu_handle = target_kv_addr(1); // alternate slot 5, quarantined handle!
    alt_clone_tgt_kv.target_kv_range.device_handle = target_kv_addr(1);
    CHECK(copier.clone_prefix_d2d(alt_clone_tgt_kv, rcpt) == b70::WideD2DStatus::SlotQuarantined);

    auto alt_clone_donor_rec = make_req_8k(2, 5);
    alt_clone_donor_rec.target_rec_gpu_handle = donor_rec_addr(0); // alternate slot 5, quarantined donor rec handle!
    alt_clone_donor_rec.target_rec_range.device_handle = donor_rec_addr(0);
    CHECK(copier.clone_prefix_d2d(alt_clone_donor_rec, rcpt) == b70::WideD2DStatus::SlotQuarantined);

    //   4. Donor slot mutation/eviction & concurrent second drain stay fail-closed!
    CHECK(copier.begin_slot_mutation(0) == b70::WideD2DStatus::SlotQuarantined);
    CHECK(copier.evict_or_cancel_slot(0) == b70::WideD2DStatus::SlotQuarantined);
    CHECK(copier.drain_quarantine([](uint64_t) { return true; }, nullptr) == 0u);

    // Unblock the paused callback so it returns false (failed fence).
    release_drain.set_value();
    drain_thr.join();
    CHECK(observed_fence.load(std::memory_order_relaxed) != 0u);
    CHECK(failed_drain_count.load(std::memory_order_acquire) == 0u);

    // AFTER THE FAILED DRAIN: ALL THREE (shutdown, configure, alternate-slot same-handle reuse)
    // plus stats/pins MUST stay rejected with zero loss!
    CHECK(copier.metrics().quarantined_dmas == 1u);
    CHECK(copier.is_slot_quarantined(0) && copier.is_slot_quarantined(1));
    CHECK(!copier.is_target_safe_for_host_fallback(1));
    CHECK(copier.shutdown(b70::WideD2DDrainMode::FailIfPinned) == b70::WideD2DStatus::SlotQuarantined);
    CHECK(copier.configure(cfg, drv.make_backend(), b70::WideD2DDrainMode::FailIfPinned) ==
          b70::WideD2DStatus::SlotQuarantined);
    CHECK(copier.publish_donor_slot(alt_pub_tgt_kv) == b70::WideD2DStatus::SlotQuarantined);
    CHECK(copier.clone_prefix_d2d(alt_clone_tgt_kv, rcpt) == b70::WideD2DStatus::SlotQuarantined);

    // Throwing wait_fence_fn also preserves the quarantined record with zero loss!
    CHECK(copier.drain_quarantine([](uint64_t) -> bool {
        throw std::runtime_error("injected drain callback throw");
    }, nullptr) == 0u);
    CHECK(copier.metrics().quarantined_dmas == 1u);
    CHECK(copier.shutdown(b70::WideD2DDrainMode::FailIfPinned) == b70::WideD2DStatus::SlotQuarantined);

    // Real successful drain completes -> releases quarantine, allows handle reuse, configure, shutdown!
    CHECK(copier.drain_quarantine([&](uint64_t f) {
        return f == observed_fence.load(std::memory_order_relaxed);
    }, nullptr) == 1u);
    CHECK(copier.metrics().quarantined_dmas == 0u);
    CHECK(!copier.is_slot_quarantined(0) && !copier.is_slot_quarantined(1));
    CHECK(copier.is_target_safe_for_host_fallback(1));
    CHECK(copier.publish_donor_slot(alt_pub_tgt_kv) == b70::WideD2DStatus::Ok);
    CHECK(copier.configure(cfg, drv.make_backend()) == b70::WideD2DStatus::Ok);
    CHECK(copier.shutdown() == b70::WideD2DStatus::Ok);
}

void test_target_as_donor_invalidation_and_restore() {
    FakeD2DDriver drv;
    b70::WideD2DPrefixCopier copier;
    b70::WideD2DPrefixCopyConfig cfg{};
    cfg.enabled = true;
    cfg.max_slots = 6;
    cfg.max_copy_bytes = 512ull << 20;
    CHECK(copier.configure(cfg, drv.make_backend()) == b70::WideD2DStatus::Ok);

    // Donor A (slot 0) advertises prefix A (8192 tokens, hash 0xaaaa...).
    auto donor_a = make_donor_8k(0);
    donor_a.prefix_hash = 0xaaaa111122223333ull;
    CHECK(copier.publish_donor_slot(donor_a) == b70::WideD2DStatus::Ok);

    // Helper to build Donor B (slot 1) advertising an INCOMPATIBLE prefix B (4096 tokens, hash 0xbbbb...).
    auto make_donor_b_old = []() {
        b70::DonorSlotDescriptor b{};
        b.slot_id = 1;
        b.mode_epoch = 1;
        b.kv_epoch = 1;
        b.kv_gpu_handle = target_kv_addr(1);
        b.kv_tokens = 4096;
        b.prefix_len = 4096;
        b.prefix_hash = 0xbbbb999988887777ull;
        b.kv_prefix_bytes = 80ull << 20;
        b.has_recurrent_ckpt_at_prefix = true;
        b.recurrent_ckpt_len = 4096;
        b.recurrent_ckpt_gpu_handle = target_rec_addr(1);
        b.recurrent_ckpt_bytes = 65863680ull;
        b.donor_compute_fence_id = 701u;
        b.kv_range = make_range(target_kv_alloc_id(1), b.kv_gpu_handle, 0u, b.kv_prefix_bytes);
        b.recurrent_range = make_range(target_rec_alloc_id(1), b.recurrent_ckpt_gpu_handle, 0u, b.recurrent_ckpt_bytes);
        return b;
    };

    auto req_a_to_b = make_req_8k(0, 1);
    req_a_to_b.prefix_hash = donor_a.prefix_hash;

    b70::WideD2DCloneRequest req_b_old_to_c{};
    req_b_old_to_c.donor_slot_id = 1;
    req_b_old_to_c.target_slot_id = 2;
    req_b_old_to_c.expected_mode_epoch = 1;
    req_b_old_to_c.expected_kv_epoch = 1;
    req_b_old_to_c.prefix_len = 4096;
    req_b_old_to_c.prefix_hash = 0xbbbb999988887777ull;
    req_b_old_to_c.target_kv_gpu_handle = target_kv_addr(2);
    req_b_old_to_c.target_rec_gpu_handle = target_rec_addr(2);
    req_b_old_to_c.target_kv_range = make_range(target_kv_alloc_id(2), target_kv_addr(2), 0u, 0u);
    req_b_old_to_c.target_rec_range = make_range(target_rec_alloc_id(2), target_rec_addr(2), 0u, 0u);

    auto req_b_new_to_c = make_req_8k(1, 2);
    req_b_new_to_c.prefix_hash = donor_a.prefix_hash;

    CHECK(copier.publish_donor_slot(make_donor_b_old()) == b70::WideD2DStatus::Ok);
    b70::WideD2DCloneReceipt rcpt{};

    // 1. Active pin on B blocks A -> B with TargetBusy!
    {
        b70::DonorPinLease pin_b;
        CHECK(copier.pin_donor_prefix(req_b_old_to_c, pin_b) == b70::WideD2DStatus::Ok);
        CHECK(copier.clone_prefix_d2d(req_a_to_b, rcpt) == b70::WideD2DStatus::TargetBusy);
        pin_b.release();
    }

    // 2. Proven guaranteed no-submit (return false, fence==0, !threw) RESTORES B's old donor descriptor!
    drv.fail_d2d = true;
    drv.write_partial_bcs_fence_on_d2d_fail = false;
    CHECK(copier.clone_prefix_d2d(req_a_to_b, rcpt) == b70::WideD2DStatus::D2DCopyFailed);
    drv.fail_d2d = false;
    CHECK(!copier.is_slot_quarantined(1));
    CHECK(copier.clone_prefix_d2d(req_b_old_to_c, rcpt) == b70::WideD2DStatus::Ok);
    CHECK(rcpt.prefix_hash == 0xbbbb999988887777ull && rcpt.prefix_len == 4096u);

    // 2b. Donor compute fence failure (before submit) ALSO restores B's old donor descriptor!
    drv.fail_donor_compute = true;
    CHECK(copier.clone_prefix_d2d(req_a_to_b, rcpt) == b70::WideD2DStatus::DonorComputeFenceFailed);
    drv.fail_donor_compute = false;
    {
        b70::DonorPinLease pin_b;
        CHECK(copier.pin_donor_prefix(req_b_old_to_c, pin_b) == b70::WideD2DStatus::Ok);
        pin_b.release();
    }

    // 3. Successful A -> B write (GpuD2DRecurrentCopy):
    //    - B's old incompatible donor descriptor is ALREADY detached mid-write!
    //    - After BCS fence + GPU recurrent copy complete, B atomically advertises prefix A,
    //      and reuse of B under its old incompatible identity P_B is REJECTED!
    uint64_t registered_mid_write = 99u;
    b70::WideD2DStatus pin_b_mid_write = b70::WideD2DStatus::Ok;
    drv.on_wait_bcs_hook = [&]() {
        // Slot 2 was published by subcase 2 (old B -> C); slots 0 & 2 are registered, slot 1 is detached!
        registered_mid_write = copier.metrics().registered_donors;
        b70::DonorPinLease tmp_pin;
        pin_b_mid_write = copier.pin_donor_prefix(req_b_old_to_c, tmp_pin);
    };
    CHECK(copier.clone_prefix_d2d(req_a_to_b, rcpt) == b70::WideD2DStatus::Ok);
    drv.on_wait_bcs_hook = nullptr;
    CHECK(registered_mid_write == 2u); // only slot 0 and slot 2 (slot 1 detached before write!)
    CHECK(pin_b_mid_write == b70::WideD2DStatus::DonorPinnedBusy);

    // Reuse of B under its old incompatible identity MUST be rejected!
    CHECK(copier.clone_prefix_d2d(req_b_old_to_c, rcpt) == b70::WideD2DStatus::FallbackToHostCache);
    // Reuse of B under its fresh atomically published identity P_A MUST succeed!
    CHECK(copier.clone_prefix_d2d(req_b_new_to_c, rcpt) == b70::WideD2DStatus::Ok);
    CHECK(rcpt.prefix_hash == donor_a.prefix_hash && rcpt.prefix_len == 8192u);

    // 4. Successful A -> B write in HostRecurrentRestore mode:
    //    old incompatible identity P_B is invalidated, AND B stays unpublished until host
    //    recurrent restore completes!
    CHECK(copier.publish_donor_slot(make_donor_b_old()) == b70::WideD2DStatus::Ok);
    auto req_a_to_b_host_rec = req_a_to_b;
    req_a_to_b_host_rec.recurrent_mode = b70::RecurrentRestoreMode::HostRecurrentRestore;
    req_a_to_b_host_rec.target_rec_gpu_handle = 0u;
    req_a_to_b_host_rec.target_rec_range = {};
    CHECK(copier.clone_prefix_d2d(req_a_to_b_host_rec, rcpt) == b70::WideD2DStatus::Ok);
    CHECK(copier.clone_prefix_d2d(req_b_old_to_c, rcpt) == b70::WideD2DStatus::FallbackToHostCache);
    CHECK(copier.clone_prefix_d2d(req_b_new_to_c, rcpt) == b70::WideD2DStatus::FallbackToHostCache);

    // 5. Unknown-completion throw (fence==0) INVALIDATES B's old donor descriptor permanently
    //    and quarantines until full context drain; reuse under old identity remains rejected!
    CHECK(copier.publish_donor_slot(make_donor_b_old()) == b70::WideD2DStatus::Ok);
    drv.throw_d2d = true;
    drv.write_partial_bcs_fence_on_d2d_fail = false;
    CHECK(copier.clone_prefix_d2d(req_a_to_b, rcpt) == b70::WideD2DStatus::D2DCopyFailed);
    drv.throw_d2d = false;
    CHECK(copier.is_slot_quarantined(0) && copier.is_slot_quarantined(1));
    CHECK(copier.clone_prefix_d2d(req_b_old_to_c, rcpt) == b70::WideD2DStatus::SlotQuarantined);
    CHECK(copier.drain_quarantine(nullptr, []() { return true; }) == 1u);
    CHECK(!copier.is_slot_quarantined(0) && !copier.is_slot_quarantined(1));
    // Old incompatible identity was NOT restored after unknown-completion drain!
    CHECK(copier.clone_prefix_d2d(req_b_old_to_c, rcpt) == b70::WideD2DStatus::FallbackToHostCache);

    // 6. Failed wait_bcs_copy_done ALSO invalidates B's old donor descriptor permanently!
    CHECK(copier.publish_donor_slot(make_donor_b_old()) == b70::WideD2DStatus::Ok);
    drv.fail_bcs = true;
    CHECK(copier.clone_prefix_d2d(req_a_to_b, rcpt) == b70::WideD2DStatus::BcsCopyFenceFailed);
    drv.fail_bcs = false;
    CHECK(copier.drain_quarantine([](uint64_t f) { return f != 0u; }, nullptr) == 1u);
    CHECK(copier.clone_prefix_d2d(req_b_old_to_c, rcpt) == b70::WideD2DStatus::FallbackToHostCache);

    CHECK(copier.shutdown() == b70::WideD2DStatus::Ok);
}

void test_allocator_identity_and_physical_alias_attacks() {
    FakeD2DDriver drv;
    b70::WideD2DPrefixCopier copier;
    b70::WideD2DPrefixCopyConfig cfg{};
    cfg.enabled = true;
    cfg.max_slots = 8;
    cfg.max_copy_bytes = 512ull << 20;
    CHECK(copier.configure(cfg, drv.make_backend()) == b70::WideD2DStatus::Ok);

    b70::WideD2DCloneReceipt rcpt{};

    // 1. Reject allocation_id == 0 fail-closed on publish, clone, and TargetMutationLease!
    {
        auto bad_donor_kv = make_donor_8k(0);
        bad_donor_kv.kv_range.allocation_id = 0u;
        CHECK(copier.publish_donor_slot(bad_donor_kv) == b70::WideD2DStatus::InvalidRequest);

        auto bad_donor_rec = make_donor_8k(0);
        bad_donor_rec.recurrent_range.allocation_id = 0u;
        CHECK(copier.publish_donor_slot(bad_donor_rec) == b70::WideD2DStatus::InvalidRequest);

        CHECK(copier.publish_donor_slot(make_donor_8k(0)) == b70::WideD2DStatus::Ok);

        auto bad_req_kv = make_req_8k(0, 1);
        bad_req_kv.target_kv_range.allocation_id = 0u;
        CHECK(copier.clone_prefix_d2d(bad_req_kv, rcpt) == b70::WideD2DStatus::InvalidRequest);

        auto bad_req_rec = make_req_8k(0, 1);
        bad_req_rec.target_rec_range.allocation_id = 0u;
        CHECK(copier.clone_prefix_d2d(bad_req_rec, rcpt) == b70::WideD2DStatus::InvalidRequest);

        b70::TargetMutationLease bad_lease;
        auto bad_kv = make_range(0u, target_kv_addr(3), 0u, 160ull << 20);
        CHECK(copier.acquire_target_mutation_lease(3, bad_kv, {}, bad_lease) ==
              b70::WideD2DStatus::InvalidRequest);
        CHECK(!bad_lease.valid());
        CHECK(drv.submit_calls.load(std::memory_order_relaxed) == 0);
    }

    // 2. Same physical backing (allocation_id, rank_id, context_id) exposed via DISTINCT logical
    //    device_handle IDs (alias attack!) -> REFUSED before dispatch!
    {
        // Donor 0 KV has (donor_kv_alloc_id(0), rank=0, ctx=1, [0, 160 MiB)).
        // Attacker supplies a brand new logical device_handle 0x9900000000ull pointing into the
        // SAME physical allocation at offset 64 MiB (overlapping [0, 160 MiB))!
        auto phys_alias_req = make_req_8k(0, 1);
        phys_alias_req.target_kv_gpu_handle = 0x9900000000ull;
        phys_alias_req.target_kv_range = make_range(
            donor_kv_alloc_id(0), phys_alias_req.target_kv_gpu_handle, 64ull << 20, 160ull << 20);
        CHECK(copier.clone_prefix_d2d(phys_alias_req, rcpt) == b70::WideD2DStatus::HandleAliased);
        CHECK(drv.submit_calls.load(std::memory_order_relaxed) == 0);

        // Publish donor 2 on distinct allocation. Attempt clone 0 -> 1 whose target aliases
        // live third published donor slot 2 via SAME physical allocation + DISTINCT device_handle!
        CHECK(copier.publish_donor_slot(make_donor_8k(2)) == b70::WideD2DStatus::Ok);
        auto third_slot_alias = make_req_8k(0, 1);
        third_slot_alias.target_kv_gpu_handle = 0x9a00000000ull;
        third_slot_alias.target_kv_range = make_range(
            donor_kv_alloc_id(2), third_slot_alias.target_kv_gpu_handle, 0u, 160ull << 20);
        CHECK(copier.clone_prefix_d2d(third_slot_alias, rcpt) == b70::WideD2DStatus::HandleAliased);
        CHECK(drv.submit_calls.load(std::memory_order_relaxed) == 0);

        // Publish third slot 4 aliasing live donor 2 via same physical backing + distinct handle -> REFUSED!
        auto pub_alias_donor2 = make_donor_8k(4);
        pub_alias_donor2.kv_gpu_handle = 0x9b00000000ull;
        pub_alias_donor2.kv_range = make_range(
            donor_kv_alloc_id(2), pub_alias_donor2.kv_gpu_handle, 32ull << 20, 160ull << 20);
        CHECK(copier.publish_donor_slot(pub_alias_donor2) == b70::WideD2DStatus::HandleAliased);
    }

    // 3. Non-overlapping slices of the SAME slab allocation AND distinct (rank_id / context_id)
    //    with distinct handles are ALLOWED!
    {
        auto non_overlap_slab = make_req_8k(0, 5);
        non_overlap_slab.target_kv_gpu_handle = 0x9c00000000ull;
        // Same allocation_id as donor 0, but offset [256 MiB, 416 MiB) is disjoint from [0, 160 MiB)!
        non_overlap_slab.target_kv_range = make_range(
            donor_kv_alloc_id(0), non_overlap_slab.target_kv_gpu_handle, 256ull << 20, 160ull << 20);
        CHECK(copier.clone_prefix_d2d(non_overlap_slab, rcpt) == b70::WideD2DStatus::Ok);

        // Same allocation_id + same offset [0, 160 MiB), but DIFFERENT rank_id (rank 1 vs rank 0)!
        auto other_rank = make_req_8k(0, 6);
        other_rank.target_kv_gpu_handle = 0x9d00000000ull;
        other_rank.target_kv_range = make_range(
            donor_kv_alloc_id(0), other_rank.target_kv_gpu_handle, 0u, 160ull << 20,
            /*rank_id=*/1u, /*context_id=*/kDefaultContextId);
        CHECK(copier.clone_prefix_d2d(other_rank, rcpt) == b70::WideD2DStatus::Ok);
        CHECK(drv.submit_calls.load(std::memory_order_relaxed) == 2);
    }

    CHECK(copier.shutdown() == b70::WideD2DStatus::Ok);
}

void test_paused_submit_cross_slot_overlap_and_third_slot_refusal() {
    FakeD2DDriver drv;
    b70::WideD2DPrefixCopier copier;
    b70::WideD2DPrefixCopyConfig cfg{};
    cfg.enabled = true;
    cfg.max_slots = 8;
    cfg.max_copy_bytes = 512ull << 20;
    CHECK(copier.configure(cfg, drv.make_backend()) == b70::WideD2DStatus::Ok);
    CHECK(copier.publish_donor_slot(make_donor_8k(0)) == b70::WideD2DStatus::Ok);
    CHECK(copier.publish_donor_slot(make_donor_8k(2)) == b70::WideD2DStatus::Ok);

    // Pause first submit (donor0 -> slot1) mid-callback using std::promise / std::future!
    std::promise<void> in_submit;
    std::promise<void> release_submit;
    auto release_fut = release_submit.get_future().share();
    std::atomic<bool> hooked_first{false};
    drv.on_submit_d2d_hook = [&]() {
        if (!hooked_first.exchange(true, std::memory_order_acq_rel)) {
            in_submit.set_value();
            release_fut.wait();
        }
    };

    b70::WideD2DCloneReceipt rcpt1{};
    std::atomic<b70::WideD2DStatus> st1{b70::WideD2DStatus::Disabled};
    std::thread t1([&]() {
        st1.store(copier.clone_prefix_d2d(make_req_8k(0, 1), rcpt1), std::memory_order_release);
    });

    in_submit.get_future().wait();
    CHECK(drv.submit_calls.load(std::memory_order_relaxed) == 1);

    // WHILE donor0 -> slot1 IS PAUSED MID-SUBMIT:
    b70::WideD2DCloneReceipt rcpt_fail{};

    // 1. Overlapping target donor2 -> slot3 (distinct logical slot ID 3 vs 1, overlapping physical
    //    target allocation via distinct logical device_handle!) -> REFUSED before dispatch!
    auto overlap_target_phys = make_req_8k(2, 3);
    overlap_target_phys.target_kv_gpu_handle = 0x8800000000ull;
    overlap_target_phys.target_kv_range = make_range(
        target_kv_alloc_id(1), overlap_target_phys.target_kv_gpu_handle, 32ull << 20, 160ull << 20);
    CHECK(copier.clone_prefix_d2d(overlap_target_phys, rcpt_fail) == b70::WideD2DStatus::HandleAliased);

    // Overlapping target via same device_handle on slot 3 -> REFUSED before dispatch!
    auto overlap_target_handle = make_req_8k(2, 3);
    overlap_target_handle.target_kv_gpu_handle = target_kv_addr(1) + (16ull << 20);
    overlap_target_handle.target_kv_range.device_handle = overlap_target_handle.target_kv_gpu_handle;
    CHECK(copier.clone_prefix_d2d(overlap_target_handle, rcpt_fail) == b70::WideD2DStatus::HandleAliased);

    // 2. Attempt publish/pin/mutation on a third slot (slot 4) aliasing active destination slot 1
    //    -> ALL REFUSED before dispatch!
    auto pub_third_alias = make_donor_8k(4);
    pub_third_alias.kv_gpu_handle = 0x8900000000ull;
    pub_third_alias.kv_range = make_range(
        target_kv_alloc_id(1), pub_third_alias.kv_gpu_handle, 0u, 160ull << 20);
    CHECK(copier.publish_donor_slot(pub_third_alias) == b70::WideD2DStatus::HandleAliased);

    b70::DonorPinLease pin_alias;
    CHECK(copier.pin_donor_prefix(overlap_target_phys, pin_alias) == b70::WideD2DStatus::HandleAliased);
    CHECK(!pin_alias.valid());

    b70::TargetMutationLease mut_alias;
    CHECK(copier.acquire_target_mutation_lease(
              4, make_range(target_kv_alloc_id(1), 0x8a00000000ull, 0u, 160ull << 20), {}, mut_alias) ==
          b70::WideD2DStatus::HandleAliased);
    CHECK(!mut_alias.valid());

    CHECK(!copier.is_target_safe_for_host_fallback(
        3, make_range(target_kv_alloc_id(1), 0x8800000000ull, 0u, 160ull << 20)));

    // Confirm ZERO additional dispatches reached the backend!
    CHECK(drv.submit_calls.load(std::memory_order_relaxed) == 1);

    // Unblock first submit and wait for completion!
    release_submit.set_value();
    t1.join();
    drv.on_submit_d2d_hook = nullptr;
    CHECK(st1.load(std::memory_order_acquire) == b70::WideD2DStatus::Ok);

    // Now slot 1 is a live published donor, so writing to slot 3 overlapping slot 1's physical
    // allocation is STILL refused until slot 1 is evicted!
    CHECK(copier.clone_prefix_d2d(overlap_target_phys, rcpt_fail) == b70::WideD2DStatus::HandleAliased);
    CHECK(copier.evict_or_cancel_slot(1) == b70::WideD2DStatus::Ok);
    CHECK(copier.clone_prefix_d2d(overlap_target_phys, rcpt_fail) == b70::WideD2DStatus::Ok);

    CHECK(copier.shutdown() == b70::WideD2DStatus::Ok);
}

void test_unpublished_target_mutation_lease_mutual_exclusion() {
    FakeD2DDriver drv;
    b70::WideD2DPrefixCopier copier;
    b70::WideD2DPrefixCopyConfig cfg{};
    cfg.enabled = true;
    cfg.max_slots = 8;
    cfg.max_copy_bytes = 512ull << 20;
    CHECK(copier.configure(cfg, drv.make_backend()) == b70::WideD2DStatus::Ok);
    CHECK(copier.publish_donor_slot(make_donor_8k(0)) == b70::WideD2DStatus::Ok);

    // Slot 3 is completely UNPUBLISHED (never registered as a donor).
    const auto kv3 = make_range(target_kv_alloc_id(3), target_kv_addr(3), 0u, 160ull << 20);
    const auto rec3 = make_range(target_rec_alloc_id(3), target_rec_addr(3), 0u, 65863680ull);

    b70::TargetMutationLease lease;
    CHECK(copier.acquire_target_mutation_lease(3, kv3, rec3, lease) == b70::WideD2DStatus::Ok);
    CHECK(lease.valid());
    CHECK(copier.validate_target_mutation_lease(lease) == b70::WideD2DStatus::Ok);
    CHECK(copier.metrics().active_mutation_leases == 1u);
    CHECK(copier.metrics().active_target_writes == 1u);
    CHECK(!copier.is_target_safe_for_host_fallback(3));
    CHECK(!copier.is_target_safe_for_host_fallback(4, make_range(target_kv_alloc_id(3), 0x8b00000000ull, 0u, 160ull << 20)));

    b70::WideD2DCloneReceipt rcpt{};

    // While TargetMutationLease is held on unpublished slot 3:
    //   1. clone_prefix_d2d targeting slot 3 -> TargetBusy (0 dispatches)!
    CHECK(copier.clone_prefix_d2d(make_req_8k(0, 3), rcpt) == b70::WideD2DStatus::TargetBusy);

    //   2. clone_prefix_d2d targeting DIFFERENT slot 4 whose physical allocation overlaps slot 3
    //      (via distinct logical device_handle!) -> HandleAliased (0 dispatches)!
    auto req_overlap_slot4 = make_req_8k(0, 4);
    req_overlap_slot4.target_kv_gpu_handle = 0x8c00000000ull;
    req_overlap_slot4.target_kv_range = make_range(
        target_kv_alloc_id(3), req_overlap_slot4.target_kv_gpu_handle, 16ull << 20, 160ull << 20);
    CHECK(copier.clone_prefix_d2d(req_overlap_slot4, rcpt) == b70::WideD2DStatus::HandleAliased);

    //   3. publish_donor_slot on slot 3 -> TargetBusy; on slot 4 with overlapping physical range -> HandleAliased!
    auto pub_slot3 = make_donor_8k(3);
    CHECK(copier.publish_donor_slot(pub_slot3) == b70::WideD2DStatus::TargetBusy);

    auto pub_slot4_overlap = make_donor_8k(4);
    pub_slot4_overlap.kv_gpu_handle = 0x8d00000000ull;
    pub_slot4_overlap.kv_range = make_range(
        target_kv_alloc_id(3), pub_slot4_overlap.kv_gpu_handle, 0u, 160ull << 20);
    CHECK(copier.publish_donor_slot(pub_slot4_overlap) == b70::WideD2DStatus::HandleAliased);

    //   4. Second TargetMutationLease on slot 3 -> TargetBusy; on slot 4 overlapping -> HandleAliased!
    b70::TargetMutationLease lease2;
    CHECK(copier.acquire_target_mutation_lease(3, kv3, rec3, lease2) == b70::WideD2DStatus::TargetBusy);
    CHECK(copier.acquire_target_mutation_lease(
              4, make_range(target_kv_alloc_id(3), 0x8e00000000ull, 0u, 160ull << 20), {}, lease2) ==
          b70::WideD2DStatus::HandleAliased);

    //   5. FailIfPinned shutdown refuses while TargetMutationLease is active!
    CHECK(copier.shutdown(b70::WideD2DDrainMode::FailIfPinned) == b70::WideD2DStatus::BusyActivePins);
    CHECK(drv.submit_calls.load(std::memory_order_relaxed) == 0);

    // Release lease -> all operations now succeed cleanly!
    CHECK(copier.release_target_mutation_lease(lease) == b70::WideD2DStatus::Ok);
    CHECK(!lease.valid());
    CHECK(copier.metrics().active_mutation_leases == 0u);
    CHECK(copier.metrics().active_target_writes == 0u);
    CHECK(copier.is_target_safe_for_host_fallback(3));

    CHECK(copier.clone_prefix_d2d(make_req_8k(0, 3), rcpt) == b70::WideD2DStatus::Ok);
    CHECK(drv.submit_calls.load(std::memory_order_relaxed) == 1);

    // Legacy unleased begin_slot_mutation() is retired / fail-closed (unpublished, out-of-range,
    // and unpinned published slots MUST acquire TargetMutationLease instead!).
    CHECK(copier.begin_slot_mutation(5) == b70::WideD2DStatus::InvalidRequest);
    CHECK(copier.begin_slot_mutation(999) == b70::WideD2DStatus::InvalidRequest);
    CHECK(copier.publish_donor_slot(make_donor_8k(5)) == b70::WideD2DStatus::Ok);
    CHECK(copier.begin_slot_mutation(5) == b70::WideD2DStatus::InvalidRequest);

    CHECK(copier.shutdown() == b70::WideD2DStatus::Ok);
}

void test_wave_cm_zero_size_uncertain_mutation_and_publish_authority() {
    FakeD2DDriver drv;
    b70::WideD2DPrefixCopier copier;
    b70::WideD2DPrefixCopyConfig cfg{};
    cfg.enabled = true;
    cfg.max_slots = 8;
    cfg.max_copy_bytes = 512ull << 20;
    CHECK(copier.configure(cfg, drv.make_backend()) == b70::WideD2DStatus::Ok);
    CHECK(copier.publish_donor_slot(make_donor_8k(0)) == b70::WideD2DStatus::Ok);

    b70::WideD2DCloneReceipt rcpt{};

    // 1. Zero/unknown size_bytes on external TargetMutationLease MUST be rejected fail-closed
    //    (NO 1-byte fallback that would miss overlapping intervals like [4096, 160 MiB)!).
    {
        const auto zero_kv = make_range(target_kv_alloc_id(3), target_kv_addr(3), 0u, /*size=*/0u);
        const auto valid_kv = make_range(target_kv_alloc_id(3), target_kv_addr(3), 0u, 160ull << 20);
        const auto zero_rec = make_range(target_rec_alloc_id(3), target_rec_addr(3), 0u, /*size=*/0u);
        const auto offset_overlap_kv = make_range(target_kv_alloc_id(3), 0x7100000000ull, 4096u, 160ull << 20);

        CHECK(!zero_kv.valid(1u));
        CHECK(b70::wide_d2d_detail::buffer_ranges_alias_or_overflow(zero_kv, offset_overlap_kv));
        CHECK(!copier.is_target_safe_for_host_fallback(3, zero_kv));

        b70::TargetMutationLease bad_lease;
        CHECK(copier.acquire_target_mutation_lease(3, zero_kv, {}, bad_lease) ==
              b70::WideD2DStatus::InvalidRequest);
        CHECK(!bad_lease.valid());
        CHECK(copier.acquire_target_mutation_lease(3, valid_kv, zero_rec, bad_lease) ==
              b70::WideD2DStatus::InvalidRequest);
        CHECK(!bad_lease.valid());
        CHECK(copier.metrics().active_mutation_leases == 0u);

        // Now acquire valid non-zero lease [0, 160 MiB) on unpublished slot 3 ->
        // overlapping [4096, 4096 + 160 MiB) on slot 4 is REFUSED before dispatch!
        b70::TargetMutationLease good_lease;
        CHECK(copier.acquire_target_mutation_lease(3, valid_kv, {}, good_lease) ==
              b70::WideD2DStatus::Ok);
        auto overlap_clone = make_req_8k(0, 4);
        overlap_clone.target_kv_gpu_handle = offset_overlap_kv.device_handle;
        overlap_clone.target_kv_range = offset_overlap_kv;
        CHECK(copier.clone_prefix_d2d(overlap_clone, rcpt) == b70::WideD2DStatus::HandleAliased);
        CHECK(drv.submit_calls.load(std::memory_order_relaxed) == 0);
        CHECK(copier.release_target_mutation_lease(good_lease) == b70::WideD2DStatus::Ok);
    }

    // 2. Uncertain failure on external TargetMutationLease:
    //    (a) Paused mid-fence wait, then fence fails -> reservation stays HELD during wait AND
    //        quarantined after failed wait, blocking clones/publish/shutdown until fenced/drained!
    {
        const auto kv3 = make_range(target_kv_alloc_id(3), target_kv_addr(3), 0u, 160ull << 20);
        const auto rec3 = make_range(target_rec_alloc_id(3), target_rec_addr(3), 0u, 65863680ull);
        b70::TargetMutationLease lease;
        CHECK(copier.acquire_target_mutation_lease(3, kv3, rec3, lease) == b70::WideD2DStatus::Ok);

        std::promise<void> in_wait;
        std::promise<void> release_wait;
        auto rel_fut = release_wait.get_future().share();
        std::atomic<b70::WideD2DStatus> wait_st{b70::WideD2DStatus::Ok};

        std::thread waiter([&]() {
            wait_st.store(
                copier.complete_target_mutation_with_fence(
                    lease, 9001u,
                    [&](uint64_t f) -> bool {
                        CHECK(f == 9001u);
                        in_wait.set_value();
                        rel_fut.wait();
                        return false; // Uncertain / failed fence!
                    }),
                std::memory_order_release);
        });

        in_wait.get_future().wait();

        // While fence wait is blocked: reservation MUST remain held!
        CHECK(copier.metrics().active_mutation_leases == 1u);
        CHECK(copier.clone_prefix_d2d(make_req_8k(0, 3), rcpt) == b70::WideD2DStatus::TargetBusy);
        auto overlap_s4 = make_req_8k(0, 4);
        overlap_s4.target_kv_gpu_handle = 0x7200000000ull;
        overlap_s4.target_kv_range = make_range(target_kv_alloc_id(3), 0x7200000000ull, 8192u, 160ull << 20);
        CHECK(copier.clone_prefix_d2d(overlap_s4, rcpt) == b70::WideD2DStatus::HandleAliased);
        CHECK(copier.publish_donor_slot(make_donor_8k(3)) == b70::WideD2DStatus::TargetBusy);
        CHECK(copier.shutdown(b70::WideD2DDrainMode::FailIfPinned) == b70::WideD2DStatus::BusyActivePins);

        release_wait.set_value();
        waiter.join();
        CHECK(wait_st.load(std::memory_order_acquire) == b70::WideD2DStatus::BcsCopyFenceFailed);
        CHECK(!lease.valid());

        // After uncertain/failed fence: slot 3 & its physical interval MUST stay quarantined!
        CHECK(copier.is_slot_quarantined(3));
        CHECK(copier.metrics().quarantined_dmas == 1u);
        CHECK(copier.clone_prefix_d2d(make_req_8k(0, 3), rcpt) == b70::WideD2DStatus::SlotQuarantined);
        CHECK(copier.clone_prefix_d2d(overlap_s4, rcpt) == b70::WideD2DStatus::SlotQuarantined);
        CHECK(copier.publish_donor_slot(make_donor_8k(3)) == b70::WideD2DStatus::SlotQuarantined);
        CHECK(copier.shutdown(b70::WideD2DDrainMode::FailIfPinned) == b70::WideD2DStatus::SlotQuarantined);
        CHECK(drv.submit_calls.load(std::memory_order_relaxed) == 0);

        // Wrong fence refuses drain; exact fence 9001u clears quarantine!
        CHECK(copier.drain_quarantine([](uint64_t f) { return f == 1234u; }, nullptr) == 0u);
        CHECK(copier.drain_quarantine([](uint64_t f) { return f == 9001u; }, nullptr) == 1u);
        CHECK(!copier.is_slot_quarantined(3) && copier.metrics().quarantined_dmas == 0u);
        CHECK(copier.clone_prefix_d2d(make_req_8k(0, 3), rcpt) == b70::WideD2DStatus::Ok);
        CHECK(copier.evict_or_cancel_slot(3) == b70::WideD2DStatus::Ok);
    }

    //    (b) Dropping/unwinding an uncompleted TargetMutationLease (e.g. exception mid-mutation)
    //        automatically quarantines with completion_unknown=true until full context drain!
    {
        const auto kv4 = make_range(target_kv_alloc_id(4), target_kv_addr(4), 0u, 160ull << 20);
        {
            b70::TargetMutationLease unwound_lease;
            CHECK(copier.acquire_target_mutation_lease(4, kv4, {}, unwound_lease) ==
                  b70::WideD2DStatus::Ok);
            // Scope exits WITHOUT explicit completion/release -> fail-closed quarantine!
        }
        CHECK(copier.is_slot_quarantined(4) && copier.metrics().quarantined_dmas == 1u);
        CHECK(copier.clone_prefix_d2d(make_req_8k(0, 4), rcpt) == b70::WideD2DStatus::SlotQuarantined);
        CHECK(copier.publish_donor_slot(make_donor_8k(4)) == b70::WideD2DStatus::SlotQuarantined);
        CHECK(copier.shutdown() == b70::WideD2DStatus::SlotQuarantined);
        // Fence-only drain CANNOT clear completion_unknown; full context drain clears it!
        CHECK(copier.drain_quarantine([](uint64_t) { return true; }, nullptr) == 0u);
        CHECK(copier.drain_quarantine(nullptr, []() { return true; }) == 1u);
        CHECK(!copier.is_slot_quarantined(4) && copier.metrics().quarantined_dmas == 0u);
    }

    // 3. Unpublished legacy begin_slot_mutation refused fail-closed, AND publish without completion
    //    authority NEVER clears an active writer reservation!
    {
        // Unpublished slot 5 and out-of-range slot 64 both fail closed!
        CHECK(copier.begin_slot_mutation(5) == b70::WideD2DStatus::InvalidRequest);
        CHECK(copier.begin_slot_mutation(64) == b70::WideD2DStatus::InvalidRequest);

        // Acquire proper TargetMutationLease on unpublished slot 5.
        const auto kv5 = make_range(donor_kv_alloc_id(5), donor_kv_addr(5), 0u, 160ull << 20);
        const auto rec5 = make_range(donor_rec_alloc_id(5), donor_rec_addr(5), 0u, 65863680ull);
        b70::TargetMutationLease lease5;
        CHECK(copier.acquire_target_mutation_lease(5, kv5, rec5, lease5) == b70::WideD2DStatus::Ok);

        // Unauthenticated publish_donor_slot(5) MUST NOT clear the active write reservation!
        CHECK(copier.publish_donor_slot(make_donor_8k(5)) == b70::WideD2DStatus::TargetBusy);
        CHECK(copier.validate_target_mutation_lease(lease5) == b70::WideD2DStatus::Ok);
        CHECK(copier.metrics().active_mutation_leases == 1u);
        CHECK(copier.clone_prefix_d2d(make_req_8k(0, 5), rcpt) == b70::WideD2DStatus::TargetBusy);

        // Wrong-slot publish_donor_slot_with_lease (slot 6 using slot 5's lease) -> InvalidRequest!
        CHECK(copier.publish_donor_slot_with_lease(
                  make_donor_8k(6), lease5, 9002u, [](uint64_t) { return true; }) ==
              b70::WideD2DStatus::InvalidRequest);
        CHECK(copier.validate_target_mutation_lease(lease5) == b70::WideD2DStatus::Ok);

        // publish_donor_slot_with_lease with failing fence -> quarantines, does NOT publish!
        CHECK(copier.publish_donor_slot_with_lease(
                  make_donor_8k(5), lease5, 9002u, [](uint64_t) { return false; }) ==
              b70::WideD2DStatus::BcsCopyFenceFailed);
        CHECK(!lease5.valid() && copier.is_slot_quarantined(5));
        CHECK(copier.clone_prefix_d2d(make_req_8k(5, 2), rcpt) == b70::WideD2DStatus::SlotQuarantined);
        CHECK(copier.drain_quarantine([](uint64_t f) { return f == 9002u; }, nullptr) == 1u);
        // Verify slot 5 was NOT published on failed fence!
        CHECK(copier.clone_prefix_d2d(make_req_8k(5, 2), rcpt) == b70::WideD2DStatus::FallbackToHostCache);

        // Proper fenced publish_donor_slot_with_lease atomically completes & publishes slot 5!
        b70::TargetMutationLease lease5_ok;
        CHECK(copier.acquire_target_mutation_lease(5, kv5, rec5, lease5_ok) == b70::WideD2DStatus::Ok);
        CHECK(copier.publish_donor_slot_with_lease(
                  make_donor_8k(5), lease5_ok, 9003u, [](uint64_t f) { return f == 9003u; }) ==
              b70::WideD2DStatus::Ok);
        CHECK(!lease5_ok.valid() && copier.metrics().active_mutation_leases == 0u);
        CHECK(copier.clone_prefix_d2d(make_req_8k(5, 2), rcpt) == b70::WideD2DStatus::Ok);
    }

    CHECK(copier.shutdown() == b70::WideD2DStatus::Ok);
}

void test_wave_co_publish_with_lease_interval_containment() {
    FakeD2DDriver drv;
    b70::WideD2DPrefixCopier copier;
    b70::WideD2DPrefixCopyConfig cfg{};
    cfg.enabled = true;
    cfg.max_slots = 8;
    cfg.max_copy_bytes = 512ull << 20;
    CHECK(copier.configure(cfg, drv.make_backend()) == b70::WideD2DStatus::Ok);

    // Reserve slot 5 with explicit non-zero offsets on BOTH KV and recurrent planes:
    //   KV lease:  [64 MiB, 64 MiB + 160 MiB)
    //   Rec lease: [16 MiB, 16 MiB + 65863680)
    constexpr uint64_t kKvOff = 64ull << 20;
    constexpr uint64_t kKvSz = 160ull << 20;
    constexpr uint64_t kRecOff = 16ull << 20;
    constexpr uint64_t kRecSz = 65863680ull;
    const auto kv_lease_r = make_range(donor_kv_alloc_id(5), donor_kv_addr(5), kKvOff, kKvSz);
    const auto rec_lease_r = make_range(donor_rec_alloc_id(5), donor_rec_addr(5), kRecOff, kRecSz);

    auto make_covered_desc = [&]() {
        auto d = make_donor_8k(5);
        d.kv_range = kv_lease_r;
        d.recurrent_range = rec_lease_r;
        return d;
    };

    std::atomic<int> wait_calls{0};
    auto counting_wait_ok = [&](uint64_t f) -> bool {
        wait_calls.fetch_add(1, std::memory_order_relaxed);
        return f != 0u;
    };

    // Part A: Lease covering BOTH KV and recurrent planes -> test Negatives 1 & 2, then Positive!
    {
        b70::TargetMutationLease lease;
        CHECK(copier.acquire_target_mutation_lease(5, kv_lease_r, rec_lease_r, lease) ==
              b70::WideD2DStatus::Ok);

        // Negative 1a: same-slot wrong allocation_id (KV & rec) -> refused BEFORE wait_fence_fn, lease stays valid!
        auto wrong_kv_alloc = make_covered_desc();
        wrong_kv_alloc.kv_range.allocation_id = donor_kv_alloc_id(5) + 999u;
        CHECK(copier.publish_donor_slot_with_lease(wrong_kv_alloc, lease, 9101u, counting_wait_ok) ==
              b70::WideD2DStatus::InvalidRequest);
        CHECK(wait_calls.load(std::memory_order_relaxed) == 0);
        CHECK(lease.valid() && copier.validate_target_mutation_lease(lease) == b70::WideD2DStatus::Ok);

        auto wrong_rec_alloc = make_covered_desc();
        wrong_rec_alloc.recurrent_range.allocation_id = donor_rec_alloc_id(5) + 999u;
        CHECK(copier.publish_donor_slot_with_lease(wrong_rec_alloc, lease, 9101u, counting_wait_ok) ==
              b70::WideD2DStatus::InvalidRequest);
        CHECK(wait_calls.load(std::memory_order_relaxed) == 0);
        CHECK(lease.valid() && copier.validate_target_mutation_lease(lease) == b70::WideD2DStatus::Ok);

        // Negative 1b: same-slot wrong rank_id and wrong context_id -> refused BEFORE wait_fence_fn, lease stays valid!
        auto wrong_rank = make_covered_desc();
        wrong_rank.kv_range.rank_id = kDefaultRankId + 1u;
        CHECK(copier.publish_donor_slot_with_lease(wrong_rank, lease, 9101u, counting_wait_ok) ==
              b70::WideD2DStatus::InvalidRequest);
        CHECK(wait_calls.load(std::memory_order_relaxed) == 0);
        CHECK(lease.valid());

        auto wrong_ctx = make_covered_desc();
        wrong_ctx.kv_range.context_id = kDefaultContextId + 1u;
        CHECK(copier.publish_donor_slot_with_lease(wrong_ctx, lease, 9101u, counting_wait_ok) ==
              b70::WideD2DStatus::InvalidRequest);
        CHECK(wait_calls.load(std::memory_order_relaxed) == 0);
        CHECK(lease.valid());

        // Negative 2a: starts BEFORE lease offset (KV & rec) -> refused BEFORE wait_fence_fn, lease stays valid!
        auto before_kv_off = make_covered_desc();
        before_kv_off.kv_range.offset_bytes = kKvOff - 4096u;
        CHECK(copier.publish_donor_slot_with_lease(before_kv_off, lease, 9101u, counting_wait_ok) ==
              b70::WideD2DStatus::InvalidRequest);
        CHECK(wait_calls.load(std::memory_order_relaxed) == 0);
        CHECK(lease.valid());

        auto before_rec_off = make_covered_desc();
        before_rec_off.recurrent_range.offset_bytes = kRecOff - 4096u;
        CHECK(copier.publish_donor_slot_with_lease(before_rec_off, lease, 9101u, counting_wait_ok) ==
              b70::WideD2DStatus::InvalidRequest);
        CHECK(wait_calls.load(std::memory_order_relaxed) == 0);
        CHECK(lease.valid());

        // Negative 2b: extends PAST lease.offset + lease.size (KV & rec) -> refused BEFORE wait_fence_fn, lease stays valid!
        auto past_kv_end = make_covered_desc();
        past_kv_end.kv_range.size_bytes = kKvSz + 4096u;
        CHECK(copier.publish_donor_slot_with_lease(past_kv_end, lease, 9101u, counting_wait_ok) ==
              b70::WideD2DStatus::InvalidRequest);
        CHECK(wait_calls.load(std::memory_order_relaxed) == 0);
        CHECK(lease.valid());

        auto shifted_past_kv_end = make_covered_desc();
        shifted_past_kv_end.kv_range.offset_bytes = kKvOff + 4096u;
        shifted_past_kv_end.kv_range.size_bytes = kKvSz;
        CHECK(copier.publish_donor_slot_with_lease(shifted_past_kv_end, lease, 9101u, counting_wait_ok) ==
              b70::WideD2DStatus::InvalidRequest);
        CHECK(wait_calls.load(std::memory_order_relaxed) == 0);
        CHECK(lease.valid());

        auto past_rec_end = make_covered_desc();
        past_rec_end.recurrent_range.size_bytes = kRecSz + 4096u;
        CHECK(copier.publish_donor_slot_with_lease(past_rec_end, lease, 9101u, counting_wait_ok) ==
              b70::WideD2DStatus::InvalidRequest);
        CHECK(wait_calls.load(std::memory_order_relaxed) == 0);
        CHECK(lease.valid() && copier.validate_target_mutation_lease(lease) == b70::WideD2DStatus::Ok);

        // Positive: exact covered descriptor passes validation, invokes wait_fence_fn ONCE,
        // releases lease, and publishes atomically!
        auto good_desc = make_covered_desc();
        CHECK(copier.publish_donor_slot_with_lease(good_desc, lease, 9102u, counting_wait_ok) ==
              b70::WideD2DStatus::Ok);
        CHECK(wait_calls.load(std::memory_order_relaxed) == 1);
        CHECK(!lease.valid());
        CHECK(copier.metrics().active_mutation_leases == 0u);

        b70::WideD2DCloneReceipt rcpt{};
        CHECK(copier.clone_prefix_d2d(make_req_8k(5, 2), rcpt) == b70::WideD2DStatus::Ok);
        CHECK(copier.evict_or_cancel_slot(5) == b70::WideD2DStatus::Ok);
        CHECK(copier.evict_or_cancel_slot(2) == b70::WideD2DStatus::Ok);
    }

    // Part B: Negative 3 — KV-only lease (missing recurrent plane) when desc publishes a recurrent plane!
    {
        wait_calls.store(0, std::memory_order_relaxed);
        b70::TargetMutationLease kv_only_lease;
        CHECK(copier.acquire_target_mutation_lease(5, kv_lease_r, /*rec_range=*/{}, kv_only_lease) ==
              b70::WideD2DStatus::Ok);

        // Descriptor WITH recurrent plane MUST be rejected BEFORE wait_fence_fn, keeping lease valid!
        auto with_rec_desc = make_covered_desc();
        CHECK(copier.publish_donor_slot_with_lease(with_rec_desc, kv_only_lease, 9103u, counting_wait_ok) ==
              b70::WideD2DStatus::InvalidRequest);
        CHECK(wait_calls.load(std::memory_order_relaxed) == 0);
        CHECK(kv_only_lease.valid() &&
              copier.validate_target_mutation_lease(kv_only_lease) == b70::WideD2DStatus::Ok);

        // Descriptor WITHOUT recurrent plane (strictly contained KV sub-slice) succeeds!
        auto kv_only_desc = make_covered_desc();
        kv_only_desc.has_recurrent_ckpt_at_prefix = false;
        kv_only_desc.recurrent_ckpt_len = 0u;
        kv_only_desc.recurrent_ckpt_gpu_handle = 0u;
        kv_only_desc.recurrent_ckpt_bytes = 0u;
        kv_only_desc.recurrent_range = {};
        kv_only_desc.kv_range.offset_bytes = kKvOff + 4096u;
        kv_only_desc.kv_range.size_bytes = kKvSz - 4096u;
        kv_only_desc.kv_prefix_bytes = kKvSz - 4096u;
        CHECK(copier.publish_donor_slot_with_lease(kv_only_desc, kv_only_lease, 9104u, counting_wait_ok) ==
              b70::WideD2DStatus::Ok);
        CHECK(wait_calls.load(std::memory_order_relaxed) == 1);
        CHECK(!kv_only_lease.valid());
    }

    CHECK(copier.shutdown() == b70::WideD2DStatus::Ok);
}

} // namespace

int main() {
    test_default_off_and_env_parser();
    test_pin_protection_recurrent_alignment_and_provenance();
    test_donor_target_quarantine_aliasing_and_exclusive_target_lease();
    test_rollbacks_and_foreign_handle_rejection();
    test_concurrent_tsan_stress();
    test_partial_bcs_fence_throwing_copy_and_aba_incarnation();
    test_mid_drain_visibility_and_lifecycle_serialization();
    test_target_as_donor_invalidation_and_restore();
    test_allocator_identity_and_physical_alias_attacks();
    test_paused_submit_cross_slot_overlap_and_third_slot_refusal();
    test_unpublished_target_mutation_lease_mutual_exclusion();
    test_wave_cm_zero_size_uncertain_mutation_and_publish_authority();
    test_wave_co_publish_with_lease_interval_containment();

    const int checks = g_checks.load();
    const int fails = g_failures.load();
    std::printf("test_wide_d2d_prefix_copy_636_cpu: %d/%d checks passed\n",
                checks - fails, checks);
    return (fails == 0) ? 0 : 1;
}
