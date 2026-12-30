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

// Non-overlapping well-spaced GPU base addresses (each slot gets 1 GiB KV + 1 GiB Rec stride).
constexpr uint64_t kSlotStride = 0x100000000ull; // 4 GiB
constexpr uint64_t donor_kv_addr(uint32_t slot) noexcept { return 0x1000000000ull + slot * kSlotStride; }
constexpr uint64_t donor_rec_addr(uint32_t slot) noexcept { return 0x2000000000ull + slot * kSlotStride; }
constexpr uint64_t target_kv_addr(uint32_t slot) noexcept { return 0x3000000000ull + slot * kSlotStride; }
constexpr uint64_t target_rec_addr(uint32_t slot) noexcept { return 0x4000000000ull + slot * kSlotStride; }

struct FakeD2DDriver {
    std::mutex mu;
    uint64_t next_bcs_fence = 4000;
    std::vector<std::string> event_log;

    bool fail_donor_compute = false;
    bool throw_donor_compute = false;
    bool fail_d2d = false;
    bool throw_d2d = false;
    bool write_partial_bcs_fence_on_d2d_fail = false;
    bool fail_bcs = false;
    bool throw_bcs = false;
    bool inject_alloc_fail = false;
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
        CHECK(copier.clone_prefix_d2d(alias_eq, rcpt) == b70::WideD2DStatus::HandleAliased);

        auto alias_overlap = make_req_8k(0, 1);
        alias_overlap.target_kv_gpu_handle = donor_kv_addr(0) + (64ull << 20); // overlaps 160 MiB donor KV!
        CHECK(copier.clone_prefix_d2d(alias_overlap, rcpt) == b70::WideD2DStatus::HandleAliased);

        auto alias_cross = make_req_8k(0, 1);
        alias_cross.target_rec_gpu_handle = donor_kv_addr(0) + 4096u; // target rec overlaps donor KV!
        CHECK(copier.clone_prefix_d2d(alias_cross, rcpt) == b70::WideD2DStatus::HandleAliased);

        auto alias_self_target = make_req_8k(0, 1);
        alias_self_target.target_rec_gpu_handle = alias_self_target.target_kv_gpu_handle + 1024u;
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

} // namespace

int main() {
    test_default_off_and_env_parser();
    test_pin_protection_recurrent_alignment_and_provenance();
    test_donor_target_quarantine_aliasing_and_exclusive_target_lease();
    test_rollbacks_and_foreign_handle_rejection();
    test_concurrent_tsan_stress();
    test_partial_bcs_fence_throwing_copy_and_aba_incarnation();

    const int checks = g_checks.load();
    const int fails = g_failures.load();
    std::printf("test_wide_d2d_prefix_copy_636_cpu: %d/%d checks passed\n",
                checks - fails, checks);
    return (fails == 0) ? 0 : 1;
}
