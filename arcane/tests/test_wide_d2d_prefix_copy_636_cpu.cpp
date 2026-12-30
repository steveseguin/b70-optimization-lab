// CPU-only adversarial & TSan gate for Qwen4 Wide Live-Slot D2D Prefix Copy (#636 Stage 1).
// Verifies:
//   1. Default-OFF strict opt-in env parser + bounded max_slots & max_copy_bytes config.
//   2. Immutable prefix-span DonorPinLease preventing donor mutation/eviction/reset during copy.
//   3. Exact recurrent/SSM checkpoint alignment at prefix boundary + clean fail-closed
//      FallbackToHostCache on mutating/canceled/evicted/mismatched mode/KV epoch/missing ckpt.
//   4. Explicit donor compute-done & BCS D2D copy-done fence ordering + atomic pin rollback
//      on fence/copy failure or thrown exceptions.
//   5. Foreign-copier & stale-epoch pin/token rejection with zero state mutations.
//   6. Multi-threaded TSan stress racing concurrent clones, donor mutations/publishes, and
//      WaitForPinned configure()/shutdown() serialized via lifecycle_mu_.

#include "runtime/wide_d2d_prefix_copy.hpp"

#include <atomic>
#include <cstdint>
#include <cstdio>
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
    d.kv_gpu_handle = 1000u + slot_id;
    d.kv_tokens = 8192;
    d.prefix_len = 8192;
    d.prefix_hash = 0xfeedface12345678ull;
    d.kv_prefix_bytes = 160ull << 20; // 8K Qwen4 FP16 KV = 160 MiB
    d.has_recurrent_ckpt_at_prefix = true;
    d.recurrent_ckpt_len = 8192;
    d.recurrent_ckpt_gpu_handle = 2000u + slot_id;
    d.recurrent_ckpt_bytes = 65863680ull; // ~62.81 MiB FP32 GDN ckpt
    d.donor_compute_fence_id = 700u + slot_id;
    return d;
}

void test_default_off_and_env_parser() {
    b70::WideD2DPrefixCopier copier;
    CHECK(!copier.enabled());
    b70::WideD2DCloneReceipt rcpt{};
    CHECK(copier.clone_prefix_d2d({0, 1, 1, 1, 8192, 0x1, 9001, 9002}, rcpt) == b70::WideD2DStatus::Disabled);

    auto c0 = b70::parse_wide_d2d_prefix_copy_env(nullptr, nullptr, nullptr);
    CHECK(!c0.enabled && !c0.invalid_env && c0.max_slots == 64u && c0.max_copy_bytes == (1024ull << 20));
    auto c1 = b70::parse_wide_d2d_prefix_copy_env("1", "32", "768");
    CHECK(c1.enabled && !c1.invalid_env && c1.max_slots == 32u && c1.max_copy_bytes == (768ull << 20));

    auto b1 = b70::parse_wide_d2d_prefix_copy_env("maybe", nullptr, nullptr);
    CHECK(!b1.enabled && b1.invalid_env);
    auto b2 = b70::parse_wide_d2d_prefix_copy_env("1", "1", "512"); // < 2 slots
    CHECK(!b2.enabled && b2.invalid_env);
    auto b3 = b70::parse_wide_d2d_prefix_copy_env("1", "16", "9999"); // > 4096 MiB ceiling
    CHECK(!b3.enabled && b3.invalid_env);
}

void test_pin_protection_recurrent_alignment_and_fallbacks() {
    FakeD2DDriver drv;
    b70::WideD2DPrefixCopier copier;
    b70::WideD2DPrefixCopyConfig cfg{};
    cfg.enabled = true;
    cfg.max_slots = 8;
    cfg.max_copy_bytes = 768ull << 20; // fits 32K FP16 KV (640 MiB) + 62.81 MiB GDN ckpt
    CHECK(copier.configure(cfg, drv.make_backend()) == b70::WideD2DStatus::Ok);

    CHECK(copier.publish_donor_slot(make_donor_8k(0)) == b70::WideD2DStatus::Ok);

    // 1. Clean 8K live-slot D2D clone: strict fence order wait_donor_compute -> d2d -> wait_bcs!
    b70::WideD2DCloneRequest req{0, 1, 1, 1, 8192, 0xfeedface12345678ull, 9001, 9002};
    b70::WideD2DCloneReceipt rcpt{};
    drv.event_log.clear();
    CHECK(copier.clone_prefix_d2d(req, rcpt) == b70::WideD2DStatus::Ok);
    CHECK(rcpt.kv_bytes_copied == (160ull << 20));
    CHECK(rcpt.recurrent_bytes_copied == 65863680ull);
    CHECK(drv.event_log.size() == 3u);
    CHECK(drv.event_log[0] == "wait_donor_compute:700");
    CHECK(drv.event_log[1].rfind("d2d:1000->9001:", 0) == 0);
    CHECK(drv.event_log[2].rfind("wait_bcs:", 0) == 0);
    CHECK(copier.metrics().active_donor_pins == 0u);

    // 2. Active DonorPinLease blocks donor mutation, republish, eviction, AND FailIfPinned shutdown!
    b70::DonorPinLease pin;
    CHECK(copier.pin_donor_prefix(req, pin) == b70::WideD2DStatus::Ok);
    CHECK(pin.valid() && copier.metrics().active_donor_pins == 1u);
    CHECK(copier.begin_slot_mutation(0) == b70::WideD2DStatus::DonorPinnedBusy);
    CHECK(copier.publish_donor_slot(make_donor_8k(0)) == b70::WideD2DStatus::DonorPinnedBusy);
    CHECK(copier.evict_or_cancel_slot(0) == b70::WideD2DStatus::DonorPinnedBusy);
    CHECK(copier.shutdown(b70::WideD2DDrainMode::FailIfPinned) == b70::WideD2DStatus::BusyActivePins);
    // Because slot 0 was marked mutating/canceled, a SECOND clone immediately falls back to HostPrefixCache!
    CHECK(copier.clone_prefix_d2d(req, rcpt) == b70::WideD2DStatus::FallbackToHostCache);
    pin.release();
    CHECK(copier.metrics().active_donor_pins == 0u);

    // 3. Fail-closed fallback on EVERY mismatch condition (0 D2D copies submitted!):
    drv.event_log.clear();
    // (a) Missing/misaligned recurrent checkpoint at prefix boundary!
    auto no_rec = make_donor_8k(2);
    no_rec.has_recurrent_ckpt_at_prefix = false;
    CHECK(copier.publish_donor_slot(no_rec) == b70::WideD2DStatus::Ok);
    auto r2 = req;
    r2.donor_slot_id = 2;
    CHECK(copier.clone_prefix_d2d(r2, rcpt) == b70::WideD2DStatus::FallbackToHostCache);

    auto mis_rec = make_donor_8k(3);
    mis_rec.recurrent_ckpt_len = 4096; // misaligned boundary != 8192!
    CHECK(copier.publish_donor_slot(mis_rec) == b70::WideD2DStatus::Ok);
    auto r3 = req;
    r3.donor_slot_id = 3;
    CHECK(copier.clone_prefix_d2d(r3, rcpt) == b70::WideD2DStatus::FallbackToHostCache);

    // (b) Mode epoch or KV epoch mismatch!
    CHECK(copier.publish_donor_slot(make_donor_8k(4, /*mode_ep=*/2, /*kv_ep=*/1)) == b70::WideD2DStatus::Ok);
    auto r4 = req;
    r4.donor_slot_id = 4;
    CHECK(copier.clone_prefix_d2d(r4, rcpt) == b70::WideD2DStatus::FallbackToHostCache);

    // (c) Prefix hash mismatch!
    auto r4_hash = r4;
    r4_hash.expected_mode_epoch = 2;
    r4_hash.prefix_hash = 0xdeadbeefull;
    CHECK(copier.clone_prefix_d2d(r4_hash, rcpt) == b70::WideD2DStatus::FallbackToHostCache);

    // (d) Oversize copy > max_copy_bytes!
    auto big = make_donor_8k(5);
    big.kv_prefix_bytes = 900ull << 20;
    CHECK(copier.publish_donor_slot(big) == b70::WideD2DStatus::Ok);
    auto r5 = req;
    r5.donor_slot_id = 5;
    CHECK(copier.clone_prefix_d2d(r5, rcpt) == b70::WideD2DStatus::CopyOversize);
    CHECK(drv.event_log.empty()); // ZERO D2D copies submitted across all fallback/oversize rejections!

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

    b70::WideD2DCloneRequest req{0, 1, 1, 1, 8192, 0xfeedface12345678ull, 9001, 9002};
    b70::WideD2DCloneReceipt rcpt{};

    // Fault injection on donor compute fence, D2D copy, and BCS fence (both false & throw):
    // EVERY failure must release DonorPinLease cleanly (0 leaked pins)!
    drv_a.fail_donor_compute = true;
    CHECK(copier_a.clone_prefix_d2d(req, rcpt) == b70::WideD2DStatus::DonorComputeFenceFailed);
    drv_a.fail_donor_compute = false;
    drv_a.throw_donor_compute = true;
    CHECK(copier_a.clone_prefix_d2d(req, rcpt) == b70::WideD2DStatus::DonorComputeFenceFailed);
    drv_a.throw_donor_compute = false;

    drv_a.fail_d2d = true;
    CHECK(copier_a.clone_prefix_d2d(req, rcpt) == b70::WideD2DStatus::D2DCopyFailed);
    drv_a.fail_d2d = false;
    drv_a.throw_d2d = true;
    CHECK(copier_a.clone_prefix_d2d(req, rcpt) == b70::WideD2DStatus::D2DCopyFailed);
    drv_a.throw_d2d = false;

    drv_a.fail_bcs = true;
    CHECK(copier_a.clone_prefix_d2d(req, rcpt) == b70::WideD2DStatus::BcsCopyFenceFailed);
    drv_a.fail_bcs = false;
    drv_a.throw_bcs = true;
    CHECK(copier_a.clone_prefix_d2d(req, rcpt) == b70::WideD2DStatus::BcsCopyFenceFailed);
    drv_a.throw_bcs = false;
    CHECK(copier_a.metrics().active_donor_pins == 0u);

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
                auto st = copier.clone_prefix_d2d(
                    {donor, target, 1, 1, 8192, 0xfeedface12345678ull, 9000u + target, 9100u + target}, rcpt);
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
    const b70::WideD2DCloneRequest req{0, 1, 1, 1, 8192, 0xfeedface12345678ull, 9001, 9002};

    // 1. Partial BCS fence drain on submit_d2d_copy return-false & throw:
    //    MUST call wait_bcs_copy_done(partial_fence) WHILE DonorPinLease is STILL active!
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

        // (a) Partial BCS fence + return false
        drv.write_partial_bcs_fence_on_d2d_fail = true;
        drv.fail_d2d = true;
        drv.event_log.clear();
        b70::WideD2DCloneReceipt rcpt{};
        CHECK(copier.clone_prefix_d2d(req, rcpt) == b70::WideD2DStatus::D2DCopyFailed);
        CHECK(pins_seen_during_bcs_wait == 1u);
        CHECK(copier.metrics().active_donor_pins == 0u);
        CHECK(copier.metrics().bcs_fences_waited == 1u);
        CHECK(drv.event_log.size() == 4u);
        CHECK(drv.event_log[2].rfind("partial_bcs_fence:", 0) == 0);
        CHECK(drv.event_log[3].rfind("wait_bcs:", 0) == 0);

        // (b) Partial BCS fence + throw
        pins_seen_during_bcs_wait = 0;
        drv.fail_d2d = false;
        drv.throw_d2d = true;
        drv.event_log.clear();
        CHECK(copier.clone_prefix_d2d(req, rcpt) == b70::WideD2DStatus::D2DCopyFailed);
        CHECK(pins_seen_during_bcs_wait == 1u);
        CHECK(copier.metrics().active_donor_pins == 0u);
        CHECK(copier.metrics().bcs_fences_waited == 2u);
        CHECK(copier.metrics().d2d_copy_exceptions == 1u);

        drv.on_wait_bcs_hook = nullptr;
        CHECK(copier.shutdown() == b70::WideD2DStatus::Ok);
    }

    // 2. Throwing std::function copy constructor in clone_prefix_d2d(): zero leaked pins/inflight!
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
        CHECK(copier.metrics().active_donor_pins == 0u);
        CHECK(copier.metrics().alloc_failures == 1u);

        // Disarm -> immediate clone & shutdown prove zero leaked inflight_copies or pins!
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
        CHECK(tok1.valid());
        CHECK(copier.validate_token(tok1) == b70::WideD2DStatus::Ok);
        CHECK(copier.release_pin(p1) == b70::WideD2DStatus::Ok);
        // Released token MUST fail immediately while active_pins == 0!
        CHECK(copier.validate_token(tok1) == b70::WideD2DStatus::InvalidHandle);

        // Re-pin EXACT SAME donor slot 0 in SAME epoch WITHOUT republishing -> new pin_generation!
        b70::DonorPinLease p2;
        CHECK(copier.pin_donor_prefix(req, p2) == b70::WideD2DStatus::Ok);
        const auto tok2 = p2.token();
        CHECK(tok2.copier_epoch == tok1.copier_epoch);
        CHECK(tok2.donor_incarnation == tok1.donor_incarnation);
        CHECK(tok2.pin_generation != tok1.pin_generation);
        CHECK(copier.validate_token(tok1) == b70::WideD2DStatus::InvalidHandle);
        CHECK(copier.validate_token(tok2) == b70::WideD2DStatus::Ok);
        CHECK(copier.release_pin(p2) == b70::WideD2DStatus::Ok);

        // Republish slot 0 with identical descriptor in SAME epoch -> new donor_incarnation!
        CHECK(copier.publish_donor_slot(make_donor_8k(0)) == b70::WideD2DStatus::Ok);
        b70::DonorPinLease p3;
        CHECK(copier.pin_donor_prefix(req, p3) == b70::WideD2DStatus::Ok);
        const auto tok3 = p3.token();
        CHECK(tok3.copier_epoch == tok1.copier_epoch);
        CHECK(tok3.donor_incarnation != tok1.donor_incarnation);
        CHECK(tok3.pin_generation != tok2.pin_generation);
        CHECK(copier.validate_token(tok1) == b70::WideD2DStatus::InvalidHandle);
        CHECK(copier.validate_token(tok2) == b70::WideD2DStatus::InvalidHandle);
        CHECK(copier.validate_token(tok3) == b70::WideD2DStatus::Ok);
        CHECK(copier.validate_pin(p3) == b70::WideD2DStatus::Ok);

        CHECK(copier.release_pin(p3) == b70::WideD2DStatus::Ok);
        CHECK(copier.shutdown() == b70::WideD2DStatus::Ok);
    }
}

} // namespace

int main() {
    test_default_off_and_env_parser();
    test_pin_protection_recurrent_alignment_and_fallbacks();
    test_rollbacks_and_foreign_handle_rejection();
    test_concurrent_tsan_stress();
    test_partial_bcs_fence_throwing_copy_and_aba_incarnation();

    const int checks = g_checks.load();
    const int fails = g_failures.load();
    std::printf("test_wide_d2d_prefix_copy_636_cpu: %d/%d checks passed\n",
                checks - fails, checks);
    return (fails == 0) ? 0 : 1;
}
