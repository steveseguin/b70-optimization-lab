// CPU-only adversarial & TSan gate for Muse TP Exchange-Window Prefetch Pacer (#653 Stage 1).
// Verifies ALL B-Line v1.5.9 #134 hardening invariants:
//   1. Default-OFF strict opt-in env parser + bounded L2 budget (<= 18 MiB) & wait ceilings.
//   2. Fail-closed rejection of non-positive rates, shapes, zero budgets, and > 18 MiB caps.
//   3. 64-bit overflow-safe pacing accumulator & due-time arithmetic (including timestamps
//      near UINT64_MAX and huge byte*1e9 products without wraparound!).
//   4. Strict bounded wait ceiling enforcement & per-window L2 budget enforcement (both
//      strict reject and allow_partial_clamp modes).
//   5. Strict layer-format guard preventing INT4 correction allocation on ANY non-INT4 layer
//      (Q4_K, Q8_0, BF16, FP16, FP32, Unknown -> NonInt4CorrectionForbidden, 0 bytes allocated!).
//   6. Foreign-pacer & stale-epoch ticket/correction handle rejection with zero mutation.
//   7. Multi-threaded TSan stress: concurrent hot plan_and_pace() + begin_exchange_window() +
//      plan_int4_correction() racing lifecycle_mu_ serialized configure()/shutdown().

#include "runtime/tp_exchange_prefetch_pacer.hpp"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <limits>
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

void test_default_off_env_and_invalid_configs() {
    b70::TpExchangePrefetchPacer pacer;
    CHECK(!pacer.enabled());
    uint64_t wseq = 99;
    CHECK(pacer.begin_exchange_window(1000, 30'000, wseq) == b70::TpPrefetchPacerStatus::Disabled);

    // Pure env parser: strictly default-OFF.
    {
        auto c0 = b70::parse_tp_exchange_prefetch_env(nullptr, nullptr, nullptr);
        CHECK(!c0.enabled && !c0.invalid_env && c0.l2_budget_bytes == (12ull << 20));
        auto c1 = b70::parse_tp_exchange_prefetch_env("0", "12", "100");
        CHECK(!c1.enabled && !c1.invalid_env);
        auto c2 = b70::parse_tp_exchange_prefetch_env(" 1 ", " 16 ", " 150 ");
        CHECK(c2.enabled && !c2.invalid_env && c2.l2_budget_bytes == (16ull << 20) && c2.max_wait_ns == 150'000ull);
    }
    // Invalid env values fail closed (including > 18 MiB BMG L2 cap and > 5000 us wait ceiling!).
    {
        auto b1 = b70::parse_tp_exchange_prefetch_env("sometimes", nullptr, nullptr);
        CHECK(!b1.enabled && b1.invalid_env);
        auto b2 = b70::parse_tp_exchange_prefetch_env("1", "0", "100");
        CHECK(!b2.enabled && b2.invalid_env);
        auto b3 = b70::parse_tp_exchange_prefetch_env("1", "24", "100"); // > 18 MiB conservative L2 cap!
        CHECK(!b3.enabled && b3.invalid_env);
        auto b4 = b70::parse_tp_exchange_prefetch_env("1", "12", "0");
        CHECK(!b4.enabled && b4.invalid_env);
        auto b5 = b70::parse_tp_exchange_prefetch_env("1", "12", "10000"); // > 5000 us ceiling!
        CHECK(!b5.enabled && b5.invalid_env);
    }

    // Fail-closed rejection of non-positive rates / zero budgets / oversize caps on configure().
    b70::TpPrefetchPacerConfig bad{};
    bad.enabled = true;
    bad.rate_bytes_per_sec = 0; // non-positive rate!
    bad.l2_budget_bytes = 12ull << 20;
    bad.max_slice_bytes = 8ull << 20;
    bad.max_wait_ns = 100'000ull;
    CHECK(pacer.configure(bad) == b70::TpPrefetchPacerStatus::InvalidConfig);

    bad.rate_bytes_per_sec = 500'000'000'000ull;
    bad.l2_budget_bytes = 0; // zero budget!
    CHECK(pacer.configure(bad) == b70::TpPrefetchPacerStatus::InvalidConfig);

    bad.l2_budget_bytes = 20ull << 20; // > 18 MiB!
    CHECK(pacer.configure(bad) == b70::TpPrefetchPacerStatus::InvalidConfig);

    bad.l2_budget_bytes = 12ull << 20;
    bad.max_slice_bytes = 14ull << 20; // > l2_budget_bytes!
    CHECK(pacer.configure(bad) == b70::TpPrefetchPacerStatus::InvalidConfig);

    bad.max_slice_bytes = 8ull << 20;
    bad.max_wait_ns = 0;
    CHECK(pacer.configure(bad) == b70::TpPrefetchPacerStatus::InvalidConfig);
    bad.max_wait_ns = b70::kTpPrefetchHardMaxWaitNs + 1u;
    CHECK(pacer.configure(bad) == b70::TpPrefetchPacerStatus::InvalidConfig);
    CHECK(!pacer.enabled());
}

void test_overflow_safe_pacing_ceilings_and_budget() {
    // 1. Direct unit check of overflow-safe 64-bit mul_div_u64_ceil (large 64-bit operands!).
    {
        uint64_t q = 0;
        CHECK(!b70::tp_prefetch_detail::mul_div_u64_ceil(100, 100, 0, q));
        // (12 MiB * 1e9) = 1.258e16 -> fits, exact check against 500 GB/s:
        CHECK(b70::tp_prefetch_detail::mul_div_u64_ceil(12ull << 20, 1'000'000'000ull, 500'000'000'000ull, q));
        CHECK(q == 25'166ull); // ceil(12,582,912 * 1e9 / 5e11) = ceil(25,165.824) = 25,166 ns
        // True 128-bit intermediate product (> UINT64_MAX!): (10^12 * 10^9) / 10^11 = 10^10!
        CHECK(b70::tp_prefetch_detail::mul_div_u64_ceil(1'000'000'000'000ull, 1'000'000'000ull, 100'000'000'000ull, q));
        CHECK(q == 10'000'000'000ull);
        // Quotient > UINT64_MAX MUST return false (overflow caught cleanly!).
        CHECK(!b70::tp_prefetch_detail::mul_div_u64_ceil(std::numeric_limits<uint64_t>::max(), 100ull, 50ull, q));
    }

    b70::TpExchangePrefetchPacer pacer;
    b70::TpPrefetchPacerConfig cfg{};
    cfg.enabled = true;
    cfg.rate_bytes_per_sec = 500'000'000'000ull; // 500 GB/s (~B70 sustained GDDR6 budget)
    cfg.l2_budget_bytes = 12ull << 20;           // 12 MiB L2 cap
    cfg.max_slice_bytes = 9ull << 20;            // 9 MiB max per slice (fits Muse TP2 QKV 8.62 MiB!)
    cfg.max_wait_ns = 60'000ull;                 // 60 us wait ceiling
    CHECK(pacer.configure(cfg) == b70::TpPrefetchPacerStatus::Ok);

    // Reject window duration exceeding max_wait_ns or overflowing now_ns + duration!
    uint64_t wseq = 0;
    CHECK(pacer.begin_exchange_window(1'000'000ull, 0ull, wseq) == b70::TpPrefetchPacerStatus::InvalidRequest);
    CHECK(pacer.begin_exchange_window(1'000'000ull, 100'000ull, wseq) == b70::TpPrefetchPacerStatus::WaitCeilingExceeded);
    CHECK(pacer.begin_exchange_window(std::numeric_limits<uint64_t>::max() - 100ull, 10'000ull, wseq) ==
          b70::TpPrefetchPacerStatus::Overflow);

    // Open a 30 us B70 TP2 exchange window (effective budget = min(12 MiB, 500GB/s*30us=15MB) = 12 MiB).
    CHECK(pacer.begin_exchange_window(1'000'000ull, 30'000ull, wseq) == b70::TpPrefetchPacerStatus::Ok);
    CHECK(wseq == 1u);

    // Invalid shapes (rows=0, cols=0, bytes=0, format=Unknown) fail closed!
    b70::PrefetchWindowTicket tk{};
    CHECK(pacer.plan_and_pace({0, b70::PrefetchLayerFormat::Unknown, 16, 16, 1024, 1'000'000ull, false}, tk) ==
          b70::TpPrefetchPacerStatus::InvalidRequest);
    CHECK(pacer.plan_and_pace({0, b70::PrefetchLayerFormat::Q4K, 0, 16, 1024, 1'000'000ull, false}, tk) ==
          b70::TpPrefetchPacerStatus::InvalidRequest);
    CHECK(pacer.plan_and_pace({0, b70::PrefetchLayerFormat::Q4K, 16, 0, 1024, 1'000'000ull, false}, tk) ==
          b70::TpPrefetchPacerStatus::InvalidRequest);
    CHECK(pacer.plan_and_pace({0, b70::PrefetchLayerFormat::Q4K, 16, 16, 0, 1'000'000ull, false}, tk) ==
          b70::TpPrefetchPacerStatus::InvalidRequest);

    // Pace Muse TP2 QKV shard (~8.62 MiB = 9,043,968 B <= 9 MiB max_slice_bytes): succeeds!
    const uint64_t qkv_bytes = 9'043'968ull;
    CHECK(pacer.plan_and_pace({1, b70::PrefetchLayerFormat::Q4K, 2304, 6656, qkv_bytes, 1'000'000ull, false}, tk) ==
          b70::TpPrefetchPacerStatus::Ok);
    CHECK(tk.valid() && tk.granted_bytes == qkv_bytes && tk.pace_wait_ns == 18'088ull);
    CHECK(tk.due_time_ns == 1'018'088ull);
    CHECK(pacer.validate_ticket(tk) == b70::TpPrefetchPacerStatus::Ok);

    // Second 6 MiB slice exceeds remaining 12 MiB - 8.62 MiB budget -> strict reject, then partial clamp!
    b70::PrefetchWindowTicket tk2{};
    CHECK(pacer.plan_and_pace({1, b70::PrefetchLayerFormat::Q4K, 1024, 6656, 6ull << 20, 1'000'000ull, false}, tk2) ==
          b70::TpPrefetchPacerStatus::BudgetExhausted);
    CHECK(pacer.plan_and_pace({1, b70::PrefetchLayerFormat::Q4K, 1024, 6656, 6ull << 20, 1'000'000ull, true}, tk2) ==
          b70::TpPrefetchPacerStatus::Ok);
    CHECK(tk2.granted_bytes == (12ull << 20) - qkv_bytes);
    CHECK(tk2.due_time_ns > tk.due_time_ns && tk2.due_time_ns <= 1'030'000ull);

    // Budget now exhausted (12 MiB / 12 MiB used) -> next request fails closed!
    b70::PrefetchWindowTicket tk3{};
    CHECK(pacer.plan_and_pace({2, b70::PrefetchLayerFormat::Q4K, 64, 64, 4096, 1'000'000ull, true}, tk3) ==
          b70::TpPrefetchPacerStatus::BudgetExhausted);

    // Near-UINT64_MAX timestamp check: due_time overflow caught cleanly without wraparound!
    CHECK(pacer.begin_exchange_window(std::numeric_limits<uint64_t>::max() - 20'000ull, 20'000ull, wseq) ==
          b70::TpPrefetchPacerStatus::Ok);
    CHECK(pacer.plan_and_pace({2, b70::PrefetchLayerFormat::Q4K, 64, 64, 1ull << 20,
                               std::numeric_limits<uint64_t>::max() - 500ull, false}, tk3) ==
          b70::TpPrefetchPacerStatus::Overflow);

    CHECK(pacer.shutdown() == b70::TpPrefetchPacerStatus::Ok);
}

void test_strict_layer_format_guard_and_foreign_rejection() {
    b70::TpExchangePrefetchPacer pacer_a, pacer_b;
    b70::TpPrefetchPacerConfig cfg{};
    cfg.enabled = true;
    cfg.rate_bytes_per_sec = 400'000'000'000ull;
    cfg.l2_budget_bytes = 8ull << 20;
    cfg.max_slice_bytes = 8ull << 20;
    cfg.max_wait_ns = 100'000ull;
    CHECK(pacer_a.configure(cfg) == b70::TpPrefetchPacerStatus::Ok);
    CHECK(pacer_b.configure(cfg) == b70::TpPrefetchPacerStatus::Ok);

    // Strict B-Line #134 layer-format guard: EVERY non-INT4 format MUST refuse with 0 bytes allocated!
    const b70::PrefetchLayerFormat non_int4[] = {
        b70::PrefetchLayerFormat::Unknown,
        b70::PrefetchLayerFormat::Q4K,
        b70::PrefetchLayerFormat::Q8_0,
        b70::PrefetchLayerFormat::Bf16,
        b70::PrefetchLayerFormat::Fp16,
        b70::PrefetchLayerFormat::Fp32,
    };
    for (auto fmt : non_int4) {
        b70::Int4CorrectionAllocation alloc{};
        CHECK(pacer_a.plan_int4_correction(0, fmt, 1024, 16, alloc) ==
              b70::TpPrefetchPacerStatus::NonInt4CorrectionForbidden);
        CHECK(alloc.correction_bytes == 0u);
    }
    CHECK(pacer_a.metrics().non_int4_correction_rejections == 6u);
    CHECK(pacer_a.metrics().total_int4_correction_bytes == 0u);

    // Overflow in num_groups * bytes_per_group caught cleanly even on Int4Packed!
    b70::Int4CorrectionAllocation corr_ovf{};
    CHECK(pacer_a.plan_int4_correction(0, b70::PrefetchLayerFormat::Int4Packed,
                                       std::numeric_limits<uint64_t>::max(), 2u, corr_ovf) ==
          b70::TpPrefetchPacerStatus::Overflow);

    // Valid Int4Packed layer succeeds!
    b70::Int4CorrectionAllocation corr_ok{};
    CHECK(pacer_a.plan_int4_correction(3, b70::PrefetchLayerFormat::Int4Packed, 512, 16, corr_ok) ==
          b70::TpPrefetchPacerStatus::Ok);
    CHECK(corr_ok.correction_bytes == 8192u);
    CHECK(pacer_a.validate_correction(corr_ok) == b70::TpPrefetchPacerStatus::Ok);

    // Open window & issue ticket on pacer_a.
    uint64_t wseq = 0;
    CHECK(pacer_a.begin_exchange_window(10'000ull, 50'000ull, wseq) == b70::TpPrefetchPacerStatus::Ok);
    b70::PrefetchWindowTicket tk_a{};
    CHECK(pacer_a.plan_and_pace({3, b70::PrefetchLayerFormat::Int4Packed, 1024, 1024, 1ull << 20, 10'000ull, false}, tk_a) ==
          b70::TpPrefetchPacerStatus::Ok);

    // Foreign-pacer rejection (zero mutation to pacer_a!).
    CHECK(pacer_b.validate_ticket(tk_a) == b70::TpPrefetchPacerStatus::ForeignPacerHandle);
    CHECK(pacer_b.validate_correction(corr_ok) == b70::TpPrefetchPacerStatus::ForeignPacerHandle);
    CHECK(pacer_b.metrics().foreign_handle_rejections == 2u);
    CHECK(pacer_a.validate_ticket(tk_a) == b70::TpPrefetchPacerStatus::Ok);

    // Shutdown bumps epoch -> stale-epoch rejection!
    CHECK(pacer_a.shutdown() == b70::TpPrefetchPacerStatus::Ok);
    CHECK(pacer_a.validate_ticket(tk_a) == b70::TpPrefetchPacerStatus::StaleEpoch);
    CHECK(pacer_a.validate_correction(corr_ok) == b70::TpPrefetchPacerStatus::StaleEpoch);
    CHECK(pacer_b.shutdown() == b70::TpPrefetchPacerStatus::Ok);
}

void test_concurrent_tsan_stress() {
    b70::TpExchangePrefetchPacer pacer;
    b70::TpPrefetchPacerConfig cfg{};
    cfg.enabled = true;
    cfg.rate_bytes_per_sec = 500'000'000'000ull;
    cfg.l2_budget_bytes = 12ull << 20;
    cfg.max_slice_bytes = 4ull << 20;
    cfg.max_wait_ns = 100'000ull;
    CHECK(pacer.configure(cfg) == b70::TpPrefetchPacerStatus::Ok);

    std::atomic<bool> stop{false};
    std::atomic<uint64_t> paced_ok{0};

    std::vector<std::thread> workers;
    for (int t = 0; t < 6; ++t) {
        workers.emplace_back([&, t] {
            uint64_t iter = 0;
            while (!stop.load(std::memory_order_relaxed)) {
                const uint64_t now = 1'000'000ull + iter * 1000ull;
                if ((iter % 8u) == 0u) {
                    uint64_t wseq = 0;
                    (void)pacer.begin_exchange_window(now, 40'000ull, wseq);
                }
                b70::PrefetchWindowTicket tk{};
                auto st = pacer.plan_and_pace(
                    {static_cast<uint32_t>((iter + static_cast<uint64_t>(t)) % 52u),
                     b70::PrefetchLayerFormat::Q4K, 1024, 6656, 2ull << 20, now, true},
                    tk);
                if (st == b70::TpPrefetchPacerStatus::Ok && tk.valid()) {
                    (void)pacer.validate_ticket(tk);
                    paced_ok.fetch_add(1, std::memory_order_relaxed);
                }
                b70::Int4CorrectionAllocation corr{};
                (void)pacer.plan_int4_correction(
                    static_cast<uint32_t>(t),
                    (iter % 2u == 0u) ? b70::PrefetchLayerFormat::Int4Packed : b70::PrefetchLayerFormat::Bf16,
                    64, 16, corr);
                ++iter;
            }
        });
    }

    std::thread life([&] {
        for (int i = 0; i < 12; ++i) {
            std::this_thread::yield();
            b70::TpPrefetchPacerConfig c2 = cfg;
            c2.l2_budget_bytes = (i % 2 == 0) ? (8ull << 20) : (16ull << 20);
            CHECK(pacer.configure(c2) == b70::TpPrefetchPacerStatus::Ok);
        }
    });

    life.join();
    stop.store(true, std::memory_order_relaxed);
    for (auto& w : workers) w.join();

    CHECK(pacer.shutdown() == b70::TpPrefetchPacerStatus::Ok);
    CHECK(paced_ok.load() > 0u);
}

void test_monotonic_seq_anti_forgery_window_close_and_rollback() {
    b70::TpExchangePrefetchPacer pacer;
    b70::TpPrefetchPacerConfig cfg{};
    cfg.enabled = true;
    cfg.rate_bytes_per_sec = 500'000'000'000ull;
    cfg.l2_budget_bytes = 12ull << 20;
    cfg.max_slice_bytes = 6ull << 20;
    cfg.max_wait_ns = 100'000ull;
    CHECK(pacer.configure(cfg) == b70::TpPrefetchPacerStatus::Ok);

    uint64_t w1 = 0;
    CHECK(pacer.begin_exchange_window(1'000'000ull, 40'000ull, w1) == b70::TpPrefetchPacerStatus::Ok);
    b70::PrefetchWindowTicket tk1{};
    CHECK(pacer.plan_and_pace({1, b70::PrefetchLayerFormat::Int4Packed, 1024, 1024, 2ull << 20, 1'000'000ull, false}, tk1) ==
          b70::TpPrefetchPacerStatus::Ok);
    CHECK(tk1.valid() && tk1.ticket_seq == 1u);
    CHECK(pacer.validate_ticket(tk1) == b70::TpPrefetchPacerStatus::Ok);

    // Forged future ticket_seq or zero ticket_seq MUST be rejected fail-closed!
    auto tk_forged_future = tk1;
    tk_forged_future.ticket_seq = 999u;
    CHECK(pacer.validate_ticket(tk_forged_future) == b70::TpPrefetchPacerStatus::InvalidTicket);
    auto tk_forged_zero = tk1;
    tk_forged_zero.ticket_seq = 0u;
    CHECK(pacer.validate_ticket(tk_forged_zero) == b70::TpPrefetchPacerStatus::InvalidTicket);

    // Rejected/overflowing plan_and_pace MUST NOT mutate window_bytes_used or slices_paced!
    const auto m_before = pacer.metrics();
    b70::PrefetchWindowTicket tk_rej{};
    CHECK(pacer.plan_and_pace({1, b70::PrefetchLayerFormat::Int4Packed, 1024, 1024, 10ull << 20, 1'000'000ull, false}, tk_rej) ==
          b70::TpPrefetchPacerStatus::BudgetExhausted);
    CHECK(!tk_rej.valid());
    const auto m_after = pacer.metrics();
    CHECK(m_after.window_bytes_used == m_before.window_bytes_used);
    CHECK(m_after.slices_paced == m_before.slices_paced);
    CHECK(m_after.total_bytes_paced == m_before.total_bytes_paced);

    // close_exchange_window() immediately invalidates tk1 before next window even opens!
    CHECK(pacer.close_exchange_window() == b70::TpPrefetchPacerStatus::Ok);
    CHECK(pacer.validate_ticket(tk1) == b70::TpPrefetchPacerStatus::StaleEpoch);

    // Open window 2 in SAME pacer_epoch: forging window_seq=w2 onto old ticket_seq=1 MUST fail!
    uint64_t w2 = 0;
    CHECK(pacer.begin_exchange_window(2'000'000ull, 40'000ull, w2) == b70::TpPrefetchPacerStatus::Ok);
    CHECK(w2 == w1 + 1u);
    auto tk_spoof_win = tk1;
    tk_spoof_win.window_seq = w2;
    CHECK(pacer.validate_ticket(tk_spoof_win) == b70::TpPrefetchPacerStatus::InvalidTicket);

    b70::PrefetchWindowTicket tk2{};
    CHECK(pacer.plan_and_pace({1, b70::PrefetchLayerFormat::Int4Packed, 1024, 1024, 2ull << 20, 2'000'000ull, false}, tk2) ==
          b70::TpPrefetchPacerStatus::Ok);
    CHECK(tk2.ticket_seq > tk1.ticket_seq);
    CHECK(pacer.validate_ticket(tk2) == b70::TpPrefetchPacerStatus::Ok);

    // Monotonic correction_seq anti-forgery & epoch-boundary rejection!
    b70::Int4CorrectionAllocation c1{};
    CHECK(pacer.plan_int4_correction(1, b70::PrefetchLayerFormat::Int4Packed, 128, 16, c1) ==
          b70::TpPrefetchPacerStatus::Ok);
    CHECK(c1.valid() && c1.correction_seq == 1u);
    CHECK(pacer.validate_correction(c1) == b70::TpPrefetchPacerStatus::Ok);
    auto c_forged = c1;
    c_forged.correction_seq = 500u;
    CHECK(pacer.validate_correction(c_forged) == b70::TpPrefetchPacerStatus::InvalidTicket);

    // Reconfigure bumps epoch: spoofing new epoch onto old correction_seq=1 MUST fail!
    CHECK(pacer.configure(cfg) == b70::TpPrefetchPacerStatus::Ok);
    auto c_spoof_ep = c1;
    c_spoof_ep.pacer_epoch = pacer.epoch();
    CHECK(pacer.validate_correction(c_spoof_ep) == b70::TpPrefetchPacerStatus::InvalidTicket);

    CHECK(pacer.shutdown() == b70::TpPrefetchPacerStatus::Ok);
}

} // namespace

int main() {
    test_default_off_env_and_invalid_configs();
    test_overflow_safe_pacing_ceilings_and_budget();
    test_strict_layer_format_guard_and_foreign_rejection();
    test_concurrent_tsan_stress();
    test_monotonic_seq_anti_forgery_window_close_and_rollback();

    const int checks = g_checks.load();
    const int fails = g_failures.load();
    std::printf("test_tp_exchange_prefetch_pacer_653_cpu: %d/%d checks passed\n",
                checks - fails, checks);
    return (fails == 0) ? 0 : 1;
}
