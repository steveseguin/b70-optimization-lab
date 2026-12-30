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
    // Invalid env values fail closed (including > 18 MiB BMG L2 cap, pre-shift u64 wrap, and > 5000 us wait ceiling!).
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

        // Pre-shift uint64 overflow guard BEFORE `mib << 20`:
        // (1ULL << 44) wraps to 0 MiB and (1ULL << 44) + 1 wraps to 1 MiB if shifted unchecked!
        const std::string wrap_zero = std::to_string(uint64_t{1} << 44);
        const std::string wrap_one = std::to_string((uint64_t{1} << 44) + 1u);
        const std::string wrap_eighteen = std::to_string((uint64_t{1} << 44) + 18u);
        const std::string u64_max_s = std::to_string(std::numeric_limits<uint64_t>::max());
        auto o1 = b70::parse_tp_exchange_prefetch_env("1", wrap_zero.c_str(), "100");
        CHECK(!o1.enabled && o1.invalid_env);
        auto o2 = b70::parse_tp_exchange_prefetch_env("1", wrap_one.c_str(), "100");
        CHECK(!o2.enabled && o2.invalid_env);
        auto o3 = b70::parse_tp_exchange_prefetch_env("1", wrap_eighteen.c_str(), "100");
        CHECK(!o3.enabled && o3.invalid_env);
        auto o4 = b70::parse_tp_exchange_prefetch_env("1", u64_max_s.c_str(), "100");
        CHECK(!o4.enabled && o4.invalid_env);
        auto ok18 = b70::parse_tp_exchange_prefetch_env("1", "18", "100");
        CHECK(ok18.enabled && !ok18.invalid_env && ok18.l2_budget_bytes == (18ull << 20));
        auto bad19 = b70::parse_tp_exchange_prefetch_env("1", "19", "100");
        CHECK(!bad19.enabled && bad19.invalid_env);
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
    uint64_t ep = 0;
    CHECK(pacer.begin_exchange_window(1'000'000ull, 30'000ull, wseq, ep) == b70::TpPrefetchPacerStatus::Ok);
    CHECK(wseq == 1u && ep == pacer.epoch());

    // Invalid shapes (rows=0, cols=0, bytes=0, format=Unknown, unbound window/epoch) fail closed!
    b70::PrefetchWindowTicket tk{};
    CHECK(pacer.plan_and_pace({0, b70::PrefetchLayerFormat::Unknown, 16, 16, 1024, 1'000'000ull, false, wseq, ep}, tk) ==
          b70::TpPrefetchPacerStatus::InvalidRequest);
    CHECK(pacer.plan_and_pace({0, b70::PrefetchLayerFormat::Q4K, 0, 16, 1024, 1'000'000ull, false, wseq, ep}, tk) ==
          b70::TpPrefetchPacerStatus::InvalidRequest);
    CHECK(pacer.plan_and_pace({0, b70::PrefetchLayerFormat::Q4K, 16, 0, 1024, 1'000'000ull, false, wseq, ep}, tk) ==
          b70::TpPrefetchPacerStatus::InvalidRequest);
    CHECK(pacer.plan_and_pace({0, b70::PrefetchLayerFormat::Q4K, 16, 16, 0, 1'000'000ull, false, wseq, ep}, tk) ==
          b70::TpPrefetchPacerStatus::InvalidRequest);
    CHECK(pacer.plan_and_pace({0, b70::PrefetchLayerFormat::Q4K, 16, 16, 1024, 1'000'000ull, false, 0, ep}, tk) ==
          b70::TpPrefetchPacerStatus::InvalidRequest);
    CHECK(pacer.plan_and_pace({0, b70::PrefetchLayerFormat::Q4K, 16, 16, 1024, 1'000'000ull, false, wseq, 0}, tk) ==
          b70::TpPrefetchPacerStatus::InvalidRequest);

    // Pace Muse TP2 QKV shard (2304 x 6656 Q4_K = 8,626,176 B = 8.22656 MiB <= 9 MiB max_slice_bytes): succeeds!
    const uint64_t qkv_bytes = 8'626'176ull;
    CHECK(pacer.plan_and_pace({1, b70::PrefetchLayerFormat::Q4K, 2304, 6656, qkv_bytes, 1'000'000ull, false, wseq, ep}, tk) ==
          b70::TpPrefetchPacerStatus::Ok);
    CHECK(tk.valid() && tk.granted_bytes == qkv_bytes && tk.pace_wait_ns == 17'253ull);
    CHECK(tk.due_time_ns == 1'017'253ull);
    CHECK(pacer.validate_ticket(tk, 1'000'000ull) == b70::TpPrefetchPacerStatus::Ok);

    // Second 6 MiB slice exceeds remaining 12 MiB - 8.23 MiB budget -> strict reject, then partial clamp!
    b70::PrefetchWindowTicket tk2{};
    CHECK(pacer.plan_and_pace({1, b70::PrefetchLayerFormat::Q4K, 1024, 6656, 6ull << 20, 1'000'000ull, false, wseq, ep}, tk2) ==
          b70::TpPrefetchPacerStatus::BudgetExhausted);
    CHECK(pacer.plan_and_pace({1, b70::PrefetchLayerFormat::Q4K, 1024, 6656, 6ull << 20, 1'000'000ull, true, wseq, ep}, tk2) ==
          b70::TpPrefetchPacerStatus::Ok);
    CHECK(tk2.granted_bytes == (12ull << 20) - qkv_bytes);
    CHECK(tk2.due_time_ns > tk.due_time_ns && tk2.due_time_ns <= 1'030'000ull);

    // Budget now exhausted (12 MiB / 12 MiB used) -> next request fails closed!
    b70::PrefetchWindowTicket tk3{};
    CHECK(pacer.plan_and_pace({2, b70::PrefetchLayerFormat::Q4K, 64, 64, 4096, 1'000'000ull, true, wseq, ep}, tk3) ==
          b70::TpPrefetchPacerStatus::BudgetExhausted);

    // Near-UINT64_MAX timestamp check: due_time overflow caught cleanly without wraparound!
    CHECK(pacer.begin_exchange_window(std::numeric_limits<uint64_t>::max() - 20'000ull, 20'000ull, wseq, ep) ==
          b70::TpPrefetchPacerStatus::Ok);
    CHECK(pacer.plan_and_pace({2, b70::PrefetchLayerFormat::Q4K, 64, 64, 1ull << 20,
                               std::numeric_limits<uint64_t>::max() - 500ull, false, wseq, ep}, tk3) ==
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
    uint64_t ep = 0;
    CHECK(pacer_a.begin_exchange_window(10'000ull, 50'000ull, wseq, ep) == b70::TpPrefetchPacerStatus::Ok);
    b70::PrefetchWindowTicket tk_a{};
    CHECK(pacer_a.plan_and_pace({3, b70::PrefetchLayerFormat::Int4Packed, 1024, 1024, 1ull << 20, 10'000ull, false, wseq, ep}, tk_a) ==
          b70::TpPrefetchPacerStatus::Ok);

    // Foreign-pacer rejection (zero mutation to pacer_a!).
    CHECK(pacer_b.validate_ticket(tk_a, 10'000ull) == b70::TpPrefetchPacerStatus::ForeignPacerHandle);
    CHECK(pacer_b.validate_correction(corr_ok) == b70::TpPrefetchPacerStatus::ForeignPacerHandle);
    CHECK(pacer_b.metrics().foreign_handle_rejections == 2u);
    CHECK(pacer_a.validate_ticket(tk_a, 10'000ull) == b70::TpPrefetchPacerStatus::Ok);

    // Shutdown bumps epoch -> stale-epoch rejection!
    CHECK(pacer_a.shutdown() == b70::TpPrefetchPacerStatus::Ok);
    CHECK(pacer_a.validate_ticket(tk_a, 10'000ull) == b70::TpPrefetchPacerStatus::StaleEpoch);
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
    std::atomic<uint64_t> mono_clock_ns{1'000'000ull};

    std::vector<std::thread> workers;
    for (int t = 0; t < 6; ++t) {
        workers.emplace_back([&, t] {
            uint64_t iter = 0;
            uint64_t local_wseq = 0;
            uint64_t local_epoch = 0;
            while (!stop.load(std::memory_order_relaxed)) {
                const uint64_t now = mono_clock_ns.fetch_add(100ull, std::memory_order_relaxed);
                if ((iter % 8u) == 0u || local_wseq == 0u) {
                    (void)pacer.begin_exchange_window(now, 40'000ull, local_wseq, local_epoch);
                }
                b70::PrefetchWindowTicket tk{};
                auto st = pacer.plan_and_pace(
                    {static_cast<uint32_t>((iter + static_cast<uint64_t>(t)) % 52u),
                     b70::PrefetchLayerFormat::Q4K, 1024, 6656, 2ull << 20, now, true, local_wseq, local_epoch},
                    tk);
                if (st == b70::TpPrefetchPacerStatus::Ok && tk.valid()) {
                    (void)pacer.validate_ticket(tk, now);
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
    uint64_t ep = 0;
    CHECK(pacer.begin_exchange_window(1'000'000ull, 40'000ull, w1, ep) == b70::TpPrefetchPacerStatus::Ok);
    b70::PrefetchWindowTicket tk1{};
    CHECK(pacer.plan_and_pace({1, b70::PrefetchLayerFormat::Int4Packed, 1024, 1024, 2ull << 20, 1'000'000ull, false, w1, ep}, tk1) ==
          b70::TpPrefetchPacerStatus::Ok);
    CHECK(tk1.valid() && tk1.ticket_seq == 1u);
    CHECK(pacer.validate_ticket(tk1, 1'000'000ull) == b70::TpPrefetchPacerStatus::Ok);

    // Forged future ticket_seq or zero ticket_seq MUST be rejected fail-closed!
    auto tk_forged_future = tk1;
    tk_forged_future.ticket_seq = 999u;
    CHECK(pacer.validate_ticket(tk_forged_future, 1'000'000ull) == b70::TpPrefetchPacerStatus::InvalidTicket);
    auto tk_forged_zero = tk1;
    tk_forged_zero.ticket_seq = 0u;
    CHECK(pacer.validate_ticket(tk_forged_zero, 1'000'000ull) == b70::TpPrefetchPacerStatus::InvalidTicket);

    // Rejected/overflowing plan_and_pace MUST NOT mutate window_bytes_used or slices_paced!
    const auto m_before = pacer.metrics();
    b70::PrefetchWindowTicket tk_rej{};
    CHECK(pacer.plan_and_pace({1, b70::PrefetchLayerFormat::Int4Packed, 1024, 1024, 10ull << 20, 1'000'000ull, false, w1, ep}, tk_rej) ==
          b70::TpPrefetchPacerStatus::BudgetExhausted);
    CHECK(!tk_rej.valid());
    const auto m_after = pacer.metrics();
    CHECK(m_after.window_bytes_used == m_before.window_bytes_used);
    CHECK(m_after.slices_paced == m_before.slices_paced);
    CHECK(m_after.total_bytes_paced == m_before.total_bytes_paced);

    // close_exchange_window() immediately invalidates tk1 before next window even opens!
    CHECK(pacer.close_exchange_window() == b70::TpPrefetchPacerStatus::Ok);
    CHECK(pacer.validate_ticket(tk1, 1'000'000ull) == b70::TpPrefetchPacerStatus::StaleEpoch);

    // Open window 2 in SAME pacer_epoch: forging window_seq=w2 onto old ticket_seq=1 MUST fail!
    uint64_t w2 = 0;
    CHECK(pacer.begin_exchange_window(2'000'000ull, 40'000ull, w2, ep) == b70::TpPrefetchPacerStatus::Ok);
    CHECK(w2 == w1 + 1u);
    auto tk_spoof_win = tk1;
    tk_spoof_win.window_seq = w2;
    CHECK(pacer.validate_ticket(tk_spoof_win, 2'000'000ull) == b70::TpPrefetchPacerStatus::InvalidTicket);

    b70::PrefetchWindowTicket tk2{};
    CHECK(pacer.plan_and_pace({1, b70::PrefetchLayerFormat::Int4Packed, 1024, 1024, 2ull << 20, 2'000'000ull, false, w2, ep}, tk2) ==
          b70::TpPrefetchPacerStatus::Ok);
    CHECK(tk2.ticket_seq > tk1.ticket_seq);
    CHECK(pacer.validate_ticket(tk2, 2'000'000ull) == b70::TpPrefetchPacerStatus::Ok);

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

void test_window_seq_epoch_binding_and_stale_timestamp_rejection() {
    b70::TpExchangePrefetchPacer pacer;
    b70::TpPrefetchPacerConfig cfg{};
    cfg.enabled = true;
    cfg.rate_bytes_per_sec = 500'000'000'000ull; // 500 GB/s
    cfg.l2_budget_bytes = 12ull << 20;
    cfg.max_slice_bytes = 12ull << 20;
    cfg.max_wait_ns = 100'000ull;
    CHECK(pacer.configure(cfg) == b70::TpPrefetchPacerStatus::Ok);

    // Open window A at t = 1000, close A, open window B at t = 2000.
    uint64_t w_a = 0, ep_a = 0;
    CHECK(pacer.begin_exchange_window(1'000ull, 30'000ull, w_a, ep_a) == b70::TpPrefetchPacerStatus::Ok);
    CHECK(pacer.close_exchange_window() == b70::TpPrefetchPacerStatus::Ok);

    uint64_t w_b = 0, ep_b = 0;
    CHECK(pacer.begin_exchange_window(2'000ull, 30'000ull, w_b, ep_b) == b70::TpPrefetchPacerStatus::Ok);
    CHECK(w_b == w_a + 1u && ep_b == ep_a);

    const auto before_b = pacer.metrics();
    CHECK(before_b.window_bytes_used == 0u && before_b.slices_paced == 0u);

    b70::PrefetchWindowTicket tk{};
    // 1. Stale request tagged for window A with t = 1000 -> MUST fail closed!
    CHECK(pacer.plan_and_pace({1, b70::PrefetchLayerFormat::Q4K, 2304, 6656, 4ull << 20, 1'000ull, false, w_a, ep_a}, tk) ==
          b70::TpPrefetchPacerStatus::StaleEpoch);
    CHECK(!tk.valid());
    // 2. Stale request tagged for window A even with window B's timestamp t = 2000 -> MUST fail closed!
    CHECK(pacer.plan_and_pace({1, b70::PrefetchLayerFormat::Q4K, 2304, 6656, 4ull << 20, 2'000ull, false, w_a, ep_a}, tk) ==
          b70::TpPrefetchPacerStatus::StaleEpoch);
    CHECK(!tk.valid());
    // 3. Stale request with wrong epoch -> MUST fail closed!
    CHECK(pacer.plan_and_pace({1, b70::PrefetchLayerFormat::Q4K, 2304, 6656, 4ull << 20, 2'000ull, false, w_b, ep_b + 1u}, tk) ==
          b70::TpPrefetchPacerStatus::StaleEpoch);
    CHECK(!tk.valid());
    // 4. Request tagged for window B BUT with stale timestamp now_ns = 1000 < window_open_ns (2000) ->
    //    MUST fail closed instead of clamping now_ns up to 2000 and stealing window B's budget!
    CHECK(pacer.plan_and_pace({1, b70::PrefetchLayerFormat::Q4K, 2304, 6656, 4ull << 20, 1'000ull, false, w_b, ep_b}, tk) ==
          b70::TpPrefetchPacerStatus::StaleEpoch);
    CHECK(!tk.valid());
    CHECK(pacer.plan_and_pace({1, b70::PrefetchLayerFormat::Q4K, 2304, 6656, 4ull << 20, 1'999ull, false, w_b, ep_b}, tk) ==
          b70::TpPrefetchPacerStatus::StaleEpoch);
    CHECK(!tk.valid());
    // 5. Request at or past window B's deadline (2000 + 30000 = 32000) -> MUST fail closed!
    CHECK(pacer.plan_and_pace({1, b70::PrefetchLayerFormat::Q4K, 2304, 6656, 1ull << 20, 32'000ull, false, w_b, ep_b}, tk) ==
          b70::TpPrefetchPacerStatus::WaitCeilingExceeded);
    CHECK(!tk.valid());

    // Assert window B budget remains 100% untouched!
    const auto after_rej = pacer.metrics();
    CHECK(after_rej.window_bytes_used == 0u);
    CHECK(after_rej.slices_paced == 0u);
    CHECK(after_rej.total_bytes_paced == 0u);
    CHECK(after_rej.stale_epoch_rejections == 3u);
    CHECK(after_rej.stale_timestamp_rejections == 2u);

    // Valid request for window B can still consume the FULL 12 MiB window B budget!
    CHECK(pacer.plan_and_pace({1, b70::PrefetchLayerFormat::Q4K, 2304, 6656, 12ull << 20, 2'000ull, false, w_b, ep_b}, tk) ==
          b70::TpPrefetchPacerStatus::Ok);
    CHECK(tk.valid() && tk.granted_bytes == (12ull << 20) && tk.window_seq == w_b);
    CHECK(pacer.metrics().window_bytes_used == (12ull << 20));
    CHECK(pacer.shutdown() == b70::TpPrefetchPacerStatus::Ok);
}

void test_validate_ticket_monotonic_deadline_expiry() {
    b70::TpExchangePrefetchPacer pacer;
    b70::TpPrefetchPacerConfig cfg{};
    cfg.enabled = true;
    cfg.rate_bytes_per_sec = 500'000'000'000ull; // 500 GB/s
    cfg.l2_budget_bytes = 12ull << 20;
    cfg.max_slice_bytes = 12ull << 20;
    cfg.max_wait_ns = 100'000ull;
    CHECK(pacer.configure(cfg) == b70::TpPrefetchPacerStatus::Ok);

    // Open window [1'000'000, 1'030'000) and DO NOT close it yet.
    uint64_t wseq = 0, ep = 0;
    CHECK(pacer.begin_exchange_window(1'000'000ull, 30'000ull, wseq, ep) == b70::TpPrefetchPacerStatus::Ok);

    b70::PrefetchWindowTicket tk{};
    CHECK(pacer.plan_and_pace({1, b70::PrefetchLayerFormat::Q4K, 1024, 6656, 2ull << 20, 1'000'000ull, false, wseq, ep}, tk) ==
          b70::TpPrefetchPacerStatus::Ok);
    CHECK(tk.valid() && tk.due_time_ns == 1'004'195ull && tk.due_time_ns < 1'030'000ull);

    // Valid strictly inside [window_start_ns, due_time_ns):
    CHECK(pacer.validate_ticket(tk, 1'000'000ull) == b70::TpPrefetchPacerStatus::Ok);
    CHECK(pacer.validate_ticket(tk, tk.due_time_ns - 1u) == b70::TpPrefetchPacerStatus::Ok);

    // Pre-window timestamp fails closed:
    CHECK(pacer.validate_ticket(tk, 999'999ull) == b70::TpPrefetchPacerStatus::StaleEpoch);

    // At/after due_time_ns AND at/after window_deadline_ns MUST fail closed EVEN WHILE WINDOW IS STILL OPEN!
    CHECK(pacer.validate_ticket(tk, tk.due_time_ns) == b70::TpPrefetchPacerStatus::TicketExpired);
    CHECK(pacer.validate_ticket(tk, tk.due_time_ns + 1u) == b70::TpPrefetchPacerStatus::TicketExpired);
    CHECK(pacer.validate_ticket(tk, 1'030'000ull) == b70::TpPrefetchPacerStatus::TicketExpired);
    CHECK(pacer.validate_ticket(tk, 1'050'000ull) == b70::TpPrefetchPacerStatus::TicketExpired);
    CHECK(pacer.metrics().active_window_seq == wseq); // window is still open!
    CHECK(pacer.metrics().expired_ticket_rejections == 4u);

    // Tampered due_time_ns extending past window_deadline_ns fails closed as InvalidTicket!
    auto tk_tampered = tk;
    tk_tampered.due_time_ns = 1'030'001ull;
    CHECK(pacer.validate_ticket(tk_tampered, 1'000'000ull) == b70::TpPrefetchPacerStatus::InvalidTicket);
    CHECK(pacer.validate_ticket(tk_tampered, 1'030'000ull) == b70::TpPrefetchPacerStatus::InvalidTicket);

    // Exact window_deadline_ns boundary ticket (due_time_ns == window_deadline_ns):
    uint64_t wseq2 = 0, ep2 = 0;
    CHECK(pacer.begin_exchange_window(2'000'000ull, 10'000ull, wseq2, ep2) == b70::TpPrefetchPacerStatus::Ok);
    b70::PrefetchWindowTicket tk_edge{};
    // 5,000,000 B at 500 GB/s = exact 10,000 ns -> due_time_ns == window_deadline_ns == 2,010,000!
    CHECK(pacer.plan_and_pace({1, b70::PrefetchLayerFormat::Q4K, 1024, 6656, 5'000'000ull, 2'000'000ull, false, wseq2, ep2}, tk_edge) ==
          b70::TpPrefetchPacerStatus::Ok);
    CHECK(tk_edge.valid() && tk_edge.due_time_ns == 2'010'000ull);
    CHECK(pacer.validate_ticket(tk_edge, 2'009'999ull) == b70::TpPrefetchPacerStatus::Ok);
    CHECK(pacer.validate_ticket(tk_edge, 2'010'000ull) == b70::TpPrefetchPacerStatus::TicketExpired);
    CHECK(pacer.validate_ticket(tk_edge, 2'010'001ull) == b70::TpPrefetchPacerStatus::TicketExpired);

    CHECK(pacer.shutdown() == b70::TpPrefetchPacerStatus::Ok);
}

} // namespace

int main() {
    test_default_off_env_and_invalid_configs();
    test_overflow_safe_pacing_ceilings_and_budget();
    test_strict_layer_format_guard_and_foreign_rejection();
    test_concurrent_tsan_stress();
    test_monotonic_seq_anti_forgery_window_close_and_rollback();
    test_window_seq_epoch_binding_and_stale_timestamp_rejection();
    test_validate_ticket_monotonic_deadline_expiry();

    const int checks = g_checks.load();
    const int fails = g_failures.load();
    std::printf("test_tp_exchange_prefetch_pacer_653_cpu: %d/%d checks passed\n",
                checks - fails, checks);
    return (fails == 0) ? 0 : 1;
}
