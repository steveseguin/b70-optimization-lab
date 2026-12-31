// arcane/tests/test_f16_kv_dpas_decode_policy_580_cpu.cpp
// Issue #580: Unit tests & shape-utilization sweep for direct 16-bit KV DPAS decode policy.
// Pure CPU (zero SYCL, strictly disjoint from xe2_gqa_splitk.hpp).

#include "runtime/f16_kv_dpas_decode_policy.hpp"

#include <atomic>
#include <cmath>
#include <cstdio>
#include <limits>
#include <thread>
#include <vector>

namespace {

using namespace b70::f16_dpas_decode;

int g_checks = 0;
int g_failures = 0;

void check(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) {
        ++g_failures;
        std::fprintf(stderr, "[FAIL] %s\n", msg);
    }
}

void test_default_off_and_invariance_gates() {
    PolicyConfig def{};
    check(!def.enabled, "#580: PolicyConfig defaults strictly OFF");
    check(!parse_f16_kv_dpas_env(nullptr), "#580: env nullptr -> OFF");
    check(!parse_f16_kv_dpas_env(""), "#580: env empty -> OFF");
    check(!parse_f16_kv_dpas_env("0"), "#580: env 0 -> OFF");
    check(!parse_f16_kv_dpas_env("auto"), "#580: env auto -> OFF (strict opt-in)");
    check(parse_f16_kv_dpas_env("1"), "#580: env 1 -> ON");
    check(parse_f16_kv_dpas_env("yes"), "#580: env yes -> ON");

    // Default-OFF rejects even ideal Muse global HD=128 TP1 32Q/2KV (G=16) shape.
    DecodeShape muse_global{32, 2, 128, 1, 65536, 0, QualityLane::Balanced, KvDtype::Fp16};
    const auto r_off = select_direct_f16_kv_dpas(muse_global, def);
    check(!r_off.use_direct_f16_dpas && r_off.reason == RejectReason::DisabledByPolicy,
          "#580: default-OFF rejects ideal shape cleanly");

    PolicyConfig on{};
    on.enabled = true;

    // Strict FP16 KV gate: Q8_0 and FP4 KV MUST be rejected fail-closed!
    DecodeShape q8_s = muse_global;
    q8_s.kv_dtype = KvDtype::Q8_0;
    check(select_direct_f16_kv_dpas(q8_s, on).reason == RejectReason::NonFp16KvForbidden,
          "#580: Q8_0 KV rejected fail-closed");
    q8_s.kv_dtype = KvDtype::Fp4;
    check(select_direct_f16_kv_dpas(q8_s, on).reason == RejectReason::NonFp16KvForbidden,
          "#580: FP4 KV rejected fail-closed");

    // Strict Lossless gate: unconditionally rejected until an actual compiled 0-ULP kernel is wired.
    DecodeShape ll_s = muse_global;
    ll_s.quality = QualityLane::Lossless;
    check(!select_direct_f16_kv_dpas(ll_s, on).use_direct_f16_dpas &&
              select_direct_f16_kv_dpas(ll_s, on).reason == RejectReason::LosslessExactGuard,
          "#580: Lossless unconditionally rejected fail-closed");

    // Invalid shapes (non-divisible GQA, zero/negative dims, active_m > 16, overflow) rejected fail-closed!
    check(select_direct_f16_kv_dpas(DecodeShape{15, 4, 128, 1, 16384, 0, QualityLane::Balanced, KvDtype::Fp16}, on)
              .reason == RejectReason::InvalidShape,
          "#580: non-divisible n_heads/n_kv_heads rejected");
    check(select_direct_f16_kv_dpas(DecodeShape{32, 2, 128, 0, 16384, 0, QualityLane::Balanced, KvDtype::Fp16}, on)
              .reason == RejectReason::InvalidShape,
          "#580: active_m=0 rejected");
    check(select_direct_f16_kv_dpas(DecodeShape{32, 2, 128, -1, 16384, 0, QualityLane::Balanced, KvDtype::Fp16}, on)
              .reason == RejectReason::InvalidShape,
          "#580: active_m=-1 rejected");
    check(select_direct_f16_kv_dpas(DecodeShape{32, 2, 128, 17, 16384, 0, QualityLane::Balanced, KvDtype::Fp16}, on)
              .reason == RejectReason::InvalidShape,
          "#580: active_m=17 rejected (> kMaxActiveM=16)");
    check(select_direct_f16_kv_dpas(DecodeShape{32, 2, 128, std::numeric_limits<int>::max(), 16384, 0,
                                                QualityLane::Balanced, KvDtype::Fp16}, on)
              .reason == RejectReason::InvalidShape,
          "#580: active_m=INT_MAX rejected without overflow");
    check(select_direct_f16_kv_dpas(DecodeShape{std::numeric_limits<int>::max(), 1, 128, 16, 16384, 0,
                                                QualityLane::Balanced, KvDtype::Fp16}, on)
              .reason == RejectReason::InvalidShape,
          "#580: n_heads=INT_MAX * M=16 rejected without overflow");

    // Explicit SWA/windowed rejection (even when swa_window >= 4096 / >= 32768!).
    const auto swa_2k = select_direct_f16_kv_dpas(
        DecodeShape{32, 2, 128, 1, 131072, 2048, QualityLane::Balanced, KvDtype::Fp16}, on);
    check(!swa_2k.use_direct_f16_dpas && swa_2k.effective_kv_len == 2048 &&
              swa_2k.reason == RejectReason::WindowedAttentionForbidden,
          "#580: SWA-2048 explicitly rejected (WindowedAttentionForbidden)");
    const auto swa_4k = select_direct_f16_kv_dpas(
        DecodeShape{32, 2, 128, 1, 131072, 4096, QualityLane::Balanced, KvDtype::Fp16}, on);
    check(!swa_4k.use_direct_f16_dpas && swa_4k.effective_kv_len == 4096 &&
              swa_4k.reason == RejectReason::WindowedAttentionForbidden,
          "#580: SWA-4096 explicitly rejected (not admitted via min_kv_len_hd128)");
    const auto swa_64k = select_direct_f16_kv_dpas(
        DecodeShape{32, 2, 128, 1, 131072, 65536, QualityLane::Balanced, KvDtype::Fp16}, on);
    check(!swa_64k.use_direct_f16_dpas && swa_64k.effective_kv_len == 65536 &&
              swa_64k.reason == RejectReason::WindowedAttentionForbidden,
          "#580: SWA-65536 explicitly rejected (global attention only)");
}

void test_arcane_model_shape_matrix() {
    PolicyConfig cfg_hd128{};
    cfg_hd128.enabled = true;
    cfg_hd128.allow_hd256_tiled = false;

    PolicyConfig cfg_hd256 = cfg_hd128;
    cfg_hd256.allow_hd256_tiled = true;

    // 1. Muse global layers: TP1 32Q/2KV (G=16) and TP2 16Q/1KV (G=16), HD=128 -> 2 DPAS tiles @ M=1, 100% util!
    const auto muse_m1_short = select_direct_f16_kv_dpas(
        DecodeShape{32, 2, 128, 1, 2048, 0, QualityLane::Balanced, KvDtype::Fp16}, cfg_hd128);
    check(!muse_m1_short.use_direct_f16_dpas && muse_m1_short.reason == RejectReason::BelowContextCrossover,
          "#580 Muse TP1 HD=128: short 2K ctx stays on SIMT split-K");

    const auto muse_m1_swa = select_direct_f16_kv_dpas(
        DecodeShape{32, 2, 128, 1, 131072, 2048, QualityLane::Balanced, KvDtype::Fp16}, cfg_hd128);
    check(!muse_m1_swa.use_direct_f16_dpas && muse_m1_swa.effective_kv_len == 2048 &&
              muse_m1_swa.reason == RejectReason::WindowedAttentionForbidden,
          "#580 Muse TP1 SWA-2048: explicitly rejected as windowed");

    const auto muse_tp1_deep = select_direct_f16_kv_dpas(
        DecodeShape{32, 2, 128, 1, 131072, 0, QualityLane::Balanced, KvDtype::Fp16}, cfg_hd128);
    check(muse_tp1_deep.use_direct_f16_dpas && muse_tp1_deep.gqa_ratio == 16 &&
              muse_tp1_deep.aggregate_q_heads == 16 && muse_tp1_deep.dpas_tiles_per_kv_head == 2 &&
              muse_tp1_deep.padded_q_rows == 16 &&
              std::fabs(muse_tp1_deep.dpas_utilization - 1.0) < 1e-12 &&
              std::fabs(muse_tp1_deep.padding_waste) < 1e-12,
          "#580 Muse TP1 (32/2, G=16) 131K M=1: 2 DPAS tiles, 100% XMX util (0% waste), admitted!");

    const auto muse_tp2_deep = select_direct_f16_kv_dpas(
        DecodeShape{16, 1, 128, 1, 131072, 0, QualityLane::Balanced, KvDtype::Fp16}, cfg_hd128);
    check(muse_tp2_deep.use_direct_f16_dpas && muse_tp2_deep.gqa_ratio == 16 &&
              muse_tp2_deep.aggregate_q_heads == 16 && muse_tp2_deep.dpas_tiles_per_kv_head == 2 &&
              muse_tp2_deep.padded_q_rows == 16 &&
              std::fabs(muse_tp2_deep.dpas_utilization - 1.0) < 1e-12 &&
              std::fabs(muse_tp2_deep.padding_waste) < 1e-12,
          "#580 Muse TP2 (16/1, G=16) 131K M=1: 2 DPAS tiles, 100% XMX util (0% waste), admitted!");

    const auto muse_tp1_m16 = select_direct_f16_kv_dpas(
        DecodeShape{32, 2, 128, 16, 131072, 0, QualityLane::Balanced, KvDtype::Fp16}, cfg_hd128);
    check(muse_tp1_m16.use_direct_f16_dpas && muse_tp1_m16.aggregate_q_heads == 256 &&
              muse_tp1_m16.dpas_tiles_per_kv_head == 32 &&
              std::fabs(muse_tp1_m16.dpas_utilization - 1.0) < 1e-12,
          "#580 Muse TP1 M=16 (upper bound): admitted with Q_eff=256, 32 DPAS tiles");

    // Muse 16/4 (G=4, HD=128): at 8K M=1 Q_eff=4 < 6 (rejected), at 64K M=1 Q_eff=4 >= 4 (admitted at 50% util),
    // and at 8K M=2 Q_eff=8 -> 100% util (admitted!).
    const auto muse_g4_8k_m1 = select_direct_f16_kv_dpas(
        DecodeShape{16, 4, 128, 1, 8192, 0, QualityLane::Balanced, KvDtype::Fp16}, cfg_hd128);
    check(!muse_g4_8k_m1.use_direct_f16_dpas &&
              muse_g4_8k_m1.reason == RejectReason::BelowAggregateQueryHeadCrossover,
          "#580 G=4 8K M=1: Q_eff=4 rejected below deep_ctx_threshold");
    const auto muse_g4_64k_m1 = select_direct_f16_kv_dpas(
        DecodeShape{16, 4, 128, 1, 65536, 0, QualityLane::Balanced, KvDtype::Fp16}, cfg_hd128);
    check(muse_g4_64k_m1.use_direct_f16_dpas && std::fabs(muse_g4_64k_m1.dpas_utilization - 0.5) < 1e-12,
          "#580 G=4 64K M=1: admitted at deep ctx crossover (50% util)");
    const auto muse_g4_8k_m2 = select_direct_f16_kv_dpas(
        DecodeShape{16, 4, 128, 2, 8192, 0, QualityLane::Balanced, KvDtype::Fp16}, cfg_hd128);
    check(muse_g4_8k_m2.use_direct_f16_dpas && muse_g4_8k_m2.aggregate_q_heads == 8 &&
              std::fabs(muse_g4_8k_m2.dpas_utilization - 1.0) < 1e-12,
          "#580 G=4 8K M=2: Q_eff=8 hits 100% XMX utilization -> admitted!");

    // 2. Qwen3.8-27B (TP1 24/4 & TP2 12/2 -> G=6, HD=256):
    //    Rejected unless allow_hd256_tiled=true; with tiled opt-in -> 75% util at M=1, 100% at M=4!
    DecodeShape q38_tp1{24, 4, 256, 1, 131072, 0, QualityLane::Balanced, KvDtype::Fp16};
    DecodeShape q38_tp2{12, 2, 256, 1, 131072, 0, QualityLane::Balanced, KvDtype::Fp16};
    check(select_direct_f16_kv_dpas(q38_tp1, cfg_hd128).reason == RejectReason::UnsupportedHeadDim,
          "#580 Qwen3.8 HD=256 rejected without allow_hd256_tiled");
    const auto r_q38_1 = select_direct_f16_kv_dpas(q38_tp1, cfg_hd256);
    const auto r_q38_2 = select_direct_f16_kv_dpas(q38_tp2, cfg_hd256);
    check(r_q38_1.use_direct_f16_dpas && r_q38_2.use_direct_f16_dpas &&
              r_q38_1.aggregate_q_heads == 6 && r_q38_2.aggregate_q_heads == 6 &&
              std::fabs(r_q38_1.dpas_utilization - 0.75) < 1e-12 &&
              std::fabs(r_q38_2.padding_waste - 0.25) < 1e-12,
          "#580 Qwen3.8 TP1(24/4) & TP2(12/2) identical G=6 -> 75% XMX util at M=1");

    DecodeShape q38_m4 = q38_tp1;
    q38_m4.active_m = 4;
    const auto r_q38_m4 = select_direct_f16_kv_dpas(q38_m4, cfg_hd256);
    check(r_q38_m4.use_direct_f16_dpas && r_q38_m4.aggregate_q_heads == 24 &&
              std::fabs(r_q38_m4.dpas_utilization - 1.0) < 1e-12,
          "#580 Qwen3.8 M=4 verify: Q_eff=24 -> 100% XMX util (0% waste)");

    // 3. Qwen3.5-9B (16/4 -> G=4, HD=256): rejected at 16K M=1 (Q_eff=4 < 6), admitted at 131K M=1 (50% util) or 16K M=2 (100% util).
    check(select_direct_f16_kv_dpas(DecodeShape{16, 4, 256, 1, 16384, 0, QualityLane::Balanced, KvDtype::Fp16}, cfg_hd256)
              .reason == RejectReason::BelowAggregateQueryHeadCrossover,
          "#580 Qwen3.5-9B 16K M=1: Q_eff=4 rejected below 32K crossover");
    const auto r_q35_131k = select_direct_f16_kv_dpas(
        DecodeShape{16, 4, 256, 1, 131072, 0, QualityLane::Balanced, KvDtype::Fp16}, cfg_hd256);
    check(r_q35_131k.use_direct_f16_dpas && std::fabs(r_q35_131k.dpas_utilization - 0.5) < 1e-12,
          "#580 Qwen3.5-9B 131K M=1: admitted at 50% util (matches llama.cpp #32486 deep-ctx regime)");

    // 4. Gemma-4 global HD=512: ALWAYS rejected fail-closed (GRF-128 spill risk)!
    //    Gemma-4 low-G (8/4 -> G=2, HD=256): rejected at M=1 (25% util, 75% waste), admitted at M=4 (Q_eff=8 -> 100%).
    check(select_direct_f16_kv_dpas(DecodeShape{16, 2, 512, 4, 131072, 0, QualityLane::Balanced, KvDtype::Fp16}, cfg_hd256)
              .reason == RejectReason::UnsupportedHeadDim,
          "#580 Gemma-4 HD=512 rejected fail-closed for GRF-128 safety");
    check(select_direct_f16_kv_dpas(DecodeShape{8, 4, 256, 1, 131072, 0, QualityLane::Balanced, KvDtype::Fp16}, cfg_hd256)
              .reason == RejectReason::BelowAggregateQueryHeadCrossover,
          "#580 Gemma-4 G=2 M=1 (25% util, 75% waste) rejected fail-closed");
    const auto r_g4_m4 = select_direct_f16_kv_dpas(
        DecodeShape{8, 4, 256, 4, 131072, 0, QualityLane::Balanced, KvDtype::Fp16}, cfg_hd256);
    check(r_g4_m4.use_direct_f16_dpas && std::fabs(r_g4_m4.dpas_utilization - 1.0) < 1e-12,
          "#580 Gemma-4 G=2 M=4: Q_eff=8 hits 100% XMX util -> admitted!");

    // 5. Strict padding waste cap test (e.g. G=1, M=9 -> Q_eff=9 -> padded=16 -> 43.75% waste vs tighter cap 30%).
    PolicyConfig tight = cfg_hd128;
    tight.max_padding_waste = 0.30;
    const auto r_waste = select_direct_f16_kv_dpas(
        DecodeShape{16, 4, 128, 1, 65536, 0, QualityLane::Balanced, KvDtype::Fp16}, tight);
    check(!r_waste.use_direct_f16_dpas && r_waste.reason == RejectReason::ExcessivePaddingWaste,
          "#580: tighter max_padding_waste=0.30 rejects 50%-waste shape fail-closed");
}

void test_concurrent_tsan() {
    PolicyConfig cfg{};
    cfg.enabled = true;
    cfg.allow_hd256_tiled = true;
    std::atomic<int> bad{0};
    std::vector<std::thread> threads;
    for (int t = 0; t < 4; ++t) {
        threads.emplace_back([&, t]() {
            for (int m = 1; m <= 8; ++m) {
                const auto r = select_direct_f16_kv_dpas(
                    DecodeShape{24, 4, 256, m, 65536 + t * 1024, 0, QualityLane::Balanced, KvDtype::Fp16}, cfg);
                if (!r.use_direct_f16_dpas || r.aggregate_q_heads != 6 * m) {
                    bad.fetch_add(1, std::memory_order_relaxed);
                }
            }
        });
    }
    for (auto& th : threads) th.join();
    check(bad.load(std::memory_order_acquire) == 0, "#580 tsan: concurrent pure selector is 100% race-free");
}

} // namespace

int main() {
    test_default_off_and_invariance_gates();
    test_arcane_model_shape_matrix();
    test_concurrent_tsan();

    if (g_failures == 0) {
        std::printf("F16_KV_DPAS_DECODE_580 PASS checks=%d failures=0\n", g_checks);
        return 0;
    }
    std::fprintf(stderr, "F16_KV_DPAS_DECODE_580 FAIL checks=%d failures=%d\n", g_checks, g_failures);
    return 1;
}
