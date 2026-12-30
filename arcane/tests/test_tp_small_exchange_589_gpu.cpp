// arcane/tests/test_tp_small_exchange_589_gpu.cpp
// Issue #589: Dual-mode CPU / SYCL-GPU standalone comparator for small TP exchanges.
//
// Compares all 6 ABBA arms (256x4, 128x8, 64x16) x (BaselinePerWgSystem, SinglePublisherSystem):
//   - Strict 0-ULP FP32 and BF16 reduction parity (TP=2 and TP=4)
//   - Canonical decode shapes (Muse H=6656, Qwen3.8 H=5120, Qwen4 H=2048, M=1..16) + ragged tails
//   - NaN / +/-Inf / -0.0f / subnormal preservation AND fail-closed non-finite rejection
//   - Front & back guard canaries around every partial, packed BF16, and output buffer
//   - All 6 ABBA arms retained & verified in mirrored order (0..5, 5..0)
//   - Concurrent multi-thread TSan stress test in CPU mode
//   - Real SYCL GPU kernel verification + mirrored 6-arm ABBA latency sweep when compiled with icpx -fsycl
//
// CPU build:
//   g++ -std=c++20 -O2 -g -Wall -Wextra -Werror -ffp-contract=off -pthread -DB70_SHARED_HOST_ONLY -Iarcane/include/runtime arcane/tests/test_tp_small_exchange_589_gpu.cpp -o /tmp/test_tp_589_cpu
// SYCL GPU build (TurinD8 / 2x-4x B70):
//   icpx -fsycl -std=c++20 -O2 -Wall -Wextra -Werror -ffp-contract=off -fp-model=precise -pthread -Iarcane/include/runtime arcane/tests/test_tp_small_exchange_589_gpu.cpp -o /tmp/test_tp_589_gpu

#include "tp_small_exchange_policy.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <thread>
#include <vector>

#if defined(SYCL_LANGUAGE_VERSION) && !defined(B70_SHARED_HOST_ONLY)
  #include <sycl/sycl.hpp>
  #include <sycl/ext/intel/experimental/grf_size_properties.hpp>
  #define B70_TP589_SYCL_GPU 1
#endif

using namespace b70::tp_small_exchange;

namespace {

std::atomic<int> g_checks{0};
std::atomic<int> g_failures{0};

void check(bool cond, const char* msg) {
    g_checks.fetch_add(1, std::memory_order_relaxed);
    if (!cond) {
        g_failures.fetch_add(1, std::memory_order_relaxed);
        std::fprintf(stderr, "[FAIL] %s\n", msg);
    }
}

struct ArmSpec {
    int id;
    const char* label;
    PublisherGeom geom;
    FenceMode fence_mode;
};

constexpr std::array<ArmSpec, 6> kArms = {{
    {0, "256x4_baseline", PublisherGeom::Wg256x4, FenceMode::BaselinePerWgSystem},
    {1, "128x8_baseline", PublisherGeom::Wg128x8, FenceMode::BaselinePerWgSystem},
    {2, "64x16_baseline", PublisherGeom::Wg64x16, FenceMode::BaselinePerWgSystem},
    {3, "256x4_minfence", PublisherGeom::Wg256x4, FenceMode::SinglePublisherSystem},
    {4, "128x8_minfence", PublisherGeom::Wg128x8, FenceMode::SinglePublisherSystem},
    {5, "64x16_minfence", PublisherGeom::Wg64x16, FenceMode::SinglePublisherSystem},
}};

// Mirrored 6-arm ABBA sequence: every arm executes twice (forward + reverse) to cancel thermal drift.
constexpr std::array<int, 12> kAbbaOrder = {{0, 1, 2, 3, 4, 5, 5, 4, 3, 2, 1, 0}};

template <class T>
struct GuardedBuf {
    static constexpr size_t kGuardElems = 16u;
    std::vector<uint32_t> raw;
    size_t count = 0;

    explicit GuardedBuf(size_t n) : count(n) {
        const size_t payload_words = (n * sizeof(T) + sizeof(uint32_t) - 1u) / sizeof(uint32_t);
        raw.assign(2u * kGuardElems + payload_words, 0u);
        for (size_t i = 0; i < kGuardElems; ++i) {
            raw[i] = kCanaryFront ^ static_cast<uint32_t>(i);
            raw[raw.size() - kGuardElems + i] = kCanaryBack ^ static_cast<uint32_t>(i);
        }
    }

    T* data() noexcept {
        return reinterpret_cast<T*>(raw.data() + kGuardElems);
    }
    const T* data() const noexcept {
        return reinterpret_cast<const T*>(raw.data() + kGuardElems);
    }

    bool canaries_intact() const noexcept {
        for (size_t i = 0; i < kGuardElems; ++i) {
            if (raw[i] != (kCanaryFront ^ static_cast<uint32_t>(i))) return false;
            if (raw[raw.size() - kGuardElems + i] != (kCanaryBack ^ static_cast<uint32_t>(i))) return false;
        }
        return true;
    }
};

float deterministic_val(int rank, size_t idx) noexcept {
    // Rich bit pattern across normal ranges, negative values, and sub-ULP rounding boundaries.
    uint64_t h = (static_cast<uint64_t>(rank + 1) * 0x9E3779B97F4A7C15ull) ^
                 (static_cast<uint64_t>(idx + 17u) * 0xBF58476D1CE4E5B9ull);
    h ^= (h >> 30);
    h *= 0xBF58476D1CE4E5B9ull;
    h ^= (h >> 27);
    const int32_t signed_v = static_cast<int32_t>(h & 0xFFFFu) - 32768;
    const float base = static_cast<float>(signed_v) * (1.0f / 4096.0f);
    // Include tie-to-even BF16 rounding boundaries (bit 15 set, bits 0..14 zero).
    if ((idx & 31u) == 7u) {
        const uint32_t u = std::bit_cast<uint32_t>(base);
        return std::bit_cast<float>((u & 0xFFFF0000u) | 0x00008000u);
    }
    return base;
}

void test_default_off_policy_and_env() {
    PolicyConfig def{};
    check(!def.enabled, "PolicyConfig default must be strictly OFF");
    check(!parse_min_fence_env(nullptr), "env nullptr -> OFF");
    check(!parse_min_fence_env(""), "env empty -> OFF");
    check(!parse_min_fence_env("auto"), "env auto -> OFF (strict opt-in)");
    check(!parse_min_fence_env("0"), "env 0 -> OFF");
    check(!parse_min_fence_env("off"), "env off -> OFF");
    check(!parse_min_fence_env("false"), "env false -> OFF");
    check(!parse_min_fence_env("bogus"), "env invalid -> fail-closed OFF");
    check(parse_min_fence_env("1"), "env 1 -> ON");
    check(parse_min_fence_env("ON"), "env ON -> ON");
    check(parse_min_fence_env("true"), "env true -> ON");
    check(parse_min_fence_env("Yes"), "env Yes -> ON");

    PublisherGeom g = PublisherGeom::Wg256x4;
    check(parse_publisher_geom_env("256x4", g) && g == PublisherGeom::Wg256x4, "geom 256x4");
    check(parse_publisher_geom_env("128x8", g) && g == PublisherGeom::Wg128x8, "geom 128x8");
    check(parse_publisher_geom_env("64x16", g) && g == PublisherGeom::Wg64x16, "geom 64x16");
    check(!parse_publisher_geom_env("32x32", g) && g == PublisherGeom::Wg64x16, "invalid geom preserves out");

    const PolicyConfig resolved_off = resolve_policy(nullptr, "128x8", true);
    check(!resolved_off.enabled && resolved_off.geom == PublisherGeom::Wg128x8 && resolved_off.fail_closed_nonfinite,
          "resolve_policy default-OFF with geom & fail_closed");
    const PolicyConfig resolved_on = resolve_policy("1", "64x16", false);
    check(resolved_on.enabled && resolved_on.geom == PublisherGeom::Wg64x16, "resolve_policy explicit ON");
}

void test_fence_accounting_matrix() {
    // Verify exact work-group and source-level system-release barrier/fence counts for
    // Muse H=6656, Qwen3.8 H=5120, Qwen4 H=2048, enforcing multi_wg_max_elems=65536 and gather cap=32.
    struct Case {
        const char* name;
        size_t hidden;
        size_t m;
        ExchangeKind kind;
        size_t expect_base_groups;
        size_t expect_base_sys_rel;
        size_t expect_opt_groups;
        size_t expect_min_sys_rel;
        bool expect_minfence_applied;
        bool expect_single_wg;
    };
    const Case cases[] = {
        {"Qwen4 M=1",    2048u,  1u, ExchangeKind::P2pAllReduceSeparate,  2u,  4u,  1u,  1u, true,  true},
        {"Qwen4 M=4",    2048u,  4u, ExchangeKind::P2pAllReduceSeparate,  8u, 10u,  1u,  1u, true,  true},
        {"Qwen4 M=8",    2048u,  8u, ExchangeKind::P2pAllReduceSeparate, 16u, 18u,  1u,  1u, true,  true},
        {"Qwen4 M=16",   2048u, 16u, ExchangeKind::P2pAllReduceSeparate, 16u, 18u, 16u,  1u, true,  false},
        {"Qwen3.8 M=1",  5120u,  1u, ExchangeKind::P2pAllReduceSeparate,  5u,  7u,  1u,  1u, true,  true},
        {"Qwen3.8 M=4",  5120u,  4u, ExchangeKind::P2pAllReduceSeparate, 16u, 18u, 16u,  1u, true,  false},
        {"Muse M=1",     6656u,  1u, ExchangeKind::P2pRowGatherUncapped,  7u,  9u,  1u,  1u, true,  true},
        {"Muse M=4",     6656u,  4u, ExchangeKind::P2pRowGatherUncapped, 26u, 28u, 26u,  1u, true,  false},
        {"Muse M=8",     6656u,  8u, ExchangeKind::P2pRowGatherUncapped, 32u, 34u, 32u,  1u, true,  false},
        // Muse M=16 (106,496 > default multi_wg_max_elems=65,536): strictly falls back to baseline (cap=32, 34 sites)!
        {"Muse M=16",    6656u, 16u, ExchangeKind::P2pRowGatherUncapped, 32u, 34u, 32u, 34u, false, false},
    };
    for (const auto& tc : cases) {
        const size_t n = tc.hidden * tc.m;
        const auto base = account_exchange(
            2, n, tc.kind, WireType::Bf16, PublisherGeom::Wg256x4, FenceMode::BaselinePerWgSystem);
        const auto opt = account_exchange(
            2, n, tc.kind, WireType::Bf16, PublisherGeom::Wg64x16, FenceMode::SinglePublisherSystem);
        const auto plan = plan_chunk_publisher(
            2, n, PublisherGeom::Wg64x16, FenceMode::SinglePublisherSystem, PolicyConfig{}, tc.kind);
        check(base.valid && !base.bulk_fallback, tc.name);
        check(base.work_groups == tc.expect_base_groups, "baseline work_groups matches tp_allreduce/tp_row_gather");
        check(base.total_system_release_fences == tc.expect_base_sys_rel, "baseline system release sites exact");
        check(opt.valid && opt.work_groups == tc.expect_opt_groups &&
                  opt.total_system_release_fences == tc.expect_min_sys_rel &&
                  opt.minfence_applied == tc.expect_minfence_applied &&
                  opt.single_wg_fast_path == tc.expect_single_wg,
              "minfence cutoff, gather cap=32, and system release sites exact");
        check(plan.valid && plan.groups == opt.work_groups &&
                  plan.minfence_applied == opt.minfence_applied &&
                  plan.system_release_fences == opt.total_system_release_fences,
              "plan_chunk_publisher matches account_exchange identically (incl. gather cap=32)");
        if (tc.expect_minfence_applied) {
            check(opt.total_system_release_fences < base.total_system_release_fences, "strict reduction when eligible");
        }
    }

    // Explicit multi_wg_max_elems=131072 enables minfence for Muse M=16 (106,496) with gather cap=32!
    PolicyConfig extended{};
    extended.enabled = true;
    extended.multi_wg_max_elems = 131072u;
    const auto muse16_ext = account_exchange(
        2, 6656u * 16u, ExchangeKind::P2pRowGatherUncapped, WireType::Bf16,
        PublisherGeom::Wg64x16, FenceMode::SinglePublisherSystem, extended);
    check(muse16_ext.valid && muse16_ext.minfence_applied && muse16_ext.work_groups == 32u &&
              muse16_ext.total_system_release_fences == 1u,
          "explicit multi_wg_max_elems=131072 enables Muse M=16 minfence with cap=32");

    // Bulk prefill (Qwen3.8 H=5120 M=128 = 655,360 > 65,536) falls back cleanly on P2pAllReduceSeparate.
    const auto bulk = account_exchange(
        4, 5120u * 128u, ExchangeKind::P2pAllReduceSeparate, WireType::Bf16,
        PublisherGeom::Wg64x16, FenceMode::SinglePublisherSystem);
    check(bulk.valid && bulk.bulk_fallback && !bulk.minfence_applied && bulk.total_system_release_fences == 0u,
          "bulk prefill > 65536 falls back cleanly on P2pAllReduceSeparate");

    // Host-staged path reports 0 GPU system fences.
    const auto host = account_exchange(
        2, 6656u, ExchangeKind::HostStagedAllReduce, WireType::Fp32,
        PublisherGeom::Wg256x4, FenceMode::BaselinePerWgSystem);
    check(host.valid && host.bulk_fallback && host.total_system_release_fences == 0u,
          "host-staged path emits 0 GPU system fences");
}

void test_six_arm_abba_parity_and_tails() {
    const std::vector<size_t> shapes = {
        // Ragged tails (non-multiples of 4, 8, 16, 1024)
        1u, 3u, 5u, 7u, 13u, 17u, 63u, 65u, 127u, 255u, 257u, 1023u, 1025u, 2047u, 5119u, 6659u,
        // Canonical decode shapes (Qwen4 H=2048, Qwen3.8 H=5120, Muse H=6656, M=1..4)
        2048u, 5120u, 6656u, 8192u, 16384u, 20480u, 26624u
    };

    std::array<int, 6> arm_runs{};
    for (int tp : {2, 4}) {
        for (size_t count : shapes) {
            std::vector<GuardedBuf<float>> partials;
            partials.reserve(static_cast<size_t>(tp));
            std::array<const float*, kMaxTpWorld> p_ptrs{};
            for (int r = 0; r < tp; ++r) {
                partials.emplace_back(count);
                float* dst = partials.back().data();
                for (size_t i = 0; i < count; ++i) dst[i] = deterministic_val(r, i);
                p_ptrs[static_cast<size_t>(r)] = dst;
            }

            // Exact reference FP32 and BF16 reductions.
            std::vector<float> ref_f32(count);
            std::vector<uint16_t> ref_bf16(count);
            std::vector<float> ref_bf16_f32(count);
            std::vector<std::vector<uint16_t>> ref_packed(static_cast<size_t>(tp), std::vector<uint16_t>(count));
            std::array<const uint16_t*, kMaxTpWorld> ref_bptrs{};
            for (int r = 0; r < tp; ++r) {
                for (size_t i = 0; i < count; ++i) {
                    ref_packed[static_cast<size_t>(r)][i] = f32_to_bf16_rne(p_ptrs[static_cast<size_t>(r)][i]);
                }
                ref_bptrs[static_cast<size_t>(r)] = ref_packed[static_cast<size_t>(r)].data();
            }
            for (size_t i = 0; i < count; ++i) {
                ref_f32[i] = pairwise_sum_f32(p_ptrs.data(), tp, i);
                ref_bf16[i] = pairwise_sum_bf16(ref_bptrs.data(), tp, i);
                if (tp == 2) {
                    ref_bf16_f32[i] = bf16_to_f32(ref_bptrs[0][i]) + bf16_to_f32(ref_bptrs[1][i]);
                } else {
                    ref_bf16_f32[i] = (bf16_to_f32(ref_bptrs[0][i]) + bf16_to_f32(ref_bptrs[1][i])) +
                                      (bf16_to_f32(ref_bptrs[2][i]) + bf16_to_f32(ref_bptrs[3][i]));
                }
            }

            // Retain & verify ALL 6 ABBA arms in mirrored sequence.
            for (int arm_id : kAbbaOrder) {
                const ArmSpec& arm = kArms[static_cast<size_t>(arm_id)];
                const ChunkPublisherPlan plan = plan_chunk_publisher(tp, count, arm.geom, arm.fence_mode);
                check(plan.valid, "chunk publisher plan valid");

                GuardedBuf<float> out_f32(count);
                check(reduce_f32_chunked_cpu(p_ptrs.data(), out_f32.data(), tp, count, plan), "FP32 chunk reduce ok");
                check(out_f32.canaries_intact(), "FP32 output guard canaries intact");

                bool f32_exact = true;
                for (size_t i = 0; i < count; ++i) {
                    if (std::bit_cast<uint32_t>(out_f32.data()[i]) != std::bit_cast<uint32_t>(ref_f32[i])) {
                        f32_exact = false;
                        break;
                    }
                }
                check(f32_exact, "0-ULP bit-exact FP32 parity across ABBA arm");

                std::vector<GuardedBuf<uint16_t>> packed;
                packed.reserve(static_cast<size_t>(tp));
                std::array<const uint16_t*, kMaxTpWorld> b_ptrs{};
                for (int r = 0; r < tp; ++r) {
                    packed.emplace_back(count);
                    check(pack_bf16_chunked_cpu(p_ptrs[static_cast<size_t>(r)], packed.back().data(), count, plan),
                          "BF16 chunk pack ok");
                    check(packed.back().canaries_intact(), "BF16 packed staging guard canaries intact");
                    b_ptrs[static_cast<size_t>(r)] = packed.back().data();
                }

                GuardedBuf<uint16_t> out_bf16(count);
                GuardedBuf<float> out_bf16_f32(count);
                check(reduce_bf16_chunked_cpu(b_ptrs.data(), out_bf16.data(), out_bf16_f32.data(), tp, count, plan),
                      "BF16 chunk reduce ok");
                check(out_bf16.canaries_intact() && out_bf16_f32.canaries_intact(),
                      "BF16 output guard canaries intact");

                bool bf16_exact = true;
                for (size_t i = 0; i < count; ++i) {
                    if (out_bf16.data()[i] != ref_bf16[i] ||
                        std::bit_cast<uint32_t>(out_bf16_f32.data()[i]) != std::bit_cast<uint32_t>(ref_bf16_f32[i])) {
                        bf16_exact = false;
                        break;
                    }
                }
                check(bf16_exact, "0-ULP bit-exact BF16 + unpacked-FP32 parity across ABBA arm");
                ++arm_runs[static_cast<size_t>(arm_id)];
            }

            for (int r = 0; r < tp; ++r) {
                check(partials[static_cast<size_t>(r)].canaries_intact(), "input partial guard canaries intact");
            }
        }
    }

    for (int a = 0; a < 6; ++a) {
        check(arm_runs[static_cast<size_t>(a)] == static_cast<int>(2u * 2u * shapes.size()),
              "all 6 ABBA arms retained and executed equally");
    }
}

void test_nan_inf_and_fail_closed() {
    constexpr size_t kN = 19u; // ragged tail
    GuardedBuf<float> p0(kN), p1(kN), p2(kN), p3(kN);
    for (size_t i = 0; i < kN; ++i) {
        p0.data()[i] = 1.0f;
        p1.data()[i] = -1.0f;
        p2.data()[i] = 0.5f;
        p3.data()[i] = -0.5f;
    }
    p0.data()[0] = -0.0f;
    p1.data()[0] = -0.0f;
    p0.data()[3] = std::numeric_limits<float>::quiet_NaN();
    p1.data()[5] = std::numeric_limits<float>::infinity();
    p2.data()[7] = -std::numeric_limits<float>::infinity();
    p3.data()[11] = std::bit_cast<float>(0x7FC12345u); // custom NaN payload -> must canonicalize to 0x7FC0 in BF16
    p0.data()[18] = std::numeric_limits<float>::denorm_min();

    const std::array<const float*, 4> ptrs = {p0.data(), p1.data(), p2.data(), p3.data()};

    for (const auto& arm : kArms) {
        const auto plan = plan_chunk_publisher(4, kN, arm.geom, arm.fence_mode);

        // 1) Fail-closed mode rejects non-finite inputs BEFORE modifying destination buffers.
        GuardedBuf<float> dst_fc(kN);
        for (size_t i = 0; i < kN; ++i) dst_fc.data()[i] = 42.0f;
        NonFiniteCheck nf{};
        const bool ok_f32 = reduce_f32_chunked_cpu(ptrs.data(), dst_fc.data(), 4, kN, plan, true, &nf);
        check(!ok_f32 && !nf.ok && nf.bad_rank == 0 && nf.bad_index == 3u,
              "fail-closed FP32 rejects NaN with exact rank/index");
        bool untouched = true;
        for (size_t i = 0; i < kN; ++i) {
            if (dst_fc.data()[i] != 42.0f) untouched = false;
        }
        check(untouched && dst_fc.canaries_intact(), "fail-closed FP32 leaves dst untouched and canaries intact");

        GuardedBuf<uint16_t> pack_fc(kN);
        for (size_t i = 0; i < kN; ++i) pack_fc.data()[i] = 0x1234u;
        size_t bad_idx = 999u;
        const bool ok_pack = pack_bf16_chunked_cpu(p0.data(), pack_fc.data(), kN, plan, true, &bad_idx);
        check(!ok_pack && bad_idx == 3u && pack_fc.data()[0] == 0x1234u && pack_fc.canaries_intact(),
              "fail-closed BF16 pack rejects NaN before mutating staging buffer");

        // 2) Non-fail-closed IEEE wire mode: preserves NaN/Inf/-0.0f and canonicalizes all BF16 NaNs to 0x7FC0.
        GuardedBuf<uint16_t> b0(kN), b1(kN), b2(kN), b3(kN);
        check(pack_bf16_chunked_cpu(p0.data(), b0.data(), kN, plan, false), "IEEE pack p0");
        check(pack_bf16_chunked_cpu(p1.data(), b1.data(), kN, plan, false), "IEEE pack p1");
        check(pack_bf16_chunked_cpu(p2.data(), b2.data(), kN, plan, false), "IEEE pack p2");
        check(pack_bf16_chunked_cpu(p3.data(), b3.data(), kN, plan, false), "IEEE pack p3");
        check(b0.data()[3] == kBf16CanonicalQNaN && b3.data()[11] == kBf16CanonicalQNaN,
              "BF16 pack canonicalizes arbitrary NaN payloads to 0x7FC0");
        check(b1.data()[5] == 0x7F80u && b2.data()[7] == 0xFF80u, "BF16 pack preserves +Inf and -Inf");

        const std::array<const uint16_t*, 4> bptrs = {b0.data(), b1.data(), b2.data(), b3.data()};
        GuardedBuf<uint16_t> b_out(kN);
        GuardedBuf<float> f_out(kN);
        NonFiniteCheck bnf{};
        check(!reduce_bf16_chunked_cpu(bptrs.data(), b_out.data(), f_out.data(), 4, kN, plan, true, &bnf) &&
                  !bnf.ok && bnf.bad_rank == 0 && bnf.bad_index == 3u,
              "fail-closed BF16 reduce detects non-finite packed wire element");
        check(reduce_bf16_chunked_cpu(bptrs.data(), b_out.data(), f_out.data(), 4, kN, plan, false),
              "IEEE BF16 reduce completes on NaN/Inf wire");
        check(b_out.data()[3] == kBf16CanonicalQNaN && b_out.data()[11] == kBf16CanonicalQNaN &&
                  b_out.data()[5] == 0x7F80u && b_out.data()[7] == 0xFF80u,
              "IEEE BF16 reduce preserves canonical NaN and +/-Inf");
        check(b0.canaries_intact() && b1.canaries_intact() && b2.canaries_intact() && b3.canaries_intact() &&
                  b_out.canaries_intact() && f_out.canaries_intact(),
              "NaN/Inf test guard canaries intact");
    }
}

void test_concurrent_mailbox_tsan() {
    // 4-rank concurrent double-buffered mailbox + single-release publisher stress test under TSan.
    constexpr int kTp = 4;
    constexpr size_t kCount = 6656u; // Muse H=6656 M=1
    constexpr int kIters = 16;

    std::array<std::array<GuardedBuf<uint16_t>, 2>, kTp> staged = {{
        {GuardedBuf<uint16_t>(kCount), GuardedBuf<uint16_t>(kCount)},
        {GuardedBuf<uint16_t>(kCount), GuardedBuf<uint16_t>(kCount)},
        {GuardedBuf<uint16_t>(kCount), GuardedBuf<uint16_t>(kCount)},
        {GuardedBuf<uint16_t>(kCount), GuardedBuf<uint16_t>(kCount)},
    }};
    std::array<GuardedBuf<float>, kTp> outputs = {{
        GuardedBuf<float>(kCount), GuardedBuf<float>(kCount),
        GuardedBuf<float>(kCount), GuardedBuf<float>(kCount),
    }};
    // Separate cache-line-padded atomic mailbox slots per rank (mirrors TpP2pGpuBarrier stride).
    struct alignas(64) MailboxSlot {
        std::atomic<uint32_t> seq{0};
    };
    std::array<std::array<MailboxSlot, kTp>, kTp> inbox{};
    std::atomic<int> bad_ranks{0};

    std::vector<std::thread> threads;
    for (int r = 0; r < kTp; ++r) {
        threads.emplace_back([&, r]() {
            GuardedBuf<float> own(kCount);
            for (int iter = 0; iter < kIters; ++iter) {
                const uint32_t ph = static_cast<uint32_t>(iter & 1);
                const uint32_t seq = static_cast<uint32_t>(iter + 1);
                const ArmSpec& arm = kArms[static_cast<size_t>(iter % 6)];
                const auto plan = plan_chunk_publisher(kTp, kCount, arm.geom, arm.fence_mode);

                for (size_t i = 0; i < kCount; ++i) {
                    own.data()[i] = deterministic_val(r, i + static_cast<size_t>(iter) * 7u);
                }
                if (!pack_bf16_chunked_cpu(own.data(), staged[static_cast<size_t>(r)][ph].data(), kCount, plan)) {
                    bad_ranks.fetch_add(1, std::memory_order_relaxed);
                    return;
                }
                // Single release publication per rank (mirrors single system release fence).
                for (int peer = 0; peer < kTp; ++peer) {
                    inbox[static_cast<size_t>(peer)][static_cast<size_t>(r)].seq.store(seq, std::memory_order_release);
                }
                // Acquire all peers' publication for this sequence.
                for (int peer = 0; peer < kTp; ++peer) {
                    while (inbox[static_cast<size_t>(r)][static_cast<size_t>(peer)].seq.load(std::memory_order_acquire) < seq) {
                        std::this_thread::yield();
                    }
                }
                std::array<const uint16_t*, kTp> bptrs{};
                for (int k = 0; k < kTp; ++k) bptrs[static_cast<size_t>(k)] = staged[static_cast<size_t>(k)][ph].data();
                if (!reduce_bf16_chunked_cpu(bptrs.data(), nullptr, outputs[static_cast<size_t>(r)].data(), kTp, kCount, plan)) {
                    bad_ranks.fetch_add(1, std::memory_order_relaxed);
                    return;
                }
            }
            if (!own.canaries_intact()) bad_ranks.fetch_add(1, std::memory_order_relaxed);
        });
    }
    for (auto& t : threads) t.join();

    check(bad_ranks.load(std::memory_order_acquire) == 0, "TSan 4-rank concurrent double-buffered mailbox zero errors");
    // All 4 ranks must end with bit-identical output on the final iteration.
    bool all_equal = true;
    for (int r = 1; r < kTp; ++r) {
        for (size_t i = 0; i < kCount; ++i) {
            if (std::bit_cast<uint32_t>(outputs[static_cast<size_t>(r)].data()[i]) !=
                std::bit_cast<uint32_t>(outputs[0].data()[i])) {
                all_equal = false;
                break;
            }
        }
    }
    check(all_equal, "all 4 ranks produce bit-identical output under concurrent double-buffered exchange");
    for (int r = 0; r < kTp; ++r) {
        check(staged[static_cast<size_t>(r)][0].canaries_intact() &&
                  staged[static_cast<size_t>(r)][1].canaries_intact() &&
                  outputs[static_cast<size_t>(r)].canaries_intact(),
              "TSan mailbox guard canaries intact");
    }
}

#ifdef B70_TP589_SYCL_GPU
// Real SYCL GPU kernels for all 6 ABBA arms (compiles with icpx -fsycl for TurinD8 B70 ABBA).
// Uses true multi-rank peer visibility when >= 2 physical GPUs exist:
//   - Distinct queues on distinct physical GPUs sharing one sycl::context
//   - Host-USM double-buffered shared mailbox + staging buffers (both BF16 & FP32)
//   - Sequence-varying poisoned payload on EVERY iteration and BOTH buffer phases
//   - Concurrent remote peer consumer doing system-scope acquire WITHOUT host-wide wait
//     (bounded spin timeout) and verifying exact peer-read bytes on every iteration!
template <size_t WG, size_t EPI, bool MinFence>
struct Tp589PeerPublishKernel {
    const float* src;
    uint16_t* packed_bf16;
    float* packed_f32;
    uint32_t* arrivals;
    uint32_t* flag;
    size_t count;
    uint32_t seq;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>
        };
    }

    void operator()(sycl::nd_item<1> it) const {
        const size_t gid = it.get_global_linear_id();
        const size_t stride = it.get_global_range(0);
        for (size_t base = gid * EPI; base < count; base += stride * EPI) {
            const size_t end = base + EPI < count ? base + EPI : count;
            for (size_t idx = base; idx < end; ++idx) {
                const float v = src[idx];
                packed_f32[idx] = v;
                packed_bf16[idx] = f32_bits_to_bf16_rne(sycl::bit_cast<uint32_t>(v));
            }
        }
        const uint32_t groups = static_cast<uint32_t>(it.get_group_range(0));
        if constexpr (!MinFence) {
            // Baseline: every WG executes a system-scope group barrier + final leader emits 2 system fences.
            sycl::group_barrier(it.get_group(), sycl::memory_scope::system);
            if (it.get_local_linear_id() != 0u) return;
            if (groups > 1u) {
                sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                 sycl::access::address_space::global_space> arr(*arrivals);
                if (arr.fetch_add(1u, sycl::memory_order::acq_rel) + 1u != groups) return;
                arr.store(0u, sycl::memory_order::relaxed);
            }
            sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);
            sycl::atomic_ref<uint32_t, sycl::memory_order::acq_rel, sycl::memory_scope::system,
                             sycl::access::address_space::global_space>(*flag).store(seq, sycl::memory_order::release);
            sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);
        } else {
            // Minimized: single WG uses work_group barrier (0 device atomics); multi-WG uses device barrier +
            // device arrival counter; ONLY the single publisher issues ONE system release fence + release store.
            if (groups == 1u) {
                sycl::group_barrier(it.get_group(), sycl::memory_scope::work_group);
                if (it.get_local_linear_id() != 0u) return;
            } else {
                sycl::group_barrier(it.get_group(), sycl::memory_scope::device);
                if (it.get_local_linear_id() != 0u) return;
                sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                 sycl::access::address_space::global_space> arr(*arrivals);
                if (arr.fetch_add(1u, sycl::memory_order::acq_rel) + 1u != groups) return;
                arr.store(0u, sycl::memory_order::relaxed);
            }
            sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);
            sycl::atomic_ref<uint32_t, sycl::memory_order::acq_rel, sycl::memory_scope::system,
                             sycl::access::address_space::global_space>(*flag).store(seq, sycl::memory_order::release);
        }
    }
};

// Remote peer consumer kernel executed concurrently on a distinct physical GPU (no host-wide wait between
// publisher and consumer!). Uses host-USM cross-GPU staging (sycl::malloc_host — distinct from
// tp_allreduce.hpp L1338-1402 rank-local device mailbox + peer allocation) and performs bounded-timeout
// system-scope acquire (18M spin watchdog matching tp_allreduce.hpp).
struct Tp589PeerConsumeKernel {
    const uint16_t* peer_bf16;
    const float* peer_f32;
    const uint32_t* peer_flag;
    uint16_t* out_bf16;
    float* out_f32;
    uint32_t* timeout_out;
    size_t count;
    uint32_t expected_seq;
    uint64_t max_spins;

    void operator()(sycl::nd_item<1> it) const {
        // Single WG peer consumer: lane 0 spins on system-scope acquire flag with bounded timeout,
        // broadcasts ready/timeout via work_group barrier, then all lanes read peer payload.
        uint32_t timed_out = 0u;
        if (it.get_local_linear_id() == 0u) {
            sycl::atomic_ref<uint32_t, sycl::memory_order::acq_rel, sycl::memory_scope::system,
                             sycl::access::address_space::global_space>
                fl(*const_cast<uint32_t*>(peer_flag));
            uint64_t spins = 0u;
            while (fl.load(sycl::memory_order::acquire) < expected_seq) {
                if (++spins >= max_spins) {
                    timed_out = 1u;
                    break;
                }
            }
            sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::system);
            *timeout_out = timed_out;
        }
        sycl::group_barrier(it.get_group(), sycl::memory_scope::work_group);
        if (*timeout_out != 0u) return;
        const size_t lid = it.get_local_linear_id();
        const size_t lsz = it.get_local_range(0);
        for (size_t i = lid; i < count; i += lsz) {
            out_bf16[i] = peer_bf16[i];
            out_f32[i] = peer_f32[i];
        }
    }
};

std::string device_physical_id(const sycl::device& d) {
    if (d.has(sycl::aspect::ext_intel_pci_address)) {
        try {
            return "bdf=" + d.get_info<sycl::ext::intel::info::device::pci_address>();
        } catch (...) {}
    }
    if (d.has(sycl::aspect::ext_intel_device_info_uuid)) {
        try {
            const auto uuid = d.get_info<sycl::ext::intel::info::device::uuid>();
            char hex[33]{};
            for (size_t i = 0; i < 16u; ++i) {
                std::snprintf(hex + 2u * i, 3u, "%02x", static_cast<unsigned>(uuid[i]));
            }
            return std::string("uuid=") + hex;
        } catch (...) {}
    }
    return "name=" + d.get_info<sycl::info::device::name>();
}

void run_sycl_gpu_abba() {
    auto gpus = sycl::device::get_devices(sycl::info::device_type::gpu);
    check(!gpus.empty(), "SYCL GPU mode requires at least 1 GPU device");
    if (gpus.empty()) return;

    // Select two GPUs with STRICTLY DISTINCT physical PCI BDF / UUID (never silently pair duplicate backends!).
    sycl::device dev0 = gpus[0];
    const std::string id0 = device_physical_id(dev0);
    sycl::device dev1 = gpus[0];
    std::string id1 = id0;
    bool multi_gpu = false;
    for (size_t i = 1u; i < gpus.size(); ++i) {
        const std::string idi = device_physical_id(gpus[i]);
        if (idi != id0) {
            dev1 = gpus[i];
            id1 = idi;
            multi_gpu = true;
            break;
        }
    }

    std::vector<sycl::device> ctx_devs = multi_gpu ? std::vector<sycl::device>{dev0, dev1}
                                                   : std::vector<sycl::device>{dev0};
    sycl::context shared_ctx(ctx_devs);
    sycl::queue q_pub(shared_ctx, dev0, sycl::property::queue::in_order{});
    sycl::queue q_con(shared_ctx, multi_gpu ? dev1 : dev0, sycl::property::queue::in_order{});

    if (multi_gpu) {
        std::printf("[GPU MULTI-RANK PEER VISIBILITY (HOST-USM CROSS-GPU STAGING)] "
                    "pub=%s (%s) | con=%s (%s)\n"
                    "  note: uses sycl::malloc_host cross-GPU staging (distinct from tp_allreduce.hpp L1338-1402 "
                    "rank-local device mailbox + peer allocation)\n",
                    dev0.get_info<sycl::info::device::name>().c_str(), id0.c_str(),
                    dev1.get_info<sycl::info::device::name>().c_str(), id1.c_str());
    } else {
        std::printf("[GPU SINGLE-DEVICE FALLBACK] <2 distinct physical GPUs detected (%s, %s) — publisher-only timing; "
                    "DOES NOT verify cross-GPU PCIe peer visibility!\n",
                    dev0.get_info<sycl::info::device::name>().c_str(), id0.c_str());
    }

    // Production shapes (incl. Muse M=8 53248, 65536 cutoff, 65537 above cutoff, Muse M=16 106496 + gather cap=32).
    struct GpuShape {
        size_t count;
        ExchangeKind kind;
    };
    const std::vector<GpuShape> shapes = {
        {2048u,   ExchangeKind::P2pAllReduceSeparate},
        {5120u,   ExchangeKind::P2pAllReduceSeparate},
        {6656u,   ExchangeKind::P2pRowGatherUncapped},
        {6659u,   ExchangeKind::P2pAllReduceSeparate},
        {16384u,  ExchangeKind::P2pAllReduceSeparate},
        {26624u,  ExchangeKind::P2pRowGatherUncapped},
        {53248u,  ExchangeKind::P2pRowGatherUncapped},
        {65536u,  ExchangeKind::P2pAllReduceSeparate},
        {65537u,  ExchangeKind::P2pRowGatherUncapped},
        {106496u, ExchangeKind::P2pRowGatherUncapped},
    };
    constexpr size_t kGuard = 16u;
    constexpr int kIters = 16; // Verified on EVERY iteration & BOTH phases (no identical-payload reuse!)
    constexpr uint64_t kMaxSpins = 18000000ull; // Production-safe 18M spin watchdog (matching tp_allreduce.hpp)

    for (const auto& sc : shapes) {
        const size_t count = sc.count;
        const ExchangeKind kind = sc.kind;
        // Double-buffered host-USM cross-GPU staging + mailbox (explicitly distinct from device-local P2P mailbox).
        float* h_src_bufs[2] = {
            sycl::malloc_host<float>(count, shared_ctx),
            sycl::malloc_host<float>(count, shared_ctx),
        };
        uint16_t* h_bf16_raw[2] = {
            sycl::malloc_host<uint16_t>(count + 2u * kGuard, shared_ctx),
            sycl::malloc_host<uint16_t>(count + 2u * kGuard, shared_ctx),
        };
        float* h_f32_raw[2] = {
            sycl::malloc_host<float>(count + 2u * kGuard, shared_ctx),
            sycl::malloc_host<float>(count + 2u * kGuard, shared_ctx),
        };
        uint32_t* h_flags = sycl::malloc_host<uint32_t>(32u, shared_ctx); // cache-line-separated mailbox flags
        uint32_t* d_arr = sycl::malloc_device<uint32_t>(1u, q_pub);
        uint16_t* h_con_bf16 = sycl::malloc_host<uint16_t>(count, shared_ctx);
        float* h_con_f32 = sycl::malloc_host<float>(count, shared_ctx);
        uint32_t* h_timeout = sycl::malloc_host<uint32_t>(1u, shared_ctx);

        q_pub.memset(d_arr, 0, sizeof(uint32_t)).wait_and_throw();
        std::memset(h_flags, 0, 32u * sizeof(uint32_t));

        std::array<double, 6> us_sum{};
        uint32_t seq = 0u;
        for (int arm_id : kAbbaOrder) {
            const ArmSpec& arm = kArms[static_cast<size_t>(arm_id)];
            const auto plan = plan_chunk_publisher(2, count, arm.geom, arm.fence_mode, PolicyConfig{}, kind);
            const bool use_minfence_kernel = plan.minfence_applied;
            double arm_us_accum = 0.0;
            bool arm_ok = true;

            for (int iter = 0; iter < kIters; ++iter) {
                ++seq;
                const uint32_t ph = static_cast<uint32_t>(iter & 1);
                uint16_t* packed_bf16 = h_bf16_raw[ph] + kGuard;
                float* packed_f32 = h_f32_raw[ph] + kGuard;
                uint32_t* flag_ptr = h_flags + (ph * 16u);

                // Populate sequence-varying source payload AND pre-poison shared staging & consumer buffers!
                for (size_t i = 0; i < count; ++i) {
                    const float v = deterministic_val(static_cast<int>(seq & 7u), i + static_cast<size_t>(seq) * 13u);
                    h_src_bufs[ph][i] = v;
                    packed_bf16[i] = static_cast<uint16_t>(0xA500u ^ ((seq + i) & 0xFFu));
                    packed_f32[i] = -9999.25f - static_cast<float>(seq & 31u);
                    h_con_bf16[i] = 0x5A5Au;
                    h_con_f32[i] = -7777.5f;
                }
                for (size_t i = 0; i < kGuard; ++i) {
                    const uint16_t gf = static_cast<uint16_t>(0xBEEFu ^ i);
                    const uint16_t gb = static_cast<uint16_t>(0xBABEu ^ i);
                    h_bf16_raw[ph][i] = gf;
                    h_bf16_raw[ph][kGuard + count + i] = gb;
                    h_f32_raw[ph][i] = static_cast<float>(0x1000u + i);
                    h_f32_raw[ph][kGuard + count + i] = static_cast<float>(0x2000u + i);
                }
                *h_timeout = 0u;

                const sycl::nd_range<1> pub_nr(plan.global_items, plan.wg_size);
                const auto t0 = std::chrono::steady_clock::now();

                // Launch publisher on GPU 0 (uses plan.minfence_applied so >65536 runs baseline cleanly!).
                if (arm.geom == PublisherGeom::Wg256x4 && !use_minfence_kernel)
                    q_pub.parallel_for(pub_nr, Tp589PeerPublishKernel<256, 4, false>{
                        h_src_bufs[ph], packed_bf16, packed_f32, d_arr, flag_ptr, count, seq});
                else if (arm.geom == PublisherGeom::Wg128x8 && !use_minfence_kernel)
                    q_pub.parallel_for(pub_nr, Tp589PeerPublishKernel<128, 8, false>{
                        h_src_bufs[ph], packed_bf16, packed_f32, d_arr, flag_ptr, count, seq});
                else if (arm.geom == PublisherGeom::Wg64x16 && !use_minfence_kernel)
                    q_pub.parallel_for(pub_nr, Tp589PeerPublishKernel<64, 16, false>{
                        h_src_bufs[ph], packed_bf16, packed_f32, d_arr, flag_ptr, count, seq});
                else if (arm.geom == PublisherGeom::Wg256x4 && use_minfence_kernel)
                    q_pub.parallel_for(pub_nr, Tp589PeerPublishKernel<256, 4, true>{
                        h_src_bufs[ph], packed_bf16, packed_f32, d_arr, flag_ptr, count, seq});
                else if (arm.geom == PublisherGeom::Wg128x8 && use_minfence_kernel)
                    q_pub.parallel_for(pub_nr, Tp589PeerPublishKernel<128, 8, true>{
                        h_src_bufs[ph], packed_bf16, packed_f32, d_arr, flag_ptr, count, seq});
                else
                    q_pub.parallel_for(pub_nr, Tp589PeerPublishKernel<64, 16, true>{
                        h_src_bufs[ph], packed_bf16, packed_f32, d_arr, flag_ptr, count, seq});

                // Launch remote peer consumer on GPU 1 WITHOUT host-wide wait between publisher and consumer!
                q_con.parallel_for(
                    sycl::nd_range<1>(256u, 256u),
                    Tp589PeerConsumeKernel{
                        packed_bf16, packed_f32, flag_ptr, h_con_bf16, h_con_f32,
                        h_timeout, count, seq, kMaxSpins});

                q_con.wait_and_throw();
                q_pub.wait_and_throw();
                const auto t1 = std::chrono::steady_clock::now();
                arm_us_accum += std::chrono::duration<double, std::micro>(t1 - t0).count();

                // Verify exact peer-read FP32 + BF16 bytes, zero timeout, and intact guard canaries on EVERY iteration!
                if (*h_timeout != 0u || *flag_ptr != seq) arm_ok = false;
                for (size_t i = 0; i < count && arm_ok; ++i) {
                    const float ref_f = h_src_bufs[ph][i];
                    const uint16_t ref_b = f32_to_bf16_rne(ref_f);
                    if (h_con_bf16[i] != ref_b ||
                        std::bit_cast<uint32_t>(h_con_f32[i]) != std::bit_cast<uint32_t>(ref_f)) {
                        arm_ok = false;
                    }
                }
                for (size_t i = 0; i < kGuard && arm_ok; ++i) {
                    if (h_bf16_raw[ph][i] != static_cast<uint16_t>(0xBEEFu ^ i) ||
                        h_bf16_raw[ph][kGuard + count + i] != static_cast<uint16_t>(0xBABEu ^ i) ||
                        h_f32_raw[ph][i] != static_cast<float>(0x1000u + i) ||
                        h_f32_raw[ph][kGuard + count + i] != static_cast<float>(0x2000u + i)) {
                        arm_ok = false;
                    }
                }
            }

            us_sum[static_cast<size_t>(arm_id)] += 0.5 * (arm_us_accum / static_cast<double>(kIters));
            check(arm_ok, multi_gpu
                              ? "GPU multi-rank peer visibility 0-ULP FP32+BF16 across every seq & phase"
                              : "GPU single-device fallback 0-ULP FP32+BF16 across every seq & phase");
        }

        std::printf("[GPU %s ABBA count=%6zu kind=%s] 256x4_base=%.2fus 128x8_base=%.2fus 64x16_base=%.2fus | "
                    "256x4_min=%.2fus 128x8_min=%.2fus 64x16_min=%.2fus\n",
                    multi_gpu ? "PEER" : "1GPU",
                    count,
                    kind == ExchangeKind::P2pRowGatherUncapped ? "gather32" : "ar16",
                    us_sum[0], us_sum[1], us_sum[2], us_sum[3], us_sum[4], us_sum[5]);

        for (int ph = 0; ph < 2; ++ph) {
            sycl::free(h_src_bufs[ph], shared_ctx);
            sycl::free(h_bf16_raw[ph], shared_ctx);
            sycl::free(h_f32_raw[ph], shared_ctx);
        }
        sycl::free(h_flags, shared_ctx);
        sycl::free(d_arr, q_pub);
        sycl::free(h_con_bf16, shared_ctx);
        sycl::free(h_con_f32, shared_ctx);
        sycl::free(h_timeout, shared_ctx);
    }
}
#endif

} // namespace

int main() {
    test_default_off_policy_and_env();
    test_fence_accounting_matrix();
    test_six_arm_abba_parity_and_tails();
    test_nan_inf_and_fail_closed();
    test_concurrent_mailbox_tsan();

#ifdef B70_TP589_SYCL_GPU
    run_sycl_gpu_abba();
    const char* mode = "SYCL_GPU";
#else
    const char* mode = "CPU";
#endif

    const int checks = g_checks.load(std::memory_order_acquire);
    const int failures = g_failures.load(std::memory_order_acquire);
    if (failures == 0) {
        std::printf("TP_SMALL_EXCHANGE_589 PASS mode=%s checks=%d failures=0\n", mode, checks);
        return 0;
    }
    std::fprintf(stderr, "TP_SMALL_EXCHANGE_589 FAIL mode=%s checks=%d failures=%d\n", mode, checks, failures);
    return 1;
}
