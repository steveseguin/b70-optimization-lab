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
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <string>
#include <string_view>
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

// Strict structured physical GPU identity model and comparator (shared by CPU unit tests and SYCL GPU runtime).
// Two devices are proven to be distinct physical GPUs ONLY IF:
//   1. BOTH expose canonical non-empty PCI BDFs (`dddd:bb:dd.f`) AND their canonical BDFs differ; OR
//   2. BOTH share the SAME non-empty platform/backend AND BOTH expose valid non-zero canonical UUIDs
//      AND their canonical UUIDs differ.
// Mixed-kind comparisons (`bdf:` vs `uuid:`, `bdf:` vs `name=`, `uuid:` vs `name=`), cross-backend UUID
// comparisons (e.g., Level Zero vs OpenCL on the same physical card), all-zero UUIDs, and `name=`-only
// identities are strictly rejected as UNQUALIFIED (distinct = false -> single-device fallback).
struct DevicePhysicalIdentity {
    enum class Kind { Unknown, PciBdf, DeviceUuid };
    Kind kind = Kind::Unknown;
    std::string value;
    std::string platform_backend;
};

std::string_view trim_ascii(std::string_view s) noexcept {
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) s.remove_prefix(1u);
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.remove_suffix(1u);
    return s;
}

std::string canonicalize_backend(std::string_view raw) {
    const std::string_view trimmed = trim_ascii(raw);
    std::string out;
    out.reserve(trimmed.size());
    for (char c : trimmed) {
        out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    }
    return out;
}

bool parse_hex_field(std::string_view s, size_t min_len, size_t max_len, uint32_t& out) noexcept {
    if (s.size() < min_len || s.size() > max_len) return false;
    uint32_t acc = 0u;
    for (char c : s) {
        uint32_t d = 0u;
        if (c >= '0' && c <= '9') d = static_cast<uint32_t>(c - '0');
        else if (c >= 'a' && c <= 'f') d = static_cast<uint32_t>(10 + (c - 'a'));
        else if (c >= 'A' && c <= 'F') d = static_cast<uint32_t>(10 + (c - 'A'));
        else return false;
        acc = (acc << 4u) | d;
    }
    out = acc;
    return true;
}

std::string canonicalize_pci_bdf(std::string_view raw) {
    const std::string_view s = trim_ascii(raw);
    if (s.empty()) return {};

    // Accept canonical "DDDD:BB:DD.F" or short "BB:DD.F" (implicit domain 0000).
    const size_t dot = s.find('.');
    if (dot == std::string_view::npos || s.find('.', dot + 1u) != std::string_view::npos) return {};
    const std::string_view func_str = s.substr(dot + 1u);
    const std::string_view prefix = s.substr(0u, dot);

    const size_t c1 = prefix.find(':');
    if (c1 == std::string_view::npos) return {};
    const size_t c2 = prefix.find(':', c1 + 1u);
    if (c2 != std::string_view::npos && prefix.find(':', c2 + 1u) != std::string_view::npos) return {};

    uint32_t domain = 0u;
    uint32_t bus = 0u;
    uint32_t dev = 0u;
    uint32_t func = 0u;
    if (c2 != std::string_view::npos) {
        if (!parse_hex_field(prefix.substr(0u, c1), 1u, 4u, domain)) return {};
        if (!parse_hex_field(prefix.substr(c1 + 1u, c2 - c1 - 1u), 1u, 2u, bus)) return {};
        if (!parse_hex_field(prefix.substr(c2 + 1u), 1u, 2u, dev)) return {};
    } else {
        if (!parse_hex_field(prefix.substr(0u, c1), 1u, 2u, bus)) return {};
        if (!parse_hex_field(prefix.substr(c1 + 1u), 1u, 2u, dev)) return {};
    }
    if (!parse_hex_field(func_str, 1u, 1u, func)) return {};
    if (dev > 0x1Fu || func > 0x7u) return {};

    char buf[16]{};
    std::snprintf(buf, sizeof(buf), "%04x:%02x:%02x.%1x", domain, bus, dev, func);
    return std::string(buf);
}

std::string canonicalize_device_uuid(std::string_view raw) {
    const std::string_view s = trim_ascii(raw);
    if (s.size() != 32u && s.size() != 36u) return {};
    const bool hyphenated = (s.size() == 36u);
    std::string out;
    out.reserve(32u);
    bool any_nonzero = false;
    for (size_t i = 0; i < s.size(); ++i) {
        const char c = s[i];
        if (hyphenated && (i == 8u || i == 13u || i == 18u || i == 23u)) {
            if (c != '-') return {};
            continue;
        }
        char lc = c;
        if (c >= 'A' && c <= 'F') lc = static_cast<char>(c - 'A' + 'a');
        else if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return {};
        if (lc != '0') any_nonzero = true;
        out.push_back(lc);
    }
    if (out.size() != 32u || !any_nonzero) return {};
    return out;
}

DevicePhysicalIdentity make_pci_bdf_identity(std::string_view raw_bdf, std::string_view backend = "") {
    DevicePhysicalIdentity id{};
    id.platform_backend = canonicalize_backend(backend);
    std::string canon = canonicalize_pci_bdf(raw_bdf);
    if (!canon.empty()) {
        id.kind = DevicePhysicalIdentity::Kind::PciBdf;
        id.value = std::move(canon);
    }
    return id;
}

DevicePhysicalIdentity make_uuid_identity(std::string_view raw_uuid, std::string_view backend) {
    DevicePhysicalIdentity id{};
    id.platform_backend = canonicalize_backend(backend);
    std::string canon = canonicalize_device_uuid(raw_uuid);
    if (!canon.empty()) {
        id.kind = DevicePhysicalIdentity::Kind::DeviceUuid;
        id.value = std::move(canon);
    }
    return id;
}

DevicePhysicalIdentity make_uuid_identity_bytes(const std::array<unsigned char, 16>& uuid,
                                                std::string_view backend) {
    char hex[33]{};
    for (size_t i = 0; i < 16u; ++i) {
        std::snprintf(hex + 2u * i, 3u, "%02x", static_cast<unsigned>(uuid[i]));
    }
    return make_uuid_identity(std::string_view(hex, 32u), backend);
}

bool starts_with_ci(std::string_view s, std::string_view prefix) noexcept {
    if (s.size() < prefix.size()) return false;
    for (size_t i = 0; i < prefix.size(); ++i) {
        if (std::tolower(static_cast<unsigned char>(s[i])) !=
            std::tolower(static_cast<unsigned char>(prefix[i]))) {
            return false;
        }
    }
    return true;
}

DevicePhysicalIdentity parse_physical_identity(std::string_view tagged, std::string_view backend = "") {
    const std::string_view s = trim_ascii(tagged);
    if (starts_with_ci(s, "bdf:") || starts_with_ci(s, "bdf=")) {
        return make_pci_bdf_identity(s.substr(4u), backend);
    }
    if (starts_with_ci(s, "uuid:") || starts_with_ci(s, "uuid=")) {
        return make_uuid_identity(s.substr(5u), backend);
    }
    // `name=...` or any other non-physical identifier is strictly unqualified (`Kind::Unknown`).
    DevicePhysicalIdentity id{};
    id.platform_backend = canonicalize_backend(backend);
    return id;
}

std::string format_physical_identity(const DevicePhysicalIdentity& id) {
    std::string out;
    if (id.kind == DevicePhysicalIdentity::Kind::PciBdf) {
        out = "bdf:" + id.value;
    } else if (id.kind == DevicePhysicalIdentity::Kind::DeviceUuid) {
        out = "uuid:" + id.value;
    } else {
        out = "unknown";
    }
    if (!id.platform_backend.empty()) {
        out += " [backend=" + id.platform_backend + "]";
    }
    return out;
}

bool are_proven_distinct_physical_gpus(const DevicePhysicalIdentity& a,
                                       const DevicePhysicalIdentity& b) {
    if (a.kind == DevicePhysicalIdentity::Kind::PciBdf &&
        b.kind == DevicePhysicalIdentity::Kind::PciBdf) {
        const std::string ca = canonicalize_pci_bdf(a.value);
        const std::string cb = canonicalize_pci_bdf(b.value);
        return !ca.empty() && !cb.empty() && ca != cb;
    }
    if (a.kind == DevicePhysicalIdentity::Kind::DeviceUuid &&
        b.kind == DevicePhysicalIdentity::Kind::DeviceUuid) {
        const std::string ba = canonicalize_backend(a.platform_backend);
        const std::string bb = canonicalize_backend(b.platform_backend);
        if (ba.empty() || ba != bb) return false;
        const std::string ua = canonicalize_device_uuid(a.value);
        const std::string ub = canonicalize_device_uuid(b.value);
        return !ua.empty() && !ub.empty() && ua != ub;
    }
    return false;
}

bool select_distinct_gpu_pair(const std::vector<DevicePhysicalIdentity>& ids,
                              size_t& out_a,
                              size_t& out_b,
                              bool require_same_backend = true) {
    for (size_t i = 0; i < ids.size(); ++i) {
        const std::string bi = canonicalize_backend(ids[i].platform_backend);
        for (size_t j = i + 1u; j < ids.size(); ++j) {
            if (require_same_backend) {
                const std::string bj = canonicalize_backend(ids[j].platform_backend);
                if (bi.empty() || bi != bj) continue;
            }
            if (are_proven_distinct_physical_gpus(ids[i], ids[j])) {
                out_a = i;
                out_b = j;
                return true;
            }
        }
    }
    return false;
}

void test_device_physical_identity_comparator() {
    // 1. Distinct canonical BDFs -> distinct=true (case & short/full canonicalization)
    const auto bdf_a = make_pci_bdf_identity("0000:03:00.0", "level_zero");
    const auto bdf_b = make_pci_bdf_identity("0000:04:00.0", "level_zero");
    const auto bdf_a_upper = make_pci_bdf_identity("0000:0A:00.0", "level_zero");
    const auto bdf_b_lower = make_pci_bdf_identity("0000:0b:00.0", "level_zero");
    const auto bdf_a_short = make_pci_bdf_identity("03:00.0", "opencl");
    check(bdf_a.kind == DevicePhysicalIdentity::Kind::PciBdf && bdf_a.value == "0000:03:00.0",
          "canonicalize full PCI BDF");
    check(bdf_a_short.kind == DevicePhysicalIdentity::Kind::PciBdf && bdf_a_short.value == "0000:03:00.0",
          "canonicalize short PCI BDF");
    check(are_proven_distinct_physical_gpus(bdf_a, bdf_b), "distinct canonical BDFs -> distinct=true");
    check(are_proven_distinct_physical_gpus(bdf_a_upper, bdf_b_lower),
          "distinct canonical BDFs (mixed hex case) -> distinct=true");
    check(are_proven_distinct_physical_gpus(parse_physical_identity("bdf:0000:03:00.0", "level_zero"),
                                            parse_physical_identity("bdf:0000:81:00.0", "level_zero")),
          "parsed distinct bdf: identities -> distinct=true");

    // 2. Identical canonical BDFs -> distinct=false (including case/short-form/cross-backend aliases)
    check(!are_proven_distinct_physical_gpus(bdf_a, bdf_a), "identical canonical BDFs -> distinct=false");
    check(!are_proven_distinct_physical_gpus(bdf_a_upper, make_pci_bdf_identity("0000:0a:00.0", "level_zero")),
          "identical canonical BDFs (uppercase vs lowercase) -> distinct=false");
    check(!are_proven_distinct_physical_gpus(bdf_a, bdf_a_short),
          "identical canonical BDFs (full vs short / cross-backend same card) -> distinct=false");

    // 3. Same backend + distinct non-zero UUIDs -> distinct=true
    const auto uuid_lz_1 = make_uuid_identity("01020304-0506-0708-090a-0b0c0d0e0f10", "level_zero");
    const auto uuid_lz_2 = make_uuid_identity("0102030405060708090a0b0c0d0e0f11", "LEVEL_ZERO");
    check(uuid_lz_1.kind == DevicePhysicalIdentity::Kind::DeviceUuid &&
              uuid_lz_1.value == "0102030405060708090a0b0c0d0e0f10",
          "canonicalize hyphenated UUID");
    check(are_proven_distinct_physical_gpus(uuid_lz_1, uuid_lz_2),
          "same backend + distinct non-zero UUIDs -> distinct=true");
    const std::array<unsigned char, 16> raw_bytes_1 = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
    const std::array<unsigned char, 16> raw_bytes_2 = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 17};
    check(are_proven_distinct_physical_gpus(make_uuid_identity_bytes(raw_bytes_1, "level_zero"),
                                            make_uuid_identity_bytes(raw_bytes_2, "level_zero")),
          "same backend + distinct byte-array UUIDs -> distinct=true");

    // 4. Same backend + identical UUIDs -> distinct=false
    const auto uuid_lz_1_compact = make_uuid_identity("0102030405060708090A0B0C0D0E0F10", "level_zero");
    check(!are_proven_distinct_physical_gpus(uuid_lz_1, uuid_lz_1_compact),
          "same backend + identical UUIDs (hyphenated vs compact/case) -> distinct=false");

    // 5. All-zero UUID -> distinct=false (via builder, bytes, parser, and raw struct)
    const auto uuid_zero_built = make_uuid_identity("00000000-0000-0000-0000-000000000000", "level_zero");
    const std::array<unsigned char, 16> zero_bytes{};
    const auto uuid_zero_bytes = make_uuid_identity_bytes(zero_bytes, "level_zero");
    const DevicePhysicalIdentity uuid_zero_raw{
        DevicePhysicalIdentity::Kind::DeviceUuid, "00000000000000000000000000000000", "level_zero"};
    check(uuid_zero_built.kind == DevicePhysicalIdentity::Kind::Unknown &&
              uuid_zero_bytes.kind == DevicePhysicalIdentity::Kind::Unknown,
          "all-zero UUID builder produces Unknown");
    check(!are_proven_distinct_physical_gpus(uuid_zero_built, uuid_lz_1),
          "all-zero UUID (builder) vs valid UUID -> distinct=false");
    check(!are_proven_distinct_physical_gpus(uuid_zero_raw, uuid_lz_1),
          "all-zero UUID (raw struct) vs valid UUID -> distinct=false");
    check(!are_proven_distinct_physical_gpus(uuid_zero_raw, uuid_zero_raw),
          "all-zero UUID vs all-zero UUID -> distinct=false");

    // 6. Different backends + different UUIDs -> distinct=false (cannot prove distinct physical card across backends!)
    const auto uuid_ocl_2 = make_uuid_identity("abcdef0123456789abcdef0123456789", "opencl");
    const auto uuid_no_backend_1 = make_uuid_identity("11111111111111111111111111111111", "");
    const auto uuid_no_backend_2 = make_uuid_identity("22222222222222222222222222222222", "");
    check(!are_proven_distinct_physical_gpus(uuid_lz_1, uuid_ocl_2),
          "different backends (level_zero vs opencl) + different UUIDs -> distinct=false");
    check(!are_proven_distinct_physical_gpus(uuid_no_backend_1, uuid_no_backend_2),
          "empty backend + different UUIDs -> distinct=false");

    // 7. Mixed bdf: vs uuid: -> distinct=false (both orders, even on the same backend!)
    check(!are_proven_distinct_physical_gpus(bdf_a, uuid_lz_1),
          "mixed bdf: vs uuid: (same backend) -> distinct=false");
    check(!are_proven_distinct_physical_gpus(uuid_lz_1, bdf_a),
          "mixed uuid: vs bdf: (same backend) -> distinct=false");
    check(!are_proven_distinct_physical_gpus(parse_physical_identity("bdf:0000:03:00.0", "level_zero"),
                                             parse_physical_identity("uuid:0102030405060708090a0b0c0d0e0f10", "level_zero")),
          "parsed mixed bdf: vs uuid: -> distinct=false");

    // 8. name= vs name=, bdf: vs name=, uuid: vs name=, and malformed identities -> distinct=false
    const auto name_a = parse_physical_identity("name=Intel Arc Pro B70 #0", "level_zero");
    const auto name_b = parse_physical_identity("name=Intel Arc Pro B70 #1", "level_zero");
    check(name_a.kind == DevicePhysicalIdentity::Kind::Unknown &&
              name_b.kind == DevicePhysicalIdentity::Kind::Unknown,
          "name=-only identity strictly classified as Unknown");
    check(!are_proven_distinct_physical_gpus(name_a, name_b), "name= vs name= -> distinct=false");
    check(!are_proven_distinct_physical_gpus(bdf_a, name_b), "bdf: vs name= -> distinct=false");
    check(!are_proven_distinct_physical_gpus(name_a, bdf_b), "name= vs bdf: -> distinct=false");
    check(!are_proven_distinct_physical_gpus(uuid_lz_1, name_b), "uuid: vs name= -> distinct=false");
    check(!are_proven_distinct_physical_gpus(make_pci_bdf_identity("0000:01:20.0", "level_zero"), bdf_b),
          "malformed PCI BDF (dev > 0x1f) -> distinct=false");
    check(!are_proven_distinct_physical_gpus(make_pci_bdf_identity("0000:01:00.8", "level_zero"), bdf_b),
          "malformed PCI BDF (func > 7) -> distinct=false");
    check(!are_proven_distinct_physical_gpus(make_uuid_identity("not-a-uuid", "level_zero"), uuid_lz_1),
          "malformed UUID -> distinct=false");

    // 9. Pair selection never pairs cross-backend duplicates or unqualified identities, and skips to valid pair.
    size_t idx0 = 99u, idx1 = 99u;
    check(!select_distinct_gpu_pair({uuid_lz_1, uuid_ocl_2}, idx0, idx1, true),
          "pair selector rejects cross-backend UUID pair");
    check(!select_distinct_gpu_pair({bdf_a, bdf_a_short}, idx0, idx1, false),
          "pair selector rejects same-BDF cross-backend duplicate");
    check(!select_distinct_gpu_pair({name_a, name_b, bdf_a, uuid_lz_1}, idx0, idx1, true),
          "pair selector rejects mixed name=/bdf:/uuid: with no comparable distinct pair");
    check(select_distinct_gpu_pair({name_a, bdf_a, bdf_b}, idx0, idx1, true) && idx0 == 1u && idx1 == 2u,
          "pair selector skips unqualified entry and selects comparable distinct BDF pair");

    // 10. Formatting preserves structured kind + backend without leaking name= tokens.
    check(format_physical_identity(bdf_a) == "bdf:0000:03:00.0 [backend=level_zero]",
          "format_physical_identity emits canonical bdf");
    check(format_physical_identity(uuid_lz_1) ==
              "uuid:0102030405060708090a0b0c0d0e0f10 [backend=level_zero]",
          "format_physical_identity emits canonical uuid");
    check(format_physical_identity(name_a) == "unknown [backend=level_zero]",
          "format_physical_identity emits unknown for name=-only identity");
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
// system-scope acquire.
// Watchdog caveat: kMaxSpins = 18,000,000 matches tp_allreduce.hpp's TpP2pGpuBarrier::poll_limit spin count
// constant, but 18,000,000 host-USM cross-GPU polls do NOT equate to an identical wall-time watchdog duration
// as rank-local device peer-mailbox polls in tp_allreduce.hpp (PCIe/host-USM poll latency per iteration
// differs from device-memory/P2P mailbox poll latency).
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

std::string sycl_platform_backend_key(const sycl::device& d) {
    std::string key;
    switch (d.get_backend()) {
        case sycl::backend::opencl:
            key = "opencl";
            break;
        case sycl::backend::ext_oneapi_level_zero:
            key = "level_zero";
            break;
        default:
            key = "backend_" + std::to_string(static_cast<int>(d.get_backend()));
            break;
    }
    try {
        key += "|";
        key += d.get_platform().get_info<sycl::info::platform::name>();
    } catch (...) {}
    return canonicalize_backend(key);
}

DevicePhysicalIdentity extract_device_physical_identity(const sycl::device& d) {
    const std::string backend = sycl_platform_backend_key(d);
    if (d.has(sycl::aspect::ext_intel_pci_address)) {
        try {
            auto id = make_pci_bdf_identity(
                d.get_info<sycl::ext::intel::info::device::pci_address>(), backend);
            if (id.kind == DevicePhysicalIdentity::Kind::PciBdf) return id;
        } catch (...) {}
    }
    if (d.has(sycl::aspect::ext_intel_device_info_uuid)) {
        try {
            const auto uuid = d.get_info<sycl::ext::intel::info::device::uuid>();
            std::array<unsigned char, 16> bytes{};
            for (size_t i = 0; i < 16u; ++i) bytes[i] = static_cast<unsigned char>(uuid[i]);
            auto id = make_uuid_identity_bytes(bytes, backend);
            if (id.kind == DevicePhysicalIdentity::Kind::DeviceUuid) return id;
        } catch (...) {}
    }
    // Never fabricate a `name=` identity for physical-distinctness proof!
    DevicePhysicalIdentity unknown{};
    unknown.platform_backend = backend;
    return unknown;
}

void run_sycl_gpu_abba() {
    auto gpus = sycl::device::get_devices(sycl::info::device_type::gpu);
    check(!gpus.empty(), "SYCL GPU mode requires at least 1 GPU device");
    if (gpus.empty()) return;

    std::vector<DevicePhysicalIdentity> gpu_ids;
    gpu_ids.reserve(gpus.size());
    for (const auto& d : gpus) {
        gpu_ids.push_back(extract_device_physical_identity(d));
    }

    // Select two GPUs on the same SYCL platform that are PROVEN physically distinct via comparable identities
    // (canonical PCI BDF != BDF, or same-backend non-zero UUID != UUID; NEVER mixed-kind or `name=` comparison!).
    size_t idx0 = 0u;
    size_t idx1 = 0u;
    bool multi_gpu = false;
    for (size_t i = 0; i < gpus.size() && !multi_gpu; ++i) {
        for (size_t j = i + 1u; j < gpus.size(); ++j) {
            if (gpus[i].get_platform() == gpus[j].get_platform() &&
                are_proven_distinct_physical_gpus(gpu_ids[i], gpu_ids[j])) {
                idx0 = i;
                idx1 = j;
                multi_gpu = true;
                break;
            }
        }
    }

    sycl::device dev0 = gpus[idx0];
    sycl::device dev1 = multi_gpu ? gpus[idx1] : gpus[idx0];
    const std::string id0 = format_physical_identity(gpu_ids[idx0]);
    const std::string id1 = format_physical_identity(gpu_ids[multi_gpu ? idx1 : idx0]);

    std::vector<sycl::device> ctx_devs = multi_gpu ? std::vector<sycl::device>{dev0, dev1}
                                                   : std::vector<sycl::device>{dev0};
    sycl::context shared_ctx(ctx_devs);
    sycl::queue q_pub(shared_ctx, dev0, sycl::property::queue::in_order{});
    sycl::queue q_con(shared_ctx, multi_gpu ? dev1 : dev0, sycl::property::queue::in_order{});

    if (multi_gpu) {
        std::printf("[GPU MULTI-RANK PEER VISIBILITY (HOST-USM CROSS-GPU STAGING)] "
                    "pub=%s (%s) | con=%s (%s)\n"
                    "  note: uses sycl::malloc_host cross-GPU staging (distinct from tp_allreduce.hpp L1338-1402 "
                    "rank-local device mailbox + peer allocation)\n"
                    "  watchdog caveat: kMaxSpins=18,000,000 matches tp_allreduce.hpp poll_limit count only; "
                    "host-USM PCIe poll latency differs from rank-local device peer-mailbox poll latency so "
                    "wall-time watchdog duration is NOT identical\n",
                    dev0.get_info<sycl::info::device::name>().c_str(), id0.c_str(),
                    dev1.get_info<sycl::info::device::name>().c_str(), id1.c_str());
    } else {
        std::printf("[GPU SINGLE-DEVICE FALLBACK] <2 proven-distinct comparable physical GPUs detected "
                    "(%s, %s; mixed bdf/uuid, cross-backend uuid, all-zero uuid, and name-only pairs rejected) "
                    "— publisher-only timing; DOES NOT verify cross-GPU PCIe peer visibility!\n",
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
    // Matches tp_allreduce.hpp's TpP2pGpuBarrier::poll_limit spin count constant (18,000,000), NOT an identical
    // wall-time watchdog duration: host-USM cross-GPU PCIe poll latency per iteration differs from rank-local
    // device peer-mailbox poll latency in tp_allreduce.hpp.
    constexpr uint64_t kMaxSpins = 18000000ull;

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
    test_device_physical_identity_comparator();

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
