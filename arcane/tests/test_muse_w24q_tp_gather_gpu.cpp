// Wave-24Q: Host + standalone Card 4,5 GPU test for uncapped GPU mailbox TpRowGather,
// 4-row pipelined uint4 FP32 gather, and BF16x8 activation wire.
#include "tp_row_gather.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

static int host_checks = 0;
#define HCHECK(ok) do { if (!(ok)) throw std::runtime_error("line " + std::to_string(__LINE__) + \
    " failed: " #ok); ++host_checks; } while (false)

static void rejects(auto fn, std::string_view needle) {
    try {
        fn();
    } catch (const std::invalid_argument& e) {
        HCHECK(std::string_view(e.what()).find(needle) != std::string_view::npos);
        return;
    }
    throw std::runtime_error("expected invalid_argument containing " + std::string(needle));
}

static void test_host() {
    using b70::TpColumnPlan;
    using b70::parse_muse_tp_bf16_mode;
    using b70::muse_tp_bf16_active;

    // Muse TP=2 and TP=4 column plans (all multiples of 8).
    TpColumnPlan q2(2, {2048, 2048, 0, 0});
    TpColumnPlan ff2(2, {9984, 9984, 0, 0});
    TpColumnPlan out2(2, {3328, 3328, 0, 0});
    TpColumnPlan q4(4, {1024, 1024, 1024, 1024});
    TpColumnPlan ff4(4, {5120, 5120, 4864, 4864});
    TpColumnPlan out4(4, {1664, 1664, 1664, 1664});
    for (const auto* p : {&q2, &ff2, &out2, &q4, &ff4, &out4}) {
        HCHECK(p->all_widths_mod8);
        HCHECK(p->total % 8 == 0);
    }

    // Odd-mod-4 width (not mod 8) disables BF16 wire automatically.
    TpColumnPlan mod4_only(2, {12, 8, 0, 0});
    HCHECK(!mod4_only.all_widths_mod8);

    // Alignment and non-overlap of bf16_offset_floats / phase_floats.
    for (size_t cap : {size_t(1), size_t(4), size_t(5), size_t(256 * 5120), size_t(256 * 9984), size_t(65537)}) {
        const size_t bf16_off = TpColumnPlan::bf16_offset_floats(cap);
        const size_t ph = TpColumnPlan::phase_floats(cap);
        HCHECK(bf16_off >= cap && bf16_off % 4 == 0);
        HCHECK(ph % 4 == 0);
        HCHECK((ph - bf16_off) * sizeof(float) >= ((cap + 1) / 2) * sizeof(uint16_t) * 2);
        // More directly: (ph - bf16_off) floats == 2 * (ph - bf16_off) uint16_t slots >= cap.
        HCHECK((ph - bf16_off) * 2 >= cap);
    }

    // B70_MUSE_TP_BF16 policy parsing & Lossless safety invariant.
    for (const char* s : {static_cast<const char*>(nullptr), "", "auto", "AUTO", "speed", "1", "true", "on", "yes"})
        HCHECK(parse_muse_tp_bf16_mode(s) == 1);
    for (const char* s : {"0", "false", "FALSE", "off", "no"})
        HCHECK(parse_muse_tp_bf16_mode(s) == 0);
    for (const char* s : {"all", "ALL", "balanced"})
        HCHECK(parse_muse_tp_bf16_mode(s) == 2);
    for (const char* bad : {"2", "maybe", "lossless", "fp16"})
        rejects([&] { parse_muse_tp_bf16_mode(bad); }, "B70_MUSE_TP_BF16");

    // Lossless (mode 0) is NEVER BF16 even under policy=2 ("all").
    for (int pol : {0, 1, 2}) HCHECK(!muse_tp_bf16_active(0, pol));
    HCHECK(!muse_tp_bf16_active(1, 0) && !muse_tp_bf16_active(1, 1) && muse_tp_bf16_active(1, 2));
    HCHECK(!muse_tp_bf16_active(2, 0) && muse_tp_bf16_active(2, 1) && muse_tp_bf16_active(2, 2));

    std::printf("MUSE_W24Q_HOST_PASS checks=%d\n", host_checks);
}

#ifndef B70_SHARED_HOST_ONLY
static void test_gpu(int c0, int c1) {
    using namespace b70;
    const auto gpus = enumerate_intel_gpus();
    if (c0 < 0 || c1 < 0 || c0 == c1 || size_t(std::max(c0, c1)) >= gpus.size())
        throw std::runtime_error("Need two valid distinct GPU indices");
    std::vector<DeviceContext> devs;
    devs.reserve(2);
    devs.emplace_back(gpus[c0], c0);
    devs.emplace_back(gpus[c1], c1);

    constexpr int max_m = 256, max_shard = 9984, max_full = 19968;
    std::array<float*, 2> dst{};
    for (int r = 0; r < 2; ++r) dst[r] = devs[r].alloc_dev<float>(size_t(max_m) * max_full);

    auto run_parity = [&](bool uncapped, const char* tag) {
        setenv("B70_MUSE_TP_UNCAPPED_MAILBOX", uncapped ? "1" : "0", 1);
        TpRowGather comm;
        comm.init(devs, max_m, max_shard, max_full);
        if (!comm.p2p()) throw std::runtime_error("Need direct P2P on cards " + std::to_string(c0) + "," + std::to_string(c1));

        // 1. Raw-bits FP32 parity across uneven widths, all M buckets, NaNs, -0.0f, and 8 phase flips.
        const std::vector<TpColumnPlan> plans = {
            TpColumnPlan(2, {5120, 4864, 0, 0}),
            TpColumnPlan(2, {9984, 9984, 0, 0}),
            TpColumnPlan(2, {3328, 3328, 0, 0}),
        };
        for (const auto& plan : plans) {
            for (int m : {1, 4, 7, 8, 15, 16, 31, 32, 128, 256}) {
                std::vector<uint32_t> full(size_t(m) * plan.total);
                std::mt19937 rng(0x2400u + uint32_t(plan.total + m));
                for (auto& x : full) x = rng();
                full[0] = 0x80000000u;         // -0.0f
                full[1] = 0x7fc00001u;         // quiet NaN payload
                full.back() = 0x7f800001u;     // signaling NaN payload
                for (int ph = 0; ph < 8; ++ph) {
                    const uint32_t mask = uint32_t(ph) * 0x01010101u;
                    comm.run(devs, [&](int r) {
                        auto& q = devs[r].q;
                        const size_t w = plan.width[r];
                        std::vector<uint32_t> local(size_t(m) * w), got(full.size());
                        for (int row = 0; row < m; ++row)
                            for (size_t col = 0; col < w; ++col)
                                local[row * w + col] = full[row * plan.total + plan.offset[r] + col] ^ mask;
                        q.memcpy(comm.partial(r), local.data(), local.size() * 4).wait_and_throw();
                        comm.gather(r, q, plan, dst[r], m, /*allow_bf16=*/false);
                        q.memcpy(got.data(), dst[r], got.size() * 4).wait_and_throw();
                        for (size_t i = 0; i < got.size(); ++i) {
                            if (got[i] != (full[i] ^ mask))
                                throw std::runtime_error(std::string(tag) + " FP32 mismatch r=" + std::to_string(r) +
                                                         " m=" + std::to_string(m) + " i=" + std::to_string(i));
                        }
                    });
                }
            }
        }

        // 2. BF16x8 wire exact bit match across uneven widths, unroll tails, and special floats.
        if (uncapped) {
            for (const auto& plan : plans) {
                for (int m : {1, 7, 8, 15, 16, 31, 256}) {
                    std::vector<uint32_t> full_bits(size_t(m) * plan.total);
                    std::mt19937 rng(0xB16u + uint32_t(plan.total + m));
                    std::uniform_real_distribution<float> dist(-32.f, 32.f);
                    for (auto& u : full_bits) u = std::bit_cast<uint32_t>(dist(rng));
                    full_bits[0] = 0x80000000u; // -0.0f
                    full_bits[1] = 0x7fc00001u; // quiet NaN -> 0x7FC0
                    full_bits[2] = 0x7f800001u; // signaling NaN -> 0x7FC0
                    full_bits[3] = 0xffc00005u; // negative NaN -> 0x7FC0
                    full_bits[4] = 0x7f800000u; // +Inf
                    full_bits[5] = 0xff800000u; // -Inf
                    full_bits[6] = 0x00000001u; // smallest subnormal
                    full_bits[7] = std::bit_cast<uint32_t>(1.500001f);
                    if (full_bits.size() > 8) full_bits.back() = 0x007fffffu; // max subnormal
                    comm.run(devs, [&](int r) {
                        auto& q = devs[r].q;
                        const size_t w = plan.width[r];
                        std::vector<uint32_t> local(size_t(m) * w), got(full_bits.size());
                        for (int row = 0; row < m; ++row)
                            for (size_t col = 0; col < w; ++col)
                                local[row * w + col] = full_bits[row * plan.total + plan.offset[r] + col];
                        q.memcpy(comm.partial(r), local.data(), local.size() * 4).wait_and_throw();
                        comm.gather(r, q, plan, dst[r], m, /*allow_bf16=*/true);
                        q.memcpy(got.data(), dst[r], got.size() * 4).wait_and_throw();
                        for (size_t i = 0; i < got.size(); ++i) {
                            const uint32_t want = uint32_t(b70::tp_f32_bits_to_bf16_rne(full_bits[i])) << 16;
                            if (got[i] != want)
                                throw std::runtime_error("BF16 wire mismatch r=" + std::to_string(r) +
                                                         " total=" + std::to_string(plan.total) +
                                                         " m=" + std::to_string(m) + " i=" + std::to_string(i));
                        }
                    });
                }
            }
        }

        // 3. Benchmark 200 iterations of M=256, total=19968 (with exact output check after timing).
        auto bench = [&](bool bf16, const char* label) {
            TpColumnPlan ff2(2, {9984, 9984, 0, 0});
            const size_t full_n = size_t(max_m) * ff2.total;
            std::vector<uint32_t> full_bits(full_n);
            std::mt19937 rng(0xBE00u + uint32_t(bf16 ? 1 : 0));
            std::uniform_real_distribution<float> dist(-16.f, 16.f);
            for (auto& u : full_bits) u = std::bit_cast<uint32_t>(dist(rng));
            constexpr int warmup = 20, iters = 200;
            comm.run(devs, [&](int r) {
                const size_t w = ff2.width[r];
                std::vector<uint32_t> local(size_t(max_m) * w);
                for (int row = 0; row < max_m; ++row)
                    for (size_t col = 0; col < w; ++col)
                        local[row * w + col] = full_bits[row * ff2.total + ff2.offset[r] + col];
                for (int i = 0; i < warmup; ++i) {
                    devs[r].q.memcpy(comm.partial(r), local.data(), local.size() * 4).wait_and_throw();
                    comm.gather(r, devs[r].q, ff2, dst[r], max_m, bf16);
                }
            });
            const auto t0 = std::chrono::steady_clock::now();
            comm.run(devs, [&](int r) {
                for (int i = 0; i < iters; ++i) comm.gather(r, devs[r].q, ff2, dst[r], max_m, bf16);
            });
            const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;
            comm.run(devs, [&](int r) {
                std::vector<uint32_t> got(full_n);
                devs[r].q.memcpy(got.data(), dst[r], got.size() * 4).wait_and_throw();
                for (size_t i = 0; i < full_n; ++i) {
                    const uint32_t want = bf16 ? (uint32_t(b70::tp_f32_bits_to_bf16_rne(full_bits[i])) << 16) : full_bits[i];
                    if (got[i] != want)
                        throw std::runtime_error(std::string(tag) + "/" + label + " bench output mismatch r=" +
                                                 std::to_string(r) + " i=" + std::to_string(i));
                }
            });
            std::printf("[BENCH] %s/%s M=256 N=19968 %.2f us/gather\n", tag, label, us);
        };
        bench(false, "fp32");
        if (uncapped) bench(true, "bf16");
    };

    run_parity(false, "capped_mb");
    run_parity(true, "uncapped_mb");
    std::printf("MUSE_W24Q_GPU_PASS\n");
}
#endif

int main(int argc, char** argv) {
    test_host();
#ifndef B70_SHARED_HOST_ONLY
    int c0 = 4, c1 = 5;
    if (argc >= 3) { c0 = std::atoi(argv[1]); c1 = std::atoi(argv[2]); }
    test_gpu(c0, c1);
#else
    (void)argc; (void)argv;
#endif
    return 0;
}
