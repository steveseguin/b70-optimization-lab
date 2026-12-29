// Wave-24R: Host + standalone Card 4,5 GPU test for Megatron K-sharded VNNI Q4_K packing
// and TpRowGather::allreduce_sum (FP32 & BF16 uncapped GPU mailbox + host fallback).
#include "tp_row_gather.hpp"
#include "../src/models/xe2_q4k_muse_vnni_dpas.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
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

static void fill_uniform_q4k_block(uint8_t* block, uint16_t d_bits, uint16_t dmin_bits,
                                   uint8_t sc, uint8_t m, uint32_t seed) {
    // Bytes 0..3: fp16 d, fp16 dmin
    std::memcpy(block + 0, &d_bits, 2);
    std::memcpy(block + 2, &dmin_bits, 2);
    // Uniform Q4_K scales: all 8 sub-block scales = sc (0..63), all 8 mins = m (0..63)
    const uint8_t mn = uint8_t(m & 63u);
    // Standard GGML Q4_K get_scale_min_k4 encoding (uniform requires all 8 scale codes == 1):
    // j < 4: d = q[j] & 63, m = q[j+4] & 63
    // j >= 4: d = (q[j+4] & 0xF) | ((q[j-4] >> 6) << 4), m = (q[j+4] >> 4) | ((q[j] >> 6) << 4)
    if (sc != 1u) throw std::invalid_argument("uniform Q4_K requires sc == 1");
    const uint8_t s_lo = 1u, s_hi = 0u;
    const uint8_t m_lo = uint8_t(mn & 0x0Fu), m_hi = uint8_t((mn >> 4) & 0x03u);
    for (int j = 0; j < 4; ++j) {
        block[4 + j] = uint8_t(1u | (s_hi << 6));
        block[8 + j] = uint8_t(mn | (m_hi << 6));
        block[12 + j] = uint8_t(s_lo | (m_lo << 4));
    }
    std::mt19937 rng(seed);
    for (int i = 16; i < 144; ++i) block[i] = uint8_t(rng() & 0xFFu);
}

static std::vector<uint8_t> make_uniform_q4k_matrix(int N, int K, uint32_t seed) {
    const int blocks = K / 256;
    std::vector<uint8_t> raw(size_t(N) * blocks * 144);
    for (int r = 0; r < N; ++r) {
        for (int b = 0; b < blocks; ++b) {
            uint8_t* blk = raw.data() + (size_t(r) * blocks + b) * 144;
            // Small exact fp16 scales: 0x2C00 = 0.0625, 0x2800 = 0.03125
            const uint16_t d = ((r + b) & 1) ? 0x2C00u : 0x2800u;
            const uint16_t dm = 0x2400u; // 0.015625
            fill_uniform_q4k_block(blk, d, dm, 1u, uint8_t((r * 3 + b) % 64),
                                   seed ^ uint32_t(r * 997 + b * 31));
        }
    }
    return raw;
}

struct Aligned64Buf {
    uint8_t* ptr = nullptr;
    size_t n = 0;
    explicit Aligned64Buf(size_t bytes) : n(bytes) {
        const size_t sz = (bytes + 63u) & ~size_t(63u);
        ptr = static_cast<uint8_t*>(std::aligned_alloc(64, sz ? sz : 64));
        if (!ptr) throw std::bad_alloc();
        std::memset(ptr, 0, sz ? sz : 64);
    }
    ~Aligned64Buf() { std::free(ptr); }
    Aligned64Buf(const Aligned64Buf&) = delete;
    Aligned64Buf& operator=(const Aligned64Buf&) = delete;
    uint8_t* data() noexcept { return ptr; }
    const uint8_t* data() const noexcept { return ptr; }
    size_t size() const noexcept { return n; }
};

static void test_host() {
    using b70::parse_muse_tp_megatron_mode;
    namespace vnni = b70::q4k_muse_vnni;

    // 1. Policy parser
    for (const char* s : {static_cast<const char*>(nullptr), "", "auto", "AUTO", "1", "true", "on", "yes"})
        HCHECK(parse_muse_tp_megatron_mode(s) == true);
    for (const char* s : {"0", "false", "FALSE", "off", "no"})
        HCHECK(parse_muse_tp_megatron_mode(s) == false);
    for (const char* bad : {"2", "speed", "balanced", "maybe"})
        rejects([&] { parse_muse_tp_megatron_mode(bad); }, "B70_MUSE_TP_MEGATRON");

    // 2. Full-K kslice matches pack_uniform_q4k_rows_to_vnni bit-for-bit
    constexpr int N = 32, full_K = 1024;
    const auto raw = make_uniform_q4k_matrix(N, full_K, 0x24A1u);
    HCHECK(vnni::uniform_rows(raw.data(), N, full_K));
    HCHECK(vnni::uniform_kslice(raw.data(), N, 0, full_K, full_K));

    Aligned64Buf full_ref(vnni::packed_bytes(N, full_K));
    Aligned64Buf full_ksl(vnni::packed_bytes(N, full_K));
    HCHECK(vnni::pack_uniform_q4k_rows_to_vnni(raw.data(), N, full_K, full_ref.data()));
    HCHECK(vnni::pack_uniform_q4k_kslice_to_vnni(raw.data(), N, 0, full_K, full_K, full_ksl.data()));
    HCHECK(std::memcmp(full_ref.data(), full_ksl.data(), full_ref.size()) == 0);

    // 3. Uneven TP=4 K-partition tile layout matches sub-block slices bit-for-bit
    const std::array<int, 3> ks = {512, 256, 256};
    int k_off = 0;
    for (int kw : ks) {
        HCHECK(vnni::uniform_kslice(raw.data(), N, k_off, kw, full_K));
        Aligned64Buf sl(vnni::packed_bytes(N, kw));
        HCHECK(vnni::pack_uniform_q4k_kslice_to_vnni(raw.data(), N, k_off, kw, full_K, sl.data()));
        const int off_b = k_off / 256, sl_b = kw / 256, full_b = full_K / 256;
        for (int tr = 0; tr < N / 16; ++tr) {
            for (int b = 0; b < sl_b; ++b) {
                const uint8_t* want = full_ref.data() + (size_t(tr) * full_b + off_b + b) * vnni::kTileBytes;
                const uint8_t* got = sl.data() + (size_t(tr) * sl_b + b) * vnni::kTileBytes;
                HCHECK(std::memcmp(want, got, vnni::kTileBytes) == 0);
            }
        }
        k_off += kw;
    }

    // 4. Reject misaligned offsets/widths and non-uniform blocks
    HCHECK(!vnni::uniform_kslice(raw.data(), N, 128, 256, full_K));
    HCHECK(!vnni::uniform_kslice(raw.data(), N, 0, 128, full_K));
    HCHECK(!vnni::uniform_kslice(raw.data(), N, 768, 512, full_K));
    HCHECK(!vnni::uniform_kslice(raw.data(), 24, 0, 256, full_K));
    auto bad_raw = raw;
    bad_raw[(size_t(17) * (full_K / 256) + 2) * 144 + 4] ^= 0x07u; // make block b=2 non-uniform
    HCHECK(vnni::uniform_kslice(bad_raw.data(), N, 0, 512, full_K));   // b=0..1 still uniform
    HCHECK(!vnni::uniform_kslice(bad_raw.data(), N, 512, 512, full_K)); // b=2..3 rejected!
    HCHECK(vnni::uniform_kslice(bad_raw.data(), N, 768, 256, full_K));  // b=3 still uniform
    Aligned64Buf bad_out(vnni::packed_bytes(N, 512));
    HCHECK(!vnni::pack_uniform_q4k_kslice_to_vnni(bad_raw.data(), N, 512, 512, full_K, bad_out.data()));

    std::printf("MUSE_W24R_HOST_PASS checks=%d\n", host_checks);
}

#ifndef B70_SHARED_HOST_ONLY
static void test_gpu(int c0, int c1) {
    using namespace b70;
    namespace vnni = b70::q4k_muse_vnni;

    const auto gpus = enumerate_intel_gpus();
    if (c0 < 0 || c1 < 0 || c0 == c1 || size_t(std::max(c0, c1)) >= gpus.size())
        throw std::runtime_error("Need two valid distinct GPU indices");
    std::vector<DeviceContext> devs;
    devs.reserve(2);
    devs.emplace_back(gpus[c0], c0);
    devs.emplace_back(gpus[c1], c1);

    constexpr int max_m = 256, E = 6656, max_shard = 9984, max_full = 19968;
    std::array<float*, 2> dst{};
    for (int r = 0; r < 2; ++r) dst[r] = devs[r].alloc_dev<float>(size_t(max_m) * max_full);

    auto run_allreduce_parity = [&](bool p2p_on, bool uncapped, const char* tag) {
        setenv("B70_TP_P2P", p2p_on ? "1" : "0", 1);
        setenv("B70_MUSE_TP_UNCAPPED_MAILBOX", uncapped ? "1" : "0", 1);
        TpRowGather comm;
        comm.init(devs, max_m, max_shard, max_full);
        if (p2p_on && !comm.p2p())
            throw std::runtime_error("Expected P2P on cards " + std::to_string(c0) + "," + std::to_string(c1));
        if (!p2p_on && comm.p2p())
            throw std::runtime_error("Expected host fallback when B70_TP_P2P=0");

        // dst == partial(r) must throw
        if (p2p_on) {
            bool threw = false;
            try { comm.allreduce_sum(0, devs[0].q, comm.partial(0), 16, false); }
            catch (const std::invalid_argument&) { threw = true; }
            if (!threw) throw std::runtime_error("Expected dst==partial(r) rejection");
        }

        const std::vector<int> ms = {1, 7, 8, 15, 16, 31, 256};
        for (bool bf16 : {false, true}) {
            if (bf16 && !(p2p_on && uncapped)) continue;
            for (int m : ms) {
                const size_t n = size_t(m) * E;
                std::vector<float> p0(n), p1(n);
                std::mt19937 rng(0x24B0u + uint32_t(m * 17 + (bf16 ? 1 : 0)));
                std::uniform_real_distribution<float> dist(-8.f, 8.f);
                for (size_t i = 0; i < n; ++i) { p0[i] = dist(rng); p1[i] = dist(rng); }
                p0[0] = -0.0f; p1[0] = -0.0f;
                p0[1] = std::bit_cast<float>(0x7fc00001u); // NaN
                p0[2] = std::bit_cast<float>(0x7f800000u); // +Inf
                p1[2] = 1.0f;
                p0[3] = std::bit_cast<float>(0x00000001u); // subnormal
                p0[4] = std::bit_cast<float>(0xff800000u); // -Inf
                p1[4] = std::bit_cast<float>(0x7f800000u); // -Inf + +Inf -> NaN
                p0[5] = std::bit_cast<float>(0x80000001u); // negative subnormal
                p0[6] = std::bit_cast<float>(0x7f7fffffu); // BF16 RNE overflow -> +Inf
                comm.run(devs, [&](int r) {
                    auto& q = devs[r].q;
                    const auto& src = (r == 0) ? p0 : p1;
                    std::vector<uint32_t> got(n);
                    q.memcpy(comm.partial(r), src.data(), n * 4).wait_and_throw();
                    comm.allreduce_sum(r, q, dst[r], n, bf16);
                    q.memcpy(got.data(), dst[r], n * 4).wait_and_throw();
                    for (size_t i = 0; i < n; ++i) {
                        const float a = bf16 ? tp_bf16_to_f32(tp_f32_to_bf16_rne(p0[i])) : p0[i];
                        const float b = bf16 ? tp_bf16_to_f32(tp_f32_to_bf16_rne(p1[i])) : p1[i];
                        const float want = a + b;
                        const uint32_t wu = std::bit_cast<uint32_t>(want);
                        if (std::isnan(want)) {
                            if (!std::isnan(std::bit_cast<float>(got[i])))
                                throw std::runtime_error(std::string(tag) + " NaN mismatch i=" + std::to_string(i));
                        } else if (got[i] != wu) {
                            throw std::runtime_error(std::string(tag) + (bf16 ? "/bf16" : "/fp32") +
                                                     " mismatch r=" + std::to_string(r) +
                                                     " m=" + std::to_string(m) + " i=" + std::to_string(i));
                        }
                    }
                });
            }
        }
    };

    run_allreduce_parity(false, false, "host_fallback");
    run_allreduce_parity(true, false, "capped_mb");
    run_allreduce_parity(true, true, "uncapped_mb");

    // End-to-end 2-GPU K-sharded VNNI GEMM + allreduce_sum vs 1-GPU full-K VNNI GEMM
    setenv("B70_TP_P2P", "1", 1);
    setenv("B70_MUSE_TP_UNCAPPED_MAILBOX", "1", 1);
    {
        constexpr int N = 256, K = 1024, KH = 512;
        const auto raw = make_uniform_q4k_matrix(N, K, 0xCAFEu);
        Aligned64Buf wf(vnni::packed_bytes(N, K));
        Aligned64Buf w0(vnni::packed_bytes(N, KH));
        Aligned64Buf w1(vnni::packed_bytes(N, KH));
        if (!vnni::pack_uniform_q4k_rows_to_vnni(raw.data(), N, K, wf.data()) ||
            !vnni::pack_uniform_q4k_kslice_to_vnni(raw.data(), N, 0, KH, K, w0.data()) ||
            !vnni::pack_uniform_q4k_kslice_to_vnni(raw.data(), N, KH, KH, K, w1.data()))
            throw std::runtime_error("VNNI pack failed");

        auto* d_wf = devs[0].alloc_dev<uint8_t>(wf.size());
        auto* d_w0 = devs[0].alloc_dev<uint8_t>(w0.size());
        auto* d_w1 = devs[1].alloc_dev<uint8_t>(w1.size());
        devs[0].q.memcpy(d_wf, wf.data(), wf.size()).wait_and_throw();
        devs[0].q.memcpy(d_w0, w0.data(), w0.size()).wait_and_throw();
        devs[1].q.memcpy(d_w1, w1.data(), w1.size()).wait_and_throw();

        using bf16_t = q4k_muse_bf16x2::bf16;
        auto* pk0 = devs[0].alloc_dev<bf16_t>(2 * size_t(max_m) * K);
        auto* pk1 = devs[1].alloc_dev<bf16_t>(2 * size_t(max_m) * K);
        auto* sx0 = devs[0].alloc_dev<float>(size_t(max_m) * (K / 256));
        auto* sx1 = devs[1].alloc_dev<float>(size_t(max_m) * (K / 256));
        auto* pt0 = devs[0].alloc_dev<float>(vnni::kMaxPartialsFloats2M);
        auto* pt1 = devs[1].alloc_dev<float>(vnni::kMaxPartialsFloats2M);
        auto* d_x0 = devs[0].alloc_dev<float>(size_t(max_m) * K);
        auto* d_x1 = devs[1].alloc_dev<float>(size_t(max_m) * KH);
        auto* d_ref = devs[0].alloc_dev<float>(size_t(max_m) * N);

        TpRowGather comm;
        comm.init(devs, max_m, max_shard, max_full);

        auto* d_x0h = devs[0].alloc_dev<float>(size_t(max_m) * KH);
        for (int m : {16, 256}) {
            std::vector<float> x(size_t(m) * K), x0_slice(size_t(m) * KH), x1(size_t(m) * KH);
            std::mt19937 rng(0xD16u + uint32_t(m));
            std::uniform_real_distribution<float> dist(-1.f, 1.f);
            for (auto& v : x) v = dist(rng);
            for (int r = 0; r < m; ++r) {
                std::copy_n(x.data() + size_t(r) * K, KH, x0_slice.data() + size_t(r) * KH);
                std::copy_n(x.data() + size_t(r) * K + KH, KH, x1.data() + size_t(r) * KH);
            }
            devs[0].q.memcpy(d_x0, x.data(), x.size() * 4).wait_and_throw();
            devs[0].q.memcpy(d_x0h, x0_slice.data(), x0_slice.size() * 4).wait_and_throw();
            devs[1].q.memcpy(d_x1, x1.data(), x1.size() * 4).wait_and_throw();

            for (int planes : {1, 2}) {
                const bool use_bf16 = (planes == 1);
                // 1-GPU full-K ref
                if (m <= 16)
                    vnni::dpas_project(devs[0].q, d_wf, d_x0, pk0, sx0, pt0, d_ref, N, K, m, planes, 1, false, false);
                else
                    vnni::dpas_prefill(devs[0].q, d_wf, d_x0, d_ref, N, K, m, pk0, sx0, planes, false);
                std::vector<float> ref(size_t(m) * N);
                devs[0].q.memcpy(ref.data(), d_ref, ref.size() * 4).wait_and_throw();

                comm.run(devs, [&](int r) {
                    const uint8_t* w = (r == 0) ? d_w0 : d_w1;
                    const float* xr = (r == 0) ? d_x0h : d_x1;
                    auto* pk = (r == 0) ? pk0 : pk1;
                    auto* sx = (r == 0) ? sx0 : sx1;
                    auto* pt = (r == 0) ? pt0 : pt1;
                    if (m <= 16)
                        vnni::dpas_project(devs[r].q, w, xr, pk, sx, pt, comm.partial(r), N, KH, m, planes, 1, false, false);
                    else
                        vnni::dpas_prefill(devs[r].q, w, xr, comm.partial(r), N, KH, m, pk, sx, planes, false);
                    comm.allreduce_sum(r, devs[r].q, dst[r], size_t(m) * N, use_bf16);
                });
                std::vector<float> got(ref.size());
                devs[0].q.memcpy(got.data(), dst[0], got.size() * 4).wait_and_throw();
                float max_abs = 0.f, max_ref = 0.f;
                for (size_t i = 0; i < got.size(); ++i) {
                    if (!std::isfinite(got[i]) || !std::isfinite(ref[i]))
                        throw std::runtime_error("E2E K-shard non-finite value at i=" + std::to_string(i));
                    max_abs = std::max(max_abs, std::fabs(got[i] - ref[i]));
                    max_ref = std::max(max_ref, std::fabs(ref[i]));
                }
                const float rel = max_ref > 0.f ? max_abs / max_ref : 0.f;
                const float tol = use_bf16 ? 5e-2f : 1e-3f;
                std::printf("[E2E] m=%d planes=%d max_abs=%.6f max_ref=%.4f rel=%.6f tol=%.4f\n",
                            m, planes, max_abs, max_ref, rel, tol);
                std::fflush(stdout);
                if (use_bf16 ? (rel > 5e-3f && max_abs > tol) : (max_abs > tol))
                    throw std::runtime_error("E2E K-shard parity exceeded tol");
            }
        }

        // 200-iter microbenchmark: warm past kP2pGpuWarmCollectives (256) so BOTH legs measure pure GPU mailbox.
        TpColumnPlan ff2(2, {9984, 9984, 0, 0});
        TpColumnPlan out2(2, {3328, 3328, 0, 0});
        constexpr int warmup = int(TPAllReduce::kP2pGpuWarmCollectives) + 24, iters = 200;
        auto bench_pair = [&](bool bf16, const char* lbl) {
            comm.run(devs, [&](int r) {
                for (int i = 0; i < warmup; ++i) {
                    comm.gather(r, devs[r].q, ff2, dst[r], max_m, bf16);
                    comm.gather(r, devs[r].q, out2, dst[r], max_m, bf16);
                }
            });
            const auto t0 = std::chrono::steady_clock::now();
            comm.run(devs, [&](int r) {
                for (int i = 0; i < iters; ++i) {
                    comm.gather(r, devs[r].q, ff2, dst[r], max_m, bf16);
                    comm.gather(r, devs[r].q, out2, dst[r], max_m, bf16);
                }
            });
            const double g_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;

            comm.run(devs, [&](int r) {
                for (int i = 0; i < warmup; ++i) comm.allreduce_sum(r, devs[r].q, dst[r], size_t(max_m) * E, bf16);
            });
            const auto t1 = std::chrono::steady_clock::now();
            comm.run(devs, [&](int r) {
                for (int i = 0; i < iters; ++i) comm.allreduce_sum(r, devs[r].q, dst[r], size_t(max_m) * E, bf16);
            });
            const double ar_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t1).count() / iters;
            std::printf("[BENCH] %s ffn_2gather=%.2f us  megatron_ar=%.2f us  speedup=%.2fx\n",
                        lbl, g_us, ar_us, g_us / ar_us);
        };
        bench_pair(false, "fp32");
        bench_pair(true, "bf16");
    }

    std::printf("MUSE_W24R_GPU_PASS\n");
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
