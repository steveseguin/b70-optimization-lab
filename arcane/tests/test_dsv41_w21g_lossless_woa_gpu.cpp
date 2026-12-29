// Wave-21G #440. The host build has no SYCL dependency.
#include "xe2_dsv41_woa_strided.hpp"
#ifndef B70_SHARED_HOST_ONLY
#include "device.hpp"
#include "dsv41_plan_config.hpp"
#include "gemv_plan_runtime.hpp"
#include "xe2_gemv.hpp"
#include "deepseek41_prefill_fast.hpp"
#endif

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
namespace pf = b70::dsv41_prefill_fast;
namespace wo = pf::woa_1launch;

void require(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}

#ifdef B70_SHARED_HOST_ONLY
void cpu_tests() {
    constexpr uintptr_t w = 0x10000000, x = 0x20000000, y = 0x30000000;
    constexpr size_t wb = 8192 * 2816;
    auto valid = [](uintptr_t W, uintptr_t X, uintptr_t Y, int M) {
        return wo::valid_io(reinterpret_cast<const void*>(W), reinterpret_cast<const void*>(X),
                            reinterpret_cast<const void*>(Y), M);
    };
    for (int M : {-1, 0, 9, std::numeric_limits<int>::max()})
        require(!valid(w, x, y, M), "M range");
    require(!valid(0, x, y, 1) && !valid(w, 0, y, 1) && !valid(w, x, 0, 1), "null");
    require(!valid(w + 8, x, y, 1) && !valid(w, x + 16, y, 1) && !valid(w, x, y + 32, 1), "alignment");
    constexpr uintptr_t end = UINTPTR_MAX - 63;
    require(!valid(end, x, y, 1) && !valid(w, end, y, 1) && !valid(w, x, end, 1), "address wrap");
    size_t checked = 0;
    for (int M = 1; M <= 8; ++M) {
        const size_t xb = size_t(M) * 32768 * 4, yb = size_t(M) * 8192 * 4;
        require(valid(w + 16, x, y, M), "16B weight alignment");
        require(valid(w, x, x + xb, M) && valid(w, y + yb, y, M), "adjacent X/Y");
        require(!valid(w, x, x, M) && !valid(w, x, x + xb - 64, M) && !valid(w, y + yb - 64, y, M),
                "overlapping X/Y");
        require(valid(w, x, w + wb, M) && valid(y + yb, x, y, M), "adjacent W/Y");
        require(!valid(w, x, w, M) && !valid(w, x, w + wb - 64, M) && !valid(y + yb - 64, x, y, M),
                "overlapping W/Y");
        // Simulate the Raw operator's global row, block bound and two pitches.
        for (int m = 0; m < M; ++m) {
            for (int g = 0; g < 8; ++g) {
                for (int n = 0; n < 1024; ++n) {
                    const size_t row = size_t(g) * 1024 + n;
                    const size_t wg = row / wo::wg_rows;
                    const size_t in = wo::x_base(wg) + size_t(m) * wo::x_pitch;
                    const size_t out = row + size_t(m) * wo::y_pitch;
                    require(in == size_t(m) * 32768 + g * 4096 && in + wo::blocks * 256 <= xb / 4,
                            "activation offset");
                    require(out == size_t(m) * 8192 + g * 1024 + n && out < yb / 4, "cat offset");
                    require(row * wo::row_bytes + wo::blocks * 176 == (row + 1) * 2816, "weight offset");
                    ++checked;
                }
            }
        }
    }
    std::printf("CPU offsets=%zu validation=PASS failures=0\n", checked);
}
#else
using namespace b70;
constexpr int K = 4096, N = 1024, XP = 32768, YP = 8192;
static_assert(wo::k == pf::kWoaK && wo::n == pf::kWoaN && wo::groups == pf::kWoaGroups &&
              wo::row_bytes == pf::kWoaRawRowBytes && wo::x_pitch == XP && wo::y_pitch == YP);
using Floats = std::vector<float>;

std::vector<uint8_t> make_weights(std::mt19937& rng) {
    std::vector<uint8_t> w(YP * 2816);
    for (int row = 0; row < YP; ++row) {
        for (int b = 0; b < 16; ++b) {
            auto* p = w.data() + row * 2816 + b * 176;
            if (row % N < 2) {
                // Two tied all-one rows per group. d=1, dmin=0, scales=1, q=1.
                p[1] = 0x3c;
                std::fill_n(p + 4, 4, 1);
                std::fill_n(p + 12, 4, 1);
                std::fill_n(p + 48, 128, 0x11);
            } else {
                for (int i = 0; i < 176; ++i) p[i] = uint8_t(rng());
                // Finite, varying binary16 superblock scales and minima.
                p[1] = 0x14 + (p[1] & 15);
                p[3] = 0x24 + (p[3] & 15);
            }
        }
    }
    return w;
}

enum Pattern { Random, Cancellation, Ties, NegativeZero, Subnormal };
Floats make_input(Pattern pattern, std::mt19937& rng) {
    Floats x(8 * XP);
    std::uniform_real_distribution<float> dist(-2.f, 2.f);
    for (size_t i = 0; i < x.size(); ++i) {
        switch (pattern) {
            case Random: x[i] = dist(rng); break;
            case Cancellation:
                x[i] = std::array{0x1p24f, 1.f, -0x1p24f, -1.f}[i % 4];
                break;
            case Ties:
                // In one lane of each all-one row, 1 + 2^-24 is halfway.
                x[i] = i % K == 0 ? 1.f : (i % K == 1 ? 0x1p-24f : 0.f);
                break;
            case NegativeZero: x[i] = -0.0f; break;
            case Subnormal: x[i] = std::bit_cast<float>(uint32_t(rng() & 0x807fffffu)); break;
        }
    }
    return x;
}

// Match dsv41_graph_detail::project_rows and the original group copies.
void project_rows(sycl::queue& q, const uint8_t* w, const float* x, float* y, int M) {
    for (int off = 0; off < M;) {
        const int count = verify_chunk_cap(M - off, kVerifyChunkMax);
        launch_gemm(q, GGML_Q5_K, w, x + off * K, y + off * N, N, K, count, nullptr, false, false, false, false,
                    b70::kernel_plan::gemv_runtime_plan());
        off += count;
    }
}

template<class A, class B>
void abba(sycl::queue& q, int M, const char* baseline, A a, B b) {
    auto sample = [&](auto launch) {
        constexpr int iterations = 32;
        q.wait_and_throw();
        const auto start = std::chrono::steady_clock::now();
        for (int i = 0; i < iterations; ++i) launch();
        q.wait_and_throw();
        return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count() / iterations;
    };
    const double a1 = sample(a);
    const double b1 = sample(b);
    const double b2 = sample(b);
    const double a2 = sample(a);
    std::printf("ABBA M=%d baseline=%s A1=%.3f B1=%.3f B2=%.3f A2=%.3f base_us=%.3f one_us=%.3f speedup=%.4fx\n",
                M, baseline, a1, b1, b2, a2, (a1 + a2) / 2, (b1 + b2) / 2, (a1 + a2) / (b1 + b2));
}

void gpu_tests() {
    const sycl::device device{sycl::gpu_selector_v};
    require(device.get_backend() == sycl::backend::ext_oneapi_level_zero &&
            device.get_info<sycl::ext::intel::info::device::pci_address>() == "0000:e3:00.0" &&
            device.get_info<sycl::info::device::name>().find("B70") != std::string::npos, "expected Card 5 B70");
    require(device.get_info<sycl::ext::intel::info::device::free_memory>() >= (1ull << 30), "low free VRAM");
    std::puts("Card 5 PCI 0000:e3:00.0");
    DeviceContext dev(device, 5);
    auto& q = dev.q;
    std::mt19937 rng(0x21440);
    const auto weights = make_weights(rng);
    auto* w = dev.alloc_dev<uint8_t>(weights.size());
    auto* x = dev.alloc_dev<float>(8 * XP);
    auto* sin = dev.alloc_dev<float>(8 * XP);
    auto* sout = dev.alloc_dev<float>(8 * YP);
    auto* y = dev.alloc_dev<float>(8 * YP);
    q.memcpy(w, weights.data(), weights.size()).wait_and_throw();
    sycl::queue unordered(dev.ctx, device);
    require(!pf::launch_dsv41_lossless_strided_woa_1launch_q5k(unordered, w, x, y, 1, b70::kernel_plan::dsv41_plan()), "unordered queue");
    require(!pf::launch_dsv41_lossless_strided_woa_1launch_q5k(q, w, x, x, 2, b70::kernel_plan::dsv41_plan()), "overlap");
    require(!pf::launch_dsv41_lossless_strided_woa_1launch_q5k(q, w, x, y, 8, b70::kernel_plan::dsv41_plan()), "non-verify XMX fallback");
    // Lossless graph scope is essential at M=8. Without it launch_gemm
    // selects a different reduction (XMX K-split) with default settings.
    VerifyScope scope;
    require(verify_chunk_width() == 8, "expected full-width reference");
    for (Pattern pattern : {Cancellation, Ties, NegativeZero, Subnormal, Random}) {
        const auto input = make_input(pattern, rng);
        q.memcpy(x, input.data(), input.size() * sizeof(float)).wait_and_throw();
        for (int M = 1; M <= 8; ++M) {
            auto original = [&] {
                for (int g = 0; g < 8; ++g) {
                    const uint8_t* wg = w + size_t(g) * N * 2816;
                    if (M == 1) {
                        project_rows(q, wg, x + g * K, y + g * N, M);
                    } else {
                        dsv41_attn::extract_wo_a_group_in(q, x, sin, M, g);
                        project_rows(q, wg, sin, sout, M);
                        dsv41_attn::insert_wo_a_group_out(q, sout, y, M, g);
                    }
                }
            };
            auto wave20r = [&] {
                require(pf::try_launch_dsv41_lossless_strided_woa_q5k(q, w, x, y, M, sin, sout), "20R declined");
            };
            auto candidate = [&] {
                require(pf::launch_dsv41_lossless_strided_woa_1launch_q5k(q, w, x, y, M, b70::kernel_plan::dsv41_plan()), "one-launch declined");
            };
            auto capture = [&](auto launch) {
                Floats host(8 * YP);
                q.memset(y, 0xff, host.size() * sizeof(float));
                launch();
                q.memcpy(host.data(), y, host.size() * sizeof(float)).wait_and_throw();
                for (int i = 0; i < M * YP; ++i) require(std::isfinite(host[i]), "nonfinite or missing output");
                for (int i = M * YP; i < 8 * YP; ++i)
                    require(std::bit_cast<uint32_t>(host[i]) == UINT32_MAX, "output tail overwritten");
                return host;
            };
            const auto ref = capture(original);
            const auto got = capture(candidate);
            auto compare = [&](const Floats& expected, const char* name) {
                if (std::memcmp(expected.data(), got.data(), got.size() * sizeof(float)) == 0) return;
                for (size_t i = 0; i < got.size(); ++i) {
                    const auto a = std::bit_cast<uint32_t>(expected[i]), b = std::bit_cast<uint32_t>(got[i]);
                    if (a != b) {
                        std::fprintf(stderr, "%s M=%d pattern=%d idx=%zu ref=%08x got=%08x\n",
                                     name, M, int(pattern), i, a, b);
                        throw std::runtime_error("0-ULP parity failed");
                    }
                }
            };
            compare(ref, "project_rows");
            if (M > 1) compare(capture(wave20r), "wave20r");
            else require(!pf::try_launch_dsv41_lossless_strided_woa_q5k(q, w, x, y, M, sin, sout), "20R M=1");
            if (pattern == Ties) require(ref[0] == 1.f && ref[1] == 1.f, "halfway tie");
            std::printf("PARITY M=%d pattern=%d project_rows=0 wave20r=%s memcmp=0\n",
                        M, int(pattern), M == 1 ? "declined" : "0");
            if (pattern == Random) {
                abba(q, M, "project_rows", original, candidate);
                if (M > 1) abba(q, M, "wave20r", wave20r, candidate);
            }
        }
    }
    q.wait_and_throw();
    std::puts("GPU 0-ULP failures=0");
}
#endif
} // namespace

int main(int argc, char** argv) try {
#ifdef B70_SHARED_HOST_ONLY
    (void)argv;
    require(argc == 1, "CPU build takes no arguments");
    cpu_tests();
#else
    require(argc == 2 && std::strcmp(argv[1], "--gpu") == 0, "device execution requires --gpu");
    gpu_tests();
#endif
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL %s\n", e.what());
    return 1;
}
