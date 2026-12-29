// Wave-21K Track C (Z159). CPU lane oracle and opt-in Card 5 reference gate.
#include "xe2_dsv41_lossless_shexp.hpp"
#ifndef B70_SHARED_HOST_ONLY
#include "device.hpp"
#include "dsv41_plan_config.hpp"
#include "gemv_plan_runtime.hpp"
#include "xe2_dsv41_moe.hpp"
#endif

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
namespace sh = b70::dsv41_lossless_shexp;
constexpr int FF = 2304, K = 5120;
using Bytes = std::vector<uint8_t>;
using Floats = std::vector<float>;

void require(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}

Bytes weights(int rows, std::mt19937& rng) {
    Bytes w(rows * b70::ggml_row_bytes(b70::GGML_Q5_K, K));
    for (size_t b = 0; b < w.size(); b += 176) {
        for (int i = 0; i < 176; i += 4) {
            const uint32_t v = rng();
            std::memcpy(w.data() + b + i, &v, sizeof(v));
        }
        // Vary both binary16 multipliers and all 6-bit codes, qh and qs.
        // Keep ordinary inputs mostly inside the clamp to expose low-bit errors.
        w[b + 1] = 0x04 + (w[b + 1] & 7);
        w[b + 3] = 0x14 + (w[b + 3] & 7);
    }
    return w;
}

enum Pattern { Random, Negative, Subnormal, NegativeZero, Cancellation, Clamped };
constexpr std::array patterns{Random, Negative, Subnormal, NegativeZero, Cancellation, Clamped};

Floats inputs(Pattern pattern, std::mt19937& rng) {
    Floats x(8 * K);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (size_t i = 0; i < x.size(); ++i) {
        switch (pattern) {
            case Random: x[i] = dist(rng); break;
            case Negative: x[i] = -std::abs(dist(rng)); break;
            case Subnormal: x[i] = std::bit_cast<float>(uint32_t(rng() & 0x807fffffu)); break;
            case NegativeZero: x[i] = -0.0f; break;
            case Cancellation: x[i] = std::array{0x1p24f, 1.0f, -0x1p24f, -1.0f}[i % 4]; break;
            case Clamped: x[i] = 1024.0f * dist(rng); break;
        }
    }
    return x;
}

#ifdef B70_SHARED_HOST_ONLY
void validation() {
    using Ptrs = std::array<uintptr_t, 4>;
    constexpr Ptrs base{0x10000000, 0x20000000, 0x30000000, 0x40000000};
    auto valid = [](Ptrs p, int m, int ff = FF, int k = K, float limit = 10.0f, bool ordered = true) {
        return sh::detail::valid_io(ordered, reinterpret_cast<void*>(p[0]), reinterpret_cast<void*>(p[1]),
                                    reinterpret_cast<void*>(p[2]), reinterpret_cast<void*>(p[3]), limit, m, ff, k);
    };
    require(!valid(base, 1, FF, K, 10.0f, false), "unordered queue");
    for (int m : {-1, 0, 9, std::numeric_limits<int>::max()}) require(!valid(base, m), "bad M");
    for (int ff : {-1, 0, 257, FF - 1, FF + 1}) require(!valid(base, 1, ff), "bad FF");
    for (int k : {-256, 0, 256, K - 1, K + 1, K + 256}) require(!valid(base, 1, FF, k), "bad K");
    for (float c : {-1.0f, -0.0f, 0.0f, std::numeric_limits<float>::infinity(),
                    -std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()})
        require(!valid(base, 1, FF, K, c), "bad clamp");
    const size_t wb = FF * b70::ggml_row_bytes(b70::GGML_Q5_K, K);
    require(wb == sh::detail::weight_bytes, "raw Q5_K extent");
    for (int m = 1; m <= 8; ++m) {
        require(valid(base, m), "valid shape");
        const size_t bytes[] = {wb, wb, size_t(m) * K * sizeof(float), size_t(m) * FF * sizeof(float)};
        for (int i = 0; i < 4; ++i) {
            Ptrs p = base;
            const uintptr_t alignment = i < 2 ? 16 : 64;
            p[i] = 0;
            require(!valid(p, m), "null");
            p[i] = UINTPTR_MAX - 63;
            require(!valid(p, m), "wrapping address");
            p[i] = base[i] + alignment / 2;
            require(!valid(p, m), "misaligned");
            p[i] = base[i] + alignment;
            require(valid(p, m), "aligned view");
            for (int j = 0; j < 4; ++j) {
                if (i == j) continue;
                p[i] = base[j];
                require(!valid(p, m), "alias");
                p[i] += bytes[j];
                require(valid(p, m), "adjacent views");
                p[i] -= alignment;
                require(!valid(p, m), "partial overlap");
            }
        }
    }
}

// Independent byte addressing and FP32 order from the raw GemvMRKernel.
// Compare before subgroup reduction so even saturation or zero in the
// eventual SwiGLU cannot hide an incorrect dot product.
float reference_lane(const uint8_t* w, const float* x, int lane) {
    float acc = 0.0f;
    for (int b = 0; b < K / 256; ++b) {
        const auto* p = w + b * 176;
        const float d = b70::f16_bits_to_f32(p[0] | (p[1] << 8));
        const float dm = b70::f16_bits_to_f32(p[2] | (p[3] << 8));
        for (int j = 0; j < 8; ++j) {
            if ((j / 2) % 2 != lane / 8) continue;
            uint8_t sc, mn;
            b70::get_scale_min_k4(j, p + 4, sc, mn);
            const int start = (lane % 8) * 4;
            auto quant = [&](int i) {
                const int lo = p[48 + (j / 2) * 32 + start + i] >> (4 * (j % 2));
                const int hi = p[16 + start + i] >> j;
                return float((lo & 15) + (hi & 1) * 16);
            };
            const float* v = x + b * 256 + j * 32 + start;
            float dot = quant(0) * v[0];
            for (int i = 1; i < 4; ++i) dot = std::fma(quant(i), v[i], dot);
            acc = std::fma(d * sc, dot, acc);
            acc = std::fma(-(dm * mn), v[0] + v[1] + v[2] + v[3], acc);
        }
    }
    return acc;
}

template<int M>
size_t check_lanes(const Bytes& gate, const Bytes& up, const Floats& x) {
    for (int lane = 0; lane < 16; ++lane) {
        float g[M]{}, u[M]{};
        sh::detail::accumulate_lane(gate.data(), up.data(), x.data(), lane, g, u);
        for (int m = 0; m < M; ++m) {
            const float ref_g = reference_lane(gate.data(), x.data() + m * K, lane);
            const float ref_u = reference_lane(up.data(), x.data() + m * K, lane);
            require(std::memcmp(&ref_g, &g[m], sizeof(float)) == 0, "gate lane mismatch");
            require(std::memcmp(&ref_u, &u[m], sizeof(float)) == 0, "up lane mismatch");
        }
    }
    size_t count = 16 * 2 * M;
    if constexpr (M < 8) count += check_lanes<M + 1>(gate, up, x);
    return count;
}

void cpu_tests() {
    validation();
    std::mt19937 rng(0x21c159);
    size_t checked = 0;
    for (Pattern p : patterns) {
        const auto gate = weights(1, rng), up = weights(1, rng);
        checked += check_lanes<1>(gate, up, inputs(p, rng));
    }
    std::printf("CPU validation=PASS lane_floats=%zu memcmp=0 failures=0\n", checked);
}
#else
using namespace b70;
constexpr int layers = 40, passes = 4;

struct Slot {
    uint8_t* gate;
    uint8_t* up;
    float* x;
};

void compare(const Floats& ref, const Floats& got, int M, int pattern) {
    require(ref.size() == got.size(), "output lengths");
    if (std::memcmp(ref.data(), got.data(), ref.size() * sizeof(float)) != 0) {
        size_t failures = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            const auto a = std::bit_cast<uint32_t>(ref[i]), b = std::bit_cast<uint32_t>(got[i]);
            if (a != b && ++failures == 1)
                std::fprintf(stderr, "M=%d pattern=%d i=%zu ref=%08x got=%08x\n", M, pattern, i, a, b);
        }
        std::fprintf(stderr, "failing_floats=%zu\n", failures);
        throw std::runtime_error("0-ULP parity failed");
    }
    for (float v : ref) require(std::isfinite(v), "missing or nonfinite output");
}

template<class Launch>
long long sample(sycl::queue& q, Launch launch) {
    q.wait_and_throw();
    const auto start = std::chrono::steady_clock::now();
    for (int pass = 0; pass < passes; ++pass)
        for (int i = 0; i < layers; ++i) launch(i);
    q.wait_and_throw();
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start).count();
}

void gpu_tests() {
    const sycl::device device{sycl::gpu_selector_v};
    require(device.get_backend() == sycl::backend::ext_oneapi_level_zero &&
            device.get_info<sycl::ext::intel::info::device::pci_address>() == "0000:e3:00.0" &&
            device.get_info<sycl::info::device::name>().find("B70") != std::string::npos, "expected Card 5 B70");
    require(device.get_info<sycl::ext::intel::info::device::free_memory>() >= (2ull << 30), "low free VRAM");
    std::puts("Card 5 PCI 0000:e3:00.0");
    DeviceContext dev(device, 5);
    auto& q = dev.q;
    std::mt19937 rng(0x21c159);
    auto make_slot = [&] {
        Slot s{dev.alloc_dev<uint8_t>(sh::detail::weight_bytes), dev.alloc_dev<uint8_t>(sh::detail::weight_bytes),
               dev.alloc_dev<float>(8 * K)};
        for (auto* w : {s.gate, s.up}) {
            const auto data = weights(FF, rng);
            require(data.size() == sh::detail::weight_bytes, "Q5_K matrix size");
            q.memcpy(w, data.data(), data.size()).wait_and_throw();
        }
        return s;
    };
    const Slot probe = make_slot();
    constexpr size_t capacity = 8 * FF + 16;
    auto* out = dev.alloc_dev<float>(capacity);
    auto* tmp_g = dev.alloc_dev<float>(8 * FF);
    auto* tmp_u = dev.alloc_dev<float>(8 * FF);
    auto baseline = [&](Slot s, int M, float limit, float* dst) {
        const auto gplan = b70::kernel_plan::gemv_runtime_plan();
        launch_gemm(q, GGML_Q5_K, s.gate, s.x, tmp_g, FF, K, M, nullptr, false, false, false, false, gplan);
        launch_gemm(q, GGML_Q5_K, s.up, s.x, tmp_u, FF, K, M, nullptr, false, false, false, false, gplan);
        dsv41::launch_dsv41_swiglu_clamp(q, tmp_g, tmp_u, dst, size_t(M) * FF, limit);
    };
    auto fused = [&](Slot s, int M, float limit, float* dst) {
        require(sh::try_launch_dsv41_lossless_dual_shexp(q, s.gate, s.up, s.x, dst, limit, M, FF, K,
                                                         b70::kernel_plan::dsv41_plan()),
                "fused launch declined");
    };
    sycl::queue unordered(dev.ctx, device);
    require(!sh::try_launch_dsv41_lossless_dual_shexp(unordered, probe.gate, probe.up, probe.x, out, 10, 1, FF, K,
                                                      b70::kernel_plan::dsv41_plan()),
            "unordered queue");
    require(!sh::try_launch_dsv41_lossless_dual_shexp(q, probe.gate, probe.up, probe.x, out, 10, 8, FF, K,
                                                      b70::kernel_plan::dsv41_plan()),
            "outside VerifyScope M=8 must preserve XMX fallback");
    VerifyScope scope;
    require(verify_chunk_width() == 8, "expected full-width lossless reference");
    for (Pattern p : patterns) {
        const auto x = inputs(p, rng);
        q.memcpy(probe.x, x.data(), x.size() * sizeof(float)).wait_and_throw();
        const float limit = p == Clamped ? 1.25f : 10.0f;
        for (int M = 1; M <= 8; ++M) {
            auto capture = [&](auto launch) {
                Floats host(capacity);
                q.memset(out, 0xff, capacity * sizeof(float));
                launch(probe, M, limit, out);
                q.memcpy(host.data(), out, capacity * sizeof(float)).wait_and_throw();
                for (size_t i = size_t(M) * FF; i < capacity; ++i)
                    require(std::bit_cast<uint32_t>(host[i]) == UINT32_MAX, "output tail overwritten");
                host.resize(size_t(M) * FF);
                return host;
            };
            const auto ref = capture(baseline);
            compare(ref, capture(fused), M, p);
            std::printf("PARITY M=%d pattern=%d floats=%zu memcmp=0 failures=0\n", M, int(p), ref.size());
        }
    }

    // Each sweep streams 648,806,400 bytes of independent weights alone.
    // Rotate the inputs too, keeping copies and comparisons outside ABBA.
    std::array<Slot, layers> slots;
    for (auto& s : slots) {
        s = make_slot();
        const auto x = inputs(Random, rng);
        q.memcpy(s.x, x.data(), x.size() * sizeof(float)).wait_and_throw();
    }
    auto* a = dev.alloc_dev<float>(layers * 6 * FF);
    auto* b = dev.alloc_dev<float>(layers * 6 * FF);
    for (int M = 1; M <= 6; ++M) {
        const size_t stride = size_t(M) * FF, bytes = layers * stride * sizeof(float);
        auto original = [&](int i) { baseline(slots[i], M, 10.0f, a + i * stride); };
        auto candidate = [&](int i) { fused(slots[i], M, 10.0f, b + i * stride); };
        q.memset(a, 0xff, bytes);
        q.memset(b, 0xff, bytes);
        const auto a1 = sample(q, original);
        const auto b1 = sample(q, candidate);
        const auto b2 = sample(q, candidate);
        const auto a2 = sample(q, original);
        Floats ref(layers * stride), got(layers * stride);
        q.memcpy(ref.data(), a, bytes).wait_and_throw();
        q.memcpy(got.data(), b, bytes).wait_and_throw();
        compare(ref, got, M, -1);
        std::printf("ABBA M=%d slots=%d passes=%d A1_ns=%lld B1_ns=%lld B2_ns=%lld A2_ns=%lld memcmp=0\n",
                    M, layers, passes, a1, b1, b2, a2);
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
