// Wave-22Q / Issue #216: standalone LFM3 projection-scale folding parity and Card-5 benchmark.
#include "lfm3_scale_fold.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
size_t checks = 0;
void require(bool ok, const char* what) {
    ++checks;
    if (!ok) throw std::runtime_error(what);
}

[[maybe_unused]] constexpr int kE = 2048;
[[maybe_unused]] constexpr int kHeads = 16;
[[maybe_unused]] constexpr int kHeadDim = 128;
[[maybe_unused]] constexpr float kEps = 1.0e-5f;
[[maybe_unused]] constexpr std::array<int, 4> kMs{1, 32, 128, 256};
constexpr std::array<float, 3> kScales{1.0f, 0.25f, -1.25f};

uint32_t mix(uint32_t x) {
    x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; return x ^ (x >> 16);
}

[[maybe_unused]] float input_bits(uint32_t seed, size_t i) {
    switch (i % 41) {
        case 0: return -0.0f;
        case 1: return std::bit_cast<float>(0x00000001u);  // positive subnormal
        case 2: return std::bit_cast<float>(0x80000001u);  // negative subnormal
        case 3: return std::bit_cast<float>(0x7fc12345u);  // quiet NaN payload
        case 4: return std::numeric_limits<float>::infinity();
        case 5: return -std::numeric_limits<float>::infinity();
        case 6: return 0.0f;
        default: {
            const uint32_t u = mix(seed + static_cast<uint32_t>(i) * 0x9e3779b9u);
            return (static_cast<int>(u % 2001) - 1000) * 0.0001f;
        }
    }
}

void host_checks() {
    require(b70::kLfm3ScaleFoldDefault, "default enabled");
    const std::array<uint32_t, 7> bits{0x80000000u, 0x00000001u, 0x80000001u, 0x7fc12345u,
                                       0x7f800000u, 0xff800000u, 0x3f800000u};
    for (float scale : kScales) for (uint32_t b : bits) {
        const float x = std::bit_cast<float>(b);
        const float expected = (scale == 1.0f) ? x : x * scale;
        const float got = b70::lfm3_scale_fold_detail::scale_preserving_unit(x, scale);
        require(std::memcmp(&expected, &got, sizeof(float)) == 0, "host exact scale");
        const float residual = -0.0f;
        const float ref_sum = residual + expected;
        const float got_sum = residual + got;
        require(std::memcmp(&ref_sum, &got_sum, sizeof(float)) == 0, "host rounded residual");
    }
    const bool enabled = b70::lfm3_scale_fold_env_enabled();
    const char* raw_env = std::getenv("B70_LFM3_SCALE_FOLD");
    const bool expect_off = raw_env && (std::strcmp(raw_env, "0") == 0 || std::strcmp(raw_env, "false") == 0 ||
                                        std::strcmp(raw_env, "FALSE") == 0 || std::strcmp(raw_env, "off") == 0 ||
                                        std::strcmp(raw_env, "OFF") == 0);
    require(enabled == !expect_off, "B70_LFM3_SCALE_FOLD env contract");
    std::printf("HOST checks=%zu failures=0 memcmp=0 default=%d enabled=%d\n", checks,
                b70::kLfm3ScaleFoldDefault ? 1 : 0, enabled ? 1 : 0);
}

#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)
struct W22QBaselineScaleKernel {
    float* x;
    size_t count;
    float scale;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return b70::lfm3_scale_fold_detail::kernel_properties();
    }
    void operator()(sycl::nd_item<1> it) const {
        const size_t i = it.get_global_id(0);
        if (i < count) x[i] *= scale;
    }
};

void baseline_scale(sycl::queue& q, float* x, size_t count, float scale) {
    if (scale == 1.0f) return;
    constexpr int WG = 128;
    const size_t glob = ((count + WG - 1) / WG) * WG;
    q.parallel_for(sycl::nd_range<1>(glob, WG), W22QBaselineScaleKernel{x, count, scale});
}

struct W22QBaselinePostKernel {
    static constexpr int WG = 256;
    const float* op;
    float scale;
    const float* weight;
    float* x;
    int M, E;
    float eps;
    sycl::local_accessor<float, 1> partial;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return b70::lfm3_scale_fold_detail::kernel_properties();
    }
    void operator()(sycl::nd_item<1> it) const {
        const size_t m = it.get_group(0);
        const size_t tid = it.get_local_id(0);
        const size_t width = static_cast<size_t>(E);
        const float* row = op + m * width;
        float ss = 0.0f;
        for (size_t i = tid; i < width; i += WG) {
            const float v = row[i] * scale;
            ss += v * v;
        }
        partial[tid] = ss;
        it.barrier(sycl::access::fence_space::local_space);
        for (size_t st = WG / 2; st > 0; st >>= 1) {
            if (tid < st) partial[tid] += partial[tid + st];
            it.barrier(sycl::access::fence_space::local_space);
        }
        const float inv = sycl::rsqrt(partial[0] / static_cast<float>(E) + eps);
        float* dst = x + m * width;
        for (size_t i = tid; i < width; i += WG) {
            const float v = row[i] * scale;
            dst[i] += weight ? (v * inv * weight[i]) : v;
        }
    }
};

void baseline_post(sycl::queue& q, const float* op, const float* weight, float* x, int M) {
    using Kernel = W22QBaselinePostKernel;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> partial(Kernel::WG, h);
        h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(M) * Kernel::WG, Kernel::WG),
                       Kernel{op, 1.0f, weight, x, M, kE, kEps, partial});
    });
}

struct W22QBaselineGateKernel {
    float* attn;
    const float* gate;
    int M, n_heads, head_dim;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return b70::lfm3_scale_fold_detail::kernel_properties();
    }
    void operator()(sycl::nd_item<1> it) const {
        const size_t count = static_cast<size_t>(M) * n_heads * head_dim;
        const size_t g = it.get_global_id(0);
        if (g >= count) return;
        const float z = gate[g / head_dim];
        attn[g] *= 1.0f / (1.0f + sycl::exp(-z));
    }
};

void baseline_gate(sycl::queue& q, float* attn, const float* gate, int M) {
    constexpr int WG = 128;
    const size_t count = static_cast<size_t>(M) * kHeads * kHeadDim;
    const size_t glob = ((count + WG - 1) / WG) * WG;
    q.parallel_for(sycl::nd_range<1>(glob, WG), W22QBaselineGateKernel{attn, gate, M, kHeads, kHeadDim});
}

struct Dev {
    explicit Dev(sycl::queue& q_) : q(q_) {
        op0 = alloc(kMax); op1 = alloc(kMax); x0 = alloc(kMax); x1 = alloc(kMax);
        weight = alloc(kE); gate0 = alloc(256 * kHeads); gate1 = alloc(256 * kHeads);
    }
    ~Dev() { for (float* p : owned) sycl::free(p, q); }
    float* alloc(size_t n) {
        float* p = sycl::malloc_shared<float>(n, q);
        if (!p) throw std::bad_alloc();
        owned.push_back(p);
        return p;
    }
    static constexpr size_t kMax = static_cast<size_t>(256) * kE;
    sycl::queue& q;
    std::vector<float*> owned;
    float *op0, *op1, *x0, *x1, *weight, *gate0, *gate1;
};

void gpu_parity(sycl::queue& q) {
    Dev d(q);
    size_t output_cases = 0, gate_cases = 0, compared = 0;
    for (int M : kMs) for (int norm = 0; norm < 2; ++norm) for (float scale : kScales) {
        const size_t n = static_cast<size_t>(M) * kE;
        for (size_t i = 0; i < n; ++i) {
            d.op0[i] = input_bits(17 + M + norm * 13, i);
            d.x0[i] = input_bits(91 + M + norm * 7, i * 3 + 1);
        }
        for (int i = 0; i < kE; ++i) d.weight[i] = 0.5f + (i % 17) * 0.03125f;
        std::memcpy(d.op1, d.op0, n * sizeof(float));
        std::memcpy(d.x1, d.x0, n * sizeof(float));
        baseline_scale(q, d.op0, n, scale);
        baseline_post(q, d.op0, norm ? d.weight : nullptr, d.x0, M);
        b70::launch_lfm3_post_norm_residual_fold(q, d.op1, scale, norm ? d.weight : nullptr, d.x1, M, kE, kEps);
        q.wait_and_throw();
        require(std::memcmp(d.x0, d.x1, n * sizeof(float)) == 0, "output fusion 0-ULP");
        std::vector<float> original(n);
        for (size_t i = 0; i < n; ++i) original[i] = input_bits(17 + M + norm * 13, i);
        require(std::memcmp(d.op1, original.data(), n * sizeof(float)) == 0, "fused output leaves op untouched");
        compared += n;
        ++output_cases;
    }
    std::printf("OUTPUT_PARITY cases=%zu memcmp=0 max_ulp_diff=0 norm_and_no_norm=1\n", output_cases);

    for (int M : kMs) for (float scale : kScales) {
        const size_t n = static_cast<size_t>(M) * kE, gn = static_cast<size_t>(M) * kHeads;
        for (size_t i = 0; i < n; ++i) d.op0[i] = 0.25f + input_bits(33 + M, i) * 0.1f;
        for (size_t i = 0; i < gn; ++i) d.gate0[i] = input_bits(77 + M, i);
        std::memcpy(d.op1, d.op0, n * sizeof(float));
        std::memcpy(d.gate1, d.gate0, gn * sizeof(float));
        baseline_scale(q, d.gate0, gn, scale);
        baseline_gate(q, d.op0, d.gate0, M);
        b70::launch_lfm3_attention_gate_fold(q, d.op1, d.gate1, M, kHeads, kHeadDim, scale);
        q.wait_and_throw();
        require(std::memcmp(d.op0, d.op1, n * sizeof(float)) == 0, "gate fusion 0-ULP");
        std::vector<float> original(gn);
        for (size_t i = 0; i < gn; ++i) original[i] = input_bits(77 + M, i);
        require(std::memcmp(d.gate1, original.data(), gn * sizeof(float)) == 0, "fused gate leaves logits untouched");
        compared += n;
        ++gate_cases;
    }
    std::printf("GATE_PARITY cases=%zu memcmp=0 max_ulp_diff=0 scratch_unchanged=1\n", gate_cases);
    std::printf("W22Q_SCALE_FOLD_PARITY cases=%zu compared_values=%zu memcmp=0 max_ulp_diff=0\n",
                output_cases + gate_cases, compared);
}

void output_step(Dev& d, int arm, int M) {
    for (int l = 0; l < 24; ++l) {
        if (arm == 0) {
            baseline_scale(d.q, d.op0, static_cast<size_t>(M) * kE, 0.25f);
            baseline_post(d.q, d.op0, d.weight, d.x0, M);
        } else {
            b70::launch_lfm3_post_norm_residual_fold(d.q, d.op1, 0.25f, d.weight, d.x1, M, kE, kEps);
        }
    }
}

void gate_step(Dev& d, int arm, int M) {
    for (int l = 0; l < 11; ++l) {
        if (arm == 0) {
            baseline_scale(d.q, d.gate0, static_cast<size_t>(M) * kHeads, 0.25f);
            baseline_gate(d.q, d.op0, d.gate0, M);
        } else {
            b70::launch_lfm3_attention_gate_fold(d.q, d.op1, d.gate1, M, kHeads, kHeadDim, 0.25f);
        }
    }
}

void gpu_bench(sycl::queue& q, const std::string& kind, int arm) {
    Dev d(q);
    for (size_t i = 0; i < Dev::kMax; ++i) {
        d.op0[i] = d.op1[i] = 0.001f + (i % 31) * 0.00001f;
        d.x0[i] = d.x1[i] = 0.01f;
    }
    for (int i = 0; i < kE; ++i) d.weight[i] = 1.0f;
    for (int i = 0; i < 256 * kHeads; ++i) d.gate0[i] = d.gate1[i] = (i % 17) * 0.125f - 1.0f;
    q.wait_and_throw();
    for (int M : kMs) {
        auto step = [&] { if (kind == "output") output_step(d, arm, M); else gate_step(d, arm, M); };
        auto t0 = std::chrono::steady_clock::now();
        step(); q.wait_and_throw();
        const double cold = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
        std::array<double, 64> samples{};
        for (double& us : samples) {
            t0 = std::chrono::steady_clock::now();
            step(); q.wait_and_throw();
            us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
        }
        std::sort(samples.begin(), samples.end());
        const double p50 = samples[samples.size() / 2];
        const double p95 = samples[static_cast<size_t>(std::ceil(samples.size() * 0.95)) - 1];
        const int launches = kind == "output" ? (arm == 0 ? 48 : 24) : (arm == 0 ? 22 : 11);
        std::printf("BENCH kind=%s arm=%d M=%d cold_us=%.3f p50_us=%.4f p95_us=%.4f launches=%d\n",
                    kind.c_str(), arm, M, cold, p50, p95, launches);
    }
}

sycl::queue card5_queue() {
    const char* affinity = std::getenv("ZE_AFFINITY_MASK");
    require(affinity && std::strcmp(affinity, "5") == 0, "ZE_AFFINITY_MASK=5 required");
    const sycl::device dev{sycl::gpu_selector_v};
    const auto name = dev.get_info<sycl::info::device::name>();
    const auto pci = dev.get_info<sycl::ext::intel::info::device::pci_address>();
    require(dev.get_backend() == sycl::backend::ext_oneapi_level_zero && pci == "0000:e3:00.0" &&
            name.find("B70") != std::string::npos, "Card 5 B70 required");
    std::printf("DEVICE name=%s pci=%s affinity=%s\n", name.c_str(), pci.c_str(), affinity);
    return sycl::queue(dev, sycl::property::queue::in_order{});
}
#endif
} // namespace

int main(int argc, char** argv) try {
#if defined(B70_SHARED_HOST_ONLY) || defined(B70_XE_LPG)
    (void)argc; (void)argv;
    host_checks();
    return 0;
#else
    if (argc == 1) { host_checks(); return 0; }
    const std::string mode = argv[1];
    sycl::queue q = card5_queue();
    if (mode == "--gpu-parity" && argc == 2) gpu_parity(q);
    else if (mode == "--gpu-bench" && argc == 4 &&
             (std::string(argv[2]) == "output" || std::string(argv[2]) == "gate") &&
             (std::string(argv[3]) == "0" || std::string(argv[3]) == "1"))
        gpu_bench(q, argv[2], std::stoi(argv[3]));
    else throw std::invalid_argument("use --gpu-parity or --gpu-bench output|gate 0|1");
    q.wait_and_throw();
    return 0;
#endif
} catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL: %s\n", e.what());
    return 1;
}
