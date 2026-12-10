// Standalone Gemma 4 PLE prepare parity gate; does not load a model.
// Example: icpx -std=c++20 -O2 -fsycl -ffp-contract=off -fsycl-targets=intel_gpu_bmg_g31
//          tests/test_gemma4_ple_prefix_gpu.cpp -o /tmp/gemma-ple-prefix (one command, from b70-engine/).
// Use the normal PCI-order device mask for the intended single B70.
#include "../src/models/gemma4_ple_ops.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
bool same(float a, float b) {
    return std::bit_cast<uint32_t>(a) == std::bit_cast<uint32_t>(b) ||
           (std::isnan(a) && std::isnan(b));
}

size_t check(sycl::queue& q, int full, int live, int M, std::mt19937& rng) {
    constexpr int E = 256;
    constexpr float eps = 0.001f, inv_sqrt2 = 0.7071067811865475f, root_e = 16.0f;
    const float poison = std::bit_cast<float>(0x7fc0c0deu);
    const uint32_t poison_bits = std::bit_cast<uint32_t>(poison);
    const size_t n = static_cast<size_t>(M) * full * E;
    const size_t keep = static_cast<size_t>(M) * live * E;
    std::vector<float> proj(n), tok(n), short_tok(keep), weight(E);
    std::vector<float> ref(n + E, poison), got(n + E, poison);
    std::uniform_real_distribution<float> draw(-2.0f, 2.0f);
    for (auto& x : weight) x = draw(rng);
    for (int m = 0; m < M; ++m) for (int l = 0; l < full; ++l) for (int j = 0; j < E; ++j) {
        const size_t idx = (static_cast<size_t>(m) * full + l) * E + j;
        proj[idx] = l < live ? draw(rng) : poison;
        tok[idx] = l < live ? draw(rng) : poison;
        // Separate rows for zeros and nonfinite controls; finite rows must match bits.
        if (l == 0 && j == 0) { proj[idx] = -0.0f; tok[idx] = 0.0f; }
        if (l == 1 && j == 17) proj[idx] = std::numeric_limits<float>::infinity();
        if (l == 2 && j == 33) tok[idx] = std::numeric_limits<float>::quiet_NaN();
        if (l < live) short_tok[(static_cast<size_t>(m) * live + l) * E + j] = tok[idx];
    }
    std::vector<float*> allocs;
    auto alloc = [&](size_t count) {
        float* x = sycl::malloc_device<float>(count, q);
        if (!x) throw std::runtime_error("device allocation failed");
        allocs.push_back(x);
        return x;
    };
    auto release = [&] { for (auto* p : allocs) sycl::free(p, q); };
    auto upload = [&](float* p, const auto& host) { q.memcpy(p, host.data(), host.size() * sizeof(float)); };
    try {
        allocs.reserve(6);
        auto *p = alloc(n), *t = alloc(n), *s = alloc(keep), *w = alloc(E);
        auto *ref_d = alloc(ref.size()), *got_d = alloc(got.size());
        upload(p, proj); upload(t, tok); upload(s, short_tok); upload(w, weight);
        upload(ref_d, ref); upload(got_d, got);
        b70::launch_gemma4_ple_prepare_local(q, p, t, w, ref_d, M, full, E, eps, inv_sqrt2, root_e);
        b70::launch_gemma4_ple_prepare_local<true>(q, p, s, w, got_d, M, live, E, eps, inv_sqrt2, root_e, full);
        q.memcpy(ref.data(), ref_d, ref.size() * sizeof(float));
        q.memcpy(got.data(), got_d, got.size() * sizeof(float));
        q.wait_and_throw();
    } catch (...) {
        try { q.wait(); } catch (...) {}
        release();
        throw;
    }
    release();
    for (size_t i = 0; i < keep; ++i) {
        const size_t layer = i / (static_cast<size_t>(M) * E);
        if (!same(ref[i], got[i]) || (layer > 2 && !std::isfinite(ref[i]))) {
            std::cerr << "M=" << M << " full=" << full << " live=" << live << " index=" << i << '\n';
            throw std::runtime_error("prefix differs from full prepare");
        }
    }
    for (size_t i = keep; i < got.size(); ++i) {
        if (std::bit_cast<uint32_t>(got[i]) != poison_bits)
            throw std::runtime_error("prefix wrote dead rows");
    }
    return keep;
}
}

int main() {
    try {
        sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order{});
        std::cout << "device: " << q.get_device().get_info<sycl::info::device::name>() << '\n';
        std::mt19937 rng(0x239243u);
        size_t count = 0;
        for (const auto& [full, live] : {std::array<int, 2>{35, 15}, {42, 24}})
            for (int M : {1, 7, 8, 15, 16, 17, 32, 33, 255, 256})
                count += check(q, full, live, M, rng);
        std::cout << "PASS: " << count << " active FP32 values (NaN by classification), dead rows unchanged\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << '\n';
        return 1;
    }
}
