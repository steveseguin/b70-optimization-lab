// Standalone B70 canary: compare the production old and new kernels directly.
#include "../src/models/gemma4_shared_kv_ops.hpp"
#include "../../shared/xe2_ops.hpp"

#include <algorithm>
#include <bit>
#include <cstdint>
#include <iostream>
#include <new>
#include <random>
#include <stdexcept>

namespace {
template<class T> struct Shared {
    Shared(sycl::queue& q, std::size_t n) : q(q), ptr(sycl::malloc_shared<T>(n, q)) {
        if (!ptr) throw std::bad_alloc();
    }
    ~Shared() { sycl::free(ptr, q); }
    Shared(const Shared&) = delete;
    Shared& operator=(const Shared&) = delete;
    sycl::queue& q;
    T* ptr;
};
}

int main() {
    try {
        sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order{});
        constexpr float eps = 1.0e-6f;
        constexpr std::size_t guard = 32;
        constexpr float sentinel = -321.03125f;
        std::mt19937 rng(420);
        std::uniform_real_distribution<float> sample(-2.0f, 2.0f);
        std::size_t compared = 0, negative = 0;
        for (int dim : {256, 512, 1024}) {
            Shared<float> w(q, dim);
            for (int j = 0; j < dim; ++j) w.ptr[j] = 0.25f + j * (1.0f / dim);
            for (int heads : {1, 2, 4}) {
                for (int M : {1, 3, 8, 17, 32, 255, 256}) {
                    std::size_t n = static_cast<std::size_t>(M) * heads * dim;
                    Shared<float> k0(q, n + 2 * guard), v0(q, n + 2 * guard);
                    Shared<float> k1(q, n + 2 * guard), v1(q, n + 2 * guard);
                    for (auto p : {k0.ptr, v0.ptr, k1.ptr, v1.ptr})
                        std::fill_n(p, n + 2 * guard, sentinel);
                    for (std::size_t j = 0; j < n; ++j) {
                        const float x = ((j / dim) % 7 == 0)
                            ? (j % 2 ? -0.0f : 0.0f) : sample(rng);
                        k0.ptr[guard + j] = k1.ptr[guard + j] = x;
                    }
                    const float* weight = M % 2 && M != 1 ? nullptr : w.ptr;
                    try {
                        q.memcpy(v0.ptr + guard, k0.ptr + guard, n * sizeof(float));
                        b70::launch_head_rmsnorm(q, k0.ptr + guard, weight, M, heads, dim, eps);
                        b70::launch_head_rmsnorm(q, v0.ptr + guard, nullptr, M, heads, dim, eps);
                        b70::launch_gemma4_shared_kv_rmsnorm(
                            q, k1.ptr + guard, v1.ptr + guard, weight, M, heads, dim, eps);
                        q.wait_and_throw();
                    } catch (...) {
                        try { q.wait(); } catch (...) {}
                        throw;
                    }
                    for (std::size_t j = 0; j < n + 2 * guard; ++j) {
                        const auto bits = [](float x) { return std::bit_cast<std::uint32_t>(x); };
                        if (j < guard || j >= guard + n) {
                            if (bits(k0.ptr[j]) != bits(sentinel) || bits(v0.ptr[j]) != bits(sentinel)
                                || bits(k1.ptr[j]) != bits(sentinel) || bits(v1.ptr[j]) != bits(sentinel))
                                throw std::runtime_error("Guard overwritten");
                            continue;
                        }
                        if (bits(k0.ptr[j]) != bits(k1.ptr[j]) || bits(v0.ptr[j]) != bits(v1.ptr[j])) {
                            std::cerr << "Mismatch D=" << dim << " H=" << heads << " M=" << M
                                      << " element=" << j - guard << '\n';
                            return 1;
                        }
                        if (weight) negative += bits(k0.ptr[j]) != bits(v0.ptr[j]);
                        else if (bits(k1.ptr[j]) != bits(v1.ptr[j]))
                            throw std::runtime_error("Unit K/V weights diverged");
                        compared += 2;
                    }
                }
            }
        }
        if (negative == 0) throw std::runtime_error("Nontrivial K/V scaling control did not differ");
        std::cout << compared << " raw-bit comparisons passed; " << negative
                  << " values reject weighted K as V\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
