// Compare the Xe-LPG dispatcher with the original SIMD16 loop, including
// odd output widths, partial tiles, bias and accumulation. Compile with -DB70_XE_LPG=1.
#ifndef B70_XE_LPG
#error "Build this test for Xe-LPG"
#endif
#include "platform.hpp"
#include "xe2_gemv.hpp"
#include <cstdio>
#include <cstring>
#include <random>

using namespace b70;

template<uint32_t Type>
void check(sycl::queue& q, int N, int K) {
    std::mt19937 rng(709 + Type);
    std::vector<uint8_t> weights(size_t(N) * ggml_row_bytes(Type, K));
    for (auto& b : weights) b = uint8_t(rng());
    // Finite, signed, nontrivial half scales. Also set dmin for Q4_K.
    for (size_t i = 0; i < weights.size(); i += Type == GGML_Q8_0 ? 34 : 144) {
        weights[i + 1] = uint8_t((rng() & 0x83) | 0x20);
        if constexpr (Type == GGML_Q4_K) weights[i + 3] = uint8_t((rng() & 3) | 0x24);
    }
    constexpr int max_rows = 33;
    std::vector<float> input(max_rows*K), bias(N), initial(max_rows*N + 16), ref(initial), got(initial);
    for (auto v : {&input, &bias, &initial})
        for (float& x : *v) x = std::uniform_real_distribution<float>(-1, 1)(rng);

    auto* w = sycl::malloc_device<uint8_t>(weights.size(), q);
    auto* x = sycl::malloc_device<float>(input.size(), q);
    auto* b = sycl::malloc_device<float>(N, q);
    auto* y = sycl::malloc_device<float>(initial.size(), q);
    if (!w || !x || !b || !y) throw std::bad_alloc();
    q.memcpy(w, weights.data(), weights.size());
    q.memcpy(x, input.data(), input.size()*sizeof(float));
    q.memcpy(b, bias.data(), N*sizeof(float));
    for (int m : {1, 2, 7, 8, 9, 16, 17, 32, max_rows}) {
        for (int mode = 0; mode < 4; ++mode) {
            const float* bv = (mode & 1) ? b : nullptr;
            const bool add = mode & 2;
            const size_t bytes = initial.size()*sizeof(float);
            q.memcpy(y, initial.data(), bytes);
            for (int off = 0; off < m; off += 8)
                launch_gemm_typed<Type, 8>(q, w, x + off*K, y + off*N, N, K, std::min(m-off, 8), bv, add);
            q.memcpy(ref.data(), y, bytes);
            q.memcpy(y, initial.data(), bytes);
            launch_gemm(q, Type, w, x, y, N, K, m, bv, add);
            q.memcpy(got.data(), y, bytes).wait_and_throw();
            if (std::memcmp(ref.data(), got.data(), bytes)) {
                std::fprintf(stderr, "Mismatch type=%u N=%d K=%d M=%d mode=%d\n", Type, N, K, m, mode);
                throw std::runtime_error("Xe-LPG projection mismatch");
            }
        }
    }
    sycl::free(y, q);
    sycl::free(b, q);
    sycl::free(x, q);
    sycl::free(w, q);
    std::printf("PASS type=%u N=%d K=%d (36 exact comparisons)\n", Type, N, K);
}

int main() {
    if (!env_flag("B70_XE_LPG_Q8_R4", true) || !env_flag("B70_XE_LPG_FULL_TILES", true))
        throw std::runtime_error("Clear Xe-LPG optimization overrides before running this test");
    sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order{});
    for (int k : {256, 2560, 3840, 10240, 15360}) check<GGML_Q8_0>(q, 67, k);
    for (int k : {256, 6656, 19968}) check<GGML_Q4_K>(q, 65, k);
}
