// Windows-only. Compare the automatic Gemma 4 Q8_0 path to the stock Xe-LPG dispatcher.
// Each case has separate output guards and four synchronized ABBA timing samples.
#include "xe_lpg_gemma_dispatch.hpp"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace b70;
using gemma_xe1::Profile;

static void check(sycl::queue& q, Profile profile, int n, int k) {
    std::mt19937 rng(709 + n + k);
    const size_t stride = ggml_row_bytes(GGML_Q8_0, k);
    std::vector<uint8_t> weights(n * stride);
    for (auto& v : weights) v = uint8_t(rng());
    // Finite signed half scales, including both signs of zero and small magnitudes.
    for (size_t off = 0; off < weights.size(); off += 34) {
        weights[off + 1] = uint8_t((weights[off + 1] & 0x80) | ((off / 34) % 56));
        if (off % (56 * 34) == 0) weights[off] = 0;
    }
    std::vector<float> input(256 * k);
    for (auto& v : input) v = std::uniform_real_distribution<float>(-2, 2)(rng);
    auto w = sycl::malloc_device<uint8_t>(weights.size(), q);
    auto x = sycl::malloc_device<float>(input.size(), q);
    constexpr int guard = 32;
    auto storage = sycl::malloc_device<float>(256 * n + 2 * guard, q);
    if (!w || !x || !storage) throw std::bad_alloc();
    auto y = storage + guard;
    q.memcpy(w, weights.data(), weights.size());
    q.memcpy(x, input.data(), input.size() * sizeof(float)).wait_and_throw();
    DevWeight weight{w, GGML_Q8_0, n, k, 1, stride, weights.size(), weights.size()};
    auto reject = [&](DevWeight bad, int m) {
        if (gemma_xe1::try_project(profile, q, bad, x, y, n, k, m))
            throw std::runtime_error("unexpected dispatch");
    };
    {
        VerifyScope verify;
        reject(weight, 32);
    }
    auto bad = weight;
    bad.type = GGML_Q4_K;
    reject(bad, 32);
    bad = weight;
    bad.n_experts = 2;
    reject(bad, 32);
    bad = weight;
    --bad.row_bytes;
    reject(bad, 32);
    bad = weight;
    --bad.nbytes;
    reject(bad, 32);
    bad = weight;
    --bad.N;
    reject(bad, 32);
    for (int m : {1, 2, 7, 257}) reject(weight, m);
    for (int m : {8, 9, 15, 16, 17, 24, 31, 32, 33, 37, 71, 255, 256}) {
        int r = gemma_xe1::rows(profile, n, k, m);
        if (!r) throw std::runtime_error("no policy for listed Gemma shape");
        auto launch = [&](bool tiled) {
            if (!tiled) return launch_gemm(q, GGML_Q8_0, w, x, y, n, k, m);
            if (!gemma_xe1::try_project(profile, q, weight, x, y, n, k, m))
                throw std::runtime_error("failed dispatch");
        };
        std::vector<float> ref(n * m + 2 * guard), got(ref.size());
        for (auto* dst : {&ref, &got}) {
            q.fill(storage, -999999.f, ref.size());
            launch(dst == &got);
            q.memcpy(dst->data(), storage, ref.size() * sizeof(float)).wait_and_throw();
            for (int j = 0; j < guard; ++j)
                if ((*dst)[j] != -999999.f || (*dst)[n * m + guard + j] != -999999.f)
                    throw std::runtime_error("output guard overwritten");
        }
        if (std::memcmp(ref.data(), got.data(), ref.size() * sizeof(float)))
            throw std::runtime_error("different projection bits");
        std::printf("%d,%d,%d,%d", n, k, m, r);
        for (bool tiled : {false, true, true, false}) {
            auto start = std::chrono::steady_clock::now();
            launch(tiled);
            q.wait_and_throw();
            auto us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start);
            std::printf(",%.3f", us.count());
        }
        std::puts("");
        std::fflush(stdout);
    }
    sycl::free(storage, q);
    sycl::free(x, q);
    sycl::free(w, q);
}

int main() {
    sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order{});
    const auto a = gemma_xe1::select(q.get_device(), 42, 2560, true);
    const auto b = gemma_xe1::select(q.get_device(), 48, 3840, false);
    if (a != Profile::e4b || b != Profile::g12b)
        throw std::runtime_error("expected automatic Xe-LPG 265K dispatch with default settings");
    for (const char* name : {"B70_XE_LPG_FULL_TILES", "B70_XE_LPG_GEMMA_TILES"}) {
        if (_putenv_s(name, "0") ||
            gemma_xe1::select(q.get_device(), 42, 2560, true) != Profile::fallback ||
            gemma_xe1::select(q.get_device(), 48, 3840, false) != Profile::fallback ||
            _putenv_s(name, ""))
            throw std::runtime_error("failed Gemma tile opt-out");
    }
    std::puts("n,k,m,rows,baseline1_us,tiled1_us,tiled2_us,baseline2_us");
    for (int n : {512, 1024, 2048, 4096, 10240, 20480}) check(q, a, n, 2560);
    for (int k : {2048, 4096, 10240}) check(q, a, 2560, k);
    for (int n : {2048, 4096, 8192, 15360, 30720}) check(q, b, n, 3840);
    for (int k : {4096, 8192, 15360}) check(q, b, 3840, k);
}
