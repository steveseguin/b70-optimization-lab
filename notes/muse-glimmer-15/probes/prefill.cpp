// Diagnostic for exact Q4_K prefill. Include the local trial branch before the regular model headers.
#include "xe2_gemv.hpp"
#include "xe2_q4k_uniform.hpp"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <random>
#include <vector>
using namespace b70;
using Clock = std::chrono::steady_clock;
struct Case {
    sycl::queue& q;
    const uint8_t* W;
    const float* X;
    float* Y;
    int N, K, C;
    std::string name;
    size_t stride() const { return size_t(N) * (K / 256) * 144; }

    void launch(int arm, int M, int offset) {
        const uint8_t* w = W + offset * stride();
        switch (arm) {
        case 0:
            return launch_gemm_xmx_dpas<GGML_Q4_K, 4, 8>(q, w, X, Y, N, K, M);
        case 1:
            return launch_gemm_xmx_dpas<GGML_Q4_K, 4, 8, false, 1>(q, w, X, Y, N, K, M);
        case 2:
            return launch_gemm_xmx_dpas<GGML_Q4_K, 4, 4, false, 1>(q, w, X, Y, N, K, M);
        case 3:
            return launch_gemm_xmx_dpas<GGML_Q4_K, 4, 2, false, 1>(q, w, X, Y, N, K, M);
        case 4:
            return launch_gemm_xmx_dpas<GGML_Q4_K, 2, 4, false, 1>(q, w, X, Y, N, K, M);
        case 5:
            return launch_gemm_xmx_dpas<GGML_Q4_K, 4, 8, false, 2>(q, w, X, Y, N, K, M);
        case 6:
            return launch_gemm_xmx_dpas<GGML_Q4_K, 4, 4, false, 2>(q, w, X, Y, N, K, M);
        case 7:
            return launch_gemm_xmx_dpas<GGML_Q4_K, 4, 2, false, 2>(q, w, X, Y, N, K, M);
        case 8:
            return launch_gemm_xmx_dpas<GGML_Q4_K, 2, 4, false, 2>(q, w, X, Y, N, K, M);
        default:
            throw std::invalid_argument("arm");
        }
    }
    void run(int M, bool measure) {
        constexpr int arms = 9;
        const size_t elements = size_t(N) * M;
        std::vector<float> gold(elements), z(elements);
        for (int arm = 0; arm < arms; ++arm) {
            q.memset(Y, 255, elements * 4);
            launch(arm, M, 0);
            q.memcpy(z.data(), Y, elements * 4).wait_and_throw();
            if (!arm) {
                for (float v : z)
                    if (!std::isfinite(v))
                        throw std::runtime_error("nonfinite or missing ref");
                gold = z;
            } else if (std::memcmp(z.data(), gold.data(), elements * 4)) {
                for (size_t i = 0; i < elements; ++i)
                    if (std::memcmp(&z[i], &gold[i], 4)) {
                        std::fprintf(stderr, "mismatch %s M=%d arm=%d at %zu got %a expected %a\n",
                                     name.c_str(), M, arm, i, z[i], gold[i]);
                        throw std::runtime_error("operator mismatch");
                    }
            }
        }
        std::printf("PFBENCH %s %d %d M%d exact=%zu", name.c_str(), N, K, M, 8 * elements);
        if (measure) {
            std::array<std::vector<double>, arms> ns;
            int reps = std::clamp(int(400000000 / stride()), 3, 20);
            for (int cycle = 0; cycle < 6; ++cycle) {
                for (int a = 0; a < arms; ++a) {
                    int arm = cycle % 2 == 0 ? a : arms - 1 - a;
                    auto t0 = Clock::now();
                    for (int i = 0; i < reps; ++i)
                        launch(arm, M, i % C);
                    q.wait_and_throw();
                    ns[arm].push_back(std::chrono::duration<double, std::micro>(Clock::now() - t0).count() /
                                      reps);
                }
            }
            for (int a = 0; a < arms; ++a) {
                std::sort(ns[a].begin(), ns[a].end());
                std::printf(" %d=%.2f", a, (ns[a][2] + ns[a][3]) * 0.5);
            }
        }
        std::puts("");
        std::fflush(stdout);
    }
};
int main(int argc, char** argv) try {
    if (argc < 3 || argc > 4)
        return 1;
    const auto devs = enumerate_intel_gpus();
    const auto card = size_t(std::stoi(argv[2]));
    if (card >= devs.size())
        return 2;
    sycl::queue q(devs[card], sycl::property::queue::in_order{});
    GGUFFile g(argv[1]);
    auto W = sycl::malloc_device<uint8_t>(size_t(512) << 20, q);
    auto X = sycl::malloc_device<float>(19968 * 256, q);
    auto Y = sycl::malloc_device<float>(19968 * 256, q);
    if (!W || !X || !Y)
        throw std::bad_alloc();
    std::mt19937 rng(61214);
    std::vector<float> x(19968 * 256);
    for (float& v : x)
        v = float(int32_t(rng())) / 1000000000.0f;
    q.memcpy(X, x.data(), x.size() * sizeof(float)).wait_and_throw();
    for (const std::string name : {"ffn_gate", "ffn_down", "attn_q", "attn_k", "attn_output"}) {
        const auto& t = g.require("blk.0." + name + ".weight");
        if (t.type != GGML_Q4_K)
            throw std::runtime_error("Q4_K required");
        int n = int(t.ne[1]), k = int(t.ne[0]);
        size_t bytes = size_t(n) * k / 256 * 144;
        int copies = std::max(1, int(160000000 / bytes));
        if (bytes * copies > size_t(512) << 20 || bytes != t.nbytes)
            throw std::runtime_error("size");
        for (size_t j = 0; j < t.nbytes; j += 144) {
            uint32_t h[3];
            std::memcpy(h, t.host_ptr + j + 4, 12);
            if (!q4k_uniform::uniform(h[0], h[1], h[2]))
                throw std::runtime_error("not a uniform block");
        }
        constexpr size_t tile = 16 << 20;
        for (size_t o = 0; o < bytes; o += tile)
            q.memcpy(W + o, t.host_ptr + o, std::min(tile, bytes - o)).wait_and_throw();
        for (int i = 1; i < copies; ++i)
            q.memcpy(W + bytes * i, W, bytes);
        q.wait_and_throw();
        std::vector<int> dims{n, n / 2};
        if (name == "ffn_gate") {
            dims.push_back(5120);
            dims.push_back(4864);
        } else if (name != "attn_k")
            dims.push_back(n / 4);
        for (int d : dims)
            for (int m : {33, 64, 127, 188, 256}) {
                Case c{q, W, X, Y, d, k, copies * n / d, name};
                c.run(m, argc == 4);
            }
    }
    sycl::free(Y, q);
    sycl::free(X, q);
    sycl::free(W, q);
    std::puts("Q4PF_PASS");
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
