// Diagnostic screen: outputs per subgroup (O) of the fused gate/up/SwiGLU verification kernel at each card count's
// rank-0 feed-forward shard (19,968 / 9,984 / 5,120 outputs). Every O must match the production kernel bit for bit.
// Usage: gate_up_screen GGUF CARD ROUNDS
#include "device.hpp"
#include "xe2_q4k_uniform.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <random>
#include <string>
#include <vector>
using namespace b70;
using namespace b70::q4k_uniform;
using Clock = std::chrono::steady_clock;

template<int M, int O, int WG = 8>
struct GateUpN {
    const uint8_t *G, *U;
    const float* X;
    float* Y;
    int N, K;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }
    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int lane = int(sg.get_local_linear_id());
        const int row = (int(it.get_group(0)) * WG + int(sg.get_group_linear_id())) * O;
        if (row >= N) return;
        const size_t stride = size_t(K / 256) * 36;
        const uint32_t* rows[2 * O];
        #pragma unroll
        for (int o = 0; o < O; ++o) {
            rows[2 * o] = reinterpret_cast<const uint32_t*>(G) + size_t(row + o) * stride;
            rows[2 * o + 1] = reinterpret_cast<const uint32_t*>(U) + size_t(row + o) * stride;
        }
        float acc[2 * O][M] = {};
        dot_rows<M, 2 * O>(rows, X, K, lane, acc);
        #pragma unroll
        for (int o = 0; o < O; ++o) {
            #pragma unroll
            for (int m = 0; m < M; ++m) {
                const float gv = sycl::reduce_over_group(sg, acc[2 * o][m], sycl::plus<float>()) + 0.f;
                const float uv = sycl::reduce_over_group(sg, acc[2 * o + 1][m], sycl::plus<float>()) + 0.f;
                if (!lane) Y[m * N + row + o] = swiglu_value(gv, uv);
            }
        }
    }
};

template<int M>
void launch(sycl::queue& q, int O, const DevWeight& g, const DevWeight& u, const float* x, float* y) {
    constexpr int WG = 8;
    if (O == 0) return launch_gate_up<M>(q, g, u, x, y);
    auto go = [&]<int OO>() {
        q.parallel_for(sycl::nd_range<1>(size_t((g.N + WG * OO - 1) / (WG * OO)) * 16 * WG, 16 * WG),
                       GateUpN<M, OO, WG>{g.ptr, u.ptr, x, y, g.N, g.K});
    };
    if (O == 1) return go.template operator()<1>();
    if (O == 2) return go.template operator()<2>();
    return go.template operator()<4>();
}

template<int M>
void run(sycl::queue& q, const DevWeight& g, const DevWeight& u, int copies, int tp, const float* x, float* y, int rounds) {
    const int arms[4] = {0, 1, 2, 4};
    std::vector<float> gold(size_t(M) * g.N), got(gold.size());
    for (int a : arms) {
        if (g.N % std::max(a, 1)) continue;
        q.memset(y, 0xff, 4 * got.size());
        launch<M>(q, a, g, u, x, y);
        q.memcpy(got.data(), y, 4 * got.size()).wait_and_throw();
        if (!a) gold = got;
        else if (std::memcmp(got.data(), gold.data(), 4 * got.size())) {
            std::fprintf(stderr, "MISMATCH tp%d M=%d O=%d\n", tp, M, a);
            throw std::runtime_error("mismatch");
        }
    }
    std::array<std::vector<double>, 5> t;
    const int reps = std::clamp(int(300000000 / (2 * g.nbytes)), 8, 400);
    for (int r = 0; r < rounds; ++r)
        for (int j = 0; j < 4; ++j) {
            const int a = arms[r % 2 ? 3 - j : j];
            q.wait_and_throw();
            const auto t0 = Clock::now();
            for (int n = 0; n < reps; ++n) {
                DevWeight gg = g, uu = u;
                gg.ptr += g.nbytes * size_t(n % copies);
                uu.ptr += u.nbytes * size_t(n % copies);
                launch<M>(q, a, gg, uu, x, y);
            }
            q.wait_and_throw();
            t[a].push_back(std::chrono::duration<double, std::micro>(Clock::now() - t0).count() / reps);
        }
    std::printf("GATEUP tp%d N=%d M=%d", tp, g.N, M);
    for (int a : arms) {
        std::sort(t[a].begin(), t[a].end());
        std::printf(" %s=%.2fus", a == 0 ? "prod" : a == 1 ? "O1" : a == 2 ? "O2" : "O4", t[a][t[a].size() / 2]);
    }
    std::puts("");
    std::fflush(stdout);
}

int main(int argc, char** argv) try {
    if (argc != 4) throw std::invalid_argument("GGUF CARD ROUNDS");
    const int card = std::stoi(argv[2]), rounds = std::stoi(argv[3]);
    auto d = enumerate_intel_gpus().at(size_t(card));
    sycl::queue q(sycl::context(d), d, sycl::property::queue::in_order{});
    GGUFFile gg(argv[1]);
    auto* x = sycl::malloc_device<float>(8 * 6656, q);
    auto* y = sycl::malloc_device<float>(8 * 19968, q);
    std::mt19937 rng(1222);
    std::vector<float> act(8 * 6656);
    for (float& v : act) v = float(int32_t(rng())) * 1e-9f;
    q.memcpy(x, act.data(), act.size() * 4).wait_and_throw();
    for (int tp : {4, 2, 1}) {
        const int rows = tp == 1 ? 19968 : tp == 2 ? 9984 : 5120;
        auto upload = [&](const std::string& name, int copies) {
            const auto& t = gg.require(name + ".weight");
            DevWeight w;
            w.type = GGML_Q4_K; w.K = int(t.ne[0]); w.N = rows;
            w.row_bytes = size_t(w.K / 256) * 144; w.nbytes = w.row_bytes * rows;
            w.ptr = sycl::malloc_device<uint8_t>(w.nbytes * copies, q);
            for (size_t b = 0; b < w.nbytes; b += size_t(1) << 24)
                q.memcpy(w.ptr + b, t.host_ptr + b, std::min(w.nbytes - b, size_t(1) << 24)).wait_and_throw();
            for (int i = 1; i < copies; ++i) q.memcpy(w.ptr + w.nbytes * i, w.ptr, w.nbytes);
            q.wait_and_throw();
            return w;
        };
        const int copies = int(std::max<size_t>(1, (size_t(150) << 20) / (size_t(rows) * 26 * 144)));
        DevWeight g = upload("blk.0.ffn_gate", copies), u = upload("blk.0.ffn_up", copies);
        run<1>(q, g, u, copies, tp, x, y, rounds);
        run<2>(q, g, u, copies, tp, x, y, rounds);
        run<3>(q, g, u, copies, tp, x, y, rounds);
        run<4>(q, g, u, copies, tp, x, y, rounds);
        run<5>(q, g, u, copies, tp, x, y, rounds);
        run<6>(q, g, u, copies, tp, x, y, rounds);
        run<8>(q, g, u, copies, tp, x, y, rounds);
        sycl::free(g.ptr, q);
        sycl::free(u.ptr, q);
    }
    std::puts("GATEUP_SCREEN_PASS");
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
