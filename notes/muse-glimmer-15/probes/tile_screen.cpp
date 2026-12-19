// Diagnostic screen: row tile R of the production per-layer Glimmer kernels (shared Q/K/V/gate launch, attention
// output, feed-forward down and the output head) at each card count's rank-0 shard. Every R must match R=1 bit for bit.
// Usage: tile_screen GGUF CARD ROUNDS (the note ran M=1..5 and M=5..8 as two builds; see the data record)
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
using Clock = std::chrono::steady_clock;

template<int M, int R>
void four(sycl::queue& q, const DevWeight (&w)[4], const float* x, float* const (&y)[4]) {
    constexpr int WG = 8;
    int g[5] = {0};
    for (int j = 0; j < 4; ++j) g[j + 1] = g[j] + (w[j].N + WG * R - 1) / (WG * R);
    q.parallel_for(sycl::nd_range<1>(size_t(g[4]) * 16 * WG, 16 * WG),
                   q4k_uniform::UniformQ4K4<M, R, WG>{w[0].ptr, w[1].ptr, w[2].ptr, w[3].ptr, y[0], y[1], y[2], y[3],
                                                      w[0].N, w[1].N, w[2].N, w[3].N, g[1], g[2], g[3], x, w[0].K});
}

struct Kernel { std::string name; int tp; DevWeight w[4]; int count; int per_layer; int copies = 1; };
Kernel at(const Kernel& k, int i) {
    Kernel c = k;
    for (int j = 0; j < k.count; ++j) c.w[j].ptr = k.w[j].ptr + k.w[j].nbytes * size_t(i % k.copies);
    return c;
}

template<int M>
void launch(sycl::queue& q, const Kernel& k, int R, const float* x, float* const (&y)[4]) {
    if (k.count == 4) {
        if (R == 1) return four<M, 1>(q, k.w, x, y);
        if (R == 2) return four<M, 2>(q, k.w, x, y);
        return four<M, 4>(q, k.w, x, y);
    }
    const auto& w = k.w[0];
    if (R == 1) return q4k_uniform::launch<M, 1>(q, w.ptr, x, y[0], w.N, w.K);
    if (R == 2) return q4k_uniform::launch<M, 2>(q, w.ptr, x, y[0], w.N, w.K);
    return q4k_uniform::launch<M, 4>(q, w.ptr, x, y[0], w.N, w.K);
}

int production_r(const Kernel& k, int M) {
    if (k.count == 4) {
        bool even = true;
        for (const auto& w : k.w) even &= w.N % 2 == 0;
        return M <= 4 && even ? 2 : 1;
    }
    return M <= 4 && k.w[0].N >= 4096 && k.w[0].N % 2 == 0 ? 2 : 1;
}

template<int M>
void run(sycl::queue& q, const Kernel& k, const float* x, float* const (&y)[4], int rounds,
         std::array<std::array<double, 3>, 4>& total) {
    std::vector<int> rs;
    for (int R : {1, 2, 4}) {
        bool ok = true;
        for (int j = 0; j < k.count; ++j) ok &= k.w[j].N % R == 0;
        if (ok) rs.push_back(R);
    }
    std::vector<std::vector<float>> gold(k.count);
    for (int R : rs) {
        for (int j = 0; j < k.count; ++j) q.memset(y[j], 0xff, size_t(4) * M * k.w[j].N);
        launch<M>(q, k, R, x, y);
        q.wait_and_throw();
        for (int j = 0; j < k.count; ++j) {
            std::vector<float> got(size_t(M) * k.w[j].N);
            q.memcpy(got.data(), y[j], got.size() * 4).wait_and_throw();
            if (R == 1) gold[j] = got;
            else if (std::memcmp(got.data(), gold[j].data(), got.size() * 4)) {
                std::fprintf(stderr, "MISMATCH %s tp%d M=%d R=%d\n", k.name.c_str(), k.tp, M, R);
                throw std::runtime_error("mismatch");
            }
        }
    }
    std::array<std::vector<double>, 5> t;
    size_t bytes = 0;
    for (int j = 0; j < k.count; ++j) bytes += k.w[j].nbytes;
    const int reps = std::clamp(int(300000000 / bytes), 8, 400);
    for (int r = 0; r < rounds; ++r)
        for (size_t i = 0; i < rs.size(); ++i) {
            const int R = rs[r % 2 ? rs.size() - 1 - i : i];
            q.wait_and_throw();
            const auto t0 = Clock::now();
            for (int n = 0; n < reps; ++n) launch<M>(q, at(k, n), R, x, y);
            q.wait_and_throw();
            t[R].push_back(std::chrono::duration<double, std::micro>(Clock::now() - t0).count() / reps);
        }
    std::printf("KERNEL %-6s tp%d M=%d prodR=%d", k.name.c_str(), k.tp, M, production_r(k, M));
    double med[5] = {0, 0, 0, 0, 0};
    for (int R : rs) {
        std::sort(t[R].begin(), t[R].end());
        med[R] = t[R][t[R].size() / 2];
        std::printf(" R%d=%.2fus", R, med[R]);
    }
    std::puts("");
    std::fflush(stdout);
    const int ri = M == 1 ? 0 : M == 3 ? 1 : M == 4 ? 2 : M == 5 ? 3 : -1;
    if (ri < 0) return;
    double best = 1e30;
    for (int R : rs) best = std::min(best, med[R]);
    total[ri][0] += k.per_layer * med[production_r(k, M)];
    total[ri][1] += k.per_layer * best;
    total[ri][2] += k.per_layer * med[1];
}

int main(int argc, char** argv) try {
    if (argc != 4) throw std::invalid_argument("GGUF CARD ROUNDS");
    const int card = std::stoi(argv[2]), rounds = std::stoi(argv[3]);
    auto d = enumerate_intel_gpus().at(size_t(card));
    sycl::queue q(sycl::context(d), d, sycl::property::queue::in_order{});
    GGUFFile gg(argv[1]);
    auto* x = sycl::malloc_device<float>(8 * 19968, q);
    float* y[4];
    for (auto*& p : y) p = sycl::malloc_device<float>(8 * 202048, q);
    std::mt19937 rng(1221);
    std::vector<float> act(8 * 19968);
    for (float& v : act) v = float(int32_t(rng())) * 1e-9f;
    q.memcpy(x, act.data(), act.size() * 4).wait_and_throw();
    auto upload = [&](const std::string& name, int rows) {
        const auto& t = gg.require(name + ".weight");
        if (t.type != GGML_Q4_K || int(t.ne[1]) < rows) throw std::runtime_error("geometry " + name);
        DevWeight w;
        w.type = GGML_Q4_K;
        w.K = int(t.ne[0]);
        w.N = rows;
        w.row_bytes = size_t(w.K / 256) * 144;
        w.nbytes = w.row_bytes * rows;
        const int copies = int(std::max<size_t>(1, (size_t(300) << 20) / w.nbytes));
        w.ptr = sycl::malloc_device<uint8_t>(w.nbytes * copies, q);
        for (size_t b = 0; b < w.nbytes; b += size_t(1) << 24)
            q.memcpy(w.ptr + b, t.host_ptr + b, std::min(w.nbytes - b, size_t(1) << 24)).wait_and_throw();
        for (int i = 1; i < copies; ++i) q.memcpy(w.ptr + w.nbytes * i, w.ptr, w.nbytes);
        q.wait_and_throw();
        return w;
    };
    for (int tp : {1, 2, 4}) {
        const int qd = 4096 / tp, kv = tp == 1 ? 256 : 128, ff = tp == 1 ? 19968 : tp == 2 ? 9984 : 5120;
        std::vector<Kernel> ks;
        ks.push_back({"qkvg", tp, {upload("blk.0.attn_q", qd), upload("blk.0.attn_k", kv), upload("blk.0.attn_v", kv),
                                   upload("blk.0.attn_gate", qd)}, 4, 52});
        ks.push_back({"wo", tp, {upload("blk.0.attn_output", 6656 / tp)}, 1, 52});
        ks.push_back({"down", tp, {upload("blk.0.ffn_down", 6656 / tp)}, 1, 52});
        ks.push_back({"head", tp, {upload("output", 202048 / tp)}, 1, 1});
        (void)ff;
        for (auto& k : ks) {
            k.copies = 1 << 30;
            for (int j = 0; j < k.count; ++j) k.copies = std::min<int>(k.copies, int(std::max<size_t>(1, (size_t(300) << 20) / k.w[j].nbytes)));
        }
        std::array<std::array<double, 3>, 4> total{};
        for (const auto& k : ks) {
            run<1>(q, k, x, y, rounds, total);
            run<2>(q, k, x, y, rounds, total);
            run<3>(q, k, x, y, rounds, total);
            run<4>(q, k, x, y, rounds, total);
            run<5>(q, k, x, y, rounds, total);
            run<6>(q, k, x, y, rounds, total);
            run<7>(q, k, x, y, rounds, total);
            run<8>(q, k, x, y, rounds, total);
        }
        const int ms[4] = {1, 3, 4, 5};
        for (int i = 0; i < 4; ++i)
            std::printf("SUM tp%d M=%d production=%.3fms best=%.3fms(%+.1f%%) r1=%.3fms(%+.1f%%)\n", tp, ms[i],
                        total[i][0] / 1000, total[i][1] / 1000, 100 * (total[i][1] / total[i][0] - 1),
                        total[i][2] / 1000, 100 * (total[i][2] / total[i][0] - 1));
        for (auto& k : ks)
            for (int j = 0; j < k.count; ++j) sycl::free(k.w[j].ptr, q);
    }
    std::puts("LAYER_TILE_SCREEN_PASS");
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
