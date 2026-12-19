// Diagnostic exactness + timing probe for Glimmer's shared-launch Q4_K verification kernels.
// Usage: multi GGUF CARD [ROUNDS]
// 1. On real Glimmer weights (first and last layer) at the per-card shapes of one, two
//    and four cards, M = 1..8: Q, K, V and gate projections in one launch must equal four
//    production launches, and gate/up/SwiGLU in one launch must equal two production
//    launches plus launch_swiglu, byte for byte.
// 2. SwiGLU expression: swiglu_value in a 16-lane kernel against launch_swiglu over
//    2^24 gate/up pairs.
// 3. Times 52 layers of each pair of paths at M = 1 and 4 (alternating rounds,
//    weights cycled through copies larger than the cache). Diagnostic only.
#include "device.hpp"
#include "xe2_ops.hpp"
#include "xe2_q4k_uniform.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <random>
#include <string>
#include <vector>

using namespace b70;
using Clock = std::chrono::steady_clock;

namespace {
struct Swiglu16 {
    const float *g, *u;
    float* y;
    size_t n;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }
    void operator()(sycl::nd_item<1> it) const {
        const size_t i = it.get_global_id(0);
        if (i < n) y[i] = q4k_uniform::swiglu_value(g[i], u[i]);
    }
};

struct Mat {
    std::string name;
    int n, k;
    size_t bytes;
    uint8_t* dev;  // copies back to back
    int copies;
    DevWeight slice(int tp, int copy) const {
        DevWeight w;
        w.ptr = dev + size_t(copy % copies) * bytes;
        w.type = GGML_Q4_K;
        w.N = n / tp;
        w.K = k;
        w.row_bytes = size_t(k / 256) * 144;
        w.nbytes = w.row_bytes * w.N;
        return w;
    }
};

void same(sycl::queue& q, const float* a, const float* b, size_t n, const std::string& what) {
    std::vector<float> x(n), y(n);
    q.memcpy(x.data(), a, n * 4);
    q.memcpy(y.data(), b, n * 4).wait_and_throw();
    for (float v : x)
        if (!std::isfinite(v)) throw std::runtime_error("nonfinite reference " + what);
    if (std::memcmp(x.data(), y.data(), n * 4)) {
        for (size_t i = 0; i < n; ++i)
            if (std::memcmp(&x[i], &y[i], 4)) {
                std::fprintf(stderr, "MISMATCH %s at %zu: %a vs %a\n", what.c_str(), i, x[i], y[i]);
                break;
            }
        throw std::runtime_error("mismatch " + what);
    }
}
}  // namespace

int main(int argc, char** argv) try {
    if (argc < 3 || argc > 4) throw std::invalid_argument("GGUF CARD [ROUNDS]");
    const int card = std::stoi(argv[2]), rounds = argc > 3 ? std::stoi(argv[3]) : 10;
    auto d = enumerate_intel_gpus().at(size_t(card));
    sycl::queue q(sycl::context(d), d, sycl::property::queue::in_order{});
    GGUFFile gg(argv[1]);
    constexpr int E = 6656, FF = 19968, Q = 4096, KV = 256;
    auto* x = sycl::malloc_device<float>(8 * FF, q);
    auto* ys = sycl::malloc_device<float>(16 * 8 * FF, q);
    if (!x || !ys) throw std::bad_alloc();
    std::mt19937 rng(1219);
    {
        std::vector<float> act(8 * FF);
        for (float& v : act) v = float(int32_t(rng())) * 1e-9f;
        q.memcpy(x, act.data(), act.size() * 4).wait_and_throw();
    }
    float* y[16];
    for (int i = 0; i < 16; ++i) y[i] = ys + size_t(i) * 8 * FF;

    // 2. SwiGLU expression.
    {
        const size_t n = size_t(1) << 24;
        std::vector<float> g(n), u(n);
        std::uniform_real_distribution<float> wide(-120.f, 120.f), mid(-12.f, 12.f);
        for (size_t i = 0; i < n; ++i) {
            g[i] = (i & 1) ? wide(rng) : mid(rng);
            u[i] = mid(rng);
        }
        g[0] = 0.f; g[1] = -0.f; g[2] = 88.7f; g[3] = -88.7f; g[4] = 1e-30f; g[5] = -1e-30f;
        auto* dg = sycl::malloc_device<float>(n, q);
        auto* du = sycl::malloc_device<float>(n, q);
        auto* da = sycl::malloc_device<float>(n, q);
        auto* db = sycl::malloc_device<float>(n, q);
        q.memcpy(dg, g.data(), n * 4);
        q.memcpy(du, u.data(), n * 4).wait_and_throw();
        launch_swiglu(q, dg, du, da, 1, int(n));
        q.parallel_for(sycl::nd_range<1>(n, 128), Swiglu16{dg, du, db, n});
        q.wait_and_throw();
        std::vector<float> a(n), b(n);
        q.memcpy(a.data(), da, n * 4);
        q.memcpy(b.data(), db, n * 4).wait_and_throw();
        size_t bad = 0;
        for (size_t i = 0; i < n; ++i) bad += std::memcmp(&a[i], &b[i], 4) != 0;
        std::printf("SWIGLU_EXPR pairs=%zu differ=%zu\n", n, bad);
        if (bad) throw std::runtime_error("swiglu expression differs");
        for (auto* p : {dg, du, da, db}) sycl::free(p, q);
    }

    // Weights: layer 0 (timed, with copies) and the last layer (exactness only).
    auto load = [&](int layer, const std::string& name, int n, int k, int copies) {
        const auto& t = gg.require("blk." + std::to_string(layer) + "." + name + ".weight");
        if (t.ne[0] != k || t.ne[1] != n || t.type != GGML_Q4_K) throw std::runtime_error("geometry " + name);
        const size_t bytes = size_t(n) * (k / 256) * 144;
        if (t.nbytes != bytes) throw std::runtime_error("bytes " + name);
        for (size_t i = 0; i < bytes; i += 144) {
            uint32_t h[3];
            std::memcpy(h, t.host_ptr + i + 4, 12);
            if (!q4k_uniform::uniform(h[0], h[1], h[2])) throw std::runtime_error("nonuniform " + name);
        }
        Mat m{name, n, k, bytes, sycl::malloc_device<uint8_t>(bytes * copies, q), copies};
        if (!m.dev) throw std::bad_alloc();
        for (size_t b = 0; b < bytes; b += size_t(1) << 24)
            q.memcpy(m.dev + b, t.host_ptr + b, std::min(bytes - b, size_t(1) << 24)).wait_and_throw();
        for (int i = 1; i < copies; ++i) q.memcpy(m.dev + i * bytes, m.dev, bytes);
        q.wait_and_throw();
        return m;
    };
    const int last = int(gg.cfg.n_layers) - 1;
    for (int layer : {last, 0}) {
        const bool timed = layer == 0;
        Mat wq = load(layer, "attn_q", Q, E, timed ? 8 : 1), wk = load(layer, "attn_k", KV, E, timed ? 8 : 1),
            wv = load(layer, "attn_v", KV, E, timed ? 8 : 1), wg = load(layer, "attn_gate", Q, E, timed ? 8 : 1),
            fg = load(layer, "ffn_gate", FF, E, timed ? 3 : 1), fu = load(layer, "ffn_up", FF, E, timed ? 3 : 1);
        size_t checked = 0;
        for (int tp : {1, 2, 4})
            for (int M = 1; M <= 8; ++M) {
                DevWeight a[4] = {wq.slice(tp, 0), wk.slice(tp, 0), wv.slice(tp, 0), wg.slice(tp, 0)};
                for (int j = 0; j < 8; ++j) q.memset(y[j], 0xff, size_t(8) * FF * 4);
                for (int j = 0; j < 4; ++j) q4k_uniform::project(q, a[j], x, y[j], M);
                const DevWeight* pw[4] = {&a[0], &a[1], &a[2], &a[3]};
                float* const py[4] = {y[4], y[5], y[6], y[7]};
                q4k_uniform::project4(q, pw, x, py, M);
                for (int j = 0; j < 4; ++j) {
                    same(q, y[j], y[4 + j], size_t(M) * a[j].N,
                         "x4 layer " + std::to_string(layer) + " tp" + std::to_string(tp) + " M" + std::to_string(M) +
                             " mat" + std::to_string(j));
                    checked += size_t(M) * a[j].N;
                }
                const DevWeight g = fg.slice(tp, 0), u = fu.slice(tp, 0);
                q.memset(y[10], 0xff, size_t(8) * FF * 4);
                q4k_uniform::project(q, g, x, y[8], M);
                q4k_uniform::project(q, u, x, y[9], M);
                launch_swiglu(q, y[8], y[9], y[8], M, g.N);
                q4k_uniform::gate_up_swiglu(q, g, u, x, y[10], M);
                same(q, y[8], y[10], size_t(M) * g.N,
                     "gateup layer " + std::to_string(layer) + " tp" + std::to_string(tp) + " M" + std::to_string(M));
                checked += size_t(M) * g.N;
            }
        std::printf("EXACT layer=%d outputs=%zu\n", layer, checked);
        if (timed) {
            for (int tp : {1, 2, 4})
                for (int M : {1, 4}) {
                    auto attn = [&](bool fused) {
                        for (int l = 0; l < 52; ++l) {
                            DevWeight a[4] = {wq.slice(tp, l), wk.slice(tp, l), wv.slice(tp, l), wg.slice(tp, l)};
                            if (fused) {
                                const DevWeight* pw[4] = {&a[0], &a[1], &a[2], &a[3]};
                                float* const py[4] = {y[4], y[5], y[6], y[7]};
                                q4k_uniform::project4(q, pw, x, py, M);
                            } else {
                                for (int j = 0; j < 4; ++j) q4k_uniform::project(q, a[j], x, y[j], M);
                            }
                        }
                    };
                    auto ffn = [&](bool fused) {
                        for (int l = 0; l < 52; ++l) {
                            const DevWeight g = fg.slice(tp, l), u = fu.slice(tp, l);
                            if (fused) {
                                q4k_uniform::gate_up_swiglu(q, g, u, x, y[10], M);
                            } else {
                                q4k_uniform::project(q, g, x, y[8], M);
                                q4k_uniform::project(q, u, x, y[9], M);
                                launch_swiglu(q, y[8], y[9], y[8], M, g.N);
                            }
                        }
                    };
                    std::vector<double> t[4];
                    for (int r = 0; r < rounds; ++r)
                        for (int j0 = 0; j0 < 4; ++j0) {
                            const int j = r % 2 ? 3 - j0 : j0;
                            q.wait_and_throw();
                            const auto t0 = Clock::now();
                            if (j < 2) attn(j == 1);
                            else ffn(j == 3);
                            q.wait_and_throw();
                            t[j].push_back(std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
                        }
                    double med[4];
                    for (int j = 0; j < 4; ++j) {
                        std::sort(t[j].begin(), t[j].end());
                        med[j] = t[j][t[j].size() / 2];
                    }
                    std::printf("TIME tp=%d M=%d attn_4launch=%.3fms attn_1launch=%.3fms (%+.1f%%) "
                                "ffn_3launch=%.3fms ffn_1launch=%.3fms (%+.1f%%) per 52 layers\n",
                                tp, M, med[0], med[1], 100 * (med[1] / med[0] - 1), med[2], med[3],
                                100 * (med[3] / med[2] - 1));
                    std::fflush(stdout);
                }
        }
        for (Mat* m : {&wq, &wk, &wv, &wg, &fg, &fu}) sycl::free(m->dev, q);
    }
    sycl::free(ys, q);
    sycl::free(x, q);
    std::puts("MULTI_PROBE_PASS");
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
