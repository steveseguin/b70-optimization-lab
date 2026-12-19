// Diagnostic screen only. One isolated card, never alongside timed inference.
// Arm 0 is the production uniform Q4_K verification kernel. Every other arm must
// match it bit for bit at every output before any timing is reported.
#include "verify_screen.hpp"
#include <algorithm>
#include <array>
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

constexpr int kArms = 8;
const char* kArmNames[kArms] = {"current",        "pf1",          "pf1+hoist",     "pf1+hoist+bytes",
                                "pf2+hoist+bytes", "pf1hb R2 all", "pf1hb R4 wide", "pf0+hoist+bytes"};

template<int M>
int production_r(int n) { return (M <= 4 && n >= 4096 && n % 2 == 0) ? 2 : 1; }

template<int M, int Ahead, bool Hoist, bool Bytes>
void by_r(int r, sycl::queue& q, const uint8_t* w, const float* x, float* y, int n, int k) {
    if (r == 4) return q4k_pf::launch<M, 4, 8, Ahead, Hoist, Bytes>(q, w, x, y, n, k);
    if (r == 2) return q4k_pf::launch<M, 2, 8, Ahead, Hoist, Bytes>(q, w, x, y, n, k);
    return q4k_pf::launch<M, 1, 8, Ahead, Hoist, Bytes>(q, w, x, y, n, k);
}

template<int M>
void launch(int arm, sycl::queue& q, const uint8_t* w, const float* x, float* y, int n, int k) {
    const int pr = production_r<M>(n);
    switch (arm) {
    case 0:
        if (pr == 2) return q4k_uniform::launch<M, 2>(q, w, x, y, n, k);
        return q4k_uniform::launch<M, 1>(q, w, x, y, n, k);
    case 1: return by_r<M, 1, false, false>(pr, q, w, x, y, n, k);
    case 2: return by_r<M, 1, true, false>(pr, q, w, x, y, n, k);
    case 3: return by_r<M, 1, true, true>(pr, q, w, x, y, n, k);
    case 4: return by_r<M, 2, true, true>(pr, q, w, x, y, n, k);
    case 5: return by_r<M, 1, true, true>(n % 2 == 0 ? 2 : 1, q, w, x, y, n, k);
    case 6: return by_r<M, 1, true, true>(n >= 4096 && n % 4 == 0 ? 4 : pr, q, w, x, y, n, k);
    case 7: return by_r<M, 0, true, true>(pr, q, w, x, y, n, k);
    default: throw std::invalid_argument("arm");
    }
}

struct Shape {
    std::string name;
    int n, k, per_token;  // matrices of this shape in one target pass
};

template<int M>
std::array<double, kArms> run(sycl::queue& q, const uint8_t* w, int copies, const float* x, float* y,
                              const Shape& s, int rounds) {
    const size_t stride = size_t(s.n) * (s.k / 256) * 144, ne = size_t(M) * s.n;
    std::vector<float> got(ne), gold(ne);
    for (int arm = 0; arm < kArms; ++arm) {
        q.memset(y, 0xff, 4 * ne);
        launch<M>(arm, q, w, x, y, s.n, s.k);
        q.memcpy(got.data(), y, 4 * ne).wait_and_throw();
        if (!arm) {
            gold = got;
            for (float f : gold)
                if (!std::isfinite(f)) throw std::runtime_error("nonfinite reference");
        } else if (std::memcmp(got.data(), gold.data(), 4 * ne)) {
            for (size_t p = 0; p < ne; ++p)
                if (std::memcmp(&got[p], &gold[p], 4)) {
                    std::fprintf(stderr, "MISMATCH %s M=%d arm=%s pos=%zu %a vs %a\n", s.name.c_str(), M,
                                 kArmNames[arm], p, got[p], gold[p]);
                    break;
                }
            throw std::runtime_error("verify mismatch");
        }
    }
    std::array<std::vector<double>, kArms> t;
    const int reps = std::clamp(int(600000000 / stride), 2, 200);
    for (int r = 0; r < rounds; ++r)
        for (int j = 0; j < kArms; ++j) {
            const int arm = ((r % 2 ? kArms - 1 - j : j) + 3 * (r / 2)) % kArms;
            const auto t0 = Clock::now();
            for (int i = 0; i < reps; ++i) launch<M>(arm, q, w + stride * (i % copies), x, y, s.n, s.k);
            q.wait_and_throw();
            t[arm].push_back(std::chrono::duration<double, std::micro>(Clock::now() - t0).count() / reps);
        }
    std::array<double, kArms> med{};
    std::printf("SHAPE %s %d %d M=%d checked=%zu", s.name.c_str(), s.n, s.k, M, ne * (kArms - 1));
    for (int a = 0; a < kArms; ++a) {
        std::sort(t[a].begin(), t[a].end());
        med[a] = (t[a][rounds / 2 - 1] + t[a][rounds / 2]) / 2;
        std::printf(" %.2f", med[a]);
    }
    std::puts("");
    std::fflush(stdout);
    return med;
}

int main(int argc, char** argv) try {
    if (argc != 4) throw std::invalid_argument("GGUF CARD ROUNDS");
    const int card = std::stoi(argv[2]), rounds = std::stoi(argv[3]);
    if (rounds < 2 || rounds > 24 || rounds % 2) throw std::invalid_argument("rounds");
    auto d = enumerate_intel_gpus().at(card);
    sycl::queue q(sycl::context(d), d, sycl::property::queue::in_order{});
    GGUFFile gg(argv[1]);
    auto* w = sycl::malloc_device<uint8_t>(size_t(1024) << 20, q);
    auto* x = sycl::malloc_device<float>(8 * 19968, q);
    auto* y = sycl::malloc_device<float>(8 * 202048, q);
    if (!w || !x || !y) throw std::bad_alloc();
    std::mt19937 rng(1214);
    std::vector<float> act(8 * 19968);
    for (float& v : act) v = float(int32_t(rng())) * 1e-9f;
    q.memcpy(x, act.data(), act.size() * sizeof(float)).wait_and_throw();
    const std::vector<Shape> shapes{{"attn_q", 4096, 6656, 2},      {"attn_k", 256, 6656, 2},
                                    {"attn_output", 6656, 4096, 1}, {"ffn_gate", 19968, 6656, 2},
                                    {"ffn_down", 6656, 19968, 1},   {"output", 202048, 6656, 0}};
    std::array<std::array<double, kArms>, 9> total{};
    for (const auto& s : shapes) {
        const auto& t = gg.require((s.name == "output" ? "" : "blk.0.") + s.name + ".weight");
        if (t.ne[0] != s.k || t.ne[1] != s.n || t.type != GGML_Q4_K) throw std::runtime_error("geometry " + s.name);
        const size_t bytes = size_t(s.n) * (s.k / 256) * 144;
        if (t.nbytes != bytes) throw std::runtime_error("bytes " + s.name);
        for (size_t i = 0; i < bytes; i += 144) {
            uint32_t h[3];
            std::memcpy(h, t.host_ptr + i + 4, 12);
            if (!q4k_uniform::uniform(h[0], h[1], h[2])) throw std::runtime_error("nonuniform");
        }
        const int copies = std::max(1, int(std::min<size_t>(400000000, (size_t(1024) << 20) - 1) / bytes));
        for (size_t b = 0; b < bytes; b += size_t(1) << 24)
            q.memcpy(w + b, t.host_ptr + b, std::min(bytes - b, size_t(1) << 24)).wait_and_throw();
        for (int i = 1; i < copies; ++i) q.memcpy(w + i * bytes, w, bytes);
        q.wait_and_throw();
        const double weight = s.per_token ? 52.0 * s.per_token : 1.0;
        auto add = [&](int m, const std::array<double, kArms>& med) {
            for (int a = 0; a < kArms; ++a) total[m][a] += weight * med[a];
        };
        add(1, run<1>(q, w, copies, x, y, s, rounds));
        add(2, run<2>(q, w, copies, x, y, s, rounds));
        add(3, run<3>(q, w, copies, x, y, s, rounds));
        add(4, run<4>(q, w, copies, x, y, s, rounds));
        add(5, run<5>(q, w, copies, x, y, s, rounds));
        add(6, run<6>(q, w, copies, x, y, s, rounds));
        add(7, run<7>(q, w, copies, x, y, s, rounds));
        add(8, run<8>(q, w, copies, x, y, s, rounds));
    }
    for (int m = 1; m <= 8; ++m) {
        std::printf("PASS_TOTAL M=%d", m);
        for (int a = 0; a < kArms; ++a)
            std::printf(" %s=%.3fms(%+.1f%%)", kArmNames[a], total[m][a] / 1000, 100 * (total[m][a] / total[m][0] - 1));
        std::puts("");
    }
    sycl::free(w, q);
    sycl::free(x, q);
    sycl::free(y, q);
    std::puts("PFQ_SCREEN_PASS");
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
