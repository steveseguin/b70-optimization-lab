#include "trial.hpp"
#include <cmath>
#include <algorithm>
#include <array>
#include <vector>
#include <cstring>
#include <iostream>
#include <numeric>
// Run one isolated kernel comparison. Do not time this alongside model inference.
using Clock = std::chrono::steady_clock;

struct Trial {
    sycl::queue& q;
    const uint8_t* weights;
    const float* x;
    float* y;
    float* temps;
    std::string name;
    int n, k, copies;
    std::vector<int> starts;

    size_t stride() const { return size_t(n) * (k / 256) * 144; }

    template<int M, int R, int WG, int S = 1, int Layout = 0> void invoke(const uint8_t* w) {
        if constexpr (Layout)
            q.parallel_for(sycl::range<1>(M * k / 8), PrepareActivation<Layout>{x, temps, M, k});
        if (n % R) throw std::invalid_argument("incomplete output group");
        const size_t groups = (size_t(n) * S + R * WG - 1) / (R * WG);
        q.parallel_for(sycl::nd_range<1>(groups * 16 * WG, 16 * WG),
                       VerifyTrial<M, R, WG, S, Layout>{w, x, y, temps, n, k});
    }
    template<int M> void launch(int arm, int index) {
        auto* w = weights + stride() * (index % copies);
        constexpr int slice = M % 2 ? M : 2;
        switch (arm) {
        case 0:
            if constexpr (M <= 4)
                if (n >= 4096) return q4k_uniform::launch<M, 2>(q, w, x, y, n, k);
            return q4k_uniform::launch<M, 1>(q, w, x, y, n, k);
        case 1:
            return invoke<M, 1, 8>(w);
        case 2:
            return invoke<M, 2, 8>(w);
        case 3:
            return invoke<M, 1, 2>(w);
        case 4:
            return invoke<M, 2, 2>(w);
        case 5:
            return invoke<M, 1, slice * 4, slice>(w);
        case 6:
            return invoke<M, 2, slice * 4, slice>(w);
        case 7:
            return invoke<M, 1, slice, slice>(w);
        case 8:
            return invoke<M, 2, slice, slice>(w);
        case 9:
            return invoke<M, 1, 8, 1, 1>(w);
        case 10:
            return invoke<M, 2, 8, 1, 1>(w);
        case 11:
            return invoke<M, 1, 8, 1, 2>(w);
        case 12:
            return invoke<M, 2, 8, 1, 2>(w);
        case 13:
            return invoke<M, 2, slice * 4, slice, 2>(w);
        case 14:
            return invoke<M, 1, slice * 4, slice, 2>(w);
        case 15:
            return invoke<M, 1, 4>(w);
        case 16:
            return invoke<M, 2, 4>(w);
        default:
            throw std::invalid_argument("arm");
        }
    }
    template<int M> void run(int rounds) {
        constexpr int arms = 17;
        size_t ne = size_t(M) * n;
        std::vector<float> z(ne), gold(ne);
        auto* full = weights;
        for (int row : starts) {
            weights = full + size_t(row) * (k / 256) * 144;
            for (int i = 0; i < arms; ++i) {
                q.memset(y, 0xff, 4 * ne);
                launch<M>(i, 0);
                q.memcpy(z.data(), y, 4 * ne).wait_and_throw();
                if (!i) {
                    gold = z;
                    for (float f : gold)
                        if (!std::isfinite(f)) throw std::runtime_error("nonfinite reference");
                } else if (std::memcmp(z.data(), gold.data(), 4 * ne)) {
                    for (size_t p = 0; p < ne; ++p)
                        if (std::memcmp(&z[p], &gold[p], 4)) {
                            std::fprintf(stderr, "difference M%d %d/%d arm %d position %zu %a vs %a\n", M, n, k,
                                         i, p, z[p], gold[p]);
                            break;
                        }
                    throw std::runtime_error("verify mismatch");
                }
            }
        }
        weights = full;
        std::array<std::vector<double>, arms> t;
        int reps = std::clamp(int(600000000 / stride()), 2, 288);
        for (int r = 0; r < rounds; ++r)
            for (int j = 0; j < arms; ++j) {
                int arm = ((r % 2 ? arms - 1 - j : j) + 5 * (r / 2)) % arms;
                auto start = Clock::now();
                for (int i = 0; i < reps; ++i) launch<M>(arm, i);
                q.wait_and_throw();
                t[arm].push_back(std::chrono::duration<double, std::micro>(Clock::now() - start).count() /
                                 reps);
            }
        std::printf("VERIFY %s %d %d %d %zu", name.c_str(), n, k, M, ne * (arms - 1) * starts.size());
        for (auto& v : t) {
            if (!rounds) break;
            std::sort(v.begin(), v.end());
            std::printf(" %.4f", (v[rounds / 2 - 1] + v[rounds / 2]) / 2);
        }
        std::puts("");
        std::fflush(stdout);
    }
};

// Use the exact layer-zero rows held by each rank at this shard width.
std::vector<int> offsets(int n, int width) {
    if (n == 19968 && width == 5120) return {0, 5120};
    if (n == 19968 && width == 4864) return {10240, 15104};
    if (width < 1 || n % width) throw std::invalid_argument("unsupported shard");
    std::vector<int> result;
    for (int row = 0; row < n; row += width) result.push_back(row);
    return result;
}

int main(int argc, char** argv) try {
    if (argc != 4) throw std::invalid_argument("GGUF CARD ROUNDS");
    int card = std::stoi(argv[2]), rounds = std::stoi(argv[3]);
    if (rounds < 0 || rounds > 24 || rounds % 2) throw std::invalid_argument("rounds");
    auto d = enumerate_intel_gpus().at(card);
    sycl::queue q(sycl::context(d), d, sycl::property::queue::in_order{});
    GGUFFile gg(argv[1]);
    auto alloc = [&]<typename T>(size_t n, T) {
        auto* p = sycl::malloc_device<T>(n, q);
        if (!p) throw std::bad_alloc();
        return p;
    };
    auto* w = alloc(size_t(1024) << 20, uint8_t{});
    auto* x = alloc(8 * 19968, float{});
    auto* y = alloc(8 * 202048, float{});
    auto* temp = alloc(10 * 19968, float{});
    std::mt19937 rng(1214);
    std::vector<float> act(8 * 19968);
    for (float& v : act) v = float(int32_t(rng())) * 1e-9f;
    q.memcpy(x, act.data(), act.size() * sizeof(float)).wait_and_throw();
    for (const std::string name : {"ffn_gate", "ffn_down", "attn_q", "attn_k", "attn_output", "output"}) {
        const auto& t = gg.require((name == "output" ? "" : "blk.0.") + name + ".weight");
        const int n = t.ne[1], k = t.ne[0];
        const int expected_n = name == "ffn_gate" ? 19968
                               : name == "attn_q" ? 4096
                               : name == "attn_k" ? 256
                               : name == "output" ? 202048
                                                  : 6656;
        const int expected_k = name == "ffn_down" ? 19968 : name == "attn_output" ? 4096 : 6656;
        if (t.ne[0] != expected_k || t.ne[1] != expected_n)
            throw std::invalid_argument("wrong Glimmer geometry for " + name);
        const size_t bytes = size_t(n) * (k / 256) * 144;
        const int copies = std::max(1, int(160000000 / bytes));
        if (t.type != GGML_Q4_K || t.nbytes != bytes || bytes * copies > (size_t(1024) << 20))
            throw std::runtime_error("unexpected weights");
        for (size_t i = 0; i < bytes; i += 144) {
            uint32_t h[3];
            std::memcpy(h, t.host_ptr + i + 4, 12);
            if (!q4k_uniform::uniform(h[0], h[1], h[2])) throw std::runtime_error("nonuniform");
        }
        for (size_t b = 0; b < bytes; b += size_t(1) << 24)
            q.memcpy(w + b, t.host_ptr + b, std::min(bytes - b, size_t(1) << 24)).wait_and_throw();
        for (int i = 1; i < copies; ++i) q.memcpy(w + i * bytes, w, bytes);
        q.wait_and_throw();
        std::vector<int> widths{n};
        if (name != "output") widths.push_back(n / 2);
        if (name == "ffn_gate") {
            widths.push_back(5120);
            widths.push_back(4864);
        } else if (name != "attn_k" && name != "output")
            widths.push_back(n / 4);
        for (int width : widths) {
            Trial t0{q, w, x, y, temp, name, width, k, copies * n / width, offsets(n, width)};
            t0.run<4>(rounds);
            t0.run<3>(rounds);
        }
    }
    sycl::free(w, q);
    sycl::free(x, q);
    sycl::free(y, q);
    sycl::free(temp, q);
    std::puts("VERIFY_SCREEN_PASS");
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
