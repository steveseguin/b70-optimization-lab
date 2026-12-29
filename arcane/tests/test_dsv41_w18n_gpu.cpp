// Wave-18N standalone Card 5 checks. Use Arcane's include paths, C++20, -O2 -fsycl
// -fp-model=precise -ffp-contract=off -foffload-fp32-prec-div -foffload-fp32-prec-sqrt.
// Run with ONEAPI_DEVICE_SELECTOR=level_zero:5. Timings are operator diagnostics.
#include "device.hpp"
#include "dispatch_m.hpp"
#include "xe2_dsv41_attn.hpp"
#include "xe2_gemv.hpp"
#include "xe2_q8p_dpas_m8.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <new>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
using namespace b70;
namespace attn = dsv41_attn;

void check(bool ok, const char* msg) {
    if (!ok) throw std::runtime_error(msg);
}

template<class T>
struct Buffer {
    sycl::queue& q;
    T* p;

    Buffer(sycl::queue& queue, size_t n) : q(queue), p(sycl::aligned_alloc_device<T>(64, n, q)) {
        if (!p) throw std::bad_alloc();
    }
    Buffer(sycl::queue& queue, const std::vector<T>& v) : Buffer(queue, v.size()) {
        q.memcpy(p, v.data(), v.size() * sizeof(T)).wait_and_throw();
    }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() {
        q.wait();
        sycl::free(p, q);
    }
    std::vector<T> read(size_t n) const {
        std::vector<T> v(n);
        q.memcpy(v.data(), p, n * sizeof(T)).wait_and_throw();
        return v;
    }
};

template<class T>
std::vector<T> random_values(std::mt19937& rng, size_t n) {
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<T> values(n);
    for (auto& x : values) x = T(dist(rng));
    return values;
}

// Both paths already ran for correctness. Alternate order and time only
// submitted GPU work plus the final drain, excluding setup and readbacks.
template<class Run>
void benchmark(sycl::queue& q, Run run, int reps) {
    using Clock = std::chrono::steady_clock;
    std::array<double, 6> us[2];
    for (int round = 0; round < 6; ++round) {
        for (int fast : {round % 2, 1 - round % 2}) {
            const auto t0 = Clock::now();
            for (int i = 0; i < reps; ++i) run(bool(fast));
            q.wait_and_throw();
            us[fast][round] = std::chrono::duration<double, std::micro>(Clock::now() - t0).count() / reps;
        }
    }
    for (auto& v : us) std::sort(v.begin(), v.end());
    const double a = (us[0][2] + us[0][3]) / 2, b = (us[1][2] + us[1][3]) / 2;
    std::printf(" legacy=%.2f us fast=%.2f us speedup=%.3fx\n", a, b, a / b);
}

void test_topk(sycl::queue& q, std::mt19937& rng) {
    using namespace attn;
    constexpr int max_m = 256, max_rows = 16384, blocks = kCandTopKBlocks;
    constexpr size_t cap = select_scratch_floats_needed(max_m);
    Buffer<sycl::half> comp(q, random_values<sycl::half>(rng, max_rows * kCompRowHalfs));
    Buffer<float> iq(q, random_values<float>(rng, max_m * kIdxHeads * kIdxDim));
    Buffer<float> iw(q, random_values<float>(rng, max_m * kIdxHeads));
    Buffer<int32_t> in(q, max_m * blocks), cand(q, max_m * blocks), rows(q, max_m * kTopK), ids(q, cap);
    Buffer<float> scores(q, cap);
    int cases = 0;
    auto compare = [&](int M, int pos0, int ratio, int kb_in, bool bench = false) {
        const int n = (pos0 + M) / ratio, nb = (n + kCandBlockSize - 1) / kCandBlockSize;
        const bool pick = !kb_in;
        if (kb_in) {
            std::vector<int32_t> v(size_t(M) * kb_in);
            for (int m = 0; m < M; ++m) {
                auto* list = v.data() + size_t(m) * kb_in;
                for (int j = 0; j < kb_in; ++j) list[j] = int(rng() % std::max(1, nb));
                list[0] = -1;
                list[1] = nb + 1;
                list[2] = list[kb_in - 1] = nb - 1; // duplicate across tiles, possibly partial
            }
            q.memcpy(in.p, v.data(), v.size() * sizeof(int32_t)).wait_and_throw();
        }
        const size_t ns = select_scratch_floats_needed(M), nr = size_t(M) * kTopK, nc = size_t(M) * blocks;
        int kb = 0, kr = 0;
        auto run = [&](bool fast) {
            select_lightning_topk(q, comp.p, iq.p, iw.p, pos0, M, ratio, pick, pick ? nullptr : in.p, kb_in,
                                  cand.p, kb, rows.p, kr, scores.p, ns, ids.p, ns, kTopK, kCandBlockSize, blocks, fast);
        };
        auto prepare = [&](bool fast) {
            // Include untouched scratch, unused output tails and zero-visible-row calls.
            q.memset(scores.p, 0xa5, ns * sizeof(float));
            q.memset(ids.p, 0xa5, ns * sizeof(int32_t));
            q.memset(rows.p, 0xa5, nr * sizeof(int32_t));
            q.memset(cand.p, 0xa5, nc * sizeof(int32_t));
            run(fast);
            check(kr == std::min(n, kTopK) && kb == (pick ? std::min(nb, blocks) : 0), "top-k widths");
        };
        prepare(false);
        const auto ref = scores.read(ns);
        const auto idx = ids.read(ns), top = rows.read(nr), candidates = cand.read(nc);
        prepare(true);
        if (std::memcmp(ref.data(), scores.read(ns).data(), ns * sizeof(float)) ||
            std::memcmp(idx.data(), ids.read(ns).data(), ns * sizeof(int32_t)) ||
            std::memcmp(top.data(), rows.read(nr).data(), nr * sizeof(int32_t)) ||
            std::memcmp(candidates.data(), cand.read(nc).data(), nc * sizeof(int32_t))) {
            std::fprintf(stderr, "M=%d pos0=%d ratio=%d k_blk_in=%d\n", M, pos0, ratio, kb_in);
            throw std::runtime_error("Lightning bit mismatch");
        }
        ++cases;
        if (bench) {
            std::printf("Lightning M=%d n_comp=%d k_blk_in=%d", M, n, kb_in);
            benchmark(q, run, M == 6 ? 8 : 2);
        }
    };
    for (int M : {1, 5, 6, 17, 64, 128, 256})
        for (int pos0 : {0, 1, 127, 2047, 8192})
            for (int ratio : {1, 2})
                for (int kb : {0, blocks}) compare(M, pos0, ratio, kb);
    compare(17, 8192, 1, blocks - 1); // restricted tail of 56 rows
    for (int M : {6, 256})
        for (int kb : {0, blocks}) compare(M, max_rows - M, 1, kb, true);
    std::printf("PASS Lightning %d cases, scratch scores/IDs, rows and blocks 0-ULP\n", cases);
}

void test_q8p(sycl::queue& q, std::mt19937& rng, int N, int K) {
    constexpr int max_m = 256;
    const size_t nk = size_t(N) * K;
    // Planar Q8_0_P: signed bytes followed by one finite FP16 scale per 32 bytes.
    std::vector<uint8_t> w(nk + nk / 16);
    for (size_t i = 0; i < nk; ++i) w[i] = uint8_t(rng());
    for (size_t i = nk; i < w.size(); i += 2) {
        const uint16_t scale = uint16_t(0x1800 + rng() % 2048);
        std::memcpy(w.data() + i, &scale, 2);
    }
    Buffer<uint8_t> weights(q, w);
    Buffer<float> x(q, random_values<float>(rng, max_m * K)), y(q, max_m * N);
    for (int M : {9, 16, 32, 33, 256}) {
        auto run = [&](bool fast) {
            if (!fast) {
                launch_gemm(q, GGML_Q8_0_P, weights.p, x.p, y.p, N, K, M, nullptr, false, false, false, false);
            } else if (M <= 32 && N <= 5120) {
                check(q8p_dpas::launch_q8p_dpas_m8(q, GGML_Q8_0_P, weights.p, x.p, y.p, N, K, M, nullptr, false, N, ::b70::prof_emit),
                      "Q8P M8 declined");
            } else {
                launch_gemm_normed_xmx(q, GGML_Q8_0_P, weights.p, x.p, y.p, N, K, M, false, nullptr, false, true);
            }
        };
        auto output = [&](bool fast) {
            q.memset(y.p, 0xff, size_t(M) * N * sizeof(float));
            run(fast);
            return y.read(size_t(M) * N);
        };
        const auto ref = output(false), got = output(true);
        double rr = 0, gg = 0, rg = 0, err = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            const double r = ref[i], g = got[i];
            rr += r * r;
            gg += g * g;
            rg += r * g;
            err += (r - g) * (r - g);
        }
        const double cosine = rg / std::sqrt(rr * gg), rel = std::sqrt(err / rr);
        std::printf("Q8P N=%d K=%d M=%d cos=%.10f rel_rmse=%.4e", N, K, M, cosine, rel);
        check(cosine >= 0.9999 && rel < 1e-3, "Q8P accuracy");
        if (M == 16 || M == 32 || M == 256) benchmark(q, run, 8);
        else std::puts("");
    }
}
} // namespace

int main() try {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    sycl::device dev(sycl::gpu_selector_v);
    sycl::queue q(sycl::context(dev), dev, sycl::property::queue::in_order{});
    std::printf("Device: %s\n", dev.get_info<sycl::info::device::name>().c_str());
    check(env_flag("B70_XMX_PREFILL", true) && env_flag("B70_ESIMD_XMX", true), "XMX disabled");
    std::mt19937 rng(0x41b70);
    test_topk(q, rng);
    for (auto [N, K] : {std::pair{1280, 5120}, {32768, 1280}, {1024, 4096}, {5120, 8192}, {2304, 5120},
                        {512, 5120}})
        test_q8p(q, rng, N, K);
    std::puts("PASS Q8P");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL: %s\n", e.what());
    return 1;
}
