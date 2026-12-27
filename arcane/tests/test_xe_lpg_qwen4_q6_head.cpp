// Standalone experiment. Pass the first Qwen4-35B UD-Q4_K_XL shard and
// optional ABBA round and in-order queue repeat counts (defaults 5 and 4).
// Offline screen the reference and Q6HeadKernel<1,2,4> before GPU execution.
#include "xe_lpg_qwen4_q6_head.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {
using namespace b70;
using namespace b70::xe_lpg_qwen4;
using Vec = std::vector<float>;
constexpr int K = 2048, N = 248320, guard = 32;
constexpr size_t stride = K / 256 * 210;
constexpr float sentinel = 123456.f;

template<typename T>
struct Device {
    sycl::queue& q;
    T* p;
    Device(sycl::queue& q, size_t count) : q(q), p(sycl::malloc_device<T>(count, q)) {
        if (!p) throw std::bad_alloc();
    }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    ~Device() { q.wait(); sycl::free(p, q); }
};

struct Test {
    sycl::queue& q;
    const TensorInfo& w;
    Device<uint8_t> weights;
    Device<float> input, output;
    Test(sycl::queue& q, const TensorInfo& w)
        : q(q), w(w), weights(q, N * stride), input(q, K), output(q, N + 2*guard) {
        if (!w.file_ptr || !w.host_ptr || w.type != GGML_Q6_K || w.n_dims != 2 ||
            w.ne[0] != K || w.ne[1] != N || w.nbytes != stride*N || ggml_row_bytes(w.type, K) != stride)
            throw std::runtime_error("Expected raw Q6_K output.weight [2048,248320]");
        std::vector<uint8_t> stage(16u << 20);
        const size_t base = w.host_ptr - w.file_ptr->data;
        for (size_t off = 0; off < w.nbytes; off += stage.size()) {
            const size_t bytes = std::min(stage.size(), w.nbytes - off);
            w.file_ptr->read_at(stage.data(), bytes, base+off);
            q.memcpy(weights.p+off, stage.data(), bytes);
            q.wait_and_throw();
        }
    }

    void launch(int rows, int n) {
        const uint8_t* m = weights.p;
        const float* x = input.p;
        float* y = output.p + guard;
        switch (rows) {
        case 0: return launch_gemm_typed<GGML_Q6_K,8>(q, m, x, y, n, K, 1);
        case 1: return launch_q6_head<1>(q, m, x, y, n);
        case 2: return launch_q6_head<2>(q, m, x, y, n);
        case 4: return launch_q6_head<4>(q, m, x, y, n);
        default: throw std::invalid_argument("Expected 0,1,2,4 rows");
        }
    }

    Vec evaluate(int rows, int n) {
        Vec y(N + 2*guard);
        q.fill(output.p, sentinel, y.size());
        launch(rows, n);
        q.memcpy(y.data(), output.p, y.size()*sizeof(float));
        q.wait_and_throw();
        for (int i = 0; i < int(y.size()); ++i) {
            const bool written = (i >= guard && i < guard+n);
            if (!std::isfinite(y[i]) || written == (y[i] == sentinel))
                throw std::runtime_error("Nonfinite, missing write, or overwritten output guard");
        }
        return Vec(y.begin()+guard, y.begin()+guard+n);
    }

    void check(const Vec& x, int n) {
        q.memcpy(input.p, x.data(), K*sizeof(float));
        q.wait_and_throw();
        const Vec ref = evaluate(0, n);
        Vec decoded(K);
        for (int j = 0; j <= 64; ++j) {
            const int row = int((size_t(n)-1)*j/64);
            dequant_row(w.type, w.host_ptr + stride*row, decoded.data(), K);
            double sum = 0., magnitude = 0.;
            for (int k = 0; k < K; ++k) {
                const double v = double(decoded[k])*x[k];
                sum += v;
                magnitude += std::abs(v);
            }
            if (!std::isfinite(sum) || std::abs(sum - ref[row]) > 1.e-6 + 5.e-6*magnitude)
                throw std::runtime_error("Reference failed CPU sample at row " + std::to_string(row));
        }
        const auto top = std::max_element(ref.begin(), ref.end()) - ref.begin();
        for (int rows : {1,2,4}) {
            const Vec got = evaluate(rows, n);
            for (int i = 0; i < n; ++i) {
                if (std::memcmp(&ref[i], &got[i], sizeof(float)) != 0) {
                    std::fprintf(stderr, "R=%d n=%d row=%d ref=%.9g got=%.9g\n", rows, n, i, ref[i], got[i]);
                    throw std::runtime_error("Logits differ");
                }
            }
        }
        std::printf("PASS n=%d argmax=%d R=1,2,4 bitwise, guards, 65 CPU samples\n", n, int(top));
        std::fflush(stdout);
    }

    double time(int rows, int repeats) {
        q.wait_and_throw();
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < repeats; ++i) launch(rows, N);
        q.wait_and_throw();
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now()-t0).count()/repeats;
    }
};

double median(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    return (values[(values.size()-1)/2]+values[values.size()/2])*0.5;
}

void benchmark(Test& test, int rounds, int repeats) {
    constexpr std::array<int,3> choices{1,2,4};
    for (int rows : {0,1,2,4}) test.time(rows, 2);
    std::array<std::vector<double>,3> control, candidate, speed;
    std::printf("ABBA rounds=%d repeats=%d ms per launch including one wait per batch\n", rounds, repeats);
    for (int it = 0; it < rounds; ++it) {
        for (int j = 0; j < 3; ++j) {
            const int idx = (j+it)%3, rows = choices[idx];
            const double a0 = test.time(0, repeats);
            const double b0 = test.time(rows, repeats);
            const double b1 = test.time(rows, repeats);
            const double a1 = test.time(0, repeats);
            control[idx].push_back((a0+a1)*.5);
            candidate[idx].push_back((b0+b1)*.5);
            speed[idx].push_back((a0+a1)/(b0+b1));
            std::printf("round=%d R=%d A0=%.5f B0=%.5f B1=%.5f A1=%.5f ratio=%.5f\n",
                        it+1, rows, a0, b0, b1, a1, speed[idx].back());
            std::fflush(stdout);
        }
    }
    for (int j = 0; j < 3; ++j) {
        const int wins = int(std::count_if(speed[j].begin(), speed[j].end(), [](double x) {return x>1.;}));
        const double ms = median(candidate[j]);
        std::printf("SUMMARY R=%d median_control_ms=%.5f median_candidate_ms=%.5f median_ratio=%.5f "
                    "wins=%d/%d weight_GB_per_s=%.3f\n",
                    choices[j], median(control[j]), ms, median(speed[j]), wins, rounds, N*stride/(ms*1.e6));
    }
}
} // namespace

int main(int argc, char** argv) try {
    if (argc < 2 || argc > 4)
        throw std::invalid_argument("Pass the UD-Q4_K_XL first shard, optionally rounds and repeats");
    const int rounds = argc > 2 ? std::stoi(argv[2]) : 5;
    const int repeats = argc > 3 ? std::stoi(argv[3]) : 4;
    if (rounds < 0 || rounds > 40 || repeats < 1 || repeats > 32)
        throw std::invalid_argument("Use 0..40 rounds, 1..32 repeats");
    GGUFFile gg(argv[1], GGUFFile::SingleFileOnly{});
    if (gg.meta_s.at("general.architecture") != "qwen4exp") throw std::invalid_argument("Expected qwen4exp");
    sycl::queue q(sycl::gpu_selector_v, [](sycl::exception_list errors) {
        for (const auto& error : errors) std::rethrow_exception(error);
    }, sycl::property::queue::in_order{});
    std::printf("device=%s Q6_K [%d,%d] bytes=%zu\n",
                q.get_device().get_info<sycl::info::device::name>().c_str(), K, N, N*stride);
    Test test(q, gg.require("output.weight"));
    Vec x(K, 0.f);
    test.check(x, 4099);
    std::mt19937 rng(61452);
    auto sample = [&]() { return (float(rng() >> 8)/8388608.f - 1.f); };
    for (int i = 0; i < K; ++i) x[i] = std::ldexp(sample(), (i%13)-6);
    test.check(x, 4099);
    test.check(x, N);
    for (float& v : x) v = sample();
    test.check(x, N);
    if (rounds) benchmark(test, rounds, repeats);
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL %s\n", e.what());
    return 1;
}
