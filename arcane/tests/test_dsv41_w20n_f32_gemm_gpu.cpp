// Wave-20N Track B. Standalone host validation and Card 5 exact FP32 gate.
#include "xe2_dsv41_attn.hpp"

#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {
using namespace b70::dsv41_attn;

template<class Fn>
void expect_invalid(Fn fn) {
    try {
        fn();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("invalid GEMM accepted");
}

#ifdef B70_SHARED_HOST_ONLY
void test_cpu() {
    using detail::F32Path;
    alignas(64) float w[8 * 65 + 1]{}, x[16 * 65 + 1]{}, y[16 * 8 + 1]{}, b[9]{};
    const auto misaligned = reinterpret_cast<float*>(reinterpret_cast<uintptr_t>(w) + 1);
    const auto wrapping = reinterpret_cast<float*>(UINTPTR_MAX - 3);
    int checks = 0;
    for (bool slm : {false, true}) {
        for (bool exact : {false, true}) {
            auto validate = [&](const float* W, const float* X, float* Y, int M, int N, int K, const float* B) {
                return detail::validate_matmul_f32(W, X, Y, M, N, K, B, slm, exact);
            };
            auto reject = [&](auto... args) {
                expect_invalid([&] { validate(args...); });
                ++checks;
            };
            reject(w, x, y, 0, 8, 64, b);
            reject(w, x, y, 6, -1, 64, b);
            reject(w, x, y, 6, 8, 0, b);
            reject(nullptr, x, y, 6, 8, 64, b);
            reject(w, nullptr, y, 6, 8, 64, b);
            reject(w, x, nullptr, 6, 8, 64, b);
            reject(misaligned, x, y, 6, 8, 64, b);
            reject(w, x, y, 6, 8, 64, misaligned);
            reject(w, x, wrapping, 6, 8, 64, b);
            reject(w, x, w + 511, 6, 8, 64, b);
            reject(w, x, x + 383, 6, 8, 64, b);
            reject(w, x, y, 6, 8, 64, y + 47);
            for (int m : {1, 4, 5, 15, 16}) {
                const auto expected = exact ? F32Path::esimd : slm && m >= 5 ? F32Path::slm : F32Path::direct;
                if (validate(w + 1, x + 1, y + 1, m, 8, 64, b + 1) != expected ||
                    validate(w, x, y, m, 8, 65, nullptr) != F32Path::direct)
                    throw std::runtime_error("wrong GEMM path");
                checks += 2;
            }
        }
    }
    std::printf("CPU checks=%d failures=0\n", checks);
}
#else
struct Shape { int n, k; };
constexpr Shape production[] = {{384, 5120}, {1024, 1536}, {512, 5120}, {16, 5120}, {64, 512}};
constexpr int batches[] = {1, 4, 5, 6, 8, 15, 16, 17, 64, 256, 512};

struct Buffer {
    sycl::queue& q;
    float* base;
    float* p;
    Buffer(sycl::queue& queue, size_t count, bool offset)
        : q(queue), base(sycl::aligned_alloc_device<float>(64, count + 2, q)), p(base) {
        if (!base) throw std::bad_alloc();
        p += offset;
    }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() {
        try {
            q.wait();
            sycl::free(base, q);
        } catch (...) {
        }
    }

    void fill(size_t count, std::mt19937& rng) {
        std::vector<float> data(count);
        std::uniform_real_distribution<float> dist(-0.7f, 0.7f);
        for (float& f : data) f = dist(rng);
        q.memcpy(p, data.data(), count * sizeof(float)).wait_and_throw();
    }
};

struct Problem {
    sycl::queue& q;
    int N, K;
    Buffer w, x, b, y;
    Problem(sycl::queue& queue, Shape shape, bool offset)
        : q(queue), N(shape.n), K(shape.k), w(q, N * K, offset), x(q, 512 * K, offset),
          b(q, N, offset), y(q, 512 * N, offset) {
        std::mt19937 rng(0x20b41u + N * 17 + K);
        w.fill(N * K, rng);
        x.fill(512 * K, rng);
        b.fill(N, rng);
    }

    void parity(int M, bool biased) {
        const float* bias = biased ? b.p : nullptr;
        const size_t count = size_t(M) * N;
        const size_t bytes = count * sizeof(float);
        std::vector<float> ref(count), got(count + 1), single(count);
        q.memset(y.p, 0xff, bytes);
        matmul_f32_f32acc(q, w.p, x.p, y.p, M, N, K, bias, true, false);
        q.memcpy(ref.data(), y.p, bytes);
        // Check every row against the unchanged single-token path as well.
        q.memset(y.p, 0x55, bytes);
        for (int m = 0; m < M; ++m)
            matmul_f32_f32acc(q, w.p, x.p + m * K, y.p + m * N, 1, N, K, bias);
        q.memcpy(single.data(), y.p, bytes);
        q.memset(y.p, 0xa5, bytes + sizeof(float));
        matmul_f32_f32acc(q, w.p, x.p, y.p, M, N, K, bias, biased, true);
        q.memcpy(got.data(), y.p, bytes + sizeof(float)).wait_and_throw();
        if (std::bit_cast<uint32_t>(got[count]) != 0xa5a5a5a5u)
            throw std::runtime_error("output tail overwritten");
        if (std::memcmp(ref.data(), got.data(), bytes) || std::memcmp(single.data(), got.data(), bytes)) {
            for (size_t i = 0; i < count; ++i) {
                const auto a = std::bit_cast<uint32_t>(ref[i]), c = std::bit_cast<uint32_t>(single[i]);
                const auto e = std::bit_cast<uint32_t>(got[i]);
                if (a != e || c != e) {
                    std::fprintf(stderr, "M=%d N=%d K=%d bias=%d i=%zu ref=%08x single=%08x esimd=%08x\n",
                                 M, N, K, biased, i, a, c, e);
                    break;
                }
            }
            throw std::runtime_error("0-ULP parity failed");
        }
    }

    bool abba(int M) {
        constexpr int reps = 8, rounds = 8;
        auto time_block = [&](bool exact) {
            const auto t = std::chrono::steady_clock::now();
            for (int r = 0; r < reps; ++r)
                matmul_f32_f32acc(q, w.p, x.p, y.p, M, N, K, nullptr, true, exact);
            q.wait_and_throw();
            return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t).count() / reps;
        };
        std::array<double, rounds> a{}, b_times{};
        for (int r = 0; r < rounds; ++r) {
            const double a1 = time_block(false);
            const double b1 = time_block(true);
            const double b2 = time_block(true);
            const double a2 = time_block(false);
            a[r] = (a1 + a2) / 2;
            b_times[r] = (b1 + b2) / 2;
        }
        auto median = [](auto times) {
            std::sort(times.begin(), times.end());
            return (times[rounds / 2 - 1] + times[rounds / 2]) / 2;
        };
        const double ua = median(a), ub = median(b_times);
        std::printf("ABBA N=%d K=%d M=%d A=%.3f us B=%.3f us %.3fx %s\n",
                    N, K, M, ua, ub, ua / ub, ub < ua ? "PASS" : "FAIL");
        std::fflush(stdout);
        return ub < ua;
    }
};

void test_gpu() {
    const char* selector = std::getenv("ONEAPI_DEVICE_SELECTOR");
    if (!selector || std::strcmp(selector, "level_zero:5"))
        throw std::runtime_error("requires ONEAPI_DEVICE_SELECTOR=level_zero:5");
    sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order{});
    std::printf("%s %s\n", selector, q.get_device().get_info<sycl::info::device::name>().c_str());
    int cases = 0;
    auto check = [&](Shape shape, bool offset) {
        Problem problem(q, shape, offset);
        for (int m : batches) {
            for (bool bias : {false, true}) {
                problem.parity(m, bias);
                ++cases;
            }
        }
    };
    for (auto shape : production) check(shape, false);
    for (int n : {1, 7, 15, 17, 33})
        for (int k : {64, 512}) check({n, k}, true);
    std::printf("GPU parity=%d failures=0 (0-ULP vs SLM and M=1)\n", cases);
    std::fflush(stdout);
    int wins = 0;
    for (auto shape : production) {
        if (shape.n == 64) continue;
        Problem problem(q, shape, false);
        for (int m : {1, 6, 64, 256, 512}) wins += problem.abba(m);
    }
    if (wins != 20) throw std::runtime_error("ABBA regression");
}
#endif
} // namespace

int main() try {
#ifdef B70_SHARED_HOST_ONLY
    test_cpu();
#else
    test_gpu();
#endif
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL %s\n", e.what());
    return 1;
}
