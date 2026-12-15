// Wave-21B/C Track C. CPU validation by default in the Python harness.
#include "xe2_dsv41_attn.hpp"

#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

namespace {
using namespace b70::dsv41_attn;

struct Shape { int m, n, k; };
constexpr Shape shapes[] = {
    {512, 384, 5120}, {512, 4096, 1280}, // 1214 router and idx_q_b
    {512, 216, 5120}, {256, 216, 5120}, {257, 216, 5120},
    {512, 4096, 1536}, {512, 32, 5120}, {512, 512, 5120}, {256, 128, 512},
    {16, 216, 64}, {31, 17, 128}, {64, 32, 256}, {16, 16, 32}, {17, 31, 96},
    {257, 380, 1280}, {33, 70, 5120}, {32, 64, 32}, {32, 63, 32}, {31, 64, 32},
};
constexpr Shape fallbacks[] = {{15, 216, 64}, {31, 15, 128}, {16, 17, 65}, {33, 70, 63}};
constexpr double max_relative = 2e-4, max_l2_relative = 2e-5, min_cosine = 0.9999999;

struct Comparison {
    double xx = 0, xy = 0, yy = 0, err2 = 0, max_abs = 0, max_rel_err = 0;
    size_t count = 0;

    void add(double ref, double got) {
        if (!std::isfinite(ref) || !std::isfinite(got)) throw std::runtime_error("nonfinite result");
        xx += ref * ref;
        xy += ref * got;
        yy += got * got;
        const double err = std::abs(got - ref);
        err2 += err * err;
        max_abs = std::max(max_abs, err);
        ++count;
        const double rel = ref ? err / std::abs(ref) : (err ? INFINITY : 0.);
        max_rel_err = std::max(max_rel_err, rel);
    }
    double cosine() const { return xy / std::sqrt(xx * yy); }
    double l2_rel_err() const { return xx ? std::sqrt(err2 / xx) : (err2 ? INFINITY : 0.); }
    double max_rms_rel_err() const {
        const double rms = count ? std::sqrt(xx / double(count)) : 0.;
        return rms ? max_abs / rms : (max_abs ? INFINITY : 0.);
    }
    bool passes() const { return max_rel_err <= max_relative && cosine() >= min_cosine; }
    bool passes_gemm() const {
        return l2_rel_err() <= max_l2_relative && max_rms_rel_err() <= max_relative && cosine() >= min_cosine;
    }
};

#ifdef B70_SHARED_HOST_ONLY
float bf16_rne(float f) {
    const uint32_t u = std::bit_cast<uint32_t>(f);
    return std::bit_cast<float>((u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u);
}

void test_split() {
    if (bf16_rne(1.00390625f) != 1.f || bf16_rne(-1.01171875f) != -1.015625f)
        throw std::runtime_error("BF16 halfway rounding");
    std::mt19937 rng(0x21b41u);
    std::uniform_real_distribution<float> dist(-1.f, 1.f);
    Comparison products;
    for (int i = 0; i < 16384; ++i) {
        // Reciprocal powers of two also exercise values outside FP16 range.
        const int e = i % 161 - 80;
        const float w = std::ldexp(dist(rng), e), x = std::ldexp(dist(rng), -e);
        const float wh = bf16_rne(w), wl = bf16_rne(w - wh);
        const float xh = bf16_rne(x), xl = bf16_rne(x - xh);
        products.add(double(w) * x, wh * xh + (wh * xl + wl * xh));
    }
    std::printf("CPU BF16 products=16384 max_rel_err=%.12g cos=%.12g\n",
                products.max_rel_err, products.cosine());
    if (!products.passes()) throw std::runtime_error("BF16 split reference");
}

void test_cpu() {
    using detail::F32Path;
    using detail::validate_matmul_f32;
    // Validation inspects spans only. Use distinct, correctly sized allocations.
    std::vector<float> W(4096 * 1536 + 1), X(512 * 5120 + 1), Y(512 * 4096 + 1), B(4096 + 1);
    float *w = W.data(), *x = X.data(), *y = Y.data(), *b = B.data();
    int checks = 0;
    auto reject = [&](float* weights, float* input, float* output, int m, int n, int k, float* bias) {
        try {
            validate_matmul_f32(weights, input, output, m, n, k, bias, true, true, true);
        } catch (const std::invalid_argument&) {
            ++checks;
            return;
        }
        throw std::runtime_error("invalid GEMM accepted");
    };
    for (int bad : {0, -1}) {
        reject(w, x, y, bad, 16, 32, b);
        reject(w, x, y, 16, bad, 32, b);
        reject(w, x, y, 16, 16, bad, b);
    }
    reject(nullptr, x, y, 16, 16, 32, b);
    reject(w, nullptr, y, 16, 16, 32, b);
    reject(w, x, nullptr, 16, 16, 32, b);
    auto* wrap = reinterpret_cast<float*>(UINTPTR_MAX - 3);
    reject(wrap, x, y, 16, 16, 32, b);
    reject(w, wrap, y, 16, 16, 32, b);
    reject(w, x, wrap, 16, 16, 32, b);
    reject(w, x, y, 16, 16, 32, wrap);
    reject(w, x, y, 16, 16, 32, reinterpret_cast<float*>(reinterpret_cast<uintptr_t>(b) + 1));
    reject(w, x, w + 511, 16, 16, 32, b);
    reject(w, x, x + 511, 16, 16, 32, b);
    reject(w, x, y, 16, 16, 32, y + 255);
    for (bool slm : {false, true}) {
        for (bool exact : {false, true}) {
            auto check = [&](Shape s, bool eligible) {
                const auto [m, n, k] = s;
                const auto old = k % 64 ? F32Path::direct : exact ? F32Path::esimd :
                                 slm ? F32Path::slm : F32Path::direct;
#ifdef B70_XE_LPG
                eligible = false;
#endif
                const auto v1 = eligible ? F32Path::dpas_balanced : old;
                const auto path = eligible && m >= 32 && n >= 64 ? F32Path::dpas_slm_balanced : v1;
                if (validate_matmul_f32(w, x, y, m, n, k, b, slm, exact) != old ||
                    validate_matmul_f32(w, x, y, m, n, k, b, slm, exact, false) != old ||
                    validate_matmul_f32(w, x, y, m, n, k, b, slm, exact, false, false) != old ||
                    validate_matmul_f32(w, x, y, m, n, k, b, slm, exact, true) != path ||
                    validate_matmul_f32(w+1, x+1, y+1, m, n, k, b+1, slm, exact, true, false) != v1 ||
                    validate_matmul_f32(w+1, x+1, y+1, m, n, k, b+1, slm, exact, true, true) != path ||
                    validate_matmul_f32(w, x, y, m, n, k, nullptr, slm, exact, true) != path)
                    throw std::runtime_error("incorrect FP32 dispatch");
                checks += 7;
            };
            for (auto s : shapes) check(s, true);
            for (auto s : fallbacks) check(s, false);
        }
    }
    test_split();
    std::printf("CPU checks=%d failures=0\n", checks);
}
#else
struct Buffer {
    sycl::queue& q;
    float *base, *p;
    Buffer(sycl::queue& queue, size_t count, int offset)
        : q(queue), base(sycl::aligned_alloc_device<float>(64, count + offset, q)) {
        if (!base) throw std::bad_alloc();
        p = base + offset;
    }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() {
        q.wait();
        sycl::free(base, q);
    }

    void fill(size_t count, std::mt19937& rng) {
        std::vector<float> data(count);
        std::uniform_real_distribution<float> dist(-0.7f, 0.7f);
        for (auto& v : data) v = dist(rng);
        q.memcpy(p, data.data(), count * sizeof(float)).wait_and_throw();
    }
};

// Count identical sets of selected experts, allowing reordering within the six.
std::array<int, 6> top6(const float* scores, int n) {
    std::vector<int> ids(n);
    std::iota(ids.begin(), ids.end(), 0);
    std::partial_sort(ids.begin(), ids.begin() + 6, ids.end(), [&](int a, int b) {
        return scores[a] == scores[b] ? a < b : scores[a] > scores[b];
    });
    std::array<int, 6> result;
    std::copy_n(ids.begin(), 6, result.begin());
    std::sort(result.begin(), result.end());
    return result;
}

enum class Arm { esimd_exact, v1, v2 };

struct Problem {
    sycl::queue& q;
    int M, N, K, offset;
    Buffer w, x, b, y;
    Problem(sycl::queue& queue, Shape s, int off = 0)
        : q(queue), M(s.m), N(s.n), K(s.k), offset(off),
          w(q, N * K, off), x(q, M * K, off), b(q, N, off), y(q, M * N + 16, off) {
        std::mt19937 rng(0x21b41u + N * 17 + K);
        w.fill(N * K, rng);
        x.fill(M * K, rng);
        b.fill(N, rng);
    }

    void launch(const float* bias, Arm arm) {
        matmul_f32_f32acc(q, w.p, x.p, y.p, M, N, K, bias, true, true,
                          arm != Arm::esimd_exact, arm != Arm::v1);
    }

    void parity(bool biased, bool fallback, int& cases, int& failures, int& det_repeats) {
        const float* bias = biased ? b.p : nullptr;
        const size_t count = size_t(M) * N, bytes = count * sizeof(float);
        std::vector<float> ref(count), got(count + 16);
        q.memset(y.p, 0xff, bytes);
        matmul_f32_f32acc(q, w.p, x.p, y.p, M, N, K, bias, true, true);
        q.memcpy(ref.data(), y.p, bytes);
        q.memset(y.p, 0x55, bytes);
        launch(bias, Arm::esimd_exact);
        q.memcpy(got.data(), y.p, bytes).wait_and_throw();
        if (std::memcmp(ref.data(), got.data(), bytes)) throw std::runtime_error("0-ULP disabled path");

        const bool slm = !fallback && M >= 32 && N >= 64;
        std::vector<float> v1, repeat(got.size());
        auto check = [&](Arm arm, const char* name) {
            auto run = [&](std::vector<float>& result) {
                const size_t guarded = result.size() * sizeof(float);
                q.memset(y.p, 0xff, guarded);
                launch(bias, arm);
                q.memcpy(result.data(), y.p, guarded).wait_and_throw();
                for (size_t i = count; i < result.size(); ++i)
                    if (std::bit_cast<uint32_t>(result[i]) != 0xffffffffu)
                        throw std::runtime_error("tail overwritten");
            };
            run(got);
            if (fallback && std::memcmp(ref.data(), got.data(), bytes)) throw std::runtime_error("0-ULP fallback");
            if (!v1.empty() && std::memcmp(v1.data(), got.data(), bytes)) throw std::runtime_error("V2 differs from V1");
            for (int i = 0; i < 2; ++i) {
                run(repeat);
                if (std::memcmp(got.data(), repeat.data(), bytes)) throw std::runtime_error("nondeterministic output");
                ++det_repeats;
            }
            Comparison stats;
            for (size_t i = 0; i < count; ++i) stats.add(ref[i], got[i]);
            std::printf("PARITY M=%d N=%d K=%d bias=%d offset=%d path=%s fallback=%d disabled_ulp=0 "
                        "l2_rel_err=%.12g max_rms_rel_err=%.12g cos=%.12g\n",
                        M, N, K, biased, offset, name, fallback, stats.l2_rel_err(), stats.max_rms_rel_err(), stats.cosine());
            if ((N == 216 || N == 384) && K == 5120) {
                int matches = 0;
                for (int r = 0; r < M; ++r)
                    matches += top6(ref.data() + r * N, N) == top6(got.data() + r * N, N);
                std::printf("ROUTER M=%d N=%d bias=%d path=%s top6_matches=%d/%d rate=%.9f\n",
                            M, N, biased, name, matches, M, double(matches) / M);
                failures += matches != M;
            }
            std::fflush(stdout);
            failures += !stats.passes_gemm();
            ++cases;
        };
        if (slm) {
            check(Arm::v1, "v1");
            v1 = got;
        }
        // The default request exercises both dispatch cutoffs and exact fallback.
        check(Arm::v2, fallback ? "fallback" : slm ? "v2" : "v1");
    }

    void abba(Arm baseline, Arm candidate) {
        constexpr int reps = 8, rounds = 8;
        const float* bias = N == 216 ? b.p : nullptr;
        auto block = [&](Arm arm) {
            const auto start = std::chrono::steady_clock::now();
            for (int i = 0; i < reps; ++i) launch(bias, arm);
            q.wait_and_throw();
            return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count() / reps;
        };
        std::array<double, rounds> a{}, b_times{};
        for (int r = 0; r < rounds; ++r) {
            const double a1 = block(baseline);
            const double b1 = block(candidate);
            const double b2 = block(candidate);
            const double a2 = block(baseline);
            a[r] = (a1 + a2) / 2;
            b_times[r] = (b1 + b2) / 2;
        }
        auto median = [](auto times) {
            std::sort(times.begin(), times.end());
            return (times[rounds / 2 - 1] + times[rounds / 2]) / 2;
        };
        const double ua = median(a), ub = median(b_times);
        std::printf("ABBA M=%d N=%d K=%d %s_us=%.3f %s_us=%.3f speedup=%.4fx\n",
                    M, N, K, baseline == Arm::v1 ? "v1" : "esimd_exact", ua,
                    candidate == Arm::v1 ? "v1" : "v2_slm", ub, ua / ub);
        std::fflush(stdout);
    }
};

void test_gpu() {
    const char* selector = std::getenv("ONEAPI_DEVICE_SELECTOR");
    if (!selector || !*selector) throw std::runtime_error("select one device with ONEAPI_DEVICE_SELECTOR");
    sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order{});
    std::printf("%s %s\n", selector, q.get_device().get_info<sycl::info::device::name>().c_str());
    int cases = 0, failures = 0, det_repeats = 0;
    auto check = [&](Shape s, bool fallback, int offset = 0) {
        Problem problem(q, s, offset);
        for (bool bias : {false, true}) problem.parity(bias, fallback, cases, failures, det_repeats);
    };
    for (auto s : shapes) check(s, false);
    for (auto s : fallbacks) check(s, true);
    check({257, 380, 1280}, false, 1);
    check({33, 70, 5120}, false, 1);
    std::printf("GPU parity=%d failures=%d det_repeats=%d\n", cases, failures, det_repeats);
    if (det_repeats != 2 * cases) throw std::runtime_error("missing deterministic repeats");
    // Collect diagnostic timings even when cancellation fails a relative-error gate.
    for (auto s : shapes) {
        if (s.m != 512 || s.n < 64) continue;
        Problem problem(q, s);
        if (s.n == 216 || s.n == 512 || s.k == 1536) problem.abba(Arm::esimd_exact, Arm::v1);
        if (s.k != 1536) {
            problem.abba(Arm::v1, Arm::v2);
            problem.abba(Arm::esimd_exact, Arm::v2);
        }
    }
    if (failures) throw std::runtime_error("BF16 DPAS parity threshold");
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
