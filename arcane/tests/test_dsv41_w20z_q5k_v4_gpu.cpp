// Wave-20Z Track B: three 0-ULP Q5_K V4 candidates, physical Card 5 only.
#define B70_DSV41_Q5K_PREFILL_LIGHT 1
#include "deepseek41_prefill_fast.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace b70;
namespace pf = b70::dsv41_prefill_fast;
using Bytes = std::vector<uint8_t>;
using Floats = std::vector<float>;
using Halves = std::vector<sycl::half>;
constexpr std::array<int, 7> kExactMs{64, 128, 192, 255, 256, 257, 512};
int checks = 0;

void check(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
    ++checks;
}

void cpu_tests() {
    for (int n : {512, 1280, 2304, 5120, 32768})
        for (int m : kExactMs) {
            const int c = pf::q5k_v4_dense_cfg(n, m);
            check(c == 0 || c == 424 || c == 444 || c == 824, "dense V4 selector encoding");
        }
    for (int m : kExactMs) {
        const int c = pf::q5k_v4_woa_cfg(m);
        check(c == 0 || c == 424 || c == 824, "wo_a V4 selector encoding");
    }
    std::printf("CPU checks=%d failures=0 CANDIDATES=3\n", checks);
}

#ifdef TEST_GPU_MODE
constexpr std::array<int, 4> kBenchMs{128, 256, 257, 512};
int parity_ok = 0, parity_total = 0;

void parity(bool ok, const char* what) {
    ++parity_total;
    parity_ok += ok;
    check(ok, what);
}

template<class T>
bool same(const std::vector<T>& a, const std::vector<T>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0;
}

namespace dp = b70::dense_kquant_iq4xs_dpas;
using hf = sycl::half;

template<class T>
struct Buffer {
    sycl::queue& q;
    T* p;
    size_t n;
    Buffer(sycl::queue& queue, size_t count) : q(queue), p(sycl::aligned_alloc_device<T>(64, count, q)), n(count) {
        if (!p) throw std::bad_alloc();
    }
    Buffer(sycl::queue& queue, const std::vector<T>& v) : Buffer(queue, v.size()) {
        q.memcpy(p, v.data(), v.size() * sizeof(T)).wait_and_throw();
    }
    Buffer(const Buffer&) = delete;
    ~Buffer() { q.wait(); sycl::free(p, q); }
    std::vector<T> read(size_t count) const {
        std::vector<T> v(count);
        q.wait_and_throw();
        q.memcpy(v.data(), p, count * sizeof(T)).wait_and_throw();
        return v;
    }
    void poison(size_t count) {
        q.memset(p, 0xff, count * sizeof(T));
    }
};

Bytes weights(int N, int K, std::mt19937& rng) {
    const size_t block = ggml_block_bytes(GGML_Q5_K);
    Bytes w(size_t(N) * ggml_row_bytes(GGML_Q5_K, K));
    for (auto& v : w) v = uint8_t(rng());
    for (size_t i = 0; i < w.size(); i += block) {
        const uint16_t d = (4u << 10) | (rng() & 1023u), dm = (8u << 10) | (rng() & 1023u);
        std::memcpy(w.data() + i, &d, 2);
        std::memcpy(w.data() + i + 2, &dm, 2);
    }
    return w;
}

template<class Launch>
double bench(sycl::queue& q, Launch launch, int iters = 8) {
    using Clock = std::chrono::steady_clock;
    launch();
    q.wait_and_throw();
    std::array<double, 5> us{};
    for (double& t : us) {
        const auto start = Clock::now();
        for (int i = 0; i < iters; ++i) launch();
        q.wait_and_throw();
        t = std::chrono::duration<double, std::micro>(Clock::now() - start).count() / iters;
    }
    std::sort(us.begin(), us.end());
    return us[2];
}

template<class Fa, class Fb>
std::pair<double, double> abba(sycl::queue& q, Fa a, Fb b) {
    const double a1 = bench(q, a), b1 = bench(q, b), b2 = bench(q, b), a2 = bench(q, a);
    return {(a1 + a2) / 2, (b1 + b2) / 2};
}

void dense_v3(sycl::queue& q, const uint8_t* w, const hf* x, const float* sx, float* y,
              int M, int N, int K, bool selected) {
    if (selected && pf::q5k_v3_dense_cfg(N, M) == 46)
        pf::launch_dsv41_q5k_v3<4, 2, 6>(q, w, x, sx, y, nullptr, nullptr, M, N, K, 1, K, N);
    else
        pf::launch_dsv41_q5k_v3<4, 2, 4>(q, w, x, sx, y, nullptr, nullptr, M, N, K, 1, K, N);
}

void dense_v4(int candidate, sycl::queue& q, const uint8_t* w, const hf* x, const float* sx, float* y,
              int M, int N, int K) {
    if (candidate == 1)
        pf::launch_dsv41_q5k_v4<4, 2, 4, false, false, true>(q, w, x, sx, y, nullptr, nullptr, M, N, K, 1, K, N);
    else if (candidate == 2)
        pf::launch_dsv41_q5k_v4<8, 2, 4, false, false, true>(q, w, x, sx, y, nullptr, nullptr, M, N, K, 1, K, N);
    else if (candidate == 3)
        pf::launch_dsv41_q5k_v4<4, 4, 4, false, false, false>(q, w, x, sx, y, nullptr, nullptr, M, N, K, 1, K, N);
    else
        throw std::invalid_argument("dense candidate");
}

void woa_v4(int candidate, sycl::queue& q, const uint8_t* w, const hf* x, const float* sx,
            float* y, hf* yh, float* ys, int M) {
    if (candidate == 1)
        pf::launch_dsv41_q5k_v4<4, 2, 4, true, true, true>(q, w, x, sx, y, yh, ys, M, pf::kWoaN, pf::kWoaK,
                                                            pf::kWoaGroups, pf::kWoaXPitch, pf::kWoaYPitch);
    else if (candidate == 2)
        pf::launch_dsv41_q5k_v4<8, 2, 4, true, true, true>(q, w, x, sx, y, yh, ys, M, pf::kWoaN, pf::kWoaK,
                                                            pf::kWoaGroups, pf::kWoaXPitch, pf::kWoaYPitch);
    else
        throw std::invalid_argument("wo_a candidate");
}

void dense_prefill(sycl::queue& q, std::mt19937& rng) {
    struct Shape { const char* label; int N, K; };
    constexpr Shape shapes[] = {{"wo_b", 5120, 8192}, {"wq_b", 32768, 1280}, {"wq_a", 1280, 5120},
                                {"wkv", 512, 5120}, {"shexp_down", 5120, 2304}};
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    constexpr int MM = 512;
    for (const auto& s : shapes) {
        Buffer<uint8_t> w(q, weights(s.N, s.K, rng));
        check(dp::repack_dense_to_xmx_gpu_inplace(q, GGML_Q5_K, w.p, s.N, s.K), "dense repack");
        Floats x(size_t(MM) * s.K);
        for (auto& v : x) v = dist(rng);
        Buffer<float> dx(q, x), xs(q, size_t(MM) * s.K / 32);
        Buffer<float> yb(q, size_t(MM) * s.N), yc(q, size_t(MM) * s.N);
        Buffer<hf> xh(q, size_t(MM) * s.K);
        pf::launch_pack_f32_to_fp16_sum(q, dx.p, xh.p, xs.p, MM, s.K);
        for (int m : kExactMs) {
            auto reference = [&] { dense_v3(q, w.p, xh.p, xs.p, yb.p, m, s.N, s.K, false); };
            reference();
            const Floats ref = yb.read(size_t(m) * s.N);
            for (int candidate = 1; candidate <= 3; ++candidate) {
                yc.poison(size_t(m) * s.N);
                dense_v4(candidate, q, w.p, xh.p, xs.p, yc.p, m, s.N, s.K);
                parity(same(yc.read(size_t(m) * s.N), ref), "dense V4 vs V3 0-ULP");
            }
            if (pf::q5k_wins(s.N, s.K, m)) {
                yc.poison(size_t(m) * s.N);
                check(pf::try_launch_dsv41_q5k_prefill_fp16(q, w.p, xh.p, xs.p, yc.p, m, s.N, s.K,
                                                            true, true, true), "dense shipped entry");
                parity(same(yc.read(size_t(m) * s.N), ref), "dense shipped V4/V3 0-ULP");
            }
        }
        yc.poison(size_t(512) * s.N);
        check(pf::try_launch_dsv41_q5k_prefill_fp16(q, w.p, xh.p, xs.p, yc.p, 512, s.N, s.K,
                                                    true, true, false), "dense allow_v4=false");
        dense_v3(q, w.p, xh.p, xs.p, yb.p, 512, s.N, s.K, false);
        parity(same(yc.read(size_t(512) * s.N), yb.read(size_t(512) * s.N)), "dense V4 toggle");
        for (int m : kBenchMs) {
            auto base = [&] { dense_v3(q, w.p, xh.p, xs.p, yb.p, m, s.N, s.K, true); };
            for (int candidate = 1; candidate <= 3; ++candidate) {
                auto cand = [&] { dense_v4(candidate, q, w.p, xh.p, xs.p, yc.p, m, s.N, s.K); };
                const auto [v3, v4] = abba(q, base, cand);
                std::printf("ABBA %-10s M=%3d C%d V3_us=%10.3f V4_us=%10.3f V4/V3=%7.4f exact=yes\n",
                            s.label, m, candidate, v3, v4, v3 / v4);
            }
        }
    }
}

void woa_prefill(sycl::queue& q, std::mt19937& rng) {
    constexpr int G = pf::kWoaGroups, N = pf::kWoaN, K = pf::kWoaK, XP = pf::kWoaXPitch, YP = pf::kWoaYPitch;
    constexpr int MM = 512;
    const size_t group_bytes = size_t(N) * ggml_row_bytes(GGML_Q5_K, K);
    Bytes raw;
    for (int g = 0; g < G; ++g) {
        const Bytes part = weights(N, K, rng);
        raw.insert(raw.end(), part.begin(), part.end());
    }
    Buffer<uint8_t> w(q, raw);
    for (int g = 0; g < G; ++g)
        check(dp::repack_dense_to_xmx_gpu_inplace(q, GGML_Q5_K, w.p + g * group_bytes, N, K), "wo_a repack");
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    Floats x(size_t(MM) * XP);
    for (auto& v : x) v = dist(rng);
    Buffer<float> dx(q, x), xs(q, size_t(MM) * XP / 32), yb(q, size_t(MM) * YP), ysb(q, size_t(MM) * YP / 32),
        yc(q, size_t(MM) * YP), ysc(q, size_t(MM) * YP / 32);
    Buffer<hf> xh(q, size_t(MM) * XP), yhb(q, size_t(MM) * YP), yhc(q, size_t(MM) * YP);
    pf::launch_pack_f32_to_fp16_sum(q, dx.p, xh.p, xs.p, MM, XP);
    auto reference = [&](int m) {
        pf::launch_dsv41_q5k_v3<4, 2, 4, true, true>(q, w.p, xh.p, xs.p, yb.p, yhb.p, ysb.p,
                                                      m, N, K, G, XP, YP);
    };
    for (int m : kExactMs) {
        reference(m);
        const Floats rf = yb.read(size_t(m) * YP), rs = ysb.read(size_t(m) * YP / 32);
        const Halves rh = yhb.read(size_t(m) * YP);
        for (int candidate = 1; candidate <= 2; ++candidate) {
            yc.poison(size_t(m) * YP);
            yhc.poison(size_t(m) * YP);
            ysc.poison(size_t(m) * YP / 32);
            woa_v4(candidate, q, w.p, xh.p, xs.p, yc.p, yhc.p, ysc.p, m);
            parity(same(yc.read(size_t(m) * YP), rf) && same(yhc.read(size_t(m) * YP), rh) &&
                   same(ysc.read(size_t(m) * YP / 32), rs), "wo_a V4 vs V3 Y/YH/YS 0-ULP");
        }
        yc.poison(size_t(m) * YP);
        yhc.poison(size_t(m) * YP);
        ysc.poison(size_t(m) * YP / 32);
        check(pf::try_launch_dsv41_q5k_grouped_woa_fp16(q, w.p, xh.p, xs.p, yc.p, yhc.p, ysc.p, m,
                                                        true, true, true), "wo_a shipped entry");
        parity(same(yc.read(size_t(m) * YP), rf) && same(yhc.read(size_t(m) * YP), rh) &&
               same(ysc.read(size_t(m) * YP / 32), rs), "wo_a shipped V4/V3 0-ULP");
        yhc.poison(size_t(m) * YP);
        ysc.poison(size_t(m) * YP / 32);
        check(pf::try_launch_dsv41_q5k_grouped_woa_fp16(q, w.p, xh.p, xs.p, nullptr, yhc.p, ysc.p, m,
                                                        true, true, true), "wo_a skip_cat_f32 shipped entry");
        parity(same(yhc.read(size_t(m) * YP), rh) &&
               same(ysc.read(size_t(m) * YP / 32), rs), "wo_a skip_cat_f32 V4/V3 YH/YS 0-ULP");
    }
    yc.poison(size_t(512) * YP);
    yhc.poison(size_t(512) * YP);
    ysc.poison(size_t(512) * YP / 32);
    check(pf::try_launch_dsv41_q5k_grouped_woa_fp16(q, w.p, xh.p, xs.p, yc.p, yhc.p, ysc.p, 512,
                                                    true, true, false), "wo_a allow_v4=false");
    reference(512);
    parity(same(yc.read(size_t(512) * YP), yb.read(size_t(512) * YP)) &&
           same(yhc.read(size_t(512) * YP), yhb.read(size_t(512) * YP)) &&
           same(ysc.read(size_t(512) * YP / 32), ysb.read(size_t(512) * YP / 32)), "wo_a V4 toggle");
    for (int m : kBenchMs) {
        auto base = [&] { reference(m); };
        for (int candidate = 1; candidate <= 2; ++candidate) {
            auto cand = [&] { woa_v4(candidate, q, w.p, xh.p, xs.p, yc.p, yhc.p, ysc.p, m); };
            const auto [v3, v4] = abba(q, base, cand);
            std::printf("ABBA %-10s M=%3d C%d V3_us=%10.3f V4_us=%10.3f V4/V3=%7.4f exact=yes\n",
                        "wo_a", m, candidate, v3, v4, v3 / v4);
        }
    }
}

void gpu_tests() {
    static_assert(pf::EsimdDsv41Q5KPrefillV4Kernel<4, 2, 4, false, false, true>::SLM == 18 * 1024);
    static_assert(pf::EsimdDsv41Q5KPrefillV4Kernel<8, 2, 4, true, true, true>::SLM == 32 * 1024);
    static_assert(pf::EsimdDsv41Q5KPrefillV4Kernel<4, 4, 4, false, false, false>::SLM == 32 * 1024);
    sycl::queue q{sycl::gpu_selector_v, sycl::property::queue::in_order{}};
    const char* selector = std::getenv("ONEAPI_DEVICE_SELECTOR");
    std::printf("device=%s ONEAPI_DEVICE_SELECTOR=%s\n",
                q.get_device().get_info<sycl::info::device::name>().c_str(), selector ? selector : "(unset)");
    check(selector && std::string(selector) == "level_zero:5", "physical Card 5 required");
    std::mt19937 rng(0x20af);
    woa_prefill(q, rng);
    dense_prefill(q, rng);
    std::printf("0-ULP memcmp==0: %d/%d\n", parity_ok, parity_total);
    std::printf("GPU checks=%d failures=0\n", checks);
}
#endif
} // namespace

int main(int argc, char** argv) {
    try {
        cpu_tests();
        if (argc == 2 && std::string(argv[1]) == "--gpu") {
#ifdef TEST_GPU_MODE
            gpu_tests();
#else
            throw std::runtime_error("GPU support required");
#endif
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Wave-20Z FAIL: %s\n", e.what());
        return 1;
    }
    return 0;
}
