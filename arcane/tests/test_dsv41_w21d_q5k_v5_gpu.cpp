// Wave-21D Track B: opt-in 0-ULP Q5_K V5 candidates, physical Card 5 only.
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
constexpr std::array<int, 4> kExactMs{128, 256, 257, 512};
int checks = 0;

void check(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
    ++checks;
}

void cpu_tests() {
    for (int m : kExactMs) {
        const int woa = pf::q5k_v5_woa_cfg(m);
        check(woa >= 0 && woa <= 3, "wo_a V5 selector");
        for (auto [n, k] : {std::pair<int, int>{5120, 4096}, {32768, 1280}, {1280, 5120}, {5120, 2304}}) {
            const int c = pf::q5k_v5_dense_cfg(n, k, m);
            check(c >= 0 && c <= 3, "dense V5 selector");
        }
    }
    check(pf::q5k_v5_dense_cfg(5120, 4096, 512) == 0, "dense prefetch must stay rejected");
    check(pf::q5k_v5_dense_cfg(1280, 5120, 256) == 3 &&
          pf::q5k_v5_dense_cfg(1280, 5120, 512) == 3, "wq_a NT2/RP2 promotion");
    std::printf("CPU checks=%d failures=0 CANDIDATES=3\n", checks);
}

#ifdef TEST_GPU_MODE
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
    void poison(size_t count) { q.memset(p, 0xff, count * sizeof(T)); }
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
double bench(sycl::queue& q, Launch launch, int iters = 6) {
    using Clock = std::chrono::steady_clock;
    launch();
    q.wait_and_throw();
    std::array<double, 3> us{};
    for (double& t : us) {
        const auto start = Clock::now();
        for (int i = 0; i < iters; ++i) launch();
        q.wait_and_throw();
        t = std::chrono::duration<double, std::micro>(Clock::now() - start).count() / iters;
    }
    std::sort(us.begin(), us.end());
    return us[1];
}

template<class Fa, class Fb>
std::pair<double, double> abba(sycl::queue& q, Fa a, Fb b) {
    const double a1 = bench(q, a), b1 = bench(q, b), b2 = bench(q, b), a2 = bench(q, a);
    return {(a1 + a2) / 2, (b1 + b2) / 2};
}

struct Aggregate {
    const char* label;
    double base = 0.0, best = 0.0, ratio = 1.0;
    int candidate = 0;
};
std::array<Aggregate, 5> aggregate{{{"wo_a"}, {"wo_b"}, {"wq_b"}, {"wq_a"}, {"shexp_down"}}};

void record(int slot, const std::array<double, 4>& bases, const std::array<double, 4>& times) {
    int arms = 0;
    for (int c : {1, 3}) {
        if (times[c] > 0.0) {
            aggregate[slot].base += bases[c];
            ++arms;
        }
    }
    aggregate[slot].base /= arms;
    aggregate[slot].best = aggregate[slot].base;
    for (int c : {1, 3}) {
        const double ratio = times[c] > 0.0 ? bases[c] / times[c] : 0.0;
        if (ratio >= 1.03 && times[c] < aggregate[slot].best) {
            aggregate[slot].best = times[c];
            aggregate[slot].candidate = c;
            aggregate[slot].ratio = ratio;
        }
    }
}

void dense_v4(sycl::queue& q, const uint8_t* w, const hf* x, const float* sx, float* y, int M, int N, int K) {
    pf::launch_dsv41_q5k_v4<8, 2, 4, false, false, true>(q, w, x, sx, y, nullptr, nullptr, M, N, K, 1, K, N);
}

void dense(sycl::queue& q, const uint8_t* w, const hf* x, const float* sx, float* y,
           int M, int N, int K, bool v5) {
    check(pf::try_launch_dsv41_q5k_prefill_fp16(q, w, x, sx, y, M, N, K, true, true, true, v5),
          "dense shipped entry");
}

void woa_v4(sycl::queue& q, const uint8_t* w, const hf* x, const float* sx,
            float* y, hf* yh, float* ys, int M) {
    pf::launch_dsv41_q5k_v4<8, 2, 4, true, true, true>(q, w, x, sx, y, yh, ys, M, pf::kWoaN, pf::kWoaK,
                                                        pf::kWoaGroups, pf::kWoaXPitch, pf::kWoaYPitch);
}

void woa(sycl::queue& q, const uint8_t* w, const hf* x, const float* sx,
         float* y, hf* yh, float* ys, int M, bool v5) {
    check(pf::try_launch_dsv41_q5k_grouped_woa_fp16(q, w, x, sx, y, yh, ys, M, true, true, true, v5),
          "wo_a shipped entry");
}

void dense_prefill(sycl::queue& q, std::mt19937& rng) {
    struct Shape { const char* label; int N, K, slot; };
    constexpr Shape shapes[] = {{"wo_b", 5120, 4096, 1}, {"wq_b", 32768, 1280, 2},
                                {"wq_a", 1280, 5120, 3}, {"shexp_down", 5120, 2304, 4}};
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    constexpr int MM = 512;
    for (const auto& s : shapes) {
        std::printf("DENSE_BEGIN %s\n", s.label);
        Buffer<uint8_t> w(q, weights(s.N, s.K, rng));
        check(dp::repack_dense_to_xmx_gpu_inplace(q, GGML_Q5_K, w.p, s.N, s.K), "dense repack");
        Floats x(size_t(MM) * s.K);
        for (auto& v : x) v = dist(rng);
        Buffer<float> dx(q, x), xs(q, size_t(MM) * s.K / 32);
        Buffer<float> yb(q, size_t(MM) * s.N), yc(q, size_t(MM) * s.N);
        Buffer<hf> xh(q, size_t(MM) * s.K);
        pf::launch_pack_f32_to_fp16_sum(q, dx.p, xh.p, xs.p, MM, s.K);
        for (int m : kExactMs) {
            dense(q, w.p, xh.p, xs.p, yb.p, m, s.N, s.K, false);
            const Floats ref = yb.read(size_t(m) * s.N);
            for (int candidate : {3}) {
                std::printf("DENSE_EXACT %s M=%d C=%d\n", s.label, m, candidate);
                yc.poison(size_t(m) * s.N);
                pf::launch_dsv41_q5k_v5_candidate(candidate, q, w.p, xh.p, xs.p, yc.p, nullptr, nullptr,
                                                   m, s.N, s.K, 1, s.K, s.N);
                parity(same(yc.read(size_t(m) * s.N), ref), "dense V5 vs allow_v5=false 0-ULP");
            }
            yc.poison(size_t(m) * s.N);
            dense(q, w.p, xh.p, xs.p, yc.p, m, s.N, s.K, true);
            parity(same(yc.read(size_t(m) * s.N), ref), "dense shipped V5 0-ULP");
        }
        yc.poison(size_t(MM) * s.N);
        dense_v4(q, w.p, xh.p, xs.p, yc.p, MM, s.N, s.K);
        dense(q, w.p, xh.p, xs.p, yb.p, MM, s.N, s.K, false);
        parity(same(yc.read(size_t(MM) * s.N), yb.read(size_t(MM) * s.N)), "dense allow_v5=false V4 identity");
        std::array<double, 4> bases512{}, times512{};
        for (int m : {256, 512}) {
            auto base = [&] { dense(q, w.p, xh.p, xs.p, yb.p, m, s.N, s.K, false); };
            std::array<double, 4> bases{}, times{};
            for (int candidate : {3}) {
                std::printf("DENSE_ABBA %s M=%d C=%d\n", s.label, m, candidate);
                auto cand = [&] {
                    pf::launch_dsv41_q5k_v5_candidate(candidate, q, w.p, xh.p, xs.p, yc.p, nullptr, nullptr,
                                                       m, s.N, s.K, 1, s.K, s.N);
                };
                const auto [v4, v5] = abba(q, base, cand);
                bases[candidate] = v4;
                times[candidate] = v5;
                std::printf("ABBA %-10s M=%3d C%d V4_us=%10.3f V5_us=%10.3f V4/V5=%7.4f exact=yes\n",
                            s.label, m, candidate, v4, v5, v4 / v5);
            }
            if (m == 512) { bases512 = bases; times512 = times; }
        }
        record(s.slot, bases512, times512);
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
    for (int m : kExactMs) {
        woa(q, w.p, xh.p, xs.p, yb.p, yhb.p, ysb.p, m, false);
        const Floats rf = yb.read(size_t(m) * YP), rs = ysb.read(size_t(m) * YP / 32);
        const Halves rh = yhb.read(size_t(m) * YP);
        for (int candidate : {1, 3}) {
            for (int with_f32 = 0; with_f32 < 2; ++with_f32) {
                yc.poison(size_t(m) * YP); yhc.poison(size_t(m) * YP); ysc.poison(size_t(m) * YP / 32);
                pf::launch_dsv41_q5k_v5_candidate(candidate, q, w.p, xh.p, xs.p, with_f32 ? yc.p : nullptr,
                    yhc.p, ysc.p, m, N, K, G, XP, YP);
                const bool y_ok = !with_f32 || same(yc.read(size_t(m) * YP), rf);
                const bool h_ok = same(yhc.read(size_t(m) * YP), rh);
                const bool s_ok = same(ysc.read(size_t(m) * YP / 32), rs);
                if (!(y_ok && h_ok && s_ok))
                    std::printf("MISMATCH wo_a M=%d C=%d cat_f32=%d Y=%d YH=%d YS=%d\n",
                                m, candidate, with_f32, int(y_ok), int(h_ok), int(s_ok));
                parity(y_ok && h_ok && s_ok, "wo_a V5 fused/null cat_f32 0-ULP");
            }
        }
        for (int with_f32 = 0; with_f32 < 2; ++with_f32) {
            woa(q, w.p, xh.p, xs.p, with_f32 ? yc.p : nullptr, yhc.p, ysc.p, m, true);
            const bool y_ok = !with_f32 || same(yc.read(size_t(m) * YP), rf);
            parity(y_ok && same(yhc.read(size_t(m) * YP), rh) && same(ysc.read(size_t(m) * YP / 32), rs),
                   "wo_a shipped V5 fused/null cat_f32 0-ULP");
        }
    }
    woa_v4(q, w.p, xh.p, xs.p, yc.p, yhc.p, ysc.p, MM);
    woa(q, w.p, xh.p, xs.p, yb.p, yhb.p, ysb.p, MM, false);
    parity(same(yc.read(size_t(MM) * YP), yb.read(size_t(MM) * YP)) &&
           same(yhc.read(size_t(MM) * YP), yhb.read(size_t(MM) * YP)) &&
           same(ysc.read(size_t(MM) * YP / 32), ysb.read(size_t(MM) * YP / 32)), "wo_a allow_v5=false V4 identity");
    std::array<double, 4> bases512{}, times512{};
    for (int m : {256, 512}) {
        auto base = [&] { woa(q, w.p, xh.p, xs.p, yb.p, yhb.p, ysb.p, m, false); };
        std::array<double, 4> bases{}, times{};
        for (int candidate : {1, 3}) {
            auto cand = [&] {
                pf::launch_dsv41_q5k_v5_candidate(candidate, q, w.p, xh.p, xs.p, yc.p, yhc.p, ysc.p,
                                                   m, N, K, G, XP, YP);
            };
            const auto [v4, v5] = abba(q, base, cand);
            bases[candidate] = v4;
            times[candidate] = v5;
            std::printf("ABBA %-10s M=%3d C%d V4_us=%10.3f V5_us=%10.3f V4/V5=%7.4f exact=yes\n",
                        "wo_a", m, candidate, v4, v5, v4 / v5);
        }
        if (m == 512) { bases512 = bases; times512 = times; }
    }
    record(0, bases512, times512);
}

void gpu_tests() {
    static_assert(pf::EsimdDsv41Q5KPrefillV5Kernel<8, 4, false, false, 1, true>::SLM == 18 * 1024);
    static_assert(pf::EsimdDsv41Q5KPrefillV5Kernel<8, 4, true, true, 1, true>::SLM == 32 * 1024);
    static_assert(pf::EsimdDsv41Q5KPrefillV5Kernel<8, 4, false, false, 2, false>::SLM == 36 * 1024);
    static_assert(pf::EsimdDsv41Q5KPrefillV5Kernel<8, 2, false, false, 2, false>::SLM == 36 * 1024);
    sycl::queue q{sycl::gpu_selector_v, sycl::property::queue::in_order{}};
    const char* selector = std::getenv("ONEAPI_DEVICE_SELECTOR");
    std::printf("device=%s ONEAPI_DEVICE_SELECTOR=%s\n",
                q.get_device().get_info<sycl::info::device::name>().c_str(), selector ? selector : "(unset)");
    check(selector && std::string(selector) == "level_zero:5", "physical Card 5 required");
    std::mt19937 rng(0x21d5);
    woa_prefill(q, rng);
    dense_prefill(q, rng);
    double base = 0.0, best = 0.0;
    for (const auto& a : aggregate) {
        base += a.base;
        best += a.best;
        std::printf("PROMOTE %-10s M=512 candidate=%d V4_us=%10.3f selected_us=%10.3f speedup=%7.4f\n",
                    a.label, a.candidate, a.base, a.best, a.ratio);
    }
    std::printf("AGGREGATE_WEIGHTED M=512 V4_us=%10.3f V5_us=%10.3f speedup=%7.4f\n", base, best, base / best);
    std::printf("0-ULP memcmp==0: %d/%d\n", parity_ok, parity_total);
    std::printf("GPU checks=%d failures=0\n", checks);
}
#endif
} // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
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
        std::fprintf(stderr, "Wave-21D FAIL: %s\n", e.what());
        return 1;
    }
    return 0;
}
