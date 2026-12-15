// Wave-21B Track B: 0-ULP Q5_K DualShexp V4 and RMSNorm+PackF16Sum fusion.
#include "xe2_dsv41_attn.hpp"
#include "deepseek41_prefill_fast.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
using namespace b70;
namespace pf = b70::dsv41_prefill_fast;
using Bytes = std::vector<uint8_t>;
using Floats = std::vector<float>;
[[maybe_unused]] constexpr std::array<int, 8> kDualMs{16, 32, 64, 128, 255, 256, 257, 512};
constexpr std::array<int, 8> kFuseMs{1, 16, 17, 128, 255, 256, 257, 512};
[[maybe_unused]] constexpr std::array<int, 4> kBenchMs{128, 256, 257, 512};
int checks = 0;

void check(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
    ++checks;
}
const void* A(uintptr_t p) { return reinterpret_cast<const void*>(p); }

void cpu_tests() {
    constexpr uintptr_t wg = 0x10000000, wu = 0x20000000, x = 0x40000000,
                        sx = 0x50000000, ah = 0x60000000, as = 0x70000000;
    auto dual = [&](uintptr_t WG, uintptr_t WU, uintptr_t X, uintptr_t SX, uintptr_t AH, uintptr_t AS,
                    int m = 256, int ff = 2304, int e = 5120, float limit = 30.0f) {
        return pf::valid_q5k_dual_shexp_pf_io(A(WG), A(WU), A(X), A(SX), A(AH), A(AS), limit, m, ff, e);
    };
    for (int m : {64, 128, 255, 256, 257, 512}) check(dual(wg, wu, x, sx, ah, as, m), "valid dual shape");
    for (int m : {0, 1, 16, 32, 63, 513}) check(!dual(wg, wu, x, sx, ah, as, m), "dual M bounds");
    check(!dual(wg, wu, x, sx, ah, as, 256, 2305) && !dual(wg, wu, x, sx, ah, as, 256, 2304, 5121),
          "dual fixed shape");
    check(!dual(0, wu, x, sx, ah, as) && !dual(wg, 0, x, sx, ah, as) &&
          !dual(wg, wu, 0, sx, ah, as) && !dual(wg, wu, x, 0, ah, as) &&
          !dual(wg, wu, x, sx, 0, as) && !dual(wg, wu, x, sx, ah, 0), "dual null rejection");
    check(!dual(wg + 8, wu, x, sx, ah, as) && !dual(wg, wu + 8, x, sx, ah, as) &&
          !dual(wg, wu, x + 32, sx, ah, as) && !dual(wg, wu, x, sx + 32, ah, as) &&
          !dual(wg, wu, x, sx, ah + 32, as) && !dual(wg, wu, x, sx, ah, as + 32),
          "dual alignment rejection");
    check(!dual(wg, wu, x, sx, ah, as, 256, 2304, 5120, 0.0f) &&
          !dual(wg, wu, x, sx, ah, as, 256, 2304, 5120,
                std::numeric_limits<float>::quiet_NaN()), "dual clamp rejection");
    const std::array<uintptr_t, 6> p{wg, wu, x, sx, ah, as};
    for (int i = 0; i < 6; ++i)
        for (int j = 0; j < 6; ++j)
            if (i != j) {
                uintptr_t v[6] = {wg, wu, x, sx, ah, as};
                v[i] = p[j] + 64;
                check(!dual(v[0], v[1], v[2], v[3], v[4], v[5]), "dual pairwise disjointness");
            }
    check(!dual(UINTPTR_MAX - 63, wu, x, sx, ah, as) &&
          !dual(wg, wu, UINTPTR_MAX - 63, sx, ah, as) &&
          !dual(wg, wu, x, sx, ah, UINTPTR_MAX - 63), "dual wrapping pointers");

    constexpr uintptr_t w = 0x20000000, y = 0x48000000, yh = 0x60000000, ys = 0x70000000;
    auto fused = [&](uintptr_t X, uintptr_t W, uintptr_t Y, uintptr_t YH, uintptr_t YS,
                     int m = 17, int dim = 1536, float eps = 1e-6f) {
        return pf::valid_rms_norm_pack_f16_sum(A(X), A(W), A(Y), A(YH), A(YS), m, dim, eps);
    };
    for (int dim : {1536, 5120})
        for (int m : kFuseMs) check(fused(x, w, y, yh, ys, m, dim), "valid fused shape");
    check(fused(x, w, x, yh, ys), "fused in-place FP32 output");
    for (int m : {0, -1}) check(!fused(x, w, y, yh, ys, m), "fused M bounds");
    for (int dim : {0, 16, 33, 1538}) check(!fused(x, w, y, yh, ys, 17, dim), "fused dim bounds");
    check(!fused(x, w, y, yh, ys, 17, 1536, 0.0f) &&
          !fused(x, w, y, yh, ys, 17, 1536, -1.0f) &&
          !fused(x, w, y, yh, ys, 17, 1536, std::numeric_limits<float>::infinity()) &&
          !fused(x, w, y, yh, ys, 17, 1536, std::numeric_limits<float>::quiet_NaN()), "fused eps rejection");
    check(!fused(0, w, y, yh, ys) && !fused(x, 0, y, yh, ys) && !fused(x, w, 0, yh, ys) &&
          !fused(x, w, y, 0, ys) && !fused(x, w, y, yh, 0), "fused null rejection");
    check(!fused(x + 32, w, y, yh, ys) && !fused(x, w + 32, y, yh, ys) &&
          !fused(x, w, y + 32, yh, ys) && !fused(x, w, y, yh + 32, ys) &&
          !fused(x, w, y, yh, ys + 32), "fused alignment rejection");
    check(!fused(x, w, x + 64, yh, ys) && !fused(x, y, y, yh, ys) &&
          !fused(x, w, y, y + 64, ys) && !fused(x, w, y, yh, yh + 64) &&
          !fused(x, w, y, yh, y + 64) && !fused(x, w, y, x + 64, ys) &&
          !fused(x, w, y, yh, x + 64), "fused overlap rejection");
    check(!fused(UINTPTR_MAX - 63, w, y, yh, ys) && !fused(x, UINTPTR_MAX - 63, y, yh, ys) &&
          !fused(x, w, UINTPTR_MAX - 63, yh, ys) && !fused(x, w, y, UINTPTR_MAX - 63, ys) &&
          !fused(x, w, y, yh, UINTPTR_MAX - 63), "fused wrapping pointers");
    std::printf("CPU checks=%d failures=0\n", checks);
}

#ifdef TEST_GPU_MODE
namespace dp = b70::dense_kquant_iq4xs_dpas;
using hf = sycl::half;

template<class T>
struct Buffer {
    sycl::queue& q;
    T* p;
    Buffer(sycl::queue& queue, size_t count) : q(queue), p(sycl::aligned_alloc_device<T>(64, count, q)) {
        if (!p) throw std::bad_alloc();
    }
    Buffer(sycl::queue& queue, const std::vector<T>& v) : Buffer(queue, v.size()) {
        q.memcpy(p, v.data(), v.size() * sizeof(T)).wait_and_throw();
    }
    Buffer(const Buffer&) = delete;
    ~Buffer() { q.wait(); sycl::free(p, q); }
    void poison(size_t count) { q.memset(p, 0xff, count * sizeof(T)).wait_and_throw(); }
    std::vector<T> read(size_t count) const {
        q.wait_and_throw();
        std::vector<T> v(count);
        q.memcpy(v.data(), p, count * sizeof(T)).wait_and_throw();
        return v;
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
double bench(sycl::queue& q, Launch launch, int iters = 3) {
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

int exact_ok = 0, exact_total = 0;
void exact(bool ok, const char* what) {
    ++exact_total;
    exact_ok += ok;
    if (!ok) throw std::runtime_error(what);
}

template<class T>
bool same(const std::vector<T>& a, const std::vector<T>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0;
}

void dual_gpu_tests(sycl::queue& q) {
    constexpr int MM = 512, N = 2304, K = 5120;
    static_assert(pf::EsimdDsv41Q5KPrefillV4DualShexpKernel<4, 2>::SLM <= 32 * 1024);
    static_assert(pf::EsimdDsv41Q5KPrefillV4DualShexpKernel<8, 2>::SLM <= 32 * 1024);
    std::mt19937 rng(0x21b1);
    Buffer<uint8_t> wg(q, weights(N, K, rng)), wu(q, weights(N, K, rng));
    check(dp::repack_dense_to_xmx_gpu_inplace(q, GGML_Q5_K, wg.p, N, K), "gate repack");
    check(dp::repack_dense_to_xmx_gpu_inplace(q, GGML_Q5_K, wu.p, N, K), "up repack");
    Floats x(size_t(MM) * K);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    for (auto& v : x) v = dist(rng);
    x[0] = -100.0f; x[1] = 100.0f; x[2] = -0.0f; x[3] = 65504.0f; x[4] = -65504.0f;
    x[size_t(255) * K] = -100.0f; x[size_t(256) * K + 1] = 100.0f;
    x[size_t(MM - 1) * K] = -100.0f; x[size_t(MM - 1) * K + 1] = 100.0f;
    Buffer<float> dx(q, x), xs(q, size_t(MM) * K / 32);
    Buffer<hf> xh(q, size_t(MM) * K);
    pf::launch_pack_f32_to_fp16_sum(q, dx.p, xh.p, xs.p, MM, K);
    Buffer<float> rs(q, size_t(MM) * N / 32), cs(q, size_t(MM) * N / 32);
    Buffer<hf> rh(q, size_t(MM) * N), ch(q, size_t(MM) * N);
    constexpr float limit = 30.0f;
    check(!pf::try_launch_dsv41_q5k_dual_shexp_prefill_v4(q, wg.p, wu.p, xh.p, xs.p, ch.p, cs.p,
                                                           limit, 63, N, K), "V4 reject M=63");
    check(!pf::try_launch_dsv41_q5k_dual_shexp_prefill_v4(q, wg.p, wu.p, xh.p, xs.p, ch.p, cs.p,
                                                           limit, 513, N, K), "V4 reject M=513");
    for (int m : kDualMs) {
        rh.poison(size_t(MM) * N); rs.poison(size_t(MM) * N / 32);
        pf::launch_dsv41_q5k_dual_shexp_prefill_v3<8>(q, wg.p, wu.p, xh.p, xs.p, rh.p, rs.p, limit, m);
        const auto refh = rh.read(size_t(MM) * N);
        const Floats refs = rs.read(size_t(MM) * N / 32);
        for (int mt : {4, 8}) {
            auto candidate = [&] {
                if (mt == 4)
                    pf::launch_dsv41_q5k_dual_shexp_prefill_v4<4>(q, wg.p, wu.p, xh.p, xs.p,
                                                                   ch.p, cs.p, limit, m);
                else
                    pf::launch_dsv41_q5k_dual_shexp_prefill_v4<8>(q, wg.p, wu.p, xh.p, xs.p,
                                                                   ch.p, cs.p, limit, m);
            };
            ch.poison(size_t(MM) * N); cs.poison(size_t(MM) * N / 32);
            candidate();
            const auto goth = ch.read(size_t(MM) * N);
            const Floats gots = cs.read(size_t(MM) * N / 32);
            exact(same(refh, goth), "DualShexp V4 act_hf 0-ULP");
            exact(same(refs, gots), "DualShexp V4 act_sx 0-ULP");
            candidate();
            exact(same(goth, ch.read(size_t(MM) * N)) && same(gots, cs.read(size_t(MM) * N / 32)),
                  "DualShexp V4 deterministic 0-ULP");
            if (m >= 64) {
                ch.poison(size_t(MM) * N); cs.poison(size_t(MM) * N / 32);
                check(pf::try_launch_dsv41_q5k_dual_shexp_prefill_v4(q, wg.p, wu.p, xh.p, xs.p,
                                                                       ch.p, cs.p, limit, m, N, K), "V4 wrapper launch");
                exact(same(refh, ch.read(size_t(MM) * N)) && same(refs, cs.read(size_t(MM) * N / 32)),
                      "V4 wrapper 0-ULP");
            }
            if (std::find(kBenchMs.begin(), kBenchMs.end(), m) != kBenchMs.end()) {
                auto baseline = [&] {
                    pf::launch_dsv41_q5k_dual_shexp_prefill_v3<8>(q, wg.p, wu.p, xh.p, xs.p,
                                                                   rh.p, rs.p, limit, m);
                };
                const auto [base_us, cand_us] = abba(q, baseline, candidate);
                std::printf("DUAL_ABBA M=%3d MT=%d V3_us=%9.3f V4_us=%9.3f speedup=%7.4fx exact=yes\n",
                            m, mt, base_us, cand_us, base_us / cand_us);
            }
        }
    }
}

void fused_gpu_tests(sycl::queue& q) {
    constexpr int MM = 512;
    constexpr float eps = 1e-6f;
    std::mt19937 rng(0x21b2);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    for (int dim : {1536, 5120}) {
        const size_t n = size_t(MM) * dim, nb = n / 32;
        Floats x(n), w(dim);
        for (auto& v : x) v = dist(rng);
        for (auto& v : w) v = dist(rng);
        x[0] = -100.0f; x[1] = 100.0f; x[2] = -0.0f; x[3] = 65504.0f; x[4] = -65504.0f;
        x[size_t(16) * dim] = -100.0f; x[size_t(255) * dim + 1] = 100.0f;
        x[n - 1] = -100.0f;
        Buffer<float> dx(q, x), dw(q, w), ry(q, n), gy(q, n), rs(q, nb), gs(q, nb);
        Buffer<hf> rh(q, n), gh(q, n);
        for (int m : kFuseMs) {
            ry.poison(n); rh.poison(n); rs.poison(nb);
            gy.poison(n); gh.poison(n); gs.poison(nb);
            auto baseline = [&] {
                dsv41_attn::rms_norm_f32(q, dx.p, dw.p, ry.p, m, dim, eps);
                pf::launch_pack_f32_to_fp16_sum(q, ry.p, rh.p, rs.p, m, dim);
            };
            auto candidate = [&] {
                pf::launch_rms_norm_pack_f16_sum(q, dx.p, dw.p, gy.p, gh.p, gs.p, m, dim, eps);
            };
            baseline();
            candidate();
            const auto refy = ry.read(n);
            const auto refh = rh.read(n);
            const Floats refs = rs.read(nb);
            exact(same(refy, gy.read(n)), "fused y_f32 0-ULP");
            exact(same(refh, gh.read(n)), "fused y_hf 0-ULP");
            exact(same(refs, gs.read(nb)), "fused y_sx 0-ULP");
            candidate();
            exact(same(refy, gy.read(n)) && same(refh, gh.read(n)) && same(refs, gs.read(nb)),
                  "fused deterministic 0-ULP");
            if (std::find(kBenchMs.begin(), kBenchMs.end(), m) != kBenchMs.end()) {
                const auto [base_us, cand_us] = abba(q, baseline, candidate);
                std::printf("FUSED_ABBA M=%3d dim=%4d two_launch_us=%9.3f fused_us=%9.3f speedup=%7.4fx exact=yes\n",
                            m, dim, base_us, cand_us, base_us / cand_us);
            }
        }
    }
}

void gpu_tests() {
    sycl::queue q{sycl::gpu_selector_v, sycl::property::queue::in_order{}};
    std::printf("device=%s ZE_AFFINITY_MASK=%s ONEAPI_DEVICE_SELECTOR=%s\n",
                q.get_device().get_info<sycl::info::device::name>().c_str(),
                std::getenv("ZE_AFFINITY_MASK") ? std::getenv("ZE_AFFINITY_MASK") : "(unset)",
                std::getenv("ONEAPI_DEVICE_SELECTOR") ? std::getenv("ONEAPI_DEVICE_SELECTOR") : "(unset)");
    check(std::string(std::getenv("ZE_AFFINITY_MASK") ? std::getenv("ZE_AFFINITY_MASK") : "") == "5",
          "physical Card 5 required");
    check(std::string(std::getenv("ONEAPI_DEVICE_SELECTOR") ? std::getenv("ONEAPI_DEVICE_SELECTOR") : "") ==
              "level_zero:0", "masked Level Zero device 0 required");
    dual_gpu_tests(q);
    fused_gpu_tests(q);
    std::printf("0-ULP memcmp==0: %d/%d\n", exact_ok, exact_total);
    std::printf("CANDIDATES=2\n");
    check(exact_ok == exact_total, "GPU exactness summary");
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
        std::fprintf(stderr, "Wave-21B FAIL: %s\n", e.what());
        return 1;
    }
    return 0;
}
