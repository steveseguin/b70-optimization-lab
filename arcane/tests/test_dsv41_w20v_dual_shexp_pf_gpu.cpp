// Wave-20V Track B: SLM-unpacked Q5_K V3 dual shared-expert prefill.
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
constexpr std::array<int, 9> kMs{64, 96, 128, 192, 255, 256, 257, 384, 512};
int checks = 0;

void check(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
    ++checks;
}
const void* A(uintptr_t p) { return reinterpret_cast<const void*>(p); }

void cpu_tests() {
    constexpr uintptr_t wg = 0x10000000, wu = 0x20000000, x = 0x40000000,
                        sx = 0x50000000, ah = 0x60000000, as = 0x70000000;
    auto io = [&](uintptr_t WG, uintptr_t WU, uintptr_t X, uintptr_t SX, uintptr_t AH, uintptr_t AS,
                  int m = 256, int ff = 2304, int e = 5120, float limit = 30.0f) {
        return pf::valid_q5k_dual_shexp_pf_io(A(WG), A(WU), A(X), A(SX), A(AH), A(AS), limit, m, ff, e);
    };
    for (int m : kMs) check(io(wg, wu, x, sx, ah, as, m), "valid dual-shexp shape");
    for (int m : {0, 1, 63, 513}) check(!io(wg, wu, x, sx, ah, as, m), "M bounds");
    check(!io(wg, wu, x, sx, ah, as, 256, 2305) && !io(wg, wu, x, sx, ah, as, 256, 2304, 5121),
          "fixed N/K shape");
    check(!io(wg, wu, x, sx, ah, as, 256, 2304, 5120, 0.0f) &&
          !io(wg, wu, x, sx, ah, as, 256, 2304, 5120, -1.0f) &&
          !io(wg, wu, x, sx, ah, as, 256, 2304, 5120, std::numeric_limits<float>::quiet_NaN()) &&
          !io(wg, wu, x, sx, ah, as, 256, 2304, 5120,
              std::numeric_limits<float>::infinity()), "finite positive clamp");
    check(!io(0, wu, x, sx, ah, as) && !io(wg, 0, x, sx, ah, as) &&
          !io(wg, wu, 0, sx, ah, as) && !io(wg, wu, x, 0, ah, as) &&
          !io(wg, wu, x, sx, 0, as) && !io(wg, wu, x, sx, ah, 0), "null rejection");
    check(!io(wg + 8, wu, x, sx, ah, as) && !io(wg, wu + 8, x, sx, ah, as) &&
          !io(wg, wu, x + 32, sx, ah, as) && !io(wg, wu, x, sx + 32, ah, as) &&
          !io(wg, wu, x, sx, ah + 32, as) && !io(wg, wu, x, sx, ah, as + 32),
          "alignment rejection");
    const std::array<uintptr_t, 6> p{wg, wu, x, sx, ah, as};
    for (int i = 0; i < 6; ++i)
        for (int j = 0; j < 6; ++j)
            if (i != j) {
                uintptr_t v[6] = {wg, wu, x, sx, ah, as};
                v[i] = p[j] + 64;
                check(!io(v[0], v[1], v[2], v[3], v[4], v[5]), "strict pairwise disjointness");
            }
    check(!io(UINTPTR_MAX - 63, wu, x, sx, ah, as) &&
          !io(wg, wu, UINTPTR_MAX - 63, sx, ah, as) &&
          !io(wg, wu, x, sx, ah, UINTPTR_MAX - 63), "wrapping pointers");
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
double bench(sycl::queue& q, Launch launch, int iters = 4) {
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

int parity_ok = 0, parity_total = 0, deterministic_ok = 0;
uint32_t ordered_bits(float v) {
    uint32_t u;
    std::memcpy(&u, &v, sizeof(u));
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
uint32_t ordered_bits(hf v) {
    const uint16_t u = sycl::bit_cast<uint16_t>(v);
    return (u & 0x8000u) ? uint32_t(~u & 0xffffu) : uint32_t(u | 0x8000u);
}
template<class T>
uint32_t ulp(T a, T b) {
    const uint32_t x = ordered_bits(a), y = ordered_bits(b);
    return x > y ? x - y : y - x;
}
void parity(bool ok, const char* what) {
    (void)what;
    ++parity_total;
    parity_ok += ok;
}

void gpu_tests() {
    constexpr int MM = 512, N = 2304, K = 5120;
    static_assert(pf::EsimdDsv41Q5KPrefillV3DualShexpKernel<4, 2>::SLM == 32 * 1024);
    static_assert(pf::EsimdDsv41Q5KPrefillV3DualShexpKernel<8, 2>::SLM == 32 * 1024);
    sycl::queue q{sycl::gpu_selector_v, sycl::property::queue::in_order{}};
    std::printf("device=%s ZE_AFFINITY_MASK=%s ONEAPI_DEVICE_SELECTOR=%s\n",
                q.get_device().get_info<sycl::info::device::name>().c_str(),
                std::getenv("ZE_AFFINITY_MASK") ? std::getenv("ZE_AFFINITY_MASK") : "(unset)",
                std::getenv("ONEAPI_DEVICE_SELECTOR") ? std::getenv("ONEAPI_DEVICE_SELECTOR") : "(unset)");
    check(std::string(std::getenv("ZE_AFFINITY_MASK") ? std::getenv("ZE_AFFINITY_MASK") : "") == "5",
          "physical Card 5 required");
    check(std::string(std::getenv("ONEAPI_DEVICE_SELECTOR") ? std::getenv("ONEAPI_DEVICE_SELECTOR") : "") ==
              "level_zero:0", "masked Level Zero device 0 required");
    std::mt19937 rng(0x20b1);
    Buffer<uint8_t> wg(q, weights(N, K, rng)), wu(q, weights(N, K, rng));
    check(dp::repack_dense_to_xmx_gpu_inplace(q, GGML_Q5_K, wg.p, N, K), "gate repack");
    check(dp::repack_dense_to_xmx_gpu_inplace(q, GGML_Q5_K, wu.p, N, K), "up repack");
    Floats x(size_t(MM) * K);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    for (auto& v : x) v = dist(rng);
    // Inject extreme values on row 0 and boundary rows to cover saturation, -0.0f, and exp(-g) -> +inf.
    x[0] = -100.0f; x[1] = 100.0f; x[2] = -0.0f; x[3] = 65504.0f; x[4] = -65504.0f;
    x[size_t(MM - 1) * K] = -100.0f; x[size_t(MM - 1) * K + 1] = 100.0f;
    Buffer<float> dx(q, x), xs(q, size_t(MM) * K / 32);
    Buffer<hf> xh(q, size_t(MM) * K);
    pf::launch_pack_f32_to_fp16_sum(q, dx.p, xh.p, xs.p, MM, K);
    Buffer<float> g(q, size_t(MM) * N), u(q, size_t(MM) * N), rs(q, size_t(MM) * N / 32),
        cs(q, size_t(MM) * N / 32);
    Buffer<hf> rh(q, size_t(MM) * N), ch(q, size_t(MM) * N);
    constexpr float limit = 30.0f;
    check(!pf::try_launch_dsv41_q5k_dual_shexp_prefill_v3(q, wg.p, wu.p, xh.p, xs.p, ch.p, cs.p, limit, 63, N, K),
          "gpu reject M=63");
    check(!pf::try_launch_dsv41_q5k_dual_shexp_prefill_v3(q, wg.p, wu.p, xh.p, xs.p, ch.p, cs.p, limit, 513, N, K),
          "gpu reject M=513");

    for (int m : kMs) {
        auto baseline = [&] {
            check(pf::try_launch_dsv41_q5k_prefill_fp16(q, wg.p, xh.p, xs.p, g.p, m, N, K), "baseline sh_gate");
            check(pf::try_launch_dsv41_q5k_prefill_fp16(q, wu.p, xh.p, xs.p, u.p, m, N, K), "baseline sh_up");
            pf::launch_swiglu_clamp_f16_sum(q, g.p, u.p, limit, rh.p, rs.p, m, N);
        };
        q.fill(rh.p, hf(-777.0f), size_t(MM) * N);
        q.fill(rs.p, -777.0f, size_t(MM) * N / 32).wait_and_throw();
        baseline();
        const auto refh = rh.read(size_t(MM) * N);
        const Floats refs = rs.read(size_t(MM) * N / 32);
        std::array<double, 2> tb{}, tc{};
        std::array<bool, 2> exact{};
        for (int arm = 0; arm < 2; ++arm) {
            auto candidate = [&] {
                if (arm == 0)
                    pf::launch_dsv41_q5k_dual_shexp_prefill_v3<4>(q, wg.p, wu.p, xh.p, xs.p,
                                                                   ch.p, cs.p, limit, m);
                else
                    pf::launch_dsv41_q5k_dual_shexp_prefill_v3<8>(q, wg.p, wu.p, xh.p, xs.p,
                                                                   ch.p, cs.p, limit, m);
            };
            q.fill(ch.p, hf(-777.0f), size_t(MM) * N);
            q.fill(cs.p, -777.0f, size_t(MM) * N / 32).wait_and_throw();
            candidate();
            const auto first_h = ch.read(size_t(MM) * N);
            const Floats first_s = cs.read(size_t(MM) * N / 32);
            uint32_t max_h_ulp = 0, max_s_ulp = 0;
            float max_h = 0.0f, max_s = 0.0f;
            bool all_finite = true;
            for (size_t i = 0; i < refh.size(); ++i) {
                const float gh = float(first_h[i]), rhv = float(refh[i]);
                if (!std::isfinite(gh) || !std::isfinite(rhv)) all_finite = false;
                max_h_ulp = std::max(max_h_ulp, ulp(first_h[i], refh[i]));
                max_h = std::max(max_h, std::abs(gh - rhv));
            }
            for (size_t i = 0; i < refs.size(); ++i) {
                if (!std::isfinite(first_s[i]) || !std::isfinite(refs[i])) all_finite = false;
                max_s_ulp = std::max(max_s_ulp, ulp(first_s[i], refs[i]));
                max_s = std::max(max_s, std::abs(first_s[i] - refs[i]));
            }
            const bool ok = all_finite && max_h_ulp <= 1 && max_s <= 1e-3f;
            if (!ok) {
                size_t first = 0;
                while (first < refh.size() && std::memcmp(&first_h[first], &refh[first], sizeof(hf)) == 0) ++first;
                std::printf("PARITY_MISMATCH M=%d MT=%d first=%zu got=%g ref=%g max_hf=%g max_sx=%g\n",
                            m, arm == 0 ? 4 : 8, first, first < refh.size() ? float(first_h[first]) : 0.0f,
                            first < refh.size() ? float(refh[first]) : 0.0f, max_h, max_s);
            }
            std::printf("PARITY M=%d MT=%d hf_ulp=%u sx_ulp=%u hf_abs=%g sx_abs=%g\n",
                        m, arm == 0 ? 4 : 8, max_h_ulp, max_s_ulp, max_h, max_s);
            parity(ok, "dual V3 <=1-ULP parity/tails");
            exact[arm] = ok;
            candidate();
            const auto second_h = ch.read(size_t(MM) * N);
            const Floats second_s = cs.read(size_t(MM) * N / 32);
            const bool det = std::memcmp(first_h.data(), second_h.data(), first_h.size() * sizeof(hf)) == 0 &&
                std::memcmp(first_s.data(), second_s.data(), first_s.size() * sizeof(float)) == 0;
            deterministic_ok += det;
            check(det, "dual V3 deterministic 0-ULP");
            const auto times = abba(q, baseline, candidate);
            tb[arm] = times.first;
            tc[arm] = times.second;
        }
        q.fill(ch.p, hf(-777.0f), size_t(MM) * N);
        q.fill(cs.p, -777.0f, size_t(MM) * N / 32).wait_and_throw();
        const bool launched = pf::try_launch_dsv41_q5k_dual_shexp_prefill_v3(
            q, wg.p, wu.p, xh.p, xs.p, ch.p, cs.p, limit, m, N, K);
        check(launched, "shipped dual V3 range 64..512");
        if (launched) {
            const auto got_h = ch.read(size_t(MM) * N);
            const Floats got_s = cs.read(size_t(MM) * N / 32);
            uint32_t mh_ulp = 0;
            float max_gs = 0.0f;
            bool got_finite = true;
            for (size_t i = 0; i < refh.size(); ++i) {
                if (!std::isfinite(float(got_h[i])) || !std::isfinite(float(refh[i]))) got_finite = false;
                mh_ulp = std::max(mh_ulp, ulp(got_h[i], refh[i]));
            }
            for (size_t i = 0; i < refs.size(); ++i) {
                if (!std::isfinite(got_s[i]) || !std::isfinite(refs[i])) got_finite = false;
                max_gs = std::max(max_gs, std::abs(got_s[i] - refs[i]));
            }
            parity(got_finite && mh_ulp <= 1 && max_gs <= 1e-3f, "shipped dual V3 <=1-ULP parity/tails");
        }
        std::printf("ABBA M=%3d MT4_base_us=%9.3f MT4_us=%9.3f x=%7.4f exact=%s"
                    " | MT8_base_us=%9.3f MT8_us=%9.3f x=%7.4f exact=%s\n",
                    m, tb[0], tc[0], tb[0] / tc[0], exact[0] ? "yes" : "no",
                    tb[1], tc[1], tb[1] / tc[1], exact[1] ? "yes" : "no");
    }
    std::printf("<=1-ULP parity: %d/%d\n", parity_ok, parity_total);
    std::printf("deterministic repeats memcmp==0: %d/18\n", deterministic_ok);
    check(parity_ok == parity_total && deterministic_ok == 18, "GPU parity/determinism summary");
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
        std::fprintf(stderr, "Wave-20V FAIL: %s\n", e.what());
        return 1;
    }
    return 0;
}
