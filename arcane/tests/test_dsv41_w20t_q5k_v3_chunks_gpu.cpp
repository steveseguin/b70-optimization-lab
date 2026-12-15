// Wave-20T Track B (#444): partial-chunk Q5_K V3 calibration on physical Card 5.
// Only the shipped V2 baseline and three <=16 KiB V3 kernels are instantiated.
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
constexpr std::array<int, 10> kMs{64, 96, 128, 129, 192, 255, 256, 257, 384, 512};
int checks = 0;

void check(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
    ++checks;
}

void cpu_tests() {
    for (int n : {512, 1280, 2304, 5120, 32768})
        for (int m : kMs) {
            const int c = pf::q5k_v3_dense_cfg(n, m);
            check(c == 0 || c == 42 || c == 46 || c == 84, "dense selector encoding");
        }
    for (int m : kMs) check(pf::q5k_v3_woa_cfg(m) == 0 || pf::q5k_v3_woa_cfg(m) == 42,
                            "grouped selector encoding");
    check(pf::q5k_v3_dense_cfg(5120, 64) == 0 && pf::q5k_v3_dense_cfg(5120, 96) == 42 &&
          pf::q5k_v3_dense_cfg(5120, 192) == 46 && pf::q5k_v3_dense_cfg(5120, 512) == 42,
          "N5120 partial buckets");
    check(pf::q5k_v3_dense_cfg(32768, 192) == 46 && pf::q5k_v3_dense_cfg(32768, 512) == 46,
          "wq_b RP6 buckets");
    check(pf::q5k_v3_dense_cfg(1280, 192) == 0 && pf::q5k_v3_dense_cfg(1280, 255) == 42,
          "wq_a threshold");
    check(pf::q5k_v3_dense_cfg(2304, 96) == 42 && pf::q5k_v3_dense_cfg(2304, 129) == 0 &&
          pf::q5k_v3_dense_cfg(2304, 255) == 42 && pf::q5k_v3_dense_cfg(2304, 512) == 46,
          "sh_gate/up partial buckets");
    check(pf::q5k_v3_woa_cfg(64) == 0 && pf::q5k_v3_woa_cfg(96) == 42, "wo_a threshold");
    std::printf("CPU checks=%d failures=0\n", checks);
}

#ifdef TEST_GPU_MODE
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

template<class T>
bool same(const std::vector<T>& a, const std::vector<T>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0;
}

int parity_ok = 0, parity_total = 0;
void parity(bool ok, const char* what) {
    ++parity_total;
    parity_ok += ok;
    check(ok, what);
}

struct Result {
    std::array<double, 3> base{}, cand{};
    std::array<bool, 3> exact{};
};

void print_row(const char* shape, int m, const Result& r) {
    const double base = (r.base[0] + r.base[1] + r.base[2]) / 3.0;
    std::printf("ABBA %-10s M=%3d base_us=%9.3f", shape, m, base);
    for (int i = 0; i < 3; ++i) {
        const char* names[] = {"424", "426", "224"};
        if (r.cand[i] == 0.0)
            std::printf(" | %s=SKIPPED_SLM_24KiB", names[i]);
        else
            std::printf(" | %s_us=%9.3f x=%6.3f exact=%s", names[i], r.cand[i], r.base[i] / r.cand[i],
                        r.exact[i] ? "yes" : "no");
    }
    std::printf("\n");
}

void dense_prefill(sycl::queue& q, std::mt19937& rng) {
    struct Shape { const char* label; int N, K; };
    constexpr Shape shapes[] = {{"wo_b", 5120, 8192}, {"wq_b", 32768, 1280}, {"wq_a", 1280, 5120},
                                {"wkv", 512, 5120}, {"sh_gate/up", 2304, 5120}, {"sh_down", 5120, 2304}};
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    constexpr int MM = 512;
    for (const auto& s : shapes) {
        Buffer<uint8_t> w(q, weights(s.N, s.K, rng));
        check(dp::repack_dense_to_xmx_gpu_inplace(q, GGML_Q5_K, w.p, s.N, s.K), "dense repack");
        Floats x(size_t(MM) * s.K);
        for (auto& v : x) v = dist(rng);
        Buffer<float> dx(q, x), xs(q, size_t(MM) * s.K / 32), yb(q, size_t(MM) * s.N), yc(q, size_t(MM) * s.N);
        Buffer<hf> xh(q, size_t(MM) * s.K);
        pf::launch_pack_f32_to_fp16_sum(q, dx.p, xh.p, xs.p, MM, s.K);
        for (int m : kMs) {
            auto base = [&] {
                if (pf::q5k_v2_dense_rp(s.N, m) == 4)
                    pf::launch_dsv41_q5k_wg1<4, 2, 4, false, false, true>(q, w.p, xh.p, xs.p, yb.p, nullptr, nullptr,
                                                                           m, s.N, s.K, 1, s.K, s.N);
                else if (pf::q5k_rows_per_thread(s.N, m) == 2)
                    pf::launch_dsv41_q5k_wg1<4, 4, 2>(q, w.p, xh.p, xs.p, yb.p, nullptr, nullptr, m, s.N, s.K, 1,
                                                      s.K, s.N);
                else
                    pf::launch_dsv41_q5k_wg1<4, 4, 1>(q, w.p, xh.p, xs.p, yb.p, nullptr, nullptr, m, s.N, s.K, 1,
                                                      s.K, s.N);
            };
            q.fill(yb.p, -777.0f, size_t(MM) * s.N).wait_and_throw();
            base();
            const Floats ref = yb.read(size_t(m) * s.N);
            Result result;
            int arm = 0;
            auto candidate = [&](auto launch) {
                q.fill(yc.p, -777.0f, size_t(MM) * s.N).wait_and_throw();
                launch();
                const Floats got = yc.read(size_t(MM) * s.N);
                const bool ok = std::memcmp(got.data(), ref.data(), ref.size() * sizeof(float)) == 0 &&
                    std::all_of(got.begin() + ref.size(), got.end(), [](float v) { return v == -777.0f; });
                parity(ok, "dense candidate 0-ULP/tail");
                const auto [tb, tc] = abba(q, base, launch);
                result.base[arm] = tb;
                result.cand[arm] = tc;
                result.exact[arm++] = ok;
            };
            candidate([&] { pf::launch_dsv41_q5k_v3<4, 2, 4>(q, w.p, xh.p, xs.p, yc.p, nullptr, nullptr,
                                                              m, s.N, s.K, 1, s.K, s.N); });
            candidate([&] { pf::launch_dsv41_q5k_v3<4, 2, 6>(q, w.p, xh.p, xs.p, yc.p, nullptr, nullptr,
                                                              m, s.N, s.K, 1, s.K, s.N); });
            candidate([&] { pf::launch_dsv41_q5k_v3<2, 2, 4>(q, w.p, xh.p, xs.p, yc.p, nullptr, nullptr,
                                                              m, s.N, s.K, 1, s.K, s.N); });
            print_row(s.label, m, result);
            for (bool v3 : {false, true}) {
                q.fill(yc.p, -777.0f, size_t(MM) * s.N).wait_and_throw();
                if (pf::try_launch_dsv41_q5k_prefill_fp16(q, w.p, xh.p, xs.p, yc.p, m, s.N, s.K, true, v3))
                    parity(same(yc.read(size_t(m) * s.N), ref), "dense shipped entry 0-ULP");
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
    for (int m : kMs) {
        auto base = [&] {
            check(pf::try_launch_dsv41_q5k_grouped_woa_fp16(q, w.p, xh.p, xs.p, yb.p, yhb.p, ysb.p, m, true, false),
                  "wo_a V2 baseline");
        };
        q.fill(yb.p, -777.0f, size_t(MM) * YP);
        q.fill(yhb.p, hf(-777.0f), size_t(MM) * YP);
        q.fill(ysb.p, -777.0f, size_t(MM) * YP / 32).wait_and_throw();
        base();
        const Floats rf = yb.read(size_t(m) * YP), rs = ysb.read(size_t(m) * YP / 32);
        const auto rh = yhb.read(size_t(m) * YP);
        Result result;
        int arm = 0;
        auto candidate = [&](auto launch) {
            q.fill(yc.p, -777.0f, size_t(MM) * YP);
            q.fill(yhc.p, hf(-777.0f), size_t(MM) * YP);
            q.fill(ysc.p, -777.0f, size_t(MM) * YP / 32).wait_and_throw();
            launch();
            const Floats gf = yc.read(size_t(MM) * YP), gs = ysc.read(size_t(MM) * YP / 32);
            const auto gh = yhc.read(size_t(MM) * YP);
            const size_t nf = rf.size(), ns = rs.size();
            const bool ok = std::memcmp(gf.data(), rf.data(), nf * sizeof(float)) == 0 &&
                std::memcmp(gs.data(), rs.data(), ns * sizeof(float)) == 0 &&
                std::memcmp(gh.data(), rh.data(), rh.size() * sizeof(hf)) == 0 &&
                std::all_of(gf.begin() + nf, gf.end(), [](float v) { return v == -777.0f; }) &&
                std::all_of(gs.begin() + ns, gs.end(), [](float v) { return v == -777.0f; }) &&
                std::all_of(gh.begin() + rh.size(), gh.end(), [](hf v) { return v == hf(-777.0f); });
            parity(ok, "wo_a candidate 0-ULP/tail");
            const auto [tb, tc] = abba(q, base, launch);
            result.base[arm] = tb;
            result.cand[arm] = tc;
            result.exact[arm++] = ok;
        };
        candidate([&] { pf::launch_dsv41_q5k_v3<4, 2, 4, true, true>(q, w.p, xh.p, xs.p, yc.p, yhc.p, ysc.p,
                                                                      m, N, K, G, XP, YP); });
        // CAT_HF exchange makes <4,2,6> 24 KiB, rejected by the kernel's 16 KiB contract.
        result.base[1] = result.cand[1] = 0.0;
        result.exact[1] = true;
        arm = 2;
        candidate([&] { pf::launch_dsv41_q5k_v3<2, 2, 4, true, true>(q, w.p, xh.p, xs.p, yc.p, yhc.p, ysc.p,
                                                                      m, N, K, G, XP, YP); });
        print_row("wo_a(grp)", m, result);
        for (bool v3 : {false, true}) {
            q.fill(yc.p, -777.0f, size_t(MM) * YP);
            q.fill(yhc.p, hf(-777.0f), size_t(MM) * YP);
            q.fill(ysc.p, -777.0f, size_t(MM) * YP / 32).wait_and_throw();
            check(pf::try_launch_dsv41_q5k_grouped_woa_fp16(q, w.p, xh.p, xs.p, yc.p, yhc.p, ysc.p, m, true, v3),
                  "wo_a shipped entry");
            parity(same(yc.read(size_t(m) * YP), rf) && same(yhc.read(size_t(m) * YP), rh) &&
                   same(ysc.read(size_t(m) * YP / 32), rs), "wo_a shipped entry 0-ULP");
            q.fill(yhc.p, hf(-777.0f), size_t(MM) * YP);
            q.fill(ysc.p, -777.0f, size_t(MM) * YP / 32).wait_and_throw();
            check(pf::try_launch_dsv41_q5k_grouped_woa_fp16(q, w.p, xh.p, xs.p, nullptr, yhc.p, ysc.p, m, true, v3),
                  "wo_a shipped entry nullptr cat_f32");
            parity(same(yhc.read(size_t(m) * YP), rh) && same(ysc.read(size_t(m) * YP / 32), rs),
                   "wo_a shipped entry nullptr cat_f32 0-ULP");
        }
    }
}

void gpu_tests() {
    static_assert(pf::EsimdDsv41Q5KPrefillV3Kernel<4, 2, 4, false, false>::SLM <= 16 * 1024);
    static_assert(pf::EsimdDsv41Q5KPrefillV3Kernel<4, 2, 6, false, false>::SLM <= 16 * 1024);
    static_assert(pf::EsimdDsv41Q5KPrefillV3Kernel<2, 2, 4, false, false>::SLM <= 16 * 1024);
    sycl::queue q{sycl::gpu_selector_v, sycl::property::queue::in_order{}};
    std::printf("device=%s ZE_AFFINITY_MASK=%s ONEAPI_DEVICE_SELECTOR=%s\n",
                q.get_device().get_info<sycl::info::device::name>().c_str(),
                std::getenv("ZE_AFFINITY_MASK") ? std::getenv("ZE_AFFINITY_MASK") : "(unset)",
                std::getenv("ONEAPI_DEVICE_SELECTOR") ? std::getenv("ONEAPI_DEVICE_SELECTOR") : "(unset)");
    check(std::string(std::getenv("ZE_AFFINITY_MASK") ? std::getenv("ZE_AFFINITY_MASK") : "") == "5",
          "physical Card 5 required");
    std::mt19937 rng(0x444);
    woa_prefill(q, rng);
    dense_prefill(q, rng);
    std::printf("0-ULP parity memcmp==0: %d/%d\n", parity_ok, parity_total);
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
        std::fprintf(stderr, "Wave-20T FAIL: %s\n", e.what());
        return 1;
    }
    return 0;
}
