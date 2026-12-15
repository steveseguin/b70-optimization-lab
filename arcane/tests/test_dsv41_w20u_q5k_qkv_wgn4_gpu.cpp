// Wave-20U Track B: fused Q5_K wq_a+wkv decode and V3 WG_N=4 calibration.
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
int checks = 0;

void check(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
    ++checks;
}
const void* A(uintptr_t p) { return reinterpret_cast<const void*>(p); }

void cpu_tests() {
    constexpr uintptr_t wq = 0x10000000, wkv = 0x20000000, x = 0x40000000,
                        yq = 0x50000000, ykv = 0x58000000;
    auto io = [&](uintptr_t Q, uintptr_t KV, uintptr_t X, uintptr_t YQ, uintptr_t YKV, int m) {
        return pf::valid_q5k_dual_qkv_io(A(Q), A(KV), A(X), A(YQ), A(YKV), m);
    };
    for (int m = 1; m <= 8; ++m) check(io(wq, wkv, x, yq, ykv, m), "dual QKV valid");
    check(!io(wq, wkv, x, yq, ykv, 0) && !io(wq, wkv, x, yq, ykv, 9), "dual QKV M bounds");
    check(!io(0, wkv, x, yq, ykv, 1) && !io(wq, 0, x, yq, ykv, 1) &&
          !io(wq, wkv, 0, yq, ykv, 1) && !io(wq, wkv, x, 0, ykv, 1) &&
          !io(wq, wkv, x, yq, 0, 1), "dual QKV null");
    check(!io(wq + 8, wkv, x, yq, ykv, 1) && !io(wq, wkv + 8, x, yq, ykv, 1) &&
          !io(wq, wkv, x + 32, yq, ykv, 1) && !io(wq, wkv, x, yq + 32, ykv, 1) &&
          !io(wq, wkv, x, yq, ykv + 32, 1), "dual QKV alignment");
    check(!io(wq, wkv, x, yq, yq + 64, 1) && !io(wq, wkv, x, wq + 64, ykv, 1) &&
          !io(wq, wkv, x, yq, wkv + 64, 1) && !io(wq, wkv, x, x + 64, ykv, 1), "dual QKV overlap");
    check(io(wq, wkv, x, yq, yq + size_t(8) * 1280 * 4, 8), "dual QKV adjacent outputs");
    check(!io(UINTPTR_MAX - 63, wkv, x, yq, ykv, 1) &&
          !io(wq, wkv, UINTPTR_MAX - 63, yq, ykv, 1), "dual QKV wrapping pointers");
    for (int n : {512, 1280, 2304, 5120, 32768})
        for (int m : {64, 96, 128, 192, 255, 256, 384, 512}) {
            const int c = pf::q5k_v3_dense_cfg(n, m);
            check(c == 0 || c == 42 || c == 46 || c == 84 || c == 444, "V3 selector encoding");
        }
    check(pf::q5k_v3_dense_cfg(32768, 192) == 46 && pf::q5k_v3_dense_cfg(1280, 256) == 42 &&
          pf::q5k_v3_dense_cfg(2304, 512) == 46, "existing V3 winners retained");
    std::printf("CPU checks=%d failures=0\n", checks);
}

#ifdef TEST_GPU_MODE
int parity_ok = 0, parity_total = 0, inv_ok = 0, inv_total = 0;
void parity(bool ok, const char* what) {
    ++parity_total;
    parity_ok += ok;
    check(ok, what);
}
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
double bench(sycl::queue& q, Launch launch, int iters) {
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
std::pair<double, double> abba(sycl::queue& q, Fa a, Fb b, int iters) {
    const double a1 = bench(q, a, iters), b1 = bench(q, b, iters);
    const double b2 = bench(q, b, iters), a2 = bench(q, a, iters);
    return {(a1 + a2) / 2, (b1 + b2) / 2};
}
template<class T>
bool same(const std::vector<T>& a, const std::vector<T>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0;
}

void dual_qkv(sycl::queue& q, std::mt19937& rng) {
    constexpr int MMAX = 8, K = 5120, NQ = 1280, NKV = 512;
    Buffer<uint8_t> wq(q, weights(NQ, K, rng)), wkv(q, weights(NKV, K, rng));
    check(dp::repack_dense_to_xmx_gpu_inplace(q, GGML_Q5_K, wq.p, NQ, K), "wq_a repack");
    check(dp::repack_dense_to_xmx_gpu_inplace(q, GGML_Q5_K, wkv.p, NKV, K), "wkv repack");
    Floats x(size_t(MMAX) * K);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    for (auto& v : x) v = dist(rng);
    Buffer<float> dx(q, x);
    Buffer<float> bq(q, size_t(MMAX) * NQ), bkv(q, size_t(MMAX) * NKV);
    Buffer<float> cq(q, size_t(MMAX) * NQ), ckv(q, size_t(MMAX) * NKV);
    auto launch = [&](bool uniform, bool exact, int m, const float* input = nullptr) {
        const float* xp = input ? input : dx.p;
        if (uniform)
            return pf::try_launch_dsv41_q5k_dual_qkv_decode(q, wq.p, wkv.p, xp, cq.p, ckv.p, m, exact);
        if (exact)
            pf::launch_dsv41_q5k_dual_qkv_decode_cfg<1, 4, false>(q, wq.p, wkv.p, xp, cq.p, ckv.p, m);
        else
            pf::launch_dsv41_q5k_dual_qkv_decode_cfg<1, 10, false>(q, wq.p, wkv.p, xp, cq.p, ckv.p, m);
        return true;
    };

    std::array<std::vector<Floats>, 2> one_q, one_kv;
    for (int exact = 0; exact < 2; ++exact) {
        one_q[exact].resize(MMAX);
        one_kv[exact].resize(MMAX);
        for (int r = 0; r < MMAX; ++r) {
            check(launch(true, exact, 1, dx.p + size_t(r) * K), "dual QKV single-row launch");
            one_q[exact][r] = cq.read(NQ);
            one_kv[exact][r] = ckv.read(NKV);
        }
        for (int m = 1; m <= MMAX; ++m) {
            check(pf::try_launch_dsv41_q5k_decode(q, wq.p, dx.p, bq.p, m, NQ, K, exact), "separate wq_a");
            check(pf::try_launch_dsv41_q5k_decode(q, wkv.p, dx.p, bkv.p, m, NKV, K, exact), "separate wkv");
            const Floats rq = bq.read(size_t(m) * NQ), rkv = bkv.read(size_t(m) * NKV);
            for (int uniform = 0; uniform < 2; ++uniform) {
                q.fill(cq.p, -777.0f, size_t(MMAX) * NQ);
                q.fill(ckv.p, -777.0f, size_t(MMAX) * NKV).wait_and_throw();
                check(launch(uniform, exact, m), "dual QKV launch");
                const Floats gq = cq.read(size_t(MMAX) * NQ), gkv = ckv.read(size_t(MMAX) * NKV);
                const bool tailq = std::all_of(gq.begin() + rq.size(), gq.end(), [](float v) { return v == -777.0f; });
                const bool tailkv = std::all_of(gkv.begin() + rkv.size(), gkv.end(), [](float v) { return v == -777.0f; });
                parity(std::memcmp(gq.data(), rq.data(), rq.size() * 4) == 0 && tailq, "dual wq_a 0-ULP/tail");
                parity(std::memcmp(gkv.data(), rkv.data(), rkv.size() * 4) == 0 && tailkv, "dual wkv 0-ULP/tail");
                for (int r = 0; r < m; ++r) {
                    const bool iq = std::memcmp(gq.data() + size_t(r) * NQ, one_q[exact][r].data(), NQ * 4) == 0;
                    const bool ikv = std::memcmp(gkv.data() + size_t(r) * NKV, one_kv[exact][r].data(), NKV * 4) == 0;
                    ++inv_total; inv_ok += iq; check(iq, "dual wq_a M-invariance");
                    ++inv_total; inv_ok += ikv; check(ikv, "dual wkv M-invariance");
                }
            }
        }
    }
    for (int exact = 0; exact < 2; ++exact) {
        for (int m : {1, 2, 4, 6, 8}) {
            auto separate = [&] {
                check(pf::try_launch_dsv41_q5k_decode(q, wq.p, dx.p, bq.p, m, NQ, K, exact), "ABBA shipped wq_a");
                check(pf::try_launch_dsv41_q5k_decode(q, wkv.p, dx.p, bkv.p, m, NKV, K, exact), "ABBA shipped wkv");
            };
            auto fused_a = [&] { check(launch(false, exact, m), "ABBA Layout A"); };
            auto fused_b = [&] { check(launch(true, exact, m), "ABBA Layout B"); };
            const auto [tsa, ta] = abba(q, separate, fused_a, 30);
            const auto [tsb, tb] = abba(q, separate, fused_b, 30);
            std::printf("ABBA dual_qkv_layout_A M=%d shipped_us=%9.3f fused_us=%9.3f speedup=%7.4fx exact=%s clears_1_05x=%s\n",
                        m, tsa, ta, tsa / ta, exact ? "yes" : "no", tsa / ta >= 1.05 ? "yes" : "no");
            std::printf("ABBA dual_qkv_layout_B M=%d shipped_us=%9.3f fused_us=%9.3f speedup=%7.4fx exact=%s clears_1_05x=%s\n",
                        m, tsb, tb, tsb / tb, exact ? "yes" : "no", tsb / tb >= 1.05 ? "yes" : "no");
        }
    }
    check(!pf::try_launch_dsv41_q5k_dual_qkv_decode(q, wq.p, wkv.p, dx.p, cq.p, ckv.p, 0) &&
          !pf::try_launch_dsv41_q5k_dual_qkv_decode(q, wq.p, wkv.p, dx.p, cq.p, ckv.p, 9),
          "dual QKV rejects M");
}

void prefill_wgn4(sycl::queue& q, std::mt19937& rng) {
    struct Shape { const char* label; int N, K; };
    constexpr Shape shapes[] = {{"wo_b", 5120, 8192}, {"wq_b", 32768, 1280}, {"wq_a", 1280, 5120},
                                {"sh_gate/up", 2304, 5120}, {"sh_down", 5120, 2304}};
    constexpr int MM = 512;
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    for (const auto& s : shapes) {
        Buffer<uint8_t> w(q, weights(s.N, s.K, rng));
        check(dp::repack_dense_to_xmx_gpu_inplace(q, GGML_Q5_K, w.p, s.N, s.K), "prefill repack");
        Floats x(size_t(MM) * s.K);
        for (auto& v : x) v = dist(rng);
        Buffer<float> dx(q, x), sx(q, size_t(MM) * s.K / 32);
        Buffer<hf> xh(q, size_t(MM) * s.K);
        Buffer<float> yref(q, size_t(MM) * s.N), ycur(q, size_t(MM) * s.N), yc(q, size_t(MM) * s.N);
        pf::launch_pack_f32_to_fp16_sum(q, dx.p, xh.p, sx.p, MM, s.K);
        for (int m : {256, 512}) {
            q.fill(yref.p, -777.0f, size_t(MM) * s.N).wait_and_throw();
            auto v2 = [&] {
                check(pf::try_launch_dsv41_q5k_prefill_fp16(q, w.p, xh.p, sx.p, yref.p, m, s.N, s.K,
                                                           true, false), "V2 baseline");
            };
            v2();
            const Floats ref = yref.read(size_t(m) * s.N);
            auto current = [&] {
                check(pf::try_launch_dsv41_q5k_prefill_fp16(q, w.p, xh.p, sx.p, ycur.p, m, s.N, s.K,
                                                           true, true), "current V3");
            };
            current();
            parity(same(ycur.read(size_t(m) * s.N), ref), "current V3 vs V2 0-ULP");
            auto candidate = [&] {
                pf::launch_dsv41_q5k_v3<4, 4, 4>(q, w.p, xh.p, sx.p, yc.p, nullptr, nullptr,
                                                 m, s.N, s.K, 1, s.K, s.N);
            };
            q.fill(yc.p, -777.0f, size_t(MM) * s.N).wait_and_throw();
            candidate();
            const Floats got = yc.read(size_t(MM) * s.N);
            const bool exact = std::memcmp(got.data(), ref.data(), ref.size() * 4) == 0 &&
                std::all_of(got.begin() + ref.size(), got.end(), [](float v) { return v == -777.0f; });
            parity(exact, "WG_N=4 vs V2 0-ULP/tail");
            const auto [tb, tc] = abba(q, current, candidate, 8);
            std::printf("ABBA %-10s M=%3d current_us=%10.3f wgn4_us=%10.3f speedup=%7.4fx exact=%s promote=%s\n",
                        s.label, m, tb, tc, tb / tc, exact ? "yes" : "no", tb / tc >= 1.05 ? "yes" : "no");
        }
    }
}

void gpu_tests() {
    static_assert(pf::EsimdDsv41Q5KPrefillV3Kernel<4, 4, 4, false, false>::SLM == 32 * 1024);
    static_assert(pf::EsimdDsv41Q5KPrefillV3Kernel<4, 2, 4, false, false>::SLM <= 16 * 1024);
    static_assert(pf::EsimdDsv41Q5KDualQkvDecodeKernel<8, 1, 10, false>::RED == 10240);
    static_assert(pf::EsimdDsv41Q5KDualQkvDecodeKernel<8, 1, 10, true>::RED == 5120);
    static_assert(pf::EsimdDsv41Q5KDualQkvDecodeKernel<4, 1, 4, false>::RED <= 16 * 1024);
    static_assert(pf::EsimdDsv41Q5KDualQkvDecodeKernel<4, 1, 4, true>::RED <= 16 * 1024);
    const char* mask = std::getenv("ZE_AFFINITY_MASK");
    const char* selector = std::getenv("ONEAPI_DEVICE_SELECTOR");
    check(mask && !std::strcmp(mask, "5") && selector && !std::strcmp(selector, "level_zero:0"), "Card 5 only");
    sycl::device dev{sycl::gpu_selector_v};
    check(dev.get_info<sycl::ext::intel::info::device::pci_address>() == "0000:e3:00.0", "Card 5 PCI");
    sycl::queue q{dev, sycl::property::queue::in_order{}};
    std::printf("device=%s PCI=0000:e3:00.0 ZE_AFFINITY_MASK=5 ONEAPI_DEVICE_SELECTOR=level_zero:0\n",
                dev.get_info<sycl::info::device::name>().c_str());
    std::mt19937 rng(0x20u);
    dual_qkv(q, rng);
    prefill_wgn4(q, rng);
    std::printf("0-ULP parity memcmp==0: %d/%d\n", parity_ok, parity_total);
    std::printf("M-invariance rows memcmp==0: %d/%d\n", inv_ok, inv_total);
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
        std::fprintf(stderr, "Wave-20U FAIL: %s\n", e.what());
        return 1;
    }
    return 0;
}
