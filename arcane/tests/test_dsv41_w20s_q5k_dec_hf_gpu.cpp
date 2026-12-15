// Wave-20S Track C. Compare prepacked Q5_K decode to the matching Wave-20O
// reduction order. Only grouped wo_a gets its packed input from MLA for free.
#include "deepseek41_prefill_fast.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <climits>
#include <cmath>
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
int checks = 0;

void check(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
    ++checks;
}

void cpu_tests() {
    using Addresses = std::array<uintptr_t, 4>;
    constexpr Addresses ptrs{0x10000010, 0x30000000, 0x50000000, 0x70000000};
    constexpr size_t wb = size_t(8) * 1024 * 16 * 176;
    auto io = [](Addresses p, size_t bytes, int m = 8, int n = 1024, int k = 4096,
                 int xp = 32768, int yp = 8192, int g = 8) {
        return pf::valid_q5k_decode_hf_io(reinterpret_cast<void*>(p[0]), bytes, reinterpret_cast<void*>(p[1]),
            reinterpret_cast<void*>(p[2]), reinterpret_cast<void*>(p[3]), m, n, k, xp, yp, g);
    };
    check(io(ptrs, wb), "grouped wo_a, W only 16-byte aligned");
    check(!io(ptrs, wb - 1), "short weights");
    check(!io(ptrs, SIZE_MAX), "wrapping weight size");
    check(!io(ptrs, wb, 0) && !io(ptrs, wb, 9), "M bounds");
    check(!io(ptrs, wb, 1, 0) && !io(ptrs, wb, 1, 17), "N bounds");
    check(!io(ptrs, wb, 1, 16, 256) && !io(ptrs, wb, 1, 16, 513), "K bounds");
    check(!io(ptrs, wb, 1, 16, 512, 544, 20, 1) && io(ptrs, wb, 1, 16, 512, 640, 20, 1),
          "16-byte SX pitch alignment with padding");
    check(!io(ptrs, wb, 1, 16, 768, 1536, 32, 2), "unaligned group SX");
    check(!io(ptrs, wb, 1, 1024, 4096, 32640) && !io(ptrs, wb, 1, 1024, 4096, 32800), "X pitch");
    check(!io(ptrs, wb, 1, 1024, 4096, 32768, 8188) && !io(ptrs, wb, 1, 1024, 4096, 32768, 8194), "Y pitch");
    check(!io(ptrs, wb, 1, 16, 512, -128, 16, 1) && !io(ptrs, wb, 1, 16, 512, 512, -4, 1), "negative pitch");
    check(!io(ptrs, wb, 1, 16, 512, 512, 16, 0) &&
          !io(ptrs, wb, 1, 16, 512, 512, 16, INT_MAX), "invalid group count");
    check(io(ptrs, wb, 1, 16, 512, 1 << 23, 16, 1) &&
          !io(ptrs, wb, 1, 16, 512, (1 << 23) + 128, 16, 1), "2D pitch bound");
    check(!io(ptrs, wb, 8, INT_MAX - 15, 1 << 23, 1 << 23, INT_MAX - 15, 1), "large weights");
    for (size_t i = 0; i < ptrs.size(); ++i) {
        Addresses p = ptrs;
        p[i] = 0;
        check(!io(p, wb), "null pointer");
        p[i] = ptrs[i] + (i ? 32 : 8);
        check(!io(p, wb), "alignment");
        p[i] = UINTPTR_MAX - 63;
        check(!io(p, wb), "wrapping pointer");
        constexpr size_t lengths[]{wb, 8 * 32768 * 2, 8 * 1024 * 4, 8 * 8192 * 4};
        for (size_t j = i + 1; j < ptrs.size(); ++j) {
            p = ptrs;
            p[0] -= 16;
            p[j] = p[i] + lengths[i];
            check(io(p, wb), "adjacent buffers");
            p[j] -= 64;
            check(!io(p, wb), "partial overlap");
        }
    }

    const auto* w = reinterpret_cast<void*>(ptrs[0]);
    for (int m = 0; m <= 9; ++m) {
        const bool small = m >= 1 && m <= 8;
        check(pf::can_dsv41_q5k_grouped_woa_decode_hf(GGML_Q5_K, w, m) == small, "wo_a gate");
        for (bool exact : {false, true}) {
            auto can = [&](int n, int k) { return pf::can_dsv41_q5k_decode_hf(GGML_Q5_K, w, m, n, k, exact); };
            check(can(5120, 2304) == small, "sh_down gate");
            check(can(5120, 8192) == (small && m >= 4), "wo_b gate");
            check(!can(32768, 1280) && !can(32768, 1536), "wq_b disabled");
            check(!can(1024, 4096) && !can(5120, 4096) && !can(2304, 5120), "other dense shapes");
        }
    }
    for (const void* bad : std::array<const void*, 2>{nullptr, reinterpret_cast<void*>(ptrs[0] + 8)}) {
        check(!pf::can_dsv41_q5k_decode_hf(GGML_Q5_K, bad, 6, 5120, 2304), "invalid dense W");
        check(!pf::can_dsv41_q5k_grouped_woa_decode_hf(GGML_Q5_K, bad, 6), "invalid grouped W");
    }
    check(!pf::can_dsv41_q5k_decode_hf(GGML_Q6_K, w, 6, 5120, 2304) &&
          !pf::can_dsv41_q5k_grouped_woa_decode_hf(GGML_Q6_K, w, 6), "wrong weight type");
    std::printf("CPU checks=%d failures=0\n", checks);
}

#ifdef TEST_GPU_MODE
namespace dp = b70::dense_kquant_iq4xs_dpas;
using hf = sycl::half;
using Bytes = std::vector<uint8_t>;
using Floats = std::vector<float>;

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
double bench(sycl::queue& q, Launch launch, int iters = 30) {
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
    // Take the median paired speedup over five complete ABBA rounds.
    std::array<std::pair<double, double>, 5> rounds;
    for (auto& round : rounds) {
        const double a1 = bench(q, a), b1 = bench(q, b), b2 = bench(q, b), a2 = bench(q, a);
        round = {(a1 + a2) / 2, (b1 + b2) / 2};
    }
    std::sort(rounds.begin(), rounds.end(), [](auto x, auto y) {
        return x.first / x.second < y.first / y.second;
    });
    return rounds[2];
}

struct Shape {
    const char* name;
    int G, N, K;
    bool grouped;
};

int parity_ok = 0, parity_total = 0;

void run_shape(sycl::queue& q, std::mt19937& rng, const Shape& s) {
    constexpr int MM = 8;
    const int XP = s.grouped ? pf::kWoaXPitch : s.K;
    const int YP = s.grouped ? pf::kWoaYPitch : s.N;
    const size_t group_wbytes = size_t(s.N) * ggml_row_bytes(GGML_Q5_K, s.K);
    Bytes raw;
    for (int g = 0; g < s.G; ++g) {
        const Bytes part = weights(s.N, s.K, rng);
        raw.insert(raw.end(), part.begin(), part.end());
    }
    Buffer<uint8_t> w(q, raw);
    for (int g = 0; g < s.G; ++g) {
        if (!dp::repack_dense_to_xmx_gpu_inplace(q, GGML_Q5_K, w.p + g * group_wbytes, s.N, s.K))
            throw std::runtime_error("Q5_K repack failed");
    }

    Floats x(size_t(MM) * XP);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    for (size_t i = 0; i < x.size(); ++i) x[i] = dist(rng);
    // Exercise clamp + RNE, cancellation, signed zero and subnormal inputs.
    for (int m = 0; m < MM; ++m) {
        float* r = x.data() + size_t(m) * XP;
        for (int k = 0; k < XP; k += 257) r[k] = (k & 1) ? -65536.0f : 65536.0f;
        for (int k = 1; k < XP; k += 509) r[k] = (k & 2) ? -0.0f : 0.0f;
        for (int k = 2; k < XP; k += 1021) r[k] = std::ldexp(dist(rng), -140);
        if (XP > 40) {
            r[32] = 1.0f + std::ldexp(1.0f, -11);
            r[33] = -(1.0f + std::ldexp(1.0f, -11));
            r[34] = 1.0f + std::ldexp(1.0f, -10);
            r[35] = 3.0e4f;
            r[36] = -3.0e4f;
        }
    }
    Buffer<float> dx(q, x), sx(q, size_t(MM) * XP / 32), yb(q, size_t(MM) * YP), yc(q, size_t(MM) * YP);
    Buffer<hf> xh(q, size_t(MM) * XP);
    pf::launch_pack_f32_to_fp16_sum(q, dx.p, xh.p, sx.p, MM, XP);

    auto base = [&](int m, bool exact) {
        const bool ok = s.grouped
            ? pf::try_launch_dsv41_q5k_grouped_woa_decode(q, w.p, dx.p, yb.p, m, exact)
            : pf::try_launch_dsv41_q5k_decode(q, w.p, dx.p, yb.p, m, s.N, s.K, exact);
        if (!ok) throw std::runtime_error("baseline declined");
    };
    auto candidate = [&](int m, bool exact) {
        return s.grouped
            ? pf::try_launch_dsv41_q5k_grouped_woa_decode_hf(q, w.p, xh.p, sx.p, yc.p, m, exact)
            : pf::try_launch_dsv41_q5k_decode_hf(q, w.p, xh.p, sx.p, yc.p, m, s.N, s.K, exact);
    };
    const bool wo_b = s.K == 8192;
    for (bool exact : {true, false}) {
        base(MM, exact);
        const Floats full = yb.read(size_t(MM) * YP);
        for (int m = 1; m <= MM; ++m) {
            base(m, exact);
            const Floats ref = yb.read(size_t(m) * YP);
            check(!std::memcmp(ref.data(), full.data(), ref.size() * sizeof(float)), "M-invariance");
            if (wo_b && m < 4) {
                check(!candidate(m, exact), "wo_b below cutoff");
                continue;
            }
            q.fill(yc.p, -777.0f, size_t(MM) * YP).wait_and_throw();
            check(candidate(m, exact), "candidate declined");
            const Floats got = yc.read(size_t(MM) * YP);
            check(std::all_of(got.begin() + ref.size(), got.end(),
                             [](float v) { return v == -777.0f; }), "output overrun");
            const bool ok = !std::memcmp(ref.data(), got.data(), ref.size() * sizeof(float));
            ++parity_total;
            parity_ok += ok;
            std::printf("PARITY %-7s M=%d exact_order=%d %s\n", s.name, m, exact, ok ? "0-ULP" : "FAIL");
            check(ok, "bit mismatch");
        }
    }

    // Match the Card 5 prototype's exact-order comparison. Dense B pays
    // for packing every launch. Grouped B consumes the already packed MLA pair.
    for (int m : {wo_b ? 4 : 1, 6}) {
        auto a = [&] { base(m, true); };
        auto b = [&] {
            if (!s.grouped) pf::launch_pack_f32_to_fp16_sum(q, dx.p, xh.p, sx.p, m, XP);
            if (!candidate(m, true)) throw std::runtime_error("ABBA candidate declined");
        };
        const auto [ta, tb] = abba(q, a, b);
        std::printf("ABBA %-7s M=%d mode=%-11s base=%.4f us cand=%.4f us speedup=%.6fx\n",
                    s.name, m, s.grouped ? "kernel" : "pack+kernel", ta, tb, ta / tb);
    }
}

void gpu_tests() {
    const char* mask = std::getenv("ZE_AFFINITY_MASK");
    const char* selector = std::getenv("ONEAPI_DEVICE_SELECTOR");
    check(mask && !std::strcmp(mask, "5") && selector && !std::strcmp(selector, "level_zero:0"), "Card 5 only");
    sycl::device dev{sycl::gpu_selector_v};
    const auto pci = dev.get_info<sycl::ext::intel::info::device::pci_address>();
    check(pci == "0000:e3:00.0", "expected Card 5 PCI address");
    sycl::queue q{dev, sycl::property::queue::in_order{}};
    std::printf("device=%s pci=%s ZE_AFFINITY_MASK=%s\n", dev.get_info<sycl::info::device::name>().c_str(),
                pci.c_str(), mask);
    std::mt19937 rng(0x20c);
    run_shape(q, rng, {"wo_a", 8, 1024, 4096, true});
    run_shape(q, rng, {"wo_b", 1, 5120, 8192, false});
    run_shape(q, rng, {"sh_down", 1, 5120, 2304, false});
    // Exercise 16-byte padded SX 2D surface pitch on GPU (K=512, x_pitch=640, M=8).
    {
        constexpr int PM = 8, PN = 64, PK = 512, PXP = 640, PYP = 68;
        Buffer<uint8_t> wp(q, weights(PN, PK, rng));
        check(dp::repack_dense_to_xmx_gpu_inplace(q, GGML_Q5_K, wp.p, PN, PK), "padded Q5_K repack");
        Floats xp(size_t(PM) * PXP);
        std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
        for (float& v : xp) v = dist(rng);
        Buffer<float> dx(q, xp), sx(q, size_t(PM) * (PXP / 32)), yb(q, size_t(PM) * PYP), yc(q, size_t(PM) * PYP);
        Buffer<hf> xh(q, size_t(PM) * PXP);
        pf::launch_pack_f32_to_fp16_sum(q, dx.p, xh.p, sx.p, PM, PXP);
        q.fill(yb.p, -777.0f, size_t(PM) * PYP);
        q.fill(yc.p, -777.0f, size_t(PM) * PYP).wait_and_throw();
        pf::launch_dsv41_q5k_decode_cfg<4, 2, false>(q, wp.p, dx.p, yb.p, PM, PN, PK, 1, PXP, PYP);
        check(pf::launch_dsv41_q5k_decode_hf_cfg<4, 2, false>(q, wp.p, xh.p, sx.p, yc.p, PM, PN, PK, 1, PXP, PYP),
              "padded SX decode_hf launch");
        const Floats ref = yb.read(size_t(PM) * PYP), got = yc.read(size_t(PM) * PYP);
        check(std::memcmp(ref.data(), got.data(), ref.size() * sizeof(float)) == 0, "padded SX 0-ULP mismatch");
        for (int m = 0; m < PM; ++m)
            for (int c = PN; c < PYP; ++c)
                check(got[size_t(m) * PYP + c] == -777.0f, "padded Y sentinel overwritten");
        std::printf("PARITY pad_sx  M=%d x_pitch=%d 0-ULP\n", PM, PXP);
    }
    std::printf("0-ULP parity memcmp==0: %d/%d\n", parity_ok, parity_total);
    std::printf("GPU checks=%d failures=0\n", checks);
}
#endif
} // namespace

int main() {
    try {
        cpu_tests();
#ifdef TEST_GPU_MODE
        checks = 0;
        gpu_tests();
#endif
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}
