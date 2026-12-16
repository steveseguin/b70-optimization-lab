// Wave-21N Track A: Balanced Q5_K dual shared-expert (gate + up + clamped SwiGLU) prefill V6 gate.
// CPU: launch-config table, C2 split rule, I/O validation (and, host-only, the no-launch stub).
// GPU (--gpu, physical Card 4 only: ZE_AFFINITY_MASK=4, PCI 0000:a3:00.0): act_hf cosine vs an FP32
// reference (raw GGUF Q5_K dequant x FP32 X, double accumulation) over five input patterns with the clamp
// active (10, the graph default) and inactive (1e30); act_sx == per-32 tree of float(act_hf) bit for bit;
// 0 NaN/Inf; no write past row M - 1; every WN / C1 / C2 launch bit-identical; run-to-run determinism;
// invalid I/O returns false without writing; WN screen; cold 40-slot rotational A B B A vs
// try_launch_dsv41_q5k_dual_shexp_prefill_v4, kernel-only and full stage (FP16 pack + GEMM + SwiGLU).
#define B70_DSV41_Q5K_PREFILL_LIGHT 1
#ifndef B70_SHARED_HOST_ONLY
#include "deepseek41_prefill_fast.hpp"
#endif
#include "deepseek41_q5k_dual_shexp_v6.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {
namespace dv = b70::dsv41_q5k_dual_shexp_v6;
int checks = 0;

void check(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
    ++checks;
}

void cpu_tests() {
    check(dv::dual_threads(2304, 512) == 2304 && dv::dual_threads(2304, 256) == 1152, "thread count");
    check(dv::c2_rows_per_launch(2304, 512) == 256 && dv::c2_rows_per_launch(2304, 449) == 256, "C2 split");
    check(dv::c2_rows_per_launch(2304, 256) == 0 && dv::c2_rows_per_launch(2304, 448) == 0 &&
          dv::c2_rows_per_launch(2304, 1) == 0, "C2 one wave");
    check(dv::c2_rows_per_launch(2304, 1024) == 0, "C2 above 1.5 waves");
    check(dv::wn_ok(2304, 2) && dv::wn_ok(2304, 4) && dv::wn_ok(2304, 8), "WN 2/4/8 divide 144 tiles");
    check(!dv::wn_ok(2304, 1) && !dv::wn_ok(2304, 3) && !dv::wn_ok(2304, 16) && !dv::wn_ok(2320, 2) &&
          !dv::wn_ok(2368, 8), "WN reject");
    for (int m : {256, 512}) {
        const int c = dv::q5k_dual_sh_v6_cfg(2304, 5120, m);
        std::printf("CFG M=%d cfg=%d wn=%d c2=%d rows_per_launch=%d\n", m, c, dv::cfg_wn(c), int(dv::cfg_c2(c)),
                    dv::cfg_c2(c) ? dv::c2_rows_per_launch(2304, m) : m);
        check(c == 0 || (dv::wn_ok(2304, dv::cfg_wn(c)) && (c % 10 == 1 || c % 10 == 2)), "cfg encoding");
    }
    for (int m : {1, 8, 64, 128, 255, 257, 384, 511, 513, 1024})
        check(dv::q5k_dual_sh_v6_cfg(2304, 5120, m) == 0, "cfg exact M buckets");
    for (int m : {256, 512})
        check(dv::q5k_dual_sh_v6_cfg(2048, 5120, m) == 0 && dv::q5k_dual_sh_v6_cfg(2304, 4096, m) == 0 &&
              dv::q5k_dual_sh_v6_cfg(5120, 2304, m) == 0, "cfg exact shape");

    auto P = [](uintptr_t a) { return reinterpret_cast<void*>(a); };
    auto F = [](uintptr_t a) { return reinterpret_cast<float*>(a); };
    const uintptr_t g = 0x10000000, u = 0x20000000, x = 0x40000000, h = 0x50000000, s = 0x60000000;
    auto io = [&](uintptr_t G, uintptr_t U, uintptr_t X, uintptr_t H, uintptr_t S, float lim = 10.0f, int M = 512,
                  int N = 2304, int K = 5120) {
        return dv::valid_dual_shexp_v6_io(P(G), P(U), P(X), P(H), P(S), lim, M, N, K);
    };
    check(io(g, u, x, h, s) && io(g, u, x, h, 0) && io(g, u, x, h, s, 10.0f, 1) && io(g, u, x, h, s, 10.0f, 257),
          "valid I/O");
    check(io(g, g, x, h, s), "gate and up may alias (read-only)");
    check(!io(0, u, x, h, s) && !io(g, 0, x, h, s) && !io(g, u, 0, h, s) && !io(g, u, x, 0, s), "null reject");
    check(!io(g + 32, u, x, h, s) && !io(g, u + 16, x, h, s) && !io(g, u, x + 2, h, s) &&
          !io(g, u, x, h + 32, s) && !io(g, u, x, h, s + 4), "alignment reject");
    check(!io(g, u, x, h, s, 0.0f) && !io(g, u, x, h, s, -1.0f) &&
          !io(g, u, x, h, s, std::numeric_limits<float>::quiet_NaN()) &&
          !io(g, u, x, h, s, std::numeric_limits<float>::infinity()), "clamp reject");
    check(!io(g, u, x, h, s, 10.0f, 0) && !io(g, u, x, h, s, 10.0f, -1) && !io(g, u, x, h, s, 10.0f, 512, 2320) &&
          !io(g, u, x, h, s, 10.0f, 512, 16) && !io(g, u, x, h, s, 10.0f, 512, 2304, 5376 - 128) &&
          !io(g, u, x, h, s, 10.0f, 512, 2304, 128), "shape reject");
    check(!io(g, u, x, h, s, 10.0f, (1 << 24) + 1) && !io(g, u, x, h, s, 10.0f, 512, 2304, 1 << 24),
          "2D surface limit reject");
    // Output overlaps: act_hf over X / W / act_sx; act_sx over X / W / act_hf.
    const size_t hb = size_t(512) * 2304 * 2;
    check(!io(g, u, x, x, s) && !io(g, u, x + 64, x, s) && !io(g, u, x, g, s) && !io(g, u, x, u + 64, s) &&
          !io(g, u, x, h, h + hb - 64) && !io(g, u, x, h, x) && !io(g, u, x, h, u), "overlap reject");
    check(io(g, u, x, h, h + hb), "adjacent act_sx accepted");
    check(!io(UINTPTR_MAX - 63, u, x, h, s), "pointer range overflow reject");
#ifdef B70_SHARED_HOST_ONLY
    struct NoQueue {} nq;
    check(!dv::try_launch_dsv41_q5k_dual_shexp_prefill_v6(nq, P(g), P(u), P(x), P(h), F(s), 10.0f, 512, 2304, 5120),
          "host-only stub returns false");
#else
    (void)F;
#endif
    std::printf("CPU checks=%d failures=0\n", checks);
}

#if defined(TEST_GPU_MODE) && !defined(B70_XE_LPG)
using namespace b70;
namespace pf = b70::dsv41_prefill_fast;
namespace dp = b70::dense_kquant_iq4xs_dpas;
using hf = sycl::half;
using Bytes = std::vector<uint8_t>;
using Floats = std::vector<float>;
using Halves = std::vector<hf>;
using Clock = std::chrono::steady_clock;
constexpr int N = 2304, K = 5120, kMM = 512, kSx = N / 32;
constexpr int kSlots = 40;  // one gate + up weight copy per layer: every timed launch reads cold weights
constexpr int kRounds = 7;
constexpr float kClampOn = 10.0f, kClampOff = 1e30f;
const char* kCardPci = "0000:a3:00.0";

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
    std::vector<T> read() const {
        std::vector<T> v(n);
        q.wait_and_throw();
        q.memcpy(v.data(), p, n * sizeof(T)).wait_and_throw();
        return v;
    }
    void poison() { q.memset(p, 0xff, n * sizeof(T)).wait_and_throw(); }
};

template<class T>
bool same(const std::vector<T>& a, const std::vector<T>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0;
}

float h2f(hf v) {
    _Float16 e;
    std::memcpy(&e, &v, 2);
    return float(e);
}

Bytes weights(int rows, std::mt19937& rng, unsigned d_exp, unsigned dm_exp) {
    constexpr size_t block = 176;
    Bytes w(size_t(rows) * size_t(K / 256) * block);
    for (auto& v : w) v = uint8_t(rng());
    for (size_t i = 0; i < w.size(); i += block) {
        const uint16_t d = uint16_t((d_exp << 10) | (rng() & 1023u)), dm = uint16_t((dm_exp << 10) | (rng() & 1023u));
        std::memcpy(w.data() + i, &d, 2);
        std::memcpy(w.data() + i + 2, &dm, 2);
    }
    return w;
}

enum Pattern { Random, PosBias, Wide, Outlier, Cancel, kPatterns };
constexpr const char* kPatternName[] = {"random", "posbias", "wide", "outlier", "cancel"};

Floats inputs(Pattern p, size_t n, std::mt19937& rng) {
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    Floats x(n);
    for (size_t i = 0; i < n; ++i) {
        switch (p) {
            case Random: x[i] = 2.0f * u(rng); break;
            case PosBias: x[i] = 0.5f + 0.5f * u(rng); break;
            case Wide: x[i] = std::copysign(std::exp2(8.0f * u(rng)), u(rng)); break;
            case Outlier: x[i] = (rng() & 127u) ? 0.5f * u(rng) : std::copysign(550.0f + 450.0f * u(rng), u(rng)); break;
            case Cancel: x[i] = (i & 1) ? -x[i - 1] * (1.0f + 0x1p-8f * u(rng)) : 1.0f + 0.5f * u(rng); break;
            default: break;
        }
    }
    return x;
}

// Sampled rows: M = 256 / 257 boundaries, 128-row work-group edges, C2 chunk edge (256).
const std::vector<int> kRows{0, 1, 2, 3, 4, 5, 6, 7, 31, 32, 100, 127, 128, 200, 255, 256, 300, 383, 384, 450, 505, 511};

// gate / up FP32 dot products in double for the sampled rows: out[ri * N + n].
void reference(const Floats& wg, const Floats& wu, const Floats& x, std::vector<double>& g, std::vector<double>& u) {
    g.assign(kRows.size() * size_t(N), 0.0);
    u.assign(kRows.size() * size_t(N), 0.0);
    const unsigned nt = std::max(1u, std::min(8u, std::thread::hardware_concurrency()));
    std::vector<std::thread> pool;
    for (unsigned t = 0; t < nt; ++t)
        pool.emplace_back([&, t] {
            for (int c = int(t); c < N; c += int(nt)) {
                const float* a = wg.data() + size_t(c) * K;
                const float* b = wu.data() + size_t(c) * K;
                for (size_t ri = 0; ri < kRows.size(); ++ri) {
                    const float* xr = x.data() + size_t(kRows[ri]) * K;
                    double sg = 0.0, su = 0.0;
                    for (int k = 0; k < K; ++k) {
                        sg += double(a[k]) * double(xr[k]);
                        su += double(b[k]) * double(xr[k]);
                    }
                    g[ri * size_t(N) + size_t(c)] = sg;
                    u[ri * size_t(N) + size_t(c)] = su;
                }
            }
        });
    for (auto& th : pool) th.join();
}

// Exact-math surface: clamp, SwiGLU, FP16 saturation (the act_hf range).
std::vector<double> act_reference(const std::vector<double>& g, const std::vector<double>& u, double limit,
                                  double& clamped_g, double& clamped_u) {
    std::vector<double> a(g.size());
    size_t cg = 0, cu = 0;
    for (size_t i = 0; i < g.size(); ++i) {
        const double gg = std::min(g[i], limit), uu = std::max(-limit, std::min(u[i], limit));
        cg += g[i] > limit;
        cu += std::abs(u[i]) > limit;
        a[i] = std::min(std::max(gg / (1.0 + std::exp(-gg)) * uu, -65504.0), 65504.0);
    }
    clamped_g = double(cg) / double(g.size());
    clamped_u = double(cu) / double(u.size());
    return a;
}

struct Acc {
    double cos = 1.0, rel_max = 0.0;
};
Acc compare(const Halves& y, const std::vector<double>& ref, int M) {
    double dot = 0, na = 0, nb = 0, emax = 0, rmax = 0;
    for (size_t ri = 0; ri < kRows.size(); ++ri) {
        if (kRows[ri] >= M) continue;
        for (int c = 0; c < N; ++c) {
            const double a = h2f(y[size_t(kRows[ri]) * N + c]), b = ref[ri * size_t(N) + c];
            dot += a * b;
            na += a * a;
            nb += b * b;
            emax = std::max(emax, std::abs(a - b));
            rmax = std::max(rmax, std::abs(b));
        }
    }
    Acc r;
    r.cos = (na > 0 && nb > 0) ? dot / std::sqrt(na * nb) : (na == nb ? 1.0 : 0.0);
    r.rel_max = rmax > 0 ? emax / rmax : emax;
    if (!std::isfinite(r.cos)) r.cos = 0.0;
    return r;
}

double cos_full(const Halves& a, const Halves& b, int M) {
    double dot = 0, na = 0, nb = 0;
    for (size_t i = 0; i < size_t(M) * N; ++i) {
        const double x = h2f(a[i]), y = h2f(b[i]);
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    const double r = dot / std::sqrt(na * nb);
    return std::isfinite(r) ? r : 0.0;
}

// act_sx == host_block_sum32(float(act_hf)) bit for bit; rows >= M untouched; no NaN/Inf below M.
struct SurfaceCheck {
    int sx_bad = 0, nonfinite = 0, tail_bad = 0;
};
SurfaceCheck surfaces(const Halves& ah, const Floats* as, int M) {
    SurfaceCheck r;
    for (int m = 0; m < M; ++m) {
        for (int c = 0; c < N; ++c)
            if (!std::isfinite(h2f(ah[size_t(m) * N + c]))) ++r.nonfinite;
        if (!as) continue;
        for (int j = 0; j < kSx; ++j) {
            float v[32];
            for (int i = 0; i < 32; ++i) v[i] = h2f(ah[size_t(m) * N + j * 32 + i]);
            const float e = pf::host_block_sum32(v), d = (*as)[size_t(m) * kSx + j];
            if (!std::isfinite(d)) ++r.nonfinite;
            if (std::memcmp(&e, &d, 4) != 0 && r.sx_bad++ < 4)
                std::printf("SX_MISMATCH m=%d blk=%d host=%.9g dev=%.9g\n", m, j, e, d);
        }
    }
    const auto* ht = reinterpret_cast<const uint16_t*>(ah.data() + size_t(M) * N);
    for (size_t i = 0; i < size_t(kMM - M) * N; ++i) r.tail_bad += ht[i] != 0xffffu;
    if (as) {
        const auto* st = reinterpret_cast<const uint32_t*>(as->data() + size_t(M) * kSx);
        for (size_t i = 0; i < size_t(kMM - M) * kSx; ++i) r.tail_bad += st[i] != 0xffffffffu;
    }
    return r;
}

double min_cos_v6 = 1.0, min_cos_v4 = 1.0, min_cos_v6_v4 = 1.0, max_rel_v6 = 0.0;
int sx_ok = 0, sx_total = 0, nf_ok = 0, nf_total = 0, tail_ok = 0, tail_total = 0, id_ok = 0, id_total = 0;
int det_ok = 0, det_total = 0, neg_ok = 0, neg_total = 0;
bool clamp_on_seen = false, clamp_off_clean = true;

struct Setup {
    sycl::queue& q;
    const uint8_t* wg;
    const uint8_t* wu;
    // Graph contract: try_launch for the enabled buckets; WN = 4 C1 elsewhere (M = 257 tail checks).
    void v6(const hf* xh, hf* ah, float* as, float lim, int M) const {
        if (dv::q5k_dual_sh_v6_cfg(N, K, M))
            check(dv::try_launch_dsv41_q5k_dual_shexp_prefill_v6(q, wg, wu, xh, ah, as, lim, M, N, K), "V6 try_launch");
        else
            dv::launch_dsv41_q5k_dual_shexp_v6(q, wg, wu, xh, ah, as, lim, M, N, K, 4, false);
    }
};

void negative_tests(sycl::queue& q, const uint8_t* wg, const uint8_t* wu, hf* xh) {
    Buffer<hf> out(q, size_t(kMM) * N);
    Buffer<float> outs(q, size_t(kMM) * kSx);
    out.poison();
    outs.poison();
    const auto h0 = out.read();
    const auto s0 = outs.read();
    auto no = [&](const void* g, const void* u, const hf* x, hf* h, float* s, float lim, int M, int n, int k,
                  const char* what) {
        const bool r = dv::try_launch_dsv41_q5k_dual_shexp_prefill_v6(q, g, u, x, h, s, lim, M, n, k);
        ++neg_total;
        neg_ok += !r;
        if (r) std::printf("NEGATIVE_LAUNCHED %s\n", what);
        check(!r, what);
    };
    const float nan = std::numeric_limits<float>::quiet_NaN(), inf = std::numeric_limits<float>::infinity();
    no(nullptr, wu, xh, out.p, outs.p, kClampOn, 512, N, K, "null gate");
    no(wg, nullptr, xh, out.p, outs.p, kClampOn, 512, N, K, "null up");
    no(wg, wu, nullptr, out.p, outs.p, kClampOn, 512, N, K, "null X");
    no(wg, wu, xh, nullptr, outs.p, kClampOn, 512, N, K, "null act_hf");
    no(wg + 32, wu, xh, out.p, outs.p, kClampOn, 512, N, K, "misaligned gate");
    no(wg, wu, xh + 16, out.p, outs.p, kClampOn, 512, N, K, "misaligned X");
    no(wg, wu, xh, out.p + 8, outs.p, kClampOn, 512, N, K, "misaligned act_hf");
    no(wg, wu, xh, out.p, outs.p + 1, kClampOn, 512, N, K, "misaligned act_sx");
    for (int m : {0, -1, 1, 128, 255, 257, 384, 511, 513})
        no(wg, wu, xh, out.p, outs.p, kClampOn, m, N, K, "M outside the enabled buckets");
    no(wg, wu, xh, out.p, outs.p, kClampOn, 512, 2048, K, "N != 2304");
    no(wg, wu, xh, out.p, outs.p, kClampOn, 512, N, 4096, "K != 5120");
    for (float lim : {0.0f, -10.0f, nan, inf}) no(wg, wu, xh, out.p, outs.p, lim, 512, N, K, "bad clamp");
    no(wg, wu, xh, xh, outs.p, kClampOn, 512, N, K, "act_hf overlaps X");
    no(wg, wu, xh, out.p, reinterpret_cast<float*>(out.p), kClampOn, 512, N, K, "act_sx overlaps act_hf");
    no(wg, wu, xh, reinterpret_cast<hf*>(const_cast<uint8_t*>(wg)), outs.p, kClampOn, 512, N, K, "act_hf overlaps gate");
    sycl::queue ooo{q.get_context(), q.get_device()};
    {
        const bool r = dv::try_launch_dsv41_q5k_dual_shexp_prefill_v6(ooo, wg, wu, xh, out.p, outs.p, kClampOn, 512, N, K);
        ++neg_total;
        neg_ok += !r;
        check(!r, "out-of-order queue");
    }
    bool threw = false;
    try {
        dv::launch_dsv41_q5k_dual_shexp_v6(q, wg, wu, xh, out.p, outs.p, kClampOn, 512, N, K, 3, false);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    ++neg_total;
    neg_ok += threw;
    check(threw, "explicit launcher rejects WN = 3");
    q.wait_and_throw();
    check(same(out.read(), h0) && same(outs.read(), s0), "rejected launches wrote nothing");
    std::printf("NEGATIVE_IO %d/%d rejected, outputs untouched\n", neg_ok, neg_total);
}

double block_us(sycl::queue& q, int slots, const std::function<void(int)>& launch) {
    q.wait_and_throw();
    const auto t0 = Clock::now();
    for (int i = 0; i < slots; ++i) launch(i);
    q.wait_and_throw();
    return std::chrono::duration<double, std::micro>(Clock::now() - t0).count() / slots;
}

void gpu_tests() {
    sycl::queue q{sycl::gpu_selector_v, sycl::property::queue::in_order{}};
    const auto dev = q.get_device();
    const char* mask = std::getenv("ZE_AFFINITY_MASK");
    const std::string pci = dev.get_info<sycl::ext::intel::info::device::pci_address>();
    std::printf("device=%s pci=%s ZE_AFFINITY_MASK=%s l2=%zu slm=%zu cus=%u free=%zu\n",
                dev.get_info<sycl::info::device::name>().c_str(), pci.c_str(), mask ? mask : "(unset)",
                size_t(dev.get_info<sycl::info::device::global_mem_cache_size>()),
                size_t(dev.get_info<sycl::info::device::local_mem_size>()),
                unsigned(dev.get_info<sycl::info::device::max_compute_units>()),
                size_t(dev.get_info<sycl::ext::intel::info::device::free_memory>()));
    check(mask && std::string(mask) == "4" && pci == kCardPci, "physical Card 4 (ZE_AFFINITY_MASK=4) required");
    check(dev.get_info<sycl::ext::intel::info::device::free_memory>() >= (3ull << 30), "low free VRAM on Card 4");
    std::printf("Card 4 PCI %s W21N_A=1\n", kCardPci);

    std::mt19937 rng(0x21a7);
    const size_t row_bytes = size_t(K / 256) * 176u, wbytes = size_t(N) * row_bytes;
    const Bytes raw_g = weights(N, rng, 4, 8), raw_u = weights(N, rng, 4, 8);
    Floats wfg(size_t(N) * K), wfu(size_t(N) * K);
    for (int r = 0; r < N; ++r) {
        dequant_row(GGML_Q5_K, raw_g.data() + size_t(r) * row_bytes, wfg.data() + size_t(r) * K, K);
        dequant_row(GGML_Q5_K, raw_u.data() + size_t(r) * row_bytes, wfu.data() + size_t(r) * K, K);
    }
    Buffer<uint8_t> wg(q, raw_g), wu(q, raw_u);
    check(dp::repack_dense_to_xmx_gpu_inplace(q, GGML_Q5_K, wg.p, N, K) &&
          dp::repack_dense_to_xmx_gpu_inplace(q, GGML_Q5_K, wu.p, N, K), "repack");
    const size_t xn = size_t(kMM) * K, hn = size_t(kMM) * N, sn = size_t(kMM) * kSx;
    Buffer<float> xf(q, xn), sx(q, xn / 32), as4(q, sn), as6(q, sn), asd(q, sn);
    Buffer<hf> xh(q, xn), ah4(q, hn), ah6(q, hn), ahd(q, hn);
    const Setup run{q, wg.p, wu.p};

    negative_tests(q, wg.p, wu.p, xh.p);

    std::vector<double> gref, uref;
    for (int p = 0; p < kPatterns; ++p) {
        const Floats x = inputs(Pattern(p), xn, rng);
        q.memcpy(xf.p, x.data(), xn * sizeof(float)).wait_and_throw();
        pf::launch_pack_f32_to_fp16_sum(q, xf.p, xh.p, sx.p, kMM, K);
        reference(wfg, wfu, x, gref, uref);
        for (float lim : {kClampOn, kClampOff}) {
            double cg = 0, cu = 0;
            const std::vector<double> ref = act_reference(gref, uref, lim, cg, cu);
            if (lim == kClampOn) clamp_on_seen |= cg > 0 && cu > 0;
            else clamp_off_clean &= cg == 0 && cu == 0;
            for (int M : {512, 256, 257}) {
                ah4.poison();
                as4.poison();
                check(pf::try_launch_dsv41_q5k_dual_shexp_prefill_v4(q, wg.p, wu.p, xh.p, sx.p, ah4.p, as4.p, lim, M,
                                                                     N, K), "V4 baseline launch");
                ah6.poison();
                as6.poison();
                run.v6(xh.p, ah6.p, as6.p, lim, M);
                const Halves h6 = ah6.read(), h4 = ah4.read();
                const Floats s6 = as6.read();
                const Acc a6 = compare(h6, ref, M), a4 = compare(h4, ref, M);
                const double c64 = cos_full(h6, h4, M);
                min_cos_v6 = std::min(min_cos_v6, a6.cos);
                min_cos_v4 = std::min(min_cos_v4, a4.cos);
                min_cos_v6_v4 = std::min(min_cos_v6_v4, c64);
                max_rel_v6 = std::max(max_rel_v6, a6.rel_max);
                const SurfaceCheck sc = surfaces(h6, &s6, M);
                std::printf("ACC M=%3d pattern=%-7s clamp=%-5g clamped_g=%.3f clamped_u=%.3f cos_v6=%.9f rel_v6=%.3e "
                            "cos_v4=%.9f rel_v4=%.3e cos_v6_vs_v4=%.9f sx_bad=%d nonfinite=%d tail_bad=%d\n",
                            M, kPatternName[p], double(lim), cg, cu, a6.cos, a6.rel_max, a4.cos, a4.rel_max, c64,
                            sc.sx_bad, sc.nonfinite, sc.tail_bad);
                ++sx_total;
                sx_ok += sc.sx_bad == 0;
                ++nf_total;
                nf_ok += sc.nonfinite == 0;
                check(a6.cos >= ((p == Wide || p == Outlier) ? 0.99995 : 0.99999),
                      "V6 act_hf cosine vs FP32 reference");
                check(sc.sx_bad == 0, "act_sx == per-32 tree of float(act_hf)");
                check(sc.nonfinite == 0, "NaN/Inf in V6 outputs");
                if (M < kMM) {
                    ++tail_total;
                    tail_ok += sc.tail_bad == 0;
                    check(sc.tail_bad == 0, "V6 wrote past row M - 1");
                }
                if (p != Random && p != Wide) continue;
                // Every WN x C1/C2 launch is the same arithmetic: bit-identical to the graph launch.
                for (int wn : {2, 4, 8})
                    for (bool c2 : {false, true}) {
                        ahd.poison();
                        asd.poison();
                        dv::launch_dsv41_q5k_dual_shexp_v6(q, wg.p, wu.p, xh.p, ahd.p, asd.p, lim, M, N, K, wn, c2);
                        const bool ok = same(ahd.read(), h6) && same(asd.read(), s6);
                        ++id_total;
                        id_ok += ok;
                        if (!ok) std::printf("IDENTITY_FAIL M=%d WN=%d C%d\n", M, wn, c2 ? 2 : 1);
                        check(ok, "WN / C1 / C2 bit identity");
                    }
                // act_sx = null: act_hf unchanged, act_sx untouched.
                ahd.poison();
                asd.poison();
                run.v6(xh.p, ahd.p, nullptr, lim, M);
                const Floats sd = asd.read();
                bool nosx = same(ahd.read(), h6);
                for (const float v : sd) {
                    uint32_t b;
                    std::memcpy(&b, &v, 4);
                    nosx &= b == 0xffffffffu;
                }
                ++id_total;
                id_ok += nosx;
                check(nosx, "act_sx = null leaves act_hf identical and act_sx untouched");
                bool det = true;
                for (int rep = 0; rep < 2; ++rep) {
                    ahd.poison();
                    asd.poison();
                    run.v6(xh.p, ahd.p, asd.p, lim, M);
                    det &= same(ahd.read(), h6) && same(asd.read(), s6);
                }
                ++det_total;
                det_ok += det;
                check(det, "V6 run-to-run determinism");
            }
        }
    }
    check(clamp_on_seen && clamp_off_clean, "clamp active (10) clamps gate and up; clamp inactive (1e30) never does");

    // Cold rotational benchmarks: kSlots gate + up copies (one per layer), shared warm X, graph-shaped
    // outputs (act_hf + act_sx), clamp 10.
    q.memcpy(xf.p, inputs(Random, xn, rng).data(), xn * sizeof(float)).wait_and_throw();
    pf::launch_pack_f32_to_fp16_sum(q, xf.p, xh.p, sx.p, kMM, K);
    Buffer<uint8_t> sg(q, wbytes * kSlots), su(q, wbytes * kSlots);
    for (int i = 0; i < kSlots; ++i) {
        q.memcpy(sg.p + size_t(i) * wbytes, wg.p, wbytes);
        q.memcpy(su.p + size_t(i) * wbytes, wu.p, wbytes);
    }
    q.wait_and_throw();
    auto G = [&](int i) { return sg.p + size_t(i) * wbytes; };
    auto U = [&](int i) { return su.p + size_t(i) * wbytes; };
    struct Pick {
        int wn = 4;
        double us = 1e30;
    };
    double spk[2] = {0, 0}, sps[2] = {0, 0};
    for (int mi = 0; mi < 2; ++mi) {
        const int M = mi == 0 ? 512 : 256;
        const int cfg = dv::q5k_dual_sh_v6_cfg(N, K, M);
        auto v4 = [&](int i) {
            pf::try_launch_dsv41_q5k_dual_shexp_prefill_v4(q, G(i), U(i), xh.p, sx.p, ah4.p, as4.p, kClampOn, M, N, K);
        };
        auto v6x = [&](int wn, bool c2) {
            return [&, wn, c2](int i) {
                dv::launch_dsv41_q5k_dual_shexp_v6(q, G(i), U(i), xh.p, ah6.p, as6.p, kClampOn, M, N, K, wn, c2);
            };
        };
        auto v6c = [&](int i) {
            dv::try_launch_dsv41_q5k_dual_shexp_prefill_v6(q, G(i), U(i), xh.p, ah6.p, as6.p, kClampOn, M, N, K);
        };
        auto pack = [&] { pf::launch_pack_f32_to_fp16_sum(q, xf.p, xh.p, sx.p, M, K); };
        auto st4 = [&](int i) { pack(); v4(i); };
        auto st6 = [&](int i) { pack(); v6c(i); };

        // Tier 1: WN screen (median of 5 cold blocks), V4 reference.
        auto screen = [&](const std::function<void(int)>& f) {
            block_us(q, kSlots, f);
            std::array<double, 5> t{};
            for (auto& v : t) v = block_us(q, kSlots, f);
            std::sort(t.begin(), t.end());
            return t[2];
        };
        const double s4 = screen(v4);
        std::printf("SCREEN M=%3d V4 us=%9.3f\n", M, s4);
        const bool split = dv::c2_rows_per_launch(N, M) != 0;
        Pick best[2];
        for (int c = 0; c < (split ? 2 : 1); ++c)
            for (int wn : {2, 4, 8}) {
                const double t = screen(v6x(wn, c == 1));
                std::printf("SCREEN M=%3d C%d WN=%d us=%9.3f vs_v4=%7.4fx\n", M, c + 1, wn, t, s4 / t);
                if (t < best[c].us) best[c] = {wn, t};
            }
        if (!split) best[1] = best[0];
        std::printf("SCREEN_PICK M=%3d C1_WN=%d C2_WN=%d cfg=%d (cfg_WN=%d cfg_C%d)\n", M, best[0].wn,
                    split ? best[1].wn : 0, cfg, dv::cfg_wn(cfg), dv::cfg_c2(cfg) ? 2 : 1);

        // Tier 2: rotational A B B A.
        auto abba = [&](const char* label, const std::function<void(int)>& a, const std::function<void(int)>& b) {
            block_us(q, kSlots, a);
            block_us(q, kSlots, b);
            std::array<double, kRounds> ta{}, tb{};
            for (int r = 0; r < kRounds; ++r) {
                const double a1 = block_us(q, kSlots, a), b1 = block_us(q, kSlots, b);
                const double b2 = block_us(q, kSlots, b), a2 = block_us(q, kSlots, a);
                ta[size_t(r)] = (a1 + a2) / 2;
                tb[size_t(r)] = (b1 + b2) / 2;
            }
            std::sort(ta.begin(), ta.end());
            std::sort(tb.begin(), tb.end());
            const double au = ta[kRounds / 2], bu = tb[kRounds / 2];
            const double tf = 2.0 * 2.0 * M * double(N) * K * 1e-6;
            std::printf("ABBA M=%3d %-22s base_us=%9.3f v6_us=%9.3f speedup=%7.4fx TFLOPS base=%5.1f v6=%5.1f "
                        "spread_base=%.3f spread_v6=%.3f\n",
                        M, label, au, bu, au / bu, tf / au, tf / bu, ta[kRounds - 1] / ta[0], tb[kRounds - 1] / tb[0]);
            return au / bu;
        };
        char l1[48], l2[48];
        std::snprintf(l1, sizeof(l1), "kernel C1 WN=%d", best[0].wn);
        const double sp1 = abba(l1, v4, v6x(best[0].wn, false));
        double sp2 = sp1;
        if (split) {
            std::snprintf(l2, sizeof(l2), "kernel C2 WN=%d", best[1].wn);
            sp2 = abba(l2, v4, v6x(best[1].wn, true));
        } else {
            std::printf("ABBA M=%3d C2 launches exactly as C1 (one wave): speedup=%7.4fx\n", M, sp1);
        }
        std::printf("C1_VS_C2 M=%3d C1=%7.4fx C2=%7.4fx better=C%d\n", M, sp1, sp2, sp2 > sp1 ? 2 : 1);
        if (cfg) {
            char lc[48];
            std::snprintf(lc, sizeof(lc), "kernel cfg=%d", cfg);
            spk[mi] = abba(lc, v4, v6c);
            sps[mi] = abba("stage pack+GEMM+SwiGLU", st4, st6);
            std::printf("SPEEDUP_M%d=%.4f STAGE_SPEEDUP_M%d=%.4f cfg=%d gate=1.12 %s\n", M, spk[mi], M, sps[mi], cfg,
                        spk[mi] >= 1.12 ? "PASS" : "FAIL");
        } else {
            spk[mi] = std::max(sp1, sp2);
            std::printf("SPEEDUP_M%d=%.4f STAGE_SPEEDUP_M%d=n/a cfg=0 DISABLED (best candidate C%d)\n", M, spk[mi], M,
                        sp2 > sp1 ? 2 : 1);
        }
    }
    std::printf("MIN_COS_V6=%.9f MAX_REL_V6=%.3e MIN_COS_V4=%.9f MIN_COS_V6_VS_V4=%.9f (gate >= 0.99999 std / >= 0.99995 stress)\n",
                min_cos_v6, max_rel_v6, min_cos_v4, min_cos_v6_v4);
    std::printf("SX_EXACT %d/%d FINITE %d/%d TAIL %d/%d IDENTITY %d/%d DETERMINISM %d/%d NEGATIVE %d/%d\n", sx_ok,
                sx_total, nf_ok, nf_total, tail_ok, tail_total, id_ok, id_total, det_ok, det_total, neg_ok, neg_total);
    std::printf("GPU checks=%d failures=0\n", checks);
}
#endif
}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    try {
        cpu_tests();
        if (argc == 2 && std::string(argv[1]) == "--gpu") {
#if defined(TEST_GPU_MODE) && !defined(B70_XE_LPG)
            gpu_tests();
#else
            throw std::runtime_error("GPU support required");
#endif
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Wave-21N Track A FAIL: %s\n", e.what());
        return 1;
    }
    return 0;
}
