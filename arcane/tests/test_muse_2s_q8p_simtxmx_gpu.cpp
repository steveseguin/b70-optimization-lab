// Wave-2S: SimtXmxQ80Fast against SimtXmxQ80 (the bits of GemvMRKernel<GGML_Q8_0>) on the Q8_0_P matrices of Muse, bit for bit and in time.
//
// Decoupled: B70_MUSE_KQ_NO_EXACT leaves out the other exact kernels and launch_gemm. Use the FP flags of build.sh.
//   (default)          submit_wide_rows() with fast on and off, M = 1 .. 8 and 16: 0-ULP with NaN, Inf, -0.0f and subnormals, then cold-DRAM ABBA
//   -DMUSE_2S_SWEEP    cold-DRAM ABBA of every configuration, each with a strict bit check on normal and on NaN / Inf inputs
// CLI: --rounds N (default 8)
#define B70_MUSE_KQ_NO_EXACT 1
#include "../src/models/muse_glimmer_q8p_int8.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace kq = b70::muse::kq;
namespace q8 = b70::muse::q8p;
using q8::Hint;

namespace {
int checks = 0, failures = 0;
void check(bool ok, const std::string& what) {
    ++checks;
    if (!ok && ++failures <= 40) std::printf("FAIL %s\n", what.c_str());
}
uint32_t mix(uint32_t v) {
    v = (v ^ (v >> 16)) * 0x7feb352du;
    v = (v ^ (v >> 15)) * 0x846ca68bu;
    return v ^ (v >> 16);
}
template <class T>
struct Buf {
    sycl::queue& q;
    T* p;
    size_t n;
    Buf(sycl::queue& q_, size_t n_) : q(q_), p(sycl::aligned_alloc_device<T>(64, n_, q_)), n(n_) {
        if (!p) throw std::runtime_error("device allocation failed");
    }
    Buf(const Buf&) = delete;
    ~Buf() { q.wait(); sycl::free(p, q); }
};

uint16_t scale_bits(uint32_t s, int edge) {
    const uint16_t sign = (s & 4u) ? 0x8000u : 0u;
    if (edge == 1) return (s & 8u) ? sign : uint16_t(0x8e00u + (s >> 8 & 0x3ffu));
    if (edge == 2) return uint16_t(sign + 1u + (s >> 8 & 3u));
    if (edge == 3) return uint16_t(sign + 0x7bffu - (s >> 8 & 3u));
    if (edge == 4 && s % 89u == 0) return uint16_t(sign + 0x7c00u);
    if (edge == 4 && s % 97u == 0) return 0x7e00u;
    return uint16_t(sign + 0x0e00u + (s >> 8) % 0x0c00u);
}
// Planar Q8_0: codes, among them -128, then the FP16 scales.
std::vector<uint8_t> planar(int N, int K, uint32_t seed, int edge) {
    std::vector<uint8_t> v(q8::weight_bytes(N, K));
    const size_t codes = size_t(N) * K;
    std::vector<std::thread> pool;
    for (size_t th = 0; th < 8; ++th) pool.emplace_back([&, th] {
        for (size_t i = codes / 8 * th; i < codes / 8 * (th + 1); i += 4) {
            const uint32_t h = mix(seed * 0x9e3779b9u + uint32_t(i));
            std::memcpy(v.data() + i, &h, 4);
        }
    });
    for (auto& t : pool) t.join();
    for (size_t b = 0; b < codes / 32; ++b) {
        const uint16_t d = scale_bits(mix(seed ^ uint32_t(b) * 0x85ebca6bu), edge);
        std::memcpy(v.data() + codes + b * 2, &d, 2);
        if (b % 8 == 0) v[b * 32] = 0x80;
    }
    return v;
}
std::vector<float> activations(size_t n, uint32_t seed, int edge) {
    std::mt19937 g(seed);
    std::normal_distribution<float> d;
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) {
        float x = d(g);
        const uint32_t h = g() % 64u;
        if (h == 0) x = -0.0f;
        else if (edge && h == 1) x = 0.0f;
        else if (edge && h == 2) x = 1e-40f;
        else if (edge && h == 3) x = -1e-42f;
        else if (edge && h == 4) x *= 1e30f;
        else if (edge && h == 5) x *= 1e-30f;
        else if (edge == 4 && i % 1009 == 7) x = std::numeric_limits<float>::infinity();
        else if (edge == 4 && i % 2017 == 9) x = std::numeric_limits<float>::quiet_NaN();
        v[i] = x;
    }
    return v;
}

struct Weights {
    std::vector<std::unique_ptr<Buf<uint8_t>>> w;
    std::vector<int> ns;
    Weights(sycl::queue& q, std::vector<int> n, int K, int edge) : ns(std::move(n)) {
        for (size_t i = 0; i < ns.size(); ++i) {
            const auto v = planar(ns[i], K, 77u + uint32_t(i), edge);
            w.push_back(std::make_unique<Buf<uint8_t>>(q, v.size()));
            q.memcpy(w.back()->p, v.data(), v.size()).wait();
        }
    }
    int width() const { int s = 0; for (int n : ns) s += n; return s; }
    kq::Args args(const float* x, float* y, int K, int M) const {
        kq::Mats m{.type = b70::GGML_Q8_0_P};
        size_t at = 0;
        for (size_t i = 0; i < ns.size(); ++i) m.add(w[i]->p, y + at, ns[i]), at += size_t(M) * ns[i];
        kq::Args a = kq::args(m, K, M);
        a.X = x;
        return a;
    }
};
using Launch = std::function<void(const kq::Args&, int)>;
struct Arm { std::string name; Launch go; };

std::vector<float> run(sycl::queue& q, const Launch& go, const Weights& w, const float* x, int K, int M) {
    const size_t n = size_t(M) * w.width(), guard = 256;
    Buf<float> y(q, n + guard);
    q.memset(y.p, 0x7e, (n + guard) * 4).wait();
    go(w.args(x, y.p, K, M), w.width());
    q.wait_and_throw();
    std::vector<float> v(n + guard);
    q.memcpy(v.data(), y.p, v.size() * 4).wait();
    return v;
}
size_t nan_seen = 0, inf_seen = 0, sub_seen = 0, zero_seen = 0;   // among the golden results
void compare(const std::vector<float>& got, const std::vector<float>& want, const std::string& what) {
    size_t diff = 0, nan = 0;
    uint32_t g0 = 0, w0 = 0;
    for (size_t i = 0; i < want.size(); ++i) {
        uint32_t g, w;
        std::memcpy(&g, &got[i], 4), std::memcpy(&w, &want[i], 4);
        nan_seen += std::isnan(want[i]), inf_seen += std::isinf(want[i]), zero_seen += w == 0x80000000u;
        sub_seen += std::fpclassify(want[i]) == FP_SUBNORMAL;
        if (g == w) continue;
        if (!diff++) g0 = g, w0 = w;
        nan += std::isnan(got[i]) && std::isnan(want[i]);
    }
    char s[128] = "";
    if (diff) std::snprintf(s, sizeof s, ": %zu differ, %zu of them NaN in both, first want %08x got %08x", diff, nan, w0, g0);
    check(diff == 0 && std::memcmp(got.data(), want.data(), want.size() * 4) == 0, what + s);
}
struct Shape { const char* name; std::vector<int> ns; int K; };
// N <= 512 goes to SimtQ80PKpar, which this wave leaves alone.
const std::vector<Shape> kShapes = {{"wq", {4096}, 6656}, {"wq+gate", {4096, 4096}, 6656}, {"wo", {6656}, 4096}, {"down", {6656}, 19968}, {"gate_up", {19968}, 6656}};
constexpr int kRows[] = {1, 2, 3, 4, 5, 6, 7, 8, 16};
template <class F>
void each_rows(F&& f) {
    [&]<size_t... I>(std::index_sequence<I...>) { (f.template operator()<kRows[I]>(), ...); }(std::make_index_sequence<std::size(kRows)>{});
}
double median(std::vector<double> v) { std::sort(v.begin(), v.end()); return (v[v.size() / 2] + v[(v.size() - 1) / 2]) / 2; }
std::vector<double> abba(sycl::queue& q, const std::vector<Arm>& as, const Weights& w, const float* x, float* y, int K, int M, uint8_t* flush, int rounds) {
    std::vector<std::vector<double>> t(as.size());
    const kq::Args a = w.args(x, y, K, M);
    const auto timed = [&](size_t i) {
        q.memset(flush, int(i) + 1, size_t(128) << 20).wait();
        const auto t0 = std::chrono::steady_clock::now();
        as[i].go(a, w.width());
        q.wait();
        t[i].push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
    };
    for (int r = 0; r < rounds; ++r) {   // A B C .. C B A
        for (size_t i = 0; i < as.size(); ++i) timed(i);
        for (size_t i = as.size(); i-- > 0;) timed(i);
    }
    std::vector<double> m;
    for (auto& v : t) m.push_back(median(v));
    return m;
}

#ifdef MUSE_2S_SWEEP
template <int MR, int R> Arm old_arm(sycl::queue& q) {
    return {"old" + std::to_string(R), [&q](const kq::Args& a, int width) { q8::submit_cols<q8::SimtXmxQ80<MR, R>>(q, a, width); }};
}
template <int MR, int R, Hint H, bool X> Arm arm(sycl::queue& q) {
    return {"R" + std::to_string(R) + (H == Hint::none ? "" : "+P") + (X ? "+X" : ""),
            [&q](const kq::Args& a, int width) { q8::submit_cols<q8::SimtXmxQ80Fast<MR, R, H, X>>(q, a, width); }};
}
// The first arm is what wide_cols() picks.
template <int MR> std::vector<Arm> arms(sycl::queue& q, int width) {
    constexpr Hint N = Hint::none, P = Hint::stream_l2;
    std::vector<Arm> v;
    const int R0 = q8::wide_cols(width, MR);
    if constexpr (MR <= 4) if (R0 == 4) v.push_back(old_arm<MR, 4>(q));
    if constexpr (MR <= 4) if (R0 == 1) v.push_back(old_arm<MR, 1>(q));
    if (R0 == 2) v.push_back(old_arm<MR, 2>(q));
    v.push_back(arm<MR, 1, N, true>(q));
    v.push_back(arm<MR, 1, P, true>(q));
    v.push_back(arm<MR, 2, N, true>(q));
    v.push_back(arm<MR, 2, N, false>(q));
    v.push_back(arm<MR, 2, P, false>(q));
    if constexpr (MR <= 4) v.push_back(arm<MR, 4, N, false>(q)), v.push_back(arm<MR, 4, P, false>(q));
    return v;
}
constexpr int kSweepRows[] = {
#ifdef MUSE_2S_ROWS
    MUSE_2S_ROWS
#else
    1, 4, 8, 16
#endif
};
void sweep(sycl::queue& q, uint8_t* flush, int rounds) {
    for (const Shape& s : kShapes) {
        if (s.ns[0] == 19968) continue;
        const Weights w(q, s.ns, s.K, 0), we(q, s.ns, s.K, 4);
        const auto hx = activations(size_t(16) * s.K, 5, 0), he = activations(size_t(16) * s.K, 15, 4);
        Buf<float> x(q, hx.size()), xe(q, he.size()), y(q, size_t(16) * w.width());
        q.memcpy(x.p, hx.data(), hx.size() * 4).wait();
        q.memcpy(xe.p, he.data(), he.size() * 4).wait();
        [&]<size_t... I>(std::index_sequence<I...>) {
            ([&] {
                constexpr int MR = kSweepRows[I];
                const auto as = arms<MR>(q, w.width());
                const auto want = run(q, as[0].go, w, x.p, s.K, MR), wante = run(q, as[0].go, we, xe.p, s.K, MR);
                for (size_t i = 1; i < as.size(); ++i) {
                    const std::string what = std::string(s.name) + " M=" + std::to_string(MR) + " " + as[i].name;
                    compare(run(q, as[i].go, w, x.p, s.K, MR), want, what);
                    compare(run(q, as[i].go, we, xe.p, s.K, MR), wante, what + " NaN/Inf");
                }
                const auto t = abba(q, as, w, x.p, y.p, s.K, MR, flush, rounds);
                std::printf("SWEEP %-8s M=%2d base %s %7.1f us |", s.name, MR, as[0].name.c_str(), t[0]);
                for (size_t i = 1; i < as.size(); ++i) std::printf(" %s x%.3f", as[i].name.c_str(), t[0] / t[i]);
                std::printf("\n");
                std::fflush(stdout);
            }(), ...);
        }(std::make_index_sequence<std::size(kSweepRows)>{});
    }
}
#else
// submit_wide_rows() as Wave-2R wide_rows() calls it with B70_MUSE_Q8P_SIMTXMX_FAST=0 and 1, with AHEAD explicitly false:
// Wave-2Z defaults AHEAD=1, which would otherwise run SimtXmxQ80Col16 for the MR=16 "fast" arm instead of SimtXmxQ80Fast.
template <int MR> Launch routed(sycl::queue& q, bool fast) {
    return [&q, fast](const kq::Args& a, int width) { q8::submit_wide_rows<MR>(q, a, width, 0, fast, false); };
}
void verify(sycl::queue& q) {
    std::vector<Shape> shapes = kShapes;
    shapes.push_back({"small", {528, 16}, 1024});
    shapes.push_back({"three", {1024, 4096, 1536}, 2048});
    shapes.push_back({"four", {4096, 512, 256, 4096}, 6656});
    for (const Shape& s : shapes) {
        for (int edge = 0; edge < 6; ++edge) {   // 5: activations so small that products, sums and results are subnormal
            const Weights w(q, s.ns, s.K, edge == 5 ? 0 : edge);
            auto hx = activations(size_t(16) * s.K, 11u + uint32_t(edge), edge == 5 ? 0 : edge);
            if (edge == 5) for (size_t i = 0; i < hx.size(); ++i) hx[i] *= i / size_t(s.K) % 2 ? 1e-37f : 1e-39f;
            Buf<float> x(q, hx.size());
            q.memcpy(x.p, hx.data(), hx.size() * 4).wait();
            each_rows([&]<int MR>() {
                compare(run(q, routed<MR>(q, true), w, x.p, s.K, MR), run(q, routed<MR>(q, false), w, x.p, s.K, MR),
                        std::string(s.name) + " M=" + std::to_string(MR) + " edge=" + std::to_string(edge));
            });
        }
    }
}
void bench(sycl::queue& q, uint8_t* flush, int rounds) {
    for (const Shape& s : kShapes) {
        const Weights w(q, s.ns, s.K, 0);
        const auto hx = activations(size_t(16) * s.K, 5, 0);
        Buf<float> x(q, hx.size()), y(q, size_t(16) * w.width());
        q.memcpy(x.p, hx.data(), hx.size() * 4).wait();
        each_rows([&]<int MR>() {
            const auto t = abba(q, {{"", routed<MR>(q, false)}, {"", routed<MR>(q, true)}}, w, x.p, y.p, s.K, MR, flush, rounds);
            const auto p = q8::wide_pick(w.width(), s.K, MR);
            std::printf("ABBA %-8s M=%2d  R%d %7.1f us -> %s%d%s%s %7.1f us  x%.3f\n", s.name, MR, q8::wide_cols(w.width(), MR), t[0], p.fast ? "fast R" : "R", p.R,
                        p.past_l2 ? "+P" : "", p.x2d ? "+X" : "", t[1], t[0] / t[1]);
        });
        std::fflush(stdout);
    }
}
#endif
}  // namespace

int main(int argc, char** argv) {
    // q8p_simtxmx_ahead() is a static const bool cached on first call: pin AHEAD=0 before any device or q8p call so
    // both the verification and the bench baseline test Wave-2S Fast (and Wave-2R SimtXmxQ80) deterministically.
    ::setenv("B70_MUSE_Q8P_SIMTXMX_AHEAD", "0", 1);
    int rounds = 8;
    for (int i = 1; i + 1 < argc; ++i)
        if (std::string(argv[i]) == "--rounds") rounds = std::max(1, std::atoi(argv[i + 1]));
    check(!q8::q8p_simtxmx_ahead(), "B70_MUSE_Q8P_SIMTXMX_AHEAD=0 pinned before cached predicate");
    sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order());
    Buf<uint8_t> flush(q, size_t(128) << 20);
#ifdef MUSE_2S_SWEEP
    sweep(q, flush.p, rounds);
#else
    verify(q);
    std::printf("0-ULP phase: checks=%d failures=%d, results with NaN %zu, Inf %zu, subnormal %zu, -0.0f %zu\n", checks, failures, nan_seen, inf_seen, sub_seen, zero_seen);
    std::fflush(stdout);
    bench(q, flush.p, rounds);
#endif
    std::printf("GPU_MUSE_2S %s checks=%d failures=%d\n", failures ? "FAIL" : "PASS", checks, failures);
    return failures != 0;
}
