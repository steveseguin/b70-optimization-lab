// Wave-2Z/2AA Track B1: 0-ULP SimtXmxQ80Col16 and SimtXmxQ80M8, decoupled from the Muse graph and the other exact launchers.
//   --verify       strict memcmp against SimtXmxQ80<16,1> for every M=1..16, shape, edge case, exact-X allocation and rollback (default)
//   --bench        cold-DRAM ABBA, Wave-2S Fast versus M8 at M=5..8 and versus Col16 at M=9..16
//   --rounds N     ABBA rounds, default 6
//   -DMUSE_2Z_SWEEP replaces --bench with 2x8 / 4x4, BUFS, G and DYN_M variants (kept out of the default kernel image)
// The orchestrator supplies the device/AOT build and Card-0 run. Use the FP flags of build.sh.
#define B70_MUSE_KQ_NO_EXACT 1
#include "../src/models/muse_glimmer_q8p_int8.hpp"

#include <cstdio>

#if defined(B70_XE_LPG) || defined(B70_SHARED_HOST_ONLY)
int main() {
    std::printf("GPU_MUSE_2Z_Q8P_AHEAD SKIPPED (B70_XE_LPG or B70_SHARED_HOST_ONLY)\n");
    return 0;
}
#else

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace kq = b70::muse::kq;
namespace q8 = b70::muse::q8p;
using q8::Hint;

namespace {
constexpr size_t kGuard = 64, kFlushBytes = size_t(128) << 20;
uint64_t checks = 0, failures = 0;
void check(bool ok, const std::string& what) {
    ++checks;
    if (!ok && ++failures <= 60) std::printf("FAIL %s\n", what.c_str());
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
    Buf(sycl::queue& q_, size_t n_) : q(q_), p(sycl::aligned_alloc_device<T>(64, std::max<size_t>(n_, 64), q_)), n(n_) {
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

struct Layout {
    size_t off[4] = {};
    size_t total = 0;
};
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
    size_t bytes(int K) const {
        size_t s = 0;
        for (int n : ns) s += q8::weight_bytes(n, K);
        return s;
    }
    Layout layout(int M, size_t guard = 0) const {
        Layout l;
        for (size_t i = 0; i < ns.size(); ++i) {
            l.off[i] = l.total;
            l.total += size_t(M) * ns[i] + guard;
        }
        l.total += guard;
        return l;
    }
    kq::Args args(const float* x, float* y, int K, int M, size_t guard = 0) const {
        const Layout l = layout(M, guard);
        kq::Mats m{.type = b70::GGML_Q8_0_P};
        for (size_t i = 0; i < ns.size(); ++i) m.add(w[i]->p, y + l.off[i], ns[i]);
        kq::Args a = kq::args(m, K, M);
        a.X = x;
        return a;
    }
};
using Launch = std::function<void(const kq::Args&, int)>;
struct Arm { std::string name; Launch go; };

kq::Args shifted(kq::Args a, int rows) {
    a.X += size_t(rows) * a.K;
    a.M -= rows;
    if (a.n0) a.y0 += size_t(rows) * a.n0;
    if (a.n1) a.y1 += size_t(rows) * a.n1;
    if (a.n2) a.y2 += size_t(rows) * a.n2;
    if (a.n3) a.y3 += size_t(rows) * a.n3;
    return a;
}
// Wave-2S Fast routing (FAST=1, AHEAD=0) launched directly: no environment reads or writes, so the same lambdas serve --verify and the timed ABBA loop.
template <int MR>
void fast_rows(sycl::queue& q, const kq::Args& a, int width) {
    if constexpr (MR > 8 && MR < 16) {
        kq::Args first = a;
        first.M = 8;
        fast_rows<8>(q, first, width);
        fast_rows<MR - 8>(q, shifted(a, 8), width);
    } else if constexpr (MR > 8) {
        q8::submit_cols<q8::SimtXmxQ80Fast<MR, 1, Hint::stream_l2, true>>(q, a, width);
    } else if constexpr (MR > 4) {
        q8::submit_cols<q8::SimtXmxQ80Fast<MR, 2, Hint::stream_l2, false>>(q, a, width);
    } else if constexpr (MR > 2) {
        const q8::WidePick p = q8::wide_pick(width, a.K, MR);
        if (p.R == 2) q8::submit_cols<q8::SimtXmxQ80Fast<MR, 2, Hint::stream_l2, false>>(q, a, width);
        else q8::submit_cols<q8::SimtXmxQ80Fast<MR, 4, Hint::none, false>>(q, a, width);
    } else {
        const q8::WidePick p = q8::wide_pick(width, a.K, MR);
        if (!p.fast) {
            const int R = q8::wide_cols(width, MR);
            if (R == 4) q8::submit_cols<q8::SimtXmxQ80<MR, 4>>(q, a, width);
            else if (R >= 2) q8::submit_cols<q8::SimtXmxQ80<MR, 2>>(q, a, width);
            else q8::submit_cols<q8::SimtXmxQ80<MR, 1>>(q, a, width);
        } else if (p.past_l2) {
            q8::submit_cols<q8::SimtXmxQ80Fast<MR, 4, Hint::stream_l2, false>>(q, a, width);
        } else {
            q8::submit_cols<q8::SimtXmxQ80Fast<MR, 4, Hint::none, false>>(q, a, width);
        }
    }
}
template <int MR>
void ahead_rows(sycl::queue& q, const kq::Args& a, int width) {   // production wide_rows(), including its 8+rest split on rollback
    const bool fast = q8::q8p_simtxmx_fast(), ahead = q8::q8p_simtxmx_ahead(), m8 = q8::q8p_simtxmx_m8();
    if constexpr (MR >= 6 && MR <= 8) {
        if (fast && ahead && m8) return q8::submit_wide_rows<8>(q, a, width, 0, true, true, true);
    }
    if constexpr (MR > 8 && MR < 16) {
        if (fast && ahead) return q8::submit_wide_rows<16>(q, a, width, 0, true, true, m8);
        kq::Args first = a;
        first.M = 8;
        ahead_rows<8>(q, first, width);
        ahead_rows<MR - 8>(q, shifted(a, 8), width);
    } else {
        q8::submit_wide_rows<MR>(q, a, width, 0, fast, ahead, m8);
    }
}
template <int MR>
Launch ahead_launch(sycl::queue& q) {
    return [&q](const kq::Args& a, int width) { ahead_rows<MR>(q, a, width); };
}
template <int MR>
Launch bench_ahead_launch(sycl::queue& q) {   // candidate/production kernels directly, no submit_wide_rows env branch
    return [&q](const kq::Args& a, int width) {
        if constexpr (MR > 8) q8::submit_cols<q8::SimtXmxQ80Col16<16>>(q, a, width);   // DYN_M: a.M rows
        else if constexpr (MR >= 5) q8::submit_cols<q8::SimtXmxQ80M8>(q, a, width);   // M=5 remains a candidate; 6..8 are production
        else fast_rows<MR>(q, a, width);
    };
}
template <int MR>
Launch m8_off_launch(sycl::queue& q) {
    return [&q](const kq::Args& a, int width) { q8::submit_wide_rows<MR>(q, a, width, 0, true, true, false); };
}
template <int MR>
Launch ahead_off_launch(sycl::queue& q) {
    return [&q](const kq::Args& a, int width) { q8::submit_wide_rows<MR>(q, a, width, 0, true, false, true); };
}
template <int MR>
Launch fast_launch(sycl::queue& q) {   // AHEAD=0 comparison: direct SimtXmxQ80Fast (and its 8+rest split)
    return [&q](const kq::Args& a, int width) { fast_rows<MR>(q, a, width); };
}
template <int MR>
Launch old_launch(sycl::queue& q) {   // FAST=0 rollback: force fast=false so no cached/env predicate is consulted
    return [&q](const kq::Args& a, int width) { q8::submit_wide_rows<MR>(q, a, width, 0, false); };
}

std::vector<float> golden(sycl::queue& q, const Weights& w, const float* x, int K) {
    constexpr int M = 16;
    const Layout l = w.layout(M);
    Buf<float> y(q, l.total);
    q.memset(y.p, 0x7e, l.total * sizeof(float)).wait();
    kq::Args a = w.args(x, y.p, K, M);
    q8::submit_cols<q8::SimtXmxQ80<16, 1>>(q, a, w.width());
    q.wait_and_throw();
    std::vector<float> v(l.total);
    q.memcpy(v.data(), y.p, v.size() * sizeof(float)).wait();
    return v;
}
std::vector<float> run(sycl::queue& q, const Launch& go, const Weights& w, const float* x, int K, int M, size_t guard = kGuard) {
    const Layout l = w.layout(M, guard);
    Buf<float> y(q, l.total);
    q.memset(y.p, 0x7e, l.total * sizeof(float)).wait();
    go(w.args(x, y.p, K, M, guard), w.width());
    q.wait_and_throw();
    std::vector<float> v(l.total);
    q.memcpy(v.data(), y.p, v.size() * sizeof(float)).wait();
    return v;
}
size_t nan_seen = 0, inf_seen = 0, sub_seen = 0, zero_seen = 0;
void compare(const std::vector<float>& got, const std::vector<float>& want, const Weights& w, int M, size_t guard, const std::string& what) {
    const Layout gl = w.layout(M, guard), wl = w.layout(16);
    std::vector<uint8_t> sentinel(guard * sizeof(float), 0x7e);
    for (size_t i = 0; i < w.ns.size(); ++i) {
        const size_t bytes = size_t(M) * w.ns[i] * sizeof(float);
        bool same = std::memcmp(got.data() + gl.off[i], want.data() + wl.off[i], bytes) == 0;
        if (!same) {
            const size_t n = bytes / sizeof(float);
            for (size_t j = 0; j < n; ++j) {
                uint32_t g, r;
                std::memcpy(&g, reinterpret_cast<const uint8_t*>(got.data() + gl.off[i]) + j * 4, 4);
                std::memcpy(&r, reinterpret_cast<const uint8_t*>(want.data() + wl.off[i]) + j * 4, 4);
                if (g != r) {
                    char s[160];
                    std::snprintf(s, sizeof s, "%s matrix=%zu flat=%zu want=%08x got=%08x", what.c_str(), i, j, r, g);
                    check(false, s);
                    break;
                }
            }
        } else {
            check(true, what);
        }
        for (size_t m = 0; m < size_t(M); ++m) {
            for (int n = 0; n < w.ns[i]; ++n) {
                const float v = want[wl.off[i] + m * w.ns[i] + n];
                uint32_t bits;
                std::memcpy(&bits, &v, 4);
                nan_seen += std::isnan(v), inf_seen += std::isinf(v), zero_seen += bits == 0x80000000u;
                sub_seen += std::fpclassify(v) == FP_SUBNORMAL;
            }
        }
        if (guard) check(std::memcmp(reinterpret_cast<const uint8_t*>(got.data() + gl.off[i]) + bytes, sentinel.data(), sentinel.size()) == 0,
                         what + " row-M guard matrix=" + std::to_string(i));
    }
    if (guard) {
        const Layout no_guard = w.layout(M);
        check(std::memcmp(reinterpret_cast<const uint8_t*>(got.data()) + no_guard.total * sizeof(float) + (w.ns.size() - 1) * guard * sizeof(float),
                          sentinel.data(), sentinel.size()) == 0,
              what + " M*width guard");
        check(std::memcmp(reinterpret_cast<const uint8_t*>(got.data() + gl.total) - sentinel.size(), sentinel.data(), sentinel.size()) == 0,
              what + " final guard");
    }
}

struct Shape { const char* name; std::vector<int> ns; int K; };
const std::vector<Shape> kShapes = {{"wq", {4096}, 6656}, {"wq+gate", {4096, 4096}, 6656}, {"wo", {6656}, 4096}, {"down", {6656}, 19968},
                                    {"gate_up", {19968}, 6656}};
constexpr int kRows[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
template <class F>
void each_rows(F&& f) {
    [&]<size_t... I>(std::index_sequence<I...>) { (f.template operator()<kRows[I]>(), ...); }(std::make_index_sequence<std::size(kRows)>{});
}
constexpr int kBenchRows[] = {5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
template <class F>
void each_bench_rows(F&& f) {
    [&]<size_t... I>(std::index_sequence<I...>) { (f.template operator()<kBenchRows[I]>(), ...); }(std::make_index_sequence<std::size(kBenchRows)>{});
}

#ifndef MUSE_2Z_SWEEP   // the sweep checks its own arms: keep the kernels of --verify out of its image
bool env_on(const char* name) {
    const char* const v = std::getenv(name);
    return !v || std::strcmp(v, "0") != 0;
}
void env_wiring() {
    // Each predicate is cached. External M8=1/0, AHEAD=0 and FAST=0 runs therefore verify both the environment read and real dispatch.
    const bool fast = q8::q8p_simtxmx_fast(), ahead = q8::q8p_simtxmx_ahead(), m8 = q8::q8p_simtxmx_m8();
    check(fast == env_on("B70_MUSE_Q8P_SIMTXMX_FAST"), "env FAST predicate");
    check(ahead == env_on("B70_MUSE_Q8P_SIMTXMX_AHEAD"), "env AHEAD predicate");
    check(m8 == env_on("B70_MUSE_Q8P_SIMTXMX_M8"), "env M8 predicate");
    const bool single = fast && ahead;
    for (int m = 9; m <= 16; ++m) check(q8::exact_pass_rows(m, 0, 0) == (single || m == 16 ? m : 8), "pass rows M=" + std::to_string(m));
    check(q8::exact_pass_rows(17, 0, 0) == 16, "single pass M=17 first chunk");
    check(q8::exact_pass_rows(12, 1, 0) == 8 && q8::exact_pass_rows(12, 0, 2) == 8, "single pass limited to unforced wide family");
}
void verify(sycl::queue& q) {
    env_wiring();
    std::vector<Shape> shapes = kShapes;
    shapes.push_back({"k256", {528, 16}, 256});
    shapes.push_back({"k512", {528, 16}, 512});
    shapes.push_back({"small", {528, 16}, 1024});
    shapes.push_back({"three", {1024, 4096, 1536}, 2048});
    shapes.push_back({"four", {4096, 512, 256, 4096}, 6656});
    shapes.push_back({"odd_k", {528}, 1280});   // K/256 = 5: odd ring length for the BUFS ring
    shapes.push_back({"k14336", {1024, 512}, 14336});
    for (const Shape& s : shapes) {
        for (int edge = 0; edge < 6; ++edge) {
            const Weights w(q, s.ns, s.K, edge == 5 ? 0 : edge);
            auto hx = activations(size_t(16) * s.K, 11u + uint32_t(edge), edge == 5 ? 0 : edge);
            if (edge == 5) for (size_t i = 0; i < hx.size(); ++i) hx[i] *= i / size_t(s.K) % 2 ? 1e-37f : 1e-39f;
            Buf<float> x16(q, hx.size());
            q.memcpy(x16.p, hx.data(), hx.size() * sizeof(float)).wait_and_throw();
            const auto want = golden(q, w, x16.p, s.K);
            each_rows([&]<int MR>() {
                // Every path sees an exact M*K device allocation, including every rollback and every M=1..8 case.
                Buf<float> xm(q, size_t(MR) * s.K);
                q.memcpy(xm.p, hx.data(), size_t(MR) * s.K * sizeof(float)).wait_and_throw();
                const std::string what = std::string(s.name) + " M=" + std::to_string(MR) + " edge=" + std::to_string(edge);
                compare(run(q, ahead_launch<MR>(q), w, xm.p, s.K, MR), want, w, MR, kGuard, what);
                compare(run(q, fast_launch<MR>(q), w, xm.p, s.K, MR), want, w, MR, kGuard, what + " rollback AHEAD=0/M8=0 Fast");
                compare(run(q, old_launch<MR>(q), w, xm.p, s.K, MR), want, w, MR, kGuard, what + " rollback FAST=0 Q80");
                if constexpr (MR == 8) {
                    compare(run(q, m8_off_launch<8>(q), w, xm.p, s.K, 8), want, w, 8, kGuard, what + " wiring M8=0 -> Fast");
                    compare(run(q, ahead_off_launch<8>(q), w, xm.p, s.K, 8), want, w, 8, kGuard, what + " wiring AHEAD=0 -> Fast");
                }
            });
        }
        // A separate deterministic input includes an all-+0.0f row and an all--0.0f row on exact-X allocations for every M.
        const Weights w(q, s.ns, s.K, 4);
        auto hx = activations(size_t(16) * s.K, 91, 4);
        for (int k = 0; k < s.K; ++k) hx[size_t(2) * s.K + k] = 0.0f, hx[size_t(3) * s.K + k] = -0.0f;
        Buf<float> x16(q, hx.size());
        q.memcpy(x16.p, hx.data(), hx.size() * sizeof(float)).wait_and_throw();
        const auto want = golden(q, w, x16.p, s.K);
        each_rows([&]<int MR>() {
            Buf<float> xm(q, size_t(MR) * s.K);
            q.memcpy(xm.p, hx.data(), size_t(MR) * s.K * sizeof(float)).wait_and_throw();
            const std::string tag = std::string(s.name) + " deterministic +-0 rows exact-X M=" + std::to_string(MR);
            compare(run(q, ahead_launch<MR>(q), w, xm.p, s.K, MR), want, w, MR, kGuard, tag);
            compare(run(q, fast_launch<MR>(q), w, xm.p, s.K, MR), want, w, MR, kGuard, tag + " AHEAD=0/M8=0 Fast");
            compare(run(q, old_launch<MR>(q), w, xm.p, s.K, MR), want, w, MR, kGuard, tag + " FAST=0 Q80");
        });
        std::printf("VERIFY %-8s done\n", s.name);
        std::fflush(stdout);
    }
}
#endif

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return (v[v.size() / 2] + v[(v.size() - 1) / 2]) / 2;
}
std::vector<double> abba(sycl::queue& q, const std::vector<Arm>& as, const kq::Args& a, int width, uint8_t* flush, int rounds) {
    std::vector<std::vector<double>> t(as.size());
    const auto timed = [&](size_t i) {
        q.memset(flush, int(i) + 1, kFlushBytes).wait_and_throw();
        const auto t0 = std::chrono::steady_clock::now();
        as[i].go(a, width);
        q.wait_and_throw();
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
        check(us > 0.0 && std::isfinite(us), "positive finite ABBA sample for " + as[i].name);
        t[i].push_back(us);
    };
    for (int r = 0; r < rounds; ++r) {
        for (size_t i = 0; i < as.size(); ++i) timed(i);
        for (size_t i = as.size(); i-- > 0;) timed(i);
    }
    std::vector<double> m;
    for (auto& v : t) m.push_back(median(v));
    return m;
}

#ifdef MUSE_2Z_SWEEP
template <class Kr>
Arm arm(sycl::queue& q, const char* name) {
    return {name, [&q](const kq::Args& a, int width) { q8::submit_cols<Kr>(q, a, width); }};
}
template <int MR>
void sweep_row(sycl::queue& q, const Shape& s, const Weights& w, const std::vector<float>& hx, const std::vector<float>& want, const float* x16,
               uint8_t* flush, int rounds) {
    constexpr Hint N = Hint::none;
    std::vector<Arm> as = {{"Fast", fast_launch<MR>(q)},
                           arm<q8::SimtXmxQ80M8>(q, "2x8"),
                           arm<q8::SimtXmxQ80Col16R4<8, 128, 2, 8, N, 2, true, true>>(q, "2x8-B2"),
                           arm<q8::SimtXmxQ80Col16R4<8, 64, 3, 8, N, 2, true, true>>(q, "2x8-g64"),
                           arm<q8::SimtXmxQ80Col16R4<4, 128, 3, 8, N, 4, true, true>>(q, "4x4"),
                           arm<q8::SimtXmxQ80Col16R4<4, 128, 2, 8, N, 4, true, true>>(q, "4x4-B2"),
                           arm<q8::SimtXmxQ80Col16R4<4, 64, 3, 8, N, 4, true, true>>(q, "4x4-g64")};
    if constexpr (MR == 8) {
        as.push_back(arm<q8::SimtXmxQ80Col16R4<8, 128, 3, 8, N, 2, true, false>>(q, "2x8-MR8"));
        as.push_back(arm<q8::SimtXmxQ80Col16R4<4, 128, 3, 8, N, 4, true, false>>(q, "4x4-MR8"));
    }
    Buf<float> xm(q, size_t(MR) * s.K);
    q.memcpy(xm.p, hx.data(), size_t(MR) * s.K * sizeof(float)).wait();
    for (const auto& v : as) compare(run(q, v.go, w, xm.p, s.K, MR), want, w, MR, kGuard, std::string("SWEEP ") + s.name + " " + v.name);
    Buf<float> y(q, w.layout(MR).total);
    const auto t = abba(q, as, w.args(x16, y.p, s.K, MR), w.width(), flush, rounds);
    std::printf("SWEEP %-8s M=%2d", s.name, MR);
    for (size_t i = 0; i < as.size(); ++i) std::printf(" | %s %.1f x%.3f", as[i].name.c_str(), t[i], t[0] / t[i]);
    std::printf("\n");
    std::fflush(stdout);
}
void bench(sycl::queue& q, uint8_t* flush, int rounds) {
    for (size_t si = 0; si < 4; ++si) {
        const Shape& s = kShapes[si];
        const Weights w(q, s.ns, s.K, 0);
        const auto hx = activations(size_t(16) * s.K, 5, 0);
        Buf<float> x(q, hx.size());
        q.memcpy(x.p, hx.data(), hx.size() * sizeof(float)).wait();
        const auto want = golden(q, w, x.p, s.K);
        const auto row = [&]<int MR>() { sweep_row<MR>(q, s, w, hx, want, x.p, flush, rounds); };
        row.template operator()<5>();
        row.template operator()<6>();
        row.template operator()<7>();
        row.template operator()<8>();
    }
}
#else
void bench(sycl::queue& q, uint8_t* flush, int rounds) {
    for (size_t si = 0; si < 4; ++si) {
        const Shape& s = kShapes[si];
        const Weights w(q, s.ns, s.K, 0);
        const auto hx = activations(size_t(16) * s.K, 5, 0);
        Buf<float> x(q, hx.size());
        q.memcpy(x.p, hx.data(), hx.size() * sizeof(float)).wait();
        each_bench_rows([&]<int MR>() {
            const Layout l = w.layout(MR);
            Buf<float> y(q, l.total);
            const kq::Args a = w.args(x.p, y.p, s.K, MR);
            const std::vector<Arm> as = {{"Fast", fast_launch<MR>(q)}, {MR <= 8 ? "M8" : "Col16", bench_ahead_launch<MR>(q)}};
            const auto t = abba(q, as, a, w.width(), flush, rounds);
            check(t[0] > 0.0 && std::isfinite(t[0]) && t[1] > 0.0 && std::isfinite(t[1]), "positive finite ABBA medians");
            const double gb = double(w.bytes(s.K)) / 1000.0;
            std::printf("ABBA %-8s M=%2d Fast%s %8.1f us %7.1f GB/s -> %-5s %8.1f us %7.1f GB/s  x%.3f\n",
                        s.name, MR, MR >= 9 && MR < 16 ? "(8+rest)" : "", t[0], gb / t[0], as[1].name.c_str(), t[1], gb / t[1], t[0] / t[1]);
            std::fflush(stdout);
        });
    }
}
#endif
}  // namespace

int main(int argc, char** argv) {
    bool do_verify = false, do_bench = false;
    int rounds = 6;
    try {
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--verify") do_verify = true;
            else if (arg == "--bench") do_bench = true;
            else if (arg == "--rounds" && i + 1 < argc) rounds = std::stoi(argv[++i]);
            else throw std::runtime_error("usage: [--verify] [--bench] [--rounds N]");
        }
        if (!do_verify && !do_bench) do_verify = true;
        if (rounds < 1 || rounds > 100) throw std::runtime_error("--rounds must be in [1,100]");
        sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order{});
        std::printf("DEVICE %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
        Buf<uint8_t> flush(q, kFlushBytes);
#ifndef MUSE_2Z_SWEEP
        if (do_verify) {
            verify(q);
            std::printf("0-ULP phase: checks=%llu failures=%llu, NaN=%zu Inf=%zu subnormal=%zu -0.0f=%zu\n",
                        (unsigned long long)checks, (unsigned long long)failures, nan_seen, inf_seen, sub_seen, zero_seen);
            std::printf("GPU_MUSE_2Z_Q8P_AHEAD %s checks=%llu failures=%llu\n", failures ? "FAIL" : "PASS",
                        (unsigned long long)checks, (unsigned long long)failures);
        }
#else
        if (!do_bench) throw std::runtime_error("MUSE_2Z_SWEEP requires --bench (no standalone verify path)");
#endif
        if (do_bench) {
            bench(q, flush.p, rounds);
            std::printf("GPU_MUSE_2Z_Q8P_AHEAD_BENCH DONE\n");
        }
    } catch (const std::exception& e) {
        ++failures;
        std::printf("FAIL exception: %s\n", e.what());
        std::printf("GPU_MUSE_2Z_Q8P_AHEAD FAIL checks=%llu failures=%llu\n", (unsigned long long)checks, (unsigned long long)failures);
    }
    return failures ? 1 : 0;
}
#endif
