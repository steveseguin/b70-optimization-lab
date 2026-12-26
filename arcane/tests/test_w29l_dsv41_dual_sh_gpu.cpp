// Wave-29L (Card 4): Q8_0_P sh_gate + sh_up + SwiGLU in one launch (dsv41_q8p_int8::try_dual_sh) and the vectorized FP16 SwiGLU
// (try_swiglu_f16) against the separate launches of the graph.
// Modes: gate (output and guard rows bit for bit, NaN / Inf / clamp / outlier rows, declined calls, relL2 of Q8_0_P against FP64)
//      | abba (cold DRAM, quantization included).
//   ONEAPI_DEVICE_SELECTOR=level_zero:4 ./a.out gate
#if defined(B70_SHARED_HOST_ONLY) || defined(B70_XE_LPG)
#include <cstdio>
int main() { std::puts("SKIPPED: needs an Xe2 SYCL GPU build"); return 0; }
#else
#include "deepseek41_q6k5k_int8_fast.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <new>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
namespace i8 = b70::dsv41_q8p_int8;
namespace q5 = b70::dsv41_q6k5k_int8;
using hf = sycl::half;
namespace {
constexpr int E = i8::kEmbd, FF = i8::kFf, L = 6, MX = 512;
constexpr float kLimit = 100.0f;
// Verbatim dsv41_fast::SwiGluClampF16Kernel and dsv41_prefill_fast::PackF16SumKernel<true> (their header does not build AOT here).
struct RefSwiGlu {
    const float *gate, *up;
    sycl::half* dst;
    size_t count;
    float limit;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>, sycl::ext::oneapi::experimental::sub_group_size<16>};
    }
    void operator()(sycl::nd_item<1> it) const {
        const size_t i = it.get_global_linear_id();
        if (i >= count) return;
        const float g = sycl::fmin(gate[i], limit);
        const float u = sycl::fmax(-limit, sycl::fmin(up[i], limit));
        const sycl::vec<float, 1> val(sycl::clamp((g / (1.0f + sycl::exp(-g))) * u, -65504.0f, 65504.0f));
        dst[i] = val.convert<sycl::half, sycl::rounding_mode::rte>()[0];
    }
};
struct RefSwiGluSum {
    const float *a, *b;
    sycl::half* y;
    float* sx;
    size_t blocks;
    float limit;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>, sycl::ext::oneapi::experimental::sub_group_size<16>};
    }
    float value(size_t i) const {
        const float g = sycl::fmin(a[i], limit);
        const float u = sycl::fmax(-limit, sycl::fmin(b[i], limit));
        return (g / (1.0f + sycl::exp(-g))) * u;
    }
    void operator()(sycl::nd_item<1> it) const {
        const size_t blk = it.get_global_linear_id() / 16;
        if (blk >= blocks) return;
        const auto sg = it.get_sub_group();
        const size_t l = sg.get_local_linear_id(), i = blk * 32 + l;
        const float lo = value(i), hi = value(i + 16);
        y[i] = sycl::vec<float, 1>(sycl::clamp(lo, -65504.0f, 65504.0f)).convert<sycl::half, sycl::rounding_mode::rte>()[0];
        y[i + 16] = sycl::vec<float, 1>(sycl::clamp(hi, -65504.0f, 65504.0f)).convert<sycl::half, sycl::rounding_mode::rte>()[0];
        float v = lo + hi;
        #pragma unroll
        for (int d = 1; d < 16; d *= 2) v = v + sycl::shift_group_left(sg, v, d);
        if (l == 0) sx[blk] = v;
    }
};
uint32_t mix(uint32_t x) { x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; return x ^ (x >> 16); }
float gauss(uint32_t i, uint32_t sd) {
    const uint32_t r = mix(i * 0x9E3779B9u ^ sd), t = mix(r + 77);
    return ((float(r & 0xffff) + float(r >> 16) + float(t & 0xffff) + float(t >> 16)) / 65536.f - 2.f) * 1.732f;
}
struct Rig {
    sycl::queue& q;
    std::vector<void*> v;
    std::vector<uint8_t*> w[2][2];   // [Q8_0_P, Q5_K][gate, up][layer]
    float *x, *g, *u, *sx;
    hf* y;
    void* scratch;
    uint32_t *ev, *sink;
    static constexpr size_t EV = (96u << 20) / 4;
    template <class T> T* get(size_t n) {
        T* p = sycl::aligned_alloc_device<T>(64, n, q);
        if (!p) throw std::bad_alloc();
        v.push_back(p);
        return p;
    }
    explicit Rig(sycl::queue& queue) : q(queue) {
        for (int p = 0; p < 2; ++p)
            for (int l = 0; l < L; ++l) {
                const uint32_t seed = uint32_t(100 + l * 2 + p);
                auto* a = get<uint8_t>(size_t(FF) * E / 32 * 34);
                q.parallel_for(sycl::range<1>(size_t(FF) * E), [=](sycl::id<1> i) { a[i] = uint8_t(int8_t(sycl::clamp(gauss(uint32_t(i), seed) * 40.f, -128.f, 127.f))); });
                auto* d = reinterpret_cast<hf*>(a + size_t(FF) * E);
                q.parallel_for(sycl::range<1>(size_t(FF) * E / 32), [=](sycl::id<1> i) { d[i] = hf(5e-4f * (1.2f + .5f * gauss(uint32_t(i), seed + 9))); });
                w[0][p].push_back(a);
                const size_t n = q5::weight_bytes<q5::Q5>(FF, E) / 4;
                auto* t = get<uint32_t>(n);
                q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) {   // header words 0..15: FP16 d and dmin, the rest codes
                    const uint32_t m = mix(uint32_t(i) + seed * 7919u);
                    if (i % q5::Q5::WORDS < 16) {
                        const uint16_t s = sycl::bit_cast<uint16_t>(hf(3e-5f * (1.f + float(m & 255) / 256.f)));
                        const uint16_t z = sycl::bit_cast<uint16_t>(hf(4.5e-4f * (1.f + float((m >> 8) & 255) / 256.f)));
                        t[i] = s | uint32_t(z) << 16;
                    } else t[i] = m;
                });
                w[1][p].push_back(reinterpret_cast<uint8_t*>(t));
            }
        x = get<float>(size_t(MX) * E); g = get<float>(size_t(MX) * FF); u = get<float>(size_t(MX) * FF);
        y = get<hf>(size_t(MX + 8) * FF); sx = get<float>(size_t(MX + 8) * FF / 32); scratch = get<uint8_t>(i8::rows_bytes(MX, E));
        ev = get<uint32_t>(EV); sink = get<uint32_t>(16);
        q.memset(ev, 0, EV * 4);
        input(0);
    }
    ~Rig() { q.wait(); for (void* p : v) sycl::free(p, q); }
    // 0: normal, every 7th row larger; 1: also NaN, +-Inf, zero and tiny rows, 40x outliers and rows that reach the clamp.
    void input(int special) {
        auto* xx = x;
        q.parallel_for(sycl::range<1>(size_t(MX) * E), [=](sycl::id<1> i) {
            const int m = int(i / E), k = int(i % E), c = m % 17;
            float z = gauss(uint32_t(i), 5) * (m % 7 == 3 ? 4.f : 1.f);
            if (special) {
                if (c == 1 && k == 77) z = sycl::bit_cast<float>(0x7fc00000u);
                if (c == 3 && k == 5000) z = INFINITY;
                if (c == 5 && k == 31) z = -INFINITY;
                if (c == 7) z = 0.f;
                if (c == 9) z *= 1e-33f;
                if (c == 11 && k % 640 == 9) z *= 40.f;
                if (c == 13) z *= 300.f;
                if (c == 15) z *= 3e4f;
            }
            xx[i] = z;
        });
        q.wait();
    }
    // The separate launches of the graph: quantization, gate and up, SwiGLU.
    void old(int f, int l, int M, bool vec, float* sums = nullptr, float limit = kLimit) {
        const uint8_t *a = w[f][0][size_t(l)], *b = w[f][1][size_t(l)];
        const bool ok = f ? q5::try_shexp_gate_up(q, a, b, x, scratch, g, u, M) : i8::try_shexp_gate_up(q, a, b, x, scratch, g, u, M);
        if (!ok) throw std::runtime_error("reference declined");
        const size_t n = size_t(M) * FF;
        if (vec) q.parallel_for(sycl::nd_range<1>(n / 256, 1), i8::SwiGluF16Kernel{{}, g, u, y, sums, limit, 0u});   // also below its gate
        else if (sums) q.parallel_for(sycl::nd_range<1>((n / 32 + 15) / 16 * 256, 256), RefSwiGluSum{g, u, y, sums, n / 32, limit});
        else q.parallel_for(sycl::nd_range<1>((n + 255) / 256 * 256, 256), RefSwiGlu{g, u, y, n, limit});
    }
    std::vector<uint16_t> out(int M) {
        std::vector<uint16_t> h(size_t(M) * FF);
        q.memcpy(h.data(), y, h.size() * 2).wait();
        return h;
    }
    static double rel(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) {
        double e = 0, n = 0;
        for (size_t i = 0; i < a.size(); ++i) {
            const double p = float(sycl::bit_cast<hf>(a[i])), r = float(sycl::bit_cast<hf>(b[i]));
            e += (p - r) * (p - r); n += r * r;
        }
        return std::sqrt(e / n);
    }
    // Cold DRAM: a read-only sweep evicts the caches; L layers of weights per sample. Medians in us per layer.
    template <class F> double once(F&& f) {
        auto *e = ev, *s = sink;
        q.parallel_for(sycl::range<1>(4096), [=](sycl::id<1> i) { uint32_t t = 0; for (size_t j = i[0]; j < EV / 16; j += 4096) t += e[j * 16]; if (t == 0x12345678u) *s = t; }).wait();
        const auto t0 = std::chrono::steady_clock::now();
        for (int l = 0; l < L; ++l) f(l);
        q.wait_and_throw();
        return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / L;
    }
    template <class A, class B> std::pair<double, double> abba(A&& a, B&& b, int n) {
        std::vector<double> ta, tb;
        for (int k = 0; k < 2; ++k) once(a), once(b);
        for (int k = 0; k < n; ++k) { ta.push_back(once(a)); tb.push_back(once(b)); tb.push_back(once(b)); ta.push_back(once(a)); }
        const auto med = [](std::vector<double>& t) { std::sort(t.begin(), t.end()); return (t[t.size() / 2] + t[(t.size() - 1) / 2]) / 2; };
        return {med(ta), med(tb)};
    }
};
void must_run(bool ok) { if (!ok) throw std::runtime_error("a launch declined"); }
} // namespace

// SwiGLU of the FP64 products of the unrounded activations.
std::vector<double> exact(Rig& r, int M) {
    auto* y = r.get<double>(size_t(M) * FF);
    const uint8_t* wp[2] = {r.w[0][0][0], r.w[0][1][0]};
    const float* x = r.x;
    r.q.parallel_for(sycl::range<1>(size_t(M) * FF), [=](sycl::id<1> i) {
        const size_t m = i / FF, n = i % FF;
        double s[2] = {0, 0};
        for (int p = 0; p < 2; ++p) {
            const auto* d = reinterpret_cast<const hf*>(wp[p] + size_t(FF) * E);
            for (int b = 0; b < E / 32; ++b) {
                double t = 0;
                for (int k = b * 32; k < b * 32 + 32; ++k) t += double(int8_t(wp[p][n * E + k])) * double(x[m * E + k]);
                s[p] += t * double(float(d[n * (E / 32) + b]));
            }
        }
        const float g = sycl::fmin(float(s[0]), kLimit), u = sycl::clamp(float(s[1]), -kLimit, kLimit);
        y[i] = double(g / (1.f + sycl::exp(-g))) * double(u);
    });
    std::vector<double> h(size_t(M) * FF);
    r.q.memcpy(h.data(), y, h.size() * 8).wait();
    return h;
}
int main(int argc, char** argv) try {
    const std::string mode = argc > 1 ? argv[1] : "gate";
    if (mode != "gate" && mode != "abba") { printf("unknown mode %s\n", mode.c_str()); return 2; }
    sycl::queue q{sycl::gpu_selector_v, sycl::property::queue::in_order{}};
    Rig r(q);
    const auto fused = [&](int l, int M, float limit = kLimit) { return i8::try_dual_sh(q, r.w[0][0][size_t(l)], r.w[0][1][size_t(l)], r.x, r.scratch, r.y, limit, M); };
    if (mode == "abba") {
        for (int f = 0; f < 2; ++f)
            for (int M : {17, 24, 32, 33, 64, 128, 129, 256, 512}) {
                const auto inc = [&](int l) { r.old(f, l, M, false); };
                const auto vec = [&](int l) { r.old(f, l, M, true); };
                const auto [a, v] = r.abba(inc, vec, 15);
                printf("%-6s M=%-3d separate %.1f us | vectorized SwiGLU %.1f us %.3fx%s", f ? "Q5_K" : "Q8_0_P", M, a, v, a / v, i8::swiglu_f16_wins(M) ? "" : " (off)");
                if (f == 0 && i8::dual_sh_wins(M)) {
                    const auto one = [&](int l) { if (!fused(l, M)) throw std::runtime_error("declined"); };
                    const auto [c, d] = r.abba(inc, one, 15);
                    const auto [e, g] = r.abba(vec, one, 15);
                    printf(" | fused %.1f us %.3fx, over the vectorized one %.3fx", d, c / d, e / g);
                }
                if (f == 1) {
                    const auto [c, d] = r.abba([&](int l) { r.old(f, l, M, false, r.sx); }, [&](int l) { r.old(f, l, M, true, r.sx); }, 15);
                    printf(" | with sums %.1f -> %.1f us %.3fx", c, d, c / d);
                }
                printf("\n"); fflush(stdout);
            }
        return 0;
    }
    int cases = 0, fails = 0;
    const auto check = [&](bool ok, const char* what, int f, int M, int sp) { ++cases; if (!ok) { ++fails; printf("FAIL %s fmt=%d M=%d special=%d\n", what, f, M, sp); } };
    struct Out { std::vector<uint16_t> y; std::vector<uint32_t> s; };
    const auto fill = [&] { q.memset(r.y, 0x5a, size_t(MX + 8) * FF * 2); q.memset(r.sx, 0x5a, size_t(MX + 8) * FF / 32 * 4); };
    const auto read = [&] {   // with the 8 guard rows
        Out o{std::vector<uint16_t>(size_t(MX + 8) * FF), std::vector<uint32_t>(size_t(MX + 8) * FF / 32)};
        q.memcpy(o.y.data(), r.y, o.y.size() * 2); q.memcpy(o.s.data(), r.sx, o.s.size() * 4).wait();
        return o;
    };
    const auto nan16 = [](uint16_t v) { return (v & 0x7fff) > 0x7c00; };
    for (int sp = 0; sp < 2; ++sp) {
        r.input(sp);
        for (int f = 0; f < 2; ++f)
            for (int M : {17, 24, 32, 33, 40, 63, 64, 95, 96, 100, 128, 129, 160, 200, 255, 256, 257, 384, 511, 512})
                for (float limit : {kLimit, 3.0f, 3e5f}) {
                    if (limit != kLimit && !sp) continue;
                    fill(); r.old(f, 0, M, false, nullptr, limit); const Out a = read();
                    fill(); r.old(f, 0, M, true, nullptr, limit); const Out b = read();
                    check(a.y == b.y && a.s == b.s, "vectorized SwiGLU", f, M, sp);
                    fill(); r.old(f, 0, M, false, r.sx, limit); const Out c = read();
                    fill(); r.old(f, 0, M, true, r.sx, limit); const Out d = read();
                    check(c.y == d.y, "vectorized SwiGLU + sums: rows", f, M, sp);
                    check(c.s == d.s, "vectorized SwiGLU + sums: sums", f, M, sp);
                    fill();
                    const bool ran = i8::try_swiglu_f16(q, r.g, r.u, r.y, r.sx, limit, M);
                    const Out e = read();
                    check(ran == (M >= 96) && (!ran || (e.y == c.y && e.s == c.s)), "try_swiglu_f16", f, M, sp);
                    if (f) continue;
                    fill();
                    const bool one = fused(0, M, limit);
                    const Out g = read();
                    check(one == (M > 32 && M <= 256), "gate of try_dual_sh", f, M, sp);
                    if (one) check(g.y == a.y && g.s == a.s, "try_dual_sh", f, M, sp);
                    else check(std::all_of(g.y.begin(), g.y.end(), [](uint16_t v) { return v == 0x5a5a; }), "declined but wrote", f, M, sp);
                    if (sp && limit == kLimit && M == 256) {
                        size_t odd = 0, top = 0;
                        for (size_t i = 0; i < size_t(M) * FF; ++i) { odd += nan16(a.y[i]); top += float(sycl::bit_cast<hf>(uint16_t(a.y[i] & 0x7fff))) >= 9999.f; }
                        printf("special rows at M=256: %zu NaN, %zu at limit^2\n", odd, top);
                        check(top > 0, "the clamp is never reached", f, M, sp);
                    }
                }
    }
    // Every kind of FP32 bit pattern straight into the SwiGLU: random bits (NaN, Inf, subnormal, huge) and values around the exp range.
    size_t nans = 0;
    for (uint32_t seed = 1; seed <= 6; ++seed) {
        auto *g = r.g, *u = r.u;
        const bool raw = seed & 1;
        q.parallel_for(sycl::range<1>(size_t(MX) * FF), [=](sycl::id<1> i) {
            const uint32_t a = mix(uint32_t(i) + seed * 0x01000193u), b = mix(a ^ 0x5bd1e995u);
            constexpr uint32_t edge[8] = {0x7fc00000u, 0xffc00000u, 0x7f800000u, 0xff800000u, 0x80000000u, 0u, 0x7f7fffffu, 0xff7fffffu};
            g[i] = raw ? sycl::bit_cast<float>(a) : a % 13 == 0 ? sycl::bit_cast<float>(edge[(a >> 8) & 7]) : (float(a >> 8) / 16777216.f - .5f) * 240.f;
            u[i] = raw ? sycl::bit_cast<float>(b) : b % 13 == 0 ? sycl::bit_cast<float>(edge[(b >> 8) & 7]) : (float(b >> 8) / 16777216.f - .5f) * 800.f;
        });
        const size_t n = size_t(MX) * FF;
        for (float limit : {kLimit, 3.0f, 3e5f}) {
            fill(); q.parallel_for(sycl::nd_range<1>(n, 256), RefSwiGlu{g, u, r.y, n, limit}); const Out a = read();
            fill(); must_run(i8::try_swiglu_f16(q, g, u, r.y, nullptr, limit, MX)); const Out b = read();
            check(a.y == b.y && a.s == b.s, "raw SwiGLU", int(seed), MX, 1);
            fill(); q.parallel_for(sycl::nd_range<1>(n / 32 * 16, 256), RefSwiGluSum{g, u, r.y, r.sx, n / 32, limit}); const Out c = read();
            fill(); must_run(i8::try_swiglu_f16(q, g, u, r.y, r.sx, limit, MX)); const Out d = read();
            const auto isnan = [](uint32_t v) { return (v & 0x7fffffffu) > 0x7f800000u; };
            bool sums = c.y == d.y;   // a NaN sum may differ in its payload
            for (size_t i = 0; i < c.s.size(); ++i) { nans += isnan(c.s[i]); sums = sums && (c.s[i] == d.s[i] || (isnan(c.s[i]) && isnan(d.s[i]))); }
            check(sums, "raw SwiGLU + sums", int(seed), MX, 1);
        }
    }
    printf("raw SwiGLU inputs: %zu NaN sums\n", nans);
    check(nans > 0, "no NaN reached the SwiGLU", 0, MX, 1);
    r.input(0);
    const auto ref = exact(r, 256);
    for (int M : {33, 64, 128, 192, 256}) {
        must_run(fused(0, M));
        const auto o = r.out(M);
        double e = 0, n = 0;
        for (size_t i = 0; i < o.size(); ++i) { const double v = float(sycl::bit_cast<hf>(o[i])); e += (v - ref[i]) * (v - ref[i]); n += ref[i] * ref[i]; }
        printf("Q8_0_P M=%d relL2 against FP64 %.3e\n", M, std::sqrt(e / n));
        check(std::sqrt(e / n) < 3e-2, "relL2", 0, M, 0);
    }
    // Overlap, alignment and limit.
    const uint8_t *wg = r.w[0][0][0], *wu = r.w[0][1][0];
    check(!i8::try_dual_sh(q, wg, wu, r.x, r.y, r.y, kLimit, 64), "scratch == y ran", 0, 64, 0);
    check(!i8::try_dual_sh(q, wg, wu, r.x, r.x, r.y, kLimit, 64), "scratch == x ran", 0, 64, 0);
    check(!i8::try_dual_sh(q, wg, wu, r.x, r.scratch, r.y + 1, kLimit, 64), "unaligned y ran", 0, 64, 0);
    check(!fused(0, 64, 0.f) && !fused(0, 64, INFINITY) && !fused(0, 64, std::nanf("")), "bad limit ran", 0, 64, 0);
    check(!i8::try_swiglu_f16(q, r.g, r.u, reinterpret_cast<hf*>(r.g), nullptr, kLimit, 128), "y == gate ran", 0, 128, 0);
    printf("%s w29l dual_sh: %d cases, %d failed\n", fails ? "FAILED" : "OK", cases, fails);
    return fails != 0;
} catch (const std::exception& e) {
    printf("FAILED: %s\n", e.what());
    return 1;
}
#endif
