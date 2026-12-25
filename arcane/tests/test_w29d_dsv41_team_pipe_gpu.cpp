// Wave-29D (Card 4): dsv41_q8p_int8::WideTileKernel (B70_DSV41_TEAM_PIPE_FAST) against TeamKernel, through the launchers.
// Modes: gate (whole output and guard rows bit for bit) | abba [shape] (cold DRAM, GEMM + quantization).
//   ONEAPI_DEVICE_SELECTOR=level_zero:4 ./a.out gate
#if defined(B70_SHARED_HOST_ONLY) || defined(B70_XE_LPG)
#include <cstdio>
int main() { std::puts("SKIPPED: needs an Xe2 SYCL GPU build"); return 0; }
#else
#include <sycl/sycl.hpp>
#include "deepseek41_q6k5k_int8_fast.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <functional>
#include <new>
#include <stdexcept>
#include <string>
#include <vector>
namespace i8 = b70::dsv41_q8p_int8;
namespace k8 = b70::dsv41_q6k5k_int8;
using hf = sycl::half;
namespace {
constexpr int W = 552, L = 4;
uint32_t mix(uint32_t x) { x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; return x ^ (x >> 16); }
void must(bool ok, const char* what) { if (!ok) throw std::runtime_error(what); }
struct Rig {
    sycl::queue& q;
    std::vector<void*> v;
    template <class T> T* get(size_t n) {
        T* p = sycl::aligned_alloc_device<T>(64, n, q);
        if (!p) throw std::bad_alloc();
        v.push_back(p);
        return p;
    }
    ~Rig() { q.wait(); for (void* p : v) sycl::free(p, q); }
    template <class T> void fill(T* p, size_t n, uint32_t seed) {
        q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) {
            const uint32_t r = mix(uint32_t(i) * 0x9E3779B9u ^ seed), t = mix(r + 77);
            p[i] = T(((float(r & 0xffff) + float(r >> 16) + float(t & 0xffff) + float(t >> 16)) / 65536.f - 2.f) * 1.732f);
        });
    }
    static hf scale(uint32_t i) { return hf((1.f + 3.f * float(mix(i) & 0xffff) / 65536.f) / 8192.f); }
    // type: 8 Q8_0_P, 6 / 5 the XMX tiles of Q6_K / Q5_K
    uint8_t* weights(int type, size_t N, size_t K, uint32_t seed) {
        if (type == 8) {
            auto* w = get<uint8_t>(N * K / 32 * 34);
            q.parallel_for(sycl::range<1>(N * K), [=](sycl::id<1> i) { w[i] = uint8_t(mix(uint32_t(i) ^ seed)); });
            auto* d = reinterpret_cast<hf*>(w + N * K);
            q.parallel_for(sycl::range<1>(N * K / 32), [=](sycl::id<1> i) { d[i] = scale(uint32_t(i) + seed); });
            return w;
        }
        const size_t B = type == 6 ? 3360 : 2816, n = N * K / 4096 * B;
        auto* w = get<uint8_t>(n);
        auto* u = reinterpret_cast<uint32_t*>(w);
        q.parallel_for(sycl::range<1>(n / 4), [=](sycl::id<1> i) { u[i] = mix(uint32_t(i) * 0x9E3779B9u ^ seed); });
        q.parallel_for(sycl::range<2>(n / B, 16), [=](sycl::id<2> i) {
            auto* t = reinterpret_cast<hf*>(w + i[0] * B);
            const hf d = scale(uint32_t(i[0] * 16 + i[1]));
            if (type == 6) { t[1664 + i[1]] = d; return; }
            t[2 * i[1]] = d;
            t[2 * i[1] + 1] = hf(float(d) * 15.f);
        });
        return w;
    }
    std::vector<uint32_t> rd(const void* p, size_t bytes) {
        q.wait();
        std::vector<uint32_t> h(bytes / 4);
        q.memcpy(h.data(), p, bytes).wait();
        return h;
    }
};
struct Shape { const char* name; size_t row0, row1; int min_m; std::function<bool(int l, int M)> f; };   // bytes per output row
double med(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }
} // namespace

int main(int argc, char** argv) try {
    const std::string mode = argc > 1 ? argv[1] : "gate";
    if (mode != "gate" && mode != "abba") { printf("unknown mode %s\n", mode.c_str()); return 2; }
    sycl::queue q{sycl::gpu_selector_v, sycl::property::queue::in_order{}};
    const char* env_tpf = std::getenv("B70_DSV41_TEAM_PIPE_FAST");
    must(i8::team_pipe() == !(env_tpf && env_tpf[0] == '0' && env_tpf[1] == '\0'), "env parse");
    Rig r{q, {}};
    uint8_t *b8[L], *b6[L], *a8[L], *a6[L], *g8[L], *u8[L], *g5[L], *u5[L];
    for (int l = 0; l < L; ++l) {
        const uint32_t s = uint32_t(l) * 16 + 1;
        b8[l] = r.weights(8, i8::kEmbd, i8::kOCat, s); b6[l] = r.weights(6, i8::kEmbd, i8::kOCat, s + 1);
        a8[l] = r.weights(8, i8::kOCat, i8::kOIn, s + 2); a6[l] = r.weights(6, i8::kOCat, i8::kOIn, s + 3);
        g8[l] = r.weights(8, i8::kFf, i8::kEmbd, s + 4); u8[l] = r.weights(8, i8::kFf, i8::kEmbd, s + 5);
        g5[l] = r.weights(5, i8::kFf, i8::kEmbd, s + 6); u5[l] = r.weights(5, i8::kFf, i8::kEmbd, s + 7);
    }
    auto* xh = r.get<hf>(size_t(W) * i8::kQDim);
    auto* xf = r.get<float>(size_t(W) * i8::kEmbd);
    auto* scr = r.get<uint8_t>(i8::rows_bytes(W, i8::kOIn, 8));
    auto* y = r.get<float>(size_t(W) * i8::kEmbd);
    auto* y2 = r.get<float>(size_t(W) * i8::kFf);
    r.fill(xh, size_t(W) * i8::kQDim, 11);
    r.fill(xf, size_t(W) * i8::kEmbd, 12);
    q.wait();
    auto* yh = reinterpret_cast<hf*>(y);
    const std::vector<Shape> shapes{
        {"Q8 wo_b", i8::kEmbd * 4, 0, 33, [&](int l, int M) { return i8::try_wo_b(q, b8[l], xh, scr, y, M); }},
        {"Q8 shexp", i8::kFf * 4, i8::kFf * 4, 33, [&](int l, int M) { return i8::try_shexp_gate_up(q, g8[l], u8[l], xf, scr, y, y2, M); }},
        {"Q8 wo_a", i8::kOCat * 2, 0, 33, [&](int l, int M) { return i8::try_wo_a(q, a8[l], xh, scr, yh, M); }},
        {"Q6 wo_b", i8::kEmbd * 4, 0, 65, [&](int l, int M) { return k8::try_wo_b(q, b6[l], xh, scr, y, M); }},
        {"Q6 wo_a", i8::kOCat * 2, 0, 65, [&](int l, int M) { return k8::try_wo_a(q, a6[l], xh, scr, yh, M); }},
        {"Q5 shexp", i8::kFf * 4, i8::kFf * 4, 65, [&](int l, int M) { return k8::try_shexp_gate_up(q, g5[l], u5[l], xf, scr, y, y2, M); }}};
    const auto has = [&](const Shape& s, int M) { return M >= s.min_m && !(std::string(s.name) == "Q8 wo_a" && !i8::wo_a_wins(M)); };

    if (mode == "gate") {
        int cases = 0, fails = 0;
        const auto run = [&](const char* what, const std::vector<int>& ms) {
            for (const auto& s : shapes)
                for (int M : ms) {
                    if (!has(s, M)) continue;
                    std::vector<uint32_t> o[2];
                    for (int m = 0; m < 2; ++m) {
                        i8::team_pipe() = m != 0;
                        q.memset(y, 0x55, W * s.row0);
                        q.memset(y2, 0x55, size_t(W) * i8::kFf * 4);
                        must(s.f(0, M), "declined");
                        o[m] = r.rd(y, W * s.row0);
                        if (s.row1) { const auto b = r.rd(y2, W * s.row1); o[m].insert(o[m].end(), b.begin(), b.end()); }
                    }
                    bool guard = true;
                    for (size_t i = M * s.row0 / 4; i < W * s.row0 / 4; ++i) guard &= o[1][i] == 0x55555555u;
                    for (size_t i = (W * s.row0 + M * s.row1) / 4; i < o[1].size(); ++i) guard &= o[1][i] == 0x55555555u;
                    const bool ok = o[0] == o[1] && guard;
                    ++cases;
                    if (!ok) { ++fails; printf("FAIL %s %s M=%d\n", what, s.name, M); }
                }
        };
        run("normal", {33, 40, 47, 63, 65, 96, 97, 127, 128, 129, 130, 160, 161, 192, 193, 194, 224, 225, 255, 256, 257, 300, 384, 385, 487, 511, 512, 513, 520});
        // Rows with NaN, Inf, values beyond FP16, zeros and one 40x outlier (ordered passes avoid aliasing overlap at row 65).
        q.parallel_for(sycl::range<1>(W / 13), [=](sycl::id<1> i) {
            if (i % 6 == 5) {
                const size_t m = i * 13;
                for (int j = 0; j < i8::kEmbd; ++j) xf[m * i8::kEmbd + j] = 0.f;
                for (int j = 0; j < i8::kQDim; ++j) xh[m * i8::kQDim + j] = hf(0.f);
            }
        }).wait();
        q.parallel_for(sycl::range<1>(W / 13), [=](sycl::id<1> i) {
            const size_t m = i * 13, k = (m * 97) % 4000;
            const float bad[6] = {NAN, INFINITY, -INFINITY, 1e30f, 60.f, 0.f};
            if (i % 6 != 5) {
                xf[m * i8::kEmbd + k] = bad[i % 6];
                xh[m * i8::kQDim + k] = hf(bad[i % 6]);
            }
            xh[m * i8::kOCat + k] = hf(bad[i % 6]);
        }).wait();
        run("special", {33, 129, 194, 256, 300, 512});
        printf("%s team pipe: %d cases, %d failed\n", fails ? "FAILED" : "OK", cases, fails);
        return fails != 0;
    }
    constexpr size_t N = (96u << 20) / 4;   // read-only eviction
    uint32_t *ev = r.get<uint32_t>(N), *sink = r.get<uint32_t>(16);
    q.memset(ev, 0, N * 4).wait();
    const auto us = [&](const Shape& s, int M, bool on) {
        i8::team_pipe() = on;
        q.parallel_for(sycl::range<1>(4096), [=](sycl::id<1> i) { uint32_t t = 0; for (size_t j = i[0]; j < N / 16; j += 4096) t += ev[j * 16]; if (t == 0x12345678u) *sink = t; }).wait();
        const auto t0 = std::chrono::steady_clock::now();
        for (int l = 0; l < L; ++l) must(s.f(l, M), "declined");
        q.wait_and_throw();
        return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / L;
    };
    const std::string only = argc > 2 ? argv[2] : "";
    const std::vector<int> ms{40, 64, 128, 160, 194, 256, 257, 384, 487, 512};
    int measured = 0;
    for (const auto& s : shapes) {
        if (!only.empty() && std::string(s.name).find(only) == std::string::npos) continue;
        for (int M : ms) {
            if (!has(s, M)) continue;
            ++measured;
            std::vector<double> a, b;
            us(s, M, false); us(s, M, true);
            for (int k = 0; k < 9; ++k) { a.push_back(us(s, M, false)); b.push_back(us(s, M, true)); b.push_back(us(s, M, true)); a.push_back(us(s, M, false)); }
            printf("%-8s M=%-3d %6.1f -> %6.1f us  %.3fx\n", s.name, M, med(a), med(b), med(a) / med(b));
            fflush(stdout);
        }
    }
    must(measured > 0, "no abba cases matched");
    return 0;
} catch (const std::exception& e) {
    printf("FAILED: %s\n", e.what());
    return 1;
}
#endif
