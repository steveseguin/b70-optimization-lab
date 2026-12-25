// Wave-29C (Card 4): dsv41_commit_fast::try_commit_kv, comp_kv and comp_gate of a commit in one K-split BF16 DPAS launch,
// against FP64 and the shipped matmul_f32_f32acc.
// The compressor tensors of the 1214 GGUFs are BF16, widened to FP32 at load; the test weights are too, except w_full.
// With weights that use all 24 bits both kernels drop the product of the two small parts and reach about 3.9e-6.
// Modes: gate | abba (the shipped choice against every width of the new one, cold DRAM, 70 MiB of weights per step)
//        | sweep (all candidate configurations; build with -DW29C_SWEEP)
//   icpx -fsycl -O2 -std=c++20 -fp-model=precise -ffp-contract=off <arcane includes> -Isrc/models
//        -fsycl-targets=intel_gpu_bmg_g31 <this file>
//   ONEAPI_DEVICE_SELECTOR=level_zero:4 ./a.out gate
#if defined(B70_SHARED_HOST_ONLY) || defined(B70_XE_LPG)
#include <cstdio>
int main() { std::puts("SKIPPED: needs B70 BMG GPU build"); return 0; }
#else
#include <sycl/sycl.hpp>
#include "deepseek41_commit_fast.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <functional>
#include <initializer_list>
#include <limits>
#include <new>
#include <stdexcept>
#include <string>
#include <vector>
namespace cf = b70::dsv41_commit_fast;
namespace {
constexpr int K = 5120, N = 512, MM = 512, GUARD = 64;
constexpr size_t kW = size_t(N) * K;
#ifndef W29C_SWEEP
int fails = 0, cases = 0;
void check(bool ok, const std::string& what) {
    ++cases;
    if (!ok) { ++fails; printf("FAIL %s\n", what.c_str()); }
}
#endif
uint32_t mix(uint32_t x) { x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; return x ^ (x >> 16); }
float uni(size_t i, uint32_t seed) {
    const uint32_t r = mix(uint32_t(i) * 0x9E3779B9u ^ seed);
    return (float(r & 0xffff) + float(r >> 16) / 65536.f) / 32768.f - 1.f;   // all 24 bits in use
}
struct Rig {
    sycl::queue& q;
    std::vector<void*> v;
    float* w[7];            // three ratio-2 sources (kv, gate) and one ratio-1 source, as in the model
    float* w_full;          // FP32 values that BF16 does not hold
    float *x, *y[2][2];     // [arm][kv, gate]
    template <class T = float>
    T* get(size_t n) {
        T* p = sycl::aligned_alloc_device<T>(64, n, q);
        if (!p) throw std::bad_alloc();
        v.push_back(p);
        return p;
    }
    void fill(float* p, size_t n, uint32_t seed, float s) { q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) { p[i] = uni(i, seed) * s; }); }
    void bf16(float* p, size_t n, uint32_t seed, float s) {
        q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) { p[i] = sycl::bit_cast<float>(sycl::bit_cast<uint32_t>(uni(i, seed) * s) & 0xffff0000u); });
    }
    explicit Rig(sycl::queue& queue) : q(queue) {
        for (int i = 0; i < 7; ++i) { w[i] = get(kW + 16); bf16(w[i], kW, 50 + i, .03f); }
        w_full = get(kW + 16);
        fill(w_full, kW, 60, .03f);
        x = get(size_t(MM) * K + 16);
        fill(x, size_t(MM) * K, 9, 2.f);
        for (auto& a : y) for (auto& p : a) p = get(size_t(MM) * N + GUARD);
        q.wait();
    }
    ~Rig() { q.wait(); for (void* p : v) sycl::free(p, q); }
    std::vector<float> rd(const float* p, size_t n) {
        q.wait();
        std::vector<float> h(n);
        q.memcpy(h.data(), p, n * 4).wait();
        return h;
    }
    void old_one(const float* wt, float* out, int M) {
        b70::dsv41_attn::matmul_f32_f32acc(q, wt, x, out, M, N, K, nullptr, true, true, true, true);
    }
    void old_set(int s, int M) { old_one(w[2 * s], y[0][0], M); if (s < 3) old_one(w[2 * s + 1], y[0][1], M); }
};
double rel(const std::vector<float>& a, const std::vector<double>& b) {
    double e = 0, n = 0;
    for (size_t i = 0; i < b.size(); ++i) { e += (a[i] - b[i]) * (a[i] - b[i]); n += b[i] * b[i]; }
    return std::sqrt(e / n);
}
std::vector<double> fp64(Rig& t, const float* w, int M) {   // on the card: an exact FP64 sum of exact FP64 products
    double* r = sycl::malloc_device<double>(size_t(M) * N, t.q);
    if (!r) throw std::bad_alloc();
    t.q.parallel_for(sycl::range<1>(size_t(M) * N), [=, x = t.x](sycl::id<1> i) {
        const float *a = x + i[0] / N * K, *b = w + i[0] % N * K;
        double s = 0;
        for (int k = 0; k < K; ++k) s += double(a[k]) * double(b[k]);
        r[i] = s;
    }).wait_and_throw();
    std::vector<double> h(size_t(M) * N);
    t.q.memcpy(h.data(), r, h.size() * 8).wait();
    sycl::free(r, t.q);
    return h;
}

struct Timer {
    sycl::queue& q;
    static constexpr size_t EV = (96u << 20) / 4;
    uint32_t *ev, *sink;
    explicit Timer(Rig& t) : q(t.q), ev(t.get<uint32_t>(EV)), sink(t.get<uint32_t>(16)) { q.memset(ev, 0, EV * 4).wait(); }
    double operator()(const std::function<void()>& f) {   // read-only eviction: no write-back is billed to f
        q.parallel_for(sycl::range<1>(4096), [=, ev = ev, sink = sink](sycl::id<1> i) {
            uint32_t a = 0;
            for (size_t j = i[0]; j < EV / 16; j += 4096) a += ev[j * 16];
            if (a == 0x12345678u) *sink = a;
        }).wait();
        const auto t0 = std::chrono::steady_clock::now();
        f();
        q.wait();
        return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    }
};
double med(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }
using Launch = bool (*)(sycl::queue&, const float*, const float*, const float*, float*, float*, int);

// One sample is the commit of all four sources: 3 x (kv + gate) + 1 x kv.
void compare(Rig& t, Timer& time, const char* name, Launch go, int M, int reps, bool dual, bool single) {
    const auto run = [&](int s) {
        const bool pair = s < 3;
        if (!go(t.q, t.w[2 * s], pair ? t.w[2 * s + 1] : nullptr, t.x, t.y[1][0], pair ? t.y[1][1] : nullptr, M)) throw std::runtime_error("declined");
    };
    const auto arm = [&](const char* what, int s0, int s1) {
        const auto f0 = [&] { for (int s = s0; s < s1; ++s) t.old_set(s, M); };
        const auto f1 = [&] { for (int s = s0; s < s1; ++s) run(s); };
        std::vector<double> a, b;
        time(f0); time(f1);
        for (int r = 0; r < reps; ++r) { a.push_back(time(f0)); b.push_back(time(f1)); b.push_back(time(f1)); a.push_back(time(f0)); }
        printf("%s %7.1f->%6.1f us %.2fx ", what, med(a), med(b), med(a) / med(b));
    };
    printf("%-18s M=%-3d ", name, M);
    if (dual) arm("| ratio 2", 0, 1);
    if (single) arm("| ratio 1", 3, 4);
    if (!dual || !single || reps > 9) arm("| step", 0, 4);
    if (go(t.q, t.w[0], t.w[1], t.x, t.y[1][0], t.y[1][1], M))
        printf("| relL2 %.2e", rel(t.rd(t.y[1][0], size_t(M) * N), fp64(t, t.w[0], M)));
    printf("\n");
    fflush(stdout);
}

#ifdef W29C_SWEEP
void sweep(sycl::queue& q) {
    Rig t(q);
    Timer time(t);
#define GO(...) go(#__VA_ARGS__, cf::launch_commit_kv<cf::KvConfig<__VA_ARGS__>>)
    const auto all = [&](std::initializer_list<int> Ms, int reps, const std::function<void(const std::function<void(const char*, Launch)>&)>& list) {
        for (int M : Ms) list([&](const char* n, Launch f) { compare(t, time, n, f, M, reps, true, true); });
    };
    all({16, 17, 20, 24, 28, 32}, 9, [](const auto& go) {
        GO(2, 2, 1, 1, 16); GO(2, 2, 1, 1, 16, 0); GO(2, 2, 1, 1, 16, 2); GO(2, 2, 1, 1, 16, 8); GO(2, 2, 2, 1, 8); GO(2, 2, 2, 1, 16, 2);
        GO(1, 4, 1, 1, 16); GO(1, 4, 1, 1, 16, 2);
    });
    all({48, 64, 96, 128, 256, 512}, 5, [](const auto& go) {
        GO(2, 4, 1, 1, 16); GO(2, 4, 2, 1, 16); GO(2, 4, 4, 1, 8); GO(4, 4, 1, 1, 16); GO(4, 4, 2, 1, 8); GO(4, 4, 1, 1, 8);
    });
#undef GO
}
#else
void abba(sycl::queue& q) {
    Rig t(q);
    Timer time(t);
    for (int M : {16, 17, 20, 24, 28, 32, 33, 48, 63, 64, 96, 128, 256, 512}) compare(t, time, "chosen", cf::try_commit_kv, M, 21, true, true);
}

void gate(sycl::queue& q) {
    Rig t(q);
    const auto go = [&](bool pair, int M, const float* x = nullptr, float* y = nullptr) {
        return cf::try_commit_kv(q, t.w[0], pair ? t.w[1] : nullptr, x ? x : t.x, y ? y : t.y[1][0], pair ? t.y[1][1] : nullptr, M);
    };
    const auto clear = [&] { for (auto& a : t.y) for (float* p : a) q.memset(p, 0x5a, (size_t(MM) * N + GUARD) * 4); };
    float mark = 0.f;
    std::memset(&mark, 0x5a, 4);
    const auto guarded = [&](const std::vector<float>& h, size_t from) {
        for (size_t i = from; i < h.size(); ++i) if (std::memcmp(&h[i], &mark, 4)) return false;
        return true;
    };
    std::vector<float> row16;
    for (int M : {16, 17, 19, 20, 23, 24, 25, 28, 31, 32, 33, 47, 48, 63, 64, 65, 96, 127, 128, 129, 200, 256, 511, 512}) {
        const std::string at = " M=" + std::to_string(M);
        const size_t n = size_t(M) * N;
        clear();
        check(go(true, M), "pair runs" + at);
        t.old_one(t.w[0], t.y[0][0], M); t.old_one(t.w[1], t.y[0][1], M);
        std::vector<float> pair_kv;
        std::vector<double> r_kv;
        for (int g : {0, 1}) {
            const auto a = t.rd(t.y[1][g], size_t(MM) * N + GUARD), b = t.rd(t.y[0][g], n);
            const auto r = fp64(t, t.w[g], M);
            const double e = rel(a, r), e0 = rel(b, r), d = rel(a, std::vector<double>(b.begin(), b.end()));
            // Every row on its own: a lost K segment or row must not hide in the norm of the others.
            double worst = 0;
            for (int m = 0; m < M; ++m) {
                const auto i = std::ptrdiff_t(m) * N;
                worst = std::max(worst, rel(std::vector<float>(a.begin() + i, a.begin() + i + N), std::vector<double>(r.begin() + i, r.begin() + i + N)));
            }
            printf("M=%-3d %-4s relL2 FP64: new %.2e (worst row %.2e), shipped %.2e | new vs shipped %.2e\n", M, g ? "gate" : "kv", e, worst, e0, d);
            check(e <= 3e-6 && worst <= 4e-6 && d <= 4e-6, "error" + at);
            check(guarded(a, n), "nothing behind the last row" + at);
            if (!g) { pair_kv.assign(a.begin(), a.begin() + std::ptrdiff_t(n)); r_kv = r; }
        }
        clear();
        check(go(false, M), "single runs" + at);
        const auto s = t.rd(t.y[1][0], size_t(MM) * N + GUARD), other = t.rd(t.y[1][1], size_t(MM) * N + GUARD);
        // Only the K split moves the bits: 16 parts, or 8 above 64 rows (pair) and above 128 (single).
        const bool split_differs = M > 64 && M <= 128;
        if (split_differs) {
            const double es = rel(s, r_kv);
            double ws = 0;
            for (int m = 0; m < M; ++m) {
                const auto i = std::ptrdiff_t(m) * N;
                ws = std::max(ws, rel(std::vector<float>(s.begin() + i, s.begin() + i + N), std::vector<double>(r_kv.begin() + i, r_kv.begin() + i + N)));
            }
            check(es <= 3e-6 && ws <= 4e-6 && guarded(s, n), "ratio 1 matches FP64 when K split differs" + at);
        } else {
            check(!std::memcmp(s.data(), pair_kv.data(), n * 4) && guarded(s, n), "ratio 1 has the bits of ratio 2" + at);
        }
        if (M == 16) row16 = pair_kv;
        if (M <= 64) check(!std::memcmp(row16.data(), pair_kv.data(), row16.size() * 4), "rows 0 .. 15 do not depend on M" + at);
        check(guarded(other, 0), "ratio 1 leaves the gate alone" + at);
    }
    for (int M : {32, 128}) {   // no worse than the shipped DPAS kernel where neither is exact
        check(cf::try_commit_kv(q, t.w_full, nullptr, t.x, t.y[1][0], nullptr, M), "full FP32 weights run");
        const int M2 = std::max(M, 64);   // shipped DPAS starts at 64 rows for N = 512
        t.old_one(t.w_full, t.y[0][0], M2);
        const double e = rel(t.rd(t.y[1][0], size_t(M) * N), fp64(t, t.w_full, M)), e0 = rel(t.rd(t.y[0][0], size_t(M2) * N), fp64(t, t.w_full, M2));
        printf("full FP32 weights M=%d: relL2 new %.2e, shipped DPAS %.2e\n", M, e, e0);
        check(e <= 1.05 * e0, "full FP32 weights");
    }
    {   // Zero, NaN, Inf, tiny/subnormal rows; the other rows keep their bits (check both kv and gate).
        const int M = 32;
        check(go(true, M), "clean run");
        const auto a = t.rd(t.y[1][0], size_t(M) * N);
        const auto ag = t.rd(t.y[1][1], size_t(M) * N);
        const auto keep = t.rd(t.x, size_t(M) * K);
        auto h = keep;
        const auto row = [&](int m) { return h.begin() + std::ptrdiff_t(m) * K; };
        std::fill(row(0), row(1), 0.f);
        h[3 * K + 77] = std::numeric_limits<float>::quiet_NaN();
        h[9 * K + 5119] = std::numeric_limits<float>::infinity();
        h[31 * K] = -std::numeric_limits<float>::infinity();
        for (int k = 0; k < K; ++k) h[17 * K + k] *= 1e-20f;
        for (int k = 0; k < K; ++k) h[18 * K + k] = (k & 1 ? -1.f : 1.f) * std::numeric_limits<float>::denorm_min() * float(1 + (k % 7));
        q.memcpy(t.x, h.data(), h.size() * 4).wait();
        check(go(true, M), "special run");
        for (int g : {0, 1}) {
            const auto& base = g ? ag : a;
            const auto b = t.rd(t.y[1][g], size_t(M) * N);
            bool zero = true, bad = true, same = true, tiny = true, sub = true;
            for (int m = 0; m < M; ++m)
                for (int n = 0; n < N; ++n) {
                    const float p = base[size_t(m) * N + n], r = b[size_t(m) * N + n];
                    if (m == 0) zero = zero && r == 0.f;
                    else if (m == 3 || m == 9 || m == 31) bad = bad && !std::isfinite(r);
                    else if (m == 17) tiny = tiny && std::fabs(double(r) - double(p) * 1e-20) <= 1e-4 * 1e-20;
                    else if (m == 18) sub = sub && std::isfinite(r);
                    else same = same && !std::memcmp(&p, &r, 4);
                }
            const std::string suf = g ? " (gate)" : " (kv)";
            check(zero, "zero row" + suf); check(bad, "NaN / Inf rows stay non-finite" + suf);
            check(same, "other rows keep their bits" + suf); check(tiny, "tiny row" + suf); check(sub, "subnormal row stays finite" + suf);
        }
        q.memcpy(t.x, keep.data(), keep.size() * 4).wait();
        // Negative control: one weight of the last K segment, one bit of it.
        check(go(true, M), "control run");
        const auto c = t.rd(t.y[1][0], size_t(M) * N);
        check(!std::memcmp(a.data(), c.data(), a.size() * 4), "repeat is bit-equal");
        const float w = t.rd(t.w[0] + 7 * K + 5119, 1)[0], w2 = w * 1.5f + .01f;
        q.memcpy(t.w[0] + 7 * K + 5119, &w2, 4).wait();
        check(go(true, M), "control run 2");
        const auto d = t.rd(t.y[1][0], size_t(M) * N);
        bool only7 = true, moved = false;
        for (size_t i = 0; i < d.size(); ++i) { const bool e = d[i] == a[i]; if (i % N == 7) moved = moved || !e; else only7 = only7 && e; }
        check(moved && only7, "negative control: one weight moves its own column");
        q.memcpy(t.w[0] + 7 * K + 5119, &w, 4).wait();
    }
    // Refusals: nothing may be submitted, so the output keeps its mark.
    clear();
    q.wait();
    check(!go(true, cf::kKvMinM - 1) && !go(true, cf::kKvMaxM + 1) && !go(true, 0) && !go(true, -5), "rows outside the range");
    check(!go(true, 32, t.x + 1) && !go(true, 32, nullptr, t.y[1][0] + 1), "misaligned");
    check(!go(true, 32, nullptr, t.x) && !go(true, 32, nullptr, t.w[1] + 16 * K) && !go(true, 32, nullptr, t.y[1][1] + 16 * N), "overlap");
    check(!cf::try_commit_kv(q, nullptr, nullptr, t.x, t.y[1][0], nullptr, 32) && !cf::try_commit_kv(q, t.w[0], nullptr, nullptr, t.y[1][0], nullptr, 32) &&
          !cf::try_commit_kv(q, t.w[0], nullptr, t.x, nullptr, nullptr, 32), "null");
    check(!cf::try_commit_kv(q, t.w[0], t.w[1], t.x, t.y[1][0], nullptr, 32) && !cf::try_commit_kv(q, t.w[0], nullptr, t.x, t.y[1][0], t.y[1][1], 32), "half a gate");
    sycl::queue ooo{q.get_context(), q.get_device()};
    check(!cf::try_commit_kv(ooo, t.w[0], t.w[1], t.x, t.y[1][0], t.y[1][1], 32), "out-of-order queue");
    check(guarded(t.rd(t.y[1][0], size_t(MM) * N + GUARD), 0) && guarded(t.rd(t.y[1][1], size_t(MM) * N + GUARD), 0), "a refusal writes nothing");
}
#endif
} // namespace

int main(int argc, char** argv) try {
    const std::string mode = argc > 1 ? argv[1] : "gate";
    sycl::queue q{sycl::gpu_selector_v, sycl::property::queue::in_order{}};
#ifdef W29C_SWEEP
    if (mode != "sweep") { printf("W29C_SWEEP build requires 'sweep' mode (got %s)\n", mode.c_str()); return 2; }
    sweep(q);
    return 0;
#else
    if (mode == "abba") { abba(q); return 0; }
    if (mode != "gate") { printf("unknown mode %s\n", mode.c_str()); return 2; }
    gate(q);
    printf("%s %s: %d cases, %d failed\n", fails ? "FAILED" : "OK", mode.c_str(), cases, fails);
    return fails != 0;
#endif
} catch (const std::exception& e) {
    printf("FAILED: %s\n", e.what());
    return 1;
}
#endif
