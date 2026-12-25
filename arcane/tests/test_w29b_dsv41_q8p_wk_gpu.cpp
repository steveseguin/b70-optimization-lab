// Wave-29B (Card 4): K split of the 17..32-row Q8_0_P INT8 kernels (dsv41_q8p_int8::SplitKernel).
// Modes: gate (B70_DSV41_Q8P_WK_V2 dispatch, bits of the old split, relL2 against FP64) | sweep (every WK: relL2 and cold ABBA).
//   ONEAPI_DEVICE_SELECTOR=level_zero:4 ./a.out gate
#if defined(B70_SHARED_HOST_ONLY) || defined(B70_XE_LPG)
#include <cstdio>
int main() { std::puts("SKIPPED: needs an Xe2 SYCL GPU build"); return 0; }
#else
#include "deepseek41_q8p_int8_fast.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <functional>
#include <new>
#include <string>
#include <vector>
namespace i8 = b70::dsv41_q8p_int8;
using hf = sycl::half;
namespace {
constexpr int MX = 32, L = 4;
int fails = 0, cases = 0;
void check(bool ok, const std::string& what) { ++cases; if (!ok) { ++fails; printf("FAIL %s\n", what.c_str()); } }
uint32_t mix(uint32_t x) { x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; return x ^ (x >> 16); }
float gauss(uint32_t i, uint32_t sd) {
    const uint32_t r = mix(i * 0x9E3779B9u ^ sd), t = mix(r + 77);
    return ((float(r & 0xffff) + float(r >> 16) + float(t & 0xffff) + float(t >> 16)) / 65536.f - 2.f) * 1.732f;
}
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
    uint8_t* weights(int N, int K, uint32_t seed) {
        auto* w = get<uint8_t>(size_t(N) * K / 32 * 34);
        q.parallel_for(sycl::range<1>(size_t(N) * K), [=](sycl::id<1> i) { w[i] = uint8_t(int8_t(sycl::clamp(gauss(uint32_t(i), seed) * 40.f, -128.f, 127.f))); });
        auto* d = reinterpret_cast<hf*>(w + size_t(N) * K);
        q.parallel_for(sycl::range<1>(size_t(N) * K / 32), [=](sycl::id<1> i) { d[i] = hf(1e-3f * (1.2f + .5f * gauss(uint32_t(i), seed + 9))); });
        return w;
    }
    template <class T> std::vector<T> rd(const T* p, size_t n) {
        q.wait();
        std::vector<T> h(n);
        q.memcpy(h.data(), p, n * sizeof(T)).wait();
        return h;
    }
};
// y = x . W^T in FP64 over the activations before rounding.
std::vector<double> exact(Rig& r, const uint8_t* W, const float* x, int N, int K) {
    auto* y = r.get<double>(size_t(MX) * N);
    const auto* d = reinterpret_cast<const hf*>(W + size_t(N) * K);
    r.q.parallel_for(sycl::range<1>(size_t(MX) * N), [=](sycl::id<1> i) {
        const size_t m = i / N, n = i % N;
        double s = 0;
        for (int b = 0; b < K / 32; ++b) {
            double t = 0;
            for (int k = b * 32; k < b * 32 + 32; ++k) t += double(int8_t(W[n * K + k])) * double(x[m * K + k]);
            s += t * double(float(d[n * (K / 32) + b]));
        }
        y[i] = s;
    });
    return r.rd(y, size_t(MX) * N);
}
double rel(const std::vector<float>& a, const std::vector<double>& b, int M, int N) {
    double e = 0, n = 0;
    for (size_t i = 0; i < size_t(M) * N; ++i) { e += (a[i] - b[i]) * (a[i] - b[i]); n += b[i] * b[i]; }
    return std::sqrt(e / n);
}
template <int WK> using WoB = i8::SplitKernel<WK, 1, float, false, true>;
template <int WK> using Qkv = i8::SplitKernel<WK, 1, float>;
template <int WK> using Wqb = i8::SplitKernel<WK, 1, float, true>;
struct Arm { std::string name; std::function<void(int l, int M)> f; };
} // namespace

int main(int argc, char** argv) try {
    const std::string mode = argc > 1 ? argv[1] : "gate";
    sycl::queue q{sycl::gpu_selector_v, sycl::property::queue::in_order{}};
    Rig r{q, {}};
    constexpr int E = i8::kEmbd, C = i8::kOCat, Q = i8::kQLora, D = i8::kQDim, V = i8::kKv;
    std::vector<uint8_t*> wb, wq, wkv, wr;
    for (int l = 0; l < L; ++l) {
        wb.push_back(r.weights(E, C, 10 + l)); wq.push_back(r.weights(Q, E, 20 + l));
        wkv.push_back(r.weights(V, E, 30 + l)); wr.push_back(r.weights(D, Q, 40 + l));
    }
    const auto acts = [&](int K, uint32_t s) { auto* x = r.get<float>(size_t(MX) * K); q.parallel_for(sycl::range<1>(size_t(MX) * K), [=](sycl::id<1> i) { x[i] = float(hf(gauss(uint32_t(i), s) * (1.f + float(i / K)))); }); return x; };
    float *xe = acts(E, 1), *xc = acts(C, 2), *xq = acts(Q, 3);
    // Rounded rows, once per row count (the padding of the scales depends on it), and the cat tiles of wo_a.
    const auto rows = [&](const float* x, int K, int M) {
        const auto o = i8::rows_at(r.get<uint8_t>(i8::rows_bytes(M, K)), M, K);
        i8::launch_quant(q, i8::FromRows<float>{x}, o, M, K);
        return o;
    };
    auto* cat = r.get<int8_t>(i8::cat_bytes(MX));
    q.parallel_for(sycl::range<1>(size_t(MX) * i8::kCatBlocks), [=](sycl::id<1> i) {
        const int m = int(i / i8::kCatBlocks), b = int(i % i8::kCatBlocks);
        const float* x = xc + size_t(m) * C + b * 32;
        float top = 0;
        for (int k = 0; k < 32; ++k) top = sycl::fmax(top, sycl::fabs(x[k]));
        int8_t* t = cat + size_t(m / 32 * i8::kCatBlocks + b) * i8::kCatTile;
        for (int k = 0; k < 32; ++k) t[m % 32 * 32 + k] = int8_t(sycl::rint(x[k] * (127.f / top)));
        reinterpret_cast<float*>(t + 1024)[m % 32] = sycl::bit_cast<float>(sycl::bit_cast<uint32_t>(top * (1.f / 127.f)) & 0xfffffffcu);
    });
    auto* cs = r.get<float>(MX * 64);
    q.parallel_for(sycl::range<1>(MX * 64), [=](sycl::id<1> i) { cs[i] = i % 64 < 32 ? 1.f : 0.f; });   // rotation by zero
    auto *yb = r.get<float>(size_t(MX) * E), *yq = r.get<float>(size_t(MX) * Q), *yv = r.get<float>(size_t(MX) * V), *yr = r.get<float>(size_t(MX) * D);
    std::vector<i8::Rows> re(MX + 1), rq(MX + 1);
    for (int M = 17; M <= MX; ++M) { re[size_t(M)] = rows(xe, E, M); rq[size_t(M)] = rows(xq, Q, M); }
    q.wait_and_throw();
    const auto a_wob = [&](int l, int M) { return i8::Args<float>{wb[size_t(l)], nullptr, cat, nullptr, yb, nullptr, nullptr, E, 0, C, M, 1, 0u}; };
    const auto a_qkv = [&](int l, int M) { return i8::Args<float>{wq[size_t(l)], wkv[size_t(l)], re[size_t(M)].x, re[size_t(M)].scale, yq, yv, nullptr, Q, V, E, M, 1, 0u}; };
    const auto a_wqb = [&](int l, int M) { return i8::Args<float>{wr[size_t(l)], nullptr, rq[size_t(M)].x, rq[size_t(M)].scale, yr, nullptr, cs, D, 0, Q, M, 1, 0u}; };
    const auto ref_b = exact(r, wb[0], xc, E, C), ref_q = exact(r, wq[0], xe, Q, E), ref_v = exact(r, wkv[0], xe, V, E), ref_r = exact(r, wr[0], xq, D, Q);
    const auto zero = [&] { q.memset(yb, 0, size_t(MX) * E * 4); q.memset(yq, 0, size_t(MX) * Q * 4); q.memset(yv, 0, size_t(MX) * V * 4); q.memset(yr, 0, size_t(MX) * D * 4); };

    if (mode == "sweep") {
        constexpr size_t N = (96u << 20) / 4;   // read-only eviction
        uint32_t *ev = r.get<uint32_t>(N), *sink = r.get<uint32_t>(16);
        q.memset(ev, 0, N * 4).wait();
        const auto us = [&](const Arm& a, int M) {
            q.parallel_for(sycl::range<1>(4096), [=](sycl::id<1> i) { uint32_t s = 0; for (size_t j = i[0]; j < N / 16; j += 4096) s += ev[j * 16]; if (s == 0x12345678u) *sink = s; }).wait();
            const auto t0 = std::chrono::steady_clock::now();
            for (int l = 0; l < L; ++l) a.f(l, M);
            q.wait_and_throw();
            return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / L;
        };
        const auto med = [](std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
        const auto run = [&](const char* what, const std::vector<Arm>& arms, const std::function<double(int)>& err) {
            for (int M : {17, 20, 24, 28, 32}) {
                printf("%-9s M=%d", what, M);
                for (size_t i = 0; i < arms.size(); ++i) {
                    zero(); arms[i].f(0, M);
                    const double e = err(M);
                    if (!i) { printf("  %s relL2 %.3e", arms[0].name.c_str(), e); continue; }
                    std::vector<double> a, b;
                    for (int k = 0; k < 3; ++k) us(arms[0], M), us(arms[i], M);
                    for (int k = 0; k < 13; ++k) { a.push_back(us(arms[0], M)); b.push_back(us(arms[i], M)); b.push_back(us(arms[i], M)); a.push_back(us(arms[0], M)); }
                    printf(" | %s %.1f->%.1f us %.3fx relL2 %.3e", arms[i].name.c_str(), med(a), med(b), med(a) / med(b), e);
                }
                printf("\n"); fflush(stdout);
            }
        };
#define ARM(K, WK, args) Arm{"WK" #WK, [&](int l, int M) { i8::submit<K<WK>>(q, args(l, M)); }}
        run("wo_b", {ARM(WoB, 4, a_wob), ARM(WoB, 5, a_wob), ARM(WoB, 6, a_wob), ARM(WoB, 8, a_wob)}, [&](int M) { return rel(r.rd(yb, size_t(M) * E), ref_b, M, E); });
        run("dual_qkv", {ARM(Qkv, 8, a_qkv), ARM(Qkv, 10, a_qkv), ARM(Qkv, 16, a_qkv)}, [&](int M) { return std::max(rel(r.rd(yq, size_t(M) * Q), ref_q, M, Q), rel(r.rd(yv, size_t(M) * V), ref_v, M, V)); });
        run("wqb_rope", {ARM(Wqb, 4, a_wqb), ARM(Wqb, 2, a_wqb)}, [&](int M) { return rel(r.rd(yr, size_t(M) * D), ref_r, M, D); });
        return 0;
    }
    // No other split won, so the launchers must give the bits of the Wave-29A splits, and every arm the same error.
    check(!i8::kWkV2, "a split was kept: update this gate");
    auto *yq2 = r.get<float>(size_t(MX) * Q), *yv2 = r.get<float>(size_t(MX) * V), *yr2 = r.get<float>(size_t(MX) * D);
    const auto same = [&](const float* a, const float* b, size_t n) { return !std::memcmp(r.rd(a, n).data(), r.rd(b, n).data(), n * 4); };
    for (int M : {17, 20, 24, 28, 32}) {
        const std::string at = " M=" + std::to_string(M);
        zero();
        q.memset(yq2, 1, size_t(MX) * Q * 4); q.memset(yv2, 1, size_t(MX) * V * 4); q.memset(yr2, 1, size_t(MX) * D * 4);
        i8::submit<Qkv<8>>(q, a_qkv(0, M));
        i8::submit<Wqb<4>>(q, a_wqb(0, M));
        check(i8::try_dual_qkv_prequant(q, wq[0], wkv[0], re[size_t(M)], yq2, yv2, M) && same(yq, yq2, size_t(M) * Q) && same(yv, yv2, size_t(M) * V), "dual_qkv bits" + at);
        check(i8::try_wqb_rope_prequant(q, wr[0], rq[size_t(M)], yr2, cs, M) && same(yr, yr2, size_t(M) * D), "wqb_rope bits" + at);
        i8::submit<WoB<4>>(q, a_wob(0, M));
        const double b = rel(r.rd(yb, size_t(M) * E), ref_b, M, E), k = rel(r.rd(yq, size_t(M) * Q), ref_q, M, Q), w = rel(r.rd(yr, size_t(M) * D), ref_r, M, D);
        printf("relL2%s  wo_b %.3e  wq_a %.3e  wqb_rope %.3e\n", at.c_str(), b, k, w);
        check(b < 1e-2 && k < 1e-2 && w < 1e-2, "relL2" + at);
    }
    printf("%s q8p wk: %d cases, %d failed\n", fails ? "FAILED" : "OK", cases, fails);
    return fails != 0;
} catch (const std::exception& e) {
    printf("FAILED: %s\n", e.what());
    return 1;
}
#endif
