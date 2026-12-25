// Wave-29E (Card 4): try_router_topk against try_router + try_route_topk_fast: logits, ids and weights bit for bit.
// Modes: gate | real <router.f32> <bias.f32> | abba (cold weights).   ONEAPI_DEVICE_SELECTOR=level_zero:4 ./a.out gate
#if defined(B70_SHARED_HOST_ONLY) || defined(B70_XE_LPG)
#include <cstdio>
int main() { std::puts("SKIPPED: needs an Xe2 SYCL GPU build"); return 0; }
#else
#include <sycl/sycl.hpp>
#include "deepseek41_f32_fast.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <fstream>
#include <limits>
#include <new>
#include <stdexcept>
#include <string>
#include <vector>
namespace F = b70::dsv41_f32_fast;
namespace {
constexpr int N = 384, K = 5120, MX = 32;
int fails = 0, cases = 0;
void check(bool ok, const std::string& what) { ++cases; if (!ok) { ++fails; printf("FAIL %s\n", what.c_str()); } }
uint32_t mix(uint32_t x) { x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; return x ^ (x >> 16); }
float gauss(uint32_t i, uint32_t seed) {
    const uint32_t r = mix(i * 0x9E3779B9u ^ seed), t = mix(r + 77);
    return ((float(r & 0xffff) + float(r >> 16) + float(t & 0xffff) + float(t >> 16)) / 65536.f - 2.f) * 1.732f;
}

struct Rig {
    sycl::queue& q;
    std::vector<void*> v;
    float *W, *X, *Y, *bias, *wt;
    void* sh;
    int32_t* id;
    uint32_t *done, *bad;
    template <class T> T* get(size_t n) {
        T* p = sycl::aligned_alloc_device<T>(256, n, q);
        if (!p) throw std::bad_alloc();
        v.push_back(p);
        return p;
    }
    explicit Rig(sycl::queue& queue) : q(queue) {
        W = get<float>(size_t(N) * K); X = get<float>(size_t(MX) * K); Y = get<float>(MX * N); bias = get<float>(N);
        wt = get<float>(MX * 6); sh = get<std::byte>(F::shadow_bytes(N, K)); id = get<int32_t>(MX * 6);
        done = get<uint32_t>(F::kRouterCounters); bad = get<uint32_t>(1);
        q.memset(done, 0, F::kRouterCounters * 4).wait();
    }
    ~Rig() { q.wait(); for (void* p : v) sycl::free(p, q); }
    template <class T> void up(T* d, const std::vector<T>& s) { q.memcpy(d, s.data(), s.size() * sizeof(T)).wait(); }
    template <class T> std::vector<T> rd(const void* p, size_t n) { q.wait(); std::vector<T> h(n); q.memcpy(h.data(), p, n * sizeof(T)).wait(); return h; }
    void shadow() {
        q.memset(bad, 0, 4).wait();
        F::launch_build_shadow(q, W, sh, N, K, bad);
        if (rd<uint32_t>(bad, 1)[0]) throw std::runtime_error("weights are not BF16");
    }
    std::vector<uint32_t> run(int M, bool fuse, const float* b, float scale = 1.5f, float eps = 1e-20f) {
        q.memset(Y, 0x5a, MX * N * 4); q.memset(id, 0x5a, MX * 24); q.memset(wt, 0x5a, MX * 24);
        const bool ok = fuse ? F::try_router_topk(q, sh, X, Y, b, id, wt, done, M, N, 6, scale, eps)
                             : F::try_router(q, sh, X, Y, M) && F::try_route_topk_fast(q, Y, b, id, wt, M, N, 6, scale, eps);
        if (!ok) throw std::runtime_error("declined");
        auto o = rd<uint32_t>(Y, MX * N);
        for (const void* p : {static_cast<const void*>(id), static_cast<const void*>(wt)}) { auto t = rd<uint32_t>(p, MX * 6); o.insert(o.end(), t.begin(), t.end()); }
        return o;
    }
    void both(int M, const float* b, const std::string& what, float scale = 1.5f, float eps = 1e-20f) {
        const auto x = run(M, false, b, scale, eps), y = run(M, true, b, scale, eps);
        const auto part = [&](size_t a, size_t n) { return !std::memcmp(&x[a], &y[a], n * 4); };
        const bool l = part(0, MX * N), i = part(MX * N, MX * 6), w = part(MX * N + MX * 6, MX * 6);
        check(l && i && w, what + " M=" + std::to_string(M) + (l ? "" : " logits") + (i ? "" : " ids") + (w ? "" : " weights"));
    }
    bool idle() { for (uint32_t c : rd<uint32_t>(done, F::kRouterCounters)) if (c) return false; return true; }
};

// Expert n reads X[n] + X[n + 384], so the logits can be chosen freely, a single infinity included.
void gate(sycl::queue& q) {
    Rig r(q);
    std::vector<float> w(size_t(N) * K, 0.f), x(size_t(MX) * K, 0.f), b(N);
    for (int n = 0; n < N; ++n) w[size_t(n) * K + size_t(n)] = w[size_t(n) * K + size_t(n) + N] = 1.f;
    r.up(r.W, w);
    r.shadow();
    const float inf = std::numeric_limits<float>::infinity(), nan = std::numeric_limits<float>::quiet_NaN();
    const char* names[] = {"normal", "wide", "few values", "all equal", "over 20", "near ties", "one inf", "huge", "NaN rows", "17 close", "tiny"};
    for (int kind = 0; kind < 11; ++kind) {
        std::fill(x.begin(), x.end(), 0.f);
        for (int m = 0; m < MX; ++m)
            for (int n = 0; n < N; ++n) {
                const float g = gauss(uint32_t(m * N + n), uint32_t(kind));
                float *p = &x[size_t(m) * K + size_t(n)], v = g;
                if (kind == 1) v = 30.f * g;
                if (kind == 2) v = std::floor(2.f * g);
                if (kind == 3) v = float(m) - 16.f;
                if (kind == 4) v = 20.f + 0.01f * g;
                if (kind == 5) v = 1.f + float(mix(uint32_t(m * N + n)) % 5) * 0x1p-23f + (n % 40 ? -4.f : 0.f);
                if (kind == 6 && n == (m * 31) % N) { v = m & 1 ? 3e38f : -3e38f; p[N] = v; }
                if (kind == 7) v = 2000.f * g;
                if (kind == 8 && m % 5 == 2 && n == 9) v = nan;
                if (kind == 9) v = n % 23 == m % 23 ? 2.f + 1e-4f * g : -3.f + 0.1f * g;
                if (kind == 10) v = -60.f + 20.f * g;
                *p = v;
            }
        r.up(r.X, x);
        for (int bk = 0; bk < 6; ++bk) {
            for (int n = 0; n < N; ++n) b[size_t(n)] = bk == 1 ? 0.05f * gauss(uint32_t(n), 99) : bk == 2 ? float(n % 3) * 0.25f : bk == 3 ? -0.f : 0.f;
            if (bk == 4) { b[7] = nan; b[8] = -nan; b[200] = inf; b[201] = -inf; }
            if (bk == 5) for (int n = 0; n < N; ++n) b[size_t(n)] = -inf;
            r.up(r.bias, b);
            for (int M : {13, 16, 17, 20, 24, 25, 31, 32}) r.both(M, bk ? r.bias : nullptr, std::string(names[kind]) + " bias " + std::to_string(bk));
        }
        check(r.idle(), "counters are zero again");
    }
    // Mixed single-WG block: combine sparse fast path, dense/all-equal exact path, single NaN, and two-NaN payload (x[7] & b[7] NaN).
    {
        std::fill(x.begin(), x.end(), 0.f);
        for (int m = 0; m < MX; ++m) {
            const int rm = m % 8;
            for (int n = 0; n < N; ++n) {
                const float g = gauss(uint32_t(m * N + n), 777u);
                float v = g;
                if (rm == 1) v = float(m) - 16.f;   // all equal -> all_exact
                else if (rm == 2) v = (n % 17 == 0) ? 2.f : -3.f;   // >16 candidates -> all_exact
                else if (rm == 3 && n == 7) v = nan;   // two-NaN payload with b[7] = nan
                else if (rm == 4 && n == 9) v = 3e38f;   // huge -> all_exact
                x[size_t(m) * K + size_t(n)] = v;
                if (rm == 4 && n == 9) x[size_t(m) * K + size_t(n) + N] = 3e38f;
            }
        }
        r.up(r.X, x);
        for (int n = 0; n < N; ++n) b[size_t(n)] = 0.05f * gauss(uint32_t(n), 314u);
        r.up(r.bias, b);   // finite bias: rows 0/5/6/7 stay sparse (path 1) while rows 1/2/3/4 hit all_exact (path 2)
        for (int M : {13, 16, 17, 24, 31, 32}) r.both(M, r.bias, "mixed-block-finite");
        b[7] = nan; b[8] = -nan;
        r.up(r.bias, b);
        for (int M : {13, 16, 17, 24, 31, 32}) r.both(M, r.bias, "mixed-block+two-nan");
        check(r.idle(), "counters zero after mixed-block+two-nan");
    }
    // Dense weights, every width, other scales; then many launches in a row without a wait between them.
    auto *W = r.W, *X = r.X;
    q.parallel_for(sycl::range<1>(size_t(N) * K), [=](sycl::id<1> i) { W[i] = float(sycl::ext::oneapi::bfloat16(0.02f * gauss(uint32_t(i[0]), 5))); });
    q.parallel_for(sycl::range<1>(size_t(MX) * K), [=](sycl::id<1> i) { X[i] = gauss(uint32_t(i[0]), 6); }).wait();
    r.shadow();
    for (int n = 0; n < N; ++n) b[size_t(n)] = 0.05f * gauss(uint32_t(n), 99);
    r.up(r.bias, b);
    for (int M = 13; M <= MX; ++M) { r.both(M, r.bias, "dense"); r.both(M, r.bias, "dense scale 2.5 eps 1e-5", 2.5f, 1e-5f); }
    for (int M : {13, 17, 24, 32}) {
        // Store per-launch reference & actual outputs in device arrays so intermediate launches cannot silently hide corruption.
        constexpr int B = 40;
        auto* want_ids = r.get<int32_t>(size_t(B) * MX * 6);
        auto* want_wt = r.get<float>(size_t(B) * MX * 6);
        auto* got_ids = r.get<int32_t>(size_t(B) * MX * 6);
        auto* got_wt = r.get<float>(size_t(B) * MX * 6);
        bool ok = true;
        for (int j = 0; j < B; ++j) {
            const int m = (j == B - 1) ? M : 13 + (j * 7) % 20;
            q.memset(want_ids + size_t(j) * MX * 6, 0x5a, MX * 24);
            q.memset(want_wt + size_t(j) * MX * 6, 0x5a, MX * 24);
            if (!F::try_router(q, r.sh, X, r.Y, m) ||
                !F::try_route_topk_fast(q, r.Y, r.bias, want_ids + size_t(j) * MX * 6, want_wt + size_t(j) * MX * 6, m, N, 6, 1.5f, 1e-20f))
                throw std::runtime_error("ref declined");
        }
        q.wait_and_throw();
        for (int rep = 0; rep < 30; ++rep) {
            q.memset(got_ids, 0x5a, size_t(B) * MX * 24);
            q.memset(got_wt, 0x5a, size_t(B) * MX * 24);
            for (int j = 0; j < B; ++j) {
                const int m = (j == B - 1) ? M : 13 + (j * 7) % 20;
                if (!F::try_router_topk(q, r.sh, X, r.Y, r.bias, got_ids + size_t(j) * MX * 6, got_wt + size_t(j) * MX * 6, r.done, m, N, 6, 1.5f, 1e-20f))
                    throw std::runtime_error("declined");
            }
            const auto gi = r.rd<uint32_t>(got_ids, size_t(B) * MX * 6);
            const auto wi = r.rd<uint32_t>(want_ids, size_t(B) * MX * 6);
            const auto gw = r.rd<uint32_t>(got_wt, size_t(B) * MX * 6);
            const auto ww = r.rd<uint32_t>(want_wt, size_t(B) * MX * 6);
            for (int j = 0; j < B; ++j) {
                const int m = (j == B - 1) ? M : 13 + (j * 7) % 20;
                const size_t off = size_t(j) * MX * 6, n = size_t(m) * 6;
                ok &= !std::memcmp(&gi[off], &wi[off], n * 4) && !std::memcmp(&gw[off], &ww[off], n * 4);
            }
            ok &= r.idle();
        }
        check(ok, "1200 chained launches checked individually, end M=" + std::to_string(M));
    }
    // Refusals: nothing is written.
    const auto no = [&](const char* what, auto&& f) {
        q.memset(r.Y, 0x5a, MX * N * 4); q.memset(r.id, 0x5a, MX * 24); q.memset(r.wt, 0x5a, MX * 24);
        const bool did = f();
        bool clean = r.idle();
        for (uint32_t u : r.rd<uint32_t>(r.Y, MX * N)) clean &= u == 0x5a5a5a5au;
        for (uint32_t u : r.rd<uint32_t>(r.id, MX * 6)) clean &= u == 0x5a5a5a5au;
        for (uint32_t u : r.rd<uint32_t>(r.wt, MX * 6)) clean &= u == 0x5a5a5a5au;
        check(!did && clean, std::string("refuses ") + what);
    };
    const auto call = [&](int M, const float* xx, uint32_t* d, const float* bb, int32_t* ii, int e, int k, float s, float eps) {
        return F::try_router_topk(q, r.sh, xx, r.Y, bb, ii, r.wt, d, M, e, k, s, eps);
    };
    no("M=12", [&] { return call(12, X, r.done, r.bias, r.id, N, 6, 1.5f, 1e-20f); });
    no("M=33", [&] { return call(33, X, r.done, r.bias, r.id, N, 6, 1.5f, 1e-20f); });
    no("no counters", [&] { return call(32, X, nullptr, r.bias, r.id, N, 6, 1.5f, 1e-20f); });
    no("counters off 64 bytes", [&] { return call(32, X, r.done + 1, r.bias, r.id, N, 6, 1.5f, 1e-20f); });
    no("counters in the logits", [&] { return call(32, X, reinterpret_cast<uint32_t*>(r.Y), r.bias, r.id, N, 6, 1.5f, 1e-20f); });
    no("counters in X", [&] { return call(32, X, reinterpret_cast<uint32_t*>(X), r.bias, r.id, N, 6, 1.5f, 1e-20f); });
    no("X off 64 bytes", [&] { return call(31, X + 1, r.done, r.bias, r.id, N, 6, 1.5f, 1e-20f); });
    no("ids in the weights", [&] { return call(32, X, r.done, r.bias, reinterpret_cast<int32_t*>(r.wt), N, 6, 1.5f, 1e-20f); });
    no("bias in the logits", [&] { return call(32, X, r.done, r.Y, r.id, N, 6, 1.5f, 1e-20f); });
    no("256 experts", [&] { return call(32, X, r.done, r.bias, r.id, 256, 6, 1.5f, 1e-20f); });
    no("top 8", [&] { return call(32, X, r.done, r.bias, r.id, N, 8, 1.5f, 1e-20f); });
    no("NaN scale", [&] { return call(32, X, r.done, r.bias, r.id, N, 6, nan, 1e-20f); });
    no("zero eps", [&] { return call(32, X, r.done, r.bias, r.id, N, 6, 1.5f, 0.f); });
}

std::vector<float> file(const char* p, size_t n) {
    std::ifstream f(p, std::ios::binary);
    std::vector<float> v(n);
    if (!f.read(reinterpret_cast<char*>(v.data()), std::streamsize(n * 4))) throw std::runtime_error(std::string("cannot read ") + p);
    return v;
}
void real(sycl::queue& q, const char* weights, const char* bias) {
    Rig r(q);
    r.up(r.W, file(weights, size_t(N) * K));
    r.up(r.bias, file(bias, N));
    r.shadow();
    auto* X = r.X;
    for (float scale : {0.3f, 1.f, 3.f})
        for (uint32_t seed = 0; seed < 20; ++seed) {
            q.parallel_for(sycl::range<1>(size_t(MX) * K), [=](sycl::id<1> i) { X[i] = scale * gauss(uint32_t(i[0]), 40 + seed); }).wait();
            for (int M : {17, 32}) r.both(M, r.bias, "real scale " + std::to_string(scale));
        }
    check(r.idle(), "counters zero after real weights");
}

// 40 layers with their own weights and bias (157 MB, so every router reads DRAM). waited: the host waits after each layer, as the
// graph does for the packet. packet: with the store of the packet to host memory in between. chained: one wait at the end.
void abba(sycl::queue& q) {
    constexpr int L = 40;
    const size_t bytes = F::shadow_bytes(N, K);
    Rig r(q);
    auto* S = r.get<uint16_t>(bytes / 2 * L);
    auto* x = r.X;
    q.parallel_for(sycl::range<1>(bytes / 2 * L), [=](sycl::id<1> i) { S[i] = sycl::bit_cast<uint16_t>(sycl::ext::oneapi::bfloat16(0.02f * gauss(uint32_t(i[0]), 5))); });
    q.parallel_for(sycl::range<1>(size_t(MX) * K), [=](sycl::id<1> i) { x[i] = gauss(uint32_t(i[0]), 6); });
    auto* biases = r.get<float>(size_t(N) * L);
    q.parallel_for(sycl::range<1>(size_t(N) * L), [=](sycl::id<1> i) { biases[i] = 0.05f * gauss(uint32_t(i[0]), 99); }).wait();
    auto* host = sycl::aligned_alloc_host<uint32_t>(64, MX * 12, q);
    if (!host) throw std::bad_alloc();
    const auto us = [&](int M, bool fuse, int how) {
        const auto t0 = std::chrono::steady_clock::now();
        for (int l = 0; l < L; ++l) {
            const void* s = reinterpret_cast<const std::byte*>(S) + bytes * size_t(l);
            const float* b = biases + size_t(N) * size_t(l);
            const bool ok = fuse ? F::try_router_topk(q, s, r.X, r.Y, b, r.id, r.wt, r.done, M, N, 6, 1.5f, 1e-20f)
                                 : F::try_router(q, s, r.X, r.Y, M) && F::try_route_topk_fast(q, r.Y, b, r.id, r.wt, M, N, 6, 1.5f, 1e-20f);
            if (!ok) throw std::runtime_error("declined");
            if (how == 1) { const auto* i = r.id; const auto* w = r.wt; const size_t n = size_t(M) * 6; q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> j) { host[j] = uint32_t(i[j]); host[j[0] + n] = sycl::bit_cast<uint32_t>(w[j]); }); }
            if (how != 2) q.wait();
        }
        q.wait_and_throw();
        return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / L;
    };
    const auto med = [](std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
    const char* names[3] = {"waited", "packet", "chained"};
    for (int M : {13, 17, 20, 24, 28, 32}) {
        printf("cold M=%d", M);
        for (int how = 0; how < 3; ++how) {
            std::vector<double> a, c;
            us(M, false, how); us(M, true, how);
            for (int k = 0; k < 15; ++k) { a.push_back(us(M, false, how)); c.push_back(us(M, true, how)); c.push_back(us(M, true, how)); a.push_back(us(M, false, how)); }
            printf(" | %s %.2f -> %.2f us %.3fx", names[how], med(a), med(c), med(a) / med(c));
        }
        printf("\n");
        fflush(stdout);
    }
    sycl::free(host, q);
}
} // namespace

int main(int argc, char** argv) try {
    const std::string mode = argc > 1 ? argv[1] : "gate";
    sycl::queue q{sycl::gpu_selector_v, sycl::property::queue::in_order{}};
    if (mode == "abba") { abba(q); return 0; }
    if (mode == "real") { if (argc < 4) throw std::runtime_error("real <router.f32> <bias.f32>"); real(q, argv[2], argv[3]); }
    else gate(q);
    printf("%s router + top 6: %d cases, %d failed\n", fails ? "FAILED" : "OK", cases, fails);
    return fails != 0;
} catch (const std::exception& e) {
    printf("FAILED: %s\n", e.what());
    return 1;
}
#endif
