// Wave-29B (Card 4): WideDirectH64Kernel<true>, which stores the new ring row itself, against WideDirectH64Kernel<false> +
// WriteRingFromKvKernel: the whole attention buffer and every ring, bit for bit.
// Modes: gate | abba (cold DRAM).   ONEAPI_DEVICE_SELECTOR=level_zero:4 ./a.out gate
#if defined(B70_SHARED_HOST_ONLY) || defined(B70_XE_LPG)
#include <cstdio>
int main() { std::puts("SKIPPED: needs an Xe2 SYCL GPU build"); return 0; }
#else
#include "deepseek41_mla_int8_fast.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <new>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
using namespace b70::dsv41_attn;
namespace mf = b70::dsv41_mla_fast;
using hf = sycl::half;
namespace {
constexpr int W = kMaxWideSlots, NC = 4200;
constexpr size_t Rw = size_t(kHeads) * kHeadDim, RING = size_t(kSwa) * kHeadDim, GUARD = 64;
int fails = 0, cases = 0;
void check(bool ok, const std::string& what) { ++cases; if (!ok) { ++fails; printf("FAIL %s\n", what.c_str()); } }
uint32_t mix(uint32_t x) { x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; return x ^ (x >> 16); }

struct Rig {
    sycl::queue& q;
    std::vector<void*> v;
    WideAttnSlots s{};
    float *Q, *kv, *sinks, *attn;
    hf *comp, *ring0, *ring, *win;
    int32_t* top;
    template <class T> T* get(size_t n) {
        T* p = sycl::aligned_alloc_device<T>(64, n, q);
        if (!p) throw std::bad_alloc();
        v.push_back(p);
        return p;
    }
    template <class T> void fill(T* p, size_t n, uint32_t seed, float scale) {
        q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) {
            const uint32_t r = mix(uint32_t(i) * 0x9E3779B9u ^ seed), t = mix(r + 77);
            p[i] = T(((float(r & 0xffff) + float(r >> 16) + float(t & 0xffff) + float(t >> 16)) / 65536.f - 2.f) * 1.732f * scale);
        });
    }
    Rig(sycl::queue& queue, uint32_t seed) : q(queue) {
        Q = get<float>(W * Rw); kv = get<float>(W * kHeadDim); sinks = get<float>(kHeads); attn = get<float>(W * Rw);
        comp = get<hf>(size_t(NC) * kCompRowHalfs); ring0 = get<hf>(W * RING + GUARD); ring = get<hf>(W * RING + GUARD);
        win = get<hf>(W * (RING + kHeadDim)); top = get<int32_t>(W * kTopK);
        fill(Q, W * Rw, seed, 1.5f); fill(kv, W * kHeadDim, seed + 1, 1.f); fill(sinks, kHeads, seed + 2, 2.f);
        fill(comp, size_t(NC) * kCompRowHalfs, seed + 3, 1.f); fill(ring0, W * RING + GUARD, seed + 4, 1.f);
        q.memcpy(ring, ring0, (W * RING + GUARD) * 2);
        q.wait();
    }
    ~Rig() { q.wait(); for (void* p : v) sycl::free(p, q); }
    // Slot m at pos[m % n]; its ring is ring number 5 m mod 32.
    void slots(const std::vector<int>& pos, int M, int ratio, int want) {
        std::vector<int32_t> t(W * kTopK, -1);
        for (int m = 0; m < M; ++m) {
            const int p = pos[size_t(m) % pos.size()], nc = ratio ? (p + 1) / ratio : 0, k = std::min(nc, want < 0 ? (m * 37) % (kTopK + 1) : want);
            s.ring_f16[m] = ring + size_t(m * 5 % W) * RING;
            s.comp_rows_f16[m] = ratio ? comp : nullptr;
            s.pos[m] = p; s.prev[m] = std::min(p, kSwa - 1); s.k_sel[m] = k; s.n_comp[m] = nc;
            std::mt19937 g{uint32_t(m)};
            for (int j = 0, at = 0; j < nc && at < k; ++j) if (int(g() % uint32_t(nc - j)) < k - at) t[size_t(m) * kTopK + at++] = j;
        }
        q.memcpy(top, t.data(), t.size() * 4).wait();
    }
    void run(int M, int ratio, bool fuse) {
        if (!mf::try_attend_wide_woa_int8(q, s, Q, kv, sinks, ratio ? top : nullptr, M, ratio, win, attn, true, true, fuse))
            throw std::runtime_error("declined");
    }
    template <class T> std::vector<T> rd(const T* p, size_t n) { q.wait(); std::vector<T> h(n); q.memcpy(h.data(), p, n * sizeof(T)).wait(); return h; }
};

void gate(sycl::queue& q) {
    Rig r(q, 1);
    std::vector<uint32_t> out[2];
    std::vector<uint16_t> rg[2];
    const auto both = [&](int M, int ratio) {
        for (int f = 0; f < 2; ++f) {
            q.memcpy(r.ring, r.ring0, (W * RING + GUARD) * 2);
            q.memset(r.attn, 0xff, W * Rw * 4);
            r.run(M, ratio, f);
            out[f] = r.rd(reinterpret_cast<const uint32_t*>(r.attn), W * Rw);
            rg[f] = r.rd(reinterpret_cast<const uint16_t*>(r.ring), W * RING + GUARD);
        }
        return !std::memcmp(out[0].data(), out[1].data(), out[0].size() * 4) && !std::memcmp(rg[0].data(), rg[1].data(), rg[0].size() * 2);
    };
    const std::vector<std::vector<int>> at{{0}, {1}, {126}, {127}, {128}, {255}, {256}, {4096}, {0, 127, 128, 255, 1, 4096, 126, 254}};
    for (int M : {17, 20, 24, 28, 31, 32})
        for (size_t i = 0; i < at.size(); ++i)
            for (int ratio : {0, 1, 2})
                for (int k : {0, 17, 512, -1}) {
                    if (!ratio && k) continue;
                    r.slots(at[i], M, ratio, k);
                    check(both(M, ratio), "M=" + std::to_string(M) + " positions " + std::to_string(i) + " ratio " + std::to_string(ratio) + " k " + std::to_string(k));
                }
    // Non-finite queries and values, and the ring row is that of kv at pos % 128.
    const float bad[3] = {NAN, INFINITY, -INFINITY};
    q.memcpy(r.Q + 5 * Rw + 7, bad, 12).wait();
    q.memcpy(r.kv + 7 * kHeadDim + 3, bad, 12).wait();
    q.memcpy(r.kv + 9 * kHeadDim + 509, bad, 12).wait();
    r.slots(at.back(), 32, 1, -1);
    check(both(32, 1), "non-finite");
    const auto kv = r.rd(r.kv, W * kHeadDim);
    const auto before = r.rd(reinterpret_cast<const uint16_t*>(r.ring0), W * RING + GUARD);
    bool rows = true;
    auto expect = before;
    for (int m = 0; m < W; ++m)
        for (int d = 0; d < kHeadDim; ++d) expect[size_t(m * 5 % W) * RING + size_t(r.s.pos[m] % kSwa) * kHeadDim + size_t(d)] = sycl::bit_cast<uint16_t>(_Float16(kv[size_t(m) * kHeadDim + size_t(d)]));
    for (size_t i = 0; i < expect.size(); ++i) {
        const bool nan = (expect[i] & 0x7fff) > 0x7c00 && (rg[1][i] & 0x7fff) > 0x7c00;
        rows &= nan || expect[i] == rg[1][i];
    }
    check(rows, "only row pos % 128 of every ring changes, to FP16(kv)");
    // Three decode steps in a row: the row stored by one step is read by the next.
    std::vector<uint32_t> o[2];
    std::vector<uint16_t> g[2];
    for (int f = 0; f < 2; ++f) {
        q.memcpy(r.ring, r.ring0, (W * RING + GUARD) * 2);
        for (int step = 0; step < 3; ++step) { r.slots({126 + step, 254 + step, step}, 32, 1, 512); r.run(32, 1, f); }
        o[f] = r.rd(reinterpret_cast<const uint32_t*>(r.attn), W * Rw); g[f] = r.rd(reinterpret_cast<const uint16_t*>(r.ring), W * RING + GUARD);
    }
    check(o[0] == o[1] && g[0] == g[1], "three steps");
    // A shared or overlapping ring.
    r.slots({4096}, 32, 1, 512);
    mf::WideRings w{};
    check(mf::find_rings(r.s, 32, r.kv, w) && mf::rings_disjoint(w, 32), "distinct rings accepted");
    for (size_t shift : {size_t(0), size_t(32), RING - 32}) {
        auto s = r.s;
        s.ring_f16[6] = r.s.ring_f16[5] + shift;
        check(mf::find_rings(s, 32, r.kv, w) && !mf::rings_disjoint(w, 32), "refuses ring overlap " + std::to_string(shift));
        std::swap(s, r.s);
        const auto a = r.rd(reinterpret_cast<const uint16_t*>(r.ring), W * RING);
        bool threw = false;
        try { r.run(32, 1, true); } catch (const std::exception&) { threw = true; }
        check(threw && a == r.rd(reinterpret_cast<const uint16_t*>(r.ring), W * RING), "the launcher throws before it submits");
        std::swap(s, r.s);
    }
    check(!mf::rings_disjoint(w, 0) && !mf::rings_disjoint(w, 33), "refuses M");
}

void abba(sycl::queue& q) {
    Rig r[2] = {{q, 100}, {q, 200}};
    constexpr size_t N = (96u << 20) / 4;   // read-only eviction
    uint32_t *ev = r[0].get<uint32_t>(N), *sink = r[0].get<uint32_t>(16);
    q.memset(ev, 0, N * 4).wait();
    const auto us = [&](int M, bool fuse) {
        double t = 0;
        for (auto& x : r) {
            q.parallel_for(sycl::range<1>(4096), [=](sycl::id<1> i) { uint32_t s = 0; for (size_t j = i[0]; j < N / 16; j += 4096) s += ev[j * 16]; if (s == 0x12345678u) *sink = s; }).wait();
            const auto t0 = std::chrono::steady_clock::now();
            x.run(M, 1, fuse);
            q.wait_and_throw();
            t += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 2;
        }
        return t;
    };
    const auto med = [](std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
    for (int M : {17, 20, 24, 28, 32}) {
        for (auto& x : r) x.slots({4096}, M, 1, 512);
        std::vector<double> a, b;
        us(M, false); us(M, true);
        for (int k = 0; k < 15; ++k) { a.push_back(us(M, false)); b.push_back(us(M, true)); b.push_back(us(M, true)); a.push_back(us(M, false)); }
        printf("cold M=%d  MLA + ring row  %.1f -> %.1f us  %.3fx  (%+.1f us)\n", M, med(a), med(b), med(a) / med(b), med(b) - med(a));
        fflush(stdout);
    }
}
} // namespace

int main(int argc, char** argv) try {
    const std::string mode = argc > 1 ? argv[1] : "gate";
    sycl::queue q{sycl::gpu_selector_v, sycl::property::queue::in_order{}};
    if (mode == "abba") { abba(q); return 0; }
    gate(q);
    printf("%s mla fuse ring: %d cases, %d failed\n", fails ? "FAILED" : "OK", cases, fails);
    return fails != 0;
} catch (const std::exception& e) {
    printf("FAILED: %s\n", e.what());
    return 1;
}
#endif
