// Wave-29C (Card 4): dsv41_hc_fast::try_norm_mix, the attention mix and collapse of a block whose streams are up to date,
// against launch_dsv41_hc_mix_sinkhorn + launch_dsv41_hc_collapse_rmsnorm (+ dsv41_q8p_int8::QuantKernel).
// cur and the INT8 rows: bit for bit. pre / post / comb: relL2 <= 3e-7.
// Modes: gate | qkv (the dual QKV GEMMs on both, bit for bit) | abba (without a quantization) | chain (with the dual QKV).
//   icpx -fsycl -O2 -std=c++20 -fp-model=precise -ffp-contract=off -foffload-fp32-prec-div -foffload-fp32-prec-sqrt
//        <arcane includes> -Isrc/models -fsycl-targets=intel_gpu_bmg_g31 <this file>
//   ONEAPI_DEVICE_SELECTOR=level_zero:4 ./a.out gate
#if defined(B70_SHARED_HOST_ONLY) || defined(B70_XE_LPG)
#include <cstdio>
int main() { std::puts("SKIPPED: needs B70 BMG GPU build"); return 0; }
#else
#include <sycl/sycl.hpp>
#include "deepseek41_hc_fast.hpp"
#include "deepseek41_q6k5k_int8_fast.hpp"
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
#include <stdexcept>
#include <string>
#include <vector>
namespace hf_ = b70::dsv41_hc_fast;
namespace hc = b70::dsv41_hc;
namespace i8 = b70::dsv41_q8p_int8;
namespace k6 = b70::dsv41_q6k5k_int8;
using hf = sycl::half;
namespace {
constexpr int D = 5120, MM = 160, GUARD = 64, QL = 1280, KV = 512;
constexpr float EPS = 1e-6f;
int fails = 0, cases = 0;
void check(bool ok, const std::string& what) {
    ++cases;
    if (!ok) { ++fails; printf("FAIL %s\n", what.c_str()); }
}
uint32_t mix(uint32_t x) { x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; return x ^ (x >> 16); }
float uni(size_t i, uint32_t seed) {
    const uint32_t r = mix(uint32_t(i) * 0x9E3779B9u ^ seed);
    return (float(r & 0xffff) + float(r >> 16)) / 65536.f - 1.f;
}
constexpr size_t kQ8 = size_t(D) / 32 * 34, kQ6 = size_t(D) / 256 * 3360 / 16;   // bytes per column

struct Rig {
    sycl::queue& q;
    std::vector<void*> v;
    float *pre, *norm, *fn, *scale, *base, *s0;
    uint8_t* W[2][2] = {};
    struct Arm { float *cur, *opre, *opost, *ocomb, *scr, *yq, *ykv; uint8_t* rows; } a[2];
    static constexpr size_t kRows = size_t(MM) * D + MM * 4 + GUARD * 4;
    template <class T> T* get(size_t n) {
        T* p = sycl::aligned_alloc_device<T>(64, n, q);
        if (!p) throw std::bad_alloc();
        v.push_back(p);
        return p;
    }
    void fill(float* p, size_t n, uint32_t seed, float s, float add = 0.f) {
        q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) { p[i] = uni(i, seed) * s + add; });
    }
    explicit Rig(sycl::queue& queue) : q(queue) {
        pre = get<float>(MM * 4);
        norm = get<float>(D); fn = get<float>(24 * 4 * D); scale = get<float>(16); base = get<float>(24);
        s0 = get<float>(size_t(MM) * 4 * D);
        for (auto& x : a)
            x = {get<float>(MM * D + GUARD), get<float>(MM * 4), get<float>(MM * 4), get<float>(MM * 16),
                 get<float>(size_t(MM) * 160 * 32), get<float>(MM * QL), get<float>(MM * KV), get<uint8_t>(kRows)};
        fill(norm, D, 5, .5f, 1.f); fill(fn, 24 * 4 * D, 6, .01f); fill(scale, 16, 7, .3f, 1.f); fill(base, 24, 8, 1.f);
        input(1);
        q.wait();
    }
    ~Rig() { q.wait(); for (void* p : v) sycl::free(p, q); }
    void input(uint32_t seed) {
        fill(pre, MM * 4, seed + 13, .3f, .5f); fill(s0, size_t(MM) * 4 * D, seed + 14, 2.f);
    }
    void weights() {
        for (int k6k : {0, 1})
            for (int p : {0, 1}) {
                const size_t N = p ? KV : QL;
                uint8_t* w = W[k6k][p] = get<uint8_t>(N * (k6k ? kQ6 : kQ8));
                if (!k6k) {
                    q.parallel_for(sycl::range<1>(N * D), [=](sycl::id<1> j) { w[j] = uint8_t(int8_t(uni(j, 70 + p) * 120.f)); });
                    auto* s = reinterpret_cast<hf*>(w + N * D);
                    q.parallel_for(sycl::range<1>(N * D / 32), [=](sycl::id<1> j) { s[j] = hf((1.5f + uni(j, 72)) * 2e-4f); });
                } else {   // tiles of 840 dwords: codes, int8 scales, FP16 d
                    auto* t = reinterpret_cast<uint32_t*>(w);
                    q.parallel_for(sycl::range<1>(N * kQ6 / 4), [=](sycl::id<1> j) {
                        const uint32_t o = uint32_t(j % 840), r = mix(uint32_t(j) * 31u ^ 9u);
                        const uint32_t d = sycl::bit_cast<uint16_t>(hf((1.f + float(r & 255) / 256.f) * 1e-5f));
                        t[j] = o < 768 ? r : o < 832 ? (r & 0x3f3f3f3fu) + 0x20202020u : d | d << 16;
                    });
                }
            }
        q.wait();
    }
    i8::Rows rows(int arm, int M) { return i8::rows_at(a[arm].rows, M, D); }
    void step(int arm, int M, bool rounded) {   // arm 0: the shipped launches, arm 1: one pass
        auto& x = a[arm];
        const auto r = rows(arm, M);
        if (arm == 0) {
            hc::launch_dsv41_hc_mix_sinkhorn(q, s0, fn, scale, base, x.opre, x.opost, x.ocomb, uint32_t(M), hc::D, 1e-6f, 20, true, true);
            hc::launch_dsv41_hc_collapse_rmsnorm(q, s0, pre, norm, x.cur, uint32_t(M), hc::D, EPS, true);
            if (rounded) i8::launch_quant(q, i8::FromRows<float>{x.cur}, r, M, D);
        } else if (!hf_::try_norm_mix(q, s0, pre, norm, x.cur, fn, scale, base, x.opre, x.opost, x.ocomb, x.scr, size_t(MM) * 160 * 32,
                                      uint32_t(M), EPS, 1e-6f, 20, rounded ? r.x : nullptr, rounded ? r.scale : nullptr))
            throw std::runtime_error("entry step declined");
    }
    template <class T> std::vector<T> rd(const T* p, size_t n) {
        q.wait();
        std::vector<T> h(n);
        q.memcpy(h.data(), p, n * sizeof(T)).wait();
        return h;
    }
    template <class T> bool eq(const T* x, const T* y, size_t n) { return !std::memcmp(rd(x, n).data(), rd(y, n).data(), n * sizeof(T)); }
    double worst = 0;
    bool near(const float* x, const float* y, size_t n) {
        const auto h = rd(x, n), g = rd(y, n);
        double e = 0, s = 0;
        for (size_t i = 0; i < n; ++i) {
            if (!std::isfinite(h[i]) || !std::isfinite(g[i])) {   // a row with NaN / Inf inputs: both or neither
                if (std::isfinite(h[i]) != std::isfinite(g[i])) return false;
                continue;
            }
            e += (double(h[i]) - g[i]) * (double(h[i]) - g[i]); s += double(h[i]) * h[i];
        }
        e = s > 0 ? std::sqrt(e / s) : e;
        worst = std::max(worst, e);
        return e <= 3e-7;
    }
    bool parity(int M, bool rounded, bool mix_too = true) {
        for (int i : {0, 1}) {
            q.memset(a[i].rows, 0x5a, kRows);
            q.memset(a[i].cur, 0x5a, (MM * D + GUARD) * 4);
        }
        const auto before = rd(s0, size_t(M) * 4 * D);
        step(0, M, rounded); step(1, M, rounded);
        q.wait_and_throw();
        const auto after = rd(s0, size_t(M) * 4 * D);
        // The rows with their scales, the zeroed scales up to 32 rows, and everything behind them; untouched if !rounded.
        return !std::memcmp(before.data(), after.data(), before.size() * 4) && eq(a[0].rows, a[1].rows, kRows) &&
               eq(a[0].cur, a[1].cur, MM * D + GUARD) &&
               (!mix_too || (near(a[0].opre, a[1].opre, M * 4) && near(a[0].opost, a[1].opost, M * 4) && near(a[0].ocomb, a[1].ocomb, M * 16)));
    }
    bool gemm(int arm, bool q6, int M, bool pre_rows) {
        const auto r = rows(arm, M);
        auto &x = a[arm];
        if (pre_rows) return q6 ? k6::try_dual_qkv_prequant(q, W[1][0], W[1][1], r, x.yq, x.ykv, M) : i8::try_dual_qkv_prequant(q, W[0][0], W[0][1], r, x.yq, x.ykv, M);
        return q6 ? k6::try_dual_qkv(q, W[1][0], W[1][1], x.cur, x.rows, x.yq, x.ykv, M) : i8::try_dual_qkv(q, W[0][0], W[0][1], x.cur, x.rows, x.yq, x.ykv, M);
    }
};
const int Ms[] = {13, 16, 17, 20, 24, 28, 32, 33, 64, 128, 129, 159};

void gate(sycl::queue& q) {
    Rig t(q);
    const auto name = [](const char* w, int M, bool i8r = false) { return std::string(w) + (i8r ? " +i8" : "") + " M=" + std::to_string(M); };
    for (int M = 13; M <= 159; ++M) check(t.parity(M, M & 1), name("plain", M, M & 1));
    for (int M : Ms) for (bool i : {false, true}) check(t.parity(M, i), name("plain", M, i));
    for (uint32_t s = 2; s < 14; ++s) { t.input(s * 100); check(t.parity(s % 2 ? 32 : 159, true), name("seeds", int(s))); }
    printf("worst relL2 of pre / post / comb: %.2e\n", t.worst);
    // Rows with zero, subnormal, huge, Inf and NaN columns. A sum that overflows only in one order moves pre / post / comb.
    const float bad[3] = {INFINITY, NAN, -INFINITY};
    q.parallel_for(sycl::range<1>(size_t(4) * D), [s = t.s0](sycl::id<1> i) {
        s[size_t(1) * 4 * D + i] = 0.f; s[size_t(6) * 4 * D + i] *= 1e-39f; s[size_t(8) * 4 * D + i] *= 1e15f;
    });
    q.wait();
    q.memcpy(t.s0 + 3 * 4 * D + 70, bad + 1, 4).wait();
    q.memcpy(t.s0 + 5 * 4 * D + 2 * D + 5119, bad, 4).wait();
    q.memcpy(t.s0 + 10 * 4 * D + 3 * D + 33, bad + 2, 4).wait();
    for (int M : Ms) for (bool i : {false, true}) check(t.parity(M, i), name("special", M, i));
    // Norm weights that push cur to the edges of the rounding rules.
    struct Edge { const char* name; std::function<float(size_t)> w; };
    const Edge edges[] = {{"near 1e-30", [](size_t i) { return (1.f + uni(i, 3)) * 5e-31f; }}, {"subnormal", [](size_t) { return 1e-39f; }},
                          {"huge", [](size_t i) { return (1.f + uni(i, 3)) * 3e4f; }}, {"nan", [](size_t i) { return i == 31 ? NAN : 1.f; }}};
    t.input(1);
    const auto keep = t.rd(t.norm, D);
    for (const auto& e : edges) {
        std::vector<float> w(D);
        for (size_t i = 0; i < size_t(D); ++i) w[i] = e.w(i);
        q.memcpy(t.norm, w.data(), D * 4).wait();
        for (int M : {17, 32, 128}) check(t.parity(M, true), name(e.name, M, true));
    }
    q.memcpy(t.norm, keep.data(), D * 4).wait();
    // Refusals and the negative control.
    const auto r = t.rows(1, 32);
    const auto go = [&](int8_t* x, float* s, int M = 32, const float* streams = nullptr, float* cur = nullptr, float* opre = nullptr, size_t len = size_t(MM) * 160 * 32) {
        auto& b = t.a[1];
        return hf_::try_norm_mix(q, streams ? streams : t.s0, t.pre, t.norm, cur ? cur : b.cur, t.fn, t.scale, t.base, opre ? opre : b.opre, b.opost,
                                 b.ocomb, b.scr, len, uint32_t(M), EPS, 1e-6f, 20, x, s);
    };
    const auto throws = [&](auto&&... x) { try { (void)go(x...); } catch (const std::invalid_argument&) { return true; } return false; };
    check(throws(r.x, nullptr) && throws(nullptr, r.scale), "one buffer throws");
    check(!go(r.x + 16, r.scale) && !go(r.x, r.scale + 1) && !go(nullptr, nullptr, 32, t.s0 + 1) && !go(nullptr, nullptr, 32, nullptr, t.a[1].cur + 1), "misaligned declines");
    check(throws(reinterpret_cast<int8_t*>(t.a[1].cur), r.scale) && throws(r.x, t.a[1].scr) && throws(r.x, r.scale, 40), "INT8 overlap throws");
    check(throws(nullptr, nullptr, 32, nullptr, t.s0) && throws(nullptr, nullptr, 32, nullptr, nullptr, t.pre), "cur on streams, out_pre on pre_prev throw");
    check(!go(r.x, r.scale, 12) && !go(r.x, r.scale, 160), "M outside 13 .. 159 declines");
    check(!go(nullptr, nullptr, 32, nullptr, nullptr, nullptr, 32 * 160 * 32 - 1), "short scratch declines");
    check(t.parity(32, true), "parity again");
    const int8_t one = 1;
    q.memcpy(t.a[1].rows + 31 * D + 5119, &one, 1).wait();
    const uint32_t bits = sycl::bit_cast<uint32_t>(t.rd(t.a[1].cur + 5 * D + 9, 1)[0]) ^ 1u;
    q.memcpy(t.a[1].cur + 5 * D + 9, &bits, 4).wait();
    check(!t.eq(t.a[0].rows, t.a[1].rows, Rig::kRows) && !t.eq(t.a[0].cur, t.a[1].cur, 32 * D), "negative control");
}

void qkv(sycl::queue& q) {
    Rig t(q);
    t.weights();
    for (bool q6 : {false, true})
        for (int M : Ms) {
            if (M < 17) continue;
            t.step(0, M, false); t.step(1, M, true);
            const bool ok = t.gemm(0, q6, M, false) && t.gemm(1, q6, M, true);
            q.wait_and_throw();
            check(ok && t.eq(t.a[0].yq, t.a[1].yq, size_t(M) * QL) && t.eq(t.a[0].ykv, t.a[1].ykv, size_t(M) * KV),
                  std::string(q6 ? "Q6_K" : "Q8_0_P") + " dual QKV M=" + std::to_string(M));
        }
}

void abba(sycl::queue& q, bool chain) {
    Rig t(q);
    if (chain) t.weights();
    constexpr size_t N = (96u << 20) / 4;   // read-only eviction: no write-back is billed to the timed calls
    uint32_t *ev = t.get<uint32_t>(N), *sink = t.get<uint32_t>(16);
    q.memset(ev, 0, N * 4).wait();
    const auto time = [&](const std::function<void()>& f) {
        q.parallel_for(sycl::range<1>(4096), [=](sycl::id<1> i) {
            uint32_t a = 0;
            for (size_t j = i[0]; j < N / 16; j += 4096) a += ev[j * 16];
            if (a == 0x12345678u) *sink = a;
        }).wait();
        const auto t0 = std::chrono::steady_clock::now();
        f();
        q.wait();
        return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    };
    const auto med = [](std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
    for (int q6 = 0; q6 <= int(chain); ++q6)
        for (int M : {13, 16, 17, 20, 24, 28, 32, 48, 64, 96, 128, 129, 159}) {
            if (chain && M < 17) continue;
            const bool fuse = chain && hf_::i8_rows_win(uint32_t(M));   // as in the graph
            const auto f0 = [&] { t.step(0, M, false); if (chain && !t.gemm(0, q6, M, false)) throw std::runtime_error("declined"); };
            const auto f1 = [&] { t.step(1, M, fuse); if (chain && !t.gemm(1, q6, M, fuse)) throw std::runtime_error("declined"); };
            std::vector<double> a, b;
            time(f0); time(f1);
            for (int r = 0; r < 41; ++r) {
                a.push_back(time(f0)); b.push_back(time(f1)); b.push_back(time(f1)); a.push_back(time(f0));
            }
            printf("%-22s M=%-3d %7.1f -> %7.1f us  %.3fx\n", !chain ? "mix + collapse" : q6 ? "entry + QKV Q6_K" : "entry + QKV Q8_0_P", M, med(a), med(b), med(a) / med(b));
            fflush(stdout);
        }
}
} // namespace

int main(int argc, char** argv) try {
    const std::string mode = argc > 1 ? argv[1] : "gate";
    sycl::queue q{sycl::gpu_selector_v, sycl::property::queue::in_order{}};
    if (mode == "abba" || mode == "chain") { abba(q, mode == "chain"); return 0; }
    if (mode == "gate") gate(q);
    else if (mode == "qkv") qkv(q);
    else { printf("unknown mode %s\n", mode.c_str()); return 2; }
    printf("%s %s: %d cases, %d failed\n", fails ? "FAILED" : "OK", mode.c_str(), cases, fails);
    return fails != 0;
} catch (const std::exception& e) {
    printf("FAILED: %s\n", e.what());
    return 1;
}
#endif
