// Wave-29A (Card 4): dsv41_hc_fast::try_combine_norm_mix that also writes the INT8 rows of the next dual QKV, against the
// same step without them + dsv41_q8p_int8::QuantKernel<FromRows<float>>, bit for bit.
// Modes: gate (every output) | qkv (the GEMMs on both) | abba (HC step + quantization) | chain (HC step + dual QKV).
//   icpx -fsycl -O2 -std=c++20 -fp-model=precise -ffp-contract=off -foffload-fp32-prec-div -foffload-fp32-prec-sqrt
//        <arcane includes> -Isrc/models -fsycl-targets=intel_gpu_bmg_g31 <this file>
//   ONEAPI_DEVICE_SELECTOR=level_zero:4 ./a.out gate
#if defined(B70_SHARED_HOST_ONLY) || defined(B70_XE_LPG)
#include <cstdio>
int main() { std::puts("SKIPPED: needs B70 BMG GPU build"); return 0; }
#else
#include "deepseek41_hc_fast.hpp"
#include "deepseek41_q6k5k_int8_fast.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <new>
#include <stdexcept>
#include <string>
#include <vector>
namespace hf_ = b70::dsv41_hc_fast;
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
    float *f, *post, *comb, *pre, *norm, *fn, *scale, *base, *s0;
    uint8_t* W[2][2] = {};
    struct Arm { float *streams, *cur, *opre, *opost, *ocomb, *scr, *yq, *ykv; uint8_t* rows; } a[2];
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
        f = get<float>(MM * D); post = get<float>(MM * 4); comb = get<float>(MM * 16); pre = get<float>(MM * 4);
        norm = get<float>(D); fn = get<float>(24 * 4 * D); scale = get<float>(16); base = get<float>(24);
        s0 = get<float>(size_t(MM) * 4 * D);
        for (auto& x : a)
            x = {get<float>(size_t(MM) * 4 * D), get<float>(MM * D + GUARD), get<float>(MM * 4), get<float>(MM * 4), get<float>(MM * 16),
                 get<float>(size_t(MM) * 160 * 32), get<float>(MM * QL), get<float>(MM * KV), get<uint8_t>(kRows)};
        fill(norm, D, 5, .5f, 1.f); fill(fn, 24 * 4 * D, 6, .01f); fill(scale, 16, 7, .3f, 1.f); fill(base, 24, 8, 1.f);
        input(1);
        q.wait();
    }
    ~Rig() { q.wait(); for (void* p : v) sycl::free(p, q); }
    void input(uint32_t seed) {
        fill(f, MM * D, seed + 10, 3.f); fill(post, MM * 4, seed + 11, .5f, 1.f); fill(comb, MM * 16, seed + 12, .1f, .25f);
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
    void step(int arm, int M, bool fuse) {
        auto& x = a[arm];
        const auto r = rows(arm, M);
        if (!hf_::try_combine_norm_mix(q, f, x.streams, post, comb, pre, norm, x.cur, fn, scale, base, x.opre, x.opost, x.ocomb,
                                       x.scr, size_t(MM) * 160 * 32, uint32_t(M), EPS, 1e-6f, 20, fuse ? r.x : nullptr,
                                       fuse ? r.scale : nullptr)) throw std::runtime_error("HC step declined");
    }
    void quant(int arm, int M) { i8::launch_quant(q, i8::FromRows<float>{a[arm].cur}, rows(arm, M), M, D); }
    void load(int arm, int M) { q.memcpy(a[arm].streams, s0, size_t(M) * 4 * D * 4); }
    template <class T> std::vector<T> rd(const T* p, size_t n) {
        q.wait();
        std::vector<T> h(n);
        q.memcpy(h.data(), p, n * sizeof(T)).wait();
        return h;
    }
    template <class T> bool eq(const T* x, const T* y, size_t n) { return !std::memcmp(rd(x, n).data(), rd(y, n).data(), n * sizeof(T)); }
    bool parity(int M) {
        for (int i : {0, 1}) {
            q.memset(a[i].rows, 0x5a, kRows);
            q.memset(a[i].cur, 0x5a, (MM * D + GUARD) * 4);
            load(i, M);
        }
        step(0, M, false); quant(0, M);
        step(1, M, true);
        q.wait_and_throw();
        // The rows with their scales, the zeroed scales up to 32 rows, and everything behind them.
        return eq(a[0].rows, a[1].rows, kRows) && eq(a[0].cur, a[1].cur, MM * D + GUARD) && eq(a[0].streams, a[1].streams, size_t(M) * 4 * D) &&
               eq(a[0].opre, a[1].opre, M * 4) && eq(a[0].opost, a[1].opost, M * 4) && eq(a[0].ocomb, a[1].ocomb, M * 16);
    }
    bool gemm(int arm, bool q6, int M, bool pre_rows) {
        const auto r = rows(arm, M);
        auto &x = a[arm];
        if (pre_rows) return q6 ? k6::try_dual_qkv_prequant(q, W[1][0], W[1][1], r, x.yq, x.ykv, M) : i8::try_dual_qkv_prequant(q, W[0][0], W[0][1], r, x.yq, x.ykv, M);
        return q6 ? k6::try_dual_qkv(q, W[1][0], W[1][1], x.cur, x.rows, x.yq, x.ykv, M) : i8::try_dual_qkv(q, W[0][0], W[0][1], x.cur, x.rows, x.yq, x.ykv, M);
    }
};
const int Ms[] = {17, 24, 32, 33, 64, 128, 159};

void gate(sycl::queue& q) {
    Rig t(q);
    const auto name = [](const char* w, int M) { return std::string(w) + " M=" + std::to_string(M); };
    for (int M = 13; M <= 159; ++M) check(t.parity(M), name("plain", M));
    // Many different maxima: with a correctly rounded 127 / max in the SPMD kernel, 8 of the first 12 calls fail.
    for (uint32_t s = 2; s < 32; ++s) { t.input(s * 100); check(t.parity(159), name("seeds", 159)); }
    // Rows with zero, subnormal, huge, Inf and NaN columns.
    const float bad[4] = {INFINITY, NAN, -INFINITY, 3e38f};
    q.parallel_for(sycl::range<1>(D), [f = t.f, s = t.s0](sycl::id<1> i) {
        f[1 * D + i] = 0.f; f[6 * D + i] *= 1e-39f; f[8 * D + i] *= 1e18f;
        for (int k = 0; k < 4; ++k) { s[(1 * 4 + k) * D + i] = 0.f; s[(6 * 4 + k) * D + i] *= 1e-39f; }
    });
    q.memcpy(t.f + 3 * D + 70, bad + 1, 4).wait();
    q.memcpy(t.f + 5 * D + 5119, bad, 4).wait();
    q.memcpy(t.f + 10 * D + 33, bad + 2, 4).wait();
    q.memcpy(t.f + 12 * D + 4000, bad + 3, 4).wait();
    q.memcpy(t.f + 16 * D + 1, bad + 1, 4).wait();
    q.wait();
    for (int M : Ms) check(t.parity(M), name("special", M));
    // Norm weights that push cur itself to the edges of the rounding rules: below 1e-30, subnormal, beyond 65504, Inf,
    // NaN, and exact ties. The weights are shared by all rows, so each edge is its own pass.
    struct Edge { const char* name; std::function<float(size_t)> w; };
    const Edge edges[] = {{"tiny", [](size_t) { return 3e-31f; }}, {"near 1e-30", [](size_t i) { return (1.f + uni(i, 3)) * 5e-31f; }},
                          {"subnormal", [](size_t) { return 1e-39f; }}, {"huge", [](size_t i) { return (1.f + uni(i, 3)) * 3e4f; }},
                          {"inf", [](size_t i) { return i == 4711 ? INFINITY : 1.f; }}, {"overflow", [](size_t) { return 3e38f; }},
                          {"nan", [](size_t i) { return i == 31 ? NAN : 1.f; }}, {"minus zero", [](size_t) { return -0.f; }}};
    t.input(1);
    q.wait();
    for (const auto& e : edges) {
        std::vector<float> w(D);
        for (size_t i = 0; i < size_t(D); ++i) w[i] = e.w(i);
        q.memcpy(t.norm, w.data(), D * 4).wait();
        for (int M : Ms) check(t.parity(M), name(e.name, M));
    }
    // Ties: constant |h| in a row makes cur = +-c * w[d], and w holds multiples of 1/2 up to 127, so v * (127 / max) hits
    // k + 1/2 exactly whenever c does not round. Rows get different c.
    {
        std::vector<float> w(D);
        for (size_t i = 0; i < size_t(D); ++i) w[i] = float(i % 255) * .5f * (i % 3 ? 1.f : -1.f);
        q.memcpy(t.norm, w.data(), D * 4);
        q.memset(t.s0, 0, size_t(MM) * 4 * D * 4);
        q.parallel_for(sycl::range<1>(MM * D), [f = t.f](sycl::id<1> i) { f[i] = float(1u << (i / D % 8)) * (i % 7 ? 1.f : -1.f); });
        q.wait();
        size_t ties = 0;
        for (int M : Ms) {
            check(t.parity(M), name("ties", M));
            const auto cur = t.rd(t.a[1].cur, size_t(M) * D);
            for (int m = 0; m < M; ++m) {
                float mx = 0;
                for (int d = 0; d < D; ++d) mx = std::max(mx, std::fabs(cur[size_t(m) * D + d]));
                for (int d = 0; d < D; ++d) { const float x = cur[size_t(m) * D + d] * (127.f / mx); ties += std::fabs(x - std::trunc(x)) == .5f; }
            }
        }
        printf("exact ties seen: %zu\n", ties);
        check(ties > 100000, "ties present");
    }
    // Refusals and the negative control.
    const auto r = t.rows(1, 32);
    const auto go = [&](int8_t* x, float* s, int M = 32) {
        auto& b = t.a[1];
        return hf_::try_combine_norm_mix(q, t.f, b.streams, t.post, t.comb, t.pre, t.norm, b.cur, t.fn, t.scale, t.base, b.opre, b.opost,
                                         b.ocomb, b.scr, size_t(MM) * 160 * 32, uint32_t(M), EPS, 1e-6f, 20, x, s);
    };
    const auto throws = [&](int8_t* x, float* s, int M = 32) { try { (void)go(x, s, M); } catch (const std::invalid_argument&) { return true; } return false; };
    check(throws(r.x, nullptr) && throws(nullptr, r.scale), "one buffer throws");
    check(!go(r.x + 16, r.scale) && !go(r.x, r.scale + 1), "misaligned declines");
    check(throws(reinterpret_cast<int8_t*>(t.a[1].cur), r.scale) && throws(r.x, t.a[1].scr) && throws(r.x, r.scale, 40), "overlap throws");
    check(!go(r.x, r.scale, 12) && !go(r.x, r.scale, 160), "M outside 13 .. 159 declines");
    t.input(1);
    check(t.parity(32), "parity again");
    const int8_t one = 1;
    q.memcpy(t.a[1].rows + 31 * D + 5119, &one, 1).wait();
    check(!t.eq(t.a[0].rows, t.a[1].rows, Rig::kRows), "negative control");
}

void qkv(sycl::queue& q) {
    Rig t(q);
    t.weights();
    for (bool q6 : {false, true})
        for (int M : Ms) {
            for (int i : {0, 1}) t.load(i, M);
            t.step(0, M, false); t.step(1, M, true);
            const bool ok = t.gemm(0, q6, M, false) && t.gemm(1, q6, M, true);
            q.wait_and_throw();
            check(ok && t.eq(t.a[0].yq, t.a[1].yq, size_t(M) * QL) && t.eq(t.a[0].ykv, t.a[1].ykv, size_t(M) * KV),
                  std::string(q6 ? "Q6_K" : "Q8_0_P") + " dual QKV M=" + std::to_string(M));
        }
    const auto r = t.rows(1, 32);
    auto& x = t.a[1];
    for (bool q6 : {false, true}) {
        const auto can = [&](const i8::Rows& s, const float* yq, int M) {
            return q6 ? k6::can_dual_qkv_prequant(q, t.W[1][0], t.W[1][1], s, yq, x.ykv, M) : i8::can_dual_qkv_prequant(q, t.W[0][0], t.W[0][1], s, yq, x.ykv, M);
        };
        check(can(r, x.yq, 32) && !can(r, x.yq, 16) && !can({r.x + 16, r.scale}, x.yq, 32) && !can({r.x, nullptr}, x.yq, 32) &&
              !can(r, reinterpret_cast<const float*>(r.x), 32), "can_dual_qkv_prequant");
    }
}

void abba(sycl::queue& q, bool chain) {
    Rig t(q);
    if (chain) t.weights();
    constexpr size_t N = (96u << 20) / 4;   // read-only eviction: no write-back is billed to the timed calls
    uint32_t *ev = t.get<uint32_t>(N), *sink = t.get<uint32_t>(16);
    q.memset(ev, 0, N * 4).wait();
    for (int i : {0, 1}) t.load(i, MM);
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
        for (int M : {17, 24, 32, 33, 48, 64, 96, 128, 129, 144, 159}) {
            const auto f0 = [&] { t.step(0, M, false); if (!chain) t.quant(0, M); else if (!t.gemm(0, q6, M, false)) throw std::runtime_error("declined"); };
            const auto f1 = [&] { t.step(1, M, true); if (chain && !t.gemm(1, q6, M, true)) throw std::runtime_error("declined"); };
            std::vector<double> a, b;
            time(f0); time(f1);
            for (int r = 0; r < 41; ++r) {
                a.push_back(time(f0)); b.push_back(time(f1)); b.push_back(time(f1)); a.push_back(time(f0));
            }
            printf("%-22s M=%-3d %7.1f -> %7.1f us  %.3fx\n", !chain ? "HC + quantize" : q6 ? "HC + dual QKV Q6_K" : "HC + dual QKV Q8_0_P", M, med(a), med(b), med(a) / med(b));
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
