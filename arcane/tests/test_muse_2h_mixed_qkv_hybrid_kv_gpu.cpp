// Muse Glimmer 1.5 on one B70, wave 2H: Q, K, V and an attention gate of another type in one launch, work-groups of 1, 2 or 4 threads on
// the head, and K/V that is FP16 in the layers with a sliding window and Q8_0 in the others (B70_MUSE_HYBRID_KV).
//   qkv      q8p::MixedSplitKernel against the separate launches with the same WK, bit for bit, and the launcher with its refusals
//   head     WN = 2 and 4 against 1 on 202048 x 6656 Q5_K, bit for bit
//   compact  launch_compact_muse_kv_path_hybrid against the launches for one format, every byte of the buffers, twins included
//   host     sizes of K/V and of snapshots, the choice per layer, the key of the host cache
//   sweep_*  splits of K and work-group widths. Each arm walks through at least 96 MiB of weights that differ, behind a flushed L2, and a
//            rate of 580 GB/s or more fails: then the weights did not come from the DRAM, or the bytes are counted wrongly
//
//   (no flag)    everything. The last line is GPU_MUSE_2H PASS or FAIL.
//   --only NAME  one stage     --no-bench     --rounds N   ABBA rounds per cell (default 5: ten times per arm)
// -DW2H_PARTS=<sum> builds some of it: 1 qkv, 2 head, 4 wo, 8 compact, 16 host.
// Compile with the flags of scripts/build.sh; the bit comparisons mean nothing with others. All data is synthetic.
#ifndef W2H_PARTS
#define W2H_PARTS 31
#endif
#if W2H_PARTS & 16
#include "../src/models/muse_glimmer_graph.hpp"
#endif
#include "../src/models/muse_glimmer_kq_int8.hpp"
#include "../src/models/muse_glimmer_q8p_int8.hpp"
#if W2H_PARTS & 8
#include "../src/models/gemma4_swa_kv_ring.hpp"
#include "../src/models/muse_glimmer_tree.hpp"
#endif

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#if defined(B70_SHARED_HOST_ONLY) || defined(B70_XE_LPG)
// Host-only CPU policy regression for #676: verifies mixed QKV row-bound and
// disjoint-vs-overlapping output layout rules for B70_MUSE_KQ_M32_SPLIT=1/0.
namespace {
int host_checks = 0, host_failures = 0;
void host_check(bool ok, const std::string& what) {
    ++host_checks;
    if (!ok) {
        ++host_failures;
        std::printf("FAIL %s\n", what.c_str());
    }
}
constexpr int kHostQ = 4096, kHostK = 256, kHostQkv = 4608, kHostGate = 4096;
bool spans_overlap(size_t a0, size_t a1, size_t b0, size_t b1) { return a0 < b1 && b0 < a1; }
bool layout_disjoint(int layout_m, int call_m) {
    // Mirrors qkv_mats(layout_m) + gate at layout_m*kQkv, checked with call_m-row writes.
    const size_t starts[4] = {0, size_t(layout_m) * kHostQ, size_t(layout_m) * (kHostQ + kHostK), size_t(layout_m) * kHostQkv};
    const size_t lens[4] = {size_t(call_m) * kHostQ, size_t(call_m) * kHostK, size_t(call_m) * kHostK, size_t(call_m) * kHostGate};
    for (int i = 0; i < 4; ++i)
        for (int j = i + 1; j < 4; ++j)
            if (spans_overlap(starts[i], starts[i] + lens[i], starts[j], starts[j] + lens[j])) return false;
    return true;
}
bool mixed_m_accepted(int m, bool m32_split, bool disjoint) {
    return disjoint && m >= 2 && m <= (m32_split ? 32 : 16);
}
} // namespace
int main() {
    // Old M=16-strided layout overlaps as soon as call_m > 16 (proving why #676 flagged it).
    host_check(layout_disjoint(16, 16), "M=16 layout disjoint for M=16");
    host_check(!layout_disjoint(16, 17), "M=16 layout overlaps at M=17");
    host_check(!layout_disjoint(16, 32), "M=16 layout overlaps at M=32");
    // Correctly sized layouts are disjoint for M=17, 32, and 33.
    for (int m : {17, 32, 33}) host_check(layout_disjoint(m, m), "correctly sized layout disjoint for M=" + std::to_string(m));
    // Default m32_split=1 accepts disjoint M=2..32 and refuses M<=1, M>=33, or overlapping M=17.
    host_check(mixed_m_accepted(16, true, true) && mixed_m_accepted(17, true, true) && mixed_m_accepted(32, true, true),
               "default m32_split=1 accepts disjoint M=16,17,32");
    host_check(!mixed_m_accepted(17, true, false), "default m32_split=1 still refuses overlapping M=17");
    for (int m : {-1, 0, 1, 33}) host_check(!mixed_m_accepted(m, true, true), "default m32_split=1 refuses M=" + std::to_string(m));
    // Rollback m32_split=0 accepts disjoint M=16 and refuses disjoint M=17, 32, 33.
    host_check(mixed_m_accepted(16, false, true), "rollback m32_split=0 accepts disjoint M=16");
    for (int m : {-1, 0, 1, 17, 32, 33}) host_check(!mixed_m_accepted(m, false, true), "rollback m32_split=0 refuses disjoint M=" + std::to_string(m));
    std::printf("HOST_MUSE_2H %s checks=%d failures=%d\n", host_failures ? "FAIL" : "PASS", host_checks, host_failures);
    return host_failures ? 1 : 0;
}
#else

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <functional>
#include <limits>
#include <stdexcept>
#include <thread>
#include <vector>
#include <sys/wait.h>
#include <unistd.h>

namespace mu = b70::muse;
namespace kq = b70::muse::kq;
namespace q8p = b70::muse::q8p;
using namespace b70;

namespace {
int checks = 0, failures = 0, stages = 0;
void check(bool ok, const std::string& what) {
    ++checks;
    if (ok) return;
    if (++failures <= 40) std::printf("FAIL %s\n", what.c_str());
}
template <class F>
void parallel(size_t n, F f) {
    const size_t threads = std::clamp<size_t>(std::thread::hardware_concurrency(), 1, 32);
    std::vector<std::thread> pool;
    for (size_t t = 0; t < threads; ++t)
        pool.emplace_back([=] { for (size_t i = t; i < n; i += threads) f(i); });
    for (auto& t : pool) t.join();
}
uint32_t mix(uint32_t v) {
    v = (v ^ (v >> 16)) * 0x7feb352du;
    v = (v ^ (v >> 15)) * 0x846ca68bu;
    return v ^ (v >> 16);
}
float uniform01(uint32_t v) { return (float(mix(v) >> 9) + 0.5f) * 0x1p-23f; }
float normal(uint32_t v) {
    return std::sqrt(-2.0f * std::log(uniform01(v * 2u + 1u))) * std::cos(6.2831853f * uniform01(v * 2u + 0x40000000u));
}
std::vector<float> normals(size_t n, uint32_t seed) {
    std::vector<float> v(n);
    float* const p = v.data();
    parallel(256, [=](size_t t) { for (size_t i = t * n / 256; i < (t + 1) * n / 256; ++i) p[i] = normal(mix(seed) + uint32_t(i)); });
    return v;
}

[[maybe_unused]] constexpr int kE = 6656, kWo = 4096, kQkv = 4608, kGate = 4096, kHead = 202048;
constexpr size_t kFlush = size_t(128) << 20;
struct Options {
    bool bench = true;
    int rounds = 5;
    std::string only;
};
template <class T>
struct Buffer {
    sycl::queue& q;
    T* p;
    size_t n;
    Buffer(sycl::queue& q, size_t n) : q(q), p(sycl::aligned_alloc_device<T>(64, n, q)), n(n) {
        if (!p) throw std::runtime_error("device allocation failed");
    }
    Buffer(const Buffer&) = delete;
    ~Buffer() { q.wait(); sycl::free(p, q); }
    void put(const std::vector<T>& v) {
        if (v.size() > n) throw std::logic_error("Buffer::put");
        q.memcpy(p, v.data(), v.size() * sizeof(T)).wait_and_throw();
    }
    std::vector<T> get(size_t count) const {
        std::vector<T> v(count);
        q.memcpy(v.data(), p, count * sizeof(T)).wait_and_throw();
        return v;
    }
};
template <class T>
bool same_bytes(const std::vector<T>& a, const std::vector<T>& b) { return a.size() == b.size() && !std::memcmp(a.data(), b.data(), a.size() * sizeof(T)); }
const char* type_name(uint32_t type) { return type == GGML_Q5_K ? "Q5_K" : type == GGML_Q6_K ? "Q6_K" : "Q8_0_P"; }
size_t weight_bytes(uint32_t type, int N, int K) { return type == GGML_Q8_0_P ? q8p::weight_bytes(N, K) : kq::weight_bytes(type, N, K); }
kq::Args int8_args(const kq::Mats& m, const void* scratch, int K, int M) {
    kq::Args a = kq::args(m, K, M);
    a.x = static_cast<const int8_t*>(scratch), a.scale = reinterpret_cast<const float*>(a.x + size_t(M) * K), a.pad = kq::pad32(M);
    return a;
}
[[maybe_unused]] kq::Mats one(uint32_t type, const uint8_t* w, float* y, int N) {
    kq::Mats m{.type = type};
    m.add(w, y, N);
    return m;
}

// ---- weights --------------------------------------------------------------------------------------------------------------
// Random bits with finite scales, in the layout that the kernels read: no two tiles alike, and nothing that the memory could compress.
// Written on the host, so a matrix is what these bytes mean at its place. A 16-row band is K / 256 tiles.
void fill(uint32_t type, uint8_t* p, size_t bytes, uint32_t seed) {
    parallel(bytes / 4096 + 1, [=](size_t c) {
        for (size_t i = c * 4096; i + 4 <= std::min(bytes, (c + 1) * 4096); i += 4) {
            uint32_t v = mix(seed * 0x9e3779b9u + uint32_t(i / 4)) ^ uint32_t(i >> 34);
            if (type == GGML_Q8_0_P) v &= 0xbfffbfffu;   // the scales lie anywhere, by the shape: FP16 without the top exponent bit
            std::memcpy(p + i, &v, 4);
        }
    });
    if (type == GGML_Q8_0_P) return;
    const size_t words = type == GGML_Q5_K ? kq::Q5::WORDS : kq::Q6::WORDS, tiles = bytes / (words * 4);
    parallel(tiles, [=](size_t t) {
        uint8_t* const tile = p + t * words * 4;
        for (int r = 0; r < 16; ++r) {
            const uint32_t s = mix(seed + uint32_t(t * 16) + uint32_t(r));
            const auto half = [&](uint32_t salt, bool sign) {   // 3.8e-4 .. 4e-3
                return uint16_t(0x0e00u + (mix(s ^ salt) & 0x0bffu) + (sign && (mix(s ^ salt) & 0x4000u) ? 0x8000u : 0u));
            };
            const uint16_t d[2] = {half(0x5555u, true), half(0x7777u, false)};
            if (type == GGML_Q5_K) std::memcpy(tile + r * 4, d, 4);           // dword 0 of the blocks: scale and minimum
            else std::memcpy(tile + 832 * 4 + r * 2, d, 2);                   // behind the 52 whole dwords
        }
    });
}
struct Pool {   // any run of bands is a matrix with this K
    uint32_t type;
    Buffer<uint8_t> w;
    Pool(sycl::queue& q, uint32_t type, size_t bytes, uint32_t seed) : type(type), w(q, (bytes + 63) / 64 * 64) {
        std::vector<uint8_t> h(w.n);
        fill(type, h.data(), h.size(), seed);
        w.put(h);
    }
};

// ---- timing ---------------------------------------------------------------------------------------------------------------
constexpr double kMostRate = 580.0;   // GB/s. The memory has 608
constexpr size_t kColdSet = size_t(96) << 20;
struct Arm {
    std::string name;
    std::function<void(int copy)> run;
};
[[maybe_unused]] void bench(sycl::queue& q, uint8_t* flush, const std::string& cell, const std::vector<Arm>& arms, int copies, size_t bytes, int rounds) {
    check(size_t(copies) * bytes >= kColdSet, cell + ": the working set is too small");
    const int n = int(arms.size());
    std::vector<std::vector<double>> t(n);
    for (int round = -1; round < rounds; ++round)
        for (int i = 0; i < 2 * n; ++i) {
            const int a = i < n ? i : 2 * n - 1 - i;
            q.memset(flush, 0x5a ^ (i & 63), kFlush).wait_and_throw();
            const auto start = std::chrono::steady_clock::now();
            for (int c = 0; c < copies; ++c) arms[a].run(c);
            q.wait_and_throw();
            if (round >= 0) t[a].push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count() / copies);
        }
    double first = 0;
    for (int a = 0; a < n; ++a) {
        auto& v = t[a];
        std::sort(v.begin(), v.end());
        const double us = (v[(v.size() - 1) / 2] + v[v.size() / 2]) / 2, rate = double(bytes) / us * 1e-3;
        if (!a) first = us;
        std::printf("BENCH %-26s %-12s %9.1f us %7.1f GB/s  x%.3f  (min %.1f)\n", cell.c_str(), arms[a].name.c_str(), us, rate, first / us, v.front());
        check(rate < kMostRate, cell + " " + arms[a].name + " reads faster than the memory: " + std::to_string(rate) + " GB/s");
    }
    std::fflush(stdout);
}
[[maybe_unused]] int copies_for(size_t bytes) { return int(std::max<size_t>(3, (kColdSet + bytes - 1) / bytes)); }

// The separate launch for one type, scales per 256 K, up to 16 rows.
template <class Q, int WK>
struct AloneOf { using type = kq::SplitKernel<Q, WK, 1, 1, false>; };
template <int WK>
struct AloneOf<q8p::Q80, WK> { using type = q8p::Q8SplitKernel<WK, 1>; };
template <class Q, int WK> using Alone = typename AloneOf<Q, WK>::type;
template <class Q> [[maybe_unused]] constexpr int kLiveWk(int width, int K) {   // what the launchers take
    if constexpr (Q::TYPE == GGML_Q8_0_P) return q8p::split_ks(width, K);
    else return kq::split_ks<Q>(K);
}
template <class Q>
[[maybe_unused]] void alone_live(sycl::queue& q, const kq::Mats& m, const void* act, int K, int M) {
    const kq::Args a = int8_args(m, act, K, M);
    const int wk = kLiveWk<Q>(m.width(), K);
    if (wk == 4) kq::submit<Alone<Q, 4>>(q, a, m.width());
    else if (wk == 3) kq::submit<Alone<Q, 3>>(q, a, m.width());
    else if (wk == 2) kq::submit<Alone<Q, 2>>(q, a, m.width());
    else kq::submit<Alone<Q, 1>>(q, a, m.width());
}

#if W2H_PARTS & 1
// ---- Q, K, V + gate --------------------------------------------------------------------------------------------------------
constexpr int kQ = 4096, kK = 256;   // V as K
kq::Mats qkv_mats(uint32_t type, const uint8_t* w, float* y, int M) {
    kq::Mats m{.type = type};
    m.add(w, y, kQ);
    m.add(w + weight_bytes(type, kQ, kE), y + size_t(M) * kQ, kK);
    m.add(w + weight_bytes(type, kQ + kK, kE), y + size_t(M) * (kQ + kK), kK);
    return m;
}
template <class A, class B, int WKA, int WKB>
void mixed(sycl::queue& q, const kq::Mats& ma, const kq::Mats& mb, const void* act, int M) {
    kq::Args a = int8_args(ma, act, kE, M);
    a.w3 = mb.w[0], a.y3 = mb.y[0], a.n3 = mb.n[0];
    q8p::submit_mixed<q8p::MixedSplitKernel<A, B, WKA, WKB>>(q, a);
}
// Every split under test, as (threads per 16 columns of Q, K, V; of the gate).
template <class F>
void each_split(F f) {
    f.template operator()<2, 2>(), f.template operator()<3, 3>(), f.template operator()<4, 4>();
    f.template operator()<4, 3>(), f.template operator()<4, 2>(), f.template operator()<2, 1>();
}
std::string split_name(int a, int b) { return "WK=" + std::to_string(a) + (a == b ? "" : ":" + std::to_string(b)); }
struct QkvData {
    Pool q8, q6, q5;
    Buffer<float> x, y;
    Buffer<uint8_t> act;
    explicit QkvData(sycl::queue& q)
        : q8(q, GGML_Q8_0_P, 3 * q8p::weight_bytes(kQkv, kE), 11), q6(q, GGML_Q6_K, 4 * kq::weight_bytes(GGML_Q6_K, kQkv, kE), 12),
          q5(q, GGML_Q5_K, 5 * kq::weight_bytes(GGML_Q5_K, kGate, kE), 13),
          x(q, size_t(33) * kE), y(q, size_t(33) * (kQkv + kGate)), act(q, kq::scratch_bytes(33, kE)) { x.put(normals(x.n, 41)); }
    const Pool& of(uint32_t type) const { return type == GGML_Q8_0_P ? q8 : type == GGML_Q6_K ? q6 : q5; }
};
double rel_l2(const std::vector<float>& a, const std::vector<float>& b, double& most) {
    double d2 = 0, n2 = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = double(a[i]) - b[i];
        d2 += d * d, n2 += double(b[i]) * b[i], most = std::max(most, std::fabs(d));
    }
    return std::sqrt(d2 / n2);
}
template <class A, class B>
void qkv_parity(sycl::queue& q, QkvData& s) {
    const std::string pair = std::string(type_name(A::TYPE)) + " + " + type_name(B::TYPE);
    double worst = 0, most = 0;
    for (int M : {2, 7, 8, 9, 10, 15, 16}) {
        const size_t n = size_t(M) * (kQkv + kGate);
        const kq::Mats ma = qkv_mats(A::TYPE, s.of(A::TYPE).w.p, s.y.p, M);
        const kq::Mats mb = one(B::TYPE, s.of(B::TYPE).w.p, s.y.p + size_t(M) * kQkv, kGate);
        const auto run = [&](auto&& f) {
            q.memset(s.y.p, 0xff, s.y.n * 4);
            f();
            return s.y.get(s.y.n);   // also what lies behind the rows
        };
        kq::launch_quant(q, s.x.p, s.act.p, M, kE);
        const auto live = run([&] { alone_live<A>(q, ma, s.act.p, kE, M), alone_live<B>(q, mb, s.act.p, kE, M); });
        check(std::all_of(live.begin(), live.begin() + long(n), [](float v) { return std::isfinite(v); }), pair + " finite");
        std::vector<float> locked;
        each_split([&]<int WKA, int WKB>() {
            const auto want = run([&] {
                kq::submit<Alone<A, WKA>>(q, int8_args(ma, s.act.p, kE, M), kQkv);
                kq::submit<Alone<B, WKB>>(q, int8_args(mb, s.act.p, kE, M), kGate);
            });
            const auto got = run([&] { mixed<A, B, WKA, WKB>(q, ma, mb, s.act.p, M); });
            check(same_bytes(got, want), pair + " " + split_name(WKA, WKB) + " M=" + std::to_string(M) + " against separate launches");
            const std::vector<float> g(got.begin(), got.begin() + long(n)), l(live.begin(), live.begin() + long(n));
            const double e = rel_l2(g, l, most);
            worst = std::max(worst, e);
            check(e < 1e-6, pair + " " + split_name(WKA, WKB) + " M=" + std::to_string(M) + " relL2 to the live splits " + std::to_string(e));
            constexpr q8p::MixedKs ks = q8p::mixed_ks(A::TYPE, B::TYPE);
            if (WKA == ks.a && WKB == ks.b) locked = got;
        });
        check(locked.empty() == !q8p::mixed_ks(A::TYPE, B::TYPE), pair + ": the split of the launcher is among these");
        if (locked.empty()) continue;
        for (bool same : {false, true}) {   // with same, x must not be read
            if (!same) q.memset(s.act.p, 0x77, s.act.n);
            bool took = false;
            const auto got = run([&] { took = q8p::try_mixed_int8(q, ma, mb, same ? nullptr : s.x.p, s.act.p, s.act.n, kE, M, same); });
            check(took && same_bytes(got, locked), pair + " launcher M=" + std::to_string(M) + (same ? " on the same rows" : ""));
        }
    }
    std::printf("NUM  %s: against the splits of the separate launches relL2 <= %.2e, max abs %.2e\n", pair.c_str(), worst, most);
}
void qkv_refusals(sycl::queue& q, QkvData& s) {
    const int M = 16;
    const kq::Mats a0 = qkv_mats(GGML_Q6_K, s.q6.w.p, s.y.p, M), b0 = one(GGML_Q5_K, s.q5.w.p, s.y.p + size_t(M) * kQkv, kGate);
    const auto ok = [&](const kq::Mats& a, const kq::Mats& b, const float* x, const void* act, size_t cap, int K, int m, bool same) {
        return q8p::mixed_qkv_ok(q, a, b, x, act, cap, K, m, same);
    };
    const auto takes = [&](const kq::Mats& a, const kq::Mats& b, bool same = false) { return ok(a, b, s.x.p, s.act.p, s.act.n, kE, M, same); };
    const auto with = [](kq::Mats m, auto f) { f(m); return m; };
    check(takes(a0, b0) && takes(a0, b0, true), "the shape of the model is taken");
    // Preserve overlap rejection explicitly: M=16-strided a0/b0 overlaps at M=17 and M=32.
    for (int m : {17, 32}) check(!ok(a0, b0, s.x.p, s.act.p, s.act.n, kE, m, false), "M=16-strided layout overlap at M=" + std::to_string(m) + " refused");
    // Row-bound refusals on properly sized disjoint layouts (M=-1, 0, 1, 33).
    for (int m : {-1, 0, 1}) check(!ok(a0, b0, s.x.p, s.act.p, s.act.n, kE, m, false), "M=" + std::to_string(m) + " refused");
    {
        const kq::Mats a33 = qkv_mats(GGML_Q6_K, s.q6.w.p, s.y.p, 33), b33 = one(GGML_Q5_K, s.q5.w.p, s.y.p + size_t(33) * kQkv, kGate);
        check(!ok(a33, b33, s.x.p, s.act.p, s.act.n, kE, 33, false), "disjoint M=33 refused");
    }
    for (int K : {0, 128, kE + 32, 32768 + 256}) check(!ok(a0, b0, s.x.p, s.act.p, s.act.n, K, M, false), "K=" + std::to_string(K) + " refused");
    check(ok(a0, b0, s.x.p, s.act.p, s.act.n, 768, M, false), "K=768 accepted for Q6_K+Q5_K");
    check(ok(a0, b0, s.x.p, s.act.p, kq::scratch_bytes(M, kE), kE, M, false) && !ok(a0, b0, s.x.p, s.act.p, kq::scratch_bytes(M, kE) - 1, kE, M, false), "scratch size");
    for (int i : {0, 1, 2}) {
        check(!takes(with(a0, [=](auto& m) { m.w[i] += 32; }), b0), "unaligned weights");
        check(!takes(with(a0, [=](auto& m) { m.y[i] += 1; }), b0), "unaligned output");
        check(!takes(with(a0, [=](auto& m) { m.w[i] = nullptr; }), b0) && !takes(with(a0, [=](auto& m) { m.y[i] = nullptr; }), b0), "null pointer");
        check(!takes(with(a0, [=](auto& m) { m.n[i] += 8; }), b0), "width of A no multiple of 16");
    }
    check(!takes(a0, with(b0, [](auto& m) { m.n[0] -= 8; })), "width of B no multiple of 16");
    {
        const q8p::MixedKs ks = q8p::mixed_ks(GGML_Q6_K, GGML_Q5_K);
        const int ca = ks.threads() / ks.a, cb = ks.threads() / ks.b;
        check(takes(with(a0, [](auto& m) { m.n[2] -= 16; }), b0) == (ca == 1) && takes(a0, with(b0, [](auto& m) { m.n[0] -= 16; })) == (cb == 1), "whole work-groups");
    }
    check(!takes(a0, with(b0, [](auto& m) { m.w[0] += 32; })) && !takes(a0, with(b0, [](auto& m) { m.y[0] += 1; })), "unaligned B");
    check(!ok(a0, b0, s.x.p + 1, s.act.p, s.act.n, kE, M, false) && !ok(a0, b0, nullptr, s.act.p, s.act.n, kE, M, false) && ok(a0, b0, nullptr, s.act.p, s.act.n, kE, M, true), "x");
    check(!ok(a0, b0, s.x.p, s.act.p + 32, s.act.n - 32, kE, M, false) && !ok(a0, b0, s.x.p, nullptr, s.act.n, kE, M, true), "scratch pointer");
    // Overlaps
    check(!takes(with(a0, [](auto& m) { m.y[1] = m.y[0] + 16; }), b0), "two outputs of A");
    check(!takes(a0, with(b0, [&](auto& m) { m.y[0] = a0.y[2]; })), "an output of A and that of B");
    auto* const in_q6 = reinterpret_cast<float*>(s.q6.w.p + 4096);
    auto* const in_q5 = reinterpret_cast<float*>(s.q5.w.p + 4096);
    check(!takes(with(a0, [=](auto& m) { m.y[2] = in_q6; }), b0) && !takes(with(a0, [=](auto& m) { m.y[2] = in_q5; }), b0), "an output of A in weights");
    check(!takes(a0, with(b0, [=](auto& m) { m.y[0] = in_q6; })) && !takes(a0, with(b0, [=](auto& m) { m.y[0] = in_q5; })), "the output of B in weights");
    for (bool same : {false, true}) {
        check(!ok(a0, b0, s.x.p, s.q6.w.p + 4096, s.act.n, kE, M, same) && !ok(a0, b0, s.x.p, s.q5.w.p + 4096, s.act.n, kE, M, same), "the scratch in weights");
        check(!ok(a0, b0, s.x.p, s.y.p, s.act.n, kE, M, same), "the scratch in an output");
    }
    check(!ok(a0, b0, s.x.p, s.x.p, s.act.n, kE, M, false) && ok(a0, b0, s.x.p, s.x.p, s.act.n, kE, M, true), "the scratch on x: only where x is not read");
    check(!ok(a0, b0, s.y.p, s.act.p, s.act.n, kE, M, false) && ok(a0, b0, s.y.p, s.act.p, s.act.n, kE, M, true), "x in an output: only where x is not read");
    // Lists
    check(!takes(kq::Mats{.type = GGML_Q6_K}, b0) && !takes(a0, kq::Mats{.type = GGML_Q5_K}), "an empty side");
    check(!takes(with(a0, [&](auto& m) { m.add(s.q6.w.p, s.y.p, 16); }), b0) && !takes(a0, with(b0, [&](auto& m) { m.add(s.q5.w.p, s.y.p, 16); })), "too many matrices");
    const uint32_t types[] = {GGML_Q8_0_P, GGML_Q6_K, GGML_Q5_K, GGML_Q8_0, GGML_Q4_K};
    for (uint32_t a : types)
        for (uint32_t b : types) {
            const bool pair = (a == GGML_Q8_0_P && (b == GGML_Q6_K || b == GGML_Q5_K)) || (a == GGML_Q6_K && b == GGML_Q5_K);
            const auto ma = with(a0, [=](auto& m) { m.type = a; });
            const auto mb = with(b0, [=](auto& m) { m.type = b; });
            check(takes(ma, mb) == (pair && bool(q8p::mixed_ks(a, b))), "types " + std::to_string(a) + " + " + std::to_string(b));
        }
    sycl::queue loose(q.get_context(), q.get_device());
    check(!q8p::mixed_qkv_ok(loose, a0, b0, s.x.p, s.act.p, s.act.n, kE, M, false) && !q8p::try_mixed_int8(loose, a0, b0, s.x.p, s.act.p, s.act.n, kE, M, false), "an out-of-order queue");
    // Nothing is submitted by a refusal: outputs and rounded rows stay (tested on disjoint M=33).
    {
        const kq::Mats a33 = qkv_mats(GGML_Q6_K, s.q6.w.p, s.y.p, 33), b33 = one(GGML_Q5_K, s.q5.w.p, s.y.p + size_t(33) * kQkv, kGate);
        q.memset(s.y.p, 0x11, s.y.n * 4), q.memset(s.act.p, 0x22, s.act.n);
        check(!q8p::try_mixed_int8(q, a33, b33, s.x.p, s.act.p, s.act.n, kE, 33, false), "launcher refuses disjoint M=33");
        const auto y = s.y.get(s.y.n);
        const auto act = s.act.get(s.act.n);
        check(std::all_of(y.begin(), y.end(), [](float v) { return sycl::bit_cast<uint32_t>(v) == 0x11111111u; }) &&
              std::all_of(act.begin(), act.end(), [](uint8_t v) { return v == 0x22; }), "a refusal writes nothing");
    }
}

// Separate-process B70_MUSE_KQ_M32_SPLIT regime child (#676): m32_split_env() caches env on first use.
int run_qkv_m32_child(bool expect_m32) {
    try {
        sycl::queue q(sycl::gpu_selector_v,
                      [](sycl::exception_list l) { for (auto& e : l) std::rethrow_exception(e); },
                      sycl::property::queue::in_order{});
        QkvData s(q);
        check(kq::m32_split_env() == expect_m32, "child kq::m32_split_env() matches B70_MUSE_KQ_M32_SPLIT");
        check(q8p::mixed_rows() == (expect_m32 ? 32 : 16), "child q8p::mixed_rows() matches regime");
        const std::string tag = std::string("qkv_m32(M32_SPLIT=") + (expect_m32 ? "1" : "0") + ")";

        // Disjoint M=16 must succeed in both default=1 and rollback=0.
        {
            const kq::Mats a16 = qkv_mats(GGML_Q6_K, s.q6.w.p, s.y.p, 16), b16 = one(GGML_Q5_K, s.q5.w.p, s.y.p + size_t(16) * kQkv, kGate);
            check(q8p::mixed_qkv_ok(q, a16, b16, s.x.p, s.act.p, s.act.n, kE, 16, false), tag + " disjoint M=16 accepted");
            check(q8p::try_mixed_int8(q, a16, b16, s.x.p, s.act.p, s.act.n, kE, 16, false), tag + " disjoint M=16 launched");
            const auto y16 = s.y.get(size_t(16) * (kQkv + kGate));
            check(std::all_of(y16.begin(), y16.end(), [](float v) { return std::isfinite(v); }), tag + " M=16 finite");
        }
        // Overlapping M=16-strided layout at M=17 must be refused in BOTH regimes.
        {
            const kq::Mats a16 = qkv_mats(GGML_Q6_K, s.q6.w.p, s.y.p, 16), b16 = one(GGML_Q5_K, s.q5.w.p, s.y.p + size_t(16) * kQkv, kGate);
            check(!q8p::mixed_qkv_ok(q, a16, b16, s.x.p, s.act.p, s.act.n, kE, 17, false), tag + " overlapping M=17 refused");
        }
        // Disjoint M=17 and M=32: accepted with exact parity when M32_SPLIT=1; refused with 0 writes when M32_SPLIT=0.
        for (int m : {17, 32}) {
            const kq::Mats am = qkv_mats(GGML_Q6_K, s.q6.w.p, s.y.p, m), bm = one(GGML_Q5_K, s.q5.w.p, s.y.p + size_t(m) * kQkv, kGate);
            check(q8p::mixed_qkv_ok(q, am, bm, s.x.p, s.act.p, s.act.n, kE, m, false) == expect_m32,
                  tag + " disjoint M=" + std::to_string(m) + (expect_m32 ? " accepted" : " refused"));
            if (expect_m32) {
                kq::launch_quant(q, s.x.p, s.act.p, m, kE);
                q.memset(s.y.p, 0xff, s.y.n * 4);
                kq::Args a = int8_args(am, s.act.p, kE, m);
                a.w3 = bm.w[0], a.y3 = bm.y[0], a.n3 = bm.n[0];
                q8p::submit_mixed<q8p::MixedSplitKernel<kq::Q6, kq::Q5, 3, 3, 4>>(q, a);
                const auto want = s.y.get(s.y.n);
                const size_t n = size_t(m) * (kQkv + kGate);
                check(std::all_of(want.begin(), want.begin() + long(n), [](float v) { return std::isfinite(v); }),
                      tag + " disjoint M=" + std::to_string(m) + " finite");
                for (bool same : {false, true}) {
                    if (!same) q.memset(s.act.p, 0x77, s.act.n);
                    q.memset(s.y.p, 0xff, s.y.n * 4);
                    const bool took = q8p::try_mixed_int8(q, am, bm, same ? nullptr : s.x.p, s.act.p, s.act.n, kE, m, same);
                    check(took && same_bytes(s.y.get(s.y.n), want),
                          tag + " disjoint M=" + std::to_string(m) + (same ? " same=true" : " same=false") + " exact parity");
                }
            } else {
                q.memset(s.y.p, 0x11, s.y.n * 4), q.memset(s.act.p, 0x22, s.act.n);
                check(!q8p::try_mixed_int8(q, am, bm, s.x.p, s.act.p, s.act.n, kE, m, false),
                      tag + " rollback refuses disjoint M=" + std::to_string(m));
                const auto y = s.y.get(s.y.n);
                const auto act = s.act.get(s.act.n);
                check(std::all_of(y.begin(), y.end(), [](float v) { return sycl::bit_cast<uint32_t>(v) == 0x11111111u; }) &&
                      std::all_of(act.begin(), act.end(), [](uint8_t v) { return v == 0x22; }),
                      tag + " rollback M=" + std::to_string(m) + " writes nothing");
            }
        }
        // Disjoint M=33 must be refused with 0 writes in BOTH regimes.
        {
            const kq::Mats a33 = qkv_mats(GGML_Q6_K, s.q6.w.p, s.y.p, 33), b33 = one(GGML_Q5_K, s.q5.w.p, s.y.p + size_t(33) * kQkv, kGate);
            q.memset(s.y.p, 0x11, s.y.n * 4), q.memset(s.act.p, 0x22, s.act.n);
            check(!q8p::mixed_qkv_ok(q, a33, b33, s.x.p, s.act.p, s.act.n, kE, 33, false) &&
                  !q8p::try_mixed_int8(q, a33, b33, s.x.p, s.act.p, s.act.n, kE, 33, false),
                  tag + " disjoint M=33 refused");
            const auto y = s.y.get(s.y.n);
            const auto act = s.act.get(s.act.n);
            check(std::all_of(y.begin(), y.end(), [](float v) { return sycl::bit_cast<uint32_t>(v) == 0x11111111u; }) &&
                  std::all_of(act.begin(), act.end(), [](uint8_t v) { return v == 0x22; }),
                  tag + " disjoint M=33 writes nothing");
        }
        std::printf("QKV_M32_CHILD M32_SPLIT=%d checks=%d failures=%d\n", int(expect_m32), checks, failures);
        std::fflush(stdout);
        return failures ? 1 : 0;
    } catch (const std::exception& e) {
        std::printf("FAIL qkv_m32 child exception: %s\n", e.what());
        std::fflush(stdout);
        return 2;
    }
}

void qkv_m32_regime_matrix() {
    char exe_buf[4096];
    const ssize_t n = ::readlink("/proc/self/exe", exe_buf, sizeof(exe_buf) - 1);
    if (n <= 0) {
        check(false, "readlink /proc/self/exe for qkv_m32_regime_matrix");
        return;
    }
    exe_buf[n] = '\0';
    const std::string exe = exe_buf;
    for (int m32 : {1, 0}) {
        std::vector<std::string> env_strings;
        for (char** e = environ; *e; ++e) {
            const std::string s = *e;
            if (s.rfind("B70_MUSE_KQ_M32_SPLIT=", 0) == 0) continue;
            env_strings.push_back(s);
        }
        env_strings.push_back("B70_MUSE_KQ_M32_SPLIT=" + std::to_string(m32));
        std::vector<char*> envp;
        for (auto& s : env_strings) envp.push_back(s.data());
        envp.push_back(nullptr);
        std::string flag = "--qkv-m32-child", arg = std::to_string(m32);
        char* cargv[] = {const_cast<char*>(exe.c_str()), flag.data(), arg.data(), nullptr};
        std::fflush(stdout);
        const pid_t pid = ::fork();
        if (pid == 0) {
            ::execve(exe.c_str(), cargv, envp.data());
            _exit(127);
        }
        if (pid < 0) {
            check(false, "fork failed for qkv_m32_child=" + arg);
            continue;
        }
        int status = 0;
        pid_t w;
        do { w = ::waitpid(pid, &status, 0); } while (w < 0 && errno == EINTR);
        check(w == pid && WIFEXITED(status) && WEXITSTATUS(status) == 0,
              "qkv_m32 child passed for B70_MUSE_KQ_M32_SPLIT=" + arg);
    }
}
template <class A, class B>
void qkv_sweep(sycl::queue& q, const Options& o, uint8_t* flush, QkvData& s) {
    const int M = 16;
    const size_t wa = weight_bytes(A::TYPE, kQkv, kE), wb = weight_bytes(B::TYPE, kGate, kE);
    kq::launch_quant(q, s.x.p, s.act.p, M, kE);
    const auto ma = [&](int c) { return qkv_mats(A::TYPE, s.of(A::TYPE).w.p + size_t(c) * wa, s.y.p, M); };
    const auto mb = [&](int c) { return one(B::TYPE, s.of(B::TYPE).w.p + size_t(c) * wb, s.y.p + size_t(M) * kQkv, kGate); };
    std::vector<Arm> arms{{"separate", [&](int c) { alone_live<A>(q, ma(c), s.act.p, kE, M), alone_live<B>(q, mb(c), s.act.p, kE, M); }}};
    each_split([&]<int WKA, int WKB>() { arms.push_back({"fused " + split_name(WKA, WKB), [&](int c) { mixed<A, B, WKA, WKB>(q, ma(c), mb(c), s.act.p, M); }}); });
    const int copies = int(std::min(s.of(A::TYPE).w.n / wa, s.of(B::TYPE).w.n / wb));
    bench(q, flush, std::string(type_name(A::TYPE)) + " qkv + " + type_name(B::TYPE) + " gate", arms, copies, wa + wb, o.rounds);
}
template <class F>
void each_pair(F f) {
    f.template operator()<q8p::Q80, kq::Q6>(), f.template operator()<q8p::Q80, kq::Q5>(), f.template operator()<kq::Q6, kq::Q5>();
}
#endif

#if W2H_PARTS & 2
// ---- head -----------------------------------------------------------------------------------------------------------------
struct HeadData {
    Pool w;
    Buffer<float> x, y;
    Buffer<uint8_t> act;
    explicit HeadData(sycl::queue& q)
        : w(q, GGML_Q5_K, kq::weight_bytes(GGML_Q5_K, kHead, kE), 21), x(q, size_t(32) * kE), y(q, size_t(32) * kHead), act(q, kq::scratch_bytes(32, kE)) { x.put(normals(x.n, 42)); }
};
void head_parity(sycl::queue& q, HeadData& s) {
    for (int M : {2, 8, 11, 16, 17, 32}) {
        const kq::Mats m = one(GGML_Q5_K, s.w.w.p, s.y.p, kHead);
        kq::launch_quant(q, s.x.p, s.act.p, M, kE);
        const auto run = [&](auto&& f) {
            q.memset(s.y.p, 0xff, s.y.n * 4);
            f();
            return s.y.get(s.y.n);
        };
        const auto want = run([&] { kq::submit_head<kq::Q5, 1>(q, int8_args(m, s.act.p, kE, M), kHead); });
        check(std::all_of(want.begin(), want.begin() + long(size_t(M) * kHead), [](float v) { return std::isfinite(v); }), "head finite");
        check(same_bytes(run([&] { kq::submit_head<kq::Q5, 2>(q, int8_args(m, s.act.p, kE, M), kHead); }), want), "head WN=2 M=" + std::to_string(M));
        check(same_bytes(run([&] { kq::submit_head<kq::Q5, 4>(q, int8_args(m, s.act.p, kE, M), kHead); }), want), "head WN=4 M=" + std::to_string(M));
        bool took = false;
        check(same_bytes(run([&] { took = kq::try_int8(q, m, s.x.p, s.act.p, s.act.n, kE, M, false, false); }), want) && took, "head launcher M=" + std::to_string(M));
    }
}
void head_choice() {
    check(kq::parse_head_wn(nullptr) == 0 && kq::parse_head_wn("") == 0 && kq::parse_head_wn("0") == 0 && kq::parse_head_wn("1") == 1 &&
          kq::parse_head_wn("2") == 2 && kq::parse_head_wn("4") == 4, "B70_MUSE_KQ_HEAD_WN");
    for (const char* v : {"3", "8", "-1", "22", "4x", "auto", " 2"}) check(kq::parse_head_wn(v) == 0, std::string("B70_MUSE_KQ_HEAD_WN=") + v + " is the default");
    for (int wn : {2, 4}) {
        for (int M : {2, 16, 32}) check(kq::head_wn(wn, 1, false, kHead, M) == wn, "the head takes WN");
        for (int M : {1, 33, 512}) check(kq::head_wn(wn, 1, false, kHead, M) == 1, "not for this M");
        check(kq::head_wn(wn, 2, false, kHead, 16) == 1 && kq::head_wn(wn, 1, true, kHead, 16) == 1, "one matrix, no gate / up");
        check(kq::head_wn(wn, 1, false, kHead + 16, 16) == 1 && kq::head_wn(wn, 1, false, 65536 - 64, 16) == 1, "whole work-groups of a wide matrix");
    }
    check(kq::head_wn(4, 1, false, kHead + 32, 16) == 1 && kq::head_wn(2, 1, false, kHead + 32, 16) == 2, "a width that 32 divides and 64 does not");
    check(kq::head_wn(1, 1, false, kHead, 16) == 1 && kq::head_wn(0, 1, false, kHead, 16) == kq::kHeadWn, "1 is the old launch, 0 the default");
}
void head_sweep(sycl::queue& q, const Options& o, uint8_t* flush, HeadData& s) {
    for (int M : {16, 8}) {
        kq::launch_quant(q, s.x.p, s.act.p, M, kE);
        std::vector<Arm> arms;
        const auto add = [&]<int WN>() {
            arms.push_back({"WN=" + std::to_string(WN), [&, M](int) { kq::submit_head<kq::Q5, WN>(q, int8_args(one(GGML_Q5_K, s.w.w.p, s.y.p, kHead), s.act.p, kE, M), kHead); }});
        };
        add.template operator()<1>(), add.template operator()<2>(), add.template operator()<4>();
        bench(q, flush, "Q5_K head M=" + std::to_string(M), arms, 1, s.w.w.n, o.rounds);
    }
}
#endif

#if W2H_PARTS & 4
// ---- wo -------------------------------------------------------------------------------------------------------------------
template <class Q>
void wo_sweep(sycl::queue& q, const Options& o, uint8_t* flush) {
    const int M = 16;
    const size_t bytes = weight_bytes(Q::TYPE, kE, kWo);
    const int copies = copies_for(bytes);
    const Pool w(q, Q::TYPE, size_t(copies) * bytes, 31);
    Buffer<float> x(q, size_t(M) * kWo), y(q, size_t(M) * kE);
    Buffer<uint8_t> act(q, kq::scratch_bytes(M, kWo));
    x.put(normals(x.n, 43));
    kq::launch_quant(q, x.p, act.p, M, kWo);
    std::vector<Arm> arms;
    std::vector<std::vector<float>> out;
    const auto add = [&]<int WK>() {
        const auto run = [&](int c) { kq::submit<Alone<Q, WK>>(q, int8_args(one(Q::TYPE, w.w.p + size_t(c) * bytes, y.p, kE), act.p, kWo, M), kE); };
        run(0);
        out.push_back(y.get(y.n));
        arms.push_back({"WK=" + std::to_string(WK) + (WK == kLiveWk<Q>(kE, kWo) ? " live" : ""), run});
    };
    add.template operator()<1>(), add.template operator()<2>(), add.template operator()<3>(), add.template operator()<4>();
    for (const auto& v : out) {
        double d2 = 0, n2 = 0;
        for (size_t i = 0; i < v.size(); ++i) d2 += std::pow(double(v[i]) - out[0][i], 2), n2 += std::pow(double(out[0][i]), 2);
        check(std::sqrt(d2 / n2) < 1e-6, std::string(type_name(Q::TYPE)) + " wo: a split of K changes more than the order of the sums");
    }
    bench(q, flush, std::string(type_name(Q::TYPE)) + " wo", arms, copies, bytes, o.rounds);
}
#endif

#if W2H_PARTS & 8
// ---- K/V paths ------------------------------------------------------------------------------------------------------------
void compact_tests(sycl::queue& q) {
    constexpr int kLayers = 6, kHeads = 2, kDim = kHeads * 128, kWindow = 2048, kCap = 4096, kCtx = 9000;
    using Desc = mu::MuseLayerKvDesc;
    // Layers 0, 1, 3 and 4 slide, 2 and 5 are global. Two sets of buffers with the same bytes: `a` for the hybrid launch, `b` for the others.
    const auto global = [](int l) { return l % 3 == 2; };
    const auto rows = [&](int l) { return size_t(global(l) ? kCtx : 2 * kCap); };
    size_t bytes = 0;
    std::vector<size_t> at;   // six planes per layer; the absent ones are empty
    for (int l = 0; l < kLayers; ++l) {
        const size_t v = rows(l) * kDim;
        const size_t plane[6] = {global(l) ? 0 : v * 2, global(l) ? 0 : v * 2, global(l) ? v : 0, global(l) ? v / 16 : 0, global(l) ? v : 0, global(l) ? v / 16 : 0};
        for (size_t n : plane) at.push_back(n ? bytes : SIZE_MAX), bytes += (n + 63) / 64 * 64;
    }
    std::vector<uint8_t> init(bytes);
    uint8_t* const h = init.data();
    parallel(bytes / 4096 + 1, [=](size_t c) { for (size_t i = c * 4096; i < std::min(bytes, (c + 1) * 4096); ++i) h[i] = uint8_t(mix(uint32_t(i)) >> 11); });
    Buffer<uint8_t> a(q, bytes), b(q, bytes);
    const auto descs = [&](uint8_t* base, int keep) {   // keep: -1 all, 0 the sliding ones, 1 the global ones
        std::vector<Desc> d;
        for (int l = 0; l < kLayers; ++l) {
            if (keep >= 0 && global(l) != bool(keep)) continue;
            const auto p = [&](int i) { return at[size_t(l * 6 + i)] == SIZE_MAX ? nullptr : base + at[size_t(l * 6 + i)]; };
            d.push_back({reinterpret_cast<sycl::half*>(p(0)), reinterpret_cast<sycl::half*>(p(1)), reinterpret_cast<int8_t*>(p(2)), reinterpret_cast<sycl::half*>(p(3)),
                         reinterpret_cast<int8_t*>(p(4)), reinterpret_cast<sycl::half*>(p(5)), global(l) ? 0 : kWindow});
            check(mu::kv_desc_ok(d.back(), global(l)) && !mu::kv_desc_ok(d.back(), !global(l)), "the format of a layer's buffers");
        }
        return d;
    };
    const auto ha = descs(a.p, -1), hs = descs(b.p, 0), hg = descs(b.p, 1);
    Buffer<Desc> da(q, ha.size()), ds(q, hs.size()), dg(q, hg.size());
    da.put(ha), ds.put(hs), dg.put(hg);
    const std::vector<std::vector<int>> paths = {{0, 1}, {0, 2, 3, 7}, {0, 1, 2, 5, 9, 15}, {0, 3, 9, 17, 30, 31}, {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15}, {0}};
    size_t moved = 0;
    // ring_pos past cap: the twin lies below. kCap - 3 and kCap + 2045: the rows cross the middle, and the end of the live window.
    for (int pos : {5, kCap - 3, kCap + 1, kCap + kWindow - 4, kCap + kWindow + 1, 8900})
        for (const auto& path : paths) {
            const int ring_pos = pos - gemma4_ring::ring_shift(pos, kWindow, kCap), n = int(path.size());
            a.put(init), b.put(init);
            mu::launch_compact_muse_kv_path_hybrid(q, da.p, int(ha.size()), kHeads, pos, ring_pos, kCap, path.data(), n);
            mu::launch_compact_muse_kv_path<false>(q, ds.p, int(hs.size()), kHeads, pos, ring_pos, kCap, path.data(), n);
            mu::launch_compact_muse_kv_path<true>(q, dg.p, int(hg.size()), kHeads, pos, ring_pos, kCap, path.data(), n);
            const auto got = a.get(bytes), want = b.get(bytes);
            const std::string name = "compact pos=" + std::to_string(pos) + " rows=" + std::to_string(n) + " last=" + std::to_string(path.back());
            check(same_bytes(got, want), name + " against one launch per format");
            const bool still = same_bytes(got, init), identity = path.back() == n - 1;
            if (identity && n > 1) continue;   // rows stay, their twins are written
            check(still == (n == 1), name + " moves rows");
            // The definition itself, on the host: K of the first sliding layer with its twin, and scales of K of the first global one.
            bool ok = true;
            for (int j = 1; j < n; ++j) {
                const size_t row = size_t(kDim) * 2, src = size_t(ring_pos + path[size_t(j)]) * row, dst = size_t(ring_pos + j);
                for (size_t to : {dst, dst < size_t(kCap) ? dst + kCap : dst - kCap}) ok = ok && !std::memcmp(&got[at[0] + to * row], &init[at[0] + src], row);
                const size_t sc = kDim / 16;
                ok = ok && !std::memcmp(&got[at[2 * 6 + 3] + size_t(pos + j) * sc], &init[at[2 * 6 + 3] + size_t(pos + path[size_t(j)]) * sc], sc);
                ++moved;
            }
            check(ok, name + " by definition");
        }
    std::printf("NUM  compact: %zu rows checked by definition, all %zu bytes by memcmp\n", moved, bytes);
    Desc bad = ha[2];
    bad.k_sc = nullptr;
    check(!mu::kv_desc_ok(bad, true) && !mu::kv_desc_ok(bad, false), "Q8_0 without scales");
    bad = ha[2], bad.k_f16 = ha[0].k_f16;
    check(!mu::kv_desc_ok(bad, true) && !mu::kv_desc_ok(bad, false), "both formats");
    bool threw = false;
    const int path[] = {0, 5};
    try { mu::launch_compact_muse_kv_path_hybrid(q, da.p, kLayers, kHeads, 0, 2 * kCap - 5, kCap, path, 2); } catch (const std::invalid_argument&) { threw = true; }
    check(threw, "a path past the ring is refused");
}
#endif

#if W2H_PARTS & 16
// ---- plan -----------------------------------------------------------------------------------------------------------------
void host_tests() {
    static_assert(!mu::is_q8_kv_layer(false, false, 0) && !mu::is_q8_kv_layer(false, false, 2048) && !mu::is_q8_kv_layer(false, true, 0) && !mu::is_q8_kv_layer(false, true, 2048));
    static_assert(mu::is_q8_kv_layer(true, false, 0) && mu::is_q8_kv_layer(true, false, 2048) && mu::is_q8_kv_layer(true, true, 0) && !mu::is_q8_kv_layer(true, true, 2048));
    static_assert(!mu::hybrid_kv_enabled(false, true) && !mu::hybrid_kv_enabled(false, false) && !mu::hybrid_kv_enabled(true, false) && mu::hybrid_kv_enabled(true, true));
    ModelConfig cfg{};
    cfg.arch = "muse-glimmer", cfg.n_layers = 52, cfg.n_embd = kE, cfg.n_ff = 19968, cfg.n_heads = 32, cfg.n_kv_heads = 2;
    cfg.head_dim = cfg.head_dim_swa = 128, cfg.swa_window = 2048;
    cfg.layer_is_swa.assign(52, true);
    for (int l = 3; l < 52; l += 4) cfg.layer_is_swa[size_t(l)] = false;
    const mu::Layout shard = mu::layout(cfg, 1, 0);
    check(shard.heads.kv_dim_loc == 256, "K/V width");
    constexpr size_t kMiB = size_t(1) << 20, kSwa = 39 * size_t(8192) * 256, kSwaF16 = kSwa * 4, kSwaQ8 = kSwa * 17 / 8;
    static_assert(kSwaF16 == 312 * kMiB && 13 * (size_t(1) << 20) * 544 == 7415529472u && 7415529472u * 32 == 221 * (size_t(1) << 30));   // 6.90625 GiB
    for (size_t ctx : {8192u, 262144u, 524288u, 1048576u}) {
        const size_t full = 13 * ctx * 256;
        const size_t f16 = mu::kv_bytes(cfg, shard, int(ctx)), q8 = mu::kv_bytes(cfg, shard, int(ctx), true), hy = mu::kv_bytes(cfg, shard, int(ctx), true, true);
        const std::string at = "kv_bytes ctx=" + std::to_string(ctx);
        check(f16 == kSwaF16 + full * 4, at + " f16");
        check(q8 == kSwaQ8 + full * 17 / 8, at + " q8_0");
        check(hy == kSwaF16 + full * 17 / 8, at + " hybrid");
        check(mu::kv_bytes(cfg, shard, int(ctx), false, true) == f16, at + ": hybrid without Q8_0 is f16");
        std::printf("NUM  K/V at %zu: f16 %.2f, q8_0 %.2f, hybrid %.2f MiB\n", ctx, double(f16) / kMiB, double(q8) / kMiB, double(hy) / kMiB);
    }
    check(mu::kv_bytes(cfg, shard, 1048576, true, true) == 312 * kMiB + 7415529472u, "hybrid at 1M: 312 MiB + 6.90625 GiB");
    for (int pos : {1, 100, 2047, 2048, 2049, 8192, 262144, 524288, 1048576}) {
        const size_t swa = 39 * size_t(std::min(pos, 2048)) * 256, full = 13 * size_t(pos) * 256;
        const auto bytes = [&](bool q8, bool hybrid, bool df2 = false) { return mu::hc_plan::rank_snapshot_bytes(cfg, shard, pos, q8, df2, df2 ? 2048 : 0, hybrid); };
        const std::string at = "snapshot pos=" + std::to_string(pos);
        check(bytes(false, false) == (swa + full) * 4 && bytes(false, true) == (swa + full) * 4, at + " f16");
        check(bytes(true, false) == (swa + full) * 17 / 8, at + " q8_0");
        check(bytes(true, true) == swa * 4 + full * 17 / 8, at + " hybrid");
        check(bytes(true, true, true) - bytes(true, true) == mu::hc_plan::df2_snapshot_bytes(2048), at + " with the assistant");
    }
    // Snapshots of f16, q8_0 and hybrid K/V never share a key, with and without the Megatron wire.
    std::vector<HostCacheKey> keys;
    for (bool wire : {false, true})
        for (int kv = 0; kv < 3; ++kv) {
            HostCacheKey k{};
            k.quality_mode = 1, k.q8_kv = kv > 0, k.decode_wire_req = mu::hc_plan::key_bits(wire, kv == 2);
            keys.push_back(k);
        }
    for (size_t i = 0; i < keys.size(); ++i)
        for (size_t j = 0; j < keys.size(); ++j) check((keys[i] == keys[j]) == (i == j), "host cache keys");
    check(mu::hc_plan::key_bits(false, false) == 0 && mu::hc_plan::key_bits(true, false) == 1 && mu::hc_plan::key_bits(false, true) == 2, "the old keys stay");
    mu::Quality lossless;
    check(lossless.mode == QualityMode::Lossless && !lossless.q8_kv && !mu::Quality(true).set(int(QualityMode::Lossless)), "Lossless has no Q8_0 K/V");
}
#endif

void device_tests(const Options& o) {
    sycl::queue q(sycl::gpu_selector_v, [](sycl::exception_list l) { for (auto& e : l) std::rethrow_exception(e); }, sycl::property::queue::in_order{});
    const auto name = q.get_device().get_info<sycl::info::device::name>();
    std::printf("DEV %s driver %s\n", name.c_str(), q.get_device().get_info<sycl::info::device::driver_version>().c_str());
    check(name.find("B70") != std::string::npos, "expected an Arc Pro B70, got " + name);
    [[maybe_unused]] Buffer<uint8_t> flush(q, kFlush);
    const auto stage = [&](const char* what, bool timed, const std::function<void()>& run) {
        if ((!o.only.empty() && o.only != what) || (timed && !o.bench)) return;
        ++stages;
        const auto start = std::chrono::steady_clock::now();
        run();
        q.wait_and_throw();
        std::printf("STAGE %s %.1f s, checks=%d failures=%d\n", what, std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count(), checks, failures);
        std::fflush(stdout);
    };
#if W2H_PARTS & 16
    stage("host", false, [&] { host_tests(); });
#endif
#if W2H_PARTS & 8
    stage("compact", false, [&] { compact_tests(q); });
#endif
#if W2H_PARTS & 1
    {
        QkvData s(q);
        stage("qkv", false, [&] { each_pair([&]<class A, class B>() { qkv_parity<A, B>(q, s); }), qkv_refusals(q, s), qkv_m32_regime_matrix(); });
        stage("sweep_qkv", true, [&] { each_pair([&]<class A, class B>() { qkv_sweep<A, B>(q, o, flush.p, s); }); });
    }
#endif
#if W2H_PARTS & 2
    {
        HeadData s(q);
        stage("head", false, [&] { head_choice(), head_parity(q, s); });
        stage("sweep_head", true, [&] { head_sweep(q, o, flush.p, s); });
    }
#endif
#if W2H_PARTS & 4
    stage("sweep_wo", true, [&] { wo_sweep<kq::Q6>(q, o, flush.p), wo_sweep<kq::Q5>(q, o, flush.p), wo_sweep<q8p::Q80>(q, o, flush.p); });
#endif
}
} // namespace

int main(int argc, char** argv) {
#if W2H_PARTS & 1
    if (argc == 3 && std::string(argv[1]) == "--qkv-m32-child")
        return run_qkv_m32_child(std::string(argv[2]) == "1");
#endif
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--no-bench") o.bench = false;
        else if (a == "--only" && i + 1 < argc) o.only = argv[++i];
        else if (a == "--rounds" && i + 1 < argc) o.rounds = std::clamp(std::atoi(argv[++i]), 1, 1000);
        else {
            std::fprintf(stderr, "unknown or invalid argument %s\n", a.c_str());
            return 2;
        }
    }
    try {
        device_tests(o);
        check(stages > 0, "at least one stage ran");
    } catch (const std::exception& e) {
        check(false, std::string("exception: ") + e.what());
    }
    std::printf("GPU_MUSE_2H%s %s checks=%d failures=%d\n", !o.only.empty() || !o.bench || W2H_PARTS != 31 ? "_PARTIAL" : "", failures ? "FAIL" : "PASS", checks, failures);
    return failures ? 1 : 0;
}
#endif
