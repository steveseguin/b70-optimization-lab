// Wave-2X: B70_MUSE_KQ_M32_SPLIT. The int8 projections of Muse on 17 .. 32 rows with one load and fold of the weights (MT = 4, WM = 1), against
// the two halves of 16 rows of Wave-2W (WM = 2): Q, K, V and the attention gate, `wo`, the head, and the head's greedy pick.
//
//   wiring   which kernel the launchers take, for M = 2 .. 33. Nothing runs on the card. Follows the environment, so run it with
//            B70_MUSE_KQ_M32_SPLIT=0 as well
//   verify   M = 17, 24, 31, 32, on normal rows and on rows with zeros, NaN, Inf and very large and small values:
//              against Wave-2W: relL2 <= 1e-4 for Q5_K and Q6_K, the same bits for Q8_0_P where both split K alike
//              against the FP64 product of the FP32 rows with the dequantized weights, on some columns: relL2 <= 2e-2. That is the error of
//              8-bit activations and folds, which both have, so 1e-4 cannot hold there
//              fused launches against separate ones, 17 .. 31 rows against 32, one hint against the other: the same bits
//              HeadArgmaxSplitKernel: the argmax of the full logits of the new head
//              nothing is written behind row M
//              B70_MUSE_KQ_M32_KS7 (Wave-2Y): Q, K, V or the gate alone on seven threads per 16 columns. "ks7=0" is the third arm of those cells
//   bench    M = 24, 32: ABBA behind a flush of 128 MiB, each arm on 96 MiB of weights or more. These call the kernels of both settings directly
//
//   (no flag)   all three.   --verify  the first two   --bench  the last   --rounds N  ABBA rounds (default 6, twice that many samples per arm)
//   -DMUSE_2X_PARTS=<sum>    1: Q, K, V, gate, wo (19 kernels), 2: the head (10). Default 3: 28, as they share one
//
// The fused launches of Q8_0_P with Q6_K or Q5_K are timed as a third arm, but q8p::mixed_ks() does not have them: at 16 rows they lost.
//
// Decoupled: the launchers of the headers would bring hundreds of kernels, so parallel_for is a no-op while the shared headers are read, and
// in the two headers under test it notes the type of the kernel. Use the FP flags of build.sh. All data is synthetic.
#include <cstdio>
#if defined(B70_XE_LPG) || defined(B70_SHARED_HOST_ONLY)
int main() {
    std::puts("GPU_MUSE_2X_M32 SKIPPED: no Xe2 kernels in this build");
    return 0;
}
#else
#ifndef MUSE_2X_PARTS
#define MUSE_2X_PARTS 3
#endif
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <vector>

namespace w2x {
template <class K> inline char tag = 0;   // its address stands for the type
inline std::vector<const void*> seen;
inline void* sink = nullptr;              // device memory, for a memset of no bytes
template <class R, class K>
void* note(const R&, const K&) {
    seen.push_back(&tag<K>);
    return sink;
}
} // namespace w2x

#pragma clang diagnostic push   // what the no-op leaves unused
#pragma clang diagnostic ignored "-Wunused-parameter"
#pragma clang diagnostic ignored "-Wunused-variable"
#define parallel_for(...) memset(nullptr, 0, 0)
#include "xe2_dense_kquant_iq4xs_dpas_m8.hpp"
#include "xe2_sampler.hpp"
#include "../src/models/muse_glimmer_int8_fast.hpp"
#undef parallel_for
#pragma clang diagnostic pop
#define parallel_for(...) memset(::w2x::note(__VA_ARGS__), 0, 0)
#define B70_MUSE_KQ_NO_EXACT 1
#include "../src/models/muse_glimmer_kq_int8.hpp"
#include "../src/models/muse_glimmer_q8p_int8.hpp"
#undef parallel_for

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>

namespace kq = b70::muse::kq;
namespace q8p = b70::muse::q8p;
using namespace b70;

namespace {
int checks = 0, failures = 0;
void check(bool ok, const std::string& what) {
    ++checks;
    if (!ok && ++failures <= 60) std::printf("FAIL %s\n", what.c_str());
}
std::string num(double v) {
    char s[32];
    std::snprintf(s, sizeof s, "%.2e", v);
    return s;
}

[[maybe_unused]] constexpr int kE = 6656, kWoK = 4096, kHead = 202048, kMost = 32;
constexpr int kMs[] = {32, 17, 24, 31};   // 32 first: the others are compared to it
constexpr size_t kFlush = size_t(128) << 20, kColdSet = size_t(96) << 20;
constexpr double kMostRate = 580.0;       // GB/s. The memory has 608
constexpr double kMostError = 1e-4, kMostErrorFp = 2e-2;

// ---- host data --------------------------------------------------------------------------------------------------------------
// HOST BEGIN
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
float normal(uint32_t v) { return std::sqrt(-2.0f * std::log(uniform01(v * 2u + 1u))) * std::cos(6.2831853f * uniform01(v * 2u + 0x40000000u)); }

// Random bits with finite scales in the layout that the kernels read, no two tiles alike. As in test_muse_2h_mixed_qkv_hybrid_kv_gpu.cpp.
void fill(uint32_t type, uint8_t* p, size_t bytes, uint32_t seed) {
    parallel(bytes / 4096 + 1, [=](size_t c) {
        for (size_t i = c * 4096; i + 4 <= std::min(bytes, (c + 1) * 4096); i += 4) {
            uint32_t v = mix(seed * 0x9e3779b9u + uint32_t(i / 4)) ^ uint32_t(i >> 34);
            if (type == GGML_Q8_0_P) v &= 0xbfffbfffu;   // the scales lie anywhere, by the shape: FP16 without the top exponent bit
            std::memcpy(p + i, &v, 4);
        }
    });
    if (type == GGML_Q8_0_P) return;
    const size_t words = type == GGML_Q5_K ? 704 : 840, tiles = bytes / (words * 4);
    parallel(tiles, [=](size_t t) {
        uint8_t* const tile = p + t * words * 4;
        for (int r = 0; r < 16; ++r) {
            const uint32_t s = mix(seed + uint32_t(t * 16) + uint32_t(r));
            const auto half = [&](uint32_t salt, bool sign) {   // 3.8e-4 .. 4e-3
                return uint16_t(0x0e00u + (mix(s ^ salt) & 0x0bffu) + (sign && (mix(s ^ salt) & 0x4000u) ? 0x8000u : 0u));
            };
            const uint16_t d[2] = {half(0x5555u, true), half(0x7777u, false)};
            if (type == GGML_Q5_K) std::memcpy(tile + r * 4, d, 4);   // dword 0 of the blocks: scale and minimum
            else std::memcpy(tile + 832 * 4 + r * 2, d, 2);           // behind the 52 whole dwords
        }
    });
}
double fp16(uint32_t h) {
    const int e = int(h >> 10 & 31u), m = int(h & 1023u);
    const double v = e ? std::ldexp(1024.0 + m, e - 25) : std::ldexp(double(m), -24);
    return h & 0x8000u ? -v : v;
}
// The weight at column n and position k of an [N, K] matrix, dequantized as ggml does it.
double weight(uint32_t type, const uint8_t* w, int N, int K, int n, int k) {
    if (type == GGML_Q8_0_P) {
        uint16_t d;
        std::memcpy(&d, w + size_t(N) * K + (size_t(n) * (K / 32) + k / 32) * 2, 2);
        return fp16(d) * int8_t(w[size_t(n) * K + k]);
    }
    const size_t words = type == GGML_Q5_K ? 704 : 840;
    const uint8_t* const tile = w + (size_t(n / 16) * (K / 256) + k / 256) * words * 4;
    const int r = n % 16, b = k % 256 / 32, i = k % 32 / 4, byte = k % 4;
    const auto at = [&](int dword, int j) { return uint32_t(tile[size_t(dword * 16 + r) * 4 + j]); };   // dword: of the ggml block
    if (type == GGML_Q5_K) {
        const auto scale = [&](int j) { return at(1 + j / 4, j % 4); };   // the 12 bytes
        const uint32_t ls = b < 4 ? scale(b) & 63u : (scale(b + 4) & 15u) | (scale(b - 4) >> 6 << 4);
        const uint32_t lm = b < 4 ? scale(b + 4) & 63u : (scale(b + 4) >> 4) | (scale(b) >> 6 << 4);
        const uint32_t code = (at(12 + b / 2 * 8 + i, byte) >> (b % 2 * 4) & 15u) | (at(4 + i, byte) >> b & 1u) << 4;
        return fp16(at(0, 0) | at(0, 1) << 8) * ls * code - fp16(at(0, 2) | at(0, 3) << 8) * lm;
    }
    const int half = b / 4, part = b % 4;
    const uint32_t code = (at(half * 16 + part % 2 * 8 + i, byte) >> (part / 2 * 4) & 15u) | (at(32 + half * 8 + i, byte) >> (part * 2) & 3u) << 4;
    const double scale = int8_t(at(48 + half * 2 + part / 2, part % 2 * 2 + k % 32 / 16));
    const uint8_t* const d = tile + 832 * 4 + r * 2;
    return fp16(uint32_t(d[0]) | uint32_t(d[1]) << 8) * scale * (int(code) - 32);
}
// HOST END

// Row m does not depend on the number of rows.
std::vector<float> rows_of(int K, bool edge) {
    std::vector<float> v(size_t(kMost) * K);
    parallel(kMost, [&, K, edge](size_t m) {
        float* const x = &v[m * size_t(K)];
        for (int k = 0; k < K; ++k) x[k] = normal(mix(77u) + uint32_t(m * 32768u + size_t(k)));
        if (!edge) return;
        const float inf = std::numeric_limits<float>::infinity();
        const auto times = [&](float s) { for (int k = 0; k < K; ++k) x[k] *= s; };
        switch (m) {
            case 0: case 17: std::fill_n(x, K, 0.0f); break;
            case 5: case 23: x[77] = std::numeric_limits<float>::quiet_NaN(); break;
            case 9: x[K - 1] = inf; break;
            case 25: x[300] = -inf; break;
            case 7: case 16: times(1e20f); break;
            case 11: case 30: times(1e-20f); break;
            case 13: std::fill_n(x + 256, 256, 0.0f); break;   // a scale of zero
            case 20: times(1e-33f); break;                     // rounds to zero
            default: break;
        }
    });
    return v;
}

template <class T>
struct Buf {
    sycl::queue& q;
    T* p;
    size_t n;
    Buf(sycl::queue& q_, size_t n_) : q(q_), p(sycl::aligned_alloc_device<T>(64, n_, q_)), n(n_) {
        if (!p) throw std::runtime_error("device allocation failed");
    }
    Buf(const Buf&) = delete;
    ~Buf() { q.wait(); sycl::free(p, q); }
    void put(const std::vector<T>& v) {
        if (v.size() > n) throw std::logic_error("Buf::put");
        q.memcpy(p, v.data(), v.size() * sizeof(T)).wait_and_throw();
    }
};
struct Pool {   // any run of 16-row bands is a matrix, whatever its K
    Buf<uint8_t> w;
    std::vector<uint8_t> host;
    Pool(sycl::queue& q, uint32_t type, size_t bytes, uint32_t seed) : w(q, (bytes + 63) / 64 * 64), host(w.n) {
        fill(type, host.data(), host.size(), seed);
        w.put(host);
    }
};
size_t weight_bytes(uint32_t type, int N, int K) { return type == GGML_Q8_0_P ? q8p::weight_bytes(N, K) : kq::weight_bytes(type, N, K); }

// ---- the kernels of both settings -------------------------------------------------------------------------------------------
using q8p::Hint, q8p::Q80;
using kq::Q5, kq::Q6;
template <class Q, int WK, int WN = 1> using Old = kq::SplitKernel<Q, WK, 2, WN, false>;
template <class Q, int WK, int WN = 1, int L1C = 0> using New = kq::SplitKernel<Q, WK, 1, WN, false, L1C, false, false, 4>;
template <int WK> using Old8 = q8p::Q8SplitKernel<WK, 2>;
template <int WK, int WN = 1, bool AHEAD = false> using New8 = q8p::Q8SplitKernel<WK, 1, Hint::none, false, 4, WN, AHEAD>;
constexpr int kKs = kq::kM32NormKs, kQ8Ks = kq::kM32Q8Ks;
template <class Q> using OldPick = kq::HeadArgmaxSplitKernel<Q, 2, kq::kArgmaxWn>;
template <class Q, int L1C> using NewPick = kq::HeadArgmaxSplitKernel<Q, 1, kq::kArgmaxWn, L1C, 4>;

struct Part {   // one launch of the setting 0
    uint32_t type;
    std::vector<int> n;
    int width() const { int s = 0; for (int v : n) s += v; return s; }
};
struct Set {    // what a launch reads and writes
    const uint8_t* w[2];   // of each part
    const uint8_t* act;
    float* y;
    int M;
};
struct Cell;
using Run = std::function<void(sycl::queue&, const Cell&, const Set&)>;
struct Cell {
    std::string name;
    int K;
    std::vector<Part> parts;
    Run before, after;             // the launches of B70_MUSE_KQ_M32_SPLIT = 0 and 1
    bool same_bits = false;        // as `before`
    Run twin = nullptr;            // other launches with the bits of `after`
    Run fused = nullptr, fused_twin = nullptr;
    Run ks7_off = nullptr;         // `after` with B70_MUSE_KQ_M32_KS7 = 0
    int width() const { int s = 0; for (const Part& p : parts) s += p.width(); return s; }
    size_t bytes() const { size_t s = 0; for (const Part& p : parts) s += weight_bytes(p.type, p.width(), K); return s; }
};
kq::Mats mats(const Cell& c, const Set& s, int part) {
    kq::Mats m{.type = c.parts[size_t(part)].type};
    const uint8_t* w = s.w[part];
    float* y = s.y + (part ? size_t(s.M) * c.parts[0].width() : 0);
    for (int n : c.parts[size_t(part)].n) {
        m.add(w, y, n);
        w += weight_bytes(m.type, n, c.K), y += size_t(s.M) * n;
    }
    return m;
}
kq::Args int8_args(const kq::Mats& m, const uint8_t* act, int K, int M) {
    kq::Args a = kq::args(m, K, M);
    a.x = reinterpret_cast<const int8_t*>(act), a.scale = reinterpret_cast<const float*>(a.x + size_t(M) * K), a.pad = kq::pad32(M);
    return a;
}
sycl::nd_range<2> range_of(int groups_m, int groups_n, int local) {
    return {{size_t(groups_m), size_t(groups_n) * size_t(local)}, {1, size_t(local)}};
}
template <class Kr>
void go(sycl::queue& q, const Cell& c, const Set& s, int part) {   // kq::submit
    const kq::Args a = int8_args(mats(c, s, part), s.act, c.K, s.M);
    q.parallel_for(range_of((s.M + Kr::ROWS - 1) / Kr::ROWS, c.parts[size_t(part)].width() / Kr::COLS, Kr::kLocal), Kr{{}, a});
}
template <class A, class B, int WKA, int WKB>
void go_fused(sycl::queue& q, const Cell& c, const Set& s) {       // q8p::submit_mixed
    using Kr = q8p::MixedSplitKernel<A, B, WKA, WKB, 4>;
    kq::Args a = int8_args(mats(c, s, 0), s.act, c.K, s.M);
    const kq::Mats b = mats(c, s, 1);
    a.w3 = b.w[0], a.y3 = b.y[0], a.n3 = b.n[0];
    q.parallel_for(range_of((s.M + Kr::ROWS - 1) / Kr::ROWS, a.e3 / (16 * Kr::CA) + a.n3 / (16 * Kr::CB), Kr::kLocal), Kr{{}, a});
}
template <class Kr>
Run one() { return [](sycl::queue& q, const Cell& c, const Set& s) { go<Kr>(q, c, s, 0); }; }
template <class KrA, class KrB>
Run two() { return [](sycl::queue& q, const Cell& c, const Set& s) { go<KrA>(q, c, s, 0), go<KrB>(q, c, s, 1); }; }
template <class A, class B, int WKA, int WKB>
Run both() { return [](sycl::queue& q, const Cell& c, const Set& s) { go_fused<A, B, WKA, WKB>(q, c, s); }; }

void quantize(sycl::queue& q, const float* x, uint8_t* act, int M, int K) {   // kq::launch_quant
    const size_t wg = size_t(K / 512);
    q.parallel_for(sycl::nd_range<2>({size_t(M), wg}, {1, wg}), kq::QuantKernel<2>{{}, x, kq::to_scratch(act, M, K), M});
}

std::vector<Cell> cells() {
    [[maybe_unused]] constexpr uint32_t q5 = GGML_Q5_K, q6 = GGML_Q6_K, q8 = GGML_Q8_0_P;
    [[maybe_unused]] const std::vector<int> all{4096, 256, 256, 4096}, qkv{4096, 256, 256}, gate{4096}, wo{kE}, head{kHead};
    std::vector<Cell> v;
#if MUSE_2X_PARTS & 1
    v.push_back({"qkv_gate Q5_K", kE, {{q5, all}}, one<Old<Q5, 4>>(), one<New<Q5, 4, 1, kq::kPastL2>>(), false, one<New<Q5, 4>>()});
    v.push_back({"qkv_gate Q6_K", kE, {{q6, all}}, one<Old<Q6, 4>>(), one<New<Q6, 3>>()});
    v.push_back({"qkv_gate Q8_0_P", kE, {{q8, all}}, one<Old8<2>>(), one<New8<2>>(), true});
    v.push_back({"qkv_gate Q6_K+Q5_K", kE, {{q6, qkv}, {q5, gate}}, two<Old<Q6, 4>, Old<Q5, 4>>(), both<Q6, Q5, 3, 3>(), false, two<New<Q6, 3>, New<Q5, 3>>()});
    // fused_twin: 4 threads on the Q8_0_P side, whose bits are those of Wave-2W.
    v.push_back({"qkv_gate Q8_0_P+Q6_K", kE, {{q8, qkv}, {q6, gate}}, two<Old8<4>, Old<Q6, 4>>(), two<Old8<kQ8Ks>, New<Q6, kKs>>(), false, nullptr,
                 both<Q80, Q6, 4, 3>(), two<Old8<4>, New<Q6, 3>>(), two<Old8<4>, New<Q6, 3>>()});
    v.push_back({"qkv_gate Q8_0_P+Q5_K", kE, {{q8, qkv}, {q5, gate}}, two<Old8<4>, Old<Q5, 4>>(), two<Old8<kQ8Ks>, New<Q5, kKs, 1, kq::kPastL2>>(), false, nullptr,
                 both<Q80, Q5, 4, 3>(), two<Old8<4>, New<Q5, 3>>(), two<Old8<4>, New<Q5, 4, 1, kq::kPastL2>>()});
    v.push_back({"qkv_gate Q5_K+Q6_K", kE, {{q5, qkv}, {q6, gate}}, two<Old<Q5, 4>, Old<Q6, 4>>(), two<New<Q5, kKs, 1, kq::kPastL2>, New<Q6, kKs>>(), false, two<New<Q5, kKs>, New<Q6, kKs>>(),
                 nullptr, nullptr, two<New<Q5, 4, 1, kq::kPastL2>, New<Q6, 3>>()});
    v.push_back({"wo Q5_K", kWoK, {{q5, wo}}, one<Old<Q5, 4>>(), one<New<Q5, 4, 1, kq::kPastL2>>(), false, one<New<Q5, 4>>()});
    v.push_back({"wo Q6_K", kWoK, {{q6, wo}}, one<Old<Q6, 4>>(), one<New<Q6, 4>>()});
    v.push_back({"wo Q8_0_P", kWoK, {{q8, wo}}, one<Old8<1>>(), one<Old8<1>>(), true});
#endif
#if MUSE_2X_PARTS & 2
    v.push_back({"head Q5_K", kE, {{q5, head}}, one<Old<Q5, 1, 4>>(), one<New<Q5, 1, 4, kq::kPastL2>>()});
    v.push_back({"head Q6_K", kE, {{q6, head}}, one<Old<Q6, 1, 4>>(), one<New<Q6, 1, 4>>()});
#endif
    return v;
}

struct World {
    sycl::queue& q;
    Pool q5, q6, q8;
    Buf<float> x, y;
    Buf<uint8_t> act, flush;
    Buf<int32_t> picks;
    static constexpr int kWidest = MUSE_2X_PARTS & 2 ? kHead : 8704;
    static size_t pool_bytes(uint32_t type) {
        const size_t some = size_t(3) * weight_bytes(type, 8704, kE);
        return (MUSE_2X_PARTS & 2) && type != GGML_Q8_0_P ? std::max(some, weight_bytes(type, kHead, kE)) : some;
    }
    explicit World(sycl::queue& q_)
        : q(q_), q5(q, GGML_Q5_K, pool_bytes(GGML_Q5_K), 13), q6(q, GGML_Q6_K, pool_bytes(GGML_Q6_K), 12), q8(q, GGML_Q8_0_P, pool_bytes(GGML_Q8_0_P), 11),
          x(q, size_t(kMost + 1) * kE), y(q, size_t(kMost + 1) * kWidest), act(q, kq::scratch_bytes(kMost + 1, kE)), flush(q, kFlush), picks(q, kMost + 32) {}
    const Pool& of(uint32_t type) const { return type == GGML_Q5_K ? q5 : type == GGML_Q6_K ? q6 : q8; }
    Set set(const Cell& c, int M, int copy = 0) const {
        Set s{{nullptr, nullptr}, act.p, y.p, M};
        for (size_t i = 0; i < c.parts.size(); ++i) {
            const size_t bytes = weight_bytes(c.parts[i].type, c.parts[i].width(), c.K);
            if (size_t(copy + 1) * bytes > of(c.parts[i].type).w.n) throw std::logic_error("weights");
            s.w[i] = of(c.parts[i].type).w.p + size_t(copy) * bytes;
        }
        return s;
    }
    // The outputs as [M][columns of all matrices]. False: something behind them was written.
    bool run(const Cell& c, const Run& f, int M, std::vector<float>& out) {
        const size_t W = size_t(c.width()), used = size_t(M) * W, room = used + W;
        q.memset(y.p, 0xff, room * 4);
        f(q, c, set(c, M));
        std::vector<float> raw(room);
        q.memcpy(raw.data(), y.p, room * 4).wait_and_throw();
        out.resize(used);
        size_t at = 0, col = 0;
        for (const Part& p : c.parts)
            for (int n : p.n) {
                for (int m = 0; m < M; ++m) std::memcpy(&out[size_t(m) * W + col], &raw[at + size_t(m) * n], size_t(n) * 4);
                at += size_t(M) * n, col += size_t(n);
            }
        return std::all_of(raw.begin() + long(used), raw.end(), [](float v) { return sycl::bit_cast<uint32_t>(v) == 0xffffffffu; });
    }
};

// ---- verify -----------------------------------------------------------------------------------------------------------------
bool same_float(float a, float b) { return std::memcmp(&a, &b, 4) == 0 || (std::isnan(a) && std::isnan(b)); }
size_t different(const std::vector<float>& a, const std::vector<float>& b, size_t count) {   // of the first `count`
    size_t n = 0;
    for (size_t i = 0; i < count; ++i) n += !same_float(a[i], b[i]);
    return n;
}
// The largest relL2 of a row. special: NaN and Inf that the other does not have there.
double row_error(const std::vector<float>& a, const std::vector<float>& b, int M, size_t W, size_t& special) {
    double most = 0;
    special = 0;
    for (int m = 0; m < M; ++m) {
        double d2 = 0, n2 = 0;
        for (size_t i = size_t(m) * W; i < size_t(m + 1) * W; ++i) {
            if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
                special += !same_float(a[i], b[i]);
                continue;
            }
            const double d = double(a[i]) - b[i];
            d2 += d * d, n2 += double(b[i]) * b[i];
        }
        most = std::max(most, n2 > 0 ? std::sqrt(d2 / n2) : d2 > 0 ? 1.0 : 0.0);
    }
    return most;
}
// relL2 against the product of the FP32 rows with the dequantized weights, on the columns at the borders of the matrices and some between.
double fp_error(const World& s, const Cell& c, const std::vector<float>& x, const std::vector<float>& got, int M) {
    double d2 = 0, n2 = 0;
    size_t first = 0;
    const size_t W = size_t(c.width());
    for (const Part& p : c.parts) {
        const uint8_t* w = s.of(p.type).host.data();
        for (int n : p.n) {
            for (int col : {0, 7, 15, 16, n / 2 + 5, n - 17, n - 1}) {
                std::vector<double> f(size_t(c.K));
                for (int k = 0; k < c.K; ++k) f[size_t(k)] = weight(p.type, w, n, c.K, col, k);
                for (int m = 0; m < M; ++m) {
                    double want = 0;
                    for (int k = 0; k < c.K; ++k) want += f[size_t(k)] * x[size_t(m) * c.K + k];
                    const double d = got[size_t(m) * W + first + size_t(col)] - want;
                    d2 += d * d, n2 += want * want;
                }
            }
            first += size_t(n), w += weight_bytes(p.type, n, c.K);
        }
    }
    return std::sqrt(d2 / n2);
}

void verify_cell(World& s, const Cell& c) {
    const size_t W = size_t(c.width());
    double most_old = 0, most_fp = 0;
    for (bool edge : {false, true}) {
        const std::vector<float> x = rows_of(c.K, edge);
        s.x.put(x);
        std::vector<float> full, before, after, other, ks7;
        for (int M : kMs) {
            const std::string at = c.name + (edge ? " edge" : "") + " M=" + std::to_string(M);
            quantize(s.q, s.x.p, s.act.p, M, c.K);
            check(s.run(c, c.before, M, before), at + " Wave-2W wrote behind row M");
            check(s.run(c, c.after, M, after), at + " wrote behind row M");
            if (c.ks7_off) check(s.run(c, c.ks7_off, M, ks7), at + " ks7=0 wrote behind row M");
            if (!edge) check(std::all_of(after.begin(), after.end(), [](float v) { return std::isfinite(v); }), at + " finite");
            size_t special = 0;
            const double e = row_error(after, before, M, W, special);
            most_old = std::max(most_old, e);
            check(e <= kMostError && !special, at + " against Wave-2W: relL2 of a row " + num(e) + ", " + std::to_string(special) + " NaN or Inf differ");
            if (c.same_bits) {
                const size_t n = different(after, before, after.size());
                check(!n, at + " against Wave-2W: " + std::to_string(n) + " values have other bits");
            }
            if (M == kMost) full = after;
            else {
                const size_t n = different(after, full, after.size());
                check(!n, at + " against 32 rows: " + std::to_string(n) + " values have other bits");
            }
            if (c.twin) {
                check(s.run(c, c.twin, M, other), at + " twin wrote behind row M");
                const size_t n = different(after, other, after.size());
                check(!n, at + " against its twin: " + std::to_string(n) + " values have other bits");
            }
            if (c.fused) {
                std::vector<float> fused;
                check(s.run(c, c.fused, M, fused), at + " fused wrote behind row M");
                check(s.run(c, c.fused_twin, M, other), at + " fused twin wrote behind row M");
                const size_t n = different(fused, other, fused.size());
                check(!n, at + " fused against separate: " + std::to_string(n) + " values have other bits");
            }
            if (c.ks7_off) {
                size_t ks7_special = 0;
                const double ek = row_error(ks7, before, M, W, ks7_special);
                check(ek <= kMostError && !ks7_special, at + " ks7=0 against Wave-2W: relL2 of a row " + num(ek) + ", " + std::to_string(ks7_special) + " NaN or Inf differ");
                if (c.same_bits) {
                    const size_t n = different(ks7, before, ks7.size());
                    check(!n, at + " ks7=0 against Wave-2W: " + std::to_string(n) + " values have other bits");
                }
            }
            if (!edge) {
                const double fp = fp_error(s, c, x, after, M), fp_before = fp_error(s, c, x, before, M);
                most_fp = std::max(most_fp, fp);
                check(fp <= kMostErrorFp, at + " against FP32: relL2 " + num(fp) + " (Wave-2W " + num(fp_before) + ")");
                if (c.ks7_off) {
                    check(std::all_of(ks7.begin(), ks7.end(), [](float v) { return std::isfinite(v); }), at + " ks7=0 finite");
                    const double fpk = fp_error(s, c, x, ks7, M);
                    check(fpk <= kMostErrorFp, at + " ks7=0 against FP32: relL2 " + num(fpk));
                }
            }
        }
    }
    std::printf("NUM   %-22s relL2 against Wave-2W <= %.2e (worst row), against FP32 <= %.2e\n", c.name.c_str(), most_old, most_fp);
    std::fflush(stdout);
}

#if MUSE_2X_PARTS & 2
constexpr float kCap = 20.0f;
void fold_picks(sycl::queue& q, const float* parts, int width, int M, int32_t* picks) {   // kq::launch_head_argmax_fold
    constexpr size_t WG = kq::HeadArgmaxFoldKernel::WG;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> val(WG, h), mark(WG, h);
        sycl::local_accessor<int32_t, 1> idx(WG, h);
        h.parallel_for(sycl::nd_range<1>(size_t(M) * WG, WG), kq::HeadArgmaxFoldKernel{parts, width / 16, kq::head_part_rows(M), kCap, picks, val, mark, idx});
    });
}
template <class Kr>
Run pick(int32_t* picks, float pre) {   // kq::try_head_argmax
    return [=](sycl::queue& q, const Cell& c, const Set& s) {
        const kq::Args a = int8_args(mats(c, s, 0), s.act, c.K, s.M);
        q.parallel_for(range_of((s.M + Kr::ROWS - 1) / Kr::ROWS, c.width() / Kr::COLS, Kr::kLocal), Kr{{}, a, pre, 1.0f / kCap});
        fold_picks(q, s.y, c.width(), s.M, picks);
    };
}
// The pick of launch_gemma4_softcap_argmax from the logits: tanh keeps their order up to where it is 1. The lower ID wins a tie, NaN never.
int32_t host_pick(const float* logits, float pre, float* second = nullptr) {
    float most = -std::numeric_limits<float>::infinity(), next = most;
    int32_t at = 0;
    for (int i = 0; i < kHead; ++i) {
        if (std::isnan(logits[i])) continue;
        const float t = std::min(logits[i] * pre * (1.0f / kCap), 9.02f);
        if (t > most) next = most, most = t, at = i;
        else next = std::max(next, t);
    }
    if (second) *second = std::tanh(most) - std::tanh(next);
    return at;
}
template <class Q, int L1C>
void verify_picks(World& s, const Cell& c) {
    float pre = 0;
    size_t open = 0, moved = 0, rows = 0;
    for (bool edge : {false, true}) {
        s.x.put(rows_of(c.K, edge));
        std::vector<float> logits;
        for (int M : kMs) {
            const std::string at = "HeadArgmax " + c.name + (edge ? " edge" : "") + " M=" + std::to_string(M);
            quantize(s.q, s.x.p, s.act.p, M, c.K);
            s.run(c, c.after, M, logits);
            if (pre == 0) {   // normal rows, 32 of them: the largest logit goes to t = 2
                float most = 0;
                for (float v : logits) most = std::max(most, std::fabs(v));
                pre = 2.0f * kCap / most;
            }
            const auto take = [&](const Run& f) {
                s.q.memset(s.picks.p, 0x55, s.picks.n * 4);
                s.q.memset(s.y.p, 0xff, size_t(M + 1) * c.width() * 4);
                f(s.q, c, s.set(c, M));
                std::vector<int32_t> v(s.picks.n);
                s.q.memcpy(v.data(), s.picks.p, v.size() * 4).wait_and_throw();
                check(std::all_of(v.begin() + M, v.end(), [](int32_t p) { return p == 0x55555555; }), at + " picks behind row M");
                // The partials lie at the front of the room of the logits.
                const size_t parts = kq::head_part_floats(kHead, M);
                std::vector<uint32_t> rest(size_t(M + 1) * kHead - parts);
                s.q.memcpy(rest.data(), s.y.p + parts, rest.size() * 4).wait_and_throw();
                check(std::all_of(rest.begin(), rest.end(), [](uint32_t b) { return b == 0xffffffffu; }), at + " wrote behind the partials");
                return v;
            };
            const auto got = take(pick<NewPick<Q, L1C>>(s.picks.p, pre)), before = take(pick<OldPick<Q>>(s.picks.p, pre));
            for (int m = 0; m < M; ++m) {
                float gap = 0;
                const int32_t want = host_pick(&logits[size_t(m) * kHead], pre, &gap), p = got[size_t(m)];
                ++rows, moved += p != before[size_t(m)];
                if (p == kq::kHeadUnresolved) {   // the graph takes the logits then
                    ++open;
                    check(edge && gap < 1e-5f, at + " row " + std::to_string(m) + " unresolved, with a gap of " + num(gap));
                } else {
                    check(p == want, at + " row " + std::to_string(m) + ": " + std::to_string(p) + " for " + std::to_string(want));
                }
            }
        }
    }
    std::printf("NUM   HeadArgmax %-11s %zu rows, %zu left to the logits, %zu other picks than Wave-2W\n", c.name.c_str(), rows, open, moved);
    std::fflush(stdout);
}
#endif

// ---- wiring -----------------------------------------------------------------------------------------------------------------
template <class Kr> const void* tag() { return &w2x::tag<Kr>; }
void wiring(World& s) {
    const bool on = kq::m32_split_env();
    const kq::StreamL2 l2 = kq::stream_l2_env();
    [[maybe_unused]] const q8p::FewRows few = q8p::few_rows_env();
    std::printf("NUM   wiring with B70_MUSE_KQ_M32_SPLIT=%d\n", int(on));
    if (!std::getenv("B70_MUSE_KQ_M32_SPLIT")) check(on, "the default is 1");
    // The first kernel of a launcher that finds the rounded rows in the scratch. Null: it refused.
    const auto first = [&](auto&& launch) -> const void* {
        w2x::seen.clear();
        const bool took = launch();
        s.q.wait_and_throw();
        return took && !w2x::seen.empty() ? w2x::seen.front() : nullptr;
    };
    const auto kind = [&](const Cell& c, int M, int force_ks = 0) {
        const kq::Mats m = mats(c, s.set(c, M), 0);
        return first([&] {
            return m.type == GGML_Q8_0_P ? q8p::try_int8(s.q, m, nullptr, s.act.p, s.act.n, c.K, M, true, force_ks)
                                         : kq::try_int8(s.q, m, nullptr, s.act.p, s.act.n, c.K, M, false, true);
        });
    };
    const auto expect = [&](const void* got, const void* want, const std::string& what, int M) { check(got == want, "wiring: " + what + " M=" + std::to_string(M)); };
    [[maybe_unused]] const std::vector<int> all{4096, 256, 256, 4096}, qkv{4096, 256, 256}, gate{4096};
#if MUSE_2X_PARTS & 1
    const Cell a5{"", kE, {{GGML_Q5_K, all}}, {}, {}}, a6{"", kE, {{GGML_Q6_K, all}}, {}, {}}, a8{"", kE, {{GGML_Q8_0_P, all}}, {}, {}};
    const Cell w5{"", kWoK, {{GGML_Q5_K, {kE}}}, {}, {}}, w6{"", kWoK, {{GGML_Q6_K, {kE}}}, {}, {}}, w8{"", kWoK, {{GGML_Q8_0_P, {kE}}}, {}, {}};
    const Cell q8{"", kE, {{GGML_Q8_0_P, qkv}}, {}, {}};
    const bool ks7 = on && kq::m32_ks7_env();
    std::printf("NUM   wiring with B70_MUSE_KQ_M32_KS7=%d\n", int(kq::m32_ks7_env()));
    if (!std::getenv("B70_MUSE_KQ_M32_KS7")) check(kq::m32_ks7_env(), "the default of KS7 is 1");
    for (int M : {17, 24, 31, 32}) {
        const void* const split5 = !on ? tag<Old<Q5, 4>>() : l2.split ? tag<New<Q5, 4, 1, kq::kPastL2>>() : tag<New<Q5, 4>>();
        expect(kind(a5, M), split5, "qkv_gate Q5_K", M);
        expect(kind(w5, M), split5, "wo Q5_K", M);
        expect(kind(a6, M), on ? tag<New<Q6, 3>>() : tag<Old<Q6, 4>>(), "qkv_gate Q6_K", M);
        expect(kind(w6, M), on ? tag<New<Q6, 4>>() : tag<Old<Q6, 4>>(), "wo Q6_K", M);
        expect(kind(a8, M), on ? tag<New8<2>>() : tag<Old8<2>>(), "qkv_gate Q8_0_P", M);
        expect(kind(q8, M), ks7 ? tag<Old8<kQ8Ks>>() : tag<Old8<4>>(), "qkv Q8_0_P", M);
        for (const std::vector<int>& some : {qkv, gate}) {
            const Cell n5{"", kE, {{GGML_Q5_K, some}}, {}, {}}, n6{"", kE, {{GGML_Q6_K, some}}, {}, {}};
            const std::string of = some.size() > 1 ? "qkv " : "gate ";
            expect(kind(n5, M), !ks7 ? split5 : l2.split ? tag<New<Q5, kKs, 1, kq::kPastL2>>() : tag<New<Q5, kKs>>(), of + "Q5_K", M);
            expect(kind(n6, M), !on ? tag<Old<Q6, 4>>() : ks7 ? tag<New<Q6, kKs>>() : tag<New<Q6, 3>>(), of + "Q6_K", M);
        }
        expect(kind(w8, M), tag<Old8<1>>(), "wo Q8_0_P", M);
        expect(kind(w8, M, 1), tag<Old8<1>>(), "wo Q8_0_P force_ks=1", M);
        expect(kind(w8, M, 2), tag<Old8<2>>(), "wo Q8_0_P force_ks=2", M);
        expect(kind(q8, M, 4), tag<Old8<4>>(), "qkv Q8_0_P force_ks=4", M);
        expect(kind(q8, M, 8), tag<Old8<8>>(), "qkv Q8_0_P force_ks=8", M);
    }
    for (int M : {2, 16}) {   // as before
        expect(kind(a5, M), l2.split ? tag<kq::SplitKernel<Q5, 4, 1, 1, false, kq::kPastL2>>() : tag<kq::SplitKernel<Q5, 4, 1, 1, false>>(), "qkv_gate Q5_K", M);
        expect(kind(a6, M), tag<kq::SplitKernel<Q6, 3, 1, 1, false>>(), "qkv_gate Q6_K", M);
        expect(kind(w6, M), tag<kq::SplitKernel<Q6, 4, 1, 1, false>>(), "wo Q6_K", M);
        expect(kind(a8, M), tag<q8p::Q8SplitKernel<2, 1>>(), "qkv_gate Q8_0_P", M);
        expect(kind(w8, M), few.wo_ahead ? tag<q8p::Q8SplitKernel<1, 1, Hint::none, false, 2, 2, true>>() : tag<q8p::Q8SplitKernel<1, 1>>(), "wo Q8_0_P", M);
    }
    expect(kind(a5, 33), tag<kq::TeamKernel<Q5, 4, 2, false>>(), "qkv_gate Q5_K", 33);
    expect(kind(a8, 33), tag<q8p::Q8TeamKernel<4>>(), "qkv_gate Q8_0_P", 33);
    const auto fused = [&](uint32_t ta, uint32_t tb, int M) {
        const Cell c{"", kE, {{ta, qkv}, {tb, gate}}, {}, {}};
        const Set set = s.set(c, M);
        return first([&] { return q8p::try_mixed_int8(s.q, mats(c, set, 0), mats(c, set, 1), nullptr, s.act.p, s.act.n, kE, M, true); });
    };
    for (int M : {2, 16}) expect(fused(GGML_Q6_K, GGML_Q5_K, M), tag<q8p::MixedSplitKernel<Q6, Q5, 3, 3>>(), "fused Q6_K+Q5_K", M);
    for (int M : {17, 24, 32}) expect(fused(GGML_Q6_K, GGML_Q5_K, M), on ? tag<q8p::MixedSplitKernel<Q6, Q5, 3, 3, 4>>() : nullptr, "fused Q6_K+Q5_K", M);
    for (int M : {16, 32}) {
        expect(fused(GGML_Q8_0_P, GGML_Q6_K, M), nullptr, "no fused Q8_0_P+Q6_K", M);
        expect(fused(GGML_Q8_0_P, GGML_Q5_K, M), nullptr, "no fused Q8_0_P+Q5_K", M);
    }
    check(q8p::mixed_rows() == (on ? 32 : 16), "mixed_rows");
#endif
#if MUSE_2X_PARTS & 2
    const Cell h5{"", kE, {{GGML_Q5_K, {kHead}}}, {}, {}}, h6{"", kE, {{GGML_Q6_K, {kHead}}}, {}, {}};
    const auto picks = [&](const Cell& c, int M) {
        const kq::Mats m = mats(c, s.set(c, M), 0);
        return first([&] { return kq::try_head_argmax(s.q, m, nullptr, s.act.p, s.act.n, kE, M, true, kCap, 0.5f, s.picks.p); });
    };
    const bool four = !std::getenv("B70_MUSE_KQ_HEAD_WN");
    for (int M : {17, 24, 31, 32}) {
        if (four) {
            expect(kind(h5, M), !on ? tag<Old<Q5, 1, 4>>() : l2.head ? tag<New<Q5, 1, 4, kq::kPastL2>>() : tag<New<Q5, 1, 4>>(), "head Q5_K", M);
            expect(kind(h6, M), on ? tag<New<Q6, 1, 4>>() : tag<Old<Q6, 1, 4>>(), "head Q6_K", M);
        }
        expect(picks(h5, M), !on ? tag<OldPick<Q5>>() : l2.head ? tag<NewPick<Q5, kq::kPastL2>>() : tag<NewPick<Q5, 0>>(), "HeadArgmax Q5_K", M);
        expect(picks(h6, M), on ? tag<NewPick<Q6, 0>>() : tag<OldPick<Q6>>(), "HeadArgmax Q6_K", M);
    }
    for (int M : {2, 16}) {   // as before
        if (four) expect(kind(h6, M), tag<kq::SplitKernel<Q6, 1, 1, 4, false>>(), "head Q6_K", M);
        expect(picks(h5, M), l2.head ? tag<kq::HeadArgmaxSplitKernel<Q5, 1, kq::kArgmaxWn, kq::kPastL2>>() : tag<kq::HeadArgmaxSplitKernel<Q5, 1, kq::kArgmaxWn>>(),
               "HeadArgmax Q5_K", M);
        expect(picks(h6, M), tag<kq::HeadArgmaxSplitKernel<Q6, 1, kq::kArgmaxWn>>(), "HeadArgmax Q6_K", M);
    }
#endif
    w2x::seen.clear();
}

// ---- bench ------------------------------------------------------------------------------------------------------------------
struct Arm {
    std::string name;
    Run run;
};
void bench(World& s, const Cell& c, const std::string& name, const std::vector<Arm>& arms, int M, int rounds) {
    const size_t bytes = c.bytes();
    const int copies = int((kColdSet + bytes - 1) / bytes), n = int(arms.size());
    s.x.put(rows_of(c.K, false));
    quantize(s.q, s.x.p, s.act.p, M, c.K);
    s.q.wait_and_throw();
    std::vector<std::vector<double>> t(arms.size());
    for (int round = -1; round < rounds; ++round)
        for (int i = 0; i < 2 * n; ++i) {
            const size_t a = size_t(i < n ? i : 2 * n - 1 - i);
            s.q.memset(s.flush.p, 0x5a ^ (i & 63), kFlush).wait_and_throw();
            const auto start = std::chrono::steady_clock::now();
            for (int copy = 0; copy < copies; ++copy) arms[a].run(s.q, c, s.set(c, M, copy));
            s.q.wait_and_throw();
            if (round >= 0) t[a].push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count() / copies);
        }
    double first = 0;
    for (size_t a = 0; a < arms.size(); ++a) {
        auto& v = t[a];
        std::sort(v.begin(), v.end());
        const double us = (v[(v.size() - 1) / 2] + v[v.size() / 2]) / 2, rate = double(bytes) / us * 1e-3;
        if (!a) first = us;
        std::printf("BENCH %-26s M=%d %-8s %9.1f us %7.1f GB/s  x%.3f  (min %.1f)\n", name.c_str(), M, arms[a].name.c_str(), us, rate, first / us, v.front());
        check(rate < kMostRate, name + " " + arms[a].name + " reads faster than the memory: " + std::to_string(rate) + " GB/s");
    }
    std::fflush(stdout);
}

int run(int argc, char** argv) {
    bool do_verify = true, do_bench = true;
    int rounds = 6;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--verify") do_bench = false;
        else if (a == "--bench") do_verify = false;
        else if (a == "--rounds" && i + 1 < argc) rounds = std::atoi(argv[++i]);
        else rounds = 0;
    }
    if (rounds < 1 || (!do_verify && !do_bench)) {
        std::fprintf(stderr, "usage: %s [--verify | --bench] [--rounds N]\n", argv[0]);
        return 2;
    }
    sycl::queue q{sycl::gpu_selector_v, sycl::property::queue::in_order{}};
    std::printf("DEVICE %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
    World s(q);
    w2x::sink = s.flush.p;
    const std::vector<Cell> list = cells();
    if (do_verify) {
        wiring(s);
        for (const Cell& c : list) verify_cell(s, c);
#if MUSE_2X_PARTS & 2
        for (const Cell& c : list) {
            if (c.name == "head Q5_K") verify_picks<Q5, kq::kPastL2>(s, c);
            if (c.name == "head Q6_K") verify_picks<Q6, 0>(s, c);
        }
#endif
    }
    if (do_bench) {
        for (const Cell& c : list)
            for (int M : {24, 32}) {
                std::vector<Arm> arms{{"split=0", c.before}, {"split=1", c.after}};
                if (c.ks7_off) arms.push_back({"ks7=0", c.ks7_off});
                if (c.fused) arms.push_back({"fused", c.fused});
                bench(s, c, c.name, arms, M, rounds);
            }
#if MUSE_2X_PARTS & 2
        for (const Cell& c : list)
            for (int M : {24, 32}) {
                if (c.name == "head Q5_K") bench(s, c, "HeadArgmax Q5_K", {{"split=0", pick<OldPick<Q5>>(s.picks.p, 0.5f)}, {"split=1", pick<NewPick<Q5, kq::kPastL2>>(s.picks.p, 0.5f)}}, M, rounds);
                if (c.name == "head Q6_K") bench(s, c, "HeadArgmax Q6_K", {{"split=0", pick<OldPick<Q6>>(s.picks.p, 0.5f)}, {"split=1", pick<NewPick<Q6, 0>>(s.picks.p, 0.5f)}}, M, rounds);
            }
#endif
    }
    return -1;
}
} // namespace

int main(int argc, char** argv) {
    try {
        const int code = run(argc, argv);
        if (code >= 0) return code;
    } catch (const std::exception& e) {
        check(false, std::string("exception: ") + e.what());
    }
    std::printf("GPU_MUSE_2X_M32 %s checks=%d failures=%d\n", failures ? "FAIL" : "PASS", checks, failures);
    return failures ? 1 : 0;
}
#endif
