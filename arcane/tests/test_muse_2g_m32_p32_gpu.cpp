// Muse Glimmer 1.5 on one B70, wave 2G: rounded rows with one scale per row and 32 K ("p32") in front of every projection up to 32 rows,
// and 17 .. 32 rows on one fold of the weights (MT = 4).
//   sinks   kq::ToScratch32 in the quantizer, the post norm, the attention gate and the merge, against the separate launches
//   split   MT = 4 against MT = 2 on rows 0 .. 15 and 16 .. 31, and P32_OUT against FP32 rows + quantizer
//   error   relL2 against FP64, scales per 32 K and per 256 K, for Q5_K, Q6_K and Q8_0_P
//   launch  the launchers: refusals, and the chain that the graph runs
//   sweep   every split of K at 16 and 32 rows. Each arm walks through at least 96 MiB of weights that differ, behind a flushed L2, and
//           a rate of 580 GB/s or more fails: then the weights did not come from the DRAM, or the bytes are counted wrongly
//
//   (no flag)    everything. The last line is GPU_MUSE_2G PASS or FAIL.
//   --only NAME  one stage     --no-bench     --rounds N   ABBA rounds per cell (default 5: ten times per arm)
// -DW2G_SWEEP_ONLY builds the sweep alone.
// Compile with the flags of scripts/build.sh; the bit comparisons mean nothing with others. All data is synthetic.
#include "../src/models/muse_glimmer_kq_int8.hpp"
#include "../src/models/muse_glimmer_q8p_int8.hpp"
#ifndef W2G_SWEEP_ONLY
#include "../src/models/muse_glimmer_fused.hpp"
#include "../src/models/muse_glimmer_gqa16_decode.hpp"
#include "../src/models/muse_glimmer_norm_fast.hpp"
#endif
#include "xe2_ops.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace mu = b70::muse;
namespace kq = b70::muse::kq;
namespace q8p = b70::muse::q8p;
namespace i8 = b70::muse::i8fast;
using namespace b70;

namespace ref {
namespace es  = sycl::ext::intel::esimd;
namespace esx = sycl::ext::intel::experimental::esimd;
// FP32 rows -> the rows of kq::p32_scratch_bytes. One thread per row and 256 K, each 32 K on its own.
struct Quant32 : i8::Props {
    const float* X;
    int8_t* x;
    float* scale;
    int K, M, pad;
    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        const int row = int(it.get_global_id(0)), b = int(it.get_global_id(1));
        #pragma unroll 1
        for (int j = b * 8; j < b * 8 + 8; ++j) {
            es::simd<float, 32> v = es::block_load<float, 32>(X + size_t(row) * K + j * 32, es::properties{es::alignment<64>});
            const es::simd<uint32_t, 32> a = v.template bit_cast_view<uint32_t>() & 0x7fffffffu;
            es::simd<float, 1> s, inv;
            i8::make_scales<1>(es::simd<uint32_t, 1>(es::hmax<uint32_t>(a)), s, inv);
            es::block_store<float, 1>(scale + size_t(j) * pad + row, s, es::properties{es::alignment<4>});
            if (row == M - 1) {
                #pragma unroll 1
                for (int m = M; m < pad; ++m) es::block_store<float, 1>(scale + size_t(j) * pad + m, es::simd<float, 1>(0.0f), es::properties{es::alignment<4>});
            }
            es::simd<float, 32> f = esx::fma<float, 32>(v, es::simd<float, 32>(float(inv[0])), es::simd<float, 32>(i8::kBiasF));
            es::block_store<int8_t, 32>(x + size_t(row) * K + j * 32, es::simd<int8_t, 32>(f.template bit_cast_view<int8_t>().template select<32, 4>(0)),
                                        es::properties{es::alignment<32>});
        }
    }
};
void quant32(sycl::queue& q, const float* X, void* out, int M, int K) {
    auto* const x = static_cast<int8_t*>(out);
    q.parallel_for(sycl::nd_range<2>({size_t(M), size_t(K / 256)}, {1, 1}), Quant32{{}, X, x, reinterpret_cast<float*>(x + size_t(M) * K), K, M, kq::pad32(M)});
}
} // namespace ref

namespace {
int checks = 0, failures = 0, stages = 0;
void check(bool ok, const std::string& what) {
    ++checks;
    if (ok) return;
    if (++failures <= 40) std::printf("FAIL %s\n", what.c_str());
}
void must(bool ok) { if (!ok) throw std::runtime_error("a launcher refused"); }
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
template <class F>
std::vector<float> normals(size_t n, uint32_t seed, F f) {
    std::vector<float> v(n);
    float* const p = v.data();
    parallel(256, [=](size_t t) { for (size_t i = t * n / 256; i < (t + 1) * n / 256; ++i) p[i] = f(uint32_t(i), normal(mix(seed) + uint32_t(i))); });
    return v;
}
std::vector<float> normals(size_t n, uint32_t seed) { return normals(n, seed, [](uint32_t, float v) { return v; }); }

constexpr size_t kFlush = size_t(128) << 20, kGuard = 4096;
[[maybe_unused]] constexpr int kE = 6656, kFf = 19968, kWo = 4096;
constexpr float kInf = std::numeric_limits<float>::infinity(), kNan = std::numeric_limits<float>::quiet_NaN();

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
bool same_bits(const std::vector<float>& a, const std::vector<float>& b) { return a.size() == b.size() && !std::memcmp(a.data(), b.data(), a.size() * 4); }
const char* kq_name(uint32_t type) { return type == GGML_Q5_K ? "Q5_K" : type == GGML_Q6_K ? "Q6_K" : "Q8_0_P"; }
// Any codes, FP16 scales of both signs around 1e-3.
std::vector<uint8_t> random_blocks(uint32_t type, int N, int K, uint32_t seed) {
    const size_t bb = ggml_block_bytes(type), blocks = size_t(N) * ggml_row_bytes(type, K) / bb;
    std::vector<uint8_t> v(blocks * bb);
    uint8_t* const p = v.data();
    parallel(blocks / 64 + 1, [=](size_t c) {
        for (size_t b = c * 64; b < std::min(blocks, (c + 1) * 64); ++b) {
            const uint32_t s = mix(seed * 0x9e3779b9u + uint32_t(b));
            for (size_t i = 0; i + 2 <= bb; i += 2) {
                const uint16_t w = uint16_t(mix(s + uint32_t(i)) >> 7);
                std::memcpy(p + b * bb + i, &w, 2);
            }
            const auto half_at = [&](size_t off, uint32_t salt, bool sign) {
                const uint16_t h = uint16_t(0x0e00u + (mix(s ^ salt) & 0x0bffu) + (sign && (mix(s ^ salt) & 0x4000u) ? 0x8000u : 0u));   // 3.8e-4 .. 4e-3
                std::memcpy(p + b * bb + off, &h, 2);
            };
            if (type == GGML_Q5_K) half_at(0, 0x5555u, true), half_at(2, 0x7777u, false);
            else half_at(type == GGML_Q6_K ? 208 : 0, 0x5555u, true);
        }
    });
    return v;
}

struct Q8 { [[maybe_unused]] static constexpr uint32_t TYPE = GGML_Q8_0_P; };
template <class Q> inline constexpr bool kIsQ8 = std::is_same_v<Q, Q8>;
template <class Q> inline constexpr uint32_t kRaw = kIsQ8<Q> ? uint32_t(GGML_Q8_0) : Q::TYPE;
// P32: rows with a scale per 32 K.
template <class Q, int WK, bool P32, int MT>
struct ProjectOf { using type = kq::SplitKernel<Q, WK, 1, 1, false, false, P32, false, MT>; };
template <int WK, bool P32, int MT>
struct ProjectOf<Q8, WK, P32, MT> { using type = q8p::Q8SplitKernel<WK, 1, q8p::Hint::none, P32, MT>; };
template <class Q, int WK, bool P32, int MT = 2> using Project = typename ProjectOf<Q, WK, P32, MT>::type;
template <class Q, bool OUT, int MT> using GateUp = kq::SplitKernel<Q, 1, 1, OUT ? 2 : 1, true, false, true, OUT, MT>;
size_t weight_bytes(uint32_t type, int N, int K) { return type == GGML_Q8_0_P ? q8p::weight_bytes(N, K) : kq::weight_bytes(type, N, K); }
kq::Args int8_args(const kq::Mats& m, const void* scratch, int K, int M) {
    kq::Args a = kq::args(m, K, M);
    a.x = static_cast<const int8_t*>(scratch), a.scale = reinterpret_cast<const float*>(a.x + size_t(M) * K), a.pad = kq::pad32(M);
    return a;
}

// ---- sweep ----------------------------------------------------------------------------------------------------------------
constexpr double kMostRate = 580.0;   // GB/s. The memory has 608
constexpr size_t kColdSet = size_t(96) << 20;
struct Arm {
    std::string name;
    std::function<void(int copy)> run;
};
std::vector<std::pair<std::string, double>> times;   // of the fastest arm of a cell, us
void bench(sycl::queue& q, uint8_t* flush, const std::string& cell, const std::vector<Arm>& arms, int copies, size_t bytes, int rounds) {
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
    double first = 0, best = 1e30;
    for (int a = 0; a < n; ++a) {
        auto& v = t[a];
        std::sort(v.begin(), v.end());
        const double us = (v[(v.size() - 1) / 2] + v[v.size() / 2]) / 2, rate = double(bytes) / us * 1e-3;
        if (!a) first = us;
        best = std::min(best, us);
        std::printf("BENCH %-26s %-6s %9.1f us %7.1f GB/s  x%.3f  (min %.1f)\n", cell.c_str(), arms[a].name.c_str(), us, rate, first / us, v.front());
        check(rate < kMostRate, cell + " " + arms[a].name + " reads faster than the memory: " + std::to_string(rate) + " GB/s");
    }
    times.push_back({cell, best});
    std::fflush(stdout);
}
template <class Q>
struct Pool {   // random tiles, no two alike. Any run of them is a matrix
    static constexpr int kN = 1024;
    size_t part = weight_bytes(Q::TYPE, kN, kE), parts;
    Buffer<uint8_t> w;
    Pool(sycl::queue& q, size_t bytes) : parts((bytes + part - 1) / part), w(q, parts * part) {
        const size_t step = 32;
        for (size_t i = 0; i < parts; i += step) {
            const size_t n = std::min(step, parts - i);
            auto h = random_blocks(kRaw<Q>, int(n) * kN, kE, uint32_t(1000 + i));
            if constexpr (kIsQ8<Q>)   // the FP16 scales of any shape are somewhere in here: finite ones everywhere
                for (size_t j = 1; j < h.size(); j += 2) h[j] &= 0xbfu;
            q.memcpy(w.p + i * part, h.data(), h.size()).wait_and_throw();
        }
    }
};
struct Rows {
    Buffer<float> x, y;
    Buffer<uint8_t> act;
    explicit Rows(sycl::queue& q) : x(q, size_t(32) * kFf), y(q, size_t(32) * 202048), act(q, kq::p32_scratch_bytes(32, kFf)) { x.put(normals(x.n, 41)); }
};
int copies_of(size_t bytes, size_t pool) { return int(std::min<size_t>(pool / bytes, std::max<size_t>(3, (kColdSet + bytes - 1) / bytes))); }
template <class Q, int... WK>
void sweep(sycl::queue& q, const Options& o, uint8_t* flush, const char* what, int N, int K, const Pool<Q>& w, Rows& r) {
    const size_t bytes = weight_bytes(Q::TYPE, N, K);
    const auto at = [&]<int MT>() {
        constexpr int M = MT * 8;
        kq::launch_quant_p32(q, r.x.p, r.act.p, M, K);
        std::vector<Arm> arms;
        const auto add = [&]<int W>() {
            arms.push_back({"WK=" + std::to_string(W), [&](int c) {
                kq::Mats m{.type = Q::TYPE};
                m.add(w.w.p + size_t(c) * bytes, r.y.p, N);
                kq::submit<Project<Q, W, true, MT>>(q, int8_args(m, r.act.p, K, M), N);
            }});
        };
        (add.template operator()<WK>(), ...);
        bench(q, flush, std::string(kq_name(Q::TYPE)) + " " + what + " M=" + std::to_string(M), arms, copies_of(bytes, w.w.n), bytes, o.rounds);
    };
    at.template operator()<2>(), at.template operator()<4>();
}
template <class Q>
void gate_up_bench(sycl::queue& q, const Options& o, uint8_t* flush, const Pool<Q>& w, Rows& r) {
    const size_t mat = weight_bytes(Q::TYPE, kFf, kE);
    const auto at = [&]<int MT>() {
        constexpr int M = MT * 8;
        kq::launch_quant_p32(q, r.x.p, r.act.p, M, kE);
        bench(q, flush, std::string(kq_name(Q::TYPE)) + " gate_up M=" + std::to_string(M), {{"WK=1", [&](int c) {
            kq::Mats m{.type = Q::TYPE};
            m.add(w.w.p + size_t(2 * c) * mat, r.y.p, kFf), m.add(w.w.p + size_t(2 * c + 1) * mat, nullptr, kFf);
            kq::submit<GateUp<Q, true, MT>>(q, int8_args(m, r.act.p, kE, M), kFf);
        }}}, copies_of(2 * mat, w.w.n), 2 * mat, o.rounds);
    };
    at.template operator()<2>(), at.template operator()<4>();
}
void sweep_all(sycl::queue& q, const Options& o, uint8_t* flush) {
    Rows r(q);
    {
        const Pool<Q8> p(q, size_t(480) << 20);
        sweep<Q8, 2, 3, 4, 6, 8>(q, o, flush, "qkv", 4608, kE, p, r);
        sweep<Q8, 2, 3, 4, 6, 8>(q, o, flush, "qkv+gate", 8704, kE, p, r);
        sweep<Q8, 2, 3, 4, 6, 8>(q, o, flush, "wo", kE, kWo, p, r);
        sweep<Q8, 2, 3, 4, 6, 8>(q, o, flush, "down", kE, kFf, p, r);
    }
    const auto dense = [&]<class Q>(size_t bytes) {
        const Pool<Q> p(q, bytes);
        sweep<Q, 2, 3, 4>(q, o, flush, "q", 4096, kE, p, r);
        sweep<Q, 2, 3, 4>(q, o, flush, "q+gate", 8192, kE, p, r);
        sweep<Q, 2, 3, 4>(q, o, flush, "wo", kE, kWo, p, r);
        sweep<Q, 2, 3, 4>(q, o, flush, "down", kE, kFf, p, r);
        gate_up_bench<Q>(q, o, flush, p, r);
        if constexpr (Q::TYPE == GGML_Q5_K) sweep<Q, 1>(q, o, flush, "head", 202048, kE, p, r);
    };
    dense.template operator()<kq::Q5>(weight_bytes(GGML_Q5_K, 202048, kE)), dense.template operator()<kq::Q6>(size_t(700) << 20);
    // One pass over the projections of UD-Q5_K_XL, by the types in its GGUF header: how often each launch comes in 52 layers. Eight of
    // the Q6_K launches on 4096 columns have 4608 in the model. Not in here: K and V of the four layers that keep them raw, and
    // everything that is no projection.
    constexpr struct { const char* cell; double launches; } kModel[] = {
        {"Q8_0_P qkv", 32}, {"Q8_0_P qkv+gate", 4}, {"Q6_K q+gate", 4}, {"Q6_K q", 28 + 8 * 1.125}, {"Q5_K q", 20},
        {"Q8_0_P wo", 8}, {"Q6_K wo", 40}, {"Q5_K wo", 4}, {"Q5_K gate_up", 40}, {"Q6_K gate_up", 12},
        {"Q8_0_P down", 4}, {"Q6_K down", 36}, {"Q5_K down", 12}, {"Q5_K head", 1}};
    double t[2] = {};
    for (const auto& c : kModel)
        for (int i = 0; i < 2; ++i)
            for (const auto& [name, us] : times) if (name == c.cell + std::string(i ? " M=32" : " M=16")) t[i] += us * c.launches * 1e-3;
    std::printf("NUM  UD-Q5_K_XL projections of one pass: M=16 %.2f ms, M=32 %.2f ms, M=32 / M=16 = %.4f\n", t[0], t[1], t[1] / t[0]);
}
#ifndef W2G_SWEEP_ONLY
namespace nf = b70::muse::normfast;
using half = sycl::half;
constexpr float kPostEps = 1e-6f, kEps = 1e-5f;
void load_weights(sycl::queue& q, uint32_t type, const std::vector<uint8_t>& h, uint8_t* w, int N, int K, Buffer<uint8_t>& tmp) {
    if (type == GGML_Q8_0_P) {
        std::vector<uint8_t> stage(size_t(1) << 24);
        q8p::upload(q, h.data(), w, N, K, stage, [](const uint8_t*, size_t) {});
    } else {
        q.memcpy(w, h.data(), h.size()).wait_and_throw();
        must(kq::repack(q, type, w, N, K, tmp.p, tmp.n));
        q.wait_and_throw();
    }
}

void odd_scales(uint32_t type, std::vector<uint8_t>& h, int N, int K, uint32_t seed) {
    const size_t bb = ggml_block_bytes(type), row = ggml_row_bytes(type, K);
    for (int n = 0; n < N; ++n) {
        const uint32_t r = mix(uint32_t(n) + seed) % 160;
        const uint16_t v[] = {0x0000u, 0x8000u, 0x7c00u, 0xfc00u, 0x7e00u, 0x0001u, 0x8001u, 0x7bffu};
        if (r >= std::size(v)) continue;
        for (size_t b = 0; b < row / bb; ++b) {
            uint8_t* const p = &h[size_t(n) * row + b * bb];
            if (type == GGML_Q5_K) std::memcpy(p, &v[r], 2), std::memcpy(p + 2, &v[r], 2);
            else std::memcpy(p + 208, &v[r], 2);
        }
    }
}
// ---- rounded rows ----------------------------------------------------------------------------------------------------------
constexpr int kRows[] = {2, 3, 7, 8, 9, 15, 16, 17, 24, 25, 31, 32};
struct Rounded {
    Buffer<uint8_t> s;
    explicit Rounded(sycl::queue& q, int K) : s(q, kq::p32_scratch_bytes(32, K) + kGuard) {}
    // Bytes, scales and the zeroed tail, and nothing behind them.
    template <class F>
    std::vector<uint8_t> after(uint8_t fill, F f) {
        s.q.memset(s.p, fill, s.n);
        f();
        return s.get(s.n);
    }
};
size_t nan_scales = 0, zero_scales = 0, rows_compared = 0;
void compare(const std::vector<uint8_t>& got, const std::vector<uint8_t>& want, int M, int K, const std::string& at) {
    const size_t n = kq::p32_scratch_bytes(M, K), bytes = size_t(M) * K;
    const int pad = kq::pad32(M);
    std::vector<float> scale((n - bytes) / 4);
    std::memcpy(scale.data(), &want[bytes], n - bytes);
    size_t diff = 0, diff_nan = 0, diff_scale = 0;
    for (size_t i = 0; i < bytes; ++i)
        if (got[i] != want[i]) ++(std::isnan(scale[i % K / 32 * pad + i / K]) ? diff_nan : diff);
    for (size_t i = bytes; i < n; i += 4) diff_scale += std::memcmp(&got[i], &want[i], 4) != 0;
    char s[128];
    std::snprintf(s, sizeof s, ": %zu bytes differ, %zu below a NaN scale, %zu scales", diff, diff_nan, diff_scale);
    check(!diff && !diff_nan && !diff_scale, at + s);
    bool tail = true;
    for (int b = 0; b < K / 32; ++b)
        for (int m = 0; m < pad; ++m) {
            const float v = scale[size_t(b) * pad + m];
            if (m >= M) tail = tail && sycl::bit_cast<uint32_t>(v) == 0u;
            else nan_scales += std::isnan(v), zero_scales += v == 0.0f;
        }
    check(tail, at + " the scales behind the last row are zero");
    check(std::all_of(got.begin() + long(n), got.end(), [](uint8_t b) { return b == 0xa5; }), at + " writes past its rows");
    rows_compared += size_t(M);
}
// A few special values, each in blocks of its own: NaN, both infinities, beyond 1e30, below 1e-30, zeros, subnormals.
std::vector<float> special(int M, int K, uint32_t seed) {
    return normals(size_t(M) * K, seed, [=](uint32_t i, float v) {
        const uint32_t block = i / 256, at = i % 256, kind = mix(block + seed) % 24;
        const bool here = at == mix(block) % 256;
        switch (kind) {
            case 0: return here ? kNan : v;
            case 1: return here ? kInf : v;
            case 2: return here ? -kInf : v;
            case 3: return here ? -3e30f : v;
            case 4: return v * 1e31f;
            case 5: return v * 1e-33f;
            case 6: return at & 1 ? -0.0f : 0.0f;
            case 7: return v * 1e-40f;
            case 8: return here ? 1e30f : v;
            case 9: return here ? v * 1e4f : v;
            case 10: return here ? -kNan : v;
            default: return v;
        }
    });
}
void quant_tests(sycl::queue& q) {
    for (int K : {kE, kWo, kFf, 256, 768}) {
        Rounded r(q, K);
        Buffer<float> x(q, size_t(512) * K);
        x.put(special(512, K, uint32_t(K)));
        for (int M : kRows) {
            const auto want = r.after(0x11, [&] { ref::quant32(q, x.p, r.s.p, M, K); });
            compare(r.after(0xa5, [&] { kq::launch_quant_p32(q, x.p, r.s.p, M, K); }), want, M, K, "quant_p32 K=" + std::to_string(K) + " M=" + std::to_string(M));
        }
    }
}

// ---- norm ------------------------------------------------------------------------------------------------------------------
void norm_tests(sycl::queue& q) {
    const size_t n = size_t(512) * kE;
    Rounded r(q, kE);
    const size_t cap = r.s.n - kGuard;
    Buffer<float> x(q, n + kGuard), x0(q, n), pm(q, n), pn(q, kE), w(q, kE), y(q, n);
    x0.put(normals(n, 6, [](uint32_t i, float v) { return mix(i) % 900 ? 3.0f * v : 200.0f * v; }));
    const auto arg = [&](int M) { return nf::PostNorm{x.p, pm.p, pn.p, kPostEps, w.p, M, kE, kEps}; };
    const auto old_norm = [&](int M) { mu::launch_post_add_rmsnorm(q, x.p, pm.p, pn.p, kPostEps, w.p, y.p, M, kE, kEps); };
    const auto reset = [&](int M) { q.memset(x.p, 0x5a, x.n * 4), q.memcpy(x.p, x0.p, size_t(M) * kE * 4); };
    pn.put(normals(kE, 7, [](uint32_t, float v) { return std::abs(0.02f * v) + 0.01f; }));
    for (int kind = 0; kind < 3; ++kind) {
        auto pmh = kind == 2 ? special(512, kE, 77) : normals(n, 5, [](uint32_t i, float v) { return mix(i + 3u) % 1000 ? 0.7f * v : 40.0f * v; });
        if (kind == 1)   // zero, tiny, huge, Inf and NaN rows, also as the last row of a launch
            for (int k = 0; k < kE; ++k) {
                pmh[size_t(1) * kE + k] = 0.0f;
                pmh[size_t(4) * kE + k] *= 1e-22f;
                pmh[size_t(6) * kE + k] *= 1e17f;
                if (k == 700) pmh[size_t(15) * kE + k] = kInf, pmh[size_t(16) * kE + k] = kNan, pmh[size_t(255) * kE + k] = -kInf;
            }
        pm.put(pmh);
        // Kind 1: the norm itself leaves the range of the quantizer, a kind of value per block.
        w.put(normals(kE, 8, [=](uint32_t i, float v) {
            const float a = std::abs(0.05f * v) + 0.2f;
            if (kind != 1) return a;
            switch (i / 256) {
                case 2: return a * 1e33f;
                case 5: return a * 1e-35f;
                case 7: return 0.0f;
                case 8: return -0.0f;
                case 11: return i % 256 == 17 ? kNan : a;
                case 13: return i % 256 == 200 ? kInf : a;
                case 17: return i % 256 == 255 ? -kInf : a;
                case 20: return i % 256 == 3 ? -1e36f : a;
                case 25: return a * 1e-41f;
                default: return a;
            }
        }));
        for (int M : kRows) {
            const std::string at = "post_norm kind=" + std::to_string(kind) + " M=" + std::to_string(M);
            reset(M);
            const auto want = r.after(0x11, [&] { old_norm(M), ref::quant32(q, y.p, r.s.p, M, kE); });
            const auto wx = x.get(size_t(M) * kE + kGuard);
            reset(M);
            compare(r.after(0xa5, [&] { must(nf::try_post_norm_kq_quant(q, arg(M), r.s.p, cap, true)); }), want, M, kE, at);
            const auto gx = x.get(wx.size());
            bool ok_res = gx.size() == wx.size();
            for (size_t i = 0; i < wx.size() && ok_res; ++i) {
                if (std::isnan(gx[i]) && std::isnan(wx[i])) continue;
                ok_res = !std::memcmp(&gx[i], &wx[i], 4);
            }
            check(ok_res, at + " residual");
        }
    }
    // Refusals. Nothing is submitted, so the pointers are never read.
    {
        const auto ok = [&](auto change, const void* s = nullptr, size_t c = 0) {
            nf::PostNorm a = arg(16);
            change(a);
            return nf::post_norm_kq_quant_ok(a, s ? s : r.s.p, c ? c : cap, true);
        };
        const auto same = [](nf::PostNorm&) {};
        const size_t need = kq::p32_scratch_bytes(16, kE);
        check(ok(same) && ok(same, nullptr, need) && !ok(same, nullptr, need - 1), "norm: capacity");
        check(!ok([](auto& a) { a.M = 1; }) && !ok([](auto& a) { a.M = 0; }) && !ok([](auto& a) { a.M = -5; }) && !ok([](auto& a) { a.M = 33; }) &&
              ok([](auto& a) { a.M = 2; }) && ok([](auto& a) { a.M = 32; }) && !ok([](auto& a) { a.M = std::numeric_limits<int>::max(); }), "norm: rows");
        check(!ok([](auto& a) { a.E = 4096; }) && !ok([](auto& a) { a.x = nullptr; }) && !ok([](auto& a) { a.pm = nullptr; }) &&
              !ok([](auto& a) { a.weight = nullptr; }) && !ok([](auto& a) { a.post_norm = nullptr; }) && !ok([](auto& a) { ++a.pm; }), "norm: shapes and pointers");
        check(!ok(same, r.s.p + 4) && !ok(same, x.p) && !ok(same, pm.p) && !ok(same, w.p) && !ok(same, pn.p) && !ok(same, x.p + size_t(15) * kE), "norm: overlap");
        check(!ok([&](auto& a) { a.pm = a.x; }) && !ok(same, reinterpret_cast<const void*>(~uintptr_t(63)), ~size_t(0)), "norm: aliases and wrap");
        check(!nf::try_post_norm_kq_quant(q, arg(16), r.s.p, need - 1, true), "norm: the launcher refuses");
        sycl::queue loose(q.get_context(), q.get_device());
        check(!nf::try_post_norm_kq_quant(loose, arg(16), r.s.p, cap, true), "norm: an out-of-order queue");
    }
}

// ---- gate ------------------------------------------------------------------------------------------------------------------
void gate_tests(sycl::queue& q) {
    const size_t n = size_t(512) * kWo;
    Rounded r(q, kWo);
    const size_t cap = r.s.n - kGuard;
    Buffer<float> x(q, n), y(q, n), g(q, n);
    for (int kind = 0; kind < 3; ++kind) {
        const auto xh = kind == 2 ? special(512, kWo, 31) : normals(n, 15, [](uint32_t i, float v) { return mix(i) % 500 ? 0.4f * v : 30.0f * v; });
        x.put(xh);
        g.put(kind == 1 ? normals(n, 16, [](uint32_t i, float v) {
            const float s[] = {0.0f, -0.0f, 104.9f, 105.1f, -104.9f, -105.1f, 88.0f, -88.0f, 1e30f, -1e30f, 1e-40f, kInf, -kInf, kNan};
            return mix(i) % 700 ? 40.0f * v : s[mix(i + 1u) % std::size(s)];
        }) : normals(n, 16, [](uint32_t, float v) { return 4.0f * v; }));
        for (int M : kRows) {
            const std::string at = "attn_gate kind=" + std::to_string(kind) + " M=" + std::to_string(M);
            const size_t c = size_t(M) * kWo;
            q.memcpy(y.p, x.p, c * 4);
            const auto want = r.after(0x11, [&] { launch_mul_sigmoid_gate(q, y.p, g.p, c), ref::quant32(q, y.p, r.s.p, M, kWo); });
            compare(r.after(0xa5, [&] { must(mu::try_attn_gate_kq_quant(q, x.p, g.p, r.s.p, cap, M, kWo, true)); }), want, M, kWo, at);
            const auto after = x.get(c);
            check(!std::memcmp(after.data(), xh.data(), c * 4), at + " leaves x alone");
        }
    }
    const auto ok = [&](const float* a, const float* b, const void* s, size_t c, int M, int K) { return mu::attn_gate_kq_quant_ok(a, b, s, c, M, K, true); };
    const size_t need = kq::p32_scratch_bytes(16, kWo);
    check(ok(x.p, g.p, r.s.p, need, 16, kWo) && !ok(x.p, g.p, r.s.p, need - 1, 16, kWo), "gate: capacity");
    check(!ok(x.p, g.p, r.s.p, cap, 1, kWo) && !ok(x.p, g.p, r.s.p, cap, 33, kWo) && !ok(x.p, g.p, r.s.p, cap, 16, 100) && !ok(x.p, g.p, r.s.p, cap, 16, 0) &&
          !ok(x.p, g.p, r.s.p, cap, -1, kWo) && !ok(x.p, g.p, r.s.p, cap, 16, -256), "gate: shapes");
    check(!ok(nullptr, g.p, r.s.p, cap, 16, kWo) && !ok(x.p, nullptr, r.s.p, cap, 16, kWo) && !ok(x.p, g.p, nullptr, cap, 16, kWo) && !ok(x.p + 1, g.p, r.s.p, cap, 16, kWo) &&
          !ok(x.p, g.p, x.p, cap, 16, kWo) && !ok(x.p, g.p, g.p + size_t(15) * kWo, cap, 16, kWo) &&
          !ok(x.p, g.p, reinterpret_cast<const void*>(~uintptr_t(63)), ~size_t(0), 16, kWo), "gate: pointers, overlap and wrap");
    check(!mu::try_attn_gate_kq_quant(q, x.p, g.p, r.s.p, need - 1, 16, kWo, true), "gate: the launcher refuses");
}

// ---- merge -----------------------------------------------------------------------------------------------------------------
void merge_tests(sycl::queue& q) {
    b70::GqaSplitKWorkspace splitk_ws;
    splitk_ws.reserve(q, b70::detail::kGqaSplitkRowCapFloats);
    constexpr size_t kParts = size_t(32) * 32 * 31;
    Rounded r(q, kWo);
    const size_t cap = r.s.n - kGuard;
    Buffer<float> po(q, kParts * 128), ms(q, kParts * 2), gate(q, size_t(32) * kWo), attn(q, size_t(32) * kWo);
    const auto old_merge = [&](const float* p, const float* s, int M, int splits) {
        constexpr int W = detail::kGqaSplitkNsg * 16;
        q.parallel_for(sycl::nd_range<1>(size_t(M) * 32 * 16, W), detail::GqaSplitKMergeKernel<128>{p, s, attn.p, 32, splits});
        launch_mul_sigmoid_gate(q, attn.p, gate.p, size_t(M) * kWo);
    };
    const auto rare = [](uint32_t i, uint32_t salt, uint32_t one_in) { return mix(i * 7u + salt) % one_in == 0; };
    const auto odd = [](uint32_t i) {
        const float v[] = {kNan, kInf, -kInf, -0.0f, 1e-41f, -3e-39f, 3e38f, -1e31f};
        return v[mix(i + 991u) % 8];
    };
    const auto put_ms = [&](int kind) {
        ms.put(normals(ms.n, 13u + kind, [=](uint32_t i, float v) {
            const bool empty = rare(i / 2, 5, 9);
            if (kind == 2 && rare(i, 6, 1500)) return odd(i);
            if (i & 1) return empty ? 0.0f : std::abs(v) * 3.0f + 0.5f;
            return empty ? -1.0e38f * mu::kLn2 : v * (kind ? 40.0f : 4.0f);
        }));
    };
    for (int kind = 0; kind < 4; ++kind) {   // normal, outliers, special values, tiny
        po.put(normals(po.n, 3u + kind, [=](uint32_t i, float v) {
            if (kind == 1 && rare(i, 1, 300)) v *= 1e4f;
            if (kind == 2 && rare(i, 2, 20000)) return odd(i);
            return kind == 3 ? v * (rare(i / 4096, 4, 2) ? 1e-39f : 1e-30f) : v;
        }));
        put_ms(kind);
        gate.put(normals(gate.n, 23u + kind, [=](uint32_t i, float v) { return kind == 1 && rare(i, 8, 50) ? v * 60.0f : kind == 2 && rare(i, 9, 3000) ? odd(i) : v * 2.0f; }));
        for (int M : {2, 5, 7, 8, 15, 16, 17, 24, 25, 31, 32})
            for (int splits : {2, 7, 15, 31}) {
                const auto want = r.after(0x11, [&] { old_merge(po.p, ms.p, M, splits), ref::quant32(q, attn.p, r.s.p, M, kWo); });
                q.memset(attn.p, 0x5a, attn.n * 4);
                compare(r.after(0xa5, [&] { must(mu::try_gqa16_merge_gate_kq_quant(q, po.p, ms.p, M, splits, gate.p, r.s.p, cap, true)); }), want, M, kWo,
                        "merge kind=" + std::to_string(kind) + " M=" + std::to_string(M) + " splits=" + std::to_string(splits));
            }
    }
    const auto ok = [&](int M, int s, const float* g, const void* sc, size_t c, const float* p = nullptr) { return mu::gqa16_merge_gate_kq_quant_ok(p ? p : po.p, ms.p, M, s, g, sc, c, true); };
    const size_t need = kq::p32_scratch_bytes(17, kWo);
    check(ok(17, 8, gate.p, r.s.p, need) && !ok(17, 8, gate.p, r.s.p, need - 1), "merge: capacity, and rows with an empty tile");
    check(!ok(1, 8, gate.p, r.s.p, cap) && !ok(33, 8, gate.p, r.s.p, cap) && !ok(8, 1, gate.p, r.s.p, cap) && !ok(8, 33, gate.p, r.s.p, cap) && !ok(-1, 8, gate.p, r.s.p, cap), "merge: shapes");
    check(!ok(8, 8, nullptr, r.s.p, cap) && !ok(8, 8, gate.p + 1, r.s.p, cap) && !ok(8, 8, gate.p, nullptr, cap) && !ok(8, 8, gate.p, r.s.p + 1, cap) && !ok(8, 8, gate.p, po.p, cap) &&
          !ok(8, 8, gate.p, ms.p, cap) && !ok(8, 8, gate.p, gate.p, cap) && !ok(8, 8, gate.p, r.s.p, cap, po.p + 8), "merge: pointers and overlap");
    check(!mu::gqa16_merge_gate_quant_ok(po.p, ms.p, 16, 8, {gate.p, r.s.p, cap, i8::Mode::p256, true, true}), "merge: the i8fast records are never written for a kq caller");

    // Behind the attention, as the graph calls it.
    constexpr int kPos = 2048, kCopies = 6;
    std::vector<std::unique_ptr<Buffer<half>>> k, v;
    Buffer<float> x(q, size_t(32) * kWo);
    x.put(normals(x.n, 41));
    for (int l = 0; l < kCopies; ++l)
        for (auto* c : {&k, &v}) {
            const auto f = normals(size_t(kPos + 32) * 256, 50u + uint32_t(l) * 2 + (c == &v));
            c->push_back(std::make_unique<Buffer<half>>(q, f.size()));
            c->back()->put(std::vector<half>(f.begin(), f.end()));
        }
    gate.put(normals(gate.n, 23u, [](uint32_t, float f) { return 2.0f * f; }));
    const float scale = 1.0f / std::sqrt(128.0f);
    const auto attend = [&](int l, int M, int pos, bool fuse) {
        const mu::GqaGateQuant g = fuse ? mu::GqaGateQuant{gate.p, r.s.p, cap, i8::Mode::p256, true, true} : mu::GqaGateQuant{};
        bool merged = false;
        if (M > 16) must(mu::try_launch_muse_gqa16_xmx_wide(q, splitk_ws, x.p, k[l]->p, v[l]->p, attn.p, M, pos, 32, 2, 128, scale, 2048, nullptr, g, &merged));
        else must(mu::try_launch_muse_gqa16_xmx(q, splitk_ws, x.p, k[l]->p, v[l]->p, attn.p, M, pos, 32, 2, 128, scale, 2048, nullptr, g, &merged));
        return merged;
    };
    for (int M : {2, 5, 8, 9, 16, 17, 31, 32})
        for (int pos : {0, 40, 316, 2048}) {
            const std::string at = "attention M=" + std::to_string(M) + " pos=" + std::to_string(pos);
            const auto want = r.after(0x11, [&] { check(!attend(0, M, pos, false), at + " without gq"); launch_mul_sigmoid_gate(q, attn.p, gate.p, size_t(M) * kWo); ref::quant32(q, attn.p, r.s.p, M, kWo); });
            q.memset(attn.p, 0x5a, attn.n * 4);
            compare(r.after(0xa5, [&] { if (!attend(0, M, pos, true)) must(mu::try_attn_gate_kq_quant(q, attn.p, gate.p, r.s.p, cap, M, kWo, true)); }), want, M, kWo, at);
        }
    {   // A refused merge leaves the attention output, as before.
        bool merged = true;
        q.memset(attn.p, 0x5a, attn.n * 4);
        must(mu::try_launch_muse_gqa16_xmx(q, splitk_ws, x.p, k[0]->p, v[0]->p, attn.p, 16, 2048, 32, 2, 128, scale, 2048, nullptr,
                                           {gate.p, r.s.p, kq::p32_scratch_bytes(16, kWo) - 1, i8::Mode::p256, true, true}, &merged));
        const auto got = attn.get(size_t(16) * kWo);
        attend(0, 16, 2048, false);
        check(!merged && same_bits(got, attn.get(got.size())), "a refused merge falls back to the attention output");
    }
}


void sink_tests(sycl::queue& q) {
    quant_tests(q), norm_tests(q), gate_tests(q), merge_tests(q);
    std::printf("NUM  rounded rows compared: %zu, with %zu NaN and %zu zero scales\n", rows_compared, nan_scales, zero_scales);
}

// ---- split ----------------------------------------------------------------------------------------------------------------
size_t split_cells = 0, odd_values = 0;
// Rows 0 .. 15 and 16 .. of x, each rounded and run on its own, MT = 2.
template <class Kr>
void slices(sycl::queue& q, kq::Mats m, const float* x, uint8_t* act, int K, int M) {
    float* const y = m.y[0];
    for (int m0 = 0; m0 < M; m0 += 16) {
        const int rows = std::min(16, M - m0);
        m.y[0] = y + size_t(m0) * m.n[0];
        ref::quant32(q, x + size_t(m0) * K, act, rows, K);
        kq::submit<Kr>(q, int8_args(m, act, K, rows), m.n[0]);
    }
}
template <class Q>
void split_tests(sycl::queue& q) {
    constexpr uint32_t T = Q::TYPE;
    Buffer<uint8_t> tmp(q, size_t(64) << 20), act(q, kq::p32_scratch_bytes(32, kFf));
    for (const auto& [N, K] : {std::pair{2048, kE}, std::pair{2048, kWo}, std::pair{1024, kFf}, std::pair{kFf, kE}})
        for (int kind = 0; kind < 2; ++kind) {   // plain; odd weights and rows
            if (N == kFf && kIsQ8<Q>) continue;
            auto h0 = random_blocks(kRaw<Q>, N, K, 11 + kind), h1 = random_blocks(kRaw<Q>, N, K, 17 + kind);
            if (kind && !kIsQ8<Q>) odd_scales(T, h0, N, K, 5), odd_scales(T, h1, N, K, 6);
            Buffer<uint8_t> g(q, h0.size()), u(q, h1.size());
            load_weights(q, T, h0, g.p, N, K, tmp), load_weights(q, T, h1, u.p, N, K, tmp);
            auto hx = normals(size_t(32) * K, 23 + kind);
            if (kind) {
                const float size[16] = {1, 1e-20f, 1e-26f, 1e13f, 1, 1e-37f, 1e28f, 0, 1, 1e-16f, 1e16f, 3e-29f, 1, 1e-22f, 1e-12f, 1};
                for (int m = 0; m < 32; ++m)
                    for (int k = 0; k < K; ++k) hx[size_t(m) * K + k] *= size[(m + m / 16) % 16];
                hx[size_t(4) * K + 77] = kNan, hx[size_t(12) * K + 200] = -kInf, hx[size_t(20) * K + 40] = kInf, hx[size_t(31) * K + 250] = kNan;
            }
            Buffer<float> x(q, hx.size()), y(q, size_t(32) * N + kGuard);
            Buffer<uint8_t> out(q, size_t(32) * N * 4 + kGuard);
            x.put(hx);
            for (int M : kRows) {
                const std::string at = std::string("split ") + kq_name(T) + " N=" + std::to_string(N) + " K=" + std::to_string(K) + " kind=" + std::to_string(kind) + " M=" + std::to_string(M);
                const auto pair = [&]<class K2, class K4>(bool gu, const std::string& what) {
                    kq::Mats m{.type = T};
                    m.add(g.p, y.p, N);
                    if (gu) m.add(u.p, nullptr, N);
                    q.fill(y.p, -7.0f, y.n);
                    slices<K2>(q, m, x.p, act.p, K, M);
                    const auto want = y.get(y.n);
                    q.fill(y.p, -7.0f, y.n);
                    ref::quant32(q, x.p, act.p, M, K);
                    kq::submit<K4>(q, int8_args(m, act.p, K, M), N);
                    check(same_bits(y.get(y.n), want), at + what);
                    for (size_t i = 0; i < size_t(M) * N; ++i) odd_values += !std::isfinite(want[i]) || (want[i] != 0 && std::abs(want[i]) < 1.2e-38f);
                    ++split_cells;
                };
                const auto project = [&]<int WK>() { pair.template operator()<Project<Q, WK, true, 2>, Project<Q, WK, true, 4>>(false, " WK=" + std::to_string(WK)); };
                project.template operator()<2>(), project.template operator()<3>(), project.template operator()<4>();
                if constexpr (kIsQ8<Q>) project.template operator()<6>(), project.template operator()<8>();
                if constexpr (!kIsQ8<Q>) {
                    project.template operator()<1>();
                    pair.template operator()<GateUp<Q, false, 2>, GateUp<Q, false, 4>>(true, " gate_up");
                    if (N % 256) continue;
                    // y holds SiLU(gate) * up of all rows now.
                    const size_t need = kq::p32_scratch_bytes(M, N);
                    q.memset(out.p, 0xa5, out.n);
                    ref::quant32(q, y.p, out.p, M, N);
                    const auto want = out.get(out.n);
                    kq::Mats m{.type = T};
                    m.add(g.p, reinterpret_cast<float*>(out.p), N), m.add(u.p, nullptr, N);
                    const auto rows = [&]<class Kr>(const char* what) {
                        q.memset(out.p, 0xa5, out.n);
                        kq::submit<Kr>(q, int8_args(m, act.p, K, M), N);
                        const auto got = out.get(out.n);
                        size_t diff = 0;
                        for (size_t i = 0; i < got.size(); ++i) diff += got[i] != want[i];
                        check(!diff, at + what + ": " + std::to_string(diff) + " of " + std::to_string(need) + " bytes differ");
                        ++split_cells;
                    };
                    if (M <= 16) rows.template operator()<GateUp<Q, true, 2>>(" P32_OUT MT=2");
                    rows.template operator()<GateUp<Q, true, 4>>(" P32_OUT MT=4");
                }
            }
        }
}
void split_all(sycl::queue& q) {
    split_tests<kq::Q5>(q), split_tests<kq::Q6>(q), split_tests<Q8>(q);
    std::printf("NUM  split: %zu cells byte for byte, %zu values NaN, Inf or subnormal\n", split_cells, odd_values);
    check(odd_values > 0, "split: odd values occurred");
}

// ---- error ----------------------------------------------------------------------------------------------------------------
std::vector<double> reference(uint32_t raw_type, const uint8_t* raw, const std::vector<int>& cols, int K, const std::vector<float>& x, int M) {
    const size_t C = cols.size();
    std::vector<double> out(size_t(M) * C);
    double* const o = out.data();
    const float* const xs = x.data();
    const int* const c = cols.data();
    parallel(C, [=](size_t i) {
        std::vector<float> w(K);
        dequant_row(raw_type, raw + size_t(c[i]) * ggml_row_bytes(raw_type, K), w.data(), K);
        for (int m = 0; m < M; ++m) {
            double s = 0;
            for (int k = 0; k < K; ++k) s += double(w[k]) * xs[size_t(m) * K + k];
            o[size_t(m) * C + i] = s;
        }
    });
    return out;
}
double rel(const std::vector<float>& got, const std::vector<int>& cols, int N, const std::vector<double>& want, int M) {
    double num = 0, den = 0;
    for (int m = 0; m < M; ++m)
        for (size_t i = 0; i < cols.size(); ++i) {
            const double w = want[size_t(m) * cols.size() + i], d = got[size_t(m) * N + cols[i]] - w;
            num += d * d, den += w * w;
        }
    return std::isfinite(num) ? std::sqrt(num / std::max(den, 1e-300)) : double(INFINITY);
}
// SiLU(a) * b of normals, with a few large values: what `down` reads.
std::vector<float> ff_rows(int M, int K, bool heavy) {
    const auto a = normals(size_t(M) * K, 71), b = normals(size_t(M) * K, 72);
    std::vector<float> v(a.size());
    for (size_t i = 0; i < v.size(); ++i) {
        const float g = 1.5f * a[i];
        v[i] = g / (1.0f + std::exp(-g)) * b[i] * (heavy && mix(uint32_t(i) + 9u) % 700 == 0 ? 25.0f : 1.0f);
    }
    return v;
}
template <class Q>
void error_tests(sycl::queue& q) {
    constexpr int N = kE, K = kFf;
    Buffer<uint8_t> act(q, kq::scratch_bytes(32, K) + kq::p32_scratch_bytes(32, K)), tmp(q, size_t(64) << 20);
    const auto h = random_blocks(kRaw<Q>, N, K, 1);
    Buffer<uint8_t> w(q, h.size());
    load_weights(q, Q::TYPE, h, w.p, N, K, tmp);
    Buffer<float> x(q, size_t(32) * K), y(q, size_t(32) * N);
    std::vector<int> cols;
    for (int i = 0; i < 32; ++i) cols.push_back(i), cols.push_back(32 + int(mix(uint32_t(i)) % uint32_t(N - 64))), cols.push_back(N - 32 + i);
    for (bool heavy : {false, true}) {
        const auto hx = ff_rows(32, K, heavy);
        x.put(hx);
        const auto want = reference(kRaw<Q>, h.data(), cols, K, hx, 32);
        kq::Mats m{.type = Q::TYPE};
        m.add(w.p, y.p, N);
        kq::launch_quant(q, x.p, act.p, 16, K);
        kq::submit<Project<Q, 4, false>>(q, int8_args(m, act.p, K, 16), N);
        const double a = rel(y.get(size_t(16) * N), cols, N, want, 16);
        kq::launch_quant_p32(q, x.p, act.p, 16, K);
        kq::submit<Project<Q, 4, true, 2>>(q, int8_args(m, act.p, K, 16), N);
        const double b = rel(y.get(size_t(16) * N), cols, N, want, 16);
        kq::launch_quant_p32(q, x.p, act.p, 32, K);
        kq::submit<Project<Q, 4, true, 4>>(q, int8_args(m, act.p, K, 32), N);
        const double c = rel(y.get(size_t(32) * N), cols, N, want, 32);
        std::printf("NUM  relL2 %-6s %-12s M=16 p256 %.4e, p32 %.4e (%.2fx lower), M=32 p32 %.4e\n", kq_name(Q::TYPE), heavy ? "heavy-tailed" : "plain", a, b, a / b, c);
        check(a < 0.05 && b < a && c < a, std::string("error ") + kq_name(Q::TYPE));
    }
}
void error_all(sycl::queue& q) { error_tests<kq::Q5>(q), error_tests<kq::Q6>(q), error_tests<Q8>(q); }

// ---- launch ---------------------------------------------------------------------------------------------------------------
template <class G, class D>
void launch_tests(sycl::queue& q) {
    const std::string at = std::string("launch ") + kq_name(G::TYPE) + "+" + kq_name(D::TYPE);
    Buffer<uint8_t> tmp(q, size_t(64) << 20);
    const auto hg = random_blocks(G::TYPE, 2 * kFf, kE, 31), hd = random_blocks(kRaw<D>, kE, kFf, 32);
    Buffer<uint8_t> g(q, hg.size()), d(q, hd.size());
    load_weights(q, G::TYPE, hg, g.p, 2 * kFf, kE, tmp), load_weights(q, D::TYPE, hd, d.p, kE, kFf, tmp);
    const size_t cap = i8::prefill_packed_bytes(kFf), room = size_t(512) * kFf * 4;
    Buffer<uint8_t> act(q, cap);
    Buffer<float> norm(q, size_t(512) * kE), ff(q, room / 4), y(q, size_t(32) * kE);
    const auto hx = normals(size_t(32) * kE, 33);
    const auto up = [&](float* to) {
        kq::Mats m{.type = G::TYPE};
        m.add(g.p, to, kFf), m.add(g.p + weight_bytes(G::TYPE, kFf, kE), nullptr, kFf);
        return m;
    };
    const auto down_to = [&](float* to) { kq::Mats m{.type = D::TYPE}; m.add(d.p, to, kE); return m; };
    const auto ok8 = [&](const kq::Mats& m, const float* x, const void* s, size_t c, int K, int M, bool same, bool p32) {
        return kIsQ8<D> ? q8p::int8_ok(m, x, s, c, K, M, same, p32) : kq::int8_ok(m, x, s, c, K, M, false, same, p32);
    };
    const auto try8 = [&](const kq::Mats& m, const float* x, void* s, size_t c, int K, int M, bool same) {
        return kIsQ8<D> ? q8p::try_int8(q, m, x, s, c, K, M, same, 0, true) : kq::try_int8(q, m, x, s, c, K, M, false, same, 0, true);
    };
    const auto ok32 = [&](const kq::Mats& m, const void* s, size_t c, int K, int M) { return kIsQ8<D> ? q8p::int8_p32_ok(m, s, c, K, M) : kq::int8_p32_ok(m, s, c, K, M); };
    const auto try32 = [&](sycl::queue& on, const kq::Mats& m, const void* s, size_t c, int K, int M) {
        return kIsQ8<D> ? q8p::try_int8_p32(on, m, s, c, K, M) : kq::try_int8_p32(on, m, s, c, K, M);
    };
    for (int M : kRows) {   // FP32 between the launches, then as the graph: `down` writes over the x of gate / up
        norm.put(hx);
        if (M > 16 && kq::gu32_p32_env()) {   // as many threads split K as below: the bits depend on it
            kq::launch_quant_p32(q, norm.p, act.p, M, kE);
            kq::submit<kq::SplitKernel<G, kq::kGu32Ks, 1, 1, true, 0, true, false, 4>>(q, int8_args(up(ff.p), act.p, kE, M), kFf);
        } else must(kq::try_int8(q, up(ff.p), norm.p, act.p, cap, kE, M, true, false, 0, true));
        must(try8(down_to(y.p), ff.p, act.p, cap, kFf, M, false));
        const auto want = y.get(size_t(M) * kE);
        q.fill(ff.p, kNan, size_t(M) * kFf);
        kq::launch_quant_p32(q, norm.p, act.p, M, kE);
        const bool same = M % 2;
        if (same) q.fill(norm.p, kNan, size_t(M) * kE);
        check(kq::gate_up_p32_ok(up(ff.p), norm.p, act.p, cap, kE, M, same, room, true) && ok32(down_to(norm.p), ff.p, room, kFf, M), at + " is taken");
        must(kq::try_int8(q, up(ff.p), norm.p, act.p, cap, kE, M, true, same, room, true));
        must(try32(q, down_to(norm.p), ff.p, room, kFf, M));
        check(same_bits(norm.get(want.size()), want) && std::all_of(want.begin(), want.end(), [](float v) { return std::isfinite(v); }), at + " M=" + std::to_string(M) + " bits");
    }
    // Refusals. Nothing is submitted.
    constexpr int kMax = std::numeric_limits<int>::max();
    const size_t n32 = kq::p32_scratch_bytes(32, kFf), e32 = kq::p32_scratch_bytes(32, kE);
    const auto gu = [&](const kq::Mats& m, int M, size_t c, bool same = true, bool p32 = true, size_t have = 0, const void* s = nullptr) {
        return kq::gate_up_p32_ok(m, norm.p, s ? s : act.p, have ? have : cap, kE, M, same, c, p32);
    };
    check(gu(up(ff.p), 32, n32) && !gu(up(ff.p), 32, n32 - 1) && !gu(up(ff.p), 32, 0) && gu(up(ff.p), 32, n32, true, true, e32) && !gu(up(ff.p), 32, n32, true, true, e32 - 1), at + " gate / up: capacities");
    check(gu(up(ff.p), 2, room) && gu(up(ff.p), 17, room) && !gu(up(ff.p), 1, room) && !gu(up(ff.p), 0, room) && !gu(up(ff.p), -3, room) && !gu(up(ff.p), 33, room) && !gu(up(ff.p), kMax, ~size_t(0)), at + " gate / up: rows");
    const bool gu32 = kq::gu32_p32_env();
    check(gu(up(ff.p), 16, room, true, false) && (gu32 ? gu(up(ff.p), 17, room, true, false) && gu(up(ff.p), 32, room, true, false) : !gu(up(ff.p), 17, room, true, false) && !gu(up(ff.p), 32, room, true, false)) &&
          !gu(up(ff.p), 33, room, true, false) &&
          !kq::gate_up_p32_ok(up(ff.p), norm.p, act.p, cap, kE, 17, true, room, false, /*allow_m32=*/false), at + " gate / up: from scales per 256 K up to 32 rows, or 16 without allow_m32");
    check(!gu(up(reinterpret_cast<float*>(act.p)), 32, room) && !gu(up(reinterpret_cast<float*>(g.p)), 32, room) && !gu(up(norm.p), 32, room, false) && !gu(up(ff.p + 1), 32, room) && !gu(up(nullptr), 32, room) &&
          !gu(up(ff.p), 32, room, true, true, cap, g.p) && !gu(up(ff.p), 32, room, false, true, cap, norm.p), at + " gate / up: overlap and alignment");
    auto odd = up(ff.p);
    odd.n[0] = odd.n[1] = kFf - 32;
    check(!gu(odd, 32, room), at + " gate / up: a width that `down` cannot read");
    check(!kq::try_int8(q, up(ff.p), norm.p, act.p, cap, kE, 33, true, true, room, true) && !kq::try_int8(q, up(ff.p), norm.p, act.p, cap, kE, 33, true, true, room) &&
          !kq::try_int8(q, up(ff.p), norm.p, act.p, cap, kE, 32, false, true, room, true) && !kq::try_int8(q, up(ff.p), norm.p, act.p, cap, kE, 33, true, true, 0, true), at + " gate / up: the launcher refuses");
    const auto dn = [&](const void* s, size_t c, int M, int K = kFf) { return ok32(down_to(norm.p), s, c, K, M); };
    check(dn(ff.p, n32, 32) && !dn(ff.p, n32 - 1, 32) && dn(ff.p, room, 17) && !dn(ff.p, room, 33) && !dn(ff.p, room, 1) && !dn(ff.p, room, -1) && !dn(ff.p, room, 16, 100) && !dn(ff.p, room, 16, 65536), at + " p32_ok: shapes");
    check(!dn(nullptr, room, 32) && !dn(ff.p + 1, room, 32) && !dn(norm.p, room, 32) && !dn(d.p, room, 32) && !dn(reinterpret_cast<const void*>(~uintptr_t(63)), ~size_t(0), 32), at + " p32_ok: pointers");
    const auto in = [&](const void* s, size_t c, int M, bool same = false, bool p32 = true, float* to = nullptr) { return ok8(down_to(to ? to : norm.p), ff.p, s, c, kFf, M, same, p32); };
    check(in(act.p, n32, 32) && !in(act.p, n32 - 1, 32) && !in(act.p, cap, 33) && in(act.p, cap, 33, false, false) && !in(act.p, cap, 1) && !in(act.p, cap, -1) && !in(act.p, cap, kMax) &&
          in(act.p, kq::scratch_bytes(32, kFf), 32, false, false) && !in(act.p, kq::scratch_bytes(32, kFf), 32), at + " int8_ok: capacity and rows");
    check(!in(nullptr, cap, 32) && !in(act.p + 4, cap, 32) && !in(ff.p, cap, 32) && in(ff.p, cap, 32, true) && !in(act.p, cap, 32, true, true, reinterpret_cast<float*>(act.p + n32 - 64)) &&
          in(act.p, cap, 32, true, true, reinterpret_cast<float*>(act.p + n32)), at + " int8_ok: overlap to the byte");
    if constexpr (kIsQ8<D>) check(!q8p::try_int8(q, down_to(norm.p), ff.p, act.p, cap, kFf, 32, true, 4, true), at + " force_ks is for scales per 256 K");
    sycl::queue loose(q.get_context(), q.get_device());
    check(!try32(loose, down_to(norm.p), ff.p, room, kFf, 32) && !kq::try_int8(loose, up(ff.p), norm.p, act.p, cap, kE, 32, true, true, room, true), at + " an out-of-order queue");
}
// The launchers take the split of K that the sweep found: the sums, and so the bits, are those of that kernel.
template <class Q, int N, int K, int KS2, int KS4>
void table_test(sycl::queue& q) {
    Buffer<uint8_t> tmp(q, size_t(64) << 20), act(q, kq::p32_scratch_bytes(32, K));
    const auto h = random_blocks(kRaw<Q>, N, K, 51);
    Buffer<uint8_t> w(q, h.size());
    load_weights(q, Q::TYPE, h, w.p, N, K, tmp);
    Buffer<float> x(q, size_t(32) * K), y(q, size_t(32) * N);
    x.put(normals(x.n, 52));
    kq::Mats m{.type = Q::TYPE};
    m.add(w.p, y.p, N);
    const auto at = [&]<int MT, int KS>() {
        constexpr int M = MT * 8;
        kq::launch_quant_p32(q, x.p, act.p, M, K);
        kq::submit<Project<Q, KS, true, MT>>(q, int8_args(m, act.p, K, M), N);
        const auto want = y.get(size_t(M) * N);
        kq::submit<Project<Q, KS == 4 ? 3 : 4, true, MT>>(q, int8_args(m, act.p, K, M), N);
        const bool tells = !same_bits(y.get(want.size()), want);
        if constexpr (kIsQ8<Q>) must(q8p::try_int8(q, m, x.p, act.p, act.n, K, M, false, 0, true));
        else must(kq::try_int8(q, m, x.p, act.p, act.n, K, M, false, false, 0, true));
        check(tells && same_bits(y.get(want.size()), want), std::string("table ") + kq_name(Q::TYPE) + " N=" + std::to_string(N) + " K=" + std::to_string(K) + " M=" + std::to_string(M) + ": not WK=" + std::to_string(KS));
    };
    at.template operator()<2, KS2>(), at.template operator()<4, KS4>();
}
void launch_all(sycl::queue& q) {
    table_test<kq::Q5, 4096, kE, 4, 4>(q), table_test<kq::Q5, 8192, kE, 3, 4>(q), table_test<kq::Q5, kE, kWo, 4, 4>(q);
    table_test<kq::Q6, 4096, kE, 4, 4>(q), table_test<kq::Q6, 8192, kE, 3, 3>(q), table_test<kq::Q6, kE, kWo, 3, 4>(q);
    if (kq::gu32_p32_env()) table_test<kq::Q5, kE, kFf, 4, kq::kDown32Ks>(q), table_test<kq::Q6, kE, kFf, 3, kq::kDown32Ks>(q);
    else table_test<kq::Q5, kE, kFf, 4, 4>(q), table_test<kq::Q6, kE, kFf, 3, 3>(q);
    table_test<Q8, 4608, kE, 4, 4>(q), table_test<Q8, 8704, kE, 2, 3>(q), table_test<Q8, kE, kWo, 4, 4>(q), table_test<Q8, kE, kFf, 4, 4>(q);
    launch_tests<kq::Q5, kq::Q5>(q), launch_tests<kq::Q6, kq::Q6>(q), launch_tests<kq::Q5, Q8>(q), launch_tests<kq::Q6, Q8>(q);
    float a[2] = {};
    i8::ScratchUse use;
    kq::ScratchTag tag;
    tag.set(use, a, 16, kE, true);
    check(tag.holds(use, a, 16, kE, true) && !tag.holds(use, a, 16, kE, false) && !tag.holds(use, a, 16, kE) && !tag.holds(use, a, 15, kE, true) && !tag.holds(use, a + 1, 16, kE, true) && !tag.holds(use, a, 16, kWo, true), "tag: p32 rows");
    tag.set(use, a, 16, kE);
    check(tag.holds(use, a, 16, kE) && !tag.holds(use, a, 16, kE, true), "tag: p256 rows");
    use.int8 = {};
    check(!tag.holds(use, a, 16, kE), "tag: another kernel wrote the scratch");
}
static_assert(kq::p32_scratch_bytes(33, kFf) == 0 && kq::p32_scratch_bytes(1, kFf) == 0 && kq::p32_scratch_bytes(32, 32768 + 256) == 0 && kq::p32_scratch_bytes(-1, -256) == 0);
static_assert([] { for (int M = 2; M <= 32; ++M) if (kq::p32_scratch_bytes(M, kFf) > size_t(M) * kFf * 4) return false; return true; }());
#endif
void device_tests(const Options& o) {
    sycl::queue q(sycl::gpu_selector_v, [](sycl::exception_list l) { for (auto& e : l) std::rethrow_exception(e); }, sycl::property::queue::in_order{});
    const auto name = q.get_device().get_info<sycl::info::device::name>();
    std::printf("DEV %s driver %s\n", name.c_str(), q.get_device().get_info<sycl::info::device::driver_version>().c_str());
    check(name.find("B70") != std::string::npos, "expected an Arc Pro B70, got " + name);
    Buffer<uint8_t> flush(q, kFlush);
    const auto stage = [&](const char* what, const std::function<void()>& run) {
        if (!o.only.empty() && o.only != what) return;
        ++stages;
        const auto start = std::chrono::steady_clock::now();
        run();
        q.wait_and_throw();
        std::printf("STAGE %s %.1f s, checks=%d failures=%d\n", what, std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count(), checks, failures);
        std::fflush(stdout);
    };
#ifndef W2G_SWEEP_ONLY
    stage("sinks", [&] { sink_tests(q); });
    stage("split", [&] { split_all(q); });
    stage("error", [&] { error_all(q); });
    stage("launch", [&] { launch_all(q); });
#endif
    if (o.bench) stage("sweep", [&] { sweep_all(q, o, flush.p); });
}
} // namespace

#ifdef W2G_SWEEP_ONLY
constexpr bool kSweepOnly = true;
#else
constexpr bool kSweepOnly = false;
#endif
int main(int argc, char** argv) {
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
    std::printf("GPU_MUSE_2G%s %s checks=%d failures=%d\n", !o.only.empty() || !o.bench || kSweepOnly ? "_PARTIAL" : "", failures ? "FAIL" : "PASS", checks, failures);
    return failures ? 1 : 0;
}
