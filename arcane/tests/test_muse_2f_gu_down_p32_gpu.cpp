// Muse Glimmer 1.5 on one B70, wave 2F: gate / up of Q5_K and Q6_K that leaves SiLU(gate) * up as rounded rows with one scale per row
// and 32 K for `down`, and the split of K for the projections up to 16 rows.
//   rows    the fused rows against SplitKernel on FP32 + a quantizer of its own (Quant32), byte for byte
//   error   `down` on these rows and on kq::launch_quant's against FP64, every split and cache hint
//   launch  the launchers: refusals, and the chain that the graph runs
//   chain   L2-cold times of gate / up + down against the three launches of wave 2E
//   sweep   L2-cold times of every split of K, for the matrix types in -DKQF_SWEEP=1 (Q5_K) | 2 (Q6_K) | 4 (Q8_0_P). Slow to build, so
//           one build per type is best; without it only the graph's kernels are built
//
//   (no flag)    everything built. The last line is GPU_MUSE_2F PASS or FAIL.
//   --only NAME  one stage     --no-bench     --rounds N   ABBA rounds per cell (default 5: ten times per arm)
// Compile with the flags of scripts/build.sh; the bit comparisons mean nothing with others. All data is synthetic.
#include "../src/models/muse_glimmer_kq_int8.hpp"
#include "../src/models/muse_glimmer_q8p_int8.hpp"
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
struct Arm {
    std::string name;
    std::function<void(int layer)> run;
    size_t bytes = 0;   // of weights per layer, when they are not those of the cell
};
constexpr double kPeak = 608.0;   // GB/s, 256 bits of GDDR6 at 19 Gbps. More means that the weights did not come from the DRAM
// Median microseconds per arm and layer, in the order 1 2 .. n n .. 2 1, L2 flushed before each. The first round warms up.
void bench(sycl::queue& q, uint8_t* flush, const std::string& cell, const std::vector<Arm>& arms, int layers, size_t bytes, int rounds) {
    const int n = int(arms.size());
    std::vector<std::vector<double>> t(n);
    for (int round = -1; round < rounds; ++round)
        for (int i = 0; i < 2 * n; ++i) {
            const int a = i < n ? i : 2 * n - 1 - i;
            q.memset(flush, 0x5a ^ (i & 63), kFlush).wait_and_throw();
            const auto start = std::chrono::steady_clock::now();
            for (int l = 0; l < layers; ++l) arms[a].run(l);
            q.wait_and_throw();
            if (round >= 0) t[a].push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count() / layers);
        }
    double first = 0;
    for (int a = 0; a < n; ++a) {
        auto& v = t[a];
        std::sort(v.begin(), v.end());
        const double us = (v[(v.size() - 1) / 2] + v[v.size() / 2]) / 2;
        if (!a) first = us;
        std::printf("BENCH %-22s %-22s %9.1f us", cell.c_str(), arms[a].name.c_str(), us);
        const double rate = double(arms[a].bytes ? arms[a].bytes : bytes) / us * 1e-3;
        std::printf(" %7.1f GB/s", rate);
        check(rate < kPeak, cell + " " + arms[a].name + " reads faster than the memory: " + std::to_string(rate) + " GB/s");
        std::printf("  x%.3f  (min %.1f)\n", first / us, v.front());
    }
    std::fflush(stdout);
}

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
template <class Q, int WK, int L1, bool P32>
struct ProjectOf { using type = kq::SplitKernel<Q, WK, 1, 1, false, L1 != 0, P32>; };
template <int WK, int L1, bool P32>
struct ProjectOf<Q8, WK, L1, P32> { using type = q8p::Q8SplitKernel<WK, 1, q8p::Hint(L1), P32>; };
template <class Q, int WK, int L1, bool P32> using Project = typename ProjectOf<Q, WK, L1, P32>::type;
// Threads that the launchers take for `down` on rows with a scale per 32 K.
template <class Q> constexpr int graph_ks() {
    if constexpr (kIsQ8<Q>) return q8p::kP32Ks;
    else return kq::kUnevenKs<Q>;
}
template <class Q> using GateUp = kq::SplitKernel<Q, 1, 1, 1, true>;
template <class Q> using GateUpRows = kq::SplitKernel<Q, 1, 1, 2, true, false, false, true>;
size_t weight_bytes(uint32_t type, int N, int K) { return type == GGML_Q8_0_P ? q8p::weight_bytes(N, K) : kq::weight_bytes(type, N, K); }

template <class F>
void each_type(F f) { f.template operator()<kq::Q5>(), f.template operator()<kq::Q6>(); }
#ifdef KQF_SWEEP
constexpr int kTypes = KQF_SWEEP;
#else
constexpr int kTypes = 7;
#endif
template <class F>
void each_type3(F f) {
    if constexpr (kTypes & 1) f.template operator()<kq::Q5>();
    if constexpr (kTypes & 2) f.template operator()<kq::Q6>();
    if constexpr (kTypes & 4) f.template operator()<Q8>();
}

kq::Args int8_args(const kq::Mats& m, const void* scratch, int K, int M) {
    kq::Args a = kq::args(m, K, M);
    a.x = static_cast<const int8_t*>(scratch), a.scale = reinterpret_cast<const float*>(a.x + size_t(M) * K), a.pad = kq::pad32(M);
    return a;
}
// Raw blocks as the matrix that the kernels read.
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

// ---- rows -----------------------------------------------------------------------------------------------------------------
constexpr int kSmallM[] = {2, 3, 5, 7, 8, 9, 12, 15, 16};
struct Seen { size_t nan = 0, inf = 0, zero = 0, minus_zero = 0, subnormal = 0, huge = 0, tiny = 0, nan_scale = 0, zero_scale = 0, blocks = 0; } seen;

// The block scales of whole rows of the matrix become 0, Inf, NaN, huge or tiny, so that single columns of SiLU(gate) * up do.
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
template <class Q>
void rows_tests(sycl::queue& q) {
    constexpr uint32_t T = Q::TYPE;
    Buffer<uint8_t> scratch(q, i8::prefill_packed_bytes(kE)), tmp(q, size_t(64) << 20);
    size_t cells = 0;
    for (const auto& [N, K] : {std::pair{kFf, kE}, std::pair{2048, 512}, std::pair{256, 256}})
        for (int kind = 0; kind < 3; ++kind) {   // plain, odd weights, odd rows as well
            auto hg = random_blocks(T, N, K, 11 + kind), hu = random_blocks(T, N, K, 17 + kind);
            if (kind) odd_scales(T, hg, N, K, 5), odd_scales(T, hu, N, K, 6);
            Buffer<uint8_t> g(q, hg.size()), u(q, hu.size());
            load_weights(q, T, hg, g.p, N, K, tmp), load_weights(q, T, hu, u.p, N, K, tmp);
            auto hx = normals(size_t(16) * K, 23 + kind);
            if (kind == 2) {
                const float size[16] = {1, 1e-20f, 1e-26f, 1e13f, 1, 1e-37f, 1e28f, 0, 1, 1e-16f, 1e16f, 3e-29f, 1, 1e-22f, 1e-12f, 1};
                for (int m = 0; m < 16; ++m)
                    for (int k = 0; k < K; ++k) hx[size_t(m) * K + k] *= size[m];
                hx[size_t(4) * K + 77] = kNan, hx[size_t(12) * K + 200] = -kInf;
            }
            Buffer<float> x(q, hx.size()), y(q, size_t(16) * N);
            Buffer<uint8_t> out(q, y.n * 4 + kGuard);
            x.put(hx);
            for (int M : kSmallM) {
                const std::string at = std::string("rows ") + kq_name(T) + " N=" + std::to_string(N) + " kind=" + std::to_string(kind) + " M=" + std::to_string(M);
                const size_t need = kq::p32_scratch_bytes(M, N), bytes = size_t(M) * N;
                kq::launch_quant(q, x.p, scratch.p, M, K);
                kq::Mats m{.type = T};
                m.add(g.p, y.p, N), m.add(u.p, nullptr, N);
                q.memset(out.p, 0x11, out.n);
                kq::submit<GateUp<Q>>(q, int8_args(m, scratch.p, K, M), N);
                ref::quant32(q, y.p, out.p, M, N);
                const auto want = out.get(out.n);
                q.memset(out.p, 0xa5, out.n);
                m.y[0] = reinterpret_cast<float*>(out.p);
                kq::submit<GateUpRows<Q>>(q, int8_args(m, scratch.p, K, M), N);
                const auto got = out.get(out.n);
                size_t diff = 0, diff_scale = 0;
                for (size_t i = 0; i < need; ++i) (i < bytes ? diff : diff_scale) += got[i] != want[i];
                check(!diff && !diff_scale, at + ": " + std::to_string(diff) + " bytes and " + std::to_string(diff_scale) + " bytes of scales differ");
                check(std::all_of(got.begin() + long(need), got.end(), [](uint8_t b) { return b == 0xa5; }), at + " writes past its rows");
                std::vector<float> s((need - bytes) / 4);
                std::memcpy(s.data(), &got[bytes], need - bytes);
                bool tail = true;
                for (size_t i = 0; i < s.size(); ++i)
                    if (int(i % 32) >= M) tail = tail && sycl::bit_cast<uint32_t>(s[i]) == 0u;
                    else seen.nan_scale += std::isnan(s[i]), seen.zero_scale += s[i] == 0.0f, ++seen.blocks;
                check(tail, at + " the scales behind the last row are zero");
                for (float v : y.get(bytes)) {
                    const float a = std::abs(v);
                    seen.nan += std::isnan(v), seen.inf += std::isinf(v), seen.zero += v == 0.0f, seen.minus_zero += v == 0.0f && std::signbit(v);
                    seen.subnormal += a > 0.0f && a < std::numeric_limits<float>::min(), seen.huge += a > 1e30f && std::isfinite(v), seen.tiny += a > 0.0f && a < 1e-30f;
                }
                ++cells;
            }
        }
    std::printf("NUM  rows %s: %zu cells byte for byte\n", kq_name(T), cells);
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
template <class Q, class F>
void each_down_ks(F f) {
#ifdef KQF_SWEEP
    f.template operator()<1>(), f.template operator()<2>(), f.template operator()<3>(), f.template operator()<4>(), f.template operator()<6>();
#else
    f.template operator()<graph_ks<Q>()>();
#endif
}
template <class Q>
void error_tests(sycl::queue& q) {
    constexpr uint32_t T = Q::TYPE;
    constexpr int N = kE, K = kFf;
    Buffer<uint8_t> s256(q, i8::prefill_packed_bytes(K)), s32(q, kq::p32_scratch_bytes(16, K)), tmp(q, size_t(64) << 20);
    const auto h = random_blocks(kRaw<Q>, N, K, 1);
    Buffer<uint8_t> w(q, h.size());
    load_weights(q, T, h, w.p, N, K, tmp);
    Buffer<float> x(q, size_t(16) * K), y(q, size_t(16) * N + kGuard);
    std::vector<int> cols;
    for (int i = 0; i < 32; ++i) cols.push_back(i), cols.push_back(32 + int(mix(uint32_t(i)) % uint32_t(N - 64))), cols.push_back(N - 32 + i);
    for (bool heavy : {false, true}) {
        const auto hx = ff_rows(16, K, heavy);
        x.put(hx);
        const auto want = reference(kRaw<Q>, h.data(), cols, K, hx, 16);
        double worst[2] = {}, best = 1e9;
        for (int M : kSmallM) {
            kq::launch_quant(q, x.p, s256.p, M, K);
            ref::quant32(q, x.p, s32.p, M, K);
            kq::Mats m{.type = T};
            m.add(w.p, y.p, N);
            const auto run = [&]<class Kr>(bool p32, const std::string& at) {
                q.fill(y.p, -7.0f, y.n);
                kq::submit<Kr>(q, int8_args(m, p32 ? s32.p : s256.p, K, M), N);
                auto got = y.get(size_t(M) * N + kGuard);
                check(std::all_of(got.begin(), got.end() - long(kGuard), [](float v) { return std::isfinite(v) && v != -7.0f; }) &&
                      std::all_of(got.end() - long(kGuard), got.end(), [](float v) { return v == -7.0f; }), at + " writes its rows and no more");
                return got;
            };
            each_down_ks<Q>([&]<int WK>() {
                const std::string at = std::string("error ") + kq_name(T) + " M=" + std::to_string(M) + " WK=" + std::to_string(WK);
                const auto a = run.template operator()<Project<Q, WK, 0, false>>(false, at + " p256"), b = run.template operator()<Project<Q, WK, 0, true>>(true, at + " p32");
#ifdef KQF_SWEEP
                check(same_bits(a, run.template operator()<Project<Q, WK, 1, false>>(false, at)) && same_bits(b, run.template operator()<Project<Q, WK, 1, true>>(true, at)), at + " bits with L1C");
#endif
                const double ea = rel(a, cols, N, want, M), eb = rel(b, cols, N, want, M);
                worst[0] = std::max(worst[0], ea), worst[1] = std::max(worst[1], eb), best = std::min(best, ea / eb);
                check(ea < 0.05 && eb <= ea, at + " relL2 p256 " + std::to_string(ea) + " p32 " + std::to_string(eb));
                if (WK == graph_ks<Q>() && M == 16) std::printf("NUM  error %s down M=16 %s: relL2 p256 %.4e, p32 %.4e\n", kq_name(T), heavy ? "heavy-tailed" : "plain", ea, eb);
            });
        }
        std::printf("NUM  error %s down %s, all M and WK: worst p256 %.4e, worst p32 %.4e, p256 / p32 at least %.3f\n", kq_name(T), heavy ? "heavy-tailed" : "plain", worst[0], worst[1], best);
    }
    if constexpr (kIsQ8<Q>) {   // the largest |dot|: 32 K of -128 * 127
        auto big = h;
        for (size_t b = 0; b < big.size() / 34; ++b) {
            const uint16_t d = 0x3c00u;
            std::memcpy(&big[b * 34], &d, 2);
            std::memset(&big[b * 34 + 2], 0x80, 32);
        }
        load_weights(q, T, big, w.p, N, K, tmp);
        x.put(std::vector<float>(x.n, 127.0f));
        ref::quant32(q, x.p, s32.p, 16, K);
        kq::Mats m{.type = T};
        m.add(w.p, y.p, N);
        kq::submit<Project<Q, graph_ks<Q>(), 0, true>>(q, int8_args(m, s32.p, K, 16), N);
        const auto got = y.get(size_t(16) * N);
        check(std::all_of(got.begin(), got.end(), [](float v) { return v == -128.0f * 127.0f * float(kFf); }), "error: the largest dot product is exact, " + std::to_string(got[0]));
    }
}

// ---- launch ---------------------------------------------------------------------------------------------------------------
bool down_ok(uint32_t type, const kq::Mats& m, const void* rows, size_t cap, int K, int M) {
    return type == GGML_Q8_0_P ? q8p::int8_p32_ok(m, rows, cap, K, M) : kq::int8_p32_ok(m, rows, cap, K, M);
}
bool try_down(sycl::queue& q, uint32_t type, const kq::Mats& m, const void* rows, size_t cap, int K, int M) {
    return type == GGML_Q8_0_P ? q8p::try_int8_p32(q, m, rows, cap, K, M) : kq::try_int8_p32(q, m, rows, cap, K, M);
}
template <class G, class D>
void launch_tests(sycl::queue& q) {
    const std::string at = std::string("launch ") + kq_name(G::TYPE) + "+" + kq_name(D::TYPE);
    Buffer<uint8_t> tmp(q, size_t(64) << 20);
    const auto hg = random_blocks(G::TYPE, 2 * kFf, kE, 31), hd = random_blocks(kRaw<D>, kE, kFf, 32);
    Buffer<uint8_t> g(q, hg.size()), d(q, hd.size());
    load_weights(q, G::TYPE, hg, g.p, 2 * kFf, kE, tmp), load_weights(q, D::TYPE, hd, d.p, kE, kFf, tmp);
    const size_t cap = i8::prefill_packed_bytes(kFf), room = size_t(512) * kFf * 4;
    Buffer<uint8_t> act(q, cap), rows(q, kq::p32_scratch_bytes(16, kFf));
    Buffer<float> norm(q, size_t(512) * kE), ff(q, room / 4);
    const auto hx = normals(size_t(16) * kE, 33);
    const auto up = [&](float* y) {
        kq::Mats m{.type = G::TYPE};
        m.add(g.p, y, kFf), m.add(g.p + weight_bytes(G::TYPE, kFf, kE), nullptr, kFf);
        return m;
    };
    kq::Mats down{.type = D::TYPE};
    down.add(d.p, norm.p, kE);
    for (int M : kSmallM) {   // as the graph: `down` writes over the x of gate / up
        norm.put(hx);
        must(kq::try_int8(q, up(ff.p), norm.p, act.p, cap, kE, M, true, false));
        ref::quant32(q, ff.p, rows.p, M, kFf);
        kq::submit<Project<D, graph_ks<D>(), 0, true>>(q, int8_args(down, rows.p, kFf, M), kE);
        const auto want = norm.get(size_t(M) * kE);
        q.fill(ff.p, kNan, size_t(M) * kFf);
        norm.put(hx);
        check(kq::gate_up_p32_ok(up(ff.p), norm.p, act.p, cap, kE, M, false, room) && down_ok(D::TYPE, down, ff.p, room, kFf, M), at + " is taken");
        must(kq::try_int8(q, up(ff.p), norm.p, act.p, cap, kE, M, true, M % 2 == 0, room));   // same: act still holds these rows
        must(try_down(q, D::TYPE, down, ff.p, room, kFf, M));
        check(same_bits(norm.get(want.size()), want), at + " M=" + std::to_string(M) + " bits");
    }
    // Refusals. Nothing is submitted.
    const size_t need = kq::p32_scratch_bytes(16, kFf);
    const auto gu = [&](const kq::Mats& m, int M, size_t r, bool same = true) { return kq::gate_up_p32_ok(m, norm.p, act.p, cap, kE, M, same, r); };
    check(gu(up(ff.p), 16, need) && !gu(up(ff.p), 16, need - 1) && !gu(up(ff.p), 16, 0), at + " gate / up: capacity");
    const bool gu32 = kq::gu32_p32_env();
    check(gu(up(ff.p), 2, room) && !gu(up(ff.p), 1, room) && !gu(up(ff.p), 0, room) && !gu(up(ff.p), -3, room) &&
          (gu32 ? gu(up(ff.p), 17, room) && !gu(up(ff.p), 33, room) : !gu(up(ff.p), 17, room)) &&
          !kq::gate_up_p32_ok(up(ff.p), norm.p, act.p, cap, kE, 17, true, room, false, /*allow_m32=*/false) &&
          !gu(up(ff.p), std::numeric_limits<int>::max(), ~size_t(0)), at + " gate / up: rows");
    check(!gu(up(reinterpret_cast<float*>(act.p)), 16, room) && !gu(up(reinterpret_cast<float*>(g.p)), 16, room) && !gu(up(norm.p), 16, room, false) &&
          !gu(up(ff.p + 1), 16, room) && !gu(up(nullptr), 16, room) && !gu(up(reinterpret_cast<float*>(~uintptr_t(63))), 16, room), at + " gate / up: overlap, alignment and wrap");
    auto odd = up(ff.p);
    odd.n[0] = odd.n[1] = kFf - 32;
    check(!gu(odd, 16, room), at + " gate / up: a width that `down` cannot read");
    check(!kq::try_int8(q, up(ff.p), norm.p, act.p, cap, kE, gu32 ? 33 : 17, true, true, room) && !kq::try_int8(q, up(ff.p), norm.p, act.p, cap, kE, 16, true, true, need - 1) &&
          !kq::try_int8(q, up(ff.p), norm.p, act.p, cap, kE, 16, false, true, room), at + " gate / up: the launcher refuses");
    const auto dn = [&](const void* r, size_t c, int M, int K = kFf) { return down_ok(D::TYPE, down, r, c, K, M); };
    check(dn(ff.p, need, 16) && !dn(ff.p, need - 1, 16) && dn(ff.p, room, 17) && !dn(ff.p, room, 33) && !dn(ff.p, room, 1) && !dn(ff.p, room, -1) && !dn(ff.p, room, 16, 100) && !dn(ff.p, room, 16, 65536) &&
          !dn(nullptr, room, 16) && !dn(ff.p + 1, room, 16) && !dn(norm.p, room, 16) && !dn(d.p, room, 16) && !dn(reinterpret_cast<const void*>(~uintptr_t(63)), ~size_t(0), 16), at + " down: refusals");
    sycl::queue loose(q.get_context(), q.get_device());
    check(!try_down(loose, D::TYPE, down, ff.p, room, kFf, 16) && !kq::try_int8(loose, up(ff.p), norm.p, act.p, cap, kE, 16, true, true, room), at + " an out-of-order queue");
}
static_assert(kq::p32_scratch_bytes(16, 32768 + 256) == 0 && kq::p32_scratch_bytes(std::numeric_limits<int>::max(), kFf) == 0 && kq::p32_scratch_bytes(-1, -256) == 0);
static_assert([] { for (int M = 2; M <= 16; ++M) if (kq::p32_scratch_bytes(M, kFf) > size_t(M) * kFf * 4) return false; return true; }());

// ---- times ----------------------------------------------------------------------------------------------------------------
constexpr int kLayers = 5;
template <class Q>
struct Pool {   // gate, up and down (or other matrices) of kLayers layers, any run of blocks is a run of tiles
    Buffer<uint8_t> w;
    size_t mat;
    Pool(sycl::queue& q, int mats) : w(q, size_t(mats) * weight_bytes(Q::TYPE, kFf, kE)), mat(weight_bytes(Q::TYPE, kFf, kE)) {
        auto h = random_blocks(kRaw<Q>, kFf, kE, 7);
        if constexpr (kIsQ8<Q>)   // the FP16 scales of any shape are somewhere in here: finite ones everywhere. Still random, because
            for (size_t i = 1; i < h.size(); i += 2) h[i] &= 0xbfu;   // the card compresses uniform data, and reads it above kPeak
        for (int i = 0; i < mats; ++i) q.memcpy(w.p + size_t(i) * mat, h.data(), mat).wait();
    }
    uint8_t* at(int i) const { return w.p + size_t(i) * mat; }
};
struct Rows {   // rounded once: rows of any K
    Buffer<float> x, y;
    Buffer<uint8_t> s256, s32;
    explicit Rows(sycl::queue& q) : x(q, size_t(16) * kFf), y(q, size_t(16) * kFf), s256(q, i8::prefill_packed_bytes(kFf)), s32(q, kq::p32_scratch_bytes(16, kFf)) {
        x.put(normals(x.n, 41));
    }
    void round(sycl::queue& q, int M, int K) { kq::launch_quant(q, x.p, s256.p, M, K), ref::quant32(q, x.p, s32.p, M, K); }
};
template <class G, class D>
void chain_bench(sycl::queue& q, const Options& o, uint8_t* flush, const Pool<G>& g, const Pool<D>& d, Rows& r) {
    Buffer<float> ff(q, size_t(16) * kFf);
    for (int M : {5, 8, 16}) {
        r.round(q, M, kE);   // gate / up finds its rows in the scratch, as behind the fused norm
        Buffer<uint8_t> act(q, kq::scratch_bytes(M, kE)), mid(q, kq::scratch_bytes(M, kFf));
        q.memcpy(act.p, r.s256.p, act.n).wait();
        const auto up = [&](int l) {
            kq::Mats m{.type = G::TYPE};
            m.add(g.at(2 * l), ff.p, kFf), m.add(g.at(2 * l + 1), nullptr, kFf);
            return m;
        };
        const auto old = [&]<int WK>(int l) {
            kq::submit<GateUp<G>>(q, int8_args(up(l), act.p, kE, M), kFf);
            kq::launch_quant(q, ff.p, mid.p, M, kFf);
            kq::Mats m{.type = D::TYPE};
            m.add(d.at(2 * kLayers + l), r.y.p, kE);
            kq::submit<Project<D, WK, 0, false>>(q, int8_args(m, mid.p, kFf, M), kE);
        };
        const auto fused = [&]<int WK>(int l) {
            kq::submit<GateUpRows<G>>(q, int8_args(up(l), act.p, kE, M), kFf);
            kq::Mats m{.type = D::TYPE};
            m.add(d.at(2 * kLayers + l), r.y.p, kE);
            kq::submit<Project<D, WK, 0, true>>(q, int8_args(m, ff.p, kFf, M), kE);
        };
        std::vector<Arm> arms = {{"wave 2E", [&](int l) { old.template operator()<4>(l); }}};
#ifdef KQF_SWEEP
        arms.push_back({"2E, down WK=3", [&](int l) { old.template operator()<3>(l); }});
        arms.push_back({"fused WK=2", [&](int l) { fused.template operator()<2>(l); }});
        arms.push_back({"fused WK=3", [&](int l) { fused.template operator()<3>(l); }});
        arms.push_back({"fused WK=4", [&](int l) { fused.template operator()<4>(l); }});
        arms.push_back({"fused WK=6", [&](int l) { fused.template operator()<6>(l); }});
        arms.push_back({"gate_up 2E", [&](int l) { kq::submit<GateUp<G>>(q, int8_args(up(l), act.p, kE, M), kFf); }, 2 * g.mat});
        arms.push_back({"gate_up 2E, quant", [&](int l) { kq::submit<GateUp<G>>(q, int8_args(up(l), act.p, kE, M), kFf), kq::launch_quant(q, ff.p, mid.p, M, kFf); }, 2 * g.mat});
        arms.push_back({"gate_up rows", [&](int l) { kq::submit<GateUpRows<G>>(q, int8_args(up(l), act.p, kE, M), kFf); }, 2 * g.mat});
#else
        arms.push_back({"fused", [&](int l) { fused.template operator()<graph_ks<D>()>(l); }});
#endif
        bench(q, flush, std::string(kq_name(G::TYPE)) + "+" + kq_name(D::TYPE) + " chain M=" + std::to_string(M), arms, kLayers,
              2 * g.mat + weight_bytes(D::TYPE, kE, kFf), o.rounds);
    }
}
#ifdef KQF_SWEEP
// Every split and cache hint of one matrix shape. L1: 0 as before, 1 kept, 2 (Q8_0_P) streaming.
template <class Q, bool P32, int... WK>
void sweep(sycl::queue& q, const Options& o, uint8_t* flush, const char* what, int N, int K, const Pool<Q>& w, Rows& r) {
    const size_t bytes = weight_bytes(Q::TYPE, N, K);
    for (int M : {5, 8, 16}) {
        r.round(q, M, K);
        std::vector<Arm> arms;
        const auto add = [&]<class Kr>(const std::string& name, bool p32) {
            arms.push_back({name, [&, M, p32](int l) {
                kq::Mats m{.type = Q::TYPE};
                m.add(w.at(l), r.y.p, N);
                kq::submit<Kr>(q, int8_args(m, p32 ? r.s32.p : r.s256.p, K, M), N);
            }});
        };
        const auto of = [&]<int W>() {
            const std::string n = "WK=" + std::to_string(W);
            add.template operator()<Project<Q, W, 0, false>>(n + " p256", false);
            add.template operator()<Project<Q, W, 1, false>>(n + " p256 L1C", false);
            if constexpr (kIsQ8<Q>) add.template operator()<Project<Q, W, 2, false>>(n + " p256 stream", false);
            if constexpr (P32) {
                add.template operator()<Project<Q, W, 0, true>>(n + " p32", true);
                add.template operator()<Project<Q, W, 1, true>>(n + " p32 L1C", true);
                if constexpr (kIsQ8<Q>) add.template operator()<Project<Q, W, 2, true>>(n + " p32 stream", true);
            }
        };
        (of.template operator()<WK>(), ...);
        bench(q, flush, std::string(kq_name(Q::TYPE)) + " " + what + " M=" + std::to_string(M), arms, kLayers, bytes, o.rounds);
    }
}
#endif
void bench_all(sycl::queue& q, const Options& o, uint8_t* flush, bool sweeps) {
    Rows r(q);
    if (!sweeps) {
        const Pool<kq::Q5> p5(q, 2 * kLayers);
        const Pool<kq::Q6> p6(q, 2 * kLayers);
        each_type3([&]<class D>() {
            const Pool<D> d(q, 3 * kLayers);
            chain_bench(q, o, flush, p5, d, r), chain_bench(q, o, flush, p6, d, r);
        });
        return;
    }
#ifdef KQF_SWEEP
    each_type3([&]<class Q>() {
        const Pool<Q> p(q, kLayers);
        sweep<Q, true, 4, 1, 2, 3, 6>(q, o, flush, "down", kE, kFf, p, r);
        if constexpr (kIsQ8<Q>) {
            sweep<Q, false, 8, 1, 2, 3, 4, 6>(q, o, flush, "qkv", 4608, kE, p, r);
            sweep<Q, false, 4, 1, 2, 3, 6, 8>(q, o, flush, "qkv+gate", 8704, kE, p, r);
        } else {
            sweep<Q, false, 4, 1, 2, 3, 6, 8>(q, o, flush, "gate", 4096, kE, p, r);
        }
        sweep<Q, false, 4, 1, 2, 8>(q, o, flush, "wo", kE, kWo, p, r);
    });
#endif
}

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
    stage("rows", [&] {
        each_type([&]<class Q>() { rows_tests<Q>(q); });
        std::printf("NUM  SiLU(gate) * up: %zu NaN, %zu Inf, %zu zeros (%zu of them -0), %zu subnormal, %zu beyond 1e30, %zu below 1e-30; %zu blocks, scales: %zu NaN, %zu zero\n",
                    seen.nan, seen.inf, seen.zero, seen.minus_zero, seen.subnormal, seen.huge, seen.tiny, seen.blocks, seen.nan_scale, seen.zero_scale);
        check(seen.nan && seen.inf && seen.minus_zero && seen.subnormal && seen.huge && seen.tiny && seen.nan_scale && seen.zero_scale, "rows: every kind of value occurred");
    });
    stage("error", [&] { each_type3([&]<class Q>() { error_tests<Q>(q); }); });
    stage("launch", [&] { each_type3([&]<class D>() { launch_tests<kq::Q5, D>(q), launch_tests<kq::Q6, D>(q); }); });
    if (o.bench) stage("chain", [&] { bench_all(q, o, flush.p, false); });
#ifdef KQF_SWEEP
    if (o.bench) stage("sweep", [&] { bench_all(q, o, flush.p, true); });
#endif
}
} // namespace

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
    std::printf("GPU_MUSE_2F%s %s checks=%d failures=%d\n", !o.only.empty() || !o.bench ? "_PARTIAL" : "", failures ? "FAIL" : "PASS", checks, failures);
    return failures ? 1 : 0;
}
