// Muse Glimmer 1.5 on one B70, wave 2E: gate / up of Q5_K and Q6_K without a spill, and three kernels that write the rounded rows of
// muse_glimmer_kq_int8.hpp themselves.
//   split   kq::SplitKernel, gate then up, against the kernel it replaces (both at once, below) bit for bit, and against FP64
//   quant   kq::ToScratch in kq::launch_quant against the kernel it replaces, byte for byte
//   norm    normfast::try_post_norm_kq_quant against launch_post_add_rmsnorm + that quantizer
//   gate    try_attn_gate_kq_quant against launch_mul_sigmoid_gate + that quantizer
//   merge   try_gqa16_merge_gate_kq_quant against GqaSplitKMergeKernel<128> + the same two, also behind the attention itself
//   chain   gate / up, Q / K / V of three types and `wo` on such rows against the launches on FP32 values
//   bench   L2-cold times, never a check
//
//   (no flag)    everything. The last line is GPU_MUSE_2E PASS or FAIL.
//   --only NAME  one stage     --no-bench     --rounds N   ABBA rounds per cell (default 5: ten times per arm)
//
// -DKQF_PART=1 (split, bench of the weights) or 2 (the others) builds one half; a half never prints the full PASS.
// Compile with the flags of scripts/build.sh; the bit comparisons mean nothing with others. All data is synthetic.
#include "../src/models/muse_glimmer_fused.hpp"
#include "../src/models/muse_glimmer_gqa16_decode.hpp"
#include "../src/models/muse_glimmer_kq_int8.hpp"
#include "../src/models/muse_glimmer_norm_fast.hpp"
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

#ifndef KQF_PART
#define KQF_PART 3
#endif

namespace mu = b70::muse;
namespace kq = b70::muse::kq;
namespace i8 = b70::muse::i8fast;
namespace nf = b70::muse::normfast;
using namespace b70;
using half = sycl::half;

// The kernels of wave 2C, for their bits. SplitKernel kept the sums of gate and up in registers together, and spilled.
namespace w2c {
namespace es  = sycl::ext::intel::esimd;
namespace esx = sycl::ext::intel::experimental::esimd;
using i8::Acc, i8::kBias, i8::kBiasF;
template <class Q, int WK, int WM, int WN, bool GU>
struct OldSplit : i8::Props {
    static constexpr int MT = 2, NP = GU ? 2 : 1, WG = WK * WM * WN, ROWS = 16 * WM, COLS = 16 * WN, kLocal = WG;
    static constexpr uint32_t PART = MT * 512, SLM = WK > 1 ? uint32_t(WG) * NP * PART : 64u;
    kq::Args a;
    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<SLM>();
        constexpr auto al = es::properties{es::alignment<64>};
        const int id = int(it.get_local_id(1)), tk = id / (WM * WN), part = id % (WM * WN), M = a.M;
        const int m0 = int(it.get_group(0)) * ROWS + part / WN * 16;
        const kq::Plane p = kq::plane(a, int(it.get_group(1)) * COLS);
        const int n = p.n + part % WN * 16;
        const int rows = M - m0 < 16 ? M - m0 : 16;
        const unsigned width = unsigned(a.K) - 1u, height = unsigned(M) - 1u;
        const es::simd<int32_t, 128> bias = kBias;
        Acc acc[NP][MT];
        #pragma unroll
        for (int g = 0; g < NP; ++g) {
            #pragma unroll
            for (int i = 0; i < MT; ++i) acc[g][i] = 0.0f;
        }
        if (rows > 0) {
            #pragma unroll 1
            for (int b = tk; b < a.K / 256; b += WK) {
                const es::simd<float, 16> s = es::block_load<float, 16>(a.scale + size_t(b) * a.pad + m0, al);
                #pragma unroll
                for (int g = 0; g < NP; ++g) {
                    Acc t[MT];
                    #pragma unroll
                    for (int i = 0; i < MT; ++i) t[i] = 0.0f;
                    es::simd<float, 16> dsum = 0.0f;
                    const uint32_t* const w = g ? reinterpret_cast<const uint32_t*>(a.w1) : p.w;
                    Q::tile(kq::tile_at<Q>(w, a.K, n, b), [&](int i, const es::simd<int8_t, 512>& v, es::simd<float, 16> d) SYCL_ESIMD_FUNCTION {
                        es::simd<uint32_t, 128> x = esx::lsc_load_2d<uint32_t, 8, 16, 1, false, false>(
                            reinterpret_cast<const uint32_t*>(a.x), width, height, width, b * 64 + i * 8, m0);
                        if (i & 1) d = -d;
                        dsum += d;
                        kq::mac(t[0], bias, v, x.template bit_cast_view<int8_t>().template select<256, 1>(0), d);
                        if (rows > 8) kq::mac(t[1], bias, v, x.template bit_cast_view<int8_t>().template select<256, 1>(256), d);
                    });
                    kq::close_block<MT>(acc[g], t, dsum, s);
                }
            }
        }
        if constexpr (WK == 1) {
            if (rows <= 0) return;
            #pragma unroll
            for (int i = 0; i < MT; ++i) {
                if constexpr (GU) i8::store_rows(p.y, p.N, M, m0 + i * 8, n, i8::swiglu<128>(acc[0][i], acc[1][i]));
                else i8::store_rows(p.y, p.N, M, m0 + i * 8, n, acc[0][i]);
            }
        } else {
            #pragma unroll
            for (int g = 0; g < NP; ++g) {
                #pragma unroll
                for (int i = 0; i < MT; ++i) {
                    const uint32_t o = uint32_t(id * NP + g) * PART + uint32_t(i) * 512u;
                    es::slm_block_store<float, 64>(o, es::simd<float, 64>(acc[g][i].template select<64, 1>(0)), al);
                    es::slm_block_store<float, 64>(o + 256u, es::simd<float, 64>(acc[g][i].template select<64, 1>(64)), al);
                }
            }
            es::barrier();
            const auto sum = [&](int g, int row) SYCL_ESIMD_FUNCTION {
                es::simd<float, 16> v = es::slm_block_load<float, 16>(uint32_t(part * NP + g) * PART + uint32_t(row) * 64u, al);
                #pragma unroll
                for (int k = 1; k < WK; ++k)
                    v += es::slm_block_load<float, 16>(uint32_t((k * WM * WN + part) * NP + g) * PART + uint32_t(row) * 64u, al);
                return v;
            };
            #pragma unroll 1
            for (int row = tk; row < rows; row += WK) {
                es::simd<float, 16> v = sum(0, row);
                if constexpr (GU) v = i8::swiglu<16>(v, sum(1, row));
                es::block_store<float, 16>(p.y + size_t(m0 + row) * p.N + n, v, al);
            }
        }
    }
};
struct OldQuant : i8::Props {
    const float* X;
    int8_t* x;
    float* scale;
    int K, M, pad;
    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        constexpr auto al = es::properties{es::alignment<64>};
        const int row = int(it.get_global_id(0)), b = int(it.get_global_id(1));
        const size_t at = size_t(row) * K + size_t(b) * 256;
        es::simd<float, 256> v;
        es::simd<uint32_t, 64> top = 0u;
        #pragma unroll
        for (int k = 0; k < 256; k += 64) {
            es::simd<float, 64> e = es::block_load<float, 64>(X + at + k, al);
            v.template select<64, 1>(k) = e;
            top = es::max<uint32_t>(top, es::simd<uint32_t, 64>(e.template bit_cast_view<uint32_t>() & 0x7fffffffu));
        }
        es::simd<float, 1> s, inv;
        i8::make_scales<1>(es::simd<uint32_t, 1>(es::hmax<uint32_t>(top)), s, inv);
        es::block_store<float, 1>(scale + size_t(b) * pad + row, s, es::properties{es::alignment<4>});
        if (row == M - 1) {
            #pragma unroll 1
            for (int m = M; m < pad; ++m)
                es::block_store<float, 1>(scale + size_t(b) * pad + m, es::simd<float, 1>(0.0f), es::properties{es::alignment<4>});
        }
        es::simd<float, 64> mul = float(inv[0]);
        mul.template select<32, 1>(32) = -float(inv[0]);
        es::simd<int8_t, 256> y;
        #pragma unroll
        for (int k = 0; k < 256; k += 64) {
            es::simd<float, 64> f = esx::fma<float, 64>(es::simd<float, 64>(v.template select<64, 1>(k)), mul, es::simd<float, 64>(kBiasF));
            y.template select<64, 1>(k) = f.template bit_cast_view<int8_t>().template select<64, 4>(0);
        }
        es::block_store<int8_t, 256>(x + at, y, al);
    }
};
void quant(sycl::queue& q, const float* X, void* scratch, int M, int K) {
    auto* const x = static_cast<int8_t*>(scratch);
    q.parallel_for(sycl::nd_range<2>({size_t(M), size_t(K / 256)}, {1, 1}), OldQuant{{}, X, x, reinterpret_cast<float*>(x + size_t(M) * K), K, M, kq::pad32(M)});
}
} // namespace w2c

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
constexpr int kE = 6656, kFf = 19968, kWo = 4096;
constexpr float kInf = std::numeric_limits<float>::infinity(), kNan = std::numeric_limits<float>::quiet_NaN();
constexpr float kPostEps = 1e-6f, kEps = 1e-5f;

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
};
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
        if (bytes) std::printf(" %7.1f GB/s", double(bytes) / us * 1e-3);
        std::printf("  x%.3f  (min %.1f)\n", first / us, v.front());
    }
    std::fflush(stdout);
}

// ---- weights --------------------------------------------------------------------------------------------------------------
const char* name_of(uint32_t type) { return type == GGML_Q5_K ? "Q5_K" : type == GGML_Q6_K ? "Q6_K" : "Q8_0"; }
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
template <class F>
void each_type(F f) { f.template operator()<kq::Q5>(), f.template operator()<kq::Q6>(); }
template <class F>
void each_wk(F f) { f.template operator()<1>(), f.template operator()<2>(), f.template operator()<3>(), f.template operator()<4>(); }

kq::Args int8_args(const kq::Mats& m, const void* scratch, int K, int M) {
    kq::Args a = kq::args(m, K, M);
    a.x = static_cast<const int8_t*>(scratch), a.scale = reinterpret_cast<const float*>(a.x + size_t(M) * K), a.pad = kq::pad32(M);
    return a;
}

#if KQF_PART & 1
// ---- split ----------------------------------------------------------------------------------------------------------------
// FP64 y = x . W^T for some columns: [M][columns]
std::vector<double> reference(uint32_t type, const uint8_t* raw, const std::vector<int>& cols, int K, const std::vector<float>& x, int M) {
    const size_t C = cols.size();
    std::vector<double> out(size_t(M) * C);
    double* const o = out.data();
    const float* const xs = x.data();
    const int* const c = cols.data();
    parallel(C, [=](size_t i) {
        std::vector<float> w(K);
        dequant_row(type, raw + size_t(c[i]) * ggml_row_bytes(type, K), w.data(), K);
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
template <class Q>
void split_tests(sycl::queue& q) {
    constexpr uint32_t T = Q::TYPE;
    Buffer<uint8_t> scratch(q, i8::prefill_packed_bytes(kFf)), tmp(q, size_t(64) << 20);
    const auto run = [&]<bool GU>(int N, int K) {
        const auto h0 = random_blocks(T, N, K, 1), h1 = random_blocks(T, N, K, 2);
        Buffer<uint8_t> w(q, h0.size()), u(q, h1.size());
        w.put(h0), u.put(h1);
        must(kq::repack(q, T, w.p, N, K, tmp.p, tmp.n) && kq::repack(q, T, u.p, N, K, tmp.p, tmp.n));
        const auto hx = normals(size_t(32) * K, 23);
        Buffer<float> x(q, hx.size()), y(q, size_t(32) * N + kGuard);
        x.put(hx);
        std::vector<int> cols;
        for (int i = 0; i < 24; ++i) cols.push_back(i), cols.push_back(24 + int(mix(uint32_t(i)) % uint32_t(N - 48))), cols.push_back(N - 24 + i);
        auto want = reference(T, h0.data(), cols, K, hx, 32);
        if (GU) {
            const auto b = reference(T, h1.data(), cols, K, hx, 32);
            for (size_t i = 0; i < want.size(); ++i) want[i] *= b[i] / (1.0 + std::exp(-want[i]));
        }
        double worst = 0;
        size_t cells = 0;
        for (int M : {2, 5, 8, 9, 15, 16, 17, 24, 25, 31, 32}) {
            kq::launch_quant(q, x.p, scratch.p, M, K);
            kq::Mats m{.type = T};
            m.add(w.p, y.p, N);
            if (GU) m.add(u.p, nullptr, N);
            const auto a = int8_args(m, scratch.p, K, M);
            const auto one = [&]<class Kr>() {
                q.fill(y.p, -7.0f, y.n);
                kq::submit<Kr>(q, a, N);
                return y.get(size_t(M) * N + kGuard);
            };
            const auto cell = [&]<int WK, int WM>() {
                const std::string at = std::string("split ") + name_of(T) + (GU ? " gate_up" : " project") + " N=" + std::to_string(N) + " M=" + std::to_string(M) +
                                       " WK=" + std::to_string(WK) + " WM=" + std::to_string(WM);
                const auto old = one.template operator()<w2c::OldSplit<Q, WK, WM, 1, GU>>();
                check(same_bits(one.template operator()<kq::SplitKernel<Q, WK, WM, 1, GU>>(), old), at + " streaming");
                if constexpr (WM == 2) check(same_bits(one.template operator()<kq::SplitKernel<Q, WK, WM, 1, GU, true>>(), old), at + " cached"), ++cells;
                const double e = rel(old, cols, N, want, M);
                worst = std::max(worst, e);
                check(e < 0.03, at + " error against FP64 " + std::to_string(e));
                check(std::all_of(old.begin(), old.end() - long(kGuard), [](float v) { return std::isfinite(v) && v != -7.0f; }) &&
                      std::all_of(old.end() - long(kGuard), old.end(), [](float v) { return v == -7.0f; }), at + " writes its rows and no more");
                ++cells;
            };
            const auto both = [&]<int WK>() {
                if (M <= 16) cell.template operator()<WK, 1>();
                cell.template operator()<WK, 2>();
            };
            if constexpr (GU) each_wk(both);
            else both.template operator()<1>(), both.template operator()<4>();
            // What the graph launches: the bits of one of these arms, and of rows computed together with others.
        }
        std::printf("NUM  split %s %s N=%d K=%d: %zu cells against wave 2C, worst relL2 against FP64 %.2e\n", name_of(T), GU ? "gate_up" : "project", N, K, cells, worst);
    };
    run.template operator()<true>(kFf, kE);
    run.template operator()<false>(kE, kFf);
    // Row by row the same bits for every M, through the launcher. Down to M = 2, and 16 / 32 on both sides of the two work-group shapes.
    const int N = 2048;
    const auto h0 = random_blocks(T, 2 * N, kE, 3);
    Buffer<uint8_t> w(q, h0.size());
    w.put(h0);
    must(kq::repack(q, T, w.p, 2 * N, kE, tmp.p, tmp.n));
    auto hx = normals(size_t(32) * kE, 29);
    hx[size_t(1) * kE + 300] = kNan, hx[size_t(3) * kE + 6000] = kInf;
    std::fill_n(hx.begin() + 4L * kE, kE, 0.0f);
    Buffer<float> x(q, hx.size()), y(q, size_t(32) * N);
    x.put(hx);
    const auto gu = [&](int M) {
        kq::Mats m{.type = T};
        m.add(w.p, y.p, N), m.add(w.p + kq::weight_bytes(T, N, kE), nullptr, N);
        must(kq::try_int8(q, m, x.p, scratch.p, scratch.n, kE, M, true, false));
        return y.get(size_t(M) * N);
    };
    const auto whole = gu(32), half_rows = gu(16);
    for (int M : {2, 3, 5, 8, 9, 15, 16, 17, 24, 31}) {
        const auto got = gu(M);
        check(!std::memcmp(got.data(), M <= 16 ? half_rows.data() : whole.data(), got.size() * 4), std::string("gate_up row bits ") + name_of(T) + " M=" + std::to_string(M));
    }
    std::printf("NUM  gate_up %s: rows of 16 and of 32 %s\n", name_of(T), std::memcmp(half_rows.data(), whole.data(), half_rows.size() * 4) ? "DIFFER in bits" : "have the same bits");
    bool ok = true;
    for (int m = 0; m < 32; ++m)
        for (int c = 0; c < N; ++c) {
            const float v = whole[size_t(m) * N + c];
            ok = ok && (m == 1 || m == 3 ? std::isnan(v) : m == 4 ? v == 0.0f : std::isfinite(v));
        }
    check(ok, std::string("gate_up NaN, Inf and zero rows ") + name_of(T));
}

#endif
#if KQF_PART & 2
// ---- rounded rows ----------------------------------------------------------------------------------------------------------
constexpr int kRows[] = {2, 5, 7, 15, 16, 17, 31, 32, 33, 256, 512};
struct Rounded {
    Buffer<uint8_t> s;
    explicit Rounded(sycl::queue& q, int K) : s(q, kq::scratch_bytes(512, K) + kGuard) {}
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
    const size_t n = kq::scratch_bytes(M, K), bytes = size_t(M) * K;
    const int pad = kq::pad32(M);
    std::vector<float> scale((n - bytes) / 4);
    std::memcpy(scale.data(), &want[bytes], n - bytes);
    size_t diff = 0, diff_nan = 0, diff_scale = 0;
    for (size_t i = 0; i < bytes; ++i)
        if (got[i] != want[i]) ++(std::isnan(scale[i % K / 256 * pad + i / K]) ? diff_nan : diff);
    for (size_t i = bytes; i < n; i += 4) diff_scale += std::memcmp(&got[i], &want[i], 4) != 0;
    char s[128];
    std::snprintf(s, sizeof s, ": %zu bytes differ, %zu below a NaN scale, %zu scales", diff, diff_nan, diff_scale);
    check(!diff && !diff_nan && !diff_scale, at + s);
    bool tail = true;
    for (int b = 0; b < K / 256; ++b)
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
            const auto want = r.after(0x11, [&] { w2c::quant(q, x.p, r.s.p, M, K); });
            compare(r.after(0xa5, [&] { kq::launch_quant(q, x.p, r.s.p, M, K); }), want, M, K, "quant K=" + std::to_string(K) + " M=" + std::to_string(M));
        }
    }
}

// ---- norm ------------------------------------------------------------------------------------------------------------------
void norm_tests(sycl::queue& q, const Options& o, uint8_t* flush) {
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
            const auto want = r.after(0x11, [&] { old_norm(M), w2c::quant(q, y.p, r.s.p, M, kE); });
            const auto wx = x.get(size_t(M) * kE + kGuard);
            reset(M);
            compare(r.after(0xa5, [&] { must(nf::try_post_norm_kq_quant(q, arg(M), r.s.p, cap)); }), want, M, kE, at);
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
            return nf::post_norm_kq_quant_ok(a, s ? s : r.s.p, c ? c : cap);
        };
        const auto same = [](nf::PostNorm&) {};
        const size_t need = kq::scratch_bytes(16, kE);
        check(ok(same) && ok(same, nullptr, need) && !ok(same, nullptr, need - 1), "norm: capacity");
        check(!ok([](auto& a) { a.M = 1; }) && !ok([](auto& a) { a.M = 0; }) && !ok([](auto& a) { a.M = -5; }) && !ok([](auto& a) { a.M = 513; }) &&
              ok([](auto& a) { a.M = 2; }) && ok([](auto& a) { a.M = 512; }) && !ok([](auto& a) { a.M = std::numeric_limits<int>::max(); }), "norm: rows");
        check(!ok([](auto& a) { a.E = 4096; }) && !ok([](auto& a) { a.x = nullptr; }) && !ok([](auto& a) { a.pm = nullptr; }) &&
              !ok([](auto& a) { a.weight = nullptr; }) && !ok([](auto& a) { a.post_norm = nullptr; }) && !ok([](auto& a) { ++a.pm; }), "norm: shapes and pointers");
        check(!ok(same, r.s.p + 4) && !ok(same, x.p) && !ok(same, pm.p) && !ok(same, w.p) && !ok(same, pn.p) && !ok(same, x.p + size_t(15) * kE), "norm: overlap");
        check(!ok([&](auto& a) { a.pm = a.x; }) && !ok(same, reinterpret_cast<const void*>(~uintptr_t(63)), ~size_t(0)), "norm: aliases and wrap");
        check(!nf::try_post_norm_kq_quant(q, arg(16), r.s.p, need - 1), "norm: the launcher refuses");
        sycl::queue loose(q.get_context(), q.get_device());
        check(!nf::try_post_norm_kq_quant(loose, arg(16), r.s.p, cap), "norm: an out-of-order queue");
    }
    if (!o.bench) return;
    pm.put(normals(n, 5)), w.put(std::vector<float>(kE, 0.7f)), q.memcpy(x.p, x0.p, n * 4);
    for (int M : {5, 8, 16, 32, 256, 512})
        bench(q, flush, "norm M=" + std::to_string(M),
              {{"esimd, quant", [&](int) { must(nf::try_post_norm(q, arg(M), y.p)), kq::launch_quant(q, y.p, r.s.p, M, kE); }},
               {"one launch", [&](int) { must(nf::try_post_norm_kq_quant(q, arg(M), r.s.p, cap)); }}}, 8, 0, o.rounds);
}

// ---- gate ------------------------------------------------------------------------------------------------------------------
void gate_tests(sycl::queue& q, const Options& o, uint8_t* flush) {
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
            const auto want = r.after(0x11, [&] { launch_mul_sigmoid_gate(q, y.p, g.p, c), w2c::quant(q, y.p, r.s.p, M, kWo); });
            compare(r.after(0xa5, [&] { must(mu::try_attn_gate_kq_quant(q, x.p, g.p, r.s.p, cap, M, kWo)); }), want, M, kWo, at);
            const auto after = x.get(c);
            check(!std::memcmp(after.data(), xh.data(), c * 4), at + " leaves x alone");
        }
    }
    const auto ok = [&](const float* a, const float* b, const void* s, size_t c, int M, int K) { return mu::attn_gate_kq_quant_ok(a, b, s, c, M, K); };
    const size_t need = kq::scratch_bytes(16, kWo);
    check(ok(x.p, g.p, r.s.p, need, 16, kWo) && !ok(x.p, g.p, r.s.p, need - 1, 16, kWo), "gate: capacity");
    check(!ok(x.p, g.p, r.s.p, cap, 1, kWo) && !ok(x.p, g.p, r.s.p, cap, 513, kWo) && !ok(x.p, g.p, r.s.p, cap, 16, 100) && !ok(x.p, g.p, r.s.p, cap, 16, 0) &&
          !ok(x.p, g.p, r.s.p, cap, -1, kWo) && !ok(x.p, g.p, r.s.p, cap, 16, -256), "gate: shapes");
    check(!ok(nullptr, g.p, r.s.p, cap, 16, kWo) && !ok(x.p, nullptr, r.s.p, cap, 16, kWo) && !ok(x.p, g.p, nullptr, cap, 16, kWo) && !ok(x.p + 1, g.p, r.s.p, cap, 16, kWo) &&
          !ok(x.p, g.p, x.p, cap, 16, kWo) && !ok(x.p, g.p, g.p + size_t(15) * kWo, cap, 16, kWo) &&
          !ok(x.p, g.p, reinterpret_cast<const void*>(~uintptr_t(63)), ~size_t(0), 16, kWo), "gate: pointers, overlap and wrap");
    check(!mu::try_attn_gate_kq_quant(q, x.p, g.p, r.s.p, need - 1, 16, kWo), "gate: the launcher refuses");
    if (!o.bench) return;
    x.put(normals(n, 15)), g.put(normals(n, 16));
    for (int M : {5, 8, 16, 32, 256, 512})
        bench(q, flush, "gate M=" + std::to_string(M),
              {{"gate, quant", [&](int) { launch_mul_sigmoid_gate(q, x.p, g.p, size_t(M) * kWo), kq::launch_quant(q, x.p, r.s.p, M, kWo); }},
               {"one launch", [&](int) { must(mu::try_attn_gate_kq_quant(q, x.p, g.p, r.s.p, cap, M, kWo)); }}}, 8, 0, o.rounds);
}

// ---- merge -----------------------------------------------------------------------------------------------------------------
void merge_tests(sycl::queue& q, const Options& o, uint8_t* flush) {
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
                const auto want = r.after(0x11, [&] { old_merge(po.p, ms.p, M, splits), w2c::quant(q, attn.p, r.s.p, M, kWo); });
                q.memset(attn.p, 0x5a, attn.n * 4);
                compare(r.after(0xa5, [&] { must(mu::try_gqa16_merge_gate_kq_quant(q, po.p, ms.p, M, splits, gate.p, r.s.p, cap)); }), want, M, kWo,
                        "merge kind=" + std::to_string(kind) + " M=" + std::to_string(M) + " splits=" + std::to_string(splits));
            }
    }
    const auto ok = [&](int M, int s, const float* g, const void* sc, size_t c, const float* p = nullptr) { return mu::gqa16_merge_gate_kq_quant_ok(p ? p : po.p, ms.p, M, s, g, sc, c); };
    const size_t need = kq::scratch_bytes(17, kWo);
    check(ok(17, 8, gate.p, r.s.p, need) && !ok(17, 8, gate.p, r.s.p, need - 1), "merge: capacity, and rows with an empty tile");
    check(!ok(1, 8, gate.p, r.s.p, cap) && !ok(33, 8, gate.p, r.s.p, cap) && !ok(8, 1, gate.p, r.s.p, cap) && !ok(8, 33, gate.p, r.s.p, cap) && !ok(-1, 8, gate.p, r.s.p, cap), "merge: shapes");
    check(!ok(8, 8, nullptr, r.s.p, cap) && !ok(8, 8, gate.p + 1, r.s.p, cap) && !ok(8, 8, gate.p, nullptr, cap) && !ok(8, 8, gate.p, r.s.p + 1, cap) && !ok(8, 8, gate.p, po.p, cap) &&
          !ok(8, 8, gate.p, ms.p, cap) && !ok(8, 8, gate.p, gate.p, cap) && !ok(8, 8, gate.p, r.s.p, cap, po.p + 8), "merge: pointers and overlap");
    check(!mu::gqa16_merge_gate_quant_ok(po.p, ms.p, 16, 8, {gate.p, r.s.p, cap, i8::Mode::p256, true}), "merge: the i8fast records are never written for a kq caller");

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
        const mu::GqaGateQuant g = fuse ? mu::GqaGateQuant{gate.p, r.s.p, cap, i8::Mode::p256, true} : mu::GqaGateQuant{};
        bool merged = false;
        if (M > 16) must(mu::try_launch_muse_gqa16_xmx_wide(q, splitk_ws, x.p, k[l]->p, v[l]->p, attn.p, M, pos, 32, 2, 128, scale, 2048, nullptr, g, &merged));
        else must(mu::try_launch_muse_gqa16_xmx(q, splitk_ws, x.p, k[l]->p, v[l]->p, attn.p, M, pos, 32, 2, 128, scale, 2048, nullptr, g, &merged));
        return merged;
    };
    for (int M : {2, 5, 8, 9, 16, 17, 31, 32})
        for (int pos : {0, 40, 316, 2048}) {
            const std::string at = "attention M=" + std::to_string(M) + " pos=" + std::to_string(pos);
            const auto want = r.after(0x11, [&] { check(!attend(0, M, pos, false), at + " without gq"); launch_mul_sigmoid_gate(q, attn.p, gate.p, size_t(M) * kWo); w2c::quant(q, attn.p, r.s.p, M, kWo); });
            q.memset(attn.p, 0x5a, attn.n * 4);
            compare(r.after(0xa5, [&] { if (!attend(0, M, pos, true)) must(mu::try_attn_gate_kq_quant(q, attn.p, gate.p, r.s.p, cap, M, kWo)); }), want, M, kWo, at);
        }
    {   // A refused merge leaves the attention output, as before.
        bool merged = true;
        q.memset(attn.p, 0x5a, attn.n * 4);
        must(mu::try_launch_muse_gqa16_xmx(q, splitk_ws, x.p, k[0]->p, v[0]->p, attn.p, 16, 2048, 32, 2, 128, scale, 2048, nullptr,
                                           {gate.p, r.s.p, kq::scratch_bytes(16, kWo) - 1, i8::Mode::p256, true}, &merged));
        const auto got = attn.get(size_t(16) * kWo);
        attend(0, 16, 2048, false);
        check(!merged && same_bits(got, attn.get(got.size())), "a refused merge falls back to the attention output");
    }
    if (!o.bench) return;
    for (int M : {5, 8, 16, 32})
        bench(q, flush, "attention M=" + std::to_string(M),
              {{"4 launches", [&](int l) { attend(l, M, kPos, false); launch_mul_sigmoid_gate(q, attn.p, gate.p, size_t(M) * kWo); kq::launch_quant(q, attn.p, r.s.p, M, kWo); }},
               {"3 launches", [&](int l) { attend(l, M, kPos, false); must(mu::try_attn_gate_kq_quant(q, attn.p, gate.p, r.s.p, cap, M, kWo)); }},
               {"2 launches", [&](int l) { must(attend(l, M, kPos, true)); }}}, kCopies, 0, o.rounds);
}

// ---- chain -----------------------------------------------------------------------------------------------------------------
// The consumers on rows that a fused kernel left, against the FP32 path. FP32 inputs hold garbage then: nothing may read them.
void chain_tests(sycl::queue& q) {
    constexpr int N = 4096;
    Buffer<uint8_t> tmp(q, size_t(64) << 20);
    const auto tiles = [&](uint32_t type, int n, int K, uint32_t seed) {
        const auto h = random_blocks(type, n, K, seed);
        auto b = std::make_unique<Buffer<uint8_t>>(q, h.size());
        b->put(h);
        std::vector<uint8_t> stage(size_t(1) << 20);
        if (type == GGML_Q8_0) mu::q8p::upload(q, h.data(), b->p, n, K, stage, [](const uint8_t*, size_t) {});
        else must(kq::repack(q, type, b->p, n, K, tmp.p, tmp.n));
        return b;
    };
    const auto w5 = tiles(GGML_Q5_K, 2 * N, kE, 1), w6 = tiles(GGML_Q6_K, 2 * N, kE, 2), w8 = tiles(GGML_Q8_0, 256, kE, 3), wo = tiles(GGML_Q6_K, kE, kWo, 4);
    const size_t cap = i8::prefill_packed_bytes(kFf), n = size_t(512) * kE;
    Buffer<uint8_t> s(q, cap);
    Buffer<float> x(q, n), x0(q, n), pm(q, n), pn(q, kE), w(q, kE), y(q, n), out(q, size_t(512) * (3 * N + 256));
    x0.put(normals(n, 6)), pm.put(normals(n, 5));
    pn.put(std::vector<float>(kE, 0.03f)), w.put(normals(kE, 8, [](uint32_t, float v) { return std::abs(0.05f * v) + 0.2f; }));
    for (int M : {5, 8, 16, 17, 32, 256, 512}) {
        const nf::PostNorm a{x.p, pm.p, pn.p, kPostEps, w.p, M, kE, kEps};
        const auto norm = [&](bool fuse) {
            q.memcpy(x.p, x0.p, size_t(M) * kE * 4);
            q.memset(s.p, 0x33, cap);
            q.fill(y.p, kNan, y.n);
            if (fuse) must(nf::try_post_norm_kq_quant(q, a, s.p, cap));
            else must(nf::try_post_norm(q, a, y.p));
        };
        const auto qkv = [&](bool fuse) {
            norm(fuse);
            kq::Mats m8{.type = GGML_Q8_0_P}, m5{.type = GGML_Q5_K}, m6{.type = GGML_Q6_K};
            const size_t at = size_t(M) * N;
            m8.add(w8->p, out.p + 3 * at, 256);
            m5.add(w5->p, out.p, N), m6.add(w6->p, out.p + at, N), m6.add(w6->p + kq::weight_bytes(GGML_Q6_K, N, kE), out.p + 2 * at, N);
            must(mu::q8p::try_int8(q, m8, y.p, s.p, cap, kE, M, fuse));
            must(kq::try_int8(q, m5, y.p, s.p, cap, kE, M, false, true) && kq::try_int8(q, m6, y.p, s.p, cap, kE, M, false, true));
            return out.get(3 * at + size_t(M) * 256);
        };
        const auto want = qkv(false);
        check(same_bits(qkv(true), want) && std::all_of(want.begin(), want.end(), [](float v) { return std::isfinite(v); }), "chain: Q, K, V and gate M=" + std::to_string(M));
        for (const auto* b : {&w5, &w6}) {
            const uint32_t type = b == &w5 ? GGML_Q5_K : GGML_Q6_K;
            const auto gu = [&](bool fuse) {
                norm(fuse);
                kq::Mats m{.type = type};
                m.add((*b)->p, out.p, N), m.add((*b)->p + kq::weight_bytes(type, N, kE), nullptr, N);
                check(kq::int8_ok(m, y.p, s.p, cap, kE, M, true, true), "chain: int8_ok");
                must(kq::try_int8(q, m, y.p, s.p, cap, kE, M, true, fuse));
                return out.get(size_t(M) * N);
            };
            check(same_bits(gu(true), gu(false)), std::string("chain: gate_up ") + name_of(type) + " M=" + std::to_string(M));
        }
        const auto project = [&](bool fuse) {   // x0 and pm stand in for the attention output and its gate
            q.memcpy(x.p, x0.p, size_t(M) * kWo * 4);
            q.memset(s.p, 0x33, cap);
            if (fuse) must(mu::try_attn_gate_kq_quant(q, x.p, pm.p, s.p, cap, M, kWo)), q.fill(x.p, kNan, size_t(M) * kWo);
            else launch_mul_sigmoid_gate(q, x.p, pm.p, size_t(M) * kWo);
            kq::Mats m{.type = GGML_Q6_K};
            m.add(wo->p, y.p, kE);
            must(kq::try_int8(q, m, x.p, s.p, cap, kWo, M, false, fuse));
            return y.get(size_t(M) * kE);
        };
        check(same_bits(project(true), project(false)), "chain: wo M=" + std::to_string(M));
    }
    kq::Mats bad{.type = GGML_Q8_0_P};
    bad.add(w8->p, out.p, 128), bad.add(w8->p, nullptr, 128);
    check(!kq::int8_ok(bad, y.p, s.p, cap, kE, 16, true, true), "chain: gate_up of Q8_0_P is refused");
}

#endif
#if KQF_PART & 1
// ---- bench of the weights ---------------------------------------------------------------------------------------------------
template <class Q>
void split_bench(sycl::queue& q, const Options& o, uint8_t* flush) {
    constexpr uint32_t T = Q::TYPE;
    constexpr int kLayers = 5;
    const size_t mat = kq::weight_bytes(T, kFf, kE);
    Buffer<uint8_t> w(q, 2 * mat * kLayers), scratch(q, i8::prefill_packed_bytes(kFf));
    const auto h = random_blocks(T, kFf, kE, 7);   // any run of blocks is a run of tiles
    for (int i = 0; i < 2 * kLayers; ++i) q.memcpy(w.p + size_t(i) * mat, h.data(), mat).wait();
    Buffer<float> x(q, size_t(32) * kFf), y(q, size_t(32) * kFf);
    x.put(normals(x.n, 41));
    for (int M : {5, 8, 16, 17, 32}) {
        std::vector<Arm> arms;
        const auto arm = [&]<class Kr>(const std::string& name) {
            arms.push_back({name, [&, M](int l) {
                kq::Mats m{.type = T};
                m.add(w.p + size_t(2 * l) * mat, y.p, kFf), m.add(w.p + size_t(2 * l + 1) * mat, nullptr, kFf);
                kq::submit<Kr>(q, int8_args(m, scratch.p, kE, M), kFf);
            }});
        };
        const auto add = [&]<int WM>() {
            arm.template operator()<w2c::OldSplit<Q, 2, WM, 1, true>>("wave 2C WK=2");
            each_wk([&]<int WK>() {
                arm.template operator()<kq::SplitKernel<Q, WK, WM, 1, true>>("WK=" + std::to_string(WK));
                if constexpr (WM == 2) arm.template operator()<kq::SplitKernel<Q, WK, WM, 1, true, true>>("WK=" + std::to_string(WK) + " cached");
            });
        };
        kq::launch_quant(q, x.p, scratch.p, M, kE);
        if (M <= 16) add.template operator()<1>();
        else add.template operator()<2>();
        bench(q, flush, std::string(name_of(T)) + " gate_up M=" + std::to_string(M), arms, kLayers, 2 * mat, o.rounds);
    }
    for (int M : {16, 32}) {   // `down` shares the source: its time must not move
        const auto down = [&]<class Kr>(int l) {
            kq::Mats m{.type = T};
            m.add(w.p + size_t(2 * l) * mat, y.p, kE);
            kq::submit<Kr>(q, int8_args(m, scratch.p, kFf, M), kE);
        };
        kq::launch_quant(q, x.p, scratch.p, M, kFf);
        std::vector<Arm> arms;
        if (M <= 16) arms = {{"wave 2C WK=4", [&](int l) { down.template operator()<w2c::OldSplit<Q, 4, 1, 1, false>>(l); }},
                             {"WK=4", [&](int l) { down.template operator()<kq::SplitKernel<Q, 4, 1, 1, false>>(l); }}};
        else arms = {{"wave 2C WK=4", [&](int l) { down.template operator()<w2c::OldSplit<Q, 4, 2, 1, false>>(l); }},
                     {"WK=4", [&](int l) { down.template operator()<kq::SplitKernel<Q, 4, 2, 1, false>>(l); }},
                     {"WK=4 cached", [&](int l) { down.template operator()<kq::SplitKernel<Q, 4, 2, 1, false, true>>(l); }}};
        bench(q, flush, std::string(name_of(T)) + " down M=" + std::to_string(M), arms, kLayers, mat, o.rounds);
    }
}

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
#if KQF_PART & 1
    stage("split", [&] { each_type([&]<class Q>() { split_tests<Q>(q); }); });
#endif
#if KQF_PART & 2
    stage("quant", [&] { quant_tests(q); });
    stage("norm", [&] { norm_tests(q, o, flush.p); });
    stage("gate", [&] { gate_tests(q, o, flush.p); });
    stage("merge", [&] { merge_tests(q, o, flush.p); });
    stage("chain", [&] { chain_tests(q); });
    std::printf("NUM  rounded rows compared: %zu, with %zu NaN and %zu zero scales\n", rows_compared, nan_scales, zero_scales);
#endif
#if KQF_PART & 1
    if (o.bench) stage("bench", [&] { each_type([&]<class Q>() { split_bench<Q>(q, o, flush.p); }); });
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
    std::printf("GPU_MUSE_2E%s %s checks=%d failures=%d\n", !o.only.empty() || !o.bench || KQF_PART != 3 ? "_PARTIAL" : "", failures ? "FAIL" : "PASS", checks, failures);
    return failures ? 1 : 0;
}
