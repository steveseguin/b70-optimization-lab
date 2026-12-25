// Muse Glimmer 1.5 on one B70, wave 2C: Q5_K and Q6_K on in-place XMX tiles (muse_glimmer_kq_int8.hpp).
//   repack    the chunked repack against repack_dense_to_xmx_gpu_inplace byte for byte, and both times
//   exact     SimtXmxQ5K / SimtXmxQ6K against GemvMRKernel on the raw rows, and ExactPrefillKernel against XmxExactGemmKernel,
//             bit for bit
//   scales    host: one activation scale per row against one per row and 256 K, for normal and for heavy-tailed rows
//   accuracy  the int8 kernels against FP64 on the unrounded weights
//   bench     L2-cold microseconds and GB/s of weights
//
//   (no flag)    everything. The last line is GPU_MUSE_2C PASS or FAIL.
//   --only NAME  one stage     --no-bench     --rounds N   ABBA rounds per cell (default 5: ten times per arm)
//   --sweep      bench: more ways to split a tile between threads
//   --model F    accuracy and scales on tensors of this GGUF too
//
// -DKQ_PART=1 (repack, exact), 2 (scales, accuracy) or 4 (bench), or a sum, and -DKQ_TYPES=5 or 6 build a part of it faster; a
// part never prints the full PASS.
//
// Compile with the flags of scripts/build.sh; the bit comparisons mean nothing with others. Times are never a check. The
// activations are synthetic, so the errors compare kernels and scales and are not the errors on model activations.
#include "../src/models/muse_glimmer_kq_int8.hpp"
#include "xe2_ops.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#ifndef KQ_PART
#define KQ_PART 7
#endif
#ifndef KQ_TYPES
#define KQ_TYPES 11
#endif

namespace kq = b70::muse::kq;
namespace i8 = b70::muse::i8fast;
using namespace b70;

namespace {
int checks = 0, failures = 0;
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
struct Options {
    bool bench = true, sweep = false;
    int rounds = 5;
    std::string only, model;
    bool runs(const char* n) const { return only.empty() || only == n; }
};
int stages = 0;
template <class F>
void stage(const Options& o, const char* what, const F& run) {
    if (!o.runs(what)) return;
    ++stages;
    const auto start = std::chrono::steady_clock::now();
    run();
    std::printf("STAGE %s %.1f s, checks=%d failures=%d\n", what, std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count(), checks, failures);
    std::fflush(stdout);
}

constexpr size_t kFlush = size_t(128) << 20, kGuard = 1024;
constexpr int kHead = 202048, kE = 6656, kFf = 19968, kHeads = 4096;
#if KQ_TYPES == 5
constexpr uint32_t kTypes[] = {GGML_Q5_K};
#elif KQ_TYPES == 6
constexpr uint32_t kTypes[] = {GGML_Q6_K};
#else
constexpr uint32_t kTypes[] = {GGML_Q5_K, GGML_Q6_K};
#endif
template <class F>
void each_type(F f) {   // as template arguments: only these kernels are compiled
    [&]<size_t... I>(std::index_sequence<I...>) { (f.template operator()<kTypes[I]>(), ...); }(std::make_index_sequence<std::size(kTypes)>{});
}
const char* name_of(uint32_t type) { return type == GGML_Q5_K ? "Q5_K" : "Q6_K"; }
std::string shape(uint32_t type, int N, int K, int M) {
    return std::string(name_of(type)) + " N=" + std::to_string(N) + " K=" + std::to_string(K) + " M=" + std::to_string(M);
}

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

// Raw blocks: any codes and 6-bit or 8-bit scales, FP16 scales of both signs around 1e-3.
std::vector<uint8_t> random_blocks(uint32_t type, int N, int K, uint32_t seed) {
    const size_t bb = ggml_block_bytes(type), blocks = size_t(N) * size_t(K / 256);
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
            else half_at(208, 0x5555u, true);
        }
    });
    return v;
}
// kind 0: normal. 1: heavy-tailed like the rows `down` reads, SiLU(g) * u with a few large columns.
std::vector<float> rows(int M, int K, int kind, uint32_t seed) {
    std::vector<float> v(size_t(M) * K);
    float* const p = v.data();
    parallel(size_t(M), [=](size_t m) {
        for (int k = 0; k < K; ++k) {
            const uint32_t i = mix(seed) + uint32_t(m * size_t(K) + k) * 3u;
            float x = normal(i);
            if (kind == 1) {
                const float g = 1.5f * x - 1.0f;
                x = g / (1.0f + std::exp(-g)) * normal(i + 1u);
                if (mix(uint32_t(k) * 77u + 5u) % 1500u == 0) x *= 60.0f;
            }
            p[m * size_t(K) + k] = x;
        }
    });
    return v;
}
bool same_bits(const std::vector<float>& a, const std::vector<float>& b) { return a.size() == b.size() && !std::memcmp(a.data(), b.data(), a.size() * 4); }

// ---- repack ---------------------------------------------------------------------------------------------------------------
double seconds(sycl::queue& q, const std::function<void()>& f) {
    q.wait_and_throw();
    const auto t = std::chrono::steady_clock::now();
    f();
    q.wait_and_throw();
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
}
constexpr size_t kTmp = size_t(64) << 20;

void repack_tests(sycl::queue& q, uint32_t type) {
    const auto host = random_blocks(type, kHead, kE, type);
    Buffer<uint8_t> raw(q, host.size()), a(q, host.size()), b(q, host.size()), tmp(q, kTmp);
    raw.put(host);
    for (auto [N, K] : {std::pair{kHead, kE}, {kFf, kE}, {kE, kFf}, {kHeads, kE}, {kE, kHeads}, {256, kE}, {16, 256}, {48, 33 * 256}}) {
        const size_t bytes = kq::weight_bytes(type, N, K);
        check(bytes == size_t(N) * ggml_row_bytes(type, K), "size of " + shape(type, N, K, 0));
        double t[2] = {1e9, 1e9};
        for (int round = 0; round < 3; ++round) {
            q.memcpy(a.p, raw.p, bytes);
            t[0] = std::min(t[0], seconds(q, [&] { must(kq::repack(q, type, a.p, N, K, tmp.p, kTmp)); }));
            q.memcpy(b.p, raw.p, bytes);
            t[1] = std::min(t[1], seconds(q, [&] { must(dense_kquant_iq4xs_dpas::repack_dense_to_xmx_gpu_inplace(q, type, b.p, N, K)); }));
        }
        check(a.get(bytes) == b.get(bytes), "repack " + shape(type, N, K, 0));
        if (bytes > (size_t(8) << 20))
            std::printf("REPACK %-28s %7.1f MiB  chunked %8.3f ms (%6.1f GB/s)  in place %8.3f ms (%6.1f GB/s)\n", shape(type, N, K, 0).c_str(),
                        double(bytes) / 1048576, t[0] * 1e3, double(bytes) / t[0] * 1e-9, t[1] * 1e3, double(bytes) / t[1] * 1e-9);
    }
    // One band at a time, and refusals.
    q.memcpy(a.p, raw.p, kq::weight_bytes(type, 64, kE));
    must(kq::repack(q, type, a.p, 64, kE, tmp.p, kq::weight_bytes(type, 16, kE)));
    q.memcpy(b.p, raw.p, kq::weight_bytes(type, 64, kE));
    must(kq::repack(q, type, b.p, 64, kE, tmp.p, kTmp));
    check(a.get(kq::weight_bytes(type, 64, kE)) == b.get(kq::weight_bytes(type, 64, kE)), "repack by single bands");
    check(!kq::repack(q, type, a.p, 64, kE, tmp.p, kq::weight_bytes(type, 16, kE) - 1) && !kq::repack(q, type, a.p, 24, kE, tmp.p, kTmp) &&
          !kq::repack(q, type, a.p, 16, 128, tmp.p, kTmp) && !kq::repack(q, GGML_Q8_0, a.p, 16, 256, tmp.p, kTmp), "repack refuses");
}

// ---- exact ----------------------------------------------------------------------------------------------------------------
template <uint32_t T>
void raw_rows(sycl::queue& q, const uint8_t* w, const float* x, float* y, int N, int K, int M) {   // the calls of dispatch_gemv_mr
    switch (M) {
        case 1: N >= 4096 ? launch_gemv_mr<T, 1, 2>(q, w, x, y, N, K) : launch_gemv_mr<T, 1, 1>(q, w, x, y, N, K); break;
        case 2: launch_gemv_mr<T, 2, 2>(q, w, x, y, N, K); break;
        case 4: launch_gemv_mr<T, 4, 1>(q, w, x, y, N, K); break;
        case 7: launch_gemv_mr<T, 7, 1>(q, w, x, y, N, K); break;
        case 8: launch_gemv_mr<T, 8, 1>(q, w, x, y, N, K); break;
        case 16: launch_gemv_mr<T, 16, 1>(q, w, x, y, N, K); break;
        default: throw std::logic_error("raw_rows");
    }
}
template <uint32_t T>
void raw_long(sycl::queue& q, const uint8_t* w, const float* x, float* y, int N, int K, int M) {   // the calls of launch_gemm from 8 rows on
    if (M >= 32) launch_gemm_xmx_dpas<T, 4, 8>(q, w, x, y, N, K, M);
    else if (M >= 16) launch_gemm_xmx_dpas<T, 2, 8>(q, w, x, y, N, K, M);
    else launch_gemm_xmx_dpas<T, 1, 8>(q, w, x, y, N, K, M);
}

template <uint32_t T>
void exact_tests(sycl::queue& q) {
    const auto host = random_blocks(T, kHead, kE, T + 100);
    Buffer<uint8_t> raw(q, host.size()), tiles(q, host.size()), tmp(q, kTmp);
    raw.put(host);
    const auto hx = rows(512, kFf, 0, 11);
    Buffer<float> x(q, hx.size());
    x.put(hx);
    size_t cells = 0;
    for (int K : {kE, kFf, kHeads})
        for (int N : {256, kHeads, kE, kFf, kHead}) {
            if (kq::weight_bytes(T, N, K) > host.size()) N = 65552;   // 202048 x 19968 does not exist and would take 2.8 GB; keep a tail of 16
            const size_t bytes = kq::weight_bytes(T, N, K);
            q.memcpy(tiles.p, raw.p, bytes);
            must(kq::repack(q, T, tiles.p, N, K, tmp.p, kTmp));
            Buffer<float> y(q, size_t(16) * N + kGuard), z(q, size_t(16) * N + kGuard);
            for (int M : {1, 2, 4, 7, 8, 16}) {
                q.fill(y.p, -7.0f, y.n);
                raw_rows<T>(q, raw.p, x.p, y.p, N, K, M);
                const auto want = y.get(size_t(M) * N + kGuard);
                for (int lanes : {0, 2, 4, 8}) {
                    if (lanes * M > 32) continue;
                    q.fill(z.p, -7.0f, z.n);
                    kq::Mats m{.type = T};
                    m.add(tiles.p, z.p, N);
                    must(kq::try_exact(q, m, x.p, K, M, false, lanes));
                    check(same_bits(z.get(want.size()), want), "exact " + shape(T, N, K, M) + " lanes=" + std::to_string(lanes));
                    ++cells;
                }
            }
        }
    // Other row counts, by rows of the 16-row result, and four matrices in one launch.
    {
        const int N = kHeads, K = kE;
        q.memcpy(tiles.p, raw.p, kq::weight_bytes(T, N, K));
        must(kq::repack(q, T, tiles.p, N, K, tmp.p, kTmp));
        Buffer<float> y(q, size_t(48) * N), z(q, size_t(48) * N + kGuard);
        for (int r = 0; r < 48; r += 16) raw_rows<T>(q, raw.p, x.p + size_t(r) * K, y.p + size_t(r) * N, N, K, 16);
        const auto want = y.get(y.n);
        for (int M : {3, 5, 6, 9, 11, 15, 17, 23, 31, 32, 33, 48}) {
            kq::Mats m{.type = T};
            m.add(tiles.p, z.p, N);
            must(kq::try_exact(q, m, x.p, K, M, false));
            const auto got = z.get(size_t(M) * N);
            check(!std::memcmp(got.data(), want.data(), got.size() * 4), "exact in chunks " + shape(T, N, K, M));
            ++cells;
        }
        const int n[4] = {2048, 256, 512, 1280};
        for (int M : {1, 4, 16}) {
            kq::Mats m{.type = T};
            size_t row = 0, out = 0;
            for (int v : n) {
                m.add(tiles.p + kq::weight_bytes(T, int(row), K), z.p + out, v);
                row += v, out += size_t(M) * v;
            }
            must(kq::try_exact(q, m, x.p, K, M, false));
            const auto got = z.get(out);
            bool ok = true;
            row = out = 0;
            for (int v : n) {
                for (int i = 0; i < M; ++i) ok = ok && !std::memcmp(&got[out + size_t(i) * v], &want[size_t(i) * N + row], size_t(v) * 4);
                row += v, out += size_t(M) * v;
            }
            check(ok, "exact four matrices " + shape(T, N, K, M));
            ++cells;
        }
    }
    std::printf("NUM  exact %s: %zu cells of SimtXmx against GemvMRKernel, 0-ULP: %s\n", name_of(T), cells, failures ? "see FAIL" : "yes");
    cells = 0;
    for (auto [N, K, most] : {std::tuple{kFf, kE, 512}, {kE, kFf, 512}, {kHeads, kE, 512}, {kE, kHeads, 512}, {1024, kE, 256}, {kHead, kE, 32}}) {
        q.memcpy(tiles.p, raw.p, kq::weight_bytes(T, N, K));
        must(kq::repack(q, T, tiles.p, N, K, tmp.p, kTmp));
        Buffer<float> y(q, size_t(most) * N + kGuard), z(q, size_t(most) * N + kGuard);
        for (int M : {8, 11, 16, 17, 31, 32, 33, 100, 256, 512}) {
            if (M > most) continue;
            q.fill(y.p, -7.0f, y.n);
            q.fill(z.p, -7.0f, z.n);
            raw_long<T>(q, raw.p, x.p, y.p, N, K, M);
            kq::Mats m{.type = T};
            m.add(tiles.p, z.p, N);
            must(kq::try_exact(q, m, x.p, K, M, true));
            check(same_bits(z.get(size_t(M) * N + kGuard), y.get(size_t(M) * N + kGuard)), "exact prefill " + shape(T, N, K, M));
            ++cells;
        }
    }
    std::printf("NUM  exact %s: %zu cells of ExactPrefill against XmxExactGemmKernel, 0-ULP: %s\n", name_of(T), cells, failures ? "see FAIL" : "yes");
}

// ---- accuracy -------------------------------------------------------------------------------------------------------------
// FP64 y = x . W^T for some columns: [M][columns]
std::vector<double> reference(uint32_t type, const uint8_t* raw, const std::vector<int>& cols, int K, const std::vector<float>& x, int M) {
    std::vector<double> out(size_t(M) * cols.size());
    double* const o = out.data();
    const float* const xs = x.data();
    const int* const c = cols.data();
    const size_t C = cols.size();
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
struct Error {
    double all, worst;   // relative L2 over all rows, and of the worst row
};
Error error_of(const std::vector<float>& got, const std::vector<int>& cols, int N, const std::vector<double>& want, int M) {
    double num = 0, den = 0, worst = 0;
    for (int m = 0; m < M; ++m) {
        double a = 0, b = 0;
        for (size_t i = 0; i < cols.size(); ++i) {
            const double w = want[size_t(m) * cols.size() + i], d = got[size_t(m) * N + cols[i]] - w;
            a += d * d, b += w * w;
        }
        if (!std::isfinite(a)) return {INFINITY, INFINITY};
        num += a, den += b;
        worst = std::max(worst, std::sqrt(a / std::max(b, 1e-300)));
    }
    return {std::sqrt(num / std::max(den, 1e-300)), worst};
}
std::vector<int> columns(int N) {
    std::vector<int> c;
    for (int i = 0; i < std::min(N, 32); ++i) c.push_back(i);
    for (int i = 0; i < 64 && N > 128; ++i) c.push_back(32 + int(mix(uint32_t(i) + 9u) % uint32_t(N - 64)));
    for (int i = std::max(32, N - 32); i < N; ++i) c.push_back(i);
    std::sort(c.begin(), c.end());
    c.erase(std::unique(c.begin(), c.end()), c.end());
    return c;
}

void accuracy(sycl::queue& q, uint32_t type, const std::vector<uint8_t>& host, const std::vector<uint8_t>& host2, int N, int K, const char* what, int kind,
              double limit, bool head) {
    const size_t bytes = kq::weight_bytes(type, N, K);
    Buffer<uint8_t> w(q, bytes), u(q, host2.empty() ? 64 : bytes), tmp(q, kTmp);
    q.memcpy(w.p, host.data(), bytes).wait();
    must(kq::repack(q, type, w.p, N, K, tmp.p, kTmp));
    if (!host2.empty()) {
        q.memcpy(u.p, host2.data(), bytes).wait();
        must(kq::repack(q, type, u.p, N, K, tmp.p, kTmp));
    }
    const int most = head ? 32 : 512;
    const auto hx = rows(most, K, kind, 23);
    Buffer<float> x(q, hx.size()), y(q, size_t(most) * N + kGuard);
    x.put(hx);
    Buffer<uint8_t> scratch(q, i8::prefill_packed_bytes(K));
    const auto cols = columns(N);
    const auto g64 = reference(type, host.data(), cols, K, hx, most);
    std::vector<double> u64 = host2.empty() ? std::vector<double>{} : reference(type, host2.data(), cols, K, hx, most);
    for (size_t i = 0; i < u64.size(); ++i) u64[i] *= g64[i] / (1.0 + std::exp(-g64[i]));
    std::string line;
    for (int M : {2, 4, 7, 16, 17, 32, 33, 64, 100, 128, 256, 512}) {
        if (M > most) continue;
        for (int gu = 0; gu < (host2.empty() ? 1 : 2); ++gu) {
            q.fill(y.p, -7.0f, y.n);
            kq::Mats m{.type = type};
            m.add(w.p, y.p, N);
            if (gu) m.add(u.p, nullptr, N);
            must(kq::try_int8(q, m, x.p, scratch.p, scratch.n, K, M, gu, gu == 1));
            const auto got = y.get(size_t(M) * N + kGuard);
            const Error e = error_of(got, cols, N, gu ? u64 : g64, M);
            const bool tail = std::all_of(got.end() - long(kGuard), got.end(), [](float v) { return v == -7.0f; });
            const bool all = std::all_of(got.begin(), got.end() - long(kGuard), [](float v) { return std::isfinite(v) && v != -7.0f; });
            check(e.all < limit && e.worst < 3 * limit && tail && all, std::string("int8 ") + what + (gu ? " gate_up " : " ") + shape(type, N, K, M) + " error " + std::to_string(e.all) + " worst " + std::to_string(e.worst));
            if (M == 2 || M == 16 || M == 32 || M == 512) {
                char s[64];
                std::snprintf(s, sizeof s, " %s%d:%.2e", gu ? "gu" : "M", M, e.all);
                line += s;
            }
        }
    }
    std::printf("NUM  int8 %-10s %-26s %-6s%s\n", what, shape(type, N, K, 0).c_str(), kind ? "heavy" : "normal", line.c_str());
    std::fflush(stdout);
}
// Rows in one launch and rows in another: the same bits up to 32 rows; several matrices in one launch: the same bits.
void int8_bits(sycl::queue& q, uint32_t type) {
    const int N = kHeads + 512, K = kE;
    const auto host = random_blocks(type, N, K, 5);
    Buffer<uint8_t> w(q, host.size()), tmp(q, kTmp), scratch(q, i8::prefill_packed_bytes(K));
    w.put(host);
    must(kq::repack(q, type, w.p, N, K, tmp.p, kTmp));
    const auto hx = rows(512, K, 0, 29);
    Buffer<float> x(q, hx.size()), y(q, size_t(512) * N), z(q, size_t(512) * N);
    x.put(hx);
    const auto one = [&](float* out, int M, bool same) { kq::Mats m{.type = type}; m.add(w.p, out, N); must(kq::try_int8(q, m, x.p, scratch.p, scratch.n, K, M, false, same)); };
    one(y.p, 32, false);
    const auto want = y.get(size_t(32) * N);
    for (int M : {2, 3, 8, 9, 16, 17, 24, 31}) {
        one(z.p, M, false);
        const auto got = z.get(size_t(M) * N);
        check(!std::memcmp(got.data(), want.data(), got.size() * 4), "int8 row bits " + shape(type, N, K, M));
    }
    for (int M : {2, 16, 32, 64, 256, 512}) {
        one(y.p, M, false);
        const auto whole = y.get(size_t(M) * N);
        one(z.p, M, true);
        check(same_bits(z.get(whole.size()), whole), "int8 same input " + shape(type, N, K, M));
        kq::Mats m{.type = type};
        const int n[3] = {kHeads, 256, 256};
        size_t row = 0, out = 0;
        for (int v : n) m.add(w.p + kq::weight_bytes(type, int(row), K), z.p + out, v), row += v, out += size_t(M) * v;
        must(kq::try_int8(q, m, x.p, scratch.p, scratch.n, K, M, false, true));
        const auto got = z.get(out);
        bool ok = true;
        row = out = 0;
        for (int v : n) {
            for (int i = 0; i < M; ++i) ok = ok && !std::memcmp(&got[out + size_t(i) * v], &whole[size_t(i) * N + row], size_t(v) * 4);
            row += v, out += size_t(M) * v;
        }
        check(ok, "int8 project3 " + shape(type, N, K, M));
    }
    // NaN and Inf reach the output of their own rows only; a zero row gives zeros.
    auto bad = hx;
    bad[size_t(1) * K + 300] = NAN, bad[size_t(3) * K + 6000] = INFINITY;
    std::fill_n(bad.begin() + 5L * K, K, 0.0f);
    x.put(bad);
    for (int M : {16, 64}) {
        one(y.p, M, false);
        const auto got = y.get(size_t(M) * N);
        bool ok = true;
        for (int m = 0; m < M; ++m)
            for (int c = 0; c < N; ++c) {
                const float v = got[size_t(m) * N + c];
                ok = ok && (m == 1 || m == 3 ? std::isnan(v) : m == 5 ? v == 0.0f : std::isfinite(v));
            }
        check(ok, "int8 NaN, Inf and zero rows " + shape(type, N, K, M));
    }
    kq::Mats m{.type = type};
    m.add(w.p, y.p, N);
    check(!kq::try_int8(q, m, x.p, scratch.p, kq::scratch_bytes(16, K) - 1, K, 16, false, false) && !kq::try_int8(q, m, x.p, scratch.p, scratch.n, K, 1, false, false) &&
          !kq::try_int8(q, m, x.p, scratch.p, scratch.n, K, 513, false, false) && !kq::try_int8(q, m, x.p, y.p, scratch.n, K, 16, false, false) &&
          !kq::try_int8(q, m, x.p, scratch.p, scratch.n, K, 16, true, false), "int8 refuses");
}
// Rounding error of the activations alone, in FP64.
void scale_model(uint32_t type, const uint8_t* raw, int N, int K, const char* what) {
    for (int kind : {0, 1}) {
        const int M = 32;
        const auto x = rows(M, K, kind, 31);
        const auto cols = columns(N);
        const auto want = reference(type, raw, cols, K, x, M);
        double e[2];
        for (int per : {0, 1}) {
            auto r = x;
            const int block = per ? 256 : K;
            for (size_t at = 0; at < r.size(); at += block) {
                float top = 0;
                for (int k = 0; k < block; ++k) top = std::max(top, std::fabs(r[at + k]));
                const float s = top / 127.0f;
                for (int k = 0; k < block; ++k) r[at + k] = std::nearbyint(r[at + k] / s) * s;
            }
            const auto got = reference(type, raw, cols, K, r, M);
            double num = 0, den = 0;
            for (size_t i = 0; i < got.size(); ++i) num += (got[i] - want[i]) * (got[i] - want[i]), den += want[i] * want[i];
            e[per] = std::sqrt(num / den);
        }
        std::printf("NUM  scales %-10s %-26s %-6s per row %.2e  per 256 K %.2e\n", what, shape(type, N, K, 0).c_str(), kind ? "heavy" : "normal", e[0], e[1]);
        check(e[1] <= e[0] * 1.02, "a scale per 256 K is never worse");
    }
}

// ---- bench ----------------------------------------------------------------------------------------------------------------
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
        std::printf("BENCH %-24s %-20s %9.1f us %7.1f GB/s  x%.3f\n", cell.c_str(), arms[a].name.c_str(), us, double(bytes) / us * 1e-3, first / us);
    }
    std::fflush(stdout);
}
struct Cell {
    const char* what;
    int n[4], count, K;
    bool gate_up;
};
template <uint32_t T>
void benches(sycl::queue& q, const Options& o, uint8_t* flush) {
    using Q = std::conditional_t<T == GGML_Q5_K, kq::Q5, kq::Q6>;
    const auto host = random_blocks(T, kHead, kE, T + 7);
    Buffer<uint8_t> raw(q, host.size()), tiles(q, host.size()), tmp(q, kTmp), scratch(q, i8::prefill_packed_bytes(kFf));
    raw.put(host);
    tiles.put(host);
    must(kq::repack(q, T, tiles.p, kHead, kE, tmp.p, kTmp));   // any run of tiles is a matrix of any shape
    const auto hx = rows(512, kFf, 0, 41);
    Buffer<float> x(q, hx.size()), y(q, std::max(size_t(16) * kHead, size_t(1024) * kFf));
    x.put(hx);
    const Cell cells[] = {{"gate_up", {kFf, kFf}, 2, kE, true}, {"down", {kE}, 1, kFf, false}, {"qkv", {kHeads, 256, 256}, 3, kE, false},
                          {"attn_gate", {kHeads}, 1, kE, false}, {"wo", {kE}, 1, kHeads, false}, {"head", {kHead}, 1, kE, false}};
    for (const Cell& c : cells)
        for (int M : {1, 2, 4, 8, 16, 32, 512}) {
            if (c.n[0] == kHead && (M > 16 || T != GGML_Q5_K)) continue;
            size_t bytes = 0;
            for (int i = 0; i < c.count; ++i) bytes += kq::weight_bytes(T, c.n[i], c.K);
            const int layers = std::clamp(int(host.size() / bytes), 1, M > 32 ? 2 : 12);
            const auto mats = [&, bytes](const uint8_t* base, int l) {
                kq::Mats m{.type = T};
                size_t at = size_t(l) * bytes, out = 0;
                for (int i = 0; i < c.count; ++i) {
                    m.add(base + at, y.p + out, c.n[i]);
                    at += kq::weight_bytes(T, c.n[i], c.K), out += size_t(M) * c.n[i];
                }
                return m;
            };
            const auto finish = [&](const kq::Mats& m) { if (c.gate_up) launch_swiglu(q, m.y[0], m.y[1], m.y[0], M, c.n[0]); };
            std::vector<Arm> arms;
            if (M <= 16)
                arms.push_back({"raw GemvMR", [&](int l) {
                    const auto m = mats(raw.p, l);
                    for (int i = 0; i < m.count; ++i)
                        for (int r = 0; r < M; r += 8) raw_rows<T>(q, m.w[i], x.p + size_t(r) * c.K, m.y[i] + size_t(r) * m.n[i], m.n[i], c.K, std::min(M, 8));
                    finish(m);
                }});
            if (M >= 8)
                arms.push_back({"raw XMX", [&](int l) {
                    const auto m = mats(raw.p, l);
                    for (int i = 0; i < m.count; ++i) raw_long<T>(q, m.w[i], x.p, m.y[i], m.n[i], c.K, M);
                    finish(m);
                }});
            for (int lanes : {0, 2, 4, 8})
                if (M <= 16 && lanes * std::min(M, 16) <= 32 && (!lanes || o.sweep))
                    arms.push_back({lanes ? "SimtXmx R=" + std::to_string(lanes) : "SimtXmx", [&, lanes](int l) {
                        const auto m = mats(tiles.p, l);
                        must(kq::try_exact(q, m, x.p, c.K, M, false, lanes));
                        finish(m);
                    }});
            if (M >= 8)
                arms.push_back({"exact prefill", [&](int l) { const auto m = mats(tiles.p, l); must(kq::try_exact(q, m, x.p, c.K, M, true)); finish(m); }});
            if (M >= 2)
                arms.push_back({"int8", [&](int l) { must(kq::try_int8(q, mats(tiles.p, l), x.p, scratch.p, scratch.n, c.K, M, c.gate_up, false)); }});
            if (M >= 2 && M <= 32 && o.sweep) {
                const auto split = [&]<int WK, int WM, int WN>() {
                    arms.push_back({"int8 WK=" + std::to_string(WK) + " WN=" + std::to_string(WN), [&](int l) {
                        const auto m = mats(tiles.p, l);
                        kq::launch_quant(q, x.p, scratch.p, M, c.K);
                        auto a = kq::args(m, c.K, M);
                        a.x = reinterpret_cast<const int8_t*>(scratch.p), a.scale = reinterpret_cast<const float*>(a.x + size_t(M) * c.K), a.pad = kq::pad32(M);
                        if (c.gate_up) kq::submit<kq::SplitKernel<Q, WK, WM, WN, true>>(q, a, c.n[0]);
                        else kq::submit<kq::SplitKernel<Q, WK, WM, WN, false>>(q, a, m.width());
                    }});
                };
                const auto each = [&]<int WM>() {
                    split.template operator()<1, WM, 1>(), split.template operator()<2, WM, 1>(), split.template operator()<4, WM, 1>(), split.template operator()<8, WM, 1>();
                    split.template operator()<2, WM, 2>(), split.template operator()<4, WM, 2>();
                };
                if (M <= 16) each.template operator()<1>();
                else each.template operator()<2>();
            }
            if (M == 512 && o.sweep) {
                const auto team = [&]<int WM, int WN>() {
                    arms.push_back({"int8 team WM=" + std::to_string(WM) + " WN=" + std::to_string(WN), [&](int l) {
                        const auto m = mats(tiles.p, l);
                        kq::launch_quant(q, x.p, scratch.p, M, c.K);
                        auto a = kq::args(m, c.K, M);
                        a.x = reinterpret_cast<const int8_t*>(scratch.p), a.scale = reinterpret_cast<const float*>(a.x + size_t(M) * c.K), a.pad = kq::pad32(M);
                        if constexpr (WN == 2)
                            if (c.gate_up) return kq::submit<kq::TeamKernel<Q, WM, 2, true>>(q, a, c.n[0]);
                        kq::submit<kq::TeamKernel<Q, WM, WN, false>>(q, a, m.width());
                        finish(m);
                    }});
                };
                team.template operator()<8, 2>(), team.template operator()<16, 1>(), team.template operator()<16, 2>();
            }
            bench(q, flush, std::string(name_of(T)) + " " + c.what + " M=" + std::to_string(M), arms, layers, bytes, o.rounds);
        }
}

void device_tests(const Options& o) {
    sycl::queue q(sycl::gpu_selector_v, [](sycl::exception_list l) { for (auto& e : l) std::rethrow_exception(e); }, sycl::property::queue::in_order{});
    const auto name = q.get_device().get_info<sycl::info::device::name>();
    std::printf("DEV %s driver %s\n", name.c_str(), q.get_device().get_info<sycl::info::device::driver_version>().c_str());
    check(name.find("B70") != std::string::npos, "expected an Arc Pro B70, got " + name);
    std::unique_ptr<GGUFFile> file;
    if (!o.model.empty() && (o.runs("accuracy") || o.runs("scales"))) file = std::make_unique<GGUFFile>(o.model);
    const auto tensor = [&](const std::string& n, uint32_t type, int N, int K) -> const uint8_t* {
        const TensorInfo* t = file ? file->find(n) : nullptr;
        return t && t->type == type && int(t->ne[0]) == K && int(t->ne[1]) == N ? t->host_ptr : nullptr;
    };
#if KQ_PART & 1
    stage(o, "repack", [&] { for (uint32_t t : kTypes) repack_tests(q, t); });
    stage(o, "exact", [&] { each_type([&]<uint32_t T>() { exact_tests<T>(q); }); });
#endif
#if KQ_PART & 2
    stage(o, "scales", [&] {
        for (uint32_t t : kTypes) scale_model(t, random_blocks(t, kE, kFf, 3).data(), kE, kFf, "synthetic");
        for (int l = 0, seen = 0; file && l < 52 && seen < 3; l += 7)
            for (uint32_t t : kTypes)
                if (const auto* w = tensor("blk." + std::to_string(l) + ".ffn_down.weight", t, kE, kFf)) scale_model(t, w, kE, kFf, ("blk." + std::to_string(l)).c_str()), ++seen;
    });
    stage(o, "accuracy", [&] {
        for (uint32_t t : kTypes) {
            int8_bits(q, t);
            accuracy(q, t, random_blocks(t, kFf, kE, 1), random_blocks(t, kFf, kE, 2), kFf, kE, "synthetic", 0, 0.03, false);
            accuracy(q, t, random_blocks(t, kE, kFf, 3), {}, kE, kFf, "synthetic", 0, 0.03, false);
            accuracy(q, t, random_blocks(t, kE, kHeads, 3), {}, kE, kHeads, "synthetic", 0, 0.03, false);
            accuracy(q, t, random_blocks(t, kHeads, kE, 3), {}, kHeads, kE, "synthetic", 0, 0.03, false);
            accuracy(q, t, random_blocks(t, 256, kE, 3), {}, 256, kE, "synthetic", 0, 0.03, false);
            accuracy(q, t, random_blocks(t, kHead, kE, 4), {}, kHead, kE, "synthetic", 0, 0.03, true);
        }
        const auto copy = [](const uint8_t* p, uint32_t t, int N, int K) { return std::vector<uint8_t>(p, p + kq::weight_bytes(t, N, K)); };
        int seen[4] = {};
        for (int l = 0; file && l < 52; ++l)
            for (int i : {0, 1}) {
                const uint32_t t = i ? GGML_Q6_K : GGML_Q5_K;
                const std::string at = "blk." + std::to_string(l) + ".";
                const auto *g = tensor(at + "ffn_gate.weight", t, kFf, kE), *u = tensor(at + "ffn_up.weight", t, kFf, kE), *d = tensor(at + "ffn_down.weight", t, kE, kFf);
                if (g && u && !seen[i]++) accuracy(q, t, copy(g, t, kFf, kE), copy(u, t, kFf, kE), kFf, kE, at.c_str(), 0, 0.03, false);
                if (d && !seen[2 + i]++) accuracy(q, t, copy(d, t, kE, kFf), {}, kE, kFf, at.c_str(), 1, 0.03, false);
            }
        if (const auto* h = tensor("output.weight", GGML_Q5_K, kHead, kE)) accuracy(q, GGML_Q5_K, copy(h, GGML_Q5_K, kHead, kE), {}, kHead, kE, "output", 0, 0.03, true);
        else check(!file, "output.weight is Q5_K");
    });
#endif
#if KQ_PART & 4
    if (o.bench) {
        Buffer<uint8_t> flush(q, kFlush);
        stage(o, "bench", [&] { each_type([&]<uint32_t T>() { benches<T>(q, o, flush.p); }); });
    }
#endif
}
} // namespace

int main(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--no-bench") o.bench = false;
        else if (a == "--sweep") o.sweep = true;
        else if (a == "--only" && i + 1 < argc) o.only = argv[++i];
        else if (a == "--model" && i + 1 < argc) o.model = argv[++i];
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
    std::printf("GPU_MUSE_2C%s %s checks=%d failures=%d\n", !o.only.empty() || !o.bench || KQ_PART != 7 || KQ_TYPES != 11 ? "_PARTIAL" : "", failures ? "FAIL" : "PASS", checks, failures);
    return failures ? 1 : 0;
}
