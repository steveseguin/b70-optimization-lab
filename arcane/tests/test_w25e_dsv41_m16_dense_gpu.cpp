// Wave-25E Track B: Card-4-only gate for deepseek41_unsloth_bal_m16.hpp.
// No graph or monolithic GEMM headers are included. No arguments runs parity, dense cold-DRAM ABBA and the five-shape
// matmul_f32_f32acc crossover sweep. Optional --parity, --dense and --crossover select individual stages.
#include "deepseek41_unsloth_bal_m16.hpp"

#ifdef B70_SHARED_HOST_ONLY
int main() { return 0; }
#else

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
namespace bal = b70::dsv41_unsloth_bal;
namespace v3 = b70::dsv41_unsloth_bal_v3;
namespace m16 = b70::dsv41_unsloth_bal_m16;
namespace q8 = b70::q8p_dpas;
namespace dk = b70::dense_kquant_iq4xs_dpas;
namespace attn = b70::dsv41_attn;
using hf = sycl::half;
using Floats = std::vector<float>;
using Halves = std::vector<uint16_t>;
using b70::GGML_Q6_K;
using b70::GGML_Q8_0_P;

constexpr int kRows = 16, kEmbd = 5120, kQLora = 1280, kKvDim = 512, kFf = 2304;
constexpr int kOGroups = 8, kOLora = 1024, kOGroupIn = 4096, kQDim = 32768, kOCat = 8192;
constexpr float kLimit = 10.0f;
constexpr std::array kMs{9, 10, 11, 12, 13, 14, 15, 16};
constexpr size_t kColdBytes = 24ull << 20;

struct Totals {
    size_t cases = 0, exact = 0, values = 0, swiglu_values = 0, swiglu_mismatch = 0;
    int swiglu_max_ulp = 0;
} totals;

void require(bool ok, const std::string& what) {
    if (!ok) throw std::runtime_error(what);
}
uint16_t f2h(float f) { return std::bit_cast<uint16_t>(static_cast<_Float16>(f)); }
float h2f(uint16_t h) { return float(std::bit_cast<_Float16>(h)); }
uint16_t clamp_h(float f) { return f2h(std::clamp(f, -65504.0f, 65504.0f)); }

struct Free {
    sycl::queue* q;
    void operator()(void* p) const { if (p) sycl::free(p, *q); }
};
template <class T> using DPtr = std::unique_ptr<T, Free>;
template <class T>
DPtr<T> dalloc(sycl::queue& q, size_t n) {
    T* p = static_cast<T*>(sycl::aligned_alloc_device(256, std::max<size_t>(n, 1) * sizeof(T), q));
    require(p != nullptr, "device allocation");
    return DPtr<T>(p, Free{&q});
}
template <class T>
void upload(sycl::queue& q, T* dst, const std::vector<T>& src) {
    q.memcpy(dst, src.data(), src.size() * sizeof(T)).wait_and_throw();
}
template <class T>
std::vector<T> download(sycl::queue& q, const T* src, size_t n) {
    std::vector<T> h(n);
    q.memcpy(h.data(), src, n * sizeof(T)).wait_and_throw();
    return h;
}

inline uint32_t mix32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}
struct Props : bal::detail::Props {};
struct FillWords : Props {
    uint32_t* w;
    size_t n;
    uint32_t seed;
    void operator()(sycl::nd_item<1> it) const {
        const size_t i = it.get_global_linear_id();
        if (i < n) w[i] = mix32(uint32_t(i) * 0x9E3779B9u ^ seed ^ uint32_t(i >> 32));
    }
};
struct FillHalves : Props {
    uint8_t* base;
    size_t stride, offset, per, count;
    float lo, hi;
    uint32_t seed;
    void operator()(sycl::nd_item<1> it) const {
        const size_t i = it.get_global_linear_id();
        if (i >= per * count) return;
        const size_t s = i / per, j = i - s * per;
        const float u = float(mix32(uint32_t(i) ^ seed) & 0xFFFFu) * (1.0f / 65536.0f);
        *reinterpret_cast<hf*>(base + s * stride + offset + 2 * j) = hf(lo + (hi - lo) * u);
    }
};
struct FillFloats : Props {
    float* p;
    size_t n;
    uint32_t seed;
    void operator()(sycl::nd_item<1> it) const {
        const size_t i = it.get_global_linear_id();
        if (i < n) p[i] = float(int(mix32(uint32_t(i) ^ seed) & 0xFFFFFFu) - 0x800000) * (1.0f / 16777216.0f);
    }
};
inline sycl::nd_range<1> flat(size_t n) { return {(n + 255) / 256 * 256, 256}; }
void fill_floats(sycl::queue& q, float* p, size_t n, uint32_t seed) {
    q.parallel_for(flat(n), FillFloats{{}, p, n, seed});
}
void fill_q8p(sycl::queue& q, uint8_t* w, int G, int N, int K, uint32_t seed) {
    const size_t plane = bal::detail::q8p_plane_bytes(N, K), words = size_t(G) * plane / 4;
    q.parallel_for(flat(words), FillWords{{}, reinterpret_cast<uint32_t*>(w), words, seed});
    const size_t per = size_t(N) * size_t(K / 32);
    q.parallel_for(flat(per * G), FillHalves{{}, w, plane, size_t(N) * size_t(K), per, size_t(G),
                                             1.0f / 1024.0f, 1.0f / 256.0f, seed ^ 0x5bd1e995u});
}
void fill_q6k(sycl::queue& q, uint8_t* w, int G, int N, int K, uint32_t seed) {
    const size_t bytes = size_t(G) * bal::detail::q6k_plane_bytes(N, K), tiles = bytes / bal::detail::kQ6KTileBytes;
    q.parallel_for(flat(bytes / 4), FillWords{{}, reinterpret_cast<uint32_t*>(w), bytes / 4, seed});
    q.parallel_for(flat(tiles * 16), FillHalves{{}, w, bal::detail::kQ6KTileBytes, 3328u, 16u, tiles,
                                                1.0f / 16384.0f, 1.0f / 4096.0f, seed ^ 0x5bd1e995u});
}
void fill_w(sycl::queue& q, bool q6, uint8_t* w, int G, int N, int K, uint32_t seed) {
    if (q6) fill_q6k(q, w, G, N, K, seed);
    else fill_q8p(q, w, G, N, K, seed);
}
Floats rand_floats(size_t n, uint32_t seed, bool clamp_cases = false) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> d(-1.0f, 1.0f);
    Floats x(n);
    for (size_t i = 0; i < n; ++i) {
        x[i] = d(rng);
        if (clamp_cases && i % 61 == 7) x[i] = std::copysign(70000.0f + 1000000.0f * std::fabs(x[i]), x[i]);
    }
    return x;
}
Halves rand_halves(size_t n, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> d(-1.0f, 1.0f);
    Halves x(n);
    for (auto& v : x) v = f2h(d(rng));
    return x;
}
Floats widen(const Halves& h) {
    Floats f(h.size());
    for (size_t i = 0; i < h.size(); ++i) f[i] = h2f(h[i]);
    return f;
}

// ---------------------------------------------------------------------------------------------------------------------
// Exact comparisons and write-past-M canaries.
// ---------------------------------------------------------------------------------------------------------------------
template <class T>
void exact(const std::vector<T>& a, const std::vector<T>& b, const std::string& what) {
    require(a.size() == b.size(), what + ": size mismatch");
    totals.values += a.size();
    if (std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0) {
        ++totals.exact;
        return;
    }
    size_t bad = 0;
    for (size_t i = 0; i < a.size(); ++i) bad += std::memcmp(&a[i], &b[i], sizeof(T)) != 0;
    throw std::runtime_error(what + ": 0-ULP mismatch in " + std::to_string(bad) + " values");
}
template <class T>
std::vector<T> capture(sycl::queue& q, const T* d, int width, int M, const std::string& what) {
    auto h = download(q, d, size_t(kRows) * width);
    for (size_t i = size_t(M) * width; i < h.size(); ++i) {
        T ones;
        std::memset(&ones, 0xFF, sizeof(T));
        require(std::memcmp(&h[i], &ones, sizeof(T)) == 0, what + ": write past row M");
    }
    h.resize(size_t(M) * width);
    if constexpr (std::is_same_v<T, float>)
        for (float v : h) require(std::isfinite(v), what + ": nonfinite output");
    return h;
}
template <class T> void canary(sycl::queue& q, T* d, size_t n) { q.memset(d, 0xFF, n * sizeof(T)); }
void parity_ok(const char* family, int M, const char* cfg) {
    ++totals.cases;
    std::printf("PARITY family=%s M=%d %s max_ulp=0 write_past_M=0\n", family, M, cfg);
    std::fflush(stdout);
}

// ---------------------------------------------------------------------------------------------------------------------
// Shipped sliced-M=8 oracles. Every high slice starts at row 8 and uses count=M-8 (including RC=4 short slices).
// ---------------------------------------------------------------------------------------------------------------------
void base_woa(sycl::queue& q, bool q6, const uint8_t* W, const float* xf, const hf* xh, float* yf, hf* yh, int M) {
    for (int r = 0; r < M; r += 8) {
        const int count = std::min(8, M - r);
        const float* xs = xf ? xf + size_t(r) * kQDim : nullptr;
        const hf* xhs = xh ? xh + size_t(r) * kQDim : nullptr;
        float* ys = yf ? yf + size_t(r) * kOCat : nullptr;
        hf* yhs = yh ? yh + size_t(r) * kOCat : nullptr;
        bool ok;
        if (xh) {
            ok = q6 ? v3::try_launch_q6k_xmx_strided_wo_a_hf(q, GGML_Q6_K, W, xhs, ys, yhs, count)
                    : v3::try_launch_q8p_strided_wo_a_hf(q, GGML_Q8_0_P, W, xhs, ys, yhs, count);
        } else {
            require(!yh, "FP32 wo_a oracle has no direct FP16 output");
            ok = q6 ? bal::try_launch_q6k_xmx_strided_wo_a(q, GGML_Q6_K, W, xs, ys, count)
                    : bal::try_launch_q8p_strided_wo_a(q, GGML_Q8_0_P, W, xs, ys, count);
        }
        require(ok, "shipped sliced wo_a oracle declined");
    }
}
void new_woa(sycl::queue& q, bool q6, const uint8_t* W, const float* xf, const hf* xh, float* yf, hf* yh, int M) {
    const bool ok = q6 ? m16::try_launch_q6k_xmx_strided_wo_a_m16_hf(q, GGML_Q6_K, W, xf, xh, yf, yh, M)
                       : m16::try_launch_q8p_strided_wo_a_m16_hf(q, GGML_Q8_0_P, W, xf, xh, yf, yh, M);
    require(ok, "M16 wo_a launch declined");
}
void base_gemm(sycl::queue& q, bool q6, const uint8_t* W, const float* xf, const hf* xh, float* yf, hf* yh,
               int N, int K, int M) {
    for (int r = 0; r < M; r += 8) {
        const int count = std::min(8, M - r);
        const float* xs = xf ? xf + size_t(r) * K : nullptr;
        const hf* xhs = xh ? xh + size_t(r) * K : nullptr;
        float* ys = yf ? yf + size_t(r) * N : nullptr;
        hf* yhs = yh ? yh + size_t(r) * N : nullptr;
        const bool ok = q6 ? v3::try_launch_q6k_xmx_gemm_m8_nt2(q, GGML_Q6_K, W, xs, xhs, ys, count, N, K)
                           : v3::try_launch_q8p_gemm_m8_nt2(q, GGML_Q8_0_P, W, xs, xhs, ys, yhs, count, N, K);
        require(ok, "shipped sliced GEMM oracle declined");
    }
}
void new_gemm(sycl::queue& q, bool q6, const uint8_t* W, const float* xf, const hf* xh, float* yf, hf* yh,
              int N, int K, int M) {
    const bool ok = q6 ? m16::try_launch_q6k_xmx_gemm_m16_nt1(q, GGML_Q6_K, W, xf, xh, yf, M, N, K)
                       : m16::try_launch_q8p_gemm_m16_nt2(q, GGML_Q8_0_P, W, xf, xh, yf, yh, M, N, K);
    require(ok, "M16 GEMM launch declined");
}
void base_qkv(sycl::queue& q, bool q6, const uint8_t* W0, const uint8_t* W1, const float* X,
              float* Y0, float* Y1, int M) {
    for (int r = 0; r < M; r += 8) {
        const int count = std::min(8, M - r);
        const bool ok = q6 ? bal::try_launch_q6k_xmx_dual_qkv(q, GGML_Q6_K, GGML_Q6_K, W0, W1, X + size_t(r) * kEmbd,
                                                               Y0 + size_t(r) * kQLora, Y1 + size_t(r) * kKvDim, count)
                           : bal::try_launch_q8p_dual_qkv(q, GGML_Q8_0_P, GGML_Q8_0_P, W0, W1, X + size_t(r) * kEmbd,
                                                           Y0 + size_t(r) * kQLora, Y1 + size_t(r) * kKvDim, count);
        require(ok, "shipped sliced dual-QKV oracle declined");
    }
}
void new_qkv(sycl::queue& q, bool q6, const uint8_t* W0, const uint8_t* W1, const float* X,
             float* Y0, float* Y1, int M) {
    const bool ok = q6 ? m16::try_launch_q6k_xmx_dual_qkv_m16(q, GGML_Q6_K, GGML_Q6_K, W0, W1, X, Y0, Y1, M)
                       : m16::try_launch_q8p_dual_qkv_m16(q, GGML_Q8_0_P, GGML_Q8_0_P, W0, W1, X, Y0, Y1, M);
    require(ok, "M16 dual-QKV launch declined");
}
void base_rope(sycl::queue& q, bool q6, const uint8_t* W, const float* X, float* Y, float* cs,
               int M, int pos0, int ratio, const int32_t* pos_dev) {
    for (int r = 0; r < M; r += 8) {
        const int count = std::min(8, M - r);
        const int32_t* ps = pos_dev ? pos_dev + r : nullptr;
        const int rpos0 = pos_dev ? pos0 : pos0 + r;
        const bool ok = q6 ? bal::try_launch_q6k_xmx_wqb_rope(q, GGML_Q6_K, W, X + size_t(r) * kQLora,
                                                               Y + size_t(r) * kQDim, cs + size_t(r) * 64, count,
                                                               rpos0, ratio, kQDim, kQLora, ps)
                           : bal::try_launch_q8p_wqb_rope(q, GGML_Q8_0_P, W, X + size_t(r) * kQLora,
                                                           Y + size_t(r) * kQDim, cs + size_t(r) * 64, count,
                                                           rpos0, ratio, kQDim, kQLora, ps);
        require(ok, "shipped sliced wq_b+RoPE oracle declined");
    }
}
void new_rope(sycl::queue& q, bool q6, const uint8_t* W, const float* X, float* Y, float* cs,
              int M, int pos0, int ratio, const int32_t* pos_dev) {
    const bool ok = q6 ? m16::try_launch_q6k_xmx_wqb_rope_m16(q, GGML_Q6_K, W, X, Y, cs, M, pos0, ratio,
                                                               kQDim, kQLora, pos_dev)
                       : m16::try_launch_q8p_wqb_rope_m16(q, GGML_Q8_0_P, W, X, Y, cs, M, pos0, ratio,
                                                           kQDim, kQLora, pos_dev);
    require(ok, "M16 wq_b+RoPE launch declined");
}
void base_shexp(sycl::queue& q, const uint8_t* Wg, const uint8_t* Wu, const float* X, hf* A, int M) {
    for (int r = 0; r < M; r += 8) {
        const int count = std::min(8, M - r);
        require(v3::try_launch_q8p_dual_shexp_swiglu_hf(q, GGML_Q8_0_P, GGML_Q8_0_P, Wg, Wu,
                                                         X + size_t(r) * kEmbd, A + size_t(r) * kFf, kLimit, count),
                "shipped sliced shexp oracle declined");
    }
}
void new_shexp(sycl::queue& q, const uint8_t* Wg, const uint8_t* Wu, const float* X, hf* A, int M) {
    require(m16::try_launch_q8p_dual_shexp_swiglu_m16_hf(q, GGML_Q8_0_P, GGML_Q8_0_P, Wg, Wu, X, A, kLimit, M),
            "M16 shexp launch declined");
}

// ---------------------------------------------------------------------------------------------------------------------
// Full-production-shape parity at every M=9..16.
// ---------------------------------------------------------------------------------------------------------------------
void parity_woa(sycl::queue& q, bool q6) {
    const int N = kOLora, K = kOGroupIn, G = kOGroups;
    const size_t plane = q6 ? bal::detail::q6k_plane_bytes(N, K) : bal::detail::q8p_plane_bytes(N, K);
    auto w = dalloc<uint8_t>(q, size_t(G) * plane);
    fill_w(q, q6, w.get(), G, N, K, q6 ? 0x101u : 0x102u);
    auto xf = dalloc<float>(q, size_t(kRows) * kQDim);
    auto xh = dalloc<hf>(q, size_t(kRows) * kQDim);
    const Halves hh = rand_halves(size_t(kRows) * kQDim, 0x103u);
    upload(q, xf.get(), rand_floats(size_t(kRows) * kQDim, 0x104u, true));
    upload(q, reinterpret_cast<uint16_t*>(xh.get()), hh);
    auto bf = dalloc<float>(q, size_t(kRows) * kOCat), ff = dalloc<float>(q, size_t(kRows) * kOCat);
    auto bh = dalloc<hf>(q, size_t(kRows) * kOCat), fh = dalloc<hf>(q, size_t(kRows) * kOCat);
    for (int M : kMs) {
        for (int use_hf = 0; use_hf < 2; ++use_hf) {
            canary(q, ff.get(), size_t(kRows) * kOCat);
            canary(q, fh.get(), size_t(kRows) * kOCat);
            new_woa(q, q6, w.get(), use_hf ? nullptr : xf.get(), use_hf ? xh.get() : nullptr, ff.get(), fh.get(), M);
            const Floats got = capture(q, ff.get(), kOCat, M, "M16 wo_a FP32");
            const Halves goth = capture(q, reinterpret_cast<uint16_t*>(fh.get()), kOCat, M, "M16 wo_a FP16");
            base_woa(q, q6, w.get(), use_hf ? nullptr : xf.get(), use_hf ? xh.get() : nullptr, bf.get(),
                     use_hf ? bh.get() : nullptr, M);
            const Floats want = download(q, bf.get(), size_t(M) * kOCat);
            exact(want, got, "M16 wo_a FP32 vs two shipped slices");
            Halves wanth;
            if (use_hf) wanth = download(q, reinterpret_cast<uint16_t*>(bh.get()), size_t(M) * kOCat);
            else {
                wanth.resize(want.size());
                for (size_t i = 0; i < want.size(); ++i) wanth[i] = clamp_h(want[i]);
            }
            exact(wanth, goth, "M16 wo_a FP16 vs shipped clamp");
            parity_ok(q6 ? "wo_a_q6k_xmx_m16" : "wo_a_q8p_m16", M, use_hf ? "X=fp16 Y=fp32+fp16" : "X=fp32 Y=fp32+fp16");
        }
    }
}

void parity_gemm(sycl::queue& q, bool q6, const char* family, int N, int K, uint32_t seed) {
    const size_t wb = q6 ? bal::detail::q6k_plane_bytes(N, K) : bal::detail::q8p_plane_bytes(N, K);
    auto w = dalloc<uint8_t>(q, wb);
    fill_w(q, q6, w.get(), 1, N, K, seed);
    auto xf = dalloc<float>(q, size_t(kRows) * K);
    auto xh = dalloc<hf>(q, size_t(kRows) * K);
    upload(q, xf.get(), rand_floats(size_t(kRows) * K, seed + 1, true));
    upload(q, reinterpret_cast<uint16_t*>(xh.get()), rand_halves(size_t(kRows) * K, seed + 2));
    auto bf = dalloc<float>(q, size_t(kRows) * N), ff = dalloc<float>(q, size_t(kRows) * N);
    auto bh = dalloc<hf>(q, size_t(kRows) * N), fh = dalloc<hf>(q, size_t(kRows) * N);
    for (int M : kMs) {
        for (int use_hf = 0; use_hf < 2; ++use_hf) {
            canary(q, ff.get(), size_t(kRows) * N);
            canary(q, fh.get(), size_t(kRows) * N);
            new_gemm(q, q6, w.get(), use_hf ? nullptr : xf.get(), use_hf ? xh.get() : nullptr,
                     ff.get(), q6 ? nullptr : fh.get(), N, K, M);
            const Floats got = capture(q, ff.get(), N, M, "M16 GEMM");
            base_gemm(q, q6, w.get(), use_hf ? nullptr : xf.get(), use_hf ? xh.get() : nullptr,
                      bf.get(), q6 ? nullptr : bh.get(), N, K, M);
            exact(download(q, bf.get(), size_t(M) * N), got, "M16 GEMM vs two shipped slices");
            if (!q6) {
                const Halves goth = capture(q, reinterpret_cast<uint16_t*>(fh.get()), N, M, "M16 GEMM FP16");
                exact(download(q, reinterpret_cast<uint16_t*>(bh.get()), size_t(M) * N), goth, "M16 GEMM FP16");
            }
            parity_ok(family, M, use_hf ? "X=fp16" : "X=fp32");
        }
    }
}

void parity_qkv(sycl::queue& q, bool q6) {
    const size_t w0b = q6 ? bal::detail::q6k_plane_bytes(kQLora, kEmbd) : bal::detail::q8p_plane_bytes(kQLora, kEmbd);
    const size_t w1b = q6 ? bal::detail::q6k_plane_bytes(kKvDim, kEmbd) : bal::detail::q8p_plane_bytes(kKvDim, kEmbd);
    auto w0 = dalloc<uint8_t>(q, w0b), w1 = dalloc<uint8_t>(q, w1b);
    fill_w(q, q6, w0.get(), 1, kQLora, kEmbd, 0x201u + q6);
    fill_w(q, q6, w1.get(), 1, kKvDim, kEmbd, 0x203u + q6);
    auto x = dalloc<float>(q, size_t(kRows) * kEmbd);
    upload(q, x.get(), rand_floats(size_t(kRows) * kEmbd, 0x205u, true));
    auto b0 = dalloc<float>(q, size_t(kRows) * kQLora), b1 = dalloc<float>(q, size_t(kRows) * kKvDim);
    auto f0 = dalloc<float>(q, size_t(kRows) * kQLora), f1 = dalloc<float>(q, size_t(kRows) * kKvDim);
    for (int M : kMs) {
        canary(q, f0.get(), size_t(kRows) * kQLora);
        canary(q, f1.get(), size_t(kRows) * kKvDim);
        new_qkv(q, q6, w0.get(), w1.get(), x.get(), f0.get(), f1.get(), M);
        const Floats g0 = capture(q, f0.get(), kQLora, M, "M16 QKV qa");
        const Floats g1 = capture(q, f1.get(), kKvDim, M, "M16 QKV kv");
        base_qkv(q, q6, w0.get(), w1.get(), x.get(), b0.get(), b1.get(), M);
        exact(download(q, b0.get(), size_t(M) * kQLora), g0, "M16 QKV qa vs shipped");
        exact(download(q, b1.get(), size_t(M) * kKvDim), g1, "M16 QKV kv vs shipped");
        parity_ok(q6 ? "dual_qkv_q6k_xmx_m16" : "dual_qkv_q8p_m16", M, "wq_a+wkv");
    }
}

void parity_rope(sycl::queue& q, bool q6) {
    const size_t wb = q6 ? bal::detail::q6k_plane_bytes(kQDim, kQLora) : bal::detail::q8p_plane_bytes(kQDim, kQLora);
    auto w = dalloc<uint8_t>(q, wb);
    fill_w(q, q6, w.get(), 1, kQDim, kQLora, q6 ? 0x301u : 0x302u);
    auto x = dalloc<float>(q, size_t(kRows) * kQLora);
    upload(q, x.get(), rand_floats(size_t(kRows) * kQLora, 0x303u, true));
    auto by = dalloc<float>(q, size_t(kRows) * kQDim), fy = dalloc<float>(q, size_t(kRows) * kQDim);
    auto bc = dalloc<float>(q, size_t(kRows) * 64), fc = dalloc<float>(q, size_t(kRows) * 64);
    auto pos = dalloc<int32_t>(q, kRows);
    constexpr int pos0 = 4096, ratio = 1;
    for (int M : kMs) {
        std::vector<int32_t> hp(kRows);
        for (int m = 0; m < M; ++m) hp[m] = pos0 + (m * 5 + 3) % M;
        upload(q, pos.get(), hp);
        canary(q, fy.get(), size_t(kRows) * kQDim);
        new_rope(q, q6, w.get(), x.get(), fy.get(), fc.get(), M, pos0, ratio, pos.get());
        const Floats got = capture(q, fy.get(), kQDim, M, "M16 wq_b+RoPE pos_dev");
        base_rope(q, q6, w.get(), x.get(), by.get(), bc.get(), M, pos0, ratio, pos.get());
        exact(download(q, by.get(), size_t(M) * kQDim), got, "M16 wq_b+RoPE pos_dev vs shipped");
        parity_ok(q6 ? "wqb_rope_q6k_xmx_m16" : "wqb_rope_q8p_m16", M, "pos_dev=wide_nonmonotonic");
        if (M == 16) {
            canary(q, fy.get(), size_t(kRows) * kQDim);
            new_rope(q, q6, w.get(), x.get(), fy.get(), fc.get(), M, pos0, ratio, nullptr);
            const Floats linear = capture(q, fy.get(), kQDim, M, "M16 wq_b+RoPE linear");
            base_rope(q, q6, w.get(), x.get(), by.get(), bc.get(), M, pos0, ratio, nullptr);
            exact(download(q, by.get(), size_t(M) * kQDim), linear, "M16 wq_b+RoPE linear vs shipped");
            parity_ok(q6 ? "wqb_rope_q6k_xmx_m16" : "wqb_rope_q8p_m16", M, "pos_dev=null");
        }
    }
}

void parity_shexp(sycl::queue& q) {
    const size_t wb = bal::detail::q8p_plane_bytes(kFf, kEmbd);
    auto wg = dalloc<uint8_t>(q, wb), wu = dalloc<uint8_t>(q, wb);
    fill_q8p(q, wg.get(), 1, kFf, kEmbd, 0x401u);
    fill_q8p(q, wu.get(), 1, kFf, kEmbd, 0x402u);
    auto x = dalloc<float>(q, size_t(kRows) * kEmbd);
    upload(q, x.get(), rand_floats(size_t(kRows) * kEmbd, 0x403u, true));
    auto ba = dalloc<hf>(q, size_t(kRows) * kFf), fa = dalloc<hf>(q, size_t(kRows) * kFf);
    for (int M : kMs) {
        canary(q, fa.get(), size_t(kRows) * kFf);
        new_shexp(q, wg.get(), wu.get(), x.get(), fa.get(), M);
        const Halves got = capture(q, reinterpret_cast<uint16_t*>(fa.get()), kFf, M, "M16 shexp");
        base_shexp(q, wg.get(), wu.get(), x.get(), ba.get(), M);
        const Halves want = download(q, reinterpret_cast<uint16_t*>(ba.get()), size_t(M) * kFf);
        int max_ulp = 0;
        size_t mismatch = 0;
        auto ordered = [](uint16_t h) { return (h & 0x8000u) ? -int(h & 0x7FFFu) : int(h); };
        for (size_t i = 0; i < got.size(); ++i) {
            require(std::isfinite(h2f(got[i])), "M16 shexp nonfinite");
            const int ulp = std::abs(ordered(got[i]) - ordered(want[i]));
            max_ulp = std::max(max_ulp, ulp);
            mismatch += ulp != 0;
        }
        require(max_ulp == 0, "M16 shexp FP16 mismatch");
        totals.swiglu_values += got.size();
        totals.swiglu_mismatch += mismatch;
        totals.swiglu_max_ulp = std::max(totals.swiglu_max_ulp, max_ulp);
        ++totals.cases;
        ++totals.exact;
        std::printf("PARITY family=dual_shexp_swiglu_m16_hf M=%d fp16_mismatch=%zu/%zu max_fp16_ulp=%d write_past_M=0\n",
                    M, mismatch, got.size(), max_ulp);
        std::fflush(stdout);
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Cold-DRAM dense ABBA. Every sample visits distinct weights whose total footprint exceeds 24 MiB (> B70 L2).
// ---------------------------------------------------------------------------------------------------------------------
struct PairTime { double a = 0.0, b = 0.0; };
template <class Fn>
double sample_us(sycl::queue& q, int slots, Fn&& fn) {
    q.wait_and_throw();
    const auto t0 = std::chrono::steady_clock::now();
    for (int s = 0; s < slots; ++s) fn(s);
    q.wait_and_throw();
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / slots;
}
template <class A, class B>
PairTime abba_pair(sycl::queue& q, const char* family, int slots, A&& a, B&& b) {
    std::array<double, 2> at{}, bt{};
    for (int r = 0; r < 2; ++r) {
        const double a1 = sample_us(q, slots, a), b1 = sample_us(q, slots, b);
        const double b2 = sample_us(q, slots, b), a2 = sample_us(q, slots, a);
        at[r] = (a1 + a2) * 0.5;
        bt[r] = (b1 + b2) * 0.5;
        std::printf("ABBA_ROUND family=%s rep=%d slots=%d A1_us=%.3f B1_us=%.3f B2_us=%.3f A2_us=%.3f\n",
                    family, r, slots, a1, b1, b2, a2);
        std::fflush(stdout);
    }
    return {(at[0] + at[1]) * 0.5, (bt[0] + bt[1]) * 0.5};
}
int cold_slots(size_t bytes) { return std::max(2, int((kColdBytes + bytes - 1) / bytes)); }

struct DeinterleaveWoA : Props {
    const float* src;
    float* dst;
    int M;
    void operator()(sycl::nd_item<1> it) const {
        const size_t i = it.get_global_linear_id(), n = size_t(M) * kQDim;
        if (i >= n) return;
        const int k = int(i % kOGroupIn);
        const size_t mg = i / kOGroupIn;
        const int g = int(mg / M), m = int(mg % M);
        dst[(size_t(g) * M + m) * kOGroupIn + k] = src[size_t(m) * kQDim + size_t(g) * kOGroupIn + k];
    }
};
struct InterleaveWoA : Props {
    const float* src;
    float* dst;
    int M;
    void operator()(sycl::nd_item<1> it) const {
        const size_t i = it.get_global_linear_id(), n = size_t(M) * kOCat;
        if (i >= n) return;
        const int n0 = int(i % kOLora);
        const size_t mg = i / kOLora;
        const int g = int(mg / M), m = int(mg % M);
        dst[size_t(m) * kOCat + size_t(g) * kOLora + n0] = src[(size_t(g) * M + m) * kOLora + n0];
    }
};
template <int WK>
void base_q8_wk(sycl::queue& q, const uint8_t* W, const float* X, float* Y, int N, int K, int count) {
    const auto* scales = reinterpret_cast<const uint32_t*>(W + size_t(N) * K);
    const sycl::event ev = count <= 4
        ? q8::launch_q8p_dpas_slice<4, 1, WK, false>(q, W, scales, X, Y, N, K, count, nullptr, false)
        : q8::launch_q8p_dpas_slice<8, 1, WK, false>(q, W, scales, X, Y, N, K, count, nullptr, false);
    b70::prof_emit(ev);
}
void base_q8_projection(sycl::queue& q, const uint8_t* W, const float* X, float* Y, int N, int K, int M) {
    for (int r = 0; r < M; r += 8) {
        const int count = std::min(8, M - r);
        switch (q8::select_wg_k(N, K)) {
            case 4: base_q8_wk<4>(q, W, X + size_t(r) * K, Y + size_t(r) * N, N, K, count); break;
            case 16: base_q8_wk<16>(q, W, X + size_t(r) * K, Y + size_t(r) * N, N, K, count); break;
            case 20: base_q8_wk<20>(q, W, X + size_t(r) * K, Y + size_t(r) * N, N, K, count); break;
            default: throw std::runtime_error("unexpected shipped Q8 split");
        }
    }
}

void dense_woa(sycl::queue& q, bool q6) {
    const size_t plane = q6 ? bal::detail::q6k_plane_bytes(kOLora, kOGroupIn)
                            : bal::detail::q8p_plane_bytes(kOLora, kOGroupIn);
    const size_t bytes = size_t(kOGroups) * plane;
    const int slots = cold_slots(bytes);
    auto w = dalloc<uint8_t>(q, size_t(slots) * bytes);
    for (int s = 0; s < slots; ++s) fill_w(q, q6, w.get() + size_t(s) * bytes, kOGroups, kOLora, kOGroupIn,
                                           0x1000u + s + (q6 ? 64 : 0));
    auto x = dalloc<float>(q, size_t(kRows) * kQDim);
    upload(q, x.get(), rand_floats(size_t(kRows) * kQDim, 0x1080u));
    auto a = dalloc<float>(q, size_t(kRows) * kOCat), b = dalloc<float>(q, size_t(kRows) * kOCat);
    auto si = dalloc<float>(q, size_t(kRows) * kQDim), so = dalloc<float>(q, size_t(kRows) * kOCat);
    auto base = [&](int s) {
        q.parallel_for(flat(size_t(kRows) * kQDim), DeinterleaveWoA{{}, x.get(), si.get(), kRows});
        const uint8_t* ws = w.get() + size_t(s) * bytes;
        for (int g = 0; g < kOGroups; ++g) {
            const uint8_t* wg = ws + size_t(g) * plane;
            float* gx = si.get() + size_t(g) * kRows * kOGroupIn;
            float* gy = so.get() + size_t(g) * kRows * kOLora;
            if (q6) {
                for (int r = 0; r < kRows; r += 8)
                    b70::prof_emit(dk::launch_dense_dpas_slice<8, 1, 1, 16>(q, GGML_Q6_K, wg,
                        gx + size_t(r) * kOGroupIn, gy + size_t(r) * kOLora, kOLora, kOGroupIn, 8, nullptr, false));
            } else base_q8_projection(q, wg, gx, gy, kOLora, kOGroupIn, kRows);
        }
        q.parallel_for(flat(size_t(kRows) * kOCat), InterleaveWoA{{}, so.get(), a.get(), kRows});
    };
    auto fused = [&](int s) {
        new_woa(q, q6, w.get() + size_t(s) * bytes, x.get(), nullptr, b.get(), nullptr, kRows);
    };
    const char* name = q6 ? "wo_a_q6k_xmx_m16_vs_18launch" : "wo_a_q8p_m16_vs_18launch";
    const PairTime t = abba_pair(q, name, slots, base, fused);
    base(0);
    fused(0);
    exact(download(q, a.get(), size_t(kRows) * kOCat), download(q, b.get(), size_t(kRows) * kOCat),
          "dense ABBA wo_a output");
    std::printf("DENSE_ABBA kernel=%s M=16 slots=%d weight_MiB=%.3f baseline_us=%.3f m16_us=%.3f speedup=%.4fx\n",
                name, slots, double(slots * bytes) / double(1ull << 20), t.a, t.b, t.a / t.b);
    std::fflush(stdout);
}

// Match the graph's packed MLA -> wo_a -> FP16 cat path. Compare
// against two shipped M=8 slices with the same input and output types.
void dense_woa_half(sycl::queue& q, bool q6) {
    const size_t bytes = size_t(kOGroups) * (q6 ? bal::detail::q6k_plane_bytes(kOLora, kOGroupIn)
                                               : bal::detail::q8p_plane_bytes(kOLora, kOGroupIn));
    const int slots = cold_slots(bytes);
    auto w = dalloc<uint8_t>(q, size_t(slots) * bytes);
    for (int s = 0; s < slots; ++s)
        fill_w(q, q6, w.get() + size_t(s) * bytes, kOGroups, kOLora, kOGroupIn, 0x1200u + s);
    auto x = dalloc<hf>(q, size_t(kRows) * kQDim);
    upload(q, reinterpret_cast<uint16_t*>(x.get()), rand_halves(size_t(kRows) * kQDim, 0x1280u));
    const size_t count = size_t(kRows) * kOCat;
    auto a = dalloc<hf>(q, count), b = dalloc<hf>(q, count);
    auto base = [&](int s) { base_woa(q, q6, w.get() + size_t(s) * bytes, nullptr, x.get(), nullptr, a.get(), kRows); };
    auto fused = [&](int s) { new_woa(q, q6, w.get() + size_t(s) * bytes, nullptr, x.get(), nullptr, b.get(), kRows); };
    const char* name = q6 ? "wo_a_q6k_m16_half" : "wo_a_q8p_m16_half";
    const PairTime t = abba_pair(q, name, slots, base, fused);
    base(0);
    fused(0);
    exact(download(q, reinterpret_cast<uint16_t*>(a.get()), count),
          download(q, reinterpret_cast<uint16_t*>(b.get()), count), "dense ABBA packed wo_a");
    std::printf("DENSE_ABBA kernel=%s M=16 slots=%d weight_MiB=%.3f baseline_us=%.3f m16_us=%.3f speedup=%.4fx\n",
                name, slots, double(slots * bytes) / double(1ull << 20), t.a, t.b, t.a / t.b);
}

void dense_gemm(sycl::queue& q, bool q6, const char* name, int N, int K, uint32_t seed, bool packed = false) {
    const size_t bytes = q6 ? bal::detail::q6k_plane_bytes(N, K) : bal::detail::q8p_plane_bytes(N, K);
    const int slots = cold_slots(bytes);
    auto w = dalloc<uint8_t>(q, size_t(slots) * bytes);
    for (int s = 0; s < slots; ++s) fill_w(q, q6, w.get() + size_t(s) * bytes, 1, N, K, seed + s);
    const size_t size = size_t(kRows) * K;
    auto x = dalloc<float>(q, size);
    auto* xf = packed ? nullptr : x.get();
    auto* xh = packed ? reinterpret_cast<hf*>(x.get()) : nullptr;
    if (packed) upload(q, reinterpret_cast<uint16_t*>(xh), rand_halves(size, seed + 64));
    else upload(q, xf, rand_floats(size, seed + 64));
    auto a = dalloc<float>(q, size_t(kRows) * N), b = dalloc<float>(q, size_t(kRows) * N);
    auto base = [&](int s) { base_gemm(q, q6, w.get() + size_t(s) * bytes, xf, xh, a.get(), nullptr, N, K, kRows); };
    auto fused = [&](int s) { new_gemm(q, q6, w.get() + size_t(s) * bytes, xf, xh, b.get(), nullptr, N, K, kRows); };
    const PairTime t = abba_pair(q, name, slots, base, fused);
    base(0);
    fused(0);
    exact(download(q, a.get(), size_t(kRows) * N), download(q, b.get(), size_t(kRows) * N), "dense ABBA GEMM output");
    std::printf("DENSE_ABBA kernel=%s M=16 slots=%d weight_MiB=%.3f baseline_us=%.3f m16_us=%.3f speedup=%.4fx\n",
                name, slots, double(slots * bytes) / double(1ull << 20), t.a, t.b, t.a / t.b);
    std::fflush(stdout);
}

void dense_qkv(sycl::queue& q, bool q6) {
    const size_t b0 = q6 ? bal::detail::q6k_plane_bytes(kQLora, kEmbd) : bal::detail::q8p_plane_bytes(kQLora, kEmbd);
    const size_t b1 = q6 ? bal::detail::q6k_plane_bytes(kKvDim, kEmbd) : bal::detail::q8p_plane_bytes(kKvDim, kEmbd);
    const int slots = cold_slots(b0 + b1);
    auto w0 = dalloc<uint8_t>(q, size_t(slots) * b0), w1 = dalloc<uint8_t>(q, size_t(slots) * b1);
    for (int s = 0; s < slots; ++s) {
        fill_w(q, q6, w0.get() + size_t(s) * b0, 1, kQLora, kEmbd, 0x2000u + s + q6);
        fill_w(q, q6, w1.get() + size_t(s) * b1, 1, kKvDim, kEmbd, 0x2040u + s + q6);
    }
    auto x = dalloc<float>(q, size_t(kRows) * kEmbd);
    upload(q, x.get(), rand_floats(size_t(kRows) * kEmbd, 0x2080u));
    auto a0 = dalloc<float>(q, size_t(kRows) * kQLora), a1 = dalloc<float>(q, size_t(kRows) * kKvDim);
    auto c0 = dalloc<float>(q, size_t(kRows) * kQLora), c1 = dalloc<float>(q, size_t(kRows) * kKvDim);
    auto base = [&](int s) { base_qkv(q, q6, w0.get() + size_t(s) * b0, w1.get() + size_t(s) * b1,
                                      x.get(), a0.get(), a1.get(), kRows); };
    auto fused = [&](int s) { new_qkv(q, q6, w0.get() + size_t(s) * b0, w1.get() + size_t(s) * b1,
                                      x.get(), c0.get(), c1.get(), kRows); };
    const char* name = q6 ? "dual_qkv_q6k_xmx_m16" : "dual_qkv_q8p_m16";
    const PairTime t = abba_pair(q, name, slots, base, fused);
    base(0);
    fused(0);
    exact(download(q, a0.get(), size_t(kRows) * kQLora), download(q, c0.get(), size_t(kRows) * kQLora), "ABBA QKV qa");
    exact(download(q, a1.get(), size_t(kRows) * kKvDim), download(q, c1.get(), size_t(kRows) * kKvDim), "ABBA QKV kv");
    std::printf("DENSE_ABBA kernel=%s M=16 slots=%d weight_MiB=%.3f baseline_us=%.3f m16_us=%.3f speedup=%.4fx\n",
                name, slots, double(slots * (b0 + b1)) / double(1ull << 20), t.a, t.b, t.a / t.b);
    std::fflush(stdout);
}

void dense_rope(sycl::queue& q, bool q6) {
    const size_t bytes = q6 ? bal::detail::q6k_plane_bytes(kQDim, kQLora) : bal::detail::q8p_plane_bytes(kQDim, kQLora);
    const int slots = cold_slots(bytes);
    auto w = dalloc<uint8_t>(q, size_t(slots) * bytes);
    for (int s = 0; s < slots; ++s) fill_w(q, q6, w.get() + size_t(s) * bytes, 1, kQDim, kQLora, 0x3000u + s + q6);
    auto x = dalloc<float>(q, size_t(kRows) * kQLora);
    upload(q, x.get(), rand_floats(size_t(kRows) * kQLora, 0x3080u));
    auto a = dalloc<float>(q, size_t(kRows) * kQDim), b = dalloc<float>(q, size_t(kRows) * kQDim);
    auto ac = dalloc<float>(q, size_t(kRows) * 64), bc = dalloc<float>(q, size_t(kRows) * 64);
    auto pos = dalloc<int32_t>(q, kRows);
    std::vector<int32_t> hp(kRows);
    for (int m = 0; m < kRows; ++m) hp[m] = 4096 + (m * 5 + 3) % kRows;
    upload(q, pos.get(), hp);
    auto base = [&](int s) { base_rope(q, q6, w.get() + size_t(s) * bytes, x.get(), a.get(), ac.get(), kRows,
                                       4096, 1, pos.get()); };
    auto fused = [&](int s) { new_rope(q, q6, w.get() + size_t(s) * bytes, x.get(), b.get(), bc.get(), kRows,
                                       4096, 1, pos.get()); };
    const char* name = q6 ? "wqb_rope_q6k_xmx_m16" : "wqb_rope_q8p_m16";
    const PairTime t = abba_pair(q, name, slots, base, fused);
    base(0);
    fused(0);
    exact(download(q, a.get(), size_t(kRows) * kQDim), download(q, b.get(), size_t(kRows) * kQDim), "ABBA RoPE output");
    std::printf("DENSE_ABBA kernel=%s M=16 slots=%d weight_MiB=%.3f baseline_us=%.3f m16_us=%.3f speedup=%.4fx\n",
                name, slots, double(slots * bytes) / double(1ull << 20), t.a, t.b, t.a / t.b);
    std::fflush(stdout);
}

void dense_shexp(sycl::queue& q) {
    const size_t bytes = bal::detail::q8p_plane_bytes(kFf, kEmbd);
    const int slots = cold_slots(2 * bytes);
    auto wg = dalloc<uint8_t>(q, size_t(slots) * bytes), wu = dalloc<uint8_t>(q, size_t(slots) * bytes);
    for (int s = 0; s < slots; ++s) {
        fill_q8p(q, wg.get() + size_t(s) * bytes, 1, kFf, kEmbd, 0x4000u + s);
        fill_q8p(q, wu.get() + size_t(s) * bytes, 1, kFf, kEmbd, 0x4040u + s);
    }
    auto x = dalloc<float>(q, size_t(kRows) * kEmbd);
    upload(q, x.get(), rand_floats(size_t(kRows) * kEmbd, 0x4080u));
    auto a = dalloc<hf>(q, size_t(kRows) * kFf), b = dalloc<hf>(q, size_t(kRows) * kFf);
    auto base = [&](int s) { base_shexp(q, wg.get() + size_t(s) * bytes, wu.get() + size_t(s) * bytes, x.get(), a.get(), kRows); };
    auto fused = [&](int s) { new_shexp(q, wg.get() + size_t(s) * bytes, wu.get() + size_t(s) * bytes, x.get(), b.get(), kRows); };
    const PairTime t = abba_pair(q, "dual_shexp_swiglu_m16_hf", slots, base, fused);
    base(0);
    fused(0);
    const Halves ah = download(q, reinterpret_cast<uint16_t*>(a.get()), size_t(kRows) * kFf);
    const Halves bh = download(q, reinterpret_cast<uint16_t*>(b.get()), size_t(kRows) * kFf);
    auto ordered = [](uint16_t h) { return (h & 0x8000u) ? -int(h & 0x7FFFu) : int(h); };
    for (size_t i = 0; i < ah.size(); ++i) require(std::abs(ordered(ah[i]) - ordered(bh[i])) == 0, "ABBA shexp ULP");
    std::printf("DENSE_ABBA kernel=dual_shexp_swiglu_m16_hf M=16 slots=%d weight_MiB=%.3f baseline_us=%.3f "
                "m16_us=%.3f speedup=%.4fx\n", slots, double(2 * slots * bytes) / double(1ull << 20),
                t.a, t.b, t.a / t.b);
    std::fflush(stdout);
}

// ---------------------------------------------------------------------------------------------------------------------
// FP32 matmul crossover: exact ESIMD vs BF16x2 DPAS V1 vs SLM V2, with actual dispatch eligibility reported.
// ---------------------------------------------------------------------------------------------------------------------
struct Shape { const char* name; int N, K; };
constexpr std::array kShapes{
    Shape{"router", 384, 5120}, Shape{"comp_kv_gate", 512, 5120}, Shape{"idx_q_b", 4096, 1280},
    Shape{"idx_proj", 32, 5120}, Shape{"idx_k", 128, 512}
};
enum class Arm { exact, dpas, slm };
const char* arm_name(Arm a) { return a == Arm::exact ? "esimd_exact" : a == Arm::dpas ? "dpas_balanced" : "dpas_slm_balanced"; }
void launch_f32(sycl::queue& q, Arm arm, const float* W, const float* X, float* Y, int M, int N, int K) {
    attn::matmul_f32_f32acc(q, W, X, Y, M, N, K, nullptr, true, true,
                            arm != Arm::exact, arm == Arm::slm);
}

void crossover_shape(sycl::queue& q, Shape shape) {
    const size_t wn = size_t(shape.N) * shape.K, bytes = wn * sizeof(float);
    const int slots = cold_slots(bytes);
    auto w = dalloc<float>(q, size_t(slots) * wn);
    for (int s = 0; s < slots; ++s) fill_floats(q, w.get() + size_t(s) * wn, wn, 0x5000u + s + shape.N);
    auto x = dalloc<float>(q, size_t(32) * shape.K);
    fill_floats(q, x.get(), size_t(32) * shape.K, 0x5100u + shape.N);
    auto y = dalloc<float>(q, size_t(32) * shape.N);
    for (int M : {8, 12, 16, 24, 32}) {
        auto exact = [&](int s) { launch_f32(q, Arm::exact, w.get() + size_t(s) * wn, x.get(), y.get(), M, shape.N, shape.K); };
        auto dpas = [&](int s) { launch_f32(q, Arm::dpas, w.get() + size_t(s) * wn, x.get(), y.get(), M, shape.N, shape.K); };
        auto slm = [&](int s) { launch_f32(q, Arm::slm, w.get() + size_t(s) * wn, x.get(), y.get(), M, shape.N, shape.K); };
        const auto selected = [&](Arm arm) {
            return attn::detail::validate_matmul_f32(w.get(), x.get(), y.get(), M, shape.N, shape.K, nullptr,
                                                      true, true, arm != Arm::exact, arm == Arm::slm);
        };
        require(selected(Arm::exact) == attn::detail::F32Path::esimd, "exact FP32 path changed");
        using Path = attn::detail::F32Path;
        const bool d_ok = M >= 16 && shape.N >= 1024, s_ok = d_ok && M >= 32;
        const auto expected = d_ok ? Path::dpas_balanced : Path::esimd;
        require(selected(Arm::dpas) == expected, "DPAS V1 path changed");
        require(selected(Arm::slm) == (s_ok ? Path::dpas_slm_balanced : expected), "DPAS V2 path changed");
        double te = 0.0;
        for (int r = 0; r < 2; ++r) te += sample_us(q, slots, exact) * 0.5;
        double td = std::numeric_limits<double>::quiet_NaN(), ts = std::numeric_limits<double>::quiet_NaN();
        double sd = std::numeric_limits<double>::quiet_NaN(), ss = std::numeric_limits<double>::quiet_NaN();
        if (d_ok) {
            const PairTime t = abba_pair(q, (std::string("f32_") + shape.name + "_M" + std::to_string(M) + "_exact_v1").c_str(),
                                         slots, exact, dpas);
            te = t.a;
            td = t.b;
            sd = t.a / t.b;
        }
        if (s_ok) {
            const PairTime t = abba_pair(q, (std::string("f32_") + shape.name + "_M" + std::to_string(M) + "_v1_v2").c_str(),
                                         slots, dpas, slm);
            td = t.a;
            ts = t.b;
            ss = t.a / t.b;
        }
        auto print_num = [](double v) {
            if (std::isnan(v)) std::printf("NA");
            else std::printf("%.3f", v);
        };
        std::printf("F32_CROSSOVER shape=%s M=%d N=%d K=%d slots=%d weight_MiB=%.3f exact_us=", shape.name, M,
                    shape.N, shape.K, slots, double(slots * bytes) / double(1ull << 20));
        print_num(te);
        std::printf(" dpas_us=");
        print_num(td);
        std::printf(" slm_us=");
        print_num(ts);
        std::printf(" exact_over_dpjas=");
        print_num(sd);
        std::printf(" dpas_over_slm=");
        print_num(ss);
        std::printf(" eligibility=%s\n", d_ok ? (s_ok ? "exact+v1+v2" : "exact+v1") : "exact_only");
        std::fflush(stdout);
    }
}

void run_parity(sycl::queue& q) {
    parity_woa(q, false);
    parity_woa(q, true);
    parity_gemm(q, false, "gemm_m16_nt2_q8p_wo_b", kEmbd, kOCat, 0x1100u);
    parity_gemm(q, false, "gemm_m16_nt2_q8p_sh_down", kEmbd, kFf, 0x1110u);
    parity_gemm(q, true, "gemm_m16_nt1_q6k_wo_b", kEmbd, kOCat, 0x1120u);
    parity_gemm(q, true, "gemm_m16_nt1_q6k_sh_down", kEmbd, kFf, 0x1130u);
    parity_qkv(q, false);
    parity_qkv(q, true);
    parity_rope(q, false);
    parity_rope(q, true);
    parity_shexp(q);
    std::printf("M16_PARITY_PASS cases=%zu exact_comparisons=%zu compared_values=%zu swiglu_max_fp16_ulp=%d "
                "swiglu_mismatch=%zu/%zu failures=0\n", totals.cases, totals.exact, totals.values,
                totals.swiglu_max_ulp, totals.swiglu_mismatch, totals.swiglu_values);
    std::fflush(stdout);
}
void run_dense(sycl::queue& q) {
    dense_woa(q, false);
    dense_woa(q, true);
    dense_gemm(q, false, "gemm_m16_nt2_q8p_wo_b", kEmbd, kOCat, 0x6000u);
    dense_gemm(q, true, "gemm_m16_nt1_q6k_wo_b", kEmbd, kOCat, 0x6100u);
    dense_qkv(q, false);
    dense_qkv(q, true);
    dense_rope(q, false);
    dense_rope(q, true);
    dense_shexp(q);
    dense_woa_half(q, false);
    dense_woa_half(q, true);
    dense_gemm(q, false, "gemm_m16_nt2_q8p_wo_b_half", kEmbd, kOCat, 0x6000u, true);
    dense_gemm(q, true, "gemm_m16_nt1_q6k_wo_b_half", kEmbd, kOCat, 0x6100u, true);
    dense_gemm(q, false, "gemm_m16_nt2_q8p_sh_down_half", kEmbd, kFf, 0x6200u, true);
    std::printf("M16_DENSE_ABBA_PASS failures=0\n");
    std::fflush(stdout);
}
void run_crossover(sycl::queue& q) {
    for (Shape s : kShapes) crossover_shape(q, s);
    std::printf("M16_F32_CROSSOVER_PASS failures=0\n");
    std::fflush(stdout);
}

void gpu_main(bool parity, bool dense, bool crossover) {
    const sycl::device dev{sycl::gpu_selector_v};
    const std::string pci = dev.get_info<sycl::ext::intel::info::device::pci_address>();
    require(dev.get_backend() == sycl::backend::ext_oneapi_level_zero && pci == "0000:a3:00.0" &&
            dev.get_info<sycl::info::device::name>().find("B70") != std::string::npos,
            "expected Card 4 B70 (PCI 0000:a3:00.0); set ZE_AFFINITY_MASK=4");
    const size_t free_bytes = dev.get_info<sycl::ext::intel::info::device::free_memory>();
    require(free_bytes >= (4ull << 30), "less than 4 GiB free on Card 4");
    sycl::queue q(dev, sycl::property::queue::in_order{});
    require(q.is_in_order(), "in-order queue required");
    std::printf("W25E_DEVICE pci=%s name=%s free_GiB=%.2f\n", pci.c_str(),
                dev.get_info<sycl::info::device::name>().c_str(), double(free_bytes) / double(1ull << 30));
    if (parity) run_parity(q);
    if (dense) run_dense(q);
    if (crossover) run_crossover(q);
    q.wait_and_throw();
    std::printf("W25E_M16_GPU_PASS failures=0\n");
}
} // namespace

int main(int argc, char** argv) try {
    bool parity = argc == 1, dense = argc == 1, crossover = argc == 1;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--parity")) parity = true;
        else if (!std::strcmp(argv[i], "--dense")) dense = true;
        else if (!std::strcmp(argv[i], "--crossover")) crossover = true;
        else throw std::runtime_error("usage: test_w25e_dsv41_m16_dense_gpu [--parity] [--dense] [--crossover]");
    }
    gpu_main(parity, dense, crossover);
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL %s\n", e.what());
    return 1;
}
#endif // B70_SHARED_HOST_ONLY
