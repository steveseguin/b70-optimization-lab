// Wave-21U Track A: physical Card-4 gate for the Balanced Unsloth DSV41 decode additions
// (deepseek41_unsloth_bal_decode.hpp 5..7) and the Q8_0_P FP16 prefill kernels (deepseek41_q8p_prefill_fast.hpp).
//
// Baselines are the shipped kernels as the Balanced graph launches them:
//   decode XMX-Q6_K  launch_dense_dpas_m8 -> EsimdDenseQ6KDpasKernel<RC, select_cfg(Q6_K, N, K, M)>
//   decode Q8_0_P    launch_q8p_dpas_m8 -> launch_q8p_dpas_slice<RC, 1, select_wg_k(N, K), false>
//   RoPE             dsv41_attn::rope_last64_inplace_f32(q, Y, pos0, nullptr, M, 64, 512, ratio, true)
//   prefill Q8_0_P   dsv41_fast::launch_dsv41_q8p_fp16_prepacked -> EsimdXmxQ8PFp16Kernel<MT, NSG, false> (MT 2 /
//                    NSG 4 for N < 1024, else MT 4 / NSG 8), then dsv41_fast::SwiGluClampF16Kernel for the shexp.
// The prefill baseline kernels are compiled from their shipped source: the .py extracts EsimdXmxQ8PFp16Kernel
// (xe2_gemv.hpp) and SwiGluClampF16Kernel (deepseek41_prefill_fast.hpp) verbatim into w21u_shipped.hpp, so this TU
// stays free of xe2_gemv.hpp and the graph headers.
//
// --gpu       guards, parity, ABBA
// --gpu-abba  ABBA only (second fresh process)
#include "deepseek41_q8p_prefill_fast.hpp"
#include "w21u_shipped.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
namespace bal = b70::dsv41_unsloth_bal;
namespace pf = b70::dsv41_q8p_pf;
namespace q8 = b70::q8p_dpas;
namespace dk = b70::dense_kquant_iq4xs_dpas;
namespace attn = b70::dsv41_attn;
using Floats = std::vector<float>;
using Halves = std::vector<uint16_t>;
using Props = bal::detail::Props;
using b70::GGML_Q5_K;
using b70::GGML_Q6_K;
using b70::GGML_Q8_0_P;

constexpr int kRows = 8;
constexpr float kLimit = 10.0f;
constexpr int kQ8Layers = 27, kQ6Layers = 13;
constexpr std::array kDecodeAbbaRows{1, 4, 6, 8};
constexpr std::array kPrefillAbbaRows{256, 512};
constexpr std::array kRatios{0, 1, 2};
constexpr std::array kPos0{0, 127, 4096, 65500};

void require(bool ok, const std::string& what) {
    if (!ok) throw std::runtime_error(what);
}
uint16_t f2h(float f) { return std::bit_cast<uint16_t>(static_cast<_Float16>(f)); }
float h2f(uint16_t h) { return float(std::bit_cast<_Float16>(h)); }

struct Free {
    sycl::queue* q;
    void operator()(void* p) const {
        if (p) sycl::free(p, *q);
    }
};
template <class T>
using DPtr = std::unique_ptr<T, Free>;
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
        *reinterpret_cast<sycl::half*>(base + s * stride + offset + 2 * j) = sycl::half(lo + (hi - lo) * u);
    }
};
inline sycl::nd_range<1> flat(size_t n) { return {(n + 255) / 256 * 256, 256}; }
void fill_q8p(sycl::queue& q, uint8_t* w, int N, int K, uint32_t seed) {
    const size_t plane = pf::q8p_bytes(N, K), words = plane / 4, per = size_t(N) * size_t(K / 32);
    q.parallel_for(flat(words), FillWords{{}, reinterpret_cast<uint32_t*>(w), words, seed});
    q.parallel_for(flat(per), FillHalves{{}, w, plane, size_t(N) * size_t(K), per, 1u, 1.0f / 1024.0f,
                                         1.0f / 256.0f, seed ^ 0x5bd1e995u});
}
void fill_q6k_xmx(sycl::queue& q, uint8_t* w, int N, int K, uint32_t seed) {
    const size_t bytes = bal::detail::q6k_plane_bytes(N, K), tiles = bytes / bal::detail::kQ6KTileBytes;
    q.parallel_for(flat(bytes / 4), FillWords{{}, reinterpret_cast<uint32_t*>(w), bytes / 4, seed});
    q.parallel_for(flat(tiles * 16), FillHalves{{}, w, bal::detail::kQ6KTileBytes, 3328u, 16u, tiles,
                                                1.0f / 16384.0f, 1.0f / 4096.0f, seed ^ 0x5bd1e995u});
}
Floats rand_floats(size_t n, std::mt19937& rng) {
    Floats x(n);
    std::uniform_real_distribution<float> d(-1.0f, 1.0f);
    for (auto& v : x) v = d(rng);
    return x;
}
Halves rand_halves(size_t n, std::mt19937& rng) {
    Halves x(n);
    std::uniform_real_distribution<float> d(-1.0f, 1.0f);
    for (auto& v : x) v = f2h(d(rng));
    return x;
}

// ---------------------------------------------------------------------------------------------------------------------
// Baselines
// ---------------------------------------------------------------------------------------------------------------------
void base_q8p(sycl::queue& q, const uint8_t* W, const float* X, float* Y, int N, int K, int M) {
    require(q8::can_launch_q8p_dpas_m8(q, GGML_Q8_0_P, W, X, Y, N, K, M) && q8::select_wg_k(N, K) == 20,
            "baseline Q8_0_P guard / split");
    const auto* s = reinterpret_cast<const uint32_t*>(W + size_t(N) * size_t(K));
    const sycl::event ev = M <= 4 ? q8::launch_q8p_dpas_slice<4, 1, 20, false>(q, W, s, X, Y, N, K, M, nullptr, false)
                                  : q8::launch_q8p_dpas_slice<8, 1, 20, false>(q, W, s, X, Y, N, K, M, nullptr, false);
    ::b70::prof_emit(ev);
}
template <int RC, int NT, int WN, int WK>
void q6_slice(sycl::queue& q, const uint8_t* W, const float* X, float* Y, int N, int K, int M) {
    const size_t g_n = (size_t(N / 16) + NT * WN - 1) / size_t(NT * WN);
    const sycl::nd_range<2> rng(sycl::range<2>(g_n * WN, size_t(WK)), sycl::range<2>(size_t(WN), size_t(WK)));
    ::b70::prof_emit(q.parallel_for(rng, dk::EsimdDenseQ6KDpasKernel<RC, NT, WN, WK>{W, X, Y, nullptr, N, K, M, false}));
}
void base_q6k(sycl::queue& q, const uint8_t* W, const float* X, float* Y, int N, int K, int M) {
    require(dk::is_dense_dpas_eligible(GGML_Q6_K, W, N, K), "baseline Q6_K guard");
    const auto c = dk::select_cfg(GGML_Q6_K, N, K, M);
    auto run = [&]<int NT, int WN, int WK>() {
        if (M <= 4) q6_slice<4, NT, WN, WK>(q, W, X, Y, N, K, M);
        else q6_slice<8, NT, WN, WK>(q, W, X, Y, N, K, M);
    };
    if (c.n_tiles == 2 && c.wg_n == 1 && c.wg_k == 4) run.template operator()<2, 1, 4>();
    else if (c.n_tiles == 1 && c.wg_n == 8 && c.wg_k == 2) run.template operator()<1, 8, 2>();
    else throw std::runtime_error("baseline Q6_K config not instantiated");
}
// dsv41_fast::launch_dsv41_q8p_fp16_prepacked geometry (the .py checks the shipped source for it).
void base_pf(sycl::queue& q, const uint8_t* W, const sycl::half* P, float* Y, int N, int K, int M) {
    auto launch = [&]<int MT, int NSG>(int Mpad) {
        const size_t gm = size_t(Mpad / (MT * 8)), gn = size_t((N + NSG * 16 - 1) / (NSG * 16));
        ::b70::prof_emit(q.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(gn * NSG, gm), sycl::range<2>(size_t(NSG), 1u)),
            b70::EsimdXmxQ8PFp16Kernel<MT, NSG, false>{W, P, Y, nullptr, N, K, M, 1, false}));
    };
    if (N < 1024) launch.template operator()<2, 4>(((M + 15) / 16) * 16);
    else launch.template operator()<4, 8>(((M + 31) / 32) * 32);
}
void base_swiglu_f16(sycl::queue& q, const float* g, const float* u, sycl::half* dst, size_t n) {
    ::b70::prof_emit(q.parallel_for(sycl::nd_range<1>(((n + 255) / 256) * 256, 256),
                                    b70::dsv41_fast::SwiGluClampF16Kernel{g, u, dst, n, kLimit}));
}
void base_rope(sycl::queue& q, float* Y, int pos0, int M, int ratio) {
    attn::rope_last64_inplace_f32(q, Y, pos0, nullptr, M, 64, 512, ratio, true);
}

// ---------------------------------------------------------------------------------------------------------------------
// Checks
// ---------------------------------------------------------------------------------------------------------------------
struct Totals {
    size_t cases = 0, exact = 0, deterministic = 0, guards = 0, swiglu_mismatch = 0, swiglu_values = 0;
    int swiglu_max_ulp = 0;
    double rope_max_rel_fp64 = 0.0, swiglu_max_rel = 0.0;
} totals;

template <class T>
bool same(const std::vector<T>& a, const std::vector<T>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0;
}
template <class T>
void exact(const std::vector<T>& a, const std::vector<T>& b, const std::string& what) {
    if (same(a, b)) return;
    size_t bad = 0;
    for (size_t i = 0; i < a.size(); ++i) bad += std::memcmp(&a[i], &b[i], sizeof(T)) != 0;
    throw std::runtime_error(what + ": 0-ULP mismatch in " + std::to_string(bad) + " values");
}
void finite(const Floats& v, const std::string& what) {
    for (float x : v) require(std::isfinite(x), what + ": nonfinite output");
}
void report(const char* family, int M, int ratio, int pos0, bool is_exact, double extra = 0.0) {
    ++totals.cases;
    totals.exact += is_exact;
    ++totals.deterministic;
    std::printf("PARITY family=%s M=%d ratio=%d pos0=%d exact_vs_base=%d deterministic=1 metric=%.3e failures=0\n",
                family, M, ratio, pos0, int(is_exact), extra);
    std::fflush(stdout);
}

// RoPE vs FP64: pre-RoPE projection pre (the baseline before rope), rotated on the host with double cos / sin of the
// same float angle; error relative to the pair norm.
double rope_vs_fp64(const Floats& pre, const Floats& got, int M, int N, int pos0, int ratio) {
    const auto rope = attn::detail::resolve_rope(ratio);
    double worst = 0.0;
    for (int m = 0; m < M; ++m)
        for (int p = 0; p < bal::kRopePairs; ++p) {
            const double th = rope.angle(pos0 + m, p);
            const double c = std::cos(th) * rope.magnitude, s = std::sin(th) * rope.magnitude;
            for (int h = 0; h < N / bal::kHeadDim; ++h) {
                const size_t i = size_t(m) * N + size_t(h) * bal::kHeadDim + (bal::kHeadDim - bal::kRopeDim) + 2 * p;
                const double x = pre[i], y = pre[i + 1];
                const double nx = x * c - y * s, ny = x * s + y * c;
                const double norm = std::max(std::hypot(x, y), 1e-6);
                worst = std::max({worst, std::fabs(got[i] - nx) / norm, std::fabs(got[i + 1] - ny) / norm});
            }
        }
    totals.rope_max_rel_fp64 = std::max(totals.rope_max_rel_fp64, worst);
    require(worst <= 5e-4, "RoPE vs FP64 above 5e-4 of the pair norm");
    return worst;
}

// ---------------------------------------------------------------------------------------------------------------------
// Parity: decode
// ---------------------------------------------------------------------------------------------------------------------
void parity_dual_qkv_q6k(sycl::queue& q, std::mt19937& rng) {
    const int N0 = bal::kQLora, N1 = bal::kKvDim, K = bal::kEmbd;
    auto w0 = dalloc<uint8_t>(q, bal::detail::q6k_plane_bytes(N0, K));
    auto w1 = dalloc<uint8_t>(q, bal::detail::q6k_plane_bytes(N1, K));
    fill_q6k_xmx(q, w0.get(), N0, K, 0x61u);
    fill_q6k_xmx(q, w1.get(), N1, K, 0x62u);
    auto x = dalloc<float>(q, size_t(kRows) * K);
    upload(q, x.get(), rand_floats(size_t(kRows) * K, rng));
    auto b0 = dalloc<float>(q, size_t(kRows) * N0), b1 = dalloc<float>(q, size_t(kRows) * N1);
    auto f0 = dalloc<float>(q, size_t(kRows) * N0), f1 = dalloc<float>(q, size_t(kRows) * N1);
    Floats row0a, row0b;
    for (int M = 1; M <= kRows; ++M) {
        base_q6k(q, w0.get(), x.get(), b0.get(), N0, K, M);
        base_q6k(q, w1.get(), x.get(), b1.get(), N1, K, M);
        const Floats ba = download(q, b0.get(), size_t(M) * N0), bb = download(q, b1.get(), size_t(M) * N1);
        Floats fa, fb;
        for (int rep = 0; rep < 2; ++rep) {
            q.memset(f0.get(), 0xFF, size_t(kRows) * N0 * 4);
            q.memset(f1.get(), 0xFF, size_t(kRows) * N1 * 4);
            require(bal::try_launch_q6k_xmx_dual_qkv(q, GGML_Q6_K, GGML_Q6_K, w0.get(), w1.get(), x.get(), f0.get(),
                                                     f1.get(), M), "q6k dual QKV launch declined");
            const Floats ra = download(q, f0.get(), size_t(kRows) * N0), rb = download(q, f1.get(), size_t(kRows) * N1);
            for (size_t i = size_t(M) * N0; i < ra.size(); ++i)
                require(std::bit_cast<uint32_t>(ra[i]) == UINT32_MAX, "q6k dual QKV qa write past row M");
            for (size_t i = size_t(M) * N1; i < rb.size(); ++i)
                require(std::bit_cast<uint32_t>(rb[i]) == UINT32_MAX, "q6k dual QKV kv write past row M");
            Floats ta(ra.begin(), ra.begin() + size_t(M) * N0), tb(rb.begin(), rb.begin() + size_t(M) * N1);
            if (rep) {
                exact(fa, ta, "q6k dual QKV determinism qa");
                exact(fb, tb, "q6k dual QKV determinism kv");
            } else {
                fa = std::move(ta);
                fb = std::move(tb);
            }
        }
        finite(fa, "q6k dual QKV");
        exact(ba, fa, "q6k dual QKV qa vs launch_dense_dpas_m8");
        exact(bb, fb, "q6k dual QKV kv vs launch_dense_dpas_m8");
        if (M == 1) {
            row0a = fa;
            row0b = fb;
        }
        exact(row0a, Floats(fa.begin(), fa.begin() + N0), "q6k dual QKV row 0 invariance");
        exact(row0b, Floats(fb.begin(), fb.begin() + N1), "q6k dual QKV row 0 invariance");
        report("dual_qkv_q6k_xmx", M, -1, -1, true);
    }
}

template <bool Q6>
void parity_wqb_rope_decode(sycl::queue& q, std::mt19937& rng) {
    const char* family = Q6 ? "wqb_rope_q6k_xmx" : "wqb_rope_q8p";
    const int N = bal::kQDim, K = bal::kQLora;
    const size_t wb = Q6 ? bal::detail::q6k_plane_bytes(N, K) : pf::q8p_bytes(N, K);
    auto w = dalloc<uint8_t>(q, wb);
    if (Q6) fill_q6k_xmx(q, w.get(), N, K, 0x71u);
    else fill_q8p(q, w.get(), N, K, 0x72u);
    auto x = dalloc<float>(q, size_t(kRows) * K);
    upload(q, x.get(), rand_floats(size_t(kRows) * K, rng));
    auto yb = dalloc<float>(q, size_t(kRows) * N), yf = dalloc<float>(q, size_t(kRows) * N);
    auto cs = dalloc<float>(q, bal::rope_cs_floats(kRows));
    auto proj = [&](float* y, int M) {
        if (Q6) base_q6k(q, w.get(), x.get(), y, N, K, M);
        else base_q8p(q, w.get(), x.get(), y, N, K, M);
    };
    auto fused = [&](float* y, int M, int pos0, int ratio) {
        const bool ok = Q6 ? bal::try_launch_q6k_xmx_wqb_rope(q, GGML_Q6_K, w.get(), x.get(), y, cs.get(), M, pos0, ratio)
                           : bal::try_launch_q8p_wqb_rope(q, GGML_Q8_0_P, w.get(), x.get(), y, cs.get(), M, pos0, ratio);
        require(ok, std::string(family) + ": fused launch declined");
    };
    for (int M = 1; M <= kRows; ++M) {
        proj(yb.get(), M);
        const Floats pre = download(q, yb.get(), size_t(M) * N);
        for (int ratio : kRatios)
            for (int pos0 : kPos0) {
                proj(yb.get(), M);
                base_rope(q, yb.get(), pos0, M, ratio);
                const Floats b = download(q, yb.get(), size_t(M) * N);
                fused(yf.get(), M, pos0, ratio);
                const Floats f = download(q, yf.get(), size_t(M) * N);
                fused(yf.get(), M, pos0, ratio);
                exact(f, download(q, yf.get(), size_t(M) * N), std::string(family) + " determinism");
                finite(f, family);
                exact(b, f, std::string(family) + " vs projection + rope_last64_inplace_f32");
                // Non-RoPE columns must be the plain projection; RoPE columns must differ from it unless pos0 = 0.
                size_t moved = 0;
                for (int m = 0; m < M; ++m)
                    for (int c = 0; c < N; ++c) {
                        const size_t i = size_t(m) * N + c;
                        if (c % bal::kHeadDim < bal::kHeadDim - bal::kRopeDim)
                            require(std::bit_cast<uint32_t>(f[i]) == std::bit_cast<uint32_t>(pre[i]),
                                    std::string(family) + ": non-RoPE column changed");
                        else moved += f[i] != pre[i];
                    }
                require(pos0 + M - 1 == 0 || moved > 0, std::string(family) + ": RoPE not applied");
                report(family, M, ratio, pos0, true, rope_vs_fp64(pre, f, M, N, pos0, ratio));
            }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Parity: prefill
// ---------------------------------------------------------------------------------------------------------------------
constexpr std::array kPrefillParityRows{17, 63, 256, 512};

void parity_pf_dual_qkv(sycl::queue& q, std::mt19937& rng) {
    const int N0 = pf::kQLora, N1 = pf::kKvDim, K = pf::kEmbd, Mmax = 512;
    auto w0 = dalloc<uint8_t>(q, pf::q8p_bytes(N0, K)), w1 = dalloc<uint8_t>(q, pf::q8p_bytes(N1, K));
    fill_q8p(q, w0.get(), N0, K, 0x81u);
    fill_q8p(q, w1.get(), N1, K, 0x82u);
    auto p = dalloc<sycl::half>(q, size_t(Mmax) * K);
    upload(q, reinterpret_cast<uint16_t*>(p.get()), rand_halves(size_t(Mmax) * K, rng));
    auto b0 = dalloc<float>(q, size_t(Mmax) * N0), b1 = dalloc<float>(q, size_t(Mmax) * N1);
    auto f0 = dalloc<float>(q, size_t(Mmax) * N0), f1 = dalloc<float>(q, size_t(Mmax) * N1);
    for (int M : kPrefillParityRows) {
        base_pf(q, w0.get(), p.get(), b0.get(), N0, K, M);
        base_pf(q, w1.get(), p.get(), b1.get(), N1, K, M);
        const Floats ba = download(q, b0.get(), size_t(M) * N0), bb = download(q, b1.get(), size_t(M) * N1);
        Floats fa, fb;
        for (int rep = 0; rep < 2; ++rep) {
            q.memset(f0.get(), 0xFF, size_t(Mmax) * N0 * 4);
            q.memset(f1.get(), 0xFF, size_t(Mmax) * N1 * 4);
            require(pf::try_launch_q8p_fp16_dual_qkv(q, w0.get(), w1.get(), p.get(), f0.get(), f1.get(), M),
                    "prefill dual QKV declined");
            const Floats ra = download(q, f0.get(), size_t(Mmax) * N0), rb = download(q, f1.get(), size_t(Mmax) * N1);
            for (size_t i = size_t(M) * N0; i < ra.size(); ++i)
                require(std::bit_cast<uint32_t>(ra[i]) == UINT32_MAX, "prefill dual QKV qa write past row M");
            for (size_t i = size_t(M) * N1; i < rb.size(); ++i)
                require(std::bit_cast<uint32_t>(rb[i]) == UINT32_MAX, "prefill dual QKV kv write past row M");
            Floats ta(ra.begin(), ra.begin() + size_t(M) * N0), tb(rb.begin(), rb.begin() + size_t(M) * N1);
            if (rep) {
                exact(fa, ta, "prefill dual QKV determinism");
                exact(fb, tb, "prefill dual QKV determinism");
            } else {
                fa = std::move(ta);
                fb = std::move(tb);
            }
        }
        finite(fa, "prefill dual QKV");
        exact(ba, fa, "prefill dual QKV qa vs launch_dsv41_q8p_fp16_prepacked");
        exact(bb, fb, "prefill dual QKV kv vs launch_dsv41_q8p_fp16_prepacked");
        report("pf_dual_qkv_q8p", M, -1, -1, true);
    }
}

void parity_pf_shexp(sycl::queue& q, std::mt19937& rng) {
    const int FF = pf::kFf, K = pf::kEmbd, Mmax = 512;
    auto wg = dalloc<uint8_t>(q, pf::q8p_bytes(FF, K)), wu = dalloc<uint8_t>(q, pf::q8p_bytes(FF, K));
    fill_q8p(q, wg.get(), FF, K, 0x91u);
    fill_q8p(q, wu.get(), FF, K, 0x92u);
    auto p = dalloc<sycl::half>(q, size_t(Mmax) * K);
    upload(q, reinterpret_cast<uint16_t*>(p.get()), rand_halves(size_t(Mmax) * K, rng));
    auto g = dalloc<float>(q, size_t(Mmax) * FF), u = dalloc<float>(q, size_t(Mmax) * FF);
    auto ab = dalloc<sycl::half>(q, size_t(Mmax) * FF), af = dalloc<sycl::half>(q, size_t(Mmax) * FF);
    for (int M : kPrefillParityRows) {
        const size_t n = size_t(M) * FF;
        base_pf(q, wg.get(), p.get(), g.get(), FF, K, M);
        base_pf(q, wu.get(), p.get(), u.get(), FF, K, M);
        base_swiglu_f16(q, g.get(), u.get(), ab.get(), n);
        const Halves b = download(q, reinterpret_cast<const uint16_t*>(ab.get()), n);
        const Floats gh = download(q, g.get(), n), uh = download(q, u.get(), n);
        Halves f;
        for (int rep = 0; rep < 2; ++rep) {
            q.memset(af.get(), 0xFF, size_t(Mmax) * FF * 2);
            require(pf::try_launch_q8p_fp16_dual_shexp_swiglu_f16(q, wg.get(), wu.get(), p.get(), af.get(), kLimit, M),
                    "prefill dual shexp declined");
            const Halves r = download(q, reinterpret_cast<const uint16_t*>(af.get()), size_t(Mmax) * FF);
            for (size_t i = n; i < r.size(); ++i) require(r[i] == 0xFFFFu, "prefill dual shexp write past row M");
            Halves t(r.begin(), r.begin() + n);
            if (rep) exact(f, t, "prefill dual shexp determinism");
            else f = std::move(t);
        }
        size_t mismatch = 0;
        int max_ulp = 0;
        double rel = 0.0, fp64 = 0.0;
        for (size_t i = 0; i < n; ++i) {
            const float fv = h2f(f[i]), bv = h2f(b[i]);
            require(std::isfinite(fv), "prefill dual shexp nonfinite");
            // FP16 ULP distance on the ordered integer line (same sign required past one ULP).
            auto ord = [](uint16_t h) { return (h & 0x8000u) ? -int(h & 0x7FFFu) : int(h); };
            const int d = std::abs(ord(f[i]) - ord(b[i]));
            max_ulp = std::max(max_ulp, d);
            mismatch += d != 0;
            rel = std::max(rel, std::fabs(double(fv) - double(bv)) / std::max(1.0, std::fabs(double(bv))));
            // FP64 activation of the shipped FP32 projections, before the FP16 rounding.
            const double gc = std::min(double(gh[i]), double(kLimit));
            const double uc = std::clamp(double(uh[i]), -double(kLimit), double(kLimit));
            const double want = std::clamp(gc / (1.0 + std::exp(-gc)) * uc, -65504.0, 65504.0);
            fp64 = std::max(fp64, std::fabs(double(fv) - want) / std::max(1.0, std::fabs(want)));
        }
        require(max_ulp <= 1, "prefill dual shexp more than one FP16 ULP from the shipped launches");
        require(fp64 <= 1e-3, "prefill dual shexp vs FP64 above 1e-3");
        totals.swiglu_mismatch += mismatch;
        totals.swiglu_values += n;
        totals.swiglu_max_ulp = std::max(totals.swiglu_max_ulp, max_ulp);
        totals.swiglu_max_rel = std::max(totals.swiglu_max_rel, rel);
        std::printf("SWIGLU M=%d fp16_mismatch=%zu/%zu max_fp16_ulp=%d max_rel_vs_base=%.3e max_rel_vs_fp64=%.3e\n", M,
                    mismatch, n, max_ulp, rel, fp64);
        report("pf_dual_shexp_swiglu_f16_q8p", M, -1, -1, mismatch == 0, rel);
    }
}

void parity_pf_wqb_rope(sycl::queue& q, std::mt19937& rng) {
    const int N = pf::kQDim, K = pf::kQLora, Mmax = 512;
    auto w = dalloc<uint8_t>(q, pf::q8p_bytes(N, K));
    fill_q8p(q, w.get(), N, K, 0xA1u);
    auto p = dalloc<sycl::half>(q, size_t(Mmax) * K);
    upload(q, reinterpret_cast<uint16_t*>(p.get()), rand_halves(size_t(Mmax) * K, rng));
    auto yb = dalloc<float>(q, size_t(Mmax) * N), yf = dalloc<float>(q, size_t(Mmax) * N);
    auto cs = dalloc<float>(q, bal::rope_cs_floats(Mmax));
    for (int M : kPrefillParityRows) {
        const size_t n = size_t(M) * N;
        base_pf(q, w.get(), p.get(), yb.get(), N, K, M);
        const Floats pre = download(q, yb.get(), n);
        for (int ratio : kRatios)
            for (int pos0 : kPos0) {
                if (M == 512 && pos0 != 65500) continue;   // M = 512: one position per ratio
                base_pf(q, w.get(), p.get(), yb.get(), N, K, M);
                base_rope(q, yb.get(), pos0, M, ratio);
                const Floats b = download(q, yb.get(), n);
                Floats f;
                for (int rep = 0; rep < 2; ++rep) {
                    q.memset(yf.get(), 0xFF, size_t(Mmax) * N * 4);
                    require(pf::try_launch_q8p_fp16_wqb_rope(q, w.get(), p.get(), yf.get(), cs.get(), M, pos0, ratio),
                            "prefill wq_b RoPE declined");
                    const Floats r = download(q, yf.get(), size_t(Mmax) * N);
                    for (size_t i = n; i < r.size(); ++i)
                        require(std::bit_cast<uint32_t>(r[i]) == UINT32_MAX, "prefill wq_b write past row M");
                    Floats t(r.begin(), r.begin() + n);
                    if (rep) exact(f, t, "prefill wq_b RoPE determinism");
                    else f = std::move(t);
                }
                finite(f, "prefill wq_b RoPE");
                exact(b, f, "prefill wq_b RoPE vs launch_dsv41_q8p_fp16_prepacked + rope_last64_inplace_f32");
                report("pf_wqb_rope_q8p", M, ratio, pos0, true, rope_vs_fp64(pre, f, M, N, pos0, ratio));
            }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Guards (predicates only; fake addresses are never dereferenced)
// ---------------------------------------------------------------------------------------------------------------------
void guards(sycl::queue& q, const sycl::device& dev) {
    sycl::queue ooo(dev);
    require(!ooo.is_in_order(), "default queue unexpectedly in-order");
    auto V = [](uintptr_t a) { return reinterpret_cast<void*>(a); };
    auto F = [](uintptr_t a) { return reinterpret_cast<float*>(a); };
    auto H = [](uintptr_t a) { return reinterpret_cast<sycl::half*>(a); };
    constexpr uintptr_t W = 0x100000000ull, W1 = 0x180000000ull, X = 0x200000000ull, Y = 0x300000000ull,
                        Y1 = 0x380000000ull, C = 0x3c0000000ull;
    int n = 0;
    auto expect = [&](bool got, bool want, const char* what) {
        require(got == want, std::string("guard: ") + what);
        ++n;
    };
    const uint32_t q6 = GGML_Q6_K, q8p = GGML_Q8_0_P;
    // 5. q6k dual QKV
    expect(bal::can_launch_q6k_xmx_dual_qkv(q, q6, q6, V(W), V(W1), F(X), F(Y), F(Y1), 1), true, "q6k qkv M=1");
    expect(bal::can_launch_q6k_xmx_dual_qkv(q, q6, q6, V(W), V(W1), F(X), F(Y), F(Y1), 8), true, "q6k qkv M=8");
    expect(bal::can_launch_q6k_xmx_dual_qkv(ooo, q6, q6, V(W), V(W1), F(X), F(Y), F(Y1), 1), false, "q6k qkv ooo");
    expect(bal::can_launch_q6k_xmx_dual_qkv(q, q6, GGML_Q5_K, V(W), V(W1), F(X), F(Y), F(Y1), 1), false, "q6k qkv type");
    expect(bal::can_launch_q6k_xmx_dual_qkv(q, q6, q6, V(W), V(W1), F(X), F(Y), F(Y1), 0), false, "q6k qkv M=0");
    expect(bal::can_launch_q6k_xmx_dual_qkv(q, q6, q6, V(W), V(W1), F(X), F(Y), F(Y1), 9), false, "q6k qkv M=9");
    expect(bal::can_launch_q6k_xmx_dual_qkv(q, q6, q6, V(W + 8), V(W1), F(X), F(Y), F(Y1), 1), false, "q6k qkv W align");
    expect(bal::can_launch_q6k_xmx_dual_qkv(q, q6, q6, V(W), V(W1), F(X + 16), F(Y), F(Y1), 1), false, "q6k qkv X align");
    expect(bal::can_launch_q6k_xmx_dual_qkv(q, q6, q6, V(W), V(W1), F(X), F(Y), F(Y + 1024), 2), false, "q6k qkv Y1 alias");
    expect(bal::can_launch_q6k_xmx_dual_qkv(q, q6, q6, V(W), V(W1), F(X), F(Y), F(Y1), 1, 1280, 512, 4096), false,
           "q6k qkv K=4096 split 16");
    expect(bal::try_launch_q6k_xmx_dual_qkv(q, q6, q6, V(W), V(W1), F(X), F(Y), F(Y1), 9), false, "q6k qkv try M=9");
    // 6 / 7. wq_b + RoPE
    expect(bal::can_launch_q8p_wqb_rope(q, q8p, V(W), F(X), F(Y), F(C), 1, 0, 0), true, "q8p wqb M=1");
    expect(bal::can_launch_q8p_wqb_rope(q, q8p, V(W), F(X), F(Y), F(C), 8, 65500, 2), true, "q8p wqb M=8");
    expect(bal::can_launch_q8p_wqb_rope(ooo, q8p, V(W), F(X), F(Y), F(C), 1, 0, 0), false, "q8p wqb ooo");
    expect(bal::can_launch_q8p_wqb_rope(q, q6, V(W), F(X), F(Y), F(C), 1, 0, 0), false, "q8p wqb type");
    expect(bal::can_launch_q8p_wqb_rope(q, q8p, V(W), F(X), F(Y), F(C), 1, 0, 3), false, "q8p wqb ratio 3");
    expect(bal::can_launch_q8p_wqb_rope(q, q8p, V(W), F(X), F(Y), F(C), 1, -1, 0), false, "q8p wqb pos0 -1");
    expect(bal::can_launch_q8p_wqb_rope(q, q8p, V(W), F(X), F(Y), F(C), 2, INT32_MAX - 1, 0), false, "q8p wqb pos0 end");
    expect(bal::can_launch_q8p_wqb_rope(q, q8p, V(W), F(X), F(Y), F(C + 32), 1, 0, 0), false, "q8p wqb cs align");
    expect(bal::can_launch_q8p_wqb_rope(q, q8p, V(W), F(X), F(Y), F(Y + 64), 1, 0, 0), false, "q8p wqb cs aliases Y");
    expect(bal::can_launch_q8p_wqb_rope(q, q8p, V(W), F(X), F(Y), F(C), 1, 0, 0, 32768 - 256), false, "q8p wqb N%512");
    expect(bal::can_launch_q8p_wqb_rope(q, q8p, V(W), F(X), F(Y), F(C), 9, 0, 0), false, "q8p wqb M=9");
    expect(bal::can_launch_q6k_xmx_wqb_rope(q, q6, V(W), F(X), F(Y), F(C), 1, 0, 0), true, "q6k wqb M=1");
    expect(bal::can_launch_q6k_xmx_wqb_rope(q, q6, V(W), F(X), F(Y), F(C), 8, 4096, 1), true, "q6k wqb M=8");
    expect(bal::can_launch_q6k_xmx_wqb_rope(ooo, q6, V(W), F(X), F(Y), F(C), 1, 0, 0), false, "q6k wqb ooo");
    expect(bal::can_launch_q6k_xmx_wqb_rope(q, q8p, V(W), F(X), F(Y), F(C), 1, 0, 0), false, "q6k wqb type");
    expect(bal::can_launch_q6k_xmx_wqb_rope(q, q6, V(W + 8), F(X), F(Y), F(C), 1, 0, 0), false, "q6k wqb W align");
    expect(bal::can_launch_q6k_xmx_wqb_rope(q, q6, V(W), F(X), F(Y), F(C), 1, 0, -1), false, "q6k wqb ratio -1");
    expect(bal::try_launch_q6k_xmx_wqb_rope(q, q6, V(W), F(X), F(Y), F(C), 0, 0, 0), false, "q6k wqb try M=0");
    // prefill
    expect(pf::can_launch_q8p_fp16_dual_qkv(q, V(W), V(W1), V(X), F(Y), F(Y1), 17), true, "pf qkv M=17");
    expect(pf::can_launch_q8p_fp16_dual_qkv(q, V(W), V(W1), V(X), F(Y), F(Y1), 512), true, "pf qkv M=512");
    expect(pf::can_launch_q8p_fp16_dual_qkv(q, V(W), V(W1), V(X), F(Y), F(Y1), 16), false, "pf qkv M=16");
    expect(pf::can_launch_q8p_fp16_dual_qkv(ooo, V(W), V(W1), V(X), F(Y), F(Y1), 64), false, "pf qkv ooo");
    expect(pf::can_launch_q8p_fp16_dual_qkv(q, V(W + 32), V(W1), V(X), F(Y), F(Y1), 64), false, "pf qkv W align");
    expect(pf::can_launch_q8p_fp16_dual_qkv(q, V(W), V(W1), V(X), F(Y), F(Y + 1024), 64), false, "pf qkv Y alias");
    expect(pf::can_launch_q8p_fp16_dual_qkv(q, V(W), V(W1), V(X), F(Y), F(Y1), 64, 1280, 520), false, "pf qkv N1%128");
    expect(pf::can_launch_q8p_fp16_dual_shexp_swiglu_f16(q, V(W), V(W1), V(X), V(Y), kLimit, 256), true, "pf shexp");
    expect(pf::can_launch_q8p_fp16_dual_shexp_swiglu_f16(q, V(W), V(W1), V(X), V(Y), 0.0f, 256), false, "pf shexp L0");
    expect(pf::can_launch_q8p_fp16_dual_shexp_swiglu_f16(q, V(W), V(W1), V(X), V(Y),
                                                         std::numeric_limits<float>::quiet_NaN(), 256), false,
           "pf shexp NaN");
    expect(pf::can_launch_q8p_fp16_dual_shexp_swiglu_f16(q, V(W), V(W1), V(X), V(X), kLimit, 256), false,
           "pf shexp A aliases P");
    expect(pf::can_launch_q8p_fp16_wqb_rope(q, V(W), V(X), F(Y), F(C), 256, 4096, 1), true, "pf wqb");
    expect(pf::can_launch_q8p_fp16_wqb_rope(q, V(W), V(X), F(Y), F(C), 256, 4096, 3), false, "pf wqb ratio 3");
    expect(pf::can_launch_q8p_fp16_wqb_rope(q, V(W), V(X), F(Y), F(Y), 256, 4096, 1), false, "pf wqb cs aliases Y");
    expect(pf::try_launch_q8p_fp16_wqb_rope(q, V(W), H(X), F(Y), F(C), 16, 0, 0), false, "pf wqb try M=16");
    q.wait_and_throw();
    totals.guards = size_t(n);
    std::printf("GUARDS checks=%d failures=0\n", n);
}

// ---------------------------------------------------------------------------------------------------------------------
// ABBA: A = shipped separate launches, B = fused, over the model's layer count with distinct (cold) weights per layer
// ---------------------------------------------------------------------------------------------------------------------
template <class Base, class Fused, class Verify>
void abba(sycl::queue& q, const char* family, int M, int slots, int passes, Base base, Fused fused, Verify verify) {
    constexpr int reps = 3;
    auto sample = [&](auto& launch) {
        q.wait_and_throw();
        const auto t0 = std::chrono::steady_clock::now();
        for (int pass = 0; pass < passes; ++pass)
            for (int s = 0; s < slots; ++s) launch(s);
        q.wait_and_throw();
        return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
    };
    sample(base);
    sample(fused);
    for (int rep = 0; rep < reps; ++rep) {
        const long long a1 = sample(base), b1 = sample(fused), b2 = sample(fused), a2 = sample(base);
        std::printf("ABBA family=%s M=%d slots=%d passes=%d rep=%d A1_ns=%lld B1_ns=%lld B2_ns=%lld A2_ns=%lld\n",
                    family, M, slots, passes, rep, a1, b1, b2, a2);
        std::fflush(stdout);
    }
    verify();
}

void abba_dual_qkv_q6k(sycl::queue& q, std::mt19937& rng) {
    const int N0 = bal::kQLora, N1 = bal::kKvDim, K = bal::kEmbd, S = kQ6Layers;
    const size_t p0 = bal::detail::q6k_plane_bytes(N0, K), p1 = bal::detail::q6k_plane_bytes(N1, K);
    auto w0 = dalloc<uint8_t>(q, S * p0), w1 = dalloc<uint8_t>(q, S * p1);
    for (int s = 0; s < S; ++s) {
        fill_q6k_xmx(q, w0.get() + s * p0, N0, K, 0x1000u + s);
        fill_q6k_xmx(q, w1.get() + s * p1, N1, K, 0x1800u + s);
    }
    auto x = dalloc<float>(q, size_t(kRows) * K);
    upload(q, x.get(), rand_floats(size_t(kRows) * K, rng));
    const size_t z = size_t(kRows) * (N0 + N1);
    auto ya = dalloc<float>(q, S * z), yb = dalloc<float>(q, S * z);
    for (int M : kDecodeAbbaRows) {
        auto qa = [&](float* y, int s) { return y + s * z; };
        auto kv = [&](float* y, int s) { return y + s * z + size_t(kRows) * N0; };
        auto base = [&](int s) {
            base_q6k(q, w0.get() + s * p0, x.get(), qa(ya.get(), s), N0, K, M);
            base_q6k(q, w1.get() + s * p1, x.get(), kv(ya.get(), s), N1, K, M);
        };
        auto fused = [&](int s) {
            require(bal::try_launch_q6k_xmx_dual_qkv(q, GGML_Q6_K, GGML_Q6_K, w0.get() + s * p0, w1.get() + s * p1,
                                                     x.get(), qa(yb.get(), s), kv(yb.get(), s), M), "ABBA q6k qkv");
        };
        abba(q, "dual_qkv_q6k_xmx", M, S, 4, base, fused, [&] {
            for (int s = 0; s < S; ++s) {
                exact(download(q, qa(ya.get(), s), size_t(M) * N0), download(q, qa(yb.get(), s), size_t(M) * N0),
                      "ABBA q6k qkv qa");
                exact(download(q, kv(ya.get(), s), size_t(M) * N1), download(q, kv(yb.get(), s), size_t(M) * N1),
                      "ABBA q6k qkv kv");
            }
        });
    }
}

template <bool Q6>
void abba_wqb_rope_decode(sycl::queue& q, std::mt19937& rng) {
    const int N = bal::kQDim, K = bal::kQLora, S = Q6 ? kQ6Layers : kQ8Layers, pos0 = 4096, ratio = 1;
    const size_t wb = Q6 ? bal::detail::q6k_plane_bytes(N, K) : pf::q8p_bytes(N, K);
    auto w = dalloc<uint8_t>(q, S * wb);
    for (int s = 0; s < S; ++s) {
        if (Q6) fill_q6k_xmx(q, w.get() + s * wb, N, K, 0x2000u + s);
        else fill_q8p(q, w.get() + s * wb, N, K, 0x2800u + s);
    }
    auto x = dalloc<float>(q, size_t(kRows) * K);
    upload(q, x.get(), rand_floats(size_t(kRows) * K, rng));
    const size_t z = size_t(kRows) * N;
    auto ya = dalloc<float>(q, S * z), yb = dalloc<float>(q, S * z);
    auto cs = dalloc<float>(q, bal::rope_cs_floats(kRows));
    for (int M : kDecodeAbbaRows) {
        auto base = [&](int s) {
            if (Q6) base_q6k(q, w.get() + s * wb, x.get(), ya.get() + s * z, N, K, M);
            else base_q8p(q, w.get() + s * wb, x.get(), ya.get() + s * z, N, K, M);
            base_rope(q, ya.get() + s * z, pos0, M, ratio);
        };
        auto fused = [&](int s) {
            const bool ok = Q6 ? bal::try_launch_q6k_xmx_wqb_rope(q, GGML_Q6_K, w.get() + s * wb, x.get(),
                                                                  yb.get() + s * z, cs.get(), M, pos0, ratio)
                               : bal::try_launch_q8p_wqb_rope(q, GGML_Q8_0_P, w.get() + s * wb, x.get(),
                                                              yb.get() + s * z, cs.get(), M, pos0, ratio);
            require(ok, "ABBA wq_b RoPE declined");
        };
        abba(q, Q6 ? "wqb_rope_q6k_xmx" : "wqb_rope_q8p", M, S, 4, base, fused, [&] {
            for (int s = 0; s < S; ++s)
                exact(download(q, ya.get() + s * z, size_t(M) * N), download(q, yb.get() + s * z, size_t(M) * N),
                      "ABBA wq_b RoPE");
        });
    }
}

void abba_pf(sycl::queue& q, std::mt19937& rng) {
    const int S = kQ8Layers, Mmax = 512, K = pf::kEmbd;
    auto p = dalloc<sycl::half>(q, size_t(Mmax) * K);
    upload(q, reinterpret_cast<uint16_t*>(p.get()), rand_halves(size_t(Mmax) * K, rng));
    {   // dual QKV
        const int N0 = pf::kQLora, N1 = pf::kKvDim;
        const size_t p0 = pf::q8p_bytes(N0, K), p1 = pf::q8p_bytes(N1, K);
        auto w0 = dalloc<uint8_t>(q, S * p0), w1 = dalloc<uint8_t>(q, S * p1);
        for (int s = 0; s < S; ++s) {
            fill_q8p(q, w0.get() + s * p0, N0, K, 0x3000u + s);
            fill_q8p(q, w1.get() + s * p1, N1, K, 0x3800u + s);
        }
        auto a0 = dalloc<float>(q, size_t(Mmax) * N0), a1 = dalloc<float>(q, size_t(Mmax) * N1);
        auto b0 = dalloc<float>(q, size_t(Mmax) * N0), b1 = dalloc<float>(q, size_t(Mmax) * N1);
        for (int M : kPrefillAbbaRows) {
            auto base = [&](int s) {
                base_pf(q, w0.get() + s * p0, p.get(), a0.get(), N0, K, M);
                base_pf(q, w1.get() + s * p1, p.get(), a1.get(), N1, K, M);
            };
            auto fused = [&](int s) {
                require(pf::try_launch_q8p_fp16_dual_qkv(q, w0.get() + s * p0, w1.get() + s * p1, p.get(), b0.get(),
                                                         b1.get(), M), "ABBA pf qkv");
            };
            abba(q, "pf_dual_qkv_q8p", M, S, 2, base, fused, [&] {
                exact(download(q, a0.get(), size_t(M) * N0), download(q, b0.get(), size_t(M) * N0), "ABBA pf qkv qa");
                exact(download(q, a1.get(), size_t(M) * N1), download(q, b1.get(), size_t(M) * N1), "ABBA pf qkv kv");
            });
        }
    }
    {   // dual shexp + SwiGLU FP16
        const int FF = pf::kFf;
        const size_t pw = pf::q8p_bytes(FF, K);
        auto wg = dalloc<uint8_t>(q, S * pw), wu = dalloc<uint8_t>(q, S * pw);
        for (int s = 0; s < S; ++s) {
            fill_q8p(q, wg.get() + s * pw, FF, K, 0x4000u + s);
            fill_q8p(q, wu.get() + s * pw, FF, K, 0x4800u + s);
        }
        auto g = dalloc<float>(q, size_t(Mmax) * FF), u = dalloc<float>(q, size_t(Mmax) * FF);
        auto aa = dalloc<sycl::half>(q, size_t(Mmax) * FF), ab = dalloc<sycl::half>(q, size_t(Mmax) * FF);
        for (int M : kPrefillAbbaRows) {
            const size_t n = size_t(M) * FF;
            auto base = [&](int s) {
                base_pf(q, wg.get() + s * pw, p.get(), g.get(), FF, K, M);
                base_pf(q, wu.get() + s * pw, p.get(), u.get(), FF, K, M);
                base_swiglu_f16(q, g.get(), u.get(), aa.get(), n);
            };
            auto fused = [&](int s) {
                require(pf::try_launch_q8p_fp16_dual_shexp_swiglu_f16(q, wg.get() + s * pw, wu.get() + s * pw, p.get(),
                                                                      ab.get(), kLimit, M), "ABBA pf shexp");
            };
            abba(q, "pf_dual_shexp_swiglu_f16_q8p", M, S, 2, base, fused, [&] {
                const Halves x = download(q, reinterpret_cast<const uint16_t*>(aa.get()), n);
                const Halves y = download(q, reinterpret_cast<const uint16_t*>(ab.get()), n);
                for (size_t i = 0; i < n; ++i)
                    require(std::fabs(h2f(x[i]) - h2f(y[i])) <= 1e-3f * std::max(1.0f, std::fabs(h2f(x[i]))),
                            "ABBA pf shexp outputs apart");
            });
        }
    }
    {   // wq_b + RoPE
        const int N = pf::kQDim, Kq = pf::kQLora, pos0 = 4096, ratio = 1;
        const size_t pw = pf::q8p_bytes(N, Kq);
        auto w = dalloc<uint8_t>(q, S * pw);
        for (int s = 0; s < S; ++s) fill_q8p(q, w.get() + s * pw, N, Kq, 0x5000u + s);
        auto pq = dalloc<sycl::half>(q, size_t(Mmax) * Kq);
        upload(q, reinterpret_cast<uint16_t*>(pq.get()), rand_halves(size_t(Mmax) * Kq, rng));
        auto ya = dalloc<float>(q, size_t(Mmax) * N), yb = dalloc<float>(q, size_t(Mmax) * N);
        auto cs = dalloc<float>(q, bal::rope_cs_floats(Mmax));
        for (int M : kPrefillAbbaRows) {
            auto base = [&](int s) {
                base_pf(q, w.get() + s * pw, pq.get(), ya.get(), N, Kq, M);
                base_rope(q, ya.get(), pos0, M, ratio);
            };
            auto fused = [&](int s) {
                require(pf::try_launch_q8p_fp16_wqb_rope(q, w.get() + s * pw, pq.get(), yb.get(), cs.get(), M, pos0,
                                                         ratio), "ABBA pf wq_b");
            };
            abba(q, "pf_wqb_rope_q8p", M, S, 2, base, fused, [&] {
                exact(download(q, ya.get(), size_t(M) * N), download(q, yb.get(), size_t(M) * N), "ABBA pf wq_b");
            });
        }
    }
}

void gpu_main(bool parity) {
    const sycl::device dev{sycl::gpu_selector_v};
    const std::string pci = dev.get_info<sycl::ext::intel::info::device::pci_address>();
    require(dev.get_backend() == sycl::backend::ext_oneapi_level_zero && pci == "0000:a3:00.0" &&
            dev.get_info<sycl::info::device::name>().find("B70") != std::string::npos, "expected Card 4 B70 (a3)");
    const size_t free_bytes = dev.get_info<sycl::ext::intel::info::device::free_memory>();
    require(free_bytes >= (8ull << 30), "less than 8 GiB free on Card 4");
    std::printf("Card 4 PCI %s free_GiB=%.1f\n", pci.c_str(), double(free_bytes) / double(1ull << 30));
    sycl::queue q(dev, sycl::property::queue::in_order{});
    require(q.is_in_order(), "in-order queue");
    std::mt19937 rng(0x21715u);
    for (int M = 1; M <= kRows; ++M)
        std::printf("CONFIG M=%d qa_q6k_wg_k=%d kv_q6k_wg_k=%d wqb_q6k_wg_k=%d wqb_q8p_wg_k=%d\n", M,
                    bal::detail::q6k_wg_k(bal::kQLora, bal::kEmbd, M), bal::detail::q6k_wg_k(bal::kKvDim, bal::kEmbd, M),
                    bal::detail::q6k_wg_k(bal::kQDim, bal::kQLora, M), q8::select_wg_k(bal::kQDim, bal::kQLora));
    if (parity) {
        guards(q, dev);
        parity_dual_qkv_q6k(q, rng);
        parity_wqb_rope_decode<false>(q, rng);
        parity_wqb_rope_decode<true>(q, rng);
        parity_pf_dual_qkv(q, rng);
        parity_pf_shexp(q, rng);
        parity_pf_wqb_rope(q, rng);
        std::printf("GPU parity_cases=%zu exact_cases=%zu deterministic_cases=%zu guards=%zu failures=0 "
                    "rope_max_rel_vs_fp64=%.3e swiglu_fp16_mismatch=%zu/%zu swiglu_max_fp16_ulp=%d "
                    "swiglu_max_rel_vs_base=%.3e\n",
                    totals.cases, totals.exact, totals.deterministic, totals.guards, totals.rope_max_rel_fp64,
                    totals.swiglu_mismatch, totals.swiglu_values, totals.swiglu_max_ulp, totals.swiglu_max_rel);
        std::fflush(stdout);
    }
    abba_dual_qkv_q6k(q, rng);
    abba_wqb_rope_decode<false>(q, rng);
    abba_wqb_rope_decode<true>(q, rng);
    abba_pf(q, rng);
    q.wait_and_throw();
    std::printf("ABBA_DONE failures=0\n");
}

} // namespace

int main(int argc, char** argv) try {
    require(argc == 2 && (!std::strcmp(argv[1], "--gpu") || !std::strcmp(argv[1], "--gpu-abba")),
            "usage: test_dsv41_w21u_unsloth_bal_gpu --gpu | --gpu-abba");
    gpu_main(!std::strcmp(argv[1], "--gpu"));
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL %s\n", e.what());
    return 1;
}
