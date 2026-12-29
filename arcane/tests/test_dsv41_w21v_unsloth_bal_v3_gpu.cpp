// Wave-21V Track A: physical Card-4 gate for deepseek41_unsloth_bal_wo_sh_v3.hpp (Balanced Unsloth DSV41 decode,
// M = 1..8): FP16-input wo_a, N_TILES = 2 Q8_0_P / XMX-Q6_K GEMMs and the FP16-output dual shexp.
//
// Baselines are the shipped launches the Balanced graph runs today for M = 1..8:
//   wo_a       dsv41_unsloth_bal::try_launch_{q8p,q6k_xmx}_strided_wo_a (FP32 X / Y)
//   Q8_0_P     q8p_dpas::launch_q8p_dpas_m8(q, t, W, X, Y, N, K, M, nullptr, false, N)   (N_TILES = 1, select_wg_k)
//   XMX-Q6_K   EsimdDenseQ6KDpasKernel<RC, select_cfg(Q6_K, N, K, 1)>                    (the M-invariant geometry)
//   shexp      dsv41_unsloth_bal::try_launch_q8p_dual_shexp_swiglu (FP32 A)
// FP16-input kernels are compared 0-ULP against the baseline fed float(x_hf); FP16 outputs 0-ULP against the host
// RTE conversion (_Float16) of the clamped baseline output; FP16 hand-off chains 0-ULP against the shipped FP32
// hand-off chains (plus cos / max_abs). Row 0 of every M is memcmp-equal to row 0 at M = 1.
//
// --gpu       guards, parity, ABBA
// --gpu-abba  ABBA only (second fresh process)
#include "deepseek41_unsloth_bal_wo_sh_v3.hpp"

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
namespace v3 = b70::dsv41_unsloth_bal_v3;
namespace q8 = b70::q8p_dpas;
namespace dk = b70::dense_kquant_iq4xs_dpas;
using Floats = std::vector<float>;
using Halves = std::vector<uint16_t>;
using Props = bal::detail::Props;
using hf = sycl::half;
using b70::GGML_Q5_K;
using b70::GGML_Q6_K;
using b70::GGML_Q8_0_P;

constexpr int kRows = 8;
constexpr float kLimit = 10.0f;
constexpr int kQ8Layers = 27, kQ6Layers = 13;
constexpr int kEmbd = 5120, kOCat = 8192, kQDim = 32768, kOLora = 1024, kOIn = 4096, kG = 8, kFf = 2304;
constexpr int kVocab = 129280, kEngramIn = 6144, kEngramOut = 25600;
constexpr std::array kAbbaRows{1, 2, 4, 5, 6, 8};

void require(bool ok, const std::string& what) {
    if (!ok) throw std::runtime_error(what);
}
uint16_t f2h(float f) { return std::bit_cast<uint16_t>(static_cast<_Float16>(f)); }
float h2f(uint16_t h) { return float(std::bit_cast<_Float16>(h)); }
uint16_t clamp_h(float f) { return f2h(std::min(std::max(f, -65504.0f), 65504.0f)); }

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
size_t q8p_bytes(int N, int K) { return v3::detail::q8p_plane_bytes(N, K); }
size_t q6k_bytes(int N, int K) { return v3::detail::q6k_plane_bytes(N, K); }
void fill_q8p(sycl::queue& q, uint8_t* w, int N, int K, uint32_t seed) {
    const size_t plane = q8p_bytes(N, K), words = plane / 4, per = size_t(N) * size_t(K / 32);
    q.parallel_for(flat(words), FillWords{{}, reinterpret_cast<uint32_t*>(w), words, seed});
    q.parallel_for(flat(per), FillHalves{{}, w, plane, size_t(N) * size_t(K), per, 1u, 1.0f / 1024.0f,
                                         1.0f / 256.0f, seed ^ 0x5bd1e995u});
}
void fill_q6k_xmx(sycl::queue& q, uint8_t* w, int N, int K, uint32_t seed) {
    const size_t bytes = q6k_bytes(N, K), tiles = bytes / v3::detail::kQ6KTileBytes;
    q.parallel_for(flat(bytes / 4), FillWords{{}, reinterpret_cast<uint32_t*>(w), bytes / 4, seed});
    q.parallel_for(flat(tiles * 16), FillHalves{{}, w, v3::detail::kQ6KTileBytes, 3328u, 16u, tiles,
                                                1.0f / 16384.0f, 1.0f / 4096.0f, seed ^ 0x5bd1e995u});
}
void fill_w(sycl::queue& q, bool q6, uint8_t* w, int N, int K, uint32_t seed) {
    if (q6) fill_q6k_xmx(q, w, N, K, seed);
    else fill_q8p(q, w, N, K, seed);
}
Halves rand_halves(size_t n, std::mt19937& rng, float scale = 1.0f) {
    Halves x(n);
    std::uniform_real_distribution<float> d(-scale, scale);
    for (auto& v : x) v = f2h(d(rng));
    return x;
}
Floats widen(const Halves& h) {
    Floats f(h.size());
    for (size_t i = 0; i < h.size(); ++i) f[i] = h2f(h[i]);
    return f;
}
Floats rand_floats(size_t n, std::mt19937& rng) {
    Floats x(n);
    std::uniform_real_distribution<float> d(-1.0f, 1.0f);
    for (auto& v : x) v = d(rng);
    return x;
}

// ---------------------------------------------------------------------------------------------------------------------
// Baselines
// ---------------------------------------------------------------------------------------------------------------------
void base_q8p(sycl::queue& q, const uint8_t* W, const float* X, float* Y, int N, int K, int M) {
    require(q8::launch_q8p_dpas_m8(q, GGML_Q8_0_P, W, X, Y, N, K, M, nullptr, false, N, ::b70::prof_emit), "baseline Q8_0_P declined");
}
template <int RC, int NT, int WN, int WK>
void q6_slice(sycl::queue& q, const uint8_t* W, const float* X, float* Y, int N, int K, int M) {
    const size_t g_n = (size_t(N / 16) + NT * WN - 1) / size_t(NT * WN);
    const sycl::nd_range<2> rng(sycl::range<2>(g_n * WN, size_t(WK)), sycl::range<2>(size_t(WN), size_t(WK)));
    ::b70::prof_emit(q.parallel_for(rng, dk::EsimdDenseQ6KDpasKernel<RC, NT, WN, WK>{W, X, Y, nullptr, N, K, M, false}));
}
void base_q6k(sycl::queue& q, const uint8_t* W, const float* X, float* Y, int N, int K, int M) {
    require(dk::is_dense_dpas_eligible(GGML_Q6_K, W, N, K), "baseline Q6_K guard");
    const auto c = dk::select_cfg(GGML_Q6_K, N, K, 1);
    auto run = [&]<int NT, int WN, int WK>() {
        if (M <= 4) q6_slice<4, NT, WN, WK>(q, W, X, Y, N, K, M);
        else q6_slice<8, NT, WN, WK>(q, W, X, Y, N, K, M);
    };
    if (c.n_tiles == 2 && c.wg_n == 2 && c.wg_k == 4) run.template operator()<2, 2, 4>();
    else if (c.n_tiles == 1 && c.wg_n == 1 && c.wg_k == 5) run.template operator()<1, 1, 5>();
    else throw std::runtime_error("baseline Q6_K config not instantiated");
}
void base_gemm(sycl::queue& q, bool q6, const uint8_t* W, const float* X, float* Y, int N, int K, int M) {
    if (q6) base_q6k(q, W, X, Y, N, K, M);
    else base_q8p(q, W, X, Y, N, K, M);
}
void base_wo_a(sycl::queue& q, bool q6, const uint8_t* W, const float* X, float* Y, int M) {
    const bool ok = q6 ? bal::try_launch_q6k_xmx_strided_wo_a(q, GGML_Q6_K, W, X, Y, M)
                       : bal::try_launch_q8p_strided_wo_a(q, GGML_Q8_0_P, W, X, Y, M);
    require(ok, "baseline strided wo_a declined");
}
void new_wo_a(sycl::queue& q, bool q6, const uint8_t* W, const hf* X, float* Y, hf* Yh, int M) {
    const bool ok = q6 ? v3::try_launch_q6k_xmx_strided_wo_a_hf(q, GGML_Q6_K, W, X, Y, Yh, M)
                       : v3::try_launch_q8p_strided_wo_a_hf(q, GGML_Q8_0_P, W, X, Y, Yh, M);
    require(ok, "v3 strided wo_a_hf declined");
}
void new_gemm(sycl::queue& q, bool q6, const uint8_t* W, const float* Xf, const hf* Xh, float* Y, int N, int K, int M) {
    const bool ok = q6 ? v3::try_launch_q6k_xmx_gemm_m8_nt2(q, GGML_Q6_K, W, Xf, Xh, Y, M, N, K)
                       : v3::try_launch_q8p_gemm_m8_nt2(q, GGML_Q8_0_P, W, Xf, Xh, Y, nullptr, M, N, K);
    require(ok, "v3 gemm nt2 declined");
}

// ---------------------------------------------------------------------------------------------------------------------
// Checks
// ---------------------------------------------------------------------------------------------------------------------
struct Totals {
    size_t cases = 0, exact = 0, guards = 0;
    double min_cos = 1.0, max_abs = 0.0;
} totals;

template <class T>
void exact(const std::vector<T>& a, const std::vector<T>& b, const std::string& what) {
    require(a.size() == b.size(), what + ": size mismatch");
    if (std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0) return;
    size_t bad = 0;
    for (size_t i = 0; i < a.size(); ++i) bad += std::memcmp(&a[i], &b[i], sizeof(T)) != 0;
    throw std::runtime_error(what + ": 0-ULP mismatch in " + std::to_string(bad) + " values");
}
void finite(const Floats& v, const std::string& what) {
    for (float x : v) require(std::isfinite(x), what + ": nonfinite output");
}
template <class T>
std::vector<T> head(const std::vector<T>& v, size_t n) { return std::vector<T>(v.begin(), v.begin() + n); }
template <class T>
void untouched(const std::vector<T>& v, size_t from, const std::string& what) {
    for (size_t i = from; i < v.size(); ++i) {
        T ones;
        std::memset(&ones, 0xFF, sizeof(T));
        require(std::memcmp(&v[i], &ones, sizeof(T)) == 0, what + ": write past row M");
    }
}
void report(const char* family, int M, const char* cfg) {
    ++totals.cases;
    ++totals.exact;
    std::printf("PARITY family=%s M=%d %s exact_vs_base=1 row0_invariant=1 deterministic=1 failures=0\n", family, M, cfg);
    std::fflush(stdout);
}
// cos / max_abs of a chain output against its FP32 hand-off reference (both FP32, same shape).
void chain_metric(const char* family, int M, const Floats& got, const Floats& ref) {
    double dot = 0, na = 0, nb = 0, mx = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        dot += double(got[i]) * ref[i];
        na += double(got[i]) * got[i];
        nb += double(ref[i]) * ref[i];
        mx = std::max(mx, std::fabs(double(got[i]) - ref[i]));
    }
    const double c = dot / std::sqrt(std::max(na * nb, 1e-300));
    require(c >= 0.999999 && mx <= 1e-2, std::string(family) + ": chain cos / max_abs out of tolerance");
    totals.min_cos = std::min(totals.min_cos, c);
    totals.max_abs = std::max(totals.max_abs, mx);
    std::printf("CHAIN family=%s M=%d cos=%.9f max_abs=%.3e\n", family, M, c, mx);
}

// ---------------------------------------------------------------------------------------------------------------------
// Parity
// ---------------------------------------------------------------------------------------------------------------------
// wo_a_hf (Q8_0_P / XMX-Q6_K) -> wo_b nt2 (FP16 X), against the shipped FP32 hand-off chain.
void parity_woab(sycl::queue& q, bool q6, std::mt19937& rng) {
    const char* fa = q6 ? "wo_a_hf_q6k_xmx" : "wo_a_hf_q8p";
    const char* fb = q6 ? "wo_b_nt2_hf_q6k_xmx" : "wo_b_nt2_hf_q8p";
    const char* fc = q6 ? "woab_chain_q6k_xmx" : "woab_chain_q8p";
    const size_t pa = q6 ? q6k_bytes(kOLora, kOIn) : q8p_bytes(kOLora, kOIn);
    const size_t pb = q6 ? q6k_bytes(kEmbd, kOCat) : q8p_bytes(kEmbd, kOCat);
    auto wa = dalloc<uint8_t>(q, kG * pa), wb = dalloc<uint8_t>(q, pb);
    for (int g = 0; g < kG; ++g) fill_w(q, q6, wa.get() + g * pa, kOLora, kOIn, 0x100u + g + (q6 ? 64 : 0));
    fill_w(q, q6, wb.get(), kEmbd, kOCat, q6 ? 0x171u : 0x172u);
    const Halves xh = rand_halves(size_t(kRows) * kQDim, rng);
    auto x_hf = dalloc<hf>(q, size_t(kRows) * kQDim);
    auto x_f = dalloc<float>(q, size_t(kRows) * kQDim);
    upload(q, reinterpret_cast<uint16_t*>(x_hf.get()), xh);
    upload(q, x_f.get(), widen(xh));
    auto cat_b = dalloc<float>(q, size_t(kRows) * kOCat), out_b = dalloc<float>(q, size_t(kRows) * kEmbd);
    auto cat_f = dalloc<float>(q, size_t(kRows) * kOCat), out_f = dalloc<float>(q, size_t(kRows) * kEmbd);
    auto cat_h = dalloc<hf>(q, size_t(kRows) * kOCat);
    Floats r0a, r0b;
    Halves r0h;
    for (int M = 1; M <= kRows; ++M) {
        const size_t nc = size_t(M) * kOCat, no = size_t(M) * kEmbd;
        base_wo_a(q, q6, wa.get(), x_f.get(), cat_b.get(), M);
        base_gemm(q, q6, wb.get(), cat_b.get(), out_b.get(), kEmbd, kOCat, M);
        const Floats cb = download(q, cat_b.get(), nc), ob = download(q, out_b.get(), no);
        Halves cbh(nc);
        for (size_t i = 0; i < nc; ++i) cbh[i] = clamp_h(cb[i]);
        Floats cf, of;
        Halves ch;
        for (int rep = 0; rep < 2; ++rep) {
            q.memset(cat_f.get(), 0xFF, size_t(kRows) * kOCat * 4);
            q.memset(cat_h.get(), 0xFF, size_t(kRows) * kOCat * 2);
            q.memset(out_f.get(), 0xFF, size_t(kRows) * kEmbd * 4);
            new_wo_a(q, q6, wa.get(), x_hf.get(), cat_f.get(), cat_h.get(), M);
            new_gemm(q, q6, wb.get(), nullptr, cat_h.get(), out_f.get(), kEmbd, kOCat, M);
            const Floats rc = download(q, cat_f.get(), size_t(kRows) * kOCat);
            const Halves rh = download(q, reinterpret_cast<const uint16_t*>(cat_h.get()), size_t(kRows) * kOCat);
            const Floats ro = download(q, out_f.get(), size_t(kRows) * kEmbd);
            untouched(rc, nc, fa);
            untouched(rh, nc, fa);
            untouched(ro, no, fb);
            if (rep) {
                exact(cf, head(rc, nc), std::string(fa) + " determinism");
                exact(ch, head(rh, nc), std::string(fa) + " hf determinism");
                exact(of, head(ro, no), std::string(fb) + " determinism");
            } else {
                cf = head(rc, nc);
                ch = head(rh, nc);
                of = head(ro, no);
            }
        }
        // FP16-only output must equal the dual-output FP16 plane.
        q.memset(cat_h.get(), 0xFF, size_t(kRows) * kOCat * 2);
        new_wo_a(q, q6, wa.get(), x_hf.get(), nullptr, cat_h.get(), M);
        exact(ch, head(download(q, reinterpret_cast<const uint16_t*>(cat_h.get()), size_t(kRows) * kOCat), nc),
              std::string(fa) + " hf-only");
        finite(cf, fa);
        finite(of, fb);
        exact(cb, cf, std::string(fa) + " FP32 out vs shipped strided wo_a");
        exact(cbh, ch, std::string(fa) + " FP16 out vs RTE(clamp(shipped))");
        exact(ob, of, std::string(fc) + " vs shipped FP32 hand-off chain");
        // FP16 X path of wo_b alone against the shipped kernel fed float(cat_hf) (identical to cat_b's clamp).
        if (M == 1) {
            r0a = cf;
            r0b = of;
            r0h = ch;
        }
        exact(r0a, head(cf, kOCat), std::string(fa) + " row 0 invariance");
        exact(r0h, head(ch, kOCat), std::string(fa) + " hf row 0 invariance");
        exact(r0b, head(of, kEmbd), std::string(fb) + " row 0 invariance");
        report(fa, M, q6 ? "wg_k=16" : "wg_k=16");
        report(fb, M, q6 ? "wg_k=4" : "wg_k=16");
        chain_metric(fc, M, of, ob);
    }
}

// Standalone nt2 GEMM: FP32 X and FP16 X (float(x_hf) for the baseline), 0-ULP vs the shipped launch.
void parity_gemm(sycl::queue& q, bool q6, const char* family, int N, int K, std::mt19937& rng, uint32_t seed) {
    const size_t wbytes = q6 ? q6k_bytes(N, K) : q8p_bytes(N, K);
    auto w = dalloc<uint8_t>(q, wbytes);
    fill_w(q, q6, w.get(), N, K, seed);
    const Halves xh = rand_halves(size_t(kRows) * K, rng);
    auto x_hf = dalloc<hf>(q, size_t(kRows) * K);
    auto x_f = dalloc<float>(q, size_t(kRows) * K);
    upload(q, reinterpret_cast<uint16_t*>(x_hf.get()), xh);
    upload(q, x_f.get(), widen(xh));
    auto yb = dalloc<float>(q, size_t(kRows) * N), yf = dalloc<float>(q, size_t(kRows) * N);
    auto yh = dalloc<hf>(q, size_t(kRows) * N);
    Floats row0;
    const int wk = q6 ? v3::detail::q6k_wg_k(N, K) : v3::detail::q8p_wg_k(N, K);
    const std::string cfg = "N=" + std::to_string(N) + " K=" + std::to_string(K) + " wg_k=" + std::to_string(wk);
    for (int M = 1; M <= kRows; ++M) {
        const size_t n = size_t(M) * N;
        base_gemm(q, q6, w.get(), x_f.get(), yb.get(), N, K, M);
        const Floats b = download(q, yb.get(), n);
        finite(b, family);
        for (int xhf = 0; xhf < 2; ++xhf) {
            Floats f;
            for (int rep = 0; rep < 2; ++rep) {
                q.memset(yf.get(), 0xFF, size_t(kRows) * N * 4);
                q.memset(yh.get(), 0xFF, size_t(kRows) * N * 2);
                if (q6) {
                    new_gemm(q, true, w.get(), xhf ? nullptr : x_f.get(), xhf ? x_hf.get() : nullptr, yf.get(), N, K, M);
                } else {
                    require(v3::try_launch_q8p_gemm_m8_nt2(q, GGML_Q8_0_P, w.get(), xhf ? nullptr : x_f.get(),
                                                           xhf ? x_hf.get() : nullptr, yf.get(), yh.get(), M, N, K),
                            "q8p nt2 dual-out declined");
                    const Halves h = download(q, reinterpret_cast<const uint16_t*>(yh.get()), size_t(kRows) * N);
                    untouched(h, n, family);
                    Halves want(n);
                    for (size_t i = 0; i < n; ++i) want[i] = clamp_h(b[i]);
                    exact(want, head(h, n), std::string(family) + " FP16 out vs RTE(clamp(shipped))");
                }
                const Floats r = download(q, yf.get(), size_t(kRows) * N);
                untouched(r, n, family);
                if (rep) exact(f, head(r, n), std::string(family) + " determinism");
                else f = head(r, n);
            }
            exact(b, f, std::string(family) + (xhf ? " FP16 X" : " FP32 X") + " vs shipped launch");
            if (M == 1 && !xhf) row0 = f;
            exact(row0, head(f, N), std::string(family) + " row 0 invariance");
        }
        report(family, M, cfg.c_str());
    }
}

// dual shexp + SwiGLU -> FP16, then sh_down nt2 (FP16 X), against the shipped FP32 chain.
void parity_shexp(sycl::queue& q, std::mt19937& rng) {
    const size_t pg = q8p_bytes(kFf, kEmbd), pd = q8p_bytes(kEmbd, kFf);
    auto wg = dalloc<uint8_t>(q, pg), wu = dalloc<uint8_t>(q, pg), wd = dalloc<uint8_t>(q, pd);
    fill_q8p(q, wg.get(), kFf, kEmbd, 0x91u);
    fill_q8p(q, wu.get(), kFf, kEmbd, 0x92u);
    fill_q8p(q, wd.get(), kEmbd, kFf, 0x93u);
    auto x = dalloc<float>(q, size_t(kRows) * kEmbd);
    upload(q, x.get(), rand_floats(size_t(kRows) * kEmbd, rng));
    auto ab = dalloc<float>(q, size_t(kRows) * kFf), ob = dalloc<float>(q, size_t(kRows) * kEmbd);
    auto ah = dalloc<hf>(q, size_t(kRows) * kFf);
    auto of = dalloc<float>(q, size_t(kRows) * kEmbd);
    Halves r0a;
    Floats r0o;
    for (int M = 1; M <= kRows; ++M) {
        const size_t na = size_t(M) * kFf, no = size_t(M) * kEmbd;
        require(bal::try_launch_q8p_dual_shexp_swiglu(q, GGML_Q8_0_P, GGML_Q8_0_P, wg.get(), wu.get(), x.get(),
                                                      ab.get(), kLimit, M), "baseline dual shexp declined");
        base_q8p(q, wd.get(), ab.get(), ob.get(), kEmbd, kFf, M);
        const Floats a = download(q, ab.get(), na), o = download(q, ob.get(), no);
        Halves want(na);
        for (size_t i = 0; i < na; ++i) want[i] = clamp_h(a[i]);
        Halves gh;
        Floats go;
        for (int rep = 0; rep < 2; ++rep) {
            q.memset(ah.get(), 0xFF, size_t(kRows) * kFf * 2);
            q.memset(of.get(), 0xFF, size_t(kRows) * kEmbd * 4);
            require(v3::try_launch_q8p_dual_shexp_swiglu_hf(q, GGML_Q8_0_P, GGML_Q8_0_P, wg.get(), wu.get(), x.get(),
                                                            ah.get(), kLimit, M), "v3 dual shexp hf declined");
            require(v3::try_launch_q8p_gemm_m8_nt2(q, GGML_Q8_0_P, wd.get(), nullptr, ah.get(), of.get(), nullptr, M,
                                                   kEmbd, kFf), "v3 sh_down nt2 declined");
            const Halves h = download(q, reinterpret_cast<const uint16_t*>(ah.get()), size_t(kRows) * kFf);
            const Floats r = download(q, of.get(), size_t(kRows) * kEmbd);
            untouched(h, na, "dual shexp hf");
            untouched(r, no, "sh_down nt2");
            if (rep) {
                exact(gh, head(h, na), "dual shexp hf determinism");
                exact(go, head(r, no), "sh_down nt2 determinism");
            } else {
                gh = head(h, na);
                go = head(r, no);
            }
        }
        finite(go, "sh_down nt2");
        exact(want, gh, "dual shexp hf vs RTE(clamp(shipped dual shexp))");
        exact(o, go, "shexp -> sh_down FP16 chain vs shipped FP32 chain");
        if (M == 1) {
            r0a = gh;
            r0o = go;
        }
        exact(r0a, head(gh, kFf), "dual shexp hf row 0 invariance");
        exact(r0o, head(go, kEmbd), "sh_down nt2 row 0 invariance");
        report("dual_shexp_swiglu_hf_q8p", M, "wg_k=20");
        report("sh_down_nt2_hf_q8p", M, "wg_k=4");
        chain_metric("shexp_down_chain_q8p", M, go, o);
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Guards (predicates only; fake addresses are never dereferenced)
// ---------------------------------------------------------------------------------------------------------------------
void guards(sycl::queue& q, const sycl::device& dev) {
    sycl::queue ooo(dev);
    require(!ooo.is_in_order(), "default queue unexpectedly in-order");
    auto F = [](uintptr_t a) { return reinterpret_cast<float*>(a); };
    auto H = [](uintptr_t a) { return reinterpret_cast<hf*>(a); };
    auto V = [](uintptr_t a) { return reinterpret_cast<void*>(a); };
    constexpr uintptr_t W = 0x100000000ull, W1 = 0x180000000ull, X = 0x200000000ull, Y = 0x300000000ull,
                        Y1 = 0x380000000ull;
    const uint32_t q6 = GGML_Q6_K, q8 = GGML_Q8_0_P;
    int n = 0;
    auto expect = [&](bool got, bool want, const char* what) {
        require(got == want, std::string("guard: ") + what);
        ++n;
    };
    // 1. Q8_0_P wo_a_hf
    expect(v3::can_launch_q8p_strided_wo_a_hf(q, q8, V(W), H(X), F(Y), H(Y1), 1), true, "q8p woa M=1");
    expect(v3::can_launch_q8p_strided_wo_a_hf(q, q8, V(W), H(X), nullptr, H(Y1), 8), true, "q8p woa hf-only");
    expect(v3::can_launch_q8p_strided_wo_a_hf(q, q8, V(W), H(X), F(Y), nullptr, 8), true, "q8p woa f32-only");
    expect(v3::can_launch_q8p_strided_wo_a_hf(q, q8, V(W), H(X), nullptr, nullptr, 1), false, "q8p woa no out");
    expect(v3::can_launch_q8p_strided_wo_a_hf(ooo, q8, V(W), H(X), F(Y), H(Y1), 1), false, "q8p woa ooo");
    expect(v3::can_launch_q8p_strided_wo_a_hf(q, q6, V(W), H(X), F(Y), H(Y1), 1), false, "q8p woa type");
    expect(v3::can_launch_q8p_strided_wo_a_hf(q, q8, V(W), H(X), F(Y), H(Y1), 0), false, "q8p woa M=0");
    expect(v3::can_launch_q8p_strided_wo_a_hf(q, q8, V(W), H(X), F(Y), H(Y1), 9), false, "q8p woa M=9");
    expect(v3::can_launch_q8p_strided_wo_a_hf(q, q8, V(W), H(X + 32), F(Y), H(Y1), 1), false, "q8p woa X align");
    expect(v3::can_launch_q8p_strided_wo_a_hf(q, q8, V(W), H(X), F(Y + 16), H(Y1), 1), false, "q8p woa Y align");
    expect(v3::can_launch_q8p_strided_wo_a_hf(q, q8, V(W), H(X), F(Y), H(Y1 + 32), 1), false, "q8p woa Yh align");
    expect(v3::can_launch_q8p_strided_wo_a_hf(q, q8, V(W), H(X), F(Y), H(Y + 1024), 2), false, "q8p woa Y/Yh alias");
    expect(v3::can_launch_q8p_strided_wo_a_hf(q, q8, V(W), H(X), F(X + 64), H(Y1), 1), false, "q8p woa Y/X alias");
    expect(v3::try_launch_q8p_strided_wo_a_hf(q, q8, V(W), H(X), F(Y), H(Y1), 9), false, "q8p woa try M=9");
    // 2. Q6_K wo_a_hf
    expect(v3::can_launch_q6k_xmx_strided_wo_a_hf(q, q6, V(W), H(X), F(Y), H(Y1), 1), true, "q6k woa M=1");
    expect(v3::can_launch_q6k_xmx_strided_wo_a_hf(q, q6, V(W), H(X), nullptr, H(Y1), 8), true, "q6k woa hf-only");
    expect(v3::can_launch_q6k_xmx_strided_wo_a_hf(q, q8, V(W), H(X), F(Y), H(Y1), 1), false, "q6k woa type");
    expect(v3::can_launch_q6k_xmx_strided_wo_a_hf(q, q6, V(W + 16), H(X), F(Y), H(Y1), 1), false, "q6k woa W align");
    expect(v3::can_launch_q6k_xmx_strided_wo_a_hf(q, q6, V(W), H(X), F(Y), H(Y1), 1, 1024, 5120), false, "q6k woa K");
    expect(v3::try_launch_q6k_xmx_strided_wo_a_hf(q, q6, V(W), H(X), F(Y), H(Y1), 0), false, "q6k woa try M=0");
    // 3. Q8_0_P nt2
    expect(v3::can_launch_q8p_gemm_m8_nt2(q, q8, V(W), nullptr, H(X), F(Y), nullptr, 1, kEmbd, kOCat), true, "q8p wo_b");
    expect(v3::can_launch_q8p_gemm_m8_nt2(q, q8, V(W), F(X), nullptr, F(Y), H(Y1), 8, kEmbd, kFf), true, "q8p sh_down");
    expect(v3::can_launch_q8p_gemm_m8_nt2(q, q8, V(W), F(X), H(Y1), F(Y), nullptr, 1, kEmbd, kOCat), false,
           "q8p both X");
    expect(v3::can_launch_q8p_gemm_m8_nt2(q, q8, V(W), nullptr, nullptr, F(Y), nullptr, 1, kEmbd, kOCat), false,
           "q8p no X");
    expect(v3::can_launch_q8p_gemm_m8_nt2(q, q8, V(W), F(X), nullptr, nullptr, nullptr, 1, kEmbd, kOCat), false,
           "q8p no Y");
    expect(v3::can_launch_q8p_gemm_m8_nt2(q, q8, V(W), F(X), nullptr, F(Y), nullptr, 1, kEmbd - 16, kOCat), false,
           "q8p N%32");
    expect(v3::can_launch_q8p_gemm_m8_nt2(q, q8, V(W), F(X), nullptr, F(Y), nullptr, 1, kEmbd, 2112), false,
           "q8p K%256");
    expect(v3::can_launch_q8p_gemm_m8_nt2(q, q8, V(W), F(X), nullptr, F(Y), nullptr, 1, 4096, 512), false,
           "q8p split 8 not instantiated");
    expect(v3::can_launch_q8p_gemm_m8_nt2(ooo, q8, V(W), F(X), nullptr, F(Y), nullptr, 1, kEmbd, kOCat), false,
           "q8p ooo");
    expect(v3::can_launch_q8p_gemm_m8_nt2(q, q8, V(W), F(X), nullptr, F(X + 64), nullptr, 1, kEmbd, kOCat), false,
           "q8p Y aliases X");
    expect(v3::try_launch_q8p_gemm_m8_nt2(q, q8, V(W), F(X), nullptr, F(Y), nullptr, 9, kEmbd, kOCat), false,
           "q8p try M=9");
    // 4. Q6_K nt2
    expect(v3::can_launch_q6k_xmx_gemm_m8_nt2(q, q6, V(W), F(X), nullptr, F(Y), 1, kVocab, kEmbd), true, "q6k head");
    expect(v3::can_launch_q6k_xmx_gemm_m8_nt2(q, q6, V(W), nullptr, H(X), F(Y), 8, kEmbd, kOCat), true, "q6k wo_b");
    expect(v3::can_launch_q6k_xmx_gemm_m8_nt2(q, q6, V(W), F(X), nullptr, F(Y), 6, kEngramOut, kEngramIn), true,
           "q6k engram");
    expect(v3::can_launch_q6k_xmx_gemm_m8_nt2(q, q6, V(W), F(X), nullptr, F(Y), 1, 1024, 4096), false,
           "q6k split 16 rejected");
    expect(v3::can_launch_q6k_xmx_gemm_m8_nt2(q, uint32_t(GGML_Q5_K), V(W), F(X), nullptr, F(Y), 1, kEmbd, kOCat), false, "q6k type");
    expect(v3::can_launch_q6k_xmx_gemm_m8_nt2(q, q6, V(W + 8), F(X), nullptr, F(Y), 1, kEmbd, kOCat), false,
           "q6k W align");
    expect(v3::can_launch_q6k_xmx_gemm_m8_nt2(q, q6, V(W), F(X), nullptr, nullptr, 1, kEmbd, kOCat), false, "q6k no Y");
    expect(v3::try_launch_q6k_xmx_gemm_m8_nt2(q, q6, V(W), F(X), nullptr, F(Y), 9, kEmbd, kOCat), false, "q6k try M=9");
    // 5. dual shexp hf
    expect(v3::can_launch_q8p_dual_shexp_swiglu_hf(q, q8, q8, V(W), V(W1), F(X), H(Y), kLimit, 1), true, "shexp M=1");
    expect(v3::can_launch_q8p_dual_shexp_swiglu_hf(q, q8, q8, V(W), V(W1), F(X), H(Y), kLimit, 8), true, "shexp M=8");
    expect(v3::can_launch_q8p_dual_shexp_swiglu_hf(q, q8, q8, V(W), V(W1), F(X), H(Y), 0.0f, 1), false, "shexp L0");
    expect(v3::can_launch_q8p_dual_shexp_swiglu_hf(q, q8, q8, V(W), V(W1), F(X), H(Y),
                                                   std::numeric_limits<float>::quiet_NaN(), 1), false, "shexp NaN");
    expect(v3::can_launch_q8p_dual_shexp_swiglu_hf(q, q8, q8, V(W), V(W1), F(X), H(X), kLimit, 1), false,
           "shexp out aliases X");
    expect(v3::can_launch_q8p_dual_shexp_swiglu_hf(q, q8, q8, V(W), V(W1), F(X), H(Y + 32), kLimit, 1), false,
           "shexp out align");
    expect(v3::try_launch_q8p_dual_shexp_swiglu_hf(q, q8, q8, V(W), V(W1), F(X), H(Y), kLimit, 0), false,
           "shexp try M=0");
    q.wait_and_throw();
    totals.guards = size_t(n);
    std::printf("GUARDS checks=%d failures=0\n", n);
}

// ---------------------------------------------------------------------------------------------------------------------
// ABBA: A = shipped launches, B = v3, over the model's layer count with distinct (cold) weights per layer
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

// wo_a + wo_b stage (and the standalone wo_b N_TILES comparison for Q8_0_P).
void abba_woab(sycl::queue& q, bool q6, std::mt19937& rng) {
    const int S = q6 ? kQ6Layers : kQ8Layers;
    const size_t pa = kG * (q6 ? q6k_bytes(kOLora, kOIn) : q8p_bytes(kOLora, kOIn));
    const size_t pb = q6 ? q6k_bytes(kEmbd, kOCat) : q8p_bytes(kEmbd, kOCat);
    auto wa = dalloc<uint8_t>(q, S * pa), wb = dalloc<uint8_t>(q, S * pb);
    for (int s = 0; s < S; ++s) {
        for (int g = 0; g < kG; ++g)
            fill_w(q, q6, wa.get() + s * pa + g * (pa / kG), kOLora, kOIn, 0x1000u + s * 16 + g);
        fill_w(q, q6, wb.get() + s * pb, kEmbd, kOCat, 0x2000u + s);
    }
    const Halves xh = rand_halves(size_t(kRows) * kQDim, rng);
    auto x_hf = dalloc<hf>(q, size_t(kRows) * kQDim);
    auto x_f = dalloc<float>(q, size_t(kRows) * kQDim);
    upload(q, reinterpret_cast<uint16_t*>(x_hf.get()), xh);
    upload(q, x_f.get(), widen(xh));
    auto cat_a = dalloc<float>(q, size_t(kRows) * kOCat);
    auto cat_h = dalloc<hf>(q, size_t(kRows) * kOCat);
    const size_t z = size_t(kRows) * kEmbd;
    auto ya = dalloc<float>(q, S * z), yb = dalloc<float>(q, S * z);
    for (int M : kAbbaRows) {
        auto base = [&](int s) {
            base_wo_a(q, q6, wa.get() + s * pa, x_f.get(), cat_a.get(), M);
            base_gemm(q, q6, wb.get() + s * pb, cat_a.get(), ya.get() + s * z, kEmbd, kOCat, M);
        };
        auto fused = [&](int s) {
            new_wo_a(q, q6, wa.get() + s * pa, x_hf.get(), nullptr, cat_h.get(), M);
            new_gemm(q, q6, wb.get() + s * pb, nullptr, cat_h.get(), yb.get() + s * z, kEmbd, kOCat, M);
        };
        abba(q, q6 ? "woab_q6k_xmx" : "woab_q8p", M, S, 4, base, fused, [&] {
            for (int s = 0; s < S; ++s)
                exact(download(q, ya.get() + s * z, size_t(M) * kEmbd), download(q, yb.get() + s * z, size_t(M) * kEmbd),
                      "ABBA wo_a + wo_b");
        });
        if (!q6) {   // pure N_TILES = 1 -> 2 on wo_b, FP32 X on both sides
            auto b1 = [&](int s) { base_q8p(q, wb.get() + s * pb, cat_a.get(), ya.get() + s * z, kEmbd, kOCat, M); };
            auto b2 = [&](int s) { new_gemm(q, false, wb.get() + s * pb, cat_a.get(), nullptr, yb.get() + s * z,
                                            kEmbd, kOCat, M); };
            abba(q, "wo_b_nt2_f32_q8p", M, S, 4, b1, b2, [&] {
                for (int s = 0; s < S; ++s)
                    exact(download(q, ya.get() + s * z, size_t(M) * kEmbd),
                          download(q, yb.get() + s * z, size_t(M) * kEmbd), "ABBA wo_b nt2");
            });
        }
    }
}

void abba_shexp(sycl::queue& q, std::mt19937& rng) {
    const int S = kQ8Layers;
    const size_t pg = q8p_bytes(kFf, kEmbd), pd = q8p_bytes(kEmbd, kFf);
    auto wg = dalloc<uint8_t>(q, S * pg), wu = dalloc<uint8_t>(q, S * pg), wd = dalloc<uint8_t>(q, S * pd);
    for (int s = 0; s < S; ++s) {
        fill_q8p(q, wg.get() + s * pg, kFf, kEmbd, 0x3000u + s);
        fill_q8p(q, wu.get() + s * pg, kFf, kEmbd, 0x3800u + s);
        fill_q8p(q, wd.get() + s * pd, kEmbd, kFf, 0x4000u + s);
    }
    auto x = dalloc<float>(q, size_t(kRows) * kEmbd);
    upload(q, x.get(), rand_floats(size_t(kRows) * kEmbd, rng));
    auto a_f = dalloc<float>(q, size_t(kRows) * kFf);
    auto a_h = dalloc<hf>(q, size_t(kRows) * kFf);
    const size_t z = size_t(kRows) * kEmbd;
    auto ya = dalloc<float>(q, S * z), yb = dalloc<float>(q, S * z);
    for (int M : kAbbaRows) {
        auto base = [&](int s) {
            require(bal::try_launch_q8p_dual_shexp_swiglu(q, GGML_Q8_0_P, GGML_Q8_0_P, wg.get() + s * pg,
                                                          wu.get() + s * pg, x.get(), a_f.get(), kLimit, M),
                    "ABBA base shexp");
            base_q8p(q, wd.get() + s * pd, a_f.get(), ya.get() + s * z, kEmbd, kFf, M);
        };
        auto fused = [&](int s) {
            require(v3::try_launch_q8p_dual_shexp_swiglu_hf(q, GGML_Q8_0_P, GGML_Q8_0_P, wg.get() + s * pg,
                                                            wu.get() + s * pg, x.get(), a_h.get(), kLimit, M),
                    "ABBA v3 shexp");
            require(v3::try_launch_q8p_gemm_m8_nt2(q, GGML_Q8_0_P, wd.get() + s * pd, nullptr, a_h.get(),
                                                   yb.get() + s * z, nullptr, M, kEmbd, kFf), "ABBA v3 sh_down");
        };
        abba(q, "shexp_down_q8p", M, S, 4, base, fused, [&] {
            for (int s = 0; s < S; ++s)
                exact(download(q, ya.get() + s * z, size_t(M) * kEmbd), download(q, yb.get() + s * z, size_t(M) * kEmbd),
                      "ABBA shexp + sh_down");
        });
        auto b1 = [&](int s) { base_q8p(q, wd.get() + s * pd, a_f.get(), ya.get() + s * z, kEmbd, kFf, M); };
        auto b2 = [&](int s) { new_gemm(q, false, wd.get() + s * pd, a_f.get(), nullptr, yb.get() + s * z, kEmbd, kFf,
                                        M); };
        abba(q, "sh_down_nt2_f32_q8p", M, S, 4, b1, b2, [&] {
            for (int s = 0; s < S; ++s)
                exact(download(q, ya.get() + s * z, size_t(M) * kEmbd), download(q, yb.get() + s * z, size_t(M) * kEmbd),
                      "ABBA sh_down nt2");
        });
    }
}

// Single XMX-Q6_K projection over `slots` distinct weights (FP32 X both sides: output head / engram_kv inputs).
void abba_q6_gemm(sycl::queue& q, const char* family, int N, int K, int S, int passes, std::mt19937& rng) {
    const size_t pw = q6k_bytes(N, K);
    auto w = dalloc<uint8_t>(q, S * pw);
    for (int s = 0; s < S; ++s) fill_q6k_xmx(q, w.get() + s * pw, N, K, 0x5000u + s);
    auto x = dalloc<float>(q, size_t(kRows) * K);
    upload(q, x.get(), rand_floats(size_t(kRows) * K, rng));
    const size_t z = size_t(kRows) * N;
    auto ya = dalloc<float>(q, S * z), yb = dalloc<float>(q, S * z);
    for (int M : kAbbaRows) {
        auto base = [&](int s) { base_q6k(q, w.get() + s * pw, x.get(), ya.get() + s * z, N, K, M); };
        auto fused = [&](int s) { new_gemm(q, true, w.get() + s * pw, x.get(), nullptr, yb.get() + s * z, N, K, M); };
        abba(q, family, M, S, passes, base, fused, [&] {
            for (int s = 0; s < S; ++s)
                exact(download(q, ya.get() + s * z, size_t(M) * N), download(q, yb.get() + s * z, size_t(M) * N),
                      std::string("ABBA ") + family);
        });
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
    std::mt19937 rng(0x21716u);
    std::printf("CONFIG q8p wo_a=%d wo_b=%d sh_down=%d | q6k wo_a=%d wo_b=%d head=%d (shipped M>4 non-verify %d) "
                "engram=%d\n", v3::detail::q8p_wg_k(kOLora, kOIn), v3::detail::q8p_wg_k(kEmbd, kOCat),
                v3::detail::q8p_wg_k(kEmbd, kFf), v3::detail::q6k_wo_a_wg_k(kOLora, kOIn),
                v3::detail::q6k_wg_k(kEmbd, kOCat), v3::detail::q6k_wg_k(kVocab, kEmbd),
                dk::select_cfg(GGML_Q6_K, kVocab, kEmbd, 8).wg_k, v3::detail::q6k_wg_k(kEngramOut, kEngramIn));
    if (parity) {
        guards(q, dev);
        parity_woab(q, false, rng);
        parity_woab(q, true, rng);
        parity_shexp(q, rng);
        parity_gemm(q, false, "gemm_nt2_q8p_wo_b", kEmbd, kOCat, rng, 0xB1u);
        parity_gemm(q, false, "gemm_nt2_q8p_sh_down", kEmbd, kFf, rng, 0xB2u);
        parity_gemm(q, false, "gemm_nt2_q8p_4096x5120", 4096, kEmbd, rng, 0xB3u);
        parity_gemm(q, true, "gemm_nt2_q6k_wo_b", kEmbd, kOCat, rng, 0xB4u);
        parity_gemm(q, true, "gemm_nt2_q6k_output", kVocab, kEmbd, rng, 0xB5u);
        parity_gemm(q, true, "gemm_nt2_q6k_engram_kv", kEngramOut, kEngramIn, rng, 0xB6u);
        std::printf("GPU parity_cases=%zu exact_cases=%zu guards=%zu failures=0 chain_min_cos=%.9f "
                    "chain_max_abs=%.3e\n", totals.cases, totals.exact, totals.guards, totals.min_cos, totals.max_abs);
        std::fflush(stdout);
    }
    abba_woab(q, false, rng);
    abba_woab(q, true, rng);
    abba_shexp(q, rng);
    abba_q6_gemm(q, "output_q6k_xmx", kVocab, kEmbd, 1, 6, rng);
    abba_q6_gemm(q, "engram_kv_q6k_xmx", kEngramOut, kEngramIn, 2, 6, rng);
    q.wait_and_throw();
    std::printf("ABBA_DONE failures=0\n");
}

} // namespace

int main(int argc, char** argv) try {
    require(argc == 2 && (!std::strcmp(argv[1], "--gpu") || !std::strcmp(argv[1], "--gpu-abba")),
            "usage: test_dsv41_w21v_unsloth_bal_v3_gpu --gpu | --gpu-abba");
    gpu_main(!std::strcmp(argv[1], "--gpu"));
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL %s\n", e.what());
    return 1;
}
