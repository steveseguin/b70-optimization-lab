// Wave-21T Track A: physical Card-4 gate for deepseek41_unsloth_bal_decode.hpp (Balanced Unsloth DSV41 decode).
//
// Baselines are the shipped kernels exactly as the Balanced graph launches them for M <= 8 today:
//   Q8_0_P      project_dense -> q8p_dpas::launch_q8p_dpas_m8 -> launch_q8p_dpas_slice<RC, 1, select_wg_k(N, K), false>
//   XMX-Q6_K    project_dense -> launch_dense_dpas_m8 -> EsimdDenseQ6KDpasKernel<RC, select_cfg(Q6_K, N, K, M)>
//   wo_a        project_attn_out_dense: per group, M = 1 on contiguous views, M > 1 between the extract / insert copies
//               (xe2_dsv41_attn.hpp formulas, reproduced here)
//   QKV         two launches (attn_q_a, attn_kv) on the same x
//   shexp       gate, up, then dsv41::launch_dsv41_swiglu_clamp
// The shipped launchers are entered at the slice they dispatch to (the test asserts the shipped config selection), so
// the AOT image carries only the instantiations in use. xe2_gemv.hpp and the graph headers are deliberately absent.
//
// --gpu       guards, parity (M = 1..8, two input patterns, production shapes plus wo_a K = 1280 / 2560), ABBA
// --gpu-abba  ABBA only (second fresh process)
#include "deepseek41_unsloth_bal_decode.hpp"
#include "xe2_dsv41_moe.hpp"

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
#include <thread>
#include <vector>

namespace {
namespace bal = b70::dsv41_unsloth_bal;
namespace q8 = b70::q8p_dpas;
namespace dk = b70::dense_kquant_iq4xs_dpas;
using Bytes = std::vector<uint8_t>;
using Floats = std::vector<float>;
using Props = bal::detail::Props;
using b70::GGML_Q5_K;
using b70::GGML_Q6_K;
using b70::GGML_Q8_0;
using b70::GGML_Q8_0_P;

constexpr int kRows = 8;
constexpr float kLimit = 10.0f;
constexpr int kQ8Layers = 27, kQ6Layers = 13;   // Unsloth 1214 UD-IQ2_XXS: blocks 0..26 Q8_0, 27..39 Q6_K
constexpr std::array kAbbaRows{1, 4, 6, 8};

void require(bool ok, const std::string& what) {
    if (!ok) throw std::runtime_error(what);
}

// _Float16 is the RTE oracle (host sycl::half truncates subnormals).
float h2f(uint16_t h) { return float(std::bit_cast<_Float16>(h)); }
uint16_t f2h(float f) { return std::bit_cast<uint16_t>(static_cast<_Float16>(f)); }
double x_half(float x) { return double(static_cast<_Float16>(std::clamp(x, -65504.0f, 65504.0f))); }
uint16_t rd16(const uint8_t* p) {
    uint16_t v;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

// ---------------------------------------------------------------------------------------------------------------------
// Host data and the FP64 oracle
// ---------------------------------------------------------------------------------------------------------------------
// G consecutive Q8_0_P planes: [N, K] int8, then [N, K / 32] FP16 scales in [1/1024, 1/256].
Bytes q8p_planes(int G, int N, int K, std::mt19937& rng) {
    const size_t plane = bal::detail::q8p_plane_bytes(N, K), quants = size_t(N) * size_t(K);
    Bytes w(size_t(G) * plane);
    std::uniform_real_distribution<float> dist(1.0f / 1024.0f, 1.0f / 256.0f);
    for (int g = 0; g < G; ++g) {
        uint8_t* p = w.data() + size_t(g) * plane;
        for (size_t i = 0; i < quants; i += 4) {
            const uint32_t v = rng();
            std::memcpy(p + i, &v, sizeof(v));
        }
        for (size_t i = 0; i < quants / 32; ++i) {
            const uint16_t h = f2h(dist(rng));
            std::memcpy(p + quants + 2 * i, &h, sizeof(h));
        }
    }
    return w;
}

// Raw GGUF Q6_K rows: random ql / qh / int8 scales, d in [1/16384, 1/4096].
Bytes q6k_rows(int rows, int K, std::mt19937& rng) {
    Bytes w(size_t(rows) * size_t(K / 256) * 210u);
    std::uniform_real_distribution<float> dist(1.0f / 16384.0f, 1.0f / 4096.0f);
    for (size_t b = 0; b < w.size(); b += 210) {
        for (int i = 0; i < 208; i += 4) {
            const uint32_t v = rng();
            std::memcpy(w.data() + b + i, &v, sizeof(v));
        }
        const uint16_t d = f2h(dist(rng));
        std::memcpy(w.data() + b + 208, &d, sizeof(d));
    }
    return w;
}

void deq_q8p(const uint8_t* plane, int N, int K, int n, double* out) {
    const auto* q = reinterpret_cast<const int8_t*>(plane + size_t(n) * size_t(K));
    const uint8_t* d = plane + size_t(N) * size_t(K) + size_t(n) * size_t(K / 32) * 2u;
    for (int b = 0; b < K / 32; ++b) {
        const double s = h2f(rd16(d + 2 * b));
        for (int j = 0; j < 32; ++j) out[b * 32 + j] = s * q[b * 32 + j];
    }
}

// ggml dequantize_row_q6_K.
void deq_q6k(const uint8_t* row, int K, double* out) {
    for (int b = 0; b < K / 256; ++b) {
        const uint8_t* blk = row + size_t(b) * 210u;
        const uint8_t* ql = blk;
        const uint8_t* qh = blk + 128;
        const auto* sc = reinterpret_cast<const int8_t*>(blk + 192);
        const double d = h2f(rd16(blk + 208));
        double* y = out + b * 256;
        for (int h = 0; h < 2; ++h) {
            for (int l = 0; l < 32; ++l) {
                const int is = l / 16;
                const int q1 = ((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                const int q2 = ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                const int q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                const int q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                y[l] = d * sc[is] * q1;
                y[l + 32] = d * sc[is + 2] * q2;
                y[l + 64] = d * sc[is + 4] * q3;
                y[l + 96] = d * sc[is + 6] * q4;
            }
            y += 128;
            ql += 64;
            qh += 32;
            sc += 8;
        }
    }
}

enum Pattern { Random, Clamped };
const char* pattern_name(Pattern p) { return p == Random ? "random" : "clamped"; }

// Random: U(-1, 1). Clamped: U(-1, 1) with every 61st value beyond the FP16 range (the kernels clamp to +-65504).
Floats inputs(Pattern p, size_t count, std::mt19937& rng) {
    Floats x(count);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (size_t i = 0; i < count; ++i) {
        x[i] = dist(rng);
        if (p == Clamped && i % 61 == 7) x[i] = (x[i] < 0.0f ? -1.0f : 1.0f) * (70000.0f + 1.0e6f * std::fabs(x[i]));
    }
    return x;
}

// y[m, c] = sum_k w_c[k] * half(x[m, off(c) + k]) in FP64, and the magnitude sum_k |w_c[k] x[m, off(c) + k]|.
struct Ref {
    std::vector<double> y, mag;
    int width = 0;
};
template <class RowFn, class XOff>
Ref reference(int width, int K, const Floats& X, int x_pitch, RowFn row_fn, XOff x_off) {
    Ref r{std::vector<double>(size_t(kRows) * width), std::vector<double>(size_t(kRows) * width), width};
    std::vector<double> xd(X.size());
    for (size_t i = 0; i < X.size(); ++i) xd[i] = x_half(X[i]);
    constexpr int threads = 4;
    std::vector<std::thread> pool;
    for (int t = 0; t < threads; ++t) {
        pool.emplace_back([&, t] {
            std::vector<double> w(size_t(K), 0.0);
            for (int c = t; c < width; c += threads) {
                row_fn(c, w.data());
                for (int m = 0; m < kRows; ++m) {
                    const double* x = xd.data() + size_t(m) * size_t(x_pitch) + x_off(c);
                    double s = 0.0, a = 0.0;
                    for (int k = 0; k < K; ++k) {
                        const double p = w[size_t(k)] * x[k];
                        s += p;
                        a += std::fabs(p);
                    }
                    r.y[size_t(m) * width + c] = s;
                    r.mag[size_t(m) * width + c] = a;
                }
            }
        });
    }
    for (auto& th : pool) th.join();
    return r;
}

// ---------------------------------------------------------------------------------------------------------------------
// Device helpers
// ---------------------------------------------------------------------------------------------------------------------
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
// count runs of `per` FP16 values at base + s * stride + offset (Q8_0_P scale planes, XMX-Q6_K d fields).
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
void fill_q8p(sycl::queue& q, uint8_t* w, int G, int N, int K, uint32_t seed) {
    const size_t plane = bal::detail::q8p_plane_bytes(N, K), words = size_t(G) * plane / 4;
    q.parallel_for(flat(words), FillWords{{}, reinterpret_cast<uint32_t*>(w), words, seed});
    const size_t per = size_t(N) * size_t(K / 32);
    q.parallel_for(flat(per * G), FillHalves{{}, w, plane, size_t(N) * size_t(K), per, size_t(G),
                                             1.0f / 1024.0f, 1.0f / 256.0f, seed ^ 0x5bd1e995u});
}
void fill_q6k_xmx(sycl::queue& q, uint8_t* w, int G, int N, int K, uint32_t seed) {
    const size_t bytes = size_t(G) * bal::detail::q6k_plane_bytes(N, K), tiles = bytes / bal::detail::kQ6KTileBytes;
    q.parallel_for(flat(bytes / 4), FillWords{{}, reinterpret_cast<uint32_t*>(w), bytes / 4, seed});
    q.parallel_for(flat(tiles * 16), FillHalves{{}, w, bal::detail::kQ6KTileBytes, 3328u, 16u, tiles,
                                                1.0f / 16384.0f, 1.0f / 4096.0f, seed ^ 0x5bd1e995u});
}
void fill_x(sycl::queue& q, float* x, size_t n, std::mt19937& rng) {
    upload(q, x, inputs(Random, n, rng));
}

// ---------------------------------------------------------------------------------------------------------------------
// Baselines (shipped kernels, shipped geometry)
// ---------------------------------------------------------------------------------------------------------------------
void base_q8p(sycl::queue& q, const uint8_t* W, const float* X, float* Y, int N, int K, int M) {
    require(q8::can_launch_q8p_dpas_m8(q, GGML_Q8_0_P, W, X, Y, N, K, M), "baseline Q8_0_P guard");
    const auto* s = reinterpret_cast<const uint32_t*>(W + size_t(N) * size_t(K));
    auto run = [&]<int WK>() {
        const sycl::event ev = M <= 4
            ? q8::launch_q8p_dpas_slice<4, 1, WK, false>(q, W, s, X, Y, N, K, M, nullptr, false)
            : q8::launch_q8p_dpas_slice<8, 1, WK, false>(q, W, s, X, Y, N, K, M, nullptr, false);
        ::b70::prof_emit(ev);
    };
    switch (q8::select_wg_k(N, K)) {
        case 16: run.template operator()<16>(); break;
        case 20: run.template operator()<20>(); break;
        default: throw std::runtime_error("baseline Q8_0_P split not instantiated");
    }
}

template <int RC, int NT, int WN, int WK>
void q6_slice(sycl::queue& q, const uint8_t* W, const float* X, float* Y, int N, int K, int M) {
    const size_t g_n = (size_t(N / 16) + NT * WN - 1) / size_t(NT * WN);
    const sycl::nd_range<2> rng(sycl::range<2>(g_n * WN, size_t(WK)), sycl::range<2>(size_t(WN), size_t(WK)));
    ::b70::prof_emit(q.parallel_for(rng, dk::EsimdDenseQ6KDpasKernel<RC, NT, WN, WK>{W, X, Y, nullptr, N, K, M, false}));
}
void base_q6k(sycl::queue& q, const uint8_t* W, const float* X, float* Y, int N, int K, int M) {
    require(dk::is_dense_dpas_eligible(GGML_Q6_K, W, N, K) && bal::detail::aligned(X, 64) &&
            bal::detail::aligned(Y, 16), "baseline Q6_K guard");
    const auto c = dk::select_cfg(GGML_Q6_K, N, K, M);
    auto run = [&]<int NT, int WN, int WK>() {
        if (M <= 4) q6_slice<4, NT, WN, WK>(q, W, X, Y, N, K, M);
        else q6_slice<8, NT, WN, WK>(q, W, X, Y, N, K, M);
    };
    if (c.n_tiles == 1 && c.wg_n == 1 && c.wg_k == 16) run.template operator()<1, 1, 16>();
    else if (c.n_tiles == 2 && c.wg_n == 1 && c.wg_k == 4) run.template operator()<2, 1, 4>();
    else if (c.n_tiles == 1 && c.wg_n == 4 && c.wg_k == 2) run.template operator()<1, 4, 2>();
    else throw std::runtime_error("baseline Q6_K config not instantiated");
}

// dsv41_attn::extract_wo_a_group_in / insert_wo_a_group_out with width K / N and G groups.
struct ExtractGroup : Props {
    const float* attn;
    float* grp;
    size_t n;
    int K, G, g;
    void operator()(sycl::nd_item<1> it) const {
        const size_t i = it.get_global_linear_id();
        if (i < n) grp[i] = attn[(i / size_t(K) * size_t(G) + size_t(g)) * size_t(K) + i % size_t(K)];
    }
};
struct InsertGroup : Props {
    const float* grp;
    float* cat;
    size_t n;
    int N, G, g;
    void operator()(sycl::nd_item<1> it) const {
        const size_t i = it.get_global_linear_id();
        if (i < n) cat[(i / size_t(N) * size_t(G) + size_t(g)) * size_t(N) + i % size_t(N)] = grp[i];
    }
};

using ProjFn = void (*)(sycl::queue&, const uint8_t*, const float*, float*, int, int, int);
struct WoA {
    int N, K, G;
    size_t plane;
    float* grp_in;
    float* grp_out;
    void base(sycl::queue& q, ProjFn proj, const uint8_t* W, const float* attn, float* cat, int M) const {
        for (int g = 0; g < G; ++g) {
            const uint8_t* wg = W + size_t(g) * plane;
            if (M == 1) {
                proj(q, wg, attn + size_t(g) * K, cat + size_t(g) * N, N, K, 1);
                continue;
            }
            const size_t ni = size_t(M) * K, no = size_t(M) * N;
            q.parallel_for(flat(ni), ExtractGroup{{}, attn, grp_in, ni, K, G, g});
            proj(q, wg, grp_in, grp_out, N, K, M);
            q.parallel_for(flat(no), InsertGroup{{}, grp_out, cat, no, N, G, g});
        }
    }
};

// ---------------------------------------------------------------------------------------------------------------------
// Checks
// ---------------------------------------------------------------------------------------------------------------------
struct Totals {
    size_t cases = 0, exact = 0, deterministic = 0, invariant = 0, guards = 0;
    double max_abs_random = 0.0, max_norm = 0.0, swiglu_max_rel = 0.0, swiglu_max_abs_random = 0.0;
} totals;

// Reads kRows rows; rows < M must be finite (written), rows >= M must keep the 0xFF canary.
Floats capture(sycl::queue& q, const float* d, int width, int M, const char* what) {
    Floats h(size_t(kRows) * width);
    q.memcpy(h.data(), d, h.size() * sizeof(float)).wait_and_throw();
    for (size_t i = 0; i < h.size(); ++i) {
        const bool written = i < size_t(M) * width;
        if (written) require(std::isfinite(h[i]), std::string(what) + ": unwritten or nonfinite output");
        else require(std::bit_cast<uint32_t>(h[i]) == UINT32_MAX, std::string(what) + ": write past row M");
    }
    h.resize(size_t(M) * width);
    return h;
}
void canary(sycl::queue& q, float* d, int width) { q.memset(d, 0xFF, size_t(kRows) * width * sizeof(float)); }

void exact(const Floats& a, const Floats& b, const char* what) {
    require(a.size() == b.size(), "compare size");
    if (std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) != 0) {
        size_t bad = 0;
        for (size_t i = 0; i < a.size(); ++i) bad += std::bit_cast<uint32_t>(a[i]) != std::bit_cast<uint32_t>(b[i]);
        throw std::runtime_error(std::string(what) + ": 0-ULP mismatch in " + std::to_string(bad) + " floats");
    }
}

// FP64 oracle: normalized error |got - ref| / sum|w x| <= 1e-5 everywhere, |got - ref| <= 1e-3 on the unit pattern.
void vs_ref(const Floats& got, const Ref& ref, int col0, int width, int M, Pattern p, double& abs_out,
            double& norm_out, const char* what) {
    for (int m = 0; m < M; ++m)
        for (int c = 0; c < width; ++c) {
            const size_t ri = size_t(m) * ref.width + col0 + c;
            const double err = std::fabs(double(got[size_t(m) * width + c]) - ref.y[ri]);
            const double norm = err / std::max(ref.mag[ri], 1e-30);
            abs_out = std::max(abs_out, err);
            norm_out = std::max(norm_out, norm);
        }
    totals.max_norm = std::max(totals.max_norm, norm_out);
    if (p == Random) totals.max_abs_random = std::max(totals.max_abs_random, abs_out);
    require(norm_out <= 1e-5, std::string(what) + ": FP64 normalized error above 1e-5");
    require(p != Random || abs_out <= 1e-3, std::string(what) + ": FP64 max_abs_err above 1e-3");
}

double silu_clamp(double g, double u) {
    const double gc = std::min(g, double(kLimit)), uc = std::clamp(u, -double(kLimit), double(kLimit));
    return gc / (1.0 + std::exp(-gc)) * uc;
}

void report(const char* family, int K, Pattern p, int M, bool is_exact, double abs_err, double norm_err,
            double extra = 0.0) {
    ++totals.cases;
    totals.exact += is_exact;
    std::printf("PARITY family=%s K=%d pattern=%s M=%d exact_vs_base=%d max_abs_vs_fp64=%.3e max_norm_vs_fp64=%.3e "
                "swiglu_rel_vs_base=%.3e deterministic=1 row0_invariant=1 failures=0\n",
                family, K, pattern_name(p), M, int(is_exact), abs_err, norm_err, extra);
}

// ---------------------------------------------------------------------------------------------------------------------
// Parity
// ---------------------------------------------------------------------------------------------------------------------
template <bool Q6>
void parity_wo_a(sycl::queue& q, std::mt19937& rng, int K, bool both_patterns) {
    const char* family = Q6 ? "wo_a_q6k_xmx" : "wo_a_q8p";
    const int N = bal::kOLora, G = bal::kOGroups, width = G * N, x_pitch = G * K;
    const size_t plane = Q6 ? bal::detail::q6k_plane_bytes(N, K) : bal::detail::q8p_plane_bytes(N, K);
    const size_t rb = size_t(K / 256) * 210u;
    const Bytes host = Q6 ? q6k_rows(G * N, K, rng) : q8p_planes(G, N, K, rng);
    require(host.size() == size_t(G) * plane, "wo_a host size");
    auto w = dalloc<uint8_t>(q, host.size());
    upload(q, w.get(), host);
    if constexpr (Q6) {
        for (int g = 0; g < G; ++g)
            require(dk::repack_dense_to_xmx_gpu_inplace(q, GGML_Q6_K, w.get() + size_t(g) * plane, N, K),
                    "XMX-Q6_K repack");
    }
    auto x = dalloc<float>(q, size_t(kRows) * x_pitch);
    auto yb = dalloc<float>(q, size_t(kRows) * width), yf = dalloc<float>(q, size_t(kRows) * width);
    auto gi = dalloc<float>(q, size_t(kRows) * K), go = dalloc<float>(q, size_t(kRows) * N);
    const WoA woa{N, K, G, plane, gi.get(), go.get()};
    const ProjFn proj = Q6 ? base_q6k : base_q8p;
    auto fused = [&](float* y, int M) {
        const bool ok = Q6 ? bal::try_launch_q6k_xmx_strided_wo_a(q, GGML_Q6_K, w.get(), x.get(), y, M, N, K, G)
                           : bal::try_launch_q8p_strided_wo_a(q, GGML_Q8_0_P, w.get(), x.get(), y, M, N, K, G);
        require(ok, std::string(family) + ": fused launch declined");
    };
    auto row_fn = [&](int c, double* out) {
        const int g = c / N, n = c % N;
        if constexpr (Q6) deq_q6k(host.data() + (size_t(g) * N + n) * rb, K, out);
        else deq_q8p(host.data() + size_t(g) * plane, N, K, n, out);
    };
    auto x_off = [&](int c) { return size_t(c / N) * size_t(K); };
    for (Pattern p : {Random, Clamped}) {
        if (p == Clamped && !both_patterns) continue;
        const Floats xh = inputs(p, size_t(kRows) * x_pitch, rng);
        upload(q, x.get(), xh);
        const Ref ref = reference(width, K, xh, x_pitch, row_fn, x_off);
        Floats row0;
        for (int M = 1; M <= kRows; ++M) {
            canary(q, yb.get(), width);
            woa.base(q, proj, w.get(), x.get(), yb.get(), M);
            const Floats b = capture(q, yb.get(), width, M, family);
            canary(q, yf.get(), width);
            fused(yf.get(), M);
            const Floats f = capture(q, yf.get(), width, M, family);
            canary(q, yf.get(), width);
            fused(yf.get(), M);
            exact(f, capture(q, yf.get(), width, M, family), "fused determinism");
            ++totals.deterministic;
            exact(b, f, family);
            if (M == 1) row0 = f;
            exact(row0, Floats(f.begin(), f.begin() + width), "row 0 invariance across M");
            ++totals.invariant;
            double abs_err = 0.0, norm_err = 0.0;
            vs_ref(f, ref, 0, width, M, p, abs_err, norm_err, family);
            report(family, K, p, M, true, abs_err, norm_err);
        }
    }
}

void parity_qkv(sycl::queue& q, std::mt19937& rng) {
    const char* family = "dual_qkv_q8p";
    const int N0 = bal::kQLora, N1 = bal::kKvDim, K = bal::kEmbd;
    const Bytes h0 = q8p_planes(1, N0, K, rng), h1 = q8p_planes(1, N1, K, rng);
    auto w0 = dalloc<uint8_t>(q, h0.size()), w1 = dalloc<uint8_t>(q, h1.size());
    upload(q, w0.get(), h0);
    upload(q, w1.get(), h1);
    auto x = dalloc<float>(q, size_t(kRows) * K);
    auto b0 = dalloc<float>(q, size_t(kRows) * N0), b1 = dalloc<float>(q, size_t(kRows) * N1);
    auto f0 = dalloc<float>(q, size_t(kRows) * N0), f1 = dalloc<float>(q, size_t(kRows) * N1);
    auto row_fn = [&](int c, double* out) {
        if (c < N0) deq_q8p(h0.data(), N0, K, c, out);
        else deq_q8p(h1.data(), N1, K, c - N0, out);
    };
    auto x_off = [](int) { return size_t(0); };
    for (Pattern p : {Random, Clamped}) {
        const Floats xh = inputs(p, size_t(kRows) * K, rng);
        upload(q, x.get(), xh);
        const Ref ref = reference(N0 + N1, K, xh, K, row_fn, x_off);
        Floats row0a, row0b;
        for (int M = 1; M <= kRows; ++M) {
            canary(q, b0.get(), N0);
            canary(q, b1.get(), N1);
            base_q8p(q, w0.get(), x.get(), b0.get(), N0, K, M);
            base_q8p(q, w1.get(), x.get(), b1.get(), N1, K, M);
            const Floats ba = capture(q, b0.get(), N0, M, "qkv base qa"), bb = capture(q, b1.get(), N1, M, "qkv base kv");
            Floats fa, fb;
            for (int rep = 0; rep < 2; ++rep) {
                canary(q, f0.get(), N0);
                canary(q, f1.get(), N1);
                require(bal::try_launch_q8p_dual_qkv(q, GGML_Q8_0_P, GGML_Q8_0_P, w0.get(), w1.get(), x.get(), f0.get(),
                                                     f1.get(), M), "dual QKV launch declined");
                Floats ra = capture(q, f0.get(), N0, M, "qkv fused qa"), rb = capture(q, f1.get(), N1, M, "qkv fused kv");
                if (rep) {
                    exact(fa, ra, "dual QKV determinism");
                    exact(fb, rb, "dual QKV determinism");
                } else {
                    fa = std::move(ra);
                    fb = std::move(rb);
                }
            }
            ++totals.deterministic;
            exact(ba, fa, "dual_qkv qa vs separate launch");
            exact(bb, fb, "dual_qkv kv vs separate launch");
            if (M == 1) {
                row0a = fa;
                row0b = fb;
            }
            exact(row0a, Floats(fa.begin(), fa.begin() + N0), "qa row 0 invariance");
            exact(row0b, Floats(fb.begin(), fb.begin() + N1), "kv row 0 invariance");
            ++totals.invariant;
            double abs_err = 0.0, norm_err = 0.0;
            vs_ref(fa, ref, 0, N0, M, p, abs_err, norm_err, "dual_qkv qa");
            vs_ref(fb, ref, N0, N1, M, p, abs_err, norm_err, "dual_qkv kv");
            report(family, K, p, M, true, abs_err, norm_err);
        }
    }
}

void parity_shexp(sycl::queue& q, std::mt19937& rng) {
    const char* family = "dual_shexp_swiglu_q8p";
    const int N = bal::kFf, K = bal::kEmbd;
    const Bytes hg = q8p_planes(1, N, K, rng), hu = q8p_planes(1, N, K, rng);
    auto wg = dalloc<uint8_t>(q, hg.size()), wu = dalloc<uint8_t>(q, hu.size());
    upload(q, wg.get(), hg);
    upload(q, wu.get(), hu);
    auto x = dalloc<float>(q, size_t(kRows) * K);
    auto g = dalloc<float>(q, size_t(kRows) * N), u = dalloc<float>(q, size_t(kRows) * N);
    auto ab = dalloc<float>(q, size_t(kRows) * N), af = dalloc<float>(q, size_t(kRows) * N);
    auto row_fn = [&](int c, double* out) {
        if (c < N) deq_q8p(hg.data(), N, K, c, out);
        else deq_q8p(hu.data(), N, K, c - N, out);
    };
    auto x_off = [](int) { return size_t(0); };
    for (Pattern p : {Random, Clamped}) {
        const Floats xh = inputs(p, size_t(kRows) * K, rng);
        upload(q, x.get(), xh);
        const Ref ref = reference(2 * N, K, xh, K, row_fn, x_off);
        Floats row0;
        for (int M = 1; M <= kRows; ++M) {
            canary(q, ab.get(), N);
            base_q8p(q, wg.get(), x.get(), g.get(), N, K, M);
            base_q8p(q, wu.get(), x.get(), u.get(), N, K, M);
            b70::dsv41::launch_dsv41_swiglu_clamp(q, g.get(), u.get(), ab.get(), size_t(M) * N, kLimit);
            const Floats b = capture(q, ab.get(), N, M, "shexp base");
            Floats f;
            for (int rep = 0; rep < 2; ++rep) {
                canary(q, af.get(), N);
                require(bal::try_launch_q8p_dual_shexp_swiglu(q, GGML_Q8_0_P, GGML_Q8_0_P, wg.get(), wu.get(), x.get(),
                                                              af.get(), kLimit, M), "dual shexp launch declined");
                Floats r = capture(q, af.get(), N, M, "shexp fused");
                if (rep) exact(f, r, "dual shexp determinism");
                else f = std::move(r);
            }
            ++totals.deterministic;
            if (M == 1) row0 = f;
            exact(row0, Floats(f.begin(), f.begin() + N), "shexp row 0 invariance");
            ++totals.invariant;
            // vs the three shipped launches: identical projections, es::exp vs sycl::exp in the activation.
            double rel = 0.0;
            for (size_t i = 0; i < b.size(); ++i)
                rel = std::max(rel, std::fabs(double(f[i]) - double(b[i])) / std::max(1.0, std::fabs(double(b[i]))));
            require(rel <= 1e-5, "dual shexp vs separate launches above 1e-5 relative");
            totals.swiglu_max_rel = std::max(totals.swiglu_max_rel, rel);
            const bool is_exact = std::memcmp(b.data(), f.data(), b.size() * sizeof(float)) == 0;
            // vs FP64: propagate the projection bound through the clamp (|da/dg| <= 1.1 L, |da/du| <= L).
            double abs_err = 0.0, norm_err = 0.0;
            for (int m = 0; m < M; ++m)
                for (int c = 0; c < N; ++c) {
                    const size_t gi = size_t(m) * ref.width + c, ui = gi + N;
                    const double want = silu_clamp(ref.y[gi], ref.y[ui]);
                    const double err = std::fabs(double(f[size_t(m) * N + c]) - want);
                    const double tol = 1e-3 + 1.2e-5 * double(kLimit) * (ref.mag[gi] + ref.mag[ui]);
                    abs_err = std::max(abs_err, err);
                    norm_err = std::max(norm_err, err / tol);
                }
            require(norm_err <= 1.0, "dual shexp vs FP64 above the propagated bound");
            require(p != Random || abs_err <= 1e-3, "dual shexp FP64 max_abs_err above 1e-3");
            if (p == Random) totals.swiglu_max_abs_random = std::max(totals.swiglu_max_abs_random, abs_err);
            report(family, K, p, M, is_exact, abs_err, norm_err, rel);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Guards (predicates only; fake addresses are never dereferenced)
// ---------------------------------------------------------------------------------------------------------------------
void guards(sycl::queue& q, const sycl::device& dev) {
    sycl::queue ooo(dev);
    require(!ooo.is_in_order(), "default queue unexpectedly in-order");
    auto P = [](uintptr_t a) { return reinterpret_cast<void*>(a); };
    auto F = [](uintptr_t a) { return reinterpret_cast<float*>(a); };
    constexpr uintptr_t W = 0x100000000ull, W1 = 0x180000000ull, X = 0x200000000ull, Y = 0x300000000ull,
                        Y1 = 0x380000000ull;
    int n = 0;
    auto expect = [&](bool got, bool want, const char* what) {
        require(got == want, std::string("guard: ") + what);
        ++n;
    };
    const uint32_t q8p = GGML_Q8_0_P, q6k = GGML_Q6_K;
    // 1. Q8_0_P strided wo_a
    expect(bal::can_launch_q8p_strided_wo_a(q, q8p, P(W), F(X), F(Y), 1), true, "wo_a q8p production M=1");
    expect(bal::can_launch_q8p_strided_wo_a(q, q8p, P(W), F(X), F(Y), 8), true, "wo_a q8p production M=8");
    expect(bal::can_launch_q8p_strided_wo_a(q, q8p, P(W), F(X), F(Y), 8, 1024, 2560), true, "wo_a q8p K=2560");
    expect(bal::can_launch_q8p_strided_wo_a(q, q8p, P(W), F(X), F(Y), 8, 1024, 1280), true, "wo_a q8p K=1280");
    expect(bal::can_launch_q8p_strided_wo_a(ooo, q8p, P(W), F(X), F(Y), 1), false, "wo_a q8p out-of-order");
    expect(bal::can_launch_q8p_strided_wo_a(q, q8p, P(W), F(X), F(Y), 0), false, "wo_a q8p M=0");
    expect(bal::can_launch_q8p_strided_wo_a(q, q8p, P(W), F(X), F(Y), 9), false, "wo_a q8p M=9");
    expect(bal::can_launch_q8p_strided_wo_a(q, GGML_Q8_0, P(W), F(X), F(Y), 1), false, "wo_a raw Q8_0");
    expect(bal::can_launch_q8p_strided_wo_a(q, q8p, P(W + 32), F(X), F(Y), 1), false, "wo_a q8p W align");
    expect(bal::can_launch_q8p_strided_wo_a(q, q8p, P(W), F(X + 16), F(Y), 1), false, "wo_a q8p X align");
    expect(bal::can_launch_q8p_strided_wo_a(q, q8p, P(W), F(X), F(Y + 16), 1), false, "wo_a q8p Y align");
    expect(bal::can_launch_q8p_strided_wo_a(q, q8p, P(W), F(X), F(Y), 1, 1000), false, "wo_a q8p N%16");
    expect(bal::can_launch_q8p_strided_wo_a(q, q8p, P(W), F(X), F(Y), 1, 1024, 5376), false, "wo_a q8p split");
    expect(bal::can_launch_q8p_strided_wo_a(q, q8p, P(W), F(X), F(Y), 2, 1024, 4096, 8, 32752), false,
           "wo_a q8p short x pitch");
    expect(bal::can_launch_q8p_strided_wo_a(q, q8p, P(W), F(X), F(X), 1), false, "wo_a q8p Y aliases X");
    expect(bal::can_launch_q8p_strided_wo_a(q, q8p, P(W), F(X), F(W + 64), 1), false, "wo_a q8p Y aliases W");
    expect(bal::try_launch_q8p_strided_wo_a(q, q8p, P(W), F(X), F(Y), 9), false, "wo_a q8p try M=9");
    // 2. XMX-Q6_K strided wo_a
    expect(bal::can_launch_q6k_xmx_strided_wo_a(q, q6k, P(W), F(X), F(Y), 1), true, "wo_a q6k production M=1");
    expect(bal::can_launch_q6k_xmx_strided_wo_a(q, q6k, P(W), F(X), F(Y), 8), true, "wo_a q6k production M=8");
    expect(bal::can_launch_q6k_xmx_strided_wo_a(q, q6k, P(W), F(X), F(Y), 5, 1024, 2560), true, "wo_a q6k K=2560");
    expect(bal::can_launch_q6k_xmx_strided_wo_a(q, q6k, P(W), F(X), F(Y), 5, 1024, 1280), true, "wo_a q6k K=1280");
    expect(bal::can_launch_q6k_xmx_strided_wo_a(ooo, q6k, P(W), F(X), F(Y), 1), false, "wo_a q6k out-of-order");
    expect(bal::can_launch_q6k_xmx_strided_wo_a(q, GGML_Q5_K, P(W), F(X), F(Y), 1), false, "wo_a q6k Q5_K");
    expect(bal::can_launch_q6k_xmx_strided_wo_a(q, q6k, P(W + 8), F(X), F(Y), 1), false, "wo_a q6k W align");
    expect(bal::can_launch_q6k_xmx_strided_wo_a(q, q6k, P(W), F(X), F(Y), 9), false, "wo_a q6k M=9");
    expect(bal::can_launch_q6k_xmx_strided_wo_a(q, q6k, P(W), F(X), F(Y), 1, 65536, 4096, 1), false,
           "wo_a q6k split 1");
    expect(bal::can_launch_q6k_xmx_strided_wo_a(q, q6k, P(W), F(X), F(X + 4096), 1), false, "wo_a q6k Y aliases X");
    // 3. dual QKV
    expect(bal::can_launch_q8p_dual_qkv(q, q8p, q8p, P(W), P(W1), F(X), F(Y), F(Y1), 1), true, "qkv production M=1");
    expect(bal::can_launch_q8p_dual_qkv(q, q8p, q8p, P(W), P(W1), F(X), F(Y), F(Y1), 8), true, "qkv production M=8");
    expect(bal::can_launch_q8p_dual_qkv(ooo, q8p, q8p, P(W), P(W1), F(X), F(Y), F(Y1), 1), false, "qkv out-of-order");
    expect(bal::can_launch_q8p_dual_qkv(q, q8p, q6k, P(W), P(W1), F(X), F(Y), F(Y1), 1), false, "qkv mixed types");
    expect(bal::can_launch_q8p_dual_qkv(q, q8p, q8p, P(W), P(W1), F(X), F(Y), F(Y1), 1, 1280, 520), false,
           "qkv N1%16");
    expect(bal::can_launch_q8p_dual_qkv(q, q8p, q8p, P(W), P(W1), F(X), F(Y), F(Y1), 1, 1280, 512, 4096), false,
           "qkv split 16");
    expect(bal::can_launch_q8p_dual_qkv(q, q8p, q8p, P(W), P(W1), F(X), F(Y), F(Y + 1024), 2), false,
           "qkv Y1 aliases Y0");
    expect(bal::try_launch_q8p_dual_qkv(q, q8p, q8p, P(W), P(W1), F(X), F(Y), F(Y1), 0), false, "qkv try M=0");
    // 4. dual shexp + SwiGLU
    expect(bal::can_launch_q8p_dual_shexp_swiglu(q, q8p, q8p, P(W), P(W1), F(X), F(Y), kLimit, 1), true,
           "shexp production M=1");
    expect(bal::can_launch_q8p_dual_shexp_swiglu(q, q8p, q8p, P(W), P(W1), F(X), F(Y), kLimit, 8), true,
           "shexp production M=8");
    expect(bal::can_launch_q8p_dual_shexp_swiglu(ooo, q8p, q8p, P(W), P(W1), F(X), F(Y), kLimit, 1), false,
           "shexp out-of-order");
    expect(bal::can_launch_q8p_dual_shexp_swiglu(q, q8p, q8p, P(W), P(W1), F(X), F(Y), 0.0f, 1), false,
           "shexp limit 0");
    expect(bal::can_launch_q8p_dual_shexp_swiglu(q, q8p, q8p, P(W), P(W1), F(X), F(Y),
                                                 std::numeric_limits<float>::quiet_NaN(), 1), false, "shexp limit NaN");
    expect(bal::can_launch_q8p_dual_shexp_swiglu(q, q8p, q8p, P(W), P(W1), F(X), F(Y),
                                                 std::numeric_limits<float>::infinity(), 1), false, "shexp limit inf");
    expect(bal::can_launch_q8p_dual_shexp_swiglu(q, q8p, q8p, P(W), P(W1), F(X), F(Y), kLimit, 1, 2300), false,
           "shexp N%16");
    expect(bal::can_launch_q8p_dual_shexp_swiglu(q, q8p, q8p, P(W), P(W1), F(X), F(X), kLimit, 1), false,
           "shexp A aliases X");
    expect(bal::try_launch_q8p_dual_shexp_swiglu(q, q8p, q8p, P(W), P(W1), F(X), F(Y), kLimit, 9), false,
           "shexp try M=9");
    q.wait_and_throw();
    totals.guards = size_t(n);
    std::printf("GUARDS checks=%d failures=0\n", n);
}

// ---------------------------------------------------------------------------------------------------------------------
// ABBA: A = shipped separate launches, B = fused, over the model's layer count with distinct (cold) weights per layer
// ---------------------------------------------------------------------------------------------------------------------
template <class Base, class Fused, class Verify>
void abba(sycl::queue& q, const char* family, int M, int slots, Base base, Fused fused, Verify verify) {
    constexpr int passes = 4, reps = 3;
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

void abba_wo_a_q8p(sycl::queue& q, std::mt19937& rng) {
    const int N = bal::kOLora, K = bal::kOGroupIn, G = bal::kOGroups, width = G * N, S = kQ8Layers;
    const size_t plane = bal::detail::q8p_plane_bytes(N, K);
    auto w = dalloc<uint8_t>(q, size_t(S) * G * plane);
    for (int s = 0; s < S; ++s) fill_q8p(q, w.get() + size_t(s) * G * plane, G, N, K, 0x1000u + uint32_t(s));
    auto x = dalloc<float>(q, size_t(kRows) * G * K);
    fill_x(q, x.get(), size_t(kRows) * G * K, rng);
    auto ya = dalloc<float>(q, size_t(S) * kRows * width), yb = dalloc<float>(q, size_t(S) * kRows * width);
    auto gi = dalloc<float>(q, size_t(kRows) * K), go = dalloc<float>(q, size_t(kRows) * N);
    const WoA woa{N, K, G, plane, gi.get(), go.get()};
    for (int M : kAbbaRows) {
        auto ws = [&](int s) { return w.get() + size_t(s) * G * plane; };
        auto out = [&](float* y, int s) { return y + size_t(s) * kRows * width; };
        auto base = [&](int s) { woa.base(q, base_q8p, ws(s), x.get(), out(ya.get(), s), M); };
        auto fused = [&](int s) {
            require(bal::try_launch_q8p_strided_wo_a(q, GGML_Q8_0_P, ws(s), x.get(), out(yb.get(), s), M),
                    "wo_a q8p ABBA launch declined");
        };
        abba(q, "wo_a_q8p", M, S, base, fused, [&] {
            for (int s = 0; s < S; ++s) {
                Floats a(size_t(M) * width), b(size_t(M) * width);
                q.memcpy(a.data(), out(ya.get(), s), a.size() * sizeof(float));
                q.memcpy(b.data(), out(yb.get(), s), b.size() * sizeof(float)).wait_and_throw();
                exact(a, b, "wo_a q8p ABBA outputs");
            }
        });
    }
}

void abba_wo_a_q6k(sycl::queue& q, std::mt19937& rng) {
    const int N = bal::kOLora, K = bal::kOGroupIn, G = bal::kOGroups, width = G * N, S = kQ6Layers;
    const size_t plane = bal::detail::q6k_plane_bytes(N, K);
    auto w = dalloc<uint8_t>(q, size_t(S) * G * plane);
    for (int s = 0; s < S; ++s) fill_q6k_xmx(q, w.get() + size_t(s) * G * plane, G, N, K, 0x2000u + uint32_t(s));
    auto x = dalloc<float>(q, size_t(kRows) * G * K);
    fill_x(q, x.get(), size_t(kRows) * G * K, rng);
    auto ya = dalloc<float>(q, size_t(S) * kRows * width), yb = dalloc<float>(q, size_t(S) * kRows * width);
    auto gi = dalloc<float>(q, size_t(kRows) * K), go = dalloc<float>(q, size_t(kRows) * N);
    const WoA woa{N, K, G, plane, gi.get(), go.get()};
    for (int M : kAbbaRows) {
        auto ws = [&](int s) { return w.get() + size_t(s) * G * plane; };
        auto out = [&](float* y, int s) { return y + size_t(s) * kRows * width; };
        auto base = [&](int s) { woa.base(q, base_q6k, ws(s), x.get(), out(ya.get(), s), M); };
        auto fused = [&](int s) {
            require(bal::try_launch_q6k_xmx_strided_wo_a(q, GGML_Q6_K, ws(s), x.get(), out(yb.get(), s), M),
                    "wo_a q6k ABBA launch declined");
        };
        abba(q, "wo_a_q6k_xmx", M, S, base, fused, [&] {
            for (int s = 0; s < S; ++s) {
                Floats a(size_t(M) * width), b(size_t(M) * width);
                q.memcpy(a.data(), out(ya.get(), s), a.size() * sizeof(float));
                q.memcpy(b.data(), out(yb.get(), s), b.size() * sizeof(float)).wait_and_throw();
                exact(a, b, "wo_a q6k ABBA outputs");
            }
        });
    }
}

void abba_qkv(sycl::queue& q, std::mt19937& rng) {
    const int N0 = bal::kQLora, N1 = bal::kKvDim, K = bal::kEmbd, S = kQ8Layers;
    const size_t p0 = bal::detail::q8p_plane_bytes(N0, K), p1 = bal::detail::q8p_plane_bytes(N1, K);
    auto w0 = dalloc<uint8_t>(q, size_t(S) * p0), w1 = dalloc<uint8_t>(q, size_t(S) * p1);
    for (int s = 0; s < S; ++s) {
        fill_q8p(q, w0.get() + size_t(s) * p0, 1, N0, K, 0x3000u + uint32_t(s));
        fill_q8p(q, w1.get() + size_t(s) * p1, 1, N1, K, 0x3800u + uint32_t(s));
    }
    auto x = dalloc<float>(q, size_t(kRows) * K);
    fill_x(q, x.get(), size_t(kRows) * K, rng);
    const size_t z = size_t(kRows) * (N0 + N1);
    auto ya = dalloc<float>(q, size_t(S) * z), yb = dalloc<float>(q, size_t(S) * z);
    for (int M : kAbbaRows) {
        auto qa = [&](float* y, int s) { return y + size_t(s) * z; };
        auto kv = [&](float* y, int s) { return y + size_t(s) * z + size_t(kRows) * N0; };
        auto base = [&](int s) {
            base_q8p(q, w0.get() + size_t(s) * p0, x.get(), qa(ya.get(), s), N0, K, M);
            base_q8p(q, w1.get() + size_t(s) * p1, x.get(), kv(ya.get(), s), N1, K, M);
        };
        auto fused = [&](int s) {
            require(bal::try_launch_q8p_dual_qkv(q, GGML_Q8_0_P, GGML_Q8_0_P, w0.get() + size_t(s) * p0,
                                                 w1.get() + size_t(s) * p1, x.get(), qa(yb.get(), s), kv(yb.get(), s), M),
                    "dual QKV ABBA launch declined");
        };
        abba(q, "dual_qkv_q8p", M, S, base, fused, [&] {
            for (int s = 0; s < S; ++s) {
                Floats a(size_t(M) * N0), b(size_t(M) * N0), c(size_t(M) * N1), d(size_t(M) * N1);
                q.memcpy(a.data(), qa(ya.get(), s), a.size() * sizeof(float));
                q.memcpy(b.data(), qa(yb.get(), s), b.size() * sizeof(float));
                q.memcpy(c.data(), kv(ya.get(), s), c.size() * sizeof(float));
                q.memcpy(d.data(), kv(yb.get(), s), d.size() * sizeof(float)).wait_and_throw();
                exact(a, b, "dual QKV ABBA qa");
                exact(c, d, "dual QKV ABBA kv");
            }
        });
    }
}

void abba_shexp(sycl::queue& q, std::mt19937& rng) {
    const int N = bal::kFf, K = bal::kEmbd, S = kQ8Layers;
    const size_t p = bal::detail::q8p_plane_bytes(N, K);
    auto wg = dalloc<uint8_t>(q, size_t(S) * p), wu = dalloc<uint8_t>(q, size_t(S) * p);
    for (int s = 0; s < S; ++s) {
        fill_q8p(q, wg.get() + size_t(s) * p, 1, N, K, 0x4000u + uint32_t(s));
        fill_q8p(q, wu.get() + size_t(s) * p, 1, N, K, 0x4800u + uint32_t(s));
    }
    auto x = dalloc<float>(q, size_t(kRows) * K);
    fill_x(q, x.get(), size_t(kRows) * K, rng);
    const size_t z = size_t(kRows) * N;
    auto g = dalloc<float>(q, z), u = dalloc<float>(q, z);
    auto ya = dalloc<float>(q, size_t(S) * z), yb = dalloc<float>(q, size_t(S) * z);
    for (int M : kAbbaRows) {
        auto base = [&](int s) {
            base_q8p(q, wg.get() + size_t(s) * p, x.get(), g.get(), N, K, M);
            base_q8p(q, wu.get() + size_t(s) * p, x.get(), u.get(), N, K, M);
            b70::dsv41::launch_dsv41_swiglu_clamp(q, g.get(), u.get(), ya.get() + size_t(s) * z, size_t(M) * N, kLimit);
        };
        auto fused = [&](int s) {
            require(bal::try_launch_q8p_dual_shexp_swiglu(q, GGML_Q8_0_P, GGML_Q8_0_P, wg.get() + size_t(s) * p,
                                                          wu.get() + size_t(s) * p, x.get(), yb.get() + size_t(s) * z,
                                                          kLimit, M), "dual shexp ABBA launch declined");
        };
        abba(q, "dual_shexp_swiglu_q8p", M, S, base, fused, [&] {
            for (int s = 0; s < S; ++s) {
                Floats a(size_t(M) * N), b(size_t(M) * N);
                q.memcpy(a.data(), ya.get() + size_t(s) * z, a.size() * sizeof(float));
                q.memcpy(b.data(), yb.get() + size_t(s) * z, b.size() * sizeof(float)).wait_and_throw();
                for (size_t i = 0; i < a.size(); ++i)
                    require(std::isfinite(b[i]) &&
                            std::fabs(double(a[i]) - double(b[i])) <= 1e-5 * std::max(1.0, std::fabs(double(a[i]))),
                            "dual shexp ABBA outputs above 1e-5 relative");
            }
        });
    }
}

void gpu_main(bool parity) {
    const sycl::device dev{sycl::gpu_selector_v};
    const std::string pci = dev.get_info<sycl::ext::intel::info::device::pci_address>();
    require(dev.get_backend() == sycl::backend::ext_oneapi_level_zero && pci == "0000:a3:00.0" &&
            dev.get_info<sycl::info::device::name>().find("B70") != std::string::npos, "expected Card 4 B70 (a3)");
    const size_t free_bytes = dev.get_info<sycl::ext::intel::info::device::free_memory>();
    require(free_bytes >= (6ull << 30), "less than 6 GiB free on Card 4");
    std::printf("Card 4 PCI %s free_GiB=%.1f\n", pci.c_str(), double(free_bytes) / double(1ull << 30));
    sycl::queue q(dev, sycl::property::queue::in_order{});
    require(q.is_in_order(), "in-order queue");
    std::mt19937 rng(0x21714u);
    for (int M = 1; M <= kRows; ++M)
        std::printf("CONFIG M=%d RC=%d wo_a_q8p_wg_k=%d wo_a_q6k_wg_k=%d qkv_wg_k=%d/%d shexp_wg_k=%d\n", M,
                    M <= 4 ? 4 : 8, bal::detail::q8p_wg_k(bal::kOLora, bal::kOGroupIn),
                    bal::detail::q6k_wg_k(bal::kOLora, bal::kOGroupIn, M), q8::select_wg_k(bal::kQLora, bal::kEmbd),
                    q8::select_wg_k(bal::kKvDim, bal::kEmbd), q8::select_wg_k(bal::kFf, bal::kEmbd));
    if (parity) {
        guards(q, dev);
        parity_wo_a<false>(q, rng, bal::kOGroupIn, true);
        parity_wo_a<false>(q, rng, 2560, false);
        parity_wo_a<false>(q, rng, 1280, false);
        parity_wo_a<true>(q, rng, bal::kOGroupIn, true);
        parity_wo_a<true>(q, rng, 2560, false);
        parity_wo_a<true>(q, rng, 1280, false);
        parity_qkv(q, rng);
        parity_shexp(q, rng);
        std::printf("GPU parity_cases=%zu exact_cases=%zu deterministic_cases=%zu row0_invariant_cases=%zu "
                    "guards=%zu failures=0 max_abs_vs_fp64_random=%.3e max_norm_vs_fp64=%.3e "
                    "swiglu_max_abs_vs_fp64_random=%.3e swiglu_max_rel_vs_base=%.3e\n",
                    totals.cases, totals.exact, totals.deterministic, totals.invariant, totals.guards,
                    totals.max_abs_random, totals.max_norm, totals.swiglu_max_abs_random, totals.swiglu_max_rel);
        std::fflush(stdout);
    }
    abba_wo_a_q8p(q, rng);
    abba_wo_a_q6k(q, rng);
    abba_qkv(q, rng);
    abba_shexp(q, rng);
    q.wait_and_throw();
    std::printf("ABBA_DONE failures=0\n");
}

} // namespace

int main(int argc, char** argv) try {
    require(argc == 2 && (!std::strcmp(argv[1], "--gpu") || !std::strcmp(argv[1], "--gpu-abba")),
            "usage: test_dsv41_w21t_unsloth_bal_decode_gpu --gpu | --gpu-abba");
    gpu_main(!std::strcmp(argv[1], "--gpu"));
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL %s\n", e.what());
    return 1;
}
