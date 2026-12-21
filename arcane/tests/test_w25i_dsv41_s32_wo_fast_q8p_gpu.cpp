// Wave-25I Track A: Card-4 cold-DRAM ABBA + FP32-reference parity for DeepSeek-V4.1-Flash-1214 UD-IQ2_XXS Balanced
// Q8_0_P dense projections at wide-decode M = 17, 24, 32 (blocks 0..26). Arms per shape:
//   m8x4  : shipped Balanced M8 kernels, one launch per 8-row slice (3-4 weight reads)
//   m16x2 : Wave-25H chunks, rows [0,16) on the M16 kernel and [16,M) on M16 (9..16 rows) or M8 (1..8 rows)
//   fast  : one weight read, the Balanced prefill FP16-XMX kernels the graph runs at M >= 33
// Production kernels that live in the monolithic headers are copied verbatim into a generated header at build time
// (EsimdXmxQ8PFp16Kernel from xe2_gemv.hpp, EsimdDsv41Q8PFp16GroupedWoAKernel + PackF32ToFp16Kernel from
// deepseek41_prefill_fast.hpp) so this TU never includes those headers:
//
//   G=/mnt/fast-ai/tmp/w25i_a; X(){ awk -v p="$2" 'BEGIN{f=0}{if(!f&&$0~p){f=1;print prev}if(f){print;o=gsub(/\{/,"{");
//     c=gsub(/\}/,"}");d+=o-c;if(o)s=1;if(s&&d==0)exit}prev=$0}' "$1"; }
//   { echo '#pragma once'; echo 'namespace b70::w25i_x {';
//     X arcane/include/kernels/dpas/xe2_gemv.hpp '^struct EsimdXmxQ8PFp16Kernel \{';
//     X arcane/src/models/deepseek41_prefill_fast.hpp '^struct EsimdDsv41Q8PFp16GroupedWoAKernel \{';
//     X arcane/src/models/deepseek41_prefill_fast.hpp '^struct PackF32ToFp16Kernel \{'; echo '}'; } > $G/w25i_x.hpp
//   icpx -std=c++20 -O2 -Wall -Wextra <arcane include -I list> -Iarcane/src/models -I$G -fsycl -fp-model=precise
//     -ffp-contract=off -fsycl-targets=spir64_gen -Xs "-device bmg-g31" tests/<this>.cpp -o $G/w25i_gpu
//   ONEAPI_DEVICE_SELECTOR=level_zero:4 ZE_ENABLE_PCI_ID_DEVICE_ORDER=1 $G/w25i_gpu   (refuses any card but a3:00.0)
#include "deepseek41_unsloth_bal_m16.hpp"
#include "deepseek41_q8p_prefill_fast.hpp"
#include "w25i_x.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {
namespace bal = b70::dsv41_unsloth_bal;
namespace v3 = b70::dsv41_unsloth_bal_v3;
namespace m16 = b70::dsv41_unsloth_bal_m16;
namespace qpf = b70::dsv41_q8p_pf;
namespace xx = b70::w25i_x;
using hf = sycl::half;
using b70::GGML_Q8_0_P;

constexpr int kRows = 32, kEmbd = 5120, kQLora = 1280, kKvDim = 512, kFf = 2304;
constexpr int kOGroups = 8, kOLora = 1024, kOGroupIn = 4096, kQDim = 32768, kOCat = 8192;
constexpr float kLimit = 10.0f;
constexpr std::array kMs{17, 24, 32};
constexpr size_t kColdBytes = 256ull << 20;   // rotate >= 256 MiB of distinct weights per sample (B70 L2 is far smaller)
constexpr double kRelL2Max = 5e-3;

void require(bool ok, const std::string& what) { if (!ok) throw std::runtime_error(what); }
uint16_t f2h(float f) { return std::bit_cast<uint16_t>(static_cast<_Float16>(f)); }
float h2f(uint16_t h) { return float(std::bit_cast<_Float16>(h)); }

struct Free { sycl::queue* q; void operator()(void* p) const { if (p) sycl::free(p, *q); } };
template <class T> using DPtr = std::unique_ptr<T, Free>;
template <class T> DPtr<T> dalloc(sycl::queue& q, size_t n) {
    T* p = static_cast<T*>(sycl::aligned_alloc_device(256, std::max<size_t>(n, 1) * sizeof(T), q));
    require(p != nullptr, "device allocation");
    return DPtr<T>(p, Free{&q});
}
template <class T> void upload(sycl::queue& q, T* d, const std::vector<T>& h) {
    q.memcpy(d, h.data(), h.size() * sizeof(T)).wait_and_throw();
}
template <class T> std::vector<T> download(sycl::queue& q, const T* s, size_t n) {
    std::vector<T> h(n);
    q.memcpy(h.data(), s, n * sizeof(T)).wait_and_throw();
    return h;
}
inline uint32_t mix32(uint32_t x) {
    x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
    return x;
}
struct Props : bal::detail::Props {};
struct FillWords : Props {
    uint32_t* w; size_t n; uint32_t seed;
    void operator()(sycl::nd_item<1> it) const {
        const size_t i = it.get_global_linear_id();
        if (i < n) w[i] = mix32(uint32_t(i) * 0x9E3779B9u ^ seed ^ uint32_t(i >> 32));
    }
};
struct FillHalves : Props {
    uint8_t* base; size_t stride, offset, per, count; float lo, hi; uint32_t seed;
    void operator()(sycl::nd_item<1> it) const {
        const size_t i = it.get_global_linear_id();
        if (i >= per * count) return;
        const size_t s = i / per, j = i - s * per;
        const float u = float(mix32(uint32_t(i) ^ seed) & 0xFFFFu) * (1.0f / 65536.0f);
        *reinterpret_cast<hf*>(base + s * stride + offset + 2 * j) = hf(lo + (hi - lo) * u);
    }
};
inline sycl::nd_range<1> flat(size_t n) { return {(n + 255) / 256 * 256, 256}; }
// G planar Q8_0_P planes [int8 N x K | half d N x K/32], back to back.
void fill_q8p(sycl::queue& q, uint8_t* w, int G, int N, int K, uint32_t seed) {
    const size_t plane = bal::detail::q8p_plane_bytes(N, K), words = size_t(G) * plane / 4;
    q.parallel_for(flat(words), FillWords{{}, reinterpret_cast<uint32_t*>(w), words, seed});
    const size_t per = size_t(N) * size_t(K / 32);
    q.parallel_for(flat(per * G), FillHalves{{}, w, plane, size_t(N) * size_t(K), per, size_t(G),
                                             1.0f / 1024.0f, 1.0f / 256.0f, seed ^ 0x5bd1e995u});
}
// FP16-representable inputs: the FP32 and FP16 arms see identical values.
std::vector<float> rand_inputs(size_t n, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> d(-1.0f, 1.0f);
    std::vector<float> x(n);
    for (auto& v : x) v = h2f(f2h(d(rng)));
    return x;
}
std::vector<uint16_t> to_half(const std::vector<float>& f) {
    std::vector<uint16_t> h(f.size());
    for (size_t i = 0; i < f.size(); ++i) h[i] = f2h(f[i]);
    return h;
}

// ---------------------------------------------------------------------------------------------------------------------
// FP32 (double-accumulated) reference on a sampled column subset: y[m][n] = sum_k int8 * d * x[m][x_off + k].
// ---------------------------------------------------------------------------------------------------------------------
struct HostPlane {
    std::vector<int8_t> q; std::vector<uint16_t> d; int N, K;
    float w(int n, int k) const { return float(q[size_t(n) * K + k]) * h2f(d[size_t(n) * (K / 32) + k / 32]); }
};
HostPlane host_plane(sycl::queue& q, const uint8_t* W, int N, int K) {
    HostPlane p{download(q, reinterpret_cast<const int8_t*>(W), size_t(N) * K),
                download(q, reinterpret_cast<const uint16_t*>(W + size_t(N) * K), size_t(N) * (K / 32)), N, K};
    return p;
}
double dot_ref(const HostPlane& p, int n, const float* x) {
    double s = 0.0;
    for (int k = 0; k < p.K; ++k) s += double(p.w(n, k)) * double(x[k]);
    return s;
}
std::vector<int> sample_cols(int N) {
    std::vector<int> c;
    for (int n = 0; n < N; n += 37) c.push_back(n);
    c.push_back(N - 1);
    return c;
}
struct Err { double max_abs = 0, rel_l2 = 0; size_t nonfinite = 0; };
template <class Get>
Err compare(int M, const std::vector<int>& cols, const std::vector<double>& ref, Get&& got) {
    Err e;
    double num = 0, den = 0;
    for (int m = 0; m < M; ++m)
        for (size_t j = 0; j < cols.size(); ++j) {
            const double r = ref[size_t(m) * cols.size() + j], g = got(m, cols[j]);
            if (!std::isfinite(g)) { ++e.nonfinite; continue; }
            e.max_abs = std::max(e.max_abs, std::fabs(g - r));
            num += (g - r) * (g - r);
            den += r * r;
        }
    e.rel_l2 = std::sqrt(num / std::max(den, 1e-300));
    return e;
}
size_t g_parity = 0;
void report(const char* shape, const char* arm, int M, const Err& e) {
    std::printf("PARITY shape=%s arm=%s M=%d max_abs=%.4e relL2=%.4e nonfinite=%zu\n", shape, arm, M, e.max_abs,
                e.rel_l2, e.nonfinite);
    std::fflush(stdout);
    require(e.nonfinite == 0 && e.rel_l2 < kRelL2Max, std::string(shape) + "/" + arm + ": parity vs FP32 failed");
    ++g_parity;
}

// ---------------------------------------------------------------------------------------------------------------------
// Arms. "chunks" = Wave-25H: rows [0,16) on M16, tail on M16 (>= 9 rows) or M8.
// ---------------------------------------------------------------------------------------------------------------------
template <class F> void slices8(int M, F&& f) { for (int r = 0; r < M; r += 8) f(r, std::min(8, M - r)); }
template <class F> void chunks16(int M, F&& f) { f(0, 16); f(16, M - 16); }
void ok(bool b, const char* what) { require(b, std::string(what) + " declined"); }

// Fast dense FP16-in GEMM: launch_dsv41_q8p_fp16_prepacked's two geometries, verbatim kernel.
void fast_gemm(sycl::queue& q, const uint8_t* W, const hf* P, float* Y, int N, int K, int M) {
    if (N < 1024) {
        const int Mpad = (M + 15) / 16 * 16;
        q.parallel_for(sycl::nd_range<2>({size_t((N + 63) / 64) * 4, size_t(Mpad / 16)}, {4, 1}),
                       xx::EsimdXmxQ8PFp16Kernel<2, 4, false>{W, P, Y, nullptr, N, K, M, 1, false});
    } else {
        const int Mpad = (M + 31) / 32 * 32;
        q.parallel_for(sycl::nd_range<2>({size_t((N + 127) / 128) * 8, size_t(Mpad / 32)}, {8, 1}),
                       xx::EsimdXmxQ8PFp16Kernel<4, 8, false>{W, P, Y, nullptr, N, K, M, 1, false});
    }
}
void pack_hf(sycl::queue& q, const float* src, hf* dst, size_t n) {
    q.parallel_for(sycl::nd_range<1>(((n + 4095) / 4096) * 128, 128), xx::PackF32ToFp16Kernel{src, dst, n});
}

// wo_a grouped: X FP16 [M, 32768] -> cat FP16 [M, 8192].
void woa_m8(sycl::queue& q, const uint8_t* W, const hf* X, hf* Y, int M) {
    slices8(M, [&](int r, int n) {
        ok(v3::try_launch_q8p_strided_wo_a_hf(q, GGML_Q8_0_P, W, X + size_t(r) * kQDim, nullptr,
                                              Y + size_t(r) * kOCat, n), "M8 wo_a");
    });
}
void woa_m16(sycl::queue& q, const uint8_t* W, const hf* X, hf* Y, int M) {
    chunks16(M, [&](int r, int n) {
        if (n >= 9) ok(m16::try_launch_q8p_strided_wo_a_m16_hf(q, GGML_Q8_0_P, W, nullptr, X + size_t(r) * kQDim,
                                                               nullptr, Y + size_t(r) * kOCat, n), "M16 wo_a");
        else ok(v3::try_launch_q8p_strided_wo_a_hf(q, GGML_Q8_0_P, W, X + size_t(r) * kQDim, nullptr,
                                                   Y + size_t(r) * kOCat, n), "M8 wo_a tail");
    });
}
void woa_fast(sycl::queue& q, const uint8_t* W, const hf* X, hf* Y, int M) {
    q.parallel_for(sycl::nd_range<2>({8 * 8 * 8, (size_t(M) + 31) / 32}, {8, 1}),
                   xx::EsimdDsv41Q8PFp16GroupedWoAKernel<>{W, X, Y, M});
}
// Dense FP16-in GEMM (wo_b, sh_down): X FP16 [M, K] -> Y FP32 [M, N].
void gemm_m8(sycl::queue& q, const uint8_t* W, const hf* X, float* Y, int N, int K, int M) {
    slices8(M, [&](int r, int n) {
        ok(v3::try_launch_q8p_gemm_m8_nt2(q, GGML_Q8_0_P, W, nullptr, X + size_t(r) * K, Y + size_t(r) * N, nullptr,
                                          n, N, K), "M8 GEMM");
    });
}
void gemm_m16(sycl::queue& q, const uint8_t* W, const hf* X, float* Y, int N, int K, int M) {
    chunks16(M, [&](int r, int n) {
        if (n >= 9) ok(m16::try_launch_q8p_gemm_m16_nt2(q, GGML_Q8_0_P, W, nullptr, X + size_t(r) * K,
                                                        Y + size_t(r) * N, nullptr, n, N, K), "M16 GEMM");
        else ok(v3::try_launch_q8p_gemm_m8_nt2(q, GGML_Q8_0_P, W, nullptr, X + size_t(r) * K, Y + size_t(r) * N,
                                               nullptr, n, N, K), "M8 GEMM tail");
    });
}
// Dual QKV: X FP32 [M, 5120] -> qa [M, 1280], kv [M, 512]. fast packs X to FP16 first (graph: rk.attn).
void qkv_m8(sycl::queue& q, const uint8_t* W0, const uint8_t* W1, const float* X, hf*, float* Y0, float* Y1, int M) {
    slices8(M, [&](int r, int n) {
        ok(bal::try_launch_q8p_dual_qkv(q, GGML_Q8_0_P, GGML_Q8_0_P, W0, W1, X + size_t(r) * kEmbd,
                                        Y0 + size_t(r) * kQLora, Y1 + size_t(r) * kKvDim, n), "M8 QKV");
    });
}
void qkv_m16(sycl::queue& q, const uint8_t* W0, const uint8_t* W1, const float* X, hf*, float* Y0, float* Y1, int M) {
    chunks16(M, [&](int r, int n) {
        if (n >= 9) ok(m16::try_launch_q8p_dual_qkv_m16(q, GGML_Q8_0_P, GGML_Q8_0_P, W0, W1, X + size_t(r) * kEmbd,
                                                        Y0 + size_t(r) * kQLora, Y1 + size_t(r) * kKvDim, n), "M16 QKV");
        else ok(bal::try_launch_q8p_dual_qkv(q, GGML_Q8_0_P, GGML_Q8_0_P, W0, W1, X + size_t(r) * kEmbd,
                                             Y0 + size_t(r) * kQLora, Y1 + size_t(r) * kKvDim, n), "M8 QKV tail");
    });
}
void qkv_fast(sycl::queue& q, const uint8_t* W0, const uint8_t* W1, const float* X, hf* P, float* Y0, float* Y1,
              int M) {
    pack_hf(q, X, P, size_t(M) * kEmbd);
    ok(qpf::try_launch_q8p_fp16_dual_qkv(q, W0, W1, P, Y0, Y1, M), "fast QKV");
}
// wq_b + RoPE with per-row positions (wide step). m8/m16 read FP32 qr; fast reads the FP16 qr the fused
// q_a norm already writes (qr_hf_out), then a cs table from pos_dev and EsimdQ8PFp16WqbRopeKernel<4>.
void rope_m8(sycl::queue& q, const uint8_t* W, const float* X, const hf*, float* Y, float* cs, int M, const int32_t* pos) {
    slices8(M, [&](int r, int n) {
        ok(bal::try_launch_q8p_wqb_rope(q, GGML_Q8_0_P, W, X + size_t(r) * kQLora, Y + size_t(r) * kQDim,
                                        cs + size_t(r) * 64, n, 4096, 1, kQDim, kQLora, pos + r), "M8 wq_b");
    });
}
void rope_m16(sycl::queue& q, const uint8_t* W, const float* X, const hf*, float* Y, float* cs, int M, const int32_t* pos) {
    chunks16(M, [&](int r, int n) {
        if (n >= 9) ok(m16::try_launch_q8p_wqb_rope_m16(q, GGML_Q8_0_P, W, X + size_t(r) * kQLora,
                                                        Y + size_t(r) * kQDim, cs, n, 4096 + r, 1, kQDim, kQLora,
                                                        pos + r), "M16 wq_b");
        else ok(bal::try_launch_q8p_wqb_rope(q, GGML_Q8_0_P, W, X + size_t(r) * kQLora, Y + size_t(r) * kQDim, cs, n,
                                             4096 + r, 1, kQDim, kQLora, pos + r), "M8 wq_b tail");
    });
}
void rope_fast(sycl::queue& q, const uint8_t* W, const float*, const hf* P, float* Y, float* cs, int M, const int32_t* pos) {
    ok(bal::try_launch_rope_cs_table(q, cs, 4096, M, 1, pos), "cs table");
    q.parallel_for(qpf::detail::grid<4>(kQDim, M),
                   qpf::detail::EsimdQ8PFp16WqbRopeKernel<4>{{}, W, P, Y, cs, kQDim, kQLora, M, 0u});
}
// Shared expert gate/up/SwiGLU -> A FP16 [M, 2304] (+ sh_down timed as the wo_b-style GEMM above).
void sh_m8(sycl::queue& q, const uint8_t* Wg, const uint8_t* Wu, const float* X, const hf*, hf* A, int M) {
    slices8(M, [&](int r, int n) {
        ok(v3::try_launch_q8p_dual_shexp_swiglu_hf(q, GGML_Q8_0_P, GGML_Q8_0_P, Wg, Wu, X + size_t(r) * kEmbd,
                                                   A + size_t(r) * kFf, kLimit, n), "M8 shexp");
    });
}
void sh_m16(sycl::queue& q, const uint8_t* Wg, const uint8_t* Wu, const float* X, const hf*, hf* A, int M) {
    chunks16(M, [&](int r, int n) {
        if (n >= 9) ok(m16::try_launch_q8p_dual_shexp_swiglu_m16_hf(q, GGML_Q8_0_P, GGML_Q8_0_P, Wg, Wu,
                                                                    X + size_t(r) * kEmbd, A + size_t(r) * kFf,
                                                                    kLimit, n), "M16 shexp");
        else ok(v3::try_launch_q8p_dual_shexp_swiglu_hf(q, GGML_Q8_0_P, GGML_Q8_0_P, Wg, Wu, X + size_t(r) * kEmbd,
                                                        A + size_t(r) * kFf, kLimit, n), "M8 shexp tail");
    });
}
void sh_fast(sycl::queue& q, const uint8_t* Wg, const uint8_t* Wu, const float*, const hf* P, hf* A, int M) {
    ok(qpf::try_launch_q8p_fp16_dual_shexp_swiglu_f16(q, Wg, Wu, P, A, kLimit, M), "fast shexp");
}

// ---------------------------------------------------------------------------------------------------------------------
// Cold ABBA over three arms: order 0 1 2 2 1 0, twice; each sample walks `slots` distinct weight copies.
// ---------------------------------------------------------------------------------------------------------------------
template <class Fn> double sample_us(sycl::queue& q, int slots, Fn&& fn) {
    q.wait_and_throw();
    const auto t0 = std::chrono::steady_clock::now();
    for (int s = 0; s < slots; ++s) fn(s);
    q.wait_and_throw();
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / slots;
}
int cold_slots(size_t bytes) { return std::max(2, int((kColdBytes + bytes - 1) / bytes)); }
template <class A, class B, class C>
void abba3(sycl::queue& q, const char* shape, int M, int slots, size_t bytes, A&& a, B&& b, C&& c) {
    std::array<double, 3> t{};
    std::array<double, 3> lo{1e30, 1e30, 1e30}, hi{};
    for (int f = 0; f < 3; ++f) { a(f); b(f); c(f); }   // first-touch / JIT-free warm launch, not timed
    for (int rep = 0; rep < 2; ++rep) {
        std::array<double, 3> r{};
        r[0] += sample_us(q, slots, a); r[1] += sample_us(q, slots, b); r[2] += sample_us(q, slots, c);
        r[2] += sample_us(q, slots, c); r[1] += sample_us(q, slots, b); r[0] += sample_us(q, slots, a);
        for (int i = 0; i < 3; ++i) {
            t[i] += r[i] / 4.0;
            lo[i] = std::min(lo[i], r[i] / 2.0);
            hi[i] = std::max(hi[i], r[i] / 2.0);
        }
    }
    std::printf("ABBA shape=%s M=%d slots=%d rot_MiB=%.0f m8x4_us=%.2f m16x2_us=%.2f fast_us=%.2f "
                "fast_vs_m16=%.3fx fast_vs_m8=%.3fx m16_vs_m8=%.3fx spread_pct=%.1f/%.1f/%.1f\n",
                shape, M, slots, double(slots) * double(bytes) / double(1 << 20), t[0], t[1], t[2], t[1] / t[2],
                t[0] / t[2], t[0] / t[1], 100 * (hi[0] - lo[0]) / t[0], 100 * (hi[1] - lo[1]) / t[1],
                100 * (hi[2] - lo[2]) / t[2]);
    std::fflush(stdout);
}

// ---------------------------------------------------------------------------------------------------------------------
// Shapes.
// ---------------------------------------------------------------------------------------------------------------------
void run_woa(sycl::queue& q) {
    const size_t plane = bal::detail::q8p_plane_bytes(kOLora, kOGroupIn), bytes = kOGroups * plane;
    const int slots = cold_slots(bytes);
    auto w = dalloc<uint8_t>(q, slots * bytes);
    for (int s = 0; s < slots; ++s) fill_q8p(q, w.get() + s * bytes, kOGroups, kOLora, kOGroupIn, 0x100u + s);
    const auto xf = rand_inputs(size_t(kRows) * kQDim, 0x11u);
    auto x = dalloc<hf>(q, xf.size());
    upload(q, reinterpret_cast<uint16_t*>(x.get()), to_half(xf));
    auto y = dalloc<hf>(q, size_t(kRows) * kOCat);
    const auto cols = sample_cols(kOCat);
    std::vector<HostPlane> hp;
    for (int g = 0; g < kOGroups; ++g) hp.push_back(host_plane(q, w.get() + g * plane, kOLora, kOGroupIn));
    std::vector<double> ref(size_t(kRows) * cols.size());
    for (int m = 0; m < kRows; ++m)
        for (size_t j = 0; j < cols.size(); ++j) {
            const int g = cols[j] / kOLora;
            ref[m * cols.size() + j] = dot_ref(hp[g], cols[j] % kOLora, xf.data() + size_t(m) * kQDim + g * kOGroupIn);
        }
    using Fn = void (*)(sycl::queue&, const uint8_t*, const hf*, hf*, int);
    const std::array<std::pair<const char*, Fn>, 3> arms{{{"m8x4", woa_m8}, {"m16x2", woa_m16}, {"fast", woa_fast}}};
    for (int M : kMs) {
        for (auto [name, fn] : arms) {
            q.memset(y.get(), 0xFF, size_t(kRows) * kOCat * 2).wait();
            fn(q, w.get(), x.get(), y.get(), M);
            const auto h = download(q, reinterpret_cast<uint16_t*>(y.get()), size_t(kRows) * kOCat);
            report("wo_a_8x1024x4096_hf", name, M, compare(M, cols, ref, [&](int m, int n) {
                return double(h2f(h[size_t(m) * kOCat + n])); }));
        }
        auto arm = [&](Fn fn) { return [&, fn](int s) { fn(q, w.get() + s * bytes, x.get(), y.get(), M); }; };
        abba3(q, "wo_a_8x1024x4096_hf", M, slots, bytes, arm(woa_m8), arm(woa_m16), arm(woa_fast));
    }
}
void run_gemm(sycl::queue& q, const char* shape, int N, int K, uint32_t seed) {
    const size_t bytes = bal::detail::q8p_plane_bytes(N, K);
    const int slots = cold_slots(bytes);
    auto w = dalloc<uint8_t>(q, slots * bytes);
    for (int s = 0; s < slots; ++s) fill_q8p(q, w.get() + s * bytes, 1, N, K, seed + s);
    const auto xf = rand_inputs(size_t(kRows) * K, seed ^ 0x77u);
    auto x = dalloc<hf>(q, xf.size());
    upload(q, reinterpret_cast<uint16_t*>(x.get()), to_half(xf));
    auto y = dalloc<float>(q, size_t(kRows) * N);
    const auto cols = sample_cols(N);
    const HostPlane hp = host_plane(q, w.get(), N, K);
    std::vector<double> ref(size_t(kRows) * cols.size());
    for (int m = 0; m < kRows; ++m)
        for (size_t j = 0; j < cols.size(); ++j) ref[m * cols.size() + j] = dot_ref(hp, cols[j], xf.data() + size_t(m) * K);
    using Fn = void (*)(sycl::queue&, const uint8_t*, const hf*, float*, int, int, int);
    const std::array<std::pair<const char*, Fn>, 3> arms{{{"m8x4", gemm_m8}, {"m16x2", gemm_m16}, {"fast", fast_gemm}}};
    for (int M : kMs) {
        for (auto [name, fn] : arms) {
            q.memset(y.get(), 0xFF, size_t(kRows) * N * 4).wait();
            fn(q, w.get(), x.get(), y.get(), N, K, M);
            const auto h = download(q, y.get(), size_t(kRows) * N);
            report(shape, name, M, compare(M, cols, ref, [&](int m, int n) { return double(h[size_t(m) * N + n]); }));
        }
        auto arm = [&](Fn fn) { return [&, fn](int s) { fn(q, w.get() + s * bytes, x.get(), y.get(), N, K, M); }; };
        abba3(q, shape, M, slots, bytes, arm(gemm_m8), arm(gemm_m16), arm(fast_gemm));
    }
}
void run_qkv(sycl::queue& q) {
    const size_t b0 = bal::detail::q8p_plane_bytes(kQLora, kEmbd), b1 = bal::detail::q8p_plane_bytes(kKvDim, kEmbd);
    const int slots = cold_slots(b0 + b1);
    auto w0 = dalloc<uint8_t>(q, slots * b0), w1 = dalloc<uint8_t>(q, slots * b1);
    for (int s = 0; s < slots; ++s) {
        fill_q8p(q, w0.get() + s * b0, 1, kQLora, kEmbd, 0x200u + s);
        fill_q8p(q, w1.get() + s * b1, 1, kKvDim, kEmbd, 0x280u + s);
    }
    const auto xf = rand_inputs(size_t(kRows) * kEmbd, 0x22u);
    auto x = dalloc<float>(q, xf.size());
    upload(q, x.get(), xf);
    auto p = dalloc<hf>(q, xf.size());
    auto y0 = dalloc<float>(q, size_t(kRows) * kQLora), y1 = dalloc<float>(q, size_t(kRows) * kKvDim);
    const auto c0 = sample_cols(kQLora), c1 = sample_cols(kKvDim);
    const HostPlane h0 = host_plane(q, w0.get(), kQLora, kEmbd), h1 = host_plane(q, w1.get(), kKvDim, kEmbd);
    std::vector<double> r0(size_t(kRows) * c0.size()), r1(size_t(kRows) * c1.size());
    for (int m = 0; m < kRows; ++m) {
        for (size_t j = 0; j < c0.size(); ++j) r0[m * c0.size() + j] = dot_ref(h0, c0[j], xf.data() + size_t(m) * kEmbd);
        for (size_t j = 0; j < c1.size(); ++j) r1[m * c1.size() + j] = dot_ref(h1, c1[j], xf.data() + size_t(m) * kEmbd);
    }
    using Fn = void (*)(sycl::queue&, const uint8_t*, const uint8_t*, const float*, hf*, float*, float*, int);
    const std::array<std::pair<const char*, Fn>, 3> arms{{{"m8x4", qkv_m8}, {"m16x2", qkv_m16}, {"fast", qkv_fast}}};
    for (int M : kMs) {
        for (auto [name, fn] : arms) {
            q.memset(y0.get(), 0xFF, size_t(kRows) * kQLora * 4);
            q.memset(y1.get(), 0xFF, size_t(kRows) * kKvDim * 4).wait();
            fn(q, w0.get(), w1.get(), x.get(), p.get(), y0.get(), y1.get(), M);
            const auto g0 = download(q, y0.get(), size_t(kRows) * kQLora);
            const auto g1 = download(q, y1.get(), size_t(kRows) * kKvDim);
            report("qkv_wq_a_1280x5120", name, M, compare(M, c0, r0, [&](int m, int n) { return double(g0[size_t(m) * kQLora + n]); }));
            report("qkv_wkv_512x5120", name, M, compare(M, c1, r1, [&](int m, int n) { return double(g1[size_t(m) * kKvDim + n]); }));
        }
        auto arm = [&](Fn fn) {
            return [&, fn](int s) { fn(q, w0.get() + s * b0, w1.get() + s * b1, x.get(), p.get(), y0.get(), y1.get(), M); };
        };
        abba3(q, "qkv_dual_1792x5120", M, slots, b0 + b1, arm(qkv_m8), arm(qkv_m16), arm(qkv_fast));
    }
}
void run_rope(sycl::queue& q) {
    const size_t bytes = bal::detail::q8p_plane_bytes(kQDim, kQLora);
    const int slots = cold_slots(bytes);
    auto w = dalloc<uint8_t>(q, slots * bytes);
    for (int s = 0; s < slots; ++s) fill_q8p(q, w.get() + s * bytes, 1, kQDim, kQLora, 0x300u + s);
    const auto xf = rand_inputs(size_t(kRows) * kQLora, 0x33u);
    auto x = dalloc<float>(q, xf.size());
    auto xh = dalloc<hf>(q, xf.size());
    upload(q, x.get(), xf);
    upload(q, reinterpret_cast<uint16_t*>(xh.get()), to_half(xf));
    auto y = dalloc<float>(q, size_t(kRows) * kQDim);
    auto ym8 = dalloc<float>(q, size_t(kRows) * kQDim);
    auto cs = dalloc<float>(q, size_t(kRows) * 64);
    auto pos = dalloc<int32_t>(q, kRows);
    std::vector<int32_t> hpv(kRows);
    for (int m = 0; m < kRows; ++m) hpv[m] = 4096 + (m * 7 + 3) % kRows;   // wide step: per-row, non-monotonic
    upload(q, pos.get(), hpv);
    // Reference on unrotated columns (tiles 0..27 of each 512-wide head); rotated columns are cross-checked vs m8x4.
    std::vector<int> cols;
    for (int n : sample_cols(kQDim)) if ((n % 512) < 448) cols.push_back(n);
    const HostPlane hp = host_plane(q, w.get(), kQDim, kQLora);
    std::vector<double> ref(size_t(kRows) * cols.size());
    for (int m = 0; m < kRows; ++m)
        for (size_t j = 0; j < cols.size(); ++j) ref[m * cols.size() + j] = dot_ref(hp, cols[j], xf.data() + size_t(m) * kQLora);
    using Fn = void (*)(sycl::queue&, const uint8_t*, const float*, const hf*, float*, float*, int, const int32_t*);
    const std::array<std::pair<const char*, Fn>, 3> arms{{{"m8x4", rope_m8}, {"m16x2", rope_m16}, {"fast", rope_fast}}};
    for (int M : kMs) {
        rope_m8(q, w.get(), x.get(), xh.get(), ym8.get(), cs.get(), M, pos.get());
        const auto base = download(q, ym8.get(), size_t(M) * kQDim);
        for (auto [name, fn] : arms) {
            q.memset(y.get(), 0xFF, size_t(kRows) * kQDim * 4).wait();
            fn(q, w.get(), x.get(), xh.get(), y.get(), cs.get(), M, pos.get());
            const auto h = download(q, y.get(), size_t(kRows) * kQDim);
            report("wq_b_rope_32768x1280", name, M, compare(M, cols, ref, [&](int m, int n) { return double(h[size_t(m) * kQDim + n]); }));
            double num = 0, den = 0;   // all columns incl. RoPE vs the shipped M8 arm
            for (size_t i = 0; i < base.size(); ++i) {
                require(std::isfinite(h[i]), "wq_b nonfinite");
                num += (double(h[i]) - base[i]) * (double(h[i]) - base[i]);
                den += double(base[i]) * base[i];
            }
            std::printf("XCHECK shape=wq_b_rope_all_cols arm=%s M=%d relL2_vs_m8x4=%.4e\n", name, M, std::sqrt(num / den));
            require(std::sqrt(num / den) < kRelL2Max, "wq_b RoPE cross-check");
        }
        auto arm = [&](Fn fn) {
            return [&, fn](int s) { fn(q, w.get() + s * bytes, x.get(), xh.get(), y.get(), cs.get(), M, pos.get()); };
        };
        abba3(q, "wq_b_rope_32768x1280", M, slots, bytes, arm(rope_m8), arm(rope_m16), arm(rope_fast));
    }
}
void run_shexp(sycl::queue& q) {
    const size_t bytes = bal::detail::q8p_plane_bytes(kFf, kEmbd);
    const int slots = cold_slots(2 * bytes);
    auto wg = dalloc<uint8_t>(q, slots * bytes), wu = dalloc<uint8_t>(q, slots * bytes);
    for (int s = 0; s < slots; ++s) {
        fill_q8p(q, wg.get() + s * bytes, 1, kFf, kEmbd, 0x400u + s);
        fill_q8p(q, wu.get() + s * bytes, 1, kFf, kEmbd, 0x480u + s);
    }
    const auto xf = rand_inputs(size_t(kRows) * kEmbd, 0x44u);
    auto x = dalloc<float>(q, xf.size());
    auto xh = dalloc<hf>(q, xf.size());
    upload(q, x.get(), xf);
    upload(q, reinterpret_cast<uint16_t*>(xh.get()), to_half(xf));
    auto a = dalloc<hf>(q, size_t(kRows) * kFf);
    const auto cols = sample_cols(kFf);
    const HostPlane g = host_plane(q, wg.get(), kFf, kEmbd), u = host_plane(q, wu.get(), kFf, kEmbd);
    std::vector<double> ref(size_t(kRows) * cols.size());
    for (int m = 0; m < kRows; ++m)
        for (size_t j = 0; j < cols.size(); ++j) {
            const double gv = std::min(dot_ref(g, cols[j], xf.data() + size_t(m) * kEmbd), double(kLimit));
            const double uv = std::clamp(dot_ref(u, cols[j], xf.data() + size_t(m) * kEmbd), -double(kLimit), double(kLimit));
            ref[m * cols.size() + j] = gv / (1.0 + std::exp(-gv)) * uv;
        }
    using Fn = void (*)(sycl::queue&, const uint8_t*, const uint8_t*, const float*, const hf*, hf*, int);
    const std::array<std::pair<const char*, Fn>, 3> arms{{{"m8x4", sh_m8}, {"m16x2", sh_m16}, {"fast", sh_fast}}};
    for (int M : kMs) {
        for (auto [name, fn] : arms) {
            q.memset(a.get(), 0xFF, size_t(kRows) * kFf * 2).wait();
            fn(q, wg.get(), wu.get(), x.get(), xh.get(), a.get(), M);
            const auto h = download(q, reinterpret_cast<uint16_t*>(a.get()), size_t(kRows) * kFf);
            report("shexp_gate_up_swiglu_2x2304x5120", name, M,
                   compare(M, cols, ref, [&](int m, int n) { return double(h2f(h[size_t(m) * kFf + n])); }));
        }
        auto arm = [&](Fn fn) {
            return [&, fn](int s) { fn(q, wg.get() + s * bytes, wu.get() + s * bytes, x.get(), xh.get(), a.get(), M); };
        };
        abba3(q, "shexp_gate_up_swiglu_2x2304x5120", M, slots, 2 * bytes, arm(sh_m8), arm(sh_m16), arm(sh_fast));
    }
}

void gpu_main(const std::string& only) {
    const sycl::device dev{sycl::gpu_selector_v};
    const std::string pci = dev.get_info<sycl::ext::intel::info::device::pci_address>();
    require(dev.get_backend() == sycl::backend::ext_oneapi_level_zero && pci == "0000:a3:00.0" &&
            dev.get_info<sycl::info::device::name>().find("B70") != std::string::npos,
            "expected Card 4 B70 (PCI 0000:a3:00.0); set ONEAPI_DEVICE_SELECTOR=level_zero:4");
    const size_t free_bytes = dev.get_info<sycl::ext::intel::info::device::free_memory>();
    require(free_bytes >= (3ull << 30), "less than 3 GiB free on Card 4");
    sycl::queue q(dev, sycl::property::queue::in_order{});
    std::printf("W25I_DEVICE pci=%s free_GiB=%.2f\n", pci.c_str(), double(free_bytes) / double(1ull << 30));
    auto want = [&](const char* s) { return only.empty() || only == s; };
    if (want("wo_a")) run_woa(q);
    if (want("wo_b")) run_gemm(q, "wo_b_5120x8192_hf", kEmbd, kOCat, 0x500u);
    if (want("qkv")) run_qkv(q);
    if (want("wq_b")) run_rope(q);
    if (want("shexp")) run_shexp(q);
    if (want("sh_down")) run_gemm(q, "sh_down_5120x2304_hf", kEmbd, kFf, 0x600u);
    q.wait_and_throw();
    std::printf("W25I_S32_FAST_Q8P_GPU_PASS parity_cases=%zu failures=0\n", g_parity);
}
} // namespace

int main(int argc, char** argv) try {
    gpu_main(argc > 1 ? argv[1] : "");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL %s\n", e.what());
    return 1;
}
