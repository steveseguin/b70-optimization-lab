// Standalone decoupled Card-0 GPU test for Wave 4 (W75M5J):
// BMG-G31 FP16 FTZ probe, VNNI prepack bijection, raw 1P/2P GEMM + fused GELU parity,
// prepacked-QKV packing parity, and 5-resolution MiniCPM-o 5.5 ViT timing/VRAM checks.
//
// Includes ONLY models/minicpmo_vision.hpp (which brings device.hpp, gguf.hpp,
// kernels/dpas/xe2_vit_ops.hpp) plus <sycl/sycl.hpp> and std headers.
//
// Build (Card 0):
//   icpx -fsycl -fsycl-targets=intel_gpu_bmg_g31 -std=c++20 -O2 -Wall -Wextra -fno-fast-math -ffp-contract=off \
//        -Iarcane/include -Iarcane/include/runtime -Iarcane/include/loaders -Iarcane/src \
//        arcane/tests/test_minicpmo_vit_w75m5j_gpu.cpp \
//        -o /tmp/w75m5j/test_minicpmo_vit_w75m5j_gpu
//
// Run (Card 0):
//   ONEAPI_DEVICE_SELECTOR=level_zero:0 /tmp/w75m5j/test_minicpmo_vit_w75m5j_gpu \
//       --model <path-to>/MiniCPM-o-5_5-vision-F16.gguf

#include "models/minicpmo_vision.hpp"

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <limits>
#include <new>
#include <string>
#include <utility>
#include <vector>

namespace vit = b70::vit_xe2;
namespace mv = b70::minicpmo_vision;
using hf = vit::hf;

namespace b70::vit_w75m5j_test {

// Direct ESIMD FTZ probe: mirrors legacy Gemm<hf, false> tile geometry and K+=16 DPAS order.
// One work-item computes 8 tokens x 16 output channels with 4 accumulators:
//   y_1p  : legacy 1P (ah only)
//   y_2pu : legacy unscaled 2P (shared accumulator for ah and al = fp16(r))
//   y_2ps : Wave 4 scaled 2P with separate acc_h and acc_l, al_s = fp16(r * VIT_LO_SCALE)
struct FtzProbeKernel : vit::EsimdProps {
    const float* x;
    const hf* w_vnni;
    float* y_1p;
    float* y_2pu;
    float* y_2ps;
    int M, K, N;

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        namespace es = sycl::ext::intel::esimd;
        namespace esx = sycl::ext::intel::experimental::esimd;
        namespace xmx = sycl::ext::intel::esimd::xmx;

        const int n0 = int(it.get_global_id(0)) * 16;
        const int m0 = int(it.get_global_id(1)) * 8;
        if (n0 >= N || m0 >= M) return;

        es::simd<float, 128> acc_1p = 0.f, acc_2pu = 0.f, acc_h = 0.f, acc_l = 0.f;
        const unsigned xp = unsigned(K * sizeof(float)) - 1;
        for (int k = 0; k < K; k += 16) {
            auto a = esx::lsc_load_2d<float, 16, 8>(x, xp, M - 1, xp, k, m0);
            a = es::min<float>(es::max<float>(a, -65504.0f), 65504.0f);
            es::simd<hf, 128> ah = es::convert<hf>(a);
            const auto res = a - es::convert<float>(ah);
            es::simd<hf, 128> al_u = es::convert<hf>(res);
            es::simd<hf, 128> al_s = es::convert<hf>(res * vit::VIT_LO_SCALE);

            const size_t w_off = (size_t(n0 / 16) * size_t(K / 16) + size_t(k / 16)) * 256;
            es::simd<hf, 256> b = es::block_load<hf, 256>(w_vnni + w_off);

            acc_1p = xmx::dpas<8, 8, float>(acc_1p, b, ah);
            acc_2pu = xmx::dpas<8, 8, float>(acc_2pu, b, ah);
            acc_2pu = xmx::dpas<8, 8, float>(acc_2pu, b, al_u);
            acc_h = xmx::dpas<8, 8, float>(acc_h, b, ah);
            acc_l = xmx::dpas<8, 8, float>(acc_l, b, al_s);
        }

        es::simd<float, 128> acc_2ps = acc_h + acc_l * vit::VIT_INV_LO_SCALE;
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const size_t off = size_t(m0 + r) * size_t(N) + size_t(n0);
            es::block_store(y_1p + off, acc_1p.template select<16, 1>(r * 16).read());
            es::block_store(y_2pu + off, acc_2pu.template select<16, 1>(r * 16).read());
            es::block_store(y_2ps + off, acc_2ps.template select<16, 1>(r * 16).read());
        }
    }
};

}  // namespace b70::vit_w75m5j_test

namespace {

int g_checks = 0;
int g_fails = 0;

void check(bool ok, const char* what) {
    ++g_checks;
    if (!ok) {
        ++g_fails;
        std::fprintf(stderr, "FAIL: %s\n", what);
    }
}

struct Rng {
    uint64_t state;
    explicit Rng(uint64_t seed) : state(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
    uint64_t next() {
        uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    float uniform_signed() {
        const uint32_t r = static_cast<uint32_t>(next() >> 40);
        return 2.0f * (float(r) * (1.0f / 16777216.0f)) - 1.0f;
    }
    float approx_normal(float scale) {
        return (uniform_signed() + uniform_signed() + uniform_signed() + uniform_signed()) * (scale * 0.8660254f);
    }
};

template <typename T>
struct DevBuf {
    sycl::queue* q = nullptr;
    T* p = nullptr;
    size_t n = 0;

    DevBuf(sycl::queue& queue, size_t count) : q(&queue), n(count) {
        p = sycl::malloc_device<T>(count, queue);
        if (!p) throw std::bad_alloc();
    }
    ~DevBuf() {
        if (p) sycl::free(p, *q);
    }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;

    T* get() const { return p; }
    void upload(const T* src, size_t count = 0) {
        q->memcpy(p, src, (count ? count : n) * sizeof(T)).wait();
    }
    void download(T* dst, size_t count = 0) const {
        q->memcpy(dst, p, (count ? count : n) * sizeof(T)).wait();
    }
};

double median5(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

double elapsed_ms(const std::chrono::steady_clock::time_point& a,
                  const std::chrono::steady_clock::time_point& b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

// Exact [N/16][K/16][8][16][2] VNNI reference from row-major [N][K] FP16.
// Inner index inside a 256-half tile: (kk / 2) * 32 + c * 2 + (kk % 2).
std::vector<hf> ref_pack_vnni_f16(const std::vector<hf>& w, int N, int K) {
    const int nt_count = (N + 15) / 16, kt_count = (K + 15) / 16;
    std::vector<hf> out(size_t(nt_count) * size_t(kt_count) * 256, hf(0.0f));
    for (int nt = 0; nt < nt_count; ++nt) {
        for (int kt = 0; kt < kt_count; ++kt) {
            hf* tile = out.data() + (size_t(nt) * size_t(kt_count) + size_t(kt)) * 256;
            for (int c = 0; c < 16; ++c) {
                for (int kk = 0; kk < 16; ++kk) {
                    const int row = nt * 16 + c, col = kt * 16 + kk;
                    const size_t idx = size_t(kk / 2) * 32 + size_t(c) * 2 + size_t(kk % 2);
                    tile[idx] = (row < N && col < K) ? w[size_t(row) * size_t(K) + size_t(col)] : hf(0.0f);
                }
            }
        }
    }
    return out;
}

// Calls b70::vit_xe2::pack_vnni_strip_f16 on the whole [N][K] matrix.
void call_pack_vnni_strip_f16(const hf* src, hf* dst, int N, int K) {
    vit::pack_vnni_strip_f16(src, dst, N, K);
}

struct ErrStats {
    double max_abs = 0.0;
    double rel_l2 = 0.0;
};

ErrStats compute_err(const std::vector<double>& ref, const std::vector<float>& got) {
    ErrStats s{};
    double d2 = 0.0, r2 = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double d = double(got[i]) - ref[i];
        const double ad = std::fabs(d);
        if (ad > s.max_abs) s.max_abs = ad;
        d2 += d * d;
        r2 += ref[i] * ref[i];
    }
    s.rel_l2 = r2 > 0.0 ? std::sqrt(d2 / r2) : 0.0;
    return s;
}

double gelu_tanh_f64(double v) {
    return 0.5 * v * (1.0 + std::tanh(0.79788456080286535588 * (v + 0.044715 * v * v * v)));
}

// ---------------------------------------------------------------------------
// 1. test_ftz_probe
// ---------------------------------------------------------------------------
void test_ftz_probe(sycl::queue& q) {
    constexpr int M = 4096, K = 1152, N = 64;  // N = 64 (4 x 16-channel tiles); M = 4096 rows
    Rng rng(0x7753554a0101ULL);
    std::vector<float> x(size_t(M) * size_t(K));
    for (float& v : x) v = rng.uniform_signed() * 0.12f;  // |x| <= 0.12 regime
    std::vector<hf> w_row(size_t(N) * size_t(K));
    for (hf& h : w_row) h = hf(rng.uniform_signed() * 0.08f);
    const std::vector<hf> w_vnni = ref_pack_vnni_f16(w_row, N, K);

    DevBuf<float> d_x(q, x.size());
    DevBuf<hf> d_w(q, w_vnni.size());
    DevBuf<float> d_1p(q, size_t(M) * N), d_2pu(q, size_t(M) * N), d_2ps(q, size_t(M) * N);
    d_x.upload(x.data());
    d_w.upload(w_vnni.data());

    q.parallel_for(sycl::nd_range<2>({size_t(N / 16), size_t(M / 8)}, {1, 1}),
                   b70::vit_w75m5j_test::FtzProbeKernel{{}, d_x.get(), d_w.get(),
                                                        d_1p.get(), d_2pu.get(), d_2ps.get(), M, K, N}).wait();

    std::vector<float> y_1p(size_t(M) * N), y_2pu(size_t(M) * N), y_2ps(size_t(M) * N);
    d_1p.download(y_1p.data());
    d_2pu.download(y_2pu.data());
    d_2ps.download(y_2ps.data());

    std::vector<double> ref_f64(size_t(M) * N, 0.0);
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            double acc = 0.0;
            const float* xr = x.data() + size_t(m) * K;
            const hf* wr = w_row.data() + size_t(n) * K;
            for (int k = 0; k < K; ++k) acc += double(xr[k]) * double(float(wr[k]));
            ref_f64[size_t(m) * N + n] = acc;
        }
    }

    const ErrStats e_2pu = compute_err(ref_f64, y_2pu);
    const ErrStats e_2ps = compute_err(ref_f64, y_2ps);

    // Count 4096-token rows where the residual pass contributes nothing (2P == 1P bit-for-bit).
    size_t unscaled_zero = 0, scaled2048_zero = 0;
    double max_diff_2pu_1p = 0.0;
    for (int m = 0; m < M; ++m) {
        bool eq_u = true, eq_s = true;
        for (int n = 0; n < N; ++n) {
            const size_t i = size_t(m) * N + n;
            if (y_2pu[i] != y_1p[i]) eq_u = false;
            if (y_2ps[i] != y_1p[i]) eq_s = false;
            const double du = std::fabs(double(y_2pu[i]) - double(y_1p[i]));
            if (du > max_diff_2pu_1p) max_diff_2pu_1p = du;
        }
        if (eq_u) ++unscaled_zero;
        if (eq_s) ++scaled2048_zero;
    }

    std::printf("FTZ_PROBE |x|<=0.12 rows=%d K=%d N=%d unscaled_zero=%zu scaled2048_zero=%zu "
                "rel_l2_legacy_2p=%.4e rel_l2_scaled2048_2p=%.4e max_abs_legacy=%.4e max_abs_scaled=%.4e "
                "max_diff_2pu_1p=%.4e\n",
                M, K, N, unscaled_zero, scaled2048_zero, e_2pu.rel_l2, e_2ps.rel_l2,
                e_2pu.max_abs, e_2ps.max_abs, max_diff_2pu_1p);
    check(vit::VIT_LO_SCALE == 2048.0f && vit::VIT_INV_LO_SCALE == 1.0f / 2048.0f, "VIT_LO_SCALE/VIT_INV_LO_SCALE constants");
    check(scaled2048_zero == 0, "test_ftz_probe scaled2048_zero must be 0");
    check(e_2ps.rel_l2 < 5e-6 && e_2ps.rel_l2 < e_2pu.rel_l2, "test_ftz_probe scaled 2P rel_l2 recovery");
}

// ---------------------------------------------------------------------------
// 2. test_pack_vnni_strip_f16
// ---------------------------------------------------------------------------
void test_pack_vnni_strip_f16() {
    const int shapes[][2] = {{32, 32}, {48, 64}};
    Rng rng(0x766e6e695f7332ULL);
    for (const auto& s : shapes) {
        const int N = s[0], K = s[1];
        std::vector<hf> w(size_t(N) * size_t(K));
        for (size_t i = 0; i < w.size(); ++i) {
            // Mix dense mantissas and exact small integers so permutation mistakes stand out.
            hf h(rng.uniform_signed() * 64.0f + float(int(i % 97)));
            if (i % 7 == 0) h = hf(0.0f);
            w[i] = h;
        }
        const std::vector<hf> ref = ref_pack_vnni_f16(w, N, K);
        std::vector<hf> got(ref.size(), hf(-999.0f));
        call_pack_vnni_strip_f16(w.data(), got.data(), N, K);
        const bool exact = (std::memcmp(got.data(), ref.data(), ref.size() * sizeof(hf)) == 0);
        std::printf("PACK_VNNI N=%d K=%d tiles=%zu memcmp=%s\n", N, K, ref.size() / 256, exact ? "0" : "nonzero");
        check(exact, "test_pack_vnni_strip_f16 memcmp == 0");
    }
}

// ---------------------------------------------------------------------------
// 3. test_matmul_raw_parity
// ---------------------------------------------------------------------------
struct RawCaseResult {
    ErrStats err{};
    std::string layout;
    bool ran = false;
};

template <int MT, int NT, bool InF16, bool OutF16, bool AddToY, vit::Activation Act, int PF>
void run_gemm_raw1p_case(sycl::queue& q, const char* label,
                         const std::vector<hf>& w_row,
                         const std::vector<float>& x_f32, const std::vector<float>& bias,
                         const std::vector<float>& y_init, int M, int K, int N,
                         double max_abs_lim, double rel_l2_lim) {
    using K1 = vit::GemmRaw1P<MT, NT, InF16, OutF16, AddToY, Act, PF>;
    std::vector<hf> x_h(size_t(M) * size_t(K));
    for (size_t i = 0; i < x_h.size(); ++i) x_h[i] = hf(x_f32[i]);

    // Effective input values fed to the kernel (FP16-rounded when InF16=true).
    std::vector<double> x_eff(size_t(M) * size_t(K));
    for (size_t i = 0; i < x_eff.size(); ++i) x_eff[i] = InF16 ? double(float(x_h[i])) : double(x_f32[i]);

    // Transpose weights once to [K][N] doubles so the inner loop is contiguous and vectorizable.
    std::vector<double> wt(size_t(K) * size_t(N));
    for (int n = 0; n < N; ++n)
        for (int k = 0; k < K; ++k)
            wt[size_t(k) * size_t(N) + size_t(n)] = double(float(w_row[size_t(n) * size_t(K) + size_t(k)]));

    std::vector<double> ref_f64(size_t(M) * size_t(N), 0.0);
    for (int m = 0; m < M; ++m) {
        std::vector<double> acc(size_t(N), 0.0);
        const double* xr = x_eff.data() + size_t(m) * size_t(K);
        for (int k = 0; k < K; ++k) {
            const double xv = xr[k];
            const double* wk = wt.data() + size_t(k) * size_t(N);
            for (int n = 0; n < N; ++n) acc[n] += xv * wk[n];
        }
        for (int n = 0; n < N; ++n) {
            double v = acc[n] + (bias.empty() ? 0.0 : double(bias[n]));
            if (AddToY) v += double(y_init[size_t(m) * size_t(N) + size_t(n)]);
            if constexpr (Act == vit::Activation::gelu_tanh) v = gelu_tanh_f64(v);
            ref_f64[size_t(m) * size_t(N) + size_t(n)] = v;
        }
    }

    // GemmRaw1P field contract: x is const hf* when InF16=true (const float* when InF16=false);
    // y is hf* when OutF16=true (float* when OutF16=false); w is [N/16][K/16][8][16][2] or [N][K] halfs.
    auto run_once = [&](const hf* d_w, const K1&) -> RawCaseResult {
        DevBuf<typename std::conditional_t<InF16, hf, float>> d_x(q, x_h.size());
        if constexpr (InF16) d_x.upload(x_h.data());
        else q.memcpy(d_x.get(), x_f32.data(), x_f32.size() * sizeof(float)).wait();

        DevBuf<float> d_bias(q, std::max<size_t>(size_t(N), bias.size()));
        if (!bias.empty()) d_bias.upload(bias.data());

        DevBuf<typename std::conditional_t<OutF16, hf, float>> d_y(q, size_t(M) * size_t(N));
        std::vector<float> got(size_t(M) * size_t(N));
        if constexpr (OutF16) {
            std::vector<hf> y0(size_t(M) * size_t(N), hf(0.0f));
            if (AddToY) for (size_t i = 0; i < y0.size(); ++i) y0[i] = hf(y_init[i]);
            d_y.upload(y0.data());
        } else {
            std::vector<float> y0(size_t(M) * size_t(N), 0.0f);
            if (AddToY) y0 = y_init;
            d_y.upload(y0.data());
        }

        K1 k{};
        k.w = d_w;
        k.x = d_x.get();
        k.y = d_y.get();
        k.bias = bias.empty() ? nullptr : d_bias.get();
        k.M = M; k.K = K; k.N = N;

        const size_t gx = (size_t(N) + size_t(16 * NT) - 1) / size_t(16 * NT);
        const size_t gy = (size_t(M) + size_t(8 * MT) - 1) / size_t(8 * MT);
        q.parallel_for(sycl::nd_range<2>({gx, gy}, {1, 1}), k).wait();

        if constexpr (OutF16) {
            std::vector<hf> yh(got.size());
            d_y.download(yh.data());
            for (size_t i = 0; i < got.size(); ++i) got[i] = float(yh[i]);
        } else {
            d_y.download(got.data());
        }
        RawCaseResult r;
        r.err = compute_err(ref_f64, got);
        r.ran = true;
        return r;
    };

    DevBuf<hf> d_w(q, w_row.size());
    d_w.upload(w_row.data());
    RawCaseResult r = run_once(d_w.get(), K1{});
    r.layout = "row_major";

    std::printf("RAW1P %-28s M=%d K=%d N=%d w_layout=%s max_abs=%.4e rel_l2=%.4e (lim %.1e / %.1e)\n",
                label, M, K, N, r.layout.c_str(), r.err.max_abs, r.err.rel_l2, max_abs_lim, rel_l2_lim);
    check(r.err.max_abs < max_abs_lim && r.err.rel_l2 < rel_l2_lim, label);
}

template <int MT, int NT, bool AddToY, vit::Activation Act, int PF>
void run_gemm_raw2p_case(sycl::queue& q, const char* label,
                         const std::vector<hf>& w_row,
                         const std::vector<float>& x_f32, const std::vector<float>& bias,
                         const std::vector<float>& y_init, int M, int K, int N,
                         double rel_l2_lim, double max_abs_lim) {
    using K2 = vit::GemmRaw2P<MT, NT, AddToY, Act, PF>;

    std::vector<double> ref_f64(size_t(M) * size_t(N), 0.0);
    // Transpose weights once to [K][N] for cache-friendly FP64 inner loop.
    std::vector<double> wt(size_t(K) * size_t(N));
    for (int n = 0; n < N; ++n)
        for (int k = 0; k < K; ++k)
            wt[size_t(k) * size_t(N) + size_t(n)] = double(float(w_row[size_t(n) * size_t(K) + size_t(k)]));

    for (int m = 0; m < M; ++m) {
        std::vector<double> acc(size_t(N), 0.0);
        const float* xr = x_f32.data() + size_t(m) * size_t(K);
        for (int k = 0; k < K; ++k) {
            const double xv = double(xr[k]);
            const double* wk = wt.data() + size_t(k) * size_t(N);
            for (int n = 0; n < N; ++n) acc[n] += xv * wk[n];
        }
        for (int n = 0; n < N; ++n) {
            double v = acc[n] + (bias.empty() ? 0.0 : double(bias[n]));
            if (AddToY) v += double(y_init[size_t(m) * size_t(N) + size_t(n)]);
            if constexpr (Act == vit::Activation::gelu_tanh) v = gelu_tanh_f64(v);
            ref_f64[size_t(m) * size_t(N) + size_t(n)] = v;
        }
    }

    auto run_once = [&](const hf* d_w) -> RawCaseResult {
        DevBuf<float> d_x(q, x_f32.size());
        d_x.upload(x_f32.data());
        DevBuf<float> d_bias(q, std::max<size_t>(size_t(N), bias.size()));
        if (!bias.empty()) d_bias.upload(bias.data());
        DevBuf<float> d_y(q, size_t(M) * size_t(N));
        std::vector<float> y0(size_t(M) * size_t(N), 0.0f);
        if (AddToY) y0 = y_init;
        d_y.upload(y0.data());

        K2 k{};
        k.w = d_w;
        k.x = d_x.get();
        k.y = d_y.get();
        k.bias = bias.empty() ? nullptr : d_bias.get();
        k.M = M; k.K = K; k.N = N;

        const size_t gx = (size_t(N) + size_t(16 * NT) - 1) / size_t(16 * NT);
        const size_t gy = (size_t(M) + size_t(8 * MT) - 1) / size_t(8 * MT);
        q.parallel_for(sycl::nd_range<2>({gx, gy}, {1, 1}), k).wait();

        std::vector<float> got(size_t(M) * size_t(N));
        d_y.download(got.data());
        RawCaseResult r;
        r.err = compute_err(ref_f64, got);
        r.ran = true;
        return r;
    };

    DevBuf<hf> d_w(q, w_row.size());
    d_w.upload(w_row.data());
    RawCaseResult r = run_once(d_w.get());
    r.layout = "row_major";

    std::printf("RAW2P %-28s M=%d K=%d N=%d w_layout=%s max_abs=%.4e rel_l2=%.4e (rel_l2 lim %.1e)\n",
                label, M, K, N, r.layout.c_str(), r.err.max_abs, r.err.rel_l2, rel_l2_lim);
    check(r.err.rel_l2 < rel_l2_lim, label);
    if (max_abs_lim > 0.0) check(r.err.max_abs < max_abs_lim, "raw2p max_abs limit");
}

void test_matmul_raw_parity(sycl::queue& q) {
    constexpr int M = 264, K = 1152, N = 4304;  // M % 16 == 8 (tail rows), N % 32 == 16 (tail channels)
    Rng rng(0x7753554a0303ULL);
    std::vector<hf> w_row(size_t(N) * size_t(K));
    for (hf& h : w_row) h = hf(rng.approx_normal(0.08f));

    std::vector<float> x_f32(size_t(M) * size_t(K));
    for (float& v : x_f32) v = rng.approx_normal(0.65f);
    std::vector<float> bias(N);
    for (float& v : bias) v = rng.uniform_signed() * 0.05f;
    std::vector<float> y_init(size_t(M) * size_t(N));
    for (float& v : y_init) v = rng.uniform_signed() * 0.25f;

    // 1P: InF16=true, OutF16=false, AddToY=false/true, PF_DIST=2.
    run_gemm_raw1p_case<2, 2, true, false, false, vit::Activation::none, 2>(
        q, "raw1p_1p_f32out_notadd", w_row, x_f32, bias, y_init, M, K, N, 1e-4, 1e-5);
    run_gemm_raw1p_case<2, 2, true, false, true, vit::Activation::none, 2>(
        q, "raw1p_1p_f32out_add", w_row, x_f32, bias, y_init, M, K, N, 1e-4, 1e-5);

    // 1P: InF16=true, OutF16=true, Act=gelu_tanh (FP16 output rounded from FP64 ref; FP16 ULP ~2e-3 rel).
    run_gemm_raw1p_case<2, 2, true, true, false, vit::Activation::gelu_tanh, 2>(
        q, "raw1p_1p_f16out_gelu_tanh", w_row, x_f32, bias, y_init, M, K, N, 1.5e-2, 3e-3);
    // Extra FP32-output gelu_tanh check pins the fused GELU approximation itself tightly.
    run_gemm_raw1p_case<2, 2, true, false, false, vit::Activation::gelu_tanh, 2>(
        q, "raw1p_1p_f32out_gelu_tanh", w_row, x_f32, bias, y_init, M, K, N, 1e-4, 1e-5);

    // 2P: VIT_LO_SCALE=2048.0f separate acc_h/acc_l (inside kernel), AddToY=false, PF_DIST=2.
    run_gemm_raw2p_case<2, 2, false, vit::Activation::none, 2>(
        q, "raw2p_loss_less_none", w_row, x_f32, bias, y_init, M, K, N, 1e-6, 1e-4);
    run_gemm_raw2p_case<2, 2, false, vit::Activation::gelu_tanh, 2>(
        q, "raw2p_gelu_tanh", w_row, x_f32, bias, y_init, M, K, N, 1e-5, 1e-4);
}

// ---------------------------------------------------------------------------
// 4. test_prepacked_qkv_memcmp
// ---------------------------------------------------------------------------
int f16_ordered_key(hf h) {
    uint16_t u = 0;
    std::memcpy(&u, &h, sizeof(u));
    return (u & 0x8000u) ? -int(u & 0x7fffu) : int(u & 0x7fffu);
}

struct HalfCompare {
    bool memcmp_zero = false;
    size_t diff_count = 0;
    int max_ulp = 0;
    bool all_finite = true;
};

HalfCompare compare_halfs(const std::vector<hf>& got, const std::vector<hf>& ref) {
    HalfCompare c{};
    c.memcmp_zero = (std::memcmp(got.data(), ref.data(), got.size() * sizeof(hf)) == 0);
    for (size_t i = 0; i < got.size(); ++i) {
        const float fg = float(got[i]), fr = float(ref[i]);
        if (!std::isfinite(fg) || !std::isfinite(fr)) { c.all_finite = false; continue; }
        const int ka = f16_ordered_key(got[i]), kb = f16_ordered_key(ref[i]);
        const int u = std::abs(ka - kb);
        if (u != 0) ++c.diff_count;
        if (u > c.max_ulp) c.max_ulp = u;
    }
    return c;
}

// Exact CPU mirror of PackQkvAttnKernel<HD> on one chunk of [n][stride] FP32 q/k/v.
void ref_pack_qkv_cpu(const std::vector<float>& qkv, int base_row, int n_chunk, int stride,
                      int nh, int hd, hf* pq, hf* pk, hf* pv) {
    constexpr int tiles = (72 + 15) / 16;  // HD=72 -> 5 tiles (last tile 8 active halfs + 8 zeros)
    const int C = nh * hd;
    const int qb = 1 + (n_chunk - 1) / 8, kb = 1 + (n_chunk - 1) / 16;
    auto load_h = [&](int part_off, int row, int h, int d) -> hf {
        if (row >= n_chunk || d >= hd) return hf(0.0f);
        const float v = qkv[size_t(base_row + row) * size_t(stride) + size_t(part_off + h * hd + d)];
        return hf(std::min(std::max(v, -65504.0f), 65504.0f));
    };
    const size_t q_head_stride = size_t(qb) * tiles * 128;
    const size_t kv_head_stride = size_t(kb) * tiles * 256;
    for (int h = 0; h < nh; ++h) {
        hf* qh = pq + size_t(h) * q_head_stride;
        hf* kh = pk + size_t(h) * kv_head_stride;
        hf* vh = pv + size_t(h) * kv_head_stride;
        for (int t = 0; t < tiles; ++t) {
            const int d0 = 16 * t;
            for (int blk = 0; blk < qb; ++blk) {
                hf* dst = qh + (size_t(blk) * tiles + t) * 128;
                for (int r = 0; r < 8; ++r)
                    for (int j = 0; j < 16; ++j)
                        dst[r * 16 + j] = load_h(0, blk * 8 + r, h, d0 + j);
            }
            for (int blk = 0; blk < kb; ++blk) {
                hf* kd = kh + (size_t(blk) * tiles + t) * 256;
                hf* vd = vh + (size_t(blk) * tiles + t) * 256;
                for (int j = 0; j < 8; ++j) {
                    for (int r = 0; r < 16; ++r) {
                        for (int p = 0; p < 2; ++p)
                            kd[32 * j + 2 * r + p] = load_h(C, blk * 16 + r, h, d0 + 2 * j + p);
                    }
                }
                for (int kp = 0; kp < 8; ++kp) {
                    for (int c = 0; c < 16; ++c) {
                        for (int par = 0; par < 2; ++par)
                            vd[32 * kp + 2 * c + par] = load_h(2 * C, blk * 16 + 2 * kp + par, h, d0 + c);
                    }
                }
            }
        }
    }
}

template <bool InF16, bool TwoPass>
void run_prepacked_qkv_subcase(sycl::queue& q, int n_chunk, int batch) {
    constexpr int HD = 72, NH = 16, C = NH * HD, K_IN = C, N_QKV = 3 * C;
    const int n_total = n_chunk * batch;
    const int qb = 1 + (n_chunk - 1) / 8, kb = 1 + (n_chunk - 1) / 16;
    constexpr int tiles = 5;
    const size_t q_per_chunk = size_t(NH) * size_t(qb) * tiles * 128;
    const size_t kv_per_chunk = size_t(NH) * size_t(kb) * tiles * 256;

    Rng rng(0x71564bULL + uint32_t(n_chunk * 131 + batch * 17 + (InF16 ? 7 : 0) + (TwoPass ? 1000 : 0)));
    std::vector<hf> w_row(size_t(N_QKV) * size_t(K_IN));
    for (hf& h : w_row) h = hf(rng.approx_normal(0.08f));
    const std::vector<hf> w_vnni = ref_pack_vnni_f16(w_row, N_QKV, K_IN);
    std::vector<float> bias(N_QKV);
    for (float& v : bias) v = rng.uniform_signed() * 0.05f;
    std::vector<float> x_f32(size_t(n_total) * size_t(K_IN));
    for (float& v : x_f32) v = rng.approx_normal(0.65f);
    std::vector<hf> x_hf(x_f32.size());
    for (size_t i = 0; i < x_hf.size(); ++i) {
        x_hf[i] = hf(x_f32[i]);
        if constexpr (InF16) x_f32[i] = float(x_hf[i]);  // legacy reference sees the exact same values when InF16=true
    }

    DevBuf<hf> d_w(q, w_row.size());
    d_w.upload(w_row.data());
    DevBuf<float> d_bias(q, bias.size());
    d_bias.upload(bias.data());
    DevBuf<float> d_x_f32(q, x_f32.size());
    DevBuf<hf> d_x_hf(q, x_hf.size());
    d_x_f32.upload(x_f32.data());
    if constexpr (InF16) d_x_hf.upload(x_hf.data());

    // ---- Legacy matmul (FP32 output) + PackQkvAttnKernel<72> ----
    DevBuf<float> d_qkv(q, size_t(n_total) * size_t(3 * C));
    vit::matmul<hf>(q, d_w.get(), d_x_f32.get(), d_qkv.get(), d_bias.get(), nullptr,
                    N_QKV, K_IN, n_total, false, vit::Activation::none, !TwoPass).wait();

    std::vector<float> h_qkv(size_t(n_total) * size_t(3 * C));
    d_qkv.download(h_qkv.data());

    DevBuf<hf> d_pq_ref(q, batch * q_per_chunk), d_pk_ref(q, batch * kv_per_chunk), d_pv_ref(q, batch * kv_per_chunk);
    for (int c = 0; c < batch; ++c) {
        const float* qp = d_qkv.get() + size_t(c) * size_t(n_chunk) * size_t(3 * C);
        const float* kp = qp + C;
        const float* vp = qp + 2 * C;
        hf* pq_c = d_pq_ref.get() + size_t(c) * q_per_chunk;
        hf* pk_c = d_pk_ref.get() + size_t(c) * kv_per_chunk;
        hf* pv_c = d_pv_ref.get() + size_t(c) * kv_per_chunk;
        const sycl::nd_range<2> groups({size_t((kb + 3) / 4 * 4), size_t(NH)}, {4, 1});
        q.parallel_for(groups, vit::PackQkvAttnKernel<72>{{}, qp, kp, vp, pq_c, pk_c, pv_c,
                                                           n_chunk, 3 * C, qb, kb}).wait();
    }
    std::vector<hf> leg_pq(batch * q_per_chunk), leg_pk(batch * kv_per_chunk), leg_pv(batch * kv_per_chunk);
    d_pq_ref.download(leg_pq.data());
    d_pk_ref.download(leg_pk.data());
    d_pv_ref.download(leg_pv.data());

    // Sanity: our CPU bit-layout mirror reproduces PackQkvAttnKernel on the same FP32 d_qkv.
    std::vector<hf> cpu_from_leg_pq(batch * q_per_chunk), cpu_from_leg_pk(batch * kv_per_chunk), cpu_from_leg_pv(batch * kv_per_chunk);
    for (int c = 0; c < batch; ++c) {
        ref_pack_qkv_cpu(h_qkv, c * n_chunk, n_chunk, 3 * C, NH, HD,
                         cpu_from_leg_pq.data() + size_t(c) * q_per_chunk,
                         cpu_from_leg_pk.data() + size_t(c) * kv_per_chunk,
                         cpu_from_leg_pv.data() + size_t(c) * kv_per_chunk);
    }
    const HalfCompare mirror_q = compare_halfs(cpu_from_leg_pq, leg_pq);
    const HalfCompare mirror_k = compare_halfs(cpu_from_leg_pk, leg_pk);
    const HalfCompare mirror_v = compare_halfs(cpu_from_leg_pv, leg_pv);
    if (!(mirror_q.memcmp_zero && mirror_k.memcmp_zero && mirror_v.memcmp_zero)) {
        std::printf("MIRROR_DIFF diff=%zu/%zu/%zu max_ulp=%d/%d/%d\n",
                    mirror_q.diff_count, mirror_k.diff_count, mirror_v.diff_count,
                    mirror_q.max_ulp, mirror_k.max_ulp, mirror_v.max_ulp);
    }
    check(mirror_q.all_finite && mirror_k.all_finite && mirror_v.all_finite &&
          mirror_q.max_ulp <= 1 && mirror_k.max_ulp <= 1 && mirror_v.max_ulp <= 1,
          "CPU PackQkvAttnKernel bit-layout mirror matches legacy kernel max_ulp <= 1 (midpoint ties)");

    // CPU FP64 GEMM + exact PackQkvAttnKernel layout (using exact input values fed to the kernel).
    std::vector<double> wt(size_t(K_IN) * size_t(N_QKV));
    for (int n = 0; n < N_QKV; ++n)
        for (int k = 0; k < K_IN; ++k)
            wt[size_t(k) * size_t(N_QKV) + size_t(n)] = double(float(w_row[size_t(n) * size_t(K_IN) + size_t(k)]));
    std::vector<float> qkv_f64_as_f32(size_t(n_total) * size_t(3 * C));
    for (int m = 0; m < n_total; ++m) {
        std::vector<double> acc(size_t(N_QKV), 0.0);
        const float* xr = x_f32.data() + size_t(m) * size_t(K_IN);
        for (int k = 0; k < K_IN; ++k) {
            const double xv = double(xr[k]);
            const double* wk = wt.data() + size_t(k) * size_t(N_QKV);
            for (int n = 0; n < N_QKV; ++n) acc[n] += xv * wk[n];
        }
        for (int n = 0; n < N_QKV; ++n) qkv_f64_as_f32[size_t(m) * size_t(3 * C) + size_t(n)] = float(acc[n] + double(bias[n]));
    }
    std::vector<hf> f64_pq(batch * q_per_chunk), f64_pk(batch * kv_per_chunk), f64_pv(batch * kv_per_chunk);
    for (int c = 0; c < batch; ++c) {
        ref_pack_qkv_cpu(qkv_f64_as_f32, c * n_chunk, n_chunk, 3 * C, NH, HD,
                         f64_pq.data() + size_t(c) * q_per_chunk,
                         f64_pk.data() + size_t(c) * kv_per_chunk,
                         f64_pv.data() + size_t(c) * kv_per_chunk);
    }

    // ---- matmul_prepacked_qkv<72> (row-major [N_QKV][K_IN] weights, packed [pq | pk | pv] per chunk) ----
    const size_t chunk_stride_hf = q_per_chunk + 2 * kv_per_chunk;
    DevBuf<hf> d_packed(q, size_t(batch) * chunk_stride_hf);
    hf* pq0 = d_packed.get();
    hf* pk0 = pq0 + q_per_chunk;
    hf* pv0 = pk0 + kv_per_chunk;
    if constexpr (InF16)
        vit::matmul_prepacked_qkv<HD>(q, d_w.get(), d_x_hf.get(), pq0, pk0, pv0, d_bias.get(),
                                      chunk_stride_hf, n_chunk, batch, NH, K_IN, TwoPass).wait();
    else
        vit::matmul_prepacked_qkv<HD>(q, d_w.get(), d_x_f32.get(), pq0, pk0, pv0, d_bias.get(),
                                      chunk_stride_hf, n_chunk, batch, NH, K_IN, TwoPass).wait();

    std::vector<hf> packed_host(size_t(batch) * chunk_stride_hf);
    d_packed.download(packed_host.data());
    std::array<std::vector<hf>, 3> got{{std::vector<hf>(batch * q_per_chunk),
                                        std::vector<hf>(batch * kv_per_chunk),
                                        std::vector<hf>(batch * kv_per_chunk)}};
    for (int c = 0; c < batch; ++c) {
        const hf* base = packed_host.data() + size_t(c) * chunk_stride_hf;
        std::memcpy(got[0].data() + size_t(c) * q_per_chunk, base, q_per_chunk * sizeof(hf));
        std::memcpy(got[1].data() + size_t(c) * kv_per_chunk, base + q_per_chunk, kv_per_chunk * sizeof(hf));
        std::memcpy(got[2].data() + size_t(c) * kv_per_chunk, base + q_per_chunk + kv_per_chunk, kv_per_chunk * sizeof(hf));
    }
    const char* w_layout_used = "row_major";
    const HalfCompare cq = compare_halfs(got[0], leg_pq);
    const HalfCompare ck = compare_halfs(got[1], leg_pk);
    const HalfCompare cv = compare_halfs(got[2], leg_pv);
    const HalfCompare fq = compare_halfs(got[0], f64_pq);
    const HalfCompare fk = compare_halfs(got[1], f64_pk);
    const HalfCompare fv = compare_halfs(got[2], f64_pv);
    const bool pass_f64 = fq.all_finite && fk.all_finite && fv.all_finite &&
                          fq.max_ulp <= 16 && fk.max_ulp <= 16 && fv.max_ulp <= 16;

    std::printf("PREPACKED_QKV InF16=%d TwoPass=%d n_chunk=%d batch=%d w_layout=%s "
                "vs_legacy(memcmp_pq=%d diff=%zu/%zu/%zu max_ulp=%d/%d/%d) "
                "vs_f64(memcmp_pq=%d diff=%zu/%zu/%zu max_ulp=%d/%d/%d)\n",
                int(InF16), int(TwoPass), n_chunk, batch, w_layout_used,
                int(cq.memcmp_zero && ck.memcmp_zero && cv.memcmp_zero),
                cq.diff_count, ck.diff_count, cv.diff_count, cq.max_ulp, ck.max_ulp, cv.max_ulp,
                int(fq.memcmp_zero && fk.memcmp_zero && fv.memcmp_zero),
                fq.diff_count, fk.diff_count, fv.diff_count, fq.max_ulp, fk.max_ulp, fv.max_ulp);

    // 1P Balanced: exact memcmp (0-ULP) vs legacy. 2P Lossless: scaled residual + subnormal flush improves
    // accuracy over unscaled legacy Gemm, so allow small ULP delta vs legacy while checking tight match to FP64.
    const bool leg_ok = TwoPass
        ? (cq.all_finite && ck.all_finite && cv.all_finite && cq.max_ulp <= 32 && ck.max_ulp <= 32 && cv.max_ulp <= 32)
        : (cq.memcmp_zero && ck.memcmp_zero && cv.memcmp_zero);
    check(cq.all_finite && ck.all_finite && cv.all_finite, "GemmPrepackedQkv legacy-ref outputs finite");
    check(leg_ok, "GemmPrepackedQkv vs legacy matmul + PackQkvAttnKernel");
    check(pass_f64, "GemmPrepackedQkv vs CPU FP64 GEMM + exact pack layout max_ulp <= 16");
}

void test_prepacked_qkv_memcmp(sycl::queue& q) {
    // 720p non-multiple-of-8 tail rows (252 % 16 = 12, 252 % 8 = 4) and 256-token batch=1.
    run_prepacked_qkv_subcase<false, true>(q, 252, 2);   // GemmPrepackedQkv<72, false, true, 2>
    run_prepacked_qkv_subcase<true, false>(q, 252, 2);   // GemmPrepackedQkv<72, true, false, 2>
    run_prepacked_qkv_subcase<false, true>(q, 256, 1);   // GemmPrepackedQkv<72, false, true, 2>
    run_prepacked_qkv_subcase<true, false>(q, 256, 1);   // GemmPrepackedQkv<72, true, false, 2>
}

// ---------------------------------------------------------------------------
// 5. test_encoder_5res
// ---------------------------------------------------------------------------
std::vector<uint8_t> make_synthetic_rgb(int w, int h, uint32_t seed) {
    std::vector<uint8_t> rgb(size_t(w) * size_t(h) * 3);
    uint32_t s = seed ? seed : 0x9e3779b9u;
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            s ^= s << 13; s ^= s >> 17; s ^= s << 5;
            const size_t i = (size_t(y) * size_t(w) + size_t(x)) * 3;
            const uint8_t stripe = uint8_t(((x * 3 + y * 5) ^ (x >> 4)) & 0xFF);
            rgb[i + 0] = uint8_t((stripe + (s & 0x3F)) & 0xFF);
            rgb[i + 1] = uint8_t(((x * 7 + y * 2) ^ ((s >> 8) & 0x7F)) & 0xFF);
            rgb[i + 2] = uint8_t(((y * 11 + (x >> 2)) ^ ((s >> 16) & 0x7F)) & 0xFF);
        }
    }
    return rgb;
}

void test_encoder_5res(const sycl::device& dev, const std::string& model_path) {
    b70::DeviceContext dc(dev, 0);
    mv::MiniCpmOVisionEncoder enc(dc, model_path);
    const size_t vram = enc.vram_bytes();
    const double vram_mib = double(vram) / (1024.0 * 1024.0);
    std::printf("ENCODER_LOADED model=%s proj=%d vram_bytes=%zu vram_mib=%.2f (limit 1160 MiB)\n",
                model_path.c_str(), enc.proj_dim(), vram, vram_mib);
    check(vram <= size_t(1160) * 1024 * 1024, "test_encoder_5res vram_bytes() <= 1160 MiB");

    struct ResSpec { const char* name; int w, h; };
    const ResSpec res_list[] = {
        {"1920x1080", 1920, 1080},
        {"1280x720",  1280,  720},
        {"896x896",    896,  896},
        {"896x672",    896,  672},
        {"448x448",    448,  448},
    };
    std::vector<std::vector<uint8_t>> rgbs;
    for (size_t i = 0; i < std::size(res_list); ++i) {
        rgbs.push_back(make_synthetic_rgb(res_list[i].w, res_list[i].h, uint32_t(9001 + 313 * i)));
    }

    for (bool fast : {true, false}) {
        const char* mode = fast ? "balanced" : "lossless";
        for (size_t r = 0; r < std::size(res_list); ++r) {
            const int w = res_list[r].w, h = res_list[r].h;
            for (int i = 0; i < 3; ++i) {
                mv::StageTimers warm_t{};
                auto warm = enc.encode_rgb(rgbs[r].data(), w, h, fast,
                                           /*keep_preproc=*/false, /*max_slice_nums=*/9, &warm_t);
            }
            std::vector<double> vit_ms, total_ms;
            mv::EncodedImage last_img;
            for (int i = 0; i < 5; ++i) {
                mv::StageTimers timers{};
                const auto t0 = std::chrono::steady_clock::now();
                last_img = enc.encode_rgb(rgbs[r].data(), w, h, fast,
                                          /*keep_preproc=*/false, /*max_slice_nums=*/9, &timers);
                const auto t1 = std::chrono::steady_clock::now();
                vit_ms.push_back(timers.vit_gpu_ms);
                total_ms.push_back(elapsed_ms(t0, t1));
            }

            size_t nonfinite = 0, total_vals = 0;
            double min_chunk_norm = std::numeric_limits<double>::infinity();
            bool shapes_ok = true;
            for (const auto& ch : last_img.chunks) {
                if (ch.n_tokens <= 0 || ch.embd.size() != size_t(ch.n_tokens) * size_t(enc.proj_dim()))
                    shapes_ok = false;
                double sum_sq = 0.0;
                for (float v : ch.embd) {
                    ++total_vals;
                    if (!std::isfinite(v)) ++nonfinite;
                    else sum_sq += double(v) * double(v);
                }
                min_chunk_norm = std::min(min_chunk_norm, std::sqrt(sum_sq));
            }
            if (last_img.chunks.empty()) min_chunk_norm = 0.0;

            std::printf("ENCODER_5RES mode=%s res=%s chunks=%zu vit_gpu_ms=%.3f encode_rgb_ms=%.3f "
                        "nonfinite=%zu/%zu min_chunk_l2=%.4f\n",
                        mode, res_list[r].name, last_img.chunks.size(), median5(vit_ms), median5(total_ms),
                        nonfinite, total_vals, min_chunk_norm);

            check(nonfinite == 0 && total_vals > 0, "test_encoder_5res zero NaN/Inf values");
            check(shapes_ok && min_chunk_norm > 0.0, "test_encoder_5res nonzero L2 norms and valid shapes");
        }
    }
    const size_t post_vram = enc.vram_bytes();
    std::printf("ENCODER_POST_VRAM bytes=%zu mib=%.2f (limit 1400 MiB, includes dynamic RGB preproc + scratch growth)\n",
                post_vram, double(post_vram) / (1024.0 * 1024.0));
    check(post_vram <= size_t(1400) * 1024 * 1024, "test_encoder_5res post-run vram_bytes() <= 1400 MiB");
}

}  // namespace

int main(int argc, char** argv) {
    std::string model_path;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) model_path = argv[++i];
        else if (a.rfind("--model=", 0) == 0) model_path = a.substr(8);
    }

    sycl::device dev{sycl::gpu_selector_v};
    std::printf("DEVICE: %s | global_mem=%.1f GiB\n",
                dev.get_info<sycl::info::device::name>().c_str(),
                double(dev.get_info<sycl::info::device::global_mem_size>()) / (1024.0 * 1024.0 * 1024.0));
    sycl::context ctx(dev);
    sycl::queue q(ctx, dev, sycl::property::queue::in_order());

    try { test_ftz_probe(q); }
    catch (const std::exception& e) { std::fprintf(stderr, "FATAL test_ftz_probe: %s\n", e.what()); ++g_checks; ++g_fails; }

    try { test_pack_vnni_strip_f16(); }
    catch (const std::exception& e) { std::fprintf(stderr, "FATAL test_pack_vnni_strip_f16: %s\n", e.what()); ++g_checks; ++g_fails; }

    try { test_matmul_raw_parity(q); }
    catch (const std::exception& e) { std::fprintf(stderr, "FATAL test_matmul_raw_parity: %s\n", e.what()); ++g_checks; ++g_fails; }

    try { test_prepacked_qkv_memcmp(q); }
    catch (const std::exception& e) { std::fprintf(stderr, "FATAL test_prepacked_qkv_memcmp: %s\n", e.what()); ++g_checks; ++g_fails; }

    if (!model_path.empty()) {
        try { test_encoder_5res(dev, model_path); }
        catch (const std::exception& e) { std::fprintf(stderr, "FATAL test_encoder_5res: %s\n", e.what()); ++g_checks; ++g_fails; }
    } else {
        std::printf("ENCODER_5RES SKIPPED: --model <path> not passed\n");
    }

    std::printf("W75M5J_GPU_SUMMARY checks=%d fails=%d\n", g_checks, g_fails);
    std::fflush(stdout);
    return g_fails > 0 ? 1 : 0;
}
