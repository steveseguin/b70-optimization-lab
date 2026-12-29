// Wave-2AM: muse_glimmer_q4k_raw_fast.hpp against GemvMRKernel<GGML_Q4_K> (copied below), a scalar model of it, and FP64.
// Decoupled: no umbrella header. Compile with build.sh's flags:
//   -O2 -std=c++20 -fp-model=precise -ffp-contract=off -foffload-fp32-prec-div -foffload-fp32-prec-sqrt -fsycl-targets=intel_gpu_bmg_g31
// With -DB70_TEST_REAL_GEMM the reference is xe2_gemv.hpp itself: launch_gemm in verify mode, which is GemvMRKernel for any M, and in bench
// launch_gemm as prefill runs it. That compiles all of its kernels, about a minute more.
// Built with -DB70_SHARED_HOST_ONLY (plain g++ will do) it checks the tile layout and the CPU permutation instead.
// Sections, all by default, or one of them with --only:
//   perm    CPU and GPU permutations agree, and undo themselves, memcmp
//   exact   launch_exact_fp32: memcmp with the reference and with the scalar model; every single weight; +-Inf, +-0, denormals, far exponents
//   dpas    launch_fast_dpas against FP64; tiles of 8, 16 and 32 rows of x and one team or two give the same bits
//   gguf    exact and dpas on the Q4_K matrices of --gguf FILE whose scales are not uniform
//   bench   ABBA with the reference, cold: a sweep over 256 MiB of different matrices
// The sections can run side by side, except bench. --quick: fewer shapes and M.
#include "gguf.hpp"
#include "../src/models/muse_glimmer_q4k_raw_fast.hpp"
#ifdef B70_TEST_REAL_GEMM
#include "gemv_plan_runtime.hpp"
#include "xe2_gemv.hpp"
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace q4k = b70::muse::q4kraw;

namespace {
struct Shape { int N, K; };
constexpr uint32_t T = b70::GGML_Q4_K;
constexpr size_t kBlock = 144;

int checks = 0, failures = 0;
void check(bool ok, const std::string& what) {
    ++checks;
    if (!ok && ++failures <= 60) std::printf("FAIL %s\n", what.c_str());
}
uint64_t mix(uint64_t v) {   // splitmix64: nothing for the memory compression to find
    v += 0x9e3779b97f4a7c15ull;
    v = (v ^ (v >> 30)) * 0xbf58476d1ce4e5b9ull;
    v = (v ^ (v >> 27)) * 0x94d049bb133111ebull;
    return v ^ (v >> 31);
}
size_t row_bytes(int K) { return size_t(K / 256) * kBlock; }
size_t bytes_of(Shape s) { return size_t(s.N) * row_bytes(s.K); }

template <class F>
void parallel(size_t n, F f) {
    const size_t nt = std::clamp<size_t>(std::thread::hardware_concurrency(), 1, 16);
    std::vector<std::thread> ts;
    for (size_t t = 0; t < nt; ++t) ts.emplace_back([=] { for (size_t i = t; i < n; i += nt) f(i); });
    for (auto& t : ts) t.join();
}

void set_scales(uint8_t* block, uint16_t d, uint16_t dmin) {
    std::memcpy(block, &d, 2);
    std::memcpy(block + 2, &dmin, 2);
}
// Random blocks. Their d and dmin are random FP16 of either sign: 2^-14 .. 2^-7, or with edge anything finite, denormals and zeros included.
void fill_weights(uint8_t* p, size_t bytes, uint64_t seed, bool edge) {
    parallel(bytes / kBlock, [=](size_t i) {
        uint8_t* b = p + i * kBlock;
        for (size_t j = 0; j < kBlock; j += 8) {
            const uint64_t v = mix(seed + i * 256 + j);
            std::memcpy(b + j, &v, 8);
        }
        auto scale = [&](uint32_t salt) {
            const uint32_t r = uint32_t(mix(seed ^ (i * 977 + salt)));
            if (!edge) return uint16_t((r & 0x83ffu) | ((1 + (r >> 16) % 8) << 10));
            return uint16_t(r % 7 == 0 ? r & 0x8000u : r % 7 < 3 ? r & 0x83ffu : (r & 0x83ffu) | ((r >> 16) % 31) << 10);
        };
        set_scales(b, scale(5), scale(6));
    });
}

void test_layout() {
    const size_t hw = q4k::block_hw(T);
    check(hw * 2 == kBlock && kBlock == b70::ggml_block_bytes(T) && q4k::tile_dw(T) == 576 && q4k::tile_dw(b70::GGML_Q5_K) == 0, "sizes");
    for (const int K : {256, 6656, 19968}) {
        const auto map = q4k::band_map(T, K);
        const size_t row_hw = size_t(K / 256) * hw;
        std::vector<int> seen(16 * hw);
        bool ok = map.size() == 1152;
        for (const uint32_t v : map) ok = ok && v / row_hw < 16 && v % row_hw < hw && ++seen[v / row_hw * hw + v % row_hw] == 1;
        check(ok, "band_map is a bijection, K=" + std::to_string(K));
    }
    // The first halfword of every field of row 5, against the GGUF block spelled out.
    const auto map = q4k::band_map(T, 256);
    bool ok = true;
    for (size_t d = 0; d < 36; ++d) {
        const size_t want = d < 32 ? 8 + 2 * d : d < 35 ? 2 + 2 * (d - 32) : 0;
        ok = ok && map[d * 32 + 10] == 5 * hw + want && map[d * 32 + 11] == 5 * hw + want + 1;
    }
    check(ok, "fields");
    for (const Shape s : {Shape{16, 256}, {48, 512}, {256, 6656}, {32, 19968}}) {
        std::vector<uint8_t> raw(bytes_of(s));
        fill_weights(raw.data(), raw.size(), 1 + s.N, false);
        auto v = raw;
        check(q4k::permute_matrix_cpu(T, v.data(), s.N, s.K) && v != raw, "permute cpu");
        check(q4k::unpermute_matrix_cpu(T, v.data(), s.N, s.K) && v == raw, "cpu roundtrip");
    }
    uint32_t w = 0;
    check(!q4k::permute_matrix_cpu(T, &w, 8, 256) && !q4k::permute_matrix_cpu(T, &w, 16, 128) && !q4k::permute_matrix_cpu(T, nullptr, 16, 256),
          "bad shapes are refused");
    check(!q4k::supported_type(b70::GGML_Q3_K) && !q4k::supported_type(b70::GGML_Q4_K_P) && !q4k::permute_matrix_cpu(b70::GGML_Q5_K, &w, 16, 256),
          "other types are refused");
    std::printf("layout: done\n");
}
int summary() {
    std::printf("checks=%d failures=%d %s\n", checks, failures, failures ? "FAIL" : "PASS");
    return failures != 0;
}
} // namespace

#if defined(B70_XE_LPG) || defined(B70_SHARED_HOST_ONLY)
int main() {
    test_layout();
    check(!q4k::can_dispatch(T, 16, 256, 1), "no dispatch in this build");
    std::printf("test_muse_2am_q4k_raw_gpu: GPU sections skipped (B70_XE_LPG/host-only)\n");
    return summary();
}
#else

#ifndef B70_TEST_REAL_GEMM
// GemvMRKernel<GGML_Q4_K, M_BATCH, 1> of xe2_gemv.hpp: every operation is the original's. Its R changes nothing in the arithmetic.
template <int M_BATCH>
struct RefGemvKernel {
    const uint8_t* W;
    const float* X;
    float* Y;
    const float* bias;
    size_t row_bytes;
    int N, K, n_blocks;
    bool add_to_y;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>,
                                                           sycl::ext::oneapi::experimental::sub_group_size<16>};
    }
    void operator()(sycl::nd_item<1> it) const {
        using b70::mac;
        auto sg = it.get_sub_group();
        const int lane = int(sg.get_local_linear_id()), row = int(it.get_group(0)) * 8 + int(sg.get_group_linear_id());
        if (row >= N) return;
        float acc[M_BATCH];
        #pragma unroll
        for (int m = 0; m < M_BATCH; ++m) acc[m] = 0.0f;
        const int grp2 = lane >> 3, l4 = (lane & 7) * 4, sh = grp2 * 16;
        for (int b = 0; b < n_blocks; ++b) {
            const uint8_t* blk = W + size_t(row) * row_bytes + size_t(b) * 144;
            const sycl::uint4 hdr = *reinterpret_cast<const sycl::uint4*>(blk);
            const uint32_t h0 = hdr.x(), s0 = hdr.y(), s1 = hdr.z(), s2 = hdr.w();
            const float d = b70::f16_bits_to_f32(uint16_t(h0 & 0xFFFFu)), dmin = b70::f16_bits_to_f32(uint16_t(h0 >> 16));
            const uint32_t* q32 = reinterpret_cast<const uint32_t*>(blk + 16);
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                float d1, dm1, d2, dm2;
                if (half == 0) {
                    d1  = d    * float((s0 >> (sh + 0)) & 63u);
                    dm1 = dmin * float((s1 >> (sh + 0)) & 63u);
                    d2  = d    * float((s0 >> (sh + 8)) & 63u);
                    dm2 = dmin * float((s1 >> (sh + 8)) & 63u);
                } else {
                    const uint32_t b_lo0 = (s2 >> (sh + 0)) & 0xFFu, b_lo1 = (s2 >> (sh + 8)) & 0xFFu;
                    d1  = d    * float((b_lo0 & 0xFu) | (((s0 >> (sh + 0)) & 0xC0u) >> 2));
                    dm1 = dmin * float((b_lo0 >> 4)   | (((s1 >> (sh + 0)) & 0xC0u) >> 2));
                    d2  = d    * float((b_lo1 & 0xFu) | (((s0 >> (sh + 8)) & 0xC0u) >> 2));
                    dm2 = dmin * float((b_lo1 >> 4)   | (((s1 >> (sh + 8)) & 0xC0u) >> 2));
                }
                const uint32_t qv = q32[half * 16 + lane];
                auto q_lo = [&](int i) { return float((qv >> (i * 8)) & 0xFu); };
                auto q_hi = [&](int i) { return float((qv >> (i * 8 + 4)) & 0xFu); };
                const float wl0 = q_lo(0), wl1 = q_lo(1), wl2 = q_lo(2), wl3 = q_lo(3);
                const float wh0 = q_hi(0), wh1 = q_hi(1), wh2 = q_hi(2), wh3 = q_hi(3);
                const int off = b * 256 + (half * 2 + grp2) * 64 + l4;
                #pragma unroll
                for (int m = 0; m < M_BATCH; ++m) {
                    const float* xm = X + size_t(m) * K + off;
                    const sycl::float4 xl = *reinterpret_cast<const sycl::float4*>(xm);
                    const sycl::float4 xh = *reinterpret_cast<const sycl::float4*>(xm + 32);
                    const float sl   = mac(mac(mac(wl0 * xl.x(), wl1, xl.y()), wl2, xl.z()), wl3, xl.w());
                    const float xl_s = xl.x() + xl.y() + xl.z() + xl.w();
                    const float sh_a = mac(mac(mac(wh0 * xh.x(), wh1, xh.y()), wh2, xh.z()), wh3, xh.w());
                    const float xh_s = xh.x() + xh.y() + xh.z() + xh.w();
                    acc[m] = mac(mac(mac(mac(acc[m], d1, sl), -dm1, xl_s), d2, sh_a), -dm2, xh_s);
                }
            }
        }
        const float bv = bias ? bias[row] : 0.0f;
        #pragma unroll
        for (int m = 0; m < M_BATCH; ++m) {
            const float tot = sycl::reduce_over_group(sg, acc[m], sycl::plus<float>());
            if (lane == 0) {
                const size_t idx = size_t(m) * N + row;
                if (add_to_y) Y[idx] += tot + bv;
                else Y[idx] = tot + bv;
            }
        }
    }
};
#endif

namespace {
#ifdef B70_TEST_REAL_GEMM
void reference(sycl::queue& q, const uint8_t* w, const float* x, float* y, int M, int N, int K, bool add = false) {
    b70::VerifyScope verify;
    b70::launch_gemm(q, T, w, x, y, N, K, M, nullptr, add, false, false, std::nullopt,
                     b70::kernel_plan::gemv_runtime_plan());
}
void bench_reference(sycl::queue& q, const uint8_t* w, const float* x, float* y, int M, int N, int K) {
    b70::launch_gemm(q, T, w, x, y, N, K, M, nullptr, false, false, false, std::nullopt,
                     b70::kernel_plan::gemv_runtime_plan());
}
constexpr const char* kReference = "launch_gemm";
#else
// With the split of M of launch_gemm: 16, 8, and here 4 and 1.
void reference(sycl::queue& q, const uint8_t* w, const float* x, float* y, int M, int N, int K, bool add = false) {
    auto go = [&]<int MB>(int m) {
        q.parallel_for(sycl::nd_range<1>(size_t(N + 7) / 8 * 128, 128),
                       RefGemvKernel<MB>{w, x + size_t(m) * K, y + size_t(m) * N, nullptr, row_bytes(K), N, K, K / 256, add});
    };
    int m = 0;
    for (; m + 16 <= M; m += 16) go.template operator()<16>(m);
    for (; m + 8 <= M; m += 8) go.template operator()<8>(m);
    for (; m + 4 <= M; m += 4) go.template operator()<4>(m);
    for (; m < M; ++m) go.template operator()<1>(m);
}
void bench_reference(sycl::queue& q, const uint8_t* w, const float* x, float* y, int M, int N, int K) { reference(q, w, x, y, M, N, K); }
constexpr const char* kReference = "GemvMRKernel";
#endif

struct Scales { float d, dmin; uint8_t sc[8], mn[8]; };
Scales scales_of(const uint8_t* block) {
    Scales s;
    s.d = b70::f16_bits_to_f32(b70::rd_u16(block)), s.dmin = b70::f16_bits_to_f32(b70::rd_u16(block + 2));
    for (int j = 0; j < 8; ++j) b70::get_scale_min_k4(j, block + 4, s.sc[j], s.mn[j]);
    return s;
}
int code(const uint8_t* block, int k) { return block[16 + k / 64 * 32 + k % 32] >> (k / 32 % 2 * 4) & 15; }
// The reference, one row and one x at a time on the CPU, without the + 0.0f.
float scalar_model(const uint8_t* row, const float* x, int K) {
    float acc[16] = {};
    for (int b = 0; b < K / 256; ++b, row += kBlock, x += 256) {
        const Scales s = scales_of(row);
        for (int j = 0; j < 8; ++j)   // sub-blocks 0, 1, 4, 5 of lanes 0 to 7, and 2, 3, 6, 7 of 8 to 15, ascending for either
            for (int i = 0; i < 32; i += 4) {
                const int k = j * 32 + i;
                float& a = acc[(j / 2 % 2) * 8 + i / 4];
                float p = float(code(row, k)) * x[k], t = x[k];
                for (int c = 1; c < 4; ++c) p = std::fma(float(code(row, k + c)), x[k + c], p), t = t + x[k + c];
                a = std::fma(s.d * float(s.sc[j]), p, a);
                a = std::fma(-(s.dmin * float(s.mn[j])), t, a);
            }
    }
    for (int n = 8; n; n /= 2)
        for (int i = 0; i < n; ++i) acc[i] += acc[i + n];
    return acc[0];
}
// Weight k, as its parts d * scale * q and dmin * min.
std::pair<double, double> weight(const uint8_t* block, int k) {
    const Scales s = scales_of(block);
    return {double(s.d) * s.sc[k / 32] * code(block, k), double(s.dmin) * s.mn[k / 32]};
}

std::string label(Shape s, int M) { return "N=" + std::to_string(s.N) + " K=" + std::to_string(s.K) + " M=" + std::to_string(M); }
// NaN payloads are not promised, all other values are.
bool same(float a, float b) { return std::isnan(a) ? std::isnan(b) : std::memcmp(&a, &b, 4) == 0; }
size_t count_nan_payload_diffs(const std::vector<float>& a, const std::vector<float>& b) {
    size_t n = 0;
    for (size_t i = 0; i < std::min(a.size(), b.size()); ++i)
        if (std::isnan(a[i]) && std::isnan(b[i]) && std::memcmp(&a[i], &b[i], 4) != 0) ++n;
    return n;
}
size_t count_diffs(const std::vector<float>& a, const std::vector<float>& b) {
    size_t n = a.size() != b.size();
    for (size_t i = 0; i < std::min(a.size(), b.size()); ++i) n += !same(a[i], b[i]);
    return n;
}
float gauss(uint64_t s) {
    const double u = (double(mix(s) >> 11) + 1) * 0x1p-53, v = double(mix(s ^ 0xabcdef) >> 11) * 0x1p-53;
    return float(std::sqrt(-2 * std::log(u)) * std::cos(6.283185307179586 * v));
}
std::vector<float> make_x(int M, int K, uint64_t seed, bool edge) {
    std::vector<float> x(size_t(M) * K);
    float* p = x.data();
    parallel(size_t(M), [=](size_t m) {
        for (int k = 0; k < K; ++k) {
            const uint64_t s = seed + m * 1000003 + k;
            float v = gauss(s);
            const uint64_t r = mix(s ^ 0x55);
            if (!edge) {
                if (r % 1000 == 0) v *= 100;   // outliers
            } else if (m % 4 == 0) {
                v = std::ldexp(v, -120 - int(r % 30));   // products underflow
            } else if (m % 4 == 1) {
                v = r % 3 ? std::copysign(0.0f, v) : std::ldexp(v, -149 + int(r >> 8) % 4);   // zeros and the smallest denormals
            } else if (m % 4 == 2) {
                v = std::ldexp(v, int(r % 60) - 30);   // cancellation at all scales
            }
            p[m * size_t(K) + k] = v;
        }
    });
    return x;
}

template <class T>
struct Dev {
    sycl::queue& q;
    T* p;
    size_t n;
    Dev(sycl::queue& q_, size_t n_) : q(q_), p(sycl::aligned_alloc_device<T>(64, n_, q_)), n(n_) {
        if (!p) throw std::runtime_error("device allocation failed");
    }
    Dev(sycl::queue& q_, const std::vector<T>& v) : Dev(q_, v.size()) { q.memcpy(p, v.data(), n * sizeof(T)).wait_and_throw(); }
    Dev(const Dev&) = delete;
    ~Dev() {
        try { q.wait(); } catch (...) {}
        try { sycl::free(p, q); } catch (...) {}
    }
    std::vector<T> host() const {
        std::vector<T> v(n);
        q.memcpy(v.data(), p, n * sizeof(T)).wait_and_throw();
        return v;
    }
};

constexpr float kGuard = 12345.5f;
constexpr size_t kPad = 4096;
// y between two guards; y0: what it holds before.
template <class Launch>
std::vector<float> run(sycl::queue& q, size_t values, Launch launch, const std::vector<float>* y0 = nullptr) {
    Dev<float> y(q, values + 2 * kPad);
    q.fill(y.p, kGuard, y.n);
    if (y0) q.memcpy(y.p + kPad, y0->data(), values * 4);
    launch(y.p + kPad);
    q.wait_and_throw();
    auto v = y.host();
    bool clean = true;
    for (size_t i = 0; i < kPad; ++i) clean &= v[i] == kGuard && v[v.size() - 1 - i] == kGuard;
    check(clean, "wrote outside y");
    return {v.begin() + kPad, v.end() - kPad};
}

struct Case {
    Shape s;
    std::vector<uint8_t> raw;
    Dev<uint8_t> w, perm;
    Case(sycl::queue& q, Shape s_, std::vector<uint8_t> raw_) : s(s_), raw(std::move(raw_)), w(q, raw), perm(q, raw) {
        check(q4k::permute_matrix_gpu(q, T, perm.p, s.N, s.K), "permute");
    }
    const uint8_t* block(int row, int b) const { return raw.data() + size_t(row) * row_bytes(s.K) + size_t(b) * kBlock; }
    static std::vector<uint8_t> random(Shape s, bool edge) {
        std::vector<uint8_t> v(bytes_of(s));
        fill_weights(v.data(), v.size(), 77 + s.K, edge);
        return v;
    }
};

void test_perm(sycl::queue& q) {
    test_layout();
    for (const Shape s : {Shape{16, 256}, {48, 512}, {4096, 6656}, {6656, 4096}, {19968, 6656}, {6656, 19968}}) {   // the last two in several passes
        const auto raw = Case::random(s, false);
        auto cpu = raw;
        const std::string l = label(s, 0);
        check(q4k::permute_matrix_cpu(T, cpu.data(), s.N, s.K), l + " permute cpu");
        Dev<uint8_t> d(q, raw);
        check(q4k::permute_matrix_gpu(q, T, d.p, s.N, s.K) && d.host() == cpu, l + " gpu == cpu");
        check(q4k::unpermute_matrix_gpu(q, T, d.p, s.N, s.K) && d.host() == raw, l + " gpu roundtrip");
    }
    std::printf("perm: done\n");
}

void test_refusals(sycl::queue& q) {
    sycl::queue ooo(q.get_context(), q.get_device());
    const Dev<float> f(q, 8192);
    const Dev<uint8_t> w(q, 16384);
    auto refused = [&](sycl::queue& on, uint32_t t, const uint8_t* wp, const float* x, float* y, int M, int N, int K) {
        return !q4k::launch_exact_fp32(on, t, wp, x, y, M, N, K) && !q4k::launch_fast_dpas(on, t, wp, x, y, M, N, K);
    };
    float* const y = f.p + 4096;
    check(refused(q, T, w.p, f.p + 1, y, 2, 16, 256) && refused(q, T, w.p, f.p + 4, y, 1, 16, 256), "x off a 64-byte boundary is refused");
    check(refused(q, T, w.p, f.p, y + 1, 1, 16, 256) && refused(q, T, w.p, f.p, y + 1, 2, 16, 256), "y off a 16-byte boundary is refused");
    check(refused(q, T, w.p + 2, f.p, y, 2, 16, 256), "w off a 4-byte boundary is refused");
    check(refused(q, T, w.p, f.p, nullptr, 2, 16, 256) && refused(q, T, nullptr, f.p, y, 1, 16, 256), "null pointers are refused");
    check(refused(q, T, w.p, f.p, y, 0, 16, 256) && refused(q, T, w.p, f.p, y, 2, 8, 256) && refused(q, T, w.p, f.p, y, 2, 16, 128), "bad shapes are refused");
    check(refused(ooo, T, w.p, f.p, y, 1, 16, 256) && refused(ooo, T, w.p, f.p, y, 2, 16, 256), "an out-of-order queue is refused");
    check(!q4k::permute_matrix_gpu(q, T, w.p + 2, 16, 256) && !q4k::permute_matrix_gpu(ooo, T, w.p, 16, 256), "so they are by permute_matrix_gpu");
    check(refused(q, b70::GGML_Q4_K_P, w.p, f.p, y, 1, 16, 256) && refused(q, b70::GGML_Q5_K, w.p, f.p, y, 1, 16, 256), "other types are refused");
}

// All pairs of these for d and dmin, one per row. FP16 bits.
constexpr uint16_t kSpecial[] = {0x7c00, 0xfc00, 0x0000, 0x8000, 0x0001, 0x8001, 0x03ff, 0x7bff, 0xfbff, 0x3c00, 0xbc01, 0x0400, 0x7e00};
void test_special_scales(sycl::queue& q) {
    constexpr int S = int(std::size(kSpecial)), K = 256, N = (S * S + 15) / 16 * 16, M = K + 24;
    size_t weights = 0, infs = 0, nans = 0, zeros = 0, rounded = 0, bad = 0;
    // nonzero: no code, scale or min of 0, so that Inf stays Inf where d and dmin have opposite signs.
    for (const bool nonzero : {true, false}) {
        auto raw = Case::random({N, K}, false);
        for (int r = 0; r < N; ++r) {
            uint8_t* const b = raw.data() + size_t(r) * kBlock;
            if (nonzero) {
                for (int i = 4; i < 12; ++i) b[i] |= 0x41;
                for (size_t i = 12; i < kBlock; ++i) b[i] |= 0x11;
            }
            set_scales(b, kSpecial[r % S], kSpecial[r / S % S]);
        }
        const Case c(q, {N, K}, raw);
        // One x per column: with finite scales y is the weight itself, every one of them. Then the sums.
        auto hx = make_x(M, K, 31, false);
        std::fill_n(hx.begin(), size_t(K) * K, 0.0f);
        for (int k = 0; k < K; ++k) hx[size_t(k) * K + k] = 1.0f;
        std::fill_n(hx.begin() + size_t(K) * K, size_t(8) * K, 1.0f);
        const Dev<float> x(q, hx);
        const size_t n = size_t(M) * N;
        const auto ref = run(q, n, [&](float* y) { reference(q, c.w.p, x.p, y, M, N, K); });
        for (const int step : {16, 8, 4, 1}) {   // the same rows through all four kernels
            const auto got = run(q, n, [&](float* y) {
                for (int m = 0; m < M; m += step)
                    check(q4k::launch_exact_fp32(q, T, c.perm.p, x.p + size_t(m) * K, y + size_t(m) * N, std::min(step, M - m), N, K), "exact launch");
            });
            const size_t d = count_diffs(ref, got);
            const size_t nan_pd = count_nan_payload_diffs(ref, got);
            if (nan_pd) std::printf("exact special scales, %d rows: nan_payload_diffs=%zu (informational)\n", step, nan_pd);
            check(d == 0, "special scales, " + std::to_string(step) + " rows: " + std::to_string(d) + " values differ");
            bad += d;
            for (int r = 0; r < N; ++r) {
                if ((kSpecial[r % S] & 0x7c00) == 0x7c00 || (kSpecial[r / S % S] & 0x7c00) == 0x7c00) continue;
                for (int k = 0; k < K; ++k) {
                    const auto [p, sub] = weight(c.block(r, 0), k);   // both exact in FP32, their difference is rounded once
                    ++weights;
                    const bool ok = same(float(p - sub) + 0.0f, got[size_t(k) * N + r]);
                    rounded += double(float(p - sub)) != p - sub;
                    bad += !ok;
                    if (!ok) check(false, "weight " + std::to_string(k) + " of row " + std::to_string(r));
                }
            }
        }
        for (const float v : ref) infs += std::isinf(v), nans += std::isnan(v), zeros += v == 0;
    }
    check(infs > 100 && nans > 1000 && zeros > 1000 && rounded > 1000, "special values were exercised");
    std::printf("exact special scales: single weights=%zu (%zu of them round), reference has %zu Inf, %zu NaN, %zu zero; wrong=%zu\n", weights, rounded,
                infs, nans, zeros, bad);
}

// Which columns share a lane, and what is fused. All weights are 1, or 1 and 1 + 2^-10.
void test_order(sycl::queue& q) {
    const Shape s{16, 256};
    std::vector<uint8_t> raw(bytes_of(s));
    for (size_t i = 0; i < raw.size(); i += kBlock) {
        std::memset(&raw[i], 0, kBlock);
        set_scales(&raw[i], 0x3c00, 0x3c00);
        std::memset(&raw[i + 4], 1, 4);              // scales of 1 in sub-blocks 0-3, 4-7 below; mins 0
        for (int j = 12; j < 16; ++j) raw[i + j] = 1;
        std::memset(&raw[i + 16], 0x11, 128);
    }
    const Case c(q, s, raw);
    struct Probe { int col[3]; float x[3], want; const char* what; };
    const Probe probes[] = {
        // 1 + 2^-24 is 1, and 2^-24 - 1 is exact: 2^-24 is lost only where it meets the 1 before the -1.
        {{0, 4, 5}, {1.0f, 0x1p-24f, -1.0f}, 0x1p-24f, "x[0, 4, 5]: lanes 0, 1, 1"},
        {{0, 1, 4}, {1.0f, 0x1p-24f, -1.0f}, 0.0f, "x[0, 1, 4]: lanes 0, 0, 1"},
        {{0, 32, 4}, {1.0f, -1.0f, 0x1p-24f}, 0x1p-24f, "x[0, 32, 4]: lanes 0, 0, 1"},
        {{0, 64, 4}, {1.0f, -1.0f, 0x1p-24f}, 0x1p-24f, "x[0, 64, 4]: lanes 0, 8, 1"},
        {{0, 1, 2}, {1.0f, 0x1p-24f, -1.0f}, 0.0f, "x[0, 1, 2]: one sum of four, from the left"},
        {{1, 2, 0}, {0x1p-24f, -1.0f, 1.0f}, 0.0f, "x[1, 2, 0]: the same"},
    };
    size_t bad = 0;
    for (const Probe& p : probes)
        for (const int M : {1, 4, 8, 16}) {
            std::vector<float> hx(size_t(M) * s.K);
            for (int m = 0; m < M; ++m)
                for (int i = 0; i < 3; ++i) hx[size_t(m) * s.K + p.col[i]] = p.x[i];
            const Dev<float> x(q, hx);
            const size_t n = size_t(M) * s.N;
            const auto ref = run(q, n, [&](float* y) { reference(q, c.w.p, x.p, y, M, s.N, s.K); });
            const auto got = run(q, n, [&](float* y) { q4k::launch_exact_fp32(q, T, c.perm.p, x.p, y, M, s.N, s.K); });
            const float model = scalar_model(raw.data(), hx.data(), s.K);
            const bool ok = count_diffs(ref, got) == 0 && same(model, got[0]) && got[0] == p.want;
            bad += !ok;
            check(ok, std::string(p.what) + " M=" + std::to_string(M) + ": " + std::to_string(got[0]) + ", reference " + std::to_string(ref[0]));
        }
    // q0 x0 is rounded and q1 x1 is not: 3 (1 + 2^-23) - 3 (1 + 2^-23) is the rounding error of the first product, not 0.
    std::memset(&raw[16], 0x33, 128);
    for (size_t i = kBlock; i < raw.size(); i += kBlock) std::memcpy(&raw[i], &raw[0], kBlock);
    const Case c3(q, s, raw);
    std::vector<float> hx(s.K);
    hx[0] = 0x1.000002p0f, hx[1] = -0x1.000002p0f;
    const Dev<float> x(q, hx);
    const auto ref = run(q, s.N, [&](float* y) { reference(q, c3.w.p, x.p, y, 1, s.N, s.K); });
    const auto got = run(q, s.N, [&](float* y) { q4k::launch_exact_fp32(q, T, c3.perm.p, x.p, y, 1, s.N, s.K); });
    const bool ok = count_diffs(ref, got) == 0 && got[0] != 0 && same(scalar_model(raw.data(), hx.data(), s.K), got[0]);
    check(ok, "the first product is rounded, the second fused");
    std::printf("exact order of the sums: %zu of %zu probes wrong; rounded first product: %a, reference %a\n", bad, std::size(probes) * 4, got[0], ref[0]);
}

// x[m] is the smallest denormal against the sign of row m, so every product of that row rounds to -0.0f and so does the sum.
void test_negative_zero(sycl::queue& q) {
    const Shape s{32, 512};
    auto raw = Case::random(s, false);
    for (size_t i = 0; i < raw.size(); i += kBlock) {   // all d of one sign per row, below 2^-14, and dmin a zero of the other sign
        const int r = int(i / row_bytes(s.K));
        const uint16_t sign = r % 2 ? 0x8000 : 0;
        set_scales(&raw[i], uint16_t(1 | sign), uint16_t(sign ^ 0x8000));
        for (int j = 4; j < 16; ++j) raw[i + j] |= 0x11;
        for (int j = 16; j < int(kBlock); ++j) raw[i + j] = 0x11;
    }
    const Case c(q, s, raw);
    size_t negative = 0, bad = 0;
    for (const int M : {1, 4, 8, 16, 32}) {
        std::vector<float> hx(size_t(M) * s.K);
        for (int m = 0; m < M; ++m) std::fill_n(hx.begin() + size_t(m) * s.K, s.K, m % 2 ? 0x1p-149f : -0x1p-149f);
        const Dev<float> x(q, hx);
        const size_t n = size_t(M) * s.N;
        const auto got = run(q, n, [&](float* y) { q4k::launch_exact_fp32(q, T, c.perm.p, x.p, y, M, s.N, s.K); });
        bad += count_diffs(run(q, n, [&](float* y) { reference(q, c.w.p, x.p, y, M, s.N, s.K); }), got);
        for (int m = 0; m < M; ++m)
            for (int r = 0; r < s.N; ++r) {
                const float v = scalar_model(c.block(r, 0), hx.data() + size_t(m) * s.K, s.K);
                negative += v == 0 && std::signbit(v);
                bad += !same(v + 0.0f, got[size_t(m) * s.N + r]);
            }
        // Added to -0.0f they give +0.0f.
        const std::vector<float> y0(n, -0.0f);
        const auto sum = run(q, n, [&](float* y) { q4k::launch_exact_fp32(q, T, c.perm.p, x.p, y, M, s.N, s.K, true); }, &y0);
        bad += count_diffs(run(q, n, [&](float* y) { reference(q, c.w.p, x.p, y, M, s.N, s.K, true); }, &y0), sum);
    }
    std::printf("exact tiny products: %zu sums of -0.0f before the + 0.0f, wrong: %zu\n", negative, bad);
    check(bad == 0 && negative == 61 * 16, "tiny products");
}

struct Tally { size_t values = 0, diffs = 0, denormals = 0, nans = 0, model = 0, model_diffs = 0; };
void compare_exact(sycl::queue& q, const Case& c, int M, bool edge, const std::string& what, Tally& t) {
    const Shape s = c.s;
    const auto hx = make_x(M, s.K, 9 + M, edge);
    const Dev<float> x(q, hx);
    const size_t n = size_t(M) * s.N;
    const auto ref = run(q, n, [&](float* y) { reference(q, c.w.p, x.p, y, M, s.N, s.K); });
    const auto got = run(q, n, [&](float* y) { check(q4k::launch_exact_fp32(q, T, c.perm.p, x.p, y, M, s.N, s.K), "exact launch"); });
    const size_t bad = count_diffs(ref, got);
    check(bad == 0, what + label(s, M) + " exact: " + std::to_string(bad) + " values differ");
    // On top of a y that cancels most of some sums.
    std::vector<float> y0(n);
    for (size_t i = 0; i < n; ++i) y0[i] = i % 3 == 0 ? -ref[i] : i % 3 == 1 ? std::copysign(0.0f, float(i & 2) - 1) : float(i % 101) * 0.37f - 18;
    const auto radd = run(q, n, [&](float* y) { reference(q, c.w.p, x.p, y, M, s.N, s.K, true); }, &y0);
    const auto add = run(q, n, [&](float* y) { check(q4k::launch_exact_fp32(q, T, c.perm.p, x.p, y, M, s.N, s.K, true), "exact launch"); }, &y0);
    const size_t bad_add = count_diffs(radd, add);
    check(bad_add == 0, what + label(s, M) + " add_to_y: " + std::to_string(bad_add) + " values differ");
    for (const float v : ref) t.denormals += std::fpclassify(v) == FP_SUBNORMAL, t.nans += std::isnan(v);
    t.diffs += bad + bad_add;
    t.values += 2 * n;
    // The scalar model on a few rows: it does not share the GPU's idea of anything.
    std::vector<int> wrong(8 * M);
    int* const pw = wrong.data();
    parallel(wrong.size(), [&, pw](size_t j) {
        const int m = int(j / 8), r = int((j % 8) * (s.N - 1) / 7);
        pw[j] = !same(scalar_model(c.block(r, 0), hx.data() + size_t(m) * s.K, s.K) + 0.0f, got[size_t(m) * s.N + r]);
    });
    const size_t mb = std::count(wrong.begin(), wrong.end(), 1);
    check(mb == 0, what + label(s, M) + " scalar model: " + std::to_string(mb) + " values differ");
    t.model += wrong.size(), t.model_diffs += mb;
}
void print(const char* what, const Tally& t) {
    std::printf("exact %s against %s: values=%zu diffs=%zu (reference: %zu denormal, %zu NaN) scalar_model=%zu diffs=%zu\n", what, kReference, t.values,
                t.diffs, t.denormals, t.nans, t.model, t.model_diffs);
    std::fflush(stdout);
}

void test_exact(sycl::queue& q, bool quick) {
    test_refusals(q);
    Tally t;
    for (const Shape s : {Shape{16, 256}, {48, 1024}, {4096, 6656}, {6656, 4096}, {19968, 6656}, {6656, 19968}})
        for (const bool edge : {false, true}) {
            const bool small = s.N <= 48;
            if (quick && s.N > 4096) continue;
            const Case c(q, s, Case::random(s, edge));
            for (const int M : small ? std::vector<int>{1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64, 512} : std::vector<int>{1, 3, 4, 7, 8, 16, 33})
                compare_exact(q, c, M, edge, edge ? "edge " : "", t);
        }
    print("random and edge", t);
    check(t.denormals > 1000, "denormal outputs were exercised");
    test_special_scales(q);
    test_order(q);
    test_negative_zero(q);
    // P2-3: nonfinite activations (+Inf, -Inf, NaN) + add_to_y fixture, reporting NaN payload diffs separately.
    {
        const Shape s{16, 256};
        const int M = 8;
        const Case c(q, s, Case::random(s, true));
        auto hx = make_x(M, s.K, 99, true);
        hx[0] = std::numeric_limits<float>::infinity();
        hx[1] = -std::numeric_limits<float>::infinity();
        hx[2] = std::numeric_limits<float>::quiet_NaN();
        hx[size_t(s.K) + 17] = std::numeric_limits<float>::infinity();
        hx[size_t(2) * s.K + 33] = -std::numeric_limits<float>::infinity();
        hx[size_t(3) * s.K + 65] = std::numeric_limits<float>::quiet_NaN();
        const Dev<float> x(q, hx);
        const size_t n = size_t(M) * s.N;
        std::vector<float> y0(n, 1.5f);
        y0[3] = -std::numeric_limits<float>::infinity();
        y0[7] = std::numeric_limits<float>::quiet_NaN();
        const auto ref = run(q, n, [&](float* y) { reference(q, c.w.p, x.p, y, M, s.N, s.K, true); }, &y0);
        const auto got = run(q, n, [&](float* y) { check(q4k::launch_exact_fp32(q, T, c.perm.p, x.p, y, M, s.N, s.K, true), "nonfinite x add_to_y launch"); }, &y0);
        const size_t nf_diffs = count_diffs(ref, got);
        const size_t nan_payload_diffs = count_nan_payload_diffs(ref, got);
        std::printf("exact nonfinite x + add_to_y: diffs=%zu nan_payload_diffs=%zu (payload diffs informational)\n",
                    nf_diffs, nan_payload_diffs);
        check(nf_diffs == 0, "nonfinite x + add_to_y diffs");
    }
#ifdef B70_TEST_REAL_GEMM
    // P1-1: explicit comparison against non-VerifyScope launch_gemm at M>=8 (2-plane BF16 XMX).
    {
        const Shape s{4096, 6656};
        const Case c(q, s, Case::random(s, false));
        for (const int M : {8, 16, 32, 33, 188, 256}) {
            const Dev<float> x(q, make_x(M, s.K, 123 + M, false));
            const size_t n = size_t(M) * s.N;
            const auto ex = run(q, n, [&](float* y) { check(q4k::launch_exact_fp32(q, T, c.perm.p, x.p, y, M, s.N, s.K), "exact launch"); });
            const auto raw_xmx = run(q, n, [&](float* y) {
                b70::launch_gemm(q, T, c.w.p, x.p, y, s.N, s.K, M, nullptr, false, false, false, std::nullopt,
                                 b70::kernel_plan::gemv_runtime_plan());
            });
            double d2 = 0, r2 = 0;
            for (size_t i = 0; i < n; ++i) {
                const double d = double(ex[i]) - double(raw_xmx[i]);
                d2 += d * d;
                r2 += double(raw_xmx[i]) * double(raw_xmx[i]);
            }
            const bool norms_ok = std::isfinite(d2) && std::isfinite(r2) && r2 > 0.0;
            const double rel = norms_ok ? std::sqrt(d2 / r2) : std::numeric_limits<double>::quiet_NaN();
            std::printf("exact vs non-verify launch_gemm (informational, 2-plane BF16 XMX) M=%d relL2=%.3g\n", M, rel);
            check(norms_ok && std::isfinite(rel), "non-verify launch_gemm norms positive and relL2 finite");
        }
    }
#endif
}

// launch_fast_dpas against FP64 on a few rows, against the exact kernel on all, and its tiles and teams against each other.
struct Errors { double fp64 = 0, all = 0, max = 0, exact = 0; size_t tiles_differ = 0; };
void compare_dpas(sycl::queue& q, const Case& c, int M, const std::string& what, Errors& worst) {
    const Shape s = c.s;
    constexpr int kRows = 16;
    auto row_of = [&](int r) { return int(int64_t(r) * (s.N - 1) / (kRows - 1)); };
    const std::string l = what + label(s, M);
    const auto hx = make_x(M, s.K, 5 + M, false);
    const Dev<float> x(q, hx);
    const size_t n = size_t(M) * s.N;
    check(q4k::can_dispatch(T, s.N, s.K, M), l + " can_dispatch");
    const auto got = run(q, n, [&](float* y) { check(q4k::launch_fast_dpas(q, T, c.perm.p, x.p, y, M, s.N, s.K), "dpas launch"); });
    const auto ex = run(q, n, [&](float* y) { check(q4k::launch_exact_fp32(q, T, c.perm.p, x.p, y, M, s.N, s.K), "exact launch"); });
    // M = 1 is the exact kernel. From M = 2 on x is rounded to FP16, so other bits show that DPAS ran and not a fallback.
    const size_t moved = count_diffs(got, ex);
    check(M == 1 ? moved == 0 : moved > 0, l + " dpas: " + std::to_string(moved) + " values differ from the exact kernel");
    std::vector<float> y0(n), want(n);
    for (size_t i = 0; i < n; ++i) y0[i] = float(i % 101) - 50, want[i] = y0[i] + got[i];
    const auto add = run(q, n, [&](float* y) { check(q4k::launch_fast_dpas(q, T, c.perm.p, x.p, y, M, s.N, s.K, true), "dpas launch"); }, &y0);
    check(count_diffs(want, add) == 0, l + " dpas add_to_y");
    if (M > 1) {
        const q4k::dev::Geometry g{reinterpret_cast<const uint32_t*>(c.perm.p), x.p, nullptr, M, s.N, s.K, false};
        auto with = [&]<class Kernel, int MT>() {
            return run(q, n, [&](float* y) { auto a = g; a.Y = y; q4k::submit<Kernel, MT>(q, a); });
        };
        const size_t d = count_diffs(got, with.template operator()<q4k::dev::Q4kDpasKernel<8, 1>, 8>()) +
                         count_diffs(got, with.template operator()<q4k::dev::Q4kDpasKernel<16, 1>, 16>()) +
                         count_diffs(got, with.template operator()<q4k::dev::Q4kDpasKernel<16, 2>, 16>()) +
                         count_diffs(got, with.template operator()<q4k::dev::Q4kDpasKernel<32, 1>, 32>()) +
                         count_diffs(got, with.template operator()<q4k::dev::Q4kDpasKernel<32, 2>, 32>());
        check(d == 0, l + " dpas: " + std::to_string(d) + " values depend on the tile");
        worst.tiles_differ += d;
    }
    std::vector<double> ref(size_t(M) * kRows);
    double* const pr = ref.data();
    parallel(ref.size(), [&, pr](size_t j) {
        const float* xm = hx.data() + (j / kRows) * s.K;
        double sum = 0;
        for (int b = 0; b < s.K / 256; ++b, xm += 256) {
            const uint8_t* const block = c.block(row_of(int(j % kRows)), b);
            const Scales v = scales_of(block);
            for (int k = 0; k < 256; ++k) sum += (double(v.d) * v.sc[k / 32] * code(block, k) - double(v.dmin) * v.mn[k / 32]) * xm[k];
        }
        pr[j] = sum;
    });
    double e2 = 0, x2 = 0, r2 = 0, mx = 0, d2 = 0, a2 = 0;
    bool finite = true;
    for (int m = 0; m < M; ++m)
        for (int r = 0; r < kRows; ++r) {
            const size_t i = size_t(m) * s.N + row_of(r);
            const double v = ref[size_t(m) * kRows + r];
            e2 += (got[i] - v) * (got[i] - v), x2 += (ex[i] - v) * (ex[i] - v), r2 += v * v;
            mx = std::max(mx, std::abs(got[i] - v));
        }
    for (size_t i = 0; i < n; ++i) {   // every value, against the exact kernel
        finite &= std::isfinite(got[i]);
        d2 += (double(got[i]) - ex[i]) * (double(got[i]) - ex[i]), a2 += double(ex[i]) * ex[i];
    }
    const double rel = std::sqrt(e2 / r2), all = std::sqrt(d2 / a2);
    check(finite, l + " dpas: not finite");
    check(rel < 1e-3 && all < 1e-3, l + " dpas relL2 " + std::to_string(rel) + " all rows " + std::to_string(all));
    worst.fp64 = std::max(worst.fp64, rel), worst.all = std::max(worst.all, all);
    worst.max = std::max(worst.max, mx / std::sqrt(r2 / double(ref.size()))), worst.exact = std::max(worst.exact, std::sqrt(x2 / r2));
}
void print(const std::string& what, Shape s, const Errors& e) {
    std::printf("dpas %sN=%-5d K=%-5d vs FP64: relL2 <= %.3g, all_vs_exact <= %.3g, max_abs/rms <= %.3g (exact vs FP64: <= %.3g); tiles differ: %zu\n",
                what.c_str(), s.N, s.K, e.fp64, e.all, e.max, e.exact, e.tiles_differ);
    std::fflush(stdout);
}

void test_dpas(sycl::queue& q, bool quick) {
    for (const Shape s : {Shape{16, 256}, {48, 1024}, {4096, 6656}, {6656, 4096}, {19968, 6656}, {6656, 19968}}) {
        if (quick && s.N > 4096) continue;
        const Case c(q, s, Case::random(s, false));
        Errors e;
        for (const int M : s.N <= 48 ? std::vector<int>{1, 2, 5, 7, 8, 9, 15, 16, 17, 24, 25, 31, 32, 33, 63, 64, 188, 512}
                                     : std::vector<int>{1, 2, 8, 9, 16, 25, 33, 188})
            compare_dpas(q, c, M, "", e);
        print("", s, e);
    }
}

// The matrices that launch_gemm would get raw: Q4_K, big, and blocks with different scales in a row of sub-blocks.
void test_gguf(sycl::queue& q, const std::string& path) {
    const b70::GGUFFile file(path, b70::GGUFFile::SingleFileOnly{});
    std::vector<std::string> names;
    for (const auto& [n, info] : file.tensors)
        if (info.type == T && info.n_dims == 2 && info.host_ptr && q4k::valid_shape(T, int(info.ne[1]), int(info.ne[0]))) names.push_back(n);
    std::sort(names.begin(), names.end());
    size_t used = 0;
    for (const auto& n : names) {
        const auto& info = file.tensors.at(n);
        const Shape s{int(info.ne[1]), int(info.ne[0])};
        size_t uneven = 0;
        const size_t blocks = bytes_of(s) / kBlock;
        for (size_t i = 0; i < blocks; ++i) {
            const Scales v = scales_of(info.host_ptr + i * kBlock);
            uneven += std::any_of(v.sc, v.sc + 8, [&](uint8_t x) { return x != v.sc[0]; }) || std::any_of(v.mn, v.mn + 8, [&](uint8_t x) { return x != v.mn[0]; });
        }
        if (uneven == 0) continue;
        ++used;
        std::printf("gguf %s %dx%d: %zu of %zu blocks have more than one scale or min\n", n.c_str(), s.N, s.K, uneven, blocks);
        const Case c(q, s, std::vector<uint8_t>(info.host_ptr, info.host_ptr + bytes_of(s)));
        Tally t;
        for (const bool edge : {false, true})
            for (const int M : {1, 4, 8, 16, 33}) compare_exact(q, c, M, edge, n + " ", t);
        print(n.c_str(), t);
        Errors e;
        for (const int M : {2, 8, 16, 33, 188}) compare_dpas(q, c, M, n + " ", e);
        print(n + " ", s, e);
    }
    std::printf("gguf: %zu of %zu Q4_K matrices are not uniform\n", used, names.size());
    check(used > 0, "a matrix of the file was tested");
}

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return (v[(v.size() - 1) / 2] + v[v.size() / 2]) / 2;
}
void bench(sycl::queue& q, bool quick) {
    using clk = std::chrono::steady_clock;
    std::printf("bench: GB/s of weights, each counted once per launch; launch gaps included; cold DRAM. median of ABBA x3\n");
    std::printf("%-12s %4s | %12s %8s %8s | %7s %7s\n", "N x K", "M", kReference, "exact", "dpas", "exact/", "dpas/");
    for (const Shape s : {Shape{4096, 6656}, {6656, 4096}, {19968, 6656}}) {
        if (quick && s.N != 4096) continue;
        const size_t mb = bytes_of(s);
        const int copies = int((size_t(256) << 20) / mb) + 1;
        std::vector<uint8_t> raw(mb * copies);
        fill_weights(raw.data(), raw.size(), 1234, false);
        const Dev<uint8_t> w(q, raw), p(q, raw);
        for (int c = 0; c < copies; ++c) check(q4k::permute_matrix_gpu(q, T, p.p + mb * c, s.N, s.K), "bench permute");
        for (const int M : {1, 4, 8, 16, 32, 188, 512}) {
            const Dev<float> x(q, make_x(M, s.K, 21, false)), y(q, size_t(M) * s.N);
            // The reference is slow: 64 MiB, still more than L2 holds, will do from 16 rows on.
            const int nref = M >= 16 ? std::min(copies, int((size_t(64) << 20) / mb) + 1) : copies;
            auto sweep = [&](int arm) {
                const int n = arm == 0 ? nref : copies;
                const auto t0 = clk::now();
                for (int c = 0; c < n; ++c) {
                    bool ok = true;
                    if (arm == 0) bench_reference(q, w.p + mb * c, x.p, y.p, M, s.N, s.K);
                    else if (arm == 1) ok = q4k::launch_exact_fp32(q, T, p.p + mb * c, x.p, y.p, M, s.N, s.K);
                    else ok = q4k::launch_fast_dpas(q, T, p.p + mb * c, x.p, y.p, M, s.N, s.K);
                    if (!ok) throw std::runtime_error("bench: a launch was refused, " + label(s, M));
                }
                q.wait_and_throw();
                return double(mb) * n / std::chrono::duration<double>(clk::now() - t0).count() * 1e-9;
            };
            std::vector<double> r[3];
            for (int arm = 0; arm < 3; ++arm) sweep(arm);
            for (int i = 0; i < 3; ++i)
                for (const int arm : {0, 1, 2, 2, 1, 0}) r[arm].push_back(sweep(arm));
            const double g = median(r[0]), e = median(r[1]), d = median(r[2]);
            std::printf("%5dx%-6d %4d | %12.2f %8.1f %8.1f | %6.2fx %6.2fx\n", s.N, s.K, M, g, e, d, e / g, d / g);
            std::fflush(stdout);
        }
    }
}
} // namespace

int main(int argc, char** argv) {
    std::string only, gguf;
    bool quick = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--only" && i + 1 < argc) {
            only = argv[++i];
            if (only != "perm" && only != "exact" && only != "dpas" && only != "gguf" && only != "bench")
                return std::fprintf(stderr, "unknown --only '%s'\n", only.c_str()), 2;
        }
        else if (a == "--gguf" && i + 1 < argc) gguf = argv[++i];
        else if (a == "--quick") quick = true;
        else return std::fprintf(stderr, "usage: %s [--only perm|exact|dpas|gguf|bench] [--gguf FILE] [--quick]\n", argv[0]), 2;
    }
    if (only == "gguf" && gguf.empty()) return std::fprintf(stderr, "--only gguf needs --gguf FILE\n"), 2;
    try {
        sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order{});
        std::printf("%s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
        auto on = [&](const char* s) { return only.empty() || only == s; };
        if (on("perm")) test_perm(q);
        if (on("exact")) test_exact(q, quick);
        if (on("dpas")) test_dpas(q, quick);
        if (on("gguf") && !gguf.empty()) test_gguf(q, gguf);
        else if (on("gguf")) std::printf("SKIPPED gguf: no --gguf FILE\n");
        if (on("bench")) bench(q, quick);
    } catch (const std::exception& e) {
        std::printf("EXCEPTION %s\n", e.what());
        ++failures;
    }
    return summary();
}
#endif
