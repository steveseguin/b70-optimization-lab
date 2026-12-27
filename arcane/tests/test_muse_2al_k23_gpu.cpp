// Wave-2AL: muse_glimmer_k23_fast.hpp against GemvMRKernel (copied below), a scalar model of it, and FP64.
// Decoupled: no umbrella header. Compile with build.sh's flags:
//   -O2 -std=c++20 -fp-model=precise -ffp-contract=off -foffload-fp32-prec-div -foffload-fp32-prec-sqrt -fsycl-targets=intel_gpu_bmg_g31
// Built with -DB70_SHARED_HOST_ONLY (plain g++ will do) it checks the tile layout and the CPU permutation instead.
// Sections, all by default, or one of them with --only:
//   perm    CPU and GPU permutations agree, and undo themselves, memcmp
//   exact   launch_exact_fp32: memcmp with GemvMRKernel and with the scalar model; every single weight; +-Inf, +-0, denormals, far exponents
//   dpas    launch_fast_dpas against FP64, and the bits of all its tiles of x and teams, with and without B70_MUSE_IQ_DPAS_MT16=1
//   bench   ABBA with GemvMRKernel, cold: a sweep over 256 MiB of different matrices
//   tiles   the same for launch_fast_dpas with and without B70_MUSE_IQ_DPAS_MT16=1, and for the tiles it does not use; warm is one matrix
// -DB70_TEST_MT64 adds the probe with tiles of 64 rows.
// --type 0 (Q3_K), 1 (Q2_K) or all; the types and sections can run side by side, except bench and tiles. --quick: fewer shapes and M.
#include "gguf.hpp"
#include "../src/models/muse_glimmer_k23_fast.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace k23 = b70::muse::k23fast;

namespace {
struct Shape { int N, K; };
constexpr uint32_t kAllTypes[] = {b70::GGML_Q3_K, b70::GGML_Q2_K};
std::vector<uint32_t> kTypes(std::begin(kAllTypes), std::end(kAllTypes));

int checks = 0, failures = 0;
void check(bool ok, const std::string& what) {
    ++checks;
    if (!ok && ++failures <= 60) std::printf("FAIL %s\n", what.c_str());
}
const char* name(uint32_t t) { return b70::ggml_type_name(t); }
uint64_t mix(uint64_t v) {   // splitmix64: nothing for the memory compression to find
    v += 0x9e3779b97f4a7c15ull;
    v = (v ^ (v >> 30)) * 0xbf58476d1ce4e5b9ull;
    v = (v ^ (v >> 27)) * 0x94d049bb133111ebull;
    return v ^ (v >> 31);
}
size_t block_bytes(uint32_t t) { return 2 * k23::block_hw(t); }
size_t row_bytes(uint32_t t, int K) { return size_t(K / 256) * block_bytes(t); }
size_t bytes_of(uint32_t t, Shape s) { return size_t(s.N) * row_bytes(t, s.K); }

template <class F>
void parallel(size_t n, F f) {
    const size_t nt = std::clamp<size_t>(std::thread::hardware_concurrency(), 1, 16);
    std::vector<std::thread> ts;
    for (size_t t = 0; t < nt; ++t) ts.emplace_back([=] { for (size_t i = t; i < n; i += nt) f(i); });
    for (auto& t : ts) t.join();
}

// d, and dmin of Q2_K.
void set_scales(uint32_t t, uint8_t* block, uint16_t d, uint16_t dmin) {
    std::memcpy(block + (t == b70::GGML_Q3_K ? 108 : 80), &d, 2);
    if (t == b70::GGML_Q2_K) std::memcpy(block + 82, &dmin, 2);
}
// Random blocks. Their scales are random FP16 of either sign: 2^-14 .. 2^-7, or with edge anything finite, denormals and zeros included.
void fill_weights(uint32_t t, uint8_t* p, size_t bytes, uint64_t seed, bool edge) {
    const size_t bb = block_bytes(t);
    parallel(bytes / bb, [=](size_t i) {
        uint8_t* b = p + i * bb;
        for (size_t j = 0; j < bb; j += 8) {
            const uint64_t v = mix(seed + i * 256 + j);
            std::memcpy(b + j, &v, std::min<size_t>(8, bb - j));
        }
        auto scale = [&](uint32_t salt) {
            const uint32_t r = uint32_t(mix(seed ^ (i * 977 + salt)));
            if (!edge) return uint16_t((r & 0x83ffu) | ((1 + (r >> 16) % 8) << 10));
            return uint16_t(r % 7 == 0 ? r & 0x8000u : r % 7 < 3 ? r & 0x83ffu : (r & 0x83ffu) | ((r >> 16) % 31) << 10);
        };
        set_scales(t, b, scale(5), scale(6));
    });
}

void test_layout() {
    for (const uint32_t t : kTypes) {
        const std::string l = name(t);
        const size_t hw = k23::block_hw(t);
        check(hw * 2 == b70::ggml_block_bytes(t) && k23::tile_dw(t) == hw * 8, l + " sizes");
        for (const int K : {256, 6656, 19968}) {
            const auto map = k23::band_map(t, K);
            const size_t row_hw = size_t(K / 256) * hw;
            std::vector<int> seen(16 * hw);
            bool ok = map.size() == 16 * hw;
            for (const uint32_t v : map) ok = ok && v / row_hw < 16 && v % row_hw < hw && ++seen[v / row_hw * hw + v % row_hw] == 1;
            check(ok, l + " band_map is a bijection, K=" + std::to_string(K));
        }
        // The first halfword of every field of row 5, against the GGUF block spelled out.
        const auto map = k23::band_map(t, 256);
        const bool q3 = t == b70::GGML_Q3_K;
        bool ok = true;
        for (size_t d = 0; d < hw / 2; ++d) {
            const size_t want = q3 ? (d < 16 ? 16 + 2 * d : d < 24 ? 2 * (d - 16) : 48 + 2 * (d - 24)) : d < 16 ? 8 + 2 * d : d < 20 ? 2 * (d - 16) : 40;
            ok = ok && map[d * 32 + 10] == 5 * hw + want && map[d * 32 + 11] == 5 * hw + want + 1;
        }
        if (q3) ok = ok && map[27 * 32 + 5] == 5 * hw + 54;
        check(ok, l + " fields");
        for (const Shape s : {Shape{16, 256}, {48, 512}, {256, 6656}, {32, 19968}}) {
            std::vector<uint8_t> raw(bytes_of(t, s));
            fill_weights(t, raw.data(), raw.size(), 1 + s.N, false);
            auto v = raw;
            check(k23::permute_matrix_cpu(t, v.data(), s.N, s.K) && v != raw, l + " permute cpu");
            check(k23::unpermute_matrix_cpu(t, v.data(), s.N, s.K) && v == raw, l + " cpu roundtrip");
        }
        uint32_t w = 0;
        check(!k23::permute_matrix_cpu(t, &w, 8, 256) && !k23::permute_matrix_cpu(t, &w, 16, 128) && !k23::permute_matrix_cpu(t, nullptr, 16, 256),
              "bad shapes are refused");
    }
    uint32_t w = 0;
    check(!k23::supported_type(b70::GGML_Q4_K) && !k23::permute_matrix_cpu(b70::GGML_Q4_K, &w, 16, 256), "other types are refused");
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
    check(!k23::can_dispatch(b70::GGML_Q3_K, 16, 256, 1), "no dispatch in this build");
    std::printf("test_muse_2al_k23_gpu: GPU sections skipped (B70_XE_LPG/host-only)\n");
    return summary();
}
#else

// GemvMRKernel<WType, M_BATCH, 1> of xe2_gemv.hpp for Q2_K and Q3_K, with its visit_k23_lane, and the split of M of launch_gemm: at most 8.
template <uint32_t WType, int M_BATCH>
struct RefGemvKernel {
    const uint8_t* W;
    const float* X;
    float* Y;
    size_t row_bytes;
    int N, K, n_blocks;
    bool add_to_y;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>,
                                                           sycl::ext::oneapi::experimental::sub_group_size<16>};
    }
    void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const int lane = int(sg.get_local_linear_id()), row = int(it.get_group(0)) * 8 + int(sg.get_group_linear_id());
        if (row >= N) return;
        float acc[M_BATCH];
        #pragma unroll
        for (int m = 0; m < M_BATCH; ++m) acc[m] = 0.0f;
        for (int b = 0; b < n_blocks; ++b) {
            const uint8_t* blk = W + size_t(row) * row_bytes + size_t(b) * (WType == b70::GGML_Q2_K ? 84 : 110);
            for (int i = lane; i < 256; i += 16) {
                const float weight = b70::dequant_k23_value<WType>(blk, i);
                #pragma unroll
                for (int m = 0; m < M_BATCH; ++m) acc[m] = b70::mac(acc[m], weight, X[size_t(m) * K + b * 256 + i]);
            }
        }
        #pragma unroll
        for (int m = 0; m < M_BATCH; ++m) {
            const float tot = sycl::reduce_over_group(sg, acc[m], sycl::plus<float>());
            if (lane == 0) {
                const size_t idx = size_t(m) * N + row;
                if (add_to_y) Y[idx] += tot + 0.0f;
                else Y[idx] = tot + 0.0f;
            }
        }
    }
};

namespace {
void reference(sycl::queue& q, uint32_t t, const uint8_t* w, const float* x, float* y, int M, int N, int K, bool add = false) {
    k23::with_type(t, [&]<uint32_t T>() {
        auto go = [&]<int MB>(int m) {
            q.parallel_for(sycl::nd_range<1>(size_t(N + 7) / 8 * 128, 128),
                           RefGemvKernel<T, MB>{w, x + size_t(m) * K, y + size_t(m) * N, row_bytes(T, K), N, K, K / 256, add});
        };
        int m = 0;
        for (; m + 8 <= M; m += 8) go.template operator()<8>(m);
        for (; m + 4 <= M; m += 4) go.template operator()<4>(m);
        for (; m < M; ++m) go.template operator()<1>(m);
    });
}
// The same, one row and one x at a time on the CPU, without the + 0.0f.
float scalar_model(uint32_t t, const uint8_t* row, const float* x, int K) {
    float acc[16] = {};
    k23::with_type(t, [&]<uint32_t T>() {
        for (int k = 0; k < K; ++k)   // ascending within every lane k % 16
            acc[k % 16] = std::fma(b70::dequant_k23_value<T>(row + size_t(k / 256) * block_bytes(T), k % 256), x[k], acc[k % 16]);
    });
    for (int n = 8; n; n /= 2)
        for (int i = 0; i < n; ++i) acc[i] += acc[i + n];
    return acc[0];
}
float weight(uint32_t t, const uint8_t* block, int i) {
    return t == b70::GGML_Q3_K ? b70::dequant_k23_value<b70::GGML_Q3_K>(block, i) : b70::dequant_k23_value<b70::GGML_Q2_K>(block, i);
}

std::string label(uint32_t t, Shape s, int M) {
    return std::string(name(t)) + " N=" + std::to_string(s.N) + " K=" + std::to_string(s.K) + " M=" + std::to_string(M);
}
// NaN payloads are not promised, all other values are.
bool same(float a, float b) { return std::isnan(a) ? std::isnan(b) : std::memcmp(&a, &b, 4) == 0; }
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
    uint32_t t;
    Shape s;
    std::vector<uint8_t> raw;
    Dev<uint8_t> w, perm;
    Case(sycl::queue& q, uint32_t t_, Shape s_, std::vector<uint8_t> raw_) : t(t_), s(s_), raw(std::move(raw_)), w(q, raw), perm(q, raw) {
        check(k23::permute_matrix_gpu(q, t, perm.p, s.N, s.K), "permute");
    }
    static std::vector<uint8_t> random(uint32_t t, Shape s, bool edge) {
        std::vector<uint8_t> v(bytes_of(t, s));
        fill_weights(t, v.data(), v.size(), 77 + s.K, edge);
        return v;
    }
};

void test_perm(sycl::queue& q) {
    test_layout();
    for (const uint32_t t : kTypes)
        for (const Shape s : {Shape{16, 256}, {48, 512}, {6656, 6656}, {19968, 6656}, {6656, 19968}}) {   // the last two in several passes
            const auto raw = Case::random(t, s, false);
            auto cpu = raw;
            const std::string l = label(t, s, 0);
            check(k23::permute_matrix_cpu(t, cpu.data(), s.N, s.K), l + " permute cpu");
            Dev<uint8_t> d(q, raw);
            check(k23::permute_matrix_gpu(q, t, d.p, s.N, s.K) && d.host() == cpu, l + " gpu == cpu");
            check(k23::unpermute_matrix_gpu(q, t, d.p, s.N, s.K) && d.host() == raw, l + " gpu roundtrip");
        }
    std::printf("perm: done\n");
}

void test_refusals(sycl::queue& q) {
    sycl::queue ooo(q.get_context(), q.get_device());
    const Dev<float> f(q, 8192);
    const Dev<uint8_t> w(q, 16384);
    auto refused = [&](sycl::queue& on, uint32_t t, const uint8_t* wp, const float* x, float* y, int M, int N, int K) {
        return !k23::launch_exact_fp32(on, t, wp, x, y, M, N, K) && !k23::launch_fast_dpas(on, t, wp, x, y, M, N, K);
    };
    float* const y = f.p + 4096;
    for (const uint32_t t : kTypes) {
        check(refused(q, t, w.p, f.p + 1, y, 2, 16, 256), "x off a 64-byte boundary is refused");
        check(refused(q, t, w.p, f.p, y + 1, 1, 16, 256) && refused(q, t, w.p, f.p, y + 1, 2, 16, 256), "y off a 16-byte boundary is refused");
        check(refused(q, t, w.p + 2, f.p, y, 2, 16, 256), "w off a 4-byte boundary is refused");
        check(refused(q, t, w.p, f.p, nullptr, 2, 16, 256) && refused(q, t, nullptr, f.p, y, 1, 16, 256), "null pointers are refused");
        check(refused(q, t, w.p, f.p, y, 0, 16, 256) && refused(q, t, w.p, f.p, y, 2, 8, 256) && refused(q, t, w.p, f.p, y, 2, 16, 128),
              "bad shapes are refused");
        check(refused(ooo, t, w.p, f.p, y, 1, 16, 256) && refused(ooo, t, w.p, f.p, y, 2, 16, 256), "an out-of-order queue is refused");
        check(!k23::permute_matrix_gpu(q, t, w.p + 2, 16, 256) && !k23::permute_matrix_gpu(ooo, t, w.p, 16, 256), "so they are by permute_matrix_gpu");
    }
    check(refused(q, b70::GGML_Q4_K, w.p, f.p, y, 1, 16, 256), "other types are refused");
}

// All pairs of these for d and dmin, one per row. FP16 bits.
constexpr uint16_t kSpecial[] = {0x7c00, 0xfc00, 0x0000, 0x8000, 0x0001, 0x8001, 0x03ff, 0x7bff, 0xfbff, 0x3c00, 0xbc01, 0x0400, 0x7e00};
void test_special_scales(sycl::queue& q, uint32_t t) {
    constexpr int S = int(std::size(kSpecial)), K = 256, N = (S * S + 15) / 16 * 16;
    size_t weights = 0, infs = 0, nans = 0, zeros = 0, rounded = 0, bad = 0;
    // nonzero: no code, scale or min of 0 and all weights of a row with the sign of d, so that Inf stays Inf.
    for (const bool nonzero : {true, false}) {
        auto raw = Case::random(t, {N, K}, false);
        for (int r = 0; r < N; ++r) {
            uint8_t* const b = raw.data() + size_t(r) * block_bytes(t);
            if (nonzero && t == b70::GGML_Q3_K) std::memset(b, 0, 32), std::memset(b + 104, 0, 4);   // q - 4 and scales of -32 to -17
            if (nonzero && t == b70::GGML_Q2_K) {
                for (int i = 0; i < 16; ++i) b[i] |= 0x11;
                for (int i = 16; i < 80; ++i) b[i] |= 0x55;
            }
            set_scales(t, b, kSpecial[r % S], kSpecial[r / S % S]);
        }
        const Case c(q, t, {N, K}, raw);
        // One x per column: with finite scales y is the weight itself, every one of them. Then the sums.
        const int M = K + 24;
        auto hx = make_x(M, K, 31, false);
        std::fill_n(hx.begin(), size_t(K) * K, 0.0f);
        for (int k = 0; k < K; ++k) hx[size_t(k) * K + k] = 1.0f;
        std::fill_n(hx.begin() + size_t(K) * K, size_t(8) * K, 1.0f);
        const Dev<float> x(q, hx);
        const size_t n = size_t(M) * N;
        const auto ref = run(q, n, [&](float* y) { reference(q, t, c.w.p, x.p, y, M, N, K); });
        // The same rows through the kernels of 16, 8, 4 and 1 rows.
        for (const int step : {16, 8, 4, 1}) {
            const auto got = run(q, n, [&](float* y) {
                for (int m = 0; m < M; m += step)
                    check(k23::launch_exact_fp32(q, t, c.perm.p, x.p + size_t(m) * K, y + size_t(m) * N, std::min(step, M - m), N, K), "exact launch");
            });
            const size_t d = count_diffs(ref, got);
            check(d == 0, std::string(name(t)) + " special scales, " + std::to_string(step) + " rows: " + std::to_string(d) + " values differ");
            bad += d;
            for (int r = 0; r < N; ++r) {
                const uint8_t* const b = raw.data() + size_t(r) * block_bytes(t);
                if ((kSpecial[r % S] & 0x7c00) == 0x7c00 || (t == b70::GGML_Q2_K && (kSpecial[r / S % S] & 0x7c00) == 0x7c00)) continue;
                for (int k = 0; k < K; ++k) {
                    const float v = weight(t, b, k) + 0.0f;
                    ++weights;
                    const bool ok = same(v, got[size_t(k) * N + r]);
                    bad += !ok;
                    if (!ok) check(false, std::string(name(t)) + " weight " + std::to_string(k) + " of row " + std::to_string(r));
                }
            }
        }
        for (const float v : ref) infs += std::isinf(v), nans += std::isnan(v), zeros += v == 0;
        if (t == b70::GGML_Q2_K)   // differences that FP32 cannot hold: a rounding is at stake
            for (int r = 0; r < N; ++r)
                for (int k = 0; k < K; ++k) {
                    const uint8_t* const b = raw.data() + size_t(r) * block_bytes(t);
                    const double d = b70::f16_bits_to_f32(kSpecial[r % S]), dmin = b70::f16_bits_to_f32(kSpecial[r / S % S]);
                    const int code = b[16 + k / 128 * 32 + k % 32] >> (2 * (k / 32 % 4)) & 3;
                    const double v = d * (b[k / 16] & 15) * code - dmin * (b[k / 16] >> 4);
                    rounded += std::isfinite(v) && double(float(v)) != v;
                }
    }
    // Q3_K: 2 infinite d x 13 dmin x the 8 rows of ones, all infinite. A column of its own turns Inf * 0 of the others into NaN.
    check(infs >= 208 && nans > 1000 && zeros > 1000 && (t == b70::GGML_Q3_K || rounded > 1000), std::string(name(t)) + " special values were exercised");
    std::printf("exact %-5s special scales: single weights=%zu, reference has %zu Inf, %zu NaN, %zu zero; Q2_K weights that round: %zu; wrong=%zu\n",
                name(t), weights, infs, nans, zeros, rounded, bad);
}

// x[m] is the smallest denormal against the sign of row m, so every product of that row rounds to -0.0f and so does the sum.
void test_negative_zero(sycl::queue& q, uint32_t t) {
    const Shape s{32, 512};
    auto raw = Case::random(t, s, false);
    for (size_t i = 0; i < raw.size(); i += block_bytes(t)) {   // no weight of 0, and all below 0.5
        uint8_t* const b = &raw[i];
        const uint16_t d = uint16_t((mix(i) & 0x81ffu) | 1);
        if (t == b70::GGML_Q3_K) std::memset(b, 0, 32), std::memset(b + 104, 0, 4);
        else for (int j = 0; j < 16; ++j) b[j] |= 0x10;
        set_scales(t, b, d, uint16_t(d ^ 0x8000));
    }
    const Case c(q, t, s, raw);
    size_t negative = 0, bad = 0;
    for (const int M : {1, 4, 8, 16, 32}) {
        std::vector<float> hx(size_t(M) * s.K);
        for (int m = 0; m < M; ++m)
            for (int k = 0; k < s.K; ++k)
                hx[size_t(m) * s.K + k] = weight(t, raw.data() + size_t(m) * row_bytes(t, s.K) + size_t(k / 256) * block_bytes(t), k % 256) > 0
                                              ? -0x1p-149f : 0x1p-149f;
        const Dev<float> x(q, hx);
        const size_t n = size_t(M) * s.N;
        const auto got = run(q, n, [&](float* y) { k23::launch_exact_fp32(q, t, c.perm.p, x.p, y, M, s.N, s.K); });
        bad += count_diffs(run(q, n, [&](float* y) { reference(q, t, c.w.p, x.p, y, M, s.N, s.K); }), got);
        for (int m = 0; m < M; ++m) {
            const float v = scalar_model(t, raw.data() + size_t(m) * row_bytes(t, s.K), hx.data() + size_t(m) * s.K, s.K);
            negative += v == 0 && std::signbit(v);
            bad += !same(0.0f, got[size_t(m) * s.N + m]);
        }
        // Added to -0.0f they give +0.0f.
        const std::vector<float> y0(n, -0.0f);
        const auto sum = run(q, n, [&](float* y) { k23::launch_exact_fp32(q, t, c.perm.p, x.p, y, M, s.N, s.K, true); }, &y0);
        bad += count_diffs(run(q, n, [&](float* y) { reference(q, t, c.w.p, x.p, y, M, s.N, s.K, true); }, &y0), sum);
        for (int m = 0; m < M; ++m) bad += !same(0.0f, sum[size_t(m) * s.N + m]);
    }
    check(negative == 61, std::string(name(t)) + ": the sums are -0.0f, " + std::to_string(negative));
    check(bad == 0, std::string(name(t)) + ": and come out as +0.0f");
    std::printf("exact %-5s constructed sums of -0.0f: %zu, wrong: %zu\n", name(t), negative, bad);
}

void test_exact(sycl::queue& q, bool quick) {
    test_refusals(q);
    for (const uint32_t t : kTypes) {
        size_t values = 0, diffs = 0, denormals = 0, nans = 0, model = 0, model_diffs = 0;
        for (const Shape s : {Shape{16, 256}, {48, 1024}, {4096, 6656}, {19968, 6656}, {6656, 19968}})
            for (const bool edge : {false, true}) {
                const bool small = s.N <= 48;
                if (quick && !small && s.N != 4096) continue;
                const Case c(q, t, s, Case::random(t, s, edge));
                for (const int M : small ? std::vector<int>{1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64, 512}
                                         : std::vector<int>{1, 3, 4, 7, 8, 16, 33}) {
                    const auto hx = make_x(M, s.K, 9 + M, edge);
                    const Dev<float> x(q, hx);
                    const size_t n = size_t(M) * s.N;
                    const auto ref = run(q, n, [&](float* y) { reference(q, t, c.w.p, x.p, y, M, s.N, s.K); });
                    const auto got = run(q, n, [&](float* y) {
                        check(k23::launch_exact_fp32(q, t, c.perm.p, x.p, y, M, s.N, s.K), "exact launch");
                    });
                    const size_t bad = count_diffs(ref, got);
                    check(bad == 0, label(t, s, M) + (edge ? " edge" : "") + " exact: " + std::to_string(bad) + " values differ");
                    // On top of a y that cancels most of some sums.
                    std::vector<float> y0(n);
                    for (size_t i = 0; i < n; ++i) y0[i] = i % 3 == 0 ? -ref[i] : i % 3 == 1 ? std::copysign(0.0f, float(i & 2) - 1) : gauss(i);
                    const auto radd = run(q, n, [&](float* y) { reference(q, t, c.w.p, x.p, y, M, s.N, s.K, true); }, &y0);
                    const auto add = run(q, n, [&](float* y) { k23::launch_exact_fp32(q, t, c.perm.p, x.p, y, M, s.N, s.K, true); }, &y0);
                    const size_t bad_add = count_diffs(radd, add);
                    check(bad_add == 0, label(t, s, M) + (edge ? " edge" : "") + " add_to_y: " + std::to_string(bad_add) + " values differ");
                    for (const float v : ref) denormals += std::fpclassify(v) == FP_SUBNORMAL, nans += std::isnan(v);
                    diffs += bad + bad_add;
                    values += 2 * n;
                    // The scalar model on a few rows: it does not share the GPU's idea of anything.
                    std::vector<int> wrong(8 * M);
                    int* const pw = wrong.data();
                    parallel(size_t(8) * M, [&, pw](size_t j) {
                        const int m = int(j / 8), r = int((j % 8) * (s.N - 1) / 7);
                        const float v = scalar_model(t, c.raw.data() + size_t(r) * row_bytes(t, s.K), hx.data() + size_t(m) * s.K, s.K) + 0.0f;
                        pw[j] = !same(v, got[size_t(m) * s.N + r]);
                    });
                    const size_t mb = std::count(wrong.begin(), wrong.end(), 1);
                    check(mb == 0, label(t, s, M) + (edge ? " edge" : "") + " scalar model: " + std::to_string(mb) + " values differ");
                    model += wrong.size();
                    model_diffs += mb;
                }
            }
        std::printf("exact %-5s values=%zu diffs=%zu (reference: %zu denormal, %zu NaN) scalar_model=%zu diffs=%zu\n", name(t), values, diffs,
                    denormals, nans, model, model_diffs);
        check(denormals > 1000, std::string(name(t)) + ": denormal outputs were exercised");
        test_special_scales(q, t);
        test_negative_zero(q, t);
        std::fflush(stdout);
    }
}

// The kernels of launch_fast_dpas, and those it could use instead, by rows of x per tile and teams. 64 rows are a probe of test builds.
struct Tile { int mt, teams; };
#ifdef B70_TEST_MT64
constexpr Tile kTiles[] = {{8, 1}, {16, 1}, {16, 2}, {32, 1}, {32, 2}, {64, 1}, {64, 2}};
#else
constexpr Tile kTiles[] = {{8, 1}, {16, 1}, {16, 2}, {32, 1}, {32, 2}};
#endif
void launch_tile(sycl::queue& q, Tile tile, uint32_t t, const uint8_t* w, const float* x, float* y, int M, int N, int K) {
    const k23::dev::Geometry a{static_cast<const uint32_t*>(static_cast<const void*>(w)), x, y, M, N, K, false};
    k23::with_type(t, [&]<uint32_t T>() {
        switch (tile.mt * 10 + tile.teams) {
            case 81:  return k23::submit<k23::dev::DpasKernel<T, 8, 1>, 8>(q, a);
            case 161: return k23::submit<k23::dev::DpasKernel<T, 16, 1>, 16>(q, a);
            case 162: return k23::submit<k23::dev::DpasKernel<T, 16, 2>, 16>(q, a);
            case 321: return k23::submit<k23::dev::DpasKernel<T, 32, 1>, 32>(q, a);
            case 322: return k23::submit<k23::dev::DpasKernel<T, 32, 2>, 32>(q, a);
#ifdef B70_TEST_MT64
            case 641: return k23::submit<k23::dev::DpasKernel64<T, 1>, 64>(q, a);
            case 642: return k23::submit<k23::dev::DpasKernel64<T, 2>, 64>(q, a);
#endif
            default: throw std::runtime_error("no such tile");
        }
    });
}
struct Rollback {   // B70_MUSE_IQ_DPAS_MT16=1
    Rollback() { setenv("B70_MUSE_IQ_DPAS_MT16", "1", 1); }
    ~Rollback() { unsetenv("B70_MUSE_IQ_DPAS_MT16"); }
};

void test_dpas(sycl::queue& q, bool quick) {
    for (const uint32_t t : kTypes)
        for (const Shape s : {Shape{16, 256}, {48, 1024}, {4096, 6656}, {19968, 6656}, {6656, 19968}}) {
            const bool small = s.N <= 48;
            if (quick && !small && s.N != 4096) continue;
            const Case c(q, t, s, Case::random(t, s, false));
            constexpr int kRows = 16;
            std::vector<float> wf(size_t(kRows) * s.K);
            auto row_of = [&](int r) { return int(int64_t(r) * (s.N - 1) / (kRows - 1)); };
            for (int r = 0; r < kRows; ++r)
                for (int k = 0; k < s.K; ++k)
                    wf[size_t(r) * s.K + k] = weight(t, c.raw.data() + size_t(row_of(r)) * row_bytes(t, s.K) + size_t(k / 256) * block_bytes(t), k % 256);
            double worst_fp64 = 0, worst_all = 0, worst_max = 0, exact_rel = 0;
            size_t tiles_differ = 0;
            for (const int M : small ? std::vector<int>{1, 2, 5, 7, 8, 9, 15, 16, 17, 24, 25, 31, 32, 33, 63, 64, 188, 512}
                                         : std::vector<int>{1, 2, 8, 9, 16, 25, 31, 32, 33, 63, 64, 188}) {
                const auto hx = make_x(M, s.K, 5 + M, false);
                const Dev<float> x(q, hx);
                const size_t n = size_t(M) * s.N;
                check(k23::can_dispatch(t, s.N, s.K, M), label(t, s, M) + " can_dispatch");
                const auto got = run(q, n, [&](float* y) { check(k23::launch_fast_dpas(q, t, c.perm.p, x.p, y, M, s.N, s.K), "dpas launch"); });
                const auto ex = run(q, n, [&](float* y) { check(k23::launch_exact_fp32(q, t, c.perm.p, x.p, y, M, s.N, s.K), "exact launch"); });
                // The bits do not depend on the tile, nor on B70_MUSE_IQ_DPAS_MT16. Those of 64 rows round a sum more.
                if (M > 1) {
                    for (const Tile k : kTiles) {
                        const auto v = run(q, n, [&](float* y) { launch_tile(q, k, t, c.perm.p, x.p, y, M, s.N, s.K); });
                        double e = 0, r = 0;
                        size_t d = 0;
                        for (size_t i = 0; i < n; ++i) {
                            d += !same(got[i], v[i]);
                            e += (double(v[i]) - ex[i]) * (double(v[i]) - ex[i]), r += double(ex[i]) * ex[i];
                        }
                        const bool ok = k.mt < 64 ? d == 0 : std::sqrt(e / r) < 1e-3;
                        check(ok, label(t, s, M) + " tiles of " + std::to_string(k.mt) + " x " + std::to_string(k.teams) + ": " + std::to_string(d) + " values differ");
                        if (k.mt < 64) tiles_differ += d;
                    }
                    const Rollback back;
                    check(!k23::wide_dpas(M), "B70_MUSE_IQ_DPAS_MT16");
                    const auto v = run(q, n, [&](float* y) { check(k23::launch_fast_dpas(q, t, c.perm.p, x.p, y, M, s.N, s.K), "rollback launch"); });
                    size_t d = 0;
                    for (size_t i = 0; i < n; ++i) d += !same(got[i], v[i]);
                    check(d == 0, label(t, s, M) + " rollback: " + std::to_string(d) + " values differ");
                    tiles_differ += d;
                }
                check(k23::wide_dpas(M) == (M >= 25), "wide_dpas");
                // M = 1 is the exact kernel. From M = 2 on x is rounded to FP16, so other bits show that DPAS ran and not a fallback.
                const size_t moved = count_diffs(got, ex);
                check(M == 1 ? moved == 0 : moved > 0, label(t, s, M) + " dpas: " + std::to_string(moved) + " values differ from the exact kernel");
                std::vector<float> y0(n), want(n);
                for (size_t i = 0; i < n; ++i) y0[i] = float(i % 101) - 50, want[i] = y0[i] + got[i];
                const auto add = run(q, n, [&](float* y) { check(k23::launch_fast_dpas(q, t, c.perm.p, x.p, y, M, s.N, s.K, true), "dpas launch"); }, &y0);
                check(count_diffs(want, add) == 0, label(t, s, M) + " dpas add_to_y");
                std::vector<double> ref(size_t(M) * kRows);
                double* const pr = ref.data();
                parallel(ref.size(), [&, pr](size_t j) {
                    double sum = 0;
                    const float *w = wf.data() + (j % kRows) * s.K, *xm = hx.data() + (j / kRows) * s.K;
                    for (int k = 0; k < s.K; ++k) sum += double(w[k]) * xm[k];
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
                check(finite, label(t, s, M) + " dpas: not finite");
                check(rel < 1e-3 && all < 1e-3, label(t, s, M) + " dpas relL2 " + std::to_string(rel) + " all rows " + std::to_string(all));
                worst_fp64 = std::max(worst_fp64, rel);
                worst_all = std::max(worst_all, all);
                worst_max = std::max(worst_max, mx / std::sqrt(r2 / double(ref.size())));
                exact_rel = std::max(exact_rel, std::sqrt(x2 / r2));
            }
            std::printf("dpas %-5s N=%-5d K=%-5d vs FP64: relL2 <= %.3g, all_vs_exact <= %.3g, max_abs/rms <= %.3g (exact vs FP64: <= %.3g); tiles differ: %zu\n",
                        name(t), s.N, s.K, worst_fp64, worst_all, worst_max, exact_rel, tiles_differ);
            std::fflush(stdout);
        }
}

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return (v[(v.size() - 1) / 2] + v[v.size() / 2]) / 2;
}
// launch_fast_dpas as it is, with B70_MUSE_IQ_DPAS_MT16=1, and the other tiles.
void bench_tiles(sycl::queue& q, bool quick) {
    using clk = std::chrono::steady_clock;
    std::printf("tiles: GB/s of weights, launch gaps included, median of 6 sweeps in ABBA order that starts one arm on every time; rows of x x teams\n");
    std::printf("%-8s %-12s %4s %5s | %7s %7s", "type", "N x K", "M", "", "now", "MT16=1");
    std::vector<Tile> arms;
    for (const Tile k : kTiles) if (k.mt > 16) arms.push_back(k), std::printf("   %2dx%d ", k.mt, k.teams);
    std::printf("| now/MT16=1\n");
    for (const uint32_t t : kTypes)
        for (const Shape s : {Shape{6656, 6656}, {19968, 6656}}) {
            if (quick && s.N > 6656) continue;
            const size_t mb = bytes_of(t, s);
            const int copies = int((size_t(256) << 20) / mb) + 1;
            std::vector<uint8_t> raw(mb * copies);
            fill_weights(t, raw.data(), raw.size(), 1234, false);
            const Dev<uint8_t> p(q, raw);
            for (int c = 0; c < copies; ++c) check(k23::permute_matrix_gpu(q, t, p.p + mb * c, s.N, s.K), "bench permute");
            for (const int M : {16, 32, 33, 188, 512}) {
                const Dev<float> x(q, make_x(M, s.K, 21, false)), y(q, size_t(M) * s.N);
                for (const bool cold : {true, false}) {
                    if (!cold && (M == 32 || M == 33)) continue;
                    const int n = int(arms.size()) + 2;
                    auto sweep = [&](int arm) {
                        std::optional<Rollback> back;
                        if (arm == 1) back.emplace();
                        const auto t0 = clk::now();
                        for (int c = 0; c < copies; ++c) {
                            const uint8_t* const w = p.p + (cold ? mb * c : 0);
                            if (arm < 2) {
                                if (!k23::launch_fast_dpas(q, t, w, x.p, y.p, M, s.N, s.K))
                                    throw std::runtime_error("bench: launch_fast_dpas refused");
                            } else {
                                launch_tile(q, arms[arm - 2], t, w, x.p, y.p, M, s.N, s.K);
                            }
                        }
                        q.wait_and_throw();
                        return double(mb) * copies / std::chrono::duration<double>(clk::now() - t0).count() * 1e-9;
                    };
                    std::vector<std::vector<double>> r(n);
                    for (int arm = 0; arm < n; ++arm) sweep(arm);
                    for (int i = 0; i < 3; ++i) {
                        for (int a = 0; a < n; ++a) r[(a + i) % n].push_back(sweep((a + i) % n));
                        for (int a = n; a--;) r[(a + i) % n].push_back(sweep((a + i) % n));
                    }
                    std::printf("%-8s %5dx%-6d %4d %5s |", name(t), s.N, s.K, M, cold ? "cold" : "warm");
                    for (const auto& v : r) std::printf(" %7.1f", median(v));
                    std::printf(" | %5.2fx\n", median(r[0]) / median(r[1]));
                    std::fflush(stdout);
                }
            }
        }
}
void bench(sycl::queue& q, bool quick) {
    using clk = std::chrono::steady_clock;
    std::printf("bench: GB/s of weights, each counted once per launch; launch gaps included; cold DRAM. median of ABBA x3\n");
    std::printf("Gemv is GemvMRKernel in steps of 8 rows, not the XMX path that launch_gemm may take from M = 8 on\n");
    std::printf("%-5s %-12s %4s | %8s %8s %8s | %7s %7s\n", "type", "N x K", "M", "Gemv", "exact", "dpas", "exact/", "dpas/");
    for (const uint32_t t : kTypes)
        for (const Shape s : {Shape{19968, 6656}, {6656, 19968}}) {
            const size_t mb = bytes_of(t, s);
            const int copies = int((size_t(256) << 20) / mb) + 1;
            std::vector<uint8_t> raw(mb * copies);
            fill_weights(t, raw.data(), raw.size(), 1234, false);
            const Dev<uint8_t> w(q, raw), p(q, raw);
            for (int c = 0; c < copies; ++c) check(k23::permute_matrix_gpu(q, t, p.p + mb * c, s.N, s.K), "bench permute");
            for (const int M : quick ? std::vector<int>{1, 8, 16, 188} : std::vector<int>{1, 4, 8, 16, 32, 188, 512}) {
                const Dev<float> x(q, make_x(M, s.K, 21, false)), y(q, size_t(M) * s.N);
                // GemvMRKernel is slow: two matrices, still more than L2 holds, will do from 16 rows on.
                const int nref = M >= 16 ? std::min(2, copies) : copies;
                auto sweep = [&](int arm) {
                    const int n = arm == 0 ? nref : copies;
                    const auto t0 = clk::now();
                    for (int c = 0; c < n; ++c) {
                        bool ok = true;
                        if (arm == 0) reference(q, t, w.p + mb * c, x.p, y.p, M, s.N, s.K);
                        else if (arm == 1) ok = k23::launch_exact_fp32(q, t, p.p + mb * c, x.p, y.p, M, s.N, s.K);
                        else ok = k23::launch_fast_dpas(q, t, p.p + mb * c, x.p, y.p, M, s.N, s.K);
                        if (!ok) throw std::runtime_error("bench: a launch was refused, " + label(t, s, M));
                    }
                    q.wait_and_throw();
                    return double(mb) * n / std::chrono::duration<double>(clk::now() - t0).count() * 1e-9;
                };
                std::vector<double> r[3];
                for (int arm = 0; arm < 3; ++arm) sweep(arm);
                for (int i = 0; i < 3; ++i)
                    for (const int arm : {0, 1, 2, 2, 1, 0}) r[arm].push_back(sweep(arm));
                const double g = median(r[0]), e = median(r[1]), d = median(r[2]);
                std::printf("%-5s %5dx%-6d %4d | %8.2f %8.1f %8.1f | %6.1fx %6.1fx\n", name(t), s.N, s.K, M, g, e, d, e / g, d / g);
                std::fflush(stdout);
            }
        }
}
} // namespace

int main(int argc, char** argv) {
    std::string only;
    bool quick = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--only" && i + 1 < argc) {
            only = argv[++i];
            if (only != "perm" && only != "exact" && only != "dpas" && only != "bench" && only != "tiles")
                return std::fprintf(stderr, "unknown --only '%s'\n", only.c_str()), 2;
        }
        else if (a == "--quick") quick = true;
        else if (a == "--type" && i + 1 < argc) {
            const std::string v = argv[++i];
            if (v == "0" || v == "1") kTypes = {kAllTypes[v[0] - '0']};   // the last --type counts
            else if (v == "all") kTypes.assign(std::begin(kAllTypes), std::end(kAllTypes));
            else return std::fprintf(stderr, "invalid --type %s (expected 0, 1 or all)\n", v.c_str()), 2;
        }
        else return std::fprintf(stderr, "usage: %s [--only perm|exact|dpas|bench|tiles] [--type 0|1|all] [--quick]\n", argv[0]), 2;
    }
    try {
        sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order{});
        std::printf("%s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
        auto on = [&](const char* s) { return only.empty() || only == s; };
        if (on("perm")) test_perm(q);
        if (on("exact")) test_exact(q, quick);
        if (on("dpas")) test_dpas(q, quick);
        if (on("bench")) bench(q, quick);
        if (on("tiles")) bench_tiles(q, quick);
    } catch (const std::exception& e) {
        std::printf("EXCEPTION %s\n", e.what());
        ++failures;
    }
    return summary();
}
#endif
