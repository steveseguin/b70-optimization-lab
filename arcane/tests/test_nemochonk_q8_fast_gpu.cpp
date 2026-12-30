// GPU tests and benchmarks of nemochonk_q8_fast.hpp (Wave-NC5 / NC6 / NC7 Track A). Of nemochonk_ops.hpp only the host definitions are used
// (clamped_relu2), so the ahead-of-time build has the 46 kernels of that header and here the weight generator, the file-layout reference
// for M = 1 and 4 with R = 1 and 2, and the reference of the small matrices.
//
// The reference is the Q8_0 loop of GemvMRKernel (xe2_gemv.hpp), copied, with the R launch_gemm() gives it, so the speedups are over the
// geometry in production. It proves the arithmetic of that kernel, not which kernel launch_gemm() picks for a shape; planar_shape_ok() holds that rule, and the token SHA of the whole model checks it.
//
// From arcane/, card 0:
//   icpx -fsycl -fsycl-targets=intel_gpu_bmg_g31 -std=c++20 -O2 -Wall -Wextra -Werror -Wno-overriding-option
//        -fp-model=precise -ffp-contract=off -foffload-fp32-prec-div -foffload-fp32-prec-sqrt
//        -Iinclude tests/test_nemochonk_q8_fast_gpu.cpp -o /tmp/test_nemochonk_q8_fast_gpu
//   ONEAPI_DEVICE_SELECTOR=level_zero:0 timeout 300 /tmp/test_nemochonk_q8_fast_gpu [--skip-bench]
// Needs about 2.6 GiB of the card. Spill check (expect spills=0 priv=0 tb=0):
//   python3 -B tests/arcane_zeinfo.py /tmp/test_nemochonk_q8_fast_gpu
#define B70_SHARED_HOST_ONLY 1
#include "../src/models/nemochonk_ops.hpp"
#undef B70_SHARED_HOST_ONLY
#include "../src/models/nemochonk_q8_fast.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <initializer_list>
#include <iterator>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace qf = b70::nemochonk::q8fast;
namespace {
int checks = 0, failures = 0;
std::mt19937 rng(20261228);

void require(bool ok, const std::string& what) {
    ++checks;
    if (ok) return;
    ++failures;
    std::fprintf(stderr, "FAIL %s\n", what.c_str());
}
void expect_bits(const std::vector<float>& got, const std::vector<float>& want, const std::string& what) {
    size_t bad = got.size() == want.size() ? 0 : 1, first = 0;
    for (size_t i = 0; i < std::min(got.size(), want.size()); ++i)
        if (std::memcmp(&got[i], &want[i], sizeof(float)) != 0 && bad++ == 0) first = i;
    require(bad == 0, what + ": " + std::to_string(bad) + " of " + std::to_string(want.size()) + " floats differ, first at " +
                          std::to_string(first));
}
double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}
double event_ms(const sycl::event& e) {
    return double(e.get_profiling_info<sycl::info::event_profiling::command_end>() -
                  e.get_profiling_info<sycl::info::event_profiling::command_start>()) * 1e-6;
}

// Device memory of one test.
struct Card {
    sycl::queue& q;
    std::vector<void*> owned;
    explicit Card(sycl::queue& q_) : q(q_) {}
    Card(const Card&) = delete;
    Card& operator=(const Card&) = delete;
    ~Card() {
        try { q.wait(); } catch (...) {}
        for (void* p : owned) sycl::free(p, q);
    }
    template <class T> T* room(size_t n) {
        owned.reserve(owned.size() + 1);   // nothing can throw between the allocation and push_back()
        T* p = sycl::malloc_device<T>(n, q);
        if (!p) throw std::runtime_error("device allocation of " + std::to_string((n * sizeof(T)) >> 20) + " MiB failed");
        owned.push_back(p);
        return p;
    }
    template <class T> T* put(const std::vector<T>& v) {
        T* p = room<T>(v.size());
        q.memcpy(p, v.data(), v.size() * sizeof(T)).wait_and_throw();
        return p;
    }
    template <class T> std::vector<T> get(const T* p, size_t n) {
        std::vector<T> v(n);
        q.memcpy(v.data(), p, n * sizeof(T)).wait_and_throw();
        return v;
    }
};

// ---- Weights: a function of (row, K), so the host can recompute any row. High entropy: nothing for FlatCCS to compress.

inline uint32_t mix(uint32_t a, uint32_t b) {
    uint32_t h = a * 0x9E3779B1u ^ (b * 0x85EBCA77u + 0x27D4EB2Fu);
    h = (h ^ (h >> 15)) * 0x2C1B3C6Du;
    h = (h ^ (h >> 12)) * 0x297A2D39u;
    return h ^ (h >> 15);
}
constexpr int kTwinA = 771, kTwinA2 = 777;       // equal rows of one band of the head
constexpr int kTwinB = 1234, kTwinB2 = 200007;   // equal rows of two bands
inline int head_row(int row) { return row == kTwinA2 ? kTwinA : row == kTwinB2 ? kTwinB : row; }
inline int weight_code(int row, int k) {   // about normal, sigma 43
    const uint32_t h = mix(uint32_t(row), uint32_t(k));
    return int((h & 255u) + ((h >> 8) & 255u) + ((h >> 16) & 255u)) / 3 - 128;
}
// FP16 bits. odd: also subnormal, zero and negative scales.
inline uint16_t weight_scale(int row, int b, bool odd) {
    const uint32_t h = mix(uint32_t(row) + 0x51ED270Bu, uint32_t(b)), kind = odd ? (h >> 16) % 8 : 7;
    if (kind == 0) return uint16_t(h & 0x83FFu);
    if (kind == 1) return uint16_t(h & 0x8000u);
    if (kind == 2) return uint16_t(0x9400u | (h & 0x3FFu));
    return uint16_t(0x1400u | (h & 0x3FFu));
}
struct FillKernel : qf::KernelProps {
    uint8_t* W;
    int K;
    bool odd, head;
    int first;   // the function's row in row 0
    FillKernel(uint8_t* w, int k, bool o, bool h, int f) : W(w), K(k), odd(o), head(h), first(f) {}
    void operator()(sycl::nd_item<2> it) const {   // a block of 32 K per work-item
        const size_t r = it.get_global_id(0), b = it.get_global_id(1);
        const int row = first + (head ? head_row(int(r)) : int(r));
        uint8_t* out = W + (r * size_t(K / 32) + b) * qf::kBlockBytes;
        qf::store_u16(out, weight_scale(row, int(b), odd));
        for (int i = 0; i < 16; ++i) {
            const int k = int(b) * 32 + i * 2;
            qf::store_u16(out + 2 + i * 2, uint16_t((weight_code(row, k) & 0xFF) | ((weight_code(row, k + 1) & 0xFF) << 8)));
        }
    }
};
void fill_weights(sycl::queue& q, uint8_t* W, int N, int K, bool odd, bool head, int first = 0) {
    q.parallel_for(sycl::nd_range<2>({size_t(N), size_t(K / 32)}, {1, 4}), FillKernel(W, K, odd, head, first)).wait_and_throw();
}
std::vector<float> host_row(int row, int K) {   // of the head
    std::vector<float> w(static_cast<size_t>(K));
    for (int k = 0; k < K; ++k) w[size_t(k)] = qf::half_bits(weight_scale(head_row(row), k / 32, false)) * float(weight_code(head_row(row), k));
    return w;
}

// ---- Reference: GemvMRKernel<GGML_Q8_0, M, R>, its Q8_0 loop and its epilogue (xe2_gemv.hpp). ----------------------------

// R of dispatch_gemv_mr() for Q8_0, by the rule at its end: two rows a sub-group from 4096 rows on, one below that or for M >= 5.
constexpr int production_rows(int N, int M) { return N >= 4096 && M < 5 ? 2 : 1; }

inline float reference_mac(float acc, float a, float b) {   // mac() of gguf.hpp
#if defined(B70_NO_FMA) || defined(INK_NO_FMA)
    const float p = a * b;
    return acc + p;
#else
    return sycl::fma(a, b, acc);
#endif
}

template <int M, int R> struct ReferenceKernel : qf::KernelProps {
    static constexpr int kGroupRows = 8 * R;
    const uint8_t* W;
    const float* X;
    float* Y;
    int N, K;
    float bias;   // 0, but not known to the compiler
    ReferenceKernel(const uint8_t* w, const float* x, float* y, int n, int k, float b) : W(w), X(x), Y(y), N(n), K(k), bias(b) {}
    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int lane = int(sg.get_local_linear_id()), nb = K / 32;
        const int row0 = int(it.get_group(0)) * kGroupRows + int(sg.get_group_linear_id()) * R;
        if (row0 >= N) return;
        float acc[R][M];
        #pragma unroll
        for (int r = 0; r < R; ++r)
            #pragma unroll
            for (int m = 0; m < M; ++m) acc[r][m] = 0.0f;
        for (int b = 0; b < nb; ++b) {
            float x0[M], x1[M];
            #pragma unroll
            for (int m = 0; m < M; ++m) {
                const sycl::float2 xv = qf::load_f2(X + size_t(m) * K + b * 32 + lane * 2);
                x0[m] = xv.x();
                x1[m] = xv.y();
            }
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint8_t* blk = W + (size_t(row0 + r < N ? row0 + r : row0) * size_t(nb) + size_t(b)) * 34;
                const float d = static_cast<float>(sycl::bit_cast<sycl::half>(qf::load_u16(blk)));
                const uint16_t qpair = qf::load_u16(blk + 2 + lane * 2);
                const float w0 = static_cast<float>(static_cast<int8_t>(qpair & 0xFFu));
                const float w1 = static_cast<float>(static_cast<int8_t>(qpair >> 8));
                #pragma unroll
                for (int m = 0; m < M; ++m) acc[r][m] = reference_mac(acc[r][m], d, w0 * x0[m] + w1 * x1[m]);
            }
        }
        #pragma unroll
        for (int r = 0; r < R; ++r)
            #pragma unroll
            for (int m = 0; m < M; ++m) {
                const float total = sycl::reduce_over_group(sg, acc[r][m], sycl::plus<float>());
                if (lane == 0 && row0 + r < N) Y[size_t(m) * N + row0 + r] = total + bias;
            }
    }
};
template <int M> sycl::event reference(sycl::queue& q, const uint8_t* W, const float* X, float* Y, int N, int K) {
    const auto go = [&]<int R>() {
        using Kernel = ReferenceKernel<M, R>;
        const size_t groups = (size_t(N) + Kernel::kGroupRows - 1) / Kernel::kGroupRows;
        return q.parallel_for(sycl::nd_range<1>(groups * 128, 128), Kernel(W, X, Y, N, K, 0.0f));
    };
    if constexpr (M < 5)
        if (production_rows(N, M) == 2) return go.template operator()<2>();
    return go.template operator()<1>();
}
std::vector<float> reference_rows(Card& c, const uint8_t* W, const float* X, int N, int K, int M) {
    float* y = c.room<float>(size_t(M) * N);
    for (int m = 0; m < M; ++m) reference<1>(c.q, W, X + size_t(m) * K, y + size_t(m) * N, N, K);
    return c.get(y, size_t(M) * N);
}

// ---- (a) Parity ----------------------------------------------------------------------------------------------------

const char* const kInputs[] = {"normal", "subnormal", "cancelling", "signed zero", "extreme"};
constexpr int kInputKinds = 5;
std::vector<float> make_x(int kind, size_t n) {
    std::normal_distribution<float> normal(0.0f, 1.0f);
    std::vector<float> x(n);
    for (size_t i = 0; i < n; ++i) {
        const uint32_t h = rng();
        if (kind == 0) {
            x[i] = normal(rng) * (h % 97 == 0 ? 60.0f : 1.0f);   // with outliers
        } else if (kind == 1) {   // exponents 0 (subnormal) to 15
            x[i] = sycl::bit_cast<float>(uint32_t((h & 0x80000000u) | ((h >> 8) % 3 == 0 ? (h % 16) << 23 : 0u) | (rng() & 0x7FFFFFu)));
        } else if (kind == 2) {   // large terms that cancel, over small ones
            x[i] = i % 2 ? -x[i - 1] * (h % 5 == 0 ? 1.0000001f : 1.0f) : (h % 3 == 0 ? 1e-3f : 1e18f) * normal(rng);
        } else if (kind == 3) {
            x[i] = h % 64 == 0 ? -1e-42f : h % 2 ? -0.0f : 0.0f;
        } else {   // from the smallest subnormal to where 128 x + 128 x is still finite
            const float sign = h & 1u ? -1.0f : 1.0f;
            const uint32_t pick = (h >> 1) % 6;
            x[i] = sign * (pick == 0 ? 1.3e36f : pick == 1 ? std::numeric_limits<float>::denorm_min() : pick == 2 ? std::numeric_limits<float>::min()
                           : pick == 3 ? 0.0f : pick == 4 ? 1.0f : 1e-30f);
        }
    }
    return x;
}

void test_parity(sycl::queue& q) {
    struct Shape { int N, K; };
    // eh_proj; latent_down; latent_up; dense up / down; GDP k; then row counts and lengths that fill neither a group nor 256 K.
    for (const Shape s : {Shape{3072, 6144}, Shape{768, 3072}, Shape{3072, 768}, Shape{12288, 3072}, Shape{3072, 12288},
                          Shape{9216, 3072}, Shape{773, 384}, Shape{8195, 128}}) {
        Card c(q);
        const std::string shape = " N=" + std::to_string(s.N) + " K=" + std::to_string(s.K);
        const size_t bytes = qf::q8_bytes(s.N, s.K);
        uint8_t *raw = c.room<uint8_t>(bytes), *planar = c.room<uint8_t>(bytes);
        fill_weights(q, raw, s.N, s.K, /*odd=*/true, /*head=*/false);
        qf::launch_planar_repack(q, raw, planar, s.N, s.K).wait_and_throw();
        uint8_t* back = c.room<uint8_t>(bytes);
        q.memset(back, 0xA5, bytes);
        qf::launch_planar_unpack(q, planar, back, s.N, s.K);
        require(c.get(back, bytes) == c.get(raw, bytes), "repack and unpack give the file layout back" + shape);
        for (int kind = 0; kind < kInputKinds; ++kind) {
            constexpr int kRows = 15;
            const auto host_x = make_x(kind, size_t(kRows) * s.K);
            const float* x = c.put(host_x);
            const auto want = reference_rows(c, raw, x, s.N, s.K, kRows);
            float* y = c.room<float>(want.size());
            for (const bool v2 : {false, true})
                for (const int M : {1, 2, 3, 4, 5, 6, 7, 8, kRows}) {
                    q.memset(y, 0x7F, want.size() * sizeof(float));
                    qf::launch_planar_gemm(q, planar, x, y, s.N, s.K, M, 0, 8, qf::NoEmit{}, v2);
                    expect_bits(c.get(y, size_t(M) * s.N), {want.begin(), want.begin() + ptrdiff_t(M) * s.N},
                                std::string(v2 ? "planar v2 " : "planar ") + kInputs[kind] + shape + " M=" + std::to_string(M));
                }
            if (kind == 0) {   // 4 bytes off an 8-byte border, where the block reads of v2 may not go
                auto shifted = host_x;
                shifted.insert(shifted.begin(), 0.0f);
                const float* off = c.put(shifted) + 1;
                uint8_t *w4 = c.room<uint8_t>(bytes + 8) + 4, *w1 = c.room<uint8_t>(bytes + 8) + 1;
                q.memcpy(w4, planar, bytes);
                q.memcpy(w1, planar, bytes);
                require(qf::planar_v2_input_ok(x, planar) && !qf::planar_v2_input_ok(off, planar) && !qf::planar_v2_input_ok(x, w4) &&
                            !qf::planar_v2_input_ok(x, w1), "which X and W V1 and v2 read");
                struct Case { const char* name; const uint8_t* w; const float* x; };
                for (const Case& k : {Case{"X", planar, off}, Case{"W by 4", w4, x}, Case{"W by 1", w1, x}, Case{"X and W", w1, off}})
                    for (const bool v2 : {false, true}) {
                        const std::string what = std::string(v2 ? "planar v2, " : "planar, ") + k.name + " off its border" + shape;
                        int launches = 0;
                        q.memset(y, 0x7F, want.size() * sizeof(float));
                        qf::launch_planar_gemm(q, k.w, k.x, y, s.N, s.K, 4, 0, 8, [&](const sycl::event&) { ++launches; }, v2);
                        expect_bits(c.get(y, size_t(4) * s.N), {want.begin(), want.begin() + ptrdiff_t(4) * s.N}, what);
                        require(launches == 4, what + ": a launch per row of X");
                    }
            }
            // Any width of a pass gives the same bits, and the launches are no wider than the cap.
            for (const bool v2 : {false, true}) for (const int cap : {1, 4, 7, 8}) {
                int launches = 0, m = 0, passes = 0;
                for (int left = kRows; left > 0; left -= m, ++passes) {
                    m = qf::planar_chunk(left, cap);
                    require(m >= 1 && m <= std::min(cap, left), "planar_chunk of " + std::to_string(left) + " with cap " + std::to_string(cap));
                }
                q.memset(y, 0x7F, want.size() * sizeof(float));
                qf::launch_planar_gemm(q, planar, x, y, s.N, s.K, kRows, 0, cap, [&](const sycl::event&) { ++launches; }, v2);
                expect_bits(c.get(y, want.size()), want, std::string(v2 ? "planar v2 " : "planar ") + kInputs[kind] + shape + " cap=" + std::to_string(cap));
                require(launches == passes, "launches with cap " + std::to_string(cap));
            }
            auto squared = want;
            for (float& v : squared) v = b70::nemochonk::clamped_relu2(v);
            for (const bool v2 : {false, true}) for (const int M : {1, 2, 3, 4, 5, 6, 8}) {
                q.memset(y, 0x7F, want.size() * sizeof(float));
                qf::launch_planar_gemm<true>(q, planar, x, y, s.N, s.K, M, 0, 8, qf::NoEmit{}, v2);
                expect_bits(c.get(y, size_t(M) * s.N), {squared.begin(), squared.begin() + ptrdiff_t(M) * s.N},
                            std::string(v2 ? "relu2 v2 " : "relu2 ") + kInputs[kind] + shape + " M=" + std::to_string(M));
            }
        }
    }
}

// The three GDP projections side by side in rows of 16,896 floats. The rest of the buffer keeps its bits.
void test_pitch(sycl::queue& q) {
    constexpr int K = 3072, kPitch = 16896;
    struct Part { int N, col; };
    for (const Part p : {Part{3072, 0}, Part{9216, 3072}, Part{4608, 12288}}) {
        Card c(q);
        uint8_t *raw = c.room<uint8_t>(qf::q8_bytes(p.N, K)), *planar = c.room<uint8_t>(qf::q8_bytes(p.N, K));
        fill_weights(q, raw, p.N, K, true, false);
        qf::launch_planar_repack(q, raw, planar, p.N, K);
        for (const int M : {1, 2, 3, 4, 5, 6, 13}) {
            const float* x = c.put(make_x(0, size_t(M) * K));
            const auto part = reference_rows(c, raw, x, p.N, K, M);
            std::vector<float> want(size_t(M) * kPitch);
            for (size_t i = 0; i < want.size(); ++i) want[i] = -1e30f - float(i);
            const auto blank = want;
            for (int m = 0; m < M; ++m) std::copy_n(part.begin() + ptrdiff_t(m) * p.N, p.N, want.begin() + ptrdiff_t(m) * kPitch + p.col);
            for (const bool v2 : {false, true}) {
                float* y = c.put(blank);
                qf::launch_planar_gemm(q, planar, x, y + p.col, p.N, K, M, kPitch, 8, qf::NoEmit{}, v2);
                expect_bits(c.get(y, want.size()), want, "pitch N=" + std::to_string(p.N) + " M=" + std::to_string(M) + (v2 ? " v2" : ""));
            }
        }
    }
}

// The Q8_0 path of launch_gemv_kpar_typed<GGML_Q8_0, 16, 1>() (xe2_gemv.hpp), copied.
struct KparReferenceKernel : qf::KernelProps {
    const uint8_t* W;
    const float* X;
    float* Y;
    int K;
    float bias;
    sycl::local_accessor<float, 1> s_acc;
    KparReferenceKernel(const uint8_t* w, const float* x, float* y, int k, float b, const sycl::local_accessor<float, 1>& l)
        : W(w), X(x), Y(y), K(k), bias(b), s_acc(l) {}
    void operator()(sycl::nd_item<1> it) const {
        constexpr int WG_SG = 16;
        auto sg = it.get_sub_group();
        const int row = int(it.get_group(0)), sg_id = int(sg.get_group_linear_id()), lane = int(sg.get_local_linear_id());
        const uint8_t* wrow = W + size_t(row) * size_t(K / 32) * 34;
        float acc = 0.0f;
        for (int b = sg_id; b < K / 32; b += WG_SG) {
            const uint8_t* blk = wrow + size_t(b) * 34;
            const float d = static_cast<float>(sycl::bit_cast<sycl::half>(qf::load_u16(blk)));
            const float w0 = static_cast<float>(static_cast<int8_t>(blk[2 + lane]));
            const float w1 = static_cast<float>(static_cast<int8_t>(blk[18 + lane]));
            const float* xm = X + b * 32 + lane;
            acc = reference_mac(acc, d, w0 * xm[0] + w1 * xm[16]);
        }
        const float sg_sum = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
        if (lane == 0) s_acc[sg_id] = sg_sum;
        sycl::group_barrier(it.get_group());
        if (sg_id == 0) {
            const float v = lane < WG_SG ? s_acc[lane] : 0.0f;
            const float tot = sycl::reduce_over_group(sg, v, sycl::plus<float>());
            if (lane == 0) Y[row] = tot + bias;
        }
    }
};
std::vector<float> kpar_rows(Card& c, const uint8_t* W, const float* X, int N, int K, int M) {
    float* y = c.room<float>(size_t(M) * N);
    for (int m = 0; m < M; ++m)
        c.q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> slm(16, h);
            h.parallel_for(sycl::nd_range<1>(size_t(N) * 256, 256), KparReferenceKernel(W, X + size_t(m) * K, y + size_t(m) * N, K, 0.0f, slm));
        });
    return c.get(y, size_t(M) * N);
}

// ssm_alpha and ssm_beta in one launch.
void test_kpar_pair(sycl::queue& q) {
    struct Shape { int Na, Nb, K; };
    for (const Shape s : {Shape{24, 72, 3072}, Shape{1, 128, 544}, Shape{128, 5, 800}}) {
        Card c(q);
        uint8_t *a = c.room<uint8_t>(qf::q8_bytes(s.Na, s.K)), *b = c.room<uint8_t>(qf::q8_bytes(s.Nb, s.K));
        const auto fill = [&](uint8_t* w, int N, int salt) {   // rows of 32 K blocks; K / 32 need not be a multiple of 4
            std::vector<uint8_t> host(qf::q8_bytes(N, s.K));
            for (int r = 0; r < N; ++r)
                for (int k = 0; k < s.K / 32; ++k) {
                    uint8_t* blk = host.data() + (size_t(r) * size_t(s.K / 32) + size_t(k)) * qf::kBlockBytes;
                    const uint16_t d = weight_scale(r + salt, k, true);
                    std::memcpy(blk, &d, 2);
                    for (int i = 0; i < 32; ++i) blk[2 + i] = uint8_t(weight_code(r + salt, k * 32 + i));
                }
            q.memcpy(w, host.data(), host.size()).wait_and_throw();
        };
        fill(a, s.Na, 0);
        fill(b, s.Nb, 1000);
        constexpr int kRows = 15;
        for (int kind = 0; kind < 4; ++kind) {
            const float* x = c.put(make_x(kind, size_t(kRows) * s.K));
            const auto want_a = kpar_rows(c, a, x, s.Na, s.K, kRows), want_b = kpar_rows(c, b, x, s.Nb, s.K, kRows);
            float *ya = c.room<float>(want_a.size()), *yb = c.room<float>(want_b.size());
            for (const int cap : {1, 4, 8})
                for (const int M : {1, 2, 3, 4, 5, 6, 7, 8, kRows}) {
                    q.memset(ya, 0x7F, want_a.size() * sizeof(float));
                    q.memset(yb, 0x7F, want_b.size() * sizeof(float));
                    qf::launch_q8_kpar_pair(q, a, s.Na, b, s.Nb, x, ya, yb, s.K, M, cap);
                    const std::string what = std::string("kpar pair ") + kInputs[kind] + " N=" + std::to_string(s.Na) + "+" + std::to_string(s.Nb) +
                                             " M=" + std::to_string(M) + " cap=" + std::to_string(cap);
                    expect_bits(c.get(ya, size_t(M) * s.Na), {want_a.begin(), want_a.begin() + ptrdiff_t(M) * s.Na}, what + " first");
                    expect_bits(c.get(yb, size_t(M) * s.Nb), {want_b.begin(), want_b.begin() + ptrdiff_t(M) * s.Nb}, what + " second");
                }
        }
    }
}

// q, k, v and gate of a GDP block: the bits of the reference, in the places of four launches.
// Each matrix takes its rows from another part of weight_code(), so one read in the place of another cannot give the right bits.
constexpr int kQkvN[] = {3072, 9216, 4608, 1536}, kQkvPitch = 16896, kQkvK = 3072, kQkvFirst[] = {0, 20000, 40000, 60000};
struct Qkvg {
    uint8_t *raw[4], *planar[4];
    qf::PlanarPart part[4];
    Qkvg(Card& c, bool odd) {
        for (int i = 0; i < 4; ++i) {
            raw[i] = c.room<uint8_t>(qf::q8_bytes(kQkvN[i], kQkvK));
            planar[i] = c.room<uint8_t>(qf::q8_bytes(kQkvN[i], kQkvK));
            fill_weights(c.q, raw[i], kQkvN[i], kQkvK, odd, false, kQkvFirst[i]);
            qf::launch_planar_repack(c.q, raw[i], planar[i], kQkvN[i], kQkvK).wait_and_throw();
            part[i] = {planar[i], kQkvN[i]};
        }
    }
};
void test_qkvg(sycl::queue& q) {
    Card c(q);
    const Qkvg w(c, true);
    constexpr int kRows = 13, kGuard = 64;
    std::vector<uint8_t> heads[4];   // all four have at least 1536 rows
    for (int i = 0; i < 4; ++i) heads[i] = c.get(w.raw[i], qf::q8_bytes(kQkvN[3], kQkvK));
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < i; ++j) {
            size_t equal = 0;
            const size_t row = qf::q8_bytes(1, kQkvK);
            for (size_t r = 0; r < size_t(kQkvN[3]); ++r) equal += std::memcmp(&heads[i][r * row], &heads[j][r * row], row) == 0;
            require(equal == 0, "qkvg matrices " + std::to_string(j) + " and " + std::to_string(i) + " share " + std::to_string(equal) + " rows");
        }
    for (int kind = 0; kind < kInputKinds; ++kind) {
        const float* x = c.put(make_x(kind, size_t(kRows) * kQkvK));
        std::vector<float> want(size_t(kRows) * kQkvPitch);
        for (int i = 0, col = 0; i < 3; col += kQkvN[i++]) {
            const auto part = reference_rows(c, w.raw[i], x, kQkvN[i], kQkvK, kRows);
            for (int m = 0; m < kRows; ++m)
                std::copy_n(part.begin() + ptrdiff_t(m) * kQkvN[i], kQkvN[i], want.begin() + ptrdiff_t(m) * kQkvPitch + col);
        }
        const auto gate = reference_rows(c, w.raw[3], x, kQkvN[3], kQkvK, kRows);
        float *y = c.room<float>(want.size() + kGuard), *g = c.room<float>(gate.size() + kGuard);
        for (const bool v2 : {false, true})
        for (const int cap : {1, 4, 8})
            for (const int M : {1, 2, 3, 4, 5, 6, 8, kRows}) {
                const float sentinel = -7.5e30f;
                q.fill(y, sentinel, want.size() + kGuard);
                q.fill(g, sentinel, gate.size() + kGuard);
                qf::launch_planar_qkvg(q, w.part[0], w.part[1], w.part[2], w.part[3], x, y, kQkvPitch, g, kQkvK, M, cap, qf::NoEmit{}, v2);
                const std::string what = std::string(v2 ? "qkvg v2 " : "qkvg ") + kInputs[kind] + " M=" + std::to_string(M) + " cap=" + std::to_string(cap);
                std::vector<float> want_y(want.begin(), want.begin() + ptrdiff_t(M) * kQkvPitch), want_g(gate.begin(), gate.begin() + ptrdiff_t(M) * kQkvN[3]);
                want_y.resize(want_y.size() + kGuard, sentinel);
                want_g.resize(want_g.size() + kGuard, sentinel);
                expect_bits(c.get(y, want_y.size()), want_y, what);
                expect_bits(c.get(g, want_g.size()), want_g, what + " gate");
            }
        if (kind != 0) continue;
        // One of X and the four matrices 4 bytes off an 8-byte border.
        for (int odd = 0; odd < 5; ++odd) {
            constexpr int kM = 2;
            const float* px = x;
            qf::PlanarPart part[4] = {w.part[0], w.part[1], w.part[2], w.part[3]};
            if (odd == 4) {
                float* off = c.room<float>(size_t(kM) * kQkvK + 1) + 1;
                q.memcpy(off, x, size_t(kM) * kQkvK * sizeof(float));
                px = off;
            } else {
                const size_t bytes = qf::q8_bytes(kQkvN[odd], kQkvK);
                uint8_t* off = c.room<uint8_t>(bytes + 8) + 4;
                q.memcpy(off, w.planar[odd], bytes);
                part[odd].W = off;
            }
            for (const bool v2 : {false, true}) {
                q.memset(y, 0x7F, want.size() * sizeof(float));
                q.memset(g, 0x7F, gate.size() * sizeof(float));
                qf::launch_planar_qkvg(q, part[0], part[1], part[2], part[3], px, y, kQkvPitch, g, kQkvK, kM, 8, qf::NoEmit{}, v2);
                const std::string what = std::string(v2 ? "qkvg v2, " : "qkvg, ") + (odd == 4 ? "X" : "matrix " + std::to_string(odd)) + " off its border";
                expect_bits(c.get(y, size_t(kM) * kQkvPitch), {want.begin(), want.begin() + ptrdiff_t(kM) * kQkvPitch}, what);
                expect_bits(c.get(g, size_t(kM) * kQkvN[3]), {gate.begin(), gate.begin() + ptrdiff_t(kM) * kQkvN[3]}, what + " gate");
            }
        }
    }
}

// X, W, Y and G that share bytes are refused before anything is launched; side by side they are fine. All calls are in one arena, so a
// guard that is missing shows as a failed check and not as a fault of the card.
void test_overlap(sycl::queue& q) {
    Card c(q);
    constexpr int K = 128, M = 2, kX = M * K, kAt = 1024;
    float* a = c.room<float>(4096);
    q.memset(a, 0, 4096 * sizeof(float)).wait_and_throw();
    const auto weights = [](float* p) { return reinterpret_cast<uint8_t*>(p); };
    const auto refused = [&](const std::string& what, auto&& go) {
        for (const bool v2 : {false, true}) {
            bool caught = false;
            int launches = 0;
            try {
                go([&](const sycl::event&) { ++launches; }, v2);
            } catch (const std::invalid_argument& e) { caught = std::strstr(e.what(), "overlap") != nullptr; }
            q.wait_and_throw();
            require(caught && launches == 0, what + (v2 ? " v2" : "") + " is refused");
        }
    };
    const auto host_x = make_x(0, size_t(kX));
    const float* x = c.put(host_x);
    {   // Y: two rows of 16 floats, 64 apart, so floats kAt .. kAt + 79
        constexpr int N = 16, kLd = 64, kSpan = kLd + N, kW = N * (K / 32) * 34 / 4;
        uint8_t *raw = c.room<uint8_t>(qf::q8_bytes(N, K)), *planar = c.room<uint8_t>(qf::q8_bytes(N, K));
        fill_weights(q, raw, N, K, true, false);
        qf::launch_planar_repack(q, raw, planar, N, K).wait_and_throw();
        float* y = a + kAt;
        const auto gemm = [&](const uint8_t* w, const float* from, float* to, const auto& emit, bool v2) {
            qf::launch_planar_gemm(q, w, from, to, N, K, M, kLd, 8, emit, v2);
        };
        refused("gemm with X == Y", [&](const auto& emit, bool v2) { gemm(planar, y, y, emit, v2); });
        refused("gemm with X on the second row of Y", [&](const auto& emit, bool v2) { gemm(planar, y + kLd, y, emit, v2); });
        refused("gemm with X on the last float of Y", [&](const auto& emit, bool v2) { gemm(planar, y + kSpan - 1, y, emit, v2); });
        refused("gemm with the last float of X on Y", [&](const auto& emit, bool v2) { gemm(planar, y - kX + 1, y, emit, v2); });
        refused("gemm with W == Y", [&](const auto& emit, bool v2) { gemm(weights(y), x, y, emit, v2); });
        refused("gemm with W on the last byte of Y", [&](const auto& emit, bool v2) { gemm(weights(y + kSpan) - 1, x, y, emit, v2); });
        refused("gemm with the last byte of W on Y", [&](const auto& emit, bool v2) { gemm(weights(y - kW) + 1, x, y, emit, v2); });
        const auto want = reference_rows(c, raw, x, N, K, M);
        for (const int at : {kAt - kX, kAt + kSpan})   // X ends where Y begins, X begins where Y ends
            for (const bool v2 : {false, true}) {
                q.memcpy(a + at, x, size_t(kX) * sizeof(float));
                gemm(planar, a + at, y, qf::NoEmit{}, v2);
                auto got = c.get(y, size_t(kSpan));
                got.erase(got.begin() + N, got.begin() + kLd);
                expect_bits(got, want, std::string("gemm with X next to Y") + (v2 ? " v2" : ""));
            }
    }
    {   // Y: two rows of 3 x 8 floats, 32 apart. G: two rows of 8.
        constexpr int N = 8, kLd = 32, kSpanY = kLd + 3 * N, kSpanG = M * N, kW = N * (K / 32) * 34 / 4;
        uint8_t *raw[4], *planar[4];
        for (int i = 0; i < 4; ++i) {
            raw[i] = c.room<uint8_t>(qf::q8_bytes(N, K));
            planar[i] = c.room<uint8_t>(qf::q8_bytes(N, K));
            fill_weights(q, raw[i], N, K, true, false, kQkvFirst[i]);
            qf::launch_planar_repack(q, raw[i], planar[i], N, K).wait_and_throw();
        }
        const auto qkvg = [&](int odd, const uint8_t* w, const float* from, float* y, float* g, const auto& emit, bool v2) {   // w for matrix odd
            const auto part = [&](int i) { return qf::PlanarPart{i == odd ? w : planar[i], N}; };
            qf::launch_planar_qkvg(q, part(0), part(1), part(2), part(3), from, y, kLd, g, K, M, 8, emit, v2);
        };
        float *y = a + kAt, *g = a + 2 * kAt;
        struct Outputs { const char* name; float* g; };
        for (const Outputs& o : {Outputs{"Y == G", y}, Outputs{"G on the second row of Y", y + kLd}, Outputs{"G on the last float of Y", y + kSpanY - 1},
                                 Outputs{"the last float of G on Y", y - kSpanG + 1}})
            refused(std::string("qkvg with ") + o.name, [&](const auto& emit, bool v2) { qkvg(-1, nullptr, x, y, o.g, emit, v2); });
        struct Input { const char* name; float* x; };
        for (const Input& i : {Input{"X == Y", y}, Input{"X on the second row of Y", y + kLd}, Input{"the last float of X on Y", y - kX + 1},
                               Input{"X == G", g}, Input{"X on the last float of G", g + kSpanG - 1}, Input{"the last float of X on G", g - kX + 1}})
            refused(std::string("qkvg with ") + i.name, [&](const auto& emit, bool v2) { qkvg(-1, nullptr, i.x, y, g, emit, v2); });
        for (int i = 0; i < 4; ++i) {
            const std::string name = "qkvg with matrix " + std::to_string(i);
            for (float* out : {y, g}) {
                const std::string on = out == y ? " Y" : " G";
                const int span = out == y ? kSpanY : kSpanG;
                refused(name + " ==" + on, [&](const auto& emit, bool v2) { qkvg(i, weights(out), x, y, g, emit, v2); });
                refused(name + " on the last byte of" + on, [&](const auto& emit, bool v2) { qkvg(i, weights(out + span) - 1, x, y, g, emit, v2); });
                refused(name + ", its last byte on" + on,
                        [&](const auto& emit, bool v2) { qkvg(i, weights(out - kW) + 1, x, y, g, emit, v2); });
            }
        }
        std::vector<float> want[4];
        for (int i = 0; i < 4; ++i) want[i] = reference_rows(c, raw[i], x, N, K, M);
        for (const bool v2 : {false, true}) {   // X, Y and G one behind the other
            float *near_y = a + kX, *near_g = near_y + kSpanY;
            q.memcpy(a, x, size_t(kX) * sizeof(float));
            qkvg(-1, nullptr, a, near_y, near_g, qf::NoEmit{}, v2);
            const auto got = c.get(near_y, size_t(kSpanY));
            const std::string what = std::string("qkvg with X, Y and G side by side") + (v2 ? " v2" : "");
            for (int i = 0; i < 3; ++i) {
                std::vector<float> part;
                for (int m = 0; m < M; ++m) part.insert(part.end(), got.begin() + m * kLd + i * N, got.begin() + m * kLd + (i + 1) * N);
                expect_bits(part, want[i], what + " part " + std::to_string(i));
            }
            expect_bits(c.get(near_g, size_t(kSpanG)), want[3], what + " gate");
        }
    }
}

void test_arguments(sycl::queue& q) {
    require(qf::planar_shape_ok(768, 3072) && qf::planar_shape_ok(262144, 3072) && qf::planar_shape_ok(3072, 768), "planar shapes");
    require(!qf::planar_shape_ok(512, 3072) && !qf::planar_shape_ok(72, 3072) && !qf::planar_shape_ok(1024, 160),
            "shapes that launch_gemm() adds up in another order, or that have no whole chunk, stay raw");
    require(!qf::shadow_shape_ok(qf::Shadow::off, 262144, 3072) && !qf::shadow_shape_ok(qf::Shadow::q1, 262143, 3072) &&
                !qf::shadow_shape_ok(qf::Shadow::q1, 1008, 3072) && !qf::shadow_shape_ok(qf::Shadow::q2, 262144, 3200), "shadow shapes");
    Card c(q);
    uint8_t* w = c.room<uint8_t>(qf::q8_bytes(1024, 128));
    float* f = c.room<float>(64);
    float *x = c.room<float>(128), *y = c.room<float>(1024), *g = c.room<float>(64);   // apart, so that no call below fails for an overlap
    uint32_t* kept = c.room<uint32_t>(qf::kMaxKeep);
    int32_t* token = c.room<int32_t>(1);
    const auto throws = [&](const char* what, auto&& f_, const char* says = "") {
        bool caught = false;
        try { f_(); } catch (const std::invalid_argument& e) { caught = std::strstr(e.what(), says) != nullptr; }
        require(caught, what);
    };
    throws("ldY below N", [&] { qf::launch_planar_gemm(q, w, x, y, 1024, 128, 1, 1000); }, "unsupported");
    throws("M = 0", [&] { qf::launch_planar_gemm(q, w, x, y, 1024, 128, 0); }, "unsupported");
    throws("chunk cap 0", [&] { qf::launch_planar_gemm(q, w, x, y, 1024, 128, 1, 0, 0); }, "unsupported");
    throws("unpack in one buffer", [&] { qf::launch_planar_unpack(q, w, w, 8, 128); });
    throws("qkvg pitch below q + k + v", [&] { qf::launch_planar_qkvg(q, {w, 8}, {w, 8}, {w, 8}, {w, 8}, x, y, 23, g, 128, 1); }, "unsupported");
    throws("a pair of more than 128 rows", [&] { qf::launch_q8_kpar_pair(q, w, 129, w, 8, f, f, f, 3072, 1); });
    throws("repack in one buffer", [&] { qf::launch_planar_repack(q, w, w, 8, 128); });
    // Two ranges that share bytes, dst on either side of src. Side by side is allowed.
    const size_t span = qf::q8_bytes(8, 128);
    for (const size_t off : {size_t(8), span / 2, span - 1}) {
        const std::string by = " that overlap, " + std::to_string(off) + " of " + std::to_string(span) + " bytes apart";
        throws(("repack of buffers" + by).c_str(), [&] { qf::launch_planar_repack(q, w, w + off, 8, 128); });
        throws(("repack of buffers" + by + ", dst first").c_str(), [&] { qf::launch_planar_repack(q, w + off, w, 8, 128); });
        throws(("unpack of buffers" + by).c_str(), [&] { qf::launch_planar_unpack(q, w, w + off, 8, 128); });
        throws(("unpack of buffers" + by + ", dst first").c_str(), [&] { qf::launch_planar_unpack(q, w + off, w, 8, 128); });
    }
    fill_weights(q, w, 8, 128, true, false);
    qf::launch_planar_repack(q, w, w + span, 8, 128);
    qf::launch_planar_unpack(q, w + span, w + 2 * span, 8, 128);
    require(c.get(w + 2 * span, span) == c.get(w, span), "repack and unpack of adjacent buffers");
    // One null pointer at a time, in calls that are valid otherwise.
    for (int i = 0; i < 3; ++i)
        throws(("planar gemm, null argument " + std::to_string(i)).c_str(),
               [&] { qf::launch_planar_gemm(q, i == 0 ? nullptr : w, i == 1 ? nullptr : x, i == 2 ? nullptr : y, 1024, 128, 1); }, "null pointer");
    for (int i = 0; i < 7; ++i)
        throws(("qkvg, null argument " + std::to_string(i)).c_str(), [&] {
            const auto part = [&](int at) { return qf::PlanarPart{i == at ? nullptr : w, 8}; };
            qf::launch_planar_qkvg(q, part(0), part(1), part(2), part(3), i == 4 ? nullptr : x, i == 5 ? nullptr : y, 24, i == 6 ? nullptr : g, 128, 1);
        }, "null pointer");
    for (int i = 0; i < 5; ++i)
        throws(("kpar pair, null argument " + std::to_string(i)).c_str(), [&] {
            qf::launch_q8_kpar_pair(q, i == 0 ? nullptr : w, 24, i == 1 ? nullptr : w, 72, i == 2 ? nullptr : f, i == 3 ? nullptr : f,
                                    i == 4 ? nullptr : f, 3072, 1);
        });
    // Everything is checked before the first launch, so these never touch the small buffers.
    const qf::ShadowHead head{qf::Shadow::q1, w, w, false, 262144, 3072};
    auto off = head, crooked = head, crooked_w = head;
    off.mode = qf::Shadow::off;
    crooked.shadow = w + 32;
    crooked_w.planar = true;
    crooked_w.W = w + 4;
    throws("shadow head off", [&] { qf::launch_shadow_argmax(q, off, f, f, kept, token); });
    throws("shadow codes off a 64-byte border", [&] { qf::launch_shadow_argmax(q, crooked, f, f, kept, token); });
    throws("planar head off an 8-byte border", [&] { qf::launch_shadow_argmax(q, crooked_w, f, f, kept, token); });
    throws("shadow head without a list of bands", [&] { qf::launch_shadow_argmax(q, head, f, f, nullptr, token); });

    const float inf = std::numeric_limits<float>::infinity(), nan = std::numeric_limits<float>::quiet_NaN();
    require(qf::band_key(-0.0f, 5) == qf::band_key(0.0f, 5) && qf::band_key(-0.0f, 4) > qf::band_key(0.0f, 5) &&
                qf::band_key(0.0f, 4) > qf::band_key(-0.0f, 5), "band order: zeros of both signs are equal, the lower band wins");
    const float rising[] = {nan, -inf, -1.0f, -1e-42f, 0.0f, 1e-42f, 1.0f, inf};
    for (size_t i = 1; i < std::size(rising); ++i)
        require(qf::band_key(rising[i], 65535) > qf::band_key(rising[i - 1], 0), "band order: value " + std::to_string(i));
}

// ---- (d) The last argmax, on logits made by hand -----------------------------------------------------------------------

void test_band_argmax(sycl::queue& q) {
    Card c(q);
    int32_t* out = c.room<int32_t>(3);
    const float nan = std::numeric_limits<float>::quiet_NaN();
    for (const int keep : {48, 64}) {
        std::vector<uint32_t> kept(static_cast<size_t>(keep));
        for (int i = 0; i < keep; ++i) kept[size_t(i)] = uint32_t(16383 - i * 7);   // descending: a later slot is a smaller token
        std::shuffle(kept.begin() + 1, kept.end(), rng);                            // slot 0 stays the last band of the vocabulary
        const auto run = [&](const std::vector<float>& logits, const std::string& what) {
            float best = -1e38f;
            int64_t want = 0;   // like launch_argmax(): nothing above -1e38f is token 0
            for (size_t i = 0; i < logits.size(); ++i) {
                const int64_t token = int64_t(kept[i / 16]) * 16 + int64_t(i % 16);
                if (logits[i] > best || (logits[i] == best && token < want)) best = logits[i], want = token;
            }
            const int32_t guard = -77;
            q.fill(out, guard, 3).wait_and_throw();
            qf::launch_band_argmax(q, c.put(kept), c.put(logits), keep, out + 1);
            const auto got = c.get(out, 3);
            require(got[1] == want && got[0] == guard && got[2] == guard,
                    "band argmax " + what + " keep=" + std::to_string(keep) + ": " + std::to_string(got[1]) + ", expected " + std::to_string(want));
        };
        std::vector<float> l(size_t(keep) * 16);
        for (int round = 0; round < 8; ++round) {
            for (auto& v : l) v = float(int(rng() % 5)) - 2.0f;   // hundreds of equal maxima
            run(l, "ties");
        }
        std::fill(l.begin(), l.end(), -3.5f);
        run(l, "all equal");
        l[15] = 1.0f;
        run(l, "last token of the vocabulary");
        l[3] = nan;
        run(l, "one NaN");
        std::fill(l.begin(), l.end(), 0.0f);
        for (size_t i = 0; i < l.size(); i += 2) l[i] = -0.0f;
        run(l, "signed zeros");
        std::fill(l.begin(), l.end(), nan);
        run(l, "all NaN");
        l[35] = -1e38f;
        run(l, "a logit on the -1e38 border");
        l[35] = std::nextafter(-1e38f, 0.0f);
        run(l, "a logit just above the border");
        std::fill(l.begin(), l.end(), -std::numeric_limits<float>::infinity());
        run(l, "all -Inf");
    }
    // BandArgmaxKernel<true> (out_margin): verify v1 - v2, ties, sentinels, NaNs, signed zeros, and guard words.
    float* m_out = c.room<float>(3);
    for (const int keep : {48, 64}) {
        std::vector<uint32_t> kept(static_cast<size_t>(keep));
        for (int i = 0; i < keep; ++i) kept[size_t(i)] = uint32_t(16383 - i * 7);
        std::shuffle(kept.begin() + 1, kept.end(), rng);
        const auto run_m = [&](const std::vector<float>& logits, const std::string& what) {
            float v1 = -1e38f, v2 = -1e38f;
            int64_t want = 0;
            for (size_t i = 0; i < logits.size(); ++i) {
                const float x = logits[i];
                const int64_t token = int64_t(kept[i / 16]) * 16 + int64_t(i % 16);
                if (x > v1 || (x == v1 && token < want)) {
                    v2 = v1;
                    v1 = x;
                    want = token;
                } else if (x > v2) {
                    v2 = x;
                }
            }
            const float want_m = (v2 <= -1e38f || v1 <= -1e38f || v1 == v2) ? 0.0f : v1 - v2;
            const int32_t guard = -77;
            const float m_guard = -1234.5f;
            q.fill(out, guard, 3).wait_and_throw();
            q.fill(m_out, m_guard, 3).wait_and_throw();
            qf::launch_band_argmax(q, c.put(kept), c.put(logits), keep, out + 1, m_out + 1);
            const auto got = c.get(out, 3);
            const auto got_m = c.get(m_out, 3);
            require(got[1] == want && got[0] == guard && got[2] == guard,
                    "band argmax(margin) tok " + what + " keep=" + std::to_string(keep));
            require(std::memcmp(&got_m[1], &want_m, sizeof(float)) == 0 && got_m[0] == m_guard && got_m[2] == m_guard,
                    "band argmax(margin) val " + what + " keep=" + std::to_string(keep) + ": got " + std::to_string(got_m[1]) +
                        ", want " + std::to_string(want_m));
        };
        std::vector<float> l(size_t(keep) * 16, -5.0f);
        l[17] = 3.25f;
        l[40] = 1.50f;
        run_m(l, "distinct top2");
        l[99] = 3.25f;
        run_m(l, "tied top2");
        std::fill(l.begin(), l.end(), -2e38f);
        l[10] = 2.0f;
        run_m(l, "single above border");
        std::fill(l.begin(), l.end(), -1e38f);
        run_m(l, "all on -1e38 border");
        std::fill(l.begin(), l.end(), nan);
        run_m(l, "all NaN");
        std::fill(l.begin(), l.end(), -std::numeric_limits<float>::infinity());
        run_m(l, "all -Inf");
        std::fill(l.begin(), l.end(), 0.0f);
        for (size_t i = 0; i < l.size(); i += 2) l[i] = -0.0f;
        run_m(l, "signed zeros");
    }
}

// ---- (b) Speed from DRAM -----------------------------------------------------------------------------------------------

// Reads 128 MiB, 4 KiB a sub-group.
struct ReadKernel : qf::KernelProps {
    const uint8_t* p;
    uint32_t* out;
    ReadKernel(const uint8_t* from, uint32_t* o) : p(from), out(o) {}
    void operator()(sycl::nd_item<1> it) const {
        const size_t at = it.get_global_id(0) / qf::kSg * 4096, lane = it.get_sub_group().get_local_linear_id();
        uint32_t sum = 0;
        for (size_t i = 0; i < 4096; i += 128) {
            const sycl::uint2 v = qf::load_u2(p + at + i + lane * 8);
            sum ^= v.x() + v.y();
        }
        if (sum == 0x12345678u) *out = sum;   // practically never, but the reads have to happen
    }
};

// Puts other data into L2, so that the next kernel reads its weights from DRAM. () only reads, as the launches between two passes over the
// same weights mostly do. dirty() is the copy used up to Wave-NC6: it leaves L2 full of lines to write back, and the kernel measured next
// pays for that, about 40 us whatever its size.
struct Flush {
    sycl::queue& q;
    uint8_t* p;
    uint32_t* out;
    static constexpr size_t kHalf = size_t(128) << 20;
    Flush(Card& c, const uint8_t* entropy) : q(c.q), p(c.room<uint8_t>(2 * kHalf)), out(c.room<uint32_t>(1)) {
        q.memcpy(p, entropy, 2 * kHalf).wait_and_throw();
    }
    void operator()() { q.parallel_for(sycl::nd_range<1>(kHalf / 4096 * qf::kSg, 8 * qf::kSg), ReadKernel(p, out)).wait_and_throw(); }
    void dirty() { q.memcpy(p, p + kHalf, kHalf).wait_and_throw(); }
};

void bench_gemv(Card& c, Flush& flush, const uint8_t* raw, const uint8_t* planar, int N, int K) {
    sycl::queue& q = c.q;
    const float* x = c.put(make_x(0, size_t(4) * K));
    float* y = c.room<float>(size_t(4) * N);
    const double gb = double(qf::q8_bytes(N, K)) * 1e-9;
    for (const int M : {1, 4}) {
        std::vector<double> t_raw, t_planar;
        for (int rep = 0; rep < 12; ++rep) {
            flush();
            const sycl::event r = M == 1 ? reference<1>(q, raw, x, y, N, K) : reference<4>(q, raw, x, y, N, K);
            q.wait_and_throw();
            flush();
            sycl::event p;
            qf::launch_planar_gemm(q, planar, x, y, N, K, M, 0, 8, [&](const sycl::event& e) { p = e; });   // one pass for M = 1 and 4
            q.wait_and_throw();
            if (rep < 3) continue;
            t_raw.push_back(event_ms(r));
            t_planar.push_back(event_ms(p));
        }
        const double a = median(t_raw), b = median(t_planar);
        std::printf("  N=%-6d K=%-5d M=%d  file layout %8.4f ms %6.1f GB/s   planar %8.4f ms %6.1f GB/s   %.3fx\n", N, K, M, a, gb / a * 1e3, b,
                    gb / b * 1e3, a / b);
    }
}

// v2 against V1 on the shapes of the model, cold weights, in the order A B B A. The last pair of columns: behind the old, dirty flush.
void bench_v2(sycl::queue& q, const uint8_t* entropy) {
    Card c(q);
    Flush flush(c, entropy);
    const float* x = c.put(make_x(0, size_t(8) * 18432));
    float *y = c.room<float>(size_t(8) * 18432), *g = c.room<float>(size_t(8) * kQkvN[3]);
    const auto compare = [&](const std::string& name, double gb, auto&& go) {   // go(v2, emit): one launch
        double ms[2][2];
        for (const int dirty : {0, 1}) {
            std::vector<double> t[2];
            for (int rep = 0; rep < 12; ++rep)
                for (const int which : {0, 1, 1, 0}) {
                    dirty ? flush.dirty() : flush();
                    sycl::event e;
                    go(which == 1, [&](const sycl::event& launched) { e = launched; });
                    q.wait_and_throw();
                    if (rep >= 2) t[which].push_back(event_ms(e));
                }
            for (const int which : {0, 1}) ms[dirty][which] = median(t[which]);
        }
        std::printf("  %-22s V1 %7.1f us %5.1f GB/s   v2 %7.1f us %5.1f GB/s   %.3fx   | dirty L2: %5.1f -> %5.1f GB/s %.3fx\n", name.c_str(),
                    ms[0][0] * 1e3, gb / ms[0][0] * 1e3, ms[0][1] * 1e3, gb / ms[0][1] * 1e3, ms[0][0] / ms[0][1], gb / ms[1][0] * 1e3,
                    gb / ms[1][1] * 1e3, ms[1][0] / ms[1][1]);
    };
    std::printf("Planar Q8_0, V1 against v2 from DRAM, ABBA, median of 20\n");
    for (const auto& [N, K] : {std::pair{12288, 3072}, std::pair{3072, 12288}, std::pair{16896, 3072}, std::pair{18432, 3072}, std::pair{3072, 18432},
                               std::pair{12288, 768}, std::pair{768, 3072}}) {
        uint8_t *raw = c.room<uint8_t>(qf::q8_bytes(N, K)), *planar = c.room<uint8_t>(qf::q8_bytes(N, K));
        fill_weights(q, raw, N, K, false, false);
        qf::launch_planar_repack(q, raw, planar, N, K).wait_and_throw();
        for (const int M : {1, 2, 3, 4, 5, 6, 8})
            compare("N=" + std::to_string(N) + " K=" + std::to_string(K) + " M=" + std::to_string(M), double(qf::q8_bytes(N, K)) * 1e-9,
                    [&](bool v2, const auto& emit) { qf::launch_planar_gemm(q, planar, x, y, N, K, M, 0, 8, emit, v2); });
    }
    const Qkvg w(c, false);
    for (const int M : {1, 2, 3, 4, 5, 6, 8})
        compare("q k v gate M=" + std::to_string(M), double(qf::q8_bytes(kQkvPitch + kQkvN[3], kQkvK)) * 1e-9, [&](bool v2, const auto& emit) {
            qf::launch_planar_qkvg(q, w.part[0], w.part[1], w.part[2], w.part[3], x, y, kQkvPitch, g, kQkvK, M, 8, emit, v2);
        });
}

// Fused against separate launches, both with cold weights, in the order A B B A. Kernel time and submit-to-finish.
template <class A, class B> void bench_abba(sycl::queue& q, Flush& flush, const char* name, A&& separate, B&& fused) {
    std::vector<double> card[2], wall[2];
    const auto run = [&](int which, bool keep) {
        flush();
        std::vector<sycl::event> events;
        const auto emit = [&](const sycl::event& e) { events.push_back(e); };
        const auto t0 = std::chrono::steady_clock::now();
        which == 0 ? separate(emit) : fused(emit);
        q.wait_and_throw();
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        double sum = 0.0;
        for (const auto& e : events) sum += event_ms(e);
        if (keep) card[which].push_back(sum), wall[which].push_back(ms);
    };
    for (int rep = 0; rep < 12; ++rep)
        for (const int which : {0, 1, 1, 0}) run(which, rep >= 2);
    const double a = median(card[0]), b = median(card[1]), wa = median(wall[0]), wb = median(wall[1]);
    std::printf("  %-28s separate %8.4f ms (%8.4f wall)   fused %8.4f ms (%8.4f wall)   %.3fx (%.3fx wall)\n", name, a, wa, b, wb, a / b, wa / wb);
}
void bench_fused(sycl::queue& q, const uint8_t* entropy) {
    Card c(q);
    Flush flush(c, entropy);
    const Qkvg w(c, false);
    uint8_t *alpha = c.room<uint8_t>(qf::q8_bytes(24, kQkvK)), *beta = c.room<uint8_t>(qf::q8_bytes(72, kQkvK));
    fill_weights(q, alpha, 24, kQkvK, false, false);
    fill_weights(q, beta, 72, kQkvK, false, false);
    const float* x = c.put(make_x(0, size_t(8) * kQkvK));
    float *y = c.room<float>(size_t(8) * kQkvPitch), *g = c.room<float>(size_t(8) * 9216);
    std::printf("Fused launches from DRAM, ABBA, median of 20\n");
    for (const int M : {1, 4, 5, 6}) {
        bench_abba(q, flush, ("q k v gate M=" + std::to_string(M)).c_str(),
                   [&](const auto& emit) {
                       for (int i = 0, col = 0; i < 4; col += kQkvN[i++])
                           qf::launch_planar_gemm(q, w.planar[i], x, i < 3 ? y + col : g, kQkvN[i], kQkvK, M, i < 3 ? kQkvPitch : 0, 8, emit);
                   },
                   [&](const auto& emit) {
                       qf::launch_planar_qkvg(q, w.part[0], w.part[1], w.part[2], w.part[3], x, y, kQkvPitch, g, kQkvK, M, 8, emit);
                   });
    }
    for (const int M : {5, 6})
        bench_abba(q, flush, ("N=9216 M=" + std::to_string(M) + " cap 4 / 8").c_str(),
                   [&](const auto& emit) { qf::launch_planar_gemm(q, w.planar[1], x, g, 9216, kQkvK, M, 0, 4, emit); },
                   [&](const auto& emit) { qf::launch_planar_gemm(q, w.planar[1], x, g, 9216, kQkvK, M, 0, 8, emit); });
    bench_abba(q, flush, "alpha + beta M=1",
               [&](const auto& emit) {
                   struct Part { const uint8_t* W; int N; float* out; };   // alpha to y and beta to g, as in the fused launch
                   for (const Part p : {Part{beta, 72, g}, Part{alpha, 24, y}})
                       emit(q.submit([&](sycl::handler& h) {
                           sycl::local_accessor<float, 1> slm(16, h);
                           h.parallel_for(sycl::nd_range<1>(size_t(p.N) * 256, 256), KparReferenceKernel(p.W, x, p.out, kQkvK, 0.0f, slm));
                       }));
               },
               [&](const auto& emit) { qf::launch_q8_kpar_pair(q, alpha, 24, beta, 72, x, y, g, kQkvK, 1, 8, emit); });
}

// ---- (c) Shadow head ---------------------------------------------------------------------------------------------------

constexpr int kVocab = 262144, kDim = 3072, kBands = kVocab / 16;

double dot(const std::vector<float>& a, const std::vector<double>& b) {
    double s = 0.0;
    for (size_t i = 0; i < a.size(); ++i) s += double(a[i]) * b[i];
    return s;
}
// The shadow's score of a row, from its definition and with x unrounded.
double shadow_score(qf::Shadow mode, const std::vector<float>& w, const std::vector<float>& x) {
    const int span = mode == qf::Shadow::q1 ? 256 : 128;
    double score = 0.0;
    for (size_t at = 0; at < w.size(); at += size_t(span)) {
        double d = 0.0, sum = 0.0;
        if (mode == qf::Shadow::q1) {
            for (int k = 0; k < span; ++k) d += std::fabs(double(w[at + size_t(k)])) / span;
        } else {
            for (int k = 0; k < span; ++k) d += double(w[at + size_t(k)]) * w[at + size_t(k)] / span;
            d = std::sqrt(d) * 0.4528;
            for (int round = 0; round < 2; ++round) {
                double num = 0.0, den = 0.0;
                for (int k = 0; k < span; ++k) {
                    const double a = std::fabs(double(w[at + size_t(k)])), level = a > 2.0 * d ? 3.0 : 1.0;
                    num += a * level;
                    den += level * level;
                }
                d = num / den;
            }
        }
        for (int k = 0; k < span; ++k) {
            const double v = w[at + size_t(k)], level = mode == qf::Shadow::q2 && std::fabs(v) > 2.0 * d ? 3.0 : 1.0;
            sum += (v >= 0.0 ? level : -level) * x[at + size_t(k)];
        }
        score += d * sum;
    }
    return score;
}

struct Profile {
    std::string name;
    int target = -1;   // the expected token; -1: no structure, only reported
    std::vector<float> x;
};
// x = noise + a * (unit vector along the target's row). a / |x| sets how far the target stands above the other rows, whose logits are
// normal with a maximum near 4.6 sigma: sharp is 22 sigma, medium 12. Tight: a second row in another band 0.1% behind the first.
std::vector<Profile> make_profiles() {
    std::vector<int> rows = {0, kVocab - 1, kTwinA, kTwinB, 16 * 8191 + 15, 16 * 8192};
    while (rows.size() < 20) rows.push_back(2000 + int(rng() % 190000u));
    std::normal_distribution<double> normal;
    std::vector<Profile> all;
    for (int i = 0; i < 24; ++i) {
        std::vector<double> x(kDim);
        for (auto& v : x) v = normal(rng);
        Profile p;
        const int kind = i < 20 ? i % 3 : 3;
        p.name = std::string(kind == 0 ? "sharp" : kind == 1 ? "medium" : kind == 2 ? "tight" : "noise") + " #" + std::to_string(i);
        if (kind < 3) {
            p.target = rows[size_t(i)];
            const auto t = host_row(p.target, kDim);
            const auto add = [&](const std::vector<float>& w, double f) {
                for (size_t k = 0; k < x.size(); ++k) x[k] += f * w[k];
            };
            const auto norm = [](const std::vector<float>& w) {
                double s = 0.0;
                for (const float v : w) s += double(v) * v;
                return std::sqrt(s);
            };
            add(t, (kind == 0 ? 24.0 : 12.0) / norm(t));
            if (kind == 2) {
                const auto u = host_row(200100 + i * 1601, kDim);
                add(u, 12.0 / norm(u));
                std::vector<float> diff(t);
                for (size_t k = 0; k < diff.size(); ++k) diff[k] -= u[k];
                add(diff, (1e-3 * dot(t, x) - dot(diff, x)) / (norm(diff) * norm(diff)));
            }
        }
        p.x.assign(x.begin(), x.end());
        all.push_back(std::move(p));
    }
    return all;
}

void test_shadow(sycl::queue& q, bool bench) {
    Card c(q);
    const size_t bytes = qf::q8_bytes(kVocab, kDim);
    uint8_t *raw = c.room<uint8_t>(bytes), *planar = c.room<uint8_t>(bytes);
    fill_weights(q, raw, kVocab, kDim, false, /*head=*/true);
    const sycl::event repack = qf::launch_planar_repack(q, raw, planar, kVocab, kDim);
    q.wait_and_throw();
    std::printf("repack of the head: %.1f ms\n", event_ms(repack));
    Flush flush(c, raw);

    const auto profiles = make_profiles();
    std::vector<const float*> xs;
    std::vector<std::vector<float>> exact;   // the logits of the whole head
    std::vector<int> best;
    for (const Profile& p : profiles) {
        xs.push_back(c.put(p.x));
        float* y = c.room<float>(kVocab);
        reference<1>(q, raw, xs.back(), y, kVocab, kDim);
        exact.push_back(c.get(y, kVocab));
        best.push_back(int(std::max_element(exact.back().begin(), exact.back().end()) - exact.back().begin()));   // the first of equals
        if (p.target >= 0)
            require(best.back() == p.target, "profile " + p.name + ": the exact argmax is " + std::to_string(best.back()) + ", planned " +
                                                 std::to_string(p.target));
    }
    float* y = c.room<float>(kVocab);
    qf::launch_planar_gemm(q, planar, xs[0], y, kVocab, kDim, 1);
    expect_bits(c.get(y, kVocab), exact[0], "planar head");

    const qf::ShadowScratch at = qf::shadow_scratch(kVocab);
    float* scratch = c.room<float>(at.floats + 16);
    uint32_t* d_kept = c.room<uint32_t>(qf::kMaxKeep + 16);
    int32_t* out = c.room<int32_t>(1);
    for (const qf::Shadow mode : {qf::Shadow::q1, qf::Shadow::q2}) {
        const std::string name = mode == qf::Shadow::q1 ? "Q1_SYM256" : "Q2_SYM128";
        const int keep = qf::shadow_keep(mode);
        uint8_t* shadow = c.room<uint8_t>(qf::shadow_bytes(mode, kVocab, kDim));
        const sycl::event build = qf::launch_shadow_build(q, mode, raw, shadow, kVocab, kDim);
        q.wait_and_throw();
        const auto draft = [&](const float* x, bool from_planar, std::vector<sycl::event>* events = nullptr) {
            qf::launch_shadow_argmax(q, {mode, shadow, from_planar ? planar : raw, from_planar, kVocab, kDim}, x, scratch, d_kept, out,
                                     [&](const sycl::event& e) { if (events) events->push_back(e); });
        };
        int hits = 0, planned = 0, noise_hits = 0, noise = 0;
        for (size_t i = 0; i < profiles.size(); ++i) {
            const Profile& p = profiles[i];
            for (const bool from_planar : {true, false}) {
                const std::string what = name + (from_planar ? " planar " : " raw ") + p.name;
                const float sentinel = 1234.5f;
                constexpr uint32_t kGuard = 0xDEADBEEFu;
                q.fill(scratch, sentinel, at.floats + 16);
                q.fill(d_kept, kGuard, qf::kMaxKeep + 16).wait_and_throw();
                draft(xs[i], from_planar);
                const int token = c.get(out, 1)[0];
                const auto all = c.get(scratch, at.floats + 16);
                require(std::all_of(all.end() - 16, all.end(), [&](float v) { return v == sentinel; }), what + ": wrote past its scratch");

                auto kept = c.get(d_kept, qf::kMaxKeep + 16);
                require(std::all_of(kept.begin() + keep, kept.end(), [&](uint32_t b) { return b == kGuard; }), what + ": wrote past its bands");
                kept.resize(size_t(keep));
                std::vector<uint32_t> order(kBands);
                for (int b = 0; b < kBands; ++b) order[size_t(b)] = uint32_t(b);
                std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return qf::band_key(all[a], a) > qf::band_key(all[b], b); });
                order.resize(size_t(keep));
                auto sorted = kept;
                std::sort(sorted.begin(), sorted.end());
                std::sort(order.begin(), order.end());
                require(sorted == order, what + ": the bands kept are not the best ones");
                if (sorted != order) continue;   // the band numbers index host memory below

                std::vector<float> got(all.begin() + ptrdiff_t(at.logits), all.begin() + ptrdiff_t(at.logits) + keep * 16), want;
                int expected = 0;
                float top = -1e38f;
                for (const uint32_t b : kept)
                    for (uint32_t r = 0; r < 16; ++r) {
                        const int t = int(b * 16 + r);
                        const float v = exact[i][size_t(t)];
                        want.push_back(v);
                        if (v > top || (v == top && t < expected)) top = v, expected = t;
                    }
                expect_bits(got, want, what + ": exact logits");
                require(token == expected, what + ": token " + std::to_string(token) + ", the best row kept is " + std::to_string(expected));
                if (!from_planar) continue;
                (p.target >= 0 ? planned : noise) += 1;
                (p.target >= 0 ? hits : noise_hits) += token == best[i];
                if (p.target >= 0 && token != best[i]) std::fprintf(stderr, "  %s: missed token %d\n", what.c_str(), best[i]);

                if (i % 6 != 0) continue;   // the scan against its definition, on a few bands
                double xx = 0.0;
                for (const float v : p.x) xx += double(v) * v;
                for (const int band : {0, best[i] / 16, 4711, kBands - 1}) {
                    double score = -1e300, ww = 0.0;
                    for (int r = 0; r < 16; ++r) {
                        const auto w = host_row(band * 16 + r, kDim);
                        score = std::max(score, shadow_score(mode, w, p.x));
                        for (const float v : w) ww += double(v) * v / (16.0 * kDim);
                    }
                    const double off = std::fabs(score - all[size_t(band)]) / std::sqrt(ww * xx);   // in sigmas of the logits
                    require(off < 0.1, what + ": band " + std::to_string(band) + " scores " + std::to_string(all[size_t(band)]) + ", expected " +
                                           std::to_string(score));
                }
            }
        }
        std::printf("%s: %.0f MiB, built in %.1f ms, %d bands of %d. Top-1 recall %d/%d (sharp, medium, tight); without a clear winner %d/%d\n",
                    name.c_str(), double(qf::shadow_bytes(mode, kVocab, kDim)) / double(1u << 20), event_ms(build), keep, kBands, hits, planned,
                    noise_hits, noise);
        require(planned == 20 && hits == planned, name + ": top-1 recall");

        // Activations that are zero or not finite. The scan must score them like the finite x it documents, bit for bit, and the token must
        // be the best of the bands kept by the exact logits of the x given: 0 where all of those are NaN.
        const float nan = std::numeric_limits<float>::quiet_NaN(), inf = std::numeric_limits<float>::infinity();
        struct Odd { const char* what; std::vector<float> x; bool all_nan; };
        std::vector<Odd> odd;
        odd.push_back({"x = 0", std::vector<float>(kDim, 0.0f), false});
        odd.push_back({"x = -0", std::vector<float>(kDim, -0.0f), false});
        odd.push_back({"x = NaN", std::vector<float>(kDim, nan), true});
        const auto poison = [&](const char* what, std::initializer_list<std::pair<int, float>> at_, bool all_nan) {
            odd.push_back({what, profiles[0].x, all_nan});
            for (const auto& [k, v] : at_) odd.back().x[size_t(k)] = v;
        };
        poison("one NaN", {{300, nan}}, true);
        poison("one -NaN", {{3071, -nan}}, true);
        poison("one +Inf", {{17, inf}}, false);
        poison("one -Inf", {{2049, -inf}}, false);
        poison("Inf, -Inf and NaN", {{0, inf}, {1, -inf}, {1000, nan}}, true);
        poison("a huge finite value", {{511, std::numeric_limits<float>::max()}}, false);
        for (const Odd& o : odd) {
            std::vector<float> finite = o.x;
            for (float& v : finite) v = std::isnan(v) ? 0.0f : std::clamp(v, -qf::kScanMax, qf::kScanMax);
            const float *x = c.put(o.x), *x_finite = c.put(finite);
            draft(x_finite, false);
            const auto want_scores = c.get(scratch, kBands);
            reference<1>(q, raw, x, y, kVocab, kDim);
            const auto logits = c.get(y, kVocab);
            for (const bool from_planar : {true, false}) {
                const std::string what = name + (from_planar ? " planar " : " raw ") + o.what;
                q.fill(out, int32_t(-77), 1).wait_and_throw();
                draft(x, from_planar);
                const int token = c.get(out, 1)[0];
                const auto scores = c.get(scratch, kBands);
                const auto kept = c.get(d_kept, size_t(keep));
                expect_bits(scores, want_scores, what + ": band scores");
                require(std::all_of(scores.begin(), scores.end(), [](float v) { return std::isfinite(v); }), what + ": a band score is not finite");
                const bool in_range = std::all_of(kept.begin(), kept.end(), [](uint32_t b) { return b < uint32_t(kBands); });
                require(in_range, what + ": a band out of range");
                if (!in_range) continue;
                int expected = 0;
                float top = -1e38f;
                for (const uint32_t b : kept)
                    for (uint32_t r = 0; r < 16; ++r) {
                        const int t = int(b * 16 + r);
                        const float v = logits[size_t(t)];
                        if (v > top || (v == top && t < expected)) top = v, expected = t;
                    }
                if (o.all_nan || o.x[0] == 0.0f) require(expected == 0, what + ": the reference expects token " + std::to_string(expected));
                require(token == expected, what + ": token " + std::to_string(token) + ", expected " + std::to_string(expected));
            }
        }

        if (!bench) continue;
        for (const bool from_planar : {false, true}) {   // the engine keeps the head in the file layout
            std::vector<double> card, wall, step[4];
            for (int rep = 0; rep < 18; ++rep) {
                flush();
                std::vector<sycl::event> events;
                const auto t0 = std::chrono::steady_clock::now();
                draft(xs[size_t(rep)], from_planar, &events);
                q.wait_and_throw();
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                if (rep < 3 || events.size() != 4) continue;
                double sum = 0.0;
                for (size_t i = 0; i < 4; ++i) {
                    step[i].push_back(event_ms(events[i]));
                    sum += step[i].back();
                }
                card.push_back(sum);
                wall.push_back(ms);
            }
            if (card.empty()) throw std::logic_error("launch_shadow_argmax: expected 4 launches");
            std::printf("  a draft from DRAM, %s head: %.4f ms in kernels (scan %.4f, select %.4f, exact rows %.4f, argmax %.4f), %.4f ms submit "
                        "to finish\n", from_planar ? "planar" : "file layout", median(card), median(step[0]), median(step[1]), median(step[2]),
                        median(step[3]), median(wall));
        }
    }
    if (!bench) return;
    std::printf("Q8_0 GEMV from DRAM, median of 9\n");
    bench_gemv(c, flush, raw, planar, kVocab, kDim);
    for (const auto& [N, K] : {std::pair{12288, 3072}, std::pair{3072, 12288}}) {
        uint8_t *r = c.room<uint8_t>(qf::q8_bytes(N, K)), *p = c.room<uint8_t>(qf::q8_bytes(N, K));
        fill_weights(q, r, N, K, false, false);
        qf::launch_planar_repack(q, r, p, N, K).wait_and_throw();
        bench_gemv(c, flush, r, p, N, K);
    }
    bench_fused(q, raw);
    bench_v2(q, raw);
}
}  // namespace

int main(int argc, char** argv) {
    bool bench = true;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) != "--skip-bench") {
            std::fprintf(stderr, "usage: %s [--skip-bench]\n", argv[0]);
            return 2;
        }
        bench = false;
    }
    try {
        sycl::queue q(sycl::gpu_selector_v, {sycl::property::queue::in_order{}, sycl::property::queue::enable_profiling{}});
        std::printf("%s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
        test_arguments(q);
        test_overlap(q);
        test_parity(q);
        test_pitch(q);
        test_qkvg(q);
        test_kpar_pair(q);
        test_band_argmax(q);
        test_shadow(q, bench);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL exception: %s\n", e.what());
        ++failures;
    }
    std::printf("test_nemochonk_q8_fast_gpu: %d checks, %d failures\n", checks, failures);
    return failures ? 1 : 0;
}
