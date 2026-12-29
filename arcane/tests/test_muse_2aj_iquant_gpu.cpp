// Wave-2AJ, 2AK: muse_glimmer_iquant_fast.hpp against iquant_detail::GemmKernel (Q2_0: Q20GemmKernel), a scalar model of it, and FP64.
// Decoupled: no umbrella header. Compile with build.sh's flags:
//   -O2 -std=c++20 -fp-model=precise -ffp-contract=off -foffload-fp32-prec-div -foffload-fp32-prec-sqrt -fsycl-targets=intel_gpu_bmg_g31
// Sections, all by default, or one of them with --only:
//   perm    CPU and GPU permutations agree, and undo themselves, memcmp
//   exact   launch_exact_fp32: memcmp with GemmKernel (its -0.0f turned into +0.0f, and counted) and with the scalar model
//           IQ4_XS: memcmp with launch_gemm_typed<GGML_IQ4_XS, 8>, or with match_iq4xs_gemv with GemvIq4xsMrKernel (both copied below),
//           and with scalar models of the two. No -0.0f is turned into anything there
//   dpas    launch_fast_dpas against FP64, and the bits of all its tiles of x and teams, with and without B70_MUSE_IQ_DPAS_MT16=1
//   bench   ABBA with GemmKernel. cold: a sweep over 256 MiB of different matrices. warm: one matrix over and over
//   tiles   the same for launch_fast_dpas with and without B70_MUSE_IQ_DPAS_MT16=1, and for the tiles it does not use
// --type 0..8 takes one type (the order of kTypes), so that parts can run side by side.
// -DB70_TEST_MT64 adds the probe with tiles of 64 rows.
#include <sycl/sycl.hpp>
#include "device.hpp"
#include "gguf.hpp"
#include "iquant_lut_cache.hpp"
#include "xe2_iquant_gguf.hpp"
#include "../src/models/muse_glimmer_iquant_fast.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#if defined(B70_XE_LPG) || defined(B70_SHARED_HOST_ONLY)
int main() {
    std::printf("test_muse_2aj_iquant_gpu: skipped (B70_XE_LPG/host-only)\n");
    return 0;
}
#else
namespace iq = b70::muse::iqfast;
namespace id = b70::iquant_detail;

// GemvIq4xsMrKernel of xe2_gemv.hpp, which the umbrella header would bring in. Every operation is the original's.
template <int MR>
struct RefGemvIq4xsMrKernel {
    static constexpr int kR = 2, kWgSg = 16;
    const uint8_t* W;
    const float* X;
    float* Y;
    const float* bias;
    int N, K, n_blocks;
    size_t row_bytes;
    bool add_to_y;
    sycl::local_accessor<float, 1> tab;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const int tid = static_cast<int>(it.get_local_id(0));
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int row0 = static_cast<int>(it.get_group(0)) * (kWgSg * kR) + sg_id * kR;
        const int sub4 = lane >> 2, l4 = (lane & 3) * 4;
        if (tid < 16) tab[tid] = b70::iq4nl_val(tid);
        it.barrier(sycl::access::fence_space::local_space);
        float acc[kR][MR];
        #pragma unroll
        for (int r = 0; r < kR; ++r)
            #pragma unroll
            for (int m = 0; m < MR; ++m) acc[r][m] = 0.0f;
        for (int b = 0; b < n_blocks; ++b) {
            #pragma unroll
            for (int r = 0; r < kR; ++r) {
                if (row0 + r >= N) continue;
                const uint32_t* hdr = reinterpret_cast<const uint32_t*>(
                    W + static_cast<size_t>(row0 + r) * row_bytes + static_cast<size_t>(b) * 136);
                const uint32_t h0 = hdr[0], scales_l = hdr[1];
                const float d = b70::f16_bits_to_f32(static_cast<uint16_t>(h0 & 0xFFFFu));
                const uint32_t scales_h = h0 >> 16;
                float res[MR];
                #pragma unroll
                for (int m = 0; m < MR; ++m) res[m] = 0.0f;
                #pragma unroll
                for (int pass = 0; pass < 2; ++pass) {
                    const int ib = pass * 4 + sub4;
                    const int ls = static_cast<int>(((scales_l >> (4 * ib)) & 0xFu) | (((scales_h >> (2 * ib)) & 3u) << 4));
                    const float dl = d * static_cast<float>(ls - 32);
                    const uint32_t qv = hdr[2 + pass * 16 + lane];
                    const int off = ib * 32 + l4;
                    float vlo[4], vhi[4];
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const uint32_t by = (qv >> (i * 8)) & 0xFFu;
                        vlo[i] = tab[by & 0xFu];
                        vhi[i] = tab[by >> 4];
                    }
                    #pragma unroll
                    for (int m = 0; m < MR; ++m) {
                        const float* xp = X + static_cast<size_t>(m) * static_cast<size_t>(K) + static_cast<size_t>(b) * 256 + off;
                        const sycl::float4 xa = *reinterpret_cast<const sycl::float4*>(xp);
                        const sycl::float4 xb = *reinterpret_cast<const sycl::float4*>(xp + 16);
                        const float xl[4] = {xa.x(), xa.y(), xa.z(), xa.w()};
                        const float xh[4] = {xb.x(), xb.y(), xb.z(), xb.w()};
                        float s_acc = 0.0f;
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) s_acc += vlo[i] * xl[i] + vhi[i] * xh[i];
                        res[m] += dl * s_acc;
                    }
                }
                #pragma unroll
                for (int m = 0; m < MR; ++m) acc[r][m] += res[m];
            }
        }
        #pragma unroll
        for (int r = 0; r < kR; ++r) {
            const int row = row0 + r;
            if (row >= N) continue;
            #pragma unroll
            for (int m = 0; m < MR; ++m) {
                const float tot = sycl::reduce_over_group(sg, acc[r][m], sycl::plus<float>());
                if (lane == 0) {
                    const float bv = bias ? bias[row] : 0.0f;
                    float* yp = Y + static_cast<size_t>(m) * static_cast<size_t>(N) + static_cast<size_t>(row);
                    if (add_to_y) *yp += tot + bv; else *yp = tot + bv;
                }
            }
        }
    }
};

// The kernel of launch_gemm_typed<GGML_IQ4_XS, 8> of xe2_gemv.hpp, for up to 8 rows of x. Every operation is the original's.
struct RefGemmIq4xs8Kernel {
    static constexpr int MAX_M = 8, WG_ROWS = 16;   // B70_WG_ROWS
    const uint8_t* W;
    const float* X;
    float* Y;
    const float* bias;
    int N, K, M, n_blocks;
    size_t row_bytes;
    bool add_to_y;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        int sg_id = static_cast<int>(sg.get_group_linear_id());
        int lane  = static_cast<int>(sg.get_local_linear_id());
        int row   = static_cast<int>(it.get_group(0)) * WG_ROWS + sg_id;
        if (row >= N) return;

        const uint8_t* wrow = W + static_cast<size_t>(row) * row_bytes;
        float acc[MAX_M];
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

        for (int b = 0; b < n_blocks; ++b) {
            const uint32_t* hdr = reinterpret_cast<const uint32_t*>(wrow + static_cast<size_t>(b) * 136);
            uint32_t h0 = hdr[0], scales_l = hdr[1];
            float d = b70::f16_bits_to_f32(static_cast<uint16_t>(h0 & 0xFFFFu));
            uint32_t scales_h = h0 >> 16;
            const uint8_t* qs = reinterpret_cast<const uint8_t*>(hdr + 2);
            int k_base = b * 256;
            #pragma unroll
            for (int ib = 0; ib < 8; ++ib) {
                int ls = static_cast<int>(((scales_l >> (4 * ib)) & 0xFu) | (((scales_h >> (2 * ib)) & 3u) << 4));
                float dl = d * static_cast<float>(ls - 32);
                uint8_t v = qs[ib * 16 + lane];
                float w0 = b70::iq4nl_val(v & 0x0F), w1 = b70::iq4nl_val(v >> 4);
                int k0 = k_base + ib * 32 + lane;
                for (int m = 0; m < M; ++m) {
                    const float* xm = X + static_cast<size_t>(m) * K + k0;
                    acc[m] = b70::mac(acc[m], dl, w0 * xm[0] + w1 * xm[16]);
                }
            }
        }

        float bv = bias ? bias[row] : 0.0f;
        for (int m = 0; m < M; ++m) {
            float tot = sycl::reduce_over_group(sg, acc[m], sycl::plus<float>());
            if (lane == 0) {
                size_t idx = static_cast<size_t>(m) * N + row;
                if (add_to_y) Y[idx] += tot + bv;
                else          Y[idx]  = tot + bv;
            }
        }
    }
};

namespace {
struct Shape { int N, K; };
std::vector<uint32_t> kTypes = {b70::GGML_IQ3_S, b70::GGML_IQ3_XXS, b70::GGML_IQ2_S, b70::GGML_IQ4_XS, b70::GGML_IQ2_XS,
                                b70::GGML_IQ2_XXS, b70::GGML_Q2_0, b70::GGML_IQ1_M, b70::GGML_IQ1_S};

int checks = 0, failures = 0;
void check(bool ok, const std::string& what) {
    ++checks;
    if (!ok && ++failures <= 60) std::printf("FAIL %s\n", what.c_str());
}
const char* name(uint32_t t) { return b70::ggml_type_name(t); }
std::string label(uint32_t t, Shape s, int M) {
    return std::string(name(t)) + " N=" + std::to_string(s.N) + " K=" + std::to_string(s.K) + " M=" + std::to_string(M);
}

template <class F>
void parallel(size_t n, F f) {
    const size_t nt = std::clamp<size_t>(std::thread::hardware_concurrency(), 1, 32);
    std::vector<std::thread> ts;
    for (size_t t = 0; t < nt; ++t) ts.emplace_back([=] { for (size_t i = t; i < n; i += nt) f(i); });
    for (auto& t : ts) t.join();
}
uint64_t mix(uint64_t v) {   // splitmix64: nothing for the memory compression to find
    v += 0x9e3779b97f4a7c15ull;
    v = (v ^ (v >> 30)) * 0xbf58476d1ce4e5b9ull;
    v = (v ^ (v >> 27)) * 0x94d049bb133111ebull;
    return v ^ (v >> 31);
}
size_t bytes_of(uint32_t t, Shape s) { return size_t(s.N) * id::row_bytes(t, s.K); }

// The FP16 scale of a block: its first halfword, but IQ1_M has 4 bits of it on top of each of its four halfwords of scales.
void set_d(uint32_t t, uint8_t* block, uint16_t d) {
    if (t != b70::GGML_IQ1_M) {
        std::memcpy(block, &d, 2);
        return;
    }
    for (int i = 0; i < 4; ++i) block[49 + 2 * i] = uint8_t((block[49 + 2 * i] & 15) | (d >> (4 * i) & 15) << 4);
}

// visit_block for all types: f(column, weight) for the columns of a lane among the 256 from 256 b, in the order of the reference kernel.
template <uint32_t T, class F>
void visit(const uint8_t* row, int b, int lane, F f) {
    if constexpr (T == b70::GGML_Q2_0) {   // 4 blocks of 64 columns, 4 adjacent ones of each to a lane
        for (int k = b * 256 + lane * 4; k < (b + 1) * 256; k += 64)
            for (int j = 0; j < 4; ++j) {
                const uint8_t* block = row + k / 64 * 18;
                uint16_t d;
                std::memcpy(&d, block, 2);
                f(k + j, float((block[2 + lane] >> (2 * j) & 3) - 1) * id::half_float(d));
            }
    } else {
        id::visit_block<T>(row + size_t(b) * id::block_bytes(T), &id::host_lut(), b * 256, lane, f);
    }
}

// Random blocks. Their scale d is a random FP16 of either sign: 2^-14 .. 2^-7, or with edge anything finite, denormals and zeros included.
void fill_weights(uint32_t t, uint8_t* p, size_t bytes, uint64_t seed, bool edge) {
    const size_t bb = id::block_bytes(t);
    parallel(bytes / bb, [=](size_t i) {
        uint8_t* b = p + i * bb;
        for (size_t j = 0; j < bb; j += 8) {
            const uint64_t v = mix(seed + i * 256 + j);
            std::memcpy(b + j, &v, std::min<size_t>(8, bb - j));
        }
        uint32_t r = uint32_t(mix(seed ^ (i * 977 + 5)));
        uint16_t d;
        if (!edge) d = uint16_t((r & 0x83ffu) | ((1 + (r >> 16) % 8) << 10));
        else d = uint16_t(r % 7 == 0 ? r & 0x8000u : r % 7 < 3 ? r & 0x83ffu : (r & 0x83ffu) | ((r >> 16) % 31) << 10);
        set_d(t, b, d);
    });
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

// GemmKernel, one row and one x at a time: 16 chains, then lanes 8 apart, 4, 2, 1.
float scalar_model(uint32_t t, const uint8_t* row, const float* x, int K) {
    float acc[16] = {};
    auto run = [&]<uint32_t T>() {
        for (int lane = 0; lane < 16; ++lane)
            for (int b = 0; b < K / 256; ++b)
                visit<T>(row, b, lane, [&](int k, float w) { acc[lane] = std::fma(w, x[k], acc[lane]); });
    };
    iq::with_type(t, run);
    for (int n = 8; n; n /= 2)
        for (int i = 0; i < n; ++i) acc[i] += acc[i + n];
    return acc[0];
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
        sycl::free(p, q);
    }
    std::vector<T> host() const {
        std::vector<T> v(n);
        q.memcpy(v.data(), p, n * sizeof(T)).wait_and_throw();
        return v;
    }
};

void reference(sycl::queue& q, uint32_t t, const uint8_t* w, const float* x, float* y, int M, int N, int K) {
    if (t == b70::GGML_Q2_0) return id::q20_gemm(q, w, x, y, N, K, M, nullptr, false);
    const auto* lut = id::device_lut(q);
    iq::with_type(t, [&]<uint32_t T>() { id::gemm_typed<T>(q, w, x, y, N, K, M, nullptr, false, lut); });
}

// Rows of x as launch_gemm splits them in verify mode: 8 at a time, then one kernel of the 1 to 7 left.
void gemv_reference(sycl::queue& q, const uint8_t* w, const float* x, float* y, int M, int N, int K) {
    for (int m = 0; m < M; m += 8) {
        auto go = [&]<int MR>() {
            q.submit([&](sycl::handler& h) {
                sycl::local_accessor<float, 1> tab(16, h);
                h.parallel_for(sycl::nd_range<1>(size_t(N + 31) / 32 * 256, 256),
                               RefGemvIq4xsMrKernel<MR>{w, x + size_t(m) * K, y + size_t(m) * N, nullptr, N, K, K / 256,
                                                        id::row_bytes(b70::GGML_IQ4_XS, K), false, tab});
            });
        };
        const int rows = std::min(8, M - m);
        [&]<int... I>(std::integer_sequence<int, I...>) { ((rows == I + 1 ? go.template operator()<I + 1>() : void()), ...); }
        (std::make_integer_sequence<int, 8>{});
    }
}
// Rows of x as launch_gemm splits them in prefill, 8 at a time. A single row left over is not given to the M = 1 kernel here.
void prefill_reference(sycl::queue& q, const uint8_t* w, const float* x, float* y, int M, int N, int K) {
    constexpr size_t R = RefGemmIq4xs8Kernel::WG_ROWS;
    for (int m = 0; m < M; m += 8)
        q.parallel_for(sycl::nd_range<1>((size_t(N) + R - 1) / R * R * 16, R * 16),
                       RefGemmIq4xs8Kernel{w, x + size_t(m) * K, y + size_t(m) * N, nullptr, N, K, std::min(8, M - m), K / 256,
                                           id::row_bytes(b70::GGML_IQ4_XS, K), false});
}
// launch_gemm_typed<GGML_IQ4_XS, 8> on the CPU, one row and one x at a time, before it adds the missing bias.
float prefill_scalar_sum(const uint8_t* row, const float* x, int K) {
    float acc[16] = {};
    for (int b = 0; b < K / 256; ++b, row += 136, x += 256) {
        uint16_t d, high;
        uint32_t low;
        std::memcpy(&d, row, 2), std::memcpy(&high, row + 2, 2), std::memcpy(&low, row + 4, 4);
        for (int ib = 0; ib < 8; ++ib) {
            const float dl = b70::f16_bits_to_f32(d) * float(int((low >> (4 * ib) & 15) | (high >> (2 * ib) & 3) << 4) - 32);
            for (int lane = 0; lane < 16; ++lane) {
                const uint8_t v = row[8 + ib * 16 + lane];
                const float lo = b70::iq4nl_val(v & 15) * x[ib * 32 + lane], hi = b70::iq4nl_val(v >> 4) * x[ib * 32 + lane + 16];
                const float sum = lo + hi;
                acc[lane] = std::fma(dl, sum, acc[lane]);
            }
        }
    }
    for (int n = 8; n; n /= 2)
        for (int i = 0; i < n; ++i) acc[i] += acc[i + n];
    return acc[0];
}
// GemvIq4xsMrKernel on the CPU, one row and one x at a time.
float gemv_scalar_model(const uint8_t* row, const float* x, int K) {
    float acc[16] = {};
    for (int b = 0; b < K / 256; ++b, row += 136, x += 256)
        for (int lane = 0; lane < 16; ++lane) {
            uint16_t d, high;
            uint32_t low;
            std::memcpy(&d, row, 2), std::memcpy(&high, row + 2, 2), std::memcpy(&low, row + 4, 4);
            float res = 0;
            for (int ib = lane / 4; ib < 8; ib += 4) {
                const float dl = b70::f16_bits_to_f32(d) * float(int((low >> (4 * ib) & 15) | (high >> (2 * ib) & 3) << 4) - 32);
                float s = 0;
                for (int i = lane % 4 * 4; i < lane % 4 * 4 + 4; ++i) {
                    const uint8_t v = row[8 + ib * 16 + i];
                    const float lo = b70::iq4nl_val(v & 15) * x[ib * 32 + i], hi = b70::iq4nl_val(v >> 4) * x[ib * 32 + 16 + i];
                    const float sum = lo + hi;
                    s = s + sum;
                }
                const float p = dl * s;
                res = res + p;
            }
            acc[lane] = acc[lane] + res;
        }
    for (int n = 8; n; n /= 2)
        for (int i = 0; i < n; ++i) acc[i] += acc[i + n];
    return acc[0];
}

void test_perm(sycl::queue& q) {
    const Shape shapes[] = {{16, 256}, {48, 512}, {256, 6656}, {6656, 6656}, {19968, 6656}, {6656, 19968}, {4096, 6656}, {6656, 4096}};
    for (const uint32_t t : kTypes) {
        for (const Shape s : shapes) {
            std::vector<uint8_t> raw(bytes_of(t, s));
            fill_weights(t, raw.data(), raw.size(), 1 + s.N, false);
            auto cpu = raw;
            const std::string l = label(t, s, 0);
            check(iq::permute_matrix_cpu(t, cpu.data(), s.N, s.K), l + " permute cpu");
            check(cpu != raw, l + " permutation is not the identity");
            Dev<uint8_t> d(q, raw);
            check(iq::permute_matrix_gpu(q, t, d.p, s.N, s.K), l + " permute gpu");
            check(d.host() == cpu, l + " gpu == cpu");
            check(iq::unpermute_matrix_gpu(q, t, d.p, s.N, s.K), l + " unpermute gpu");
            check(d.host() == raw, l + " gpu roundtrip");
            check(iq::unpermute_matrix_cpu(t, cpu.data(), s.N, s.K) && cpu == raw, l + " cpu roundtrip");
        }
        check(!iq::permute_matrix_cpu(t, &q, 8, 256) && !iq::permute_matrix_cpu(t, &q, 16, 128), "bad shapes are refused");
    }
    if (std::count(kTypes.begin(), kTypes.end(), b70::GGML_IQ4_XS) == 0) {
        std::printf("perm: done\n");
        return;
    }
    const Shape head{202048, 6656};   // output.weight, in more than one pass of the scratch buffer
    std::vector<uint8_t> raw(bytes_of(b70::GGML_IQ4_XS, head));
    fill_weights(b70::GGML_IQ4_XS, raw.data(), raw.size(), 3, false);
    Dev<uint8_t> d(q, raw);
    check(iq::permute_matrix_gpu(q, b70::GGML_IQ4_XS, d.p, head.N, head.K), "head permute");
    auto cpu = raw;
    iq::permute_matrix_cpu(b70::GGML_IQ4_XS, cpu.data(), head.N, head.K);
    check(d.host() == cpu, "head gpu == cpu");
    check(iq::unpermute_matrix_gpu(q, b70::GGML_IQ4_XS, d.p, head.N, head.K) && d.host() == raw, "head roundtrip");
    std::printf("perm: done\n");
}

constexpr float kGuard = 12345.5f;
constexpr size_t kPad = 4096;

struct Case {
    uint32_t t;
    Shape s;
    std::vector<uint8_t> raw;
    Dev<uint8_t> w, perm;
    Case(sycl::queue& q, uint32_t t_, Shape s_, bool edge)
        : t(t_), s(s_), raw([&] {
              std::vector<uint8_t> v(bytes_of(t_, s_));
              fill_weights(t_, v.data(), v.size(), 77 + s_.K, edge);
              return v;
          }()), w(q, raw), perm(q, raw) {
        check(iq::permute_matrix_gpu(q, t, perm.p, s.N, s.K), "permute");
    }
};

template <class Launch>
std::vector<float> run(sycl::queue& q, size_t values, Launch launch) {
    Dev<float> y(q, values + 2 * kPad);
    q.fill(y.p, kGuard, y.n);
    launch(y.p + kPad);
    q.wait_and_throw();
    auto v = y.host();
    bool clean = true;
    for (size_t i = 0; i < kPad; ++i) clean &= v[i] == kGuard && v[v.size() - 1 - i] == kGuard;
    check(clean, "wrote outside y");
    return {v.begin() + kPad, v.end() - kPad};
}

// What launch_exact_fp32 without match_iq4xs_gemv must give. Of GemmKernel's -0.0f it makes +0.0f; IQ4_XS is compared as it is.
void exact_reference(sycl::queue& q, uint32_t t, const uint8_t* w, const float* x, float* y, int M, int N, int K) {
    if (t == b70::GGML_IQ4_XS) prefill_reference(q, w, x, y, M, N, K);
    else reference(q, t, w, x, y, M, N, K);
}
float expected(uint32_t t, float ref) { return t == b70::GGML_IQ4_XS ? ref : ref + 0.0f; }

// x[m] is the smallest denormal against the sign of row m, so every product of that row rounds to -0.0f and so does GemmKernel's sum.
void test_negative_zero(sycl::queue& q, const iq::MuseIquantLuts& luts, uint32_t t) {
    const Shape s{32, 512};
    std::vector<uint8_t> raw(bytes_of(t, s));
    fill_weights(t, raw.data(), raw.size(), 4321, false);
    for (size_t i = 0; i < raw.size(); i += id::block_bytes(t))   // |d| < 2^-15 and not 0
        set_d(t, &raw[i], uint16_t((mix(i) & 0x81ffu) | 1));
    if (t == b70::GGML_IQ4_XS)   // no scale of 0, for its products have the sign of d alone
        for (size_t i = 0; i < raw.size(); i += id::block_bytes(t))
            for (int j = 4; j < 8; ++j) raw[i + j] |= 0x11;
    if (t == b70::GGML_Q2_0)   // no weight of 0: code 1 becomes 3
        for (size_t i = 0; i < raw.size(); ++i)
            if (i % 18 >= 2) raw[i] |= uint8_t((raw[i] & ~(raw[i] >> 1) & 0x55) << 1);
    std::vector<uint8_t> tiled = raw;
    iq::permute_matrix_cpu(t, tiled.data(), s.N, s.K);
    const Dev<uint8_t> w(q, raw), p(q, tiled);
    size_t negative = 0, bad = 0;
    for (const int M : {1, 4, 8, 16, 32}) {
        std::vector<float> hx(size_t(M) * s.K);
        for (int m = 0; m < M; ++m)
            iq::with_type(t, [&]<uint32_t T>() {
                for (int lane = 0; lane < 16; ++lane)
                    for (int b = 0; b < s.K / 256; ++b)
                        visit<T>(raw.data() + size_t(m) * id::row_bytes(T, s.K), b, lane,
                                 [&](int k, float v) { hx[size_t(m) * s.K + k] = v > 0 ? -0x1p-149f : 0x1p-149f; });
            });
        const Dev<float> x(q, hx);
        const size_t n = size_t(M) * s.N;
        const auto ref = run(q, n, [&](float* y) { exact_reference(q, t, w.p, x.p, y, M, s.N, s.K); });
        const auto got = run(q, n, [&](float* y) { iq::launch_exact_fp32(q, luts, t, p.p, x.p, y, M, s.N, s.K); });
        if (t == b70::GGML_IQ4_XS)   // The reference adds its missing bias of 0.0f, so only the sum before that shows the -0.0f.
            for (int m = 0; m < M; ++m) {
                const float sum = prefill_scalar_sum(raw.data() + size_t(m) * id::row_bytes(t, s.K), hx.data() + size_t(m) * s.K, s.K);
                negative += sum == 0 && std::signbit(sum);
            }
        for (size_t i = 0; i < n; ++i) {
            const float r = expected(t, ref[i]);
            negative += ref[i] == 0 && std::signbit(ref[i]);
            bad += std::memcmp(&r, &got[i], 4) != 0;
        }
    }
    check(negative >= 61, std::string(name(t)) + ": the sums of the reference are -0.0f, " + std::to_string(negative));
    check(bad == 0, std::string(name(t)) + ": they are +0.0f in the exact kernel");
    std::printf("exact %-8s constructed -0.0f in the reference: %zu, not +0.0f here: %zu\n", name(t), negative, bad);
}

// Bits with their sign of zero; of a NaN only that it is one.
bool same(float a, float b) { return std::isnan(a) ? std::isnan(b) : std::memcmp(&a, &b, 4) == 0; }

void test_nonfinite_scale(sycl::queue& q, const iq::MuseIquantLuts& luts, uint32_t t) {
    // d = +Inf / -Inf with zero scale nibble must match the reference (Inf, NOT NaN from rearranged Inf * 0).
    const Shape s{16, 256};
    std::vector<uint8_t> raw(bytes_of(t, s), 0);
    for (int r = 0; r < s.N; ++r) {
        const uint16_t d = (r & 1) ? 0xfc00u : 0x7c00u;
        const size_t rb = id::row_bytes(t, s.K);
        for (size_t i = 0; i < rb; i += id::block_bytes(t)) {
            uint8_t* b = raw.data() + size_t(r) * rb + i;
            set_d(t, b, d);
            // ALL scale nibbles and ALL sign bits stay 0, and entry 0 of every grid has no 0 and values of one sign only, so every product
            // has the same sign: d = +-Inf with sn = 0 must yield +-Inf (never Inf * 0 = NaN, never -Inf + Inf = NaN).
            if (t == b70::GGML_IQ4_XS) std::memset(b + 8, 0x55, 128);   // non-zero codes, scale nibble 0 => ls=-32
            // Q2_0: all weights +d, but 0 * d in the last two rows, where both kernels must give NaN.
            if (t == b70::GGML_Q2_0) std::memset(b + 2, r < 14 ? 0xaa : 0x55, 16);
        }
    }
    std::vector<uint8_t> tiled = raw;
    iq::permute_matrix_cpu(t, tiled.data(), s.N, s.K);
    const Dev<uint8_t> w(q, raw), p(q, tiled);
    std::vector<float> hx(size_t(4) * s.K, 1.0f);
    const Dev<float> x(q, hx);
    const size_t n = size_t(4) * s.N;
    const auto ref = run(q, n, [&](float* y) { exact_reference(q, t, w.p, x.p, y, 4, s.N, s.K); });
    const auto got = run(q, n, [&](float* y) { iq::launch_exact_fp32(q, luts, t, p.p, x.p, y, 4, s.N, s.K); });
    size_t bad = 0, inf_ok = 0, nans = 0;
    for (size_t i = 0; i < n; ++i) {
        const float r = expected(t, ref[i]);
        if (std::isnan(r)) {
            ++nans;
            bad += !std::isnan(got[i]);
        } else {
            bad += std::memcmp(&r, &got[i], 4) != 0;
            inf_ok += std::isinf(r);
        }
    }
    const size_t want_nans = t == b70::GGML_Q2_0 ? 8 : 0;
    check(bad == 0 && nans == want_nans && inf_ok == n - want_nans, std::string(name(t)) + ": nonfinite scale d=+-Inf, sn=0 matches the reference");
    std::printf("exact %-8s nonfinite scale check: inf=%zu nan=%zu bad=%zu\n", name(t), inf_ok, nans, bad);
}

// IQ4_XS against its raw kernels: with gemv match_iq4xs_gemv = true and GemvIq4xsMrKernel, else false and launch_gemm_typed<GGML_IQ4_XS, 8>.
void test_iq4xs(sycl::queue& q, const iq::MuseIquantLuts& luts, bool gemv) {
    constexpr uint32_t T = b70::GGML_IQ4_XS;
    const char* const mode = gemv ? "gemv" : "prefill";
    bool table = true;
    for (int i = 0; i < 16; ++i) table &= b70::iq4nl_val(i) == float(id::kvalues_iq4nl[i]);
    check(table, "iq4nl_val is kvalues_iq4nl");

    size_t values = 0, diffs = 0, model = 0, model_diffs = 0, denormals = 0, infs = 0, nans = 0, zeros = 0, minus_zeros = 0, other_differs = 0;
    auto compare = [&](const std::vector<uint8_t>& raw, Shape s, const std::vector<float>& hx, int M, const std::string& what) {
        const Dev<uint8_t> w(q, raw), perm(q, raw);
        check(iq::permute_matrix_gpu(q, T, perm.p, s.N, s.K), "permute");
        const Dev<float> x(q, hx);
        const size_t n = size_t(M) * s.N;
        const auto ref = run(q, n, [&](float* y) { (gemv ? gemv_reference : prefill_reference)(q, w.p, x.p, y, M, s.N, s.K); });
        const auto got = run(q, n, [&](float* y) { check(iq::launch_exact_fp32(q, luts, T, perm.p, x.p, y, M, s.N, s.K, gemv), "iq4xs launch"); });
        const auto other = run(q, n, [&](float* y) { check(iq::launch_exact_fp32(q, luts, T, perm.p, x.p, y, M, s.N, s.K, !gemv), "iq4xs launch"); });
        size_t bad = 0;
        for (size_t i = 0; i < n; ++i) {
            bad += !same(ref[i], got[i]);
            other_differs += !same(ref[i], other[i]);
            denormals += std::fpclassify(ref[i]) == FP_SUBNORMAL, infs += std::isinf(ref[i]), nans += std::isnan(ref[i]);
            zeros += ref[i] == 0, minus_zeros += ref[i] == 0 && std::signbit(ref[i]);
        }
        std::vector<int> wrong(8 * M);
        int* const pw = wrong.data();
        parallel(wrong.size(), [&, pw](size_t j) {
            const int m = int(j / 8), r = int((j % 8) * (s.N - 1) / 7);
            const uint8_t* const row = raw.data() + size_t(r) * id::row_bytes(T, s.K);
            const float* const xm = hx.data() + size_t(m) * s.K;
            pw[j] = !same(gemv ? gemv_scalar_model(row, xm, s.K) : prefill_scalar_sum(row, xm, s.K) + 0.0f, got[size_t(m) * s.N + r]);
        });
        const size_t mb = std::count(wrong.begin(), wrong.end(), 1);
        check(bad == 0 && mb == 0, label(T, s, M) + " " + mode + " " + what + ": " + std::to_string(bad) + " values differ, scalar model " + std::to_string(mb));
        values += n, diffs += bad, model += wrong.size(), model_diffs += mb;
        return std::pair(got, other);
    };

    const Shape one{16, 256};
    {   // Weights of 1, x = 1, 2^-24 and -1: 2^-24 if the 1 meets the -1 before the 2^-24, else 0.
        // Columns 0, 4, 5 are lanes 0, 1, 1 of GemvIq4xsMrKernel (2^-24) and 0, 4, 5 of launch_gemm_typed (0).
        // Columns 0, 1, 2 are lanes 0, 1, 2 of launch_gemm_typed (2^-24) and all lane 0 of GemvIq4xsMrKernel (0).
        // GemmKernel has all of these columns in lane 0 (0).
        std::vector<uint8_t> raw(bytes_of(T, one), 0x88);   // code 8 is 1
        for (size_t i = 0; i < raw.size(); i += 136) {
            const uint32_t head[2] = {0xaaaa3c00u, 0x11111111u};   // d = 1, all ls = 33
            std::memcpy(&raw[i], head, 8);
        }
        const std::array<int, 3> cols = gemv ? std::array{0, 4, 5} : std::array{0, 1, 2};
        for (const int M : {1, 2, 4, 8, 16}) {
            std::vector<float> hx(size_t(M) * one.K);
            for (int m = 0; m < M; ++m)
                for (int i = 0; i < 3; ++i) hx[size_t(m) * one.K + cols[i]] = std::array{1.0f, 0x1p-24f, -1.0f}[i];
            const auto [got, other] = compare(raw, one, hx, M, "1, 2^-24, -1");
            check(std::all_of(got.begin(), got.end(), [](float v) { return v == 0x1p-24f; }), std::string(mode) + " 1, 2^-24, -1: 2^-24");
            check(std::all_of(other.begin(), other.end(), [](float v) { return v == 0.0f; }), std::string(mode) + " 1, 2^-24, -1: 0 in the other mode");
            const Dev<float> x(q, hx);
            const Dev<uint8_t> w(q, raw);
            const auto gemm = run(q, got.size(), [&](float* y) { reference(q, T, w.p, x.p, y, M, one.N, one.K); });
            check(std::all_of(gemm.begin(), gemm.end(), [](float v) { return v == 0.0f; }), "1, 2^-24, -1: 0 of GemmKernel");
            if (M == 2) std::printf("exact IQ4_XS   %s M=2, x[%d, %d, %d] = 1, 2^-24, -1: %a, other mode %a, GemmKernel %a\n", mode, cols[0], cols[1],
                                    cols[2], got[0], other[0], gemm[0]);
        }
    }
    {   // Every product rounds to -0.0f, or is one: x is the smallest denormal, or 0, against the sign of the weights of row m.
        const Shape s{32, 512};
        std::vector<uint8_t> raw(bytes_of(T, s));
        fill_weights(T, raw.data(), raw.size(), 4321, false);
        for (size_t i = 0; i < raw.size(); i += 136) {
            set_d(T, &raw[i], uint16_t((mix(i) & 0x81ffu) | 1));
            for (int j = 4; j < 8; ++j) raw[i + j] |= 0x11;
        }
        for (const float tiny : {0x1p-149f, 0.0f})
            for (const int M : {1, 2, 4, 8, 16, 32}) {
                std::vector<float> hx(size_t(M) * s.K);
                for (int m = 0; m < M; ++m)
                    for (int lane = 0; lane < 16; ++lane)
                        for (int b = 0; b < s.K / 256; ++b)
                            visit<T>(raw.data() + size_t(m) * id::row_bytes(T, s.K), b, lane,
                                     [&](int k, float v) { hx[size_t(m) * s.K + k] = v > 0 ? -tiny : tiny; });
                compare(raw, s, hx, M, "signed zeros");
            }
    }
    {   // Non-finite, huge, denormal and zero d and x. Rows of x below 8 hold one special value among ones, so that Inf stays Inf.
        const uint16_t ds[] = {0x7c00, 0xfc00, 0x7e00, 0x0000, 0x8000, 0x0001, 0x8001, 0x03ff, 0x7bff, 0xfbff, 0x3c00, 0xbc01, 0x0400};
        const float inf = std::numeric_limits<float>::infinity(), big = std::numeric_limits<float>::max();
        const float xs[] = {inf, -inf, std::nanf(""), 0.0f, -0.0f, 0x1p-149f, -0x1p-149f, 0x1.fffffcp-127f, big, -big, 0x1p120f, 1.0f, -0x1p-126f};
        const Shape s{208, 256};
        std::vector<uint8_t> raw(bytes_of(T, s));
        fill_weights(T, raw.data(), raw.size(), 99, false);
        for (int r = 0; r < s.N; ++r) {
            set_d(T, &raw[size_t(r) * 136], ds[r % 13]);
            if (r % 2) std::memset(&raw[size_t(r) * 136 + 8], 0x88, 128), std::memset(&raw[size_t(r) * 136 + 2], 0xff, 6);   // all weights 31 d
        }
        for (const int M : {1, 2, 4, 8, 16, 33}) {
            std::vector<float> hx(size_t(M) * s.K, 1.0f);
            for (int m = 0; m < M; ++m) {
                if (m < 8) hx[size_t(m) * s.K + 37 * m % 256] = xs[m * 5 % 13];
                else for (int k = 0; k < s.K; ++k) hx[size_t(m) * s.K + k] = m % 2 ? xs[mix(m * 1000 + k) % 13] : xs[3 + mix(m * 1000 + k) % 10];
            }
            compare(raw, s, hx, M, "special values");
        }
    }
    for (const Shape s : {one, Shape{48, 1024}, {6656, 6656}, {19968, 6656}, {6656, 19968}, {4096, 6656}})
        for (const bool edge : {false, true}) {
            std::vector<uint8_t> raw(bytes_of(T, s));
            fill_weights(T, raw.data(), raw.size(), 77 + s.K, edge);
            for (const int M : {1, 2, 3, 4, 5, 6, 7, 8, 9, 16, 17, 33}) compare(raw, s, make_x(M, s.K, 9 + M, edge), M, edge ? "edge" : "random");
        }
    std::printf("exact IQ4_XS   %s values=%zu diffs=%zu (reference: %zu denormal, %zu Inf, %zu NaN, %zu zero, %zu of them -0.0f) scalar_model=%zu "
                "diffs=%zu; %zu differ in the other mode\n", mode, values, diffs, denormals, infs, nans, zeros, minus_zeros, model, model_diffs, other_differs);
    check(denormals > 1000 && infs > 100 && nans > 100 && zeros > 1000 && other_differs > 1000, std::string(mode) + ": special outputs were exercised");
}

void test_iq4xs_fast_row(sycl::queue& q, const iq::MuseIquantLuts& luts);
void test_exact(sycl::queue& q, const iq::MuseIquantLuts& luts) {
    const Shape shapes[] = {{16, 256}, {48, 1024}, {6656, 6656}, {19968, 6656}, {6656, 19968}, {4096, 6656}};
    for (const uint32_t t : kTypes) {
        size_t values = 0, diffs = 0, denormals = 0, nans = 0, model = 0, model_diffs = 0;
        for (const Shape s : shapes)
            for (const bool edge : {false, true}) {
                Case c(q, t, s, edge);
                const bool small_s = s.N <= 48;
                const std::vector<int> ms = small_s ? std::vector<int>{1, 2, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 31, 32, 33, 64, 512}
                                                    : std::vector<int>{1, 2, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64};
                for (const int M : ms) {
                    const auto hx = make_x(M, s.K, 9 + M, edge);
                    const Dev<float> x(q, hx);
                    const size_t n = size_t(M) * s.N;
                    const auto ref = run(q, n, [&](float* y) { exact_reference(q, t, c.w.p, x.p, y, M, s.N, s.K); });
                    const auto got = run(q, n, [&](float* y) {
                        check(iq::launch_exact_fp32(q, luts, t, c.perm.p, x.p, y, M, s.N, s.K), "exact launch");
                    });
                    size_t bad = 0;
                    for (size_t i = 0; i < n; ++i) {
                        const float r = expected(t, ref[i]);
                        bad += std::memcmp(&r, &got[i], 4) != 0;
                        denormals += std::fpclassify(ref[i]) == FP_SUBNORMAL;
                        nans += std::isnan(ref[i]);
                    }
                    check(bad == 0, label(t, s, M) + (edge ? " edge" : "") + " exact: " + std::to_string(bad) + " values differ");
                    diffs += bad;
                    values += n;
                    // The scalar model on a few rows: it does not share the GPU's idea of anything.
                    std::vector<int> wrong(8 * M);
                    int* const pw = wrong.data();
                    parallel(size_t(8) * M, [&, pw](size_t j) {
                        const int m = int(j / 8), r = int((j % 8) * (s.N - 1) / 7);
                        const uint8_t* const row = c.raw.data() + size_t(r) * id::row_bytes(t, s.K);
                        const float* const xm = hx.data() + size_t(m) * s.K;
                        const float v = (t == b70::GGML_IQ4_XS ? prefill_scalar_sum(row, xm, s.K) : scalar_model(t, row, xm, s.K)) + 0.0f;
                        pw[j] = std::memcmp(&v, &got[size_t(m) * s.N + r], 4) != 0;
                    });
                    const size_t mb = std::count(wrong.begin(), wrong.end(), 1);
                    check(mb == 0, label(t, s, M) + (edge ? " edge" : "") + " scalar model: " + std::to_string(mb) + " values differ");
                    model += wrong.size();
                    model_diffs += mb;
                }
            }
        std::printf("exact %-8s values=%zu diffs=%zu (reference: %zu denormal, %zu NaN) scalar_model=%zu diffs=%zu\n", name(t), values, diffs,
                    denormals, nans, model, model_diffs);
        check(denormals > 1000, std::string(name(t)) + ": denormal outputs were exercised");
        test_negative_zero(q, luts, t);
        test_nonfinite_scale(q, luts, t);
        if (t == b70::GGML_IQ4_XS) for (const bool gemv : {false, true}) test_iq4xs(q, luts, gemv);
        if (t == b70::GGML_IQ4_XS) test_iq4xs_fast_row(q, luts);
        std::fflush(stdout);
    }
}

// launch_fast_dpas gives one row to ExactKernel, for IQ4_XS too: the bits of GemmKernel + 0.0f, not those of launch_exact_fp32.
void test_iq4xs_fast_row(sycl::queue& q, const iq::MuseIquantLuts& luts) {
    constexpr uint32_t T = b70::GGML_IQ4_XS;
    size_t bad = 0, values = 0;
    for (const Shape s : {Shape{16, 256}, {48, 1024}, {6656, 6656}, {4096, 6656}})
        for (const bool edge : {false, true}) {
            const Case c(q, T, s, edge);
            const Dev<float> x(q, make_x(1, s.K, 10, edge));
            const auto ref = run(q, size_t(s.N), [&](float* y) { reference(q, T, c.w.p, x.p, y, 1, s.N, s.K); });
            const auto got = run(q, size_t(s.N), [&](float* y) { check(iq::launch_fast_dpas(q, luts, T, c.perm.p, x.p, y, 1, s.N, s.K), "fast launch"); });
            for (size_t i = 0; i < got.size(); ++i) bad += !same(ref[i] + 0.0f, got[i]);
            values += got.size();
        }
    check(bad == 0, "IQ4_XS launch_fast_dpas M=1 is GemmKernel: " + std::to_string(bad) + " values differ");
    std::printf("exact IQ4_XS   launch_fast_dpas M=1 against GemmKernel: values=%zu diffs=%zu\n", values, bad);
}

// The kernels of launch_fast_dpas, and those it could use instead, by rows of x per tile and teams. 64 rows are a probe of test builds.
struct Tile { int mt, teams; };
#ifdef B70_TEST_MT64
constexpr Tile kTiles[] = {{8, 1}, {16, 1}, {16, 2}, {32, 1}, {32, 2}, {64, 1}, {64, 2}};
#else
constexpr Tile kTiles[] = {{8, 1}, {16, 1}, {16, 2}, {32, 1}, {32, 2}};
#endif
void launch_tile(sycl::queue& q, const iq::MuseIquantLuts& luts, Tile tile, uint32_t t, const uint8_t* w, const float* x, float* y, int M, int N, int K) {
    const iq::dev::Geometry a{static_cast<const uint32_t*>(static_cast<const void*>(w)), luts.grid(t), x, y, M, N, K};
    iq::with_type(t, [&]<uint32_t T>() {
        switch (tile.mt * 10 + tile.teams) {
            case 81:  return iq::submit<iq::dev::DpasKernel<T, 8, 1>, 8>(q, a);
            case 161: return iq::submit<iq::dev::DpasKernel<T, 16, 1>, 16>(q, a);
            case 162: return iq::submit<iq::dev::DpasKernel<T, 16, 2>, 16>(q, a);
            case 321: return iq::submit<iq::dev::DpasKernel<T, 32, 1>, 32>(q, a);
            case 322: return iq::submit<iq::dev::DpasKernel<T, 32, 2>, 32>(q, a);
#ifdef B70_TEST_MT64
            case 641: return iq::submit<iq::dev::DpasKernel64<T, 1>, 64>(q, a);
            case 642: return iq::submit<iq::dev::DpasKernel64<T, 2>, 64>(q, a);
#endif
            default: throw std::runtime_error("no such tile");
        }
    });
}
struct Rollback {   // B70_MUSE_IQ_DPAS_MT16=1
    Rollback() { setenv("B70_MUSE_IQ_DPAS_MT16", "1", 1); }
    ~Rollback() { unsetenv("B70_MUSE_IQ_DPAS_MT16"); }
};

void test_dpas(sycl::queue& q, const iq::MuseIquantLuts& luts) {
    const Shape shapes[] = {{16, 256}, {48, 1024}, {6656, 6656}, {19968, 6656}, {6656, 19968}, {4096, 6656}};
    for (const uint32_t t : kTypes)
        for (const Shape s : shapes) {
            Case c(q, t, s, false);
            constexpr int kRows = 32;
            std::vector<float> wf(size_t(kRows) * s.K);
            auto row_of = [&](int r) { return int(int64_t(r) * (s.N - 1) / (kRows - 1)); };
            for (int r = 0; r < kRows; ++r)
                iq::with_type(t, [&]<uint32_t T>() {
                    for (int lane = 0; lane < 16; ++lane)
                        for (int b = 0; b < s.K / 256; ++b)
                            visit<T>(c.raw.data() + size_t(row_of(r)) * id::row_bytes(T, s.K), b, lane,
                                     [&](int k, float w) { wf[size_t(r) * s.K + k] = w; });
                });
            double worst_fp64 = 0, worst_all = 0, worst_max = 0, exact_rel = 0;
            size_t tiles_differ = 0;
            const bool small_s = s.N <= 48;
            const std::vector<int> ms = small_s ? std::vector<int>{1, 2, 5, 7, 8, 9, 15, 16, 17, 24, 25, 31, 32, 33, 63, 64, 188, 512}
                                                : std::vector<int>{1, 2, 5, 8, 9, 16, 17, 25, 31, 33, 63, 188};
            for (const int M : ms) {
                const auto hx = make_x(M, s.K, 5 + M, false);
                const Dev<float> x(q, hx);
                const size_t n = size_t(M) * s.N;
                const auto got = run(q, n, [&](float* y) {
                    check(iq::launch_fast_dpas(q, luts, t, c.perm.p, x.p, y, M, s.N, s.K), "dpas launch");
                });
                const auto ex = run(q, n, [&](float* y) { iq::launch_exact_fp32(q, luts, t, c.perm.p, x.p, y, M, s.N, s.K); });
                // The bits do not depend on the tile, nor on B70_MUSE_IQ_DPAS_MT16. Those of 64 rows round a sum more.
                if (M > 1) {
                    for (const Tile k : kTiles) {
                        const auto v = run(q, n, [&](float* y) { launch_tile(q, luts, k, t, c.perm.p, x.p, y, M, s.N, s.K); });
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
                    check(!iq::wide_dpas(M), "B70_MUSE_IQ_DPAS_MT16");
                    const auto v = run(q, n, [&](float* y) { check(iq::launch_fast_dpas(q, luts, t, c.perm.p, x.p, y, M, s.N, s.K), "rollback launch"); });
                    size_t d = 0;
                    for (size_t i = 0; i < n; ++i) d += !same(got[i], v[i]);
                    check(d == 0, label(t, s, M) + " rollback: " + std::to_string(d) + " values differ");
                    tiles_differ += d;
                }
                check(iq::wide_dpas(M) == (M >= 25), "wide_dpas");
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
                worst_max = std::max(worst_max, mx / std::sqrt(r2 / ref.size()));
                exact_rel = std::max(exact_rel, std::sqrt(x2 / r2));
            }
            std::printf("dpas %-8s N=%-5d K=%-5d vs FP64: relL2 <= %.3g, all_vs_exact <= %.3g, max_abs/rms <= %.3g (exact vs FP64: <= %.3g); tiles differ: %zu\n",
                        name(t), s.N, s.K, worst_fp64, worst_all, worst_max, exact_rel, tiles_differ);
            std::fflush(stdout);
        }
}

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return (v[(v.size() - 1) / 2] + v[v.size() / 2]) / 2;
}

// launch_fast_dpas as it is, with B70_MUSE_IQ_DPAS_MT16=1, and the other tiles.
void bench_tiles(sycl::queue& q, const iq::MuseIquantLuts& luts, bool quick) {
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
            for (int c = 0; c < copies; ++c) check(iq::permute_matrix_gpu(q, t, p.p + mb * c, s.N, s.K), "bench permute");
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
                                if (!iq::launch_fast_dpas(q, luts, t, w, x.p, y.p, M, s.N, s.K))
                                    throw std::runtime_error("bench: launch_fast_dpas refused");
                            } else {
                                launch_tile(q, luts, arms[arm - 2], t, w, x.p, y.p, M, s.N, s.K);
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
// quick: no GemmKernel, and fewer shapes
void bench(sycl::queue& q, const iq::MuseIquantLuts& luts, bool quick) {
    using clk = std::chrono::steady_clock;
    const Shape shapes[] = {{6656, 6656}, {19968, 6656}, {6656, 19968}, {4096, 6656}};
    std::printf("bench: GB/s of weights, each counted once per launch; launch gaps included. median of ABBA x3\n");
    std::printf("%-8s %-12s %4s %5s | %8s %8s %8s | %7s %7s\n", "type", "N x K", "M", "", "Gemm", "exact", "dpas", "exact/", "dpas/");
    for (const uint32_t t : kTypes)
        for (const Shape s : shapes) {
            if (quick && (s.N == 4096 || s.K > 6656)) continue;
            const size_t mb = bytes_of(t, s);
            const int copies = int((size_t(256) << 20) / mb) + 1;
            std::vector<uint8_t> raw(mb * copies);
            fill_weights(t, raw.data(), raw.size(), 1234, false);
            const Dev<uint8_t> w(q, raw), p(q, raw);
            for (int c = 0; c < copies; ++c) check(iq::permute_matrix_gpu(q, t, p.p + mb * c, s.N, s.K), "bench permute");
            for (const int M : {1, 2, 4, 8, 16, 32, 188, 512}) {
                if (quick && (M == 2 || M == 4 || M == 512)) continue;
                const Dev<float> x(q, make_x(M, s.K, 21, false)), y(q, size_t(M) * s.N);
                for (const bool cold : {true, false}) {
                    if (!cold && (M > 188 || (quick && s.N > 6656))) continue;
                    // GemmKernel is slow: a part of the sweep will do from 32 rows on, still more than L2 holds.
                    const int nref = M >= 32 ? std::max(2, int((size_t(64) << 20) / mb) + 1) : copies;
                    auto sweep = [&](int arm) {
                        const int n = arm == 0 ? std::min(nref, copies) : copies;
                        const auto t0 = clk::now();
                        for (int c = 0; c < n; ++c) {
                            const size_t off = cold ? mb * c : 0;
                            if (arm == 0) reference(q, t, w.p + off, x.p, y.p, M, s.N, s.K);
                            else if (arm == 1) {
                                if (!iq::launch_exact_fp32(q, luts, t, p.p + off, x.p, y.p, M, s.N, s.K))
                                    throw std::runtime_error("bench: launch_exact_fp32 refused");
                            } else {
                                if (!iq::launch_fast_dpas(q, luts, t, p.p + off, x.p, y.p, M, s.N, s.K))
                                    throw std::runtime_error("bench: launch_fast_dpas refused");
                            }
                        }
                        q.wait_and_throw();
                        return double(mb) * n / std::chrono::duration<double>(clk::now() - t0).count() * 1e-9;
                    };
                    std::vector<double> r[3];
                    if (!cold) for (int arm = quick; arm < 3; ++arm) sweep(arm);
                    for (int i = 0; i < 3; ++i)
                        for (const int arm : {0, 1, 2, 2, 1, 0}) if (arm || !quick) r[arm].push_back(sweep(arm));
                    const double g = quick ? 0.0 : median(r[0]), e = median(r[1]), d = median(r[2]);
                    if (quick || g <= 0.0) {
                        std::printf("%-8s %5dx%-6d %4d %5s | %8s %8.1f %8.1f | %7s %7s\n", name(t), s.N, s.K, M, cold ? "cold" : "warm", "skip", e, d,
                                    "n/a", "n/a");
                    } else {
                        std::printf("%-8s %5dx%-6d %4d %5s | %8.2f %8.1f %8.1f | %6.1fx %6.1fx\n", name(t), s.N, s.K, M, cold ? "cold" : "warm", g, e, d,
                                    e / g, d / g);
                    }
                    std::fflush(stdout);
                }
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
        else if (a == "--type" && i + 1 < argc) {   // 0 to 8: one of kTypes
            const int idx = std::atoi(argv[++i]);
            if (idx < 0 || size_t(idx) >= kTypes.size())
                return std::fprintf(stderr, "invalid --type %d (expected 0..%zu)\n", idx, kTypes.size() - 1), 2;
            kTypes = {kTypes[size_t(idx)]};
        }
        else return std::fprintf(stderr, "usage: %s [--only perm|exact|dpas|bench|tiles] [--type 0..8] [--quick]\n", argv[0]), 2;
    }
    try {
        sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order{});
        sycl::queue ooo_q(q.get_context(), q.get_device());
        std::printf("%s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
        struct LutGuard {
            sycl::queue& q;
            iq::MuseIquantLuts luts;
            ~LutGuard() { iq::free_luts(q, luts); }
        } lg{q, {}};
        auto& luts = lg.luts;
        check(!iq::launch_exact_fp32(q, luts, b70::GGML_IQ3_S, &luts, nullptr, nullptr, 1, 16, 256), "no launch before init_luts");
        check(iq::init_luts(q, luts), "init_luts");
        check(iq::init_luts(q, luts), "repeated init_luts is idempotent");
        iq::free_luts(q, luts);
        iq::free_luts(q, luts);
        check(iq::init_luts(q, luts), "re-init after double free_luts");
        {
            const uint32_t* const p = luts.base;
            iq::MuseIquantLuts other;
            other = std::move(luts);
            check(other.base == p && other.bound && !luts.base && !luts.bound, "moving into an empty handle hands the grids over");
            check(iq::init_luts(q, luts), "init_luts after a move");
            const uint32_t* const p2 = luts.base;
            luts = std::move(other);
            check(luts.base == p2 && luts.bound && other.base == p && other.bound, "moving into a handle with grids changes neither");
            iq::free_luts(q, other);
            check(!other.base && luts.base == p2, "free_luts frees one of the two");
        }
        {
            const Dev<float> f(q, 4096);
            const Dev<uint32_t> w(q, 4096);
            auto refused = [&](uint32_t t, const float* x, int M, int N, int K) {
                return !iq::launch_exact_fp32(q, luts, t, w.p, x, f.p + 2048, M, N, K) &&
                       !iq::launch_fast_dpas(q, luts, t, w.p, x, f.p + 2048, M, N, K);
            };
            check(refused(b70::GGML_IQ3_S, f.p + 1, 1, 16, 256), "x off a 64-byte boundary is refused");
            for (const uint32_t t : kTypes)
                for (const int M : {1, 2})
                    check(!iq::launch_exact_fp32(q, luts, t, w.p, f.p, f.p + 2049, M, 16, 256) &&
                          !iq::launch_exact_fp32(q, luts, t, w.p, f.p, f.p + 2049, M, 16, 256, true) &&
                          !iq::launch_fast_dpas(q, luts, t, w.p, f.p, f.p + 2049, M, 16, 256), "y off a 16-byte boundary is refused");
            check(refused(b70::GGML_Q4_K, f.p, 1, 16, 256) && refused(b70::GGML_IQ3_S, f.p, 0, 16, 256) &&
                  refused(b70::GGML_IQ3_S, f.p, 1, 8, 256) && refused(b70::GGML_IQ3_S, f.p, 1, 16, 128), "bad types and shapes are refused");
            auto* w2 = reinterpret_cast<uint8_t*>(w.p) + 2;
            check(!iq::permute_matrix_gpu(q, b70::GGML_IQ3_S, w2, 16, 256), "2-byte aligned permute_matrix_gpu refused");
            check(!iq::permute_matrix_gpu(ooo_q, b70::GGML_IQ3_S, w.p, 16, 256), "out-of-order permute_matrix_gpu refused");
            check(!iq::launch_exact_fp32(ooo_q, luts, b70::GGML_IQ3_S, w.p, f.p, f.p + 2048, 1, 16, 256), "out-of-order exact refused");
            check(!iq::launch_fast_dpas(ooo_q, luts, b70::GGML_IQ3_S, w.p, f.p, f.p + 2048, 8, 16, 256), "out-of-order dpas refused");
        }
        auto on = [&](const char* s) { return only.empty() || only == s; };
        if (on("perm")) test_perm(q);
        if (on("exact")) test_exact(q, luts);
        if (on("dpas")) test_dpas(q, luts);
        if (on("bench")) bench(q, luts, quick);
        if (on("tiles")) bench_tiles(q, luts, quick);
    } catch (const std::exception& e) {
        std::printf("EXCEPTION %s\n", e.what());
        ++failures;
    }
    std::printf("checks=%d failures=%d %s\n", checks, failures, failures ? "FAIL" : "PASS");
    return failures != 0;
}
#endif
