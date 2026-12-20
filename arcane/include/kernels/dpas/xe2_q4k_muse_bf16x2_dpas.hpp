#pragma once
// Muse Glimmer UniformQ4K verification: raw 144-byte Q4_K rows, exact integer
// BF16 weights, and two BF16 activation planes (hi + residual). No weight
// repacking. The caller has already proved q4k_uniform::uniform for every block.
namespace b70::q4k_muse_bf16x2 {

// Card-5 crossover against the uniform verification kernels. The activation
// tile has eight rows, including any zero padding.
inline constexpr bool valid_k(int k) { return k >= 256 && k % 256 == 0; }

inline constexpr bool use_project(int m, int n, int k) {
    return valid_k(k) && m <= 8 && ((m >= 6 && n >= 19968) || (m == 8 && n >= 9984));
}

inline constexpr bool use_gate_up(int m, int n, int k) {
    return valid_k(k) && m >= 6 && m <= 8 && n >= 19968;
}

inline constexpr bool use_project4(int m, int total_n, int k) {
    return valid_k(k) && m == 8 && total_n >= 8704;
}

} // namespace b70::q4k_muse_bf16x2

#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)
#include <cstdint>
#include <stdexcept>
#include "device.hpp"
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

namespace b70::q4k_muse_bf16x2 {
using bf16 = sycl::ext::oneapi::bfloat16;

inline uint16_t int_bf16(int v) {
    return uint16_t(sycl::bit_cast<uint32_t>(float(v)) >> 16);
}

struct SplitActivation {
    const float* X;
    bf16* P;
    float* SX;
    int M, K;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }
    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int lane = int(sg.get_local_linear_id());
        const int tile = int(it.get_group(0));
        const int B = K / 256, m = tile / B, b = tile - m * B;
        const size_t plane = size_t(8) * K;
        float sum = 0.0f;
        #pragma unroll
        for (int e = 0; e < 16; ++e) {
            const int k = b * 256 + e * 16 + lane;
            const size_t i = size_t(m) * K + k;
            float x = 0.0f;
            bf16 hi = sycl::bit_cast<bf16>(uint16_t(0));
            bf16 lo = hi;
            if (m < M) {
                x = X[i];
                hi = bf16(x);
                lo = bf16(x - float(hi));
            }
            P[i] = hi;
            P[plane + i] = lo;
            sum += x;
        }
        const float total_x = sycl::reduce_over_group(sg, sum, sycl::plus<float>());
        if (!lane) SX[b * 8 + m] = total_x;
    }
};

inline void split(sycl::queue& q, const float* x, bf16* p, float* sx, int m, int k) {
    if (!x || !p || !sx || m < 4 || m > 8 || !valid_k(k))
        throw std::invalid_argument("Muse BF16x2: invalid activation, scratch or shape");
    const int tiles = 8 * (k / 256);
    prof_emit(q.parallel_for(sycl::nd_range<1>(size_t(tiles) * 16, 16),
                             SplitActivation{x, p, sx, m, k}));
}

namespace detail {
inline void check_output(const uint8_t* w, const float* y, int n) {
    // The 144-byte blocks and their payloads preserve uint4 alignment.
    if (!w || uintptr_t(w) % alignof(sycl::uint4) || !y || n < 1)
        throw std::invalid_argument("Muse BF16x2: invalid weights, output or width");
}

namespace jm = sycl::ext::oneapi::experimental::matrix;
using MatA = jm::joint_matrix<sycl::sub_group, bf16, jm::use::a, 8, 16, jm::layout::row_major>;
using MatB = jm::joint_matrix<sycl::sub_group, bf16, jm::use::b, 16, 16, jm::layout::ext_intel_packed>;
using MatC = jm::joint_matrix<sycl::sub_group, float, jm::use::accumulator, 8, 16>;

inline auto global(const bf16* p) {
    return sycl::address_space_cast<sycl::access::address_space::global_space,
                                    sycl::access::decorated::no>(p);
}

// One subgroup computes rows [n0,n0+16). P contains two 8xK BF16 planes.
// B holds exact integer nibbles. Apply the shared minimum separately using
// the original FP32 activation sums in SX.
template<int WG>
inline void project_tile(const uint8_t* W, const bf16* P, const float* SX, float* slm, float* Y,
                         int N, int K, int M, int n0, int lane, sycl::sub_group sg) {
    const size_t blocks = size_t(K / 256), plane = size_t(8) * K;
    const int row = n0 + lane < N ? n0 + lane : N - 1;
    const uint32_t* wrow = reinterpret_cast<const uint32_t*>(W) + size_t(row) * blocks * 36;
    MatC total, acc;
    jm::joint_matrix_fill(sg, total, 0.0f);
    for (size_t b = 0; b < blocks; ++b) {
        const uint32_t* blk = wrow + b * 36;
        const float d = f16_bits_to_f32(uint16_t(blk[0]));
        const float dmin = f16_bits_to_f32(uint16_t(blk[0] >> 16));
        const int min = int(blk[2] & 63u);
        jm::joint_matrix_fill(sg, acc, 0.0f);
        for (int grp = 0; grp < 4; ++grp) {
            for (int sub = 0; sub < 2; ++sub) {
                const int sh = sub * 4;
                for (int step = 0; step < 2; ++step) {
                    const sycl::uint4 qv = reinterpret_cast<const sycl::uint4*>(
                        blk + 4 + grp * 8 + step * 4)[0];
                    const uint32_t u[4] = {qv.x(), qv.y(), qv.z(), qv.w()};
                    bf16 bv[16];
                    #pragma unroll
                    for (int e = 0; e < 16; ++e) {
                        const int qv4 = int((u[e >> 2] >> ((e & 3) * 8 + sh)) & 15u);
                        bv[e] = sycl::bit_cast<bf16>(int_bf16(qv4));
                    }
                    MatB mb;
                    jm::joint_matrix_fill(sg, mb, sycl::bit_cast<bf16>(uint16_t(0)));
                    // Xe2 SIMD16 packed B: one column per lane, 16 K values in order.
                    int ei = 0;
                    jm::joint_matrix_apply(sg, mb, [&](bf16& v) { v = bv[ei++]; });
                    const int k = int(b * 256 + grp * 64 + sub * 32 + step * 16);
                    MatA ah, al;
                    jm::joint_matrix_load(sg, ah, global(P + k), K);
                    jm::joint_matrix_load(sg, al, global(P + plane + k), K);
                    jm::joint_matrix_mad(sg, acc, ah, mb, acc);
                    jm::joint_matrix_mad(sg, acc, al, mb, acc);
                }
            }
        }
        const float neg_min = -dmin * float(min);
        const float* sums = SX + b * 8;
        // Both 8x16 accumulators visit the same column in row order.
        int m = 0;
        jm::joint_matrix_apply(sg, total, acc, [&](float& t, float a) {
            t = __builtin_fmaf(d, a, __builtin_fmaf(neg_min, sums[m++], t));
        });
    }
    jm::joint_matrix_store(sg, total,
        sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(slm),
        16, jm::layout::row_major);
    sycl::group_barrier(sg);
    if (n0 + lane < N) {
        #pragma unroll
        for (int m = 0; m < 8; ++m)
            if (m < M) Y[size_t(m) * N + n0 + lane] = slm[m * 16 + lane];
    }
}

template<int WG>
struct Project {
    const uint8_t* W;
    const bf16* P;
    const float* SX;
    float* Y;
    int N, K, M;
    sycl::local_accessor<float, 1> slm;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }
    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int n0 = (int(it.get_group(0)) * WG + int(sg.get_group_linear_id())) * 16;
        float* out = &slm[0] + int(sg.get_group_linear_id()) * 128;
        project_tile<WG>(W, P, SX, out, Y, N, K, M, n0, int(sg.get_local_linear_id()), sg);
    }
};

template<int WG>
struct Project4 {
    const uint8_t *W0, *W1, *W2, *W3;
    const bf16* P;
    const float* SX;
    float *Y0, *Y1, *Y2, *Y3;
    int N0, N1, N2, N3, g1, g2, g3, K, M;
    sycl::local_accessor<float, 1> slm;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }
    void operator()(sycl::nd_item<1> it) const {
        int g = int(it.get_group(0));
        const uint8_t* W = W0;
        float* Y = Y0;
        int N = N0;
        if (g >= g3) { W = W3; Y = Y3; N = N3; g -= g3; }
        else if (g >= g2) { W = W2; Y = Y2; N = N2; g -= g2; }
        else if (g >= g1) { W = W1; Y = Y1; N = N1; g -= g1; }
        const auto sg = it.get_sub_group();
        const int n0 = (g * WG + int(sg.get_group_linear_id())) * 16;
        float* out = &slm[0] + int(sg.get_group_linear_id()) * 128;
        project_tile<WG>(W, P, SX, out, Y, N, K, M, n0, int(sg.get_local_linear_id()), sg);
    }
};

template<int WG>
struct GateUp {
    const uint8_t *G, *U;
    const bf16* P;
    const float* SX;
    float* Y;
    int N, K, M;
    sycl::local_accessor<float, 1> gs, us;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }
    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int id = int(sg.get_group_linear_id());
        const int n0 = (int(it.get_group(0)) * WG + id) * 16;
        const int lane = int(sg.get_local_linear_id());
        float* g = &gs[0] + id * 128;
        float* u = &us[0] + id * 128;
        // Dummy output is never written: M=0 suppresses the epilogue.
        project_tile<WG>(G, P, SX, g, nullptr, N, K, 0, n0, lane, sg);
        project_tile<WG>(U, P, SX, u, nullptr, N, K, 0, n0, lane, sg);
        if (n0 + lane < N) {
            #pragma unroll
            for (int m = 0; m < 8; ++m) if (m < M) {
                const float gv = g[m * 16 + lane], uv = u[m * 16 + lane];
                Y[size_t(m) * N + n0 + lane] = (gv / (1.0f + sycl::exp(-gv))) * uv;
            }
        }
    }
};

template<int M, int WG = 8>
inline void project_impl(sycl::queue& q, const uint8_t* w, const bf16* p, const float* sx,
                         float* y, int n, int k) {
    const size_t groups = 1 + (n - 1) / (WG * 16);
    prof_emit(q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> slm(WG * 128, h);
        h.parallel_for(sycl::nd_range<1>(groups * WG * 16, WG * 16),
                       Project<WG>{w, p, sx, y, n, k, M, slm});
    }));
}

template<int M, int WG = 8>
inline void project4_impl(sycl::queue& q, const uint8_t* const (&w)[4], const bf16* p, const float* sx,
                          float* const (&y)[4], const int (&n)[4], int k) {
    int g[5] = {0};
    for (int j = 0; j < 4; ++j) {
        g[j + 1] = g[j] + 1 + (n[j] - 1) / (WG * 16);
    }
    prof_emit(q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> slm(WG * 128, h);
        h.parallel_for(sycl::nd_range<1>(size_t(g[4]) * WG * 16, WG * 16),
            Project4<WG>{w[0], w[1], w[2], w[3], p, sx, y[0], y[1], y[2], y[3],
                         n[0], n[1], n[2], n[3], g[1], g[2], g[3], k, M, slm});
    }));
}

template<int M, int WG = 8>
inline void gate_up_impl(sycl::queue& q, const uint8_t* g, const uint8_t* u, const bf16* p,
                         const float* sx, float* y, int n, int k) {
    const size_t groups = 1 + (n - 1) / (WG * 16);
    prof_emit(q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> gs(WG * 128, h), us(WG * 128, h);
        h.parallel_for(sycl::nd_range<1>(groups * WG * 16, WG * 16),
                       GateUp<WG>{g, u, p, sx, y, n, k, M, gs, us});
    }));
}
} // namespace detail

inline void project(sycl::queue& q, const uint8_t* w, const float* x, bf16* packed, float* sums,
                    float* y, int n, int k, int m) {
    detail::check_output(w, y, n);
    split(q, x, packed, sums, m, k);
    switch (m) {
        case 4: return detail::project_impl<4>(q, w, packed, sums, y, n, k);
        case 5: return detail::project_impl<5>(q, w, packed, sums, y, n, k);
        case 6: return detail::project_impl<6>(q, w, packed, sums, y, n, k);
        case 7: return detail::project_impl<7>(q, w, packed, sums, y, n, k);
        case 8: return detail::project_impl<8>(q, w, packed, sums, y, n, k);
        default: throw std::invalid_argument("Muse BF16x2 expects M=4..8");
    }
}

inline void project4(sycl::queue& q, const uint8_t* const (&w)[4], const float* x, bf16* packed, float* sums,
                     float* const (&y)[4], const int (&n)[4], int k, int m) {
    for (int j = 0; j < 4; ++j) detail::check_output(w[j], y[j], n[j]);
    split(q, x, packed, sums, m, k);
    switch (m) {
        case 4: return detail::project4_impl<4>(q, w, packed, sums, y, n, k);
        case 5: return detail::project4_impl<5>(q, w, packed, sums, y, n, k);
        case 6: return detail::project4_impl<6>(q, w, packed, sums, y, n, k);
        case 7: return detail::project4_impl<7>(q, w, packed, sums, y, n, k);
        case 8: return detail::project4_impl<8>(q, w, packed, sums, y, n, k);
        default: throw std::invalid_argument("Muse BF16x2 expects M=4..8");
    }
}

inline void gate_up_swiglu(sycl::queue& q, const uint8_t* g, const uint8_t* u, const float* x,
                           bf16* packed, float* sums, float* y, int n, int k, int m) {
    detail::check_output(g, y, n);
    detail::check_output(u, y, n);
    split(q, x, packed, sums, m, k);
    switch (m) {
        case 4: return detail::gate_up_impl<4>(q, g, u, packed, sums, y, n, k);
        case 5: return detail::gate_up_impl<5>(q, g, u, packed, sums, y, n, k);
        case 6: return detail::gate_up_impl<6>(q, g, u, packed, sums, y, n, k);
        case 7: return detail::gate_up_impl<7>(q, g, u, packed, sums, y, n, k);
        case 8: return detail::gate_up_impl<8>(q, g, u, packed, sums, y, n, k);
        default: throw std::invalid_argument("Muse BF16x2 expects M=4..8");
    }
}
} // namespace b70::q4k_muse_bf16x2
#endif // !B70_SHARED_HOST_ONLY && !B70_XE_LPG
