#pragma once
// Uniform-scale Q4_K verification. Original GGUF bytes, the same lane to
// element mapping, 4-term dot products and accumulator order as GemvMR.
// Valid only after checking *every* block of the actual device weights.
#include <numeric>
#include "ggml_types.hpp"
#ifndef B70_SHARED_HOST_ONLY
#include "device_weight.hpp"
#include "prof_hook.hpp"
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#endif

namespace b70::q4k_uniform {

inline constexpr bool uniform(uint32_t a, uint32_t b, uint32_t c) {
    // Expect all eight Q4_K scale codes to be one and every minimum code to equal the first.
    const uint32_t m = b & 63u;
    return a == 0x01010101u && b == (m | ((m & 48u) << 2)) * 0x01010101u &&
           c == (1u | ((m & 15u) << 4)) * 0x01010101u;
}

#ifndef B70_SHARED_HOST_ONLY
struct CheckHeaders {
    const uint32_t* weights;
    size_t blocks;
    uint32_t* invalid;

    void operator()(sycl::nd_item<1> item) const {
        const size_t i = item.get_global_linear_id();
        bool bad = false;
        if (i < blocks) {
            const uint32_t* h = weights + i * 36;
            bad = !uniform(h[1], h[2], h[3]);
        }
        const auto sg = item.get_sub_group();
        if (sycl::any_of_group(sg, bad) && sg.leader()) {
            sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                             sycl::access::address_space::global_space>(*invalid).store(1);
        }
    }
};

// The caller supplies one zero-initialized device word for the entire set.
// Append to the same in-order queue as the uploads, then read the flag once.
inline void check(sycl::queue& q, const DevWeight& w, uint32_t* invalid) {
    if (w.type != GGML_Q4_K || !w.nbytes || w.nbytes % 144 || (uintptr_t(w.ptr) & 3u))
        throw std::invalid_argument("Expected aligned full Q4_K blocks");
    const size_t n = w.nbytes / 144;
    q.parallel_for(sycl::nd_range<1>((n + 255) / 256 * 256, 256),
                   CheckHeaders{reinterpret_cast<const uint32_t*>(w.ptr), n, invalid});
}

template<int Shift>
inline float dot4(uint32_t z, const sycl::float4& x) {
    const float a = float((z >> Shift) & 15u), b = float((z >> (Shift + 8)) & 15u);
    const float c = float((z >> (Shift + 16)) & 15u), d = float((z >> (Shift + 24)) & 15u);
    return mac(mac(mac(a * x.x(), b, x.y()), c, x.z()), d, x.w());
}

template<int M, int R, int WG = 8>
struct UniformQ4K {
    const uint8_t* W;
    const float* X;
    float* Y;
    int N, K;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }
    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int lane = int(sg.get_local_linear_id());
        const int row = (int(it.get_group(0)) * WG + int(sg.get_group_linear_id())) * R;
        if (row >= N) return;
        const int blocks = K / 256;
        const uint32_t* weights = reinterpret_cast<const uint32_t*>(W) + size_t(row) * (blocks * 36);
        float acc[R][M] = {};
        for (int i = 0; i < blocks; ++i) {
            float d[R], neg_min[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint32_t* p = weights + (r * blocks + i) * 36;
                const uint32_t bits = p[0];
                d[r] = f16_bits_to_f32(uint16_t(bits));
                neg_min[r] = -f16_bits_to_f32(uint16_t(bits >> 16)) * float(p[2] & 63u);
            }
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                uint32_t z[R];
                #pragma unroll
                for (int r = 0; r < R; ++r)
                    z[r] = weights[(r * blocks + i) * 36 + 4 + half * 16 + lane];
                #pragma unroll
                for (int m = 0; m < M; ++m) {
                    const float* x = X + m * K + i * 256 + half * 128 + (lane >> 3) * 64 + (lane & 7) * 4;
                    const auto lo = *reinterpret_cast<const sycl::float4*>(x);
                    const auto hi = *reinterpret_cast<const sycl::float4*>(x + 32);
                    const float sl = lo.x() + lo.y() + lo.z() + lo.w();
                    const float sh = hi.x() + hi.y() + hi.z() + hi.w();
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        float a = mac(acc[r][m], d[r], dot4<0>(z[r], lo));
                        a = mac(a, neg_min[r], sl);
                        a = mac(a, d[r], dot4<4>(z[r], hi));
                        acc[r][m] = mac(a, neg_min[r], sh);
                    }
                }
            }
        }
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            #pragma unroll
            for (int m = 0; m < M; ++m) {
                float sum = sycl::reduce_over_group(sg, acc[r][m], sycl::plus<float>());
                if (!lane) Y[m * N + row + r] = sum + 0.f;
            }
        }
    }
};

template<int M, int R, int WG = 8>
inline void launch(sycl::queue& q, const uint8_t* w, const float* x, float* y, int n, int k,
                   ProfEmitFn emit = nullptr) {
    if (n % R || k % 256) throw std::invalid_argument("Uniform Q4_K expects full rows");
    const size_t groups = (n + WG * R - 1) / (WG * R);
    const sycl::event ev = q.parallel_for(sycl::nd_range<1>(groups * 16 * WG, 16 * WG),
                                          UniformQ4K<M, R, WG>{w, x, y, n, k});
    (void)(emit ? emit(ev) : ev);
}

// ---------------------------------------------------------------------------
// Shared-launch verification (Glimmer). Each output row runs exactly the
// UniformQ4K arithmetic above: the same lane mapping, 4-term dot products,
// accumulator order, subgroup reduction and "+ 0.f" store. Only which rows
// share one launch changes. rows[r] points at weight row r's first block.
template<int M, int R>
inline void dot_rows(const uint32_t* const (&rows)[R], const float* X, int K, int lane, float (&acc)[R][M]) {
    const int blocks = K / 256;
    for (int i = 0; i < blocks; ++i) {
        float d[R], neg_min[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint32_t* p = rows[r] + i * 36;
            const uint32_t bits = p[0];
            d[r] = f16_bits_to_f32(uint16_t(bits));
            neg_min[r] = -f16_bits_to_f32(uint16_t(bits >> 16)) * float(p[2] & 63u);
        }
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            uint32_t z[R];
            #pragma unroll
            for (int r = 0; r < R; ++r)
                z[r] = rows[r][i * 36 + 4 + half * 16 + lane];
            #pragma unroll
            for (int m = 0; m < M; ++m) {
                const float* x = X + m * K + i * 256 + half * 128 + (lane >> 3) * 64 + (lane & 7) * 4;
                const auto lo = *reinterpret_cast<const sycl::float4*>(x);
                const auto hi = *reinterpret_cast<const sycl::float4*>(x + 32);
                const float sl = lo.x() + lo.y() + lo.z() + lo.w();
                const float sh = hi.x() + hi.y() + hi.z() + hi.w();
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    float a = mac(acc[r][m], d[r], dot4<0>(z[r], lo));
                    a = mac(a, neg_min[r], sl);
                    a = mac(a, d[r], dot4<4>(z[r], hi));
                    acc[r][m] = mac(a, neg_min[r], sh);
                }
            }
        }
    }
}

// Four matrices with the same input and K in one launch (Q, K, V and the
// attention gate). Work-groups [g1, g2) belong to matrix 1, and so on.
template<int M, int R, int WG = 8>
struct UniformQ4K4 {
    const uint8_t *W0, *W1, *W2, *W3;
    float *Y0, *Y1, *Y2, *Y3;
    int N0, N1, N2, N3, g1, g2, g3;
    const float* X;
    int K;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }
    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int lane = int(sg.get_local_linear_id());
        int g = int(it.get_group(0));
        const uint8_t* W = W0;
        float* Y = Y0;
        int N = N0;
        if (g >= g3) { W = W3; Y = Y3; N = N3; g -= g3; }
        else if (g >= g2) { W = W2; Y = Y2; N = N2; g -= g2; }
        else if (g >= g1) { W = W1; Y = Y1; N = N1; g -= g1; }
        const int row = (g * WG + int(sg.get_group_linear_id())) * R;
        if (row >= N) return;
        const size_t stride = size_t(K / 256) * 36;
        const uint32_t* base = reinterpret_cast<const uint32_t*>(W) + size_t(row) * stride;
        const uint32_t* rows[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) rows[r] = base + size_t(r) * stride;
        float acc[R][M] = {};
        dot_rows<M, R>(rows, X, K, lane, acc);
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            #pragma unroll
            for (int m = 0; m < M; ++m) {
                float sum = sycl::reduce_over_group(sg, acc[r][m], sycl::plus<float>());
                if (!lane) Y[m * N + row + r] = sum + 0.f;
            }
        }
    }
};

// The expression of launch_swiglu (xe2_ops.hpp) on the stored gate and up values.
inline float swiglu_value(float gv, float uv) { return (gv / (1.0f + sycl::exp(-gv))) * uv; }

// Gate row j and up row j in one subgroup; lane 0 writes SwiGLU(gate, up).
template<int M, int WG = 8>
struct UniformQ4KGateUp {
    const uint8_t *G, *U;
    const float* X;
    float* Y;
    int N, K;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }
    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int lane = int(sg.get_local_linear_id());
        const int row = int(it.get_group(0)) * WG + int(sg.get_group_linear_id());
        if (row >= N) return;
        const size_t off = size_t(row) * (K / 256) * 36;
        const uint32_t* rows[2] = {reinterpret_cast<const uint32_t*>(G) + off,
                                   reinterpret_cast<const uint32_t*>(U) + off};
        float acc[2][M] = {};
        dot_rows<M, 2>(rows, X, K, lane, acc);
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            const float gv = sycl::reduce_over_group(sg, acc[0][m], sycl::plus<float>()) + 0.f;
            const float uv = sycl::reduce_over_group(sg, acc[1][m], sycl::plus<float>()) + 0.f;
            if (!lane) Y[m * N + row] = swiglu_value(gv, uv);
        }
    }
};

// Output rows per subgroup. Every choice gives the same bits, because each
// output keeps the UniformQ4K arithmetic and only the subgroup it shares
// changes. Take the fewest rows that fit a launch in one wave of subgroups:
// 32 Xe-cores x 8 vector engines x 8 threads = 2,048 at 128 GRF. Four rows
// only while M x K <= 40,000 (measured); larger launches take two rows.
// Every chosen R must divide "divides".
inline constexpr int kWaveSubgroups = 2048;
inline int tile_rows(int rows, int k, int m, int divides) {
    if (rows <= kWaveSubgroups || divides % 2) return 1;
    if (rows / 2 <= kWaveSubgroups) return 2;
    if (m * k <= 40000 && divides % 4 == 0 && rows / 4 <= kWaveSubgroups) return 4;
    return 2;
}

template<int M>
inline void launch4(sycl::queue& q, const DevWeight* const (&w)[4], const float* x, float* const (&y)[4],
                    ProfEmitFn emit = nullptr) {
    constexpr int WG = 8;
    const int K = w[0]->K;
    int rows = 0, divides = 0;
    for (const DevWeight* p : w) {
        if (p->type != GGML_Q4_K || p->K != K || K % 256 || p->N < 1) throw std::invalid_argument("Uniform Q4_K x4: shape");
        rows += p->N;
        divides = std::gcd(divides, p->N);
    }
    auto go = [&]<int R>() {
        int g[5] = {0};
        for (int j = 0; j < 4; ++j) g[j + 1] = g[j] + (w[j]->N + WG * R - 1) / (WG * R);
        const sycl::event ev = q.parallel_for(sycl::nd_range<1>(size_t(g[4]) * 16 * WG, 16 * WG),
                                              UniformQ4K4<M, R, WG>{w[0]->ptr, w[1]->ptr, w[2]->ptr, w[3]->ptr, y[0], y[1], y[2],
                                                                    y[3], w[0]->N, w[1]->N, w[2]->N, w[3]->N, g[1], g[2], g[3],
                                                                    x, K});
        (void)(emit ? emit(ev) : ev);
    };
    switch (tile_rows(rows, K, M, divides)) {
        case 4: return go.template operator()<4>();
        case 2: return go.template operator()<2>();
        default: return go.template operator()<1>();
    }
}

template<int M>
inline void launch_gate_up(sycl::queue& q, const DevWeight& gate, const DevWeight& up, const float* x, float* y,
                           ProfEmitFn emit = nullptr) {
    constexpr int WG = 8;
    if (gate.type != GGML_Q4_K || up.type != GGML_Q4_K || gate.N != up.N || gate.K != up.K || gate.K % 256 || gate.N < 1)
        throw std::invalid_argument("Uniform Q4_K gate/up: shape");
    const sycl::event ev = q.parallel_for(sycl::nd_range<1>(size_t((gate.N + WG - 1) / WG) * 16 * WG, 16 * WG),
                                          UniformQ4KGateUp<M, WG>{gate.ptr, up.ptr, x, y, gate.N, gate.K});
    (void)(emit ? emit(ev) : ev);
}

// Q, K, V and gate projections of one input in one launch.
inline void project4(sycl::queue& q, const DevWeight* const (&w)[4], const float* x, float* const (&y)[4], int m,
                     ProfEmitFn emit = nullptr) {
    switch (m) {
        case 1: return launch4<1>(q, w, x, y, emit);
        case 2: return launch4<2>(q, w, x, y, emit);
        case 3: return launch4<3>(q, w, x, y, emit);
        case 4: return launch4<4>(q, w, x, y, emit);
        case 5: return launch4<5>(q, w, x, y, emit);
        case 6: return launch4<6>(q, w, x, y, emit);
        case 7: return launch4<7>(q, w, x, y, emit);
        case 8: return launch4<8>(q, w, x, y, emit);
        default: throw std::invalid_argument("Uniform Q4_K expects M=1..8");
    }
}

// SwiGLU(gate x, up x) in one launch; y may not alias x.
inline void gate_up_swiglu(sycl::queue& q, const DevWeight& gate, const DevWeight& up, const float* x, float* y, int m,
                           ProfEmitFn emit = nullptr) {
    switch (m) {
        case 1: return launch_gate_up<1>(q, gate, up, x, y, emit);
        case 2: return launch_gate_up<2>(q, gate, up, x, y, emit);
        case 3: return launch_gate_up<3>(q, gate, up, x, y, emit);
        case 4: return launch_gate_up<4>(q, gate, up, x, y, emit);
        case 5: return launch_gate_up<5>(q, gate, up, x, y, emit);
        case 6: return launch_gate_up<6>(q, gate, up, x, y, emit);
        case 7: return launch_gate_up<7>(q, gate, up, x, y, emit);
        case 8: return launch_gate_up<8>(q, gate, up, x, y, emit);
        default: throw std::invalid_argument("Uniform Q4_K expects M=1..8");
    }
}

// Rows per subgroup from tile_rows (above).
inline void project(sycl::queue& q, const DevWeight& w, const float* x, float* y, int m,
                    ProfEmitFn emit = nullptr) {
    auto run = [&]<int M>() {
        switch (tile_rows(w.N, w.K, M, w.N)) {
            case 4: return launch<M, 4>(q, w.ptr, x, y, w.N, w.K, emit);
            case 2: return launch<M, 2>(q, w.ptr, x, y, w.N, w.K, emit);
            default: return launch<M, 1>(q, w.ptr, x, y, w.N, w.K, emit);
        }
    };
    switch (m) {
        case 1: return run.template operator()<1>();
        case 2: return run.template operator()<2>();
        case 3: return run.template operator()<3>();
        case 4: return run.template operator()<4>();
        case 5: return run.template operator()<5>();
        case 6: return run.template operator()<6>();
        case 7: return run.template operator()<7>();
        case 8: return run.template operator()<8>();
        default: throw std::invalid_argument("Uniform Q4_K expects M=1..8");
    }
}
#endif
} // namespace b70::q4k_uniform
