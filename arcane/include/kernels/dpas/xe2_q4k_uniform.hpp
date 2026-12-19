#pragma once
// Uniform-scale Q4_K verification. Original GGUF bytes, the same lane to
// element mapping, 4-term dot products and accumulator order as GemvMR.
// Valid only after checking *every* block of the actual device weights.
#include "gguf.hpp"
#ifndef B70_SHARED_HOST_ONLY
#include "device.hpp"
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
inline void launch(sycl::queue& q, const uint8_t* w, const float* x, float* y, int n, int k) {
    if (n % R || k % 256) throw std::invalid_argument("Uniform Q4_K expects full rows");
    const size_t groups = (n + WG * R - 1) / (WG * R);
    prof_emit(q.parallel_for(sycl::nd_range<1>(groups * 16 * WG, 16 * WG),
                             UniformQ4K<M, R, WG>{w, x, y, n, k}));
}

// Use two output rows per subgroup through M=4. The narrow K/V projections
// and larger batches need more independent subgroups or fewer live registers.
inline void project(sycl::queue& q, const DevWeight& w, const float* x, float* y, int m) {
    auto run = [&]<int M>() {
        if constexpr (M <= 4) {
            if (w.N >= 4096 && w.N % 2 == 0) return launch<M, 2>(q, w.ptr, x, y, w.N, w.K);
        }
        launch<M, 1>(q, w.ptr, x, y, w.N, w.K);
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
