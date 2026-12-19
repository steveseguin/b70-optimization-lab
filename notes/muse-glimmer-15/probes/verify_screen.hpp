#pragma once
// Isolated variants of the uniform Q4_K verification kernel (diagnostic only).
// Arithmetic per output is identical to q4k_uniform::UniformQ4K: the same lane
// to element mapping, the same 4-term dot products and the same accumulator
// order. Only the load schedule and the integer unpacking change.
#include "xe2_q4k_uniform.hpp"

namespace b70::q4k_pf {
using b70::q4k_uniform::dot4;

// Unpack 4 nibbles at bit offsets Shift, Shift+8, Shift+16, Shift+24 to floats.
template<int Shift, bool Bytes>
inline void unpack(uint32_t z, float (&v)[4]) {
    if constexpr (Bytes) {
        const uint32_t n = (Shift ? (z >> Shift) : z) & 0x0F0F0F0Fu;
        const auto b = sycl::bit_cast<sycl::vec<uint8_t, 4>>(n);
        v[0] = float(b[0]); v[1] = float(b[1]); v[2] = float(b[2]); v[3] = float(b[3]);
    } else {
        v[0] = float((z >> Shift) & 15u); v[1] = float((z >> (Shift + 8)) & 15u);
        v[2] = float((z >> (Shift + 16)) & 15u); v[3] = float((z >> (Shift + 24)) & 15u);
    }
}

// Same expression tree as dot4<Shift>(z, x).
inline float dot4f(const float (&a)[4], const sycl::float4& x) {
    return mac(mac(mac(a[0] * x.x(), a[1], x.y()), a[2], x.z()), a[3], x.w());
}

// Ahead: number of blocks loaded before they are used (0 = current schedule).
// Hoist: unpack each weight word once per output row, outside the token loop.
template<int M, int R, int WG, int Ahead, bool Hoist, bool Bytes>
struct UniformQ4KPf {
    const uint8_t* W;
    const float* X;
    float* Y;
    int N, K;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }
    struct Block {
        uint32_t h0[R], h2[R], z[R][2];
    };
    static inline void load(Block& b, const uint32_t* weights, int blocks, int i, int lane) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint32_t* p = weights + (r * blocks + i) * 36;
            b.h0[r] = p[0];
            b.h2[r] = p[2];
            b.z[r][0] = p[4 + lane];
            b.z[r][1] = p[4 + 16 + lane];
        }
    }
    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int lane = int(sg.get_local_linear_id());
        const int row = (int(it.get_group(0)) * WG + int(sg.get_group_linear_id())) * R;
        if (row >= N) return;
        const int blocks = K / 256;
        const uint32_t* weights = reinterpret_cast<const uint32_t*>(W) + size_t(row) * (blocks * 36);
        float acc[R][M] = {};
        static_assert(Ahead >= 0 && Ahead <= 2);
        // Fixed-index shift register: never index a private array at run time.
        Block b, n1, n2;
        if constexpr (Ahead >= 1) load(b, weights, blocks, 0, lane);
        if constexpr (Ahead >= 2) load(n1, weights, blocks, sycl::min(1, blocks - 1), lane);
        for (int i = 0; i < blocks; ++i) {
            // Past the end, reload the last block (never used).
            if constexpr (Ahead == 0) load(b, weights, blocks, i, lane);
            if constexpr (Ahead == 1) load(n1, weights, blocks, sycl::min(i + 1, blocks - 1), lane);
            if constexpr (Ahead == 2) load(n2, weights, blocks, sycl::min(i + 2, blocks - 1), lane);
            float d[R], neg_min[R];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                d[r] = f16_bits_to_f32(uint16_t(b.h0[r]));
                neg_min[r] = -f16_bits_to_f32(uint16_t(b.h0[r] >> 16)) * float(b.h2[r] & 63u);
            }
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                float lo_w[R][4], hi_w[R][4];
                if constexpr (Hoist) {
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        unpack<0, Bytes>(b.z[r][half], lo_w[r]);
                        unpack<4, Bytes>(b.z[r][half], hi_w[r]);
                    }
                }
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    const float* x = X + m * K + i * 256 + half * 128 + (lane >> 3) * 64 + (lane & 7) * 4;
                    const auto lo = *reinterpret_cast<const sycl::float4*>(x);
                    const auto hi = *reinterpret_cast<const sycl::float4*>(x + 32);
                    const float sl = lo.x() + lo.y() + lo.z() + lo.w();
                    const float sh = hi.x() + hi.y() + hi.z() + hi.w();
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        float a;
                        if constexpr (Hoist) {
                            a = mac(acc[r][m], d[r], dot4f(lo_w[r], lo));
                            a = mac(a, neg_min[r], sl);
                            a = mac(a, d[r], dot4f(hi_w[r], hi));
                        } else {
                            a = mac(acc[r][m], d[r], dot4<0>(b.z[r][half], lo));
                            a = mac(a, neg_min[r], sl);
                            a = mac(a, d[r], dot4<4>(b.z[r][half], hi));
                        }
                        acc[r][m] = mac(a, neg_min[r], sh);
                    }
                }
            }
            if constexpr (Ahead == 1) b = n1;
            if constexpr (Ahead == 2) {
                b = n1;
                n1 = n2;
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

template<int M, int R, int WG, int Ahead, bool Hoist, bool Bytes>
inline void launch(sycl::queue& q, const uint8_t* w, const float* x, float* y, int n, int k) {
    if (n % R || k % 256) throw std::invalid_argument("Uniform Q4_K expects full rows");
    const size_t groups = (n + WG * R - 1) / (WG * R);
    q.parallel_for(sycl::nd_range<1>(groups * 16 * WG, 16 * WG),
                   UniformQ4KPf<M, R, WG, Ahead, Hoist, Bytes>{w, x, y, n, k});
}

} // namespace b70::q4k_pf
