#pragma once
// Isolated scheduling tests for the uniform Q4_K Glimmer verification path.
#include "xe2_q4k_uniform.hpp"
#include <chrono>
#include <random>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
using namespace b70;
using b70::q4k_uniform::dot4;

template<int Layout> struct PrepareActivation {
    const float* x;
    float* dst;
    int m, k;
    void operator()(sycl::id<1> it) const {
        const int i = int(it[0]);
        const int lane = i & 15, off = i / 16;
        const float* src = x + (off % m) * k + (off / m) * 128 + (lane >> 3) * 64 + (lane & 7) * 4;
        const auto lo = *reinterpret_cast<const sycl::float4*>(src);
        const auto hi = *reinterpret_cast<const sycl::float4*>(src + 32);
        if constexpr (Layout == 2) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                dst[off * 160 + lane + j * 16] = lo[j];
                dst[off * 160 + lane + (j + 4) * 16] = hi[j];
            }
        }
        int pos = off * (Layout == 2 ? 160 : 32) + lane + (Layout == 2 ? 128 : 0);
        dst[pos] = lo.x() + lo.y() + lo.z() + lo.w();
        dst[pos + 16] = hi.x() + hi.y() + hi.z() + hi.w();
    }
};
template<int M, int R, int WG, int S, int Layout> struct VerifyTrial {
    const uint8_t* W;
    const float* X;
    float* Y;
    const float* packed;
    int N, K;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>,
                                                           sycl::ext::oneapi::experimental::sub_group_size<16>};
    }
    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int lane = int(sg.get_local_linear_id());
        static_assert(M % S == 0 && WG % S == 0);
        const int idx = int(it.get_group(0)) * WG + int(sg.get_group_linear_id());
        const int row = (idx / S) * R, start = (idx % S) * (M / S);
        if (row >= N) return;
        const int blocks = K / 256;
        const uint32_t* weights = reinterpret_cast<const uint32_t*>(W) + size_t(row) * (blocks * 36);
        float acc[R][M / S] = {};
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
                for (int r = 0; r < R; ++r) z[r] = weights[(r * blocks + i) * 36 + 4 + half * 16 + lane];
#pragma unroll
                for (int m = 0; m < M / S; ++m) {
                    const int token = start + m;
                    const int off = ((i * 2 + half) * M + token);
                    sycl::float4 lo, hi;
                    float sl, sh;
                    if constexpr (Layout == 2) {
                        const float* t = packed + off * 160 + lane;
                        lo = sycl::float4{t[0], t[16], t[32], t[48]};
                        hi = sycl::float4{t[64], t[80], t[96], t[112]};
                        sl = t[128];
                        sh = t[144];
                    } else {
                        const float* x =
                            X + token * K + i * 256 + half * 128 + (lane >> 3) * 64 + (lane & 7) * 4;
                        lo = *reinterpret_cast<const sycl::float4*>(x);
                        hi = *reinterpret_cast<const sycl::float4*>(x + 32);
                        if constexpr (Layout == 1) {
                            sl = packed[off * 32 + lane];
                            sh = packed[off * 32 + lane + 16];
                        } else {
                            sl = lo.x() + lo.y() + lo.z() + lo.w();
                            sh = hi.x() + hi.y() + hi.z() + hi.w();
                        }
                    }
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
            for (int m = 0; m < M / S; ++m) {
                float sum = sycl::reduce_over_group(sg, acc[r][m], sycl::plus<float>());
                if (!lane) Y[(start + m) * N + row + r] = sum + 0.f;
            }
        }
    }
};
