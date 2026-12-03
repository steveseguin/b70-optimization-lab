#pragma once
// core/xe2_gemv.hpp — Shared High-Bandwidth Strict-IEEE Xe2 SYCL Quantized GEMV (M=1),
// Weight-Reusing Batched GEMM (M>1), Embedding Lookup, and Deterministic Argmax.
//
// Decode (M=1) optimizations tuned for Intel Arc Pro B70 (Xe2, SIMD16, 456 GB/s):
//   - Q8_0 / Q4_0 / IQ4_NL / F16 / BF16 / F32: Barrier-free Gemv1R (R=4 rows per SIMD16 subgroup,
//     8 subgroups = 32 rows/WG), loading X once per 4 output rows for 4x X-reuse & 4x ILP.
//   - Q4_K / Q5_K / IQ4_XS / Q6_K: SLM-tiled sx[256] + 64-byte coalesced uint32_t weight loads
//     with R=2 rows per SIMD16 subgroup (16 subgroups = 32 rows/WG sharing 1 sx[256] load).

#include "gguf.hpp"

#include <sycl/sycl.hpp>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

namespace b70 {

inline float f16_bits_to_f32(uint16_t h) {
    sycl::half hv = sycl::bit_cast<sycl::half>(h);
    return static_cast<float>(hv);
}

inline float bf16_bits_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    return sycl::bit_cast<float>(u);
}

inline uint16_t rd_u16(const uint8_t* p) {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

inline float rd_f32(const uint8_t* p) {
    uint32_t u = static_cast<uint32_t>(p[0])
               | (static_cast<uint32_t>(p[1]) << 8)
               | (static_cast<uint32_t>(p[2]) << 16)
               | (static_cast<uint32_t>(p[3]) << 24);
    return sycl::bit_cast<float>(u);
}

inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4)  | ((q[j]     >> 6) << 4);
    }
}

inline float iq4nl_val(int idx) {
    constexpr int8_t kvalues_iq4nl[16] = {
        -127, -104, -83, -65, -49, -35, -22, -10,
           1,   13,  25,  38,  53,  69,  89, 113
    };
    return static_cast<float>(kvalues_iq4nl[idx & 15]);
}

constexpr int B70_SG = 16;
constexpr int B70_WG_ROWS = 16; // 256 work-items/WG for prefill GEMM

// -----------------------------------------------------------------------------
// M=1 Barrier-Free Gemv1R (R=4 rows/SG, 8 SGs = 32 rows/WG) for 32-elem & dense formats
// -----------------------------------------------------------------------------
template <uint32_t WType>
inline void launch_gemv_m1_r4(
    sycl::queue& q,
    const uint8_t* W,
    const float* X,
    float* Y,
    int N, int K,
    const float* bias = nullptr,
    bool add_to_y = false
) {
    constexpr int R = 4;
    constexpr int WG_SG = 8; // 128 work-items/WG -> 32 output rows/WG, low GRF pressure
    constexpr int WG_ROWS = WG_SG * R;
    const size_t row_bytes = ggml_row_bytes(WType, K);
    const int n_blocks = K / static_cast<int>(ggml_block_elems(WType));
    const int num_wgs = (N + WG_ROWS - 1) / WG_ROWS;

    q.parallel_for(
        sycl::nd_range<1>(num_wgs * WG_SG * B70_SG, WG_SG * B70_SG),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(B70_SG)]] {
            auto sg = it.get_sub_group();
            int sg_id = static_cast<int>(sg.get_group_linear_id());
            int lane  = static_cast<int>(sg.get_local_linear_id());
            int row0  = static_cast<int>(it.get_group(0)) * WG_ROWS + sg_id * R;
            if (row0 >= N) return;

            int n_act = N - row0;
            if (n_act > R) n_act = R;
            const uint8_t* wr[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                wr[r] = W + static_cast<size_t>(r < n_act ? (row0 + r) : row0) * row_bytes;
            }
            float acc[R] = {0.0f, 0.0f, 0.0f, 0.0f};

            if constexpr (WType == GGML_Q8_0) {
                for (int b = 0; b < n_blocks; ++b) {
                    int k0 = b * 32 + lane;
                    float x0 = X[k0];
                    float x1 = X[k0 + 16];
                    size_t boff = static_cast<size_t>(b) * 34;
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        const uint8_t* blk = wr[r] + boff;
                        float d = f16_bits_to_f32(rd_u16(blk));
                        const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
                        acc[r] += d * (static_cast<float>(qs[lane]) * x0 + static_cast<float>(qs[lane + 16]) * x1);
                    }
                }
            } else if constexpr (WType == GGML_Q4_0) {
                for (int b = 0; b < n_blocks; ++b) {
                    int k0 = b * 32 + lane;
                    float x0 = X[k0];
                    float x1 = X[k0 + 16];
                    size_t boff = static_cast<size_t>(b) * 18;
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        const uint8_t* blk = wr[r] + boff;
                        float d = f16_bits_to_f32(rd_u16(blk));
                        uint8_t v = blk[2 + lane];
                        float w0 = static_cast<float>(static_cast<int>(v & 0x0F) - 8);
                        float w1 = static_cast<float>(static_cast<int>(v >> 4)   - 8);
                        acc[r] += d * (w0 * x0 + w1 * x1);
                    }
                }
            } else if constexpr (WType == GGML_IQ4_NL) {
                for (int b = 0; b < n_blocks; ++b) {
                    int k0 = b * 32 + lane;
                    float x0 = X[k0];
                    float x1 = X[k0 + 16];
                    size_t boff = static_cast<size_t>(b) * 18;
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        const uint8_t* blk = wr[r] + boff;
                        float d = f16_bits_to_f32(rd_u16(blk));
                        uint8_t v = blk[2 + lane];
                        acc[r] += d * (iq4nl_val(v & 0x0F) * x0 + iq4nl_val(v >> 4) * x1);
                    }
                }
            } else if constexpr (WType == GGML_F16) {
                for (int k = lane; k < K; k += B70_SG) {
                    float xv = X[k];
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        const uint16_t* wp = reinterpret_cast<const uint16_t*>(wr[r]);
                        acc[r] += f16_bits_to_f32(wp[k]) * xv;
                    }
                }
            } else if constexpr (WType == GGML_BF16) {
                for (int k = lane; k < K; k += B70_SG) {
                    float xv = X[k];
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        const uint16_t* wp = reinterpret_cast<const uint16_t*>(wr[r]);
                        acc[r] += bf16_bits_to_f32(wp[k]) * xv;
                    }
                }
            } else if constexpr (WType == GGML_F32) {
                for (int k = lane; k < K; k += B70_SG) {
                    float xv = X[k];
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        const float* wp = reinterpret_cast<const float*>(wr[r]);
                        acc[r] += wp[k] * xv;
                    }
                }
            }

            #pragma unroll
            for (int r = 0; r < R; ++r) {
                float tot = sycl::reduce_over_group(sg, acc[r], sycl::plus<float>());
                if (lane == 0 && r < n_act) {
                    int row = row0 + r;
                    float bv = bias ? bias[row] : 0.0f;
                    if (add_to_y) Y[row] += tot + bv;
                    else          Y[row]  = tot + bv;
                }
            }
        }
    );
}

// -----------------------------------------------------------------------------
// M=1 SLM-Tiled GemvR2 (R=2 rows/SG, 16 SGs = 32 rows/WG) for 256-elem superblocks
// -----------------------------------------------------------------------------
template <uint32_t WType>
inline void launch_gemv_m1_slm_r2(
    sycl::queue& q,
    const uint8_t* W,
    const float* X,
    float* Y,
    int N, int K,
    const float* bias = nullptr,
    bool add_to_y = false
) {
    constexpr int R = 2;
    constexpr int WG_SG = 16; // 256 work-items/WG = exact 256-elem superblock load
    constexpr int WG_ROWS = WG_SG * R; // 32 rows/WG sharing 1 sx[256] load
    constexpr int WG_SIZE = WG_SG * B70_SG;
    const size_t row_bytes = ggml_row_bytes(WType, K);
    const int n_blocks = K / static_cast<int>(ggml_block_elems(WType));
    const int num_wgs = (N + WG_ROWS - 1) / WG_ROWS;

    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sx(256, h);
        h.parallel_for(
            sycl::nd_range<1>(num_wgs * WG_SIZE, WG_SIZE),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(B70_SG)]] {
                auto sg = it.get_sub_group();
                int tid   = static_cast<int>(it.get_local_id(0));
                int sg_id = static_cast<int>(sg.get_group_linear_id());
                int lane  = static_cast<int>(sg.get_local_linear_id());
                int row0  = static_cast<int>(it.get_group(0)) * WG_ROWS + sg_id * R;

                bool act0 = (row0 < N);
                bool act1 = (row0 + 1 < N);
                const uint8_t* wr0 = act0 ? (W + static_cast<size_t>(row0) * row_bytes) : W;
                const uint8_t* wr1 = act1 ? (W + static_cast<size_t>(row0 + 1) * row_bytes) : wr0;
                float acc0 = 0.0f, acc1 = 0.0f;

                if constexpr (WType == GGML_Q4_K) {
                    int grp2 = lane >> 3;
                    int l4   = (lane & 7) * 4;
                    int sh   = grp2 * 16;
                    auto eval_q4k = [&](const uint8_t* wrow, int b) -> float {
                        const uint32_t* hdr = reinterpret_cast<const uint32_t*>(wrow + static_cast<size_t>(b) * 144);
                        uint32_t h0 = hdr[0], s0 = hdr[1], s1 = hdr[2], s2 = hdr[3];
                        float d    = f16_bits_to_f32(static_cast<uint16_t>(h0 & 0xFFFFu));
                        float dmin = f16_bits_to_f32(static_cast<uint16_t>(h0 >> 16));
                        const uint32_t* q32 = hdr + 4;
                        float res = 0.0f;
                        {
                            float d1  = d    * static_cast<float>((s0 >> (sh + 0)) & 63u);
                            float dm1 = dmin * static_cast<float>((s1 >> (sh + 0)) & 63u);
                            float d2  = d    * static_cast<float>((s0 >> (sh + 8)) & 63u);
                            float dm2 = dmin * static_cast<float>((s1 >> (sh + 8)) & 63u);
                            uint32_t qv = q32[lane];
                            int off = grp2 * 64 + l4;
                            float sl = 0.0f, xl_s = 0.0f, sh_a = 0.0f, xh_s = 0.0f;
                            #pragma unroll
                            for (int i = 0; i < 4; ++i) {
                                uint32_t by = (qv >> (i * 8)) & 0xFFu;
                                float xl = sx[off + i];
                                float xh = sx[off + 32 + i];
                                sl   += static_cast<float>(by & 0xFu) * xl;
                                xl_s += xl;
                                sh_a += static_cast<float>(by >> 4) * xh;
                                xh_s += xh;
                            }
                            res += d1 * sl - dm1 * xl_s + d2 * sh_a - dm2 * xh_s;
                        }
                        {
                            uint32_t b_lo0 = (s2 >> (sh + 0)) & 0xFFu;
                            uint32_t b_lo1 = (s2 >> (sh + 8)) & 0xFFu;
                            float d1  = d    * static_cast<float>((b_lo0 & 0xFu) | (((s0 >> (sh + 0)) & 0xC0u) >> 2));
                            float dm1 = dmin * static_cast<float>((b_lo0 >> 4)   | (((s1 >> (sh + 0)) & 0xC0u) >> 2));
                            float d2  = d    * static_cast<float>((b_lo1 & 0xFu) | (((s0 >> (sh + 8)) & 0xC0u) >> 2));
                            float dm2 = dmin * static_cast<float>((b_lo1 >> 4)   | (((s1 >> (sh + 8)) & 0xC0u) >> 2));
                            uint32_t qv = q32[16 + lane];
                            int off = (2 + grp2) * 64 + l4;
                            float sl = 0.0f, xl_s = 0.0f, sh_a = 0.0f, xh_s = 0.0f;
                            #pragma unroll
                            for (int i = 0; i < 4; ++i) {
                                uint32_t by = (qv >> (i * 8)) & 0xFFu;
                                float xl = sx[off + i];
                                float xh = sx[off + 32 + i];
                                sl   += static_cast<float>(by & 0xFu) * xl;
                                xl_s += xl;
                                sh_a += static_cast<float>(by >> 4) * xh;
                                xh_s += xh;
                            }
                            res += d1 * sl - dm1 * xl_s + d2 * sh_a - dm2 * xh_s;
                        }
                        return res;
                    };
                    for (int b = 0; b < n_blocks; ++b) {
                        sx[tid] = X[b * 256 + tid];
                        it.barrier(sycl::access::fence_space::local_space);
                        if (act0) acc0 += eval_q4k(wr0, b);
                        if (act1) acc1 += eval_q4k(wr1, b);
                        it.barrier(sycl::access::fence_space::local_space);
                    }
                } else if constexpr (WType == GGML_Q5_K) {
                    int grp2 = lane >> 3;
                    int l4   = (lane & 7) * 4;
                    int sh   = grp2 * 16;
                    auto eval_q5k = [&](const uint8_t* wrow, int b) -> float {
                        const uint32_t* hdr = reinterpret_cast<const uint32_t*>(wrow + static_cast<size_t>(b) * 176);
                        uint32_t h0 = hdr[0], s0 = hdr[1], s1 = hdr[2], s2 = hdr[3];
                        float d    = f16_bits_to_f32(static_cast<uint16_t>(h0 & 0xFFFFu));
                        float dmin = f16_bits_to_f32(static_cast<uint16_t>(h0 >> 16));
                        uint32_t hv = hdr[4 + (lane & 7)];
                        const uint32_t* ql32 = hdr + 12;
                        float res = 0.0f;
                        {
                            float d1  = d    * static_cast<float>((s0 >> (sh + 0)) & 63u);
                            float dm1 = dmin * static_cast<float>((s1 >> (sh + 0)) & 63u);
                            float d2  = d    * static_cast<float>((s0 >> (sh + 8)) & 63u);
                            float dm2 = dmin * static_cast<float>((s1 >> (sh + 8)) & 63u);
                            uint32_t u1 = 1u << (grp2 * 2), u2 = 2u << (grp2 * 2);
                            uint32_t qv = ql32[lane];
                            int off = grp2 * 64 + l4;
                            float sl = 0.0f, xl_s = 0.0f, sh_a = 0.0f, xh_s = 0.0f;
                            #pragma unroll
                            for (int i = 0; i < 4; ++i) {
                                uint32_t by = (qv >> (i * 8)) & 0xFFu;
                                uint32_t hb = (hv >> (i * 8)) & 0xFFu;
                                float xl = sx[off + i];
                                float xh = sx[off + 32 + i];
                                sl   += static_cast<float>((by & 0xFu) + ((hb & u1) ? 16u : 0u)) * xl;
                                xl_s += xl;
                                sh_a += static_cast<float>((by >> 4)   + ((hb & u2) ? 16u : 0u)) * xh;
                                xh_s += xh;
                            }
                            res += d1 * sl - dm1 * xl_s + d2 * sh_a - dm2 * xh_s;
                        }
                        {
                            uint32_t b_lo0 = (s2 >> (sh + 0)) & 0xFFu;
                            uint32_t b_lo1 = (s2 >> (sh + 8)) & 0xFFu;
                            float d1  = d    * static_cast<float>((b_lo0 & 0xFu) | (((s0 >> (sh + 0)) & 0xC0u) >> 2));
                            float dm1 = dmin * static_cast<float>((b_lo0 >> 4)   | (((s1 >> (sh + 0)) & 0xC0u) >> 2));
                            float d2  = d    * static_cast<float>((b_lo1 & 0xFu) | (((s0 >> (sh + 8)) & 0xC0u) >> 2));
                            float dm2 = dmin * static_cast<float>((b_lo1 >> 4)   | (((s1 >> (sh + 8)) & 0xC0u) >> 2));
                            uint32_t u1 = 1u << ((2 + grp2) * 2), u2 = 2u << ((2 + grp2) * 2);
                            uint32_t qv = ql32[16 + lane];
                            int off = (2 + grp2) * 64 + l4;
                            float sl = 0.0f, xl_s = 0.0f, sh_a = 0.0f, xh_s = 0.0f;
                            #pragma unroll
                            for (int i = 0; i < 4; ++i) {
                                uint32_t by = (qv >> (i * 8)) & 0xFFu;
                                uint32_t hb = (hv >> (i * 8)) & 0xFFu;
                                float xl = sx[off + i];
                                float xh = sx[off + 32 + i];
                                sl   += static_cast<float>((by & 0xFu) + ((hb & u1) ? 16u : 0u)) * xl;
                                xl_s += xl;
                                sh_a += static_cast<float>((by >> 4)   + ((hb & u2) ? 16u : 0u)) * xh;
                                xh_s += xh;
                            }
                            res += d1 * sl - dm1 * xl_s + d2 * sh_a - dm2 * xh_s;
                        }
                        return res;
                    };
                    for (int b = 0; b < n_blocks; ++b) {
                        sx[tid] = X[b * 256 + tid];
                        it.barrier(sycl::access::fence_space::local_space);
                        if (act0) acc0 += eval_q5k(wr0, b);
                        if (act1) acc1 += eval_q5k(wr1, b);
                        it.barrier(sycl::access::fence_space::local_space);
                    }
                } else if constexpr (WType == GGML_IQ4_XS) {
                    int sub4 = lane >> 2;
                    int l4   = (lane & 3) * 4;
                    auto eval_iq4xs = [&](const uint8_t* wrow, int b) -> float {
                        const uint32_t* hdr = reinterpret_cast<const uint32_t*>(wrow + static_cast<size_t>(b) * 136);
                        uint32_t h0 = hdr[0], scales_l = hdr[1];
                        float d = f16_bits_to_f32(static_cast<uint16_t>(h0 & 0xFFFFu));
                        uint32_t scales_h = h0 >> 16;
                        const uint32_t* qs32 = hdr + 2;
                        float res = 0.0f;
                        #pragma unroll
                        for (int pass = 0; pass < 2; ++pass) {
                            int ib = pass * 4 + sub4;
                            int ls = static_cast<int>(((scales_l >> (4 * ib)) & 0xFu) | (((scales_h >> (2 * ib)) & 3u) << 4));
                            float dl = d * static_cast<float>(ls - 32);
                            uint32_t qv = qs32[pass * 16 + lane];
                            int off = ib * 32 + l4;
                            float s_acc = 0.0f;
                            #pragma unroll
                            for (int i = 0; i < 4; ++i) {
                                uint32_t by = (qv >> (i * 8)) & 0xFFu;
                                s_acc += iq4nl_val(by & 0xFu) * sx[off + i]
                                       + iq4nl_val(by >> 4)   * sx[off + 16 + i];
                            }
                            res += dl * s_acc;
                        }
                        return res;
                    };
                    for (int b = 0; b < n_blocks; ++b) {
                        sx[tid] = X[b * 256 + tid];
                        it.barrier(sycl::access::fence_space::local_space);
                        if (act0) acc0 += eval_iq4xs(wr0, b);
                        if (act1) acc1 += eval_iq4xs(wr1, b);
                        it.barrier(sycl::access::fence_space::local_space);
                    }
                } else if constexpr (WType == GGML_Q6_K) {
                    auto eval_q6k = [&](const uint8_t* wrow, int b) -> float {
                        const uint8_t* blk = wrow + static_cast<size_t>(b) * 210;
                        const uint8_t* ql = blk;
                        const uint8_t* qh = blk + 128;
                        const int8_t*  sc = reinterpret_cast<const int8_t*>(blk + 192);
                        float d = f16_bits_to_f32(rd_u16(blk + 208));
                        float res = 0.0f;
                        #pragma unroll
                        for (int half_i = 0; half_i < 2; ++half_i) {
                            const uint8_t* ql_h = ql + half_i * 64;
                            const uint8_t* qh_h = qh + half_i * 32;
                            const int8_t*  sc_h = sc + half_i * 8;
                            #pragma unroll
                            for (int p = 0; p < 2; ++p) {
                                int l = p * 16 + lane;
                                uint8_t ql0 = ql_h[l];
                                uint8_t ql1 = ql_h[l + 32];
                                uint8_t qhv = qh_h[l];
                                int off = half_i * 128 + l;
                                res += d * (
                                    static_cast<float>(sc_h[p + 0]) * static_cast<float>(static_cast<int>((ql0 & 0xF) | (((qhv >> 0) & 3) << 4)) - 32) * sx[off + 0] +
                                    static_cast<float>(sc_h[p + 2]) * static_cast<float>(static_cast<int>((ql1 & 0xF) | (((qhv >> 2) & 3) << 4)) - 32) * sx[off + 32] +
                                    static_cast<float>(sc_h[p + 4]) * static_cast<float>(static_cast<int>((ql0 >>  4) | (((qhv >> 4) & 3) << 4)) - 32) * sx[off + 64] +
                                    static_cast<float>(sc_h[p + 6]) * static_cast<float>(static_cast<int>((ql1 >>  4) | (((qhv >> 6) & 3) << 4)) - 32) * sx[off + 96]
                                );
                            }
                        }
                        return res;
                    };
                    for (int b = 0; b < n_blocks; ++b) {
                        sx[tid] = X[b * 256 + tid];
                        it.barrier(sycl::access::fence_space::local_space);
                        if (act0) acc0 += eval_q6k(wr0, b);
                        if (act1) acc1 += eval_q6k(wr1, b);
                        it.barrier(sycl::access::fence_space::local_space);
                    }
                }

                if (act0) {
                    float tot = sycl::reduce_over_group(sg, acc0, sycl::plus<float>());
                    if (lane == 0) {
                        float bv = bias ? bias[row0] : 0.0f;
                        if (add_to_y) Y[row0] += tot + bv;
                        else          Y[row0]  = tot + bv;
                    }
                }
                if (act1) {
                    float tot = sycl::reduce_over_group(sg, acc1, sycl::plus<float>());
                    if (lane == 0) {
                        float bv = bias ? bias[row0 + 1] : 0.0f;
                        if (add_to_y) Y[row0 + 1] += tot + bv;
                        else          Y[row0 + 1]  = tot + bv;
                    }
                }
            }
        );
    });
}

// -----------------------------------------------------------------------------
// Batched Prefill GEMM (M > 1): Weight-reusing SIMD16 coalesced matmul
// -----------------------------------------------------------------------------
template <uint32_t WType, int MAX_M>
inline void launch_gemm_typed(
    sycl::queue& q,
    const uint8_t* W,
    const float* X,   // [M, K]
    float* Y,         // [M, N]
    int N, int K, int M,
    const float* bias = nullptr,
    bool add_to_y = false
) {
    if constexpr (MAX_M == 1) {
        if constexpr (WType == GGML_Q4_K || WType == GGML_Q5_K || WType == GGML_IQ4_XS || WType == GGML_Q6_K) {
            launch_gemv_m1_slm_r2<WType>(q, W, X, Y, N, K, bias, add_to_y);
        } else {
            launch_gemv_m1_r4<WType>(q, W, X, Y, N, K, bias, add_to_y);
        }
        return;
    }

    const size_t row_bytes = ggml_row_bytes(WType, K);
    const int n_blocks = K / static_cast<int>(ggml_block_elems(WType));
    const int num_wgs = (N + B70_WG_ROWS - 1) / B70_WG_ROWS;

    q.parallel_for(
        sycl::nd_range<1>(num_wgs * B70_WG_ROWS * B70_SG, B70_WG_ROWS * B70_SG),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(B70_SG)]] {
            auto sg = it.get_sub_group();
            int sg_id = static_cast<int>(sg.get_group_linear_id());
            int lane  = static_cast<int>(sg.get_local_linear_id());
            int row   = static_cast<int>(it.get_group(0)) * B70_WG_ROWS + sg_id;
            if (row >= N) return;

            const uint8_t* wrow = W + static_cast<size_t>(row) * row_bytes;
            float acc[MAX_M];
            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

            if constexpr (WType == GGML_Q8_0) {
                for (int b = 0; b < n_blocks; ++b) {
                    const uint8_t* blk = wrow + static_cast<size_t>(b) * 34;
                    float d = f16_bits_to_f32(rd_u16(blk));
                    const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
                    float w0 = static_cast<float>(qs[lane]);
                    float w1 = static_cast<float>(qs[lane + 16]);
                    int k0 = b * 32 + lane;
                    for (int m = 0; m < M; ++m) {
                        const float* xm = X + static_cast<size_t>(m) * K + k0;
                        acc[m] += d * (w0 * xm[0] + w1 * xm[16]);
                    }
                }
            } else if constexpr (WType == GGML_Q4_0) {
                for (int b = 0; b < n_blocks; ++b) {
                    const uint8_t* blk = wrow + static_cast<size_t>(b) * 18;
                    float d = f16_bits_to_f32(rd_u16(blk));
                    uint8_t v = blk[2 + lane];
                    float w0 = static_cast<float>(static_cast<int>(v & 0x0F) - 8);
                    float w1 = static_cast<float>(static_cast<int>(v >> 4)   - 8);
                    int k0 = b * 32 + lane;
                    for (int m = 0; m < M; ++m) {
                        const float* xm = X + static_cast<size_t>(m) * K + k0;
                        acc[m] += d * (w0 * xm[0] + w1 * xm[16]);
                    }
                }
            } else if constexpr (WType == GGML_IQ4_NL) {
                for (int b = 0; b < n_blocks; ++b) {
                    const uint8_t* blk = wrow + static_cast<size_t>(b) * 18;
                    float d = f16_bits_to_f32(rd_u16(blk));
                    uint8_t v = blk[2 + lane];
                    float w0 = iq4nl_val(v & 0x0F);
                    float w1 = iq4nl_val(v >> 4);
                    int k0 = b * 32 + lane;
                    for (int m = 0; m < M; ++m) {
                        const float* xm = X + static_cast<size_t>(m) * K + k0;
                        acc[m] += d * (w0 * xm[0] + w1 * xm[16]);
                    }
                }
            } else if constexpr (WType == GGML_Q4_K) {
                for (int b = 0; b < n_blocks; ++b) {
                    const uint32_t* hdr = reinterpret_cast<const uint32_t*>(wrow + static_cast<size_t>(b) * 144);
                    uint32_t h0 = hdr[0], s0 = hdr[1], s1 = hdr[2], s2 = hdr[3];
                    float d    = f16_bits_to_f32(static_cast<uint16_t>(h0 & 0xFFFFu));
                    float dmin = f16_bits_to_f32(static_cast<uint16_t>(h0 >> 16));
                    const uint8_t* q = reinterpret_cast<const uint8_t*>(hdr + 4);
                    int k_base = b * 256;
                    #pragma unroll
                    for (int grp = 0; grp < 4; ++grp) {
                        uint32_t sc0, m0, sc1, m1;
                        if (grp < 2) {
                            int sh = grp * 16;
                            sc0 = (s0 >> (sh + 0)) & 63u; m0 = (s1 >> (sh + 0)) & 63u;
                            sc1 = (s0 >> (sh + 8)) & 63u; m1 = (s1 >> (sh + 8)) & 63u;
                        } else {
                            int sh = (grp - 2) * 16;
                            uint32_t b0s = (s2 >> (sh + 0)) & 0xFFu;
                            uint32_t b1s = (s2 >> (sh + 8)) & 0xFFu;
                            sc0 = (b0s & 0xFu) | (((s0 >> (sh + 0)) & 0xC0u) >> 2);
                            m0  = (b0s >> 4)   | (((s1 >> (sh + 0)) & 0xC0u) >> 2);
                            sc1 = (b1s & 0xFu) | (((s0 >> (sh + 8)) & 0xC0u) >> 2);
                            m1  = (b1s >> 4)   | (((s1 >> (sh + 8)) & 0xC0u) >> 2);
                        }
                        float d1 = d * static_cast<float>(sc0), dm1 = dmin * static_cast<float>(m0);
                        float d2 = d * static_cast<float>(sc1), dm2 = dmin * static_cast<float>(m1);
                        uint8_t b0 = q[grp * 32 + lane];
                        uint8_t b1 = q[grp * 32 + lane + 16];
                        float w0l = static_cast<float>(b0 & 0x0F), w1l = static_cast<float>(b1 & 0x0F);
                        float w0h = static_cast<float>(b0 >> 4),   w1h = static_cast<float>(b1 >> 4);
                        int k0 = k_base + grp * 64 + lane;
                        for (int m = 0; m < M; ++m) {
                            const float* xm = X + static_cast<size_t>(m) * K + k0;
                            float x0 = xm[0], x1 = xm[16], x2 = xm[32], x3 = xm[48];
                            acc[m] += d1 * (w0l * x0 + w1l * x1) - dm1 * (x0 + x1)
                                    + d2 * (w0h * x2 + w1h * x3) - dm2 * (x2 + x3);
                        }
                    }
                }
            } else if constexpr (WType == GGML_Q5_K) {
                for (int b = 0; b < n_blocks; ++b) {
                    const uint32_t* hdr = reinterpret_cast<const uint32_t*>(wrow + static_cast<size_t>(b) * 176);
                    uint32_t h0 = hdr[0], s0 = hdr[1], s1 = hdr[2], s2 = hdr[3];
                    float d    = f16_bits_to_f32(static_cast<uint16_t>(h0 & 0xFFFFu));
                    float dmin = f16_bits_to_f32(static_cast<uint16_t>(h0 >> 16));
                    const uint8_t* qh = reinterpret_cast<const uint8_t*>(hdr + 4);
                    const uint8_t* ql = qh + 32;
                    uint8_t h0b = qh[lane], h1b = qh[lane + 16];
                    int k_base = b * 256;
                    #pragma unroll
                    for (int grp = 0; grp < 4; ++grp) {
                        uint32_t sc0, m0, sc1, m1;
                        if (grp < 2) {
                            int sh = grp * 16;
                            sc0 = (s0 >> (sh + 0)) & 63u; m0 = (s1 >> (sh + 0)) & 63u;
                            sc1 = (s0 >> (sh + 8)) & 63u; m1 = (s1 >> (sh + 8)) & 63u;
                        } else {
                            int sh = (grp - 2) * 16;
                            uint32_t b0s = (s2 >> (sh + 0)) & 0xFFu;
                            uint32_t b1s = (s2 >> (sh + 8)) & 0xFFu;
                            sc0 = (b0s & 0xFu) | (((s0 >> (sh + 0)) & 0xC0u) >> 2);
                            m0  = (b0s >> 4)   | (((s1 >> (sh + 0)) & 0xC0u) >> 2);
                            sc1 = (b1s & 0xFu) | (((s0 >> (sh + 8)) & 0xC0u) >> 2);
                            m1  = (b1s >> 4)   | (((s1 >> (sh + 8)) & 0xC0u) >> 2);
                        }
                        float d1 = d * static_cast<float>(sc0), dm1 = dmin * static_cast<float>(m0);
                        float d2 = d * static_cast<float>(sc1), dm2 = dmin * static_cast<float>(m1);
                        uint8_t u1 = static_cast<uint8_t>(1u << (grp * 2));
                        uint8_t u2 = static_cast<uint8_t>(2u << (grp * 2));
                        uint8_t b0 = ql[grp * 32 + lane];
                        uint8_t b1 = ql[grp * 32 + lane + 16];
                        float w0l = static_cast<float>((b0 & 0x0F) + ((h0b & u1) ? 16 : 0));
                        float w1l = static_cast<float>((b1 & 0x0F) + ((h1b & u1) ? 16 : 0));
                        float w0h = static_cast<float>((b0 >> 4)   + ((h0b & u2) ? 16 : 0));
                        float w1h = static_cast<float>((b1 >> 4)   + ((h1b & u2) ? 16 : 0));
                        int k0 = k_base + grp * 64 + lane;
                        for (int m = 0; m < M; ++m) {
                            const float* xm = X + static_cast<size_t>(m) * K + k0;
                            float x0 = xm[0], x1 = xm[16], x2 = xm[32], x3 = xm[48];
                            acc[m] += d1 * (w0l * x0 + w1l * x1) - dm1 * (x0 + x1)
                                    + d2 * (w0h * x2 + w1h * x3) - dm2 * (x2 + x3);
                        }
                    }
                }
            } else if constexpr (WType == GGML_IQ4_XS) {
                for (int b = 0; b < n_blocks; ++b) {
                    const uint32_t* hdr = reinterpret_cast<const uint32_t*>(wrow + static_cast<size_t>(b) * 136);
                    uint32_t h0 = hdr[0], scales_l = hdr[1];
                    float d = f16_bits_to_f32(static_cast<uint16_t>(h0 & 0xFFFFu));
                    uint32_t scales_h = h0 >> 16;
                    const uint8_t* qs = reinterpret_cast<const uint8_t*>(hdr + 2);
                    int k_base = b * 256;
                    #pragma unroll
                    for (int ib = 0; ib < 8; ++ib) {
                        int ls = static_cast<int>(((scales_l >> (4 * ib)) & 0xFu) | (((scales_h >> (2 * ib)) & 3u) << 4));
                        float dl = d * static_cast<float>(ls - 32);
                        uint8_t v = qs[ib * 16 + lane];
                        float w0 = iq4nl_val(v & 0x0F);
                        float w1 = iq4nl_val(v >> 4);
                        int k0 = k_base + ib * 32 + lane;
                        for (int m = 0; m < M; ++m) {
                            const float* xm = X + static_cast<size_t>(m) * K + k0;
                            acc[m] += dl * (w0 * xm[0] + w1 * xm[16]);
                        }
                    }
                }
            } else if constexpr (WType == GGML_Q6_K) {
                for (int b = 0; b < n_blocks; ++b) {
                    const uint8_t* blk = wrow + static_cast<size_t>(b) * 210;
                    const uint8_t* ql = blk;
                    const uint8_t* qh = blk + 128;
                    const int8_t*  sc = reinterpret_cast<const int8_t*>(blk + 192);
                    float d = f16_bits_to_f32(rd_u16(blk + 208));
                    int k_base = b * 256;
                    #pragma unroll
                    for (int half_i = 0; half_i < 2; ++half_i) {
                        const uint8_t* ql_h = ql + half_i * 64;
                        const uint8_t* qh_h = qh + half_i * 32;
                        const int8_t*  sc_h = sc + half_i * 8;
                        #pragma unroll
                        for (int p = 0; p < 2; ++p) {
                            int l = p * 16 + lane;
                            uint8_t ql0 = ql_h[l];
                            uint8_t ql1 = ql_h[l + 32];
                            uint8_t qhv = qh_h[l];
                            float w1 = d * static_cast<float>(sc_h[p + 0]) * static_cast<float>(static_cast<int>((ql0 & 0xF) | (((qhv >> 0) & 3) << 4)) - 32);
                            float w2 = d * static_cast<float>(sc_h[p + 2]) * static_cast<float>(static_cast<int>((ql1 & 0xF) | (((qhv >> 2) & 3) << 4)) - 32);
                            float w3 = d * static_cast<float>(sc_h[p + 4]) * static_cast<float>(static_cast<int>((ql0 >>  4) | (((qhv >> 4) & 3) << 4)) - 32);
                            float w4 = d * static_cast<float>(sc_h[p + 6]) * static_cast<float>(static_cast<int>((ql1 >>  4) | (((qhv >> 6) & 3) << 4)) - 32);
                            int k0 = k_base + half_i * 128 + l;
                            for (int m = 0; m < M; ++m) {
                                const float* xm = X + static_cast<size_t>(m) * K + k0;
                                acc[m] += w1 * xm[0] + w2 * xm[32] + w3 * xm[64] + w4 * xm[96];
                            }
                        }
                    }
                }
            } else if constexpr (WType == GGML_F16) {
                const uint16_t* wr = reinterpret_cast<const uint16_t*>(wrow);
                for (int k = lane; k < K; k += B70_SG) {
                    float wv = f16_bits_to_f32(wr[k]);
                    for (int m = 0; m < M; ++m) acc[m] += wv * X[static_cast<size_t>(m) * K + k];
                }
            } else if constexpr (WType == GGML_BF16) {
                const uint16_t* wr = reinterpret_cast<const uint16_t*>(wrow);
                for (int k = lane; k < K; k += B70_SG) {
                    float wv = bf16_bits_to_f32(wr[k]);
                    for (int m = 0; m < M; ++m) acc[m] += wv * X[static_cast<size_t>(m) * K + k];
                }
            } else if constexpr (WType == GGML_F32) {
                const float* wr = reinterpret_cast<const float*>(wrow);
                for (int k = lane; k < K; k += B70_SG) {
                    float wv = wr[k];
                    for (int m = 0; m < M; ++m) acc[m] += wv * X[static_cast<size_t>(m) * K + k];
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
    );
}

inline void launch_gemm(
    sycl::queue& q,
    uint32_t wtype,
    const uint8_t* W,
    const float* X,
    float* Y,
    int N, int K, int M,
    const float* bias = nullptr,
    bool add_to_y = false
) {
    auto dispatch_m = [&](auto tag) {
        constexpr uint32_t T = decltype(tag)::value;
        int off = 0;
        while (off < M) {
            int rem = M - off;
            if (rem == 1) {
                launch_gemm_typed<T, 1>(q, W, X + static_cast<size_t>(off) * K, Y + static_cast<size_t>(off) * N, N, K, 1, bias, add_to_y);
                off += 1;
            } else {
                int chunk = rem > 8 ? 8 : rem;
                launch_gemm_typed<T, 8>(q, W, X + static_cast<size_t>(off) * K, Y + static_cast<size_t>(off) * N, N, K, chunk, bias, add_to_y);
                off += chunk;
            }
        }
    };
    switch (wtype) {
        case GGML_Q8_0:   dispatch_m(std::integral_constant<uint32_t, GGML_Q8_0>{});   break;
        case GGML_Q4_0:   dispatch_m(std::integral_constant<uint32_t, GGML_Q4_0>{});   break;
        case GGML_Q4_K:   dispatch_m(std::integral_constant<uint32_t, GGML_Q4_K>{});   break;
        case GGML_Q5_K:   dispatch_m(std::integral_constant<uint32_t, GGML_Q5_K>{});   break;
        case GGML_Q6_K:   dispatch_m(std::integral_constant<uint32_t, GGML_Q6_K>{});   break;
        case GGML_IQ4_NL: dispatch_m(std::integral_constant<uint32_t, GGML_IQ4_NL>{}); break;
        case GGML_IQ4_XS: dispatch_m(std::integral_constant<uint32_t, GGML_IQ4_XS>{}); break;
        case GGML_F16:    dispatch_m(std::integral_constant<uint32_t, GGML_F16>{});    break;
        case GGML_BF16:   dispatch_m(std::integral_constant<uint32_t, GGML_BF16>{});   break;
        case GGML_F32:    dispatch_m(std::integral_constant<uint32_t, GGML_F32>{});    break;
        default: throw std::runtime_error("launch_gemm unsupported type: " + std::to_string(wtype));
    }
}

// -----------------------------------------------------------------------------
// GPU Embedding Lookup (with optional scale for Gemma 4 sqrt(n_embd))
// -----------------------------------------------------------------------------
inline void launch_embed_lookup(
    sycl::queue& q,
    uint32_t wtype,
    const uint8_t* W,
    const int32_t* token_ids,
    float* out,
    int M, int embd,
    float scale = 1.0f
) {
    const size_t row_bytes = ggml_row_bytes(wtype, embd);
    const int wg = 256;
    const int blocks_per_row = (embd + wg - 1) / wg;
    q.parallel_for(
        sycl::nd_range<2>(sycl::range<2>(M, blocks_per_row * wg), sycl::range<2>(1, wg)),
        [=](sycl::nd_item<2> it) {
            int m = static_cast<int>(it.get_global_id(0));
            int k = static_cast<int>(it.get_global_id(1));
            if (m >= M || k >= embd) return;
            int tok = token_ids[m];
            const uint8_t* row = W + static_cast<size_t>(tok) * row_bytes;
            float val = 0.0f;
            if (wtype == GGML_Q8_0) {
                int b = k / 32, i = k & 31;
                const uint8_t* blk = row + static_cast<size_t>(b) * 34;
                val = f16_bits_to_f32(rd_u16(blk)) * static_cast<float>(reinterpret_cast<const int8_t*>(blk + 2)[i]);
            } else if (wtype == GGML_Q4_0) {
                int b = k / 32, i = k & 31;
                const uint8_t* blk = row + static_cast<size_t>(b) * 18;
                uint8_t byte = blk[2 + (i & 15)];
                int qv = (i < 16) ? (byte & 0x0F) - 8 : (byte >> 4) - 8;
                val = f16_bits_to_f32(rd_u16(blk)) * static_cast<float>(qv);
            } else if (wtype == GGML_Q4_K) {
                int b = k / 256, r = k & 255;
                const uint8_t* blk = row + static_cast<size_t>(b) * 144;
                float d = f16_bits_to_f32(rd_u16(blk));
                float dmin = f16_bits_to_f32(rd_u16(blk + 2));
                int grp = r / 64, sub = (r % 64) / 32, l = r & 31;
                uint8_t sc, mn;
                get_scale_min_k4(grp * 2 + sub, blk + 4, sc, mn);
                uint8_t byte = blk[16 + grp * 32 + l];
                int qv = (sub == 0) ? (byte & 0x0F) : (byte >> 4);
                val = d * static_cast<float>(sc) * static_cast<float>(qv) - dmin * static_cast<float>(mn);
            } else if (wtype == GGML_Q5_K) {
                int b = k / 256, r = k & 255;
                const uint8_t* blk = row + static_cast<size_t>(b) * 176;
                float d = f16_bits_to_f32(rd_u16(blk));
                float dmin = f16_bits_to_f32(rd_u16(blk + 2));
                int grp = r / 64, sub = (r % 64) / 32, l = r & 31;
                uint8_t sc, mn;
                get_scale_min_k4(grp * 2 + sub, blk + 4, sc, mn);
                uint8_t byte = blk[48 + grp * 32 + l];
                uint8_t hb = blk[16 + l];
                uint8_t bit = static_cast<uint8_t>(1u << (grp * 2 + sub));
                int qv = ((sub == 0) ? (byte & 0x0F) : (byte >> 4)) + ((hb & bit) ? 16 : 0);
                val = d * static_cast<float>(sc) * static_cast<float>(qv) - dmin * static_cast<float>(mn);
            } else if (wtype == GGML_Q6_K) {
                int b = k / 256, r = k & 255;
                const uint8_t* blk = row + static_cast<size_t>(b) * 210;
                int half_idx = r / 128, hr = r & 127, qpart = hr / 32, l = hr & 31;
                const uint8_t* ql = blk + half_idx * 64;
                const uint8_t* qh = blk + 128 + half_idx * 32;
                const int8_t*  sc = reinterpret_cast<const int8_t*>(blk + 192) + half_idx * 8;
                float d = f16_bits_to_f32(rd_u16(blk + 208));
                int is = l / 16, qv = 0, sci = 0;
                if (qpart == 0)      { qv = (ql[l]      & 0xF) | (((qh[l] >> 0) & 3) << 4); sci = is + 0; }
                else if (qpart == 1) { qv = (ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4); sci = is + 2; }
                else if (qpart == 2) { qv = (ql[l]      >>  4) | (((qh[l] >> 4) & 3) << 4); sci = is + 4; }
                else                 { qv = (ql[l + 32] >>  4) | (((qh[l] >> 6) & 3) << 4); sci = is + 6; }
                val = d * static_cast<float>(sc[sci]) * static_cast<float>(qv - 32);
            } else if (wtype == GGML_IQ4_NL) {
                int b = k / 32, i = k & 31;
                const uint8_t* blk = row + static_cast<size_t>(b) * 18;
                uint8_t byte = blk[2 + (i & 15)];
                int idx = (i < 16) ? (byte & 0x0F) : (byte >> 4);
                val = f16_bits_to_f32(rd_u16(blk)) * iq4nl_val(idx);
            } else if (wtype == GGML_IQ4_XS) {
                int b = k / 256, r = k & 255;
                const uint8_t* blk = row + static_cast<size_t>(b) * 136;
                float d = f16_bits_to_f32(rd_u16(blk));
                uint16_t scales_h = rd_u16(blk + 2);
                const uint8_t* scales_l = blk + 4;
                int ib = r / 32, j = r & 31;
                int ls = ((scales_l[ib / 2] >> (4 * (ib & 1))) & 0x0F) | (((scales_h >> (2 * ib)) & 3) << 4);
                float dl = d * static_cast<float>(ls - 32);
                uint8_t byte = blk[8 + ib * 16 + (j & 15)];
                int idx = (j < 16) ? (byte & 0x0F) : (byte >> 4);
                val = dl * iq4nl_val(idx);
            } else if (wtype == GGML_F16) {
                val = f16_bits_to_f32(rd_u16(row + k * 2));
            } else if (wtype == GGML_BF16) {
                val = bf16_bits_to_f32(rd_u16(row + k * 2));
            } else if (wtype == GGML_F32) {
                val = rd_f32(row + k * 4);
            }
            out[static_cast<size_t>(m) * embd + k] = val * scale;
        }
    );
}

// -----------------------------------------------------------------------------
// Deterministic GPU Argmax (single WG of 256 over vocab_size logits -> int32_t*)
// -----------------------------------------------------------------------------
inline void launch_argmax(sycl::queue& q, const float* logits, int vocab_size, int32_t* out_id) {
    constexpr int WG = 256;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> smax(WG, h);
        sycl::local_accessor<int32_t, 1> sidx(WG, h);
        h.parallel_for(sycl::nd_range<1>(WG, WG), [=](sycl::nd_item<1> it) {
            int tid = static_cast<int>(it.get_local_id(0));
            float best_v = -1e38f;
            int32_t best_i = 0;
            for (int i = tid; i < vocab_size; i += WG) {
                float v = logits[i];
                if (v > best_v) { best_v = v; best_i = i; }
            }
            smax[tid] = best_v;
            sidx[tid] = best_i;
            it.barrier(sycl::access::fence_space::local_space);
            for (int stride = WG / 2; stride > 0; stride >>= 1) {
                if (tid < stride) {
                    float ov = smax[tid + stride];
                    int32_t oi = sidx[tid + stride];
                    if (ov > smax[tid] || (ov == smax[tid] && oi < sidx[tid])) {
                        smax[tid] = ov;
                        sidx[tid] = oi;
                    }
                }
                it.barrier(sycl::access::fence_space::local_space);
            }
            if (tid == 0) out_id[0] = sidx[0];
        });
    });
}

} // namespace b70
