#pragma once
// shared/xe2_gemv.hpp — Unified High-Bandwidth Strict-IEEE Xe2 SYCL GEMV/GEMM Core:
//   1. Decode (M=1): Barrier-free Gemv1R (R=4 rows/SG) for Q8_0/Q4_0/Q5_0/IQ4_NL/NVFP4/F16/BF16/F32
//      and SLM-tiled R=2 rows/SG for 256-elem superblocks (Q4_K/Q5_K/IQ4_XS/Q6_K).
//   2. Xe2 XMX DPAS Exact-Split Prefill & Wide-Batch GEMM (M >= 8) for Q8_0 / BF16 / F16 / Q4_K / Q5_K / Q6_K:
//      uses sycl::ext::oneapi::experimental::matrix::joint_matrix (8x16 x 16x16 -> 8x16) with
//      exact 3-part FP32->BF16 split (bf16_split3, matching inkling2/src/xmx_dense.hpp bit-for-bit),
//      WG-shared double-buffered A-tile SLM, and M_TILE = 8 / 16 / 32 weight reuse.
//   3. Batched SIMD16 Weight-Reusing GEMM fallback (M=2..7 or K-quants).
//   4. Fused 3D MoE Expert GEMV/GEMM (Gate+Up+GeGLU/SwiGLU & Deterministic Weighted Down-Reduce).
//   5. GPU Embedding Lookup (with optional scale) & Deterministic Argmax.

#include "device.hpp"
#include "gguf.hpp"

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <cmath>
#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace b70 {

constexpr int B70_SG = 16;
constexpr int B70_WG_ROWS = 16;

// -----------------------------------------------------------------------------
// 1. M=1 Barrier-Free Gemv1R (R=4 rows/SG, 8 SGs = 32 rows/WG)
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
    constexpr int WG_SG = 8;
    constexpr int WG_ROWS = WG_SG * R;
    const size_t row_bytes = ggml_row_bytes(WType, K);
    const int n_blocks = K / static_cast<int>(ggml_block_elems(WType));
    const int num_wgs = (N + WG_ROWS - 1) / WG_ROWS;

    prof_emit(q.parallel_for(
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
                        acc[r] = mac(acc[r], d, static_cast<float>(qs[lane]) * x0 + static_cast<float>(qs[lane + 16]) * x1);
                    }
                }
            } else if constexpr (WType == GGML_Q4_0) {
                for (int b = 0; b < n_blocks; ++b) {
                    int k0 = b * 32 + lane;
                    float x0 = X[k0], x1 = X[k0 + 16];
                    size_t boff = static_cast<size_t>(b) * 18;
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        const uint8_t* blk = wr[r] + boff;
                        float d = f16_bits_to_f32(rd_u16(blk));
                        uint8_t v = blk[2 + lane];
                        float w0 = static_cast<float>(static_cast<int>(v & 0x0F) - 8);
                        float w1 = static_cast<float>(static_cast<int>(v >> 4)   - 8);
                        acc[r] = mac(acc[r], d, w0 * x0 + w1 * x1);
                    }
                }
            } else if constexpr (WType == GGML_Q5_0) {
                for (int b = 0; b < n_blocks; ++b) {
                    int k0 = b * 32 + lane;
                    float x0 = X[k0], x1 = X[k0 + 16];
                    size_t boff = static_cast<size_t>(b) * 22;
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        const uint8_t* blk = wr[r] + boff;
                        float d = f16_bits_to_f32(rd_u16(blk));
                        uint32_t qh = static_cast<uint32_t>(blk[2]) | (static_cast<uint32_t>(blk[3]) << 8)
                                    | (static_cast<uint32_t>(blk[4]) << 16) | (static_cast<uint32_t>(blk[5]) << 24);
                        uint8_t v = blk[6 + lane];
                        int xh0 = static_cast<int>(((qh >> lane) << 4) & 0x10u);
                        int xh1 = static_cast<int>((qh >> (lane + 12)) & 0x10u);
                        float w0 = static_cast<float>(((v & 0x0F) | xh0) - 16);
                        float w1 = static_cast<float>(((v >> 4)   | xh1) - 16);
                        acc[r] = mac(acc[r], d, w0 * x0 + w1 * x1);
                    }
                }
            } else if constexpr (WType == GGML_IQ4_NL) {
                for (int b = 0; b < n_blocks; ++b) {
                    int k0 = b * 32 + lane;
                    float x0 = X[k0], x1 = X[k0 + 16];
                    size_t boff = static_cast<size_t>(b) * 18;
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        const uint8_t* blk = wr[r] + boff;
                        float d = f16_bits_to_f32(rd_u16(blk));
                        uint8_t v = blk[2 + lane];
                        acc[r] = mac(acc[r], d, iq4nl_val(v & 0x0F) * x0 + iq4nl_val(v >> 4) * x1);
                    }
                }
            } else if constexpr (WType == GGML_NVFP4) {
                // 64 elems/block = 4 sub-blocks of 16; 16 lanes each handle 4 elems (sub=0..3, j=lane&7)
                int s0 = (lane >> 3);     // 0 or 1
                int j  = (lane & 7);
                for (int b = 0; b < n_blocks; ++b) {
                    int kbase = b * 64;
                    float xa0 = X[kbase + s0 * 16 + j],       xb0 = X[kbase + s0 * 16 + 8 + j];
                    float xa1 = X[kbase + (s0 + 2) * 16 + j], xb1 = X[kbase + (s0 + 2) * 16 + 8 + j];
                    size_t boff = static_cast<size_t>(b) * 36;
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        const uint8_t* blk = wr[r] + boff;
                        float d0 = ue4m3_to_f32(blk[s0]);
                        float d1 = ue4m3_to_f32(blk[s0 + 2]);
                        uint8_t q0 = blk[4 + s0 * 8 + j];
                        uint8_t q1 = blk[4 + (s0 + 2) * 8 + j];
                        acc[r] = mac(acc[r], d0, nvfp4_val(q0 & 0x0F) * xa0 + nvfp4_val(q0 >> 4) * xb0);
                        acc[r] = mac(acc[r], d1, nvfp4_val(q1 & 0x0F) * xa1 + nvfp4_val(q1 >> 4) * xb1);
                    }
                }
            } else if constexpr (WType == GGML_F16) {
                for (int k = lane; k < K; k += B70_SG) {
                    float xv = X[k];
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        const uint16_t* wp = reinterpret_cast<const uint16_t*>(wr[r]);
                        acc[r] = mac(acc[r], f16_bits_to_f32(wp[k]), xv);
                    }
                }
            } else if constexpr (WType == GGML_BF16) {
                for (int k = lane; k < K; k += B70_SG) {
                    float xv = X[k];
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        const uint16_t* wp = reinterpret_cast<const uint16_t*>(wr[r]);
                        acc[r] = mac(acc[r], bf16_bits_to_f32(wp[k]), xv);
                    }
                }
            } else if constexpr (WType == GGML_F32) {
                for (int k = lane; k < K; k += B70_SG) {
                    float xv = X[k];
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        const float* wp = reinterpret_cast<const float*>(wr[r]);
                        acc[r] = mac(acc[r], wp[k], xv);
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
    ));
}

// -----------------------------------------------------------------------------
// 2. M=1 SLM-Tiled GemvR2 (R=2 rows/SG, 16 SGs = 32 rows/WG) for 256-elem superblocks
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
    constexpr int WG_SG = 16;
    constexpr int WG_ROWS = WG_SG * R;
    constexpr int WG_SIZE = WG_SG * B70_SG;
    const size_t row_bytes = ggml_row_bytes(WType, K);
    const int n_blocks = K / static_cast<int>(ggml_block_elems(WType));
    const int num_wgs = (N + WG_ROWS - 1) / WG_ROWS;

    prof_emit(q.submit([&](sycl::handler& h) {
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
                    int grp2 = lane >> 3, l4 = (lane & 7) * 4, sh = grp2 * 16;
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
                                float xl = sx[off + i], xh = sx[off + 32 + i];
                                sl += static_cast<float>(by & 0xFu) * xl; xl_s += xl;
                                sh_a += static_cast<float>(by >> 4) * xh; xh_s += xh;
                            }
                            res += d1 * sl - dm1 * xl_s + d2 * sh_a - dm2 * xh_s;
                        }
                        {
                            uint32_t b_lo0 = (s2 >> (sh + 0)) & 0xFFu, b_lo1 = (s2 >> (sh + 8)) & 0xFFu;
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
                                float xl = sx[off + i], xh = sx[off + 32 + i];
                                sl += static_cast<float>(by & 0xFu) * xl; xl_s += xl;
                                sh_a += static_cast<float>(by >> 4) * xh; xh_s += xh;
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
                    int grp2 = lane >> 3, l4 = (lane & 7) * 4, sh = grp2 * 16;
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
                                uint32_t by = (qv >> (i * 8)) & 0xFFu, hb = (hv >> (i * 8)) & 0xFFu;
                                float xl = sx[off + i], xh = sx[off + 32 + i];
                                sl += static_cast<float>((by & 0xFu) + ((hb & u1) ? 16u : 0u)) * xl; xl_s += xl;
                                sh_a += static_cast<float>((by >> 4) + ((hb & u2) ? 16u : 0u)) * xh; xh_s += xh;
                            }
                            res += d1 * sl - dm1 * xl_s + d2 * sh_a - dm2 * xh_s;
                        }
                        {
                            uint32_t b_lo0 = (s2 >> (sh + 0)) & 0xFFu, b_lo1 = (s2 >> (sh + 8)) & 0xFFu;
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
                                uint32_t by = (qv >> (i * 8)) & 0xFFu, hb = (hv >> (i * 8)) & 0xFFu;
                                float xl = sx[off + i], xh = sx[off + 32 + i];
                                sl += static_cast<float>((by & 0xFu) + ((hb & u1) ? 16u : 0u)) * xl; xl_s += xl;
                                sh_a += static_cast<float>((by >> 4) + ((hb & u2) ? 16u : 0u)) * xh; xh_s += xh;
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
                    int sub4 = lane >> 2, l4 = (lane & 3) * 4;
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
                                s_acc += iq4nl_val(by & 0xFu) * sx[off + i] + iq4nl_val(by >> 4) * sx[off + 16 + i];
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
                        const uint8_t* ql = blk, *qh = blk + 128;
                        const int8_t*  sc = reinterpret_cast<const int8_t*>(blk + 192);
                        float d = f16_bits_to_f32(rd_u16(blk + 208));
                        float res = 0.0f;
                        #pragma unroll
                        for (int half_i = 0; half_i < 2; ++half_i) {
                            const uint8_t* ql_h = ql + half_i * 64, *qh_h = qh + half_i * 32;
                            const int8_t*  sc_h = sc + half_i * 8;
                            #pragma unroll
                            for (int p = 0; p < 2; ++p) {
                                int l = p * 16 + lane;
                                uint8_t ql0 = ql_h[l], ql1 = ql_h[l + 32], qhv = qh_h[l];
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
                        if (add_to_y) Y[row0] += tot + bv; else Y[row0] = tot + bv;
                    }
                }
                if (act1) {
                    float tot = sycl::reduce_over_group(sg, acc1, sycl::plus<float>());
                    if (lane == 0) {
                        float bv = bias ? bias[row0 + 1] : 0.0f;
                        if (add_to_y) Y[row0 + 1] += tot + bv; else Y[row0 + 1] = tot + bv;
                    }
                }
            }
        );
    }));
}

// -----------------------------------------------------------------------------
// 3. Xe2 XMX DPAS Exact-Split Prefill & Wide-Batch GEMM
//    Supports Q8_0 / BF16 / F16 (K % 32 == 0) AND Q4_K / Q5_K / Q6_K (K % 256 == 0).
//    Matches inkling2/src/xmx_dense.hpp exact 3-part FP32->BF16 split (a + b + c == x).
//    Architecture:
//      - 1-pass launch_xmx_split_x() splits X[M, K] into L2-resident P[3][Mpad][K] (bf16,
//        pitch=K >= 64B so Xe2 HW 2D block loads fire!) + transposed SX_T[K/32][Mpad] for
//        affine Q4_K/Q5_K dmin subtraction.
//      - Zero SLM and zero barriers in the K-loop: MatB is unpacked directly in registers
//        via vectorized 16B loads (4B-aligned pair loads for Q8_0, a2-aligned u4 for Q6_K).
//      - Batched 2D-block-loads of MatA[0..MT-1] followed by interleaved part-outer DPAS
//        across M_TILE = MT * 8 tokens (MT = 1/2/4 -> 8/16/32 tokens/WG), 0 spills at grf_size<256>.
// -----------------------------------------------------------------------------
struct XmxScratchPool {
    struct Entry {
        sycl::device dev;
        sycl::context ctx;
        sycl::queue q;
        sycl::ext::oneapi::bfloat16* p_buf = nullptr;
        size_t p_cap = 0;
        float* sx_buf = nullptr;
        size_t sx_cap = 0;
    };
    std::mutex mu;
    std::vector<Entry> entries;

    ~XmxScratchPool() {
        for (auto& e : entries) {
            try { e.q.wait(); } catch (...) {}
            if (e.p_buf)  { try { sycl::free(e.p_buf,  e.ctx); } catch (...) {} }
            if (e.sx_buf) { try { sycl::free(e.sx_buf, e.ctx); } catch (...) {} }
        }
    }

    void acquire(sycl::queue& q, size_t need_p_elems, size_t need_sx_elems,
                 sycl::ext::oneapi::bfloat16*& out_p, float*& out_sx) {
        std::lock_guard<std::mutex> lk(mu);
        sycl::device dev = q.get_device();
        sycl::context ctx = q.get_context();
        Entry* found = nullptr;
        for (auto& e : entries) {
            if (e.dev == dev) { found = &e; break; }
        }
        if (!found) {
            entries.push_back(Entry{dev, ctx, q, nullptr, 0, nullptr, 0});
            found = &entries.back();
        } else if (found->ctx != ctx) {
            // New SYCL context on same device: release old context's scratch cleanly
            try { found->q.wait(); } catch (...) {}
            if (found->p_buf)  sycl::free(found->p_buf,  found->ctx);
            if (found->sx_buf) sycl::free(found->sx_buf, found->ctx);
            found->ctx = ctx;
            found->q = q;
            found->p_buf = nullptr;  found->p_cap = 0;
            found->sx_buf = nullptr; found->sx_cap = 0;
        }
        if (need_p_elems > found->p_cap) {
            if (found->p_buf) { q.wait(); sycl::free(found->p_buf, ctx); found->p_buf = nullptr; found->p_cap = 0; }
            size_t cap = need_p_elems;
            found->p_buf = sycl::malloc_device<sycl::ext::oneapi::bfloat16>(cap, dev, ctx);
            if (!found->p_buf) throw std::runtime_error("XmxScratchPool: failed to allocate P scratch");
            found->p_cap = cap;
        }
        if (need_sx_elems > found->sx_cap) {
            if (found->sx_buf) { q.wait(); sycl::free(found->sx_buf, ctx); found->sx_buf = nullptr; found->sx_cap = 0; }
            size_t cap = need_sx_elems;
            found->sx_buf = sycl::malloc_device<float>(cap, dev, ctx);
            if (!found->sx_buf) throw std::runtime_error("XmxScratchPool: failed to allocate SX scratch");
            found->sx_cap = cap;
        }
        out_p  = found->p_buf;
        out_sx = found->sx_buf;
    }
};

inline XmxScratchPool& xmx_scratch_pool() {
    static XmxScratchPool pool;
    return pool;
}

inline void launch_xmx_split_x(
    sycl::queue& q,
    const float* X,
    sycl::ext::oneapi::bfloat16* P,
    float* SX_T,
    int M, int Mpad, int K
) {
    const int n_blk32 = K / 32;
    const size_t plane = static_cast<size_t>(Mpad) * K;
    const int total_sg = Mpad * n_blk32;
    constexpr int WG_SG = 16;
    const int num_wgs = (total_sg + WG_SG - 1) / WG_SG;
    prof_emit(q.parallel_for(
        sycl::nd_range<1>(num_wgs * WG_SG * B70_SG, WG_SG * B70_SG),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(B70_SG)]] {
            auto sg = it.get_sub_group();
            int sg_id = static_cast<int>(it.get_group(0)) * WG_SG + static_cast<int>(sg.get_group_linear_id());
            if (sg_id >= total_sg) return;
            int lane = static_cast<int>(sg.get_local_linear_id());
            int m = sg_id / n_blk32;
            int b = sg_id % n_blk32;
            int k0 = b * 32;
            float v0 = 0.0f, v1 = 0.0f;
            if (m < M) {
                const float* xm = X + static_cast<size_t>(m) * K + k0;
                v0 = xm[lane];
                v1 = xm[16 + lane];
            }
            uint16_t a0, a1, a2, b0, b1, b2;
            bf16_split3(v0, a0, a1, a2);
            bf16_split3(v1, b0, b1, b2);
            size_t off = static_cast<size_t>(m) * K + k0 + lane;
            using bf = sycl::ext::oneapi::bfloat16;
            P[0 * plane + off]      = sycl::bit_cast<bf>(a0);
            P[1 * plane + off]      = sycl::bit_cast<bf>(a1);
            P[2 * plane + off]      = sycl::bit_cast<bf>(a2);
            P[0 * plane + off + 16] = sycl::bit_cast<bf>(b0);
            P[1 * plane + off + 16] = sycl::bit_cast<bf>(b1);
            P[2 * plane + off + 16] = sycl::bit_cast<bf>(b2);
            if (SX_T) {
                float sx = sycl::reduce_over_group(sg, v0 + v1, sycl::plus<float>());
                if (lane == 0) SX_T[static_cast<size_t>(b) * Mpad + m] = sx;
            }
        }
    ));
}

template <uint32_t WType, int MT>
struct XmxExactGemmKernel {
    static constexpr int SG = 16;
    static constexpr int NSG = 8;          // 8 subgroups/WG -> 8 x 16 = 128 output rows per WG
    static constexpr int M_TILE = MT * 8;  // 8, 16, or 32 tokens per WG
    static constexpr bool HAS_DMIN = (WType == GGML_Q4_K || WType == GGML_Q5_K);

    const uint8_t* W;
    const sycl::ext::oneapi::bfloat16* P;
    const float* SX_T;
    float* Y;
    const float* bias;
    size_t row_bytes;
    size_t plane;
    int N, K, M, Mpad;
    bool add_to_y;
    sycl::local_accessor<float, 1> c_slm;  // NSG * 128 f32 (4 KB/WG, epilogue fallback only)

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<256>,
            sycl::ext::oneapi::experimental::sub_group_size<16>
        };
    }

    static inline uint16_t int_to_bf16(int v) {
        return static_cast<uint16_t>(sycl::bit_cast<uint32_t>(static_cast<float>(v)) >> 16);
    }

    template <int I, int Lim, typename Fn>
    static inline void for_const(Fn&& fn) {
        if constexpr (I < Lim) {
            fn(std::integral_constant<int, I>{});
            for_const<I + 1, Lim>(fn);
        }
    }

    // 4-byte-aligned 16-byte load for 2-byte-aligned addresses where +18 bytes are valid (Q6_K ql/qh)
    static inline sycl::uint4 load16_a2(const uint8_t* ptr) {
        uintptr_t a = reinterpret_cast<uintptr_t>(ptr);
        const uint32_t* p4 = reinterpret_cast<const uint32_t*>(a & ~uintptr_t(3));
        if ((a & 2u) == 0u) {
            return sycl::uint4(p4[0], p4[1], p4[2], p4[3]);
        } else {
            uint32_t w0 = p4[0], w1 = p4[1], w2 = p4[2], w3 = p4[3], w4 = p4[4];
            return sycl::uint4((w0 >> 16) | (w1 << 16), (w1 >> 16) | (w2 << 16),
                               (w2 >> 16) | (w3 << 16), (w3 >> 16) | (w4 << 16));
        }
    }

    void operator()(sycl::nd_item<2> it) const {
        namespace jm = sycl::ext::oneapi::experimental::matrix;
        using bf = sycl::ext::oneapi::bfloat16;
        using MatA = jm::joint_matrix<sycl::sub_group, bf, jm::use::a, 8, 16, jm::layout::row_major>;
        using MatB = jm::joint_matrix<sycl::sub_group, bf, jm::use::b, 16, 16, jm::layout::ext_intel_packed>;
        using MatC = jm::joint_matrix<sycl::sub_group, float, jm::use::accumulator, 8, 16>;

        auto sg = it.get_sub_group();
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane  = static_cast<int>(sg.get_local_linear_id());
        const int m0    = static_cast<int>(it.get_group(0)) * M_TILE;
        const int n0    = (static_cast<int>(it.get_group(1)) * NSG + sg_id) * 16;
        if (n0 >= N || m0 >= M) return;

        const bool col_valid = (n0 + lane < N);
        const int row_n = col_valid ? (n0 + lane) : (N - 1);
        const uint8_t* wrow = W + static_cast<size_t>(row_n) * row_bytes;
        auto gp = [](const bf* p) {
            return sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(p);
        };
        const bf* Pm = P + static_cast<size_t>(m0) * K;

        // Named scalar joint_matrix accumulators (SPIR-V forbids arrays/GEPs on CooperativeMatrixKHR)
        MatC tot0, tot1, tot2, tot3;
        auto get_tot = [&](auto idx) -> MatC& {
            constexpr int I = decltype(idx)::value;
            if constexpr (I == 0) return tot0;
            else if constexpr (I == 1) return tot1;
            else if constexpr (I == 2) return tot2;
            else return tot3;
        };
        for_const<0, MT>([&](auto mt_c) { jm::joint_matrix_fill(sg, get_tot(mt_c), 0.0f); });

        // Build MatB 100% in registers (zero b_slm, zero subgroup barriers!)
        MatB mb;
        jm::joint_matrix_fill(sg, mb, sycl::bit_cast<bf>(uint16_t(0)));

        // Batched 2D-block-load of a0..a{MT-1} per part, then interleaved DPAS (zero RAW stalls!)
        auto dpas_step = [&](int k_off, auto& get_c, const MatC& cz, bool is_first) {
            MatA a0, a1, a2, a3;
            auto get_a = [&](auto idx) -> MatA& {
                constexpr int I = decltype(idx)::value;
                if constexpr (I == 0) return a0;
                else if constexpr (I == 1) return a1;
                else if constexpr (I == 2) return a2;
                else return a3;
            };
            // Part 0
            for_const<0, MT>([&](auto m_c) {
                jm::joint_matrix_load(sg, get_a(m_c), gp(Pm + static_cast<size_t>(decltype(m_c)::value * 8) * K + k_off), K);
            });
            for_const<0, MT>([&](auto m_c) {
                MatC& cm = get_c(m_c);
                if (is_first) jm::joint_matrix_mad(sg, cm, get_a(m_c), mb, cz);
                else          jm::joint_matrix_mad(sg, cm, get_a(m_c), mb, cm);
            });
            // Part 1
            for_const<0, MT>([&](auto m_c) {
                jm::joint_matrix_load(sg, get_a(m_c), gp(Pm + plane + static_cast<size_t>(decltype(m_c)::value * 8) * K + k_off), K);
            });
            for_const<0, MT>([&](auto m_c) {
                MatC& cm = get_c(m_c);
                jm::joint_matrix_mad(sg, cm, get_a(m_c), mb, cm);
            });
            // Part 2
            for_const<0, MT>([&](auto m_c) {
                jm::joint_matrix_load(sg, get_a(m_c), gp(Pm + 2 * plane + static_cast<size_t>(decltype(m_c)::value * 8) * K + k_off), K);
            });
            for_const<0, MT>([&](auto m_c) {
                MatC& cm = get_c(m_c);
                jm::joint_matrix_mad(sg, cm, get_a(m_c), mb, cm);
            });
        };

        if constexpr (WType == GGML_Q8_0) {
            MatC c0, c1, c2, c3, cz;
            jm::joint_matrix_fill(sg, cz, 0.0f);
            auto get_c = [&](auto idx) -> MatC& {
                constexpr int I = decltype(idx)::value;
                if constexpr (I == 0) return c0; else if constexpr (I == 1) return c1;
                else if constexpr (I == 2) return c2; else return c3;
            };
            const int n_blocks = K / 32;
            const bool fast_pair = ((row_bytes & 3u) == 0u) && ((n_blocks & 1) == 0)
                                && ((reinterpret_cast<uintptr_t>(W) & 3u) == 0u);
            if (fast_pair) {
                // Process 2 blocks (68 bytes = 17 u32, strictly 4-byte aligned!) per iter
                for (int b = 0; b < n_blocks; b += 2) {
                    const uint32_t* p = reinterpret_cast<const uint32_t*>(wrow + static_cast<size_t>(b / 2) * 68);
                    const uint32_t w0 = p[0], w1 = p[1], w2 = p[2], w3 = p[3], w4 = p[4];
                    const uint32_t w5 = p[5], w6 = p[6], w7 = p[7], w8 = p[8];
                    const float d0 = f16_bits_to_f32(static_cast<uint16_t>(w0 & 0xFFFFu));
                    const uint32_t u0[4] = {(w0 >> 16) | (w1 << 16), (w1 >> 16) | (w2 << 16),
                                            (w2 >> 16) | (w3 << 16), (w3 >> 16) | (w4 << 16)};
                    const uint32_t u1[4] = {(w4 >> 16) | (w5 << 16), (w5 >> 16) | (w6 << 16),
                                            (w6 >> 16) | (w7 << 16), (w7 >> 16) | (w8 << 16)};
                    uint16_t bv[16];
                    #pragma unroll
                    for (int e = 0; e < 16; ++e)
                        bv[e] = int_to_bf16(static_cast<int>(static_cast<int8_t>((u0[e >> 2] >> ((e & 3) * 8)) & 0xFFu)));
                    int ei = 0;
                    jm::joint_matrix_apply(sg, mb, [&](bf& x) { x = sycl::bit_cast<bf>(bv[ei++]); });
                    dpas_step(b * 32 + 0, get_c, cz, true);

                    #pragma unroll
                    for (int e = 0; e < 16; ++e)
                        bv[e] = int_to_bf16(static_cast<int>(static_cast<int8_t>((u1[e >> 2] >> ((e & 3) * 8)) & 0xFFu)));
                    ei = 0;
                    jm::joint_matrix_apply(sg, mb, [&](bf& x) { x = sycl::bit_cast<bf>(bv[ei++]); });
                    dpas_step(b * 32 + 16, get_c, cz, false);

                    for_const<0, MT>([&](auto m_c) {
                        jm::joint_matrix_apply(sg, get_tot(m_c), get_c(m_c), [=](float& x, float& y) { x = sycl::fma(d0, y, x); });
                    });

                    // Block 1: d1 = hi16(w8), qs1 = p[9..16] (direct 4B-aligned!)
                    const float d1 = f16_bits_to_f32(static_cast<uint16_t>(w8 >> 16));
                    const uint32_t v0[4] = {p[9],  p[10], p[11], p[12]};
                    const uint32_t v1[4] = {p[13], p[14], p[15], p[16]};
                    #pragma unroll
                    for (int e = 0; e < 16; ++e)
                        bv[e] = int_to_bf16(static_cast<int>(static_cast<int8_t>((v0[e >> 2] >> ((e & 3) * 8)) & 0xFFu)));
                    ei = 0;
                    jm::joint_matrix_apply(sg, mb, [&](bf& x) { x = sycl::bit_cast<bf>(bv[ei++]); });
                    dpas_step((b + 1) * 32 + 0, get_c, cz, true);

                    #pragma unroll
                    for (int e = 0; e < 16; ++e)
                        bv[e] = int_to_bf16(static_cast<int>(static_cast<int8_t>((v1[e >> 2] >> ((e & 3) * 8)) & 0xFFu)));
                    ei = 0;
                    jm::joint_matrix_apply(sg, mb, [&](bf& x) { x = sycl::bit_cast<bf>(bv[ei++]); });
                    dpas_step((b + 1) * 32 + 16, get_c, cz, false);

                    for_const<0, MT>([&](auto m_c) {
                        jm::joint_matrix_apply(sg, get_tot(m_c), get_c(m_c), [=](float& x, float& y) { x = sycl::fma(d1, y, x); });
                    });
                }
            } else {
                // Safe 2-byte-aligned fallback for odd K/32
                for (int b = 0; b < n_blocks; ++b) {
                    const uint8_t* blk = wrow + static_cast<size_t>(b) * 34;
                    const float d_lane = f16_bits_to_f32(rd_u16(blk));
                    #pragma unroll
                    for (int step = 0; step < 2; ++step) {
                        const uint16_t* q16 = reinterpret_cast<const uint16_t*>(blk + 2 + step * 16);
                        uint16_t bv[16];
                        #pragma unroll
                        for (int p = 0; p < 8; ++p) {
                            uint16_t pair = q16[p];
                            bv[2 * p + 0] = int_to_bf16(static_cast<int>(static_cast<int8_t>(pair & 0xFFu)));
                            bv[2 * p + 1] = int_to_bf16(static_cast<int>(static_cast<int8_t>(pair >> 8)));
                        }
                        int ei = 0;
                        jm::joint_matrix_apply(sg, mb, [&](bf& x) { x = sycl::bit_cast<bf>(bv[ei++]); });
                        dpas_step(b * 32 + step * 16, get_c, cz, step == 0);
                    }
                    for_const<0, MT>([&](auto m_c) {
                        jm::joint_matrix_apply(sg, get_tot(m_c), get_c(m_c), [=](float& x, float& y) { x = sycl::fma(d_lane, y, x); });
                    });
                }
            }
        } else if constexpr (WType == GGML_Q4_K || WType == GGML_Q5_K) {
            MatC c0, c1, c2, c3, cz;
            jm::joint_matrix_fill(sg, cz, 0.0f);
            auto get_c = [&](auto idx) -> MatC& {
                constexpr int I = decltype(idx)::value;
                if constexpr (I == 0) return c0; else if constexpr (I == 1) return c1;
                else if constexpr (I == 2) return c2; else return c3;
            };
            constexpr size_t BLK_BYTES = (WType == GGML_Q4_K) ? 144 : 176;
            constexpr size_t QOFF      = (WType == GGML_Q4_K) ? 16  : 48;
            const int n_blocks = K / 256;

            for (int b = 0; b < n_blocks; ++b) {
                const uint8_t* blk = wrow + static_cast<size_t>(b) * BLK_BYTES;
                sycl::uint4 hv = *reinterpret_cast<const sycl::uint4*>(blk);
                const float d    = f16_bits_to_f32(static_cast<uint16_t>(hv.x() & 0xFFFFu));
                const float dmin = f16_bits_to_f32(static_cast<uint16_t>(hv.x() >> 16));
                const uint32_t s0 = hv.y(), s1 = hv.z(), s2 = hv.w();

                sycl::uint4 qha, qhb;
                if constexpr (WType == GGML_Q5_K) {
                    const sycl::uint4* qhp = reinterpret_cast<const sycl::uint4*>(blk + 16);
                    qha = qhp[0]; qhb = qhp[1];
                }

                // Compact non-unrolled grp/sub loops -> fits cleanly in Xe2 I-cache, 0 spills!
                for (int grp = 0; grp < 4; ++grp) {
                    uint32_t sc0, mn0, sc1, mn1;
                    if (grp < 2) {
                        int sh = grp * 16;
                        sc0 = (s0 >> (sh + 0)) & 63u; mn0 = (s1 >> (sh + 0)) & 63u;
                        sc1 = (s0 >> (sh + 8)) & 63u; mn1 = (s1 >> (sh + 8)) & 63u;
                    } else {
                        int sh = (grp - 2) * 16;
                        uint32_t b0s = (s2 >> (sh + 0)) & 0xFFu, b1s = (s2 >> (sh + 8)) & 0xFFu;
                        sc0 = (b0s & 0xFu) | (((s0 >> (sh + 0)) & 0xC0u) >> 2);
                        mn0 = (b0s >> 4)   | (((s1 >> (sh + 0)) & 0xC0u) >> 2);
                        sc1 = (b1s & 0xFu) | (((s0 >> (sh + 8)) & 0xC0u) >> 2);
                        mn1 = (b1s >> 4)   | (((s1 >> (sh + 8)) & 0xC0u) >> 2);
                    }
                    const float d1 = d * static_cast<float>(sc0), dm1 = dmin * static_cast<float>(mn0);
                    const float d2 = d * static_cast<float>(sc1), dm2 = dmin * static_cast<float>(mn1);
                    const sycl::uint4* qp = reinterpret_cast<const sycl::uint4*>(blk + QOFF + grp * 32);
                    const sycl::uint4 qa = qp[0], qb = qp[1];

                    for (int sub = 0; sub < 2; ++sub) {
                        const int sh = sub * 4;
                        const int sb = grp * 2 + sub;
                        const int blk32 = b * 8 + sb;
                        const float d_sub  = (sub == 0) ? d1  : d2;
                        const float dm_sub = (sub == 0) ? dm1 : dm2;

                        #pragma unroll
                        for (int step = 0; step < 2; ++step) {
                            sycl::uint4 qv = (step == 0) ? qa : qb;
                            const uint32_t u[4] = {qv.x(), qv.y(), qv.z(), qv.w()};
                            uint32_t h[4] = {0, 0, 0, 0};
                            if constexpr (WType == GGML_Q5_K) {
                                sycl::uint4 hqv = (step == 0) ? qha : qhb;
                                h[0] = hqv.x(); h[1] = hqv.y(); h[2] = hqv.z(); h[3] = hqv.w();
                            }
                            uint16_t bv[16];
                            #pragma unroll
                            for (int e = 0; e < 16; ++e) {
                                uint32_t q = (u[e >> 2] >> ((e & 3) * 8 + sh)) & 0xFu;
                                if constexpr (WType == GGML_Q5_K) q |= ((h[e >> 2] >> ((e & 3) * 8 + sb)) & 1u) << 4;
                                bv[e] = int_to_bf16(static_cast<int>(q));
                            }
                            int ei = 0;
                            jm::joint_matrix_apply(sg, mb, [&](bf& x) { x = sycl::bit_cast<bf>(bv[ei++]); });

                            dpas_step(blk32 * 32 + step * 16, get_c, cz, step == 0);
                        }

                        const float* sx_p = SX_T + static_cast<size_t>(blk32) * Mpad + m0;
                        for_const<0, MT>([&](auto m_c) {
                            constexpr int mt = decltype(m_c)::value;
                            const float* sp = sx_p + mt * 8;
                            int e = 0;
                            jm::joint_matrix_apply(sg, get_tot(m_c), get_c(m_c), [&](float& x, float& y) {
                                x = sycl::fma(d_sub, y, sycl::fma(-dm_sub, sp[e++], x));
                            });
                        });
                    }
                }
            }
        } else if constexpr (WType == GGML_Q6_K) {
            MatC c0, c1, c2, c3, cz;
            jm::joint_matrix_fill(sg, cz, 0.0f);
            auto get_c = [&](auto idx) -> MatC& {
                constexpr int I = decltype(idx)::value;
                if constexpr (I == 0) return c0; else if constexpr (I == 1) return c1;
                else if constexpr (I == 2) return c2; else return c3;
            };
            const int n_blocks = K / 256;

            for (int b = 0; b < n_blocks; ++b) {
                const uint8_t* blk = wrow + static_cast<size_t>(b) * 210;
                const uint8_t* ql = blk;
                const uint8_t* qh = blk + 128;
                const int8_t*  sc = reinterpret_cast<const int8_t*>(blk + 192);
                const float d = f16_bits_to_f32(rd_u16(blk + 208));

                for (int half_i = 0; half_i < 2; ++half_i) {
                    for (int qpart = 0; qpart < 4; ++qpart) {
                        const int ql_shift = (qpart >= 2) ? 4 : 0;
                        const int qh_shift = qpart * 2;
                        #pragma unroll
                        for (int is = 0; is < 2; ++is) {
                            sycl::uint4 lv4 = load16_a2(ql + half_i * 64 + (qpart & 1) * 32 + is * 16);
                            sycl::uint4 hv4 = load16_a2(qh + half_i * 32 + is * 16);
                            const uint32_t lv[4] = {lv4.x(), lv4.y(), lv4.z(), lv4.w()};
                            const uint32_t hv[4] = {hv4.x(), hv4.y(), hv4.z(), hv4.w()};
                            const float d_step = d * static_cast<float>(sc[half_i * 8 + qpart * 2 + is]);
                            uint16_t bv[16];
                            #pragma unroll
                            for (int e = 0; e < 16; ++e) {
                                int sh = (e & 3) * 8;
                                int q = static_cast<int>(((lv[e >> 2] >> (sh + ql_shift)) & 0xFu)
                                                       | (((hv[e >> 2] >> (sh + qh_shift)) & 3u) << 4)) - 32;
                                bv[e] = int_to_bf16(q);
                            }
                            int ei = 0;
                            jm::joint_matrix_apply(sg, mb, [&](bf& x) { x = sycl::bit_cast<bf>(bv[ei++]); });
                            dpas_step(b * 256 + half_i * 128 + qpart * 32 + is * 16, get_c, cz, true);
                            for_const<0, MT>([&](auto m_c) {
                                jm::joint_matrix_apply(sg, get_tot(m_c), get_c(m_c), [=](float& x, float& y) { x = sycl::fma(d_step, y, x); });
                            });
                        }
                    }
                }
            }
        } else {
            // BF16 or F16: 16-elem K steps, vectorized 16B loads
            const int n_steps = K / 16;
            const sycl::uint4* w4 = reinterpret_cast<const sycl::uint4*>(wrow);
            MatC dummy;
            for (int st = 0; st < n_steps; ++st) {
                sycl::uint4 v0 = w4[st * 2 + 0], v1 = w4[st * 2 + 1];
                const uint32_t raw[8] = {v0.x(), v0.y(), v0.z(), v0.w(), v1.x(), v1.y(), v1.z(), v1.w()};
                uint16_t bv[16];
                #pragma unroll
                for (int p = 0; p < 8; ++p) {
                    if constexpr (WType == GGML_BF16) {
                        bv[2 * p + 0] = static_cast<uint16_t>(raw[p] & 0xFFFFu);
                        bv[2 * p + 1] = static_cast<uint16_t>(raw[p] >> 16);
                    } else {
                        bv[2 * p + 0] = bf_rn(f16_bits_to_f32(static_cast<uint16_t>(raw[p] & 0xFFFFu)));
                        bv[2 * p + 1] = bf_rn(f16_bits_to_f32(static_cast<uint16_t>(raw[p] >> 16)));
                    }
                }
                int ei = 0;
                jm::joint_matrix_apply(sg, mb, [&](bf& x) { x = sycl::bit_cast<bf>(bv[ei++]); });
                dpas_step(st * 16, get_tot, dummy, false);
            }
        }

        // Fast direct 2D global store when full 8x16 tile & aligned pitch & no bias/add, else SLM epilogue
        const bool fast_store = (!bias && !add_to_y && (n0 + 16 <= N) && ((N & 15) == 0));
        auto c_ptr = c_slm.template get_multi_ptr<sycl::access::decorated::no>() + static_cast<size_t>(sg_id) * 128;
        float* c_base = &c_slm[0] + static_cast<size_t>(sg_id) * 128;
        const float bv_col = (bias && col_valid) ? bias[n0 + lane] : 0.0f;
        for_const<0, MT>([&](auto mt_c) {
            constexpr int mt = decltype(mt_c)::value;
            const int m_base = m0 + mt * 8;
            if (fast_store && (m_base + 8 <= M)) {
                jm::joint_matrix_store(
                    sg, get_tot(mt_c),
                    sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(
                        Y + static_cast<size_t>(m_base) * N + n0),
                    N, jm::layout::row_major);
            } else {
                jm::joint_matrix_store(sg, get_tot(mt_c), c_ptr, 16, jm::layout::row_major);
                sycl::group_barrier(sg);
                if (col_valid) {
                    #pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        if (m_base + e < M) {
                            size_t idx = static_cast<size_t>(m_base + e) * N + (n0 + lane);
                            float val = c_base[e * 16 + lane] + bv_col;
                            if (add_to_y) Y[idx] += val;
                            else          Y[idx]  = val;
                        }
                    }
                }
                sycl::group_barrier(sg);
            }
        });
    }
};

template <uint32_t WType, int MT>
inline void launch_gemm_xmx_dpas(
    sycl::queue& q,
    const uint8_t* W, const float* X, float* Y,
    int N, int K, int M,
    const float* bias = nullptr,
    bool add_to_y = false
) {
    constexpr int NSG       = XmxExactGemmKernel<WType, MT>::NSG;
    constexpr int SG        = XmxExactGemmKernel<WType, MT>::SG;
    constexpr int M_TILE    = XmxExactGemmKernel<WType, MT>::M_TILE;
    constexpr bool HAS_DMIN = XmxExactGemmKernel<WType, MT>::HAS_DMIN;
    const int Mpad = ((M + M_TILE - 1) / M_TILE) * M_TILE;
    const size_t plane = static_cast<size_t>(Mpad) * K;
    const size_t need_p  = 3 * plane;
    const size_t need_sx = HAS_DMIN ? (static_cast<size_t>(Mpad) * (K / 32)) : 0;

    sycl::ext::oneapi::bfloat16* dP = nullptr;
    float* dSX = nullptr;
    xmx_scratch_pool().acquire(q, need_p, need_sx, dP, dSX);

    launch_xmx_split_x(q, X, dP, HAS_DMIN ? dSX : nullptr, M, Mpad, K);

    const size_t row_bytes = ggml_row_bytes(WType, K);
    const int gm = Mpad / M_TILE;
    const int gn = (N + NSG * 16 - 1) / (NSG * 16);

    prof_emit(q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> c_slm(NSG * 128, h);
        h.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(gm, gn * NSG * SG), sycl::range<2>(1, NSG * SG)),
            XmxExactGemmKernel<WType, MT>{W, dP, dSX, Y, bias, row_bytes, plane, N, K, M, Mpad, add_to_y, c_slm}
        );
    }));
}

// -----------------------------------------------------------------------------
// 4. Batched SIMD16 Weight-Reusing GEMM (M > 1 fallback & K-quants)
// -----------------------------------------------------------------------------
template <uint32_t WType, int MAX_M>
inline void launch_gemm_typed(
    sycl::queue& q,
    const uint8_t* W, const float* X, float* Y,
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

    prof_emit(q.parallel_for(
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
                    float w0 = static_cast<float>(qs[lane]), w1 = static_cast<float>(qs[lane + 16]);
                    int k0 = b * 32 + lane;
                    for (int m = 0; m < M; ++m) {
                        const float* xm = X + static_cast<size_t>(m) * K + k0;
                        acc[m] = mac(acc[m], d, w0 * xm[0] + w1 * xm[16]);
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
                        acc[m] = mac(acc[m], d, w0 * xm[0] + w1 * xm[16]);
                    }
                }
            } else if constexpr (WType == GGML_Q5_0) {
                for (int b = 0; b < n_blocks; ++b) {
                    const uint8_t* blk = wrow + static_cast<size_t>(b) * 22;
                    float d = f16_bits_to_f32(rd_u16(blk));
                    uint32_t qh = static_cast<uint32_t>(blk[2]) | (static_cast<uint32_t>(blk[3]) << 8)
                                | (static_cast<uint32_t>(blk[4]) << 16) | (static_cast<uint32_t>(blk[5]) << 24);
                    uint8_t v = blk[6 + lane];
                    float w0 = static_cast<float>(((v & 0x0F) | static_cast<int>(((qh >> lane) << 4) & 0x10u)) - 16);
                    float w1 = static_cast<float>(((v >> 4)   | static_cast<int>((qh >> (lane + 12)) & 0x10u)) - 16);
                    int k0 = b * 32 + lane;
                    for (int m = 0; m < M; ++m) {
                        const float* xm = X + static_cast<size_t>(m) * K + k0;
                        acc[m] = mac(acc[m], d, w0 * xm[0] + w1 * xm[16]);
                    }
                }
            } else if constexpr (WType == GGML_IQ4_NL) {
                for (int b = 0; b < n_blocks; ++b) {
                    const uint8_t* blk = wrow + static_cast<size_t>(b) * 18;
                    float d = f16_bits_to_f32(rd_u16(blk));
                    uint8_t v = blk[2 + lane];
                    float w0 = iq4nl_val(v & 0x0F), w1 = iq4nl_val(v >> 4);
                    int k0 = b * 32 + lane;
                    for (int m = 0; m < M; ++m) {
                        const float* xm = X + static_cast<size_t>(m) * K + k0;
                        acc[m] = mac(acc[m], d, w0 * xm[0] + w1 * xm[16]);
                    }
                }
            } else if constexpr (WType == GGML_NVFP4) {
                int s0 = (lane >> 3), j = (lane & 7);
                for (int b = 0; b < n_blocks; ++b) {
                    const uint8_t* blk = wrow + static_cast<size_t>(b) * 36;
                    float d0 = ue4m3_to_f32(blk[s0]), d1 = ue4m3_to_f32(blk[s0 + 2]);
                    uint8_t q0 = blk[4 + s0 * 8 + j], q1 = blk[4 + (s0 + 2) * 8 + j];
                    float wa0 = nvfp4_val(q0 & 0x0F), wb0 = nvfp4_val(q0 >> 4);
                    float wa1 = nvfp4_val(q1 & 0x0F), wb1 = nvfp4_val(q1 >> 4);
                    int kb = b * 64;
                    for (int m = 0; m < M; ++m) {
                        const float* xm = X + static_cast<size_t>(m) * K + kb;
                        acc[m] = mac(acc[m], d0, wa0 * xm[s0 * 16 + j] + wb0 * xm[s0 * 16 + 8 + j]);
                        acc[m] = mac(acc[m], d1, wa1 * xm[(s0 + 2) * 16 + j] + wb1 * xm[(s0 + 2) * 16 + 8 + j]);
                    }
                }
            } else if constexpr (WType == GGML_Q4_K) {
                for (int b = 0; b < n_blocks; ++b) {
                    const uint32_t* hdr = reinterpret_cast<const uint32_t*>(wrow + static_cast<size_t>(b) * 144);
                    uint32_t h0 = hdr[0], s0 = hdr[1], s1 = hdr[2], s2 = hdr[3];
                    float d = f16_bits_to_f32(static_cast<uint16_t>(h0 & 0xFFFFu));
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
                            uint32_t b0s = (s2 >> (sh + 0)) & 0xFFu, b1s = (s2 >> (sh + 8)) & 0xFFu;
                            sc0 = (b0s & 0xFu) | (((s0 >> (sh + 0)) & 0xC0u) >> 2);
                            m0  = (b0s >> 4)   | (((s1 >> (sh + 0)) & 0xC0u) >> 2);
                            sc1 = (b1s & 0xFu) | (((s0 >> (sh + 8)) & 0xC0u) >> 2);
                            m1  = (b1s >> 4)   | (((s1 >> (sh + 8)) & 0xC0u) >> 2);
                        }
                        float d1 = d * static_cast<float>(sc0), dm1 = dmin * static_cast<float>(m0);
                        float d2 = d * static_cast<float>(sc1), dm2 = dmin * static_cast<float>(m1);
                        uint8_t b0 = q[grp * 32 + lane], b1 = q[grp * 32 + lane + 16];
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
                    float d = f16_bits_to_f32(static_cast<uint16_t>(h0 & 0xFFFFu));
                    float dmin = f16_bits_to_f32(static_cast<uint16_t>(h0 >> 16));
                    const uint8_t* qh = reinterpret_cast<const uint8_t*>(hdr + 4), *ql = qh + 32;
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
                            uint32_t b0s = (s2 >> (sh + 0)) & 0xFFu, b1s = (s2 >> (sh + 8)) & 0xFFu;
                            sc0 = (b0s & 0xFu) | (((s0 >> (sh + 0)) & 0xC0u) >> 2);
                            m0  = (b0s >> 4)   | (((s1 >> (sh + 0)) & 0xC0u) >> 2);
                            sc1 = (b1s & 0xFu) | (((s0 >> (sh + 8)) & 0xC0u) >> 2);
                            m1  = (b1s >> 4)   | (((s1 >> (sh + 8)) & 0xC0u) >> 2);
                        }
                        float d1 = d * static_cast<float>(sc0), dm1 = dmin * static_cast<float>(m0);
                        float d2 = d * static_cast<float>(sc1), dm2 = dmin * static_cast<float>(m1);
                        uint8_t u1 = static_cast<uint8_t>(1u << (grp * 2)), u2 = static_cast<uint8_t>(2u << (grp * 2));
                        uint8_t b0 = ql[grp * 32 + lane], b1 = ql[grp * 32 + lane + 16];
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
                        float w0 = iq4nl_val(v & 0x0F), w1 = iq4nl_val(v >> 4);
                        int k0 = k_base + ib * 32 + lane;
                        for (int m = 0; m < M; ++m) {
                            const float* xm = X + static_cast<size_t>(m) * K + k0;
                            acc[m] = mac(acc[m], dl, w0 * xm[0] + w1 * xm[16]);
                        }
                    }
                }
            } else if constexpr (WType == GGML_Q6_K) {
                for (int b = 0; b < n_blocks; ++b) {
                    const uint8_t* blk = wrow + static_cast<size_t>(b) * 210;
                    const uint8_t* ql = blk, *qh = blk + 128;
                    const int8_t*  sc = reinterpret_cast<const int8_t*>(blk + 192);
                    float d = f16_bits_to_f32(rd_u16(blk + 208));
                    int k_base = b * 256;
                    #pragma unroll
                    for (int half_i = 0; half_i < 2; ++half_i) {
                        const uint8_t* ql_h = ql + half_i * 64, *qh_h = qh + half_i * 32;
                        const int8_t*  sc_h = sc + half_i * 8;
                        #pragma unroll
                        for (int p = 0; p < 2; ++p) {
                            int l = p * 16 + lane;
                            uint8_t ql0 = ql_h[l], ql1 = ql_h[l + 32], qhv = qh_h[l];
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
                    for (int m = 0; m < M; ++m) acc[m] = mac(acc[m], wv, X[static_cast<size_t>(m) * K + k]);
                }
            } else if constexpr (WType == GGML_BF16) {
                const uint16_t* wr = reinterpret_cast<const uint16_t*>(wrow);
                for (int k = lane; k < K; k += B70_SG) {
                    float wv = bf16_bits_to_f32(wr[k]);
                    for (int m = 0; m < M; ++m) acc[m] = mac(acc[m], wv, X[static_cast<size_t>(m) * K + k]);
                }
            } else if constexpr (WType == GGML_F32) {
                const float* wr = reinterpret_cast<const float*>(wrow);
                for (int k = lane; k < K; k += B70_SG) {
                    float wv = wr[k];
                    for (int m = 0; m < M; ++m) acc[m] = mac(acc[m], wv, X[static_cast<size_t>(m) * K + k]);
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
    ));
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
    // Engage Xe2 XMX DPAS exact-split prefill / wide-batch path for M >= 8
    // Supports Q8_0 / BF16 / F16 (K % 32 == 0) AND Q4_K / Q5_K / Q6_K (K % 256 == 0)
    static const bool use_xmx = env_flag("B70_XMX_PREFILL", true);
    if (use_xmx && M >= 8 && (N >= 16)) {
        auto dispatch_xmx = [&](auto tag) {
            constexpr uint32_t T = decltype(tag)::value;
            if (M >= 32)      launch_gemm_xmx_dpas<T, 4>(q, W, X, Y, N, K, M, bias, add_to_y);
            else if (M >= 16) launch_gemm_xmx_dpas<T, 2>(q, W, X, Y, N, K, M, bias, add_to_y);
            else              launch_gemm_xmx_dpas<T, 1>(q, W, X, Y, N, K, M, bias, add_to_y);
        };
        if (K % 32 == 0) {
            if (wtype == GGML_Q8_0) { dispatch_xmx(std::integral_constant<uint32_t, GGML_Q8_0>{}); return; }
            if (wtype == GGML_BF16) { dispatch_xmx(std::integral_constant<uint32_t, GGML_BF16>{}); return; }
            if (wtype == GGML_F16)  { dispatch_xmx(std::integral_constant<uint32_t, GGML_F16>{});  return; }
        }
        if (K % 256 == 0) {
            if (wtype == GGML_Q4_K) { dispatch_xmx(std::integral_constant<uint32_t, GGML_Q4_K>{}); return; }
            if (wtype == GGML_Q5_K) { dispatch_xmx(std::integral_constant<uint32_t, GGML_Q5_K>{}); return; }
            if (wtype == GGML_Q6_K) { dispatch_xmx(std::integral_constant<uint32_t, GGML_Q6_K>{}); return; }
        }
    }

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
        case GGML_Q5_0:   dispatch_m(std::integral_constant<uint32_t, GGML_Q5_0>{});   break;
        case GGML_Q4_K:   dispatch_m(std::integral_constant<uint32_t, GGML_Q4_K>{});   break;
        case GGML_Q5_K:   dispatch_m(std::integral_constant<uint32_t, GGML_Q5_K>{});   break;
        case GGML_Q6_K:   dispatch_m(std::integral_constant<uint32_t, GGML_Q6_K>{});   break;
        case GGML_IQ4_NL: dispatch_m(std::integral_constant<uint32_t, GGML_IQ4_NL>{}); break;
        case GGML_IQ4_XS: dispatch_m(std::integral_constant<uint32_t, GGML_IQ4_XS>{}); break;
        case GGML_NVFP4:  dispatch_m(std::integral_constant<uint32_t, GGML_NVFP4>{});  break;
        case GGML_F16:    dispatch_m(std::integral_constant<uint32_t, GGML_F16>{});    break;
        case GGML_BF16:   dispatch_m(std::integral_constant<uint32_t, GGML_BF16>{});   break;
        case GGML_F32:    dispatch_m(std::integral_constant<uint32_t, GGML_F32>{});    break;
        default: throw std::runtime_error("launch_gemm unsupported type: " + std::to_string(wtype));
    }
}

// -----------------------------------------------------------------------------
// 5. Fused 3D MoE Expert GEMV / GEMM (Device-Side Routed, Zero Host Sync!)
//    Supports Gemma-4-26B-A4B (GeGLU, fused gate_up_exps) & Qwen3.5/3.6/3 MoE (SwiGLU, fused or split).
// -----------------------------------------------------------------------------
template <uint32_t WType>
inline float dot_row_sg(sycl::sub_group sg, int lane, const uint8_t* wrow, const float* x, int K) {
    float acc = 0.0f;
    if constexpr (WType == GGML_Q8_0) {
        const int nb = K / 32;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = wrow + static_cast<size_t>(b) * 34;
            float d = f16_bits_to_f32(rd_u16(blk));
            const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
            int k0 = b * 32 + lane;
            acc = mac(acc, d, static_cast<float>(qs[lane]) * x[k0] + static_cast<float>(qs[lane + 16]) * x[k0 + 16]);
        }
    } else if constexpr (WType == GGML_Q4_0) {
        const int nb = K / 32;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = wrow + static_cast<size_t>(b) * 18;
            float d = f16_bits_to_f32(rd_u16(blk));
            uint8_t v = blk[2 + lane];
            int k0 = b * 32 + lane;
            acc = mac(acc, d, static_cast<float>(static_cast<int>(v & 0x0F) - 8) * x[k0]
                            + static_cast<float>(static_cast<int>(v >> 4)   - 8) * x[k0 + 16]);
        }
    } else if constexpr (WType == GGML_IQ4_NL) {
        const int nb = K / 32;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = wrow + static_cast<size_t>(b) * 18;
            float d = f16_bits_to_f32(rd_u16(blk));
            uint8_t v = blk[2 + lane];
            int k0 = b * 32 + lane;
            acc = mac(acc, d, iq4nl_val(v & 0x0F) * x[k0] + iq4nl_val(v >> 4) * x[k0 + 16]);
        }
    } else if constexpr (WType == GGML_Q4_K) {
        const int nb = K / 256;
        for (int b = 0; b < nb; ++b) {
            const uint32_t* hdr = reinterpret_cast<const uint32_t*>(wrow + static_cast<size_t>(b) * 144);
            uint32_t h0 = hdr[0], s0 = hdr[1], s1 = hdr[2], s2 = hdr[3];
            float d = f16_bits_to_f32(static_cast<uint16_t>(h0 & 0xFFFFu));
            float dmin = f16_bits_to_f32(static_cast<uint16_t>(h0 >> 16));
            const uint8_t* q = reinterpret_cast<const uint8_t*>(hdr + 4);
            #pragma unroll
            for (int grp = 0; grp < 4; ++grp) {
                uint32_t sc0, m0, sc1, m1;
                if (grp < 2) {
                    int sh = grp * 16;
                    sc0 = (s0 >> (sh + 0)) & 63u; m0 = (s1 >> (sh + 0)) & 63u;
                    sc1 = (s0 >> (sh + 8)) & 63u; m1 = (s1 >> (sh + 8)) & 63u;
                } else {
                    int sh = (grp - 2) * 16;
                    uint32_t b0s = (s2 >> (sh + 0)) & 0xFFu, b1s = (s2 >> (sh + 8)) & 0xFFu;
                    sc0 = (b0s & 0xFu) | (((s0 >> (sh + 0)) & 0xC0u) >> 2);
                    m0  = (b0s >> 4)   | (((s1 >> (sh + 0)) & 0xC0u) >> 2);
                    sc1 = (b1s & 0xFu) | (((s0 >> (sh + 8)) & 0xC0u) >> 2);
                    m1  = (b1s >> 4)   | (((s1 >> (sh + 8)) & 0xC0u) >> 2);
                }
                float d1 = d * static_cast<float>(sc0), dm1 = dmin * static_cast<float>(m0);
                float d2 = d * static_cast<float>(sc1), dm2 = dmin * static_cast<float>(m1);
                uint8_t b0 = q[grp * 32 + lane], b1 = q[grp * 32 + lane + 16];
                const float* xm = x + b * 256 + grp * 64 + lane;
                float x0 = xm[0], x1 = xm[16], x2 = xm[32], x3 = xm[48];
                acc += d1 * (static_cast<float>(b0 & 0x0F) * x0 + static_cast<float>(b1 & 0x0F) * x1) - dm1 * (x0 + x1)
                     + d2 * (static_cast<float>(b0 >> 4)   * x2 + static_cast<float>(b1 >> 4)   * x3) - dm2 * (x2 + x3);
            }
        }
    } else if constexpr (WType == GGML_Q5_K) {
        const int nb = K / 256;
        for (int b = 0; b < nb; ++b) {
            const uint32_t* hdr = reinterpret_cast<const uint32_t*>(wrow + static_cast<size_t>(b) * 176);
            uint32_t h0 = hdr[0], s0 = hdr[1], s1 = hdr[2], s2 = hdr[3];
            float d = f16_bits_to_f32(static_cast<uint16_t>(h0 & 0xFFFFu));
            float dmin = f16_bits_to_f32(static_cast<uint16_t>(h0 >> 16));
            const uint8_t* qh = reinterpret_cast<const uint8_t*>(hdr + 4), *ql = qh + 32;
            uint8_t h0b = qh[lane], h1b = qh[lane + 16];
            #pragma unroll
            for (int grp = 0; grp < 4; ++grp) {
                uint32_t sc0, m0, sc1, m1;
                if (grp < 2) {
                    int sh = grp * 16;
                    sc0 = (s0 >> (sh + 0)) & 63u; m0 = (s1 >> (sh + 0)) & 63u;
                    sc1 = (s0 >> (sh + 8)) & 63u; m1 = (s1 >> (sh + 8)) & 63u;
                } else {
                    int sh = (grp - 2) * 16;
                    uint32_t b0s = (s2 >> (sh + 0)) & 0xFFu, b1s = (s2 >> (sh + 8)) & 0xFFu;
                    sc0 = (b0s & 0xFu) | (((s0 >> (sh + 0)) & 0xC0u) >> 2);
                    m0  = (b0s >> 4)   | (((s1 >> (sh + 0)) & 0xC0u) >> 2);
                    sc1 = (b1s & 0xFu) | (((s0 >> (sh + 8)) & 0xC0u) >> 2);
                    m1  = (b1s >> 4)   | (((s1 >> (sh + 8)) & 0xC0u) >> 2);
                }
                float d1 = d * static_cast<float>(sc0), dm1 = dmin * static_cast<float>(m0);
                float d2 = d * static_cast<float>(sc1), dm2 = dmin * static_cast<float>(m1);
                uint8_t u1 = static_cast<uint8_t>(1u << (grp * 2)), u2 = static_cast<uint8_t>(2u << (grp * 2));
                uint8_t b0 = ql[grp * 32 + lane], b1 = ql[grp * 32 + lane + 16];
                const float* xm = x + b * 256 + grp * 64 + lane;
                float x0 = xm[0], x1 = xm[16], x2 = xm[32], x3 = xm[48];
                acc += d1 * (static_cast<float>((b0 & 0x0F) + ((h0b & u1) ? 16 : 0)) * x0 + static_cast<float>((b1 & 0x0F) + ((h1b & u1) ? 16 : 0)) * x1) - dm1 * (x0 + x1)
                     + d2 * (static_cast<float>((b0 >> 4)   + ((h0b & u2) ? 16 : 0)) * x2 + static_cast<float>((b1 >> 4)   + ((h1b & u2) ? 16 : 0)) * x3) - dm2 * (x2 + x3);
            }
        }
    } else if constexpr (WType == GGML_IQ4_XS) {
        const int nb = K / 256;
        for (int b = 0; b < nb; ++b) {
            const uint32_t* hdr = reinterpret_cast<const uint32_t*>(wrow + static_cast<size_t>(b) * 136);
            uint32_t h0 = hdr[0], scales_l = hdr[1];
            float d = f16_bits_to_f32(static_cast<uint16_t>(h0 & 0xFFFFu));
            uint32_t scales_h = h0 >> 16;
            const uint8_t* qs = reinterpret_cast<const uint8_t*>(hdr + 2);
            #pragma unroll
            for (int ib = 0; ib < 8; ++ib) {
                int ls = static_cast<int>(((scales_l >> (4 * ib)) & 0xFu) | (((scales_h >> (2 * ib)) & 3u) << 4));
                float dl = d * static_cast<float>(ls - 32);
                uint8_t v = qs[ib * 16 + lane];
                const float* xm = x + b * 256 + ib * 32 + lane;
                acc = mac(acc, dl, iq4nl_val(v & 0x0F) * xm[0] + iq4nl_val(v >> 4) * xm[16]);
            }
        }
    } else if constexpr (WType == GGML_Q6_K) {
        const int nb = K / 256;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = wrow + static_cast<size_t>(b) * 210;
            const uint8_t* ql = blk, *qh = blk + 128;
            const int8_t*  sc = reinterpret_cast<const int8_t*>(blk + 192);
            float d = f16_bits_to_f32(rd_u16(blk + 208));
            #pragma unroll
            for (int half_i = 0; half_i < 2; ++half_i) {
                const uint8_t* ql_h = ql + half_i * 64, *qh_h = qh + half_i * 32;
                const int8_t*  sc_h = sc + half_i * 8;
                #pragma unroll
                for (int p = 0; p < 2; ++p) {
                    int l = p * 16 + lane;
                    uint8_t ql0 = ql_h[l], ql1 = ql_h[l + 32], qhv = qh_h[l];
                    const float* xm = x + b * 256 + half_i * 128 + l;
                    acc += d * (
                        static_cast<float>(sc_h[p + 0]) * static_cast<float>(static_cast<int>((ql0 & 0xF) | (((qhv >> 0) & 3) << 4)) - 32) * xm[0] +
                        static_cast<float>(sc_h[p + 2]) * static_cast<float>(static_cast<int>((ql1 & 0xF) | (((qhv >> 2) & 3) << 4)) - 32) * xm[32] +
                        static_cast<float>(sc_h[p + 4]) * static_cast<float>(static_cast<int>((ql0 >>  4) | (((qhv >> 4) & 3) << 4)) - 32) * xm[64] +
                        static_cast<float>(sc_h[p + 6]) * static_cast<float>(static_cast<int>((ql1 >>  4) | (((qhv >> 6) & 3) << 4)) - 32) * xm[96]
                    );
                }
            }
        }
    } else if constexpr (WType == GGML_BF16) {
        const uint16_t* wp = reinterpret_cast<const uint16_t*>(wrow);
        for (int k = lane; k < K; k += B70_SG) acc = mac(acc, bf16_bits_to_f32(wp[k]), x[k]);
    } else if constexpr (WType == GGML_F16) {
        const uint16_t* wp = reinterpret_cast<const uint16_t*>(wrow);
        for (int k = lane; k < K; k += B70_SG) acc = mac(acc, f16_bits_to_f32(wp[k]), x[k]);
    } else if constexpr (WType == GGML_F32) {
        const float* wp = reinterpret_cast<const float*>(wrow);
        for (int k = lane; k < K; k += B70_SG) acc = mac(acc, wp[k], x[k]);
    }
    return sycl::reduce_over_group(sg, acc, sycl::plus<float>());
}

// Fused Expert Gate + Up + Activation (GeGLU or SwiGLU) across M tokens x top_k routed experts!
// If W_up == nullptr, W_gate is fused [K, 2*FF_exp, n_exp] (gate rows 0..FF_exp-1, up rows FF_exp..2*FF_exp-1).
// Optional exp_lo/exp_hi supports expert-parallel TP (skip experts outside [exp_lo, exp_hi)).
template <uint32_t WType, bool USE_GEGLU>
inline void launch_moe_gate_up_act_typed(
    sycl::queue& q,
    const uint8_t* W_gate,
    const uint8_t* W_up,
    const float* X,            // [M, K]
    const int32_t* exp_ids,    // [M, top_k]
    float* act_out,            // [M, top_k, FF_exp]
    int M, int top_k, int FF_exp, int K,
    int exp_lo = 0, int exp_hi = 1 << 30
) {
    const size_t rb = ggml_row_bytes(WType, K);
    const size_t exp_bytes_gate = rb * static_cast<size_t>(W_up ? FF_exp : (2 * FF_exp));
    const size_t exp_bytes_up   = rb * static_cast<size_t>(FF_exp);
    const int total_jobs = M * top_k * FF_exp;
    constexpr int WG_SG = 16;
    const int num_wgs = (total_jobs + WG_SG - 1) / WG_SG;

    prof_emit(q.parallel_for(
        sycl::nd_range<1>(num_wgs * WG_SG * B70_SG, WG_SG * B70_SG),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(B70_SG)]] {
            auto sg = it.get_sub_group();
            int sg_id = static_cast<int>(sg.get_group_linear_id());
            int lane  = static_cast<int>(sg.get_local_linear_id());
            int job   = static_cast<int>(it.get_group(0)) * WG_SG + sg_id;
            if (job >= total_jobs) return;

            int row = job % FF_exp;
            int mk  = job / FF_exp;
            int k_i = mk % top_k;
            int m   = mk / top_k;
            int eid = exp_ids[static_cast<size_t>(m) * top_k + k_i];
            if (eid < exp_lo || eid >= exp_hi) {
                if (lane == 0) act_out[job] = 0.0f;
                return;
            }
            int le = eid - exp_lo;
            const float* xm = X + static_cast<size_t>(m) * K;
            const uint8_t* g_row = W_gate + static_cast<size_t>(le) * exp_bytes_gate + static_cast<size_t>(row) * rb;
            const uint8_t* u_row = W_up
                ? (W_up   + static_cast<size_t>(le) * exp_bytes_up   + static_cast<size_t>(row) * rb)
                : (W_gate + static_cast<size_t>(le) * exp_bytes_gate + static_cast<size_t>(FF_exp + row) * rb);

            float gv = dot_row_sg<WType>(sg, lane, g_row, xm, K);
            float uv = dot_row_sg<WType>(sg, lane, u_row, xm, K);
            if (lane == 0) {
                float a;
                if constexpr (USE_GEGLU) {
                    constexpr float kSqrt2OverPi = 0.7978845608028654f;
                    a = 0.5f * gv * (1.0f + sycl::tanh(kSqrt2OverPi * (gv + 0.044715f * gv * gv * gv)));
                } else {
                    a = gv / (1.0f + sycl::exp(-gv));
                }
                act_out[job] = a * uv;
            }
        }
    ));
}

inline void launch_moe_gate_up_act_scalar(
    sycl::queue& q, uint32_t wtype, bool use_geglu,
    const uint8_t* W_gate, const uint8_t* W_up,
    const float* X, const int32_t* exp_ids, float* act_out,
    int M, int top_k, int FF_exp, int K,
    int exp_lo = 0, int exp_hi = 1 << 30
) {
    auto run = [&](auto tag) {
        constexpr uint32_t T = decltype(tag)::value;
        if (use_geglu) launch_moe_gate_up_act_typed<T, true>(q, W_gate, W_up, X, exp_ids, act_out, M, top_k, FF_exp, K, exp_lo, exp_hi);
        else           launch_moe_gate_up_act_typed<T, false>(q, W_gate, W_up, X, exp_ids, act_out, M, top_k, FF_exp, K, exp_lo, exp_hi);
    };
    switch (wtype) {
        case GGML_Q8_0:   run(std::integral_constant<uint32_t, GGML_Q8_0>{});   break;
        case GGML_Q4_0:   run(std::integral_constant<uint32_t, GGML_Q4_0>{});   break;
        case GGML_Q4_K:   run(std::integral_constant<uint32_t, GGML_Q4_K>{});   break;
        case GGML_Q5_K:   run(std::integral_constant<uint32_t, GGML_Q5_K>{});   break;
        case GGML_Q6_K:   run(std::integral_constant<uint32_t, GGML_Q6_K>{});   break;
        case GGML_IQ4_NL: run(std::integral_constant<uint32_t, GGML_IQ4_NL>{}); break;
        case GGML_IQ4_XS: run(std::integral_constant<uint32_t, GGML_IQ4_XS>{}); break;
        case GGML_BF16:   run(std::integral_constant<uint32_t, GGML_BF16>{});   break;
        case GGML_F16:    run(std::integral_constant<uint32_t, GGML_F16>{});    break;
        case GGML_F32:    run(std::integral_constant<uint32_t, GGML_F32>{});    break;
        default: throw std::runtime_error("launch_moe_gate_up_act unsupported type: " + std::to_string(wtype));
    }
}

// Deterministic Weighted Down-Projection + Reduction across top_k experts (ZERO atomics!)
template <uint32_t WType>
inline void launch_moe_down_reduce_typed(
    sycl::queue& q,
    const uint8_t* W_down,     // [FF_exp, E, n_local_exp]
    const float* act_in,       // [M, top_k, FF_exp]
    const int32_t* exp_ids,    // [M, top_k]
    const float* exp_wts,      // [M, top_k]
    float* out,                // [M, E]
    int M, int top_k, int E, int FF_exp,
    bool add_to_out = false,
    int exp_lo = 0, int exp_hi = 1 << 30
) {
    const size_t rb = ggml_row_bytes(WType, FF_exp);
    const size_t exp_bytes = rb * static_cast<size_t>(E);
    const int total_rows = M * E;
    constexpr int WG_SG = 16;
    const int num_wgs = (total_rows + WG_SG - 1) / WG_SG;

    prof_emit(q.parallel_for(
        sycl::nd_range<1>(num_wgs * WG_SG * B70_SG, WG_SG * B70_SG),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(B70_SG)]] {
            auto sg = it.get_sub_group();
            int sg_id = static_cast<int>(sg.get_group_linear_id());
            int lane  = static_cast<int>(sg.get_local_linear_id());
            int idx   = static_cast<int>(it.get_group(0)) * WG_SG + sg_id;
            if (idx >= total_rows) return;

            int row = idx % E;
            int m   = idx / E;
            float sum = 0.0f;
            for (int k_i = 0; k_i < top_k; ++k_i) {
                int eid = exp_ids[static_cast<size_t>(m) * top_k + k_i];
                if (eid < exp_lo || eid >= exp_hi) continue;
                int le = eid - exp_lo;
                float wt = exp_wts[static_cast<size_t>(m) * top_k + k_i];
                const uint8_t* wrow = W_down + static_cast<size_t>(le) * exp_bytes + static_cast<size_t>(row) * rb;
                const float* am = act_in + (static_cast<size_t>(m) * top_k + k_i) * FF_exp;
                float val = dot_row_sg<WType>(sg, lane, wrow, am, FF_exp);
                if (lane == 0) sum = mac(sum, wt, val);
            }
            if (lane == 0) {
                if (add_to_out) out[idx] += sum;
                else            out[idx]  = sum;
            }
        }
    ));
}

inline void launch_moe_down_reduce_scalar(
    sycl::queue& q, uint32_t wtype,
    const uint8_t* W_down, const float* act_in,
    const int32_t* exp_ids, const float* exp_wts, float* out,
    int M, int top_k, int E, int FF_exp,
    bool add_to_out = false,
    int exp_lo = 0, int exp_hi = 1 << 30
) {
    auto run = [&](auto tag) {
        constexpr uint32_t T = decltype(tag)::value;
        launch_moe_down_reduce_typed<T>(q, W_down, act_in, exp_ids, exp_wts, out, M, top_k, E, FF_exp, add_to_out, exp_lo, exp_hi);
    };
    switch (wtype) {
        case GGML_Q8_0:   run(std::integral_constant<uint32_t, GGML_Q8_0>{});   break;
        case GGML_Q4_0:   run(std::integral_constant<uint32_t, GGML_Q4_0>{});   break;
        case GGML_Q4_K:   run(std::integral_constant<uint32_t, GGML_Q4_K>{});   break;
        case GGML_Q5_K:   run(std::integral_constant<uint32_t, GGML_Q5_K>{});   break;
        case GGML_Q6_K:   run(std::integral_constant<uint32_t, GGML_Q6_K>{});   break;
        case GGML_IQ4_NL: run(std::integral_constant<uint32_t, GGML_IQ4_NL>{}); break;
        case GGML_IQ4_XS: run(std::integral_constant<uint32_t, GGML_IQ4_XS>{}); break;
        case GGML_BF16:   run(std::integral_constant<uint32_t, GGML_BF16>{});   break;
        case GGML_F16:    run(std::integral_constant<uint32_t, GGML_F16>{});    break;
        case GGML_F32:    run(std::integral_constant<uint32_t, GGML_F32>{});    break;
        default: throw std::runtime_error("launch_moe_down_reduce unsupported type: " + std::to_string(wtype));
    }
}

// -----------------------------------------------------------------------------
// 5b. Grouped MoE Xe2 XMX DPAS Exact-Split Prefill (ZERO Host Sync, 0 B Spill!)
//     - 1-WG GPU token-to-expert grouping (count -> prefix sum -> tile list -> scatter)
//     - 1-pass gather + exact bf16_split3 into contiguous grouped P[3][Mpad][K]
//     - Unified MoeGroupedXmxGemmKernel<WType, MT> (Q8_0/Q4_K/Q5_K/Q6_K/BF16/F16)
//       with grf_size<256>, uniform active_mt skip, zero K-loop SLM/barriers, HW 2D stores
//     - Fused GeGLU/SwiGLU + bf16_split3 between Gate+Up and Down (zero d_moe_act roundtrip!)
//     - Deterministic zero-atomic weighted reduce in strict ascending k=0..top_k-1 order!
// -----------------------------------------------------------------------------
constexpr int B70_MOE_MAX_EXP = 512;

struct MoeGroupPlan {
    int32_t* d_num_tiles   = nullptr; // [2]: [0]=num_tiles, [1]=active_pairs
    int32_t* d_tile_exp    = nullptr; // [max_tiles]: local expert index (eid - exp_lo)
    int32_t* d_tile_start  = nullptr; // [max_tiles]: start row in [0..active_pairs)
    int32_t* d_tile_len    = nullptr; // [max_tiles]: tile token count in [1..m_tile]
    int32_t* d_sorted_tok  = nullptr; // [total_pairs]: token index m in [0..M)
    int32_t* d_sorted_slot = nullptr; // [total_pairs]: slot index m*top_k+k_i
    int32_t* d_slot_to_pos = nullptr; // [total_pairs]: slot -> pos (-1 if outside [exp_lo, exp_hi))
    int max_tiles   = 0;
    int total_pairs = 0;
    int m_tile      = 16;
};

struct MoeScratchPool {
    struct Entry {
        sycl::device dev;
        sycl::context ctx;
        sycl::queue q;
        int32_t* d_meta = nullptr; // [2 + 3*tile_cap + 3*pair_cap]
        size_t meta_cap = 0;
        float* d_work = nullptr;   // shared grouped output buffer for Gate+Up / Down
        size_t work_cap = 0;
    };
    std::mutex mu;
    std::vector<Entry> entries;

    ~MoeScratchPool() {
        for (auto& e : entries) {
            try { e.q.wait(); } catch (...) {}
            if (e.d_meta) { try { sycl::free(e.d_meta, e.ctx); } catch (...) {} }
            if (e.d_work) { try { sycl::free(e.d_work, e.ctx); } catch (...) {} }
        }
    }

    void acquire(sycl::queue& q, int max_tiles, int total_pairs, size_t need_work_floats,
                 MoeGroupPlan& plan, float*& out_work) {
        std::lock_guard<std::mutex> lk(mu);
        sycl::device dev = q.get_device();
        sycl::context ctx = q.get_context();
        Entry* found = nullptr;
        for (auto& e : entries) {
            if (e.dev == dev) { found = &e; break; }
        }
        if (!found) {
            entries.push_back(Entry{dev, ctx, q, nullptr, 0, nullptr, 0});
            found = &entries.back();
        } else if (found->ctx != ctx) {
            try { found->q.wait(); } catch (...) {}
            if (found->d_meta) sycl::free(found->d_meta, found->ctx);
            if (found->d_work) sycl::free(found->d_work, found->ctx);
            found->ctx = ctx;
            found->q = q;
            found->d_meta = nullptr; found->meta_cap = 0;
            found->d_work = nullptr; found->work_cap = 0;
        }
        const size_t t_stride = (static_cast<size_t>(max_tiles) + 15u) & ~size_t(15u);
        const size_t p_stride = (static_cast<size_t>(total_pairs) + 15u) & ~size_t(15u);
        const size_t need_meta = 16u + 3u * t_stride + 3u * p_stride;
        if (need_meta > found->meta_cap) {
            if (found->d_meta) { q.wait(); sycl::free(found->d_meta, ctx); found->d_meta = nullptr; found->meta_cap = 0; }
            found->d_meta = sycl::malloc_device<int32_t>(need_meta, dev, ctx);
            if (!found->d_meta) throw std::runtime_error("MoeScratchPool: failed to allocate meta scratch");
            found->meta_cap = need_meta;
        }
        if (need_work_floats > found->work_cap) {
            if (found->d_work) { q.wait(); sycl::free(found->d_work, ctx); found->d_work = nullptr; found->work_cap = 0; }
            found->d_work = sycl::malloc_device<float>(need_work_floats, dev, ctx);
            if (!found->d_work) throw std::runtime_error("MoeScratchPool: failed to allocate work scratch");
            found->work_cap = need_work_floats;
        }
        int32_t* base = found->d_meta;
        plan.d_num_tiles   = base;
        plan.d_tile_exp    = base + 16u;
        plan.d_tile_start  = plan.d_tile_exp    + t_stride;
        plan.d_tile_len    = plan.d_tile_start  + t_stride;
        plan.d_sorted_tok  = plan.d_tile_len    + t_stride;
        plan.d_sorted_slot = plan.d_sorted_tok  + p_stride;
        plan.d_slot_to_pos = plan.d_sorted_slot + p_stride;
        plan.max_tiles     = max_tiles;
        plan.total_pairs   = total_pairs;
        out_work = found->d_work;
    }
};

inline MoeScratchPool& moe_scratch_pool() {
    static MoeScratchPool pool;
    return pool;
}

inline bool moe_xmx_type_supported(uint32_t wtype, int K, int N) {
    if (N < 16) return false;
    if (K % 32 == 0) {
        if (wtype == GGML_Q8_0 || wtype == GGML_BF16 || wtype == GGML_F16) return true;
    }
    if (K % 256 == 0) {
        if (wtype == GGML_Q4_K || wtype == GGML_Q5_K || wtype == GGML_Q6_K) return true;
    }
    return false;
}

inline int moe_choose_mt(int M, int top_k, int exp_lo, int exp_hi) {
    static const int forced_mt = env_int("B70_MOE_MT", 0);
    if (forced_mt == 1 || forced_mt == 2 || forced_mt == 4) return forced_mt;
    int n_exp_est = (exp_hi > exp_lo && (exp_hi - exp_lo) <= B70_MOE_MAX_EXP) ? (exp_hi - exp_lo) : 128;
    int avg = (M * top_k) / (n_exp_est > 0 ? n_exp_est : 1);
    if (avg >= 12) return 4; // M_TILE = 32 (with uniform active_mt skip for short tiles!)
    if (avg >= 4)  return 2; // M_TILE = 16
    return 1;                // M_TILE = 8
}

inline int moe_max_tiles_bound(int total_pairs, int m_tile, int exp_lo, int exp_hi) {
    int n_exp_bound = (exp_hi > exp_lo && (exp_hi - exp_lo) <= B70_MOE_MAX_EXP)
        ? (exp_hi - exp_lo)
        : std::min(total_pairs, B70_MOE_MAX_EXP);
    return std::max(1, std::min(total_pairs, n_exp_bound + total_pairs / m_tile));
}

// 1-WG GPU Token-to-Expert Grouping Kernel (ZERO host-device sync, 0 B spill!)
inline void launch_moe_group_plan(
    sycl::queue& q,
    const int32_t* exp_ids,
    int M, int top_k,
    int exp_lo, int exp_hi,
    int m_tile,
    const MoeGroupPlan& plan
) {
    constexpr int WG = 256;
    constexpr int MAX_E = B70_MOE_MAX_EXP;
    const int total_pairs = M * top_k;
    const int known_ne = (exp_hi > exp_lo && (exp_hi - exp_lo) <= MAX_E) ? (exp_hi - exp_lo) : 0;

    int32_t* d_num_tiles   = plan.d_num_tiles;
    int32_t* d_tile_exp    = plan.d_tile_exp;
    int32_t* d_tile_start  = plan.d_tile_start;
    int32_t* d_tile_len    = plan.d_tile_len;
    int32_t* d_sorted_tok  = plan.d_sorted_tok;
    int32_t* d_sorted_slot = plan.d_sorted_slot;
    int32_t* d_slot_to_pos = plan.d_slot_to_pos;

    prof_emit(q.submit([&](sycl::handler& h) {
        sycl::local_accessor<int32_t, 1> counts(MAX_E, h);
        sycl::local_accessor<int32_t, 1> offsets(MAX_E, h);
        sycl::local_accessor<int32_t, 1> tile_offs(MAX_E, h);
        sycl::local_accessor<int32_t, 1> cursor(MAX_E, h);

        h.parallel_for(
            sycl::nd_range<1>(WG, WG),
            [=](sycl::nd_item<1> it) {
                const int tid = static_cast<int>(it.get_local_id(0));
                int n_e = known_ne;
                if (n_e == 0) {
                    int my_max = -1;
                    for (int s = tid; s < total_pairs; s += WG) {
                        int eid = exp_ids[s];
                        if (eid >= exp_lo && eid < exp_hi) {
                            int le = eid - exp_lo;
                            if (le > my_max) my_max = le;
                        }
                    }
                    counts[tid] = my_max;
                    it.barrier(sycl::access::fence_space::local_space);
                    for (int st = WG / 2; st > 0; st >>= 1) {
                        if (tid < st) {
                            int v = counts[tid + st];
                            if (v > counts[tid]) counts[tid] = v;
                        }
                        it.barrier(sycl::access::fence_space::local_space);
                    }
                    n_e = counts[0] + 1;
                    if (n_e < 0) n_e = 0;
                    if (n_e > MAX_E) n_e = MAX_E;
                    it.barrier(sycl::access::fence_space::local_space);
                }

                // 1. Zero expert counts
                for (int e = tid; e < n_e; e += WG) counts[e] = 0;
                it.barrier(sycl::access::fence_space::local_space);

                // 2. Parallel SLM atomic histogram over exp_ids[0..total_pairs)
                for (int s = tid; s < total_pairs; s += WG) {
                    int eid = exp_ids[s];
                    if (eid >= exp_lo && eid < exp_hi) {
                        int le = eid - exp_lo;
                        if (le >= 0 && le < n_e) {
                            sycl::atomic_ref<int32_t, sycl::memory_order::relaxed,
                                             sycl::memory_scope::work_group,
                                             sycl::access::address_space::local_space>(counts[le]).fetch_add(1);
                        }
                    }
                }
                it.barrier(sycl::access::fence_space::local_space);

                // 3. Exact exclusive prefix sum of offsets & tile_offs (n_e <= 512 in SLM, <1 us)
                if (tid == 0) {
                    int pos_acc = 0;
                    int tile_acc = 0;
                    for (int e = 0; e < n_e; ++e) {
                        int c = counts[e];
                        offsets[e] = pos_acc;
                        cursor[e]  = pos_acc;
                        tile_offs[e] = tile_acc;
                        pos_acc += c;
                        if (c > 0) tile_acc += (c + m_tile - 1) / m_tile;
                    }
                    d_num_tiles[0] = tile_acc;
                    d_num_tiles[1] = pos_acc;
                }
                it.barrier(sycl::access::fence_space::local_space);

                // 4. Parallel tile list emission
                for (int e = tid; e < n_e; e += WG) {
                    int c = counts[e];
                    if (c > 0) {
                        int base_p = offsets[e];
                        int base_t = tile_offs[e];
                        int nt = (c + m_tile - 1) / m_tile;
                        for (int t = 0; t < nt; ++t) {
                            int st = base_p + t * m_tile;
                            int ln = c - t * m_tile;
                            if (ln > m_tile) ln = m_tile;
                            d_tile_exp[base_t + t]   = e;
                            d_tile_start[base_t + t] = st;
                            d_tile_len[base_t + t]   = ln;
                        }
                    }
                }

                // 5. Parallel scatter into expert-grouped order + inverse slot_to_pos map
                for (int s = tid; s < total_pairs; s += WG) {
                    int eid = exp_ids[s];
                    if (eid >= exp_lo && eid < exp_hi) {
                        int le = eid - exp_lo;
                        if (le >= 0 && le < n_e) {
                            int pos = sycl::atomic_ref<int32_t, sycl::memory_order::relaxed,
                                                       sycl::memory_scope::work_group,
                                                       sycl::access::address_space::local_space>(cursor[le]).fetch_add(1);
                            d_sorted_tok[pos]  = s / top_k;
                            d_sorted_slot[pos] = s;
                            d_slot_to_pos[s]   = pos;
                            continue;
                        }
                    }
                    d_slot_to_pos[s] = -1;
                }
            }
        );
    }));
}

// 1-pass Gather + Exact 3-part FP32->BF16 Split (P[3][Mpad][K] + optional SX_T[K/32][Mpad])
inline void launch_xmx_split_x_gathered(
    sycl::queue& q,
    const float* X,
    const int32_t* d_row_idx,    // [active_pairs] -> source row index into X
    const int32_t* d_num_tiles,  // [1] = active_pairs
    sycl::ext::oneapi::bfloat16* P,
    float* SX_T,
    int Mpad, int K
) {
    const int n_blk32 = K / 32;
    const size_t plane = static_cast<size_t>(Mpad) * K;
    const int total_sg = Mpad * n_blk32;
    constexpr int WG_SG = 16;
    const int num_wgs = (total_sg + WG_SG - 1) / WG_SG;
    prof_emit(q.parallel_for(
        sycl::nd_range<1>(num_wgs * WG_SG * B70_SG, WG_SG * B70_SG),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(B70_SG)]] {
            auto sg = it.get_sub_group();
            int sg_id = static_cast<int>(it.get_group(0)) * WG_SG + static_cast<int>(sg.get_group_linear_id());
            if (sg_id >= total_sg) return;
            int lane = static_cast<int>(sg.get_local_linear_id());
            int pos  = sg_id / n_blk32;
            int b    = sg_id % n_blk32;
            int k0   = b * 32;
            int active_pairs = d_num_tiles[1];
            float v0 = 0.0f, v1 = 0.0f;
            if (pos < active_pairs) {
                int src_row = d_row_idx[pos];
                const float* xm = X + static_cast<size_t>(src_row) * K + k0;
                v0 = xm[lane];
                v1 = xm[16 + lane];
            }
            uint16_t a0, a1, a2, b0, b1, b2;
            bf16_split3(v0, a0, a1, a2);
            bf16_split3(v1, b0, b1, b2);
            size_t off = static_cast<size_t>(pos) * K + k0 + lane;
            using bf = sycl::ext::oneapi::bfloat16;
            P[0 * plane + off]      = sycl::bit_cast<bf>(a0);
            P[1 * plane + off]      = sycl::bit_cast<bf>(a1);
            P[2 * plane + off]      = sycl::bit_cast<bf>(a2);
            P[0 * plane + off + 16] = sycl::bit_cast<bf>(b0);
            P[1 * plane + off + 16] = sycl::bit_cast<bf>(b1);
            P[2 * plane + off + 16] = sycl::bit_cast<bf>(b2);
            if (SX_T) {
                float sx = sycl::reduce_over_group(sg, v0 + v1, sycl::plus<float>());
                if (lane == 0) SX_T[static_cast<size_t>(b) * Mpad + pos] = sx;
            }
        }
    ));
}

// Unified Grouped MoE Exact-Split Xe2 XMX DPAS Kernel (grf_size<256>, 0 B spill/priv!)
// Computes Y_grp[m0..m0+len-1, 0..N-1] = P[m0..m0+len-1, 0..K-1] @ W[le]^T for every active tile!
template <uint32_t WType, int MT>
struct MoeGroupedXmxGemmKernel {
    static constexpr int SG = 16;
    static constexpr int NSG = 8;          // 8 subgroups/WG -> 8 x 16 = 128 output rows per WG
    static constexpr int M_TILE = MT * 8;  // 8, 16, or 32 tokens per tile
    static constexpr bool HAS_DMIN = (WType == GGML_Q4_K || WType == GGML_Q5_K);

    const uint8_t* W;
    const sycl::ext::oneapi::bfloat16* P;
    const float* SX_T;
    float* Y;
    const int32_t* d_num_tiles;
    const int32_t* d_tile_exp;
    const int32_t* d_tile_start;
    const int32_t* d_tile_len;
    size_t row_bytes;
    size_t exp_bytes;
    size_t plane;
    int N, K, Mpad;
    sycl::local_accessor<float, 1> c_slm;  // NSG * 128 f32 (4 KB/WG, partial-tile epilogue)

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<256>,
            sycl::ext::oneapi::experimental::sub_group_size<16>
        };
    }

    static inline uint16_t int_to_bf16(int v) {
        return static_cast<uint16_t>(sycl::bit_cast<uint32_t>(static_cast<float>(v)) >> 16);
    }

    template <int I, int Lim, typename Fn>
    static inline void for_const(Fn&& fn) {
        if constexpr (I < Lim) {
            fn(std::integral_constant<int, I>{});
            for_const<I + 1, Lim>(fn);
        }
    }

    static inline sycl::uint4 load16_a2(const uint8_t* ptr) {
        uintptr_t a = reinterpret_cast<uintptr_t>(ptr);
        const uint32_t* p4 = reinterpret_cast<const uint32_t*>(a & ~uintptr_t(3));
        if ((a & 2u) == 0u) {
            return sycl::uint4(p4[0], p4[1], p4[2], p4[3]);
        } else {
            uint32_t w0 = p4[0], w1 = p4[1], w2 = p4[2], w3 = p4[3], w4 = p4[4];
            return sycl::uint4((w0 >> 16) | (w1 << 16), (w1 >> 16) | (w2 << 16),
                               (w2 >> 16) | (w3 << 16), (w3 >> 16) | (w4 << 16));
        }
    }

    void operator()(sycl::nd_item<2> it) const {
        namespace jm = sycl::ext::oneapi::experimental::matrix;
        using bf = sycl::ext::oneapi::bfloat16;
        using MatA = jm::joint_matrix<sycl::sub_group, bf, jm::use::a, 8, 16, jm::layout::row_major>;
        using MatB = jm::joint_matrix<sycl::sub_group, bf, jm::use::b, 16, 16, jm::layout::ext_intel_packed>;
        using MatC = jm::joint_matrix<sycl::sub_group, float, jm::use::accumulator, 8, 16>;

        const int tile_id = static_cast<int>(it.get_group(0));
        if (tile_id >= d_num_tiles[0]) return;

        auto sg = it.get_sub_group();
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane  = static_cast<int>(sg.get_local_linear_id());
        const int n0    = (static_cast<int>(it.get_group(1)) * NSG + sg_id) * 16;
        if (n0 >= N) return;

        const int le        = d_tile_exp[tile_id];
        const int m0        = d_tile_start[tile_id];
        const int len       = d_tile_len[tile_id];
        const int active_mt = (len + 7) >> 3; // uniform across WG: 1..MT

        const bool col_valid = (n0 + lane < N);
        const int row_n = col_valid ? (n0 + lane) : (N - 1);
        const uint8_t* wrow = W + static_cast<size_t>(le) * exp_bytes + static_cast<size_t>(row_n) * row_bytes;
        auto gp = [](const bf* p) {
            return sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(p);
        };
        const bf* Pm = P + static_cast<size_t>(m0) * K;

        MatC tot0, tot1, tot2, tot3;
        auto get_tot = [&](auto idx) -> MatC& {
            constexpr int I = decltype(idx)::value;
            if constexpr (I == 0) return tot0;
            else if constexpr (I == 1) return tot1;
            else if constexpr (I == 2) return tot2;
            else return tot3;
        };
        for_const<0, MT>([&](auto mt_c) { jm::joint_matrix_fill(sg, get_tot(mt_c), 0.0f); });

        MatB mb;
        jm::joint_matrix_fill(sg, mb, sycl::bit_cast<bf>(uint16_t(0)));

        auto dpas_step = [&](int k_off, auto& get_c, const MatC& cz, bool is_first) {
            MatA a0, a1, a2, a3;
            auto get_a = [&](auto idx) -> MatA& {
                constexpr int I = decltype(idx)::value;
                if constexpr (I == 0) return a0;
                else if constexpr (I == 1) return a1;
                else if constexpr (I == 2) return a2;
                else return a3;
            };
            // Part 0
            for_const<0, MT>([&](auto m_c) {
                constexpr int I = decltype(m_c)::value;
                if (I < active_mt)
                    jm::joint_matrix_load(sg, get_a(m_c), gp(Pm + static_cast<size_t>(I * 8) * K + k_off), K);
            });
            for_const<0, MT>([&](auto m_c) {
                constexpr int I = decltype(m_c)::value;
                if (I < active_mt) {
                    MatC& cm = get_c(m_c);
                    if (is_first) jm::joint_matrix_mad(sg, cm, get_a(m_c), mb, cz);
                    else          jm::joint_matrix_mad(sg, cm, get_a(m_c), mb, cm);
                }
            });
            // Part 1
            for_const<0, MT>([&](auto m_c) {
                constexpr int I = decltype(m_c)::value;
                if (I < active_mt)
                    jm::joint_matrix_load(sg, get_a(m_c), gp(Pm + plane + static_cast<size_t>(I * 8) * K + k_off), K);
            });
            for_const<0, MT>([&](auto m_c) {
                constexpr int I = decltype(m_c)::value;
                if (I < active_mt) {
                    MatC& cm = get_c(m_c);
                    jm::joint_matrix_mad(sg, cm, get_a(m_c), mb, cm);
                }
            });
            // Part 2
            for_const<0, MT>([&](auto m_c) {
                constexpr int I = decltype(m_c)::value;
                if (I < active_mt)
                    jm::joint_matrix_load(sg, get_a(m_c), gp(Pm + 2 * plane + static_cast<size_t>(I * 8) * K + k_off), K);
            });
            for_const<0, MT>([&](auto m_c) {
                constexpr int I = decltype(m_c)::value;
                if (I < active_mt) {
                    MatC& cm = get_c(m_c);
                    jm::joint_matrix_mad(sg, cm, get_a(m_c), mb, cm);
                }
            });
        };

        if constexpr (WType == GGML_Q8_0) {
            MatC c0, c1, c2, c3, cz;
            jm::joint_matrix_fill(sg, cz, 0.0f);
            auto get_c = [&](auto idx) -> MatC& {
                constexpr int I = decltype(idx)::value;
                if constexpr (I == 0) return c0; else if constexpr (I == 1) return c1;
                else if constexpr (I == 2) return c2; else return c3;
            };
            const int n_blocks = K / 32;
            const bool fast_pair = ((row_bytes & 3u) == 0u) && ((exp_bytes & 3u) == 0u)
                                && ((n_blocks & 1) == 0) && ((reinterpret_cast<uintptr_t>(W) & 3u) == 0u);
            if (fast_pair) {
                for (int b = 0; b < n_blocks; b += 2) {
                    const uint32_t* p = reinterpret_cast<const uint32_t*>(wrow + static_cast<size_t>(b / 2) * 68);
                    const uint32_t w0 = p[0], w1 = p[1], w2 = p[2], w3 = p[3], w4 = p[4];
                    const uint32_t w5 = p[5], w6 = p[6], w7 = p[7], w8 = p[8];
                    const float d0 = f16_bits_to_f32(static_cast<uint16_t>(w0 & 0xFFFFu));
                    const uint32_t u0[4] = {(w0 >> 16) | (w1 << 16), (w1 >> 16) | (w2 << 16),
                                            (w2 >> 16) | (w3 << 16), (w3 >> 16) | (w4 << 16)};
                    const uint32_t u1[4] = {(w4 >> 16) | (w5 << 16), (w5 >> 16) | (w6 << 16),
                                            (w6 >> 16) | (w7 << 16), (w7 >> 16) | (w8 << 16)};
                    uint16_t bv[16];
                    #pragma unroll
                    for (int e = 0; e < 16; ++e)
                        bv[e] = int_to_bf16(static_cast<int>(static_cast<int8_t>((u0[e >> 2] >> ((e & 3) * 8)) & 0xFFu)));
                    int ei = 0;
                    jm::joint_matrix_apply(sg, mb, [&](bf& x) { x = sycl::bit_cast<bf>(bv[ei++]); });
                    dpas_step(b * 32 + 0, get_c, cz, true);

                    #pragma unroll
                    for (int e = 0; e < 16; ++e)
                        bv[e] = int_to_bf16(static_cast<int>(static_cast<int8_t>((u1[e >> 2] >> ((e & 3) * 8)) & 0xFFu)));
                    ei = 0;
                    jm::joint_matrix_apply(sg, mb, [&](bf& x) { x = sycl::bit_cast<bf>(bv[ei++]); });
                    dpas_step(b * 32 + 16, get_c, cz, false);

                    for_const<0, MT>([&](auto m_c) {
                        constexpr int I = decltype(m_c)::value;
                        if (I < active_mt)
                            jm::joint_matrix_apply(sg, get_tot(m_c), get_c(m_c), [=](float& x, float& y) { x = sycl::fma(d0, y, x); });
                    });

                    const float d1 = f16_bits_to_f32(static_cast<uint16_t>(w8 >> 16));
                    const uint32_t v0[4] = {p[9],  p[10], p[11], p[12]};
                    const uint32_t v1[4] = {p[13], p[14], p[15], p[16]};
                    #pragma unroll
                    for (int e = 0; e < 16; ++e)
                        bv[e] = int_to_bf16(static_cast<int>(static_cast<int8_t>((v0[e >> 2] >> ((e & 3) * 8)) & 0xFFu)));
                    ei = 0;
                    jm::joint_matrix_apply(sg, mb, [&](bf& x) { x = sycl::bit_cast<bf>(bv[ei++]); });
                    dpas_step((b + 1) * 32 + 0, get_c, cz, true);

                    #pragma unroll
                    for (int e = 0; e < 16; ++e)
                        bv[e] = int_to_bf16(static_cast<int>(static_cast<int8_t>((v1[e >> 2] >> ((e & 3) * 8)) & 0xFFu)));
                    ei = 0;
                    jm::joint_matrix_apply(sg, mb, [&](bf& x) { x = sycl::bit_cast<bf>(bv[ei++]); });
                    dpas_step((b + 1) * 32 + 16, get_c, cz, false);

                    for_const<0, MT>([&](auto m_c) {
                        constexpr int I = decltype(m_c)::value;
                        if (I < active_mt)
                            jm::joint_matrix_apply(sg, get_tot(m_c), get_c(m_c), [=](float& x, float& y) { x = sycl::fma(d1, y, x); });
                    });
                }
            } else {
                for (int b = 0; b < n_blocks; ++b) {
                    const uint8_t* blk = wrow + static_cast<size_t>(b) * 34;
                    const float d_lane = f16_bits_to_f32(rd_u16(blk));
                    #pragma unroll
                    for (int step = 0; step < 2; ++step) {
                        const uint16_t* q16 = reinterpret_cast<const uint16_t*>(blk + 2 + step * 16);
                        uint16_t bv[16];
                        #pragma unroll
                        for (int p = 0; p < 8; ++p) {
                            uint16_t pair = q16[p];
                            bv[2 * p + 0] = int_to_bf16(static_cast<int>(static_cast<int8_t>(pair & 0xFFu)));
                            bv[2 * p + 1] = int_to_bf16(static_cast<int>(static_cast<int8_t>(pair >> 8)));
                        }
                        int ei = 0;
                        jm::joint_matrix_apply(sg, mb, [&](bf& x) { x = sycl::bit_cast<bf>(bv[ei++]); });
                        dpas_step(b * 32 + step * 16, get_c, cz, step == 0);
                    }
                    for_const<0, MT>([&](auto m_c) {
                        constexpr int I = decltype(m_c)::value;
                        if (I < active_mt)
                            jm::joint_matrix_apply(sg, get_tot(m_c), get_c(m_c), [=](float& x, float& y) { x = sycl::fma(d_lane, y, x); });
                    });
                }
            }
        } else if constexpr (WType == GGML_Q4_K || WType == GGML_Q5_K) {
            MatC c0, c1, c2, c3, cz;
            jm::joint_matrix_fill(sg, cz, 0.0f);
            auto get_c = [&](auto idx) -> MatC& {
                constexpr int I = decltype(idx)::value;
                if constexpr (I == 0) return c0; else if constexpr (I == 1) return c1;
                else if constexpr (I == 2) return c2; else return c3;
            };
            constexpr size_t BLK_BYTES = (WType == GGML_Q4_K) ? 144 : 176;
            constexpr size_t QOFF      = (WType == GGML_Q4_K) ? 16  : 48;
            const int n_blocks = K / 256;

            for (int b = 0; b < n_blocks; ++b) {
                const uint8_t* blk = wrow + static_cast<size_t>(b) * BLK_BYTES;
                sycl::uint4 hv = *reinterpret_cast<const sycl::uint4*>(blk);
                const float d    = f16_bits_to_f32(static_cast<uint16_t>(hv.x() & 0xFFFFu));
                const float dmin = f16_bits_to_f32(static_cast<uint16_t>(hv.x() >> 16));
                const uint32_t s0 = hv.y(), s1 = hv.z(), s2 = hv.w();

                sycl::uint4 qha, qhb;
                if constexpr (WType == GGML_Q5_K) {
                    const sycl::uint4* qhp = reinterpret_cast<const sycl::uint4*>(blk + 16);
                    qha = qhp[0]; qhb = qhp[1];
                }

                for (int grp = 0; grp < 4; ++grp) {
                    uint32_t sc0, mn0, sc1, mn1;
                    if (grp < 2) {
                        int sh = grp * 16;
                        sc0 = (s0 >> (sh + 0)) & 63u; mn0 = (s1 >> (sh + 0)) & 63u;
                        sc1 = (s0 >> (sh + 8)) & 63u; mn1 = (s1 >> (sh + 8)) & 63u;
                    } else {
                        int sh = (grp - 2) * 16;
                        uint32_t b0s = (s2 >> (sh + 0)) & 0xFFu, b1s = (s2 >> (sh + 8)) & 0xFFu;
                        sc0 = (b0s & 0xFu) | (((s0 >> (sh + 0)) & 0xC0u) >> 2);
                        mn0 = (b0s >> 4)   | (((s1 >> (sh + 0)) & 0xC0u) >> 2);
                        sc1 = (b1s & 0xFu) | (((s0 >> (sh + 8)) & 0xC0u) >> 2);
                        mn1 = (b1s >> 4)   | (((s1 >> (sh + 8)) & 0xC0u) >> 2);
                    }
                    const float d1 = d * static_cast<float>(sc0), dm1 = dmin * static_cast<float>(mn0);
                    const float d2 = d * static_cast<float>(sc1), dm2 = dmin * static_cast<float>(mn1);
                    const sycl::uint4* qp = reinterpret_cast<const sycl::uint4*>(blk + QOFF + grp * 32);
                    const sycl::uint4 qa = qp[0], qb = qp[1];

                    for (int sub = 0; sub < 2; ++sub) {
                        const int sh = sub * 4;
                        const int sb = grp * 2 + sub;
                        const int blk32 = b * 8 + sb;
                        const float d_sub  = (sub == 0) ? d1  : d2;
                        const float dm_sub = (sub == 0) ? dm1 : dm2;

                        #pragma unroll
                        for (int step = 0; step < 2; ++step) {
                            sycl::uint4 qv = (step == 0) ? qa : qb;
                            const uint32_t u[4] = {qv.x(), qv.y(), qv.z(), qv.w()};
                            uint32_t h[4] = {0, 0, 0, 0};
                            if constexpr (WType == GGML_Q5_K) {
                                sycl::uint4 hqv = (step == 0) ? qha : qhb;
                                h[0] = hqv.x(); h[1] = hqv.y(); h[2] = hqv.z(); h[3] = hqv.w();
                            }
                            uint16_t bv[16];
                            #pragma unroll
                            for (int e = 0; e < 16; ++e) {
                                uint32_t q = (u[e >> 2] >> ((e & 3) * 8 + sh)) & 0xFu;
                                if constexpr (WType == GGML_Q5_K) q |= ((h[e >> 2] >> ((e & 3) * 8 + sb)) & 1u) << 4;
                                bv[e] = int_to_bf16(static_cast<int>(q));
                            }
                            int ei = 0;
                            jm::joint_matrix_apply(sg, mb, [&](bf& x) { x = sycl::bit_cast<bf>(bv[ei++]); });
                            dpas_step(blk32 * 32 + step * 16, get_c, cz, step == 0);
                        }

                        const float* sx_p = SX_T + static_cast<size_t>(blk32) * Mpad + m0;
                        for_const<0, MT>([&](auto m_c) {
                            constexpr int mt = decltype(m_c)::value;
                            if (mt < active_mt) {
                                const float* sp = sx_p + mt * 8;
                                int e = 0;
                                jm::joint_matrix_apply(sg, get_tot(m_c), get_c(m_c), [&](float& x, float& y) {
                                    x = sycl::fma(d_sub, y, sycl::fma(-dm_sub, sp[e++], x));
                                });
                            }
                        });
                    }
                }
            }
        } else if constexpr (WType == GGML_Q6_K) {
            MatC c0, c1, c2, c3, cz;
            jm::joint_matrix_fill(sg, cz, 0.0f);
            auto get_c = [&](auto idx) -> MatC& {
                constexpr int I = decltype(idx)::value;
                if constexpr (I == 0) return c0; else if constexpr (I == 1) return c1;
                else if constexpr (I == 2) return c2; else return c3;
            };
            const int n_blocks = K / 256;

            for (int b = 0; b < n_blocks; ++b) {
                const uint8_t* blk = wrow + static_cast<size_t>(b) * 210;
                const uint8_t* ql = blk;
                const uint8_t* qh = blk + 128;
                const int8_t*  sc = reinterpret_cast<const int8_t*>(blk + 192);
                const float d = f16_bits_to_f32(rd_u16(blk + 208));

                for (int half_i = 0; half_i < 2; ++half_i) {
                    for (int qpart = 0; qpart < 4; ++qpart) {
                        const int ql_shift = (qpart >= 2) ? 4 : 0;
                        const int qh_shift = qpart * 2;
                        #pragma unroll
                        for (int is = 0; is < 2; ++is) {
                            sycl::uint4 lv4 = load16_a2(ql + half_i * 64 + (qpart & 1) * 32 + is * 16);
                            sycl::uint4 hv4 = load16_a2(qh + half_i * 32 + is * 16);
                            const uint32_t lv[4] = {lv4.x(), lv4.y(), lv4.z(), lv4.w()};
                            const uint32_t hv[4] = {hv4.x(), hv4.y(), hv4.z(), hv4.w()};
                            const float d_step = d * static_cast<float>(sc[half_i * 8 + qpart * 2 + is]);
                            uint16_t bv[16];
                            #pragma unroll
                            for (int e = 0; e < 16; ++e) {
                                int sh = (e & 3) * 8;
                                int q = static_cast<int>(((lv[e >> 2] >> (sh + ql_shift)) & 0xFu)
                                                       | (((hv[e >> 2] >> (sh + qh_shift)) & 3u) << 4)) - 32;
                                bv[e] = int_to_bf16(q);
                            }
                            int ei = 0;
                            jm::joint_matrix_apply(sg, mb, [&](bf& x) { x = sycl::bit_cast<bf>(bv[ei++]); });
                            dpas_step(b * 256 + half_i * 128 + qpart * 32 + is * 16, get_c, cz, true);
                            for_const<0, MT>([&](auto m_c) {
                                constexpr int I = decltype(m_c)::value;
                                if (I < active_mt)
                                    jm::joint_matrix_apply(sg, get_tot(m_c), get_c(m_c), [=](float& x, float& y) { x = sycl::fma(d_step, y, x); });
                            });
                        }
                    }
                }
            }
        } else {
            const int n_steps = K / 16;
            const sycl::uint4* w4 = reinterpret_cast<const sycl::uint4*>(wrow);
            MatC dummy;
            for (int st = 0; st < n_steps; ++st) {
                sycl::uint4 v0 = w4[st * 2 + 0], v1 = w4[st * 2 + 1];
                const uint32_t raw[8] = {v0.x(), v0.y(), v0.z(), v0.w(), v1.x(), v1.y(), v1.z(), v1.w()};
                uint16_t bv[16];
                #pragma unroll
                for (int p = 0; p < 8; ++p) {
                    if constexpr (WType == GGML_BF16) {
                        bv[2 * p + 0] = static_cast<uint16_t>(raw[p] & 0xFFFFu);
                        bv[2 * p + 1] = static_cast<uint16_t>(raw[p] >> 16);
                    } else {
                        bv[2 * p + 0] = bf_rn(f16_bits_to_f32(static_cast<uint16_t>(raw[p] & 0xFFFFu)));
                        bv[2 * p + 1] = bf_rn(f16_bits_to_f32(static_cast<uint16_t>(raw[p] >> 16)));
                    }
                }
                int ei = 0;
                jm::joint_matrix_apply(sg, mb, [&](bf& x) { x = sycl::bit_cast<bf>(bv[ei++]); });
                dpas_step(st * 16, get_tot, dummy, false);
            }
        }

        const bool fast_store = ((n0 + 16 <= N) && ((N & 15) == 0));
        auto c_ptr = c_slm.template get_multi_ptr<sycl::access::decorated::no>() + static_cast<size_t>(sg_id) * 128;
        float* c_base = &c_slm[0] + static_cast<size_t>(sg_id) * 128;
        for_const<0, MT>([&](auto mt_c) {
            constexpr int mt = decltype(mt_c)::value;
            if (mt < active_mt) {
                const int m_base = m0 + mt * 8;
                if (fast_store && (mt * 8 + 8 <= len)) {
                    jm::joint_matrix_store(
                        sg, get_tot(mt_c),
                        sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(
                            Y + static_cast<size_t>(m_base) * N + n0),
                        N, jm::layout::row_major);
                } else {
                    jm::joint_matrix_store(sg, get_tot(mt_c), c_ptr, 16, jm::layout::row_major);
                    sycl::group_barrier(sg);
                    if (col_valid) {
                        #pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            if (mt * 8 + e < len) {
                                Y[static_cast<size_t>(m_base + e) * N + (n0 + lane)] = c_base[e * 16 + lane];
                            }
                        }
                    }
                    sycl::group_barrier(sg);
                }
            }
        });
    }
};

template <uint32_t WType, int MT>
inline void launch_moe_grouped_xmx_gemm(
    sycl::queue& q,
    const uint8_t* W,
    const sycl::ext::oneapi::bfloat16* dP,
    const float* dSX,
    float* Y_grp,
    const MoeGroupPlan& plan,
    int N, int K, int Mpad
) {
    constexpr int NSG = MoeGroupedXmxGemmKernel<WType, MT>::NSG;
    constexpr int SG  = MoeGroupedXmxGemmKernel<WType, MT>::SG;
    const size_t row_bytes = ggml_row_bytes(WType, K);
    const size_t exp_bytes = row_bytes * static_cast<size_t>(N);
    const size_t plane = static_cast<size_t>(Mpad) * K;
    const int gm = plan.max_tiles;
    const int gn = (N + NSG * 16 - 1) / (NSG * 16);

    prof_emit(q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> c_slm(NSG * 128, h);
        h.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(gm, gn * NSG * SG), sycl::range<2>(1, NSG * SG)),
            MoeGroupedXmxGemmKernel<WType, MT>{
                W, dP, dSX, Y_grp,
                plan.d_num_tiles, plan.d_tile_exp, plan.d_tile_start, plan.d_tile_len,
                row_bytes, exp_bytes, plane, N, K, Mpad, c_slm
            }
        );
    }));
}

// Dispatch helper for MoeGroupedXmxGemmKernel across all 6 XMX types & MT in {1, 2, 4}
inline void dispatch_moe_grouped_xmx_gemm(
    sycl::queue& q, uint32_t wtype, int mt,
    const uint8_t* W, const sycl::ext::oneapi::bfloat16* dP, const float* dSX,
    float* Y_grp, const MoeGroupPlan& plan, int N, int K, int Mpad
) {
    auto run_mt = [&](auto tag) {
        constexpr uint32_t T = decltype(tag)::value;
        if (mt == 4)      launch_moe_grouped_xmx_gemm<T, 4>(q, W, dP, dSX, Y_grp, plan, N, K, Mpad);
        else if (mt == 2) launch_moe_grouped_xmx_gemm<T, 2>(q, W, dP, dSX, Y_grp, plan, N, K, Mpad);
        else              launch_moe_grouped_xmx_gemm<T, 1>(q, W, dP, dSX, Y_grp, plan, N, K, Mpad);
    };
    switch (wtype) {
        case GGML_Q8_0: run_mt(std::integral_constant<uint32_t, GGML_Q8_0>{}); break;
        case GGML_Q4_K: run_mt(std::integral_constant<uint32_t, GGML_Q4_K>{}); break;
        case GGML_Q5_K: run_mt(std::integral_constant<uint32_t, GGML_Q5_K>{}); break;
        case GGML_Q6_K: run_mt(std::integral_constant<uint32_t, GGML_Q6_K>{}); break;
        case GGML_BF16: run_mt(std::integral_constant<uint32_t, GGML_BF16>{}); break;
        case GGML_F16:  run_mt(std::integral_constant<uint32_t, GGML_F16>{});  break;
        default: throw std::runtime_error("dispatch_moe_grouped_xmx_gemm unsupported type: " + std::to_string(wtype));
    }
}

// Fused GeGLU/SwiGLU + exact bf16_split3 directly into P_down (ZERO d_moe_act memory roundtrip!)
template <bool USE_GEGLU>
inline void launch_moe_act_and_split_x(
    sycl::queue& q,
    const float* gate_grp,
    const float* up_grp,
    size_t gu_row_stride,
    const int32_t* d_num_tiles,
    sycl::ext::oneapi::bfloat16* P_down,
    float* SX_T_down,
    int Mpad, int FF_exp
) {
    const int n_blk32 = FF_exp / 32;
    const size_t plane = static_cast<size_t>(Mpad) * FF_exp;
    const int total_sg = Mpad * n_blk32;
    constexpr int WG_SG = 16;
    const int num_wgs = (total_sg + WG_SG - 1) / WG_SG;
    prof_emit(q.parallel_for(
        sycl::nd_range<1>(num_wgs * WG_SG * B70_SG, WG_SG * B70_SG),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(B70_SG)]] {
            auto sg = it.get_sub_group();
            int sg_id = static_cast<int>(it.get_group(0)) * WG_SG + static_cast<int>(sg.get_group_linear_id());
            if (sg_id >= total_sg) return;
            int lane = static_cast<int>(sg.get_local_linear_id());
            int pos  = sg_id / n_blk32;
            int b    = sg_id % n_blk32;
            int k0   = b * 32;
            int active_pairs = d_num_tiles[1];
            float v0 = 0.0f, v1 = 0.0f;
            if (pos < active_pairs) {
                const float* gp = gate_grp + static_cast<size_t>(pos) * gu_row_stride + k0;
                const float* up = up_grp   + static_cast<size_t>(pos) * gu_row_stride + k0;
                float g0 = gp[lane],      u0 = up[lane];
                float g1 = gp[16 + lane], u1 = up[16 + lane];
                if constexpr (USE_GEGLU) {
                    constexpr float kSqrt2OverPi = 0.7978845608028654f;
                    v0 = 0.5f * g0 * (1.0f + sycl::tanh(kSqrt2OverPi * (g0 + 0.044715f * g0 * g0 * g0))) * u0;
                    v1 = 0.5f * g1 * (1.0f + sycl::tanh(kSqrt2OverPi * (g1 + 0.044715f * g1 * g1 * g1))) * u1;
                } else {
                    v0 = (g0 / (1.0f + sycl::exp(-g0))) * u0;
                    v1 = (g1 / (1.0f + sycl::exp(-g1))) * u1;
                }
            }
            uint16_t a0, a1, a2, b0, b1, b2;
            bf16_split3(v0, a0, a1, a2);
            bf16_split3(v1, b0, b1, b2);
            size_t off = static_cast<size_t>(pos) * FF_exp + k0 + lane;
            using bf = sycl::ext::oneapi::bfloat16;
            P_down[0 * plane + off]      = sycl::bit_cast<bf>(a0);
            P_down[1 * plane + off]      = sycl::bit_cast<bf>(a1);
            P_down[2 * plane + off]      = sycl::bit_cast<bf>(a2);
            P_down[0 * plane + off + 16] = sycl::bit_cast<bf>(b0);
            P_down[1 * plane + off + 16] = sycl::bit_cast<bf>(b1);
            P_down[2 * plane + off + 16] = sycl::bit_cast<bf>(b2);
            if (SX_T_down) {
                float sx = sycl::reduce_over_group(sg, v0 + v1, sycl::plus<float>());
                if (lane == 0) SX_T_down[static_cast<size_t>(b) * Mpad + pos] = sx;
            }
        }
    ));
}

// Activation + slot-ordered write for standalone launch_moe_gate_up_act calls
template <bool USE_GEGLU>
inline void launch_moe_act_scatter(
    sycl::queue& q,
    const float* gate_grp,
    const float* up_grp,
    size_t gu_row_stride,
    const int32_t* d_slot_to_pos,
    float* act_out,
    int total_pairs, int FF_exp
) {
    const int total = total_pairs * FF_exp;
    constexpr int WG = 256;
    const int glob = ((total + WG - 1) / WG) * WG;
    prof_emit(q.parallel_for(sycl::nd_range<1>(glob, WG), [=](sycl::nd_item<1> it) {
        int idx = static_cast<int>(it.get_global_id(0));
        if (idx >= total) return;
        int slot = idx / FF_exp;
        int col  = idx % FF_exp;
        int pos  = d_slot_to_pos[slot];
        if (pos < 0) {
            act_out[idx] = 0.0f;
            return;
        }
        float gv = gate_grp[static_cast<size_t>(pos) * gu_row_stride + col];
        float uv = up_grp[static_cast<size_t>(pos) * gu_row_stride + col];
        float a;
        if constexpr (USE_GEGLU) {
            constexpr float kSqrt2OverPi = 0.7978845608028654f;
            a = 0.5f * gv * (1.0f + sycl::tanh(kSqrt2OverPi * (gv + 0.044715f * gv * gv * gv)));
        } else {
            a = gv / (1.0f + sycl::exp(-gv));
        }
        act_out[idx] = a * uv;
    }));
}

// Deterministic Zero-Atomic Weighted Reduce across k_i = 0..top_k-1 in strict ascending order!
inline void launch_moe_weighted_reduce(
    sycl::queue& q,
    const float* d_down_grp,      // [active_pairs, E]
    const int32_t* d_slot_to_pos, // [M * top_k]
    const float* exp_wts,         // [M * top_k]
    float* out,                   // [M, E]
    int M, int top_k, int E,
    bool add_to_out
) {
    const int total = M * E;
    constexpr int WG = 256;
    const int glob = ((total + WG - 1) / WG) * WG;
    prof_emit(q.parallel_for(sycl::nd_range<1>(glob, WG), [=](sycl::nd_item<1> it) {
        int idx = static_cast<int>(it.get_global_id(0));
        if (idx >= total) return;
        int m   = idx / E;
        int col = idx % E;
        const size_t base = static_cast<size_t>(m) * top_k;
        float sum = 0.0f;
        for (int k_i = 0; k_i < top_k; ++k_i) {
            int pos = d_slot_to_pos[base + k_i];
            if (pos >= 0) {
                float wt = exp_wts[base + k_i];
                sum = mac(sum, wt, d_down_grp[static_cast<size_t>(pos) * E + col]);
            }
        }
        if (add_to_out) out[idx] += sum;
        else            out[idx]  = sum;
    }));
}

// Standalone XMX Grouped Gate+Up+Act (writes slot-ordered act_out[M*top_k, FF_exp])
inline void launch_moe_gate_up_act_xmx(
    sycl::queue& q, uint32_t wtype, bool use_geglu,
    const uint8_t* W_gate, const uint8_t* W_up,
    const float* X, const int32_t* exp_ids, float* act_out,
    int M, int top_k, int FF_exp, int K,
    int exp_lo = 0, int exp_hi = 1 << 30
) {
    const int mt = moe_choose_mt(M, top_k, exp_lo, exp_hi);
    const int m_tile = mt * 8;
    const int total_pairs = M * top_k;
    const int max_tiles = moe_max_tiles_bound(total_pairs, m_tile, exp_lo, exp_hi);
    const int Mpad = total_pairs + m_tile;
    const bool has_dmin = (wtype == GGML_Q4_K || wtype == GGML_Q5_K);

    const size_t up_off = (static_cast<size_t>(total_pairs) * FF_exp + 15u) & ~size_t(15u);
    const size_t need_work = W_up ? (up_off + static_cast<size_t>(total_pairs) * FF_exp)
                                  : (static_cast<size_t>(total_pairs) * (2 * FF_exp));

    MoeGroupPlan plan;
    plan.m_tile = m_tile;
    float* d_work = nullptr;
    moe_scratch_pool().acquire(q, max_tiles, total_pairs, need_work, plan, d_work);

    sycl::ext::oneapi::bfloat16* dP = nullptr;
    float* dSX = nullptr;
    const size_t need_p  = 3u * static_cast<size_t>(Mpad) * K;
    const size_t need_sx = has_dmin ? (static_cast<size_t>(Mpad) * (K / 32)) : 0u;
    xmx_scratch_pool().acquire(q, need_p, need_sx, dP, dSX);

    launch_moe_group_plan(q, exp_ids, M, top_k, exp_lo, exp_hi, m_tile, plan);
    launch_xmx_split_x_gathered(q, X, plan.d_sorted_tok, plan.d_num_tiles, dP, has_dmin ? dSX : nullptr, Mpad, K);

    const float* gate_grp = d_work;
    const float* up_grp   = nullptr;
    size_t gu_stride = 0;
    if (!W_up) {
        dispatch_moe_grouped_xmx_gemm(q, wtype, mt, W_gate, dP, dSX, d_work, plan, 2 * FF_exp, K, Mpad);
        up_grp = d_work + FF_exp;
        gu_stride = static_cast<size_t>(2 * FF_exp);
    } else {
        dispatch_moe_grouped_xmx_gemm(q, wtype, mt, W_gate, dP, dSX, d_work,          plan, FF_exp, K, Mpad);
        dispatch_moe_grouped_xmx_gemm(q, wtype, mt, W_up,   dP, dSX, d_work + up_off, plan, FF_exp, K, Mpad);
        up_grp = d_work + up_off;
        gu_stride = static_cast<size_t>(FF_exp);
    }

    if (use_geglu) launch_moe_act_scatter<true>(q, gate_grp, up_grp, gu_stride, plan.d_slot_to_pos, act_out, total_pairs, FF_exp);
    else           launch_moe_act_scatter<false>(q, gate_grp, up_grp, gu_stride, plan.d_slot_to_pos, act_out, total_pairs, FF_exp);
}

// Standalone XMX Grouped Down + Deterministic Reduce (reads slot-ordered act_in[M*top_k, FF_exp])
inline void launch_moe_down_reduce_xmx(
    sycl::queue& q, uint32_t wtype,
    const uint8_t* W_down, const float* act_in,
    const int32_t* exp_ids, const float* exp_wts, float* out,
    int M, int top_k, int E, int FF_exp,
    bool add_to_out = false,
    int exp_lo = 0, int exp_hi = 1 << 30
) {
    const int mt = moe_choose_mt(M, top_k, exp_lo, exp_hi);
    const int m_tile = mt * 8;
    const int total_pairs = M * top_k;
    const int max_tiles = moe_max_tiles_bound(total_pairs, m_tile, exp_lo, exp_hi);
    const int Mpad = total_pairs + m_tile;
    const bool has_dmin = (wtype == GGML_Q4_K || wtype == GGML_Q5_K);

    MoeGroupPlan plan;
    plan.m_tile = m_tile;
    float* d_work = nullptr;
    moe_scratch_pool().acquire(q, max_tiles, total_pairs, static_cast<size_t>(total_pairs) * E, plan, d_work);

    sycl::ext::oneapi::bfloat16* dP = nullptr;
    float* dSX = nullptr;
    const size_t need_p  = 3u * static_cast<size_t>(Mpad) * FF_exp;
    const size_t need_sx = has_dmin ? (static_cast<size_t>(Mpad) * (FF_exp / 32)) : 0u;
    xmx_scratch_pool().acquire(q, need_p, need_sx, dP, dSX);

    launch_moe_group_plan(q, exp_ids, M, top_k, exp_lo, exp_hi, m_tile, plan);
    launch_xmx_split_x_gathered(q, act_in, plan.d_sorted_slot, plan.d_num_tiles, dP, has_dmin ? dSX : nullptr, Mpad, FF_exp);
    dispatch_moe_grouped_xmx_gemm(q, wtype, mt, W_down, dP, dSX, d_work, plan, E, FF_exp, Mpad);
    launch_moe_weighted_reduce(q, d_work, plan.d_slot_to_pos, exp_wts, out, M, top_k, E, add_to_out);
}

// Fused Full MoE FFN XMX DPAS (1 Grouping Plan + Fused Gate+Up -> Act+SplitX -> Down -> Deterministic Reduce!)
inline void launch_moe_ffn_xmx(
    sycl::queue& q,
    uint32_t w_gu_type, uint32_t w_down_type, bool use_geglu,
    const uint8_t* W_gate, const uint8_t* W_up, const uint8_t* W_down,
    const float* X, const int32_t* exp_ids, const float* exp_wts, float* out,
    int M, int top_k, int FF_exp, int E,
    bool add_to_out = false,
    int exp_lo = 0, int exp_hi = 1 << 30
) {
    const int mt = moe_choose_mt(M, top_k, exp_lo, exp_hi);
    const int m_tile = mt * 8;
    const int total_pairs = M * top_k;
    const int max_tiles = moe_max_tiles_bound(total_pairs, m_tile, exp_lo, exp_hi);
    const int Mpad = total_pairs + m_tile;

    const bool gu_has_dmin   = (w_gu_type   == GGML_Q4_K || w_gu_type   == GGML_Q5_K);
    const bool down_has_dmin = (w_down_type == GGML_Q4_K || w_down_type == GGML_Q5_K);

    const size_t up_off = (static_cast<size_t>(total_pairs) * FF_exp + 15u) & ~size_t(15u);
    const size_t gu_work = W_up ? (up_off + static_cast<size_t>(total_pairs) * FF_exp)
                                : (static_cast<size_t>(total_pairs) * (2 * FF_exp));
    const size_t dn_work = static_cast<size_t>(total_pairs) * E;
    const size_t need_work = std::max(gu_work, dn_work);

    MoeGroupPlan plan;
    plan.m_tile = m_tile;
    float* d_work = nullptr;
    moe_scratch_pool().acquire(q, max_tiles, total_pairs, need_work, plan, d_work);

    const size_t max_k = static_cast<size_t>(std::max(E, FF_exp));
    const size_t need_p  = 3u * static_cast<size_t>(Mpad) * max_k;
    const size_t need_sx = (gu_has_dmin || down_has_dmin) ? (static_cast<size_t>(Mpad) * (max_k / 32)) : 0u;
    sycl::ext::oneapi::bfloat16* dP = nullptr;
    float* dSX = nullptr;
    xmx_scratch_pool().acquire(q, need_p, need_sx, dP, dSX);

    // 1. Build expert grouping plan ONCE on GPU
    const double active_exp_est = std::min<double>(
        static_cast<double>(exp_hi - exp_lo),
        static_cast<double>(M) * static_cast<double>(top_k)
    );
    const double gu_b = active_exp_est * static_cast<double>(ggml_row_bytes(w_gu_type, E)) * static_cast<double>(2 * FF_exp);
    const double dn_b = active_exp_est * static_cast<double>(ggml_row_bytes(w_down_type, FF_exp)) * static_cast<double>(E);
    prof_set_sub_phase("moe_gate_up", gu_b);
    launch_moe_group_plan(q, exp_ids, M, top_k, exp_lo, exp_hi, m_tile, plan);

    // 2. Gather + exact bf16_split3 of X[M, E] -> P[3][Mpad][E]
    launch_xmx_split_x_gathered(q, X, plan.d_sorted_tok, plan.d_num_tiles, dP, gu_has_dmin ? dSX : nullptr, Mpad, E);

    // 3. Grouped XMX DPAS Gate + Up -> d_work
    const float* gate_grp = d_work;
    const float* up_grp   = nullptr;
    size_t gu_stride = 0;
    if (!W_up) {
        dispatch_moe_grouped_xmx_gemm(q, w_gu_type, mt, W_gate, dP, dSX, d_work, plan, 2 * FF_exp, E, Mpad);
        up_grp = d_work + FF_exp;
        gu_stride = static_cast<size_t>(2 * FF_exp);
    } else {
        dispatch_moe_grouped_xmx_gemm(q, w_gu_type, mt, W_gate, dP, dSX, d_work,          plan, FF_exp, E, Mpad);
        dispatch_moe_grouped_xmx_gemm(q, w_gu_type, mt, W_up,   dP, dSX, d_work + up_off, plan, FF_exp, E, Mpad);
        up_grp = d_work + up_off;
        gu_stride = static_cast<size_t>(FF_exp);
    }

    // 4. Fused GeGLU/SwiGLU + exact bf16_split3 directly into P_down[3][Mpad][FF_exp] (zero d_moe_act write!)
    if (use_geglu) launch_moe_act_and_split_x<true>(q, gate_grp, up_grp, gu_stride, plan.d_num_tiles, dP, down_has_dmin ? dSX : nullptr, Mpad, FF_exp);
    else           launch_moe_act_and_split_x<false>(q, gate_grp, up_grp, gu_stride, plan.d_num_tiles, dP, down_has_dmin ? dSX : nullptr, Mpad, FF_exp);

    // 5. Grouped XMX DPAS Down -> d_work[active_pairs, E] (reusing d_work safely after Step 4!)
    prof_set_sub_phase("moe_down", dn_b);
    dispatch_moe_grouped_xmx_gemm(q, w_down_type, mt, W_down, dP, dSX, d_work, plan, E, FF_exp, Mpad);

    // 6. Deterministic zero-atomic weighted reduce in strict ascending k=0..top_k-1 order!
    launch_moe_weighted_reduce(q, d_work, plan.d_slot_to_pos, exp_wts, out, M, top_k, E, add_to_out);
}

inline void launch_moe_gate_up_act(
    sycl::queue& q, uint32_t wtype, bool use_geglu,
    const uint8_t* W_gate, const uint8_t* W_up,
    const float* X, const int32_t* exp_ids, float* act_out,
    int M, int top_k, int FF_exp, int K,
    int exp_lo = 0, int exp_hi = 1 << 30
) {
    static const bool use_xmx     = env_flag("B70_XMX_PREFILL", true);
    static const bool use_moe_xmx = env_flag("B70_MOE_XMX", true);
    const int n_out = W_up ? FF_exp : (2 * FF_exp);
    if (use_xmx && use_moe_xmx && M >= 4 && moe_xmx_type_supported(wtype, K, n_out)) {
        launch_moe_gate_up_act_xmx(q, wtype, use_geglu, W_gate, W_up, X, exp_ids, act_out, M, top_k, FF_exp, K, exp_lo, exp_hi);
        return;
    }
    launch_moe_gate_up_act_scalar(q, wtype, use_geglu, W_gate, W_up, X, exp_ids, act_out, M, top_k, FF_exp, K, exp_lo, exp_hi);
}

inline void launch_moe_down_reduce(
    sycl::queue& q, uint32_t wtype,
    const uint8_t* W_down, const float* act_in,
    const int32_t* exp_ids, const float* exp_wts, float* out,
    int M, int top_k, int E, int FF_exp,
    bool add_to_out = false,
    int exp_lo = 0, int exp_hi = 1 << 30
) {
    static const bool use_xmx     = env_flag("B70_XMX_PREFILL", true);
    static const bool use_moe_xmx = env_flag("B70_MOE_XMX", true);
    if (use_xmx && use_moe_xmx && M >= 4 && moe_xmx_type_supported(wtype, FF_exp, E)) {
        launch_moe_down_reduce_xmx(q, wtype, W_down, act_in, exp_ids, exp_wts, out, M, top_k, E, FF_exp, add_to_out, exp_lo, exp_hi);
        return;
    }
    launch_moe_down_reduce_scalar(q, wtype, W_down, act_in, exp_ids, exp_wts, out, M, top_k, E, FF_exp, add_to_out, exp_lo, exp_hi);
}

inline void launch_moe_ffn(
    sycl::queue& q,
    uint32_t w_gu_type, uint32_t w_down_type, bool use_geglu,
    const uint8_t* W_gate, const uint8_t* W_up, const uint8_t* W_down,
    const float* X, const int32_t* exp_ids, const float* exp_wts,
    float* d_moe_act_scratch, float* out,
    int M, int top_k, int FF_exp, int E,
    bool add_to_out = false,
    int exp_lo = 0, int exp_hi = 1 << 30
) {
    static const bool use_xmx     = env_flag("B70_XMX_PREFILL", true);
    static const bool use_moe_xmx = env_flag("B70_MOE_XMX", true);
    const int n_gu = W_up ? FF_exp : (2 * FF_exp);
    if (use_xmx && use_moe_xmx && M >= 4 && (FF_exp % 32 == 0) &&
        moe_xmx_type_supported(w_gu_type, E, n_gu) &&
        moe_xmx_type_supported(w_down_type, FF_exp, E)) {
        launch_moe_ffn_xmx(q, w_gu_type, w_down_type, use_geglu, W_gate, W_up, W_down,
                           X, exp_ids, exp_wts, out, M, top_k, FF_exp, E, add_to_out, exp_lo, exp_hi);
        return;
    }
    launch_moe_gate_up_act(q, w_gu_type, use_geglu, W_gate, W_up, X, exp_ids, d_moe_act_scratch,
                           M, top_k, FF_exp, E, exp_lo, exp_hi);
    launch_moe_down_reduce(q, w_down_type, W_down, d_moe_act_scratch, exp_ids, exp_wts, out,
                           M, top_k, E, FF_exp, add_to_out, exp_lo, exp_hi);
}

// -----------------------------------------------------------------------------
// 6. GPU Embedding Lookup (with optional scale) & Deterministic Argmax (single or batched!)
// -----------------------------------------------------------------------------
inline void launch_embed_lookup(
    sycl::queue& q, uint32_t wtype, const uint8_t* W, const int32_t* token_ids,
    float* out, int M, int embd, float scale = 1.0f
) {
    const size_t row_bytes = ggml_row_bytes(wtype, embd);
    const int wg = 256;
    const int blocks_per_row = (embd + wg - 1) / wg;
    prof_emit(q.parallel_for(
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
                float d = f16_bits_to_f32(rd_u16(blk)), dmin = f16_bits_to_f32(rd_u16(blk + 2));
                int grp = r / 64, sub = (r % 64) / 32, l = r & 31;
                uint8_t sc, mn; get_scale_min_k4(grp * 2 + sub, blk + 4, sc, mn);
                uint8_t byte = blk[16 + grp * 32 + l];
                int qv = (sub == 0) ? (byte & 0x0F) : (byte >> 4);
                val = d * static_cast<float>(sc) * static_cast<float>(qv) - dmin * static_cast<float>(mn);
            } else if (wtype == GGML_Q5_K) {
                int b = k / 256, r = k & 255;
                const uint8_t* blk = row + static_cast<size_t>(b) * 176;
                float d = f16_bits_to_f32(rd_u16(blk)), dmin = f16_bits_to_f32(rd_u16(blk + 2));
                int grp = r / 64, sub = (r % 64) / 32, l = r & 31;
                uint8_t sc, mn; get_scale_min_k4(grp * 2 + sub, blk + 4, sc, mn);
                uint8_t byte = blk[48 + grp * 32 + l], hb = blk[16 + l];
                uint8_t bit = static_cast<uint8_t>(1u << (grp * 2 + sub));
                int qv = ((sub == 0) ? (byte & 0x0F) : (byte >> 4)) + ((hb & bit) ? 16 : 0);
                val = d * static_cast<float>(sc) * static_cast<float>(qv) - dmin * static_cast<float>(mn);
            } else if (wtype == GGML_Q6_K) {
                int b = k / 256, r = k & 255;
                const uint8_t* blk = row + static_cast<size_t>(b) * 210;
                int half_idx = r / 128, hr = r & 127, qpart = hr / 32, l = hr & 31;
                const uint8_t* ql = blk + half_idx * 64, *qh = blk + 128 + half_idx * 32;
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
                val = f16_bits_to_f32(rd_u16(blk)) * iq4nl_val((i < 16) ? (byte & 0x0F) : (byte >> 4));
            } else if (wtype == GGML_IQ4_XS) {
                int b = k / 256, r = k & 255;
                const uint8_t* blk = row + static_cast<size_t>(b) * 136;
                float d = f16_bits_to_f32(rd_u16(blk));
                uint16_t scales_h = rd_u16(blk + 2);
                const uint8_t* scales_l = blk + 4;
                int ib = r / 32, j = r & 31;
                int ls = ((scales_l[ib / 2] >> (4 * (ib & 1))) & 0x0F) | (((scales_h >> (2 * ib)) & 3) << 4);
                uint8_t byte = blk[8 + ib * 16 + (j & 15)];
                val = d * static_cast<float>(ls - 32) * iq4nl_val((j < 16) ? (byte & 0x0F) : (byte >> 4));
            } else if (wtype == GGML_F16) {
                val = f16_bits_to_f32(rd_u16(row + k * 2));
            } else if (wtype == GGML_BF16) {
                val = bf16_bits_to_f32(rd_u16(row + k * 2));
            } else if (wtype == GGML_F32) {
                val = rd_f32(row + k * 4);
            }
            out[static_cast<size_t>(m) * embd + k] = val * scale;
        }
    ));
}

// Batched Deterministic Argmax (handles B=1 single decode OR B<=32 wide batching!)
inline void launch_argmax_batched(sycl::queue& q, const float* logits, int B, int vocab_size, int32_t* out_ids) {
    constexpr int WG = 256;
    prof_emit(q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> smax(WG, h);
        sycl::local_accessor<int32_t, 1> sidx(WG, h);
        h.parallel_for(sycl::nd_range<1>(B * WG, WG), [=](sycl::nd_item<1> it) {
            int b = static_cast<int>(it.get_group(0));
            int tid = static_cast<int>(it.get_local_id(0));
            const float* lb = logits + static_cast<size_t>(b) * vocab_size;
            float best_v = -1e38f;
            int32_t best_i = 0;
            for (int i = tid; i < vocab_size; i += WG) {
                float v = lb[i];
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
            if (tid == 0) out_ids[b] = sidx[0];
        });
    }));
}

inline void launch_argmax(sycl::queue& q, const float* logits, int vocab_size, int32_t* out_id) {
    launch_argmax_batched(q, logits, 1, vocab_size, out_id);
}

} // namespace b70
