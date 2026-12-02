#pragma once
// ops_kernels.hpp — RMSNorm, per-head QK-norm, RoPE (Norm/NeoX/Partial/LongRoPE),
// FP16 (lossless) & Q8_0 (balanced) KV cache write + parallel online-softmax GQA attention, SwiGLU.

#include <sycl/sycl.hpp>
#include <cmath>
#include <cstdint>

namespace b70 {

// -----------------------------------------------------------------------------
// RMSNorm: out[m, i] = x[m, i] * rsqrt(mean(x[m]^2) + eps) * weight[i]
// -----------------------------------------------------------------------------
inline void launch_rmsnorm(
    sycl::queue& q,
    const float* x,
    const float* weight,
    float* out,
    int M, int D, float eps
) {
    constexpr int WG = 256;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> ssum(WG, h);
        h.parallel_for(sycl::nd_range<1>(M * WG, WG), [=](sycl::nd_item<1> it) {
            int m = static_cast<int>(it.get_group(0));
            int tid = static_cast<int>(it.get_local_id(0));
            const float* xm = x + static_cast<size_t>(m) * D;
            float* om = out + static_cast<size_t>(m) * D;
            float s = 0.0f;
            for (int i = tid; i < D; i += WG) {
                float v = xm[i];
                s += v * v;
            }
            ssum[tid] = s;
            it.barrier(sycl::access::fence_space::local_space);
            for (int st = WG / 2; st > 0; st >>= 1) {
                if (tid < st) ssum[tid] += ssum[tid + st];
                it.barrier(sycl::access::fence_space::local_space);
            }
            float inv = sycl::rsqrt(ssum[0] / static_cast<float>(D) + eps);
            for (int i = tid; i < D; i += WG) {
                om[i] = xm[i] * inv * weight[i];
            }
        });
    });
}

// -----------------------------------------------------------------------------
// Per-head RMSNorm in-place (for Qwen3 attn_q_norm / attn_k_norm)
// buf: [M, n_heads, head_dim]
// -----------------------------------------------------------------------------
inline void launch_head_rmsnorm(
    sycl::queue& q,
    float* buf,
    const float* weight,
    int M, int n_heads, int head_dim, float eps
) {
    constexpr int SG = 16;
    const int total_heads = M * n_heads;
    const int wg_heads = 16; // 256 work-items/WG
    const int num_wgs = (total_heads + wg_heads - 1) / wg_heads;
    q.parallel_for(
        sycl::nd_range<1>(num_wgs * wg_heads * SG, wg_heads * SG),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            auto sg = it.get_sub_group();
            int sg_id = static_cast<int>(sg.get_group_linear_id());
            int lane  = static_cast<int>(sg.get_local_linear_id());
            int idx   = static_cast<int>(it.get_group(0)) * wg_heads + sg_id;
            if (idx >= total_heads) return;
            float* hptr = buf + static_cast<size_t>(idx) * head_dim;
            float s = 0.0f;
            for (int i = lane; i < head_dim; i += SG) {
                float v = hptr[i];
                s += v * v;
            }
            s = sycl::reduce_over_group(sg, s, sycl::plus<float>());
            float inv = sycl::rsqrt(s / static_cast<float>(head_dim) + eps);
            for (int i = lane; i < head_dim; i += SG) {
                hptr[i] = hptr[i] * inv * weight[i];
            }
        }
    );
}

// -----------------------------------------------------------------------------
// RoPE in-place on [M, n_heads, head_dim] at positions pos0 .. pos0+M-1
// Supports NORM (paired 2i, 2i+1), NEOX (half-split i, i+rope_dim/2),
// partial rope_dim <= head_dim, and optional LongRoPE factors[rope_dim/2].
// -----------------------------------------------------------------------------
inline void launch_rope(
    sycl::queue& q,
    float* buf,
    int M, int n_heads, int head_dim, int rope_dim,
    int pos0, float theta, bool neox,
    const float* rope_factors = nullptr
) {
    const int half = rope_dim / 2;
    const int total = M * n_heads * half;
    const int wg = 256;
    const int glob = ((total + wg - 1) / wg) * wg;
    q.parallel_for(
        sycl::nd_range<1>(glob, wg),
        [=](sycl::nd_item<1> it) {
            int g = static_cast<int>(it.get_global_id(0));
            if (g >= total) return;
            int i = g % half;
            int tmp = g / half;
            int h = tmp % n_heads;
            int m = tmp / n_heads;
            int pos = pos0 + m;

            float freq = sycl::pow(theta, -2.0f * static_cast<float>(i) / static_cast<float>(rope_dim));
            if (rope_factors) freq /= rope_factors[i];
            float angle = static_cast<float>(pos) * freq;
            float c = sycl::cos(angle);
            float s = sycl::sin(angle);

            float* p = buf + (static_cast<size_t>(m) * n_heads + h) * head_dim;
            int i0 = neox ? i : (2 * i);
            int i1 = neox ? (i + half) : (2 * i + 1);
            float x0 = p[i0];
            float x1 = p[i1];
            p[i0] = x0 * c - x1 * s;
            p[i1] = x0 * s + x1 * c;
        }
    );
}

// -----------------------------------------------------------------------------
// Unpack fused QKV [M, (nh + 2*nkv)*hd] -> separate Q, K, V (for Phi-3/Phi-4)
// -----------------------------------------------------------------------------
inline void launch_split_qkv(
    sycl::queue& q,
    const float* qkv,
    float* Q, float* K, float* V,
    int M, int q_dim, int kv_dim
) {
    const int total_dim = q_dim + 2 * kv_dim;
    const int total = M * total_dim;
    const int wg = 256;
    const int glob = ((total + wg - 1) / wg) * wg;
    q.parallel_for(sycl::nd_range<1>(glob, wg), [=](sycl::nd_item<1> it) {
        int g = static_cast<int>(it.get_global_id(0));
        if (g >= total) return;
        int m = g / total_dim;
        int c = g % total_dim;
        float v = qkv[g];
        if (c < q_dim)               Q[static_cast<size_t>(m) * q_dim  + c] = v;
        else if (c < q_dim + kv_dim) K[static_cast<size_t>(m) * kv_dim + (c - q_dim)] = v;
        else                         V[static_cast<size_t>(m) * kv_dim + (c - q_dim - kv_dim)] = v;
    });
}

// -----------------------------------------------------------------------------
// KV Cache Write: FP16 (lossless) OR Q8_0 (balanced, per-32 scale)
// Cache layout: [max_ctx, n_kv_heads, head_dim]
// -----------------------------------------------------------------------------
inline void launch_kv_write_f16(
    sycl::queue& q,
    const float* K, const float* V,
    sycl::half* k_cache, sycl::half* v_cache,
    int M, int pos0, int n_kv_heads, int head_dim
) {
    const int kv_dim = n_kv_heads * head_dim;
    const int total = M * kv_dim;
    const int wg = 256;
    const int glob = ((total + wg - 1) / wg) * wg;
    q.parallel_for(sycl::nd_range<1>(glob, wg), [=](sycl::nd_item<1> it) {
        int g = static_cast<int>(it.get_global_id(0));
        if (g >= total) return;
        int m = g / kv_dim;
        int c = g % kv_dim;
        size_t dst = static_cast<size_t>(pos0 + m) * kv_dim + c;
        k_cache[dst] = static_cast<sycl::half>(K[g]);
        v_cache[dst] = static_cast<sycl::half>(V[g]);
    });
}

inline void launch_kv_write_q8(
    sycl::queue& q,
    const float* K, const float* V,
    int8_t* k_q8, sycl::half* k_sc,
    int8_t* v_q8, sycl::half* v_sc,
    int M, int pos0, int n_kv_heads, int head_dim
) {
    const int kv_dim = n_kv_heads * head_dim;
    const int n_blks = kv_dim / 32;
    const int total_blks = M * n_blks;
    const int wg = 128;
    const int glob = ((total_blks + wg - 1) / wg) * wg;
    q.parallel_for(sycl::nd_range<1>(glob, wg), [=](sycl::nd_item<1> it) {
        int gb = static_cast<int>(it.get_global_id(0));
        if (gb >= total_blks) return;
        int m = gb / n_blks;
        int b = gb % n_blks;
        size_t src0 = static_cast<size_t>(m) * kv_dim + b * 32;
        size_t dst0 = static_cast<size_t>(pos0 + m) * kv_dim + b * 32;
        size_t sc_i = static_cast<size_t>(pos0 + m) * n_blks + b;

        auto quant32 = [](const float* src, int8_t* dst, sycl::half* sc_out) {
            float amax = 0.0f;
            #pragma unroll
            for (int i = 0; i < 32; ++i) {
                float a = sycl::fabs(src[i]);
                if (a > amax) amax = a;
            }
            float d = amax / 127.0f;
            float inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
            *sc_out = static_cast<sycl::half>(d);
            #pragma unroll
            for (int i = 0; i < 32; ++i) {
                int qv = static_cast<int>(sycl::round(src[i] * inv));
                if (qv > 127) qv = 127;
                if (qv < -127) qv = -127;
                dst[i] = static_cast<int8_t>(qv);
            }
        };

        quant32(K + src0, k_q8 + dst0, k_sc + sc_i);
        quant32(V + src0, v_q8 + dst0, v_sc + sc_i);
    });
}

// -----------------------------------------------------------------------------
// Parallel Online-Softmax GQA Attention (supports BOTH FP16 KV and Q8_0 KV!)
// 1 WG of 256 (16 subgroups of 16) per (m, q_head):
//   - Each subgroup owns a strided slice of KV positions t in [0..pos0+m]
//   - Lanes 0..15 hold head_dim/16 elements of Q and running output accumulator
//   - Final SLM reduction merges the 16 subgroups cleanly!
// -----------------------------------------------------------------------------
template <bool Q8_KV>
inline void launch_gqa_attn_impl(
    sycl::queue& q,
    const float* Q,            // [M, n_heads, head_dim]
    const sycl::half* k_f16,   // [max_ctx, n_kv_heads, head_dim] (if !Q8_KV)
    const sycl::half* v_f16,
    const int8_t* k_q8,        // [max_ctx, n_kv_heads, head_dim] (if Q8_KV)
    const sycl::half* k_sc,    // [max_ctx, n_kv_heads, head_dim/32]
    const int8_t* v_q8,
    const sycl::half* v_sc,
    float* out,                // [M, n_heads, head_dim]
    int M, int pos0, int n_heads, int n_kv_heads, int head_dim, float scale
) {
    constexpr int SG = 16;
    constexpr int NSG = 16; // 256 work-items per WG
    constexpr int MAX_HD_PER_LANE = 16; // supports head_dim up to 256!
    const int kv_dim = n_kv_heads * head_dim;
    const int kv_blks = kv_dim / 32;
    const int hd_blks = head_dim / 32;
    const int gqa_ratio = n_heads / n_kv_heads;
    const int total_wg = M * n_heads;

    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> smax(NSG, h);
        sycl::local_accessor<float, 1> ssum(NSG, h);
        sycl::local_accessor<float, 1> sout(NSG * head_dim, h);

        h.parallel_for(
            sycl::nd_range<1>(total_wg * NSG * SG, NSG * SG),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
                auto sg = it.get_sub_group();
                int wg_id = static_cast<int>(it.get_group(0));
                int sg_id = static_cast<int>(sg.get_group_linear_id());
                int lane  = static_cast<int>(sg.get_local_linear_id());
                int m = wg_id / n_heads;
                int qh = wg_id % n_heads;
                int kvh = qh / gqa_ratio;
                int seq_len = pos0 + m + 1;

                const float* qptr = Q + (static_cast<size_t>(m) * n_heads + qh) * head_dim;
                float q_reg[MAX_HD_PER_LANE];
                float acc[MAX_HD_PER_LANE];
                int n_per_lane = head_dim / SG;
                for (int j = 0; j < n_per_lane; ++j) {
                    q_reg[j] = qptr[lane + j * SG];
                    acc[j] = 0.0f;
                }

                float max_s = -1e38f;
                float sum_e = 0.0f;

                for (int t = sg_id; t < seq_len; t += NSG) {
                    size_t kv_off = static_cast<size_t>(t) * kv_dim + static_cast<size_t>(kvh) * head_dim;
                    float dot = 0.0f;
                    if constexpr (!Q8_KV) {
                        const sycl::half* kp = k_f16 + kv_off;
                        for (int j = 0; j < n_per_lane; ++j) {
                            dot += q_reg[j] * static_cast<float>(kp[lane + j * SG]);
                        }
                    } else {
                        const int8_t* kp = k_q8 + kv_off;
                        const sycl::half* ksp = k_sc + static_cast<size_t>(t) * kv_blks + static_cast<size_t>(kvh) * hd_blks;
                        for (int j = 0; j < n_per_lane; ++j) {
                            int d = lane + j * SG;
                            float kd = static_cast<float>(ksp[d >> 5]) * static_cast<float>(kp[d]);
                            dot += q_reg[j] * kd;
                        }
                    }
                    float score = sycl::reduce_over_group(sg, dot, sycl::plus<float>()) * scale;

                    float new_max = (score > max_s) ? score : max_s;
                    float alpha = (sum_e > 0.0f) ? sycl::exp(max_s - new_max) : 0.0f;
                    float beta = sycl::exp(score - new_max);
                    sum_e = sum_e * alpha + beta;
                    max_s = new_max;

                    if constexpr (!Q8_KV) {
                        const sycl::half* vp = v_f16 + kv_off;
                        for (int j = 0; j < n_per_lane; ++j) {
                            acc[j] = acc[j] * alpha + beta * static_cast<float>(vp[lane + j * SG]);
                        }
                    } else {
                        const int8_t* vp = v_q8 + kv_off;
                        const sycl::half* vsp = v_sc + static_cast<size_t>(t) * kv_blks + static_cast<size_t>(kvh) * hd_blks;
                        for (int j = 0; j < n_per_lane; ++j) {
                            int d = lane + j * SG;
                            float vd = static_cast<float>(vsp[d >> 5]) * static_cast<float>(vp[d]);
                            acc[j] = acc[j] * alpha + beta * vd;
                        }
                    }
                }

                // Store per-subgroup partial online-softmax state into SLM
                if (lane == 0) {
                    smax[sg_id] = max_s;
                    ssum[sg_id] = sum_e;
                }
                for (int j = 0; j < n_per_lane; ++j) {
                    sout[sg_id * head_dim + lane + j * SG] = acc[j];
                }
                it.barrier(sycl::access::fence_space::local_space);

                // Merge across the 16 subgroups using subgroup 0
                if (sg_id == 0) {
                    float g_max = -1e38f;
                    for (int s = 0; s < NSG; ++s) {
                        if (ssum[s] > 0.0f && smax[s] > g_max) g_max = smax[s];
                    }
                    float g_sum = 0.0f;
                    float w[NSG];
                    for (int s = 0; s < NSG; ++s) {
                        w[s] = (ssum[s] > 0.0f) ? sycl::exp(smax[s] - g_max) : 0.0f;
                        g_sum += ssum[s] * w[s];
                    }
                    float inv_sum = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
                    float* optr = out + (static_cast<size_t>(m) * n_heads + qh) * head_dim;
                    for (int j = 0; j < n_per_lane; ++j) {
                        int d = lane + j * SG;
                        float val = 0.0f;
                        for (int s = 0; s < NSG; ++s) {
                            val += sout[s * head_dim + d] * w[s];
                        }
                        optr[d] = val * inv_sum;
                    }
                }
            }
        );
    });
}

// -----------------------------------------------------------------------------
// SwiGLU: out[m, i] = silu(gate[m, i]) * up[m, i]
// When fused_gate_up=true, gate_up is [M, 2*n_ff] with gate=0..n_ff-1, up=n_ff..2*n_ff-1
// -----------------------------------------------------------------------------
inline void launch_swiglu(
    sycl::queue& q,
    const float* gate,
    const float* up,
    float* out,
    int M, int n_ff,
    bool fused_gate_up = false
) {
    const int total = M * n_ff;
    const int wg = 256;
    const int glob = ((total + wg - 1) / wg) * wg;
    q.parallel_for(sycl::nd_range<1>(glob, wg), [=](sycl::nd_item<1> it) {
        int g = static_cast<int>(it.get_global_id(0));
        if (g >= total) return;
        int m = g / n_ff;
        int i = g % n_ff;
        float gv, uv;
        if (fused_gate_up) {
            const float* row = gate + static_cast<size_t>(m) * (2 * n_ff);
            gv = row[i];
            uv = row[n_ff + i];
        } else {
            gv = gate[g];
            uv = up[g];
        }
        float silu = gv / (1.0f + sycl::exp(-gv));
        out[g] = silu * uv;
    });
}

} // namespace b70
