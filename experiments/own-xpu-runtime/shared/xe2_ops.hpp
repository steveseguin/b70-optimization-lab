#pragma once
// shared/xe2_ops.hpp — Shared Xe2 SYCL Norms, RoPE, KV Attention (Single + Wide B<=32 + SWA + HD<=512),
// Activations (SwiGLU / GeGLU / Softcap), Qwen 3.5 Gated DeltaNet, & Deterministic MoE Routing.
//
// Host-safe subset under -DB70_SHARED_HOST_ONLY exposes moe_route_cpu_ref() for CPU CI verification.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#ifndef B70_SHARED_HOST_ONLY
  #include <sycl/sycl.hpp>
#endif

namespace b70 {

// -----------------------------------------------------------------------------
// Host-Testable Deterministic IEEE MoE Router Reference (matches GPU kernel bit-for-bit!)
// Tie-break contract (matches inkling2/src/moe_route_opt.hpp):
//   larger score first; ties broken by lower expert index.
// -----------------------------------------------------------------------------
inline void moe_route_cpu_ref(
    const float* logits,          // [n_experts]
    int n_experts,
    int top_k,
    bool use_sigmoid,             // false = softmax (Gemma 4, Qwen 3/3.5/3.6 MoE), true = sigmoid
    bool norm_topk,               // renormalize top-k weights to sum to 1.0
    const float* per_expert_scale,// optional [n_experts] post-multiplier (Gemma 4 ffn_down_exps.scale)
    int32_t* out_ids,             // [top_k]
    float* out_wts                // [top_k]
) {
    std::vector<float> probs(n_experts, 0.0f);
    if (use_sigmoid) {
        for (int e = 0; e < n_experts; ++e) probs[e] = 1.0f / (1.0f + std::exp(-logits[e]));
    } else {
        float mx = -1e38f;
        for (int e = 0; e < n_experts; ++e) if (logits[e] > mx) mx = logits[e];
        float sum = 0.0f;
        for (int e = 0; e < n_experts; ++e) {
            probs[e] = std::exp(logits[e] - mx);
            sum += probs[e];
        }
        float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
        for (int e = 0; e < n_experts; ++e) probs[e] *= inv;
    }

    std::vector<float> rem = probs;
    float wsum = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        float best_v = -1e38f;
        int best_e = 0;
        for (int e = 0; e < n_experts; ++e) {
            if (rem[e] > best_v) { best_v = rem[e]; best_e = e; }
        }
        out_ids[k] = best_e;
        out_wts[k] = probs[best_e];
        wsum += probs[best_e];
        rem[best_e] = -1e38f;
    }
    if (norm_topk) {
        float inv = 1.0f / (wsum + 1e-20f);
        for (int k = 0; k < top_k; ++k) out_wts[k] *= inv;
    }
    if (per_expert_scale) {
        for (int k = 0; k < top_k; ++k) out_wts[k] *= per_expert_scale[out_ids[k]];
    }
}

#ifndef B70_SHARED_HOST_ONLY

// -----------------------------------------------------------------------------
// RMSNorm: out[m, i] = x[m, i] * rsqrt(mean(x[m]^2) + eps) * (weight ? weight[i] : 1) * post_scale
// -----------------------------------------------------------------------------
inline void launch_rmsnorm(
    sycl::queue& q,
    const float* x,
    const float* weight,
    float* out,
    int M, int D, float eps,
    float post_scale = 1.0f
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
            float inv = sycl::rsqrt(ssum[0] / static_cast<float>(D) + eps) * post_scale;
            for (int i = tid; i < D; i += WG) {
                float w = weight ? weight[i] : 1.0f;
                om[i] = xm[i] * inv * w;
            }
        });
    });
}

// -----------------------------------------------------------------------------
// Per-head RMSNorm in-place (supports weight == nullptr for Gemma 4 unit V-norm!)
// -----------------------------------------------------------------------------
inline void launch_head_rmsnorm(
    sycl::queue& q,
    float* buf,
    const float* weight,
    int M, int n_heads, int head_dim, float eps
) {
    constexpr int SG = 16;
    const int total_heads = M * n_heads;
    const int wg_heads = 16;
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
                float w = weight ? weight[i] : 1.0f;
                hptr[i] = hptr[i] * inv * w;
            }
        }
    );
}

// -----------------------------------------------------------------------------
// RoPE in-place (Single Sequence contiguous positions pos0..pos0+M-1)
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
            if (rope_factors) {
                float rf = rope_factors[i];
                freq = (rf != 0.0f) ? (freq / rf) : 0.0f;
            }
            float angle = static_cast<float>(pos) * freq;
            float c = sycl::cos(angle);
            float s = sycl::sin(angle);

            float* p = buf + (static_cast<size_t>(m) * n_heads + h) * head_dim;
            int i0 = neox ? i : (2 * i);
            int i1 = neox ? (i + half) : (2 * i + 1);
            float x0 = p[i0], x1 = p[i1];
            p[i0] = x0 * c - x1 * s;
            p[i1] = x0 * s + x1 * c;
        }
    );
}

// -----------------------------------------------------------------------------
// Wide-Batch RoPE in-place (B concurrent sequences with independent d_pos[B])
// -----------------------------------------------------------------------------
inline void launch_rope_wide(
    sycl::queue& q,
    float* buf,
    int B, int n_heads, int head_dim, int rope_dim,
    const int32_t* d_pos, float theta, bool neox,
    const float* rope_factors = nullptr
) {
    const int half = rope_dim / 2;
    const int total = B * n_heads * half;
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
            int b = tmp / n_heads;
            int pos = d_pos[b];

            float freq = sycl::pow(theta, -2.0f * static_cast<float>(i) / static_cast<float>(rope_dim));
            if (rope_factors) {
                float rf = rope_factors[i];
                freq = (rf != 0.0f) ? (freq / rf) : 0.0f;
            }
            float angle = static_cast<float>(pos) * freq;
            float c = sycl::cos(angle), s = sycl::sin(angle);

            float* p = buf + (static_cast<size_t>(b) * n_heads + h) * head_dim;
            int i0 = neox ? i : (2 * i);
            int i1 = neox ? (i + half) : (2 * i + 1);
            float x0 = p[i0], x1 = p[i1];
            p[i0] = x0 * c - x1 * s;
            p[i1] = x0 * s + x1 * c;
        }
    );
}

// -----------------------------------------------------------------------------
// Unpack fused QKV [M, q_dim + 2*kv_dim] -> separate Q, K, V (Phi-3 / Phi-4)
// -----------------------------------------------------------------------------
inline void launch_split_qkv(
    sycl::queue& q,
    const float* qkv, float* Q, float* K, float* V,
    int M, int q_dim, int kv_dim
) {
    const int total_dim = q_dim + 2 * kv_dim;
    const int total = M * total_dim;
    const int wg = 256;
    const int glob = ((total + wg - 1) / wg) * wg;
    q.parallel_for(sycl::nd_range<1>(glob, wg), [=](sycl::nd_item<1> it) {
        int g = static_cast<int>(it.get_global_id(0));
        if (g >= total) return;
        int m = g / total_dim, c = g % total_dim;
        float v = qkv[g];
        if (c < q_dim)               Q[static_cast<size_t>(m) * q_dim  + c] = v;
        else if (c < q_dim + kv_dim) K[static_cast<size_t>(m) * kv_dim + (c - q_dim)] = v;
        else                         V[static_cast<size_t>(m) * kv_dim + (c - q_dim - kv_dim)] = v;
    });
}

// -----------------------------------------------------------------------------
// KV Cache Write: Single Sequence (FP16 / Q8_0) & Wide Batch (B <= 32 slots)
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
        int m = g / kv_dim, c = g % kv_dim;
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
        int m = gb / n_blks, b = gb % n_blks;
        size_t src0 = static_cast<size_t>(m) * kv_dim + b * 32;
        size_t dst0 = static_cast<size_t>(pos0 + m) * kv_dim + b * 32;
        size_t sc_i = static_cast<size_t>(pos0 + m) * n_blks + b;

        auto quant32 = [](const float* src, int8_t* dst, sycl::half* sc_out) {
            float amax = 0.0f;
            #pragma unroll
            for (int i = 0; i < 32; ++i) { float a = sycl::fabs(src[i]); if (a > amax) amax = a; }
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

// Wide-batch KV write: slot s = d_slot[b] writes to (s * slot_ctx + d_pos[b]) * kv_dim
inline void launch_kv_write_wide_f16(
    sycl::queue& q,
    const float* K, const float* V,
    sycl::half* k_cache, sycl::half* v_cache,
    int B, const int32_t* d_slot, const int32_t* d_pos, int slot_ctx,
    int n_kv_heads, int head_dim
) {
    const int kv_dim = n_kv_heads * head_dim;
    const int total = B * kv_dim;
    const int wg = 256;
    const int glob = ((total + wg - 1) / wg) * wg;
    q.parallel_for(sycl::nd_range<1>(glob, wg), [=](sycl::nd_item<1> it) {
        int g = static_cast<int>(it.get_global_id(0));
        if (g >= total) return;
        int b = g / kv_dim, c = g % kv_dim;
        size_t pos_global = static_cast<size_t>(d_slot[b]) * slot_ctx + static_cast<size_t>(d_pos[b]);
        size_t dst = pos_global * kv_dim + c;
        k_cache[dst] = static_cast<sycl::half>(K[g]);
        v_cache[dst] = static_cast<sycl::half>(V[g]);
    });
}

inline void launch_kv_write_wide_q8(
    sycl::queue& q,
    const float* K, const float* V,
    int8_t* k_q8, sycl::half* k_sc,
    int8_t* v_q8, sycl::half* v_sc,
    int B, const int32_t* d_slot, const int32_t* d_pos, int slot_ctx,
    int n_kv_heads, int head_dim
) {
    const int kv_dim = n_kv_heads * head_dim;
    const int n_blks = kv_dim / 32;
    const int total_blks = B * n_blks;
    const int wg = 128;
    const int glob = ((total_blks + wg - 1) / wg) * wg;
    q.parallel_for(sycl::nd_range<1>(glob, wg), [=](sycl::nd_item<1> it) {
        int gb = static_cast<int>(it.get_global_id(0));
        if (gb >= total_blks) return;
        int b = gb / n_blks, blk = gb % n_blks;
        size_t src0 = static_cast<size_t>(b) * kv_dim + blk * 32;
        size_t pos_global = static_cast<size_t>(d_slot[b]) * slot_ctx + static_cast<size_t>(d_pos[b]);
        size_t dst0 = pos_global * kv_dim + blk * 32;
        size_t sc_i = pos_global * n_blks + blk;

        auto quant32 = [](const float* src, int8_t* dst, sycl::half* sc_out) {
            float amax = 0.0f;
            #pragma unroll
            for (int i = 0; i < 32; ++i) { float a = sycl::fabs(src[i]); if (a > amax) amax = a; }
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
// Parallel Online-Softmax GQA Attention (Single Sequence & Wide Batch B <= 32)
// -----------------------------------------------------------------------------
template <bool Q8_KV, int NSG, bool WIDE>
inline void launch_gqa_attn_kernel(
    sycl::queue& q,
    const float* Q,
    const sycl::half* k_f16, const sycl::half* v_f16,
    const int8_t* k_q8, const sycl::half* k_sc,
    const int8_t* v_q8, const sycl::half* v_sc,
    float* out,
    int M, int pos0,
    const int32_t* d_slot, const int32_t* d_pos, int slot_ctx,
    int n_heads, int n_kv_heads, int head_dim,
    float scale, int swa_window
) {
    constexpr int SG = 16;
    constexpr int MAX_HD_PER_LANE = 32;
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

                int seq_len = WIDE ? (d_pos[m] + 1) : (pos0 + m + 1);
                size_t base_pos = WIDE ? (static_cast<size_t>(d_slot[m]) * slot_ctx) : 0u;
                int t_start = (swa_window > 0 && seq_len > swa_window) ? (seq_len - swa_window) : 0;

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

                for (int t = t_start + sg_id; t < seq_len; t += NSG) {
                    size_t tg = base_pos + static_cast<size_t>(t);
                    size_t kv_off = tg * kv_dim + static_cast<size_t>(kvh) * head_dim;
                    float dot = 0.0f;
                    if constexpr (!Q8_KV) {
                        const sycl::half* kp = k_f16 + kv_off;
                        for (int j = 0; j < n_per_lane; ++j) dot += q_reg[j] * static_cast<float>(kp[lane + j * SG]);
                    } else {
                        const int8_t* kp = k_q8 + kv_off;
                        const sycl::half* ksp = k_sc + tg * kv_blks + static_cast<size_t>(kvh) * hd_blks;
                        for (int j = 0; j < n_per_lane; ++j) {
                            int d = lane + j * SG;
                            dot += q_reg[j] * (static_cast<float>(ksp[d >> 5]) * static_cast<float>(kp[d]));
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
                        for (int j = 0; j < n_per_lane; ++j) acc[j] = acc[j] * alpha + beta * static_cast<float>(vp[lane + j * SG]);
                    } else {
                        const int8_t* vp = v_q8 + kv_off;
                        const sycl::half* vsp = v_sc + tg * kv_blks + static_cast<size_t>(kvh) * hd_blks;
                        for (int j = 0; j < n_per_lane; ++j) {
                            int d = lane + j * SG;
                            acc[j] = acc[j] * alpha + beta * (static_cast<float>(vsp[d >> 5]) * static_cast<float>(vp[d]));
                        }
                    }
                }

                if (lane == 0) { smax[sg_id] = max_s; ssum[sg_id] = sum_e; }
                for (int j = 0; j < n_per_lane; ++j) sout[sg_id * head_dim + lane + j * SG] = acc[j];
                it.barrier(sycl::access::fence_space::local_space);

                if (sg_id == 0) {
                    float g_max = -1e38f;
                    for (int s = 0; s < NSG; ++s) if (ssum[s] > 0.0f && smax[s] > g_max) g_max = smax[s];
                    float g_sum = 0.0f, w[NSG];
                    for (int s = 0; s < NSG; ++s) {
                        w[s] = (ssum[s] > 0.0f) ? sycl::exp(smax[s] - g_max) : 0.0f;
                        g_sum += ssum[s] * w[s];
                    }
                    float inv_sum = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
                    float* optr = out + (static_cast<size_t>(m) * n_heads + qh) * head_dim;
                    for (int j = 0; j < n_per_lane; ++j) {
                        int d = lane + j * SG;
                        float val = 0.0f;
                        for (int s = 0; s < NSG; ++s) val += sout[s * head_dim + d] * w[s];
                        optr[d] = val * inv_sum;
                    }
                }
            }
        );
    });
}

template <bool Q8_KV>
inline void launch_gqa_attn_impl(
    sycl::queue& q, const float* Q,
    const sycl::half* k_f16, const sycl::half* v_f16,
    const int8_t* k_q8, const sycl::half* k_sc,
    const int8_t* v_q8, const sycl::half* v_sc,
    float* out, int M, int pos0, int n_heads, int n_kv_heads, int head_dim,
    float scale, int swa_window = 0
) {
    if (head_dim > 256)
        launch_gqa_attn_kernel<Q8_KV, 8, false>(q, Q, k_f16, v_f16, k_q8, k_sc, v_q8, v_sc, out, M, pos0, nullptr, nullptr, 0, n_heads, n_kv_heads, head_dim, scale, swa_window);
    else
        launch_gqa_attn_kernel<Q8_KV, 16, false>(q, Q, k_f16, v_f16, k_q8, k_sc, v_q8, v_sc, out, M, pos0, nullptr, nullptr, 0, n_heads, n_kv_heads, head_dim, scale, swa_window);
}

template <bool Q8_KV>
inline void launch_gqa_attn_wide_impl(
    sycl::queue& q, const float* Q,
    const sycl::half* k_f16, const sycl::half* v_f16,
    const int8_t* k_q8, const sycl::half* k_sc,
    const int8_t* v_q8, const sycl::half* v_sc,
    float* out, int B, const int32_t* d_slot, const int32_t* d_pos, int slot_ctx,
    int n_heads, int n_kv_heads, int head_dim,
    float scale, int swa_window = 0
) {
    if (head_dim > 256)
        launch_gqa_attn_kernel<Q8_KV, 8, true>(q, Q, k_f16, v_f16, k_q8, k_sc, v_q8, v_sc, out, B, 0, d_slot, d_pos, slot_ctx, n_heads, n_kv_heads, head_dim, scale, swa_window);
    else
        launch_gqa_attn_kernel<Q8_KV, 16, true>(q, Q, k_f16, v_f16, k_q8, k_sc, v_q8, v_sc, out, B, 0, d_slot, d_pos, slot_ctx, n_heads, n_kv_heads, head_dim, scale, swa_window);
}

// -----------------------------------------------------------------------------
// Deterministic GPU MoE Router (handles up to 512 experts, top_k <= 16)
// Exact IEEE tie-break matching moe_route_cpu_ref & inkling2/src/moe_route_opt.hpp!
// -----------------------------------------------------------------------------
inline void launch_moe_route(
    sycl::queue& q,
    const float* logits,           // [M, n_experts]
    int M, int n_experts, int top_k,
    bool use_sigmoid,
    bool norm_topk,
    const float* per_expert_scale, // optional [n_experts] (Gemma 4 ffn_down_exps.scale)
    int32_t* out_ids,              // [M, top_k]
    float* out_wts                 // [M, top_k]
) {
    constexpr int SG = 16;
    constexpr int MAX_PER_LANE = 32; // supports up to 512 experts
    q.parallel_for(
        sycl::nd_range<1>(M * SG, SG),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            auto sg = it.get_sub_group();
            int m = static_cast<int>(it.get_group(0));
            int lane = static_cast<int>(sg.get_local_linear_id());
            const float* lm = logits + static_cast<size_t>(m) * n_experts;

            float vals[MAX_PER_LANE];
            float probs[MAX_PER_LANE];
            int n_u = (n_experts + SG - 1) / SG;

            float local_max = -1e38f;
            for (int u = 0; u < n_u; ++u) {
                int e = lane + u * SG;
                float v = (e < n_experts) ? lm[e] : -1e38f;
                vals[u] = v;
                if (e < n_experts && v > local_max) local_max = v;
            }

            if (use_sigmoid) {
                for (int u = 0; u < n_u; ++u) {
                    int e = lane + u * SG;
                    probs[u] = (e < n_experts) ? (1.0f / (1.0f + sycl::exp(-vals[u]))) : -1e38f;
                    vals[u] = probs[u];
                }
            } else {
                float gmax = sycl::reduce_over_group(sg, local_max, sycl::maximum<float>());
                float lsum = 0.0f;
                for (int u = 0; u < n_u; ++u) {
                    int e = lane + u * SG;
                    float ex = (e < n_experts) ? sycl::exp(vals[u] - gmax) : 0.0f;
                    probs[u] = ex;
                    lsum += ex;
                }
                float gsum = sycl::reduce_over_group(sg, lsum, sycl::plus<float>());
                float inv = (gsum > 0.0f) ? (1.0f / gsum) : 0.0f;
                for (int u = 0; u < n_u; ++u) {
                    int e = lane + u * SG;
                    probs[u] = (e < n_experts) ? (probs[u] * inv) : -1e38f;
                    vals[u] = probs[u];
                }
            }

            int32_t picked_e[16];
            float picked_w[16];
            float wsum = 0.0f;
            for (int k = 0; k < top_k; ++k) {
                float lm_v = -1e38f;
                int lm_e = n_experts;
                for (int u = 0; u < n_u; ++u) {
                    int e = lane + u * SG;
                    if (e < n_experts && vals[u] > lm_v) {
                        lm_v = vals[u];
                        lm_e = e;
                    }
                }
                float gm_v = sycl::reduce_over_group(sg, lm_v, sycl::maximum<float>());
                int cand = (lm_v == gm_v) ? lm_e : n_experts;
                int win_e = sycl::reduce_over_group(sg, cand, sycl::minimum<int>());
                int win_lane = win_e % SG;
                int win_u = win_e / SG;
                float my_p = (lane == win_lane && win_u < n_u) ? probs[win_u] : 0.0f;
                float win_p = sycl::select_from_group(sg, my_p, static_cast<uint32_t>(win_lane));
                if (lane == win_lane && win_u < n_u) vals[win_u] = -1e38f;

                picked_e[k] = win_e;
                picked_w[k] = win_p;
                wsum += win_p;
            }

            if (lane == 0) {
                float inv_w = norm_topk ? (1.0f / (wsum + 1e-20f)) : 1.0f;
                int32_t* oid = out_ids + static_cast<size_t>(m) * top_k;
                float* owt = out_wts + static_cast<size_t>(m) * top_k;
                for (int k = 0; k < top_k; ++k) {
                    oid[k] = picked_e[k];
                    float w = picked_w[k] * inv_w;
                    if (per_expert_scale) w *= per_expert_scale[picked_e[k]];
                    owt[k] = w;
                }
            }
        }
    );
}

// Qwen 3.5/3.6 MoE shared-expert scalar sigmoid gate: out[m, i] += sigmoid(dot(x[m], w_gate)) * shexp[m, i]
inline void launch_add_sigmoid_gated_shexp(
    sycl::queue& q,
    const float* x,           // [M, E]
    const float* w_gate,      // [E] (optional; if nullptr, gate = 1.0)
    const float* shexp_out,   // [M, E]
    float* dst,               // [M, E]
    int M, int E
) {
    constexpr int WG = 256;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> ssum(WG, h);
        h.parallel_for(sycl::nd_range<1>(M * WG, WG), [=](sycl::nd_item<1> it) {
            int m = static_cast<int>(it.get_group(0));
            int tid = static_cast<int>(it.get_local_id(0));
            const float* xm = x + static_cast<size_t>(m) * E;
            const float* sm = shexp_out + static_cast<size_t>(m) * E;
            float* dm = dst + static_cast<size_t>(m) * E;

            float g = 1.0f;
            if (w_gate) {
                float s = 0.0f;
                for (int i = tid; i < E; i += WG) s += xm[i] * w_gate[i];
                ssum[tid] = s;
                it.barrier(sycl::access::fence_space::local_space);
                for (int st = WG / 2; st > 0; st >>= 1) {
                    if (tid < st) ssum[tid] += ssum[tid + st];
                    it.barrier(sycl::access::fence_space::local_space);
                }
                g = 1.0f / (1.0f + sycl::exp(-ssum[0]));
            }
            for (int i = tid; i < E; i += WG) dm[i] += g * sm[i];
        });
    });
}

// -----------------------------------------------------------------------------
// Activations & Elementwise Helpers
// -----------------------------------------------------------------------------
inline void launch_swiglu(
    sycl::queue& q, const float* gate, const float* up, float* out,
    int M, int n_ff, bool fused_gate_up = false
) {
    const int total = M * n_ff;
    const int wg = 256;
    const int glob = ((total + wg - 1) / wg) * wg;
    q.parallel_for(sycl::nd_range<1>(glob, wg), [=](sycl::nd_item<1> it) {
        int g = static_cast<int>(it.get_global_id(0));
        if (g >= total) return;
        int m = g / n_ff, i = g % n_ff;
        float gv, uv;
        if (fused_gate_up) {
            const float* row = gate + static_cast<size_t>(m) * (2 * n_ff);
            gv = row[i]; uv = row[n_ff + i];
        } else {
            gv = gate[g]; uv = up[g];
        }
        out[g] = (gv / (1.0f + sycl::exp(-gv))) * uv;
    });
}

inline void launch_geglu(
    sycl::queue& q, const float* gate, const float* up, float* out, int M, int n_ff
) {
    const int total = M * n_ff;
    const int wg = 256;
    const int glob = ((total + wg - 1) / wg) * wg;
    q.parallel_for(sycl::nd_range<1>(glob, wg), [=](sycl::nd_item<1> it) {
        int g = static_cast<int>(it.get_global_id(0));
        if (g >= total) return;
        float x = gate[g];
        constexpr float kSqrt2OverPi = 0.7978845608028654f;
        float gelu = 0.5f * x * (1.0f + sycl::tanh(kSqrt2OverPi * (x + 0.044715f * x * x * x)));
        out[g] = gelu * up[g];
    });
}

inline void launch_add_inplace(sycl::queue& q, float* dst, const float* src, size_t count) {
    const int wg = 256;
    const size_t glob = ((count + wg - 1) / wg) * wg;
    q.parallel_for(sycl::nd_range<1>(glob, wg), [=](sycl::nd_item<1> it) {
        size_t i = it.get_global_id(0);
        if (i < count) dst[i] += src[i];
    });
}

inline void launch_scale_by_dev_scalar(sycl::queue& q, float* dst, const float* scalar_ptr, size_t count) {
    const int wg = 256;
    const size_t glob = ((count + wg - 1) / wg) * wg;
    q.parallel_for(sycl::nd_range<1>(glob, wg), [=](sycl::nd_item<1> it) {
        size_t i = it.get_global_id(0);
        if (i < count) dst[i] *= scalar_ptr[0];
    });
}

inline void launch_logit_softcap(sycl::queue& q, float* logits, int count, float cap) {
    if (cap <= 0.0f) return;
    const int wg = 256;
    const int glob = ((count + wg - 1) / wg) * wg;
    q.parallel_for(sycl::nd_range<1>(glob, wg), [=](sycl::nd_item<1> it) {
        int i = static_cast<int>(it.get_global_id(0));
        if (i < count) logits[i] = cap * sycl::tanh(logits[i] / cap);
    });
}

// -----------------------------------------------------------------------------
// Qwen 3.5 / 3.6 / 3.8 Gated Full-Attention & Gated DeltaNet Kernels
// -----------------------------------------------------------------------------
inline void launch_split_q_gate(
    sycl::queue& q, const float* q_full, float* Q, float* gate,
    int M, int n_heads, int head_dim
) {
    const int total = M * n_heads * head_dim;
    const int wg = 256;
    const int glob = ((total + wg - 1) / wg) * wg;
    q.parallel_for(sycl::nd_range<1>(glob, wg), [=](sycl::nd_item<1> it) {
        int g = static_cast<int>(it.get_global_id(0));
        if (g >= total) return;
        int d = g % head_dim, mh = g / head_dim;
        const float* src = q_full + static_cast<size_t>(mh) * (2 * head_dim);
        Q[g]    = src[d];
        gate[g] = src[head_dim + d];
    });
}

inline void launch_mul_sigmoid_gate(sycl::queue& q, float* x, const float* gate, size_t count) {
    const int wg = 256;
    const size_t glob = ((count + wg - 1) / wg) * wg;
    q.parallel_for(sycl::nd_range<1>(glob, wg), [=](sycl::nd_item<1> it) {
        size_t i = it.get_global_id(0);
        if (i < count) x[i] *= 1.0f / (1.0f + sycl::exp(-gate[i]));
    });
}

inline void launch_gdn_beta_g(
    sycl::queue& q,
    const float* alpha_raw, const float* beta_raw,
    const float* dt_bias, const float* ssm_a,
    float* beta_out, float* g_out,
    int M, int H_v
) {
    const int total = M * H_v;
    const int wg = 128;
    const int glob = ((total + wg - 1) / wg) * wg;
    q.parallel_for(sycl::nd_range<1>(glob, wg), [=](sycl::nd_item<1> it) {
        int idx = static_cast<int>(it.get_global_id(0));
        if (idx >= total) return;
        int h = idx % H_v;
        beta_out[idx] = 1.0f / (1.0f + sycl::exp(-beta_raw[idx]));
        float a = alpha_raw[idx] + dt_bias[h];
        float sp = (a > 20.0f) ? a : sycl::log(1.0f + sycl::exp(a));
        g_out[idx] = sp * ssm_a[h];
    });
}

inline void launch_conv1d_silu_split(
    sycl::queue& q,
    const float* qkv_in, const float* conv_w, float* conv_state,
    float* q_out, float* k_out, float* v_out,
    int M, int qk_dim, int v_dim
) {
    const int conv_dim = 2 * qk_dim + v_dim;
    const int wg = 256;
    const int glob = ((conv_dim + wg - 1) / wg) * wg;
    q.parallel_for(sycl::nd_range<1>(glob, wg), [=](sycl::nd_item<1> it) {
        int c = static_cast<int>(it.get_global_id(0));
        if (c >= conv_dim) return;
        const float* cw = conv_w + static_cast<size_t>(c) * 4;
        float w0 = cw[0], w1 = cw[1], w2 = cw[2], w3 = cw[3];
        float* st = conv_state + static_cast<size_t>(c) * 3;
        float s0 = st[0], s1 = st[1], s2 = st[2];

        for (int m = 0; m < M; ++m) {
            float cur = qkv_in[static_cast<size_t>(m) * conv_dim + c];
            float y = s0 * w0 + s1 * w1 + s2 * w2 + cur * w3;
            s0 = s1; s1 = s2; s2 = cur;
            float act = y / (1.0f + sycl::exp(-y));
            if (c < qk_dim)          q_out[static_cast<size_t>(m) * qk_dim + c] = act;
            else if (c < 2 * qk_dim) k_out[static_cast<size_t>(m) * qk_dim + (c - qk_dim)] = act;
            else                     v_out[static_cast<size_t>(m) * v_dim  + (c - 2 * qk_dim)] = act;
        }
        st[0] = s0; st[1] = s1; st[2] = s2;
    });
}

inline void launch_head_l2_norm(
    sycl::queue& q, float* buf, int M, int n_heads, int head_dim, float eps
) {
    constexpr int SG = 16;
    const int total_heads = M * n_heads;
    const int wg_heads = 16;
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
            for (int i = lane; i < head_dim; i += SG) { float v = hptr[i]; s += v * v; }
            s = sycl::reduce_over_group(sg, s, sycl::plus<float>());
            float inv = sycl::rsqrt(s + eps);
            for (int i = lane; i < head_dim; i += SG) hptr[i] *= inv;
        }
    );
}

inline void launch_gdn_step(
    sycl::queue& q,
    const float* Q, const float* K, const float* V,
    const float* g, const float* beta,
    float* ssm_state, float* out,
    int M, int H_k, int H_v, int S, int hv_offset = 0
) {
    constexpr int SG = 16;
    constexpr int WG_SG = 16;
    constexpr int MAX_P = 16;
    const int total_rows = H_v * S;
    const int num_wgs = (total_rows + WG_SG - 1) / WG_SG;
    const float q_scale = 1.0f / std::sqrt(static_cast<float>(S));

    q.parallel_for(
        sycl::nd_range<1>(num_wgs * WG_SG * SG, WG_SG * SG),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            auto sg = it.get_sub_group();
            int sg_id = static_cast<int>(sg.get_group_linear_id());
            int lane  = static_cast<int>(sg.get_local_linear_id());
            int row   = static_cast<int>(it.get_group(0)) * WG_SG + sg_id;
            if (row >= total_rows) return;

            int h_v = row / S, j = row % S;
            int h_k = (hv_offset + h_v) % H_k;
            int n_p = S / SG;

            float* mptr = ssm_state + static_cast<size_t>(row) * S;
            float m_reg[MAX_P];
            for (int p = 0; p < n_p; ++p) m_reg[p] = mptr[lane + p * SG];

            for (int m = 0; m < M; ++m) {
                float decay = sycl::exp(g[static_cast<size_t>(m) * H_v + h_v]);
                float bv    = beta[static_cast<size_t>(m) * H_v + h_v];
                float vv    = V[(static_cast<size_t>(m) * H_v + h_v) * S + j];
                const float* kp = K + (static_cast<size_t>(m) * H_k + h_k) * S;
                const float* qp = Q + (static_cast<size_t>(m) * H_k + h_k) * S;

                float k_reg[MAX_P];
                float dot_mk = 0.0f;
                for (int p = 0; p < n_p; ++p) {
                    int d = lane + p * SG;
                    m_reg[p] *= decay;
                    k_reg[p] = kp[d];
                    dot_mk += m_reg[p] * k_reg[p];
                }
                float pred = sycl::reduce_over_group(sg, dot_mk, sycl::plus<float>());
                float delta = (vv - pred) * bv;

                float dot_mq = 0.0f;
                for (int p = 0; p < n_p; ++p) {
                    int d = lane + p * SG;
                    m_reg[p] += delta * k_reg[p];
                    dot_mq += m_reg[p] * qp[d];
                }
                float o = sycl::reduce_over_group(sg, dot_mq, sycl::plus<float>()) * q_scale;
                if (lane == 0) out[(static_cast<size_t>(m) * H_v + h_v) * S + j] = o;
            }

            for (int p = 0; p < n_p; ++p) mptr[lane + p * SG] = m_reg[p];
        }
    );
}

inline void launch_gated_rmsnorm_silu(
    sycl::queue& q,
    const float* x, const float* z, const float* weight, float* out,
    int M, int n_heads, int head_dim, float eps
) {
    constexpr int SG = 16;
    const int total_heads = M * n_heads;
    const int wg_heads = 16;
    const int num_wgs = (total_heads + wg_heads - 1) / wg_heads;
    q.parallel_for(
        sycl::nd_range<1>(num_wgs * wg_heads * SG, wg_heads * SG),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            auto sg = it.get_sub_group();
            int sg_id = static_cast<int>(sg.get_group_linear_id());
            int lane  = static_cast<int>(sg.get_local_linear_id());
            int idx   = static_cast<int>(it.get_group(0)) * wg_heads + sg_id;
            if (idx >= total_heads) return;
            const float* xp = x + static_cast<size_t>(idx) * head_dim;
            const float* zp = z + static_cast<size_t>(idx) * head_dim;
            float* op       = out + static_cast<size_t>(idx) * head_dim;
            float s = 0.0f;
            for (int i = lane; i < head_dim; i += SG) { float v = xp[i]; s += v * v; }
            s = sycl::reduce_over_group(sg, s, sycl::plus<float>());
            float inv = sycl::rsqrt(s / static_cast<float>(head_dim) + eps);
            for (int i = lane; i < head_dim; i += SG) {
                float zv = zp[i];
                op[i] = xp[i] * inv * weight[i] * (zv / (1.0f + sycl::exp(-zv)));
            }
        }
    );
}

#endif // B70_SHARED_HOST_ONLY

} // namespace b70
