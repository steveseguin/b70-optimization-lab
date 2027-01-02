#pragma once
// models/lfm3_graph.hpp — Native LFM3 hybrid short-convolution / GQA graph.
// Wave-16C: also runs LFM2 / LFM2.5 (lfm2: 3-tap short conv, head_dim 64, no attention gate, no RoPE factors,
// token_embd_norm final norm) and LFM2.5 MoE (lfm2moe: dense leading blocks, then sigmoid/softmax-routed experts).
// ModelOpt NVFP4 FFN scales are applied after dequantization; activation input_scale tensors are not used.

#include "model_sampling.hpp"
#include "prompt_lookup.hpp"
#include "device.hpp"
#include "gemv_plan_runtime.hpp"
#include "moe_xmx_policy.hpp"
#include "xe2_gemv.hpp"
#ifndef B70_XE_LPG
#include "xe2_q8p_gate_up_r2.hpp"   // ESIMD; Issue #417: never in the Xe-LPG SPIR-V module
#endif
#include "xe2_ops.hpp"
#include "hc_glue.hpp"
#include "lfm3_host_cache_policy.hpp"
#if defined(B70_HAS_L0_BCS_INTEROP)
#include "xe2_vmm_kv.hpp"
#endif
#include "lfm3_vision.hpp"
#include "lfm3_swa_kv_ring.hpp"
#include "lfm3_rope_reuse.hpp"
#include "lfm3_scale_fold.hpp"
#include "lfm3_vmm_zero_opt.hpp"
#include "lfm3_vmm_keep_227.hpp"
#include "lfm3_q8p_moe.hpp"
#include "lfm3_xmx_lossless.hpp"
#ifndef B70_XE_LPG
#include "lfm3_attn_hd64.hpp"   // ESIMD, as above
#endif
#ifndef B70_XE_LPG
#include "lfm3_dspark.hpp"      // Issue #716: LiquidAI 328M DSpark drafter; never in the Xe-LPG module
#define B70_LFM3_HAS_DSPARK 1
#endif

#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace b70 {

namespace lfm3_detail {

inline auto kernel_properties() {
    return sycl::ext::oneapi::experimental::properties{
        sycl::ext::intel::experimental::grf_size<128>,
        sycl::ext::oneapi::experimental::sub_group_size<16>
    };
}

inline void require_in_order(const sycl::queue& q) {
    if (!q.is_in_order()) throw std::invalid_argument("LFM3 requires an in-order SYCL queue");
}

// Causal depthwise short convolution over the B*x gate. LCache is the GGUF shortconv.l_cache
// (7 on lfm3, 3 on lfm2 / lfm2moe); the per-channel state holds the previous DConv = LCache - 1 inputs.
template <int LCache>
struct ShortconvKernel {
    static_assert(LCache >= 2 && LCache <= 8, "unsupported short-convolution cache length");
    static constexpr int DConv = LCache - 1;
    const float *bcx, *conv_w;
    float* conv_state;
    float* verify_window; // [DConv prior bx rows | M new bx rows], time-major like conv_state
    float* out;
    int M, E;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const { return kernel_properties(); }
    void operator()(sycl::nd_item<1> it) const {
        const size_t e = it.get_global_id(0);
        const size_t width = static_cast<size_t>(E);
        if (e >= width) return;
        float history[DConv];
        #pragma unroll
        for (int j = 0; j < DConv; ++j) {
            history[j] = conv_state[j * width + e];
            if (verify_window) verify_window[j * width + e] = history[j];
        }
        for (int m = 0; m < M; ++m) {
            const size_t row = static_cast<size_t>(m) * 3 * width + e;
            const float bx = bcx[row] * bcx[row + 2 * width];
            if (verify_window) verify_window[(DConv + m) * width + e] = bx;
            float sum = 0.0f;
            #pragma unroll
            for (int j = 0; j < DConv; ++j) sum += history[j] * conv_w[e * LCache + j];
            sum += bx * conv_w[e * LCache + DConv];
            out[static_cast<size_t>(m) * width + e] = bcx[row + width] * sum;
            #pragma unroll
            for (int j = 0; j + 1 < DConv; ++j) history[j] = history[j + 1];
            history[DConv - 1] = bx;
        }
        // During verification the live state remains the committed prefix until sampling succeeds.
        if (!verify_window) {
            #pragma unroll
            for (int j = 0; j < DConv; ++j) conv_state[j * width + e] = history[j];
        }
    }
};

// Each (time, channel) reads a window in [committed history | B * X].
// Accumulate oldest first, just like ShortconvKernel with FP contraction off.
template <int LCache>
struct ShortconvPrefillKernel {
    static constexpr size_t DConv = LCache - 1;
    const float *bcx, *conv_w, *conv_state;
    float* out;
    size_t width;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const { return kernel_properties(); }
    void operator()(sycl::nd_item<2> it) const {
        const size_t t = it.get_global_id(0), e = it.get_global_id(1);
        if (e >= width) return;
        float sum = 0.0f;
        #pragma unroll
        for (size_t j = 0; j < LCache; ++j) {
            const size_t tap = t + j;
            float bx;
            if (tap < DConv) {
                bx = conv_state[tap * width + e];
            } else {
                const size_t row = (tap - DConv) * 3 * width + e;
                bx = bcx[row] * bcx[row + 2 * width];
            }
            sum += bx * conv_w[e * LCache + j];
        }
        out[t * width + e] = bcx[(3 * t + 1) * width + e] * sum;
    }
};

struct ShortconvCommitKernel {
    const float* tail;
    float* conv_state;
    size_t width;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const { return kernel_properties(); }
    void operator()(sycl::nd_item<2> it) const {
        const size_t j = it.get_global_id(0), e = it.get_global_id(1);
        if (e >= width) return;
        const size_t row = j * 3 * width + e;
        conv_state[j * width + e] = tail[row] * tail[row + 2 * width];
    }
};

inline void launch_shortconv(
    sycl::queue& q, const float* bcx, const float* conv_w, float* conv_state,
    float* out, int M, int E, int l_cache, float* verify_window = nullptr
) {
    require_in_order(q);
    constexpr int WG = 128;
    const size_t count = static_cast<size_t>(E);
    const size_t glob = ((count + WG - 1) / WG) * WG;
    static const bool fast_conv = env_flag("B70_LFM3_FAST_CONV", true);
    auto launch = [&]<int LCache>() {
        if (M >= 8 && !verify_window && !verify_mode_on() && fast_conv) {
            prof_emit(q.parallel_for(sycl::nd_range<2>({size_t(M), glob}, {1, WG}),
                                     ShortconvPrefillKernel<LCache>{bcx, conv_w, conv_state, out, count}));
            // The in-order queue finishes all prefix reads before replacing history.
            // M >= 8 covers the entire tail for every supported tap count.
            constexpr size_t history = LCache - 1;
            const float* tail = bcx + (M - history) * 3 * count;
            prof_emit(q.parallel_for(sycl::nd_range<2>({history, glob}, {1, WG}),
                                     ShortconvCommitKernel{tail, conv_state, count}));
        } else {
            prof_emit(q.parallel_for(sycl::nd_range<1>(glob, WG),
                                     ShortconvKernel<LCache>{bcx, conv_w, conv_state, verify_window, out, M, E}));
        }
    };
    switch (l_cache) {
        case 3: launch.operator()<3>(); break;
        case 4: launch.operator()<4>(); break;
        case 5: launch.operator()<5>(); break;
        case 6: launch.operator()<6>(); break;
        case 7: launch.operator()<7>(); break;
        default: throw std::invalid_argument("Unsupported LFM short-convolution cache length");
    }
}

// lfm2moe router (llama.cpp build_moe_ffn with norm_w): probs = sigmoid (gating 2) or softmax (gating 1) of the
// router logits; experts are selected on probs + exp_probs_b (ties -> lower expert id) and weighted by the
// unbiased probs, normalised by max(sum, 2^-14) and then scaled. One sub-group per token, at most
// 16 * MaxPerLane experts and 16 selected experts, everything in registers.
template <int MaxPerLane>
struct Lfm2MoeRouteKernel {
    static constexpr int SG = 16;
    const float* logits;   // [M, n_experts]
    const float* bias;     // optional [n_experts]
    int32_t* out_ids;      // [M, top_k]
    float* out_wts;        // [M, top_k]
    int n_experts, top_k;
    bool use_softmax;
    float w_scale;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const { return kernel_properties(); }
    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const size_t m = it.get_group(0);
        const float* lm = logits + m * static_cast<size_t>(n_experts);
        constexpr float neg_inf = -std::numeric_limits<float>::infinity();
        float prob[MaxPerLane];
        float sel[MaxPerLane];
        #pragma unroll
        for (int j = 0; j < MaxPerLane; ++j) {
            const int e = j * SG + lane;
            prob[j] = e < n_experts ? lm[e] : neg_inf;
        }
        if (use_softmax) {
            float mx = neg_inf;
            #pragma unroll
            for (int j = 0; j < MaxPerLane; ++j) mx = sycl::fmax(mx, prob[j]);
            mx = sycl::reduce_over_group(sg, mx, sycl::maximum<float>());
            float sum = 0.0f;
            #pragma unroll
            for (int j = 0; j < MaxPerLane; ++j) {
                prob[j] = j * SG + lane < n_experts ? sycl::exp(prob[j] - mx) : 0.0f;
                sum += prob[j];
            }
            sum = sycl::reduce_over_group(sg, sum, sycl::plus<float>());
            const float inv = 1.0f / sum;
            #pragma unroll
            for (int j = 0; j < MaxPerLane; ++j) prob[j] *= inv;
        } else {
            #pragma unroll
            for (int j = 0; j < MaxPerLane; ++j)
                prob[j] = j * SG + lane < n_experts ? 1.0f / (1.0f + sycl::exp(-prob[j])) : 0.0f;
        }
        #pragma unroll
        for (int j = 0; j < MaxPerLane; ++j) {
            const int e = j * SG + lane;
            sel[j] = e < n_experts ? prob[j] + (bias ? bias[e] : 0.0f) : neg_inf;
        }

        int my_id = 0;
        float my_w = 0.0f, wsum = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            float best = neg_inf;
            int best_e = std::numeric_limits<int>::max();
            #pragma unroll
            for (int j = 0; j < MaxPerLane; ++j) {
                if (sel[j] > best) { best = sel[j]; best_e = j * SG + lane; }
            }
            const float top = sycl::reduce_over_group(sg, best, sycl::maximum<float>());
            int win = sycl::reduce_over_group(sg, best == top ? best_e : std::numeric_limits<int>::max(),
                                              sycl::minimum<int>());
            if (win >= n_experts) win = 0;   // non-finite logits: keep the expert index in range
            float w = 0.0f;
            #pragma unroll
            for (int j = 0; j < MaxPerLane; ++j) {
                if (j * SG + lane == win) { w = prob[j]; sel[j] = neg_inf; }
            }
            w = sycl::reduce_over_group(sg, w, sycl::plus<float>());
            if (lane == k) { my_id = win; my_w = w; }
            wsum += w;
        }
        if (lane < top_k) {
            float w = my_w / sycl::fmax(wsum, 6.103515625e-5f);
            if (w_scale != 0.0f && w_scale != 1.0f) w *= w_scale;
            out_ids[m * static_cast<size_t>(top_k) + lane] = my_id;
            out_wts[m * static_cast<size_t>(top_k) + lane] = w;
        }
    }
};

inline void launch_lfm2moe_route(
    sycl::queue& q, const float* logits, const float* bias, int32_t* out_ids, float* out_wts,
    int M, int n_experts, int top_k, bool use_softmax, float w_scale
) {
    require_in_order(q);
    if (n_experts <= 0 || n_experts > 256 || top_k <= 0 || top_k > 16 || top_k > n_experts)
        throw std::invalid_argument("Unsupported lfm2moe router geometry");
    constexpr int SG = 16;
    const sycl::nd_range<1> range(static_cast<size_t>(M) * SG, SG);
    if (n_experts <= 4 * SG) {
        prof_emit(q.parallel_for(range, Lfm2MoeRouteKernel<4>{logits, bias, out_ids, out_wts, n_experts, top_k,
                                                              use_softmax, w_scale}));
    } else {
        prof_emit(q.parallel_for(range, Lfm2MoeRouteKernel<16>{logits, bias, out_ids, out_wts, n_experts, top_k,
                                                               use_softmax, w_scale}));
    }
}

struct RopeKernel {
    float* buf;
    int M, n_heads, head_dim, pos0;
    float theta;
    const float* rope_freqs;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const { return kernel_properties(); }
    void operator()(sycl::nd_item<1> it) const {
        const int half = head_dim / 2;
        const size_t count = static_cast<size_t>(M) * n_heads * half;
        const size_t g = it.get_global_id(0);
        if (g >= count) return;
        const int i = static_cast<int>(g % half);
        const size_t mh = g / half;
        const int m = static_cast<int>(mh / n_heads);
        float freq = sycl::pow(theta, -2.0f * static_cast<float>(i) / static_cast<float>(head_dim));
        if (rope_freqs) {
            const float rf = rope_freqs[i];
            // The GGUF represents inactive Python RoPE angles with a 1e30 divisor.
            if (rf == 1.0e30f) return;
            freq /= rf;
        }
        const float angle = static_cast<float>(pos0 + m) * freq;
        const float c = sycl::cos(angle);
        const float s = sycl::sin(angle);
        float* p = buf + mh * head_dim;
        const float x0 = p[i];
        const float x1 = p[i + half];
        p[i] = x0 * c - x1 * s;
        p[i + half] = x0 * s + x1 * c;
    }
};

inline void launch_rope(
    sycl::queue& q, float* buf, int M, int n_heads, int head_dim, int pos0,
    float theta, const float* rope_freqs
) {
    require_in_order(q);
    constexpr int WG = 128;
    const size_t count = static_cast<size_t>(M) * n_heads * (head_dim / 2);
    const size_t glob = ((count + WG - 1) / WG) * WG;
    prof_emit(q.parallel_for(sycl::nd_range<1>(glob, WG),
                             RopeKernel{buf, M, n_heads, head_dim, pos0, theta, rope_freqs}));
}

struct AttentionGateKernel {
    float* attn;
    const float* gate;
    int M, n_heads, head_dim;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const { return kernel_properties(); }
    void operator()(sycl::nd_item<1> it) const {
        const size_t count = static_cast<size_t>(M) * n_heads * head_dim;
        const size_t g = it.get_global_id(0);
        if (g >= count) return;
        const float z = gate[g / head_dim];
        attn[g] *= 1.0f / (1.0f + sycl::exp(-z));
    }
};

inline void launch_attention_gate(
    sycl::queue& q, float* attn, const float* gate, int M, int n_heads, int head_dim
) {
    require_in_order(q);
    constexpr int WG = 128;
    const size_t count = static_cast<size_t>(M) * n_heads * head_dim;
    const size_t glob = ((count + WG - 1) / WG) * WG;
    prof_emit(q.parallel_for(sycl::nd_range<1>(glob, WG),
                             AttentionGateKernel{attn, gate, M, n_heads, head_dim}));
}

struct ScaledSwigluKernel {
    const float *gate, *up;
    float* out;
    int M, FF;
    float gate_scale, up_scale;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const { return kernel_properties(); }
    void operator()(sycl::nd_item<1> it) const {
        const size_t count = static_cast<size_t>(M) * FF;
        const size_t g = it.get_global_id(0);
        if (g >= count) return;
        const float gv = gate[g] * gate_scale;
        const float uv = up[g] * up_scale;
        out[g] = (gv / (1.0f + sycl::exp(-gv))) * uv;
    }
};

inline void launch_scaled_swiglu(
    sycl::queue& q, const float* gate, const float* up, float* out,
    int M, int FF, float gate_scale, float up_scale
) {
    require_in_order(q);
    constexpr int WG = 128;
    const size_t count = static_cast<size_t>(M) * FF;
    const size_t glob = ((count + WG - 1) / WG) * WG;
    prof_emit(q.parallel_for(sycl::nd_range<1>(glob, WG),
                             ScaledSwigluKernel{gate, up, out, M, FF, gate_scale, up_scale}));
}

struct PostNormResidualKernel {
    static constexpr int WG = 256;
    const float* op;
    float scale;
    const float* weight;
    float* x;
    int M, E;
    float eps;
    sycl::local_accessor<float, 1> partial;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const { return kernel_properties(); }
    void operator()(sycl::nd_item<1> it) const {
        const size_t m = it.get_group(0);
        const size_t tid = it.get_local_id(0);
        const size_t width = static_cast<size_t>(E);
        const float* row = op + m * width;
        float ss = 0.0f;
        for (size_t i = tid; i < width; i += WG) {
            const float v = row[i] * scale;
            ss += v * v;
        }
        partial[tid] = ss;
        it.barrier(sycl::access::fence_space::local_space);
        for (size_t st = WG / 2; st > 0; st >>= 1) {
            if (tid < st) partial[tid] += partial[tid + st];
            it.barrier(sycl::access::fence_space::local_space);
        }
        const float inv = sycl::rsqrt(partial[0] / static_cast<float>(E) + eps);
        float* dst = x + m * width;
        for (size_t i = tid; i < width; i += WG) {
            const float v = row[i] * scale;
            dst[i] += weight ? (v * inv * weight[i]) : v;
        }
    }
};

inline void launch_post_norm_residual(
    sycl::queue& q, const float* op, float scale, const float* weight,
    float* x, int M, int E, float eps
) {
    require_in_order(q);
    constexpr int WG = PostNormResidualKernel::WG;
    prof_emit(q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> partial(WG, h);
        h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(M) * WG, WG),
                       PostNormResidualKernel{op, scale, weight, x, M, E, eps, partial});
    }));
}

struct ScaleKernel {
    float* x;
    size_t count;
    float scale;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const { return kernel_properties(); }
    void operator()(sycl::nd_item<1> it) const {
        const size_t i = it.get_global_id(0);
        if (i < count) x[i] *= scale;
    }
};

inline void launch_scale(sycl::queue& q, float* x, size_t count, float scale) {
    if (scale == 1.0f) return;
    require_in_order(q);
    constexpr int WG = 128;
    const size_t glob = ((count + WG - 1) / WG) * WG;
    prof_emit(q.parallel_for(sycl::nd_range<1>(glob, WG), ScaleKernel{x, count, scale}));
}

// One workgroup range per convolution layer, on the same compute queue as verification.
struct CommitConvStatesKernel {
    float* state;
    const float* window;
    size_t state_stride, window_stride;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const { return kernel_properties(); }
    void operator()(sycl::nd_item<2> it) const {
        const size_t layer = it.get_global_id(0), i = it.get_global_id(1);
        if (i < state_stride) state[layer * state_stride + i] = window[layer * window_stride + i];
    }
};

inline void launch_commit_conv_states(sycl::queue& q, float* state, const float* window,
                                      size_t layers, size_t history, size_t width, size_t committed) {
    if (!layers) return;
    require_in_order(q);
    constexpr size_t WG = 256;
    const size_t stride = history * width;
    const size_t glob = ((stride + WG - 1) / WG) * WG;
    prof_emit(q.parallel_for(sycl::nd_range<2>({layers, glob}, {1, WG}),
                             CommitConvStatesKernel{state, window + committed * width, stride,
                                                    (history + kVerifyChunkMax) * width}));
}

} // namespace lfm3_detail

class Lfm3Graph final : public ModelGraph {
public:
    bool supports_prompt_lookup() const override { return dspark_k_ == 0; }
    bool supports_sampling() const override { return true; }   // Wave-10B: single-sequence logits path
    bool supports_json_schema() const override { return true; }
    static constexpr int MAX_PREFILL_CHUNK = 256;

    struct Layer {
        bool is_conv = false;
        bool is_swa = false;
        bool kv_ring = false;
        bool is_moe = false;   // lfm2moe layers l >= leading_dense_block_count
        float* attn_norm = nullptr;
        float* ffn_norm = nullptr;
        float* post_attn_norm = nullptr;
        float* post_ffn_norm = nullptr;
        float* q_norm = nullptr;
        float* k_norm = nullptr;
        float* conv_w = nullptr;
        float* rope_freqs = nullptr;
        float* conv_state = nullptr;
        float* verify_window = nullptr;
        float* exp_probs_b = nullptr;
        DevWeight wq, wk, wv, wo, w_head_gate;
        DevWeight wconv_in, wconv_out;
        DevWeight wgate, wup, wdown;
        DevWeight w_router, w_gate_exps, w_up_exps, w_down_exps;
        float s_router = 1.0f;
        float sq = 1.0f, sk = 1.0f, sv = 1.0f, swo = 1.0f, s_head_gate = 1.0f;
        float sconv_in = 1.0f, sconv_out = 1.0f;
        float sgate = 1.0f, sup = 1.0f, sdown = 1.0f;
        sycl::half* k_f16 = nullptr;
        sycl::half* v_f16 = nullptr;
        int8_t* k_q8 = nullptr;
        sycl::half* k_sc = nullptr;
        int8_t* v_q8 = nullptr;
        sycl::half* v_sc = nullptr;
    };

    Lfm3Graph(const GGUFFile& gguf, int card, int ctx_limit, bool use_q8_kv)
        : cfg(gguf.cfg), q8_kv(use_q8_kv) {
        // Wave-16C: the same hybrid short-conv / GQA graph runs LFM2.5 (lfm2) and LFM2.5 MoE (lfm2moe).
        if (cfg.arch != "lfm3" && cfg.arch != "lfm2" && cfg.arch != "lfm2moe")
            throw std::invalid_argument("Lfm3Graph requires the lfm3, lfm2 or lfm2moe architecture");
#ifdef B70_XE_LPG
        // Issue #417: Xe-LPG runs dense LFM2 (LFM2.5 / LFM2-VL text) through the SIMD16 launch_gemm fallback only.
        // Reject everything else here, before a DeviceContext is opened or a byte is uploaded.
        if (cfg.arch != "lfm2" || cfg.expert_count > 0)
            throw std::invalid_argument("Xe-LPG supports only dense LFM2 (lfm2) GGUFs, not " + cfg.arch +
                                        (cfg.expert_count > 0 ? " with " + std::to_string(cfg.expert_count) +
                                                                " experts"
                                                              : std::string()));
        xe_lpg_check_weight_types(gguf);
#endif
        set_runtime_option("prompt_lookup", std::clamp(env_int("B70_PROMPT_LOOKUP", 0), 0, kVerifyChunkMax - 1));
        if (q8_kv) quality_mode_ = QualityMode::Balanced;
#ifndef B70_XE_LPG
        attn_hd64_env_ = lfm3::attn_hd64::parse_hd64_env();
#endif
        is_lfm3 = cfg.arch == "lfm3";
        has_swa_pattern_ = gguf.meta_ia.count(cfg.arch + ".attention.sliding_window_pattern") != 0;
        validate_geometry(gguf);
        think_tail_tokens_ = lfm3_hc::scan_gguf_think_tail_tokens(gguf.file.data, gguf.file.size, cfg.vocab_size);
        max_ctx = std::min(ctx_limit > 0 ? ctx_limit : 8192, cfg.max_ctx_train);
        // Shared GQA iterates int positions in strides of 16, including its final increment.
        if (max_ctx > std::numeric_limits<int>::max() - 15)
            throw std::runtime_error("LFM3 context exceeds attention index range");
        auto gpus = enumerate_intel_gpus();
        if (card < 0 || card >= static_cast<int>(gpus.size())) {
            throw std::runtime_error("Invalid LFM3 GPU card index " + std::to_string(card));
        }
        dev = std::make_unique<DeviceContext>(gpus[card], card);
        apply_vram_cap_from_env(*dev, 0, 1);   // B70_VRAM_CAP_MIB. Before any sizing or allocation.
        lfm3_detail::require_in_order(dev->q);

        // DeviceContext owns the static buffers. The optional VMM pool owns its KV pages.
        // Reserve its registry before the first USM allocation, including for constructor unwinding.
        dev->allocs.reserve(gguf.tensors.size() + 4 * static_cast<size_t>(cfg.n_layers) + 21);
        std::vector<uint8_t> stage(16u * 1024u * 1024u);
        auto matrix = [&](const std::string& name, int cols, int rows) {
            const auto& ti = gguf.require(name);
            check_tensor(ti, cols, rows);
            switch (ti.type) {
                case GGML_Q8_0: case GGML_Q4_0: case GGML_Q4_K: case GGML_Q5_K: case GGML_Q6_K:
                case GGML_IQ4_NL: case GGML_IQ4_XS: case GGML_F16: case GGML_BF16: case GGML_F32:
                // Wave-16P: K-quant / IQ1_S low-bit releases (e.g. LiquidAI_LFM2-VL-1.6B-Q2_K.gguf).
                case GGML_Q2_K: case GGML_Q3_K: case GGML_IQ1_S:
                case GGML_NVFP4: case GGML_Q5_0: case GGML_IQ1_M: case GGML_IQ2_XXS: case GGML_IQ2_XS:
                case GGML_IQ2_S: case GGML_IQ3_XXS: case GGML_IQ3_S:
                case GGML_MXFP4:   // Wave-22Y: launch_gemm MXFP4 (M=1 r4 + typed SIMT, row-invariant)
                    break;
                default: throw std::runtime_error("Unsupported LFM3 weight type: " + name);
            }
            return dev->upload_weight(ti, stage, ti.file_ptr);
        };
        auto floats = [&](const std::string& name, int cols, int rows = 0) {
            const auto& ti = gguf.require(name);
            check_tensor(ti, cols, rows);
            if (ti.type != GGML_F32 && ti.type != GGML_BF16 && ti.type != GGML_F16)
                throw std::runtime_error("Invalid LFM3 floating tensor: " + name);
            return dev->upload_f32(ti);
        };

        // lfm2moe expert banks [n_experts][rows][cols], read by launch_moe_ffn, or as Q8_0_P by
        // try_launch_moe_q8p after repack_planar_weights().
        auto experts = [&](const std::string& name, int cols, int rows) {
            const auto& ti = gguf.require(name);
            const size_t ne = static_cast<size_t>(n_experts);
            if (!ti.host_ptr || ti.n_dims != 3 || ti.ne[0] != static_cast<size_t>(cols) ||
                ti.ne[1] != static_cast<size_t>(rows) || ti.ne[2] != ne || ti.ne[3] != 1)
                throw std::runtime_error("Invalid LFM2 expert tensor shape: " + name);
            const size_t stride = ggml_row_bytes(ti.type, ti.ne[0]);
            const size_t nrows = static_cast<size_t>(rows) * ne;
            if (stride > std::numeric_limits<size_t>::max() / nrows || ti.nbytes != stride * nrows)
                throw std::runtime_error("Invalid LFM2 expert tensor size: " + name);
            switch (ti.type) {
                case GGML_Q8_0: case GGML_Q4_0: case GGML_Q4_K: case GGML_Q5_K: case GGML_Q6_K:
                case GGML_IQ4_NL: case GGML_IQ4_XS: case GGML_F16: case GGML_BF16: case GGML_F32:
                // Wave-22Y: every type launch_moe_ffn routes (scalar Q5_0 / MXFP4 / K-quant kernels, the
                // iquant_detail I-quant MoE kernels below M=64 and the I-quant XMX path above).
                case GGML_Q5_0: case GGML_Q2_K: case GGML_Q3_K: case GGML_IQ1_S: case GGML_IQ1_M:
                case GGML_IQ2_XXS: case GGML_IQ2_XS: case GGML_IQ2_S: case GGML_IQ3_XXS: case GGML_IQ3_S:
                case GGML_MXFP4:
                    break;
                default: throw std::runtime_error("Unsupported LFM2 expert weight type: " + name);
            }
            if (gguf.find(name.substr(0, name.size() - 7) + ".scale"))
                throw std::runtime_error("Unsupported scaled LFM2 expert tensor: " + name);
            return dev->upload_weight(ti, stage, ti.file_ptr);
        };

        const int E = cfg.n_embd, FF = cfg.n_ff;
        const auto& emb_ti = gguf.require("token_embd.weight");
        require_embed_lookup_supported(emb_ti.name, emb_ti.type);
        check_tensor(emb_ti, E, cfg.vocab_size);
        tok_embd = dev->upload_weight(emb_ti, stage, emb_ti.file_ptr);
        // LFM2 / LFM2.5 GGUFs name the final norm token_embd_norm.weight (llama.cpp LLM_TENSOR_OUTPUT_NORM_LFM2).
        output_norm = floats(gguf.find("output_norm.weight") || is_lfm3 ? "output_norm.weight"
                                                                      : "token_embd_norm.weight", E);
        if (gguf.find("output.weight")) {
            lm_head = matrix("output.weight", E, cfg.vocab_size);
            lm_head_scale = tensor_scale(gguf, "output.weight");
        } else {
            lm_head = tok_embd;
            lm_head_scale = tensor_scale(gguf, "token_embd.weight");
        }
        float* shared_rope = gguf.find("rope_freqs.weight") ? upload_rope(gguf.require("rope_freqs.weight")) : nullptr;

        layers.resize(cfg.n_layers);
        init_vmm_kv();
        init_conv_storage();
        for (int l = 0; l < cfg.n_layers; ++l) {
            Layer& lw = layers[l];
            const std::string pre = "blk." + std::to_string(l) + ".";
            lw.is_conv = cfg.layer_kv_heads[l] == 0;
            lw.is_swa = layer_is_swa(l);
            lw.kv_ring = layer_uses_swa_ring(l);
            const size_t kv_rows = lw.kv_ring ? size_t(kLfm3SwaKvRingRows) : size_t(max_ctx);
            const size_t kv_elems = kv_rows * kv_dim;
            const size_t kv_sc_elems = kv_rows * (kv_dim / 32);
            lw.is_moe = l >= leading_dense;
            lw.attn_norm = floats(pre + "attn_norm.weight", E);
            lw.ffn_norm = floats(pre + "ffn_norm.weight", E);
            const auto* post_attn = gguf.find(pre + "post_attention_norm.weight");
            const auto* post_ffn = gguf.find(pre + "post_ffw_norm.weight");
            if (bool(post_attn) != bool(post_ffn))
                throw std::runtime_error("LFM3 requires both sandwich norms or neither");
            if (post_attn) {
                lw.post_attn_norm = floats(post_attn->name, E);
                lw.post_ffn_norm = floats(post_ffn->name, E);
            }

            if (lw.is_moe) {
                lw.w_router = matrix(pre + "ffn_gate_inp.weight", E, n_experts);
                lw.s_router = tensor_scale(gguf, pre + "ffn_gate_inp.weight");
                lw.w_gate_exps = experts(pre + "ffn_gate_exps.weight", E, ff_exp);
                lw.w_up_exps = experts(pre + "ffn_up_exps.weight", E, ff_exp);
                if (lw.w_up_exps.type != lw.w_gate_exps.type)
                    throw std::runtime_error("Unsupported mixed LFM2 gate/up expert types at layer " + std::to_string(l));
                lw.w_down_exps = experts(pre + "ffn_down_exps.weight", ff_exp, E);
                if (const auto* bias = gguf.find(pre + "ffn_exp_probs_b.bias")) {
                    lw.exp_probs_b = floats(bias->name, n_experts);
                }
            } else {
                lw.wgate = matrix(pre + "ffn_gate.weight", E, FF);
                lw.wup = matrix(pre + "ffn_up.weight", E, FF);
                lw.wdown = matrix(pre + "ffn_down.weight", FF, E);
                lw.sgate = tensor_scale(gguf, pre + "ffn_gate.weight");
                lw.sup = tensor_scale(gguf, pre + "ffn_up.weight");
                lw.sdown = tensor_scale(gguf, pre + "ffn_down.weight");
            }

            if (lw.is_conv) {
                lw.wconv_in = matrix(pre + "shortconv.in_proj.weight", E, 3 * E);
                lw.wconv_out = matrix(pre + "shortconv.out_proj.weight", E, E);
                lw.conv_w = floats(pre + "shortconv.conv.weight", l_cache, E);
                lw.sconv_in = tensor_scale(gguf, pre + "shortconv.in_proj.weight");
                lw.sconv_out = tensor_scale(gguf, pre + "shortconv.out_proj.weight");
            } else {
                lw.wq = matrix(pre + "attn_q.weight", E, E);
                lw.wk = matrix(pre + "attn_k.weight", E, kv_dim);
                lw.wv = matrix(pre + "attn_v.weight", E, kv_dim);
                lw.wo = matrix(pre + "attn_output.weight", E, E);
                // LFM3 per-head output gate; absent on lfm2 / lfm2moe (attention output feeds attn_output).
                if (is_lfm3 || gguf.find(pre + "attn_gate.weight")) {
                    lw.w_head_gate = matrix(pre + "attn_gate.weight", E, cfg.n_heads);
                    lw.s_head_gate = tensor_scale(gguf, pre + "attn_gate.weight");
                }
                lw.q_norm = floats(pre + "attn_q_norm.weight", cfg.head_dim);
                lw.k_norm = floats(pre + "attn_k_norm.weight", cfg.head_dim);
                if (!lw.is_swa || !is_lfm3) {
                    const auto* local = gguf.find(pre + "rope_freqs.weight");
                    lw.rope_freqs = local ? upload_rope(*local) : shared_rope;
                    if (!lw.rope_freqs && is_lfm3)
                        throw std::runtime_error("Missing LFM3 full-attention rope_freqs.weight");
                }
                lw.sq = tensor_scale(gguf, pre + "attn_q.weight");
                lw.sk = tensor_scale(gguf, pre + "attn_k.weight");
                lw.sv = tensor_scale(gguf, pre + "attn_v.weight");
                lw.swo = tensor_scale(gguf, pre + "attn_output.weight");
                if (!q8_kv) {
                    if (!lw.k_f16) {
                        lw.k_f16 = dev->alloc_dev<sycl::half>(kv_elems);
                        lw.v_f16 = dev->alloc_dev<sycl::half>(kv_elems);
                    }
                } else {
                    if (!lw.k_q8) {
                        lw.k_q8 = dev->alloc_dev<int8_t>(kv_elems);
                        lw.v_q8 = dev->alloc_dev<int8_t>(kv_elems);
                    }
                    lw.k_sc = dev->alloc_dev<sycl::half>(kv_sc_elems);
                    lw.v_sc = dev->alloc_dev<sycl::half>(kv_sc_elems);
                }
            }
        }

        const bool any_kv_ring = std::any_of(layers.begin(), layers.end(), [](const Layer& lw) { return lw.kv_ring; });
        if (any_kv_ring) {
            const size_t stage_elems = size_t(kLfm3SwaKvRingRows - 1) * kv_dim;
            if (!q8_kv) {
                swa_stage_k_f16_ = dev->alloc_dev<sycl::half>(stage_elems);
                swa_stage_v_f16_ = dev->alloc_dev<sycl::half>(stage_elems);
            } else {
                swa_stage_k_q8_ = dev->alloc_dev<int8_t>(stage_elems);
                swa_stage_v_q8_ = dev->alloc_dev<int8_t>(stage_elems);
                swa_stage_k_sc_ = dev->alloc_dev<sycl::half>(stage_elems / 32);
                swa_stage_v_sc_ = dev->alloc_dev<sycl::half>(stage_elems / 32);
            }
        }

        repack_planar_weights();

        d_tokens = dev->alloc_dev<int32_t>(MAX_PREFILL_CHUNK);
        d_argmax = dev->alloc_dev<int32_t>(kVerifyChunkMax);
        d_x = dev->alloc_dev<float>(elems(MAX_PREFILL_CHUNK, cfg.n_embd));
        d_norm = dev->alloc_dev<float>(elems(MAX_PREFILL_CHUNK, cfg.n_embd));
        d_op = dev->alloc_dev<float>(elems(MAX_PREFILL_CHUNK, cfg.n_embd));
        d_bcx = dev->alloc_dev<float>(elems(MAX_PREFILL_CHUNK, 3 * cfg.n_embd));
        d_y = dev->alloc_dev<float>(elems(MAX_PREFILL_CHUNK, cfg.n_embd));
        d_q = dev->alloc_dev<float>(elems(MAX_PREFILL_CHUNK, cfg.n_embd));
        d_k = dev->alloc_dev<float>(elems(MAX_PREFILL_CHUNK, kv_dim));
        d_v = dev->alloc_dev<float>(elems(MAX_PREFILL_CHUNK, kv_dim));
        d_attn = dev->alloc_dev<float>(elems(MAX_PREFILL_CHUNK, cfg.n_embd));
        if (detail::gqa_splitk_supported_hd(cfg.head_dim))
            gqa_splitk_ws.reserve(dev->q, gqa_splitk_workspace_floats(8, max_ctx, cfg.n_heads, cfg.head_dim));
        d_head_gate = dev->alloc_dev<float>(elems(MAX_PREFILL_CHUNK, cfg.n_heads));
        d_gate = dev->alloc_dev<float>(elems(MAX_PREFILL_CHUNK, cfg.n_ff));
        d_up = dev->alloc_dev<float>(elems(MAX_PREFILL_CHUNK, cfg.n_ff));
        d_act = dev->alloc_dev<float>(elems(MAX_PREFILL_CHUNK, cfg.n_ff));
        d_logits = dev->alloc_dev<float>(elems(kVerifyChunkMax, cfg.vocab_size));
        if (leading_dense < cfg.n_layers) {
            d_router_logits = dev->alloc_dev<float>(elems(MAX_PREFILL_CHUNK, n_experts));
            d_exp_ids = dev->alloc_dev<int32_t>(elems(MAX_PREFILL_CHUNK, top_k));
            d_exp_wts = dev->alloc_dev<float>(elems(MAX_PREFILL_CHUNK, top_k));
            d_moe_act = dev->alloc_dev<float>(elems(MAX_PREFILL_CHUNK, top_k) * static_cast<size_t>(ff_exp));
#ifndef B70_XE_LPG
            if (repacked_experts_ > 0) {
                // The mode can still change after the load, so the DPAS part depends on the flag only.
                q8p_moe_scratch_bytes_ = lfm3::q8p_moe::q8p_moe_scratch_bytes(
                    MAX_PREFILL_CHUNK, top_k, n_experts, ff_exp, cfg.n_embd, /*exact_only=*/!q8p_moe_dpas_env_);
                q8p_moe_scratch_ = dev->alloc_dev<uint8_t>(q8p_moe_scratch_bytes_);
            }
#endif
        }
        print_attn_hd64_banner();
        reset();
    }

    ~Lfm3Graph() override {
        try { prof_report(); } catch (...) {}
#ifdef B70_LFM3_HAS_DSPARK
        dspark_report();
#endif
    }

    void reset() override {
        cur_pos = 0;
#ifdef B70_LFM3_HAS_DSPARK
        // With cur_pos, before anything below can throw. Host state only: old draft rows are never read again.
        dspark_state_dirty_ = false;
        if (dspark_) {
            dspark_->reset();
            dspark_report();
        }
#endif
        seq_had_picture_ = false;
        lookup_.clear();
        lookup_hist_.clear();
        hc.on_reset();
        last_cut_len_ = 0;
#if defined(B70_HAS_L0_BCS_INTEROP)
        const bool recovery = !vmm_healthy_;
        // Invalidate before even submitting the clears: memset itself can throw.
        vmm_healthy_ = false;
        if (vmm_kv) vmm_committed_pos = 0;
#endif
        for (const Layer& lw : layers) {
            if (lw.conv_state)
                dev->q.memset(lw.conv_state, 0, sizeof(float) * static_cast<size_t>(d_conv()) * cfg.n_embd);
        }
#if defined(B70_HAS_L0_BCS_INTEROP)
        if (!vmm_kv) {
            dev->q.wait_and_throw();
            vmm_healthy_ = true;
            return;
        }
        const bool keep1 = !recovery && lfm3_vmm_keep::keep_first_page_enabled();
        const bool batch = !keep1 && lfm3_vmm_keep::batch_reset_enabled();
        const bool stats = lfm3_vmm_keep::stats_enabled();
        const size_t before = stats ? lfm3_vmm_keep::mapped_before_reset(*vmm_kv) : 0;
        if (keep1) {
            dev->q.wait_and_throw();
            const size_t page = vmm_kv->page_size();
            for (int s = 0; s < vmm_slots; ++s) vmm_kv->release_slot(s, page);
            size_t min_bytes = std::numeric_limits<size_t>::max();
            for (int s = 0; s < vmm_slots; ++s)
                min_bytes = std::min(min_bytes, vmm_kv->committed_bytes(s));
            vmm_committed_pos = (vmm_slots > 0 && vmm_row_bytes > 0)
                                    ? int(std::min<size_t>(max_ctx, min_bytes / vmm_row_bytes))
                                    : 0;
        } else if (batch) {
            // The pool drains a copy of dev->q, including the convolution clears.
            vmm_kv->release_all_slots();
        } else {
            dev->q.wait_and_throw();
            for (int s = 0; s < vmm_slots; ++s) vmm_kv->release_slot(s);
        }
        vmm_healthy_ = true;
        if (stats) lfm3_vmm_keep::trace(*vmm_kv, "reset", !recovery, keep1, batch, vmm_committed_pos, before);
#else
        dev->q.wait_and_throw();
#endif
    }

    int current_pos() const override { return cur_pos; }

    int mtp_draft_count() const override { return dspark_k_ > 0 ? dspark_k_ : lookup_draft_k_; }
    const char* spec_kind() const override {
        return dspark_k_ > 0 ? "dspark" : (lookup_draft_k_ > 0 ? "lookup" : "none");
    }
    bool set_runtime_option(const std::string& key, int val) override {
        if (key != "prompt_lookup" || cur_pos != 0 || val < 0 || val >= kVerifyChunkMax) return false;
        if (val > 0 && dspark_k_ > 0) return false;   // one drafter at a time
        lookup_draft_k_ = val;
        lookup_.configure(val, max_ctx);
        return true;
    }

    // Lossless keeps launch_moe_ffn on its exact-FP32 expert paths (lfm2moe); balanced allows the XMX paths.
    bool set_quality_mode(int mode, int /*speed_topk*/, float /*speed_delta*/) override {
        if (cur_pos || (mode != int(QualityMode::Lossless) && mode != int(QualityMode::Balanced)) ||
            (q8_kv && mode == int(QualityMode::Lossless)) ||
            (tied_emb_q8p_ && mode == int(QualityMode::Lossless))) return false;
        quality_mode_ = static_cast<QualityMode>(mode);
        hc.last_prompt_snapshot_len = 0;
        print_q8p_banner();
        return true;
    }

    // ---- Wave-10A host prefix cache: global-attention layers save linear K/V rows [0..pos). SWA ring layers
    // save only their live logical suffix and rebuild physical rows with the same mapping on restore. Short-conv
    // layers save their recurrent state. FP16 and Q8_0 data/scales use identical row ordering; VMM rows bounce
    // through d_up.
    hc_glue::GraphHostCache hc;
    // A snapshot holds the target state only. With DSpark the cache is never switched on: a restored prefix would
    // leave the draft KV behind cur_pos.
    void set_serve_mode(bool serve) override {
        hc.serve_mode = serve;
        if (dspark_k_ == 0) hc.init("LFM3", 1);
    }
    bool supports_host_prefill() const override { return hc.active(1) || vision_; }
    PrefillCacheStats last_prefill_stats() const override { return hc.last; }
    int32_t prefill_tokens(const int32_t* tokens, size_t n, int max_chunk) override {
#if defined(B70_HAS_L0_BCS_INTEROP)
        lfm3_vmm_keep::HealthGuard health(vmm_healthy_);
#endif
        const int start = cur_pos;
        if (lookup_draft_k_ > 0 && tokens && n <= size_t(max_ctx - start)) lookup_hist_.reserve(size_t(start) + n);
        struct PrefillGuard {
            Lfm3Graph& g;
            int start;
            const int32_t* tokens;
            ~PrefillGuard() {
                g.in_prefill_ = false;
                const int committed = g.cur_pos - start;
                if (g.lookup_draft_k_ > 0 && committed > 0) g.append_lookup_history(tokens, committed);
            }
        } guard{*this, start, tokens};
        in_prefill_ = true;
        if (vision_ && tokens && n && n <= size_t(max_ctx - start)) {
            bool has_picture = false;
            for (size_t i = 0; i < n && !has_picture; ++i) has_picture = tokens[i] >= cfg.vocab_size;
            if (has_picture || seq_had_picture_) {
                // Wave-16P: picture ids are per-process handles, not content. Any sequence that has seen a picture
                // neither restores nor saves a host prefix snapshot; it runs plain chunks.
                seq_had_picture_ = true;
                hc.invalidate();
                last_cut_len_ = 0;
                hc.last = {};
                const size_t chunk_size = size_t(std::clamp(max_chunk, 1, MAX_PREFILL_CHUNK));
                int32_t next_tok = -1;
                for (size_t off = 0; off < n;) {
                    const size_t chunk = std::min(chunk_size, n - off);
                    next_tok = forward_chunk(tokens + off, static_cast<int>(chunk), off + chunk == n);
                    off += chunk;
                }
                hc.last.evaluated = n;
                return next_tok;
            }
        }
        return lfm3_prefill(tokens, n, max_chunk);
    }
    void finish_request() override {
        prof_report();
#ifdef B70_LFM3_HAS_DSPARK
        dspark_report();
#endif
#if defined(B70_HAS_L0_BCS_INTEROP)
        lfm3_vmm_keep::HealthGuard health(vmm_healthy_);
#endif
        if (!seq_had_picture_ && hc.active(1)) {
            const size_t prot = last_cut_len_ ? last_cut_len_ : hc.last_prompt_snapshot_len;
            double finish_keep_ms = 0.0;
            const double t0 = now_s();
            if (lfm3_save_snapshot(/*next_tok=*/-1, prot)) finish_keep_ms = (now_s() - t0) * 1e3;
            hc.report_finish(current_pos(), finish_keep_ms, prot);
        }
    }

    // ---- Wave-16P: LFM2-VL pictures (--vision <mmproj.gguf>, clip.projector_type lfm2 / lfm2v) ----
    // Rows are encoded straight into a rank-0 device slab (TP = 1: no host shadow, zero PCIe on lookup) and copied
    // into d_x right after the token-embedding lookup. LFM2 keeps its 1D text RoPE over picture rows. Without an
    // encoder nothing here allocates and the text path is unchanged.
    void attach_vision(const std::string& mmproj) {
        if (vision_) throw std::logic_error("Lfm3Graph: an image encoder is attached already");
        if (dspark_k_ > 0) throw std::invalid_argument("LFM: --vision cannot be combined with a DSpark --draft");
        const int slab_mb = env_int("B70_LFM_VISION_DEV_MB", 128);
        if (slab_mb < 8 || slab_mb > 65536) throw std::invalid_argument("B70_LFM_VISION_DEV_MB must be 8..65536");
        const size_t prev_allocs = dev->allocs.size(), prev_vram = dev->total_vram_bytes;
        try {
            vision_ = std::make_unique<lfm3_vision::Encoder>(mmproj, *dev, cfg.n_embd);
            const size_t need = elems(vision_->max_picture_rows(), cfg.n_embd);
            picture_slab_count_ = std::max(need, (size_t(slab_mb) << 20) / sizeof(float));
            picture_slab_ = dev->alloc_dev<float>(picture_slab_count_);
            dev->q.wait_and_throw();
        } catch (...) {
            vision_.reset();
            picture_slab_ = nullptr;
            picture_slab_count_ = 0;
            try { dev->q.wait(); } catch (...) {}
            while (dev->allocs.size() > prev_allocs) {
                sycl::free(dev->allocs.back(), dev->ctx);
                dev->allocs.pop_back();
            }
            dev->total_vram_bytes = prev_vram;
            throw;
        }
        vision_path_ = mmproj;
    }
    bool has_vision() const { return bool(vision_); }

#ifdef B70_LFM3_HAS_DSPARK
    // ---- Issue #716: LiquidAI LFM2.5-24B-A2B-DSpark (--draft <gguf> [--spec 1..7]) ----
    // The drafter reads the target's hidden state after 5 layers and proposes up to spec_k tokens; the target verifies
    // every one, so the output is the target's own. It never reads the target's KV cache: FP16 is the default and
    // --kv q8_0 (balanced) works too. Its own KV is always FP16.
    // Invariant: dspark_->ctx_len() == cur_pos between calls. forward_rows checks it, commit_tokens and reset keep it.
    void attach_dspark(const std::string& path, int spec_k) {
        static_assert(MAX_PREFILL_CHUNK <= lfm3::dspark::kTapRows && kVerifyChunkMax - 1 <= lfm3::dspark::kBlock);
        if (dspark_) throw std::logic_error("Lfm3Graph: a DSpark drafter is attached already");
        if (cur_pos != 0) throw std::logic_error("Lfm3Graph: attach the DSpark drafter to an empty sequence");
        if (spec_k < 1 || spec_k > kVerifyChunkMax - 1)
            throw std::invalid_argument("LFM DSpark: the draft depth must be 1.." + std::to_string(kVerifyChunkMax - 1) +
                                        " (got " + std::to_string(spec_k) + ")");
        if (vision_) throw std::invalid_argument("LFM DSpark cannot be combined with --vision");
        if (lookup_draft_k_ > 0) throw std::invalid_argument("LFM DSpark cannot be combined with prompt lookup");
        if (cfg.n_layers != 40 || cfg.n_embd != 2048 || cfg.vocab_size != lfm3::dspark::kVocab)
            throw std::invalid_argument("LFM DSpark needs the LFM2.5-24B-A2B target (40 layers, width 2048, vocabulary "
                                        "128000); this " + cfg.arch + " has " + std::to_string(cfg.n_layers) + ", " +
                                        std::to_string(cfg.n_embd) + " and " + std::to_string(cfg.vocab_size));
        float p_min = 0.0f;
        if (const char* env = std::getenv("B70_LFM3_DSPARK_PMIN"); env && *env) {
            char* end = nullptr;
            p_min = std::strtof(env, &end);
            if (end == env || *end || !std::isfinite(p_min))
                throw std::invalid_argument(std::string("B70_LFM3_DSPARK_PMIN must be a number, got ") + env);
            p_min = std::clamp(p_min, 0.0f, 1.0f);
        }
        const bool stats = env_flag("B70_DSPARK_STATS", false);
        dspark_ = std::make_unique<Lfm3DsparkDrafter>(*dev, path, max_ctx);
        dspark_k_ = spec_k;
        dspark_pmin_ = p_min;
        dspark_stats_on_ = stats;
        hc.cache.configure(false, 0);   // see set_serve_mode
        hc.on_reset();
        last_cut_len_ = 0;
        std::fprintf(stderr, "[LFM3] DSpark drafter %s on card %d: k=%d p_min=%.3f draft_mib=%.1f target_kv=%s "
                     "host_cache=off\n", path.c_str(), dev->card_idx, dspark_k_, double(dspark_pmin_),
                     double(dspark_->vram_bytes()) / double(1u << 20), q8_kv ? "q8_0" : "f16");
    }
    size_t dspark_vram_bytes() const { return dspark_ ? dspark_->vram_bytes() : 0; }   // also in total_vram_bytes()
#endif
    size_t vision_vram_bytes() const {
        return vision_ ? vision_->device_bytes() + picture_slab_count_ * sizeof(float) : 0;
    }
    int max_picture_rows() const { return vision_ ? vision_->max_picture_rows() : 0; }
    bool supports_vision() const override { return vision_ != nullptr; }
    bool is_picture(int32_t id) const noexcept override { return find_picture(id) != nullptr; }
    void add_picture(int key, int w, int h, const std::string& path, std::string& reply) override {
        if (!vision_) throw NoVisionError();
        if (key < 0 || int64_t(key) >= kPictureKeySpan)
            throw std::invalid_argument("picture key must be 0.." + std::to_string(kPictureKeySpan - 1));
        const auto geo = vision_->geometry(w, h);   // std::invalid_argument for a bad size
        const auto rgb = lfm3_vision::read_rgb(path, geo.rgb_bytes);
        lfm3_vision::Sha256 sha;
        const int32_t wh[2] = {w, h};
        sha.update(wh, sizeof(wh));
        sha.update(rgb.data(), rgb.size());
        const auto raw_content = sha.digest();
        const auto projector_id = vision_->projector_identity();
        auto format_reply = [&](const Pic& pic, bool cached) {
            char b[160];
            std::snprintf(b, sizeof(b), "@@IMG %d %d %d %.3f%s", key, pic.count, pic.first_id,
                          cached ? 0.0 : vision_->last_seconds(), cached ? " cached" : "");
            return std::string(b);
        };
        const uint32_t ukey = uint32_t(key);
        const size_t count = elems(geo.rows, cfg.n_embd);
        if (const auto it = pics_.find(ukey); it != pics_.end()) {
            Pic& held = it->second;
            if (held.raw_content != raw_content || held.w != w || held.h != h)
                throw std::invalid_argument("image-id-collision: key " + std::to_string(key) + " holds another picture");
            if (held.projector_id == projector_id) {
                reply = format_reply(held, true);
            } else {
                // place_picture can evict the old entry. Keep its slice intact until encoding succeeds.
                if (held.count != geo.rows)
                    throw std::logic_error("Lfm3Graph: picture row count changed on mode switch");
                vit_preproc::DeviceBytes staging;
                const size_t bytes = count * sizeof(float);
                auto* rows = reinterpret_cast<float*>(staging.reserve(*dev, bytes));
                if (vision_->encode(rgb.data(), rgb.size(), w, h, rows) != held.count)
                    throw std::logic_error("Lfm3Graph: encoder row count changed");
                auto result = format_reply(held, false);
                dev->q.memcpy(picture_slab_ + held.offset, rows, bytes);
                dev->q.wait_and_throw();
                held.projector_id = projector_id;
                reply = std::move(result);
            }
            held.used = ++picture_clock_;
            return;
        }
        if (count > picture_slab_count_) throw std::invalid_argument("picture rows exceed B70_LFM_VISION_DEV_MB");
        if (int64_t(next_picture_id_) + geo.rows > int64_t(std::numeric_limits<int32_t>::max()))
            throw std::runtime_error("Lfm3Graph: picture ID space exhausted");
        const size_t offset = place_picture(count);
        if (vision_->encode(rgb.data(), rgb.size(), w, h, picture_slab_ + offset) != geo.rows)
            throw std::logic_error("Lfm3Graph: encoder row count changed");
        Pic pic;
        pic.offset = offset;
        pic.first_id = next_picture_id_;
        pic.count = geo.rows;
        pic.w = w;
        pic.h = h;
        pic.raw_content = raw_content;
        pic.projector_id = projector_id;
        pic.used = ++picture_clock_;
        auto result = format_reply(pic, false);
        pics_.emplace(ukey, pic);
        try {
            picture_index_.emplace(pic.first_id, ukey);
        } catch (...) {
            pics_.erase(ukey);
            throw;
        }
        next_picture_id_ += geo.rows;
        reply = std::move(result);
    }
    int hc_wide_slots() const noexcept { return 1; }
    int hc_max_ctx() const noexcept { return max_ctx; }
    HostCacheKey hc_key() const noexcept {
        HostCacheKey key = hc_glue::make_key(q8_kv);
        // Issue #794: the mode picks the prefill kernels of every graph, dense or MoE, whatever its head_dim.
        key.quality_mode = int(quality_mode_);
        // decode_wire_req is not used by this graph otherwise. Planar experts sum prompt chunks in another order than
        // launch_moe_ffn, DPAS rounds the activations, and a planar tied lm_head sums in another order than the raw one.
        uint32_t planar = 0;
        if (lossless_xmx3p_env_) planar |= 1u << 24;                           // B70_LFM3_LOSSLESS_XMX3P
        if (kernel_plan::gemv_runtime_plan().xmx_prefill) planar |= 1u << 25;   // B70_XMX_PREFILL
        if (tied_emb_q8p_) planar |= 1u << 27;
        if (repacked_experts_ > 0) planar |= 1u << 28;
        if (q8p_moe_dpas()) planar |= 1u << 29;
#ifndef B70_XE_LPG
        // FA2 and split-K attention (head_dim 64) round differently from the exact kernel. The bit says that they are
        // allowed. B70_LFM3_ATTN_HD64_FA2, B70_FA_XMX, B70_GQA_SPLITK and the split override are not in the key: they are
        // read once, and the cache does not outlive the process.
        if (attn_hd64_fast_allowed(verify_mode_on())) planar |= 1u << 26;
#endif
        key.decode_wire_req = static_cast<int32_t>(static_cast<uint32_t>(key.decode_wire_req) | planar);
        return key;
    }
    int hc_ranks() const noexcept { return 1; }
    sycl::queue& hc_queue(int /*r*/) { return dev->q; }
    template <class Fn>
    size_t hc_visit(int /*r*/, int pos, Fn&& fn) {
        size_t off = 0;
        auto emit = [&](void* p, size_t bytes, bool vmm) {
            if (!p || bytes == 0) return;
            fn(p, off, bytes, vmm);
            off += bytes;
        };
        const size_t conv_bytes = static_cast<size_t>(d_conv()) * static_cast<size_t>(cfg.n_embd) * sizeof(float);
        for (Layer& lw : layers) {
            if (lw.is_conv) {
                emit(lw.conv_state, conv_bytes, false);
            } else if (lw.kv_ring) {
                // Save/restore the live logical suffix [first, pos) as at most two contiguous physical ring spans.
                // Restoring at the same logical position recreates every row future SWA attention can read.
                const int first = std::max(0, pos - cfg.swa_window);
                const int n = std::max(0, pos - first);
                if (n > 0) {
                    const size_t r0 = lfm3_swa_kv_ring_row(uint32_t(first));
                    const size_t n1 = std::min<size_t>(
                        static_cast<size_t>(n), static_cast<size_t>(kLfm3SwaKvRingRows) - r0);
                    const size_t n2 = static_cast<size_t>(n) - n1;
                    auto emit_ring_span = [&](size_t row0, size_t rows) {
                        if (rows == 0) return;
                        const size_t elem_off = row0 * static_cast<size_t>(kv_dim);
                        const size_t elems = rows * static_cast<size_t>(kv_dim);
                        if (!q8_kv) {
                            emit(lw.k_f16 + elem_off, elems * sizeof(sycl::half), false);
                            emit(lw.v_f16 + elem_off, elems * sizeof(sycl::half), false);
                        } else {
                            emit(lw.k_q8 + elem_off, elems * sizeof(int8_t), false);
                            emit(lw.k_sc + (elem_off / 32u), (elems / 32u) * sizeof(sycl::half), false);
                            emit(lw.v_q8 + elem_off, elems * sizeof(int8_t), false);
                            emit(lw.v_sc + (elem_off / 32u), (elems / 32u) * sizeof(sycl::half), false);
                        }
                    };
                    emit_ring_span(r0, n1);
                    emit_ring_span(0, n2);
                }
            } else {
                hc_glue::emit_kv(emit, q8_kv, static_cast<size_t>(pos), static_cast<size_t>(kv_dim), lw.k_f16, lw.v_f16,
                                 lw.k_q8, lw.k_sc, lw.v_q8, lw.v_sc);
            }
        }
        return off;
    }
    void hc_copy(int /*r*/, bool to_dev, void* dev_ptr, uint8_t* host_ptr, size_t bytes, bool vmm) {
#if defined(B70_HAS_L0_BCS_INTEROP)
        const bool use_vmm = vmm && vmm_kv != nullptr;
#else
        const bool use_vmm = false;
        (void)vmm;
#endif
        hc_glue::copy_slice(dev->q, to_dev, dev_ptr, host_ptr, bytes, use_vmm, reinterpret_cast<uint8_t*>(d_up),
                            elems(MAX_PREFILL_CHUNK, cfg.n_ff) * sizeof(float));
    }
    void hc_before_restore(int pos) {
        if (dspark_k_ > 0) throw std::logic_error("LFM3 host cache: a snapshot has no DSpark draft KV");
        cur_pos = 0;
        seq_had_picture_ = false;
        ensure_vmm_kv(pos);
    }
    void hc_after_restore(int pos) { cur_pos = pos; }

    size_t total_vram_bytes() const override {
        size_t bytes = dev->total_vram_bytes;
#if defined(B70_HAS_L0_BCS_INTEROP)
        if (vmm_kv) bytes += vmm_kv->total_physical_allocated_bytes();
#endif
        return bytes;
    }
    size_t min_uncommitted_kv_bytes_per_rank(size_t rank = 0) const override {
#if defined(B70_HAS_L0_BCS_INTEROP)
        if (rank != 0 || !vmm_kv || vmm_slots <= 0) return 0;
        const size_t rows = static_cast<size_t>(std::max(1, std::min(max_ctx, 256)));
        const size_t page = vmm_kv->page_size();
        if (vmm_row_bytes > 0 && rows > std::numeric_limits<size_t>::max() / vmm_row_bytes)
            return std::numeric_limits<size_t>::max();
        const size_t raw = rows * vmm_row_bytes;
        const size_t plane = page > 0
            ? (raw > std::numeric_limits<size_t>::max() - (page - 1)
                   ? std::numeric_limits<size_t>::max()
                   : ((raw + page - 1) / page) * page)
            : raw;
        const size_t n = static_cast<size_t>(vmm_slots);
        if (plane > std::numeric_limits<size_t>::max() / n) return std::numeric_limits<size_t>::max();
        return plane * n;
#else
        (void)rank;
        return 0;
#endif
    }

    int32_t forward_chunk(const int32_t* tokens, int M, bool compute_logits) override {
#if defined(B70_HAS_L0_BCS_INTEROP)
        lfm3_vmm_keep::HealthGuard health(vmm_healthy_);
#endif
        if (json_engine_ && json_engine_->stopped()) return -1;
        ProfStep step(*this, in_prefill_ || M > 1 ? prof_prefill_ : prof_decode_, M);
        forward_rows(tokens, M, compute_logits ? 1 : 0, false);
        int32_t next = -1;
        if (compute_logits) {
            if (logits_selection_active()) {
                next = sample_last_row_1rank(dev->q, d_logits, cfg.vocab_size, cur_pos + M);
            } else {
                launch_argmax(dev->q, d_logits, cfg.vocab_size, d_argmax);
                dev->q.memcpy(&next, d_argmax, sizeof(next)).wait_and_throw();
            }
        }
        commit_tokens(tokens, M);
        return next;
    }

    void decode_step_mtp(int32_t cur_tok, int max_new, std::vector<int32_t>& out_tokens,
                         int* out_drafted, int* out_accepted, const std::vector<int32_t>* stop_ids) override {
#if defined(B70_HAS_L0_BCS_INTEROP)
        lfm3_vmm_keep::HealthGuard health(vmm_healthy_);
#endif
        out_tokens.clear();
        if (out_drafted) *out_drafted = 0;
        if (out_accepted) *out_accepted = 0;
        if (max_new <= 0 || (json_engine_ && json_engine_->stopped())) return;
        ProfStep step(*this, prof_decode_, 1);   // with the drafting; forward_chunk below then adds no step of its own
        int32_t batch[kVerifyChunkMax] = {cur_tok};
        int nd = 0;
#ifdef B70_LFM3_HAS_DSPARK
        const int dspark_cap = dspark_ ? std::min({dspark_k_, max_new - 1, max_ctx - cur_pos - 1}) : 0;
        if (dspark_cap > 0) nd = draft_dspark(cur_tok, dspark_cap, batch + 1);
        const bool dspark_early = nd < dspark_cap;   // p_min cut the block short
#endif
        const int cap = std::min({lookup_draft_k_, max_new - 1, max_ctx - cur_pos - 1});   // 0 with DSpark
        if (cap > 0) nd = lookup_.propose(lookup_hist_.data(), int(lookup_hist_.size()), cur_tok, cap, batch + 1);
        if (nd == 0) {
            out_tokens.assign(1, forward_chunk(&cur_tok, 1, true));
#ifdef B70_LFM3_HAS_DSPARK
            if (dspark_cap > 0) note_dspark_step(0, 0, dspark_early);
#endif
            return;
        }
        int32_t sampled[kVerifyChunkMax];
        if (json_active()) {
            const auto plan = json_verify_plan(batch, nd + 1);
            if (!plan.rows()) {
                step.tokens = 0;
                return;
            }
            nd = plan.rows() - 1;  // Even a one-row correction goes through the convolution verify window.
            forward_verify_batch(batch, nd + 1, sampled, stop_ids, &plan);
        } else {
            forward_verify_batch(batch, nd + 1, sampled, stop_ids);
        }
        int accepted = 0;
        while (accepted < nd && !is_stop(sampled[accepted], stop_ids) &&
               sampled[accepted] == batch[accepted + 1]) ++accepted;
        const int committed = accepted + 1;
        step.tokens = committed;
        out_tokens.assign(sampled, sampled + committed);
        // At commit C the last DConv inputs occupy window[C .. C+DConv), even when C < DConv.
        // Commit DSpark taps BEFORE mutating live ShortConv state so a nonfinite draft KV throw leaves conv_state intact.
#ifdef B70_LFM3_HAS_DSPARK
        bool dspark_committed = false;
        if (dspark_) {
            ProfScope prof(dev->q, prof_);
            prof.span("dspark_commit");
            try {
                dspark_->commit_taps(dev->q, committed, cur_pos);
            } catch (...) {
                dspark_state_dirty_ = true;
                throw;
            }
            dspark_committed = true;
        }
#endif
        try {
            lfm3_detail::launch_commit_conv_states(dev->q, conv_states_, verify_windows_, conv_layers_,
                                                    d_conv(), cfg.n_embd, committed);
        } catch (...) {
#ifdef B70_LFM3_HAS_DSPARK
            if (dspark_) dspark_state_dirty_ = true;
#endif
            throw;
        }
#ifdef B70_LFM3_HAS_DSPARK
        commit_tokens(batch, committed, dspark_committed);
#else
        commit_tokens(batch, committed);
#endif
#ifdef B70_LFM3_HAS_DSPARK
        if (dspark_) note_dspark_step(nd, accepted, dspark_early);
#endif
        if (out_drafted) *out_drafted = nd;
        if (out_accepted) *out_accepted = accepted;
    }

private:
    // Hides ::b70::launch_gemm in this class, so that every launch gets a plan read at that moment. Issue #794: Lossless
    // never takes the rounding 1- and 2-plane XMX kernels. By default Lossless stays on exact SerialFp32 GEMV; opt-in
    // B70_LFM3_LOSSLESS_XMX3P=1 enables the 3-plane BF16 split for Q8_0/Q8_0_P prefill (M >= 8, !drafter).
    // plan.verify already combines outer_verify || verifying || M == 1 via forward_rows()' VerifyScope.
    void launch_gemm(sycl::queue& q, uint32_t wtype, const uint8_t* W, const float* X, float* Y, int N, int K, int M) {
        namespace xl = lfm3::xmx_lossless;
        auto plan = kernel_plan::gemv_runtime_plan();
        const bool drafter = drafter_mode_on();
        const auto route = xl::select_nonmoe_route(quality_mode_ == QualityMode::Lossless, plan.verify, false,
                                                   plan.xmx_prefill, wtype, M, N, K, drafter, lossless_xmx3p_env_);
        if (route == xl::NonMoeRoute::BalancedXmx) {
            ::b70::launch_gemm(q, wtype, W, X, Y, N, K, M, nullptr, false, false, false, std::nullopt, plan, drafter);
            return;
        }
#if !defined(B70_XE_LPG)
        if (route == xl::NonMoeRoute::LosslessXmx3p && &q == &dev->q && ensure_xmx3p_scratch(M, K) &&
            xl::try_launch_lossless_xmx3p(q, wtype, W, X, Y, N, K, M, xmx3p_scratch_, xmx3p_scratch_bytes_))
            return;
#endif
        plan.xmx_prefill = false;
        ::b70::launch_gemm(q, wtype, W, X, Y, N, K, M, nullptr, false, false, false, std::optional<bool>(false), plan,
                           drafter);
    }

#if !defined(B70_XE_LPG)
    // Scratch of the 3-plane kernels, allocated by their first launch: Balanced and B70_XMX_PREFILL=0 never pay for it.
    // False (the caller runs FP32) if it does not fit; growth is then not tried again.
    bool ensure_xmx3p_scratch(int M, int K) {
        namespace xl = lfm3::xmx_lossless;
        const size_t need = xl::lossless_xmx3p_scratch_bytes(M, K);
        if (need == 0) return false;
        if (need <= xmx3p_scratch_bytes_) return true;
        if (xmx3p_alloc_failed_) return false;
        const size_t bytes = xl::lossless_xmx3p_scratch_bytes(std::max(M, MAX_PREFILL_CHUNK), std::max({K, cfg.n_embd, cfg.n_ff, 2048}));
        if (bytes < need) return false;
        uint8_t* grown = nullptr;
        try {
            grown = dev->alloc_dev_aligned<uint8_t>(64, bytes);   // counted in total_vram_bytes, freed with dev
        } catch (const std::exception& e) {
            xmx3p_alloc_failed_ = true;
            std::fprintf(stderr, "[LFM3] lossless XMX scratch unavailable (%s); using FP32 kernels\n", e.what());
            return false;
        }
        if (xmx3p_scratch_) {
            dev->q.wait();   // earlier launches may still read the old buffer
            if (auto it = std::find(dev->allocs.begin(), dev->allocs.end(), static_cast<void*>(xmx3p_scratch_));
                it != dev->allocs.end())
                dev->allocs.erase(it);
            sycl::free(xmx3p_scratch_, dev->ctx);
            dev->total_vram_bytes -= xmx3p_scratch_bytes_;
        }
        xmx3p_scratch_ = grown;
        xmx3p_scratch_bytes_ = bytes;
        return true;
    }
#endif

    static bool is_stop(int32_t token, const std::vector<int32_t>* stops) {
        return stops && std::find(stops->begin(), stops->end(), token) != stops->end();
    }

    // hc_glue::save_snapshot for this one-rank graph. The saved entry holding the first protected_prefix_len tokens is
    // never evicted to make room: the new snapshot is skipped instead when the budget cannot hold both.
    bool lfm3_save_snapshot(int32_t next_tok, size_t protected_prefix_len = 0, bool* already_present = nullptr) {
        if (already_present) *already_present = false;
        if (last_req_cancelled()) return false;   // finish_request() of a cancelled request
        if (!hc.active(1) || !hc.hist_ok) return false;
        const int pos = current_pos();
        if (pos <= 0 || pos > max_ctx || static_cast<size_t>(pos) < hc.cache.min_tokens()) return false;
        if (hc.hist.size() != static_cast<size_t>(pos)) return false;
        const HostCacheKey key = hc_key();
        size_t total = 0;
        HostCacheEntry entry;
        try {
            total = hc_visit(0, pos, [](void*, size_t, size_t, bool) noexcept {});
            const size_t ov_before = hc.cache.skips_oversize();
            const size_t pr_before = hc.cache.skips_protected();
            if (!hc.cache.prepare_slot(key, hc.hist.data(), hc.hist.size(), total, next_tok, protected_prefix_len)) {
                if (already_present && total > 0 &&
                    hc.cache.skips_oversize() == ov_before && hc.cache.skips_protected() == pr_before)
                    *already_present = true;
                return false;
            }
            entry.key = key;
            entry.tokens = hc.hist;
            entry.next_tok = next_tok;
            entry.rank_blobs.resize(1);
            entry.rank_blobs[0].resize(total);
        } catch (const std::bad_alloc&) {
            return false;
        }
        with_host_cache_copy_batch(hc_queue(0), [&] {
            uint8_t* base = entry.rank_blobs[0].data();
            const size_t got = hc_visit(0, pos, [&](void* dev_ptr, size_t off, size_t bytes, bool vmm) {
                hc_copy(0, /*to_dev=*/false, dev_ptr, base + off, bytes, vmm);
            });
            if (got != total) throw std::logic_error("host cache: snapshot size drift");
        });
        try {
            return hc.cache.insert(std::move(entry), protected_prefix_len);
        } catch (const std::bad_alloc&) {
            return false;
        }
    }

    // hc_glue::prefill plus one snapshot at the cut before the think tail, which the next turn's prompt still contains.
    int32_t lfm3_prefill(const int32_t* tokens, size_t n, int max_chunk) {
        hc.last = {};
        set_last_prefill_cancelled(false);
        last_cut_len_ = 0;
        // Clear both lengths on any cancel or thrown exception so finish_request() never protects a stale cut or prompt.
        struct CutGuard {
            size_t& cut;
            size_t& prompt;
            size_t prompt_len = 0;
            bool commit = false;
            ~CutGuard() {
                if (!commit) cut = 0;
                prompt = commit ? prompt_len : 0;
            }
        } cut_guard{last_cut_len_, hc.last_prompt_snapshot_len};
        if (!tokens || n == 0) return -1;
        const int cur = current_pos();
        if (cur == 0) hc.last_prompt_snapshot_len = 0;
        const size_t prev_prompt_len = hc.last_prompt_snapshot_len;
        if (n > static_cast<size_t>(std::max(0, max_ctx - cur)))
            throw std::runtime_error("Context limit exceeded (" + std::to_string(max_ctx) + ")");
        const int eff_chunk = std::max(1, std::min(max_chunk, MAX_PREFILL_CHUNK));
        // Verify residency before protecting derived_cut so an evicted cut falls back to last_prompt_snapshot_len.
        const size_t derived_cut = (hc.active(1) && cur == 0)
                                       ? lfm3_hc::derive_think_cut(tokens, n, think_tail_tokens_, hc.cache.min_tokens())
                                       : 0;
        last_cut_len_ = 0;
        size_t restored = 0;
        int32_t next_tok = -1;
        // A cached greedy next_tok cannot stand in for a sampled or constrained pick: recompute the last row.
        const bool sampling = sampling_active() || json_active();
        const size_t lookup_n = sampling ? n - 1 : n;
        if (hc.active(1) && cur == 0 && lookup_n > 0) {
            if (const HostCacheEntry* hit = hc.cache.find_longest_prefix(hc_key(), tokens, lookup_n, /*touch=*/true,
                                                                         /*allow_exact_without_next=*/sampling)) {
                const double t0 = now_s();
                try {
                    hc_glue::restore_snapshot(*this, *hit);
                } catch (...) {
                    try { reset(); } catch (...) {}
                    throw;
                }
                hc.last.restore_ms = (now_s() - t0) * 1e3;
                restored = hit->tokens.size();
                if (restored == n) {
                    if (cancel_requested()) {
                        set_last_prefill_cancelled(true);
                        hc.last.restored = restored;
                        hc.last.evaluated = 0;
                        return -1;
                    }
                    next_tok = hit->next_tok;
                }
            }
        }
        if (derived_cut > 0) {
            if (restored == derived_cut) {
                last_cut_len_ = derived_cut;
            } else if (restored > derived_cut) {
                const HostCacheEntry* cut_hit = hc.cache.find_longest_prefix(
                    hc_key(), tokens, derived_cut, /*touch=*/true, /*allow_exact_without_next=*/true);
                if (cut_hit && cut_hit->tokens.size() == derived_cut) last_cut_len_ = derived_cut;
            }
        }
        cut_guard.prompt_len = (cur == 0) ? restored : prev_prompt_len;
        if (restored < n) {
            struct FutureGuard {
                Lfm3Graph& g;
                ~FutureGuard() { g.set_prefill_future_tokens(0); }
            } guard{*this};
            const size_t cut = (derived_cut > restored) ? derived_cut : 0;   // 0 too when restored from the cut itself
            size_t off = restored;
            bool cancelled = false;
            while (off < n && !(cancelled = cancel_requested())) {
                const size_t step = lfm3_hc::next_prefill_chunk_len(off, n, static_cast<size_t>(eff_chunk), cut);
                const bool is_last = (off + step == n);
                const size_t rem = n - (off + step);
                set_prefill_future_tokens(rem > static_cast<size_t>(std::numeric_limits<int>::max())
                                              ? std::numeric_limits<int>::max() : static_cast<int>(rem));
                next_tok = forward_chunk(tokens + off, static_cast<int>(step), is_last);
                off += step;
                if (cut > 0 && off == cut && hc.active(1) && !cancel_requested() &&
                    static_cast<size_t>(current_pos()) == cut) {
                    const double t0 = now_s();
                    bool cut_already = false;
                    const bool cut_saved = lfm3_save_snapshot(/*next_tok=*/-1, /*protected_prefix_len=*/0, &cut_already);
                    if (cut_saved) hc.last.keep_ms += (now_s() - t0) * 1e3;
                    if (cut_saved || cut_already) {
                        last_cut_len_ = derived_cut;
                        cut_guard.prompt_len = derived_cut;
                    }
                }
            }
            if (cancelled || cancel_requested()) {   // the second poll: an X during the last chunk
                // Rows [0, current_pos()) stay live on the device. No snapshot: its D2H copy would delay the reply.
                set_last_prefill_cancelled(true);
                hc.last.restored = restored;
                hc.last.evaluated = off - restored;
                return -1;
            }
            // A sampled or constrained pick is never stored (next_tok = -1), as in hc_glue::prefill.
            if (hc.active(1) && static_cast<size_t>(current_pos()) == static_cast<size_t>(cur) + n) {
                const double t0 = now_s();
                bool already_present = false;
                const bool saved = lfm3_save_snapshot(sampling ? -1 : next_tok, last_cut_len_, &already_present);
                if (saved) hc.last.keep_ms += (now_s() - t0) * 1e3;
                if (saved || already_present) cut_guard.prompt_len = static_cast<size_t>(current_pos());
            }
        }
        hc.last.restored = restored;
        hc.last.evaluated = n - restored;
        if (!cancel_requested()) cut_guard.commit = true;
        return next_tok;
    }

    // PromptLookup history never holds picture ids (>= vocab), so a draft can never propose one.
    void append_lookup_history(const int32_t* tokens, int n) {
        if (!vision_) {
            lookup_hist_.insert(lookup_hist_.end(), tokens, tokens + n);
            return;
        }
        for (int i = 0; i < n; ++i)
            if (tokens[i] >= 0 && tokens[i] < cfg.vocab_size) lookup_hist_.push_back(tokens[i]);
    }

#ifdef B70_LFM3_HAS_DSPARK
    // Returns 0..cap draft tokens. The queue is in order and the drafter works in its own buffers: d_x, d_norm and
    // d_logits of the target stay as they are. Draft rows (at most 7) fit the by-value token path.
    int draft_dspark(int32_t cur_tok, int cap, int32_t* drafts) {
        ProfScope prof(dev->q, prof_);
        prof.span("dspark_draft");
        const auto embed = [this](sycl::queue&, const int32_t* ids, int M, float* dst) {
            submit_token_embedding_into(ids, M, /*inline_tokens=*/true, dst);
        };
        // The drafter has applied its own output norm: only the target's head and its scale are left.
        const auto head = [this](sycl::queue& q, const float* h, int M, float* logits) {
            launch_gemm(q, lm_head.type, lm_head.ptr, h, logits, cfg.vocab_size, cfg.n_embd, M);
            lfm3_detail::launch_scale(q, logits, elems(M, cfg.vocab_size), lm_head_scale);
        };
        const int nd = dspark_->draft_block(dev->q, cur_tok, cur_pos, cap, dspark_pmin_, embed, head, dspark_drafts_,
                                            dspark_stats_on_ ? &dspark_confs_ : nullptr);
        std::copy_n(dspark_drafts_.begin(), nd, drafts);
        return nd;
    }
    // A finished step that asked for drafts. Steps without room for one (last token, full context) are not counted.
    void note_dspark_step(int drafted, int accepted, bool early) {
        if (!dspark_stats_on_) return;
        ++dspark_req_.steps;
        dspark_req_.drafted += uint64_t(drafted);
        dspark_req_.accepted += uint64_t(accepted);
        dspark_req_.early_stops += early;
        for (int i = 0; i < drafted; ++i) dspark_req_.conf_sum += dspark_confs_[size_t(i)];
    }
    // B70_DSPARK_STATS=1: one line per request. al = tokens per step; avg_conf is over the verified drafts (nan: none).
    void dspark_report() noexcept {
        const auto r = std::exchange(dspark_req_, {});
        if (!r.steps) return;
        std::fprintf(stderr, "[DSPARK_STATS] steps=%llu drafted=%llu accepted=%llu al=%.4f early_stops=%llu avg_conf=%.4f\n",
                     (unsigned long long)r.steps, (unsigned long long)r.drafted, (unsigned long long)r.accepted,
                     double(r.accepted + r.steps) / double(r.steps), (unsigned long long)r.early_stops,
                     r.drafted ? r.conf_sum / double(r.drafted) : std::numeric_limits<double>::quiet_NaN());
    }
#endif

    void commit_tokens(const int32_t* tokens, int n, bool dspark_already_committed = false) {
#ifdef B70_LFM3_HAS_DSPARK
        if (dspark_ && !dspark_already_committed) {   // the first n captured rows enter the draft KV, the rejected ones are dropped
            ProfScope prof(dev->q, prof_);
            prof.span("dspark_commit");
            try {
                dspark_->commit_taps(dev->q, n, cur_pos);
            } catch (...) {
                dspark_state_dirty_ = true;
                throw;
            }
        }
#else
        (void)dspark_already_committed;
#endif
        if (lookup_draft_k_ > 0 && !in_prefill_) append_lookup_history(tokens, n);
        cur_pos += n;
        if (!seq_had_picture_) hc.on_tokens(1, tokens, n);
    }

    void forward_rows(const int32_t* tokens, int M, int logits_rows, bool verifying) {
        if (M <= 0 || M > MAX_PREFILL_CHUNK) throw std::invalid_argument("Invalid LFM3 chunk size");
        if (M > max_ctx - cur_pos) throw std::out_of_range("LFM3 context limit exceeded");
        if (vision_ && !picture_index_.empty()) {
            if (!tokens) throw std::invalid_argument("LFM3 null token pointer");
            for (int i = 0; i < M; ++i)
                if ((tokens[i] < 0 || tokens[i] >= cfg.vocab_size) && !is_picture(tokens[i]))
                    throw std::out_of_range("LFM3 invalid prompt token " + std::to_string(tokens[i]));
        } else {
            validate_token_ids(tokens, M, cfg.vocab_size);
        }
#ifdef B70_LFM3_HAS_DSPARK
        if (dspark_state_dirty_)
            throw std::logic_error("LFM3 DSpark state dirty after failed commit; reset() required");
        // Drops the rows of a forward that never committed, and throws if the draft KV does not end at cur_pos.
        if (dspark_) dspark_->commit_taps(dev->q, 0, cur_pos);
#endif
        ensure_vmm_kv(cur_pos + M);
        if (q8p_banner_state_ < 0) print_q8p_banner();   // nobody has set a mode
        // Ordinary multi-row prompt chunks retain their prefill GEMM dispatch. Verify rows run the kernels of serial decode
        // in every mode (Issue #794: Balanced took XMX at M = 8).
        const bool outer_verify = verify_mode_on();   // of the caller; the scope turns it on for every single row as well
        VerifyScope scope(outer_verify || verifying || M == 1);
        const bool inline_tokens = verifying || (inline_logits_embedding && logits_rows && M <= kVerifyChunkMax);
        run_layers(tokens, M, inline_tokens, int(verifying) | int(outer_verify) << 1);
        if (!logits_rows) return;
        ProfScope prof(dev->q, prof_);
        prof.span("lm_head");
        const float* x = d_x + elems(M - logits_rows, cfg.n_embd);
        launch_rmsnorm(dev->q, x, output_norm, d_norm, logits_rows, cfg.n_embd, cfg.rms_eps);
        launch_gemm(dev->q, lm_head.type, lm_head.ptr, d_norm, d_logits, cfg.vocab_size, cfg.n_embd, logits_rows);
        lfm3_detail::launch_scale(dev->q, d_logits, elems(logits_rows, cfg.vocab_size), lm_head_scale);
    }

    void forward_verify_batch(const int32_t* tokens, int M, int32_t* sampled,
                              const std::vector<int32_t>* stops, const JsonVerifyPlan* plan = nullptr) {
        if (M < 1 || M > kVerifyChunkMax) throw std::invalid_argument("Invalid LFM3 verify width");
        forward_rows(tokens, M, M, true);
        if (!logits_selection_active()) {
            launch_argmax_batched(dev->q, d_logits, M, cfg.vocab_size, d_argmax);
            dev->q.memcpy(sampled, d_argmax, sizeof(*sampled) * M).wait_and_throw();
            return;
        }
        struct RestoreHistory {
            std::vector<int32_t>& hist;
            size_t size;
            ~RestoreHistory() { hist.resize(size); }
        } restore{sampling_history, sampling_history.size()};
        for (int m = 0; m < M; ++m) {
            sampled[m] = sample_last_row_1rank(dev->q, d_logits + elems(m, cfg.vocab_size), cfg.vocab_size,
                                               cur_pos + m + 1, plan, m);
            if (m + 1 == M || sampled[m] != tokens[m + 1] || is_stop(sampled[m], stops)) break;
            if (sampling_.has_rep()) sampling_history.push_back(tokens[m + 1]);
        }
    }

    static size_t elems(int m, int n) { return static_cast<size_t>(m) * static_cast<size_t>(n); }

    // Preserve layer-order views for plain decode, reset and host-prefix snapshots.
    void init_conv_storage() {
        conv_layers_ = std::count(cfg.layer_kv_heads.begin(), cfg.layer_kv_heads.end(), 0);
        if (!conv_layers_) return;
        const size_t state = elems(d_conv(), cfg.n_embd);
        const size_t window = elems(d_conv() + kVerifyChunkMax, cfg.n_embd);
        conv_states_ = dev->alloc_dev<float>(conv_layers_ * state);
        verify_windows_ = dev->alloc_dev<float>(conv_layers_ * window);
        size_t index = 0;
        for (size_t l = 0; l < layers.size(); ++l) {
            if (cfg.layer_kv_heads[l] != 0) continue;
            layers[l].conv_state = conv_states_ + index * state;
            layers[l].verify_window = verify_windows_ + index * window;
            ++index;
        }
    }

    bool layer_is_swa(int l) const noexcept {
        return (is_lfm3 || has_swa_pattern_) ? bool(cfg.layer_is_swa[l])
                                             : (cfg.layer_kv_heads[l] != 0 && cfg.swa_window > 0);
    }

    bool layer_uses_swa_ring(int l) const noexcept {
        return cfg.layer_kv_heads[l] != 0 && lfm3_swa_kv_ring_eligible(
            lfm3_swa_kv_ring_env_enabled(), false, layer_is_swa(l), true,
            MAX_PREFILL_CHUNK, MAX_PREFILL_CHUNK, cfg.swa_window, max_ctx);
    }

    void init_vmm_kv() {
        const char* env = std::getenv("B70_VMM_KV");
        std::string mode = env && *env ? env : "auto";
        for (char& c : mode) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        if (mode == "0" || mode == "false" || mode == "off") return;
        const bool forced = mode == "1" || mode == "true" || mode == "on";
        if (!forced && mode != "auto") {
            std::fprintf(stderr, "[LFM3] unknown B70_VMM_KV=%s; using static KV\n", env);
            return;
        }
#if defined(B70_HAS_L0_BCS_INTEROP)
        int linear_attn_layers = 0;
        for (size_t l = 0; l < layers.size(); ++l)
            if (cfg.layer_kv_heads[l] > 0 && !layer_uses_swa_ring(static_cast<int>(l))) ++linear_attn_layers;
        if (linear_attn_layers > std::numeric_limits<int>::max() / 2)
            throw std::length_error("LFM3 VMM KV slot count overflow");
        vmm_slots = 2 * linear_attn_layers;
        vmm_row_bytes = static_cast<size_t>(kv_dim) * (q8_kv ? sizeof(int8_t) : sizeof(sycl::half));
        const size_t scale_row = q8_kv ? static_cast<size_t>(kv_dim / 32) * sizeof(sycl::half) : 0;
        const size_t static_slot_bytes = (vmm_row_bytes + scale_row) * max_ctx;
        constexpr size_t auto_threshold = 64ULL << 20;
        if (!vmm_slots || (!forced && static_slot_bytes <= (auto_threshold - 1) / vmm_slots)) return;
        if (!vmm_supported(dev->q) || !dev->dev.has(sycl::aspect::ext_intel_free_memory)) {
            std::fprintf(stderr, "[LFM3] VMM KV unavailable on card %d; using static KV\n", dev->card_idx);
            return;
        }
        try {
            const size_t limit = dev->vram_limit();
            vmm_kv = std::make_unique<VmmKvPool>(dev->q, vmm_slots, vmm_row_bytes * max_ctx,
                                                 limit, dev->vmm_reserve_bytes());
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[LFM3] VMM KV reservation failed (%s); using static KV\n", e.what());
            return;
        }
        int slot = 0;
        for (size_t l = 0; l < layers.size(); ++l) {
            if (cfg.layer_kv_heads[l] == 0 || layer_uses_swa_ring(static_cast<int>(l))) continue;
            void* k = vmm_kv->slot_ptr(slot++);
            void* v = vmm_kv->slot_ptr(slot++);
            if (q8_kv) {
                layers[l].k_q8 = static_cast<int8_t*>(k);
                layers[l].v_q8 = static_cast<int8_t*>(v);
            } else {
                layers[l].k_f16 = static_cast<sycl::half*>(k);
                layers[l].v_f16 = static_cast<sycl::half*>(v);
            }
        }
        constexpr double mib = 1048576.0;
        std::fprintf(stderr, "[LFM3] VMM Paged KV active (reserved=%.2f MiB VA, physical=%.2f MiB, "
                     "page=%g MiB) on card %d\n", vmm_kv->slot_va_size() * vmm_slots / mib,
                     vmm_kv->total_physical_allocated_bytes() / mib, vmm_kv->page_size() / mib, dev->card_idx);
#else
        if (forced) std::fprintf(stderr, "[LFM3] Level Zero VMM unavailable; using static KV\n");
#endif
    }

    void ensure_vmm_kv(int end_pos) {
#if defined(B70_HAS_L0_BCS_INTEROP)
        // This prefix describes backing, never valid tokens. Both clear modes
        // write K/V from cur_pos before attention reads them on the same queue.
        if (!vmm_kv || end_pos <= vmm_committed_pos) return;
#if defined(SYCL_LANGUAGE_VERSION) && !defined(B70_SHARED_HOST_ONLY)
        lfm3_vmm_keep::HealthGuard health(vmm_healthy_);
        const auto cfg = lfm3_vmm_zero::config_from_env();
        lfm3_vmm_zero::grow(*vmm_kv, vmm_slots, vmm_row_bytes, max_ctx, end_pos, vmm_committed_pos, cfg,
            [&](int slot, size_t before, size_t mapped, lfm3_vmm_zero::Poison mode) {
                lfm3_vmm_zero::poison_new(dev->q, vmm_kv->slot_ptr(slot), before, mapped, mode);
            });
        if (lfm3_vmm_keep::stats_enabled())
            lfm3_vmm_keep::trace(*vmm_kv, "grow", true, lfm3_vmm_keep::keep_first_page_enabled(),
                                 lfm3_vmm_keep::batch_reset_enabled(), vmm_committed_pos);
#else
        // Non-SYCL host extraction harnesses use a minimal pool without queue
        // or rollback APIs; retain their original default-clear state model.
        const size_t needed = static_cast<size_t>(end_pos) * vmm_row_bytes;
        const char* skip_clear = std::getenv("B70_LFM3_SKIP_NEW_KV_CLEAR");
        const bool zero_new = !(skip_clear && skip_clear[0] == '1' && skip_clear[1] == '\0');
        size_t common_end = static_cast<size_t>(max_ctx);
        for (int s = 0; s < vmm_slots; ++s) {
            const size_t mapped = vmm_kv->ensure_committed(s, needed, zero_new);
            common_end = std::min(common_end, mapped / vmm_row_bytes);
        }
        vmm_committed_pos = static_cast<int>(common_end);
#endif
#else
        (void)end_pos;
#endif
    }

    void validate_geometry(const GGUFFile& gguf) {
        const std::string p = cfg.arch + ".";
        // The shared launchers round 32-bit batch extents up to a work group.
        constexpr int max_batch_dim = (std::numeric_limits<int>::max() - 255) / MAX_PREFILL_CHUNK;
        // Shared GQA kernels take any head size up to 256 in multiples of 32 (LFM3 128, LFM2.5 64);
        // the Q8_0 KV scale rows also need kv_dim % 32 == 0, which head_dim % 32 == 0 gives.
        const bool head_ok = cfg.head_dim > 0 && cfg.head_dim <= 256 && cfg.head_dim % 32 == 0 &&
                             (!is_lfm3 || cfg.head_dim == 128);
        if (cfg.n_embd <= 0 || cfg.n_embd > max_batch_dim / 3 || cfg.n_ff <= 0 || cfg.n_ff > max_batch_dim ||
            cfg.n_layers <= 0 || cfg.n_heads <= 0 || !head_ok ||
            static_cast<int64_t>(cfg.n_heads) * cfg.head_dim != cfg.n_embd || cfg.rope_dim != cfg.head_dim ||
            cfg.max_ctx_train <= 0 || cfg.swa_window < 0 || (is_lfm3 && cfg.swa_window == 0) ||
            cfg.vocab_size <= 0 || cfg.vocab_size > std::numeric_limits<int>::max() - 255 ||
            !(std::isfinite(cfg.rms_eps) && cfg.rms_eps > 0.0f) ||
            !(std::isfinite(cfg.rope_theta) && cfg.rope_theta > 0.0f) ||
            (is_lfm3 && !(std::isfinite(cfg.rope_theta_swa) && cfg.rope_theta_swa > 0.0f)))
            throw std::runtime_error("Unsupported " + cfg.arch + " geometry");
        auto integer = [&](const char* key, int expected, bool required = true) {
            const auto it = gguf.meta_i.find(p + key);
            if ((it == gguf.meta_i.end() && required) || (it != gguf.meta_i.end() && it->second != expected))
                throw std::runtime_error("Invalid " + cfg.arch + " metadata: " + key);
        };
        auto optional_int = [&](const char* key, int64_t fallback) {
            const auto it = gguf.meta_i.find(p + key);
            return it == gguf.meta_i.end() ? fallback : it->second;
        };
        // Current checkpoints normally use 7 taps (LFM3) or 3 (LFM2 / LFM2.5).
        const int64_t lc = optional_int("shortconv.l_cache", -1);
        if (lc < 3 || lc > 7)
            throw std::runtime_error("Unsupported " + cfg.arch + " shortconv.l_cache");
        l_cache = static_cast<int>(lc);
        integer("block_count", cfg.n_layers);
        integer("embedding_length", cfg.n_embd);
        integer("feed_forward_length", cfg.n_ff);
        integer("attention.head_count", cfg.n_heads);
        integer("context_length", cfg.max_ctx_train);
        integer("attention.sliding_window", cfg.swa_window, is_lfm3);
        integer("attention.key_length", cfg.head_dim, false);
        integer("attention.value_length", cfg.head_dim, false);
        integer("rope.dimension_count", cfg.head_dim, false);
        integer("attention.causal", 1, false);
        auto layer_array = [&](const char* key, bool required) -> const std::vector<int64_t>* {
            const auto it = gguf.meta_ia.find(p + key);
            if (it == gguf.meta_ia.end() && !required) return nullptr;
            if (it == gguf.meta_ia.end() || it->second.size() != static_cast<size_t>(cfg.n_layers))
                throw std::runtime_error("Invalid " + cfg.arch + " per-layer metadata: " + key);
            return &it->second;
        };
        const auto& heads = *layer_array("attention.head_count_kv", true);
        // LFM3 marks SWA layers explicitly; lfm2 / lfm2moe derive them from sliding_window (see the constructor).
        const auto* pattern = layer_array("attention.sliding_window_pattern", is_lfm3);
        bool any_swa = false;
        for (size_t l = 0; l < heads.size(); ++l) {
            if (heads[l] < 0 || heads[l] > cfg.n_heads ||
                (heads[l] && (cfg.n_heads % heads[l] != 0 || (kv_heads && heads[l] != kv_heads))))
                throw std::runtime_error("Invalid or nonuniform " + cfg.arch + " KV-head count");
            if (pattern) {
                const int64_t swa = (*pattern)[l];
                if ((swa != 0 && swa != 1) || (swa && !heads[l]))
                    throw std::runtime_error("Invalid " + cfg.arch + " sliding-window pattern");
                any_swa |= swa != 0;
            }
            if (heads[l]) kv_heads = static_cast<int>(heads[l]);
        }
        if (is_lfm3 && !any_swa) throw std::runtime_error("LFM3 requires sliding-window attention");
        if (kv_heads <= 0) throw std::runtime_error(cfg.arch + " requires at least one attention layer");
        kv_dim = kv_heads * cfg.head_dim;

        leading_dense = cfg.n_layers;
        if (cfg.arch != "lfm2moe") return;
        // lfm2moe (llama.cpp lfm2moe.cpp + build_moe_ffn): blk.[0, leading_dense) dense, the rest routed.
        const int64_t lead = optional_int("leading_dense_block_count", 0);
        const int64_t gating = optional_int("expert_gating_func", 2);   // 1 softmax, 2 sigmoid
        if (lead < 0 || lead > cfg.n_layers) throw std::runtime_error("Invalid lfm2moe leading_dense_block_count");
        if (gating != 1 && gating != 2) throw std::runtime_error("Unsupported lfm2moe expert_gating_func");
        leading_dense = static_cast<int>(lead);
        if (leading_dense == cfg.n_layers) return;
        gating_softmax = gating == 1;
        n_experts = cfg.expert_count;
        top_k = cfg.expert_used_count;
        integer("expert_count", n_experts);
        integer("expert_used_count", top_k);
        expert_w_scale = cfg.expert_weights_scale > 0.0f ? cfg.expert_weights_scale : 1.0f;
        if (!std::isfinite(expert_w_scale)) throw std::runtime_error("Invalid lfm2moe expert_weights_scale");
        if (n_experts <= 0 || n_experts > 256 || top_k <= 0 || top_k > 16 || top_k > n_experts)
            throw std::runtime_error("Unsupported lfm2moe expert geometry");
        // expert_feed_forward_length is a scalar or a per-layer array (llama.cpp get_key_or_arr); the array
        // must be uniform over the routed layers. Without either, take it from the first routed bank.
        int64_t ff = 0;
        if (const auto it = gguf.meta_i.find(p + "expert_feed_forward_length"); it != gguf.meta_i.end()) {
            ff = it->second;
        } else if (const auto* arr = layer_array("expert_feed_forward_length", false)) {
            for (int l = leading_dense; l < cfg.n_layers; ++l) {
                if (l > leading_dense && (*arr)[l] != ff)
                    throw std::runtime_error("Nonuniform lfm2moe expert_feed_forward_length");
                ff = (*arr)[l];
            }
        } else {
            const auto& bank = gguf.require("blk." + std::to_string(leading_dense) + ".ffn_gate_exps.weight");
            ff = bank.n_dims == 3 ? static_cast<int64_t>(bank.ne[1]) : 0;
        }
        if (ff <= 0 || ff > max_batch_dim) throw std::runtime_error("Invalid lfm2moe expert_feed_forward_length");
        ff_exp = static_cast<int>(ff);
    }

    // rows == 0 denotes a rank-one vector. All consumers index using model geometry.
    static void check_tensor(const TensorInfo& ti, int cols, int rows = 0) {
        const size_t nrows = rows ? static_cast<size_t>(rows) : 1;
        if (!ti.host_ptr || ti.n_dims != (rows ? 2u : 1u) || ti.ne[0] != static_cast<size_t>(cols) ||
            ti.ne[1] != nrows || ti.ne[2] != 1 || ti.ne[3] != 1)
            throw std::runtime_error("Invalid LFM3 tensor shape: " + ti.name);
        const size_t stride = ggml_row_bytes(ti.type, ti.ne[0]);
        if (stride > std::numeric_limits<size_t>::max() / nrows || ti.nbytes != stride * nrows)
            throw std::runtime_error("Invalid LFM3 tensor size: " + ti.name);
    }

    float* upload_rope(const TensorInfo& ti) {
        check_tensor(ti, cfg.head_dim / 2);
        if (ti.type != GGML_F32) throw std::runtime_error("Expected F32 LFM3 RoPE factors: " + ti.name);
        for (int i = 0; i < cfg.head_dim / 2; ++i) {
            float factor;
            std::memcpy(&factor, ti.host_ptr + static_cast<size_t>(i) * sizeof(float), sizeof(factor));
            if (!(factor > 0.0f)) throw std::runtime_error("Invalid LFM3 RoPE factor: " + ti.name);
        }
        return dev->upload_f32(ti);
    }

    static float tensor_scale(const GGUFFile& gguf, const std::string& weight_name) {
        const TensorInfo* ti = gguf.find(weight_name.substr(0, weight_name.size() - 7) + ".scale");
        if (!ti) return 1.0f;
        check_tensor(*ti, 1);
        if (ti->type != GGML_F32) {
            throw std::runtime_error("Invalid LFM3 ModelOpt scale tensor: " + ti->name);
        }
        float scale = 0.0f;
        std::memcpy(&scale, ti->host_ptr, sizeof(scale));
        if (!std::isfinite(scale)) throw std::runtime_error("Non-finite LFM3 ModelOpt scale: " + ti->name);
        return scale;
    }

    void submit_embedding(const int32_t* tokens, int M, bool inline_tokens) {
        bool has_picture = false;
        if (vision_)
            for (int i = 0; i < M && !has_picture; ++i) has_picture = tokens[i] >= cfg.vocab_size;
        if (!has_picture) {
            submit_token_embedding(tokens, M, inline_tokens);
            return;
        }
        // Wave-16P: look picture positions up as token 0, then overwrite them device-to-device from the slab
        // (in-order queue: after the lookup, before layer 0). One copy per contiguous run of one picture's rows.
        std::vector<int32_t> ids(tokens, tokens + M);
        for (int32_t& t : ids)
            if (t >= cfg.vocab_size) t = 0;
        submit_token_embedding(ids.data(), M, inline_tokens);
        const size_t E = static_cast<size_t>(cfg.n_embd);
        for (int i = 0; i < M;) {
            const Pic* pic = tokens[i] >= cfg.vocab_size ? find_picture(tokens[i]) : nullptr;
            if (!pic) {
                if (tokens[i] >= cfg.vocab_size) throw std::out_of_range("LFM3 unknown picture id");
                ++i;
                continue;
            }
            const int row0 = tokens[i] - pic->first_id;
            int run = 1;
            while (i + run < M && tokens[i + run] == tokens[i] + run && row0 + run < pic->count) ++run;
            dev->q.memcpy(d_x + size_t(i) * E, picture_slab_ + pic->offset + size_t(row0) * E,
                          size_t(run) * E * sizeof(float));
            i += run;
        }
    }

    void submit_token_embedding(const int32_t* tokens, int M, bool inline_tokens) { submit_token_embedding_into(tokens, M, inline_tokens, d_x); }
    // Target rows (dst = d_x) and DSpark draft rows share this lookup. d_tokens is used only without inline_tokens.
    void submit_token_embedding_into(const int32_t* tokens, int M, bool inline_tokens, float* dst) {
#ifndef B70_XE_LPG
        if (tok_embd.type == GGML_Q8_0_P) {
            const auto* w = static_cast<const uint8_t*>(tok_embd.ptr);
            if (inline_tokens) {
                lfm3::q8p_moe::InlineIds8 few{};
                std::copy_n(tokens, M, few.ids);
                lfm3::q8p_moe::launch_embed_lookup_q8p(dev->q, w, nullptr, dst, M, cfg.vocab_size, cfg.n_embd, few);
                return;
            }
            dev->q.memcpy(d_tokens, tokens, sizeof(int32_t) * static_cast<size_t>(M));
            dev->q.wait_and_throw();   // as below
            lfm3::q8p_moe::launch_embed_lookup_q8p(dev->q, w, d_tokens, dst, M, cfg.vocab_size, cfg.n_embd);
            return;
        }
#endif
        if (inline_tokens) {
            InlineTokens8 captured{};
            std::copy_n(tokens, M, captured.ids);
            launch_embed_lookup(dev->q, tok_embd.type, tok_embd.ptr, nullptr, dst, M, cfg.n_embd, 1.0f, captured);
            return;
        }
        dev->q.memcpy(d_tokens, tokens, sizeof(int32_t) * static_cast<size_t>(M));
        // The caller may immediately reuse its pageable input, including after a no-logits chunk.
        dev->q.wait_and_throw();
        launch_embed_lookup(dev->q, tok_embd.type, tok_embd.ptr, d_tokens, dst, M, cfg.n_embd, 1.0f);
    }

    // verify_flags: bit 0 for verify rows, bit 1 (outer_verify) if verify mode was on before forward_rows.
    void run_layers(const int32_t* tokens, int M, bool inline_tokens, int verify_flags) {
        const bool verifying = (verify_flags & 1) != 0;
        [[maybe_unused]] const bool outer_verify = (verify_flags & 2) != 0;
        ProfScope prof(dev->q, prof_);   // B70_PROF=1; otherwise every prof.span() tests one null pointer
        prof.span("embed");
        submit_embedding(tokens, M, inline_tokens);
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(cfg.head_dim));
        static const bool scale_fold = lfm3_scale_fold_env_enabled();
#ifndef B70_XE_LPG
        // Not verify_mode_on(): forward_rows turns that on for every step of one row to select the serial GEMMs.
        const bool attn_hd64_fast = attn_hd64_fast_allowed(outer_verify) && !verifying;
#endif

#ifdef B70_LFM3_HAS_DSPARK
        size_t tap = 0;   // next entry of target_layers(), which ascends
#endif
        for (int l = 0; l < cfg.n_layers; ++l) {
            Layer& lw = layers[l];
            prof.span(lw.is_conv ? "shortconv" : "attention");   // with its norm and residual
            launch_rmsnorm(dev->q, d_x, lw.attn_norm, d_norm, M, cfg.n_embd, cfg.rms_eps);
            if (lw.is_conv) {
                launch_gemm(dev->q, lw.wconv_in.type, lw.wconv_in.ptr, d_norm, d_bcx, 3 * cfg.n_embd, cfg.n_embd, M);
                lfm3_detail::launch_scale(dev->q, d_bcx, elems(M, 3 * cfg.n_embd), lw.sconv_in);
                lfm3_detail::launch_shortconv(dev->q, d_bcx, lw.conv_w, lw.conv_state, d_y, M, cfg.n_embd, l_cache,
                                              verifying ? lw.verify_window : nullptr);
                launch_gemm(dev->q, lw.wconv_out.type, lw.wconv_out.ptr, d_y, d_op, cfg.n_embd, cfg.n_embd, M);
                if (!scale_fold)
                    lfm3_detail::launch_scale(dev->q, d_op, elems(M, cfg.n_embd), lw.sconv_out);
            } else {
                launch_gemm(dev->q, lw.wq.type, lw.wq.ptr, d_norm, d_q, cfg.n_embd, cfg.n_embd, M);
                launch_gemm(dev->q, lw.wk.type, lw.wk.ptr, d_norm, d_k, kv_dim, cfg.n_embd, M);
                launch_gemm(dev->q, lw.wv.type, lw.wv.ptr, d_norm, d_v, kv_dim, cfg.n_embd, M);
                lfm3_detail::launch_scale(dev->q, d_q, elems(M, cfg.n_embd), lw.sq);
                lfm3_detail::launch_scale(dev->q, d_k, elems(M, kv_dim), lw.sk);
                lfm3_detail::launch_scale(dev->q, d_v, elems(M, kv_dim), lw.sv);
                launch_head_rmsnorm(dev->q, d_q, lw.q_norm, M, cfg.n_heads, cfg.head_dim, cfg.rms_eps);
                launch_head_rmsnorm(dev->q, d_k, lw.k_norm, M, kv_heads, cfg.head_dim, cfg.rms_eps);
                // lfm2 / lfm2moe SWA layers keep the global RoPE base (llama.cpp lfm2 get_rope_params).
                const float theta = (is_lfm3 && lw.is_swa) ? cfg.rope_theta_swa : cfg.rope_theta;
                // Issue #214 / Wave-22P: one fused Q+K launch reusing each (row, pair) angle across heads;
                // 0-ULP vs the split launches. B70_LFM3_ROPE_REUSE=0 restores the two launches.
                static const bool rope_reuse = lfm3_rope_reuse_env_enabled();
                if (rope_reuse) {
                    launch_lfm3_rope_qk(dev->q, d_q, d_k, M, cfg.n_heads, kv_heads, cfg.head_dim, cur_pos,
                                        theta, lw.rope_freqs);
                } else {
                    lfm3_detail::launch_rope(dev->q, d_q, M, cfg.n_heads, cfg.head_dim, cur_pos,
                                             theta, lw.rope_freqs);
                    lfm3_detail::launch_rope(dev->q, d_k, M, kv_heads, cfg.head_dim, cur_pos,
                                             theta, lw.rope_freqs);
                }
                const int swa = lw.is_swa ? cfg.swa_window : 0;
                if (!q8_kv) {
                    if (lw.kv_ring && M >= 32)
                        launch_lfm3_swa_ring512_prefill_f16(dev->q, d_k, d_v, lw.k_f16, lw.v_f16,
                            swa_stage_k_f16_, swa_stage_v_f16_, M, cur_pos, swa, kv_heads, cfg.head_dim);
                    else if (lw.kv_ring)
                        launch_lfm3_swa_ring512_kv_write_f16(dev->q, d_k, d_v, lw.k_f16, lw.v_f16,
                                                             M, cur_pos, kv_heads, cfg.head_dim);
                    else
                        launch_kv_write_f16(dev->q, d_k, d_v, lw.k_f16, lw.v_f16, M, cur_pos, kv_heads, cfg.head_dim);
                } else {
                    if (lw.kv_ring && M >= 32)
                        launch_lfm3_swa_ring512_prefill_q8(dev->q, d_k, d_v, lw.k_q8, lw.k_sc, lw.v_q8, lw.v_sc,
                            swa_stage_k_q8_, swa_stage_k_sc_, swa_stage_v_q8_, swa_stage_v_sc_,
                            M, cur_pos, swa, kv_heads, cfg.head_dim);
                    else if (lw.kv_ring)
                        launch_lfm3_swa_ring512_kv_write_q8(dev->q, d_k, d_v, lw.k_q8, lw.k_sc, lw.v_q8, lw.v_sc,
                                                            M, cur_pos, kv_heads, cfg.head_dim);
                    else
                        launch_kv_write_q8(dev->q, d_k, d_v, lw.k_q8, lw.k_sc, lw.v_q8, lw.v_sc,
                                           M, cur_pos, kv_heads, cfg.head_dim);
                }
                // GQA dispatch (including split-K) depends on both M and position. Verify each row
                // with serial decode geometry; all new KV rows are already written on this in-order queue.
                const int rows = verifying ? 1 : M;
                for (int m = 0; m < M; m += rows) {
                    const float* q = d_q + elems(m, cfg.n_embd);
                    float* out = d_attn + elems(m, cfg.n_embd);
                    if (lw.kv_ring) {
                        const int logical_pos = cur_pos + m;
                        const bool original_optimized = rows >= 32;
                        if (original_optimized) {
                            // Preserve the original XMX arithmetic. launch_lfm3_swa_ring512_prefill_{f16,q8}
                            // already wrote the ring and staged [first..logical_pos + rows) into swa_stage_*.
                            const int staged_pos = logical_pos >= swa ? swa - 1 : logical_pos;
                            if (!q8_kv) {
                                launch_gqa_attn_impl<false>(dev->q, q, swa_stage_k_f16_, swa_stage_v_f16_,
                                    nullptr, nullptr, nullptr, nullptr, out, rows, staged_pos,
                                    cfg.n_heads, kv_heads, cfg.head_dim, attn_scale, swa, nullptr, 0, &gqa_splitk_ws,
                                    kernel_plan::ops_dispatch_plan<false>());
                            } else {
                                launch_gqa_attn_impl<true>(dev->q, q, nullptr, nullptr,
                                    swa_stage_k_q8_, swa_stage_k_sc_, swa_stage_v_q8_, swa_stage_v_sc_,
                                    out, rows, staged_pos, cfg.n_heads, kv_heads, cfg.head_dim, attn_scale, swa, nullptr, 0, &gqa_splitk_ws,
                                    kernel_plan::ops_dispatch_plan<true>());
                            }
                        } else if (!q8_kv) {
                            if (cfg.head_dim != 128 || !launch_lfm3_swa_ring512_gqa_splitk_128<false>(
                                    dev->q, gqa_splitk_ws, q, lw.k_f16, lw.v_f16, nullptr, nullptr, nullptr, nullptr,
                                    out, rows, logical_pos, cfg.n_heads, kv_heads, attn_scale, swa))
                                launch_lfm3_swa_ring512_gqa_attn<false>(dev->q, q, lw.k_f16, lw.v_f16,
                                    nullptr, nullptr, nullptr, nullptr, out, rows, logical_pos,
                                    cfg.n_heads, kv_heads, cfg.head_dim, attn_scale, swa);
                        } else {
                            if (cfg.head_dim != 128 || !launch_lfm3_swa_ring512_gqa_splitk_128<true>(
                                    dev->q, gqa_splitk_ws, q, nullptr, nullptr, lw.k_q8, lw.k_sc, lw.v_q8, lw.v_sc,
                                    out, rows, logical_pos, cfg.n_heads, kv_heads, attn_scale, swa))
                                launch_lfm3_swa_ring512_gqa_attn<true>(dev->q, q, nullptr, nullptr,
                                    lw.k_q8, lw.k_sc, lw.v_q8, lw.v_sc, out, rows, logical_pos,
                                    cfg.n_heads, kv_heads, cfg.head_dim, attn_scale, swa);
                        }
#ifndef B70_XE_LPG
                    // d_bcx is free here: only the convolution layers use it, each for itself, and the queue is in order.
                    } else if (q8_kv ? lfm3::attn_hd64::try_launch_attn_hd64<true>(
                                           dev->q, q, nullptr, nullptr, lw.k_q8, lw.k_sc, lw.v_q8, lw.v_sc, out, rows,
                                           cur_pos + m, cfg.n_heads, kv_heads, cfg.head_dim, attn_scale, swa, attn_hd64_fast,
                                           attn_hd64_env_, d_bcx, elems(MAX_PREFILL_CHUNK, 3 * cfg.n_embd))
                                     : lfm3::attn_hd64::try_launch_attn_hd64<false>(
                                           dev->q, q, lw.k_f16, lw.v_f16, nullptr, nullptr, nullptr, nullptr, out, rows,
                                           cur_pos + m, cfg.n_heads, kv_heads, cfg.head_dim, attn_scale, swa, attn_hd64_fast,
                                           attn_hd64_env_, d_bcx, elems(MAX_PREFILL_CHUNK, 3 * cfg.n_embd))) {
                        // launched
#endif
                    } else if (!q8_kv) {
                        launch_gqa_attn_impl<false>(dev->q, q, lw.k_f16, lw.v_f16, nullptr, nullptr, nullptr, nullptr,
                                                   out, rows, cur_pos + m, cfg.n_heads, kv_heads, cfg.head_dim,
                                                   attn_scale, swa, nullptr, 0, &gqa_splitk_ws,
                                                   kernel_plan::ops_dispatch_plan<false>());
                    } else {
                        launch_gqa_attn_impl<true>(dev->q, q, nullptr, nullptr, lw.k_q8, lw.k_sc, lw.v_q8, lw.v_sc,
                                                  out, rows, cur_pos + m, cfg.n_heads, kv_heads, cfg.head_dim,
                                                  attn_scale, swa, nullptr, 0, &gqa_splitk_ws,
                                                  kernel_plan::ops_dispatch_plan<true>());
                    }
                }
                if (lw.w_head_gate.ptr) {
                    launch_gemm(dev->q, lw.w_head_gate.type, lw.w_head_gate.ptr, d_norm, d_head_gate,
                                cfg.n_heads, cfg.n_embd, M);
                    if (scale_fold) {
                        launch_lfm3_attention_gate_fold(dev->q, d_attn, d_head_gate, M, cfg.n_heads,
                                                       cfg.head_dim, lw.s_head_gate);
                    } else {
                        lfm3_detail::launch_scale(dev->q, d_head_gate, elems(M, cfg.n_heads), lw.s_head_gate);
                        lfm3_detail::launch_attention_gate(dev->q, d_attn, d_head_gate, M, cfg.n_heads, cfg.head_dim);
                    }
                }
                launch_gemm(dev->q, lw.wo.type, lw.wo.ptr, d_attn, d_op, cfg.n_embd, cfg.n_embd, M);
                if (!scale_fold)
                    lfm3_detail::launch_scale(dev->q, d_op, elems(M, cfg.n_embd), lw.swo);
            }
            if (scale_fold) {
                launch_lfm3_post_norm_residual_fold(dev->q, d_op, lw.is_conv ? lw.sconv_out : lw.swo,
                                                    lw.post_attn_norm, d_x, M, cfg.n_embd, cfg.rms_eps);
            } else {
                lfm3_detail::launch_post_norm_residual(dev->q, d_op, 1.0f, lw.post_attn_norm,
                                                       d_x, M, cfg.n_embd, cfg.rms_eps);
            }

            prof.span(lw.is_moe ? "moe_router" : "dense_ffn");
            launch_rmsnorm(dev->q, d_x, lw.ffn_norm, d_norm, M, cfg.n_embd, cfg.rms_eps);
#ifndef B70_XE_LPG
            if (lw.is_moe) {
                launch_gemm(dev->q, lw.w_router.type, lw.w_router.ptr, d_norm, d_router_logits,
                            n_experts, cfg.n_embd, M);
                lfm3_detail::launch_scale(dev->q, d_router_logits, elems(M, n_experts), lw.s_router);
                lfm3_detail::launch_lfm2moe_route(dev->q, d_router_logits, lw.exp_probs_b, d_exp_ids, d_exp_wts,
                                                  M, n_experts, top_k, gating_softmax, expert_w_scale);
                prof.span("moe_ffn");
                if (lw.w_gate_exps.type == GGML_Q8_0_P) {
                    // Verify rows keep the arithmetic of serial decode in every mode.
                    if (!lfm3::q8p_moe::try_launch_moe_q8p(
                            dev->q, static_cast<const uint8_t*>(lw.w_gate_exps.ptr),
                            static_cast<const uint8_t*>(lw.w_up_exps.ptr), static_cast<const uint8_t*>(lw.w_down_exps.ptr),
                            d_norm, d_exp_ids, d_exp_wts, d_moe_act, d_op, M, top_k, ff_exp, cfg.n_embd, n_experts,
                            /*exact_only=*/!q8p_moe_dpas() || verifying || verify_mode_on(),
                            q8p_moe_scratch_, q8p_moe_scratch_bytes_))
                        throw std::runtime_error("LFM2 planar Q8_0 experts: the kernels rejected layer " + std::to_string(l));
                } else {
                    launch_moe_ffn(dev->q, lw.w_gate_exps.type, lw.w_down_exps.type, false,
                                   lw.w_gate_exps.ptr, lw.w_up_exps.ptr, lw.w_down_exps.ptr,
                                   d_norm, d_exp_ids, d_exp_wts, d_moe_act, d_op,
                                   M, top_k, ff_exp, cfg.n_embd, false, 0, n_experts, n_experts,
                                   b70::detail::lfm3_raw_moe_exact_fp32(
                                       quality_mode_ == QualityMode::Lossless, verifying, verify_mode_on()),
                                   false, kernel_plan::gemv_runtime_plan());
                }
                prof.span("moe_residual");
                lfm3_detail::launch_post_norm_residual(dev->q, d_op, 1.0f, lw.post_ffn_norm,
                                                       d_x, M, cfg.n_embd, cfg.rms_eps);
            } else
#endif
            {
#ifndef B70_XE_LPG
                if (q8p_gate_up_fused_ &&
                    can_launch_q8p_gate_up_r2(M, lw.wgate.type, lw.wgate.ptr, lw.wup.type, lw.wup.ptr,
                                             d_norm, d_gate, d_up, cfg.n_ff, cfg.n_embd)) {
                    launch_gemv_q8p_gate_up_r2(dev->q, static_cast<const uint8_t*>(lw.wgate.ptr),
                                               static_cast<const uint8_t*>(lw.wup.ptr), d_norm, d_gate, d_up,
                                               cfg.n_ff, cfg.n_embd, M);
                } else
#endif
                {
                    launch_gemm(dev->q, lw.wgate.type, lw.wgate.ptr, d_norm, d_gate, cfg.n_ff, cfg.n_embd, M);
                    launch_gemm(dev->q, lw.wup.type, lw.wup.ptr, d_norm, d_up, cfg.n_ff, cfg.n_embd, M);
                }
                lfm3_detail::launch_scaled_swiglu(dev->q, d_gate, d_up, d_act, M, cfg.n_ff, lw.sgate, lw.sup);
                launch_gemm(dev->q, lw.wdown.type, lw.wdown.ptr, d_act, d_op, cfg.n_embd, cfg.n_ff, M);
                lfm3_detail::launch_post_norm_residual(dev->q, d_op, lw.sdown, lw.post_ffn_norm,
                                                       d_x, M, cfg.n_embd, cfg.rms_eps);
            }
#ifdef B70_LFM3_HAS_DSPARK
            if (dspark_ && tap < dspark_->target_layers().size() && l == dspark_->target_layers()[tap]) {
                prof.span("dspark_tap");
                dspark_->capture_tap(dev->q, int(tap++), d_x, M);
            }
#endif
        }
    }

#ifndef B70_XE_LPG
    template <class Tmp>
    void repack_q8p_moe_and_embedding() {
        namespace qp = lfm3::q8p_moe;
        const size_t lim = dev->vram_limit();
        const int E = cfg.n_embd;
        if (q8p_moe_env_ && leading_dense < cfg.n_layers && qp::q8p_moe_launchable(top_k, ff_exp, E, n_experts)) {
            Tmp tmp{*dev};   // one expert
            auto bank = [&](DevWeight& w, int N, int K) {
                return qp::repack_q8_0_expert_bank_inplace(dev->q, dev->ctx, w.ptr, w.type, n_experts, N, K, tmp.ptr, tmp.cap, lim,
                                                           dev->total_vram_bytes);
            };
            for (Layer& lw : layers) {   // never w_router
                if (!lw.is_moe || lw.w_gate_exps.type != GGML_Q8_0 || lw.w_up_exps.type != GGML_Q8_0 || lw.w_down_exps.type != GGML_Q8_0)
                    continue;
                if (!bank(lw.w_gate_exps, ff_exp, E)) break;   // no room for tmp: this layer and the next ones stay Q8_0
                if (!bank(lw.w_up_exps, ff_exp, E) || !bank(lw.w_down_exps, E, ff_exp))
                    throw std::runtime_error("LFM2 expert repack stopped inside a layer");   // no kernel reads a mix
                repacked_experts_ += 3 * n_experts;
            }
        }
        if (q8p_emb_env_ && tok_embd.ptr && lm_head.ptr == tok_embd.ptr && tok_embd.type == GGML_Q8_0) {
            Tmp tmp{*dev};   // the size of the embedding, until the end of this block
            tied_emb_q8p_ = qp::repack_q8_0_tied_embed_inplace(dev->q, dev->ctx, tok_embd.ptr, tok_embd.type, cfg.vocab_size, E, tmp.ptr,
                                                               tmp.cap, lim, dev->total_vram_bytes);
            lm_head.type = tok_embd.type;   // the same bytes
            lm_head.nbytes = tok_embd.nbytes;
        }
    }
#endif

    void repack_planar_weights() {
#ifdef B70_XE_LPG
        // Issue #417: the Xe-LPG launch_gemm reads raw Q8_0 / Q6_K only; GGML_Q8_0_P / GGML_Q6_K_P would be rejected.
        return;
#else
        struct TmpRepackGuard {
            DeviceContext& ctx_dev;
            uint8_t* ptr = nullptr;
            size_t cap = 0;
            ~TmpRepackGuard() {
                if (ptr) {
                    try { ctx_dev.q.wait(); } catch (...) {}
                    try { sycl::free(ptr, ctx_dev.ctx); } catch (...) {}
                    ptr = nullptr;
                    cap = 0;
                }
            }
        };

        auto for_each_layer_weight = [&](auto&& fn) {
            for (auto& lw : layers) {
                fn(lw.wgate);
                fn(lw.wup);
                fn(lw.wdown);
                if (lw.is_conv) {
                    fn(lw.wconv_in);
                    fn(lw.wconv_out);
                } else {
                    fn(lw.wq);
                    fn(lw.wk);
                    fn(lw.wv);
                    fn(lw.wo);
                    fn(lw.w_head_gate);   // null on lfm2 / lfm2moe; both repack passes skip null weights
                }
            }
        };

        // Wave-LFM1: Q8_0 expert banks and, opt-in, the tied token embedding -> GGML_Q8_0_P, in place, one matrix at a time.
        repack_q8p_moe_and_embedding<TmpRepackGuard>();

        // Load-time lossless Q8_0 -> GGML_Q8_0_P (2D only; a tied tok_embd / lm_head only above).
        if (env_flag("B70_Q8_PLANAR", true)) {
            TmpRepackGuard tmp{*dev};
            const size_t lim = dev->vram_limit();
            auto rp = [&](DevWeight& w) {
                if (!w.ptr || w.type != GGML_Q8_0 || w.n_experts != 1 || w.N <= 0 || w.K <= 0 || (w.K % 64) != 0) return;
                if (w.nbytes > tmp.cap && !vram_alloc_fits(lim, dev->total_vram_bytes, w.nbytes)) return;
                repack_q8_0_dev_weight(*dev, w, tmp.ptr, tmp.cap);
            };
            for_each_layer_weight(rp);
            if (lm_head.ptr != tok_embd.ptr) rp(lm_head);
        }

        // Load-time lossless K-quant planar repacking for 2D LFM3 weights and untied lm_head.
        if (env_flag("B70_KQUANT_PLANAR", true)) {
            const bool allow_q6k = env_flag("B70_Q6K_PLANAR", true);
            const bool allow_q5k = env_flag("B70_Q5K_PLANAR", false);
            const bool allow_q4k = env_flag("B70_Q4K_PLANAR", false);
            const bool allow_lm  = env_flag("B70_LM_HEAD_PLANAR", true);
            TmpRepackGuard tmp{*dev};
            auto rpk = [&](DevWeight& w, bool q6k_ok) {
                repack_kquant_dev_weight(*dev, w, tmp.ptr, tmp.cap, q6k_ok, allow_q5k, allow_q4k);
            };
            for_each_layer_weight([&](DevWeight& w) { rpk(w, allow_q6k); });
            if (allow_lm && lm_head.ptr != tok_embd.ptr) {
                // Keep Q6_K raw on 2K large-vocab heads when Q6KSmallMEsimdKernel applies unless B70_Q6K_PLANAR is set.
                const bool fast_q6k_lm = (std::getenv("B70_Q6K_PLANAR") == nullptr) &&
                    (lm_head.type == GGML_Q6_K) && (lm_head.K == 2048) &&
                    (lm_head.N >= 16384 || lm_head.N == 320) && env_flag("B70_GGUF_FAST_ESIMD", true);
                rpk(lm_head, allow_q6k && !fast_q6k_lm);
            }
        }
#endif
    }

#ifdef B70_XE_LPG
    // Issue #417: every matrix Lfm3Graph hands to launch_gemm (and the token embedding, which is also the tied
    // lm_head) must be a type the Xe-LPG SIMD16 launch_gemm fallback implements. Checked over the GGUF's tensor
    // table before the device is opened, so an NVFP4 / Q4_1 / Q5_1 / IQ1-IQ3 release fails at once.
    // Wave-22Y: the Xe-LPG launch_gemm switch also runs Q2_K, Q3_K, IQ4_NL, IQ4_XS and MXFP4.
    static void xe_lpg_check_weight_types(const GGUFFile& gguf) {
        auto lpg_gemm_type = [](uint32_t t) {
            switch (t) {
                case GGML_F32: case GGML_F16: case GGML_BF16: case GGML_Q8_0: case GGML_Q4_0: case GGML_Q5_0:
                case GGML_Q2_K: case GGML_Q3_K: case GGML_Q4_K: case GGML_Q5_K: case GGML_Q6_K:
                case GGML_IQ4_NL: case GGML_IQ4_XS: case GGML_MXFP4:
                    return true;
                default:
                    return false;
            }
        };
        static constexpr const char* kSuffixes[] = {
            "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight", "shortconv.in_proj.weight",
            "shortconv.out_proj.weight", "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
            "attn_gate.weight",
        };
        auto check = [&](const TensorInfo& ti) {
            if (!lpg_gemm_type(ti.type))
                throw std::invalid_argument(
                    "Xe-LPG lfm2 supports F32, F16, BF16, Q8_0, Q4_0, Q5_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ4_NL, "
                    "IQ4_XS and MXFP4 weights only; " +
                    ti.name + " is " + std::string(ggml_type_name(ti.type)) + " (" + std::to_string(ti.type) +
                    "). Use a Q8_0, Q6_K, Q5_K, Q4_K, Q4_0 or F16/BF16 GGUF of this model");
        };
        check(gguf.require("token_embd.weight"));
        if (const auto* out = gguf.find("output.weight")) check(*out);
        for (int l = 0; l < gguf.cfg.n_layers; ++l) {
            const std::string pre = "blk." + std::to_string(l) + ".";
            for (const char* suf : kSuffixes)
                if (const auto* ti = gguf.find(pre + suf)) check(*ti);
        }
    }
#endif

    ModelConfig cfg;
    int max_ctx = 0;
    bool q8_kv = false;
    bool is_lfm3 = false;
    bool has_swa_pattern_ = false;
#ifdef B70_XE_LPG
    const bool q8p_gate_up_fused_ = false;   // Issue #417: the fused gate/up kernel is ESIMD
#else
    const bool q8p_gate_up_fused_ =
        env_flag("B70_LFM_Q8P_GATE_UP_FUSED", true) && env_flag("B70_ESIMD_DECODE", true);
#endif
    // Wave-LFM1 (lfm3_q8p_moe.hpp), read once at the load. 0 keeps the raw Q8_0 bytes and their kernels.
    // The global switches win: B70_Q8_PLANAR=0 stops both repacks, B70_MOE_XMX=0 or B70_XMX_PREFILL=0 only the DPAS experts.
#ifdef B70_XE_LPG
    const bool q8p_moe_env_ = false, q8p_moe_dpas_env_ = false, q8p_emb_env_ = false;   // ESIMD
    const bool lossless_xmx3p_env_ = false;
#else
    const bool q8p_moe_env_ = env_flag("B70_LFM3_Q8P_MOE", true) && env_flag("B70_Q8_PLANAR", true);
    // Default on: balanced and speed run prefill chunks of M >= 8 through DPAS, which rounds the activations to 16 bits. Never in
    // lossless (q8p_moe_dpas()), nor for verify rows. B70_LFM3_Q8P_MOE_DPAS=0 gives the exact planar kernels in every mode,
    // B70_LFM3_Q8P_MOE=0 the raw Q8_0 ones.
    const bool q8p_moe_dpas_env_ =
        env_flag("B70_LFM3_Q8P_MOE_DPAS", true) && env_flag("B70_MOE_XMX", true) && env_flag("B70_XMX_PREFILL", true);
    // Default off: the planar kernels change the last bits of a tied lm_head's logits.
    const bool q8p_emb_env_ = env_flag("B70_LFM3_Q8P_EMB", false) && env_flag("B70_Q8_PLANAR", true);
    // Default off (Issue #794 Option A): Lossless stays strictly on canonical SerialFp32 GEMV unless explicitly opted in.
    const bool lossless_xmx3p_env_ = env_flag("B70_LFM3_LOSSLESS_XMX3P", false);
#endif
    int repacked_experts_ = 0;   // matrices: 3 per expert and layer
    bool tied_emb_q8p_ = false;
    uint8_t* q8p_moe_scratch_ = nullptr;
    size_t q8p_moe_scratch_bytes_ = 0;
#if !defined(B70_XE_LPG)
    uint8_t* xmx3p_scratch_ = nullptr;   // ensure_xmx3p_scratch()
    size_t xmx3p_scratch_bytes_ = 0;
    bool xmx3p_alloc_failed_ = false;
#endif
    int q8p_banner_state_ = -1;   // dpas of the last banner
    bool q8p_moe_dpas() const noexcept {
        return repacked_experts_ > 0 && q8p_moe_dpas_env_ && quality_mode_ != QualityMode::Lossless &&
               lfm3::q8p_moe::q8p_moe_dpas_shape(ff_exp, cfg.n_embd);
    }
    // What runs, not what was asked for. The engine sets the mode after the constructor, hence not at its end.
    void print_q8p_banner() {
        const int dpas = q8p_moe_dpas();
        if (dpas == q8p_banner_state_) return;
        q8p_banner_state_ = dpas;
        std::fprintf(stderr, "[LFM3] q8p_moe=%s dpas=%s q8p_emb=%s repacked_experts=%d tied_emb_q8p=%d scratch=%zu\n",
                     repacked_experts_ > 0 ? "on" : "off", dpas ? "on" : "off", tied_emb_q8p_ ? "on" : "off", repacked_experts_,
                     int(tied_emb_q8p_), q8p_moe_scratch_bytes_);
    }

    // Wave-LFM2 (lfm3_attn_hd64.hpp), read once in the constructor.
#ifndef B70_XE_LPG
    lfm3::attn_hd64::Hd64EnvConfig attn_hd64_env_{};
#endif
    // Whether head_dim 64 attention may leave the exact kernel; run_layers and hc_key() share it. Not in Lossless or under
    // the verify mode of a caller. Not with prompt lookup or DSpark either: their verify rows are exact, so serial steps have to be too.
    bool attn_hd64_fast_allowed(bool outer_verify) const noexcept {
#ifndef B70_XE_LPG
        return cfg.head_dim == lfm3::attn_hd64::kHd && attn_hd64_env_.enabled && quality_mode_ != QualityMode::Lossless &&
               !outer_verify && lookup_draft_k_ == 0 && dspark_k_ == 0;
#else
        (void)outer_verify;
        return false;
#endif
    }
    void print_attn_hd64_banner() const {
#ifndef B70_XE_LPG
        if (cfg.head_dim != lfm3::attn_hd64::kHd) return;
        const auto& e = attn_hd64_env_;
        const std::string splits = !e.global_splitk ? "1" : e.split_override ? std::to_string(e.split_override) : "auto";
        std::fprintf(stderr, "[LFM3] attn_hd64=%s fa2=%s splitk=%s splits=%s (fa2 and splitk: balanced only)\n",
                     e.enabled ? "on" : "off", e.enabled && e.fa2_enabled && e.global_fa_xmx ? "on" : "off",
                     e.enabled && e.global_splitk ? "on" : "off", splits.c_str());
#endif
    }

    // B70_PROF=1: GPU time by section, printed to stderr after every request (as in muse_glimmer_graph.hpp). Diagnostics
    // only: the queue keeps its events and every section adds two barriers.
    ProfAccum prof_prefill_{"lfm3_prefill"}, prof_decode_{"lfm3_decode"};
    ProfAccum* prof_ = nullptr;   // of the running step
    void prof_report() {
        for (ProfAccum* a : {&prof_prefill_, &prof_decode_}) {
            if (!a->on) continue;
            a->report(stderr);
            a->reset_all();
        }
    }
    struct ProfStep {   // one prompt chunk or one decode step
        Lfm3Graph& g;
        ProfAccum* acc = nullptr;
        int tokens = 0;
        double t0 = 0.0;
        ProfStep(Lfm3Graph& graph, ProfAccum& a, int n) : g(graph), tokens(n) {
            if (!a.on || g.prof_) return;
            acc = g.prof_ = &a;
            t0 = now_s();
        }
        ~ProfStep() {
            if (!acc) return;
            g.prof_ = nullptr;
            try {
                g.dev->q.wait();
                acc->collect((now_s() - t0) * 1e3, tokens);
            } catch (...) {
                acc->pending.clear();
            }
        }
        ProfStep(const ProfStep&) = delete;
        ProfStep& operator=(const ProfStep&) = delete;
    };
    // Consecutive sections of a step: the time between two barriers, for most LFM3 kernels do not call prof_emit.
    struct ProfScope {
        sycl::queue& q;
        ProfAccum* const acc;
        std::optional<sycl::event> first;
        const char* label = nullptr;
        ProfScope(sycl::queue& queue, ProfAccum* a) : q(queue), acc(a) {}
        void span(const char* name) {
            if (!acc) return;
            end();
            label = name;
            first = q.ext_oneapi_submit_barrier();
        }
        void end() {
            if (!acc || !first) return;
            acc->add_sync_pair(label, *first, q.ext_oneapi_submit_barrier(), 0.0, /*count_in_busy=*/true);
            first.reset();
        }
        ~ProfScope() {
            try { end(); } catch (...) {}
        }
        ProfScope(const ProfScope&) = delete;
        ProfScope& operator=(const ProfScope&) = delete;
    };

    QualityMode quality_mode_ = QualityMode::Lossless;
    int l_cache = 7;                 // shortconv.l_cache: 7 (lfm3) or 3 (lfm2 / lfm2moe)
    int d_conv() const noexcept { return l_cache - 1; }
    // lfm2moe routed FFN (leading_dense == n_layers on lfm3 / lfm2: every layer dense).
    int leading_dense = 0;
    int n_experts = 0;
    int top_k = 0;
    int ff_exp = 0;
    bool gating_softmax = false;
    float expert_w_scale = 1.0f;
    int kv_heads = 0;
    int kv_dim = 0;
    int cur_pos = 0;
    RuntimePromptLookup lookup_;
    int lookup_draft_k_ = 0;
    std::vector<int32_t> lookup_hist_;
    int dspark_k_ = 0;   // DSpark draft depth; 0 without a drafter
    bool in_prefill_ = false;
    const bool inline_logits_embedding = [] {
        const char* env = std::getenv("B70_LFM3_INLINE_LOGITS_EMBED");
        return env && env[0] == '1' && env[1] == '\0';
    }();
    std::unique_ptr<DeviceContext> dev;
#if defined(B70_HAS_L0_BCS_INTEROP)
    // Declared after dev so pages and VA are destroyed with the queue still alive.
    std::unique_ptr<VmmKvPool> vmm_kv;
    size_t vmm_row_bytes = 0;
    int vmm_slots = 0;
    int vmm_committed_pos = 0;
    bool vmm_healthy_ = true;
#endif
#ifdef B70_LFM3_HAS_DSPARK
    // Declared after dev: the drafter frees its buffers through the live DeviceContext.
    std::unique_ptr<Lfm3DsparkDrafter> dspark_;
    float dspark_pmin_ = 0.0f;
    bool dspark_stats_on_ = false;
    bool dspark_state_dirty_ = false;
    std::vector<int32_t> dspark_drafts_;
    std::vector<float> dspark_confs_;
    struct DsparkRequest {
        uint64_t steps = 0, drafted = 0, accepted = 0, early_stops = 0;
        double conf_sum = 0.0;
    } dspark_req_;
#endif
    DevWeight tok_embd, lm_head;
    float lm_head_scale = 1.0f;
    float* output_norm = nullptr;
    std::vector<Layer> layers;
    sycl::half *swa_stage_k_f16_ = nullptr, *swa_stage_v_f16_ = nullptr;
    int8_t *swa_stage_k_q8_ = nullptr, *swa_stage_v_q8_ = nullptr;
    sycl::half *swa_stage_k_sc_ = nullptr, *swa_stage_v_sc_ = nullptr;
    size_t conv_layers_ = 0;
    float *conv_states_ = nullptr, *verify_windows_ = nullptr;

    int32_t* d_tokens = nullptr;
    int32_t* d_argmax = nullptr;
    float *d_x = nullptr, *d_norm = nullptr, *d_op = nullptr, *d_bcx = nullptr, *d_y = nullptr;
    float *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_attn = nullptr, *d_head_gate = nullptr;
    b70::GqaSplitKWorkspace gqa_splitk_ws;
    float *d_gate = nullptr, *d_up = nullptr, *d_act = nullptr, *d_logits = nullptr;
    float *d_router_logits = nullptr, *d_exp_wts = nullptr, *d_moe_act = nullptr;
    int32_t* d_exp_ids = nullptr;

    // ---- Wave-16P picture state (empty and unallocated without --vision) ----
    static constexpr int32_t kPictureId0 = int32_t(1) << 30;
    static constexpr int64_t kPictureKeySpan = int64_t(1) << 29;
    struct Pic {
        size_t offset = 0;   // floats into picture_slab_
        int32_t first_id = 0;
        int count = 0, w = 0, h = 0;
        std::array<uint8_t, 32> raw_content{}, projector_id{};
        uint64_t used = 0;
    };
    std::unique_ptr<lfm3_vision::Encoder> vision_;   // device buffers belong to dev
    std::string vision_path_;
    float* picture_slab_ = nullptr;
    size_t picture_slab_count_ = 0;
    std::unordered_map<uint32_t, Pic> pics_;
    std::map<int32_t, uint32_t> picture_index_;   // first_id -> key
    int32_t next_picture_id_ = kPictureId0;
    uint64_t picture_clock_ = 0;
    bool seq_had_picture_ = false;

    // ---- Issue #817: snapshot before the think tail of the generation prompt (lfm3_host_cache_policy.hpp) ----
    lfm3_hc::ThinkTailTokens think_tail_tokens_{};
    size_t last_cut_len_ = 0;   // the cut of the current request, protected from its own later saves; 0: none

    const Pic* find_picture(int32_t id) const noexcept {
        if (id < kPictureId0 || picture_index_.empty()) return nullptr;
        auto it = picture_index_.upper_bound(id);
        if (it == picture_index_.begin()) return nullptr;
        --it;
        const auto p = pics_.find(it->second);
        if (p == pics_.end() || id - p->second.first_id >= p->second.count) return nullptr;
        // A mode change can select a different ViT projection. add_picture refreshes the same IDs.
        const Pic& pic = p->second;
        return vision_ && pic.projector_id == vision_->projector_identity() ? &pic : nullptr;
    }

    // First fit in the slab; evict least-recently registered pictures (their ids become invalid) until it fits.
    size_t place_picture(size_t count) {
        for (;;) {
            std::vector<std::pair<size_t, size_t>> spans;   // [offset, end)
            spans.reserve(pics_.size());
            for (const auto& [k, p] : pics_) spans.emplace_back(p.offset, p.offset + elems(p.count, cfg.n_embd));
            std::sort(spans.begin(), spans.end());
            size_t cursor = 0;
            for (const auto& [b, e] : spans) {
                if (b >= cursor && b - cursor >= count) return cursor;
                cursor = std::max(cursor, e);
            }
            if (picture_slab_count_ >= cursor && picture_slab_count_ - cursor >= count) return cursor;
            if (pics_.empty()) throw std::invalid_argument("picture rows exceed B70_LFM_VISION_DEV_MB");
            auto victim = pics_.begin();
            for (auto it = pics_.begin(); it != pics_.end(); ++it)
                if (it->second.used < victim->second.used) victim = it;
            picture_index_.erase(victim->second.first_id);
            pics_.erase(victim);
        }
    }
};

} // namespace b70
