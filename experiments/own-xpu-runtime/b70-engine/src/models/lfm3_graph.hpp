#pragma once
// models/lfm3_graph.hpp — Native LFM3 hybrid short-convolution / GQA graph.
// ModelOpt NVFP4 FFN scales are applied after dequantization; activation input_scale tensors are not used.

#include "model_graph.hpp"
#include "../../../shared/device.hpp"
#include "../../../shared/xe2_gemv.hpp"
#include "../../../shared/xe2_ops.hpp"
#include "dense_graph.hpp" // hc_glue: shared host prefix cache drivers
#if defined(B70_HAS_L0_BCS_INTEROP)
#include "../../../shared/xe2_vmm_kv.hpp"
#endif

#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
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

struct ShortconvKernel {
    const float *bcx, *conv_w;
    float* conv_state;
    float* out;
    int M, E;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const { return kernel_properties(); }
    void operator()(sycl::nd_item<1> it) const {
        const size_t e = it.get_global_id(0);
        const size_t width = static_cast<size_t>(E);
        if (e >= width) return;
        float history[6];
        #pragma unroll
        for (int j = 0; j < 6; ++j) history[j] = conv_state[e * 6 + j];
        for (int m = 0; m < M; ++m) {
            const size_t row = static_cast<size_t>(m) * 3 * width + e;
            const float bx = bcx[row] * bcx[row + 2 * width];
            float sum = 0.0f;
            #pragma unroll
            for (int j = 0; j < 6; ++j) sum += history[j] * conv_w[e * 7 + j];
            sum += bx * conv_w[e * 7 + 6];
            out[static_cast<size_t>(m) * width + e] = bcx[row + width] * sum;
            #pragma unroll
            for (int j = 0; j < 5; ++j) history[j] = history[j + 1];
            history[5] = bx;
        }
        #pragma unroll
        for (int j = 0; j < 6; ++j) conv_state[e * 6 + j] = history[j];
    }
};

inline void launch_shortconv(
    sycl::queue& q, const float* bcx, const float* conv_w, float* conv_state,
    float* out, int M, int E
) {
    require_in_order(q);
    constexpr int WG = 128;
    const size_t count = static_cast<size_t>(E);
    const size_t glob = ((count + WG - 1) / WG) * WG;
    prof_emit(q.parallel_for(sycl::nd_range<1>(glob, WG),
                             ShortconvKernel{bcx, conv_w, conv_state, out, M, E}));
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

} // namespace lfm3_detail

class Lfm3Graph final : public ModelGraph {
public:
    bool supports_sampling() const override { return true; }   // Wave-10B: single-sequence logits path
    static constexpr int MAX_PREFILL_CHUNK = 256;

    struct Layer {
        bool is_conv = false;
        bool is_swa = false;
        float* attn_norm = nullptr;
        float* ffn_norm = nullptr;
        float* post_attn_norm = nullptr;
        float* post_ffn_norm = nullptr;
        float* q_norm = nullptr;
        float* k_norm = nullptr;
        float* conv_w = nullptr;
        float* rope_freqs = nullptr;
        float* conv_state = nullptr;
        DevWeight wq, wk, wv, wo, w_head_gate;
        DevWeight wconv_in, wconv_out;
        DevWeight wgate, wup, wdown;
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
        if (cfg.arch != "lfm3") throw std::invalid_argument("Lfm3Graph requires lfm3 architecture");
        validate_geometry(gguf);
        max_ctx = std::min(ctx_limit > 0 ? ctx_limit : 8192, cfg.max_ctx_train);
        // Shared GQA iterates int positions in strides of 16, including its final increment.
        if (max_ctx > std::numeric_limits<int>::max() - 15)
            throw std::runtime_error("LFM3 context exceeds attention index range");
        auto gpus = enumerate_intel_gpus();
        if (card < 0 || card >= static_cast<int>(gpus.size())) {
            throw std::runtime_error("Invalid LFM3 GPU card index " + std::to_string(card));
        }
        dev = std::make_unique<DeviceContext>(gpus[card], card);
        lfm3_detail::require_in_order(dev->q);

        // DeviceContext owns the static buffers. The optional VMM pool owns its KV pages.
        // Reserve its registry before the first USM allocation, including for constructor unwinding.
        dev->allocs.reserve(gguf.tensors.size() + 4 * static_cast<size_t>(cfg.n_layers) + 20);
        std::vector<uint8_t> stage(16u * 1024u * 1024u);
        auto matrix = [&](const std::string& name, int cols, int rows, bool embedding = false) {
            const auto& ti = gguf.require(name);
            check_tensor(ti, cols, rows);
            switch (ti.type) {
                case GGML_Q8_0: case GGML_Q4_0: case GGML_Q4_K: case GGML_Q5_K: case GGML_Q6_K:
                case GGML_IQ4_NL: case GGML_IQ4_XS: case GGML_F16: case GGML_BF16: case GGML_F32:
                    break;
                case GGML_NVFP4: case GGML_Q5_0: case GGML_IQ1_M: case GGML_IQ2_XXS: case GGML_IQ2_XS:
                case GGML_IQ2_S: case GGML_IQ3_XXS: case GGML_IQ3_S:
                    if (!embedding) break;
                    [[fallthrough]];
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

        const int E = cfg.n_embd, FF = cfg.n_ff;
        tok_embd = matrix("token_embd.weight", E, cfg.vocab_size, true);
        output_norm = floats("output_norm.weight", E);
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
        const size_t kv_elems = static_cast<size_t>(max_ctx) * kv_dim;
        const size_t kv_sc_elems = static_cast<size_t>(max_ctx) * (kv_dim / 32);
        for (int l = 0; l < cfg.n_layers; ++l) {
            Layer& lw = layers[l];
            const std::string pre = "blk." + std::to_string(l) + ".";
            lw.is_conv = cfg.layer_kv_heads[l] == 0;
            lw.is_swa = cfg.layer_is_swa[l];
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

            lw.wgate = matrix(pre + "ffn_gate.weight", E, FF);
            lw.wup = matrix(pre + "ffn_up.weight", E, FF);
            lw.wdown = matrix(pre + "ffn_down.weight", FF, E);
            lw.sgate = tensor_scale(gguf, pre + "ffn_gate.weight");
            lw.sup = tensor_scale(gguf, pre + "ffn_up.weight");
            lw.sdown = tensor_scale(gguf, pre + "ffn_down.weight");

            if (lw.is_conv) {
                lw.wconv_in = matrix(pre + "shortconv.in_proj.weight", E, 3 * E);
                lw.wconv_out = matrix(pre + "shortconv.out_proj.weight", E, E);
                lw.conv_w = floats(pre + "shortconv.conv.weight", 7, E);
                lw.sconv_in = tensor_scale(gguf, pre + "shortconv.in_proj.weight");
                lw.sconv_out = tensor_scale(gguf, pre + "shortconv.out_proj.weight");
                lw.conv_state = dev->alloc_dev<float>(static_cast<size_t>(6) * cfg.n_embd);
            } else {
                lw.wq = matrix(pre + "attn_q.weight", E, E);
                lw.wk = matrix(pre + "attn_k.weight", E, kv_dim);
                lw.wv = matrix(pre + "attn_v.weight", E, kv_dim);
                lw.wo = matrix(pre + "attn_output.weight", E, E);
                lw.w_head_gate = matrix(pre + "attn_gate.weight", E, cfg.n_heads);
                lw.q_norm = floats(pre + "attn_q_norm.weight", cfg.head_dim);
                lw.k_norm = floats(pre + "attn_k_norm.weight", cfg.head_dim);
                if (!lw.is_swa) {
                    const auto* local = gguf.find(pre + "rope_freqs.weight");
                    lw.rope_freqs = local ? upload_rope(*local) : shared_rope;
                    if (!lw.rope_freqs) throw std::runtime_error("Missing LFM3 full-attention rope_freqs.weight");
                }
                lw.sq = tensor_scale(gguf, pre + "attn_q.weight");
                lw.sk = tensor_scale(gguf, pre + "attn_k.weight");
                lw.sv = tensor_scale(gguf, pre + "attn_v.weight");
                lw.swo = tensor_scale(gguf, pre + "attn_output.weight");
                lw.s_head_gate = tensor_scale(gguf, pre + "attn_gate.weight");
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

        repack_planar_weights();

        d_tokens = dev->alloc_dev<int32_t>(MAX_PREFILL_CHUNK);
        d_argmax = dev->alloc_dev<int32_t>(1);
        d_x = dev->alloc_dev<float>(elems(MAX_PREFILL_CHUNK, cfg.n_embd));
        d_norm = dev->alloc_dev<float>(elems(MAX_PREFILL_CHUNK, cfg.n_embd));
        d_op = dev->alloc_dev<float>(elems(MAX_PREFILL_CHUNK, cfg.n_embd));
        d_bcx = dev->alloc_dev<float>(elems(MAX_PREFILL_CHUNK, 3 * cfg.n_embd));
        d_y = dev->alloc_dev<float>(elems(MAX_PREFILL_CHUNK, cfg.n_embd));
        d_q = dev->alloc_dev<float>(elems(MAX_PREFILL_CHUNK, cfg.n_embd));
        d_k = dev->alloc_dev<float>(elems(MAX_PREFILL_CHUNK, kv_dim));
        d_v = dev->alloc_dev<float>(elems(MAX_PREFILL_CHUNK, kv_dim));
        d_attn = dev->alloc_dev<float>(elems(MAX_PREFILL_CHUNK, cfg.n_embd));
        d_head_gate = dev->alloc_dev<float>(elems(MAX_PREFILL_CHUNK, cfg.n_heads));
        d_gate = dev->alloc_dev<float>(elems(MAX_PREFILL_CHUNK, cfg.n_ff));
        d_up = dev->alloc_dev<float>(elems(MAX_PREFILL_CHUNK, cfg.n_ff));
        d_act = dev->alloc_dev<float>(elems(MAX_PREFILL_CHUNK, cfg.n_ff));
        d_logits = dev->alloc_dev<float>(cfg.vocab_size);
        reset();
    }

    void reset() override {
        cur_pos = 0;
        hc.on_reset();
        for (const Layer& lw : layers) {
            if (lw.conv_state) dev->q.memset(lw.conv_state, 0, sizeof(float) * 6 * cfg.n_embd);
        }
#if defined(B70_HAS_L0_BCS_INTEROP)
        // Experimental: the pool retains a copy of dev->q. Both convolution
        // clears above and all accesses to these mappings are ordered on it.
        static const bool batch_vmm_reset = [] {
            const char* flag = std::getenv("B70_LFM3_BATCH_VMM_RESET");
            return flag && flag[0] == '1' && flag[1] == '\0';
        }();
        if (vmm_kv && batch_vmm_reset) {
            vmm_committed_pos = 0;  // also invalidate the prefix if unmapping throws
            vmm_kv->release_all_slots();
            return;
        }
#endif
        dev->q.wait_and_throw();
#if defined(B70_HAS_L0_BCS_INTEROP)
        if (vmm_kv) {
            vmm_committed_pos = 0;
            for (int s = 0; s < vmm_slots; ++s) vmm_kv->release_slot(s);
        }
#endif
    }

    int current_pos() const override { return cur_pos; }

    // ---- Wave-10A host prefix cache: every attention layer's K/V rows [0..pos) (full-attention AND SWA layers;
    // both index the linear max_ctx buffer, so the whole prefix is the exact state; FP16 or Q8_0, VMM rows bounce
    // through d_up), then every short-conv layer's 6 x n_embd conv_state window (it IS the recurrent state).
    hc_glue::GraphHostCache hc;
    void set_serve_mode(bool serve) override { hc.serve_mode = serve; hc.init("LFM3", 1); }
    bool supports_host_prefill() const override { return hc.active(1); }
    PrefillCacheStats last_prefill_stats() const override { return hc.last; }
    int32_t prefill_tokens(const int32_t* tokens, size_t n, int max_chunk) override {
        return hc_glue::prefill(*this, tokens, n, max_chunk, MAX_PREFILL_CHUNK);
    }
    void finish_request() override {
        if (hc.active(1)) (void)hc_glue::save_snapshot(*this, /*next_tok=*/-1);
    }
    int hc_wide_slots() const noexcept { return 1; }
    int hc_max_ctx() const noexcept { return max_ctx; }
    HostCacheKey hc_key() const noexcept { return hc_glue::make_key(q8_kv); }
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
        const size_t conv_bytes = static_cast<size_t>(6) * static_cast<size_t>(cfg.n_embd) * sizeof(float);
        for (Layer& lw : layers) {
            if (lw.is_conv) {
                emit(lw.conv_state, conv_bytes, false);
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
        cur_pos = 0;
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

    int32_t forward_chunk(const int32_t* tokens, int M, bool compute_logits) override {
        if (M <= 0 || M > MAX_PREFILL_CHUNK) throw std::invalid_argument("Invalid LFM3 chunk size");
        if (M > max_ctx - cur_pos) throw std::out_of_range("LFM3 context limit exceeded");
        validate_token_ids(tokens, M, cfg.vocab_size);
        ensure_vmm_kv(cur_pos + M);
        const bool inline_tokens = inline_logits_embedding && compute_logits && M <= 8;
        run_layers(tokens, M, inline_tokens);
        if (!inline_tokens) cur_pos += M;
        if (!inline_tokens) hc.on_tokens(1, tokens, M);
        if (!compute_logits) return -1;

        const float* last_x = d_x + static_cast<size_t>(M - 1) * cfg.n_embd;
        launch_rmsnorm(dev->q, last_x, output_norm, d_norm, 1, cfg.n_embd, cfg.rms_eps);
        launch_gemm(dev->q, lm_head.type, lm_head.ptr, d_norm, d_logits, cfg.vocab_size, cfg.n_embd, 1);
        lfm3_detail::launch_scale(dev->q, d_logits, static_cast<size_t>(cfg.vocab_size), lm_head_scale);
        int32_t next = 0;
        if (sampling_active()) {
            next = sample_last_row_1rank(dev->q, d_logits, cfg.vocab_size, inline_tokens ? cur_pos + M : cur_pos);
        } else {
            launch_argmax(dev->q, d_logits, cfg.vocab_size, d_argmax);
            dev->q.memcpy(&next, d_argmax, sizeof(next));
            dev->q.wait_and_throw();
        }
        if (inline_tokens) {
            cur_pos += M;
            hc.on_tokens(1, tokens, M);
        }
        return next;
    }

private:
    static size_t elems(int m, int n) { return static_cast<size_t>(m) * static_cast<size_t>(n); }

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
        const auto attn_layers = std::count_if(cfg.layer_kv_heads.begin(), cfg.layer_kv_heads.end(),
                                               [](int heads) { return heads > 0; });
        if (attn_layers > std::numeric_limits<int>::max() / 2)
            throw std::length_error("LFM3 VMM KV slot count overflow");
        vmm_slots = 2 * static_cast<int>(attn_layers);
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
                                                 limit, dev->total_mem() - limit);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[LFM3] VMM KV reservation failed (%s); using static KV\n", e.what());
            return;
        }
        int slot = 0;
        for (size_t l = 0; l < layers.size(); ++l) {
            if (cfg.layer_kv_heads[l] == 0) continue;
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
        if (!vmm_kv || end_pos <= vmm_committed_pos) return;
        const size_t needed = static_cast<size_t>(end_pos) * vmm_row_bytes;
        // Experiment: each attention layer overwrites its new K and V rows on
        // the in-order queue before any causal attention read. Keep the pool's
        // normal synchronous clear unless explicitly testing this LFM3 path.
        const char* skip_clear = std::getenv("B70_LFM3_SKIP_NEW_KV_CLEAR");
        const bool zero_new = !(skip_clear && skip_clear[0] == '1' && skip_clear[1] == '\0');
        size_t common_end = static_cast<size_t>(max_ctx);
        for (int s = 0; s < vmm_slots; ++s) {
            const size_t mapped = vmm_kv->ensure_committed(s, needed, zero_new);
            common_end = std::min(common_end, mapped / vmm_row_bytes);
        }
        vmm_committed_pos = static_cast<int>(common_end);
#else
        (void)end_pos;
#endif
    }

    void validate_geometry(const GGUFFile& gguf) {
        // The shared launchers round 32-bit batch extents up to a work group.
        constexpr int max_batch_dim = (std::numeric_limits<int>::max() - 255) / MAX_PREFILL_CHUNK;
        if (cfg.n_embd <= 0 || cfg.n_embd > max_batch_dim / 3 || cfg.n_ff <= 0 || cfg.n_ff > max_batch_dim ||
            cfg.n_layers <= 0 || cfg.n_heads <= 0 || cfg.head_dim != 128 ||
            static_cast<int64_t>(cfg.n_heads) * cfg.head_dim != cfg.n_embd || cfg.rope_dim != cfg.head_dim ||
            cfg.max_ctx_train <= 0 || cfg.swa_window <= 0 || cfg.vocab_size <= 0 ||
            cfg.vocab_size > std::numeric_limits<int>::max() - 255 ||
            !(std::isfinite(cfg.rms_eps) && cfg.rms_eps > 0.0f) ||
            !(std::isfinite(cfg.rope_theta) && cfg.rope_theta > 0.0f) ||
            !(std::isfinite(cfg.rope_theta_swa) && cfg.rope_theta_swa > 0.0f))
            throw std::runtime_error("Unsupported LFM3 geometry");
        auto integer = [&](const char* key, int expected, bool required = true) {
            const auto it = gguf.meta_i.find(std::string("lfm3.") + key);
            if ((it == gguf.meta_i.end() && required) || (it != gguf.meta_i.end() && it->second != expected))
                throw std::runtime_error(std::string("Invalid LFM3 metadata: ") + key);
        };
        integer("shortconv.l_cache", 7);
        integer("block_count", cfg.n_layers);
        integer("embedding_length", cfg.n_embd);
        integer("feed_forward_length", cfg.n_ff);
        integer("attention.head_count", cfg.n_heads);
        integer("context_length", cfg.max_ctx_train);
        integer("attention.sliding_window", cfg.swa_window);
        integer("attention.key_length", cfg.head_dim, false);
        integer("attention.value_length", cfg.head_dim, false);
        integer("rope.dimension_count", cfg.head_dim, false);
        integer("attention.causal", 1, false);
        auto layer_array = [&](const char* key) -> const std::vector<int64_t>& {
            const auto it = gguf.meta_ia.find(std::string("lfm3.") + key);
            if (it == gguf.meta_ia.end() || it->second.size() != static_cast<size_t>(cfg.n_layers))
                throw std::runtime_error(std::string("Invalid LFM3 per-layer metadata: ") + key);
            return it->second;
        };
        const auto& heads = layer_array("attention.head_count_kv");
        const auto& pattern = layer_array("attention.sliding_window_pattern");
        bool any_swa = false;
        for (size_t l = 0; l < heads.size(); ++l) {
            if (heads[l] < 0 || heads[l] > cfg.n_heads ||
                (heads[l] && (cfg.n_heads % heads[l] != 0 || (kv_heads && heads[l] != kv_heads))))
                throw std::runtime_error("Invalid or nonuniform LFM3 KV-head count");
            if ((pattern[l] != 0 && pattern[l] != 1) || (pattern[l] && !heads[l]))
                throw std::runtime_error("Invalid LFM3 sliding-window pattern");
            if (heads[l]) kv_heads = static_cast<int>(heads[l]);
            any_swa |= pattern[l] != 0;
        }
        if (!any_swa) throw std::runtime_error("LFM3 requires sliding-window attention");
        kv_dim = kv_heads * cfg.head_dim;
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
        if (inline_tokens) {
            InlineTokens8 captured{};
            std::copy_n(tokens, M, captured.ids);
            launch_embed_lookup(dev->q, tok_embd.type, tok_embd.ptr, nullptr, d_x, M, cfg.n_embd, 1.0f, captured);
            return;
        }
        dev->q.memcpy(d_tokens, tokens, sizeof(int32_t) * static_cast<size_t>(M));
        // The caller may immediately reuse its pageable input, including after a no-logits chunk.
        dev->q.wait_and_throw();
        launch_embed_lookup(dev->q, tok_embd.type, tok_embd.ptr, d_tokens, d_x, M, cfg.n_embd, 1.0f);
    }

    void run_layers(const int32_t* tokens, int M, bool inline_tokens) {
        submit_embedding(tokens, M, inline_tokens);
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(cfg.head_dim));

        for (int l = 0; l < cfg.n_layers; ++l) {
            Layer& lw = layers[l];
            launch_rmsnorm(dev->q, d_x, lw.attn_norm, d_norm, M, cfg.n_embd, cfg.rms_eps);
            if (lw.is_conv) {
                launch_gemm(dev->q, lw.wconv_in.type, lw.wconv_in.ptr, d_norm, d_bcx, 3 * cfg.n_embd, cfg.n_embd, M);
                lfm3_detail::launch_scale(dev->q, d_bcx, elems(M, 3 * cfg.n_embd), lw.sconv_in);
                lfm3_detail::launch_shortconv(dev->q, d_bcx, lw.conv_w, lw.conv_state, d_y, M, cfg.n_embd);
                launch_gemm(dev->q, lw.wconv_out.type, lw.wconv_out.ptr, d_y, d_op, cfg.n_embd, cfg.n_embd, M);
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
                const float theta = lw.is_swa ? cfg.rope_theta_swa : cfg.rope_theta;
                lfm3_detail::launch_rope(dev->q, d_q, M, cfg.n_heads, cfg.head_dim, cur_pos,
                                         theta, lw.rope_freqs);
                lfm3_detail::launch_rope(dev->q, d_k, M, kv_heads, cfg.head_dim, cur_pos,
                                         theta, lw.rope_freqs);
                const int swa = lw.is_swa ? cfg.swa_window : 0;
                if (!q8_kv) {
                    launch_kv_write_f16(dev->q, d_k, d_v, lw.k_f16, lw.v_f16, M, cur_pos, kv_heads, cfg.head_dim);
                    launch_gqa_attn_impl<false>(dev->q, d_q, lw.k_f16, lw.v_f16, nullptr, nullptr, nullptr, nullptr,
                                                d_attn, M, cur_pos, cfg.n_heads, kv_heads, cfg.head_dim, attn_scale, swa);
                } else {
                    launch_kv_write_q8(dev->q, d_k, d_v, lw.k_q8, lw.k_sc, lw.v_q8, lw.v_sc,
                                       M, cur_pos, kv_heads, cfg.head_dim);
                    launch_gqa_attn_impl<true>(dev->q, d_q, nullptr, nullptr, lw.k_q8, lw.k_sc, lw.v_q8, lw.v_sc,
                                               d_attn, M, cur_pos, cfg.n_heads, kv_heads, cfg.head_dim, attn_scale, swa);
                }
                launch_gemm(dev->q, lw.w_head_gate.type, lw.w_head_gate.ptr, d_norm, d_head_gate,
                            cfg.n_heads, cfg.n_embd, M);
                lfm3_detail::launch_scale(dev->q, d_head_gate, elems(M, cfg.n_heads), lw.s_head_gate);
                lfm3_detail::launch_attention_gate(dev->q, d_attn, d_head_gate, M, cfg.n_heads, cfg.head_dim);
                launch_gemm(dev->q, lw.wo.type, lw.wo.ptr, d_attn, d_op, cfg.n_embd, cfg.n_embd, M);
                lfm3_detail::launch_scale(dev->q, d_op, elems(M, cfg.n_embd), lw.swo);
            }
            lfm3_detail::launch_post_norm_residual(dev->q, d_op, 1.0f, lw.post_attn_norm,
                                                   d_x, M, cfg.n_embd, cfg.rms_eps);

            launch_rmsnorm(dev->q, d_x, lw.ffn_norm, d_norm, M, cfg.n_embd, cfg.rms_eps);
            launch_gemm(dev->q, lw.wgate.type, lw.wgate.ptr, d_norm, d_gate, cfg.n_ff, cfg.n_embd, M);
            launch_gemm(dev->q, lw.wup.type, lw.wup.ptr, d_norm, d_up, cfg.n_ff, cfg.n_embd, M);
            lfm3_detail::launch_scaled_swiglu(dev->q, d_gate, d_up, d_act, M, cfg.n_ff, lw.sgate, lw.sup);
            launch_gemm(dev->q, lw.wdown.type, lw.wdown.ptr, d_act, d_op, cfg.n_embd, cfg.n_ff, M);
            lfm3_detail::launch_post_norm_residual(dev->q, d_op, lw.sdown, lw.post_ffn_norm,
                                                   d_x, M, cfg.n_embd, cfg.rms_eps);
        }
    }

    void repack_planar_weights() {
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
                    fn(lw.w_head_gate);
                }
            }
        };

        // Load-time lossless Q8_0 -> GGML_Q8_0_P (2D only; never repack tok_embd or tied lm_head).
        if (env_flag("B70_Q8_PLANAR", true)) {
            TmpRepackGuard tmp{*dev};
            const size_t lim = dev->vram_limit();
            auto rp = [&](DevWeight& w) {
                if (!w.ptr || w.type != GGML_Q8_0 || w.n_experts != 1 || w.N <= 0 || w.K <= 0 || (w.K % 64) != 0) return;
                if (w.nbytes > tmp.cap && lim > 0 && (w.nbytes > lim || dev->total_vram_bytes > lim - w.nbytes)) return;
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
    }

    ModelConfig cfg;
    int max_ctx = 0;
    bool q8_kv = false;
    int kv_heads = 0;
    int kv_dim = 0;
    int cur_pos = 0;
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
#endif
    DevWeight tok_embd, lm_head;
    float lm_head_scale = 1.0f;
    float* output_norm = nullptr;
    std::vector<Layer> layers;

    int32_t* d_tokens = nullptr;
    int32_t* d_argmax = nullptr;
    float *d_x = nullptr, *d_norm = nullptr, *d_op = nullptr, *d_bcx = nullptr, *d_y = nullptr;
    float *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_attn = nullptr, *d_head_gate = nullptr;
    float *d_gate = nullptr, *d_up = nullptr, *d_act = nullptr, *d_logits = nullptr;
};

} // namespace b70
