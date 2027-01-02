#pragma once
// models/gemma4_graph.hpp — Native Gemma 4 Dense (12B) AND MoE (26B-A4B: 128 experts, top-8 + parallel dense FFN)
// Backed by experiments/own-xpu-runtime/shared/:
//   - Mixed SWA (HD=256, W=1024) + Global (HD=512, K=V when attn_v absent, proportional RoPE)
//   - Unit-weight V-norm, attention scale=1.0, pre+post RMSNorms, GeGLU, layer_output_scale, logit softcap
//   - MoE branch (Gemma-4-26B-A4B): router RMSNorm * ffn_gate_inp.scale / sqrt(E) -> softmax -> top-8 renorm
//     -> per-expert ffn_down_exps.scale -> fused gate_up_exps GeGLU -> down_exps -> post_ffw_norm_2
//     merged with parallel dense FFN (post_ffw_norm_1) -> post_ffw_norm!
//   - Xe2 XMX DPAS exact-split prefill & Native Wide Batching (B <= 32 concurrent sequences)!
//   - Wave-13B: tensor parallel TP = 2 / 4 (one sequence): heads, dense FFN columns and experts split over the cards,
//     replicated router / norms / residual, ONE FP32 allreduce per attention half and ONE per FFN half (the MoE layer
//     packs [dense partial | MoE partial] into a single 2 * M * E collective, each branch summed before its own
//     post-norm). Direct GPU P2P (TPAllReduce::init_p2p, B70_TP_P2P / --p2p) with the host AVX-512F path as the
//     fallback; both sum in the same pairwise order, so P2P is 0-ULP against --p2p off. The sampler and the
//     gemma4-assistant MTP drafter's trunk stay on rank 0 (the drafter's two shared K/V layers run whole on rank 0).
//   - Wave-14A: TP > 1 vocab-shards the target lm_head (B70_GEMMA4_LM_SHARD, default 1): rank r scores rows
//     [r * v_local, (r + 1) * v_local) of the (tied) head with its own output_norm; greedy merges per-rank argmax
//     (lowest global id among equal maxima), sampling uses sampler::sample_rows_tp. The drafter's 262K lm_head is
//     sharded the same way (gemma4_mtp.hpp, B70_GEMMA4_MTP_LM_SHARD). Dense FFN gate + up are stacked into one
//     [2 * ff_local, n_embd] weight (B70_GEMMA4_FUSE_GU, default 1; only where the GEMM dispatch class of N and 2N
//     matches, so every row keeps its reduction order; =2 forces it, =0 keeps two weights).

#include "model_graph.hpp"
#include "device.hpp"
#include "tp_allreduce.hpp"
#include "gemv_plan_runtime.hpp"
#include "xe2_gemv.hpp"
#if defined(_WIN32) && defined(B70_XE_LPG) && !defined(B70_SHARED_HOST_ONLY)
#include "xe_lpg_gemma_dispatch.hpp"
#endif
#ifndef B70_XE_LPG
#include "xe2_q8p_dpas_m8.hpp"
#include "xe2_f32_smalln.hpp"
#include "xe2_gemma4_moe_esimd.hpp"
#include "xe2_wide_splitk_gqa.hpp"
#endif
#include "xe2_ops.hpp"
#include "gemma4_swa_rope_table.hpp"
#include "gemma4_swa_kv_ring.hpp"
#if defined(B70_HAS_L0_BCS_INTEROP)
#include "xe2_vmm_kv.hpp"
#endif
#ifndef B70_XE_LPG
#include "gemma4_mtp.hpp"
#endif
#include "gemma4_vision.hpp"
#include "gemma4_ple_ops.hpp"
#include "gemma4_shared_kv_ops.hpp"
#include "gemma4_softcap_argmax.hpp"
#include "gemma4_admission.hpp"
#include "gemma4_q5_1.hpp"
#include "dense_graph.hpp" // hc_glue: shared host prefix cache drivers

#include <algorithm>
#include <array>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <list>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace b70 {

// BEGIN Wave-15I PLE fusion kernels (tests/test_wave15i_ple_fuse_mrope_mtp.py compiles this block verbatim)
// Bit-exact fusion of a layer's PLE tail and the next layer's first launch:
//   launch_gemma4_ple_post_norm_add_scale(x, ple_out, post_norm, layer_output_scale)   (x = (x + rms(ple_out)*w) * s)
//   launch_rmsnorm(x, next_norm, x_norm, M, E, eps)                                     (attn_norm of layer l + 1)
// One 256-lane work-group per row. Phase 1 is Gemma4PlePostNormAddScaleKernel's body; phase 2 is launch_rmsnorm's
// body on the row phase 1 wrote: the same tid-strided accumulation, the same SLM tree, the same expressions (the
// engine builds with -fp-model=precise -ffp-contract=off; phase 1 also pins contraction off). Every lane of phase 2
// re-reads only the x elements it wrote itself in phase 1, so no barrier is needed between the phases beyond the
// reduction's own; phase 2 reduces into its own SLM array, so no lane can overwrite ssum[0] while another reads it.
template <bool HasScale>
struct Gemma4PleTailAttnNormKernel {
    static constexpr int WG = 256;
    static constexpr int SG = 16;
    const float *ple_out, *post_norm, *layer_output_scale, *next_norm;
    float *x, *x_norm;
    int E;
    float eps;
    sycl::local_accessor<float, 1> ssum, ssum2;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<SG>
        };
    }

    void operator()(sycl::nd_item<1> it) const {
        const int m = static_cast<int>(it.get_group(0));
        const int tid = static_cast<int>(it.get_local_id(0));
        const float* pm = ple_out + static_cast<size_t>(m) * E;
        float* xm = x + static_cast<size_t>(m) * E;
        float* om = x_norm + static_cast<size_t>(m) * E;
        // Phase 1: x = (x + rmsnorm(ple_out) * post_norm) [* layer_output_scale].
        float s = 0.0f;
        for (int i = tid; i < E; i += WG) {
            const float v = pm[i];
            s += v * v;
        }
        ssum[tid] = s;
        it.barrier(sycl::access::fence_space::local_space);
        for (int st = WG / 2; st > 0; st >>= 1) {
            if (tid < st) ssum[tid] += ssum[tid + st];
            it.barrier(sycl::access::fence_space::local_space);
        }
        const float inv = sycl::rsqrt(ssum[0] / static_cast<float>(E) + eps);
        const float scale = HasScale ? layer_output_scale[0] : 1.0f;
        for (int i = tid; i < E; i += WG) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
            const float normed = pm[i] * inv * post_norm[i];
            const float sum = xm[i] + normed;
            xm[i] = HasScale ? sum * scale : sum;
        }
        // Phase 2: x_norm = rmsnorm(x) * next_norm (launch_rmsnorm with post_scale = 1).
        float s2 = 0.0f;
        for (int i = tid; i < E; i += WG) {
            const float v = xm[i];
            s2 += v * v;
        }
        ssum2[tid] = s2;
        it.barrier(sycl::access::fence_space::local_space);
        for (int st = WG / 2; st > 0; st >>= 1) {
            if (tid < st) ssum2[tid] += ssum2[tid + st];
            it.barrier(sycl::access::fence_space::local_space);
        }
        const float inv2 = sycl::rsqrt(ssum2[0] / static_cast<float>(E) + eps);
        for (int i = tid; i < E; i += WG) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
            om[i] = xm[i] * inv2 * next_norm[i];
        }
    }
};

// x = (x + rmsnorm(ple_out, post_norm)) [* *layer_output_scale]; x_norm = rmsnorm(x, next_norm). The PLE tail and
// launch_rmsnorm's eps are both cfg.rms_eps on the Gemma-4 trunk, so one eps serves both phases.
inline sycl::event launch_gemma4_ple_tail_attn_norm(
    sycl::queue& q, float* x, const float* ple_out, const float* post_norm, const float* layer_output_scale,
    const float* next_norm, float* x_norm, int M, int E, float eps
) {
    if (!q.is_in_order()) throw std::invalid_argument("Gemma-4 PLE needs an in-order queue");
    if (M <= 0 || E <= 0 || !next_norm || !x_norm) throw std::invalid_argument("Invalid Gemma-4 fused PLE tail");
    return q.submit([&](sycl::handler& h) {
        constexpr int wg = 256;
        sycl::local_accessor<float, 1> ssum(wg, h), ssum2(wg, h);
        const sycl::nd_range<1> range(static_cast<size_t>(M) * wg, wg);
        if (layer_output_scale) {
            h.parallel_for(range, Gemma4PleTailAttnNormKernel<true>{
                ple_out, post_norm, layer_output_scale, next_norm, x, x_norm, E, eps, ssum, ssum2});
        } else {
            h.parallel_for(range, Gemma4PleTailAttnNormKernel<false>{
                ple_out, post_norm, layer_output_scale, next_norm, x, x_norm, E, eps, ssum, ssum2});
        }
    });
}
// END Wave-15I PLE fusion kernels

#ifndef B70_XE_LPG
// BEGIN Wave-15J post fusion kernels (experiments/own-xpu-runtime/b70-engine/tests/test_wave15i_ple_fuse_mrope_mtp.py
// compiles this block verbatim)
// Bit-exact fusion of the Gemma-4 MoE layer tail (B70_GEMMA4_POST_FUSE):
//   launch_rmsnorm(moe_out, post_ffw_norm_2, moe_n)        moe_n = rms(moe_out) * w2
//   launch_add_inplace(dense_n, moe_n)                      v = dense_n + moe_n
//   launch_rmsnorm(v, post_ffw_norm, norm)                  norm = rms(v) * w
//   launch_add_inplace(x, norm)                             x = x + norm
//   launch_scale_by_dev_scalar(x, layer_output_scale)       x = x * s           (HasScale)
// One 256-lane work-group per row, three phases, each launch_rmsnorm's tid-strided accumulation and SLM tree with the
// same expressions (contraction pinned off as in the engine build). v is recomputed in phase 3 from the same inputs
// and inv2 instead of being stored, so dense_n is only read (the unfused path leaves v in dense_n, which no later
// launch reads). Phase 2 reduces into its own SLM array, so no lane overwrites ssum[0] while another still reads it.
template <bool HasScale>
struct Gemma4MoeMergePostNormAddKernel {
    static constexpr int WG = 256;
    static constexpr int SG = 16;
    const float *dense_n, *moe_out, *post_norm_2, *post_norm, *layer_output_scale;
    float* x;
    int E;
    float eps;
    sycl::local_accessor<float, 1> ssum, ssum2;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<SG>
        };
    }

    void operator()(sycl::nd_item<1> it) const {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
        const int m = static_cast<int>(it.get_group(0));
        const int tid = static_cast<int>(it.get_local_id(0));
        const size_t row = static_cast<size_t>(m) * E;
        const float* dm = dense_n + row;
        const float* mm = moe_out + row;
        float* xm = x + row;
        // Phase 1: inv2 of rmsnorm(moe_out, post_ffw_norm_2).
        float s = 0.0f;
        for (int i = tid; i < E; i += WG) {
            const float v = mm[i];
            s += v * v;
        }
        ssum[tid] = s;
        it.barrier(sycl::access::fence_space::local_space);
        for (int st = WG / 2; st > 0; st >>= 1) {
            if (tid < st) ssum[tid] += ssum[tid + st];
            it.barrier(sycl::access::fence_space::local_space);
        }
        const float inv2 = sycl::rsqrt(ssum[0] / static_cast<float>(E) + eps);
        // Phase 2: inv of rmsnorm(dense_n + moe_n, post_ffw_norm).
        float s2 = 0.0f;
        for (int i = tid; i < E; i += WG) {
            const float moe_n = mm[i] * inv2 * post_norm_2[i];
            const float v = dm[i] + moe_n;
            s2 += v * v;
        }
        ssum2[tid] = s2;
        it.barrier(sycl::access::fence_space::local_space);
        for (int st = WG / 2; st > 0; st >>= 1) {
            if (tid < st) ssum2[tid] += ssum2[tid + st];
            it.barrier(sycl::access::fence_space::local_space);
        }
        const float inv = sycl::rsqrt(ssum2[0] / static_cast<float>(E) + eps);
        // Phase 3: x = (x + v * inv * post_ffw_norm) [* layer_output_scale].
        const float scale = HasScale ? layer_output_scale[0] : 1.0f;
        for (int i = tid; i < E; i += WG) {
            const float moe_n = mm[i] * inv2 * post_norm_2[i];
            const float v = dm[i] + moe_n;
            const float normed = v * inv * post_norm[i];
            const float sum = xm[i] + normed;
            xm[i] = HasScale ? sum * scale : sum;
        }
    }
};

// x = (x + rmsnorm(dense_n + rmsnorm(moe_out, post_norm_2), post_norm)) [* *layer_output_scale]. Both norms use
// cfg.rms_eps on the Gemma-4 trunk.
inline sycl::event launch_gemma4_moe_merge_post_norm_add(
    sycl::queue& q, float* x, const float* dense_n, const float* moe_out, const float* post_norm_2,
    const float* post_norm, const float* layer_output_scale, int M, int E, float eps
) {
    if (!q.is_in_order()) throw std::invalid_argument("Gemma-4 post fusion needs an in-order queue");
    if (M <= 0 || E <= 0 || !post_norm_2 || !post_norm) throw std::invalid_argument("Invalid Gemma-4 fused MoE tail");
    return q.submit([&](sycl::handler& h) {
        constexpr int wg = 256;
        sycl::local_accessor<float, 1> ssum(wg, h), ssum2(wg, h);
        const sycl::nd_range<1> range(static_cast<size_t>(M) * wg, wg);
        if (layer_output_scale) {
            h.parallel_for(range, Gemma4MoeMergePostNormAddKernel<true>{
                dense_n, moe_out, post_norm_2, post_norm, layer_output_scale, x, E, eps, ssum, ssum2});
        } else {
            h.parallel_for(range, Gemma4MoeMergePostNormAddKernel<false>{
                dense_n, moe_out, post_norm_2, post_norm, layer_output_scale, x, E, eps, ssum, ssum2});
        }
    });
}
// END Wave-15J post fusion kernels
#endif

class Gemma4Graph final : public ModelGraph {
    // Q5_1 runs in project() and the MoE down-projection. Name the tensor here if a file uses it anywhere else.
    static void check_q5_1_weights(const GGUFFile& gguf) {
        auto check = [&](const std::string& name) {
            const TensorInfo* ti = gguf.find(name);
            if (ti && ti->type == GGML_Q5_1)
                throw std::runtime_error("Gemma4Graph: Q5_1 is supported for dense projections and ffn_down_exps, not for " + name);
        };
        check("token_embd.weight");
        check("per_layer_model_proj.weight");
        for (int l = 0; l < gguf.cfg.n_layers; ++l)
            for (const char* name : {"ffn_gate_exps", "ffn_up_exps", "ffn_gate_up_exps"})
                check("blk." + std::to_string(l) + "." + name + ".weight");
    }

#ifdef B70_XE_LPG
    // The Xe2 barrier-based profiler lives in gemma4_mtp.hpp. The SIMD kernels report their own events.
    struct Gemma4ProfSpan : ScopedProfSink {
        Gemma4ProfSpan(sycl::queue&, ProfAccum* acc, const char* label) : ScopedProfSink(acc, label) {}
    };

    static void check_xe_lpg_weight_type(const TensorInfo& ti) {
        // Raw types supported by launch_gemm, launch_embed_lookup and dequant_row (PLE table) on Xe-LPG.
        // Wave-22Y: Q2_K / Q3_K / IQ4_NL / IQ4_XS / MXFP4 joined the Xe-LPG launch_gemm SIMT switch.
        switch (ti.type) {
            case GGML_F32: case GGML_F16: case GGML_BF16:
            case GGML_Q8_0: case GGML_Q4_0: case GGML_Q5_0:
            case GGML_Q2_K: case GGML_Q3_K: case GGML_Q4_K: case GGML_Q5_K: case GGML_Q6_K:
            case GGML_IQ4_NL: case GGML_IQ4_XS: case GGML_MXFP4:
                return;
            default:
                throw std::invalid_argument("Unsupported Xe-LPG Gemma 4 weight " + ti.name + ": " +
                                            ggml_type_name(ti.type) + " (" + std::to_string(ti.type) + ")");
        }
    }

    // Check the original slot count and all projection metadata before opening a SYCL context.
    static const ModelConfig& checked_xe_lpg_config(const GGUFFile& gguf, const std::vector<int>& cards, int num_slots) {
        const auto& cfg = gguf.cfg;
        if (cfg.arch != "gemma4" || cfg.expert_count != 0 || cards.size() != 1 || num_slots != 1)
            throw std::invalid_argument("Xe-LPG supports only single-GPU dense Gemma 4 GGUFs "
                                        "(E4B/12B; MoE, TP>1, and --slots>1 require Xe2)");
        if (cfg.vocab_size <= 0) throw std::invalid_argument("Gemma4 requires a positive vocabulary size");
        if (cfg.n_layers <= 0 || cfg.shared_kv_layers < 0 || cfg.shared_kv_layers >= cfg.n_layers)
            throw std::runtime_error("Gemma4Graph: invalid n_layers/shared_kv_layers (" +
                                     std::to_string(cfg.n_layers) + "/" + std::to_string(cfg.shared_kv_layers) + ")");

        check_xe_lpg_weight_type(gguf.require("token_embd.weight"));
        if (const auto* out = gguf.find("output.weight")) check_xe_lpg_weight_type(*out);
        if (cfg.n_embd_per_layer > 0) {
            check_xe_lpg_weight_type(gguf.require("per_layer_token_embd.weight"));
            check_xe_lpg_weight_type(gguf.require("per_layer_model_proj.weight"));
        }
        for (int l = 0; l < cfg.n_layers; ++l) {
            const std::string pre = "blk." + std::to_string(l) + ".";
            for (const char* name : {"attn_q.weight", "attn_output.weight", "ffn_gate.weight",
                                     "ffn_up.weight", "ffn_down.weight"})
                check_xe_lpg_weight_type(gguf.require(pre + name));
            // The shared suffix reads an earlier layer's K/V and has no K/V weights of its own.
            if (cfg.n_layers - l > cfg.shared_kv_layers) {
                check_xe_lpg_weight_type(gguf.require(pre + "attn_k.weight"));
                if (const auto* v = gguf.find(pre + "attn_v.weight")) check_xe_lpg_weight_type(*v);
            }
            if (cfg.n_embd_per_layer > 0) {
                check_xe_lpg_weight_type(gguf.require(pre + "inp_gate.weight"));
                check_xe_lpg_weight_type(gguf.require(pre + "proj.weight"));
            }
        }
        return cfg;
    }
#endif

public:
    bool supports_sampling() const override { return true; }   // Wave-10B: single-sequence logits path
    static constexpr int MAX_WIDE_BATCH = 64;
    static constexpr int MAX_PREFILL_CHUNK = 256;
    static constexpr int MAX_BATCH = MAX_WIDE_BATCH;
    static constexpr int kMaxMtpDraft = 4;
#ifndef B70_XE_LPG
    static_assert(kMaxMtpDraft == Gemma4Mtp::MAX_DRAFT);
#endif

    struct Layer {
        bool is_swa = false;
        bool has_kv = true;
        int kv_source = 0;
        int head_dim = 256;
        int rope_dim = 256;
        int n_kv_heads = 8;      // this rank's K/V heads (all of them at TP = 1 and on a rank-0 whole layer)
        int n_heads = 0;         // this rank's query heads (cfg.n_heads at TP = 1)
        bool attn_skip = false;  // TP > 1: the layer's attention runs whole on rank 0; this rank adds a zero partial
        int n_ff = 0;            // this rank's dense FFN columns
        float rope_theta = 10000.0f;

        float* attn_norm = nullptr;
        float* post_attn_norm = nullptr;
        float* ffn_norm = nullptr;
        float* post_ffn_norm = nullptr;
        float* layer_output_scale = nullptr;

        DevWeight wq, wk, wv, wo;
        bool has_wv = true;
        float* q_norm = nullptr;
        float* k_norm = nullptr;

        // Dense (or parallel shared) FFN
        DevWeight wgate, wup, wdown;
        DevWeight wgu;                      // Wave-14A: stacked [gate; up] rows [2 * n_ff, n_embd] (fused_gu)
        bool fused_gu = false;              // wgate / wup stay empty then

        // Gemma 4 E4B/E2B Per-Layer Embeddings (PLE)
        DevWeight ple_inp_gate;             // blk.l.inp_gate.weight [E, E_ple]
        DevWeight ple_proj;                 // blk.l.proj.weight [E_ple, E]
        float* ple_post_norm = nullptr;     // blk.l.post_norm.weight [E]

        // Gemma 4 MoE (26B-A4B) parallel branch
        bool is_moe = false;
        float* router_scale = nullptr;      // blk.l.ffn_gate_inp.scale [E]
        DevWeight w_router;                 // blk.l.ffn_gate_inp.weight [E, n_exp]
        float* pre_ffw_norm_2 = nullptr;    // blk.l.pre_ffw_norm_2.weight [E]
        float* post_ffw_norm_1 = nullptr;   // blk.l.post_ffw_norm_1.weight [E]
        float* post_ffw_norm_2 = nullptr;   // blk.l.post_ffw_norm_2.weight [E]
        float* down_exp_scale = nullptr;    // blk.l.ffn_down_exps.scale [n_exp]
        bool fused_moe_gu = true;
        DevWeight w_gate_exps;              // blk.l.ffn_gate_up_exps.weight [E, 2*FF_exp, n_exp]
        DevWeight w_up_exps;                // optional separate
        DevWeight w_down_exps;              // blk.l.ffn_down_exps.weight [FF_exp, E, n_exp]

        // KV Cache: [wide_slots * slot_ctx, n_kv_heads, head_dim] (allocated only when has_kv == true)
        sycl::half* k_f16 = nullptr;
        sycl::half* v_f16 = nullptr;
        int8_t*     k_q8  = nullptr;
        sycl::half* k_sc  = nullptr;
        int8_t*     v_q8  = nullptr;
        sycl::half* v_sc  = nullptr;
    };

    ModelConfig cfg;
    int max_ctx = 8192;
    int wide_slots = 1;
    // Issue #242: circular SWA K/V ring, W + 256 rows per slot, on by default (B70_GEMMA4_SWA_KV_RING=0: linear K/V).
    b70::gemma4_ring::native::Config swa_ring_;
    // Where a serial call unwraps its live ring rows for the linear attention kernels: cap rows, one for all SWA layers (TP = 1).
    sycl::half* d_swa_lin_k16 = nullptr;
    sycl::half* d_swa_lin_v16 = nullptr;
    int8_t*     d_swa_lin_k8  = nullptr;
    int8_t*     d_swa_lin_v8  = nullptr;
    sycl::half* d_swa_lin_ksc = nullptr;
    sycl::half* d_swa_lin_vsc = nullptr;
    int slot_ctx = 8192;
    bool q8_kv = false;
    QualityMode quality_mode = QualityMode::Lossless;
#ifndef B70_XE_LPG
    const bool q8p_dpas_enabled = env_flag("B70_Q8P_DPAS_M8", true);
#endif
#ifdef B70_HAS_WIDE_SPLITK_GQA
    // Wide batches (serve W, WCB): split-K attention. ARC_WIDE_SPLITK=0 restores launch_gqa_attn_wide_impl / the ring kernel.
    const bool wide_splitk_enabled_ = env_flag("ARC_WIDE_SPLITK", true);
    // 1 (default): also for Lossless (FP16 K/V only; RING excluded). ARC_WIDE_SPLITK_LOSSLESS=0 opts out; ARC_WIDE_SPLITK=0 overrides.
    const bool wide_splitk_lossless_enabled_ = env_flag("ARC_WIDE_SPLITK_LOSSLESS", true);
#endif
    bool fuse_shared_kv_norm = false;
    bool has_moe = false;
    bool has_ple = false;
    const bool skip_kv_shared_suffix = [] {
        const char* env = std::getenv("B70_GEMMA4_SKIP_KV_SHARED_SUFFIX");
        return !(env && env[0] == '0' && env[1] == '\0');
    }();
    const bool trim_ple_token_staging = [] {
        const char* env = std::getenv("B70_GEMMA4_TRIM_PLE_STAGING");
        return !(env && env[0] == '0' && env[1] == '\0');
    }();
    // Wave-20G (#239, B70_GEMMA4_TRIM_PLE_PROJ, default 1): trim per_layer_model_proj to writer layers on
    // M >= 33 no-logits chunks for unrepacked row-major formats (exact 0-ULP output).
    const bool trim_ple_proj = env_flag("B70_GEMMA4_TRIM_PLE_PROJ", true);
    // Wave-20G (#250, B70_GEMMA4_QKV_REUSE_Q4K_SPLIT, default 1): on M == 256, reuse wq's exact XMX
    // split activation P + SX across same-type GGML_Q4_K / GGML_Q4_K_P wk and wv projections.
    const bool qkv_reuse_q4k_split = env_flag("B70_GEMMA4_QKV_REUSE_Q4K_SPLIT", true);
    // Wave-22N (#247): per-layer, per-chunk exact SWA angle table; opt-in until Card-5 ABBA clears 1.05x.
    const bool swa_rope_table_on = gemma4_swa_rope_table_env_enabled();
    int q4k_qkv_reuse_layers_ = 0;
    // Wave-15I (default on; B70_GEMMA4_PLE_FUSE=0 restores the unfused launches for A/B): on PLE models (E4B / E2B,
    // TP = 1) the dense FFN tail rmsnorm(post_ffw_norm) + add_inplace runs as one launch, and the PLE tail
    // (post-norm + residual add + layer scale) also computes the next layer's attn_norm rmsnorm. 0-ULP: both kernels
    // repeat the unfused launches' arithmetic. Saves 2 launches per layer except the last (2 * n_layers - 1).
    const bool ple_fuse = [] {
        const char* env = std::getenv("B70_GEMMA4_PLE_FUSE");
        return !(env && env[0] == '0' && env[1] == '\0');
    }();
    // Wave-15J (default on; B70_GEMMA4_POST_FUSE=0 restores the unfused launches for A/B): on every Gemma-4 layer
    // (dense, PLE and MoE; TP = 1 and TP > 1) rmsnorm(post_attention_norm) + add_inplace runs as one launch, the dense
    // FFN tail rmsnorm(post_ffw_norm) + add_inplace [+ layer_output_scale on non-PLE layers] runs as one launch, and
    // the MoE tail rmsnorm(post_ffw_norm_2) + merge add + rmsnorm(post_ffw_norm) + add_inplace [+ layer_output_scale]
    // runs as one launch. 0-ULP: the kernels repeat the unfused launches' arithmetic.
    const bool post_fuse = [] {
        const char* env = std::getenv("B70_GEMMA4_POST_FUSE");
        return !(env && env[0] == '0' && env[1] == '\0');
    }();
    // Wave-20F (#240, B70_GEMMA4_FUSED_SOFTCAP_ARGMAX, default 1): fuse exact softcap into
    // 64-part parallel ID(+val) argmax without materializing the softcapped vocab slab.
    const bool fused_softcap_argmax = env_flag("B70_GEMMA4_FUSED_SOFTCAP_ARGMAX", true);
    int n_layer_kv_from_start = 0;
    int cur_pos = 0;
    std::array<int, MAX_WIDE_BATCH> wide_slot_len{};
    // Wave-P2A: a slot forked with only the tail of its sliding-window layers lacks their earlier rows, so it restarts at 0 or goes on
    // from this position or a later one, and it is no source for a shorter or full-prefix fork. 0: every row is there. Cleared on
    // reset(), hc_before_restore(), and whenever a slot restarts at position 0.
    std::array<int, MAX_WIDE_BATCH> wide_slot_floor{};
    // P0-3: [begin, end) image spans written into each slot (bidirectional image SWA reads future rows of the span, so rewinding or
    // forking strictly inside a span would leave retained K/V depending on discarded rows). Cleared on reset(), snapshot load, and pos==0.
    std::array<std::vector<std::pair<int, int>>, MAX_WIDE_BATCH> slot_pic_spans_{};

    // devs[r] = card of rank r. Rank 0 owns lm_head, the sampler, the MTP drafter, PLE and the VMM KV; its per-rank
    // state is the plain members below, ranks 1.. live in peers (same member names, see run_layers).
    std::vector<DeviceContext> devs;
    DeviceContext& dev;      // devs[0]
#if defined(_WIN32) && defined(B70_XE_LPG) && !defined(B70_SHARED_HOST_ONLY)
    gemma_xe1::Profile gemma_tiles = gemma_xe1::Profile::fallback;
#endif
    int tp = 1;
    int exp_local = 0;       // experts per rank (expert_count at TP = 1)

    struct PeerRank {
        std::vector<Layer> layers;
        DevWeight tok_embd;
        float* rope_freqs = nullptr;
        int32_t* d_tokens = nullptr;
        int32_t* d_slots = nullptr;   // never allocated: TP > 1 runs one sequence (no wide path)
        int32_t* d_pos = nullptr;
        float* d_x = nullptr;
        float* d_norm = nullptr;
        float* d_tmp = nullptr;
        float* d_dense_out = nullptr;
        float* d_moe_out = nullptr;
        float* d_q = nullptr;
        float* d_k = nullptr;
        float* d_v = nullptr;
        sycl::float2* d_swa_rope_table = nullptr;
        float* d_attn = nullptr;
        b70::GqaSplitKWorkspace gqa_splitk_ws;
#ifdef B70_HAS_WIDE_SPLITK_GQA
        b70::wide_splitk_gqa::WideSplitKWorkspace wide_splitk_ws;
        int wide_splitk_lossless_state = 0;   // 0: uninit, 1: max-layer 1-row reserved, -1: disabled for graph lifetime
#endif
        float* d_gate = nullptr;
        float* d_up = nullptr;
        float* d_act = nullptr;
        float* d_router_logits = nullptr;
        int32_t* d_exp_ids = nullptr;
        float* d_exp_wts = nullptr;
        float* d_moe_act = nullptr;
        int32_t* d_exp_ids_loc = nullptr;
        TpP2pDoubleBuffer p2p_partial;
        float* d_partial = nullptr;
        // Wave-14A vocab-sharded lm_head (lm_shard only; same names as the rank-0 members)
        DevWeight lm_head;
        float* output_norm = nullptr;
        float* d_logits = nullptr;     // [v_local]
        float* d_vlogits = nullptr;    // [MAX_DRAFT + 1, v_local] (attach_mtp)
        int32_t* d_pick_ids = nullptr; // [MAX_DRAFT + 1]
        float* d_pick_vals = nullptr;  // [MAX_DRAFT + 1]
        float* d_argmax_part_vals = nullptr;
        int32_t* d_argmax_part_ids = nullptr;
    };
    std::vector<PeerRank> peers;   // ranks 1 .. tp-1 (raw pointers into devs[r]'s allocations)
    TPAllReduce allreduce;          // declared after devs: released (destructor) while every queue is drained
    bool tp_p2p_req = false;        // tp > 1 && B70_TP_P2P: two-phase d_partial allocated
    bool tp_p2p_on = false;         // ... and every card pair mapped (TPAllReduce::init_p2p succeeded)
    bool mtp_kv_rank0 = false;      // TP > 1: the drafter's shared K/V layers (and their readers) run whole on rank 0
    size_t allreduce_elems = 0;     // FP32 elements reduced per phase: (MoE ? 2 : 1) * MAX_PREFILL_CHUNK * E
    size_t partial_elems = 0;       // allreduce_elems (+ 64B-aligned Wave-20C MTP P2P pick mailbox tail)
    size_t mtp_p2p_box_off = 0;     // phase-0 offset for Wave-20C MTP P2P pick mailbox (0 if unreserved)

    DevWeight tok_embd;
    DevWeight lm_head;               // rank 0's head: the whole vocab, or rows [0, v_local) when lm_shard
    float* output_norm = nullptr;
    float* rope_freqs = nullptr;
    std::vector<Layer> layers;
    bool lm_tied = true;             // no output.weight: lm_head aliases tok_embd (never repacked)
    bool lm_shard = false;           // Wave-14A B70_GEMMA4_LM_SHARD (TP > 1, vocab % TP == 0)
    int v_local = 0;                 // lm_head rows per rank (vocab_size unless lm_shard)
    int n_fused_gu = 0;              // Wave-14A: layers (rank 0) running one stacked gate+up GEMV
    int32_t* d_pick_ids = nullptr;   // lm_shard greedy pick (rank 0)
    float* d_pick_vals = nullptr;

    // Gemma 4 E4B/E2B Per-Layer Embeddings (PLE) host mmap + device projections
    std::unique_ptr<MappedFile> ple_owned_file;
    const uint8_t* ple_table_ptr = nullptr;
    uint32_t ple_emb_type = 0;
    int64_t ple_n_rows = 0;
    size_t ple_row_bytes = 0;
    int ple_total_dim = 0;
    DevWeight ple_model_proj;
    float* ple_proj_norm = nullptr;
    std::vector<float> h_ple_stage;
    float* d_ple_tok = nullptr;
    float* d_ple_proj = nullptr;
    float* d_ple_all = nullptr;
    float* d_ple_act = nullptr;
    float* d_ple_tmp = nullptr;

    int32_t* d_tokens = nullptr;
    int32_t* d_slots = nullptr;
    int32_t* d_pos = nullptr;
    int32_t* d_argmax = nullptr;
    float* d_argmax_part_vals = nullptr;
    int32_t* d_argmax_part_ids = nullptr;
    float* d_x = nullptr;
    float* d_norm = nullptr;
    float* d_tmp = nullptr;
    float* d_dense_out = nullptr;
    float* d_moe_out = nullptr;
    float* d_q = nullptr;
    float* d_k = nullptr;
    float* d_v = nullptr;
    sycl::float2* d_swa_rope_table = nullptr;
    float* d_attn = nullptr;
    b70::GqaSplitKWorkspace gqa_splitk_ws;
#ifdef B70_HAS_WIDE_SPLITK_GQA
    b70::wide_splitk_gqa::WideSplitKWorkspace wide_splitk_ws;
    int wide_splitk_lossless_state = 0;   // 0: uninit, 1: max-layer 1-row reserved, -1: disabled for graph lifetime
#endif
    float* d_gate = nullptr;
    float* d_up = nullptr;
    float* d_act = nullptr;
    float* d_logits = nullptr;
#ifndef B70_XE_LPG
    sycl::ext::oneapi::bfloat16* d_qkv_p_ = nullptr;
    float* d_qkv_sx_ = nullptr;
#endif

    // MoE scratch
    float* d_router_logits = nullptr;
    int32_t* d_exp_ids = nullptr;
    float* d_exp_wts = nullptr;
    float* d_moe_act = nullptr;
    int32_t* d_exp_ids_loc = nullptr;   // TP > 1 (ESIMD MoE): d_exp_ids - e_lo, so foreign experts fall outside [0, E_loc)
    TpP2pDoubleBuffer p2p_partial;      // TP > 1, P2P: two partial_elems phases
    float* d_partial = nullptr;         // TP > 1: always p2p_partial.cur() with P2P (never cached across an allreduce)

    Gemma4Graph(const GGUFFile& gguf, int card, int ctx_limit, bool use_q8_kv, int num_slots = 1)
        : Gemma4Graph(gguf, std::vector<int>{card}, ctx_limit, use_q8_kv, num_slots, false) {}

    // cards: one per TP rank (TP = cards.size()). want_mtp_kv_rank0: a gemma4-assistant drafter will be attached
    // (TP > 1 then keeps its two shared K/V layers whole on rank 0, so the drafter needs no K/V communication).
    Gemma4Graph(const GGUFFile& gguf, const std::vector<int>& cards, int ctx_limit, bool use_q8_kv, int num_slots,
                bool want_mtp_kv_rank0)
#ifdef B70_XE_LPG
        : cfg(checked_xe_lpg_config(gguf, cards, num_slots)),
#else
        : cfg(gguf.cfg),
#endif
          wide_slots(std::max(1, std::min(num_slots, MAX_BATCH))), q8_kv(use_q8_kv),
          dev(open_devices(cards)) {
        if (cfg.vocab_size <= 0) throw std::invalid_argument("Gemma4 requires a positive vocabulary size");
        if (cfg.shared_kv_layers < 0 || cfg.shared_kv_layers >= cfg.n_layers) {
            throw std::runtime_error("Gemma4Graph: invalid shared_kv_layers=" + std::to_string(cfg.shared_kv_layers));
        }
        n_layer_kv_from_start = cfg.n_layers - cfg.shared_kv_layers;
        has_ple = (cfg.n_embd_per_layer > 0);
        has_moe = (cfg.expert_count > 0);
        slot_ctx = std::min(ctx_limit > 0 ? ctx_limit : 8192, cfg.max_ctx_train);
        if (ctx_limit > cfg.max_ctx_train) {
            std::fprintf(stderr, "[Gemma4] WARN: --ctx %d clamped to model context_length=%d\n", ctx_limit, cfg.max_ctx_train);
        }
        max_ctx = slot_ctx;
        tp = static_cast<int>(devs.size());
#if defined(_WIN32) && defined(B70_XE_LPG) && !defined(B70_SHARED_HOST_ONLY)
        if (tp == 1 && wide_slots == 1 && !q8_kv && !has_moe) {
            gemma_tiles = gemma_xe1::select(dev.dev, cfg.n_layers, cfg.n_embd, has_ple);
            if (gemma_tiles != gemma_xe1::Profile::fallback)
                std::fprintf(stderr, "[Gemma4] Xe-LPG 265K Q8_0 tiled prefill enabled\n");
        }
#endif
        exp_local = has_moe ? cfg.expert_count / tp : 0;
        mtp_kv_rank0 = tp > 1 && want_mtp_kv_rank0;
        if (tp > 1) validate_tp(gguf, num_slots);

        const char* fuse_env = std::getenv("B70_GEMMA4_FUSE_SHARED_KV_NORM");
        fuse_shared_kv_norm = all_queues_in_order() && !(fuse_env && fuse_env[0] == '0' && fuse_env[1] == '\0');

        check_q5_1_weights(gguf);
        std::vector<uint8_t> stage(16u * 1024u * 1024u);
        const MappedFile* mf = &gguf.file;
        // Like Qwen35Graph: only the last rank to read a tensor passes the mapping (TP = 1: rank 0 always does).
        auto mf_for = [&](int r) { return r == tp - 1 ? mf : nullptr; };

        peers.resize(static_cast<size_t>(tp - 1));
        const TensorInfo& emb_ti = gguf.require("token_embd.weight");
        tok_embd = dev.upload_weight(emb_ti, stage, mf_for(0));
        for (int r = 1; r < tp; ++r) peer(r).tok_embd = devs[r].upload_weight(emb_ti, stage, mf_for(r));
        const TensorInfo& out_norm_ti = gguf.require("output_norm.weight");
        output_norm = dev.upload_f32(out_norm_ti);
        const TensorInfo* out_w = gguf.find("output.weight");
        lm_tied = out_w == nullptr;
        // Wave-14A: TP > 1 vocab-shards lm_head. Tied (Gemma-4): every rank already holds the whole row-major
        // tok_embd for its embedding lookup, so rank r's shard is a view of rows [r * v_local, (r + 1) * v_local)
        // (0 B extra VRAM). Untied: each rank uploads only its row slice. Rows are scored by the same GEMV family
        // as the whole head (row-local arithmetic; N stays >= 16384 at TP <= 4 for a 262K vocab).
        const size_t tied_shard_bytes = (cfg.vocab_size % std::max(tp, 1)) == 0
                                            ? static_cast<size_t>(cfg.vocab_size / std::max(tp, 1)) * tok_embd.row_bytes
                                            : 0;
        const bool tied_view_ok = tok_embd.n_experts == 1 && tok_embd.N == cfg.vocab_size && tok_embd.row_bytes > 0 &&
                                  tok_embd.nbytes == tok_embd.row_bytes * static_cast<size_t>(cfg.vocab_size) &&
                                  tied_shard_bytes > 0 && (tied_shard_bytes % 64u) == 0;
        lm_shard = tp > 1 && (cfg.vocab_size % tp) == 0 && (cfg.vocab_size / tp) >= 16384 &&
                   (out_w != nullptr || tied_view_ok) && env_flag("B70_GEMMA4_LM_SHARD", true);
        v_local = lm_shard ? cfg.vocab_size / tp : cfg.vocab_size;
        auto check_q5_1_dense = [](const TensorInfo& ti, uint64_t min_k, uint64_t min_n, bool exact_k, bool exact_n, const char* name) {
            if (ti.type != GGML_Q5_1) return;
            const bool ok = ti.n_dims == 2 &&
                            (exact_k ? ti.ne[0] == min_k : ti.ne[0] >= min_k) &&
                            (exact_n ? ti.ne[1] == min_n : ti.ne[1] >= min_n);
            if (!ok) {
                throw std::runtime_error(std::string("Gemma-4 Q5_1 dense shape mismatch for ") + name);
            }
        };
        if (lm_shard) {
            for (int r = 0; r < tp; ++r) {
                DevWeight& rlm = r == 0 ? lm_head : peer(r).lm_head;
                if (r > 0) peer(r).output_norm = devs[r].upload_f32(out_norm_ti);
                if (out_w) {
                    check_q5_1_dense(*out_w, static_cast<uint64_t>(cfg.n_embd), static_cast<uint64_t>(cfg.vocab_size), true, true, "output.weight");
                    rlm = devs[r].upload_weight_row_slice(*out_w, r * v_local, v_local, stage, mf);
                } else {
                    rlm = r == 0 ? tok_embd : peer(r).tok_embd;
                    rlm.ptr += static_cast<size_t>(r) * tied_shard_bytes;
                    rlm.N = v_local;
                    rlm.expert_bytes = tied_shard_bytes;
                    rlm.nbytes = tied_shard_bytes;
                }
            }
        } else if (out_w) {
            check_q5_1_dense(*out_w, static_cast<uint64_t>(cfg.n_embd), static_cast<uint64_t>(cfg.vocab_size), true, true, "output.weight");
            lm_head = dev.upload_weight(*out_w, stage, mf);
        } else {
            lm_head = tok_embd;
        }
        if (const TensorInfo* rf = gguf.find("rope_freqs.weight")) {
            rope_freqs = dev.upload_f32(*rf);
            for (int r = 1; r < tp; ++r) peer(r).rope_freqs = devs[r].upload_f32(*rf);
        }

        if (has_ple) {
            const int64_t total_dim = static_cast<int64_t>(cfg.n_layers) * cfg.n_embd_per_layer;
            if (total_dim > std::numeric_limits<int>::max()) {
                throw std::runtime_error("Gemma4Graph: per-layer embedding width exceeds int range");
            }
            ple_total_dim = static_cast<int>(total_dim);
            const TensorInfo& ple_emb_ti = gguf.require("per_layer_token_embd.weight");
            if (ple_emb_ti.n_dims != 2 || ple_emb_ti.ne[0] != static_cast<uint64_t>(total_dim) ||
                ple_emb_ti.ne[1] != static_cast<uint64_t>(cfg.vocab_size) || !ple_emb_ti.file_ptr) {
                throw std::runtime_error("Invalid per_layer_token_embd.weight shape or backing file");
            }
            ple_emb_type = ple_emb_ti.type;
            ple_n_rows = static_cast<int64_t>(ple_emb_ti.ne[1]);
            ple_row_bytes = ggml_row_bytes(ple_emb_type, ple_emb_ti.ne[0]);
            const size_t ple_byte_off = static_cast<size_t>(ple_emb_ti.host_ptr - ple_emb_ti.file_ptr->data);
            ple_owned_file = std::make_unique<MappedFile>(ple_emb_ti.file_ptr->path, /*random_access=*/true);
            if (ple_byte_off > ple_owned_file->size || ple_emb_ti.nbytes > ple_owned_file->size - ple_byte_off) {
                throw std::runtime_error("per_layer_token_embd.weight out of bounds");
            }
            ple_table_ptr = ple_owned_file->data + ple_byte_off;
            // Exercise the row decoder on one real block so its supported types stay authoritative.
            const int block_elems = static_cast<int>(ggml_block_elems(ple_emb_type));
            std::vector<float> first_block(block_elems);
            decode_ple_row(ple_emb_type, ple_table_ptr, first_block.data(), block_elems);

            ple_model_proj = dev.upload_weight(gguf.require("per_layer_model_proj.weight"), stage, mf);
            if (ple_model_proj.K != cfg.n_embd || ple_model_proj.N != ple_total_dim) {
                throw std::runtime_error("per_layer_model_proj.weight shape mismatch");
            }
            const TensorInfo& pn_ti = gguf.require("per_layer_proj_norm.weight");
            if (static_cast<int>(pn_ti.ne[0]) != cfg.n_embd_per_layer) {
                throw std::runtime_error("per_layer_proj_norm.weight shape mismatch");
            }
            ple_proj_norm = dev.upload_f32(pn_ti);
        }

        layers.resize(cfg.n_layers);
        for (int l = 0; l < cfg.n_layers; ++l) {
            auto& lw = layers[l];
            lw.is_swa     = (l < static_cast<int>(cfg.layer_is_swa.size())) ? cfg.layer_is_swa[l] : false;
            lw.has_kv     = (l < n_layer_kv_from_start);
            lw.kv_source  = l;
            lw.head_dim   = lw.is_swa ? cfg.head_dim_swa : cfg.head_dim;
            lw.rope_dim   = lw.is_swa ? cfg.rope_dim_swa : cfg.rope_dim;
            lw.rope_theta = lw.is_swa ? cfg.rope_theta_swa : cfg.rope_theta;
            lw.n_kv_heads = (l < static_cast<int>(cfg.layer_kv_heads.size())) ? cfg.layer_kv_heads[l] : cfg.n_kv_heads;
            if (q8_kv && (lw.head_dim % 32 != 0)) {
                throw std::runtime_error("Q8 KV cache requires head_dim divisible by 32");
            }

            if (!lw.has_kv) {
                int src = -1;
                for (int j = n_layer_kv_from_start - 1; j >= 0; --j) {
                    if (layers[j].is_swa == lw.is_swa) { src = j; break; }
                }
                if (src < 0 || layers[src].head_dim != lw.head_dim || layers[src].n_kv_heads != lw.n_kv_heads) {
                    throw std::runtime_error("Gemma4Graph: invalid shared-KV source mapping for layer " + std::to_string(l));
                }
                lw.kv_source = src;
            }
        }
        // TP > 1: every rank gets the layer map; heads / K/V heads / FFN columns become per-rank below. With a drafter
        // the K/V layers it shares (and every layer reading them) run whole on rank 0 and are skipped elsewhere.
        std::vector<char> whole_on_rank0(static_cast<size_t>(cfg.n_layers), 0);
        if (mtp_kv_rank0 && cfg.n_layers >= 2) {
            const int s_swa = layers[cfg.n_layers - 2].kv_source, s_full = layers[cfg.n_layers - 1].kv_source;
            for (int l = 0; l < cfg.n_layers; ++l)
                whole_on_rank0[l] = (layers[l].kv_source == s_swa || layers[l].kv_source == s_full) ? 1 : 0;
        }
        for (int r = 1; r < tp; ++r) peer(r).layers = layers;
        for (int r = 0; r < tp; ++r) {
            for (int l = 0; l < cfg.n_layers; ++l) {
                Layer& lw = rank_layers(r)[l];
                const bool whole = tp == 1 || (r == 0 && whole_on_rank0[l]);
                lw.attn_skip = tp > 1 && r > 0 && whole_on_rank0[l];
                lw.n_heads = whole ? cfg.n_heads : (lw.attn_skip ? 0 : cfg.n_heads / tp);
                // The 12B global layers use multi-query attention. Every local query group needs the same KV head.
                if (!whole) lw.n_kv_heads = lw.attn_skip ? 0 : std::max(1, lw.n_kv_heads / tp);
            }
        }
        static_assert(MAX_WIDE_BATCH <= b70::gemma4_ring::native::kMaxSlots &&
                      MAX_PREFILL_CHUNK <= b70::gemma4_ring::native::kMaxChunk);
        bool swa_kv_aligned32 = true, swa_head_dim_ok = true, swa_owner = false;
        for (const Layer& lw : layers) {
            if (!lw.is_swa) continue;
            swa_owner |= lw.has_kv && !lw.attn_skip;
            swa_kv_aligned32 &= (lw.n_kv_heads * lw.head_dim) % 32 == 0;
            swa_head_dim_ok &= b70::gemma4_ring::native::head_dim_supported(lw.head_dim);
        }
        swa_ring_ = b70::gemma4_ring::native::decide(
            b70::gemma4_ring::native::parse_ring_on(std::getenv("B70_GEMMA4_SWA_KV_RING")),
            b70::gemma4_ring::native::parse_poison_old_warn(std::getenv("B70_GEMMA4_SWA_RING_POISON_OLD")),
            swa_owner ? cfg.swa_window : 0, wide_slots, tp, slot_ctx, swa_kv_aligned32, swa_head_dim_ok, all_queues_in_order());
        init_vmm_kv();

        int max_q_dim = 0, max_kv_dim = 0, max_ff = tp == 1 ? cfg.n_ff : 0;
        int max_gate_ff = max_ff;   // d_gate holds [gate | up] rows for a fused_gu layer
        const int fuse_gu_mode = env_int("B70_GEMMA4_FUSE_GU", 1);   // 0 off, 1 dispatch-class safe, 2 forced
        for (int l = 0; l < cfg.n_layers; ++l) {
            std::string pre = "blk." + std::to_string(l) + ".";
            const auto& gate = gguf.require(pre + "ffn_gate.weight");
            const auto& up   = gguf.require(pre + "ffn_up.weight");
            const auto& down = gguf.require(pre + "ffn_down.weight");
            if (gate.n_dims != 2 || up.n_dims != 2 || down.n_dims != 2 ||
                gate.ne[0] != static_cast<uint64_t>(cfg.n_embd) ||
                gate.ne[1] > static_cast<uint64_t>(std::numeric_limits<int>::max()) ||
                up.ne[0] != gate.ne[0] || up.ne[1] != gate.ne[1] ||
                down.ne[0] != gate.ne[1] || down.ne[1] != gate.ne[0]) {
                throw std::runtime_error("FFN tensor shape mismatch at layer " + std::to_string(l));
            }
            const int ff_full = static_cast<int>(gate.ne[1]);
            if (ff_full % tp != 0) {
                throw std::runtime_error("Gemma4Graph: layer " + std::to_string(l) + " FFN width " + std::to_string(ff_full) +
                                         " is not divisible by TP=" + std::to_string(tp));
            }
            const int ff_loc = ff_full / tp;
            // Wave-14A: [gate; up] rows stacked into one [2 * ff_loc, n_embd] weight -> one GEMV + fused GeGLU.
            const bool fuse_gu = fuse_gu_mode > 0 && gate.type == up.type && fusable_gu_type(gate.type) &&
                                 gate.host_ptr && up.host_ptr &&
                                 (fuse_gu_mode >= 2 || fuse_gu_dispatch_safe(ff_loc));

            for (int r = 0; r < tp; ++r) {
            DeviceContext& d = devs[r];
            const MappedFile* mf_r = mf_for(r);
            auto& lw = rank_layers(r)[l];
            const bool whole = lw.n_heads == cfg.n_heads;   // TP = 1, or a rank-0 whole layer
            lw.attn_norm      = d.upload_f32(gguf.require(pre + "attn_norm.weight"));
            lw.post_attn_norm = d.upload_f32(gguf.require(pre + "post_attention_norm.weight"));
            lw.ffn_norm       = d.upload_f32(gguf.require(pre + "ffn_norm.weight"));
            lw.post_ffn_norm  = d.upload_f32(gguf.require(pre + "post_ffw_norm.weight"));
            if (const TensorInfo* sc = gguf.find(pre + "layer_output_scale.weight")) {
                lw.layer_output_scale = d.upload_f32(*sc);
            }

            if (!lw.attn_skip) {
                // Rank r: query heads [r*h, (r+1)*h), K/V heads [r*kvh, (r+1)*kvh) (GQA groups stay whole), and the
                // matching attn_output input columns (its partial sum is reduced before post_attention_norm).
                const int q_loc = lw.n_heads * lw.head_dim, kv_loc = lw.n_kv_heads * lw.head_dim;
                const TensorInfo& wq_ti = gguf.require(pre + "attn_q.weight");
                const TensorInfo& wo_ti = gguf.require(pre + "attn_output.weight");
                check_q5_1_dense(wq_ti, static_cast<uint64_t>(cfg.n_embd),
                                 static_cast<uint64_t>(whole ? q_loc : (r + 1) * q_loc), true, whole, "attn_q.weight");
                lw.wq = whole ? d.upload_weight(wq_ti, stage, mf_r)
                              : d.upload_weight_row_slice(wq_ti, r * q_loc, q_loc, stage, mf_r);
                if (lw.has_kv) {
                    const int full_kv_heads = l < static_cast<int>(cfg.layer_kv_heads.size())
                                                ? cfg.layer_kv_heads[l] : cfg.n_kv_heads;
                    const bool whole_kv = whole || full_kv_heads == 1;
                    const TensorInfo& wk_ti = gguf.require(pre + "attn_k.weight");
                    check_q5_1_dense(wk_ti, static_cast<uint64_t>(cfg.n_embd),
                                     static_cast<uint64_t>(whole_kv ? kv_loc : (r + 1) * kv_loc), true, whole_kv, "attn_k.weight");
                    lw.wk = whole_kv ? d.upload_weight(wk_ti, stage, mf_r)
                                     : d.upload_weight_row_slice(wk_ti, r * kv_loc, kv_loc, stage, mf_r);
                    if (const TensorInfo* wv_ti = gguf.find(pre + "attn_v.weight")) {
                        lw.has_wv = true;
                        check_q5_1_dense(*wv_ti, static_cast<uint64_t>(cfg.n_embd),
                                         static_cast<uint64_t>(whole_kv ? kv_loc : (r + 1) * kv_loc), true, whole_kv, "attn_v.weight");
                        lw.wv = whole_kv ? d.upload_weight(*wv_ti, stage, mf_r)
                                         : d.upload_weight_row_slice(*wv_ti, r * kv_loc, kv_loc, stage, mf_r);
                    } else {
                        lw.has_wv = false;
                    }
                    if (const TensorInfo* kn = gguf.find(pre + "attn_k_norm.weight")) lw.k_norm = d.upload_f32(*kn);
                }
                check_q5_1_dense(wo_ti, static_cast<uint64_t>(whole ? q_loc : (r + 1) * q_loc),
                                 static_cast<uint64_t>(cfg.n_embd), whole, true, "attn_output.weight");
                lw.wo = whole ? d.upload_weight(wo_ti, stage, mf_r)
                              : d.upload_weight_col_slice(wo_ti, r * q_loc, q_loc, stage, mf_r);
                if (const TensorInfo* qn = gguf.find(pre + "attn_q_norm.weight")) lw.q_norm = d.upload_f32(*qn);
            } else if (lw.has_kv) {
                lw.has_wv = gguf.find(pre + "attn_v.weight") != nullptr;
            }

            if (fuse_gu) {
                DevWeight w;
                w.type = gate.type;
                w.K = static_cast<int>(gate.ne[0]);
                w.N = 2 * ff_loc;
                w.n_experts = 1;
                w.row_bytes = ggml_row_bytes(gate.type, gate.ne[0]);
                w.expert_bytes = w.row_bytes * static_cast<size_t>(w.N);
                w.nbytes = w.expert_bytes;
                w.ptr = d.alloc_dev<uint8_t>(w.nbytes);
                const size_t half = w.row_bytes * static_cast<size_t>(ff_loc);
                const size_t src_off = static_cast<size_t>(r) * half;   // rows [r * ff_loc, (r + 1) * ff_loc)
                d.upload_bytes_staged(w.ptr, gate.host_ptr + src_off, half, stage, mf_r);
                d.upload_bytes_staged(w.ptr + half, up.host_ptr + src_off, half, stage, mf_r);
                lw.wgu = w;
                lw.fused_gu = true;
                lw.n_ff = ff_loc;
                if (r == 0) ++n_fused_gu;
            } else if (tp == 1) {
                lw.wgate = d.upload_weight(gate, stage, mf_r);
                lw.wup   = d.upload_weight(up, stage, mf_r);
                lw.n_ff  = lw.wgate.N;
            } else {
                lw.wgate = d.upload_weight_row_slice(gate, r * ff_loc, ff_loc, stage, mf_r);
                lw.wup   = d.upload_weight_row_slice(up,   r * ff_loc, ff_loc, stage, mf_r);
                lw.n_ff  = lw.wgate.N;
            }
            lw.wdown = tp == 1 ? d.upload_weight(down, stage, mf_r)
                               : d.upload_weight_col_slice(down, r * ff_loc, ff_loc, stage, mf_r);
            max_ff      = std::max(max_ff, lw.n_ff);
            max_gate_ff = std::max(max_gate_ff, lw.fused_gu ? 2 * lw.n_ff : lw.n_ff);

            if (has_ple) {   // TP = 1 only (validate_tp)
                lw.ple_inp_gate = d.upload_weight(gguf.require(pre + "inp_gate.weight"), stage, mf_r);
                lw.ple_proj     = d.upload_weight(gguf.require(pre + "proj.weight"), stage, mf_r);
                const auto& post_norm = gguf.require(pre + "post_norm.weight");
                if (lw.ple_inp_gate.K != cfg.n_embd || lw.ple_inp_gate.N != cfg.n_embd_per_layer ||
                    lw.ple_proj.K != cfg.n_embd_per_layer || lw.ple_proj.N != cfg.n_embd ||
                    post_norm.ne[0] != static_cast<uint64_t>(cfg.n_embd) ||
                    post_norm.ne[1] != 1 || post_norm.ne[2] != 1 || post_norm.ne[3] != 1) {
                    throw std::runtime_error("PLE tensor shape mismatch at layer " + std::to_string(l));
                }
                lw.ple_post_norm = d.upload_f32(post_norm);
            }

            if (has_moe) {
                if (const TensorInfo* r_ti = gguf.find(pre + "ffn_gate_inp.weight")) {
                    // Router, its scales and the norms are replicated (every rank routes identically); experts
                    // [r*E_loc, (r+1)*E_loc) live on rank r.
                    auto upload_exps = [&](const TensorInfo& ti) {
                        return tp == 1 ? d.upload_weight(ti, stage, mf_r)
                                       : d.upload_weight_expert_slice(ti, r * exp_local, exp_local, stage, mf_r);
                    };
                    lw.is_moe = true;
                    lw.w_router = d.upload_weight(*r_ti, stage, mf_r);
                    if (const TensorInfo* rs = gguf.find(pre + "ffn_gate_inp.scale"))  lw.router_scale = d.upload_f32(*rs);
                    if (const TensorInfo* ds = gguf.find(pre + "ffn_down_exps.scale")) lw.down_exp_scale = d.upload_f32(*ds);
                    lw.pre_ffw_norm_2  = d.upload_f32(gguf.require(pre + "pre_ffw_norm_2.weight"));
                    lw.post_ffw_norm_1 = d.upload_f32(gguf.require(pre + "post_ffw_norm_1.weight"));
                    lw.post_ffw_norm_2 = d.upload_f32(gguf.require(pre + "post_ffw_norm_2.weight"));
                    if (const TensorInfo* gu = gguf.find(pre + "ffn_gate_up_exps.weight")) {
                        lw.fused_moe_gu = true;
                        lw.w_gate_exps = upload_exps(*gu);
                    } else {
                        lw.fused_moe_gu = false;
                        lw.w_gate_exps = upload_exps(gguf.require(pre + "ffn_gate_exps.weight"));
                        lw.w_up_exps   = upload_exps(gguf.require(pre + "ffn_up_exps.weight"));
                        if (lw.w_gate_exps.type != lw.w_up_exps.type || lw.w_gate_exps.N != lw.w_up_exps.N || lw.w_gate_exps.K != lw.w_up_exps.K) {
                            throw std::runtime_error("Mismatched ffn_gate_exps / ffn_up_exps type or shape at layer " + std::to_string(l));
                        }
                    }
                    const TensorInfo& down_ti = gguf.require(pre + "ffn_down_exps.weight");
                    if (down_ti.type == GGML_Q5_1) {
                        if (down_ti.n_dims != 3 ||
                            down_ti.ne[0] != static_cast<uint64_t>(cfg.expert_ff_len) ||
                            down_ti.ne[1] != static_cast<uint64_t>(cfg.n_embd) ||
                            down_ti.ne[2] != static_cast<uint64_t>(cfg.expert_count)) {
                            throw std::runtime_error("Gemma-4 Q5_1 ffn_down_exps shape mismatch at layer " + std::to_string(l));
                        }
                    }
                    lw.w_down_exps = upload_exps(down_ti);
                }
            }

            int q_dim = lw.n_heads * lw.head_dim;
            int kv_dim = lw.n_kv_heads * lw.head_dim;
            max_q_dim = std::max(max_q_dim, q_dim);
            max_kv_dim = std::max(max_kv_dim, kv_dim);

            if (lw.has_kv && !lw.attn_skip) {
                // Issue #242: an SWA owner under the ring keeps rows() rows per slot (never VMM-mapped, see init_vmm_kv).
                const size_t kv_pos = static_cast<size_t>(wide_slots) * static_cast<size_t>(kv_slot_rows(lw));
                size_t kv_elems = kv_pos * kv_dim;
                if (!q8_kv) {
                    if (!lw.k_f16) {
                        lw.k_f16 = d.alloc_dev<sycl::half>(kv_elems);
                        lw.v_f16 = d.alloc_dev<sycl::half>(kv_elems);
                    }
                } else {
                    size_t sc_elems = kv_pos * (kv_dim / 32);
                    if (!lw.k_q8) lw.k_q8 = d.alloc_dev<int8_t>(kv_elems);
                    lw.k_sc = d.alloc_dev<sycl::half>(sc_elems);
                    if (!lw.v_q8) lw.v_q8 = d.alloc_dev<int8_t>(kv_elems);
                    lw.v_sc = d.alloc_dev<sycl::half>(sc_elems);
                }
            }
            d.q.wait();
            }
        }

        for (int r = 0; r < tp; ++r) repack_planar_weights(r);
        {
            const char* gu_type = "-";
            for (const Layer& lw : layers) if (lw.fused_gu) { gu_type = ggml_type_name(lw.wgu.type); break; }
            std::fprintf(stderr, "[Gemma4] Wave-14A: fuse_gu=%s (%d/%d layers, %s; B70_GEMMA4_FUSE_GU=%d) lm_head=%s "
                                 "(%d rows/rank)\n",
                         n_fused_gu > 0 ? "on" : "off", n_fused_gu, cfg.n_layers, gu_type, fuse_gu_mode,
                         lm_shard ? "vocab-sharded" : (tp > 1 ? "rank 0" : "whole"), v_local);
            if (has_ple)
                std::fprintf(stderr, "[Gemma4] Wave-15I: ple_fuse=%s (B70_GEMMA4_PLE_FUSE; -%d launches per full-trunk "
                                     "call)\n",
                             ple_fuse ? "on" : "off", ple_fuse ? 2 * cfg.n_layers - 1 : 0);
            const bool post_on = post_fuse && all_queues_in_order();
            int post_saved = 0;
            if (post_on) {
                for (const Layer& lw : layers) post_saved += post_fuse_launches_saved(lw);
            }
            std::fprintf(stderr, "[Gemma4] Wave-15J: post_fuse=%s (B70_GEMMA4_POST_FUSE; -%d launches per full-trunk "
                                 "call per rank)\n", post_on ? "on" : "off", post_saved);
#ifndef B70_XE_LPG
            if (tp == 1) {
                int eligible = 0;
                for (int l = 0; l < n_layer_kv_from_start; ++l) {
                    const Layer& lw = layers[l];
                    if (lw.attn_skip || !lw.has_kv || !lw.has_wv) continue;
                    const uint32_t wt = lw.wq.type;
                    if ((wt == GGML_Q4_K || wt == GGML_Q4_K_P) && lw.wk.type == wt && lw.wv.type == wt &&
                        lw.wq.n_experts == 1 && lw.wk.n_experts == 1 && lw.wv.n_experts == 1) {
                        ++eligible;
                    }
                }
                q4k_qkv_reuse_layers_ = eligible;
                static const bool xmx_prefill_init = env_flag("B70_XMX_PREFILL", true);
                if (qkv_reuse_q4k_split && xmx_prefill_init && eligible > 0 &&
                    cfg.n_embd > 512 && (cfg.n_embd % 256) == 0) {
                    d_qkv_p_  = dev.alloc_dev<sycl::ext::oneapi::bfloat16>(2u * 256u * static_cast<size_t>(cfg.n_embd));
                    d_qkv_sx_ = dev.alloc_dev<float>(256u * static_cast<size_t>(cfg.n_embd / 32));
                }
                if (prof_on_ || qkv_reuse_q4k_split) {
                    std::fprintf(stderr, "[Gemma4] Q4_K M256 QKV split-reuse eligible writers: %d/%d\n",
                                 q4k_qkv_reuse_layers_, n_layer_kv_from_start);
                }
            }
#endif
        }

        if (swa_ring_.active) {
            size_t swa_kv_dim = 0;
            for (const Layer& lw : layers)
                if (lw.is_swa) swa_kv_dim = std::max(swa_kv_dim, static_cast<size_t>(lw.n_kv_heads) * lw.head_dim);
            const size_t elems = static_cast<size_t>(swa_ring_.rows()) * swa_kv_dim, scales = elems / 32;
            if (elems > 0 && !q8_kv) {
                d_swa_lin_k16 = dev.alloc_dev<sycl::half>(elems);
                d_swa_lin_v16 = dev.alloc_dev<sycl::half>(elems);
                swa_ring_.lin_bytes = 2 * elems * sizeof(sycl::half);
            } else if (elems > 0) {
                d_swa_lin_k8  = dev.alloc_dev<int8_t>(elems);
                d_swa_lin_v8  = dev.alloc_dev<int8_t>(elems);
                d_swa_lin_ksc = dev.alloc_dev<sycl::half>(scales);
                d_swa_lin_vsc = dev.alloc_dev<sycl::half>(scales);
                swa_ring_.lin_bytes = 2 * (elems + scales * sizeof(sycl::half));
            }
        }
        d_tokens = dev.alloc_dev<int32_t>(MAX_PREFILL_CHUNK);
        d_slots  = dev.alloc_dev<int32_t>(MAX_PREFILL_CHUNK);   // rows, not slots: WCB feeds several rows per slot
        d_pos    = dev.alloc_dev<int32_t>(MAX_PREFILL_CHUNK);
        d_argmax = dev.alloc_dev<int32_t>(MAX_WIDE_BATCH);
        d_argmax_part_vals = dev.alloc_dev<float>(static_cast<size_t>(MAX_WIDE_BATCH) * kGemma4ArgmaxParts);
        d_argmax_part_ids = dev.alloc_dev<int32_t>(static_cast<size_t>(MAX_WIDE_BATCH) * kGemma4ArgmaxParts);
        // Single-sequence calls score one row; wide calls reject B > wide_slots. lm_shard (TP > 1, one sequence):
        // every rank holds only its [v_local] shard row.
        if (lm_shard) {
            d_logits = dev.alloc_dev<float>(static_cast<size_t>(v_local));
            d_pick_ids = dev.alloc_dev<int32_t>(kMaxMtpDraft + 1);
            d_pick_vals = dev.alloc_dev<float>(kMaxMtpDraft + 1);
            for (int r = 1; r < tp; ++r) {
                auto& pr = peer(r);
                pr.d_logits = devs[r].alloc_dev<float>(static_cast<size_t>(v_local));
                pr.d_pick_ids = devs[r].alloc_dev<int32_t>(kMaxMtpDraft + 1);
                pr.d_pick_vals = devs[r].alloc_dev<float>(kMaxMtpDraft + 1);
                pr.d_argmax_part_vals = devs[r].alloc_dev<float>(static_cast<size_t>(kMaxMtpDraft + 1) * kGemma4ArgmaxParts);
                pr.d_argmax_part_ids = devs[r].alloc_dev<int32_t>(static_cast<size_t>(kMaxMtpDraft + 1) * kGemma4ArgmaxParts);
            }
        } else {
            d_logits = dev.alloc_dev<float>(static_cast<size_t>(wide_slots) * cfg.vocab_size);
        }
        if (has_ple) {
            h_ple_stage.resize(static_cast<size_t>(MAX_PREFILL_CHUNK) * ple_total_dim);
            d_ple_tok  = dev.alloc_dev<float>(static_cast<size_t>(MAX_PREFILL_CHUNK) * ple_total_dim);
            d_ple_proj = dev.alloc_dev<float>(static_cast<size_t>(MAX_PREFILL_CHUNK) * ple_total_dim);
            d_ple_all  = dev.alloc_dev<float>(static_cast<size_t>(MAX_PREFILL_CHUNK) * ple_total_dim);
            d_ple_act  = dev.alloc_dev<float>(static_cast<size_t>(MAX_PREFILL_CHUNK) * cfg.n_embd_per_layer);
            d_ple_tmp  = dev.alloc_dev<float>(static_cast<size_t>(MAX_PREFILL_CHUNK) * cfg.n_embd_per_layer);
        }

        // TP > 1: the direct GPU P2P allreduce double-buffers d_partial (2 * partial_elems per card; the MoE layer's
        // packed [dense | MoE] collective needs 2 * MAX_PREFILL_CHUNK * E per phase = 5.5 MiB at E = 2816).
        // B70_TP_P2P=0 / --p2p off keeps one buffer and the host AVX-512F path.
        allreduce_elems = static_cast<size_t>(has_moe ? 2 : 1) * MAX_PREFILL_CHUNK * cfg.n_embd;
        tp_p2p_req = tp > 1 && tp_p2p_env_enabled() && all_queues_in_order();
        tp_p2p_on = false;
#ifndef B70_XE_LPG
        const size_t mtp_box_aligned = (allreduce_elems + 15u) & ~size_t(15);
        const bool reserve_mtp_box = tp_p2p_req && mtp_kv_rank0;
        if (reserve_mtp_box) mtp_p2p_box_off = mtp_box_aligned;
        partial_elems = reserve_mtp_box ? (mtp_p2p_box_off + Gemma4Mtp::kMtpP2pMailboxFloats) : allreduce_elems;
#else
        partial_elems = allreduce_elems;
#endif
        if (tp > 1) allreduce.init(tp, allreduce_elems);
        const int swa_table_rope_dim = swa_rope_table_on && cfg.rope_dim_swa > 0 &&
                                       (cfg.rope_dim_swa & 1) == 0 && cfg.head_dim_swa >= cfg.rope_dim_swa
                                           ? cfg.rope_dim_swa : 0;
        auto alloc_rank = [&](auto& rk, DeviceContext& d) {
            const size_t chunk = MAX_PREFILL_CHUNK;
            if (!rk.d_tokens) rk.d_tokens = d.alloc_dev<int32_t>(chunk);
            rk.d_x    = d.alloc_dev<float>(chunk * cfg.n_embd);
            rk.d_norm = d.alloc_dev<float>(chunk * cfg.n_embd);
            rk.d_tmp  = d.alloc_dev<float>(chunk * cfg.n_embd);
            rk.d_q    = d.alloc_dev<float>(chunk * max_q_dim);
            rk.d_k    = d.alloc_dev<float>(chunk * std::max(max_kv_dim, 1));
            rk.d_v    = d.alloc_dev<float>(chunk * std::max(max_kv_dim, 1));
            if (swa_table_rope_dim)
                rk.d_swa_rope_table = d.alloc_dev<sycl::float2>(chunk * (swa_table_rope_dim / 2));
            rk.d_attn = d.alloc_dev<float>(chunk * max_q_dim);
#ifndef B70_XE_LPG
            size_t split_floats = 0;
            for (const auto& lw : rk.layers) {
                if (!lw.attn_skip)
                    split_floats = std::max(split_floats, gqa_splitk_workspace_floats(
                        8, max_ctx, lw.n_heads, lw.head_dim, lw.is_swa ? cfg.swa_window : 0));
            }
            rk.gqa_splitk_ws.reserve(d.q, split_floats);
#endif
            rk.d_gate = d.alloc_dev<float>(chunk * max_gate_ff);
            rk.d_up   = d.alloc_dev<float>(chunk * max_ff);
            rk.d_act  = d.alloc_dev<float>(chunk * max_ff);
            if (has_moe) {
                rk.d_dense_out     = d.alloc_dev<float>(chunk * cfg.n_embd);
                rk.d_moe_out       = d.alloc_dev<float>(chunk * cfg.n_embd);
                rk.d_router_logits = d.alloc_dev<float>(chunk * cfg.expert_count);
                rk.d_exp_ids       = d.alloc_dev<int32_t>(chunk * cfg.expert_used_count);
                rk.d_exp_wts       = d.alloc_dev<float>(chunk * cfg.expert_used_count);
                rk.d_moe_act       = d.alloc_dev<float>(chunk * cfg.expert_used_count * cfg.expert_ff_len);
                if (tp > 1) rk.d_exp_ids_loc = d.alloc_dev<int32_t>(chunk * cfg.expert_used_count);
            }
            if (tp > 1) {
                if (tp_p2p_req) {
                    rk.p2p_partial.bind(d.alloc_dev<float>(2u * partial_elems), partial_elems);
                    rk.d_partial = rk.p2p_partial.cur();
                } else {
                    rk.d_partial = d.alloc_dev<float>(partial_elems);
                }
            }
        };
        alloc_rank(*this, dev);
        for (int r = 1; r < tp; ++r) alloc_rank(peer(r), devs[r]);
        for (auto& d : devs) d.q.wait();
        init_prefill_layer_slice();

        if (tp_p2p_req) {
            std::array<float*, TP_MAX_RANKS> bufs{};
            bufs[0] = p2p_partial.buf[0];
            for (int r = 1; r < tp; ++r) bufs[static_cast<size_t>(r)] = peer(r).p2p_partial.buf[0];
            std::string why;
            // FP32 storage only: the BF16 transport is lossy and stays off, so P2P sums are 0-ULP vs the host path.
            tp_p2p_on = allreduce.init_p2p(devs, bufs, partial_elems, &why, /*enable_bf16_storage=*/false);
            if (tp_p2p_on) {
                std::fprintf(stderr,
                             "[Gemma4] TP=%d Direct GPU P2P AllReduce enabled (FP32, Level Zero IPC peer import, "
                             "double-buffered, %s; export holds %zu MiB host RAM per card; B70_TP_P2P=0 / --p2p off = host path)\n",
                             tp, allreduce.p2p_gpu_barrier_would_run(cfg.n_embd, dev.q) ? "GPU mailbox barrier" : "host barrier",
                             (2u * partial_elems * sizeof(float)) >> 20);
            } else {
                std::fprintf(stderr, "[Gemma4] TP=%d Direct GPU P2P AllReduce unavailable (%s): host AVX-512F path\n",
                             tp, why.c_str());
            }
        } else if (tp > 1) {
            std::fprintf(stderr, "[Gemma4] TP=%d host AVX-512F allreduce (direct GPU P2P disabled)\n", tp);
        }
        if (tp > 1) {
            int whole = 0;
            for (const Layer& lw : layers) whole += lw.n_heads == cfg.n_heads ? 1 : 0;
            std::fprintf(stderr, "[Gemma4] TP=%d: %d q heads, %d experts, lm_head %s; %d layer(s) whole on rank 0 "
                                 "(MTP shared K/V); VRAM per card:",
                         tp, cfg.n_heads / tp, exp_local,
                         lm_shard ? (lm_tied ? "vocab-sharded (tied tok_embd view)" : "vocab-sharded") : "on rank 0",
                         whole);
            for (const auto& d : devs)
                std::fprintf(stderr, " %.2f", static_cast<double>(d.total_vram_bytes) / (1024.0 * 1024.0 * 1024.0));
            std::fprintf(stderr, " GiB\n");
        }
        if (swa_ring_.active || vmm_stats_) report_swa_ring_vmm("startup");
    }

    // Wave-23E (#242 physical-vs-virtual gate): one line with the ring's static bytes over all slots, the linear K/V they
    // replace, the linearize scratch, and the VMM pool's reserved VA, mapped and physical bytes. Printed at startup and on
    // reset() when the ring is on or B70_GEMMA4_VMM_STATS=1.
    const bool vmm_stats_ = env_flag("B70_GEMMA4_VMM_STATS", false);
    void report_swa_ring_vmm(const char* when) const {
        int owners = 0, swa_readers = 0, shared_readers = 0;
        size_t kv_bytes = 0, sc_bytes = 0, linear_bytes = 0;
        for (int l = 0; l < cfg.n_layers; ++l) {
            const Layer& lw = layers[l];
            if (!lw.has_kv) {
                ++shared_readers;
                if (swa_ring_.active && lw.is_swa) ++swa_readers;
                continue;
            }
            if (!swa_ring_.active || !lw.is_swa || lw.attn_skip) continue;
            ++owners;
            const size_t dim = static_cast<size_t>(lw.n_kv_heads) * lw.head_dim;
            const size_t rows = static_cast<size_t>(wide_slots) * static_cast<size_t>(swa_ring_.rows());   // all slots
            kv_bytes += 2 * rows * dim * (q8_kv ? sizeof(int8_t) : sizeof(sycl::half));
            sc_bytes += q8_kv ? 2 * rows * (dim / 32) * sizeof(sycl::half) : 0;
            linear_bytes += 2 * static_cast<size_t>(slot_ctx) * wide_slots *
                            (dim * (q8_kv ? sizeof(int8_t) : sizeof(sycl::half)) +
                             (q8_kv ? (dim / 32) * sizeof(sycl::half) : 0));
        }
        size_t reserved = 0, mapped = 0, physical = 0;
#if defined(B70_HAS_L0_BCS_INTEROP)
        for (const auto& entry : vmm_groups) {
            const auto& g = entry.second;
            try {
                reserved += g.pool->slot_va_size() * static_cast<size_t>(g.slot_count(wide_slots));
                mapped += g.pool->total_committed_bytes();
                physical += g.pool->total_physical_allocated_bytes();
            } catch (...) {}
        }
#endif
        std::fprintf(stderr, "[Gemma4] #242 %s: swa_ring=%d swa_ring_owners=%d swa_shared_readers=%d "
                             "shared_kv_readers=%d swa_ring_rows=%d swa_ring_kv_bytes=%zu swa_ring_q8_scale_bytes=%zu "
                             "swa_ring_static_bytes=%zu swa_linear_equiv_bytes=%zu vmm_groups=%zu "
                             "vmm_reserved_va_bytes=%zu vmm_mapped_bytes=%zu vmm_physical_bytes=%zu slots=%d "
                             "swa_ring_lin_scratch_bytes=%zu swa_ring_saved_bytes=%lld\n",
                     when, swa_ring_.active ? 1 : 0, owners, swa_readers, shared_readers,
                     swa_ring_.active ? swa_ring_.rows() : 0, kv_bytes, sc_bytes, kv_bytes + sc_bytes, linear_bytes,
#if defined(B70_HAS_L0_BCS_INTEROP)
                     vmm_groups.size(),
#else
                     size_t{0},
#endif
                     reserved, mapped, physical, wide_slots, swa_ring_.lin_bytes,
                     static_cast<long long>(linear_bytes) - static_cast<long long>(kv_bytes + sc_bytes + swa_ring_.lin_bytes));
    }

    void prepare_kv_append(size_t /*rows*/, int max_new = 0) override {
#ifndef B70_XE_LPG
        if (max_new <= 0) mtp_req_steps_ = mtp_req_drafted_ = mtp_req_accepted_ = mtp_req_tokens_ = 0;
#else
        (void)max_new;
#endif
    }

    void reset() override {
        [](auto& self) {   // a sliced chunk ends here, and its slice no longer writes K/V that is unmapped below
            if constexpr (requires { self.abort_prefill_slot_slice(); }) (void)self.abort_prefill_slot_slice();
        }(*this);
        cur_pos = 0;
#ifndef B70_XE_LPG
        mtp_h_valid_ = false;
        std::fill(slot_mtp_h_valid_.begin(), slot_mtp_h_valid_.end(), uint8_t{0});
        mtp_req_steps_ = mtp_req_drafted_ = mtp_req_accepted_ = mtp_req_tokens_ = 0;
#endif
        wide_slot_len.fill(0);
        wide_slot_floor.fill(0);
        for (auto& spans : slot_pic_spans_) spans.clear();
        swa_ring_.reset();
        for (auto& st : slot_prefix_) st.reset();
        hc.on_reset();
        // TP > 1: every rank back to P2P phase 0 (identical phases on all ranks, also after a peer abort left them
        // apart). Drain first so no reduce still reads the buffers whose phase is being reset.
        if (tp_p2p_req) {
            for (auto& d : devs) d.q.wait();
            auto rewind = [](auto& rk) {
                if (!rk.p2p_partial.bound()) return;
                rk.p2p_partial.reset();
                rk.d_partial = rk.p2p_partial.cur();
            };
            rewind(*this);
            for (auto& pr : peers) rewind(pr);
        }
#if defined(B70_HAS_L0_BCS_INTEROP)
        if (!vmm_groups.empty()) {
            // Issue #231: one drain per VmmGroup (release_all_slots waits on its in-order queue, then unmaps every
            // slot) instead of one drain per mapped slot. Committed markers are cleared FIRST so an unmap that throws
            // never leaves a stale committed prefix. B70_GEMMA4_BATCH_VMM_RESET=0 keeps the per-slot path for A/B.
            const bool batch_vmm_reset = env_flag("B70_GEMMA4_BATCH_VMM_RESET", true);
            if (batch_vmm_reset) {
                vmm_committed.fill(0);
                for (const auto& entry : vmm_groups) entry.second.pool->release_all_slots();
            } else {
                dev.q.wait_and_throw();
                vmm_committed.fill(0);
                for (const auto& entry : vmm_groups) {
                    const auto& group = entry.second;
                    for (int i = 0; i < group.slot_count(wide_slots); ++i) group.pool->release_slot(i);
                }
            }
        }
#endif
        if (swa_ring_.active || vmm_stats_) report_swa_ring_vmm("reset");
    }
    bool set_quality_mode(int mode, int speed_topk, float speed_delta) override {
        if (slice_job_.active) return false;   // its slot may still count 0 rows
        if (!ModelGraph::set_quality_mode(mode, speed_topk, speed_delta)) return false;
        if (q8_kv && mode == static_cast<int>(QualityMode::Lossless)) return false;
        // A wide batch can populate other KV slots while slot zero (cur_pos) is empty.
        if (std::any_of(wide_slot_len.begin(), wide_slot_len.end(), [](int len) { return len != 0; })) return false;
        quality_mode = static_cast<QualityMode>(mode);
        hc.last_prompt_snapshot_len = 0;
        return true;
    }
    int current_pos() const override { return cur_pos; }

    // ---- Wave-10A host prefix cache: K/V of ONLY the KV-owning layers (has_kv; shared-KV layers read
    // layers[kv_source] and are never copied twice), each with its own n_kv_heads x head_dim (256 SWA / 512 full).
    // Full-attention layers save rows [0, pos). SWA layers index the same linear slot_ctx buffer as full attention;
    // Wave-19E (#256, B70_GEMMA4_HC_SWA_TAIL, default 1) saves only their tail rows [row0, pos) with
    // row0 = max(0, pos - swa_window + 1) (swa_snapshot_row0): every later query runs at q_pos >= pos and every SWA
    // reader (GQA flash/XMX, split-K, picture_swa, the MTP drafter at pos0 = P - 1 with win = swa_window - 1) reads
    // only keys >= q_pos - swa_window + 1 >= row0, and a restore always covers a whole entry (never a mid-entry
    // rewind), so the dropped rows are never read again (exact). B70_GEMMA4_HC_SWA_TAIL=0 saves the whole prefix
    // (Wave-10A); the flag is part of the cache key. PLE is computed per token from tok_id + h: there is no
    // recurrent state. VMM K/V rows bounce through d_x; Q8_0 scale buffers are plain allocations.
    // B70_GEMMA4_HC_POISON_OMITTED_SWA=nan|finite (test only, default off) overwrites the unsaved rows [0, row0)
    // after a restore so a gate can prove nothing reads them; B70_HOST_CACHE_STATS=1 prints one line per request.
    enum class SwaPoisonMode : uint8_t { Off = 0, Nan = 1, Finite = 2 };
    static SwaPoisonMode parse_swa_poison_mode(const char* raw) noexcept {
        if (!raw || !*raw) return SwaPoisonMode::Off;
        char buf[16] = {};
        size_t n = 0;
        for (; raw[n] && n + 1 < sizeof(buf); ++n)
            buf[n] = static_cast<char>(std::tolower(static_cast<unsigned char>(raw[n])));
        if (raw[n]) return SwaPoisonMode::Off;   // longer than any accepted word
        auto is = [&](const char* w) noexcept {
            size_t i = 0;
            for (; w[i] && i < n; ++i)
                if (buf[i] != w[i]) return false;
            return w[i] == '\0' && i == n;
        };
        if (is("nan") || is("1") || is("true")) return SwaPoisonMode::Nan;
        if (is("finite")) return SwaPoisonMode::Finite;
        return SwaPoisonMode::Off;   // "0" / "off" / "false" / anything else
    }
    const bool hc_swa_tail = env_flag("B70_GEMMA4_HC_SWA_TAIL", true);
    const bool hc_stats = env_flag("B70_HOST_CACHE_STATS", false);
    const SwaPoisonMode hc_poison_mode = parse_swa_poison_mode(std::getenv("B70_GEMMA4_HC_POISON_OMITTED_SWA"));
    bool hc_swa_logged = false;
    std::vector<uint8_t> hc_poison_data;    // pageable poison source for K/V planes (<= 512 KiB, test mode only)
    std::vector<uint8_t> hc_poison_scale;   // pageable poison source for Q8_0 scale planes (<= 512 KiB)
    // First snapshot row of one layer's K/V for a prefix of `pos` rows. 0 = whole prefix: tail mode off, a full-
    // attention layer, no usable window, or a Q8_0 row that does not start on a 32-element scale block.
    static int swa_snapshot_row0(bool swa_tail_on, bool is_swa, int swa_window, bool q8_kv,
                                 int pos, size_t kv_dim) noexcept {
        if (!swa_tail_on || !is_swa || swa_window < 2 || pos <= 0 || kv_dim == 0) return 0;
        if (q8_kv && (kv_dim % 32u) != 0u) return 0;
        return std::max(0, pos - swa_window + 1);
    }
    hc_glue::GraphHostCache hc;
    // Issue #257 (Wave-23C): bounded host-only side cache (0 B GPU VRAM) of the final prompt token's
    // post-output_norm FP32 hidden row so exact-hit sampled prefills replay LM head + live sampler/schema
    // with evaluated == 0 and greedy exact hits warm-start mtp_->d_h at step 0 without running the trunk.
    bool exact_prefix_h_enabled_ = env_flag("B70_GEMMA4_EXACT_PREFIX_H", true);
    struct ExactPrefixHiddenCache {
        static constexpr size_t kMaxEntries = 256;
        struct Entry {
            HostCacheKey key{};
            std::vector<int32_t> tokens;
            std::vector<float> h_norm;
        };
        std::list<Entry> lru;

        void clear() noexcept { lru.clear(); }
        size_t size() const noexcept { return lru.size(); }

        const std::vector<float>* find(const HostCacheKey& key, const int32_t* tokens, size_t n,
                                       bool touch = false) noexcept {
            const auto it = find_iter(key, tokens, n);
            if (it == lru.end()) return nullptr;
            if (touch && it != lru.begin()) lru.splice(lru.begin(), lru, it);
            return &it->h_norm;
        }

        void touch(const HostCacheKey& key, const int32_t* tokens, size_t n) noexcept {
            (void)find(key, tokens, n, /*touch=*/true);
        }

        void erase(const HostCacheKey& key, const int32_t* tokens, size_t n) noexcept {
            const auto it = find_iter(key, tokens, n);
            if (it != lru.end()) lru.erase(it);
        }

        void put(const HostCacheKey& key, const std::vector<int32_t>& tokens, std::vector<float> h_norm) {
            if (tokens.empty() || h_norm.empty()) return;
            if (const auto it = find_iter(key, tokens.data(), tokens.size()); it != lru.end()) {
                it->h_norm = std::move(h_norm);
                if (it != lru.begin()) lru.splice(lru.begin(), lru, it);
                return;
            }
            Entry entry{key, tokens, std::move(h_norm)};
            while (lru.size() >= kMaxEntries) lru.pop_back();
            lru.push_front(std::move(entry));
        }

    private:
        std::list<Entry>::iterator find_iter(const HostCacheKey& key, const int32_t* tokens, size_t n) noexcept {
            if (!tokens || n == 0) return lru.end();
            for (auto it = lru.begin(); it != lru.end(); ++it) {
                if (it->tokens.size() == n && it->key == key &&
                    std::equal(it->tokens.begin(), it->tokens.end(), tokens)) {
                    return it;
                }
            }
            return lru.end();
        }
    };
    ExactPrefixHiddenCache hc_term_h_;
    // Wave-H1B. Whether the CLI can reach WR (other_models_wide_cache_api.hpp). The pack ABI has no hook for it.
#if !defined(ARCANE_DYNAMIC_PACKS) && !defined(B70_XE_LPG)
    static constexpr bool kWideSlotApi = true;
#else
    static constexpr bool kWideSlotApi = false;
#endif
    // parse_host_cache_env() turns the cache off for several slots, which most graphs cannot restore. This one can, on one card and
    // with linear sliding-window rows.
    int hc_env_slots() const noexcept { return kWideSlotApi && tp == 1 && wide_slots > 1 && !swa_ring_.active ? 1 : wide_slots; }
    // The checksums of the saved K/V (insert_hc_snapshot(), checked_hc_hit()) live further down. A CPU test compiles this part of the
    // graph without them.
    template <class G>
    static const HostCacheEntry* intact_hit(G& g, const HostCacheEntry* hit) {
        if constexpr (requires { g.checked_hc_hit(hit); }) return g.checked_hc_hit(hit);
        else return hit;
    }
    template <class G>
    static void sync_hc_checks(G& g) {
        if constexpr (requires { g.hc_sidecar_; }) {
            if (!g.hc.cache.enabled()) g.hc_sidecar_.clear();
            else std::fprintf(stderr, "[Gemma4] ram_integrity=%d strict=%d (checksums of the saved K/V)\n", int(g.hc_ram_integrity_),
                              int(g.hc_ram_integrity_ && g.hc_ram_strict_));
        }
    }
    void set_serve_mode(bool serve) override {
        if (swa_ring_.active) {   // serving or not: hc_visit() cannot read ring rows
            const HostCacheEnvConfig hcfg = parse_host_cache_env(wide_slots, true);
            if (hcfg.raw_flag == "1" || hcfg.raw_flag == "true" || hcfg.raw_flag == "on") {
                throw std::runtime_error(
                    "Gemma4 host KV cache (B70_HOST_CACHE=1) is not supported with B70_GEMMA4_SWA_KV_RING=1 (the default); "
                    "set B70_GEMMA4_SWA_KV_RING=0 to use it");
            }
            hc.serve_mode = false;
            hc_term_h_.clear();
            sync_hc_checks(*this);
            if (!hc_swa_logged) {
                hc_swa_logged = true;
                // self keeps this method self-contained when CPU tests extract it without kWideSlotApi.
                const auto ring_is_default = [](const auto& self) {
                    if constexpr (requires { self.kWideSlotApi; }) return (self.kWideSlotApi && self.tp == 1) || self.wide_slots == 1;
                    else return self.wide_slots == 1;
                };
                std::fprintf(stderr, "[Gemma4] Host prefix cache disabled while B70_GEMMA4_SWA_KV_RING=1 is active%s\n",
                             ring_is_default(*this) ? " (the default; B70_GEMMA4_SWA_KV_RING=0 brings it back)" : "");
            }
            return;
        }
        hc.serve_mode = serve;
        hc.init("Gemma4", hc_wide_slots());
        sync_hc_checks(*this);
        if (!hc.active(hc_wide_slots()) || swa_ring_.active || !exact_prefix_h_enabled_) {
            hc_term_h_.clear();
        }
        if (hc.active(hc_wide_slots()) && !hc_swa_logged) {
            hc_swa_logged = true;
            std::fprintf(stderr, "[Gemma4] Host prefix cache SWA tail mode: %s (B70_GEMMA4_HC_SWA_TAIL)%s\n",
                         hc_swa_tail ? "on" : "off",
                         hc_poison_mode == SwaPoisonMode::Off ? ""
                         : hc_poison_mode == SwaPoisonMode::Nan ? " poison=nan" : " poison=finite");
        }
    }
    bool supports_host_prefill() const override { return vision_ || hc.active(hc_wide_slots()); }
    int supports_host_cache() const override { return hc.active(hc_wide_slots()) && !swa_ring_.active ? 1 : 0; }
    size_t min_uncommitted_kv_bytes_per_rank(size_t rank = 0) const override {
#if defined(B70_HAS_L0_BCS_INTEROP)
        if (rank != 0 || vmm_groups.empty()) return 0;
        const size_t rows = static_cast<size_t>(std::max(1, std::min(slot_ctx, 256)));
        size_t total = 0;
        for (const auto& [row, group] : vmm_groups) {
            if (!group.pool || group.owners.empty()) continue;
            const size_t page = group.pool->page_size();
            if (row > std::numeric_limits<size_t>::max() / rows) return std::numeric_limits<size_t>::max();
            const size_t raw_plane = row * rows;
            const size_t plane_bytes = page > 0
                ? (raw_plane > std::numeric_limits<size_t>::max() - (page - 1)
                       ? std::numeric_limits<size_t>::max()
                       : ((raw_plane + page - 1) / page) * page)
                : raw_plane;
            const size_t n_planes = group.owners.size() * 2;
            if (n_planes > 0 && plane_bytes > std::numeric_limits<size_t>::max() / n_planes)
                return std::numeric_limits<size_t>::max();
            const size_t grp_bytes = plane_bytes * n_planes;
            if (grp_bytes > std::numeric_limits<size_t>::max() - total) return std::numeric_limits<size_t>::max();
            total += grp_bytes;
        }
        return total;
#else
        return 0;
#endif
    }
    PrefillCacheStats last_prefill_stats() const override { return hc.last; }
    int32_t prefill_tokens(const int32_t* tokens, size_t n, int max_chunk) override {
        [](const auto& self) {
            if constexpr (requires { self.refuse_active_slice(nullptr, 0); }) self.refuse_active_slice(nullptr, 0);
        }(*this);
#ifndef B70_XE_LPG
        // A full prefix hit warms mtp_->d_h from hc_term_h_ when cached; otherwise the first generation step
        // runs plain (that step captures h). forward_chunk re-validates it otherwise.
        mtp_h_valid_ = false;
        drop_slot_mtp_h(0);
        mtp_req_steps_ = mtp_req_drafted_ = mtp_req_accepted_ = mtp_req_tokens_ = 0;
#endif
        hc.last = {};
        if (!hc.active(hc_wide_slots())) hc_term_h_.clear();
        if (n == 0) return -1;
        if (!tokens) throw std::invalid_argument("Null Gemma4 prompt");
        if (n > static_cast<size_t>(slot_ctx - cur_pos)) throw std::out_of_range("Gemma4 context limit exceeded");
        // Validate the entire request before a cache restore or the first asynchronous copy.
        if (first_non_vocab(tokens, n) != n) {
            const int start = cur_pos;
            const int32_t next = forward_multimodal(tokens, n, max_chunk, true);
            hc.last.evaluated = static_cast<size_t>(cur_pos - start);
            if (cancel_requested()) {   // stopped between two parts, or an X during the last one
                set_last_prefill_cancelled(true);
                return -1;
            }
            return next;
        }
        const bool sampling = sampling_active() || json_active();
        if (exact_prefix_h_enabled_ && hc.active(hc_wide_slots()) && cur_pos == 0 && !swa_ring_.active &&
            n >= hc.cache.min_tokens() && cfg.n_embd > 0) {
            const HostCacheKey key = hc_key();
            if (const std::vector<float>* term_h = hc_term_h_.find(key, tokens, n, /*touch=*/false);
                term_h && term_h->size() == static_cast<size_t>(cfg.n_embd)) {
                const HostCacheEntry* hit = hc.cache.find_longest_prefix(
                    key, tokens, n, /*touch=*/false, /*allow_exact_without_next=*/true);
                if (hit && hit->tokens.size() == n) hit = intact_hit(*this, hit);   // null: damaged, and gone from the cache
                if (hit && hit->tokens.size() == n) {
                    hc.last_prompt_snapshot_len = 0;
                    hc_glue::PromptProtectGuard prompt_guard{hc.last_prompt_snapshot_len};
                    const double t0 = now_s();
                    try {
                        hc_glue::restore_snapshot(*this, *hit);
                    } catch (...) {
                        try { reset(); } catch (...) {}
                        throw;
                    }
                    hc.last.restore_ms = (now_s() - t0) * 1e3;
                    hc.last.restored = n;
                    hc.last.evaluated = 0;
                    if (cancel_requested()) {
                        set_last_prefill_cancelled(true);
                        return -1;
                    }
                    // Promote LRU entries only after restore succeeds; next_tok=-1 keeps any cached next_tok.
                    (void)hc.cache.prepare_slot(key, tokens, n, /*needed_bytes=*/1, /*next_tok=*/-1);
                    hc_term_h_.touch(key, tokens, n);
                    const size_t h_bytes = static_cast<size_t>(cfg.n_embd) * sizeof(float);
                    if (!sampling && hit->next_tok >= 0) {
#ifndef B70_XE_LPG
                        if (mtp_) {
                            with_host_cache_copy_batch(dev.q, [&] {
                                dev.q.memcpy(mtp_->d_h, term_h->data(), h_bytes);
                            });
                            mtp_h_valid_ = true;
                            share_serial_mtp_h();
                        }
#endif
                        if (!cancel_requested()) prompt_guard.commit(n);
                        return hit->next_tok;
                    }
                    try {
                        dev.q.memcpy(d_norm, term_h->data(), h_bytes);
                        if (lm_shard && tp > 1) {
                            for (int r = 1; r < tp; ++r) {
                                devs[static_cast<size_t>(r)].q.memcpy(peer(r).d_norm, term_h->data(), h_bytes);
                            }
                        }
                        dev.q.wait_and_throw();
                        if (lm_shard && tp > 1) {
                            for (int r = 1; r < tp; ++r) devs[static_cast<size_t>(r)].q.wait_and_throw();
                        }
                    } catch (...) {
                        for (auto& d : devs) { try { d.q.wait(); } catch (...) {} }
                        try { reset(); } catch (...) {}
                        throw;
                    }
#ifndef B70_XE_LPG
                    if (mtp_) {
                        dev.q.memcpy(mtp_->d_h, d_norm, h_bytes);
                        mtp_h_valid_ = true;
                        share_serial_mtp_h();
                    }
#endif
                    const int32_t tok = score_and_sample_from_d_norm();
                    if (!cancel_requested()) prompt_guard.commit(n);
                    return tok;
                }
                // Drop stale term_h if the matching KV snapshot was evicted from hc.cache.
                hc_term_h_.erase(key, tokens, n);
            }
        }
        const int32_t next = hc_glue::prefill(*this, tokens, n, max_chunk, MAX_PREFILL_CHUNK);
        // The KV may stop short of the prompt, or have no snapshot to pair with: store nothing under this prompt.
        if (last_prefill_cancelled()) return -1;
        if (exact_prefix_h_enabled_ && hc.active(hc_wide_slots()) && hc.hist_ok && !swa_ring_.active &&
            hc.last.evaluated > 0 && cur_pos == static_cast<int>(n) &&
            n >= hc.cache.min_tokens() && hc.hist.size() == n && cfg.n_embd > 0) {
            const HostCacheKey key = hc_key();
            if (sampling) {
                const size_t fallback_prot = hc.last_prompt_snapshot_len;
                hc_glue::PromptProtectGuard post_guard{hc.last_prompt_snapshot_len};
                const double t_keep = now_s();
                bool already_present = false;
                const bool saved = hc_glue::save_snapshot(*this, /*next_tok=*/-1, /*protected_prefix_len=*/0, &already_present);
                if (saved) {
                    hc.last.keep_ms += (now_s() - t_keep) * 1e3;
                    try {
                        std::vector<float> h_norm(static_cast<size_t>(cfg.n_embd));
                        with_host_cache_copy_batch(dev.q, [&] {
                            dev.q.memcpy(h_norm.data(), d_norm, static_cast<size_t>(cfg.n_embd) * sizeof(float));
                        });
                        hc_term_h_.put(key, hc.hist, std::move(h_norm));
                    } catch (...) {
                        try { dev.q.wait(); } catch (...) {}
                        hc_term_h_.erase(key, hc.hist.data(), hc.hist.size());
                    }
                } else {
                    // Never pair this prompt run's hidden row with a pre-existing (e.g. finish_request) KV snapshot.
                    hc_term_h_.erase(key, tokens, n);
                }
                const size_t commit_len = (saved || already_present) ? n : fallback_prot;
                if (!cancel_requested()) post_guard.commit(commit_len);
                return next;
            }
            const HostCacheEntry* exact = hc.cache.find_longest_prefix(
                key, tokens, n, /*touch=*/false, /*allow_exact_without_next=*/false);
            const bool has_exact_kv = (exact && exact->tokens.size() == n);
            if (has_exact_kv) {
                try {
                    std::vector<float> h_norm(static_cast<size_t>(cfg.n_embd));
                    with_host_cache_copy_batch(dev.q, [&] {
                        dev.q.memcpy(h_norm.data(), d_norm, static_cast<size_t>(cfg.n_embd) * sizeof(float));
                    });
                    hc_term_h_.put(key, hc.hist, std::move(h_norm));
                } catch (...) {
                    try { dev.q.wait(); } catch (...) {}
                    hc_term_h_.erase(key, hc.hist.data(), hc.hist.size());
                }
            }
            if (cancel_requested()) hc.last_prompt_snapshot_len = 0;
        } else if (hc.active(hc_wide_slots()) && hc.hist_ok && hc.last.evaluated > 0 && !hc.hist.empty()) {
            // Drop any orphaned term_h matching a continuation / SWA-ring sequence before finish_request() protects its KV.
            hc_term_h_.erase(hc_key(), hc.hist.data(), hc.hist.size());
        }
        return next;
    }
    void finish_request() override {
        double finish_keep_ms = 0.0;
        const size_t prot = hc.last_prompt_snapshot_len;
        if (hc.hist_ok && hc.active(hc_wide_slots())) {
            const auto t0 = std::chrono::steady_clock::now();
            if (hc_glue::save_snapshot(*this, /*next_tok=*/-1, prot)) {
                // Drop any orphaned prompt hidden row before pairing this decode-history KV snapshot with anything.
                hc_term_h_.erase(hc_key(), hc.hist.data(), hc.hist.size());
            }
            finish_keep_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        }
        if (hc_stats && hc.active(hc_wide_slots())) {
            std::fprintf(stderr,
                         "[Gemma4-HC] req_done: pos=%d swa_tail=%d restored=%zu eval=%zu restore_ms=%.2f keep_ms=%.2f "
                         "finish_keep_ms=%.2f entries=%zu used_bytes=%zu max_bytes=%zu hits=%zu misses=%zu "
                         "evictions=%zu skips_oversize=%zu skips_protected=%zu prot_len=%zu\n",
                         cur_pos, hc_swa_tail ? 1 : 0, hc.last.restored, hc.last.evaluated, hc.last.restore_ms,
                         hc.last.keep_ms, finish_keep_ms, hc.cache.entry_count(), hc.cache.used_bytes(),
                         hc.cache.max_bytes(), hc.cache.hits(), hc.cache.misses(), hc.cache.evictions(),
                         hc.cache.skips_oversize(), hc.cache.skips_protected(), prot);
        }
#ifndef B70_XE_LPG
        if (spec_stats_ && mtp_ && mtp_req_steps_ > 0) {
            std::fprintf(stderr, "[Gemma4 MTP] request: steps=%lld drafted=%lld accepted=%lld (%.2f%%) tok/step=%.3f\n",
                         mtp_req_steps_, mtp_req_drafted_, mtp_req_accepted_,
                         100.0 * static_cast<double>(mtp_req_accepted_) / static_cast<double>(std::max(1LL, mtp_req_drafted_)),
                         static_cast<double>(mtp_req_tokens_) / static_cast<double>(mtp_req_steps_));
        }
        mtp_req_steps_ = mtp_req_drafted_ = mtp_req_accepted_ = mtp_req_tokens_ = 0;
#endif
    }
    int hc_wide_slots() const noexcept { return hc_env_slots(); }
    int hc_max_ctx() const noexcept { return slot_ctx; }
    HostCacheKey hc_key() const noexcept {
        auto key = hc_glue::make_key(q8_kv);
        key.quality_mode = static_cast<int>(quality_mode);
        // Tail (1) and whole-prefix (0) snapshots have different layouts: never share entries across the A/B switch.
        key.decode_wire_req = hc_swa_tail ? 1 : 0;
        return key;
    }
    int hc_ranks() const noexcept { return tp; }
    sycl::queue& hc_queue(int r) { return devs[static_cast<size_t>(r)].q; }
    // Rank r's own K/V slices (its kv heads; rank 0 also the whole drafter-shared layers; skipped layers emit none).
    // Sizing, save and restore all go through here, so all three use the same [row0, pos) rows per layer.
    template <class Fn>
    size_t hc_visit(int r, int pos, Fn&& fn) {
        size_t off = 0;
        auto emit = [&](void* p, size_t bytes, bool vmm) {
            if (!p || bytes == 0) return;
            fn(p, off, bytes, vmm);
            off += bytes;
        };
        for (Layer& lw : rank_layers(r)) {
            if (!lw.has_kv || lw.attn_skip) continue;
            if (swa_ring_.active && lw.is_swa)   // [row0, pos) is linear; ring rows are not (Issue #242)
                throw std::runtime_error("Gemma4 host KV cache is not supported with B70_GEMMA4_SWA_KV_RING=1 (the default); "
                                         "set B70_GEMMA4_SWA_KV_RING=0");
            const size_t kv_dim = static_cast<size_t>(lw.n_kv_heads) * static_cast<size_t>(lw.head_dim);
            const int row0 = swa_snapshot_row0(hc_swa_tail, lw.is_swa, cfg.swa_window, q8_kv, pos, kv_dim);
            const size_t rows = static_cast<size_t>(pos - row0);
            const size_t elem_off = static_cast<size_t>(row0) * kv_dim;
            if (!q8_kv) {
                hc_glue::emit_kv(emit, false, rows, kv_dim, lw.k_f16 ? lw.k_f16 + elem_off : nullptr,
                                 lw.v_f16 ? lw.v_f16 + elem_off : nullptr, nullptr, nullptr, nullptr, nullptr);
            } else {
                hc_glue::emit_kv(emit, true, rows, kv_dim, nullptr, nullptr,
                                 lw.k_q8 ? lw.k_q8 + elem_off : nullptr,
                                 lw.k_sc ? lw.k_sc + (elem_off / 32u) : nullptr,
                                 lw.v_q8 ? lw.v_q8 + elem_off : nullptr,
                                 lw.v_sc ? lw.v_sc + (elem_off / 32u) : nullptr);
            }
        }
        return off;
    }
    void hc_copy(int r, bool to_dev, void* dev_ptr, uint8_t* host_ptr, size_t bytes, bool vmm) {
        if (r > 0) {   // TP > 1 ranks hold static K/V (no VMM)
            hc_glue::copy_slice(devs[static_cast<size_t>(r)].q, to_dev, dev_ptr, host_ptr, bytes, false, nullptr, 0);
            return;
        }
#if defined(B70_HAS_L0_BCS_INTEROP)
        const bool use_vmm = vmm && !vmm_groups.empty();
#else
        const bool use_vmm = false;
        (void)vmm;
#endif
        hc_glue::copy_slice(dev.q, to_dev, dev_ptr, host_ptr, bytes, use_vmm, reinterpret_cast<uint8_t*>(d_x),
                            static_cast<size_t>(MAX_PREFILL_CHUNK) * static_cast<size_t>(cfg.n_embd) * sizeof(float));
    }
    void hc_before_restore(int pos) {
        cur_pos = 0;
        wide_slot_len[0] = 0;
        wide_slot_floor[0] = 0;
        slot_prefix_[0].forget();   // the single sequence has a history of its own, hc.hist
#ifndef B70_XE_LPG
        drop_slot_mtp_h(0);
#endif
        ensure_vmm_kv(0, pos);
    }
    void hc_after_restore(int pos) {
        cur_pos = pos;
        wide_slot_len[0] = pos;
        wide_slot_floor[0] = hc_snapshot_floor(pos);
        if (hc_poison_mode != SwaPoisonMode::Off) hc_poison_omitted_swa(pos);
    }
    // wide_slot_floor of a slot that holds a restored snapshot of pos rows: pos if a layer lacks its earlier sliding-window rows.
    int hc_snapshot_floor(int pos) {
        for (const Layer& lw : rank_layers(0)) {
            if (!lw.has_kv || lw.attn_skip) continue;
            const size_t kv_dim = static_cast<size_t>(lw.n_kv_heads) * static_cast<size_t>(lw.head_dim);
            if (swa_snapshot_row0(hc_swa_tail, lw.is_swa, cfg.swa_window, q8_kv, pos, kv_dim) > 0) return pos;
        }
        return 0;
    }

    // ---- Wave-H1B: serve `WR`, and the checksums of every saved prefix (single sequence and slots). The drivers are in dense_graph.hpp.
    bool supports_wide_prefix_cache() const noexcept { return supports_slot_prefill() && hc_env_slots() == 1 && hc.active(1); }
    bool restore_wide_slot_prefix(int slot, const int32_t* tokens, int n, int lcp_hint, int& out_restored, int& out_lcp_target) {
        if (!supports_wide_prefix_cache()) return false;
        if (json_active()) throw std::invalid_argument("Gemma4 JSON output requires a single sequence");
        if (slot < 0 || slot >= wide_slots) throw std::out_of_range("Gemma4 wide prefix: slot out of range");
        if (!tokens || n < 2 || n > slot_ctx || lcp_hint < 0)
            throw std::invalid_argument("Gemma4 wide prefix: 2..ctx tokens and a hint >= 0 required");
        validate_token_ids(tokens, n, cfg.vocab_size);
        refuse_active_slice(&slot, 1);
        wide_prefix::restore(*this, slot, tokens, n, lcp_hint, host_cache_lcp_enabled(), out_restored, out_lcp_target);
        return true;
    }
    // B70_OTHER_RAM_INTEGRITY=0: snapshots are restored unchecked. B70_RAM_INTEGRITY_STRICT=1: a damaged one is an error, not a miss.
    const bool hc_ram_integrity_ = env_flag("B70_OTHER_RAM_INTEGRITY", true);
    const bool hc_ram_strict_ = env_flag("B70_RAM_INTEGRITY_STRICT", false);
    ram_integrity::HostKvChecksumSidecar hc_sidecar_;   // digests of the snapshots in hc.cache
    PrefixLcpTracker prefix_lcp_;                       // prompts seen by WR. Survives reset(), as hc.cache does
    std::array<wide_prefix::SlotState, MAX_WIDE_BATCH> slot_prefix_;   // several slots only

    bool insert_hc_snapshot(HostCacheEntry&& entry, size_t protect = 0) {
        return hc_ram_integrity_ ? ram_integrity::insert_with_digests(hc_sidecar_, hc.cache, std::move(entry), protect)
                                 : hc.cache.insert(std::move(entry), protect);
    }
    // Every hit passes here before its first byte goes to a card. Null: a miss, or a snapshot that changed in memory and is now gone.
    const HostCacheEntry* checked_hc_hit(const HostCacheEntry* hit) {
        if (!hit || !hc_ram_integrity_) return hit;
        return ram_integrity::hit_is_intact(hc_sidecar_, hc.cache, *hit, "gemma4", hc_ram_strict_) ? hit : nullptr;
    }
    // The hooks of namespace wide_prefix.
    void on_serial_restore(const HostCacheEntry&) const noexcept {}
    int slot_rows(int slot) const noexcept { return wide_slot_len[static_cast<size_t>(slot)]; }
    bool save_slot_rows(int slot, const std::vector<int32_t>& ids, int32_t next_tok, size_t protect) {
        // A fork with only the sliding-window tail lacks rows that a whole-prefix snapshot needs. With hc_swa_tail it has all it saves.
        if (!hc_swa_tail && wide_slot_floor[static_cast<size_t>(slot)] > 0) return false;
        if (!hc_glue::save_rows(*this, ids, next_tok, protect, [&](auto&& copy) { with_slot(slot, copy); })) return false;
        // As in finish_request(): the hidden row of a prompt belongs to the K/V that it was computed with.
        hc_term_h_.erase(hc_key(), ids.data(), ids.size());
        return true;
    }
    template <class Fn>
    void with_slot(int slot, Fn&& fn) {
        const SlotView view(*this, slot, 0);
        fn();
    }
    // Whatever the slot held. If the copy fails, the slot is empty.
    void load_slot_snapshot(int slot, const HostCacheEntry& entry) {
        wide_prefix::check_layout(*this, entry);
        const int pos = static_cast<int>(entry.tokens.size());
        ensure_vmm_kv(slot, pos);   // may run out of memory: before the slot changes
        if (slot == 0) {
            hc.invalidate();
            sampling_history.clear();
        }
#ifndef B70_XE_LPG
        mtp_h_valid_ = false;
#endif
        rewind_slot(slot, 0);
        slot_pic_spans_[static_cast<size_t>(slot)].clear();
        slot_prefix_[static_cast<size_t>(slot)].reset();
        with_slot(slot, [&] {
            wide_prefix::copy_to_device(*this, entry);
            if (hc_poison_mode != SwaPoisonMode::Off) hc_poison_omitted_swa(pos);
        });
        wide_slot_len[static_cast<size_t>(slot)] = pos;
        wide_slot_floor[static_cast<size_t>(slot)] = hc_snapshot_floor(pos);
        cur_pos = wide_slot_len[0];
    }
    // Test mode only: fill the unsaved SWA rows [0, row0) of K and V (and both Q8_0 planes) with a deterministic
    // poison so a gate proves nothing reads them. FP16: 0x7e00 (NaN) / 0x7bff (65504). Q8_0: data 0x7f (127) and
    // scale 0x7e00 (NaN) / 0x6008 (516). Pageable sources of <= 512 KiB each, reused chunk by chunk.
    void hc_poison_omitted_swa(int pos) {
        constexpr size_t kStage = 512u * 1024u;
        const bool nan = hc_poison_mode == SwaPoisonMode::Nan;
        auto fill_words = [](std::vector<uint8_t>& buf, uint16_t w) {
            buf.resize(kStage);
            for (size_t i = 0; i + 1 < kStage; i += 2) {
                buf[i] = static_cast<uint8_t>(w & 0xffu);
                buf[i + 1] = static_cast<uint8_t>(w >> 8);
            }
        };
        if (hc_poison_data.empty()) {
            if (q8_kv) hc_poison_data.assign(kStage, static_cast<uint8_t>(0x7fu));
            else       fill_words(hc_poison_data, nan ? uint16_t{0x7e00u} : uint16_t{0x7bffu});
        }
        if (q8_kv && hc_poison_scale.empty()) fill_words(hc_poison_scale, nan ? uint16_t{0x7e00u} : uint16_t{0x6008u});
        for (int r = 0; r < tp; ++r) {
            with_host_cache_copy_batch(hc_queue(r), [&] {
                auto poison = [&](void* dev_ptr, size_t bytes, bool vmm, std::vector<uint8_t>& src) {
                    if (!dev_ptr) return;
                    for (size_t off = 0; off < bytes; off += kStage) {
                        const size_t n = std::min(kStage, bytes - off);
                        hc_copy(r, /*to_dev=*/true, static_cast<uint8_t*>(dev_ptr) + off, src.data(), n, vmm);
                    }
                };
                for (Layer& lw : rank_layers(r)) {
                    if (!lw.has_kv || lw.attn_skip) continue;
                    const size_t kv_dim = static_cast<size_t>(lw.n_kv_heads) * static_cast<size_t>(lw.head_dim);
                    if (swa_ring_.active && lw.is_swa) continue;   // ring rows are not linear; never poison them
                    const int row0 = swa_snapshot_row0(hc_swa_tail, lw.is_swa, cfg.swa_window, q8_kv, pos, kv_dim);
                    if (row0 <= 0) continue;
                    const size_t elems = static_cast<size_t>(row0) * kv_dim;
                    if (!q8_kv) {
                        poison(lw.k_f16, elems * sizeof(sycl::half), true, hc_poison_data);
                        poison(lw.v_f16, elems * sizeof(sycl::half), true, hc_poison_data);
                    } else {
                        poison(lw.k_q8, elems * sizeof(int8_t), true, hc_poison_data);
                        poison(lw.k_sc, (elems / 32u) * sizeof(sycl::half), false, hc_poison_scale);
                        poison(lw.v_q8, elems * sizeof(int8_t), true, hc_poison_data);
                        poison(lw.v_sc, (elems / 32u) * sizeof(sycl::half), false, hc_poison_scale);
                    }
                }
            });
        }
    }

    size_t vmm_physical_bytes() const {
        size_t bytes = 0;
#if defined(B70_HAS_L0_BCS_INTEROP)
        for (const auto& entry : vmm_groups) bytes += entry.second.pool->total_physical_allocated_bytes();
#endif
        return bytes;
    }

    size_t total_vram_bytes() const override {
        size_t bytes = 0;
        for (const auto& d : devs) bytes += d.total_vram_bytes;
        bytes += vmm_physical_bytes();
        return bytes;
    }
    bool supports_wide_batch() const override { return tp == 1; }
    int max_wide_slots() const override { return wide_slots; }
    int slot_ctx_limit() const override { return slot_ctx; }

    int32_t forward_chunk(const int32_t* tokens, int M, bool compute_logits) override {
        if (M <= 0 || !tokens) throw std::invalid_argument("Invalid Gemma4 chunk");
        refuse_active_slice(nullptr, 0);
        if (M > slot_ctx - cur_pos) throw std::runtime_error("Context limit exceeded (" + std::to_string(slot_ctx) + ")");
        if (first_non_vocab(tokens, static_cast<size_t>(M)) != static_cast<size_t>(M))
            return forward_multimodal(tokens, static_cast<size_t>(M), MAX_PREFILL_CHUNK, compute_logits);
        if (M > MAX_PREFILL_CHUNK) throw std::runtime_error("Invalid text chunk size");
        if (cur_pos == 0) wide_slot_floor[0] = 0;
        ProfStep prof_step(this, M == 1 ? prof_decode_ : prof_prefill_, M);
        run_layers(tokens, nullptr, nullptr, M, false, !compute_logits && skip_kv_shared_suffix);
        return finish_chunk(tokens, M, M - 1, compute_logits);
    }

private:
    int32_t score_and_sample_from_d_norm() {
        auto& q = dev.q;
        const bool sampling = sampling_active() || json_active();
        const bool greedy_fused = fused_softcap_argmax && !sampling;
        {
            Gemma4ProfSpan ps(q, active_prof_, "lm_head");
            if (lm_shard) {
                for (int r = 0; r < tp; ++r) shard_lm_head(r, false, 1, !greedy_fused);
            } else {
                project(q, lm_head, d_norm, d_logits, cfg.vocab_size, cfg.n_embd, 1);
                if (!greedy_fused && cfg.final_logit_softcap > 0.0f)
                    launch_logit_softcap(q, d_logits, cfg.vocab_size, cfg.final_logit_softcap);
            }
        }
        Gemma4ProfSpan sample_span(q, active_prof_, "argmax_sample");
        if (sampling) {
            const uint64_t pos = static_cast<uint64_t>(std::max(cur_pos - 1, 0));
            const std::vector<std::vector<int32_t>> hist{sampling_row_history()};
            uint32_t tok = 0;
            const auto ranks = lm_shard
                ? shard_logits(false)
                : std::vector<sampler::RankLogits>{{&q, d_logits, static_cast<uint32_t>(cfg.vocab_size), 0}};
            sample_target_rows_tp(ranks, 1, &pos, hist, &tok);
            return tok == sampler::kNoToken ? (json_active() ? -1 : 0) : static_cast<int32_t>(tok);
        }
        int32_t next_tok = 0;
        if (lm_shard) {
            sharded_argmax(false, 1, &next_tok);
            return next_tok;
        }
        if (fused_softcap_argmax) {
            launch_gemma4_softcap_argmax(q, d_logits, 1, cfg.vocab_size, cfg.final_logit_softcap,
                                         d_argmax_part_vals, d_argmax_part_ids, d_argmax);
        } else {
            launch_argmax(q, d_logits, cfg.vocab_size, d_argmax);
        }
        q.memcpy(&next_tok, d_argmax, sizeof(int32_t));
        q.wait_and_throw();
        return next_tok;
    }

    int32_t finish_chunk(const int32_t* tokens, int M, int last_row, bool compute_logits) {
        cur_pos += M;
        wide_slot_len[0] = cur_pos;
        hc.on_tokens(hc_wide_slots(), tokens, M);
#ifndef B70_XE_LPG
        mtp_h_valid_ = false;
        drop_slot_mtp_h(0);
#endif
        if (!compute_logits) return -1;

        auto& q = dev.q;
        const float* last_x = d_x + static_cast<size_t>(last_row) * cfg.n_embd;
        launch_rmsnorm(q, last_x, output_norm, d_norm, 1, cfg.n_embd, cfg.rms_eps);
        if (lm_shard) {
            // Every rank holds the same post-allreduce d_x; each norms its last row before scoring its vocab shard.
            for (int r = 1; r < tp; ++r) {
                auto& pr = peer(r);
                launch_rmsnorm(devs[static_cast<size_t>(r)].q,
                               pr.d_x + static_cast<size_t>(last_row) * cfg.n_embd,
                               pr.output_norm, pr.d_norm, 1, cfg.n_embd, cfg.rms_eps);
            }
        }
#ifndef B70_XE_LPG
        if (mtp_) {
            // gemma4-assistant h input = the target's post-output_norm hidden row (llama.cpp gemma4.cpp h_nextn).
            q.memcpy(mtp_->d_h, d_norm, static_cast<size_t>(cfg.n_embd) * sizeof(float));
            mtp_h_valid_ = true;
            share_serial_mtp_h();
        }
#endif
        return score_and_sample_from_d_norm();
    }

public:
    void forward_wide_batch(
        const int32_t* tokens, const int32_t* slots, const int32_t* pos_arr, int B, int32_t* out_next_tokens
    ) override {
        forward_wide_batch_masked(tokens, slots, pos_arr, B, nullptr, out_next_tokens);
    }
    // The head runs for every row or for none, so a scored row keeps the bits of W at the same B. -1 for rows that need no logits.
    // B70_WIDE_SKIP_UNUSED_LM=0 always runs it.
    bool supports_wide_mask() const override { return supports_wide_batch(); }
    void forward_wide_batch_masked(
        const int32_t* tokens, const int32_t* slots, const int32_t* pos_arr, int B, const uint8_t* needs_logits,
        int32_t* out_next_tokens
    ) override {
        if (tp > 1) throw std::runtime_error("Gemma4 wide batching runs on one card (TP=" + std::to_string(tp) + ")");
        if (B <= 0 || B > wide_slots || B > MAX_BATCH) throw std::runtime_error("Invalid wide batch size");
        if (!slots || !pos_arr || !out_next_tokens) throw std::invalid_argument("Null Gemma4 wide batch buffer");
        // Between two slices of a chunk (WCS) the other slots may decode: nothing here touches d_slice_x_ or that slot.
        [&](const auto& self) {
            if constexpr (requires { self.refuse_active_slice(slots, B); }) self.refuse_active_slice(slots, B);
        }(*this);
        std::array<bool, MAX_WIDE_BATCH> seen{};
        std::array<int, MAX_WIDE_BATCH> saved_slots{};
        std::array<int, MAX_WIDE_BATCH> saved_pos{};
        std::array<int32_t, MAX_WIDE_BATCH> saved_tok{};
        for (int b = 0; b < B; ++b) {
            const int slot = slots[b];
            if (slot < 0 || slot >= wide_slots) throw std::out_of_range("Gemma4 wide slot out of range");
            if (seen[slot]) throw std::invalid_argument("Duplicate Gemma4 wide slot");
            seen[slot] = true;
            const int pos = pos_arr[b];
            if (pos < 0 || pos >= slot_ctx || pos > wide_slot_len[slot]) {
                throw std::out_of_range("Gemma4 wide position outside valid KV prefix");
            }
            check_slot_floor(slot, pos);
            saved_slots[b] = slot;
            saved_pos[b] = pos;
        }
        validate_token_ids(tokens, B, cfg.vocab_size);  // each wide row is a separate sequence
        std::copy_n(tokens, B, saved_tok.begin());
        hc.invalidate(); // slot-0 KV no longer tracks the single-sequence token history
#ifndef B70_XE_LPG
        mtp_h_valid_ = false;
#endif
        for (int b = 0; b < B; ++b) rewind_slot(saved_slots[b], saved_pos[b]);
        ProfStep prof_step(this, prof_decode_, B);
        // Every row is one serial decode step of its slot, so the layers and the head run on the kernels of M = 1, as in
        // the MTP verify pass. By row count, B >= 4 moves the MoE gate/up of a layer with a Q5_0 down-projection to XMX,
        // and B >= 2 groups the experts of the other layers: both round differently and can flip a greedy token.
        const ::b70::VerifyScope serial_rows(B > 1 && B <= ::b70::kVerifyChunkMax);
#ifdef B70_GEMMA4_HAS_WIDE_MTP
        if (wide_dma_guarded_) {
            // Caller already staged inputs in h_wide_mtp_{tok,slot,pos}_; pass those guarded buffers, not stack copies.
            run_layers(tokens, slots, pos_arr, B, true);
        } else
#endif
        run_layers(saved_tok.data(), saved_slots.data(), saved_pos.data(), B, true);

        auto& q = dev.q;
        static const bool skip_unused = env_flag("B70_WIDE_SKIP_UNUSED_LM", true);
        if (needs_logits && skip_unused && std::none_of(needs_logits, needs_logits + B, [](uint8_t need) { return need != 0; })) {
            q.wait_and_throw();
            for (int b = 0; b < B; ++b) note_wide_row(saved_slots[b], saved_pos[b], saved_tok[b]);
            cur_pos = wide_slot_len[0];
            std::fill_n(out_next_tokens, B, -1);
            return;
        }
        launch_rmsnorm(q, d_x, output_norm, d_norm, B, cfg.n_embd, cfg.rms_eps);
#ifndef B70_XE_LPG
        std::array<int, MAX_WIDE_BATCH> h_slot{}, h_row{};
        int n_h = 0;
        for (int b = 0; b < B; ++b)
            if (!needs_logits || needs_logits[b]) { h_slot[n_h] = saved_slots[b]; h_row[n_h++] = b; }
        copy_slot_mtp_h(d_norm, h_slot.data(), h_row.data(), n_h);
#endif
        {
            Gemma4ProfSpan ps(q, active_prof_, "lm_head");
            project(q, lm_head, d_norm, d_logits, cfg.vocab_size, cfg.n_embd, B);
            if (!fused_softcap_argmax && cfg.final_logit_softcap > 0.0f)
                launch_logit_softcap(q, d_logits, B * cfg.vocab_size, cfg.final_logit_softcap);
        }
        Gemma4ProfSpan sample_span(q, active_prof_, "argmax_sample");
        if (fused_softcap_argmax) {
            launch_gemma4_softcap_argmax(q, d_logits, B, cfg.vocab_size, cfg.final_logit_softcap,
                                         d_argmax_part_vals, d_argmax_part_ids, d_argmax);
        } else {
            launch_argmax_batched(q, d_logits, B, cfg.vocab_size, d_argmax);
        }
        q.memcpy(out_next_tokens, d_argmax, sizeof(int32_t) * B);
        q.wait_and_throw();
        for (int b = 0; needs_logits && b < B; ++b)
            if (!needs_logits[b]) out_next_tokens[b] = -1;
        for (int b = 0; b < B; ++b) note_wide_row(saved_slots[b], saved_pos[b], saved_tok[b]);
#ifndef B70_XE_LPG
        publish_slot_mtp_h(h_slot.data(), n_h);
#endif
        cur_pos = wide_slot_len[0];
    }

    // ---- Wave-P2A: chunked prompts for one wide slot (serve `WC`) and the slot fork (serve `FK`).
    bool supports_slot_prefill() const noexcept override { return tp == 1 && wide_slots > 1; }
    // A prompt chunk of one slot, on the kernels and with the bits of forward_chunk(). Greedy, like W. pos0 is at most the slot's
    // length: an earlier one drops the rows from there on, and 0 starts a new sequence.
    int32_t prefill_slot_chunk(int slot, int pos0, const int32_t* tokens, int M, bool compute_logits) override {
        if (!supports_slot_prefill()) throw std::runtime_error("slot prefill unsupported");
        [](const auto& self) {
            if constexpr (requires { self.refuse_active_slice(nullptr, 0); }) self.refuse_active_slice(nullptr, 0);
        }(*this);
        if (json_active()) throw std::invalid_argument("Gemma4 JSON output requires a single sequence");
        if (slot < 0 || slot >= wide_slots) throw std::out_of_range("Gemma4 slot prefill: slot out of range");
        if (!tokens || M < 1 || M > MAX_PREFILL_CHUNK)
            throw std::invalid_argument("Gemma4 slot prefill: chunks of 1.." + std::to_string(MAX_PREFILL_CHUNK) + " tokens");
        if (pos0 < 0 || pos0 > wide_slot_len[slot] || M > slot_ctx - pos0)
            throw std::out_of_range("Gemma4 slot prefill: position outside the slot or the context");
        check_slot_floor(slot, pos0);
        validate_token_ids(tokens, M, cfg.vocab_size);
        hc.invalidate();
#ifndef B70_XE_LPG
        mtp_h_valid_ = false;
#endif
        wide_prefix::begin_chunk(*this, slot, pos0);
        rewind_slot(slot, pos0);
        if (slot == 0) sampling_history.clear();
        int32_t next = -1;
        {
            ProfStep prof_step(this, M == 1 ? prof_decode_ : prof_prefill_, M);
            const SlotView view(*this, slot, pos0);
            run_layers(tokens, nullptr, nullptr, M, false, !compute_logits && skip_kv_shared_suffix);
            if (compute_logits) {
                launch_rmsnorm(dev.q, d_x + static_cast<size_t>(M - 1) * cfg.n_embd, output_norm, d_norm, 1, cfg.n_embd, cfg.rms_eps);
#ifndef B70_XE_LPG
                const int h_row = 0;
                copy_slot_mtp_h(d_norm, &slot, &h_row, 1);
#endif
                next = score_and_sample_from_d_norm();
            } else {
                dev.q.wait_and_throw();
            }
        }
        wide_slot_len[slot] = pos0 + M;
#ifndef B70_XE_LPG
        if (compute_logits) publish_slot_mtp_h(&slot, 1);
#endif
        cur_pos = wide_slot_len[0];
        // The snapshots take a SlotView of their own, and two of them would shift the pointers twice: only from here on.
        wide_prefix::end_chunk(*this, slot, pos0, tokens, M, compute_logits, next);
        return next;
    }

    // ---- K1 phase 2, serve `WCS` / `WCA`: see other_prefill_slot_slice_step(). prefill_slot_chunk() with a return to the caller every
    // prefill_layer_slice_ layers. Between two calls only slice_job_ (host) and d_slice_x_ (card) carry the chunk: all other buffers
    // are scratch that the next slice writes before it reads, so W / WN / WM / FK / WR may use them for other slots.
    bool supports_prefill_slice() const noexcept {
        return tp == 1 && wide_slots > 1 && !has_ple && !vision_ && d_slice_x_ != nullptr && prefill_layer_slice_ > 0 && dev.q.is_in_order();
    }
    bool has_active_prefill_slice() const noexcept { return slice_job_.active; }
    // Throws, before its caller changes anything, if a sliced chunk is under way in one of these slots. slots == nullptr: in any slot.
    void refuse_active_slice(const int* slots, int n) const {
        if (!slice_job_.active || (slots && std::find(slots, slots + n, slice_job_.slot) == slots + n)) return;
        throw PrefillSliceRefused("Gemma4: slot has an active prefill slice (slot " + std::to_string(slice_job_.slot) + ", layer " +
                                  std::to_string(slice_job_.next_layer) + " of " + std::to_string(slice_job_.layer_limit) + ")");
    }
    bool prefill_slot_slice_step(int slot, int pos0, const int32_t* tokens, int M, bool compute_logits, PrefillSliceStepResult& out) {
        if (!supports_prefill_slice()) return false;
        const auto refuse = [](const std::string& why) { throw PrefillSliceRefused("Gemma4: prefill slice: " + why); };
        if (json_active()) refuse("JSON output requires a single sequence");
        const bool kv_only = !compute_logits && skip_kv_shared_suffix;   // as in prefill_slot_chunk()
        if (!slice_job_.active) {
            if (slot < 0 || slot >= wide_slots) refuse("slot out of range");
            if (!tokens || M < 1 || M > MAX_PREFILL_CHUNK) refuse("chunks of 1.." + std::to_string(MAX_PREFILL_CHUNK) + " tokens");
            if (pos0 < 0 || pos0 > wide_slot_len[slot] || M > slot_ctx - pos0) refuse("position outside the slot or the context");
            std::shared_ptr<SliceTokens> staged;
            try {
                check_slot_floor(slot, pos0);
                if (swa_ring_.active) swa_ring_.check(slot, pos0, M);   // run_layers() checks it too, but after the slot has changed
                validate_token_ids(tokens, M, cfg.vocab_size);
                staged = std::make_shared<SliceTokens>();
            } catch (const std::exception& e) {
                refuse(e.what());
            }
            std::copy_n(tokens, M, staged->begin());
            hc.invalidate();
#ifndef B70_XE_LPG
            mtp_h_valid_ = false;
#endif
            const wide_prefix::SlotState& prefix = slot_prefix_[static_cast<size_t>(slot)];
            slice_job_.lcp_target = prefix.lcp_target;
            slice_job_.lcp_saved = prefix.lcp_saved;
            slice_job_.lcp_armed = prefix.lcp_armed;
            wide_prefix::begin_chunk(*this, slot, pos0);
            rewind_slot(slot, pos0);
            if (slot == 0) sampling_history.clear();
            slice_job_.slot = slot;
            slice_job_.pos0 = pos0;
            slice_job_.M = M;
            slice_job_.compute_logits = compute_logits;
            slice_job_.next_layer = 0;
            slice_job_.layer_limit = kv_only ? n_layer_kv_from_start : cfg.n_layers;   // run_layers() has the same rules for both
            slice_job_.tokens = std::move(staged);
            slice_job_.active = true;
        } else if (slot != slice_job_.slot || pos0 != slice_job_.pos0 || M != slice_job_.M || compute_logits != slice_job_.compute_logits ||
                   (tokens && !std::equal(tokens, tokens + M, slice_job_.tokens->data()))) {
            refuse("the request differs from the active chunk (slot " + std::to_string(slice_job_.slot) + ", pos0 " +
                   std::to_string(slice_job_.pos0) + ", " + std::to_string(slice_job_.M) + " tokens, logits " +
                   std::to_string(int(slice_job_.compute_logits)) + ")");
        }
        const int layer_limit = slice_job_.layer_limit;
        const int l0 = slice_job_.next_layer;
        const int l1 = l0 + std::min(prefill_layer_slice_, layer_limit - l0);
        const bool is_last = l1 == layer_limit;
        int32_t next = -1;
        try {
            ProfStep prof_step(this, M == 1 ? prof_decode_ : prof_prefill_, 0);   // the rows count once, after the last slice
            // For this slice only: a decode step before the next one needs the K/V pointers of slot 0 and its cur_pos.
            const SlotView view(*this, slot, pos0);
            run_layers(slice_job_.tokens->data(), nullptr, nullptr, M, false, kv_only, nullptr, l0, l1,
                       /*load_slice_x=*/l0 > 0, /*save_slice_x=*/!is_last);
            if (is_last && compute_logits) {
                launch_rmsnorm(dev.q, d_x + static_cast<size_t>(M - 1) * cfg.n_embd, output_norm, d_norm, 1, cfg.n_embd, cfg.rms_eps);
#ifndef B70_XE_LPG
                const int h_row = 0;
                copy_slot_mtp_h(d_norm, &slot, &h_row, 1);
#endif
                next = score_and_sample_from_d_norm();
            } else {
                dev.q.wait_and_throw();
            }
            if (is_last) prof_step.tokens = M;
        } catch (...) {
            drop_slice_job();
            throw;
        }
        if (!is_last) {
            slice_job_.next_layer = l1;
            out = {false, -1, l1, layer_limit};
            return true;
        }
        wide_slot_len[slot] = pos0 + M;   // for the snapshots of end_chunk()
#ifndef B70_XE_LPG
        const bool serial_h_valid = mtp_h_valid_;
        if (compute_logits) publish_slot_mtp_h(&slot, 1);
#endif
        cur_pos = wide_slot_len[0];
        try {
            wide_prefix::end_chunk(*this, slot, pos0, slice_job_.tokens->data(), M, compute_logits, next);
        } catch (...) {   // the caller gets no token, so the slot must not count the rows either
#ifndef B70_XE_LPG
            mtp_h_valid_ = serial_h_valid;
#endif
            drop_slice_job();
            throw;
        }
        slice_job_ = {};
        out = {true, next, l1, layer_limit};
        return true;
    }
    // The slot keeps its pos0 rows; whatever the slices wrote after them is stale, as after a failed pass. False: no chunk was under way.
    bool abort_prefill_slot_slice() noexcept {
        if (!slice_job_.active) return false;
        drop_slice_job();
        return true;
    }

    // #242 P0-2, serve `WCB`: prompt chunks of several slots as the rows of one wide pass, at most MAX_PREFILL_CHUNK in all. The
    // kernels are those of W, not of prefill_slot_chunk(), so the K/V may differ from WC's in the last bits. Greedy, like both.
    // Each scored row goes through the head alone, as in WC.
    bool supports_prefill_slots_batch() const noexcept override { return supports_slot_prefill(); }
    void prefill_slots_batch(const SlotPrefillItem* items, int n_items, int32_t* out_next) override {
        // The whole request is checked before any slot changes.
        if (!supports_prefill_slots_batch()) throw std::runtime_error("multi-slot prefill batch unsupported");
        [](const auto& self) {
            if constexpr (requires { self.refuse_active_slice(nullptr, 0); }) self.refuse_active_slice(nullptr, 0);
        }(*this);
        if (json_active()) throw std::invalid_argument("Gemma4 JSON output requires a single sequence");
        if (!items || !out_next) throw std::invalid_argument("Null Gemma4 slot prefill batch buffer");
        if (n_items < 1 || n_items > wide_slots || n_items > MAX_WIDE_BATCH)
            throw std::invalid_argument("Gemma4 slot prefill batch: 1.." + std::to_string(std::min(wide_slots, MAX_WIDE_BATCH)) + " slots");
        std::array<bool, MAX_WIDE_BATCH> seen{};
        int64_t total = 0;
        for (int i = 0; i < n_items; ++i) {
            const SlotPrefillItem& it = items[i];
            if (it.slot < 0 || it.slot >= wide_slots) throw std::out_of_range("Gemma4 slot prefill batch: slot out of range");
            if (seen[it.slot]) throw std::invalid_argument("Gemma4 slot prefill batch: duplicate slot");
            seen[it.slot] = true;
            if (!it.tokens || it.count < 1 || it.count > MAX_PREFILL_CHUNK || (total += it.count) > MAX_PREFILL_CHUNK)
                throw std::invalid_argument("Gemma4 slot prefill batch: 1.." + std::to_string(MAX_PREFILL_CHUNK) + " tokens in all");
            if (it.pos0 < 0 || it.pos0 > wide_slot_len[it.slot] || it.count > slot_ctx - it.pos0)
                throw std::out_of_range("Gemma4 slot prefill batch: position outside the slot or the context");
            check_slot_floor(it.slot, it.pos0);
            if (swa_ring_.active) {
                try {
                    swa_ring_.check(it.slot, it.pos0, it.count);
                } catch (const std::runtime_error& e) {   // as in check_slot_floor(), with the prefix that serve looks for
                    throw std::invalid_argument("Gemma4 SWA ring: slot " + std::to_string(it.slot) + " refused: " + e.what());
                }
            }
            validate_token_ids(it.tokens, it.count, cfg.vocab_size);
            for (int j = 0; has_ple && j < it.count; ++j)
                if (static_cast<int64_t>(it.tokens[j]) >= ple_n_rows)
                    throw std::out_of_range("Gemma4Graph: token id out of range for per_layer_token_embd");
        }

        const int R = static_cast<int>(total);
        std::array<int32_t, MAX_PREFILL_CHUNK> row_tok{};
        std::array<int, MAX_PREFILL_CHUNK> row_slot{}, row_pos{};
        std::array<int, MAX_WIDE_BATCH> end_row{};   // one past the last row of an item
        for (int i = 0, r = 0; i < n_items; ++i) {
            for (int j = 0; j < items[i].count; ++j, ++r) {
                row_tok[r] = items[i].tokens[j];
                row_slot[r] = items[i].slot;
                row_pos[r] = items[i].pos0 + j;
            }
            end_row[i] = r;
        }

        hc.invalidate();
#ifndef B70_XE_LPG
        mtp_h_valid_ = false;
#endif
        for (int i = 0; i < n_items; ++i) {
            wide_prefix::begin_chunk(*this, items[i].slot, items[i].pos0);
            rewind_slot(items[i].slot, items[i].pos0);
            if (items[i].slot == 0) sampling_history.clear();
        }
        std::array<int32_t, MAX_WIDE_BATCH> staged_next{};
        std::fill_n(staged_next.begin(), n_items, -1);
        {
            struct GreedyScope {   // the sampling half of a SlotView, which would shift the K/V pointers as well
                sampler::SamplingParams& live;
                const sampler::SamplingParams saved;
                explicit GreedyScope(sampler::SamplingParams& p) : live(p), saved(p) { live = {}; }
                ~GreedyScope() { live = saved; }
                GreedyScope(const GreedyScope&) = delete;
                GreedyScope& operator=(const GreedyScope&) = delete;
            } greedy(sampling_);
            ProfStep prof_step(this, R == 1 ? prof_decode_ : prof_prefill_, R);
            run_layers(row_tok.data(), row_slot.data(), row_pos.data(), R, /*wide=*/true, /*kv_only=*/false);
            bool scored = false;
            for (int i = 0; i < n_items; ++i) {
                if (!items[i].compute_logits) continue;
                launch_rmsnorm(dev.q, d_x + static_cast<size_t>(end_row[i] - 1) * cfg.n_embd, output_norm, d_norm, 1, cfg.n_embd,
                               cfg.rms_eps);
#ifdef B70_GEMMA4_HAS_WIDE_MTP
                const int h_row = 0;
                copy_slot_mtp_h(d_norm, &items[i].slot, &h_row, 1);
#endif
                staged_next[static_cast<size_t>(i)] = score_and_sample_from_d_norm();   // waits: d_norm and d_logits are free for the next item
                scored = true;
            }
            if (!scored) dev.q.wait_and_throw();
        }
        for (int i = 0; i < n_items; ++i) wide_slot_len[items[i].slot] = items[i].pos0 + items[i].count;
#ifdef B70_GEMMA4_HAS_WIDE_MTP
        for (int i = 0; i < n_items; ++i)
            if (items[i].compute_logits) publish_slot_mtp_h(&items[i].slot, 1);
#endif
        cur_pos = wide_slot_len[0];
        // Every slot has its length before the first snapshot is taken: a SlotView resets cur_pos from slot 0.
        // Publish out_next only after all reads of items[]/tokens[] complete (safe even if out_next aliases inputs).
        for (int i = 0; i < n_items; ++i)
            wide_prefix::end_chunk(*this, items[i].slot, items[i].pos0, items[i].tokens, items[i].count, items[i].compute_logits,
                                   staged_next[static_cast<size_t>(i)]);
        std::copy_n(staged_next.begin(), n_items, out_next);
    }

    // See other_fork_slot_kv(). Only the layers that own K/V are copied: the others read an owner's.
    bool supports_fork_slot_kv() const noexcept {
#if !defined(B70_XE_LPG) && !defined(ARCANE_DYNAMIC_PACKS)
        return tp == 1 && wide_slots > 1 && !swa_ring_.active && fork_kv_on_;
#else
        return false;
#endif
    }
    bool fork_slot_kv(int src_slot, int n_pos, const int* dst_slots, int n_dst, bool copy_swa_tail = true) {
        if (!supports_fork_slot_kv()) return false;
#if !defined(B70_XE_LPG) && !defined(ARCANE_DYNAMIC_PACKS)
        fork_kv::check_args(src_slot, n_pos, dst_slots, n_dst, wide_slots, slot_ctx, wide_slot_len.data());
        refuse_active_slice(&src_slot, 1);
        refuse_active_slice(dst_slots, n_dst);
        // The source may be a fork itself: below its floor, its sliding-window rows are missing.
        int floor = wide_slot_floor[src_slot];
        if (n_pos < floor)
            throw std::invalid_argument("slot fork: slot " + std::to_string(src_slot) + " can be forked at " + std::to_string(floor) +
                                        " positions or more, not at " + std::to_string(n_pos));
        if (!copy_swa_tail && floor > 0)
            throw std::invalid_argument("slot fork: slot " + std::to_string(src_slot) +
                                        " is missing earlier sliding-window rows; cannot copy full prefix");
        for (const auto& [lo, hi] : slot_pic_spans_[static_cast<size_t>(src_slot)]) {
            if (lo < n_pos && n_pos < hi)
                throw std::invalid_argument("slot fork: cannot fork slot " + std::to_string(src_slot) +
                                            " inside image span [" + std::to_string(lo) + ", " + std::to_string(hi) +
                                            ") at " + std::to_string(n_pos));
        }
        std::vector<fork_kv::ForkPlane> planes;
        planes.reserve(static_cast<size_t>(n_layer_kv_from_start) * 4);
        for (const Layer& lw : layers) {
            if (!lw.has_kv) continue;
            const size_t kv_dim = static_cast<size_t>(lw.n_kv_heads) * lw.head_dim;
            const int row0 = swa_snapshot_row0(copy_swa_tail, lw.is_swa, cfg.swa_window, q8_kv, n_pos, kv_dim);
            if (row0 > 0) floor = n_pos;
            auto add = [&](void* base, size_t row_bytes) {
                planes.push_back({base, static_cast<uint32_t>(row_bytes), static_cast<uint64_t>(row_bytes) * slot_ctx,
                                  static_cast<uint32_t>(row0), static_cast<uint32_t>(n_pos - row0)});
            };
            if (!q8_kv) {
                add(lw.k_f16, kv_dim * sizeof(sycl::half));
                add(lw.v_f16, kv_dim * sizeof(sycl::half));
            } else {
                add(lw.k_q8, kv_dim);
                add(lw.v_q8, kv_dim);
                add(lw.k_sc, kv_dim / 32 * sizeof(sycl::half));
                add(lw.v_sc, kv_dim / 32 * sizeof(sycl::half));
            }
        }
        const auto plan = fork_kv::make_plan(planes);
        // d_x holds nothing between two forwards: every one starts by writing it.
        if (fork_kv::scratch_bytes(plan) > static_cast<size_t>(MAX_PREFILL_CHUNK) * cfg.n_embd * sizeof(float))
            throw std::length_error("Gemma4 slot fork: descriptors exceed the scratch");
#if defined(B70_HAS_L0_BCS_INTEROP)
        if (!vmm_groups.empty() && n_pos > vmm_committed[src_slot])
            throw std::invalid_argument("slot fork: the source rows are not mapped");
#endif
        if (!dev.q.is_in_order())
            throw std::invalid_argument("fork_kv::launch requires an in-order queue");
        // Map every destination first. This leaves the rows and lengths of all slots as they are, also if memory runs out.
        for (int i = 0; i < n_dst; ++i) ensure_vmm_kv(dst_slots[i], n_pos);
        // Nothing has changed up to here. A copy that fails leaves the destinations empty.
        hc.invalidate();
#ifndef B70_XE_LPG
        mtp_h_valid_ = false;
#endif
        for (int i = 0; i < n_dst; ++i) {
            rewind_slot(dst_slots[i], 0);
            slot_prefix_[static_cast<size_t>(dst_slots[i])].reset();
            if (dst_slots[i] == 0) sampling_history.clear();
        }
        fork_kv::launch(dev.q, plan, src_slot, dst_slots, n_dst, d_x);
        // The source's hidden row is that of its last position: a shorter fork starts without one.
        // Copy before committing lengths so a throwing copy leaves the rewound destination consistent (P2-7).
        const bool copy_h = slot_mtp_h_ready(src_slot, n_pos);
        if (copy_h) {
            std::array<int, MAX_WIDE_BATCH> h_row{};
            std::fill_n(h_row.begin(), n_dst, src_slot);
            copy_slot_mtp_h(d_wide_mtp_h, dst_slots, h_row.data(), n_dst);
        }
        for (int i = 0; i < n_dst; ++i) {
            wide_slot_len[dst_slots[i]] = n_pos;
            wide_slot_floor[dst_slots[i]] = floor;
            auto& dst_spans = slot_pic_spans_[static_cast<size_t>(dst_slots[i])];
            dst_spans.clear();
            for (const auto& span : slot_pic_spans_[static_cast<size_t>(src_slot)]) {
                if (span.second <= n_pos) dst_spans.push_back(span);
            }
            slot_prefix_[static_cast<size_t>(dst_slots[i])].copy_from(slot_prefix_[static_cast<size_t>(src_slot)], n_pos);
        }
        if (copy_h) publish_slot_mtp_h(dst_slots, n_dst);
        cur_pos = wide_slot_len[0];
        return true;
#else
        (void)src_slot; (void)n_pos; (void)dst_slots; (void)n_dst; (void)copy_swa_tail;
        return false;
#endif
    }

    void attach_vision(const std::string& mmproj) {
        if (vision_) throw std::logic_error("Gemma4: an image encoder is already attached");
        // One card takes any slot count: pictures go through the serial path, which is slot 0. W, WN, WC and WCB refuse their IDs.
        if (tp > 1 && wide_slots != 1) throw std::invalid_argument("gemma4uv image prefill at TP>1 requires --slots 1");
        if (swa_ring_.active)   // picture_swa reads SWA K/V linearly over the whole image
            throw std::invalid_argument("gemma4uv image prefill is not supported with B70_GEMMA4_SWA_KV_RING=1 (the default); "
                                        "set B70_GEMMA4_SWA_KV_RING=0 for --vision");
        if (has_ple) throw std::invalid_argument("gemma4uv requires a Gemma4 target without per-layer embeddings");
        if (cfg.head_dim_swa != 256 || cfg.swa_window <= 0 || cfg.vocab_size > picture_id0)
            throw std::invalid_argument("Unsupported gemma4uv target attention or vocabulary");
        if (!all_queues_in_order()) throw std::runtime_error("gemma4uv requires in-order queues");
        size_t cap = picture_host_cap_;
        if (const char* value = std::getenv("B70_GEMMA4_VISION_HOST_MB"); value && *value) {
            char* end = nullptr;
            const long mb = std::strtol(value, &end, 10);
            if (*end || mb < 16 || mb > 65536) throw std::invalid_argument("B70_GEMMA4_VISION_HOST_MB must be 16..65536");
            cap = size_t(mb) << 20;
        }

        // Before the snapshot: the encoder can use the stash's room, and the rollback below counts allocations by index.
        // Slicing stays off if the attach fails.
        if (d_slice_x_) {
            dev.q.wait_and_throw();
            (void)abort_prefill_slot_slice();   // its residual rows go with the stash
            release_prefill_layer_slice("an image encoder is being attached");
        }
        std::array<size_t, TP_MAX_RANKS> allocations{}, bytes{};
        std::array<float*, TP_MAX_RANKS> hidden{};
        for (int r = 0; r < tp; ++r) {
            allocations[r] = devs[r].allocs.size();
            bytes[r] = devs[r].total_vram_bytes;
        }
        try {
            auto encoder = std::make_unique<gemma4_vision::Encoder>(mmproj, dev, cfg.n_embd);
            const int rows = std::min(slot_ctx, encoder->max_picture_rows());
            for (int r = 0; r < tp; ++r) {
                auto& rank = devs[r];
                rank.allocs.reserve(rank.allocs.size() + 1);
                hidden[r] = rank.alloc_dev<float>(size_t(rows) * cfg.n_embd);
            }
            dev.q.wait_and_throw();
            picture_hidden_ = hidden;
            vision_ = std::move(encoder);
            picture_host_cap_ = cap;
        } catch (...) {
            for (int r = 0; r < tp; ++r) {
                auto& d = devs[r];
                try { d.q.wait(); } catch (...) {}
                while (d.allocs.size() > allocations[r]) {
                    sycl::free(d.allocs.back(), d.ctx);
                    d.allocs.pop_back();
                }
                d.total_vram_bytes = bytes[r];
            }
            throw;
        }
    }

    // ---- K1 phase 1 (B70_PREFILL_LAYER_SLICE=N, default 0 = off): a text prefill chunk runs its layers in slices of N.
    // The residual stream d_x is the only layer-to-layer state of a non-PLE single-card chunk (K/V is persistent, every
    // other buffer is written before it is read within a layer), so it is parked in d_slice_x_ at each slice boundary and
    // loaded back before the next slice. Nothing runs between two slices of such a chunk: the output is bit-identical to N = 0.
    // Phase 2, prefill_slot_slice_step(), returns to the caller at each boundary instead.
    static int parse_prefill_layer_slice(const char* env) {
        if (!env || !*env) return 0;
        int v = 0;
        const char* p = env;
        for (; *p >= '0' && *p <= '9'; ++p) {   // digits only: strtol would also take leading spaces and a sign
            const int digit = *p - '0';
            if (v > (std::numeric_limits<int>::max() - digit) / 10) break;
            v = v * 10 + digit;
        }
        if (*p == '\0') return v;
        std::fprintf(stderr, "[Gemma4] WARN: invalid B70_PREFILL_LAYER_SLICE=\"%s\"; layer slicing stays off\n", env);
        return 0;
    }
    static constexpr size_t kMaxSliceStashBytes = size_t{12} * 1024 * 1024;
    // Bytes of one chunk's residual rows; 0 when they exceed kMaxSliceStashBytes (checked without overflow).
    static constexpr size_t slice_stash_bytes(int n_embd) noexcept {
        constexpr size_t per_embd = static_cast<size_t>(MAX_PREFILL_CHUNK) * sizeof(float);
        if (n_embd <= 0 || static_cast<size_t>(n_embd) > kMaxSliceStashBytes / per_embd) return 0;
        return static_cast<size_t>(n_embd) * per_embd;
    }
    // Constructor only, after the scratch buffers. Without room, or for an ineligible model, slicing stays off.
    void init_prefill_layer_slice() {
        if (prefill_layer_slice_ <= 0) return;   // the default: no allocation, no log line
        const size_t bytes = slice_stash_bytes(cfg.n_embd);
        const size_t lim = dev.vram_limit(), vmm_phys = vmm_physical_bytes();
        const size_t eff_lim = lim > vmm_phys ? lim - vmm_phys : size_t{0};
        std::string why;
        if (tp != 1) why = "needs a single card";
        else if (has_ple) why = "per-layer embeddings are not supported";
        else if (vision_) why = "an image encoder is attached";
        else if (!dev.q.is_in_order()) why = "needs an in-order queue";
        else if (prefill_layer_slice_ >= cfg.n_layers) why = "one slice already holds every layer";
        else if (bytes == 0) why = "the residual stash exceeds 12 MiB";
        else if (!vram_alloc_fits(eff_lim, dev.total_vram_bytes, bytes)) why = "no room for the residual stash";
        else {
            try {
                d_slice_x_ = dev.alloc_dev<float>(bytes / sizeof(float));
            } catch (const std::exception& e) {
                why = std::string("allocation failed: ") + e.what();
            }
        }
        if (d_slice_x_) {
            const int last = cfg.n_layers % prefill_layer_slice_;
            const std::string tail = last ? ", the last one of " + std::to_string(last) : std::string();
            std::fprintf(stderr, "[Gemma4] B70_PREFILL_LAYER_SLICE=%d: text prefill in %d slices of %d layers%s (stash %.2f MiB)\n",
                         prefill_layer_slice_, (cfg.n_layers - 1) / prefill_layer_slice_ + 1, prefill_layer_slice_, tail.c_str(),
                         static_cast<double>(bytes) / (1024.0 * 1024.0));
        } else {
            std::fprintf(stderr, "[Gemma4] B70_PREFILL_LAYER_SLICE=%d: off (%s)\n", prefill_layer_slice_, why.c_str());
        }
    }
    // The queue must be idle. Otherwise the stash lives as long as dev's other buffers and ~DeviceContext frees it; reset()
    // keeps it, since no stashed row outlives one run_layers() call.
    void release_prefill_layer_slice(const char* why) noexcept {
        if (!d_slice_x_) return;
        const auto it = std::find(dev.allocs.begin(), dev.allocs.end(), static_cast<void*>(d_slice_x_));
        d_slice_x_ = nullptr;   // slicing is off from here, also if the free fails and ~DeviceContext has to retry it
        std::fprintf(stderr, "[Gemma4] B70_PREFILL_LAYER_SLICE=%d: off (%s)\n", prefill_layer_slice_, why);
        if (it == dev.allocs.end()) return;
        try { sycl::free(*it, dev.ctx); } catch (...) { return; }
        dev.allocs.erase(it);
        const size_t bytes = slice_stash_bytes(cfg.n_embd);
        dev.total_vram_bytes -= std::min(dev.total_vram_bytes, bytes);
    }

    bool supports_vision() const override { return bool(vision_); }
    size_t vision_vram_bytes() const { return vision_ ? vision_->device_bytes() : 0; }
    int max_picture_rows() const { return vision_ ? std::min(slot_ctx, vision_->max_picture_rows()) : 0; }
    bool is_picture(int32_t id) const noexcept override {
        if (id < picture_id0) return false;
        auto p = pictures_.upper_bound(id);
        if (p == pictures_.begin()) return false;
        --p;
        return id - p->first < p->second.count;
    }

    void add_picture(int key, int w, int h, const std::string& path, std::string& reply) override {
        if (!vision_) throw NoVisionError();
        if (key < 0 || key >= picture_id0 - 1) throw std::invalid_argument("Gemma4 picture key out of range");
        const auto geo = vision_->geometry(w, h);
        if (geo.rows > slot_ctx) throw std::invalid_argument("Gemma4 image exceeds context");
        const size_t bytes = size_t(geo.rows) * cfg.n_embd * sizeof(float);
        if (bytes > picture_host_cap_) throw std::invalid_argument("Gemma4 image exceeds B70_GEMMA4_VISION_HOST_MB");
        auto rgb = gemma4_vision::read_rgb(path, geo.rgb_bytes);
        uint64_t hash = vision_->projector_identity();
        for (uint8_t channel : rgb) hash = (hash ^ channel) * 0x100000001b3ULL;
        auto response = [&](int32_t first, bool cached) {
            char msg[128];
            std::snprintf(msg, sizeof(msg), "@@IMG %d %d %d %.3f%s", key, geo.rows, first,
                          cached ? 0.0 : vision_->last_seconds(), cached ? " cached" : "");
            return std::string(msg);
        };
        for (auto& [first, pic] : pictures_) {
            if (pic.key != key) continue;
            if (pic.hash != hash || pic.w != w || pic.h != h) throw std::invalid_argument("image-id-collision");
            reply = response(first, true);
            pic.used = ++picture_clock_;
            return;
        }
        if (geo.rows > std::numeric_limits<int32_t>::max() - next_picture_id_)
            throw std::runtime_error("Gemma4 picture ID space exhausted");
        Picture pic{key, w, h, geo.rows, hash, picture_clock_ + 1, {}};
        const int count = vision_->encode(rgb.data(), rgb.size(), w, h, pic.rows);
        if (count != pic.count || pic.rows.size() != bytes / sizeof(float))
            throw std::runtime_error("Gemma4 encoder returned an inconsistent row count");
        auto message = response(next_picture_id_, false);
        // Wait before evicting pageable rows from an earlier request. One node owns the complete
        // range, so insertion cannot leave individually addressable partial images on failure.
        for (auto& d : devs) d.q.wait_and_throw();
        pictures_.emplace(next_picture_id_, std::move(pic));
        next_picture_id_ += count;
        ++picture_clock_;
        picture_bytes_ += bytes;
        while (picture_bytes_ > picture_host_cap_) {
            auto victim = std::min_element(pictures_.begin(), pictures_.end(), [](const auto& a, const auto& b) {
                return a.second.used < b.second.used;
            });
            picture_bytes_ -= victim->second.rows.size() * sizeof(float);
            pictures_.erase(victim);
        }
        reply.swap(message);
    }

#ifdef B70_XE_LPG
    void attach_mtp(const std::string&, int) {
        throw std::invalid_argument("Xe-LPG does not support Gemma 4 MTP (--draft)");
    }
    bool supports_mtp() const override { return false; }
    int mtp_draft_count() const override { return 0; }
    bool set_runtime_option(const std::string&, int) override { return false; }
    void decode_step_mtp(int32_t cur_tok, int max_new, std::vector<int32_t>& out_tokens, int* out_drafted = nullptr,
                         int* out_accepted = nullptr, const std::vector<int32_t>* = nullptr) override {
        out_tokens.clear();
        if (out_drafted) *out_drafted = 0;
        if (out_accepted) *out_accepted = 0;
        if (max_new > 0) out_tokens.assign(1, forward_chunk(&cur_tok, 1, true));
    }
#else
    // ---- Wave-12A: official gemma4-assistant MTP drafter (gemma4_mtp.hpp). decode_step_mtp() drafts for the serial
    // sequence, slot 0, and forward_wide_batch_mtp() for several slots at once (B70_GEMMA4_WIDE_MTP=0 turns that off).
    // The drafter starts from the target's hidden row of a slot's last position: mtp_->d_h (mtp_h_valid_) on the serial path,
    // row `slot` of d_wide_mtp_h (slot_mtp_h_valid_) on the wide one. Whatever writes a slot refreshes or drops its row.
    // The drafter reads the target's last SWA and last full-attention K/V, so rollback of rejected drafts is just the slot's
    // length (pure KV). That holds on the SWA ring too: the rejected rows lie less than one verify run (<= 5 rows) past it,
    // and the ring has 256 rows to spare.
    void attach_mtp(const std::string& path, int k) {
        if (k < 0 || k > kMaxMtpDraft)
            throw std::invalid_argument("Gemma-4 MTP: draft depth must be 0..4 (got " + std::to_string(k) + ")");
        if (tp > 1 && wide_slots != 1)
            throw std::invalid_argument("Gemma-4 MTP drafting at TP>1 needs --slots 1 (got " + std::to_string(wide_slots) + ")");
        if (!all_queues_in_order()) throw std::runtime_error("Gemma-4 MTP needs an in-order queue");
        if (tp > 1 && !mtp_kv_rank0)
            throw std::invalid_argument("Gemma-4 MTP at TP>1: the graph was loaded without rank-0 whole drafter K/V layers");
        if (cfg.n_layers < 2) throw std::invalid_argument("Gemma-4 MTP: target has fewer than 2 layers");
        auto view = [&](int l) {
            const Layer& src = layers[layers[l].kv_source];
            Gemma4MtpKvView v;
            v.k_f16 = src.k_f16; v.v_f16 = src.v_f16;
            v.k_q8 = q8_kv ? src.k_q8 : nullptr; v.k_sc = src.k_sc; v.v_q8 = src.v_q8; v.v_sc = src.v_sc;
            v.n_kv_heads = src.n_kv_heads; v.head_dim = src.head_dim; v.is_swa = layers[l].is_swa;
            if (q8_kv ? !(v.k_q8 && v.v_q8 && v.k_sc && v.v_sc) : !(v.k_f16 && v.v_f16))
                throw std::runtime_error("Gemma-4 MTP: shared target KV layer " + std::to_string(l) + " has no K/V");
            return v;
        };
        Gemma4MtpTargetInfo ti;
        ti.n_embd = cfg.n_embd;
        ti.vocab = cfg.vocab_size;
        ti.swa_window = cfg.swa_window;
        ti.swa_ring_cap = swa_ring_.active ? swa_ring_.cap : 0;
        ti.rms_eps = cfg.rms_eps;
        ti.swa_kv = view(cfg.n_layers - 2);
        ti.full_kv = view(cfg.n_layers - 1);
        // TP > 1: when direct GPU P2P barriers are active, auto-enable vocab-sharding of the drafter's 262K-row lm_head
        // across TP cards and merge picks directly over P2P (B70_GEMMA4_MTP_LM_SHARD overrides auto).
        const bool can_mtp_p2p = tp > 1 && tp_p2p_on && allreduce.p2p_gpu_ready && !allreduce.p2p_bf16_storage &&
                                 mtp_p2p_box_off > 0 &&
                                 mtp_p2p_box_off + Gemma4Mtp::kMtpP2pMailboxFloats <= allreduce.p2p_cap;
        mtp_ = std::make_unique<Gemma4Mtp>(dev, path, ti, tp > 1 ? &devs : nullptr, can_mtp_p2p);
        if (can_mtp_p2p && mtp_->shard_tp > 1) {
            Gemma4Mtp::P2pPickBoxes boxes{};
            boxes.n_ranks = tp;
            for (int r = 0; r < tp; ++r) {
                const size_t ri = static_cast<size_t>(r);
                boxes.own_box[ri] = reinterpret_cast<uint32_t*>(allreduce.p2p_own[ri][0] + mtp_p2p_box_off);
                for (int k = 0; k < tp; ++k) {
                    const size_t ki = static_cast<size_t>(k);
                    boxes.peer_box[ri][ki] = reinterpret_cast<uint32_t*>(
                        const_cast<float*>(allreduce.p2p_src[ri][ki][0] + mtp_p2p_box_off));
                }
            }
            mtp_->init_p2p_pick(boxes);
        }
        const size_t rows = static_cast<size_t>(kMaxMtpDraft + 1);
        d_vlogits = dev.alloc_dev<float>(rows * static_cast<size_t>(v_local));
        if (lm_shard)
            for (int r = 1; r < tp; ++r) peer(r).d_vlogits = devs[r].alloc_dev<float>(rows * static_cast<size_t>(v_local));
        d_vids = dev.alloc_dev<int32_t>(rows);
        for (auto& d : devs) d.q.wait_and_throw();
        mtp_k_ = k;
        mtp_h_valid_ = false;
        std::fprintf(stderr, "[Gemma4] spec=gemma4-mtp(k=%d) drafter=%s (assistant n_embd=%d heads=%d ff=%d, "
                             "shared KV: SWA<-L%d full<-L%d, swa_ring_cap=%d, slots=%d, VRAM total %.2f GiB across %d card(s)) "
                             "layout: %s\n",
                     mtp_k_, path.c_str(), mtp_->n_embd, mtp_->n_heads, mtp_->n_ff, cfg.n_layers - 2, cfg.n_layers - 1,
                     mtp_->swa_ring_cap, wide_slots, static_cast<double>(total_vram_bytes()) / (1024.0 * 1024.0 * 1024.0), tp,
                     mtp_->layout_summary().c_str());
        if (tp == 1 && wide_slots > 1) init_wide_mtp();
    }
    // Per-slot hidden rows and the batched drafter's scratch: all of it or, without room, nothing. Then only the serial path drafts.
    void init_wide_mtp() {
        std::string why = wide_mtp_max_batch_ <= 0 ? "B70_GEMMA4_WIDE_MTP_MAX_BATCH=0" : "B70_GEMMA4_WIDE_MTP=0";
        if (wide_mtp_enabled_ && wide_mtp_max_batch_ > 0) {
            const size_t h_floats = static_cast<size_t>(wide_slots) * static_cast<size_t>(cfg.n_embd);
            const size_t bytes = mtp_->wide_scratch_bytes(wide_slots) + h_floats * sizeof(float) + MAX_PREFILL_CHUNK * sizeof(int32_t);
            size_t slm = 0;   // the target's layers run on the drafter's attention kernel too
            bool hd_ok = true;   // serial split-K also takes HD128, the wide kernels do not: other bits
            bool swa_win_ok = true;   // SWA window < 2 collapses effective window to 0 on drafter/target (P1-4)
            bool fd_conflict = false;   // serial M=1 takes FlashDecode on full-attn HD256 with n_heads/4 >= 32 and gqa%4==0 (P1-4)
            for (const Layer& lw : layers) {
                if (lw.head_dim == 256 || lw.head_dim == 512) slm = std::max(slm, gemma4_mtp_wide_attn_slm_bytes(lw.n_heads, lw.head_dim));
                else hd_ok = false;
                if (lw.is_swa && cfg.swa_window < 2) swa_win_ok = false;
                if (lw.head_dim == 256 && !lw.is_swa && lw.n_kv_heads > 0 &&
                    (lw.n_heads % lw.n_kv_heads) == 0 && ((lw.n_heads / lw.n_kv_heads) % 4) == 0 &&
                    (lw.n_heads / 4) >= 32) {
                    fd_conflict = true;
                }
            }
            Gemma4WideAllocMark mark(dev);
            if (!hd_ok) {
                why = "unsupported target head_dim for wide split-K parity";
            } else if (!swa_win_ok) {
                why = "unsupported target SWA window < 2 for wide split-K parity";
            } else if (fd_conflict) {
                why = "unsupported target FlashDecode geometry for wide split-K parity";
            } else if (slm > dev.local_mem_size()) {
                why = "too little local memory";
            } else if (!vram_alloc_fits(dev.vram_limit(), dev.total_vram_bytes, bytes)) {
                why = "no room for " + std::to_string(bytes >> 20) + " MiB of scratch and hidden rows";
            } else {
                try {
                    if (mtp_->init_wide(dev, wide_slots, slot_ctx, &why)) {
                        h_wide_mtp_tok_ = std::make_shared<WideRowInts>();
                        h_wide_mtp_slot_ = std::make_shared<WideRowInts>();
                        h_wide_mtp_pos_ = std::make_shared<WideRowInts>();
                        h_wide_mtp_p_ = std::make_shared<WideRowInts>();
                        h_wide_mtp_target_ = std::make_shared<WideRowInts>();
                        if (has_ple)
                            h_wide_mtp_ple_ = std::make_shared<std::vector<float>>(static_cast<size_t>(MAX_PREFILL_CHUNK) * ple_total_dim);
                        slot_mtp_h_valid_.assign(static_cast<size_t>(wide_slots), 0);
                        d_wide_mtp_p = dev.alloc_dev<int32_t>(MAX_PREFILL_CHUNK);
                        d_wide_mtp_h = dev.alloc_dev<float>(h_floats);
                    }
                } catch (const std::exception& e) {
                    mark.rollback();
                    mtp_->reset_wide();
                    d_wide_mtp_h = nullptr;
                    d_wide_mtp_p = nullptr;
                    h_wide_mtp_tok_.reset();
                    h_wide_mtp_slot_.reset();
                    h_wide_mtp_pos_.reset();
                    h_wide_mtp_p_.reset();
                    h_wide_mtp_target_.reset();
                    h_wide_mtp_ple_.reset();
                    slot_mtp_h_valid_.clear();
                    why = std::string("allocation failed: ") + e.what();
                }
            }
        }
        std::fprintf(stderr, "[Gemma4] MTP drafting for several slots at once (max_batch=%d): %s\n",
                     wide_mtp_max_batch_, d_wide_mtp_h ? "on" : ("off (" + why + ")").c_str());
    }
    bool supports_mtp() const override { return mtp_ && mtp_k_ > 0; }
    int mtp_draft_count() const override { return mtp_ ? mtp_k_ : 0; }
    void set_spec_stats(bool on) override { spec_stats_ = on; }
    bool set_runtime_option(const std::string& key, int val) override {
        if ((key == "mtp" || key == "spec") && mtp_ && val >= 0 && val <= kMaxMtpDraft) {
            mtp_k_ = val;
            return true;
        }
        return false;
    }

    // One speculative step: feed cur_tok (+ k drafts) at cur_pos, commit the target's own tokens. Greedy: exact
    // argmax per verify row (same softcap + argmax as forward_chunk). Sampled: Philox Gumbel-Max per row at
    // abs_pos = cur_pos + m with history + that row's draft ancestors, i.e. the same draw the plain step makes.
    void decode_step_mtp(int32_t cur_tok, int max_new, std::vector<int32_t>& out_tokens, int* out_drafted = nullptr,
                         int* out_accepted = nullptr, const std::vector<int32_t>* stop_ids = nullptr) override {
        [max_new](const auto& self) {   // before the caller's outputs change
            if constexpr (requires { self.refuse_active_slice(nullptr, 0); })
                if (max_new > 0) self.refuse_active_slice(nullptr, 0);
        }(*this);
        if (out_drafted) *out_drafted = 0;
        if (out_accepted) *out_accepted = 0;
        out_tokens.clear();
        if (max_new <= 0) return;
        const int P = cur_pos;
        const long long req_budget = mtp_req_tokens_ + max_new;
        int eff_k = mtp_ ? mtp_k_ : 0;
        if (mtp_budget_cap_ && eff_k > 0) {
            if (req_budget <= 8) eff_k = std::min(eff_k, tp > 1 ? 2 : 1);
            else if (tp == 1 && req_budget <= 32) eff_k = std::min(eff_k, 3);
        }
        int k = std::min({eff_k, max_new - 1, slot_ctx - P - 1});
        if (!mtp_h_valid_ || P <= 0 || k <= 0) {
            out_tokens.assign(1, forward_chunk(&cur_tok, 1, true));   // its own decode prof step
            if (mtp_) { ++mtp_req_steps_; ++mtp_req_tokens_; }
            return;
        }
        validate_token_ids(&cur_tok, 1, cfg.vocab_size);
        int32_t toks[kMaxMtpDraft + 1];
        toks[0] = cur_tok;
        ProfStep prof_step(this, prof_decode_, 1);
        mtp_h_valid_ = false;   // draft() overwrites mtp_->d_h: if this step fails, the next one starts without a hidden row
        drop_slot_mtp_h(0);
        mtp_->draft(dev.q, tok_embd, cur_tok, P, k, toks + 1, active_prof_);
        const int M = 1 + k;

        auto& q = dev.q;
        {
            ::b70::VerifyScope vs;
            validate_token_ids(toks, M, cfg.vocab_size);
            run_layers(toks, nullptr, nullptr, M, false, false);
            launch_rmsnorm(q, d_x, output_norm, d_norm, M, cfg.n_embd, cfg.rms_eps);
            Gemma4ProfSpan ps(q, active_prof_, "lm_head");
            const bool greedy_fused = fused_softcap_argmax && !sampling_active();
            if (lm_shard) {
                for (int r = 0; r < tp; ++r) {
                    if (r > 0) {
                        auto& pr = peer(r);
                        launch_rmsnorm(devs[static_cast<size_t>(r)].q, pr.d_x, pr.output_norm, pr.d_norm, M, cfg.n_embd,
                                       cfg.rms_eps);
                    }
                    shard_lm_head(r, true, M, !greedy_fused);
                }
            } else {
                project(q, lm_head, d_norm, d_vlogits, cfg.vocab_size, cfg.n_embd, M);
                if (!greedy_fused && cfg.final_logit_softcap > 0.0f)
                    launch_logit_softcap(q, d_vlogits, M * cfg.vocab_size, cfg.final_logit_softcap);
            }
        }
        std::optional<Gemma4ProfSpan> sample_span;
        if (active_prof_) sample_span.emplace(q, active_prof_, "argmax_sample");
        int32_t tgt[kMaxMtpDraft + 1];
        if (sampling_active()) {
            uint64_t abs_pos[kMaxMtpDraft + 1];
            std::vector<std::vector<int32_t>> hist(static_cast<size_t>(M));
            for (int m = 0; m < M; ++m) {
                abs_pos[m] = static_cast<uint64_t>(P + m);
                hist[static_cast<size_t>(m)] = sampling_row_history(toks + 1, static_cast<size_t>(m));
            }
            uint32_t picks[kMaxMtpDraft + 1];
            if (lm_shard)
                sampler::sample_rows_tp(shard_logits(true), static_cast<uint32_t>(M), sampling_, abs_pos, hist, picks,
                                        &sampler_scratch_, nullptr, ::b70::sampler_plan());
            else
                sampler::sample_rows_1rank(q, d_vlogits, static_cast<uint32_t>(M), static_cast<uint32_t>(cfg.vocab_size),
                                           sampling_, abs_pos, hist, picks, &sampler_scratch_, ::b70::sampler_plan());
            for (int m = 0; m < M; ++m) tgt[m] = picks[m] == sampler::kNoToken ? 0 : static_cast<int32_t>(picks[m]);
        } else if (lm_shard) {
            sharded_argmax(true, M, tgt);
        } else {
            if (fused_softcap_argmax) {
                launch_gemma4_softcap_argmax(q, d_vlogits, M, cfg.vocab_size, cfg.final_logit_softcap,
                                             d_argmax_part_vals, d_argmax_part_ids, d_vids);
            } else {
                launch_argmax_batched(q, d_vlogits, M, cfg.vocab_size, d_vids);
            }
            q.memcpy(tgt, d_vids, sizeof(int32_t) * static_cast<size_t>(M));
            q.wait_and_throw();
        }
        int acc = 0;
        while (acc < k && toks[1 + acc] == tgt[acc]) ++acc;
        int commit = acc + 1;
        if (stop_ids && !stop_ids->empty()) {
            for (int j = 0; j < commit; ++j) {
                if (std::find(stop_ids->begin(), stop_ids->end(), tgt[j]) != stop_ids->end()) { commit = j + 1; break; }
            }
        }
        out_tokens.assign(tgt, tgt + commit);
        prof_step.tokens = commit;
        // Rows [0, commit) hold cur_tok and the accepted drafts; later K/V rows are stale and get overwritten.
        cur_pos = P + commit;
        wide_slot_len[0] = cur_pos;
        hc.on_tokens(hc_wide_slots(), toks, commit);
        q.memcpy(mtp_->d_h, d_norm + static_cast<size_t>(commit - 1) * cfg.n_embd,
                 static_cast<size_t>(cfg.n_embd) * sizeof(float));
        mtp_h_valid_ = true;
        share_serial_mtp_h();
        if (out_drafted) *out_drafted = k;
        if (out_accepted) *out_accepted = commit - 1;
        ++mtp_req_steps_;
        mtp_req_drafted_ += k;
        mtp_req_accepted_ += commit - 1;
        mtp_req_tokens_ += commit;
    }

    static constexpr int kDefaultWideMtpMaxBatch = 2;
    static int parse_wide_mtp_max_batch(const char* env) {
        if (!env || !*env) return kDefaultWideMtpMaxBatch;
        char* end = nullptr;
        errno = 0;
        const long v = std::strtol(env, &end, 10);
        if (errno == ERANGE || end == env || *end != '\0' || v < 0) {
            std::fprintf(stderr, "[Gemma4] WARN: invalid B70_GEMMA4_WIDE_MTP_MAX_BATCH=\"%s\"; using default %d\n",
                         env, kDefaultWideMtpMaxBatch);
            return kDefaultWideMtpMaxBatch;
        }
        return static_cast<int>(std::min(v, static_cast<long>(MAX_WIDE_BATCH)));
    }

    // Serve `WM`: one speculative step for each of B slots. Row i feeds cur_tokens[i] at pos_arr[i] of slots[i], and
    // out_tokens[i] gets its 1..min(max_new_arr[i], 1 + k_i) next tokens. All of them are the target's own argmax. Greedy, like W.
    // A slot drafts k_i = 0 tokens (a plain row of W) until a scored pass has left its hidden row.
    bool supports_wide_mtp() const override {
        return tp == 1 && wide_slots > 1 && mtp_ != nullptr && mtp_k_ > 0 && wide_mtp_enabled_ && wide_mtp_max_batch_ > 0 &&
               d_wide_mtp_h != nullptr;
    }
    void forward_wide_batch_mtp(const int32_t* cur_tokens, const int32_t* slots, const int32_t* pos_arr,
                                const int32_t* max_new_arr, int B, std::vector<std::vector<int32_t>>& out_tokens,
                                int* out_drafted = nullptr, int* out_accepted = nullptr) override {
        // The whole request is checked before any slot changes, and for a sliced chunk before the caller's counters do.
        [&](const auto& self) {
            if constexpr (requires { self.refuse_active_slice(slots, B); })
                if (slots && B >= 1 && B <= wide_slots) self.refuse_active_slice(slots, B);
        }(*this);
        if (out_drafted) *out_drafted = 0;
        if (out_accepted) *out_accepted = 0;
        if (!supports_wide_mtp()) throw std::logic_error("Gemma4 wide MTP is unavailable");
        if (sampling_active() || json_active()) throw std::invalid_argument("Gemma4 wide MTP is greedy only");
        if (!cur_tokens || !slots || !pos_arr || !max_new_arr) throw std::invalid_argument("Null Gemma4 wide MTP buffer");
        if (B < 1 || B > wide_slots) throw std::invalid_argument("Invalid Gemma4 wide MTP batch size");
        validate_token_ids(cur_tokens, B, cfg.vocab_size);
        // 1 + k rows per slot in one pass: 64 slots draft 3 tokens each.
        int k_cap = std::min({mtp_k_, kMaxMtpDraft, MAX_PREFILL_CHUNK / B - 1});
        // Rejected rows must not reach the ring rows of the live window.
        if (swa_ring_.active) k_cap = std::min(k_cap, std::max(0, swa_ring_.cap - swa_ring_.window));
        // Lossless mode preserves serial-equivalent attention/MoE and guarded WM DMA buffers with drafting disabled.
        if (B > wide_mtp_max_batch_ && quality_mode == QualityMode::Lossless) k_cap = 0;
        std::array<bool, MAX_WIDE_BATCH> seen{};
        std::array<int, MAX_WIDE_BATCH> slot_of{}, pos_of{}, budget{}, depth{}, row0{};
        std::array<int32_t, MAX_WIDE_BATCH> d_slot{}, d_pos0{}, d_tok{}, d_item{};   // the slots that draft
        int n_draft = 0, k_max = 0;
        for (int i = 0; i < B; ++i) {
            const int slot = slots[i], pos = pos_arr[i];
            if (slot < 0 || slot >= wide_slots) throw std::out_of_range("Gemma4 wide MTP: slot out of range");
            if (seen[slot]) throw std::invalid_argument("Gemma4 wide MTP: duplicate slot");
            seen[slot] = true;
            if (pos < 0 || pos >= slot_ctx || pos > wide_slot_len[slot])
                throw std::out_of_range("Gemma4 wide MTP: position outside the slot's rows or the context");
            if (max_new_arr[i] < 1) throw std::invalid_argument("Gemma4 wide MTP: max_new must be >= 1");
            if (pos > 0 && !slot_pic_spans_[static_cast<size_t>(slot)].empty())
                throw std::invalid_argument("Gemma4 wide MTP: slot " + std::to_string(slot) + " holds an image");
            if (has_ple && static_cast<int64_t>(cur_tokens[i]) >= ple_n_rows)
                throw std::out_of_range("Gemma4Graph: token id out of range for per_layer_token_embd");
            check_slot_floor(slot, pos);
            slot_of[i] = slot;
            pos_of[i] = pos;
            budget[i] = max_new_arr[i];
            if (pos > 0 && slot_mtp_h_ready(slot, pos)) depth[i] = std::min({k_cap, budget[i] - 1, slot_ctx - 1 - pos});
            if (depth[i] > 0) {
                d_slot[n_draft] = slot;
                d_pos0[n_draft] = pos;
                d_tok[n_draft] = cur_tokens[i];
                d_item[n_draft++] = i;
                k_max = std::max(k_max, depth[i]);
            }
        }
        if (B > wide_mtp_max_batch_ && quality_mode != QualityMode::Lossless) {
            // Plain W on purpose for Balanced/Speed: drafting needs serial_moe_rows_ = true (groups of 5 rows), which
            // re-reads experts and loses to batched W above the crossover (171 vs 215 tok/s @ B=4, 148 vs 284 @ B=12).
            // All H2D/D2H buffers use the shared WideHostDmaGuard-owned staging buffers (never unguarded stack memory).
            std::vector<std::vector<int32_t>> staged_out(static_cast<size_t>(B), std::vector<int32_t>(1));
            for (auto* h : {&h_wide_mtp_tok_, &h_wide_mtp_slot_, &h_wide_mtp_pos_, &h_wide_mtp_target_})
                if (!*h) *h = std::make_shared<WideRowInts>();
            const std::shared_ptr<WideRowInts> tok_ref = h_wide_mtp_tok_, slot_ref = h_wide_mtp_slot_, pos_ref = h_wide_mtp_pos_;
            WideRowInts &row_tok = *tok_ref, &row_slot = *slot_ref, &row_pos = *pos_ref;
            std::copy_n(cur_tokens, B, row_tok.data());
            std::copy_n(slots, B, row_slot.data());
            std::copy_n(pos_arr, B, row_pos.data());
            WideRowInts& plain_next = *h_wide_mtp_target_;
            struct GuardedDmaScope {
                bool& on;
                explicit GuardedDmaScope(bool& flag) : on(flag) { on = true; }
                ~GuardedDmaScope() { on = false; }
                GuardedDmaScope(const GuardedDmaScope&) = delete;
                GuardedDmaScope& operator=(const GuardedDmaScope&) = delete;
            } guarded_dma(wide_dma_guarded_);
            WideHostDmaGuard next_guard(dev.q, h_wide_mtp_target_, dev.quarantine_ctx_id);
            forward_wide_batch_masked(row_tok.data(), row_slot.data(), row_pos.data(), B, nullptr, plain_next.data());
            next_guard.done();
            for (int i = 0; i < B; ++i) staged_out[static_cast<size_t>(i)][0] = plain_next[static_cast<size_t>(i)];
            out_tokens = std::move(staged_out);
            return;
        }
        for (int i = 0; i < B; ++i) ensure_vmm_kv(slot_of[i], pos_of[i] + depth[i] + 1);   // may run out of memory
        // Null: given up after a failed wait.
        for (auto* h : {&h_wide_mtp_tok_, &h_wide_mtp_slot_, &h_wide_mtp_pos_, &h_wide_mtp_target_})
            if (!*h) *h = std::make_shared<WideRowInts>();

        // The rows of slot i are [row0[i], row0[i] + depth[i]]: its pending token, then its drafts.
        ProfStep prof_step(this, prof_decode_, B);
        auto& q = dev.q;
        std::array<int32_t, MAX_WIDE_BATCH * kMaxMtpDraft> drafts{};
        if (n_draft > 0)
            mtp_->draft_wide(q, tok_embd, d_slot.data(), d_pos0.data(), d_tok.data(), d_wide_mtp_h, n_draft, k_max,
                             drafts.data(), active_prof_);
        // run_layers() guards the members and may give them up; these references keep the rows readable here.
        const std::shared_ptr<WideRowInts> tok_ref = h_wide_mtp_tok_, slot_ref = h_wide_mtp_slot_, pos_ref = h_wide_mtp_pos_;
        WideRowInts &row_tok = *tok_ref, &row_slot = *slot_ref, &row_pos = *pos_ref;
        int R = 0;
        for (int i = 0, d = 0; i < B; ++i) {
            row0[i] = R;
            const int32_t* draft = nullptr;
            if (d < n_draft && d_item[d] == i) draft = drafts.data() + static_cast<size_t>(d++) * k_max;
            for (int j = 0; j <= depth[i]; ++j, ++R) {
                row_tok[R] = j == 0 ? cur_tokens[i] : draft[j - 1];
                row_slot[R] = slot_of[i];
                row_pos[R] = pos_of[i] + j;
            }
        }
        validate_token_ids(row_tok.data(), R, cfg.vocab_size);

        hc.invalidate();   // as in W
        mtp_h_valid_ = false;
        for (int i = 0; i < B; ++i) rewind_slot(slot_of[i], pos_of[i]);
        {
            // Every row is one serial decode step of its slot: the kernels of M = 1, also in the MoE branch.
            const ::b70::VerifyScope serial_rows(R > 1);
            struct SerialMoe {
                bool& on;
                explicit SerialMoe(bool& flag) : on(flag) { on = true; }
                ~SerialMoe() { on = false; }
                SerialMoe(const SerialMoe&) = delete;
                SerialMoe& operator=(const SerialMoe&) = delete;
            } serial_moe(serial_moe_rows_);
            run_layers(row_tok.data(), row_slot.data(), row_pos.data(), R, /*wide=*/true);
            launch_rmsnorm(q, d_x, output_norm, d_norm, R, cfg.n_embd, cfg.rms_eps);
            // Head and argmax by groups of rows, in the larger of the two logits buffers. The embedding has read d_tokens: it
            // takes the picks of all rows.
            const bool few_slots = wide_slots < kMaxMtpDraft + 1;
            float* const L = few_slots ? d_vlogits : d_logits;
            const int step = few_slots ? kMaxMtpDraft + 1 : std::min(wide_slots, ::b70::kVerifyChunkMax);
            for (int off = 0; off < R; off += step) {
                const int n = std::min(step, R - off);
                {
                    Gemma4ProfSpan ps(q, active_prof_, "lm_head");
                    project(q, lm_head, d_norm + static_cast<size_t>(off) * cfg.n_embd, L, cfg.vocab_size, cfg.n_embd, n);
                    if (!fused_softcap_argmax && cfg.final_logit_softcap > 0.0f)
                        launch_logit_softcap(q, L, n * cfg.vocab_size, cfg.final_logit_softcap);
                }
                Gemma4ProfSpan ps(q, active_prof_, "argmax_sample");
                if (fused_softcap_argmax) {
                    launch_gemma4_softcap_argmax(q, L, n, cfg.vocab_size, cfg.final_logit_softcap, d_argmax_part_vals,
                                                 d_argmax_part_ids, d_tokens + off);
                } else {
                    launch_argmax_batched(q, L, n, cfg.vocab_size, d_tokens + off);
                }
            }
            WideHostDmaGuard target_guard(q, h_wide_mtp_target_, dev.quarantine_ctx_id);
            q.memcpy(h_wide_mtp_target_->data(), d_tokens, sizeof(int32_t) * static_cast<size_t>(R));
            q.wait_and_throw();
            target_guard.done();
        }
        const WideRowInts& target = *h_wide_mtp_target_;

        // A slot goes on while the target picks its next draft. Rows after the last one taken are stale and get overwritten.
        // Nothing is committed before the last step that can throw, the copy of the hidden rows.
        std::vector<std::vector<int32_t>> staged_out(static_cast<size_t>(B));
        struct StagedRow { int slot, pos; int32_t tok; };
        std::array<StagedRow, MAX_PREFILL_CHUNK> staged_rows;   // [0, committed)
        std::array<int, MAX_WIDE_BATCH> last_row{};
        int drafted = 0, committed = 0;
        for (int i = 0; i < B; ++i) {
            auto& out = staged_out[static_cast<size_t>(i)];
            for (int j = 0;; ++j) {
                const int r = row0[i] + j;
                out.push_back(target[r]);
                staged_rows[committed++] = {slot_of[i], pos_of[i] + j, row_tok[r]};
                last_row[i] = r;
                if (j == depth[i] || static_cast<int>(out.size()) >= budget[i] || target[r] != row_tok[r + 1]) break;
            }
            drafted += depth[i];
        }
        copy_slot_mtp_h(d_norm, slot_of.data(), last_row.data(), B);
        out_tokens = std::move(staged_out);
        for (int c = 0; c < committed; ++c) note_wide_row(staged_rows[c].slot, staged_rows[c].pos, staged_rows[c].tok);
        publish_slot_mtp_h(slot_of.data(), B);
        cur_pos = wide_slot_len[0];
        prof_step.tokens = committed;
        if (out_drafted) *out_drafted = drafted;
        if (out_accepted) *out_accepted = committed - B;
    }
#endif

    ~Gemma4Graph() override {
        for (auto& d : devs) {
            try { d.q.wait(); } catch (...) {}
        }
        allreduce.release_p2p();   // every queue is drained: no reduce still reads a peer mapping
        if (!prof_on_) return;
        prof_prefill_.report(stderr);
        prof_decode_.report(stderr);
    }

private:
    static constexpr int32_t picture_id0 = int32_t(1) << 30;
    struct Picture {
        int key, w, h, count;
        uint64_t hash, used;
        std::vector<float> rows;
    };
    std::unique_ptr<gemma4_vision::Encoder> vision_;
    std::map<int32_t, Picture> pictures_;  // key is the first row ID; ranges are never recycled
    int32_t next_picture_id_ = picture_id0;
    size_t picture_host_cap_ = size_t(256) << 20;
    size_t picture_bytes_ = 0;
    uint64_t picture_clock_ = 0;
    std::array<float*, TP_MAX_RANKS> picture_hidden_{};
    const int prefill_layer_slice_ = parse_prefill_layer_slice(std::getenv("B70_PREFILL_LAYER_SLICE"));
    float* d_slice_x_ = nullptr;   // [MAX_PREFILL_CHUNK, n_embd]; null while layer slicing is off
    using SliceTokens = std::array<int32_t, MAX_PREFILL_CHUNK>;
    // K1 phase 2: the chunk that prefill_slot_slice_step() has begun. While active, d_slice_x_ holds its rows after next_layer layers.
    struct SliceJob {
        bool active = false;
        int slot = -1;
        int pos0 = 0;
        int M = 0;
        bool compute_logits = false;
        int next_layer = 0;
        int layer_limit = 0;
        std::shared_ptr<SliceTokens> tokens;   // host end of the upload in the first slice, under a WideHostDmaGuard
        // SlotState of the slot before begin_chunk(), for a chunk that is dropped.
        int lcp_target = 0;
        size_t lcp_saved = 0;
        bool lcp_armed = false;
    };
    SliceJob slice_job_;

    // Back to the slot as it was cut at pos0: its length, token history and hidden row, and what the last WR planned for it, so that
    // the chunk can be sent again. Every upload has been waited for by now, or its source is in the quarantine: see run_layers().
    void drop_slice_job() noexcept {
        try { dev.q.wait(); } catch (...) {}
        rewind_slot(slice_job_.slot, slice_job_.pos0);
        wide_prefix::SlotState& prefix = slot_prefix_[static_cast<size_t>(slice_job_.slot)];
        prefix.lcp_target = slice_job_.lcp_target;
        prefix.lcp_saved = slice_job_.lcp_saved;
        prefix.lcp_armed = slice_job_.lcp_armed;
        slice_job_ = {};
    }

    size_t first_non_vocab(const int32_t* tokens, size_t n) const {
        for (size_t i = 0; i < n; ++i)
            if (static_cast<uint32_t>(tokens[i]) >= static_cast<uint32_t>(cfg.vocab_size)) return i;
        return n;
    }
    int32_t forward_multimodal(const int32_t* tokens, size_t n, int max_chunk, bool logits) {
        struct Part { size_t offset; int count; Picture* picture; };
        std::vector<Part> parts;
        const size_t chunk = std::clamp(max_chunk, 1, MAX_PREFILL_CHUNK);
        for (size_t i = 0; i < n;) {
            const size_t text_rows = first_non_vocab(tokens + i, std::min(n - i, chunk));
            if (text_rows) {
                parts.push_back({i, static_cast<int>(text_rows), nullptr});
                i += text_rows;
                continue;
            }
            const auto it = pictures_.find(tokens[i]);
            if (it == pictures_.end()) throw std::out_of_range("Invalid Gemma4 token or image span start: " + std::to_string(tokens[i]));
            Picture& pic = it->second;
            if (size_t(pic.count) > n - i) throw std::invalid_argument("Incomplete Gemma4 image span");
            for (int j = 1; j < pic.count; ++j)
                if (tokens[i + j] != it->first + j) throw std::invalid_argument("Non-contiguous Gemma4 image span");
            parts.push_back({i, pic.count, &pic});
            i += pic.count;
        }
        // Validate every span above before committing KV, restoring a snapshot, or submitting any H2D work.
        hc.invalidate();
        if (cur_pos == 0) slot_pic_spans_[0].clear();
        int32_t next = -1;
        for (const Part& part : parts) {
            if (cancel_requested()) return -1;   // whole parts only; prefill_tokens reports the cancel
            const bool last = logits && part.offset + part.count == n;
            const auto* ids = tokens + part.offset;
            if (!part.picture) {
                next = forward_chunk(ids, part.count, last);
                continue;
            }
            const int pic_pos0 = cur_pos;
            part.picture->used = ++picture_clock_;
            ProfStep prof_step(this, prof_prefill_, part.count);
            run_layers<true>(ids, nullptr, nullptr, part.count, false, !last && skip_kv_shared_suffix, part.picture);
            next = finish_chunk(ids, part.count, (part.count - 1) % MAX_PREFILL_CHUNK, last);
            slot_pic_spans_[0].push_back({pic_pos0, pic_pos0 + part.count});
        }
        return next;
    }

    PeerRank& peer(int r) { return peers[static_cast<size_t>(r - 1)]; }
    std::vector<Layer>& rank_layers(int r) { return r == 0 ? layers : peer(r).layers; }
    // Wave-15J: launches B70_GEMMA4_POST_FUSE removes from one layer per rank (in-order queues): the post-attention
    // rmsnorm + add (1); the dense FFN tail rmsnorm + add (1, unless the Wave-15I PLE fusion already fuses it); the MoE
    // tail rmsnorm_2 + merge add + rmsnorm + add (3); and the layer_output_scale launch on non-PLE layers (1).
    int post_fuse_launches_saved(const Layer& lw) const {
        const int scale = !has_ple && lw.layer_output_scale ? 1 : 0;
        if (lw.is_moe) return 1 + 3 + scale;
        return 1 + (has_ple && ple_fuse && tp == 1 ? 0 : 1) + scale;
    }
    bool all_queues_in_order() const {
        return std::all_of(devs.begin(), devs.end(), [](const DeviceContext& d) { return d.q.is_in_order(); });
    }

    // Member-initialiser helper: opens one DeviceContext per rank (devs is declared before dev).
    DeviceContext& open_devices(const std::vector<int>& cards) {
        if (cards.empty()) throw std::invalid_argument("Gemma4Graph: no GPU card given");
        const auto gpus = enumerate_intel_gpus();
        devs.reserve(cards.size());
        for (size_t i = 0; i < cards.size(); ++i) {
            const int c = cards[i];
            if (c < 0 || c >= static_cast<int>(gpus.size())) {
                throw std::runtime_error("Invalid GPU card index " + std::to_string(c));
            }
            if (std::find(cards.begin(), cards.begin() + static_cast<std::ptrdiff_t>(i), c) != cards.begin() + static_cast<std::ptrdiff_t>(i)) {
                throw std::invalid_argument("Gemma4Graph: GPU card " + std::to_string(c) + " listed twice");
            }
            devs.emplace_back(gpus[c], c);
        }
        apply_vram_caps_from_env(devs);   // B70_VRAM_CAP_MIB, by rank order. Before any sizing or allocation.
        return devs.front();
    }

    // TP > 1 preconditions, checked before any weight upload so a bad topology fails in seconds.
    void validate_tp(const GGUFFile& gguf, int num_slots) const {
        auto fail = [&](const std::string& why) {
            throw std::invalid_argument("Gemma4Graph: TP=" + std::to_string(tp) + " " + why);
        };
        if (tp > TP_MAX_RANKS) fail("exceeds the " + std::to_string(TP_MAX_RANKS) + "-rank allreduce");
        if (num_slots != 1) fail("runs one sequence (--slots 1, got " + std::to_string(num_slots) + ")");
        if (cfg.n_heads % tp != 0) fail("needs n_heads divisible by TP (n_heads=" + std::to_string(cfg.n_heads) + ")");
        const int h_loc = cfg.n_heads / tp;
        const int ff_loc = cfg.n_ff / tp;
        if (cfg.n_ff % tp != 0) fail("needs n_ff divisible by TP (n_ff=" + std::to_string(cfg.n_ff) + ")");
        if (cfg.expert_count > 0 && cfg.expert_count % tp != 0)
            fail("needs expert_count divisible by TP (expert_count=" + std::to_string(cfg.expert_count) + ")");
        if (cfg.n_embd_per_layer > 0)
            fail("does not support per-layer embeddings yet (E2B/E4B, n_embd_per_layer=" +
                 std::to_string(cfg.n_embd_per_layer) + "); use one card");
        for (int l = 0; l < cfg.n_layers; ++l) {
            const int kvh = (l < static_cast<int>(cfg.layer_kv_heads.size())) ? cfg.layer_kv_heads[l] : cfg.n_kv_heads;
            if (kvh <= 0 || (kvh != 1 && kvh % tp != 0) || cfg.n_heads % kvh != 0) {
                fail("needs whole query groups per rank or a single replicated K/V head (layer " + std::to_string(l) + " has " +
                     std::to_string(kvh) + ")");
            }
            const std::string pre = "blk." + std::to_string(l) + ".";
            if (const TensorInfo* wo = gguf.find(pre + "attn_output.weight")) {
                const int hd = (l < static_cast<int>(cfg.layer_is_swa.size()) && cfg.layer_is_swa[l])
                                   ? cfg.head_dim_swa : cfg.head_dim;
                const int q_loc = h_loc * hd;
                const int bl = static_cast<int>(ggml_block_elems(wo->type));
                if (bl > 1 && (q_loc % bl) != 0) {
                    fail("column slice q_loc=" + std::to_string(q_loc) + " is not aligned to quant block " +
                         std::to_string(bl) + " for " + wo->name);
                }
            }
            if (const TensorInfo* wd = gguf.find(pre + "ffn_down.weight")) {
                const int bl = static_cast<int>(ggml_block_elems(wd->type));
                if (bl > 1 && (ff_loc % bl) != 0) {
                    fail("column slice ff_loc=" + std::to_string(ff_loc) + " is not aligned to quant block " +
                         std::to_string(bl) + " for " + wd->name);
                }
            }
        }
    }

    void project(sycl::queue& q, const DevWeight& w, const float* x, float* y, int N, int K, int M) const {
#ifndef B70_XE_LPG
        if (::b70::verify_mode_on() && M > ::b70::kVerifyChunkMax) {   // WM: the kernels below pick by M, up to 8 rows as at M = 1
            for (int off = 0; off < M; off += ::b70::kVerifyChunkMax)
                project(q, w, x + static_cast<size_t>(off) * K, y + static_cast<size_t>(off) * N, N, K,
                        std::min(::b70::kVerifyChunkMax, M - off));
            return;
        }
        if (quality_mode != QualityMode::Lossless && w.N == N && w.K == K) {
            // Gemma passes a complete rank-local weight at every M, including a fused gate/up or vocab shard.
            if (w.type == GGML_Q8_0_P && q8p_dpas_enabled && M <= 8 &&
                q8p_dpas::launch_q8p_dpas_m8(q, w.type, w.ptr, x, y, N, K, M, nullptr, false, nullptr, N, ::b70::prof_emit)) return;
            // VerifyScope selects the same F32 reduction as serial decode. Prefill uses the actual batch size.
            if (w.type == GGML_F32 && dispatch_m(M) >= 2 &&
                f32_smalln::launch_f32_smalln(q, reinterpret_cast<const float*>(w.ptr), x, y, N, K, M)) return;
        }
#endif
#if defined(_WIN32) && defined(B70_XE_LPG) && !defined(B70_SHARED_HOST_ONLY)
        if (quality_mode == QualityMode::Lossless &&
            gemma_xe1::try_project(gemma_tiles, q, w, x, y, N, K, M)) return;
#endif
        if (w.type == GGML_Q5_1) {
            if (w.N != N || w.K != K || w.row_bytes != ggml_row_bytes(GGML_Q5_1, static_cast<uint64_t>(K))) {
                throw std::invalid_argument("Gemma-4 Q5_1 dense projection shape mismatch");
            }
            prof_emit(gemma4_q5_1::launch_gemv(q, w.ptr, x, y, N, K, M));
            return;
        }
        b70::launch_gemm(q, w.type, w.ptr, x, y, N, K, M, nullptr, false, false, false, std::nullopt,
                         kernel_plan::gemv_runtime_plan(), drafter_mode_on());
    }

    // ---- Wave-14A fused dense gate + up ----
    static constexpr bool fusable_gu_type(uint32_t t) noexcept {
        return t == GGML_Q8_0 || t == GGML_Q4_K || t == GGML_Q5_K || t == GGML_Q6_K || t == GGML_BF16;
    }
    // launch_gemm / dispatch_gemv_mr pick their variant (K-split prefill XMX, kpar small-N GEMV, ESIMD decode, rows
    // per sub-group) at N thresholds 512 / 1024 / 2048 / 4096 / 16384. The stacked weight is used only when N = ff
    // and N = 2 * ff land on the same side of every threshold, so each gate / up row keeps the kernel (and the
    // reduction order) it had as a separate weight. 2048 (R = 1 vs R = 2 rows per sub-group) is skipped: Q8_0 is
    // repacked to Q8_0_P, whose R = 1 / R = 2 kernels map lanes to K identically (dispatch_gemv_mr notes the
    // R-dependent lane map for Q6_K_P only). B70_GEMMA4_FUSE_GU=2 bypasses this check (needs an identity gate).
    static constexpr bool fuse_gu_dispatch_safe(int ff) noexcept {
        if (ff <= 0) return false;
        const long long n1 = ff, n2 = 2LL * ff;
        constexpr long long thresholds[] = {513, 1024, 4096, 16384};
        for (long long t : thresholds)
            if ((n1 >= t) != (n2 >= t)) return false;
        return true;
    }
    // GeGLU over [M, 2 * n_ff] rows ([gate | up]); the exact expression of launch_geglu (0-ULP).
    struct Gemma4FusedGegluKernel {
        const float* gu;
        float* out;
        int M;
        int n_ff;
        auto get(sycl::ext::oneapi::experimental::properties_tag) const {
            return sycl::ext::oneapi::experimental::properties{
                sycl::ext::intel::experimental::grf_size<128>,
                sycl::ext::oneapi::experimental::sub_group_size<16>};
        }
        void operator()(sycl::nd_item<1> it) const {
            const int g = static_cast<int>(it.get_global_id(0));
            if (g >= M * n_ff) return;
            const int m = g / n_ff, i = g - m * n_ff;
            const float* row = gu + static_cast<size_t>(m) * (2u * static_cast<size_t>(n_ff));
            float x = row[i];
            constexpr float kSqrt2OverPi = 0.7978845608028654f;
            float gelu = 0.5f * x * (1.0f + sycl::tanh(kSqrt2OverPi * (x + 0.044715f * x * x * x)));
            out[g] = gelu * row[n_ff + i];
        }
    };
    void dense_gate_up_geglu(sycl::queue& q, const Layer& lw, const float* x, float* gate, float* up, float* act,
                             int M) const {
        if (!lw.fused_gu) {
            project(q, lw.wgate, x, gate, lw.n_ff, cfg.n_embd, M);
            project(q, lw.wup, x, up,   lw.n_ff, cfg.n_embd, M);
            launch_geglu(q, gate, up, act, M, lw.n_ff);
            return;
        }
        project(q, lw.wgu, x, gate, 2 * lw.n_ff, cfg.n_embd, M);
        if (M == 1) {   // one row: [gate | up] is exactly launch_geglu's two-pointer layout
            launch_geglu(q, gate, gate + lw.n_ff, act, 1, lw.n_ff);
            return;
        }
        const int total = M * lw.n_ff;
        const int wg = 256;
        const int glob = ((total + wg - 1) / wg) * wg;
        prof_emit(q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(glob), static_cast<size_t>(wg)),
                                 Gemma4FusedGegluKernel{gate, act, M, lw.n_ff}));
    }

    // ---- Wave-14A vocab-sharded lm_head (lm_shard) ----
    // Rank r's shard GEMV (+ optional softcap) from its d_norm rows into d_logits [1, v_local] or d_vlogits [M, v_local].
    void shard_lm_head(int r, bool verify, int M, bool apply_softcap = true) {
        auto& rq = devs[static_cast<size_t>(r)].q;
        const DevWeight& w = r == 0 ? lm_head : peer(r).lm_head;
        const float* xn = r == 0 ? d_norm : peer(r).d_norm;
        float* L = shard_logits_ptr(r, verify);
        project(rq, w, xn, L, v_local, cfg.n_embd, M);
        if (apply_softcap && cfg.final_logit_softcap > 0.0f)
            launch_logit_softcap(rq, L, M * v_local, cfg.final_logit_softcap);
    }
    float* shard_logits_ptr(int r, bool verify) {
        if (r == 0) return verify ? d_vlogits : d_logits;
        auto& pr = peer(r);
        return verify ? pr.d_vlogits : pr.d_logits;
    }
    std::vector<sampler::RankLogits> shard_logits(bool verify) {
        std::vector<sampler::RankLogits> rl;
        rl.reserve(static_cast<size_t>(tp));
        for (int r = 0; r < tp; ++r)
            rl.push_back(sampler::RankLogits{&devs[static_cast<size_t>(r)].q, shard_logits_ptr(r, verify),
                                             static_cast<uint32_t>(v_local), static_cast<uint32_t>(r * v_local)});
        return rl;
    }
    // Greedy over the vocab shards: each rank runs the argmax kernel on its rows (lowest id among equal maxima) and
    // reads that logit back; the host keeps the lowest rank among equal maxima, i.e. the lowest global id, which is
    // the full-vocabulary result. A NaN shard maximum (an all-NaN shard) never wins.
    struct Gemma4LogitGatherKernel {
        const float* L;
        const int32_t* pid;
        float* pval;
        size_t V;
        int B;
        auto get(sycl::ext::oneapi::experimental::properties_tag) const {
            return sycl::ext::oneapi::experimental::properties{
                sycl::ext::intel::experimental::grf_size<128>,
                sycl::ext::oneapi::experimental::sub_group_size<16>};
        }
        void operator()(sycl::nd_item<1> it) const {
            const int b = static_cast<int>(it.get_global_id(0));
            if (b < B) {
                const int32_t idx = pid[b];
                const size_t clamped = (idx >= 0 && static_cast<size_t>(idx) < V) ? static_cast<size_t>(idx) : 0u;
                pval[b] = L[static_cast<size_t>(b) * V + clamped];
            }
        }
    };
    void sharded_argmax(bool verify, int B, int32_t* out) {
        if (B <= 0 || B > kMaxMtpDraft + 1) throw std::runtime_error("Gemma4: bad sharded argmax rows");
        if (v_local <= 0) throw std::runtime_error("Gemma4: invalid sharded vocab size");
        if (tp > TP_MAX_RANKS) throw std::runtime_error("Gemma4: sharded argmax rank count");
        int32_t ids[TP_MAX_RANKS][kMaxMtpDraft + 1];
        float vals[TP_MAX_RANKS][kMaxMtpDraft + 1];
        for (int r = 0; r < tp; ++r) {
            auto& q = devs[static_cast<size_t>(r)].q;
            if (!q.is_in_order()) throw std::runtime_error("Gemma4: sharded_argmax requires an in-order SYCL queue");
            int32_t* pid = r == 0 ? d_pick_ids : peer(r).d_pick_ids;
            float* pval = r == 0 ? d_pick_vals : peer(r).d_pick_vals;
            const float* L = shard_logits_ptr(r, verify);
            if (fused_softcap_argmax) {
                float* part_vals = (r == 0) ? d_argmax_part_vals : peer(r).d_argmax_part_vals;
                int32_t* part_ids = (r == 0) ? d_argmax_part_ids : peer(r).d_argmax_part_ids;
                launch_gemma4_softcap_argmax(q, L, B, v_local, cfg.final_logit_softcap,
                                             part_vals, part_ids, pid, pval);
            } else {
                launch_argmax_batched(q, L, B, v_local, pid);
                q.parallel_for(sycl::nd_range<1>(16, 16),
                               Gemma4LogitGatherKernel{L, pid, pval, static_cast<size_t>(v_local), B});
            }
            q.memcpy(ids[r], pid, sizeof(int32_t) * static_cast<size_t>(B));
            q.memcpy(vals[r], pval, sizeof(float) * static_cast<size_t>(B));
        }
        for (int r = 0; r < tp; ++r) devs[static_cast<size_t>(r)].q.wait_and_throw();
        for (int b = 0; b < B; ++b) {
            int best = 0;
            for (int r = 1; r < tp; ++r) {
                const float v = vals[r][b], bv = vals[best][b];
                if (v > bv || (std::isnan(bv) && !std::isnan(v))) best = r;
            }
            out[b] = ids[best][b] + best * v_local;
        }
    }

    struct Gemma4RebaseExpertIdsKernel {
        const int32_t* ids;
        int32_t* out;
        int n;
        int e_lo;
        auto get(sycl::ext::oneapi::experimental::properties_tag) const {
            return sycl::ext::oneapi::experimental::properties{
                sycl::ext::intel::experimental::grf_size<128>,
                sycl::ext::oneapi::experimental::sub_group_size<16>};
        }
        void operator()(sycl::nd_item<1> it) const {
            const int i = static_cast<int>(it.get_global_id(0));
            if (i < n) out[i] = ids[i] - e_lo;
        }
    };

    struct Gemma4ZeroF32Kernel {
        float* out;
        size_t n;
        auto get(sycl::ext::oneapi::experimental::properties_tag) const {
            return sycl::ext::oneapi::experimental::properties{
                sycl::ext::intel::experimental::grf_size<128>,
                sycl::ext::oneapi::experimental::sub_group_size<16>};
        }
        void operator()(sycl::nd_item<1> it) const {
            const size_t i = it.get_global_id(0);
            if (i < n) out[i] = 0.0f;
        }
    };

    static void launch_zero_f32(sycl::queue& q, float* out, size_t n) {
        if (n == 0) return;
        const size_t wg = 256;
        const size_t glob = ((n + wg - 1u) / wg) * wg;
        q.parallel_for(sycl::nd_range<1>(glob, wg), Gemma4ZeroF32Kernel{out, n});
    }

    // TP > 1 ESIMD MoE: global expert ids -> this rank's local ids (foreign experts go negative, i.e. outside the
    // kernel's unsigned [0, E_loc) range, and contribute nothing).
    static void launch_rebase_expert_ids(sycl::queue& q, const int32_t* ids, int32_t* out, int n, int e_lo) {
        if (n <= 0) return;
        if (!q.is_in_order()) throw std::runtime_error("Gemma4Graph: launch_rebase_expert_ids requires an in-order queue");
        const size_t wg = 16;
        const size_t glob = ((static_cast<size_t>(n) + wg - 1u) / wg) * wg;
        q.parallel_for(sycl::nd_range<1>(glob, wg), Gemma4RebaseExpertIdsKernel{ids, out, n, e_lo});
    }

    // ---- Wave-12B B70_PROF=1 buckets (Qwen4Graph-style ProfAccum; nothing is recorded when B70_PROF is unset) ----
    const bool prof_on_ = b70_prof_enabled();
    ProfAccum prof_prefill_{"gemma4_prefill", prof_on_};
    ProfAccum prof_decode_{"gemma4_decode", prof_on_};
    ProfAccum* active_prof_ = nullptr;   // set for one forward / MTP step; run_layers and the drafter read it
#if !defined(B70_XE_LPG) && !defined(ARCANE_DYNAMIC_PACKS)
    const bool fork_kv_on_ = env_flag("B70_OTHER_FORK_KV", true);   // 0: no fork_kv=1 in @@CAP, and FK is refused
#endif
    int kv_slot_ = 0;   // whose K/V the serial path maps and writes; not 0 only in a SlotView
    // K/V rows from one slot to the next in the planes of a layer.
    int kv_slot_rows(const Layer& lw) const noexcept { return swa_ring_.active && lw.is_swa ? swa_ring_.rows() : slot_ctx; }
    // Whether launch_gqa_attn_impl runs one SWA row on the generic kernel, whose bits launch_gqa_attn_ring repeats, for any window
    // length. From 128 keys on it normally runs split-K instead, which adds up in another order.
    bool ring_serial_is_generic(int head_dim) const noexcept {
#ifdef B70_XE_LPG
        (void)head_dim;
        return true;
#else
        const bool splitk = q8_kv ? kernel_plan::ops_dispatch_plan<true>().splitk : kernel_plan::ops_dispatch_plan<false>().splitk;
        return !splitk || swa_ring_.window < 128 || !detail::gqa_splitk_supported_hd(head_dim);
#endif
    }
    // Test only (B70_GEMMA4_SWA_RING_POISON_OLD): poisons the rows of a slot outside the live window of a call, between the write
    // of this layer and every attention that reads it. slot_row0: first row of the slot in the layer's planes.
    void poison_swa_ring(sycl::queue& q, const Layer& kv, size_t slot_row0, int pos0, int M) const {
        if (swa_ring_.poison == b70::gemma4_ring::PoisonOld::Off) return;
        const int kv_dim = kv.n_kv_heads * kv.head_dim;
        const size_t off = slot_row0 * static_cast<size_t>(kv_dim), sc = off / 32;
        if (!q8_kv) b70::gemma4_ring::native::launch_poison(q, swa_ring_.poison, false, kv.k_f16 + off, kv.v_f16 + off, nullptr, nullptr,
                                                            pos0, M, swa_ring_.window, swa_ring_.cap, kv_dim);
        else        b70::gemma4_ring::native::launch_poison(q, swa_ring_.poison, true, kv.k_q8 + off, kv.v_q8 + off, kv.k_sc + sc,
                                                            kv.v_sc + sc, pos0, M, swa_ring_.window, swa_ring_.cap, kv_dim);
    }

    void check_slot_floor(int slot, int pos) const {
        if (pos != 0 && pos < wide_slot_floor[slot])
            throw std::out_of_range("Gemma4 slot " + std::to_string(slot) + " was forked at " + std::to_string(wide_slot_floor[slot]) +
                                    " positions: it can restart at 0, not rewind to " + std::to_string(pos));
        for (const auto& [lo, hi] : slot_pic_spans_[static_cast<size_t>(slot)]) {
            if (lo < pos && pos < hi)
                throw std::out_of_range("Gemma4 slot " + std::to_string(slot) + " cannot rewind inside image span [" +
                                        std::to_string(lo) + ", " + std::to_string(hi) + ") at pos " + std::to_string(pos));
        }
        if (!swa_ring_.active) return;
        // Before anything changes: are the window's ring rows still there? If not, the request is refused (invalid_argument: serve
        // answers "@@ERR bad_wide_args") and every slot stays usable. The same check inside a pass stays a runtime_error.
        try {
            swa_ring_.check(slot, pos, 1);
        } catch (const std::runtime_error& e) {
            throw std::invalid_argument(e.what());
        }
    }
    // Before a pass writes rows of the slot from pos on. If the pass fails, the slot still holds the rows before pos.
    void rewind_slot(int slot, int pos) noexcept {
        wide_slot_len[slot] = pos;
#ifdef B70_GEMMA4_HAS_WIDE_MTP
        drop_slot_mtp_h(slot);
#endif
        swa_ring_.rewind_slot(slot, pos);
        if (pos == 0) {
            wide_slot_floor[slot] = 0;
            slot_pic_spans_[static_cast<size_t>(slot)].clear();
        } else {
            auto& spans = slot_pic_spans_[static_cast<size_t>(slot)];
            spans.erase(std::remove_if(spans.begin(), spans.end(),
                                       [pos](const std::pair<int, int>& s) { return s.second > pos; }),
                        spans.end());
        }
        // Forget the tokens of the dropped rows, also if the pass fails and the serial path, which does not report its tokens here, goes on.
        slot_prefix_[static_cast<size_t>(slot)].write(pos, nullptr, 0);
        if (slot == 0) cur_pos = pos;
    }

    // fn(first row, rows) for each stretch of a wide batch with one slot and consecutive positions: a row of W, or a chunk of WCB.
    template <class Fn>
    static void for_each_wide_run(const int32_t* slots, const int32_t* pos_arr, int M, Fn&& fn) {
        for (int m = 0, n = 0; m < M; m += n) {
            for (n = 1; m + n < M && slots[m + n] == slots[m] && pos_arr[m + n] == pos_arr[m] + n; ++n) {}
            fn(m, n);
        }
    }

    // W has written the row at pos of the slot.
    void note_wide_row(int slot, int pos, int32_t token) noexcept {
        wide_slot_len[slot] = pos + 1;
        slot_prefix_[static_cast<size_t>(slot)].write(pos, &token, 1);
    }

    // While it lives, the serial path (TP = 1) works on one slot at pos, greedily: K/V pointers at that slot's rows (kernels capture
    // them at launch). The slots of a paged K/V plane are slot_ctx rows apart as well, see init_vmm_kv(); those of a ring
    // plane are ring rows apart. Layers of the shared suffix own no K/V: they read their owner's shifted pointers.
    struct SlotView {
        Gemma4Graph& g;
        const std::ptrdiff_t slot_;
        const sampler::SamplingParams sampling;
        SlotView(Gemma4Graph& graph, int slot, int pos)
            : g(graph), slot_(slot), sampling(graph.sampling_) {
            shift(slot_);
            g.kv_slot_ = slot;
            g.cur_pos = pos;
            g.sampling_ = {};
        }
        ~SlotView() {
            shift(-slot_);
            g.kv_slot_ = 0;
            g.cur_pos = g.wide_slot_len[0];
            g.sampling_ = sampling;
        }
        SlotView(const SlotView&) = delete;
        SlotView& operator=(const SlotView&) = delete;

    private:
        void shift(std::ptrdiff_t slots) noexcept {
            for (Layer& lw : g.layers) {
                const std::ptrdiff_t n = slots * g.kv_slot_rows(lw);
                const std::ptrdiff_t values = n * lw.n_kv_heads * lw.head_dim, scales = values / 32;
                if (lw.k_f16) lw.k_f16 += values;
                if (lw.v_f16) lw.v_f16 += values;
                if (lw.k_q8) lw.k_q8 += values;
                if (lw.v_q8) lw.v_q8 += values;
                if (lw.k_sc) lw.k_sc += scales;
                if (lw.v_sc) lw.v_sc += scales;
            }
        }
    };

    struct ProfStep {
        Gemma4Graph* g = nullptr;
        ProfAccum* acc = nullptr;
        int tokens = 1;
        std::chrono::steady_clock::time_point t0{};
        ProfStep(Gemma4Graph* gg, ProfAccum& a, int toks) : g(gg), tokens(toks) {
            if (!a.on || gg->active_prof_) return;   // a nested forward (MTP fallback) joins the outer step
            acc = &a;
            gg->active_prof_ = acc;
            t0 = std::chrono::steady_clock::now();
        }
        ~ProfStep() {
            if (!acc) return;
            g->active_prof_ = nullptr;
            try {
                g->dev.q.wait();
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                acc->collect(ms, tokens);
            } catch (...) {}
        }
        ProfStep(const ProfStep&) = delete;
        ProfStep& operator=(const ProfStep&) = delete;
    };

#ifndef B70_XE_LPG
    std::unique_ptr<Gemma4Mtp> mtp_;   // device buffers belong to dev (declared earlier, destroyed later)
    int mtp_k_ = 0;
    const bool mtp_budget_cap_ = env_flag("B70_GEMMA4_MTP_BUDGET_CAP", true);
    bool mtp_h_valid_ = false;
    // Wide MTP. d_wide_mtp_h is null and slot_mtp_h_valid_ empty while it is off, and then the helpers below do nothing.
    const bool wide_mtp_enabled_ = env_flag("B70_GEMMA4_WIDE_MTP", true);
    const int wide_mtp_max_batch_ = parse_wide_mtp_max_batch(std::getenv("B70_GEMMA4_WIDE_MTP_MAX_BATCH"));
    float* d_wide_mtp_h = nullptr;            // [wide_slots, n_embd]: post-output_norm row of each slot's last position
    std::vector<uint8_t> slot_mtp_h_valid_;   // [wide_slots]
    bool serial_moe_rows_ = false;            // run_layers(), WM: attention and MoE rows keep the kernels of M = 1
    bool wide_dma_guarded_ = false;           // run_layers(): caller staged tokens/slots/pos in h_wide_mtp_*_
    using WideRowInts = std::array<int32_t, MAX_PREFILL_CHUNK>;
    int32_t* d_wide_mtp_p = nullptr;          // [MAX_PREFILL_CHUNK]: position + 1 of each row of a WM pass
    // Host ends of the WM copies (WideHostDmaGuard). Null after a failed wait: the next pass makes new ones.
    std::shared_ptr<WideRowInts> h_wide_mtp_tok_, h_wide_mtp_slot_, h_wide_mtp_pos_, h_wide_mtp_p_, h_wide_mtp_target_;
    std::shared_ptr<std::vector<float>> h_wide_mtp_ple_;   // has_ple: [MAX_PREFILL_CHUNK, ple_total_dim]

    void drop_slot_mtp_h(int slot) noexcept {
        if (static_cast<size_t>(slot) < slot_mtp_h_valid_.size()) slot_mtp_h_valid_[static_cast<size_t>(slot)] = 0;
    }
    bool slot_mtp_h_ready(int slot, int pos) const noexcept {
        return static_cast<size_t>(slot) < slot_mtp_h_valid_.size() && slot_mtp_h_valid_[static_cast<size_t>(slot)] &&
               pos == wide_slot_len[slot];
    }
    // Row src_row[i] of src becomes the hidden row of slots[i], in two steps: the copy, which leaves the slots without a valid row,
    // and publish_slot_mtp_h() once the pass has succeeded and wide_slot_len is that row's length. Slot 0 is the serial sequence too.
    void copy_slot_mtp_h(const float* src, const int* slots, const int* src_row, int n) {
        if (!d_wide_mtp_h || n <= 0) return;
        for (int i = 0; i < n; ++i) {
            drop_slot_mtp_h(slots[i]);
            if (slots[i] == 0) mtp_h_valid_ = false;
        }
        launch_gemma4_mtp_copy_rows(dev.q, src, src_row, d_wide_mtp_h, slots, n, cfg.n_embd);
        for (int i = 0; i < n; ++i)
            if (slots[i] == 0) dev.q.memcpy(mtp_->d_h, src + static_cast<size_t>(src_row[i]) * cfg.n_embd,
                                            static_cast<size_t>(cfg.n_embd) * sizeof(float));
    }
    void publish_slot_mtp_h(const int* slots, int n) noexcept {
        if (!d_wide_mtp_h) return;
        for (int i = 0; i < n; ++i) {
            slot_mtp_h_valid_[static_cast<size_t>(slots[i])] = 1;
            if (slots[i] == 0) mtp_h_valid_ = true;
        }
    }
    // Both steps at once, for slots whose length is already that of the row.
    void keep_slot_mtp_h(const float* src, const int* slots, const int* src_row, int n) {
        copy_slot_mtp_h(src, slots, src_row, n);
        publish_slot_mtp_h(slots, n);
    }
    // The serial path has just filled mtp_->d_h.
    void share_serial_mtp_h() {
        if (!d_wide_mtp_h) return;
        dev.q.memcpy(d_wide_mtp_h, mtp_->d_h, static_cast<size_t>(cfg.n_embd) * sizeof(float));
        slot_mtp_h_valid_[0] = 1;
    }
    bool spec_stats_ = false;
    long long mtp_req_steps_ = 0, mtp_req_drafted_ = 0, mtp_req_accepted_ = 0, mtp_req_tokens_ = 0;
#endif
    float* d_vlogits = nullptr;
#ifndef B70_XE_LPG
    int32_t* d_vids = nullptr;
#endif

    const bool stop_at_last_kv_write = [] {
        const char* env = std::getenv("B70_GEMMA4_STOP_AT_LAST_KV_WRITE");
        return !(env && env[0] == '0' && env[1] == '\0');
    }();

#if defined(B70_HAS_L0_BCS_INTEROP)
    // Wide kernels index flat [slot, position, head, dim] arrays. Group layers
    // by row size so their per-sequence VA stride matches that indexing exactly.
    struct VmmGroup {
        std::vector<int> owners;
        std::unique_ptr<VmmKvPool> pool;
        int slot_count(int sequences) const { return 2 * static_cast<int>(owners.size()) * sequences; }
    };
    std::map<size_t, VmmGroup> vmm_groups; // destroyed before dev
    std::array<int, MAX_WIDE_BATCH> vmm_committed{};
#endif

    void init_vmm_kv() {
        if (tp > 1) {   // paged K/V is rank-0 only; TP > 1 runs static per-rank K/V slices
            std::fprintf(stderr, "[Gemma4] TP=%d: static per-rank KV (VMM paged KV is single-card only)\n", tp);
            return;
        }
        const char* env = std::getenv("B70_VMM_KV");
        std::string mode = env && *env ? env : "auto";
        for (char& c : mode) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        if (mode == "0" || mode == "false" || mode == "off") return;
        const bool forced = mode == "1" || mode == "true" || mode == "on";
        if (!forced && mode != "auto") {
            std::fprintf(stderr, "[Gemma4] unknown B70_VMM_KV=%s; using static KV\n", env);
            return;
        }
#if defined(B70_HAS_L0_BCS_INTEROP)
        std::map<size_t, VmmGroup> groups;
        size_t static_bytes = 0;
        for (int l = 0; l < n_layer_kv_from_start; ++l) {
            const Layer& lw = layers[l];
            if (swa_ring_.active && lw.is_swa) continue;   // Issue #242: ring owners stay static, rows() rows per slot
            const size_t dim = static_cast<size_t>(lw.n_kv_heads) * lw.head_dim;
            const size_t row = dim * (q8_kv ? sizeof(int8_t) : sizeof(sycl::half));
            const size_t scales = q8_kv ? (dim / 32) * sizeof(sycl::half) : 0;
            static_bytes += 2 * (row + scales) * slot_ctx * wide_slots;
            groups[row].owners.push_back(l);
        }
        if (groups.empty() || (!forced && static_bytes < (64ULL << 20))) return;
        if (!dev.q.is_in_order() || !vmm_supported(dev.q) || !dev.dev.has(sycl::aspect::ext_intel_free_memory)) {
            std::fprintf(stderr, "[Gemma4] VMM KV unavailable; using static KV\n");
            return;
        }
        size_t reserved = 0, physical = 0;
        const size_t limit = dev.vram_limit();
        try {
            for (auto& [row, group] : groups) {
                const size_t stride = row * slot_ctx;
                group.pool = std::make_unique<VmmKvPool>(dev.q, group.slot_count(wide_slots), stride,
                                                         limit, dev.vmm_reserve_bytes());
                if (wide_slots > 1 && group.pool->slot_va_size() != stride) {
                    std::fprintf(stderr, "[Gemma4] unaligned wide KV stride; using static KV\n");
                    return;
                }
                reserved += group.pool->slot_va_size() * group.slot_count(wide_slots);
                physical += group.pool->total_physical_allocated_bytes();
            }
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[Gemma4] VMM KV reservation failed (%s); using static KV\n", e.what());
            return;
        }
        for (const auto& entry : groups) {
            const auto& group = entry.second;
            int k = 0;
            for (int l : group.owners) {
                auto& lw = layers[l];
                void* k_ptr = group.pool->slot_ptr(k);
                void* v_ptr = group.pool->slot_ptr(k + wide_slots);
                if (q8_kv) {
                    lw.k_q8 = static_cast<int8_t*>(k_ptr);
                    lw.v_q8 = static_cast<int8_t*>(v_ptr);
                } else {
                    lw.k_f16 = static_cast<sycl::half*>(k_ptr);
                    lw.v_f16 = static_cast<sycl::half*>(v_ptr);
                }
                k += 2 * wide_slots;
            }
        }
        vmm_groups = std::move(groups);
        constexpr double mib = 1048576.0;
        std::fprintf(stderr, "[Gemma4] VMM Paged KV active (reserved=%.2f MiB VA, physical=%.2f MiB, page=%g MiB)\n",
                     reserved / mib, physical / mib, vmm_groups.begin()->second.pool->page_size() / mib);
#else
        if (forced) std::fprintf(stderr, "[Gemma4] Level Zero VMM unavailable; using static KV\n");
#endif
    }

    void ensure_vmm_kv(int slot, int end_pos) {
#if defined(B70_HAS_L0_BCS_INTEROP)
        if (vmm_groups.empty() || end_pos <= vmm_committed[slot]) return;
        size_t common_end = static_cast<size_t>(slot_ctx);
        for (const auto& [row, group] : vmm_groups) {
            const size_t needed = row * end_pos;
            for (int i = slot; i < group.slot_count(wide_slots); i += wide_slots) {
                const size_t bytes = group.pool->ensure_committed(i, needed);
                common_end = std::min(common_end, bytes / row);
            }
        }
        vmm_committed[slot] = static_cast<int>(common_end);
#else
        (void)slot;
        (void)end_pos;
#endif
    }

    // Gemma4's non-causal mask applies only on SWA layers. The left edge follows the query's
    // normal window; its right edge is the end of this one image (excluding the closing token).
    // One SIMD16 subgroup owns one 256-dimensional query head and streams the visible KV rows.
    template<bool Q8>
    struct PictureSwaKernel {
        const float* queries;
        const sycl::half *k16, *v16, *ks, *vs;
        const int8_t *k8, *v8;
        float* output;
        int heads, kv_heads, pos0, end, window;
        auto get(sycl::ext::oneapi::experimental::properties_tag) const {
            return sycl::ext::oneapi::experimental::properties{
                sycl::ext::intel::experimental::grf_size<128>,
                sycl::ext::oneapi::experimental::sub_group_size<16>};
        }
        void operator()(sycl::nd_item<1> it) const {
            constexpr int hd = 256;
            const auto sg = it.get_sub_group();
            const int lane = static_cast<int>(sg.get_local_linear_id());
            const int hrow = static_cast<int>(it.get_global_linear_id() / 16);
            const int kvh = (hrow % heads) / (heads / kv_heads);
            const int lo = sycl::max(0, pos0 + hrow / heads + 1 - window);
            const size_t row_base = size_t(hrow) * hd + lane;
            sycl::vec<float, 16> query, value(0.0f);
            #pragma unroll
            for (int j = 0; j < 16; ++j) query[j] = queries[row_base + 16 * j];
            float peak = -std::numeric_limits<float>::infinity(), sum = 0.0f;
            for (int t = lo; t < end; ++t) {
                const size_t base = (size_t(t) * kv_heads + kvh) * hd + lane;
                float dot = 0;
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    size_t i = base + 16 * j;
                    float k;
                    if constexpr (Q8) k = float(k8[i]) * float(ks[i / 32]);
                    else              k = float(k16[i]);
                    dot += query[j] * k;
                }
                const float score = sycl::reduce_over_group(sg, dot, sycl::plus<float>());
                const float next_peak = sycl::fmax(peak, score);
                const float rescale = sum > 0.0f ? sycl::exp(peak - next_peak) : 0.0f;
                const float weight = sycl::exp(score - next_peak);
                sum = sum * rescale + weight;
                peak = next_peak;
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    size_t i = base + 16 * j;
                    float v;
                    if constexpr (Q8) v = float(v8[i]) * float(vs[i / 32]);
                    else              v = float(v16[i]);
                    value[j] = value[j] * rescale + weight * v;
                }
            }
            #pragma unroll
            for (int j = 0; j < 16; ++j) output[row_base + 16 * j] = value[j] / sum;
        }
    };
    template<bool Q8>
    void picture_swa(sycl::queue& q, const float* queries, float* out, const Layer& kv,
                     int rows, int heads, int pos0, int end) const {
        const size_t lanes = size_t(rows) * heads * 16;
        prof_emit(q.parallel_for(sycl::nd_range<1>(lanes, 16),
            PictureSwaKernel<Q8>{queries, kv.k_f16, kv.v_f16, kv.k_sc, kv.v_sc, kv.k_q8, kv.v_q8, out,
                                 heads, kv.n_kv_heads, pos0, end, cfg.swa_window}));
    }

    static void decode_ple_row(uint32_t type, const uint8_t* src, float* dst, int width) {
        // Wave-22Y: dequant_row decodes Q5_0 (and MXFP4 / Q2_K / Q3_K / I-quants) with the same ggml_elem
        // expressions as launch_embed_lookup, so both archs share one host decoder.
        dequant_row(type, src, dst, width);
    }

    // Only the block-local host decoders covered by #239's prefix parity check.
    static bool gemma4_ple_can_decode_prefix(uint32_t type, int width) {
        switch (type) {
            case GGML_F32: case GGML_F16: case GGML_BF16:
            case GGML_Q4_0: case GGML_Q8_0:
            case GGML_Q4_K: case GGML_Q5_K: case GGML_Q6_K: case GGML_IQ4_XS:
                return width > 0 && static_cast<size_t>(width) % ggml_block_elems(type) == 0;
            default:
                return false;
        }
    }

    // The trunk on rows [cur_pos, cur_pos + M) (cur_pos is not advanced). TP = 1 runs the single-card sequence
    // unchanged on the calling thread. TP > 1 runs every rank's whole trunk in ONE run_parallel: per layer one
    // collective after attn_output (summed before post_attention_norm) and one after the FFN half (summed before
    // post_ffw_norm; a MoE layer reduces [dense | MoE] partials together, each then gets its own post-norm).
    // K1 phase 2 runs the layers [l_begin, l_end_override) only (a single-card text chunk without PLE): load_slice_x takes the rows
    // from d_slice_x_ instead of the embedding, and save_slice_x leaves them there for the next slice. Whatever belongs to the chunk
    // rather than to a layer (K/V pages, ring marks, tokens) happens in its first slice.
    template<bool Image = false>
    void run_layers(const int32_t* tokens, const int32_t* slots, const int32_t* pos_arr, int rows, bool wide,
                    bool kv_only = false, const Picture* picture = nullptr, int l_begin = 0, int l_end_override = -1,
                    bool load_slice_x = false, bool save_slice_x = false) {
        namespace ring = b70::gemma4_ring::native;
        const int M = Image ? std::min(rows, MAX_PREFILL_CHUNK) : rows;
        const size_t tile_elems = static_cast<size_t>(M) * cfg.n_embd;
        const float emb_scale = std::sqrt(static_cast<float>(cfg.n_embd));
#ifndef B70_XE_LPG
        const float inv_sqrt_e = 1.0f / emb_scale;
#endif
        const bool tp1 = tp == 1;
        if (!tp1 && wide) throw std::logic_error("Gemma4: wide batch at TP>1");
        if (Image && swa_ring_.active) throw std::logic_error("Gemma4: image prefill reads linear SWA K/V");   // attach_vision() refuses
        if (!tp1 && static_cast<size_t>(has_moe ? 2 : 1) * tile_elems > allreduce_elems)
            throw std::runtime_error("Gemma4: allreduce rows exceed the partial buffer");
        // A default call runs all layers up to layer_limit.
        const int layer_limit = !wide && kv_only ? n_layer_kv_from_start : cfg.n_layers;
        const int l_end = l_end_override > 0 && l_end_override < layer_limit ? l_end_override : layer_limit;
        const bool one_slice = l_begin != 0 || l_end_override > 0 || load_slice_x || save_slice_x;
        if (one_slice && (Image || !tp1 || wide || has_ple || !d_slice_x_ || M > MAX_PREFILL_CHUNK || l_begin < 0 || l_begin >= l_end ||
                          load_slice_x != (l_begin > 0) || save_slice_x != (l_end < layer_limit)))
            throw std::logic_error("Gemma4: invalid layer slice");

        if (wide) {
            for (int m = 0; m < M; ++m) ensure_vmm_kv(slots[m], pos_arr[m] + 1);
        } else if (!load_slice_x) {
            ensure_vmm_kv(kv_slot_, cur_pos + rows);
        }
        // Once per pass, for all SWA layers: they share one schedule of positions. Throws before any row is written.
        if (swa_ring_.active && !load_slice_x) {
            if (wide) for_each_wide_run(slots, pos_arr, M, [&](int m, int n) { (void)ring::translate(swa_ring_, slots[m], pos_arr[m], n); });
            else      (void)ring::translate(swa_ring_, kv_slot_, cur_pos, M);
        }
        const int writer_ple_dim = n_layer_kv_from_start * cfg.n_embd_per_layer;
        const bool prefix_ple = has_ple && trim_ple_token_staging && !wide && kv_only &&
            n_layer_kv_from_start < cfg.n_layers &&
            gemma4_ple_can_decode_prefix(ple_emb_type, writer_ple_dim);
        const int token_dim = prefix_ple ? writer_ple_dim : ple_total_dim;
        float* ple_stage = h_ple_stage.data();
#ifdef B70_GEMMA4_HAS_WIDE_MTP
        const bool wm = wide && serial_moe_rows_;   // tokens, slots and pos_arr are then the rows of h_wide_mtp_{tok,slot,pos}_
        const bool guarded_dma = wide && (serial_moe_rows_ || wide_dma_guarded_);
        if (guarded_dma && has_ple) {
            if (!h_wide_mtp_ple_)
                h_wide_mtp_ple_ = std::make_shared<std::vector<float>>(static_cast<size_t>(MAX_PREFILL_CHUNK) * token_dim);
            ple_stage = h_wide_mtp_ple_->data();
        }
#endif
        if (has_ple) {
            for (int m = 0; m < M; ++m) {
                const int32_t tok = tokens[m];
                if (tok < 0 || static_cast<int64_t>(tok) >= ple_n_rows) {
                    throw std::out_of_range("Gemma4Graph: token id out of range for per_layer_token_embd");
                }
                const uint8_t* src = ple_table_ptr + static_cast<size_t>(tok) * ple_row_bytes;
                decode_ple_row(ple_emb_type, src, ple_stage + static_cast<size_t>(m) * token_dim, token_dim);
            }
        }
        // tokens is caller host memory: every rank's H2D copy finishes here, before any worker thread runs.
        try {
#ifdef B70_GEMMA4_HAS_WIDE_MTP
            // All guards exist before the first copy. They are inside the try: on a failure each of them drains the queue or
            // gives its buffer to the quarantine before the handler below, which ignores failed waits, runs.
            std::optional<WideHostDmaGuard<WideRowInts>> tok_guard, slot_guard, pos_guard, p_guard;
            std::optional<WideHostDmaGuard<std::vector<float>>> ple_guard;
            if (guarded_dma) {
                tok_guard.emplace(dev.q, h_wide_mtp_tok_, dev.quarantine_ctx_id);
                slot_guard.emplace(dev.q, h_wide_mtp_slot_, dev.quarantine_ctx_id);
                pos_guard.emplace(dev.q, h_wide_mtp_pos_, dev.quarantine_ctx_id);
                if (has_ple) ple_guard.emplace(dev.q, h_wide_mtp_ple_, dev.quarantine_ctx_id);
            }
            // The first slice of a WCS chunk uploads slice_job_.tokens, which goes away with the chunk.
            if (one_slice && !load_slice_x) tok_guard.emplace(dev.q, slice_job_.tokens, dev.quarantine_ctx_id);
            if (wm) {
                if (!h_wide_mtp_p_) h_wide_mtp_p_ = std::make_shared<WideRowInts>();
                for (int m = 0; m < M; ++m) (*h_wide_mtp_p_)[static_cast<size_t>(m)] = pos_arr[m] + 1;
                p_guard.emplace(dev.q, h_wide_mtp_p_, dev.quarantine_ctx_id);
                dev.q.memcpy(d_wide_mtp_p, h_wide_mtp_p_->data(), sizeof(int32_t) * M);
            }
#endif
            for (int r = 0; r < tp && !load_slice_x; ++r) {
                if constexpr (Image) {
                    // Projected embeddings already have the target scale. Only token table rows get sqrt(E).
                    devs[r].q.memcpy(picture_hidden_[r], picture->rows.data(), picture->rows.size() * sizeof(float));
                } else
                {
                    devs[r].q.memcpy(r == 0 ? d_tokens : peer(r).d_tokens, tokens, sizeof(int32_t) * M);
                }
            }
            if (wide) {
                dev.q.memcpy(d_slots, slots, sizeof(int32_t) * M);
                dev.q.memcpy(d_pos, pos_arr, sizeof(int32_t) * M);
            }
            if (has_ple) dev.q.memcpy(d_ple_tok, ple_stage, static_cast<size_t>(M) * token_dim * sizeof(float));
            for (auto& d : devs) d.q.wait_and_throw();
#ifdef B70_GEMMA4_HAS_WIDE_MTP
            for (auto* g : {&tok_guard, &slot_guard, &pos_guard, &p_guard})
                if (*g) (*g)->done();
            if (ple_guard) ple_guard->done();
#endif
        } catch (...) {
            for (auto& d : devs) {
                try { d.q.wait(); } catch (...) {}
            }
            throw;
        }

        // A no-logits call only retains KV. All writers are in the prefix;
        // the shared suffix reads KV and only updates per-call scratch.
        const bool write_only_tail = tp1 && !wide && kv_only && stop_at_last_kv_write &&
                                     n_layer_kv_from_start < cfg.n_layers && dev.q.is_in_order();

        // Rank r's side of one TP collective over `count` floats of its d_partial: afterwards rk.d_partial holds the
        // sum over ranks, every element added in the same pairwise order on both paths (P2P: tp_p2p_tree_sum on the
        // GPU; host: reduce_sum_f32_2 / _4), so P2P is 0-ULP against B70_TP_P2P=0. All ranks call it together.
        auto allreduce_rank = [&](auto& rk, int r, sycl::queue& q, size_t count) {
            if (tp_p2p_on && count <= allreduce.p2p_cap) {
                float* out = allreduce.allreduce_p2p_rank(r, q, rk.p2p_partial.phase, count, []() noexcept {},
                                                          nullptr, nullptr, TPAllReduce::DIAG_OTHER, /*allow_bf16=*/false);
                rk.p2p_partial.flip();
                rk.d_partial = rk.p2p_partial.cur();
                if (out != rk.d_partial) throw std::logic_error("Gemma4: P2P allreduce output is not the flipped partial buffer");
            } else {
                allreduce.sum_overwrite_rank(r, q, rk.d_partial, count);
            }
        };

        // One rank's trunk. rk is *this for rank 0 (its members are rank 0's buffers) or a PeerRank (same names).
        auto body = [&](auto& rk, int r, ProfAccum* const pr) {
            auto& q = devs[static_cast<size_t>(r)].q;
            // B70_PROF=1 phase spans (one live span at a time; inert when pr is null, i.e. off or rank > 0).
            std::optional<Gemma4ProfSpan> phase_span;
            auto phase = [&](const char* label) {
                if (!pr) return;
                phase_span.reset();
                phase_span.emplace(q, pr, label);
            };
            phase(load_slice_x ? "layer_slice" : "embed_ple");
            if constexpr (!Image) {
                if (load_slice_x) q.memcpy(rk.d_x, d_slice_x_, tile_elems * sizeof(float));
                else launch_embed_lookup(q, rk.tok_embd.type, rk.tok_embd.ptr, rk.d_tokens, rk.d_x, M, cfg.n_embd, emb_scale);
            }

            if (has_ple) {   // TP = 1 only
#ifdef B70_XE_LPG
                constexpr bool kPleXeLpg = true;
                constexpr bool kPleXmxOn = false;
#else
                constexpr bool kPleXeLpg = false;
                static const bool kPleXmxOn = env_flag("B70_XMX_PREFILL", true);
#endif
                const bool prefix_ple_proj = prefix_ple && trim_ple_proj && !Image && tp1 && q.is_in_order() &&
                    gemma4_ple_can_trim_model_proj(
                        ple_model_proj.type, ple_model_proj.ptr, ple_model_proj.n_experts,
                        ple_model_proj.K, ple_model_proj.N, ple_model_proj.row_bytes, ple_model_proj.nbytes,
                        ple_total_dim, writer_ple_dim, cfg.n_embd, M,
                        ::b70::verify_mode_on(), kPleXmxOn, kPleXeLpg);
                const float proj_eps  = cfg.rms_eps * static_cast<float>(cfg.n_embd);
                const float inv_sqrt2 = 1.0f / std::sqrt(2.0f);
                const float sqrt_e_ple = std::sqrt(static_cast<float>(cfg.n_embd_per_layer));
                if (prefix_ple_proj) {
                    b70::launch_gemm(q, ple_model_proj.type, ple_model_proj.ptr, rk.d_x, d_ple_proj,
                                     writer_ple_dim, cfg.n_embd, M, nullptr, false, false, false, std::nullopt,
                                     kernel_plan::gemv_runtime_plan(), drafter_mode_on());
                    prof_emit(launch_gemma4_ple_prepare_local<false>(q, d_ple_proj, d_ple_tok, ple_proj_norm, d_ple_all,
                        M, n_layer_kv_from_start, cfg.n_embd_per_layer, proj_eps, inv_sqrt2, sqrt_e_ple));
                } else {
                    project(q, ple_model_proj, rk.d_x, d_ple_proj, ple_total_dim, cfg.n_embd, M);
                    if (prefix_ple) {
                        prof_emit(launch_gemma4_ple_prepare_local<true>(q, d_ple_proj, d_ple_tok, ple_proj_norm, d_ple_all,
                            M, n_layer_kv_from_start, cfg.n_embd_per_layer, proj_eps, inv_sqrt2, sqrt_e_ple, cfg.n_layers));
                    } else {
                        prof_emit(launch_gemma4_ple_prepare_local(q, d_ple_proj, d_ple_tok, ple_proj_norm, d_ple_all,
                            M, cfg.n_layers, cfg.n_embd_per_layer, proj_eps, inv_sqrt2, sqrt_e_ple));
                    }
                }
            }
            // Wave-15I PLE fusions (ple_fuse). attn_norm_ready: the previous layer's fused PLE tail already wrote this
            // layer's attn_norm output to d_norm (consumed by the next layer_tile).
            const bool ple_fused = has_ple && ple_fuse && tp1 && q.is_in_order();
            // Wave-15J post fusions (post_fuse): every layer, every rank. The layer_output_scale launch folds into the
            // FFN tail on non-PLE layers (PLE layers apply it in the PLE tail).
            const bool post_fused = post_fuse && q.is_in_order();
            bool attn_norm_ready = false;
            // K1 phase 1. Not for the MTP verify pass, which is a decode step of a few rows under VerifyScope.
            const int slice_layers = !Image && tp1 && !wide && !has_ple && d_slice_x_ && M > 1 && M <= MAX_PREFILL_CHUNK &&
                                             !::b70::verify_mode_on() ? prefill_layer_slice_ : 0;
            // Layer l ends a slice and another layer follows in this pass.
            const auto slice_ends = [&](int l) { return slice_layers > 0 && l + 1 < layer_limit && (l + 1) % slice_layers == 0; };

            auto layer_tile = [&](int l, int pos0, int M, bool stage_kv) {
                const bool norm_ready = attn_norm_ready;
                attn_norm_ready = false;
                const size_t x_elems = size_t(M) * cfg.n_embd;
                const auto& lw = rk.layers[l];
                const auto& kv_src = rk.layers[lw.kv_source];
                const bool last_write_only = (Image && stage_kv) || (write_only_tail && lw.has_kv && l + 1 == layer_limit);
                // Each SWA writer fills the entire image's KV before its first query tile runs.
                const bool write_kv = lw.has_kv && (!Image || !lw.is_swa || stage_kv);
                if constexpr (Image) {
                    if (stage_kv && lw.attn_skip) return;
                    q.memcpy(rk.d_x, picture_hidden_[r] + size_t(pos0 - cur_pos) * cfg.n_embd, x_elems * sizeof(float));
                }
                const int n_heads = lw.n_heads;
                const int q_dim = n_heads * lw.head_dim;
                const int kv_dim = lw.n_kv_heads * lw.head_dim;
                const float* rf = lw.is_swa ? nullptr : rk.rope_freqs;
                const int swa_win = lw.is_swa ? cfg.swa_window : 0;
                // Issue #242: this layer's K/V rows are circular, in its own planes or its owner's. RoPE keeps the logical position.
                const bool swa_ring = swa_ring_.active && lw.is_swa;

                float* attn_out = tp1 ? rk.d_tmp : rk.d_partial;
                if (lw.attn_skip) {
                    // TP > 1: this layer's attention runs whole on rank 0 (drafter-shared K/V); add nothing.
                    // Write zeros on CCS (same compute engine as TpP2pGpuBarrier) rather than copy/fill.
                    phase("attn_out");
                    launch_zero_f32(q, attn_out, x_elems);
                } else {
                    phase("attn_qkv");
                    // Wave-15I: the previous layer's fused PLE tail already wrote rmsnorm(d_x, attn_norm) to d_norm.
                    if (!norm_ready)
                        launch_rmsnorm(q, rk.d_x, lw.attn_norm, rk.d_norm, M, cfg.n_embd, cfg.rms_eps);
#ifndef B70_XE_LPG
                    static const bool xmx_prefill_on = env_flag("B70_XMX_PREFILL", true);
                    static const int simd_wide_max = env_int("B70_SIMD_WIDE_MAX", 32);
                    const bool can_qkv_reuse = gemma4_qkv_can_reuse_q4k_split(
                        qkv_reuse_q4k_split, Image, tp, wide, last_write_only, write_kv, lw.has_wv,
                        (d_qkv_p_ != nullptr && d_qkv_sx_ != nullptr), M, cfg.n_embd, q_dim, kv_dim,
                        q.is_in_order(), ::b70::verify_mode_on(), xmx_prefill_on, simd_wide_max,
                        lw.wq.type, lw.wq.n_experts, lw.wq.K, lw.wq.N,
                        lw.wk.type, lw.wk.n_experts, lw.wk.K, lw.wk.N,
                        lw.wv.type, lw.wv.n_experts, lw.wv.K, lw.wv.N);
                    if (can_qkv_reuse) {
                        b70::launch_xmx_split_x<2>(q, rk.d_norm, d_qkv_p_, d_qkv_sx_, 256, 256, cfg.n_embd);
                        launch_gemma4_q4k_m256_xmx_prepared_typed(q, lw.wq.type, lw.wq.ptr, d_qkv_p_, d_qkv_sx_, rk.d_q, q_dim, cfg.n_embd);
                        launch_head_rmsnorm(q, rk.d_q, lw.q_norm, M, n_heads, lw.head_dim, cfg.rms_eps);
                        launch_gemma4_q4k_m256_xmx_prepared_typed(q, lw.wk.type, lw.wk.ptr, d_qkv_p_, d_qkv_sx_, rk.d_k, kv_dim, cfg.n_embd);
                        launch_gemma4_q4k_m256_xmx_prepared_typed(q, lw.wv.type, lw.wv.ptr, d_qkv_p_, d_qkv_sx_, rk.d_v, kv_dim, cfg.n_embd);
                        launch_head_rmsnorm(q, rk.d_k, lw.k_norm, M, lw.n_kv_heads, lw.head_dim, cfg.rms_eps);
                        launch_head_rmsnorm(q, rk.d_v, nullptr,   M, lw.n_kv_heads, lw.head_dim, cfg.rms_eps);
                    } else
#endif
                    {
                        if (!last_write_only) {
                            project(q, lw.wq, rk.d_norm, rk.d_q, q_dim, cfg.n_embd, M);
                            launch_head_rmsnorm(q, rk.d_q, lw.q_norm, M, n_heads, lw.head_dim, cfg.rms_eps);
                        }

                        if (write_kv) {
                            project(q, lw.wk, rk.d_norm, rk.d_k, kv_dim, cfg.n_embd, M);
                            if (fuse_shared_kv_norm && !lw.has_wv) {
                                prof_emit(launch_gemma4_shared_kv_rmsnorm(q, rk.d_k, rk.d_v, lw.k_norm,
                                                                         M, lw.n_kv_heads, lw.head_dim, cfg.rms_eps));
                            } else {
                                if (lw.has_wv) project(q, lw.wv, rk.d_norm, rk.d_v, kv_dim, cfg.n_embd, M);
                                else           q.memcpy(rk.d_v, rk.d_k, static_cast<size_t>(M) * kv_dim * sizeof(float));

                                launch_head_rmsnorm(q, rk.d_k, lw.k_norm, M, lw.n_kv_heads, lw.head_dim, cfg.rms_eps);
                                launch_head_rmsnorm(q, rk.d_v, nullptr,   M, lw.n_kv_heads, lw.head_dim, cfg.rms_eps);
                            }
                        }
                    }

                    if (wide) {
                        launch_rope_wide(q, rk.d_q, M, n_heads, lw.head_dim, lw.rope_dim, rk.d_pos, lw.rope_theta, true, rf);
                        if (write_kv) {
                            launch_rope_wide(q, rk.d_k, M, lw.n_kv_heads, lw.head_dim, lw.rope_dim, rk.d_pos, lw.rope_theta, true, rf);
                            if (swa_ring) {
                                if (!q8_kv) prof_emit(ring::launch_kv_write_wide_ring_f16(q, rk.d_k, rk.d_v, kv_src.k_f16, kv_src.v_f16, M, rk.d_slots,
                                                                                          rk.d_pos, swa_ring_.cap, lw.n_kv_heads, lw.head_dim));
                                else        prof_emit(ring::launch_kv_write_wide_ring_q8(q, rk.d_k, rk.d_v, kv_src.k_q8, kv_src.k_sc, kv_src.v_q8, kv_src.v_sc,
                                                                                         M, rk.d_slots, rk.d_pos, swa_ring_.cap, lw.n_kv_heads, lw.head_dim));
                                // By run, not by row: every row of the batch is written already, and the stale rows of one row
                                // include the other rows of its run.
                                for_each_wide_run(slots, pos_arr, M, [&](int m, int n) {
                                    poison_swa_ring(q, kv_src, static_cast<size_t>(slots[m]) * swa_ring_.rows(), pos_arr[m], n);
                                });
                            } else if (!q8_kv) {
                                launch_kv_write_wide_f16(q, rk.d_k, rk.d_v, kv_src.k_f16, kv_src.v_f16, M, rk.d_slots, rk.d_pos, slot_ctx, lw.n_kv_heads, lw.head_dim);
                            } else {
                                launch_kv_write_wide_q8(q, rk.d_k, rk.d_v, kv_src.k_q8, kv_src.k_sc, kv_src.v_q8, kv_src.v_sc, M, rk.d_slots, rk.d_pos, slot_ctx, lw.n_kv_heads, lw.head_dim);
                            }
                        }
                        phase("attn_core");
#ifdef B70_GEMMA4_HAS_WIDE_MTP
                        if (serial_moe_rows_ && d_wide_mtp_p) {
                            // WM: every row in the bits of its serial step below, which is split-K from 128 keys on, also where the
                            // ring window wraps.
                            const Gemma4MtpWideKvView view{{kv_src.k_f16, kv_src.v_f16, kv_src.k_q8, kv_src.k_sc, kv_src.v_q8, kv_src.v_sc,
                                                            lw.n_kv_heads, lw.head_dim, lw.is_swa}, swa_ring ? swa_ring_.cap : slot_ctx};
                            if (!q8_kv)
                                launch_gemma4_mtp_wide_attn<false>(q, rk.d_q, view, swa_ring, rk.d_attn, M, h_wide_mtp_p_->data(), rk.d_slots,
                                                                   d_wide_mtp_p, rk.d_pos, n_heads, swa_win, 1.0f,
                                                                   kernel_plan::ops_dispatch_plan<false>().splitk, /*splitk_wrapped_ring=*/true);
                            else
                                launch_gemma4_mtp_wide_attn<true>(q, rk.d_q, view, swa_ring, rk.d_attn, M, h_wide_mtp_p_->data(), rk.d_slots,
                                                                  d_wide_mtp_p, rk.d_pos, n_heads, swa_win, 1.0f,
                                                                  kernel_plan::ops_dispatch_plan<true>().splitk, /*splitk_wrapped_ring=*/true);
                        } else
#endif
#ifdef B70_HAS_WIDE_SPLITK_GQA
                        // Linear/linear-SWA only: real ring HD=256 FP16 is already 248-387 GB/s (new was 0.64-0.91x). Lossless has its own
                        // kernel (FP32 Q, IEEE exp, each row split by its own length) for FP16 K/V. Also runs under B=2..8 VerifyScope.
                        if (wide_splitk_enabled_ && !swa_ring &&
                            (quality_mode != QualityMode::Lossless || (wide_splitk_lossless_enabled_ && !q8_kv)) &&
                            ([&] {
                                auto& d_rk = devs[static_cast<size_t>(r)];
                                const size_t vmm_phys = (r == 0) ? vmm_physical_bytes() : size_t{0};
                                const size_t lim = d_rk.vram_limit();
                                const size_t eff_lim = lim > vmm_phys ? lim - vmm_phys : size_t{0};
                                rk.wide_splitk_ws.bind_vram_tracker(&d_rk.total_vram_bytes, eff_lim);
                                if (quality_mode == QualityMode::Lossless) {
                                    if (rk.wide_splitk_lossless_state == 0) {
                                        size_t max_single_row = 0;
                                        int res_h = 0, res_hd = 0;
                                        for (const auto& ly : rk.layers) {
                                            if (ly.n_kv_heads < 1 || ly.n_heads < 1 || ly.n_heads % ly.n_kv_heads != 0) continue;
                                            const int g = ly.n_heads / ly.n_kv_heads;
                                            if ((g != 2 && g != 4 && g != 8) ||
                                                (ly.head_dim != 128 && ly.head_dim != 256 && ly.head_dim != 512)) continue;
                                            const size_t need = static_cast<size_t>(ly.n_heads) * static_cast<size_t>(ly.head_dim);
                                            if (need > max_single_row) { max_single_row = need; res_h = ly.n_heads; res_hd = ly.head_dim; }
                                        }
                                        if (max_single_row > 0 && rk.wide_splitk_ws.reserve_lossless_min(q, res_h, res_hd))
                                            rk.wide_splitk_lossless_state = 1;
                                        else
                                            rk.wide_splitk_lossless_state = -1;
                                    }
                                    if (rk.wide_splitk_lossless_state != 1) return false;
                                    return b70::wide_splitk_gqa::try_launch_wide_splitk_gqa_lossless(
                                        q, rk.wide_splitk_ws, rk.d_q, kv_src.k_f16, kv_src.v_f16, rk.d_attn, M, rk.d_slots, rk.d_pos,
                                        pos_arr, slot_ctx, n_heads, lw.n_kv_heads, lw.head_dim, 1.0f, swa_win, ::b70::prof_emit);
                                }
                                return q8_kv ? b70::wide_splitk_gqa::try_launch_wide_splitk_gqa<true>(
                                                   q, rk.wide_splitk_ws, rk.d_q, nullptr, nullptr, kv_src.k_q8, kv_src.k_sc, kv_src.v_q8, kv_src.v_sc,
                                                   rk.d_attn, M, rk.d_slots, rk.d_pos, pos_arr, /*ring=*/false, slot_ctx,
                                                   n_heads, lw.n_kv_heads, lw.head_dim, 1.0f, swa_win, ::b70::prof_emit)
                                             : b70::wide_splitk_gqa::try_launch_wide_splitk_gqa<false>(
                                                   q, rk.wide_splitk_ws, rk.d_q, kv_src.k_f16, kv_src.v_f16, nullptr, nullptr, nullptr, nullptr,
                                                   rk.d_attn, M, rk.d_slots, rk.d_pos, pos_arr, /*ring=*/false, slot_ctx,
                                                   n_heads, lw.n_kv_heads, lw.head_dim, 1.0f, swa_win, ::b70::prof_emit);
                            }())) {
                        } else
#endif
                        if (swa_ring) {
                            if (!q8_kv) prof_emit(ring::launch_gqa_attn_ring_auto<false, true>(
                                q, rk.d_q, kv_src.k_f16, kv_src.v_f16, nullptr, nullptr, nullptr, nullptr, rk.d_attn, M, 0, rk.d_slots, rk.d_pos,
                                swa_ring_.cap, n_heads, lw.n_kv_heads, lw.head_dim, 1.0f, swa_win));
                            else        prof_emit(ring::launch_gqa_attn_ring_auto<true, true>(
                                q, rk.d_q, nullptr, nullptr, kv_src.k_q8, kv_src.k_sc, kv_src.v_q8, kv_src.v_sc, rk.d_attn, M, 0, rk.d_slots, rk.d_pos,
                                swa_ring_.cap, n_heads, lw.n_kv_heads, lw.head_dim, 1.0f, swa_win));
                        } else if (!q8_kv) {
                            launch_gqa_attn_wide_impl<false>(q, rk.d_q, kv_src.k_f16, kv_src.v_f16, nullptr, nullptr, nullptr, nullptr,
                                                             rk.d_attn, M, rk.d_slots, rk.d_pos, slot_ctx, n_heads, lw.n_kv_heads, lw.head_dim, 1.0f, swa_win);
                        } else {
                            launch_gqa_attn_wide_impl<true>(q, rk.d_q, nullptr, nullptr, kv_src.k_q8, kv_src.k_sc, kv_src.v_q8, kv_src.v_sc,
                                                            rk.d_attn, M, rk.d_slots, rk.d_pos, slot_ctx, n_heads, lw.n_kv_heads, lw.head_dim, 1.0f, swa_win);
                        }
                    } else {
                        const bool use_swa_rope_table = gemma4_swa_rope_table_eligible(
                            swa_rope_table_on, wide, lw.is_swa, rf != nullptr, q.is_in_order(),
                            M, MAX_PREFILL_CHUNK, lw.head_dim, lw.rope_dim, lw.rope_theta, rk.d_swa_rope_table) &&
                            (!last_write_only || write_kv);
                        if (use_swa_rope_table)
                            prof_emit(launch_gemma4_swa_rope_table_build(
                                q, rk.d_swa_rope_table, M, lw.rope_dim, pos0, lw.rope_theta));
                        if (!last_write_only) {
                            if (use_swa_rope_table)
                                prof_emit(launch_gemma4_swa_rope_table_apply(
                                    q, rk.d_q, rk.d_swa_rope_table, M, n_heads, lw.head_dim, lw.rope_dim));
                            else
                                launch_rope(q, rk.d_q, M, n_heads, lw.head_dim, lw.rope_dim, pos0, lw.rope_theta, true, rf);
                        }
                        if (write_kv) {
                            if (use_swa_rope_table)
                                prof_emit(launch_gemma4_swa_rope_table_apply(
                                    q, rk.d_k, rk.d_swa_rope_table, M, lw.n_kv_heads, lw.head_dim, lw.rope_dim));
                            else
                                launch_rope(q, rk.d_k, M, lw.n_kv_heads, lw.head_dim, lw.rope_dim, pos0, lw.rope_theta, true, rf);
                            if (swa_ring) {
                                if (!q8_kv) prof_emit(ring::launch_kv_write_ring_f16(q, rk.d_k, rk.d_v, kv_src.k_f16, kv_src.v_f16, M, pos0,
                                                                                     swa_ring_.cap, lw.n_kv_heads, lw.head_dim));
                                else        prof_emit(ring::launch_kv_write_ring_q8(q, rk.d_k, rk.d_v, kv_src.k_q8, kv_src.k_sc, kv_src.v_q8, kv_src.v_sc,
                                                                                    M, pos0, swa_ring_.cap, lw.n_kv_heads, lw.head_dim));
                                poison_swa_ring(q, kv_src, 0, pos0, M);   // the pointers are this slot's already (SlotView)
                            } else if (!q8_kv) {
                                launch_kv_write_f16(q, rk.d_k, rk.d_v, kv_src.k_f16, kv_src.v_f16, M, pos0, lw.n_kv_heads, lw.head_dim);
                            } else {
                                launch_kv_write_q8(q, rk.d_k, rk.d_v, kv_src.k_q8, kv_src.k_sc, kv_src.v_q8, kv_src.v_sc, M, pos0, lw.n_kv_heads, lw.head_dim);
                            }
                            // No remaining reader needs this layer's query or residual;
                            // the in-order queue still owns completion of the KV write (TP = 1 only).
                            if (last_write_only) return;
                        }
                        phase("attn_core");
                        // What the linear attention kernels read. On the ring, while the live rows do not wrap (always below cap
                        // positions), that is the ring itself at a position rebased by a multiple of cap. When they wrap, the rows go
                        // to the scratch in order first, per layer. Both give the kernels the same window lengths, so the same
                        // routes, splits and bits as linear K/V (gemma4_swa_kv_ring.hpp).
                        struct {
                            const sycl::half *k_f16, *v_f16;
                            const int8_t* k_q8;
                            const sycl::half* k_sc;
                            const int8_t* v_q8;
                            const sycl::half* v_sc;
                        } kv{kv_src.k_f16, kv_src.v_f16, kv_src.k_q8, kv_src.k_sc, kv_src.v_q8, kv_src.v_sc};
                        int kv_pos0 = pos0;
                        bool on_ring = false;   // attention straight on wrapped rows
                        if (swa_ring) {
                            const ring::ReadSpan live = ring::read_span(pos0, M, swa_ring_.window, swa_ring_.cap);
                            kv_pos0 = live.direct_pos0;
                            if (live.wraps && M == 1 && ring_serial_is_generic(lw.head_dim)) {
                                on_ring = true;
                            } else if (live.wraps) {
                                if (!q8_kv) {
                                    prof_emit(ring::launch_linearize_ring_f16(q, kv_src.k_f16, kv_src.v_f16, d_swa_lin_k16, d_swa_lin_v16,
                                                                              live.lo, live.len, swa_ring_.cap, kv_dim));
                                    kv.k_f16 = d_swa_lin_k16; kv.v_f16 = d_swa_lin_v16;
                                } else {
                                    prof_emit(ring::launch_linearize_ring_q8(q, kv_src.k_q8, kv_src.k_sc, kv_src.v_q8, kv_src.v_sc,
                                                                             d_swa_lin_k8, d_swa_lin_ksc, d_swa_lin_v8, d_swa_lin_vsc,
                                                                             live.lo, live.len, swa_ring_.cap, kv_dim));
                                    kv.k_q8 = d_swa_lin_k8; kv.k_sc = d_swa_lin_ksc; kv.v_q8 = d_swa_lin_v8; kv.v_sc = d_swa_lin_vsc;
                                }
                                kv_pos0 = pos0 - live.lo;
                            }
                        }
                        if (Image && lw.is_swa) {
                            const int end = cur_pos + rows;
                            if (q8_kv) picture_swa<true>(q, rk.d_q, rk.d_attn, kv_src, M, n_heads, pos0, end);
                            else       picture_swa<false>(q, rk.d_q, rk.d_attn, kv_src, M, n_heads, pos0, end);
                        } else if (on_ring) {
                            if (!q8_kv) prof_emit(ring::launch_gqa_attn_ring_auto<false, false>(
                                q, rk.d_q, kv.k_f16, kv.v_f16, nullptr, nullptr, nullptr, nullptr, rk.d_attn, M, pos0, nullptr, nullptr,
                                swa_ring_.cap, n_heads, lw.n_kv_heads, lw.head_dim, 1.0f, swa_win));
                            else        prof_emit(ring::launch_gqa_attn_ring_auto<true, false>(
                                q, rk.d_q, nullptr, nullptr, kv.k_q8, kv.k_sc, kv.v_q8, kv.v_sc, rk.d_attn, M, pos0, nullptr, nullptr,
                                swa_ring_.cap, n_heads, lw.n_kv_heads, lw.head_dim, 1.0f, swa_win));
                        } else if (!q8_kv) {
                            launch_gqa_attn_impl<false>(q, rk.d_q, kv.k_f16, kv.v_f16, nullptr, nullptr, nullptr, nullptr,
                                                        rk.d_attn, M, kv_pos0, n_heads, lw.n_kv_heads, lw.head_dim, 1.0f, swa_win, nullptr, 0, &rk.gqa_splitk_ws,
                                                        kernel_plan::ops_dispatch_plan<false>());
                        } else {
                            launch_gqa_attn_impl<true>(q, rk.d_q, nullptr, nullptr, kv.k_q8, kv.k_sc, kv.v_q8, kv.v_sc,
                                                       rk.d_attn, M, kv_pos0, n_heads, lw.n_kv_heads, lw.head_dim, 1.0f, swa_win, nullptr, 0, &rk.gqa_splitk_ws,
                                                       kernel_plan::ops_dispatch_plan<true>());
                        }
                    }

                    phase("attn_out");
                    project(q, lw.wo, rk.d_attn, attn_out, cfg.n_embd, q_dim, M);
                }
                if (!tp1) {
                    phase("tp_allreduce");
                    allreduce_rank(rk, r, q, x_elems);
                    attn_out = rk.d_partial;
                    phase("attn_post");
                }
                if (post_fused) {
                    // Wave-15J: rmsnorm(attn_out, post_attention_norm) + add_inplace(d_x) in one launch (0-ULP).
                    prof_emit(launch_gemma4_ple_post_norm_add_scale(q, rk.d_x, attn_out, lw.post_attn_norm, nullptr,
                                                                    M, cfg.n_embd, cfg.rms_eps));
                } else {
                    launch_rmsnorm(q, attn_out, lw.post_attn_norm, rk.d_norm, M, cfg.n_embd, cfg.rms_eps);
                    launch_add_inplace(q, rk.d_x, rk.d_norm, x_elems);
                }

                // Wave-15J: the FFN tail below also applies layer_output_scale (non-PLE layers, post_fused).
                const float* tail_scale = post_fused && !has_ple ? lw.layer_output_scale : nullptr;
                phase("dense_ffn");
                if (!lw.is_moe) {
                    launch_rmsnorm(q, rk.d_x, lw.ffn_norm, rk.d_norm, M, cfg.n_embd, cfg.rms_eps);
                    dense_gate_up_geglu(q, lw, rk.d_norm, rk.d_gate, rk.d_up, rk.d_act, M);
                    float* ffn_out = tp1 ? rk.d_tmp : rk.d_partial;
                    project(q, lw.wdown, rk.d_act, ffn_out, cfg.n_embd, lw.n_ff, M);
                    if (!tp1) {
                        phase("tp_allreduce");
                        allreduce_rank(rk, r, q, x_elems);
                        ffn_out = rk.d_partial;
                        phase("ffn_post");
                    }
                    if (ple_fused || post_fused) {
                        // Wave-15I / 15J: rmsnorm(ffn_out, post_ffw_norm) + add_inplace(d_x) [* layer_output_scale]
                        // in one launch (0-ULP).
                        prof_emit(launch_gemma4_ple_post_norm_add_scale(q, rk.d_x, ffn_out, lw.post_ffn_norm, tail_scale,
                                                                        M, cfg.n_embd, cfg.rms_eps));
                    } else {
                        launch_rmsnorm(q, ffn_out, lw.post_ffn_norm, rk.d_norm, M, cfg.n_embd, cfg.rms_eps);
                        launch_add_inplace(q, rk.d_x, rk.d_norm, x_elems);
                    }
                } else {
#ifndef B70_XE_LPG
                    // Parallel Branch 1: Dense shared FFN -> post_ffw_norm_1 (TP > 1: partial -> d_partial[0, M*E))
                    launch_rmsnorm(q, rk.d_x, lw.ffn_norm, rk.d_norm, M, cfg.n_embd, cfg.rms_eps);
                    dense_gate_up_geglu(q, lw, rk.d_norm, rk.d_gate, rk.d_up, rk.d_act, M);
                    project(q, lw.wdown, rk.d_act, tp1 ? rk.d_tmp : rk.d_partial, cfg.n_embd, lw.n_ff, M);
                    if (tp1) launch_rmsnorm(q, rk.d_tmp, lw.post_ffw_norm_1, rk.d_dense_out, M, cfg.n_embd, cfg.rms_eps);

                    // Parallel Branch 2: Gemma 4 MoE Router + 128-Expert Top-8 GeGLU -> post_ffw_norm_2. The router is
                    // replicated, so every rank picks the same experts; rank r runs those in [e_lo, e_hi) and
                    // writes its partial to d_partial[M*E, 2*M*E) (TP > 1).
                    phase("moe_router");
                    launch_rmsnorm(q, rk.d_x, lw.router_scale, rk.d_norm, M, cfg.n_embd, cfg.rms_eps, inv_sqrt_e);
                    project(q, lw.w_router, rk.d_norm, rk.d_router_logits, cfg.expert_count, cfg.n_embd, M);
                    {
                        const auto route_plan = kernel_plan::ops_dispatch_plan();
                        int r_step = M;
#ifdef B70_GEMMA4_HAS_WIDE_MTP
                        if (serial_moe_rows_) r_step = ::b70::kVerifyChunkMax;   // keep M=1 softmax reduction for 256-expert models (P2-8)
#endif
                        for (int off = 0; off < M; off += r_step) {
                            const int n = std::min(r_step, M - off);
                            const size_t pair0 = static_cast<size_t>(off) * cfg.expert_used_count;
                            launch_moe_route(q, rk.d_router_logits + static_cast<size_t>(off) * cfg.expert_count, n,
                                             cfg.expert_count, cfg.expert_used_count, false, true, lw.down_exp_scale,
                                             rk.d_exp_ids + pair0, rk.d_exp_wts + pair0, route_plan);
                        }
                    }

                    launch_rmsnorm(q, rk.d_x, lw.pre_ffw_norm_2, rk.d_norm, M, cfg.n_embd, cfg.rms_eps);
                    float* moe_out = tp1 ? rk.d_tmp : rk.d_partial + x_elems;
                    const int e_lo = r * exp_local, e_hi = e_lo + exp_local;   // TP = 1: [0, expert_count)
                    const auto moe_rows = [&](int off, int M) {
                        const float* x_in = rk.d_norm + static_cast<size_t>(off) * cfg.n_embd;
                        const size_t pair0 = static_cast<size_t>(off) * cfg.expert_used_count;
                        const int32_t* exp_ids = rk.d_exp_ids + pair0;
                        const float* exp_wts = rk.d_exp_wts + pair0;
                        float* act = rk.d_moe_act + pair0 * cfg.expert_ff_len;
                        float* out = moe_out + static_cast<size_t>(off) * cfg.n_embd;
                        const bool esimd_m = M >= 1 && M <= 5 && cfg.expert_used_count == 8 && lw.fused_moe_gu &&
                                             cfg.n_embd % 32 == 0 && cfg.expert_ff_len % 32 == 0 &&
                                             gemma4_moe_esimd::enabled() && q.is_in_order();
                        const bool esimd_q8 = esimd_m && lw.w_gate_exps.type == GGML_Q8_0 && lw.w_down_exps.type == GGML_Q8_0;
                        const bool esimd_bf16 = esimd_m && !esimd_q8 &&
                                                lw.w_gate_exps.type == GGML_BF16 && lw.w_down_exps.type == GGML_BF16;
                        if (esimd_q8 || esimd_bf16) {
                            phase("moe_esimd");
                            const int32_t* ids = exp_ids;
                            if (!tp1) {
                                launch_rebase_expert_ids(q, exp_ids, rk.d_exp_ids_loc, M * cfg.expert_used_count, e_lo);
                                ids = rk.d_exp_ids_loc;
                            }
                            if (esimd_q8) {
                                gemma4_moe_esimd::launch_m(q, lw.w_gate_exps.ptr, lw.w_down_exps.ptr,
                                    x_in, ids, exp_wts, act, out,
                                    cfg.n_embd, cfg.expert_ff_len, M, exp_local);
                            } else {
                                gemma4_moe_esimd::launch_bf16_m(q, lw.w_gate_exps.ptr, lw.w_down_exps.ptr,
                                    x_in, ids, exp_wts, act, out,
                                    cfg.n_embd, cfg.expert_ff_len, M, exp_local);
                            }
                        } else if (lw.w_down_exps.type == GGML_Q5_1) {
                            // The two stages launch_moe_ffn runs for a down type without a grouped or XMX kernel (Q5_0).
                            phase("moe_ffn");
                            const bool exact_fp32 = lw.w_gate_exps.type == GGML_IQ1_S;
                            launch_moe_gate_up_act(q, lw.w_gate_exps.type, true,
                                                   lw.w_gate_exps.ptr, lw.fused_moe_gu ? nullptr : lw.w_up_exps.ptr,
                                                   x_in, exp_ids, act, M, cfg.expert_used_count,
                                                   cfg.expert_ff_len, cfg.n_embd, e_lo, e_hi, !exact_fp32,
                                                   kernel_plan::gemv_runtime_plan(), exact_fp32);
                            prof_emit(gemma4_q5_1::launch_moe_down_reduce(
                                q, lw.w_down_exps.ptr, act, exp_ids, exp_wts, out,
                                M, cfg.expert_used_count, cfg.n_embd, cfg.expert_ff_len, e_lo, e_hi));
                        } else {
                            phase("moe_ffn");
                            launch_moe_ffn(q, lw.w_gate_exps.type, lw.w_down_exps.type, true,
                                           lw.w_gate_exps.ptr, lw.fused_moe_gu ? nullptr : lw.w_up_exps.ptr, lw.w_down_exps.ptr,
                                           x_in, exp_ids, exp_wts, act, out,
                                           M, cfg.expert_used_count, cfg.expert_ff_len, cfg.n_embd, false, e_lo, e_hi,
                                           0, std::nullopt, false, kernel_plan::gemv_runtime_plan());
                        }
                    };
                    // W feeds all rows at once. In a WM pass every row must keep the kernel that it has alone: up to 5 rows for the
                    // ESIMD pair, up to 8 for the others.
                    int group = M;
#ifdef B70_GEMMA4_HAS_WIDE_MTP
                    if (serial_moe_rows_) {
                        const uint32_t gt = lw.w_gate_exps.type;
                        group = gt == lw.w_down_exps.type && (gt == GGML_Q8_0 || gt == GGML_BF16) ? 5 : ::b70::kVerifyChunkMax;
                    }
#endif
                    for (int off = 0; off < M; off += group) moe_rows(off, std::min(group, M - off));
                    if (!tp1) {
                        // ONE collective for both branches; each is summed before its own (non-linear) post-norm.
                        phase("tp_allreduce");
                        allreduce_rank(rk, r, q, 2 * x_elems);
                        launch_rmsnorm(q, rk.d_partial, lw.post_ffw_norm_1, rk.d_dense_out, M, cfg.n_embd, cfg.rms_eps);
                        moe_out = rk.d_partial + x_elems;
                        phase("moe_post");
                    }
                    if (post_fused) {
                        // Wave-15J: post_ffw_norm_2 + merge add + post_ffw_norm + residual add [* layer_output_scale]
                        // in one launch (0-ULP).
                        phase("moe_merge");
                        prof_emit(launch_gemma4_moe_merge_post_norm_add(q, rk.d_x, rk.d_dense_out, moe_out,
                                                                        lw.post_ffw_norm_2, lw.post_ffn_norm, tail_scale,
                                                                        M, cfg.n_embd, cfg.rms_eps));
                    } else {
                        launch_rmsnorm(q, moe_out, lw.post_ffw_norm_2, rk.d_moe_out, M, cfg.n_embd, cfg.rms_eps);

                        // Merge parallel branches -> post_ffw_norm -> residual add into d_x
                        phase("moe_merge");
                        launch_add_inplace(q, rk.d_dense_out, rk.d_moe_out, x_elems);
                        launch_rmsnorm(q, rk.d_dense_out, lw.post_ffn_norm, rk.d_norm, M, cfg.n_embd, cfg.rms_eps);
                        launch_add_inplace(q, rk.d_x, rk.d_norm, x_elems);
                    }
#else
                    throw std::logic_error("Xe-LPG does not support Gemma 4 MoE");
#endif
                }

                if (has_ple) {   // TP = 1 only
                    phase("ple");
                    const float* ple_l = d_ple_all + static_cast<size_t>(l) * M * cfg.n_embd_per_layer;
                    project(q, lw.ple_inp_gate, rk.d_x, d_ple_act, cfg.n_embd_per_layer, cfg.n_embd, M);
                    launch_geglu(q, d_ple_act, ple_l, d_ple_tmp, M, cfg.n_embd_per_layer);
                    project(q, lw.ple_proj, d_ple_tmp, rk.d_tmp, cfg.n_embd, cfg.n_embd_per_layer, M);
                    // Wave-15I: also produce layer l + 1's attn_norm input when that layer runs next on this tile and
                    // starts with it (not for picture tiles, whose d_x is reloaded per tile and layer).
                    // Nor across a slice boundary, where d_norm is not carried over.
                    const bool fuse_next = ple_fused && !Image && l + 1 < layer_limit && !rk.layers[l + 1].attn_skip && !slice_ends(l);
                    if (fuse_next) {
                        prof_emit(launch_gemma4_ple_tail_attn_norm(q, rk.d_x, rk.d_tmp, lw.ple_post_norm,
                                                                   lw.layer_output_scale, rk.layers[l + 1].attn_norm,
                                                                   rk.d_norm, M, cfg.n_embd, cfg.rms_eps));
                        attn_norm_ready = true;
                    } else {
                        prof_emit(launch_gemma4_ple_post_norm_add_scale(q, rk.d_x, rk.d_tmp, lw.ple_post_norm,
                                                              lw.layer_output_scale, M, cfg.n_embd, cfg.rms_eps));
                    }
                } else if (lw.layer_output_scale && !tail_scale) {
                    launch_scale_by_dev_scalar(q, rk.d_x, lw.layer_output_scale, x_elems);
                }
                if constexpr (Image) {
                    if (l + 1 < layer_limit)
                        q.memcpy(picture_hidden_[r] + size_t(pos0 - cur_pos) * cfg.n_embd, rk.d_x, x_elems * sizeof(float));
                }
            };
            for (int l = l_begin; l < l_end; ++l) {
                if constexpr (Image) {
                    // Dense layers stay causal and can compute/write each tile in order.
                    // SWA reads all future image keys, including keys beyond the 256-row GEMM scratch.
                    if (rk.layers[l].is_swa && rk.layers[l].has_kv) {
                        for (int off = 0; off < rows; off += MAX_PREFILL_CHUNK)
                            layer_tile(l, cur_pos + off, std::min(MAX_PREFILL_CHUNK, rows - off), true);
                        if (write_only_tail && l + 1 == layer_limit) break;
                    }
                    for (int off = 0; off < rows; off += MAX_PREFILL_CHUNK)
                        layer_tile(l, cur_pos + off, std::min(MAX_PREFILL_CHUNK, rows - off), false);
                } else
                {
                    layer_tile(l, cur_pos, M, false);
                    if (one_slice) continue;   // phase 2: the boundary is below, and phase 1 adds none
                    if (slice_ends(l)) {
                        if (attn_norm_ready) throw std::logic_error("Gemma4: attn_norm output crosses a layer slice boundary");
                        phase("layer_slice");
                        q.memcpy(d_slice_x_, rk.d_x, tile_elems * sizeof(float));   // end of this slice
                        q.memcpy(rk.d_x, d_slice_x_, tile_elems * sizeof(float));   // start of the next one
                    }
                }
            }
            if (save_slice_x) {
                if (attn_norm_ready) throw std::logic_error("Gemma4: attn_norm output crosses a layer slice boundary");
                phase("layer_slice");
                q.memcpy(d_slice_x_, rk.d_x, tile_elems * sizeof(float));   // the next slice loads it
            }
        };

        ProfAccum* const pr = active_prof_;
        if (tp1) {
            body(*this, 0, pr);
            return;
        }
        // TP > 1: the whole trunk in ONE run_parallel (2 collectives per layer, no host dispatch each). Verify mode is
        // thread-local, so each worker re-enters the caller's VerifyScope (same kernels as the TP = 1 path).
        const bool verify = ::b70::detail::verify_mode_flag();
        allreduce.run_parallel([&](int r) {
            ::b70::VerifyScope vs(verify);
            if (r == 0) body(*this, 0, pr);   // ProfAccum is single-threaded: rank 0 records
            else        body(peer(r), r, nullptr);
        });
    }

    // Rank r's weights on devs[r] (rank 0: also PLE; an untied lm_head or its shard). TP slices repack like whole
    // weights.
    void repack_planar_weights(int r) {
#ifdef B70_XE_LPG
        // The SIMD16 projection dispatcher accepts only raw GGUF layouts, including for untied heads.
        (void)r;
        return;
#else
        DeviceContext& rdev = devs[static_cast<size_t>(r)];
        std::vector<Layer>& rlayers = rank_layers(r);
        // Rank r's lm_head (rank 0's whole head, or its vocab shard when lm_shard; empty on ranks > 0 otherwise).
        // A tied head is a view of tok_embd (row-major for launch_embed_lookup) and is never repacked.
        DevWeight& rank_lm = r == 0 ? lm_head : peer(r).lm_head;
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

        auto for_each_2d_layer_weight = [&](auto&& fn) {
            if (has_ple && r == 0) fn(ple_model_proj);
            for (auto& lw : rlayers) {
                fn(lw.wq);
                fn(lw.wk);
                if (lw.has_wv) fn(lw.wv);
                fn(lw.wo);
                if (lw.fused_gu) {
                    fn(lw.wgu);
                } else {
                    fn(lw.wgate);
                    fn(lw.wup);
                }
                fn(lw.wdown);
                if (has_ple) {
                    fn(lw.ple_inp_gate);
                    fn(lw.ple_proj);
                }
                if (lw.is_moe) fn(lw.w_router);
            }
        };

        // Load-time lossless Q8_0 -> GGML_Q8_0_P (2D only; 0 B extra permanent VRAM).
        // NEVER repack tok_embd, and only repack lm_head when untied (launch_embed_lookup expects row-major).
        if (env_flag("B70_Q8_PLANAR", true)) {
            TmpRepackGuard tmp{rdev};
            const size_t lim = rdev.vram_limit();
            auto rp = [&](DevWeight& w) {
                if (!w.ptr || w.type != GGML_Q8_0 || w.n_experts != 1 || w.N <= 0 || w.K <= 0 || (w.K % 64) != 0) return;
                if (w.nbytes > tmp.cap && !vram_alloc_fits(lim, rdev.total_vram_bytes, w.nbytes)) return;
                repack_q8_0_dev_weight(rdev, w, tmp.ptr, tmp.cap);
            };
            for_each_2d_layer_weight(rp);
            if (!lm_tied && rank_lm.ptr) rp(rank_lm);
        }

        // Load-time lossless K-quant planar repacking (2D layers, untied lm_head, and 3D GeGLU MoE experts).
        if (env_flag("B70_KQUANT_PLANAR", true)) {
            const bool allow_q6k = env_flag("B70_Q6K_PLANAR", true);
            const bool allow_q5k = env_flag("B70_Q5K_PLANAR", false);
            const bool allow_q4k = env_flag("B70_Q4K_PLANAR", false);
            const bool allow_lm  = env_flag("B70_LM_HEAD_PLANAR", true);
            const int  min_moe_k = env_int("B70_MOE_PLANAR_MIN_K", 512);
            TmpRepackGuard tmp{rdev};
            auto rpk = [&](DevWeight& w) {
                repack_kquant_dev_weight(rdev, w, tmp.ptr, tmp.cap, allow_q6k, allow_q5k, allow_q4k);
            };
            for_each_2d_layer_weight(rpk);
            for (auto& lw : rlayers) {
                if (!lw.is_moe) continue;
                if (lw.w_gate_exps.K >= min_moe_k) rpk(lw.w_gate_exps);
                if (!lw.fused_moe_gu && lw.w_up_exps.K >= min_moe_k) rpk(lw.w_up_exps);
                if (lw.w_down_exps.K >= min_moe_k) rpk(lw.w_down_exps);
                if (!lw.fused_moe_gu && lw.w_gate_exps.type != lw.w_up_exps.type) {
                    throw std::runtime_error("Gemma4Graph: mismatched MoE gate/up weight types after planar repack");
                }
            }
            if (allow_lm && !lm_tied && rank_lm.ptr) rpk(rank_lm);
        }
#endif
    }
};

} // namespace b70
