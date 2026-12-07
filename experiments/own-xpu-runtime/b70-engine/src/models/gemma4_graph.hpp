#pragma once
// models/gemma4_graph.hpp — Native Gemma 4 Dense (12B) AND MoE (26B-A4B: 128 experts, top-8 + parallel dense FFN)
// Backed by experiments/own-xpu-runtime/shared/:
//   - Mixed SWA (HD=256, W=1024) + Global (HD=512, K=V when attn_v absent, proportional RoPE)
//   - Unit-weight V-norm, attention scale=1.0, pre+post RMSNorms, GeGLU, layer_output_scale, logit softcap
//   - MoE branch (Gemma-4-26B-A4B): router RMSNorm * ffn_gate_inp.scale / sqrt(E) -> softmax -> top-8 renorm
//     -> per-expert ffn_down_exps.scale -> fused gate_up_exps GeGLU -> down_exps -> post_ffw_norm_2
//     merged with parallel dense FFN (post_ffw_norm_1) -> post_ffw_norm!
//   - Xe2 XMX DPAS exact-split prefill & Native Wide Batching (B <= 32 concurrent sequences)!

#include "model_graph.hpp"
#include "../../../shared/device.hpp"
#include "../../../shared/xe2_gemv.hpp"
#include "../../../shared/xe2_ops.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace b70 {

class Gemma4Graph final : public ModelGraph {
public:
    static constexpr int MAX_WIDE_BATCH = 64;
    static constexpr int MAX_PREFILL_CHUNK = 256;
    static constexpr int MAX_BATCH = MAX_WIDE_BATCH;

    struct Layer {
        bool is_swa = false;
        int head_dim = 256;
        int rope_dim = 256;
        int n_kv_heads = 8;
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

        // KV Cache: [wide_slots * slot_ctx, n_kv_heads, head_dim]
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
    int slot_ctx = 8192;
    bool q8_kv = false;
    bool has_moe = false;
    int cur_pos = 0;

    DeviceContext dev;
    DevWeight tok_embd;
    DevWeight lm_head;
    float* output_norm = nullptr;
    float* rope_freqs = nullptr;
    std::vector<Layer> layers;

    int32_t* d_tokens = nullptr;
    int32_t* d_slots = nullptr;
    int32_t* d_pos = nullptr;
    int32_t* d_argmax = nullptr;
    float* d_x = nullptr;
    float* d_norm = nullptr;
    float* d_tmp = nullptr;
    float* d_dense_out = nullptr;
    float* d_moe_out = nullptr;
    float* d_q = nullptr;
    float* d_k = nullptr;
    float* d_v = nullptr;
    float* d_attn = nullptr;
    float* d_gate = nullptr;
    float* d_up = nullptr;
    float* d_act = nullptr;
    float* d_logits = nullptr;

    // MoE scratch
    float* d_router_logits = nullptr;
    int32_t* d_exp_ids = nullptr;
    float* d_exp_wts = nullptr;
    float* d_moe_act = nullptr;

    Gemma4Graph(const GGUFFile& gguf, int card, int ctx_limit, bool use_q8_kv, int num_slots = 1)
        : cfg(gguf.cfg), wide_slots(std::max(1, std::min(num_slots, MAX_BATCH))), q8_kv(use_q8_kv) {
        if (cfg.shared_kv_layers > 0 || cfg.n_embd_per_layer > 0) {
            throw std::runtime_error("Gemma 4 PLE / shared-KV variant (E4B/E2B) is not yet supported by Gemma4Graph");
        }
        has_moe = (cfg.expert_count > 0);
        slot_ctx = std::min(ctx_limit > 0 ? ctx_limit : 8192, cfg.max_ctx_train);
        max_ctx = slot_ctx;

        auto gpus = enumerate_intel_gpus();
        if (card < 0 || card >= static_cast<int>(gpus.size())) {
            throw std::runtime_error("Invalid GPU card index " + std::to_string(card));
        }
        dev = DeviceContext(gpus[card], card);

        std::vector<uint8_t> stage(16u * 1024u * 1024u);
        const MappedFile* mf = &gguf.file;

        tok_embd = dev.upload_weight(gguf.require("token_embd.weight"), stage, mf);
        output_norm = dev.upload_f32(gguf.require("output_norm.weight"));
        if (const TensorInfo* out_w = gguf.find("output.weight")) lm_head = dev.upload_weight(*out_w, stage, mf);
        else                                                      lm_head = tok_embd;
        if (const TensorInfo* rf = gguf.find("rope_freqs.weight")) rope_freqs = dev.upload_f32(*rf);

        int max_q_dim = 0, max_kv_dim = 0;
        const size_t total_kv_pos = static_cast<size_t>(wide_slots) * slot_ctx;

        layers.resize(cfg.n_layers);
        for (int l = 0; l < cfg.n_layers; ++l) {
            auto& lw = layers[l];
            std::string pre = "blk." + std::to_string(l) + ".";
            lw.is_swa     = (l < static_cast<int>(cfg.layer_is_swa.size())) ? cfg.layer_is_swa[l] : false;
            lw.head_dim   = lw.is_swa ? cfg.head_dim_swa : cfg.head_dim;
            lw.rope_dim   = lw.is_swa ? cfg.rope_dim_swa : cfg.rope_dim;
            lw.rope_theta = lw.is_swa ? cfg.rope_theta_swa : cfg.rope_theta;
            lw.n_kv_heads = (l < static_cast<int>(cfg.layer_kv_heads.size())) ? cfg.layer_kv_heads[l] : cfg.n_kv_heads;
            if (q8_kv && (lw.head_dim % 32 != 0)) {
                throw std::runtime_error("Q8 KV cache requires head_dim divisible by 32");
            }

            lw.attn_norm      = dev.upload_f32(gguf.require(pre + "attn_norm.weight"));
            lw.post_attn_norm = dev.upload_f32(gguf.require(pre + "post_attention_norm.weight"));
            lw.ffn_norm       = dev.upload_f32(gguf.require(pre + "ffn_norm.weight"));
            lw.post_ffn_norm  = dev.upload_f32(gguf.require(pre + "post_ffw_norm.weight"));
            if (const TensorInfo* sc = gguf.find(pre + "layer_output_scale.weight")) {
                lw.layer_output_scale = dev.upload_f32(*sc);
            }

            lw.wq = dev.upload_weight(gguf.require(pre + "attn_q.weight"), stage, mf);
            lw.wk = dev.upload_weight(gguf.require(pre + "attn_k.weight"), stage, mf);
            if (const TensorInfo* wv_ti = gguf.find(pre + "attn_v.weight")) {
                lw.has_wv = true;
                lw.wv = dev.upload_weight(*wv_ti, stage, mf);
            } else {
                lw.has_wv = false;
            }
            lw.wo = dev.upload_weight(gguf.require(pre + "attn_output.weight"), stage, mf);
            if (const TensorInfo* qn = gguf.find(pre + "attn_q_norm.weight")) lw.q_norm = dev.upload_f32(*qn);
            if (const TensorInfo* kn = gguf.find(pre + "attn_k_norm.weight")) lw.k_norm = dev.upload_f32(*kn);

            lw.wgate = dev.upload_weight(gguf.require(pre + "ffn_gate.weight"), stage, mf);
            lw.wup   = dev.upload_weight(gguf.require(pre + "ffn_up.weight"), stage, mf);
            lw.wdown = dev.upload_weight(gguf.require(pre + "ffn_down.weight"), stage, mf);

            if (has_moe) {
                if (const TensorInfo* r_ti = gguf.find(pre + "ffn_gate_inp.weight")) {
                    lw.is_moe = true;
                    lw.w_router = dev.upload_weight(*r_ti, stage, mf);
                    if (const TensorInfo* rs = gguf.find(pre + "ffn_gate_inp.scale"))  lw.router_scale = dev.upload_f32(*rs);
                    if (const TensorInfo* ds = gguf.find(pre + "ffn_down_exps.scale")) lw.down_exp_scale = dev.upload_f32(*ds);
                    lw.pre_ffw_norm_2  = dev.upload_f32(gguf.require(pre + "pre_ffw_norm_2.weight"));
                    lw.post_ffw_norm_1 = dev.upload_f32(gguf.require(pre + "post_ffw_norm_1.weight"));
                    lw.post_ffw_norm_2 = dev.upload_f32(gguf.require(pre + "post_ffw_norm_2.weight"));
                    if (const TensorInfo* gu = gguf.find(pre + "ffn_gate_up_exps.weight")) {
                        lw.fused_moe_gu = true;
                        lw.w_gate_exps = dev.upload_weight(*gu, stage, mf);
                    } else {
                        lw.fused_moe_gu = false;
                        lw.w_gate_exps = dev.upload_weight(gguf.require(pre + "ffn_gate_exps.weight"), stage, mf);
                        lw.w_up_exps   = dev.upload_weight(gguf.require(pre + "ffn_up_exps.weight"), stage, mf);
                        if (lw.w_gate_exps.type != lw.w_up_exps.type || lw.w_gate_exps.N != lw.w_up_exps.N || lw.w_gate_exps.K != lw.w_up_exps.K) {
                            throw std::runtime_error("Mismatched ffn_gate_exps / ffn_up_exps type or shape at layer " + std::to_string(l));
                        }
                    }
                    lw.w_down_exps = dev.upload_weight(gguf.require(pre + "ffn_down_exps.weight"), stage, mf);
                }
            }

            int q_dim = cfg.n_heads * lw.head_dim;
            int kv_dim = lw.n_kv_heads * lw.head_dim;
            max_q_dim = std::max(max_q_dim, q_dim);
            max_kv_dim = std::max(max_kv_dim, kv_dim);

            size_t kv_elems = total_kv_pos * kv_dim;
            if (!q8_kv) {
                lw.k_f16 = dev.alloc_dev<sycl::half>(kv_elems);
                lw.v_f16 = dev.alloc_dev<sycl::half>(kv_elems);
            } else {
                size_t sc_elems = total_kv_pos * (kv_dim / 32);
                lw.k_q8 = dev.alloc_dev<int8_t>(kv_elems);
                lw.k_sc = dev.alloc_dev<sycl::half>(sc_elems);
                lw.v_q8 = dev.alloc_dev<int8_t>(kv_elems);
                lw.v_sc = dev.alloc_dev<sycl::half>(sc_elems);
            }
            dev.q.wait();
        }

        d_tokens = dev.alloc_dev<int32_t>(MAX_PREFILL_CHUNK);
        d_slots  = dev.alloc_dev<int32_t>(MAX_WIDE_BATCH);
        d_pos    = dev.alloc_dev<int32_t>(MAX_WIDE_BATCH);
        d_argmax = dev.alloc_dev<int32_t>(MAX_WIDE_BATCH);
        d_x      = dev.alloc_dev<float>(static_cast<size_t>(MAX_PREFILL_CHUNK) * cfg.n_embd);
        d_norm   = dev.alloc_dev<float>(static_cast<size_t>(MAX_PREFILL_CHUNK) * cfg.n_embd);
        d_tmp    = dev.alloc_dev<float>(static_cast<size_t>(MAX_PREFILL_CHUNK) * cfg.n_embd);
        d_q      = dev.alloc_dev<float>(static_cast<size_t>(MAX_PREFILL_CHUNK) * max_q_dim);
        d_k      = dev.alloc_dev<float>(static_cast<size_t>(MAX_PREFILL_CHUNK) * max_kv_dim);
        d_v      = dev.alloc_dev<float>(static_cast<size_t>(MAX_PREFILL_CHUNK) * max_kv_dim);
        d_attn   = dev.alloc_dev<float>(static_cast<size_t>(MAX_PREFILL_CHUNK) * max_q_dim);
        d_gate   = dev.alloc_dev<float>(static_cast<size_t>(MAX_PREFILL_CHUNK) * cfg.n_ff);
        d_up     = dev.alloc_dev<float>(static_cast<size_t>(MAX_PREFILL_CHUNK) * cfg.n_ff);
        d_act    = dev.alloc_dev<float>(static_cast<size_t>(MAX_PREFILL_CHUNK) * cfg.n_ff);
        d_logits = dev.alloc_dev<float>(static_cast<size_t>(wide_slots > 1 ? MAX_WIDE_BATCH : 1) * cfg.vocab_size);
        if (has_moe) {
            d_dense_out     = dev.alloc_dev<float>(static_cast<size_t>(MAX_PREFILL_CHUNK) * cfg.n_embd);
            d_moe_out       = dev.alloc_dev<float>(static_cast<size_t>(MAX_PREFILL_CHUNK) * cfg.n_embd);
            d_router_logits = dev.alloc_dev<float>(static_cast<size_t>(MAX_PREFILL_CHUNK) * cfg.expert_count);
            d_exp_ids       = dev.alloc_dev<int32_t>(static_cast<size_t>(MAX_PREFILL_CHUNK) * cfg.expert_used_count);
            d_exp_wts       = dev.alloc_dev<float>(static_cast<size_t>(MAX_PREFILL_CHUNK) * cfg.expert_used_count);
            d_moe_act       = dev.alloc_dev<float>(static_cast<size_t>(MAX_PREFILL_CHUNK) * cfg.expert_used_count * cfg.expert_ff_len);
        }
        dev.q.wait();
    }

    void reset() override { cur_pos = 0; }
    int current_pos() const override { return cur_pos; }
    size_t total_vram_bytes() const override { return dev.total_vram_bytes; }
    bool supports_wide_batch() const override { return true; }
    int max_wide_slots() const override { return wide_slots; }
    int slot_ctx_limit() const override { return slot_ctx; }

    int32_t forward_chunk(const int32_t* tokens, int M, bool compute_logits) override {
        if (M <= 0 || M > MAX_PREFILL_CHUNK) throw std::runtime_error("Invalid chunk size");
        if (cur_pos + M > slot_ctx) throw std::runtime_error("Context limit exceeded (" + std::to_string(slot_ctx) + ")");
        run_layers(tokens, nullptr, nullptr, M, false);
        cur_pos += M;
        if (!compute_logits) return -1;

        auto& q = dev.q;
        const float* last_x = d_x + static_cast<size_t>(M - 1) * cfg.n_embd;
        launch_rmsnorm(q, last_x, output_norm, d_norm, 1, cfg.n_embd, cfg.rms_eps);
        launch_gemm(q, lm_head.type, lm_head.ptr, d_norm, d_logits, cfg.vocab_size, cfg.n_embd, 1);
        if (cfg.final_logit_softcap > 0.0f) launch_logit_softcap(q, d_logits, cfg.vocab_size, cfg.final_logit_softcap);
        launch_argmax(q, d_logits, cfg.vocab_size, d_argmax);
        int32_t next_tok = 0;
        q.memcpy(&next_tok, d_argmax, sizeof(int32_t)).wait();
        return next_tok;
    }

    void forward_wide_batch(
        const int32_t* tokens, const int32_t* slots, const int32_t* pos_arr, int B, int32_t* out_next_tokens
    ) override {
        if (B <= 0 || B > wide_slots || B > MAX_BATCH) throw std::runtime_error("Invalid wide batch size");
        run_layers(tokens, slots, pos_arr, B, true);

        auto& q = dev.q;
        launch_rmsnorm(q, d_x, output_norm, d_norm, B, cfg.n_embd, cfg.rms_eps);
        launch_gemm(q, lm_head.type, lm_head.ptr, d_norm, d_logits, cfg.vocab_size, cfg.n_embd, B);
        if (cfg.final_logit_softcap > 0.0f) launch_logit_softcap(q, d_logits, B * cfg.vocab_size, cfg.final_logit_softcap);
        launch_argmax_batched(q, d_logits, B, cfg.vocab_size, d_argmax);
        q.memcpy(out_next_tokens, d_argmax, sizeof(int32_t) * B).wait();
    }

private:
    void run_layers(const int32_t* tokens, const int32_t* slots, const int32_t* pos_arr, int M, bool wide) {
        auto& q = dev.q;
        const size_t x_elems = static_cast<size_t>(M) * cfg.n_embd;
        const float emb_scale = std::sqrt(static_cast<float>(cfg.n_embd));
        const float inv_sqrt_e = 1.0f / emb_scale;

        q.memcpy(d_tokens, tokens, sizeof(int32_t) * M);
        if (wide) {
            q.memcpy(d_slots, slots, sizeof(int32_t) * M);
            q.memcpy(d_pos, pos_arr, sizeof(int32_t) * M);
        }
        launch_embed_lookup(q, tok_embd.type, tok_embd.ptr, d_tokens, d_x, M, cfg.n_embd, emb_scale);

        for (int l = 0; l < cfg.n_layers; ++l) {
            const auto& lw = layers[l];
            const int q_dim = cfg.n_heads * lw.head_dim;
            const int kv_dim = lw.n_kv_heads * lw.head_dim;
            const float* rf = lw.is_swa ? nullptr : rope_freqs;
            const int swa_win = lw.is_swa ? cfg.swa_window : 0;

            launch_rmsnorm(q, d_x, lw.attn_norm, d_norm, M, cfg.n_embd, cfg.rms_eps);
            launch_gemm(q, lw.wq.type, lw.wq.ptr, d_norm, d_q, q_dim,  cfg.n_embd, M);
            launch_gemm(q, lw.wk.type, lw.wk.ptr, d_norm, d_k, kv_dim, cfg.n_embd, M);
            if (lw.has_wv) launch_gemm(q, lw.wv.type, lw.wv.ptr, d_norm, d_v, kv_dim, cfg.n_embd, M);
            else           q.memcpy(d_v, d_k, static_cast<size_t>(M) * kv_dim * sizeof(float));

            launch_head_rmsnorm(q, d_q, lw.q_norm, M, cfg.n_heads,   lw.head_dim, cfg.rms_eps);
            launch_head_rmsnorm(q, d_k, lw.k_norm, M, lw.n_kv_heads, lw.head_dim, cfg.rms_eps);
            launch_head_rmsnorm(q, d_v, nullptr,   M, lw.n_kv_heads, lw.head_dim, cfg.rms_eps);

            if (wide) {
                launch_rope_wide(q, d_q, M, cfg.n_heads,   lw.head_dim, lw.rope_dim, d_pos, lw.rope_theta, true, rf);
                launch_rope_wide(q, d_k, M, lw.n_kv_heads, lw.head_dim, lw.rope_dim, d_pos, lw.rope_theta, true, rf);
                if (!q8_kv) {
                    launch_kv_write_wide_f16(q, d_k, d_v, lw.k_f16, lw.v_f16, M, d_slots, d_pos, slot_ctx, lw.n_kv_heads, lw.head_dim);
                    launch_gqa_attn_wide_impl<false>(q, d_q, lw.k_f16, lw.v_f16, nullptr, nullptr, nullptr, nullptr,
                                                     d_attn, M, d_slots, d_pos, slot_ctx, cfg.n_heads, lw.n_kv_heads, lw.head_dim, 1.0f, swa_win);
                } else {
                    launch_kv_write_wide_q8(q, d_k, d_v, lw.k_q8, lw.k_sc, lw.v_q8, lw.v_sc, M, d_slots, d_pos, slot_ctx, lw.n_kv_heads, lw.head_dim);
                    launch_gqa_attn_wide_impl<true>(q, d_q, nullptr, nullptr, lw.k_q8, lw.k_sc, lw.v_q8, lw.v_sc,
                                                    d_attn, M, d_slots, d_pos, slot_ctx, cfg.n_heads, lw.n_kv_heads, lw.head_dim, 1.0f, swa_win);
                }
            } else {
                launch_rope(q, d_q, M, cfg.n_heads,   lw.head_dim, lw.rope_dim, cur_pos, lw.rope_theta, true, rf);
                launch_rope(q, d_k, M, lw.n_kv_heads, lw.head_dim, lw.rope_dim, cur_pos, lw.rope_theta, true, rf);
                if (!q8_kv) {
                    launch_kv_write_f16(q, d_k, d_v, lw.k_f16, lw.v_f16, M, cur_pos, lw.n_kv_heads, lw.head_dim);
                    launch_gqa_attn_impl<false>(q, d_q, lw.k_f16, lw.v_f16, nullptr, nullptr, nullptr, nullptr,
                                                d_attn, M, cur_pos, cfg.n_heads, lw.n_kv_heads, lw.head_dim, 1.0f, swa_win);
                } else {
                    launch_kv_write_q8(q, d_k, d_v, lw.k_q8, lw.k_sc, lw.v_q8, lw.v_sc, M, cur_pos, lw.n_kv_heads, lw.head_dim);
                    launch_gqa_attn_impl<true>(q, d_q, nullptr, nullptr, lw.k_q8, lw.k_sc, lw.v_q8, lw.v_sc,
                                               d_attn, M, cur_pos, cfg.n_heads, lw.n_kv_heads, lw.head_dim, 1.0f, swa_win);
                }
            }

            launch_gemm(q, lw.wo.type, lw.wo.ptr, d_attn, d_tmp, cfg.n_embd, q_dim, M);
            launch_rmsnorm(q, d_tmp, lw.post_attn_norm, d_norm, M, cfg.n_embd, cfg.rms_eps);
            launch_add_inplace(q, d_x, d_norm, x_elems);

            if (!lw.is_moe) {
                launch_rmsnorm(q, d_x, lw.ffn_norm, d_norm, M, cfg.n_embd, cfg.rms_eps);
                launch_gemm(q, lw.wgate.type, lw.wgate.ptr, d_norm, d_gate, cfg.n_ff, cfg.n_embd, M);
                launch_gemm(q, lw.wup.type,   lw.wup.ptr,   d_norm, d_up,   cfg.n_ff, cfg.n_embd, M);
                launch_geglu(q, d_gate, d_up, d_act, M, cfg.n_ff);
                launch_gemm(q, lw.wdown.type, lw.wdown.ptr, d_act, d_tmp, cfg.n_embd, cfg.n_ff, M);
                launch_rmsnorm(q, d_tmp, lw.post_ffn_norm, d_norm, M, cfg.n_embd, cfg.rms_eps);
                launch_add_inplace(q, d_x, d_norm, x_elems);
            } else {
                // Parallel Branch 1: Dense shared FFN -> post_ffw_norm_1
                launch_rmsnorm(q, d_x, lw.ffn_norm, d_norm, M, cfg.n_embd, cfg.rms_eps);
                launch_gemm(q, lw.wgate.type, lw.wgate.ptr, d_norm, d_gate, cfg.n_ff, cfg.n_embd, M);
                launch_gemm(q, lw.wup.type,   lw.wup.ptr,   d_norm, d_up,   cfg.n_ff, cfg.n_embd, M);
                launch_geglu(q, d_gate, d_up, d_act, M, cfg.n_ff);
                launch_gemm(q, lw.wdown.type, lw.wdown.ptr, d_act, d_tmp, cfg.n_embd, cfg.n_ff, M);
                launch_rmsnorm(q, d_tmp, lw.post_ffw_norm_1, d_dense_out, M, cfg.n_embd, cfg.rms_eps);

                // Parallel Branch 2: Gemma 4 MoE Router + 128-Expert Top-8 GeGLU -> post_ffw_norm_2
                launch_rmsnorm(q, d_x, lw.router_scale, d_norm, M, cfg.n_embd, cfg.rms_eps, inv_sqrt_e);
                launch_gemm(q, lw.w_router.type, lw.w_router.ptr, d_norm, d_router_logits, cfg.expert_count, cfg.n_embd, M);
                launch_moe_route(q, d_router_logits, M, cfg.expert_count, cfg.expert_used_count,
                                 false, true, lw.down_exp_scale, d_exp_ids, d_exp_wts);

                launch_rmsnorm(q, d_x, lw.pre_ffw_norm_2, d_norm, M, cfg.n_embd, cfg.rms_eps);
                launch_moe_ffn(q, lw.w_gate_exps.type, lw.w_down_exps.type, true,
                               lw.w_gate_exps.ptr, lw.fused_moe_gu ? nullptr : lw.w_up_exps.ptr, lw.w_down_exps.ptr,
                               d_norm, d_exp_ids, d_exp_wts, d_moe_act, d_tmp,
                               M, cfg.expert_used_count, cfg.expert_ff_len, cfg.n_embd, false, 0, cfg.expert_count);
                launch_rmsnorm(q, d_tmp, lw.post_ffw_norm_2, d_moe_out, M, cfg.n_embd, cfg.rms_eps);

                // Merge parallel branches -> post_ffw_norm -> residual add into d_x
                launch_add_inplace(q, d_dense_out, d_moe_out, x_elems);
                launch_rmsnorm(q, d_dense_out, lw.post_ffn_norm, d_norm, M, cfg.n_embd, cfg.rms_eps);
                launch_add_inplace(q, d_x, d_norm, x_elems);
            }

            if (lw.layer_output_scale) launch_scale_by_dev_scalar(q, d_x, lw.layer_output_scale, x_elems);
        }
    }
};

} // namespace b70
