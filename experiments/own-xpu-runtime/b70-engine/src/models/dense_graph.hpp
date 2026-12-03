#pragma once
// models/dense_graph.hpp — Unified Transformer Graph (llama, qwen2, qwen3, phi3, qwen3moe)
// Backed by experiments/own-xpu-runtime/shared/:
//   - Native 1x / 2x / 4x Tensor Parallelism (0-ULP pairwise TPAllReduce)
//   - Xe2 XMX DPAS exact-split prefill & wide-batch GEMM (M >= 8)
//   - Native Wide Batching (up to 32 concurrent sequences with independent slot KV caches)
//   - Native Qwen3 MoE (qwen3moe) routed experts (fused or separate gate/up)

#include "model_graph.hpp"
#include "../../../shared/device.hpp"
#include "../../../shared/tp_allreduce.hpp"
#include "../../../shared/xe2_gemv.hpp"
#include "../../../shared/xe2_ops.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace b70 {

class DenseGraph final : public ModelGraph {
public:
    static constexpr int MAX_BATCH = 64;

    struct LayerShard {
        float* attn_norm = nullptr;
        float* ffn_norm = nullptr;
        bool fused_qkv = false;
        DevWeight wqkv;
        DevWeight wq, wk, wv, wo;
        float* bq = nullptr;
        float* bk = nullptr;
        float* bv = nullptr;
        float* q_norm = nullptr;
        float* k_norm = nullptr;

        // Dense FFN (or MoE FFN when is_moe=true)
        bool is_moe = false;
        bool fused_ffn = false;
        DevWeight wgate, wup, wdown;

        // MoE tensors (qwen3moe)
        DevWeight w_router;
        bool fused_moe_gu = false;
        DevWeight w_gate_exps;
        DevWeight w_up_exps;
        DevWeight w_down_exps;

        // KV Cache: [max_slots * slot_ctx, kv_local, head_dim]
        sycl::half* k_f16 = nullptr;
        sycl::half* v_f16 = nullptr;
        int8_t*     k_q8  = nullptr;
        sycl::half* k_sc  = nullptr;
        int8_t*     v_q8  = nullptr;
        sycl::half* v_sc  = nullptr;
    };

    struct RankState {
        DevWeight tok_embd;
        DevWeight lm_head;
        float* output_norm = nullptr;
        float* rope_factors = nullptr;
        std::vector<LayerShard> layers;

        int32_t* d_tokens = nullptr;
        int32_t* d_slots = nullptr;
        int32_t* d_pos = nullptr;
        int32_t* d_argmax = nullptr;
        float* d_x = nullptr;
        float* d_norm = nullptr;
        float* d_partial = nullptr;
        float* d_qkv = nullptr;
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
    };

    ModelConfig cfg;
    int max_ctx = 8192;
    int wide_slots = 1;
    int slot_ctx = 8192;
    bool q8_kv = false;
    bool has_moe = false;
    int tp = 1;
    int h_local = 0;
    int kv_local = 0;
    int ff_local = 0;
    int exp_local = 0;
    int cur_pos = 0;

    std::vector<DeviceContext> devs;
    std::vector<RankState> ranks;
    TPAllReduce allreduce;

    DenseGraph(const GGUFFile& gguf, const std::vector<int>& cards, int ctx_limit, bool use_q8_kv, int num_slots = 1)
        : cfg(gguf.cfg), wide_slots(std::max(1, std::min(num_slots, MAX_BATCH))), q8_kv(use_q8_kv), tp(static_cast<int>(cards.size())) {
        has_moe = (cfg.expert_count > 0);
        if (tp != 1 && tp != 2 && tp != 4) {
            throw std::runtime_error("DenseGraph supports TP of 1, 2, or 4 (got " + std::to_string(tp) + ")");
        }
        slot_ctx = std::min(ctx_limit > 0 ? ctx_limit : 8192, cfg.max_ctx_train);
        max_ctx = slot_ctx;
        if (q8_kv && (cfg.head_dim % 32 != 0)) {
            throw std::runtime_error("Q8 KV cache requires head_dim divisible by 32");
        }
        if (cfg.n_heads % tp != 0 || cfg.n_kv_heads % tp != 0) {
            throw std::runtime_error("Model head dimensions not divisible by TP=" + std::to_string(tp));
        }
        if (!has_moe && cfg.n_ff % tp != 0) {
            throw std::runtime_error("Model FFN dimension not divisible by TP=" + std::to_string(tp));
        }
        if (has_moe && cfg.expert_count % tp != 0) {
            throw std::runtime_error("MoE expert_count not divisible by TP=" + std::to_string(tp));
        }

        h_local  = cfg.n_heads / tp;
        kv_local = cfg.n_kv_heads / tp;
        ff_local = has_moe ? cfg.expert_ff_len : (cfg.n_ff / tp);
        exp_local = has_moe ? (cfg.expert_count / tp) : 0;

        auto gpus = enumerate_intel_gpus();
        devs.reserve(tp);
        for (int c : cards) {
            if (c < 0 || c >= static_cast<int>(gpus.size())) {
                throw std::runtime_error("Invalid GPU card index " + std::to_string(c) +
                                         " (found " + std::to_string(gpus.size()) + " GPUs)");
            }
            devs.emplace_back(gpus[c], c);
        }
        ranks.resize(tp);
        if (tp > 1) allreduce.init(tp, static_cast<size_t>(MAX_BATCH) * cfg.n_embd);

        std::vector<uint8_t> stage(16u * 1024u * 1024u);
        const MappedFile* mf = &gguf.file;

        const TensorInfo& emb_ti = gguf.require("token_embd.weight");
        const TensorInfo& out_norm_ti = gguf.require("output_norm.weight");
        const TensorInfo* out_w_ti = gguf.find("output.weight");
        const TensorInfo* rope_ti = (slot_ctx > cfg.orig_ctx_len)
            ? gguf.find("rope_factors_long.weight")
            : gguf.find("rope_factors_short.weight");

        for (int r = 0; r < tp; ++r) {
            const MappedFile* mf_r = (r == tp - 1) ? mf : nullptr;
            ranks[r].tok_embd = devs[r].upload_weight(emb_ti, stage, mf_r);
            if (rope_ti) ranks[r].rope_factors = devs[r].upload_f32(*rope_ti);
            ranks[r].layers.resize(cfg.n_layers);
        }
        ranks[0].output_norm = devs[0].upload_f32(out_norm_ti);
        if (out_w_ti) ranks[0].lm_head = devs[0].upload_weight(*out_w_ti, stage, mf);
        else          ranks[0].lm_head = ranks[0].tok_embd;

        const int q_dim_full = cfg.n_heads * cfg.head_dim;
        const int kv_dim_full = cfg.n_kv_heads * cfg.head_dim;
        const int q_dim_loc = h_local * cfg.head_dim;
        const int kv_dim_loc = kv_local * cfg.head_dim;
        const int kv_blks_loc = kv_dim_loc / 32;
        const size_t total_kv_pos = static_cast<size_t>(wide_slots) * slot_ctx;
        bool any_fused_qkv = false;

        for (int l = 0; l < cfg.n_layers; ++l) {
            std::string pre = "blk." + std::to_string(l) + ".";
            const TensorInfo& an_ti = gguf.require(pre + "attn_norm.weight");
            const TensorInfo& fn_ti = gguf.require(pre + "ffn_norm.weight");
            const TensorInfo* qkv_ti = gguf.find(pre + "attn_qkv.weight");
            const TensorInfo* wq_ti = qkv_ti ? nullptr : &gguf.require(pre + "attn_q.weight");
            const TensorInfo* wk_ti = qkv_ti ? nullptr : &gguf.require(pre + "attn_k.weight");
            const TensorInfo* wv_ti = qkv_ti ? nullptr : &gguf.require(pre + "attn_v.weight");
            const TensorInfo* bq_ti = gguf.find(pre + "attn_q.bias");
            const TensorInfo* bk_ti = gguf.find(pre + "attn_k.bias");
            const TensorInfo* bv_ti = gguf.find(pre + "attn_v.bias");
            const TensorInfo& wo_ti = gguf.require(pre + "attn_output.weight");
            const TensorInfo* qn_ti = gguf.find(pre + "attn_q_norm.weight");
            const TensorInfo* kn_ti = gguf.find(pre + "attn_k_norm.weight");

            const TensorInfo* router_ti = gguf.find(pre + "ffn_gate_inp.weight");
            bool layer_moe = (has_moe && router_ti != nullptr);

            for (int r = 0; r < tp; ++r) {
                auto& lw = ranks[r].layers[l];
                const MappedFile* mf_r = (r == tp - 1) ? mf : nullptr;

                lw.attn_norm = devs[r].upload_f32(an_ti);
                lw.ffn_norm  = devs[r].upload_f32(fn_ti);

                if (qkv_ti) {
                    if (tp == 1) {
                        lw.fused_qkv = true; any_fused_qkv = true;
                        lw.wqkv = devs[r].upload_weight(*qkv_ti, stage, mf_r);
                    } else {
                        lw.wq = devs[r].upload_weight_row_slice(*qkv_ti, r * q_dim_loc, q_dim_loc, stage, nullptr);
                        lw.wk = devs[r].upload_weight_row_slice(*qkv_ti, q_dim_full + r * kv_dim_loc, kv_dim_loc, stage, nullptr);
                        lw.wv = devs[r].upload_weight_row_slice(*qkv_ti, q_dim_full + kv_dim_full + r * kv_dim_loc, kv_dim_loc, stage, mf_r);
                    }
                } else {
                    if (tp == 1) {
                        lw.wq = devs[r].upload_weight(*wq_ti, stage, mf_r);
                        lw.wk = devs[r].upload_weight(*wk_ti, stage, mf_r);
                        lw.wv = devs[r].upload_weight(*wv_ti, stage, mf_r);
                        if (bq_ti) lw.bq = devs[r].upload_f32(*bq_ti);
                        if (bk_ti) lw.bk = devs[r].upload_f32(*bk_ti);
                        if (bv_ti) lw.bv = devs[r].upload_f32(*bv_ti);
                    } else {
                        lw.wq = devs[r].upload_weight_row_slice(*wq_ti, r * q_dim_loc, q_dim_loc, stage, mf_r);
                        lw.wk = devs[r].upload_weight_row_slice(*wk_ti, r * kv_dim_loc, kv_dim_loc, stage, mf_r);
                        lw.wv = devs[r].upload_weight_row_slice(*wv_ti, r * kv_dim_loc, kv_dim_loc, stage, mf_r);
                        if (bq_ti) lw.bq = devs[r].upload_f32(*bq_ti, r * q_dim_loc, q_dim_loc);
                        if (bk_ti) lw.bk = devs[r].upload_f32(*bk_ti, r * kv_dim_loc, kv_dim_loc);
                        if (bv_ti) lw.bv = devs[r].upload_f32(*bv_ti, r * kv_dim_loc, kv_dim_loc);
                    }
                }

                if (tp == 1) lw.wo = devs[r].upload_weight(wo_ti, stage, mf_r);
                else         lw.wo = devs[r].upload_weight_col_slice(wo_ti, r * q_dim_loc, q_dim_loc, stage, mf_r);
                if (qn_ti) lw.q_norm = devs[r].upload_f32(*qn_ti);
                if (kn_ti) lw.k_norm = devs[r].upload_f32(*kn_ti);

                if (layer_moe) {
                    lw.is_moe = true;
                    lw.w_router = devs[r].upload_weight(*router_ti, stage, mf_r);
                    if (const TensorInfo* gu_ti = gguf.find(pre + "ffn_gate_up_exps.weight")) {
                        lw.fused_moe_gu = true;
                        lw.w_gate_exps = (tp == 1)
                            ? devs[r].upload_weight(*gu_ti, stage, mf_r)
                            : devs[r].upload_weight_expert_slice(*gu_ti, r * exp_local, exp_local, stage, mf_r);
                    } else {
                        const TensorInfo& ge_ti = gguf.require(pre + "ffn_gate_exps.weight");
                        const TensorInfo& ue_ti = gguf.require(pre + "ffn_up_exps.weight");
                        lw.w_gate_exps = (tp == 1)
                            ? devs[r].upload_weight(ge_ti, stage, mf_r)
                            : devs[r].upload_weight_expert_slice(ge_ti, r * exp_local, exp_local, stage, mf_r);
                        lw.w_up_exps = (tp == 1)
                            ? devs[r].upload_weight(ue_ti, stage, mf_r)
                            : devs[r].upload_weight_expert_slice(ue_ti, r * exp_local, exp_local, stage, mf_r);
                    }
                    const TensorInfo& de_ti = gguf.require(pre + "ffn_down_exps.weight");
                    lw.w_down_exps = (tp == 1)
                        ? devs[r].upload_weight(de_ti, stage, mf_r)
                        : devs[r].upload_weight_expert_slice(de_ti, r * exp_local, exp_local, stage, mf_r);
                } else {
                    const TensorInfo* wg_ti = gguf.find(pre + "ffn_gate.weight");
                    const TensorInfo& wu_ti = gguf.require(pre + "ffn_up.weight");
                    const TensorInfo& wd_ti = gguf.require(pre + "ffn_down.weight");
                    if (wg_ti) {
                        lw.fused_ffn = false;
                        if (tp == 1) {
                            lw.wgate = devs[r].upload_weight(*wg_ti, stage, mf_r);
                            lw.wup   = devs[r].upload_weight(wu_ti, stage, mf_r);
                        } else {
                            lw.wgate = devs[r].upload_weight_row_slice(*wg_ti, r * ff_local, ff_local, stage, mf_r);
                            lw.wup   = devs[r].upload_weight_row_slice(wu_ti,  r * ff_local, ff_local, stage, mf_r);
                        }
                    } else {
                        if (tp == 1) {
                            lw.fused_ffn = true;
                            lw.wup = devs[r].upload_weight(wu_ti, stage, mf_r);
                        } else {
                            lw.fused_ffn = false;
                            lw.wgate = devs[r].upload_weight_row_slice(wu_ti, r * ff_local, ff_local, stage, nullptr);
                            lw.wup   = devs[r].upload_weight_row_slice(wu_ti, cfg.n_ff + r * ff_local, ff_local, stage, mf_r);
                        }
                    }
                    if (tp == 1) lw.wdown = devs[r].upload_weight(wd_ti, stage, mf_r);
                    else         lw.wdown = devs[r].upload_weight_col_slice(wd_ti, r * ff_local, ff_local, stage, mf_r);
                }

                size_t kv_elems = total_kv_pos * kv_dim_loc;
                if (!q8_kv) {
                    lw.k_f16 = devs[r].alloc_dev<sycl::half>(kv_elems);
                    lw.v_f16 = devs[r].alloc_dev<sycl::half>(kv_elems);
                } else {
                    size_t sc_elems = total_kv_pos * kv_blks_loc;
                    lw.k_q8 = devs[r].alloc_dev<int8_t>(kv_elems);
                    lw.k_sc = devs[r].alloc_dev<sycl::half>(sc_elems);
                    lw.v_q8 = devs[r].alloc_dev<int8_t>(kv_elems);
                    lw.v_sc = devs[r].alloc_dev<sycl::half>(sc_elems);
                }
                devs[r].q.wait();
            }
        }

        for (int r = 0; r < tp; ++r) {
            auto& rk = ranks[r];
            rk.d_tokens = devs[r].alloc_dev<int32_t>(MAX_BATCH);
            rk.d_slots  = devs[r].alloc_dev<int32_t>(MAX_BATCH);
            rk.d_pos    = devs[r].alloc_dev<int32_t>(MAX_BATCH);
            rk.d_x      = devs[r].alloc_dev<float>(static_cast<size_t>(MAX_BATCH) * cfg.n_embd);
            rk.d_norm   = devs[r].alloc_dev<float>(static_cast<size_t>(MAX_BATCH) * cfg.n_embd);
            if (tp > 1) rk.d_partial = devs[r].alloc_dev<float>(static_cast<size_t>(MAX_BATCH) * cfg.n_embd);
            if (any_fused_qkv) rk.d_qkv = devs[r].alloc_dev<float>(static_cast<size_t>(MAX_BATCH) * (q_dim_loc + 2 * kv_dim_loc));
            rk.d_q      = devs[r].alloc_dev<float>(static_cast<size_t>(MAX_BATCH) * q_dim_loc);
            rk.d_k      = devs[r].alloc_dev<float>(static_cast<size_t>(MAX_BATCH) * kv_dim_loc);
            rk.d_v      = devs[r].alloc_dev<float>(static_cast<size_t>(MAX_BATCH) * kv_dim_loc);
            rk.d_attn   = devs[r].alloc_dev<float>(static_cast<size_t>(MAX_BATCH) * q_dim_loc);
            if (has_moe) {
                rk.d_router_logits = devs[r].alloc_dev<float>(static_cast<size_t>(MAX_BATCH) * cfg.expert_count);
                rk.d_exp_ids       = devs[r].alloc_dev<int32_t>(static_cast<size_t>(MAX_BATCH) * cfg.expert_used_count);
                rk.d_exp_wts       = devs[r].alloc_dev<float>(static_cast<size_t>(MAX_BATCH) * cfg.expert_used_count);
                rk.d_moe_act       = devs[r].alloc_dev<float>(static_cast<size_t>(MAX_BATCH) * cfg.expert_used_count * cfg.expert_ff_len);
            } else {
                rk.d_gate = devs[r].alloc_dev<float>(static_cast<size_t>(MAX_BATCH) * (2 * ff_local));
                rk.d_up   = devs[r].alloc_dev<float>(static_cast<size_t>(MAX_BATCH) * ff_local);
                rk.d_act  = devs[r].alloc_dev<float>(static_cast<size_t>(MAX_BATCH) * ff_local);
            }
            if (r == 0) {
                rk.d_argmax = devs[0].alloc_dev<int32_t>(MAX_BATCH);
                rk.d_logits = devs[0].alloc_dev<float>(static_cast<size_t>(wide_slots > 1 ? MAX_BATCH : 1) * cfg.vocab_size);
            }
            devs[r].q.wait();
        }
    }

    void reset() override { cur_pos = 0; }
    int current_pos() const override { return cur_pos; }
    size_t total_vram_bytes() const override {
        size_t s = 0; for (const auto& d : devs) s += d.total_vram_bytes; return s;
    }
    bool supports_wide_batch() const override { return true; }
    int max_wide_slots() const override { return wide_slots; }
    int slot_ctx_limit() const override { return slot_ctx; }

    int32_t forward_chunk(const int32_t* tokens, int M, bool compute_logits) override {
        if (M <= 0 || M > MAX_BATCH) throw std::runtime_error("Invalid chunk size");
        if (cur_pos + M > slot_ctx) throw std::runtime_error("Context limit exceeded (" + std::to_string(slot_ctx) + ")");
        run_layers(tokens, nullptr, nullptr, M, false);
        cur_pos += M;
        if (!compute_logits) return -1;

        auto& q0 = devs[0].q;
        auto& r0 = ranks[0];
        const float* last_x = r0.d_x + static_cast<size_t>(M - 1) * cfg.n_embd;
        launch_rmsnorm(q0, last_x, r0.output_norm, r0.d_norm, 1, cfg.n_embd, cfg.rms_eps);
        launch_gemm(q0, r0.lm_head.type, r0.lm_head.ptr, r0.d_norm, r0.d_logits, cfg.vocab_size, cfg.n_embd, 1);
        launch_argmax(q0, r0.d_logits, cfg.vocab_size, r0.d_argmax);
        int32_t next_tok = 0;
        q0.memcpy(&next_tok, r0.d_argmax, sizeof(int32_t)).wait();
        return next_tok;
    }

    // Wide-batch concurrent decode: B <= wide_slots sequences in ONE pass (XMX DPAS active for B >= 8!)
    void forward_wide_batch(
        const int32_t* tokens, const int32_t* slots, const int32_t* pos_arr, int B, int32_t* out_next_tokens
    ) override {
        if (B <= 0 || B > wide_slots || B > MAX_BATCH) throw std::runtime_error("Invalid wide batch size");
        for (int b = 0; b < B; ++b) {
            if (slots[b] < 0 || slots[b] >= wide_slots || pos_arr[b] < 0 || pos_arr[b] >= slot_ctx)
                throw std::runtime_error("Wide slot/pos out of bounds");
        }
        run_layers(tokens, slots, pos_arr, B, true);

        auto& q0 = devs[0].q;
        auto& r0 = ranks[0];
        launch_rmsnorm(q0, r0.d_x, r0.output_norm, r0.d_norm, B, cfg.n_embd, cfg.rms_eps);
        launch_gemm(q0, r0.lm_head.type, r0.lm_head.ptr, r0.d_norm, r0.d_logits, cfg.vocab_size, cfg.n_embd, B);
        launch_argmax_batched(q0, r0.d_logits, B, cfg.vocab_size, r0.d_argmax);
        q0.memcpy(out_next_tokens, r0.d_argmax, sizeof(int32_t) * B).wait();
    }

private:
    void run_layers(const int32_t* tokens, const int32_t* slots, const int32_t* pos_arr, int M, bool wide) {
        const int q_dim_loc = h_local * cfg.head_dim;
        const int kv_dim_loc = kv_local * cfg.head_dim;
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(cfg.head_dim));
        const size_t x_elems = static_cast<size_t>(M) * cfg.n_embd;

        std::vector<float*> partial_ptrs(tp), x_ptrs(tp);
        for (int r = 0; r < tp; ++r) {
            partial_ptrs[r] = ranks[r].d_partial;
            x_ptrs[r] = ranks[r].d_x;
            devs[r].q.memcpy(ranks[r].d_tokens, tokens, sizeof(int32_t) * M);
            if (wide) {
                devs[r].q.memcpy(ranks[r].d_slots, slots, sizeof(int32_t) * M);
                devs[r].q.memcpy(ranks[r].d_pos, pos_arr, sizeof(int32_t) * M);
            }
            launch_embed_lookup(devs[r].q, ranks[r].tok_embd.type, ranks[r].tok_embd.ptr,
                                ranks[r].d_tokens, ranks[r].d_x, M, cfg.n_embd, 1.0f);
        }

        for (int l = 0; l < cfg.n_layers; ++l) {
            for (int r = 0; r < tp; ++r) {
                auto& q = devs[r].q;
                auto& rk = ranks[r];
                const auto& lw = rk.layers[l];

                launch_rmsnorm(q, rk.d_x, lw.attn_norm, rk.d_norm, M, cfg.n_embd, cfg.rms_eps);
                if (lw.fused_qkv) {
                    launch_gemm(q, lw.wqkv.type, lw.wqkv.ptr, rk.d_norm, rk.d_qkv, q_dim_loc + 2 * kv_dim_loc, cfg.n_embd, M);
                    launch_split_qkv(q, rk.d_qkv, rk.d_q, rk.d_k, rk.d_v, M, q_dim_loc, kv_dim_loc);
                } else {
                    launch_gemm(q, lw.wq.type, lw.wq.ptr, rk.d_norm, rk.d_q, q_dim_loc,  cfg.n_embd, M, lw.bq);
                    launch_gemm(q, lw.wk.type, lw.wk.ptr, rk.d_norm, rk.d_k, kv_dim_loc, cfg.n_embd, M, lw.bk);
                    launch_gemm(q, lw.wv.type, lw.wv.ptr, rk.d_norm, rk.d_v, kv_dim_loc, cfg.n_embd, M, lw.bv);
                }
                if (lw.q_norm) launch_head_rmsnorm(q, rk.d_q, lw.q_norm, M, h_local,  cfg.head_dim, cfg.rms_eps);
                if (lw.k_norm) launch_head_rmsnorm(q, rk.d_k, lw.k_norm, M, kv_local, cfg.head_dim, cfg.rms_eps);

                if (wide) {
                    launch_rope_wide(q, rk.d_q, M, h_local,  cfg.head_dim, cfg.rope_dim, rk.d_pos, cfg.rope_theta, cfg.rope_neox, rk.rope_factors);
                    launch_rope_wide(q, rk.d_k, M, kv_local, cfg.head_dim, cfg.rope_dim, rk.d_pos, cfg.rope_theta, cfg.rope_neox, rk.rope_factors);
                    if (!q8_kv) {
                        launch_kv_write_wide_f16(q, rk.d_k, rk.d_v, lw.k_f16, lw.v_f16, M, rk.d_slots, rk.d_pos, slot_ctx, kv_local, cfg.head_dim);
                        launch_gqa_attn_wide_impl<false>(q, rk.d_q, lw.k_f16, lw.v_f16, nullptr, nullptr, nullptr, nullptr,
                                                         rk.d_attn, M, rk.d_slots, rk.d_pos, slot_ctx, h_local, kv_local, cfg.head_dim, attn_scale, 0);
                    } else {
                        launch_kv_write_wide_q8(q, rk.d_k, rk.d_v, lw.k_q8, lw.k_sc, lw.v_q8, lw.v_sc, M, rk.d_slots, rk.d_pos, slot_ctx, kv_local, cfg.head_dim);
                        launch_gqa_attn_wide_impl<true>(q, rk.d_q, nullptr, nullptr, lw.k_q8, lw.k_sc, lw.v_q8, lw.v_sc,
                                                        rk.d_attn, M, rk.d_slots, rk.d_pos, slot_ctx, h_local, kv_local, cfg.head_dim, attn_scale, 0);
                    }
                } else {
                    launch_rope(q, rk.d_q, M, h_local,  cfg.head_dim, cfg.rope_dim, cur_pos, cfg.rope_theta, cfg.rope_neox, rk.rope_factors);
                    launch_rope(q, rk.d_k, M, kv_local, cfg.head_dim, cfg.rope_dim, cur_pos, cfg.rope_theta, cfg.rope_neox, rk.rope_factors);
                    if (!q8_kv) {
                        launch_kv_write_f16(q, rk.d_k, rk.d_v, lw.k_f16, lw.v_f16, M, cur_pos, kv_local, cfg.head_dim);
                        launch_gqa_attn_impl<false>(q, rk.d_q, lw.k_f16, lw.v_f16, nullptr, nullptr, nullptr, nullptr,
                                                    rk.d_attn, M, cur_pos, h_local, kv_local, cfg.head_dim, attn_scale, 0);
                    } else {
                        launch_kv_write_q8(q, rk.d_k, rk.d_v, lw.k_q8, lw.k_sc, lw.v_q8, lw.v_sc, M, cur_pos, kv_local, cfg.head_dim);
                        launch_gqa_attn_impl<true>(q, rk.d_q, nullptr, nullptr, lw.k_q8, lw.k_sc, lw.v_q8, lw.v_sc,
                                                   rk.d_attn, M, cur_pos, h_local, kv_local, cfg.head_dim, attn_scale, 0);
                    }
                }

                if (tp == 1) launch_gemm(q, lw.wo.type, lw.wo.ptr, rk.d_attn, rk.d_x,       cfg.n_embd, q_dim_loc, M, nullptr, true);
                else         launch_gemm(q, lw.wo.type, lw.wo.ptr, rk.d_attn, rk.d_partial, cfg.n_embd, q_dim_loc, M, nullptr, false);
            }
            if (tp > 1) allreduce.sum_and_add_residual(devs, partial_ptrs, x_ptrs, x_elems);

            for (int r = 0; r < tp; ++r) {
                auto& q = devs[r].q;
                auto& rk = ranks[r];
                const auto& lw = rk.layers[l];

                launch_rmsnorm(q, rk.d_x, lw.ffn_norm, rk.d_norm, M, cfg.n_embd, cfg.rms_eps);
                if (lw.is_moe) {
                    int e_lo = r * exp_local;
                    int e_hi = e_lo + exp_local;
                    launch_gemm(q, lw.w_router.type, lw.w_router.ptr, rk.d_norm, rk.d_router_logits, cfg.expert_count, cfg.n_embd, M);
                    launch_moe_route(q, rk.d_router_logits, M, cfg.expert_count, cfg.expert_used_count,
                                     false, true, nullptr, rk.d_exp_ids, rk.d_exp_wts);
                    launch_moe_gate_up_act(q, lw.w_gate_exps.type, false,
                                           lw.w_gate_exps.ptr, lw.fused_moe_gu ? nullptr : lw.w_up_exps.ptr,
                                           rk.d_norm, rk.d_exp_ids, rk.d_moe_act,
                                           M, cfg.expert_used_count, cfg.expert_ff_len, cfg.n_embd, e_lo, e_hi);
                    if (tp == 1) {
                        launch_moe_down_reduce(q, lw.w_down_exps.type, lw.w_down_exps.ptr, rk.d_moe_act,
                                               rk.d_exp_ids, rk.d_exp_wts, rk.d_x,
                                               M, cfg.expert_used_count, cfg.n_embd, cfg.expert_ff_len, true, e_lo, e_hi);
                    } else {
                        launch_moe_down_reduce(q, lw.w_down_exps.type, lw.w_down_exps.ptr, rk.d_moe_act,
                                               rk.d_exp_ids, rk.d_exp_wts, rk.d_partial,
                                               M, cfg.expert_used_count, cfg.n_embd, cfg.expert_ff_len, false, e_lo, e_hi);
                    }
                } else {
                    if (lw.fused_ffn) {
                        launch_gemm(q, lw.wup.type, lw.wup.ptr, rk.d_norm, rk.d_gate, 2 * ff_local, cfg.n_embd, M);
                        launch_swiglu(q, rk.d_gate, nullptr, rk.d_act, M, ff_local, true);
                    } else {
                        launch_gemm(q, lw.wgate.type, lw.wgate.ptr, rk.d_norm, rk.d_gate, ff_local, cfg.n_embd, M);
                        launch_gemm(q, lw.wup.type,   lw.wup.ptr,   rk.d_norm, rk.d_up,   ff_local, cfg.n_embd, M);
                        launch_swiglu(q, rk.d_gate, rk.d_up, rk.d_act, M, ff_local, false);
                    }
                    if (tp == 1) launch_gemm(q, lw.wdown.type, lw.wdown.ptr, rk.d_act, rk.d_x,       cfg.n_embd, ff_local, M, nullptr, true);
                    else         launch_gemm(q, lw.wdown.type, lw.wdown.ptr, rk.d_act, rk.d_partial, cfg.n_embd, ff_local, M, nullptr, false);
                }
            }
            if (tp > 1) allreduce.sum_and_add_residual(devs, partial_ptrs, x_ptrs, x_elems);
        }
    }
};

} // namespace b70
