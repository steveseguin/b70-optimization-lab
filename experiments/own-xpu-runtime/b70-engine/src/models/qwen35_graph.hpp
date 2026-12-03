#pragma once
// models/qwen35_graph.hpp — Native Hybrid Qwen 3.5 / Qwen 3.8 Graph with 1x / 2x / 4x TP!
// (3:1 Gated DeltaNet recurrent layers + Gated Full-Attention layers, FP16 & Q8_0 KV)
// Supports Qwen3.5-9B, Qwen3.6-9B, Qwen3.8-27B (Q4_K_M & Q8_0) across 1, 2, or 4 Arc Pro B70 cards.

#include "model_graph.hpp"
#include "../core/device.hpp"
#include "../core/xe2_gemv.hpp"
#include "../core/xe2_ops.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace b70 {

class Qwen35Graph final : public ModelGraph {
public:
    static constexpr int MAX_BATCH = 32;

    struct LayerShard {
        bool is_recurrent = true;
        float* attn_norm = nullptr;
        float* ffn_norm = nullptr; // GGUF tensor: post_attention_norm.weight

        // Full-attention weights (when !is_recurrent)
        DevWeight wq, wk, wv, wo;
        float* q_norm = nullptr;
        float* k_norm = nullptr;
        sycl::half* k_f16 = nullptr;
        sycl::half* v_f16 = nullptr;
        int8_t*     k_q8  = nullptr;
        sycl::half* k_sc  = nullptr;
        int8_t*     v_q8  = nullptr;
        sycl::half* v_sc  = nullptr;

        // Gated DeltaNet weights & persistent states (when is_recurrent)
        DevWeight wqkv;        // [E, 2*qk_dim + v_dim_loc] (Q,K replicated + local V shard)
        DevWeight wgate_attn;  // [E, v_dim_loc]
        DevWeight w_ssm_alpha; // [E, H_v_loc]
        DevWeight w_ssm_beta;  // [E, H_v_loc]
        DevWeight ssm_out;     // [v_dim_loc, E]
        float* ssm_conv1d  = nullptr; // [conv_dim_loc, 4]
        float* ssm_a       = nullptr; // [H_v_loc]
        float* ssm_dt_bias = nullptr; // [H_v_loc]
        float* ssm_norm    = nullptr; // [S]
        float* conv_state  = nullptr; // [conv_dim_loc, 3]
        float* ssm_state   = nullptr; // [H_v_loc, S, S]

        // Standard SwiGLU FFN
        DevWeight wgate, wup, wdown;
    };

    struct RankState {
        DevWeight tok_embd;
        DevWeight lm_head;
        float* output_norm = nullptr;
        std::vector<LayerShard> layers;

        int32_t* d_tokens = nullptr;
        int32_t* d_argmax = nullptr;
        float* d_x = nullptr;
        float* d_norm = nullptr;
        float* d_partial = nullptr;

        float* d_qfull = nullptr;
        float* d_q = nullptr;
        float* d_qgate = nullptr;
        float* d_k = nullptr;
        float* d_v = nullptr;
        float* d_attn = nullptr;

        float* d_qkv = nullptr;
        float* d_z = nullptr;
        float* d_alpha_raw = nullptr;
        float* d_beta_raw = nullptr;
        float* d_beta = nullptr;
        float* d_g = nullptr;
        float* d_gdn_q = nullptr;
        float* d_gdn_k = nullptr;
        float* d_gdn_v = nullptr;
        float* d_gdn_out = nullptr;
        float* d_gdn_norm = nullptr;

        float* d_gate = nullptr;
        float* d_up = nullptr;
        float* d_act = nullptr;
        float* d_logits = nullptr;
    };

    ModelConfig cfg;
    int max_ctx = 8192;
    bool q8_kv = false;
    int tp = 1;
    int cur_pos = 0;

    int h_local = 0;
    int kv_local = 0;
    int ff_local = 0;
    int H_k = 16;
    int H_v = 32;
    int hv_local = 32;
    int S = 128;
    int qk_dim = 2048;
    int v_dim_loc = 4096;
    int conv_dim_loc = 8192;

    std::vector<DeviceContext> devs;
    std::vector<RankState> ranks;
    TPAllReduce allreduce;

    Qwen35Graph(const GGUFFile& gguf, const std::vector<int>& cards, int ctx_limit, bool use_q8_kv)
        : cfg(gguf.cfg), q8_kv(use_q8_kv), tp(static_cast<int>(cards.size())) {
        if (cfg.expert_count > 0) {
            throw std::runtime_error("Qwen 3.5 MoE (expert_count=" + std::to_string(cfg.expert_count) +
                                     ") is not supported by dense Qwen35Graph");
        }
        if (cfg.ssm_conv_kernel != 4) {
            throw std::runtime_error("Qwen35Graph requires ssm_conv_kernel == 4 (got " + std::to_string(cfg.ssm_conv_kernel) + ")");
        }
        if (tp != 1 && tp != 2 && tp != 4) {
            throw std::runtime_error("Qwen35Graph supports TP of 1, 2, or 4 (got " + std::to_string(tp) + ")");
        }
        max_ctx = std::min(ctx_limit > 0 ? ctx_limit : 8192, cfg.max_ctx_train);
        if (q8_kv && (cfg.head_dim % 32 != 0)) {
            throw std::runtime_error("Q8 KV cache requires head_dim divisible by 32");
        }

        H_k = cfg.ssm_group_count;
        H_v = cfg.ssm_time_step_rank;
        S   = cfg.ssm_state_size;
        if (cfg.n_heads % tp != 0 || cfg.n_kv_heads % tp != 0 || cfg.n_ff % tp != 0 || H_v % tp != 0) {
            throw std::runtime_error("Qwen35 model dimensions not divisible by TP=" + std::to_string(tp));
        }

        h_local      = cfg.n_heads / tp;
        kv_local     = cfg.n_kv_heads / tp;
        ff_local     = cfg.n_ff / tp;
        hv_local     = H_v / tp;
        qk_dim       = H_k * S;
        v_dim_loc    = hv_local * S;
        conv_dim_loc = 2 * qk_dim + v_dim_loc;

        auto gpus = enumerate_intel_gpus();
        devs.reserve(tp);
        for (int c : cards) {
            if (c < 0 || c >= static_cast<int>(gpus.size())) {
                throw std::runtime_error("Invalid GPU card index " + std::to_string(c));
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

        for (int r = 0; r < tp; ++r) {
            const MappedFile* mf_r = (r == tp - 1) ? mf : nullptr;
            ranks[r].tok_embd = devs[r].upload_weight(emb_ti, stage, mf_r);
            ranks[r].layers.resize(cfg.n_layers);
        }
        ranks[0].output_norm = devs[0].upload_f32(out_norm_ti);
        if (out_w_ti) ranks[0].lm_head = devs[0].upload_weight(*out_w_ti, stage, mf);
        else          ranks[0].lm_head = ranks[0].tok_embd;

        const int q_dim_loc = h_local * cfg.head_dim;
        const int kv_dim_loc = kv_local * cfg.head_dim;
        const int kv_blks_loc = kv_dim_loc / 32;

        for (int l = 0; l < cfg.n_layers; ++l) {
            std::string pre = "blk." + std::to_string(l) + ".";
            bool is_rec = (l < static_cast<int>(cfg.layer_is_recurrent.size()))
                              ? cfg.layer_is_recurrent[l]
                              : ((l + 1) % cfg.full_attn_interval != 0);

            const TensorInfo& an_ti = gguf.require(pre + "attn_norm.weight");
            const TensorInfo& fn_ti = gguf.require(pre + "post_attention_norm.weight");
            const TensorInfo& wg_ti = gguf.require(pre + "ffn_gate.weight");
            const TensorInfo& wu_ti = gguf.require(pre + "ffn_up.weight");
            const TensorInfo& wd_ti = gguf.require(pre + "ffn_down.weight");

            if (!is_rec) {
                const TensorInfo& wq_ti = gguf.require(pre + "attn_q.weight");
                const TensorInfo& wk_ti = gguf.require(pre + "attn_k.weight");
                const TensorInfo& wv_ti = gguf.require(pre + "attn_v.weight");
                const TensorInfo& wo_ti = gguf.require(pre + "attn_output.weight");
                const TensorInfo* qn_ti = gguf.find(pre + "attn_q_norm.weight");
                const TensorInfo* kn_ti = gguf.find(pre + "attn_k_norm.weight");

                for (int r = 0; r < tp; ++r) {
                    auto& lw = ranks[r].layers[l];
                    const MappedFile* mf_r = (r == tp - 1) ? mf : nullptr;
                    lw.is_recurrent = false;
                    lw.attn_norm = devs[r].upload_f32(an_ti);
                    lw.ffn_norm  = devs[r].upload_f32(fn_ti);

                    if (tp == 1) {
                        lw.wq = devs[r].upload_weight(wq_ti, stage, mf_r);
                        lw.wk = devs[r].upload_weight(wk_ti, stage, mf_r);
                        lw.wv = devs[r].upload_weight(wv_ti, stage, mf_r);
                        lw.wo = devs[r].upload_weight(wo_ti, stage, mf_r);
                    } else {
                        lw.wq = devs[r].upload_weight_row_slice(wq_ti, r * 2 * q_dim_loc, 2 * q_dim_loc, stage, mf_r);
                        lw.wk = devs[r].upload_weight_row_slice(wk_ti, r * kv_dim_loc, kv_dim_loc, stage, mf_r);
                        lw.wv = devs[r].upload_weight_row_slice(wv_ti, r * kv_dim_loc, kv_dim_loc, stage, mf_r);
                        lw.wo = devs[r].upload_weight_col_slice(wo_ti, r * q_dim_loc, q_dim_loc, stage, mf_r);
                    }
                    if (qn_ti) lw.q_norm = devs[r].upload_f32(*qn_ti);
                    if (kn_ti) lw.k_norm = devs[r].upload_f32(*kn_ti);

                    size_t kv_elems = static_cast<size_t>(max_ctx) * kv_dim_loc;
                    if (!q8_kv) {
                        lw.k_f16 = devs[r].alloc_dev<sycl::half>(kv_elems);
                        lw.v_f16 = devs[r].alloc_dev<sycl::half>(kv_elems);
                    } else {
                        size_t sc_elems = static_cast<size_t>(max_ctx) * kv_blks_loc;
                        lw.k_q8 = devs[r].alloc_dev<int8_t>(kv_elems);
                        lw.k_sc = devs[r].alloc_dev<sycl::half>(sc_elems);
                        lw.v_q8 = devs[r].alloc_dev<int8_t>(kv_elems);
                        lw.v_sc = devs[r].alloc_dev<sycl::half>(sc_elems);
                    }
                }
            } else {
                const TensorInfo& wqkv_ti  = gguf.require(pre + "attn_qkv.weight");
                const TensorInfo& wga_ti   = gguf.require(pre + "attn_gate.weight");
                const TensorInfo& wa_ti    = gguf.require(pre + "ssm_alpha.weight");
                const TensorInfo& wb_ti    = gguf.require(pre + "ssm_beta.weight");
                const TensorInfo& wout_ti  = gguf.require(pre + "ssm_out.weight");
                const TensorInfo& conv_ti  = gguf.require(pre + "ssm_conv1d.weight");
                const TensorInfo& sa_ti    = gguf.require(pre + "ssm_a");
                const TensorInfo& dt_ti    = gguf.require(pre + "ssm_dt.bias");
                const TensorInfo& sn_ti    = gguf.require(pre + "ssm_norm.weight");

                size_t qkv_rb = ggml_row_bytes(wqkv_ti.type, wqkv_ti.ne[0]);
                for (int r = 0; r < tp; ++r) {
                    auto& lw = ranks[r].layers[l];
                    const MappedFile* mf_r = (r == tp - 1) ? mf : nullptr;
                    lw.is_recurrent = true;
                    lw.attn_norm = devs[r].upload_f32(an_ti);
                    lw.ffn_norm  = devs[r].upload_f32(fn_ti);

                    if (tp == 1) {
                        lw.wqkv        = devs[r].upload_weight(wqkv_ti, stage, mf_r);
                        lw.wgate_attn  = devs[r].upload_weight(wga_ti, stage, mf_r);
                        lw.w_ssm_alpha = devs[r].upload_weight(wa_ti, stage, mf_r);
                        lw.w_ssm_beta  = devs[r].upload_weight(wb_ti, stage, mf_r);
                        lw.ssm_out     = devs[r].upload_weight(wout_ti, stage, mf_r);
                        lw.ssm_conv1d  = devs[r].upload_f32(conv_ti);
                        lw.ssm_a       = devs[r].upload_f32(sa_ti);
                        lw.ssm_dt_bias = devs[r].upload_f32(dt_ti);
                    } else {
                        // Concatenate [Q,K (2*qk_dim)] + [local V shard (v_dim_loc)] into one contiguous DevWeight!
                        DevWeight w;
                        w.type = wqkv_ti.type;
                        w.K = static_cast<int>(wqkv_ti.ne[0]);
                        w.N = conv_dim_loc;
                        w.nbytes = qkv_rb * static_cast<size_t>(conv_dim_loc);
                        w.ptr = devs[r].alloc_dev<uint8_t>(w.nbytes);
                        size_t qk_bytes = qkv_rb * static_cast<size_t>(2 * qk_dim);
                        size_t v_bytes  = qkv_rb * static_cast<size_t>(v_dim_loc);
                        devs[r].upload_bytes_staged(w.ptr, wqkv_ti.host_ptr, qk_bytes, stage, mf_r);
                        const uint8_t* v_src = wqkv_ti.host_ptr + static_cast<size_t>(2 * qk_dim + r * v_dim_loc) * qkv_rb;
                        devs[r].upload_bytes_staged(w.ptr + qk_bytes, v_src, v_bytes, stage, mf_r);
                        lw.wqkv = w;

                        lw.wgate_attn  = devs[r].upload_weight_row_slice(wga_ti, r * v_dim_loc, v_dim_loc, stage, mf_r);
                        lw.w_ssm_alpha = devs[r].upload_weight_row_slice(wa_ti,  r * hv_local,  hv_local,  stage, mf_r);
                        lw.w_ssm_beta  = devs[r].upload_weight_row_slice(wb_ti,  r * hv_local,  hv_local,  stage, mf_r);
                        lw.ssm_out     = devs[r].upload_weight_col_slice(wout_ti, r * v_dim_loc, v_dim_loc, stage, mf_r);

                        // Concatenate ssm_conv1d [4, 2*qk_dim] + [4, v_dim_loc]
                        std::vector<float> conv_buf(static_cast<size_t>(conv_dim_loc) * 4);
                        const float* csrc = reinterpret_cast<const float*>(conv_ti.host_ptr);
                        std::memcpy(conv_buf.data(), csrc, static_cast<size_t>(2 * qk_dim) * 4 * sizeof(float));
                        std::memcpy(conv_buf.data() + static_cast<size_t>(2 * qk_dim) * 4,
                                    csrc + static_cast<size_t>(2 * qk_dim + r * v_dim_loc) * 4,
                                    static_cast<size_t>(v_dim_loc) * 4 * sizeof(float));
                        lw.ssm_conv1d = devs[r].alloc_dev<float>(conv_buf.size());
                        devs[r].q.memcpy(lw.ssm_conv1d, conv_buf.data(), conv_buf.size() * sizeof(float)).wait();

                        lw.ssm_a       = devs[r].upload_f32(sa_ti, r * hv_local, hv_local);
                        lw.ssm_dt_bias = devs[r].upload_f32(dt_ti, r * hv_local, hv_local);
                    }
                    lw.ssm_norm   = devs[r].upload_f32(sn_ti);
                    lw.conv_state = devs[r].alloc_dev<float>(static_cast<size_t>(conv_dim_loc) * 3);
                    lw.ssm_state  = devs[r].alloc_dev<float>(static_cast<size_t>(hv_local) * S * S);
                }
            }

            for (int r = 0; r < tp; ++r) {
                auto& lw = ranks[r].layers[l];
                const MappedFile* mf_r = (r == tp - 1) ? mf : nullptr;
                if (tp == 1) {
                    lw.wgate = devs[r].upload_weight(wg_ti, stage, mf_r);
                    lw.wup   = devs[r].upload_weight(wu_ti, stage, mf_r);
                    lw.wdown = devs[r].upload_weight(wd_ti, stage, mf_r);
                } else {
                    lw.wgate = devs[r].upload_weight_row_slice(wg_ti, r * ff_local, ff_local, stage, mf_r);
                    lw.wup   = devs[r].upload_weight_row_slice(wu_ti, r * ff_local, ff_local, stage, mf_r);
                    lw.wdown = devs[r].upload_weight_col_slice(wd_ti, r * ff_local, ff_local, stage, mf_r);
                }
                devs[r].q.wait();
            }
        }

        for (int r = 0; r < tp; ++r) {
            auto& rk = ranks[r];
            rk.d_tokens    = devs[r].alloc_dev<int32_t>(MAX_BATCH);
            rk.d_x         = devs[r].alloc_dev<float>(static_cast<size_t>(MAX_BATCH) * cfg.n_embd);
            rk.d_norm      = devs[r].alloc_dev<float>(static_cast<size_t>(MAX_BATCH) * cfg.n_embd);
            if (tp > 1) rk.d_partial = devs[r].alloc_dev<float>(static_cast<size_t>(MAX_BATCH) * cfg.n_embd);
            rk.d_qfull     = devs[r].alloc_dev<float>(static_cast<size_t>(MAX_BATCH) * 2 * q_dim_loc);
            rk.d_q         = devs[r].alloc_dev<float>(static_cast<size_t>(MAX_BATCH) * q_dim_loc);
            rk.d_qgate     = devs[r].alloc_dev<float>(static_cast<size_t>(MAX_BATCH) * q_dim_loc);
            rk.d_k         = devs[r].alloc_dev<float>(static_cast<size_t>(MAX_BATCH) * kv_dim_loc);
            rk.d_v         = devs[r].alloc_dev<float>(static_cast<size_t>(MAX_BATCH) * kv_dim_loc);
            rk.d_attn      = devs[r].alloc_dev<float>(static_cast<size_t>(MAX_BATCH) * q_dim_loc);
            rk.d_qkv       = devs[r].alloc_dev<float>(static_cast<size_t>(MAX_BATCH) * conv_dim_loc);
            rk.d_z         = devs[r].alloc_dev<float>(static_cast<size_t>(MAX_BATCH) * v_dim_loc);
            rk.d_alpha_raw = devs[r].alloc_dev<float>(static_cast<size_t>(MAX_BATCH) * hv_local);
            rk.d_beta_raw  = devs[r].alloc_dev<float>(static_cast<size_t>(MAX_BATCH) * hv_local);
            rk.d_beta      = devs[r].alloc_dev<float>(static_cast<size_t>(MAX_BATCH) * hv_local);
            rk.d_g         = devs[r].alloc_dev<float>(static_cast<size_t>(MAX_BATCH) * hv_local);
            rk.d_gdn_q     = devs[r].alloc_dev<float>(static_cast<size_t>(MAX_BATCH) * qk_dim);
            rk.d_gdn_k     = devs[r].alloc_dev<float>(static_cast<size_t>(MAX_BATCH) * qk_dim);
            rk.d_gdn_v     = devs[r].alloc_dev<float>(static_cast<size_t>(MAX_BATCH) * v_dim_loc);
            rk.d_gdn_out   = devs[r].alloc_dev<float>(static_cast<size_t>(MAX_BATCH) * v_dim_loc);
            rk.d_gdn_norm  = devs[r].alloc_dev<float>(static_cast<size_t>(MAX_BATCH) * v_dim_loc);
            rk.d_gate      = devs[r].alloc_dev<float>(static_cast<size_t>(MAX_BATCH) * ff_local);
            rk.d_up        = devs[r].alloc_dev<float>(static_cast<size_t>(MAX_BATCH) * ff_local);
            rk.d_act       = devs[r].alloc_dev<float>(static_cast<size_t>(MAX_BATCH) * ff_local);
            if (r == 0) {
                rk.d_argmax = devs[0].alloc_dev<int32_t>(1);
                rk.d_logits = devs[0].alloc_dev<float>(cfg.vocab_size);
            }
        }
        reset();
    }

    void reset() override {
        cur_pos = 0;
        for (int r = 0; r < tp; ++r) {
            for (auto& lw : ranks[r].layers) {
                if (lw.is_recurrent) {
                    devs[r].q.memset(lw.conv_state, 0, static_cast<size_t>(conv_dim_loc) * 3 * sizeof(float));
                    devs[r].q.memset(lw.ssm_state,  0, static_cast<size_t>(hv_local) * S * S * sizeof(float));
                }
            }
            devs[r].q.wait();
        }
    }

    int current_pos() const override { return cur_pos; }
    size_t total_vram_bytes() const override {
        size_t s = 0;
        for (const auto& d : devs) s += d.total_vram_bytes;
        return s;
    }

    int32_t forward_chunk(const int32_t* tokens, int M, bool compute_logits) override {
        if (M <= 0 || M > MAX_BATCH) throw std::runtime_error("Invalid chunk size");
        if (cur_pos + M > max_ctx) throw std::runtime_error("Context limit exceeded (" + std::to_string(max_ctx) + ")");

        const int q_dim_loc = h_local * cfg.head_dim;
        const int kv_dim_loc = kv_local * cfg.head_dim;
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(cfg.head_dim));
        const size_t x_elems = static_cast<size_t>(M) * cfg.n_embd;

        std::vector<float*> partial_ptrs(tp), x_ptrs(tp);
        for (int r = 0; r < tp; ++r) {
            partial_ptrs[r] = ranks[r].d_partial;
            x_ptrs[r] = ranks[r].d_x;
            devs[r].q.memcpy(ranks[r].d_tokens, tokens, sizeof(int32_t) * M);
            launch_embed_lookup(devs[r].q, ranks[r].tok_embd.type, ranks[r].tok_embd.ptr,
                                ranks[r].d_tokens, ranks[r].d_x, M, cfg.n_embd, 1.0f);
        }

        for (int l = 0; l < cfg.n_layers; ++l) {
            for (int r = 0; r < tp; ++r) {
                auto& q = devs[r].q;
                auto& rk = ranks[r];
                const auto& lw = rk.layers[l];

                launch_rmsnorm(q, rk.d_x, lw.attn_norm, rk.d_norm, M, cfg.n_embd, cfg.rms_eps);

                if (!lw.is_recurrent) {
                    launch_gemm(q, lw.wq.type, lw.wq.ptr, rk.d_norm, rk.d_qfull, 2 * q_dim_loc, cfg.n_embd, M);
                    launch_split_q_gate(q, rk.d_qfull, rk.d_q, rk.d_qgate, M, h_local, cfg.head_dim);
                    launch_gemm(q, lw.wk.type, lw.wk.ptr, rk.d_norm, rk.d_k, kv_dim_loc, cfg.n_embd, M);
                    launch_gemm(q, lw.wv.type, lw.wv.ptr, rk.d_norm, rk.d_v, kv_dim_loc, cfg.n_embd, M);

                    if (lw.q_norm) launch_head_rmsnorm(q, rk.d_q, lw.q_norm, M, h_local,  cfg.head_dim, cfg.rms_eps);
                    if (lw.k_norm) launch_head_rmsnorm(q, rk.d_k, lw.k_norm, M, kv_local, cfg.head_dim, cfg.rms_eps);

                    launch_rope(q, rk.d_q, M, h_local,  cfg.head_dim, cfg.rope_dim, cur_pos, cfg.rope_theta, true, nullptr);
                    launch_rope(q, rk.d_k, M, kv_local, cfg.head_dim, cfg.rope_dim, cur_pos, cfg.rope_theta, true, nullptr);

                    if (!q8_kv) {
                        launch_kv_write_f16(q, rk.d_k, rk.d_v, lw.k_f16, lw.v_f16, M, cur_pos, kv_local, cfg.head_dim);
                        launch_gqa_attn_impl<false>(
                            q, rk.d_q, lw.k_f16, lw.v_f16, nullptr, nullptr, nullptr, nullptr,
                            rk.d_attn, M, cur_pos, h_local, kv_local, cfg.head_dim, attn_scale, 0
                        );
                    } else {
                        launch_kv_write_q8(q, rk.d_k, rk.d_v, lw.k_q8, lw.k_sc, lw.v_q8, lw.v_sc, M, cur_pos, kv_local, cfg.head_dim);
                        launch_gqa_attn_impl<true>(
                            q, rk.d_q, nullptr, nullptr, lw.k_q8, lw.k_sc, lw.v_q8, lw.v_sc,
                            rk.d_attn, M, cur_pos, h_local, kv_local, cfg.head_dim, attn_scale, 0
                        );
                    }

                    launch_mul_sigmoid_gate(q, rk.d_attn, rk.d_qgate, static_cast<size_t>(M) * q_dim_loc);
                    if (tp == 1) launch_gemm(q, lw.wo.type, lw.wo.ptr, rk.d_attn, rk.d_x,       cfg.n_embd, q_dim_loc, M, nullptr, true);
                    else         launch_gemm(q, lw.wo.type, lw.wo.ptr, rk.d_attn, rk.d_partial, cfg.n_embd, q_dim_loc, M, nullptr, false);
                } else {
                    launch_gemm(q, lw.wqkv.type,        lw.wqkv.ptr,        rk.d_norm, rk.d_qkv,       conv_dim_loc, cfg.n_embd, M);
                    launch_gemm(q, lw.wgate_attn.type,  lw.wgate_attn.ptr,  rk.d_norm, rk.d_z,         v_dim_loc,    cfg.n_embd, M);
                    launch_gemm(q, lw.w_ssm_alpha.type, lw.w_ssm_alpha.ptr, rk.d_norm, rk.d_alpha_raw, hv_local,     cfg.n_embd, M);
                    launch_gemm(q, lw.w_ssm_beta.type,  lw.w_ssm_beta.ptr,  rk.d_norm, rk.d_beta_raw,  hv_local,     cfg.n_embd, M);

                    launch_gdn_beta_g(q, rk.d_alpha_raw, rk.d_beta_raw, lw.ssm_dt_bias, lw.ssm_a, rk.d_beta, rk.d_g, M, hv_local);
                    launch_conv1d_silu_split(q, rk.d_qkv, lw.ssm_conv1d, lw.conv_state, rk.d_gdn_q, rk.d_gdn_k, rk.d_gdn_v, M, qk_dim, v_dim_loc);
                    launch_head_l2_norm(q, rk.d_gdn_q, M, H_k, S, cfg.rms_eps);
                    launch_head_l2_norm(q, rk.d_gdn_k, M, H_k, S, cfg.rms_eps);
                    launch_gdn_step(q, rk.d_gdn_q, rk.d_gdn_k, rk.d_gdn_v, rk.d_g, rk.d_beta, lw.ssm_state, rk.d_gdn_out, M, H_k, hv_local, S, r * hv_local);
                    launch_gated_rmsnorm_silu(q, rk.d_gdn_out, rk.d_z, lw.ssm_norm, rk.d_gdn_norm, M, hv_local, S, cfg.rms_eps);
                    if (tp == 1) launch_gemm(q, lw.ssm_out.type, lw.ssm_out.ptr, rk.d_gdn_norm, rk.d_x,       cfg.n_embd, v_dim_loc, M, nullptr, true);
                    else         launch_gemm(q, lw.ssm_out.type, lw.ssm_out.ptr, rk.d_gdn_norm, rk.d_partial, cfg.n_embd, v_dim_loc, M, nullptr, false);
                }
            }
            if (tp > 1) allreduce.sum_and_add_residual(devs, partial_ptrs, x_ptrs, x_elems);

            for (int r = 0; r < tp; ++r) {
                auto& q = devs[r].q;
                auto& rk = ranks[r];
                const auto& lw = rk.layers[l];

                launch_rmsnorm(q, rk.d_x, lw.ffn_norm, rk.d_norm, M, cfg.n_embd, cfg.rms_eps);
                launch_gemm(q, lw.wgate.type, lw.wgate.ptr, rk.d_norm, rk.d_gate, ff_local, cfg.n_embd, M);
                launch_gemm(q, lw.wup.type,   lw.wup.ptr,   rk.d_norm, rk.d_up,   ff_local, cfg.n_embd, M);
                launch_swiglu(q, rk.d_gate, rk.d_up, rk.d_act, M, ff_local, false);
                if (tp == 1) launch_gemm(q, lw.wdown.type, lw.wdown.ptr, rk.d_act, rk.d_x,       cfg.n_embd, ff_local, M, nullptr, true);
                else         launch_gemm(q, lw.wdown.type, lw.wdown.ptr, rk.d_act, rk.d_partial, cfg.n_embd, ff_local, M, nullptr, false);
            }
            if (tp > 1) allreduce.sum_and_add_residual(devs, partial_ptrs, x_ptrs, x_elems);
        }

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
};

} // namespace b70
