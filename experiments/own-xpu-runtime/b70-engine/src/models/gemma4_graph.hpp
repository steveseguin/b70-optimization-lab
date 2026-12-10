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
#include "../../../shared/xe2_gemma4_moe_esimd.hpp"
#include "../../../shared/xe2_ops.hpp"
#if defined(B70_HAS_L0_BCS_INTEROP)
#include "../../../shared/xe2_vmm_kv.hpp"
#endif
#include "gemma4_mtp.hpp"
#include "gemma4_ple_ops.hpp"
#include "gemma4_shared_kv_ops.hpp"
#include "dense_graph.hpp" // hc_glue: shared host prefix cache drivers

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace b70 {

class Gemma4Graph final : public ModelGraph {
public:
    bool supports_sampling() const override { return true; }   // Wave-10B: single-sequence logits path
    static constexpr int MAX_WIDE_BATCH = 64;
    static constexpr int MAX_PREFILL_CHUNK = 256;
    static constexpr int MAX_BATCH = MAX_WIDE_BATCH;

    struct Layer {
        bool is_swa = false;
        bool has_kv = true;
        int kv_source = 0;
        int head_dim = 256;
        int rope_dim = 256;
        int n_kv_heads = 8;
        int n_ff = 0;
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
    int slot_ctx = 8192;
    bool q8_kv = false;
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
    int n_layer_kv_from_start = 0;
    int cur_pos = 0;
    std::array<int, MAX_WIDE_BATCH> wide_slot_len{};

    DeviceContext dev;
    DevWeight tok_embd;
    DevWeight lm_head;
    float* output_norm = nullptr;
    float* rope_freqs = nullptr;
    std::vector<Layer> layers;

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
        if (cfg.shared_kv_layers < 0 || cfg.shared_kv_layers >= cfg.n_layers) {
            throw std::runtime_error("Gemma4Graph: invalid shared_kv_layers=" + std::to_string(cfg.shared_kv_layers));
        }
        n_layer_kv_from_start = cfg.n_layers - cfg.shared_kv_layers;
        has_ple = (cfg.n_embd_per_layer > 0);
        has_moe = (cfg.expert_count > 0);
        slot_ctx = std::min(ctx_limit > 0 ? ctx_limit : 8192, cfg.max_ctx_train);
        max_ctx = slot_ctx;

        auto gpus = enumerate_intel_gpus();
        if (card < 0 || card >= static_cast<int>(gpus.size())) {
            throw std::runtime_error("Invalid GPU card index " + std::to_string(card));
        }
        dev = DeviceContext(gpus[card], card);
        const char* fuse_env = std::getenv("B70_GEMMA4_FUSE_SHARED_KV_NORM");
        fuse_shared_kv_norm = dev.q.is_in_order() && !(fuse_env && fuse_env[0] == '0' && fuse_env[1] == '\0');

        std::vector<uint8_t> stage(16u * 1024u * 1024u);
        const MappedFile* mf = &gguf.file;

        tok_embd = dev.upload_weight(gguf.require("token_embd.weight"), stage, mf);
        output_norm = dev.upload_f32(gguf.require("output_norm.weight"));
        if (const TensorInfo* out_w = gguf.find("output.weight")) lm_head = dev.upload_weight(*out_w, stage, mf);
        else                                                      lm_head = tok_embd;
        if (const TensorInfo* rf = gguf.find("rope_freqs.weight")) rope_freqs = dev.upload_f32(*rf);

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
            dequant_row(ple_emb_type, ple_table_ptr, first_block.data(), block_elems);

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

        int max_q_dim = 0, max_kv_dim = 0, max_ff = cfg.n_ff;
        const size_t total_kv_pos = static_cast<size_t>(wide_slots) * slot_ctx;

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
        init_vmm_kv();

        for (int l = 0; l < cfg.n_layers; ++l) {
            auto& lw = layers[l];
            std::string pre = "blk." + std::to_string(l) + ".";
            lw.attn_norm      = dev.upload_f32(gguf.require(pre + "attn_norm.weight"));
            lw.post_attn_norm = dev.upload_f32(gguf.require(pre + "post_attention_norm.weight"));
            lw.ffn_norm       = dev.upload_f32(gguf.require(pre + "ffn_norm.weight"));
            lw.post_ffn_norm  = dev.upload_f32(gguf.require(pre + "post_ffw_norm.weight"));
            if (const TensorInfo* sc = gguf.find(pre + "layer_output_scale.weight")) {
                lw.layer_output_scale = dev.upload_f32(*sc);
            }

            lw.wq = dev.upload_weight(gguf.require(pre + "attn_q.weight"), stage, mf);
            if (lw.has_kv) {
                lw.wk = dev.upload_weight(gguf.require(pre + "attn_k.weight"), stage, mf);
                if (const TensorInfo* wv_ti = gguf.find(pre + "attn_v.weight")) {
                    lw.has_wv = true;
                    lw.wv = dev.upload_weight(*wv_ti, stage, mf);
                } else {
                    lw.has_wv = false;
                }
                if (const TensorInfo* kn = gguf.find(pre + "attn_k_norm.weight")) lw.k_norm = dev.upload_f32(*kn);
            }
            lw.wo = dev.upload_weight(gguf.require(pre + "attn_output.weight"), stage, mf);
            if (const TensorInfo* qn = gguf.find(pre + "attn_q_norm.weight")) lw.q_norm = dev.upload_f32(*qn);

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
            lw.wgate = dev.upload_weight(gate, stage, mf);
            lw.wup   = dev.upload_weight(up, stage, mf);
            lw.wdown = dev.upload_weight(down, stage, mf);
            lw.n_ff  = lw.wgate.N;
            max_ff   = std::max(max_ff, lw.n_ff);

            if (has_ple) {
                lw.ple_inp_gate = dev.upload_weight(gguf.require(pre + "inp_gate.weight"), stage, mf);
                lw.ple_proj     = dev.upload_weight(gguf.require(pre + "proj.weight"), stage, mf);
                const auto& post_norm = gguf.require(pre + "post_norm.weight");
                if (lw.ple_inp_gate.K != cfg.n_embd || lw.ple_inp_gate.N != cfg.n_embd_per_layer ||
                    lw.ple_proj.K != cfg.n_embd_per_layer || lw.ple_proj.N != cfg.n_embd ||
                    post_norm.ne[0] != static_cast<uint64_t>(cfg.n_embd) ||
                    post_norm.ne[1] != 1 || post_norm.ne[2] != 1 || post_norm.ne[3] != 1) {
                    throw std::runtime_error("PLE tensor shape mismatch at layer " + std::to_string(l));
                }
                lw.ple_post_norm = dev.upload_f32(post_norm);
            }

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

            if (lw.has_kv) {
                size_t kv_elems = total_kv_pos * kv_dim;
                if (!q8_kv) {
                    if (!lw.k_f16) {
                        lw.k_f16 = dev.alloc_dev<sycl::half>(kv_elems);
                        lw.v_f16 = dev.alloc_dev<sycl::half>(kv_elems);
                    }
                } else {
                    size_t sc_elems = total_kv_pos * (kv_dim / 32);
                    if (!lw.k_q8) lw.k_q8 = dev.alloc_dev<int8_t>(kv_elems);
                    lw.k_sc = dev.alloc_dev<sycl::half>(sc_elems);
                    if (!lw.v_q8) lw.v_q8 = dev.alloc_dev<int8_t>(kv_elems);
                    lw.v_sc = dev.alloc_dev<sycl::half>(sc_elems);
                }
            }
            dev.q.wait();
        }

        repack_planar_weights();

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
        d_gate   = dev.alloc_dev<float>(static_cast<size_t>(MAX_PREFILL_CHUNK) * max_ff);
        d_up     = dev.alloc_dev<float>(static_cast<size_t>(MAX_PREFILL_CHUNK) * max_ff);
        d_act    = dev.alloc_dev<float>(static_cast<size_t>(MAX_PREFILL_CHUNK) * max_ff);
        // Single-sequence calls score one row; wide calls reject B > wide_slots.
        d_logits = dev.alloc_dev<float>(static_cast<size_t>(wide_slots) * cfg.vocab_size);
        if (has_ple) {
            h_ple_stage.resize(static_cast<size_t>(MAX_PREFILL_CHUNK) * ple_total_dim);
            d_ple_tok  = dev.alloc_dev<float>(static_cast<size_t>(MAX_PREFILL_CHUNK) * ple_total_dim);
            d_ple_proj = dev.alloc_dev<float>(static_cast<size_t>(MAX_PREFILL_CHUNK) * ple_total_dim);
            d_ple_all  = dev.alloc_dev<float>(static_cast<size_t>(MAX_PREFILL_CHUNK) * ple_total_dim);
            d_ple_act  = dev.alloc_dev<float>(static_cast<size_t>(MAX_PREFILL_CHUNK) * cfg.n_embd_per_layer);
            d_ple_tmp  = dev.alloc_dev<float>(static_cast<size_t>(MAX_PREFILL_CHUNK) * cfg.n_embd_per_layer);
        }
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

    void reset() override {
        cur_pos = 0;
        mtp_h_valid_ = false;
        wide_slot_len.fill(0);
        hc.on_reset();
#if defined(B70_HAS_L0_BCS_INTEROP)
        if (!vmm_groups.empty()) {
            dev.q.wait_and_throw();
            vmm_committed.fill(0);
            for (const auto& entry : vmm_groups) {
                const auto& group = entry.second;
                for (int i = 0; i < group.slot_count(wide_slots); ++i) group.pool->release_slot(i);
            }
        }
#endif
    }
    int current_pos() const override { return cur_pos; }

    // ---- Wave-10A host prefix cache: K/V rows [0..pos) of ONLY the KV-owning layers (has_kv; shared-KV layers read
    // layers[kv_source] and are never copied twice), each with its own n_kv_heads x head_dim (256 SWA / 512 full).
    // SWA layers index the same linear slot_ctx buffer as full attention, so the whole prefix is saved (exact; no
    // stale rows below the window). PLE is computed per token from tok_id + h: there is no recurrent state.
    // VMM K/V rows bounce through d_x; Q8_0 scale buffers are plain allocations.
    hc_glue::GraphHostCache hc;
    void set_serve_mode(bool serve) override { hc.serve_mode = serve; hc.init("Gemma4", wide_slots); }
    bool supports_host_prefill() const override { return hc.active(wide_slots); }
    PrefillCacheStats last_prefill_stats() const override { return hc.last; }
    int32_t prefill_tokens(const int32_t* tokens, size_t n, int max_chunk) override {
        // A full prefix hit returns the cached next token without a forward pass: no target h row then, and the
        // first generation step runs plain (that step captures h). forward_chunk re-validates it otherwise.
        mtp_h_valid_ = false;
        return hc_glue::prefill(*this, tokens, n, max_chunk, MAX_PREFILL_CHUNK);
    }
    void finish_request() override {
        if (hc.active(wide_slots)) (void)hc_glue::save_snapshot(*this, /*next_tok=*/-1);
        if (spec_stats_ && mtp_ && mtp_req_steps_ > 0) {
            std::fprintf(stderr, "[Gemma4 MTP] request: steps=%lld drafted=%lld accepted=%lld (%.2f%%) tok/step=%.3f\n",
                         mtp_req_steps_, mtp_req_drafted_, mtp_req_accepted_,
                         100.0 * static_cast<double>(mtp_req_accepted_) / static_cast<double>(std::max(1LL, mtp_req_drafted_)),
                         static_cast<double>(mtp_req_tokens_) / static_cast<double>(mtp_req_steps_));
        }
        mtp_req_steps_ = mtp_req_drafted_ = mtp_req_accepted_ = mtp_req_tokens_ = 0;
    }
    int hc_wide_slots() const noexcept { return wide_slots; }
    int hc_max_ctx() const noexcept { return slot_ctx; }
    HostCacheKey hc_key() const noexcept { return hc_glue::make_key(q8_kv); }
    int hc_ranks() const noexcept { return 1; }
    sycl::queue& hc_queue(int /*r*/) { return dev.q; }
    template <class Fn>
    size_t hc_visit(int /*r*/, int pos, Fn&& fn) {
        size_t off = 0;
        auto emit = [&](void* p, size_t bytes, bool vmm) {
            if (!p || bytes == 0) return;
            fn(p, off, bytes, vmm);
            off += bytes;
        };
        for (Layer& lw : layers) {
            if (!lw.has_kv) continue;
            const size_t kv_dim = static_cast<size_t>(lw.n_kv_heads) * static_cast<size_t>(lw.head_dim);
            hc_glue::emit_kv(emit, q8_kv, static_cast<size_t>(pos), kv_dim, lw.k_f16, lw.v_f16, lw.k_q8, lw.k_sc,
                             lw.v_q8, lw.v_sc);
        }
        return off;
    }
    void hc_copy(int /*r*/, bool to_dev, void* dev_ptr, uint8_t* host_ptr, size_t bytes, bool vmm) {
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
        ensure_vmm_kv(0, pos);
    }
    void hc_after_restore(int pos) {
        cur_pos = pos;
        wide_slot_len[0] = pos;
    }

    size_t total_vram_bytes() const override {
        size_t bytes = dev.total_vram_bytes;
#if defined(B70_HAS_L0_BCS_INTEROP)
        for (const auto& entry : vmm_groups) bytes += entry.second.pool->total_physical_allocated_bytes();
#endif
        return bytes;
    }
    bool supports_wide_batch() const override { return true; }
    int max_wide_slots() const override { return wide_slots; }
    int slot_ctx_limit() const override { return slot_ctx; }

    int32_t forward_chunk(const int32_t* tokens, int M, bool compute_logits) override {
        if (M <= 0 || M > MAX_PREFILL_CHUNK) throw std::runtime_error("Invalid chunk size");
        if (M > slot_ctx - cur_pos) throw std::runtime_error("Context limit exceeded (" + std::to_string(slot_ctx) + ")");
        ProfStep prof_step(this, M == 1 ? prof_decode_ : prof_prefill_, M);
        run_layers(tokens, nullptr, nullptr, M, false, !compute_logits && skip_kv_shared_suffix);
        cur_pos += M;
        wide_slot_len[0] = cur_pos;
        hc.on_tokens(wide_slots, tokens, M);
        mtp_h_valid_ = false;
        if (!compute_logits) return -1;

        auto& q = dev.q;
        const float* last_x = d_x + static_cast<size_t>(M - 1) * cfg.n_embd;
        launch_rmsnorm(q, last_x, output_norm, d_norm, 1, cfg.n_embd, cfg.rms_eps);
        if (mtp_) {
            // gemma4-assistant h input = the target's post-output_norm hidden row (llama.cpp gemma4.cpp h_nextn).
            q.memcpy(mtp_->d_h, d_norm, static_cast<size_t>(cfg.n_embd) * sizeof(float));
            mtp_h_valid_ = true;
        }
        {
            Gemma4ProfSpan ps(q, active_prof_, "lm_head");
            launch_gemm(q, lm_head.type, lm_head.ptr, d_norm, d_logits, cfg.vocab_size, cfg.n_embd, 1);
            if (cfg.final_logit_softcap > 0.0f) launch_logit_softcap(q, d_logits, cfg.vocab_size, cfg.final_logit_softcap);
        }
        Gemma4ProfSpan sample_span(q, active_prof_, "argmax_sample");
        if (sampling_active()) return sample_last_row_1rank(q, d_logits, cfg.vocab_size, cur_pos);
        launch_argmax(q, d_logits, cfg.vocab_size, d_argmax);
        int32_t next_tok = 0;
        q.memcpy(&next_tok, d_argmax, sizeof(int32_t));
        q.wait_and_throw();
        return next_tok;
    }

    void forward_wide_batch(
        const int32_t* tokens, const int32_t* slots, const int32_t* pos_arr, int B, int32_t* out_next_tokens
    ) override {
        if (B <= 0 || B > wide_slots || B > MAX_BATCH) throw std::runtime_error("Invalid wide batch size");
        if (!slots || !pos_arr || !out_next_tokens) throw std::invalid_argument("Null Gemma4 wide batch buffer");
        std::array<bool, MAX_WIDE_BATCH> seen{};
        for (int b = 0; b < B; ++b) {
            const int slot = slots[b];
            if (slot < 0 || slot >= wide_slots) throw std::out_of_range("Gemma4 wide slot out of range");
            if (seen[slot]) throw std::invalid_argument("Duplicate Gemma4 wide slot");
            seen[slot] = true;
            const int pos = pos_arr[b];
            if (pos < 0 || pos >= slot_ctx || pos > wide_slot_len[slot]) {
                throw std::out_of_range("Gemma4 wide position outside valid KV prefix");
            }
        }
        hc.invalidate(); // slot-0 KV no longer tracks the single-sequence token history
        mtp_h_valid_ = false;
        ProfStep prof_step(this, prof_decode_, B);
        run_layers(tokens, slots, pos_arr, B, true);

        auto& q = dev.q;
        launch_rmsnorm(q, d_x, output_norm, d_norm, B, cfg.n_embd, cfg.rms_eps);
        {
            Gemma4ProfSpan ps(q, active_prof_, "lm_head");
            launch_gemm(q, lm_head.type, lm_head.ptr, d_norm, d_logits, cfg.vocab_size, cfg.n_embd, B);
            if (cfg.final_logit_softcap > 0.0f) launch_logit_softcap(q, d_logits, B * cfg.vocab_size, cfg.final_logit_softcap);
        }
        Gemma4ProfSpan sample_span(q, active_prof_, "argmax_sample");
        launch_argmax_batched(q, d_logits, B, cfg.vocab_size, d_argmax);
        q.memcpy(out_next_tokens, d_argmax, sizeof(int32_t) * B);
        q.wait_and_throw();
        for (int b = 0; b < B; ++b) wide_slot_len[slots[b]] = pos_arr[b] + 1;
        cur_pos = wide_slot_len[0];
    }

    // ---- Wave-12A: official gemma4-assistant MTP drafter (gemma4_mtp.hpp). One sequence; the drafter reads the
    // target's last SWA and last full-attention K/V, so rollback of rejected drafts is just cur_pos (pure KV).
    void attach_mtp(const std::string& path, int k) {
        if (k < 0 || k > Gemma4Mtp::MAX_DRAFT)
            throw std::invalid_argument("Gemma-4 MTP: draft depth must be 0..4 (got " + std::to_string(k) + ")");
        if (wide_slots != 1)
            throw std::invalid_argument("Gemma-4 MTP drafting needs --slots 1 (got " + std::to_string(wide_slots) + ")");
        if (!dev.q.is_in_order()) throw std::runtime_error("Gemma-4 MTP needs an in-order queue");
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
        ti.rms_eps = cfg.rms_eps;
        ti.swa_kv = view(cfg.n_layers - 2);
        ti.full_kv = view(cfg.n_layers - 1);
        mtp_ = std::make_unique<Gemma4Mtp>(dev, path, ti);
        const size_t rows = static_cast<size_t>(Gemma4Mtp::MAX_DRAFT + 1);
        d_vlogits = dev.alloc_dev<float>(rows * static_cast<size_t>(cfg.vocab_size));
        d_vids = dev.alloc_dev<int32_t>(rows);
        dev.q.wait_and_throw();
        mtp_k_ = k;
        mtp_h_valid_ = false;
        std::fprintf(stderr, "[Gemma4] spec=gemma4-mtp(k=%d) drafter=%s (assistant n_embd=%d heads=%d ff=%d, "
                             "shared KV: SWA<-L%d full<-L%d, VRAM total %.2f GiB) layout: %s\n",
                     mtp_k_, path.c_str(), mtp_->n_embd, mtp_->n_heads, mtp_->n_ff, cfg.n_layers - 2, cfg.n_layers - 1,
                     static_cast<double>(dev.total_vram_bytes) / (1024.0 * 1024.0 * 1024.0),
                     mtp_->layout_summary().c_str());
    }
    bool supports_mtp() const override { return mtp_ && mtp_k_ > 0; }
    int mtp_draft_count() const override { return mtp_ ? mtp_k_ : 0; }
    void set_spec_stats(bool on) override { spec_stats_ = on; }
    bool set_runtime_option(const std::string& key, int val) override {
        if ((key == "mtp" || key == "spec") && mtp_ && val >= 0 && val <= Gemma4Mtp::MAX_DRAFT) {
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
        if (out_drafted) *out_drafted = 0;
        if (out_accepted) *out_accepted = 0;
        out_tokens.clear();
        if (max_new <= 0) return;
        const int P = cur_pos;
        int k = std::min({mtp_ ? mtp_k_ : 0, max_new - 1, slot_ctx - P - 1});
        if (!mtp_h_valid_ || P <= 0 || k <= 0) {
            out_tokens.assign(1, forward_chunk(&cur_tok, 1, true));   // its own decode prof step
            if (mtp_) { ++mtp_req_steps_; ++mtp_req_tokens_; }
            return;
        }
        validate_token_ids(&cur_tok, 1, cfg.vocab_size);
        int32_t toks[Gemma4Mtp::MAX_DRAFT + 1];
        toks[0] = cur_tok;
        ProfStep prof_step(this, prof_decode_, 1);
        mtp_->draft(dev.q, tok_embd, cur_tok, P, k, toks + 1, active_prof_);
        const int M = 1 + k;

        auto& q = dev.q;
        {
            ::b70::VerifyScope vs;
            run_layers(toks, nullptr, nullptr, M, false, false);
            launch_rmsnorm(q, d_x, output_norm, d_norm, M, cfg.n_embd, cfg.rms_eps);
            Gemma4ProfSpan ps(q, active_prof_, "lm_head");
            launch_gemm(q, lm_head.type, lm_head.ptr, d_norm, d_vlogits, cfg.vocab_size, cfg.n_embd, M);
            if (cfg.final_logit_softcap > 0.0f)
                launch_logit_softcap(q, d_vlogits, M * cfg.vocab_size, cfg.final_logit_softcap);
        }
        std::optional<Gemma4ProfSpan> sample_span;
        if (active_prof_) sample_span.emplace(q, active_prof_, "argmax_sample");
        int32_t tgt[Gemma4Mtp::MAX_DRAFT + 1];
        if (sampling_active()) {
            uint64_t abs_pos[Gemma4Mtp::MAX_DRAFT + 1];
            std::vector<std::vector<int32_t>> hist(static_cast<size_t>(M));
            for (int m = 0; m < M; ++m) {
                abs_pos[m] = static_cast<uint64_t>(P + m);
                hist[static_cast<size_t>(m)] = sampling_row_history(toks + 1, static_cast<size_t>(m));
            }
            uint32_t picks[Gemma4Mtp::MAX_DRAFT + 1];
            sampler::sample_rows_1rank(q, d_vlogits, static_cast<uint32_t>(M), static_cast<uint32_t>(cfg.vocab_size),
                                       sampling_, abs_pos, hist, picks, &sampler_scratch_);
            for (int m = 0; m < M; ++m) tgt[m] = picks[m] == sampler::kNoToken ? 0 : static_cast<int32_t>(picks[m]);
        } else {
            launch_argmax_batched(q, d_vlogits, M, cfg.vocab_size, d_vids);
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
        hc.on_tokens(wide_slots, toks, commit);
        q.memcpy(mtp_->d_h, d_norm + static_cast<size_t>(commit - 1) * cfg.n_embd,
                 static_cast<size_t>(cfg.n_embd) * sizeof(float));
        mtp_h_valid_ = true;
        if (out_drafted) *out_drafted = k;
        if (out_accepted) *out_accepted = commit - 1;
        ++mtp_req_steps_;
        mtp_req_drafted_ += k;
        mtp_req_accepted_ += commit - 1;
        mtp_req_tokens_ += commit;
    }

    ~Gemma4Graph() override {
        if (!prof_on_) return;
        try { dev.q.wait(); } catch (...) {}
        prof_prefill_.report(stderr);
        prof_decode_.report(stderr);
    }

private:
    // ---- Wave-12B B70_PROF=1 buckets (Qwen4Graph-style ProfAccum; nothing is recorded when B70_PROF is unset) ----
    const bool prof_on_ = b70_prof_enabled();
    ProfAccum prof_prefill_{"gemma4_prefill", prof_on_};
    ProfAccum prof_decode_{"gemma4_decode", prof_on_};
    ProfAccum* active_prof_ = nullptr;   // set for one forward / MTP step; run_layers and the drafter read it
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

    std::unique_ptr<Gemma4Mtp> mtp_;   // device buffers belong to dev (declared earlier, destroyed later)
    int mtp_k_ = 0;
    bool mtp_h_valid_ = false;
    bool spec_stats_ = false;
    long long mtp_req_steps_ = 0, mtp_req_drafted_ = 0, mtp_req_accepted_ = 0, mtp_req_tokens_ = 0;
    float* d_vlogits = nullptr;
    int32_t* d_vids = nullptr;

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
            const size_t dim = static_cast<size_t>(lw.n_kv_heads) * lw.head_dim;
            const size_t row = dim * (q8_kv ? sizeof(int8_t) : sizeof(sycl::half));
            const size_t scales = q8_kv ? (dim / 32) * sizeof(sycl::half) : 0;
            static_bytes += 2 * (row + scales) * slot_ctx * wide_slots;
            groups[row].owners.push_back(l);
        }
        if (!forced && static_bytes < (64ULL << 20)) return;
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
                                                         limit, dev.total_mem() - limit);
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

    void run_layers(const int32_t* tokens, const int32_t* slots, const int32_t* pos_arr, int M, bool wide, bool kv_only = false) {
        auto& q = dev.q;
        const size_t x_elems = static_cast<size_t>(M) * cfg.n_embd;
        const float emb_scale = std::sqrt(static_cast<float>(cfg.n_embd));
        const float inv_sqrt_e = 1.0f / emb_scale;

        validate_token_ids(tokens, M, cfg.vocab_size);
        if (wide) {
            for (int m = 0; m < M; ++m) ensure_vmm_kv(slots[m], pos_arr[m] + 1);
        } else {
            ensure_vmm_kv(0, cur_pos + M);
        }
        const int writer_ple_dim = n_layer_kv_from_start * cfg.n_embd_per_layer;
        const bool prefix_ple = has_ple && trim_ple_token_staging && !wide && kv_only &&
            n_layer_kv_from_start < cfg.n_layers &&
            gemma4_ple_can_decode_prefix(ple_emb_type, writer_ple_dim);
        const int token_dim = prefix_ple ? writer_ple_dim : ple_total_dim;
        if (has_ple) {
            for (int m = 0; m < M; ++m) {
                const int32_t tok = tokens[m];
                if (tok < 0 || static_cast<int64_t>(tok) >= ple_n_rows) {
                    throw std::out_of_range("Gemma4Graph: token id out of range for per_layer_token_embd");
                }
                const uint8_t* src = ple_table_ptr + static_cast<size_t>(tok) * ple_row_bytes;
                dequant_row(ple_emb_type, src,
                            h_ple_stage.data() + static_cast<size_t>(m) * token_dim,
                            token_dim);
            }
        }
        try {
            q.memcpy(d_tokens, tokens, sizeof(int32_t) * M);
            if (wide) {
                q.memcpy(d_slots, slots, sizeof(int32_t) * M);
                q.memcpy(d_pos, pos_arr, sizeof(int32_t) * M);
            }
            if (has_ple) q.memcpy(d_ple_tok, h_ple_stage.data(), static_cast<size_t>(M) * token_dim * sizeof(float));
            q.wait_and_throw();
        } catch (...) {
            try { q.wait(); } catch (...) {}
            throw;
        }

        // B70_PROF=1 phase spans (one live span at a time; inert when active_prof_ is null).
        ProfAccum* const pr = active_prof_;
        std::optional<Gemma4ProfSpan> phase_span;
        auto phase = [&](const char* label) {
            if (!pr) return;
            phase_span.reset();
            phase_span.emplace(q, pr, label);
        };
        phase("embed_ple");
        launch_embed_lookup(q, tok_embd.type, tok_embd.ptr, d_tokens, d_x, M, cfg.n_embd, emb_scale);

        if (has_ple) {
            launch_gemm(q, ple_model_proj.type, ple_model_proj.ptr, d_x, d_ple_proj, ple_total_dim, cfg.n_embd, M);
            const float proj_eps  = cfg.rms_eps * static_cast<float>(cfg.n_embd);
            const float inv_sqrt2 = 1.0f / std::sqrt(2.0f);
            const float sqrt_e_ple = std::sqrt(static_cast<float>(cfg.n_embd_per_layer));
            if (prefix_ple) {
                prof_emit(launch_gemma4_ple_prepare_local<true>(q, d_ple_proj, d_ple_tok, ple_proj_norm, d_ple_all,
                    M, n_layer_kv_from_start, cfg.n_embd_per_layer, proj_eps, inv_sqrt2, sqrt_e_ple, cfg.n_layers));
            } else {
                prof_emit(launch_gemma4_ple_prepare_local(q, d_ple_proj, d_ple_tok, ple_proj_norm, d_ple_all,
                    M, cfg.n_layers, cfg.n_embd_per_layer, proj_eps, inv_sqrt2, sqrt_e_ple));
            }
        }

        // A no-logits call only retains KV. All writers are in the prefix;
        // the shared suffix reads KV and only updates per-call scratch.
        const bool write_only_tail = !wide && kv_only && stop_at_last_kv_write &&
                                     n_layer_kv_from_start < cfg.n_layers && q.is_in_order();
        const int layer_limit = !wide && kv_only ? n_layer_kv_from_start : cfg.n_layers;
        for (int l = 0; l < layer_limit; ++l) {
            const auto& lw = layers[l];
            const auto& kv_src = layers[lw.kv_source];
            const bool last_write_only = write_only_tail && lw.has_kv && l + 1 == layer_limit;
            const int q_dim = cfg.n_heads * lw.head_dim;
            const int kv_dim = lw.n_kv_heads * lw.head_dim;
            const float* rf = lw.is_swa ? nullptr : rope_freqs;
            const int swa_win = lw.is_swa ? cfg.swa_window : 0;

            phase("attn_qkv");
            launch_rmsnorm(q, d_x, lw.attn_norm, d_norm, M, cfg.n_embd, cfg.rms_eps);
            if (!last_write_only) {
                launch_gemm(q, lw.wq.type, lw.wq.ptr, d_norm, d_q, q_dim, cfg.n_embd, M);
                launch_head_rmsnorm(q, d_q, lw.q_norm, M, cfg.n_heads, lw.head_dim, cfg.rms_eps);
            }

            if (lw.has_kv) {
                launch_gemm(q, lw.wk.type, lw.wk.ptr, d_norm, d_k, kv_dim, cfg.n_embd, M);
                if (fuse_shared_kv_norm && !lw.has_wv) {
                    prof_emit(launch_gemma4_shared_kv_rmsnorm(q, d_k, d_v, lw.k_norm,
                                                             M, lw.n_kv_heads, lw.head_dim, cfg.rms_eps));
                } else {
                    if (lw.has_wv) launch_gemm(q, lw.wv.type, lw.wv.ptr, d_norm, d_v, kv_dim, cfg.n_embd, M);
                    else           q.memcpy(d_v, d_k, static_cast<size_t>(M) * kv_dim * sizeof(float));

                    launch_head_rmsnorm(q, d_k, lw.k_norm, M, lw.n_kv_heads, lw.head_dim, cfg.rms_eps);
                    launch_head_rmsnorm(q, d_v, nullptr,   M, lw.n_kv_heads, lw.head_dim, cfg.rms_eps);
                }
            }

            if (wide) {
                launch_rope_wide(q, d_q, M, cfg.n_heads, lw.head_dim, lw.rope_dim, d_pos, lw.rope_theta, true, rf);
                if (lw.has_kv) {
                    launch_rope_wide(q, d_k, M, lw.n_kv_heads, lw.head_dim, lw.rope_dim, d_pos, lw.rope_theta, true, rf);
                    if (!q8_kv) launch_kv_write_wide_f16(q, d_k, d_v, kv_src.k_f16, kv_src.v_f16, M, d_slots, d_pos, slot_ctx, lw.n_kv_heads, lw.head_dim);
                    else        launch_kv_write_wide_q8(q, d_k, d_v, kv_src.k_q8, kv_src.k_sc, kv_src.v_q8, kv_src.v_sc, M, d_slots, d_pos, slot_ctx, lw.n_kv_heads, lw.head_dim);
                }
                phase("attn_core");
                if (!q8_kv) {
                    launch_gqa_attn_wide_impl<false>(q, d_q, kv_src.k_f16, kv_src.v_f16, nullptr, nullptr, nullptr, nullptr,
                                                     d_attn, M, d_slots, d_pos, slot_ctx, cfg.n_heads, lw.n_kv_heads, lw.head_dim, 1.0f, swa_win);
                } else {
                    launch_gqa_attn_wide_impl<true>(q, d_q, nullptr, nullptr, kv_src.k_q8, kv_src.k_sc, kv_src.v_q8, kv_src.v_sc,
                                                    d_attn, M, d_slots, d_pos, slot_ctx, cfg.n_heads, lw.n_kv_heads, lw.head_dim, 1.0f, swa_win);
                }
            } else {
                if (!last_write_only)
                    launch_rope(q, d_q, M, cfg.n_heads, lw.head_dim, lw.rope_dim, cur_pos, lw.rope_theta, true, rf);
                if (lw.has_kv) {
                    launch_rope(q, d_k, M, lw.n_kv_heads, lw.head_dim, lw.rope_dim, cur_pos, lw.rope_theta, true, rf);
                    if (!q8_kv) launch_kv_write_f16(q, d_k, d_v, kv_src.k_f16, kv_src.v_f16, M, cur_pos, lw.n_kv_heads, lw.head_dim);
                    else        launch_kv_write_q8(q, d_k, d_v, kv_src.k_q8, kv_src.k_sc, kv_src.v_q8, kv_src.v_sc, M, cur_pos, lw.n_kv_heads, lw.head_dim);
                    // No remaining reader needs this layer's query or residual;
                    // the in-order queue still owns completion of the KV write.
                    if (last_write_only) return;
                }
                phase("attn_core");
                if (!q8_kv) {
                    launch_gqa_attn_impl<false>(q, d_q, kv_src.k_f16, kv_src.v_f16, nullptr, nullptr, nullptr, nullptr,
                                                d_attn, M, cur_pos, cfg.n_heads, lw.n_kv_heads, lw.head_dim, 1.0f, swa_win);
                } else {
                    launch_gqa_attn_impl<true>(q, d_q, nullptr, nullptr, kv_src.k_q8, kv_src.k_sc, kv_src.v_q8, kv_src.v_sc,
                                               d_attn, M, cur_pos, cfg.n_heads, lw.n_kv_heads, lw.head_dim, 1.0f, swa_win);
                }
            }

            phase("attn_out");
            launch_gemm(q, lw.wo.type, lw.wo.ptr, d_attn, d_tmp, cfg.n_embd, q_dim, M);
            launch_rmsnorm(q, d_tmp, lw.post_attn_norm, d_norm, M, cfg.n_embd, cfg.rms_eps);
            launch_add_inplace(q, d_x, d_norm, x_elems);

            phase("dense_ffn");
            if (!lw.is_moe) {
                launch_rmsnorm(q, d_x, lw.ffn_norm, d_norm, M, cfg.n_embd, cfg.rms_eps);
                launch_gemm(q, lw.wgate.type, lw.wgate.ptr, d_norm, d_gate, lw.n_ff, cfg.n_embd, M);
                launch_gemm(q, lw.wup.type,   lw.wup.ptr,   d_norm, d_up,   lw.n_ff, cfg.n_embd, M);
                launch_geglu(q, d_gate, d_up, d_act, M, lw.n_ff);
                launch_gemm(q, lw.wdown.type, lw.wdown.ptr, d_act, d_tmp, cfg.n_embd, lw.n_ff, M);
                launch_rmsnorm(q, d_tmp, lw.post_ffn_norm, d_norm, M, cfg.n_embd, cfg.rms_eps);
                launch_add_inplace(q, d_x, d_norm, x_elems);
            } else {
                // Parallel Branch 1: Dense shared FFN -> post_ffw_norm_1
                launch_rmsnorm(q, d_x, lw.ffn_norm, d_norm, M, cfg.n_embd, cfg.rms_eps);
                launch_gemm(q, lw.wgate.type, lw.wgate.ptr, d_norm, d_gate, lw.n_ff, cfg.n_embd, M);
                launch_gemm(q, lw.wup.type,   lw.wup.ptr,   d_norm, d_up,   lw.n_ff, cfg.n_embd, M);
                launch_geglu(q, d_gate, d_up, d_act, M, lw.n_ff);
                launch_gemm(q, lw.wdown.type, lw.wdown.ptr, d_act, d_tmp, cfg.n_embd, lw.n_ff, M);
                launch_rmsnorm(q, d_tmp, lw.post_ffw_norm_1, d_dense_out, M, cfg.n_embd, cfg.rms_eps);

                // Parallel Branch 2: Gemma 4 MoE Router + 128-Expert Top-8 GeGLU -> post_ffw_norm_2
                phase("moe_router");
                launch_rmsnorm(q, d_x, lw.router_scale, d_norm, M, cfg.n_embd, cfg.rms_eps, inv_sqrt_e);
                launch_gemm(q, lw.w_router.type, lw.w_router.ptr, d_norm, d_router_logits, cfg.expert_count, cfg.n_embd, M);
                launch_moe_route(q, d_router_logits, M, cfg.expert_count, cfg.expert_used_count,
                                 false, true, lw.down_exp_scale, d_exp_ids, d_exp_wts);

                launch_rmsnorm(q, d_x, lw.pre_ffw_norm_2, d_norm, M, cfg.n_embd, cfg.rms_eps);
                if (M >= 1 && M <= 5 && cfg.expert_used_count == 8 && lw.fused_moe_gu &&
                    lw.w_gate_exps.type == GGML_Q8_0 && lw.w_down_exps.type == GGML_Q8_0 &&
                    cfg.n_embd % 32 == 0 && cfg.expert_ff_len % 32 == 0 &&
                    gemma4_moe_esimd::enabled() && q.is_in_order()) {
                    phase("moe_esimd");
                    gemma4_moe_esimd::launch_m(q, lw.w_gate_exps.ptr, lw.w_down_exps.ptr,
                        d_norm, d_exp_ids, d_exp_wts, d_moe_act, d_tmp,
                        cfg.n_embd, cfg.expert_ff_len, M, cfg.expert_count);
                } else if (M >= 1 && M <= 5 && cfg.expert_used_count == 8 && lw.fused_moe_gu &&
                           lw.w_gate_exps.type == GGML_BF16 && lw.w_down_exps.type == GGML_BF16 &&
                           cfg.n_embd % 32 == 0 && cfg.expert_ff_len % 32 == 0 &&
                           gemma4_moe_esimd::enabled() && q.is_in_order()) {
                    phase("moe_esimd");
                    gemma4_moe_esimd::launch_bf16_m(q, lw.w_gate_exps.ptr, lw.w_down_exps.ptr,
                        d_norm, d_exp_ids, d_exp_wts, d_moe_act, d_tmp,
                        cfg.n_embd, cfg.expert_ff_len, M, cfg.expert_count);
                } else {
                    phase("moe_ffn");
                    launch_moe_ffn(q, lw.w_gate_exps.type, lw.w_down_exps.type, true,
                                   lw.w_gate_exps.ptr, lw.fused_moe_gu ? nullptr : lw.w_up_exps.ptr, lw.w_down_exps.ptr,
                                   d_norm, d_exp_ids, d_exp_wts, d_moe_act, d_tmp,
                                   M, cfg.expert_used_count, cfg.expert_ff_len, cfg.n_embd, false, 0, cfg.expert_count);
                }
                launch_rmsnorm(q, d_tmp, lw.post_ffw_norm_2, d_moe_out, M, cfg.n_embd, cfg.rms_eps);

                // Merge parallel branches -> post_ffw_norm -> residual add into d_x
                phase("moe_merge");
                launch_add_inplace(q, d_dense_out, d_moe_out, x_elems);
                launch_rmsnorm(q, d_dense_out, lw.post_ffn_norm, d_norm, M, cfg.n_embd, cfg.rms_eps);
                launch_add_inplace(q, d_x, d_norm, x_elems);
            }

            if (has_ple) {
                phase("ple");
                const float* ple_l = d_ple_all + static_cast<size_t>(l) * M * cfg.n_embd_per_layer;
                launch_gemm(q, lw.ple_inp_gate.type, lw.ple_inp_gate.ptr, d_x, d_ple_act, cfg.n_embd_per_layer, cfg.n_embd, M);
                launch_geglu(q, d_ple_act, ple_l, d_ple_tmp, M, cfg.n_embd_per_layer);
                launch_gemm(q, lw.ple_proj.type, lw.ple_proj.ptr, d_ple_tmp, d_tmp, cfg.n_embd, cfg.n_embd_per_layer, M);
                prof_emit(launch_gemma4_ple_post_norm_add_scale(q, d_x, d_tmp, lw.ple_post_norm,
                                                      lw.layer_output_scale, M, cfg.n_embd, cfg.rms_eps));
            } else if (lw.layer_output_scale) {
                launch_scale_by_dev_scalar(q, d_x, lw.layer_output_scale, x_elems);
            }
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

        auto for_each_2d_layer_weight = [&](auto&& fn) {
            if (has_ple) fn(ple_model_proj);
            for (auto& lw : layers) {
                fn(lw.wq);
                fn(lw.wk);
                if (lw.has_wv) fn(lw.wv);
                fn(lw.wo);
                fn(lw.wgate);
                fn(lw.wup);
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
            TmpRepackGuard tmp{dev};
            const size_t lim = dev.vram_limit();
            auto rp = [&](DevWeight& w) {
                if (!w.ptr || w.type != GGML_Q8_0 || w.n_experts != 1 || w.N <= 0 || w.K <= 0 || (w.K % 64) != 0) return;
                if (w.nbytes > tmp.cap && lim > 0 && (w.nbytes > lim || dev.total_vram_bytes > lim - w.nbytes)) return;
                repack_q8_0_dev_weight(dev, w, tmp.ptr, tmp.cap);
            };
            for_each_2d_layer_weight(rp);
            if (lm_head.ptr != tok_embd.ptr) rp(lm_head);
        }

        // Load-time lossless K-quant planar repacking (2D layers, untied lm_head, and 3D GeGLU MoE experts).
        if (env_flag("B70_KQUANT_PLANAR", true)) {
            const bool allow_q6k = env_flag("B70_Q6K_PLANAR", true);
            const bool allow_q5k = env_flag("B70_Q5K_PLANAR", false);
            const bool allow_q4k = env_flag("B70_Q4K_PLANAR", false);
            const bool allow_lm  = env_flag("B70_LM_HEAD_PLANAR", true);
            const int  min_moe_k = env_int("B70_MOE_PLANAR_MIN_K", 512);
            TmpRepackGuard tmp{dev};
            auto rpk = [&](DevWeight& w) {
                repack_kquant_dev_weight(dev, w, tmp.ptr, tmp.cap, allow_q6k, allow_q5k, allow_q4k);
            };
            for_each_2d_layer_weight(rpk);
            for (auto& lw : layers) {
                if (!lw.is_moe) continue;
                if (lw.w_gate_exps.K >= min_moe_k) rpk(lw.w_gate_exps);
                if (!lw.fused_moe_gu && lw.w_up_exps.K >= min_moe_k) rpk(lw.w_up_exps);
                if (lw.w_down_exps.K >= min_moe_k) rpk(lw.w_down_exps);
                if (!lw.fused_moe_gu && lw.w_gate_exps.type != lw.w_up_exps.type) {
                    throw std::runtime_error("Gemma4Graph: mismatched MoE gate/up weight types after planar repack");
                }
            }
            if (allow_lm && lm_head.ptr != tok_embd.ptr) rpk(lm_head);
        }
    }
};

} // namespace b70
