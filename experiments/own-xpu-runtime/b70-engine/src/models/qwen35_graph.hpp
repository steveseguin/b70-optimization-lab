#pragma once
// models/qwen35_graph.hpp — Unified Hybrid Qwen 3.5 / 3.6 / 3.8 Graph (Dense qwen35 AND MoE qwen35moe!)
// Backed by experiments/own-xpu-runtime/shared/:
//   - 3:1 Gated DeltaNet recurrent layers + Gated Full-Attention layers (FP16 & Q8_0 KV)
//   - Dense FFN (Qwen3.5-9B, Qwen3.8-27B) OR MoE FFN (Qwen3.6-35B-A3B: 256 experts, top-8,
//     fused or split gate/up experts + sigmoid-gated shared expert ffn_gate/up/down_shexp!)
//   - Native 1x / 2x / 4x Tensor & Expert Parallelism via shared 0-ULP TPAllReduce
//   - Xe2 XMX DPAS exact-split prefill (M >= 8)

#include "model_graph.hpp"
#include "../../../shared/device.hpp"
#include "../../../shared/tp_allreduce.hpp"
#include "../../../shared/xe2_gemv.hpp"
#include "../../../shared/xe2_ops.hpp"
#include "ptq10_ops.hpp"
#include "dense_graph.hpp" // hc_glue: shared host prefix cache drivers

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace b70 {

class Qwen35Graph final : public ModelGraph {
public:
    bool supports_sampling() const override { return true; }   // Wave-10B: single-sequence logits path
    static constexpr int MAX_WIDE_BATCH = 64;
    static constexpr int MAX_PREFILL_CHUNK = 256;
    static constexpr int MAX_BATCH = MAX_WIDE_BATCH;

    struct LayerShard {
        bool is_recurrent = true;
        bool is_moe = false;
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
        DevWeight wqkv;
        DevWeight wgate_attn;
        DevWeight w_ssm_alpha;
        DevWeight w_ssm_beta;
        DevWeight ssm_out;
        float* ssm_conv1d  = nullptr;
        float* ssm_a       = nullptr;
        float* ssm_dt_bias = nullptr;
        float* ssm_norm    = nullptr;
        float* conv_state  = nullptr;
        float* ssm_state   = nullptr;

        // Dense SwiGLU FFN (when !is_moe)
        DevWeight wgate, wup, wdown;

        // MoE FFN (qwen35moe — e.g. Qwen3.6-35B-A3B)
        DevWeight w_router;
        bool fused_moe_gu = false;
        DevWeight w_gate_exps;
        DevWeight w_up_exps;
        DevWeight w_down_exps;
        bool has_shexp = false;
        DevWeight w_gate_shexp;
        DevWeight w_up_shexp;
        DevWeight w_down_shexp;
        float* w_gate_inp_shexp = nullptr; // [E] sigmoid scalar gate on shared expert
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
        float* d_rot = nullptr;
        const float* rot_source = nullptr;
        int rot_m = 0;
        int rot_k = 0;
        bool rot_grouped = false;
        std::unordered_map<int, float*> prism_signs;
        std::unordered_set<const uint8_t*> prism_forward;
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
        float* d_shexp_out = nullptr;
        float* d_router_logits = nullptr;
        int32_t* d_exp_ids = nullptr;
        float* d_exp_wts = nullptr;
        float* d_moe_act = nullptr;
        float* d_logits = nullptr;
    };

    ModelConfig cfg;
    int max_ctx = 8192;
    bool q8_kv = false;
    bool has_moe = false;
    int tp = 1;
    int cur_pos = 0;

    int h_local = 0;
    int kv_local = 0;
    int ff_local = 0;
    int exp_local = 0;
    int shexp_ff = 0;
    int H_k = 16;
    int H_v = 32;
    int hv_local = 32;
    int S = 128;
    int qk_dim = 2048;
    int v_dim_loc = 4096;
    int conv_dim_loc = 8192;
    int n_trunk = 0;

    bool prism_active = false;
    bool prism_gdn_v_grouped = false;
    int prism_block_size = 0;
    bool prism_inverse_embedding = false;
    std::unordered_set<std::string> prism_weight_names;
    std::unordered_map<int, std::vector<float>> prism_sign_host;

    void load_prism_metadata(const GGUFFile& gguf) {
        const auto version = gguf.meta_i.find("prism.hadamard.version");
        if (version == gguf.meta_i.end()) return;
        prism_active = true;
        if (version->second != 1) throw std::runtime_error("unsupported prism.hadamard.version");
        if (has_moe) throw std::runtime_error("prism.hadamard is not supported by the dense-only PTQ path for qwen35moe");
        const auto required_i = [&](const char* key) -> int64_t {
            const auto it = gguf.meta_i.find(key);
            if (it == gguf.meta_i.end()) throw std::runtime_error(std::string("missing ") + key);
            return it->second;
        };
        const auto required_s = [&](const char* key) -> const std::string& {
            const auto it = gguf.meta_s.find(key);
            if (it == gguf.meta_s.end()) throw std::runtime_error(std::string("missing ") + key);
            return it->second;
        };
        const int64_t block = required_i("prism.hadamard.block_size");
        if (block <= 0 || block > std::numeric_limits<int>::max() || (block & (block - 1)) != 0)
            throw std::runtime_error("invalid prism.hadamard.block_size");
        prism_block_size = static_cast<int>(block);
        if (required_s("prism.hadamard.transform") != "normalized-sylvester-walsh-hadamard")
            throw std::runtime_error("unsupported prism.hadamard.transform");
        if (required_s("prism.hadamard.axis") != "input-last-dimension")
            throw std::runtime_error("unsupported prism.hadamard.axis");
        const std::string& sign_mode = required_s("prism.hadamard.sign_mode");
        if (sign_mode != "explicit" && sign_mode != "identity")
            throw std::runtime_error("unsupported prism.hadamard.sign_mode");
        const auto names = gguf.meta_sa.find("prism.hadamard.weight_names");
        if (names == gguf.meta_sa.end() || names->second.empty())
            throw std::runtime_error("prism.hadamard.weight_names is empty");
        for (const std::string& name : names->second) {
            if (!prism_weight_names.insert(name).second) throw std::runtime_error("duplicate Prism weight: " + name);
        }
        const auto inverse = gguf.meta_sa.find("prism.hadamard.inverse_weight_names");
        prism_inverse_embedding = inverse != gguf.meta_sa.end() && !inverse->second.empty();
        if (prism_inverse_embedding && (inverse->second.size() != 1 || inverse->second.front() != "token_embd.weight"))
            throw std::runtime_error("only token_embd.weight is a supported Prism inverse table");
        if (sign_mode == "explicit") {
            const auto widths = gguf.meta_ia.find("prism.hadamard.sign_widths");
            const auto values = gguf.meta_ia.find("prism.hadamard.sign_values");
            if (widths == gguf.meta_ia.end() || values == gguf.meta_ia.end() || widths->second.empty())
                throw std::runtime_error("explicit Prism signs require sign_widths and sign_values");
            size_t off = 0;
            for (int64_t w : widths->second) {
                if (w <= 0 || w > std::numeric_limits<int>::max() || w % prism_block_size != 0 || static_cast<uint64_t>(w) > values->second.size() - off)
                    throw std::runtime_error("invalid Prism sign width");
                auto [it, inserted] = prism_sign_host.try_emplace(static_cast<int>(w));
                if (!inserted) throw std::runtime_error("duplicate Prism sign width");
                auto& dst = it->second;
                dst.reserve(static_cast<size_t>(w));
                for (int64_t i = 0; i < w; ++i) {
                    const int64_t v = values->second[off + static_cast<size_t>(i)];
                    if (v != 1 && v != -1) throw std::runtime_error("Prism signs must be +/-1");
                    dst.push_back(static_cast<float>(v));
                }
                off += static_cast<size_t>(w);
            }
            if (off != values->second.size()) throw std::runtime_error("Prism sign_values length mismatch");
        }
        const auto grouped = gguf.meta_i.find("prism.hadamard.gdn_v_grouped");
        prism_gdn_v_grouped = grouped != gguf.meta_i.end() && grouped->second != 0;

        // Validate the actual dense graph's shapes and every transform target before uploading.
        auto unmatched = prism_weight_names;
        auto check = [&](const std::string& name, int width, int rows, bool foldable = false) {
            const auto& t = gguf.require(name);
            if (t.n_dims != (rows ? 2u : 1u) || t.ne[0] != static_cast<uint64_t>(width) ||
                (rows && t.ne[1] != static_cast<uint64_t>(rows)))
                throw std::runtime_error("unexpected Prism tensor dimensions: " + name);
            const bool rotated = (foldable && unmatched.erase(name)) ||
                                 (prism_inverse_embedding && name == "token_embd.weight");
            if (rotated && (width % prism_block_size || (sign_mode == "explicit" && !prism_sign_host.count(width))))
                throw std::runtime_error("missing signs or incompatible Prism transform width: " + name);
        };
        const int qdim = cfg.n_heads * cfg.head_dim;
        const int kvdim = cfg.n_kv_heads * cfg.head_dim;
        check("token_embd.weight", cfg.n_embd, cfg.vocab_size);
        check("output_norm.weight", cfg.n_embd, 0);
        if (gguf.find("output.weight")) check("output.weight", cfg.n_embd, cfg.vocab_size, true);
        for (int l = 0; l < n_trunk; ++l) {
            const std::string pre = "blk." + std::to_string(l) + ".";
            check(pre + "attn_norm.weight", cfg.n_embd, 0);
            check(pre + "post_attention_norm.weight", cfg.n_embd, 0);
            check(pre + "ffn_gate.weight", cfg.n_embd, cfg.n_ff, true);
            check(pre + "ffn_up.weight", cfg.n_embd, cfg.n_ff, true);
            check(pre + "ffn_down.weight", cfg.n_ff, cfg.n_embd, true);
            if (cfg.layer_is_recurrent.at(l)) {
                check(pre + "attn_qkv.weight", cfg.n_embd, conv_dim_loc, true);
                check(pre + "attn_gate.weight", cfg.n_embd, v_dim_loc, true);
                check(pre + "ssm_out.weight", v_dim_loc, cfg.n_embd, true);
                check(pre + "ssm_alpha.weight", cfg.n_embd, H_v);
                check(pre + "ssm_beta.weight", cfg.n_embd, H_v);
                check(pre + "ssm_conv1d.weight", 4, conv_dim_loc);
                check(pre + "ssm_a", H_v, 0);
                check(pre + "ssm_dt.bias", H_v, 0);
                check(pre + "ssm_norm.weight", S, 0);
            } else {
                check(pre + "attn_q.weight", cfg.n_embd, 2 * qdim, true);
                check(pre + "attn_k.weight", cfg.n_embd, kvdim, true);
                check(pre + "attn_v.weight", cfg.n_embd, kvdim, true);
                check(pre + "attn_output.weight", qdim, cfg.n_embd, true);
                if (gguf.find(pre + "attn_q_norm.weight")) check(pre + "attn_q_norm.weight", cfg.head_dim, 0);
                if (gguf.find(pre + "attn_k_norm.weight")) check(pre + "attn_k_norm.weight", cfg.head_dim, 0);
            }
        }
        if (!unmatched.empty())
            throw std::runtime_error("unsupported Prism forward transform target: " + *unmatched.begin());
    }

    void invalidate_rotation(RankState& rk) const { rk.rot_source = nullptr; }

    const float* rotated_input(sycl::queue& q, RankState& rk, const float* X, int M, int K, bool grouped) const {
        if (!prism_active) return X;
        if (rk.rot_source == X && rk.rot_m == M && rk.rot_k == K && rk.rot_grouped == grouped) return rk.d_rot;
        const auto sign = rk.prism_signs.find(K);
        const float* signs = nullptr;
        if (!prism_sign_host.empty()) {
            if (sign == rk.prism_signs.end()) throw std::runtime_error("missing Prism sign vector for width " + std::to_string(K));
            signs = sign->second;
        }
        const int rep = grouped && prism_gdn_v_grouped ? H_v / H_k : 0;
        const int hd = rep > 1 ? K / H_v : 0;
        const int nk = rep > 1 ? H_k : 0;
        ptq10::launch_fwht(q, X, signs, rk.d_rot, M, K, false, hd, nk, rep, prism_block_size);
        rk.rot_source = X;
        rk.rot_m = M;
        rk.rot_k = K;
        rk.rot_grouped = grouped;
        return rk.d_rot;
    }

    void launch_prism_gemm(sycl::queue& q, RankState& rk, uint32_t wtype, const uint8_t* W,
                           const float* X, float* Y, int N, int K, int M,
                           const float* bias = nullptr, bool add_to_y = false, bool gdn_grouped = false) {
        const float* input = prism_active && rk.prism_forward.count(W) ? rotated_input(q, rk, X, M, K, gdn_grouped) : X;
        if (ptq10::is_prism_quant(wtype))
            ptq10::launch_gemm(q, W, input, Y, N, K, M, bias, add_to_y, wtype);
        else
            launch_gemm(q, wtype, W, input, Y, N, K, M, bias, add_to_y);
    }

    std::vector<DeviceContext> devs;
    std::vector<RankState> ranks;
    TPAllReduce allreduce;

    Qwen35Graph(const GGUFFile& gguf, const std::vector<int>& cards, int ctx_limit, bool use_q8_kv)
        : cfg(gguf.cfg), q8_kv(use_q8_kv), tp(static_cast<int>(cards.size())) {
        has_moe = (cfg.expert_count > 0);
        const bool has_prism = gguf.meta_i.count("prism.hadamard.version") != 0;
        if (has_prism && tp != 1) throw std::runtime_error("prism.hadamard is only supported with TP=1");
        n_trunk = has_prism ? cfg.n_trunk_layers() : cfg.n_layers;
        if (n_trunk <= 0 || n_trunk > cfg.n_layers) throw std::runtime_error("invalid Qwen35 trunk layer count");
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
        if (has_prism) {
            // Shared attention/GDN kernels use int launch dimensions and fixed per-lane arrays.
            constexpr int64_t max_width = (std::numeric_limits<int>::max() - 256) / MAX_PREFILL_CHUNK;
            if (cfg.n_heads <= 0 || cfg.n_kv_heads <= 0 || cfg.n_heads % cfg.n_kv_heads ||
                cfg.n_embd <= 0 || cfg.n_ff <= 0 || cfg.vocab_size <= 0 || max_ctx <= 0 ||
                cfg.head_dim <= 0 || cfg.head_dim > 512 || cfg.head_dim % 16 ||
                cfg.rope_dim <= 0 || cfg.rope_dim % 2 || cfg.rope_dim > cfg.head_dim ||
                H_k <= 0 || H_v <= 0 || H_v % H_k || S <= 0 || S > 256 || S % 16 ||
                cfg.n_embd > max_width || cfg.n_ff > max_width || int64_t(cfg.n_heads) * cfg.head_dim > max_width / 2 ||
                (2 * int64_t(H_k) + H_v) * S > max_width)
                throw std::runtime_error("invalid Prism attention/GDN dimensions");
        }
        if (cfg.n_heads % tp != 0 || cfg.n_kv_heads % tp != 0 || H_v % tp != 0) {
            throw std::runtime_error("Qwen35 attention/GDN dimensions not divisible by TP=" + std::to_string(tp));
        }
        if (!has_moe && cfg.n_ff % tp != 0) {
            throw std::runtime_error("Qwen35 FFN dimension not divisible by TP=" + std::to_string(tp));
        }
        if (has_moe && cfg.expert_count % tp != 0) {
            throw std::runtime_error("Qwen35MoE expert_count not divisible by TP=" + std::to_string(tp));
        }

        h_local      = cfg.n_heads / tp;
        kv_local     = cfg.n_kv_heads / tp;
        ff_local     = has_moe ? cfg.expert_ff_len : (cfg.n_ff / tp);
        exp_local    = has_moe ? (cfg.expert_count / tp) : 0;
        shexp_ff     = has_moe ? cfg.expert_shared_ff_len : 0;
        hv_local     = H_v / tp;
        qk_dim       = H_k * S;
        v_dim_loc    = hv_local * S;
        conv_dim_loc = 2 * qk_dim + v_dim_loc;
        load_prism_metadata(gguf);

        auto gpus = enumerate_intel_gpus();
        devs.reserve(tp);
        for (int c : cards) {
            if (c < 0 || c >= static_cast<int>(gpus.size())) {
                throw std::runtime_error("Invalid GPU card index " + std::to_string(c));
            }
            devs.emplace_back(gpus[c], c);
        }
        ranks.resize(tp);
        if (tp > 1) allreduce.init(tp, static_cast<size_t>(MAX_PREFILL_CHUNK) * cfg.n_embd);

        std::vector<uint8_t> stage(16u * 1024u * 1024u);
        const MappedFile* mf = &gguf.file;

        auto upload_projection = [&](int r, const TensorInfo& ti, const MappedFile* mapped) {
            DevWeight w = devs[r].upload_weight(ti, stage, mapped);
            if (prism_active && prism_weight_names.count(ti.name)) ranks[r].prism_forward.insert(w.ptr);
            return w;
        };

        const TensorInfo& emb_ti = gguf.require("token_embd.weight");
        const TensorInfo& out_norm_ti = gguf.require("output_norm.weight");
        const TensorInfo* out_w_ti = gguf.find("output.weight");

        for (int r = 0; r < tp; ++r) {
            const MappedFile* mf_r = (r == tp - 1) ? mf : nullptr;
            ranks[r].tok_embd = devs[r].upload_weight(emb_ti, stage, mf_r);
            ranks[r].layers.resize(n_trunk);
            if (prism_active) {
                for (const auto& [width, host_signs] : prism_sign_host) {
                    float* device_signs = devs[r].alloc_dev<float>(host_signs.size());
                    devs[r].q.memcpy(device_signs, host_signs.data(), host_signs.size() * sizeof(float));
                    devs[r].q.wait_and_throw();
                    ranks[r].prism_signs.emplace(width, device_signs);
                }
            }
        }
        ranks[0].output_norm = devs[0].upload_f32(out_norm_ti);
        if (out_w_ti) ranks[0].lm_head = upload_projection(0, *out_w_ti, mf);
        else          ranks[0].lm_head = ranks[0].tok_embd;

        const int q_dim_loc = h_local * cfg.head_dim;
        const int kv_dim_loc = kv_local * cfg.head_dim;
        const int kv_blks_loc = kv_dim_loc / 32;

        for (int l = 0; l < n_trunk; ++l) {
            std::string pre = "blk." + std::to_string(l) + ".";
            bool is_rec = (l < static_cast<int>(cfg.layer_is_recurrent.size()))
                              ? cfg.layer_is_recurrent[l]
                              : ((l + 1) % cfg.full_attn_interval != 0);

            const TensorInfo& an_ti = gguf.require(pre + "attn_norm.weight");
            const TensorInfo& fn_ti = gguf.require(pre + "post_attention_norm.weight");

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
                        lw.wq = upload_projection(r, wq_ti, mf_r);
                        lw.wk = upload_projection(r, wk_ti, mf_r);
                        lw.wv = upload_projection(r, wv_ti, mf_r);
                        lw.wo = upload_projection(r, wo_ti, mf_r);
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
                        lw.wqkv        = upload_projection(r, wqkv_ti, mf_r);
                        lw.wgate_attn  = upload_projection(r, wga_ti, mf_r);
                        lw.w_ssm_alpha = devs[r].upload_weight(wa_ti, stage, mf_r);
                        lw.w_ssm_beta  = devs[r].upload_weight(wb_ti, stage, mf_r);
                        lw.ssm_out     = upload_projection(r, wout_ti, mf_r);
                        lw.ssm_conv1d  = devs[r].upload_f32(conv_ti);
                        lw.ssm_a       = devs[r].upload_f32(sa_ti);
                        lw.ssm_dt_bias = devs[r].upload_f32(dt_ti);
                    } else {
                        DevWeight w;
                        w.type = wqkv_ti.type;
                        w.K = static_cast<int>(wqkv_ti.ne[0]);
                        w.N = conv_dim_loc;
                        w.row_bytes = qkv_rb;
                        w.expert_bytes = qkv_rb * static_cast<size_t>(conv_dim_loc);
                        w.nbytes = w.expert_bytes;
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

            // FFN: either Dense SwiGLU (qwen35) OR Routed MoE + Gated Shared Expert (qwen35moe)
            const TensorInfo* router_ti = gguf.find(pre + "ffn_gate_inp.weight");
            bool layer_moe = (has_moe && router_ti != nullptr);
            if (layer_moe) {
                const TensorInfo* gu_ti  = gguf.find(pre + "ffn_gate_up_exps.weight");
                const TensorInfo* ge_ti  = gu_ti ? nullptr : &gguf.require(pre + "ffn_gate_exps.weight");
                const TensorInfo* ue_ti  = gu_ti ? nullptr : &gguf.require(pre + "ffn_up_exps.weight");
                const TensorInfo& de_ti  = gguf.require(pre + "ffn_down_exps.weight");
                const TensorInfo* gs_ti  = gguf.find(pre + "ffn_gate_shexp.weight");
                const TensorInfo* us_ti  = gguf.find(pre + "ffn_up_shexp.weight");
                const TensorInfo* ds_ti  = gguf.find(pre + "ffn_down_shexp.weight");
                const TensorInfo* gis_ti = gguf.find(pre + "ffn_gate_inp_shexp.weight");
                if (gs_ti && shexp_ff == 0) shexp_ff = static_cast<int>(gs_ti->ne[1]);

                for (int r = 0; r < tp; ++r) {
                    auto& lw = ranks[r].layers[l];
                    const MappedFile* mf_r = (r == tp - 1) ? mf : nullptr;
                    lw.is_moe = true;
                    lw.w_router = devs[r].upload_weight(*router_ti, stage, mf_r);
                    if (gu_ti) {
                        lw.fused_moe_gu = true;
                        lw.w_gate_exps = (tp == 1)
                            ? devs[r].upload_weight(*gu_ti, stage, mf_r)
                            : devs[r].upload_weight_expert_slice(*gu_ti, r * exp_local, exp_local, stage, mf_r);
                    } else {
                        lw.fused_moe_gu = false;
                        lw.w_gate_exps = (tp == 1)
                            ? devs[r].upload_weight(*ge_ti, stage, mf_r)
                            : devs[r].upload_weight_expert_slice(*ge_ti, r * exp_local, exp_local, stage, mf_r);
                        lw.w_up_exps = (tp == 1)
                            ? devs[r].upload_weight(*ue_ti, stage, mf_r)
                            : devs[r].upload_weight_expert_slice(*ue_ti, r * exp_local, exp_local, stage, mf_r);
                    }
                    lw.w_down_exps = (tp == 1)
                        ? devs[r].upload_weight(de_ti, stage, mf_r)
                        : devs[r].upload_weight_expert_slice(de_ti, r * exp_local, exp_local, stage, mf_r);

                    // Shared expert runs on rank 0 (added into rank 0 partial before AllReduce when TP > 1)
                    if (gs_ti && us_ti && ds_ti && r == 0) {
                        lw.has_shexp = true;
                        lw.w_gate_shexp = devs[0].upload_weight(*gs_ti, stage, mf);
                        lw.w_up_shexp   = devs[0].upload_weight(*us_ti, stage, mf);
                        lw.w_down_shexp = devs[0].upload_weight(*ds_ti, stage, mf);
                        if (gis_ti) lw.w_gate_inp_shexp = devs[0].upload_f32(*gis_ti);
                    }
                    devs[r].q.wait();
                }
            } else {
                const TensorInfo& wg_ti = gguf.require(pre + "ffn_gate.weight");
                const TensorInfo& wu_ti = gguf.require(pre + "ffn_up.weight");
                const TensorInfo& wd_ti = gguf.require(pre + "ffn_down.weight");
                for (int r = 0; r < tp; ++r) {
                    auto& lw = ranks[r].layers[l];
                    const MappedFile* mf_r = (r == tp - 1) ? mf : nullptr;
                    if (tp == 1) {
                        lw.wgate = upload_projection(r, wg_ti, mf_r);
                        lw.wup   = upload_projection(r, wu_ti, mf_r);
                        lw.wdown = upload_projection(r, wd_ti, mf_r);
                    } else {
                        lw.wgate = devs[r].upload_weight_row_slice(wg_ti, r * ff_local, ff_local, stage, mf_r);
                        lw.wup   = devs[r].upload_weight_row_slice(wu_ti, r * ff_local, ff_local, stage, mf_r);
                        lw.wdown = devs[r].upload_weight_col_slice(wd_ti, r * ff_local, ff_local, stage, mf_r);
                    }
                    devs[r].q.wait();
                }
            }
        }

        const int scratch_ff = std::max(ff_local, shexp_ff);
        for (int r = 0; r < tp; ++r) {
            auto& rk = ranks[r];
            rk.d_tokens    = devs[r].alloc_dev<int32_t>(MAX_PREFILL_CHUNK);
            rk.d_x         = devs[r].alloc_dev<float>(static_cast<size_t>(MAX_PREFILL_CHUNK) * cfg.n_embd);
            rk.d_norm      = devs[r].alloc_dev<float>(static_cast<size_t>(MAX_PREFILL_CHUNK) * cfg.n_embd);
            if (prism_active) {
                const int rot_width = std::max({cfg.n_embd, cfg.n_ff, scratch_ff, qk_dim, v_dim_loc, q_dim_loc, kv_dim_loc});
                rk.d_rot = devs[r].alloc_dev<float>(static_cast<size_t>(MAX_PREFILL_CHUNK) * static_cast<size_t>(rot_width));
            }
            if (tp > 1) rk.d_partial = devs[r].alloc_dev<float>(static_cast<size_t>(MAX_PREFILL_CHUNK) * cfg.n_embd);
            rk.d_qfull     = devs[r].alloc_dev<float>(static_cast<size_t>(MAX_PREFILL_CHUNK) * 2 * q_dim_loc);
            rk.d_q         = devs[r].alloc_dev<float>(static_cast<size_t>(MAX_PREFILL_CHUNK) * q_dim_loc);
            rk.d_qgate     = devs[r].alloc_dev<float>(static_cast<size_t>(MAX_PREFILL_CHUNK) * q_dim_loc);
            rk.d_k         = devs[r].alloc_dev<float>(static_cast<size_t>(MAX_PREFILL_CHUNK) * kv_dim_loc);
            rk.d_v         = devs[r].alloc_dev<float>(static_cast<size_t>(MAX_PREFILL_CHUNK) * kv_dim_loc);
            rk.d_attn      = devs[r].alloc_dev<float>(static_cast<size_t>(MAX_PREFILL_CHUNK) * q_dim_loc);
            rk.d_qkv       = devs[r].alloc_dev<float>(static_cast<size_t>(MAX_PREFILL_CHUNK) * conv_dim_loc);
            rk.d_z         = devs[r].alloc_dev<float>(static_cast<size_t>(MAX_PREFILL_CHUNK) * v_dim_loc);
            rk.d_alpha_raw = devs[r].alloc_dev<float>(static_cast<size_t>(MAX_PREFILL_CHUNK) * hv_local);
            rk.d_beta_raw  = devs[r].alloc_dev<float>(static_cast<size_t>(MAX_PREFILL_CHUNK) * hv_local);
            rk.d_beta      = devs[r].alloc_dev<float>(static_cast<size_t>(MAX_PREFILL_CHUNK) * hv_local);
            rk.d_g         = devs[r].alloc_dev<float>(static_cast<size_t>(MAX_PREFILL_CHUNK) * hv_local);
            rk.d_gdn_q     = devs[r].alloc_dev<float>(static_cast<size_t>(MAX_PREFILL_CHUNK) * qk_dim);
            rk.d_gdn_k     = devs[r].alloc_dev<float>(static_cast<size_t>(MAX_PREFILL_CHUNK) * qk_dim);
            rk.d_gdn_v     = devs[r].alloc_dev<float>(static_cast<size_t>(MAX_PREFILL_CHUNK) * v_dim_loc);
            rk.d_gdn_out   = devs[r].alloc_dev<float>(static_cast<size_t>(MAX_PREFILL_CHUNK) * v_dim_loc);
            rk.d_gdn_norm  = devs[r].alloc_dev<float>(static_cast<size_t>(MAX_PREFILL_CHUNK) * v_dim_loc);
            rk.d_gate      = devs[r].alloc_dev<float>(static_cast<size_t>(MAX_PREFILL_CHUNK) * scratch_ff);
            rk.d_up        = devs[r].alloc_dev<float>(static_cast<size_t>(MAX_PREFILL_CHUNK) * scratch_ff);
            rk.d_act       = devs[r].alloc_dev<float>(static_cast<size_t>(MAX_PREFILL_CHUNK) * scratch_ff);
            if (has_moe) {
                rk.d_router_logits = devs[r].alloc_dev<float>(static_cast<size_t>(MAX_PREFILL_CHUNK) * cfg.expert_count);
                rk.d_exp_ids       = devs[r].alloc_dev<int32_t>(static_cast<size_t>(MAX_PREFILL_CHUNK) * cfg.expert_used_count);
                rk.d_exp_wts       = devs[r].alloc_dev<float>(static_cast<size_t>(MAX_PREFILL_CHUNK) * cfg.expert_used_count);
                rk.d_moe_act       = devs[r].alloc_dev<float>(static_cast<size_t>(MAX_PREFILL_CHUNK) * cfg.expert_used_count * cfg.expert_ff_len);
                if (r == 0) rk.d_shexp_out = devs[0].alloc_dev<float>(static_cast<size_t>(MAX_PREFILL_CHUNK) * cfg.n_embd);
            }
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
            devs[r].q.wait_and_throw();
        }
        hc.on_reset();
    }

    int current_pos() const override { return cur_pos; }

    // ---- Wave-10A host prefix cache, per TP rank: full-attention K/V rows [0..pos) (FP16 or Q8_0), then every
    // GDN layer's conv1d window (conv_dim_loc x 3) and SSM state matrix (hv_local x S x S). GDN state is only
    // valid at exactly pos, which the shared full-prefix match guarantees.
    hc_glue::GraphHostCache hc;
    void set_serve_mode(bool serve) override { hc.serve_mode = serve; hc.init("Qwen35", 1); }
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
    int hc_ranks() const noexcept { return tp; }
    sycl::queue& hc_queue(int r) { return devs[static_cast<size_t>(r)].q; }
    template <class Fn>
    size_t hc_visit(int r, int pos, Fn&& fn) {
        size_t off = 0;
        auto emit = [&](void* p, size_t bytes, bool vmm) {
            if (!p || bytes == 0) return;
            fn(p, off, bytes, vmm);
            off += bytes;
        };
        const size_t kv_dim = static_cast<size_t>(kv_local) * static_cast<size_t>(cfg.head_dim);
        const size_t conv_bytes = static_cast<size_t>(conv_dim_loc) * 3u * sizeof(float);
        const size_t ssm_bytes = static_cast<size_t>(hv_local) * static_cast<size_t>(S) * static_cast<size_t>(S) * sizeof(float);
        for (auto& lw : ranks[static_cast<size_t>(r)].layers) {
            if (lw.is_recurrent) {
                emit(lw.conv_state, conv_bytes, false);
                emit(lw.ssm_state, ssm_bytes, false);
            } else {
                hc_glue::emit_kv(emit, q8_kv, static_cast<size_t>(pos), kv_dim, lw.k_f16, lw.v_f16, lw.k_q8, lw.k_sc,
                                 lw.v_q8, lw.v_sc);
            }
        }
        return off;
    }
    void hc_copy(int r, bool to_dev, void* dev_ptr, uint8_t* host_ptr, size_t bytes, bool /*vmm: plain alloc_dev*/) {
        hc_glue::copy_slice(devs[static_cast<size_t>(r)].q, to_dev, dev_ptr, host_ptr, bytes, false, nullptr, 0);
    }
    void hc_before_restore(int /*pos*/) {
        cur_pos = 0;
        for (auto& rk : ranks) invalidate_rotation(rk);
    }
    void hc_after_restore(int pos) { cur_pos = pos; }
    size_t total_vram_bytes() const override {
        size_t s = 0; for (const auto& d : devs) s += d.total_vram_bytes; return s;
    }

    int32_t forward_chunk(const int32_t* tokens, int M, bool compute_logits) override {
        if (M <= 0 || M > MAX_PREFILL_CHUNK) throw std::runtime_error("Invalid chunk size");
        if (M > max_ctx - cur_pos) throw std::runtime_error("Context limit exceeded (" + std::to_string(max_ctx) + ")");

        const int q_dim_loc = h_local * cfg.head_dim;
        const int kv_dim_loc = kv_local * cfg.head_dim;
        if (prism_active || ptq10::is_prism_quant(ranks[0].tok_embd.type)) {
            if (!tokens) throw std::invalid_argument("missing Qwen35 input tokens");
            for (int i = 0; i < M; ++i)
                if (tokens[i] < 0 || tokens[i] >= cfg.vocab_size) throw std::out_of_range("Qwen35 token outside vocabulary");
        }
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(cfg.head_dim));
        const size_t x_elems = static_cast<size_t>(M) * cfg.n_embd;

        std::vector<float*> partial_ptrs(tp), x_ptrs(tp);
        for (int r = 0; r < tp; ++r) {
            partial_ptrs[r] = ranks[r].d_partial;
            x_ptrs[r] = ranks[r].d_x;
            devs[r].q.memcpy(ranks[r].d_tokens, tokens, sizeof(int32_t) * M);
            if (prism_active) devs[r].q.wait_and_throw();
            if (ptq10::is_prism_quant(ranks[r].tok_embd.type)) {
                ptq10::launch_embed_lookup(devs[r].q, ranks[r].tok_embd.ptr, ranks[r].d_tokens,
                                           ranks[r].d_x, M, cfg.n_embd, cfg.vocab_size, ranks[r].tok_embd.type);
            } else {
                launch_embed_lookup(devs[r].q, ranks[r].tok_embd.type, ranks[r].tok_embd.ptr,
                                    ranks[r].d_tokens, ranks[r].d_x, M, cfg.n_embd, 1.0f);
            }
            if (prism_inverse_embedding) {
                const float* signs = ranks[r].prism_signs.empty() ? nullptr : ranks[r].prism_signs.at(cfg.n_embd);
                ptq10::launch_fwht(devs[r].q, ranks[r].d_x, signs, ranks[r].d_x, M, cfg.n_embd, true,
                                   0, 0, 0, prism_block_size);
            }
        }

        for (int l = 0; l < n_trunk; ++l) {
            for (int r = 0; r < tp; ++r) {
                auto& q = devs[r].q;
                auto& rk = ranks[r];
                const auto& lw = rk.layers[l];

                launch_rmsnorm(q, rk.d_x, lw.attn_norm, rk.d_norm, M, cfg.n_embd, cfg.rms_eps);
                invalidate_rotation(rk);

                if (!lw.is_recurrent) {
                    launch_prism_gemm(q, rk, lw.wq.type, lw.wq.ptr, rk.d_norm, rk.d_qfull, 2 * q_dim_loc, cfg.n_embd, M);
                    launch_split_q_gate(q, rk.d_qfull, rk.d_q, rk.d_qgate, M, h_local, cfg.head_dim);
                    launch_prism_gemm(q, rk, lw.wk.type, lw.wk.ptr, rk.d_norm, rk.d_k, kv_dim_loc, cfg.n_embd, M);
                    launch_prism_gemm(q, rk, lw.wv.type, lw.wv.ptr, rk.d_norm, rk.d_v, kv_dim_loc, cfg.n_embd, M);

                    if (lw.q_norm) launch_head_rmsnorm(q, rk.d_q, lw.q_norm, M, h_local,  cfg.head_dim, cfg.rms_eps);
                    if (lw.k_norm) launch_head_rmsnorm(q, rk.d_k, lw.k_norm, M, kv_local, cfg.head_dim, cfg.rms_eps);

                    launch_rope(q, rk.d_q, M, h_local,  cfg.head_dim, cfg.rope_dim, cur_pos, cfg.rope_theta, true, nullptr);
                    launch_rope(q, rk.d_k, M, kv_local, cfg.head_dim, cfg.rope_dim, cur_pos, cfg.rope_theta, true, nullptr);

                    if (!q8_kv) {
                        launch_kv_write_f16(q, rk.d_k, rk.d_v, lw.k_f16, lw.v_f16, M, cur_pos, kv_local, cfg.head_dim);
                        launch_gqa_attn_impl<false>(q, rk.d_q, lw.k_f16, lw.v_f16, nullptr, nullptr, nullptr, nullptr,
                                                    rk.d_attn, M, cur_pos, h_local, kv_local, cfg.head_dim, attn_scale, 0);
                    } else {
                        launch_kv_write_q8(q, rk.d_k, rk.d_v, lw.k_q8, lw.k_sc, lw.v_q8, lw.v_sc, M, cur_pos, kv_local, cfg.head_dim);
                        launch_gqa_attn_impl<true>(q, rk.d_q, nullptr, nullptr, lw.k_q8, lw.k_sc, lw.v_q8, lw.v_sc,
                                                   rk.d_attn, M, cur_pos, h_local, kv_local, cfg.head_dim, attn_scale, 0);
                    }

                    launch_mul_sigmoid_gate(q, rk.d_attn, rk.d_qgate, static_cast<size_t>(M) * q_dim_loc);
                    if (tp == 1) launch_prism_gemm(q, rk, lw.wo.type, lw.wo.ptr, rk.d_attn, rk.d_x,       cfg.n_embd, q_dim_loc, M, nullptr, true);
                    else         launch_prism_gemm(q, rk, lw.wo.type, lw.wo.ptr, rk.d_attn, rk.d_partial, cfg.n_embd, q_dim_loc, M, nullptr, false);
                } else {
                    launch_prism_gemm(q, rk, lw.wqkv.type,        lw.wqkv.ptr,        rk.d_norm, rk.d_qkv,       conv_dim_loc, cfg.n_embd, M);
                    launch_prism_gemm(q, rk, lw.wgate_attn.type,  lw.wgate_attn.ptr,  rk.d_norm, rk.d_z,         v_dim_loc,    cfg.n_embd, M);
                    launch_prism_gemm(q, rk, lw.w_ssm_alpha.type, lw.w_ssm_alpha.ptr, rk.d_norm, rk.d_alpha_raw, hv_local,     cfg.n_embd, M);
                    launch_prism_gemm(q, rk, lw.w_ssm_beta.type,  lw.w_ssm_beta.ptr,  rk.d_norm, rk.d_beta_raw,  hv_local,     cfg.n_embd, M);

                    launch_gdn_beta_g(q, rk.d_alpha_raw, rk.d_beta_raw, lw.ssm_dt_bias, lw.ssm_a, rk.d_beta, rk.d_g, M, hv_local);
                    launch_conv1d_silu_split(q, rk.d_qkv, lw.ssm_conv1d, lw.conv_state, rk.d_gdn_q, rk.d_gdn_k, rk.d_gdn_v, M, qk_dim, v_dim_loc);
                    launch_head_l2_norm(q, rk.d_gdn_q, M, H_k, S, cfg.rms_eps);
                    launch_head_l2_norm(q, rk.d_gdn_k, M, H_k, S, cfg.rms_eps);
                    launch_gdn_step(q, rk.d_gdn_q, rk.d_gdn_k, rk.d_gdn_v, rk.d_g, rk.d_beta, lw.ssm_state, rk.d_gdn_out, M, H_k, hv_local, S, r * hv_local);
                    launch_gated_rmsnorm_silu(q, rk.d_gdn_out, rk.d_z, lw.ssm_norm, rk.d_gdn_norm, M, hv_local, S, cfg.rms_eps);
                    if (tp == 1) launch_prism_gemm(q, rk, lw.ssm_out.type, lw.ssm_out.ptr, rk.d_gdn_norm, rk.d_x,       cfg.n_embd, v_dim_loc, M, nullptr, true, true);
                    else         launch_prism_gemm(q, rk, lw.ssm_out.type, lw.ssm_out.ptr, rk.d_gdn_norm, rk.d_partial, cfg.n_embd, v_dim_loc, M, nullptr, false, true);
                }
            }
            if (tp > 1) allreduce.sum_and_add_residual(devs, partial_ptrs, x_ptrs, x_elems);

            for (int r = 0; r < tp; ++r) {
                auto& q = devs[r].q;
                auto& rk = ranks[r];
                const auto& lw = rk.layers[l];

                launch_rmsnorm(q, rk.d_x, lw.ffn_norm, rk.d_norm, M, cfg.n_embd, cfg.rms_eps);
                invalidate_rotation(rk);
                if (lw.is_moe) {
                    int e_lo = r * exp_local;
                    int e_hi = e_lo + exp_local;
                    launch_prism_gemm(q, rk, lw.w_router.type, lw.w_router.ptr, rk.d_norm, rk.d_router_logits, cfg.expert_count, cfg.n_embd, M);
                    launch_moe_route(q, rk.d_router_logits, M, cfg.expert_count, cfg.expert_used_count,
                                     false, true, nullptr, rk.d_exp_ids, rk.d_exp_wts);
                    float* dst_moe = (tp == 1) ? rk.d_x : rk.d_partial;
                    launch_moe_ffn(q, lw.w_gate_exps.type, lw.w_down_exps.type, false,
                                   lw.w_gate_exps.ptr, lw.fused_moe_gu ? nullptr : lw.w_up_exps.ptr, lw.w_down_exps.ptr,
                                   rk.d_norm, rk.d_exp_ids, rk.d_exp_wts, rk.d_moe_act, dst_moe,
                                   M, cfg.expert_used_count, cfg.expert_ff_len, cfg.n_embd, (tp == 1), e_lo, e_hi);

                    if (lw.has_shexp && r == 0) {
                        int sff = lw.w_gate_shexp.N;
                        launch_prism_gemm(q, rk, lw.w_gate_shexp.type, lw.w_gate_shexp.ptr, rk.d_norm, rk.d_gate, sff, cfg.n_embd, M);
                        launch_prism_gemm(q, rk, lw.w_up_shexp.type,   lw.w_up_shexp.ptr,   rk.d_norm, rk.d_up,   sff, cfg.n_embd, M);
                        launch_swiglu(q, rk.d_gate, rk.d_up, rk.d_act, M, sff, false);
                        launch_prism_gemm(q, rk, lw.w_down_shexp.type, lw.w_down_shexp.ptr, rk.d_act, rk.d_shexp_out, cfg.n_embd, sff, M);
                        launch_add_sigmoid_gated_shexp(q, rk.d_norm, lw.w_gate_inp_shexp, rk.d_shexp_out, dst_moe, M, cfg.n_embd);
                    }
                } else {
                    launch_prism_gemm(q, rk, lw.wgate.type, lw.wgate.ptr, rk.d_norm, rk.d_gate, ff_local, cfg.n_embd, M);
                    launch_prism_gemm(q, rk, lw.wup.type,   lw.wup.ptr,   rk.d_norm, rk.d_up,   ff_local, cfg.n_embd, M);
                    launch_swiglu(q, rk.d_gate, rk.d_up, rk.d_act, M, ff_local, false);
                    if (tp == 1) launch_prism_gemm(q, rk, lw.wdown.type, lw.wdown.ptr, rk.d_act, rk.d_x,       cfg.n_embd, ff_local, M, nullptr, true);
                    else         launch_prism_gemm(q, rk, lw.wdown.type, lw.wdown.ptr, rk.d_act, rk.d_partial, cfg.n_embd, ff_local, M, nullptr, false);
                }
            }
            if (tp > 1) allreduce.sum_and_add_residual(devs, partial_ptrs, x_ptrs, x_elems);
        }

        cur_pos += M;
        hc.on_tokens(1, tokens, M);
        if (!compute_logits) return -1;

        auto& q0 = devs[0].q;
        auto& r0 = ranks[0];
        const float* last_x = r0.d_x + static_cast<size_t>(M - 1) * cfg.n_embd;
        launch_rmsnorm(q0, last_x, r0.output_norm, r0.d_norm, 1, cfg.n_embd, cfg.rms_eps);
        invalidate_rotation(r0);
        launch_prism_gemm(q0, r0, r0.lm_head.type, r0.lm_head.ptr, r0.d_norm, r0.d_logits, cfg.vocab_size, cfg.n_embd, 1);
        if (sampling_active()) return sample_last_row_1rank(q0, r0.d_logits, cfg.vocab_size, cur_pos);
        launch_argmax(q0, r0.d_logits, cfg.vocab_size, r0.d_argmax);
        int32_t next_tok = 0;
        q0.memcpy(&next_tok, r0.d_argmax, sizeof(int32_t));
        q0.wait_and_throw();
        return next_tok;
    }
};

} // namespace b70
