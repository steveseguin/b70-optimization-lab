#pragma once
// models/qwen4_graph.hpp — Native Xe2 Qwen4 (qwen4exp) Graph (e.g. Qwen4-35B-A3B-UD-Q4_K_XL)
// Exact mathematical match to llama.cpp/src/models/qwen4exp.cpp!
// Features:
//   - 4-stream Hyper-Connections (hc=4, low_rank=256) with fused 0-spill Xe2 kernels
//   - Lazy-mmap PLE (Per-Layer Embedding) n-gram hash (ngram=3, 16 heads x 128, IQ4_NL) + dilated causal conv1d (k=4, d=3)
//   - 3:1 Gated DeltaNet (30 layers, merged attn_qkv_gate & ssm_beta_alpha, SIGMOID output gate!)
//   - QSA Full Attention (10 trunk layers + MTP layer 40) with MQA kpool=4 indexer + direct sparse attention (<= 2048+3)
//     and zero-overhead dense fast-path when pos <= 2048
//   - 256-expert top-8 MoE (reusing b70-engine v0.8 Grouped MoE XMX DPAS prefill) + sigmoid-gated shared expert
//   - Full 1x / 2x / 4x Tensor Parallelism (including n_kv_heads=2 pair-replication on TP=4 & vocab-sharded lm_head!)
//   - Built-in Layer-40 MTP Speculative Drafting (--mtp 0..3, default 2 when blk.40 present) with exact state rollback

#include "model_graph.hpp"
#include "../../../shared/device.hpp"
#include "../../../shared/tp_allreduce.hpp"
#include "../../../shared/xe2_gemv.hpp"
#include "../../../shared/xe2_ops.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace b70 {

class Qwen4Graph final : public ModelGraph {
public:
    static constexpr int MAX_PREFILL_CHUNK = 256;
    static constexpr int MAX_MTP_DRAFT = 3;
    static constexpr int MAX_LOGIT_BATCH = MAX_MTP_DRAFT + 1;
    static constexpr int RAW_RING = 512; // >= MAX_PREFILL_CHUNK + kpool + MAX_MTP_DRAFT

    struct HCWeights {
        float* norm = nullptr;            // [hc * E]
        bool fused_down_inject = false;
        DevWeight down_inject;            // [hc*E, hc_lr + hc] when fused
        DevWeight down;                   // [hc*E, hc_lr] when split or head mixer
        DevWeight inject;                 // [hc*E, hc] when split (null for head mixer)
        DevWeight up;                     // [hc_lr, hc*E]
    };

    struct LayerShard {
        bool is_recurrent = true;
        bool is_ple = false;
        bool is_moe = false;
        bool has_qsa = false;

        HCWeights hc_attn;
        HCWeights hc_ffn;

        // PLE weights & persistent dilated conv state (blk.1)
        DevWeight ple_key;                // [E, hc*E]
        DevWeight ple_value;              // [E, E]
        float* ple_norm_key = nullptr;    // [hc*E]
        float* ple_norm_query = nullptr;  // [hc*E]
        float* ple_norm_conv = nullptr;   // [hc*E]
        float* ple_conv1d = nullptr;      // [hc*E, 4]
        float* ple_conv_state = nullptr;  // [hc*E, 9]
        float* ple_conv_snaps = nullptr;  // [mtp_draft, hc*E, 9]

        // QSA Full-Attention weights & caches (!is_recurrent)
        DevWeight wq, wk, wv, wo;
        float* q_norm = nullptr;
        float* k_norm = nullptr;
        sycl::half* k_f16 = nullptr;
        sycl::half* v_f16 = nullptr;
        int8_t*     k_q8  = nullptr;
        sycl::half* k_sc  = nullptr;
        int8_t*     v_q8  = nullptr;
        sycl::half* v_sc  = nullptr;

        // QSA MQA Indexer weights & caches
        DevWeight idx_q_proj;             // [E, idx_n_head * idx_dim]
        DevWeight idx_k_proj;             // [E, idx_dim]
        float* idx_q_norm = nullptr;      // [idx_dim]
        float* idx_k_norm = nullptr;      // [idx_dim]
        float* idx_k_raw_ring = nullptr;  // [RAW_RING, idx_dim]
        sycl::half* idx_k_pooled = nullptr; // [max_blocks, idx_dim]

        // Gated DeltaNet weights & persistent states (is_recurrent)
        bool fused_qkv_z = false;
        DevWeight wqkv_z;                 // [E, conv_dim_loc + v_dim_loc] when fused
        DevWeight wqkv;                   // [E, conv_dim_loc] when split
        DevWeight wgate_z;                // [E, v_dim_loc] when split
        bool fused_ba = false;
        DevWeight w_ba;                   // [E, 2 * hv_local] (beta then alpha) when fused
        DevWeight w_beta;                 // [E, hv_local] when split
        DevWeight w_alpha;                // [E, hv_local] when split
        DevWeight ssm_out;                // [v_dim_loc, E]
        float* ssm_conv1d  = nullptr;     // [conv_dim_loc, 4]
        float* ssm_a       = nullptr;     // [hv_local]
        float* ssm_dt_bias = nullptr;     // [hv_local]
        float* ssm_norm    = nullptr;     // [S]
        float* conv_state  = nullptr;     // [conv_dim_loc, 3]
        float* ssm_state   = nullptr;     // [hv_local, S, S]
        float* conv_snaps  = nullptr;     // [mtp_draft, conv_dim_loc, 3]
        float* ssm_snaps   = nullptr;     // [mtp_draft, hv_local, S, S]

        // Dense SwiGLU FFN fallback (when !is_moe)
        DevWeight wgate, wup, wdown;

        // MoE FFN (256x8 routed + sigmoid-gated shared expert)
        DevWeight w_router;
        bool fused_moe_gu = false;
        DevWeight w_gate_exps;
        DevWeight w_up_exps;
        DevWeight w_down_exps;
        bool has_shexp = false;
        DevWeight w_gate_shexp;
        DevWeight w_up_shexp;
        DevWeight w_down_shexp;
        float* w_gate_inp_shexp = nullptr;

        // MTP extra weights (blk.40 only)
        DevWeight mtp_eh_proj;            // [2*E, E]
        float* mtp_enorm = nullptr;       // [E]
        float* mtp_hnorm = nullptr;       // [hc*E]
        HCWeights mtp_hc_head;
    };

    struct RankState {
        DevWeight tok_embd;
        DevWeight lm_head;                // vocab-sharded [E, v_count]
        int v_start = 0;
        int v_count = 0;
        HCWeights hc_head;                // output_hc_{norm,down,up}
        std::vector<LayerShard> layers;   // size = n_layers (trunk + optional MTP blk.40)

        int32_t* d_tokens = nullptr;
        int32_t* d_argmax_ids = nullptr;     // [MAX_LOGIT_BATCH]
        float*   d_argmax_vals = nullptr;    // [MAX_LOGIT_BATCH]
        int32_t* d_argmax_tmp_ids = nullptr; // [MAX_LOGIT_BATCH * B70_ARGMAX_PARTS]
        float*   d_argmax_tmp_vals = nullptr;// [MAX_LOGIT_BATCH * B70_ARGMAX_PARTS]
        float* d_emb = nullptr;           // [MAX_PREFILL_CHUNK, E]
        float* d_res_hc = nullptr;        // [MAX_PREFILL_CHUNK, hc_dim]
        float* d_hc_xn = nullptr;         // [MAX_PREFILL_CHUNK, hc_dim]
        float* d_hc_lo_inj = nullptr;     // [MAX_PREFILL_CHUNK, hc_lr + hc]
        float* d_hc_lo = nullptr;         // [MAX_PREFILL_CHUNK, hc_lr]
        float* d_hc_inject = nullptr;     // [MAX_PREFILL_CHUNK, hc]
        float* d_hc_gate = nullptr;       // [MAX_PREFILL_CHUNK, hc_dim]
        float* d_cur = nullptr;           // [MAX_PREFILL_CHUNK, E]
        float* d_partial = nullptr;       // [MAX_PREFILL_CHUNK, E]

        // PLE scratch
        float* d_ple_emb = nullptr;       // [MAX_PREFILL_CHUNK, ple_emb_dim]
        float* d_ple_key = nullptr;       // [MAX_PREFILL_CHUNK, hc_dim]
        float* d_ple_val = nullptr;       // [MAX_PREFILL_CHUNK, E]
        float* d_ple_gated = nullptr;     // [MAX_PREFILL_CHUNK, hc_dim]
        float* d_ple_norm = nullptr;      // [MAX_PREFILL_CHUNK, hc_dim]

        // QSA & Indexer scratch
        float* d_qfull = nullptr;
        float* d_q = nullptr;
        float* d_qgate = nullptr;
        float* d_k = nullptr;
        float* d_v = nullptr;
        float* d_attn = nullptr;
        float* d_idx_q = nullptr;         // [MAX_PREFILL_CHUNK, idx_n_head * idx_dim]
        float* d_idx_k_raw = nullptr;     // [MAX_PREFILL_CHUNK, idx_dim]
        float* d_idx_scores = nullptr;    // [MAX_PREFILL_CHUNK, max_blocks] (only when max_ctx > top_k)
        int32_t* d_top_blocks = nullptr;  // [MAX_PREFILL_CHUNK, n_top_pool]

        // GDN scratch
        float* d_qkvz = nullptr;          // [MAX_PREFILL_CHUNK, conv_dim_loc + v_dim_loc]
        float* d_ba_raw = nullptr;        // [MAX_PREFILL_CHUNK, 2 * hv_local]
        float* d_beta = nullptr;
        float* d_g = nullptr;
        float* d_gdn_q = nullptr;
        float* d_gdn_k = nullptr;
        float* d_gdn_v = nullptr;
        float* d_gdn_out = nullptr;
        float* d_gdn_norm = nullptr;

        // FFN / MoE scratch
        float* d_gate = nullptr;
        float* d_up = nullptr;
        float* d_act = nullptr;
        float* d_shexp_out = nullptr;
        float* d_router_logits = nullptr;
        int32_t* d_exp_ids = nullptr;
        float* d_exp_wts = nullptr;
        float* d_moe_act = nullptr;

        // LM head & MTP scratch
        float* d_logits = nullptr;        // [MAX_LOGIT_BATCH, v_count]
        float* d_last_h = nullptr;        // [hc_dim]
        float* d_mtp_h_in = nullptr;      // [MAX_PREFILL_CHUNK, hc_dim]
        float* d_mtp_eh_cat = nullptr;    // [MAX_PREFILL_CHUNK * hc, 2 * E]
        float* d_mtp_res_hc = nullptr;    // [MAX_PREFILL_CHUNK, hc_dim]

        // Contiguous per-rank GDN recurrent state & MTP snapshot slabs (30 layers -> 2 memcpys on rollback!)
        float* d_conv_state_slab = nullptr; // [n_rec_layers, conv_dim_loc, 3]
        float* d_ssm_state_slab  = nullptr; // [n_rec_layers, hv_local, S, S]
        float* d_conv_snaps_slab = nullptr; // [mtp_draft, n_rec_layers, conv_dim_loc, 3]
        float* d_ssm_snaps_slab  = nullptr; // [mtp_draft, n_rec_layers, hv_local, S, S]
    };

    ModelConfig cfg;
    int max_ctx = 8192;
    bool q8_kv = false;
    bool has_moe = false;
    bool has_ple = false;
    bool has_mtp = false;
    int mtp_draft = 0;
    int n_trunk = 40;
    int n_rec_layers = 0;
    size_t conv_snap_stride = 0;
    size_t ssm_snap_stride = 0;
    int tp = 1;
    int cur_pos = 0;
    int mtp_pos = 0;

    int hc = 4;
    int hc_dim = 8192;
    int hc_lr = 256;

    int h_local = 0;
    int kv_local = 0;
    int ff_local = 0;
    int exp_local = 0;
    int shexp_ff = 0;
    int H_k = 16;
    int H_v = 32;
    int hk_local = 16;
    int hv_local = 32;
    int S = 128;
    int qk_dim_full = 2048;
    int qk_dim = 2048;
    int v_dim_loc = 4096;
    int conv_dim_loc = 8192;
    bool gdn_shard_qk = false;

    int idx_n_head = 4;
    int idx_dim = 128;
    int kpool = 4;
    int top_k = 2048;
    int n_top_pool = 512;
    int max_blocks = 2049;
    bool qsa_can_trigger = false;

    // Lazy mmap PLE host table (kept alive via shared/owned reference to GGUF MappedFile!)
    // Note: UniversalEngine keeps GGUFFile as a local inside its constructor! So Qwen4Graph MUST keep the PLE MappedFile alive!
    std::unique_ptr<MappedFile> ple_owned_file;
    const uint8_t* ple_table_ptr = nullptr;
    uint32_t ple_table_type = GGML_IQ4_NL;
    size_t ple_row_bytes = 0;
    int64_t ple_n_rows = 0;
    int ple_head_dim = 128;
    int ple_emb_dim = 2048;
    float ple_scale = 1.0f;

    static constexpr int ARGMAX_STRIDE = 16; // 64-byte cache-line stride >= MAX_LOGIT_BATCH (zero false sharing)

    // Host staging buffers & TPAllReduce MUST be declared BEFORE devs so they always outlive every device queue!
    std::vector<int32_t> token_history;
    std::vector<int32_t> ple_rows_buf;
    PageAlignedBuffer<float> ple_host_buf;
    std::vector<PageAlignedBuffer<int32_t>> h_tok_stage;
    std::vector<PageAlignedBuffer<int32_t>> h_mtp_tok_stage;
    PageAlignedBuffer<int32_t> argmax_ids_host;
    PageAlignedBuffer<float> argmax_vals_host;
    TPAllReduce allreduce;

    std::vector<DeviceContext> devs;
    std::vector<RankState> ranks;
    std::vector<sycl::event> ple_upload_evs;
    std::vector<sycl::event> tok_upload_evs;
    std::vector<sycl::event> mtp_tok_upload_evs;
    std::vector<uint8_t> ple_ev_valid;
    std::vector<uint8_t> tok_ev_valid;
    std::vector<uint8_t> mtp_tok_ev_valid;

    bool prof_on = false;
    ProfAccum prof_prefill;
    ProfAccum prof_decode;
    ProfAccum* active_prof = nullptr;

    Qwen4Graph(const GGUFFile& gguf, const std::vector<int>& cards, int ctx_limit, bool use_q8_kv,
               int req_mtp_draft = -1)
        : cfg(gguf.cfg), q8_kv(use_q8_kv), tp(static_cast<int>(cards.size())),
          prof_on(b70_prof_enabled()),
          prof_prefill("prefill", prof_on),
          prof_decode("decode", prof_on) {
        if (tp != 1 && tp != 2 && tp != 4) {
            throw std::runtime_error("Qwen4Graph supports TP of 1, 2, or 4 (got " + std::to_string(tp) + ")");
        }
        if (cfg.hc_mult <= 1 || cfg.hc_low_rank <= 0) {
            throw std::runtime_error("Qwen4Graph missing hyper_connection metadata");
        }
        if (cfg.ssm_conv_kernel != 4) {
            throw std::runtime_error("Qwen4Graph requires ssm_conv_kernel == 4");
        }
        if (cfg.head_dim != 256) {
            throw std::runtime_error("Qwen4Graph expects attention head_dim == 256 (got " + std::to_string(cfg.head_dim) + ")");
        }
        if (cfg.rope_dim != 64) {
            throw std::runtime_error("Qwen4Graph expects rope_dim == 64 (got " + std::to_string(cfg.rope_dim) + ")");
        }
        if (cfg.vocab_size <= 0) {
            throw std::runtime_error("Qwen4Graph invalid vocab_size=" + std::to_string(cfg.vocab_size));
        }

        hc      = cfg.hc_mult;
        hc_dim  = hc * cfg.n_embd;
        hc_lr   = cfg.hc_low_rank;
        n_trunk = cfg.n_trunk_layers();
        has_moe = (cfg.expert_count > 0);
        has_ple = (cfg.ple_n_heads > 0);
        has_mtp = (cfg.nextn_predict_layers >= 1 && n_trunk < cfg.n_layers &&
                   gguf.find("blk." + std::to_string(n_trunk) + ".nextn.eh_proj.weight") != nullptr);
        if (req_mtp_draft < 0) {
            mtp_draft = has_mtp ? 2 : 0;
        } else {
            mtp_draft = has_mtp ? std::max(0, std::min(req_mtp_draft, MAX_MTP_DRAFT)) : 0;
        }

        max_ctx = std::min(ctx_limit > 0 ? ctx_limit : 8192, cfg.max_ctx_train);
        if (q8_kv && (cfg.head_dim % 32 != 0)) {
            throw std::runtime_error("Q8 KV cache requires head_dim divisible by 32");
        }

        H_k = cfg.ssm_group_count;
        H_v = cfg.ssm_time_step_rank;
        S   = cfg.ssm_state_size;
        if (S != 128 && S != 64) {
            throw std::runtime_error("Qwen4Graph expects ssm_state_size 128 or 64 (got " + std::to_string(S) + ")");
        }
        if (cfg.n_heads % tp != 0 || H_v % tp != 0) {
            throw std::runtime_error("Qwen4 attention/GDN head counts not divisible by TP=" + std::to_string(tp));
        }
        if (cfg.n_kv_heads >= tp) {
            if (cfg.n_kv_heads % tp != 0)
                throw std::runtime_error("Qwen4 n_kv_heads not divisible by TP=" + std::to_string(tp));
            kv_local = cfg.n_kv_heads / tp;
        } else {
            // Pair-replicate KV heads when n_kv_heads < tp (e.g. n_kv_heads=2 on TP=4!)
            if (tp % cfg.n_kv_heads != 0)
                throw std::runtime_error("Qwen4 TP must be a multiple of n_kv_heads");
            kv_local = 1;
        }
        if (has_moe) {
            if (cfg.expert_count > 512) {
                throw std::runtime_error("Qwen4Graph MoE expert_count exceeds router limit 512 (got " + std::to_string(cfg.expert_count) + ")");
            }
            if (cfg.expert_used_count <= 0 || cfg.expert_used_count > 16 || cfg.expert_used_count > cfg.expert_count) {
                throw std::runtime_error("Qwen4Graph MoE expert_used_count out of valid range 1..16 (got " + std::to_string(cfg.expert_used_count) + ")");
            }
            if (cfg.expert_count % tp != 0) {
                throw std::runtime_error("Qwen4 MoE expert_count not divisible by TP=" + std::to_string(tp));
            }
        }
        if (!has_moe && cfg.n_ff % tp != 0) {
            throw std::runtime_error("Qwen4 dense FFN not divisible by TP=" + std::to_string(tp));
        }

        h_local      = cfg.n_heads / tp;
        ff_local     = has_moe ? cfg.expert_ff_len : (cfg.n_ff / tp);
        exp_local    = has_moe ? (cfg.expert_count / tp) : 0;
        shexp_ff     = has_moe ? cfg.expert_shared_ff_len : 0;
        hv_local     = H_v / tp;
        // Shard GDN Q/K heads across TP when H_v is an integer multiple of H_k, H_k divides cleanly by tp,
        // and each contiguous Q/K-group V-head block (hk_local * S) aligns to 256 (all GGML quant block sizes).
        gdn_shard_qk = (tp > 1) && (H_v % H_k == 0) && (H_k % tp == 0) && (((H_k / tp) * S) % 256 == 0);
        hk_local     = gdn_shard_qk ? (H_k / tp) : H_k;
        qk_dim_full  = H_k * S;
        qk_dim       = hk_local * S;
        v_dim_loc    = hv_local * S;
        conv_dim_loc = 2 * qk_dim + v_dim_loc;

        idx_n_head = cfg.indexer_n_head > 0 ? cfg.indexer_n_head : 4;
        idx_dim    = cfg.indexer_head_dim > 0 ? cfg.indexer_head_dim : 128;
        kpool      = cfg.indexer_kpool > 0 ? cfg.indexer_kpool : 4;
        top_k      = cfg.indexer_top_k > 0 ? cfg.indexer_top_k : 2048;
        if (idx_dim != 128) {
            throw std::runtime_error("Qwen4Graph expects indexer_head_dim == 128 (got " + std::to_string(idx_dim) + ")");
        }
        if (kpool <= 0 || top_k <= 0 || (top_k % kpool) != 0) {
            throw std::runtime_error("Qwen4Graph invalid QSA indexer kpool=" + std::to_string(kpool) +
                                     " / top_k=" + std::to_string(top_k));
        }
        n_top_pool = top_k / kpool;
        max_blocks = max_ctx / kpool + 1;
        // Sparse attention can only trigger once seq_len >= top_k + kpool (nv_blocks > top_k / kpool).
        // When max_ctx <= top_k + kpool - 1 (<= 2051), skip indexer projection/pooling completely!
        qsa_can_trigger = (max_ctx > top_k + kpool - 1);

        // Setup lazy-mmap PLE table (re-open its own MappedFile so it outlives the temporary GGUFFile!)
        if (has_ple) {
            if (cfg.ple_conv_kernel != 4 || cfg.ple_ngram_size != 3) {
                throw std::runtime_error("Qwen4Graph PLE expects conv_kernel==4, ngram_size==3");
            }
            const TensorInfo* ple_ti = gguf.find("per_layer_token_embd.weight");
            if (!ple_ti) {
                throw std::runtime_error("Missing per_layer_token_embd.weight (pass --ple <shard2.gguf> or place shard 2 alongside shard 1)");
            }
            ple_head_dim = cfg.n_embd_per_layer > 0 ? cfg.n_embd_per_layer : static_cast<int>(ple_ti->ne[0]);
            ple_emb_dim  = ple_head_dim * cfg.ple_n_heads;
            ple_table_type = ple_ti->type;
            ple_row_bytes  = ggml_row_bytes(ple_ti->type, ple_ti->ne[0]);
            ple_n_rows     = static_cast<int64_t>(ple_ti->ne[1]);
            validate_ple_metadata(
                cfg.ple_ngram_size, cfg.ple_heads_per_ngram, cfg.ple_n_heads,
                ple_head_dim, ple_ti->ne[0], ple_n_rows,
                cfg.ple_layer_multipliers, cfg.ple_head_offsets, cfg.ple_head_vocab_sizes
            );
            if (const TensorInfo* ps_ti = gguf.find("per_layer_token_embd.scale")) {
                ple_scale = rd_f32(ps_ti->host_ptr);
            }
            // Re-open persistent lazy mmap on the exact shard holding per_layer_token_embd.weight
            const size_t ple_byte_off = static_cast<size_t>(ple_ti->host_ptr - ple_ti->file_ptr->data);
            ple_owned_file = std::make_unique<MappedFile>(ple_ti->file_ptr->path, /*random_access=*/true);
            if (ple_byte_off > ple_owned_file->size || ple_ti->nbytes > ple_owned_file->size - ple_byte_off) {
                throw std::runtime_error("PLE shard mmap size mismatch");
            }
            ple_table_ptr = ple_owned_file->data + ple_byte_off;
            ple_owned_file->advise_random(ple_table_ptr, ple_ti->nbytes);
            ple_rows_buf.resize(static_cast<size_t>(MAX_PREFILL_CHUNK) * cfg.ple_n_heads);
            ple_host_buf.resize(static_cast<size_t>(MAX_PREFILL_CHUNK) * ple_emb_dim);
            ple_upload_evs.resize(tp);
            ple_ev_valid.assign(tp, 0);
        }

        h_tok_stage.resize(tp);
        h_mtp_tok_stage.resize(tp);
        for (int r = 0; r < tp; ++r) {
            h_tok_stage[r].resize(MAX_PREFILL_CHUNK);
            h_mtp_tok_stage[r].resize(MAX_PREFILL_CHUNK);
        }
        argmax_ids_host.resize(static_cast<size_t>(tp) * ARGMAX_STRIDE);
        argmax_vals_host.resize(static_cast<size_t>(tp) * ARGMAX_STRIDE);
        tok_upload_evs.resize(tp);
        mtp_tok_upload_evs.resize(tp);
        tok_ev_valid.assign(tp, 0);
        mtp_tok_ev_valid.assign(tp, 0);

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

        auto release_if_last = [&](const TensorInfo& ti, int r) -> const MappedFile* {
            return (r == tp - 1) ? ti.file_ptr : nullptr;
        };

        auto load_hc_weights = [&](int r, const std::string& norm_n, const std::string& di_n,
                                   const std::string& d_n, const std::string& inj_n, const std::string& u_n,
                                   bool need_inject) -> HCWeights {
            HCWeights w;
            const TensorInfo& n_ti = gguf.require(norm_n);
            const TensorInfo& u_ti = gguf.require(u_n);
            w.norm = devs[r].upload_f32(n_ti);
            w.up   = devs[r].upload_weight(u_ti, stage, release_if_last(u_ti, r));
            if (need_inject) {
                if (const TensorInfo* di_ti = gguf.find(di_n)) {
                    w.fused_down_inject = true;
                    w.down_inject = devs[r].upload_weight(*di_ti, stage, release_if_last(*di_ti, r));
                } else {
                    const TensorInfo& d_ti = gguf.require(d_n);
                    const TensorInfo& i_ti = gguf.require(inj_n);
                    w.fused_down_inject = false;
                    w.down   = devs[r].upload_weight(d_ti, stage, release_if_last(d_ti, r));
                    w.inject = devs[r].upload_weight(i_ti, stage, release_if_last(i_ti, r));
                }
            } else {
                const TensorInfo& d_ti = gguf.require(d_n);
                w.fused_down_inject = false;
                w.down = devs[r].upload_weight(d_ti, stage, release_if_last(d_ti, r));
            }
            return w;
        };

        const TensorInfo& emb_ti = gguf.require("token_embd.weight");
        const TensorInfo* out_w_ti = gguf.find("output.weight");
        const TensorInfo& lm_ti = out_w_ti ? *out_w_ti : emb_ti;
        const int total_layers_to_load = (mtp_draft > 0 && has_mtp) ? (n_trunk + 1) : n_trunk;

        for (int r = 0; r < tp; ++r) {
            ranks[r].tok_embd = devs[r].upload_weight(emb_ti, stage, release_if_last(emb_ti, r));
            ranks[r].v_start  = (cfg.vocab_size * r) / tp;
            int v_end         = (cfg.vocab_size * (r + 1)) / tp;
            ranks[r].v_count  = v_end - ranks[r].v_start;
            ranks[r].lm_head  = (tp == 1)
                ? devs[r].upload_weight(lm_ti, stage, release_if_last(lm_ti, r))
                : devs[r].upload_weight_row_slice(lm_ti, ranks[r].v_start, ranks[r].v_count, stage, release_if_last(lm_ti, r));
            ranks[r].hc_head  = load_hc_weights(r, "output_hc_norm.weight", "", "output_hc_down.weight", "", "output_hc_up.weight", false);
            ranks[r].layers.resize(total_layers_to_load);
        }

        const int q_dim_loc = h_local * cfg.head_dim;
        const int kv_dim_loc = kv_local * cfg.head_dim;
        const int kv_blks_loc = kv_dim_loc / 32;
        const int ranks_per_kv = (cfg.n_kv_heads < tp) ? (tp / cfg.n_kv_heads) : 1;

        for (int l = 0; l < total_layers_to_load; ++l) {
            std::string pre = "blk." + std::to_string(l) + ".";
            bool is_rec = (l < static_cast<int>(cfg.layer_is_recurrent.size()))
                              ? cfg.layer_is_recurrent[l]
                              : ((l < n_trunk) && ((l + 1) % cfg.full_attn_interval != 0));
            bool is_ple_l = (l < static_cast<int>(cfg.layer_is_ple.size())) && cfg.layer_is_ple[l];

            for (int r = 0; r < tp; ++r) {
                auto& lw = ranks[r].layers[l];
                lw.is_recurrent = is_rec;
                lw.is_ple = is_ple_l;
                lw.hc_attn = load_hc_weights(r, pre + "hc_attn_norm.weight",
                                             pre + "hc_attn_down_inject.weight",
                                             pre + "hc_attn_down.weight",
                                             pre + "hc_attn_inject.weight",
                                             pre + "hc_attn_up.weight", true);
                lw.hc_ffn  = load_hc_weights(r, pre + "hc_ffn_norm.weight",
                                             pre + "hc_ffn_down_inject.weight",
                                             pre + "hc_ffn_down.weight",
                                             pre + "hc_ffn_inject.weight",
                                             pre + "hc_ffn_up.weight", true);
            }

            if (is_ple_l) {
                const TensorInfo& pk_ti = gguf.require(pre + "ple_key.weight");
                const TensorInfo& pv_ti = gguf.require(pre + "ple_value.weight");
                const TensorInfo& nk_ti = gguf.require(pre + "ple_norm_key.weight");
                const TensorInfo& nq_ti = gguf.require(pre + "ple_norm_query.weight");
                const TensorInfo& nc_ti = gguf.require(pre + "ple_norm_conv.weight");
                const TensorInfo& cv_ti = gguf.require(pre + "ple_conv1d.weight");
                for (int r = 0; r < tp; ++r) {
                    auto& lw = ranks[r].layers[l];
                    lw.ple_key        = devs[r].upload_weight(pk_ti, stage, release_if_last(pk_ti, r));
                    lw.ple_value      = devs[r].upload_weight(pv_ti, stage, release_if_last(pv_ti, r));
                    lw.ple_norm_key   = devs[r].upload_f32(nk_ti);
                    lw.ple_norm_query = devs[r].upload_f32(nq_ti);
                    lw.ple_norm_conv  = devs[r].upload_f32(nc_ti);
                    lw.ple_conv1d     = devs[r].upload_f32(cv_ti);
                    lw.ple_conv_state = devs[r].alloc_dev<float>(static_cast<size_t>(hc_dim) * 9);
                    if (mtp_draft > 0) {
                        lw.ple_conv_snaps = devs[r].alloc_dev<float>(static_cast<size_t>(mtp_draft) * hc_dim * 9);
                    }
                }
            }

            if (!is_rec) {
                const TensorInfo& wq_ti = gguf.require(pre + "attn_q.weight");
                const TensorInfo& wk_ti = gguf.require(pre + "attn_k.weight");
                const TensorInfo& wv_ti = gguf.require(pre + "attn_v.weight");
                const TensorInfo& wo_ti = gguf.require(pre + "attn_output.weight");
                const TensorInfo* qn_ti = gguf.find(pre + "attn_q_norm.weight");
                const TensorInfo* kn_ti = gguf.find(pre + "attn_k_norm.weight");

                const TensorInfo* iqp_ti = gguf.find(pre + "indexer.q_proj.weight");
                const TensorInfo* ikp_ti = gguf.find(pre + "indexer.k_proj.weight");
                const TensorInfo* iqn_ti = gguf.find(pre + "indexer.q_norm.weight");
                const TensorInfo* ikn_ti = gguf.find(pre + "indexer.k_norm.weight");
                const int n_idx_tensors = (iqp_ti != nullptr) + (ikp_ti != nullptr) +
                                          (iqn_ti != nullptr) + (ikn_ti != nullptr);
                const bool expects_qsa = (l < static_cast<int>(cfg.compress_ratios.size()) && cfg.compress_ratios[l] > 0);
                if ((n_idx_tensors > 0 && n_idx_tensors < 4) || (expects_qsa && n_idx_tensors != 4)) {
                    throw std::runtime_error("Incomplete QSA indexer tensor group on layer " + std::to_string(l));
                }
                bool layer_qsa = (n_idx_tensors == 4 && expects_qsa && qsa_can_trigger);

                for (int r = 0; r < tp; ++r) {
                    auto& lw = ranks[r].layers[l];
                    int kv_head_start = (cfg.n_kv_heads >= tp) ? (r * kv_local) : (r / ranks_per_kv);
                    int kv_row0 = kv_head_start * cfg.head_dim;

                    if (tp == 1) {
                        lw.wq = devs[r].upload_weight(wq_ti, stage, release_if_last(wq_ti, r));
                        lw.wk = devs[r].upload_weight(wk_ti, stage, release_if_last(wk_ti, r));
                        lw.wv = devs[r].upload_weight(wv_ti, stage, release_if_last(wv_ti, r));
                        lw.wo = devs[r].upload_weight(wo_ti, stage, release_if_last(wo_ti, r));
                    } else {
                        lw.wq = devs[r].upload_weight_row_slice(wq_ti, r * 2 * q_dim_loc, 2 * q_dim_loc, stage, release_if_last(wq_ti, r));
                        lw.wk = devs[r].upload_weight_row_slice(wk_ti, kv_row0, kv_dim_loc, stage, release_if_last(wk_ti, r));
                        lw.wv = devs[r].upload_weight_row_slice(wv_ti, kv_row0, kv_dim_loc, stage, release_if_last(wv_ti, r));
                        lw.wo = devs[r].upload_weight_col_slice(wo_ti, r * q_dim_loc, q_dim_loc, stage, release_if_last(wo_ti, r));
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

                    if (layer_qsa) {
                        lw.has_qsa = true;
                        lw.idx_q_proj = devs[r].upload_weight(*iqp_ti, stage, release_if_last(*iqp_ti, r));
                        lw.idx_k_proj = devs[r].upload_weight(*ikp_ti, stage, release_if_last(*ikp_ti, r));
                        lw.idx_q_norm = devs[r].upload_f32(*iqn_ti);
                        lw.idx_k_norm = devs[r].upload_f32(*ikn_ti);
                        lw.idx_k_raw_ring = devs[r].alloc_dev<float>(static_cast<size_t>(RAW_RING) * idx_dim);
                        lw.idx_k_pooled   = devs[r].alloc_dev<sycl::half>(static_cast<size_t>(max_blocks) * idx_dim);
                    }
                }
            } else {
                const TensorInfo* wqkvz_ti = gguf.find(pre + "attn_qkv_gate.weight");
                const TensorInfo* wqkv_ti  = wqkvz_ti ? nullptr : &gguf.require(pre + "attn_qkv.weight");
                const TensorInfo* wga_ti   = wqkvz_ti ? nullptr : &gguf.require(pre + "attn_gate.weight");
                const TensorInfo* wba_ti   = gguf.find(pre + "ssm_beta_alpha.weight");
                const TensorInfo* wb_ti    = wba_ti ? nullptr : &gguf.require(pre + "ssm_beta.weight");
                const TensorInfo* wa_ti    = wba_ti ? nullptr : &gguf.require(pre + "ssm_alpha.weight");
                const TensorInfo& wout_ti  = gguf.require(pre + "ssm_out.weight");
                const TensorInfo& conv_ti  = gguf.require(pre + "ssm_conv1d.weight");
                const TensorInfo& sa_ti    = gguf.require(pre + "ssm_a");
                const TensorInfo& dt_ti    = gguf.require(pre + "ssm_dt.bias");
                const TensorInfo& sn_ti    = gguf.require(pre + "ssm_norm.weight");

                const int full_conv_dim = 2 * qk_dim_full + H_v * S;
                const int v_per_k = gdn_shard_qk ? (H_v / H_k) : 1;

                for (int r = 0; r < tp; ++r) {
                    auto& lw = ranks[r].layers[l];
                    if (wqkvz_ti) {
                        lw.fused_qkv_z = true;
                        if (tp == 1) {
                            lw.wqkv_z = devs[r].upload_weight(*wqkvz_ti, stage, release_if_last(*wqkvz_ti, r));
                        } else {
                            size_t rb = ggml_row_bytes(wqkvz_ti->type, wqkvz_ti->ne[0]);
                            DevWeight w;
                            w.type = wqkvz_ti->type;
                            w.K = static_cast<int>(wqkvz_ti->ne[0]);
                            w.N = conv_dim_loc + v_dim_loc;
                            w.row_bytes = rb;
                            w.expert_bytes = rb * static_cast<size_t>(w.N);
                            w.nbytes = w.expert_bytes;
                            w.ptr = devs[r].alloc_dev<uint8_t>(w.nbytes);
                            const MappedFile* mf_r = release_if_last(*wqkvz_ti, r);
                            if (gdn_shard_qk) {
                                size_t q_b = rb * static_cast<size_t>(qk_dim);
                                // Q_loc and K_loc slices for rank r's Q/K heads
                                devs[r].upload_bytes_staged(w.ptr,       wqkvz_ti->host_ptr + static_cast<size_t>(r * qk_dim) * rb, q_b, stage, mf_r);
                                devs[r].upload_bytes_staged(w.ptr + q_b, wqkvz_ti->host_ptr + static_cast<size_t>(qk_dim_full + r * qk_dim) * rb, q_b, stage, mf_r);
                                // Grouped V_loc and Z_loc slices: g = 0..v_per_k-1, heads [g*H_k + r*hk_local .. +hk_local]
                                size_t seg_b = rb * static_cast<size_t>(hk_local * S);
                                for (int g = 0; g < v_per_k; ++g) {
                                    size_t v_row = static_cast<size_t>(2 * qk_dim_full + (g * H_k + r * hk_local) * S);
                                    size_t z_row = static_cast<size_t>(full_conv_dim   + (g * H_k + r * hk_local) * S);
                                    devs[r].upload_bytes_staged(w.ptr + 2 * q_b + static_cast<size_t>(g) * seg_b,
                                                                wqkvz_ti->host_ptr + v_row * rb, seg_b, stage, mf_r);
                                    devs[r].upload_bytes_staged(w.ptr + 2 * q_b + rb * static_cast<size_t>(v_dim_loc) + static_cast<size_t>(g) * seg_b,
                                                                wqkvz_ti->host_ptr + z_row * rb, seg_b, stage, mf_r);
                                }
                            } else {
                                size_t qk_b = rb * static_cast<size_t>(2 * qk_dim);
                                size_t v_b  = rb * static_cast<size_t>(v_dim_loc);
                                devs[r].upload_bytes_staged(w.ptr, wqkvz_ti->host_ptr, qk_b, stage, mf_r);
                                const uint8_t* v_src = wqkvz_ti->host_ptr + static_cast<size_t>(2 * qk_dim_full + r * v_dim_loc) * rb;
                                devs[r].upload_bytes_staged(w.ptr + qk_b, v_src, v_b, stage, mf_r);
                                const uint8_t* z_src = wqkvz_ti->host_ptr + static_cast<size_t>(full_conv_dim + r * v_dim_loc) * rb;
                                devs[r].upload_bytes_staged(w.ptr + qk_b + v_b, z_src, v_b, stage, mf_r);
                            }
                            lw.wqkv_z = w;
                        }
                    } else {
                        lw.fused_qkv_z = false;
                        if (tp == 1) {
                            lw.wqkv    = devs[r].upload_weight(*wqkv_ti, stage, release_if_last(*wqkv_ti, r));
                            lw.wgate_z = devs[r].upload_weight(*wga_ti,  stage, release_if_last(*wga_ti, r));
                        } else {
                            size_t rb = ggml_row_bytes(wqkv_ti->type, wqkv_ti->ne[0]);
                            DevWeight w;
                            w.type = wqkv_ti->type;
                            w.K = static_cast<int>(wqkv_ti->ne[0]);
                            w.N = conv_dim_loc;
                            w.row_bytes = rb;
                            w.expert_bytes = rb * static_cast<size_t>(conv_dim_loc);
                            w.nbytes = w.expert_bytes;
                            w.ptr = devs[r].alloc_dev<uint8_t>(w.nbytes);
                            const MappedFile* mf_r = release_if_last(*wqkv_ti, r);
                            if (gdn_shard_qk) {
                                size_t q_b = rb * static_cast<size_t>(qk_dim);
                                devs[r].upload_bytes_staged(w.ptr,       wqkv_ti->host_ptr + static_cast<size_t>(r * qk_dim) * rb, q_b, stage, mf_r);
                                devs[r].upload_bytes_staged(w.ptr + q_b, wqkv_ti->host_ptr + static_cast<size_t>(qk_dim_full + r * qk_dim) * rb, q_b, stage, mf_r);
                                size_t seg_b = rb * static_cast<size_t>(hk_local * S);
                                for (int g = 0; g < v_per_k; ++g) {
                                    size_t v_row = static_cast<size_t>(2 * qk_dim_full + (g * H_k + r * hk_local) * S);
                                    devs[r].upload_bytes_staged(w.ptr + 2 * q_b + static_cast<size_t>(g) * seg_b,
                                                                wqkv_ti->host_ptr + v_row * rb, seg_b, stage, mf_r);
                                }
                                lw.wqkv = w;

                                size_t zrb = ggml_row_bytes(wga_ti->type, wga_ti->ne[0]);
                                DevWeight wz;
                                wz.type = wga_ti->type;
                                wz.K = static_cast<int>(wga_ti->ne[0]);
                                wz.N = v_dim_loc;
                                wz.row_bytes = zrb;
                                wz.expert_bytes = zrb * static_cast<size_t>(v_dim_loc);
                                wz.nbytes = wz.expert_bytes;
                                wz.ptr = devs[r].alloc_dev<uint8_t>(wz.nbytes);
                                size_t zseg_b = zrb * static_cast<size_t>(hk_local * S);
                                const MappedFile* zmf_r = release_if_last(*wga_ti, r);
                                for (int g = 0; g < v_per_k; ++g) {
                                    size_t z_row = static_cast<size_t>((g * H_k + r * hk_local) * S);
                                    devs[r].upload_bytes_staged(wz.ptr + static_cast<size_t>(g) * zseg_b,
                                                                wga_ti->host_ptr + z_row * zrb, zseg_b, stage, zmf_r);
                                }
                                lw.wgate_z = wz;
                            } else {
                                size_t qk_b = rb * static_cast<size_t>(2 * qk_dim);
                                size_t v_b  = rb * static_cast<size_t>(v_dim_loc);
                                devs[r].upload_bytes_staged(w.ptr, wqkv_ti->host_ptr, qk_b, stage, mf_r);
                                devs[r].upload_bytes_staged(w.ptr + qk_b, wqkv_ti->host_ptr + static_cast<size_t>(2 * qk_dim_full + r * v_dim_loc) * rb, v_b, stage, mf_r);
                                lw.wqkv    = w;
                                lw.wgate_z = devs[r].upload_weight_row_slice(*wga_ti, r * v_dim_loc, v_dim_loc, stage, release_if_last(*wga_ti, r));
                            }
                        }
                    }

                    if (wba_ti) {
                        lw.fused_ba = true;
                        if (tp == 1) {
                            lw.w_ba = devs[r].upload_weight(*wba_ti, stage, release_if_last(*wba_ti, r));
                        } else {
                            size_t rb = ggml_row_bytes(wba_ti->type, wba_ti->ne[0]);
                            DevWeight w;
                            w.type = wba_ti->type;
                            w.K = static_cast<int>(wba_ti->ne[0]);
                            w.N = 2 * hv_local;
                            w.row_bytes = rb;
                            w.expert_bytes = rb * static_cast<size_t>(w.N);
                            w.nbytes = w.expert_bytes;
                            w.ptr = devs[r].alloc_dev<uint8_t>(w.nbytes);
                            const MappedFile* mf_r = release_if_last(*wba_ti, r);
                            if (gdn_shard_qk) {
                                size_t seg_b = rb * static_cast<size_t>(hk_local);
                                size_t b_b = rb * static_cast<size_t>(hv_local);
                                for (int g = 0; g < v_per_k; ++g) {
                                    size_t h0 = static_cast<size_t>(g * H_k + r * hk_local);
                                    devs[r].upload_bytes_staged(w.ptr + static_cast<size_t>(g) * seg_b,
                                                                wba_ti->host_ptr + h0 * rb, seg_b, stage, mf_r);
                                    devs[r].upload_bytes_staged(w.ptr + b_b + static_cast<size_t>(g) * seg_b,
                                                                wba_ti->host_ptr + (static_cast<size_t>(H_v) + h0) * rb, seg_b, stage, mf_r);
                                }
                            } else {
                                size_t b_b = rb * static_cast<size_t>(hv_local);
                                devs[r].upload_bytes_staged(w.ptr,       wba_ti->host_ptr + static_cast<size_t>(r * hv_local) * rb,       b_b, stage, mf_r);
                                devs[r].upload_bytes_staged(w.ptr + b_b, wba_ti->host_ptr + static_cast<size_t>(H_v + r * hv_local) * rb, b_b, stage, mf_r);
                            }
                            lw.w_ba = w;
                        }
                    } else {
                        lw.fused_ba = false;
                        if (tp == 1) {
                            lw.w_beta  = devs[r].upload_weight(*wb_ti, stage, release_if_last(*wb_ti, r));
                            lw.w_alpha = devs[r].upload_weight(*wa_ti, stage, release_if_last(*wa_ti, r));
                        } else if (gdn_shard_qk) {
                            auto upload_ba_grouped = [&](const TensorInfo& ti) -> DevWeight {
                                size_t rb = ggml_row_bytes(ti.type, ti.ne[0]);
                                DevWeight w;
                                w.type = ti.type;
                                w.K = static_cast<int>(ti.ne[0]);
                                w.N = hv_local;
                                w.row_bytes = rb;
                                w.expert_bytes = rb * static_cast<size_t>(hv_local);
                                w.nbytes = w.expert_bytes;
                                w.ptr = devs[r].alloc_dev<uint8_t>(w.nbytes);
                                size_t seg_b = rb * static_cast<size_t>(hk_local);
                                const MappedFile* mf_r = release_if_last(ti, r);
                                for (int g = 0; g < v_per_k; ++g) {
                                    size_t h0 = static_cast<size_t>(g * H_k + r * hk_local);
                                    devs[r].upload_bytes_staged(w.ptr + static_cast<size_t>(g) * seg_b,
                                                                ti.host_ptr + h0 * rb, seg_b, stage, mf_r);
                                }
                                return w;
                            };
                            lw.w_beta  = upload_ba_grouped(*wb_ti);
                            lw.w_alpha = upload_ba_grouped(*wa_ti);
                        } else {
                            lw.w_beta  = devs[r].upload_weight_row_slice(*wb_ti, r * hv_local, hv_local, stage, release_if_last(*wb_ti, r));
                            lw.w_alpha = devs[r].upload_weight_row_slice(*wa_ti, r * hv_local, hv_local, stage, release_if_last(*wa_ti, r));
                        }
                    }

                    if (tp == 1) {
                        lw.ssm_out     = devs[r].upload_weight(wout_ti, stage, release_if_last(wout_ti, r));
                        lw.ssm_conv1d  = devs[r].upload_f32(conv_ti);
                        lw.ssm_a       = devs[r].upload_f32(sa_ti);
                        lw.ssm_dt_bias = devs[r].upload_f32(dt_ti);
                    } else {
                        auto read_f32_slice = [](const TensorInfo& ti, size_t off_elems, size_t count, float* dst) {
                            if (ti.type == GGML_F32) {
                                std::memcpy(dst, ti.host_ptr + off_elems * sizeof(float), count * sizeof(float));
                            } else if (ti.type == GGML_F16) {
                                for (size_t i = 0; i < count; ++i)
                                    dst[i] = f16_bits_to_f32(rd_u16(ti.host_ptr + 2 * (off_elems + i)));
                            } else if (ti.type == GGML_BF16) {
                                for (size_t i = 0; i < count; ++i)
                                    dst[i] = bf16_bits_to_f32(rd_u16(ti.host_ptr + 2 * (off_elems + i)));
                            } else {
                                throw std::runtime_error("Expected F32/F16/BF16 tensor: " + ti.name);
                            }
                        };
                        std::vector<float> conv_buf(static_cast<size_t>(conv_dim_loc) * 4);
                        if (gdn_shard_qk) {
                            std::vector<std::pair<int, int>> out_ranges;
                            out_ranges.reserve(static_cast<size_t>(v_per_k));
                            for (int g = 0; g < v_per_k; ++g) {
                                out_ranges.emplace_back((g * H_k + r * hk_local) * S, hk_local * S);
                            }
                            lw.ssm_out = devs[r].upload_weight_col_slices(wout_ti, out_ranges, stage, release_if_last(wout_ti, r));

                            // ssm_conv1d: Q_loc, K_loc, then grouped V_loc
                            read_f32_slice(conv_ti, static_cast<size_t>(r * qk_dim) * 4,
                                           static_cast<size_t>(qk_dim) * 4, conv_buf.data());
                            read_f32_slice(conv_ti, static_cast<size_t>(qk_dim_full + r * qk_dim) * 4,
                                           static_cast<size_t>(qk_dim) * 4, conv_buf.data() + static_cast<size_t>(qk_dim) * 4);
                            for (int g = 0; g < v_per_k; ++g) {
                                size_t v_off = static_cast<size_t>(2 * qk_dim_full + (g * H_k + r * hk_local) * S);
                                read_f32_slice(conv_ti, v_off * 4, static_cast<size_t>(hk_local * S) * 4,
                                               conv_buf.data() + static_cast<size_t>(2 * qk_dim + g * hk_local * S) * 4);
                            }
                            lw.ssm_conv1d = devs[r].alloc_dev<float>(conv_buf.size());
                            devs[r].q.memcpy(lw.ssm_conv1d, conv_buf.data(), conv_buf.size() * sizeof(float)).wait();

                            std::vector<float> sa_buf(static_cast<size_t>(hv_local));
                            std::vector<float> dt_buf(static_cast<size_t>(hv_local));
                            for (int g = 0; g < v_per_k; ++g) {
                                size_t h0 = static_cast<size_t>(g * H_k + r * hk_local);
                                read_f32_slice(sa_ti, h0, static_cast<size_t>(hk_local), sa_buf.data() + static_cast<size_t>(g * hk_local));
                                read_f32_slice(dt_ti, h0, static_cast<size_t>(hk_local), dt_buf.data() + static_cast<size_t>(g * hk_local));
                            }
                            lw.ssm_a = devs[r].alloc_dev<float>(sa_buf.size());
                            lw.ssm_dt_bias = devs[r].alloc_dev<float>(dt_buf.size());
                            devs[r].q.memcpy(lw.ssm_a, sa_buf.data(), sa_buf.size() * sizeof(float)).wait();
                            devs[r].q.memcpy(lw.ssm_dt_bias, dt_buf.data(), dt_buf.size() * sizeof(float)).wait();
                        } else {
                            lw.ssm_out = devs[r].upload_weight_col_slice(wout_ti, r * v_dim_loc, v_dim_loc, stage, release_if_last(wout_ti, r));
                            read_f32_slice(conv_ti, 0, static_cast<size_t>(2 * qk_dim) * 4, conv_buf.data());
                            read_f32_slice(conv_ti, static_cast<size_t>(2 * qk_dim_full + r * v_dim_loc) * 4,
                                           static_cast<size_t>(v_dim_loc) * 4,
                                           conv_buf.data() + static_cast<size_t>(2 * qk_dim) * 4);
                            lw.ssm_conv1d = devs[r].alloc_dev<float>(conv_buf.size());
                            devs[r].q.memcpy(lw.ssm_conv1d, conv_buf.data(), conv_buf.size() * sizeof(float)).wait();
                            lw.ssm_a       = devs[r].upload_f32(sa_ti, r * hv_local, hv_local);
                            lw.ssm_dt_bias = devs[r].upload_f32(dt_ti, r * hv_local, hv_local);
                        }
                    }
                    lw.ssm_norm   = devs[r].upload_f32(sn_ti);
                }
            }

            // FFN: Routed MoE + Gated Shared Expert (or Dense fallback)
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
                const int n_shexp_tensors = (gs_ti != nullptr) + (us_ti != nullptr) + (ds_ti != nullptr);
                if (n_shexp_tensors > 0 && n_shexp_tensors < 3) {
                    throw std::runtime_error("Incomplete shared-expert tensor group on layer " + std::to_string(l));
                }
                const int sff_full = gs_ti ? static_cast<int>(gs_ti->ne[1]) : 0;
                if (sff_full > 0 && shexp_ff == 0) shexp_ff = sff_full;
                const bool can_shard_shexp = (gs_ti && us_ti && ds_ti && tp > 1 &&
                                              (sff_full % tp == 0) &&
                                              ((sff_full / tp) % static_cast<int>(ggml_block_elems(ds_ti->type)) == 0));

                for (int r = 0; r < tp; ++r) {
                    auto& lw = ranks[r].layers[l];
                    lw.is_moe = true;
                    lw.w_router = devs[r].upload_weight(*router_ti, stage, release_if_last(*router_ti, r));
                    if (gu_ti) {
                        lw.fused_moe_gu = true;
                        lw.w_gate_exps = (tp == 1)
                            ? devs[r].upload_weight(*gu_ti, stage, release_if_last(*gu_ti, r))
                            : devs[r].upload_weight_expert_slice(*gu_ti, r * exp_local, exp_local, stage, release_if_last(*gu_ti, r));
                    } else {
                        lw.fused_moe_gu = false;
                        lw.w_gate_exps = (tp == 1)
                            ? devs[r].upload_weight(*ge_ti, stage, release_if_last(*ge_ti, r))
                            : devs[r].upload_weight_expert_slice(*ge_ti, r * exp_local, exp_local, stage, release_if_last(*ge_ti, r));
                        lw.w_up_exps = (tp == 1)
                            ? devs[r].upload_weight(*ue_ti, stage, release_if_last(*ue_ti, r))
                            : devs[r].upload_weight_expert_slice(*ue_ti, r * exp_local, exp_local, stage, release_if_last(*ue_ti, r));
                    }
                    lw.w_down_exps = (tp == 1)
                        ? devs[r].upload_weight(de_ti, stage, release_if_last(de_ti, r))
                        : devs[r].upload_weight_expert_slice(de_ti, r * exp_local, exp_local, stage, release_if_last(de_ti, r));

                    if (gs_ti && us_ti && ds_ti) {
                        if (can_shard_shexp) {
                            const int sff_loc = sff_full / tp;
                            lw.has_shexp = true;
                            lw.w_gate_shexp = devs[r].upload_weight_row_slice(*gs_ti, r * sff_loc, sff_loc, stage, release_if_last(*gs_ti, r));
                            lw.w_up_shexp   = devs[r].upload_weight_row_slice(*us_ti, r * sff_loc, sff_loc, stage, release_if_last(*us_ti, r));
                            lw.w_down_shexp = devs[r].upload_weight_col_slice(*ds_ti, r * sff_loc, sff_loc, stage, release_if_last(*ds_ti, r));
                            if (gis_ti) lw.w_gate_inp_shexp = devs[r].upload_f32(*gis_ti);
                        } else if (r == 0) {
                            lw.has_shexp = true;
                            lw.w_gate_shexp = devs[0].upload_weight(*gs_ti, stage, gs_ti->file_ptr);
                            lw.w_up_shexp   = devs[0].upload_weight(*us_ti, stage, us_ti->file_ptr);
                            lw.w_down_shexp = devs[0].upload_weight(*ds_ti, stage, ds_ti->file_ptr);
                            if (gis_ti) lw.w_gate_inp_shexp = devs[0].upload_f32(*gis_ti);
                        }
                    }
                    devs[r].q.wait();
                }
            } else {
                const TensorInfo& wg_ti = gguf.require(pre + "ffn_gate.weight");
                const TensorInfo& wu_ti = gguf.require(pre + "ffn_up.weight");
                const TensorInfo& wd_ti = gguf.require(pre + "ffn_down.weight");
                for (int r = 0; r < tp; ++r) {
                    auto& lw = ranks[r].layers[l];
                    if (tp == 1) {
                        lw.wgate = devs[r].upload_weight(wg_ti, stage, release_if_last(wg_ti, r));
                        lw.wup   = devs[r].upload_weight(wu_ti, stage, release_if_last(wu_ti, r));
                        lw.wdown = devs[r].upload_weight(wd_ti, stage, release_if_last(wd_ti, r));
                    } else {
                        lw.wgate = devs[r].upload_weight_row_slice(wg_ti, r * ff_local, ff_local, stage, release_if_last(wg_ti, r));
                        lw.wup   = devs[r].upload_weight_row_slice(wu_ti, r * ff_local, ff_local, stage, release_if_last(wu_ti, r));
                        lw.wdown = devs[r].upload_weight_col_slice(wd_ti, r * ff_local, ff_local, stage, release_if_last(wd_ti, r));
                    }
                    devs[r].q.wait();
                }
            }

            // MTP extra weights on blk.40
            if (l >= n_trunk) {
                const TensorInfo& eh_ti = gguf.require(pre + "nextn.eh_proj.weight");
                const TensorInfo& en_ti = gguf.require(pre + "nextn.enorm.weight");
                const TensorInfo& hn_ti = gguf.require(pre + "nextn.hnorm.weight");
                for (int r = 0; r < tp; ++r) {
                    auto& lw = ranks[r].layers[l];
                    lw.mtp_eh_proj = devs[r].upload_weight(eh_ti, stage, release_if_last(eh_ti, r));
                    lw.mtp_enorm   = devs[r].upload_f32(en_ti);
                    lw.mtp_hnorm   = devs[r].upload_f32(hn_ti);
                    lw.mtp_hc_head = load_hc_weights(r,
                                                     pre + "nextn.hc_head_norm.weight", "",
                                                     pre + "nextn.hc_head_down.weight", "",
                                                     pre + "nextn.hc_head_up.weight", false);
                }
            }
        }

        // Allocate contiguous GDN recurrent state & MTP snapshot slabs per rank (turns 60 rollback memcpys into 2!)
        n_rec_layers = 0;
        for (int l = 0; l < total_layers_to_load; ++l) {
            if (ranks[0].layers[l].is_recurrent) ++n_rec_layers;
        }
        const size_t conv_layer_elems = static_cast<size_t>(conv_dim_loc) * 3;
        const size_t ssm_layer_elems  = static_cast<size_t>(hv_local) * S * S;
        conv_snap_stride = static_cast<size_t>(n_rec_layers) * conv_layer_elems;
        ssm_snap_stride  = static_cast<size_t>(n_rec_layers) * ssm_layer_elems;

        // Allocate activation scratch buffers per rank
        const int scratch_ff = std::max(ff_local, shexp_ff);
        for (int r = 0; r < tp; ++r) {
            auto& rk = ranks[r];
            if (n_rec_layers > 0) {
                rk.d_conv_state_slab = devs[r].alloc_dev<float>(conv_snap_stride);
                rk.d_ssm_state_slab  = devs[r].alloc_dev<float>(ssm_snap_stride);
                if (mtp_draft > 0) {
                    rk.d_conv_snaps_slab = devs[r].alloc_dev<float>(static_cast<size_t>(mtp_draft) * conv_snap_stride);
                    rk.d_ssm_snaps_slab  = devs[r].alloc_dev<float>(static_cast<size_t>(mtp_draft) * ssm_snap_stride);
                }
                int rec_idx = 0;
                for (int l = 0; l < total_layers_to_load; ++l) {
                    auto& lw = rk.layers[l];
                    if (!lw.is_recurrent) continue;
                    lw.conv_state = rk.d_conv_state_slab + static_cast<size_t>(rec_idx) * conv_layer_elems;
                    lw.ssm_state  = rk.d_ssm_state_slab  + static_cast<size_t>(rec_idx) * ssm_layer_elems;
                    if (mtp_draft > 0) {
                        lw.conv_snaps = rk.d_conv_snaps_slab + static_cast<size_t>(rec_idx) * conv_layer_elems;
                        lw.ssm_snaps  = rk.d_ssm_snaps_slab  + static_cast<size_t>(rec_idx) * ssm_layer_elems;
                    }
                    ++rec_idx;
                }
            }
            rk.d_tokens          = devs[r].alloc_dev<int32_t>(MAX_PREFILL_CHUNK);
            rk.d_argmax_ids      = devs[r].alloc_dev<int32_t>(MAX_LOGIT_BATCH);
            rk.d_argmax_vals     = devs[r].alloc_dev<float>(MAX_LOGIT_BATCH);
            rk.d_argmax_tmp_ids  = devs[r].alloc_dev<int32_t>(static_cast<size_t>(MAX_LOGIT_BATCH) * B70_ARGMAX_PARTS);
            rk.d_argmax_tmp_vals = devs[r].alloc_dev<float>(static_cast<size_t>(MAX_LOGIT_BATCH) * B70_ARGMAX_PARTS);
            rk.d_emb        = devs[r].alloc_dev<float>(static_cast<size_t>(MAX_PREFILL_CHUNK) * cfg.n_embd);
            rk.d_res_hc     = devs[r].alloc_dev<float>(static_cast<size_t>(MAX_PREFILL_CHUNK) * hc_dim);
            rk.d_hc_xn      = devs[r].alloc_dev<float>(static_cast<size_t>(MAX_PREFILL_CHUNK) * hc_dim);
            rk.d_hc_lo_inj  = devs[r].alloc_dev<float>(static_cast<size_t>(MAX_PREFILL_CHUNK) * (hc_lr + hc));
            rk.d_hc_lo      = devs[r].alloc_dev<float>(static_cast<size_t>(MAX_PREFILL_CHUNK) * hc_lr);
            rk.d_hc_inject  = devs[r].alloc_dev<float>(static_cast<size_t>(MAX_PREFILL_CHUNK) * hc);
            rk.d_hc_gate    = devs[r].alloc_dev<float>(static_cast<size_t>(MAX_PREFILL_CHUNK) * hc_dim);
            rk.d_cur        = devs[r].alloc_dev<float>(static_cast<size_t>(MAX_PREFILL_CHUNK) * cfg.n_embd);
            rk.d_partial    = devs[r].alloc_dev<float>(static_cast<size_t>(MAX_PREFILL_CHUNK) * cfg.n_embd);

            if (has_ple) {
                rk.d_ple_emb   = devs[r].alloc_dev<float>(static_cast<size_t>(MAX_PREFILL_CHUNK) * ple_emb_dim);
                rk.d_ple_key   = devs[r].alloc_dev<float>(static_cast<size_t>(MAX_PREFILL_CHUNK) * hc_dim);
                rk.d_ple_val   = devs[r].alloc_dev<float>(static_cast<size_t>(MAX_PREFILL_CHUNK) * cfg.n_embd);
                rk.d_ple_gated = devs[r].alloc_dev<float>(static_cast<size_t>(MAX_PREFILL_CHUNK) * hc_dim);
                rk.d_ple_norm  = devs[r].alloc_dev<float>(static_cast<size_t>(MAX_PREFILL_CHUNK) * hc_dim);
            }

            rk.d_qfull     = devs[r].alloc_dev<float>(static_cast<size_t>(MAX_PREFILL_CHUNK) * 2 * q_dim_loc);
            rk.d_q         = devs[r].alloc_dev<float>(static_cast<size_t>(MAX_PREFILL_CHUNK) * q_dim_loc);
            rk.d_qgate     = devs[r].alloc_dev<float>(static_cast<size_t>(MAX_PREFILL_CHUNK) * q_dim_loc);
            rk.d_k         = devs[r].alloc_dev<float>(static_cast<size_t>(MAX_PREFILL_CHUNK) * kv_dim_loc);
            rk.d_v         = devs[r].alloc_dev<float>(static_cast<size_t>(MAX_PREFILL_CHUNK) * kv_dim_loc);
            rk.d_attn      = devs[r].alloc_dev<float>(static_cast<size_t>(MAX_PREFILL_CHUNK) * q_dim_loc);
            if (qsa_can_trigger) {
                rk.d_idx_q      = devs[r].alloc_dev<float>(static_cast<size_t>(MAX_PREFILL_CHUNK) * idx_n_head * idx_dim);
                rk.d_idx_k_raw  = devs[r].alloc_dev<float>(static_cast<size_t>(MAX_PREFILL_CHUNK) * idx_dim);
                rk.d_idx_scores = devs[r].alloc_dev<float>(static_cast<size_t>(MAX_PREFILL_CHUNK) * max_blocks);
                rk.d_top_blocks = devs[r].alloc_dev<int32_t>(static_cast<size_t>(MAX_PREFILL_CHUNK) * n_top_pool);
            }

            rk.d_qkvz     = devs[r].alloc_dev<float>(static_cast<size_t>(MAX_PREFILL_CHUNK) * (conv_dim_loc + v_dim_loc));
            rk.d_ba_raw   = devs[r].alloc_dev<float>(static_cast<size_t>(MAX_PREFILL_CHUNK) * (2 * hv_local));
            rk.d_beta     = devs[r].alloc_dev<float>(static_cast<size_t>(MAX_PREFILL_CHUNK) * hv_local);
            rk.d_g        = devs[r].alloc_dev<float>(static_cast<size_t>(MAX_PREFILL_CHUNK) * hv_local);
            rk.d_gdn_q    = devs[r].alloc_dev<float>(static_cast<size_t>(MAX_PREFILL_CHUNK) * qk_dim);
            rk.d_gdn_k    = devs[r].alloc_dev<float>(static_cast<size_t>(MAX_PREFILL_CHUNK) * qk_dim);
            rk.d_gdn_v    = devs[r].alloc_dev<float>(static_cast<size_t>(MAX_PREFILL_CHUNK) * v_dim_loc);
            rk.d_gdn_out  = devs[r].alloc_dev<float>(static_cast<size_t>(MAX_PREFILL_CHUNK) * v_dim_loc);
            rk.d_gdn_norm = devs[r].alloc_dev<float>(static_cast<size_t>(MAX_PREFILL_CHUNK) * v_dim_loc);

            rk.d_gate = devs[r].alloc_dev<float>(static_cast<size_t>(MAX_PREFILL_CHUNK) * scratch_ff);
            rk.d_up   = devs[r].alloc_dev<float>(static_cast<size_t>(MAX_PREFILL_CHUNK) * scratch_ff);
            rk.d_act  = devs[r].alloc_dev<float>(static_cast<size_t>(MAX_PREFILL_CHUNK) * scratch_ff);
            if (has_moe) {
                rk.d_router_logits = devs[r].alloc_dev<float>(static_cast<size_t>(MAX_PREFILL_CHUNK) * cfg.expert_count);
                rk.d_exp_ids       = devs[r].alloc_dev<int32_t>(static_cast<size_t>(MAX_PREFILL_CHUNK) * cfg.expert_used_count);
                rk.d_exp_wts       = devs[r].alloc_dev<float>(static_cast<size_t>(MAX_PREFILL_CHUNK) * cfg.expert_used_count);
                rk.d_moe_act       = devs[r].alloc_dev<float>(static_cast<size_t>(MAX_PREFILL_CHUNK) * cfg.expert_used_count * cfg.expert_ff_len);
                rk.d_shexp_out     = devs[r].alloc_dev<float>(static_cast<size_t>(MAX_PREFILL_CHUNK) * cfg.n_embd);
            }

            rk.d_logits = devs[r].alloc_dev<float>(static_cast<size_t>(MAX_LOGIT_BATCH) * rk.v_count);
            if (mtp_draft > 0) {
                rk.d_last_h     = devs[r].alloc_dev<float>(hc_dim);
                rk.d_mtp_h_in   = devs[r].alloc_dev<float>(static_cast<size_t>(MAX_PREFILL_CHUNK) * hc_dim);
                rk.d_mtp_eh_cat = devs[r].alloc_dev<float>(static_cast<size_t>(MAX_PREFILL_CHUNK) * hc * (2 * cfg.n_embd));
                rk.d_mtp_res_hc = devs[r].alloc_dev<float>(static_cast<size_t>(MAX_PREFILL_CHUNK) * hc_dim);
            }
        }
        reset();
    }

    ~Qwen4Graph() override {
        for (auto& d : devs) {
            try { d.q.wait(); } catch (...) {}
        }
        if (prof_on) {
            prof_prefill.report(stderr);
            prof_decode.report(stderr);
        }
    }

    void reset() override {
        cur_pos = 0;
        mtp_pos = 0;
        token_history.clear();
        if (prof_on) {
            prof_prefill.reset_all();
            prof_decode.reset_all();
        }
        for (int r = 0; r < tp; ++r) {
            if (n_rec_layers > 0) {
                devs[r].q.memset(ranks[r].d_conv_state_slab, 0, conv_snap_stride * sizeof(float));
                devs[r].q.memset(ranks[r].d_ssm_state_slab,  0, ssm_snap_stride  * sizeof(float));
            }
            for (auto& lw : ranks[r].layers) {
                if (lw.is_ple && lw.ple_conv_state) {
                    devs[r].q.memset(lw.ple_conv_state, 0, static_cast<size_t>(hc_dim) * 9 * sizeof(float));
                }
            }
            if (mtp_draft > 0 && ranks[r].d_last_h) {
                // Position-0 MTP starts with zero pending hidden state (matches llama.cpp speculative.cpp:2036)
                devs[r].q.memset(ranks[r].d_last_h, 0, static_cast<size_t>(hc_dim) * sizeof(float));
            }
            devs[r].q.wait();
        }
        std::fill(ple_ev_valid.begin(), ple_ev_valid.end(), 0);
        std::fill(tok_ev_valid.begin(), tok_ev_valid.end(), 0);
        std::fill(mtp_tok_ev_valid.begin(), mtp_tok_ev_valid.end(), 0);
    }

    int current_pos() const override { return cur_pos; }
    size_t total_vram_bytes() const override {
        size_t s = 0; for (const auto& d : devs) s += d.total_vram_bytes; return s;
    }

    bool supports_mtp() const override { return mtp_draft > 0; }
    int mtp_draft_count() const override { return mtp_draft; }

private:
    inline ProfAccum* prof_for_rank(int r) const {
        return (active_prof && r == 0) ? active_prof : nullptr;
    }

    template <class PreWaitFn>
    inline void prof_allreduce_rank_overlap(int r, const char* lbl, float* partial_ptr, size_t x_elems,
                                            PreWaitFn&& while_d2h_inflight) {
        if (tp <= 1) {
            while_d2h_inflight();
            return;
        }
        ProfAccum* pr = prof_for_rank(r);
        if (!pr) {
            allreduce.sum_overwrite_rank_overlap(r, devs[r].q, partial_ptr, x_elems,
                                                 std::forward<PreWaitFn>(while_d2h_inflight));
            return;
        }
        sycl::event ev_d2h0, ev_h2d0;
        double t0 = now_s();
        allreduce.sum_overwrite_rank_overlap(r, devs[r].q, partial_ptr, x_elems,
                                             std::forward<PreWaitFn>(while_d2h_inflight),
                                             &ev_d2h0, &ev_h2d0);
        pr->add_host(lbl, (now_s() - t0) * 1e3);
        pr->add_sync_pair(lbl, std::move(ev_d2h0), std::move(ev_h2d0),
                          static_cast<double>(x_elems) * sizeof(float) * 2.0,
                          /*count_in_busy=*/false);
    }

    inline void prof_allreduce_rank(int r, const char* lbl, float* partial_ptr, size_t x_elems) {
        if (tp <= 1) return;
        prof_allreduce_rank_overlap(r, lbl, partial_ptr, x_elems, []() noexcept {});
    }

    void run_hc_mix_rank(int r, const float* x_hc, const HCWeights& hw, int M, bool want_inject,
                         const char* prof_override = nullptr) {
        auto& q = devs[r].q;
        auto& rk = ranks[r];
        ProfAccum* pr = prof_for_rank(r);
        const char* l_norm = prof_override ? prof_override : "hc_norm";
        const char* l_di   = prof_override ? prof_override : "hc_down_inject";
        const char* l_silu = prof_override ? prof_override : "hc_silu_scale";
        const char* l_up   = prof_override ? prof_override : "hc_up";
        const char* l_mean = prof_override ? prof_override : "hc_pre_mean";

        {
            ScopedProfSink _(pr, l_norm, static_cast<double>(M) * hc_dim * 8.0 + static_cast<double>(hc_dim) * 4.0);
            launch_hc_grouped_rmsnorm(q, x_hc, hw.norm, rk.d_hc_xn, M, hc, cfg.n_embd, cfg.rms_eps);
        }
        if (want_inject && hw.fused_down_inject) {
            const bool can_fuse_di = (M <= 4) &&
                ((hw.down_inject.type == GGML_Q8_0 && (hc_dim % 32 == 0)) ||
                 (hw.down_inject.type == GGML_Q5_K && (hc_dim % 256 == 0)));
            if (can_fuse_di) {
                ScopedProfSink _(pr, l_di, static_cast<double>(hw.down_inject.nbytes));
                launch_hc_down_inject_silu(q, hw.down_inject.type, hw.down_inject.ptr, rk.d_hc_xn,
                                           rk.d_hc_lo, rk.d_hc_inject, hc_lr, hc, hc_dim, M);
            } else {
                {
                    ScopedProfSink _(pr, l_di, static_cast<double>(hw.down_inject.nbytes));
                    launch_gemm(q, hw.down_inject.type, hw.down_inject.ptr, rk.d_hc_xn, rk.d_hc_lo_inj, hc_lr + hc, hc_dim, M);
                }
                {
                    ScopedProfSink _(pr, l_silu, static_cast<double>(M) * (hc_lr + hc) * 8.0);
                    launch_hc_silu_scale_split(q, rk.d_hc_lo_inj, rk.d_hc_lo, rk.d_hc_inject, M, hc_lr, hc);
                }
            }
        } else {
            const bool can_fuse_d = (M <= 4) &&
                ((hw.down.type == GGML_Q8_0 && (hc_dim % 32 == 0)) ||
                 (hw.down.type == GGML_Q5_K && (hc_dim % 256 == 0)));
            if (can_fuse_d) {
                ScopedProfSink _(pr, l_di, static_cast<double>(hw.down.nbytes));
                launch_hc_down_inject_silu(q, hw.down.type, hw.down.ptr, rk.d_hc_xn,
                                           rk.d_hc_lo, nullptr, hc_lr, hc, hc_dim, M);
            } else {
                {
                    ScopedProfSink _(pr, l_di, static_cast<double>(hw.down.nbytes));
                    launch_gemm(q, hw.down.type, hw.down.ptr, rk.d_hc_xn, rk.d_hc_lo, hc_lr, hc_dim, M);
                }
                {
                    ScopedProfSink _(pr, l_silu, static_cast<double>(M) * hc_lr * 8.0);
                    launch_hc_silu_scale_split(q, rk.d_hc_lo, rk.d_hc_lo, nullptr, M, hc_lr, hc);
                }
            }
            if (want_inject) {
                {
                    ScopedProfSink _(pr, l_di, static_cast<double>(hw.inject.nbytes));
                    launch_gemm(q, hw.inject.type, hw.inject.ptr, rk.d_hc_xn, rk.d_hc_inject, hc, hc_dim, M);
                }
                const float inv_hc = 1.0f / static_cast<float>(hc);
                const size_t cnt = static_cast<size_t>(M) * hc;
                const int wg = 128;
                const size_t glob = ((cnt + wg - 1) / wg) * wg;
                float* inj = rk.d_hc_inject;
                ScopedProfSink _(pr, l_silu, static_cast<double>(cnt) * 8.0);
                prof_emit(q.parallel_for(sycl::nd_range<1>(glob, wg), [=](sycl::nd_item<1> it) {
                    size_t i = it.get_global_id(0);
                    if (i < cnt) inj[i] *= inv_hc;
                }));
            }
        }
        const bool can_fuse_up = (M <= 4) && (hc == 4) &&
            ((hw.up.type == GGML_Q8_0 && (hc_lr % 32 == 0)) ||
             (hw.up.type == GGML_Q5_K && (hc_lr % 256 == 0)));
        if (can_fuse_up) {
            ScopedProfSink _(pr, l_up, static_cast<double>(hw.up.nbytes));
            launch_hc_up_pre_mean(q, hw.up.type, hw.up.ptr, rk.d_hc_lo, rk.d_hc_xn, rk.d_cur, cfg.n_embd, hc_lr, M);
        } else {
            {
                ScopedProfSink _(pr, l_up, static_cast<double>(hw.up.nbytes));
                launch_gemm(q, hw.up.type, hw.up.ptr, rk.d_hc_lo, rk.d_hc_gate, hc_dim, hc_lr, M);
            }
            {
                ScopedProfSink _(pr, l_mean, static_cast<double>(M) * (2.0 * hc_dim + cfg.n_embd) * 4.0);
                launch_hc_pre_gated_mean(q, rk.d_hc_xn, rk.d_hc_gate, rk.d_cur, M, hc, cfg.n_embd);
            }
        }
    }

    void run_qsa_block_rank(int r, const LayerShard& lw, int M, int pos0,
                            const char* prof_override = nullptr) {
        auto& q = devs[r].q;
        auto& rk = ranks[r];
        ProfAccum* pr = prof_for_rank(r);
        const int q_dim_loc = h_local * cfg.head_dim;
        const int kv_dim_loc = kv_local * cfg.head_dim;
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(cfg.head_dim));
        const char* l_idx  = prof_override ? prof_override : "qsa_indexer";
        const char* l_qkv  = prof_override ? prof_override : "qsa_qkv";
        const char* l_rope = prof_override ? prof_override : "qsa_rope_kv";
        const char* l_attn = prof_override ? prof_override : "qsa_attn";
        const char* l_out  = prof_override ? prof_override : "qsa_gate_out";

        bool do_sparse = false;
        if (lw.has_qsa && qsa_can_trigger) {
            {
                ScopedProfSink _(pr, l_idx, static_cast<double>(lw.idx_k_proj.nbytes));
                launch_gemm(q, lw.idx_k_proj.type, lw.idx_k_proj.ptr, rk.d_cur, rk.d_idx_k_raw, idx_dim, cfg.n_embd, M);
            }
            {
                ScopedProfSink _(pr, l_idx, static_cast<double>(M) * idx_dim * 8.0);
                launch_qsa_store_k_raw(q, rk.d_idx_k_raw, lw.idx_k_raw_ring, M, pos0, RAW_RING, idx_dim);
            }
            QsaKpoolPlan pl = qsa_kpool_plan_chunk(pos0, M, kpool, top_k);
            int n_new = pl.b_last_excl - pl.b_first;
            if (n_new > 0) {
                ScopedProfSink _(pr, l_idx, static_cast<double>(n_new) * (kpool * idx_dim * 4.0 + idx_dim * 2.0));
                launch_qsa_pool_blocks_128(q, lw.idx_k_raw_ring, RAW_RING, lw.idx_k_norm, lw.idx_k_pooled,
                                           pl.b_first, n_new, kpool, cfg.rms_eps, cfg.rope_theta);
            }
            if (pl.needs_sparse && rk.d_idx_scores && rk.d_top_blocks) {
                do_sparse = true;
                {
                    ScopedProfSink _(pr, l_idx, static_cast<double>(lw.idx_q_proj.nbytes));
                    launch_gemm(q, lw.idx_q_proj.type, lw.idx_q_proj.ptr, rk.d_cur, rk.d_idx_q, idx_n_head * idx_dim, cfg.n_embd, M);
                }
                {
                    ScopedProfSink _(pr, l_idx, static_cast<double>(M) * idx_n_head * idx_dim * 8.0);
                    launch_head_rmsnorm(q, rk.d_idx_q, lw.idx_q_norm, M, idx_n_head, idx_dim, cfg.rms_eps);
                }
                {
                    ScopedProfSink _(pr, l_idx, static_cast<double>(M) * idx_n_head * idx_dim * 8.0);
                    launch_rope(q, rk.d_idx_q, M, idx_n_head, idx_dim, cfg.rope_dim, pos0, cfg.rope_theta, true, nullptr);
                }
                int n_pool_stride = pl.nv_blocks;
                {
                    ScopedProfSink _(pr, l_idx, static_cast<double>(M) * pl.nv_blocks * idx_dim * 2.0);
                    launch_qsa_score_128(q, rk.d_idx_q, lw.idx_k_pooled, rk.d_idx_scores,
                                         M, pos0, kpool, n_top_pool, n_pool_stride, idx_n_head);
                }
                {
                    ScopedProfSink _(pr, l_idx, static_cast<double>(M) * pl.nv_blocks * 4.0);
                    launch_qsa_topk_blocks(q, rk.d_idx_scores, rk.d_top_blocks,
                                           M, pos0, kpool, n_top_pool, n_pool_stride);
                }
            }
        }

        {
            ScopedProfSink _(pr, l_qkv, static_cast<double>(lw.wq.nbytes));
            launch_gemm(q, lw.wq.type, lw.wq.ptr, rk.d_cur, rk.d_qfull, 2 * q_dim_loc, cfg.n_embd, M);
        }
        {
            ScopedProfSink _(pr, l_qkv, static_cast<double>(M) * 4.0 * q_dim_loc * 4.0);
            launch_split_q_gate(q, rk.d_qfull, rk.d_q, rk.d_qgate, M, h_local, cfg.head_dim);
        }
        {
            ScopedProfSink _(pr, l_qkv, static_cast<double>(lw.wk.nbytes));
            launch_gemm(q, lw.wk.type, lw.wk.ptr, rk.d_cur, rk.d_k, kv_dim_loc, cfg.n_embd, M);
        }
        {
            ScopedProfSink _(pr, l_qkv, static_cast<double>(lw.wv.nbytes));
            launch_gemm(q, lw.wv.type, lw.wv.ptr, rk.d_cur, rk.d_v, kv_dim_loc, cfg.n_embd, M);
        }

        if (lw.q_norm) {
            ScopedProfSink _(pr, l_rope, static_cast<double>(M) * q_dim_loc * 8.0);
            launch_head_rmsnorm(q, rk.d_q, lw.q_norm, M, h_local, cfg.head_dim, cfg.rms_eps);
        }
        if (lw.k_norm) {
            ScopedProfSink _(pr, l_rope, static_cast<double>(M) * kv_dim_loc * 8.0);
            launch_head_rmsnorm(q, rk.d_k, lw.k_norm, M, kv_local, cfg.head_dim, cfg.rms_eps);
        }

        {
            ScopedProfSink _(pr, l_rope, static_cast<double>(M) * q_dim_loc * 8.0);
            launch_rope(q, rk.d_q, M, h_local, cfg.head_dim, cfg.rope_dim, pos0, cfg.rope_theta, true, nullptr);
        }
        {
            ScopedProfSink _(pr, l_rope, static_cast<double>(M) * kv_dim_loc * 8.0);
            launch_rope(q, rk.d_k, M, kv_local, cfg.head_dim, cfg.rope_dim, pos0, cfg.rope_theta, true, nullptr);
        }

        const double avg_ctx = do_sparse
            ? static_cast<double>(top_k + kpool)
            : (static_cast<double>(pos0) + 0.5 * static_cast<double>(M + 1));
        const double kv_elem_bytes = q8_kv ? 1.0625 : 2.0;
        const double attn_kv_bytes = static_cast<double>(M) * 2.0 * avg_ctx * static_cast<double>(kv_dim_loc) * kv_elem_bytes;

        if (!q8_kv) {
            {
                ScopedProfSink _(pr, l_rope, static_cast<double>(M) * kv_dim_loc * 12.0);
                launch_kv_write_f16(q, rk.d_k, rk.d_v, lw.k_f16, lw.v_f16, M, pos0, kv_local, cfg.head_dim);
            }
            {
                ScopedProfSink _(pr, l_attn, attn_kv_bytes);
                if (do_sparse) {
                    launch_qsa_sparse_attn_256<false>(q, rk.d_q, lw.k_f16, lw.v_f16, nullptr, nullptr, nullptr, nullptr,
                                                      rk.d_top_blocks, rk.d_attn, M, pos0, kpool, n_top_pool,
                                                      h_local, kv_local, attn_scale);
                } else {
                    launch_gqa_attn_impl<false>(q, rk.d_q, lw.k_f16, lw.v_f16, nullptr, nullptr, nullptr, nullptr,
                                                rk.d_attn, M, pos0, h_local, kv_local, cfg.head_dim, attn_scale, 0);
                }
            }
        } else {
            {
                ScopedProfSink _(pr, l_rope, static_cast<double>(M) * kv_dim_loc * 10.0);
                launch_kv_write_q8(q, rk.d_k, rk.d_v, lw.k_q8, lw.k_sc, lw.v_q8, lw.v_sc, M, pos0, kv_local, cfg.head_dim);
            }
            {
                ScopedProfSink _(pr, l_attn, attn_kv_bytes);
                if (do_sparse) {
                    launch_qsa_sparse_attn_256<true>(q, rk.d_q, nullptr, nullptr, lw.k_q8, lw.k_sc, lw.v_q8, lw.v_sc,
                                                     rk.d_top_blocks, rk.d_attn, M, pos0, kpool, n_top_pool,
                                                     h_local, kv_local, attn_scale);
                } else {
                    launch_gqa_attn_impl<true>(q, rk.d_q, nullptr, nullptr, lw.k_q8, lw.k_sc, lw.v_q8, lw.v_sc,
                                               rk.d_attn, M, pos0, h_local, kv_local, cfg.head_dim, attn_scale, 0);
                }
            }
        }

        {
            ScopedProfSink _(pr, l_out, static_cast<double>(M) * q_dim_loc * 12.0);
            launch_mul_sigmoid_gate(q, rk.d_attn, rk.d_qgate, static_cast<size_t>(M) * q_dim_loc);
        }
        {
            ScopedProfSink _(pr, l_out, static_cast<double>(lw.wo.nbytes));
            launch_gemm(q, lw.wo.type, lw.wo.ptr, rk.d_attn, rk.d_partial, cfg.n_embd, q_dim_loc, M, nullptr, false);
        }
    }

    void run_gdn_block_rank(int r, const LayerShard& lw, int M, bool save_snaps) {
        auto& q = devs[r].q;
        auto& rk = ranks[r];
        ProfAccum* pr = prof_for_rank(r);
        const int qkvz_stride = conv_dim_loc + v_dim_loc;
        const float* z_ptr = nullptr;
        int z_stride = 0, z_off = 0;

        if (lw.fused_qkv_z) {
            ScopedProfSink _(pr, "gdn_qkv_gate", static_cast<double>(lw.wqkv_z.nbytes));
            launch_gemm(q, lw.wqkv_z.type, lw.wqkv_z.ptr, rk.d_cur, rk.d_qkvz, qkvz_stride, cfg.n_embd, M);
            z_ptr = rk.d_qkvz;
            z_stride = qkvz_stride;
            z_off = conv_dim_loc;
        } else {
            {
                ScopedProfSink _(pr, "gdn_qkv_gate", static_cast<double>(lw.wqkv.nbytes));
                launch_gemm(q, lw.wqkv.type, lw.wqkv.ptr, rk.d_cur, rk.d_qkvz, conv_dim_loc, cfg.n_embd, M);
            }
            float* z_sep = rk.d_qkvz + static_cast<size_t>(M) * conv_dim_loc;
            {
                ScopedProfSink _(pr, "gdn_qkv_gate", static_cast<double>(lw.wgate_z.nbytes));
                launch_gemm(q, lw.wgate_z.type, lw.wgate_z.ptr, rk.d_cur, z_sep, v_dim_loc, cfg.n_embd, M);
            }
            z_ptr = z_sep;
            z_stride = v_dim_loc;
            z_off = 0;
        }

        if (lw.fused_ba) {
            if (M <= 4 && lw.w_ba.type == GGML_Q8_0 && (cfg.n_embd % 32 == 0)) {
                ScopedProfSink _(pr, "gdn_beta_alpha", static_cast<double>(lw.w_ba.nbytes));
                launch_gdn_beta_alpha_fused(q, lw.w_ba.ptr, rk.d_cur, lw.ssm_dt_bias, lw.ssm_a,
                                            rk.d_beta, rk.d_g, hv_local, cfg.n_embd, M);
            } else {
                {
                    ScopedProfSink _(pr, "gdn_beta_alpha", static_cast<double>(lw.w_ba.nbytes));
                    launch_gemm(q, lw.w_ba.type, lw.w_ba.ptr, rk.d_cur, rk.d_ba_raw, 2 * hv_local, cfg.n_embd, M);
                }
                {
                    ScopedProfSink _(pr, "gdn_beta_alpha", static_cast<double>(M) * hv_local * 16.0);
                    launch_gdn_beta_g_merged(q, rk.d_ba_raw, lw.ssm_dt_bias, lw.ssm_a, rk.d_beta, rk.d_g, M, hv_local);
                }
            }
        } else {
            float* b_raw = rk.d_ba_raw;
            float* a_raw = rk.d_ba_raw + static_cast<size_t>(M) * hv_local;
            {
                ScopedProfSink _(pr, "gdn_beta_alpha", static_cast<double>(lw.w_beta.nbytes));
                launch_gemm(q, lw.w_beta.type, lw.w_beta.ptr, rk.d_cur, b_raw, hv_local, cfg.n_embd, M);
            }
            {
                ScopedProfSink _(pr, "gdn_beta_alpha", static_cast<double>(lw.w_alpha.nbytes));
                launch_gemm(q, lw.w_alpha.type, lw.w_alpha.ptr, rk.d_cur, a_raw, hv_local, cfg.n_embd, M);
            }
            {
                ScopedProfSink _(pr, "gdn_beta_alpha", static_cast<double>(M) * hv_local * 16.0);
                launch_gdn_beta_g(q, a_raw, b_raw, lw.ssm_dt_bias, lw.ssm_a, rk.d_beta, rk.d_g, M, hv_local);
            }
        }

        int in_stride = lw.fused_qkv_z ? qkvz_stride : conv_dim_loc;
        {
            double conv_bytes = static_cast<double>(conv_dim_loc) * (6.0 + 2.0 * M + (save_snaps && M > 1 ? 3.0 * (M - 1) : 0.0)) * 4.0;
            ScopedProfSink _(pr, "gdn_conv1d", conv_bytes);
            launch_conv1d_silu_split_strided(q, rk.d_qkvz, in_stride, lw.ssm_conv1d, lw.conv_state,
                                             rk.d_gdn_q, rk.d_gdn_k, rk.d_gdn_v, M, qk_dim, v_dim_loc,
                                             save_snaps ? lw.conv_snaps : nullptr, conv_snap_stride);
        }
        {
            ScopedProfSink _(pr, "gdn_conv1d", static_cast<double>(M) * qk_dim * 8.0);
            launch_head_l2_norm(q, rk.d_gdn_q, M, hk_local, S, cfg.rms_eps);
        }
        {
            ScopedProfSink _(pr, "gdn_conv1d", static_cast<double>(M) * qk_dim * 8.0);
            launch_head_l2_norm(q, rk.d_gdn_k, M, hk_local, S, cfg.rms_eps);
        }
        {
            const double ssm_state_bytes = static_cast<double>(hv_local) * S * S * 4.0;
            const double gdn_step_bytes = 2.0 * ssm_state_bytes + (save_snaps && M > 1 ? static_cast<double>(M - 1) * ssm_state_bytes : 0.0);
            const int hv_off = gdn_shard_qk ? 0 : (r * hv_local);
            ScopedProfSink _(pr, "gdn_step", gdn_step_bytes);
            if (S == 128) {
                launch_gdn_step_qwen4_impl<128>(q, rk.d_gdn_q, rk.d_gdn_k, rk.d_gdn_v, rk.d_g, rk.d_beta,
                                                lw.ssm_state, rk.d_gdn_out, M, hk_local, hv_local, hv_off,
                                                save_snaps ? lw.ssm_snaps : nullptr, ssm_snap_stride);
            } else {
                launch_gdn_step_qwen4_impl<64>(q, rk.d_gdn_q, rk.d_gdn_k, rk.d_gdn_v, rk.d_g, rk.d_beta,
                                               lw.ssm_state, rk.d_gdn_out, M, hk_local, hv_local, hv_off,
                                               save_snaps ? lw.ssm_snaps : nullptr, ssm_snap_stride);
            }
        }
        {
            ScopedProfSink _(pr, "gdn_norm_sig", static_cast<double>(M) * v_dim_loc * 12.0);
            launch_gated_rmsnorm_sigmoid_strided(q, rk.d_gdn_out, z_ptr, z_stride, z_off,
                                                 lw.ssm_norm, rk.d_gdn_norm, M, hv_local, S, cfg.rms_eps);
        }
        {
            ScopedProfSink _(pr, "gdn_out", static_cast<double>(lw.ssm_out.nbytes));
            launch_gemm(q, lw.ssm_out.type, lw.ssm_out.ptr, rk.d_gdn_norm, rk.d_partial, cfg.n_embd, v_dim_loc, M, nullptr, false);
        }
    }

    void run_ffn_block_rank(int r, const LayerShard& lw, int M,
                            const char* prof_override = nullptr) {
        auto& q = devs[r].q;
        auto& rk = ranks[r];
        ProfAccum* pr = prof_for_rank(r);
        if (lw.is_moe) {
            int e_lo = r * exp_local;
            int e_hi = e_lo + exp_local;
            const char* l_rtr = prof_override ? prof_override : "moe_router";
            const char* l_gu  = prof_override ? prof_override : "moe_gate_up";
            const char* l_dn  = prof_override ? prof_override : "moe_down";
            const char* l_xmx = prof_override ? prof_override : "moe_ffn_xmx";
            const char* l_sgu = prof_override ? prof_override : "shexp_gate_up";
            const char* l_sdn = prof_override ? prof_override : "shexp_down";
            const char* l_sga = prof_override ? prof_override : "shexp_gate_add";
            {
                ScopedProfSink _(pr, l_rtr, static_cast<double>(lw.w_router.nbytes));
                launch_gemm(q, lw.w_router.type, lw.w_router.ptr, rk.d_cur, rk.d_router_logits, cfg.expert_count, cfg.n_embd, M);
            }
            {
                ScopedProfSink _(pr, l_rtr, static_cast<double>(M) * cfg.expert_count * 4.0);
                launch_moe_route(q, rk.d_router_logits, M, cfg.expert_count, cfg.expert_used_count,
                                 false, true, nullptr, rk.d_exp_ids, rk.d_exp_wts);
            }

            const double exp_active_est = std::min<double>(
                static_cast<double>(exp_local),
                static_cast<double>(M) * static_cast<double>(cfg.expert_used_count) / static_cast<double>(tp)
            );
            const double gu_exp_bytes = static_cast<double>(lw.w_gate_exps.expert_bytes) +
                                        (lw.fused_moe_gu ? 0.0 : static_cast<double>(lw.w_up_exps.expert_bytes));
            const double dn_exp_bytes = static_cast<double>(lw.w_down_exps.expert_bytes);
            if (M == 1) {
                {
                    ScopedProfSink _(pr, l_gu, exp_active_est * gu_exp_bytes);
                    launch_moe_gate_up_act(q, lw.w_gate_exps.type, false,
                                           lw.w_gate_exps.ptr, lw.fused_moe_gu ? nullptr : lw.w_up_exps.ptr,
                                           rk.d_cur, rk.d_exp_ids, rk.d_moe_act,
                                           M, cfg.expert_used_count, cfg.expert_ff_len, cfg.n_embd, e_lo, e_hi);
                }
                {
                    ScopedProfSink _(pr, l_dn, exp_active_est * dn_exp_bytes);
                    launch_moe_down_reduce(q, lw.w_down_exps.type, lw.w_down_exps.ptr,
                                           rk.d_moe_act, rk.d_exp_ids, rk.d_exp_wts, rk.d_partial,
                                           M, cfg.expert_used_count, cfg.n_embd, cfg.expert_ff_len, false, e_lo, e_hi);
                }
            } else {
                ScopedProfSink _(pr, l_xmx, exp_active_est * (gu_exp_bytes + dn_exp_bytes));
                launch_moe_ffn(q, lw.w_gate_exps.type, lw.w_down_exps.type, false,
                               lw.w_gate_exps.ptr, lw.fused_moe_gu ? nullptr : lw.w_up_exps.ptr, lw.w_down_exps.ptr,
                               rk.d_cur, rk.d_exp_ids, rk.d_exp_wts, rk.d_moe_act, rk.d_partial,
                               M, cfg.expert_used_count, cfg.expert_ff_len, cfg.n_embd, false, e_lo, e_hi);
            }
            if (cfg.expert_weights_scale != 1.0f) {
                const float sc = cfg.expert_weights_scale;
                const size_t cnt = static_cast<size_t>(M) * cfg.n_embd;
                const int wg = 256;
                const size_t glob = ((cnt + wg - 1) / wg) * wg;
                float* p = rk.d_partial;
                ScopedProfSink _(pr, l_dn, static_cast<double>(cnt) * 8.0);
                prof_emit(q.parallel_for(sycl::nd_range<1>(glob, wg), [=](sycl::nd_item<1> it) {
                    size_t i = it.get_global_id(0);
                    if (i < cnt) p[i] *= sc;
                }));
            }
            if (lw.has_shexp) {
                int sff = lw.w_gate_shexp.N;
                const bool can_fuse_sgu = (M <= 4) && (lw.w_gate_shexp.type == lw.w_up_shexp.type) &&
                    ((lw.w_gate_shexp.type == GGML_Q8_0 && (cfg.n_embd % 32 == 0)) ||
                     (lw.w_gate_shexp.type == GGML_Q5_K && (cfg.n_embd % 256 == 0)));
                if (can_fuse_sgu) {
                    ScopedProfSink _(pr, l_sgu, static_cast<double>(lw.w_gate_shexp.nbytes + lw.w_up_shexp.nbytes));
                    launch_shexp_gate_up_swiglu(q, lw.w_gate_shexp.type, lw.w_gate_shexp.ptr, lw.w_up_shexp.ptr,
                                                rk.d_cur, rk.d_act, sff, cfg.n_embd, M);
                } else {
                    {
                        ScopedProfSink _(pr, l_sgu, static_cast<double>(lw.w_gate_shexp.nbytes));
                        launch_gemm(q, lw.w_gate_shexp.type, lw.w_gate_shexp.ptr, rk.d_cur, rk.d_gate, sff, cfg.n_embd, M);
                    }
                    {
                        ScopedProfSink _(pr, l_sgu, static_cast<double>(lw.w_up_shexp.nbytes));
                        launch_gemm(q, lw.w_up_shexp.type, lw.w_up_shexp.ptr, rk.d_cur, rk.d_up, sff, cfg.n_embd, M);
                    }
                    {
                        ScopedProfSink _(pr, l_sgu, static_cast<double>(M) * sff * 12.0);
                        launch_swiglu(q, rk.d_gate, rk.d_up, rk.d_act, M, sff, false);
                    }
                }
                {
                    ScopedProfSink _(pr, l_sdn, static_cast<double>(lw.w_down_shexp.nbytes));
                    launch_gemm(q, lw.w_down_shexp.type, lw.w_down_shexp.ptr, rk.d_act, rk.d_shexp_out, cfg.n_embd, sff, M);
                }
                {
                    ScopedProfSink _(pr, l_sga, static_cast<double>(M) * cfg.n_embd * 16.0);
                    launch_add_sigmoid_gated_shexp(q, rk.d_cur, lw.w_gate_inp_shexp, rk.d_shexp_out, rk.d_partial, M, cfg.n_embd);
                }
            }
        } else {
            launch_gemm(q, lw.wgate.type, lw.wgate.ptr, rk.d_cur, rk.d_gate, ff_local, cfg.n_embd, M);
            launch_gemm(q, lw.wup.type,   lw.wup.ptr,   rk.d_cur, rk.d_up,   ff_local, cfg.n_embd, M);
            launch_swiglu(q, rk.d_gate, rk.d_up, rk.d_act, M, ff_local, false);
            launch_gemm(q, lw.wdown.type, lw.wdown.ptr, rk.d_act, rk.d_partial, cfg.n_embd, ff_local, M, nullptr, false);
        }
    }

    // Vocab-sharded LM head + exact global deterministic argmax for B_out rows (1 <= B_out <= MAX_LOGIT_BATCH).
    // Must be called concurrently by all `tp` ranks inside allreduce.run_parallel()!
    void run_lm_head_argmax_rank(int r, bool use_mtp_res, int row_offset, int B_out, int32_t* out_ids) {
        auto& q = devs[r].q;
        auto& rk = ranks[r];
        ProfAccum* pr = prof_for_rank(r);
        const char* l_lm  = use_mtp_res ? "mtp_lm_head" : "lm_head";
        const char* l_arg = use_mtp_res ? "mtp_lm_head" : "argmax";
        const char* l_hc  = use_mtp_res ? "mtp_lm_head" : nullptr;
        const char* l_d2h = (tp > 1) ? "tp_argmax" : "argmax";

        const float* src_hc = (use_mtp_res ? rk.d_mtp_res_hc : rk.d_res_hc) + static_cast<size_t>(row_offset) * hc_dim;
        const HCWeights& hw = use_mtp_res ? rk.layers[n_trunk].mtp_hc_head : rk.hc_head;
        run_hc_mix_rank(r, src_hc, hw, B_out, false, l_hc);
        {
            ScopedProfSink _(pr, l_lm, static_cast<double>(rk.lm_head.nbytes));
            launch_gemm(q, rk.lm_head.type, rk.lm_head.ptr, rk.d_cur, rk.d_logits, rk.v_count, cfg.n_embd, B_out);
        }
        {
            ScopedProfSink _(pr, l_arg, static_cast<double>(B_out) * rk.v_count * 4.0);
            launch_argmax_val_batched(q, rk.d_logits, B_out, rk.v_count, rk.v_start,
                                      rk.d_argmax_ids, rk.d_argmax_vals,
                                      rk.d_argmax_tmp_vals, rk.d_argmax_tmp_ids);
        }

        int32_t* dst_ids = argmax_ids_host.data() + static_cast<size_t>(r) * ARGMAX_STRIDE;
        float*   dst_val = argmax_vals_host.data() + static_cast<size_t>(r) * ARGMAX_STRIDE;
        sycl::event ev_id  = q.memcpy(dst_ids, rk.d_argmax_ids,  sizeof(int32_t) * static_cast<size_t>(B_out));
        sycl::event ev_val = q.memcpy(dst_val, rk.d_argmax_vals, sizeof(float)   * static_cast<size_t>(B_out));

        double sync_t0 = pr ? now_s() : 0.0;
        // Queue is in_order, so completion of ev_val guarantees ev_id is also complete!
        sync_event_bounded(ev_val, allreduce.poll_us);
        if (tp > 1) allreduce.barrier.arrive("Qwen4: peer aborted at argmax");

        for (int b = 0; b < B_out; ++b) {
            float best_v = -1e38f;
            int32_t best_i = 0;
            for (int k = 0; k < tp; ++k) {
                const float v = argmax_vals_host[static_cast<size_t>(k) * ARGMAX_STRIDE + b];
                const int32_t id = argmax_ids_host[static_cast<size_t>(k) * ARGMAX_STRIDE + b];
                if (k == 0 || v > best_v || (v == best_v && id < best_i)) {
                    best_v = v;
                    best_i = id;
                }
            }
            out_ids[b] = best_i;
        }
        if (pr) {
            pr->add_host(tp > 1 ? "tp_argmax" : "argmax_wait", (now_s() - sync_t0) * 1e3);
            pr->add_sync_pair(l_d2h, std::move(ev_id), std::move(ev_val),
                              static_cast<double>(B_out) * 8.0, /*count_in_busy=*/false);
        }
    }

    // Thread-safe read-only PLE n-gram row computation from immutable token_history[0..pos0-1] + tokens[0..M-1]
    void compute_ple_rows_window(int pos0, const int32_t* tokens, int M, int32_t* out_rows) const {
        const int pre_len = std::min(pos0, cfg.ple_ngram_size - 1);
        int32_t win[MAX_PREFILL_CHUNK + 8];
        for (int i = 0; i < pre_len; ++i) {
            win[i] = token_history[static_cast<size_t>(pos0 - pre_len + i)];
        }
        std::memcpy(win + pre_len, tokens, sizeof(int32_t) * static_cast<size_t>(M));
        ple_compute_ngram_rows(
            win, pre_len, M,
            cfg.ple_ngram_size, cfg.ple_heads_per_ngram, cfg.ple_eos_token_id,
            cfg.ple_layer_multipliers.data(), cfg.ple_head_offsets.data(), cfg.ple_head_vocab_sizes.data(),
            out_rows
        );
    }

    void prefetch_ple_rows(const int32_t* rows, int n_rows) const {
        if (!has_ple || !ple_owned_file || n_rows <= 0) return;
        for (int i = 0; i < n_rows; ++i) {
            int32_t row = rows[i];
            if (row < 0 || static_cast<int64_t>(row) >= ple_n_rows) {
                throw std::out_of_range("PLE hash row index out of range");
            }
            ple_owned_file->advise_willneed(ple_table_ptr + static_cast<size_t>(row) * ple_row_bytes, ple_row_bytes);
        }
    }

    // Dequantize rank r's disjoint slice of PLE rows into persistent pageable ple_host_buf
    void dequant_ple_slice_rank(int r, const int32_t* rows, int n_rows_total, bool do_prefetch) {
        const int i0 = (n_rows_total * r) / tp;
        const int i1 = (n_rows_total * (r + 1)) / tp;
        if (i1 <= i0) return;
        if (do_prefetch) prefetch_ple_rows(rows + i0, i1 - i0);
        for (int i = i0; i < i1; ++i) {
            int32_t row = rows[i];
            if (row < 0 || static_cast<int64_t>(row) >= ple_n_rows) {
                throw std::out_of_range("PLE hash row index out of range");
            }
            const uint8_t* src = ple_table_ptr + static_cast<size_t>(row) * ple_row_bytes;
            float* dst = ple_host_buf.data() + static_cast<size_t>(i) * ple_head_dim;
            dequant_row(ple_table_type, src, dst, ple_head_dim);
            if (ple_scale != 1.0f) {
                for (int d = 0; d < ple_head_dim; ++d) dst[d] *= ple_scale;
            }
        }
    }

    // Run Layer-40 MTP block on rank r (called concurrently by all `tp` ranks inside allreduce.run_parallel()).
    // Output res_hc lands in rk.d_mtp_res_hc[0..M-1]. If compute_last_logit, writes identical draft token to *out_draft_tok.
    void run_mtp_layers_rank(int r, const int32_t* tokens, int M, int mtp_pos0,
                             bool compute_last_logit, int32_t* out_draft_tok) {
        validate_token_ids(tokens, M, cfg.vocab_size);
        auto& q = devs[r].q;
        auto& rk = ranks[r];
        ProfAccum* pr = prof_for_rank(r);
        const auto& lw = rk.layers[n_trunk];
        const size_t x_elems = static_cast<size_t>(M) * cfg.n_embd;

        if (mtp_tok_ev_valid[r]) sync_event_bounded(mtp_tok_upload_evs[r], allreduce.poll_us);
        std::memcpy(h_mtp_tok_stage[r].data(), tokens, sizeof(int32_t) * static_cast<size_t>(M));
        mtp_tok_upload_evs[r] = q.memcpy(rk.d_tokens, h_mtp_tok_stage[r].data(), sizeof(int32_t) * static_cast<size_t>(M));
        mtp_tok_ev_valid[r] = 1;
        if (pr) pr->add_event("mtp_eh", mtp_tok_upload_evs[0], sizeof(int32_t) * static_cast<double>(M));
        {
            ScopedProfSink _(pr, "mtp_eh", static_cast<double>(M) * static_cast<double>(rk.tok_embd.row_bytes));
            launch_embed_lookup(q, rk.tok_embd.type, rk.tok_embd.ptr, rk.d_tokens, rk.d_emb, M, cfg.n_embd, 1.0f);
        }
        {
            ScopedProfSink _(pr, "mtp_eh", static_cast<double>(M) * (hc_dim * 3.0 + cfg.n_embd) * 4.0);
            launch_mtp_eh_concat(q, rk.d_emb, rk.d_mtp_h_in, lw.mtp_enorm, lw.mtp_hnorm,
                                 rk.d_mtp_eh_cat, M, hc, cfg.n_embd, cfg.rms_eps);
        }
        {
            ScopedProfSink _(pr, "mtp_eh", static_cast<double>(lw.mtp_eh_proj.nbytes));
            launch_gemm(q, lw.mtp_eh_proj.type, lw.mtp_eh_proj.ptr,
                        rk.d_mtp_eh_cat, rk.d_mtp_res_hc, cfg.n_embd, 2 * cfg.n_embd, M * hc);
        }

        run_hc_mix_rank(r, rk.d_mtp_res_hc, lw.hc_attn, M, true, "mtp_layer");
        run_qsa_block_rank(r, lw, M, mtp_pos0, "mtp_layer");
        if (tp > 1) prof_allreduce_rank(r, "tp_allreduce_attn", rk.d_partial, x_elems);

        {
            ScopedProfSink _(pr, "mtp_layer", static_cast<double>(M) * (2.0 * hc_dim + cfg.n_embd) * 4.0);
            launch_hc_post_combine(q, rk.d_mtp_res_hc, rk.d_partial, rk.d_hc_inject, M, hc, cfg.n_embd);
        }

        run_hc_mix_rank(r, rk.d_mtp_res_hc, lw.hc_ffn, M, true, "mtp_layer");
        run_ffn_block_rank(r, lw, M, "mtp_layer");
        if (tp > 1) prof_allreduce_rank(r, "tp_allreduce_moe", rk.d_partial, x_elems);

        {
            ScopedProfSink _(pr, "mtp_layer", static_cast<double>(M) * (2.0 * hc_dim + cfg.n_embd) * 4.0);
            launch_hc_post_combine(q, rk.d_mtp_res_hc, rk.d_partial, rk.d_hc_inject, M, hc, cfg.n_embd);
        }

        if (compute_last_logit && out_draft_tok) {
            run_lm_head_argmax_rank(r, /*use_mtp_res=*/true, M - 1, 1, out_draft_tok);
        }
    }

    // Run 40 trunk layers on rank r (called concurrently by all `tp` ranks inside allreduce.run_parallel()).
    // Overlaps parallel PLE gather/dequant with Layer 0 GPU compute whenever Layer 0 is not itself a PLE layer!
    void run_trunk_layers_rank(int r, const int32_t* tokens, int M, int pos0, bool save_snaps,
                               const int32_t* ple_rows, bool ple_already_prefetched) {
        auto& q = devs[r].q;
        auto& rk = ranks[r];
        ProfAccum* pr = prof_for_rank(r);
        const size_t x_elems = static_cast<size_t>(M) * cfg.n_embd;
        const int n_ple_rows = has_ple ? (M * cfg.ple_n_heads) : 0;
        const size_t ple_bytes = has_ple ? (static_cast<size_t>(M) * ple_emb_dim * sizeof(float)) : 0u;
        const bool defer_ple_to_l0 = has_ple && (n_trunk > 0) && !ranks[0].layers[0].is_ple;

        if (has_ple) {
            if (ple_ev_valid[r]) sync_event_bounded(ple_upload_evs[r], allreduce.poll_us);
            if (tp > 1) allreduce.barrier.arrive("Qwen4: peer aborted before PLE stage reuse");
            if (!defer_ple_to_l0) {
                double pt0 = pr ? now_s() : 0.0;
                dequant_ple_slice_rank(r, ple_rows, n_ple_rows, !ple_already_prefetched);
                if (tp > 1) allreduce.barrier.arrive("Qwen4: peer aborted after PLE gather");
                ple_upload_evs[r] = q.memcpy(rk.d_ple_emb, ple_host_buf.data(), ple_bytes);
                ple_ev_valid[r] = 1;
                if (pr) {
                    pr->add_host("ple_host_gather", (now_s() - pt0) * 1e3);
                    pr->add_event("ple_host_gather", ple_upload_evs[0], static_cast<double>(ple_bytes));
                }
            }
        }

        if (tok_ev_valid[r]) sync_event_bounded(tok_upload_evs[r], allreduce.poll_us);
        std::memcpy(h_tok_stage[r].data(), tokens, sizeof(int32_t) * static_cast<size_t>(M));
        tok_upload_evs[r] = q.memcpy(rk.d_tokens, h_tok_stage[r].data(), sizeof(int32_t) * static_cast<size_t>(M));
        tok_ev_valid[r] = 1;
        if (pr) pr->add_event("embed_init", tok_upload_evs[0], sizeof(int32_t) * static_cast<double>(M));
        {
            ScopedProfSink _(pr, "embed_init", static_cast<double>(M) * static_cast<double>(rk.tok_embd.row_bytes));
            launch_embed_lookup(q, rk.tok_embd.type, rk.tok_embd.ptr, rk.d_tokens, rk.d_emb, M, cfg.n_embd, 1.0f);
        }
        {
            ScopedProfSink _(pr, "embed_init", static_cast<double>(M) * (hc_dim + cfg.n_embd) * 4.0);
            launch_hc_init(q, rk.d_emb, rk.d_res_hc, M, hc, cfg.n_embd);
        }

        for (int l = 0; l < n_trunk; ++l) {
            const auto& lw = rk.layers[l];

            if (lw.is_ple) {
                {
                    ScopedProfSink _(pr, "ple_key_val", static_cast<double>(lw.ple_key.nbytes));
                    launch_gemm(q, lw.ple_key.type, lw.ple_key.ptr, rk.d_ple_emb, rk.d_ple_key, hc_dim, ple_emb_dim, M);
                }
                {
                    ScopedProfSink _(pr, "ple_key_val", static_cast<double>(lw.ple_value.nbytes));
                    launch_gemm(q, lw.ple_value.type, lw.ple_value.ptr, rk.d_ple_emb, rk.d_ple_val, cfg.n_embd, ple_emb_dim, M);
                }
                {
                    ScopedProfSink _(pr, "ple_gate_norm", static_cast<double>(M) * hc_dim * 16.0);
                    launch_ple_gate_norm(q, rk.d_ple_key, rk.d_res_hc, rk.d_ple_val,
                                         lw.ple_norm_key, lw.ple_norm_query, lw.ple_norm_conv,
                                         rk.d_ple_gated, rk.d_ple_norm, M, hc, cfg.n_embd, cfg.rms_eps);
                }
                {
                    double ple_conv_bytes = static_cast<double>(hc_dim) * (18.0 + 4.0 * M + (save_snaps && M > 1 ? 9.0 * (M - 1) : 0.0)) * 4.0;
                    ScopedProfSink _(pr, "ple_conv_add", ple_conv_bytes);
                    launch_ple_dilated_conv1d_add(q, rk.d_ple_norm, rk.d_ple_gated, lw.ple_conv1d,
                                                  lw.ple_conv_state, rk.d_res_hc, M, hc_dim,
                                                  save_snaps ? lw.ple_conv_snaps : nullptr);
                }
            }

            run_hc_mix_rank(r, rk.d_res_hc, lw.hc_attn, M, true);
            if (lw.is_recurrent) {
                run_gdn_block_rank(r, lw, M, save_snaps);
            } else {
                run_qsa_block_rank(r, lw, M, pos0);
            }

            if (l == 0 && defer_ple_to_l0) {
                double ple_host_ms = 0.0;
                prof_allreduce_rank_overlap(r, "tp_allreduce_attn", rk.d_partial, x_elems, [&]() {
                    double pt0 = pr ? now_s() : 0.0;
                    dequant_ple_slice_rank(r, ple_rows, n_ple_rows, !ple_already_prefetched);
                    if (pr) ple_host_ms = (now_s() - pt0) * 1e3;
                });
                // For tp > 1, Layer 0 allreduce's barrier already guaranteed every rank finished its PLE slice!
                double ut0 = pr ? now_s() : 0.0;
                ple_upload_evs[r] = q.memcpy(rk.d_ple_emb, ple_host_buf.data(), ple_bytes);
                ple_ev_valid[r] = 1;
                if (pr) {
                    pr->add_host("ple_host_gather", ple_host_ms + (now_s() - ut0) * 1e3);
                    pr->add_event("ple_host_gather", ple_upload_evs[0], static_cast<double>(ple_bytes));
                }
            } else if (tp > 1) {
                prof_allreduce_rank(r, "tp_allreduce_attn", rk.d_partial, x_elems);
            }

            {
                ScopedProfSink _(pr, "hc_combine", static_cast<double>(M) * (2.0 * hc_dim + cfg.n_embd) * 4.0);
                launch_hc_post_combine(q, rk.d_res_hc, rk.d_partial, rk.d_hc_inject, M, hc, cfg.n_embd);
            }

            run_hc_mix_rank(r, rk.d_res_hc, lw.hc_ffn, M, true);
            run_ffn_block_rank(r, lw, M);
            if (tp > 1) prof_allreduce_rank(r, "tp_allreduce_moe", rk.d_partial, x_elems);

            {
                ScopedProfSink _(pr, "hc_combine", static_cast<double>(M) * (2.0 * hc_dim + cfg.n_embd) * 4.0);
                launch_hc_post_combine(q, rk.d_res_hc, rk.d_partial, rk.d_hc_inject, M, hc, cfg.n_embd);
            }
        }
    }

    // Rollback GDN + PLE recurrent states on rank r to snapshot index snap_idx (0 <= snap_idx < mtp_draft).
    // Uses 2 contiguous slab memcpys across all 30 GDN layers + 1 PLE memcpy (3 launches total instead of 61!).
    void rollback_recurrent_states_rank(int r, int snap_idx) {
        ProfAccum* pr = prof_for_rank(r);
        double t0 = pr ? now_s() : 0.0;
        auto& q = devs[r].q;
        auto& rk = ranks[r];
        if (n_rec_layers > 0) {
            const size_t conv_slab_bytes = conv_snap_stride * sizeof(float);
            const size_t ssm_slab_bytes  = ssm_snap_stride  * sizeof(float);
            auto e1 = q.memcpy(rk.d_conv_state_slab, rk.d_conv_snaps_slab + static_cast<size_t>(snap_idx) * conv_snap_stride, conv_slab_bytes);
            auto e2 = q.memcpy(rk.d_ssm_state_slab,  rk.d_ssm_snaps_slab  + static_cast<size_t>(snap_idx) * ssm_snap_stride,  ssm_slab_bytes);
            if (pr) {
                pr->add_event("mtp_snapshot_restore", std::move(e1), static_cast<double>(conv_slab_bytes) * 2.0);
                pr->add_event("mtp_snapshot_restore", std::move(e2), static_cast<double>(ssm_slab_bytes) * 2.0);
            }
        }
        const size_t ple_bytes = static_cast<size_t>(hc_dim) * 9 * sizeof(float);
        for (int l = 0; l < n_trunk; ++l) {
            auto& lw = rk.layers[l];
            if (lw.is_ple && lw.ple_conv_state && lw.ple_conv_snaps) {
                auto e3 = q.memcpy(lw.ple_conv_state, lw.ple_conv_snaps + static_cast<size_t>(snap_idx) * hc_dim * 9, ple_bytes);
                if (pr) {
                    pr->add_event("mtp_snapshot_restore", std::move(e3), static_cast<double>(ple_bytes) * 2.0);
                }
            }
        }
        if (pr) pr->add_host("mtp_snapshot_restore", (now_s() - t0) * 1e3);
    }

public:
    int32_t forward_chunk(const int32_t* tokens, int M, bool compute_logits) override {
        if (M <= 0 || M > MAX_PREFILL_CHUNK) throw std::runtime_error("Invalid chunk size");
        if (cur_pos + M > max_ctx) throw std::runtime_error("Context limit exceeded (" + std::to_string(max_ctx) + ")");
        validate_token_ids(tokens, M, cfg.vocab_size);

        const bool own_prof = prof_on && (active_prof == nullptr);
        double step_t0 = 0.0;
        if (own_prof) {
            active_prof = (M > 1) ? &prof_prefill : &prof_decode;
            step_t0 = now_s();
        }

        const int pos0 = cur_pos;
        if (has_ple) {
            compute_ple_rows_window(pos0, tokens, M, ple_rows_buf.data());
            prefetch_ple_rows(ple_rows_buf.data(), M * cfg.ple_n_heads);
        }

        int32_t next_tok = -1;
        allreduce.run_parallel([&](int r) {
            run_trunk_layers_rank(r, tokens, M, pos0, /*save_snaps=*/false,
                                  has_ple ? ple_rows_buf.data() : nullptr, /*ple_already_prefetched=*/true);

            // Keep Layer-40 MTP KV cache synchronized (exact llama.cpp/common/speculative.cpp:2036, 2155 alignment):
            //   - pos 0 receives (tokens[0], zeros) because reset() zeroes d_last_h
            //   - pos p > 0 receives (tokens[p], h_trunk[p - 1])
            // Invariant: mtp_pos == cur_pos ALWAYS (every 4-token kpool block boundary matches llama.cpp 100%)!
            if (mtp_draft > 0) {
                ProfAccum* pr = prof_for_rank(r);
                double mtp_t0 = pr ? now_s() : 0.0;
                auto& q = devs[r].q;
                auto& rk = ranks[r];
                auto e1 = q.memcpy(rk.d_mtp_h_in, rk.d_last_h, static_cast<size_t>(hc_dim) * sizeof(float));
                if (pr) pr->add_event("mtp_eh", std::move(e1), static_cast<double>(hc_dim) * sizeof(float) * 2.0);
                if (M > 1) {
                    auto e2 = q.memcpy(rk.d_mtp_h_in + hc_dim, rk.d_res_hc,
                                       static_cast<size_t>(M - 1) * hc_dim * sizeof(float));
                    if (pr) pr->add_event("mtp_eh", std::move(e2), static_cast<double>(M - 1) * hc_dim * sizeof(float) * 2.0);
                }
                run_mtp_layers_rank(r, tokens, M, pos0, /*compute_last_logit=*/false, nullptr);
                auto e3 = q.memcpy(rk.d_last_h,
                                   rk.d_res_hc + static_cast<size_t>(M - 1) * hc_dim,
                                   static_cast<size_t>(hc_dim) * sizeof(float));
                if (pr) {
                    pr->add_event("mtp_snapshot_save", std::move(e3), static_cast<double>(hc_dim) * sizeof(float) * 2.0);
                    pr->add_host("mtp_resync", (now_s() - mtp_t0) * 1e3);
                }
            }

            if (compute_logits) {
                int32_t tok_r = -1;
                run_lm_head_argmax_rank(r, /*use_mtp_res=*/false, M - 1, 1, &tok_r);
                if (r == 0) next_tok = tok_r;
            }
        });

        token_history.resize(static_cast<size_t>(pos0 + M));
        for (int i = 0; i < M; ++i) token_history[static_cast<size_t>(pos0 + i)] = tokens[i];
        cur_pos = pos0 + M;
        if (mtp_draft > 0) mtp_pos = cur_pos;

        if (own_prof) {
            for (int r = 0; r < tp; ++r) devs[r].q.wait();
            active_prof->collect((now_s() - step_t0) * 1e3, M);
            active_prof = nullptr;
        }
        return next_tok;
    }

    void decode_step_mtp(int32_t cur_tok, int max_new, std::vector<int32_t>& out_tokens,
                         int* out_drafted = nullptr, int* out_accepted = nullptr,
                         const std::vector<int32_t>* stop_ids = nullptr) override {
        if (max_new <= 0) {
            if (out_drafted) *out_drafted = 0;
            if (out_accepted) *out_accepted = 0;
            out_tokens.clear();
            return;
        }
        validate_token_ids(&cur_tok, 1, cfg.vocab_size);
        if (mtp_draft <= 0 || cur_pos <= 0) {
            if (out_drafted) *out_drafted = 0;
            if (out_accepted) *out_accepted = 0;
            out_tokens.assign(1, forward_chunk(&cur_tok, 1, true));
            return;
        }
        const int nd = std::min(mtp_draft, std::min(max_new - 1, max_ctx - cur_pos - 1));
        if (nd <= 0) {
            if (out_drafted) *out_drafted = 0;
            if (out_accepted) *out_accepted = 0;
            out_tokens.assign(1, forward_chunk(&cur_tok, 1, true));
            return;
        }

        const bool own_prof = prof_on && (active_prof == nullptr);
        double step_t0 = 0.0;
        if (own_prof) {
            active_prof = &prof_decode;
            step_t0 = now_s();
        }

        const int pos0 = cur_pos;
        const int saved_mtp_pos = mtp_pos; // == pos0
        const int M_ver = 1 + nd;

        // Speculatively issue NVMe readahead for ver_toks[0] (= cur_tok) BEFORE Draft step 0 launches!
        if (has_ple) {
            compute_ple_rows_window(pos0, &cur_tok, 1, ple_rows_buf.data());
            prefetch_ple_rows(ple_rows_buf.data(), cfg.ple_n_heads);
        }

        auto is_stop_tok = [&](int32_t id) -> bool {
            if (stop_ids) {
                for (int32_t s : *stop_ids) if (s == id) return true;
                return false;
            }
            return (cfg.eos_id >= 0 && id == cfg.eos_id) || (cfg.eot_id >= 0 && id == cfg.eot_id);
        };

        int32_t final_ver_toks[MAX_MTP_DRAFT + 1]{};
        int final_k_accept = 1;

        // Run the ENTIRE speculative step (draft -> verify -> argmax -> rollback -> resync) inside ONE parallel pool entry!
        allreduce.run_parallel([&](int r) {
            auto& q = devs[r].q;
            auto& rk = ranks[r];
            ProfAccum* pr = prof_for_rank(r);

            // 1. Draft nd tokens autoregressively with Layer-40 MTP at exact positions pos0 .. pos0 + nd - 1
            int32_t ver_toks[MAX_MTP_DRAFT + 1]{};
            ver_toks[0] = cur_tok;

            double draft_t0 = pr ? now_s() : 0.0;
            {
                auto e = q.memcpy(rk.d_mtp_h_in, rk.d_last_h, static_cast<size_t>(hc_dim) * sizeof(float));
                if (pr) pr->add_event("mtp_eh", std::move(e), static_cast<double>(hc_dim) * sizeof(float) * 2.0);
            }
            run_mtp_layers_rank(r, &cur_tok, 1, saved_mtp_pos, /*compute_last_logit=*/true, &ver_toks[1]);
            for (int j = 1; j < nd; ++j) {
                {
                    auto e = q.memcpy(rk.d_mtp_h_in, rk.d_mtp_res_hc, static_cast<size_t>(hc_dim) * sizeof(float));
                    if (pr) pr->add_event("mtp_eh", std::move(e), static_cast<double>(hc_dim) * sizeof(float) * 2.0);
                }
                run_mtp_layers_rank(r, &ver_toks[j], 1, saved_mtp_pos + j, /*compute_last_logit=*/true, &ver_toks[j + 1]);
            }
            if (pr) pr->add_host("mtp_draft", (now_s() - draft_t0) * 1e3);

            // 2. Verify all M_ver = 1 + nd tokens in ONE batched trunk forward pass (saving per-step state snapshots)
            double ver_t0 = pr ? now_s() : 0.0;
            int32_t local_ple_stack[MAX_LOGIT_BATCH * 64];
            std::vector<int32_t> local_ple_vec;
            int32_t* local_ple_ptr = nullptr;
            if (has_ple) {
                const int n_ple = M_ver * cfg.ple_n_heads;
                if (n_ple <= static_cast<int>(sizeof(local_ple_stack) / sizeof(local_ple_stack[0]))) {
                    local_ple_ptr = local_ple_stack;
                } else {
                    local_ple_vec.resize(static_cast<size_t>(n_ple));
                    local_ple_ptr = local_ple_vec.data();
                }
                compute_ple_rows_window(pos0, ver_toks, M_ver, local_ple_ptr);
            }
            run_trunk_layers_rank(r, ver_toks, M_ver, pos0, /*save_snaps=*/true,
                                  local_ple_ptr, /*ple_already_prefetched=*/false);

            int32_t pred_toks[MAX_MTP_DRAFT + 1]{};
            run_lm_head_argmax_rank(r, /*use_mtp_res=*/false, 0, M_ver, pred_toks);
            if (pr) pr->add_host("mtp_verify", (now_s() - ver_t0) * 1e3);

            // 3. Deterministic greedy target verification on every rank (identical pred_toks & ver_toks, 0 extra barrier!)
            int k_accept = 1;
            int out_len = 1;
            for (int j = 0; j < nd; ++j) {
                if (is_stop_tok(pred_toks[j]) || out_len >= max_new) break;
                if (pred_toks[j] == ver_toks[j + 1]) {
                    ++k_accept;
                    ++out_len;
                } else {
                    break;
                }
            }
            if (r == 0) {
                out_tokens.clear();
                out_tokens.push_back(pred_toks[0]);
                for (int j = 0; j < k_accept - 1; ++j) out_tokens.push_back(pred_toks[j + 1]);
                if (out_drafted) *out_drafted = nd;
                if (out_accepted) *out_accepted = k_accept - 1;
                for (int j = 0; j < M_ver; ++j) final_ver_toks[j] = ver_toks[j];
                final_k_accept = k_accept;
            }

            // 4. Commit or rollback recurrent states & sync Layer-40 MTP KV cache to exact trunk hidden states
            if (k_accept < M_ver) {
                rollback_recurrent_states_rank(r, k_accept - 1);
            }
            {
                auto e = q.memcpy(rk.d_last_h,
                                  rk.d_res_hc + static_cast<size_t>(k_accept - 1) * hc_dim,
                                  static_cast<size_t>(hc_dim) * sizeof(float));
                if (pr) pr->add_event("mtp_snapshot_save", std::move(e), static_cast<double>(hc_dim) * sizeof(float) * 2.0);
            }

            // Slot saved_mtp_pos (= pos0) already ran exact (cur_tok, h_trunk[pos0-1]) in Draft step 0!
            // For k_accept >= 2, overwrite slots pos0+1 .. pos0+k_accept-1 with exact (ver_toks[1..k-1], h_trunk[pos0..pos0+k-2])
            if (k_accept >= 2) {
                double rs_t0 = pr ? now_s() : 0.0;
                const int n_sync = k_accept - 1;
                {
                    auto e = q.memcpy(rk.d_mtp_h_in, rk.d_res_hc,
                                      static_cast<size_t>(n_sync) * hc_dim * sizeof(float));
                    if (pr) pr->add_event("mtp_eh", std::move(e), static_cast<double>(n_sync) * hc_dim * sizeof(float) * 2.0);
                }
                run_mtp_layers_rank(r, ver_toks + 1, n_sync, pos0 + 1, /*compute_last_logit=*/false, nullptr);
                if (pr) pr->add_host("mtp_resync", (now_s() - rs_t0) * 1e3);
            }
        });

        cur_pos = pos0 + final_k_accept;
        mtp_pos = cur_pos;
        token_history.resize(static_cast<size_t>(cur_pos));
        for (int i = 0; i < final_k_accept; ++i) {
            token_history[static_cast<size_t>(pos0 + i)] = final_ver_toks[i];
        }

        if (own_prof) {
            for (int r = 0; r < tp; ++r) devs[r].q.wait();
            active_prof->collect((now_s() - step_t0) * 1e3, static_cast<int>(out_tokens.size()));
            active_prof = nullptr;
        }
    }
};

} // namespace b70
