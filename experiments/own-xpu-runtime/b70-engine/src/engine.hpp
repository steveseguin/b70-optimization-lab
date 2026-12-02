#pragma once
// engine.hpp — Universal Xe2 Multi-Architecture SYCL Engine (llama, qwen2, qwen3, phi3)
// Supports BOTH Lossless FP16 KV (--kv f16) AND Balanced Q8_0 KV (--kv q8).

#include "gguf.hpp"
#include "ops_kernels.hpp"
#include "quant_kernels.hpp"

#include <sycl/sycl.hpp>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace b70 {

struct DevWeight {
    uint8_t* ptr = nullptr;
    uint32_t type = 0;
    int N = 0; // out rows (ne[1])
    int K = 0; // in cols  (ne[0])
    size_t nbytes = 0;
};

struct LayerWeights {
    float* attn_norm = nullptr;
    float* ffn_norm = nullptr;

    // Attention projections (either separate Q/K/V or Phi-3 fused QKV)
    bool fused_qkv = false;
    DevWeight wqkv;
    DevWeight wq, wk, wv, wo;
    float* bq = nullptr;
    float* bk = nullptr;
    float* bv = nullptr;
    float* q_norm = nullptr;
    float* k_norm = nullptr;

    // FFN projections (either separate gate/up or Phi-3 fused gate+up in ffn_up)
    bool fused_ffn = false;
    DevWeight wgate, wup, wdown;

    // KV Cache (FP16 if !q8_kv, Q8_0 if q8_kv)
    sycl::half* k_f16 = nullptr;
    sycl::half* v_f16 = nullptr;
    int8_t*     k_q8  = nullptr;
    sycl::half* k_sc  = nullptr;
    int8_t*     v_q8  = nullptr;
    sycl::half* v_sc  = nullptr;
};

class UniversalEngine {
public:
    ModelConfig cfg;
    int card_idx = 0;
    int max_ctx = 8192;
    bool q8_kv = false;
    int cur_pos = 0;
    size_t total_vram_bytes = 0;

    sycl::queue q;
    DevWeight tok_embd;
    DevWeight lm_head;
    bool tied_lm_head = false;
    float* output_norm = nullptr;
    float* rope_factors = nullptr;
    std::vector<LayerWeights> layers;

    // Reusable activation scratch buffers (sized for MAX_BATCH prefill tokens)
    static constexpr int MAX_BATCH = 32;
    int32_t* d_tokens = nullptr;
    int32_t* d_argmax = nullptr;
    float* d_x = nullptr;       // [MAX_BATCH, n_embd]
    float* d_norm = nullptr;    // [MAX_BATCH, n_embd]
    float* d_qkv = nullptr;     // [MAX_BATCH, q_dim + 2*kv_dim] (if fused_qkv)
    float* d_q = nullptr;       // [MAX_BATCH, q_dim]
    float* d_k = nullptr;       // [MAX_BATCH, kv_dim]
    float* d_v = nullptr;       // [MAX_BATCH, kv_dim]
    float* d_attn = nullptr;    // [MAX_BATCH, q_dim]
    float* d_gate = nullptr;    // [MAX_BATCH, 2*n_ff] (holds gate or fused gate+up)
    float* d_up = nullptr;      // [MAX_BATCH, n_ff]
    float* d_act = nullptr;     // [MAX_BATCH, n_ff]
    float* d_logits = nullptr;  // [vocab_size]

    UniversalEngine(const std::string& gguf_path, int card, int ctx_limit, bool use_q8_kv)
        : card_idx(card), q8_kv(use_q8_kv) {
        auto t0 = std::chrono::steady_clock::now();
        GGUFFile gguf(gguf_path);
        cfg = gguf.cfg;
        if (cfg.arch != "llama" && cfg.arch != "qwen2" && cfg.arch != "qwen3" && cfg.arch != "phi3") {
            throw std::runtime_error("Unsupported architecture for b70_engine: " + cfg.arch);
        }
        max_ctx = std::min(ctx_limit > 0 ? ctx_limit : 8192, cfg.max_ctx_train);
        if (q8_kv && (cfg.head_dim % 32 != 0)) {
            throw std::runtime_error("Q8 KV cache requires head_dim divisible by 32");
        }

        // Select Intel GPU by card index
        std::vector<sycl::device> gpus;
        for (const auto& d : sycl::device::get_devices(sycl::info::device_type::gpu)) {
            if (d.get_backend() == sycl::backend::ext_oneapi_level_zero) gpus.push_back(d);
        }
        if (gpus.empty()) gpus = sycl::device::get_devices(sycl::info::device_type::gpu);
        if (card_idx < 0 || card_idx >= static_cast<int>(gpus.size())) {
            throw std::runtime_error("Invalid GPU card index " + std::to_string(card_idx) +
                                     " (found " + std::to_string(gpus.size()) + " GPUs)");
        }
        q = sycl::queue(gpus[card_idx], sycl::property::queue::in_order{});

        // Upload weights using bounded 16 MiB host staging buffer + page-cache release
        const MappedFile* mf_ref = &gguf.file;
        stage_buf_.resize(16u * 1024u * 1024u);
        cur_mf_ = mf_ref;

        tok_embd = upload_weight(gguf.require("token_embd.weight"));
        output_norm = upload_f32(gguf.require("output_norm.weight"));
        if (const TensorInfo* out_w = gguf.find("output.weight")) {
            lm_head = upload_weight(*out_w);
            tied_lm_head = false;
        } else {
            lm_head = tok_embd;
            tied_lm_head = true;
        }

        // Optional LongRoPE factors (Phi-4-mini)
        if (max_ctx > cfg.orig_ctx_len) {
            if (const TensorInfo* rl = gguf.find("rope_factors_long.weight")) {
                rope_factors = upload_f32(*rl);
            }
        } else {
            if (const TensorInfo* rs = gguf.find("rope_factors_short.weight")) {
                rope_factors = upload_f32(*rs);
            }
        }

        const int kv_dim = cfg.n_kv_heads * cfg.head_dim;
        const int kv_blks = kv_dim / 32;
        bool any_fused_qkv = false;

        layers.resize(cfg.n_layers);
        for (int l = 0; l < cfg.n_layers; ++l) {
            auto& lw = layers[l];
            std::string pre = "blk." + std::to_string(l) + ".";
            lw.attn_norm = upload_f32(gguf.require(pre + "attn_norm.weight"));
            lw.ffn_norm  = upload_f32(gguf.require(pre + "ffn_norm.weight"));

            if (const TensorInfo* qkv_t = gguf.find(pre + "attn_qkv.weight")) {
                lw.fused_qkv = true;
                any_fused_qkv = true;
                lw.wqkv = upload_weight(*qkv_t);
            } else {
                lw.wq = upload_weight(gguf.require(pre + "attn_q.weight"));
                lw.wk = upload_weight(gguf.require(pre + "attn_k.weight"));
                lw.wv = upload_weight(gguf.require(pre + "attn_v.weight"));
                if (const TensorInfo* bq = gguf.find(pre + "attn_q.bias")) lw.bq = upload_f32(*bq);
                if (const TensorInfo* bk = gguf.find(pre + "attn_k.bias")) lw.bk = upload_f32(*bk);
                if (const TensorInfo* bv = gguf.find(pre + "attn_v.bias")) lw.bv = upload_f32(*bv);
            }
            lw.wo = upload_weight(gguf.require(pre + "attn_output.weight"));
            if (const TensorInfo* qn = gguf.find(pre + "attn_q_norm.weight")) lw.q_norm = upload_f32(*qn);
            if (const TensorInfo* kn = gguf.find(pre + "attn_k_norm.weight")) lw.k_norm = upload_f32(*kn);

            if (const TensorInfo* wg = gguf.find(pre + "ffn_gate.weight")) {
                lw.fused_ffn = false;
                lw.wgate = upload_weight(*wg);
                lw.wup   = upload_weight(gguf.require(pre + "ffn_up.weight"));
            } else {
                lw.fused_ffn = true;
                lw.wup = upload_weight(gguf.require(pre + "ffn_up.weight"));
            }
            lw.wdown = upload_weight(gguf.require(pre + "ffn_down.weight"));

            // Allocate per-layer KV cache
            size_t kv_elems = static_cast<size_t>(max_ctx) * kv_dim;
            if (!q8_kv) {
                lw.k_f16 = alloc_dev<sycl::half>(kv_elems);
                lw.v_f16 = alloc_dev<sycl::half>(kv_elems);
            } else {
                size_t sc_elems = static_cast<size_t>(max_ctx) * kv_blks;
                lw.k_q8 = alloc_dev<int8_t>(kv_elems);
                lw.k_sc = alloc_dev<sycl::half>(sc_elems);
                lw.v_q8 = alloc_dev<int8_t>(kv_elems);
                lw.v_sc = alloc_dev<sycl::half>(sc_elems);
            }
            q.wait(); // keep host staging footprint bounded on 16 GB systems
        }

        // Allocate activation scratch buffers
        const int q_dim = cfg.n_heads * cfg.head_dim;
        d_tokens = alloc_dev<int32_t>(MAX_BATCH);
        d_argmax = alloc_dev<int32_t>(1);
        d_x      = alloc_dev<float>(static_cast<size_t>(MAX_BATCH) * cfg.n_embd);
        d_norm   = alloc_dev<float>(static_cast<size_t>(MAX_BATCH) * cfg.n_embd);
        if (any_fused_qkv) d_qkv = alloc_dev<float>(static_cast<size_t>(MAX_BATCH) * (q_dim + 2 * kv_dim));
        d_q      = alloc_dev<float>(static_cast<size_t>(MAX_BATCH) * q_dim);
        d_k      = alloc_dev<float>(static_cast<size_t>(MAX_BATCH) * kv_dim);
        d_v      = alloc_dev<float>(static_cast<size_t>(MAX_BATCH) * kv_dim);
        d_attn   = alloc_dev<float>(static_cast<size_t>(MAX_BATCH) * q_dim);
        d_gate   = alloc_dev<float>(static_cast<size_t>(MAX_BATCH) * (2 * cfg.n_ff));
        d_up     = alloc_dev<float>(static_cast<size_t>(MAX_BATCH) * cfg.n_ff);
        d_act    = alloc_dev<float>(static_cast<size_t>(MAX_BATCH) * cfg.n_ff);
        d_logits = alloc_dev<float>(cfg.vocab_size);
        q.wait();
        stage_buf_.clear();
        stage_buf_.shrink_to_fit();
        cur_mf_ = nullptr;

        auto t1 = std::chrono::steady_clock::now();
        double load_s = std::chrono::duration<double>(t1 - t0).count();
        std::fprintf(
            stderr,
            "[b70_engine] Loaded %s (arch=%s, L=%d, E=%d, FF=%d, H=%d/%d, HD=%d, V=%d) on card %d | "
            "ctx=%d kv=%s | VRAM=%.2f GiB | %.2fs\n",
            cfg.name.c_str(), cfg.arch.c_str(), cfg.n_layers, cfg.n_embd, cfg.n_ff,
            cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, cfg.vocab_size, card_idx,
            max_ctx, q8_kv ? "q8_0 (balanced)" : "f16 (lossless)",
            static_cast<double>(total_vram_bytes) / (1024.0 * 1024.0 * 1024.0), load_s
        );
    }

    ~UniversalEngine() {
        for (void* p : allocs_) sycl::free(p, q);
    }

    void reset() { cur_pos = 0; }

    // Forward M tokens (M <= MAX_BATCH) starting at cur_pos; if compute_logits, returns greedy next token for last token.
    int32_t forward_chunk(const int32_t* tokens, int M, bool compute_logits) {
        if (M <= 0 || M > MAX_BATCH) throw std::runtime_error("Invalid chunk size");
        if (cur_pos + M > max_ctx) throw std::runtime_error("Context limit exceeded (" + std::to_string(max_ctx) + ")");

        const int q_dim = cfg.n_heads * cfg.head_dim;
        const int kv_dim = cfg.n_kv_heads * cfg.head_dim;
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(cfg.head_dim));

        q.memcpy(d_tokens, tokens, sizeof(int32_t) * M);
        launch_embed_lookup(q, tok_embd.type, tok_embd.ptr, d_tokens, d_x, M, cfg.n_embd);

        for (int l = 0; l < cfg.n_layers; ++l) {
            const auto& lw = layers[l];
            launch_rmsnorm(q, d_x, lw.attn_norm, d_norm, M, cfg.n_embd, cfg.rms_eps);

            if (lw.fused_qkv) {
                launch_gemm(q, lw.wqkv.type, lw.wqkv.ptr, d_norm, d_qkv, q_dim + 2 * kv_dim, cfg.n_embd, M);
                launch_split_qkv(q, d_qkv, d_q, d_k, d_v, M, q_dim, kv_dim);
            } else {
                launch_gemm(q, lw.wq.type, lw.wq.ptr, d_norm, d_q, q_dim,  cfg.n_embd, M, lw.bq);
                launch_gemm(q, lw.wk.type, lw.wk.ptr, d_norm, d_k, kv_dim, cfg.n_embd, M, lw.bk);
                launch_gemm(q, lw.wv.type, lw.wv.ptr, d_norm, d_v, kv_dim, cfg.n_embd, M, lw.bv);
            }

            if (lw.q_norm) launch_head_rmsnorm(q, d_q, lw.q_norm, M, cfg.n_heads, cfg.head_dim, cfg.rms_eps);
            if (lw.k_norm) launch_head_rmsnorm(q, d_k, lw.k_norm, M, cfg.n_kv_heads, cfg.head_dim, cfg.rms_eps);

            launch_rope(q, d_q, M, cfg.n_heads,    cfg.head_dim, cfg.rope_dim, cur_pos, cfg.rope_theta, cfg.rope_neox, rope_factors);
            launch_rope(q, d_k, M, cfg.n_kv_heads, cfg.head_dim, cfg.rope_dim, cur_pos, cfg.rope_theta, cfg.rope_neox, rope_factors);

            if (!q8_kv) {
                launch_kv_write_f16(q, d_k, d_v, lw.k_f16, lw.v_f16, M, cur_pos, cfg.n_kv_heads, cfg.head_dim);
                launch_gqa_attn_impl<false>(
                    q, d_q, lw.k_f16, lw.v_f16, nullptr, nullptr, nullptr, nullptr,
                    d_attn, M, cur_pos, cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, attn_scale
                );
            } else {
                launch_kv_write_q8(q, d_k, d_v, lw.k_q8, lw.k_sc, lw.v_q8, lw.v_sc, M, cur_pos, cfg.n_kv_heads, cfg.head_dim);
                launch_gqa_attn_impl<true>(
                    q, d_q, nullptr, nullptr, lw.k_q8, lw.k_sc, lw.v_q8, lw.v_sc,
                    d_attn, M, cur_pos, cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, attn_scale
                );
            }

            // O projection + residual into d_x
            launch_gemm(q, lw.wo.type, lw.wo.ptr, d_attn, d_x, cfg.n_embd, q_dim, M, nullptr, true);

            // FFN block
            launch_rmsnorm(q, d_x, lw.ffn_norm, d_norm, M, cfg.n_embd, cfg.rms_eps);
            if (lw.fused_ffn) {
                launch_gemm(q, lw.wup.type, lw.wup.ptr, d_norm, d_gate, 2 * cfg.n_ff, cfg.n_embd, M);
                launch_swiglu(q, d_gate, nullptr, d_act, M, cfg.n_ff, true);
            } else {
                launch_gemm(q, lw.wgate.type, lw.wgate.ptr, d_norm, d_gate, cfg.n_ff, cfg.n_embd, M);
                launch_gemm(q, lw.wup.type,   lw.wup.ptr,   d_norm, d_up,   cfg.n_ff, cfg.n_embd, M);
                launch_swiglu(q, d_gate, d_up, d_act, M, cfg.n_ff, false);
            }
            launch_gemm(q, lw.wdown.type, lw.wdown.ptr, d_act, d_x, cfg.n_embd, cfg.n_ff, M, nullptr, true);
        }

        cur_pos += M;
        if (!compute_logits) return -1;

        const float* last_x = d_x + static_cast<size_t>(M - 1) * cfg.n_embd;
        launch_rmsnorm(q, last_x, output_norm, d_norm, 1, cfg.n_embd, cfg.rms_eps);
        launch_gemm(q, lm_head.type, lm_head.ptr, d_norm, d_logits, cfg.vocab_size, cfg.n_embd, 1);
        launch_argmax(q, d_logits, cfg.vocab_size, d_argmax);
        int32_t next_tok = 0;
        q.memcpy(&next_tok, d_argmax, sizeof(int32_t)).wait();
        return next_tok;
    }

    int32_t prefill(const std::vector<int32_t>& toks) {
        if (toks.empty()) return -1;
        size_t off = 0;
        int32_t next_tok = -1;
        while (off < toks.size()) {
            int chunk = static_cast<int>(std::min<size_t>(MAX_BATCH, toks.size() - off));
            bool is_last = (off + chunk == toks.size());
            next_tok = forward_chunk(toks.data() + off, chunk, is_last);
            off += chunk;
        }
        return next_tok;
    }

    int32_t decode_step(int32_t tok) {
        return forward_chunk(&tok, 1, true);
    }

private:
    std::vector<void*> allocs_;
    std::vector<uint8_t> stage_buf_;
    const MappedFile* cur_mf_ = nullptr;

    template <typename T>
    T* alloc_dev(size_t count) {
        size_t bytes = count * sizeof(T);
        T* p = sycl::malloc_device<T>(count, q);
        if (!p) {
            throw std::runtime_error(
                "sycl::malloc_device OOM (" + std::to_string(bytes) + " bytes; total_vram_so_far=" +
                std::to_string(total_vram_bytes / (1024u * 1024u)) + " MiB)"
            );
        }
        allocs_.push_back(p);
        total_vram_bytes += bytes;
        return p;
    }

    DevWeight upload_weight(const TensorInfo& ti) {
        DevWeight w;
        w.type = ti.type;
        w.K = static_cast<int>(ti.ne[0]);
        w.N = static_cast<int>(ti.ne[1]);
        w.nbytes = ti.nbytes;
        w.ptr = alloc_dev<uint8_t>(ti.nbytes);
        const size_t chunk_max = stage_buf_.empty() ? (16u * 1024u * 1024u) : stage_buf_.size();
        size_t off = 0;
        while (off < ti.nbytes) {
            size_t n = std::min(chunk_max, ti.nbytes - off);
            std::memcpy(stage_buf_.data(), ti.host_ptr + off, n);
            q.memcpy(w.ptr + off, stage_buf_.data(), n).wait();
            if (cur_mf_) cur_mf_->release_pages(ti.host_ptr + off, n);
            off += n;
        }
        return w;
    }

    float* upload_f32(const TensorInfo& ti) {
        size_t count = static_cast<size_t>(ti.ne[0] * ti.ne[1]);
        float* p = alloc_dev<float>(count);
        if (ti.type == GGML_F32) {
            q.memcpy(p, ti.host_ptr, count * sizeof(float)).wait();
        } else if (ti.type == GGML_F16) {
            std::vector<float> tmp(count);
            for (size_t i = 0; i < count; ++i) {
                uint16_t h = static_cast<uint16_t>(ti.host_ptr[2 * i]) | (static_cast<uint16_t>(ti.host_ptr[2 * i + 1]) << 8);
                tmp[i] = static_cast<float>(sycl::bit_cast<sycl::half>(h));
            }
            q.memcpy(p, tmp.data(), count * sizeof(float)).wait();
        } else {
            throw std::runtime_error("Expected F32/F16 vector tensor: " + ti.name);
        }
        return p;
    }
};

} // namespace b70
