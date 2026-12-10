#pragma once
// models/qwen35_mtp.hpp — Wave-12C: official Qwen3.5 / 3.8 `blk.N.nextn` MTP drafter (e.g. mtp-Qwen3.8-27B-Q8_0.gguf).
//
// Math (vLLM qwen3_5_mtp.py / llama.cpp nextn, same as Qwen4Graph blk.40 with hc = 1):
//   x   = eh_proj( [ enorm(emb(tok)) , hnorm(h) ] )          concat order: embedding first, hidden second
//   x  += attn_output( sigmoid(gate) * attn(q, k, v) )         gated full attention, Q+gate merged (2 * H * HD rows),
//                                                              q/k head RMSNorm, the target's partial RoPE, own KV
//   x  += ffn_down( silu(ffn_gate(n)) * ffn_up(n) ),  n = post_attention_norm(x)
//   h'  = shared_head_norm(x);  draft = argmax(lm_head(h'))  (the TARGET's lm_head; h' feeds the next draft)
// h for the first draft is the target's post-output_norm row (vLLM passes the target model's normed hidden states).
// The drafter lives on TP rank 0 only and reuses the target's token embedding and lm_head (rank 0 holds both in full
// for TP = 1 and TP = 2), so only blk.N is uploaded. Its 1-layer KV cache is FP16 and indexed like Qwen4Graph's
// blk.40: position p holds (tok[p], h[p-1]) with h[-1] = 0. Drafts never change the target's output: every committed
// token is the target's own argmax / Philox draw, so the drafter only sets the acceptance rate.

#include "model_graph.hpp"
#include "../../../shared/device.hpp"
#include "../../../shared/xe2_gemv.hpp"
#include "../../../shared/xe2_ops.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

namespace b70 {

struct Qwen35MtpTargetInfo {
    int n_embd = 0, n_ff = 0, n_heads = 0, n_kv_heads = 0, head_dim = 0, rope_dim = 0, vocab = 0, max_ctx = 0;
    int n_trunk = 0;           // the nextn block is blk.<n_trunk>
    float rope_theta = 0.0f, rms_eps = 0.0f;
};

class Qwen35Mtp {
public:
    static constexpr int MAX_DRAFT = 4;
    static constexpr int MAX_ROWS = 64;   // resync sub-chunk (prefill rows are fed in pieces of <= 64)

    Qwen35MtpTargetInfo t;
    std::string path;
    float* enorm = nullptr;
    float* hnorm = nullptr;
    float* head_norm = nullptr;
    float* attn_norm = nullptr;
    float* ffn_norm = nullptr;
    float* q_norm = nullptr;
    float* k_norm = nullptr;
    DevWeight eh_proj, wq, wk, wv, wo, wgate, wup, wdown;
    sycl::half* k_f16 = nullptr;
    sycl::half* v_f16 = nullptr;

    // Scratch (MAX_ROWS rows). d_h = the h row for the next draft; d_hrows = target post-norm rows for a resync.
    int32_t* d_tok = nullptr;
    int32_t* d_argmax = nullptr;
    float *d_emb = nullptr, *d_cat = nullptr, *d_x = nullptr, *d_norm = nullptr;
    float *d_qfull = nullptr, *d_q = nullptr, *d_qgate = nullptr, *d_k = nullptr, *d_v = nullptr, *d_attn = nullptr;
    float *d_gate = nullptr, *d_up = nullptr, *d_act = nullptr, *d_logits = nullptr;
    float* d_h = nullptr;
    float* d_hin = nullptr;    // [MAX_ROWS, E] shifted h input for a resync
    size_t vram_bytes = 0;
    bool kv_only_resync = false;

    [[noreturn]] static void fail(const std::string& what) {
        throw std::invalid_argument("qwen35 MTP drafter: " + what);
    }

    Qwen35Mtp(DeviceContext& dev, const std::string& gguf_path, const Qwen35MtpTargetInfo& tgt) : t(tgt), path(gguf_path) {
        // Opt in until native FP16 KV and proposal-ID parity are validated.
        const char* kv_only = std::getenv("B70_QWEN35_MTP_KV_ONLY_RESYNC");
        kv_only_resync = kv_only && kv_only[0] == '1' && kv_only[1] == '\0';
        GGUFFile g(gguf_path, GGUFFile::SingleFileOnly{});
        const std::string pre = "blk." + std::to_string(t.n_trunk) + ".";
        const int E = t.n_embd, qd = t.n_heads * t.head_dim, kvd = t.n_kv_heads * t.head_dim;
        auto need = [&](const std::string& name, int ne0, int ne1) -> const TensorInfo& {
            const TensorInfo* ti = g.find(pre + name);
            if (!ti) fail("missing tensor " + pre + name + " (is this the MTP GGUF for this target?)");
            const bool ok = ne1 ? (ti->n_dims == 2 && ti->ne[0] == static_cast<uint64_t>(ne0) && ti->ne[1] == static_cast<uint64_t>(ne1))
                                : (ti->n_dims == 1 && ti->ne[0] == static_cast<uint64_t>(ne0));
            if (!ok) fail("tensor " + pre + name + " has unexpected shape");
            return *ti;
        };
        const TensorInfo& en = need("nextn.enorm.weight", E, 0);
        const TensorInfo& hn = need("nextn.hnorm.weight", E, 0);
        const TensorInfo& sh = need("nextn.shared_head_norm.weight", E, 0);
        const TensorInfo& eh = need("nextn.eh_proj.weight", 2 * E, E);
        const TensorInfo& an = need("attn_norm.weight", E, 0);
        const TensorInfo& fn = need("post_attention_norm.weight", E, 0);
        const TensorInfo& q = need("attn_q.weight", E, 2 * qd);   // Q + gate merged, like the trunk's full-attn layers
        const TensorInfo& k = need("attn_k.weight", E, kvd);
        const TensorInfo& v = need("attn_v.weight", E, kvd);
        const TensorInfo& o = need("attn_output.weight", qd, E);
        const TensorInfo& gt = need("ffn_gate.weight", E, t.n_ff);
        const TensorInfo& up = need("ffn_up.weight", E, t.n_ff);
        const TensorInfo& dn = need("ffn_down.weight", t.n_ff, E);
        const TensorInfo* qn = g.find(pre + "attn_q_norm.weight");
        const TensorInfo* kn = g.find(pre + "attn_k_norm.weight");
        if (qn && (qn->n_dims != 1 || qn->ne[0] != static_cast<uint64_t>(t.head_dim))) fail("attn_q_norm shape");
        if (kn && (kn->n_dims != 1 || kn->ne[0] != static_cast<uint64_t>(t.head_dim))) fail("attn_k_norm shape");

        const size_t before = dev.total_vram_bytes;
        std::vector<uint8_t> stage(16u * 1024u * 1024u);
        const MappedFile* mf = &g.file;
        // Skipped on purpose: token_embd.weight / output.weight / output_norm.weight (the target's copies are used).
        enorm = dev.upload_f32(en);
        hnorm = dev.upload_f32(hn);
        head_norm = dev.upload_f32(sh);
        attn_norm = dev.upload_f32(an);
        ffn_norm = dev.upload_f32(fn);
        if (qn) q_norm = dev.upload_f32(*qn);
        if (kn) k_norm = dev.upload_f32(*kn);
        eh_proj = dev.upload_weight(eh, stage, mf);
        wq = dev.upload_weight(q, stage, mf);
        wk = dev.upload_weight(k, stage, mf);
        wv = dev.upload_weight(v, stage, mf);
        wo = dev.upload_weight(o, stage, mf);
        wgate = dev.upload_weight(gt, stage, mf);
        wup = dev.upload_weight(up, stage, mf);
        wdown = dev.upload_weight(dn, stage, mf);

        const size_t kv_elems = static_cast<size_t>(t.max_ctx) * static_cast<size_t>(kvd);
        k_f16 = dev.alloc_dev<sycl::half>(kv_elems);
        v_f16 = dev.alloc_dev<sycl::half>(kv_elems);
        const size_t R = MAX_ROWS;
        d_tok = dev.alloc_dev<int32_t>(R);
        d_argmax = dev.alloc_dev<int32_t>(1);
        d_emb = dev.alloc_dev<float>(R * E);
        d_cat = dev.alloc_dev<float>(R * 2 * E);
        d_x = dev.alloc_dev<float>(R * E);
        d_norm = dev.alloc_dev<float>(R * E);
        d_qfull = dev.alloc_dev<float>(R * 2 * qd);
        d_q = dev.alloc_dev<float>(R * qd);
        d_qgate = dev.alloc_dev<float>(R * qd);
        d_k = dev.alloc_dev<float>(R * kvd);
        d_v = dev.alloc_dev<float>(R * kvd);
        d_attn = dev.alloc_dev<float>(R * qd);
        d_gate = dev.alloc_dev<float>(R * t.n_ff);
        d_up = dev.alloc_dev<float>(R * t.n_ff);
        d_act = dev.alloc_dev<float>(R * t.n_ff);
        d_logits = dev.alloc_dev<float>(static_cast<size_t>(t.vocab));
        d_h = dev.alloc_dev<float>(static_cast<size_t>(E));
        d_hin = dev.alloc_dev<float>(R * E);
        dev.q.memset(d_h, 0, static_cast<size_t>(E) * sizeof(float));
        dev.q.wait_and_throw();
        vram_bytes = dev.total_vram_bytes - before;
    }

    void reset(sycl::queue& q) { q.memset(d_h, 0, static_cast<size_t>(t.n_embd) * sizeof(float)); }

    // The nextn block on M <= MAX_ROWS rows at drafter positions [pos0, pos0 + M): tokens are already in d_tok,
    // h rows at h_in ([M, E]). Always writes K/V; only the proposal path needs the block output in d_x.
    void run_block(sycl::queue& q, const DevWeight& tok_embd, const float* h_in, int M, int pos0, bool kv_only = false) {
        if (M <= 0 || M > MAX_ROWS) throw std::runtime_error("qwen35 MTP: bad row count");
        if (pos0 < 0 || pos0 + M > t.max_ctx) throw std::runtime_error("qwen35 MTP: position outside the KV cache");
        const int E = t.n_embd, qd = t.n_heads * t.head_dim, kvd = t.n_kv_heads * t.head_dim;
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(t.head_dim));
        launch_embed_lookup(q, tok_embd.type, tok_embd.ptr, d_tok, d_emb, M, E, 1.0f);
        launch_mtp_eh_concat(q, d_emb, h_in, enorm, hnorm, d_cat, M, 1, E, t.rms_eps);
        launch_gemm(q, eh_proj.type, eh_proj.ptr, d_cat, d_x, E, 2 * E, M);

        launch_rmsnorm(q, d_x, attn_norm, d_norm, M, E, t.rms_eps);
        if (!kv_only) {
            launch_gemm(q, wq.type, wq.ptr, d_norm, d_qfull, 2 * qd, E, M);
            launch_split_q_gate(q, d_qfull, d_q, d_qgate, M, t.n_heads, t.head_dim);
        }
        launch_gemm(q, wk.type, wk.ptr, d_norm, d_k, kvd, E, M);
        launch_gemm(q, wv.type, wv.ptr, d_norm, d_v, kvd, E, M);
        if (!kv_only && q_norm) launch_head_rmsnorm(q, d_q, q_norm, M, t.n_heads, t.head_dim, t.rms_eps);
        if (k_norm) launch_head_rmsnorm(q, d_k, k_norm, M, t.n_kv_heads, t.head_dim, t.rms_eps);
        if (!kv_only) launch_rope(q, d_q, M, t.n_heads, t.head_dim, t.rope_dim, pos0, t.rope_theta, true, nullptr);
        launch_rope(q, d_k, M, t.n_kv_heads, t.head_dim, t.rope_dim, pos0, t.rope_theta, true, nullptr);
        launch_kv_write_f16(q, d_k, d_v, k_f16, v_f16, M, pos0, t.n_kv_heads, t.head_dim);
        if (kv_only) return;
        launch_gqa_attn_impl<false>(q, d_q, k_f16, v_f16, nullptr, nullptr, nullptr, nullptr, d_attn, M, pos0,
                                    t.n_heads, t.n_kv_heads, t.head_dim, attn_scale, 0);
        launch_mul_sigmoid_gate(q, d_attn, d_qgate, static_cast<size_t>(M) * qd);
        launch_gemm(q, wo.type, wo.ptr, d_attn, d_x, E, qd, M, nullptr, true);

        launch_rmsnorm(q, d_x, ffn_norm, d_norm, M, E, t.rms_eps);
        launch_gemm(q, wgate.type, wgate.ptr, d_norm, d_gate, t.n_ff, E, M);
        launch_gemm(q, wup.type, wup.ptr, d_norm, d_up, t.n_ff, E, M);
        launch_swiglu(q, d_gate, d_up, d_act, M, t.n_ff, false);
        launch_gemm(q, wdown.type, wdown.ptr, d_act, d_x, E, t.n_ff, M, nullptr, true);
    }

    // Write drafter K/V for target rows [pos0, pos0 + M): tokens[i] paired with h[pos0 + i - 1], where row -1 is d_h
    // (the previous committed row) and rows >= 0 come from hrows ([M, E] target post-norm rows). Leaves d_h = hrows[M-1].
    void resync(sycl::queue& q, const DevWeight& tok_embd, const int32_t* tokens, const float* hrows, int M, int pos0) {
        const size_t E = static_cast<size_t>(t.n_embd);
        for (int done = 0; done < M;) {
            const int sub = std::min(MAX_ROWS, M - done);
            q.memcpy(d_tok, tokens + done, sizeof(int32_t) * static_cast<size_t>(sub));
            q.memcpy(d_hin, done == 0 ? d_h : hrows + static_cast<size_t>(done - 1) * E, E * sizeof(float));
            if (sub > 1) q.memcpy(d_hin + E, hrows + static_cast<size_t>(done) * E, static_cast<size_t>(sub - 1) * E * sizeof(float));
            run_block(q, tok_embd, d_hin, sub, pos0 + done, kv_only_resync);
            done += sub;
        }
        q.memcpy(d_h, hrows + static_cast<size_t>(M - 1) * E, E * sizeof(float));
        q.wait_and_throw();   // `tokens` is host memory owned by the caller
    }

    // Greedy chain of k drafts from cur_tok at target position P (d_h = target row P-1). Drafter K/V rows
    // [P, P + k) are written speculatively; the caller's resync overwrites the committed ones with target h rows.
    void draft(sycl::queue& q, const DevWeight& tok_embd, const DevWeight& lm_head, int32_t cur_tok, int P, int k,
               int32_t* out) {
        const size_t E = static_cast<size_t>(t.n_embd);
        int32_t tok = cur_tok;
        q.memcpy(d_hin, d_h, E * sizeof(float));
        for (int i = 0; i < k; ++i) {
            q.memcpy(d_tok, &tok, sizeof(int32_t));
            run_block(q, tok_embd, d_hin, 1, P + i);
            launch_rmsnorm(q, d_x, head_norm, d_hin, 1, t.n_embd, t.rms_eps);   // h' feeds the next draft
            launch_gemm(q, lm_head.type, lm_head.ptr, d_hin, d_logits, t.vocab, t.n_embd, 1);
            launch_argmax(q, d_logits, t.vocab, d_argmax);
            q.memcpy(&tok, d_argmax, sizeof(int32_t));
            q.wait_and_throw();
            out[i] = tok;
        }
    }
};

} // namespace b70
