#pragma once
// models/gemma4_mtp.hpp — Official Gemma-4 "gemma4-assistant" MTP drafter (e.g. gemma-4-26B-A4B-it-Q4_0-MTP.gguf /
// F16-MTP.gguf) for Gemma4Graph. Wave-12A Track A.
//
// Math follows llama.cpp src/models/gemma4-assistant.cpp + common/speculative.cpp (shared-memory branch) exactly:
//   x0   = target.token_embd[tok] * sqrt(n_embd_target)                      (target embedding, target scale)
//   xh   = concat(x0, h)                    [2 * n_embd_target]              (embedding FIRST, then h)
//   x    = nextn.pre_projection @ xh        [n_embd = 1024]
//   4 x { n = rms(x, attn_norm); q = rms_head(attn_q @ n, attn_q_norm); rope(q, pos = P)
//         a = attn(q, TARGET K/V, scale 1.0)    SWA layers -> target layer n_layer-2, full -> n_layer-1
//         x = x + rms(attn_output @ a, post_attention_norm)
//         x = x + rms(ffn_down @ geglu(ffn_gate @ rms(x, ffn_norm), ffn_up @ ...), post_ffw_norm)
//         x = x * layer_output_scale }
//   n    = rms(x, output_norm)
//   draft token = argmax(assistant token_embd @ n)          (tied head, no softcap; argmax only)
//   h'   = nextn.post_projection @ n        [n_embd_target]   (h for the next draft step)
// h for the FIRST step is the target's post-output_norm hidden row that produced the pending token.
// Every draft step uses the same position P = target cur_pos (the cell the pending token will occupy); the drafter
// writes no K/V and sees target cells [0, P) only (SWA: the last swa_window - 1 of them, like llama's mask at P).

#include "../../../shared/device.hpp"
#include "../../../shared/gguf.hpp"
#include "../../../shared/xe2_gemv.hpp"
#include "../../../shared/xe2_ops.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace b70 {

// Target K/V of one layer as the drafter reads it (static or VMM pointers; FP16 or Q8_0).
struct Gemma4MtpKvView {
    const sycl::half* k_f16 = nullptr;
    const sycl::half* v_f16 = nullptr;
    const int8_t* k_q8 = nullptr;
    const sycl::half* k_sc = nullptr;
    const int8_t* v_q8 = nullptr;
    const sycl::half* v_sc = nullptr;
    int n_kv_heads = 0;
    int head_dim = 0;
    bool is_swa = false;
};

// What the drafter needs to know about the target (validated against the assistant GGUF).
struct Gemma4MtpTargetInfo {
    int n_embd = 0;
    int vocab = 0;
    int swa_window = 0;
    float rms_eps = 1e-6f;
    Gemma4MtpKvView swa_kv;    // target layer n_layer - 2 (resolved through its kv_source)
    Gemma4MtpKvView full_kv;   // target layer n_layer - 1
};

class Gemma4Mtp {
public:
    static constexpr int MAX_DRAFT = 4;      // verify M = 1 + k <= 5 (gemma4_moe_esimd::launch<M> M = 1..5)
    static constexpr int N_LAYERS = 4;

    struct Layer {
        bool is_swa = true;
        int head_dim = 256;
        int rope_dim = 256;
        int n_kv_heads = 8;
        float rope_theta = 10000.0f;
        float* attn_norm = nullptr;
        float* q_norm = nullptr;
        float* post_attn_norm = nullptr;
        float* ffn_norm = nullptr;
        float* post_ffn_norm = nullptr;
        float* out_scale = nullptr;
        DevWeight wq, wo, wgate, wup, wdown;
    };

    int n_embd = 0;          // assistant width (1024)
    int n_embd_tgt = 0;      // target width (2816)
    int n_heads = 0;
    int n_ff = 0;
    int vocab = 0;
    int swa_window = 0;
    float rms_eps = 1e-6f;
    std::string path;
    DevWeight tok_embd;      // tied output head [n_embd x vocab]
    DevWeight pre_proj;      // [2 * n_embd_tgt -> n_embd]
    DevWeight post_proj;     // [n_embd -> n_embd_tgt]
    float* output_norm = nullptr;
    float* rope_freqs = nullptr;
    Layer layers[N_LAYERS];
    Gemma4MtpKvView kv_swa, kv_full;

    // Device scratch (ordinary device allocations through DeviceContext, freed with it).
    int32_t* d_ids = nullptr;   // [0] = pending token, [1..k] = drafted tokens (device-chained, one host read)
    float* d_xh = nullptr;      // [2 * n_embd_tgt]
    float* d_h = nullptr;       // [n_embd_tgt] recurrent h (target row, then post_projection)
    float* d_x = nullptr;
    float* d_norm = nullptr;
    float* d_tmp = nullptr;
    float* d_q = nullptr;
    float* d_attn = nullptr;
    float* d_gate = nullptr;
    float* d_up = nullptr;
    float* d_act = nullptr;
    float* d_logits = nullptr;  // [vocab]
    int32_t h_pending_tok = 0;  // pageable host source for the d_ids[0] upload (kept alive across the step)

    static int64_t meta_int(const GGUFFile& g, const std::string& key, int64_t def) {
        auto it = g.meta_i.find(key);
        if (it != g.meta_i.end()) return it->second;
        auto ia = g.meta_ia.find(key);
        if (ia != g.meta_ia.end() && !ia->second.empty()) return ia->second.front();
        return def;
    }
    static double meta_float(const GGUFFile& g, const std::string& key, double def) {
        auto it = g.meta_f.find(key);
        return it == g.meta_f.end() ? def : it->second;
    }
    static std::vector<int64_t> meta_arr(const GGUFFile& g, const std::string& key) {
        auto ia = g.meta_ia.find(key);
        if (ia != g.meta_ia.end()) return ia->second;
        auto it = g.meta_i.find(key);
        if (it != g.meta_i.end()) return {it->second};
        return {};
    }
    [[noreturn]] static void fail(const std::string& what) {
        throw std::invalid_argument("gemma4-assistant drafter: " + what);
    }

    Gemma4Mtp(DeviceContext& dev, const std::string& gguf_path, const Gemma4MtpTargetInfo& tgt) : path(gguf_path) {
        GGUFFile g(gguf_path, GGUFFile::SingleFileOnly{});
        auto arch_it = g.meta_s.find("general.architecture");
        const std::string arch = arch_it == g.meta_s.end() ? "" : arch_it->second;
        if (arch != "gemma4-assistant") fail("general.architecture is '" + arch + "', expected 'gemma4-assistant'");
        const std::string A = arch + ".";

        const int64_t n_layer = meta_int(g, A + "block_count", -1);
        if (n_layer != N_LAYERS) fail("block_count " + std::to_string(n_layer) + " != 4");
        const int64_t nextn = meta_int(g, A + "nextn_predict_layers", n_layer);
        if (nextn != n_layer) fail("nextn_predict_layers " + std::to_string(nextn) + " != block_count");
        n_embd = static_cast<int>(meta_int(g, A + "embedding_length", -1));
        n_embd_tgt = static_cast<int>(meta_int(g, A + "embedding_length_out", -1));
        n_heads = static_cast<int>(meta_int(g, A + "attention.head_count", -1));
        n_ff = static_cast<int>(meta_int(g, A + "feed_forward_length", -1));
        swa_window = static_cast<int>(meta_int(g, A + "attention.sliding_window", tgt.swa_window));
        rms_eps = static_cast<float>(meta_float(g, A + "attention.layer_norm_rms_epsilon", tgt.rms_eps));
        const int key_len = static_cast<int>(meta_int(g, A + "attention.key_length", 512));
        const int val_len = static_cast<int>(meta_int(g, A + "attention.value_length", key_len));
        const int key_len_swa = static_cast<int>(meta_int(g, A + "attention.key_length_swa", 256));
        const int val_len_swa = static_cast<int>(meta_int(g, A + "attention.value_length_swa", key_len_swa));
        const int rope_dim = static_cast<int>(meta_int(g, A + "rope.dimension_count", key_len));
        const int rope_dim_swa = static_cast<int>(meta_int(g, A + "rope.dimension_count_swa", key_len_swa));
        const float theta = static_cast<float>(meta_float(g, A + "rope.freq_base", 1000000.0));
        const float theta_swa = static_cast<float>(meta_float(g, A + "rope.freq_base_swa", 10000.0));
        const std::vector<int64_t> kv_heads = meta_arr(g, A + "attention.head_count_kv");
        const std::vector<int64_t> swa_pat = meta_arr(g, A + "attention.sliding_window_pattern");

        if (n_embd <= 0 || n_heads <= 0 || n_ff <= 0) fail("missing embedding_length / head_count / feed_forward_length");
        if (n_embd_tgt != tgt.n_embd)
            fail("embedding_length_out " + std::to_string(n_embd_tgt) + " != target n_embd " + std::to_string(tgt.n_embd));
        if (key_len != val_len || key_len_swa != val_len_swa) fail("key_length != value_length");
        if (swa_window != tgt.swa_window)
            fail("sliding_window " + std::to_string(swa_window) + " != target " + std::to_string(tgt.swa_window));

        const TensorInfo& te = g.require("token_embd.weight");
        vocab = static_cast<int>(te.ne[1]);
        if (static_cast<int64_t>(te.ne[0]) != n_embd) fail("token_embd width != embedding_length");
        if (vocab != tgt.vocab) fail("vocab " + std::to_string(vocab) + " != target vocab " + std::to_string(tgt.vocab));
        const TensorInfo& pre = g.require("nextn.pre_projection.weight");
        if (pre.ne[0] != static_cast<uint64_t>(2 * n_embd_tgt) || pre.ne[1] != static_cast<uint64_t>(n_embd))
            fail("nextn.pre_projection.weight shape != [2 * n_embd_out, n_embd]");
        const TensorInfo& post = g.require("nextn.post_projection.weight");
        if (post.ne[0] != static_cast<uint64_t>(n_embd) || post.ne[1] != static_cast<uint64_t>(n_embd_tgt))
            fail("nextn.post_projection.weight shape != [n_embd, n_embd_out]");

        // Shared KV (llama-model.cpp gemma4-assistant share(): SWA -> target n_layer-2, full -> target n_layer-1).
        kv_swa = tgt.swa_kv;
        kv_full = tgt.full_kv;
        if (!kv_swa.is_swa || kv_full.is_swa) fail("target layers n_layer-2 / n_layer-1 are not SWA / full attention");

        std::vector<uint8_t> stage(16u * 1024u * 1024u);
        const MappedFile* mf = &g.file;
        tok_embd = dev.upload_weight(te, stage, mf);
        pre_proj = dev.upload_weight(pre, stage, mf);
        post_proj = dev.upload_weight(post, stage, mf);
        output_norm = dev.upload_f32(g.require("output_norm.weight"));
        if (const TensorInfo* rf = g.find("rope_freqs.weight")) rope_freqs = dev.upload_f32(*rf);
        if (g.find("blk.0.attn_k.weight") || g.find("blk.0.attn_v.weight"))
            fail("assistant carries attn_k/attn_v; expected a shared-KV drafter");

        int max_q = 0;
        for (int l = 0; l < N_LAYERS; ++l) {
            Layer& lw = layers[l];
            const std::string p = "blk." + std::to_string(l) + ".";
            const TensorInfo& wq = g.require(p + "attn_q.weight");
            if (wq.ne[0] != static_cast<uint64_t>(n_embd) || wq.ne[1] % static_cast<uint64_t>(n_heads) != 0)
                fail(p + "attn_q.weight shape");
            lw.head_dim = static_cast<int>(wq.ne[1] / static_cast<uint64_t>(n_heads));
            lw.is_swa = static_cast<size_t>(l) < swa_pat.size() ? swa_pat[static_cast<size_t>(l)] != 0
                                                                 : lw.head_dim == key_len_swa;
            const int want_hd = lw.is_swa ? key_len_swa : key_len;
            if (lw.head_dim != want_hd)
                fail(p + "head_dim " + std::to_string(lw.head_dim) + " != " + std::to_string(want_hd));
            const Gemma4MtpKvView& kv = lw.is_swa ? kv_swa : kv_full;
            lw.n_kv_heads = kv.n_kv_heads;
            if (static_cast<size_t>(l) < kv_heads.size() && kv_heads[static_cast<size_t>(l)] != kv.n_kv_heads)
                fail(p + "head_count_kv " + std::to_string(kv_heads[static_cast<size_t>(l)]) +
                     " != shared target layer's " + std::to_string(kv.n_kv_heads));
            if (kv.head_dim != lw.head_dim) fail(p + "head_dim does not match the shared target layer");
            if (kv.n_kv_heads <= 0 || n_heads % kv.n_kv_heads != 0) fail(p + "n_heads not a multiple of n_kv_heads");
            lw.rope_dim = lw.is_swa ? rope_dim_swa : rope_dim;
            lw.rope_theta = lw.is_swa ? theta_swa : theta;
            if (!lw.is_swa && !rope_freqs) fail("full-attention layer without rope_freqs.weight");
            max_q = std::max(max_q, n_heads * lw.head_dim);

            lw.attn_norm = dev.upload_f32(g.require(p + "attn_norm.weight"));
            lw.q_norm = dev.upload_f32(g.require(p + "attn_q_norm.weight"));
            lw.post_attn_norm = dev.upload_f32(g.require(p + "post_attention_norm.weight"));
            lw.ffn_norm = dev.upload_f32(g.require(p + "ffn_norm.weight"));
            lw.post_ffn_norm = dev.upload_f32(g.require(p + "post_ffw_norm.weight"));
            lw.out_scale = dev.upload_f32(g.require(p + "layer_output_scale.weight"));
            lw.wq = dev.upload_weight(wq, stage, mf);
            lw.wo = dev.upload_weight(g.require(p + "attn_output.weight"), stage, mf);
            const TensorInfo& gate = g.require(p + "ffn_gate.weight");
            if (gate.ne[1] != static_cast<uint64_t>(n_ff)) fail(p + "ffn_gate.weight rows != feed_forward_length");
            lw.wgate = dev.upload_weight(gate, stage, mf);
            lw.wup = dev.upload_weight(g.require(p + "ffn_up.weight"), stage, mf);
            lw.wdown = dev.upload_weight(g.require(p + "ffn_down.weight"), stage, mf);
        }

        d_ids = dev.alloc_dev<int32_t>(MAX_DRAFT + 1);
        d_xh = dev.alloc_dev<float>(static_cast<size_t>(2) * n_embd_tgt);
        d_h = dev.alloc_dev<float>(static_cast<size_t>(n_embd_tgt));
        d_x = dev.alloc_dev<float>(static_cast<size_t>(n_embd));
        d_norm = dev.alloc_dev<float>(static_cast<size_t>(n_embd));
        d_tmp = dev.alloc_dev<float>(static_cast<size_t>(n_embd));
        d_q = dev.alloc_dev<float>(static_cast<size_t>(max_q));
        d_attn = dev.alloc_dev<float>(static_cast<size_t>(max_q));
        d_gate = dev.alloc_dev<float>(static_cast<size_t>(n_ff));
        d_up = dev.alloc_dev<float>(static_cast<size_t>(n_ff));
        d_act = dev.alloc_dev<float>(static_cast<size_t>(n_ff));
        d_logits = dev.alloc_dev<float>(static_cast<size_t>(vocab));
        dev.q.wait_and_throw();   // every upload done before the mapping closes
    }

    // Draft k tokens after `pending_tok` (to be written by the target at position P = cur_pos) using d_h, which
    // the caller filled with the target's post-output_norm hidden row of the token before. Writes out_drafts[0..k).
    // One host sync. target_emb = the TARGET's token_embd (row-major, never repacked).
    void draft(sycl::queue& q, const DevWeight& target_emb, int32_t pending_tok, int P, int k, int32_t* out_drafts) {
        if (k <= 0) return;
        if (k > MAX_DRAFT) throw std::invalid_argument("gemma4 MTP: draft depth > 4");
        if (P <= 0) throw std::invalid_argument("gemma4 MTP: nothing in the target KV to attend to");
        const float emb_scale = std::sqrt(static_cast<float>(n_embd_tgt));
        h_pending_tok = pending_tok;
        q.memcpy(d_ids, &h_pending_tok, sizeof(int32_t));
        for (int s = 0; s < k; ++s) {
            // x0 = target.tok_embd[tok] * sqrt(n_embd_target); xh = [x0, h]
            launch_embed_lookup(q, target_emb.type, target_emb.ptr, d_ids + s, d_xh, 1, n_embd_tgt, emb_scale);
            q.memcpy(d_xh + n_embd_tgt, d_h, static_cast<size_t>(n_embd_tgt) * sizeof(float));
            launch_gemm(q, pre_proj.type, pre_proj.ptr, d_xh, d_x, n_embd, 2 * n_embd_tgt, 1);
            for (int l = 0; l < N_LAYERS; ++l) {
                const Layer& lw = layers[l];
                const Gemma4MtpKvView& kv = lw.is_swa ? kv_swa : kv_full;
                const int q_dim = n_heads * lw.head_dim;
                launch_rmsnorm(q, d_x, lw.attn_norm, d_norm, 1, n_embd, rms_eps);
                launch_gemm(q, lw.wq.type, lw.wq.ptr, d_norm, d_q, q_dim, n_embd, 1);
                launch_head_rmsnorm(q, d_q, lw.q_norm, 1, n_heads, lw.head_dim, rms_eps);
                launch_rope(q, d_q, 1, n_heads, lw.head_dim, lw.rope_dim, P, lw.rope_theta, true,
                            lw.is_swa ? nullptr : rope_freqs);
                // Row at pos0 = P - 1 reads cells [0, P); a window of swa_window - 1 gives llama's mask for a query
                // at P (p - p0 < n_swa) over the cells that exist.
                const int win = lw.is_swa ? swa_window - 1 : 0;
                if (kv.k_q8) {
                    launch_gqa_attn_impl<true>(q, d_q, nullptr, nullptr, kv.k_q8, kv.k_sc, kv.v_q8, kv.v_sc, d_attn,
                                               1, P - 1, n_heads, lw.n_kv_heads, lw.head_dim, 1.0f, win);
                } else {
                    launch_gqa_attn_impl<false>(q, d_q, kv.k_f16, kv.v_f16, nullptr, nullptr, nullptr, nullptr, d_attn,
                                                1, P - 1, n_heads, lw.n_kv_heads, lw.head_dim, 1.0f, win);
                }
                launch_gemm(q, lw.wo.type, lw.wo.ptr, d_attn, d_tmp, n_embd, q_dim, 1);
                launch_rmsnorm(q, d_tmp, lw.post_attn_norm, d_norm, 1, n_embd, rms_eps);
                launch_add_inplace(q, d_x, d_norm, static_cast<size_t>(n_embd));
                launch_rmsnorm(q, d_x, lw.ffn_norm, d_norm, 1, n_embd, rms_eps);
                launch_gemm(q, lw.wgate.type, lw.wgate.ptr, d_norm, d_gate, n_ff, n_embd, 1);
                launch_gemm(q, lw.wup.type, lw.wup.ptr, d_norm, d_up, n_ff, n_embd, 1);
                launch_geglu(q, d_gate, d_up, d_act, 1, n_ff);
                launch_gemm(q, lw.wdown.type, lw.wdown.ptr, d_act, d_tmp, n_embd, n_ff, 1);
                launch_rmsnorm(q, d_tmp, lw.post_ffn_norm, d_norm, 1, n_embd, rms_eps);
                launch_add_inplace(q, d_x, d_norm, static_cast<size_t>(n_embd));
                launch_scale_by_dev_scalar(q, d_x, lw.out_scale, static_cast<size_t>(n_embd));
            }
            launch_rmsnorm(q, d_x, output_norm, d_norm, 1, n_embd, rms_eps);
            launch_gemm(q, tok_embd.type, tok_embd.ptr, d_norm, d_logits, vocab, n_embd, 1);
            launch_argmax(q, d_logits, vocab, d_ids + s + 1);
            if (s + 1 < k) launch_gemm(q, post_proj.type, post_proj.ptr, d_norm, d_h, n_embd_tgt, n_embd, 1);
        }
        q.memcpy(out_drafts, d_ids + 1, static_cast<size_t>(k) * sizeof(int32_t));
        q.wait_and_throw();
    }
};

} // namespace b70
