#pragma once
// models/qwen35_mtp.hpp — Wave-12C: official Qwen3.5 / 3.8 `blk.N.nextn` MTP drafter (e.g. mtp-Qwen3.8-27B-Q8_0.gguf).
//
// Math (vLLM qwen3_5_mtp.py / llama.cpp nextn, same as Qwen4Graph blk.40 with hc = 1):
//   x   = eh_proj( [ enorm(emb(tok)) , hnorm(h) ] )          concat order: embedding first, hidden second
//   x  += attn_output( sigmoid(gate) * attn(q, k, v) )         gated full attention, Q+gate merged (2 * H * HD rows),
//                                                              q/k head RMSNorm, the target's partial RoPE, own KV
//   x  += FFN(post_attention_norm(x))  (dense SwiGLU, or routed SwiGLU with an optional shared expert)
//   h'  = shared_head_norm(x);  draft = argmax(lm_head(h'))  (the TARGET's lm_head; h' feeds the next draft)
// h for the first draft is the target's post-output_norm row (vLLM passes the target model's normed hidden states).
// The drafter lives on TP rank 0 and reuses its target token embedding and lm_head shard, so only blk.N is uploaded.
// Its 1-layer KV cache is FP16 and indexed like Qwen4Graph's
// blk.40: position p holds (tok[p], h[p-1]) with h[-1] = 0. Drafts never change the target's output: every committed
// token is the target's own argmax / Philox draw, so the drafter only sets the acceptance rate.
//
// Wave-13A load-time layouts and decode trims (drafter only; the target verifies every token with its own full-vocab
// lm_head, so none of these can change target output, only the acceptance rate):
//   - every 2D Q8_0 projection -> GGML_Q8_0_P (same int8 + fp16 scale, planar), Q4_0 -> GGML_Q4_0_P, Q6_K / Q5_K /
//     Q4_K -> *_P; B70_QWEN35_MTP_PLANAR=0 keeps the raw GGUF layout;
//   - ffn_gate + ffn_up -> ONE [2 * n_ff, E] weight (rows [0, n_ff) gate, [n_ff, 2 n_ff) up), one GEMV per draft
//     row instead of two (B70_QWEN35_MTP_FUSE_GU=0 keeps two weights);
//   - B70_QWEN35_MTP_SHORTLIST=N (default 32768 when vocab > 32768, 0 = full vocab): the draft argmax scores only
//     the target lm_head's rows [0, N) (row-major, so no extra VRAM; only for row-major lm_head types);
//   - resync_after_draft(): the decode resync skips drafter row P, which draft() already wrote from the identical
//     (cur_tok, d_h) input, so a step that accepts no draft launches no drafter block at all.

#include "model_graph.hpp"
#include "device.hpp"
#include "gemv_plan_runtime.hpp"
#include "kernel_plan_config.hpp"
#include "ptq10_ops.hpp"
#include "xe2_gemv.hpp"
#include "xe2_ops.hpp"
#include "xe2_kquant_moe_dpas_m8.hpp"
#include "q4_0_p_repack.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace b70 {

// Accept GGUF tensors padded with trailing singleton dimensions (e.g. Ajax-9B writes n_dims=4 [..., 1, 1]).
inline bool q35_match_dims(const TensorInfo& t, uint32_t want) noexcept {
    if (t.n_dims < want || t.n_dims > 4) return false;
    for (uint32_t d = want; d < t.n_dims; ++d) {
        if (t.ne[d] != 1) return false;
    }
    return true;
}

inline void launch_scale_inplace(sycl::queue& q, float* weights, size_t count, float scale) {
    prof_emit(q.parallel_for(sycl::range<1>(count), [=](sycl::id<1> i) { weights[i[0]] *= scale; }));
}

// Wave-13A B70_PROF=1 bucket: the GPU span between two in-order barriers on one queue (Gemma4ProfSpan's pattern).
// Inert (no barrier, no event) when acc is null or off, so B70_PROF unset costs one pointer test per span.
struct Qwen35ProfSpan {
    sycl::queue* q = nullptr;
    ProfAccum* acc = nullptr;
    const char* label = nullptr;
    sycl::event b0;
    Qwen35ProfSpan(sycl::queue& qq, ProfAccum* a, const char* lbl) : label(lbl) {
        if (a && a->on && qq.is_in_order()) {
            q = &qq;
            acc = a;
            b0 = qq.ext_oneapi_submit_barrier();
        }
    }
    void end() {
        if (!acc) return;
        ProfAccum* a = acc;
        acc = nullptr;
        a->add_sync_pair(label, b0, q->ext_oneapi_submit_barrier(), 0.0, /*count_in_busy=*/true);
    }
    ~Qwen35ProfSpan() {
        try { end(); } catch (...) {}
    }
    Qwen35ProfSpan(const Qwen35ProfSpan&) = delete;
    Qwen35ProfSpan& operator=(const Qwen35ProfSpan&) = delete;
};

struct Qwen35MtpTargetInfo {
    int n_embd = 0, n_ff = 0, n_heads = 0, n_kv_heads = 0, head_dim = 0, rope_dim = 0, vocab = 0, max_ctx = 0;
    bool is_moe = false;
    int expert_count = 0, expert_used_count = 0, expert_ff_len = 0, shexp_ff = 0;
    float expert_weights_scale = 1.0f;
    int n_trunk = 0;           // the nextn block is blk.<n_trunk>
    float rope_theta = 0.0f, rms_eps = 0.0f;
    uint32_t lm_head_type = 0; // the target's lm_head layout (the draft shortlist needs a row-major type)
    int lm_head_rows = 0;      // Wave-13B: rows of the lm_head passed to draft() (0 = vocab; TP > 1 vocab shard of
                               // rank 0 = rows [0, vocab / tp)): the draft argmax never reads past them
    bool prism_inverse_embedding = false;
    bool prism_explicit_signs = false;
    int prism_block_size = 1024;
    const float* prism_embd_signs = nullptr;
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
    DevWeight wgu;             // fused [gate; up] (fused_gu) — wgate / wup stay empty then
    bool fused_gu = false;
    DevWeight w_router, w_gate_exps, w_up_exps, w_down_exps;
    DevWeight w_gate_shexp, w_up_shexp, w_down_shexp;
    float* w_gate_inp_shexp = nullptr;
    using MoeStorage = kquant_moe_dpas::KquantMoeStorage2048;
    MoeStorage* moe_storage = nullptr;  // allocated only for the packed DPAS path
    int draft_vocab = 0;       // lm_head rows the draft argmax scores (t.vocab = full; B70_QWEN35_MTP_SHORTLIST)
    sycl::half* k_f16 = nullptr;
    sycl::half* v_f16 = nullptr;

    // Scratch (MAX_ROWS rows). d_h = the h row for the next draft; d_hrows = target post-norm rows for a resync.
    int32_t* d_tok = nullptr;
    int32_t* d_argmax = nullptr;
    float *d_emb = nullptr, *d_cat = nullptr, *d_x = nullptr, *d_norm = nullptr;
    float *d_qfull = nullptr, *d_q = nullptr, *d_qgate = nullptr, *d_k = nullptr, *d_v = nullptr, *d_attn = nullptr;
    b70::GqaSplitKWorkspace gqa_splitk_ws;
    float *d_gate = nullptr, *d_up = nullptr, *d_act = nullptr, *d_logits = nullptr;
    float *d_router_logits = nullptr, *d_exp_wts = nullptr, *d_moe_act = nullptr, *d_shexp_out = nullptr;
    int32_t* d_exp_ids = nullptr;
    float* d_h = nullptr;
    float* d_hin = nullptr;    // [MAX_ROWS, E] shifted h input for a resync
    size_t vram_bytes = 0;

    [[noreturn]] static void fail(const std::string& what) {
        throw std::invalid_argument("qwen35 MTP drafter: " + what);
    }

    // Row-major GGUF types whose rows [0, N) are a prefix of the tensor (planar *_P layouts are not: their scale
    // planes start at N * row bytes, so a shorter N would read the wrong scales).
    static bool row_major_type(uint32_t type) noexcept {
        return type == GGML_F32 || type == GGML_F16 || type == GGML_BF16 || type == GGML_Q8_0 || type == GGML_Q4_0 ||
               type == GGML_Q4_K || type == GGML_Q5_K || type == GGML_Q6_K ||
               type == GGML_PTQ1_0 || type == GGML_PQ2_0;
    }

    // In-place exact planar repack of one 2D weight (same quantized values and scales, planar layout). Types without
    // a planar form, or shapes the repack kernels do not take, keep the GGUF layout.
    static void repack_planar(DeviceContext& dev, DevWeight& w) {
        struct TmpFree {
            DeviceContext& d;
            uint8_t* p = nullptr;
            ~TmpFree() { if (p) { try { d.q.wait(); sycl::free(p, d.ctx); } catch (...) {} } }
        } tf{dev};
        size_t cap = 0;
        if (w.type == GGML_Q8_0) repack_q8_0_dev_weight(dev, w, tf.p, cap);
        else if (w.type == GGML_Q6_K || w.type == GGML_Q5_K || w.type == GGML_Q4_K) repack_kquant_dev_weight(dev, w, tf.p, cap);
    }

    // Rows of several same-type, same-K 2D tensors stacked into one row-major device weight (ordinary pageable stage).
    static DevWeight upload_stacked(DeviceContext& dev, const std::vector<const TensorInfo*>& parts,
                                    std::vector<uint8_t>& stage) {
        DevWeight w;
        w.type = parts.front()->type;
        w.K = static_cast<int>(parts.front()->ne[0]);
        w.n_experts = 1;
        w.row_bytes = ggml_row_bytes(w.type, parts.front()->ne[0]);
        for (const TensorInfo* p : parts) {
            if (p->type != w.type || !q35_match_dims(*p, 2) || p->ne[0] != parts.front()->ne[0] ||
                p->nbytes != w.row_bytes * static_cast<size_t>(p->ne[1]))
                fail("stacked weights differ in type or shape");
            w.N += static_cast<int>(p->ne[1]);
        }
        w.expert_bytes = w.row_bytes * static_cast<size_t>(w.N);
        w.nbytes = w.expert_bytes;
        w.ptr = dev.alloc_dev<uint8_t>(w.nbytes);
        size_t off = 0;
        for (const TensorInfo* p : parts) {
            dev.upload_bytes_staged(w.ptr + off, p->host_ptr, p->nbytes, stage, p->file_ptr);
            off += p->nbytes;
        }
        dev.q.wait_and_throw();
        return w;
    }

    Qwen35Mtp(DeviceContext& dev, const std::string& gguf_path, const Qwen35MtpTargetInfo& tgt)
        : Qwen35Mtp(dev, GGUFFile(gguf_path, GGUFFile::SingleFileOnly{}), tgt) {}

    // Optional stable, graph-owned VA. The graph commits both slots
    // together with every trunk rank before draft, verify, resync or restore.
    Qwen35Mtp(DeviceContext& dev, const GGUFFile& g, const Qwen35MtpTargetInfo& tgt,
              sycl::half* k_va = nullptr, sycl::half* v_va = nullptr)
        : t(tgt), path(g.file.path), k_f16(k_va), v_f16(v_va) {
        if (bool(k_va) != bool(v_va)) fail("incomplete KV reservation");
        init(dev, g);
    }

private:
    void init(DeviceContext& dev, const GGUFFile& g) {
        const std::string pre = "blk." + std::to_string(t.n_trunk) + ".";
        for (const auto& [name, tensor] : g.tensors) {
            if (name.starts_with(pre) && ptq10::is_prism_quant(tensor.type))
                fail("unsupported Prism-quantized nextn tensor " + name);
        }
        const int E = t.n_embd, qd = t.n_heads * t.head_dim, kvd = t.n_kv_heads * t.head_dim;
        auto need = [&](const std::string& name, int ne0, int ne1, int ne2 = 0) -> const TensorInfo& {
            const TensorInfo* ti = g.find(pre + name);
            if (!ti) fail("missing tensor " + pre + name + " (is this the MTP GGUF for this target?)");
            const unsigned dims = ne2 ? 3 : ne1 ? 2 : 1;
            if (!q35_match_dims(*ti, dims) || ti->ne[0] != static_cast<uint64_t>(ne0) ||
                (ne1 && ti->ne[1] != static_cast<uint64_t>(ne1)) ||
                (ne2 && ti->ne[2] != static_cast<uint64_t>(ne2)))
                fail("tensor " + pre + name + " has unexpected shape");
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
        const TensorInfo* qn = g.find(pre + "attn_q_norm.weight");
        const TensorInfo* kn = g.find(pre + "attn_k_norm.weight");
        if (qn && (!q35_match_dims(*qn, 1) || qn->ne[0] != static_cast<uint64_t>(t.head_dim))) fail("attn_q_norm shape");
        if (kn && (!q35_match_dims(*kn, 1) || kn->ne[0] != static_cast<uint64_t>(t.head_dim))) fail("attn_k_norm shape");

        const size_t before = dev.total_vram_bytes;
        std::vector<uint8_t> stage(16u * 1024u * 1024u);
        auto upload_raw = [&](const TensorInfo& ti) { return dev.upload_weight(ti, stage, ti.file_ptr); };
        // Skipped on purpose: token_embd.weight / output.weight / output_norm.weight (the target's copies are used).
        enorm = dev.upload_f32(en);
        hnorm = dev.upload_f32(hn);
        head_norm = dev.upload_f32(sh);
        attn_norm = dev.upload_f32(an);
        ffn_norm = dev.upload_f32(fn);
        if (qn) q_norm = dev.upload_f32(*qn);
        if (kn) k_norm = dev.upload_f32(*kn);
        const bool planar = env_flag("B70_QWEN35_MTP_PLANAR", true);
        std::vector<uint8_t> pstage;   // Q4_0_P staging (pageable)
        auto up2d = [&](const TensorInfo& ti) {
            if (planar && q40p_eligible(ti)) return upload_q40p(dev, {&ti}, pstage);
            DevWeight w = upload_raw(ti);
            if (planar) repack_planar(dev, w);
            return w;
        };
        eh_proj = up2d(eh);
        wq = up2d(q);
        wk = up2d(k);
        wv = up2d(v);
        wo = up2d(o);
        if (t.is_moe) {
            const int ff = t.expert_ff_len, ne = t.expert_count;
            if (ne <= 0 || ne > 512 || t.expert_used_count <= 0 || t.expert_used_count > std::min(ne, 16) ||
                ff <= 0 || ff > std::numeric_limits<int>::max() / 2 || t.shexp_ff < 0)
                fail("invalid routed expert dimensions");
            const bool fused = g.find(pre + "ffn_gate_up_exps.weight") != nullptr;
            const auto& gate = fused ? need("ffn_gate_up_exps.weight", E, 2 * ff, ne)
                                     : need("ffn_gate_exps.weight", E, ff, ne);
            const auto* up = fused ? nullptr : &need("ffn_up_exps.weight", E, ff, ne);
            const auto& down = need("ffn_down_exps.weight", ff, E, ne);
            if (up && up->type != gate.type) fail("split expert gate and up types differ");
            w_router = upload_raw(need("ffn_gate_inp.weight", E, ne));
            w_gate_exps = upload_raw(gate);
            if (up) w_up_exps = upload_raw(*up);
            w_down_exps = upload_raw(down);

            if (t.shexp_ff > 0) {
                w_gate_shexp = up2d(need("ffn_gate_shexp.weight", E, t.shexp_ff));
                w_up_shexp = up2d(need("ffn_up_shexp.weight", E, t.shexp_ff));
                w_down_shexp = up2d(need("ffn_down_shexp.weight", t.shexp_ff, E));
                if (g.find(pre + "ffn_gate_inp_shexp.weight"))
                    w_gate_inp_shexp = dev.upload_f32(need("ffn_gate_inp_shexp.weight", E, 0));
            }
        } else {
            if (t.n_ff <= 0 || t.n_ff > std::numeric_limits<int>::max() / 2) fail("invalid dense FFN width");
            const auto& gt = need("ffn_gate.weight", E, t.n_ff);
            const auto& up = need("ffn_up.weight", E, t.n_ff);
            const auto& dn = need("ffn_down.weight", t.n_ff, E);
            fused_gu = env_flag("B70_QWEN35_MTP_FUSE_GU", true) && gt.type == up.type && row_major_type(gt.type);
            if (fused_gu) {
                if (planar && q40p_eligible(gt) && q40p_eligible(up)) {
                    wgu = upload_q40p(dev, {&gt, &up}, pstage);
                } else {
                    wgu = upload_stacked(dev, {&gt, &up}, stage);
                    if (planar) repack_planar(dev, wgu);
                }
            } else {
                wgate = up2d(gt);
                wup = up2d(up);
            }
            wdown = up2d(dn);
        }

        // Draft shortlist over the target lm_head's leading rows (row-major only; the 256-row alignment keeps every
        // GEMV tiling of the full head valid).
        draft_vocab = t.vocab;
        const int def_short = t.vocab > 32768 ? 32768 : 0;
        const int shortlist = env_int("B70_QWEN35_MTP_SHORTLIST", def_short);
        if (shortlist > 0 && shortlist < t.vocab && row_major_type(t.lm_head_type)) {
            const int rows = shortlist & ~255;
            if (rows >= 256) draft_vocab = rows;
        }
        // Wave-13B: with the target lm_head vocab-sharded over TP ranks, rank 0 holds rows [0, lm_head_rows) only.
        // Clamp the shortlist to that shard. The target verifies every draft against the full vocabulary.
        const int head_rows = t.lm_head_rows > 0 ? t.lm_head_rows : t.vocab;
        if (head_rows > t.vocab) fail("lm_head rows exceed the vocabulary");
        if (draft_vocab > head_rows) {
            std::fprintf(stderr, "[Qwen35 MTP] draft vocabulary %d clamped to rank 0's lm_head shard rows [0, %d)\n",
                         draft_vocab, head_rows);
            draft_vocab = head_rows;
        }
        if (draft_vocab <= 0 || draft_vocab > t.vocab) fail("bad draft vocabulary size");

        if (!k_f16) {
            const size_t kv_elems = static_cast<size_t>(t.max_ctx) * static_cast<size_t>(kvd);
            k_f16 = dev.alloc_dev<sycl::half>(kv_elems);
            v_f16 = dev.alloc_dev<sycl::half>(kv_elems);
        }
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
#ifndef B70_XE_LPG
        if (detail::gqa_splitk_supported_hd(t.head_dim))
            gqa_splitk_ws.reserve(dev.q, gqa_splitk_workspace_floats(8, t.max_ctx, t.n_heads, t.head_dim));
#endif
        const int dense_ff = std::max(t.n_ff, t.shexp_ff);
        if (dense_ff > 0) {
            d_gate = dev.alloc_dev<float>(R * (fused_gu ? 2 : 1) * dense_ff);
            d_up = dev.alloc_dev<float>(R * dense_ff);
            d_act = dev.alloc_dev<float>(R * dense_ff);
        }
        if (t.is_moe) {
            const size_t pairs = R * t.expert_used_count;
            d_router_logits = dev.alloc_dev<float>(R * t.expert_count);
            d_exp_ids = dev.alloc_dev<int32_t>(pairs);
            d_exp_wts = dev.alloc_dev<float>(pairs);
            d_moe_act = dev.alloc_dev<float>(pairs * t.expert_ff_len);
            if (w_gate_shexp.ptr) d_shexp_out = dev.alloc_dev<float>(R * E);
            prepare_moe_dpas(dev);
        }
        d_logits = dev.alloc_dev<float>(static_cast<size_t>(t.vocab));
        d_h = dev.alloc_dev<float>(static_cast<size_t>(E));
        d_hin = dev.alloc_dev<float>(R * E);
        dev.q.memset(d_h, 0, static_cast<size_t>(E) * sizeof(float));
        dev.q.wait_and_throw();
        vram_bytes = dev.total_vram_bytes - before;
    }

    // This layout belongs exclusively to the proposal model. VerifyScope checks proposals on the target trunk.
    void prepare_moe_dpas(DeviceContext& dev) {
        const int e = t.n_embd, ff = t.expert_ff_len;
        if (!env_flag("B70_QWEN35_MTP_MOE_DPAS", true) || e > MoeStorage::emb || ff > MoeStorage::max_ff ||
            (reinterpret_cast<uintptr_t>(w_up_exps.ptr) & 15u) != 0 ||
            !kquant_moe_dpas::can_launch_kquant_moe_dpas_m8(
                dev.q, w_gate_exps.type, w_down_exps.type, MoeStorage::rows, t.expert_used_count, e, ff, e,
                0, t.expert_count, w_gate_exps.ptr, w_down_exps.ptr, d_norm, d_x)) return;

        moe_storage = dev.alloc_dev<MoeStorage>(1);
        for (const auto* w : {&w_gate_exps, &w_up_exps, &w_down_exps}) {
            if (w->ptr && w->type != GGML_Q8_0 && !kquant_moe_dpas::repack_kquant_to_xmx_gpu_inplace(
                    dev.q, w->type, w->ptr, w->n_experts, w->N, w->K))
                fail("unable to repack expert bank for DPAS");
        }
    }

public:
    void reset(sycl::queue& q) { q.memset(d_h, 0, static_cast<size_t>(t.n_embd) * sizeof(float)); }

    // Load summary for the [Qwen35] spec line.
    std::string layout_summary() const {
        std::string s = std::string("eh/q/o=") + ggml_type_name(eh_proj.type) + "/" + ggml_type_name(wq.type) + "/" +
                        ggml_type_name(wo.type);
        if (t.is_moe) {
            s += std::string(" routed gate/up=") + ggml_type_name(w_gate_exps.type) + (w_up_exps.ptr ? " split" : " fused");
            s += std::string(" down=") + ggml_type_name(w_down_exps.type) + (moe_storage ? " MoE DPAS" : " raw MoE");
        } else {
            s += fused_gu ? std::string(" gate+up=fused-") + ggml_type_name(wgu.type)
                          : std::string(" gate/up=") + ggml_type_name(wgate.type) + "/" + ggml_type_name(wup.type);
            s += std::string(" down=") + ggml_type_name(wdown.type);
        }
        s += " draft_vocab=" + std::to_string(draft_vocab) + "/" + std::to_string(t.vocab);
        return s;
    }

    // Hides ::b70::launch_gemm in this class, so that every launch gets a plan read at that moment.
    static void launch_gemm(sycl::queue& q, uint32_t wtype, const uint8_t* W, const float* X, float* Y,
                            int N, int K, int M, const float* bias = nullptr, bool add_to_y = false) {
        ::b70::launch_gemm(q, wtype, W, X, Y, N, K, M, bias, add_to_y, false, false, std::nullopt,
                           kernel_plan::gemv_runtime_plan(), drafter_mode_on());
    }

    void run_moe_ffn(sycl::queue& q, int M) {
        const int e = t.n_embd, top = t.expert_used_count, ff = t.expert_ff_len;
        launch_gemm(q, w_router.type, w_router.ptr, d_norm, d_router_logits, t.expert_count, e, M);
        launch_moe_route(q, d_router_logits, M, t.expert_count, top, false, true, nullptr, d_exp_ids, d_exp_wts,
                         kernel_plan::ops_dispatch_plan());
        const float scale = t.expert_weights_scale;
        if (scale > 0.0f && scale != 1.0f) launch_scale_inplace(q, d_exp_wts, size_t(M) * top, scale);
        if (moe_storage) {
            const auto ws = MoeStorage::view(moe_storage);
            for (int m = 0; m < M; m += MoeStorage::rows) {
                const int rows = std::min(MoeStorage::rows, M - m);
                const size_t row = size_t(m) * e, pair = size_t(m) * top;
                kquant_moe_dpas::launch_kquant_moe_ffn_dpas_m8(
                    q, w_gate_exps.type, w_down_exps.type, w_gate_exps.ptr, w_up_exps.ptr, w_down_exps.ptr,
                    d_norm + row, d_exp_ids + pair, d_exp_wts + pair, d_x + row, ws, rows, top, e, ff, e,
                    /*add_to_out=*/true, 0, t.expert_count, kernel_plan::kquant_down_plan());
            }
        } else {
            launch_moe_ffn(q, w_gate_exps.type, w_down_exps.type, false, w_gate_exps.ptr, w_up_exps.ptr,
                           w_down_exps.ptr, d_norm, d_exp_ids, d_exp_wts, d_moe_act, d_x, M, top, ff, e,
                           /*add_to_out=*/true, 0, t.expert_count, 0, std::nullopt, false,
                           kernel_plan::gemv_runtime_plan());
        }
        if (w_gate_shexp.ptr) {
            const int sff = t.shexp_ff;
            launch_gemm(q, w_gate_shexp.type, w_gate_shexp.ptr, d_norm, d_gate, sff, e, M);
            launch_gemm(q, w_up_shexp.type, w_up_shexp.ptr, d_norm, d_up, sff, e, M);
            launch_swiglu(q, d_gate, d_up, d_act, M, sff, false);
            launch_gemm(q, w_down_shexp.type, w_down_shexp.ptr, d_act, d_shexp_out, e, sff, M);
            if (w_gate_inp_shexp) launch_add_sigmoid_gated_shexp(q, d_norm, w_gate_inp_shexp, d_shexp_out, d_x, M, e);
            else launch_add_inplace(q, d_x, d_shexp_out, size_t(M) * e);
        }
    }

    void lookup_tok_embd(sycl::queue& q, const DevWeight& tok_embd, int M, const int32_t* ids = nullptr) {
        if (!ids) ids = d_tok;  // Host-fed resync or single-step fallback.
        const int E = t.n_embd;
        if (t.prism_inverse_embedding && t.prism_explicit_signs && !t.prism_embd_signs)
            fail("missing Prism signs for inverse token embedding");
        if (ptq10::is_prism_quant(tok_embd.type))
            ptq10::launch_embed_lookup(q, tok_embd.ptr, ids, d_emb, M, E, t.vocab, tok_embd.type);
        else
            launch_embed_lookup(q, tok_embd.type, tok_embd.ptr, ids, d_emb, M, E, 1.0f);
        if (t.prism_inverse_embedding)
            ptq10::launch_fwht(q, d_emb, t.prism_embd_signs, d_emb, M, E, /*inverse=*/true, 0, 0, 0, t.prism_block_size);
    }

    // The nextn block on M <= MAX_ROWS rows at drafter positions [pos0, pos0 + M): embeddings are in d_emb,
    // h rows at h_in ([M, E]). Leaves the block output in d_x and writes K/V rows [pos0, pos0 + M).
    // Wave-15I: rope_delta is the target's M-RoPE text offset (MropePlanner::delta(), rope position - sequence index)
    // for these rows: Q/K rotate at pos0 + rope_delta like the target's post-picture text, while the K/V rows and the
    // causal window stay at the sequence index pos0. rope_delta = 0 (every text-only run) passes the same arguments
    // to the same launches as before.
    void run_block(sycl::queue& q, const float* h_in, int M, int pos0, int rope_delta = 0) {
        if (M <= 0 || M > MAX_ROWS) throw std::runtime_error("qwen35 MTP: bad row count");
        if (pos0 < 0 || pos0 + M > t.max_ctx) throw std::runtime_error("qwen35 MTP: position outside the KV cache");
        const int E = t.n_embd, qd = t.n_heads * t.head_dim, kvd = t.n_kv_heads * t.head_dim;
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(t.head_dim));
        launch_mtp_eh_concat(q, d_emb, h_in, enorm, hnorm, d_cat, M, 1, E, t.rms_eps);
        launch_gemm(q, eh_proj.type, eh_proj.ptr, d_cat, d_x, E, 2 * E, M);

        launch_rmsnorm(q, d_x, attn_norm, d_norm, M, E, t.rms_eps);
        launch_gemm(q, wq.type, wq.ptr, d_norm, d_qfull, 2 * qd, E, M);
        launch_split_q_gate(q, d_qfull, d_q, d_qgate, M, t.n_heads, t.head_dim);
        launch_gemm(q, wk.type, wk.ptr, d_norm, d_k, kvd, E, M);
        launch_gemm(q, wv.type, wv.ptr, d_norm, d_v, kvd, E, M);
        if (q_norm) launch_head_rmsnorm(q, d_q, q_norm, M, t.n_heads, t.head_dim, t.rms_eps);
        if (k_norm) launch_head_rmsnorm(q, d_k, k_norm, M, t.n_kv_heads, t.head_dim, t.rms_eps);
        launch_rope(q, d_q, M, t.n_heads, t.head_dim, t.rope_dim, pos0 + rope_delta, t.rope_theta, true, nullptr);
        launch_rope(q, d_k, M, t.n_kv_heads, t.head_dim, t.rope_dim, pos0 + rope_delta, t.rope_theta, true, nullptr);
        launch_kv_write_f16(q, d_k, d_v, k_f16, v_f16, M, pos0, t.n_kv_heads, t.head_dim);
        launch_gqa_attn_impl<false>(q, d_q, k_f16, v_f16, nullptr, nullptr, nullptr, nullptr, d_attn, M, pos0,
                                    t.n_heads, t.n_kv_heads, t.head_dim, attn_scale, 0, nullptr, 0, &gqa_splitk_ws,
                                    kernel_plan::ops_dispatch_plan<false>());
        launch_mul_sigmoid_gate(q, d_attn, d_qgate, static_cast<size_t>(M) * qd);
        launch_gemm(q, wo.type, wo.ptr, d_attn, d_x, E, qd, M, nullptr, true);

        launch_rmsnorm(q, d_x, ffn_norm, d_norm, M, E, t.rms_eps);
        if (t.is_moe) {
            run_moe_ffn(q, M);
            return;
        }
        if (fused_gu) {
            // One [2 n_ff, E] GEMV: row m = [gate_m | up_m]; launch_swiglu's fused_gate_up mode reads both halves.
            launch_gemm(q, wgu.type, wgu.ptr, d_norm, d_gate, 2 * t.n_ff, E, M);
            launch_swiglu(q, d_gate, nullptr, d_act, M, t.n_ff, true);
        } else {
            launch_gemm(q, wgate.type, wgate.ptr, d_norm, d_gate, t.n_ff, E, M);
            launch_gemm(q, wup.type, wup.ptr, d_norm, d_up, t.n_ff, E, M);
            launch_swiglu(q, d_gate, d_up, d_act, M, t.n_ff, false);
        }
        launch_gemm(q, wdown.type, wdown.ptr, d_act, d_x, E, t.n_ff, M, nullptr, true);
    }

    // Wave-14A (PR #261): the KV half of run_block. A resync's only lasting outputs are the K/V rows (draft() rewrites
    // d_x before reading it, and d_h comes from the target rows), so Q, attention, Wo and the FFN are skipped. The
    // launches that remain are run_block's own, in the same order on the same inputs: k_f16/v_f16 are bit-identical.
    void run_block_kv_only(sycl::queue& q, const float* h_in, int M, int pos0,
                           int rope_delta = 0) {
        if (M <= 0 || M > MAX_ROWS) throw std::runtime_error("qwen35 MTP: bad row count");
        if (pos0 < 0 || pos0 + M > t.max_ctx) throw std::runtime_error("qwen35 MTP: position outside the KV cache");
        const int E = t.n_embd, kvd = t.n_kv_heads * t.head_dim;
        launch_mtp_eh_concat(q, d_emb, h_in, enorm, hnorm, d_cat, M, 1, E, t.rms_eps);
        launch_gemm(q, eh_proj.type, eh_proj.ptr, d_cat, d_x, E, 2 * E, M);
        launch_rmsnorm(q, d_x, attn_norm, d_norm, M, E, t.rms_eps);
        launch_gemm(q, wk.type, wk.ptr, d_norm, d_k, kvd, E, M);
        launch_gemm(q, wv.type, wv.ptr, d_norm, d_v, kvd, E, M);
        if (k_norm) launch_head_rmsnorm(q, d_k, k_norm, M, t.n_kv_heads, t.head_dim, t.rms_eps);
        launch_rope(q, d_k, M, t.n_kv_heads, t.head_dim, t.rope_dim, pos0 + rope_delta, t.rope_theta, true, nullptr);
        launch_kv_write_f16(q, d_k, d_v, k_f16, v_f16, M, pos0, t.n_kv_heads, t.head_dim);
    }

    // Resync rows: KV-only by default; B70_QWEN35_MTP_KV_ONLY_RESYNC=0 runs the full block for A/B checks.
    void run_resync_block(sycl::queue& q, const DevWeight& tok_embd, const float* h_in, int M, int pos0,
                          int rope_delta = 0) {
        static const bool kv_only = env_flag("B70_QWEN35_MTP_KV_ONLY_RESYNC", true);
        lookup_tok_embd(q, tok_embd, M);
        if (kv_only) run_block_kv_only(q, h_in, M, pos0, rope_delta);
        else run_block(q, h_in, M, pos0, rope_delta);
    }

    // Rows of [done, done + limit) that share row_delta[done] (all of them when row_delta is null): a resync block
    // rotates its rows at one contiguous range, so a sub-chunk ends where the target's M-RoPE offset changes.
    static int uniform_delta_rows(const int32_t* row_delta, int done, int limit) noexcept {
        if (!row_delta) return limit;
        int n = 1;
        while (n < limit && row_delta[done + n] == row_delta[done]) ++n;
        return n;
    }

    // Write drafter K/V for target rows [pos0, pos0 + M): tokens[i] paired with h[pos0 + i - 1], where row -1 is d_h
    // (the previous committed row) and rows >= 0 come from hrows ([M, E] target post-norm rows). Leaves d_h = hrows[M-1].
    // row_delta (host, M entries, or null = 0 for every row) is the target's M-RoPE offset per row (Wave-15I); rows
    // with a nonzero offset rotate at pos0 + i + row_delta[i]. Null keeps the previous sub-chunks and launches.
    void resync(sycl::queue& q, const DevWeight& tok_embd, const int32_t* tokens, const float* hrows, int M, int pos0,
                const int32_t* row_delta = nullptr) {
        const size_t E = static_cast<size_t>(t.n_embd);
        for (int done = 0; done < M;) {
            const int sub = uniform_delta_rows(row_delta, done, std::min(MAX_ROWS, M - done));
            q.memcpy(d_tok, tokens + done, sizeof(int32_t) * static_cast<size_t>(sub));
            q.memcpy(d_hin, done == 0 ? d_h : hrows + static_cast<size_t>(done - 1) * E, E * sizeof(float));
            if (sub > 1) q.memcpy(d_hin + E, hrows + static_cast<size_t>(done) * E, static_cast<size_t>(sub - 1) * E * sizeof(float));
            run_resync_block(q, tok_embd, d_hin, sub, pos0 + done, row_delta ? row_delta[done] : 0);
            done += sub;
        }
        q.memcpy(d_h, hrows + static_cast<size_t>(M - 1) * E, E * sizeof(float));
        q.wait_and_throw();   // `tokens` is host memory owned by the caller
    }

    // Decode resync after draft(cur_tok = tokens[0], P, k) and a verify that committed `committed` (1 .. 1 + k) rows.
    // draft()'s first iteration already wrote drafter row P from exactly (tokens[0], d_h), the pair resync() would
    // recompute, so only rows [P + 1, P + committed) run: tokens[i] with hrows[i - 1]. Leaves d_h = hrows[committed-1].
    // Not for prefill or after a forward_chunk (draft() has not written row P then): use resync().
    // rope_delta: as in draft() (the committed rows are text, so they share one offset).
    void resync_after_draft(sycl::queue& q, const DevWeight& tok_embd, const int32_t* tokens, const float* hrows,
                            int committed, int P, int rope_delta = 0) {
        if (committed < 1 || committed > MAX_DRAFT + 1 || P < 0 || P + committed > t.max_ctx)
            throw std::runtime_error("qwen35 MTP: bad decode resync range");
        const size_t E = static_cast<size_t>(t.n_embd);
        const int rest = committed - 1;
        if (rest > 0) {
            q.memcpy(d_tok, tokens + 1, sizeof(int32_t) * static_cast<size_t>(rest));
            q.memcpy(d_hin, hrows, static_cast<size_t>(rest) * E * sizeof(float));
            run_resync_block(q, tok_embd, d_hin, rest, P + 1, rope_delta);
        }
        q.memcpy(d_h, hrows + static_cast<size_t>(rest) * E, E * sizeof(float));
        if (rest > 0) q.wait_and_throw();   // `tokens` is host memory owned by the caller
    }

    // Host-fed row-major fallback (B70_QWEN35_GPU_MTP=0) from cur_tok at P (d_h = target row P-1). Drafter K/V rows
    // [P, P + k) are written speculatively; the caller's resync overwrites the committed ones with target h rows.
    // rope_delta: the target's M-RoPE offset for the text rows P.. (0 without a picture since reset).
    void draft(sycl::queue& q, const DevWeight& tok_embd, const DevWeight& lm_head, int32_t cur_tok, int P, int k,
               int32_t* out, int rope_delta = 0) {
        if (ptq10::is_prism_quant(lm_head.type)) fail("Prism-quantized lm_head requires graph projection");
        const size_t E = static_cast<size_t>(t.n_embd);
        int32_t tok = cur_tok;
        q.memcpy(d_hin, d_h, E * sizeof(float));
        for (int i = 0; i < k; ++i) {
            q.memcpy(d_tok, &tok, sizeof(int32_t));
            lookup_tok_embd(q, tok_embd, 1);
            run_block(q, d_hin, 1, P + i, rope_delta);
            launch_rmsnorm(q, d_x, head_norm, d_hin, 1, t.n_embd, t.rms_eps);   // h' feeds the next draft
            launch_gemm(q, lm_head.type, lm_head.ptr, d_hin, d_logits, draft_vocab, t.n_embd, 1);
            launch_argmax(q, d_logits, draft_vocab, d_argmax);
            q.memcpy(&tok, d_argmax, sizeof(int32_t));
            q.wait_and_throw();
            out[i] = tok;
        }
    }
};

} // namespace b70
