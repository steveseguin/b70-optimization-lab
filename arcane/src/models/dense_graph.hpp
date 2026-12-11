#pragma once
// models/dense_graph.hpp — Unified Transformer Graph (llama, qwen2, qwen3, phi3, qwen3moe)
// Backed by experiments/own-xpu-runtime/shared/:
//   - Native 1x / 2x / 4x Tensor Parallelism (0-ULP pairwise TPAllReduce)
//   - Xe2 XMX DPAS exact-split prefill & wide-batch GEMM (M >= 8)
//   - Native Wide Batching (up to 32 concurrent sequences with independent slot KV caches)
//   - Native Qwen3 MoE (qwen3moe) routed experts (fused or separate gate/up)

#include "model_graph.hpp"
#include "prompt_lookup.hpp"
#include "device.hpp"
#include "tp_allreduce.hpp"
#include "xe2_gemv.hpp"
#include "xe2_ops.hpp"
#include "xe2_host_cache.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace b70 {

// ---------------------------------------------------------------------------------------------
// Wave-10A host prefix cache glue shared by the Dense / Gemma4 / LFM3 / Qwen3.5 graphs.
// Container, env contract, LRU and batch-error handling all live in shared/xe2_host_cache.hpp;
// this only adds the per-graph token history, the save/restore drivers and a VMM-safe bounce.
// Snapshots are pageable PageAlignedBuffer blobs (0 B VRAM reserved, no malloc_host, no mlock).
// ---------------------------------------------------------------------------------------------
#ifndef B70_OTHER_GRAPH_HOST_CACHE_GLUE
#define B70_OTHER_GRAPH_HOST_CACHE_GLUE
namespace hc_glue {

#if defined(B70_HAS_L0_BCS_INTEROP)
struct HcVmmCopyWordsK {
    const uint32_t* src;
    uint32_t* dst;
    size_t n_words;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>
        };
    }
    void operator()(sycl::nd_item<1> it) const {
        const size_t i = it.get_global_linear_id();
        if (i < n_words) dst[i] = src[i];
    }
};
struct HcVmmCopyBytesK {
    const uint8_t* src;
    uint8_t* dst;
    size_t n_bytes;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>
        };
    }
    void operator()(sycl::nd_item<1> it) const {
        const size_t i = it.get_global_linear_id();
        if (i < n_bytes) dst[i] = src[i];
    }
};
#endif

// Native Level Zero VMM KV reservations need compute-kernel access (see shared/xe2_vmm_kv.hpp), so VMM
// slices bounce through a regular sycl::malloc_device scratch buffer; plain allocations use q.memcpy.
inline void copy_slice(sycl::queue& q, bool to_dev, void* dev_ptr, uint8_t* host_ptr, size_t bytes, bool vmm,
                       uint8_t* scratch_dev, size_t scratch_bytes) {
    if (bytes == 0) return;
    if (!q.is_in_order()) throw std::invalid_argument("host cache: copy_slice requires an in-order queue");
#if defined(B70_HAS_L0_BCS_INTEROP)
    if (vmm) {
        if (!scratch_dev || scratch_bytes < 4) throw std::logic_error("host cache: missing VMM bounce scratch");
        constexpr size_t kWg = 256u;
        for (size_t off = 0; off < bytes; ) {
            const size_t chunk = std::min(scratch_bytes, bytes - off);
            uint8_t* vmm_c = static_cast<uint8_t*>(dev_ptr) + off;
            uint8_t* host_c = host_ptr + off;
            const bool word_ok =
                (((reinterpret_cast<uintptr_t>(vmm_c) | reinterpret_cast<uintptr_t>(scratch_dev) | chunk) & 3u) == 0u);
            auto launch_k = [&](const uint8_t* s, uint8_t* d) {
                if (word_ok) {
                    const size_t nw = chunk / 4u;
                    q.parallel_for(sycl::nd_range<1>(((nw + kWg - 1u) / kWg) * kWg, kWg),
                                   HcVmmCopyWordsK{reinterpret_cast<const uint32_t*>(s), reinterpret_cast<uint32_t*>(d), nw});
                } else {
                    q.parallel_for(sycl::nd_range<1>(((chunk + kWg - 1u) / kWg) * kWg, kWg),
                                   HcVmmCopyBytesK{s, d, chunk});
                }
            };
            if (to_dev) {
                q.memcpy(scratch_dev, host_c, chunk);
                launch_k(scratch_dev, vmm_c);
            } else {
                launch_k(vmm_c, scratch_dev);
                q.memcpy(host_c, scratch_dev, chunk);
            }
            off += chunk;
        }
        return;
    }
#else
    (void)vmm;
    (void)scratch_dev;
    (void)scratch_bytes;
#endif
    if (to_dev) q.memcpy(dev_ptr, host_ptr, bytes);
    else q.memcpy(host_ptr, dev_ptr, bytes);
}

// Emits K/V (+ Q8_0 scales) rows [0..pos) of one linear [rows, kv_dim] cache; scales are never VMM-backed.
template <class Emit>
inline void emit_kv(Emit&& emit, bool q8_kv, size_t pos, size_t kv_dim, void* k_f16, void* v_f16,
                    void* k_q8, void* k_sc, void* v_q8, void* v_sc) {
    const size_t elems = pos * kv_dim;
    if (!q8_kv) {
        emit(k_f16, elems * sizeof(sycl::half), true);
        emit(v_f16, elems * sizeof(sycl::half), true);
    } else {
        emit(k_q8, elems * sizeof(int8_t), true);
        emit(k_sc, (elems / 32u) * sizeof(sycl::half), false);
        emit(v_q8, elems * sizeof(int8_t), true);
        emit(v_sc, (elems / 32u) * sizeof(sycl::half), false);
    }
}

// Per-graph cache state. Token history is only recorded while the cache is active; any wide-batch call
// clears it so a snapshot can never pair a KV prefix with the wrong tokens (causal prefix guard).
struct GraphHostCache {
    HostPrefixCache cache;
    bool serve_mode = false;
    bool logged = false;
    bool warned = false;
    bool hist_ok = true;
    std::vector<int32_t> hist;
    PrefillCacheStats last{};

    bool active(int wide_slots) const noexcept { return wide_slots == 1 && cache.enabled(); }

    void init(const char* tag, int wide_slots) {
        const HostCacheEnvConfig ec = parse_host_cache_env(wide_slots, serve_mode);
        if (!warned) {
            if (ec.invalid_flag) std::fprintf(stderr, "[%s] unknown B70_HOST_CACHE=%s; using auto\n", tag, ec.raw_flag.c_str());
            if (ec.invalid_mb_flag)
                std::fprintf(stderr, "[%s] invalid B70_HOST_CACHE_MB=%s; using default 1024 MiB\n", tag, ec.raw_mb_flag.c_str());
            if (ec.invalid_min_flag)
                std::fprintf(stderr, "[%s] invalid B70_HOST_CACHE_MIN=%s; using default 16 tokens\n", tag, ec.raw_min_flag.c_str());
            warned = ec.invalid_flag || ec.invalid_mb_flag || ec.invalid_min_flag;
        }
        cache.configure(ec.enabled, ec.max_bytes, ec.min_tokens);
        if (!cache.enabled()) hist.clear();
        if (cache.enabled() && !logged) {
            logged = true;
            std::fprintf(stderr, "[%s] Host prefix cache enabled (budget=%zu MiB, min_tokens=%zu, pageable)\n",
                         tag, cache.max_bytes() >> 20, cache.min_tokens());
        }
    }
    void on_reset() noexcept { hist.clear(); hist_ok = true; }
    void on_tokens(int wide_slots, const int32_t* t, int M) {
        if (!active(wide_slots) || !hist_ok) return;
        try { hist.insert(hist.end(), t, t + M); } catch (...) { hist.clear(); hist_ok = false; }
    }
    void invalidate() noexcept { hist.clear(); hist_ok = false; }
};

// Key fields a lossless non-Qwen4 graph can change at runtime (no MoE pruning, no drafter, no BF16 wire).
inline HostCacheKey make_key(bool q8_kv) noexcept {
    HostCacheKey k{};
    k.q8_kv = q8_kv;
    k.esimd_hc_up = ::b70::esimd_hc_up_enabled();
    k.xebit4_int8 = ::b70::xebit4_int8_prefill_enabled();
    return k;
}

// G must provide (public): GraphHostCache hc; int hc_wide_slots() const; int hc_max_ctx() const;
// HostCacheKey hc_key() const; int hc_ranks() const; sycl::queue& hc_queue(int r);
// size_t hc_visit(int r, int pos, Fn fn) with fn(void* dev, size_t off, size_t bytes, bool vmm);
// void hc_copy(int r, bool to_dev, void* dev, uint8_t* host, size_t bytes, bool vmm);
// void hc_before_restore(int pos); void hc_after_restore(int pos); int current_pos(); forward_chunk; reset.
template <class G>
bool save_snapshot(G& g, int32_t next_tok) {
    GraphHostCache& hc = g.hc;
    if (!hc.active(g.hc_wide_slots()) || !hc.hist_ok) return false;
    const int pos = g.current_pos();
    if (pos <= 0 || pos > g.hc_max_ctx() || static_cast<size_t>(pos) < hc.cache.min_tokens()) return false;
    if (hc.hist.size() != static_cast<size_t>(pos)) return false;
    const HostCacheKey key = g.hc_key();
    const int nr = g.hc_ranks();
    std::vector<size_t> rank_bytes(static_cast<size_t>(nr), 0);
    size_t total = 0;
    HostCacheEntry entry;
    try {
        for (int r = 0; r < nr; ++r) {
            const size_t rb = g.hc_visit(r, pos, [](void*, size_t, size_t, bool) noexcept {});
            if (rb > std::numeric_limits<size_t>::max() - total) return false;
            rank_bytes[static_cast<size_t>(r)] = rb;
            total += rb;
        }
        if (!hc.cache.prepare_slot(key, hc.hist.data(), hc.hist.size(), total, next_tok)) return false;
        entry.key = key;
        entry.tokens = hc.hist;
        entry.next_tok = next_tok;
        entry.rank_blobs.resize(static_cast<size_t>(nr));
        for (int r = 0; r < nr; ++r) entry.rank_blobs[static_cast<size_t>(r)].resize(rank_bytes[static_cast<size_t>(r)]);
    } catch (const std::bad_alloc&) {
        return false;
    }
    for (int r = 0; r < nr; ++r) {
        with_host_cache_copy_batch(g.hc_queue(r), [&] {
            uint8_t* base = entry.rank_blobs[static_cast<size_t>(r)].data();
            const size_t got = g.hc_visit(r, pos, [&](void* dev_ptr, size_t off, size_t bytes, bool vmm) {
                g.hc_copy(r, /*to_dev=*/false, dev_ptr, base + off, bytes, vmm);
            });
            if (got != rank_bytes[static_cast<size_t>(r)]) throw std::logic_error("host cache: snapshot size drift");
        });
    }
    try {
        return hc.cache.insert(std::move(entry));
    } catch (const std::bad_alloc&) {
        return false;
    }
}

template <class G>
void restore_snapshot(G& g, const HostCacheEntry& entry) {
    const int pos = static_cast<int>(entry.tokens.size());
    if (pos <= 0 || pos > g.hc_max_ctx()) throw std::runtime_error("host cache: invalid cached prefix length");
    g.hc_before_restore(pos);
    for (int r = 0; r < g.hc_ranks(); ++r) {
        if (static_cast<size_t>(r) >= entry.rank_blobs.size()) throw std::runtime_error("host cache: rank count drift");
        uint8_t* base = const_cast<uint8_t*>(entry.rank_blobs[static_cast<size_t>(r)].data());
        const size_t blob = entry.rank_blobs[static_cast<size_t>(r)].count;
        if (g.hc_visit(r, pos, [](void*, size_t, size_t, bool) noexcept {}) != blob)
            throw std::runtime_error("host cache: snapshot layout mismatch");
        with_host_cache_copy_batch(g.hc_queue(r), [&] {
            g.hc_visit(r, pos, [&](void* dev_ptr, size_t off, size_t bytes, bool vmm) {
                g.hc_copy(r, /*to_dev=*/true, dev_ptr, base + off, bytes, vmm);
            });
        });
    }
    g.hc_after_restore(pos);
    g.hc.hist = entry.tokens;
    g.hc.hist_ok = true;
}

// Same contract as Qwen4Graph::prefill_tokens: restore only at cur_pos == 0 from an entry whose whole
// token list is a prefix of the prompt, evaluate the rest, keep the end state.
template <class G>
int32_t prefill(G& g, const int32_t* tokens, size_t n, int max_chunk, int chunk_cap) {
    GraphHostCache& hc = g.hc;
    hc.last = {};
    if (!tokens || n == 0) return -1;
    const int cur = g.current_pos();
    if (n > static_cast<size_t>(std::max(0, g.hc_max_ctx() - cur)))
        throw std::runtime_error("Context limit exceeded (" + std::to_string(g.hc_max_ctx()) + ")");
    const int eff_chunk = std::max(1, std::min(max_chunk, chunk_cap));
    size_t restored = 0;
    int32_t next_tok = -1;
    // Wave-10B: while sampling, never reuse a cached greedy next_tok; restore at most n - 1 tokens so the
    // last prompt token is evaluated and sampled at abs_pos n - 1, and never store a sampled next_tok.
    const bool sampling = g.sampling_active();
    const size_t lookup_n = sampling ? n - 1 : n;
    if (hc.active(g.hc_wide_slots()) && cur == 0 && lookup_n > 0) {
        if (const HostCacheEntry* hit = hc.cache.find_longest_prefix(g.hc_key(), tokens, lookup_n, /*touch=*/true, /*allow_exact_without_next=*/sampling)) {
            const double t0 = now_s();
            try {
                restore_snapshot(g, *hit);
            } catch (...) {
                try { g.reset(); } catch (...) {}
                throw;
            }
            hc.last.restore_ms = (now_s() - t0) * 1e3;
            restored = hit->tokens.size();
            if (restored == n) next_tok = hit->next_tok;
        }
    }
    if (restored < n) {
        struct FutureGuard {
            G& g;
            ~FutureGuard() { g.set_prefill_future_tokens(0); }
        } guard{g};
        size_t off = restored;
        while (off < n) {
            const int chunk = static_cast<int>(std::min<size_t>(static_cast<size_t>(eff_chunk), n - off));
            const bool is_last = (off + static_cast<size_t>(chunk) == n);
            const size_t rem = n - (off + static_cast<size_t>(chunk));
            g.set_prefill_future_tokens(rem > static_cast<size_t>(std::numeric_limits<int>::max())
                                            ? std::numeric_limits<int>::max() : static_cast<int>(rem));
            next_tok = g.forward_chunk(tokens + off, chunk, is_last);
            off += static_cast<size_t>(chunk);
        }
        if (hc.active(g.hc_wide_slots()) && !sampling) {
            const double t0 = now_s();
            if (save_snapshot(g, next_tok)) hc.last.keep_ms = (now_s() - t0) * 1e3;
        }
    }
    hc.last.restored = restored;
    hc.last.evaluated = n - restored;
    return next_tok;
}

} // namespace hc_glue
#endif // B70_OTHER_GRAPH_HOST_CACHE_GLUE

class DenseGraph final : public ModelGraph {
public:
    bool supports_sampling() const override { return true; }   // Wave-10B: single-sequence logits path
    static constexpr int MAX_WIDE_BATCH = 64;
    static constexpr int MAX_PREFILL_CHUNK = 256;
    static constexpr int MAX_BATCH = MAX_WIDE_BATCH;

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
        TpP2pDoubleBuffer p2p_partial{};
        uint16_t* d_host_wire = nullptr;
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
    QualityMode quality_mode_ = QualityMode::Lossless;
    // The engine resolves B70_TP_DECODE_WIRE and CLI overrides before setting decode_wire.
    DecodeWire decode_wire_ = DecodeWire::Auto;
    RuntimePromptLookup lookup_;
    int lookup_draft_k_ = 0;
    std::vector<int32_t> lookup_hist_;
    bool in_prefill_ = false;

    std::vector<DeviceContext> devs;
    std::vector<RankState> ranks;
    TPAllReduce allreduce;

    DenseGraph(const GGUFFile& gguf, const std::vector<int>& cards, int ctx_limit, bool use_q8_kv, int num_slots = 1)
        : cfg(gguf.cfg), wide_slots(std::max(1, std::min(num_slots, MAX_BATCH))), q8_kv(use_q8_kv), tp(static_cast<int>(cards.size())) {
        lookup_draft_k_ = wide_slots == 1 ? std::clamp(env_int("B70_PROMPT_LOOKUP", 0), 0, kVerifyChunkMax - 1) : 0;
        lookup_.configure(lookup_draft_k_);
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
            if (c < 0 || c >= static_cast<int>(gpus.size()) || std::count(cards.begin(), cards.end(), c) != 1) {
                throw std::runtime_error("Invalid or duplicate GPU card index " + std::to_string(c) +
                                         " (found " + std::to_string(gpus.size()) + " GPUs)");
            }
            devs.emplace_back(gpus[c], c);
        }
        ranks.resize(tp);
        const bool request_p2p = (tp > 1) && tp_p2p_env_enabled();
        const size_t max_rows = std::max<size_t>(MAX_PREFILL_CHUNK, wide_slots > 1 ? MAX_WIDE_BATCH : 1);
        const size_t partial_elems = (max_rows * static_cast<size_t>(cfg.n_embd) + 15u) & ~size_t{15};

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
            rk.d_tokens = devs[r].alloc_dev<int32_t>(MAX_PREFILL_CHUNK);
            rk.d_slots  = devs[r].alloc_dev<int32_t>(MAX_WIDE_BATCH);
            rk.d_pos    = devs[r].alloc_dev<int32_t>(MAX_WIDE_BATCH);
            rk.d_x      = devs[r].alloc_dev<float>(static_cast<size_t>(MAX_PREFILL_CHUNK) * cfg.n_embd);
            rk.d_norm   = devs[r].alloc_dev<float>(static_cast<size_t>(MAX_PREFILL_CHUNK) * cfg.n_embd);
            if (tp > 1) {
                const size_t alloc_elems = request_p2p ? 2u * partial_elems : partial_elems;
                auto* buf = devs[r].alloc_dev<float>(alloc_elems);
                if (request_p2p) rk.p2p_partial.bind(buf, partial_elems);
                rk.d_partial = request_p2p ? rk.p2p_partial.cur() : buf;
            }
            if (any_fused_qkv) rk.d_qkv = devs[r].alloc_dev<float>(static_cast<size_t>(MAX_PREFILL_CHUNK) * (q_dim_loc + 2 * kv_dim_loc));
            rk.d_q      = devs[r].alloc_dev<float>(static_cast<size_t>(MAX_PREFILL_CHUNK) * q_dim_loc);
            rk.d_k      = devs[r].alloc_dev<float>(static_cast<size_t>(MAX_PREFILL_CHUNK) * kv_dim_loc);
            rk.d_v      = devs[r].alloc_dev<float>(static_cast<size_t>(MAX_PREFILL_CHUNK) * kv_dim_loc);
            rk.d_attn   = devs[r].alloc_dev<float>(static_cast<size_t>(MAX_PREFILL_CHUNK) * q_dim_loc);
            if (has_moe) {
                rk.d_router_logits = devs[r].alloc_dev<float>(static_cast<size_t>(MAX_PREFILL_CHUNK) * cfg.expert_count);
                rk.d_exp_ids       = devs[r].alloc_dev<int32_t>(static_cast<size_t>(MAX_PREFILL_CHUNK) * cfg.expert_used_count);
                rk.d_exp_wts       = devs[r].alloc_dev<float>(static_cast<size_t>(MAX_PREFILL_CHUNK) * cfg.expert_used_count);
                rk.d_moe_act       = devs[r].alloc_dev<float>(static_cast<size_t>(MAX_PREFILL_CHUNK) * cfg.expert_used_count * cfg.expert_ff_len);
            } else {
                rk.d_gate = devs[r].alloc_dev<float>(static_cast<size_t>(MAX_PREFILL_CHUNK) * (2 * ff_local));
                rk.d_up   = devs[r].alloc_dev<float>(static_cast<size_t>(MAX_PREFILL_CHUNK) * ff_local);
                rk.d_act  = devs[r].alloc_dev<float>(static_cast<size_t>(MAX_PREFILL_CHUNK) * ff_local);
            }
            if (r == 0) {
                rk.d_argmax = devs[0].alloc_dev<int32_t>(MAX_WIDE_BATCH);
                rk.d_logits = devs[0].alloc_dev<float>(std::max<size_t>(kVerifyChunkMax, wide_slots > 1 ? MAX_WIDE_BATCH : 1) * cfg.vocab_size);
            }
            devs[r].q.wait_and_throw();
        }
        if (tp > 1) {
            allreduce.init(tp, partial_elems);
            const bool raw_l0 = allreduce.init_l0(devs);
            std::string why;
            std::array<float*, TP_MAX_RANKS> bufs{};
            for (int r = 0; r < tp; ++r) bufs[r] = ranks[r].d_partial;
            if (request_p2p && allreduce.init_p2p(devs, bufs, partial_elems, &why, /*enable_bf16_storage=*/true)) {
                std::fprintf(stderr, "[Dense] TP=%d Direct GPU P2P AllReduce enabled (%s barrier at decode)\n", tp,
                             allreduce.p2p_gpu_barrier_would_run(cfg.n_embd, devs[0].q) ? "GPU mailbox" : "host");
            } else {
                const size_t count = static_cast<size_t>(cfg.n_embd);
                if (count >= TP_BF16_WIRE_MIN_ELEMS && count % 16 == 0 && count <= allreduce.bf16_cap) {
                    for (int r = 0; r < tp; ++r) ranks[r].d_host_wire = devs[r].alloc_dev<uint16_t>(count);
                }
                std::fprintf(stderr, "[Dense] TP=%d Direct GPU P2P AllReduce %s (%s), %s host staging\n", tp,
                             request_p2p ? "unavailable" : "disabled", request_p2p ? why.c_str() : "B70_TP_P2P=0",
                             raw_l0 ? "raw Level Zero" : "SYCL");
            }
        }
        for (const auto& d : devs) {
            if (d.dev.has(sycl::aspect::ext_intel_free_memory) &&
                d.dev.get_info<sycl::ext::intel::info::device::free_memory>() < (size_t{512} << 20))
                throw std::runtime_error("Dense: less than 512 MiB free on card " + std::to_string(d.card_idx));
        }
        if (q8_kv) quality_mode_ = QualityMode::Balanced;
    }

    ~DenseGraph() override {
        for (auto& d : devs) {
            try { d.q.wait(); } catch (...) {}
        }
    }

    void reset() override {
        if (allreduce.has_p2p()) {
            for (auto& d : devs) d.q.wait_and_throw();
            for (auto& rk : ranks) {
                rk.p2p_partial.reset();
                rk.d_partial = rk.p2p_partial.cur();
            }
        }
        cur_pos = 0;
        lookup_hist_.clear();
        lookup_.clear();
        hc.on_reset();
    }
    bool set_runtime_option(const std::string& key, int val) override {
        if (key == "decode_wire") {
            if (cur_pos || val < 0 || val > 2) return false;
            const auto wire = static_cast<DecodeWire>(val);
            if (!decode_wire_allowed(wire, quality_mode_)) return false;
            decode_wire_ = wire;
            return true;
        }
        if (key != "prompt_lookup" || wide_slots != 1 || cur_pos != 0 || val < 0 || val >= kVerifyChunkMax)
            return false;
        lookup_draft_k_ = val;
        lookup_.configure(val);
        return true;
    }
    bool set_quality_mode(int mode, int /*speed_topk*/, float /*speed_delta*/) override {
        if (cur_pos || (mode != int(QualityMode::Lossless) && mode != int(QualityMode::Balanced)) ||
            (q8_kv && mode == int(QualityMode::Lossless))) return false;
        const auto next = static_cast<QualityMode>(mode);
        if (!decode_wire_allowed(decode_wire_, next)) return false;
        quality_mode_ = next;
        return true;
    }
    const char* decode_wire_active() const override {
        if (allreduce.has_p2p()) return decode_uses_bf16() ? "p2p-bf16" : "p2p-f32";
        return decode_uses_bf16() ? "bf16" : "f32";
    }
    int mtp_draft_count() const override { return lookup_draft_k_; }
    const char* spec_kind() const override { return lookup_draft_k_ > 0 ? "lookup" : "none"; }
    int current_pos() const override { return cur_pos; }

    // ---- Wave-10A host prefix cache: every layer's K/V rows [0..pos) on every TP rank (FP16 or Q8_0).
    hc_glue::GraphHostCache hc;
    void set_serve_mode(bool serve) override { hc.serve_mode = serve; hc.init("Dense", wide_slots); }
    bool supports_host_prefill() const override { return tp > 1 || hc.active(wide_slots); }
    PrefillCacheStats last_prefill_stats() const override { return hc.last; }
    int32_t prefill_tokens(const int32_t* tokens, size_t n, int max_chunk) override {
        const int start = cur_pos;
        if (lookup_draft_k_ > 0 && tokens && n <= size_t(slot_ctx - start)) lookup_hist_.reserve(size_t(start) + n);
        // A restored prefix bypasses forward_chunk. Include it exactly once, even on partial prefill.
        struct PrefillGuard {
            DenseGraph& g;
            int start;
            const int32_t* tokens;
            ~PrefillGuard() {
                g.in_prefill_ = false;
                const int committed = g.cur_pos - start;
                if (g.lookup_draft_k_ > 0 && committed > 0)
                    g.lookup_hist_.insert(g.lookup_hist_.end(), tokens, tokens + committed);
            }
        } guard{*this, start, tokens};
        in_prefill_ = true;
        return hc_glue::prefill(*this, tokens, n, max_chunk, MAX_PREFILL_CHUNK);
    }
    void finish_request() override {
        if (hc.active(wide_slots)) (void)hc_glue::save_snapshot(*this, /*next_tok=*/-1);
    }
    int hc_wide_slots() const noexcept { return wide_slots; }
    int hc_max_ctx() const noexcept { return slot_ctx; }
    HostCacheKey hc_key() const {
        auto key = hc_glue::make_key(q8_kv);
        key.quality_mode = int(quality_mode_);
        if (tp > 1) {
            key.decode_wire_req = static_cast<int32_t>(decode_wire_);
            key.bf16_wire = decode_uses_bf16();
        }
        return key;
    }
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
        for (auto& lw : ranks[static_cast<size_t>(r)].layers) {
            hc_glue::emit_kv(emit, q8_kv, static_cast<size_t>(pos), kv_dim, lw.k_f16, lw.v_f16, lw.k_q8, lw.k_sc,
                             lw.v_q8, lw.v_sc);
        }
        return off;
    }
    void hc_copy(int r, bool to_dev, void* dev_ptr, uint8_t* host_ptr, size_t bytes, bool /*vmm: plain alloc_dev KV*/) {
        hc_glue::copy_slice(devs[static_cast<size_t>(r)].q, to_dev, dev_ptr, host_ptr, bytes, false, nullptr, 0);
    }
    void hc_before_restore(int /*pos*/) { cur_pos = 0; }
    void hc_after_restore(int pos) { cur_pos = pos; }
    size_t total_vram_bytes() const override {
        size_t s = 0; for (const auto& d : devs) s += d.total_vram_bytes; return s;
    }
    bool supports_wide_batch() const override { return true; }
    int max_wide_slots() const override { return wide_slots; }
    int slot_ctx_limit() const override { return slot_ctx; }

private:
    void forward_rows(const int32_t* tokens, int M, int logits_rows) {
        if (M <= 0 || M > MAX_PREFILL_CHUNK) throw std::runtime_error("Invalid chunk size");
        if (M > slot_ctx - cur_pos) throw std::runtime_error("Context limit exceeded (" + std::to_string(slot_ctx) + ")");
        // Single-sequence verify uses decode-family arithmetic through the final projection.
        // Regular multi-row prefill retains its existing dispatch.
        VerifyScope scope(verify_mode_on() || (logits_rows > 1 && quality_mode_ == QualityMode::Lossless) || M == 1);
        run_layers(tokens, nullptr, nullptr, M, false);
        if (!logits_rows) {
            devs[0].q.wait_and_throw();  // The caller can now release its token buffer.
            return;
        }
        auto& q = devs[0].q;
        auto& r = ranks[0];
        const float* x = r.d_x + size_t(M - logits_rows) * cfg.n_embd;
        launch_rmsnorm(q, x, r.output_norm, r.d_norm, logits_rows, cfg.n_embd, cfg.rms_eps);
        launch_gemm(q, r.lm_head.type, r.lm_head.ptr, r.d_norm, r.d_logits, cfg.vocab_size, cfg.n_embd, logits_rows);
    }

    static bool is_stop(int32_t token, const std::vector<int32_t>* stops) {
        return stops && std::find(stops->begin(), stops->end(), token) != stops->end();
    }

    void forward_verify_batch(const int32_t* tokens, int M, int32_t* sampled, const std::vector<int32_t>* stops) {
        if (M < 1 || M > kVerifyChunkMax) throw std::invalid_argument("Dense: invalid verify width");
        forward_rows(tokens, M, M);
        auto& q = devs[0].q;
        auto& r = ranks[0];
        if (!sampling_active()) {
            launch_argmax_batched(q, r.d_logits, M, cfg.vocab_size, r.d_argmax);
            q.memcpy(sampled, r.d_argmax, size_t(M) * sizeof(*sampled)).wait_and_throw();
            return;
        }
        struct RestoreHistory {
            std::vector<int32_t>& hist;
            size_t size;
            ~RestoreHistory() { hist.resize(size); }
        } restore{sampling_history, sampling_history.size()};
        for (int m = 0; m < M; ++m) {
            sampled[m] = sample_last_row_1rank(q, r.d_logits + size_t(m) * cfg.vocab_size,
                                               cfg.vocab_size, cur_pos + m + 1);
            if (m + 1 == M || sampled[m] != tokens[m + 1] || is_stop(sampled[m], stops)) break;
            sampling_history.push_back(tokens[m + 1]);
        }
    }

    void commit_tokens(const int32_t* tokens, int n) {
        if (lookup_draft_k_ > 0 && !in_prefill_) lookup_hist_.insert(lookup_hist_.end(), tokens, tokens + n);
        cur_pos += n;
        hc.on_tokens(wide_slots, tokens, n);
    }

public:
    int32_t forward_chunk(const int32_t* tokens, int M, bool compute_logits) override {
        forward_rows(tokens, M, compute_logits ? 1 : 0);
        int32_t next_tok = -1;
        if (compute_logits) {
            auto& q = devs[0].q;
            auto& r = ranks[0];
            if (sampling_active()) next_tok = sample_last_row_1rank(q, r.d_logits, cfg.vocab_size, cur_pos + M);
            else {
                launch_argmax(q, r.d_logits, cfg.vocab_size, r.d_argmax);
                q.memcpy(&next_tok, r.d_argmax, sizeof(next_tok)).wait_and_throw();
            }
        }
        commit_tokens(tokens, M);
        return next_tok;
    }

    void decode_step_mtp(int32_t cur_tok, int max_new, std::vector<int32_t>& out_tokens,
                         int* out_drafted, int* out_accepted, const std::vector<int32_t>* stops) override {
        out_tokens.clear();
        if (out_drafted) *out_drafted = 0;
        if (out_accepted) *out_accepted = 0;
        if (max_new <= 0) return;
        const int cap = std::min({lookup_draft_k_, max_new - 1, slot_ctx - cur_pos - 1});
        int32_t batch[kVerifyChunkMax] = {cur_tok};
        const int nd = cap > 0 ? lookup_.propose(lookup_hist_.data(), int(lookup_hist_.size()),
                                                 cur_tok, cap, batch + 1) : 0;
        if (nd == 0) {
            out_tokens.assign(1, forward_chunk(&cur_tok, 1, true));
            return;
        }
        int32_t sampled[kVerifyChunkMax];
        forward_verify_batch(batch, nd + 1, sampled, stops);
        int accepted = 0;
        while (accepted < nd && !is_stop(sampled[accepted], stops) && sampled[accepted] == batch[accepted + 1])
            ++accepted;
        out_tokens.assign(sampled, sampled + accepted + 1);
        commit_tokens(batch, accepted + 1);
        if (out_drafted) *out_drafted = nd;
        if (out_accepted) *out_accepted = accepted;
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
        hc.invalidate(); // slot-0 KV no longer tracks the single-sequence token history
        run_layers(tokens, slots, pos_arr, B, true);

        auto& q0 = devs[0].q;
        auto& r0 = ranks[0];
        launch_rmsnorm(q0, r0.d_x, r0.output_norm, r0.d_norm, B, cfg.n_embd, cfg.rms_eps);
        launch_gemm(q0, r0.lm_head.type, r0.lm_head.ptr, r0.d_norm, r0.d_logits, cfg.vocab_size, cfg.n_embd, B);
        launch_argmax_batched(q0, r0.d_logits, B, cfg.vocab_size, r0.d_argmax);
        q0.memcpy(out_next_tokens, r0.d_argmax, sizeof(int32_t) * B).wait_and_throw();
    }

private:
    bool decode_uses_bf16() const {
        if (tp == 1 || !decode_wire_is_bf16(decode_wire_, quality_mode_)) return false;
        return allreduce.has_p2p() ? allreduce.p2p_bf16_would_run(cfg.n_embd, devs[0].q)
                                   : ranks[0].d_host_wire != nullptr;
    }

    // Reuse the shared reducer's register/subgroup properties and rank-pair sum.
    template<int TP, class Wire>
    struct P2pResidual : TpP2pReduceF32Kernel<TP, Wire> {
        void operator()(sycl::nd_item<1> it) const {
            const size_t i = it.get_global_linear_id();
            if (i < this->n4) {
                reinterpret_cast<sycl::float4*>(this->dst)[i] += this->template sum_at<sycl::float4>(i);
            } else {
                const size_t e = 4u * this->n4 + (i - this->n4);
                if (e < this->count) this->dst[e] += this->template sum_at<float>(e);
            }
        }
    };

    template<class Wire>
    sycl::event reduce_into_x(sycl::queue& q, const Wire* const* src, float* x, size_t count) const {
        const size_t n4 = count / 4, items = n4 + count % 4;
        constexpr size_t wg = TP_P2P_REDUCE_WG;
        const sycl::nd_range<1> range(((items + wg - 1) / wg) * wg, wg);
        if (tp == 2)
            return q.parallel_for(range, P2pResidual<2, Wire>{{src[0], src[1], nullptr, nullptr, x, n4, count}});
        return q.parallel_for(range, P2pResidual<4, Wire>{{src[0], src[1], src[2], src[3], x, n4, count}});
    }

    void sum_and_add_residual_rank(int r, size_t count, bool bf16) {
        auto& rk = ranks[r];
        auto& q = devs[r].q;
        if (allreduce.has_p2p()) {
            allreduce.allreduce_p2p_rank_custom(r, q, rk.p2p_partial.phase, count, []() noexcept {},
                [&](const auto* const* peers, float*) { return reduce_into_x(q, peers, rk.d_x, count); },
                nullptr, nullptr, TPAllReduce::DIAG_OTHER, bf16);
            rk.p2p_partial.flip();
            rk.d_partial = rk.p2p_partial.cur();
            // Scratch growth can wait on a queue while holding the shared pool mutex.
            // Publish every mailbox before any rank enters the next projection's allocator.
            if (allreduce.p2p_gpu_barrier_would_run(count, q))
                allreduce.barrier.arrive("Dense: peer aborted during mailbox submission");
        } else if (bf16) {
            auto* wire = rk.d_host_wire;
            auto* x = rk.d_x;
            launch_tp_pack_bf16(q, rk.d_partial, wire, count);
            allreduce.allreduce_sum_bf16_rank(r, q, wire, count, []() noexcept {});
            q.parallel_for(sycl::range<1>(count / 4), [=](sycl::id<1> i) {
                reinterpret_cast<sycl::float4*>(x)[i[0]] += tp_p2p_load_bf16x4(wire, i[0]);
            });
        } else {
            allreduce.sum_overwrite_rank(r, q, rk.d_partial, count);
            launch_add_inplace(q, rk.d_x, rk.d_partial, count);
        }
    }

    void run_layers(const int32_t* tokens, const int32_t* slots, const int32_t* pos_arr, int M, bool wide) {
        const int q_dim_loc = h_local * cfg.head_dim;
        const int kv_dim_loc = kv_local * cfg.head_dim;
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(cfg.head_dim));
        const size_t x_elems = static_cast<size_t>(M) * cfg.n_embd;

        const bool verify = verify_mode_on();
        const bool drafter = drafter_mode_on();
        const bool bf16 = !in_prefill_ && M == 1 && (wide ? pos_arr[0] : cur_pos) > 0 && decode_uses_bf16();
        auto submit_rank = [&](int r) {
            VerifyScope vs(verify);
            DrafterScope ds(drafter);
            auto& q = devs[r].q;
            auto& rk = ranks[r];
            InlineTokens8 in{};
            if (!wide && M <= 8) {
                std::copy_n(tokens, M, in.ids);
                launch_embed_lookup(q, rk.tok_embd.type, rk.tok_embd.ptr, nullptr, rk.d_x, M, cfg.n_embd, 1.0f, in);
            } else {
                q.memcpy(rk.d_tokens, tokens, sizeof(int32_t) * M);
                if (wide) {
                    q.memcpy(rk.d_slots, slots, sizeof(int32_t) * M);
                    q.memcpy(rk.d_pos, pos_arr, sizeof(int32_t) * M);
                }
                q.wait_and_throw();
                launch_embed_lookup(q, rk.tok_embd.type, rk.tok_embd.ptr, rk.d_tokens, rk.d_x, M, cfg.n_embd, 1.0f);
            }

            for (const auto& lw : rk.layers) {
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
                    } else {
                        launch_kv_write_q8(q, rk.d_k, rk.d_v, lw.k_q8, lw.k_sc, lw.v_q8, lw.v_sc, M, cur_pos, kv_local, cfg.head_dim);
                    }
                    // Flash decode and split-K choose a reduction tree using both width and position.
                    // Dispatch each verify query at its serial width and absolute position.
                    const int rows = verify_mode_on() ? 1 : M;
                    for (int m = 0; m < M; m += rows) {
                        const size_t off = size_t(m) * q_dim_loc;
                        if (!q8_kv)
                            launch_gqa_attn_impl<false>(q, rk.d_q + off, lw.k_f16, lw.v_f16, nullptr, nullptr, nullptr, nullptr,
                                                       rk.d_attn + off, rows, cur_pos + m, h_local, kv_local, cfg.head_dim, attn_scale, 0);
                        else
                            launch_gqa_attn_impl<true>(q, rk.d_q + off, nullptr, nullptr, lw.k_q8, lw.k_sc, lw.v_q8, lw.v_sc,
                                                      rk.d_attn + off, rows, cur_pos + m, h_local, kv_local, cfg.head_dim, attn_scale, 0);
                    }
                }

                if (tp == 1) launch_gemm(q, lw.wo.type, lw.wo.ptr, rk.d_attn, rk.d_x,       cfg.n_embd, q_dim_loc, M, nullptr, true);
                else         launch_gemm(q, lw.wo.type, lw.wo.ptr, rk.d_attn, rk.d_partial, cfg.n_embd, q_dim_loc, M, nullptr, false);
                if (tp > 1) sum_and_add_residual_rank(r, x_elems, bf16);

                launch_rmsnorm(q, rk.d_x, lw.ffn_norm, rk.d_norm, M, cfg.n_embd, cfg.rms_eps);
                if (lw.is_moe) {
                    int e_lo = r * exp_local;
                    int e_hi = e_lo + exp_local;
                    launch_gemm(q, lw.w_router.type, lw.w_router.ptr, rk.d_norm, rk.d_router_logits, cfg.expert_count, cfg.n_embd, M);
                    launch_moe_route(q, rk.d_router_logits, M, cfg.expert_count, cfg.expert_used_count,
                                     false, true, nullptr, rk.d_exp_ids, rk.d_exp_wts);
                    launch_moe_ffn(q, lw.w_gate_exps.type, lw.w_down_exps.type, false,
                                   lw.w_gate_exps.ptr, lw.fused_moe_gu ? nullptr : lw.w_up_exps.ptr, lw.w_down_exps.ptr,
                                   rk.d_norm, rk.d_exp_ids, rk.d_exp_wts, rk.d_moe_act,
                                   (tp == 1) ? rk.d_x : rk.d_partial,
                                   M, cfg.expert_used_count, cfg.expert_ff_len, cfg.n_embd, (tp == 1), e_lo, e_hi);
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
                if (tp > 1) sum_and_add_residual_rank(r, x_elems, bf16);
            }
            if (r > 0) q.wait_and_throw();
        };
        if (tp == 1) submit_rank(0);
        else allreduce.run_parallel(submit_rank);
    }
};

} // namespace b70
