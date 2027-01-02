#pragma once
// models/dense_graph.hpp — Unified Transformer Graph (llama, qwen2, qwen3, phi3, mistral3, qwen3moe)
// Backed by experiments/own-xpu-runtime/shared/:
//   - Native 1x / 2x / 4x Tensor Parallelism (0-ULP pairwise TPAllReduce)
//   - Xe2 XMX DPAS exact-split prefill & wide-batch GEMM (M >= 8)
//   - Native Wide Batching (up to 32 concurrent sequences with independent slot KV caches)
//   - Native Qwen3 MoE (qwen3moe) routed experts (fused or separate gate/up)

#ifndef B70_SHARED_HOST_ONLY
#include "model_sampling.hpp"
#include "prompt_lookup.hpp"
#include "device.hpp"
#include "gemv_plan_runtime.hpp"
#include "kernel_plan_config.hpp"
#include "tp_allreduce.hpp"
#include "xebit4_int8_mode.hpp"
#include "xe2_gemv.hpp"
#include "xe2_ops.hpp"
#ifndef B70_XE_LPG
#include "xe2_wide_splitk_gqa.hpp"
#endif
#include "hc_glue.hpp"
#include "dense_prefix_ckpt.hpp"
#include "prof_step.hpp"
#include "other_models_wide_cache_api.hpp"
#include "prefix_lcp_tracker.hpp"
#include "ram_integrity.hpp"
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "dense_tp_layout.hpp"

#ifndef B70_SHARED_HOST_ONLY
namespace b70 {

// ---- Wave-H1B: checksums of the saved K/V, also for Gemma4Graph.
// hc_glue.hpp saves and restores without them. A graph that has the two hooks below gets the drivers here instead, by overload
// resolution (they are the more constrained ones), wherever hc_glue::prefill() or hc_glue::save_snapshot() is called with it. The
// static_asserts after each graph make sure that it cannot lose them unnoticed.
namespace hc_glue {

template <class G>
concept ChecksSnapshots = requires(G& g, const HostCacheEntry* hit, HostCacheEntry entry) {
    { g.checked_hc_hit(hit) } -> std::same_as<const HostCacheEntry*>;
    { g.insert_hc_snapshot(std::move(entry), size_t{}) } -> std::same_as<bool>;
};

// Rows [0, ids.size()) of the slot that `view` shows, into the cache. False: not saved, and nothing lost.
template <ChecksSnapshots G, class View>
bool save_rows(G& g, const std::vector<int32_t>& ids, int32_t next_tok, size_t protect, View&& view,
               bool* already_present = nullptr) {
    if (already_present) *already_present = false;
    GraphHostCache& hc = g.hc;
    const int pos = static_cast<int>(ids.size());
    if (!hc.active(g.hc_wide_slots()) || pos <= 0 || pos > g.hc_max_ctx() || ids.size() < hc.cache.min_tokens()) return false;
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
        const size_t ov_before = hc.cache.skips_oversize();
        const size_t pr_before = hc.cache.skips_protected();
        if (!hc.cache.prepare_slot(key, ids.data(), ids.size(), total, next_tok, protect)) {
            if (already_present && total > 0 &&
                hc.cache.skips_oversize() == ov_before && hc.cache.skips_protected() == pr_before)
                *already_present = true;
            return false;
        }
        entry.key = key;
        entry.tokens = ids;
        entry.next_tok = next_tok;
        entry.rank_blobs.resize(static_cast<size_t>(nr));
        for (int r = 0; r < nr; ++r) entry.rank_blobs[static_cast<size_t>(r)].resize(rank_bytes[static_cast<size_t>(r)]);
    } catch (const std::bad_alloc&) {
        return false;
    }
    view([&] {
        for (int r = 0; r < nr; ++r) {
            with_host_cache_copy_batch(g.hc_queue(r), [&] {
                uint8_t* base = entry.rank_blobs[static_cast<size_t>(r)].data();
                const size_t got = g.hc_visit(r, pos, [&](void* dev_ptr, size_t off, size_t bytes, bool vmm) {
                    g.hc_copy(r, /*to_dev=*/false, dev_ptr, base + off, bytes, vmm);
                });
                if (got != rank_bytes[static_cast<size_t>(r)]) throw std::logic_error("host cache: snapshot size drift");
            });
        }
    });
    try {
        return g.insert_hc_snapshot(std::move(entry), protect);
    } catch (const std::bad_alloc&) {
        return false;
    }
}

// The rules of the unchecked save_snapshot().
template <ChecksSnapshots G>
bool save_snapshot(G& g, int32_t next_tok, size_t protected_prefix_len = 0, bool* already_present = nullptr) {
    if (already_present) *already_present = false;
    const GraphHostCache& hc = g.hc;
    if (g.last_req_cancelled() || !hc.hist_ok || hc.hist.size() != static_cast<size_t>(std::max(0, g.current_pos()))) return false;
    return save_rows(g, hc.hist, next_tok, protected_prefix_len, [](auto&& copy) { copy(); }, already_present);
}

// The rules of the unchecked prefill(). A snapshot that changed in memory is a miss (with B70_RAM_INTEGRITY_STRICT=1 an error).
template <ChecksSnapshots G>
int32_t prefill(G& g, const int32_t* tokens, size_t n, int max_chunk, int chunk_cap) {
    GraphHostCache& hc = g.hc;
    hc.last = {};
    mark_prefill_cancelled(g, false);
    if (!tokens || n == 0) return -1;
    const int cur = g.current_pos();
    const size_t prev_prompt_len = (cur == 0) ? 0 : hc.last_prompt_snapshot_len;
    if (cur == 0) hc.last_prompt_snapshot_len = 0;
    PromptProtectGuard prompt_guard{hc.last_prompt_snapshot_len};
    size_t commit_len = (cur == 0) ? 0 : prev_prompt_len;
    if (n > static_cast<size_t>(std::max(0, g.hc_max_ctx() - cur)))
        throw std::runtime_error("Context limit exceeded (" + std::to_string(g.hc_max_ctx()) + ")");
    const int eff_chunk = std::max(1, std::min(max_chunk, chunk_cap));
    size_t restored = 0;
    int32_t next_tok = -1;
    // Neither a sampled nor a constrained pick can come from the cache: evaluate the last row again.
    const bool sampling = g.sampling_active() || g.json_active();
    const size_t lookup_n = sampling ? n - 1 : n;
    if (hc.active(g.hc_wide_slots()) && cur == 0 && lookup_n > 0) {
        const HostCacheEntry* hit = g.checked_hc_hit(hc.cache.find_longest_prefix(g.hc_key(), tokens, lookup_n, /*touch=*/true,
                                                                                  /*allow_exact_without_next=*/sampling));
        if (hit) {
            const double t0 = now_s();
            try {
                restore_snapshot(g, *hit);
            } catch (...) {
                try { g.reset(); } catch (...) {}
                throw;
            }
            g.on_serial_restore(*hit);
            hc.last.restore_ms = (now_s() - t0) * 1e3;
            restored = hit->tokens.size();
            if (restored == n) {
                if (cancel_polled(g)) {
                    mark_prefill_cancelled(g, true);
                    hc.last.restored = restored;
                    hc.last.evaluated = 0;
                    return -1;
                }
                next_tok = hit->next_tok;
            }
            commit_len = restored;
        }
    }
    if (restored < n) {
        struct FutureGuard {
            G& g;
            ~FutureGuard() { g.set_prefill_future_tokens(0); }
        } guard{g};
        size_t off = restored;
        bool cancelled = false;
        while (off < n && !(cancelled = cancel_polled(g))) {
            const int chunk = static_cast<int>(std::min<size_t>(static_cast<size_t>(eff_chunk), n - off));
            const size_t rem = n - (off + static_cast<size_t>(chunk));
            g.set_prefill_future_tokens(rem > static_cast<size_t>(std::numeric_limits<int>::max())
                                            ? std::numeric_limits<int>::max() : static_cast<int>(rem));
            next_tok = g.forward_chunk(tokens + off, chunk, /*compute_logits=*/rem == 0);
            off += static_cast<size_t>(chunk);
        }
        if (cancelled || cancel_polled(g)) {   // the second poll: an X during the last chunk
            mark_prefill_cancelled(g, true);
            hc.last.restored = restored;
            hc.last.evaluated = off - restored;
            return -1;
        }
        // Gemma4 saves a sampled prompt itself, right after this call and with its last hidden row.
        const bool graph_saves = sampling && [&] {
            if constexpr (requires { g.exact_prefix_h_enabled_; })
                return g.exact_prefix_h_enabled_ && static_cast<size_t>(g.current_pos()) == n;
            else
                return false;
        }();
        if (hc.active(g.hc_wide_slots()) && !graph_saves) {
            const double t0 = now_s();
            // No protection here: the longer prompt of the next turn may replace the one of this turn.
            bool already_present = false;
            const bool saved = save_snapshot(g, sampling ? -1 : next_tok, /*protected_prefix_len=*/0, &already_present);
            if (saved) hc.last.keep_ms = (now_s() - t0) * 1e3;
            if (saved || already_present) commit_len = static_cast<size_t>(g.current_pos());
        }
    }
    hc.last.restored = restored;
    hc.last.evaluated = n - restored;
    if (!cancel_polled(g)) prompt_guard.commit(commit_len);
    return next_tok;
}

} // namespace hc_glue

// ---- Wave-H1B (serve `WR`), also for Gemma4Graph: the device half of a slot restore. The rest is in other_models_wide_cache_api.hpp.
namespace wide_prefix {
static_assert(kMinGainTokens == PrefixLcpTracker::kMinGainTokens);

// The rows of a checked snapshot to the K/V that the pointers of the graph show now.
template <class G>
void copy_to_device(G& g, const HostCacheEntry& entry) {
    const int pos = static_cast<int>(entry.tokens.size());
    if (entry.rank_blobs.size() != 1 || g.hc_ranks() != 1) throw std::runtime_error("host cache: rank count drift");
    uint8_t* base = const_cast<uint8_t*>(entry.rank_blobs[0].data());
    with_host_cache_copy_batch(g.hc_queue(0), [&] {
        g.hc_visit(0, pos, [&](void* dev_ptr, size_t off, size_t bytes, bool vmm) { g.hc_copy(0, /*to_dev=*/true, dev_ptr, base + off, bytes, vmm); });
    });
}

template <class G>
void check_layout(G& g, const HostCacheEntry& entry) {
    const int pos = static_cast<int>(entry.tokens.size());
    if (pos <= 0 || pos > g.hc_max_ctx() || entry.rank_blobs.size() != 1 ||
        g.hc_visit(0, pos, [](void*, size_t, size_t, bool) noexcept {}) != entry.rank_blobs[0].count)
        throw std::runtime_error("host cache: slot snapshot layout mismatch");
}

} // namespace wide_prefix

#if !defined(B70_XE_LPG) && !defined(ARCANE_DYNAMIC_PACKS)
// Wave-P2A (serve `FK`), also for Gemma4Graph: rows of one slot, read once into registers and stored to every destination slot, all
// planes in one launch. Spans and slots are read from device memory: a table in the kernel arguments, indexed at run time, would be
// copied to private memory.
namespace fork_kv {

template <class T>
struct ForkKvBroadcastKernel {
    static_assert(sizeof(T) == kWideBytes || sizeof(T) == kNarrowBytes);
    const ForkSpan* spans;
    const uint32_t* dst_slots;
    uint32_t n_spans, n_dst, src_slot;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<kLanes>};
    }

    static T load(const uint8_t* at) {
        T v{};
        std::memcpy(&v, at, sizeof(T));
        return v;
    }
    static void store(uint8_t* at, T v) { std::memcpy(at, &v, sizeof(T)); }

    void operator()(sycl::nd_item<1> it) const {
        const uint64_t group = it.get_group(0);
        const ForkSpan* const span = spans + find_span(spans, n_spans, group);
        uint8_t* const base = span->base;
        const uint64_t stride = span->slot_stride, bytes = span->bytes;
        constexpr uint64_t step = uint64_t(kLanes) * sizeof(T);
        const uint64_t o0 = item_offset(group - span->first_group, static_cast<uint32_t>(it.get_local_id(0)), sizeof(T));
        const uint64_t o1 = o0 + step, o2 = o1 + step, o3 = o2 + step;
        // bytes is a multiple of sizeof(T), so an element is wholly inside the rows or wholly outside.
        const bool b0 = o0 < bytes, b1 = o1 < bytes, b2 = o2 < bytes, b3 = o3 < bytes;
        const uint8_t* const src = base + src_slot * stride;
        static_assert(kItemReads == 4);
        T v0{}, v1{}, v2{}, v3{};
        if (b0) v0 = load(src + o0);
        if (b1) v1 = load(src + o1);
        if (b2) v2 = load(src + o2);
        if (b3) v3 = load(src + o3);
        for (uint32_t d = 0; d < n_dst; ++d) {
            uint8_t* const dst = base + dst_slots[d] * stride;
            if (b0) store(dst + o0, v0);
            if (b1) store(dst + o1, v1);
            if (b2) store(dst + o2, v2);
            if (b3) store(dst + o3, v3);
        }
    }
};

inline size_t scratch_bytes(const ForkPlan& plan) noexcept { return plan.span_bytes() + kMaxDst * sizeof(uint32_t); }

// Copies and waits. `scratch`: device memory of scratch_bytes(plan) that holds nothing live, so the fork allocates none.
inline void launch(sycl::queue& q, const ForkPlan& plan, int src_slot, const int* dst_slots, int n_dst, void* scratch) {
    if (!q.is_in_order()) throw std::invalid_argument("fork_kv::launch requires an in-order queue");
    std::vector<uint8_t> host(scratch_bytes(plan));   // read by the copy below until the wait
    std::copy_n(reinterpret_cast<const uint8_t*>(plan.spans.data()), plan.span_bytes(), host.data());
    std::array<uint32_t, kMaxDst> slots{};
    std::copy_n(dst_slots, n_dst, slots.begin());
    std::copy_n(reinterpret_cast<const uint8_t*>(slots.data()), sizeof(slots), host.data() + plan.span_bytes());
    auto* const spans = static_cast<const ForkSpan*>(scratch);
    auto* const slot_table = reinterpret_cast<const uint32_t*>(spans + plan.spans.size());
    auto run = [&]<class T>(const ForkSpan* first, uint32_t n, uint64_t groups) {
        if (n == 0) return;
        prof_emit(q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(groups) * kGroupItems, kGroupItems),
                                 ForkKvBroadcastKernel<T>{first, slot_table, n, static_cast<uint32_t>(n_dst),
                                                          static_cast<uint32_t>(src_slot)}));
    };
    try {
        q.memcpy(scratch, host.data(), host.size());
        run.template operator()<sycl::uint4>(spans, plan.n_wide, plan.wide_groups);
        run.template operator()<uint16_t>(spans + plan.n_wide, plan.n_narrow, plan.narrow_groups);
        q.wait_and_throw();
    } catch (...) {
        try { q.wait(); } catch (...) {}
        throw;
    }
}

} // namespace fork_kv
#endif

// Attention temperature (mistral3): row m of Q, already rotated, times compute_attn_temp_scale() of its position. Positions are
// d_pos[m], or pos0 + m without d_pos. A row in the first step keeps its bits, whatever shares the batch. No FP64.
struct AttnTempScaleKernel {
    struct DeviceFloatMath {
        static float log(float v) { return sycl::log(v); }
        static float floor(float v) { return sycl::floor(v); }
    };
    float* q_rows;
    const int32_t* d_pos;
    int total, q_dim, pos0, length;
    float temp_scale, offset, mag_scale;

    void operator()(sycl::nd_item<1> it) const {
        const int g = static_cast<int>(it.get_global_id(0));
        if (g >= total) return;
        float s = mag_scale;
        if (temp_scale != 0.0f) {
            const int m = g / q_dim;
            s *= compute_attn_temp_scale<DeviceFloatMath>(d_pos ? d_pos[m] : pos0 + m, offset, length, temp_scale);
        }
        if (s != 1.0f) q_rows[g] *= s;
    }
};

inline void launch_attn_temp_scale_q(sycl::queue& q, float* d_q, int M, int q_dim, const int32_t* d_pos, int pos0,
                                     const ModelConfig& cfg, bool apply_temp, float mag_scale = 1.0f) {
    constexpr int wg = 256;
    const int total = M * q_dim;
    const float t_scale = apply_temp ? cfg.attn_temp_scale : 0.0f;
    prof_emit(q.parallel_for(sycl::nd_range<1>(((total + wg - 1) / wg) * wg, wg),
                             AttnTempScaleKernel{d_q, d_pos, total, q_dim, pos0, cfg.attn_temp_length, t_scale,
                                                 cfg.attn_temp_offset, mag_scale}));
}

class DenseGraph final : public ModelGraph {
public:
    bool supports_prompt_lookup() const override { return wide_slots == 1; }
    bool supports_sampling() const override { return true; }   // Wave-10B: single-sequence logits path
    bool supports_json_schema() const override { return true; }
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
        b70::GqaSplitKWorkspace gqa_splitk_ws;
#ifdef B70_HAS_WIDE_SPLITK_GQA
        b70::wide_splitk_gqa::WideSplitKWorkspace wide_splitk_ws;
#endif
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
    std::array<int, MAX_WIDE_BATCH> wide_slot_len{};
    QualityMode quality_mode_ = QualityMode::Lossless;
    // The engine resolves B70_TP_DECODE_WIRE and CLI overrides before setting decode_wire.
    DecodeWire decode_wire_ = DecodeWire::Auto;
    RuntimePromptLookup lookup_;
    int lookup_draft_k_ = 0;
    std::vector<int32_t> lookup_hist_;
    bool in_prefill_ = false;
#ifdef B70_HAS_WIDE_SPLITK_GQA
    const bool wide_splitk_enabled_ = env_flag("ARC_WIDE_SPLITK", true);   // 0: launch_gqa_attn_wide_impl for every wide batch
    // 1 (default): also for Lossless (FP16 K/V only). ARC_WIDE_SPLITK_LOSSLESS=0 opts out; ARC_WIDE_SPLITK=0 overrides.
    const bool wide_splitk_lossless_enabled_ = env_flag("ARC_WIDE_SPLITK_LOSSLESS", true);
#endif

    std::vector<DeviceContext> devs;
    std::vector<RankState> ranks;
    TPAllReduce allreduce;

    // ckpt_digest (Issue #422): a StreamedWeightsDigest after init_from_gguf; the constructor registers and starts
    // it, feeds it as tensors land, and the caller finishes it. Null: the uploads release their own pages.
    DenseGraph(const GGUFFile& gguf, const std::vector<int>& cards, int ctx_limit, bool use_q8_kv, int num_slots = 1,
               pckpt::StreamedWeightsDigest* ckpt_digest = nullptr)
        : cfg(gguf.cfg), wide_slots(std::max(1, std::min(num_slots, MAX_BATCH))), q8_kv(use_q8_kv), tp(static_cast<int>(cards.size())) {
        lookup_draft_k_ = wide_slots == 1 ? std::clamp(env_int("B70_PROMPT_LOOKUP", 0), 0, kVerifyChunkMax - 1) : 0;
        lookup_.configure(lookup_draft_k_);
        has_moe = (cfg.expert_count > 0);
#ifdef B70_XE_LPG
        if (has_moe || tp != 1) throw std::invalid_argument("Xe-LPG supports only single-GPU dense models");
#endif
        if (tp != 1 && tp != 2 && tp != 4) {
            throw std::runtime_error("DenseGraph supports TP of 1, 2, or 4 (got " + std::to_string(tp) + ")");
        }
        slot_ctx = std::min(ctx_limit > 0 ? ctx_limit : 8192, cfg.max_ctx_train);
        if (ctx_limit > cfg.max_ctx_train) {
            std::fprintf(stderr, "[Dense] WARN: --ctx %d clamped to model context_length=%d\n", ctx_limit, cfg.max_ctx_train);
        }
        max_ctx = slot_ctx;
        validate_projections(gguf);
        if (q8_kv && (cfg.head_dim % 32 != 0)) {
            throw std::runtime_error("Q8 KV cache requires head_dim divisible by 32");
        }
        const auto layout = compute_tp_layout(cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, tp);
        if (!layout) {
            throw std::runtime_error("Model attention heads incompatible with TP=" + std::to_string(tp));
        }
        if (!has_moe && cfg.n_ff % tp != 0) {
            throw std::runtime_error("Model FFN dimension not divisible by TP=" + std::to_string(tp));
        }
        if (has_moe && cfg.expert_count % tp != 0) {
            throw std::runtime_error("MoE expert_count not divisible by TP=" + std::to_string(tp));
        }

        h_local  = layout->h_local;
        kv_local = layout->kv_local;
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
        apply_vram_caps_from_env(devs);   // B70_VRAM_CAP_MIB, by rank order. Before any sizing or allocation.
        ranks.resize(tp);
        const bool request_p2p = (tp > 1) && tp_p2p_env_enabled();
        const size_t max_rows = std::max<size_t>(MAX_PREFILL_CHUNK, wide_slots > 1 ? MAX_WIDE_BATCH : 1);
        const size_t partial_elems = (max_rows * static_cast<size_t>(cfg.n_embd) + 15u) & ~size_t{15};

        std::vector<uint8_t> stage(16u * 1024u * 1024u);
        // Issue #422: with a streamed weights digest, the digest releases each 16 MiB window once it is both hashed
        // and uploaded, so the uploads must not release pages themselves (that is what made the digest re-read
        // every weight byte from disk).
        const MappedFile* mf = ckpt_digest ? nullptr : &gguf.file;

        const TensorInfo& emb_ti = gguf.require("token_embd.weight");
        require_embed_lookup_supported(emb_ti.name, emb_ti.type);
        const TensorInfo& out_norm_ti = gguf.require("output_norm.weight");
        const TensorInfo* out_w_ti = gguf.find("output.weight");
        const bool has_any_rope_factor_tensor =
            gguf.find("rope_factors_short.weight") || gguf.find("rope_factors_long.weight") || gguf.find("rope_freqs.weight");
        if (cfg.arch == "mistral3" && has_any_rope_factor_tensor)
            throw std::runtime_error("Dense: mistral3 RoPE factor tensors are not supported");
        const TensorInfo* rope_ti = (slot_ctx > cfg.orig_ctx_len)
            ? gguf.find("rope_factors_long.weight")
            : gguf.find("rope_factors_short.weight");
        rope_factor_kind_ = rope_ti ? (slot_ctx > cfg.orig_ctx_len ? 2 : 1) : 0;
        rope_factor_count_ = rope_ti ? rope_ti->ne[0] * rope_ti->ne[1] * rope_ti->ne[2] * rope_ti->ne[3] : 0;
        if (rope_ti && rope_factor_count_ != static_cast<size_t>(cfg.rope_dim / 2))
            throw std::runtime_error("Dense: rope_factors tensor element count must equal rope_dim / 2");
        std::vector<float> yarn_factors;
        if (cfg.use_yarn_rope) {
            // ggml applies such a tensor on top of YaRN. No release has both, so the combination is refused, not guessed.
            if (has_any_rope_factor_tensor)
                throw std::runtime_error("Dense: RoPE factor tensors cannot be combined with YaRN metadata");
            yarn_factors = compute_yarn_rope_factors(cfg.rope_dim, cfg.rope_theta, cfg.yarn_factor, cfg.yarn_orig_ctx,
                                                     cfg.yarn_beta_fast, cfg.yarn_beta_slow, cfg.yarn_ext_factor);
            rope_factor_kind_ = 3;
            rope_factor_count_ = yarn_factors.size();
        }

        const int q_dim_loc = layout->q_dim_loc;
        const int kv_dim_loc = layout->kv_dim_loc;
        bool any_fused_qkv = false;

        // Every tensor a layer reads, resolved once (the upload below and the digest registration share it).
        struct LayerTensors {
            const TensorInfo* an = nullptr;
            const TensorInfo* fn = nullptr;
            const TensorInfo* qkv = nullptr;
            const TensorInfo* wq = nullptr;
            const TensorInfo* wk = nullptr;
            const TensorInfo* wv = nullptr;
            const TensorInfo* bq = nullptr;
            const TensorInfo* bk = nullptr;
            const TensorInfo* bv = nullptr;
            const TensorInfo* wo = nullptr;
            const TensorInfo* qn = nullptr;
            const TensorInfo* kn = nullptr;
            const TensorInfo* router = nullptr;
            bool moe = false;
            const TensorInfo* gu = nullptr;   // MoE fused gate/up experts
            const TensorInfo* ge = nullptr;   // MoE separate gate experts
            const TensorInfo* ue = nullptr;   // MoE separate up experts
            const TensorInfo* de = nullptr;   // MoE down experts
            const TensorInfo* wg = nullptr;   // dense FFN gate (null: ffn_up holds gate and up)
            const TensorInfo* wu = nullptr;
            const TensorInfo* wd = nullptr;
            // The tensors the upload reads, once each (biases are not read with a fused QKV).
            std::vector<const TensorInfo*> reads() const {
                std::vector<const TensorInfo*> v{an, fn};
                if (qkv) {
                    v.push_back(qkv);
                } else {
                    v.insert(v.end(), {wq, wk, wv, bq, bk, bv});
                }
                v.insert(v.end(), {wo, qn, kn});
                if (moe) v.insert(v.end(), {router, gu, ge, ue, de});
                else     v.insert(v.end(), {wg, wu, wd});
                v.erase(std::remove(v.begin(), v.end(), nullptr), v.end());
                return v;
            }
        };
        std::vector<LayerTensors> lts(static_cast<size_t>(std::max(cfg.n_layers, 0)));
        for (int l = 0; l < cfg.n_layers; ++l) {
            const std::string pre = "blk." + std::to_string(l) + ".";
            LayerTensors& t = lts[static_cast<size_t>(l)];
            t.an = &gguf.require(pre + "attn_norm.weight");
            t.fn = &gguf.require(pre + "ffn_norm.weight");
            t.qkv = gguf.find(pre + "attn_qkv.weight");
            t.wq = t.qkv ? nullptr : &gguf.require(pre + "attn_q.weight");
            t.wk = t.qkv ? nullptr : &gguf.require(pre + "attn_k.weight");
            t.wv = t.qkv ? nullptr : &gguf.require(pre + "attn_v.weight");
            t.bq = t.qkv ? nullptr : gguf.find(pre + "attn_q.bias");
            t.bk = t.qkv ? nullptr : gguf.find(pre + "attn_k.bias");
            t.bv = t.qkv ? nullptr : gguf.find(pre + "attn_v.bias");
            t.wo = &gguf.require(pre + "attn_output.weight");
            t.qn = gguf.find(pre + "attn_q_norm.weight");
            t.kn = gguf.find(pre + "attn_k_norm.weight");
            t.router = gguf.find(pre + "ffn_gate_inp.weight");
            t.moe = has_moe && t.router != nullptr;
            if (t.moe) {
                t.gu = gguf.find(pre + "ffn_gate_up_exps.weight");
                if (!t.gu) {
                    t.ge = &gguf.require(pre + "ffn_gate_exps.weight");
                    t.ue = &gguf.require(pre + "ffn_up_exps.weight");
                }
                t.de = &gguf.require(pre + "ffn_down_exps.weight");
            } else {
                t.router = nullptr;
                t.wg = gguf.find(pre + "ffn_gate.weight");
                t.wu = &gguf.require(pre + "ffn_up.weight");
                t.wd = &gguf.require(pre + "ffn_down.weight");
            }
        }

        // Upload units: -1 embedding (+ rope factors), 0..L-1 the layers, L the output norm, L + 1 the LM head.
        // The output norm and LM head go after the layers (neither is read by a layer). With a streamed digest the
        // units are taken in file order (shard, then byte offset of the unit's first tensor), so the uploads and the
        // hash worker sweep the file in the same direction; GGUF writers often store output.weight first and the
        // layers in name order (blk.0, blk.1, blk.10, ...).
        const int unit_out_norm = cfg.n_layers, unit_lm_head = cfg.n_layers + 1;
        std::vector<int> units;
        units.reserve(static_cast<size_t>(cfg.n_layers) + 3u);
        units.push_back(-1);
        for (int l = 0; l < cfg.n_layers; ++l) units.push_back(l);
        units.push_back(unit_out_norm);
        if (out_w_ti) units.push_back(unit_lm_head);
        if (ckpt_digest) {
            auto file_pos = [&](const TensorInfo* t) -> std::pair<size_t, uintptr_t> {
                const MappedFile* owner = t->file_ptr ? t->file_ptr : &gguf.file;
                size_t s = (owner == &gguf.file) ? 0 : gguf.extra_files.size() + 1;
                for (size_t i = 0; s != 0 && i < gguf.extra_files.size(); ++i)
                    if (owner == gguf.extra_files[i].get()) s = i + 1;
                const auto p = reinterpret_cast<uintptr_t>(t->host_ptr);
                const auto b = reinterpret_cast<uintptr_t>(owner->data);
                return {s, (owner->data && p >= b) ? p - b : p};
            };
            auto unit_pos = [&](int u) {
                if (u < 0) return file_pos(&emb_ti);
                if (u == unit_out_norm) return file_pos(&out_norm_ti);
                if (u == unit_lm_head) return file_pos(out_w_ti);
                std::pair<size_t, uintptr_t> best{std::numeric_limits<size_t>::max(), 0};
                for (const TensorInfo* t : lts[static_cast<size_t>(u)].reads()) best = std::min(best, file_pos(t));
                return best;
            };
            std::vector<std::pair<std::pair<size_t, uintptr_t>, int>> keyed;
            keyed.reserve(units.size());
            for (int u : units) keyed.push_back({unit_pos(u), u});
            std::stable_sort(keyed.begin(), keyed.end(),
                             [](const auto& a, const auto& b) { return a.first < b.first; });
            for (size_t i = 0; i < units.size(); ++i) units[i] = keyed[i].second;

            // Register every read the last rank makes (the digest releases a window after the last one), then
            // start hashing. From here an exception unwinds through ~StreamedWeightsDigest, which joins the worker.
            ckpt_digest->expect_tensor(emb_ti);
            if (rope_ti) ckpt_digest->expect_tensor(*rope_ti);
            for (const LayerTensors& t : lts)
                for (const TensorInfo* ti : t.reads()) ckpt_digest->expect_tensor(*ti);
            ckpt_digest->expect_tensor(out_norm_ti);
            if (out_w_ti) ckpt_digest->expect_tensor(*out_w_ti);
            ckpt_digest->start();
        }
        // After the last read of `ti` (rank tp - 1 reads each tensor last).
        auto uploaded = [&](int r, const TensorInfo* ti) {
            if (ckpt_digest && ti && r == tp - 1) ckpt_digest->on_tensor_uploaded(*ti);
        };

        for (int r = 0; r < tp; ++r) ranks[r].layers.resize(cfg.n_layers);

        auto upload_layer = [&](int l) {
            const LayerTensors& t = lts[static_cast<size_t>(l)];
            for (int r = 0; r < tp; ++r) {
                auto& lw = ranks[r].layers[l];
                const MappedFile* mf_r = (r == tp - 1) ? mf : nullptr;

                lw.attn_norm = devs[r].upload_f32(*t.an);
                uploaded(r, t.an);
                lw.ffn_norm  = devs[r].upload_f32(*t.fn);
                uploaded(r, t.fn);

                const auto rows = layout->rows(r, t.qkv != nullptr);
                if (t.qkv) {
                    if (tp == 1) {
                        lw.fused_qkv = true; any_fused_qkv = true;
                        lw.wqkv = devs[r].upload_weight(*t.qkv, stage, mf_r);
                    } else {
                        lw.wq = devs[r].upload_weight_row_slice(*t.qkv, rows.q, q_dim_loc, stage, nullptr);
                        lw.wk = devs[r].upload_weight_row_slice(*t.qkv, rows.k, kv_dim_loc, stage, nullptr);
                        lw.wv = devs[r].upload_weight_row_slice(*t.qkv, rows.v, kv_dim_loc, stage, mf_r);
                    }
                    uploaded(r, t.qkv);
                } else {
                    if (tp == 1) {
                        lw.wq = devs[r].upload_weight(*t.wq, stage, mf_r);
                        lw.wk = devs[r].upload_weight(*t.wk, stage, mf_r);
                        lw.wv = devs[r].upload_weight(*t.wv, stage, mf_r);
                        if (t.bq) lw.bq = devs[r].upload_f32(*t.bq);
                        if (t.bk) lw.bk = devs[r].upload_f32(*t.bk);
                        if (t.bv) lw.bv = devs[r].upload_f32(*t.bv);
                    } else {
                        lw.wq = devs[r].upload_weight_row_slice(*t.wq, rows.q, q_dim_loc, stage, mf_r);
                        lw.wk = devs[r].upload_weight_row_slice(*t.wk, rows.k, kv_dim_loc, stage, mf_r);
                        lw.wv = devs[r].upload_weight_row_slice(*t.wv, rows.v, kv_dim_loc, stage, mf_r);
                        if (t.bq) lw.bq = devs[r].upload_f32(*t.bq, rows.q, q_dim_loc);
                        if (t.bk) lw.bk = devs[r].upload_f32(*t.bk, rows.k, kv_dim_loc);
                        if (t.bv) lw.bv = devs[r].upload_f32(*t.bv, rows.v, kv_dim_loc);
                    }
                    for (const TensorInfo* ti : {t.wq, t.wk, t.wv, t.bq, t.bk, t.bv}) uploaded(r, ti);
                }

                if (tp == 1) lw.wo = devs[r].upload_weight(*t.wo, stage, mf_r);
                else         lw.wo = devs[r].upload_weight_col_slice(*t.wo, rows.q, q_dim_loc, stage, mf_r);
                uploaded(r, t.wo);
                if (t.qn) lw.q_norm = devs[r].upload_f32(*t.qn);
                if (t.kn) lw.k_norm = devs[r].upload_f32(*t.kn);
                uploaded(r, t.qn);
                uploaded(r, t.kn);

                if (t.moe) {
                    lw.is_moe = true;
                    lw.w_router = devs[r].upload_weight(*t.router, stage, mf_r);
                    uploaded(r, t.router);
                    if (t.gu) {
                        lw.fused_moe_gu = true;
                        lw.w_gate_exps = (tp == 1)
                            ? devs[r].upload_weight(*t.gu, stage, mf_r)
                            : devs[r].upload_weight_expert_slice(*t.gu, r * exp_local, exp_local, stage, mf_r);
                        uploaded(r, t.gu);
                    } else {
                        lw.w_gate_exps = (tp == 1)
                            ? devs[r].upload_weight(*t.ge, stage, mf_r)
                            : devs[r].upload_weight_expert_slice(*t.ge, r * exp_local, exp_local, stage, mf_r);
                        uploaded(r, t.ge);
                        lw.w_up_exps = (tp == 1)
                            ? devs[r].upload_weight(*t.ue, stage, mf_r)
                            : devs[r].upload_weight_expert_slice(*t.ue, r * exp_local, exp_local, stage, mf_r);
                        uploaded(r, t.ue);
                    }
                    lw.w_down_exps = (tp == 1)
                        ? devs[r].upload_weight(*t.de, stage, mf_r)
                        : devs[r].upload_weight_expert_slice(*t.de, r * exp_local, exp_local, stage, mf_r);
                    uploaded(r, t.de);
                } else {
                    if (t.wg) {
                        lw.fused_ffn = false;
                        if (tp == 1) {
                            lw.wgate = devs[r].upload_weight(*t.wg, stage, mf_r);
                            lw.wup   = devs[r].upload_weight(*t.wu, stage, mf_r);
                        } else {
                            lw.wgate = devs[r].upload_weight_row_slice(*t.wg, r * ff_local, ff_local, stage, mf_r);
                            lw.wup   = devs[r].upload_weight_row_slice(*t.wu, r * ff_local, ff_local, stage, mf_r);
                        }
                        uploaded(r, t.wg);
                    } else {
                        if (tp == 1) {
                            lw.fused_ffn = true;
                            lw.wup = devs[r].upload_weight(*t.wu, stage, mf_r);
                        } else {
                            lw.fused_ffn = false;
                            lw.wgate = devs[r].upload_weight_row_slice(*t.wu, r * ff_local, ff_local, stage, nullptr);
                            lw.wup   = devs[r].upload_weight_row_slice(*t.wu, cfg.n_ff + r * ff_local, ff_local, stage, mf_r);
                        }
                    }
                    uploaded(r, t.wu);   // after its last read (wup), also when it holds gate and up
                    if (tp == 1) lw.wdown = devs[r].upload_weight(*t.wd, stage, mf_r);
                    else         lw.wdown = devs[r].upload_weight_col_slice(*t.wd, r * ff_local, ff_local, stage, mf_r);
                    uploaded(r, t.wd);
                }

                alloc_layer_kv(r, lw);
                devs[r].q.wait();
            }
        };

        for (const int u : units) {
            if (u < 0) {
                for (int r = 0; r < tp; ++r) {
                    const MappedFile* mf_r = (r == tp - 1) ? mf : nullptr;
                    ranks[r].tok_embd = devs[r].upload_weight(emb_ti, stage, mf_r);
                    uploaded(r, &emb_ti);
                    if (rope_ti) ranks[r].rope_factors = devs[r].upload_f32(*rope_ti);
                    uploaded(r, rope_ti);
                    if (!yarn_factors.empty()) {
                        ranks[r].rope_factors = devs[r].alloc_dev<float>(yarn_factors.size());
                        devs[r].q.memcpy(ranks[r].rope_factors, yarn_factors.data(), yarn_factors.size() * sizeof(float))
                            .wait_and_throw();
                    }
                }
            } else if (u == unit_out_norm) {
                ranks[0].output_norm = devs[0].upload_f32(out_norm_ti);
                if (ckpt_digest) ckpt_digest->on_tensor_uploaded(out_norm_ti);
            } else if (u == unit_lm_head) {
                ranks[0].lm_head = devs[0].upload_weight(*out_w_ti, stage, mf);
                if (ckpt_digest) ckpt_digest->on_tensor_uploaded(*out_w_ti);
            } else {
                upload_layer(u);
            }
        }
        if (!out_w_ti) ranks[0].lm_head = ranks[0].tok_embd;

        for (int r = 0; r < tp; ++r) {
            alloc_rank_scratch(r, any_fused_qkv, partial_elems, request_p2p);
            devs[r].q.wait_and_throw();
        }
        if (tp > 1) {
            allreduce.init(tp, partial_elems);
            const bool raw_l0 = allreduce.init_l0(devs);
            std::string why;
            std::array<float*, TP_MAX_RANKS> bufs{};
            for (int r = 0; r < tp; ++r) bufs[r] = ranks[r].d_partial;
            if (request_p2p && allreduce.init_p2p(devs, bufs, partial_elems, &why, /*enable_bf16_storage=*/wide_slots == 1)) {
                std::fprintf(stderr, "[Dense] TP=%d Direct GPU P2P AllReduce enabled (%s barrier at decode)\n", tp,
                             allreduce.p2p_gpu_barrier_would_run(cfg.n_embd, devs[0].q) ? "GPU mailbox" : "host");
            } else {
                const size_t count = static_cast<size_t>(cfg.n_embd);
                if (wide_slots == 1 && count >= TP_BF16_WIRE_MIN_ELEMS && count % 16 == 0 && count <= allreduce.bf16_cap) {
                    // Lookup can be enabled or widened after construction.
                    for (int r = 0; r < tp; ++r) ranks[r].d_host_wire = devs[r].alloc_dev<uint16_t>(host_wire_elems());
                }
                std::fprintf(stderr, "[Dense] TP=%d Direct GPU P2P AllReduce %s (%s), %s host staging\n", tp,
                             request_p2p ? "unavailable" : "disabled", request_p2p ? why.c_str() : "B70_TP_P2P=0",
                             raw_l0 ? "raw Level Zero" : "SYCL");
            }
        }
        check_free_mem();
        if (q8_kv) quality_mode_ = QualityMode::Balanced;
    }

    // Wave-H1B: everything a graph on one card needs to come back without its GGUF (serve `PARK`). The weights are visited in one fixed
    // order (visit_weights), and blob_of says which slab each of them came from. Descriptors and flags stay in `weights`, whose pointers
    // are null.
    struct ParkedImage {
        ModelConfig cfg;
        struct Weights {
            DevWeight tok_embd, lm_head;
            float* output_norm = nullptr;
            float* rope_factors = nullptr;
            std::vector<LayerShard> layers;
        } weights;
        std::vector<uint32_t> blob_of;
        std::vector<park::Slab> slabs;
        size_t anonymous_bytes = 0;
        size_t rope_factor_count = 0;
        int rope_factor_kind = 0;
        DecodeWire decode_wire = DecodeWire::Auto;
        int lookup_draft_k = 0;
        sampler::SamplingParams sampling;
    };

    // Wave-H1B (serve `UNPARK`): the same graph from RAM. Nothing here opens a file. The image is only read: whatever fails, it is as
    // before and can be used again, and what this constructor put on the card is freed.
    DenseGraph(const ParkedImage& image, const std::vector<int>& cards, int ctx_limit, bool use_q8_kv, int num_slots, QualityMode mode)
        : cfg(image.cfg), wide_slots(std::max(1, std::min(num_slots, MAX_BATCH))), q8_kv(use_q8_kv) {
        if (cards.size() != 1) throw std::invalid_argument("Dense: a parked model comes back on one card");
        if (mode != QualityMode::Balanced && (mode != QualityMode::Lossless || q8_kv))
            throw std::invalid_argument("Dense: a parked model comes back lossless (FP16 KV) or balanced");
        if (q8_kv && cfg.head_dim % 32 != 0) throw std::invalid_argument("Q8 KV cache requires head_dim divisible by 32");
        lookup_draft_k_ = wide_slots == 1 ? image.lookup_draft_k : 0;
        lookup_.configure(lookup_draft_k_);
        has_moe = cfg.expert_count > 0;
        slot_ctx = max_ctx = std::min(ctx_limit > 0 ? ctx_limit : 8192, cfg.max_ctx_train);
        if (ctx_limit > cfg.max_ctx_train) {
            std::fprintf(stderr, "[Dense] WARN: --ctx %d clamped to model context_length=%d\n", ctx_limit, cfg.max_ctx_train);
        }
        // The GGUF has one table of rope factors per context class, and only the one in use was parked. YaRN's (kind 3) fits all.
        rope_factor_kind_ = image.rope_factor_kind;
        rope_factor_count_ = image.rope_factor_count;
        if (rope_factor_kind_ != 0 && rope_factor_kind_ != 3 && (rope_factor_kind_ == 2) != (slot_ctx > cfg.orig_ctx_len))
            throw std::invalid_argument("Dense: this context size needs other rope factors than the parked ones");
        const auto layout = compute_tp_layout(cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, 1);
        if (!layout) throw std::invalid_argument("Dense: invalid GQA geometry");
        h_local = layout->h_local;
        kv_local = layout->kv_local;
        ff_local = has_moe ? cfg.expert_ff_len : cfg.n_ff;
        exp_local = cfg.expert_count;
        park::verify_slabs(image.slabs);   // all of it, before the card is touched

        const auto gpus = enumerate_intel_gpus();
        if (cards[0] < 0 || cards[0] >= static_cast<int>(gpus.size()))
            throw std::runtime_error("Invalid GPU card index " + std::to_string(cards[0]) + " (found " + std::to_string(gpus.size()) + " GPUs)");
        devs.emplace_back(gpus[static_cast<size_t>(cards[0])], cards[0]);
        apply_vram_caps_from_env(devs);
        ranks.resize(1);
        auto& rk = ranks[0];
        rk.tok_embd = image.weights.tok_embd;
        rk.lm_head = image.weights.lm_head;
        rk.layers = image.weights.layers;

        std::vector<uint8_t> stage(16u * 1024u * 1024u);
        std::vector<uint8_t*> on_card;
        on_card.reserve(image.slabs.size());
        for (const park::Slab& slab : image.slabs) {
            on_card.push_back(devs[0].alloc_dev<uint8_t>(slab.data.count));
            devs[0].upload_bytes_staged(on_card.back(), slab.data.data(), slab.data.count, stage);
        }
        size_t at = 0;
        visit_weights(rk, cfg, rope_factor_count_, [&](auto*& ptr, size_t) {
            const uint32_t blob = image.blob_of.at(at++);
            ptr = blob == park::kNoBlob ? nullptr : reinterpret_cast<std::remove_reference_t<decltype(ptr)>>(on_card.at(blob));
        });
        if (at != image.blob_of.size()) throw std::logic_error("Dense: parked weights do not match the model");

        bool any_fused_qkv = false;
        for (auto& lw : rk.layers) {
            any_fused_qkv |= lw.fused_qkv;
            alloc_layer_kv(0, lw);
        }
        alloc_rank_scratch(0, any_fused_qkv, 0, false);
        devs[0].q.wait_and_throw();
        check_free_mem();
        quality_mode_ = mode;
        decode_wire_ = image.decode_wire;
        set_sampling(image.sampling);
    }

    ~DenseGraph() override {
        for (auto& d : devs) {
            try { d.q.wait(); } catch (...) {}
        }
        try { prof_.report(); } catch (...) {}
#if !defined(B70_XE_LPG) && !defined(ARCANE_DYNAMIC_PACKS)
        if (parked_)
            for (auto& d : devs) release_kernel_scratch(d.q);
#endif
    }

    // ---- Wave-H1B: PARK. See other_park_dense_weights().
    bool supports_park() const {
#if !defined(B70_XE_LPG) && !defined(ARCANE_DYNAMIC_PACKS)
        return tp == 1 && park_on_ && !ckpt_enabled_ && !supports_vision();
#else
        return false;
#endif
    }
    // The weights to anonymous memory, bit for bit, with their checksums. Only the destructor behaves differently afterwards: it also
    // frees the scratch that the kernels keep for this queue. Not parked: sequences, K/V, the host prefix cache with its checksums and
    // the prompts seen by WR. They go with the graph.
    void park_weights(ParkedImage& image) {
        if (!supports_park()) throw std::logic_error("Dense: this graph cannot be parked");
        auto& rk = ranks[0];
        std::vector<park::BufferRef> refs;
        visit_weights(rk, cfg, rope_factor_count_, [&](auto*& ptr, size_t bytes) { refs.push_back({ptr, bytes}); });
        auto plan = park::plan_blobs(refs);
        const size_t need = park::anonymous_bytes(plan.blobs);
        if (const size_t free = park::mem_available_bytes(); !park::ram_fits(need, free))
            throw std::runtime_error("not enough RAM to park: " + std::to_string(need >> 20) + " MiB of weights, " +
                                     std::to_string(free >> 20) + " MiB available, 2 GiB have to stay free");
        ParkedImage out;
        out.cfg = cfg;
        out.slabs.reserve(plan.blobs.size());
        auto& q = devs[0].q;
        for (const park::BufferRef& b : plan.blobs) {
            park::Slab& slab = out.slabs.emplace_back();
            slab.data.resize(b.bytes);
            with_host_cache_copy_batch(q, [&] { q.memcpy(slab.data.data(), b.ptr, b.bytes); });
            slab.seal();
        }
        out.weights = {rk.tok_embd, rk.lm_head, rk.output_norm, rk.rope_factors, rk.layers};
        for (auto& lw : out.weights.layers) {
            lw.k_f16 = lw.v_f16 = lw.k_sc = lw.v_sc = nullptr;
            lw.k_q8 = lw.v_q8 = nullptr;
        }
        visit_weights(out.weights, cfg, rope_factor_count_, [](auto*& ptr, size_t) { ptr = nullptr; });
        out.blob_of = std::move(plan.blob_of);
        out.anonymous_bytes = need;
        out.rope_factor_count = rope_factor_count_;
        out.rope_factor_kind = rope_factor_kind_;
        out.decode_wire = decode_wire_;
        out.lookup_draft_k = lookup_draft_k_;
        out.sampling = get_sampling();
        image = std::move(out);
        parked_ = true;
    }

    void reset() override {
        if (allreduce.has_p2p()) {
            for (auto& d : devs) d.q.wait_and_throw();
            for (auto& rk : ranks) {
                rk.p2p_partial.reset();
                rk.d_partial = rk.p2p_partial.cur();
            }
        }
        wide_slot_len.fill(0);
        clear_serial_state();
        reset_slot_prefixes(*this);
    }
    bool set_runtime_option(const std::string& key, int val) override {
        if (key == "decode_wire") {
            if (has_live_slots() || val < 0 || val > 2) return false;
            const auto wire = static_cast<DecodeWire>(val);
            if (!decode_wire_allowed(wire, quality_mode_) || (wide_slots > 1 && wire == DecodeWire::BF16)) return false;
            decode_wire_ = wire;
            return true;
        }
        if (key != "prompt_lookup" || wide_slots != 1 || has_live_slots() || val < 0 || val >= kVerifyChunkMax)
            return false;
        lookup_draft_k_ = val;
        lookup_.configure(val);
        return true;
    }
    bool set_quality_mode(int mode, int /*speed_topk*/, float /*speed_delta*/) override {
        if (has_live_slots() || (mode != int(QualityMode::Lossless) && mode != int(QualityMode::Balanced)) ||
            (q8_kv && mode == int(QualityMode::Lossless))) return false;
        const auto next = static_cast<QualityMode>(mode);
        if (!decode_wire_allowed(decode_wire_, next)) return false;
        quality_mode_ = next;
        hc.last_prompt_snapshot_len = 0;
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
    void set_serve_mode(bool serve) override {
        hc.serve_mode = serve;
        hc.init("Dense", hc_wide_slots());
        sync_hc_checks(*this);
    }
    // Validate the whole prompt before splitting it, even with the host cache disabled.
    bool supports_host_prefill() const override { return true; }
    int supports_host_cache() const override { return hc.active(hc_wide_slots()) ? 1 : 0; }
    size_t min_uncommitted_kv_bytes_per_rank(size_t /*rank*/ = 0) const override { return 0; }
    PrefillCacheStats last_prefill_stats() const override { return hc.last; }
    int32_t prefill_tokens(const int32_t* tokens, size_t n, int max_chunk) override {
        // Wave-18N: a checkpoint staged by PC load lives until this prefill at most. Take it before anything can throw.
        std::optional<PrefixCkptArmed> armed;
        if (armed_ckpt_) {
            armed.emplace(std::move(*armed_ckpt_));
            armed_ckpt_.reset();
        }
        const int start = cur_pos;
        if (n > size_t(slot_ctx - start)) throw std::runtime_error("Dense: context limit exceeded");
        validate_input_tokens(tokens, n);
        if (lookup_draft_k_ > 0) lookup_hist_.reserve(size_t(start) + n);
        if (ckpt_enabled_) {
            if (start == 0) ckpt_hist_.clear();
            ckpt_hist_.reserve(size_t(start) + n);   // the guard below must not allocate
        }
        // A restored prefix bypasses forward_chunk. Include it exactly once, even on partial prefill.
        struct PrefillGuard {
            DenseGraph& g;
            int start;
            const int32_t* tokens;
            ~PrefillGuard() {
                g.in_prefill_ = false;
                const int committed = g.cur_pos - start;
                if (committed <= 0) return;
                if (g.lookup_draft_k_ > 0) g.lookup_hist_.insert(g.lookup_hist_.end(), tokens, tokens + committed);
                if (g.ckpt_enabled_) g.ckpt_hist_.insert(g.ckpt_hist_.end(), tokens, tokens + committed);
            }
        } guard{*this, start, tokens};
        in_prefill_ = true;
        int32_t next_tok = -1;
        if (armed && armed->resume && armed->resume(*this, *armed, tokens, n, max_chunk, next_tok)) return next_tok;
        armed.reset();   // another prompt (or too short): release the host copy, never touch the KV, prefill cold
        return hc_glue::prefill(*this, tokens, n, max_chunk, MAX_PREFILL_CHUNK);
    }
    // ---- Wave-18N (Issue #416) exact-prefix disk checkpoints: b70_engine --prefix-cache-dir, `PC save|load <id>`.
    // Off by default. Only the adapter in other_models_tu.cpp (runtime/dense_prefix_ckpt.hpp) sets ckpt_enabled_;
    // while it is false no token history is kept, nothing is copied and nothing reaches the disk.
    // A save keeps K/V rows [0, cur_pos - 1). A resume restores them and evaluates the rest of the prompt (at least its
    // last token), so logits, the next token and the sampler position always come from the model.
    struct PrefixCkptArmed {
        uint32_t positions = 0;
        uint32_t prefill_flags = 0;              // ckpt_prefill_flags() when the file was validated
        std::vector<int32_t> tokens;             // the prompt rows [0, positions) the KV belongs to
        PageAlignedBuffer<uint8_t> payload;      // K/V rows [0, positions), hc_visit(0, positions) order, pageable
        double io_ms = 0.0;                      // disk read + validation (already reported by @@PCOK load)
        // Set by ckpt_arm() to ckpt_resume_staged: false (nothing touched) unless this prefill extends the staged
        // tokens under the same levers; true after restoring the rows and prefilling the rest into next_tok.
        bool (*resume)(DenseGraph&, PrefixCkptArmed&, const int32_t*, size_t, int, int32_t& next_tok) = nullptr;
    };
    bool ckpt_enabled_ = false;
    std::vector<int32_t> ckpt_hist_;             // tokens behind KV rows [0, cur_pos), kept only while ckpt_enabled_
    std::optional<PrefixCkptArmed> armed_ckpt_;  // staged by PC load; the next prefill consumes or drops it
    void finish_request() override {
        prof_.report();
        if (hc.active(hc_wide_slots())) {
            const size_t prot = hc.last_prompt_snapshot_len;
            double finish_keep_ms = 0.0;
            const double t0 = now_s();
            if (hc_glue::save_snapshot(*this, /*next_tok=*/-1, prot)) finish_keep_ms = (now_s() - t0) * 1e3;
            hc.report_finish(cur_pos, finish_keep_ms, prot);
        }
    }
    int hc_wide_slots() const noexcept { return hc_env_slots(); }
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
    void hc_before_restore(int /*pos*/) { wide_slot_len[0] = cur_pos = 0; }
    void hc_after_restore(int pos) { wide_slot_len[0] = cur_pos = pos; }
    size_t total_vram_bytes() const override {
        size_t s = 0; for (const auto& d : devs) s += d.total_vram_bytes; return s;
    }
    bool supports_wide_batch() const override { return true; }
    int max_wide_slots() const override { return wide_slots; }
    int slot_ctx_limit() const override { return slot_ctx; }

    // ---- Wave-P2A: chunked prompts for one wide slot (serve `WC`) and the slot fork (serve `FK`).
    // Xe-LPG keeps feeding its slots by W: WC has not been qualified there.
    bool supports_slot_prefill() const noexcept override {
#ifdef B70_XE_LPG
        return false;
#else
        return wide_slots > 1;
#endif
    }
    // A prompt chunk of one slot, on the kernels and with the bits of forward_chunk(). Greedy, like W. pos0 is at most the slot's
    // length: an earlier one drops the rows from there on, and 0 starts a new sequence.
    int32_t prefill_slot_chunk(int slot, int pos0, const int32_t* tokens, int M, bool compute_logits) override {
        if (!supports_slot_prefill()) throw std::runtime_error("slot prefill unsupported");
        if (json_active()) throw std::invalid_argument("Dense JSON output requires a single sequence");
        if (slot < 0 || slot >= wide_slots) throw std::out_of_range("Dense slot prefill: slot out of range");
        if (M < 1 || M > MAX_PREFILL_CHUNK)
            throw std::invalid_argument("Dense slot prefill: chunks of 1.." + std::to_string(MAX_PREFILL_CHUNK) + " tokens");
        if (pos0 < 0 || pos0 > wide_slot_len[slot] || M > slot_ctx - pos0)
            throw std::out_of_range("Dense slot prefill: position outside the slot or the context");
        validate_input_tokens(tokens, M);
        // Only slot zero shares KV with serial decode. If the pass fails, the slot still holds the rows before pos0.
        wide_prefix::begin_chunk(*this, slot, pos0);
        if (slot == 0) clear_serial_state();
        wide_slot_len[slot] = pos0;
        int32_t next = -1;
        {
            const SlotView view(*this, slot, pos0);
            run_rows(tokens, M, compute_logits ? 1 : 0);
            if (compute_logits) {
                auto& q = devs[0].q;
                launch_argmax(q, ranks[0].d_logits, cfg.vocab_size, ranks[0].d_argmax);
                q.memcpy(&next, ranks[0].d_argmax, sizeof(next)).wait_and_throw();
            }
        }
        wide_slot_len[slot] = pos0 + M;
        // The snapshots take a SlotView of their own, and two of them would shift the pointers twice: only from here on.
        wide_prefix::end_chunk(*this, slot, pos0, tokens, M, compute_logits, next);
        return next;
    }

    // ---- Wave-H1B: serve `WR`, and the checksums of every saved prefix (single sequence and slots).
    bool supports_wide_prefix_cache() const noexcept { return supports_slot_prefill() && hc_env_slots() == 1 && hc.active(1); }
    bool restore_wide_slot_prefix(int slot, const int32_t* tokens, int n, int lcp_hint, int& out_restored, int& out_lcp_target) {
        if (!supports_wide_prefix_cache()) return false;
        if (json_active()) throw std::invalid_argument("Dense JSON output requires a single sequence");
        if (slot < 0 || slot >= wide_slots) throw std::out_of_range("Dense wide prefix: slot out of range");
        if (!tokens || n < 2 || n > slot_ctx || lcp_hint < 0)
            throw std::invalid_argument("Dense wide prefix: 2..ctx tokens and a hint >= 0 required");
        validate_input_tokens(tokens, static_cast<size_t>(n));
        wide_prefix::restore(*this, slot, tokens, n, lcp_hint, host_cache_lcp_enabled(), out_restored, out_lcp_target);
        return true;
    }
    // B70_OTHER_RAM_INTEGRITY=0: snapshots are restored unchecked. B70_RAM_INTEGRITY_STRICT=1: a damaged one is an error, not a miss.
    const bool hc_ram_integrity_ = env_flag("B70_OTHER_RAM_INTEGRITY", true);
    const bool hc_ram_strict_ = env_flag("B70_RAM_INTEGRITY_STRICT", false);
    ram_integrity::HostKvChecksumSidecar hc_sidecar_;   // digests of the snapshots in hc.cache
    PrefixLcpTracker prefix_lcp_;                       // prompts seen by WR. Survives reset(), as hc.cache does
    std::array<wide_prefix::SlotState, MAX_WIDE_BATCH> slot_prefix_;   // several slots only

    bool insert_hc_snapshot(HostCacheEntry&& entry, size_t protect = 0) {
        return hc_ram_integrity_ ? ram_integrity::insert_with_digests(hc_sidecar_, hc.cache, std::move(entry), protect)
                                 : hc.cache.insert(std::move(entry), protect);
    }
    // Every hit passes here before its first byte goes to a card. Null: a miss, or a snapshot that changed in memory and is now gone.
    const HostCacheEntry* checked_hc_hit(const HostCacheEntry* hit) {
        if (!hit || !hc_ram_integrity_) return hit;
        return ram_integrity::hit_is_intact(hc_sidecar_, hc.cache, *hit, "dense", hc_ram_strict_) ? hit : nullptr;
    }
    // The hooks of namespace wide_prefix.
    void on_serial_restore(const HostCacheEntry& entry) noexcept {
        if (wide_slots > 1) slot_prefix_[0].write(0, entry.tokens.data(), static_cast<int>(entry.tokens.size()));
    }
    int slot_rows(int slot) const noexcept { return wide_slot_len[static_cast<size_t>(slot)]; }
    bool save_slot_rows(int slot, const std::vector<int32_t>& ids, int32_t next_tok, size_t protect) {
        return hc_glue::save_rows(*this, ids, next_tok, protect, [&](auto&& copy) { with_slot(slot, copy); });
    }
    template <class Fn>
    void with_slot(int slot, Fn&& fn) {
        const SlotView view(*this, slot, cur_pos);
        fn();
    }
    // Whatever the slot held. If the copy fails, the slot is empty.
    void load_slot_snapshot(int slot, const HostCacheEntry& entry) {
        wide_prefix::check_layout(*this, entry);
        if (slot == 0) clear_serial_state();
        wide_slot_len[static_cast<size_t>(slot)] = 0;
        slot_prefix_[static_cast<size_t>(slot)].reset();
        with_slot(slot, [&] { wide_prefix::copy_to_device(*this, entry); });
        wide_slot_len[static_cast<size_t>(slot)] = static_cast<int>(entry.tokens.size());
    }

    // See other_fork_slot_kv(). There is no sliding window here, so every layer copies all n_pos rows.
    bool supports_fork_slot_kv() const noexcept {
#if !defined(B70_XE_LPG) && !defined(ARCANE_DYNAMIC_PACKS)
        return tp == 1 && wide_slots > 1 && fork_kv_on_;
#else
        return false;
#endif
    }
    bool fork_slot_kv(int src_slot, int n_pos, const int* dst_slots, int n_dst, bool /*copy_swa_tail*/ = true) {
        if (!supports_fork_slot_kv()) return false;
#if !defined(B70_XE_LPG) && !defined(ARCANE_DYNAMIC_PACKS)
        fork_kv::check_args(src_slot, n_pos, dst_slots, n_dst, wide_slots, slot_ctx, wide_slot_len.data());
        std::vector<fork_kv::ForkPlane> planes;
        planes.reserve(ranks[0].layers.size() * 4);
        const size_t kv_dim = static_cast<size_t>(kv_local) * cfg.head_dim;
        auto add = [&](void* base, size_t row_bytes) {
            planes.push_back({base, static_cast<uint32_t>(row_bytes), static_cast<uint64_t>(row_bytes) * slot_ctx, 0u,
                              static_cast<uint32_t>(n_pos)});
        };
        for (auto& lw : ranks[0].layers) {
            if (!q8_kv) {
                add(lw.k_f16, kv_dim * sizeof(sycl::half));
                add(lw.v_f16, kv_dim * sizeof(sycl::half));
            } else {
                add(lw.k_q8, kv_dim);
                add(lw.v_q8, kv_dim);
                add(lw.k_sc, kv_dim / 32 * sizeof(sycl::half));
                add(lw.v_sc, kv_dim / 32 * sizeof(sycl::half));
            }
        }
        const auto plan = fork_kv::make_plan(planes);
        // d_x holds nothing between two forwards: every one starts by writing it.
        if (fork_kv::scratch_bytes(plan) > static_cast<size_t>(MAX_PREFILL_CHUNK) * cfg.n_embd * sizeof(float))
            throw std::length_error("Dense slot fork: descriptors exceed the scratch");
        if (!devs[0].q.is_in_order())
            throw std::invalid_argument("fork_kv::launch requires an in-order queue");
        // Nothing has changed up to here. A copy that fails leaves the destinations empty.
        for (int i = 0; i < n_dst; ++i) {
            wide_slot_len[dst_slots[i]] = 0;
            slot_prefix_[static_cast<size_t>(dst_slots[i])].reset();
            if (dst_slots[i] == 0) clear_serial_state();
        }
        hc.invalidate();
        fork_kv::launch(devs[0].q, plan, src_slot, dst_slots, n_dst, ranks[0].d_x);
        for (int i = 0; i < n_dst; ++i) {
            wide_slot_len[dst_slots[i]] = n_pos;
            slot_prefix_[static_cast<size_t>(dst_slots[i])].copy_from(slot_prefix_[static_cast<size_t>(src_slot)], n_pos);
        }
        return true;
#else
        (void)src_slot; (void)n_pos; (void)dst_slots; (void)n_dst;
        return false;
#endif
    }

    // ---- Wave-18N checkpoint helpers (state and the prefill hook are declared with prefill_tokens above).
    // Bits of dense_prefix_ckpt.hpp kFlag* (static_assert in other_models_tu.cpp): what can change prefill's KV bytes.
    static constexpr uint32_t kCkptFlagEsimdHcUp = 1u << 0;
    static constexpr uint32_t kCkptFlagXebit4Int8 = 1u << 1;
    static constexpr uint32_t kCkptFlagRopeShort = 1u << 2;
    static constexpr uint32_t kCkptFlagRopeLong = 1u << 3;

    // Fixed at load: one card, one slot, a dense model and FP16 KV ("" when they hold).
    std::string ckpt_static_block() const {
        if (tp != 1) return "prefix checkpoints need one card";
        if (wide_slots != 1) return "prefix checkpoints need --slots 1";
        if (has_moe || cfg.expert_count != 0) return "prefix checkpoints need a dense model (no experts)";
        if (q8_kv) return "prefix checkpoints need FP16 KV";
        return {};
    }
    // Runtime levers on top: lossless, prompt lookup off, no J constraint.
    std::string ckpt_runtime_block() const {
        if (quality_mode_ != QualityMode::Lossless) return "prefix checkpoints need --mode lossless (O mode 0)";
        if (lookup_draft_k_ != 0) return "prefix checkpoints need prompt lookup off (O lookup 0)";
        if (json_active()) return "prefix checkpoints need unconstrained output (J reset)";
        return ckpt_static_block();
    }
    uint32_t ckpt_prefill_flags() const {
        uint32_t f = 0;
        if (::b70::esimd_hc_up_enabled()) f |= kCkptFlagEsimdHcUp;
        if (::b70::xebit4_int8_prefill_enabled()) f |= kCkptFlagXebit4Int8;
        if (rope_factor_kind_ == 1) f |= kCkptFlagRopeShort;
        if (rope_factor_kind_ == 2) f |= kCkptFlagRopeLong;
        return f;
    }
    void ckpt_enable(bool on) {
        ckpt_enabled_ = on;
        ckpt_hist_.clear();
        ckpt_hist_.shrink_to_fit();
        armed_ckpt_.reset();
    }
    uint64_t ckpt_payload_bytes(uint32_t positions) {
        if (positions == 0 || positions > static_cast<uint32_t>(slot_ctx)) return 0;
        return hc_visit(0, static_cast<int>(positions), [](void*, size_t, size_t, bool) noexcept {});
    }
    // K/V rows [0, positions) of a live sequence into pageable host memory (copy waited before returning).
    void ckpt_snapshot(uint32_t positions, std::vector<int32_t>& tokens, PageAlignedBuffer<uint8_t>& payload) {
        if (!ckpt_enabled_ || positions == 0 || static_cast<int64_t>(positions) >= cur_pos ||
            ckpt_hist_.size() != static_cast<size_t>(cur_pos))
            throw std::logic_error("Dense: prefix checkpoint rows out of range");
        const size_t bytes = ckpt_payload_bytes(positions);
        payload.resize(bytes);
        tokens.assign(ckpt_hist_.begin(), ckpt_hist_.begin() + static_cast<std::ptrdiff_t>(positions));
        with_host_cache_copy_batch(devs[0].q, [&] {
            const size_t got = hc_visit(0, static_cast<int>(positions), [&](void* dev, size_t off, size_t n, bool vmm) {
                hc_copy(0, /*to_dev=*/false, dev, payload.data() + off, n, vmm);
            });
            if (got != bytes) throw std::logic_error("Dense: prefix checkpoint layout drift");
        });
    }
    void ckpt_arm(PrefixCkptArmed&& a) noexcept {
        a.resume = &DenseGraph::ckpt_resume_staged;
        armed_ckpt_.reset();
        armed_ckpt_.emplace(std::move(a));
    }
    void ckpt_disarm() noexcept { armed_ckpt_.reset(); }
    bool ckpt_armed() const noexcept { return armed_ckpt_.has_value(); }

private:
#if !defined(B70_XE_LPG) && !defined(ARCANE_DYNAMIC_PACKS)
    const bool fork_kv_on_ = env_flag("B70_OTHER_FORK_KV", true);   // 0: no fork_kv=1 in @@CAP, and FK is refused
    const bool park_on_ = env_flag("B70_OTHER_PARK", true);         // 0: park=0 in @@CAP, and PARK is refused

    // The kernels keep growing scratch buffers per queue for the life of the process. A new graph has a new queue, so without this every
    // PARK would leave some on the card. The queue is drained first; if that fails, kernels may still use them and they stay.
    static void release_kernel_scratch(sycl::queue& q) noexcept {
        auto drop = [&](auto& pool, auto free_buffers) {
            try {
                const std::lock_guard lock(pool.mu);
                std::erase_if(pool.entries, [&](const auto& e) {
                    if (e->q != q) return false;
                    e->q.wait();
                    free_buffers(*e);
                    return true;
                });
            } catch (...) {}
        };
        drop(xmx_scratch_pool(), [](auto& e) {
            if (e.p_buf) { auto* p = e.p_buf; e.p_buf = nullptr; sycl::free(p, e.ctx); }
            if (e.sx_buf) { auto* p = e.sx_buf; e.sx_buf = nullptr; sycl::free(p, e.ctx); }
            if (e.ks_buf) { auto* p = e.ks_buf; e.ks_buf = nullptr; sycl::free(p, e.ctx); }
        });
        drop(moe_scratch_pool(), [](auto& e) {
            if (e.d_meta) { auto* p = e.d_meta; e.d_meta = nullptr; sycl::free(p, e.ctx); }
            if (e.d_work) { auto* p = e.d_work; e.d_work = nullptr; sycl::free(p, e.ctx); }
        });
    }
#endif
    bool parked_ = false;            // park_weights() has run
    size_t rope_factor_count_ = 0;   // values behind RankState::rope_factors

    // Every weight pointer of one card with its size in bytes, in an order that never changes. A weight that the model does not have is a
    // null pointer; it is visited as well. W: RankState or ParkedImage::Weights.
    template <class W, class Fn>
    static void visit_weights(W& w, const ModelConfig& c, size_t rope_factor_count, Fn&& fn) {
        const size_t E = static_cast<size_t>(c.n_embd), hd = static_cast<size_t>(c.head_dim);
        auto matrix = [&](DevWeight& m) { fn(m.ptr, m.nbytes); };
        auto vec = [&](float*& p, size_t n) { fn(p, n * sizeof(float)); };
        matrix(w.tok_embd);
        matrix(w.lm_head);   // tied: the pointer of tok_embd
        vec(w.output_norm, E);
        vec(w.rope_factors, rope_factor_count);
        for (LayerShard& lw : w.layers) {
            vec(lw.attn_norm, E);
            vec(lw.ffn_norm, E);
            for (DevWeight* m : {&lw.wqkv, &lw.wq, &lw.wk, &lw.wv, &lw.wo}) matrix(*m);
            vec(lw.bq, static_cast<size_t>(c.n_heads) * hd);
            vec(lw.bk, static_cast<size_t>(c.n_kv_heads) * hd);
            vec(lw.bv, static_cast<size_t>(c.n_kv_heads) * hd);
            vec(lw.q_norm, hd);
            vec(lw.k_norm, hd);
            for (DevWeight* m : {&lw.wgate, &lw.wup, &lw.wdown, &lw.w_router, &lw.w_gate_exps, &lw.w_up_exps, &lw.w_down_exps}) matrix(*m);
        }
    }

    // The K/V of one layer on one card, for every slot.
    void alloc_layer_kv(int r, LayerShard& lw) {
        const size_t kv_elems = static_cast<size_t>(wide_slots) * slot_ctx * (static_cast<size_t>(kv_local) * cfg.head_dim);
        auto& d = devs[static_cast<size_t>(r)];
        if (!q8_kv) {
            lw.k_f16 = d.alloc_dev<sycl::half>(kv_elems);
            lw.v_f16 = d.alloc_dev<sycl::half>(kv_elems);
        } else {
            lw.k_q8 = d.alloc_dev<int8_t>(kv_elems);
            lw.k_sc = d.alloc_dev<sycl::half>(kv_elems / 32);
            lw.v_q8 = d.alloc_dev<int8_t>(kv_elems);
            lw.v_sc = d.alloc_dev<sycl::half>(kv_elems / 32);
        }
    }

    void alloc_rank_scratch(int r, bool any_fused_qkv, size_t partial_elems, bool request_p2p) {
        const int q_dim_loc = h_local * cfg.head_dim, kv_dim_loc = kv_local * cfg.head_dim;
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
#ifndef B70_XE_LPG
        if (detail::gqa_splitk_supported_hd(cfg.head_dim))
            rk.gqa_splitk_ws.reserve(devs[r].q, gqa_splitk_workspace_floats(8, max_ctx, h_local, cfg.head_dim));
#endif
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
    }

    void check_free_mem() const {
        for (const auto& d : devs) {
            if (d.dev.has(sycl::aspect::ext_intel_free_memory) &&
                d.effective_free_mem() < (size_t{512} << 20))
                throw std::runtime_error("Dense: less than 512 MiB free on card " + std::to_string(d.card_idx));
        }
    }

    // While it lives, the serial path works on one slot at pos: K/V pointers at that slot's rows (kernels capture them at launch).
    // Afterwards the serial sequence is as before, unless it was in slot 0: then prefill_slot_chunk() has dropped it, as W does.
    struct SlotView {
        DenseGraph& g;
        const std::ptrdiff_t rows;
        const int serial_pos;
        SlotView(DenseGraph& graph, int slot, int pos)
            : g(graph), rows(std::ptrdiff_t(slot) * graph.slot_ctx), serial_pos(graph.cur_pos) {
            shift(rows);
            g.cur_pos = pos;
        }
        ~SlotView() {
            shift(-rows);
            g.cur_pos = serial_pos;
        }
        SlotView(const SlotView&) = delete;
        SlotView& operator=(const SlotView&) = delete;

    private:
        void shift(std::ptrdiff_t n) noexcept {
            const std::ptrdiff_t values = n * g.kv_local * g.cfg.head_dim, scales = values / 32;
            for (auto& rk : g.ranks) {
                for (auto& lw : rk.layers) {
                    if (lw.k_f16) lw.k_f16 += values;
                    if (lw.v_f16) lw.v_f16 += values;
                    if (lw.k_q8) lw.k_q8 += values;
                    if (lw.v_q8) lw.v_q8 += values;
                    if (lw.k_sc) lw.k_sc += scales;
                    if (lw.v_sc) lw.v_sc += scales;
                }
            }
        }
    };

    int rope_factor_kind_ = 0;   // 0 none, 1 rope_factors_short, 2 rope_factors_long (fixed by slot_ctx at load), 3 synthesized YaRN

    // PrefixCkptArmed::resume. The staged rows are reused only by an empty sequence whose prompt extends them by at
    // least one token, under the same prefill levers and KV layout; anything else returns false with the KV untouched.
    // On a match: host -> device restore of rows [0, positions), then the rest of the prompt through the normal prefill
    // (cur_pos == positions, so no host-cache lookup and chunks start at the first unrestored row).
    static bool ckpt_resume_staged(DenseGraph& g, PrefixCkptArmed& a, const int32_t* tokens, size_t n, int max_chunk,
                                   int32_t& next_tok) {
        const size_t rows = a.positions;
        if (!g.ckpt_enabled_ || g.cur_pos != 0 || rows == 0 || n <= rows || rows >= static_cast<size_t>(g.slot_ctx) ||
            a.tokens.size() != rows || !g.ckpt_runtime_block().empty() || a.prefill_flags != g.ckpt_prefill_flags() ||
            a.payload.count != g.ckpt_payload_bytes(a.positions) || !std::equal(a.tokens.begin(), a.tokens.end(), tokens))
            return false;
        const int pos = static_cast<int>(rows);
        const double t0 = now_s();
        try {
            g.hc_before_restore(pos);
            with_host_cache_copy_batch(g.devs[0].q, [&] {
                g.hc_visit(0, pos, [&](void* dev, size_t off, size_t bytes, bool vmm) {
                    g.hc_copy(0, /*to_dev=*/true, dev, a.payload.data() + off, bytes, vmm);
                });
            });
        } catch (...) {
            try { g.reset(); } catch (...) {}
            throw;
        }
        g.hc_after_restore(pos);
        const double h2d_ms = (now_s() - t0) * 1e3;
        a.payload.reset();
        if (g.hc.active(g.hc_wide_slots())) {
            try {
                g.hc.hist.assign(a.tokens.begin(), a.tokens.end());
                g.hc.hist_ok = true;
            } catch (...) {
                g.hc.invalidate();
            }
        }
        a.tokens = {};
        next_tok = hc_glue::prefill(g, tokens + pos, n - rows, max_chunk, MAX_PREFILL_CHUNK);
        g.hc.last.restored = rows;
        g.hc.last.evaluated = n - rows;
        g.hc.last.restore_ms = h2d_ms;
        return true;
    }

    // Check the full GGUF rows before any rank computes slice offsets or uploads a weight.
    static void validate_projections(const GGUFFile& gguf) {
        const auto& cfg = gguf.cfg;
        // Shared GQA uses 16 lanes with at most 32 values per lane.
        if (cfg.n_heads <= 0 || cfg.n_kv_heads <= 0 || cfg.n_heads % cfg.n_kv_heads != 0 ||
            cfg.head_dim <= 0 || cfg.head_dim > 512 || cfg.head_dim % 16 != 0 ||
            cfg.rope_dim <= 0 || cfg.rope_dim > cfg.head_dim || cfg.rope_dim % 2 != 0)
            throw std::runtime_error("Dense: invalid GQA geometry");
        constexpr int max_dim = (std::numeric_limits<int>::max() - 255) / MAX_PREFILL_CHUNK;
        const int E = cfg.n_embd, N = cfg.expert_count, F = N ? cfg.expert_ff_len : cfg.n_ff;
        if (E <= 0 || E > max_dim || F <= 0 || F > max_dim / 2 || cfg.n_layers <= 0 ||
            cfg.vocab_size <= 0 || cfg.max_ctx_train <= 0 ||
            (cfg.n_heads + 2LL * cfg.n_kv_heads) * cfg.head_dim > max_dim)
            throw std::runtime_error("Dense: invalid projection dimensions");
        if (N < 0 || N > 512 || (N && (cfg.expert_used_count <= 0 || cfg.expert_used_count > std::min(N, 16))))
            throw std::runtime_error("Dense: invalid expert geometry");
        const int Q = cfg.n_heads * cfg.head_dim, K = cfg.n_kv_heads * cfg.head_dim;
        auto check = [](const TensorInfo& ti, int cols, int rows = 0, int experts = 0) {
            if (ti.n_dims != (experts ? 3u : rows ? 2u : 1u) || ti.ne[0] != size_t(cols) ||
                ti.ne[1] != size_t(rows ? rows : 1) || ti.ne[2] != size_t(experts ? experts : 1) || ti.ne[3] != 1)
                throw std::runtime_error("Dense: invalid tensor shape for " + ti.name);
        };
        check(gguf.require("token_embd.weight"), E, cfg.vocab_size);
        check(gguf.require("output_norm.weight"), E);
        if (const auto* w = gguf.find("output.weight")) check(*w, E, cfg.vocab_size);
#ifdef B70_XE_LPG
        // Wave-22Y: every matrix DenseGraph hands to launch_gemm (the head, or the tied token_embd) must be a type
        // the Xe-LPG SIMT launch_gemm switch implements, so an IQ1-IQ3 / NVFP4 / Q4_1 release fails at load rather
        // than at its first prefill.
        auto lpg = [](const TensorInfo* ti) {
            if (!ti) return;
            switch (ti->type) {
                case GGML_F32: case GGML_F16: case GGML_BF16: case GGML_Q8_0: case GGML_Q4_0: case GGML_Q5_0:
                case GGML_Q2_K: case GGML_Q3_K: case GGML_Q4_K: case GGML_Q5_K: case GGML_Q6_K:
                case GGML_IQ4_NL: case GGML_IQ4_XS: case GGML_MXFP4:
                    return;
                default:
                    throw std::invalid_argument(
                        "Xe-LPG dense supports F32, F16, BF16, Q8_0, Q4_0, Q5_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ4_NL, "
                        "IQ4_XS and MXFP4 weights only; " + ti->name + " is " + std::string(ggml_type_name(ti->type)) +
                        " (" + std::to_string(ti->type) + ")");
            }
        };
        const auto* head = gguf.find("output.weight");
        lpg(head ? head : &gguf.require("token_embd.weight"));
        for (int l = 0; l < cfg.n_layers; ++l) {
            const std::string pre = "blk." + std::to_string(l) + ".";
            for (const char* suf : {"attn_qkv.weight", "attn_q.weight", "attn_k.weight", "attn_v.weight",
                                    "attn_output.weight", "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"})
                lpg(gguf.find(pre + suf));
        }
#endif
        for (int l = 0; l < cfg.n_layers; ++l) {
            const std::string pre = "blk." + std::to_string(l) + ".";
            check(gguf.require(pre + "attn_norm.weight"), E);
            check(gguf.require(pre + "ffn_norm.weight"), E);
            if (const auto* qkv = gguf.find(pre + "attn_qkv.weight")) {
                check(*qkv, E, Q + 2 * K);
            } else {
                check(gguf.require(pre + "attn_q.weight"), E, Q);
                check(gguf.require(pre + "attn_k.weight"), E, K);
                check(gguf.require(pre + "attn_v.weight"), E, K);
                if (const auto* b = gguf.find(pre + "attn_q.bias")) check(*b, Q);
                if (const auto* b = gguf.find(pre + "attn_k.bias")) check(*b, K);
                if (const auto* b = gguf.find(pre + "attn_v.bias")) check(*b, K);
            }
            check(gguf.require(pre + "attn_output.weight"), Q, E);
            if (const auto* w = gguf.find(pre + "attn_q_norm.weight")) check(*w, cfg.head_dim);
            if (const auto* w = gguf.find(pre + "attn_k_norm.weight")) check(*w, cfg.head_dim);
            if (N) {
                // MoE ranks have no dense FFN scratch. Every layer must have a router.
                check(gguf.require(pre + "ffn_gate_inp.weight"), E, N);
                if (const auto* gu = gguf.find(pre + "ffn_gate_up_exps.weight")) {
                    check(*gu, E, 2 * F, N);
                } else {
                    const auto& gate = gguf.require(pre + "ffn_gate_exps.weight");
                    const auto& up = gguf.require(pre + "ffn_up_exps.weight");
                    check(gate, E, F, N);
                    check(up, E, F, N);
                    if (gate.type != up.type)
                        throw std::runtime_error("Dense: mismatched expert gate/up types in " + pre);
                }
                check(gguf.require(pre + "ffn_down_exps.weight"), F, E, N);
            } else {
                const auto* gate = gguf.find(pre + "ffn_gate.weight");
                if (gate) check(*gate, E, F);
                check(gguf.require(pre + "ffn_up.weight"), E, gate ? F : 2 * F);
                check(gguf.require(pre + "ffn_down.weight"), F, E);
            }
        }
    }

    void validate_input_tokens(const int32_t* tokens, size_t n) const {
        if (n && !tokens) throw std::invalid_argument("Dense: null token buffer");
        for (size_t i = 0; i < n; ++i)
            if (tokens[i] < 0 || tokens[i] >= cfg.vocab_size)
                throw std::invalid_argument("Dense: invalid token ID " + std::to_string(tokens[i]));
    }

    // Whether the CLI can reach WR (other_models_wide_cache_api.hpp). The pack ABI has no hook for it.
#if !defined(ARCANE_DYNAMIC_PACKS) && !defined(B70_XE_LPG)
    static constexpr bool kWideSlotApi = true;
#else
    static constexpr bool kWideSlotApi = false;
#endif
    // parse_host_cache_env() turns the cache off for several slots, which most graphs cannot restore. This one can, on one card.
    int hc_env_slots() const noexcept { return kWideSlotApi && tp == 1 && wide_slots > 1 ? 1 : wide_slots; }

    // The serial path reports to the slot histories and the checksums through these. The CPU tests compile the code around them with a
    // graph that has neither.
    template <class G>
    static void note_slot_rows(G& g, int slot, int pos, const int32_t* tokens, int n) noexcept {
        if constexpr (requires { g.slot_prefix_; })
            if (g.wide_slots > 1) g.slot_prefix_[static_cast<size_t>(slot)].write(pos, tokens, n);
    }
    template <class G>
    static void reset_slot_prefix(G& g, int slot) noexcept {
        if constexpr (requires { g.slot_prefix_; })
            g.slot_prefix_[static_cast<size_t>(slot)].reset();
    }
    template <class G>
    static void reset_slot_prefixes(G& g) noexcept {
        if constexpr (requires { g.slot_prefix_; })
            for (auto& st : g.slot_prefix_) st.reset();
    }
    template <class G>
    static void sync_hc_checks(G& g) {
        if constexpr (requires { g.hc_sidecar_; }) {
            if (!g.hc.cache.enabled()) g.hc_sidecar_.clear();
            else std::fprintf(stderr, "[Dense] ram_integrity=%d strict=%d (checksums of the saved K/V)\n", int(g.hc_ram_integrity_),
                              int(g.hc_ram_integrity_ && g.hc_ram_strict_));
        }
    }

    bool has_live_slots() const {
        return std::any_of(wide_slot_len.begin(), wide_slot_len.end(), [](int len) { return len != 0; });
    }

    void clear_serial_state() {
        cur_pos = 0;
        lookup_hist_.clear();
        lookup_.clear();
        sampling_history.clear();
        hc.on_reset();
        ckpt_hist_.clear();
        armed_ckpt_.reset();
    }

    void forward_rows(const int32_t* tokens, int M, int logits_rows) {
        if (M <= 0 || M > MAX_PREFILL_CHUNK) throw std::runtime_error("Invalid chunk size");
        if (!in_prefill_) validate_input_tokens(tokens, M);
        if (M > slot_ctx - cur_pos) throw std::runtime_error("Context limit exceeded (" + std::to_string(slot_ctx) + ")");
        if (cur_pos == 0) wide_slot_len[0] = 0;  // A new serial sequence overwrites any wide prefix.
        run_rows(tokens, M, logits_rows);
    }

    // The checked rows at cur_pos: the serial sequence, or one slot in a SlotView.
    void run_rows(const int32_t* tokens, int M, int logits_rows) {
        // Single-sequence verify uses decode-family arithmetic through the final projection.
        // Regular multi-row prefill retains its existing dispatch.
        VerifyScope scope(logits_rows > 1 || M == 1);
        run_layers(tokens, nullptr, nullptr, M, /*decode=*/logits_rows == M);
        if (!logits_rows) {
            devs[0].q.wait_and_throw();  // The caller can now release its token buffer.
            return;
        }
        auto& q = devs[0].q;
        auto& r = ranks[0];
        const float* x = r.d_x + size_t(M - logits_rows) * cfg.n_embd;
        ProfSection prof(q, prof_.step);
        prof.next("head_norm");
        launch_rmsnorm(q, x, r.output_norm, r.d_norm, logits_rows, cfg.n_embd, cfg.rms_eps);
        prof.next("head", r.lm_head.nbytes);
        launch_gemm(q, r.lm_head.type, r.lm_head.ptr, r.d_norm, r.d_logits, cfg.vocab_size, cfg.n_embd, logits_rows);
    }

    static bool is_stop(int32_t token, const std::vector<int32_t>* stops) {
        return stops && std::find(stops->begin(), stops->end(), token) != stops->end();
    }

    int32_t sample_target_row(float* logits, int pos_after, const JsonVerifyPlan* plan = nullptr, int row = 0) {
        try {
            return sample_last_row_1rank(devs[0].q, logits, cfg.vocab_size, pos_after, plan, row);
        } catch (const sampler::JsonDeadEnd&) {
            if (tp > 1) allreduce.barrier.abort();
            throw;
        }
    }

    void forward_verify_batch(const int32_t* tokens, int M, int32_t* sampled,
                              const std::vector<int32_t>* stops, const JsonVerifyPlan* plan = nullptr) {
        if (M < 1 || M > kVerifyChunkMax) throw std::invalid_argument("Dense: invalid verify width");
        forward_rows(tokens, M, M);
        auto& q = devs[0].q;
        auto& r = ranks[0];
        ProfSection prof(q, prof_.step);
        prof.host("sample");
        if (!logits_selection_active()) {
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
            sampled[m] = sample_target_row(r.d_logits + size_t(m) * cfg.vocab_size, cur_pos + m + 1, plan, m);
            if (m + 1 == M || sampled[m] != tokens[m + 1] || is_stop(sampled[m], stops)) break;
            if (sampling_.has_rep()) sampling_history.push_back(tokens[m + 1]);
        }
    }

    void commit_tokens(const int32_t* tokens, int n) {
        if (lookup_draft_k_ > 0 && !in_prefill_) lookup_hist_.insert(lookup_hist_.end(), tokens, tokens + n);
        if (ckpt_enabled_ && !in_prefill_) ckpt_hist_.insert(ckpt_hist_.end(), tokens, tokens + n);
        note_slot_rows(*this, 0, cur_pos, tokens, n);
        cur_pos += n;
        wide_slot_len[0] = cur_pos;
        hc.on_tokens(hc_env_slots(), tokens, n);
    }

public:
    void set_prof_prefill(bool on) noexcept override { prof_.in_prefill = on; }
    int32_t forward_chunk(const int32_t* tokens, int M, bool compute_logits) override {
        if (json_engine_ && json_engine_->stopped()) return -1;
        const ProfStep step(prof_, devs[0].q, in_prefill_ || prof_.in_prefill || M > 1, M);
        forward_rows(tokens, M, compute_logits ? 1 : 0);
        int32_t next_tok = -1;
        if (compute_logits) {
            auto& q = devs[0].q;
            auto& r = ranks[0];
            ProfSection prof(q, prof_.step);
            prof.host("sample");
            if (logits_selection_active()) next_tok = sample_target_row(r.d_logits, cur_pos + M);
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
        if (max_new <= 0 || (json_engine_ && json_engine_->stopped())) return;
        validate_input_tokens(&cur_tok, 1);  // propose() updates the lookup index.
        ProfStep step(prof_, devs[0].q, /*is_prefill=*/false, 0);
        const int cap = std::min({lookup_draft_k_, max_new - 1, slot_ctx - cur_pos - 1});
        int32_t batch[kVerifyChunkMax] = {cur_tok};
        int nd = cap > 0 ? lookup_.propose(lookup_hist_.data(), int(lookup_hist_.size()),
                                           cur_tok, cap, batch + 1) : 0;
        if (nd == 0) {
            out_tokens.assign(1, forward_chunk(&cur_tok, 1, true));
            step.tokens = 1;
            return;
        }
        int32_t sampled[kVerifyChunkMax];
        if (json_active()) {
            const auto plan = json_verify_plan(batch, nd + 1);
            if (!plan.rows()) return;
            nd = plan.rows() - 1;  // Keep the correction row before an illegal or terminal draft.
            forward_verify_batch(batch, nd + 1, sampled, stops, &plan);
        } else {
            forward_verify_batch(batch, nd + 1, sampled, stops);
        }
        int accepted = 0;
        while (accepted < nd && !is_stop(sampled[accepted], stops) && sampled[accepted] == batch[accepted + 1])
            ++accepted;
        out_tokens.assign(sampled, sampled + accepted + 1);
        step.tokens = accepted + 1;
        commit_tokens(batch, accepted + 1);
        if (out_drafted) *out_drafted = nd;
        if (out_accepted) *out_accepted = accepted;
    }

    // Wide-batch concurrent decode: B <= wide_slots sequences in ONE pass (XMX DPAS active for B >= 8!)
    void forward_wide_batch(
        const int32_t* tokens, const int32_t* slots, const int32_t* pos_arr, int B, int32_t* out_next_tokens
    ) override {
        forward_wide_batch_masked(tokens, slots, pos_arr, B, nullptr, out_next_tokens);
    }
    // The head runs for every row or for none, so a scored row keeps the bits of W at the same B. -1 for rows that need no logits.
    // B70_WIDE_SKIP_UNUSED_LM=0 always runs it.
    bool supports_wide_mask() const override { return true; }
    void forward_wide_batch_masked(
        const int32_t* tokens, const int32_t* slots, const int32_t* pos_arr, int B, const uint8_t* needs_logits,
        int32_t* out_next_tokens
    ) override {
        if (json_active()) throw std::invalid_argument("Dense JSON output requires a single sequence");
        if (B <= 0 || B > wide_slots || B > MAX_BATCH) throw std::runtime_error("Invalid wide batch size");
        if (!slots || !pos_arr || !out_next_tokens) throw std::invalid_argument("Dense: null wide batch buffer");
        validate_input_tokens(tokens, B);
        std::array<int, MAX_WIDE_BATCH> next_len{};
        std::array<int32_t, MAX_WIDE_BATCH> saved_tok{}, saved_slots{}, saved_pos{};
        for (int b = 0; b < B; ++b) {
            const int s = slots[b], pos = pos_arr[b];
            if (s < 0 || s >= wide_slots || pos < 0 || pos >= slot_ctx)
                throw std::runtime_error("Wide slot/pos out of bounds");
            if (next_len[s]) throw std::invalid_argument("Dense: duplicate wide slot");
            if (pos != 0 && pos != wide_slot_len[s])
                throw std::invalid_argument("Dense: noncontiguous wide position");
            next_len[s] = pos + 1;
            saved_tok[b] = tokens[b];
            saved_slots[b] = s;
            saved_pos[b] = pos;
        }
        // Only slot zero shares KV with serial decode. A reset can destroy an old
        // prefix even on dispatch failure, so invalidate it before the first write.
        if (next_len[0]) clear_serial_state();
        for (int s = 0; s < wide_slots; ++s) {
            if (next_len[s] == 1) {
                wide_slot_len[s] = 0;
                reset_slot_prefix(*this, s);
            }
        }
        const ProfStep step(prof_, devs[0].q, /*is_prefill=*/false, B);
        run_layers(saved_tok.data(), saved_slots.data(), saved_pos.data(), B, /*decode=*/true);

        auto& q0 = devs[0].q;
        auto& r0 = ranks[0];
        static const bool skip_unused = env_flag("B70_WIDE_SKIP_UNUSED_LM", true);
        const bool any_needed = !needs_logits || !skip_unused ||
                                std::any_of(needs_logits, needs_logits + B, [](uint8_t need) { return need != 0; });
        if (any_needed) {
            ProfSection prof(q0, prof_.step);
            prof.next("head_norm");
            launch_rmsnorm(q0, r0.d_x, r0.output_norm, r0.d_norm, B, cfg.n_embd, cfg.rms_eps);
            prof.next("head", r0.lm_head.nbytes);
            launch_gemm(q0, r0.lm_head.type, r0.lm_head.ptr, r0.d_norm, r0.d_logits, cfg.vocab_size, cfg.n_embd, B);
            prof.host("sample");
            launch_argmax_batched(q0, r0.d_logits, B, cfg.vocab_size, r0.d_argmax);
            q0.memcpy(out_next_tokens, r0.d_argmax, sizeof(int32_t) * B).wait_and_throw();
        } else {
            q0.wait_and_throw();
        }
        for (int b = 0; needs_logits && b < B; ++b)
            if (!needs_logits[b]) out_next_tokens[b] = -1;
        for (int s = 0; s < wide_slots; ++s)
            if (next_len[s]) wide_slot_len[s] = next_len[s];
        for (int b = 0; b < B; ++b) note_slot_rows(*this, saved_slots[b], saved_pos[b], &saved_tok[b], 1);
    }

private:
    GraphProf prof_{"dense"};   // B70_PROF=1: printed to stderr after every request

    // Hides ::b70::launch_gemm in this class, so that every launch gets a plan read at that moment.
    static void launch_gemm(sycl::queue& q, uint32_t wtype, const uint8_t* W, const float* X, float* Y,
                            int N, int K, int M, const float* bias = nullptr, bool add_to_y = false) {
        ::b70::launch_gemm(q, wtype, W, X, Y, N, K, M, bias, add_to_y, false, false, std::nullopt,
                           kernel_plan::gemv_runtime_plan(), drafter_mode_on());
    }

    size_t host_wire_elems() const {
        return std::min(allreduce.bf16_cap, size_t(kVerifyChunkMax) * cfg.n_embd);
    }

    bool decode_uses_bf16() const {
        // #312: pin the entire multi-slot worker to FP32, even when only one slot remains.
        if (tp == 1 || wide_slots > 1 || !decode_wire_is_bf16(decode_wire_, quality_mode_)) return false;
        // A lookup miss, a short draft and a full verify must all fit the same wire.
        const size_t count = size_t(lookup_draft_k_ + 1) * cfg.n_embd;
        return allreduce.has_p2p() ? allreduce.p2p_bf16_would_run(count, devs[0].q)
                                   : ranks[0].d_host_wire && count <= host_wire_elems();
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

    void run_layers(const int32_t* tokens, const int32_t* slots, const int32_t* pos_arr, int M, bool decode) {
        const bool wide = slots != nullptr;
        const int q_dim_loc = h_local * cfg.head_dim;
        const int kv_dim_loc = kv_local * cfg.head_dim;
        const float yarn_mscale = (cfg.yarn_attn_factor > 0.0f && cfg.yarn_attn_factor != 1.0f) ? cfg.yarn_attn_factor : 1.0f;
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(cfg.head_dim));
        const bool attn_temp = attn_temp_active(cfg, wide ? *std::max_element(pos_arr, pos_arr + M) : cur_pos + M - 1);
        const size_t x_elems = static_cast<size_t>(M) * cfg.n_embd;

        const bool verify = verify_mode_on();
        const bool drafter = drafter_mode_on();
        const bool bf16 = decode && !in_prefill_ && M <= lookup_draft_k_ + 1 && decode_uses_bf16() &&
                          (wide ? pos_arr[0] : cur_pos) > 0;
        auto submit_rank = [&](int r) {
            VerifyScope vs(verify);
            DrafterScope ds(drafter);
            auto& q = devs[r].q;
            auto& rk = ranks[r];
            ProfSection prof(q, prof_.rank(r));
            prof.next("embed");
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
                prof.next("attn_norm");
                launch_rmsnorm(q, rk.d_x, lw.attn_norm, rk.d_norm, M, cfg.n_embd, cfg.rms_eps);
                prof.next("qkv", lw.fused_qkv ? lw.wqkv.nbytes : lw.wq.nbytes + lw.wk.nbytes + lw.wv.nbytes);
                if (lw.fused_qkv) {
                    launch_gemm(q, lw.wqkv.type, lw.wqkv.ptr, rk.d_norm, rk.d_qkv, q_dim_loc + 2 * kv_dim_loc, cfg.n_embd, M);
                    launch_split_qkv(q, rk.d_qkv, rk.d_q, rk.d_k, rk.d_v, M, q_dim_loc, kv_dim_loc);
                } else {
                    launch_gemm(q, lw.wq.type, lw.wq.ptr, rk.d_norm, rk.d_q, q_dim_loc,  cfg.n_embd, M, lw.bq);
                    launch_gemm(q, lw.wk.type, lw.wk.ptr, rk.d_norm, rk.d_k, kv_dim_loc, cfg.n_embd, M, lw.bk);
                    launch_gemm(q, lw.wv.type, lw.wv.ptr, rk.d_norm, rk.d_v, kv_dim_loc, cfg.n_embd, M, lw.bv);
                }
                prof.next("qk_norm_rope_kv");
                if (lw.q_norm) launch_head_rmsnorm(q, rk.d_q, lw.q_norm, M, h_local,  cfg.head_dim, cfg.rms_eps);
                if (lw.k_norm) launch_head_rmsnorm(q, rk.d_k, lw.k_norm, M, kv_local, cfg.head_dim, cfg.rms_eps);

                if (wide) {
                    launch_rope_wide(q, rk.d_q, M, h_local,  cfg.head_dim, cfg.rope_dim, rk.d_pos, cfg.rope_theta, cfg.rope_neox, rk.rope_factors);
                    launch_rope_wide(q, rk.d_k, M, kv_local, cfg.head_dim, cfg.rope_dim, rk.d_pos, cfg.rope_theta, cfg.rope_neox, rk.rope_factors);
                    if (attn_temp || yarn_mscale != 1.0f)
                        launch_attn_temp_scale_q(q, rk.d_q, M, q_dim_loc, rk.d_pos, 0, cfg, attn_temp, yarn_mscale);
                    if (yarn_mscale != 1.0f)
                        launch_attn_temp_scale_q(q, rk.d_k, M, kv_dim_loc, nullptr, 0, cfg, false, yarn_mscale);
                    if (!q8_kv) {
                        launch_kv_write_wide_f16(q, rk.d_k, rk.d_v, lw.k_f16, lw.v_f16, M, rk.d_slots, rk.d_pos, slot_ctx, kv_local, cfg.head_dim);
                        prof.next("attention");
#ifdef B70_HAS_WIDE_SPLITK_GQA
                        bool wide_splitk_done = false;
                        if (wide_splitk_enabled_ && quality_mode_ != QualityMode::Lossless) {
                            rk.wide_splitk_ws.bind_vram_tracker(&devs[r].total_vram_bytes, devs[r].vram_limit());
                            wide_splitk_done = b70::wide_splitk_gqa::try_launch_wide_splitk_gqa<false>(
                                q, rk.wide_splitk_ws, rk.d_q, lw.k_f16, lw.v_f16, nullptr, nullptr, nullptr, nullptr, rk.d_attn, M,
                                rk.d_slots, rk.d_pos, pos_arr, /*ring=*/false, slot_ctx, h_local, kv_local, cfg.head_dim, attn_scale, 0,
                                ::b70::prof_emit);
                        } else if (wide_splitk_enabled_ && wide_splitk_lossless_enabled_ && quality_mode_ == QualityMode::Lossless) {
                            // Strict FP32 Q and IEEE exp; each row's split boundaries depend only on its own length.
                            rk.wide_splitk_ws.bind_vram_tracker(&devs[r].total_vram_bytes, devs[r].vram_limit());
                            wide_splitk_done = b70::wide_splitk_gqa::try_launch_wide_splitk_gqa_lossless(
                                q, rk.wide_splitk_ws, rk.d_q, lw.k_f16, lw.v_f16, rk.d_attn, M, rk.d_slots, rk.d_pos, pos_arr, slot_ctx,
                                h_local, kv_local, cfg.head_dim, attn_scale, 0, ::b70::prof_emit);
                        }
                        if (!wide_splitk_done)
#endif
                        launch_gqa_attn_wide_impl<false>(q, rk.d_q, lw.k_f16, lw.v_f16, nullptr, nullptr, nullptr, nullptr,
                                                         rk.d_attn, M, rk.d_slots, rk.d_pos, slot_ctx, h_local, kv_local, cfg.head_dim, attn_scale, 0);
                    } else {
                        launch_kv_write_wide_q8(q, rk.d_k, rk.d_v, lw.k_q8, lw.k_sc, lw.v_q8, lw.v_sc, M, rk.d_slots, rk.d_pos, slot_ctx, kv_local, cfg.head_dim);
                        prof.next("attention");
#ifdef B70_HAS_WIDE_SPLITK_GQA
                        if (wide_splitk_enabled_ && quality_mode_ != QualityMode::Lossless)
                            rk.wide_splitk_ws.bind_vram_tracker(&devs[r].total_vram_bytes, devs[r].vram_limit());
                        if (!wide_splitk_enabled_ || quality_mode_ == QualityMode::Lossless ||
                            !b70::wide_splitk_gqa::try_launch_wide_splitk_gqa<true>(
                                q, rk.wide_splitk_ws, rk.d_q, nullptr, nullptr, lw.k_q8, lw.k_sc, lw.v_q8, lw.v_sc, rk.d_attn, M,
                                rk.d_slots, rk.d_pos, pos_arr, /*ring=*/false, slot_ctx, h_local, kv_local, cfg.head_dim, attn_scale, 0,
                                ::b70::prof_emit))
#endif
                        launch_gqa_attn_wide_impl<true>(q, rk.d_q, nullptr, nullptr, lw.k_q8, lw.k_sc, lw.v_q8, lw.v_sc,
                                                        rk.d_attn, M, rk.d_slots, rk.d_pos, slot_ctx, h_local, kv_local, cfg.head_dim, attn_scale, 0);
                    }
                } else {
                    launch_rope(q, rk.d_q, M, h_local,  cfg.head_dim, cfg.rope_dim, cur_pos, cfg.rope_theta, cfg.rope_neox, rk.rope_factors);
                    launch_rope(q, rk.d_k, M, kv_local, cfg.head_dim, cfg.rope_dim, cur_pos, cfg.rope_theta, cfg.rope_neox, rk.rope_factors);
                    if (attn_temp || yarn_mscale != 1.0f)
                        launch_attn_temp_scale_q(q, rk.d_q, M, q_dim_loc, nullptr, cur_pos, cfg, attn_temp, yarn_mscale);
                    if (yarn_mscale != 1.0f)
                        launch_attn_temp_scale_q(q, rk.d_k, M, kv_dim_loc, nullptr, cur_pos, cfg, false, yarn_mscale);
                    if (!q8_kv) {
                        launch_kv_write_f16(q, rk.d_k, rk.d_v, lw.k_f16, lw.v_f16, M, cur_pos, kv_local, cfg.head_dim);
                    } else {
                        launch_kv_write_q8(q, rk.d_k, rk.d_v, lw.k_q8, lw.k_sc, lw.v_q8, lw.v_sc, M, cur_pos, kv_local, cfg.head_dim);
                    }
                    // Flash decode and split-K choose a reduction tree using both width and position.
                    // Dispatch each verify query at its serial width and absolute position.
                    const int rows = verify_mode_on() ? 1 : M;
                    prof.next("attention");
                    for (int m = 0; m < M; m += rows) {
                        const size_t off = size_t(m) * q_dim_loc;
                        if (!q8_kv)
                            launch_gqa_attn_impl<false>(q, rk.d_q + off, lw.k_f16, lw.v_f16, nullptr, nullptr, nullptr, nullptr,
                                                       rk.d_attn + off, rows, cur_pos + m, h_local, kv_local, cfg.head_dim, attn_scale, 0, nullptr, 0, &rk.gqa_splitk_ws,
                                                       kernel_plan::ops_dispatch_plan<false>());
                        else
                            launch_gqa_attn_impl<true>(q, rk.d_q + off, nullptr, nullptr, lw.k_q8, lw.k_sc, lw.v_q8, lw.v_sc,
                                                      rk.d_attn + off, rows, cur_pos + m, h_local, kv_local, cfg.head_dim, attn_scale, 0, nullptr, 0, &rk.gqa_splitk_ws,
                                                      kernel_plan::ops_dispatch_plan<true>());
                    }
                }

                prof.next("wo", lw.wo.nbytes);
                if (tp == 1) launch_gemm(q, lw.wo.type, lw.wo.ptr, rk.d_attn, rk.d_x,       cfg.n_embd, q_dim_loc, M, nullptr, true);
                else         launch_gemm(q, lw.wo.type, lw.wo.ptr, rk.d_attn, rk.d_partial, cfg.n_embd, q_dim_loc, M, nullptr, false);
                if (tp > 1) {
                    prof.sync("tp_allreduce_attn");
                    sum_and_add_residual_rank(r, x_elems, bf16);
                }

                prof.next("ffn_norm");
                launch_rmsnorm(q, rk.d_x, lw.ffn_norm, rk.d_norm, M, cfg.n_embd, cfg.rms_eps);
#ifndef B70_XE_LPG
                if (lw.is_moe) {
                    int e_lo = r * exp_local;
                    int e_hi = e_lo + exp_local;
                    prof.next("moe_router", lw.w_router.nbytes);
                    launch_gemm(q, lw.w_router.type, lw.w_router.ptr, rk.d_norm, rk.d_router_logits, cfg.expert_count, cfg.n_embd, M);
                    launch_moe_route(q, rk.d_router_logits, M, cfg.expert_count, cfg.expert_used_count,
                                     false, true, nullptr, rk.d_exp_ids, rk.d_exp_wts, kernel_plan::ops_dispatch_plan());
                    prof.next("moe_ffn_xmx");   // prof_set_sub_phase() may split it into moe_gate_up and moe_down
                    launch_moe_ffn(q, lw.w_gate_exps.type, lw.w_down_exps.type, false,
                                   lw.w_gate_exps.ptr, lw.fused_moe_gu ? nullptr : lw.w_up_exps.ptr, lw.w_down_exps.ptr,
                                   rk.d_norm, rk.d_exp_ids, rk.d_exp_wts, rk.d_moe_act,
                                   (tp == 1) ? rk.d_x : rk.d_partial,
                                   M, cfg.expert_used_count, cfg.expert_ff_len, cfg.n_embd, (tp == 1), e_lo, e_hi,
                                   0, std::nullopt, false, kernel_plan::gemv_runtime_plan());
                } else
#endif
                {
                    prof.next("gate_up", lw.fused_ffn ? lw.wup.nbytes : lw.wgate.nbytes + lw.wup.nbytes);
                    if (lw.fused_ffn) {
                        launch_gemm(q, lw.wup.type, lw.wup.ptr, rk.d_norm, rk.d_gate, 2 * ff_local, cfg.n_embd, M);
                        launch_swiglu(q, rk.d_gate, nullptr, rk.d_act, M, ff_local, true);
                    } else {
                        launch_gemm(q, lw.wgate.type, lw.wgate.ptr, rk.d_norm, rk.d_gate, ff_local, cfg.n_embd, M);
                        launch_gemm(q, lw.wup.type,   lw.wup.ptr,   rk.d_norm, rk.d_up,   ff_local, cfg.n_embd, M);
                        launch_swiglu(q, rk.d_gate, rk.d_up, rk.d_act, M, ff_local, false);
                    }
                    prof.next("down", lw.wdown.nbytes);
                    if (tp == 1) launch_gemm(q, lw.wdown.type, lw.wdown.ptr, rk.d_act, rk.d_x,       cfg.n_embd, ff_local, M, nullptr, true);
                    else         launch_gemm(q, lw.wdown.type, lw.wdown.ptr, rk.d_act, rk.d_partial, cfg.n_embd, ff_local, M, nullptr, false);
                }
                if (tp > 1) {
                    prof.sync("tp_allreduce_ffn");
                    sum_and_add_residual_rank(r, x_elems, bf16);
                }
            }
            prof.end();
            if (r > 0) q.wait_and_throw();
        };
        if (tp == 1) submit_rank(0);
        else allreduce.run_parallel(submit_rank);
    }
};

} // namespace b70
#endif // B70_SHARED_HOST_ONLY
