#pragma once
// models/deepseek41_graph.hpp — DeepSeek-V4.1-Flash-1017 (arch deepseek41, 748B-A16B) on six Arc Pro B70.
// Blueprint: notes/2026-12-12-deepseek41-6xb70-blueprint.md. Graph reference: llama.cpp 7d7f0287530b
// src/models/deepseek41.cpp (graph::graph, build_attention41, build_engram) and llama-graph.cpp (build_moe_ffn).
//
// Placement (runtime/dsv41_ep.hpp): rank r holds [64r, 64r + 64) unless B70_DSV41_EP_PLACE_FILE remaps it. Everything else
// in block i lives on dsv41_ep::block_owner(i): 0-7 -> 0, 8-13 -> 1, 14-19 -> 2, 20-27 -> 3, 28-31 -> 4, 32-39 -> 5.
// token_embd on rank 4 (embedding rows sent once to rank 0), output_norm + output on rank 5. Every KV / top-k source a
// block reads is on its own card, except KV source 20 for blocks 28-39, which reads a mirror on ranks 4 / 5 that rank 3
// fills (with the candidate blocks of source 20) right after block 20 commits and selects.
//
// Single-pass hyper-connections with the lagged pre-mix: attention collapses with the previous sublayer's pre (the
// identity [1,0,0,0] at block 0, which equals copy 0 bit for bit because the four streams are replicas), FFN with this
// block's attention pre, the head with block 39's FFN pre. Engram injects into the streams before block 1 (module 0,
// rank 0) and block 14 (module 1, rank 2); the NVMe rows of both modules are prefetched before the embedding.
//
// Both modes: FP16 KV (full 16-bit compressed rows and raw windows), FP32 router logits for every M,
// BF16 compressor / indexer weights widened exactly to FP32. Only Balanced may use DPAS for these FP32 matmuls.
// Lossless is row-invariant by default (B70_DSV41_ROW_INVARIANT=1): projections run under VerifyScope in chunks of at most
// kVerifyChunkMax rows, routed experts with independent M=1 dots, so a token's arithmetic does not depend on how the prompt
// was split into chunks. EP6 transport moves bytes only; staged and P2P give the same bits (B70_TP_P2P=0 forces staged).
// Balanced lets launch_gemm select XMX for multi-row prefill. Decode and target verification keep exact rows.
// B70_DSV41_PREFILL_CHUNK limits prompt slices after preflight. Allocations and verification use max_chunk.
//
// Host memory (15 GiB host): 16 MiB pageable staging per loader, one waited copy at a time per queue.
// Parallel readers release a block only after all six slices land. Include ONLY from mla_moe_tu.cpp.
//
// Router readback (B70_DSV41_PACKED_ROUTER_READBACK=1, default): ids and weights share one [int32 | float] device
// packet (steveseguin PR #357 / #356). A kernel stores it into pinned host memory by default.
// B70_DSV41_PINNED_READBACK=0 restores the waited pageable copy for packets and chosen tokens.
//
// Balanced routed MoE (Wave-18I, B70_DSV41_BALANCED_MOE_DPAS=1, default): --mode balanced repacks every I-quant
// routed bank to the XMX layout of xe2_dsv41_iquant_moe_dpas.hpp in place on its own card (set_quality_mode, empty
// sequence only) and routes run_local_experts through launch_dsv41_routed_moe_dpas. Block 0's Q2_K down keeps the
// fused per-hit kernel on the DPAS gate / up activations. Lossless unpacks back to the GGUF layout. While packed the
// raw GPU-plan route is off (its kernels read the GGUF layout). A failed repack leaves the layout unknown: every
// chunk and reset() refuse until the process restarts.
//
// Balanced dense DPAS (Wave-18J, B70_DSV41_BALANCED_DENSE_DPAS=1): Q5_K / Q6_K use XMX tiles and Q8_0 uses
// planar bytes and scales per projection (one plane pair per output group). DSpark shares the packed head
// and packs its projections unless B70_DSV41_BALANCED_DSPARK_DPAS=0 keeps the raw head for the drafter.
//
// Host prefix cache (Wave-18I, B70_HOST_CACHE): per rank the raw window rings, the compressed KV source rows [0,
// pos / ratio) plus the ratio-2 pending pair on odd positions, the source-20 mirrors and the DSpark rings. Restore
// clears only state missing from the matched prefix (Steve Seguin, PR #410, d810cec24f).
// B70_DSV41_HC_COPY_CONCURRENCY defaults to one rank per window. Save and restore can override it separately.
//
// Balanced MLA (Wave-18K/20O, B70_DSV41_BALANCED_MLA_DPAS=1) groups 16 or 32 heads of one token for decode,
// verify and prefill. B70_DSV41_BALANCED_MLA_VARIANT: 1 = H16_SHARED_SLM, 2 = H16_Q2P1_OPT, 5 = H32_SPLIT_SLM (default),
// 9 = AUTO_FAST (H32_SPLIT_SLM on measured widths).
// Wave-20P: B70_DSV41_Q5K_PREFILL_V2=1 (wo_a RP=2 + null FP32 cat + V2 RP=4 prefill),
// B70_DSV41_Q5K_DUAL_SHEXP=1 (fused sh_gate+sh_up+SwiGLU decode), B70_DSV41_EP_FP16_COMBINE=1 (FP16 EP6 combine wire).
//
// DSpark speculative decoding (Wave-17J, b70_engine --draft <dspark.gguf> [--spec 1..5] sets B70_DSV41_DSPARK_DRAFT /
// B70_DSV41_DSPARK_K): deepseek41_dspark.hpp proposes up to k tokens per step from the HC means at the input of
// blocks 37 / 38 / 39 (taps). The target verifies [cur_tok, drafts] in one exact pass (VerifyScope + independent
// routed hits, so every row equals sequential M = 1 decode even with B70_DSV41_ROW_INVARIANT=0) and keeps the longest
// agreeing prefix plus its own next token. Rejected rows are rolled back: the raw window slots they overwrote, the
// ratio-2 pending compressor row, the Engram history; compressed rows past the prefix are rewritten before any
// query can see them. Lossless retains the unchanged target. SafeHighK (Speed or Balanced opt-in) is lossy
// on draft rows and supersedes Speed's ordinary per-row pruning for the entire verification packet.
// Prompt lookup (O lookup 0..5) uses the same verifier. With DSpark attached, B70_DSV41_COPY_FIRST=1
// tries a history match before running the drafter. Neither proposal source writes the drafter's rings.

#include "platform.hpp"
#include "dispatch_m.hpp"
#include "prefix_lcp_tracker.hpp"
#include "dsv41_ep.hpp"
#include "dsv41_ep_default_place.hpp"
#include "dsv41_kv_mode.hpp"
#include "dsv41_plan_config.hpp"
#include <string>
#include <vector>
#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <stdexcept>

#ifndef B70_SHARED_HOST_ONLY
#include "model_sampling.hpp"
#include "prompt_lookup.hpp"
#include "device.hpp"
#include "kernel_plan_config.hpp"
#include "gemv_plan_runtime.hpp"
#include "hc_glue.hpp"
#include "xe2_gemv.hpp"
#include "xe2_dense_kquant_iq4xs_dpas_m8.hpp"
#include "xe2_q8p_dpas_m8.hpp"
#include "xe2_dsv41_hc.hpp"
#include "xe2_dsv41_kv_fp4.hpp"
#include "xe2_dsv41_moe.hpp"
#include "deepseek41_moe_hits.hpp"
#include "xe2_dsv41_lossless_shexp.hpp"
#include "deepseek41_lossless_hits_mr.hpp"
#include "deepseek41_lossless_hits_decode.hpp"
#include "xe2_dsv41_lossless_q5k.hpp"
#include "xe2_dsv41_lossless_q6k.hpp"
#include "xe2_dsv41_lossless_q8_0.hpp"
#include "xe2_dsv41_iquant_moe_dpas.hpp"
#include "xe2_dsv41_mxfp4_moe.hpp"   // Wave-22W Stage 3 MXFP4 routed experts
#include "deepseek41_prefill_fast.hpp"
#include "xe2_dsv41_q5k_prefill_v6.hpp"
#include "xe2_dsv41_q6k_prefill_v6.hpp"
#include "deepseek41_q5k_dual_shexp_v6.hpp"
#include "deepseek41_q5k_qkv_v6.hpp"
#include "deepseek41_q6k_qkv_v6.hpp"
#include "deepseek41_q6k_decode_fast.hpp"
#include "deepseek41_unsloth_bal_decode.hpp"
#include "deepseek41_unsloth_bal_wo_sh_v3.hpp"
#include "deepseek41_unsloth_bal_m16.hpp"
#include "deepseek41_unsloth_bal_m32.hpp"
#include "deepseek41_q8p_prefill_fast.hpp"
#include "deepseek41_q8p_int8_fast.hpp"
#include "deepseek41_q6k5k_int8_fast.hpp"
#include "deepseek41_moe_int8_fast.hpp"
#include "deepseek41_mla_int8_fast.hpp"
#include "deepseek41_hc_fast.hpp"
#include "deepseek41_f32_fast.hpp"
#include "deepseek41_bf16_dense.hpp"
#include "deepseek41_lossless_prefill_slice.hpp"
#include "deepseek41_lossless_moe_pf_fast.hpp"
#include "xe2_dsv41_woa_strided.hpp"
#include "xe2_dsv41_attn.hpp"
#include "xe2_dsv41_lossless_mla_fast.hpp"
#include "xe2_dsv41_lossless_mla_v4.hpp"
#include "xe2_dsv41_qkv_norm_rope_fuse.hpp"
#include "xe2_dsv41_mla_dpas.hpp"
#include "xe2_dsv41_wide_attn.hpp"
#include "deepseek41_commit_fast.hpp"
#include "xe2_dsv41_mla_qtile.hpp"
#include "dsv41_ep.hpp"
#if defined(__linux__) && __has_include("dsv41_expert_tier.hpp")
// Wave-22U 3-tier routed-expert offload (POSIX pread / posix_memalign). Other hosts keep every expert in VRAM.
#include "dsv41_expert_tier.hpp"
#define B70_DSV41_HAS_EXPERT_TIER 1
#endif
#include "deepseek41_engram.hpp"
#include "deepseek41_engram_fast.hpp"
#include "deepseek41_head_fast.hpp"
#include "deepseek41_weight_upload.hpp"
#include "../include/runtime/deepseek41_speed_cone.hpp"
#include "deepseek41_verify_width.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <exception>
#include <initializer_list>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <string_view>
#include <thread>
#include <tuple>
#include <utility>
#endif

namespace b70 {

namespace dsv41_graph_detail {

inline constexpr int kExperts = 384, kTopK = 6, kVerifyMax = 8;

// Wave-32 / 35: 128 sequences on the host. Every kernel still takes at most 32 slots; the launchers cut 33..128 into 2..4 slices.
inline constexpr int kMaxWideSlots = 128;

// B70_DSV41_WIDE64: exactly "0" restores the limit of 32 slots.
inline bool wide64_enabled() {
    const char* v = std::getenv("B70_DSV41_WIDE64");
    return !(v && v[0] == '0' && v[1] == '\0');
}

// B70_DSV41_WIDE128: exactly "0" restores the limit of 64 slots. B70_DSV41_WIDE64=0 still means 32.
inline bool wide128_enabled() {
    const char* v = std::getenv("B70_DSV41_WIDE128");
    return !(v && v[0] == '0' && v[1] == '\0');
}

inline std::string dsv41_wide_args_error(int wide_slots, const int32_t* tokens, const int32_t* slots,
                                         const int32_t* pos_arr, int B, const std::vector<int>& slot_pos,
                                         int max_ctx, int vocab) {
    if (wide_slots <= 1 || wide_slots > kMaxWideSlots || B < 1 || B > wide_slots)
        return "DeepSeek41: invalid wide batch size or slot count";
    if (!tokens || !slots || !pos_arr || slot_pos.size() < size_t(wide_slots))
        return "DeepSeek41: invalid wide batch buffers";
    std::array<bool, kMaxWideSlots> seen{};
    for (int m = 0; m < B; ++m) {
        const int s = slots[m], p = pos_arr[m];
        if (s < 0 || s >= wide_slots || seen[s]) return "DeepSeek41: invalid or duplicate slot";
        seen[s] = true;
        if (p < 0 || p >= max_ctx || (p && p != slot_pos[s])) return "DeepSeek41: invalid slot position";
        if (tokens[m] < 0 || tokens[m] >= vocab) return "DeepSeek41: token outside vocabulary";
    }
    return {};
}

inline size_t dsv41_wide_lcp_target(size_t planned, size_t saved, size_t len, size_t min_tokens,
                                    int lcp_hint, int slot_ctx, bool lcp_on) noexcept {
    if (!lcp_on) return 0;
    if (lcp_hint <= 0 || lcp_hint >= slot_ctx) return planned;
    const size_t hint = size_t(lcp_hint);
    if (hint >= min_tokens && hint >= saved && hint - saved >= PrefixLcpTracker::kMinGainTokens &&
        hint <= len && len - hint >= PrefixLcpTracker::kMinTailTokens)
        return std::max(planned, hint);
    return planned;
}

inline constexpr bool dsv41_should_clear_slot_lcp_on_pos0(bool armed, size_t saved) noexcept {
    return !(armed && saved == 0);
}

// Wave-36 (#641): the causal cone for WC. WC may end with <future_tokens>, the prompt rows its caller still feeds to
// this slot by WC. B70_DSV41_WIDE_CONE: exactly "0" ignores it; B70_DSV41_CAUSAL_CONE_PREFILL=0 turns off both cones.
inline bool wide_cone_enabled() {
    const char* v = std::getenv("B70_DSV41_WIDE_CONE");
    return !(v && v[0] == '0' && v[1] == '\0');
}
inline constexpr int kWideConeRing = 127;   // kSwa - 1: the ring rows a chunk reads

// Balanced / Speed prefill uses the row cone (bal_row_cone_ready). Wave-38: on by default; B70_DSV41_BAL_ROW_CONE set to
// exactly "0" restores the chunk cone.
inline bool bal_row_cone_enabled() {
    const char* s = std::getenv("B70_DSV41_BAL_ROW_CONE");
    return !(s && s[0] == '0' && s[1] == '\0');
}

// The part of a WC's hint that the cone may use. The Balanced cone counts chunks: with every later chunk between 127
// and cap rows wide (the last one may be narrower), one chunk refreshes a whole ring and at least ceil(rem / cap)
// chunks follow. A WIDER later chunk is the unsafe direction, so the count uses cap and never this chunk's width.
// Throws before any state changes when a slot with skipped blocks gets a request that breaks its earlier hints.
inline int64_t dsv41_wide_cone_future(int64_t future, int pos0, int M, int cap, int max_ctx, bool want_logits,
                                      bool row_cone, bool dirty, int promised_end) {
    const int64_t end = int64_t(pos0) + M;
    future = want_logits ? 0 : std::clamp<int64_t>(future, 0, std::max<int64_t>(0, max_ctx - end));
    if (!row_cone && future > 0 && (M < kWideConeRing || cap < 2 * kWideConeRing)) {
        if (dirty) throw std::invalid_argument("DeepSeek41: a non-final WC after a causal-cone chunk needs 127 rows");
        future = 0;   // nothing was skipped yet, so a full pass is exact
    }
    if (dirty && end + future < promised_end)
        throw std::invalid_argument("DeepSeek41: WC ends the prompt before the future_tokens of an earlier chunk");
    return future;
}

// Rows of the next pass. A Balanced cone request leaves no pass of 1..126 rows behind a full one.
inline constexpr int dsv41_wide_cone_rows(int left, int cap, bool chunk_cone) noexcept {
    return chunk_cone && left > cap && left - cap < kWideConeRing ? left - kWideConeRing : std::min(cap, left);
}

// Rows after pos that the cone may count on. A pending LCP checkpoint is a prompt end of its own: its snapshot needs
// the complete rings of all 40 blocks, as in run_prefill_span.
inline constexpr int64_t dsv41_wide_cone_rem(int64_t end, int pos, int lcp_target) noexcept {
    const int64_t rem = end > pos ? end - pos : 0;
    return lcp_target > 0 && lcp_target >= pos ? std::min<int64_t>(rem, lcp_target - pos) : rem;
}

// W samples before committing its input. WC and the single-sequence sampler already include that token.
inline void dsv41_repetition_history(std::vector<int32_t>& out, const std::vector<int32_t>& history,
                                     int last_n, int32_t cur_tok) {
    const bool append = cur_tok >= 0 && last_n != 0;
    const size_t keep = last_n < 0 ? history.size() : std::min(history.size(), size_t(last_n) - size_t(append));
    out.assign(history.end() - std::ptrdiff_t(keep), history.end());
    if (append) out.push_back(cur_tok);
}

inline constexpr size_t dsv41_wide_cache_bytes_estimate(size_t per_slot, int wide_slots) noexcept {
    return per_slot * size_t(wide_slots);
}

// SafeHighK (lxe/inference-optimization 95f3da63). Parse once per graph, but
// use the currently committed mode and actual verification width on every pass.
struct SafeHighKPolicy {
    int enabled = -1; // auto (Speed only), off, or on (Speed and Balanced)
    std::array<int, 4> budget{3, 2, 2, 1};

    static SafeHighKPolicy from_env() {
        SafeHighKPolicy p;
        if (const char* v = std::getenv("B70_DSV41_SAFE_HIGHK"); v && *v) {
            if (!std::strcmp(v, "0")) p.enabled = 0;
            else if (!std::strcmp(v, "1")) p.enabled = 1;
            else throw std::invalid_argument("DeepSeek41: B70_DSV41_SAFE_HIGHK must be 0 or 1");
        }
        if (const char* s = std::getenv("B70_DSV41_SAFE_HIGHK_BUDGET"); s && *s) {
            for (size_t i = 0; i < p.budget.size(); ++i) {
                if (*s < '0' || *s > '0' + kTopK || s[1] != (i + 1 == p.budget.size() ? '\0' : ','))
                    throw std::invalid_argument("DeepSeek41: B70_DSV41_SAFE_HIGHK_BUDGET expects four values 0..6");
                p.budget[i] = *s - '0';
                if (s[1]) s += 2;
            }
        }
        return p;
    }

    bool active(QualityMode mode, int M, int verify_rows, bool offload_active = false) const noexcept {
        return M >= 2 && M <= kVerifyMax && verify_rows == M &&
               ((mode == QualityMode::Speed && (enabled == 1 || (enabled < 0 && offload_active))) ||
                (mode == QualityMode::Balanced && enabled == 1));
    }
};

// The router selects by score + bias but emits unbiased weights scaled by
// weights_scale (normally 1.5). Rank indices by weight, preserving slot order
// on ties and leaving the ordered combine and the entire anchor untouched.
inline bool apply_safe_highk_policy(const SafeHighKPolicy& policy, QualityMode mode, int M, int verify_rows,
                                    const int32_t* ids, float* weights, bool offload_active = false) {
    if (!policy.active(mode, M, verify_rows, offload_active)) return false;
    std::array<bool, kExperts> active{};
    for (int m = 0; m < M; ++m) {
        bool positive = false;
        for (int k = 0; k < kTopK; ++k) {
            const int i = m * kTopK + k;
            if (ids[i] < 0 || ids[i] >= kExperts || weights[i] < 0 || !std::isfinite(weights[i]))
                throw std::runtime_error("DeepSeek41: invalid SafeHighK route packet");
            positive |= weights[i] > 0;
        }
        if (!positive) throw std::runtime_error("DeepSeek41: empty SafeHighK router row");
    }
    for (int k = 0; k < kTopK; ++k) active[ids[k]] = true;
    for (int m = 1; m < M; ++m) {
        const auto* row = ids + m * kTopK;
        float* w = weights + m * kTopK;
        int order[kTopK];
        double total = 0;
        for (int k = 0; k < kTopK; ++k) {
            total += w[k];
            int j = k;
            while (j && w[k] > w[order[j - 1]]) {
                order[j] = order[j - 1];
                --j;
            }
            order[j] = k;
        }
        int left = policy.budget[std::min(m - 1, 3)];
        bool keep[kTopK]{};
        double retained = 0;
        bool dropped = false;
        for (int k : order) {
            if (w[k] == 0) continue; // already pruned
            if (!active[row[k]]) {
                if (!left) {
                    dropped = true;
                    continue;
                }
                --left;
                active[row[k]] = true;
            }
            keep[k] = true;
            retained += w[k];
        }
        if (!dropped) continue;
        if (!retained) { // a zero override with no reusable expert
            const int k = order[0];
            keep[k] = active[row[k]] = true;
            retained = w[k];
        }
        const double scale = total / retained;
        for (int k = 0; k < kTopK; ++k) w[k] = keep[k] ? float(w[k] * scale) : 0.0f;
    }
    return true;
}

// EP-N requires all M*6 wire slots, including on one rank. Assign padding to
// one already participating rank, then remove it before any expert scheduling.
inline size_t pad_safe_highk_epn(int32_t* ids, const float* weights, size_t slots) {
    size_t first = 0;
    while (first < slots && !weights[first]) ++first;
    if (first == slots) throw std::runtime_error("DeepSeek41: empty SafeHighK packet");
    size_t padding = 0;
    for (size_t i = 0; i < slots; ++i) {
        if (weights[i]) continue;
        ids[i] = ids[first];
        ++padding;
    }
    return padding;
}

template<class Hit>
inline int compact_safe_highk_hits(const Hit* hits, int n, Hit* kept, uint16_t* rows) {
    int count = 0;
    for (int i = 0; i < n; ++i) {
        if (!hits[i].weight) continue;
        kept[count] = hits[i];
        rows[count++] = uint16_t(i);
    }
    return count;
}

inline int parse_dsv41_ddtree_override(const char* raw_env, const char* name = "B70_DSV41_DDTREE") {
    if (!raw_env || !*raw_env) return -1;
    if (std::strcmp(raw_env, "0") == 0) return 0;
    if (std::strcmp(raw_env, "1") == 0) return 1;
    throw std::invalid_argument(std::string("DeepSeek41: ") + name + " must be 0 or 1");
}

// Wave-23K: auto DDTree runs only in Balanced / Speed without offload. The 6x UD-IQ2_XXS solo-GPU sweep (gen 128,
// 0-ULP) measured Lossless 58.16 tok/s with the tree vs 60.41 without (sibling rows widen the scalar Lossless verify),
// while Balanced keeps 94.85 vs 93.71 (an M = 6 -> 8 XMX tile is almost free). B70_DSV41_DDTREE=0/1 still forces it.
inline bool resolve_dsv41_ddtree_enabled(const char* raw_env, bool offload_active, bool balanced_mode = true) {
    const int override_value = parse_dsv41_ddtree_override(raw_env);
    return override_value < 0 ? (!offload_active && balanced_mode) : override_value == 1;
}

// Wave-28Y: which routed-expert placement a run uses. An explicit B70_DSV41_EP_PLACE decides first (0 = identity, 1 =
// the file, which must then be set), then B70_DSV41_EP_PLACE_FILE, then the built-in table. The table changes which card
// computes an expert, so the last bits of Balanced output move with it: only a run that asks for Balanced or Speed at
// construction takes it (never Lossless or an unknown mode), on the geometry and six-card layout it was fitted to.
enum class EpPlaceMode { Identity, File, Auto };

inline EpPlaceMode resolve_ep_place_mode(const char* place_env, const char* file_env, bool auto_enabled,
                                         std::optional<QualityMode> initial_mode, int n_layers, int n_experts,
                                         bool ep6_layout) {
    const bool has_file = file_env && *file_env;
    if (place_env && *place_env) {
        char* end = nullptr;
        errno = 0;
        const long v = std::strtol(place_env, &end, 10);
        if (errno == 0 && end != place_env && v == 0) return EpPlaceMode::Identity;
        if (!has_file) throw std::invalid_argument("DeepSeek41: EP_PLACE requires B70_DSV41_EP_PLACE_FILE");
    }
    if (has_file) return EpPlaceMode::File;
    const bool fast_mode = initial_mode == QualityMode::Balanced || initial_mode == QualityMode::Speed;
    return auto_enabled && fast_mode && ep6_layout && n_layers == dsv41_ep::kDefaultPlaceLayers &&
                   n_experts == dsv41_ep::kDefaultPlaceExperts
               ? EpPlaceMode::Auto : EpPlaceMode::Identity;
}

// A placement only the EP6 path can run: a file is an error elsewhere, the built-in table silently gives way.
inline EpPlaceMode ep_place_after_offload(EpPlaceMode mode, bool ep6_fast) {
    if (ep6_fast || mode == EpPlaceMode::Identity) return mode;
    if (mode == EpPlaceMode::File)
        throw std::invalid_argument(
            "DeepSeek41: B70_DSV41_EP_PLACE_FILE is only supported on the 6-card Tier-0 EP6 path");
    return EpPlaceMode::Identity;
}

// Wave-29A: the built-in table is not contiguous, so the loader packs whole experts into its staging buffer and refuses one
// that does not fit (F16 / BF16 / F32 banks). Identity slices stream through the same buffer in pieces.
inline EpPlaceMode ep_place_fits_stage(EpPlaceMode mode, size_t max_expert_bytes, size_t stage_bytes) {
    return mode == EpPlaceMode::Auto && max_expert_bytes > stage_bytes ? EpPlaceMode::Identity : mode;
}

// kDefaultBalancedPlace row il is rank-major, as a line of a placement file: rank r's 64 experts in local order.
inline std::array<dsv41_ep::Ep6BlockPlacement, dsv41_ep::kNumBlocks> default_ep6_placements() {
    static_assert(dsv41_ep::kDefaultPlaceLayers == dsv41_ep::kNumBlocks &&
                  dsv41_ep::kDefaultPlaceExperts == dsv41_ep::kTotalExperts);
    std::array<dsv41_ep::Ep6BlockPlacement, dsv41_ep::kNumBlocks> out;
    for (size_t il = 0; il < out.size(); ++il) {
        dsv41_ep::Ep6BlockPlacement::Table table;
        for (size_t r = 0; r < table.size(); ++r)
            for (size_t k = 0; k < table[r].size(); ++k)
                table[r][k] = dsv41_ep::kDefaultBalancedPlace[il][r * table[r].size() + k];
        std::string err;
        if (!dsv41_ep::validate_block_placement(table, out[il], &err))
            throw std::logic_error("DeepSeek41: built-in EP placement, block " + std::to_string(il) + ": " + err);
    }
    return out;
}

// W22W-BF16-DENSE-BEGIN (test_dsv41_w22w_stage3_formats_gpu.cpp compiles this region verbatim)
// Wave-22W Stage 3: raw GGML_BF16 projections (UD-Q3_K_XL blocks 14..26: attn_q_a, attn_q_b, attn_kv,
// attn_output_a, attn_output_b). They are never repacked and never reach a Q8_0 / Q6_K / Q5_K fused helper.
// Lossless and verification run launch_gemm's M = 1 kernel family (BF16 ESIMD / multi-row GEMV, K-parallel GEMV
// for N <= 512) under VerifyScope in verify_chunk_cap row chunks, so a row's bits never depend on M.
// Wave-23G: B70_DSV41_BF16_DENSE_XMX=1 by default permits BF16 XMX GEMM outside verification with the Balanced
// dense layout. This can change Balanced output. Set it to 0 to keep the row-invariant path.
inline bool bf16_dense_xmx_enabled() {
    static const bool on = env_flag("B70_DSV41_BF16_DENSE_XMX", true);
    return on;
}

#ifndef B70_SHARED_HOST_ONLY
inline void project_dense_bf16(sycl::queue& q, uint32_t type, const uint8_t* w, int N, int K, const float* x,
                               float* y, int M, bool balanced_xmx) {
    if (type != GGML_BF16 || !w || !x || !y || N < 1 || K < 1 || M < 1)
        throw std::logic_error("DeepSeek41: invalid BF16 dense projection");
    if (balanced_xmx && !verify_mode_on()) {
        launch_gemm(q, GGML_BF16, w, x, y, N, K, M, nullptr, false, false, false, false,
                    kernel_plan::gemv_runtime_plan(), drafter_mode_on());
        return;
    }
    VerifyScope scope(true);
    for (int off = 0; off < M;) {
        const int n = verify_chunk_cap(M - off, kVerifyChunkMax);
        launch_gemm(q, GGML_BF16, w, x + size_t(off) * size_t(K), y + size_t(off) * size_t(N), N, K, n,
                    nullptr, false, false, false, false,
                    kernel_plan::gemv_runtime_plan(), drafter_mode_on());
        off += n;
    }
}
#endif
// W22W-BF16-DENSE-END

// Issue #611 (Wave-26V): resident bank layout decision for ExpertBank::mxfp4_striped. Matches every path that
// calls run_mxfp4_experts(..., dpas = bank_xmx_packed): all-MXFP4 banks (gate == up == down == MXFP4) and
// symmetric DPAS IQ gate/up + MXFP4 down (UD-Q3_K_XL's IQ3_XXS/IQ2_S + MXFP4 blocks, Wave-25R). Non-DPAS
// gate/up + MXFP4 down (e.g. Q4_K/Q3_K gate/up + MXFP4 down) and asymmetric banks reach run_mxfp4_experts with
// dpas=false (scalar raw-row kernels) and must never stripe.
// Raw GGML IDs avoid pulling gguf.hpp into standalone B70_SHARED_HOST_ONLY -Iarcane/include/runtime builds.
constexpr bool dsv41_is_dpas_quant_type_id(uint32_t t) noexcept {
    return t == 16u || t == 17u || t == 18u || t == 19u || t == 21u || t == 22u || t == 29u;
}
constexpr bool dsv41_mxfp4_bank_striped(uint32_t gate_type, uint32_t up_type, uint32_t down_type, bool want_packed,
                                        bool striped_enabled, bool mxfp4_tensors_eligible) noexcept {
    constexpr uint32_t kMxfp4 = 39u;
    const bool gate_up_ok = (gate_type == kMxfp4 && up_type == kMxfp4) ||
                            (up_type == gate_type && dsv41_is_dpas_quant_type_id(gate_type));
    return want_packed && striped_enabled && mxfp4_tensors_eligible && down_type == kMxfp4 && gate_up_ok;
}

} // namespace dsv41_graph_detail
} // namespace b70

#ifndef B70_SHARED_HOST_ONLY
namespace b70 {
namespace dsv41_graph_detail {

inline constexpr int kWidePositions = 32;   // of one launch
struct WidePositions {
    int32_t* dst;
    std::array<int32_t, kWidePositions> pos;
    int B;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }
    void operator()() const {
#pragma unroll
        for (int m = 0; m < kWidePositions; ++m)
            if (m < B) dst[m] = pos[m];
    }
};

// Wave-25H: 32 positions travel in one 144-byte argument block; the unrolled
// loop stores with constant indices (no private array, no spill).
static_assert(sizeof(WidePositions) <= 160);

inline void set_wide_positions(sycl::queue& q, int32_t* pos_dev, const std::array<int32_t, kMaxWideSlots>& pos, int B) {
    for (int first = 0; first < B; first += kWidePositions) {   // one launch for every 32 slots
        WidePositions k{pos_dev + first, {}, std::min(kWidePositions, B - first)};
        std::copy_n(pos.begin() + first, k.B, k.pos.begin());
        q.single_task(k);
    }
}

inline constexpr int kLayers = 40, kVocab = 129280;
inline constexpr int kFf = 2304, kRanks = 6, kLocalExperts = kExperts / kRanks;
inline constexpr int kQLora = 1280, kHeads = 64, kHeadDim = 512, kRope = 64, kQDim = kHeads * kHeadDim;
inline constexpr int kOGroups = 8, kOLora = 1024, kOGroupIn = kQDim / kOGroups, kOCat = kOGroups * kOLora;
inline constexpr int kIdxHeads = 32, kIdxDim = 128, kIdxQ = kIdxHeads * kIdxDim;
inline constexpr int kHc = 4, kStream = kHc * kEmbd, kMix = (2 + kHc) * kHc;
inline constexpr int kEngramCols = 24, kEngramWidth = 256, kEngramIn = kEngramCols * kEngramWidth;
inline constexpr int kEngramOut = (kHc + 1) * kEmbd;
inline constexpr int kSwa = 128, kTopKRows = 512, kCandBlock = 8, kCandTopKBlocks = 2048, kCandSource = 20;
inline constexpr int kDefaultChunk = 512, kMaxChunk = dsv41_prompt_tiles::kMaxRows;
// Wave-22U: kRanks / kLocalExperts describe the measured EP6 layout; a run uses 1..kMaxRanks cards and each rank
// owns Dsv41PlacementPlan::target_experts(r) <= kExperts routed experts.
inline constexpr int kMaxRanks = dsv41_ep::kMaxEpRanks;

// Wave-21M Card-5 cold-DRAM ABBA ratios, summed over 1..6 hits for each pass.
inline constexpr double lossless_hits_mr_speedup(uint32_t wtype, dsv41_lossless_hits_mr::Pass pass) noexcept {
    const bool gate_up = pass == dsv41_lossless_hits_mr::Pass::gate_up;
    switch (wtype) {
        case GGML_IQ1_M:   return gate_up ? 1.7411 : 1.6529;
        case GGML_IQ1_S:   return gate_up ? 1.8871 : 1.6701;
        case GGML_IQ2_XS:  return gate_up ? 1.0701 : 1.2072;
        case GGML_IQ2_XXS: return gate_up ? 0.9557 : 1.0384;
        case GGML_IQ2_S:   return gate_up ? 0.9896 : 0.9983;
        case GGML_IQ3_XXS: return gate_up ? 1.0181 : 1.0480;
        default:           return 0.0;
    }
}

constexpr int prefill_width(int requested, int capacity) noexcept {
    return requested > 0 ? std::clamp(requested, 1, capacity) : capacity;
}
static_assert(prefill_width(0, 128) == 128 && prefill_width(-1, 64) == 64 &&
              prefill_width(1, 256) == 1 && prefill_width(127, 256) == 127 && prefill_width(256, 64) == 64);
inline constexpr int kExpertBatch = 64;
// Linear verify (prompt lookup, DSpark chain): cur_tok + at most 5 drafts. Wave-22E DDTree verify: up to 8 tree nodes
// (anchor + 5 spine drafts + 2 siblings), so every verify buffer is sized kVerifyMax.
inline constexpr int kLinearVerifyMax = 6;
inline constexpr int kTapLayer0 = 37;     // DSpark taps: HC means at the input of blocks 37, 38, 39
static_assert(kVerifyMax <= kVerifyChunkMax && kVerifyMax <= kDefaultChunk);
static_assert(kVerifyMax == dsv41_attn::kMaxTreeM && kLinearVerifyMax <= kVerifyMax);

// W21S-CONE-BEGIN (test_dsv41_w21s_causal_cone_cpu.py compiles this region verbatim)
// Wave-21S causal-cone prefill (B70_DSV41_CAUSAL_CONE_PREFILL, default 1): a non-final dsv41_prefill chunk runs blocks
// [0, causal_cone_blocks(rem, width)) and skips a suffix inside 21..39. Those blocks keep nothing across chunks except
// their 128-slot window rings: KV sources and the source-20 mirror are written at blocks <= 20, and top-k rows,
// candidates and k_sel are rebuilt every pass. A row at p reads ring positions [p - 127, p - 1].
// No row-invariance is assumed. A block runs a chunk only when every input row of that chunk is exact; its first chunk
// after a skip (stale ring reads) only writes exact ring rows and feeds no later block. Every chunk but the last is
// `width` wide, so g = ceil(127 / width) chunks cover one window: block b may start g chunks after block b - 1 and
// block 39 g chunks before the last. Block b runs the chunk followed by `future` chunks iff g * (40 - b) >= future;
// the last chunk (head, taps, final rings) runs every block. Running more blocks than this in any chunk is also exact.
constexpr int causal_cone_blocks(int64_t rem, int64_t width) noexcept {
    if (rem <= 0 || width <= 0) return kLayers;
    const int64_t g = (int64_t(kSwa) - 1 + width - 1) / width;
    const int64_t future = (rem + width - 1) / width;
    const int64_t steps = (future + g - 1) / g;
    return int(std::clamp<int64_t>(int64_t(kLayers) + 1 - steps, int64_t(kCandSource) + 1, kLayers));
}

// Lossless row-independent path. Block b >= 21 needs positions >= L - 128 - 127*(39-b)
// to preserve the final rings and prediction. A whole chunk ending at L - rem - 1
// intersects that suffix iff rem <= 127*(40-b). Rows before it can read stale
// window state, so this bound is valid only when no row can affect another row's
// projection or routed FFN. The compressed KV sources through block 20 always run.
constexpr int row_cone_blocks(int64_t rem) noexcept {
    if (rem <= 0) return kLayers;
    const int64_t steps = 1 + (rem - 1) / (kSwa - 1);
    return int(std::clamp<int64_t>(int64_t(kLayers) + 1 - steps, int64_t(kCandSource) + 1, kLayers));
}
// Experimental post-only epilogue: only a full-sized row-cone prefill chunk with a real block cut.
constexpr bool cone_post_only_candidate(bool enabled, bool lossless_resident_row_cone, int M,
                                        int n_blocks, int head_rows, int tap_rows, bool verify) noexcept {
    return enabled && lossless_resident_row_cone && M >= 256 && n_blocks > 0 && n_blocks < kLayers &&
           head_rows == 0 && tap_rows == 0 && !verify;
}
// W21S-CONE-END
static_assert(causal_cone_blocks(0, 512) == 40 && causal_cone_blocks(1, 512) == 40 &&
              causal_cone_blocks(513, 512) == 39 && causal_cone_blocks(19 * 512, 512) == 22 &&
              causal_cone_blocks(20 * 512, 512) == 21 && causal_cone_blocks(1 << 30, 512) == 21 &&
              causal_cone_blocks(8 * 64, 64) == 37 && causal_cone_blocks(5, 0) == 40);
// W30B-DIST-IDX20-BEGIN (pure host C++; a CPU test can compile this region verbatim after the constants above)
// Wave-30B (#637): one source-20 selection chunk on ranks 3, 4 and 5, query rows [0, m1), [m1, m2), [m2, M). The list
// widths of a selection depend on its last position alone, so rank 3's end (the smallest) and the chunk's end must agree;
// from M = 288 on that means pos0 + m1 >= 16377: 2048 candidate blocks for every rank. A row then sees more than
// kTopKRows rows and every masked block it keeps has an ID below 2048, so no list depends on where the chunk ends.
struct DistIdx20Plan {
    bool active = false;
    int m1 = 0, m2 = 0, kb = 0, kr = 0;
};
inline constexpr DistIdx20Plan plan_dist_idx20(bool enabled, bool verify_tree, bool wide_step, bool is_cand20, int ratio,
                                               int pos0, int M, int max_M, int commit_rows, int mirror_chunk_rows,
                                               bool p2p_ok, bool mirrors_45) noexcept {
    if (!enabled || verify_tree || wide_step || !is_cand20 || ratio != 1 || M < 288 || M > max_M || commit_rows < 0 ||
        commit_rows > mirror_chunk_rows || !p2p_ok || !mirrors_45 || pos0 < 0 || pos0 > INT32_MAX - M)
        return {};
    const int third = M / 3, rest = M % 3;
    const int m1 = third + (rest > 0), m2 = m1 + third + (rest > 1);   // 288: 96 / 96 / 96, 512: 171 / 171 / 170
    const int end0 = pos0 + m1, end2 = pos0 + M;
    const int kb0 = std::min((end0 - 1) / kCandBlock + 1, kCandTopKBlocks);
    const int kb2 = std::min((end2 - 1) / kCandBlock + 1, kCandTopKBlocks);
    const int kr0 = std::min(end0, kTopKRows), kr2 = std::min(end2, kTopKRows);
    if (kb0 != kb2 || kr0 != kr2) return {};
    return {true, m1, m2, kb0, kr0};
}
// W30B-DIST-IDX20-END
constexpr DistIdx20Plan dist_idx20_probe(int pos0, int M) noexcept {
    return plan_dist_idx20(true, false, false, true, 1, pos0, M, 512, M, 4096, true, true);
}
static_assert(dist_idx20_probe(16384, 512).m1 == 171 && dist_idx20_probe(16384, 512).m2 == 342 &&
              dist_idx20_probe(16281, 288).active && dist_idx20_probe(16281, 288).kb == kCandTopKBlocks &&
              !dist_idx20_probe(16280, 288).active && !dist_idx20_probe(16384, 287).active &&
              !dist_idx20_probe(0, 512).active && dist_idx20_probe(INT32_MAX - 512, 512).active);

static_assert(kDsv41HitPackMax == kLinearVerifyMax * kTopK && kDsv41HitPackMax <= kExpertBatch);
static_assert(kExpertBatch * (2 * kEmbd + 3 * kFf) * sizeof(float) <= (5u << 20));
static_assert(kMaxChunk * kTopK <= 8192 /* 13-bit EP slot index */ && kLocalExperts <= kExpertBatch);

// The frozen Track A contract, the HC / MoE kernels and the EP6 communicator must agree with this graph's geometry.
static_assert(dsv41_attn::kDim == kEmbd && dsv41_attn::kQLora == kQLora && dsv41_attn::kHeads == kHeads);
static_assert(dsv41_attn::kHeadDim == kHeadDim && dsv41_attn::kRopeDim == kRope);
static_assert(dsv41_attn::kOGroups == kOGroups && dsv41_attn::kOLora == kOLora);
static_assert(dsv41_attn::kIdxHeads == kIdxHeads && dsv41_attn::kIdxDim == kIdxDim && dsv41_attn::kSwa == kSwa);
static_assert(dsv41_attn::kCompRowHalfs == kHeadDim + kIdxDim && dsv41_attn::kTopK == kTopKRows);
static_assert(dsv41_attn::kCandBlockSize == kCandBlock && dsv41_attn::kCandTopKBlocks == kCandTopKBlocks);
static_assert(dsv41_hc::D == uint32_t(kEmbd) && dsv41_hc::S == uint32_t(kHc) && dsv41_hc::MIX_OUT == uint32_t(kMix));
static_assert(dsv41_ep::kEpRanks == kRanks && dsv41_ep::kNumBlocks == kLayers && dsv41_ep::kTotalExperts == kExperts);
static_assert(dsv41_ep::kExpertsPerRank == kLocalExperts && dsv41_ep::kTopK == kTopK && dsv41_ep::kEmbd == kEmbd);
static_assert(dsv41_ep::kStreamFloats == kStream && dsv41_ep::kCompRowHalfs == kHeadDim + kIdxDim);
static_assert(dsv41_ep::block_owner(kCandSource) == dsv41_ep::kSource20OwnerRank);
static_assert(dsv41_engram::kCols == size_t(kEngramCols) && dsv41_engram::kWidth == size_t(kEngramWidth));

inline const char* type_name(uint32_t t) {
    switch (t) {
        case GGML_F32: return "F32";
        case GGML_BF16: return "BF16";
        case GGML_Q8_0: return "Q8_0";
        case GGML_Q6_K: return "Q6_K";
        case GGML_Q5_K: return "Q5_K";
        case GGML_Q2_K: return "Q2_K";
        case GGML_Q3_K: return "Q3_K";
        case GGML_IQ1_S: return "IQ1_S";
        case GGML_IQ1_M: return "IQ1_M";
        case GGML_IQ2_XXS: return "IQ2_XXS";
        case GGML_IQ2_XS: return "IQ2_XS";
        case GGML_IQ2_S: return "IQ2_S";
        case GGML_IQ3_XXS: return "IQ3_XXS";
        case GGML_IQ3_S: return "IQ3_S";
        case GGML_IQ4_NL: return "IQ4_NL";
        case GGML_MXFP4: return "MXFP4";
        default: return ggml_type_name(t);   // Wave-22Y: every GGML name, never "other"
    }
}

// Projection types this graph sends to launch_gemm. Anything else fails at load, not mid-forward.
// Wave-22W Stage 3: UD-Q3_K_XL keeps attn_q_a / attn_q_b / attn_kv / attn_output_a / attn_output_b of blocks 14..26 in
// GGML_BF16 (raw bytes on the card, never repacked); launch_gemm / launch_gemm_normed_xmx own the BF16 dispatch.
// dense_type_native: the types with this graph's fused helpers (Q8_0 / Q6_K / Q5_K, XMX-repacked in Balanced) and BF16.
inline bool dense_type_native(uint32_t t) {
    return t == GGML_Q8_0 || t == GGML_Q6_K || t == GGML_Q5_K || t == GGML_BF16;
}
// Wave-22Y: plus every other format launch_gemm reads raw (other GGUF quant mixes). The fused helpers check the exact
// type, so these always reach project_rows; in Balanced they stay raw in place (dense_stays_raw_in_xmx).
inline bool dense_type_ok(uint32_t t) {
    return dense_type_native(t) || t == GGML_Q4_K || t == GGML_IQ4_XS || t == GGML_IQ4_NL || t == GGML_IQ3_S ||
           t == GGML_MXFP4 || t == GGML_F16 || t == GGML_F32 || t == GGML_Q4_0 || t == GGML_Q5_0 || t == GGML_Q2_K ||
           t == GGML_Q3_K;
}
// Balanced repacks only Q8_0 (-> Q8_0_P planar) and Q5_K / Q6_K (in-place XMX tiles). Every other dense type, BF16
// included, keeps its GGUF bytes in both layouts: no repack, no scratch, and the head is never split.
inline constexpr bool dense_stays_raw_in_xmx(uint32_t t) {
    return t != GGML_Q8_0 && t != GGML_Q8_0_P && t != GGML_Q5_K && t != GGML_Q6_K;
}
// Routed experts: the fused-hit I-quant / K-quant set, plus IQ3_S (per-hit launch_gemm in Lossless, XMX DPAS in
// Balanced) and MXFP4 (xe2_dsv41_mxfp4_moe.hpp grouped kernels). The six UD-Q3_K_XL (gate, up, down) combinations:
// Q3_K x3, IQ3_XXS + IQ3_S, IQ3_XXS + MXFP4, IQ3_S + Q3_K, IQ2_S + MXFP4 and MXFP4 x3.
inline bool expert_type_native(uint32_t t) {
    return dsv41_hits_iquant_supported(t) || t == GGML_IQ3_S || t == GGML_MXFP4;
}
// Wave-22Y: plus the types launch_gemm reads raw. They are not fused-hit or DPAS types, so run_local_experts_bank_mode
// sends them to the per-hit / per-expert launch_gemm route (a scale pass after the down) in both modes; an MXFP4 down
// after such a gate / up keeps the grouped MXFP4 down (scan_mxfp4_experts still requires MXFP4 x3 for an MXFP4 gate).
inline bool expert_type_ok(uint32_t t) {
    return expert_type_native(t) || t == GGML_Q4_K || t == GGML_Q5_K || t == GGML_Q6_K || t == GGML_Q8_0 ||
           t == GGML_IQ4_XS || t == GGML_IQ4_NL || t == GGML_BF16 || t == GGML_F16 || t == GGML_F32 ||
           t == GGML_Q4_0 || t == GGML_Q5_0;
}

inline std::string shape_str(const TensorInfo& t) {
    std::string s = "[";
    for (uint32_t i = 0; i < t.n_dims; ++i) s += (i ? ", " : "") + std::to_string(t.ne[i]);
    return s + "] " + type_name(t.type);
}

inline const TensorInfo& tensor(const GGUFFile& g, const std::string& name, std::initializer_list<int64_t> shape) {
    const TensorInfo* t = g.find(name);
    if (!t) throw std::invalid_argument("DeepSeek41: missing tensor " + name);
    if (t->n_dims != shape.size() || !std::equal(shape.begin(), shape.end(), t->ne,
            [](int64_t want, uint64_t got) { return want > 0 && uint64_t(want) == got; }))
        throw std::invalid_argument("DeepSeek41: unexpected shape " + shape_str(*t) + " for " + name);
    if (!t->host_ptr || !t->nbytes) throw std::invalid_argument("DeepSeek41: unmapped tensor " + name);
    return *t;
}

inline int64_t meta_int(const GGUFFile& g, const std::string& key) {
    const auto it = g.meta_i.find(key);
    if (it == g.meta_i.end()) throw std::invalid_argument("DeepSeek41: missing GGUF key " + key);
    return it->second;
}

inline double meta_float(const GGUFFile& g, const std::string& key) {
    const auto it = g.meta_f.find(key);
    if (it == g.meta_f.end()) throw std::invalid_argument("DeepSeek41: missing GGUF key " + key);
    return it->second;
}

inline std::vector<int64_t> meta_ints(const GGUFFile& g, const std::string& key) {
    const auto it = g.meta_ia.find(key);
    if (it == g.meta_ia.end()) throw std::invalid_argument("DeepSeek41: missing GGUF array " + key);
    return it->second;
}

inline size_t round_up(size_t v, size_t a) { return (v + a - 1) / a * a; }

inline long long mem_available_mib() {
#if defined(__linux__)
    std::FILE* f = std::fopen("/proc/meminfo", "r");
    if (!f) return -1;
    char line[256];
    long long kb = -1;
    while (std::fgets(line, sizeof(line), f))
        if (std::sscanf(line, "MemAvailable: %lld kB", &kb) == 1) break;
    std::fclose(f);
    return kb < 0 ? -1 : kb / 1024;
#else
    return -1;
#endif
}

struct BatchRows {
    uint16_t index[kExpertBatch];
    int operator[](int j) const { return select_hit(index, j); }
};

inline sycl::nd_range<1> hit_grid(int count) {
    static_assert(kEmbd % 256 == 0);
    return sycl::nd_range<1>{size_t(count) * kEmbd, 256};
}

struct Dsv41GatherHitRowsKernel : HitKernelProperties {
    const float* x;
    float* batch;
    BatchRows tokens;

    void operator()(sycl::nd_item<1> it) const {
        const int i = int(it.get_global_linear_id());
        batch[i] = x[tokens[i / kEmbd] * kEmbd + i % kEmbd];
    }
};

// Inverse of RepackQ8ToPlanarKernel. Copy the scale bits verbatim, including non-canonical FP16 values.
struct UnpackPlanarQ8ToRawKernel {
    const uint8_t* src_planar;
    uint8_t* dst_q8;
    size_t total_blocks;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }

    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const size_t blk_idx = it.get_group(0) * 8u + sg.get_group_linear_id();
        if (blk_idx >= total_blocks) return;
        const auto lane = sg.get_local_linear_id();
        // K is a multiple of 32, so the flattened block index spans the quant plane without padding.
        const auto* src_q16 = reinterpret_cast<const uint16_t*>(src_planar + blk_idx * 32u);
        auto* dblk = dst_q8 + blk_idx * 34u;
        if (lane == 0) {
            const auto* src_d = reinterpret_cast<const uint16_t*>(src_planar + total_blocks * 32u);
            std::memcpy(dblk, src_d + blk_idx, sizeof(uint16_t));
        }
        reinterpret_cast<uint16_t*>(dblk + 2)[lane] = src_q16[lane];
    }
};

inline void launch_unrepack_planar_to_q8_0(sycl::queue& q, const uint8_t* src_planar, uint8_t* dst_q8, int N, int K) {
    const size_t total_blocks = size_t(N) * size_t(K / 32);
    constexpr size_t wg = 8 * 16;
    q.parallel_for(sycl::nd_range<1>((total_blocks + 7) / 8 * wg, wg),
                   UnpackPlanarQ8ToRawKernel{src_planar, dst_q8, total_blocks});
}

// Row-invariant projections: under VerifyScope verify_chunk_cap keeps every launch at <= kVerifyChunkMax rows on the
// M = 1 kernel family. Outside verify mode it returns M unchanged.
inline void project_rows(sycl::queue& q, const DevWeight& w, const float* x, float* y, int M) {
    for (int off = 0; off < M;) {
        const int n = verify_chunk_cap(M - off, kVerifyChunkMax);
        launch_gemm(q, w.type, w.ptr, x + size_t(off) * size_t(w.K), y + size_t(off) * size_t(w.N), w.N, w.K, n,
                    nullptr, false, false, false, false,
                    kernel_plan::gemv_runtime_plan(), drafter_mode_on());
        off += n;
    }
}

inline void project_dense(sycl::queue& q, const DevWeight& w, const float* x, float* y, int M,
                          bool xmx_packed, bool q8p_fp16_prefill = false, bool reuse_p = false,
                          bool lossless_m32 = false, bool fast_kquant_prefill = false) {
    if (w.type == GGML_BF16) {   // Wave-22W: before every quantized branch (xmx_packed = Balanced dense layout)
        project_dense_bf16(q, w.type, w.ptr, w.N, w.K, x, y, M, xmx_packed && bf16_dense_xmx_enabled());
        return;
    }
    if (dense_stays_raw_in_xmx(w.type)) {   // Wave-22Y: raw GGUF bytes in both layouts, never a packed reader
        project_rows(q, w, x, y, M);
        return;
    }
    if (xmx_packed) {
        if (w.type == GGML_Q5_K || w.type == GGML_Q6_K) {
            if (fast_kquant_prefill && M >= 16 && !verify_mode_on() &&
                dsv41_fast::kquant::mt_wins(w.type, w.N, w.K, M) &&
                dsv41_fast::launch_dsv41_kquant_prefill_mt(q, w.type, w.ptr, x, y, w.N, w.K, M))
                return;
            // Raw kernels cannot read the in-place XMX tiles.
            if (!dense_kquant_iq4xs_dpas::launch_dense_dpas_m8(
                    q, w.type, w.ptr, x, y, w.N, w.K, M, nullptr, false, nullptr, w.N,
                    kernel_plan::dense_dpas_plan(M), ::b70::prof_emit))
                throw std::runtime_error("DeepSeek41: cannot dispatch packed K-quant dense projection");
            return;
        }
        if (w.type == GGML_Q8_0_P) {
            // The M8 launcher slices wider batches internally (winning N <= 5120 at M=9..32;
            // wider N=32768/20480 uses the single-pass GEMM path at M=9..32 and EsimdXmx at M>=33).
            if (M <= 8 || verify_mode_on() || (q8p_fp16_prefill && M <= 32 && w.N <= 5120)) {
                if (q8p_dpas::launch_q8p_dpas_m8(q, w.type, w.ptr, x, y, w.N, w.K, M, nullptr, false, w.N, ::b70::prof_emit))
                    return;
            } else if (q8p_fp16_prefill && w.N >= 128) {
                const bool can_reuse = reuse_p && !verify_mode_on() && M >= 64 && (M % 32) == 0 && w.N >= 1024;
                launch_gemm_normed_xmx(q, w.type, w.ptr, x, y, w.N, w.K, M, can_reuse, nullptr, false, true,
                                       kernel_plan::gemv_runtime_plan(), drafter_mode_on());
                return;
            }
        }
    } else if (lossless_m32 && w.type == GGML_Q8_0) {
        if (dsv41_fast::launch_lossless_q8_0_m32_exact(q, w.type, w.ptr, x, y, w.N, w.K, M))
            return;
    }
    project_rows(q, w, x, y, M);
}

// attn_output_a: eight [4096 -> 1024] groups (rows g*1024 .. g*1024 + 1023), concatenated, then attn_output_b.
// Shared by the target blocks and the DSpark stages.
inline void project_attn_out_dense(sycl::queue& q, const DevWeight& wo_a, const DevWeight& wo_b, const float* attn,
                                   float* grp_in, float* grp_out, float* cat, float* out, int M, bool xmx_packed,
                                   bool q8p_fp16_prefill = false, bool lossless_m32 = false,
                                   float* scratch_in_32k = nullptr, float* attn_scratch_8k = nullptr,
                                   bool fast_kquant_prefill = false) {
    auto project = [&](const DevWeight& w, const float* x, float* y) {
        project_dense(q, w, x, y, M, xmx_packed, q8p_fp16_prefill, false, lossless_m32, fast_kquant_prefill);
    };
    if (M > 8 && scratch_in_32k && attn_scratch_8k) {
        dsv41_fast::launch_dsv41_deinterleave_wo_a_in(q, attn, scratch_in_32k, M);
        for (int g = 0; g < kOGroups; ++g) {
            DevWeight wg = wo_a;
            wg.ptr = wo_a.ptr + size_t(g) * kOLora * wo_a.row_bytes;
            wg.N = kOLora;
            project(wg, scratch_in_32k + size_t(g) * size_t(M) * kOGroupIn,
                    attn_scratch_8k + size_t(g) * size_t(M) * kOLora);
        }
        dsv41_fast::launch_dsv41_interleave_wo_a_out(q, attn_scratch_8k, cat, M);
        project(wo_b, cat, out);
        return;
    }
    for (int g = 0; g < kOGroups; ++g) {
        DevWeight wg = wo_a;
        wg.ptr = wo_a.ptr + size_t(g) * kOLora * wo_a.row_bytes;
        wg.N = kOLora;
        if (M == 1) {
            // Both group views are contiguous for a single token.
            project(wg, attn + size_t(g) * kOGroupIn, cat + size_t(g) * kOLora);
            continue;
        }
        dsv41_attn::extract_wo_a_group_in(q, attn, grp_in, M, g);
        project(wg, grp_in, grp_out);
        dsv41_attn::insert_wo_a_group_out(q, grp_out, cat, M, g);
    }
    project(wo_b, cat, out);
}

// Wave-31: the four planes of an exact-890 FP4 slab of `rows` rows, in the order of their offsets.
inline dsv41_ep::Dsv41KvPlanes fp4_kv_planes(size_t rows) {
    const dsv41_kv_fp4::Fp4SlabLayout l(rows);
    return {{{{l.comp_data_offset, size_t(dsv41_kv_fp4::kCompDataBytes)},
              {l.comp_scale_offset, size_t(dsv41_kv_fp4::kCompScaleBytes)},
              {l.idx_data_offset, size_t(dsv41_kv_fp4::kIdxDataBytes)},
              {l.idx_scale_offset, size_t(dsv41_kv_fp4::kIdxScaleBytes)}}}, 4};
}

// hc_visit overwrites all live rows and the odd pending pair. Clear exactly the complement.
inline size_t clear_restore_tail(sycl::queue& q, const dsv41_attn::CompressedSourceCache& src, int pos, int ratio) {
    const size_t live_rows = size_t(pos) / size_t(ratio);
    if (live_rows > size_t(src.max_rows))
        throw std::runtime_error("DeepSeek41: host-cache prefix exceeds compressed cache capacity");
    const size_t tail = src.clear_rows_from(q, live_rows);   // FP4: each plane of the slab has its own tail
    if (ratio == 2 && pos % 2 == 0) {
        constexpr size_t pending = size_t(kHeadDim) * sizeof(float);
        q.memset(src.pending_kv, 0, pending);
        q.memset(src.pending_gate, 0, pending);
        return tail + 2 * pending;
    }
    return tail;
}

// Wave-22U --embed-host: raw token_embd rows straight from the GGUF file (bounded pread into a pageable buffer).
// Row i of dst holds token toks[i]; a negative token leaves its row untouched (the lookup writes zeros for it).
inline void read_host_embd_rows(const TensorInfo& t, size_t row_bytes, const int32_t* toks, int n, uint8_t* dst) {
    if (!t.file_ptr || !t.host_ptr || !t.file_ptr->data || t.host_ptr < t.file_ptr->data || !row_bytes)
        throw std::logic_error("DeepSeek41: --embed-host table is not file backed");
    const uint64_t base = uint64_t(t.host_ptr - t.file_ptr->data);
    const uint64_t rows = t.ne[1];
    if (base > t.file_ptr->size || t.nbytes > t.file_ptr->size - base || rows * row_bytes != t.nbytes)
        throw std::logic_error("DeepSeek41: --embed-host table extends past its file");
    for (int i = 0; i < n; ++i) {
        if (toks[i] < 0) continue;
        if (uint64_t(toks[i]) >= rows) throw std::invalid_argument("DeepSeek41: token id outside the vocabulary");
        t.file_ptr->read_at(dst + size_t(i) * row_bytes, row_bytes, base + uint64_t(toks[i]) * row_bytes);
    }
}

// W22U-SINGLES-BEGIN (test_dsv41_w22u_graph_plan_cpu.py compiles this region verbatim)
// Single-hit experts each leave one output row for an in-place scale pass. A rank can own up to 384 experts, so
// there can be more singles than one kExpertBatch row list: the list is flushed whenever it is full. When nothing
// was flushed early and every hit was a single, the caller scales the whole contiguous output (the EP6 pattern).
template <class Rows>
struct SingleRowBatch {
    Rows rows{};
    int n = 0;
    bool flushed = false;

    template <class Flush>
    void add(int j, Flush&& flush) {
        if (n == kExpertBatch) {
            flush(static_cast<const Rows&>(rows), n);
            n = 0;
            flushed = true;
        }
        rows.index[n++] = uint16_t(j);
    }
    template <class Flush, class FlushAll>
    void finish(int n_hits, Flush&& flush, FlushAll&& flush_all) {
        if (!flushed && n == n_hits) flush_all();
        else if (n) flush(static_cast<const Rows&>(rows), n);
        n = 0;
    }
};
// W22U-SINGLES-END

// Wave-22U offload: compact hit row i returns to its slot row rows[i] (the inverse of the gather above, a bit copy).
struct Dsv41ScatterHitRowsKernel : HitKernelProperties {
    const float* src;
    float* out;
    BatchRows rows;

    void operator()(sycl::nd_item<1> it) const {
        const int i = int(it.get_global_linear_id());
        out[rows[i / kEmbd] * kEmbd + i % kEmbd] = src[i];
    }
};

#if defined(B70_DSV41_HAS_EXPERT_TIER)
// W22U-TIER-BEGIN (test_dsv41_w22u_graph_plan_cpu.py compiles this region verbatim)
// Wave-22U 3-tier routed-expert budget for n ranks. A rank whose experts do not fit next to its non-expert bytes
// (or that the B70_DSV41_TIER0_MAX_MIB test cap limits) offloads: Tier 0 (VRAM) keeps what is left after its
// non-expert bytes and its staging bank. Tier 1 (host RAM) is planned once for the whole process and split in
// proportion to what each rank could not keep in VRAM; the remainder streams from the GGUF shards (Tier 2).
inline constexpr size_t kDsv41Tier2Workers = 4;

struct Dsv41OffloadBudget {
    bool active = false, host_auto = false;
    std::array<bool, dsv41_ep::kMaxEpRanks> offloads{};
    std::array<uint64_t, dsv41_ep::kMaxEpRanks> vram_expert{}, needed{}, host{};
    uint64_t host_total = 0, bounce_reserve = 0, host_cap = 0;
};

// Wave-23K: the host-wide Tier-1 RAM ceiling before any bounce reserve. config: --moe-host-gb text, or nullptr /
// "auto" for the MemAvailable-based auto budget (B70_MOE_HOST_GB is resolved by the caller). Explicit GiB: 0..4096.
inline uint64_t dsv41_host_ram_cap_bytes(const dsv41_tier::MemInfoSnapshot& mem, const char* config) {
    if (!config || std::string_view(config) == "auto") return dsv41_tier::plan_tier1_host_bytes(UINT64_MAX, mem, "auto");
    const std::string_view sv(config);
    char* end = nullptr;
    const double gib = std::strtod(config, &end);
    const bool ok_chars = !sv.empty() && config[0] != '-' &&
                          sv.find_first_not_of("0123456789.eE+-") == std::string_view::npos &&
                          end == config + sv.size();
    if (!ok_chars || !std::isfinite(gib) || gib < 0.0 || gib > 4096.0)
        throw std::invalid_argument("DeepSeek41: --moe-host-gb expects 'auto' or 0..4096 GiB");
    return static_cast<uint64_t>(std::floor(gib * double(dsv41_tier::kGiB)));
}

// free_vram / non_expert / full_expert / stage: per-rank bytes (non_expert includes the reserve). tier0_cap: 0 or
// the per-rank Tier-0 cap. host_gb: --moe-host-gb text (nullptr: B70_MOE_HOST_GB, else auto). In auto mode the
// pools' bounce buffers (4 per rank, worker_bounce_bytes or at least max_single_expert each) come out of the Tier-1 budget
// unless exact_needed is given and auto host RAM already covers 100% of total demand (0 Tier-2 bounce allocated).
// Wave-23J (#530): with exact_needed only the ranks whose needed > 0 reserve bounce buffers; without it, all n do.
// Wave-23H (#525): vram_expert stays the budget the pool receives; needed is what Tier 0 really leaves over after
// the pool takes its probation slots out of that budget. exact_needed (per rank, optional): the bytes a dry
// plan_tiers run left outside Tier 0 (includes packing slack); probation_bytes (optional): the probation slot bytes
// the pool will reserve. Without either, needed = full - vram_expert (pre-#525 behaviour).
inline Dsv41OffloadBudget plan_dsv41_offload(int n, const uint64_t* free_vram, const uint64_t* non_expert,
                                             const uint64_t* full_expert, const uint64_t* stage,
                                             uint64_t max_single_expert, uint64_t tier0_cap,
                                             const dsv41_tier::MemInfoSnapshot& mem, const char* host_gb,
                                             const uint64_t* probation_bytes = nullptr,
                                             const uint64_t* exact_needed = nullptr,
                                             uint64_t worker_bounce_bytes = 0) {
    if (n < 1 || n > dsv41_ep::kMaxEpRanks) throw std::invalid_argument("DeepSeek41 offload: n_ranks outside [1, 8]");
    Dsv41OffloadBudget p;
    for (int r = 0; r < n; ++r) {
        const bool fits = free_vram[r] >= non_expert[r] && free_vram[r] - non_expert[r] >= full_expert[r];
        p.offloads[size_t(r)] = !fits || (tier0_cap && tier0_cap < full_expert[r]);
        p.active = p.active || p.offloads[size_t(r)];
    }
    uint64_t total = 0;
    for (int r = 0; r < n; ++r) {
        if (!p.offloads[size_t(r)]) {
            p.vram_expert[size_t(r)] = full_expert[r];
            continue;
        }
        if (non_expert[r] > UINT64_MAX - stage[r] || non_expert[r] + stage[r] > UINT64_MAX - max_single_expert)
            throw std::overflow_error("DeepSeek41 offload: rank budget floor overflow");
        const uint64_t floor = non_expert[r] + stage[r] + max_single_expert;
        if (free_vram[r] < floor)
            throw std::runtime_error("DeepSeek41 offload: rank " + std::to_string(r) + " has " +
                                     std::to_string(free_vram[r] >> 20) + " MiB free, needs " +
                                     std::to_string(floor >> 20) +
                                     " MiB for its non-expert weights, staging bank and one expert");
        uint64_t budget = free_vram[r] - non_expert[r] - stage[r];
        if (tier0_cap) budget = std::min(budget, tier0_cap);
        p.vram_expert[size_t(r)] = std::min(budget, full_expert[r]);
        uint64_t need = 0;
        if (exact_needed) {
            need = std::min(full_expert[r], exact_needed[r]);
        } else if (probation_bytes) {
            const uint64_t pb = std::min(probation_bytes[r], p.vram_expert[size_t(r)]);
            const uint64_t perm = p.vram_expert[size_t(r)] - pb;
            need = full_expert[r] > perm ? full_expert[r] - perm : 0;
        } else {
            need = full_expert[r] - p.vram_expert[size_t(r)];
        }
        p.needed[size_t(r)] = need;
        if (need > UINT64_MAX - total) throw std::overflow_error("DeepSeek41 offload: total demand overflow");
        total += need;
    }
    if (!total) return p;
    const char* config = host_gb ? host_gb : std::getenv("B70_MOE_HOST_GB");
    p.host_auto = !config || std::string_view(config) == "auto";
    p.host_cap = dsv41_host_ram_cap_bytes(mem, config);
    uint64_t host = 0;
    if (p.host_auto) {
        const uint64_t raw_cap = p.host_cap;
        if (exact_needed && raw_cap >= total) {
            p.bounce_reserve = 0;
            host = total;
        } else {
            // Wave-23J (#530): a pool allocates its 4 worker bounce buffers only when its rank streams from Tier 2,
            // which needs Tier-0 leftovers. With exact_needed, only ranks left with demand reserve bounce (a fully
            // resident rank builds no pool); without it, every rank reserves (pre-#530 behaviour).
            int demand_ranks = 0;
            if (exact_needed)
                for (int r = 0; r < n; ++r) demand_ranks += p.needed[size_t(r)] > 0 ? 1 : 0;
            const uint64_t reserve_ranks = exact_needed ? uint64_t(demand_ranks) : uint64_t(n);
            const uint64_t per_worker = std::max(max_single_expert, worker_bounce_bytes);
            const unsigned __int128 br128 = static_cast<unsigned __int128>(reserve_ranks * kDsv41Tier2Workers) * per_worker;
            if (br128 > UINT64_MAX) throw std::overflow_error("DeepSeek41 offload: bounce reserve overflow");
            host = std::min(total, raw_cap);
            p.bounce_reserve = uint64_t(br128);
            host = host > p.bounce_reserve ? host - p.bounce_reserve : 0;
        }
    } else {
        host = std::min(total, p.host_cap);
    }
    p.host_total = host;
    // Largest remainder in proportion to each rank's offload; ties go to the lower rank.
    std::array<unsigned __int128, dsv41_ep::kMaxEpRanks> rem{};
    uint64_t given = 0;
    for (int r = 0; r < n; ++r) {
        const unsigned __int128 q = static_cast<unsigned __int128>(host) * p.needed[size_t(r)];
        p.host[size_t(r)] = uint64_t(q / total);
        rem[size_t(r)] = q % total;
        given += p.host[size_t(r)];
    }
    while (given < host) {
        int best = -1;
        for (int r = 0; r < n; ++r)
            if (p.host[size_t(r)] < p.needed[size_t(r)] && (best < 0 || rem[size_t(r)] > rem[size_t(best)])) best = r;
        if (best < 0) break;
        ++p.host[size_t(best)];
        rem[size_t(best)] = 0;
        ++given;
    }
    return p;
}
// Only preflight when even zero Tier-1 residency would not cover the conservative reserve.
inline bool warn_dsv41_auto_bounce_budget(const Dsv41OffloadBudget& budget, int ranks,
                                       const std::vector<dsv41_tier::ExpertDesc>* descs, const int* prob_per_layer,
                                       size_t layers, std::FILE* report = stderr) {
    if (!budget.host_auto || budget.bounce_reserve <= budget.host_cap) return false;
    unsigned __int128 worker_bytes = 0;
    for (int r = 0; r < ranks; ++r) {
        const size_t i = size_t(r);
        if (!budget.offloads[i] || !budget.needed[i]) continue;
        const auto plan = dsv41_tier::plan_tiers(descs[i], size_t(budget.vram_expert[i]), size_t(budget.host[i]),
                                                 layers * size_t(prob_per_layer[i]));
        worker_bytes += static_cast<unsigned __int128>(dsv41_tier::planned_tier2_worker_bytes(descs[i], plan)) *
                        kDsv41Tier2Workers;
    }
    if (worker_bytes <= budget.host_cap) return false;
    constexpr double MiB = double(1u << 20);
    std::fprintf(report, "[DeepSeek41] WARN: SSD expert read buffers need %.2f MiB but the automatic host RAM "
                         "allowance is %.2f MiB. Startup may need more RAM; no offload settings were changed.\n",
                         double(worker_bytes) / MiB, double(budget.host_cap) / MiB);
    return true;
}
// W22U-TIER-END

// W22V-OFFLOAD-BEGIN (test_dsv41_w22v_offload_velocity_cpu.py compiles this region verbatim)
// Wave-22V offload velocity: host policy of the 3-tier routed-expert offload, free of SYCL and graph state.

// .xeh identity: the GGUF file name without its directory, shard suffix (-00001-of-00006) and extension (.gguf_file,
// .gguf), so every shard of one release maps to the same profile.
inline std::string dsv41_xeh_canonical_stem(std::string_view path) {
    const size_t slash = path.find_last_of('/');
    std::string_view s = slash == std::string_view::npos ? path : path.substr(slash + 1);
    for (const std::string_view ext : {std::string_view(".gguf_file"), std::string_view(".gguf")})
        if (s.size() > ext.size() && s.substr(s.size() - ext.size()) == ext) {
            s.remove_suffix(ext.size());
            break;
        }
    const auto digits = [](std::string_view d) {
        return !d.empty() && d.find_first_not_of("0123456789") == std::string_view::npos;
    };
    const size_t of = s.rfind("-of-");
    if (of != std::string_view::npos && of > 0 && digits(s.substr(of + 4))) {
        const size_t dash = s.rfind('-', of - 1);
        if (dash != std::string_view::npos && dash > 0 && digits(s.substr(dash + 1, of - dash - 1)))
            s = s.substr(0, dash);
    }
    return std::string(s);
}

struct Dsv41XehTensorSig {
    uint32_t type = 0;
    uint64_t nbytes = 0;
};

// FNV-1a (64-bit) over the architecture, the routed-bank geometry, every block's gate / up / down {type, bytes}
// and the canonical stem. Little-endian fixed-width fields; strings carry their length.
inline uint64_t dsv41_xeh_model_hash(std::string_view arch, int layers, int experts, int embd, int ff,
                                     const std::array<Dsv41XehTensorSig, 3>* routed, size_t n_routed,
                                     std::string_view stem) {
    uint64_t h = 14695981039346656037ULL;
    const auto byte = [&](uint8_t b) { h = (h ^ b) * 1099511628211ULL; };
    const auto u64 = [&](uint64_t v) {
        for (int i = 0; i < 8; ++i) byte(uint8_t(v >> (8 * i)));
    };
    const auto str = [&](std::string_view v) {
        u64(v.size());
        for (const char c : v) byte(uint8_t(c));
    };
    str(arch);
    for (const int v : {layers, experts, embd, ff}) u64(uint64_t(uint32_t(v)));
    u64(n_routed);
    for (size_t i = 0; i < n_routed; ++i)
        for (const auto& t : routed[i]) {
            u64(t.type);
            u64(t.nbytes);
        }
    str(stem);
    return h;
}

inline std::string dsv41_xeh_hex(uint64_t v) {
    char buf[17];
    std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(v));
    return buf;
}

// Where the .xeh profile is read and written. xeh_path: B70_DSV41_XEH_PATH (b70 --xeh): "off", "auto" or a file;
// unset means auto. auto_enabled: B70_DSV41_AUTO_XEH (default 1) turns auto off. The legacy B70_DSV41_XEH_LOAD
// (must exist and load cleanly) and B70_DSV41_XEH_SAVE take precedence over the path they replace, even with "off".
// Auto lives at $XDG_CACHE_HOME/arcane (absolute) or $HOME/.cache/arcane as dsv41-<model hash>.xeh, and any
// problem with it only warns. An explicit file is loaded when it exists (a bad or foreign file is an error).
struct Dsv41XehPlan {
    std::string load_path, save_path;
    bool load_required = false;   // a missing file is an error
    bool load_lenient = false;    // a missing, corrupt or foreign file only warns
    bool save_lenient = false;    // the auto profile: a failed save is a warning, not an error
    bool auto_mode = false;
};

inline Dsv41XehPlan resolve_dsv41_xeh(const char* xeh_path, bool auto_enabled, const char* legacy_load,
                                      const char* legacy_save, const char* xdg_cache_home, const char* home,
                                      uint64_t model_hash) {
    Dsv41XehPlan p;
    const std::string_view mode = xeh_path ? std::string_view(xeh_path) : std::string_view("auto");
    std::string path;
    bool lenient = false;
    if (mode == "auto" || mode.empty()) {
        std::string dir;
        if (xdg_cache_home && xdg_cache_home[0] == '/') dir = xdg_cache_home;
        else if (home && home[0] == '/') dir = std::string(home) + "/.cache";
        if (auto_enabled && !dir.empty()) {
            while (dir.size() > 1 && dir.back() == '/') dir.pop_back();
            path = dir + "/arcane/dsv41-" + dsv41_xeh_hex(model_hash) + ".xeh";
            lenient = p.auto_mode = true;
        }
    } else if (mode != "off") {
        path = std::string(mode);
    }
    if (legacy_load && *legacy_load) {
        p.load_path = legacy_load;
        p.load_required = true;
    } else if (!path.empty()) {
        p.load_path = path;
        p.load_lenient = lenient;
    }
    if (legacy_save && *legacy_save) {
        p.save_path = legacy_save;
    } else {
        p.save_path = path;
        p.save_lenient = lenient;
    }
    return p;
}

// The next launch's profile: the previous profile halved plus this run's hits (saturating), so old traffic fades.
// A loaded profile of other dimensions is ignored.
inline dsv41_tier::XehProfile dsv41_xeh_blend(const dsv41_tier::XehProfile* loaded,
                                              const dsv41_tier::XehProfile& observed) {
    dsv41_tier::XehProfile out(observed.n_layers, observed.n_experts, observed.model_id_hash);
    const bool same = loaded && loaded->n_layers == observed.n_layers && loaded->n_experts == observed.n_experts &&
                      loaded->scores.size() == observed.scores.size();
    for (size_t i = 0; i < out.scores.size(); ++i) {
        const uint32_t old = same ? loaded->scores[i] / 2 : 0u;
        const uint32_t now = observed.scores[i];
        out.scores[i] = now > UINT32_MAX - old ? UINT32_MAX : old + now;
    }
    return out;
}

// Tier-0 order key (plan_tiers keeps the hottest): the .xeh score in the high bits, then n_local - le, so equal
// scores (every expert of a cold run) give local expert 0 of all 40 blocks, then expert 1 of all blocks, and so on:
// Tier 0 is striped across every block instead of filling blocks 0, 1, ... and starving the last ones.
inline uint32_t dsv41_offload_hotness(uint32_t raw_score, int n_local, int le) {
    const uint32_t tie = uint32_t(std::clamp(n_local - le, 1, 511));
    return uint32_t((std::min<uint64_t>(raw_score, (uint64_t{UINT32_MAX} >> 9) - 1) << 9) | tie);
}

inline uint32_t dsv41_xeh_raw_score(const dsv41_tier::XehProfile* xeh, int il, uint32_t ge) {
    return (xeh && il >= 0 && uint32_t(il) < xeh->n_layers && ge < xeh->n_experts) ? xeh->score(uint32_t(il), ge)
                                                                                   : 0u;
}

// Probation slots per block (B70_DSV41_PROBATION_PER_LAYER: -1 auto, else 0..64; 64 = the width of used_prob_mask and
// of run_offloaded_experts' promoted[]). An explicit count is lowered until the slots fit the budget at all
// (plan_tiers rejects more). Auto depends on whether a .xeh profile ordered Tier 0 (has_xeh):
//   warm (.xeh loaded): 1 slot per block if those slots take at most 1/12 of the rank's Tier-0 budget, else 0. The
//     profile already put the hot experts in permanent Tier 0, so the VRAM goes back there; one LRU slot per block
//     still absorbs bursts.
//   cold (no profile): Wave-23K: the largest n <= 64 whose slots take at most kDsv41ColdProbationNum /
//     kDsv41ColdProbationDen of the budget (Wave-23J: n <= 16 within half). The cold striped Tier-0 order knows
//     nothing about the traffic; every live sweep 3 -> 16 kept climbing, so the LRU slots take most of the VRAM.
//     plan_offload lowers this where host RAM would otherwise stop covering the offload (#525). Wave-23L can
//     increase the reservation for cold NVMe runs with less than half the experts fitting on a rank. After
//     permanent placement, cold streamed ranks can use remaining bytes at each layer's actual slot size.
// fits(n, cap) is layers * n * max_single <= cap, evaluated without overflow.
inline constexpr int kDsv41MaxProbationPerLayer = 64;
inline constexpr uint64_t kDsv41ColdProbationNum = 3, kDsv41ColdProbationDen = 4;
inline int dsv41_probation_per_layer(int requested, int layers, uint64_t max_single, uint64_t vram_budget,
                                     bool has_xeh = false) {
    if (layers <= 0 || !max_single) return 0;
    const auto fits = [&](int n, uint64_t cap) {
        return n <= 0 || max_single <= cap / (uint64_t(layers) * uint64_t(n));
    };
    if (requested >= 0) {
        int n = std::min(requested, kDsv41MaxProbationPerLayer);
        while (n > 0 && !fits(n, vram_budget)) --n;
        return n;
    }
    if (has_xeh) return fits(1, vram_budget / 12) ? 1 : 0;
    const uint64_t cold_cap = vram_budget / kDsv41ColdProbationDen * kDsv41ColdProbationNum;
    const uint64_t slots = cold_cap / max_single / uint64_t(layers);
    return int(std::min<uint64_t>(uint64_t(kDsv41MaxProbationPerLayer), slots));
}

// Wave-23K (#525): cold auto probation takes VRAM from permanent Tier 0, so it adds up to layers * max_single host
// bytes per slot. Where host RAM covers the whole offload without probation (host_cap >= sum of base_needed), the
// slots are water-filled round-robin over the offloading ranks within the spare RAM, so probation never makes a
// fully RAM-backed host stream from NVMe. Where Tier 2 is needed anyway, want is kept (the LRU slots then cut NVMe
// traffic). out[r] = want[r] for ranks that do not offload. plan_offload re-checks the exact (packing-slack) demand.
inline void cap_dsv41_cold_probation_for_host_ram(int n, const bool* offloads, int layers, uint64_t max_single,
                                                  const uint64_t* base_needed, const int* want, uint64_t host_cap,
                                                  int* out) {
    unsigned __int128 base_total = 0;
    for (int r = 0; r < n; ++r) {
        out[r] = want[r];
        if (offloads[r]) base_total += base_needed[r];
    }
    if (layers <= 0 || !max_single || static_cast<unsigned __int128>(host_cap) < base_total) return;
    const unsigned __int128 slot_bytes = static_cast<unsigned __int128>(layers) * max_single;
    unsigned __int128 budget = (static_cast<unsigned __int128>(host_cap) - base_total) / slot_bytes;
    for (int r = 0; r < n; ++r)
        if (offloads[r]) out[r] = 0;
    for (bool grew = true; grew && budget > 0;) {
        grew = false;
        for (int r = 0; r < n && budget > 0; ++r) {
            if (!offloads[r] || out[r] >= want[r]) continue;
            ++out[r];
            --budget;
            grew = true;
        }
    }
}

// If even the no-probation offload needs NVMe and less than half the experts fit, an arbitrary fixed stripe
// takes scarce space away from experts that are actually used. Let the cold cache occupy the entire budget
// up to the 64-slot limit. Leave warm placement and RAM-backed plans on their original policy.
inline int dsv41_cold_probation_target(int planned, int layers, uint64_t max_single, uint64_t budget,
                                        uint64_t total, bool cold_nvme) {
    if (!cold_nvme || budget >= total || budget >= total - budget) return planned;
    return dsv41_probation_per_layer(kDsv41MaxProbationPerLayer, layers, max_single, budget);
}

// plan_tiers reserves every probation slot at the largest expert size. The actual bank for a layer uses its
// own expert size, identical for all local IDs in that layer. One extra slot in each bank therefore costs
// exactly total_expert_bytes / n_local. Spend only the unused reservation after the permanent tiers are fixed.
// The host demand (including #525) and NVMe backing do not change. Each bank is also capped to its misses below.
inline int dsv41_fill_probation_slack(int planned, int n_local, uint64_t total_expert_bytes,
                                      uint64_t tier0_bytes, uint64_t vram_budget) {
    if (planned <= 0 || planned >= kDsv41MaxProbationPerLayer || n_local <= planned ||
        tier0_bytes >= vram_budget || !total_expert_bytes || total_expert_bytes % uint64_t(n_local))
        return planned;
    const uint64_t per_slot = total_expert_bytes / uint64_t(n_local);
    const uint64_t fit = (vram_budget - tier0_bytes) / per_slot;
    return std::max(planned, int(std::min<uint64_t>(fit, std::min(n_local, kDsv41MaxProbationPerLayer))));
}

// Wave-23K: VRAM-resident share of the routed-expert bytes over the offloading ranks: permanent Tier 0 plus the
// probation slot bytes (each block's slot count x that block's gate + up + down expert bytes), clamped per rank to
// its total. The DSpark offload bands key on this, so a cold run whose VRAM is mostly LRU slots is not mistaken for
// a tight split.
inline float dsv41_offload_vram_fraction(int n, const uint64_t* tier0, const uint64_t* probation_bytes,
                                         const uint64_t* total) {
    unsigned __int128 res = 0, all = 0;
    for (int r = 0; r < n; ++r) {
        if (!total[r]) continue;
        const unsigned __int128 v = static_cast<unsigned __int128>(tier0[r]) + probation_bytes[r];
        res += v < total[r] ? v : static_cast<unsigned __int128>(total[r]);
        all += total[r];
    }
    return all ? float(double(res) / double(all)) : 1.0f;
}

// Wave-23K: the share the DSpark bands see. A cold run (no .xeh) whose VRAM is mostly LRU probation slots
// (probation bytes > permanent Tier-0 bytes) adapts to the traffic, so its hit rate beats a static split of the same
// share: inside the heavy-mid band [0.50, 0.65) it takes the moderate floor 0.65. Measured on 4x UD-IQ2_XXS cold
// (share 0.639, 42-44 slots): moderate 29.96 / 32.52 tok/s vs heavy-mid 28.62 / 30.26 (Lossless / Balanced), while
// warm 6x UD-Q3_K_XL (.xeh, share 0.641, 1 slot) keeps heavy-mid, where Wave-23I measured it best.
inline float dsv41_band_share(float share, bool cold, uint64_t probation_bytes, uint64_t tier0_bytes) {
    return (cold && probation_bytes > tier0_bytes && share >= 0.50f && share < 0.65f) ? 0.65f : share;
}

// Double-buffered staging: two banks when they fit next to the non-expert bytes, the compact-output buffer and one
// Tier-0 expert; otherwise the single Wave-22U bank. max_banks: B70_DSV41_OFFLOAD_STAGE_BANKS (1 or 2).
inline int dsv41_offload_stage_banks(uint64_t free_vram, uint64_t non_expert, uint64_t bank_bytes,
                                     uint64_t sub_out_bytes, uint64_t max_single, int max_banks = 2) {
    if (max_banks < 2) return 1;
    const uint64_t need = non_expert + 2 * bank_bytes + sub_out_bytes + max_single;
    return free_vram >= need ? 2 : 1;
}

// Prefill borrow bank: gate rows from the start of a free [max_chunk, 32768] FP32 attention buffer (q), up rows from
// the next 256-byte boundary, down rows in a second one (attn). 0 unless at least 4 experts fit.
inline int dsv41_borrow_slots(size_t q_bytes, size_t attn_bytes, size_t gb, size_t ub, size_t db, int max_slots) {
    if (!gb || !ub || !db) return 0;
    for (int c = max_slots; c >= 4; --c) {
        const size_t up_off = (size_t(c) * gb + 255u) & ~size_t(255u);
        if (up_off + size_t(c) * ub <= q_bytes && size_t(c) * db <= attn_bytes) return c;
    }
    return 0;
}

// Decay every 256 calls of a block (per rank), so the probation cache follows the recent traffic.
inline void step_dsv41_lfu(dsv41_tier::DecayedLfuTracker& lfu, uint32_t& steps) {
    if (((++steps) & 255u) == 0u) lfu.decay_half();
}

struct Dsv41OffloadSplit {
    std::vector<dsv41_ep::EpRankHit> t0;   // resident hits, local_expert = slot in the block's bank
    std::vector<uint16_t> t0_rows;         // their hit rows
    std::vector<int> misses;               // hit rows to stage, stable-sorted by rank-local expert
    uint64_t used_prob_mask = 0;           // probation slots the resident hits read (never evicted this call)
    int prob_hits = 0;
};

// tier0_slot: the block's [n_local] map to the compact Tier-0 bank (-1: not resident); probation slot s is bank slot
// n_tier0 + s. lfu (nullable) observes each distinct expert's hit count once per call.
inline void split_dsv41_offload_hits(const dsv41_ep::EpRankHit* hits, int n_hits, int n_local,
                                     const int16_t* tier0_slot, int n_tier0, dsv41_tier::DecayedLfuTracker* lfu,
                                     Dsv41OffloadSplit& out) {
    out.t0.clear();
    out.t0_rows.clear();
    out.misses.clear();
    out.used_prob_mask = 0;
    out.prob_hits = 0;
    if (n_local < 1 || n_local > 512 || n_hits < 0 || n_hits > 65535)
        throw std::invalid_argument("DeepSeek41 offload: bad hit split shape");
    std::array<uint32_t, 512> count{};
    for (int j = 0; j < n_hits; ++j) {
        const int le = hits[j].local_expert;
        if (le < 0 || le >= n_local) throw std::runtime_error("DeepSeek41: invalid routed hit in the offload split");
        ++count[size_t(le)];
    }
    if (lfu)
        for (int j = 0; j < n_hits; ++j) {
            uint32_t& c = count[size_t(hits[j].local_expert)];
            if (!c) continue;
            lfu->observe_hits(0, uint32_t(hits[j].local_expert), c);
            c = 0;
        }
    out.t0.reserve(size_t(n_hits));
    out.t0_rows.reserve(size_t(n_hits));
    for (int j = 0; j < n_hits; ++j) {
        const int le = hits[j].local_expert;
        int slot = tier0_slot[le];
        if (slot < 0 && lfu) {
            const size_t ps = lfu->slot_for(0, uint32_t(le));
            if (ps != dsv41_tier::DecayedLfuTracker::no_slot && ps < 64) {
                slot = n_tier0 + int(ps);
                out.used_prob_mask |= uint64_t{1} << ps;
                ++out.prob_hits;
            }
        }
        if (slot < 0) {
            out.misses.push_back(j);
            continue;
        }
        auto h = hits[j];
        h.local_expert = slot;
        out.t0.push_back(h);
        out.t0_rows.push_back(uint16_t(j));
    }
    std::stable_sort(out.misses.begin(), out.misses.end(),
                     [&](int a, int c) { return hits[a].local_expert < hits[c].local_expert; });
}

// The next staging batch from misses[i..): up to cap distinct experts. batch: their rank-local ids; bh: the hits
// re-indexed to batch slots; brows: the hit rows. Returns the next i.
inline size_t next_dsv41_offload_batch(const dsv41_ep::EpRankHit* hits, const std::vector<int>& misses, size_t i,
                                       int cap, std::vector<int>& batch, std::vector<dsv41_ep::EpRankHit>& bh,
                                       std::vector<uint16_t>& brows) {
    if (cap < 1) throw std::invalid_argument("DeepSeek41 offload: empty staging bank");
    batch.clear();
    bh.clear();
    brows.clear();
    while (i < misses.size()) {
        const int le = hits[misses[i]].local_expert;
        if (batch.empty() || batch.back() != le) {
            if (int(batch.size()) == cap) break;
            batch.push_back(le);
        }
        auto h = hits[misses[i]];
        h.local_expert = int(batch.size()) - 1;
        bh.push_back(h);
        brows.push_back(uint16_t(misses[i]));
        ++i;
    }
    return i;
}

// Promote a just-staged expert into the LRU probation slot when its decayed hit count reached the threshold
// (B70_MOE_DEC_PROMOTE, default 1 since Wave-23J: the first staged hit promotes). A slot in used_mask (read by this
// call's resident hits, or filled earlier in this call) is never evicted. Returns the assigned slot or no_slot; the
// caller copies the expert and adds the slot to used_mask (and invalidates it if the copy fails).
inline size_t pick_dsv41_promotion(dsv41_tier::DecayedLfuTracker& lfu, uint32_t le, dsv41_tier::TierKind tier,
                                   uint64_t used_mask) {
    constexpr size_t none = dsv41_tier::DecayedLfuTracker::no_slot;
    if (!lfu.should_promote(0, le, tier)) return none;
    const size_t victim = lfu.victim_slot();
    if (victim == none || victim >= 64 || ((used_mask >> victim) & 1u)) return none;
    const size_t slot = lfu.assign_slot(0, le);
    if (slot != victim) {
        if (slot != none) lfu.invalidate(slot);
        return none;
    }
    return slot;
}
// W22V-OFFLOAD-END
#endif

} // namespace dsv41_graph_detail
} // namespace b70

// The DSpark drafter reuses the helpers above; it is part of this header.
#define B70_DSV41_DSPARK_FROM_GRAPH 1
#include "deepseek41_dspark.hpp"
#undef B70_DSV41_DSPARK_FROM_GRAPH

namespace b70 {
// A DSpark chain (draft_block, or a DDTree spine) always fits a linear verify; only siblings widen a tree past it.
static_assert(DeepSeek41DsparkDrafter::kBlockMax < dsv41_graph_detail::kLinearVerifyMax &&
              DeepSeek41DsparkDrafter::kBlockMax + dsv41_dspark::kTreeBranchDepths < dsv41_graph_detail::kVerifyMax);
} // namespace b70

namespace b70 {

class DeepSeek41Graph final : public ModelGraph {
    using Clock = std::chrono::steady_clock;

    struct ExpertBank {
        // 64 local experts each on EP6 (Wave-22U: target_experts(r), or the Tier-0 subset when offloading);
        // gate / up / down types are independent per block
        DevWeight gate, up, down;
        // Wave-25R: every MXFP4 tensor of this bank holds the striped layout (repack_mxfp4_striped_inplace), else raw
        // GGML rows. Set by sync_moe_xmx_layout for resident banks (Tier-0 and probation slots); staged banks stay raw.
        bool mxfp4_striped = false;
    };
    struct Block {
        int il = 0, owner = 0, ratio = 0, kv_src = -1, topk_src = -1, engram = -1;
        bool kv_source = false, topk_source = false, cand_source = false;
        float clamp_exp = 10.0f, clamp_shexp = 10.0f;
        float *attn_norm = nullptr, *attn_sinks = nullptr, *q_a_norm = nullptr, *kv_norm = nullptr;
        float* ffn_norm = nullptr;
        DevWeight wq_a, wq_b, wkv, wo_a, wo_b, sh_gate, sh_up, sh_down, engram_kv;
        float *hc_attn_fn = nullptr, *hc_attn_base = nullptr, *hc_attn_scale = nullptr;
        float *hc_ffn_fn = nullptr, *hc_ffn_base = nullptr, *hc_ffn_scale = nullptr;
        float *router = nullptr, *exp_probs_b = nullptr;
        float *comp_kv = nullptr, *comp_gate = nullptr, *comp_norm = nullptr;  // KV sources
        float *idx_attn_k = nullptr, *idx_k_norm = nullptr;                    // KV sources
        float *idx_q_b = nullptr, *idx_proj = nullptr;                         // top-k sources
        float* engram_gate = nullptr;                                          // Engram blocks
        // Wave-28I: BF16 VNNI copies in f32_shadow_ (Balanced only); null = use the FP32 weights above.
        const uint8_t *router_bf16 = nullptr, *idx_q_b_bf16 = nullptr, *idx_proj_bf16 = nullptr;
    };
    // Per-card runtime buffers, [max_chunk, ...] unless noted.
    struct Rank {
        float *streams = nullptr, *pre_prev = nullptr;
        float *pre_a = nullptr, *post_a = nullptr, *comb_a = nullptr, *pre_f = nullptr, *post_f = nullptr, *comb_f = nullptr;
        float *cur = nullptr, *qa = nullptr, *qr = nullptr, *q = nullptr, *kv_raw = nullptr, *kv = nullptr;
        float *attn = nullptr, *grp_in = nullptr, *grp_out = nullptr, *cat = nullptr, *attn_out = nullptr;
        // Owner queue only. Routed experts may be using dpas_ws concurrently.
        sycl::half* q5k_hf = nullptr;
        float* q5k_sx = nullptr;
        float *state_kv = nullptr, *state_gate = nullptr;
        float *scratch_comp = nullptr, *scratch_ik = nullptr;
        int32_t* scratch_pos = nullptr;
        int32_t* tree_pos_dev = nullptr;
        float *iq = nullptr, *iw = nullptr, *sel_scores = nullptr;
        int32_t *cand = nullptr, *sel_idx = nullptr;   // cand [M, 2048]: source 20's blocks on ranks 3, 4, 5
        size_t sel_cap = 0;
        bool rope_cs_ready[2] = {};   // Wave-28W: this wide step's tables behind sel_scores, see rope_cs_table
        sycl::half* win_scratch = nullptr;
        dsv41_attn::MlaSplitKScratch mla_splitk_ws;
        float* router_logits = nullptr;
        uint32_t* router_done = nullptr;     // Wave-29E: 16 zeroed completion counters for try_router_topk
        std::byte* route_packet = nullptr;   // [M * 6 int32 ids | M * 6 float weights], no padding
        float *sh_g = nullptr, *sh_u = nullptr, *sh_a = nullptr, *sh_out = nullptr, *moe_out = nullptr;
        float *ex_g = nullptr, *ex_u = nullptr, *ex_a = nullptr;   // one routed-expert row [2304]
        float* ex_weights_dev = nullptr;
        float *ex_x_batch = nullptr, *ex_g_batch = nullptr, *ex_u_batch = nullptr;
        float *ex_a_batch = nullptr, *ex_o_batch = nullptr;
        size_t ex_a_batch_floats = 0;
        float *engram_in = nullptr, *engram_kv_out = nullptr;      // cards owning an Engram block
        int32_t* tokens = nullptr;                                 // embedding rank (4 on EP6)
        float* embd = nullptr;                                     // embedding rank (lookup) and rank 0 (received rows)
        float *head_in = nullptr, *logits = nullptr;               // head rank (5 on EP6), [head rows, ...]
        int32_t* argmax = nullptr;                                 // head rank
        size_t extra_vram = 0;   // Track A caches allocated outside DeviceContext::alloc_dev
        // Balanced XMX routed MoE: device workspace (counted by alloc_dev) and a small pageable host stage.
        dsv41_moe_dpas::Dsv41MoeDpasWorkspace dpas_ws;
        PageAlignedBuffer<uint8_t> dpas_host_stage;
        dsv41_moe_dpas::Dsv41PinnedMetaStage dpas_pinned_stage;   // Wave-29H; not ready: dpas_host_stage
        // Wave-22W MXFP4 routed experts (models with MXFP4 banks only): one device plan buffer for max_chunk * 6 hits,
        // its pageable stage and the reusable host sort. Only this rank's worker touches them.
        uint8_t* mxfp4_meta = nullptr;
        size_t mxfp4_meta_bytes = 0;
        PageAlignedBuffer<uint8_t> mxfp4_stage;
        dsv41_mxfp4_moe::Mxfp4MoeSortedPlan mxfp4_plan;
    };

    // ---- configuration --------------------------------------------------------------------------------------------
    ModelConfig cfg;
    int max_ctx = 0, max_chunk = dsv41_graph_detail::kDefaultChunk;
    static int checked_slot_count(int n) {
        if (n < 1 || n > dsv41_graph_detail::kMaxWideSlots || (n > 32 && !dsv41_graph_detail::wide64_enabled()) ||
            (n > 64 && !dsv41_graph_detail::wide128_enabled()))
            throw std::invalid_argument("DeepSeek41: --slots must be in 1..32 (B70_DSV41_WIDE64=0), "
                                        "1..64 (B70_DSV41_WIDE128=0) or 1..128");
        return n;
    }
    // Allocate the outer vectors once. The legacy single-sequence paths alias slot zero for their lifetime.
    int wide_slots_ = 1;
    bool wide_host_cache_on_ = env_flag("B70_DSV41_WIDE_HOST_CACHE", true);
    int active_slot_ = 0;
    std::vector<int> slot_pos_, slot_lcp_target_, slot_hc_width_;
    std::vector<uint8_t> slot_hc_short_;
    // #641: set while blocks behind the cone hold stale window rings, and the prompt end those skips rely on.
    std::vector<uint8_t> slot_cone_dirty_;
    std::vector<int> slot_cone_end_;
    std::vector<size_t> slot_lcp_saved_;
    std::vector<bool> slot_lcp_armed_;
    std::vector<std::vector<int32_t>> slot_token_history_;
    int& cur_pos = slot_pos_[0];

    static constexpr int kWide = dsv41_graph_detail::kMaxWideSlots;
    static_assert(kWide == dsv41_attn::kMaxWideSlots);
    bool wide_step_active_ = false;
    int wide_B_ = 0;
    std::array<int32_t, kWide> wide_row_slots_{}, wide_row_pos_{};
    std::array<size_t, kWide> wide_hist0_{};
    std::array<dsv41_attn::CommitRange, kWide> wide_commit20_{};
    std::array<int, kWide> wide_k_blk_{};
    std::array<std::array<int, kWide>, dsv41_graph_detail::kLayers> wide_k_sel_{};
    std::vector<int32_t> wide_engram_row_;
    bool explicit_max_chunk_ = false;
    int prefill_chunk_env_ = env_int("B70_DSV41_PREFILL_CHUNK", 0);
    bool vram_log_ = env_flag("B70_DSV41_VRAM_LOG", false);
    bool ready_ = false;
    bool row_invariant = true, trace = false, state_valid = true, packed_router_readback = true;
    bool balanced_mode_ = false, balanced_fused_hits = true;
    // Balanced XMX routed MoE: the env lever, the current routed-bank layout, and whether that layout is known
    // (false after a failed repack / unpack: chunks and reset() refuse).
    bool balanced_moe_dpas_ = true;
    // Wave-22W: some block keeps an MXFP4 routed bank (UD-Q3_K_XL); sizes ex_a_batch and the MXFP4 plan buffers.
    bool has_mxfp4_experts_ = false;
    bool moe_xmx_packed_ = false;
    const bool mxfp4_striped_ = dsv41_mxfp4_moe::mxfp4_striped_enabled(b70::kernel_plan::dsv41_plan());   // Wave-25R, Balanced resident banks
    bool moe_layout_valid_ = true;
    bool fast_lightning_topk_ = env_flag("B70_DSV41_FAST_LIGHTNING_TOPK", true);
    bool balanced_topk_dpas_ = env_flag("B70_DSV41_BALANCED_TOPK_DPAS", true);
    // Wave-28W: wide steps of 17..32 slots select in one launch per stage, not two 16-slot slices; equal bits.
    bool topk_wide32_ = env_flag("B70_DSV41_TOPK_WIDE32", true);
    bool rope_cs_reuse_ = env_flag("B70_DSV41_ROPE_CS_REUSE", true);   // Wave-28W: one RoPE table per step, not per block
    // Wave-28Y: the merge of a launch with at most 64 groups on 512 / 1024 lanes instead of 256; equal bits.
    bool topk_merge_wide_ = env_flag("B70_DSV41_TOPK_MERGE_WIDE", true);
    // Wave-28X: prefill batches of >= 96 rows score unrestricted top-k rows eight queries at a time; equal bits.
    bool topk_dpas_batch_ = env_flag("B70_DSV41_TOPK_DPAS_BATCH", true);
    // Wave-30E: the merge of a prefill tile selects its 512 rows and inserts its blocks instead of sorting 4096 keys, and
    // chunks of >= 96 rows score candidate lists (sources 24..36) eight queries at a time; equal bits.
    bool topk_fast_merge_ = env_flag("B70_DSV41_TOPK_FAST_MERGE", true);
    bool topk_restricted_fast_ = env_flag("B70_DSV41_TOPK_RESTRICTED_FAST", true);
    // Profiling only: the parts of select_lightning_topk that select_topk_s times (1 dedup, 2 score, 4 merge). See attention().
    const unsigned topk_stages_env_ = parse_topk_stages(std::getenv("B70_DSV41_TOPK_STAGES"));
    unsigned topk_stages_ = 7u;
    // Wave-30B (#637): prefill chunks of >= 288 rows select source 20's rows and candidates on ranks 3, 4 and 5; equal bits.
    bool dist_idx20_ = dsv41_ep::env_flag_on_default_true("B70_DSV41_DIST_IDX20");
    // Wave-28X: the q_a norm rounds qr to the INT8 rows of wq_b itself (17 <= M < 256, Q8_0_P and Q6_K blocks).
    bool qa_norm_i8_fuse_ = env_flag("B70_DSV41_QA_NORM_I8_FUSE", true);
    // Wave-29A: the HC step before a block rounds cur to the INT8 rows of its dual QKV (17 <= M <= 128); equal bits.
    bool hc_qkv_i8_fuse_ = env_flag("B70_DSV41_HC_QKV_I8_FUSE", true);
    // One-shot, from that step to the next attention(): rk.attn holds the INT8 rows of next_qkv_i8_m_ rows of rk.cur.
    bool next_qkv_i8_ready_ = false;
    int next_qkv_i8_m_ = 0, next_qkv_i8_il_ = -1;
    // Wave-29C: a block that must do its own attention mix and collapse does both in one pass over the streams, with those
    // INT8 rows (try_norm_mix). cur keeps its bits; pre / post / comb move by rounding, as in hc_fast_, which it needs.
    bool hc_entry_fast_ = dsv41_ep::env_flag_on_default_true("B70_DSV41_HC_ENTRY_FAST");
    // Wave-29A: wide steps commit the compressed rows of all slots in three launches (deepseek41_commit_fast.hpp); equal bits.
    bool commit_wide_fast_ = env_flag("B70_DSV41_COMMIT_WIDE_FAST", true);
    // Wave-29C: comp_kv and comp_gate in one launch that reads the FP32 weights once (try_commit_kv); not the same bits.
    bool commit_kv_dpas_fast_ = dsv41_ep::env_flag_on_default_true("B70_DSV41_COMMIT_KV_DPAS_FAST");
    // Wave-29B: a wide step sends the new source-20 rows of all slots to the mirror ranks in one exchange; equal bits.
    bool mirror_wide_fast_ = env_flag("B70_DSV41_MIRROR_WIDE_FAST", true);
    // Wave-29B: the 64-thread wide MLA stores the new ring row itself; equal bits, needs mla_wide_h64_.
    bool mla_fuse_ring_ = env_flag("B70_DSV41_MLA_FUSE_RING", true);
    // Wave-29E: single FP16 P (drop p_lo) in both H64 MLA kernels; Balanced/Speed only, HostCacheKey bit 20.
    bool mla_single_p_ = dsv41_ep::env_flag_on_default_true("B70_DSV41_MLA_SINGLE_P");
    // Wave-29G: single FP16 Q in the same kernels, only on top of mla_single_p_; Balanced/Speed only, HostCacheKey bit 21.
    bool mla_single_q_ = dsv41_ep::env_flag_on_default_true("B70_DSV41_MLA_SINGLE_Q");
    // Wave-29M: INT8 wq_b + RoPE hands FP16 queries to those kernels, and the prefill one skips block sums nobody reads; equal bits.
    bool mla_q_hf_ = dsv41_ep::env_flag_on_default_true("B70_DSV41_MLA_Q_HF");
    bool mla_local_mem_128k_ = false;
    // Wave-29B: other K splits of the 17..32-row Q8_0_P kernels. False while the header keeps none.
#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)
    bool q8p_wk_v2_ = dsv41_q8p_int8::kWkV2 && env_flag("B70_DSV41_Q8P_WK_V2", true);
#else
    bool q8p_wk_v2_ = false;
#endif
    bool fast_f32_matmul_ = env_flag("B70_DSV41_FAST_F32_MATMUL", true);
    bool f32_dpas_ = env_flag("B70_DSV41_F32_DPAS", true);
    bool f32_dpas_slm_ = env_flag("B70_DSV41_F32_DPAS_SLM", true);
    bool fast_hc_ = env_flag("B70_DSV41_FAST_HC", true);
    bool ep_fused_hc_combine_ = env_flag("B70_DSV41_EP_FUSED_HC_COMBINE", true);
    bool hc_fuse_post_collapse_ = env_flag("B70_DSV41_HC_FUSE_POST_COLLAPSE", true);
    bool fast_f32_gemm_ = env_flag("B70_DSV41_FAST_F32_GEMM", true);
    bool preupload_moe_meta_ = env_flag("B70_DSV41_PREUPLOAD_MOE_META", true);
    bool fast_wo_a_ = env_flag("B70_DSV41_FAST_WO_A", true);
    bool q8p_reuse_split_ = env_flag("B70_DSV41_Q8P_REUSE_SPLIT", true);
    bool lossless_dense_m32_ = env_flag("B70_DSV41_LOSSLESS_DENSE_M32", true);
    bool global_group_hits_ = env_flag("B70_DSV41_GLOBAL_GROUP_HITS", true);
    bool balanced_q8p_fp16_prefill_ = env_flag("B70_DSV41_BALANCED_Q8P_FP16_PREFILL", true);
    bool fast_q8p_prefill_ = env_flag("B70_DSV41_FAST_Q8P_PREFILL", true);
    bool fast_kquant_prefill_ = env_flag("B70_DSV41_FAST_KQUANT_PREFILL", true);
    bool fast_q5k_wg1_ = env_flag("B70_DSV41_FAST_Q5K_WG1", true);
    bool q5k_prefill_v2_ = env_flag("B70_DSV41_Q5K_PREFILL_V2", true);
    bool q5k_prefill_v3_ = env_flag("B70_DSV41_Q5K_PREFILL_V3", true);
    bool q5k_prefill_v4_ = env_flag("B70_DSV41_Q5K_PREFILL_V4", true);
    bool q5k_prefill_v5_ = env_flag("B70_DSV41_Q5K_PREFILL_V5", true);
    bool q5k_prefill_v6_ = env_flag("B70_DSV41_Q5K_PREFILL_V6", true);
    bool q5k_dual_sh_v6_ = env_flag("B70_DSV41_Q5K_DUAL_SH_V6", true);
    bool q5k_dual_qkv_v6_ = env_flag("B70_DSV41_Q5K_DUAL_QKV_V6", true);
    bool q5k_wqb_rope_v6_ = env_flag("B70_DSV41_Q5K_WQB_ROPE_V6", true);
    bool q6k_prefill_v6_ = env_flag("B70_DSV41_Q6K_PF_V6", true);
    bool q6k_dual_qkv_v6_ = env_flag("B70_DSV41_Q6K_DUAL_QKV_V6", true);
    bool q6k_wqb_rope_v6_ = env_flag("B70_DSV41_Q6K_WQB_ROPE_V6", true);
    std::atomic<bool> q6k_v6_scales_ok_{true};
    bool qkv_norm_rope_fuse_ = env_flag("B70_DSV41_QKV_NORM_ROPE_FUSE", true);
    bool lossless_strided_woa_ = env_flag("B70_DSV41_LOSSLESS_STRIDED_WOA", true);
    bool lossless_strided_woa_1l_ = env_flag("B70_DSV41_LOSSLESS_STRIDED_WOA_1L", true);
    bool lossless_bf16_woa_ = env_flag("B70_DSV41_LOSSLESS_BF16_WOA", true);
    bool bal_bf16_verify_dpas_ = env_flag("B70_DSV41_BAL_BF16_VERIFY_DPAS", true);
    bool lossless_dual_shexp_ = true;
    bool lossless_dual_qkv_ = env_flag("B70_DSV41_LOSSLESS_DUAL_QKV", true);
    bool lossless_q5k_mr_ = env_flag("B70_DSV41_LOSSLESS_Q5K_MR", true);
    bool lossless_q6k_mr_ = env_flag("B70_DSV41_LOSSLESS_Q6K_MR", true);
    bool lossless_q8_mr_ = env_flag("B70_DSV41_LOSSLESS_Q8_MR", true);
    bool lossless_q8_dual_qkv_ = env_flag("B70_DSV41_LOSSLESS_Q8_DUAL_QKV", true);
    bool lossless_hits_mr_ = env_flag("B70_DSV41_LOSSLESS_HITS_MR", true);
    bool lossless_hits_dec_opt_ = dsv41_lossless_hits_dec::env_enabled();
    // Wave-21Z pinned sycl::malloc_host ring + MaxCnt bucketed prefill (IQ2_S gate_up/down eligible).
    bool lossless_hits_mr_pf_ = env_flag("B70_DSV41_LOSSLESS_HITS_MR_PF", true);
    // Wave-22A: also run the pinned pair on blocks where only one pass (or neither) is prefill-eligible,
    // per the measured block table (dsv41_lossless_hits_mr::prefill_pair_eligible). 0 = Wave-21Z rule.
    bool lossless_hits_mr_pf_hybrid_ = env_flag("B70_DSV41_LOSSLESS_HITS_MR_PF_HYBRID", true);
    bool wide_attn_batch_ = env_flag("B70_DSV41_WIDE_ATTN_BATCH", true);
    bool unsloth_bal_m16_ = env_flag("B70_DSV41_UNSLOTH_BAL_M16", true);
    // Wave-25H: Balanced wide M = 17..32 runs [0,16) and [16,M) through the M16 / M8 kernels.
    bool bal_m16_chunk_ = env_flag("B70_DSV41_BAL_M16_CHUNK", true);
    // Wave-25J: Balanced/Speed wide M = 17..32 runs wo_a as one fast_q8p FP16-XMX launch (Card-4 ABBA, W25I:
    // 132 -> 92 us at M = 32) ahead of the 2xM16 wo_b. Never in Lossless (balanced_mode_ gates use_bal_m16).
    // Wave-25N: the same flag runs wo_b, dual QKV, the shared expert and XMX-Q6_K wq_b as single-pass M32 launches.
    bool bal_m32_fast_q8p_ = env_flag("B70_DSV41_BAL_M32_FAST_Q8P", true);
    bool m32_v2_ = env_flag("B70_DSV41_M32_V2", true);
    bool unsloth_bal_decode_ = env_flag("B70_DSV41_UNSLOTH_BAL_DECODE", true);
    bool unsloth_bal_dec_v2_ = env_flag("B70_DSV41_UNSLOTH_BAL_DEC_V2", true);
    bool q8p_wqb_rope_dec_ = env_flag("B70_DSV41_Q8P_WQB_ROPE_DEC", false);
    bool q8p_pf_fast_ = env_flag("B70_DSV41_Q8P_PF_FAST", true);
    bool q8p_mla_pack_ = env_flag("B70_DSV41_Q8P_MLA_PACK", true);
    // Wave-28B: Balanced/Speed M >= 17 runs the Q8_0_P dense projections as INT8 XMX DPAS (lossy). 0 = FP16 DPAS.
    bool q8p_int8_xmx_ = env_flag("B70_DSV41_Q8P_INT8_XMX", true);
    // Wave-28C: routed I-quant MoE with 8-bit activations (deepseek41_moe_int8_fast.hpp). 0 restores FP16.
    bool moe_int8_xmx_ = env_flag("B70_DSV41_MOE_INT8_XMX", true);
    // Wave-28F: the same for IQ2_S banks, within moe_int8_xmx_. 0 restores Wave-28C.
    bool moe_iq2s_int8_xmx_ = env_flag("B70_DSV41_MOE_IQ2S_INT8_XMX", true);
    // Wave-28L: K-split kernels for those passes, and INT8 IQ2_XXS / IQ2_S from 17 rows. 0 restores Wave-28F.
    bool moe_v2_ = env_flag("B70_DSV41_MOE_V2", true);
    // Wave-28N, on top of moe_v2_: INT8 IQ2_XS down for 17 .. 128 rows and the fused 512-row kernels. 0 restores Wave-28L.
    bool moe_v3_ = env_flag("B70_DSV41_MOE_V3", true);
    bool moe_v4_ = env_flag("B70_DSV41_MOE_V4", true);   // Wave-28R, on top of moe_v3_: fused all-format gate/up, IQ2_XS down to 300 rows
    // Wave-29F: IQ1_S / IQ2_S ranks also read the 8-bit token rows of the block's owner at 129 .. 300 rows; equal bits.
    bool tok_rows_300_ = dsv41_ep::env_flag_on_default_true("B70_DSV41_TOK_ROWS_300");
    // Wave-29K, on top of tok_rows_300_: the same (IQ1_S / IQ2_S) at 301 .. 512 rows and with 16-row tiles; HostCacheKey bit 23.
    bool tok_rows_512_ = dsv41_ep::env_flag_on_default_true("B70_DSV41_TOK_ROWS_512");
    // Wave-43B: extend INT8 IQ2_XS down (and DownWideKernel on 16-row tiles) to M=301..512. Balanced/Speed only; cached per graph.
    bool moe_iq2xs_m512_ = dsv41_ep::env_flag_on_default_true("B70_DSV41_IQ2XS_M512");
    // Wave-47B: IQ2_XXS gate/up reads tall and 301..512-row token plans; bit-exact, so it adds no HostCacheKey bit
    // (covered by bit 23 on IQ2_XXS-only models).
    bool moe_iq2xxs_tok512_ = dsv41_ep::env_flag_on_default_true("B70_DSV41_IQ2XXS_TOK512");
    // Wave-29G: the fused IQ2_S gate / up without a K split at 129 .. 300 rows; Balanced/Speed only, HostCacheKey bit 22.
    bool moe_v5_ = dsv41_ep::env_flag_on_default_true("B70_DSV41_MOE_V5");
    // Wave-29L: INT8 sh_gate + sh_up + SwiGLU in one launch (Q8_0_P, 33 .. 256 rows), else a vectorized FP16 SwiGLU from 96 rows.
    // Balanced/Speed only; equal bits, so no HostCacheKey bit.
    bool dual_sh_fuse_ = dsv41_ep::env_flag_on_default_true("B70_DSV41_DUAL_SH_FUSE");
    // Wave-28E: the Q6_K attention and Q5_K sh_gate / sh_up projections likewise (deepseek41_q6k5k_int8_fast.hpp).
    bool q6k5k_int8_xmx_ = env_flag("B70_DSV41_Q6K5K_INT8_XMX", true);
    // Wave-28M, both within the two INT8 switches above (M >= 17). WOA_FUSE: in wide steps the MLA writes the
    // INT8 wo_a input itself, in prefill it packs FP16 for Q6_K blocks at any M, and Q6_K wo_a fills the wave at 33..128 rows.
    // DENSE_V2: work-group shapes that fill a hardware wave, for the Q6_K / Q5_K projections of 17..64 rows. 0 restores the earlier kernels.
    bool woa_fuse_ = env_flag("B70_DSV41_WOA_FUSE", true);
    bool dense_v2_ = env_flag("B70_DSV41_DENSE_V2", true);
    // Wave-28S: INT8 wo_a of 17..32 rows writes the rounded wo_b rows itself, one scale per row and 32 K. 0 restores Wave-28M.
    bool woab_v2_ = env_flag("B70_DSV41_WOAB_V2", true);
    bool q6k_wo_hf_ = env_flag("B70_DSV41_Q6K_WO_HF", true);
    bool lossless_mla_hgroup_ = env_flag("B70_DSV41_LOSSLESS_MLA_HGROUP", true);
    // Wave-44A, on top of lossless_mla_hgroup_: the ESIMD Lossless MLA for 16 .. 1024 rows; equal bits, so no HostCacheKey bit.
    // Exactly "0" restores Dsv41LosslessMlaH16V3Kernel.
    bool ll_mla_v4_ = dsv41_ep::env_flag_on_default_true("B70_DSV41_LL_MLA_V4");
    bool lossless_pf_slice_ = env_flag("B70_DSV41_LOSSLESS_PF_SLICE", true);
    bool speed_mode_ = false;
    const dsv41_graph_detail::SafeHighKPolicy safe_highk_ = dsv41_graph_detail::SafeHighKPolicy::from_env();
    int speed_topk_ = dsv41_speed_cone::speed_topk(-1, dsv41_graph_detail::kTopK);
    float speed_delta_ = 0.0f;
    std::optional<float> cached_speed_delta_;
    int cone_ramp256_setting_ = dsv41_speed_cone::cone_ramp256_setting();
    int cone_planned_blocks_ = 0;
    bool hc_dpas_mix_ = env_flag("B70_DSV41_HC_DPAS_MIX", true);
    bool fast_q5k_decode_ = env_flag("B70_DSV41_FAST_Q5K_DECODE", true);
    bool fast_q6k_raw_decode_ = env_flag("B70_DSV41_FAST_Q6K_RAW_DECODE", true);
    bool q5k_decode_exact_order_ = env_flag("B70_DSV41_Q5K_DECODE_EXACT_ORDER", false);
    bool q5k_dual_shexp_ = env_flag("B70_DSV41_Q5K_DUAL_SHEXP", true);
    bool q5k_dual_shexp_pf_ = env_flag("B70_DSV41_Q5K_DUAL_SHEXP_PF", true);
    bool q5k_dual_sh_v4_ = env_flag("B70_DSV41_Q5K_DUAL_SH_V4", true);
    bool rms_pack_fuse_ = env_flag("B70_DSV41_RMS_PACK_FUSE", true);
    bool q5k_dual_qkv_ = env_flag("B70_DSV41_Q5K_DUAL_QKV", true);
    bool q5k_dec_hf_ = env_flag("B70_DSV41_Q5K_DEC_HF", true);
    bool ep_fp16_pull_ = env_flag("B70_DSV41_EP_FP16_PULL", true);
    bool ep_fp16_combine_ = env_flag("B70_DSV41_EP_FP16_COMBINE", true);
    // Wave-46A: hit rows as MXFP8 (E4M3 + one E8M0 per 32) in Balanced passes of 128 rows and more; exactly "0" keeps FP16.
    bool ep_mxfp8_combine_ = dsv41_ep::env_flag_on_default_true("B70_DSV41_EP_MXFP8_COMBINE");
    // Whether a pass of this graph can use it: the banner, HostCacheKey bit 25 and ffn share this. Always false in Lossless.
    bool ep_mxfp8_effective() const noexcept {
#if defined(B70_SHARED_HOST_ONLY) || defined(B70_XE_LPG)
        return false;
#else
        return ep_mxfp8_combine_ && balanced_mode_ && ep_fp16_combine_ && moe_xmx_packed_ && !offload_any() &&
               max_chunk >= dsv41_ep::EpMxRows::kMinM && ep_comm && ep_comm->direct_combine_enabled() &&
               ep_comm->large_direct_combine_enabled() && ep_comm->vec8_combine_enabled();
#endif
    }
    bool async_moe_meta_ = env_flag("B70_DSV41_ASYNC_MOE_META", true);
    bool moe_dpas_slm_a_ = env_flag("B70_DSV41_MOE_DPAS_SLM_A", true);
    bool iq1_packed_lut_ = env_flag("B70_DSV41_IQ1_PACKED_LUT", true);
    bool moe_dpas_m16_ = env_flag("B70_DSV41_MOE_DPAS_M16", true);
    bool moe_dpas_rc4_ = env_flag("B70_DSV41_MOE_DPAS_RC4", false);
    bool moe_m16_rc4_ = env_flag("B70_DSV41_MOE_DPAS_RC4", true);
    // Wave-25K Track A. Card 4 cold-DRAM ABBA (test_w25k_dsv41_s32_ep_moe_gpu, 16 hits / 14 tiles per rank):
    // IQ2_XS gate+down at M == 16 runs non-SLM-A RC4 at 1.144-1.145x on two runs, 0-ULP. Every other
    // format and M = 32 / 64 tied or lost, so nothing else changes. Off in Lossless; 0 restores Wave-25J.
    bool moe_s32_fast_ = env_flag("B70_DSV41_MOE_S32_FAST", true);
    bool moe_s32_fast_iq2xs(uint32_t gu, uint32_t dn, int M) const noexcept {
        return moe_s32_fast_ && (balanced_mode_ || speed_mode_) && M == 16 &&
               gu == GGML_IQ2_XS && dn == GGML_IQ2_XS;
    }
    bool moe_use_slm_a(uint32_t gu, uint32_t dn, int M) const noexcept {
        return moe_dpas_slm_a_ && M >= 16 && !moe_s32_fast_iq2xs(gu, dn, M);
    }
    bool fast_rope_ = env_flag("B70_DSV41_FAST_ROPE", true);
    bool lossless_fuse_derope_ = env_flag("B70_DSV41_LOSSLESS_FUSE_DEROPE", true);
    bool block_profile_ = env_flag("B70_DSV41_BLOCK_PROFILE", false);
    bool balanced_dense_dpas_ = env_flag("B70_DSV41_BALANCED_DENSE_DPAS", true);
    bool balanced_dspark_dpas_ = env_flag("B70_DSV41_BALANCED_DSPARK_DPAS", true);
    bool dspark_xmx_packed_ = false;
    bool dspark_tp_head_plan_ = false;   // Wave-30C: the drafter reserves head slices on ranks 0..4
    bool dense_xmx_packed_ = false;
    bool dense_layout_valid_ = true;
    bool balanced_mla_dpas_ = env_flag("B70_DSV41_BALANCED_MLA_DPAS", true);
    bool mla_splitk_ = env_flag("B70_DSV41_MLA_SPLITK", true);
    bool mla_h64_split_ = env_flag("B70_DSV41_MLA_H64_SPLIT", false);
    bool mla_fused_q5k_pack_ = env_flag("B70_DSV41_MLA_FUSED_Q5K_PACK", true);
    bool mla_qtile_ = env_flag("B70_DSV41_MLA_QTILE", true);
    // Wave-28G: one-wave MLA for every prefill M >= 17 and for wide steps of >= 13 slots (deepseek41_mla_int8_fast.hpp).
    bool mla_fast_ = env_flag("B70_DSV41_MLA_FAST", true);
    bool mla_ragged_h64_ = env_flag("B70_DSV41_MLA_RAGGED_H64", true);   // Wave-28Q: equal bits either way
    bool mla_wide_h64_ = env_flag("B70_DSV41_MLA_WIDE_H64", true);       // Wave-28U: equal bits either way, needs mla_direct_
    // Wave-28P: wide MLA steps read the window rings in place, bit-identical; 0 stages the windows as before.
    bool mla_direct_ = env_flag("B70_DSV41_MLA_PREFETCH", true);
    // Wave-28H: combine + norm + next mix in one pass over the HC streams, M = 13 .. 159 (deepseek41_hc_fast.hpp).
    bool hc_fast_ = env_flag("B70_DSV41_HC_FAST", true);
#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)
    // Wave-49A: the same step for prefill chunks of 160 .. 512 rows; equal bits either way, needs hc_fast_.
    bool hc_pf_1pass_ = dsv41_hc_fast::hc_pf_1pass_enabled();
#endif
    // Wave-28I: router and Lightning indexer matmuls from BF16 VNNI shadows, M = 13 .. 512 (deepseek41_f32_fast.hpp).
    bool f32_fast_ = env_flag("B70_DSV41_F32_FAST", true);
    // Wave-28U: the router top-6 with one thread per token; equal bits either way (deepseek41_f32_fast.hpp).
    bool route_topk_fast_ = env_flag("B70_DSV41_ROUTE_TOPK_FAST", true);
    // Wave-29H, both 0-ULP and host-side only. PINNED_META: the routed-expert metadata and the EP slot map go up from pinned
    // host memory without a queue drain. EARLY_SHEXP: the INT8 shared expert is queued right behind the activation
    // pre-export, so it runs while the host reads the routes and plans the exchange.
    bool ep_pinned_meta_ = dsv41_ep::env_flag_on_default_true("B70_DSV41_EP_PINNED_META");
    bool ep_early_shexp_ = dsv41_ep::env_flag_on_default_true("B70_DSV41_EP_EARLY_SHEXP");
    // Wave-29I: cap early shexp M (0 disables; >= max_chunk restores Wave-29H). Wave-38: default 127 -> 128, so that W128
    // steps take it too (+0.70 % live).
    int ep_early_shexp_max_m_ = dsv41_ep::detail::env_int_clamped(
        "B70_DSV41_EP_EARLY_SHEXP_MAX_M", 128, 0, std::numeric_limits<int>::max());
    // Wave-29E: fuse try_router + try_route_topk_fast into one launch (0-ULP; gated by use_f32_fast()).
    bool router_topk_fuse_ = dsv41_ep::env_flag_on_default_true("B70_DSV41_ROUTER_TOPK_FUSE");
    bool f32_shadows_ready_ = false;
    bool f32_shadows_valid_ = true;
    // Wave-28K: the Q6_K output.weight for 9 .. 32 rows in one launch, bit-identical (deepseek41_head_fast.hpp).
    bool head_fast_ = env_flag("B70_DSV41_HEAD_FAST", true);
    int balanced_mla_variant_ = env_int("B70_DSV41_BALANCED_MLA_VARIANT",
                                        static_cast<int>(dsv41_attn::MlaDpasVariant::H32_SPLIT_SLM));
    bool ep_place_active_ = false;
    bool ep_place_auto_active_ = false;   // Wave-28Y: placements_ is the built-in table (B70_DSV41_EP_PLACE_AUTO)
    // Issue #505: the EP transport, resolved once at construction (dsv41_ep_p2p_policy.hpp).
    dsv41_ep::EpP2pMode ep_p2p_mode_ = dsv41_ep::EpP2pMode::Auto;
    // B70_DSV41_VRAM_CAP_MIB (Wave-22W), else B70_VRAM_CAP_MIB, per rank (empty = no cap; one value = every rank).
    std::vector<uint32_t> vram_cap_mib_;
    bool vram_cap_universal_ = false;   // vram_cap_mib_ came from B70_VRAM_CAP_MIB
    std::array<dsv41_ep::Ep6BlockPlacement, dsv41_ep::kNumBlocks> placements_;
    std::unique_ptr<std::FILE, int (*)(std::FILE*)> route_trace_{nullptr, &std::fclose};
    std::mutex route_trace_mutex_;
    std::unique_ptr<std::FILE, int (*)(std::FILE*)> serial_trace_{nullptr, &std::fclose};
    bool fused_routed_hits = true, group_routed_hits = true, uniform_cnt_hits = true, fuse_k23_hits = true,
         hits_hist = false, ep_profile = false;
    int gpu_plan_groups = 0;
    float rms_eps = 1e-20f, hc_eps = 1e-6f, weights_scale = 1.5f;
    int hc_iters = 20;
    std::vector<Block> blocks;
    std::vector<std::array<ExpertBank, dsv41_graph_detail::kMaxRanks>> experts;
    std::array<std::optional<dsv41_moe_dpas::Dsv41MoEDpasPreparedPlan>, dsv41_graph_detail::kMaxRanks>
        dpas_prepared_plans_;
    // Wave-22V: one grouped-plan scratch per rank (rank workers build plans concurrently).
    std::array<dsv41_fast::Dsv41GlobalGroupedPlan, dsv41_graph_detail::kMaxRanks> global_moe_plans_{};

    // ---- Engram (host) --------------------------------------------------------------------------------------------
    std::vector<std::unique_ptr<dsv41_engram::EngramHistoryState>> slot_engram_hist_;
    std::unique_ptr<dsv41_engram::EngramHistoryState>& engram_hist = slot_engram_hist_[0];
    std::unique_ptr<dsv41_engram::DeepSeek41EngramReader> engram_reader;
    std::vector<int32_t> engram_rows;                     // [M, 2, 24]
    std::array<std::vector<int32_t>, 2> module_rows;      // [M, 24] per module
    std::array<uint64_t, 2> engram_gen{};
    std::vector<float> engram_host;                       // [M] pageable Engram rows, when a pinned stage is missing
    // Wave-28J: the device side of the Engram blocks. INT8 engram_kv (scope of use_q6k5k_int8), one pinned stage
    // per module in its owner's context (together at most 32 MiB, no wait after the copy) and the single-read inject
    // kernel; the last two are bit-exact. B70_DSV41_ENGRAM_FAST=0 also switches the Wave-20X reader back;
    // B70_DSV41_ENGRAM_DEV_FAST=0 restores exactly the path before Wave-28J.
    bool engram_fast_ = env_flag("B70_DSV41_ENGRAM_FAST", true) && env_flag("B70_DSV41_ENGRAM_DEV_FAST", true);
    static constexpr size_t kEngramStageBytes = size_t{32} << 20;
    // Wave-28V: the reader hands over the MXFP8 file rows (6336 instead of 24576 B per token) and the card decodes them,
    // bit-identical. B70_DSV41_ENGRAM_RAW_MXFP8=0, any other table type and the legacy reader decode on the CPU.
    // Final once the reader exists.
#if defined(B70_SHARED_HOST_ONLY) || defined(B70_XE_LPG)
    bool engram_raw_mxfp8_ = false;
#else
    bool engram_raw_mxfp8_ = engram_fast_ && env_flag("B70_DSV41_ENGRAM_RAW_MXFP8", true);
#endif
    size_t engram_row_bytes() const noexcept {   // host bytes per token and module
        return engram_raw_mxfp8_ ? size_t(dsv41_graph_detail::kEngramCols) * dsv41_engram::kRowBytesMxfp8
                                 : size_t(dsv41_graph_detail::kEngramIn) * sizeof(float);
    }
    struct EngramStage {
        uint8_t* p = nullptr;
        size_t rows = 0;
        int rank = 0;
        std::optional<sycl::event> copy;   // still reading p until it completes
    };
    std::array<EngramStage, 2> engram_stage_{};
    // Wave-20X cross-chunk lookahead (B70_DSV41_ENGRAM_LOOKAHEAD, default 1, needs B70_DSV41_ENGRAM_FAST): while a
    // multi-chunk prefill runs chunk c, module e's rows for chunk c + 1 are prefetched as soon as chunk c has consumed
    // module e. The rows come from EngramHistoryState::peek_batch; chunk c + 1's start_engram asks for the same rows
    // and keeps the pending generation. A mismatch is an ordinary miss, so the output is unchanged (no hc_key bit).
    bool engram_lookahead_ = env_flag("B70_DSV41_ENGRAM_FAST", true) && env_flag("B70_DSV41_ENGRAM_LOOKAHEAD", true);
    const int32_t* next_prefill_tokens_ = nullptr;        // the next prefill chunk while dsv41_prefill runs, else null
    int next_prefill_M_ = 0;
    bool next_prefill_ready_ = false;                     // next_module_rows_ hold the next chunk's rows (this pass)
    std::vector<int32_t> next_engram_rows_;               // [M, 2, 24]
    std::array<std::vector<int32_t>, 2> next_module_rows_;
    std::vector<int32_t> draft_overlap_engram_rows_;
    std::vector<int32_t> host_ids;                        // [M, 6]
    std::vector<float> host_w;                            // [M, 6]
    bool pinned_readback_ = env_flag("B70_DSV41_PINNED_READBACK", true);
    // Wave-28T: 0 packs the FP16 EP activations before the route readback again (EP6 + FP16 pull only).
    bool router_overlap_ = env_flag("B70_DSV41_ROUTER_OVERLAP", true);
    std::vector<std::byte> host_route_packet;             // pageable [M * 6 ids | M * 6 weights]
    std::vector<std::vector<int32_t>> sample_histories_;

    // Engram stores mapped IDs, the sampler can truncate its history and HostCache is optional.
    // Keep raw committed inputs even at depth zero so O lookup can change between decode steps.
    RuntimePromptLookup lookup_;
    std::vector<int32_t>& lookup_hist_ = slot_token_history_[0];
    int lookup_draft_k_ = 0;
    bool copy_first_ = false;
    int copy_ngram_ = 3;
    bool copy_bigram_ = true;

    // ---- DSpark (configured before any target weight loads) -------------------------------------------------------
    std::string dspark_path_;
    int dspark_k_ = 0;
    int dspark_verify_cap_ = 0;
    // Wave-22E: B70_DSV41_DSPARK_VERIFY_CAP set explicitly also caps the DDTree drafts (Wave-22D's 6-node trees at 5);
    // unset, a tree carries up to kVerifyMax - 1 = 7 drafts (5 spine + 2 siblings, no spine amputation).
    bool dspark_verify_cap_set_ = false;
    // Wave-22D DDTree (B70_DSV41_DDTREE, default on without offload): the drafter proposes a compact tree and verifies non-chain
    // branches on GPU with 0-ULP tree masks, tree-staged compressed KV, and root-anchored path commit.
    int ddtree_env_override_ = -1;
    bool ddtree_ = false;
    int ddtree_branch_ = 2;
    float ddtree_max_conf_ = dsv41_dspark::kTreeMaxConfDefault;   // B70_DSV41_DDTREE_MAX_CONF: sibling only below it
    float ddtree_min_conf_ = dsv41_dspark::kTreeMinConfDefault;   // B70_DSV41_DDTREE_MIN_CONF: sibling only at/above it
    float ddtree_min_alt_prob_ = dsv41_dspark::kTreeMinAltProbDefault;
    uint64_t ddtree_trees_ = 0, ddtree_branched_ = 0, ddtree_branch_wins_ = 0;
    // Wave-30D DICE (#586): siblings on Markov rows 0..3 plus the next token of the first two compete with the spine's
    // tail for the eight verify nodes. Auto-ON in Balanced/Speed without offload (MG=0.10: +6.39% prose, +0.86% code,
    // +0.19% math, 106.06 tok/s mean); auto-OFF in Lossless (non-DPAS verify widens M). B70_DSV41_DDTREE_DICE=0/1
    // overrides. B70_DSV41_DICE_MIN_GAIN: least estimated path probability worth a node (build_dspark_dice_tree).
    int ddtree_dice_env_override_ = -1;
    bool ddtree_dice_ = false;
    float dice_min_gain_ = dsv41_dspark::kDiceMinGainDefault;
    uint64_t dice_child_wins_ = 0;   // accepted paths that end in a sibling's child
    bool verify_tree_active_ = false;
    // Wave-22E (B70_DSV41_DDTREE_DPAS, default 1): Balanced tree verify runs the XMX MLA (attend_window_tree_dpas, fused
    // pack) and the pos_dev-fused QKV / wq_b RoPE kernels. Lossless keeps attend_window_tree.
    bool ddtree_dpas_ = env_flag("B70_DSV41_DDTREE_DPAS", true);
    dsv41_dspark::DsparkTreeProposal verify_tree_proposal_{};
    dsv41_attn::Dsv41TreeMask verify_tree_mask_{};
    std::optional<dsv41_dspark::DsparkHeader> dspark_header_;
    int prefill_future_tokens_ = 0;
    // Wave-21S causal cone (dsv41_graph_detail::causal_cone_blocks). cone_width_ is dsv41_prefill's chunk width while
    // it runs and 0 otherwise, so a forward_chunk from any other caller runs all 40 blocks.
    bool causal_cone_prefill_ = env_flag("B70_DSV41_CAUSAL_CONE_PREFILL", true);
    bool wide_cone_ = dsv41_graph_detail::wide_cone_enabled();   // #641, prefill_slot_chunk only
    bool row_cone_prefill_ = env_flag("B70_DSV41_ROW_CONE_PREFILL", true);
    bool bal_row_cone_ = dsv41_graph_detail::bal_row_cone_enabled();   // Wave-37, see bal_row_cone_ready
    bool row_cone_post_only_ = env_flag("B70_DSV41_ROW_CONE_POST_ONLY", false);
    bool offload_row_cone_ = env_flag("B70_DSV41_OFFLOAD_ROW_CONE", true);
    int cone_width_ = 0;
    uint64_t cone_skipped_blocks_ = 0, cone_skipped_rows_ = 0;
    int tap_first_ = 0, tap_rows_ = 0;   // this pass: chunk rows [tap_first_, tap_first_ + tap_rows_) feed the taps
    int verify_rows_ = 0;                // > 0 during a verify pass: exact rows + rollback saves

    // ---- host prefix cache: the prompt of the prefill_tokens call in progress (dsv41_prefill only restores an
    // entry whose tokens equal its prefix), read by hc_after_restore to replay the Engram history.
    bool fast_restore_reset_ = env_flag("B70_DSV41_FAST_RESTORE_RESET", true);
    bool hc_profile_ = env_flag("B70_DSV41_HC_PROFILE", false);
    const int hc_base_conc = std::clamp(env_int("B70_DSV41_HC_COPY_CONCURRENCY", 1), 1, dsv41_graph_detail::kMaxRanks);
    const int hc_restore_conc_ = std::clamp(env_int("B70_DSV41_HC_RESTORE_CONCURRENCY", hc_base_conc),
                                            1, dsv41_graph_detail::kMaxRanks);
    const int hc_save_conc_ = std::clamp(env_int("B70_DSV41_HC_SAVE_CONCURRENCY", hc_base_conc),
                                         1, dsv41_graph_detail::kMaxRanks);
    using CopyTimings = std::array<dsv41_ep::RankCopyTiming, dsv41_graph_detail::kMaxRanks>;
    CopyTimings hc_prof_restore_timings_{};
    double hc_prof_reset_ms_ = 0, hc_prof_copy_t0_ = 0, hc_prof_copy_end_ = 0;
    size_t hc_prof_cleared_bytes_ = 0, hc_prof_copied_bytes_ = 0, hc_prof_saved_bytes_ = 0;
    const int32_t* restore_tokens_ptr_ = nullptr;
    size_t restore_tokens_n_ = 0;
    // Wave-25B shared-prefix checkpoints (B70_HOST_CACHE_LCP, default 1): token IDs of recent fresh prompts only, no
    // state, so it survives reset and mode changes; HostCacheKey still governs every restore. last_lcp_snapshot_len_
    // is the prefix snapshot this sequence's later saves keep from eviction (0 = none; reset by a fresh prefill).
    b70::PrefixLcpTracker prefix_lcp_;
    size_t last_lcp_snapshot_len_ = 0;

    // ---- telemetry ------------------------------------------------------------------------------------------------
    uint64_t n_chunks = 0, n_tokens = 0, n_handoffs = 0, n_hits = 0;
    std::array<uint64_t, 2> engram_wait_ns{};
    double forward_s = 0.0, router_d2h_s = 0.0;
    uint64_t spec_steps = 0, spec_drafted = 0, spec_accepted = 0, spec_tokens = 0, spec_empty = 0;
    double spec_verify_s = 0.0;
    // Diagnostic wall times on the owner queue. Each boundary drains that
    // queue only in profile mode. Split EP around the shared-expert callback.
    struct BlockProfile {
        uint64_t chunks = 0, tokens = 0, forward_calls = 0;
        double last = 0, handoff_engram_s = 0, hc_norm_s = 0, qkv_proj_s = 0, commit_src_s = 0;
        double select_topk_s = 0, mla_attn_s = 0, wo_ab_s = 0, router_top6_s = 0;
        double shexp_s = 0, ep_moe_s = 0, head_s = 0;
    } bp_;

    // B70_PROF=1: one line per phase at shutdown, from four sets of scalars. A ProfAccum per rank would keep thousands of
    // live events on a 15 GiB host, so a step holds at most two barrier events per rank and drops them before it returns.
    // wall / engram / ep: host time between a step's entry and its last queue drain (token readback, verify commit and
    //   sampling are outside). ep_*: host time in the communicator's calls, which can overlap device work.
    // dev: the longest [first barrier start, last barrier end] over the ranks, which run in parallel and whose clocks are
    //   not comparable. It is elapsed time on that card's queue, idle gaps and waits for peers included, not busy time.
    struct DevSpanStats {
        uint64_t steps, incomplete_steps;    // incomplete: a rank without a valid span, so the step is not in dev_ms_sum
        double wall_ms, dev_ms_sum, engram_ms;
        double ep_ms[4];                     // embd_handoff, owner_state, mirror, exchange
    };
    const bool dev_prof_ = b70_prof_enabled();
    DevSpanStats dev_prefill_{}, dev_decode_{}, dev_verify_{}, dev_draft_{};
    bool prof_prefill_ = false;   // prompt rows are being fed: a one-row chunk is prefill too (profiler only)
    struct ProfPrefillScope {
        bool& flag;
        const bool prev;
        explicit ProfPrefillScope(bool& f) : flag(f), prev(std::exchange(f, true)) {}
        ~ProfPrefillScope() { flag = prev; }
        ProfPrefillScope(const ProfPrefillScope&) = delete;
        ProfPrefillScope& operator=(const ProfPrefillScope&) = delete;
    };

    // One profiled step: submit_end(), then the caller drains every rank queue with wait_and_throw(), then stop(), then
    // commit(). Constructed only when dev_prof_ is set; a step that throws before commit() is not counted.
    struct DevSpanStep {
        using RankEvents = std::array<std::optional<sycl::event>, dsv41_graph_detail::kMaxRanks>;
        DeepSeek41Graph& g;
        DevSpanStats& out;
        RankEvents first, last;
        std::array<double, 4> ep0;
        uint64_t engram0;
        double t0;
        DevSpanStats step{};

        DevSpanStep(DeepSeek41Graph& graph, DevSpanStats& stats)
            : g(graph), out(stats), ep0(ep_seconds()), engram0(engram_ns()), t0(now_s()) { mark(first); }
        DevSpanStep(const DevSpanStep&) = delete;
        DevSpanStep& operator=(const DevSpanStep&) = delete;

        uint64_t engram_ns() const noexcept { return g.engram_wait_ns[0] + g.engram_wait_ns[1]; }
        std::array<double, 4> ep_seconds() const {
            std::array<double, 4> v{};
            for (int p = 0; p < 4; ++p) {
                if (g.ep_comm) v[size_t(p)] = g.ep_comm->stats(p).seconds;
                else if (g.epn_comm_) v[size_t(p)] = g.epn_comm_->stats(p).seconds;
            }
            return v;
        }
        // A barrier on every rank queue that can time one. A failed submission is a device error and propagates.
        void mark(RankEvents& ev) {
            for (size_t r = 0; r < g.devs.size(); ++r) {
                auto& q = g.devs[r].q;
                if (q.has_property<sycl::property::queue::enable_profiling>()) ev.at(r) = q.ext_oneapi_submit_barrier();
            }
        }
        void submit_end() { mark(last); }
        // Host readings, taken as soon as the queues are drained: the timestamp queries in commit() are not step time.
        void stop() {
            step.wall_ms = (now_s() - t0) * 1e3;
            step.engram_ms = double(engram_ns() - engram0) * 1e-6;
            const auto ep1 = ep_seconds();
            for (size_t p = 0; p < 4; ++p) step.ep_ms[p] = (ep1[p] - ep0[p]) * 1e3;
        }
        // The span of rank r in ms, or -1 without valid timestamps. Its queue has completed: only the query may fail.
        double rank_ms(size_t r) const noexcept {
            if (!first[r] || !last[r]) return -1.0;
            try {
                namespace ep = sycl::info::event_profiling;
                const uint64_t a = first[r]->get_profiling_info<ep::command_start>();
                const uint64_t b = last[r]->get_profiling_info<ep::command_end>();
                return b >= a ? double(b - a) * 1e-6 : -1.0;
            } catch (...) { return -1.0; }
        }
        // The slowest rank counts only when every rank has a span: the missing one could be the slowest.
        void commit() {
            bool complete = !g.devs.empty();
            for (size_t r = 0; r < g.devs.size(); ++r) {
                const double ms = rank_ms(r);
                complete = complete && ms >= 0.0;
                step.dev_ms_sum = std::max(step.dev_ms_sum, ms);
            }
            ++out.steps;
            if (complete) out.dev_ms_sum += step.dev_ms_sum;
            else ++out.incomplete_steps;
            out.wall_ms += step.wall_ms;
            out.engram_ms += step.engram_ms;
            for (size_t p = 0; p < 4; ++p) out.ep_ms[p] += step.ep_ms[p];
        }
    };

    // Rows of a wide step belong to different sequences, one each: decode, whatever their number. Otherwise several rows
    // are a prompt chunk, and one row is decode unless prof_prefill_ marks it as a prompt's.
    DevSpanStats& dev_stats_for(int M, bool verify) noexcept {
        if (verify) return dev_verify_;
        return !wide_step_active_ && (M > 1 || prof_prefill_) ? dev_prefill_ : dev_decode_;
    }

    void print_dev_spans() const noexcept {
        if (!dev_prof_) return;
        const auto line = [](const char* phase, const DevSpanStats& s) {
            if (!s.steps) return;
            const double n = double(s.steps);
            const double e0 = s.ep_ms[0] / n, e1 = s.ep_ms[1] / n, e2 = s.ep_ms[2] / n, e3 = s.ep_ms[3] / n;
            const uint64_t timed = s.steps - s.incomplete_steps;
            // dev_ms_step: slowest rank's elapsed queue span, mean over the complete steps ("nan" if none), not a sum.
            std::fprintf(stderr, "[B70_PROF:dsv41_%s] steps=%llu incomplete_steps=%llu wall_ms_step=%.3f dev_ms_step=%.3f "
                         "engram_ms_step=%.3f ep_collective_ms_step=%.3f embd_ms_step=%.3f owner_ms_step=%.3f "
                         "mirror_ms_step=%.3f exchange_ms_step=%.3f\n", phase, (unsigned long long)s.steps,
                         (unsigned long long)s.incomplete_steps, s.wall_ms / n,
                         timed ? s.dev_ms_sum / double(timed) : std::numeric_limits<double>::quiet_NaN(),
                         s.engram_ms / n, e0 + e1 + e2 + e3, e0, e1, e2, e3);
        };
        line("prefill", dev_prefill_);
        line("decode", dev_decode_);
        line("verify", dev_verify_);
        line("draft", dev_draft_);
    }

    void profile_end(sycl::queue& q, double& bucket) {
        if (!block_profile_) return;
        q.wait_and_throw();
        const double end = now_s();
        bucket += end - bp_.last;
        bp_.last = end;
    }

    void print_block_profile() const noexcept {
        if (!block_profile_ || !bp_.tokens) return;
        std::fprintf(stderr, "[DeepSeek41] block_profile: chunks=%llu tokens=%llu forward_calls=%llu "
                     "handoff_engram_s=%.6f hc_norm_s=%.6f qkv_proj_s=%.6f commit_src_s=%.6f "
                     "select_topk_s=%.6f mla_attn_s=%.6f wo_ab_s=%.6f router_top6_s=%.6f "
                     "shexp_s=%.6f ep_moe_s=%.6f head_s=%.6f\n",
                     (unsigned long long)bp_.chunks, (unsigned long long)bp_.tokens,
                     (unsigned long long)bp_.forward_calls, bp_.handoff_engram_s, bp_.hc_norm_s,
                     bp_.qkv_proj_s, bp_.commit_src_s, bp_.select_topk_s, bp_.mla_attn_s,
                     bp_.wo_ab_s, bp_.router_top6_s, bp_.shexp_s, bp_.ep_moe_s, bp_.head_s);
    }

    struct HitsPhaseHist {
        uint64_t moe_layers = 0, active_rank_calls = 0, slices = 0, mixed_slices = 0, padded_slices = 0;
        uint64_t total_hits = 0, total_groups = 0, sched_slots_w17l = 0, padded_slots_w17l = 0;
        std::array<uint64_t, 5> group_len_hist{};
        std::array<uint64_t, 5> slice_maxlen_hist{};
        uint64_t launches_gate_up = 0, launches_down_fused = 0, launches_down_q2k = 0, launches_scale = 0;
        uint64_t crit_hits = 0, crit_sched_slots_w17l = 0, crit_padded_slots_w17l = 0;
        double crit_total_us = 0.0, crit_padded_us = 0.0;
    };
    HitsPhaseHist hist_prefill_{}, hist_verify_{}, hist_decode_{};
    HitsPhaseHist& hist_for(int M) noexcept {
        return (verify_rows_ > 0) ? hist_verify_ : ((M > 1) ? hist_prefill_ : hist_decode_);
    }
    std::array<double, dsv41_graph_detail::kMaxRanks> cur_rank_us_{};
    std::array<uint64_t, dsv41_graph_detail::kMaxRanks> cur_rank_hits_{}, cur_rank_sched_{}, cur_rank_padded_{};

    // ---- device state. Declaration order is destruction order reversed: devs outlive every buffer, cache and the
    // communicator (ep_comm is declared last, so ~Dsv41Ep6Comm runs before any DeviceContext queue or context dies).
    std::vector<DeviceContext> devs;
    std::array<Rank, dsv41_graph_detail::kMaxRanks> ranks{};
    DevWeight tok_embd, output_w;   // --embed-host: tok_embd is a descriptor (ptr null) of the host table
    struct DenseBufferFree {
        sycl::queue* q;
        void operator()(void* p) const noexcept {
            try { q->wait(); sycl::free(p, *q); } catch (...) {}
        }
    };
    using DenseBuffer = std::unique_ptr<uint8_t, DenseBufferFree>;
    // Each in-order owner queue reuses its pinned buffer only after the preceding read has completed.
    std::array<std::unique_ptr<std::byte, DenseBufferFree>, dsv41_graph_detail::kMaxRanks> readback_host_{};
    // Only the raw-DSpark control needs a separate packed target head.
    DenseBuffer packed_head_{nullptr, DenseBufferFree{nullptr}};
    size_t packed_head_bytes_ = 0;
    // Wave-28I: one allocation per rank for the BF16 shadows of its blocks (Balanced only, outside alloc_dev).
    std::array<DenseBuffer, dsv41_graph_detail::kMaxRanks> f32_shadow_{};
    std::array<size_t, dsv41_graph_detail::kMaxRanks> f32_shadow_bytes_{};
    DevWeight raw_head_;
    float* output_norm = nullptr;
    using Windows = std::array<dsv41_attn::RawWindowCache, dsv41_graph_detail::kLayers>;
    using Sources = std::array<dsv41_attn::CompressedSourceCache, dsv41_graph_detail::kLayers>;
    using Mirrors = std::array<dsv41_attn::CompressedSourceCache, dsv41_graph_detail::kMaxRanks>;
    std::vector<Windows> slot_windows_;
    std::vector<Sources> slot_sources_;
    std::vector<Mirrors> slot_mirrors_;
    std::vector<std::array<bool, dsv41_graph_detail::kLayers>> slot_window_live_, slot_source_live_;
    std::vector<std::array<bool, dsv41_graph_detail::kMaxRanks>> slot_mirror_live_;
    Windows& windows = slot_windows_[0];
    Sources& sources = slot_sources_[0];
    std::array<int32_t*, dsv41_graph_detail::kLayers> topk_rows{};  // [M, 512] on the source's owner
    std::array<int, dsv41_graph_detail::kLayers> k_sel{};
    int last_k_blk = 0;
    dsv41_attn::CommitRange last_commit20{};
    // DSpark buffers (DeviceContext allocations): taps [128, 5120] x 3 on rank 5; per block the raw window slots a
    // verify pass overwrites for rows 1..5 [5, 512] FP16; per ratio-2 KV source the verify rows' compressor state
    // [6, 512] FP32 (kv and gate), on the block's owner.
    std::array<float*, 3> taps{}, tree_taps_{};
    std::array<sycl::half*, dsv41_graph_detail::kLayers> win_save{}, tree_win_f16{};
    // kVerifyMax compressed rows in the format of the caches.
    std::array<dsv41_attn::CompRowsOut, dsv41_graph_detail::kLayers> tree_comp_{};
    using MirrorRows = std::array<dsv41_attn::CompRowsOut, dsv41_graph_detail::kMaxRanks>;
    MirrorRows tree_comp_mirror_{};
    // Wave-31, --kv fp4: every compressed source and mirror is one exact-890 FP4 slab instead of FP16 rows (the raw windows stay
    // FP16). Lossy, Balanced and Speed only, fixed for the life of the graph.
    bool kv_fp4_ = false;
    std::array<float*, dsv41_graph_detail::kLayers> comp_save_kv{}, comp_save_gate{};

    // ---- Wave-22U: N-rank EP (1..8 cards), --embed-host and the 3-tier routed-expert offload.
    // ep6_fast_ keeps the measured six-card path (Dsv41Ep6Comm) byte for byte; every other layout, --embed-host or
    // an active offload runs the synchronous Dsv41EpComm path (epn_comm_).
    dsv41_ep::Dsv41PlacementPlan ep_plan_{};
    int n_ranks_ = 0;
    int head_rank_ = dsv41_ep::kHeadOwnerRank;     // owns blocks 37..39, the head, the taps and the drafter
    int embd_rank_ = dsv41_ep::kEmbdOwnerRank;     // token_embd lookup (rank 0 with --embed-host)
    int kv20_rank_ = dsv41_ep::kSource20OwnerRank;
    std::vector<int> mirror_ranks_;                // source-20 mirror slot i lives on mirror_ranks_[i]
    std::array<int, dsv41_graph_detail::kMaxRanks> mirror_slot_of_rank_{};
    bool ep6_fast_ = true;
    bool embed_host_ = env_flag("B70_DSV41_EMBED_HOST", false);
    std::unique_ptr<MappedFile> tok_embd_host_file_;   // --embed-host: graph-owned mmap/fd (outlives ~GGUFFile)
    TensorInfo tok_embd_host_{};                       // --embed-host: points into tok_embd_host_file_
    uint8_t* tok_embd_stage_ = nullptr;            // --embed-host: [max_chunk, row] raw rows on rank 0
    std::vector<uint8_t> tok_embd_host_rows_;      // pageable [max_chunk, row]
    std::vector<int32_t> embd_rows_idx_;           // stage row of each token (-1: negative token)
    bool offload_active_ = false;
    // One rank's offload state. tier0_slot[il * n_local + le] is local expert le's slot in the compact Tier-0 bank
    // of block il, or -1; the pool's descriptor of (il, le) is il * n_local + le.
    struct OffloadRank {
        bool active = false;
        int n_local = 0;
        std::vector<int16_t> tier0_slot;
        std::array<std::vector<uint16_t>, dsv41_graph_detail::kLayers> tier0_globals{};
        // Wave-24E (B70_DSV41_TIER2_PINNED=1): pinned USM host bounce buffers handed to the pool (one per pool worker,
        // freed after the pool) and each worker's two in-flight slot copies on bcs_q.
        std::vector<DenseBuffer> pinned_bounce;
        std::vector<std::array<std::optional<sycl::event>, 2>> slot_ev;
#if defined(B70_DSV41_HAS_EXPERT_TIER)
        std::unique_ptr<dsv41_tier::Dsv41TieredExpertPool> pool;
#endif
        // stage_banks banks of kOffloadStageSlots experts each; bank k starts at k * kOffloadStageSlots slots.
        uint8_t *stage_gate = nullptr, *stage_up = nullptr, *stage_down = nullptr;
        size_t gate_slot_bytes = 0, up_slot_bytes = 0, down_slot_bytes = 0;
        float* ex_sub_out = nullptr;               // [max_chunk * 6, 5120] compact hit rows
        uint64_t vram_budget = 0, host_budget = 0;
        std::mutex copy_mutex;                     // pool callbacks run on its worker threads
        // Wave-22V: double-buffered staging on the hardware copy engine, and a per-block probation cache: up to
        // prob_per_layer VRAM slots after the block's Tier-0 experts (prob_slots[il] of them in block il), filled
        // from staged misses by a decayed-LFU tracker (local layer 0 of a 1 x n_local tracker per block).
        int prob_per_layer = 0, stage_banks = 1;
        std::array<int, dsv41_graph_detail::kLayers> prob_slots{};
        std::optional<sycl::queue> bcs_q;
#if defined(B70_DSV41_HAS_EXPERT_TIER)
        std::array<std::optional<dsv41_tier::DecayedLfuTracker>, dsv41_graph_detail::kLayers> lfu{};
#endif
        std::array<uint32_t, dsv41_graph_detail::kLayers> lfu_steps{};
        uint64_t t0_hits = 0, prob_hits = 0, miss_hits = 0, staged_experts = 0, promotions = 0, batches = 0,
                 borrow_batches = 0, quarter_reads = 0;
    };
    // Wave-23J: 8 experts per staging bank (was 16), half the staging VRAM per rank for Tier 0; the two banks still
    // double-buffer, and the prefill borrow bank (dsv41_borrow_slots, at least 4) is capped at the same count.
    static constexpr int kOffloadStageSlots = 8;
    static_assert(kOffloadStageSlots >= 4, "dsv41_borrow_slots needs at least 4 experts per bank");
    std::array<OffloadRank, dsv41_graph_detail::kMaxRanks> offload_{};
    // Wave-22V: --prefill-borrow (prefill misses may also stage into a free attention buffer, a third bank),
    // the opt-in raw-GGUF Balanced decode misses (output differs from the repacked path: off by default), and the
    // .xeh profile (model hash, the profile that ordered Tier 0, this run's routed hits, where to save them).
    bool prefill_borrow_ = env_flag("B70_DSV41_PREFILL_BORROW", true);
    bool offload_raw_miss_ = env_flag("B70_DSV41_OFFLOAD_RAW_MISS", false);
    // Gate, up and down read in parallel. All pageable H2D copies use a
    // per-rank lock and wait before the corresponding bounce span is reused.
#if defined(B70_DSV41_HAS_EXPERT_TIER)
    bool tier2_slice_par_ = true;
    bool tier2_split_single_ = env_flag("B70_DSV41_TIER2_SPLIT_SINGLE", false);
    // Wave-24E: pinned pool bounce buffers, so slice copies are queued without a host wait and slice i + 1 is read
    // while slice i is copied (the pool's double-slot wait_slot protocol). Same bytes in the same banks: 0-ULP. Off
    // until a GPU A/B (NEO 26.44 pageable rule does not apply to USM host memory).
    bool tier2_pinned_ = env_flag("B70_DSV41_TIER2_PINNED", false);
#else
    bool tier2_slice_par_ = false;
#endif
    // Retain the measured BCS-to-compute visibility mitigation (8631b434cd): all ten barrier workers
    // matched the reference trace. Stale expert bytes were never observed directly. Later divergences
    // localized to host router packets, addressed separately by the pinned kernel store in read_route_packet.
    // See notes/2026-12-19-dsv41-offload-stage-visibility.md. Diagnostics only:
    // B70_DSV41_STAGE_ENGINE=nodep restores the host wait alone, =compute stages on the compute queue.
    int stage_engine_ = [] {
        const char* v = std::getenv("B70_DSV41_STAGE_ENGINE");
        if (!v || !*v || std::strcmp(v, "dep") == 0) return 2;
        if (std::strcmp(v, "nodep") == 0) return 0;
        if (std::strcmp(v, "compute") == 0) return 1;
        throw std::invalid_argument("DeepSeek41: B70_DSV41_STAGE_ENGINE must be dep, nodep or compute");
    }();
    uint64_t xeh_model_hash_ = 0;
    std::string xeh_save_path_;
    bool xeh_save_lenient_ = false;
#if defined(B70_DSV41_HAS_EXPERT_TIER)
    std::optional<dsv41_tier::XehProfile> xeh_loaded_, xeh_observed_;
#endif

    std::unique_ptr<dsv41_ep::Dsv41Ep6Comm> ep_comm;
    std::unique_ptr<dsv41_ep::Dsv41EpComm> epn_comm_;
    // Declared after ep_comm so it is destroyed first; release_device_state() frees it before anything else.
    std::unique_ptr<DeepSeek41DsparkDrafter> dspark;

    // =================================================================================================================
    // Configuration
    // =================================================================================================================
    void validate_and_plan(const GGUFFile& g, size_t n_cards, bool use_q8_kv) {
        using namespace dsv41_graph_detail;
        const std::string p = "deepseek41.";
        if (cfg.arch != "deepseek41") throw std::invalid_argument("DeepSeek41: architecture is " + cfg.arch);
        if (n_cards < 1 || n_cards > size_t(kMaxRanks))
            throw std::invalid_argument("DeepSeek41 runs on 1..8 cards (--cards 0,1,...), got " +
                                        std::to_string(n_cards));
        if (use_q8_kv) throw std::invalid_argument("DeepSeek41 requires FP16 KV (no --kv q8_0)");
        if (cfg.n_layers != kLayers || cfg.nextn_predict_layers != 0 || cfg.n_embd != kEmbd ||
            cfg.n_heads != kHeads || cfg.head_dim != kHeadDim || cfg.rope_dim != kRope || cfg.vocab_size != kVocab ||
            cfg.expert_count != kExperts || cfg.expert_used_count != kTopK || cfg.expert_ff_len != kFf ||
            cfg.expert_shared_ff_len != kFf || cfg.hc_mult != kHc || cfg.indexer_n_head != kIdxHeads ||
            cfg.indexer_head_dim != kIdxDim || cfg.indexer_top_k != kTopKRows ||
            cfg.compress_ratios.size() < size_t(kLayers))
            throw std::invalid_argument("DeepSeek41: geometry differs from DeepSeek-V4.1-Flash (40 x 5120, 64 x 512 "
                                        "heads, 384 x 6 experts of 2304, HC 4, indexer 32 x 128 top 512)");
        const auto want_i = [&](const char* key, int64_t v) {
            if (meta_int(g, p + key) != v)
                throw std::invalid_argument(std::string("DeepSeek41: ") + p + key + " = " +
                                            std::to_string(meta_int(g, p + key)) + ", expected " + std::to_string(v));
        };
        want_i("attention.q_lora_rank", kQLora);
        want_i("attention.head_count_kv", 1);
        want_i("attention.value_length", kHeadDim);
        want_i("attention.sliding_window", kSwa);
        want_i("attention.output_group_count", kOGroups);
        want_i("attention.output_lora_rank", kOLora);
        want_i("expert_gating_func", 4);          // sqrt(softplus(logits))
        want_i("expert_weights_norm", 1);
        want_i("expert_shared_count", 1);
        want_i("attention.indexer.candidate_source_layer", kCandSource);
        want_i("attention.indexer.candidate_top_k_blocks", kCandTopKBlocks);
        want_i("attention.indexer.candidate_block_size", kCandBlock);
        want_i("embedding_length_per_layer_input", kEngramWidth);
        want_i("rope.scaling.original_context_length", 65536);
        const auto want_f = [&](const char* key, double v) {
            const double got = meta_float(g, p + key);
            if (!(std::abs(got - v) <= 1e-6 * std::abs(v)))
                throw std::invalid_argument(std::string("DeepSeek41: ") + p + key + " = " + std::to_string(got) +
                                            ", the attention kernels assume " + std::to_string(v));
        };
        want_f("rope.freq_base", 10000.0);
        want_f("attention.compress_rope_freq_base", 160000.0);
        want_f("rope.scaling.factor", 16.0);
        want_f("rope.scaling.yarn_beta_fast", 32.0);
        want_f("rope.scaling.yarn_beta_slow", 1.0);
        rms_eps = cfg.rms_eps;
        weights_scale = cfg.expert_weights_scale;
        hc_eps = static_cast<float>(meta_float(g, p + "hyper_connection.epsilon"));
        hc_iters = static_cast<int>(meta_int(g, p + "hyper_connection.sinkhorn_iterations"));
        if (!(rms_eps > 0.0f) || !std::isfinite(rms_eps) || !(hc_eps > 0.0f) || !std::isfinite(hc_eps) ||
            hc_iters < 1 || hc_iters > 1000 || !(weights_scale > 0.0f) || !std::isfinite(weights_scale))
            throw std::invalid_argument("DeepSeek41: invalid RMS / HC epsilon, Sinkhorn iterations or weight scale");
        if (meta_ints(g, p + "attention.kv_source_layers") != std::vector<int64_t>{2, 8, 14, 20} ||
            meta_ints(g, p + "attention.indexer.source_layers") != std::vector<int64_t>{2, 8, 14, 20, 24, 28, 32, 36} ||
            meta_ints(g, p + "ple.layers") != std::vector<int64_t>{1, 14})
            throw std::invalid_argument("DeepSeek41: KV / indexer source or Engram layers differ from the EP "
                                        "placement (KV 2/8/14/20, indexer 2..36 step, Engram 1/14)");

        // llama_model_deepseek41::load_arch_hparams: each compressed block reads the latest source at or before it.
        const auto kv_list = meta_ints(g, p + "attention.kv_source_layers");
        const auto idx_list = meta_ints(g, p + "attention.indexer.source_layers");
        const auto has = [](const std::vector<int64_t>& v, int il) { return std::find(v.begin(), v.end(), il) != v.end(); };
        blocks.assign(kLayers, Block{});
        int last_kv = -1, last_idx = -1;
        for (int il = 0; il < kLayers; ++il) {
            Block& b = blocks[il];
            b.il = il;
            b.owner = -1;   // apply_placement() once the cards are known
            b.ratio = cfg.compress_ratios[il];
            b.kv_source = has(kv_list, il);
            b.topk_source = has(idx_list, il);
            b.cand_source = il == kCandSource;
            if ((b.kv_source || b.topk_source) && b.ratio == 0)
                throw std::invalid_argument("DeepSeek41: source block " + std::to_string(il) + " has ratio 0");
            last_kv = b.kv_source ? il : last_kv;
            last_idx = b.topk_source ? il : last_idx;
            if (b.ratio == 0) continue;
            if (b.ratio > 2 || last_kv < 0 || last_idx < last_kv || cfg.compress_ratios[last_kv] != b.ratio ||
                cfg.compress_ratios[last_idx] != b.ratio)
                throw std::invalid_argument("DeepSeek41: block " + std::to_string(il) +
                                            " has a ratio without a matching KV / indexer source");
            b.kv_src = last_kv;
            b.topk_src = last_idx;
        }
        const Block& c = blocks[kCandSource];
        if (!c.kv_source || !c.topk_source || c.ratio != 1)
            throw std::invalid_argument("DeepSeek41: candidate source 20 must be a ratio-1 KV and indexer source");
        for (int il = kCandSource + 1; il < kLayers; ++il)
            if (blocks[il].topk_source && blocks[il].ratio != c.ratio)
                throw std::invalid_argument("DeepSeek41: candidate consumers must share source 20's ratio");
        blocks[1].engram = 0;
        blocks[14].engram = 1;
    }

    // Wave-22U: block owners, the head / embedding / source-20 ranks and the mirror slots from ep_plan_. Card
    // locality: every source a block reads is on its own card, except source 20, read through its mirrors.
    void apply_placement() {
        using namespace dsv41_graph_detail;
        std::string err;
        if (!ep_plan_.validate(&err)) throw std::invalid_argument("DeepSeek41: invalid EP placement: " + err);
        n_ranks_ = ep_plan_.n_ranks;
        if (devs.size() != size_t(n_ranks_))
            throw std::logic_error("DeepSeek41: placement rank count differs from the cards");
        head_rank_ = ep_plan_.lm_head_owner;
        embd_rank_ = embed_host_ ? 0 : ep_plan_.embd_owner;
        kv20_rank_ = ep_plan_.kv_source20_owner();
        mirror_ranks_ = ep_plan_.kv_mirror_ranks();
        mirror_slot_of_rank_.fill(-1);
        for (size_t i = 0; i < mirror_ranks_.size(); ++i) mirror_slot_of_rank_[size_t(mirror_ranks_[i])] = int(i);
        for (Block& b : blocks) b.owner = ep_plan_.block_owner_of(b.il);
        for (const Block& b : blocks) {
            if (b.ratio == 0) continue;
            const int kv_owner = blocks[size_t(b.kv_src)].owner;
            const bool mirror_ok = b.kv_src == kCandSource && ep_plan_.is_kv_mirror(b.owner);
            if ((kv_owner != b.owner && !mirror_ok) || blocks[size_t(b.topk_src)].owner != b.owner)
                throw std::invalid_argument("DeepSeek41: block " + std::to_string(b.il) +
                                            " reads a KV or top-k source on another card");
        }
        // The head reads block 39's streams and the drafter block 37..39's taps on the same card. The verify path
        // reads the head rank as the last card (decode_step_mtp).
        for (int il = kTapLayer0; il < kLayers; ++il)
            if (blocks[size_t(il)].owner != head_rank_)
                throw std::invalid_argument("DeepSeek41: the head and taps must share block " + std::to_string(il) +
                                            "'s card");
        if (head_rank_ != n_ranks_ - 1) throw std::logic_error("DeepSeek41: the head must be on the last card");
    }

    // =================================================================================================================
    // Weights. One loader for the preflight byte plan (d == nullptr: count only) and the upload.
    // =================================================================================================================
    // Rank zero completes each generation while the other ranks are parked.
    // Cancellation also covers failure to start all six workers.
    struct LoadBarrier {
        std::mutex mutex;
        std::condition_variable cv;
        int arrived = 0, generation = 0;
        int n = dsv41_graph_detail::kRanks;   // Wave-22U: workers per generation (one per card)
        bool cancelled = false;

        void cancel() {
            std::lock_guard lock(mutex);
            cancelled = true;
            cv.notify_all();
        }

        template<class Complete>
        bool finish(int rank, Complete&& complete) {
            std::unique_lock lock(mutex);
            if (cancelled) return false;
            const int gen = generation;
            if (++arrived == n) cv.notify_all();
            if (rank == 0) {
                cv.wait(lock, [&] { return cancelled || arrived == n; });
                if (cancelled) return false;
                complete();
                arrived = 0;
                ++generation;
                cv.notify_all();
            } else {
                cv.wait(lock, [&] { return cancelled || generation != gen; });
            }
            return !cancelled;
        }
    };

    struct Loader {
        DeviceContext* d = nullptr;
        std::vector<uint8_t>* stage = nullptr;
        LoadBarrier* barrier = nullptr;
        std::atomic<bool>* q6k_v6_scales_ok = nullptr;
        size_t bytes = 0;
        size_t ex_bytes = 0;   // Wave-22U: the routed-expert part of bytes (preflight offload split)

        void read_staged(const TensorInfo& t, size_t src_off, uint8_t* buf, size_t nbytes) {
            if (src_off > t.nbytes || nbytes > t.nbytes - src_off)
                throw std::invalid_argument("DeepSeek41: invalid upload range for " + t.name);
            const size_t base_off = (t.file_ptr && t.file_ptr->data && t.host_ptr && t.host_ptr >= t.file_ptr->data)
                                        ? size_t(t.host_ptr - t.file_ptr->data)
                                        : SIZE_MAX;
            if (barrier && t.file_ptr && base_off <= t.file_ptr->size && src_off <= t.file_ptr->size - base_off &&
                nbytes <= t.file_ptr->size - base_off - src_off) {
                t.file_ptr->read_at(buf, nbytes, base_off + src_off);
            } else {
                std::memcpy(buf, t.host_ptr + src_off, nbytes);
                if (!barrier && t.file_ptr) t.file_ptr->release_pages(t.host_ptr + src_off, nbytes);
            }
        }

        // Offsets and nbytes are in stored bytes. Only f32() (widen_bf16_to_f32 = true, a 2 * nbytes FP32
        // destination) widens BF16, backwards in the same buffer so unread halfwords survive each FP32 write.
        // upload / dense / expert_slice copy the stored bytes verbatim: a Stage-3 GGML_BF16 projection's DevWeight
        // holds exactly t.nbytes BF16 bytes, so widening there would write past the end of the device buffer.
        void read_upload_bytes(const TensorInfo& t, size_t src_off, uint8_t* dst, size_t nbytes,
                               bool widen_bf16_to_f32 = false) {
            if (widen_bf16_to_f32 && t.type != GGML_BF16)
                throw std::logic_error("DeepSeek41: BF16 widening requested for non-BF16 " + t.name);
            const bool widen = widen_bf16_to_f32;
            if (widen && (nbytes & 1u)) throw std::invalid_argument("DeepSeek41: odd BF16 size for " + t.name);
            const bool check_q6k = q6k_v6_scales_ok && t.type == GGML_Q6_K && (src_off % 210u) == 0u;
            const size_t step = check_q6k ? std::max<size_t>(210u, (stage->size() / 210u) * 210u)
                                          : (stage->size() / (widen ? 2 : 1));
            uint8_t* buf = stage->data();
            for (size_t off = 0; off < nbytes; off += step) {
                const size_t n = std::min(step, nbytes - off);
                read_staged(t, src_off + off, buf, n);
                if (check_q6k && q6k_v6_scales_ok->load(std::memory_order_relaxed)) {
                    for (size_t bo = 0; bo + 210u <= n; bo += 210u) {
                        const uint16_t d_bits = rd_u16(buf + bo + 208);
                        if ((d_bits & 0x7FFFu) > 0x4BFFu) {
                            const float df = f16_bits_to_f32(d_bits);
                            const auto* sc = reinterpret_cast<const int8_t*>(buf + bo + 192);
                            for (int si = 0; si < 16; ++si) {
                                if (!dsv41_q6k_v6::q6k_v6_scale_ok(df, int(sc[si]))) {
                                    q6k_v6_scales_ok->store(false, std::memory_order_relaxed);
                                    break;
                                }
                            }
                        }
                    }
                }
                if (widen) {
                    for (size_t i = n / 2; i-- > 0;) {
                        const float v = bf16_bits_to_f32(rd_u16(buf + 2 * i));
                        std::memcpy(buf + sizeof(float) * i, &v, sizeof(v));
                    }
                }
                const size_t written = widen ? 2 * n : n;
                d->q.memcpy(dst, buf, written);
                d->q.wait_and_throw();
                dst += written;
            }
        }

        // Only the FP32-native tensor loader requests this conversion; raw
        // Q8_0 projections still use read_upload_bytes unchanged.
        void read_upload_q8_as_f32(const TensorInfo& t, float* dst) {
            using namespace dsv41_weight_upload;
            const size_t step = q8_input_capacity(stage->size());
            if (!step) throw std::invalid_argument("DeepSeek41: Q8_0 FP32 staging buffer too small");
            for (size_t off = 0; off < t.nbytes;) {
                const size_t n = std::min(step, t.nbytes - off);
                read_staged(t, off, stage->data(), n);
                widen_q8_0_inplace(*stage, n, dsv41_engram::half_value);
                const size_t values = n / kQ8StoredBytes * kQ8Values;
                d->q.memcpy(dst, stage->data(), values * sizeof(float));
                d->q.wait_and_throw();
                dst += values;
                off += n;
            }
        }

        DevWeight allocate_weight(const TensorInfo& t, int count) {
            DevWeight w;
            w.type = t.type;
            w.K = int(t.ne[0]);
            w.N = int(t.ne[1]);
            w.n_experts = count;
            w.row_bytes = ggml_row_bytes(t.type, t.ne[0]);
            w.expert_bytes = w.row_bytes * size_t(w.N);
            w.nbytes = size_t(count) * w.expert_bytes;
            if (d && w.nbytes) w.ptr = d->alloc_dev<uint8_t>(w.nbytes);   // an empty Tier-0 bank has no memory
            return w;
        }

        DevWeight upload(const TensorInfo& t, int first, int count) {
            DevWeight w = allocate_weight(t, count);
            read_upload_bytes(t, size_t(first) * w.expert_bytes, w.ptr, w.nbytes);
            return w;
        }

        DevWeight dense(const TensorInfo& t) {
            if (!dsv41_graph_detail::dense_type_ok(t.type))
                throw std::invalid_argument("DeepSeek41: unsupported projection type " +
                                            dsv41_graph_detail::shape_str(t) + " for " + t.name);
            if (ggml_row_bytes(t.type, t.ne[0]) * size_t(t.ne[1]) != t.nbytes)
                throw std::invalid_argument("DeepSeek41: projection size mismatch for " + t.name);
            bytes += t.nbytes;
            if (!d) return allocate_weight(t, 1);   // descriptor only, for the repack plan
            DevWeight w = upload(t, 0, 1);
            if (reinterpret_cast<uintptr_t>(w.ptr) & 63u) throw std::runtime_error("DeepSeek41: unaligned " + t.name);
            return w;
        }
        // Wave-22Y: GPU-resident token_embd.weight supports all 21 embed-lookup types (matching --embed-host).
        DevWeight embed_table(const TensorInfo& t) {
            if (!is_embed_lookup_supported(t.type))
                throw std::invalid_argument("DeepSeek41: unsupported embedding type " +
                                            dsv41_graph_detail::shape_str(t) + " for " + t.name);
            if (ggml_row_bytes(t.type, t.ne[0]) * size_t(t.ne[1]) != t.nbytes)
                throw std::invalid_argument("DeepSeek41: embedding size mismatch for " + t.name);
            bytes += t.nbytes;
            if (!d) return allocate_weight(t, 1);
            DevWeight w = upload(t, 0, 1);
            if (reinterpret_cast<uintptr_t>(w.ptr) & 63u) throw std::runtime_error("DeepSeek41: unaligned " + t.name);
            return w;
        }
        // Experts [first, first + count) of the bank, or with globals the listed global experts in local slot order
        // (EP_PLACE remaps, Wave-22U Tier-0 subsets). count == 0 leaves a descriptor without device memory.
        // Wave-22V: extra_slots more (uninitialized) expert slots follow the loaded ones: the offload's probation
        // cache. Nothing is read for them, and count == 0 with extra slots allocates just those.
        DevWeight expert_slice(const TensorInfo& t, int first, int count, const uint16_t* globals = nullptr,
                               int extra_slots = 0) {
            using namespace dsv41_graph_detail;
            if (!expert_type_ok(t.type))
                throw std::invalid_argument("DeepSeek41: unsupported routed-expert type " + shape_str(t) + " for " +
                                            t.name);
            const size_t expert_bytes = ggml_row_bytes(t.type, t.ne[0]) * size_t(t.ne[1]);
            if (!expert_bytes || expert_bytes * size_t(kExperts) != t.nbytes || (expert_bytes & 3u))
                throw std::invalid_argument("DeepSeek41: routed bank size or alignment mismatch for " + t.name);
            if (count < 0 || count > kExperts || (!globals && (first < 0 || first > kExperts - count)))
                throw std::invalid_argument("DeepSeek41: routed expert range outside the bank for " + t.name);
            if (extra_slots < 0 || extra_slots > kExperts - count)
                throw std::invalid_argument("DeepSeek41: probation slots outside the bank for " + t.name);
            bytes += expert_bytes * size_t(count + extra_slots);
            ex_bytes += expert_bytes * size_t(count + extra_slots);
            if (!d) return {};
            if (!count) return allocate_weight(t, extra_slots);
            bool contiguous = true;
            if (globals)
                for (int i = 0; i < count; ++i) {
                    if (globals[i] >= kExperts)
                        throw std::invalid_argument("DeepSeek41: routed expert id outside the bank for " + t.name);
                    contiguous &= globals[i] == globals[0] + i;
                }
            if (contiguous && !extra_slots) return upload(t, globals ? globals[0] : first, count);
            if (contiguous) {
                DevWeight w = allocate_weight(t, count + extra_slots);
                read_upload_bytes(t, size_t(globals ? globals[0] : first) * w.expert_bytes, w.ptr,
                                  size_t(count) * w.expert_bytes);
                return w;
            }

            // Pack whole experts into the existing pageable stage in local slot order.
            // A consecutive run needs one file read, even when it crosses a former rank boundary.
            const size_t capacity = stage->size() / expert_bytes;
            if (!capacity) throw std::invalid_argument("DeepSeek41: expert exceeds staging buffer for " + t.name);
            DevWeight w = allocate_weight(t, count + extra_slots);
            for (size_t base = 0; base < size_t(count); base += capacity) {
                const size_t end = std::min(base + capacity, size_t(count));
                for (size_t i = base; i < end;) {
                    size_t j = i + 1;
                    while (j < end && globals[j] == globals[j - 1] + 1) ++j;
                    read_staged(t, size_t(globals[i]) * expert_bytes, stage->data() + (i - base) * expert_bytes,
                                (j - i) * expert_bytes);
                    i = j;
                }
                d->q.memcpy(w.ptr + base * expert_bytes, stage->data(), (end - base) * expert_bytes);
                d->q.wait_and_throw();
            }
            return w;
        }
        // Count the widened device bytes in preflight, even for BF16 or Q8_0 sources.
        float* f32(const TensorInfo& t, bool allow_q8 = false) {
            using namespace dsv41_weight_upload;
            const bool expand_q8 = allow_q8 && t.type == GGML_Q8_0;
            if (t.type != GGML_F32 && t.type != GGML_BF16 && !expand_q8)
                throw std::invalid_argument("DeepSeek41: expected F32/BF16" +
                                            std::string(allow_q8 ? "/Q8_0" : "") + " for " + t.name + ", got " +
                                            dsv41_graph_detail::shape_str(t));
            const size_t n = size_t(t.ne[0]) * t.ne[1] * t.ne[2] * t.ne[3];
            const size_t stored = expand_q8 ? n / kQ8Values * kQ8StoredBytes
                                            : n * (t.type == GGML_F32 ? sizeof(float) : sizeof(uint16_t));
            if ((expand_q8 && (t.ne[0] % kQ8Values || n % kQ8Values)) || t.nbytes != stored)
                throw std::invalid_argument("DeepSeek41: float tensor size mismatch for " + t.name);
            bytes += n * sizeof(float);
            if (!d) return nullptr;
            float* ptr = d->alloc_dev<float>(n);
            if (expand_q8) read_upload_q8_as_f32(t, ptr);
            else read_upload_bytes(t, 0, reinterpret_cast<uint8_t*>(ptr), t.nbytes, t.type == GGML_BF16);
            return ptr;
        }
    };

    static void load_block(const GGUFFile& g, Block& b, Loader& L) {
        using namespace dsv41_graph_detail;
        const std::string p = "blk." + std::to_string(b.il) + ".";
        const auto T = [&](const char* name, std::initializer_list<int64_t> shape) -> const TensorInfo& {
            return tensor(g, p + name, shape);
        };
        b.attn_norm = L.f32(T("attn_norm.weight", {kEmbd}));
        b.attn_sinks = L.f32(T("attn_sinks.weight", {kHeads}));
        b.wq_a = L.dense(T("attn_q_a.weight", {kEmbd, kQLora}));
        b.q_a_norm = L.f32(T("attn_q_a_norm.weight", {kQLora}));
        b.wq_b = L.dense(T("attn_q_b.weight", {kQLora, kQDim}));
        b.wkv = L.dense(T("attn_kv.weight", {kEmbd, kHeadDim}));
        b.kv_norm = L.f32(T("attn_kv_a_norm.weight", {kHeadDim}));
        // attn_output_a runs as eight contiguous [4096 -> 1024] groups: every group start must stay 4-byte aligned.
        const TensorInfo& wo_a = T("attn_output_a.weight", {kOGroupIn, kOCat});
        if ((size_t(kOLora) * ggml_row_bytes(wo_a.type, kOGroupIn)) & 3u)
            throw std::invalid_argument("DeepSeek41: attn_output_a group offset is not 4-byte aligned: " + wo_a.name);
        b.wo_a = L.dense(wo_a);
        b.wo_b = L.dense(T("attn_output_b.weight", {kOCat, kEmbd}));
        b.hc_attn_fn = L.f32(T("hc_attn_fn.weight", {kStream, kMix}), true);
        b.hc_attn_base = L.f32(T("hc_attn_base.weight", {kMix}));
        b.hc_attn_scale = L.f32(T("hc_attn_scale.weight", {3}));
        b.hc_ffn_fn = L.f32(T("hc_ffn_fn.weight", {kStream, kMix}), true);
        b.hc_ffn_base = L.f32(T("hc_ffn_base.weight", {kMix}));
        b.hc_ffn_scale = L.f32(T("hc_ffn_scale.weight", {3}));
        b.ffn_norm = L.f32(T("ffn_norm.weight", {kEmbd}));
        const TensorInfo& router = T("ffn_gate_inp.weight", {kEmbd, kExperts});
        if (router.type != GGML_F32) throw std::invalid_argument("DeepSeek41: router must be F32: " + router.name);
        b.router = L.f32(router);
        b.exp_probs_b = L.f32(T("exp_probs_b.bias", {kExperts}));
        b.sh_gate = L.dense(T("ffn_gate_shexp.weight", {kEmbd, kFf}));
        b.sh_up = L.dense(T("ffn_up_shexp.weight", {kEmbd, kFf}));
        b.sh_down = L.dense(T("ffn_down_shexp.weight", {kFf, kEmbd}));
        if (b.kv_source) {
            b.comp_kv = L.f32(T("attn_compressor_kv.weight", {kEmbd, kHeadDim}), true);
            b.comp_norm = L.f32(T("attn_compressor_norm.weight", {kHeadDim}));
            if (b.ratio > 1) b.comp_gate = L.f32(T("attn_compressor_gate.weight", {kEmbd, kHeadDim}), true);
            b.idx_attn_k = L.f32(T("indexer.attn_k.weight", {kHeadDim, kIdxDim}), true);
            b.idx_k_norm = L.f32(T("indexer.k_norm.weight", {kIdxDim}));
        }
        if (b.topk_source) {
            b.idx_q_b = L.f32(T("indexer.attn_q_b.weight", {kQLora, kIdxQ}), true);
            b.idx_proj = L.f32(T("indexer.proj.weight", {kEmbd, kIdxHeads}), true);
        }
        if (b.engram >= 0) {
            b.engram_kv = L.dense(T("engram_kv.weight", {kEngramIn, kEngramOut}));
            const TensorInfo& gate = T("engram_gate.weight", {kEmbd, kHc});
            if (gate.type != GGML_F32) throw std::invalid_argument("DeepSeek41: engram_gate must be F32");
            b.engram_gate = L.f32(gate);
        }
    }

    static long long check_load_memory(int il, int rank) {
        const long long avail = dsv41_graph_detail::mem_available_mib();
        static const long long floor_mib = env_int("B70_DSV41_MIN_MEMAVAIL_MB", 1024);
#if defined(__linux__)
        if (avail < 0) throw std::runtime_error("DeepSeek41: failed to read MemAvailable during upload");
#endif
        if (avail >= 0 && avail < floor_mib)
            throw std::runtime_error("DeepSeek41: host MemAvailable " + std::to_string(avail) + " MiB fell below " +
                                     std::to_string(floor_mib) + " MiB while loading " +
                                     (il < 0 ? "I/O weights" : "block " + std::to_string(il)) +
                                     " on rank " + std::to_string(rank));
        return avail;
    }

    const dsv41_ep::Ep6BlockPlacement* placement_for(int il) const {
        return ep_place_active_ && !placements_[il].is_identity ? &placements_[il] : nullptr;
    }

    // Everything rank r loads, in load order (also the preflight plan).
    void load_card(const GGUFFile& g, int r, Loader& L, std::vector<Block>& bl,
                   std::vector<std::array<ExpertBank, dsv41_graph_detail::kMaxRanks>>& ex) {
        using namespace dsv41_graph_detail;
        const auto io = [&](const char* name, std::initializer_list<int64_t> shape) -> const TensorInfo& {
            return tensor(g, name, shape);
        };
        if (embed_host_ && r == 0) {
            // --embed-host: the table stays in an owned MappedFile fd (the GGUFFile loader unmaps when construct()
            // returns); embed() and DSpark read raw rows via pread without keeping mmap pages resident.
            const TensorInfo& emb = io("token_embd.weight", {kEmbd, kVocab});
            require_embed_lookup_supported("token_embd.weight", emb.type);
            if (ggml_row_bytes(emb.type, kEmbd) * size_t(kVocab) != emb.nbytes ||
                !emb.file_ptr || !emb.host_ptr || !emb.file_ptr->data || emb.host_ptr < emb.file_ptr->data)
                throw std::invalid_argument("DeepSeek41: --embed-host needs a file-backed token_embd.weight");
            const uint64_t base = uint64_t(emb.host_ptr - emb.file_ptr->data);
            if (L.d) {
                if (!tok_embd_host_file_) {
                    auto mf = std::make_unique<MappedFile>(emb.file_ptr->path);
                    if (base > mf->size || emb.nbytes > mf->size - base)
                        throw std::invalid_argument("DeepSeek41: --embed-host file shrank before table open");
                    mf->release_pages(mf->data + base, emb.nbytes);
                    tok_embd_host_file_ = std::move(mf);
                }
                tok_embd_host_ = emb;
                tok_embd_host_.file_ptr = tok_embd_host_file_.get();
                tok_embd_host_.host_ptr = tok_embd_host_file_->data + base;
            } else {
                tok_embd_host_ = emb;
            }
            tok_embd = DevWeight{};
            tok_embd.type = emb.type;
            tok_embd.K = kEmbd;
            tok_embd.N = kVocab;
            tok_embd.n_experts = 1;
            tok_embd.row_bytes = ggml_row_bytes(emb.type, kEmbd);
            tok_embd.expert_bytes = tok_embd.nbytes = emb.nbytes;
        } else if (!embed_host_ && r == embd_rank_) {
            const TensorInfo& emb = io("token_embd.weight", {kEmbd, kVocab});
            // Both the target and DSpark look up raw GGUF rows. Keep this
            // table outside the dense XMX visitor and its scratch plan.
            require_embed_lookup_supported("token_embd.weight", emb.type);
            const DevWeight w = L.embed_table(emb);
            if (L.d) tok_embd = w;
        }
        if (r == head_rank_) {
            float* n = L.f32(io("output_norm.weight", {kEmbd}));
            output_w = L.dense(io("output.weight", {kEmbd, kVocab}));
            if (L.d) output_norm = n;
        }
        if (L.barrier && !L.barrier->finish(r, [&] {
                for (const char* name : {"token_embd.weight", "output_norm.weight", "output.weight"}) {
                    const auto& t = g.require(name);
                    if (t.file_ptr) t.file_ptr->release_pages(t.host_ptr, t.nbytes);
                }
                check_load_memory(-1, r);
            })) return;
        const double t0 = now_s();
        const OffloadRank& off = offload_[size_t(r)];
        for (int il = 0; il < kLayers; ++il) {
            const std::string p = "blk." + std::to_string(il) + ".";
            ExpertBank& e = ex[il][r];
            const auto* place = placement_for(il);
            // EP6: experts [64 r, 64 r + 64) or the EP_PLACE remap. Wave-22U: the plan's range, or only the Tier-0
            // experts of an offloading rank (compact, in local order).
            int first = ep_plan_.target_exp_offset[size_t(r)], count = ep_plan_.target_experts(r);
            const uint16_t* globals = place ? place->global_of[r].data() : nullptr;
            int extra = 0;   // Wave-22V probation slots after the Tier-0 experts
            if (off.active) {
                count = int(off.tier0_globals[size_t(il)].size());
                globals = count ? off.tier0_globals[size_t(il)].data() : nullptr;
                first = count ? globals[0] : first;
                extra = off.prob_slots[size_t(il)];
            }
            e.gate = L.expert_slice(tensor(g, p + "ffn_gate_exps.weight", {kEmbd, kFf, kExperts}), first, count,
                                    globals, extra);
            e.up = L.expert_slice(tensor(g, p + "ffn_up_exps.weight", {kEmbd, kFf, kExperts}), first, count, globals,
                                  extra);
            e.down = L.expert_slice(tensor(g, p + "ffn_down_exps.weight", {kFf, kEmbd, kExperts}), first, count,
                                    globals, extra);
            if (bl[il].owner == r) load_block(g, bl[il], L);
            if (!L.d) continue;
            if (L.barrier) {
                if (!L.barrier->finish(r, [&] {
                    // Each expert bank has six readers. Release its full file
                    // range only once, after every worker's last waited copy.
                    for (const auto& [name, t] : g.tensors)
                        if (name.starts_with(p) && t.file_ptr) t.file_ptr->release_pages(t.host_ptr, t.nbytes);
                    check_load_memory(il, r);
                })) return;
            } else {
                check_load_memory(il, r);
            }
            if (trace)
                std::fprintf(stderr, "[DeepSeek41] rank %d block %2d: gate %s up %s down %s%s | %.2f GiB | "
                             "MemAvailable %lld MiB\n", r, il, type_name(e.gate.type), type_name(e.up.type),
                             type_name(e.down.type), bl[il].owner == r ? " + owner weights" : "",
                             double(L.bytes) / double(1ull << 30), mem_available_mib());
        }
        if (L.d)
            std::fprintf(stderr, "[DeepSeek41] rank %d (card %d, %s): %.3f GiB weights in %.1f s | MemAvailable %lld MiB\n",
                         r, L.d->card_idx, L.d->pci_bdf.c_str(), double(L.bytes) / double(1ull << 30), now_s() - t0,
                         mem_available_mib());
    }

    static constexpr size_t kStageBytes = size_t{16} << 20;

    void load_parallel(const GGUFFile& g) {
        using namespace dsv41_graph_detail;
        LoadBarrier barrier;
        barrier.n = n_ranks_;
        // Keep staging alive even if submission or a wait fails, until every
        // worker has exited and the caller has drained all six queues.
        std::array<std::vector<uint8_t>, kMaxRanks> stages;
        std::array<std::thread, kMaxRanks> workers;
        std::array<std::exception_ptr, kMaxRanks> errors{};
        std::exception_ptr failure;
        try {
            for (int r = 0; r < n_ranks_; ++r) {
                workers[r] = std::thread([&, r] {
                    try {
                        // Only worker r mutates devs[r] (including allocs and
                        // total_vram_bytes), experts[*][r] and its owned blocks.
                        stages[r].resize(kStageBytes);
                        Loader loader{&devs[r], &stages[r], &barrier, &q6k_v6_scales_ok_};
                        load_card(g, r, loader, blocks, experts);
                    } catch (...) {
                        errors[r] = std::current_exception();
                        barrier.cancel();
                    }
                });
            }
        } catch (...) {
            failure = std::current_exception();
            barrier.cancel();
        }
        for (auto& worker : workers)
            if (worker.joinable()) worker.join();
        for (const auto& error : errors)
            if (!failure && error) failure = error;
        for (auto& d : devs) {
            try { d.q.wait_and_throw(); }
            catch (...) { if (!failure) failure = std::current_exception(); }
        }
        if (failure) std::rethrow_exception(failure);
        for (const auto& d : devs) check_reserve(d, "after its weights");
    }

    // Drain before changing layouts. Once workers start, any failure can leave a mixture of layouts, even
    // if only thread creation failed. Join and drain all ranks before propagating the first error.
    template <class Convert>
    void convert_xmx_ranks(bool& layout_valid, Convert convert) {
        using namespace dsv41_graph_detail;
        for (auto& d : devs) d.q.wait_and_throw();
        layout_valid = false;
        std::array<std::thread, kMaxRanks> workers;
        std::array<std::exception_ptr, kMaxRanks> errors{};
        std::exception_ptr failure;
        try {
            for (int r = 0; r < n_ranks_; ++r) {
                workers[size_t(r)] = std::thread([&, r] {
                    try {
                        convert(r, devs[size_t(r)]);
                    } catch (...) {
                        errors[size_t(r)] = std::current_exception();
                    }
                });
            }
        } catch (...) {
            failure = std::current_exception();
        }
        for (auto& worker : workers)
            if (worker.joinable()) worker.join();
        for (const auto& error : errors)
            if (!failure && error) failure = error;
        for (auto& d : devs) {
            try { d.q.wait_and_throw(); }
            catch (...) { if (!failure) failure = std::current_exception(); }
        }
        if (failure) {
            state_valid = false;   // layout_valid stays false: no chunk or reset() runs on a mixed layout
            hc.invalidate();
            last_lcp_snapshot_len_ = 0;
            hc.last_prompt_snapshot_len = 0;
            std::rethrow_exception(failure);
        }
        layout_valid = true;
    }

    // Wave-25R: every MXFP4 tensor of the bank can be striped. Combined with dsv41_mxfp4_bank_striped (issue #611):
    // all-MXFP4 and symmetric DPAS IQ + MXFP4 down stripe; non-DPAS gate/up + MXFP4 down stay raw.
    static bool can_stripe_mxfp4(const ExpertBank& e) {
        static_assert(dsv41_graph_detail::dsv41_is_dpas_quant_type_id(GGML_IQ1_S) &&
                      dsv41_graph_detail::dsv41_is_dpas_quant_type_id(GGML_IQ1_M) &&
                      dsv41_graph_detail::dsv41_is_dpas_quant_type_id(GGML_IQ2_XXS) &&
                      dsv41_graph_detail::dsv41_is_dpas_quant_type_id(GGML_IQ2_XS) &&
                      dsv41_graph_detail::dsv41_is_dpas_quant_type_id(GGML_IQ2_S) &&
                      dsv41_graph_detail::dsv41_is_dpas_quant_type_id(GGML_IQ3_XXS) &&
                      dsv41_graph_detail::dsv41_is_dpas_quant_type_id(GGML_IQ3_S) &&
                      !dsv41_graph_detail::dsv41_is_dpas_quant_type_id(GGML_MXFP4) &&
                      !dsv41_graph_detail::dsv41_is_dpas_quant_type_id(GGML_Q4_K) &&
                      static_cast<uint32_t>(GGML_MXFP4) == 39u);
        bool any = false;
        for (const DevWeight* w : {&e.gate, &e.up, &e.down}) {
            if (w->type != GGML_MXFP4) continue;
            any = true;
            if (!dsv41_mxfp4_moe::mxfp4_striped_eligible(w->ptr, w->N, w->K) ||
                w->expert_bytes != size_t(w->N) * dsv41_mxfp4::row_bytes(w->K))
                return false;
        }
        return any;
    }

    // Balanced XMX routed MoE: repack (want_packed) or unpack every I-quant routed bank in place, the six cards in
    // parallel. Wave-25R: MXFP4 tensors are striped with them (B70_DSV41_MXFP4_STRIPED=0 keeps them raw).
    // Called by set_quality_mode on an empty sequence only. Every bank must be servable packed: I-quant gate
    // and up of one type (down either I-quant or a fallback type such as block 0's Q2_K), or no I-quant tensor at all.
    // A failed conversion leaves banks in either layout: the layout stays unknown (check_chunk / reset() refuse)
    // and the sequence state invalid.
    bool sync_moe_xmx_layout(bool want_packed) {
        using namespace dsv41_graph_detail;
        if (want_packed == moe_xmx_packed_) return true;
        if (!moe_layout_valid_)
            throw std::runtime_error("DeepSeek41: routed-expert layout is unknown after a failed XMX repack");
        for (int il = 0; il < kLayers; ++il)
            for (int r = 0; r < n_ranks_; ++r) {
                const ExpertBank& e = experts[size_t(il)][size_t(r)];
                const bool g = dsv41_moe_dpas::is_dsv41_dpas_type(e.gate.type);
                const bool u = dsv41_moe_dpas::is_dsv41_dpas_type(e.up.type);
                const bool dn = dsv41_moe_dpas::is_dsv41_dpas_type(e.down.type);
                if (g ? (e.up.type != e.gate.type) : (u || dn))
                    throw std::invalid_argument(
                        "DeepSeek41: block " + std::to_string(il) + " routed bank (gate " + type_name(e.gate.type) +
                        ", up " + type_name(e.up.type) + ", down " + type_name(e.down.type) +
                        ") cannot run the XMX routed MoE; set B70_DSV41_BALANCED_MOE_DPAS=0");
            }
        const double t0 = now_s();
        convert_xmx_ranks(moe_layout_valid_, [&](int r, DeviceContext& dev) {
            // Worker r touches only devs[r], experts[*][r] and offload_[r].
            auto& q = dev.q;
            OffloadRank& off = offload_[size_t(r)];
            for (int il = 0; il < kLayers; ++il) {
                ExpertBank& e = experts[size_t(il)][size_t(r)];
                // Wave-22V: an offloading rank converts only its Tier-0 experts [0, n_tier0); its probation slots
                // (after them, still counted in n_experts) hold the old layout and are dropped first.
                int n_convert = e.gate.n_experts;
                if (off.active) {
                    n_convert = int(off.tier0_globals[size_t(il)].size());
#if defined(B70_DSV41_HAS_EXPERT_TIER)
                    if (auto& lfu = off.lfu[size_t(il)])
                        for (int s = 0; s < off.prob_slots[size_t(il)]; ++s) lfu->invalidate(size_t(s));
#endif
                }
                // Wave-25R: one layout for all MXFP4 tensors of the bank, also when no Tier-0 expert is converted now:
                // promoted probation slots follow the flag.
                const bool was_striped = e.mxfp4_striped;
                e.mxfp4_striped = dsv41_graph_detail::dsv41_mxfp4_bank_striped(
                    e.gate.type, e.up.type, e.down.type, want_packed, mxfp4_striped_, can_stripe_mxfp4(e));
                for (DevWeight* wp : {&e.gate, &e.up, &e.down}) {
                    if (wp->type == GGML_MXFP4 && wp->n_experts != 0 && n_convert != 0 &&
                        was_striped != e.mxfp4_striped) {
                        const bool done = e.mxfp4_striped
                            ? dsv41_mxfp4_moe::repack_mxfp4_striped_inplace(q, wp->ptr, n_convert, wp->N, wp->K)
                            : dsv41_mxfp4_moe::unpack_mxfp4_striped_inplace(q, wp->ptr, n_convert, wp->N, wp->K);
                        if (!done)
                            throw std::runtime_error("DeepSeek41: MXFP4 striped repack failed at block " +
                                                     std::to_string(il) + " rank " + std::to_string(r));
                    }
                    // Wave-22U: an offloading rank may keep no Tier-0 expert of a block (staged banks are
                    // repacked per batch).
                    if (!dsv41_moe_dpas::is_dsv41_dpas_type(wp->type) || wp->n_experts == 0 || n_convert == 0)
                        continue;
                    const bool ok = want_packed
                        ? dsv41_moe_dpas::repack_dsv41_moe_to_xmx_gpu_inplace(
                              q, wp->type, wp->ptr, n_convert, wp->N, wp->K)
                        : dsv41_moe_dpas::unrepack_dsv41_moe_from_xmx_gpu_inplace(
                              q, wp->type, wp->ptr, n_convert, wp->N, wp->K);
                    if (!ok)
                        throw std::runtime_error(std::string("DeepSeek41: XMX routed-expert ") +
                                                 (want_packed ? "repack" : "unpack") + " failed at block " +
                                                 std::to_string(il) + " rank " + std::to_string(r) +
                                                 " (" + type_name(wp->type) + ")");
                }
            }
            q.wait_and_throw();
        });
        moe_xmx_packed_ = want_packed;
        std::fprintf(stderr, "[DeepSeek41] routed experts %s the XMX layout in %.2f s\n",
                     want_packed ? "repacked to" : "restored from", now_s() - t0);
        return true;
    }

    // Preflight and conversion visit identical submatrices, even before the device pointers exist.
    template <class Blocks, class Visit>
    static void visit_block_units(Blocks& bl, int r, Visit&& visit) {
        using namespace dsv41_graph_detail;
        for (auto& b : bl) {
            if (b.owner != r) continue;
            for (auto* w : {&b.wq_a, &b.wq_b, &b.wkv, &b.wo_b, &b.sh_gate, &b.sh_up, &b.sh_down})
                visit(*w, w->ptr, w->N, true);
            if (b.engram >= 0) visit(b.engram_kv, b.engram_kv.ptr, b.engram_kv.N, true);
            for (int g = 0; g < kOGroups; ++g) {
                auto* base = b.wo_a.ptr;
                visit(b.wo_a, base ? base + size_t(g) * kOLora * b.wo_a.row_bytes : nullptr, kOLora, g + 1 == kOGroups);
            }
        }
    }

    size_t repack_scratch_estimate(int r, bool split_head) const {
        size_t cap = 0;
        visit_block_units(blocks, r, [&](const DevWeight& w, const uint8_t*, int N, bool) {
            if (w.type == GGML_Q8_0) cap = std::max(cap, size_t(N) * w.row_bytes);
        });
        if (r == head_rank_) {
            // A BF16 (Wave-22W) or other raw-in-XMX (Wave-22Y) head is never repacked, so it never needs a packed copy.
            if ((split_head && !dsv41_graph_detail::dense_stays_raw_in_xmx(output_w.type)) || output_w.type == GGML_Q8_0)
                cap = std::max(cap, output_w.nbytes);
            // Max over Q8_0 DSpark dense units only (1214 uses BF16 projections, which never repack).
            if (dspark_header_ && !split_head) {
                for (const auto& t : dspark_header_->tensors) {
                    if (t.type == dsv41_dspark::kGgmlQ8_0 && t.n_dims == 2)
                        cap = std::max(cap, size_t(t.nbytes));
                }
            }
        }
        return cap;
    }

    // The head is last so the raw-DSpark control can retain the work buffer as its packed head.
    template <class Visit>
    void for_each_dense_unit(int r, bool pack_dspark, Visit visit) {
        visit_block_units(blocks, r, visit);
        if (r == head_rank_) {
            if (pack_dspark) dspark->for_each_dense_unit(visit);
            visit(output_w, output_w.ptr, output_w.N, true);
        } else if (pack_dspark) {
            dspark->for_each_tp_head_unit(r, visit);   // Wave-30C: this rank's slice of the drafter's (shared) head
        }
    }

    bool sync_dense_xmx_layout(bool want_packed) {
        using namespace dsv41_graph_detail;
        namespace dpas = dense_kquant_iq4xs_dpas;
        if (!dense_layout_valid_)
            throw std::runtime_error("DeepSeek41: dense-projection layout is unknown after a failed XMX repack");
        if (want_packed == dense_xmx_packed_) return true;

        const bool pack_dspark = dspark && (want_packed ? balanced_dspark_dpas_ : dspark_xmx_packed_);
        // Wave-22W: a raw BF16 head is shared as is (no packed copy, so nothing to reuse as restore scratch).
        // Wave-22Y: so is every other head type that stays raw in the XMX layout.
        const bool split_head = dspark && !pack_dspark && !dense_stays_raw_in_xmx(output_w.type);
        std::array<size_t, kMaxRanks> max_q8_bytes{};
        for (int r = 0; r < n_ranks_; ++r) {
            auto& cap = max_q8_bytes[size_t(r)];
            for_each_dense_unit(r, pack_dspark, [&](const DevWeight& w, const uint8_t* ptr, int N, bool) {
                // Wave-22W Stage 3: raw BF16 units stay in place in both layouts (no repack, no scratch); they need
                // the 64-byte aligned, K % 16 == 0 rows project_dense_bf16's GEMV / XMX kernels read.
                if (w.type == GGML_BF16) {
                    if (!ptr || (uintptr_t(ptr) & 63u) || w.K % 16 != 0)
                        throw std::invalid_argument("DeepSeek41: ineligible BF16 dense projection on rank " +
                                                    std::to_string(r) + "; set B70_DSV41_BALANCED_DENSE_DPAS=0");
                    return;
                }
                // Wave-22Y: the other raw-in-XMX types also stay in place; project_dense sends them to project_rows.
                if (dense_stays_raw_in_xmx(w.type)) {
                    if (!ptr || (uintptr_t(ptr) & 63u))
                        throw std::invalid_argument("DeepSeek41: unaligned raw " + std::string(type_name(w.type)) +
                                                    " dense projection on rank " + std::to_string(r));
                    return;
                }
                const bool q8 = w.type == (want_packed ? GGML_Q8_0 : GGML_Q8_0_P);
                const bool ok = q8
                    ? ptr && !(uintptr_t(ptr) & 63u) && N >= 16 && N % 16 == 0 && w.K >= 256 && w.K % 256 == 0
                    : (w.type == GGML_Q5_K || w.type == GGML_Q6_K) && dpas::is_dense_dpas_eligible(w.type, ptr, N, w.K);
                if (!ok)
                    throw std::invalid_argument("DeepSeek41: ineligible dense projection on rank " + std::to_string(r) +
                                                "; set B70_DSV41_BALANCED_DENSE_DPAS=0");
                // Only the control retains the original GGUF head. Restoring it needs no conversion or scratch.
                if (split_head && &w == &output_w) {
                    if (want_packed) cap = std::max(cap, w.nbytes);
                } else if (q8) {
                    cap = std::max(cap, size_t(N) * w.row_bytes);
                }
            });
        }
        if (want_packed) {
            for (int r = 0; r < n_ranks_; ++r) {
                const auto& d = devs[size_t(r)];
                const size_t need = max_q8_bytes[size_t(r)] + std::max(reserve_bytes(d), size_t{512} << 20);
                const size_t avail = free_bytes(d);
                if (avail < need) {
                    std::fprintf(stderr, "[DeepSeek41] WARN: dense XMX SKIPPED: rank %d has %zu MiB free, needs "
                                 "%zu MiB including reserve; keeping raw dense weights\n", r, avail >> 20, need >> 20);
                    return false;
                }
            }
        }

        const double t0 = now_s();
        convert_xmx_ranks(dense_layout_valid_, [&](int r, DeviceContext& dev) {
            auto& q = dev.q;
            const size_t cap = max_q8_bytes[size_t(r)];
            // On restore the packed target head is disposable. Its allocation was sized for every unit on
            // this rank, so reuse it as scratch without needing additional headroom to return to lossless.
            const bool reuse_head = !want_packed && r == head_rank_ && split_head;
            DenseBuffer tmp = reuse_head ? std::move(packed_head_)
                : DenseBuffer(cap ? sycl::malloc_device<uint8_t>(cap, dev.dev, dev.ctx) : nullptr, DenseBufferFree{&q});
            if (cap && !tmp) throw std::bad_alloc();
            for_each_dense_unit(r, pack_dspark, [&](DevWeight& w, uint8_t* ptr, int N, bool last) {
                // Wave-22W: raw BF16 in both layouts (split_head excludes it). Wave-22Y: every raw-in-XMX type.
                if (dense_stays_raw_in_xmx(w.type)) return;
                const bool separate_head = split_head && &w == &output_w;
                if (separate_head && !want_packed) {
                    w = raw_head_;
                    return;
                }
                const size_t bytes = size_t(N) * w.row_bytes;
                if (w.type == GGML_Q8_0 || w.type == GGML_Q8_0_P) {
                    if (want_packed) launch_repack_q8_0_to_planar(q, ptr, tmp.get(), N, w.K);
                    else launch_unrepack_planar_to_q8_0(q, ptr, tmp.get(), N, w.K);
                    if (!separate_head) q.memcpy(ptr, tmp.get(), bytes);
                    if (last) w.type = want_packed ? GGML_Q8_0_P : GGML_Q8_0;
                } else {
                    if (separate_head) {
                        q.memcpy(tmp.get(), ptr, bytes);
                        ptr = tmp.get();
                    }
                    const bool ok = want_packed
                        ? dpas::repack_dense_to_xmx_gpu_inplace(q, w.type, ptr, N, w.K)
                        : dpas::unrepack_dense_from_xmx_gpu_inplace(q, w.type, ptr, N, w.K);
                    if (!ok) throw std::runtime_error("DeepSeek41: dense XMX conversion failed on rank " +
                                                      std::to_string(r));
                }
                if (separate_head) {
                    packed_head_ = std::move(tmp);
                    packed_head_bytes_ = cap;
                    w.ptr = packed_head_.get();
                }
            });
            q.wait_and_throw();
        });
        if (pack_dspark) {
            dspark->set_untracked_vram(untracked_bytes(size_t(head_rank_)));
            dspark->set_dense_xmx(want_packed, output_w);
            dspark_xmx_packed_ = want_packed;
        } else if (dspark) {
            dspark->set_dense_xmx(false, raw_head_);
            dspark_xmx_packed_ = false;
        }
        dense_xmx_packed_ = want_packed;
        std::fprintf(stderr, "[DeepSeek41] dense projections %s the XMX layout in %.2f s\n",
                     want_packed ? "repacked to" : "restored from", now_s() - t0);
        return true;
    }

    bool free_f32_shadows() noexcept {
        f32_shadows_ready_ = false;
        for (Block& b : blocks) b.router_bf16 = b.idx_q_b_bf16 = b.idx_proj_bf16 = nullptr;
        bool ok = true;
        for (size_t r = 0; r < f32_shadow_.size(); ++r) {
            if (!f32_shadow_[r]) continue;
            try {
                sycl::queue* q = f32_shadow_[r].get_deleter().q;
                q->wait();
                sycl::free(f32_shadow_[r].get(), *q);
                (void)f32_shadow_[r].release();
                f32_shadow_bytes_[r] = 0;
            } catch (...) {
                // Retain ownership and accounting when queue drain or free fails; fail closed.
                f32_shadows_valid_ = false;
                state_valid = false;
                ok = false;
            }
        }
        return ok;
    }

    // Wave-28I: called by set_quality_mode for Balanced / Speed. The FP32 weights stay as they are. Short VRAM or a
    // failed allocation only skips the shadows.
    void build_f32_shadows() {
#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)
        using namespace dsv41_graph_detail;
        namespace ff = dsv41_f32_fast;
        if (!f32_fast_ || !f32_dpas_ || f32_shadows_ready_ || !f32_shadows_valid_ || offload_any()) return;
        const size_t router = ff::shadow_bytes(kExperts, kEmbd), idx_q = ff::shadow_bytes(kIdxQ, kQLora),
                     idx_proj = ff::shadow_bytes(kIdxHeads, kEmbd);   // all multiples of 64
        std::array<size_t, kMaxRanks> need{};
        for (const Block& b : blocks) need[size_t(b.owner)] += router + (b.topk_source ? idx_q + idx_proj : 0);
        const double t0 = now_s();
        size_t total = 0, rejected = 0;
        try {
            for (int r = 0; r < n_ranks_; ++r) {
                const auto& d = devs[size_t(r)];
                const size_t want = need[size_t(r)] + std::max(reserve_bytes(d), size_t{512} << 20), avail = free_bytes(d);
                if (avail < want) {
                    std::fprintf(stderr, "[DeepSeek41] WARN: BF16 matmul shadows SKIPPED: rank %d has %zu MiB free, needs "
                                 "%zu MiB including reserve\n", r, avail >> 20, want >> 20);
                    return;
                }
            }
            for (int r = 0; r < n_ranks_; ++r) {
                const size_t bytes = need[size_t(r)];
                if (!bytes) continue;
                if (f32_shadow_[size_t(r)]) {
                    f32_shadows_valid_ = false;
                    state_valid = false;
                    return;
                }
                auto& q = devs[size_t(r)].q;
                DenseBuffer buf(sycl::aligned_alloc_device<uint8_t>(64, bytes, q), DenseBufferFree{&q});
                if (!buf) throw std::bad_alloc();
                f32_shadow_[size_t(r)] = std::move(buf);
                f32_shadow_bytes_[size_t(r)] = bytes;
                total += bytes;
            }
            std::array<size_t, kMaxRanks> used{};
            for (Block& b : blocks) {
                const size_t r = size_t(b.owner);
                auto& q = devs[r].q;
                std::unique_ptr<uint32_t, DenseBufferFree> bad(sycl::malloc_device<uint32_t>(1, q), DenseBufferFree{&q});
                if (!bad) throw std::bad_alloc();
                const auto add = [&](const float* w, int N, int K, const uint8_t*& out) {
                    uint8_t* dst = f32_shadow_[r].get() + used[r];
                    used[r] += ff::shadow_bytes(N, K);
                    uint32_t inexact = 0;
                    q.memset(bad.get(), 0, sizeof(uint32_t));
                    ff::launch_build_shadow(q, w, dst, N, K, bad.get());
                    q.memcpy(&inexact, bad.get(), sizeof(uint32_t));
                    q.wait_and_throw();
                    if (inexact) ++rejected;   // not BF16 values: this tensor keeps the shipped FP32 path
                    else out = dst;
                };
                add(b.router, kExperts, kEmbd, b.router_bf16);
                if (!b.topk_source) continue;
                add(b.idx_q_b, kIdxQ, kQLora, b.idx_q_b_bf16);
                add(b.idx_proj, kIdxHeads, kEmbd, b.idx_proj_bf16);
            }
        } catch (const std::exception& e) {
            free_f32_shadows();
            std::fprintf(stderr, "[DeepSeek41] WARN: BF16 matmul shadows SKIPPED: %s\n", e.what());
            return;
        }
        f32_shadows_ready_ = true;
        std::fprintf(stderr, "[DeepSeek41] BF16 matmul shadows: %.2f MiB on %d cards in %.2f s, %zu tensors kept FP32 "
                     "(values outside BF16)\n", total / 1048576.0, n_ranks_, now_s() - t0, rejected);
#endif
    }

    // =================================================================================================================
    // Runtime buffers (count mode with d == nullptr).
    // =================================================================================================================
    template <class T>
    static T* take(DeviceContext* d, size_t count, size_t& bytes) {
        bytes += dsv41_graph_detail::round_up(count * sizeof(T), 256);
        return d ? d->alloc_dev<T>(count) : nullptr;
    }

    size_t select_scratch_cap() const {
        // Track A's Lightning scratch (each of scores / indices) is context independent: at most 256 queries x
        // (tile + top-k + candidate blocks), about 4.5 MiB at the defaults.
        return std::max({dsv41_attn::select_scratch_floats_needed(max_chunk),
                         dsv41_attn::select_scratch_floats(max_chunk, max_ctx, 1),
                         dsv41_attn::select_scratch_floats(max_chunk, max_ctx, 2), size_t{1}});
    }

    // Source 20's owner and its mirror ranks (3, 4, 5 on EP6).
    bool holds_cand(int r) const {
        return r == kv20_rank_ || (r >= 0 && r < dsv41_graph_detail::kMaxRanks && mirror_slot_of_rank_[size_t(r)] >= 0);
    }

    // `rows` compressed rows in the format of the caches.
    dsv41_attn::CompRowsOut take_comp_rows(DeviceContext* d, int rows, size_t& bytes) const {
        if (kv_fp4_) return {take<uint8_t>(d, dsv41_kv_fp4::Fp4SlabLayout(size_t(rows)).total_bytes, bytes), rows};
        return take<sycl::half>(d, size_t(rows) * dsv41_attn::kCompRowHalfs, bytes);
    }

    size_t allocate_rank(int r, DeviceContext* d) {
        using namespace dsv41_graph_detail;
        Rank tmp;
        Rank& rk = d ? ranks[r] : tmp;
        const size_t M = size_t(max_chunk);
        size_t b = 0;
        auto F = [&](size_t n) { return take<float>(d, n, b); };
        auto I = [&](size_t n) { return take<int32_t>(d, n, b); };
        rk.streams = F(M * kStream);
        rk.pre_prev = F(M * kHc);
        rk.pre_a = F(M * kHc);
        rk.post_a = F(M * kHc);
        rk.comb_a = F(M * kHc * kHc);
        rk.pre_f = F(M * kHc);
        rk.post_f = F(M * kHc);
        rk.comb_f = F(M * kHc * kHc);
        rk.cur = F(M * kEmbd);
        rk.qa = F(M * kQLora);
        rk.qr = F(M * kQLora);
        rk.q = F(M * kQDim);
        rk.kv_raw = F(M * kHeadDim);
        rk.kv = F(M * kHeadDim);
        rk.attn = F(M * kQDim);
        rk.grp_in = F(M * kOGroupIn);
        rk.grp_out = F(M * kOLora);
        rk.cat = F(M * kOCat);
        rk.attn_out = F(M * kEmbd);
        if (balanced_dense_dpas_ && fast_q5k_wg1_) {
            static_assert(kOCat >= kEmbd && kOCat >= kQLora && kOCat >= kFf && kOCat >= kEngramIn);
            rk.q5k_hf = take<sycl::half>(d, M * size_t(kOCat), b);
            rk.q5k_sx = F(M * size_t(kQDim / 32));
        }
        rk.state_kv = F(M * kHeadDim);
        rk.state_gate = F(M * kHeadDim);      // ratio 2 only; ratio 1 passes no gate (one row per block)
        rk.scratch_comp = F(M * kHeadDim);    // a chunk of M tokens completes at most M rows
        rk.scratch_ik = F(M * kIdxDim);
        rk.scratch_pos = I(M);
        rk.tree_pos_dev = I(std::max(kVerifyMax, wide_slots_));
        rk.iq = F(M * kIdxQ);
        rk.iw = F(M * kIdxHeads);
        if (holds_cand(r)) rk.cand = I(M * kCandTopKBlocks);
        rk.sel_cap = select_scratch_cap();
        rk.sel_scores = F(rk.sel_cap);
        rk.sel_idx = I(rk.sel_cap);
        rk.win_scratch = take<sycl::half>(d, dsv41_attn::wide_window_elements(kSwa, M, wide_slots_, kHeadDim), b);
        if (balanced_mla_dpas_ && mla_splitk_) {
            // DeviceContext owns both buffers, including across quality-mode switches.
            auto& ws = rk.mla_splitk_ws;
            const size_t before = b;
            ws.d_partial_o = F(ws.kPartialOFloats);
            ws.d_partial_ml = F(ws.kPartialMLFloats);
            ws.vram_bytes = b - before;
        }
        rk.router_logits = F(M * kExperts);
#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)
        static_assert(dsv41_f32_fast::kRouterCounters == 16);
#endif
        rk.router_done = take<uint32_t>(d, 16, b);
        if (d) d->q.memset(rk.router_done, 0, 16 * sizeof(uint32_t)).wait();
        rk.route_packet = take<std::byte>(d, dsv41_ep::ep6_router_packet_bytes(M * kTopK), b);
        rk.sh_g = F(M * kFf);
        rk.sh_u = F(M * kFf);
        rk.sh_a = F(M * kFf);
        rk.sh_out = F(M * kEmbd);
        rk.moe_out = F(M * kEmbd);
        rk.ex_g = F(kFf);
        rk.ex_u = F(kFf);
        rk.ex_a = F(kFf);
        if (M * kTopK > 32) rk.ex_weights_dev = F(M * kTopK);
        // Balanced XMX MoE: block 0 (I-quant gate / up, Q2_K down) gets every hit's clamped SwiGLU row from the DPAS
        // kernel in ex_a_batch, [M * 6, 2304] (27 MiB per card at the default 512-row chunk).
        // Wave-22W: an MXFP4 down reads every hit's SwiGLU row from ex_a_batch ([M * 6, 2304]) in one grouped launch.
        const size_t dpas_a_rows =
            (balanced_moe_dpas_ || (lossless_hits_mr_ && lossless_hits_mr_pf_) || has_mxfp4_experts_)
                ? M * size_t(kTopK) : 0;
        if ((!row_invariant || !balanced_fused_hits) && M > 1) {
            const size_t rows = std::min<size_t>(M * kTopK, kExpertBatch);
            rk.ex_x_batch = F(rows * kEmbd);
            rk.ex_g_batch = F(rows * kFf);
            rk.ex_u_batch = F(rows * kFf);
            const size_t a_rows = std::max({rows, size_t(fused_routed_hits ? kDsv41HitPackMax : 0), dpas_a_rows});
            rk.ex_a_batch = F(a_rows * kFf);
            rk.ex_a_batch_floats = a_rows * kFf;
            rk.ex_o_batch = F(rows * kEmbd);
        } else {
            const size_t a_rows = std::max(
                fused_routed_hits ? std::min<size_t>(M * kTopK, kDsv41HitPackMax) : size_t{0}, dpas_a_rows);
            if (a_rows) {
                rk.ex_a_batch = F(a_rows * kFf);
                rk.ex_a_batch_floats = a_rows * kFf;
            }
        }
        if (has_mxfp4_experts_) {
            const auto l = dsv41_mxfp4_moe::Mxfp4MoeMetaLayout::for_hits(M * size_t(kTopK));
            rk.mxfp4_meta = take<uint8_t>(d, l.bytes, b);
            rk.mxfp4_meta_bytes = l.bytes;
            if (d) {   // pageable stage and sort scratch, sized once (no reallocation per block)
                rk.mxfp4_stage.resize(l.bytes);
                auto& pl = rk.mxfp4_plan;
                for (auto* v : {&pl.tok, &pl.expert, &pl.perm}) v->reserve(M * size_t(kTopK));
                pl.wt.reserve(M * size_t(kTopK));
                pl.groups.reserve(M * size_t(kTopK));
                pl.count.reserve(size_t(kExperts) + 1);
            }
        }
        rk.dpas_ws.apply_plan(b70::kernel_plan::dsv41_plan());
        if (balanced_moe_dpas_) {
            // Dry run (d == nullptr) returns the same device bytes the real allocation takes.
            rk.dpas_ws.packed_lut = iq1_packed_lut_;
            rk.dpas_ws.m16 = moe_dpas_m16_;
            b += rk.dpas_ws.allocate(d, max_chunk, max_chunk * kTopK, kEmbd, kFf);
            if (d) rk.dpas_host_stage.resize(std::max(size_t{128} << 10, rk.dpas_ws.meta_bytes));   // pageable; no malloc_host, no mlock
            if (d && ep_pinned_meta_) {   // Wave-29H: 2 x meta_bytes of pinned host memory; the pageable stage stays the fallback
                (void)rk.dpas_pinned_stage.allocate(
                    std::max(size_t{128} << 10, rk.dpas_ws.meta_bytes), dsv41_moe_dpas::Dsv41PinnedMetaFree{&d->q},
                    [&](size_t n) -> uint8_t* {
                        try { return sycl::aligned_alloc_host<uint8_t>(64, n, d->q); } catch (const std::exception&) { return nullptr; }
                    });
            }
        }
        bool engram = false;
        for (const Block& bl : blocks) engram |= bl.owner == r && bl.engram >= 0;
        if (engram) {
            rk.engram_in = F(M * kEngramIn);
            rk.engram_kv_out = F(M * kEngramOut);
        }
        if (r == embd_rank_) rk.tokens = I(M);
        if (r == embd_rank_ || r == 0) rk.embd = F(M * kEmbd);
        if (embed_host_ && r == 0) {
            // --embed-host: [max_chunk, row] raw token_embd rows, looked up in place (no handoff).
            uint8_t* st = take<uint8_t>(d, M * ggml_row_bytes(tok_embd.type, kEmbd), b);
            if (d) tok_embd_stage_ = st;
        }
        if (r == head_rank_) {
            // Lookup can be enabled after load. Budget logits and rollback buffers in the same preflight.
            const size_t head_cap = std::max(size_t(kVerifyMax), size_t(wide_slots_));
            const size_t rows = std::min(M, head_cap);
            rk.head_in = F(rows * kEmbd);
            rk.logits = F(rows * kVocab);
            rk.argmax = I(std::max(16, wide_slots_));
        }
        for (const Block& bl : blocks) {
            if (bl.owner != r || !bl.topk_source) continue;
            int32_t* t = I(M * kTopKRows);
            if (d) topk_rows[size_t(bl.il)] = t;
        }
        if (dspark_on() && r == head_rank_) {
            for (float*& t : taps) {
                float* p = F(size_t(kSwa) * kEmbd);
                if (d) t = p;
            }
            for (float*& t : tree_taps_) {
                float* p = F(size_t(kVerifyMax) * kEmbd);
                if (d) t = p;
            }
        }
        for (const Block& bl : blocks) {
            if (bl.owner != r) continue;
            const size_t il = size_t(bl.il);
            sycl::half* w = take<sycl::half>(d, size_t(kLinearVerifyMax - 1) * kHeadDim, b);   // linear verify only
            if (d) win_save[il] = w;
            sycl::half* tw = take<sycl::half>(d, size_t(kVerifyMax) * kHeadDim, b);
            if (d) tree_win_f16[il] = tw;
            if (!bl.kv_source) continue;
            const auto tc = take_comp_rows(d, kVerifyMax, b);
            if (d) tree_comp_[il] = tc;
            if (bl.ratio != 2) continue;
            float* kv = F(size_t(kVerifyMax) * kHeadDim);
            float* gate = F(size_t(kVerifyMax) * kHeadDim);
            if (d) {
                comp_save_kv[il] = kv;
                comp_save_gate[il] = gate;
            }
        }
        if (const int i = mirror_slot_of_rank_[size_t(r)]; i >= 0) {
            const auto tm = take_comp_rows(d, kVerifyMax, b);
            if (d) tree_comp_mirror_[size_t(i)] = tm;
        }
        return b;
    }

    bool dspark_on() const noexcept { return !dspark_path_.empty(); }

    void init_prompt_lookup() {
        copy_first_ = dspark_on() && env_flag("B70_DSV41_COPY_FIRST", false);
        const char* ngram_raw = std::getenv("B70_DSV41_COPY_NGRAM");
        copy_ngram_ = 3;
        if (ngram_raw && *ngram_raw) {
            char* end = nullptr;
            errno = 0;
            const long v = std::strtol(ngram_raw, &end, 10);
            if (errno == 0 && end != ngram_raw && *end == '\0') copy_ngram_ = int(std::clamp(v, 2L, 8L));
        }
        copy_bigram_ = env_flag("B70_DSV41_COPY_BIGRAM", true);
        lookup_hist_.reserve(size_t(max_ctx));  // also the committed slot-zero history
        if (dspark_on() && !copy_first_) return;
        if (!dspark_on())
            lookup_draft_k_ = std::clamp(env_int("B70_PROMPT_LOOKUP", 0), 0, dsv41_graph_detail::kLinearVerifyMax - 1);
        lookup_.configure(copy_first_ ? dspark_verify_cap_ : lookup_draft_k_, copy_ngram_, max_ctx, copy_bigram_);
    }

    // Track A caches and the EP6 exchange region, estimated for the preflight (both are allocated outside alloc_dev).
    size_t cache_and_comm_estimate(int r) const {
        using namespace dsv41_graph_detail;
        // Match RawWindowCache::init and CompressedSourceCache::init, including odd contexts.
        const auto source_bytes = [&](int ratio) {
            const size_t rows = (size_t(max_ctx) + ratio - 1) / ratio;
            return dsv41_attn::CompressedSourceCache::row_store_bytes(int(rows), kv_fp4_) +
                   (ratio == 2 ? 2 * kHeadDim * sizeof(float) : 0);
        };
        size_t per_slot = 0;
        for (const Block& bl : blocks) {
            if (bl.owner != r) continue;
            per_slot += size_t(kSwa) * kHeadDim * sizeof(sycl::half);
            if (bl.kv_source) per_slot += source_bytes(bl.ratio);
        }
        if (mirror_slot_of_rank_[size_t(r)] >= 0) per_slot += source_bytes(blocks[kCandSource].ratio);
        size_t b = dsv41_wide_cache_bytes_estimate(per_slot, wide_slots_);
        const size_t M = size_t(max_chunk), hit = size_t(kTopK) * M * kEmbd * sizeof(float);
        // Budget staged receive phases until the communicator verifies all 30 imports.
        b += 2 * (2 * M * kEmbd * sizeof(float) + M * kStream * sizeof(float) + M * kHc * sizeof(float) + 3 * hit +
                  size_t(4096) * (kHeadDim + kIdxDim) * sizeof(sycl::half) +
                  std::max<size_t>(1, M * kCandTopKBlocks) * sizeof(int32_t)) + 64 * 1024;
        // DSpark weights and scratch (sycl::malloc_device outside alloc_dev), counted by the drafter's own planner.
        if (dspark_header_) b += dspark_vram_estimate(r);
        return b;
    }

    size_t dspark_vram_estimate(int r) const {
        return DeepSeek41DsparkDrafter::estimate_vram_bytes(r, *dspark_header_, ep_plan_, embed_host_,
                                                            DeepSeek41DsparkDrafter::kInjectMax, dspark_tp_head_plan_);
    }

    // Allocations on rank r that DeviceContext::total_vram_bytes does not count.
    size_t untracked_bytes(size_t r) const {
        size_t b = ranks[r].extra_vram + f32_shadow_bytes_[r] +
                   (ep_comm ? ep_comm->per_rank_bytes() : epn_comm_ ? epn_comm_->per_rank_bytes() : 0);
        // The drafter runs this same allocation plan with exactly 4 MiB of preflight-only slack.
        if (dspark) b += dspark_vram_estimate(int(r)) - (size_t{4} << 20);
        if (int(r) == head_rank_ && packed_head_) b += packed_head_bytes_;
        return b;
    }
    // Free memory of one of `devs` under its VRAM cap (live hardware value without one).
    size_t free_bytes(const DeviceContext& d) const {
        return d.effective_free_mem(d.vram_cap_bytes ? untracked_bytes(size_t(&d - devs.data())) : 0);
    }
    void log_rank_vram(const char* phase) {
        using namespace dsv41_graph_detail;
        constexpr double GiB = double(1ull << 30);
        for (auto& d : devs) d.q.wait_and_throw();
        std::array<size_t, kMaxRanks> avail{}, usm{};
        size_t tracked = 0;
        for (size_t r = 0; r < size_t(n_ranks_); ++r) {
            avail[r] = free_bytes(devs[r]);
            usm[r] = devs[r].total_vram_bytes + untracked_bytes(r);
            tracked += usm[r];
        }
        if (tracked != total_vram_bytes())
            std::fprintf(stderr, "[DeepSeek41] WARN: rank allocations total %zu bytes, graph reports %zu\n",
                         tracked, total_vram_bytes());
        const size_t min_free = *std::min_element(avail.begin(), avail.begin() + n_ranks_);
        std::fprintf(stderr, "[DeepSeek41] vram phase=%s", phase);
        if (vram_log_) {
            for (int r = 0; r < n_ranks_; ++r) std::fprintf(stderr, " r%d_free=%.3f", r, avail[r] / GiB);
            std::fprintf(stderr, " GiB |");
            for (int r = 0; r < n_ranks_; ++r) std::fprintf(stderr, " r%d_usm=%.3f", r, usm[r] / GiB);
            std::fprintf(stderr, " GiB |");
        }
        std::fprintf(stderr, " rank%d_free=%.3f min_free=%.3f GiB\n", head_rank_, avail[size_t(head_rank_)] / GiB,
                     min_free / GiB);
    }
    static size_t reserve_bytes(const DeviceContext& d) { return d.total_mem() - d.vram_limit(); }
    void check_reserve(const DeviceContext& d, const char* when) const {
        const size_t f = free_bytes(d), need = std::max(reserve_bytes(d), size_t{512} << 20);
        if (f < need)
            throw std::runtime_error("DeepSeek41: card " + std::to_string(d.card_idx) + " has " +
                                     std::to_string(f >> 20) + " MiB free " + when + ", below the " +
                                     std::to_string(need >> 20) + " MiB reserve");
    }

    void init_caches() {
        using namespace dsv41_graph_detail;
        for (int s = 0; s < wide_slots_; ++s) {
            // Track A's init() zeroes what it allocates (ring, rows, pending pair state).
            for (const Block& bl : blocks) {
                const size_t il = size_t(bl.il), r = size_t(bl.owner);
                auto& q = devs[r].q;
                slot_windows_[s][il].init(q);
                slot_window_live_[s][il] = true;
                ranks[r].extra_vram += slot_windows_[s][il].vram_bytes;
                if (!bl.kv_source) continue;
                slot_sources_[s][il].init(q, bl.ratio, max_ctx, kv_fp4_);
                slot_source_live_[s][il] = true;
                ranks[r].extra_vram += slot_sources_[s][il].vram_bytes;
            }
            for (size_t i = 0; i < mirror_ranks_.size(); ++i) {
                const size_t r = size_t(mirror_ranks_[i]);
                slot_mirrors_[s][i].init(devs[r].q, blocks[kCandSource].ratio, max_ctx, kv_fp4_);
                slot_mirror_live_[s][i] = true;
                ranks[r].extra_vram += slot_mirrors_[s][i].vram_bytes;
            }
        }
        for (auto& d : devs) d.q.wait_and_throw();
    }

    // Wait every queue, then drop the DSpark drafter, the communicator, Track A caches, Engram readers and sampler
    // scratch while every DeviceContext is still alive. Safe after a partial construction.
    void release_device_state() noexcept {
        for (auto& d : devs) {
            try { d.q.wait(); } catch (...) {}
        }
        // Wave-22V: no staging copy may still be writing into a bank, and each copy queue goes before its device.
        for (auto& off : offload_) {
            if (!off.bcs_q) continue;
            try { off.bcs_q->wait(); } catch (...) {}
            off.bcs_q.reset();
        }
        if (dspark) dspark->free();   // its exchanges use ep_comm; its buffers live on devs
        dspark.reset();
        for (auto& buffer : readback_host_) buffer.reset();
        for (auto& rk : ranks) rk.dpas_pinned_stage.reset();
        free_f32_shadows();
        ep_comm.reset();
        epn_comm_.reset();
#if defined(B70_DSV41_HAS_EXPERT_TIER)
        for (auto& off : offload_) {
            try { off.pool.reset(); } catch (...) {}
        }
#endif
        for (auto& off : offload_) {   // after the pool: its workers read into these buffers
            off.slot_ev.clear();
            off.pinned_bounce.clear();
        }
        if (n_ranks_ > 0 && devs.size() == size_t(n_ranks_)) {
            for (int s = 0; s < wide_slots_; ++s) {
                for (const Block& bl : blocks) {
                    auto& q = devs[size_t(bl.owner)].q;
                    if (slot_window_live_[s][bl.il]) slot_windows_[s][bl.il].free(q);
                    if (slot_source_live_[s][bl.il]) slot_sources_[s][bl.il].free(q);
                    slot_window_live_[s][bl.il] = slot_source_live_[s][bl.il] = false;
                }
                for (size_t i = 0; i < mirror_ranks_.size(); ++i)
                    if (slot_mirror_live_[s][i]) {
                        slot_mirrors_[s][i].free(devs[size_t(mirror_ranks_[i])].q);
                        slot_mirror_live_[s][i] = false;
                    }
            }
            for (auto& rk : ranks) rk.extra_vram = 0;
        }
        try { engram_reader.reset(); } catch (...) {}
        for (auto& st : engram_stage_) {   // the queues are idle and their contexts still alive
            if (st.p) {
                try { sycl::free(st.p, devs[size_t(st.rank)].q); } catch (...) {}
            }
            st = {};
        }
        tok_embd_host_ = {};
        tok_embd_host_file_.reset();
        release_sampler_scratch();
        for (auto& d : devs) {
            try { d.q.wait(); } catch (...) {}
        }
    }

    // Wave-22U: distinct BDFs and live free VRAM for 1..8 cards (the EP6 check for six).
    struct CardPreflight {
        bool ok = false;
        std::string why;
        std::array<std::string, dsv41_graph_detail::kMaxRanks> bdf{};
        std::array<size_t, dsv41_graph_detail::kMaxRanks> free_bytes{}, total_bytes{};
    };
    CardPreflight preflight_cards() {
        using namespace dsv41_graph_detail;
        CardPreflight out;
        const int n = int(devs.size());
        if (n == kRanks) {
            std::array<DeviceContext*, kRanks> ptrs{};
            for (int r = 0; r < kRanks; ++r) ptrs[size_t(r)] = &devs[size_t(r)];
            const auto rep = dsv41_ep::preflight_vram_6cards(ptrs, 0);
            out.ok = rep.ok;
            out.why = rep.why;
            std::copy(rep.bdf.begin(), rep.bdf.end(), out.bdf.begin());
            std::copy(rep.free_bytes.begin(), rep.free_bytes.end(), out.free_bytes.begin());
            std::copy(rep.total_bytes.begin(), rep.total_bytes.end(), out.total_bytes.begin());
            return out;
        }
        for (int r = 0; r < n; ++r) {
            const DeviceContext& c = devs[size_t(r)];
            if (!c.dev.is_gpu() || c.dev.get_backend() != sycl::backend::ext_oneapi_level_zero) {
                out.why = "rank " + std::to_string(r) + ": not a Level Zero GPU";
                return out;
            }
            const std::string bdf = c.pci_bdf.empty() ? dsv41_ep::ep_device_pci_bdf(c.dev) : c.pci_bdf;
            if (bdf.empty()) {
                out.why = "rank " + std::to_string(r) + ": PCI BDF unavailable";
                return out;
            }
            for (int k = 0; k < r; ++k)
                if (out.bdf[size_t(k)] == bdf) {
                    out.why = "ranks " + std::to_string(k) + " and " + std::to_string(r) + " share BDF " + bdf;
                    return out;
                }
            out.bdf[size_t(r)] = bdf;
            // Hardware values, like preflight_vram_6cards. apply_vram_cap() clamps both reports.
            out.total_bytes[size_t(r)] = c.hw_total_mem();
            out.free_bytes[size_t(r)] = c.hw_free_mem();
        }
        out.ok = true;
        return out;
    }

#if defined(B70_DSV41_HAS_EXPERT_TIER)
    // Wave-22U 3-tier offload plan: per-rank Tier-0 budget, one process-wide Tier-1 host budget split over the
    // offloading ranks, one Dsv41TieredExpertPool per offloading rank (Tier 1 is read into host RAM here).
    void plan_offload(const GGUFFile& g, const std::array<size_t, dsv41_graph_detail::kMaxRanks>& free,
                      const std::array<size_t, dsv41_graph_detail::kMaxRanks>& weights,
                      const std::array<size_t, dsv41_graph_detail::kMaxRanks>& expert_w,
                      const std::array<size_t, dsv41_graph_detail::kMaxRanks>& runtime,
                      const std::array<size_t, dsv41_graph_detail::kMaxRanks>& transient, uint64_t tier0_cap) {
        using namespace dsv41_graph_detail;
        std::array<const TensorInfo*, kLayers> tg{}, tu{}, td{};
        size_t max_g = 0, max_u = 0, max_d = 0, max_single = 0;
        for (int il = 0; il < kLayers; ++il) {
            const std::string p = "blk." + std::to_string(il) + ".";
            tg[size_t(il)] = &tensor(g, p + "ffn_gate_exps.weight", {kEmbd, kFf, kExperts});
            tu[size_t(il)] = &tensor(g, p + "ffn_up_exps.weight", {kEmbd, kFf, kExperts});
            td[size_t(il)] = &tensor(g, p + "ffn_down_exps.weight", {kFf, kEmbd, kExperts});
            for (const TensorInfo* t : {tg[size_t(il)], tu[size_t(il)], td[size_t(il)]})
                if (!t->file_ptr || !t->file_ptr->data || t->host_ptr < t->file_ptr->data)
                    throw std::invalid_argument("DeepSeek41 offload: routed experts must be file backed: " + t->name);
            const size_t eg = tg[size_t(il)]->nbytes / kExperts, eu = tu[size_t(il)]->nbytes / kExperts,
                         ed = td[size_t(il)]->nbytes / kExperts;
            max_g = std::max(max_g, eg);
            max_u = std::max(max_u, eu);
            max_d = std::max(max_d, ed);
            max_single = std::max(max_single, eg + eu + ed);
        }
        // Wave-22V: each offloading rank stages into two banks (double buffering) when they fit, else one. The
        // compact-output buffer is shared by the banks.
        const size_t bank = size_t(kOffloadStageSlots) * (round_up(max_g, 256) + round_up(max_u, 256) +
                                                          round_up(max_d, 256));
        const size_t sub_out = round_up(size_t(max_chunk) * kTopK * kEmbd * sizeof(float), 256);
        const int max_banks = std::clamp(env_int("B70_DSV41_OFFLOAD_STAGE_BANKS", 2), 1, 2);
        std::array<uint64_t, kMaxRanks> fv{}, ne{}, fe{}, st{};
        std::array<int, kMaxRanks> stage_banks{};
        for (int r = 0; r < n_ranks_; ++r) {
            const size_t i = size_t(r);
            fv[i] = free[i];
            ne[i] = (weights[i] - expert_w[i]) + runtime[i] + std::max(reserve_bytes(devs[i]), size_t{512} << 20) +
                    transient[i];
            fe[i] = expert_w[i];
            stage_banks[i] = dsv41_offload_stage_banks(fv[i], ne[i], bank, sub_out, max_single, max_banks);
            st[i] = uint64_t(stage_banks[i]) * bank + sub_out;
        }
        // Wave-23H (#525): nothing below runs (no .xeh, no probation parsing) unless some rank offloads; the test is
        // the one plan_dsv41_offload applies.
        bool any_offload = false;
        for (int r = 0; r < n_ranks_; ++r) {
            const size_t i = size_t(r);
            const bool fits = fv[i] >= ne[i] && fv[i] - ne[i] >= fe[i];
            any_offload = any_offload || !fits || (tier0_cap && tier0_cap < fe[i]);
        }
        if (!any_offload) return;
        const int prob_req = env_int("B70_DSV41_PROBATION_PER_LAYER", -1);
        if (prob_req < -1 || prob_req > kDsv41MaxProbationPerLayer)
            throw std::invalid_argument("DeepSeek41: B70_DSV41_PROBATION_PER_LAYER must be -1 or 0..64");
        // Wave-22V .xeh: the model identity, where the profile lives, and the profile that orders Tier 0.
        {
            std::vector<std::array<Dsv41XehTensorSig, 3>> sig(static_cast<size_t>(kLayers));
            for (int il = 0; il < kLayers; ++il) {
                const auto t = [&](const TensorInfo* ti) { return Dsv41XehTensorSig{ti->type, uint64_t(ti->nbytes)}; };
                sig[size_t(il)] = {t(tg[size_t(il)]), t(tu[size_t(il)]), t(td[size_t(il)])};
            }
            xeh_model_hash_ = dsv41_xeh_model_hash(cfg.arch, kLayers, kExperts, kEmbd, kFf, sig.data(), sig.size(),
                                                   dsv41_xeh_canonical_stem(g.file.path));
        }
        const Dsv41XehPlan xp =
            resolve_dsv41_xeh(std::getenv("B70_DSV41_XEH_PATH"), env_flag("B70_DSV41_AUTO_XEH", true),
                              std::getenv("B70_DSV41_XEH_LOAD"), std::getenv("B70_DSV41_XEH_SAVE"),
                              std::getenv("XDG_CACHE_HOME"), std::getenv("HOME"), xeh_model_hash_);
        if (!xp.load_path.empty()) {
            std::error_code ec;
            const bool exists = std::filesystem::exists(xp.load_path, ec);
            if (!exists && xp.load_required)
                throw std::invalid_argument("DeepSeek41: B70_DSV41_XEH_LOAD " + xp.load_path + " does not exist");
            if (exists) {
                try {
                    xeh_loaded_ = dsv41_tier::XehProfile::load(xp.load_path, xeh_model_hash_);
                } catch (const std::exception& e) {
                    if (!xp.load_lenient)
                        throw std::runtime_error("DeepSeek41: expert profile " + xp.load_path + ": " + e.what());
                    std::fprintf(stderr, "[DeepSeek41] WARN: ignoring expert profile %s (%s); cold Tier-0 order\n",
                                 xp.load_path.c_str(), e.what());
                }
            }
        }
        xeh_save_path_ = xp.save_path;
        xeh_save_lenient_ = xp.save_lenient;
        if (!xeh_save_path_.empty()) xeh_observed_.emplace(uint32_t(kLayers), uint32_t(kExperts), xeh_model_hash_);
        const std::string xeh_state = xeh_loaded_          ? "loaded " + xp.load_path
                                      : xp.load_path.empty() ? std::string("none (cold order)")
                                                             : "no profile at " + xp.load_path;
        std::fprintf(stderr, "[DeepSeek41] expert profile (.xeh, model %s): %s %s | save %s\n",
                     dsv41_xeh_hex(xeh_model_hash_).c_str(), xp.auto_mode ? "auto" : "explicit", xeh_state.c_str(),
                     xeh_save_path_.empty() ? "off" : xeh_save_path_.c_str());
        // Per-rank Tier-0 budgets (this call also enforces the non-expert + staging + one-expert floor). The host
        // split below is recomputed from the exact post-probation remainders.
        const dsv41_tier::MemInfoSnapshot mem = dsv41_tier::MemInfoSnapshot::read();
        const char* host_gb = std::getenv("B70_DSV41_MOE_HOST_GB");
        const auto vram = plan_dsv41_offload(n_ranks_, fv.data(), ne.data(), fe.data(), st.data(), max_single,
                                             tier0_cap, mem, host_gb);
        std::vector<std::string> paths;
        const auto shard_of = [&](const MappedFile* f) {
            const auto it = std::find(paths.begin(), paths.end(), f->path);
            if (it != paths.end()) return size_t(it - paths.begin());
            paths.push_back(f->path);
            return paths.size() - 1;
        };
        // Wave-23H (#525): descriptors (metadata only, no I/O) and a dry plan_tiers run per offloading rank, so the
        // Tier-1 split covers exactly what Tier 0 leaves after probation and packing slack.
        std::array<std::vector<dsv41_tier::ExpertDesc>, kMaxRanks> descs{};
        std::array<int, kMaxRanks> prob_pl{};
        std::array<uint64_t, kMaxRanks> prob_bytes{}, exact_needed{};
        for (int r = 0; r < n_ranks_; ++r) {
            const size_t i = size_t(r);
            if (!vram.offloads[i]) continue;
            const int n_local = ep_plan_.target_experts(r), first = ep_plan_.target_exp_offset[i];
            descs[i].reserve(size_t(kLayers) * size_t(n_local));
            for (int il = 0; il < kLayers; ++il)
                for (int le = 0; le < n_local; ++le) {
                    const uint32_t ge = uint32_t(first + le);
                    const auto slice = [&](const TensorInfo* t) {
                        const size_t eb = t->nbytes / kExperts;
                        return dsv41_tier::WeightSlice{shard_of(t->file_ptr),
                                                       uint64_t(t->host_ptr - t->file_ptr->data) + uint64_t(ge) * eb,
                                                       eb};
                    };
                    // Wave-22V: .xeh score first, then striped across blocks (cold runs no longer starve 31..39).
                    const uint32_t raw = dsv41_xeh_raw_score(xeh_loaded_ ? &*xeh_loaded_ : nullptr, il, ge);
                    descs[i].push_back({uint32_t(il), ge, slice(tg[size_t(il)]), slice(tu[size_t(il)]),
                                        slice(td[size_t(il)]), dsv41_offload_hotness(raw, n_local, le)});
                }
            prob_pl[i] = dsv41_probation_per_layer(prob_req, kLayers, max_single, vram.vram_expert[i],
                                                   xeh_loaded_.has_value());
        }
        const auto dry_needed = [&](size_t i) {
            const auto dry = dsv41_tier::plan_tiers(descs[i], size_t(vram.vram_expert[i]), 0,
                                                    size_t(kLayers) * size_t(prob_pl[i]));
            return uint64_t(dry.total_expert_bytes - dry.tier0_bytes);
        };
        // Wave-23K (#525): auto probation (cold: up to 64 slots per block; warm: 1) must not push a host whose RAM
        // covers the whole no-probation offload onto NVMe. Water-fill within the spare RAM, then trim against the
        // exact (packing-slack) demand of real dry runs until it fits again. An explicit count is honoured as given.
        if (prob_req < 0) {
            const char* cfg = host_gb ? host_gb : std::getenv("B70_MOE_HOST_GB");
            const uint64_t host_cap = dsv41_host_ram_cap_bytes(mem, cfg);
            std::array<bool, kMaxRanks> offl{};
            std::array<int, kMaxRanks> want{}, capped{};
            std::array<uint64_t, kMaxRanks> base{};
            unsigned __int128 base_total = 0;
            for (int r = 0; r < n_ranks_; ++r) {
                const size_t i = size_t(r);
                offl[i] = vram.offloads[i];
                want[i] = prob_pl[i];
                if (!offl[i]) continue;
                const auto d0 = dsv41_tier::plan_tiers(descs[i], size_t(vram.vram_expert[i]), 0, 0);
                base[i] = uint64_t(d0.total_expert_bytes - d0.tier0_bytes);
                base_total += base[i];
            }
            const bool cold_nvme = !xeh_loaded_ && base_total > host_cap && env_flag("B70_DSV41_COLD_LRU", true);
            for (int r = 0; r < n_ranks_; ++r) {
                const size_t i = size_t(r);
                if (offl[i])
                    want[i] = dsv41_cold_probation_target(want[i], kLayers, max_single, vram.vram_expert[i],
                                                          fe[i], cold_nvme);
            }
            cap_dsv41_cold_probation_for_host_ram(n_ranks_, offl.data(), kLayers, max_single, base.data(), want.data(),
                                                  host_cap, capped.data());
            for (int r = 0; r < n_ranks_; ++r) prob_pl[size_t(r)] = capped[size_t(r)];
            if (static_cast<unsigned __int128>(host_cap) >= base_total) {
                std::array<uint64_t, kMaxRanks> need{};
                unsigned __int128 sum = 0;
                for (int r = 0; r < n_ranks_; ++r)
                    if (offl[size_t(r)]) sum += need[size_t(r)] = dry_needed(size_t(r));
                while (sum > host_cap) {
                    int top = -1;
                    for (int r = 0; r < n_ranks_; ++r)
                        if (offl[size_t(r)] && prob_pl[size_t(r)] > 0 && (top < 0 || prob_pl[size_t(r)] > prob_pl[size_t(top)]))
                            top = r;
                    if (top < 0) break;
                    --prob_pl[size_t(top)];
                    sum -= need[size_t(top)];
                    sum += need[size_t(top)] = dry_needed(size_t(top));
                }
            }
            for (int r = 0; r < n_ranks_; ++r)
                if (offl[size_t(r)] && prob_pl[size_t(r)] < want[size_t(r)])
                    std::fprintf(stderr, "[DeepSeek41] offload rank %d: auto probation %d -> %d per block so host RAM "
                                 "(%.1f GiB) keeps covering the offload (#525)\n", r, want[size_t(r)],
                                 prob_pl[size_t(r)], double(host_cap) / double(dsv41_tier::kGiB));
        }
        for (int r = 0; r < n_ranks_; ++r) {
            const size_t i = size_t(r);
            if (!vram.offloads[i]) continue;
            prob_bytes[i] = uint64_t(kLayers) * uint64_t(prob_pl[i]) * uint64_t(max_single);
            exact_needed[i] = dry_needed(i);
        }
        // Bound Dsv41TieredExpertPool's per-worker allocation (max(sum(frames), 2 * max_slice_frame)), accounting for
        // worst-case 4 KiB O_DIRECT slice framing padding.
        const auto worst_framed = [](size_t b) noexcept -> uint64_t {
            if (!b) return 0;
            const uint64_t a = uint64_t(dsv41_tier::kDirectAlign);
            return ((uint64_t(b) + 2 * a - 2) / a) * a;
        };
        const uint64_t sum_framed = worst_framed(max_g) + worst_framed(max_u) + worst_framed(max_d);
        const uint64_t max_slice_framed = std::max({worst_framed(max_g), worst_framed(max_u), worst_framed(max_d)});
        const uint64_t worker_bounce = std::max(sum_framed, 2 * max_slice_framed);
        // One process-wide host budget (never per rank); auto mode keeps the pools' bounce buffers out of it.
        const auto budget = plan_dsv41_offload(n_ranks_, fv.data(), ne.data(), fe.data(), st.data(), max_single,
                                               tier0_cap, mem, host_gb, prob_bytes.data(), exact_needed.data(),
                                               worker_bounce);
        if (!budget.active) return;
        warn_dsv41_auto_bounce_budget(budget, n_ranks_, descs.data(), prob_pl.data(), kLayers);
        tier2_slice_par_ = dsv41_tier::tier2_slice_par_enabled();
        offload_active_ = true;
        constexpr double MiB = double(1u << 20);
        for (int r = 0; r < n_ranks_; ++r) {
            if (!budget.offloads[size_t(r)]) continue;
            OffloadRank& off = offload_[size_t(r)];
            off.active = true;
            off.n_local = ep_plan_.target_experts(r);
            off.vram_budget = budget.vram_expert[size_t(r)];
            off.host_budget = budget.host[size_t(r)];
            off.stage_banks = stage_banks[size_t(r)];
            off.prob_per_layer = prob_pl[size_t(r)];
            if (prob_req > off.prob_per_layer)
                std::fprintf(stderr, "[DeepSeek41] WARN: rank %d probation lowered to %d slots per block (Tier-0 "
                             "budget %.1f MiB)\n", r, off.prob_per_layer, double(off.vram_budget) / double(1u << 20));
            off.gate_slot_bytes = round_up(max_g, 256);
            off.up_slot_bytes = round_up(max_u, 256);
            off.down_slot_bytes = round_up(max_d, 256);
            const int first = ep_plan_.target_exp_offset[size_t(r)];
            const auto& rank_descs = descs[size_t(r)];
            off.pool = std::make_unique<dsv41_tier::Dsv41TieredExpertPool>(
                std::span<const dsv41_tier::ExpertDesc>(rank_descs), std::span<const std::string>(paths),
                size_t(off.vram_budget), size_t(off.host_budget), size_t(kLayers) * size_t(off.prob_per_layer),
                kDsv41Tier2Workers);
            const auto& pl = off.pool->plan();
            off.prob_per_layer = int(pl.probation_slots / size_t(kLayers));   // 0 when nothing was offloaded
            if (prob_req < 0 && !xeh_loaded_ && pl.tier2_experts && env_flag("B70_DSV41_PROBATION_SLACK", true)) {
                const int planned = off.prob_per_layer;
                off.prob_per_layer = dsv41_fill_probation_slack(planned, off.n_local, pl.total_expert_bytes,
                                                               pl.tier0_bytes, off.vram_budget);
                if (off.prob_per_layer > planned)
                    std::fprintf(stderr, "[DeepSeek41] offload rank %d: unused expert reservation expands cold "
                                 "probation from %d to %d slots per block\n", r, planned, off.prob_per_layer);
            }
            off.tier0_slot.assign(rank_descs.size(), int16_t(-1));
            int n0 = 0, n1 = 0, n2 = 0;
            for (int il = 0; il < kLayers; ++il)
                for (int le = 0; le < off.n_local; ++le) {
                    const size_t i = size_t(il) * size_t(off.n_local) + size_t(le);
                    switch (pl.placement[i].tier) {
                        case dsv41_tier::TierKind::Tier0Vram:
                            off.tier0_slot[i] = int16_t(off.tier0_globals[size_t(il)].size());
                            off.tier0_globals[size_t(il)].push_back(uint16_t(first + le));
                            ++n0;
                            break;
                        case dsv41_tier::TierKind::Tier1HostRam: ++n1; break;
                        case dsv41_tier::TierKind::Tier2Nvme: ++n2; break;
                    }
                }
            // Probation slots per block: never more than the block's non-resident experts (keeps every bank within
            // the rank's n_local experts); one 1 x n_local decayed-LFU tracker per block that has slots.
            int prob_total = 0, min_t0 = off.n_local, max_t0 = 0;
            for (int il = 0; il < kLayers; ++il) {
                const int n_t0 = int(off.tier0_globals[size_t(il)].size());
                min_t0 = std::min(min_t0, n_t0);
                max_t0 = std::max(max_t0, n_t0);
                const int slots = std::max(0, std::min(off.prob_per_layer, off.n_local - n_t0));
                off.prob_slots[size_t(il)] = slots;
                off.lfu_steps[size_t(il)] = 0;
                off.lfu[size_t(il)].reset();
                if (slots > 0 && off.n_local > 0)
                    off.lfu[size_t(il)].emplace(1u, uint32_t(off.n_local), size_t(slots));
                prob_total += slots;
            }
            std::fprintf(stderr, "[DeepSeek41] offload rank %d: tier0 %d experts %.1f MiB (budget %.1f, %d..%d per "
                         "block) | tier1 %d experts %.1f MiB host (need %.1f) | tier2 %d experts streamed | stage %d "
                         "bank(s) x %d x %.1f MiB | probation %d per block (%d slots)\n", r, n0,
                         double(pl.tier0_bytes) / MiB, double(off.vram_budget) / MiB, min_t0, max_t0, n1,
                         double(pl.tier1_bytes) / MiB, double(budget.needed[size_t(r)]) / MiB, n2, off.stage_banks,
                         kOffloadStageSlots,
                         double(off.gate_slot_bytes + off.up_slot_bytes + off.down_slot_bytes) / MiB,
                         off.prob_per_layer, prob_total);
        }
        std::fprintf(stderr, "[DeepSeek41] offload host RAM: tier1 %.1f MiB process-wide (bounce reserve %.1f MiB) | "
                     "MemAvailable %lld MiB\n", double(budget.host_total) / MiB, double(budget.bounce_reserve) / MiB,
                     mem_available_mib());
    }
#endif

    // Wave-22V: Tier-0 share of the routed-expert bytes over the offloading ranks (byte-weighted); 1 without offload.
    float offload_vram_fraction() const {
#if defined(B70_DSV41_HAS_EXPERT_TIER)
        if (!offload_active_) return 1.0f;
        // Wave-23K: the DSpark bands key on the VRAM-resident share (permanent Tier 0 + probation slots).
        std::array<uint64_t, dsv41_graph_detail::kMaxRanks> t0{}, pbytes{}, tot{};
        uint64_t t0_all = 0, all = 0;
        for (int r = 0; r < n_ranks_; ++r) {
            const OffloadRank& off = offload_[size_t(r)];
            if (!off.active || !off.pool) continue;
            const auto& pl = off.pool->plan();
            const size_t i = size_t(r);
            t0[i] = pl.tier0_bytes;
            tot[i] = pl.total_expert_bytes;
            for (int il = 0; il < dsv41_graph_detail::kLayers; ++il) {
                const ExpertBank& e = experts[size_t(il)][i];
                pbytes[i] += uint64_t(off.prob_slots[size_t(il)]) *
                             uint64_t(e.gate.expert_bytes + e.up.expert_bytes + e.down.expert_bytes);
            }
            t0_all += pl.tier0_bytes;
            all += pl.total_expert_bytes;
        }
        const float frac = dsv41_graph_detail::dsv41_offload_vram_fraction(n_ranks_, t0.data(), pbytes.data(), tot.data());
        uint64_t pb_all = 0;
        for (int r = 0; r < n_ranks_; ++r) pb_all += pbytes[size_t(r)];
        const float band = dsv41_graph_detail::dsv41_band_share(frac, !xeh_loaded_.has_value(), pb_all, t0_all);
        std::fprintf(stderr, "[DeepSeek41] offload VRAM-resident share of routed experts: %.3f (Tier 0 %.3f + "
                     "probation) band share %.3f\n", double(frac), all ? double(t0_all) / double(all) : 1.0,
                     double(band));
        return band;
#else
        return 1.0f;
#endif
    }

    void allocate_offload_stage(int r) {
        OffloadRank& off = offload_[size_t(r)];
        if (!off.active) return;
        auto& d = devs[size_t(r)];
        const size_t slots = size_t(std::max(1, off.stage_banks)) * size_t(kOffloadStageSlots);
        off.stage_gate = d.alloc_dev<uint8_t>(slots * off.gate_slot_bytes);
        off.stage_up = d.alloc_dev<uint8_t>(slots * off.up_slot_bytes);
        off.stage_down = d.alloc_dev<uint8_t>(slots * off.down_slot_bytes);
        off.ex_sub_out = d.alloc_dev<float>(size_t(max_chunk) * dsv41_graph_detail::kTopK * dsv41_graph_detail::kEmbd);
        // Wave-22V: misses stream on the hardware copy engine (in-order, same context; a plain in-order queue
        // where the BCS interop is unavailable) while the compute queue runs the previous batch.
        if (stage_engine_ == 1) off.bcs_q.emplace(d.q);
        else off.bcs_q.emplace(make_bcs_copy_queue(d, false));
#if defined(B70_DSV41_HAS_EXPERT_TIER)
        if (tier2_pinned_ && tier2_slice_par_ && off.pool && off.pool->plan().tier2_experts &&
            off.pool->buffer_count()) {
            // Same bytes as the pool's own buffers it frees (no new host footprint), now pinned.
            const size_t workers = off.pool->buffer_count();
            const size_t bytes = dsv41_graph_detail::round_up(off.pool->bounce_alloc_bytes(), dsv41_tier::kDirectAlign);
            std::vector<uint8_t*> raw(workers);
            if (!off.pinned_bounce.empty())
                throw std::logic_error("DeepSeek41: allocate_offload_stage called with active pinned bounce");
            for (size_t w = 0; w < workers; ++w) {
                auto* p = static_cast<uint8_t*>(sycl::aligned_alloc_host(dsv41_tier::kDirectAlign, bytes, d.q));
                if (!p) throw std::bad_alloc();
                off.pinned_bounce.emplace_back(p, DenseBufferFree{&d.q});
                raw[w] = p;
            }
            off.pool->use_external_bounce(std::span<uint8_t* const>(raw), bytes);
            off.slot_ev.assign(workers, {});
            std::fprintf(stderr, "[DeepSeek41] offload rank %d: Tier-2 pinned bounce %zu x %.1f MiB, chunk %zu KiB\n", r,
                         workers, double(bytes) / double(1u << 20), off.pool->slice_chunk_bytes() >> 10);
        }
#endif
    }

    // Wave-22W Stage 3: routed-bank formats. An MXFP4 gate or up needs MXFP4 gate, up and down (the grouped MXFP4
    // gate/up kernel feeds only its own down); an MXFP4 down may follow any supported I-quant / K-quant gate / up.
    // Wave-29A: the largest gate, up or down matrix of one routed expert, over all blocks.
    static size_t max_expert_tensor_bytes(const GGUFFile& g) {
        using namespace dsv41_graph_detail;
        size_t largest = 0;
        for (int il = 0; il < kLayers; ++il)
            for (const char* t : {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"})
                largest = std::max(largest, size_t(g.require("blk." + std::to_string(il) + "." + t).nbytes) / size_t(kExperts));
        return largest;
    }

    void scan_mxfp4_experts(const GGUFFile& g) {
        using namespace dsv41_graph_detail;
        has_mxfp4_experts_ = false;
        for (int il = 0; il < kLayers; ++il) {
            const std::string p = "blk." + std::to_string(il) + ".";
            const uint32_t tg = g.require(p + "ffn_gate_exps.weight").type, tu = g.require(p + "ffn_up_exps.weight").type,
                           td = g.require(p + "ffn_down_exps.weight").type;
            if ((tg == GGML_MXFP4 || tu == GGML_MXFP4) && !(tg == GGML_MXFP4 && tu == GGML_MXFP4 && td == GGML_MXFP4))
                throw std::invalid_argument("DeepSeek41: block " + std::to_string(il) + " routed bank (gate " +
                                            type_name(tg) + ", up " + type_name(tu) + ", down " + type_name(td) +
                                            ") mixes MXFP4 gate/up with another format");
            has_mxfp4_experts_ |= td == GGML_MXFP4;
        }
        if (has_mxfp4_experts_)
            std::fprintf(stderr, "[DeepSeek41] MXFP4 routed experts present: grouped MXFP4 MoE kernels "
                                 "(Lossless scalar order, Balanced XMX)\n");
    }

    // Wave-22W: B70_DSV41_VRAM_CAP_MIB or B70_VRAM_CAP_MIB (parsed in the constructor) clamps each rank's reported
    // free and total VRAM to min(actual, cap); placement, the runtime fit and Tier-0 offload sizing all read these
    // values. DeviceContext::set_vram_cap_mib enforces the same caps on every later query and allocation.
    void apply_vram_cap(CardPreflight& rep) const {
        if (vram_cap_mib_.empty()) return;
        if (vram_cap_mib_.size() != devs.size())
            throw std::logic_error("DeepSeek41: VRAM cap rank count differs from the cards");
        std::string desc;
        for (size_t r = 0; r < devs.size(); ++r) {
            const size_t f = rep.free_bytes[r], t = rep.total_bytes[r];
            rep.free_bytes[r] = size_t(dsv41_ep::apply_dsv41_vram_cap(f, vram_cap_mib_, int(r)));
            rep.total_bytes[r] = size_t(dsv41_ep::apply_dsv41_vram_cap(t, vram_cap_mib_, int(r)));
            desc += " rank " + std::to_string(r) + " card " + std::to_string(devs[r].card_idx) + " cap " +
                    std::to_string(vram_cap_mib_[r]) + " MiB: free " + std::to_string(f >> 20) + " -> " +
                    std::to_string(rep.free_bytes[r] >> 20) + " MiB, total " + std::to_string(t >> 20) + " -> " +
                    std::to_string(rep.total_bytes[r] >> 20) + " MiB;";
        }
        std::fprintf(stderr, vram_cap_universal_ ? "[DeepSeek41] B70_VRAM_CAP_MIB active:%s\n"
                                                 : "[DeepSeek41] B70_DSV41_VRAM_CAP_MIB active:%s\n", desc.c_str());
    }

    // Device bytes the placement search models, counted with the count-mode Loader (FP32-widened tensors included).
    // block_bytes is the mean owner-weight footprint of the 40 blocks, head_bytes the output norm + head plus, with
    // a DSpark draft, its owner-card share (estimated as last-rank minus first-rank bytes of a uniform plan), and
    // expert_bytes one routed expert of all 40 blocks.
    dsv41_ep::Dsv41PlanCosts measured_plan_costs(const GGUFFile& g, int n) const {
        using namespace dsv41_graph_detail;
        dsv41_ep::Dsv41PlanCosts c;
        uint64_t dense = 0, expert = 0;
        for (const Block& b0 : blocks) {
            Block b = b0;
            Loader L;
            load_block(g, b, L);
            dense += L.bytes;
            const std::string p = "blk." + std::to_string(b.il) + ".";
            for (const char* t : {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"})
                expert += g.require(p + t).nbytes / size_t(kExperts);
        }
        c.block_bytes = dense / uint64_t(kLayers);
        c.expert_bytes = expert;
        if (!embed_host_) {   // --embed-host keeps the table in host RAM
            Loader L;
            (void)L.embed_table(tensor(g, "token_embd.weight", {kEmbd, kVocab}));
            c.embd_bytes = L.bytes;
        } else {
            c.embd_bytes = 0;
        }
        {
            Loader L;
            (void)L.f32(tensor(g, "output_norm.weight", {kEmbd}));
            (void)L.dense(tensor(g, "output.weight", {kEmbd, kVocab}));
            c.head_bytes = L.bytes;
        }
        uint64_t dspark_owner = 0;
        if (dspark_header_ && n >= 2) {
            const auto u = dsv41_ep::Dsv41PlacementPlan::make_uniform(n, dsv41_ep::kDsparkTotalExperts, {}, true);
            const uint64_t last = DeepSeek41DsparkDrafter::estimate_vram_bytes(n - 1, *dspark_header_, u, embed_host_);
            const uint64_t first = DeepSeek41DsparkDrafter::estimate_vram_bytes(0, *dspark_header_, u, embed_host_);
            dspark_owner = last > first ? last - first : 0;
            c.head_bytes += dspark_owner;
        }
        constexpr double MiB = double(1u << 20);
        std::fprintf(stderr, "[DeepSeek41] placement costs (measured): block %.1f MiB, embd %.1f MiB, head %.1f MiB "
                     "(DSpark owner %.1f MiB), expert %.1f MiB (all 40 blocks)\n", double(c.block_bytes) / MiB,
                     double(c.embd_bytes) / MiB, double(c.head_bytes) / MiB, double(dspark_owner) / MiB,
                     double(c.expert_bytes) / MiB);
        return c;
    }

    void construct(const GGUFFile& gguf, const std::vector<int>& cards, std::optional<QualityMode> initial_mode) {
        using namespace dsv41_graph_detail;
        // A file opts in by itself. Explicit EP_PLACE=0 is the identity control
        // for a matched run with the same environment and checkpoint.
        const char* path = std::getenv("B70_DSV41_EP_PLACE_FILE");
        const auto resolve_place = [&](bool ep6_layout) {
            return resolve_ep_place_mode(std::getenv("B70_DSV41_EP_PLACE"), path,
                                         env_flag("B70_DSV41_EP_PLACE_AUTO", true), initial_mode, cfg.n_layers,
                                         cfg.expert_count, ep6_layout);
        };
        EpPlaceMode place_mode = resolve_place(false);   // the built-in table waits for ep_plan_ below
        const bool use_file = place_mode == EpPlaceMode::File;
        if (use_file) {
            placements_ = dsv41_ep::load_ep6_placement_file(path);
            ep_place_active_ = std::any_of(placements_.begin(), placements_.end(),
                                           [](const auto& p) { return !p.is_identity; });
        } else {
            placements_.fill(dsv41_ep::make_identity_placement());
        }
        if (const char* path = std::getenv("B70_DSV41_SERIAL_TRACE"); path && *path) {
            if (wide_slots_ > 1) throw std::invalid_argument("DeepSeek41: serial tracing requires --slots 1");
            if (dspark_header_ || lookup_draft_k_)
                throw std::invalid_argument("DeepSeek41: serial tracing requires target-only decoding");
            serial_trace_.reset(std::fopen(path, "wbx"));
            if (!serial_trace_) throw std::runtime_error("DeepSeek41: cannot create serial trace");
        }
        const char* rtrace = std::getenv("B70_DSV41_ROUTE_TRACE");
        if (rtrace && *rtrace) {
            // Exclusive creation prevents truncating a mapped shard or a previous capture.
            route_trace_.reset(std::fopen(rtrace, "wbx"));
            if (!route_trace_) throw std::runtime_error(std::string("DeepSeek41: cannot create new route trace ") + rtrace);
            causal_cone_prefill_ = false;  // a route trace records every block's routing for every prompt row
        }
        std::fprintf(stderr, "[DeepSeek41] EP placement: %s file=%s route_trace=%s\n",
                     ep_place_active_ ? "per-block" : "identity", use_file ? path : "none",
                     route_trace_ ? rtrace : "off");

        // ---- One DeviceContext per physical card (1..8 cards), with live free-memory reporting.
#if defined(__linux__)
        setenv("ZES_ENABLE_SYSMAN", "1", 0);
#endif
        const auto gpus = enumerate_intel_gpus();
        devs.reserve(cards.size());
        for (int card : cards) {
            if (card < 0 || size_t(card) >= gpus.size() || std::count(cards.begin(), cards.end(), card) != 1)
                throw std::invalid_argument("DeepSeek41: invalid or duplicate card index " + std::to_string(card));
            devs.emplace_back(gpus[size_t(card)], card);
            const DeviceContext& d = devs.back();
            if (!d.q.is_in_order() || !d.dev.has(sycl::aspect::ext_intel_free_memory))
                throw std::runtime_error("DeepSeek41 needs in-order queues and live free-memory reporting "
                                         "(ZES_ENABLE_SYSMAN=1 before the first SYCL call)");
        }

        apply_vram_caps(devs, vram_cap_mib_);   // by rank order, before any free-memory query or allocation

        // ---- Preflight: distinct BDFs and live free VRAM, then the Wave-22U placement from usable VRAM.
        auto rep = preflight_cards();
        if (!rep.ok) throw std::runtime_error("DeepSeek41 preflight: " + rep.why);
        apply_vram_cap(rep);   // Wave-22W: the VRAM caps also bound placement and Tier-0 sizing (opt-in)
        {
            const int n = int(devs.size());
            std::vector<uint64_t> usable(static_cast<size_t>(n));
            for (int r = 0; r < n; ++r) {
                const size_t keep = std::max(reserve_bytes(devs[size_t(r)]), size_t{512} << 20);
                const size_t f = rep.free_bytes[size_t(r)];
                usable[size_t(r)] = f > keep ? f - keep : 1;
            }
            const auto [lo, hi] = std::minmax_element(usable.begin(), usable.end());
            // Wave-22W: measured device bytes (this checkpoint's dense blocks, head + DSpark owner weights on the
            // pinned last card, embedding, experts) instead of the blueprint estimates, so an asymmetric plan gives
            // a small last card fewer blocks and experts for the head it must hold.
            const dsv41_ep::Dsv41PlanCosts costs = measured_plan_costs(gguf, n);
            // Pin head, taps and drafter to the last card (block 39's owner, which also owns 37 and 38) during
            // placement search so dense_bytes and expert apportionment match the actual runtime card assignment.
            ep_plan_ = (n == kRanks && !embed_host_ && *hi - *lo <= (uint64_t{2} << 30))
                           ? dsv41_ep::Dsv41PlacementPlan::make_ep6_compat()
                           : dsv41_ep::Dsv41PlacementPlan::make_from_vram(
                                 usable, dsv41_ep::kDsparkTotalExperts, costs, true);
            // Wave-22W: the head (and the DSpark owner share) always sits on the last card; the costs above already
            // shrink that card's blocks and experts. Say so when another card has over 2 GiB more usable VRAM.
            if (n >= 2 && *hi - usable.back() > (uint64_t{2} << 30))
                std::fprintf(stderr, "[DeepSeek41] WARN: the head%s sits on the last card (card %d, %zu MiB usable) "
                             "while card %d has %zu MiB: list the largest card last in --cards\n",
                             dspark_header_ ? " and DSpark owner weights" : "", devs.back().card_idx,
                             size_t(usable.back() >> 20), devs[size_t(hi - usable.begin())].card_idx,
                             size_t(*hi >> 20));
        }
        apply_placement();
        // Wave-28Y: before the first load_card dry run. Reject an incompatible FILE before indexing global_of[r].
        const bool ep6_layout = n_ranks_ == kRanks && ep_plan_.matches_ep6() && !embed_host_;
        if (use_file && !ep6_layout)
            throw std::invalid_argument(
                "DeepSeek41: B70_DSV41_EP_PLACE_FILE is only supported on the 6-card Tier-0 EP6 path");
        place_mode = resolve_place(ep6_layout);
        if (place_mode == EpPlaceMode::Auto) {
            const size_t largest = max_expert_tensor_bytes(gguf);
            place_mode = ep_place_fits_stage(place_mode, largest, kStageBytes);
            if (place_mode != EpPlaceMode::Auto)
                std::fprintf(stderr, "[DeepSeek41] WARN: EP_PLACE_AUTO off, identity placement: a routed expert tensor of "
                             "%zu bytes exceeds the %zu-byte loader stage\n", largest, kStageBytes);
        }
        if (place_mode == EpPlaceMode::Auto) {
            placements_ = default_ep6_placements();
            ep_place_active_ = ep_place_auto_active_ = true;
        }
        scan_mxfp4_experts(gguf);   // before the first allocate_rank dry run sizes ex_a_batch

        std::array<size_t, kMaxRanks> need{}, weights{}, expert_w{}, runtime{}, transient_repack{};
        {
            std::vector<std::array<ExpertBank, kMaxRanks>> plan_experts(static_cast<size_t>(kLayers));
            const bool split_head = dspark_header_ && !balanced_dspark_dpas_;
            for (int r = 0; r < n_ranks_; ++r) {
                Loader L;
                load_card(gguf, r, L, blocks, plan_experts);
                weights[size_t(r)] = L.bytes;
                expert_w[size_t(r)] = L.ex_bytes;
                // UniversalEngine selects quality after construction. Leave room for Balanced/Speed too.
                if ((!initial_mode || initial_mode != QualityMode::Lossless) && balanced_dense_dpas_)
                    transient_repack[size_t(r)] = repack_scratch_estimate(r, split_head);
            }
        }

        // Scratch influences the automatic choice only. A tight explicit plan can still run raw dense weights.
        const int requested = max_chunk;
        const int min_chunk = dsv41_attn::wide_min_chunk(dspark_header_ ? kVerifyMax : 1, wide_slots_);
        const uint64_t tier0_cap = uint64_t(std::max(0, env_int("B70_DSV41_TIER0_MAX_MIB", 0))) << 20;
        // Wave-30C: ranks 0..4 also hold slices of the drafter's head. Never at the cost of the chunk or of offloading.
        dspark_tp_head_plan_ = dspark_header_ && !tier0_cap &&
                               DeepSeek41DsparkDrafter::tp_head_plannable(ep_plan_, embed_host_, output_w);
        const auto plan_ranks = [&] {
            bool fits = true;
            for (int r = 0; r < n_ranks_; ++r) {
                const size_t i = size_t(r);
                runtime[i] = allocate_rank(r, nullptr) + cache_and_comm_estimate(r) + (size_t{128} << 20);
                need[i] = weights[i] + runtime[i] + std::max(reserve_bytes(devs[i]), size_t{512} << 20);
                if (rep.free_bytes[i] < need[i] + transient_repack[i]) fits = false;
            }
            return fits;
        };
        const auto plan_runtime = [&] {
            if (plan_ranks()) return true;
            if (!dspark_tp_head_plan_) return false;
            dspark_tp_head_plan_ = false;
            return plan_ranks();
        };
        bool fits = false;
        for (;;) {
            fits = plan_runtime();
            if (fits || explicit_max_chunk_ || max_chunk <= std::max(64, min_chunk)) break;   // never below the slots
            max_chunk = std::max(min_chunk, max_chunk > 256 ? 256 : max_chunk > 128 ? 128 : 64);
        }
#if defined(B70_DSV41_HAS_EXPERT_TIER)
        // Smaller chunks did not make the experts fit: keep the requested chunk and offload instead.
        if (!fits && max_chunk != requested && !explicit_max_chunk_) {
            max_chunk = requested;
            fits = plan_runtime();
        }
        if (!fits || tier0_cap) plan_offload(gguf, rep.free_bytes, weights, expert_w, runtime, transient_repack, tier0_cap);
#else
        if (tier0_cap) std::fprintf(stderr, "[DeepSeek41] WARN: B70_DSV41_TIER0_MAX_MIB ignored: no expert tiers here\n");
#endif
        // set_quality_mode re-resolves it for the committed mode (balanced_mode_ is still false here).
        ddtree_ = dsv41_graph_detail::resolve_dsv41_ddtree_enabled(
            ddtree_env_override_ < 0 ? nullptr : (ddtree_env_override_ ? "1" : "0"), offload_active_, balanced_mode_);
        ddtree_dice_ = dsv41_graph_detail::resolve_dsv41_ddtree_enabled(
            ddtree_dice_env_override_ < 0 ? nullptr : (ddtree_dice_env_override_ ? "1" : "0"), offload_active_,
            balanced_mode_);
        if (max_chunk != requested)
            std::fprintf(stderr, "[DeepSeek41] preflight: stepped max_chunk %d -> %d to fit free VRAM\n",
                         requested, max_chunk);
        ep6_fast_ = n_ranks_ == kRanks && ep_plan_.matches_ep6() && !embed_host_ && !offload_active_;
        if (ep_place_after_offload(place_mode, ep6_fast_) != place_mode) {   // throws for a file
            ep_place_active_ = ep_place_auto_active_ = false;
            placements_.fill(dsv41_ep::make_identity_placement());
        }
        std::fprintf(stderr, "[DeepSeek41] EP placement %s | mode=%s path=%s embed_host=%d offload=%d ep_place_auto=%d\n",
                     ep_plan_.describe().c_str(), ep_place_active_ ? "per-block" : "identity",
                     ep6_fast_ ? "ep6" : "epn", int(embed_host_), int(offload_active_),
                     int(ep_place_auto_active_));
        std::string short_cards;
        for (int r = 0; r < n_ranks_; ++r) {
            const size_t f = rep.free_bytes[size_t(r)];
            const OffloadRank& off = offload_[size_t(r)];
            if (off.active)   // plan_dsv41_offload checked non-expert + staging + one expert, Tier 0 fills the rest
                need[size_t(r)] = need[size_t(r)] - expert_w[size_t(r)] + off.vram_budget;
            std::fprintf(stderr, "[DeepSeek41] preflight rank %d card %d %s: free %.2f GiB, plan %.3f GiB weights + "
                         "%.3f GiB runtime + reserve = %.3f GiB\n", r, devs[size_t(r)].card_idx,
                         rep.bdf[size_t(r)].c_str(), double(f) / double(1ull << 30),
                         double(weights[size_t(r)]) / double(1ull << 30), double(runtime[size_t(r)]) / double(1ull << 30),
                         double(need[size_t(r)]) / double(1ull << 30));
            if (!off.active && f < need[size_t(r)])
                short_cards += " card " + std::to_string(devs[size_t(r)].card_idx) + " (" + rep.bdf[size_t(r)] +
                               ") free " + std::to_string(f >> 20) + " MiB < " +
                               std::to_string(need[size_t(r)] >> 20) + " MiB;";
        }
        if (!short_cards.empty())
            throw std::runtime_error("DeepSeek41 preflight: not enough free VRAM:" + short_cards +
                                     " nothing was loaded");

        // ---- Engram tables (host): metadata, shard-6 descriptor and history.
        const auto* ple_ti = gguf.find("per_layer_token_embd.weight");
        const std::filesystem::path shard6_override =
            (ple_ti && ple_ti->file_ptr && !ple_ti->file_ptr->path.empty())
                ? std::filesystem::path(ple_ti->file_ptr->path)
                : std::filesystem::path{};
        auto em = dsv41_engram::EngramModel::open(gguf.file.path, shard6_override);
        for (auto& hist : slot_engram_hist_)
            hist = std::make_unique<dsv41_engram::EngramHistoryState>(em.metadata);
        const auto clamps = dsv41_engram::load_swiglu_clamp_limits(gguf.file.path, size_t(kLayers));
        for (int il = 0; il < kLayers; ++il) {
            const float e = clamps.exp[size_t(il)], s = clamps.shexp[size_t(il)];
            // llama.cpp: a limit <= 1e-6 disables the clamp. That branch is not wired here, so fail closed.
            if (!(e > 1e-6f) || !(s > 1e-6f) || !std::isfinite(e) || !std::isfinite(s))
                throw std::invalid_argument("DeepSeek41: block " + std::to_string(il) +
                                            " has an unclamped or invalid SwiGLU limit");
            blocks[size_t(il)].clamp_exp = e;
            blocks[size_t(il)].clamp_shexp = s;
        }
        if (!clamps.exp_from_file)
            std::fprintf(stderr, "[DeepSeek41] WARN: deepseek41.swiglu_clamp_exp absent; using 10.0 for every block\n");

        // No payload reads or worker threads during the sequential byte plan.
        const bool parallel_load = env_flag("B70_DSV41_PARALLEL_LOAD", true);
        experts.assign(size_t(kLayers), {});
        const double t_load = now_s();
        if (parallel_load) {
            load_parallel(gguf);
        } else {
            std::vector<uint8_t> stage(kStageBytes);
            for (int r = 0; r < n_ranks_; ++r) {
                Loader loader{&devs[r], &stage, nullptr, &q6k_v6_scales_ok_};
                load_card(gguf, r, loader, blocks, experts);
                check_reserve(devs[r], "after its weights");
            }
        }
        engram_reader = std::make_unique<dsv41_engram::DeepSeek41EngramReader>(em.table, -1, 0, engram_raw_mxfp8_);
        engram_raw_mxfp8_ = engram_reader->raw_out();
        engram_lookahead_ = engram_reader->fast_mode() && env_flag("B70_DSV41_ENGRAM_LOOKAHEAD", true);
        std::fprintf(stderr, "[DeepSeek41] Engram reader: fast=%d workers=%zu threads=%zu lookahead=%d "
                             "engram_raw_mxfp8=%d (B70_DSV41_ENGRAM_FAST / _WORKERS / _LOOKAHEAD / _RAW_MXFP8)\n",
                     int(engram_reader->fast_mode()), engram_reader->workers(), engram_reader->thread_count(),
                     int(engram_lookahead_), int(engram_raw_mxfp8_));

        // ---- Runtime buffers, Track A caches, then the EP6 (or Wave-22U EP-N) communicator.
        for (int r = 0; r < n_ranks_; ++r) allocate_rank(r, &devs[size_t(r)]);
        for (int r = 0; r < n_ranks_; ++r) allocate_offload_stage(r);
        if (embed_host_) {
            tok_embd_host_rows_.resize(size_t(max_chunk) * tok_embd.row_bytes);
            embd_rows_idx_.resize(size_t(max_chunk));
        }
        init_caches();
        const dsv41_ep::EpP2pMode mode = ep_p2p_mode_;   // resolved at the top of the constructor (Issue #505)
        if (ep6_fast_) {
            std::array<sycl::queue*, kRanks> queues{};
            for (int r = 0; r < kRanks; ++r) queues[size_t(r)] = &devs[size_t(r)].q;
            ep_comm = std::make_unique<dsv41_ep::Dsv41Ep6Comm>(queues, max_chunk, max_chunk * kCandTopKBlocks, 4096,
                                                               mode, true);
        } else {
            std::vector<sycl::queue*> queues(static_cast<size_t>(n_ranks_));
            for (int r = 0; r < n_ranks_; ++r) queues[size_t(r)] = &devs[size_t(r)].q;
            epn_comm_ = std::make_unique<dsv41_ep::Dsv41EpComm>(queues, ep_plan_, max_chunk,
                                                                max_chunk * kCandTopKBlocks, 4096, mode, true);
        }
        // The control arm needs the original descriptor when it discards its separate packed target head.
        raw_head_ = output_w;
        if (dspark_header_) {
            dspark = std::make_unique<DeepSeek41DsparkDrafter>(
                devs, ep6_fast_ ? ep_comm.get() : nullptr, ep6_fast_ ? nullptr : epn_comm_.get(), ep_plan_,
                *dspark_header_, dspark_k_, tok_embd, output_w, rms_eps, hc_eps, hc_iters, row_invariant,
                embed_host_ ? &tok_embd_host_ : nullptr, dspark_tp_head_plan_);
            dspark->set_quality_mode(speed_mode_ ? 2 : (balanced_mode_ ? 1 : 0));
            dspark->set_offload_vram_fraction(offload_vram_fraction());
            dspark->set_dice(ddtree_dice_, dice_min_gain_);
        }
        for (auto& d : devs) check_reserve(d, "after the runtime buffers");

        const size_t M = size_t(max_chunk);
        engram_rows.reserve(M * 2 * kEngramCols);
        for (auto& v : module_rows) v.reserve(M * kEngramCols);
        bool engram_pinned = engram_fast_;
        for (const Block& b : blocks) {
            if (!engram_fast_ || b.engram < 0) continue;
            EngramStage& st = engram_stage_[size_t(b.engram)];
            st.rank = b.owner;
            st.rows = std::min(M, kEngramStageBytes / engram_stage_.size() / engram_row_bytes());
            try { st.p = sycl::aligned_alloc_host<uint8_t>(64, st.rows * engram_row_bytes(), devs[size_t(b.owner)].q); } catch (const sycl::exception&) {}
            if (!st.p) st.rows = 0;
            engram_pinned &= st.rows == M;
        }
        if (!engram_pinned) engram_host.resize(M * engram_row_bytes() / sizeof(float));
        host_ids.resize(M * kTopK);
        host_w.resize(M * kTopK);
        host_route_packet.resize(dsv41_ep::ep6_router_packet_bytes(M * kTopK));
        if (pinned_readback_) {
            const size_t bytes = std::max(host_route_packet.size(), size_t(std::max(kVerifyMax, wide_slots_)) * sizeof(int32_t));
            const size_t aligned = (bytes + 3) & ~size_t(3);
            for (size_t r = 0; r < devs.size(); ++r) {
                auto& q = devs[r].q;
                auto* pinned = sycl::malloc_host<std::byte>(aligned, q);
                if (!pinned) throw std::bad_alloc();
                readback_host_[r] = {pinned, DenseBufferFree{&q}};
            }
        }
#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)
        mla_local_mem_128k_ = !devs.empty();
        for (const auto& d : devs)
            mla_local_mem_128k_ = mla_local_mem_128k_ && d.q.get_device().get_info<sycl::info::device::local_mem_size>() >= 131072;
#endif
        sample_histories_.resize(1);
        if (!set_quality_mode(int(initial_mode.value_or(QualityMode::Lossless)), -1, -1.0f))
            throw std::invalid_argument("DeepSeek41: unsupported initial quality mode");
        log_rank_vram("ready");
        ready_ = true;
        bool all_pinned_meta = ep_pinned_meta_ && ep_comm != nullptr;
        for (int r = 0; r < n_ranks_ && all_pinned_meta; ++r)
            all_pinned_meta = ep_comm->pinned_map_ready(r) && ranks[size_t(r)].dpas_pinned_stage.ready();
        std::string spec = spec_kind();
        if (mtp_draft_count()) spec += "(k=" + std::to_string(mtp_draft_count()) + ")";
        if (copy_first_) spec += "+copy_first";
        std::fprintf(stderr, "[DeepSeek41] ready in %.1f s: %d cards, max_chunk=%d prefill_chunk=%d ctx=%d kv=%s "
                     "row_invariant=%d parallel_load=%d ep_overlap=%d ep_pre_hf=%d ep_p2p=%s p2p_edges=%d/%d packed_router=%d spec=%s | "
                     "VRAM %.2f GiB fused_hits=%d group_hits=%d uniform_cnt=%d fuse_k23=%d ep_direct=%d "
                     "ep_par_pull=%d ep_large_direct=%d async_combine=%d gpu_route=%d draft_gpu_route=%d gpu_mbox=%d "
                     "balanced_moe_dpas=%d iq1_lut=%d moe_m16=%d balanced_dense_dpas=%d balanced_dspark_dpas=%d balanced_mla_dpas=%d(v%d,pack=%d) "
                     "fast_restore_reset=%d fast_topk=%d balanced_q8p_pf=%d fast_q8p_pf=%d fast_kq_pf=%d fast_q5k_wg1=%d "
                     "q5k_pf_v2=%d fast_q5k_dec=%d(exact=%d,dual_sh=%d,dual_qkv=%d,hf=%d) dspark_q8p=%d dspark_fast_mk=%d ep_fp16_comb=%d ep_mxfp8_comb=%d fast_hc=%d fast_f32_gemm=%d "
                     "moe_ksplit=%d moe_wgn16=%d moe_m16_all=%d moe_dec_ksplit=%d q5k_pf_v3=%d q5k_pf_v4=%d ll_strided_woa=%d dual_sh_pf=%d moe_w20w_pf=%d fuse_derope=%d topk_dpas=%d hc_fuse=%d "
                     "mla_splitk=%d mla_h64=%d w21a_gu_nt2=%d ep_prepack=%d ep_early_sm=%d "
                     "q5k_dual_sh_v4=%d rms_pack_fuse=%d f32_dpas=%d f32_dpas_slm=%d q5k_v5=%d ep_pf_peer_first=%d ep_vec4_comb=%d "
                     "ep6_parallel_dispatch=%d ep_fused_hc_combine=%d hc_dpas_mix=%d ll_woa_1l=%d lossless_dual_shexp=%d "
                     "mla_qtile=%d lossless_dual_qkv=%d lossless_q5k_mr=%d q5k_v6=%d q5k_dual_sh_v6=%d lossless_hits_mr=%d "
                     "q5k_dual_qkv_v6=%d q5k_wqb_rope_v6=%d qkv_norm_rope_fuse=%d "
                     "q6k_v6=%d q6k_dual_qkv_v6=%d q6k_wqb_rope_v6=%d lossless_q6k_mr=%d "
                     "wide_attn_batch=%d unsloth_bal_m16=%d "
                     "unsloth_bal_dec=%d lossless_q8_mr=%d cone_ramp256=%d causal_cone_pf=%d row_cone_pf=%d bal_row_cone=%d "
                     "unsloth_bal_dec_v2=%d q8p_pf_fast=%d q8p_mla_pack=%d q6k_wo_hf=%d ll_mla_hg=%d ll_pf_slice=%d ll_q8_pf=%d ll_hits_mr_pf=%d ll_hits_mr_pf_hyb=%d dspark_fast_dense=%d "
                     "ddtree=%d(auto=%d,max_conf=%.2f,min_alt=%.2f) bf16_dense_xmx=%d tier2_slice_par=%d q8p_int8_xmx=%d "
                     "moe_int8_xmx=%d moe_iq2s_int8_xmx=%d q6k5k_int8_xmx=%d mla_fast=%d hc_fast=%d f32_fast=%d head_fast=%d moe_v2=%d "
                     "woa_fuse=%d dense_v2=%d moe_v3=%d moe_v4=%d woab_v2=%d route_topk_fast=%d mla_wide_h64=%d engram_raw_mxfp8=%d topk_wide32=%d rope_cs_reuse=%d wide64=%d wide128=%d "
                     "topk_dpas_batch=%d qa_norm_i8_fuse=%d topk_merge_wide=%d ep_place_auto=%d ep_preexport_i8=%d q6k5k_unit_stage=%d "
                     "commit_wide_fast=%d hc_qkv_i8_fuse=%d mirror_wide_fast=%d q8p_wk_v2=%d mla_fuse_ring=%d "
                     "commit_kv_dpas_fast=%d hc_entry_fast=%d team_pipe_fast=%d mla_single_p=%d router_topk_fuse=%d tok_rows_300=%d slotmap192=%d mla_single_q=%d moe_v5=%d tok_rows_512=%d iq2xxs_tok512=%d dual_sh_fuse=%d mla_q_hf=%d ll_pf_fast=%d ll_moe_pf_fast=%d "
                     "ep_pf_par=%d ep_early_sh=%d ep_pinned_meta=%d ep_skip_ow=%d ep_pf_par_min=%d ep_early_sh_max=%d dist_idx20=%d dspark_tp_head=%d ddtree_dice=%d topk_fast_merge=%d topk_restricted_fast=%d\n",
                     now_s() - t_load, n_ranks_, max_chunk, effective_prefill_chunk(), max_ctx, kv_fp4_ ? "fp4" : "f16", int(row_invariant), int(parallel_load),
                     (ep_comm ? int(ep_comm->overlap_enabled()) : 0), (ep_comm ? int(ep_comm->preexport_half_enabled()) : 0),
                     dsv41_ep::ep_p2p_mode_name(mode),
                     ep_comm ? ep_comm->p2p_edge_count() : epn_comm_->p2p_edge_count(),
                     ep_comm ? kRanks * (kRanks - 1) : epn_comm_->edge_count(),
                     int(packed_router_readback), spec.c_str(), double(total_vram_bytes()) / double(1ull << 30),
                     int(fused_routed_hits), int(group_routed_hits), int(uniform_cnt_hits), int(fuse_k23_hits),
                     (ep_comm ? int(ep_comm->direct_combine_enabled()) : 0), (ep_comm ? int(ep_comm->parallel_pull_enabled()) : 0),
                     (ep_comm ? int(ep_comm->large_direct_combine_enabled()) : 0), (ep_comm ? int(ep_comm->async_combine_enabled()) : 0),
                     (ep_comm ? int(ep_comm->target_gpu_route_enabled()) : 0), (ep_comm ? int(ep_comm->draft_gpu_route_enabled()) : 0),
                     (ep_comm ? int(ep_comm->gpu_mailbox_ready()) : 0), int(balanced_moe_dpas_), int(iq1_packed_lut_),
                     int(moe_dpas_m16_), int(balanced_dense_dpas_),
                     int(balanced_dspark_dpas_), int(balanced_mla_dpas_), balanced_mla_variant_, int(mla_fused_q5k_pack_),
                     int(fast_restore_reset_), int(fast_lightning_topk_), int(balanced_q8p_fp16_prefill_),
                     int(fast_q8p_prefill_), int(fast_kquant_prefill_), int(fast_q5k_wg1_),
                     int(q5k_prefill_v2_), int(fast_q5k_decode_), int(q5k_decode_exact_order_), int(q5k_dual_shexp_),
                     int(q5k_dual_qkv_), int(q5k_dec_hf_), dspark ? int(dspark->q8p_shadow_active()) : 0,
                     dspark ? int(dspark->fast_markov_enabled()) : 0,
                     int(ep_fp16_combine_), int(ep_mxfp8_effective()), int(fast_hc_), int(fast_f32_gemm_),
                     int(dsv41_moe_dpas::moe_dpas_ksplit_enabled(b70::kernel_plan::dsv41_plan())),
                     int(dsv41_moe_dpas::moe_dpas_wgn16_enabled(b70::kernel_plan::dsv41_plan())),
                     int(ranks[0].dpas_ws.m16_all), int(ranks[0].dpas_ws.dec_ksplit), int(q5k_prefill_v3_),
                     int(q5k_prefill_v4_), int(lossless_strided_woa_), int(q5k_dual_shexp_pf_),
                     int(ranks[0].dpas_ws.w20w_fast_pf), int(lossless_fuse_derope_), int(balanced_topk_dpas_),
                     int(hc_fuse_post_collapse_), int(mla_splitk_), int(mla_h64_split_), int(ranks[0].dpas_ws.w21a_gu_nt2),
                     (ep_comm ? int(ep_comm->prepack_meta_enabled()) : 0), (ep_comm ? int(ep_comm->early_slotmap_enabled()) : 0),
                     int(q5k_dual_sh_v4_), int(rms_pack_fuse_), int(f32_dpas_), int(f32_dpas_slm_),
                     int(q5k_prefill_v5_), (ep_comm ? int(ep_comm->prefill_peer_first_enabled()) : 0),
                     (ep_comm ? int(ep_comm->vec4_combine_enabled()) : 0),
                     int(ep_comm && ep_comm->parallel_dispatch_enabled()),
                     int(ep_comm && ep_fused_hc_combine_ && fast_hc_ && hc_fuse_post_collapse_),
                     int(hc_dpas_mix_), int(lossless_strided_woa_1l_),
                     int(lossless_dual_shexp_), int(mla_qtile_), int(lossless_dual_qkv_), int(lossless_q5k_mr_),
                     int(q5k_prefill_v6_), int(q5k_dual_sh_v6_), int(lossless_hits_mr_),
                     int(q5k_dual_qkv_v6_), int(q5k_wqb_rope_v6_), int(qkv_norm_rope_fuse_),
                     int(q6k_prefill_v6_), int(q6k_dual_qkv_v6_), int(q6k_wqb_rope_v6_), int(lossless_q6k_mr_),
                     int(wide_attn_batch_), int(unsloth_bal_m16_),
                     int(unsloth_bal_decode_), int(lossless_q8_mr_),
                     int(use_cone_ramp256()), int(causal_cone_prefill_), int(use_row_cone()),
                     int(balanced_mode_ && bal_row_cone_ready()),
                     int(unsloth_bal_dec_v2_), int(q8p_pf_fast_), int(q8p_mla_pack_), int(q6k_wo_hf_),
                     int(lossless_mla_hgroup_), int(lossless_pf_slice_),
                     int(dsv41_lossless_pf_slice::q8pf::detail::env_enabled()),
                     int(lossless_hits_mr_ && lossless_hits_mr_pf_),
                     int(lossless_hits_mr_ && lossless_hits_mr_pf_ && lossless_hits_mr_pf_hybrid_),
                     dspark ? int(dspark->fast_dense_enabled()) : 0,
                     int(ddtree_ && dspark), int(ddtree_env_override_ < 0), double(ddtree_max_conf_),
                     double(ddtree_min_alt_prob_), int(bf16_dense_xmx_enabled()), int(tier2_slice_par_),
                     int(use_q8p_int8(17)), int(use_moe_int8(17)),
                     int(use_moe_int8(17) && moe_iq2s_int8_xmx_), int(use_q6k5k_int8(17)),
                     int(use_mla_fast()), int(hc_fast_), int(f32_shadows_ready_), int(head_fast_),
                     int(use_moe_int8(17) && moe_v2_), int(woa_fuse_ && use_mla_fast()), int(dense_v2_),
                     int(use_moe_int8(17) && moe_v2_ && moe_v3_), int(use_moe_int8(17) && moe_v2_ && moe_v3_ && moe_v4_),
                     int(woab_v2_ && (use_q8p_int8(17) || use_q6k5k_int8(17))),
#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)
                     int(route_topk_fast_),
#else
                     0,
#endif
                     int(use_mla_fast() && mla_direct_ && mla_wide_h64_), int(engram_raw_mxfp8_),
                     int(topk_wide32_), int(rope_cs_reuse_), int(dsv41_graph_detail::wide64_enabled()),
                     int(dsv41_graph_detail::wide64_enabled() && dsv41_graph_detail::wide128_enabled()),
                     int(balanced_mode_ && balanced_topk_dpas_ && topk_dpas_batch_),
                     int(qa_norm_i8_fuse_ && qkv_norm_rope_fuse_ && (use_q8p_int8(17) || use_q6k5k_int8(17))),
                     int(topk_merge_wide_), int(ep_place_auto_active_),
#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)
                     int(ep_comm && ep_comm->preexport_i8_enabled() && ep_fp16_pull_ && use_moe_int8(17) && moe_v2_ && moe_v3_ && moe_v4_),
                     int(use_q6k5k_int8(17) && dsv41_q6k5k_int8::unit_stage() != 0),
#else
                     0, 0,
#endif
                     int(commit_wide_fast_),
                     int(hc_qkv_i8_fuse_ && use_hc_fast(17) && (use_q8p_int8(17) || use_q6k5k_int8(17))),
                     int(mirror_wide_fast_), int(q8p_wk_v2_ && use_q8p_int8(17)),
                     int(use_mla_fast() && mla_direct_ && mla_wide_h64_ && mla_fuse_ring_),
                     int(use_commit_kv_fast()), int(use_hc_entry_fast(17)),
#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)
                     int(dsv41_q8p_int8::team_pipe() && (use_q8p_int8(129) || use_q6k5k_int8(129))),
                     int(mla_single_p_effective()),
                     int(router_topk_fuse_ && use_f32_fast() && route_topk_fast_),
                     int(tok_rows_300_ && ep_comm && ep_comm->preexport_i8_enabled() && ep_fp16_pull_ && use_moe_int8(129) && moe_v2_ && moe_v3_ && moe_v4_),
                     int(ep_comm && ep_comm->slotmap192_enabled()),
                     int(mla_single_q_effective()),
                     int(moe_v5_effective()),
                     int(tok_rows_512_effective()),
                     int(iq2xxs_tok512_effective()),
                     int(dual_sh_fuse_effective()),
                     int(mla_q_hf_effective()),
                     int(ll_pf_fast_effective()),
                     int(ll_moe_pf_fast_effective()),
                     int(ep_comm && ep_comm->prefill_parallel_dispatch_enabled()),
                     int(ep_early_shexp_ && balanced_mode_ && ep_early_shexp_max_m_ >= 17 && all_pinned_meta &&
                         ep_fp16_pull_ && preupload_moe_meta_ && router_overlap_ && pinned_readback_ &&
                         packed_router_readback && !hits_hist),
                     int(all_pinned_meta),
                     int(ep_comm && ep_comm->skip_owner_wait_enabled()),
                     (ep_comm ? ep_comm->prefill_parallel_min_m() : 0),
                     ep_early_shexp_max_m_, int(dist_idx20_available()),
                     int(dspark && dspark->tp_head_enabled()), int(dspark && dspark->dice_enabled()),
                     int(topk_fast_merge_), int(balanced_mode_ && balanced_topk_dpas_ && topk_dpas_batch_ && topk_restricted_fast_));
#else
                     0, 0, 0, 0, int(ep_comm && ep_comm->slotmap192_enabled()), 0, 0, 0, 0, 0, 0, 0, 0,
                     int(ep_comm && ep_comm->prefill_parallel_dispatch_enabled()), 0, int(all_pinned_meta),
                     int(ep_comm && ep_comm->skip_owner_wait_enabled()),
                     (ep_comm ? ep_comm->prefill_parallel_min_m() : 0),
                     ep_early_shexp_max_m_, int(dist_idx20_available()),
                     int(dspark && dspark->tp_head_enabled()), int(dspark && dspark->dice_enabled()), 0, 0);
#endif
#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)
        std::fprintf(stderr, "[DeepSeek41] ll_mla_v4=%d\n", int(ll_mla_v4_));
#endif
        if (kv_fp4_) {
            double per_token = 0.0;
            for (const Block& b : blocks)
                if (b.kv_source) per_token += double(dsv41_kv_fp4::kFp4RowBytes) / b.ratio;
            std::fprintf(stderr, "[DeepSeek41] kv=fp4 compressed_kv=%.0f B/token (E2M1, exact-890 slabs; raw windows FP16; LOSSY)\n",
                         per_token);
        }
        hc.init("DeepSeek41", (wide_slots_ > 1 && wide_host_cache_on_) ? 1 : wide_slots_);
    }

public:
    DeepSeek41Graph(const GGUFFile& gguf, const std::vector<int>& cards, int ctx_limit, bool use_q8_kv, int num_slots,
                    std::optional<QualityMode> initial_mode = std::nullopt)
        : cfg(gguf.cfg), wide_slots_(checked_slot_count(num_slots)),
          slot_pos_(wide_slots_), slot_lcp_target_(wide_slots_), slot_hc_width_(wide_slots_),
          slot_hc_short_(wide_slots_), slot_cone_dirty_(wide_slots_), slot_cone_end_(wide_slots_),
          slot_lcp_saved_(wide_slots_),
          slot_lcp_armed_(wide_slots_), slot_token_history_(wide_slots_), slot_engram_hist_(wide_slots_),
          slot_windows_(wide_slots_), slot_sources_(wide_slots_), slot_mirrors_(wide_slots_),
          slot_window_live_(wide_slots_), slot_source_live_(wide_slots_), slot_mirror_live_(wide_slots_) {
        using namespace dsv41_graph_detail;
        kv_fp4_ = b70::dsv41_kv_fp4_requested();
        if (kv_fp4_ && initial_mode && *initial_mode == QualityMode::Lossless)
            throw std::invalid_argument("DeepSeek41: --kv fp4 is lossy and needs --mode balanced or speed");
#ifdef B70_XE_LPG
        if (kv_fp4_) throw std::invalid_argument("DeepSeek41: --kv fp4 needs an Xe2 card");
#endif
        // Issue #505: resolve the EP transport first, with the b70_engine preflight's resolver (b70_engine exports an
        // explicit --p2p / --no-p2p as B70_TP_P2P + B70_DSV41_EP_P2P), so a typo fails before any rank buffer,
        // weight or cache exists.
        ep_p2p_mode_ = dsv41_ep::resolve_dsv41_ep_p2p_mode(false, env_flag("B70_TP_P2P", true),
                                                           std::getenv("B70_DSV41_EP_P2P"));
        ddtree_env_override_ = parse_dsv41_ddtree_override(std::getenv("B70_DSV41_DDTREE"));
        ddtree_dice_env_override_ = parse_dsv41_ddtree_override(std::getenv("B70_DSV41_DDTREE_DICE"), "B70_DSV41_DDTREE_DICE");
        // Wave-22W: both VRAM cap variables are validated against the card count before anything is allocated too.
        // A non-empty B70_DSV41_VRAM_CAP_MIB wins over the universal B70_VRAM_CAP_MIB.
        vram_cap_mib_ = dsv41_ep::parse_dsv41_vram_cap_mib(std::getenv("B70_DSV41_VRAM_CAP_MIB"), int(cards.size()));
        auto caps = dsv41_ep::resolve_dsv41_vram_caps(std::move(vram_cap_mib_), std::getenv("B70_VRAM_CAP_MIB"),
                                                      int(cards.size()));
        if (caps.overrides) std::fprintf(stderr, "[DeepSeek41] B70_DSV41_VRAM_CAP_MIB overrides B70_VRAM_CAP_MIB\n");
        vram_cap_mib_ = std::move(caps.mib);
        vram_cap_universal_ = caps.from_universal;
        if (balanced_mla_dpas_) {
            (void)dsv41_attn::dpas_detail::resolve_variant(
                static_cast<dsv41_attn::MlaDpasVariant>(balanced_mla_variant_), 1);
        }
        validate_and_plan(gguf, cards.size(), use_q8_kv);
        max_ctx = std::min(ctx_limit > 0 ? ctx_limit : 8192, cfg.max_ctx_train);
        if (max_ctx <= 0) throw std::invalid_argument("DeepSeek41: invalid context limit");
        const char* mc_env = std::getenv("B70_DSV41_MAX_CHUNK");
        explicit_max_chunk_ = mc_env && *mc_env != '\0';
        // Preserve the 512-row cap everywhere except an explicit EP2/4 cold-offload trial.
        const char* xeh = std::getenv("B70_DSV41_XEH_PATH");
        row_invariant = wide_slots_ > 1 || env_flag("B70_DSV41_ROW_INVARIANT", true);
        const char* load = std::getenv("B70_DSV41_XEH_LOAD");
        const char* save = std::getenv("B70_DSV41_XEH_SAVE");
        const bool wide = (cards.size() == 2 || cards.size() == 4) && xeh && std::string_view(xeh) == "off" &&
                          !(load && *load) && !(save && *save) &&
                          initial_mode.value_or(QualityMode::Lossless) == QualityMode::Lossless &&
                          row_invariant && env_flag("B70_DSV41_OFFLOAD_WIDE", false);
        max_chunk = std::clamp(env_int("B70_DSV41_MAX_CHUNK", kDefaultChunk), 1, wide ? kMaxChunk : kDefaultChunk);
        max_chunk = std::min({std::max(max_chunk, wide_slots_), max_ctx,
                              int(dsv41_engram::DeepSeek41EngramReader::kMaxPositions)});
        if (wide_slots_ > 1 && max_chunk < wide_slots_)
            throw std::invalid_argument("DeepSeek41: context too small for --slots");
        lossless_dual_shexp_ = env_flag("B70_DSV41_LOSSLESS_DUAL_SHEXP", true);
        balanced_fused_hits = env_flag("B70_DSV41_BALANCED_FUSED_HITS", true);
        balanced_moe_dpas_ = env_flag("B70_DSV41_BALANCED_MOE_DPAS", true);
        fused_routed_hits = env_flag("B70_DSV41_FUSED_HITS", true);
        group_routed_hits = env_flag("B70_DSV41_GROUP_EXPERT_HITS", true);
        uniform_cnt_hits = env_flag("B70_DSV41_HITS_UNIFORM_CNT", true);
        fuse_k23_hits = dsv41_hits_fuse_k23_enabled();
        hits_hist = env_flag("B70_DSV41_HITS_HIST", false);
        ep_profile = env_flag("B70_DSV41_EP_PROFILE", false);
        gpu_plan_groups = std::max(0, env_int("B70_DSV41_GPU_PLAN_GROUPS", 0));
        trace = env_flag("B70_DSV41_TRACE", false);
        packed_router_readback = env_flag("B70_DSV41_PACKED_ROUTER_READBACK", true);
        // DSpark: validate the whole draft file before any target weight is read.
        if (const char* draft = std::getenv("B70_DSV41_DSPARK_DRAFT"); draft && *draft) {
            if (wide_slots_ > 1) throw std::invalid_argument("DeepSeek41: DSpark --draft requires --slots 1");
            dspark_k_ = env_int("B70_DSV41_DSPARK_K", DeepSeek41DsparkDrafter::kBlockMax);
            if (dspark_k_ < 1 || dspark_k_ > DeepSeek41DsparkDrafter::kBlockMax)
                throw std::invalid_argument("DeepSeek41: B70_DSV41_DSPARK_K must be 1..5, got " +
                                            std::to_string(dspark_k_));
            dspark_verify_cap_ = dsv41_verify_width::parse_cap(
                std::getenv("B70_DSV41_DSPARK_VERIFY_CAP"), dspark_k_);
            dspark_verify_cap_set_ = std::getenv("B70_DSV41_DSPARK_VERIFY_CAP") != nullptr;
            ddtree_branch_ = env_int("B70_DSV41_DDTREE_BRANCH", 2);
            if (ddtree_branch_ < 1 || ddtree_branch_ > 2)
                throw std::invalid_argument("DeepSeek41: B70_DSV41_DDTREE_BRANCH must be 1 or 2");
            const auto parse_conf_env = [](const char* env_name, float& dst) {
                if (const char* raw = std::getenv(env_name); raw && *raw) {
                    char* end = nullptr;
                    const float v = std::strtof(raw, &end);
                    if (end == raw || *end != '\0' || !(v >= 0.0f && v <= 1.0f))
                        throw std::invalid_argument(std::string("DeepSeek41: ") + env_name + " must be in [0, 1]");
                    dst = v;
                }
            };
            parse_conf_env("B70_DSV41_DDTREE_MAX_CONF", ddtree_max_conf_);
            parse_conf_env("B70_DSV41_DDTREE_MIN_CONF", ddtree_min_conf_);
            parse_conf_env("B70_DSV41_DDTREE_MIN_ALT_PROB", ddtree_min_alt_prob_);
            parse_conf_env("B70_DSV41_DICE_MIN_GAIN", dice_min_gain_);
            if (dspark_verify_cap_ < dspark_k_)
                std::fprintf(stderr, "[DeepSeek41] DSpark verifier cap %d, attached draft depth %d\n",
                             dspark_verify_cap_, dspark_k_);
            dspark_header_ = DeepSeek41DsparkDrafter::validate_file(draft);
            dspark_path_ = draft;
            // A verify pass is one chunk of up to 6 rows (8 DDTree nodes). forward_chunk still bounds every chunk by the
            // context.
            max_chunk = std::max(max_chunk, kVerifyMax);
        }
        if (wide_slots_ == 1) init_prompt_lookup();
        try {
            construct(gguf, cards, initial_mode);
        } catch (...) {
            release_device_state();
            throw;
        }
    }

    ~DeepSeek41Graph() override {
        print_block_profile();
        print_dev_spans();
        if (serial_trace_ && std::fclose(serial_trace_.release()) != 0)
            std::fprintf(stderr, "[DeepSeek41] ERROR: failed to flush serial trace\n");
        if (route_trace_ && std::fclose(route_trace_.release()) != 0)
            std::fprintf(stderr, "[DeepSeek41] ERROR: failed to flush route trace\n");
        if (n_chunks && (ep_comm || epn_comm_)) {
            std::fprintf(stderr, "[DeepSeek41] %llu chunks, %llu tokens, %.3f s forward | Engram wait %.3f / %.3f ms | "
                         "handoffs %llu, routed hits %llu\n", (unsigned long long)n_chunks,
                         (unsigned long long)n_tokens, forward_s, double(engram_wait_ns[0]) * 1e-6,
                         double(engram_wait_ns[1]) * 1e-6, (unsigned long long)n_handoffs, (unsigned long long)n_hits);
            if (cone_skipped_blocks_)
                std::fprintf(stderr, "[DeepSeek41] causal_cone_pf skipped %llu block passes, %llu block rows\n",
                             (unsigned long long)cone_skipped_blocks_, (unsigned long long)cone_skipped_rows_);
            static const char* names[] = {"embd_handoff", "owner_state", "mirror", "exchange"};
            for (int p = 0; p < 4; ++p) {
                const auto& s = ep_comm ? ep_comm->stats(p) : epn_comm_->stats(p);
                std::fprintf(stderr, "[DeepSeek41]   ep %-12s calls %llu  %.3f s  %.1f MiB\n", names[p],
                             (unsigned long long)s.calls, s.seconds, double(s.bytes) / double(1u << 20));
            }
            if (ep_profile && ep_comm && ep_comm->profile_ep_enabled()) {
                try { ep_comm->wait_pending_combines(); } catch (...) {}
                const auto& sp = ep_comm->sub_profile();
                std::fprintf(stderr,
                             "[DeepSeek41] ep_profile: calls=%llu router_d2h=%.3fs pre_wait=%.3fs "
                             "dispatch_enq=%.3fs experts_wait=%.3fs combine=%.3fs",
                             (unsigned long long)sp.calls, router_d2h_s, sp.pre_wait_s,
                             sp.dispatch_enq_s, sp.experts_wait_s, sp.combine_s);
                if (sp.combine_unprofiled)
                    std::fprintf(stderr, " combine_enq=%.3fs gpu_ts_unavail=%llu",
                                 sp.combine_enq_s, (unsigned long long)sp.combine_unprofiled);
                std::fprintf(stderr, "\n");
            }
        }
        if (dspark && (spec_steps || spec_empty)) {
            const auto& s = dspark->stats();
            std::fprintf(stderr, "[DeepSeek41] spec dspark(k=%d): %llu verify steps, %llu drafted, %llu accepted "
                         "(%.1f%%), %.2f tokens/step, %llu empty drafts (%llu reject) | draft %.3f s, verify %.3f s, inject %llu rows "
                         "%.3f s\n", dspark_k_, (unsigned long long)spec_steps, (unsigned long long)spec_drafted,
                         (unsigned long long)spec_accepted,
                         spec_drafted ? 100.0 * double(spec_accepted) / double(spec_drafted) : 0.0,
                         spec_steps ? double(spec_tokens) / double(spec_steps) : 0.0, (unsigned long long)spec_empty,
                         (unsigned long long)s.rejected_nonfinite,
                         s.draft_s, spec_verify_s, (unsigned long long)s.inject_rows, s.inject_s);
        }
        if (dspark && dspark_verify_cap_ < dspark_k_ && (spec_steps || spec_empty)) {
            std::fprintf(stderr, "[DeepSeek41] DSpark cap: proposal budget %d, drafter produced %llu, target verified %llu\n",
                         dspark_verify_cap_, (unsigned long long)dspark->stats().proposed,
                         (unsigned long long)spec_drafted);
        }
        if (dspark && ddtree_trees_) {   // Wave-23K: also after a Balanced session switched back to Lossless
            std::fprintf(stderr, "[DeepSeek41] ddtree(branch=%d min_conf=%.2f max_conf=%.2f min_alt=%.2f "
                         "max_nodes=%d dpas=%d): %llu trees (%llu branched, %llu branch_wins) "
                         "dice=%d min_gain=%.2f dice_child_wins=%llu\n",
                         ddtree_branch_, double(ddtree_min_conf_), double(ddtree_max_conf_), double(ddtree_min_alt_prob_),
                         dspark_verify_cap_set_ ? dspark_verify_cap_ + 1 : dsv41_graph_detail::kVerifyMax,
                         int(balanced_mode_ && balanced_mla_dpas_ && ddtree_dpas_), (unsigned long long)ddtree_trees_,
                         (unsigned long long)ddtree_branched_, (unsigned long long)ddtree_branch_wins_,
                         int(dspark->dice_enabled()), double(dice_min_gain_), (unsigned long long)dice_child_wins_);
        }
        if (hits_hist && (hist_prefill_.moe_layers || hist_verify_.moe_layers || hist_decode_.moe_layers)) {
            auto emit = [](const char* phase, const HitsPhaseHist& h) {
                if (!h.moe_layers) return;
                const double pad_slot_pct = h.sched_slots_w17l ? 100.0 * double(h.padded_slots_w17l) / double(h.sched_slots_w17l) : 0.0;
                const double crit_time_pct = h.crit_total_us > 0.0 ? 100.0 * h.crit_padded_us / h.crit_total_us : 0.0;
                const double crit_slot_pct = h.crit_sched_slots_w17l ? 100.0 * double(h.crit_padded_slots_w17l) / double(h.crit_sched_slots_w17l) : 0.0;
                std::fprintf(stderr,
                    "[DeepSeek41] hits_hist phase=%s layers=%llu active_ranks=%llu slices=%llu mixed_slices=%llu "
                    "padded_slices=%llu hits=%llu groups=%llu sched_slots=%llu padded_slots=%llu padded_slot_pct=%.2f%% "
                    "len1=%llu len2=%llu len3=%llu len4=%llu max1=%llu max2=%llu max3=%llu max4=%llu "
                    "launches_gu=%llu launches_dn=%llu launches_q2k=%llu launches_scale=%llu "
                    "crit_us=%.1f crit_padded_us=%.1f crit_padded_time_pct=%.2f%% "
                    "crit_hits=%llu crit_sched=%llu crit_padded=%llu crit_padded_slot_pct=%.2f%%\n",
                    phase, (unsigned long long)h.moe_layers, (unsigned long long)h.active_rank_calls,
                    (unsigned long long)h.slices, (unsigned long long)h.mixed_slices,
                    (unsigned long long)h.padded_slices, (unsigned long long)h.total_hits,
                    (unsigned long long)h.total_groups, (unsigned long long)h.sched_slots_w17l,
                    (unsigned long long)h.padded_slots_w17l, pad_slot_pct,
                    (unsigned long long)h.group_len_hist[1], (unsigned long long)h.group_len_hist[2],
                    (unsigned long long)h.group_len_hist[3], (unsigned long long)h.group_len_hist[4],
                    (unsigned long long)h.slice_maxlen_hist[1], (unsigned long long)h.slice_maxlen_hist[2],
                    (unsigned long long)h.slice_maxlen_hist[3], (unsigned long long)h.slice_maxlen_hist[4],
                    (unsigned long long)h.launches_gate_up, (unsigned long long)h.launches_down_fused,
                    (unsigned long long)h.launches_down_q2k, (unsigned long long)h.launches_scale,
                    h.crit_total_us, h.crit_padded_us, crit_time_pct,
                    (unsigned long long)h.crit_hits, (unsigned long long)h.crit_sched_slots_w17l,
                    (unsigned long long)h.crit_padded_slots_w17l, crit_slot_pct);
            };
            emit("prefill", hist_prefill_);
            emit("verify", hist_verify_);
            emit("decode", hist_decode_);
        }
        print_offload_stats();
        save_xeh_profile();
        release_device_state();
    }

    DeepSeek41Graph(const DeepSeek41Graph&) = delete;
    DeepSeek41Graph& operator=(const DeepSeek41Graph&) = delete;

private:
    // Wave-22V offload telemetry (per offloading rank, summed over the run).
    void print_offload_stats() const noexcept {
        if (!offload_active_ || !n_chunks) return;
        for (int r = 0; r < n_ranks_; ++r) {
            const OffloadRank& off = offload_[size_t(r)];
            if (!off.active) continue;
            const uint64_t all = off.t0_hits + off.miss_hits;
            std::fprintf(stderr, "[DeepSeek41] offload rank %d: hits %llu resident (%llu probation) %llu staged "
                         "(%.1f%% miss) | %llu experts staged in %llu batches (%llu borrowed) | %llu promotions | "
                         "stage banks %d, probation %d per block", r, (unsigned long long)off.t0_hits,
                         (unsigned long long)off.prob_hits, (unsigned long long)off.miss_hits,
                         all ? 100.0 * double(off.miss_hits) / double(all) : 0.0,
                         (unsigned long long)off.staged_experts, (unsigned long long)off.batches,
                         (unsigned long long)off.borrow_batches, (unsigned long long)off.promotions, off.stage_banks,
                         off.prob_per_layer);
#if defined(B70_DSV41_HAS_EXPERT_TIER)
            if (off.pool) {
                const auto t2 = off.pool->tier2_stats();
                std::fprintf(stderr, " | tier2 direct %llu (%.1f MiB) buffered %llu fallbacks %llu",
                             (unsigned long long)t2.direct_reads, double(t2.direct_bytes) / double(1u << 20),
                             (unsigned long long)t2.buffered_reads, (unsigned long long)t2.fallback_events);
                std::fprintf(stderr, " | direct_bytes=%llu quartered=%llu",
                             (unsigned long long)t2.direct_bytes, (unsigned long long)off.quarter_reads);
            }
#endif
            std::fputc('\n', stderr);
        }
    }

    // Wave-22V: next launch's Tier-0 order = the loaded profile halved + this run's routed hits, written atomically
    // (XehProfile::save: temporary file + rename). Only after real tokens on a consistent state; never throws.
    void save_xeh_profile() noexcept {
#if defined(B70_DSV41_HAS_EXPERT_TIER)
        if (!xeh_observed_ || xeh_save_path_.empty() || !n_tokens || !state_valid) return;
        try {
            const auto out =
                dsv41_graph_detail::dsv41_xeh_blend(xeh_loaded_ ? &*xeh_loaded_ : nullptr, *xeh_observed_);
            const std::filesystem::path path(xeh_save_path_);
            if (path.has_parent_path()) std::filesystem::create_directories(path.parent_path());
            out.save(xeh_save_path_);
            std::fprintf(stderr, "[DeepSeek41] expert profile saved to %s (%llu tokens)\n", xeh_save_path_.c_str(),
                         (unsigned long long)n_tokens);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[DeepSeek41] %s: could not save expert profile %s: %s\n",
                         xeh_save_lenient_ ? "WARN" : "ERROR", xeh_save_path_.c_str(), e.what());
        } catch (...) {
            std::fprintf(stderr, "[DeepSeek41] %s: could not save expert profile %s\n",
                         xeh_save_lenient_ ? "WARN" : "ERROR", xeh_save_path_.c_str());
        }
#endif
    }

    // =================================================================================================================
    // Forward
    // =================================================================================================================
    // Dense dispatch follows the target pass's VerifyScope.
    void project(sycl::queue& q, const DevWeight& w, const float* x, float* y, int M, bool reuse_p = false) {
        if (balanced_mode_ && balanced_dense_dpas_ && dense_xmx_packed_ && fast_q5k_decode_ &&
            M >= 1 && M <= 8 && w.type == GGML_Q5_K &&
            dsv41_prefill_fast::try_launch_dsv41_q5k_decode(
                q, w.ptr, x, y, M, w.N, w.K, q5k_decode_exact_order_)) {
            return;
        }
        if (!balanced_mode_ && !dense_xmx_packed_ && lossless_q5k_mr_ &&
            (M >= 1 && (M <= 6 || dsv41_lossless_q5k::detail::q5k_w22l_multi_cfg(
                                      w.N, w.K, M,
                                      dsv41_lossless_q5k::detail::w22l_env_enabled(b70::kernel_plan::dsv41_plan())).r != 0)) &&
            verify_chunk_cap(M, kVerifyChunkMax) == M && w.type == GGML_Q5_K &&
            w.row_bytes == ggml_row_bytes(GGML_Q5_K, w.K) &&
            dsv41_lossless_q5k::try_launch_dsv41_lossless_q5k_multi_row(
                q, w.ptr, x, y, M, w.N, w.K, 0, b70::kernel_plan::dsv41_plan())) {
            return;
        }
        if (!balanced_mode_ && !dense_xmx_packed_ && lossless_q6k_mr_ && M >= 1 && M <= 8 &&
            verify_chunk_cap(M, kVerifyChunkMax) == M && w.type == GGML_Q6_K &&
            w.row_bytes == ggml_row_bytes(GGML_Q6_K, w.K) &&
            dsv41_lossless_q6k::try_launch_dsv41_lossless_multirow_q6k(q, w.ptr, x, y, M, w.N, w.K)) {
            return;
        }
        if (!balanced_mode_ && !dense_xmx_packed_ && lossless_q8_mr_ && M >= 1 && M <= 8 &&
            verify_chunk_cap(M, kVerifyChunkMax) == M && w.type == GGML_Q8_0 &&
            w.row_bytes == ggml_row_bytes(GGML_Q8_0, w.K) &&
            dsv41_lossless_q8_0::try_launch_dsv41_lossless_multirow_q8_0(q, w.ptr, x, y, M, w.N, w.K, 0,
                                                                         b70::kernel_plan::dsv41_plan())) {
            return;
        }
        const bool l_m32 = lossless_dense_m32_ && !balanced_mode_ && row_invariant && (verify_rows_ == 0);
        if (l_m32 && !dense_xmx_packed_ && lossless_pf_slice_ && M > 8 &&
            (w.type == GGML_Q5_K || w.type == GGML_Q6_K || w.type == GGML_Q8_0) &&
            dsv41_lossless_pf_slice::try_launch_sliced_multirow_lossless(
                q, w.type, w.ptr, w.row_bytes, x, y, M, w.N, w.K, lossless_q8_mr_)) {
            return;
        }
        dsv41_graph_detail::project_dense(q, w, x, y, M, dense_xmx_packed_, balanced_q8p_fp16_prefill_,
                                          reuse_p, l_m32, fast_kquant_prefill_);
    }

    bool bf16_verify_dpas_active(int M) const noexcept {
        return balanced_mode_ && bal_bf16_verify_dpas_ && dsv41_graph_detail::bf16_dense_xmx_enabled() &&
               M >= 1 && M <= 8 && verify_chunk_cap(M, kVerifyChunkMax) == M;
    }

    bool bf16_scratch_ok(const Rank& rk, int K) const noexcept {
        return rk.q5k_hf && size_t(max_chunk) * dsv41_graph_detail::kOCat >= size_t(2) * 8 * K;
    }

    void project_bf16_scratch(sycl::queue& q, const Rank& rk, const DevWeight& w,
                              const float* x, float* y, int M) {
        if (bf16_verify_dpas_active(M) && w.type == GGML_BF16 &&
            w.row_bytes == ggml_row_bytes(GGML_BF16, w.K) && bf16_scratch_ok(rk, w.K) &&
            dsv41_bf16_dense::use_gemm(M, w.N, w.K) &&
            try_launch_bf16_xmx_gemm_m8(q, w.ptr, x, rk.q5k_hf, y, M, w.N, w.K))
            return;
        project(q, w, x, y, M);
    }

    bool fast_q8p(int M) const {
        return fast_q8p_prefill_ && dense_xmx_packed_ && balanced_q8p_fp16_prefill_ && M >= 33 && !verify_mode_on();
    }

    // Wave-28B: deepseek41_q8p_int8_fast.hpp. Every caller sits inside the FP16 path it replaces, after that path's
    // shape checks, and puts the int8 rows in scratch the FP16 path leaves idle. Never Lossless, never a verify pass.
    bool use_q8p_int8(int M) const noexcept {
#if defined(B70_SHARED_HOST_ONLY) || defined(B70_XE_LPG)
        (void)M;
        return false;
#else
        return q8p_int8_xmx_ && balanced_mode_ && balanced_dense_dpas_ && dense_xmx_packed_ && M >= 17 &&
               verify_rows_ == 0 && !verify_tree_active_ && !verify_mode_on();
#endif
    }
    // Wave-28C: same scope as use_q8p_int8, for the routed experts. Exclude offloading ranks so probation
    // promotions cannot merge inline FP16 subplans into one uploaded INT8 plan under the same HostCacheKey.
    bool offload_any() const noexcept {
        for (int r = 0; r < n_ranks_; ++r)
            if (offload_[size_t(r)].active) return true;
        return false;
    }
    // Wave-28G: the scope in which deepseek41_mla_int8_fast.hpp may replace the shipped MLA launches.
    bool use_mla_fast() const noexcept {
#if defined(B70_SHARED_HOST_ONLY) || defined(B70_XE_LPG)
        return false;
#else
        return mla_fast_ && balanced_mode_ && balanced_mla_dpas_ && !mla_h64_split_ &&
               balanced_mla_variant_ == static_cast<int>(dsv41_attn::MlaDpasVariant::H32_SPLIT_SLM) && !offload_any();
#endif
    }
    // Wave-29G audit: shared eligibility predicate for both startup banner and HostCacheKey bits 20/21.
    bool mla_single_pq_path_ok() const noexcept {
#if defined(B70_SHARED_HOST_ONLY) || defined(B70_XE_LPG)
        return false;
#else
        const bool wide_ok = wide_attn_batch_ && mla_direct_ && mla_wide_h64_ && woa_fuse_ &&
                             (q6k5k_int8_xmx_ || (q8p_int8_xmx_ && q8p_mla_pack_ && fast_q8p_prefill_ && balanced_q8p_fp16_prefill_));
        return mla_fused_q5k_pack_ && (mla_ragged_h64_ || wide_ok);
#endif
    }
    bool mla_single_p_effective() const noexcept {
#if defined(B70_SHARED_HOST_ONLY) || defined(B70_XE_LPG)
        return false;
#else
        return use_mla_fast() && mla_single_p_ && mla_single_pq_path_ok();
#endif
    }
    bool mla_single_q_effective() const noexcept {
#if defined(B70_SHARED_HOST_ONLY) || defined(B70_XE_LPG)
        return false;
#else
        return mla_single_p_effective() && mla_single_q_;
#endif
    }
    // Wave-29M: also the startup banner. Always false in Lossless (use_mla_fast needs balanced_mode_).
    bool mla_q_hf_effective() const noexcept {
#if defined(B70_SHARED_HOST_ONLY) || defined(B70_XE_LPG)
        return false;
#else
        return mla_q_hf_ && mla_single_q_effective() && use_mla_fast() && !verify_mode_on() &&
               (use_q8p_int8(256) || use_q6k5k_int8(256)) &&
               (mla_ragged_h64_ || (wide_attn_batch_ && mla_direct_ && mla_wide_h64_ && mla_fuse_ring_)) &&
               mla_local_mem_128k_;
#endif
    }
    // The prefill MLA of b on M rows is RaggedH64Kernel<false, false>, whatever its queries are: it may get FP16 queries or no
    // out_sx. mla_packed: pick_mla_packed() of attention(). The launcher throws where this is wrong.
    bool can_mla_ragged_strict(const sycl::queue& q, const Block& b, const Rank& rk, int M, bool mla_packed) const {
#if defined(B70_SHARED_HOST_ONLY) || defined(B70_XE_LPG)
        (void)q; (void)b; (void)rk; (void)M; (void)mla_packed;
        return false;
#else
        return mla_packed && mla_q_hf_effective() && !wide_step_active_ && !verify_tree_active_ && verify_rows_ == 0 &&
               M <= max_chunk && dsv41_q8p_int8::al64(rk.attn) &&
               (!b.ratio || dsv41_q8p_int8::al64(topk_rows[size_t(b.topk_src)])) &&
               dsv41_mla_fast::q_hf_ragged_ok(q, reinterpret_cast<const sycl::half*>(rk.q), M, mla_ragged_h64_, mla_single_p_,
                                              mla_single_q_);
#endif
    }
    // wq_b may leave FP16 rows in the front half of rk.q: an INT8 wq_b that can write them, and an MLA that can only be one of the
    // two kernels that read them. Asked before wq_b runs; attention() throws if the MLA then takes another path.
    bool can_mla_q_hf(const sycl::queue& q, const Block& b, const Rank& rk, int M, bool mla_packed) const {
#if defined(B70_SHARED_HOST_ONLY) || defined(B70_XE_LPG)
        (void)q; (void)b; (void)rk; (void)M; (void)mla_packed;
        return false;
#else
        using namespace dsv41_graph_detail;
        if (!mla_q_hf_effective() || verify_tree_active_ || verify_rows_ != 0) return false;
        const bool q8 = b.wq_b.type == GGML_Q8_0_P && b.wq_b.N == kQDim && b.wq_b.K == kQLora && use_q8p_int8(M) &&
                        dsv41_q8p_int8::wqb_hf_wins(M);
        const bool q6 = xmx_kquant(b.wq_b, GGML_Q6_K, kQDim, kQLora) && use_q6k5k_int8(M) && dsv41_q6k5k_int8::wqb_hf_wins(M);
        if (!q8 && !q6) return false;
        if (!wide_step_active_) return can_mla_ragged_strict(q, b, rk, M, mla_packed);
        return wide_attn_batch_ && M <= kWide && can_fuse_woa_int8(q, b, rk, M) &&
               dsv41_mla_fast::q_hf_wide_ok(q, wide_attn_slots(b, M), reinterpret_cast<const sycl::half*>(rk.q), rk.kv, M,
                                            b.ratio, mla_direct_, mla_wide_h64_, mla_fuse_ring_, mla_single_p_, mla_single_q_);
#endif
    }
    template <class Slots>
    static void set_wide_rows(Slots& slots, int m, const dsv41_attn::CompRows& rows) {
        slots.comp_rows_f16[m] = rows.f16;
        if (rows.is_fp4()) {
            slots.fp4.slab[m] = rows.fp4;
            slots.fp4.rows = rows.rows;   // the same for every slot of a source
        }
    }
    // The MLA arguments of the M rows of a wide step. k_sel is final only after the top-k of b's source block.
    dsv41_attn::WideAttnSlots wide_attn_slots(const Block& b, int M) const {
        using namespace dsv41_graph_detail;
        dsv41_attn::WideAttnSlots slots{};
        for (int m = 0; m < M; ++m) {
            const int s = wide_row_slots_[m], p = wide_row_pos_[m];
            slots.ring_f16[m] = slot_windows_[s][b.il].ring_f16;
            if (b.ratio) set_wide_rows(slots, m, comp_rows_for_slot(b, s));
            slots.pos[m] = p;
            slots.prev[m] = std::min(p, kSwa - 1);
            slots.k_sel[m] = b.ratio ? wide_k_sel_[b.topk_src][m] : 0;
            slots.n_comp[m] = b.ratio ? (p + 1) / b.ratio : 0;
        }
        return slots;
    }
    // Wave-28H: rk.streams / rk.cur keep their bits; the next pre / post / comb move by rounding (relL2 about 2e-7).
    // The partial dots go to rk.q, whose last reader is the attention sublayer. False: nothing was submitted.
    bool try_hc_fast(sycl::queue& q, Rank& rk, int M, const float* f, const float* post, const float* comb,
                     const float* pre_next, const float* norm_w, const float* fn, const float* scale, const float* base,
                     float* out_pre, float* out_post, float* out_comb, int8_t* i8_x = nullptr, float* i8_s = nullptr) const {
#if defined(B70_SHARED_HOST_ONLY) || defined(B70_XE_LPG)
        (void)q; (void)rk; (void)M; (void)f; (void)post; (void)comb; (void)pre_next; (void)norm_w; (void)fn;
        (void)scale; (void)base; (void)out_pre; (void)out_post; (void)out_comb; (void)i8_x; (void)i8_s;
        return false;
#else
        if (use_hc_pf_1pass(M))   // Wave-49A: no INT8 rows here, can_prequant_qkv declines above 128 rows
            return !i8_x && !i8_s &&
                   dsv41_hc_fast::try_pf_combine_norm_mix(q, f, rk.streams, post, comb, pre_next, norm_w, rk.cur, fn, scale,
                                                          base, out_pre, out_post, out_comb, rk.q,
                                                          size_t(max_chunk) * dsv41_graph_detail::kQDim, uint32_t(M),
                                                          rms_eps, hc_eps, hc_iters);
        return use_hc_fast(M) &&
               dsv41_hc_fast::try_combine_norm_mix(q, f, rk.streams, post, comb, pre_next, norm_w, rk.cur, fn, scale, base,
                                                   out_pre, out_post, out_comb, rk.q,
                                                   size_t(max_chunk) * dsv41_graph_detail::kQDim, uint32_t(M), rms_eps,
                                                   hc_eps, hc_iters, i8_x, i8_s);
#endif
    }
    bool use_hc_fast(int M) const noexcept {
#if defined(B70_SHARED_HOST_ONLY) || defined(B70_XE_LPG)
        (void)M;
        return false;
#else
        return hc_fast_ && M >= int(dsv41_hc_fast::kMinM) && M <= int(dsv41_hc_fast::kMaxM) && balanced_mode_ &&
               fast_hc_ && hc_dpas_mix_ && hc_fuse_post_collapse_ && !offload_any() && verify_rows_ == 0 &&
               !verify_tree_active_ && !verify_mode_on();
#endif
    }
    // Wave-49A: hc_dpas_mix_ and M >= 160 select MixSinglePass on the shipped path, whose bits the new step keeps.
    bool use_hc_pf_1pass(int M) const noexcept {
#if defined(B70_SHARED_HOST_ONLY) || defined(B70_XE_LPG)
        (void)M;
        return false;
#else
        return hc_fast_ && hc_pf_1pass_ && M > 0 && dsv41_hc_fast::pf_combine_rows_win(uint32_t(M)) && balanced_mode_ &&
               fast_hc_ && hc_dpas_mix_ && hc_fuse_post_collapse_ && !offload_any() && verify_rows_ == 0 &&
               !verify_tree_active_ && !verify_mode_on();
#endif
    }
    // Wave-29C: the attention mix and collapse of a block whose streams are up to date. rk.q as in try_hc_fast.
    bool try_hc_entry_fast(sycl::queue& q, const Block& b, Rank& rk, int M) {
#if defined(B70_SHARED_HOST_ONLY) || defined(B70_XE_LPG)
        (void)q; (void)b; (void)rk; (void)M;
        return false;
#else
        if (!use_hc_entry_fast(M)) return false;
        dsv41_q8p_int8::Rows r{};
        if (can_prequant_qkv(q, b, rk, M)) r = dsv41_q8p_int8::rows_at(rk.attn, M, dsv41_graph_detail::kEmbd);
        if (!dsv41_hc_fast::try_norm_mix(q, rk.streams, rk.pre_prev, b.attn_norm, rk.cur, b.hc_attn_fn, b.hc_attn_scale,
                                         b.hc_attn_base, rk.pre_a, rk.post_a, rk.comb_a, rk.q,
                                         size_t(max_chunk) * dsv41_graph_detail::kQDim, uint32_t(M), rms_eps, hc_eps,
                                         hc_iters, r.x, r.scale))
            return false;
        next_qkv_i8_ready_ = r.x != nullptr;
        next_qkv_i8_m_ = r.x ? M : 0;
        next_qkv_i8_il_ = r.x ? b.il : -1;
        return true;
#endif
    }
    bool use_hc_entry_fast(int M) const noexcept { return hc_entry_fast_ && use_hc_fast(M); }
    bool use_commit_kv_fast() const noexcept {
#if defined(B70_SHARED_HOST_ONLY) || defined(B70_XE_LPG)
        return false;
#else
        return commit_kv_dpas_fast_ && balanced_mode_ && f32_dpas_ && !offload_any() && verify_rows_ == 0 &&
               !verify_tree_active_ && !verify_mode_on();
#endif
    }
    bool use_f32_fast() const noexcept {
#if defined(B70_SHARED_HOST_ONLY) || defined(B70_XE_LPG)
        return false;
#else
        return f32_fast_ && f32_shadows_ready_ && balanced_mode_ && f32_dpas_ && !offload_any() && verify_rows_ == 0 &&
               !verify_tree_active_ && !verify_mode_on();
#endif
    }
#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)
    dsv41_moe_int8::Options moe_int8_options() const noexcept {
        return dsv41_moe_int8::Options{.v2 = moe_v2_, .v3 = moe_v3_, .v4 = moe_v4_, .v5 = moe_v5_, .tok300 = tok_rows_300_,
                                       .tok512 = tok_rows_512_, .iq2xs_m512 = moe_iq2xs_m512_, .iq2xxs_tok512 = moe_iq2xxs_tok512_};
    }
    // Wave-28Z: the block's owner rounds the routed rows for every rank if some rank can read them.
    bool preexport_moe_i8(const Block& b, int M, const float* x) {
        if (!ep_comm->preexport_i8_enabled() || !use_moe_int8(M)) return false;
        bool any = false;
        for (const ExpertBank& e : experts[size_t(b.il)])
            any = any || (e.gate.n_experts > 0 &&
                          dsv41_moe_int8::tok_formats(e.gate.type, e.down.type, M, moe_iq2s_int8_xmx_, moe_int8_options()));
        static_assert(dsv41_ep::Ep6TokenRows::kRow == dsv41_moe_int8::kTokRow);
        return any && ep_comm->try_enqueue_preexport_x_i8(b.owner, x, M, [M](sycl::queue& oq, const float* src, uint8_t* t, sycl::half* h) {
            return dsv41_moe_int8::launch_export(oq, src, t, h, M);
        });
    }
#else
    bool preexport_moe_i8(const Block&, int, const float*) { return false; }
#endif
    bool use_moe_int8(int M) const noexcept {
#if defined(B70_SHARED_HOST_ONLY) || defined(B70_XE_LPG)
        (void)M;
        return false;
#else
        return moe_int8_xmx_ && balanced_mode_ && balanced_moe_dpas_ && !offload_any() &&
               M >= dsv41_moe_int8::kMinRows && verify_rows_ == 0 && !verify_tree_active_ && !verify_mode_on();
#endif
    }
    // Wave-29K: shared eligibility predicate for startup banner and HostCacheKey bit 23: some block's owner exports token rows for a
    // pass that B70_DSV41_TOK_ROWS_512=0 keeps on FP16 rows. Always false in Lossless (balanced_mode_ == false).
    bool tok_rows_512_effective() const noexcept {
#if defined(B70_SHARED_HOST_ONLY) || defined(B70_XE_LPG)
        return false;
#else
        if (!tok_rows_512_ || !tok_rows_300_ || !balanced_mode_ || !moe_int8_xmx_ || !balanced_moe_dpas_ || offload_any() ||
            !ep_fp16_pull_ || !ep_comm || !ep_comm->preexport_i8_enabled() || ep_comm->p2p_edge_count() == 0)
            return false;
        const int probe_m = std::min(max_chunk, dsv41_moe_int8::kMaxRowsTok512);
        if (probe_m <= dsv41_moe_int8::kMaxRowsTokAll && !(ranks[0].dpas_ws.m16 && ranks[0].dpas_ws.packed_lut))
            return false;
        const auto opt = moe_int8_options();
        for (const auto& layer : experts)
            for (const ExpertBank& e : layer)
                if (e.gate.n_experts > 0 && dsv41_moe_int8::tok_tall_wins(e.gate.type, opt) &&
                    (e.down.type != GGML_IQ2_XS ||
                     (opt.iq2xs_m512 && probe_m > dsv41_moe_int8::kMaxRowsIq2xsDownV4)) &&
                    dsv41_moe_int8::tok_formats(e.gate.type, e.down.type, probe_m, moe_iq2s_int8_xmx_, opt))
                    return true;
        return false;
#endif
    }
    bool iq2xxs_tok512_effective() const noexcept {
#if defined(B70_SHARED_HOST_ONLY) || defined(B70_XE_LPG)
        return false;
#else
        if (!moe_iq2xxs_tok512_ || !tok_rows_512_effective()) return false;
        const int probe_m = std::min(max_chunk, dsv41_moe_int8::kMaxRowsTok512);
        const auto opt = moe_int8_options();
        for (const auto& layer : experts)
            for (const ExpertBank& e : layer)
                if (e.gate.n_experts > 0 && e.gate.type == GGML_IQ2_XXS && e.down.type != GGML_IQ2_XS &&
                    dsv41_moe_int8::tok_formats(e.gate.type, e.down.type, probe_m, moe_iq2s_int8_xmx_, opt))
                    return true;
        return false;
#endif
    }
    // Wave-29G audit: shared eligibility predicate for startup banner and HostCacheKey bit 22 (matches static cfg + banks).
    bool moe_v5_effective() const noexcept {
#if defined(B70_SHARED_HOST_ONLY) || defined(B70_XE_LPG)
        return false;
#else
        if (!moe_int8_xmx_ || !balanced_mode_ || !balanced_moe_dpas_ || offload_any() ||
            !moe_iq2s_int8_xmx_ || !moe_v2_ || !moe_v3_ || !moe_v4_ || !moe_v5_ ||
            max_chunk < dsv41_moe_int8::kMinRowsV5)
            return false;
        const int probe_m = dsv41_moe_int8::kMinRowsV5;
        for (const auto& layer : experts)
            for (const ExpertBank& e : layer)
                if (e.gate.n_experts > 0 && dsv41_moe_int8::unsplit_wins(e.gate.type, probe_m) &&
                    dsv41_moe_int8::down_wins(e.down.type, probe_m, moe_iq2s_int8_xmx_, true, true, true))
                    return true;
        return false;
#endif
    }
    // cat_hf [M, kOCat] is the front half of the FP32 cat; the int8 rows go behind it.
    bool try_wo_b_int8(sycl::queue& q, const DevWeight& b, sycl::half* cat_hf, float* out, int M) const {
#if defined(B70_SHARED_HOST_ONLY) || defined(B70_XE_LPG)
        (void)q; (void)b; (void)cat_hf; (void)out; (void)M;
        return false;
#else
        return use_q8p_int8(M) && b.type == GGML_Q8_0_P &&
               dsv41_q8p_int8::try_wo_b(q, b.ptr, cat_hf, cat_hf + size_t(M) * dsv41_graph_detail::kOCat, out, M);
#endif
    }
    // attn_hf [M, kQDim] is the front half of an FP32 [M, kQDim] buffer.
    bool try_wo_a_int8(sycl::queue& q, const DevWeight& a, sycl::half* attn_hf, sycl::half* cat_hf, int M) const {
#if defined(B70_SHARED_HOST_ONLY) || defined(B70_XE_LPG)
        (void)q; (void)a; (void)attn_hf; (void)cat_hf; (void)M;
        return false;
#else
        return use_q8p_int8(M) &&
               dsv41_q8p_int8::try_wo_a(q, a.ptr, attn_hf, attn_hf + size_t(M) * dsv41_graph_detail::kQDim, cat_hf, M);
#endif
    }
    // The int8 rows take rk.attn, idle until the q_a norm writes the FP16 qr there. prequant: they are there already.
    bool try_dual_qkv_int8(sycl::queue& q, const Block& b, Rank& rk, int M, bool prequant) const {
#if defined(B70_SHARED_HOST_ONLY) || defined(B70_XE_LPG)
        (void)q; (void)b; (void)rk; (void)M; (void)prequant;
        return false;
#else
        namespace i8 = dsv41_q8p_int8;
        return use_q8p_int8(M) &&
               ((prequant && i8::try_dual_qkv_prequant(q, b.wq_a.ptr, b.wkv.ptr,
                                                       i8::rows_at(rk.attn, M, dsv41_graph_detail::kEmbd), rk.qa, rk.kv_raw, M)) ||
                i8::try_dual_qkv(q, b.wq_a.ptr, b.wkv.ptr, rk.cur, rk.attn, rk.qa, rk.kv_raw, M));
#endif
    }
    // Wave-29A: attention(b) will take the INT8 dual QKV on M rows, so the HC step before it may round them into rk.attn.
    // A wrong yes only costs the rounding: attention() quantizes rk.cur itself unless both agree.
    bool can_prequant_qkv(const sycl::queue& q, const Block& b, const Rank& rk, int M) const {
#if defined(B70_SHARED_HOST_ONLY) || defined(B70_XE_LPG)
        (void)q; (void)b; (void)rk; (void)M;
        return false;
#else
        using namespace dsv41_graph_detail;
        namespace i8 = dsv41_q8p_int8;
        if (!hc_qkv_i8_fuse_ || !balanced_mode_ || !dsv41_hc_fast::i8_rows_win(uint32_t(M)) || M > max_chunk || !i8::al64(rk.attn))
            return false;
        const auto r = i8::rows_at(rk.attn, M, kEmbd);
        if (b.wq_a.type == GGML_Q8_0_P && b.wkv.type == GGML_Q8_0_P)
            return use_q8p_int8(M) && (M <= 32 ? use_bal_m32(M) : q8p_pf_fast_ && fast_q8p(M) && balanced_moe_dpas_) &&
                   i8::can_dual_qkv_prequant(q, b.wq_a.ptr, b.wkv.ptr, r, rk.qa, rk.kv_raw, M);
        return use_q6k5k_int8(M) && xmx_kquant(b.wq_a, GGML_Q6_K, kQLora, kEmbd) &&
               xmx_kquant(b.wkv, GGML_Q6_K, kHeadDim, kEmbd) &&
               dsv41_q6k5k_int8::can_dual_qkv_prequant(q, b.wq_a.ptr, b.wkv.ptr, r, rk.qa, rk.kv_raw, M);
#endif
    }
    // The hand-over of can_prequant_qkv. Whoever leaves the block loop early (an exception, reset) drops it.
    void clear_next_qkv_i8() noexcept {
        next_qkv_i8_ready_ = false;
        next_qkv_i8_m_ = 0;
        next_qkv_i8_il_ = -1;
    }
    // The filled [M, 64] RoPE table, null if declined. It normally takes rk.cat, which wo_a overwrites in every block.
    // A wide step's positions are fixed and its top-k uses only the first M rows of sel_scores, so the next row keeps
    // the step's two tables (ratio 0; ratios 1 and 2 share one) for every block of the rank. A selection row is 4608 floats:
    // two tables of 32 rows fit behind the M rows, but more slots reach further, so ask for their real size.
    const float* rope_cs_table(sycl::queue& q, const Block& b, Rank& rk, int pos0, int M, const int32_t* tree_pos) const {
        float* cs = rk.cat;
        bool* ready = nullptr;
        if (rope_cs_reuse_ && wide_step_active_ && tree_pos && M <= dsv41_attn::kMaxWideSlots && rk.sel_scores &&
            uintptr_t(rk.sel_scores) % 64 == 0 && rk.sel_cap >= dsv41_attn::select_scratch_floats_needed(M + 1) &&
            (M <= 32 || rk.sel_cap >= dsv41_attn::select_scratch_floats_needed(M) + 2 * 64 * size_t(M))) {
            cs = rk.sel_scores + dsv41_attn::select_scratch_floats_needed(M) + (b.ratio ? 64 * size_t(std::max(32, M)) : 0);
            ready = &rk.rope_cs_ready[b.ratio != 0];
            if (*ready) return cs;
        }
        if (!dsv41_unsloth_bal::try_launch_rope_cs_table(q, cs, pos0, M, b.ratio, tree_pos)) return nullptr;
        if (ready) *ready = true;
        return cs;
    }
    // qr_hf [M, kQLora] with at least twice its size behind it; cs is the filled RoPE table.
    // q_hf (Wave-29M, can_mla_q_hf): FP16 rows at the front of rk.q instead of FP32.
    bool try_wqb_rope_int8(sycl::queue& q, const Block& b, Rank& rk, sycl::half* qr_hf, const float* cs, int M, bool q_hf) const {
#if defined(B70_SHARED_HOST_ONLY) || defined(B70_XE_LPG)
        (void)q; (void)b; (void)rk; (void)qr_hf; (void)cs; (void)M; (void)q_hf;
        return false;
#else
        using namespace dsv41_graph_detail;
        auto* const scratch = qr_hf + size_t(M) * kQLora;
        return use_q8p_int8(M) && b.wq_b.N == kQDim && b.wq_b.K == kQLora &&
               (q_hf ? dsv41_q8p_int8::try_wqb_rope(q, b.wq_b.ptr, qr_hf, scratch, reinterpret_cast<sycl::half*>(rk.q), cs, M)
                     : dsv41_q8p_int8::try_wqb_rope(q, b.wq_b.ptr, qr_hf, scratch, rk.q, cs, M));
#endif
    }
    // Wave-28X: q_a norm, KV norm + RoPE, and wq_b + RoPE in two launches: the norm leaves the INT8 rows of qr in rk.attn,
    // where try_wqb_rope_int8 / try_wqb_rope_q6k_int8 would put them. q8: a Q8_0_P block that takes the INT8 wq_b.
    // The RoPE table goes first, so false means that rk.qr, rk.kv and rk.q are untouched.
    // q_hf as in try_wqb_rope_int8.
    bool try_qa_norm_i8_wqb(sycl::queue& q, const Block& b, Rank& rk, bool q8, int pos0, int M, const int32_t* tree_pos,
                            bool q_hf) const {
#if defined(B70_SHARED_HOST_ONLY) || defined(B70_XE_LPG)
        (void)q_hf; (void)q; (void)b; (void)rk; (void)q8; (void)pos0; (void)M; (void)tree_pos;
        return false;
#else
        using namespace dsv41_graph_detail;
        if (!qa_norm_i8_fuse_ || !dsv41_q8p_int8::qa_norm_i8_wins(M) || M > max_chunk || b.wq_b.N != kQDim || b.wq_b.K != kQLora) return false;
        q8 = q8 && use_q8p_int8(M) && b.wq_b.type == GGML_Q8_0_P;
        if (!q8 && !(use_q6k5k_int8(M) && xmx_kquant(b.wq_b, GGML_Q6_K, kQDim, kQLora))) return false;
        if (!rk.attn) return false;
        const auto r = dsv41_q8p_int8::rows_at(rk.attn, M, kQLora);
        if (!dsv41_attn::detail::valid_qkv_norm_rope_io(rk.qa, b.q_a_norm, rk.qr, rk.kv_raw, b.kv_norm, rk.kv, M, pos0,
                                                        b.ratio, rms_eps, nullptr, nullptr, tree_pos, r.x, r.scale))
            return false;
        const float* cs = rope_cs_table(q, b, rk, pos0, M, tree_pos);
        const auto can = [&](const auto* y) {
            return q8 ? dsv41_q8p_int8::can_wqb_rope_prequant(q, b.wq_b.ptr, r, y, cs, M)
                      : dsv41_q6k5k_int8::can_wqb_rope_prequant(q, b.wq_b.ptr, r, y, cs, M);
        };
        const auto run = [&](auto* y) {
            return q8 ? dsv41_q8p_int8::try_wqb_rope_prequant(q, b.wq_b.ptr, r, y, cs, M)
                      : dsv41_q6k5k_int8::try_wqb_rope_prequant(q, b.wq_b.ptr, r, y, cs, M, dense_v2_);
        };
        auto* const y_hf = reinterpret_cast<sycl::half*>(rk.q);
        if (!cs || !(q_hf ? can(y_hf) : can(rk.q))) return false;
        dsv41_attn::launch_dsv41_qa_kv_norm_rope(q, rk.qa, b.q_a_norm, rk.qr, rk.kv_raw, b.kv_norm, rk.kv, M, pos0, b.ratio,
                                                 rms_eps, nullptr, nullptr, tree_pos, r.x, r.scale);
        if (!(q_hf ? run(y_hf) : run(rk.q)))
            throw std::logic_error("DeepSeek41: validated INT8 wq_b declined");
        return true;
#endif
    }
    // sh_gate / sh_up into rk.sh_g / rk.sh_u; the int8 rows take rk.sh_a, which the SwiGLU then overwrites.
    bool try_shexp_gate_up_int8(sycl::queue& q, const Block& b, Rank& rk, int M) const {
#if defined(B70_SHARED_HOST_ONLY) || defined(B70_XE_LPG)
        (void)q; (void)b; (void)rk; (void)M;
        return false;
#else
        using namespace dsv41_graph_detail;
        const auto ok = [](const DevWeight& w, int N, int K) {
            return w.type == GGML_Q8_0_P && w.N == N && w.K == K && w.row_bytes == size_t(K / 32 * 34);
        };
        return use_q8p_int8(M) && ok(b.sh_gate, kFf, kEmbd) && ok(b.sh_up, kFf, kEmbd) &&
               dsv41_q8p_int8::try_shexp_gate_up(q, b.sh_gate.ptr, b.sh_up.ptr, rk.cur, rk.sh_a, rk.sh_g, rk.sh_u, M);
#endif
    }

    // Wave-30A / 43A: register-tiled Q8_0 / Q5_K / Q6_K Lossless prefill, inside the lossless prefill slices only. Same bits
    // as M = 1, so no HostCacheKey bit. The banner reports whether this graph's Lossless prefill can reach it.
    bool ll_pf_fast_effective() const noexcept {
#if defined(B70_SHARED_HOST_ONLY) || defined(B70_XE_LPG) || defined(B70_NO_FMA) || defined(INK_NO_FMA)
        return false;
#else
        if (balanced_mode_ || !row_invariant || dense_xmx_packed_ || !lossless_pf_slice_ || max_chunk < 17 ||
            !dsv41_ll_pf_fast::env_enabled())
            return false;
        const bool q8 = dsv41_lossless_pf_slice::pf_fast_q8() &&
                        ((lossless_q8_mr_ && (lossless_dense_m32_ || lossless_dual_shexp_)) ||
                         (lossless_dual_qkv_ && lossless_q8_dual_qkv_));
        const bool q5 = dsv41_lossless_pf_slice::pf_fast_q5k() && lossless_dual_shexp_;
        const bool q6 = dsv41_ll_pf_fast::q6k_env_enabled() && dsv41_lossless_pf_slice::pf_fast_q5k() &&
                        (lossless_dense_m32_ ||
                         (lossless_dual_qkv_ &&
                          max_chunk >= dsv41_ll_pf_fast::min_m(dsv41_ll_pf_fast::Family::q6k_dual_qkv)));
        return q8 || q5 || q6;
#endif
    }
    // Wave-33A: ESIMD routed-expert Lossless prefill in front of the grouped prefill launchers of
    // deepseek41_lossless_hits_mr.hpp. Same bits, so no HostCacheKey bit. Banner only.
    bool ll_moe_pf_fast_effective() const noexcept {
#if defined(B70_SHARED_HOST_ONLY) || defined(B70_XE_LPG) || defined(B70_NO_FMA) || defined(INK_NO_FMA)
        return false;
#else
        return !balanced_mode_ && row_invariant && fused_routed_hits && group_routed_hits && lossless_hits_mr_ &&
               lossless_hits_mr_pf_ && dsv41_ll_moe_pf_fast::env_enabled();
#endif
    }
    // Wave-29L: also the startup banner. Always false in Lossless (balanced_mode_ == false).
    bool dual_sh_fuse_effective() const noexcept {
#if defined(B70_SHARED_HOST_ONLY) || defined(B70_XE_LPG)
        return false;
#else
        return dual_sh_fuse_ && (use_q8p_int8(33) || use_q6k5k_int8(33));
#endif
    }
    // Quantization, sh_gate, sh_up and SwiGLU into the FP16 rows of rk.sh_a. The int8 rows take rk.sh_g (9216 B per row, 5248
    // needed at most), because rk.sh_a is now the output; rk.sh_u stays idle.
    bool try_dual_sh_int8(sycl::queue& q, const Block& b, Rank& rk, int M) const {
#if defined(B70_SHARED_HOST_ONLY) || defined(B70_XE_LPG)
        (void)q; (void)b; (void)rk; (void)M;
        return false;
#else
        using namespace dsv41_graph_detail;
        const auto ok = [](const DevWeight& w, int N, int K) {
            return w.type == GGML_Q8_0_P && w.N == N && w.K == K && w.row_bytes == size_t(K / 32 * 34);
        };
        return dual_sh_fuse_effective() && use_q8p_int8(M) && ok(b.sh_gate, kFf, kEmbd) && ok(b.sh_up, kFf, kEmbd) &&
               dsv41_q8p_int8::try_dual_sh(q, b.sh_gate.ptr, b.sh_up.ptr, rk.cur, rk.sh_g,
                                           reinterpret_cast<sycl::half*>(rk.sh_a), b.clamp_shexp, M);
#endif
    }
    // rk.sh_g / rk.sh_u -> FP16 rows a, and with sx their block sums; the vectorized launch where it is faster.
    bool try_swiglu_f16_fast(sycl::queue& q, const Block& b, Rank& rk, sycl::half* a, float* sx, int M) const {
#if defined(B70_SHARED_HOST_ONLY) || defined(B70_XE_LPG)
        (void)q; (void)b; (void)rk; (void)a; (void)sx; (void)M;
        return false;
#else
        return dual_sh_fuse_effective() && dsv41_q8p_int8::try_swiglu_f16(q, rk.sh_g, rk.sh_u, a, sx, b.clamp_shexp, M);
#endif
    }

    // Wave-28E: use_q8p_int8's scope for the XMX-packed Q6_K / Q5_K blocks, without offloading ranks. A wide step of
    // 17..32 rows also follows B70_DSV41_BAL_M32_FAST_Q8P, like the other M32 launches.
    bool use_q6k5k_int8(int M) const noexcept {
#if defined(B70_SHARED_HOST_ONLY) || defined(B70_XE_LPG)
        (void)M;
        return false;
#else
        return q6k5k_int8_xmx_ && balanced_mode_ && balanced_dense_dpas_ && dense_xmx_packed_ && M >= 17 &&
               !offload_any() && verify_rows_ == 0 && !verify_tree_active_ && !verify_mode_on() &&
               (M > 32 || !wide_step_active_ || use_bal_m32(M));
#endif
    }
    static bool xmx_kquant(const DevWeight& w, uint32_t type, int N, int K) {
        return w.type == type && w.N == N && w.K == K && w.row_bytes == ggml_row_bytes(type, K);
    }
    // The int8 rows take rk.attn, idle until the MLA writes it.
    bool try_dual_qkv_q6k_int8(sycl::queue& q, const Block& b, Rank& rk, int M, bool prequant) const {
#if defined(B70_SHARED_HOST_ONLY) || defined(B70_XE_LPG)
        (void)q; (void)b; (void)rk; (void)M; (void)prequant;
        return false;
#else
        using namespace dsv41_graph_detail;
        return use_q6k5k_int8(M) && xmx_kquant(b.wq_a, GGML_Q6_K, kQLora, kEmbd) &&
               xmx_kquant(b.wkv, GGML_Q6_K, kHeadDim, kEmbd) &&
               ((prequant && dsv41_q6k5k_int8::try_dual_qkv_prequant(q, b.wq_a.ptr, b.wkv.ptr,
                                                                     dsv41_q8p_int8::rows_at(rk.attn, M, kEmbd), rk.qa,
                                                                     rk.kv_raw, M, dense_v2_)) ||
                dsv41_q6k5k_int8::try_dual_qkv(q, b.wq_a.ptr, b.wkv.ptr, rk.cur, rk.attn, rk.qa, rk.kv_raw, M, dense_v2_));
#endif
    }
    // qr_hf: the FP16 qr if the q_a norm left one, else null for the FP32 rk.qr. The int8 rows go to rk.attn, idle
    // here, and the RoPE table where rope_cs_table puts it.
    // q_hf as in try_wqb_rope_int8.
    bool try_wqb_rope_q6k_int8(sycl::queue& q, const Block& b, Rank& rk, const sycl::half* qr_hf, int pos0, int M,
                               const int32_t* tree_pos, bool q_hf) const {
#if defined(B70_SHARED_HOST_ONLY) || defined(B70_XE_LPG)
        (void)q_hf; (void)q; (void)b; (void)rk; (void)qr_hf; (void)pos0; (void)M; (void)tree_pos;
        return false;
#else
        using namespace dsv41_graph_detail;
        namespace i8 = dsv41_q6k5k_int8;
        if (!use_q6k5k_int8(M) || !i8::wqb_wins(M) || !xmx_kquant(b.wq_b, GGML_Q6_K, kQDim, kQLora)) return false;
        const float* cs = rope_cs_table(q, b, rk, pos0, M, tree_pos);
        if (!cs) return false;
        const auto run = [&](auto* y) {
            return qr_hf ? i8::try_wqb_rope(q, b.wq_b.ptr, qr_hf, rk.attn, y, cs, M, dense_v2_)
                         : i8::try_wqb_rope(q, b.wq_b.ptr, rk.qr, rk.attn, y, cs, M, dense_v2_);
        };
        return q_hf ? run(reinterpret_cast<sycl::half*>(rk.q)) : run(rk.q);
#endif
    }
    // wo_a and wo_b of a Q6_K block. rk.attn is FP16 when the MLA packed it, else FP32. rk.q (its last reader was the MLA)
    // and rk.cat hold the int8 rows, rk.q5k_hf the FP16 cat, as in the V6 path.
    bool try_wo_q6k_int8(sycl::queue& q, const DevWeight& a, const DevWeight& b, Rank& rk, int M, bool mla_packed) const {
#if defined(B70_SHARED_HOST_ONLY) || defined(B70_XE_LPG)
        (void)q; (void)a; (void)b; (void)rk; (void)M; (void)mla_packed;
        return false;
#else
        using namespace dsv41_graph_detail;
        namespace i8 = dsv41_q6k5k_int8;
        if (!use_q6k5k_int8(M) || !i8::wo_a_wins(M) || !i8::wo_b_wins(M) || !rk.q5k_hf || !b.ptr ||
            (uintptr_t(b.ptr) & 63u) ||
            !xmx_kquant(a, GGML_Q6_K, kOCat, kOGroupIn) || !xmx_kquant(b, GGML_Q6_K, kEmbd, kOCat))
            return false;
        if (woab_v2_ && (mla_packed
                ? i8::try_wo_ab(q, a.ptr, b.ptr, reinterpret_cast<const sycl::half*>(rk.attn), rk.q, rk.cat, rk.attn_out, M)
                : i8::try_wo_ab(q, a.ptr, b.ptr, static_cast<const float*>(rk.attn), rk.q, rk.cat, rk.attn_out, M)))
            return true;
        if (!(mla_packed
                  ? i8::try_wo_a(q, a.ptr, reinterpret_cast<const sycl::half*>(rk.attn), rk.q, rk.q5k_hf, M, woa_fuse_)
                  : i8::try_wo_a(q, a.ptr, static_cast<const float*>(rk.attn), rk.q, rk.q5k_hf, M, woa_fuse_)))
            return false;
        if (!i8::try_wo_b(q, b.ptr, rk.q5k_hf, rk.cat, rk.attn_out, M, dense_v2_))
            throw std::logic_error("DeepSeek41: Q6_K INT8 wo_b declined after wo_a");
        return true;
#endif
    }
    // Wave-28M: the MLA leaves INT8 wo_a rows at the front of rk.attn (dsv41_mla_fast::woa_rows) and project_woa_int8 runs
    // both output projections. True only when that call cannot decline, since nothing else reads such rows.
    bool can_fuse_woa_int8(const sycl::queue& q, const Block& b, const Rank& rk, int M) const {
#if defined(B70_SHARED_HOST_ONLY) || defined(B70_XE_LPG)
        (void)q; (void)b; (void)rk; (void)M;
        return false;
#else
        using namespace dsv41_graph_detail;
        namespace i8 = dsv41_q8p_int8;
        if (!woa_fuse_ || !mla_fused_q5k_pack_ || !use_mla_fast() || !q.is_in_order()) return false;
        // Above 32 slots every slice of the MLA must be one that wo_a accepts, so 33 slots keep the FP16 / FP32 rows. The last
        // slice is the shortest.
        if (!use_bal_m32(M) &&
            !(use_bal_m64(M) && dsv41_attn::wide32_even_slice(M, dsv41_attn::wide32_slice_count(M) - 1).count >=
                                    dsv41_mla_fast::kMinRows)) return false;
        const bool q6 = use_q6k5k_int8(M) && rk.q5k_hf && xmx_kquant(b.wo_a, GGML_Q6_K, kOCat, kOGroupIn) &&
                        xmx_kquant(b.wo_b, GGML_Q6_K, kEmbd, kOCat);
        const auto q8p = [](const DevWeight& w, int N, int K) {
            return w.type == GGML_Q8_0_P && w.N == N && w.K == K && w.row_bytes == size_t(K / 32 * 34);
        };
        const bool q8 = !q6 && use_q8p_int8(M) && q8p_mla_pack_ && fast_q8p_prefill_ && balanced_q8p_fp16_prefill_ &&
                        q8p(b.wo_a, kOCat, kOGroupIn) && q8p(b.wo_b, kEmbd, kOCat);
        return (q6 || q8) && i8::al64(b.wo_a.ptr) && i8::al64(b.wo_b.ptr) && i8::al64(rk.attn) && i8::al64(rk.cat) &&
               i8::al64(rk.attn_out) && (q8 || (i8::al64(rk.q5k_hf) && i8::al64(rk.q)));
#endif
    }
    // Wave-28M: try_wo_q6k_int8 reads FP16 rows, so the MLA of a prefill chunk may pack them (only 256 and 512 rows did).
    bool can_pack_woa_q6k_int8(const sycl::queue& q, const Block& b, const Rank& rk, int M) const {
#if defined(B70_SHARED_HOST_ONLY) || defined(B70_XE_LPG)
        (void)q; (void)b; (void)rk; (void)M;
        return false;
#else
        using namespace dsv41_graph_detail;
        namespace i8 = dsv41_q8p_int8;
        return woa_fuse_ && !wide_step_active_ && use_mla_fast() && q.is_in_order() && M <= (1 << 20) &&
               use_q6k5k_int8(M) && rk.q5k_hf &&
               xmx_kquant(b.wo_a, GGML_Q6_K, kOCat, kOGroupIn) && xmx_kquant(b.wo_b, GGML_Q6_K, kEmbd, kOCat) &&
               i8::al64(b.wo_a.ptr) && i8::al64(b.wo_b.ptr) && i8::al64(rk.attn) && i8::al64(rk.q) &&
               i8::al64(rk.q5k_hf) && i8::al64(rk.cat) && i8::al64(rk.attn_out);
#endif
    }
    void project_woa_int8(sycl::queue& q, const Block& b, Rank& rk, int M) const {
#if defined(B70_SHARED_HOST_ONLY) || defined(B70_XE_LPG)
        (void)q; (void)b; (void)rk; (void)M;
        throw std::logic_error("DeepSeek41: fused INT8 wo_a without DPAS");
#else
        using namespace dsv41_graph_detail;
        // One pass over the whole batch, up to 32 slots and with woa_once_enabled(), where 33..128 rows skip the fused wo_ab.
        // Otherwise the 2..4 blocks that the MLA wrote, each with the scales of its own rows (dsv41_mla_fast::woa_wide_rows). Row m of
        // every other buffer stays where one launch over M rows puts it.
        const bool once = M > dsv41_mla_fast::kWideKernelSlots && dsv41_mla_fast::woa_once_enabled();   // as the MLA of this step
        for (int i = 0; i < (once ? 1 : dsv41_attn::wide32_slice_count(M)); ++i) {
            const dsv41_attn::WideSlice x = once ? dsv41_attn::WideSlice{0, M} : dsv41_attn::wide32_even_slice(M, i);
            const size_t first = size_t(x.first);
            const int n = x.count;
            const auto rows = once ? dsv41_mla_fast::woa_rows(rk.attn, M) : dsv41_mla_fast::woa_wide_rows(rk.attn, M, i);
            float* const cat = rk.cat + first * kOCat;
            float* const out = rk.attn_out + first * kEmbd;
            auto* cat_hf = reinterpret_cast<sycl::half*>(cat);
            // can_fuse_woa_int8 has checked both formats and shapes. cat holds n * 32 KiB >= cat_bytes(n).
            if (woab_v2_ && (b.wo_a.type == GGML_Q6_K
                    ? dsv41_q6k5k_int8::try_wo_ab_prequant(q, b.wo_a.ptr, b.wo_b.ptr, rows, cat, out, n)
                    : dsv41_q8p_int8::try_wo_ab_prequant(q, b.wo_a.ptr, b.wo_b.ptr, rows, cat, out, n)))
                continue;
            sycl::half* const q5k = rk.q5k_hf ? rk.q5k_hf + first * kOCat : nullptr;
            const bool ok = b.wo_a.type == GGML_Q6_K
                ? dsv41_q6k5k_int8::try_wo_a_prequant(q, b.wo_a.ptr, rows, q5k, n) &&
                      dsv41_q6k5k_int8::try_wo_b(q, b.wo_b.ptr, q5k, cat, out, n, dense_v2_)
                : dsv41_q8p_int8::try_wo_a_prequant(q, b.wo_a.ptr, rows, cat_hf, n) &&
                      try_wo_b_int8(q, b.wo_b, cat_hf, out, n);
            if (!ok) throw std::logic_error("DeepSeek41: validated fused INT8 wo_a / wo_b declined");
        }
#endif
    }
    // Q5_K sh_gate / sh_up into rk.sh_g / rk.sh_u; the int8 rows take rk.sh_a.
    bool try_shexp_gate_up_q5k_int8(sycl::queue& q, const Block& b, Rank& rk, int M) const {
#if defined(B70_SHARED_HOST_ONLY) || defined(B70_XE_LPG)
        (void)q; (void)b; (void)rk; (void)M;
        return false;
#else
        using namespace dsv41_graph_detail;
        return use_q6k5k_int8(M) && xmx_kquant(b.sh_gate, GGML_Q5_K, kFf, kEmbd) &&
               xmx_kquant(b.sh_up, GGML_Q5_K, kFf, kEmbd) &&
               dsv41_q6k5k_int8::try_shexp_gate_up(q, b.sh_gate.ptr, b.sh_up.ptr, rk.cur, rk.sh_a, rk.sh_g, rk.sh_u, M, dense_v2_);
#endif
    }

    // Wave-28J: Q6_K engram_kv, before the attention of blocks 1 / 14. The int8 rows (6148 B per row) take rk.q5k_hf
    // (16 KiB per row) or rk.q; both are idle between two blocks.
    static void* engram_scratch(const Rank& rk) {
        return rk.q5k_hf ? static_cast<void*>(rk.q5k_hf) : static_cast<void*>(rk.q);
    }
    // Wave-28V: the same from the file rows in rk.engram_in. Asked before the upload, because every other route uploads
    // them to rk.q and decodes into rk.engram_in.
    bool can_engram_kv_mxfp8(const sycl::queue& q, const Block& b, const Rank& rk, int M) const {
#if defined(B70_SHARED_HOST_ONLY) || defined(B70_XE_LPG)
        (void)q; (void)b; (void)rk; (void)M;
        return false;
#else
        using namespace dsv41_graph_detail;
        namespace i8 = dsv41_q8p_int8;
        static_assert(dsv41_q6k5k_int8::kEngramRawBytes == size_t(kEngramCols) * dsv41_engram::kRowBytesMxfp8);
        return engram_raw_mxfp8_ && use_q6k5k_int8(M) && dsv41_q6k5k_int8::engram_kv_wins(M) && q.is_in_order() &&
               xmx_kquant(b.engram_kv, GGML_Q6_K, kEngramOut, kEngramIn) && i8::al64(b.engram_kv.ptr) &&
               i8::al64(rk.engram_in) && i8::al64(engram_scratch(rk)) && i8::al64(rk.q) && i8::al64(rk.engram_kv_out);
#endif
    }
    // raw_int8: the uploaded file rows are in rk.engram_in, else in rk.q. True: engram_kv is done straight from them.
    // False: rk.engram_in now holds the FP32 rows for the other routes.
    bool engram_kv_from_mxfp8(sycl::queue& q, const Block& b, Rank& rk, int M, bool raw_int8) const {
#if defined(B70_SHARED_HOST_ONLY) || defined(B70_XE_LPG)
        (void)q; (void)b; (void)rk; (void)M; (void)raw_int8;
        throw std::logic_error("DeepSeek41: raw Engram rows without the ESIMD decoder");
#else
        using namespace dsv41_graph_detail;
        auto* const raw = reinterpret_cast<uint8_t*>(rk.q);
        if (raw_int8) {
            const auto* in = reinterpret_cast<const uint8_t*>(rk.engram_in);
            if (dsv41_q6k5k_int8::try_engram_kv_mxfp8(q, b.engram_kv.ptr, in, engram_scratch(rk), rk.engram_kv_out, M))
                return true;
            q.memcpy(raw, in, size_t(M) * engram_row_bytes());
        }
        dsv41_q8p_int8::launch_mxfp8_to_f32(q, raw, rk.engram_in, M, kEngramIn);
        return false;
#endif
    }
    bool try_engram_kv_q6k_int8(sycl::queue& q, const Block& b, Rank& rk, int M) const {
#if defined(B70_SHARED_HOST_ONLY) || defined(B70_XE_LPG)
        (void)q; (void)b; (void)rk; (void)M;
        return false;
#else
        using namespace dsv41_graph_detail;
        namespace i8 = dsv41_q6k5k_int8;
        static_assert(i8::kEngramN == kEngramOut && i8::kEngramK == kEngramIn);
        void* const scratch = engram_scratch(rk);
        return engram_fast_ && use_q6k5k_int8(M) && xmx_kquant(b.engram_kv, GGML_Q6_K, kEngramOut, kEngramIn) &&
               i8::try_engram_kv(q, b.engram_kv.ptr, rk.engram_in, scratch, rk.engram_kv_out, M);
#endif
    }

    // The second partial 32-row tile at M=33 erased the descriptor-reuse gain.
    bool use_q8p_v2(int M) const {
        return m32_v2_ && balanced_mode_ && !verify_mode_on() && ((M >= 17 && M <= 32) || M >= 64);
    }

    bool fast_q5k(int M) const noexcept {
        // A VRAM preflight skip can leave Balanced projections in raw GGUF layout.
        return balanced_mode_ && balanced_dense_dpas_ && fast_q5k_wg1_ && M >= 16 && dense_xmx_packed_;
    }

    bool can_raw_q6k_decode(int M) const noexcept {
#if defined(B70_SHARED_HOST_ONLY) || defined(B70_XE_LPG)
        (void)M;
        return false;
#else
        return balanced_mode_ && !dense_xmx_packed_ && fast_q6k_raw_decode_ &&
               M >= 1 && M <= 8 && verify_chunk_cap(M, kVerifyChunkMax) == M;
#endif
    }

    bool can_project_q5k(const DevWeight& w, int M) const {
        return fast_q5k(M) && dsv41_prefill_fast::can_dsv41_q5k_prefill_fp16(w.type, w.ptr, M, w.N, w.K);
    }

    bool try_project_q5k_buf(sycl::queue& q, const DevWeight& w, const sycl::half* x_hf, const float* sx,
                             float* y, int M) const {
#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)
        namespace v6 = dsv41_q5k_v6;
        // Dense V6 reads only the packed halves. The input sums may still be needed by another projection.
        if (q5k_prefill_v6_ && v6::q5k_v6_cfg(w.N, w.K, 1, M) != 0 && can_project_q5k(w, M) &&
            q.is_in_order() && v6::valid_v6_io(w.ptr, x_hf, y, nullptr, nullptr, M, w.N, w.K, 1, w.K, w.N)) {
            v6::launch_dsv41_q5k_v6_c2(q, w.ptr, x_hf, y, nullptr, nullptr, M, w.N, w.K, 1, w.K, w.N, ::b70::prof_emit);
            return true;
        }
#endif
        return dsv41_prefill_fast::try_launch_dsv41_q5k_prefill_fp16(
            q, w.ptr, x_hf, sx, y, M, w.N, w.K, q5k_prefill_v2_, q5k_prefill_v3_, q5k_prefill_v4_, q5k_prefill_v5_);
    }

    bool try_project_q5k(sycl::queue& q, const Rank& rk, const DevWeight& w, float* y, int M) const {
        return try_project_q5k_buf(q, w, rk.q5k_hf, rk.q5k_sx, y, M);
    }

    static bool can_project_half(const DevWeight& w, const sycl::half* p, float* y, int M) {
        return env_flag("B70_ESIMD_XMX", true) &&
               w.type == GGML_Q8_0_P && dsv41_fast::valid_q8p_gemm(w.ptr, p, y, w.N, w.K, M, w.K, w.N, false);
    }

    static void project_half(sycl::queue& q, const DevWeight& w, const sycl::half* p, float* y, int M) {
        if (!dsv41_fast::launch_dsv41_q8p_fp16_prepacked(q, w.ptr, p, y, w.N, w.K, M))
            throw std::runtime_error("DSV41 prepacked Q8_0_P FP16 projection rejected");
    }

    bool can_woa_q5k_pf(const DevWeight& wo_a, int M) const noexcept {
        namespace pf = dsv41_prefill_fast;
        return fast_q5k(M) && wo_a.type == GGML_Q5_K &&
               wo_a.K == dsv41_graph_detail::kOGroupIn && wo_a.N == dsv41_graph_detail::kOCat &&
               wo_a.row_bytes == ggml_row_bytes(wo_a.type, dsv41_graph_detail::kOGroupIn) &&
               pf::q5k_shape_ok(wo_a.type, wo_a.ptr, M, dsv41_graph_detail::kOLora, dsv41_graph_detail::kOGroupIn) &&
               pf::q5k_wins(dsv41_graph_detail::kOLora, dsv41_graph_detail::kOGroupIn, M, true);
    }

    bool can_project_q6k_v6(const sycl::queue& q, const DevWeight& w, const sycl::half* x_hf, const float* y,
                            int M) const noexcept {
#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)
        return q6k_prefill_v6_ && q6k_v6_scales_ok_.load(std::memory_order_relaxed) && fast_q5k(M) && !verify_mode_on() && q.is_in_order() &&
               w.type == GGML_Q6_K && w.K >= 256 && w.row_bytes == ggml_row_bytes(GGML_Q6_K, w.K) &&
               dsv41_q6k_v6::q6k_v6_cfg(w.N, w.K, 1, M) != 0 &&
               dsv41_q6k_v6::valid_v6_io(w.ptr, x_hf, y, nullptr, M, w.N, w.K, 1, w.K, w.N);
#else
        (void)q; (void)w; (void)x_hf; (void)y; (void)M;
        return false;
#endif
    }

    bool try_project_q6k_v6_buf(sycl::queue& q, const DevWeight& w, const sycl::half* x_hf, float* y, int M) const {
#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)
        return can_project_q6k_v6(q, w, x_hf, y, M) &&
               dsv41_q6k_v6::try_launch_dsv41_q6k_v6_c2(q, w.ptr, x_hf, y, nullptr, M, w.N, w.K, 1, w.K, w.N,
                                                         ::b70::prof_emit);
#else
        (void)q; (void)w; (void)x_hf; (void)y; (void)M;
        return false;
#endif
    }

    bool can_woa_q6k_v6_pf(const sycl::queue& q, const DevWeight& wo_a, const Rank& rk, bool mla_packed,
                           int M) const noexcept {
#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)
        using namespace dsv41_graph_detail;
        const auto* attn_hf = mla_packed ? reinterpret_cast<const sycl::half*>(rk.attn)
                                         : reinterpret_cast<const sycl::half*>(rk.q);
        return q6k_prefill_v6_ && q6k_v6_scales_ok_.load(std::memory_order_relaxed) && fast_q5k(M) && !verify_mode_on() && q.is_in_order() &&
               wo_a.type == GGML_Q6_K && wo_a.K == kOGroupIn && wo_a.N == kOCat &&
               wo_a.row_bytes == ggml_row_bytes(GGML_Q6_K, kOGroupIn) &&
               dsv41_q6k_v6::q6k_v6_cfg(kOLora, kOGroupIn, kOGroups, M) != 0 &&
               dsv41_q6k_v6::valid_v6_io(wo_a.ptr, attn_hf, rk.cat, rk.q5k_hf,
                                         M, kOLora, kOGroupIn, kOGroups, kQDim, kOCat);
#else
        (void)q; (void)wo_a; (void)rk; (void)mla_packed; (void)M;
        return false;
#endif
    }

    bool can_woa_q8p_pf(const DevWeight& wo_a, const DevWeight& wo_b, const Rank& rk, bool mla_packed,
                        int M) const noexcept {
        using namespace dsv41_graph_detail;
        const auto* attn_hf = mla_packed ? reinterpret_cast<const sycl::half*>(rk.attn)
                                         : reinterpret_cast<const sycl::half*>(rk.q);
        auto* cat_hf = reinterpret_cast<sycl::half*>(rk.cat);
        return q8p_mla_pack_ && fast_q8p(M) && wo_a.type == GGML_Q8_0_P &&
               wo_a.K == kOGroupIn && wo_a.N == kOCat && wo_a.row_bytes == kOGroupIn / 32 * 34 &&
               (size_t(kOLora) * wo_a.row_bytes) % 64 == 0 && wo_b.K == kOCat && wo_b.N == kEmbd &&
               can_project_half(wo_b, cat_hf, rk.attn_out, M) &&
               dsv41_fast::valid_q8p_gemm(wo_a.ptr, attn_hf, cat_hf, kOLora, kOGroupIn, M, kQDim, kOCat, true, kOGroups);
    }

    bool can_woa_q5k_dec_hf(const DevWeight& wo_a, int M) const noexcept {
        namespace pf = dsv41_prefill_fast;
        return q5k_dec_hf_ && balanced_mode_ && balanced_dense_dpas_ && dense_xmx_packed_ && fast_q5k_decode_ &&
               M >= 1 && M <= 8 && wo_a.K == dsv41_graph_detail::kOGroupIn &&
               wo_a.N == dsv41_graph_detail::kOCat &&
               wo_a.row_bytes == ggml_row_bytes(wo_a.type, dsv41_graph_detail::kOGroupIn) &&
               pf::can_dsv41_q5k_grouped_woa_decode_hf(wo_a.type, wo_a.ptr, M);
    }

    bool use_bal_m16(int M) const noexcept {
        return M >= 9 && M <= 16 && !verify_tree_active_ && unsloth_bal_m16_ && balanced_mode_ &&
               balanced_dense_dpas_ && dense_xmx_packed_ && unsloth_bal_decode_;
    }

    // Wave-25H: a Balanced wide step of 17..32 rows otherwise falls between the M16 kernels (<= 16) and
    // fast_q8p (>= 33) into 8-row slices, 3-4 weight passes per projection. Run rows [0,16) on the M16
    // kernel and the tail [16,M) on M16 (9..16 rows) or the shipped Balanced M8 kernel (1..8 rows). The M16
    // kernels repeat the M8 arithmetic per 8-row group, so every row keeps its M <= 16 bits.
    bool use_bal_m16_chunks(int M) const noexcept {
        return bal_m16_chunk_ && wide_step_active_ && M > 16 && M <= 32 && use_bal_m16(16);
    }

    // Wave-25N: a 17..32-row chunk step reads each Q8_0_P wo_b / dual-QKV / shared-expert and XMX-Q6_K dual-QKV /
    // wq_b weight once through the M32 kernels (deepseek41_unsloth_bal_m32.hpp). Every row keeps its M16/M8 chunk
    // bits (Card-4 bitwise A/B).
    bool use_bal_m32(int M) const noexcept {
        return bal_m32_fast_q8p_ && use_bal_m16_chunks(M) && !verify_mode_on();
    }
    // Wave-32 / 35: a wide step of 33..kWide (128) rows under the same switches. Most projections take the prefill kernels of that width by
    // themselves; this is for the ones that need the positions of a wide step, or its INT8 MLA rows.
    bool use_bal_m64(int M) const noexcept {
        return bal_m32_fast_q8p_ && bal_m16_chunk_ && wide_step_active_ && M > 32 && M <= kWide && use_bal_m16(16) &&
               !verify_mode_on();
    }

    // Validate both chunks before launching either; a validated chunk that declines is a logic error.
    template<class Can, class Run>
    static bool run_bal_m16_chunks(int M, Can&& can, Run&& run) {
        const int tail = M - 16;
        if (M <= 16 || M > 32 || !can(0, 16) || !can(16, tail)) return false;
        if (!run(0, 16) || !run(16, tail))
            throw std::logic_error("DeepSeek41: validated Balanced M16 chunk declined");
        return true;
    }

    // Only the new wide MLA path can supply a packed Q8 decode input at M <= 8.
    bool can_woa_q8p_wide_hf(sycl::queue& q, const DevWeight& w, const Rank& rk, int M) const {
        using namespace dsv41_graph_detail;
        return wide_step_active_ && M >= 1 && M <= 8 && q8p_mla_pack_ && balanced_mode_ &&
               balanced_dense_dpas_ && dense_xmx_packed_ && unsloth_bal_decode_ &&
               w.type == GGML_Q8_0_P && w.K == kOGroupIn && w.N == kOCat && w.row_bytes == kOGroupIn / 32 * 34 &&
               dsv41_unsloth_bal_v3::can_launch_q8p_strided_wo_a_hf(
                   q, w.type, w.ptr, reinterpret_cast<const sycl::half*>(rk.attn), rk.cat, nullptr, M);
    }

    // The picker and consumer must agree on both the MLA input and wo_a output.
    // If wo_b can't read FP16, keep cat in FP32 for the ordinary projection.
    enum class M16Wo { unavailable, float_cat, half_cat };
    M16Wo plan_m16_wo(sycl::queue& q, const DevWeight& a, const DevWeight& b, const Rank& rk,
                      int M, bool packed) const {
        using namespace dsv41_graph_detail;
        namespace m16 = dsv41_unsloth_bal_m16;
        if (!use_bal_m16(M) || a.K != kOGroupIn || a.N != kOCat ||
            (a.type != GGML_Q8_0_P && a.type != GGML_Q6_K)) return M16Wo::unavailable;
        const bool q8 = a.type == GGML_Q8_0_P;
        if (a.row_bytes != (q8 ? kOGroupIn / 32 * 34 : ggml_row_bytes(GGML_Q6_K, kOGroupIn)) ||
            (packed && !(q8 ? q8p_mla_pack_ : q6k_wo_hf_))) return M16Wo::unavailable;
        const auto* cat_hf = reinterpret_cast<const sycl::half*>(rk.cat);
        const bool half = b.K == kOCat && b.N == kEmbd &&
            ((b.type == GGML_Q8_0_P && b.row_bytes == kOCat / 32 * 34 &&
              m16::can_launch_q8p_gemm_m16_nt2(q, b.type, b.ptr, nullptr, cat_hf, rk.attn_out, nullptr, M, kEmbd, kOCat)) ||
             (b.type == GGML_Q6_K && b.row_bytes == ggml_row_bytes(GGML_Q6_K, kOCat) &&
              m16::can_launch_q6k_xmx_gemm_m16_nt1(q, b.type, b.ptr, nullptr, cat_hf, rk.attn_out, M, kEmbd, kOCat)));
        const auto* xf = packed ? nullptr : rk.attn;
        const auto* xh = packed ? reinterpret_cast<const sycl::half*>(rk.attn) : nullptr;
        const auto* yf = half ? nullptr : rk.cat;
        const auto* yh = half ? cat_hf : nullptr;
        const bool ok = q8 ? m16::can_launch_q8p_strided_wo_a_m16_hf(q, a.type, a.ptr, xf, xh, yf, yh, M)
                           : m16::can_launch_q6k_xmx_strided_wo_a_m16_hf(q, a.type, a.ptr, xf, xh, yf, yh, M);
        if (!ok) return M16Wo::unavailable;
        return half ? M16Wo::half_cat : M16Wo::float_cat;
    }

    // Wave-25I: Balanced wide 17..32 rows, Q8_0_P wo_a + wo_b on the MLA-packed FP16 input (the wide MLA writes
    // rows [16, M) at out_hf + 16 * kQDim). Rows [0,16) run M16, the tail M16 (9..16) or M8 (1..8), so every row
    // keeps its M8 bits. Card-4 cold ABBA (M = 17/24/32, tests/test_w25i_dsv41_s32_wo_fast_q8p_gpu.cpp):
    // wo_a 179/181/238 -> 127/130/132 us, wo_b 240/241/320 -> 169/167/176 us vs the 8-row slices.
    template<class Fn>
    static bool for_wo_chunks(int M, Fn&& fn) {
        return M > 16 && M <= 32 && fn(0, 16) && fn(16, M - 16);
    }
    // Wave-25J: one fast_q8p grouped wo_a launch over all M rows (the M >= 33 Balanced prefill kernel) in place of
    // the two M16/M8 wo_a chunks. Requires the wide chunk gate, so Lossless and verify never take it.
    bool can_wo_a_fast_m32(const DevWeight& a, const Rank& rk, int M) const {
        using namespace dsv41_graph_detail;
        return bal_m32_fast_q8p_ && balanced_mode_ && use_bal_m16_chunks(M) && fast_q8p_prefill_ &&
               balanced_q8p_fp16_prefill_ && !verify_mode_on() && a.type == GGML_Q8_0_P &&
               (size_t(kOLora) * a.row_bytes) % 64 == 0 &&
               dsv41_fast::valid_q8p_gemm(a.ptr, rk.attn, rk.cat, kOLora, kOGroupIn, M, kQDim, kOCat, true, kOGroups);
    }
    // Wave-25N: wo_b as one M32 launch on the FP16 cat (Card-4 cold ABBA, M = 17/24/32: 167/168/177 -> 87/89/97 us).
    bool can_wo_b_m32(sycl::queue& q, const DevWeight& b, const Rank& rk, int M) const {
        using namespace dsv41_graph_detail;
        return use_bal_m32(M) && dsv41_unsloth_bal_m32::can_launch_q8p_gemm_m32(
            q, b.type, b.ptr, 0u, nullptr, nullptr, reinterpret_cast<const sycl::half*>(rk.cat), rk.attn_out, nullptr,
            M, kEmbd, 0, kOCat);
    }
    bool can_wo_chunks(sycl::queue& q, const DevWeight& a, const DevWeight& b, const Rank& rk, int M) const {
        using namespace dsv41_graph_detail;
        namespace m16 = dsv41_unsloth_bal_m16;
        namespace v3 = dsv41_unsloth_bal_v3;
        if (!use_bal_m16_chunks(M) || !q8p_mla_pack_ || a.type != GGML_Q8_0_P || b.type != GGML_Q8_0_P ||
            a.K != kOGroupIn || a.N != kOCat || a.row_bytes != kOGroupIn / 32 * 34 ||
            b.K != kOCat || b.N != kEmbd || b.row_bytes != kOCat / 32 * 34)
            return false;
        const auto* xh = reinterpret_cast<const sycl::half*>(rk.attn);
        const auto* ch = reinterpret_cast<const sycl::half*>(rk.cat);
        const bool fast_a = can_wo_a_fast_m32(a, rk, M);
        const bool m32_b = can_wo_b_m32(q, b, rk, M);
        return for_wo_chunks(M, [&](int off, int n) {
            const auto* x = xh + size_t(off) * kQDim;
            const auto* c = ch + size_t(off) * kOCat;
            const float* y = rk.attn_out + size_t(off) * kEmbd;
            return n >= 9
                ? (fast_a || m16::can_launch_q8p_strided_wo_a_m16_hf(q, a.type, a.ptr, nullptr, x, nullptr, c, n)) &&
                  (m32_b || m16::can_launch_q8p_gemm_m16_nt2(q, b.type, b.ptr, nullptr, c, y, nullptr, n, kEmbd, kOCat))
                : (fast_a || v3::can_launch_q8p_strided_wo_a_hf(q, a.type, a.ptr, x, nullptr, c, n)) &&
                  (m32_b || v3::can_launch_q8p_gemm_m8_nt2(q, b.type, b.ptr, nullptr, c, y, nullptr, n, kEmbd, kOCat));
        });
    }
    // Both wo_a chunks, then both wo_b chunks: cat holds all M FP16 rows, so nothing is overwritten in between.
    void run_wo_chunks(sycl::queue& q, const DevWeight& a, const DevWeight& b, Rank& rk, int M) const {
        using namespace dsv41_graph_detail;
        namespace m16 = dsv41_unsloth_bal_m16;
        namespace v3 = dsv41_unsloth_bal_v3;
        const auto* xh = reinterpret_cast<const sycl::half*>(rk.attn);
        auto* ch = reinterpret_cast<sycl::half*>(rk.cat);
        const bool fast_a = can_wo_a_fast_m32(a, rk, M);
        const bool m32_b = can_wo_b_m32(q, b, rk, M);
        if (fast_a && !(use_q8p_v2(M) && dsv41_q8p_pf::try_grouped_wo_a_v2(q, a.ptr, xh, ch, M)))
            dsv41_fast::launch_dsv41_q8p_fp16_grouped_wo_a(q, a.ptr, xh, ch, M);
        const bool ok = (fast_a || for_wo_chunks(M, [&](int off, int n) {
            const auto* x = xh + size_t(off) * kQDim;
            auto* c = ch + size_t(off) * kOCat;
            return n >= 9 ? m16::try_launch_q8p_strided_wo_a_m16_hf(q, a.type, a.ptr, nullptr, x, nullptr, c, n)
                          : v3::try_launch_q8p_strided_wo_a_hf(q, a.type, a.ptr, x, nullptr, c, n);
        })) && ((m32_b && try_wo_b_int8(q, b, ch, rk.attn_out, M)) ||
                (m32_b ? dsv41_unsloth_bal_m32::try_launch_q8p_gemm_m32(q, b.type, b.ptr, 0u, nullptr, nullptr, ch,
                                                                       rk.attn_out, nullptr, M, kEmbd, 0, kOCat)
                      : for_wo_chunks(M, [&](int off, int n) {
            const auto* c = ch + size_t(off) * kOCat;
            float* y = rk.attn_out + size_t(off) * kEmbd;
            return n >= 9 ? m16::try_launch_q8p_gemm_m16_nt2(q, b.type, b.ptr, nullptr, c, y, nullptr, n, kEmbd, kOCat)
                          : v3::try_launch_q8p_gemm_m8_nt2(q, b.type, b.ptr, nullptr, c, y, nullptr, n, kEmbd, kOCat);
        })));
        if (!ok) throw std::logic_error("DeepSeek41: validated Balanced M16 wo chunk declined");
    }

    bool can_woa_q6k_bal_dec_hf(const sycl::queue& q, const DevWeight& wo_a, const DevWeight& wo_b,
                                const Rank& rk, int M) const noexcept {
        using namespace dsv41_graph_detail;
        auto* attn_hf = reinterpret_cast<const sycl::half*>(rk.attn);
        auto* cat_hf = reinterpret_cast<const sycl::half*>(rk.cat);
        return q6k_wo_hf_ && !mla_h64_split_ && balanced_mode_ && balanced_dense_dpas_ &&
               dense_xmx_packed_ && unsloth_bal_decode_ && M >= 1 && M <= 8 &&
               wo_a.type == GGML_Q6_K && wo_a.K == kOGroupIn && wo_a.N == kOCat &&
               wo_a.row_bytes == ggml_row_bytes(GGML_Q6_K, kOGroupIn) &&
               wo_b.type == GGML_Q6_K && wo_b.K == kOCat && wo_b.N == kEmbd &&
               wo_b.row_bytes == ggml_row_bytes(GGML_Q6_K, kOCat) &&
               dsv41_unsloth_bal_v3::can_launch_q6k_xmx_strided_wo_a_hf(
                   q, wo_a.type, wo_a.ptr, attn_hf, nullptr, cat_hf, M, kOLora, kOGroupIn, kOGroups) &&
               dsv41_unsloth_bal_v3::can_launch_q6k_xmx_gemm_m8_nt2(
                   q, wo_b.type, wo_b.ptr, nullptr, cat_hf, rk.attn_out, M, kEmbd, kOCat);
    }

    bool try_project_q5k_decode_hf(sycl::queue& q, const Rank& rk, const DevWeight& w, const float* x, float* y,
                                   int M) const {
        namespace pf = dsv41_prefill_fast;
        if (!q5k_dec_hf_ || !balanced_mode_ || !balanced_dense_dpas_ || !dense_xmx_packed_ ||
            !fast_q5k_decode_ || M < 1 || M > 8 || !rk.q5k_hf || !rk.q5k_sx ||
            !pf::can_dsv41_q5k_decode_hf(w.type, w.ptr, M, w.N, w.K, q5k_decode_exact_order_))
            return false;
        pf::launch_pack_f32_to_fp16_sum(q, x, rk.q5k_hf, rk.q5k_sx, M, w.K);
        if (!pf::try_launch_dsv41_q5k_decode_hf(q, w.ptr, rk.q5k_hf, rk.q5k_sx, y, M, w.N, w.K,
                                                q5k_decode_exact_order_))
            throw std::logic_error("DeepSeek41: Q5_K decode HF projection rejected after eligibility check");
        return true;
    }

    void project_attn_out(sycl::queue& q, const DevWeight& wo_a, const DevWeight& wo_b, Rank& rk, int M,
                          bool mla_packed = false) {
        using namespace dsv41_graph_detail;
        namespace pf = dsv41_prefill_fast;
        auto *attn = rk.attn, *cat = rk.cat, *out = rk.attn_out;
        // MLA is the last reader of rk.q on this in-order queue. Top-k reads rk.qr.
        auto* attn_hf = mla_packed ? reinterpret_cast<sycl::half*>(rk.attn) : reinterpret_cast<sycl::half*>(rk.q);
        static_assert(kOGroups == pf::kWoaGroups && kOGroupIn == pf::kWoaK && kOLora == pf::kWoaN);
        if (try_wo_q6k_int8(q, wo_a, wo_b, rk, M, mla_packed)) return;
        if (const auto plan = plan_m16_wo(q, wo_a, wo_b, rk, M, mla_packed); plan != M16Wo::unavailable) {
            namespace m16 = dsv41_unsloth_bal_m16;
            auto* xf = mla_packed ? nullptr : attn;
            auto* xh = mla_packed ? attn_hf : nullptr;
            auto* yf = plan == M16Wo::float_cat ? cat : nullptr;
            auto* yh = plan == M16Wo::half_cat ? reinterpret_cast<sycl::half*>(cat) : nullptr;
            const bool done = wo_a.type == GGML_Q8_0_P
                ? m16::try_launch_q8p_strided_wo_a_m16_hf(q, wo_a.type, wo_a.ptr, xf, xh, yf, yh, M)
                : m16::try_launch_q6k_xmx_strided_wo_a_m16_hf(q, wo_a.type, wo_a.ptr, xf, xh, yf, yh, M);
            if (!done) throw std::logic_error("DeepSeek41: validated M16 wo_a declined");
            if (yf) {
                project_bf16_scratch(q, rk, wo_b, cat, out, M);
            } else {
                const bool projected = wo_b.type == GGML_Q8_0_P
                    ? m16::try_launch_q8p_gemm_m16_nt2(q, wo_b.type, wo_b.ptr, nullptr, yh, out, nullptr, M, kEmbd, kOCat)
                    : m16::try_launch_q6k_xmx_gemm_m16_nt1(q, wo_b.type, wo_b.ptr, nullptr, yh, out, M, kEmbd, kOCat);
                if (!projected) throw std::logic_error("DeepSeek41: validated M16 wo_b declined");
            }
            return;
        }
        if (mla_packed && can_wo_chunks(q, wo_a, wo_b, rk, M)) {
            run_wo_chunks(q, wo_a, wo_b, rk, M);
            return;
        }
        if (mla_packed && can_woa_q8p_wide_hf(q, wo_a, rk, M)) {
            if (!dsv41_unsloth_bal_v3::try_launch_q8p_strided_wo_a_hf(
                    q, wo_a.type, wo_a.ptr, attn_hf, cat, nullptr, M))
                throw std::logic_error("DeepSeek41: validated wide Q8 wo_a declined");
            project_bf16_scratch(q, rk, wo_b, cat, out, M);
            return;
        }
        if (mla_packed && can_woa_q5k_dec_hf(wo_a, M)) {
            if (!pf::try_launch_dsv41_q5k_grouped_woa_decode_hf(
                    q, wo_a.ptr, attn_hf, rk.attn + size_t(M) * (kQDim / 2), cat, M, q5k_decode_exact_order_))
                throw std::logic_error("DeepSeek41: Q5_K wo_a decode rejected after fused MLA pack");
            if (!try_project_q5k_decode_hf(q, rk, wo_b, cat, out, M)) project_bf16_scratch(q, rk, wo_b, cat, out, M);
            return;
        }
        if (mla_packed && can_woa_q6k_bal_dec_hf(q, wo_a, wo_b, rk, M)) {
            auto* cat_hf = reinterpret_cast<sycl::half*>(rk.cat);
            if (!dsv41_unsloth_bal_v3::try_launch_q6k_xmx_strided_wo_a_hf(
                    q, wo_a.type, wo_a.ptr, attn_hf, nullptr, cat_hf, M, kOLora, kOGroupIn, kOGroups))
                throw std::logic_error("DeepSeek41: Q6_K wo_a decode rejected after fused MLA pack");
            if (!dsv41_unsloth_bal_v3::try_launch_q6k_xmx_gemm_m8_nt2(
                    q, wo_b.type, wo_b.ptr, nullptr, cat_hf, out, M, kEmbd, kOCat))
                throw std::logic_error("DeepSeek41: Q6_K wo_b decode rejected after FP16 hand-off");
            return;
        }
        if (!mla_packed && balanced_mode_ && balanced_dense_dpas_ && dense_xmx_packed_ && fast_q5k_decode_ &&
            M >= 1 && M <= 8 && wo_a.type == GGML_Q5_K && wo_a.K == kOGroupIn && wo_a.N == kOCat &&
            wo_a.row_bytes == ggml_row_bytes(wo_a.type, kOGroupIn) &&
            pf::try_launch_dsv41_q5k_grouped_woa_decode(q, wo_a.ptr, attn, cat, M, q5k_decode_exact_order_)) {
            if (!try_project_q5k_decode_hf(q, rk, wo_b, cat, out, M)) project_bf16_scratch(q, rk, wo_b, cat, out, M);
            return;
        }
        if (can_woa_q5k_pf(wo_a, M)) {
            // Keep attention sums after the packed rows for the V2-V5 fallback.
            static_assert(sizeof(sycl::half) * 2 == sizeof(float) && kQDim / 2 + kQDim / 32 <= kQDim &&
                          ((kQDim / 2) * sizeof(float)) % 64 == 0);
            float* attn_sx = (mla_packed ? rk.attn : rk.q) + size_t(M) * (kQDim / 2);
            if (!mla_packed) pf::launch_pack_f32_to_fp16_sum(q, attn, attn_hf, attn_sx, M, kQDim);
            // Require a valid packed handoff in both directions before omitting the FP32 cat.
            const bool can_wo_b = wo_b.K == kOCat && wo_b.N == kEmbd && can_project_q5k(wo_b, M) &&
                pf::valid_q5k_io(wo_b.ptr, wo_b.nbytes, rk.q5k_hf, rk.q5k_sx, out, M, kOCat, kEmbd) &&
                pf::valid_q5k_io(wo_a.ptr, wo_a.nbytes, attn_hf, attn_sx, nullptr, M, kQDim, kOCat,
                                 rk.q5k_hf, rk.q5k_sx);
            bool woa_v6 = false;
#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)
            namespace v6 = dsv41_q5k_v6;
            if (q5k_prefill_v6_ && can_wo_b && q.is_in_order() &&
                v6::q5k_v6_cfg(kOLora, kOGroupIn, kOGroups, M) != 0 &&
                v6::valid_v6_io(wo_a.ptr, attn_hf, nullptr, rk.q5k_hf, rk.q5k_sx,
                                M, kOLora, kOGroupIn, kOGroups, kQDim, kOCat)) {
                v6::launch_dsv41_q5k_v6_c2(q, wo_a.ptr, attn_hf, nullptr, rk.q5k_hf, rk.q5k_sx,
                                           M, kOLora, kOGroupIn, kOGroups, kQDim, kOCat, ::b70::prof_emit);
                woa_v6 = true;
            }
#endif
            const bool skip_cat_f32 = can_wo_b &&
                (woa_v6 || q5k_prefill_v2_ || q5k_prefill_v3_ || q5k_prefill_v4_ || q5k_prefill_v5_);
            if (woa_v6 || pf::try_launch_dsv41_q5k_grouped_woa_fp16(q, wo_a.ptr, attn_hf, attn_sx,
                                                          skip_cat_f32 ? nullptr : cat,
                                                          can_wo_b ? rk.q5k_hf : nullptr,
                                                          can_wo_b ? rk.q5k_sx : nullptr, M, q5k_prefill_v2_,
                                                          q5k_prefill_v3_, q5k_prefill_v4_, q5k_prefill_v5_)) {
                if (!can_wo_b) {
                    project_bf16_scratch(q, rk, wo_b, cat, out, M);
                } else if (!try_project_q5k(q, rk, wo_b, out, M)) {
                    if (skip_cat_f32) throw std::logic_error("DeepSeek41: Q5_K wo_b prefill rejected after null cat");
                    project_bf16_scratch(q, rk, wo_b, cat, out, M);
                }
                return;
            }
        }
        if (can_woa_q6k_v6_pf(q, wo_a, rk, mla_packed, M)) {
            if (!mla_packed) dsv41_fast::launch_dsv41_pack_f32_to_fp16(q, attn, attn_hf, size_t(M) * kQDim);
            const bool can_wo_b_q6k = wo_b.K == kOCat && wo_b.N == kEmbd &&
                can_project_q6k_v6(q, wo_b, rk.q5k_hf, out, M);
            if (!dsv41_q6k_v6::try_launch_dsv41_q6k_v6_c2(q, wo_a.ptr, attn_hf, can_wo_b_q6k ? nullptr : cat,
                                                          rk.q5k_hf, M, kOLora, kOGroupIn, kOGroups, kQDim, kOCat,
                                                          ::b70::prof_emit))
                throw std::logic_error("DeepSeek41: Q6_K wo_a prefill V6 rejected after eligibility check");
            if (can_wo_b_q6k) {
                if (!try_project_q6k_v6_buf(q, wo_b, rk.q5k_hf, out, M))
                    throw std::logic_error("DeepSeek41: Q6_K wo_b prefill V6 rejected after null cat");
            } else {
                project_bf16_scratch(q, rk, wo_b, cat, out, M);
            }
            return;
        }
        auto* cat_hf = reinterpret_cast<sycl::half*>(cat);
        if (fast_q8p(M) && wo_a.type == GGML_Q8_0_P && wo_a.K == kOGroupIn && wo_a.N == kOCat &&
            wo_a.row_bytes == kOGroupIn / 32 * 34 && (size_t(kOLora) * wo_a.row_bytes) % 64 == 0 &&
            wo_b.K == kOCat && wo_b.N == kEmbd && can_project_half(wo_b, cat_hf, out, M) &&
            dsv41_fast::valid_q8p_gemm(wo_a.ptr, attn_hf, cat_hf, kOLora, kOGroupIn, M, kQDim, kOCat, true, kOGroups)) {
            if (!mla_packed) dsv41_fast::launch_dsv41_pack_f32_to_fp16(q, attn, attn_hf, size_t(M) * kQDim);
            if (!try_wo_a_int8(q, wo_a, attn_hf, cat_hf, M) &&
                !(use_q8p_v2(M) && dsv41_q8p_pf::try_grouped_wo_a_v2(q, wo_a.ptr, attn_hf, cat_hf, M)))
                dsv41_fast::launch_dsv41_q8p_fp16_grouped_wo_a(q, wo_a.ptr, attn_hf, cat_hf, M);
            if (!try_wo_b_int8(q, wo_b, cat_hf, out, M)) project_half(q, wo_b, cat_hf, out, M);
            return;
        }
        if (mla_packed) throw std::logic_error("DeepSeek41: wo_a prefill rejected after fused MLA pack");
        if (dense_xmx_packed_ && fast_kquant_prefill_ && M >= 16 && !verify_mode_on() &&
            (wo_a.type == GGML_Q5_K || wo_a.type == GGML_Q6_K) &&
            wo_a.K == kOGroupIn && wo_a.N == kOCat && wo_a.row_bytes == ggml_row_bytes(wo_a.type, kOGroupIn) &&
            dsv41_fast::launch_dsv41_kquant_grouped_wo_a(q, wo_a.type, wo_a.ptr, attn, cat, M)) {
            project_bf16_scratch(q, rk, wo_b, cat, out, M);
            return;
        }
        if (balanced_mode_ && balanced_dense_dpas_ && dense_xmx_packed_ && unsloth_bal_decode_ && M >= 1 && M <= 8) {
            if (wo_a.type == GGML_Q8_0_P &&
                dsv41_unsloth_bal::try_launch_q8p_strided_wo_a(
                    q, wo_a.type, wo_a.ptr, attn, cat, M, kOLora, kOGroupIn, kOGroups)) {
                project_bf16_scratch(q, rk, wo_b, cat, out, M);
                return;
            }
            if (wo_a.type == GGML_Q6_K &&
                dsv41_unsloth_bal::try_launch_q6k_xmx_strided_wo_a(
                    q, wo_a.type, wo_a.ptr, attn, cat, M, kOLora, kOGroupIn, kOGroups)) {
                project_bf16_scratch(q, rk, wo_b, cat, out, M);
                return;
            }
        }
        const bool bf16_woa_shape = wo_a.type == GGML_BF16 && wo_a.K == kOGroupIn && wo_a.N == kOCat &&
            wo_a.row_bytes == ggml_row_bytes(GGML_BF16, kOGroupIn);
        if (balanced_mode_ && M >= 1 && M <= 8 && bf16_woa_shape) {
            bool done = false;
            if (bf16_verify_dpas_active(M) && dsv41_bf16_dense::use_strided_woa(M) &&
                bf16_scratch_ok(rk, kQDim))
                done = try_launch_bf16_xmx_strided_wo_a(q, wo_a.ptr, attn, rk.q5k_hf, cat, M);
            // Below the DPAS crossover, retain the single-launch exact kernel so
            // Balanced verification never enters the 24-launch extract/insert loop.
            if (!done && lossless_bf16_woa_)
                done = launch_dsv41_lossless_strided_woa_1launch_bf16(q, wo_a.ptr, attn, cat, M);
            if (done) {
                project_bf16_scratch(q, rk, wo_b, cat, out, M);
                return;
            }
        }
        if (!balanced_mode_ && !dense_xmx_packed_ && lossless_strided_woa_1l_ && lossless_bf16_woa_ &&
            M >= 1 && M <= 8 && verify_chunk_cap(M, kVerifyChunkMax) == M && bf16_woa_shape &&
            launch_dsv41_lossless_strided_woa_1launch_bf16(q, wo_a.ptr, attn, cat, M)) {
            project_bf16_scratch(q, rk, wo_b, cat, out, M);
            return;
        }
        if (!balanced_mode_ && !dense_xmx_packed_ && lossless_strided_woa_1l_ && M >= 1 && M <= 8 &&
            wo_a.type == GGML_Q5_K && wo_a.K == kOGroupIn && wo_a.N == kOCat &&
            wo_a.row_bytes == ggml_row_bytes(wo_a.type, kOGroupIn) &&
            pf::launch_dsv41_lossless_strided_woa_1launch_q5k(
                q, wo_a.ptr, attn, cat, M, b70::kernel_plan::dsv41_plan())) {
            project_bf16_scratch(q, rk, wo_b, cat, out, M);
            return;
        }
        if (!balanced_mode_ && !dense_xmx_packed_ && lossless_strided_woa_1l_ && M >= 1 && M <= 8 &&
            verify_chunk_cap(M, kVerifyChunkMax) == M &&
            wo_a.type == GGML_Q6_K && wo_a.K == kOGroupIn && wo_a.N == kOCat &&
            wo_a.row_bytes == ggml_row_bytes(wo_a.type, kOGroupIn) &&
            dsv41_lossless_q6k::launch_dsv41_lossless_strided_woa_1launch_q6k(q, wo_a.ptr, attn, cat, M,
                                                                             b70::kernel_plan::dsv41_plan())) {
            project_bf16_scratch(q, rk, wo_b, cat, out, M);
            return;
        }
        if (!balanced_mode_ && !dense_xmx_packed_ && lossless_strided_woa_1l_ && lossless_q8_mr_ && M >= 1 && M <= 8 &&
            verify_chunk_cap(M, kVerifyChunkMax) == M &&
            wo_a.type == GGML_Q8_0 && wo_a.K == kOGroupIn && wo_a.N == kOCat &&
            wo_a.row_bytes == ggml_row_bytes(GGML_Q8_0, kOGroupIn) &&
            dsv41_lossless_q8_0::launch_dsv41_lossless_strided_woa_1launch_q8_0(q, wo_a.ptr, attn, cat, M,
                                                                               b70::kernel_plan::dsv41_plan())) {
            project_bf16_scratch(q, rk, wo_b, cat, out, M);
            return;
        }
        if (!balanced_mode_ && !dense_xmx_packed_ && lossless_strided_woa_ && M >= 2 && M <= 8 &&
            wo_a.type == GGML_Q5_K && wo_a.K == kOGroupIn && wo_a.N == kOCat &&
            wo_a.row_bytes == ggml_row_bytes(wo_a.type, kOGroupIn) &&
            rk.q && rk.ex_a_batch && rk.ex_a_batch_floats >= size_t(M) * kOCat &&
            pf::try_launch_dsv41_lossless_strided_woa_q5k(q, wo_a.ptr, attn, cat, M, rk.q, rk.ex_a_batch)) {
            project_bf16_scratch(q, rk, wo_b, cat, out, M);
            return;
        }
        // Raw-GGUF Balanced fallback (never invoked when dense weights are XMX-repacked).
        if (can_raw_q6k_decode(M) && wo_a.type == GGML_Q6_K && wo_a.K == kOGroupIn && wo_a.N == kOCat &&
            wo_a.row_bytes == ggml_row_bytes(GGML_Q6_K, kOGroupIn) && rk.q &&
            dsv41_q6k_decode::detail::q6k_decode_cfg(kOLora, kOGroupIn, kOGroups, M) != 0 &&
            dsv41_q6k_decode::detail::valid_pack_io(q.is_in_order(), attn, reinterpret_cast<const void*>(rk.q),
                                                    size_t(M) * kQDim) &&
            dsv41_q6k_decode::detail::valid_dense_io(
                q.is_in_order(), wo_a.ptr, reinterpret_cast<const void*>(rk.q), cat, M, kOLora, kOGroupIn, kOGroups,
                dsv41_q6k_decode::detail::q6k_decode_cfg(kOLora, kOGroupIn, kOGroups, M), kQDim, kOCat)) {
            auto* dec_attn_hf = reinterpret_cast<sycl::half*>(rk.q);
            dsv41_q6k_decode::launch_dsv41_q6k_pack_f32_to_f16(q, attn, dec_attn_hf, size_t(M) * kQDim);
            if (!dsv41_q6k_decode::try_launch_dsv41_q6k_decode(q, wo_a.ptr, dec_attn_hf, cat, M, kOLora, kOGroupIn,
                                                               kOGroups, kQDim, kOCat))
                throw std::logic_error("DeepSeek41: raw Q6_K wo_a decode rejected after validation");
            if (rk.q5k_hf && wo_b.type == GGML_Q6_K && wo_b.K == kOCat && wo_b.N == kEmbd &&
                wo_b.row_bytes == ggml_row_bytes(GGML_Q6_K, kOCat) &&
                dsv41_q6k_decode::detail::q6k_decode_cfg(kEmbd, kOCat, 1, M) != 0 &&
                dsv41_q6k_decode::detail::valid_pack_io(q.is_in_order(), cat, rk.q5k_hf, size_t(M) * kOCat) &&
                dsv41_q6k_decode::detail::valid_dense_io(
                    q.is_in_order(), wo_b.ptr, rk.q5k_hf, out, M, kEmbd, kOCat, 1,
                    dsv41_q6k_decode::detail::q6k_decode_cfg(kEmbd, kOCat, 1, M), kOCat, kEmbd)) {
                dsv41_q6k_decode::launch_dsv41_q6k_pack_f32_to_f16(q, cat, rk.q5k_hf, size_t(M) * kOCat);
                if (!dsv41_q6k_decode::try_launch_dsv41_q6k_decode(q, wo_b.ptr, rk.q5k_hf, out, M, kEmbd, kOCat))
                    throw std::logic_error("DeepSeek41: raw Q6_K wo_b decode rejected after validation");
            } else {
                project_bf16_scratch(q, rk, wo_b, cat, out, M);
            }
            return;
        }
        const bool l_m32 = lossless_dense_m32_ && !balanced_mode_ && row_invariant && (verify_rows_ == 0);
        if (l_m32 && !dense_xmx_packed_ && lossless_pf_slice_ && M > 8 &&
            dsv41_lossless_pf_slice::try_launch_sliced_strided_woa_lossless(
                q, wo_a.type, wo_a.ptr, wo_a.row_bytes, wo_a.K, wo_a.N, attn, cat, M, lossless_q8_mr_,
                lossless_bf16_woa_)) {
            project_bf16_scratch(q, rk, wo_b, cat, out, M);
            return;
        }
        dsv41_graph_detail::project_attn_out_dense(q, wo_a, wo_b, attn, rk.grp_in, rk.grp_out, cat, out, M,
                                                   dense_xmx_packed_, balanced_q8p_fp16_prefill_, l_m32,
                                                   fast_wo_a_ ? rk.q : nullptr,
                                                   fast_wo_a_ ? attn : nullptr, fast_kquant_prefill_);
    }

    void start_engram(const int32_t* tokens, int M) {
        using namespace dsv41_graph_detail;
        if (wide_step_active_) {
            constexpr size_t stride = 2 * kEngramCols;
            engram_rows.resize(size_t(M) * stride);
            for (int m = 0; m < M; ++m) {
                slot_engram_hist_[wide_row_slots_[m]]->push_batch(tokens + m, nullptr, 1, wide_engram_row_);
                std::copy_n(wide_engram_row_.data(), stride, engram_rows.data() + size_t(m) * stride);
            }
        } else if (verify_tree_active_)
            engram_hist->push_tree(tokens, verify_tree_proposal_.parent_idx, size_t(M), engram_rows);
        else
            slot_engram_hist_[active_slot_]->push_batch(tokens, nullptr, size_t(M), engram_rows);  // [M, 2, 24]
        for (size_t e = 0; e < 2; ++e) {
            auto& rows = module_rows[e];
            rows.resize(size_t(M) * kEngramCols);
            for (int m = 0; m < M; ++m)
                std::copy_n(engram_rows.data() + (size_t(m) * 2 + e) * kEngramCols, kEngramCols,
                            rows.data() + size_t(m) * kEngramCols);
            engram_gen[e] = engram_reader->start_prefetch(int(e), rows.data(), size_t(M));
        }
    }

    void embed(const int32_t* tokens, int M) {
        using namespace dsv41_graph_detail;
        if (embed_host_) {
            // --embed-host: the quantized rows are read from the mapped file on the host, staged on blocks[0].owner
            // (rank 0) as a dense M-row table and decoded there by the same lookup kernel (row m -> index m), so the
            // decoded bits match the resident-table path.
            const int r0 = blocks[0].owner;
            auto& d = devs[size_t(r0)];
            Rank& rk = ranks[size_t(r0)];
            const size_t row_bytes = tok_embd.row_bytes;
            InlineTokens8 in{};
            for (int m = 0; m < M; ++m) {
                embd_rows_idx_[size_t(m)] = tokens[m] < 0 ? -1 : m;
                if (M <= 8) in.ids[m] = embd_rows_idx_[size_t(m)];
            }
            read_host_embd_rows(tok_embd_host_, row_bytes, tokens, M, tok_embd_host_rows_.data());
            d.q.memcpy(tok_embd_stage_, tok_embd_host_rows_.data(), size_t(M) * row_bytes);
            if (M > 8) d.q.memcpy(rk.tokens, embd_rows_idx_.data(), size_t(M) * sizeof(int32_t));
            d.q.wait_and_throw();  // both host buffers are pageable and reused by the next chunk
            launch_embed_lookup(d.q, tok_embd.type, tok_embd_stage_, M <= 8 ? nullptr : rk.tokens, rk.embd, M, kEmbd,
                                1.0f, in);
        } else {
            const int er = embd_rank_;
            auto& d = devs[size_t(er)];
            Rank& rk = ranks[size_t(er)];
            InlineTokens8 in{};
            if (M <= 8) {
                std::copy_n(tokens, M, in.ids);
            } else {
                d.q.memcpy(rk.tokens, tokens, size_t(M) * sizeof(int32_t));
                d.q.wait_and_throw();  // the caller owns the pageable host buffer
            }
            launch_embed_lookup(d.q, tok_embd.type, tok_embd.ptr, M <= 8 ? nullptr : rk.tokens, rk.embd, M, kEmbd, 1.0f,
                                in);
            if (ep6_fast_)
                ep_comm->handoff_embedding_4_to_0(rk.embd, ranks[0].embd, M);
            else if (er != blocks[0].owner)  // self-copy guard: the lookup already wrote the owner's buffer
                epn_comm_->handoff_embedding(er, blocks[0].owner, rk.embd, ranks[size_t(blocks[0].owner)].embd, M);
        }
        dsv41_hc::launch_dsv41_hc_init_replicate(devs[0].q, ranks[0].embd, ranks[0].streams, ranks[0].pre_prev,
                                                 uint32_t(M));
    }

    void engram_inject(const Block& b, int M) {
        using namespace dsv41_graph_detail;
        auto& q = devs[size_t(b.owner)].q;
        Rank& rk = ranks[size_t(b.owner)];
        const size_t e = size_t(b.engram);
        uint64_t wait_ns = 0;
        EngramStage& stage = engram_stage_[e];
        const bool pinned = stage.p && size_t(M) <= stage.rows;
        if (stage.copy) {   // the previous step's copy must have read the stage before it is refilled
            stage.copy->wait_and_throw();
            stage.copy.reset();
        }
        void* const host_rows = pinned ? static_cast<void*>(stage.p) : static_cast<void*>(engram_host.data());
        const uint64_t gen = std::exchange(engram_gen[e], uint64_t{0});
        if (engram_raw_mxfp8_)
            engram_reader->consume_or_read_raw(gen, int(e), module_rows[e].data(), size_t(M),
                                               static_cast<uint8_t*>(host_rows), &wait_ns);
        else
            engram_reader->consume_or_read(gen, int(e), module_rows[e].data(), size_t(M),
                                           static_cast<float*>(host_rows), &wait_ns);
        engram_wait_ns[e] += wait_ns;
        const bool raw_int8 = can_engram_kv_mxfp8(q, b, rk, M);
        sycl::event copied = q.memcpy(engram_raw_mxfp8_ && !raw_int8 ? rk.q : rk.engram_in, host_rows,
                                      size_t(M) * engram_row_bytes());
        if (pinned) stage.copy = std::move(copied);
        // Lookahead: this module's slot is free again, so start the next chunk's read now. Its dedup sort overlaps
        // the copy above; the reads overlap the rest of this chunk.
        if (next_prefill_ready_)
            (void)engram_reader->start_prefetch(int(e), next_module_rows_[e].data(), size_t(next_prefill_M_));
        if (!pinned) q.wait_and_throw();   // the pageable buffer is shared by both modules
        bool engram_done = engram_raw_mxfp8_ && engram_kv_from_mxfp8(q, b, rk, M, raw_int8);
        if (!engram_done) engram_done = try_engram_kv_q6k_int8(q, b, rk, M);
        if (!engram_done && can_project_q5k(b.engram_kv, M)) {
            dsv41_prefill_fast::launch_pack_f32_to_fp16_sum(q, rk.engram_in, rk.q5k_hf, rk.q5k_sx, M, kEngramIn);
            engram_done = try_project_q5k(q, rk, b.engram_kv, rk.engram_kv_out, M);
        } else if (!engram_done && can_project_q6k_v6(q, b.engram_kv, rk.q5k_hf, rk.engram_kv_out, M)) {
            dsv41_fast::launch_dsv41_pack_f32_to_fp16(q, rk.engram_in, rk.q5k_hf, size_t(M) * kEngramIn);
            engram_done = try_project_q6k_v6_buf(q, b.engram_kv, rk.q5k_hf, rk.engram_kv_out, M);
        }
        if (!engram_done) project(q, b.engram_kv, rk.engram_in, rk.engram_kv_out, M);
        if (!engram_fast_ || !dsv41_engram_fast::try_launch_inject(q, rk.streams, rk.engram_kv_out, b.engram_gate, M, kEmbd,
                                                                   rms_eps))
            dsv41::launch_dsv41_engram_inject(q, rk.streams, rk.engram_kv_out, b.engram_gate, nullptr, rk.streams, M,
                                              kEmbd, rms_eps);
    }

    dsv41_attn::CompRows comp_rows_for_slot(const Block& b, int slot) const {
        if (blocks[size_t(b.kv_src)].owner == b.owner) return slot_sources_[slot][size_t(b.kv_src)].view();
        return slot_mirrors_[slot][size_t(mirror_slot_of_rank_[size_t(b.owner)])].view();  // validated at load
    }

    dsv41_attn::CompRows tree_comp_for(const Block& b) const {
        if (blocks[size_t(b.kv_src)].owner == b.owner) return tree_comp_[size_t(b.kv_src)];
        return tree_comp_mirror_[size_t(mirror_slot_of_rank_[size_t(b.owner)])];
    }

    void commit_source(const Block& b, int M, int pos0) {
        using namespace dsv41_graph_detail;
        auto& q = devs[size_t(b.owner)].q;
        Rank& rk = ranks[size_t(b.owner)];
        const bool f32_dpas = balanced_mode_ && f32_dpas_;
        const bool f32_dpas_slm = f32_dpas_slm_;
        bool kv_done = false;
#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)
        static_assert(dsv41_commit_fast::kKvK == kEmbd && dsv41_commit_fast::kDim == kHeadDim);
        kv_done = use_commit_kv_fast() &&
                  dsv41_commit_fast::try_commit_kv(q, b.comp_kv, b.ratio > 1 ? b.comp_gate : nullptr, rk.cur, rk.state_kv,
                                                   b.ratio > 1 ? rk.state_gate : nullptr, M);
#endif
        if (!kv_done)
            dsv41_attn::matmul_f32_f32acc(q, b.comp_kv, rk.cur, rk.state_kv, M, kHeadDim, kEmbd, nullptr, fast_f32_matmul_,
                                          fast_f32_gemm_, f32_dpas, f32_dpas_slm);
        // Ratio 1 pools one row per block, so llama's zero-filled gate never changes a value: Track A takes no gate.
        const float* gate = nullptr;
        if (b.ratio > 1) {
            if (!kv_done)
                dsv41_attn::matmul_f32_f32acc(q, b.comp_gate, rk.cur, rk.state_gate, M, kHeadDim, kEmbd, nullptr,
                                              fast_f32_matmul_, fast_f32_gemm_, f32_dpas, f32_dpas_slm);
            gate = rk.state_gate;
        }
        if (verify_rows_ > 0 && b.ratio == 2) {
            // Rollback: the pending pair row is the last kept row's state when the kept prefix ends on an odd count.
            const size_t bytes = size_t(M) * kHeadDim * sizeof(float);
            q.memcpy(comp_save_kv[size_t(b.il)], rk.state_kv, bytes);
            q.memcpy(comp_save_gate[size_t(b.il)], rk.state_gate, bytes);
        }
        // Index K from the normalized, RoPE-free latent: [rows, 512] -> [rows, 128] (BF16 weight widened to FP32).
        const float* idx_k_w = b.idx_attn_k;
        const bool fast_matmul = fast_f32_matmul_;
        const bool fast_gemm = fast_f32_gemm_;
        const auto idx_k = [&q, idx_k_w, fast_matmul, fast_gemm, f32_dpas, f32_dpas_slm](
                               const float* latent, float* out, int rows) {
            dsv41_attn::matmul_f32_f32acc(q, idx_k_w, latent, out, rows, kIdxDim, kHeadDim, nullptr, fast_matmul,
                                          fast_gemm, f32_dpas, f32_dpas_slm);
        };
        if (verify_tree_active_) {
            dsv41_attn::stage_compressed_tree_source(
                q, sources[size_t(b.il)], rk.state_kv, gate, b.comp_norm, b.idx_k_norm, pos0, verify_tree_mask_,
                rms_eps, rk.scratch_comp, rk.scratch_ik, rk.scratch_pos, idx_k, tree_comp_[size_t(b.il)]);
            return;
        }
        if (wide_step_active_) {
            if (commit_wide_fast_ && M > 1 && M <= kWide) {
                std::array<const dsv41_attn::CompressedSourceCache*, kWide> caches{};
                for (int m = 0; m < M; ++m) caches[size_t(m)] = &slot_sources_[wide_row_slots_[m]][b.il];
                if (dsv41_commit_fast::try_commit_wide(q, caches, wide_row_pos_, M, rk.state_kv, gate, b.comp_norm,
                                                       b.idx_k_norm, rms_eps, rk.scratch_comp, rk.scratch_ik, idx_k)) {
                    if (b.cand_source)
                        for (int m = 0; m < M; ++m)
                            wide_commit20_[m] = dsv41_attn::detail::completed(wide_row_pos_[m], 1, b.ratio);
                    return;
                }
            }
            for (int m = 0; m < M; ++m) {
                const size_t off = size_t(m) * kHeadDim;
                const auto cr = dsv41_attn::commit_compressed_source(
                    q, slot_sources_[wide_row_slots_[m]][b.il], rk.state_kv + off, gate ? gate + off : nullptr,
                    b.comp_norm, b.idx_k_norm, wide_row_pos_[m], 1, rms_eps,
                    rk.scratch_comp, rk.scratch_ik, rk.scratch_pos, idx_k);
                if (b.cand_source) wide_commit20_[m] = cr;
            }
            return;
        }
        const dsv41_attn::CommitRange cr = dsv41_attn::commit_compressed_source(
            q, slot_sources_[active_slot_][b.il], rk.state_kv, gate, b.comp_norm, b.idx_k_norm, pos0, M, rms_eps,
            rk.scratch_comp, rk.scratch_ik, rk.scratch_pos, idx_k);
        if (b.cand_source) last_commit20 = cr;
    }

    bool dist_idx20_available() const {
        return dist_idx20_ && ep6_fast_ && ep_comm && n_ranks_ == dsv41_graph_detail::kRanks && mirror_ranks_.size() == 2 &&
               mirror_ranks_[0] == dsv41_ep::kSource20MirrorRanks[0] &&
               mirror_ranks_[1] == dsv41_ep::kSource20MirrorRanks[1] && ep_comm->can_dist_idx20();
    }

    // Wave-30B (#637): select_topk of source 20 for one contiguous chunk on ranks 3, 4 and 5, rk.iq / rk.iw being ready on
    // rank 3. Replaces the selection and the mirror_source20 behind it. Ranks 4 and 5 own no block before 28, so their query
    // and selection buffers are idle, and their rk.cat (32 KiB per row) holds the 2 KiB per row of top-k IDs that go to rank 3.
    // False: nothing was submitted.
    bool try_dist_idx20(const Block& b, int M, int pos0) {
        using namespace dsv41_graph_detail;
        if (!dist_idx20_available()) return false;
        const DistIdx20Plan dp = plan_dist_idx20(
            dist_idx20_, verify_tree_active_, wide_step_active_, b.il == kCandSource, b.ratio, pos0, M,
            std::min(max_chunk, ep_comm->max_M()), last_commit20.num_rows, ep_comm->mirror_chunk_rows(), true, true);
        if (!dp.active) return false;
        static_assert(size_t(kOCat) * sizeof(float) >= size_t(kTopKRows) * sizeof(int32_t));
        const std::array<int, 3> rank{b.owner, mirror_ranks_[0], mirror_ranks_[1]};
        const std::array<int, 4> cut{0, dp.m1, dp.m2, M};
        Rank &r3 = ranks[size_t(rank[0])], &r4 = ranks[size_t(rank[1])], &r5 = ranks[size_t(rank[2])];
        const auto mirrors = mirror_rows_for_slot(active_slot_);
        const std::array<dsv41_attn::CompRows, 3> comp{comp_rows_for_slot(b, active_slot_), mirrors[0], mirrors[1]};
        const std::array<int32_t*, 3> topk{topk_rows[size_t(b.il)], reinterpret_cast<int32_t*>(r4.cat),
                                           reinterpret_cast<int32_t*>(r5.cat)};
        // FP4: the planes of the new rows go first, on their own; the scatter then carries only the queries.
        if (kv_fp4_) mirror_source20(comp[0], mirrors, last_commit20.first_row, last_commit20.num_rows, nullptr, 0);
        const int ph = ep_comm->scatter_source20_idx(
            comp[0].f16, mirrors[0].f16, mirrors[1].f16, kv_fp4_ ? 0 : last_commit20.first_row,
            kv_fp4_ ? 0 : last_commit20.num_rows, r3.iq, r4.iq, r5.iq, kIdxQ,
            r3.iw, r4.iw, r5.iw, kIdxHeads, dp.m1, dp.m2, M);
        try {
            for (size_t i = 0; i < rank.size(); ++i) {
                Rank& rk = ranks[size_t(rank[i])];
                int kb = 0, ks = 0;
                dsv41_attn::select_lightning_topk(
                    devs[size_t(rank[i])].q, comp[i], rk.iq, rk.iw, pos0 + cut[i], cut[i + 1] - cut[i], b.ratio, true, nullptr,
                    0, rk.cand + size_t(cut[i]) * size_t(dp.kb), kb, topk[i], ks, rk.sel_scores, rk.sel_cap, rk.sel_idx,
                    rk.sel_cap, kTopKRows, kCandBlock, kCandTopKBlocks, fast_lightning_topk_,
                    balanced_mode_ && balanced_topk_dpas_, topk_stages_, topk_dpas_batch_, topk_merge_wide_,
                    topk_fast_merge_, topk_restricted_fast_);
                if (kb != dp.kb || ks != dp.kr)
                    throw std::runtime_error("DeepSeek41: distributed source-20 selection returned an unexpected width on rank " +
                                             std::to_string(rank[i]));
            }
            ep_comm->allgather_source20_idx(ph, r3.cand, r4.cand, r5.cand, dp.kb, topk[0], topk[1], topk[2], dp.kr, dp.m1,
                                            dp.m2, M);
        } catch (...) {   // no pull from rank 3's exchange region may outlive this call
            for (int r : rank) {
                try { devs[size_t(r)].q.wait(); } catch (...) {}
            }
            throw;
        }
        k_sel[size_t(b.il)] = dp.kr;
        last_k_blk = dp.kb;
        return true;   // last_commit20 stays: the serial trace reads it
    }

    static unsigned parse_topk_stages(const char* s) {
        if (!s || !*s) return 7u;
        char* end = nullptr;
        const long v = std::strtol(s, &end, 10);
        const unsigned stages = *end || end == s ? 7u : unsigned(std::clamp(v, 1l, 7l));
        if (stages != 7u || v != 7)
            std::fprintf(stderr, "[DeepSeek41] WARN: B70_DSV41_TOPK_STAGES=%s -> %u (profiling only: select_topk_s covers "
                         "%s%s%s, every selection then runs again in full)\n", s, stages, stages & 1u ? "dedup " : "",
                         stages & 2u ? "score " : "", stages & 4u ? "merge" : "");
        return stages;
    }

    void select_topk(const Block& b, int M, int pos0) {
        using namespace dsv41_graph_detail;
        auto& q = devs[size_t(b.owner)].q;
        Rank& rk = ranks[size_t(b.owner)];
        const bool f32_dpas = balanced_mode_ && f32_dpas_;
        bool q_done = false, proj_done = false;
#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)
        const bool f32_fast = use_f32_fast();
        q_done = f32_fast && dsv41_f32_fast::try_idx_q_b(q, b.idx_q_b_bf16, rk.qr, rk.iq, M);
#endif
        if (!q_done)
            dsv41_attn::matmul_f32_f32acc(q, b.idx_q_b, rk.qr, rk.iq, M, kIdxQ, kQLora, nullptr, fast_f32_matmul_,
                                          fast_f32_gemm_, f32_dpas, f32_dpas_slm_);
        dsv41_attn::rope_last64_inplace_f32(
            q, rk.iq, pos0, (verify_tree_active_ || wide_step_active_) ? rk.tree_pos_dev : nullptr, M, kIdxHeads, kIdxDim, b.ratio, true,
            fast_rope_);
#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)
        proj_done = f32_fast && dsv41_f32_fast::try_idx_proj(q, b.idx_proj_bf16, rk.cur, rk.iw, M);
#endif
        if (!proj_done)
            dsv41_attn::matmul_f32_f32acc(q, b.idx_proj, rk.cur, rk.iw, M, kIdxHeads, kEmbd, nullptr, fast_f32_matmul_,
                                          fast_f32_gemm_, f32_dpas, f32_dpas_slm_);
        dsv41_attn::scale_f32(q, rk.iw, size_t(M) * kIdxHeads, 1.0f / std::sqrt(float(kIdxDim * kIdxHeads)));
        const bool pick = b.cand_source;
        if (wide_step_active_) {
            dsv41_attn::WideTopkSlots slots{};
            bool batched = false;
            if (wide_attn_batch_ && M >= 1 && M <= kWide &&
                rk.sel_cap >= dsv41_attn::select_scratch_floats_needed(M)) {
                for (int m = 0; m < M; ++m) {
                    set_wide_rows(slots, m, comp_rows_for_slot(b, wide_row_slots_[m]));
                    slots.pos[m] = wide_row_pos_[m];
                    slots.n_comp[m] = b.ratio ? (slots.pos[m] + 1) / b.ratio : 0;
                    slots.topk_out[m] = topk_rows[b.il] + size_t(m) * kTopKRows;
                    if (pick) {
                        slots.cand_out[m] = rk.cand + size_t(m) * kCandTopKBlocks;
                    } else if (b.il > kCandSource && wide_k_blk_[m] > 0) {
                        slots.cand_in[m] = rk.cand + size_t(m) * kCandTopKBlocks;
                        slots.k_blk_in[m] = wide_k_blk_[m];
                    }
                }
                batched = dsv41_attn::select_lightning_topk_wide(
                    q, slots, rk.iq, rk.iw, M, b.ratio, pick, rk.sel_scores, rk.sel_cap, rk.sel_idx, rk.sel_cap,
                    kTopKRows, kCandBlock, kCandTopKBlocks, fast_lightning_topk_, balanced_mode_ && balanced_topk_dpas_,
                    topk_wide32_, topk_merge_wide_);
            }
            bool any_candidates = false;
            for (int m = 0; m < M; ++m) {
                int k_blk_out = slots.k_blk_out[m], ks = slots.k_sel_out[m];
                if (!batched) {
                    const bool use = !pick && b.il > kCandSource && wide_k_blk_[m] > 0;
                    int32_t* cand = (pick || use) ? rk.cand + size_t(m) * kCandTopKBlocks : nullptr;
                    dsv41_attn::select_lightning_topk(
                        q, comp_rows_for_slot(b, wide_row_slots_[m]), rk.iq + size_t(m) * kIdxQ, rk.iw + size_t(m) * kIdxHeads,
                        wide_row_pos_[m], 1, b.ratio, pick, use ? cand : nullptr, use ? wide_k_blk_[m] : 0,
                        pick ? cand : nullptr, k_blk_out, topk_rows[b.il] + size_t(m) * kTopKRows, ks,
                        rk.sel_scores, rk.sel_cap, rk.sel_idx, rk.sel_cap, kTopKRows, kCandBlock, kCandTopKBlocks,
                        fast_lightning_topk_, balanced_mode_ && balanced_topk_dpas_, topk_stages_, false,
                        topk_merge_wide_, topk_fast_merge_, topk_restricted_fast_);
                }
                if (ks < 0 || ks > kTopKRows || k_blk_out < 0 || k_blk_out > kCandTopKBlocks)
                    throw std::runtime_error("DeepSeek41: invalid wide lightning selection width");
                wide_k_sel_[b.il][m] = ks;
                if (pick) {
                    wide_k_blk_[m] = k_blk_out;
                    any_candidates |= k_blk_out > 0;
                }
            }
            if (!pick) return;
            if (try_mirror_source20_wide(b, M, any_candidates)) return;
            for (int m = 0; m < M; ++m) {
                const int s = wide_row_slots_[m];
                const auto cr = wide_commit20_[m];
                if (cr.num_rows)
                    mirror_source20(slot_sources_[s][b.il].view(), mirror_rows_for_slot(s),
                                    cr.first_row, cr.num_rows, nullptr, 0);
            }
            // EP6 validates row pointers even for a candidate-only transfer. Each consumer uses its own width.
            if (any_candidates)
                mirror_source20(slot_sources_[0][b.il].view(), mirror_rows_for_slot(0),
                                0, 0, rk.cand, M * kCandTopKBlocks);
            return;
        }
        const bool use = !pick && b.il > kCandSource && last_k_blk > 0;  // level two: score inside source 20's blocks
        int k_blk_out = 0, ks = 0;
        if (verify_tree_active_) {
            dsv41_attn::select_lightning_topk_tree(
                q, comp_rows_for_slot(b, active_slot_), tree_comp_for(b), rk.iq, rk.iw, pos0, verify_tree_mask_, b.ratio, pick,
                use ? rk.cand : nullptr, use ? last_k_blk : 0, pick ? rk.cand : nullptr,
                k_blk_out, topk_rows[size_t(b.il)], ks, rk.sel_scores, rk.sel_cap, rk.sel_idx, rk.sel_cap,
                kTopKRows, kCandBlock, kCandTopKBlocks);
            if (ks < 0 || ks > kTopKRows || k_blk_out < 0 || k_blk_out > kCandTopKBlocks)
                throw std::runtime_error("DeepSeek41: lightning tree selection returned an invalid width at block " +
                                         std::to_string(b.il));
            k_sel[size_t(b.il)] = ks;
            if (!pick) return;
            last_k_blk = k_blk_out;
            mirror_source20(tree_comp_[size_t(b.il)], tree_comp_mirror_, 0, M,
                            k_blk_out > 0 ? rk.cand : nullptr, M * k_blk_out);
            return;
        }
        if (pick && try_dist_idx20(b, M, pos0)) return;
        dsv41_attn::select_lightning_topk(q, comp_rows_for_slot(b, active_slot_), rk.iq, rk.iw, pos0, M, b.ratio, pick,
                                          use ? rk.cand : nullptr, use ? last_k_blk : 0, pick ? rk.cand : nullptr,
                                          k_blk_out, topk_rows[size_t(b.il)], ks, rk.sel_scores, rk.sel_cap,
                                          rk.sel_idx, rk.sel_cap, kTopKRows, kCandBlock, kCandTopKBlocks,
                                          fast_lightning_topk_, balanced_mode_ && balanced_topk_dpas_, topk_stages_,
                                          topk_dpas_batch_, topk_merge_wide_, topk_fast_merge_, topk_restricted_fast_);
        if (ks < 0 || ks > kTopKRows || k_blk_out < 0 || k_blk_out > kCandTopKBlocks)
            throw std::runtime_error("DeepSeek41: lightning selection returned an invalid width at block " +
                                     std::to_string(b.il));
        k_sel[size_t(b.il)] = ks;
        if (!pick) return;
        last_k_blk = k_blk_out;
        // Newly committed source-20 rows and this chunk's candidate blocks go to the mirrors on ranks 4 and 5.
        if (last_commit20.num_rows > 0 || k_blk_out > 0)
            mirror_source20(slot_sources_[active_slot_][b.il].view(), mirror_rows_for_slot(active_slot_),
                            last_commit20.first_row,
                            last_commit20.num_rows, rk.cand, M * k_blk_out);
    }

    void attention(const Block& b, int M, int pos0) {
        using namespace dsv41_graph_detail;
        auto& q = devs[size_t(b.owner)].q;
        Rank& rk = ranks[size_t(b.owner)];
        const bool qkv_prequant = next_qkv_i8_ready_ && next_qkv_i8_m_ == M && next_qkv_i8_il_ == b.il;
        clear_next_qkv_i8();
        const bool bal_dual_qkv_bf16 = bf16_verify_dpas_active(M) && M >= 2 &&
            b.wq_a.type == GGML_BF16 && b.wkv.type == GGML_BF16 &&
            b.wq_a.K == kEmbd && b.wq_a.N == kQLora && b.wkv.K == kEmbd && b.wkv.N == kHeadDim &&
            b.wq_a.row_bytes == ggml_row_bytes(GGML_BF16, kEmbd) && b.wkv.row_bytes == b.wq_a.row_bytes &&
            dsv41_bf16_dense::use_dual_qkv(M, b.wq_a.N, b.wkv.N, b.wq_a.K) && bf16_scratch_ok(rk, kEmbd) &&
            try_launch_bf16_xmx_dual_qkv(q, b.wq_a.ptr, b.wkv.ptr, rk.cur, rk.q5k_hf,
                                         rk.qa, rk.kv_raw, M, b.wq_a.N, b.wkv.N, b.wq_a.K);
        const bool dual_qkv = q5k_dual_qkv_ && balanced_mode_ && balanced_dense_dpas_ && dense_xmx_packed_ &&
                              fast_q5k_decode_ && M >= 1 && M <= 8 &&
                              b.wq_a.type == GGML_Q5_K && b.wkv.type == GGML_Q5_K &&
                              dsv41_prefill_fast::try_launch_dsv41_q5k_dual_qkv_decode(
                                  q, b.wq_a.ptr, b.wkv.ptr, rk.cur, rk.qa, rk.kv_raw, M, q5k_decode_exact_order_);
        const bool ll_dual_qkv = lossless_dual_qkv_ && !balanced_mode_ && !dense_xmx_packed_ &&
                                 M >= 1 && M <= 6 && verify_chunk_cap(M, kVerifyChunkMax) == M &&
                                 b.wq_a.type == GGML_Q5_K && b.wkv.type == GGML_Q5_K &&
                                 b.wq_a.K == kEmbd && b.wq_a.N == kQLora &&
                                 b.wkv.K == kEmbd && b.wkv.N == kHeadDim &&
                                 b.wq_a.row_bytes == ggml_row_bytes(GGML_Q5_K, kEmbd) &&
                                 b.wkv.row_bytes == ggml_row_bytes(GGML_Q5_K, kEmbd) &&
                                 dsv41_lossless_q5k::try_launch_dsv41_lossless_dual_qkv(
                                     q, b.wq_a.ptr, b.wkv.ptr, rk.cur, rk.qa, rk.kv_raw, M);
        const bool ll_dual_qkv_q6k = lossless_dual_qkv_ && !balanced_mode_ && !dense_xmx_packed_ &&
                                     M >= 1 && M <= 8 && verify_chunk_cap(M, kVerifyChunkMax) == M &&
                                     b.wq_a.type == GGML_Q6_K && b.wkv.type == GGML_Q6_K &&
                                     b.wq_a.K == kEmbd && b.wq_a.N == kQLora &&
                                     b.wkv.K == kEmbd && b.wkv.N == kHeadDim &&
                                     b.wq_a.row_bytes == ggml_row_bytes(GGML_Q6_K, kEmbd) &&
                                     b.wkv.row_bytes == ggml_row_bytes(GGML_Q6_K, kEmbd) &&
                                    dsv41_lossless_q6k::try_launch_dsv41_lossless_dual_qkv_q6k(
                                        q, b.wq_a.ptr, b.wkv.ptr, rk.cur, rk.qa, rk.kv_raw, M, 0,
                                        b70::kernel_plan::dsv41_plan());
        const bool ll_dual_qkv_q8 = lossless_dual_qkv_ && !balanced_mode_ && !dense_xmx_packed_ &&
                                    lossless_q8_dual_qkv_ &&
                                    M >= 1 && M <= 8 && verify_chunk_cap(M, kVerifyChunkMax) == M &&
                                    b.wq_a.type == GGML_Q8_0 && b.wkv.type == GGML_Q8_0 &&
                                    b.wq_a.K == kEmbd && b.wq_a.N == kQLora &&
                                    b.wkv.K == kEmbd && b.wkv.N == kHeadDim &&
                                    b.wq_a.row_bytes == ggml_row_bytes(GGML_Q8_0, kEmbd) &&
                                    b.wkv.row_bytes == ggml_row_bytes(GGML_Q8_0, kEmbd) &&
                                    dsv41_lossless_q8_0::try_launch_dsv41_lossless_dual_qkv_q8_0(
                                        q, b.wq_a.ptr, b.wkv.ptr, rk.cur, rk.qa, rk.kv_raw, M, 0,
                                        b70::kernel_plan::dsv41_plan());
        namespace m16 = dsv41_unsloth_bal_m16;
        const bool bal_m16 = use_bal_m16(M);
        const bool bal_m8 = M >= 1 && M <= 8 && balanced_mode_ && balanced_dense_dpas_ &&
                            dense_xmx_packed_ && unsloth_bal_decode_;
        // Wave-25H: rows [off, off + n) of a Balanced 17..32-row wide step.
        const auto qkv_chunks = [&](bool q8) {
            const auto io = [&](int off) {
                return std::tuple{rk.cur + size_t(off) * kEmbd, rk.qa + size_t(off) * kQLora,
                                  rk.kv_raw + size_t(off) * kHeadDim};
            };
            return run_bal_m16_chunks(M,
                [&](int off, int n) {
                    const auto [x, y0, y1] = io(off);
                    if (n >= 9)
                        return q8 ? m16::can_launch_q8p_dual_qkv_m16(q, b.wq_a.type, b.wkv.type, b.wq_a.ptr,
                                                                     b.wkv.ptr, x, y0, y1, n)
                                  : m16::can_launch_q6k_xmx_dual_qkv_m16(q, b.wq_a.type, b.wkv.type, b.wq_a.ptr,
                                                                         b.wkv.ptr, x, y0, y1, n);
                    return q8 ? dsv41_unsloth_bal::can_launch_q8p_dual_qkv(q, b.wq_a.type, b.wkv.type, b.wq_a.ptr,
                                                                           b.wkv.ptr, x, y0, y1, n, kQLora,
                                                                           kHeadDim, kEmbd)
                              : unsloth_bal_dec_v2_ &&
                                    dsv41_unsloth_bal::can_launch_q6k_xmx_dual_qkv(
                                        q, b.wq_a.type, b.wkv.type, b.wq_a.ptr, b.wkv.ptr, x, y0, y1, n, kQLora,
                                        kHeadDim, kEmbd);
                },
                [&](int off, int n) {
                    const auto [x, y0, y1] = io(off);
                    if (n >= 9)
                        return q8 ? m16::try_launch_q8p_dual_qkv_m16(q, b.wq_a.type, b.wkv.type, b.wq_a.ptr,
                                                                     b.wkv.ptr, x, y0, y1, n)
                                  : m16::try_launch_q6k_xmx_dual_qkv_m16(q, b.wq_a.type, b.wkv.type, b.wq_a.ptr,
                                                                         b.wkv.ptr, x, y0, y1, n);
                    return q8 ? dsv41_unsloth_bal::try_launch_q8p_dual_qkv(q, b.wq_a.type, b.wkv.type, b.wq_a.ptr,
                                                                           b.wkv.ptr, x, y0, y1, n, kQLora,
                                                                           kHeadDim, kEmbd)
                              : dsv41_unsloth_bal::try_launch_q6k_xmx_dual_qkv(
                                    q, b.wq_a.type, b.wkv.type, b.wq_a.ptr, b.wkv.ptr, x, y0, y1, n, kQLora,
                                    kHeadDim, kEmbd);
                });
        };
        // Wave-25N: one M32 dual-QKV launch on the clamped RTE FP16 pack of rk.cur in rk.attn (the M >= 33 handoff;
        // the fused q_a norm rewrites it as qr_hf afterwards), bit-identical to the chunks. Card-4 cold ABBA incl. the
        // pack, M = 17/24/32: Q8_0_P 34.7/36.6/41.7 -> 29.3/30.2/32.9 us, XMX-Q6_K 50.2/51.7/55.2 -> 37.5/38.5/45.1 us.
        // The Q6_K chunk tail (M8) needs unsloth_bal_dec_v2_, so the M32 launch does too.
        const auto qkv_m32 = [&](bool q8) {
            namespace m32 = dsv41_unsloth_bal_m32;
            auto* xh = reinterpret_cast<sycl::half*>(rk.attn);
            const auto can = [&] {
                return q8 ? m32::can_launch_q8p_dual_qkv_m32(q, b.wq_a.type, b.wkv.type, b.wq_a.ptr, b.wkv.ptr, nullptr,
                                                             xh, rk.qa, rk.kv_raw, M, kQLora, kHeadDim, kEmbd)
                          : unsloth_bal_dec_v2_ &&
                                m32::can_launch_q6k_xmx_dual_qkv_m32(q, b.wq_a.type, b.wkv.type, b.wq_a.ptr, b.wkv.ptr,
                                                                     nullptr, xh, rk.qa, rk.kv_raw, M, kQLora,
                                                                     kHeadDim, kEmbd);
            };
            if (!use_bal_m32(M) || !dsv41_fast::valid_half_pack(rk.cur, xh, size_t(M) * kEmbd) || !can())
                return false;
            if (q8 && try_dual_qkv_int8(q, b, rk, M, qkv_prequant)) return true;
            dsv41_fast::launch_dsv41_pack_f32_to_fp16(q, rk.cur, xh, size_t(M) * kEmbd);
            const bool done = q8
                ? m32::try_launch_q8p_dual_qkv_m32(q, b.wq_a.type, b.wkv.type, b.wq_a.ptr, b.wkv.ptr, nullptr, xh,
                                                   rk.qa, rk.kv_raw, M, kQLora, kHeadDim, kEmbd, use_q8p_v2(M))
                : m32::try_launch_q6k_xmx_dual_qkv_m32(q, b.wq_a.type, b.wkv.type, b.wq_a.ptr, b.wkv.ptr, nullptr, xh,
                                                       rk.qa, rk.kv_raw, M, kQLora, kHeadDim, kEmbd);
            if (!done) throw std::logic_error("DeepSeek41: validated M32 dual QKV declined");
            return true;
        };
        const bool bal_qkv_chunks = use_bal_m16_chunks(M);
        const bool bal_dual_qkv_q8p = b.wq_a.type == GGML_Q8_0_P && b.wkv.type == GGML_Q8_0_P &&
            (bal_m16 ? m16::try_launch_q8p_dual_qkv_m16(
                           q, b.wq_a.type, b.wkv.type, b.wq_a.ptr, b.wkv.ptr, rk.cur, rk.qa, rk.kv_raw, M)
                     : bal_m8 ? dsv41_unsloth_bal::try_launch_q8p_dual_qkv(
                           q, b.wq_a.type, b.wkv.type, b.wq_a.ptr, b.wkv.ptr, rk.cur, rk.qa,
                           rk.kv_raw, M, kQLora, kHeadDim, kEmbd)
                     : bal_qkv_chunks && (qkv_m32(true) || qkv_chunks(true)));
        const bool bal_dual_qkv_q6k_xmx = b.wq_a.type == GGML_Q6_K && b.wkv.type == GGML_Q6_K &&
            (try_dual_qkv_q6k_int8(q, b, rk, M, qkv_prequant) ? true
             : bal_m16 ? m16::try_launch_q6k_xmx_dual_qkv_m16(
                           q, b.wq_a.type, b.wkv.type, b.wq_a.ptr, b.wkv.ptr, rk.cur, rk.qa, rk.kv_raw, M)
                     : bal_m8 ? unsloth_bal_dec_v2_ && dsv41_unsloth_bal::try_launch_q6k_xmx_dual_qkv(
                           q, b.wq_a.type, b.wkv.type, b.wq_a.ptr, b.wkv.ptr, rk.cur, rk.qa,
                           rk.kv_raw, M, kQLora, kHeadDim, kEmbd)
                     : bal_qkv_chunks && (qkv_m32(false) || qkv_chunks(false)));
        const bool raw_dual_qkv_q6k = !ll_dual_qkv && !ll_dual_qkv_q6k && !ll_dual_qkv_q8 &&
                                      !bal_dual_qkv_q8p && !bal_dual_qkv_q6k_xmx &&
                                      can_raw_q6k_decode(M) && rk.q5k_hf &&
                                      b.wq_a.type == GGML_Q6_K && b.wkv.type == GGML_Q6_K &&
                                      b.wq_a.K == kEmbd && b.wq_a.N == kQLora &&
                                      b.wkv.K == kEmbd && b.wkv.N == kHeadDim &&
                                      b.wq_a.row_bytes == ggml_row_bytes(GGML_Q6_K, kEmbd) &&
                                      b.wkv.row_bytes == ggml_row_bytes(GGML_Q6_K, kEmbd) &&
                                      dsv41_q6k_decode::detail::q6k_pair_cfg(kQLora, kHeadDim, kEmbd, M) != 0 &&
                                      dsv41_q6k_decode::detail::valid_pack_io(q.is_in_order(), rk.cur, rk.q5k_hf,
                                                                              size_t(M) * kEmbd) &&
                                      dsv41_q6k_decode::detail::valid_pair_io(
                                          q.is_in_order(), b.wq_a.ptr, b.wkv.ptr, rk.q5k_hf, rk.qa, rk.kv_raw, M,
                                          kQLora, kHeadDim, kEmbd,
                                          dsv41_q6k_decode::detail::q6k_pair_cfg(kQLora, kHeadDim, kEmbd, M));
        if (raw_dual_qkv_q6k) {
            dsv41_q6k_decode::launch_dsv41_q6k_pack_f32_to_f16(q, rk.cur, rk.q5k_hf, size_t(M) * kEmbd);
            if (!dsv41_q6k_decode::try_launch_dsv41_q6k_pair(q, b.wq_a.ptr, b.wkv.ptr, rk.q5k_hf, rk.qa, rk.kv_raw,
                                                             M, kQLora, kHeadDim, kEmbd))
                throw std::logic_error("DeepSeek41: raw Q6_K dual QKV decode rejected after validation");
        }
        // The dual kernel has its own speed gate. Standalone wkv loses at M=256.
        const bool dual_qkv_v6 = !dual_qkv && !ll_dual_qkv && !ll_dual_qkv_q6k && !ll_dual_qkv_q8 &&
            !bal_dual_qkv_q8p && !bal_dual_qkv_q6k_xmx && !raw_dual_qkv_q6k &&
            q5k_prefill_v6_ && q5k_dual_qkv_v6_ &&
            fast_q5k(M) && !verify_mode_on() && dsv41_qkv_v6::cfg_dual_qkv(M) != 0 &&
            dsv41_prefill_fast::q5k_shape_ok(b.wq_a.type, b.wq_a.ptr, M, b.wq_a.N, b.wq_a.K) &&
            dsv41_prefill_fast::q5k_shape_ok(b.wkv.type, b.wkv.ptr, M, b.wkv.N, b.wkv.K) &&
            b.wq_a.K == kEmbd && b.wq_a.N == kQLora && b.wkv.K == kEmbd && b.wkv.N == kHeadDim &&
            b.wq_a.row_bytes == ggml_row_bytes(GGML_Q5_K, kEmbd) &&
            b.wkv.row_bytes == ggml_row_bytes(GGML_Q5_K, kEmbd) && q.is_in_order() &&
            dsv41_qkv_v6::valid_dual_qkv_io(b.wq_a.ptr, b.wkv.ptr, rk.q5k_hf, rk.qa, rk.kv_raw, M);
        if (dual_qkv_v6) {
            dsv41_fast::launch_dsv41_pack_f32_to_fp16(q, rk.cur, rk.q5k_hf, size_t(M) * kEmbd);
            if (!dsv41_qkv_v6::try_launch_dsv41_q5k_dual_qkv_prefill_v6(
                    q, b.wq_a.ptr, b.wkv.ptr, rk.q5k_hf, rk.qa, rk.kv_raw, M, b.wq_a.N, b.wkv.N, b.wq_a.K))
                throw std::logic_error("DSV41 Q5_K dual QKV V6 rejected validated inputs");
        }
        const bool dual_qkv_q6k_v6 = !dual_qkv && !ll_dual_qkv && !ll_dual_qkv_q6k && !ll_dual_qkv_q8 &&
            !bal_dual_qkv_q8p && !bal_dual_qkv_q6k_xmx && !raw_dual_qkv_q6k && !dual_qkv_v6 &&
            q6k_prefill_v6_ && q6k_dual_qkv_v6_ && q6k_v6_scales_ok_.load(std::memory_order_relaxed) && fast_q5k(M) && !verify_mode_on() &&
            dsv41_q6k_qkv_v6::cfg_dual_qkv(M) != 0 &&
            b.wq_a.type == GGML_Q6_K && b.wkv.type == GGML_Q6_K &&
            b.wq_a.K == kEmbd && b.wq_a.N == kQLora && b.wkv.K == kEmbd && b.wkv.N == kHeadDim &&
            b.wq_a.row_bytes == ggml_row_bytes(GGML_Q6_K, kEmbd) &&
            b.wkv.row_bytes == ggml_row_bytes(GGML_Q6_K, kEmbd) && q.is_in_order() &&
            dsv41_q6k_qkv_v6::valid_dual_qkv_io(b.wq_a.ptr, b.wkv.ptr, rk.q5k_hf, rk.qa, rk.kv_raw, M);
        if (dual_qkv_q6k_v6) {
            dsv41_fast::launch_dsv41_pack_f32_to_fp16(q, rk.cur, rk.q5k_hf, size_t(M) * kEmbd);
            if (!dsv41_q6k_qkv_v6::try_launch_dsv41_q6k_dual_qkv_prefill_v6(
                    q, b.wq_a.ptr, b.wkv.ptr, rk.q5k_hf, rk.qa, rk.kv_raw, M, b.wq_a.N, b.wkv.N, b.wq_a.K))
                throw std::logic_error("DSV41 Q6_K dual QKV V6 rejected validated inputs");
        }
        auto* p_cur_hf = reinterpret_cast<sycl::half*>(rk.attn);
        const bool bal_q8p_pf_dual_qkv = !dual_qkv && !ll_dual_qkv && !ll_dual_qkv_q6k && !ll_dual_qkv_q8 &&
            !bal_dual_qkv_q8p && !bal_dual_qkv_q6k_xmx && !raw_dual_qkv_q6k && !dual_qkv_v6 && !dual_qkv_q6k_v6 &&
            q8p_pf_fast_ && fast_q8p(M) && balanced_moe_dpas_ &&
            b.wq_a.type == GGML_Q8_0_P && b.wkv.type == GGML_Q8_0_P &&
            dsv41_q8p_pf::can_launch_q8p_fp16_dual_qkv(
                q, b.wq_a.ptr, b.wkv.ptr, p_cur_hf, rk.qa, rk.kv_raw, M, kQLora, kHeadDim, kEmbd);
        if (bal_q8p_pf_dual_qkv && !try_dual_qkv_int8(q, b, rk, M, qkv_prequant)) {
            dsv41_fast::launch_dsv41_pack_f32_to_fp16(q, rk.cur, p_cur_hf, size_t(M) * kEmbd);
            if (!dsv41_q8p_pf::try_launch_q8p_fp16_dual_qkv(
                    q, b.wq_a.ptr, b.wkv.ptr, p_cur_hf, rk.qa, rk.kv_raw, M, kQLora, kHeadDim, kEmbd))
                throw std::logic_error("DeepSeek41: Q8_0_P dual QKV prefill rejected after validation");
        }
        const bool ll_sliced_dual_qkv = !dual_qkv && !ll_dual_qkv && !ll_dual_qkv_q6k && !ll_dual_qkv_q8 &&
            !bal_dual_qkv_q8p && !bal_dual_qkv_q6k_xmx && !raw_dual_qkv_q6k && !dual_qkv_v6 && !dual_qkv_q6k_v6 &&
            !bal_q8p_pf_dual_qkv && !balanced_mode_ && !dense_xmx_packed_ && lossless_dual_qkv_ &&
            lossless_pf_slice_ && row_invariant && (verify_rows_ == 0) && M > 8 &&
            dsv41_lossless_pf_slice::try_launch_sliced_dual_qkv_lossless(
                q, b.wq_a.type, b.wkv.type, b.wq_a.ptr, b.wkv.ptr, b.wq_a.row_bytes, b.wkv.row_bytes,
                rk.cur, rk.qa, rk.kv_raw, M, kQLora, kHeadDim, kEmbd, lossless_q8_dual_qkv_);
        const bool any_dual_qkv = bal_dual_qkv_bf16 || dual_qkv || ll_dual_qkv || ll_dual_qkv_q6k || ll_dual_qkv_q8 || bal_dual_qkv_q8p ||
                                  bal_dual_qkv_q6k_xmx || raw_dual_qkv_q6k || dual_qkv_v6 || dual_qkv_q6k_v6 ||
                                  bal_q8p_pf_dual_qkv || ll_sliced_dual_qkv;
        const bool qa_q5k = !any_dual_qkv && can_project_q5k(b.wq_a, M);
        const bool kv_q5k = !any_dual_qkv && can_project_q5k(b.wkv, M);
        const bool pack_q5k = qa_q5k || kv_q5k;
        const bool qa_q6k = !any_dual_qkv && can_project_q6k_v6(q, b.wq_a, rk.q5k_hf, rk.qa, M);
        const bool kv_q6k = !any_dual_qkv && can_project_q6k_v6(q, b.wkv, rk.q5k_hf, rk.kv_raw, M);
        const bool pack_q6k = !pack_q5k && (qa_q6k || kv_q6k);
        // Preserve the Wave-20J dispatch gate (formerly depended on MoE workspace
        // allocation). Q8_0_P can share the rounded halves or use the idle MLA output.
        const bool q8p = !any_dual_qkv && fast_q8p(M) && balanced_moe_dpas_;
        auto* p = q8p ? ((pack_q5k || pack_q6k) ? rk.q5k_hf : reinterpret_cast<sycl::half*>(rk.attn)) : nullptr;
        const bool qa_half = p && can_project_half(b.wq_a, p, rk.qa, M);
        const bool kv_half = p && can_project_half(b.wkv, p, rk.kv_raw, M);
        if (pack_q5k)
            dsv41_prefill_fast::launch_pack_f32_to_fp16_sum(q, rk.cur, rk.q5k_hf, rk.q5k_sx, M, kEmbd);
        else if (pack_q6k)
            dsv41_fast::launch_dsv41_pack_f32_to_fp16(q, rk.cur, rk.q5k_hf, size_t(M) * kEmbd);
        else if (qa_half || kv_half)
            dsv41_fast::launch_dsv41_pack_f32_to_fp16(q, rk.cur, p, size_t(M) * kEmbd);
        if (!any_dual_qkv) {
            if (qa_half) project_half(q, b.wq_a, p, rk.qa, M);
            else if (!(qa_q5k && try_project_q5k(q, rk, b.wq_a, rk.qa, M)) &&
                     !(qa_q6k && try_project_q6k_v6_buf(q, b.wq_a, rk.q5k_hf, rk.qa, M)))
                project(q, b.wq_a, rk.cur, rk.qa, M);
            if (kv_half) project_half(q, b.wkv, p, rk.kv_raw, M);
        }
        const bool kv_done = any_dual_qkv || kv_half ||
                             (kv_q5k && try_project_q5k(q, rk, b.wkv, rk.kv_raw, M)) ||
                             (kv_q6k && try_project_q6k_v6_buf(q, b.wkv, rk.q5k_hf, rk.kv_raw, M));
        const bool qb_q5k = can_project_q5k(b.wq_b, M);
        const bool qb_q6k = can_project_q6k_v6(q, b.wq_b, rk.q5k_hf, rk.q, M);
#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)
        const bool wqb_rope_eligible = !wide_step_active_ && balanced_mode_ && q5k_prefill_v6_ && q5k_wqb_rope_v6_ &&
            qb_q5k && !verify_mode_on() && b.wq_b.K == kQLora && b.wq_b.N == kQDim &&
            b.wq_b.row_bytes == ggml_row_bytes(GGML_Q5_K, kQLora) && dsv41_qkv_v6::cfg_wqb_rope(M) != 0 &&
            dsv41_qkv_v6::valid_rope_args(pos0, M, b.ratio) && q.is_in_order() &&
            dsv41_qkv_v6::valid_wqb_rope_io(b.wq_b.ptr, rk.q5k_hf, rk.q, rk.cat, M);
        const bool wqb_rope_q6k_eligible = !wide_step_active_ && balanced_mode_ && q6k_prefill_v6_ && q6k_wqb_rope_v6_ &&
            qb_q6k && !verify_mode_on() && b.wq_b.K == kQLora && b.wq_b.N == kQDim &&
            dsv41_q6k_qkv_v6::cfg_wqb_rope(M) != 0 &&
            dsv41_q6k_qkv_v6::valid_rope_args(pos0, M, b.ratio) && q.is_in_order() &&
            dsv41_q6k_qkv_v6::valid_wqb_rope_io(b.wq_b.ptr, rk.q5k_hf, rk.q, rk.cat, M);
        // Match try_project_q5k_buf so every non-V6 projection still gets its input sums.
        const bool qb_v6_only = wqb_rope_eligible ||
            (q5k_prefill_v6_ && qb_q5k && q.is_in_order() &&
             dsv41_q5k_v6::q5k_v6_cfg(b.wq_b.N, b.wq_b.K, 1, M) != 0 &&
             dsv41_q5k_v6::valid_v6_io(b.wq_b.ptr, rk.q5k_hf, rk.q, nullptr, nullptr,
                                        M, b.wq_b.N, b.wq_b.K, 1, b.wq_b.K, b.wq_b.N));
#else
        constexpr bool wqb_rope_eligible = false;
        constexpr bool wqb_rope_q6k_eligible = false;
        constexpr bool qb_v6_only = false;
#endif
        // Wave-25J: Balanced/Speed wide 17..32 rows run wq_b + RoPE as one fast_q8p FP16-XMX launch on the FP16
        // qr (per-row positions; Card-4 ABBA, W25I: 176 -> 114 us at M = 32). Lossless never: use_bal_m16_chunks
        // requires balanced_mode_. Wave-32 / 35: 33..128 rows too, the width that this prefill kernel is made for.
        const bool wqb_fast_m32 = bal_m32_fast_q8p_ && balanced_mode_ && (use_bal_m16_chunks(M) || use_bal_m64(M)) && fast_q8p_prefill_ &&
            balanced_q8p_fp16_prefill_ && q8p_pf_fast_ && !verify_mode_on() && !verify_tree_active_ &&
            !pack_q5k && !pack_q6k && !qb_q5k && !qb_q6k && rk.tree_pos_dev && b.wq_b.type == GGML_Q8_0_P &&
            dsv41_q8p_pf::can_launch_q8p_fp16_wqb_rope(
                q, b.wq_b.ptr, p_cur_hf, rk.q, rk.cat, M, pos0, b.ratio, b.wq_b.N, b.wq_b.K);
        auto* qr_p = ((fast_q8p(M) && balanced_moe_dpas_ && !pack_q5k && !pack_q6k) || wqb_fast_m32) ? p_cur_hf : p;
        const bool wqb_q8p_pf_rope = !wide_step_active_ && !verify_tree_active_ && q8p_pf_fast_ && qr_p && b.wq_b.type == GGML_Q8_0_P &&
            dsv41_q8p_pf::can_launch_q8p_fp16_wqb_rope(
                q, b.wq_b.ptr, qr_p, rk.q, rk.cat, M, pos0, b.ratio, b.wq_b.N, b.wq_b.K);
        const bool wqb_q8p_half = !wqb_fast_m32 && !wqb_q8p_pf_rope && qr_p && can_project_half(b.wq_b, qr_p, rk.q, M);
        auto* qr_hf_out = (qb_q5k || qb_q6k) ? rk.q5k_hf
                          : ((q8p_pf_fast_ && (wqb_q8p_pf_rope || wqb_q8p_half || wqb_fast_m32)) ? qr_p : nullptr);
        auto* qr_sx_out = (qb_q5k && !qb_v6_only) ? rk.q5k_sx : nullptr;
        // Wave-22E: a DDTree verify passes the node positions (pos0 + depth[m]) to the fused RoPE kernels.
        const int32_t* tree_pos = (verify_tree_active_ || wide_step_active_) ? rk.tree_pos_dev : nullptr;
        auto mla_variant = static_cast<dsv41_attn::MlaDpasVariant>(balanced_mla_variant_);
        if (mla_h64_split_ && M >= 32 && mla_variant == dsv41_attn::MlaDpasVariant::H32_SPLIT_SLM)
            mla_variant = dsv41_attn::MlaDpasVariant::H64_SPLIT_SLM;
        const bool bal_mla_dpas = balanced_mode_ && balanced_mla_dpas_;
        const auto pick_mla_packed = [&] {
            return mla_fused_q5k_pack_ &&
                   dsv41_attn::dpas_detail::supports_fused_pack(
                       dsv41_attn::dpas_detail::resolve_variant(mla_variant, wide_step_active_ ? 1 : M)) &&
                   (plan_m16_wo(q, b.wo_a, b.wo_b, rk, M, true) != M16Wo::unavailable ||
                    can_wo_chunks(q, b.wo_a, b.wo_b, rk, M) ||
                    can_woa_q8p_wide_hf(q, b.wo_a, rk, M) ||
                    can_woa_q5k_pf(b.wo_a, M) || can_woa_q5k_dec_hf(b.wo_a, M) ||
                    can_woa_q6k_v6_pf(q, b.wo_a, rk, true, M) ||
                    can_woa_q6k_bal_dec_hf(q, b.wo_a, b.wo_b, rk, M) ||
                    can_woa_q8p_pf(b.wo_a, b.wo_b, rk, true, M) || can_pack_woa_q6k_int8(q, b, rk, M));
        };
        // Wave-29M: wq_b may write FP16 queries; q_is_hf once a kernel has.
        const bool may_q_hf = can_mla_q_hf(q, b, rk, M, !wide_step_active_ && mla_q_hf_effective() && pick_mla_packed());
        bool q_is_hf = false;
        const bool qa_i8_rope = qkv_norm_rope_fuse_ && kv_done &&
            try_qa_norm_i8_wqb(q, b, rk, wqb_fast_m32 || (wqb_q8p_pf_rope && !use_bal_m16_chunks(M)), pos0, M, tree_pos, may_q_hf);
        if (qa_i8_rope) q_is_hf = may_q_hf;
        const bool qkv_fused = qa_i8_rope || (qkv_norm_rope_fuse_ && kv_done &&
            dsv41_attn::detail::valid_qkv_norm_rope_io(
                rk.qa, b.q_a_norm, rk.qr, rk.kv_raw, b.kv_norm, rk.kv, M, pos0, b.ratio, rms_eps, qr_hf_out, qr_sx_out,
                tree_pos));
        if (qa_i8_rope) {
            // qr, the rotated kv and the rotated q are done.
        } else if (qkv_fused) {
            dsv41_attn::launch_dsv41_qa_kv_norm_rope(
                q, rk.qa, b.q_a_norm, rk.qr, rk.kv_raw, b.kv_norm, rk.kv, M, pos0, b.ratio, rms_eps, qr_hf_out, qr_sx_out,
                tree_pos);
        } else
#ifndef B70_XE_LPG
        if (balanced_mode_ && rms_pack_fuse_ && qb_q5k && M >= 16) {
            dsv41_prefill_fast::launch_rms_norm_pack_f16_sum(
                q, rk.qa, b.q_a_norm, rk.qr, rk.q5k_hf, rk.q5k_sx, M, kQLora, rms_eps);
        } else
#endif
        {
            dsv41_attn::rms_norm_f32(q, rk.qa, b.q_a_norm, rk.qr, M, kQLora, rms_eps);
            if (qb_q5k)
                dsv41_prefill_fast::launch_pack_f32_to_fp16_sum(q, rk.qr, rk.q5k_hf, rk.q5k_sx, M, kQLora);
            else if (qb_q6k)
                dsv41_fast::launch_dsv41_pack_f32_to_fp16(q, rk.qr, rk.q5k_hf, size_t(M) * kQLora);
        }
        const bool bal_wqb_q6k_xmx_rope = unsloth_bal_dec_v2_ && balanced_mode_ && balanced_dense_dpas_ &&
            dense_xmx_packed_ && unsloth_bal_decode_ && M >= 1 && M <= 8 && b.wq_b.type == GGML_Q6_K &&
            dsv41_unsloth_bal::try_launch_q6k_xmx_wqb_rope(
                q, b.wq_b.type, b.wq_b.ptr, rk.qr, rk.q, rk.cat, M, pos0, b.ratio, b.wq_b.N, b.wq_b.K, tree_pos);
        const bool bal_wqb_q8p_dec_rope = !bal_wqb_q6k_xmx_rope && q8p_wqb_rope_dec_ && balanced_mode_ &&
            balanced_dense_dpas_ && dense_xmx_packed_ && unsloth_bal_decode_ && M >= 1 && M <= 8 &&
            b.wq_b.type == GGML_Q8_0_P &&
            dsv41_unsloth_bal::try_launch_q8p_wqb_rope(
                q, b.wq_b.type, b.wq_b.ptr, rk.qr, rk.q, rk.cat, M, pos0, b.ratio, b.wq_b.N, b.wq_b.K, tree_pos);
        // The in-order queue finishes RoPE's [M,64] table before wo_a reuses rk.cat.
        // Wave-25H: Balanced wide 17..32 rows. Each chunk rebuilds the [n,64] RoPE table at rk.cat from its own
        // positions; the in-order queue finishes chunk 0's reads before chunk 1 rewrites the table.
        const auto wqb_rope_chunks = [&](bool q8) {
            const auto io = [&](int off) {
                return std::tuple{rk.qr + size_t(off) * b.wq_b.K, rk.q + size_t(off) * b.wq_b.N,
                                  tree_pos ? tree_pos + off : nullptr};
            };
            return run_bal_m16_chunks(M,
                [&](int off, int n) {
                    const auto [x, y, tp] = io(off);
                    if (n >= 9)
                        return q8 ? m16::can_launch_q8p_wqb_rope_m16(q, b.wq_b.type, b.wq_b.ptr, x, y, rk.cat, n,
                                                                     pos0 + off, b.ratio, b.wq_b.N, b.wq_b.K, tp)
                                  : m16::can_launch_q6k_xmx_wqb_rope_m16(q, b.wq_b.type, b.wq_b.ptr, x, y, rk.cat,
                                                                         n, pos0 + off, b.ratio, b.wq_b.N,
                                                                         b.wq_b.K, tp);
                    return q8 ? q8p_wqb_rope_dec_ &&
                                    dsv41_unsloth_bal::can_launch_q8p_wqb_rope(q, b.wq_b.type, b.wq_b.ptr, x, y,
                                                                               rk.cat, n, pos0 + off, b.ratio,
                                                                               b.wq_b.N, b.wq_b.K, tp)
                              : unsloth_bal_dec_v2_ &&
                                    dsv41_unsloth_bal::can_launch_q6k_xmx_wqb_rope(q, b.wq_b.type, b.wq_b.ptr, x, y,
                                                                                   rk.cat, n, pos0 + off, b.ratio,
                                                                                   b.wq_b.N, b.wq_b.K, tp);
                },
                [&](int off, int n) {
                    const auto [x, y, tp] = io(off);
                    if (n >= 9)
                        return q8 ? m16::try_launch_q8p_wqb_rope_m16(q, b.wq_b.type, b.wq_b.ptr, x, y, rk.cat, n,
                                                                     pos0 + off, b.ratio, b.wq_b.N, b.wq_b.K, tp)
                                  : m16::try_launch_q6k_xmx_wqb_rope_m16(q, b.wq_b.type, b.wq_b.ptr, x, y, rk.cat,
                                                                         n, pos0 + off, b.ratio, b.wq_b.N,
                                                                         b.wq_b.K, tp);
                    return q8 ? dsv41_unsloth_bal::try_launch_q8p_wqb_rope(q, b.wq_b.type, b.wq_b.ptr, x, y, rk.cat,
                                                                           n, pos0 + off, b.ratio, b.wq_b.N,
                                                                           b.wq_b.K, tp)
                              : dsv41_unsloth_bal::try_launch_q6k_xmx_wqb_rope(q, b.wq_b.type, b.wq_b.ptr, x, y,
                                                                               rk.cat, n, pos0 + off, b.ratio,
                                                                               b.wq_b.N, b.wq_b.K, tp);
                });
        };
        // Wave-25N: XMX-Q6_K wq_b + RoPE over all 17..32 rows in one launch (cs table at rk.cat from tree_pos), on the
        // FP16 qr the q_a norm leaves in rk.q5k_hf when qb_q6k, else the FP32 rk.qr. Bit-identical to the chunks.
        // Card-4 cold ABBA, M = 17/24/32: 148/153/168 -> 88/91/106 us (FP16 qr), 101/109/131 us (FP32 qr).
        const auto wqb_q6k_m32 = [&] {
            namespace m32 = dsv41_unsloth_bal_m32;
            const float* xf = qb_q6k ? nullptr : rk.qr;
            const sycl::half* xh = qb_q6k ? rk.q5k_hf : nullptr;
            if (!use_bal_m32(M) || !unsloth_bal_dec_v2_ ||
                !m32::can_launch_q6k_xmx_wqb_rope_m32(q, b.wq_b.type, b.wq_b.ptr, xf, xh, rk.q, rk.cat, M, pos0,
                                                      b.ratio, b.wq_b.N, b.wq_b.K, tree_pos))
                return false;
            if (!m32::try_launch_q6k_xmx_wqb_rope_m32(q, b.wq_b.type, b.wq_b.ptr, xf, xh, rk.q, rk.cat, M, pos0,
                                                      b.ratio, b.wq_b.N, b.wq_b.K, tree_pos))
                throw std::logic_error("DeepSeek41: validated M32 Q6_K wq_b RoPE declined");
            return true;
        };
        // Per-row cs table from tree_pos at rk.cat, then the M >= 33 prefill kernel over all M rows.
        const auto launch_wqb_fast_m32 = [&]() -> bool {
#if defined(B70_SHARED_HOST_ONLY) || defined(B70_XE_LPG)
            return false;
#else
            if (!qkv_fused) dsv41_fast::launch_dsv41_pack_f32_to_fp16(q, rk.qr, qr_p, size_t(M) * kQLora);
            const float* cs = rope_cs_table(q, b, rk, pos0, M, tree_pos);
            if (!cs) throw std::logic_error("DeepSeek41: validated fast M32 wq_b RoPE table declined");
            if (try_wqb_rope_int8(q, b, rk, qr_p, cs, M, may_q_hf)) {
                q_is_hf = may_q_hf;
                return true;
            }
            namespace qpf = dsv41_q8p_pf::detail;
            qpf::submit_wqb_rope(q, b.wq_b.ptr, qr_p, rk.q, cs, b.wq_b.N, b.wq_b.K, M, use_q8p_v2(M));
            return true;
#endif
        };
        const bool fast_m32_rope = !qa_i8_rope && wqb_fast_m32 && launch_wqb_fast_m32();
        const bool q6k_int8_rope = !qa_i8_rope && !fast_m32_rope &&
            try_wqb_rope_q6k_int8(q, b, rk, qb_q6k ? rk.q5k_hf : nullptr, pos0, M, tree_pos, may_q_hf);
        if (q6k_int8_rope) q_is_hf = may_q_hf;
        const bool m16_rope = !qa_i8_rope && !fast_m32_rope && !q6k_int8_rope && ((bal_m16 &&
            (m16::try_launch_q8p_wqb_rope_m16(
                 q, b.wq_b.type, b.wq_b.ptr, rk.qr, rk.q, rk.cat, M, pos0, b.ratio, b.wq_b.N, b.wq_b.K, tree_pos) ||
             m16::try_launch_q6k_xmx_wqb_rope_m16(
                 q, b.wq_b.type, b.wq_b.ptr, rk.qr, rk.q, rk.cat, M, pos0, b.ratio, b.wq_b.N, b.wq_b.K, tree_pos))) ||
            (use_bal_m16_chunks(M) &&
             ((b.wq_b.type == GGML_Q8_0_P && wqb_rope_chunks(true)) ||
              (b.wq_b.type == GGML_Q6_K && (wqb_q6k_m32() || wqb_rope_chunks(false))))));
        if (qa_i8_rope || fast_m32_rope || q6k_int8_rope || m16_rope || bal_wqb_q6k_xmx_rope || bal_wqb_q8p_dec_rope) {
            // Fused wq_b + RoPE already wrote rotated rk.q.
        } else if (wqb_rope_eligible) {
            // rk.cat is idle until project_attn_out and holds the [M, 64] RoPE table.
            if (!dsv41_qkv_v6::try_launch_dsv41_q5k_wqb_rope_prefill_v6(
                    q, b.wq_b.ptr, rk.q5k_hf, rk.q, rk.cat, pos0, M, b.ratio, b.wq_b.N, b.wq_b.K))
                throw std::logic_error("DSV41 Q5_K wq_b RoPE V6 rejected validated inputs");
        } else if (wqb_rope_q6k_eligible) {
            // rk.cat is idle until project_attn_out and holds the [M, 64] RoPE table.
            if (!dsv41_q6k_qkv_v6::try_launch_dsv41_q6k_wqb_rope_prefill_v6(
                    q, b.wq_b.ptr, rk.q5k_hf, rk.q, rk.cat, pos0, M, b.ratio, b.wq_b.N, b.wq_b.K))
                throw std::logic_error("DSV41 Q6_K wq_b RoPE V6 rejected validated inputs");
        } else if (wqb_q8p_pf_rope) {
            if (!qkv_fused || !qr_hf_out)
                dsv41_fast::launch_dsv41_pack_f32_to_fp16(q, rk.qr, qr_p, size_t(M) * kQLora);
            if (use_q8p_int8(M) && !dsv41_unsloth_bal::try_launch_rope_cs_table(q, rk.cat, pos0, M, b.ratio))
                throw std::logic_error("DeepSeek41: validated INT8 wq_b RoPE table declined");
            if (try_wqb_rope_int8(q, b, rk, qr_p, rk.cat, M, may_q_hf)) q_is_hf = may_q_hf;
            else if (!dsv41_q8p_pf::try_launch_q8p_fp16_wqb_rope(
                    q, b.wq_b.ptr, qr_p, rk.q, rk.cat, M, pos0, b.ratio, b.wq_b.N, b.wq_b.K,
                    use_q8p_v2(M)))
                throw std::logic_error("DeepSeek41: Q8_0_P wq_b+RoPE prefill rejected after validation");
        } else {
            if (qb_q5k) {
                if (!try_project_q5k(q, rk, b.wq_b, rk.q, M)) project(q, b.wq_b, rk.qr, rk.q, M);
            } else if (qb_q6k) {
                if (!try_project_q6k_v6_buf(q, b.wq_b, rk.q5k_hf, rk.q, M)) project(q, b.wq_b, rk.qr, rk.q, M);
            } else if (wqb_q8p_half) {
                if (!qkv_fused || !qr_hf_out)
                    dsv41_fast::launch_dsv41_pack_f32_to_fp16(q, rk.qr, qr_p, size_t(M) * kQLora);
                project_half(q, b.wq_b, qr_p, rk.q, M);
            } else if (can_raw_q6k_decode(M) && rk.q5k_hf && b.wq_b.type == GGML_Q6_K &&
                       b.wq_b.K == kQLora && b.wq_b.N == kQDim &&
                       b.wq_b.row_bytes == ggml_row_bytes(GGML_Q6_K, kQLora) &&
                       dsv41_q6k_decode::detail::q6k_decode_cfg(kQDim, kQLora, 1, M) != 0 &&
                       dsv41_q6k_decode::detail::valid_pack_io(q.is_in_order(), rk.qr, rk.q5k_hf,
                                                               size_t(M) * kQLora) &&
                       dsv41_q6k_decode::detail::valid_dense_io(
                           q.is_in_order(), b.wq_b.ptr, rk.q5k_hf, rk.q, M, kQDim, kQLora, 1,
                           dsv41_q6k_decode::detail::q6k_decode_cfg(kQDim, kQLora, 1, M), kQLora, kQDim)) {
                dsv41_q6k_decode::launch_dsv41_q6k_pack_f32_to_f16(q, rk.qr, rk.q5k_hf, size_t(M) * kQLora);
                if (!dsv41_q6k_decode::try_launch_dsv41_q6k_decode(q, b.wq_b.ptr, rk.q5k_hf, rk.q, M, kQDim, kQLora))
                    throw std::logic_error("DeepSeek41: raw Q6_K wq_b decode rejected after validation");
            } else project_bf16_scratch(q, rk, b.wq_b, rk.qr, rk.q, M);
            dsv41_attn::rope_last64_inplace_f32(q, rk.q, pos0, tree_pos, M, kHeads, kHeadDim, b.ratio, true, fast_rope_);
        }
        if (!qkv_fused) {
            if (!kv_done) project(q, b.wkv, rk.cur, rk.kv_raw, M);
            dsv41_attn::rms_norm_f32(q, rk.kv_raw, b.kv_norm, rk.kv, M, kHeadDim, rms_eps);
            dsv41_attn::rope_last64_inplace_f32(q, rk.kv, pos0, tree_pos, M, 1, kHeadDim, b.ratio, true, fast_rope_);
        }
        profile_end(q, bp_.qkv_proj_s);
        if (b.kv_source) {
            commit_source(b, M, pos0);
            profile_end(q, bp_.commit_src_s);
        }
        if (b.topk_source) {
            if (topk_stages_env_ != 7u) {   // initialize restricted list/bitmap and tile scratch before partial timing
                topk_stages_ = 7u;
                double untimed = 0.0;
                select_topk(b, M, pos0);
                profile_end(q, untimed);
            }
            topk_stages_ = topk_stages_env_;
            select_topk(b, M, pos0);
            profile_end(q, bp_.select_topk_s);
            if (topk_stages_ != 7u) {   // restore valid outputs after partial selection
                topk_stages_ = 7u;
                double untimed = 0.0;
                select_topk(b, M, pos0);
                profile_end(q, untimed);
            }
        }
        const dsv41_attn::CompRows comp = b.ratio ? comp_rows_for_slot(b, active_slot_) : dsv41_attn::CompRows{};
        const int32_t* topk = b.ratio ? topk_rows[size_t(b.topk_src)] : nullptr;
        const int ks = b.ratio ? k_sel[size_t(b.topk_src)] : 0;
        if (verify_rows_ > 1 && !verify_tree_active_)
            copy_window_rows(b, pos0, 1, M, true);   // slots rows 1..M-1 overwrite (row 0 is kept)
        bool mla_packed = false, woa_int8 = false;
        // Wave-22E: Balanced DDTree verify on the XMX MLA, 0-ULP against linear DPAS verify of each branch. Lossless (and
        // any variant without a tree instantiation) keeps the scalar attend_window_tree.
        const bool tree_dpas = verify_tree_active_ && bal_mla_dpas && ddtree_dpas_ &&
                               dsv41_attn::dpas_detail::tree_dpas_supported(
                                   dsv41_attn::dpas_detail::resolve_variant(mla_variant, M));
        [[maybe_unused]] const float* const q_f32 = q_is_hf ? nullptr : rk.q;
        [[maybe_unused]] const sycl::half* const q_hf = q_is_hf ? reinterpret_cast<const sycl::half*>(rk.q) : nullptr;
        const auto need_q_hf_mla = [&](bool done) {   // every other MLA would read the FP16 rows as FP32
            if (q_is_hf && !done) throw std::logic_error("DeepSeek41: FP16 queries without the MLA kernel that reads them");
        };
        need_q_hf_mla(wide_step_active_ ? wide_attn_batch_ && M <= kWide : bal_mla_dpas && !verify_tree_active_);
        if (wide_step_active_) {
            const bool hgroup = lossless_mla_hgroup_ && !dense_xmx_packed_ && row_invariant;
            bool batched = false;
            if (wide_attn_batch_ && M >= 1 && M <= kWide) {
                const dsv41_attn::WideAttnSlots slots = wide_attn_slots(b, M);
#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)
                woa_int8 = can_fuse_woa_int8(q, b, rk, M) &&
                           dsv41_mla_fast::try_attend_wide_woa_int8(q, slots, q_f32, rk.kv, b.attn_sinks, topk, M, b.ratio,
                                                                    rk.win_scratch, rk.attn, mla_direct_, mla_wide_h64_,
                                                                    mla_fuse_ring_, mla_single_p_, mla_single_q_, q_hf);
#endif
                need_q_hf_mla(woa_int8);
                if (woa_int8) {
                    batched = true;
                } else if (bal_mla_dpas) {
                    const bool pack = pick_mla_packed();
#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)
                    batched = pack && use_mla_fast() && verify_rows_ == 0 && !verify_mode_on() &&
                              dsv41_mla_fast::try_attend_wide(
                                  q, slots, rk.q, rk.kv, b.attn_sinks, topk, M, b.ratio, rk.win_scratch,
                                  reinterpret_cast<sycl::half*>(rk.attn), rk.attn + size_t(M) * (kQDim / 2),
                                  dsv41_mla_fast::kWideWholeMinM, false, mla_direct_);
#endif
                    if (!batched) batched = dsv41_attn::attend_and_update_window_dpas_wide(
                        q, slots, rk.q, rk.kv, b.attn_sinks, topk, M, b.ratio, rk.win_scratch,
                        pack ? nullptr : rk.attn, mla_variant, pack ? reinterpret_cast<sycl::half*>(rk.attn) : nullptr,
                        pack ? rk.attn + size_t(M) * (kQDim / 2) : nullptr, &rk.mla_splitk_ws, mla_splitk_);
                    mla_packed = batched && pack;
                } else {
                    batched = dsv41_attn::attend_and_update_window_tiled_wide(
                        q, slots, rk.q, rk.kv, b.attn_sinks, topk, M, b.ratio, rk.win_scratch, rk.attn,
                        hgroup, fast_rope_, lossless_fuse_derope_);
                }
            }
            if (!batched) for (int m = 0; m < M; ++m) {
                const int s = wide_row_slots_[m], p = wide_row_pos_[m];
                auto& win = slot_windows_[s][b.il];
                const dsv41_attn::CompRows rows = b.ratio ? comp_rows_for_slot(b, s) : dsv41_attn::CompRows{};
                const auto* selected = topk ? topk + size_t(m) * kTopKRows : nullptr;
                const int count = b.ratio ? wide_k_sel_[b.topk_src][m] : 0;
                auto* query = rk.q + size_t(m) * kQDim;
                auto* kv = rk.kv + size_t(m) * kHeadDim;
                auto* out = rk.attn + size_t(m) * kQDim;
                if (bal_mla_dpas)
                    dsv41_attn::attend_and_update_window_dpas(
                        q, win, query, kv, b.attn_sinks, rows, selected, count, p, 1, b.ratio,
                        rk.win_scratch, out, mla_variant, nullptr, nullptr, &rk.mla_splitk_ws, mla_splitk_);
                else if (kv_fp4_)   // the tiled kernel is the Lossless one and reads FP16 rows only
                    dsv41_attn::attend_and_update_window(
                        q, win, query, kv, b.attn_sinks, rows, selected, count, p, 1, b.ratio, rk.win_scratch, out, fast_rope_);
                else
                    dsv41_attn::attend_and_update_window_tiled(
                        q, win, query, kv, b.attn_sinks, rows.f16, selected, count, p, 1, b.ratio,
                        rk.win_scratch, out, hgroup,
                        fast_rope_, lossless_fuse_derope_);
            }
        } else if (tree_dpas) {
            const dsv41_attn::CompRows tree_comp = b.ratio ? tree_comp_for(b) : dsv41_attn::CompRows{};
            mla_packed = pick_mla_packed();
            auto* packed_hf = mla_packed ? reinterpret_cast<sycl::half*>(rk.attn) : nullptr;
            float* packed_sx = mla_packed ? (rk.attn + size_t(M) * (kQDim / 2)) : nullptr;
            // Split-K S = min(8, 64 / M, tiles / 4) is the linear verify's for every M <= 8.
            dsv41_attn::attend_window_tree_dpas(
                q, slot_windows_[active_slot_][b.il], rk.q, rk.kv, b.attn_sinks, comp, topk, ks, pos0, verify_tree_mask_, b.ratio,
                rk.win_scratch, tree_win_f16[size_t(b.il)], mla_packed ? nullptr : rk.attn, mla_variant, packed_hf,
                packed_sx, &rk.mla_splitk_ws, mla_splitk_, tree_comp);
        } else if (verify_tree_active_) {
            const dsv41_attn::CompRows tree_comp = b.ratio ? tree_comp_for(b) : dsv41_attn::CompRows{};
            const int fuse_max =
                balanced_mode_ ? dsv41_attn::kTreeFuseDeropeMaxM : (lossless_fuse_derope_ ? kVerifyMax : 0);
            dsv41_attn::attend_window_tree(
                q, slot_windows_[active_slot_][b.il], rk.q, rk.kv, b.attn_sinks, comp, topk, ks, pos0, verify_tree_mask_,
                b.ratio, tree_win_f16[size_t(b.il)], rk.attn, fuse_max, tree_comp);
        } else if (bal_mla_dpas) {
            const auto variant = mla_variant;
            const bool use_splitk = mla_splitk_ && (M <= 6);
            mla_packed = pick_mla_packed();
            auto* packed_hf = mla_packed ? reinterpret_cast<sycl::half*>(rk.attn) : nullptr;
            float* packed_sx = mla_packed ? (rk.attn + size_t(M) * (kQDim / 2)) : nullptr;
            bool fast_done = false;
#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)
            // Only a Q5_K wo_a reads the block sums.
            const bool skip_sx = (b.wo_a.type == GGML_Q8_0_P || b.wo_a.type == GGML_Q6_K) &&
                                 can_mla_ragged_strict(q, b, rk, M, mla_packed);
            fast_done = mla_packed && use_mla_fast() && verify_rows_ == 0 && !verify_mode_on() &&
                        dsv41_mla_fast::try_attend_and_update_window(
                            q, slot_windows_[active_slot_][b.il], q_f32, rk.kv, b.attn_sinks, comp, topk, ks, pos0, M,
                            b.ratio, rk.win_scratch, packed_hf, skip_sx ? nullptr : packed_sx, 0, mla_ragged_h64_, mla_single_p_,
                            mla_single_q_, q_hf);
#endif
            need_q_hf_mla(fast_done);
            const bool qtile_done = !fast_done && mla_packed && mla_qtile_ && !mla_h64_split_ &&
                                    (M == 256 || M == 512) && verify_rows_ == 0 &&
                                    dsv41_attn::attend_and_update_window_qtile(
                                        q, slot_windows_[active_slot_][b.il], rk.q, rk.kv, b.attn_sinks, comp, topk, ks, pos0, M,
                                        b.ratio, rk.win_scratch, packed_hf, packed_sx,
                                        dsv41_attn::qtile_detail::QTileArm::QM8_BLOCK, b70::kernel_plan::dsv41_plan());
            if (!fast_done && !qtile_done) {
                dsv41_attn::attend_and_update_window_dpas(
                    q, slot_windows_[active_slot_][b.il], rk.q, rk.kv, b.attn_sinks, comp, topk, ks, pos0, M, b.ratio,
                    rk.win_scratch, mla_packed ? nullptr : rk.attn, variant, packed_hf, packed_sx,
                    &rk.mla_splitk_ws, use_splitk);
            }
        } else if (kv_fp4_) {   // as above
            dsv41_attn::attend_and_update_window(
                q, slot_windows_[active_slot_][b.il], rk.q, rk.kv, b.attn_sinks, comp, topk, ks, pos0, M, b.ratio,
                rk.win_scratch, rk.attn, fast_rope_);
        } else {
            const bool hgroup = lossless_mla_hgroup_ && !dense_xmx_packed_ && row_invariant && verify_rows_ == 0;
            auto& win = slot_windows_[active_slot_][b.il];
            if (!(hgroup && try_ll_mla_v4(q, win, b, rk, comp.f16, topk, ks, pos0, M)))
                dsv41_attn::attend_and_update_window_tiled(
                    q, win, rk.q, rk.kv, b.attn_sinks, comp.f16, topk, ks, pos0, M, b.ratio,
                    rk.win_scratch, rk.attn, hgroup, fast_rope_, lossless_fuse_derope_,
                    b70::kernel_plan::dsv41_plan());
        }
        profile_end(q, bp_.mla_attn_s);
        if (woa_int8) project_woa_int8(q, b, rk, M);
        else project_attn_out(q, b.wo_a, b.wo_b, rk, M, mla_packed);
    }

    // Wave-44A: the Lossless MLA in ESIMD. False with nothing submitted: the caller runs Dsv41LosslessMlaH16V3Kernel.
    bool try_ll_mla_v4([[maybe_unused]] sycl::queue& q, [[maybe_unused]] dsv41_attn::RawWindowCache& win,
                       [[maybe_unused]] const Block& b, [[maybe_unused]] Rank& rk, [[maybe_unused]] const sycl::half* comp,
                       [[maybe_unused]] const int32_t* topk, [[maybe_unused]] int ks, [[maybe_unused]] int pos0,
                       [[maybe_unused]] int M) {
#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)
        if (ll_mla_v4_) {
            return dsv41_attn::try_attend_and_update_window_tiled_v4(
                q, win, rk.q, rk.kv, b.attn_sinks, comp, topk, ks, pos0, M, b.ratio, rk.win_scratch, rk.attn);
        }
#endif
        return false;
    }

    // Verify rows [m0, m1) (1 <= m0) <-> win_save rows m - 1 of block b: ring slots (pos0 + m) % 128, at most two runs.
    void copy_window_rows(const Block& b, int pos0, int m0, int m1, bool save) {
        using namespace dsv41_graph_detail;
        if (m0 < 1 || m1 > kLinearVerifyMax || !win_save[size_t(b.il)])
            throw std::logic_error("DeepSeek41: invalid verify window rollback range");
        auto& q = devs[size_t(b.owner)].q;
        sycl::half* ring = windows[size_t(b.il)].ring_f16;
        sycl::half* keep = win_save[size_t(b.il)];
        for (int m = m0; m < m1;) {
            const int slot = (pos0 + m) % kSwa, run = std::min(m1 - m, kSwa - slot);
            sycl::half* r = ring + size_t(slot) * kHeadDim;
            sycl::half* k = keep + size_t(m - 1) * kHeadDim;
            const size_t bytes = size_t(run) * kHeadDim * sizeof(sycl::half);
            if (save) q.memcpy(k, r, bytes);
            else q.memcpy(r, k, bytes);
            m += run;
        }
    }

    // Dense prefill dispatch is independent of the fused per-hit arithmetic.
    bool independent_hits(int M) const {
        return verify_rows_ > 0 || M == 1 || (balanced_mode_ ? balanced_fused_hits : row_invariant);
    }

    // Each hit is scaled exactly once, in FP32 (or clamped FP16 wire on direct P2P DPAS), before the owner combines slots.
    void run_local_experts(const Block& b, int M, int rank, const dsv41_ep::EpRankHit* hits, int n_hits,
                           const float* x, float* out, const sycl::half* prepacked_x_hf = nullptr,
                           sycl::half* out_hf = nullptr, const dsv41_ep::Ep6TokenRows* tok = nullptr,
                           const dsv41_ep::EpMxRows& mx = {}) {
        if (offload_[size_t(rank)].active) {
            if (prepacked_x_hf || out_hf || tok || mx.data) throw std::logic_error("DeepSeek41: FP16 EP wire on an offloading rank");
            run_offloaded_experts(b, M, rank, hits, n_hits, x, out);
            return;
        }
        run_local_experts_bank(b, M, rank, experts[size_t(b.il)][size_t(rank)], hits, n_hits, x, out,
                               prepacked_x_hf, out_hf, tok, mx);
    }

    // Wave-22U: any bank of 1..384 local experts (the rank's experts, its Tier-0 subset or a staged batch).
    // hits[j].local_expert indexes `e`; every launcher gets e.gate.n_experts (the 64-expert multirow kernels decline
    // other widths and the per-hit kernels run instead).
    void run_local_experts_bank(const Block& b, int M, int rank, const ExpertBank& e,
                                const dsv41_ep::EpRankHit* hits, int n_hits, const float* x, float* out,
                                const sycl::half* prepacked_x_hf = nullptr, sycl::half* out_hf = nullptr,
                                const dsv41_ep::Ep6TokenRows* tok = nullptr, const dsv41_ep::EpMxRows& mx = {}) {
        run_local_experts_bank_mode(b, M, rank, e, hits, n_hits, x, out, moe_xmx_packed_, prepacked_x_hf, out_hf, tok, mx);
    }

    // Wave-22V: bank_xmx_packed is the layout of this bank (the resident banks follow moe_xmx_packed_; a staged
    // offload batch may stay in the GGUF layout, see run_offloaded_experts).
    // Wave-46A: with mx the rows go there as MXFP8 and out_hf is scratch for the FP16 rows of a down that cannot write them.
    void run_local_experts_bank_mode(const Block& b, int M, int rank, const ExpertBank& e,
                                     const dsv41_ep::EpRankHit* hits, int n_hits, const float* x, float* out,
                                     bool bank_xmx_packed, const sycl::half* prepacked_x_hf = nullptr,
                                     sycl::half* out_hf = nullptr, const dsv41_ep::Ep6TokenRows* tok = nullptr,
                                     const dsv41_ep::EpMxRows& mx = {}) {
        using namespace dsv41_graph_detail;
        auto& q = devs[size_t(rank)].q;
        Rank& rk = ranks[size_t(rank)];
        const int n_local = e.gate.n_experts;
        if (n_hits < 1 || n_hits > M * kTopK || M > max_chunk)
            throw std::runtime_error("DeepSeek41: invalid routed hit count");
        if (n_local < 1 || n_local > kExperts || e.up.n_experts != n_local || e.down.n_experts != n_local ||
            !e.gate.ptr || !e.up.ptr || !e.down.ptr)
            throw std::logic_error("DeepSeek41: empty or inconsistent routed expert bank at block " +
                                   std::to_string(b.il));
        if (!out && !out_hf)
            throw std::logic_error("DeepSeek41: null routed expert output");
        if (mx.data && !out_hf)
            throw std::logic_error("DeepSeek41: MXFP8 routed MoE output without its FP16 scratch");
        // Wave-22W Stage 3: an MXFP4 down (grouped xe2_dsv41_mxfp4_moe kernels) scales each hit itself; MXFP4 gate/up
        // implies MXFP4 down (scan_mxfp4_experts). Balanced (XMX layout) runs its DPAS kernels, Lossless the scalar
        // GGML order. Both are row-invariant, so such a bank always takes the independent-hit route (never the
        // grouped launch_gemm batches below, which have no MXFP4 kernel).
        const bool mxfp4_down = e.down.type == GGML_MXFP4;
        const bool mxfp4_gate_up = e.gate.type == GGML_MXFP4;
        if ((mxfp4_gate_up || e.up.type == GGML_MXFP4) && !(mxfp4_gate_up && e.up.type == GGML_MXFP4 && mxfp4_down))
            throw std::logic_error("DeepSeek41: block " + std::to_string(b.il) +
                                   " routed bank mixes MXFP4 gate/up with another format");
        if (mxfp4_down && out_hf) throw std::logic_error("DeepSeek41: FP16 routed MoE output on an MXFP4 down");
        const bool independent = independent_hits(M) || mxfp4_down;
        auto can_fuse_type = [&](uint32_t t) {
            return dsv41_hits_iquant_supported(t) && (fuse_k23_hits || !dsv41_hits_k23_type(t));
        };
        const bool fuse = independent && fused_routed_hits &&
                          e.gate.type == e.up.type && can_fuse_type(e.gate.type);
        const bool fuse_down = fuse && can_fuse_type(e.down.type);
        // Balanced XMX MoE: a bank with I-quant gate / up was repacked by sync_moe_xmx_layout and only the DPAS
        // kernels may read it. Its down is DPAS too (scaled by the kernel), or block 0's Q2_K: the fused per-hit down
        // (scales each hit) when K2/K3 fusion is on, else one GEMM per hit plus one scale pass.
        const bool dpas_bank = bank_xmx_packed && dsv41_moe_dpas::is_dsv41_dpas_type(e.gate.type);
        if ((prepacked_x_hf || tok) && !dpas_bank)
            throw std::logic_error("DeepSeek41: prepacked fp16 activation passed to non-DPAS expert bank");
        if (bank_xmx_packed && (dpas_bank ? e.up.type != e.gate.type
                                          : (dsv41_moe_dpas::is_dsv41_dpas_type(e.up.type) ||
                                             dsv41_moe_dpas::is_dsv41_dpas_type(e.down.type))))
            throw std::logic_error("DeepSeek41: block " + std::to_string(b.il) +
                                   " routed bank cannot run on the XMX layout");
        const bool dpas_down = dpas_bank && dsv41_moe_dpas::is_dsv41_dpas_type(e.down.type);
        if (out_hf && !dpas_down)
            throw std::logic_error("DeepSeek41: FP16 routed MoE output requires DPAS gate/up/down");
        const bool dpas_fused_fallback = dpas_bank && !dpas_down && !mxfp4_down && independent && fused_routed_hits &&
                                         can_fuse_type(e.down.type);
        const bool needs_scale = !mxfp4_down && (dpas_bank ? (!dpas_down && !dpas_fused_fallback) : !fuse_down);
        ScaleWeights32 small{};
        std::array<float, kMaxChunk * kTopK> host_weights;
        float* weights = n_hits <= 32 ? small.w : host_weights.data();
        for (int j = 0; j < n_hits; ++j) {
            const auto& h = hits[j];
            if (h.local_expert < 0 || h.local_expert >= n_local || h.token_idx < 0 || h.token_idx >= M ||
                !std::isfinite(h.weight))
                throw std::runtime_error("DeepSeek41: invalid routed hit at block " + std::to_string(b.il));
            if (needs_scale) weights[j] = h.weight;
        }
        const float* weights_dev = nullptr;
        if (n_hits > 32 && needs_scale) {
            // Drain any pending async pageable upload (e.g. d_meta) before uploading pageable weights.
            q.wait_and_throw();
            q.memcpy(rk.ex_weights_dev, host_weights.data(), size_t(n_hits) * sizeof(float));
            q.wait_and_throw();
            weights_dev = rk.ex_weights_dev;
        }

        const auto expert = [&](size_t le, int count, const float* xt, float* o) {
            float* g = count == 1 ? rk.ex_g : rk.ex_g_batch;
            float* u = count == 1 ? rk.ex_u : rk.ex_u_batch;
            float* a = count == 1 ? rk.ex_a : rk.ex_a_batch;
            launch_gemm(q, e.gate.type, e.gate.ptr + le * e.gate.expert_bytes, xt, g, kFf, kEmbd, count,
                        nullptr, false, false, false, false,
                        kernel_plan::gemv_runtime_plan(), drafter_mode_on());
            launch_gemm(q, e.up.type, e.up.ptr + le * e.up.expert_bytes, xt, u, kFf, kEmbd, count,
                        nullptr, false, false, false, false,
                        kernel_plan::gemv_runtime_plan(), drafter_mode_on());
            dsv41::launch_dsv41_swiglu_clamp(q, g, u, a, size_t(count) * kFf, b.clamp_exp);
            launch_gemm(q, e.down.type, e.down.ptr + le * e.down.expert_bytes, a, o, kEmbd, kFf, count,
                        nullptr, false, false, false, false,
                        kernel_plan::gemv_runtime_plan(), drafter_mode_on());
        };
        const auto direct = [&](int j) {
            expert(hits[j].local_expert, 1, x + size_t(hits[j].token_idx) * kEmbd, out + size_t(j) * kEmbd);
        };
        // When B70_DSV41_HITS_HIST=1 (diagnostic only; off in benchmarks), drain q around each
        // rank's local expert launches so max_r rank_us[r] reflects contention-free GPU duration.
        double t_ex0 = 0.0;
        if (hits_hist) {
            q.wait_and_throw();
            t_ex0 = now_s();
        }
        auto record_rank_time = [&] {
            if (hits_hist) {
                q.wait_and_throw();
                cur_rank_us_[size_t(rank)] = (now_s() - t_ex0) * 1e6;
                ++hist_for(M).active_rank_calls;
            }
        };
        if (mxfp4_gate_up) {
            if (hits_hist) {
                HitsPhaseHist& hp = hist_for(M);
                ++hp.slices;
                ++hp.launches_gate_up;
                ++hp.launches_down_fused;
                hp.total_hits += uint64_t(n_hits);
                cur_rank_hits_[size_t(rank)] += uint64_t(n_hits);
            }
            run_mxfp4_experts(b, M, rank, e, hits, n_hits, x, out, true, bank_xmx_packed);
            record_rank_time();
            return;
        }
        if (dpas_bank) {
            if (hits_hist) {
                HitsPhaseHist& hp = hist_for(M);
                if (dpas_down) ++hp.slices;
                ++hp.launches_gate_up;
                hp.total_hits += uint64_t(n_hits);
                cur_rank_hits_[size_t(rank)] += uint64_t(n_hits);
                if (dpas_down) ++hp.launches_down_fused;
            }
            std::optional<dsv41_moe_dpas::Dsv41MoEDpasPreparedPlan> prepared;
            if (auto& slot = dpas_prepared_plans_[size_t(rank)]; slot.has_value()) {
                prepared = *slot;
                slot.reset();
            }
            const bool use_slm_a = moe_use_slm_a(e.gate.type, e.down.type, M);
            const bool m16_ok = dsv41_moe_dpas::supports_m16(
                e.gate.type, e.down.type, use_slm_a, ranks[size_t(rank)].dpas_ws.m16_all);
            const bool iq1_rc4_ok = use_slm_a && iq1_packed_lut_ && dsv41_moe_dpas::is_iq1(e.gate.type) &&
                                    dsv41_moe_dpas::is_iq1(e.down.type);
            const bool use_rc4 = (moe_s32_fast_iq2xs(e.gate.type, e.down.type, M) && moe_m16_rc4_) ||
                ((iq1_rc4_ok || (ranks[size_t(rank)].dpas_ws.m16_all && m16_ok)) ? moe_m16_rc4_ : moe_dpas_rc4_);
#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)
            // Wave-28C. A DPAS down leaves ex_a_batch idle, so it holds the 8-bit rows.
            const bool int8_done = dpas_down && use_moe_int8(M) && [&] {
                if (!prepared.has_value())
                    prepared = dsv41_moe_dpas::prepare_dsv41_routed_moe_dpas_meta(
                        q, hits, n_hits, M, n_local, rk.dpas_ws, rk.dpas_host_stage, false, m16_ok, &rk.dpas_pinned_stage);
                const auto launch = [&](const dsv41_moe_int8::Options& o) {
                    return dsv41_moe_int8::try_launch(
                        q, e.gate.type, e.gate.ptr, e.up.ptr, e.down.type, e.down.ptr, x, prepacked_x_hf, out, out_hf,
                        *prepared, n_local, kFf, kEmbd, b.clamp_exp, rk.dpas_ws, use_slm_a, use_rc4, rk.ex_a_batch,
                        rk.ex_a_batch_floats * sizeof(float), moe_iq2s_int8_xmx_, o);
                };
                auto opt = moe_int8_options();
                opt.mx = mx;
                if (tok && !tok->has_half && dsv41_moe_int8::tok_wins(e.gate.type, e.down.type, *prepared, moe_iq2s_int8_xmx_, opt)) {
                    opt.tok_rows = tok->rows();
                    if (launch(opt)) return true;
                    opt.tok_rows = nullptr;   // declined with nothing queued but the copy
                }
                if (tok) prepacked_x_hf = std::exchange(tok, nullptr)->half();
                return launch(opt);
            }();
            if (tok && !int8_done) prepacked_x_hf = tok->half();   // the FP16 kernels below
#else
            constexpr bool int8_done = false;
#endif
            const bool down_done = int8_done ? true : prepared.has_value()
                ? dsv41_moe_dpas::launch_dsv41_routed_moe_dpas_prepared(
                      q, e.gate.type, e.gate.ptr, e.up.ptr, e.down.type, e.down.ptr, x, out, rk.ex_a_batch,
                      *prepared, n_local, kFf, kEmbd, b.clamp_exp, rk.dpas_ws,
                      prepacked_x_hf, use_slm_a, use_rc4, out_hf)
                : dsv41_moe_dpas::launch_dsv41_routed_moe_dpas(
                      q, e.gate.type, e.gate.ptr, e.up.ptr, e.down.type, e.down.ptr, x, out, rk.ex_a_batch,
                      hits, n_hits, M, n_local, kFf, kEmbd, b.clamp_exp, rk.dpas_ws, rk.dpas_host_stage,
                      prepacked_x_hf, use_slm_a, use_rc4, out_hf);
            if (down_done != dpas_down)
                throw std::logic_error("DeepSeek41: XMX routed MoE down contract mismatch at block " +
                                       std::to_string(b.il));
#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)
            if (mx.data && !int8_done) dsv41_moe_dpas::launch_dsv41_mx_convert(q, out_hf, mx, n_hits, kEmbd);
#else
            if (mx.data) throw std::logic_error("DeepSeek41: MXFP8 routed MoE output is not built");
#endif
            if (!down_done && mxfp4_down) {
                // ex_a_batch holds all n_hits clamped SwiGLU rows in hit order: one grouped XMX MXFP4 down.
                if (hits_hist) ++hist_for(M).launches_down_fused;
                run_mxfp4_experts(b, M, rank, e, hits, n_hits, x, out, false, true);
            } else if (!down_done) {
                // ex_a_batch holds all n_hits clamped SwiGLU rows ([M * 6, 2304] when the lever is on).
                for (int base = 0; base < n_hits; base += kDsv41HitPackMax) {
                    const int slice = std::min(n_hits - base, kDsv41HitPackMax);
                    if (hits_hist) ++hist_for(M).slices;
                    const float* act = rk.ex_a_batch + size_t(base) * kFf;
                    if (dpas_fused_fallback) {
                        Dsv41HitPack36 pack{};
                        for (int j = 0; j < slice; ++j) {
                            const auto& h = hits[base + j];
                            pack.token_idx[j] = uint16_t(h.token_idx);
                            pack.local_expert[j] = uint16_t(h.local_expert);
                            pack.weight[j] = h.weight;
                        }
                        if (hits_hist) ++hist_for(M).launches_down_fused;
                        // Scales each hit by pack.weight: no scale pass below.
                        launch_dsv41_routed_hits_down_scale(q, e.down.type, e.down.ptr, e.down.expert_bytes, act,
                            out + size_t(base) * kEmbd, pack, slice, n_local, kEmbd, kFf, group_routed_hits,
                            uniform_cnt_hits);
                    } else {
                        for (int j = 0; j < slice; ++j) {
                            if (hits_hist) ++hist_for(M).launches_down_q2k;
                            const auto* w = e.down.ptr + size_t(hits[base + j].local_expert) * e.down.expert_bytes;
                            launch_gemm(q, e.down.type, w, act + size_t(j) * kFf, out + size_t(base + j) * kEmbd,
                                        kEmbd, kFf, 1, nullptr, false, false, false, false,
                                        kernel_plan::gemv_runtime_plan(), drafter_mode_on());
                        }
                    }
                }
                if (needs_scale) {
                    if (hits_hist) ++hist_for(M).launches_scale;
                    launch_dsv41_scale_rows_f32(q, out, n_hits, small, weights_dev);
                }
            }
            record_rank_time();
            return;
        }
        // Verification always uses M=1 arithmetic, even with grouped prefill enabled.
        if (independent) {
            if (fuse) {
                auto record_slice_hist = [&](const Dsv41HitPack36& pack, int slice) {
                    if (!hits_hist) return;
                    HitsPhaseHist& hp = hist_for(M);
                    const auto gp = make_grouped_hit_pack(pack, slice, group_routed_hits);
                    ++hp.slices;
                    hp.total_hits += uint64_t(slice);
                    hp.total_groups += uint64_t(gp.n_groups);
                    const uint64_t sched = uint64_t(gp.n_groups) * uint64_t(gp.max_group_len);
                    const uint64_t pad = sched - uint64_t(slice);
                    hp.sched_slots_w17l += sched;
                    hp.padded_slots_w17l += pad;
                    if (gp.max_group_len >= 1 && gp.max_group_len <= 4)
                        ++hp.slice_maxlen_hist[size_t(gp.max_group_len)];
                    int min_len = gp.max_group_len;
                    for (int g = 0; g < gp.n_groups; ++g) {
                        const int gl = gp.group_len[g];
                        if (gl >= 1 && gl <= 4) ++hp.group_len_hist[size_t(gl)];
                        if (gl < min_len) min_len = gl;
                    }
                    if (min_len < gp.max_group_len) ++hp.mixed_slices;
                    if (pad > 0) ++hp.padded_slices;
                    cur_rank_hits_[size_t(rank)] += uint64_t(slice);
                    cur_rank_sched_[size_t(rank)] += sched;
                    cur_rank_padded_[size_t(rank)] += pad;
                    ++hp.launches_gate_up;
                };
                namespace mr = dsv41_lossless_hits_mr;
                const auto use_mr = [&](uint32_t wtype, mr::Pass pass) {
                    return lossless_hits_mr_ && mr::supported_format(wtype) &&
                           mr::eligible(wtype, pass, lossless_hits_mr_speedup(wtype, pass));
                };
                const bool mr_gate_up = use_mr(e.gate.type, mr::Pass::gate_up);
                const bool mr_down = fuse_down && use_mr(e.down.type, mr::Pass::down);
                // act: slice-relative rows (default), or rows at the original hit index for an MXFP4 down.
                const auto launch_gate_up = [&](const Dsv41HitPack36& pack, int slice, float* act = nullptr) {
                    if (!act) act = rk.ex_a_batch;
                    record_slice_hist(pack, slice);
                    if (lossless_hits_dec_opt_ && dsv41_lossless_hits_dec::try_launch_gate_up_clamp(
                            q, e.gate.type, e.gate.ptr, e.gate.expert_bytes, e.up.ptr, e.up.expert_bytes,
                            x, act, pack, slice, M, n_local, kFf, kEmbd, b.clamp_exp,
                            group_routed_hits, uniform_cnt_hits)) return;
                    if (mr_gate_up && mr::try_launch_dsv41_routed_hits_gate_up_clamp(
                            q, e.gate.type, e.gate.ptr, e.gate.expert_bytes, e.up.ptr, e.up.expert_bytes,
                            x, act, pack, slice, M, n_local, kFf, kEmbd, b.clamp_exp,
                            group_routed_hits, uniform_cnt_hits)) return;
                    launch_dsv41_routed_hits_gate_up_clamp(q, e.gate.type, e.gate.ptr, e.gate.expert_bytes,
                        e.up.ptr, e.up.expert_bytes, x, act, pack, slice, M, n_local, kFf, kEmbd,
                        b.clamp_exp, group_routed_hits, uniform_cnt_hits);
                };
                const auto launch_down = [&](const Dsv41HitPack36& pack, int slice, float* dst,
                                             const uint16_t* out_slots = nullptr, int out_rows = 0) {
                    if (hits_hist) ++hist_for(M).launches_down_fused;
                    if (fuse_down && lossless_hits_dec_opt_ && dsv41_lossless_hits_dec::try_launch_down_scale(
                            q, e.down.type, e.down.ptr, e.down.expert_bytes, rk.ex_a_batch, dst, pack, slice,
                            n_local, kEmbd, kFf, group_routed_hits, uniform_cnt_hits, out_slots, out_rows))
                        return;
                    if (mr_down && mr::try_launch_dsv41_routed_hits_down_scale(
                            q, e.down.type, e.down.ptr, e.down.expert_bytes, rk.ex_a_batch, dst, pack, slice,
                            n_local, kEmbd, kFf, group_routed_hits, uniform_cnt_hits, out_slots, out_rows)) return;
                    launch_dsv41_routed_hits_down_scale(q, e.down.type, e.down.ptr, e.down.expert_bytes,
                        rk.ex_a_batch, dst, pack, slice, n_local, kEmbd, kFf,
                        group_routed_hits, uniform_cnt_hits, out_slots, out_rows);
                };
                const bool grouped_pf =
                    M <= kDefaultChunk && lossless_hits_mr_ && lossless_hits_mr_pf_ && group_routed_hits && fuse_down &&
                    row_invariant && (verify_rows_ == 0) && n_hits > kDsv41HitPackMax &&
                    n_hits <= mr::kMaxPrefillHits && rk.ex_a_batch &&
                    rk.ex_a_batch_floats >= size_t(n_hits) * kFf && e.gate.type == e.up.type;
                // Wave-33A: both passes of the block or neither. The down arguments are checked before gate/up launches.
                namespace llm = dsv41_ll_moe_pf_fast;
                const bool ll_moe_fast =
                    grouped_pf && !balanced_mode_ && llm::enabled() && llm::supported_block(e.gate.type, e.up.type, e.down.type) &&
                    llm::down_ok(q.is_in_order(), e.down.type, e.down.ptr, e.down.expert_bytes, rk.ex_a_batch, out, hits,
                                 n_hits, n_local, kEmbd, kFf) &&
                    llm::try_launch_gate_up(q, e.gate.type, e.gate.ptr, e.gate.expert_bytes, e.up.ptr, e.up.expert_bytes,
                                            x, rk.ex_a_batch, hits, n_hits, M, n_local, kFf, kEmbd, b.clamp_exp);
                if (ll_moe_fast || (grouped_pf &&
                    // Wave-21Z: both passes eligible. Wave-22A hybrid: or the measured block pair clears 1.03x.
                    mr::prefill_pair_eligible(e.gate.type, e.down.type, lossless_hits_mr_pf_hybrid_) &&
                    mr::try_launch_dsv41_routed_hits_prefill_gate_up_clamp(
                        q, e.gate.type, e.gate.ptr, e.gate.expert_bytes, e.up.ptr, e.up.expert_bytes,
                        x, rk.ex_a_batch, hits, n_hits, M, n_local, kFf, kEmbd, b.clamp_exp))) {
                    const bool down_launched = ll_moe_fast
                        ? llm::try_launch_down(q, e.down.type, e.down.ptr, e.down.expert_bytes, rk.ex_a_batch, out, hits,
                                               n_hits, n_local, kEmbd, kFf)
                        : mr::try_launch_dsv41_routed_hits_prefill_down_scale(
                              q, e.down.type, e.down.ptr, e.down.expert_bytes, rk.ex_a_batch, out, hits,
                              n_hits, n_local, kEmbd, kFf);
                    if (!down_launched) {
                        throw std::logic_error("DeepSeek41: lossless USM prefill down rejected after gate_up acceptance");
                    }
                    if (hits_hist) {
                        HitsPhaseHist& hp = hist_for(M);
                        ++hp.slices;
                        hp.total_hits += uint64_t(n_hits);
                        ++hp.launches_gate_up;
                        ++hp.launches_down_fused;
                        cur_rank_hits_[size_t(rank)] += uint64_t(n_hits);
                    }
                    record_rank_time();
                    return;
                }
                if (global_group_hits_ && group_routed_hits && fuse_down && n_hits > kDsv41HitPackMax &&
                    dsv41_fast::build_global_grouped_moe_plan(hits, n_hits, M, n_local,
                                                              global_moe_plans_[size_t(rank)])) {
                    const auto& gplan = global_moe_plans_[size_t(rank)];
                    for (int si = 0; si < gplan.n_slices; ++si) {
                        const auto& sl = gplan.slices[size_t(si)];
                        const Dsv41HitPack36 pack = sl.to_hit_pack();
                        launch_gate_up(pack, sl.n_hits);
                        launch_down(pack, sl.n_hits, out, sl.out_slots, n_hits);
                    }
                    record_rank_time();
                    return;
                }
                // Wave-34B1: blk.0 uses IQ1_S gate/up + Q2_K down (!fuse_down). Run grouped 0-ULP gate/up once into
                // rk.ex_a_batch[0..n_hits), then feed row base+j into the unchanged Q2_K down loop.
                const bool ll_gate_up_q2k =
                    M <= kDefaultChunk && lossless_hits_mr_ && lossless_hits_mr_pf_ && group_routed_hits &&
                    !fuse_down && e.down.type == GGML_Q2_K && row_invariant && (verify_rows_ == 0) &&
                    n_hits > kDsv41HitPackMax && n_hits <= llm::kMaxHits && rk.ex_a_batch &&
                    rk.ex_a_batch_floats >= size_t(n_hits) * kFf && !balanced_mode_ && llm::enabled() &&
                    llm::gate_up_pass_enabled(e.gate.type, e.up.type) &&
                    llm::try_launch_gate_up(q, e.gate.type, e.gate.ptr, e.gate.expert_bytes,
                                            e.up.ptr, e.up.expert_bytes, x, rk.ex_a_batch,
                                            hits, n_hits, M, n_local, kFf, kEmbd, b.clamp_exp);
                if (ll_gate_up_q2k && hits_hist) {
                    HitsPhaseHist& hp = hist_for(M);
                    ++hp.slices;
                    hp.total_hits += uint64_t(n_hits);
                    ++hp.launches_gate_up;
                    cur_rank_hits_[size_t(rank)] += uint64_t(n_hits);
                }
                // The in-order queue finishes each slice's down reads before reusing ex_a_batch.
                for (int base = 0; base < n_hits; base += kDsv41HitPackMax) {
                    const int slice = std::min(n_hits - base, kDsv41HitPackMax);
                    Dsv41HitPack36 pack{};
                    for (int j = 0; j < slice; ++j) {
                        const auto& h = hits[base + j];
                        pack.token_idx[j] = uint16_t(h.token_idx);
                        pack.local_expert[j] = uint16_t(h.local_expert);
                        pack.weight[j] = h.weight;
                    }
                    if (mxfp4_down) {   // Wave-22W: keep every hit's row; one grouped MXFP4 down below
                        launch_gate_up(pack, slice, rk.ex_a_batch + size_t(base) * kFf);
                        continue;
                    }
                    if (!ll_gate_up_q2k) launch_gate_up(pack, slice);
                    if (fuse_down) {
                        launch_down(pack, slice, out + size_t(base) * kEmbd);
                    } else {
                        // Block 0 uses Q2_K down. Scale all slices together below.
                        for (int j = 0; j < slice; ++j) {
                            if (hits_hist) ++hist_for(M).launches_down_q2k;
                            const auto* w = e.down.ptr + size_t(pack.local_expert[j]) * e.down.expert_bytes;
                            const size_t act_slot = ll_gate_up_q2k ? size_t(base + j) : size_t(j);
                            launch_gemm(q, e.down.type, w, rk.ex_a_batch + act_slot * kFf,
                                        out + size_t(base + j) * kEmbd, kEmbd, kFf, 1, nullptr, false, false, false, false,
                                        kernel_plan::gemv_runtime_plan(), drafter_mode_on());
                        }
                    }
                }
                if (mxfp4_down) {
                    if (hits_hist) ++hist_for(M).launches_down_fused;
                    run_mxfp4_experts(b, M, rank, e, hits, n_hits, x, out, false, false);
                    record_rank_time();
                    return;
                }
                if (fuse_down) {
                    record_rank_time();
                    return;
                }
            } else if (mxfp4_down) {
                // Wave-22W: per-hit M = 1 gate / up (an I-quant pair the fused kernels do not take) into ex_a_batch
                // rows at the hit index, then one grouped MXFP4 down that scales each hit.
                for (int j = 0; j < n_hits; ++j) {
                    const size_t le = size_t(hits[j].local_expert);
                    const float* xt = x + size_t(hits[j].token_idx) * kEmbd;
                    launch_gemm(q, e.gate.type, e.gate.ptr + le * e.gate.expert_bytes, xt, rk.ex_g, kFf, kEmbd, 1,
                                nullptr, false, false, false, false,
                                kernel_plan::gemv_runtime_plan(), drafter_mode_on());
                    launch_gemm(q, e.up.type, e.up.ptr + le * e.up.expert_bytes, xt, rk.ex_u, kFf, kEmbd, 1,
                                nullptr, false, false, false, false,
                                kernel_plan::gemv_runtime_plan(), drafter_mode_on());
                    dsv41::launch_dsv41_swiglu_clamp(q, rk.ex_g, rk.ex_u, rk.ex_a_batch + size_t(j) * kFf, kFf,
                                                     b.clamp_exp);
                }
                run_mxfp4_experts(b, M, rank, e, hits, n_hits, x, out, false, false);
                record_rank_time();
                return;
            } else {
                for (int j = 0; j < n_hits; ++j) direct(j);
            }
            if (hits_hist) ++hist_for(M).launches_scale;
            launch_dsv41_scale_rows_f32(q, out, n_hits, small, weights_dev);
            record_rank_time();
            return;
        }

        // Stable per-expert lists without per-expert allocations. Very skewed
        // routes (including duplicates) may need several bounded batches.
        std::array<int, kExperts> first;
        std::array<int, kMaxChunk * kTopK> next;
        first.fill(-1);
        for (int j = n_hits - 1; j >= 0; --j) {
            int& head = first[hits[j].local_expert];
            next[j] = head;
            head = j;
        }
        SingleRowBatch<BatchRows> singles;   // at most one per expert, flushed every kExpertBatch
        const auto flush_singles = [&](const BatchRows& rows, int count) {
            launch_dsv41_scale_rows_f32(q, out, count, small, weights_dev, rows);
        };
        for (int le = 0; le < n_local; ++le) {
            int j = first[le];
            while (j != -1) {
                if (next[j] == -1) {
                    direct(j);
                    singles.add(j, flush_singles);
                    break;
                }
                BatchRows tokens{}, rows{};
                int count = 0;
                do {
                    tokens.index[count] = uint16_t(hits[j].token_idx);
                    rows.index[count++] = uint16_t(j);
                    j = next[j];
                } while (j != -1 && count < kExpertBatch);
                q.parallel_for(hit_grid(count), Dsv41GatherHitRowsKernel{{}, x, rk.ex_x_batch, tokens});
                expert(le, count, rk.ex_x_batch, rk.ex_o_batch);
                launch_dsv41_scale_rows_f32(q, out, count, small, weights_dev, rows, rk.ex_o_batch);
            }
        }
        singles.finish(n_hits, flush_singles,
                       [&] { launch_dsv41_scale_rows_f32(q, out, n_hits, small, weights_dev); });
        record_rank_time();
    }

    // Wave-22W Stage 3: grouped MXFP4 routed experts for one bank and unsorted hits (resident, Tier-0 or a staged
    // offload batch; out row j belongs to hits[j]). gate_up_mxfp4: MXFP4 gate / up / down. Otherwise ex_a_batch
    // already holds hit j's clamped SwiGLU row at j * kFf (I-quant gate / up) and only the MXFP4 down runs. The host
    // sorts hits by (local expert, hit index). Small decode plans can run inline and skip the waited upload.
    void run_mxfp4_experts(const Block& b, int M, int rank, const ExpertBank& e, const dsv41_ep::EpRankHit* hits,
                           int n_hits, const float* x, float* out, bool gate_up_mxfp4, bool dpas) {
        using namespace dsv41_graph_detail;
        namespace mxm = dsv41_mxfp4_moe;
        auto& q = devs[size_t(rank)].q;
        Rank& rk = ranks[size_t(rank)];
        const size_t cap = size_t(max_chunk) * kTopK;
        const int n_local = e.down.n_experts;
        if (e.down.type != GGML_MXFP4 || (gate_up_mxfp4 && (e.gate.type != GGML_MXFP4 || e.up.type != GGML_MXFP4)) ||
            size_t(n_hits) > cap || !rk.ex_a_batch || rk.ex_a_batch_floats < size_t(n_hits) * kFf ||
            !out)
            throw std::logic_error("DeepSeek41: MXFP4 routed experts at block " + std::to_string(b.il) +
                                   " without their buffers or formats");
        if (e.mxfp4_striped && !dpas)
            throw std::logic_error("DeepSeek41: striped MXFP4 bank on the scalar kernels at block " +
                                   std::to_string(b.il));
        mxm::build_mxfp4_moe_sorted_plan_by(
            n_hits, n_local, M, rk.mxfp4_plan, [&](int j) { return hits[j].token_idx; },
            [&](int j) { return hits[j].local_expert; }, [&](int j) { return hits[j].weight; });
        // Both inline paths are 0-ULP identical to their uploaded counterparts; dpas caps at 6 hits (Card-5 ABBA).
        const int inline_hit_cap = dpas ? 6 : 36;
        if (mxm::fast_mxfp4_dec_enabled(b70::kernel_plan::dsv41_plan()) && M >= 1 && M < 8 && n_hits >= 1 && n_hits <= inline_hit_cap) {
            mxm::run_mxfp4_moe_bank_inline(q, dpas, gate_up_mxfp4, e.gate.ptr, e.gate.expert_bytes,
                                           e.up.ptr, e.up.expert_bytes, e.down.ptr, e.down.expert_bytes,
                                           x, rk.ex_a_batch, out, rk.mxfp4_plan, n_local, kFf, kEmbd, M,
                                           b.clamp_exp, e.mxfp4_striped, b70::kernel_plan::dsv41_plan());
            return;
        }
        const auto d = mxm::upload_mxfp4_moe_plan(q, rk.mxfp4_plan, cap, rk.mxfp4_meta, rk.mxfp4_meta_bytes,
                                                  rk.mxfp4_stage.data(), rk.mxfp4_stage.count);
        mxm::run_mxfp4_moe_bank(q, dpas, gate_up_mxfp4, e.gate.ptr, e.gate.expert_bytes, e.up.ptr, e.up.expert_bytes,
                                e.down.ptr, e.down.expert_bytes, x, rk.ex_a_batch, out, d, n_local, kFf, kEmbd, M,
                                b.clamp_exp, e.mxfp4_striped);
    }

    // Wave-22U offload: Tier-0 hits run on the resident compact bank; misses are fetched (Tier 1 host RAM, Tier 2
    // GGUF) into a staging bank, up to kOffloadStageSlots experts per batch. Each hit row is independent of the
    // others, so compact outputs scattered back to their slot rows equal the all-resident run bit for bit.
    // Wave-22V: the resident hits (Tier 0 and probation slots) are queued first without a wait; each staging batch
    // streams on the copy engine (Tier 1 straight from the pool's host copy, Tier 2 through its readers) into the
    // bank the compute queue released last (double buffering, plus a borrowed attention buffer during prefill), so
    // the GPU computes batch i while batch i + 1 is read and copied. Staged experts whose decayed hit count reaches
    // the threshold are copied VRAM -> VRAM into the block's probation slots and hit as residents afterwards.
    void run_offloaded_experts(const Block& b, int M, int rank, const dsv41_ep::EpRankHit* hits, int n_hits,
                               const float* x, float* out) {
        using namespace dsv41_graph_detail;
#if defined(B70_DSV41_HAS_EXPERT_TIER)
        OffloadRank& off = offload_[size_t(rank)];
        auto& q = devs[size_t(rank)].q;
        if (n_hits < 1 || n_hits > M * kTopK || M > max_chunk)
            throw std::runtime_error("DeepSeek41: invalid routed hit count");
        if (!off.bcs_q) throw std::logic_error("DeepSeek41: offload staging queue missing");
        const size_t il = size_t(b.il);
        const size_t slot0 = il * size_t(off.n_local);
        const int n_tier0 = int(off.tier0_globals[il].size());
        dsv41_tier::DecayedLfuTracker* lfu = off.lfu[il] ? &*off.lfu[il] : nullptr;
        if (lfu) step_dsv41_lfu(*lfu, off.lfu_steps[il]);
        Dsv41OffloadSplit split;
        split_dsv41_offload_hits(hits, n_hits, off.n_local, off.tier0_slot.data() + slot0, n_tier0, lfu, split);
        off.t0_hits += split.t0.size();
        off.prob_hits += uint64_t(split.prob_hits);
        off.miss_hits += split.misses.size();
        const ExpertBank& resident = experts[il][size_t(rank)];
        if (split.misses.empty()) {
            run_local_experts_bank_mode(b, M, rank, resident, split.t0.data(), n_hits, x, out, moe_xmx_packed_);
            return;
        }
        const size_t gb = resident.gate.expert_bytes, ub = resident.up.expert_bytes, db = resident.down.expert_bytes;
        if (gb > off.gate_slot_bytes || ub > off.up_slot_bytes || db > off.down_slot_bytes)
            throw std::logic_error("DeepSeek41: staging slot smaller than an expert");
        const auto scatter = [&](const uint16_t* rows, int n) {
            for (int base = 0; base < n; base += kExpertBatch) {
                const int count = std::min(kExpertBatch, n - base);
                BatchRows br{};
                for (int i = 0; i < count; ++i) br.index[i] = rows[base + i];
                q.parallel_for(hit_grid(count),
                               Dsv41ScatterHitRowsKernel{{}, off.ex_sub_out + size_t(base) * kEmbd, out, br});
            }
        };
        // Banks 0 .. stage_banks - 1 are the staging buffers; bank 2 borrows this rank's attention buffers (q for
        // gate + up, attn for down) during prefill. bank_busy_ev[k]: the compute queue's last reader of bank k. The
        // borrowed bank's first event is a barrier before anything this call queues, so the copy engine writes it
        // only after this card's attention (and, on the owner, the shared expert) finished reading those buffers.
        struct StageBank {
            uint8_t *g = nullptr, *u = nullptr, *d = nullptr;
            int cap = 0;
        };
        std::array<StageBank, 3> banks{};
        std::array<int, 3> order{};
        int n_order = 0;
        const int n_stage = std::clamp(off.stage_banks, 1, 2);
        for (int k = 0; k < n_stage; ++k) {
            const size_t first = size_t(k) * size_t(kOffloadStageSlots);
            banks[size_t(k)] = {off.stage_gate + first * off.gate_slot_bytes, off.stage_up + first * off.up_slot_bytes,
                                off.stage_down + first * off.down_slot_bytes, kOffloadStageSlots};
            order[size_t(n_order++)] = k;
        }
        std::array<std::optional<sycl::event>, 3> bank_busy_ev{};
        Rank& rk = ranks[size_t(rank)];
        if (prefill_borrow_ && M >= 16 && verify_rows_ == 0 && rk.q && rk.attn) {
            const size_t buf = size_t(max_chunk) * kQDim * sizeof(float);
            const int cap = dsv41_borrow_slots(buf, buf, gb, ub, db, kOffloadStageSlots);
            if (cap) {
                auto* qb = reinterpret_cast<uint8_t*>(rk.q);
                banks[2] = {qb, qb + ((size_t(cap) * gb + 255u) & ~size_t(255u)), reinterpret_cast<uint8_t*>(rk.attn),
                            cap};
                order[size_t(n_order++)] = 2;
                bank_busy_ev[2] = q.ext_oneapi_submit_barrier();
            }
        }
        if (!split.t0.empty()) {
            run_local_experts_bank_mode(b, M, rank, resident, split.t0.data(), int(split.t0.size()), x, off.ex_sub_out,
                                        moe_xmx_packed_);
            scatter(split.t0_rows.data(), int(split.t0.size()));
        }
        // Balanced XMX layout: staged raw GGUF experts take the same in-place repack as the resident banks, so every
        // hit runs the same arithmetic. B70_DSV41_OFFLOAD_RAW_MISS=1 (opt-in, output differs) keeps decode misses
        // (M < 16) raw on the fused per-hit kernels; a promoted expert is repacked in its probation slot.
        const bool staged_packed = moe_xmx_packed_ && !(offload_raw_miss_ && M < 16);
        struct StageCopy {
            sycl::queue* q;
            std::mutex* mu;
            uint8_t *g, *u, *d;
            size_t gb, ub, db;
        };
        // Tier 1: NEO 26.44 rule (dsv41_ep.hpp:38) — every pageable H2D copy must finish with its own wait before
        // queueing the next pageable copy.
        const auto consume_host = [](void* ctx, size_t, std::span<const uint8_t> data) noexcept -> int {
            auto* c = static_cast<StageCopy*>(ctx);
            if (data.size() != c->gb + c->ub + c->db) return EINVAL;
            try {
                std::lock_guard lock(*c->mu);
                c->q->memcpy(c->g, data.data(), c->gb);
                c->q->wait_and_throw();
                c->q->memcpy(c->u, data.data() + c->gb, c->ub);
                c->q->wait_and_throw();
                c->q->memcpy(c->d, data.data() + c->gb + c->ub, c->db);
                c->q->wait_and_throw();
                return 0;
            } catch (...) {
                return EIO;
            }
        };
        // Tier 2: finish every pageable H2D copy synchronously under the lock per NEO 26.44 (dsv41_ep.hpp:38) so the
        // reader can immediately reuse its bounce spans without chained barriers.
        const auto consume_bounce_spans = [](void* ctx, size_t, dsv41_tier::ExpertSpans data) noexcept -> int {
            auto* c = static_cast<StageCopy*>(ctx);
            if (data.gate.size() != c->gb || data.up.size() != c->ub || data.down.size() != c->db) return EINVAL;
            try {
                std::lock_guard lock(*c->mu);
                c->q->memcpy(c->g, data.gate.data(), c->gb);
                c->q->wait_and_throw();
                c->q->memcpy(c->u, data.up.data(), c->ub);
                c->q->wait_and_throw();
                c->q->memcpy(c->d, data.down.data(), c->db);
                c->q->wait_and_throw();
                return 0;
            } catch (...) {
                return EIO;
            }
        };
        // Wave-23H per-slice Tier 2: synchronize each slice's pageable H2D copy before returning so the worker
        // immediately reuses its bounce slot for pread while avoiding NEO 26.44 chained-pageable-copy hangs/races.
        struct SliceShared {
            sycl::queue* q;
            std::mutex* mu;
            bool failed = false;  // guarded by mu
            // Wave-24E pinned mode: (worker, slot) -> the queued copy reading that bounce slot. Entry w is touched
            // only by pool worker w's thread (consume and wait_slot), so it needs no lock.
            std::vector<std::array<std::optional<sycl::event>, 2>>* ev = nullptr;
        };
        struct SliceDst {
            SliceShared* sh;
            std::array<uint8_t*, 3> ptrs;
            std::array<size_t, 3> sz;
            int copy(int part, size_t offset, std::span<const uint8_t> data) const noexcept {
                if (part < 0 || part > 2 || data.empty() || offset > sz[size_t(part)] ||
                    data.size() > sz[size_t(part)] - offset) return EINVAL;
                try {
                    std::lock_guard lock(*sh->mu);
                    if (sh->failed) return EIO;
                    try {
                        sh->q->memcpy(ptrs[size_t(part)] + offset, data.data(), data.size());
                        sh->q->wait_and_throw();
                    } catch (...) {
                        sh->failed = true;
                        try { sh->q->wait(); } catch (...) {}
                        return EIO;
                    }
                    return 0;
                } catch (...) {
                    return EIO;
                }
            }
        };
        const auto consume_piece = [](void* ctx, int part, size_t offset, std::span<const uint8_t> data) noexcept {
            return static_cast<SliceDst*>(ctx)->copy(part, offset, data);
        };
        const auto consume_slice = [](void* ctx, size_t, int part, size_t, size_t slot,
                                      std::span<const uint8_t> data) noexcept -> int {
            auto* d = static_cast<SliceDst*>(ctx);
            if (part < 0 || part > 2 || slot > 1 || data.size() != d->sz[size_t(part)]) return EINVAL;
            return d->copy(part, 0, data);
        };
        // Wave-24E chunked slices (B70_DSV41_TIER2_CHUNK_KB): each chunk lands at its offset inside the matrix.
        const auto consume_chunk_sync = [](void* ctx, size_t, int part, size_t offset, size_t, size_t,
                                           std::span<const uint8_t> data) noexcept -> int {
            return static_cast<SliceDst*>(ctx)->copy(part, offset, data);
        };
        // Wave-24E pinned: queue the copy and return; the pool calls wait_slot before it reuses that bounce slot and
        // before its worker leaves the batch (on errors too). bcs.wait_and_throw() below still precedes compute.
        const auto consume_chunk_async = [](void* ctx, size_t, int part, size_t offset, size_t worker, size_t slot,
                                            std::span<const uint8_t> data) noexcept -> int {
            auto* d = static_cast<SliceDst*>(ctx);
            SliceShared* sh = d->sh;
            if (part < 0 || part > 2 || slot > 1 || !sh->ev || worker >= sh->ev->size() || data.empty() ||
                offset > d->sz[size_t(part)] || data.size() > d->sz[size_t(part)] - offset) return EINVAL;
            try {
                std::lock_guard lock(*sh->mu);
                if (sh->failed) return EIO;
                try {
                    (*sh->ev)[worker][slot] = sh->q->memcpy(d->ptrs[size_t(part)] + offset, data.data(), data.size());
                } catch (...) {
                    sh->failed = true;
                    return EIO;
                }
                return 0;
            } catch (...) {
                return EIO;
            }
        };
        const auto wait_slot_event = [](void* ctx, size_t worker, size_t slot) noexcept -> int {
            auto* sh = static_cast<SliceShared*>(ctx);
            if (!sh->ev || worker >= sh->ev->size() || slot > 1) return EINVAL;
            auto& ev = (*sh->ev)[worker][slot];
            if (!ev) return 0;
            int rc = 0;
            try {
                ev->wait_and_throw();
            } catch (...) {
                rc = EIO;
            }
            ev.reset();
            if (rc) {
                try {
                    std::lock_guard lock(*sh->mu);
                    sh->failed = true;
                } catch (...) {}
            }
            return rc;
        };
        sycl::queue& bcs = *off.bcs_q;
        const bool pinned_async = !off.pinned_bounce.empty() && off.slot_ev.size() == off.pool->buffer_count();
        SliceShared slice_shared{&bcs, &off.copy_mutex, false, pinned_async ? &off.slot_ev : nullptr};
        const bool chunked = pinned_async || off.pool->slice_chunk_bytes() != 0;
        std::array<SliceDst, kOffloadStageSlots> slice_dst{};
        std::vector<dsv41_tier::FetchSliceRequest> slice_reqs;
        const bool slice_par = tier2_slice_par_;
        ExpertBank staged = resident;
        staged.mxfp4_striped = false;   // Wave-25R: staged MXFP4 experts are raw GGML rows and run zero-repack
        std::vector<dsv41_ep::EpRankHit> bh;
        std::vector<uint16_t> brows;
        std::vector<int> batch;
        std::array<StageCopy, kOffloadStageSlots> copies{};
        std::vector<dsv41_tier::FetchRequest3> tier2;
        std::array<size_t, 64> promoted{};
        int n_promoted = 0;
        try {
            size_t i = 0;
            for (int bi = 0; i < split.misses.size(); ++bi) {
                const int bank_id = order[size_t(bi % n_order)];
                const StageBank& bk = banks[size_t(bank_id)];
                i = next_dsv41_offload_batch(hits, split.misses, i, bk.cap, batch, bh, brows);
                const int nb = int(batch.size());
                if (auto& ev = bank_busy_ev[size_t(bank_id)]) {
                    ev->wait_and_throw();
                    ev.reset();
                }
                tier2.clear();
                slice_reqs.clear();
                for (int k = 0; k < nb; ++k) {
                    copies[size_t(k)] = StageCopy{&bcs, &off.copy_mutex, bk.g + size_t(k) * gb, bk.u + size_t(k) * ub,
                                                  bk.d + size_t(k) * db, gb, ub, db};
                    const size_t index = slot0 + size_t(batch[size_t(k)]);
                    if (off.pool->plan().placement[index].tier == dsv41_tier::TierKind::Tier2Nvme) {
                        if (slice_par) {
                            slice_dst[size_t(k)] = SliceDst{&slice_shared,
                                                            {bk.g + size_t(k) * gb, bk.u + size_t(k) * ub,
                                                             bk.d + size_t(k) * db},
                                                            {gb, ub, db}};
                            if (pinned_async)
                                slice_reqs.push_back({index, &slice_dst[size_t(k)], nullptr, +consume_chunk_async});
                            else if (chunked)
                                slice_reqs.push_back({index, &slice_dst[size_t(k)], nullptr, +consume_chunk_sync});
                            else
                                slice_reqs.push_back({index, &slice_dst[size_t(k)], +consume_slice, nullptr});
                        } else {
                            tier2.push_back({index, &copies[size_t(k)], +consume_bounce_spans});
                        }
                    } else if (const int rc = off.pool->fetch_expert_sync({index, &copies[size_t(k)], +consume_host})) {
                        throw std::runtime_error("DeepSeek41: Tier-1 expert fetch failed (errno " + std::to_string(rc) +
                                                 ")");
                    }
                }
                if (const int rc = off.pool->fetch_tier2_batch_spans(tier2))
                    throw std::runtime_error("DeepSeek41: Tier-2 expert read failed (errno " + std::to_string(rc) + ")");
                if (tier2_split_single_ && !balanced_mode_ && M <= 8 && bi == 0 && nb == 1 &&
                    slice_reqs.size() == 1 && std::min({gb, ub, db}) >= (1u << 20)) {
                    const auto& req = slice_reqs.front();
                    if (const int rc = off.pool->fetch_tier2_quarters({req.expert_index, req.context, +consume_piece, {gb, ub, db}}))
                        throw std::runtime_error("DeepSeek41: Tier-2 quarter read failed (errno " + std::to_string(rc) + ")");
                    ++off.quarter_reads;
                } else if (const int rc = pinned_async
                                              ? off.pool->fetch_tier2_batch_slices(slice_reqs, &slice_shared,
                                                                                   +wait_slot_event)
                                              : off.pool->fetch_tier2_batch_slices(slice_reqs)) {
                    throw std::runtime_error("DeepSeek41: Tier-2 expert slice read failed (errno " +
                                             std::to_string(rc) + ")");
                }
                bcs.wait_and_throw();   // Tier 1 and every slice copy are in VRAM before the compute queue reads them
                // The host wait orders the copies, but the compute queue must also wait on a copy-queue event.
                if (stage_engine_ == 2) q.ext_oneapi_submit_barrier({bcs.ext_oneapi_submit_barrier()});
                for (auto [w, base] : {std::pair{&staged.gate, bk.g}, std::pair{&staged.up, bk.u},
                                       std::pair{&staged.down, bk.d}}) {
                    w->ptr = base;
                    w->n_experts = nb;
                    w->nbytes = size_t(nb) * w->expert_bytes;
                    if (staged_packed && dsv41_moe_dpas::is_dsv41_dpas_type(w->type) &&
                        !dsv41_moe_dpas::repack_dsv41_moe_to_xmx_gpu_inplace(q, w->type, w->ptr, nb, w->N, w->K))
                        throw std::runtime_error("DeepSeek41: XMX repack of staged experts failed at block " +
                                                 std::to_string(b.il));
                }
                run_local_experts_bank_mode(b, M, rank, staged, bh.data(), int(bh.size()), x, off.ex_sub_out,
                                            staged_packed);
                scatter(brows.data(), int(brows.size()));
                ++off.batches;
                off.borrow_batches += bank_id == 2 ? 1 : 0;
                off.staged_experts += uint64_t(nb);
                // Probation: queued after the batch's compute on the same in-order queue (the copy reads the bank,
                // the probation slot is not read by anything queued in this call: used_prob_mask).
                for (int k = 0; lfu && k < nb; ++k) {
                    const uint32_t le = uint32_t(batch[size_t(k)]);
                    const auto tier = off.pool->plan().placement[slot0 + le].tier;
                    const size_t ps = pick_dsv41_promotion(*lfu, le, tier, split.used_prob_mask);
                    if (ps == dsv41_tier::DecayedLfuTracker::no_slot) continue;
                    split.used_prob_mask |= uint64_t{1} << ps;
                    promoted[size_t(n_promoted++)] = ps;
                    const size_t dst_slot = size_t(n_tier0) + ps;
                    for (auto [w, src] : {std::pair{&resident.gate, bk.g}, std::pair{&resident.up, bk.u},
                                          std::pair{&resident.down, bk.d}}) {
                        uint8_t* dst = w->ptr + dst_slot * w->expert_bytes;
                        q.memcpy(dst, src + size_t(k) * w->expert_bytes, w->expert_bytes);
                        if (moe_xmx_packed_ && !staged_packed && dsv41_moe_dpas::is_dsv41_dpas_type(w->type) &&
                            !dsv41_moe_dpas::repack_dsv41_moe_to_xmx_gpu_inplace(q, w->type, dst, 1, w->N, w->K))
                            throw std::runtime_error("DeepSeek41: XMX repack of a probation expert failed at block " +
                                                     std::to_string(b.il));
                        // Wave-25R: the staged MXFP4 copy is raw; its probation slot takes the resident layout.
                        if (resident.mxfp4_striped && w->type == GGML_MXFP4 &&
                            !dsv41_mxfp4_moe::repack_mxfp4_striped_inplace(q, dst, 1, w->N, w->K))
                            throw std::runtime_error("DeepSeek41: MXFP4 striped repack of a probation expert failed "
                                                     "at block " + std::to_string(b.il));
                    }
                    ++off.promotions;
                }
                bank_busy_ev[size_t(bank_id)] = q.ext_oneapi_submit_barrier();
            }
        } catch (...) {
            // A failed copy leaves a probation slot undefined: drop this call's promotions, let staging finish.
            for (int k = 0; lfu && k < n_promoted; ++k) lfu->invalidate(promoted[size_t(k)]);
            try { bcs.wait(); } catch (...) {}
            throw;
        }
#else
        (void)b; (void)M; (void)rank; (void)hits; (void)n_hits; (void)x; (void)out;
        throw std::logic_error("DeepSeek41: routed-expert offload is unavailable on this host");
#endif
    }

    // stored: the pinned store of this packet when it is already queued (B70_DSV41_ROUTER_OVERLAP).
    void read_route_packet(int owner, sycl::queue& q, const std::byte* packet, size_t slots, sycl::event* stored) {
        if (stored) {
            dsv41_ep::finish_ep6_router_packet_pinned(*stored, readback_host_[size_t(owner)].get(), host_ids.data(),
                                                      host_w.data(), slots);
        } else if (pinned_readback_) {
            dsv41_ep::read_ep6_router_packet_pinned(q, packet, readback_host_[size_t(owner)].get(),
                                                    host_ids.data(), host_w.data(), slots);
        } else {
            dsv41_ep::read_ep6_router_packet(q, packet, host_route_packet.data(), host_ids.data(), host_w.data(), slots);
        }
    }

    QualityMode route_mode() const noexcept {
        return speed_mode_ ? QualityMode::Speed : (balanced_mode_ ? QualityMode::Balanced : QualityMode::Lossless);
    }

    // One host policy for both topologies and both readback paths. Trace the native router IDs.
    bool read_host_routes(const Block& b, int M, sycl::queue& q, Rank& rk, size_t slots,
                          int32_t* route_ids, float* route_w, double t_rt0, sycl::event* stored = nullptr) {
        using namespace dsv41_graph_detail;
        if (packed_router_readback) {
            read_route_packet(b.owner, q, rk.route_packet, slots, stored);
        } else {
            q.memcpy(host_ids.data(), route_ids, slots * sizeof(int32_t));
            q.wait_and_throw();
            q.memcpy(host_w.data(), route_w, slots * sizeof(float));
            q.wait_and_throw();
        }
        if (ep_profile) router_d2h_s += now_s() - t_rt0;
        if (route_trace_) {
            std::lock_guard lock(route_trace_mutex_);
            dsv41_ep::write_ep6_route_trace(route_trace_.get(), b.il, M, verify_rows_ > 0, host_ids.data());
        }
        const bool highk = apply_safe_highk_policy(safe_highk_, route_mode(), M, verify_rows_,
                                                    host_ids.data(), host_w.data(), offload_active_);
        if (speed_mode_ && !highk) {
            for (int m = 0; m < M; ++m) {
                (void)dsv41_speed_cone::prune_dsv41_speed_top6(
                    host_ids.data() + size_t(m) * kTopK, host_w.data() + size_t(m) * kTopK, kTopK, speed_topk_,
                    speed_delta_);
            }
        }
        return highk;
    }

    void ffn(const Block& b, int M, dsv41_ep::EpHcCombine* hc) {
        using namespace dsv41_graph_detail;
        auto& q = devs[size_t(b.owner)].q;
        Rank& rk = ranks[size_t(b.owner)];
        // FP32 router for every M (llama: ggml_prec_set_acc(logits, GGML_PREC_F32)).
        const double t_rt0 = ep_profile ? now_s() : 0.0;
        const size_t slots = size_t(M) * kTopK;
        auto* route_ids = reinterpret_cast<int32_t*>(rk.route_packet);
        auto* route_w = reinterpret_cast<float*>(rk.route_packet + dsv41_ep::ep6_router_id_bytes(slots));
        bool router_done = false, top6_done = false;
#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)
        if (router_topk_fuse_ && use_f32_fast() && route_topk_fast_ && rk.router_done &&
            dsv41_f32_fast::try_router_topk(q, b.router_bf16, rk.cur, rk.router_logits, b.exp_probs_b, route_ids,
                                            route_w, rk.router_done, M, kExperts, kTopK, weights_scale, 1e-20f)) {
            router_done = true;
            top6_done = true;
        }
        if (!router_done)
            router_done = use_f32_fast() && dsv41_f32_fast::try_router(q, b.router_bf16, rk.cur, rk.router_logits, M);
#endif
        if (!router_done)
            dsv41_attn::matmul_f32_f32acc(q, b.router, rk.cur, rk.router_logits, M, kExperts, kEmbd, nullptr,
                                          fast_f32_matmul_, fast_f32_gemm_, balanced_mode_ && f32_dpas_, f32_dpas_slm_);
#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)
        if (!top6_done)
            top6_done = route_topk_fast_ && dsv41_f32_fast::try_route_topk_fast(q, rk.router_logits, b.exp_probs_b, route_ids,
                                                                                route_w, M, kExperts, kTopK, weights_scale, 1e-20f);
#endif
        if (!top6_done)
            dsv41::launch_dsv41_route_top6(q, rk.router_logits, b.exp_probs_b, route_ids, route_w, M, kExperts, kTopK,
                                           weights_scale, 1e-20f);
        profile_end(q, bp_.router_top6_s);
        bool shexp_early = false;   // Wave-29H: rk.sh_out is already queued for this block
        const auto shared = [&] {
            profile_end(q, bp_.ep_moe_s);
            if (!balanced_mode_ && !dense_xmx_packed_ && lossless_dual_shexp_ && lossless_pf_slice_ &&
                row_invariant && (verify_rows_ == 0) && M > 8 &&
                dsv41_lossless_pf_slice::try_launch_sliced_dual_shexp_lossless(
                    q, b.sh_gate.type, b.sh_up.type, b.sh_gate.ptr, b.sh_up.ptr,
                    b.sh_gate.row_bytes, b.sh_up.row_bytes, rk.cur, rk.sh_a, b.clamp_shexp,
                    M, kFf, kEmbd, lossless_q8_mr_)) {
                project(q, b.sh_down, rk.sh_a, rk.sh_out, M);
                profile_end(q, bp_.shexp_s);
                return;
            }
            // Match project_rows' raw Q5_K chunk. The launcher declines Xe-LPG and the M=8 XMX path.
            if (!balanced_mode_ && lossless_dual_shexp_ && M >= 1 && M <= 8 &&
                !dense_xmx_packed_ && verify_chunk_cap(M, kVerifyChunkMax) == M &&
                b.sh_gate.type == GGML_Q5_K && b.sh_up.type == GGML_Q5_K &&
                b.sh_gate.K == kEmbd && b.sh_gate.N == kFf && b.sh_up.K == kEmbd && b.sh_up.N == kFf &&
                b.sh_gate.row_bytes == ggml_row_bytes(GGML_Q5_K, kEmbd) &&
                b.sh_up.row_bytes == ggml_row_bytes(GGML_Q5_K, kEmbd) &&
                dsv41_lossless_shexp::try_launch_dsv41_lossless_dual_shexp(
                    q, b.sh_gate.ptr, b.sh_up.ptr, rk.cur, rk.sh_a, b.clamp_shexp, M, kFf, kEmbd,
                    b70::kernel_plan::dsv41_plan())) {
                project(q, b.sh_down, rk.sh_a, rk.sh_out, M);
                profile_end(q, bp_.shexp_s);
                return;
            }
            if (!balanced_mode_ && lossless_dual_shexp_ && lossless_q8_mr_ && M >= 1 && M <= 8 &&
                !dense_xmx_packed_ && verify_chunk_cap(M, kVerifyChunkMax) == M &&
                b.sh_gate.type == GGML_Q8_0 && b.sh_up.type == GGML_Q8_0 &&
                b.sh_gate.K == kEmbd && b.sh_gate.N == kFf && b.sh_up.K == kEmbd && b.sh_up.N == kFf &&
                b.sh_gate.row_bytes == ggml_row_bytes(GGML_Q8_0, kEmbd) &&
                b.sh_up.row_bytes == ggml_row_bytes(GGML_Q8_0, kEmbd) &&
                dsv41_lossless_q8_0::try_launch_dsv41_lossless_dual_shexp_q8_0(
                    q, b.sh_gate.ptr, b.sh_up.ptr, rk.cur, rk.sh_a, b.clamp_shexp, M, kFf, kEmbd)) {
                project(q, b.sh_down, rk.sh_a, rk.sh_out, M);
                profile_end(q, bp_.shexp_s);
                return;
            }
            // sh_a has M * kFf floats of separate storage. Only write halves
            // when the following sh_down can consume them on this same queue.
            namespace m16 = dsv41_unsloth_bal_m16;
            auto* sh_hf = reinterpret_cast<sycl::half*>(rk.sh_a);
            if (use_bal_m16(M) && b.sh_down.K == kFf && b.sh_down.N == kEmbd &&
                m16::can_launch_q8p_gemm_m16_nt2(
                    q, b.sh_down.type, b.sh_down.ptr, nullptr, sh_hf, rk.sh_out, nullptr, M, kEmbd, kFf) &&
                m16::try_launch_q8p_dual_shexp_swiglu_m16_hf(
                    q, b.sh_gate.type, b.sh_up.type, b.sh_gate.ptr, b.sh_up.ptr, rk.cur, sh_hf, b.clamp_shexp, M)) {
                if (!m16::try_launch_q8p_gemm_m16_nt2(
                        q, b.sh_down.type, b.sh_down.ptr, nullptr, sh_hf, rk.sh_out, nullptr, M, kEmbd, kFf))
                    throw std::logic_error("DeepSeek41: validated M16 sh_down declined");
                profile_end(q, bp_.shexp_s);
                return;
            }
            // Wave-25N: Balanced wide 17..32 rows in one weight pass, bit-identical to the chunks below: the clamped
            // RTE FP16 pack of rk.cur in the Q5_K scratch, fused gate/up/SwiGLU into the FP16 sh_a, then sh_down.
            // Card-4 cold ABBA, M = 17/24/32: gate/up 82/84/94 -> 61/62/67 us, sh_down 37/38/40 -> 25/27/30 us.
            namespace m32 = dsv41_unsloth_bal_m32;
            if (use_bal_m32(M) && rk.q5k_hf && b.sh_down.K == kFf && b.sh_down.N == kEmbd &&
                dsv41_fast::valid_half_pack(rk.cur, rk.q5k_hf, size_t(M) * kEmbd) &&
                m32::can_launch_q8p_dual_shexp_swiglu_m32_hf(q, b.sh_gate.type, b.sh_up.type, b.sh_gate.ptr,
                                                             b.sh_up.ptr, nullptr, rk.q5k_hf, sh_hf, b.clamp_shexp, M) &&
                m32::can_launch_q8p_gemm_m32(q, b.sh_down.type, b.sh_down.ptr, 0u, nullptr, nullptr, sh_hf,
                                             rk.sh_out, nullptr, M, kEmbd, 0, kFf)) {
                const bool gu8 = try_shexp_gate_up_int8(q, b, rk, M);
                if (gu8)
                    dsv41_fast::launch_dsv41_swiglu_clamp_f16(q, rk.sh_g, rk.sh_u, sh_hf, size_t(M) * kFf, b.clamp_shexp);
                else
                    dsv41_fast::launch_dsv41_pack_f32_to_fp16(q, rk.cur, rk.q5k_hf, size_t(M) * kEmbd);
                if ((!gu8 && !m32::try_launch_q8p_dual_shexp_swiglu_m32_hf(q, b.sh_gate.type, b.sh_up.type, b.sh_gate.ptr,
                                                                  b.sh_up.ptr, nullptr, rk.q5k_hf, sh_hf,
                                                                  b.clamp_shexp, M)) ||
                    !m32::try_launch_q8p_gemm_m32(q, b.sh_down.type, b.sh_down.ptr, 0u, nullptr, nullptr, sh_hf,
                                                  rk.sh_out, nullptr, M, kEmbd, 0, kFf))
                    throw std::logic_error("DeepSeek41: validated M32 shared expert declined");
                profile_end(q, bp_.shexp_s);
                return;
            }
            // Wave-25H: Balanced wide 17..32 rows. Chunk c runs gate/up/SwiGLU then sh_down on its own rows,
            // reusing the front of rk.sh_a; the in-order queue orders chunk 1's writes after chunk 0's reads.
            if (use_bal_m16_chunks(M) && b.sh_gate.type == GGML_Q8_0_P && b.sh_up.type == GGML_Q8_0_P &&
                b.sh_down.K == kFf && b.sh_down.N == kEmbd &&
                run_bal_m16_chunks(M,
                    [&](int off, int n) {
                        const float* x = rk.cur + size_t(off) * kEmbd;
                        if (n < 9)
                            return dsv41_unsloth_bal::can_launch_q8p_dual_shexp_swiglu(
                                q, b.sh_gate.type, b.sh_up.type, b.sh_gate.ptr, b.sh_up.ptr, x, rk.sh_a,
                                b.clamp_shexp, n, kFf, kEmbd);
                        return m16::can_launch_q8p_gemm_m16_nt2(q, b.sh_down.type, b.sh_down.ptr, nullptr, sh_hf,
                                                                rk.sh_out + size_t(off) * kEmbd, nullptr, n, kEmbd,
                                                                kFf) &&
                               m16::can_launch_q8p_dual_shexp_swiglu_m16_hf(
                                   q, b.sh_gate.type, b.sh_up.type, b.sh_gate.ptr, b.sh_up.ptr, x, sh_hf,
                                   b.clamp_shexp, n);
                    },
                    [&](int off, int n) {
                        const float* x = rk.cur + size_t(off) * kEmbd;
                        float* y = rk.sh_out + size_t(off) * kEmbd;
                        if (n < 9) {
                            if (!dsv41_unsloth_bal::try_launch_q8p_dual_shexp_swiglu(
                                    q, b.sh_gate.type, b.sh_up.type, b.sh_gate.ptr, b.sh_up.ptr, x, rk.sh_a,
                                    b.clamp_shexp, n, kFf, kEmbd))
                                return false;
                            project(q, b.sh_down, rk.sh_a, y, n);
                            return true;
                        }
                        return m16::try_launch_q8p_dual_shexp_swiglu_m16_hf(
                                   q, b.sh_gate.type, b.sh_up.type, b.sh_gate.ptr, b.sh_up.ptr, x, sh_hf,
                                   b.clamp_shexp, n) &&
                               m16::try_launch_q8p_gemm_m16_nt2(q, b.sh_down.type, b.sh_down.ptr, nullptr, sh_hf, y,
                                                                nullptr, n, kEmbd, kFf);
                    })) {
                profile_end(q, bp_.shexp_s);
                return;
            }
            if (balanced_mode_ && balanced_dense_dpas_ && dense_xmx_packed_ && unsloth_bal_decode_ &&
                M >= 1 && M <= 8 && b.sh_gate.type == GGML_Q8_0_P && b.sh_up.type == GGML_Q8_0_P &&
                dsv41_unsloth_bal::try_launch_q8p_dual_shexp_swiglu(
                    q, b.sh_gate.type, b.sh_up.type, b.sh_gate.ptr, b.sh_up.ptr, rk.cur, rk.sh_a,
                    b.clamp_shexp, M, kFf, kEmbd)) {
                project(q, b.sh_down, rk.sh_a, rk.sh_out, M);
                profile_end(q, bp_.shexp_s);
                return;
            }
            if (q5k_dual_shexp_ && balanced_mode_ && balanced_dense_dpas_ && dense_xmx_packed_ &&
                fast_q5k_decode_ && M >= 1 && M <= 8 &&
                b.sh_gate.type == GGML_Q5_K && b.sh_up.type == GGML_Q5_K &&
                dsv41_prefill_fast::try_launch_dsv41_q5k_dual_shexp_decode(
                    q, b.sh_gate.ptr, b.sh_up.ptr, rk.cur, rk.sh_a, b.clamp_shexp, M, kFf, kEmbd,
                    q5k_decode_exact_order_)) {
                if (!try_project_q5k_decode_hf(q, rk, b.sh_down, rk.sh_a, rk.sh_out, M))
                    project(q, b.sh_down, rk.sh_a, rk.sh_out, M);
                profile_end(q, bp_.shexp_s);
                return;
            }
            if (can_raw_q6k_decode(M) && rk.q5k_hf && b.sh_gate.type == GGML_Q6_K && b.sh_up.type == GGML_Q6_K &&
                b.sh_gate.K == kEmbd && b.sh_gate.N == kFf && b.sh_up.K == kEmbd && b.sh_up.N == kFf &&
                b.sh_gate.row_bytes == ggml_row_bytes(GGML_Q6_K, kEmbd) &&
                b.sh_up.row_bytes == ggml_row_bytes(GGML_Q6_K, kEmbd) &&
                dsv41_q6k_decode::detail::q6k_pair_cfg(kFf, kFf, kEmbd, M) != 0 &&
                dsv41_q6k_decode::detail::valid_pack_io(q.is_in_order(), rk.cur, rk.q5k_hf, size_t(M) * kEmbd) &&
                dsv41_q6k_decode::detail::valid_pair_io(
                    q.is_in_order(), b.sh_gate.ptr, b.sh_up.ptr, rk.q5k_hf, rk.sh_g, rk.sh_u, M, kFf, kFf, kEmbd,
                    dsv41_q6k_decode::detail::q6k_pair_cfg(kFf, kFf, kEmbd, M))) {
                dsv41_q6k_decode::launch_dsv41_q6k_pack_f32_to_f16(q, rk.cur, rk.q5k_hf, size_t(M) * kEmbd);
                if (!dsv41_q6k_decode::try_launch_dsv41_q6k_pair(q, b.sh_gate.ptr, b.sh_up.ptr, rk.q5k_hf,
                                                                 rk.sh_g, rk.sh_u, M, kFf, kFf, kEmbd))
                    throw std::logic_error("DeepSeek41: raw Q6_K dual shexp decode rejected after validation");
                dsv41::launch_dsv41_swiglu_clamp(q, rk.sh_g, rk.sh_u, rk.sh_a, size_t(M) * kFf, b.clamp_shexp);
                project(q, b.sh_down, rk.sh_a, rk.sh_out, M);
                profile_end(q, bp_.shexp_s);
                return;
            }
            const bool fast = fast_q8p(M);
            // The early launch runs before the exchange opens its view; the pending pre-export holds the same FP16 rows.
            const auto* x = !ep_comm ? nullptr : shexp_early ? ep_comm->preexported_x_hf() : ep_comm->active_owner_x_hf();
            const bool gate_q5k = can_project_q5k(b.sh_gate, M);
            const bool up_q5k = can_project_q5k(b.sh_up, M);
            auto* a = reinterpret_cast<sycl::half*>(rk.sh_a);
            if (fast && !can_project_q5k(b.sh_down, M) && can_project_half(b.sh_down, a, rk.sh_out, M) &&
                try_dual_sh_int8(q, b, rk, M)) {
                project_half(q, b.sh_down, a, rk.sh_out, M);
                profile_end(q, bp_.shexp_s);
                return;
            }
            if (try_shexp_gate_up_q5k_int8(q, b, rk, M)) {
                // rk.sh_g and rk.sh_u are done; the FP16 SwiGLU and sh_down follow.
            } else if (gate_q5k || up_q5k) {
                // Sums must come from the FP32 input, before EP's half rounding.
                dsv41_prefill_fast::launch_pack_f32_to_fp16_sum(q, rk.cur, rk.q5k_hf, rk.q5k_sx, M, kEmbd);
                auto* act_hf = reinterpret_cast<sycl::half*>(rk.sh_g);
                float* act_sx = rk.sh_u;
#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)
                // Only omit activation sums when try_project_q5k_buf will take V6.
                const bool sh_down_v6 = q5k_prefill_v6_ &&
                    dsv41_q5k_v6::q5k_v6_cfg(b.sh_down.N, b.sh_down.K, 1, M) != 0 &&
                    can_project_q5k(b.sh_down, M) && q.is_in_order() &&
                    dsv41_q5k_v6::valid_v6_io(b.sh_down.ptr, act_hf, rk.sh_out, nullptr, nullptr,
                                               M, b.sh_down.N, b.sh_down.K, 1, b.sh_down.K, b.sh_down.N);
#else
                constexpr bool sh_down_v6 = false;
#endif
                if (q5k_dual_shexp_pf_ && gate_q5k && up_q5k && can_project_q5k(b.sh_down, M) &&
                    ((q5k_prefill_v6_ && q5k_dual_sh_v6_ &&
                      dsv41_q5k_dual_shexp_v6::try_launch_dsv41_q5k_dual_shexp_prefill_v6(
                          q, b.sh_gate.ptr, b.sh_up.ptr, rk.q5k_hf, act_hf, sh_down_v6 ? nullptr : act_sx,
                          b.clamp_shexp, M, kFf, kEmbd)) ||
                     (q5k_dual_sh_v4_ && dsv41_prefill_fast::try_launch_dsv41_q5k_dual_shexp_prefill_v4(
                         q, b.sh_gate.ptr, b.sh_up.ptr, rk.q5k_hf, rk.q5k_sx, act_hf, act_sx,
                         b.clamp_shexp, M, kFf, kEmbd)) ||
                     dsv41_prefill_fast::try_launch_dsv41_q5k_dual_shexp_prefill_v3(
                         q, b.sh_gate.ptr, b.sh_up.ptr, rk.q5k_hf, rk.q5k_sx, act_hf, act_sx,
                         b.clamp_shexp, M, kFf, kEmbd))) {
                    if (!try_project_q5k_buf(q, b.sh_down, act_hf, act_sx, rk.sh_out, M))
                        throw std::logic_error("DeepSeek41: Q5_K sh_down prefill rejected after fused dual_shexp_pf");
                    profile_end(q, bp_.shexp_s);
                    return;
                }
                if (!gate_q5k || !try_project_q5k(q, rk, b.sh_gate, rk.sh_g, M))
                    project(q, b.sh_gate, rk.cur, rk.sh_g, M);
                if (!up_q5k || !try_project_q5k(q, rk, b.sh_up, rk.sh_u, M))
                    project(q, b.sh_up, rk.cur, rk.sh_u, M);
            } else if (fast && try_shexp_gate_up_int8(q, b, rk, M)) {
                // rk.sh_g and rk.sh_u are done; the FP16 SwiGLU and sh_down follow.
            } else if (fast && x && can_project_half(b.sh_gate, x, rk.sh_g, M) && can_project_half(b.sh_up, x, rk.sh_u, M)) {
                project_half(q, b.sh_gate, x, rk.sh_g, M);
                project_half(q, b.sh_up, x, rk.sh_u, M);
            } else {
                project(q, b.sh_gate, rk.cur, rk.sh_g, M);
                const bool sh_reuse = q8p_reuse_split_ && dense_xmx_packed_ && balanced_q8p_fp16_prefill_ &&
                                      b.sh_gate.type == GGML_Q8_0_P && b.sh_up.type == GGML_Q8_0_P;
                project(q, b.sh_up, rk.cur, rk.sh_u, M, sh_reuse);
            }
            bool down_done = false;
            if (can_project_q5k(b.sh_down, M)) {
                if (!try_swiglu_f16_fast(q, b, rk, rk.q5k_hf, rk.q5k_sx, M))
                    dsv41_prefill_fast::launch_swiglu_clamp_f16_sum(q, rk.sh_g, rk.sh_u, b.clamp_shexp,
                                                                    rk.q5k_hf, rk.q5k_sx, M, kFf);
                down_done = try_project_q5k(q, rk, b.sh_down, rk.sh_out, M);
            }
            if (!down_done && fast && can_project_half(b.sh_down, a, rk.sh_out, M)) {
                if (!try_swiglu_f16_fast(q, b, rk, a, nullptr, M))
                    dsv41_fast::launch_dsv41_swiglu_clamp_f16(q, rk.sh_g, rk.sh_u, a, size_t(M) * kFf, b.clamp_shexp);
                project_half(q, b.sh_down, a, rk.sh_out, M);
            } else if (!down_done) {
                dsv41::launch_dsv41_swiglu_clamp(q, rk.sh_g, rk.sh_u, rk.sh_a, size_t(M) * kFf, b.clamp_shexp);
                if (!try_project_q5k_decode_hf(q, rk, b.sh_down, rk.sh_a, rk.sh_out, M))
                    project(q, b.sh_down, rk.sh_a, rk.sh_out, M);
            }
            profile_end(q, bp_.shexp_s);
        };
        if (!ep6_fast_) {
            ffn_epn(b, M, q, rk, slots, route_ids, route_w, t_rt0, shared);
            return;
        }
        const bool independent = independent_hits(M);
        auto can_fuse_type = [&](uint32_t t) {
            return dsv41_hits_iquant_supported(t) && (fuse_k23_hits || !dsv41_hits_k23_type(t));
        };
        // GPU target plans assume contiguous IDs and all six slots. SafeHighK,
        // including Balanced opt-in, needs the host packet. DSpark has its own policy.
        // The GPU-plan kernels read the GGUF layout, never the XMX-repacked banks.
        const auto* place = placement_for(b.il);
        bool all_ranks_fuse_down = !speed_mode_ && !safe_highk_.active(route_mode(), M, verify_rows_, offload_active_) &&
                                   !place && !route_trace_ && independent && fused_routed_hits &&
                                   !hits_hist && !moe_xmx_packed_ && ep_comm->can_gpu_route_moe_ep6(M);
        for (int r = 0; all_ranks_fuse_down && r < kRanks; ++r) {
            const ExpertBank& er = experts[size_t(b.il)][size_t(r)];
            if (er.gate.type != er.up.type || !can_fuse_type(er.gate.type) || !can_fuse_type(er.down.type)) {
                all_ranks_fuse_down = false;
            }
        }
        if (all_ranks_fuse_down) {
            ep_comm->exchange_moe_ep6_gpu(
                b.owner, M, rk.cur, route_ids, route_w,
                [&](int rank, const dsv41_ep::Dsv41Ep6GpuRankPlan36* d_plan, const float* xr, float* outr,
                    int max_hits) {
                    auto& qr = devs[size_t(rank)].q;
                    Rank& rr = ranks[size_t(rank)];
                    const ExpertBank& e = experts[size_t(b.il)][size_t(rank)];
                    launch_dsv41_routed_hits_gate_up_clamp_gpu_plan(
                        qr, e.gate.type, e.gate.ptr, e.gate.expert_bytes, e.up.ptr, e.up.expert_bytes,
                        xr, rr.ex_a_batch, d_plan, max_hits, M, kLocalExperts, kFf, kEmbd,
                        b.clamp_exp, uniform_cnt_hits, gpu_plan_groups);
                    launch_dsv41_routed_hits_down_scale_gpu_plan(
                        qr, e.down.type, e.down.ptr, e.down.expert_bytes,
                        rr.ex_a_batch, outr, d_plan, max_hits, kLocalExperts, kEmbd, kFf,
                        uniform_cnt_hits, gpu_plan_groups);
                },
                rk.sh_out, rk.moe_out, group_routed_hits, shared);
            n_hits += slots;
            return;
        }
        bool all_ranks_dpas_bank = moe_xmx_packed_;
        for (int r = 0; all_ranks_dpas_bank && r < kRanks; ++r) {
            const ExpertBank& e = experts[size_t(b.il)][size_t(r)];
            if (!dsv41_moe_dpas::is_dsv41_dpas_type(e.gate.type) || e.up.type != e.gate.type) {
                all_ranks_dpas_bank = false;
            }
        }
        bool all_ranks_dpas_down = all_ranks_dpas_bank;
        for (int r = 0; all_ranks_dpas_down && r < kRanks; ++r) {
            const ExpertBank& e = experts[size_t(b.il)][size_t(r)];
            if (!dsv41_moe_dpas::is_dsv41_dpas_type(e.down.type)) {
                all_ranks_dpas_down = false;
            }
        }
        const bool fp16_pull = ep_fp16_pull_ && all_ranks_dpas_bank;
        const bool fp16_combine = ep_fp16_combine_ && all_ranks_dpas_down;
        const bool mxfp8_combine = fp16_combine && M >= dsv41_ep::EpMxRows::kMinM && ep_mxfp8_effective() &&
                                   verify_rows_ == 0 && !verify_tree_active_ && !verify_mode_on();
        // Wave-28T: queue the 8-byte-per-slot route store ahead of the FP16 x pack and wait for the store alone, so
        // the host plans the routes while the pack runs. The pack reads rk.cur and writes only the exchange region;
        // the exchange still fences it (pre_ev or a queue drain) before any peer pull or pageable upload.
        sycl::event route_ev;
        const bool route_overlap = router_overlap_ && fp16_pull && pinned_readback_ && packed_router_readback &&
                                   verify_rows_ == 0 && !block_profile_;
        if (route_overlap)
            route_ev = dsv41_ep::enqueue_ep6_router_packet_pinned(q, rk.route_packet,
                                                                  readback_host_[size_t(b.owner)].get(), slots);
        bool x_exported;
        if (fp16_pull) {
            x_exported = preexport_moe_i8(b, M, rk.cur) || ep_comm->try_enqueue_preexport_x_half(b.owner, rk.cur, M);
        } else {
            x_exported = ep_comm->try_enqueue_preexport_x(b.owner, rk.cur, M);
        }
        // Wave-29H. meta_pinned: the owner's callbacks upload from pinned memory only, so nothing pageable can be chained
        // behind work that is still running on q (NEO 26.44) and the exchange fences its pack by event.
        const bool meta_pinned = ep_pinned_meta_ && fp16_pull && preupload_moe_meta_ && rk.dpas_pinned_stage.ready() &&
                                 ep_comm->pinned_map_ready(b.owner);
        // Early only where the wait for the routes is an event (route_overlap) and the INT8 gate/up take rk.cur. The launches
        // read rk.cur and the shared-expert weights and write rk.sh_* / rk.q5k_* only; until the combine nothing else on
        // q touches those (the slot map lives in the exchange region, d_meta and the hits in the routed-expert buffers).
        if (ep_early_shexp_ && M <= ep_early_shexp_max_m_ && route_overlap && x_exported && meta_pinned && !hits_hist &&
            ((use_q8p_int8(M) && b.sh_gate.type == GGML_Q8_0_P && b.sh_up.type == GGML_Q8_0_P) ||
             (use_q6k5k_int8(M) && b.sh_gate.type == GGML_Q5_K && b.sh_up.type == GGML_Q5_K))) {
            shexp_early = true;
            shared();
        }
        const auto owner_ready = [&] {
            if (!shexp_early) shared();
        };
        const bool highk = read_host_routes(b, M, q, rk, slots, route_ids, route_w, t_rt0,
                                            route_overlap ? &route_ev : nullptr);
        if (hits_hist) {
            cur_rank_us_.fill(-1.0);
            cur_rank_hits_.fill(0);
            cur_rank_sched_.fill(0);
            cur_rank_padded_.fill(0);
        }
        struct ClearPrepared {
            std::array<std::optional<dsv41_moe_dpas::Dsv41MoEDpasPreparedPlan>, dsv41_graph_detail::kMaxRanks>& p;
            ~ClearPrepared() {
                for (auto& s : p) s.reset();
            }
        } clear_prepared{dpas_prepared_plans_};
        // Returns whether the rank will read 8-bit token rows (Wave-28Z).
        auto prepare_rank = [&](int rank, const dsv41_ep::EpRankHit* hits, int n) -> bool {
            dpas_prepared_plans_[size_t(rank)].reset();
            if (!preupload_moe_meta_ || !moe_xmx_packed_ || n <= 0) return false;
            const ExpertBank& e = experts[size_t(b.il)][size_t(rank)];
            if (!dsv41_moe_dpas::is_dsv41_dpas_type(e.gate.type) || e.gate.n_experts == 0) return false;
            const bool async_up = async_moe_meta_ && dsv41_moe_dpas::is_dsv41_dpas_type(e.down.type);
            dpas_prepared_plans_[size_t(rank)] = dsv41_moe_dpas::prepare_dsv41_routed_moe_dpas_meta(
                devs[size_t(rank)].q, hits, n, M, e.gate.n_experts,
                ranks[size_t(rank)].dpas_ws, ranks[size_t(rank)].dpas_host_stage, async_up,
                dsv41_moe_dpas::supports_m16(e.gate.type, e.down.type, moe_use_slm_a(e.gate.type, e.down.type, M),
                                             ranks[size_t(rank)].dpas_ws.m16_all),
                &ranks[size_t(rank)].dpas_pinned_stage);
#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)
            return dsv41_moe_int8::tok_wins(e.gate.type, e.down.type, *dpas_prepared_plans_[size_t(rank)], moe_iq2s_int8_xmx_,
                                            moe_int8_options());
#else
            return false;
#endif
        };
        const auto plan = ep_comm->exchange_moe_ep6_prepared(
            b.owner, M, rk.cur, host_ids.data(), host_w.data(),
            [&](int rank, const dsv41_ep::EpRankHit* hits, int n, const float* x, float* out,
                const sycl::half* x_hf, sycl::half* out_hf, const dsv41_ep::Ep6TokenRows* tok = nullptr,
                const dsv41_ep::EpMxRows& mx = {}) {
                run_local_experts(b, M, rank, hits, n, x, out, x_hf, out_hf, tok, mx);
            },
            rk.sh_out, rk.moe_out, owner_ready, prepare_rank, place, fp16_pull, fp16_combine, speed_mode_ || highk, hc,
            meta_pinned, mxfp8_combine);
        if (hits_hist) {
            HitsPhaseHist& hp = hist_for(M);
            ++hp.moe_layers;
            int r_crit = -1;
            double best_us = -1.0;
            for (int r = 0; r < dsv41_graph_detail::kRanks; ++r) {
                if (cur_rank_us_[size_t(r)] > best_us) {
                    best_us = cur_rank_us_[size_t(r)];
                    r_crit = r;
                }
            }
            if (r_crit >= 0) {
                hp.crit_total_us += best_us;
                if (cur_rank_padded_[size_t(r_crit)] > 0) hp.crit_padded_us += best_us;
                hp.crit_hits += cur_rank_hits_[size_t(r_crit)];
                hp.crit_sched_slots_w17l += cur_rank_sched_[size_t(r_crit)];
                hp.crit_padded_slots_w17l += cur_rank_padded_[size_t(r_crit)];
            }
        }
        n_hits += plan.total_hits();
    }

    // Wave-22U EP-N (1..8 cards, --embed-host, offload): host routes, the shared expert on the owner queue, then the
    // synchronous Dsv41EpComm exchange and its ordered combine ((slot0 + slot1) + ...) + shexp, as on EP6.
    // Wave-22V: the exchange runs the shared expert on this thread right after norm_x left the owner, then the
    // owner's routed experts, while every other active rank runs its experts on a rank worker (no hits histogram or
    // block profile: those keep the sequential loop). Every rank touches only its own queue and Rank / OffloadRank /
    // grouped-plan scratch; the sums and their order are unchanged.
    template <class Shared>
    void ffn_epn(const Block& b, int M, sycl::queue& q, Rank& rk, size_t slots, int32_t* route_ids, float* route_w,
                 double t_rt0, Shared& shared) {
        using namespace dsv41_graph_detail;
        const bool highk = read_host_routes(b, M, q, rk, slots, route_ids, route_w, t_rt0);
        if (hits_hist) {
            cur_rank_us_.fill(-1.0);
            cur_rank_hits_.fill(0);
            cur_rank_sched_.fill(0);
            cur_rank_padded_.fill(0);
        }
#if defined(B70_DSV41_HAS_EXPERT_TIER)
        // Wave-22V .xeh: this run's routed hits per (block, global expert), saved for the next launch's Tier-0 order.
        if (xeh_observed_) {
            uint32_t* sc = xeh_observed_->scores.data() + size_t(b.il) * size_t(kExperts);
            for (size_t s = 0; s < slots; ++s) {
                if (highk && !host_w[s]) continue;
                const int32_t ge = host_ids[s];
                if (ge >= 0 && ge < kExperts && sc[ge] != UINT32_MAX) ++sc[ge];
            }
        }
#endif
        const size_t padding = highk ? pad_safe_highk_epn(host_ids.data(), host_w.data(), slots) : 0;
        const auto plan = epn_comm_->exchange_moe(
            b.owner, M, rk.cur, host_ids.data(), host_w.data(),
            [&](int rank, const dsv41_ep::EpRankHit* hits, int n, const float* x, float* out) {
                if (!padding || std::none_of(hits, hits + n, [](const auto& h) { return !h.weight; })) {
                    run_local_experts(b, M, rank, hits, n, x, out);
                    return;
                }
                // Only the padding rank needs a scatter. Its attention scratch is
                // idle on this in-order queue (offload borrows it only for prefill).
                static_assert(kVerifyMax * kTopK <= kExpertBatch && kTopK * kEmbd <= kQDim);
                dsv41_ep::EpRankHit kept[kVerifyMax * kTopK];
                BatchRows rows{};
                const int count = compact_safe_highk_hits(hits, n, kept, rows.index);
                float* scratch = ranks[size_t(rank)].q;
                auto& qr = devs[size_t(rank)].q;
                run_local_experts(b, M, rank, kept, count, x, scratch);
                qr.memset(out, 0, size_t(n) * kEmbd * sizeof(float));
                qr.parallel_for(hit_grid(count), Dsv41ScatterHitRowsKernel{{}, scratch, out, rows});
            },
            rk.sh_out, rk.moe_out, shared, !(hits_hist || block_profile_));
        if (hits_hist) ++hist_for(M).moe_layers;
        n_hits += plan.total_hits() - padding;
    }

    // Owner change between consecutive blocks: HC streams and the lagged pre move to the next owner.
    // direct_streams (or null): block prev's last post-combine wrote its streams there instead of its rank buffer.
    // wait_dst = false lets the copies on the new owner stay queued (see Dsv41Ep6Comm::handoff_owner_state).
    void handoff_owner_state(int prev, int owner, int M, const float* direct_streams, bool wait_dst) {
        if (ep6_fast_)
            ep_comm->handoff_owner_state(prev, owner, direct_streams ? direct_streams : ranks[size_t(prev)].streams,
                                         ranks[size_t(prev)].pre_prev, ranks[size_t(owner)].streams,
                                         ranks[size_t(owner)].pre_prev, M, wait_dst);
        else
            epn_comm_->handoff_owner_state(prev, owner, ranks[size_t(prev)].streams, ranks[size_t(prev)].pre_prev,
                                           ranks[size_t(owner)].streams, ranks[size_t(owner)].pre_prev, M);
    }

    // Source-20 rows [row_off, row_off + n_rows) of `src` and cand_elems candidates to every mirror slot
    // (dst_rows[i] on mirror_ranks_[i]); no-op without mirrors. A null cand_src mirrors no candidates.
    void mirror_source20(const dsv41_attn::CompRows& src, const MirrorRows& dst_rows,
                         int row_off, int n_rows, const int32_t* cand_src, int cand_elems) {
        if (src.is_fp4()) {
            if (!mirror_ranks_.empty())
                mirror_source20_fp4(src.fp4, dst_rows, dsv41_graph_detail::fp4_kv_planes(size_t(src.rows)), row_off, n_rows,
                                    cand_src, cand_elems);
            return;
        }
        if (ep6_fast_) {
            ep_comm->mirror_source20_rows(src.f16, dst_rows[0].f16, dst_rows[1].f16, row_off, n_rows, cand_src,
                                          cand_src ? ranks[size_t(mirror_ranks_[0])].cand : nullptr,
                                          cand_src ? ranks[size_t(mirror_ranks_[1])].cand : nullptr, cand_elems);
            return;
        }
        if (mirror_ranks_.empty()) return;
        std::vector<dsv41_ep::Dsv41KvMirrorDst> dsts;
        dsts.reserve(mirror_ranks_.size());
        for (size_t i = 0; i < mirror_ranks_.size(); ++i)
            dsts.push_back({mirror_ranks_[i], dst_rows[i].f16, cand_src ? ranks[size_t(mirror_ranks_[i])].cand : nullptr});
        epn_comm_->mirror_kv_source(kv20_rank_, src.f16, cand_src, dsts, row_off, n_rows, cand_src ? cand_elems : 0);
    }
    // The same for FP4 rows: slabs (four planes), or packed rows (one). Every buffer has the layout `planes`.
    void mirror_source20_fp4(const uint8_t* src, const MirrorRows& dst_rows, const dsv41_ep::Dsv41KvPlanes& planes, int row_off,
                             int n_rows, const int32_t* cand_src, int cand_elems) {
        if (!cand_src) cand_elems = 0;
        for (size_t i = 0; i < mirror_ranks_.size(); ++i)
            if (!dst_rows[i].fp4) throw std::logic_error("DeepSeek41: FP4 source rows without an FP4 mirror");
        const auto cand = [&](size_t i) { return cand_src ? ranks[size_t(mirror_ranks_[i])].cand : nullptr; };
        if (ep6_fast_) {
            ep_comm->mirror_source20_planes(src, dst_rows[0].fp4, dst_rows[1].fp4, planes, row_off, n_rows, cand_src, cand(0),
                                            cand(1), cand_elems);
            return;
        }
        std::vector<dsv41_ep::Dsv41KvPlaneDst> dsts;
        dsts.reserve(mirror_ranks_.size());
        for (size_t i = 0; i < mirror_ranks_.size(); ++i) dsts.push_back({mirror_ranks_[i], dst_rows[i].fp4, cand(i)});
        epn_comm_->mirror_kv_planes(kv20_rank_, src, cand_src, dsts, planes, row_off, n_rows, cand_elems);
    }
    MirrorRows mirror_rows_for_slot(int slot) const {
        MirrorRows rows{};
        for (size_t i = 0; i < rows.size(); ++i) rows[i] = slot_mirrors_[slot][i].out();
        return rows;
    }

    // Wave-29B: the rows wide_commit20_ and, with candidates, all M candidate lists in one mirror_source20. The rows travel
    // packed in rk.attn of each rank: on the owner wq_b has read it and the MLA has not written it yet, a mirror rank runs no
    // attention during this block, and every use is on the rank's in-order queue. False: nothing was submitted.
    bool try_mirror_source20_wide([[maybe_unused]] const Block& b, [[maybe_unused]] int M, [[maybe_unused]] bool candidates) {
#ifdef B70_SHARED_HOST_ONLY
        return false;
#else
        namespace cf = dsv41_commit_fast;
        if (!mirror_wide_fast_ || M < 2 || M > kWide || mirror_ranks_.empty()) return false;
        const size_t cap = size_t(max_chunk) * dsv41_graph_detail::kQDim * sizeof(float);
        if (kv_fp4_) return try_mirror_source20_wide_fp4(b, M, candidates, cap);
        const auto packed = [&](int r) { return reinterpret_cast<sycl::half*>(ranks[size_t(r)].attn); };
        const auto plan = [&](int r, const auto& cache_of, cf::Source20Plan& p) {
            std::array<sycl::half*, kWide> base{};
            const int max_rows = cache_of(wide_row_slots_[0]).max_rows;
            for (int m = 0; m < M; ++m) {
                const auto& c = cache_of(wide_row_slots_[m]);
                if (c.max_rows != max_rows) return false;
                base[size_t(m)] = c.rows_f16;
            }
            return cf::plan_source20_wide(devs[size_t(r)].q, base, max_rows, wide_commit20_, M, packed(r), cap, p);
        };
        cf::Source20Plan src;
        std::array<cf::Source20Plan, dsv41_graph_detail::kMaxRanks> dst;
        MirrorRows dst_rows{};
        if (!plan(b.owner, [&](int s) -> const auto& { return slot_sources_[s][b.il]; }, src)) return false;
        for (size_t i = 0; i < mirror_ranks_.size(); ++i) {
            const int r = mirror_ranks_[i];
            if (r == b.owner || !plan(r, [&](int s) -> const auto& { return slot_mirrors_[s][i]; }, dst[i])) return false;
            dst_rows[i] = packed(r);
        }
        if (!src.n && !candidates) return true;
        cf::launch_source20_rows<cf::PackSource20WideKernel>(devs[size_t(b.owner)].q, src, packed(b.owner));
        if (!ep6_fast_ && epn_comm_ && src.n && epn_comm_->p2p_edge_count() < epn_comm_->edge_count())
            devs[size_t(b.owner)].q.wait_and_throw();   // NEO 26.44: drain producer before EP-N staged D2H readback
        mirror_source20(packed(b.owner), dst_rows, 0, src.n, candidates ? ranks[size_t(b.owner)].cand : nullptr,
                        candidates ? M * dsv41_graph_detail::kCandTopKBlocks : 0);
        for (size_t i = 0; i < mirror_ranks_.size(); ++i)
            cf::launch_source20_rows<cf::ScatterSource20WideKernel>(devs[size_t(mirror_ranks_[i])].q, dst[i], dst_rows[i].f16);
        return true;
#endif
    }
#ifndef B70_SHARED_HOST_ONLY
    // The same with packed FP4 rows [n, 356 bytes].
    bool try_mirror_source20_wide_fp4(const Block& b, int M, bool candidates, size_t cap) {
        namespace cf = dsv41_commit_fast;
        const auto packed = [&](int r) { return reinterpret_cast<uint32_t*>(ranks[size_t(r)].attn); };
        const auto plan = [&](int r, const auto& cache_of, cf::Source20Fp4Plan& p) {
            std::array<uint8_t*, kWide> base{};
            const int max_rows = cache_of(wide_row_slots_[0]).max_rows;
            for (int m = 0; m < M; ++m) {
                const auto& c = cache_of(wide_row_slots_[m]);
                if (c.max_rows != max_rows || !c.is_fp4) return false;
                base[size_t(m)] = c.fp4_slab;
            }
            return cf::plan_source20_wide_fp4(devs[size_t(r)].q, base, max_rows, wide_commit20_, M, packed(r), cap, p);
        };
        cf::Source20Fp4Plan src;
        std::array<cf::Source20Fp4Plan, dsv41_graph_detail::kMaxRanks> dst;
        MirrorRows dst_rows{};
        if (!plan(b.owner, [&](int s) -> const auto& { return slot_sources_[s][b.il]; }, src)) return false;
        for (size_t i = 0; i < mirror_ranks_.size(); ++i) {
            const int r = mirror_ranks_[i];
            if (r == b.owner || !plan(r, [&](int s) -> const auto& { return slot_mirrors_[s][i]; }, dst[i])) return false;
            dst_rows[i] = {reinterpret_cast<uint8_t*>(packed(r)), M};
        }
        if (!src.n && !candidates) return true;
        cf::launch_source20_rows_fp4<cf::PackSource20Fp4Kernel>(devs[size_t(b.owner)].q, src, packed(b.owner));
        if (!ep6_fast_ && epn_comm_ && src.n && epn_comm_->p2p_edge_count() < epn_comm_->edge_count())
            devs[size_t(b.owner)].q.wait_and_throw();   // NEO 26.44: drain producer before EP-N staged D2H readback
        const dsv41_ep::Dsv41KvPlanes one{{{{0, cf::kFp4Row}}}, 1};
        mirror_source20_fp4(reinterpret_cast<const uint8_t*>(packed(b.owner)), dst_rows, one, 0, src.n,
                            candidates ? ranks[size_t(b.owner)].cand : nullptr,
                            candidates ? M * dsv41_graph_detail::kCandTopKBlocks : 0);
        for (size_t i = 0; i < mirror_ranks_.size(); ++i)
            cf::launch_source20_rows_fp4<cf::ScatterSource20Fp4Kernel>(devs[size_t(mirror_ranks_[i])].q, dst[i],
                                                                       packed(mirror_ranks_[i]));
        return true;
    }
#endif

    // attn_mixed: in, the previous block already ran this block's attention mix; out, the same for the next block.
    // next_owner: the owner of the block that follows in this pass, or -1. direct_streams: in, see handoff_owner_state;
    // out, the exchange slot this block's streams went to when the next block's owner reads them from there.
    bool run_block(const Block& b, int M, int pos0, bool attn_collapsed, bool allow_next_attn_fusion, bool& attn_mixed,
                   int next_owner, float*& direct_streams) {
        using namespace dsv41_graph_detail;
        const float* const handed = std::exchange(direct_streams, nullptr);
        if (b.il > 0 && !attn_collapsed) {
            const int prev = blocks[size_t(b.il - 1)].owner;
            if (prev != b.owner) {
                // Drain dst before Engram host uploads or pageable router D2H (never queue them behind a pending peer copy).
                handoff_owner_state(prev, b.owner, M, handed,
                                    b.engram >= 0 || !pinned_readback_ || !packed_router_readback);
                ++n_handoffs;
            }
        }
        auto& q = devs[size_t(b.owner)].q;
        Rank& rk = ranks[size_t(b.owner)];
        const uint32_t m = uint32_t(M);
        if (!attn_collapsed) {
            if (b.engram >= 0) engram_inject(b, M);
            // DSpark taps: HC mean of the streams entering blocks 37 / 38 / 39 (all on rank 5, next to the drafter).
            if (tap_rows_ > 0 && b.il >= kTapLayer0 && b.il < kTapLayer0 + 3)
                dsv41_hc::launch_dsv41_hc_mean(q, rk.streams + size_t(tap_first_) * kStream,
                                               taps[size_t(b.il - kTapLayer0)], uint32_t(tap_rows_));
            profile_end(q, bp_.handoff_engram_s);
        }
        // Attention sublayer: own mix, collapse with the lagged pre (identity at block 0), post with own post / C.
        const bool hc_single_pass = balanced_mode_ && fast_hc_ && hc_dpas_mix_;
        const bool mixed = std::exchange(attn_mixed, false);
        const bool entry_done = !mixed && !attn_collapsed && try_hc_entry_fast(q, b, rk, M);
        if (!mixed && !entry_done)
            dsv41_hc::launch_dsv41_hc_mix_sinkhorn(q, rk.streams, b.hc_attn_fn, b.hc_attn_scale, b.hc_attn_base, rk.pre_a,
                                                   rk.post_a, rk.comb_a, m, dsv41_hc::D, hc_eps, hc_iters, fast_hc_,
                                                   hc_single_pass);
        if (!attn_collapsed && !entry_done) {
            dsv41_hc::launch_dsv41_hc_collapse_rmsnorm(q, rk.streams, rk.pre_prev, b.attn_norm, rk.cur, m,
                                                       dsv41_hc::D, rms_eps, fast_hc_);
        }
        profile_end(q, bp_.hc_norm_s);
        attention(b, M, pos0);
        profile_end(q, bp_.wo_ab_s);
        // FFN sublayer: post_combine on attn_out + mix_sinkhorn + collapse_rmsnorm (fused when hc_fuse_post_collapse_).
        if (try_hc_fast(q, rk, M, rk.attn_out, rk.post_a, rk.comb_a, rk.pre_a, b.ffn_norm, b.hc_ffn_fn, b.hc_ffn_scale,
                        b.hc_ffn_base, rk.pre_prev, rk.post_f, rk.comb_f)) {
            // One pass over the streams did all of the branch below.
        } else if (hc_fuse_post_collapse_) {
            dsv41_hc::launch_dsv41_hc_post_combine_collapse_rmsnorm(
                q, rk.attn_out, rk.streams, rk.post_a, rk.comb_a, rk.pre_a, b.ffn_norm,
                rk.streams, rk.cur, m, dsv41_hc::D, rms_eps, fast_hc_);
            // Attention collapse_rmsnorm already consumed rk.pre_prev; write FFN pre directly there (drops q.memcpy).
            dsv41_hc::launch_dsv41_hc_mix_sinkhorn(q, rk.streams, b.hc_ffn_fn, b.hc_ffn_scale, b.hc_ffn_base,
                                                   rk.pre_prev, rk.post_f, rk.comb_f, m, dsv41_hc::D,
                                                   hc_eps, hc_iters, fast_hc_, hc_single_pass);
        } else {
            dsv41_hc::launch_dsv41_hc_post_combine(q, rk.attn_out, rk.streams, rk.post_a, rk.comb_a, rk.streams, m,
                                                   dsv41_hc::D, fast_hc_);
            dsv41_hc::launch_dsv41_hc_mix_sinkhorn(q, rk.streams, b.hc_ffn_fn, b.hc_ffn_scale, b.hc_ffn_base,
                                                   rk.pre_f, rk.post_f, rk.comb_f, m, dsv41_hc::D,
                                                   hc_eps, hc_iters, fast_hc_, hc_single_pass);
            dsv41_hc::launch_dsv41_hc_collapse_rmsnorm(q, rk.streams, rk.pre_a, b.ffn_norm, rk.cur, m, dsv41_hc::D,
                                                       rms_eps, fast_hc_);
        }
        profile_end(q, bp_.hc_norm_s);
        const int next_il = b.il + 1;
        const bool next_has_tap = tap_rows_ > 0 && next_il >= kTapLayer0 && next_il < kTapLayer0 + 3;
        const bool fuse_next_attn = allow_next_attn_fusion && hc_fuse_post_collapse_ && (next_il < kLayers) &&
                                    (blocks[size_t(next_il)].owner == b.owner) &&
                                    (blocks[size_t(next_il)].engram < 0) && !next_has_tap;
        // Only the prepared, direct EP6 path may consume the HC continuation.
        // Other exchanges still materialize moe_out for the normal HC launcher.
        dsv41_ep::EpHcCombine hc{rk.streams, rk.post_f, rk.comb_f, rk.pre_prev,
                                 fuse_next_attn ? blocks[size_t(next_il)].attn_norm : nullptr, rk.cur, rms_eps};
        // Wave-28H: at M = 32 the plain EP combine + hc_fast beats EpHcCombine + the separate mix (1.21x, Card 4).
        const bool try_ep_hc = fuse_next_attn && ep_fused_hc_combine_ && fast_hc_ &&
                               (M == 6 || (M == 32 && !use_hc_fast(M)));
        ffn(b, M, try_ep_hc ? &hc : nullptr);
        profile_end(q, bp_.ep_moe_s);
        if (hc.submitted) return true;
        if (fuse_next_attn) {
            const Block& nb = blocks[size_t(next_il)];
            int8_t* i8_x = nullptr;
            float* i8_s = nullptr;
#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)
            if (use_hc_fast(M) && can_prequant_qkv(q, nb, rk, M)) {   // rk.attn: idle since this block's wo_a
                const auto r = dsv41_q8p_int8::rows_at(rk.attn, M, kEmbd);
                i8_x = r.x;
                i8_s = r.scale;
            }
#endif
            if (try_hc_fast(q, rk, M, rk.moe_out, rk.post_f, rk.comb_f, rk.pre_prev, nb.attn_norm, nb.hc_attn_fn,
                            nb.hc_attn_scale, nb.hc_attn_base, rk.pre_a, rk.post_a, rk.comb_a, i8_x, i8_s)) {
                attn_mixed = true;
                next_qkv_i8_ready_ = i8_x != nullptr;
                next_qkv_i8_m_ = i8_x ? M : 0;
                next_qkv_i8_il_ = i8_x ? next_il : -1;
                profile_end(q, bp_.hc_norm_s);
                return true;
            }
            dsv41_hc::launch_dsv41_hc_post_combine_collapse_rmsnorm(
                q, rk.moe_out, rk.streams, rk.post_f, rk.comb_f, rk.pre_prev, blocks[size_t(next_il)].attn_norm,
                rk.streams, rk.cur, m, dsv41_hc::D, rms_eps, fast_hc_);
            profile_end(q, bp_.hc_norm_s);
            return true;
        }
        // Wave-28T: at an owner change nothing on this rank reads the streams again, so write them where the next owner
        // copies them from. Same kernel, same inputs; verify / DDTree passes keep the rank buffer.
        if (ep6_fast_ && next_owner >= 0 && next_owner != b.owner && verify_rows_ == 0)
            direct_streams = ep_comm->direct_handoff_streams(b.owner, next_owner, M);
        dsv41_hc::launch_dsv41_hc_post_combine(q, rk.moe_out, rk.streams, rk.post_f, rk.comb_f,
                                               direct_streams ? direct_streams : rk.streams, m, dsv41_hc::D, fast_hc_);
        if (!hc_fuse_post_collapse_)
            q.memcpy(rk.pre_prev, rk.pre_f, size_t(M) * kHc * sizeof(float));  // next attention (or the head) lags here
        profile_end(q, bp_.hc_norm_s);
        return false;
    }

    // Wave-28K: reads the head weight once for all rows. The FP16 rows take rk.q5k_hf (kOCat per row of max_chunk), idle
    // after the last block. False: nothing was submitted.
    bool try_head_q6k_fast(sycl::queue& q, const Rank& rk, int rows) const {
#if defined(B70_SHARED_HOST_ONLY) || defined(B70_XE_LPG)
        (void)q; (void)rk; (void)rows;
        return false;
#else
        using namespace dsv41_graph_detail;
        static_assert(dsv41_head_fast::kN == kVocab && dsv41_head_fast::kK == kEmbd && kOCat >= kEmbd);
        return head_fast_ && balanced_mode_ && balanced_dense_dpas_ && dense_xmx_packed_ && verify_rows_ == 0 &&
               !verify_tree_active_ && !verify_mode_on() && rows <= max_chunk &&
               xmx_kquant(output_w, GGML_Q6_K, kVocab, kEmbd) &&
               dsv41_head_fast::try_head(q, output_w.ptr, rk.head_in, rk.q5k_hf, rk.logits, rows, output_w.N, output_w.K);
#endif
    }

    // Collapse the last `rows` rows of the chunk with block 39's FFN pre, output RMSNorm, 129,280 logits per row on
    // rank 5 (rows = 1 for prompts and plain decode, every row for a verify pass).
    void head(int M, int rows) {
        using namespace dsv41_graph_detail;
        const int hr = head_rank_;
        auto& q = devs[size_t(hr)].q;
        Rank& rk = ranks[size_t(hr)];
        const size_t first = size_t(M - rows);
        dsv41_hc::launch_dsv41_hc_collapse_rmsnorm(q, rk.streams + first * kStream, rk.pre_prev + first * kHc,
                                                   output_norm, rk.head_in, uint32_t(rows), dsv41_hc::D, rms_eps,
                                                   fast_hc_);
        if (try_head_q6k_fast(q, rk, rows)) {
            // Every row of the logits is on its way.
        } else if (can_project_q6k_v6(q, output_w, rk.q5k_hf, rk.logits, rows)) {
            dsv41_fast::launch_dsv41_pack_f32_to_fp16(q, rk.head_in, rk.q5k_hf, size_t(rows) * kEmbd);
            if (!try_project_q6k_v6_buf(q, output_w, rk.q5k_hf, rk.logits, rows))
                project(q, output_w, rk.head_in, rk.logits, rows);
        } else {
            project(q, output_w, rk.head_in, rk.logits, rows);
        }
        if (!logits_selection_active()) launch_argmax_batched(q, rk.logits, rows, kVocab, rk.argmax);
        profile_end(q, bp_.head_s);
    }

    // Sampled / JSON-masked pick from logits row `row` (absolute position pos). A verify row passes its plan row.
    int32_t sample_row(int row, int pos, const JsonVerifyPlan* plan, int slot = -1, int32_t cur_tok = -1) {
        using namespace dsv41_graph_detail;
        const int hr = head_rank_;
        auto& q = devs[size_t(hr)].q;
        std::vector<sampler::RankLogits> shards{
            {&q, ranks[size_t(hr)].logits + size_t(row) * kVocab, uint32_t(kVocab), 0u}};
        auto& h = sample_histories_.front();
        h.clear();
        if (sampling_.has_rep()) {
            const auto& hist = slot < 0 ? sampling_history : slot_token_history_[slot];
            dsv41_repetition_history(h, hist, sampling_.repetition_last_n, cur_tok);
        }
        const uint64_t position = uint64_t(pos);
        uint32_t pick = sampler::kNoToken;
        sample_target_rows_tp(shards, 1, &position, sample_histories_, &pick, plan, plan ? uint32_t(row) : 0u);
        if (json_active()) sampler::check_masked_token(pick);
        return pick == sampler::kNoToken ? (json_active() ? -1 : 0) : static_cast<int32_t>(pick);
    }

    void read_tokens(int hr, int32_t* dst, const int32_t* src, int M) {
        if (M < 1 || M > std::max(dsv41_graph_detail::kVerifyMax, wide_slots_))
            throw std::invalid_argument("DeepSeek41: invalid chosen-token count");
        auto& q = devs[size_t(hr)].q;
        const size_t bytes = size_t(M) * sizeof(int32_t);
        if (pinned_readback_) {
            b70::read_via_pinned_host(q, src, readback_host_[size_t(hr)].get(), dst, bytes);
        } else {
            q.memcpy(dst, src, bytes);
            q.wait_and_throw();
        }
    }

    int32_t select_token(int pos) {
        const int hr = head_rank_;
        if (!logits_selection_active()) {
            int32_t tok = -1;
            read_tokens(hr, &tok, ranks[size_t(hr)].argmax, 1);
            return tok;
        }
        return sample_row(0, pos, nullptr);
    }

    int32_t sample_row_slot(int row, int pos, int slot, int32_t cur_tok) {
        return sample_row(row, pos, nullptr, slot, cur_tok);
    }

    int32_t select_token_slot(int slot, int pos) {
        return logits_selection_active() ? sample_row(0, pos, nullptr, slot) : select_token(pos);
    }

    void check_chunk(const int32_t* tokens, int M) const {
#ifndef B70_SHARED_HOST_ONLY
        if (wide_slots_ > 1) throw std::invalid_argument("DeepSeek41: use WC or W for multiple slots");
#endif
        using namespace dsv41_graph_detail;
        if (!dense_layout_valid_)
            throw std::runtime_error("DeepSeek41: dense-projection layout is unknown after a failed XMX repack; "
                                     "restart the engine");
        if (!moe_layout_valid_)
            throw std::runtime_error("DeepSeek41: routed-expert layout is unknown after a failed XMX repack; "
                                     "restart the engine");
        if (!state_valid)
            throw std::runtime_error("DeepSeek41: the sequence state is invalid after a failed chunk; reset() first");
        if (!tokens || M <= 0 || M > forward_capacity() || M > max_ctx - cur_pos)
            throw std::invalid_argument("DeepSeek41: invalid chunk (M=" + std::to_string(M) + ", max " +
                                        std::to_string(forward_capacity()) + ") or context limit exceeded (pos " +
                                        std::to_string(cur_pos) + " of " + std::to_string(max_ctx) + ")");
        for (int m = 0; m < M; ++m)
            if (tokens[m] < 0 || tokens[m] >= kVocab) throw std::out_of_range("DeepSeek41: token outside vocabulary");
    }

    // Window rings, compressed rows, pending compressor state and the DSpark rings may be partly written.
    void fail_closed(size_t hist0) noexcept {
        state_valid = false;
        verify_rows_ = 0;
        verify_tree_active_ = false;
        clear_next_qkv_i8();
        hc.invalidate();
        last_lcp_snapshot_len_ = 0;   // no snapshot of a partly written state
        hc.last_prompt_snapshot_len = 0;
        for (auto& d : devs) {
            try { d.q.wait(); } catch (...) {}
        }
        for (auto& off : offload_) {
            if (off.bcs_q) {
                try { off.bcs_q->wait(); } catch (...) {}
            }
#if defined(B70_DSV41_HAS_EXPERT_TIER)
            if (off.active) {
                for (size_t il = 0; il < dsv41_graph_detail::kLayers; ++il) {
                    if (!off.lfu[il]) continue;
                    for (int s = 0; s < off.prob_slots[il]; ++s) off.lfu[il]->invalidate(size_t(s));
                }
            }
#endif
        }
        try { engram_reader->invalidate_pending(); } catch (...) {}
        if (wide_step_active_) {
            fail_closed_wide();
        } else {
            try { slot_engram_hist_[active_slot_]->rewind_to(hist0); } catch (...) {}
        }
        engram_gen = {};
        next_prefill_ready_ = false;
    }

    // fail_closed has already invalidated the graph and drained the shared queues.
    void fail_closed_wide() noexcept {
        for (int m = 0; m < wide_B_; ++m) {
            try { slot_engram_hist_[wide_row_slots_[m]]->rewind_to(wide_hist0_[m]); } catch (...) {}
        }
    }

    struct WideStepGuard {
        DeepSeek41Graph& g;
        WideStepGuard(DeepSeek41Graph& graph, const int32_t* slots, const int32_t* pos, int B) : g(graph) {
            g.wide_commit20_ = {};
            g.wide_k_blk_ = {};
            g.wide_k_sel_ = {};
            for (int m = 0; m < B; ++m) {
                g.wide_row_slots_[m] = slots[m];
                g.wide_row_pos_[m] = pos[m];
                g.wide_hist0_[m] = g.slot_engram_hist_[slots[m]]->commit_pos();
            }
            g.wide_B_ = B;
            g.wide_step_active_ = true;
        }
        ~WideStepGuard() {
            g.wide_step_active_ = false;
            g.wide_B_ = 0;
        }
    };

    // Skipping visits changes replacement counters. Keep both reading and
    // recording expert profiles on the previous schedule.
    bool cold_offload() const noexcept {
#if defined(B70_DSV41_HAS_EXPERT_TIER)
        return offload_active_ && !xeh_loaded_ && !xeh_observed_ && (n_ranks_ == 2 || n_ranks_ == 4);
#else
        return false;
#endif
    }

    bool use_row_cone() const noexcept {
        if (!causal_cone_prefill_ || !row_cone_prefill_ || balanced_mode_ || !row_invariant) return false;
        return ep6_fast_ || (offload_row_cone_ && cold_offload());
    }

    // Wave-38: the Balanced row cone needs no 256-row tail; its extra passes read the same weights again.
    // An explicit B70_DSV41_CONE_RAMP256 wins.
    bool use_cone_ramp256() const noexcept {
        return dsv41_speed_cone::cone_ramp256_enabled(
            cone_ramp256_setting_, (!ep6_fast_ && use_row_cone()) || (balanced_mode_ && bal_row_cone_ready()));
    }

    // Blocks this pass runs: all 40, except a full-width non-final dsv41_prefill chunk with no head and no tap rows.
    int cone_blocks(int M, int head_rows, bool verify) const noexcept {
        using namespace dsv41_graph_detail;
        if (verify || head_rows || tap_rows_ || !causal_cone_prefill_ || cone_width_ <= 0 || M != cone_width_)
            return kLayers;
        if (use_row_cone()) return row_cone_blocks(prefill_future_tokens_);
        if (balanced_mode_ && bal_row_cone_ready()) return row_cone_blocks(prefill_future_tokens_);
        if (cone_planned_blocks_ > 0) return std::clamp(cone_planned_blocks_, kCandSource + 1, kLayers);
        return causal_cone_blocks(prefill_future_tokens_, cone_width_);
    }

    // Wave-37: the row cone in Balanced / Speed. A chunk may start a block with stale window rows: its first 127 rows are
    // then inexact, 254 one block later, and no kept row reads one of them. They are finite: a slot's rings are zeroed or
    // restored before its first chunk. Every activation scale belongs to one row, so they cannot move a kept row's
    // rounding. They do count in the MoE tile plan, which picks the kernels of a pass (for IQ2_XS down also INT8 or FP16)
    // by its hits per expert, so kept rows do not have the bits of the chunk cone. Hence never in Lossless;
    // Balanced / Speed have it by default (exactly "0" turns it off).
    // Offload keeps the conditions of use_row_cone. The flag is not in hc_key: it is fixed for the life of the cache.
    // Callers add balanced_mode_ (set before the startup banner); the banner reports effective Balanced/Speed state.
    bool bal_row_cone_ready() const noexcept {
        return bal_row_cone_ && causal_cone_prefill_ && row_cone_prefill_ &&
               (!offload_active_ || (offload_row_cone_ && cold_offload()));
    }

    // Serial parity probe. The bytes are independent of prompt chunk boundaries:
    // newly committed source-20 rows (including the index keys), followed by
    // the complete next-token scores only where a prediction was requested.
    // A draft can revisit positions, so it cannot produce this trace.
    void record_serial_rows(int pos0, int M, int head_rows, bool verify) {
        using namespace dsv41_graph_detail;
        if (verify || dspark || head_rows < 0 || head_rows > 1 ||
            last_commit20.first_row != pos0 || last_commit20.num_rows != M)
            throw std::logic_error("DeepSeek41: serial trace requires contiguous rows and no draft");
        auto append = [&](int rank, const void* src, size_t bytes) {
            std::vector<unsigned char> host(bytes);
            auto& q = devs[size_t(rank)].q;
            q.memcpy(host.data(), src, bytes);
            q.wait_and_throw();
            if (std::fwrite(host.data(), 1, bytes, serial_trace_.get()) != bytes)
                throw std::runtime_error("DeepSeek41: serial trace write failed");
        };
        const auto& src20 = sources[kCandSource];
        const auto put = [&](void* p, size_t bytes) { append(blocks[kCandSource].owner, p, bytes); };
        // FP4: row by row, so that the bytes do not depend on the chunks (codes and scales of the latent, then of the key).
        if (!src20.is_fp4) src20.row_spans(size_t(pos0), size_t(M), put);
        else for (int m = 0; m < M; ++m) src20.row_spans(size_t(pos0 + m), 1, put);
        if (head_rows) append(head_rank_, ranks[size_t(head_rank_)].logits, size_t(kVocab) * sizeof(float));
    }

    // One target pass over a contiguous chunk or one row per active slot. Callers commit the positions.
    // head_rows: 0, 1 (last row) or M (verify or wide). A verify pass forces row-invariant kernels, saves rollback state and leaves the
    // DSpark rings to the caller (only the accepted prefix is injected). Fails closed.
    void run_forward(const int32_t* tokens, int M, int head_rows, bool verify) {
        using namespace dsv41_graph_detail;
        if (kv_fp4_ && !balanced_mode_)
            throw std::logic_error("DeepSeek41: --kv fp4 needs the Balanced or Speed quality mode before the first token");
        const size_t hist0 = wide_step_active_ ? 0 : slot_engram_hist_[active_slot_]->commit_pos();
        const int pos0 = wide_step_active_ ? 0 : slot_pos_[active_slot_];
        // Taps: every verify row; otherwise the rows that can still sit in the drafter's 128-slot ring after the rest
        // of the prompt (prefill_future_tokens_) has been fed.
        tap_first_ = tap_rows_ = 0;
        if (dspark) {
            const int64_t tail = verify ? 0 : std::max<int64_t>(0, int64_t(M) + prefill_future_tokens_ - kSwa);
            tap_first_ = int(std::min<int64_t>(tail, M));
            tap_rows_ = M - tap_first_;
        }
        verify_rows_ = verify ? M : 0;
        clear_next_qkv_i8();
        try {
            const bool force_row_inv = verify || M == 1 || (!balanced_mode_ && row_invariant);
            VerifyScope scope(force_row_inv);
            k_sel.fill(0);
            last_k_blk = 0;
            last_commit20 = {};
            if (block_profile_) bp_.last = now_s();
            std::optional<DevSpanStep> dev_step;
            if (dev_prof_) [[unlikely]] dev_step.emplace(*this, dev_stats_for(M, verify));
            struct LookaheadScope {
                bool& ready;
                ~LookaheadScope() { ready = false; }
            } lookahead_scope{next_prefill_ready_};
            start_engram(tokens, M);  // NVMe reads for both modules overlap the embedding and blocks 0 / 0-13
            if (wide_slots_ == 1 && engram_lookahead_ && !verify && next_prefill_tokens_ && next_prefill_M_ > 0) {
                engram_hist->peek_batch(next_prefill_tokens_, nullptr, size_t(next_prefill_M_), next_engram_rows_);
                for (size_t e = 0; e < 2; ++e) {
                    auto& rows = next_module_rows_[e];
                    rows.resize(size_t(next_prefill_M_) * kEngramCols);
                    for (int m = 0; m < next_prefill_M_; ++m)
                        std::copy_n(next_engram_rows_.data() + (size_t(m) * 2 + e) * kEngramCols, kEngramCols,
                                    rows.data() + size_t(m) * kEngramCols);
                }
                next_prefill_ready_ = true;
            }
            if (wide_step_active_) {
                for (int r = 0; r < n_ranks_; ++r) {
                    set_wide_positions(devs[r].q, ranks[r].tree_pos_dev, wide_row_pos_, M);
                    ranks[r].rope_cs_ready[0] = ranks[r].rope_cs_ready[1] = false;
                }
            } else if (verify_tree_active_) {
                for (int r = 0; r < n_ranks_; ++r)
                    dsv41_attn::set_tree_positions(devs[size_t(r)].q, ranks[size_t(r)].tree_pos_dev, pos0,
                                                   verify_tree_mask_);
            }
            embed(tokens, M);
            bool attn_collapsed = false, attn_mixed = false;
            float* direct_streams = nullptr;
            // A wide step runs every block. So does WC, unless prefill_slot_chunk set cone_width_ from a future-token
            // hint (#641); slot_cone_dirty_ then keeps decodes and snapshots off the slot until its rings are complete.
            const int n_blocks = wide_step_active_ ? kLayers : cone_blocks(M, head_rows, verify);
            const bool post_only_at_cut = cone_post_only_candidate(
                row_cone_post_only_, ep6_fast_ && !speed_mode_ && use_row_cone(),
                M, n_blocks, head_rows, tap_rows_, verify);
            for (int il = 0; il < n_blocks; ++il) {
                // The cut block still commits its post streams; only its dead next-attention scratch may be skipped.
                const bool allow_next_attn_fusion = !post_only_at_cut || il + 1 < n_blocks;
                attn_collapsed = run_block(blocks[size_t(il)], M, pos0, attn_collapsed, allow_next_attn_fusion,
                                           attn_mixed, il + 1 < n_blocks ? blocks[size_t(il + 1)].owner : -1,
                                           direct_streams);
            }
            cone_skipped_blocks_ += uint64_t(kLayers - n_blocks);
            cone_skipped_rows_ += uint64_t(kLayers - n_blocks) * uint64_t(M);
            if (head_rows) head(M, head_rows);
            if (!verify && tap_rows_ > 0)
                dspark->inject_taps(taps[0], taps[1], taps[2], pos0 + tap_first_, tap_rows_);
            if (dev_step) dev_step->submit_end();
            for (auto& d : devs) d.q.wait_and_throw();
            if (dev_step) dev_step->stop();
            if (ep_comm) ep_comm->on_all_queues_synced_check_health();
            if (dev_step) dev_step->commit();
            if (serial_trace_) record_serial_rows(pos0, M, head_rows, verify);
            if (block_profile_) {
                ++bp_.forward_calls;
                bp_.tokens += M; // processed rows, including rejected verification rows
            }
        } catch (...) {
            fail_closed(hist0);
            throw;
        }
        verify_rows_ = 0;
    }

    void commit_inputs(const int32_t* tokens, int M, double t0) {
        lookup_hist_.insert(lookup_hist_.end(), tokens, tokens + M);
        hc.on_tokens(1, tokens, M);
        cur_pos += M;
        ++n_chunks;
        if (block_profile_) ++bp_.chunks;
        n_tokens += uint64_t(M);
        forward_s += now_s() - t0;
    }

    // Keep verify rows [0, n_keep): roll back what rows n_keep .. M - 1 wrote, inject the kept taps into the drafter.
    void commit_verified(const int32_t* tokens, int pos0, size_t hist0, int M, int n_keep, double t0) {
        using namespace dsv41_graph_detail;
        try {
            if (n_keep < 1 || n_keep > M) throw std::logic_error("DeepSeek41: invalid verify commit");
            if (n_keep < M) {
                for (const Block& b : blocks) copy_window_rows(b, pos0, n_keep, M, false);
                // A kept prefix ending on an odd count leaves its last row pending for the next ratio-2 pair; an even
                // one leaves no pending row the next chunk reads.
                if ((pos0 + n_keep) % 2)
                    for (const Block& b : blocks) {
                        if (!b.kv_source || b.ratio != 2) continue;
                        auto& q = devs[size_t(b.owner)].q;
                        const auto& src = sources[size_t(b.il)];
                        const size_t row = size_t(n_keep - 1) * kHeadDim, bytes = size_t(kHeadDim) * sizeof(float);
                        q.memcpy(src.pending_kv, comp_save_kv[size_t(b.il)] + row, bytes);
                        q.memcpy(src.pending_gate, comp_save_gate[size_t(b.il)] + row, bytes);
                    }
                engram_hist->rewind_to(hist0 + size_t(n_keep));
            }
            // inject_taps is DSpark's accepted-prefix update, including when draft_block was bypassed.
            if (dspark) dspark->inject_taps(taps[0], taps[1], taps[2], pos0, n_keep);
            for (auto& d : devs) d.q.wait_and_throw();
        } catch (...) {
            fail_closed(hist0);
            throw;
        }
        cur_pos = pos0;
        commit_inputs(tokens, n_keep, t0);
    }

    // Keep root-anchored verify tree nodes acc_nodes[0..n_keep): commit window & compressed KV rows along the path,
    // rewind/commit Engram tree history, gather kept DSpark taps on rank 5, and advance sequence state.
    void commit_verified_tree(const dsv41_dspark::DsparkTreeProposal& tree, const dsv41_attn::Dsv41TreeMask& mask,
                              int pos0, size_t hist0, const int* acc_nodes, int n_keep, double t0) {
        using namespace dsv41_graph_detail;
        std::array<int32_t, kVerifyMax> kept_inputs{};
        try {
            if (n_keep < 1 || n_keep > tree.M || n_keep > kVerifyMax)
                throw std::logic_error("DeepSeek41: invalid verify tree commit");
            for (int k = 0; k < n_keep; ++k) kept_inputs[size_t(k)] = tree.tok[acc_nodes[k]];
            for (const Block& b : blocks) {
                auto& q = devs[size_t(b.owner)].q;
                dsv41_attn::commit_window_tree_path(
                    q, windows[size_t(b.il)], tree_win_f16[size_t(b.il)], mask, acc_nodes, n_keep, pos0);
                if (!b.kv_source) continue;
                const float* skv = b.ratio == 2 ? comp_save_kv[size_t(b.il)] : nullptr;
                const float* sg = b.ratio == 2 ? comp_save_gate[size_t(b.il)] : nullptr;
                const auto cr = dsv41_attn::commit_compressed_tree_path(
                    q, sources[size_t(b.il)], tree_comp_[size_t(b.il)], skv, sg, mask, acc_nodes, n_keep, pos0);
                if (b.cand_source && cr.num_rows > 0) {
                    mirror_source20(sources[size_t(b.il)].view(), mirror_rows_for_slot(0), cr.first_row, cr.num_rows,
                                    nullptr, 0);
                }
            }
            engram_hist->commit_tree_path(acc_nodes, size_t(n_keep));
            if (dspark) {
                bool identity = true;
                for (int k = 0; k < n_keep; ++k) identity = identity && (acc_nodes[k] == k);
                if (identity) {
                    dspark->inject_taps(taps[0], taps[1], taps[2], pos0, n_keep);
                } else {
                    auto& q = devs[size_t(head_rank_)].q;
                    const size_t bytes = size_t(kEmbd) * sizeof(float);
                    for (int t = 0; t < 3; ++t)
                        for (int k = 0; k < n_keep; ++k)
                            q.memcpy(tree_taps_[size_t(t)] + size_t(k) * kEmbd,
                                     taps[size_t(t)] + size_t(acc_nodes[k]) * kEmbd, bytes);
                    dspark->inject_taps(tree_taps_[0], tree_taps_[1], tree_taps_[2], pos0, n_keep);
                }
            }
            for (auto& d : devs) d.q.wait_and_throw();
        } catch (...) {
            fail_closed(hist0);
            throw;
        }
        if (tree.below_sibling(acc_nodes[n_keep - 1])) ++dice_child_wins_;
        cur_pos = pos0;
        commit_inputs(kept_inputs.data(), n_keep, t0);
    }

    static bool is_stop(int32_t token, const std::vector<int32_t>* stops) {
        return stops && std::find(stops->begin(), stops->end(), token) != stops->end();
    }

public:
    int32_t forward_chunk(const int32_t* tokens, int M, bool compute_logits) override {
        if (json_engine_ && json_engine_->stopped()) return -1;
        check_chunk(tokens, M);
        const double t0 = now_s();
        const int pos0 = cur_pos;
        run_forward(tokens, M, compute_logits ? 1 : 0, false);
        commit_inputs(tokens, M, t0);
        if (trace)
            std::fprintf(stderr, "[DeepSeek41] chunk pos=%d M=%d %.1f ms | Engram wait %.3f / %.3f ms total\n", pos0, M,
                         (now_s() - t0) * 1e3, double(engram_wait_ns[0]) * 1e-6, double(engram_wait_ns[1]) * 1e-6);
        // The state already includes this chunk; a JSON dead end below leaves it consistent.
        return compute_logits ? select_token(cur_pos - 1) : -1;
    }

    // Verify [cur_tok, drafts] in one exact target pass. Only the anchor and agreeing inputs enter history.
    void decode_step_mtp(int32_t cur_tok, int max_new, std::vector<int32_t>& out_tokens, int* out_drafted,
                         int* out_accepted, const std::vector<int32_t>* stop_ids) override {
        using namespace dsv41_graph_detail;
        const int hr = int(std::size(devs)) - 1;  // Wave-22U: the head is pinned to the last rank
        out_tokens.clear();
        if (out_drafted) *out_drafted = 0;
        if (out_accepted) *out_accepted = 0;
        if (max_new <= 0 || cur_pos >= max_ctx || (json_engine_ && json_engine_->stopped())) return;
        // cap: drafts of a linear verify (and the DSpark spine). A DDTree verify may add siblings up to node_cap.
        const int cap = std::min({mtp_draft_count(), max_new - 1, max_ctx - cur_pos - 1, max_chunk - 1,
                                  kLinearVerifyMax - 1});
        if (cap <= 0) {
            out_tokens.assign(1, forward_chunk(&cur_tok, 1, true));
            return;
        }
        check_chunk(&cur_tok, 1);
        std::array<int32_t, kVerifyMax> batch{};
        batch[0] = cur_tok;
        int nd = (copy_first_ || lookup_draft_k_ > 0)
            ? lookup_.propose(lookup_hist_.data(), int(lookup_hist_.size()), cur_tok, cap, batch.data() + 1) : 0;
        const bool from_dspark = dspark && nd == 0;
        bool overlap_row0 = false;
        dsv41_dspark::DsparkTreeProposal tree;
        bool use_tree_verify = false;
        try {
            // Both the chain and DDTree root start at the committed prefix. Drain
            // before any verify, empty-draft fallback or exception leaves this scope.
            dsv41_engram::DraftPrefetch prefetch;
            if (from_dspark && engram_reader && engram_hist)
                overlap_row0 = prefetch.start(*engram_reader, *engram_hist, cur_tok, draft_overlap_engram_rows_);
            std::optional<DevSpanStep> dev_step;
            if (dev_prof_ && from_dspark) [[unlikely]] dev_step.emplace(*this, dev_draft_);
            if (from_dspark && ddtree_ && !json_active()) {
                // Wave-22E: the spine keeps up to cap drafts; siblings fill the tree up to kVerifyMax nodes (an
                // explicit B70_DSV41_DSPARK_VERIFY_CAP keeps Wave-22D's cap). Accepted tokens stay <= cap + 1.
                const int node_cap = dspark_verify_cap_set_
                    ? dsv41_verify_width::limit_proposals(cap, dspark_verify_cap_)
                    : std::min({kVerifyMax - 1, max_ctx - cur_pos - 1, max_chunk - 1});
                dspark->draft_tree(cur_tok, cap, cur_pos, node_cap, ddtree_branch_, tree, batch.data() + 1, &nd,
                                   ddtree_max_conf_, ddtree_min_conf_, ddtree_min_alt_prob_);
                nd = tree.M - 1;
                ++ddtree_trees_;
                if (!tree.is_chain()) {
                    ++ddtree_branched_;
                    use_tree_verify = true;
                } else if (nd > 0) {
                    std::copy_n(tree.tok + 1, nd, batch.data() + 1);
                }
            } else if (from_dspark) {
                nd = dspark->draft_block(cur_tok, cap, cur_pos, batch.data() + 1);
                nd = dsv41_verify_width::limit_proposals(nd, dspark_verify_cap_);
            }
            if (dev_step) {
                dev_step->submit_end();
                for (auto& d : devs) d.q.wait_and_throw();   // the drafter drains only some of them
                dev_step->stop();
                dev_step->commit();
            }
        } catch (...) {
            // The drafter writes no ring and the target state is untouched: drain queues and clear any
            // failed GPU-route state so subsequent calls or reset() remain unblocked.
            for (auto& d : devs) {
                try { d.q.wait(); } catch (...) {}
            }
            if (ep_comm) {
                try { ep_comm->reset_gpu_route_state(); } catch (...) {}
            }
            if (engram_reader) {
                try { engram_reader->invalidate_pending(); } catch (...) {}
            }
            engram_gen = {};
            throw;
        }
        if (nd <= 0) {
            if (from_dspark) ++spec_empty;
            out_tokens.assign(1, forward_chunk(&cur_tok, 1, true));
            return;
        }
        if (use_tree_verify) {
            const int M = tree.M;
            const auto mask = tree.mask();
            try {
                check_chunk(tree.tok, M);
            } catch (...) {
                if (overlap_row0 && engram_reader) engram_reader->invalidate_pending();
                throw;
            }
            const double t0 = now_s();
            const int pos0 = cur_pos;
            const size_t hist0 = engram_hist->commit_pos();
            {
                struct TreeVerifyGuard {
                    bool& active;
                    ~TreeVerifyGuard() { active = false; }
                } tree_guard{verify_tree_active_};
                verify_tree_proposal_ = tree;
                verify_tree_mask_ = mask;
                verify_tree_active_ = true;
                run_forward(tree.tok, M, M, true);
            }
            std::array<int, kVerifyMax> acc_nodes{};
            std::array<int32_t, kVerifyMax> acc_tokens{};
            int n_keep = 0;
            try {
                if (!logits_selection_active()) {
                    std::array<int32_t, kVerifyMax> sampled{};
                    read_tokens(hr, sampled.data(), ranks[size_t(hr)].argmax, M);
                    n_keep = dsv41_dspark::walk_dspark_tree(
                        tree, [&](int u) { return sampled[size_t(u)]; },
                        [&](int32_t tok) { return is_stop(tok, stop_ids); },
                        acc_nodes.data(), acc_tokens.data());
                } else {
                    struct RestoreHistory {
                        std::vector<int32_t>& hist;
                        size_t size;
                        ~RestoreHistory() { hist.resize(size); }
                    } restore{sampling_history, sampling_history.size()};
                    n_keep = dsv41_dspark::walk_dspark_tree(
                        tree,
                        [&](int u) {
                            const int32_t tok = sample_row(u, pos0 + int(mask.depth[u]), nullptr);
                            if (sampling_.has_rep() && !is_stop(tok, stop_ids)) sampling_history.push_back(tok);
                            return tok;
                        },
                        [&](int32_t tok) { return is_stop(tok, stop_ids); },
                        acc_nodes.data(), acc_tokens.data());
                }
            } catch (...) {
                fail_closed(hist0);
                throw;
            }
            const int accepted = n_keep - 1;
            bool branch_won = false;
            for (int k = 1; k <= accepted; ++k) branch_won = branch_won || (tree.tok[acc_nodes[size_t(k)]] != batch[size_t(k)]);
            if (branch_won) ++ddtree_branch_wins_;
            commit_verified_tree(tree, mask, pos0, hist0, acc_nodes.data(), n_keep, t0);
            out_tokens.assign(acc_tokens.begin(), acc_tokens.begin() + n_keep);
            ++spec_steps;
            spec_drafted += uint64_t(nd);
            spec_accepted += uint64_t(accepted);
            // A path through a sibling's child can be longer than a short spine; the per-depth counts cover the spine.
            dspark->observe_accepted(tree.n_spine, std::min(accepted, tree.n_spine));
            spec_tokens += uint64_t(n_keep);
            spec_verify_s += now_s() - t0;
            if (trace)
                std::fprintf(stderr, "[DeepSeek41] verify(tree) pos=%d M=%d accepted=%d %.1f ms\n", pos0, M,
                             accepted, (now_s() - t0) * 1e3);
            if (out_drafted) *out_drafted = nd;
            if (out_accepted) *out_accepted = accepted;
            return;
        }
        JsonVerifyPlan plan;
        if (json_active()) {
            plan = json_verify_plan(batch.data(), nd + 1);
            if (!plan.rows()) {
                if (overlap_row0 && engram_reader) engram_reader->invalidate_pending();
                return;
            }
            nd = plan.rows() - 1;
        }
        const int M = nd + 1;
        try {
            check_chunk(batch.data(), M);
        } catch (...) {
            if (overlap_row0 && engram_reader) engram_reader->invalidate_pending();
            throw;
        }
        const double t0 = now_s();
        const int pos0 = cur_pos;
        const size_t hist0 = engram_hist->commit_pos();
        run_forward(batch.data(), M, M, true);

        std::array<int32_t, kVerifyMax> sampled{};
        int row = 0;
        try {
            if (!logits_selection_active()) {
                read_tokens(hr, sampled.data(), ranks[size_t(hr)].argmax, M);
            } else {
                // UniversalEngine recorded cur_tok and appends the accepted drafts on return: rows after the first see
                // their accepted ancestors only for the length of this loop.
                struct RestoreHistory {
                    std::vector<int32_t>& hist;
                    size_t size;
                    ~RestoreHistory() { hist.resize(size); }
                } restore{sampling_history, sampling_history.size()};
                for (row = 0; row < M; ++row) {
                    sampled[size_t(row)] = sample_row(row, pos0 + row, json_active() ? &plan : nullptr);
                    if (row + 1 == M || sampled[size_t(row)] != batch[size_t(row) + 1] ||
                        is_stop(sampled[size_t(row)], stop_ids))
                        break;
                    if (sampling_.has_rep()) sampling_history.push_back(batch[size_t(row) + 1]);
                }
            }
        } catch (const sampler::JsonDeadEnd&) {
            // Rows 0 .. row are genuine (each matched the previous row's pick): keep them, as forward_chunk keeps a
            // chunk whose selection dead-ends, then report.
            const int kept = std::min(row, M - 1) + 1;
            commit_verified(batch.data(), pos0, hist0, M, kept, t0);
            throw;
        } catch (...) {
            fail_closed(hist0);
            throw;
        }
        int accepted = 0;
        while (accepted < nd && !is_stop(sampled[size_t(accepted)], stop_ids) &&
               sampled[size_t(accepted)] == batch[size_t(accepted) + 1])
            ++accepted;
        commit_verified(batch.data(), pos0, hist0, M, accepted + 1, t0);
        out_tokens.assign(sampled.begin(), sampled.begin() + accepted + 1);
        // DSpark confidence and verifier-cap statistics describe only its own proposals.
        if (from_dspark) {
            ++spec_steps;
            spec_drafted += uint64_t(nd);
            spec_accepted += uint64_t(accepted);
            dspark->observe_accepted(nd, accepted);
            spec_tokens += uint64_t(accepted + 1);
            spec_verify_s += now_s() - t0;
        }
        if (trace)
            std::fprintf(stderr, "[DeepSeek41] verify pos=%d M=%d accepted=%d %.1f ms\n", pos0, M, accepted,
                         (now_s() - t0) * 1e3);
        if (out_drafted) *out_drafted = nd;
        if (out_accepted) *out_accepted = accepted;
    }

private:
    void begin_reset() {
        print_block_profile();
        bp_ = {};
        if (!dense_layout_valid_)
            throw std::runtime_error("DeepSeek41: dense-projection layout is unknown after a failed XMX repack; "
                                     "restart the engine");
        if (!moe_layout_valid_)
            throw std::runtime_error("DeepSeek41: routed-expert layout is unknown after a failed XMX repack; "
                                     "restart the engine");
        // Fail closed until every cache is cleared or restored.
        state_valid = false;
        hc.invalidate();
        for (auto& d : devs) d.q.wait_and_throw();
        // Wave-22V: drain the staging copies. Probation slots stay resident across sequences; their hit counts
        // halve, so the next prompt's traffic takes over quickly.
        for (auto& off : offload_) {
            if (off.bcs_q) off.bcs_q->wait_and_throw();
#if defined(B70_DSV41_HAS_EXPERT_TIER)
            if (off.active)
                for (auto& lfu : off.lfu)
                    if (lfu) lfu->decay_half();
#endif
        }
        engram_reader->invalidate_pending();
        engram_hist->reset();
        lookup_.clear();
        lookup_hist_.clear();
        engram_gen = {};
    }

    void finish_reset() {
        last_lcp_snapshot_len_ = 0;
        hc.last_prompt_snapshot_len = 0;
        hc_width_ = 0;
        for (auto& d : devs) d.q.wait_and_throw();
        for (size_t ri = 0; ri < devs.size() && ri < ranks.size(); ++ri)
            if (ranks[ri].router_done) devs[ri].q.memset(ranks[ri].router_done, 0, 16 * sizeof(uint32_t)).wait();
        if (ep_comm) ep_comm->reset_gpu_route_state();
        k_sel.fill(0);
        last_k_blk = 0;
        last_commit20 = {};
        verify_rows_ = tap_first_ = tap_rows_ = 0;
        verify_tree_active_ = false;
    }

    void clear_slot_history(int slot) {
        slot_engram_hist_[slot]->reset();
        slot_pos_[slot] = 0;
        slot_cone_dirty_[slot] = 0;   // resets and prefix restores both rewrite every window ring
        slot_cone_end_[slot] = 0;
        slot_token_history_[slot].clear();
    }

    void clear_slot_lcp(int slot) noexcept {
        slot_lcp_target_[slot] = 0;
        slot_lcp_saved_[slot] = 0;
        slot_lcp_armed_[slot] = false;
    }

    void reset_single_slot(int slot, bool wait = true) {
        clear_slot_history(slot);
        slot_hc_width_[slot] = 0;
        slot_hc_short_[slot] = 0;
        for (const Block& b : blocks) {
            auto& q = devs[b.owner].q;
            slot_windows_[slot][b.il].reset(q);
            if (b.kv_source) slot_sources_[slot][b.il].reset(q);
        }
        for (size_t i = 0; i < mirror_ranks_.size(); ++i)
            slot_mirrors_[slot][i].reset(devs[mirror_ranks_[i]].q);
        if (wait)
            for (auto& d : devs) d.q.wait_and_throw();
    }

    void reset_slot_for_restore(int slot, int pos) {
        using namespace dsv41_graph_detail;
        const double t0 = hc_profile_ ? now_s() : 0.0;
        if (hc_profile_) hc_prof_cleared_bytes_ = 0;
        if (!fast_restore_reset_ || pos <= 0 || pos > max_ctx) {
            if (wide_slots_ == 1) clear_all_caches();
            else reset_single_slot(slot);
            if (hc_profile_) {
                for (const auto& rk : ranks) hc_prof_cleared_bytes_ += rk.extra_vram / size_t(wide_slots_);
                if (dspark)
                    hc_prof_cleared_bytes_ += size_t(DeepSeek41DsparkDrafter::kStages) *
                                              DeepSeek41DsparkDrafter::kInjectMax * kHeadDim * sizeof(sycl::half);
            }
        } else {
            if (wide_slots_ == 1) begin_reset();
            else clear_slot_history(slot);
            // Every window and DSpark ring is restored in full, including the unused slots.
            auto clear_tail = [&](int rank, const dsv41_attn::CompressedSourceCache& src, int ratio) {
                const size_t bytes = clear_restore_tail(devs[size_t(rank)].q, src, pos, ratio);
                if (hc_profile_) hc_prof_cleared_bytes_ += bytes;
            };
            for (const Block& b : blocks)
                if (b.kv_source) clear_tail(b.owner, slot_sources_[slot][b.il], b.ratio);
            for (size_t i = 0; i < mirror_ranks_.size(); ++i)
                clear_tail(mirror_ranks_[i], slot_mirrors_[slot][i], blocks[size_t(kCandSource)].ratio);
            if (wide_slots_ == 1) {
                finish_reset();
            } else {
                for (auto& d : devs) d.q.wait_and_throw();
            }
        }
        // Both paths stay invalid until every rank has drained and Engram history has been rebuilt.
        if (hc_profile_) hc_prof_reset_ms_ = (now_s() - t0) * 1e3;
    }

    void clear_all_caches() {
        begin_reset();
        for (int s = 0; s < wide_slots_; ++s) {
            reset_single_slot(s, false);
            clear_slot_lcp(s);
        }
        if (dspark) dspark->reset(devs[size_t(head_rank_)].q);
        finish_reset();
    }

    void validate_wide_state() const {
        if (!dense_layout_valid_ || !moe_layout_valid_ || !state_valid)
            throw std::invalid_argument("DeepSeek41: invalid layout or wide sequence state");
        if (wide_slots_ <= 1 || json_active())
            throw std::invalid_argument("DeepSeek41: wide requests require multiple slots and no JSON schema");
    }

    void validate_slot_tokens(int slot, const int32_t* tokens, int n) const {
        validate_wide_state();
        if (slot < 0 || slot >= wide_slots_ || !tokens || n <= 0 || n > max_ctx)
            throw std::invalid_argument("DeepSeek41: invalid slot or token span");
        for (int i = 0; i < n; ++i)
            if (tokens[i] < 0 || tokens[i] >= dsv41_graph_detail::kVocab)
                throw std::out_of_range("DeepSeek41: token outside vocabulary");
    }

    bool wide_host_cache_active() const noexcept {
        return wide_slots_ > 1 && wide_host_cache_on_ && hc.cache.enabled() && !serial_trace_;
    }

    struct SlotGuard {
        DeepSeek41Graph& g;
        int previous, width, planned;
        SlotGuard(DeepSeek41Graph& graph, int slot)
            : g(graph), previous(g.active_slot_), width(g.cone_width_), planned(g.cone_planned_blocks_) {
            g.active_slot_ = slot;
            g.cone_width_ = 0;
            g.cone_planned_blocks_ = 0;
        }
        ~SlotGuard() {
            g.active_slot_ = previous;
            g.cone_width_ = width;
            g.cone_planned_blocks_ = planned;
            g.prefill_future_tokens_ = 0;
        }
    };

public:
    bool supports_wide_prefix_cache() const noexcept { return wide_host_cache_active(); }

    bool restore_wide_slot_prefix(int slot, const int32_t* tokens, int n, int lcp_hint,
                                  int& out_restored, int& out_lcp_target) {
        if (!wide_host_cache_active()) return false;
        if (n < 2 || lcp_hint < 0) throw std::invalid_argument("DeepSeek41: invalid wide prefix request");
        validate_slot_tokens(slot, tokens, n);
        check_cache_speed_delta();
        int restored = 0;
        // WR always leaves at least one input to evaluate, including for an exact greedy hit.
        if (const auto* hit = hc.cache.find_longest_prefix(hc_key(), tokens, size_t(n - 1), true, true)) {
            restored = int(hit->tokens.size());
            state_valid = false;
            reset_slot_for_restore(slot, restored);
            hc_copy_ranks_slot(slot, *hit, restored, true, hc_prof_restore_timings_);
            slot_engram_hist_[slot]->restore_text_prefix(tokens, size_t(restored));
            slot_token_history_[slot].assign(tokens, tokens + restored);
            slot_pos_[slot] = restored;
            slot_hc_width_[slot] = effective_prefill_chunk();
            slot_hc_short_[slot] = uint8_t(restored > 0 && (restored % effective_prefill_chunk()) != 0);
            state_valid = true;
        } else if (slot_cone_dirty_[slot]) {
            // Cancelled wide cone prefill left stale window rings on this slot; a WR miss starts
            // a fresh request (restored=0), so reset the abandoned slot instead of throwing and
            // failing other active requests sharing the wide server (WR requires wide_slots_ > 1).
            state_valid = false;
            reset_single_slot(slot);
            state_valid = true;
        }
        const bool lcp_on = host_cache_lcp_enabled();
        const size_t minimum = hc.cache.min_tokens();
        const size_t planned = prefix_lcp_.plan_checkpoint(tokens, size_t(n), size_t(restored), minimum, lcp_on);
        const int target = int(dsv41_graph_detail::dsv41_wide_lcp_target(
            planned, size_t(restored), size_t(n), minimum, lcp_hint, max_ctx, lcp_on));
        if (lcp_on) prefix_lcp_.record(tokens, size_t(n));
        slot_lcp_target_[slot] = target;
        slot_lcp_saved_[slot] = size_t(restored);
        slot_lcp_armed_[slot] = true;
        out_restored = restored;
        out_lcp_target = target;
        return true;
    }

    int32_t prefill_slot_chunk(int slot, int pos0, const int32_t* tokens, int M, bool compute_logits) override {
        using namespace dsv41_graph_detail;
        const int hint = std::exchange(prefill_future_tokens_, 0);   // one request only, also when a check throws
        if (pos0 < 0 || M > max_ctx - pos0)
            throw std::invalid_argument("DeepSeek41: slot prefill exceeds context");
        validate_slot_tokens(slot, tokens, M);
        if (pos0 != 0 && pos0 != slot_pos_[slot])
            throw std::invalid_argument("DeepSeek41: non-contiguous slot prefill");
        const bool row_cone = use_row_cone() || (balanced_mode_ && bal_row_cone_ready());   // needs no 127-row passes
        const int64_t future = dsv41_wide_cone_future(
            wide_cone_ && causal_cone_prefill_ ? hint : 0, pos0, M, effective_prefill_chunk(), max_ctx, compute_logits,
            row_cone, pos0 != 0 && slot_cone_dirty_[slot], slot_cone_end_[slot]);

        SlotGuard guard(*this, slot);
        const ProfPrefillScope prof_scope(prof_prefill_);
        if (pos0 == 0) {
            if (dsv41_should_clear_slot_lcp_on_pos0(slot_lcp_armed_[slot], slot_lcp_saved_[slot]))
                clear_slot_lcp(slot);
            state_valid = false;
            reset_single_slot(slot);
            slot_hc_width_[slot] = 0;
            slot_hc_short_[slot] = 0;
            state_valid = true;
        }
        slot_lcp_armed_[slot] = false;
        int32_t last_tok = -1;
        auto& history = slot_token_history_[slot];
        for (int done = 0; done < M;) {
            const int cap = effective_prefill_chunk();
            const int rows = dsv41_wide_cone_rows(M - done, cap, future > 0 && !row_cone);
            if (slot_hc_short_[slot]) slot_hc_width_[slot] = kMixedWidth;
            else if (slot_hc_width_[slot] == 0) slot_hc_width_[slot] = cap;
            else if (slot_hc_width_[slot] != cap) slot_hc_width_[slot] = kMixedWidth;
            if (rows < cap) slot_hc_short_[slot] = 1;
            const bool want = compute_logits && done + rows == M;
            const int end = slot_pos_[slot] + rows;
            const int64_t rem = dsv41_wide_cone_rem(int64_t(pos0) + M + future, end, slot_lcp_target_[slot]);
            const bool cone = future > 0 && rem > 0;
            cone_width_ = cone ? rows : 0;   // 0 runs all 40 blocks
            cone_planned_blocks_ = cone ? causal_cone_blocks(rem, cap) : 0;   // chunk cone; a row cone counts rows
            prefill_future_tokens_ = cone ? int(rem) : 0;
            const uint64_t skipped = cone_skipped_blocks_;
            const double t0 = now_s();
            run_forward(tokens + done, rows, want ? 1 : 0, false);
            state_valid = false;
            if (cone_skipped_blocks_ != skipped) {
                slot_cone_dirty_[slot] = 1;
                slot_cone_end_[slot] = std::max(slot_cone_end_[slot], int(end + rem));
            } else if (rem == 0) {
                slot_cone_dirty_[slot] = 0;
                slot_cone_end_[slot] = 0;
            }
            history.insert(history.end(), tokens + done, tokens + done + rows);
            slot_pos_[slot] += rows;
            state_valid = true;
            ++n_chunks;
            if (block_profile_) ++bp_.chunks;
            n_tokens += uint64_t(rows);
            forward_s += now_s() - t0;
            done += rows;
            if (want) {
                try {
                    last_tok = select_token_slot(slot, slot_pos_[slot] - 1);
                } catch (...) {
                    fail_closed(slot_engram_hist_[slot]->commit_pos());
                    throw;
                }
            }
        }
        if (wide_host_cache_active()) {
            const int target = slot_lcp_target_[slot];
            const bool save_final = compute_logits && !logits_selection_active();
            if (target > 0 && slot_pos_[slot] >= target) {
                if (slot_pos_[slot] == target && !save_final && dsv41_save_slot_snapshot(slot, -1, 0))
                    slot_lcp_saved_[slot] = size_t(target);
                slot_lcp_target_[slot] = 0;
                slot_lcp_armed_[slot] = false;
            }
            if (save_final && dsv41_save_slot_snapshot(slot, last_tok, slot_lcp_saved_[slot]) &&
                target > 0 && slot_pos_[slot] == target)
                slot_lcp_saved_[slot] = size_t(target);
        }
        return last_tok;
    }

    void forward_wide_batch(const int32_t* tokens, const int32_t* slots, const int32_t* pos_arr,
                            int B, int32_t* out_tokens) override {
        forward_wide_batch_masked(tokens, slots, pos_arr, B, nullptr, out_tokens);
    }

    void forward_wide_batch_masked(const int32_t* tokens, const int32_t* slots, const int32_t* pos_arr,
                                   int B, const uint8_t* needs_logits, int32_t* out_tokens) override {
        using namespace dsv41_graph_detail;
        validate_wide_state();
        if (!out_tokens) throw std::invalid_argument("DeepSeek41: missing wide output buffer");
        const auto error = dsv41_wide_args_error(wide_slots_, tokens, slots, pos_arr, B, slot_pos_, max_ctx, kVocab);
        if (!error.empty()) throw std::invalid_argument(error);
        for (int m = 0; m < B; ++m)
            if (pos_arr[m] != 0 && slot_cone_dirty_[slots[m]])
                throw std::invalid_argument("DeepSeek41: slot " + std::to_string(slots[m]) +
                                            " needs its final WC (future_tokens 0) before a decode");
        const bool any_needed = !needs_logits ||
            std::any_of(needs_logits, needs_logits + B, [](uint8_t v) { return v != 0; });
        const int head_rows = any_needed ? B : 0;

        for (int m = 0; m < B; ++m) {
            if (pos_arr[m] != 0) continue;
            state_valid = false;
            reset_single_slot(slots[m], false);
            clear_slot_lcp(slots[m]);
        }
        if (!state_valid) {
            for (auto& d : devs) d.q.wait_and_throw();
            state_valid = true;
        }

        WideStepGuard guard(*this, slots, pos_arr, B);
        const double t0 = now_s();
        run_forward(tokens, B, head_rows, false);
        // Stage picks until the entire batch commits. The caller may reuse its input buffer for outputs.
        std::array<int32_t, kMaxWideSlots> picks;
        try {
            if (!any_needed) {
                std::fill_n(picks.data(), B, -1);
            } else if (!logits_selection_active()) {
                read_tokens(head_rank_, picks.data(), ranks[head_rank_].argmax, B);
                if (needs_logits)
                    for (int m = 0; m < B; ++m)
                        if (!needs_logits[m]) picks[m] = -1;
            } else {
                for (int m = 0; m < B; ++m)
                    picks[m] = needs_logits && !needs_logits[m] ? -1 :
                               sample_row_slot(m, pos_arr[m], slots[m], tokens[m]);
            }
            for (int m = 0; m < B; ++m)
                slot_token_history_[slots[m]].reserve(slot_token_history_[slots[m]].size() + 1);
            for (int m = 0; m < B; ++m) {
                slot_token_history_[slots[m]].push_back(tokens[m]);
                slot_pos_[slots[m]] = pos_arr[m] + 1;
                slot_hc_width_[slots[m]] = kMixedWidth;
                slot_hc_short_[slots[m]] = 1;
            }
        } catch (...) {
            fail_closed(0);
            throw;
        }
        ++n_chunks;
        if (block_profile_) ++bp_.chunks;
        n_tokens += uint64_t(B);
        forward_s += now_s() - t0;
        std::copy_n(picks.data(), B, out_tokens);
    }

    void reset() override {
        clear_next_qkv_i8();
        clear_all_caches();
        prefill_future_tokens_ = 0;
        cur_pos = 0;
        state_valid = moe_layout_valid_ && dense_layout_valid_ && f32_shadows_valid_;
        hc.on_reset();
    }

    void set_prefill_future_tokens(int n_future_tokens) override { prefill_future_tokens_ = std::max(0, n_future_tokens); }
    void set_prof_prefill(bool on) noexcept override { prof_prefill_ = on; }
    int mtp_draft_count() const override { return dspark ? dspark_k_ : lookup_draft_k_; }
    const char* spec_kind() const override { return dspark ? "dspark" : (lookup_draft_k_ ? "lookup" : "none"); }
    bool supports_wide_batch() const override { return true; }
    int max_wide_slots() const override { return wide_slots_; }
    bool supports_wide_mask() const override { return wide_slots_ > 1; }
    bool supports_slot_prefill() const noexcept override { return wide_slots_ > 1; }
    bool supports_prompt_lookup() const override {
        // The host-only lookup fixture extracts this method into its single-sequence graph.
#ifndef B70_SHARED_HOST_ONLY
        if (wide_slots_ != 1) return false;
#endif
        return !dspark && !serial_trace_;
    }
    bool set_runtime_option(const std::string& key, int val) override {
        if ((key != "lookup" && key != "prompt_lookup") || val < 0 || val >= dsv41_graph_detail::kLinearVerifyMax)
            return false;
        if (!supports_prompt_lookup()) return val == 0;  // copy-first stays attached to DSpark
        if (val != lookup_draft_k_) {
            lookup_.configure(val, copy_ngram_, max_ctx, copy_bigram_);  // rebuild lazily from the committed prefix
            lookup_draft_k_ = val;
        }
        return true;
    }
    bool supports_sampling() const override { return true; }
    bool supports_json_schema() const override { return true; }
    int current_pos() const override { return cur_pos; }
    int slot_ctx_limit() const override { return max_ctx; }
    // Balanced encodes the width in 10 cache-key bits. A running session can
    // switch mode on reset, so cap direct forward calls and prefill together.
    int forward_capacity() const noexcept {
        if (row_invariant && !balanced_mode_ && cold_offload()) return max_chunk;
        return std::min(max_chunk, dsv41_graph_detail::kDefaultChunk);
    }
    int effective_prefill_chunk() const noexcept {
        return dsv41_graph_detail::prefill_width(prefill_chunk_env_, forward_capacity());
    }
    int max_prefill_chunk() const override { return effective_prefill_chunk(); }
    int active_moe_top_k() const override { return speed_mode_ ? speed_topk_ : cfg.expert_used_count; }
    float active_speed_delta() const override { return speed_mode_ ? speed_delta_ : 0.0f; }
    // UniversalEngine supplies the startup mode just after construction. Later changes require an empty sequence.
    bool set_quality_mode(int mode, int speed_topk, float speed_delta) override {
        if (cur_pos != 0 || !moe_layout_valid_ || !dense_layout_valid_ || !f32_shadows_valid_ ||
            std::any_of(slot_pos_.begin(), slot_pos_.end(), [](int p) { return p != 0; })) return false;
        if (mode != static_cast<int>(QualityMode::Lossless) && mode != static_cast<int>(QualityMode::Balanced) &&
            mode != static_cast<int>(QualityMode::Speed))
            return false;
        const bool want_speed = mode == static_cast<int>(QualityMode::Speed);
        const bool want_bal = want_speed || (mode == static_cast<int>(QualityMode::Balanced));
        if (kv_fp4_ && !want_bal) return false;   // an FP4 cache is lossy
        const int next_topk = (speed_topk >= 0) ? dsv41_speed_cone::speed_topk(speed_topk, dsv41_graph_detail::kTopK)
                                                : speed_topk_;
        const float next_delta = (std::isfinite(speed_delta) && speed_delta >= 0.0f) ? speed_delta : speed_delta_;
        const bool want_dense = want_bal && balanced_dense_dpas_;
        const bool old_moe = moe_xmx_packed_;
        sync_moe_xmx_layout(want_bal && balanced_moe_dpas_);
        try {
            // A VRAM skip keeps the raw projections and still permits Balanced MoE.
            sync_dense_xmx_layout(want_dense);
        } catch (...) {
            // Roll back a clean preflight rejection. A mixed layout already blocks further use.
            if (dense_layout_valid_ && old_moe != moe_xmx_packed_) {
                try {
                    sync_moe_xmx_layout(old_moe);
                } catch (...) {
                    // Even a failed queue drain before rollback leaves MoE inconsistent with balanced_mode_.
                    moe_layout_valid_ = false;
                    state_valid = false;
                    hc.invalidate();
                    last_lcp_snapshot_len_ = 0;
                    hc.last_prompt_snapshot_len = 0;
                    throw;
                }
            }
            throw;
        }
        if (want_bal) {
            build_f32_shadows();
            if (!f32_shadows_valid_) {
                hc.invalidate();
                last_lcp_snapshot_len_ = 0;
                hc.last_prompt_snapshot_len = 0;
                return false;
            }
        } else if (!free_f32_shadows()) {
            hc.invalidate();
            last_lcp_snapshot_len_ = 0;
            hc.last_prompt_snapshot_len = 0;
            return false;
        }
        const int prev_mode = speed_mode_ ? 2 : (balanced_mode_ ? 1 : 0);
        const int next_mode = want_speed ? 2 : (want_bal ? 1 : 0);
        const bool changed = (prev_mode != next_mode) ||
                             (want_speed && (speed_topk_ != next_topk || speed_delta_ != next_delta));
        balanced_mode_ = want_bal;
        speed_mode_ = want_speed;
        speed_topk_ = next_topk;
        speed_delta_ = next_delta;
        if (changed) {
            last_lcp_snapshot_len_ = 0;
            hc.last_prompt_snapshot_len = 0;
            for (int s = 0; s < wide_slots_; ++s) clear_slot_lcp(s);
        }
        // Wave-23K: auto DDTree follows the committed mode (Balanced / Speed only); cur_pos == 0 here, so no tree
        // verify is in flight.
        ddtree_ = dsv41_graph_detail::resolve_dsv41_ddtree_enabled(
            ddtree_env_override_ < 0 ? nullptr : (ddtree_env_override_ ? "1" : "0"), offload_active_, balanced_mode_);
        ddtree_dice_ = dsv41_graph_detail::resolve_dsv41_ddtree_enabled(
            ddtree_dice_env_override_ < 0 ? nullptr : (ddtree_dice_env_override_ ? "1" : "0"), offload_active_,
            balanced_mode_);
        // Confidence follows the committed quality mode even when dense packing is disabled or skipped.
        if (dspark) {
            dspark->set_quality_mode(next_mode);
            dspark->set_dice(ddtree_dice_, dice_min_gain_);
            if (changed) {
                const char* mname = want_speed ? "speed" : (want_bal ? "balanced" : "lossless");
                if (want_speed)
                    std::fprintf(stderr, "[DeepSeek41] DSpark mode=%s p_min=%.3f speed_topk=%d speed_delta=%g\n",
                                 mname, double(dspark->effective_p_min()), speed_topk_, double(speed_delta_));
                else
                    std::fprintf(stderr, "[DeepSeek41] DSpark mode=%s p_min=%.3f\n",
                                 mname, double(dspark->effective_p_min()));
            }
        }
        if (ready_ && changed) {
            try {
                log_rank_vram(want_speed ? "mode_speed" : (want_bal ? "mode_balanced" : "mode_lossless"));
            } catch (const std::exception& e) {
                std::fprintf(stderr, "[DeepSeek41] WARN: VRAM log failed after mode switch: %s\n", e.what());
            }
        }
        return true;
    }

    // ---- host prefix cache (B70_HOST_CACHE), hc_glue contract ---------------------------------------------------------
    hc_glue::GraphHostCache hc;

    void set_serve_mode(bool serve) override {
        hc.serve_mode = serve;
        hc.init("DeepSeek41", (wide_slots_ > 1 && wide_host_cache_on_) ? 1 : wide_slots_);
    }
    bool supports_host_prefill() const override { return wide_slots_ == 1; }
    PrefillCacheStats last_prefill_stats() const override { return hc.last; }
    int32_t prefill_tokens(const int32_t* tokens, size_t n, int max_chunk_in) override {
        // dsv41_prefill restores only an entry whose tokens equal tokens[0, pos): hc_after_restore replays the
        // Engram history from them. Cleared on every exit.
        struct RestoreTokens {
            DeepSeek41Graph& g;
            ~RestoreTokens() {
                g.restore_tokens_ptr_ = nullptr;
                g.restore_tokens_n_ = 0;
            }
        } guard{*this};
        restore_tokens_ptr_ = tokens;
        restore_tokens_n_ = n;
        return dsv41_prefill(tokens, n, max_chunk_in, effective_prefill_chunk());
    }
    void finish_request() override {
        if (wide_slots_ > 1) return;
        const size_t prot = last_lcp_snapshot_len_ ? last_lcp_snapshot_len_ : hc.last_prompt_snapshot_len;
        if (hc.active(1)) {
            double finish_keep_ms = 0.0;
            const double t0 = now_s();
            if (dsv41_save_snapshot(-1, prot)) finish_keep_ms = (now_s() - t0) * 1e3;
            hc.report_finish(cur_pos, finish_keep_ms, prot);
        }
    }

    // Prefill tokens[span_begin, span_end) as if span_end were the end of the prompt: the causal cone, the DSpark tap
    // tail and the Engram lookahead all stop at span_end, so the state at span_end equals a standalone prefill of
    // tokens[0, span_end) (all 40 blocks run the last 127+ rows; window and DSpark rings are complete). The caller
    // holds the FutureGuard. Returns the head token of the last chunk when compute_final_logits, else -1.
    int32_t run_prefill_span(const int32_t* tokens, size_t span_begin, size_t span_end, size_t width,
                             bool compute_final_logits) {
        int32_t last_tok = -1;
        if (span_end <= span_begin) return last_tok;
        const ProfPrefillScope prof_scope(prof_prefill_);
        const auto chunks = dsv41_speed_cone::build_causal_cone_chunks(
            int(span_end - span_begin), int(width), causal_cone_prefill_ && use_cone_ramp256());
        for (size_t idx = 0; idx < chunks.size(); ++idx) {
            const auto& c = chunks[idx];
            const size_t off = span_begin + size_t(c.start);
            const size_t chunk = size_t(c.end - c.start);
            const size_t rem = span_end - (off + chunk);  // relative to the span end, bounded by max_ctx
            cone_width_ = c.end - c.start;
            cone_planned_blocks_ = causal_cone_prefill_ ? c.blocks : dsv41_graph_detail::kLayers;
            set_prefill_future_tokens(int(rem));
            // Engram lookahead target: the chunk the next iteration will run (the caller owns tokens).
            next_prefill_tokens_ = (idx + 1 < chunks.size()) ? (tokens + span_begin + chunks[idx + 1].start) : nullptr;
            next_prefill_M_ = (idx + 1 < chunks.size()) ? (chunks[idx + 1].end - chunks[idx + 1].start) : 0;
            last_tok = forward_chunk(tokens + off, int(chunk), compute_final_logits && rem == 0);
        }
        return last_tok;
    }

    void check_cache_speed_delta() {
        if (speed_mode_) {
            if (cached_speed_delta_ && *cached_speed_delta_ != speed_delta_) {
                last_lcp_snapshot_len_ = 0;
                hc.invalidate();
                hc.cache.clear();
            }
            cached_speed_delta_ = speed_delta_;
        }
    }

    // Keep the shared cache's prefix and sampling rules. Only the rank-copy schedule is model-specific.
    int32_t dsv41_prefill(const int32_t* tokens, size_t n, int max_chunk_in, int chunk_cap) {
        if (wide_slots_ > 1) throw std::invalid_argument("DeepSeek41: use WC for multiple slots");
        hc.last = {};
        if (!tokens || n == 0) return -1;
        const bool cur_pos_was_zero = (cur_pos == 0);
        if (cur_pos_was_zero) last_lcp_snapshot_len_ = 0;
        if (cur_pos_was_zero) hc.last_prompt_snapshot_len = 0;
        const size_t prev_prompt_len = hc.last_prompt_snapshot_len;
        hc_glue::PromptProtectGuard prompt_guard{hc.last_prompt_snapshot_len};
        if (n > size_t(std::max(0, max_ctx - cur_pos)))
            throw std::runtime_error("Context limit exceeded (" + std::to_string(max_ctx) + ")");
        const size_t width = size_t(std::clamp(max_chunk_in, 1, chunk_cap));
        const bool sampling = sampling_active() || json_active();
        const size_t lookup_n = sampling ? n - 1 : n;  // recompute the last row with the current sampler/schema
        if (serial_trace_ && hc.active(1))
            throw std::invalid_argument("DeepSeek41: disable prefix caching for complete serial traces");
        if (cur_pos_was_zero) hc_width_ = int(width);
        else if (int(width) != (hc_width_ ? hc_width_ : effective_prefill_chunk())) hc_width_ = kMixedWidth;
        check_cache_speed_delta();
        const bool lcp_on = b70::host_cache_lcp_enabled();
        size_t restored = 0;
        int32_t next_tok = -1;
        if (hc.active(1) && cur_pos == 0 && lookup_n && f32_shadows_valid_) {
            if (const auto* hit = hc.cache.find_longest_prefix(hc_key(), tokens, lookup_n, true, sampling)) {
                const double t0 = now_s();
                try {
                    dsv41_restore_snapshot(*hit);
                } catch (...) {
                    try { reset(); } catch (...) {}
                    throw;
                }
                hc_width_ = int(width);  // finish_reset() inside restore cleared hc_width_
                hc.last.restore_ms = (now_s() - t0) * 1e3;
                restored = hit->tokens.size();
                if (lcp_on && restored > 0) last_lcp_snapshot_len_ = restored;
                if (restored == n) next_tok = hit->next_tok;
            }
        }
        // Wave-25B: checkpoint the longest prefix shared with a recent prompt so the next prompt that shares it
        // restores there. Planned only for a fresh greedy prompt whose history can be saved (a Speed delta change
        // invalidates it); every fresh prompt is recorded (token IDs only) when B70_HOST_CACHE_LCP is enabled.
        const size_t lcp_target = (lcp_on && hc.active(1) && hc.hist_ok && cur_pos_was_zero && !sampling)
            ? prefix_lcp_.plan_checkpoint(tokens, n, restored, hc.cache.min_tokens(), true)
            : 0;
        if (lcp_on && hc.active(1) && cur_pos_was_zero) prefix_lcp_.record(tokens, n);
        size_t saved_lcp = 0;
        size_t commit_len = cur_pos_was_zero ? restored : prev_prompt_len;
        if (restored < n) {
            struct FutureGuard {
                DeepSeek41Graph& g;
                ~FutureGuard() {
                    g.set_prefill_future_tokens(0);
                    g.cone_width_ = 0;
                    g.cone_planned_blocks_ = 0;
                    g.next_prefill_tokens_ = nullptr;
                    g.next_prefill_M_ = 0;
                }
            } guard{*this};
            cone_width_ = int(width);  // Ramp256 steps 512 -> 256 per chunk while preserving contract
            if (lcp_target > restored && lcp_target < n) {
                // Phase 1 ends exactly at lcp_target with full-depth final rows and no head; its snapshot is the
                // state of a standalone tokens[0, lcp_target) prefill. Phase 2 continues from it like a restore.
                (void)run_prefill_span(tokens, restored, lcp_target, width, false);
                const double kt0 = now_s();
                if (dsv41_save_snapshot(-1, 0)) {
                    hc.last.keep_ms += (now_s() - kt0) * 1e3;
                    saved_lcp = lcp_target;
                }
                next_tok = run_prefill_span(tokens, lcp_target, n, width, true);
            } else {
                next_tok = run_prefill_span(tokens, restored, n, width, true);
            }
            // Keep the new checkpoint (or restored prefix set above) resident through the full-prompt save below and
            // finish_request's save. A continuation (cur_pos > 0) keeps its fresh prefill's prefix.
            if (lcp_on && saved_lcp) last_lcp_snapshot_len_ = saved_lcp;
            if (hc.active(1)) {
                const double kt0 = now_s();
                bool already_present = false;
                const bool saved = dsv41_save_snapshot(sampling ? -1 : next_tok, last_lcp_snapshot_len_, &already_present);
                if (saved) hc.last.keep_ms += (now_s() - kt0) * 1e3;
                if (saved || already_present) commit_len = static_cast<size_t>(cur_pos);
            }
        }
        hc.last.restored = restored;
        hc.last.evaluated = n - restored;
        if (!hc_glue::cancel_polled(*this)) prompt_guard.commit(commit_len);
        return next_tok;
    }

    // Chunk width of the live sequence for hc_key: 0 = effective_prefill_chunk(). A narrower request crosses the FP16 /
    // INT8 thresholds, so its snapshots are its own. kMixedWidth (no request has it) marks a sequence of two widths.
    static constexpr int kMixedWidth = 1023;
    int hc_width_ = 0;

    HostCacheKey hc_key() const noexcept {
        HostCacheKey k = hc_glue::make_key(false);
        k.quality_mode = speed_mode_ ? 2 : (balanced_mode_ ? 1 : 0);
        k.bf16_wire = balanced_mode_ && balanced_dense_dpas_ && dense_xmx_packed_ && unsloth_bal_decode_ &&
                      !mla_h64_split_ && q6k_wo_hf_ && mla_fused_q5k_pack_;
        int mla_bits = (balanced_mode_ && balanced_mla_dpas_) ? ((balanced_mla_variant_ & 15) << 2) : 0;
        // Wave-28G: wide steps differ in the last bits (no split-K). Code 10 is reserved in MlaDpasVariant.
        if (use_mla_fast()) mla_bits = 10 << 2;
        const int dspark_bit = (dspark_on() && dspark_xmx_packed_) ? (1 << 6) : 0;
        const int q5k_dec_bit = (balanced_mode_ && balanced_dense_dpas_ && dense_xmx_packed_ &&
                                 fast_q5k_decode_ && !q5k_decode_exact_order_) ? (1 << 7) : 0;
        const int fp16_comb_bit = (balanced_mode_ && moe_xmx_packed_ && ep_fp16_combine_) ? (1 << 8) : 0;
        const int dual_sh_bit = (balanced_mode_ && balanced_dense_dpas_ && dense_xmx_packed_ &&
                                 fast_q5k_decode_ && q5k_dual_shexp_) ? (1 << 9) : 0;
        const int dspark_q8p_bit = (dspark_on() && dspark->q8p_shadow_active()) ? (1 << 10) : 0;
        const int moe_ksplit_bit = (balanced_mode_ && moe_xmx_packed_ && ranks[0].dpas_ws.ksplit) ? (1 << 11) : 0;
        const int moe_m16_all_bit = (balanced_mode_ && moe_xmx_packed_ && ranks[0].dpas_ws.m16_all) ? (1 << 12) : 0;
        const int moe_dec_ksplit_bit = (balanced_mode_ && moe_xmx_packed_ && ranks[0].dpas_ws.dec_ksplit) ? (1 << 13) : 0;
        const int dual_qkv_bit = (balanced_mode_ && balanced_dense_dpas_ && dense_xmx_packed_ &&
                                  fast_q5k_decode_ && q5k_dual_qkv_) ? (1 << 14) : 0;
        const int dual_sh_pf_bit = (balanced_mode_ && balanced_dense_dpas_ && dense_xmx_packed_ &&
                                    fast_q5k_wg1_ && q5k_dual_shexp_pf_) ? (1 << 15) : 0;
        const int moe_w20w_pf_bit = (balanced_mode_ && moe_xmx_packed_ && ranks[0].dpas_ws.w20w_fast_pf) ? (1 << 16) : 0;
        const int topk_dpas_bit = (balanced_mode_ && balanced_topk_dpas_) ? (1 << 17) : 0;
        const int mla_splitk_bit = (balanced_mode_ && balanced_mla_dpas_ && mla_splitk_) ? (1 << 18) : 0;
        const int mla_h64_bit = (balanced_mode_ && balanced_mla_dpas_ && mla_h64_split_) ? (1 << 19) : 0;
        const int moe_gu_nt2_bit = (balanced_mode_ && moe_xmx_packed_ && ranks[0].dpas_ws.w21a_gu_nt2) ? (1 << 20) : 0;
        const int f32_dpas_bit = (balanced_mode_ && f32_dpas_) ? (1 << 21) : 0;
        const int f32_dpas_slm_bit = (balanced_mode_ && f32_dpas_ && f32_dpas_slm_) ? (1 << 22) : 0;
        const int hc_dpas_mix_bit = (balanced_mode_ && fast_hc_ && hc_dpas_mix_) ? (1 << 23) : 0;
        const int mla_qtile_bit = (balanced_mode_ && balanced_mla_dpas_ && mla_fused_q5k_pack_ &&
                                   !mla_h64_split_ && mla_qtile_) ? (1 << 24) : 0;
        k.moe_top_k = static_cast<int>(uint32_t(
                      (moe_xmx_packed_ ? 1 : 0) | (dense_xmx_packed_ ? 2 : 0) | mla_bits | dspark_bit |
                      q5k_dec_bit | fp16_comb_bit | dual_sh_bit | dspark_q8p_bit | moe_ksplit_bit |
                      moe_m16_all_bit | moe_dec_ksplit_bit | dual_qkv_bit | dual_sh_pf_bit | moe_w20w_pf_bit |
                      topk_dpas_bit | mla_splitk_bit | mla_h64_bit | moe_gu_nt2_bit | f32_dpas_bit |
                      f32_dpas_slm_bit | hc_dpas_mix_bit | mla_qtile_bit | (uint32_t(q5k_prefill_v6_ ? 1u : 0u) << 25) |
                      ((balanced_mode_ && q5k_dual_shexp_pf_ && q5k_prefill_v6_ && q5k_dual_sh_v6_) ? (1u << 26) : 0u) |
                      ((balanced_mode_ && balanced_dense_dpas_ && dense_xmx_packed_ && fast_q5k_wg1_ &&
                        q5k_prefill_v6_ && q5k_dual_qkv_v6_) ? (1u << 27) : 0u) |
                      ((balanced_mode_ && balanced_dense_dpas_ && dense_xmx_packed_ && fast_q5k_wg1_ &&
                        q6k_v6_scales_ok_.load(std::memory_order_relaxed) && q6k_prefill_v6_) ? (1u << 28) : 0u) |
                      ((balanced_mode_ && balanced_dense_dpas_ && dense_xmx_packed_ && fast_q5k_wg1_ &&
                        q6k_v6_scales_ok_.load(std::memory_order_relaxed) && q6k_prefill_v6_ && q6k_dual_qkv_v6_) ? (1u << 29) : 0u) |
                      ((balanced_mode_ && balanced_dense_dpas_ && dense_xmx_packed_ && fast_q5k_wg1_ &&
                        q6k_v6_scales_ok_.load(std::memory_order_relaxed) && q6k_prefill_v6_ && q6k_wqb_rope_v6_) ? (1u << 30) : 0u) |
                      ((balanced_mode_ && q8p_mla_pack_ && mla_fused_q5k_pack_) ? (1u << 31) : 0u)));
        // Wave-28B: INT8 and FP16 dense prefill rows differ; no other key bit is free. DeepSeek has no XeBit4 weights.
        if (balanced_mode_) k.xebit4_int8 = q8p_int8_xmx_ && balanced_dense_dpas_ && dense_xmx_packed_;
#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)
        // Wave-28C: the routed experts likewise. DeepSeek has no MTP head, so has_mtp is free.
        k.has_mtp = balanced_mode_ && moe_xmx_packed_ && moe_int8_xmx_ && !offload_any();
        // Wave-28F: IQ2_S on top of it. DeepSeek never reads the Qwen esimd_hc_up switch, so its field is free.
        k.esimd_hc_up = k.has_mtp && moe_iq2s_int8_xmx_;
        // Wave-28E: the DeepSeek KV is always FP16 (make_key(false)), so q8_kv is free.
        k.q8_kv = q6k5k_int8_xmx_ && balanced_mode_ && balanced_dense_dpas_ && dense_xmx_packed_ && !offload_any();
#endif
        k.has_df2 = dspark_on();                         // DSpark rings are part of the snapshot
        k.decode_wire_req = dspark_on() ? dspark_k_ : 0;
        // DSpark uses bits 0..2, Balanced prefill switches bits 4..7, width bits 8..17.
        if (balanced_mode_ && dense_xmx_packed_ && q8p_pf_fast_ && qkv_norm_rope_fuse_) k.decode_wire_req |= 1 << 3;
        if (fast_q5k(effective_prefill_chunk())) k.decode_wire_req |= 1 << 4;  // WG_K changes reduction order
        if (balanced_mode_ && fast_kquant_prefill_) k.decode_wire_req |= 1 << 5;
        if (balanced_mode_ && !fast_q8p_prefill_) k.decode_wire_req |= 1 << 6;
        if (balanced_mode_ && !balanced_q8p_fp16_prefill_) k.decode_wire_req |= 1 << 7;
        if (balanced_mode_)
            k.decode_wire_req |= (hc_width_ ? hc_width_ : effective_prefill_chunk()) << 8;
        if (can_raw_q6k_decode(1))
            k.decode_wire_req |= 1 << 18;
        if (balanced_mode_ && dense_xmx_packed_ && unsloth_bal_decode_)
            k.decode_wire_req |= 1u << 19;
        if (dspark_on() && dspark->fast_dense_enabled())
            k.decode_wire_req |= 1 << 20;
        if (speed_mode_) {
            k.decode_wire_req |= uint32_t(speed_topk_ & 7) << 21;
            if (speed_delta_ > 0.0f) {
                uint32_t delta_bits = 0;
                std::memcpy(&delta_bits, &speed_delta_, sizeof(delta_bits));
                k.decode_wire_req |= (1u << 24) | (((delta_bits * 2654435761u) >> 25) << 25);
            }
        }
        if (!ep_plan_.matches_ep6() || n_ranks_ != dsv41_graph_detail::kRanks) {
            // Wave-22U: a snapshot holds per-rank blobs in this placement's block order; never restore it under
            // another card count, block cut or expert split. The EP6 key stays unchanged.
            uint32_t h = 2166136261u;
            const auto mix = [&](uint32_t v) {
                for (int i = 0; i < 4; ++i) h = (h ^ ((v >> (8 * i)) & 0xffu)) * 16777619u;
            };
            mix(uint32_t(n_ranks_));
            mix(uint32_t(head_rank_));
            for (const Block& b : blocks) mix(uint32_t(b.owner));
            for (int r = 0; r < n_ranks_; ++r) mix(uint32_t(ep_plan_.target_exp_offset[size_t(r)]));
            if (offload_active_ && balanced_mode_ && offload_raw_miss_) mix(0x5241574du);
            k.decode_wire_req ^= h | 1u;
        }
        // Wave-28I/L/M/N/R/S: dedicated non-overlapping bits 8..14 in k.quality_mode (bits 0..1 stay 0/1/2; Lossless == 0).
        if (balanced_mode_ && f32_shadows_ready_) k.quality_mode |= (1 << 8);
        if (k.has_mtp && moe_v2_) k.quality_mode |= (1 << 9);
        const bool dense_int8 = balanced_mode_ && balanced_dense_dpas_ && dense_xmx_packed_ && (q8p_int8_xmx_ || q6k5k_int8_xmx_);
        if (dense_int8 && woa_fuse_) k.quality_mode |= (1 << 10);
        if (dense_int8 && dense_v2_) k.quality_mode |= (1 << 11);
        if (dense_int8 && woab_v2_) k.quality_mode |= (1 << 14);
        // Wave-28X: bits 15 and 16.
        if (balanced_mode_ && balanced_topk_dpas_ && topk_dpas_batch_) k.quality_mode |= (1 << 15);
        if (dense_int8 && qkv_norm_rope_fuse_ && qa_norm_i8_fuse_) k.quality_mode |= (1 << 16);
        // Wave-28Y: bit 17. Another expert placement moves the last bits of Balanced output.
        if (ep_place_auto_active_ && balanced_mode_) k.quality_mode |= (1 << 17);
        // Wave-29C: bits 18 and 19. Bit 18 was reserved for dsv41_q8p_int8::kWkV2; a build that turns it on needs a new bit.
#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)
        static_assert(!dsv41_q8p_int8::kWkV2, "HostCacheKey bit 18 belongs to commit_kv_dpas_fast");
        if (balanced_mode_ && f32_dpas_ && commit_kv_dpas_fast_ && !offload_any()) k.quality_mode |= (1 << 18);
        if (balanced_mode_ && hc_entry_fast_ && hc_fast_ && fast_hc_ && hc_dpas_mix_ && hc_fuse_post_collapse_ && !offload_any())
            k.quality_mode |= (1 << 19);
        // Wave-29E: bit 20, single-FP16 P in RaggedH64Kernel / WideDirectH64Kernel (router_topk_fuse is 0-ULP).
        if (mla_single_p_effective()) {
            k.quality_mode |= (1 << 20);
            // Wave-29G: bit 21, single-FP16 Q in the same kernels; it runs only together with the single P.
            if (mla_single_q_effective()) k.quality_mode |= (1 << 21);
        }
#endif
        if (k.has_mtp && moe_v2_ && moe_v3_) k.quality_mode |= (1 << 12);
        if (k.has_mtp && moe_v2_ && moe_v3_ && moe_v4_) k.quality_mode |= (1 << 13);
        // Wave-29G: bit 22, dsv41_moe_int8::unsplit_wins.
        if (moe_v5_effective()) k.quality_mode |= (1 << 22);
        // Wave-29K: bit 23, dsv41_moe_int8::tok_tall_wins.
        if (tok_rows_512_effective()) k.quality_mode |= (1 << 23);
        // Wave-31: bit 24, FP4 compressed KV (another payload layout, never exchangeable with FP16 rows).
        if (kv_fp4_) k.quality_mode |= (1 << 24);
        // Wave-46A: bit 25, MXFP8 hit rows in the EP combine of the passes from 128 rows on.
        if (balanced_mode_ && ep_mxfp8_effective()) k.quality_mode |= (1 << 25);
        return k;
    }
    int hc_ranks() const noexcept { return n_ranks_; }
    sycl::queue& hc_queue(int r) { return devs[size_t(r)].q; }

    // Rank r's sequence state at position pos (1 <= pos <= max_ctx), in a fixed order: per owned block the raw window
    // ring (all 128 slots), and for a KV source its compressed rows [0, pos / ratio) plus, for ratio 2 at an odd
    // position, the pending pair row; the source-20 mirror rows on ranks 4 / 5; the three DSpark rings on rank 5.
    // Per-chunk state (top-k rows, candidate blocks, taps, verify rollback saves) is rebuilt by the next pass.
    template <class Fn>
    size_t hc_visit(int r, int pos, int slot, Fn&& fn) {
        using namespace dsv41_graph_detail;
        size_t off = 0;
        auto emit = [&](void* p, size_t bytes) {
            if (!p || bytes == 0) return;
            fn(p, off, bytes, false);
            off += bytes;
        };
        const size_t P = size_t(std::max(pos, 0));
        // FP4: the live rows of the four planes one after the other, live * 356 bytes in all.
        const auto emit_rows = [&](const dsv41_attn::CompressedSourceCache& src, size_t live) { src.row_spans(0, live, emit); };
        for (const Block& b : blocks) {
            if (b.owner != r) continue;
            emit(slot_windows_[slot][b.il].ring_f16, size_t(kSwa) * kHeadDim * sizeof(sycl::half));
            if (!b.kv_source) continue;
            const auto& src = slot_sources_[slot][b.il];
            emit_rows(src, P / size_t(b.ratio));
            if (b.ratio == 2 && P % 2 != 0) {
                emit(src.pending_kv, size_t(kHeadDim) * sizeof(float));
                emit(src.pending_gate, size_t(kHeadDim) * sizeof(float));
            }
        }
        if (const int i = mirror_slot_of_rank_[size_t(r)]; i >= 0)
            emit_rows(slot_mirrors_[slot][i], P / size_t(blocks[size_t(kCandSource)].ratio));
        if (dspark && r == head_rank_)
            for (int s = 0; s < DeepSeek41DsparkDrafter::kStages; ++s)
                emit(dspark->stage_ring(s),
                     size_t(DeepSeek41DsparkDrafter::kInjectMax) * kHeadDim * sizeof(sycl::half));
        return off;
    }

    size_t hc_rank_bytes(int r, int pos, int slot) {
        return hc_visit(r, pos, slot, [](void*, size_t, size_t, bool) noexcept {});
    }

    void hc_copy_ranks_slot(int slot, const HostCacheEntry& entry, int pos, bool to_dev, CopyTimings& timings) {
        const int width = to_dev ? hc_restore_conc_ : hc_save_conc_;
        if (entry.rank_blobs.size() != size_t(hc_ranks())) throw std::runtime_error("host cache: rank count drift");
        auto validate = [&](int r) {
            const auto& blob = entry.rank_blobs[size_t(r)];
            if (!blob.data() || blob.count != hc_rank_bytes(r, pos, slot))
                throw std::runtime_error("host cache: snapshot layout mismatch");
        };
        auto submit = [&](int r) {
            if (hc_profile_ && r == 0) hc_prof_copy_t0_ = now_s();
            const auto& blob = entry.rank_blobs[size_t(r)];
            const size_t got = hc_visit(r, pos, slot, [&](void* dev, size_t off, size_t bytes, bool) {
                if (off > blob.count || bytes > blob.count - off) throw std::logic_error("host cache: slice overflow");
                // copy_slice's host parameter is mutable in both directions. Restore only reads the blob.
                auto* host = const_cast<uint8_t*>(blob.data()) + off;
                hc_glue::copy_slice(devs[size_t(r)].q, to_dev, dev, host, bytes, false, nullptr, 0);
            });
            if (got != blob.count) throw std::logic_error("host cache: snapshot size drift");
            if (hc_profile_) timings[r].bytes = got;
        };
        dsv41_ep::hc_batched_rank_copies(hc_ranks(), width, validate,
            [&](int r) -> sycl::queue& { return hc_queue(r); }, submit, hc_profile_ ? timings.data() : nullptr);
        if (hc_profile_) hc_prof_copy_end_ = now_s();
    }

    static dsv41_ep::RankCopyTiming hc_totals(const CopyTimings& timings) {
        dsv41_ep::RankCopyTiming sum{};
        for (const auto& t : timings) {
            sum.enq_ms += t.enq_ms;
            sum.wait_ms += t.wait_ms;
            sum.bytes += t.bytes;
        }
        return sum;
    }

    // Host waits measure only the time still outstanding when each queue is visited.
    void hc_log_batches(const CopyTimings& timings, int width) const {
        for (int r = 0; r < n_ranks_; ++r) {
            const auto& t = timings[r];
            if (r % width == 0) std::fprintf(stderr, " batch_ms=%.3f", t.batch_ms);
            std::fprintf(stderr, " r%d(e=%.3f,w=%.3f)", r, t.enq_ms, t.wait_ms);
        }
        std::fputc('\n', stderr);
    }

    // protected_prefix_len > 0 names a saved prefix of this sequence that eviction for this save must not remove.
    bool dsv41_save_snapshot(int32_t next_tok, size_t protected_prefix_len = 0, bool* already_present = nullptr) {
        if (already_present) *already_present = false;
        if (last_req_cancelled()) return false;   // finish_request() of a cancelled request
        if (wide_slots_ != 1 || !hc.active(1) || !hc.hist_ok || (balanced_mode_ && hc_width_ == kMixedWidth))
            return false;
        return save_snapshot_impl(0, hc.hist, next_tok, protected_prefix_len, already_present);
    }

    bool dsv41_save_slot_snapshot(int slot, int32_t next_tok, size_t protected_prefix_len) {
        if (slot_cone_dirty_[slot])
            throw std::logic_error("DeepSeek41: snapshot of a slot with incomplete window rings");
        if (!wide_host_cache_active()) return false;
        if (balanced_mode_ && slot_hc_width_[slot] == kMixedWidth) return false;
        check_cache_speed_delta();
        return save_snapshot_impl(slot, slot_token_history_[slot], next_tok, protected_prefix_len);
    }

    bool save_snapshot_impl(int slot, const std::vector<int32_t>& history, int32_t next_tok,
                            size_t protected_prefix_len, bool* already_present = nullptr) {
        if (already_present) *already_present = false;
        using namespace dsv41_graph_detail;
        const int pos = slot_pos_[slot];
        if (!state_valid || pos <= 0 || pos > max_ctx ||
            size_t(pos) < hc.cache.min_tokens() || history.size() != size_t(pos)) return false;
        if (balanced_mode_ && slot == 0 && wide_slots_ == 1 && hc_width_ == kMixedWidth) return false;
        const double t0 = hc_profile_ ? now_s() : 0.0;
        HostCacheEntry entry;
        std::array<size_t, kMaxRanks> sizes{};
        size_t total = 0;
        try {
            for (int r = 0; r < n_ranks_; ++r) {
                sizes[r] = hc_rank_bytes(r, pos, slot);
                if (sizes[r] > SIZE_MAX - total) return false;
                total += sizes[r];
            }
            entry.key = hc_key();
            const size_t ov_before = hc.cache.skips_oversize();
            const size_t pr_before = hc.cache.skips_protected();
            if (!hc.cache.prepare_slot(entry.key, history.data(), history.size(), total, next_tok,
                                       protected_prefix_len)) {
                if (already_present && total > 0 &&
                    hc.cache.skips_oversize() == ov_before && hc.cache.skips_protected() == pr_before)
                    *already_present = true;
                return false;
            }
            entry.tokens = history;
            entry.next_tok = next_tok;
            entry.rank_blobs.resize(size_t(n_ranks_));
            for (int r = 0; r < n_ranks_; ++r) entry.rank_blobs[size_t(r)].resize(sizes[size_t(r)]);
        } catch (const std::bad_alloc&) {
            return false;
        }
        const double alloc_ms = hc_profile_ ? (now_s() - t0) * 1e3 : 0.0;
        CopyTimings timings{};
        hc_copy_ranks_slot(slot, entry, pos, false, timings);
        try {
            if (!hc.cache.insert(std::move(entry), protected_prefix_len)) return false;
        } catch (const std::bad_alloc&) {
            return false;
        }
        if (hc_profile_) {
            const auto sum = hc_totals(timings);
            hc_prof_saved_bytes_ = sum.bytes;
            std::fprintf(stderr, "[DeepSeek41] hc_save pos=%d conc=%d alloc_ms=%.3f enq_ms=%.3f wait_ms=%.3f "
                         "copy_and_wait_ms=%.3f saved_bytes=%zu", pos, hc_save_conc_, alloc_ms, sum.enq_ms,
                         sum.wait_ms, (hc_prof_copy_end_ - hc_prof_copy_t0_) * 1e3, hc_prof_saved_bytes_);
            hc_log_batches(timings, hc_save_conc_);
        }
        return true;
    }

    void dsv41_restore_snapshot(const HostCacheEntry& entry) {
        if (entry.tokens.empty() || entry.tokens.size() > size_t(max_ctx))
            throw std::runtime_error("host cache: invalid cached prefix length");
        const int pos = int(entry.tokens.size());
        hc.hist.reserve(entry.tokens.size());
        reset_slot_for_restore(0, pos);
        hc_copy_ranks_slot(0, entry, pos, true, hc_prof_restore_timings_);
        hc_after_restore(pos);
        hc.hist = entry.tokens;
        hc.hist_ok = true;
    }

    void hc_after_restore(int pos) {
        const double after = hc_profile_ ? now_s() : 0.0;
        if (pos <= 0 || pos > max_ctx || !restore_tokens_ptr_ || size_t(pos) > restore_tokens_n_)
            throw std::runtime_error("DeepSeek41: host-cache restore without the matching prompt tokens");
        // The cache restored the KV rows. Rebuild mapped Engram history and raw lookup inputs from the same prefix.
        engram_hist->restore_text_prefix(restore_tokens_ptr_, size_t(pos));
        lookup_hist_.assign(restore_tokens_ptr_, restore_tokens_ptr_ + pos);
        cur_pos = pos;
        state_valid = true;
        hc.on_reset();
        if (hc_profile_) {
            const auto sum = hc_totals(hc_prof_restore_timings_);
            hc_prof_copied_bytes_ = sum.bytes;
            std::fprintf(stderr, "[DeepSeek41] hc_restore pos=%d fast_reset=%d reset_ms=%.3f copy_and_wait_ms=%.3f "
                         "after_ms=%.3f cleared_bytes=%zu copied_bytes=%zu conc=%d enq_ms=%.3f wait_ms=%.3f "
                         "sum_rank_ms=%.3f", pos, int(fast_restore_reset_), hc_prof_reset_ms_,
                         (hc_prof_copy_end_ - hc_prof_copy_t0_) * 1e3, (now_s() - after) * 1e3,
                         hc_prof_cleared_bytes_, hc_prof_copied_bytes_, hc_restore_conc_, sum.enq_ms, sum.wait_ms,
                         sum.enq_ms + sum.wait_ms);
            hc_log_batches(hc_prof_restore_timings_, hc_restore_conc_);
        }
    }
    size_t total_vram_bytes() const override {
        size_t bytes = ep_comm ? ep_comm->total_exchange_bytes()
                               : epn_comm_ ? epn_comm_->per_rank_bytes() * size_t(n_ranks_) : 0;
        for (const auto& d : devs) bytes += d.total_vram_bytes;
        for (const auto& r : ranks) bytes += r.extra_vram;
        if (dspark) bytes += dspark->vram_bytes();
        if (packed_head_) bytes += packed_head_bytes_;
        for (const size_t b : f32_shadow_bytes_) bytes += b;
        return bytes;
    }
};

} // namespace b70
#endif // !B70_SHARED_HOST_ONLY
