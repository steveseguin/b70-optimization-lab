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
//
// Wave-12B load-time layouts (drafter only; the target verifies every token, so these never change target output):
//   - every 2D Q4_0 projection (pre/post_projection, attn_q, attn_output, ffn_down) -> GGML_Q4_0_P (host-side,
//     exact Q4_0 dequant: same fp16 d, same nibbles), B70_GEMMA4_MTP_PLANAR=0 keeps the raw GGUF layout;
//   - ffn_gate + ffn_up -> ONE fused GGML_Q4_0_P [2 * n_ff, n_embd] weight (rows [0, n_ff) gate, [n_ff, 2 n_ff) up):
//     d_norm is read once and one launch per layer is saved (B70_GEMMA4_MTP_FUSE_GU=0 keeps two weights);
//   - token_embd (tied LM head) Q6_K -> GGML_Q6_K_P (B70_GEMMA4_MTP_LM_PLANAR=0 keeps Q6_K);
//   - B70_GEMMA4_MTP_SHORTLIST=N (0 < N < vocab, default 0 = full vocab): only token_embd rows [0, N) are uploaded and
//     scored (draft tokens >= N are never proposed; acceptance may drop, target output cannot change).
//
// Wave-14A: at TP > 1 (Gemma4Graph passes its cards) the 262K-row LM head is vocab-sharded over every card
// (B70_GEMMA4_MTP_LM_SHARD, default 1; full vocab only, no shortlist): rank r holds rows [r * v, (r + 1) * v) as
// Q6_K_P. Per draft step rank 0 runs the 4 layers, its output_norm row (n_embd floats) goes to the other cards
// through pageable host memory, every rank scores its shard + argmax + gathers that logit, and the host keeps the
// lowest rank among equal maxima (= the lowest global id, exactly the whole-vocab argmax). Same draft tokens.

#include "device.hpp"
#include "gemv_plan_runtime.hpp"
#include "gemma4_swa_kv_ring.hpp"
#include "gguf.hpp"
#include "xe2_gemv.hpp"
#include "xe2_ops.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace b70 {

// Wave-12B B70_PROF=1 bucket: the GPU span between two in-order barriers, so kernels that never prof_emit (GQA
// attention, generic MoE, argmax) are counted too. Inert (no barrier, no event) when acc is null or off.
struct Gemma4ProfSpan {
    sycl::queue* q = nullptr;
    ProfAccum* acc = nullptr;
    const char* label = nullptr;
    sycl::event b0;
    Gemma4ProfSpan(sycl::queue& qq, ProfAccum* a, const char* lbl) : label(lbl) {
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
    ~Gemma4ProfSpan() {
        try { end(); } catch (...) {}
    }
    Gemma4ProfSpan(const Gemma4ProfSpan&) = delete;
    Gemma4ProfSpan& operator=(const Gemma4ProfSpan&) = delete;
};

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

// BEGIN Wave-15K Gemma4 MTP tail kernel (experiments/own-xpu-runtime/b70-engine/tests/test_wave15k_add_norm_fuse.py
// compiles this block verbatim)
// Bit-exact fusion of a drafter layer tail and the RMSNorm that follows it (B70_GEMMA4_POST_FUSE):
//   launch_rmsnorm(y, post_norm, tmp)                        tmp = rms(y) * post_norm
//   launch_add_inplace(x, tmp)                               x = x + tmp
//   launch_scale_by_dev_scalar(x, layer_output_scale)        x = x * s                 (HasScale)
//   launch_rmsnorm(x, next_norm, x_norm)                     x_norm = rms(x) * next_norm
// next_norm is the layer's ffn_norm after the attention tail, the next layer's attn_norm (or output_norm after the
// last layer) after the FFN tail. One 256-lane work-group per row; both phases repeat launch_rmsnorm's tid-strided
// accumulation, its SLM tree and its expressions (contraction pinned off as in the engine build). Phase 2 re-reads
// only x elements its own lane wrote in phase 1 and reduces into its own SLM array, so no lane overwrites ssum[0]
// while another still reads it. launch_rmsnorm's post_scale is 1.0f, an exact identity.
template <bool HasScale>
struct Gemma4MtpTailNormKernel {
    static constexpr int WG = 256;
    static constexpr int SG = 16;
    const float *y, *post_norm, *layer_output_scale, *next_norm;
    float *x, *x_norm;
    int E;
    float eps;
    sycl::local_accessor<float, 1> ssum, ssum2;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<SG>
        };
    }

    void operator()(sycl::nd_item<1> it) const {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
        const int m = static_cast<int>(it.get_group(0));
        const int tid = static_cast<int>(it.get_local_id(0));
        const size_t row = static_cast<size_t>(m) * E;
        const float* ym = y + row;
        float* xm = x + row;
        float* om = x_norm + row;
        // Phase 1: x = (x + rms(y) * post_norm) [* layer_output_scale].
        float s = 0.0f;
        for (int i = tid; i < E; i += WG) {
            const float v = ym[i];
            s += v * v;
        }
        ssum[tid] = s;
        it.barrier(sycl::access::fence_space::local_space);
        for (int st = WG / 2; st > 0; st >>= 1) {
            if (tid < st) ssum[tid] += ssum[tid + st];
            it.barrier(sycl::access::fence_space::local_space);
        }
        const float inv = sycl::rsqrt(ssum[0] / static_cast<float>(E) + eps);
        const float scale = HasScale ? layer_output_scale[0] : 1.0f;
        for (int i = tid; i < E; i += WG) {
            const float normed = ym[i] * inv * post_norm[i];
            const float sum = xm[i] + normed;
            xm[i] = HasScale ? sum * scale : sum;
        }
        // Phase 2: x_norm = rms(x) * next_norm.
        float s2 = 0.0f;
        for (int i = tid; i < E; i += WG) {
            const float v = xm[i];
            s2 += v * v;
        }
        ssum2[tid] = s2;
        it.barrier(sycl::access::fence_space::local_space);
        for (int st = WG / 2; st > 0; st >>= 1) {
            if (tid < st) ssum2[tid] += ssum2[tid + st];
            it.barrier(sycl::access::fence_space::local_space);
        }
        const float inv2 = sycl::rsqrt(ssum2[0] / static_cast<float>(E) + eps);
        for (int i = tid; i < E; i += WG) om[i] = xm[i] * inv2 * next_norm[i];
    }
};

// x = (x + rmsnorm(y, post_norm)) [* *layer_output_scale]; x_norm = rmsnorm(x, next_norm). Both norms use the
// drafter's rms_eps. x_norm must not alias x or y.
inline sycl::event launch_gemma4_mtp_tail_norm(
    sycl::queue& q, float* x, const float* y, const float* post_norm, const float* layer_output_scale,
    const float* next_norm, float* x_norm, int M, int E, float eps
) {
    if (!q.is_in_order()) throw std::invalid_argument("Gemma-4 MTP tail fusion needs an in-order queue");
    if (M <= 0 || E <= 0 || !x || !y || !post_norm || !next_norm || !x_norm || x_norm == x || x_norm == y)
        throw std::invalid_argument("Invalid Gemma-4 MTP fused tail");
    return prof_emit(q.submit([&](sycl::handler& h) {
        constexpr int wg = 256;
        sycl::local_accessor<float, 1> ssum(wg, h), ssum2(wg, h);
        const sycl::nd_range<1> range(static_cast<size_t>(M) * wg, wg);
        if (layer_output_scale) {
            h.parallel_for(range, Gemma4MtpTailNormKernel<true>{
                y, post_norm, layer_output_scale, next_norm, x, x_norm, E, eps, ssum, ssum2});
        } else {
            h.parallel_for(range, Gemma4MtpTailNormKernel<false>{
                y, post_norm, layer_output_scale, next_norm, x, x_norm, E, eps, ssum, ssum2});
        }
    }));
}
// END Wave-15K Gemma4 MTP tail kernel

// BEGIN Wave-20C Gemma4 MTP P2P pick kernels (arcane/tests/test_gemma4_mtp_p2p_pick.py compiles this block verbatim)
struct alignas(8) Gemma4MtpP2pPickRecord {
    int32_t id = 0;
    float val = -1e38f;
};
static_assert(sizeof(Gemma4MtpP2pPickRecord) == 8, "Gemma4MtpP2pPickRecord must be 8 bytes");

struct Gemma4MtpP2pLayout {
    static constexpr int kMaxRanks = 8;
    static constexpr size_t kMailboxFloats = 4096u;
    static constexpr int kMaxNormElems = 3584;
    static constexpr size_t kNormSeqWord = 3584u;
    static constexpr size_t kPickSlotBase = 3600u;
    static constexpr size_t kPickSlotStride = 16u;
    static constexpr size_t kTimeoutWord = 3728u;
    static constexpr uint32_t kDefaultPollLimit = 18000000u;
    static_assert(kNormSeqWord <= kPickSlotBase, "MTP P2P norm seq word overlaps pick slots");
    static_assert(kPickSlotBase + kMaxRanks * kPickSlotStride <= kTimeoutWord,
                  "MTP P2P timeout word overlaps peer pick slots");
    static_assert(kTimeoutWord + 16u <= kMailboxFloats, "MTP P2P pick mailbox overflow");
};

template <int WG>
inline void gemma4_mtp_pick_wg(
    const sycl::nd_item<1>& it,
    const float* L,
    int V,
    sycl::local_accessor<float, 1> smax,
    sycl::local_accessor<int32_t, 1> sidx,
    int32_t& out_idx,
    float& out_raw_val
) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    const int tid = static_cast<int>(it.get_local_id(0));
    float best_v = -1e38f;
    int32_t best_i = 0;
    for (int i = tid; i < V; i += WG) {
        const float v = L[i];
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    smax[tid] = best_v;
    sidx[tid] = best_i;
    it.barrier(sycl::access::fence_space::local_space);
    for (int stride = WG / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            const float ov = smax[tid + stride];
            const int32_t oi = sidx[tid + stride];
            if (ov > smax[tid] || (ov == smax[tid] && oi < sidx[tid])) {
                smax[tid] = ov;
                sidx[tid] = oi;
            }
        }
        it.barrier(sycl::access::fence_space::local_space);
    }
    if (tid == 0) {
        const int32_t idx = sidx[0];
        const size_t clamped =
            (idx >= 0 && static_cast<size_t>(idx) < static_cast<size_t>(V)) ? static_cast<size_t>(idx) : 0u;
        out_idx = idx;
        out_raw_val = L[clamped];
    }
}

struct Gemma4MtpP2pBroadcastNormKernel {
    static constexpr int WG = 16;
    const float* d_norm;
    uint32_t* own_box0;
    std::array<uint32_t*, Gemma4MtpP2pLayout::kMaxRanks> peer_boxes{};
    int n_embd;
    int world;
    uint32_t seq;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }
    void operator()(sycl::nd_item<1> it) const {
        constexpr auto system = sycl::memory_scope::system;
        using Slot = sycl::atomic_ref<uint32_t, sycl::memory_order::acq_rel, system,
                                      sycl::access::address_space::global_space>;
        const int tid = static_cast<int>(it.get_local_id(0));
        const uint32_t timed_out = sycl::group_broadcast(
            it.get_group(),
            tid == 0 ? Slot(own_box0[Gemma4MtpP2pLayout::kTimeoutWord]).load(sycl::memory_order::relaxed) : 0u,
            0);
        if (timed_out != 0u) return;
        for (int i = tid; i < n_embd; i += WG) {
            const uint32_t word = sycl::bit_cast<uint32_t>(d_norm[i]);
#pragma unroll
            for (int r = 1; r < Gemma4MtpP2pLayout::kMaxRanks; ++r) {
                if (r < world) peer_boxes[static_cast<size_t>(r)][i] = word;
            }
        }
        sycl::group_barrier(it.get_group(), sycl::memory_scope::system);
        if (tid == 0) {
#pragma unroll
            for (int r = 1; r < Gemma4MtpP2pLayout::kMaxRanks; ++r) {
                if (r < world) {
                    Slot(peer_boxes[static_cast<size_t>(r)][Gemma4MtpP2pLayout::kNormSeqWord])
                        .store(seq, sycl::memory_order::release);
                }
            }
            sycl::atomic_fence(sycl::memory_order::release, system);
        }
    }
};

struct Gemma4MtpP2pWaitNormKernel {
    static constexpr int WG = 16;
    uint32_t* own_box;
    float* dst_norm;
    int n_embd;
    uint32_t seq;
    uint32_t poll_limit = Gemma4MtpP2pLayout::kDefaultPollLimit;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }
    void operator()(sycl::nd_item<1> it) const {
        const int tid = static_cast<int>(it.get_local_id(0));
        constexpr auto system = sycl::memory_scope::system;
        using Slot = sycl::atomic_ref<uint32_t, sycl::memory_order::acq_rel, system,
                                      sycl::access::address_space::global_space>;
        uint32_t failed = 0u;
        if (tid == 0) {
            Slot timeout(own_box[Gemma4MtpP2pLayout::kTimeoutWord]);
            if (timeout.load(sycl::memory_order::relaxed) != 0u) {
                failed = 1u;
            } else {
                Slot seq_slot(own_box[Gemma4MtpP2pLayout::kNormSeqWord]);
                uint32_t polls = 0;
                while (static_cast<int32_t>(seq_slot.load(sycl::memory_order::acquire) - seq) < 0) {
                    if (++polls == poll_limit) {
                        timeout.store(seq, sycl::memory_order::relaxed);
                        failed = 1u;
                        break;
                    }
                }
                if (failed == 0u) sycl::atomic_fence(sycl::memory_order::acquire, system);
            }
        }
        failed = sycl::group_broadcast(it.get_group(), failed, 0);
        if (failed != 0u) {
            for (int i = tid; i < n_embd; i += WG) dst_norm[i] = 0.0f;
            return;
        }
        for (int i = tid; i < n_embd; i += WG) dst_norm[i] = sycl::bit_cast<float>(own_box[i]);
    }
};

struct Gemma4MtpShardPickP2pPublishKernel {
    static constexpr int WG = 256;
    const float* L;
    uint32_t* own_box;
    uint32_t* peer_box0;
    int V;
    int rank;
    uint32_t seq;
    sycl::local_accessor<float, 1> smax;
    sycl::local_accessor<int32_t, 1> sidx;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }
    void operator()(sycl::nd_item<1> it) const {
        int32_t idx = 0;
        float val = 0.0f;
        gemma4_mtp_pick_wg<WG>(it, L, V, smax, sidx, idx, val);
        if (it.get_local_id(0) == 0) {
            constexpr auto system = sycl::memory_scope::system;
            using Slot = sycl::atomic_ref<uint32_t, sycl::memory_order::acq_rel, system,
                                          sycl::access::address_space::global_space>;
            if (Slot(own_box[Gemma4MtpP2pLayout::kTimeoutWord]).load(sycl::memory_order::relaxed) != 0u) return;
            const size_t base = Gemma4MtpP2pLayout::kPickSlotBase +
                                static_cast<size_t>(rank) * Gemma4MtpP2pLayout::kPickSlotStride;
            peer_box0[base + 0u] = static_cast<uint32_t>(idx);
            peer_box0[base + 1u] = sycl::bit_cast<uint32_t>(val);
            sycl::atomic_fence(sycl::memory_order::release, system);
            Slot(peer_box0[base + 2u]).store(seq, sycl::memory_order::release);
            sycl::atomic_fence(sycl::memory_order::release, system);
        }
    }
};

struct Gemma4MtpP2pMergePickKernel {
    static constexpr int WG = 16;
    uint32_t* own_box0;
    const Gemma4MtpP2pPickRecord* rank0_rec;
    int32_t* out_id;
    int world;
    int shard_v;
    uint32_t seq;
    uint32_t poll_limit = Gemma4MtpP2pLayout::kDefaultPollLimit;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }
    void operator()(sycl::nd_item<1> it) const {
        if (it.get_local_id(0) != 0) return;
        constexpr auto system = sycl::memory_scope::system;
        using Slot = sycl::atomic_ref<uint32_t, sycl::memory_order::acq_rel, system,
                                      sycl::access::address_space::global_space>;
        Slot timeout(own_box0[Gemma4MtpP2pLayout::kTimeoutWord]);
        if (timeout.load(sycl::memory_order::relaxed) != 0u) return;
        uint32_t polls = 0;
        for (int r = 1; r < world; ++r) {
            const size_t base = Gemma4MtpP2pLayout::kPickSlotBase +
                                static_cast<size_t>(r) * Gemma4MtpP2pLayout::kPickSlotStride;
            Slot slot(own_box0[base + 2u]);
            while (static_cast<int32_t>(slot.load(sycl::memory_order::acquire) - seq) < 0) {
                if (++polls == poll_limit) {
                    timeout.store(seq, sycl::memory_order::relaxed);
                    return;
                }
            }
        }
        sycl::atomic_fence(sycl::memory_order::acquire, system);
        const Gemma4MtpP2pPickRecord r0 = rank0_rec[0];
        int best = 0;
        int32_t bi = r0.id;
        float bv = r0.val;
        for (int r = 1; r < world; ++r) {
            const size_t base = Gemma4MtpP2pLayout::kPickSlotBase +
                                static_cast<size_t>(r) * Gemma4MtpP2pLayout::kPickSlotStride;
            const int32_t ri = static_cast<int32_t>(own_box0[base + 0u]);
            const float rv = sycl::bit_cast<float>(own_box0[base + 1u]);
            if (rv > bv || (sycl::isnan(bv) && !sycl::isnan(rv))) {
                best = r;
                bi = ri;
                bv = rv;
            }
        }
        out_id[0] = bi + best * shard_v;
    }
};
// END Wave-20C Gemma4 MTP P2P pick kernels

// What the drafter needs to know about the target (validated against the assistant GGUF).
struct Gemma4MtpTargetInfo {
    int n_embd = 0;
    int vocab = 0;
    int swa_window = 0;
    int swa_ring_cap = 0;      // > 0: swa_kv is a circular ring of this many rows (position p in row p % cap); 0: linear
    float rms_eps = 1e-6f;
    Gemma4MtpKvView swa_kv;    // target layer n_layer - 2 (resolved through its kv_source)
    Gemma4MtpKvView full_kv;   // target layer n_layer - 1
};

class Gemma4Mtp {
public:
    static constexpr int MAX_DRAFT = 4;      // verify M = 1 + k <= 5 (gemma4_moe_esimd::launch<M> M = 1..5)
    static constexpr int N_LAYERS = 4;

    // Hides ::b70::launch_gemm in this class, so that every launch gets a plan read at that moment.
    static void launch_gemm(sycl::queue& q, uint32_t wtype, const uint8_t* W, const float* X, float* Y,
                            int N, int K, int M) {
        ::b70::launch_gemm(q, wtype, W, X, Y, N, K, M, nullptr, false, false, false, std::nullopt,
                           kernel_plan::gemv_runtime_plan(), drafter_mode_on());
    }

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
        DevWeight wgu;              // fused [gate; up] Q4_0_P (fused_gu) — wgate / wup stay empty then
        bool fused_gu = false;
    };

    int n_embd = 0;          // assistant width (1024)
    int n_embd_tgt = 0;      // target width (2816)
    int n_heads = 0;
    int n_ff = 0;
    int vocab = 0;
    int lm_rows = 0;         // scored LM-head rows (vocab, or the B70_GEMMA4_MTP_SHORTLIST prefix)
    int swa_window = 0;
    int swa_ring_cap = 0;    // rows of the target's circular SWA K/V (Gemma4MtpTargetInfo); 0 = linear rows
    float rms_eps = 1e-6f;
    // Wave-15K (B70_GEMMA4_POST_FUSE, default on, the target's Wave-15J switch; in-order queue): each layer's
    // post-attention tail + ffn_norm and post-FFN tail + layer_output_scale + next attn_norm / output_norm run as one
    // launch_gemma4_mtp_tail_norm each, 20 launches fewer per draft step (29 -> 9), 0-ULP.
    bool post_fuse = [] {
        const char* env = std::getenv("B70_GEMMA4_POST_FUSE");
        return !(env && env[0] == '0' && env[1] == '\0');
    }();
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
    b70::GqaSplitKWorkspace gqa_splitk_ws;
    float* d_gate = nullptr;
    float* d_up = nullptr;
    float* d_act = nullptr;
    float* d_logits = nullptr;  // [lm_rows] (rank 0's [shard_v] rows when sharded)
    int32_t h_pending_tok = 0;  // pageable host source for the d_ids[0] upload (kept alive across the step)

    // Wave-14A vocab-sharded LM head (shard_tp > 1). Rank 0 is this object's dev (tok_embd = its shard, d_norm its
    // input, d_logits its scores); ranks 1.. live in shard_ranks[r] on their own cards.
    static constexpr int MAX_SHARD_RANKS = Gemma4MtpP2pLayout::kMaxRanks;
    // Wave-19E (#277): one shard's (argmax id, its raw logit) as a single 8-byte record, so each rank pays one
    // argmax+gather launch and one 8-byte read-back instead of argmax + gather launches and two 4-byte read-backs.
    struct alignas(8) PickRecord {
        int32_t id = 0;
        float val = -1e38f;
    };
    static_assert(sizeof(PickRecord) == 8, "PickRecord must be 8 bytes");
    static_assert(sizeof(PickRecord) == sizeof(Gemma4MtpP2pPickRecord), "P2P PickRecord mismatch");
    // B70_GEMMA4_MTP_PICK_RECORD (default 0 per #277 noise floor: TP2 +0.44% wall < +0.5% threshold;
    // 1 enables the single-launch PickRecord path while preserving exact (id, logit bits)).
    // Both paths are allocated so the switch never changes the load; both pick the same (id, logit bits).
    const bool pick_record = env_flag("B70_GEMMA4_MTP_PICK_RECORD", false);
    struct ShardRank {
        sycl::queue* q = nullptr;
        DevWeight lm;                  // [shard_v x n_embd] rows of the tied head (Q6_K_P when planar)
        const float* d_in = nullptr;   // n_embd floats: rank 0 d_norm, else d_h_in
        float* d_h_in = nullptr;       // ranks > 0: copy of rank 0's output_norm row
        float* d_logits = nullptr;     // [shard_v]
        int32_t* d_pick_id = nullptr;  // [1] shard-local argmax           (B70_GEMMA4_MTP_PICK_RECORD=0 path)
        float* d_pick_val = nullptr;   // [1] its logit                    (B70_GEMMA4_MTP_PICK_RECORD=0 path)
        PickRecord* d_pick_rec = nullptr;  // [1] (id, logit) from one fused launch (B70_GEMMA4_MTP_PICK_RECORD=1)
    };
    int shard_tp = 1;
    int shard_v = 0;
    std::array<ShardRank, MAX_SHARD_RANKS> shard_ranks{};
    std::vector<float> h_norm;                         // pageable staging for the n_embd-float fan-out
    std::array<int32_t, MAX_SHARD_RANKS> h_pick_id{};  // pageable read-back of (id, val) per rank
    std::array<float, MAX_SHARD_RANKS> h_pick_val{};
    std::array<PickRecord, MAX_SHARD_RANKS> h_pick_rec{};  // pageable read-back of the 8-byte record per rank
    std::array<int32_t, MAX_DRAFT + 1> h_draft_ids{};  // pageable source of each picked draft id's d_ids upload

    // Wave-20C: direct GPU P2P broadcast + pick across vocab-sharded ranks (B70_GEMMA4_MTP_P2P_PICK, default 1).
    // Uses the disjoint tail of target's phase-0 P2P partial allocation ([mtp_p2p_box_off .. +kMtpP2pMailboxFloats)).
    static constexpr size_t kMtpP2pMailboxFloats = Gemma4MtpP2pLayout::kMailboxFloats;
    static constexpr int kMtpP2pMaxNormElems = Gemma4MtpP2pLayout::kMaxNormElems;
    static constexpr size_t kMtpP2pNormSeqWord = Gemma4MtpP2pLayout::kNormSeqWord;
    static constexpr size_t kMtpP2pPickSlotBase = Gemma4MtpP2pLayout::kPickSlotBase;
    static constexpr size_t kMtpP2pPickSlotStride = Gemma4MtpP2pLayout::kPickSlotStride;
    static constexpr size_t kMtpP2pTimeoutWord = Gemma4MtpP2pLayout::kTimeoutWord;
    static constexpr uint32_t kMtpP2pDefaultPollLimit = Gemma4MtpP2pLayout::kDefaultPollLimit;

    struct P2pPickBoxes {
        int n_ranks = 0;
        std::array<uint32_t*, MAX_SHARD_RANKS> own_box{};
        std::array<std::array<uint32_t*, MAX_SHARD_RANKS>, MAX_SHARD_RANKS> peer_box{}; // [sender][target]
    };
    const bool p2p_pick_env = env_flag("B70_GEMMA4_MTP_P2P_PICK", true);
    bool p2p_pick_on = false;
    uint32_t p2p_pick_seq_ = 0;
    P2pPickBoxes p2p_boxes_{};
    std::array<uint32_t, MAX_SHARD_RANKS> h_p2p_timeout_{};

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
    // ---- Wave-12B: GGUF Q4_0 -> GGML_Q4_0_P (pageable host staging only; exact same dequant values) ----
    // Q4_0 block (18 B): fp16 d, qs[16]; element j = (qs[j] & 15) - 8, element j + 16 = (qs[j] >> 4) - 8.
    // Q4_0_P (launch_gemv_q40p_esimd): plane 1 = [K/32][2 h][2 sub][N] dwords whose byte j packs elements
    // h*16 + sub*8 + j (low nibble) and + 4 (high nibble), offset-8 nibbles; plane 2 = [K/32][N] fp16 scales.
    static bool q40p_eligible(const TensorInfo& ti) {
        return ti.type == GGML_Q4_0 && ti.n_dims == 2 && ti.host_ptr && ti.ne[0] >= 256 && ti.ne[0] % 256 == 0 &&
               ti.ne[1] >= 32 && ti.ne[1] % 32 == 0;
    }
    static void q40_rows_to_q40p(const TensorInfo& ti, int dst_row0, int N, uint8_t* dst) {
        const int K = static_cast<int>(ti.ne[0]);
        const int n_rows = static_cast<int>(ti.ne[1]);
        const int nb = K / 32;
        uint8_t* qs = dst;
        uint8_t* sc = dst + static_cast<size_t>(N) * static_cast<size_t>(K / 2);
        for (int r = 0; r < n_rows; ++r) {
            const int gr = dst_row0 + r;
            const uint8_t* row = ti.host_ptr + static_cast<size_t>(r) * static_cast<size_t>(nb) * 18u;
            for (int b = 0; b < nb; ++b) {
                const uint8_t* blk = row + static_cast<size_t>(b) * 18u;
                uint8_t qv[32];
                for (int i = 0; i < 16; ++i) {
                    qv[i] = static_cast<uint8_t>(blk[2 + i] & 15u);
                    qv[i + 16] = static_cast<uint8_t>(blk[2 + i] >> 4);
                }
                const size_t si = (static_cast<size_t>(b) * static_cast<size_t>(N) + static_cast<size_t>(gr)) * 2u;
                sc[si] = blk[0];
                sc[si + 1] = blk[1];
                for (int h = 0; h < 2; ++h) {
                    for (int sub = 0; sub < 2; ++sub) {
                        const size_t qi = (static_cast<size_t>((b * 2 + h) * 2 + sub) * static_cast<size_t>(N) +
                                           static_cast<size_t>(gr)) * 4u;
                        for (int j = 0; j < 4; ++j) {
                            const int base = h * 16 + sub * 8 + j;
                            qs[qi + static_cast<size_t>(j)] = static_cast<uint8_t>(qv[base] | (qv[base + 4] << 4));
                        }
                    }
                }
            }
        }
    }
    // One Q4_0_P weight from one or more Q4_0 tensors with the same K, stacked by output rows.
    static DevWeight upload_q40p(DeviceContext& dev, const std::vector<const TensorInfo*>& parts,
                                 std::vector<uint8_t>& stage) {
        const int K = static_cast<int>(parts.front()->ne[0]);
        int N = 0;
        for (const TensorInfo* t : parts) N += static_cast<int>(t->ne[1]);
        DevWeight w;
        w.type = GGML_Q4_0_P;
        w.N = N;
        w.K = K;
        w.n_experts = 1;
        w.row_bytes = ggml_row_bytes(w.type, static_cast<uint64_t>(K));
        w.expert_bytes = w.row_bytes * static_cast<size_t>(N);
        w.nbytes = w.expert_bytes;
        if (stage.size() < w.nbytes) stage.resize(w.nbytes);
        int row0 = 0;
        for (const TensorInfo* t : parts) {
            q40_rows_to_q40p(*t, row0, N, stage.data());
            row0 += static_cast<int>(t->ne[1]);
        }
        w.ptr = dev.alloc_dev<uint8_t>(w.nbytes);
        dev.q.memcpy(w.ptr, stage.data(), w.nbytes).wait();   // pageable source: wait before the stage is reused
        return w;
    }

    [[noreturn]] static void fail(const std::string& what) {
        throw std::invalid_argument("gemma4-assistant drafter: " + what);
    }

    // tp_devs (optional, TP > 1): every target card, tp_devs[0] == dev; when allow_auto_lm_shard is true
    // (or B70_GEMMA4_MTP_LM_SHARD=1), the LM head is vocab-sharded across TP ranks.
    Gemma4Mtp(DeviceContext& dev, const std::string& gguf_path, const Gemma4MtpTargetInfo& tgt,
              std::vector<DeviceContext>* tp_devs = nullptr, bool allow_auto_lm_shard = false) : path(gguf_path) {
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
        // draft() reads swa_window - 1 rows: at least one, and no more than the ring holds.
        swa_ring_cap = tgt.swa_ring_cap;
        if (swa_ring_cap != 0 && (swa_window < 2 || swa_ring_cap < swa_window))
            fail("SWA ring of " + std::to_string(swa_ring_cap) + " rows does not hold a sliding window of " +
                 std::to_string(swa_window));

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
        std::vector<uint8_t> pstage;   // Q4_0_P staging (pageable)
        const MappedFile* mf = &g.file;
        const bool planar = env_flag("B70_GEMMA4_MTP_PLANAR", true);
        auto up2d = [&](const TensorInfo& ti) {
            return (planar && q40p_eligible(ti)) ? upload_q40p(dev, {&ti}, pstage) : dev.upload_weight(ti, stage, mf);
        };
        // Shortlist: rows [0, S) of the tied head are contiguous in the GGUF, so a row slice is exact for them.
        lm_rows = vocab;
        const int shortlist = env_int("B70_GEMMA4_MTP_SHORTLIST", 0);
        if (shortlist >= 32 && shortlist < vocab) lm_rows = shortlist & ~31;
        const int tp = tp_devs ? static_cast<int>(tp_devs->size()) : 1;
        if (tp > 1 && &(*tp_devs)[0] != &dev) fail("TP card list does not start with the drafter's card");
        if (tp > 1 && lm_rows == vocab && tp <= MAX_SHARD_RANKS && (vocab % tp) == 0 && ((vocab / tp) % 32) == 0 &&
            env_flag("B70_GEMMA4_MTP_LM_SHARD", allow_auto_lm_shard)) {
            shard_tp = tp;
            shard_v = vocab / tp;
        }
        const bool lm_planar = env_flag("B70_GEMMA4_MTP_LM_PLANAR", true);
        auto planar_lm = [&](DeviceContext& d, DevWeight& w) {
            if (!lm_planar || w.type != GGML_Q6_K) return;
            struct TmpFree {
                DeviceContext& d;
                uint8_t* p = nullptr;
                ~TmpFree() { if (p) { try { d.q.wait(); sycl::free(p, d.ctx); } catch (...) {} } }
            } tf{d};
            size_t tmp_cap = 0;
            repack_kquant_dev_weight(d, w, tf.p, tmp_cap, /*q6k=*/true, /*q5k=*/false, /*q4k=*/false);
        };
        if (shard_tp > 1) {
            for (int r = 0; r < shard_tp; ++r) {
                DeviceContext& d = (*tp_devs)[static_cast<size_t>(r)];
                ShardRank& sr = shard_ranks[static_cast<size_t>(r)];
                sr.q = &d.q;
                if (!d.q.is_in_order()) fail("vocab-sharded LM head needs in-order queues");
                sr.lm = d.upload_weight_row_slice(te, r * shard_v, shard_v, stage, mf);
                planar_lm(d, sr.lm);
                if (r > 0) {
                    sr.d_h_in = d.alloc_dev<float>(static_cast<size_t>(n_embd));
                    sr.d_logits = d.alloc_dev<float>(static_cast<size_t>(shard_v));
                    sr.d_in = sr.d_h_in;
                }
                sr.d_pick_id = d.alloc_dev<int32_t>(1);
                sr.d_pick_val = d.alloc_dev<float>(1);
                sr.d_pick_rec = d.alloc_dev<PickRecord>(1);
                d.q.wait_and_throw();
            }
            tok_embd = shard_ranks[0].lm;
            lm_rows = shard_v;   // rank 0's scored rows (d_logits size)
            h_norm.assign(static_cast<size_t>(n_embd), 0.0f);
        } else {
            tok_embd = lm_rows < vocab ? dev.upload_weight_row_slice(te, 0, lm_rows, stage, mf)
                                       : dev.upload_weight(te, stage, mf);
            planar_lm(dev, tok_embd);
        }
        pre_proj = up2d(pre);
        post_proj = up2d(post);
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
            lw.wq = up2d(wq);
            lw.wo = up2d(g.require(p + "attn_output.weight"));
            const TensorInfo& gate = g.require(p + "ffn_gate.weight");
            if (gate.ne[1] != static_cast<uint64_t>(n_ff)) fail(p + "ffn_gate.weight rows != feed_forward_length");
            const TensorInfo& up = g.require(p + "ffn_up.weight");
            if (up.ne[0] != gate.ne[0] || up.ne[1] != gate.ne[1]) fail(p + "ffn_up.weight shape != ffn_gate.weight");
            lw.fused_gu = planar && env_flag("B70_GEMMA4_MTP_FUSE_GU", true) && q40p_eligible(gate) &&
                          q40p_eligible(up);
            if (lw.fused_gu) {
                lw.wgu = upload_q40p(dev, {&gate, &up}, pstage);
            } else {
                lw.wgate = up2d(gate);
                lw.wup = up2d(up);
            }
            lw.wdown = up2d(g.require(p + "ffn_down.weight"));
        }

        d_ids = dev.alloc_dev<int32_t>(MAX_DRAFT + 1);
        d_xh = dev.alloc_dev<float>(static_cast<size_t>(2) * n_embd_tgt);
        d_h = dev.alloc_dev<float>(static_cast<size_t>(n_embd_tgt));
        d_x = dev.alloc_dev<float>(static_cast<size_t>(n_embd));
        d_norm = dev.alloc_dev<float>(static_cast<size_t>(n_embd));
        d_tmp = dev.alloc_dev<float>(static_cast<size_t>(n_embd));
        d_q = dev.alloc_dev<float>(static_cast<size_t>(max_q));
        d_attn = dev.alloc_dev<float>(static_cast<size_t>(max_q));
#ifndef B70_XE_LPG
        size_t split_floats = 0;
        for (const auto& lw : layers)
            split_floats = std::max(split_floats, gqa_splitk_workspace_floats(
                1, std::numeric_limits<int>::max(), n_heads, lw.head_dim, lw.is_swa ? swa_window - 1 : 0));
        gqa_splitk_ws.reserve(dev.q, split_floats);
#endif
        d_gate = dev.alloc_dev<float>(static_cast<size_t>(2) * n_ff);   // [gate | up] when fused
        d_up = dev.alloc_dev<float>(static_cast<size_t>(n_ff));
        d_act = dev.alloc_dev<float>(static_cast<size_t>(n_ff));
        d_logits = dev.alloc_dev<float>(static_cast<size_t>(lm_rows));
        if (shard_tp > 1) {
            shard_ranks[0].d_logits = d_logits;
            shard_ranks[0].d_in = d_norm;
        }
        dev.q.wait_and_throw();   // every upload done before the mapping closes
    }

    // Load summary for the [Gemma4] spec line.
    std::string layout_summary() const {
        const Layer& l0 = layers[0];
        std::string s = std::string("lm=") + ggml_type_name(tok_embd.type) + "x" + std::to_string(lm_rows) +
                        (shard_tp > 1 ? "x" + std::to_string(shard_tp) + "(sharded)" : std::string()) +
                        " proj=" + ggml_type_name(pre_proj.type) + " q=" + ggml_type_name(l0.wq.type) +
                        " o=" + ggml_type_name(l0.wo.type);
        s += l0.fused_gu ? std::string(" gate+up=fused-") + ggml_type_name(l0.wgu.type)
                         : std::string(" gate/up=") + ggml_type_name(l0.wgate.type);
        s += std::string(" down=") + ggml_type_name(l0.wdown.type);
        s += post_fuse ? " post_fuse=on" : " post_fuse=off";
        if (shard_tp > 1) s += pick_record ? " pick_rec=on" : " pick_rec=off";
        if (shard_tp > 1) s += p2p_pick_on ? " p2p_pick=on" : " p2p_pick=off";
        return s;
    }

    // Wave-20C: bind disjoint tail P2P mailboxes from target's TPAllReduce allocation and run a two-step startup
    // broadcast+pick parity check vs host sharded_pick(). Falls back cleanly to host sharded_pick on any mismatch.
    void init_p2p_pick(const P2pPickBoxes& boxes) {
        p2p_pick_on = false;
        p2p_pick_seq_ = 0;
        p2p_boxes_ = {};
        if (!p2p_pick_env || shard_tp <= 1 || boxes.n_ranks != shard_tp || n_embd <= 0 || n_embd > kMtpP2pMaxNormElems)
            return;
        const auto supports_system = [](const auto& scopes) {
            return std::find(scopes.begin(), scopes.end(), sycl::memory_scope::system) != scopes.end();
        };
        const auto aligned64 = [](const void* p) { return (reinterpret_cast<uintptr_t>(p) & 63u) == 0u; };
        for (int r = 0; r < shard_tp; ++r) {
            const size_t ri = static_cast<size_t>(r);
            if (!shard_ranks[ri].q || !shard_ranks[ri].q->is_in_order()) return;
            const sycl::device dev_r = shard_ranks[ri].q->get_device();
            if (!supports_system(dev_r.get_info<sycl::info::device::atomic_memory_scope_capabilities>()) ||
                !supports_system(dev_r.get_info<sycl::info::device::atomic_fence_scope_capabilities>()))
                return;
            if (!aligned64(boxes.own_box[ri])) return;
            if (r > 0 && (!aligned64(boxes.peer_box[0][ri]) || !aligned64(boxes.peer_box[ri][0]) ||
                          !shard_ranks[ri].d_h_in))
                return;
        }
        sycl::queue& q0 = *shard_ranks[0].q;
        auto drain_all = [&]() {
            for (int r = 0; r < shard_tp; ++r) shard_ranks[static_cast<size_t>(r)].q->wait_and_throw();
        };
        auto zero_mailboxes = [&]() {
            for (int r = 0; r < shard_tp; ++r) {
                shard_ranks[static_cast<size_t>(r)].q->memset(
                    boxes.own_box[static_cast<size_t>(r)], 0, kMtpP2pMailboxFloats * sizeof(uint32_t));
            }
            drain_all();
        };
        struct DrainGuard {
            Gemma4Mtp& self;
            bool disarm = false;
            ~DrainGuard() {
                if (disarm) return;
                for (int r = 0; r < self.shard_tp; ++r) {
                    if (self.shard_ranks[static_cast<size_t>(r)].q) {
                        try { self.shard_ranks[static_cast<size_t>(r)].q->wait(); } catch (...) {}
                    }
                }
            }
        };

        // Pre-allocate all probe host storage before queuing any asynchronous transfers.
        const size_t nbytes = static_cast<size_t>(n_embd) * sizeof(float);
        std::array<std::vector<float>, 2> test_norms{
            std::vector<float>(static_cast<size_t>(n_embd)),
            std::vector<float>(static_cast<size_t>(n_embd)),
        };
        for (int i = 0; i < n_embd; ++i) {
            test_norms[0][static_cast<size_t>(i)] = static_cast<float>((i % 17) - 8) * 0.0625f;
            test_norms[1][static_cast<size_t>(i)] = static_cast<float>((i % 23) - 11) * -0.05f;
        }
        std::vector<std::vector<float>> peer_norms(static_cast<size_t>(shard_tp));
        for (int r = 1; r < shard_tp; ++r) peer_norms[static_cast<size_t>(r)].resize(static_cast<size_t>(n_embd));
        std::array<int32_t, 2> host_ids{-1, -1}, p2p_ids{-2, -2};
        std::array<std::array<int32_t, MAX_SHARD_RANKS>, 2> host_shard_ids{}, p2p_shard_ids{};
        std::array<std::array<uint32_t, MAX_SHARD_RANKS>, 2> host_shard_vals{}, p2p_shard_vals{};

        p2p_boxes_ = boxes;
        try {
            DrainGuard drain_guard{*this};
            for (int step = 0; step < 2; ++step) {
                q0.memcpy(d_norm, test_norms[static_cast<size_t>(step)].data(), nbytes);
                q0.memset(d_ids, 0, static_cast<size_t>(MAX_DRAFT + 1) * sizeof(int32_t));
                q0.wait_and_throw();
                sharded_pick(q0, step, false);
                q0.memcpy(&host_ids[static_cast<size_t>(step)], d_ids + step + 1, sizeof(int32_t));
                q0.wait_and_throw();
                for (int r = 0; r < shard_tp; ++r) {
                    const size_t ri = static_cast<size_t>(r);
                    host_shard_ids[static_cast<size_t>(step)][ri] = pick_record ? h_pick_rec[ri].id : h_pick_id[ri];
                    const float fv = pick_record ? h_pick_rec[ri].val : h_pick_val[ri];
                    std::memcpy(&host_shard_vals[static_cast<size_t>(step)][ri], &fv, sizeof(uint32_t));
                }
            }

            zero_mailboxes();
            std::array<PickRecord, 2> rec0_probe{};
            std::array<std::array<uint32_t, MAX_SHARD_RANKS * 3u>, 2> slot_reads{};
            for (int step = 0; step < 2; ++step) {
                q0.memcpy(d_norm, test_norms[static_cast<size_t>(step)].data(), nbytes);
                q0.memset(d_ids, 0, static_cast<size_t>(MAX_DRAFT + 1) * sizeof(int32_t));
                q0.wait_and_throw();
                sharded_pick_p2p_submit(q0, step, false);
                q0.memcpy(&p2p_ids[static_cast<size_t>(step)], d_ids + step + 1, sizeof(int32_t));
                q0.memcpy(&rec0_probe[static_cast<size_t>(step)], shard_ranks[0].d_pick_rec, sizeof(PickRecord));
                for (int r = 1; r < shard_tp; ++r) {
                    const size_t base = kMtpP2pPickSlotBase + static_cast<size_t>(r) * kMtpP2pPickSlotStride;
                    q0.memcpy(&slot_reads[static_cast<size_t>(step)][static_cast<size_t>(r) * 3u],
                              boxes.own_box[0] + base, 3u * sizeof(uint32_t));
                }
                q0.memcpy(&h_p2p_timeout_[0], boxes.own_box[0] + kMtpP2pTimeoutWord, sizeof(uint32_t));
                for (int r = 1; r < shard_tp; ++r) {
                    const size_t ri = static_cast<size_t>(r);
                    sycl::queue& rq = *shard_ranks[ri].q;
                    if (step == 1) rq.memcpy(peer_norms[ri].data(), shard_ranks[ri].d_h_in, nbytes);
                    rq.memcpy(&h_p2p_timeout_[ri], boxes.own_box[ri] + kMtpP2pTimeoutWord, sizeof(uint32_t));
                }
                drain_all();
                for (int r = 0; r < shard_tp; ++r) {
                    if (h_p2p_timeout_[static_cast<size_t>(r)] != 0u) {
                        throw std::runtime_error("probe step timeout");
                    }
                }
            }

            bool ok = true;
            for (int step = 0; step < 2; ++step) {
                const size_t si = static_cast<size_t>(step);
                if (p2p_ids[si] != host_ids[si]) ok = false;
                p2p_shard_ids[si][0] = rec0_probe[si].id;
                std::memcpy(&p2p_shard_vals[si][0], &rec0_probe[si].val, sizeof(uint32_t));
                for (int r = 1; r < shard_tp; ++r) {
                    const size_t ri = static_cast<size_t>(r);
                    p2p_shard_ids[si][ri] = static_cast<int32_t>(slot_reads[si][ri * 3u + 0u]);
                    p2p_shard_vals[si][ri] = slot_reads[si][ri * 3u + 1u];
                }
                for (int r = 0; r < shard_tp; ++r) {
                    const size_t ri = static_cast<size_t>(r);
                    if (p2p_shard_ids[si][ri] != host_shard_ids[si][ri] ||
                        p2p_shard_vals[si][ri] != host_shard_vals[si][ri]) {
                        ok = false;
                    }
                }
            }
            for (int r = 1; r < shard_tp; ++r) {
                if (std::memcmp(peer_norms[static_cast<size_t>(r)].data(), test_norms[1].data(), nbytes) != 0)
                    ok = false;
            }
            zero_mailboxes();
            q0.memset(d_norm, 0, nbytes);
            q0.memset(d_ids, 0, static_cast<size_t>(MAX_DRAFT + 1) * sizeof(int32_t));
            for (int r = 1; r < shard_tp; ++r) shard_ranks[static_cast<size_t>(r)].q->memset(shard_ranks[static_cast<size_t>(r)].d_h_in, 0, nbytes);
            drain_all();
            p2p_pick_seq_ = 0;
            h_p2p_timeout_.fill(0u);
            drain_guard.disarm = true;
            if (!ok) {
                std::fprintf(stderr,
                             "[gemma4-assistant] WARN: MTP P2P pick probe mismatch (host=[%d,%d], p2p=[%d,%d]); "
                             "using host sharded_pick\n",
                             host_ids[0], host_ids[1], p2p_ids[0], p2p_ids[1]);
                p2p_boxes_ = {};
                return;
            }
            p2p_pick_on = true;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[gemma4-assistant] WARN: MTP P2P pick init failed (%s); using host sharded_pick\n",
                         e.what());
            p2p_pick_on = false;
            p2p_pick_seq_ = 0;
            p2p_boxes_ = {};
        }
    }

    // Wave-14A: one draft step's vocab-sharded LM head. Rank 0's d_norm row (n_embd floats) goes to the other cards
    // through pageable host memory; every rank scores its shard, takes the shard argmax (lowest id among equal
    // maxima) and gathers that logit; the host keeps the lowest rank among equal maxima (NaN never wins), writes the
    // global id to d_ids[s + 1] on rank 0, and (with_post) the next step's h is computed while the shards run.
    struct Gemma4MtpPickGatherKernel {
        const float* L;
        const int32_t* pid;
        float* pval;
        size_t V;
        auto get(sycl::ext::oneapi::experimental::properties_tag) const {
            return sycl::ext::oneapi::experimental::properties{
                sycl::ext::intel::experimental::grf_size<128>,
                sycl::ext::oneapi::experimental::sub_group_size<16>};
        }
        void operator()(sycl::nd_item<1> it) const {
            if (it.get_global_id(0) != 0) return;
            const int32_t idx = pid[0];
            const size_t clamped = (idx >= 0 && static_cast<size_t>(idx) < V) ? static_cast<size_t>(idx) : 0u;
            pval[0] = L[clamped];
        }
    };
    // Wave-19E (#277): launch_argmax_batched (B = 1) + Gemma4MtpPickGatherKernel in one work-group. Same scan
    // (-1e38f start, strict >), same SLM tree (larger value, or equal value and lower id), and the record's val is
    // the RAW L[clamped idx] like the gather (not the reduction's smax[0]): an all-NaN or all-<= -1e38f shard
    // reports L[0] exactly as before, so the host comparator sees identical (id, logit bits).
    struct Gemma4MtpShardPickRecordKernel {
        static constexpr int WG = 256;
        const float* L;
        PickRecord* out;
        int V;
        sycl::local_accessor<float, 1> smax;
        sycl::local_accessor<int32_t, 1> sidx;
        auto get(sycl::ext::oneapi::experimental::properties_tag) const {
            return sycl::ext::oneapi::experimental::properties{
                sycl::ext::intel::experimental::grf_size<128>,
                sycl::ext::oneapi::experimental::sub_group_size<16>};
        }
        void operator()(sycl::nd_item<1> it) const {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
            const int tid = static_cast<int>(it.get_local_id(0));
            float best_v = -1e38f;
            int32_t best_i = 0;
            for (int i = tid; i < V; i += WG) {
                const float v = L[i];
                if (v > best_v) { best_v = v; best_i = i; }
            }
            smax[tid] = best_v;
            sidx[tid] = best_i;
            it.barrier(sycl::access::fence_space::local_space);
            for (int stride = WG / 2; stride > 0; stride >>= 1) {
                if (tid < stride) {
                    const float ov = smax[tid + stride];
                    const int32_t oi = sidx[tid + stride];
                    if (ov > smax[tid] || (ov == smax[tid] && oi < sidx[tid])) {
                        smax[tid] = ov;
                        sidx[tid] = oi;
                    }
                }
                it.barrier(sycl::access::fence_space::local_space);
            }
            if (tid == 0) {
                const int32_t idx = sidx[0];
                const size_t clamped =
                    (idx >= 0 && static_cast<size_t>(idx) < static_cast<size_t>(V)) ? static_cast<size_t>(idx) : 0u;
                PickRecord rec;
                rec.id = idx;
                rec.val = L[clamped];
                out[0] = rec;
            }
        }
    };
    void shard_score(ShardRank& sr, int r) {
        sycl::queue& rq = *sr.q;
        launch_gemm(rq, sr.lm.type, sr.lm.ptr, sr.d_in, sr.d_logits, shard_v, n_embd, 1);
        if (pick_record) {
            constexpr int WG = Gemma4MtpShardPickRecordKernel::WG;
            const float* L = sr.d_logits;
            PickRecord* rec = sr.d_pick_rec;
            const int V = shard_v;
            prof_emit(rq.submit([&](sycl::handler& h) {
                sycl::local_accessor<float, 1> smax(WG, h);
                sycl::local_accessor<int32_t, 1> sidx(WG, h);
                h.parallel_for(sycl::nd_range<1>(WG, WG), Gemma4MtpShardPickRecordKernel{L, rec, V, smax, sidx});
            }));
            rq.memcpy(&h_pick_rec[static_cast<size_t>(r)], sr.d_pick_rec, sizeof(PickRecord));
            return;
        }
        launch_argmax(rq, sr.d_logits, shard_v, sr.d_pick_id);
        rq.parallel_for(sycl::nd_range<1>(16, 16),
                        Gemma4MtpPickGatherKernel{sr.d_logits, sr.d_pick_id, sr.d_pick_val, static_cast<size_t>(shard_v)});
        rq.memcpy(&h_pick_id[static_cast<size_t>(r)], sr.d_pick_id, sizeof(int32_t));
        rq.memcpy(&h_pick_val[static_cast<size_t>(r)], sr.d_pick_val, sizeof(float));
    }
    void sharded_pick_p2p_submit(sycl::queue& q, int s, bool with_post) {
        if (!q.is_in_order()) throw std::runtime_error("gemma4 MTP: sharded P2P pick needs an in-order queue");
        if (p2p_pick_seq_ == UINT32_MAX) p2p_pick_seq_ = 0;
        const uint32_t seq = ++p2p_pick_seq_;
        constexpr int BCAST_WG = Gemma4MtpP2pBroadcastNormKernel::WG;
        constexpr int WAIT_WG = Gemma4MtpP2pWaitNormKernel::WG;
        constexpr int PICK_WG = Gemma4MtpShardPickP2pPublishKernel::WG;
        constexpr int MERGE_WG = Gemma4MtpP2pMergePickKernel::WG;

        // 1. Push d_norm over Level Zero P2P to every peer's own_box[0..n_embd) and release norm_seq_word = seq.
        std::array<uint32_t*, MAX_SHARD_RANKS> peer_boxes0{};
        for (int r = 1; r < shard_tp; ++r) peer_boxes0[static_cast<size_t>(r)] = p2p_boxes_.peer_box[0][static_cast<size_t>(r)];
        const float* norm_src = d_norm;
        uint32_t* own_box0 = p2p_boxes_.own_box[0];
        const int E = n_embd;
        const int world = shard_tp;
        prof_emit(q.parallel_for(
            sycl::nd_range<1>(BCAST_WG, BCAST_WG),
            Gemma4MtpP2pBroadcastNormKernel{norm_src, own_box0, peer_boxes0, E, world, seq}));

        // 2. Peer ranks wait on local norm_seq_word, copy acquired norm into local d_h_in (zeroing on timeout),
        //    run their vocab GEMV + fused argmax, and push (id, val, seq).
        for (int r = 1; r < shard_tp; ++r) {
            const size_t ri = static_cast<size_t>(r);
            ShardRank& sr = shard_ranks[ri];
            sycl::queue& rq = *sr.q;
            uint32_t* own_box_r = p2p_boxes_.own_box[ri];
            uint32_t* peer_box_r0 = p2p_boxes_.peer_box[ri][0];
            rq.parallel_for(sycl::nd_range<1>(WAIT_WG, WAIT_WG),
                            Gemma4MtpP2pWaitNormKernel{own_box_r, sr.d_h_in, E, seq});
            launch_gemm(rq, sr.lm.type, sr.lm.ptr, sr.d_in, sr.d_logits, shard_v, E, 1);
            const float* L = sr.d_logits;
            const int V = shard_v;
            rq.submit([&](sycl::handler& h) {
                sycl::local_accessor<float, 1> smax(PICK_WG, h);
                sycl::local_accessor<int32_t, 1> sidx(PICK_WG, h);
                h.parallel_for(sycl::nd_range<1>(PICK_WG, PICK_WG),
                               Gemma4MtpShardPickP2pPublishKernel{L, own_box_r, peer_box_r0, V, r, seq, smax, sidx});
            });
        }

        // 3. Rank 0 runs its vocab GEMV + PickRecord + optional post_proj in parallel, then merges on GPU into d_ids[s+1].
        ShardRank& sr0 = shard_ranks[0];
        launch_gemm(q, sr0.lm.type, sr0.lm.ptr, sr0.d_in, sr0.d_logits, shard_v, E, 1);
        const float* L0 = sr0.d_logits;
        PickRecord* rec0 = sr0.d_pick_rec;
        const int V0 = shard_v;
        prof_emit(q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> smax(PICK_WG, h);
            sycl::local_accessor<int32_t, 1> sidx(PICK_WG, h);
            h.parallel_for(sycl::nd_range<1>(PICK_WG, PICK_WG),
                           Gemma4MtpShardPickRecordKernel{L0, rec0, V0, smax, sidx});
        }));
        if (with_post) launch_gemm(q, post_proj.type, post_proj.ptr, d_norm, d_h, n_embd_tgt, E, 1);
        int32_t* out_id = d_ids + s + 1;
        prof_emit(q.parallel_for(
            sycl::nd_range<1>(MERGE_WG, MERGE_WG),
            Gemma4MtpP2pMergePickKernel{own_box0, reinterpret_cast<const Gemma4MtpP2pPickRecord*>(rec0), out_id, world,
                                       V0, seq}));
    }
    void sharded_pick(sycl::queue& q, int s, bool with_post) {
        if (!q.is_in_order()) throw std::runtime_error("gemma4 MTP: sharded LM head needs an in-order queue");
        const size_t hbytes = static_cast<size_t>(n_embd) * sizeof(float);
        sycl::event norm_out = q.memcpy(h_norm.data(), d_norm, hbytes);
        shard_score(shard_ranks[0], 0);
        if (with_post) launch_gemm(q, post_proj.type, post_proj.ptr, d_norm, d_h, n_embd_tgt, n_embd, 1);
        norm_out.wait_and_throw();
        for (int r = 1; r < shard_tp; ++r) {
            ShardRank& sr = shard_ranks[static_cast<size_t>(r)];
            sr.q->memcpy(sr.d_h_in, h_norm.data(), hbytes);
            shard_score(sr, r);
        }
        for (int r = 0; r < shard_tp; ++r) shard_ranks[static_cast<size_t>(r)].q->wait_and_throw();
        auto id_at = [&](int r) {
            const size_t i = static_cast<size_t>(r);
            return pick_record ? h_pick_rec[i].id : h_pick_id[i];
        };
        auto val_at = [&](int r) {
            const size_t i = static_cast<size_t>(r);
            return pick_record ? h_pick_rec[i].val : h_pick_val[i];
        };
        int best = 0;
        for (int r = 1; r < shard_tp; ++r) {
            const float v = val_at(r), bv = val_at(best);
            if (v > bv || (std::isnan(bv) && !std::isnan(v))) best = r;
        }
        h_draft_ids[static_cast<size_t>(s + 1)] = id_at(best) + best * shard_v;
        q.memcpy(d_ids + s + 1, &h_draft_ids[static_cast<size_t>(s + 1)], sizeof(int32_t));
    }

    // Draft k tokens after `pending_tok` (to be written by the target at position P = cur_pos) using d_h, which
    // the caller filled with the target's post-output_norm hidden row of the token before. Writes out_drafts[0..k).
    // One host sync. target_emb = the TARGET's token_embd (row-major, never repacked).
    // pr (B70_PROF=1 only, else nullptr): mtp_draft_proj / mtp_draft_layers / mtp_draft_lmhead buckets.
    void draft(sycl::queue& q, const DevWeight& target_emb, int32_t pending_tok, int P, int k, int32_t* out_drafts,
               ProfAccum* pr = nullptr) {
        if (k <= 0) return;
        if (k > MAX_DRAFT) throw std::invalid_argument("gemma4 MTP: draft depth > 4");
        if (P <= 0) throw std::invalid_argument("gemma4 MTP: nothing in the target KV to attend to");
        const float emb_scale = std::sqrt(static_cast<float>(n_embd_tgt));
        const bool fused = post_fuse && q.is_in_order();   // Wave-15K (see post_fuse)
        const bool using_p2p_pick = shard_tp > 1 && p2p_pick_on;
        struct P2pDraftGuard {
            Gemma4Mtp& self;
            sycl::queue& q0;
            bool active;
            bool committed = false;
            ~P2pDraftGuard() {
                if (!active || committed) return;
                self.p2p_pick_on = false;
                try { q0.wait(); } catch (...) {}
                for (int r = 0; r < self.shard_tp; ++r) {
                    if (self.shard_ranks[static_cast<size_t>(r)].q) {
                        try { self.shard_ranks[static_cast<size_t>(r)].q->wait(); } catch (...) {}
                    }
                }
            }
        } p2p_guard{*this, q, using_p2p_pick};
        h_pending_tok = pending_tok;
        q.memcpy(d_ids, &h_pending_tok, sizeof(int32_t));
        for (int s = 0; s < k; ++s) {
            // x0 = target.tok_embd[tok] * sqrt(n_embd_target); xh = [x0, h]
            {
                Gemma4ProfSpan _(q, pr, "mtp_draft_proj");
                launch_embed_lookup(q, target_emb.type, target_emb.ptr, d_ids + s, d_xh, 1, n_embd_tgt, emb_scale);
                q.memcpy(d_xh + n_embd_tgt, d_h, static_cast<size_t>(n_embd_tgt) * sizeof(float));
                launch_gemm(q, pre_proj.type, pre_proj.ptr, d_xh, d_x, n_embd, 2 * n_embd_tgt, 1);
            }
            Gemma4ProfSpan layers_span(q, pr, "mtp_draft_layers");
            for (int l = 0; l < N_LAYERS; ++l) {
                const Layer& lw = layers[l];
                const Gemma4MtpKvView& kv = lw.is_swa ? kv_swa : kv_full;
                const int q_dim = n_heads * lw.head_dim;
                // Fused: the previous layer's FFN tail already wrote d_norm = rmsnorm(d_x, attn_norm).
                if (!fused || l == 0) launch_rmsnorm(q, d_x, lw.attn_norm, d_norm, 1, n_embd, rms_eps);
                launch_gemm(q, lw.wq.type, lw.wq.ptr, d_norm, d_q, q_dim, n_embd, 1);
                launch_head_rmsnorm(q, d_q, lw.q_norm, 1, n_heads, lw.head_dim, rms_eps);
                launch_rope(q, d_q, 1, n_heads, lw.head_dim, lw.rope_dim, P, lw.rope_theta, true,
                            lw.is_swa ? nullptr : rope_freqs);
                // Row at pos0 = P - 1 reads cells [0, P); a window of swa_window - 1 gives llama's mask for a query
                // at P (p - p0 < n_swa) over the cells that exist.
                const int win = lw.is_swa ? swa_window - 1 : 0;
                // On the target's ring, rows that do not wrap are read by the same kernels at a position rebased by a
                // multiple of cap (same window length, so the same route and bits as linear K/V). Wrapped rows go to the
                // ring kernel, which may round differently from split-K: that can change a draft, never a target token.
                int kv_pos0 = P - 1;
                bool on_ring = false;
                if (lw.is_swa && swa_ring_cap > 0) {
                    const auto live = gemma4_ring::native::read_span(P - 1, 1, win, swa_ring_cap);
                    if (!live.ok) throw std::runtime_error("gemma4 MTP: SWA ring span does not fit cap");
                    on_ring = live.wraps;
                    kv_pos0 = live.direct_pos0;
                }
                if (on_ring) {
                    if (kv.k_q8) {
                        prof_emit(gemma4_ring::native::launch_gqa_attn_ring_auto<true, false>(
                            q, d_q, nullptr, nullptr, kv.k_q8, kv.k_sc, kv.v_q8, kv.v_sc, d_attn, 1, P - 1, nullptr, nullptr,
                            swa_ring_cap, n_heads, lw.n_kv_heads, lw.head_dim, 1.0f, win));
                    } else {
                        prof_emit(gemma4_ring::native::launch_gqa_attn_ring_auto<false, false>(
                            q, d_q, kv.k_f16, kv.v_f16, nullptr, nullptr, nullptr, nullptr, d_attn, 1, P - 1, nullptr, nullptr,
                            swa_ring_cap, n_heads, lw.n_kv_heads, lw.head_dim, 1.0f, win));
                    }
                } else if (kv.k_q8) {
                    launch_gqa_attn_impl<true>(q, d_q, nullptr, nullptr, kv.k_q8, kv.k_sc, kv.v_q8, kv.v_sc, d_attn,
                                               1, kv_pos0, n_heads, lw.n_kv_heads, lw.head_dim, 1.0f, win, nullptr, 0, &gqa_splitk_ws,
                                               kernel_plan::ops_dispatch_plan<true>());
                } else {
                    launch_gqa_attn_impl<false>(q, d_q, kv.k_f16, kv.v_f16, nullptr, nullptr, nullptr, nullptr, d_attn,
                                                1, kv_pos0, n_heads, lw.n_kv_heads, lw.head_dim, 1.0f, win, nullptr, 0, &gqa_splitk_ws,
                                                kernel_plan::ops_dispatch_plan<false>());
                }
                launch_gemm(q, lw.wo.type, lw.wo.ptr, d_attn, d_tmp, n_embd, q_dim, 1);
                if (fused) {
                    launch_gemma4_mtp_tail_norm(q, d_x, d_tmp, lw.post_attn_norm, nullptr, lw.ffn_norm, d_norm, 1,
                                                n_embd, rms_eps);
                } else {
                    launch_rmsnorm(q, d_tmp, lw.post_attn_norm, d_norm, 1, n_embd, rms_eps);
                    launch_add_inplace(q, d_x, d_norm, static_cast<size_t>(n_embd));
                    launch_rmsnorm(q, d_x, lw.ffn_norm, d_norm, 1, n_embd, rms_eps);
                }
                if (lw.fused_gu) {
                    launch_gemm(q, lw.wgu.type, lw.wgu.ptr, d_norm, d_gate, 2 * n_ff, n_embd, 1);
                    launch_geglu(q, d_gate, d_gate + n_ff, d_act, 1, n_ff);
                } else {
                    launch_gemm(q, lw.wgate.type, lw.wgate.ptr, d_norm, d_gate, n_ff, n_embd, 1);
                    launch_gemm(q, lw.wup.type, lw.wup.ptr, d_norm, d_up, n_ff, n_embd, 1);
                    launch_geglu(q, d_gate, d_up, d_act, 1, n_ff);
                }
                launch_gemm(q, lw.wdown.type, lw.wdown.ptr, d_act, d_tmp, n_embd, n_ff, 1);
                if (fused) {
                    const float* next_norm = l + 1 < N_LAYERS ? layers[l + 1].attn_norm : output_norm;
                    launch_gemma4_mtp_tail_norm(q, d_x, d_tmp, lw.post_ffn_norm, lw.out_scale, next_norm, d_norm, 1,
                                                n_embd, rms_eps);
                } else {
                    launch_rmsnorm(q, d_tmp, lw.post_ffn_norm, d_norm, 1, n_embd, rms_eps);
                    launch_add_inplace(q, d_x, d_norm, static_cast<size_t>(n_embd));
                    launch_scale_by_dev_scalar(q, d_x, lw.out_scale, static_cast<size_t>(n_embd));
                }
            }
            if (!fused) launch_rmsnorm(q, d_x, output_norm, d_norm, 1, n_embd, rms_eps);
            layers_span.end();
            if (shard_tp > 1) {
                // The post_projection is enqueued behind rank 0's shard so it overlaps the other cards' shards
                // (inside the mtp_draft_lmhead bucket in this mode).
                Gemma4ProfSpan _(q, pr, "mtp_draft_lmhead");
                if (using_p2p_pick) {
                    sharded_pick_p2p_submit(q, s, s + 1 < k);
                } else {
                    sharded_pick(q, s, s + 1 < k);
                }
                continue;
            }
            {
                Gemma4ProfSpan _(q, pr, "mtp_draft_lmhead");
                launch_gemm(q, tok_embd.type, tok_embd.ptr, d_norm, d_logits, lm_rows, n_embd, 1);
                launch_argmax(q, d_logits, lm_rows, d_ids + s + 1);
            }
            if (s + 1 < k) {
                Gemma4ProfSpan _(q, pr, "mtp_draft_proj");
                launch_gemm(q, post_proj.type, post_proj.ptr, d_norm, d_h, n_embd_tgt, n_embd, 1);
            }
        }
        q.memcpy(out_drafts, d_ids + 1, static_cast<size_t>(k) * sizeof(int32_t));
        if (using_p2p_pick) {
            q.memcpy(&h_p2p_timeout_[0], p2p_boxes_.own_box[0] + kMtpP2pTimeoutWord, sizeof(uint32_t));
            for (int r = 1; r < shard_tp; ++r) {
                const size_t ri = static_cast<size_t>(r);
                shard_ranks[ri].q->memcpy(&h_p2p_timeout_[ri], p2p_boxes_.own_box[ri] + kMtpP2pTimeoutWord,
                                          sizeof(uint32_t));
            }
            for (int r = 0; r < shard_tp; ++r) shard_ranks[static_cast<size_t>(r)].q->wait_and_throw();
            for (int r = 0; r < shard_tp; ++r) {
                if (h_p2p_timeout_[static_cast<size_t>(r)] != 0u) {
                    throw std::runtime_error("gemma4 MTP: P2P pick mailbox timeout (rank " + std::to_string(r) + ")");
                }
            }
            p2p_guard.committed = true;
            return;
        }
        q.wait_and_throw();
    }
};

} // namespace b70
