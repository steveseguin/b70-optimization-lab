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
//
// Multi-slot (B70_GEMMA4_WIDE_MTP, tp == 1): draft_wide() drafts k tokens for B slots at once, each slot with the tokens
// draft() gives it alone. Gemma4Graph::forward_wide_batch_mtp verifies them in one pass.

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
#include <memory>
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

// The same K/V for all slots of a wide batch: kv points at slot 0, and slot s starts slot_kv_cap rows further per s.
// Linear K/V (static or VMM): slot_kv_cap = the slot context. SWA ring: slot_kv_cap = the ring cap.
struct Gemma4MtpWideKvView {
    Gemma4MtpKvView kv;
    int slot_kv_cap = 0;
};

#ifndef B70_XE_LPG
#define B70_GEMMA4_HAS_WIDE_MTP 1   // draft_wide() and the per-slot state of Gemma4Graph are in this build
// Keeps one host end of asynchronous copies alive until they are known to be complete. Make it before the first copy (if
// that throws, nothing is in flight) and call done() after the wait. Without done() the destructor drains the queue. If that
// fails too, the copies may still run: the buffer goes to the quarantine and member_owner is empty, so its user makes a new one.
template <class T>
class WideHostDmaGuard {
public:
    WideHostDmaGuard(sycl::queue& q, std::shared_ptr<T>& member_owner, uint64_t ctx_id)
        : q_(q), member_owner_(member_owner), ticket_(::b70::dma::DmaQuarantine::prepare_host_owner(member_owner, ctx_id)) {}
    ~WideHostDmaGuard() {
        if (done_) return;
        try {
            q_.wait();
        } catch (...) {
            ::b70::dma::DmaQuarantine::global().commit_host_owner_noexcept(ticket_);
            member_owner_.reset();
        }
    }
    void done() noexcept { done_ = true; }
    WideHostDmaGuard(const WideHostDmaGuard&) = delete;
    WideHostDmaGuard& operator=(const WideHostDmaGuard&) = delete;

private:
    sycl::queue& q_;
    std::shared_ptr<T>& member_owner_;
    ::b70::dma::HostOwnerTicket ticket_;
    bool done_ = false;
};

// rollback() frees what dev has allocated since. Only for buffers that no launch or copy has seen.
struct Gemma4WideAllocMark {
    DeviceContext& dev;
    const size_t n_allocs, vram_bytes;
    explicit Gemma4WideAllocMark(DeviceContext& d) : dev(d), n_allocs(d.allocs.size()), vram_bytes(d.total_vram_bytes) {}
    void rollback() noexcept {
        while (dev.allocs.size() > n_allocs) {
            try {
                sycl::free(dev.allocs.back(), dev.ctx);
            } catch (...) {
                return;   // still registered and charged: the teardown of dev frees the rest
            }
            dev.allocs.pop_back();
        }
        dev.total_vram_bytes = vram_bytes;
    }
};

// BEGIN Gemma4 wide MTP kernels
// Split-K attention of B query rows, each on its own slot and position: one 128-lane work-group per (batch row, head).
// Row m attends to the logical cells [P - len, P) of slot d_slot[m], with P = d_P[m] and len = min(P, window) (window 0:
// all P cells). IsRing: cell t is in row t % slot_kv_cap of the slot, else in row t.
// The bits are those of GqaSplitKPartKernel + GqaSplitKMergeKernel at M = 1, pos0 = P - 1: the same splits, lanes,
// expressions and merge order, with the partials in SLM. Subgroup g runs splits g, g + 8, ...; subgroup 0 merges.
template <bool Q8, bool IsRing, int HD = 256>
struct Gemma4MtpWideAttnKernel {
    static_assert(HD == 256 || HD == 512);
    static constexpr int SG = 16;
    static constexpr int NSG = 8;
    static constexpr int WG = NSG * SG;
    static constexpr int CHUNKS = HD / (SG * 8);

    const float* Q;                  // [B, n_heads, HD]
    Gemma4MtpWideKvView view;
    float* out;                      // [B, n_heads, HD]
    const int32_t *d_slot, *d_P;     // [B]
    int n_heads, window;
    float scale;
    sycl::local_accessor<float, 1> part_o;    // [max_splits * HD]
    sycl::local_accessor<float, 1> part_ms;   // [max_splits * 2]: (max, sum)

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<SG>};
    }

    void operator()(sycl::nd_item<1> it) const {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
        using h8 = sycl::vec<sycl::half, 8>;
        using i8x8 = sycl::vec<int8_t, 8>;
        const auto sg = it.get_sub_group();
        const int g = static_cast<int>(it.get_group(0));
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int m = g / n_heads, h = g % n_heads;
        const Gemma4MtpKvView& kv = view.kv;
        const int cap = view.slot_kv_cap;
        const int P = d_P[m];
        const int len = (window > 0 && P > window) ? window : P;
        const int start = P - len;
        const int row0 = IsRing ? static_cast<int>(gemma4_ring::native::ring_row(static_cast<uint32_t>(start),
                                                                                static_cast<uint32_t>(cap))) : start;
        const size_t base = static_cast<size_t>(d_slot[m]) * static_cast<size_t>(cap);
        const int n_splits = sycl::max(1, detail::gqa_splitk_row_splits(len, n_heads, HD));
        const int block = (len + n_splits - 1) / n_splits;
        const int kv_dim = kv.n_kv_heads * HD;
        const int kvh = h / (n_heads / kv.n_kv_heads);
        const size_t head_idx = static_cast<size_t>(g);

        const float* qp = Q + head_idx * HD;
        float q_reg[CHUNKS * 8];
        #pragma unroll
        for (int c = 0; c < CHUNKS; ++c) {
            #pragma unroll
            for (int e = 0; e < 8; ++e) q_reg[c * 8 + e] = qp[c * 128 + lane * 8 + e];
        }

        for (int sp = sg_id; sp < n_splits; sp += NSG) {
            const int k0 = sp * block;
            const int k1 = sycl::min(len, k0 + block);
            if (k0 >= k1) {   // no keys: the merge skips a part whose sum is 0
                if (lane == 0) { part_ms[sp * 2] = -1e38f; part_ms[sp * 2 + 1] = 0.0f; }
                continue;
            }
            float acc[CHUNKS * 8];
            #pragma unroll
            for (int j = 0; j < CHUNKS * 8; ++j) acc[j] = 0.0f;
            float max_s = -std::numeric_limits<float>::infinity();
            float sum_e = 0.0f;
            for (int k = k0; k < k1; ++k) {
                int row = row0 + k;
                if constexpr (IsRing) { if (row >= cap) row -= cap; }
                const size_t t = base + static_cast<size_t>(row);
                const size_t kv_off = t * kv_dim + static_cast<size_t>(kvh) * HD;
                float dot = 0.0f;
                h8 vf16[CHUNKS];
                i8x8 vq8[CHUNKS];
                float vscale[CHUNKS];
                if constexpr (!Q8) {
                    #pragma unroll
                    for (int c = 0; c < CHUNKS; ++c) {
                        const int d = c * 128 + lane * 8;
                        const h8 key = *reinterpret_cast<const h8*>(kv.k_f16 + kv_off + d);
                        vf16[c] = *reinterpret_cast<const h8*>(kv.v_f16 + kv_off + d);
                        #pragma unroll
                        for (int e = 0; e < 8; ++e) dot += q_reg[c * 8 + e] * static_cast<float>(key[e]);
                    }
                } else {
                    const size_t sc_off = t * (kv_dim / 32) + static_cast<size_t>(kvh) * (HD / 32);
                    #pragma unroll
                    for (int c = 0; c < CHUNKS; ++c) {
                        const int d = c * 128 + lane * 8;
                        const int blk = c * 4 + (lane >> 2);
                        const float ks = static_cast<float>(kv.k_sc[sc_off + blk]);
                        const i8x8 key = *reinterpret_cast<const i8x8*>(kv.k_q8 + kv_off + d);
                        vq8[c] = *reinterpret_cast<const i8x8*>(kv.v_q8 + kv_off + d);
                        vscale[c] = static_cast<float>(kv.v_sc[sc_off + blk]);
                        #pragma unroll
                        for (int e = 0; e < 8; ++e) dot += q_reg[c * 8 + e] * (ks * static_cast<float>(key[e]));
                    }
                }
                const float score = sycl::reduce_over_group(sg, dot, sycl::plus<float>()) * scale;
                const float new_max = std::max(score, max_s);
                const float alpha = (sum_e > 0.0f) ? ((max_s == new_max) ? 1.0f : sycl::exp(max_s - new_max)) : 0.0f;
                const float beta = (score == -std::numeric_limits<float>::infinity())
                    ? 0.0f : ((score == new_max) ? 1.0f : sycl::exp(score - new_max));
                sum_e = sum_e * alpha + beta;
                max_s = new_max;
                #pragma unroll
                for (int c = 0; c < CHUNKS; ++c) {
                    #pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        float vv;
                        if constexpr (!Q8) vv = static_cast<float>(vf16[c][e]);
                        else               vv = vscale[c] * static_cast<float>(vq8[c][e]);
                        acc[c * 8 + e] = (beta > 0.0f) ? (acc[c * 8 + e] * alpha + beta * vv) : (acc[c * 8 + e] * alpha);
                    }
                }
            }
            #pragma unroll
            for (int j = 0; j < CHUNKS * 8; ++j) part_o[sp * HD + j * SG + lane] = acc[j];
            if (lane == 0) { part_ms[sp * 2] = max_s; part_ms[sp * 2 + 1] = sum_e; }
        }
        it.barrier(sycl::access::fence_space::local_space);
        if (sg_id != 0) return;

        bool has_nan = false;
        float g_max = -std::numeric_limits<float>::infinity();
        for (int s = 0; s < n_splits; ++s) {
            const float sm = part_ms[s * 2], se = part_ms[s * 2 + 1];
            if (sycl::isnan(sm) || sycl::isnan(se)) { has_nan = true; break; }
            if (se > 0.0f) g_max = std::max(g_max, sm);
        }
        float acc[CHUNKS * 8];
        #pragma unroll
        for (int j = 0; j < CHUNKS * 8; ++j) acc[j] = 0.0f;
        float g_sum = 0.0f;
        if (!has_nan) {
            for (int s = 0; s < n_splits; ++s) {
                const float sm = part_ms[s * 2], se = part_ms[s * 2 + 1];
                if (!(se > 0.0f)) continue;
                const float w = (sm == g_max) ? 1.0f : sycl::exp(sm - g_max);
                g_sum += se * w;
                #pragma unroll
                for (int j = 0; j < CHUNKS * 8; ++j) acc[j] += part_o[s * HD + j * SG + lane] * w;
            }
        }
        const float inv = sycl::isnan(g_sum) ? g_sum : ((g_sum > 0.0f) ? 1.0f / g_sum : 0.0f);
        float* op = out + head_idx * HD;
        #pragma unroll
        for (int c = 0; c < CHUNKS; ++c) {
            #pragma unroll
            for (int e = 0; e < 8; ++e)
                op[c * 128 + lane * 8 + e] = has_nan ? std::numeric_limits<float>::quiet_NaN() : acc[c * 8 + e] * inv;
        }
    }
};

// out[b] = [emb[b], h[row]]: row = h_row[b], or b without a table.
struct Gemma4MtpWideConcatKernel {
    const float *emb, *h;
    const int32_t* h_row;
    float* out;
    int E;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>, sycl::ext::oneapi::experimental::sub_group_size<16>};
    }
    void operator()(sycl::nd_item<1> it) const {
        const size_t b = it.get_group(0);
        const float* hb = h + static_cast<size_t>(h_row ? h_row[b] : static_cast<int32_t>(b)) * E;
        const float* eb = emb + b * E;
        float* ob = out + b * 2 * E;
        for (int i = static_cast<int>(it.get_local_id(0)); i < E; i += 256) { ob[i] = eb[i]; ob[E + i] = hb[i]; }
    }
};

// launch_geglu on rows [gate | up] of 2 * n_ff floats: the same expression.
struct Gemma4MtpWideGegluKernel {
    const float* gate_up;
    float* out;
    int n_ff;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>, sycl::ext::oneapi::experimental::sub_group_size<16>};
    }
    void operator()(sycl::nd_item<1> it) const {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
        const size_t b = it.get_group(0);
        const float* in = gate_up + b * 2 * n_ff;
        float* ob = out + b * n_ff;
        for (int i = static_cast<int>(it.get_local_id(0)); i < n_ff; i += 256) {
            const float x = in[i];
            constexpr float kSqrt2OverPi = 0.7978845608028654f;
            const float gelu = 0.5f * x * (1.0f + sycl::tanh(kSqrt2OverPi * (x + 0.044715f * x * x * x)));
            ob[i] = gelu * in[n_ff + i];
        }
    }
};

// Row src_row[i] of src to row dst_row[i] of dst, one work-group per row. The tables travel with the kernel.
// n <= 64 rows, row numbers below 256. No dst row may be a src row of the same buffer.
// Uses direct D2D q.memcpy per row instead of a struct-array kernel arg (avoids IGC spilling
// runtime-indexed std::array<uint8_t, 64> to private/thread-buffer memory).
inline sycl::event launch_gemma4_mtp_copy_rows(sycl::queue& q, const float* src, const int* src_row, float* dst,
                                               const int* dst_row, int n, int E) {
    if (n < 1 || n > 64 || E <= 0) throw std::invalid_argument("gemma4 MTP: bad row copy");
    const size_t row_bytes = static_cast<size_t>(E) * sizeof(float);
    sycl::event last;
    for (int i = 0; i < n; ++i) {
        if (src_row[i] < 0 || src_row[i] > 255 || dst_row[i] < 0 || dst_row[i] > 255)
            throw std::invalid_argument("gemma4 MTP: bad row copy");
        const float* a = src + static_cast<size_t>(src_row[i]) * static_cast<size_t>(E);
        float* b = dst + static_cast<size_t>(dst_row[i]) * static_cast<size_t>(E);
        last = prof_emit(q.memcpy(b, a, row_bytes));
    }
    return last;
}

// SLM of one Gemma4MtpWideAttnKernel work-group at the longest history.
inline size_t gemma4_mtp_wide_attn_slm_bytes(int n_heads, int head_dim) noexcept {
    const int splits = std::max(1, detail::gqa_splitk_row_splits(std::numeric_limits<int>::max(), n_heads, head_dim));
    return static_cast<size_t>(splits) * (static_cast<size_t>(head_dim) + 2) * sizeof(float);
}

template <bool Q8, bool IsRing, int HD>
inline sycl::event launch_gemma4_mtp_wide_splitk(
    sycl::queue& q, const float* Q, const Gemma4MtpWideKvView& view, float* out, int B, const int32_t* d_slot,
    const int32_t* d_P, int max_len, int n_heads, int window, float scale
) {
    using K = Gemma4MtpWideAttnKernel<Q8, IsRing, HD>;
    const size_t splits = static_cast<size_t>(std::max(1, detail::gqa_splitk_row_splits(max_len, n_heads, HD)));
    return prof_emit(q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> part_o(splits * HD, h), part_ms(splits * 2, h);
        h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(B) * n_heads * K::WG, K::WG),
                       K{Q, view, out, d_slot, d_P, n_heads, window, scale, part_o, part_ms});
    }));
}

// Attention of B query rows, each at the cell after its slot's cells [0, P[b]), in the bits of draft()'s attention.
// draft() (launch_gqa_attn_impl at M = 1) uses split-K from 128 keys on, and the generic striped kernel below that and
// where the ring window wraps. Rows are launched in runs of the same route: Gemma4MtpWideAttnKernel, or the generic wide
// kernel. P is the host copy of d_P; d_qpos[b] = P[b] - 1. window 0: no sliding window.
// splitk_wrapped_ring: split-K also where the ring window wraps. That is the serial target, which puts such a window in order
// first; draft() does not.
template <bool Q8>
inline void launch_gemma4_mtp_wide_attn(
    sycl::queue& q, const float* Q, const Gemma4MtpWideKvView& view, bool ring, float* out, int B,
    const int32_t* P, const int32_t* d_slot, const int32_t* d_P, const int32_t* d_qpos, int n_heads, int window,
    float scale, bool splitk_on, bool splitk_wrapped_ring = false
) {
    const Gemma4MtpKvView& kv = view.kv;
    const int HD = kv.head_dim;
    const auto misaligned = [](const void* p, uintptr_t mask) { return (reinterpret_cast<uintptr_t>(p) & mask) != 0u; };
    const bool splitk = splitk_on && (HD == 256 || HD == 512) &&
                        !(Q8 ? misaligned(kv.k_q8, 7u) || misaligned(kv.v_q8, 7u)
                             : misaligned(kv.k_f16, 15u) || misaligned(kv.v_f16, 15u));
    const auto row_len = [&](int b) { return window > 0 ? std::min(P[b], window) : P[b]; };
    const auto is_splitk = [&](int b) {
        if (!splitk || row_len(b) < 128 || detail::gqa_splitk_row_splits(row_len(b), n_heads, HD) <= 0) return false;
        return !ring || splitk_wrapped_ring ||
               !gemma4_ring::native::read_span(P[b] - 1, 1, window, view.slot_kv_cap).wraps;
    };
    for (int b0 = 0; b0 < B; ) {
        const bool sk = is_splitk(b0);
        int b1 = b0 + 1, max_len = row_len(b0);
        for (; b1 < B && is_splitk(b1) == sk; ++b1) max_len = std::max(max_len, row_len(b1));
        const int n = b1 - b0;
        const size_t off = static_cast<size_t>(b0) * n_heads * HD;
        if (sk) {
            const auto run = [&]<bool IsRing>() {
                if (HD == 512)
                    launch_gemma4_mtp_wide_splitk<Q8, IsRing, 512>(q, Q + off, view, out + off, n, d_slot + b0, d_P + b0,
                                                                  max_len, n_heads, window, scale);
                else
                    launch_gemma4_mtp_wide_splitk<Q8, IsRing, 256>(q, Q + off, view, out + off, n, d_slot + b0, d_P + b0,
                                                                  max_len, n_heads, window, scale);
            };
            if (ring) run.template operator()<true>();
            else      run.template operator()<false>();
        } else if (ring) {
            prof_emit(gemma4_ring::native::launch_gqa_attn_ring_auto<Q8, true>(
                q, Q + off, kv.k_f16, kv.v_f16, kv.k_q8, kv.k_sc, kv.v_q8, kv.v_sc, out + off, n, 0, d_slot + b0,
                d_qpos + b0, view.slot_kv_cap, n_heads, kv.n_kv_heads, HD, scale, window));
        } else {
            launch_gqa_attn_wide_impl<Q8>(q, Q + off, kv.k_f16, kv.v_f16, kv.k_q8, kv.k_sc, kv.v_q8, kv.v_sc, out + off, n,
                                          d_slot + b0, d_qpos + b0, view.slot_kv_cap, n_heads, kv.n_kv_heads, HD, scale,
                                          window);
        }
        b0 = b1;
    }
}
// END Gemma4 wide MTP kernels
#endif // B70_XE_LPG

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

#ifndef B70_XE_LPG
    // Scratch of draft_wide(), allocated by init_wide() only: [wide_max_b] rows, except the logits.
    static constexpr int WIDE_LM_CHUNK = 4;     // LM-head rows per pass: 4 x 262144 logits = 4 MiB
    static constexpr int WIDE_GEMM_ROWS = 4;    // <= 6: from 7 rows on, wide Q4_0_P outputs are summed in another order than at M = 1
    int wide_max_b = 0;                         // 0: init_wide() has not run
    Gemma4MtpWideKvView kv_w_swa, kv_w_full;
    int32_t* d_w_toks = nullptr;                // [MAX_DRAFT + 1][B]: row 0 = pending tokens, row s + 1 = draft s
    int32_t* d_w_rows = nullptr;                // [3][B]: slot, P, P - 1
    float *d_w_emb = nullptr, *d_w_xh = nullptr, *d_w_h = nullptr, *d_w_x = nullptr, *d_w_norm = nullptr;
    float *d_w_tmp = nullptr, *d_w_q = nullptr, *d_w_attn = nullptr, *d_w_gate = nullptr, *d_w_up = nullptr;
    float *d_w_act = nullptr, *d_w_logits = nullptr;
    // Pageable ends of the copies (WideHostDmaGuard). Null after a failed wait: draft_wide() then makes new ones.
    std::shared_ptr<std::vector<int32_t>> h_w_toks_, h_w_rows_, h_w_out_;
    uint64_t wide_ctx_id_ = ::b70::dma::kAnyHostContextId;   // quarantine_ctx_id of init_wide()'s device
#endif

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

#ifndef B70_XE_LPG
    // Device bytes that init_wide(max_b) allocates.
    size_t wide_scratch_bytes(int max_b) const noexcept {
        size_t q_dim = 0;
        for (const Layer& lw : layers) q_dim = std::max(q_dim, static_cast<size_t>(n_heads) * lw.head_dim);
        const size_t B = static_cast<size_t>(std::max(max_b, 0)), E = static_cast<size_t>(n_embd);
        const size_t T = static_cast<size_t>(n_embd_tgt), F = static_cast<size_t>(n_ff), V = static_cast<size_t>(lm_rows);
        const size_t ints = (static_cast<size_t>(MAX_DRAFT) + 1 + 3) * B;
        const size_t floats = B * (T + 2 * T + T + 3 * E + 2 * q_dim + 2 * F + F + F) + WIDE_LM_CHUNK * V;
        return ints * sizeof(int32_t) + floats * sizeof(float);
    }
    // Back to the state before init_wide(). The device memory is the caller's to free (Gemma4WideAllocMark).
    void reset_wide() noexcept {
        wide_max_b = 0;
        kv_w_swa = {};
        kv_w_full = {};
        d_w_toks = d_w_rows = nullptr;
        d_w_emb = d_w_xh = d_w_h = d_w_x = d_w_norm = d_w_tmp = d_w_q = d_w_attn = d_w_gate = d_w_up = d_w_act = d_w_logits = nullptr;
        h_w_toks_.reset();
        h_w_rows_.reset();
        h_w_out_.reset();
    }
    // Scratch for draft_wide() on up to max_b slots of slot_ctx rows each. False (and nothing allocated) when the card
    // cannot hold it, an allocation fails or the drafter is vocab-sharded; *why then says so.
    bool init_wide(DeviceContext& dev, int max_b, int slot_ctx, std::string* why = nullptr) {
        const auto no = [&](const std::string& w) { if (why) *why = w; return false; };
        if (wide_max_b > 0) return max_b <= wide_max_b ? true : no("already sized for fewer slots");
        if (max_b < 1 || slot_ctx < 1) return no("no slots");
        if (shard_tp != 1) return no("the drafter's LM head is sharded");
        if (!dev.q.is_in_order()) return no("the queue is not in order");
        size_t q_dim = 0, slm = 0;
        for (const Layer& lw : layers) {
            // Serial split-K also takes HD128, the wide kernels do not: other bits.
            if (lw.head_dim != 256 && lw.head_dim != 512) return no("unsupported drafter head_dim for wide split-K parity");
            if (lw.is_swa && swa_window < 2) return no("unsupported drafter SWA window < 2 for wide split-K parity");
            const int kvh = lw.is_swa ? kv_swa.n_kv_heads : kv_full.n_kv_heads;
            if (lw.head_dim == 256 && !lw.is_swa && kvh > 0 &&
                (n_heads % kvh) == 0 && ((n_heads / kvh) % 4) == 0 && (n_heads / 4) >= 32) {
                return no("unsupported drafter FlashDecode geometry for wide split-K parity");
            }
            q_dim = std::max(q_dim, static_cast<size_t>(n_heads) * lw.head_dim);
            slm = std::max(slm, gemma4_mtp_wide_attn_slm_bytes(n_heads, lw.head_dim));
        }
        if (slm > dev.q.get_device().get_info<sycl::info::device::local_mem_size>()) return no("too little local memory");
        const size_t B = static_cast<size_t>(max_b), E = static_cast<size_t>(n_embd), T = static_cast<size_t>(n_embd_tgt);
        const size_t F = static_cast<size_t>(n_ff), V = static_cast<size_t>(lm_rows);
        const size_t bytes = wide_scratch_bytes(max_b);
        if (!vram_alloc_fits(dev.vram_limit(), dev.total_vram_bytes, bytes))
            return no("no room for " + std::to_string(bytes >> 20) + " MiB of scratch");
        Gemma4WideAllocMark mark(dev);
        try {
            d_w_toks = dev.alloc_dev<int32_t>((static_cast<size_t>(MAX_DRAFT) + 1) * B);
            d_w_rows = dev.alloc_dev<int32_t>(3 * B);
            d_w_emb = dev.alloc_dev<float>(B * T);
            d_w_xh = dev.alloc_dev<float>(B * 2 * T);
            d_w_h = dev.alloc_dev<float>(B * T);
            d_w_x = dev.alloc_dev<float>(B * E);
            d_w_norm = dev.alloc_dev<float>(B * E);
            d_w_tmp = dev.alloc_dev<float>(B * E);
            d_w_q = dev.alloc_dev<float>(B * q_dim);
            d_w_attn = dev.alloc_dev<float>(B * q_dim);
            d_w_gate = dev.alloc_dev<float>(B * 2 * F);   // [gate | up] rows when fused
            d_w_up = dev.alloc_dev<float>(B * F);
            d_w_act = dev.alloc_dev<float>(B * F);
            d_w_logits = dev.alloc_dev<float>(WIDE_LM_CHUNK * V);
            h_w_toks_ = std::make_shared<std::vector<int32_t>>(B);
            h_w_rows_ = std::make_shared<std::vector<int32_t>>(3 * B);
            h_w_out_ = std::make_shared<std::vector<int32_t>>(static_cast<size_t>(MAX_DRAFT) * B);
        } catch (const std::exception& e) {
            mark.rollback();
            reset_wide();
            return no(std::string("allocation failed: ") + e.what());
        }
        wide_ctx_id_ = dev.quarantine_ctx_id;
        kv_w_swa = {kv_swa, swa_ring_cap > 0 ? swa_ring_cap : slot_ctx};
        kv_w_full = {kv_full, slot_ctx};
        wide_max_b = max_b;
        return true;
    }

    // Draft k tokens for each of B slots in one batch. Batch row b stands for slots[b], whose target K/V holds cells
    // [0, P_arr[b]); pending_toks[b] is the token the target will write at P_arr[b].
    //   d_wide_h     device, [max slots, n_embd_tgt], indexed by SLOT: row slots[b] is the target's post-output_norm
    //                hidden row of the token before the pending one. Read only.
    //   out_drafts   host, out_drafts[b * k + step]
    // Every slot gets the tokens draft() gives it alone, whatever the other rows are. Needs init_wide(), tp == 1 and the
    // in-order queue of that device; 1 <= B <= wide_max_b, 1 <= k <= MAX_DRAFT, 1 <= P_arr[b] <= slot context. One host
    // sync at the end. pr: the draft() profile buckets.
    void draft_wide(sycl::queue& q, const DevWeight& target_emb, const int32_t* slots, const int32_t* P_arr,
                    const int32_t* pending_toks, const float* d_wide_h, int B, int k, int32_t* out_drafts,
                    ProfAccum* pr = nullptr) {
        if (B <= 0 || k <= 0) return;
        if (wide_max_b <= 0 || shard_tp != 1) throw std::logic_error("gemma4 MTP: draft_wide without init_wide");
        if (B > wide_max_b) throw std::invalid_argument("gemma4 MTP: more rows than wide slots");
        if (k > MAX_DRAFT) throw std::invalid_argument("gemma4 MTP: draft depth > 4");
        if (!slots || !P_arr || !pending_toks || !d_wide_h || !out_drafts)
            throw std::invalid_argument("gemma4 MTP: null draft_wide argument");
        if (!q.is_in_order()) throw std::invalid_argument("gemma4 MTP: draft_wide needs an in-order queue");
        const size_t BB = static_cast<size_t>(B), max_b = static_cast<size_t>(wide_max_b);
        if (!h_w_toks_) h_w_toks_ = std::make_shared<std::vector<int32_t>>(max_b);
        if (!h_w_rows_) h_w_rows_ = std::make_shared<std::vector<int32_t>>(3 * max_b);
        if (!h_w_out_) h_w_out_ = std::make_shared<std::vector<int32_t>>(static_cast<size_t>(MAX_DRAFT) * max_b);
        int32_t *h_toks = h_w_toks_->data(), *h_rows = h_w_rows_->data(), *h_out = h_w_out_->data();
        for (size_t b = 0; b < BB; ++b) {
            if (slots[b] < 0 || slots[b] >= wide_max_b) throw std::invalid_argument("gemma4 MTP: bad slot");
            if (P_arr[b] <= 0 || P_arr[b] > kv_w_full.slot_kv_cap)
                throw std::invalid_argument("gemma4 MTP: nothing in the target KV to attend to");
            h_toks[b] = pending_toks[b];
            h_rows[b] = slots[b];
            h_rows[BB + b] = P_arr[b];
            h_rows[2 * BB + b] = P_arr[b] - 1;
        }
        const float emb_scale = std::sqrt(static_cast<float>(n_embd_tgt));
        const int32_t *d_slot = d_w_rows, *d_P = d_w_rows + B, *d_qpos = d_w_rows + 2 * BB;
        // Every row on the kernel family of M = 1.
        const ::b70::VerifyScope verify(B > 1);
        const auto gemm = [&](const DevWeight& w, const float* X, float* Y, int N, int K) {
            for (int off = 0; off < B; off += WIDE_GEMM_ROWS)
                launch_gemm(q, w.type, w.ptr, X + static_cast<size_t>(off) * K, Y + static_cast<size_t>(off) * N, N, K,
                            std::min(WIDE_GEMM_ROWS, B - off));
        };
        WideHostDmaGuard toks_guard(q, h_w_toks_, wide_ctx_id_), rows_guard(q, h_w_rows_, wide_ctx_id_),
            out_guard(q, h_w_out_, wide_ctx_id_);
        q.memcpy(d_w_toks, h_toks, BB * sizeof(int32_t));
        q.memcpy(d_w_rows, h_rows, 3 * BB * sizeof(int32_t));
        for (int s = 0; s < k; ++s) {
            {
                Gemma4ProfSpan _(q, pr, "mtp_draft_proj");
                launch_embed_lookup(q, target_emb.type, target_emb.ptr, d_w_toks + static_cast<size_t>(s) * BB, d_w_emb, B,
                                    n_embd_tgt, emb_scale);
                prof_emit(q.parallel_for(sycl::nd_range<1>(BB * 256, 256), Gemma4MtpWideConcatKernel{
                    d_w_emb, s == 0 ? d_wide_h : d_w_h, s == 0 ? d_slot : nullptr, d_w_xh, n_embd_tgt}));
                gemm(pre_proj, d_w_xh, d_w_x, n_embd, 2 * n_embd_tgt);
            }
            Gemma4ProfSpan layers_span(q, pr, "mtp_draft_layers");
            for (int l = 0; l < N_LAYERS; ++l) {
                const Layer& lw = layers[l];
                const int q_dim = n_heads * lw.head_dim;
                if (!post_fuse || l == 0) launch_rmsnorm(q, d_w_x, lw.attn_norm, d_w_norm, B, n_embd, rms_eps);
                gemm(lw.wq, d_w_norm, d_w_q, q_dim, n_embd);
                launch_head_rmsnorm(q, d_w_q, lw.q_norm, B, n_heads, lw.head_dim, rms_eps);
                launch_rope_wide(q, d_w_q, B, n_heads, lw.head_dim, lw.rope_dim, d_P, lw.rope_theta, true,
                                 lw.is_swa ? nullptr : rope_freqs);
                const Gemma4MtpWideKvView& view = lw.is_swa ? kv_w_swa : kv_w_full;
                const bool ring = lw.is_swa && swa_ring_cap > 0;
                const int win = lw.is_swa ? swa_window - 1 : 0;   // see draft()
                if (view.kv.k_q8) {
                    launch_gemma4_mtp_wide_attn<true>(q, d_w_q, view, ring, d_w_attn, B, P_arr, d_slot, d_P, d_qpos, n_heads,
                                                      win, 1.0f, kernel_plan::ops_dispatch_plan<true>().splitk);
                } else {
                    launch_gemma4_mtp_wide_attn<false>(q, d_w_q, view, ring, d_w_attn, B, P_arr, d_slot, d_P, d_qpos, n_heads,
                                                       win, 1.0f, kernel_plan::ops_dispatch_plan<false>().splitk);
                }
                gemm(lw.wo, d_w_attn, d_w_tmp, n_embd, q_dim);
                if (post_fuse) {
                    launch_gemma4_mtp_tail_norm(q, d_w_x, d_w_tmp, lw.post_attn_norm, nullptr, lw.ffn_norm, d_w_norm, B,
                                                n_embd, rms_eps);
                } else {
                    launch_rmsnorm(q, d_w_tmp, lw.post_attn_norm, d_w_norm, B, n_embd, rms_eps);
                    launch_add_inplace(q, d_w_x, d_w_norm, BB * n_embd);
                    launch_rmsnorm(q, d_w_x, lw.ffn_norm, d_w_norm, B, n_embd, rms_eps);
                }
                if (lw.fused_gu) {
                    gemm(lw.wgu, d_w_norm, d_w_gate, 2 * n_ff, n_embd);
                    prof_emit(q.parallel_for(sycl::nd_range<1>(BB * 256, 256),
                                             Gemma4MtpWideGegluKernel{d_w_gate, d_w_act, n_ff}));
                } else {
                    gemm(lw.wgate, d_w_norm, d_w_gate, n_ff, n_embd);
                    gemm(lw.wup, d_w_norm, d_w_up, n_ff, n_embd);
                    launch_geglu(q, d_w_gate, d_w_up, d_w_act, B, n_ff);
                }
                gemm(lw.wdown, d_w_act, d_w_tmp, n_embd, n_ff);
                if (post_fuse) {
                    const float* next_norm = l + 1 < N_LAYERS ? layers[l + 1].attn_norm : output_norm;
                    launch_gemma4_mtp_tail_norm(q, d_w_x, d_w_tmp, lw.post_ffn_norm, lw.out_scale, next_norm, d_w_norm, B,
                                                n_embd, rms_eps);
                } else {
                    launch_rmsnorm(q, d_w_tmp, lw.post_ffn_norm, d_w_norm, B, n_embd, rms_eps);
                    launch_add_inplace(q, d_w_x, d_w_norm, BB * n_embd);
                    launch_scale_by_dev_scalar(q, d_w_x, lw.out_scale, BB * n_embd);
                }
            }
            if (!post_fuse) launch_rmsnorm(q, d_w_x, output_norm, d_w_norm, B, n_embd, rms_eps);
            layers_span.end();
            {
                Gemma4ProfSpan _(q, pr, "mtp_draft_lmhead");
                int32_t* d_next = d_w_toks + static_cast<size_t>(s + 1) * BB;
                for (int off = 0; off < B; off += WIDE_LM_CHUNK) {
                    const int n = std::min(WIDE_LM_CHUNK, B - off);
                    launch_gemm(q, tok_embd.type, tok_embd.ptr, d_w_norm + static_cast<size_t>(off) * n_embd, d_w_logits,
                                lm_rows, n_embd, n);
                    launch_argmax_batched(q, d_w_logits, n, lm_rows, d_next + off);
                }
            }
            if (s + 1 < k) {
                Gemma4ProfSpan _(q, pr, "mtp_draft_proj");
                gemm(post_proj, d_w_norm, d_w_h, n_embd_tgt, n_embd);
            }
        }
        q.memcpy(h_out, d_w_toks + BB, static_cast<size_t>(k) * BB * sizeof(int32_t));
        q.wait_and_throw();
        toks_guard.done();
        rows_guard.done();
        out_guard.done();
        for (size_t b = 0; b < BB; ++b)
            for (size_t s = 0; s < static_cast<size_t>(k); ++s)
                out_drafts[b * static_cast<size_t>(k) + s] = h_out[s * BB + b];
    }
#endif // B70_XE_LPG
};

} // namespace b70
