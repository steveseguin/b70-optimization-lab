#pragma once
// models/qwen35_graph.hpp — Unified Hybrid Qwen 3.5 / 3.6 / 3.8 Graph (Dense qwen35 AND MoE qwen35moe!)
// Backed by experiments/own-xpu-runtime/shared/:
//   - 3:1 Gated DeltaNet recurrent layers + Gated Full-Attention layers (FP16 & Q8_0 KV)
//   - Dense FFN (Qwen3.5-9B, Qwen3.8-27B) OR MoE FFN (Qwen3.6-35B-A3B: 256 experts, top-8,
//     fused or split gate/up experts + sigmoid-gated shared expert ffn_gate/up/down_shexp!)
//   - Native 1x / 2x / 4x Tensor & Expert Parallelism via shared 0-ULP TPAllReduce; Wave-13A: direct GPU P2P
//     FP32 allreduce (TPAllReduce::init_p2p, B70_TP_P2P / --p2p, same pairwise order as the host path) and the whole
//     trunk in ONE run_parallel per forward instead of a host round trip per collective
//   - Xe2 XMX DPAS exact-split prefill (M >= 8)
//   - Wave-13B: load-time planar trunk projections (B70_QWEN35_PLANAR, Q4_K/Q5_K/Q6_K/Q8_0 -> *_P), one stacked
//     [gate; up] dense FFN GEMV (B70_QWEN35_FUSE_GU), DC-GDN MTP verify (one batched conv1d + gdn_step per layer on
//     a state copy: full accept = pointer swap, partial accept = replay of the committed rows) and a vocab-sharded
//     TP > 1 lm_head (B70_QWEN35_LM_SHARD) with a lowest-global-id greedy merge / multi-rank Philox sampler
//   - B70_QWEN35_GDN_FUSED (default 1): one GDN core launch for S=128 decode, short verify and replay;
//     eligible raw Q8_0 alpha/beta projections share the forward launch.
//   - B70_QWEN35_DENSE_DPAS (unset or auto / 0 / 1): reversible in-place XMX layout for eligible raw
//     Q4_K/Q5_K/Q6_K/IQ4_XS projections in balanced and speed modes. Auto packs only projections whose prefill chunk
//     takes the multi-panel launch (qwen35_dense_dpas::has_prefill_mt); the others keep the raw layout in every mode.
//     0 packs none, 1 packs every eligible one.
//   - B70_QWEN35_MOE_DPAS (default 1): reversible in-place K-quant and I-quant expert
//     layouts in balanced and speed modes. Expert parallelism keeps the full FF width per rank.
//   - Wave-75M3A, one card, each =0 (chunk: =256) restores the previous launches exactly:
//     B70_QWEN35_GDN_SLM_PREFILL (default 1): lossless S=128 forward chunks of M >= 16 rows use GdnPrefillSlm128Kernel.
//     B70_QWEN35_STACK_GDN_PROJ (default 1): Q4_K [qkv;] gate; alpha; beta rows share one allocation, one GEMV at M = 1.
//     B70_QWEN35_PLANAR_LM_HEAD (default 0, opt-in): Q6_K output.weight -> Q6_K_P (different FP32 sum order; not 0-ULP).
//     B70_QWEN35_REUSE_XMX_SPLIT (default 1): projections of the same d_norm rows share one XMX activation split.
//     B70_QWEN35_PREFILL_CHUNK (default 768, 256..768): prefill rows per chunk for Balanced/Speed MoE without a drafter (Lossless stays 256).
//   - Wave-75M3B, one card, chunks of M >= 32 rows, raw Q4_K / Q6_K projections (qwen35_dense_prefill_fast.hpp):
//     B70_QWEN35_DENSE_PF_TEAM (default 1): SLM-staged teams, up to four matrices per launch. Lossless keeps its bits.
//     B70_QWEN35_DENSE_PF_1PLANE (default 1): Balanced/Speed teams read x as one BF16 plane (lossy; Lossless never does).
//   - Wave-75M3C: B70_QWEN35_DENSE_PF_Q6KP (default 1): the teams also take planar Q6_K_P projections. Lossless keeps its bits.
//   - Wave-75M5K, chunks of M >= 32 rows: raw Q4_K gate / up with Q4_K or Q6_K down experts run the expert-major teams of
//     qwen35_dense_prefill_fast.hpp (moe_pf) in balanced and speed modes. Lossless, B70_MOE_XMX=0, B70_XMX_PREFILL=0 and a
//     forced B70_MOE_MT keep launch_moe_ffn().
//   - B70_PREFILL_WARMUP (default 1): one throwaway prefill chunk at the end of the load, then reset(), so that the first
//     request does not pay for loading the device code (warmup_prefill_kernels).

#include "model_sampling.hpp"
#include "device.hpp"
#include "gemv_plan_runtime.hpp"
#include "kernel_plan_config.hpp"
#include "tp_allreduce.hpp"
#include "xe2_gemv.hpp"
#include "xe2_dense_kquant_iq4xs_dpas_m8.hpp"
#include "xe2_iq12_moe_dpas_m8.hpp"
#include "xe2_q8p_dpas_m8.hpp"
#include "xe2_ops.hpp"
#include "xe2_qwen35_gdn_fused.hpp"
#include "ptq10_ops.hpp"
#include "xe2_ptq1.hpp"   // Wave-16M: register-tiled PTQ1_0 projection (B70_PTQ1_FAST, default on)
#include "hc_glue.hpp"
#include "qwen35_host_cache_policy.hpp"
#include "qwen35_kv_growth.hpp"
#if defined(B70_HAS_L0_BCS_INTEROP)
#include "xe2_vmm_kv.hpp"
#endif
#include "qwen35_mtp.hpp"   // Wave-12C: official blk.N nextn MTP drafter
#include "qwen35_dense_prefill_fast.hpp"   // Wave-75M3B/C: Q4_K / Q6_K / Q6_K_P prefill teams
#include "qwen35_vision.hpp" // Wave-14B: Qwen3-VL image encoder (--vision <mmproj.gguf>)
#include "minicpmo_vision.hpp" // Wave-75M4A: MiniCPM-o 5.5 image encoder (--vision, clip.projector_type minicpmo5)
#include "minicpmo_audio.hpp"  // Wave-75M4A: MiniCPM-o 5.5 audio encoder (--audio <audio.gguf>)
#include "minicpmo_tts.hpp"       // Wave-75M4B: MiniCPM-o 5.5 Talker (--tts <tts.gguf>)
#include "minicpmo_token2mel.hpp" // Wave-75M4B: speech codes -> mel (--token2wav <directory>)
#include "minicpmo_vocoder.hpp"   // Wave-75M4B: mel -> 24 kHz PCM (--token2wav <directory>)
#include "minicpmo_canvas.hpp"    // Wave-75M4B: Canvas M-RoPE positions of a picture group (serve `CANVAS 1`)
#include "lora.hpp"          // --lora <adapter.gguf>[:scale]: LoRA deltas on the trunk projections (one card)
#include "qwen35_tap.hpp"    // host-only interfaces: hidden state and logits read-out, audio, speech, duplex

#include <algorithm>
#include <array>
#include <chrono>
#include <cctype>
#include <cstdlib>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <functional>
#include <initializer_list>
#include <memory>
#include <limits>
#include <new>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace b70 {

// Keep the peer pointers as direct kernel arguments. The callback's pointer table is host-local.
template <int TP>
struct Qwen35P2pAddRmsNormKernel {
    static_assert(TP == 2 || TP == 4);
    static constexpr int WG = 256;
    const float *s0, *s1, *s2, *s3;
    float* x;
    const float* weight;
    float* out;
    int D;
    float eps;
    sycl::local_accessor<float, 1> ssum;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }

    void operator()(sycl::nd_item<1> it) const {
        const int m = static_cast<int>(it.get_group(0));
        const int tid = static_cast<int>(it.get_local_id(0));
        const size_t row = static_cast<size_t>(m) * static_cast<size_t>(D);
        float* xm = x + row;
        float* om = out + row;
        // Match launch_rmsnorm's column assignment and tree exactly. Each lane rereads its own stores.
        float s = 0.0f;
        for (int i = tid; i < D; i += WG) {
            const size_t idx = row + static_cast<size_t>(i);
            float p[TP];
            p[0] = s0[idx];
            p[1] = s1[idx];
            if constexpr (TP == 4) {
                p[2] = s2[idx];
                p[3] = s3[idx];
            }
            const float red = tp_p2p_tree_sum<TP>(p);
            const float xv = xm[i] + red;
            xm[i] = xv;
            s += xv * xv;
        }
        ssum[tid] = s;
        it.barrier(sycl::access::fence_space::local_space);
        for (int st = WG / 2; st > 0; st >>= 1) {
            if (tid < st) ssum[tid] += ssum[tid + st];
            it.barrier(sycl::access::fence_space::local_space);
        }
        const float inv = sycl::rsqrt(ssum[0] / static_cast<float>(D) + eps);
        for (int i = tid; i < D; i += WG) {
            const float w = weight ? weight[i] : 1.0f;
            om[i] = xm[i] * inv * w;
        }
    }
};

inline sycl::event launch_qwen35_p2p_add_rmsnorm(sycl::queue& q, int tp, const float* const* peers,
                                                float* x, const float* weight, float* out, int M, int D, float eps) {
    if (tp != 2 && tp != 4) throw std::invalid_argument("Qwen35 P2P RMSNorm requires TP=2 or 4");
    return q.submit([&](sycl::handler& h) {
        constexpr int WG = Qwen35P2pAddRmsNormKernel<2>::WG;
        sycl::local_accessor<float, 1> ssum(WG, h);
        const sycl::nd_range<1> nr(static_cast<size_t>(M) * WG, WG);
        if (tp == 2)
            h.parallel_for(nr, Qwen35P2pAddRmsNormKernel<2>{peers[0], peers[1], nullptr, nullptr,
                                                            x, weight, out, D, eps, ssum});
        else
            h.parallel_for(nr, Qwen35P2pAddRmsNormKernel<4>{peers[0], peers[1], peers[2], peers[3],
                                                            x, weight, out, D, eps, ssum});
    });
}

// Reuse the FP32 reducer's 20-WG float4 peer reads + tail loads while fusing d_x += sum_r(peer_r) across all
// 2 * n_trunk collectives when B70_QWEN35_FUSE_P2P_ADD=1 (default) and B70_QWEN35_FUSE_P2P_NORM=0 (default).
template <int TP>
struct Qwen35P2pAddKernel {
    static_assert(TP == 2 || TP == 4);
    TpP2pReduceF32Kernel<TP> reduce;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }

    void operator()(sycl::nd_item<1> it) const {
        const size_t idx = it.get_global_id(0);
        if (idx < reduce.n4) {
            auto* x4 = reinterpret_cast<sycl::float4*>(reduce.dst);
            x4[idx] += reduce.template sum_at<sycl::float4>(idx);
        } else {
            const size_t i = 4u * reduce.n4 + (idx - reduce.n4);
            if (i < reduce.count) reduce.dst[i] += reduce.template sum_at<float>(i);
        }
    }
};

inline sycl::event launch_qwen35_p2p_add(sycl::queue& q, int tp, const float* const* peers, float* x, int M, int D) {
    if (tp != 2 && tp != 4) throw std::invalid_argument("Qwen35 P2P add requires TP=2 or 4");
    constexpr size_t WG = TP_P2P_REDUCE_WG;
    const size_t count = static_cast<size_t>(M) * static_cast<size_t>(D);
    const size_t n4 = count / 4u;
    const size_t items = n4 + count % 4u;
    const sycl::nd_range<1> nr(((items + WG - 1) / WG) * WG, WG);
    if (tp == 2)
        return q.parallel_for(nr, Qwen35P2pAddKernel<2>{{peers[0], peers[1], nullptr, nullptr, x, n4, count}});
    return q.parallel_for(nr, Qwen35P2pAddKernel<4>{{peers[0], peers[1], peers[2], peers[3], x, n4, count}});
}

inline size_t ptq1_planar_needed_bytes(int N, int K) {
    if (N <= 0 || K <= 0 || K % 128) return 0;
    // Each row pair and 128-column block has one scale word and 16 trit words.
    constexpr size_t max_blocks = (std::numeric_limits<size_t>::max() - 128) / (17 * sizeof(uint32_t));
    if ((static_cast<size_t>(N) + 1) / 2 > max_blocks / static_cast<size_t>(K / 128)) return 0;
    return ptq1::planar_trit_bytes(N, K) + ptq1::planar_scale_bytes(N, K) + 128;
}

inline size_t ptq1_budget_remaining(size_t limit, size_t headroom, size_t in_use) {
    if (limit <= headroom || in_use >= limit - headroom) return 0;
    return limit - headroom - in_use;
}

inline bool ptq1_should_pair_gate_up(bool pair_budget_on, bool is_moe, bool fused_gu, bool fuse_gu_on,
                                      bool planar_xmx_on, bool wg_elig, bool wu_elig, int wg_N, int wu_N,
                                      int ff_loc, int wg_K, int wu_K, int n_embd, bool rot_g, bool rot_u) {
    return pair_budget_on && !is_moe && !fused_gu && fuse_gu_on && !planar_xmx_on && wg_elig && wu_elig &&
           wg_N == ff_loc && wu_N == ff_loc && wg_K == n_embd && wu_K == n_embd && rot_g == rot_u;
}

inline bool ptq1_pair_fits(size_t ng, size_t nu, size_t rem) {
    return ng > 0 && nu > 0 && ng <= rem && nu <= rem - ng;
}

// Which dense projections may take the in-place XMX layout (B70_QWEN35_DENSE_DPAS). Host only.
// launch_dense_dpas_m8() covers 32 rows per weight pass only for the {2, x, 4} splits of select_cfg(). Every other split,
// e.g. {1, 8, 2} and {1, 1, 16} at K <= 4096, falls back to one launch per 8 rows: 32 launches for a 256-row chunk.
namespace qwen35_dense_dpas {

enum class Mode { Off, Auto, Force };

inline Mode parse_mode(const char* v) noexcept {
    if (!v || !*v || std::strcmp(v, "auto") == 0) return Mode::Auto;
    return std::atoi(v) != 0 ? Mode::Force : Mode::Off;
}

// Launches launch_dense_dpas_m8() submits for M rows of one [N, K] projection. Mirrors its row loop.
inline int proj_launches_per_chunk(uint32_t wtype, int K, int N, int M, const DenseDpasPlan& plan = {}) {
    if (M <= 0) return 0;
    const auto cfg = dense_kquant_iq4xs_dpas::select_cfg(wtype, N, K, M, plan.verify);
    int launches = 0, row = 0;
    if (M >= 16 && !plan.verify && cfg.n_tiles == 2 && cfg.wg_k == 4 && plan.prefill_mt) {
        if (M >= 32) {
            row = M / 32 * 32;
            ++launches;
        }
        const int rem = M - row;
        if (rem >= 16) {
            row += rem >= 24 ? 24 : rem >= 17 && plan.bounded_tail ? rem : 16;
            ++launches;
        }
    }
    return launches + (M - row + 7) / 8;
}

// False, so the projection stays raw, for anything the DPAS reader cannot take or would split into 8-row launches.
inline bool has_prefill_mt(uint32_t wtype, int K, int N, const DenseDpasPlan& plan = {}) {
    if (dense_kquant_iq4xs_dpas::block_bytes(wtype) == 0 || N <= 0 || N % 16 != 0 || K < 256 || K % 256 != 0) return false;
    return proj_launches_per_chunk(wtype, K, N, 256, plan) <= 2 && proj_launches_per_chunk(wtype, K, N, 512, plan) <= 2;
}

} // namespace qwen35_dense_dpas

// Load-time shape checks of the trunk. The kernels take their sizes from the config and never look at the tensor's own shape.
namespace qwen35_load {

inline std::string dims_text(const TensorInfo& t) {
    return "n_dims=" + std::to_string(t.n_dims) + " ne=[" + std::to_string(t.ne[0]) + ", " + std::to_string(t.ne[1]) + ", " +
           std::to_string(t.ne[2]) + ", " + std::to_string(t.ne[3]) + "]";
}

// rows == 0: a vector of `width` elements. Trailing singleton dimensions are fine.
inline void require_dims(const TensorInfo& t, int64_t width, int64_t rows = 0) {
    if (width > 0 && rows >= 0 && q35_match_dims(t, rows ? 2u : 1u) && t.ne[0] == static_cast<uint64_t>(width) &&
        (!rows || t.ne[1] == static_cast<uint64_t>(rows))) return;
    throw std::runtime_error("Qwen35: " + t.name + " has " + dims_text(t) + ", expected [" + std::to_string(width) +
                             (rows ? ", " + std::to_string(rows) : std::string()) + "]");
}

// First rows of rank r's beta and alpha slices in a fused ssm_beta_alpha.weight [n_embd, 2 * H_v]: beta is [0, H_v), alpha
// is [H_v, 2 * H_v).
struct BetaAlphaRows {
    int beta, alpha;
};
inline BetaAlphaRows beta_alpha_rows(const TensorInfo& t, int n_embd, int H_v, int tp, int r) {
    if (H_v <= 0 || tp <= 0 || H_v % tp != 0 || r < 0 || r >= tp)
        throw std::runtime_error("Qwen35: " + t.name + " cannot be split across TP=" + std::to_string(tp));
    require_dims(t, n_embd, 2 * int64_t(H_v));
    if (t.type != GGML_F32)
        throw std::runtime_error("Qwen35: " + t.name + " must be F32, got " + ggml_type_name(t.type));
    const int first = r * (H_v / tp);
    return {first, H_v + first};
}

// Limits of the shared attention / GDN / FFN kernels, for every architecture: per-lane arrays of 32 values at SIMD16
// (MAX_HD_PER_LANE in xe2_ops.hpp) and int launch dimensions of max_rows rows. Every product is formed in int64_t, so the
// int products of the loader are safe after this check.
template <class Config>
inline void require_launch_dims(const Config& cfg, int max_ctx, int max_rows) {
    const auto fail = [](const char* what) { throw std::runtime_error(std::string("invalid Qwen35 ") + what + " dimensions"); };
    const int64_t max_width = (std::numeric_limits<int>::max() - 256) / std::max(1, max_rows);
    const auto fits = [max_width](int64_t v) { return v > 0 && v <= max_width; };
    if (!fits(cfg.n_embd) || cfg.vocab_size <= 0 || max_ctx <= 0) fail("model");
    if (cfg.head_dim <= 0 || cfg.head_dim > 512 || cfg.head_dim % 16 != 0 || cfg.n_heads <= 0 || cfg.n_kv_heads <= 0 ||
        cfg.n_kv_heads > cfg.n_heads || cfg.rope_dim <= 0 || cfg.rope_dim % 2 != 0 || cfg.rope_dim > cfg.head_dim ||
        !fits(2 * int64_t(cfg.n_heads) * cfg.head_dim))
        fail("attention");
    const int64_t H_k = cfg.ssm_group_count, H_v = cfg.ssm_time_step_rank, S = cfg.ssm_state_size;
    if (H_k <= 0 || H_v <= 0 || S <= 0 || S > 256 || S % 16 != 0 || 2 * H_k + H_v > max_width / S) fail("GDN");
    if (cfg.expert_count > 0) {
        if (!fits(2 * int64_t(cfg.expert_ff_len)) || cfg.expert_used_count <= 0 || cfg.expert_used_count > cfg.expert_count ||
            !fits(int64_t(cfg.expert_used_count) * cfg.expert_ff_len))
            fail("expert FFN");
    } else if (!fits(2 * int64_t(cfg.n_ff))) {
        fail("FFN");
    }
}

} // namespace qwen35_load

// The per-rank scratch of the load-time planar repack. The destructor also frees it when a later tensor check throws. Make
// it after the devices, so that they outlive it. A buffer whose queue cannot be drained is leaked: a copy may still use it.
template <class Devices>
struct Qwen35RepackScratch {
    Devices& devs;
    std::vector<uint8_t*> tmp;
    std::vector<size_t> cap;

    Qwen35RepackScratch(Devices& d, size_t n) : devs(d), tmp(n, nullptr), cap(n, 0) {}
    Qwen35RepackScratch(const Qwen35RepackScratch&) = delete;
    Qwen35RepackScratch& operator=(const Qwen35RepackScratch&) = delete;
    ~Qwen35RepackScratch() { release(); }
    void release() noexcept {
        for (size_t r = 0; r < tmp.size(); ++r) {
            if (!tmp[r]) continue;
            try {
                devs[r].q.wait();
                sycl::free(tmp[r], devs[r].ctx);
            } catch (...) {
                std::fprintf(stderr, "[Qwen35] WARN: repack scratch of rank %zu not freed: its queue failed\n", r);
            }
            tmp[r] = nullptr;
            cap[r] = 0;
        }
    }
};

// Split MoE gate/up experts stored in two types (e.g. Q4_K gate with Q5_K up), as in qwen4_graph.hpp's qwen4_mixed_gu.
namespace qwen35_mixed_gu {

// A subset of the types dot_row_sg<T> decodes: each one costs two device kernels.
constexpr bool is_supported_type(uint32_t t) noexcept {
    return t == GGML_Q2_K || t == GGML_Q3_K || t == GGML_Q4_K || t == GGML_Q5_K || t == GGML_Q6_K || t == GGML_Q8_0 ||
           t == GGML_IQ4_XS;
}

// Fused banks leave the up weight unset, and its type means nothing.
constexpr bool is_mixed(bool fused, uint32_t gate_type, uint32_t up_type) noexcept { return !fused && gate_type != up_type; }

// An expert bank of [k, n] matrices.
inline void require_bank(const TensorInfo& t, int64_t k, int64_t n, int64_t experts) {
    if (k <= 0 || n <= 0 || experts <= 0 || !q35_match_dims(t, 3) || t.ne[0] != uint64_t(k) || t.ne[1] != uint64_t(n) ||
        t.ne[2] != uint64_t(experts) || t.ne[3] != 1)
        throw std::runtime_error("Invalid Qwen35 expert bank dimensions: " + t.name + " " + qwen35_load::dims_text(t));
}

inline void require_gate_up_pair(const TensorInfo& gate, const TensorInfo& up, int n_embd, int ff, int experts, int layer) {
    require_bank(gate, n_embd, ff, experts);
    require_bank(up, n_embd, ff, experts);
    if (is_mixed(false, gate.type, up.type) && !(is_supported_type(gate.type) && is_supported_type(up.type)))
        throw std::runtime_error(std::string("Unsupported mixed Qwen35 expert gate / up types ") + ggml_type_name(gate.type) +
                                 " / " + ggml_type_name(up.type) + " on layer " + std::to_string(layer));
}

// Stage 1 (UP_SILU = false) leaves the raw gate values in act_out, stage 2 replaces each with silu(gate) * up.
template <uint32_t WType, bool UP_SILU>
struct StageKernel {
    static constexpr int WG_SG = 8;
    const uint8_t* W;          // [n_local_exp, FF, K]
    const float* X;            // [M, K]
    const int32_t* exp_ids;    // [M, top_k]
    float* act_out;            // [M, top_k, FF]
    size_t rb, eb, total_rows;
    int top_k, FF, K, exp_lo, exp_hi;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<B70_SG>};
    }

    void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const size_t out = it.get_group(0) * WG_SG + sg.get_group_linear_id();
        if (out >= total_rows) return;
        const size_t mk = out / static_cast<size_t>(FF);
        const size_t row = out % static_cast<size_t>(FF);
        const int eid = exp_ids[mk];
        if (eid < exp_lo || eid >= exp_hi) {   // another rank's expert, or a negative id
            if constexpr (!UP_SILU) {
                if (lane == 0) act_out[out] = 0.0f;
            }
            return;
        }
        const uint8_t* wrow = W + static_cast<size_t>(eid - exp_lo) * eb + row * rb;
        const float v = dot_row_sg<WType>(sg, lane, wrow, X + (mk / static_cast<size_t>(top_k)) * static_cast<size_t>(K), K);
        if (lane != 0) return;
        if constexpr (UP_SILU) {
            const float gv = act_out[out];
            act_out[out] = (gv / (1.0f + sycl::exp(-gv))) * v;
        } else {
            act_out[out] = v;
        }
    }
};

template <bool UP_SILU>
inline void launch_stage(sycl::queue& q, const DevWeight& w, const float* X, const int32_t* exp_ids, float* act_out,
                         int M, int top_k, int ff, int K, int exp_lo, int exp_hi) {
    auto run = [&](auto tag) {
        using Kernel = StageKernel<decltype(tag)::value, UP_SILU>;
        const size_t rows = static_cast<size_t>(M) * static_cast<size_t>(top_k) * static_cast<size_t>(ff);
        constexpr size_t wg = static_cast<size_t>(Kernel::WG_SG) * B70_SG;
        const size_t groups = (rows + Kernel::WG_SG - 1) / Kernel::WG_SG;
        ::b70::prof_emit(q.parallel_for(sycl::nd_range<1>(groups * wg, wg),
                                        Kernel{w.ptr, X, exp_ids, act_out, w.row_bytes, w.expert_bytes, rows,
                                               top_k, ff, K, exp_lo, exp_hi}));
    };
    switch (w.type) {
        case GGML_Q2_K:   run(std::integral_constant<uint32_t, GGML_Q2_K>{});   break;
        case GGML_Q3_K:   run(std::integral_constant<uint32_t, GGML_Q3_K>{});   break;
        case GGML_Q4_K:   run(std::integral_constant<uint32_t, GGML_Q4_K>{});   break;
        case GGML_Q5_K:   run(std::integral_constant<uint32_t, GGML_Q5_K>{});   break;
        case GGML_Q6_K:   run(std::integral_constant<uint32_t, GGML_Q6_K>{});   break;
        case GGML_Q8_0:   run(std::integral_constant<uint32_t, GGML_Q8_0>{});   break;
        case GGML_IQ4_XS: run(std::integral_constant<uint32_t, GGML_IQ4_XS>{}); break;
        default: throw std::logic_error(std::string("Unsupported mixed Qwen35 gate/up type ") + ggml_type_name(w.type));
    }
}

// Writes FP32 [M, top_k, ff] to act_out, as launch_moe_gate_up_act() does for a single type.
inline void launch_gate_up(sycl::queue& q, const DevWeight& gate, const DevWeight& up, const float* X, const int32_t* exp_ids,
                           float* act_out, int M, int top_k, int ff, int K, int exp_lo, int exp_hi) {
    if (!q.is_in_order()) throw std::logic_error("Qwen35 mixed MoE gate/up needs an in-order queue");
    for (const DevWeight* w : {&gate, &up}) {
        const size_t rb = ggml_row_bytes(w->type, static_cast<uint64_t>(K));
        if (!w->ptr || !is_supported_type(w->type) || w->K != K || w->N != ff || w->n_experts != exp_hi - exp_lo ||
            w->row_bytes != rb || w->expert_bytes != rb * static_cast<size_t>(ff))
            throw std::logic_error("Qwen35 mixed MoE gate/up weight does not match its layout");
    }
    launch_stage<false>(q, gate, X, exp_ids, act_out, M, top_k, ff, K, exp_lo, exp_hi);
    launch_stage<true>(q, up, X, exp_ids, act_out, M, top_k, ff, K, exp_lo, exp_hi);
}

} // namespace qwen35_mixed_gu

// Wave-75M4B2: Canvas M-RoPE positions of a MiniCPM-o prompt, one forward chunk at a time (plain host code, no SYCL).
// A prompt holds a picture as ordinary marker tokens around the registered rows:
//   <image> [overview rows] </image>  then per slice  <slice> [slice rows] </slice>, and "\n" between two slice rows.
// CanvasMropePlanner::emit_image() lays that whole group out at once, markers included. Each row here takes its place in
// that layout, so a group may span forward chunks. The "\n" between slice rows may be missing (simplex framing has none):
// its place stays empty. A picture without markers gets the same row positions. Text and audio rows count up by one.
class MiniCpmOCanvasRows {
public:
    static constexpr int32_t IMAGE = 248078, IMAGE_END = 248079, SLICE = 248088, SLICE_END = 248089, NEWLINE = 198;
    struct Row {
        const minicpmo_canvas::CanvasImageSpec* spec = nullptr;   // null: a text or audio row
        int32_t first_id = 0;                                     // of the picture
    };

    void reset(int stream_pos = 0) {
        *this = MiniCpmOCanvasRows{};
        pos_ = stream_pos;
    }
    // Where the next text row goes. Once a picture group has begun, that is behind the whole group.
    int stream_pos() const noexcept { return pos_; }

    // out: [4][M] positions, section-major (t, h, w, 0). row_at(m) is called in row order. markers: the model has the
    // MiniCPM-o marker tokens. True when every row m sits at first_pos + m on all three axes, as in 1D RoPE.
    template <class RowAt>
    bool plan(int M, const int32_t* tokens, bool markers, RowAt&& row_at, std::vector<int32_t>& out, int& first_pos) {
        const size_t rows = static_cast<size_t>(M);
        out.assign(4 * rows, 0);
        bool linear = true;
        for (size_t m = 0; m < rows; ++m) {
            const Row row = row_at(static_cast<int>(m));
            const std::array<int32_t, 3> p = row.spec ? picture_row(row, tokens[m] - row.first_id)
                                                      : text_row(tokens[m], markers);
            for (size_t a = 0; a < 3; ++a) out[a * rows + m] = p[a];
            if (m == 0) first_pos = p[0];
            linear = linear && p[0] == first_pos + static_cast<int>(m) && p[1] == p[0] && p[2] == p[0];
        }
        return linear;
    }

private:
    int pos_ = 0;
    bool open_ = false;                 // the last row was <image>; it moves pos_ only if no picture follows
    std::vector<int32_t> group_;        // emit_image() of the latest picture
    int32_t group_id_ = 0;              // its first row id
    int next_ = 0;                      // expected index in group_; 0: the group is over
    int thumb_ = 0, slice_ = 0, cols_ = 0;

    int group_rows() const noexcept { return static_cast<int>(group_.size() / 4); }
    std::array<int32_t, 3> at(int i) const {
        const size_t n = group_.size() / 4, k = static_cast<size_t>(i);
        return {group_[k], group_[n + k], group_[2 * n + k]};
    }
    // The marker at index i of the group, or -1 for a picture row.
    int32_t marker(int i) const noexcept {
        if (i == 0) return IMAGE;
        if (i <= thumb_) return -1;
        if (i == thumb_ + 1) return IMAGE_END;
        const int per_slice = slice_ + 2, j = (i - thumb_ - 2) % (cols_ * per_slice + 1);
        if (j == cols_ * per_slice) return NEWLINE;
        const int k = j % per_slice;
        return k == 0 ? SLICE : k == slice_ + 1 ? SLICE_END : -1;
    }
    std::array<int32_t, 3> picture_row(const Row& row, int r) {
        if (r == 0 || group_.empty() || group_id_ != row.first_id) {
            minicpmo_canvas::CanvasMropePlanner planner(pos_);
            group_ = planner.emit_image(*row.spec);
            pos_ = planner.stream_pos();
            group_id_ = row.first_id;
            thumb_ = row.spec->thumb_tokens;
            slice_ = row.spec->slice_tokens;
            cols_ = row.spec->cols;
        }
        open_ = false;
        int i = 1 + r;
        if (r >= thumb_) {
            if (slice_ <= 0 || cols_ <= 0) throw std::out_of_range("MiniCPM-o Canvas: picture row outside its layout");
            const int s = (r - thumb_) / slice_;
            i = thumb_ + 2 + s * (slice_ + 2) + s / cols_ + 1 + (r - thumb_) % slice_;
        }
        if (r < 0 || i >= group_rows()) throw std::out_of_range("MiniCPM-o Canvas: picture row outside its layout");
        next_ = i + 1;
        return at(i);
    }
    std::array<int32_t, 3> text_row(int32_t token, bool markers) {
        if (open_) {   // an <image> without a picture was a plain text row
            open_ = false;
            ++pos_;
        }
        if (next_ > 0 && next_ < group_rows()) {
            int i = next_;
            if (token == SLICE && marker(i) == NEWLINE) ++i;
            if (token == marker(i)) {
                next_ = i + 1;
                return at(i);
            }
        }
        next_ = 0;
        if (markers && token == IMAGE) {
            open_ = true;
            const int32_t halo = std::max(pos_ - 1, 0);
            return {pos_, halo, halo};
        }
        const int32_t p = pos_++;
        return {p, p, p};
    }
};

class Qwen35Graph final : public ModelGraph, public Qwen35TapInterface, public Qwen35AudioInterface,
                          public Qwen35TtsInterface, public Qwen35DuplexInterface {
public:
    bool supports_sampling() const override { return true; }   // Wave-10B: single-sequence logits path
    bool supports_json_schema() const override { return true; }
    size_t min_uncommitted_kv_bytes_per_rank(size_t rank = 0) const override {
#if defined(B70_HAS_L0_BCS_INTEROP)
        if (!paged_kv()) return 0;
        return kv_growth_.min_uncommitted_bytes(static_cast<int>(rank), 256);
#else
        (void)rank;
        return 0;
#endif
    }
    static constexpr int MAX_WIDE_BATCH = 64;
    static constexpr int MAX_PREFILL_CHUNK = 256;         // default chunk; scratch never holds fewer rows
    static constexpr int PREFILL_CHUNK_LIMIT = 768;       // largest B70_QWEN35_PREFILL_CHUNK
    static constexpr int MAX_BATCH = MAX_WIDE_BATCH;

    // The raw GGML type identifies the inverse permutation. Carry the layout with
    // the rank-local allocation to every dense projection, including head prefixes.
    struct DenseWeight : DevWeight {
        using DevWeight::operator=;
        bool dense_dpas_repacked = false;
        ptq1::PlanarSurf ptq_planar{};
    };

    static bool ptq1_planar_eligible(const DenseWeight& w) {
        return ptq1::planar_enabled() && !w.ptq_planar.valid() && w.ptr && w.type == GGML_PTQ1_0 &&
               w.n_experts == 1 && w.N > 0 && w.K > 0 && w.K % 128 == 0 && !(reinterpret_cast<uintptr_t>(w.ptr) & 3u);
    }

    // Rows of LayerShard::w_gdn_stacked. The individual GDN weights are then non-owning views of its allocation.
    enum class GdnStackMode { None, QkvZAlphaBeta, ZAlphaBeta };

    enum class MoeReader { Raw, Kquant, Iq3, Iq12 };
    struct MoeLayout {
        MoeReader gu = MoeReader::Raw, down = MoeReader::Raw;
    };
    struct IqGrids {
        uint32_t iq3s[iq3_moe_dpas::iq3s_hf.size()], iq3xxs[iq3_moe_dpas::iq3xxs_hf.size()];
        uint32_t iq2s[iq12_moe_dpas::iq2s_hf.size()], iq2xs[iq12_moe_dpas::iq2xs_hf.size()];
        uint32_t iq2xxs[iq12_moe_dpas::iq2xxs_hf.size()], iq1m[iq12_moe_dpas::iq1m_hf.size()];
    };
    struct LayerShard {
        bool is_recurrent = true;
        bool is_moe = false;
        // LoraRuntime slots of the projections. -1: no adapter, or scale 0 only, so nothing differs from the base model.
        struct LoraSlots {
            int q = -1, k = -1, v = -1;                       // full attention
            int qkv = -1, z = -1, alpha = -1, beta = -1;      // Gated DeltaNet
            int out = -1;                                     // attn_output / ssm_out
            int gate = -1, up = -1, down = -1;                // dense FFN
        } lora_ids;
        float* attn_norm = nullptr;
        float* ffn_norm = nullptr; // GGUF tensor: post_attention_norm.weight

        // Full-attention weights (when !is_recurrent)
        DenseWeight wq, wk, wv, wo;
        bool wo_lossless_planar = false;
        float* q_norm = nullptr;
        float* k_norm = nullptr;
        sycl::half* k_f16 = nullptr;
        sycl::half* v_f16 = nullptr;
        int8_t*     k_q8  = nullptr;
        sycl::half* k_sc  = nullptr;
        int8_t*     v_q8  = nullptr;
        sycl::half* v_sc  = nullptr;

        // Gated DeltaNet weights & persistent states (when is_recurrent)
        DenseWeight wqkv;
        DenseWeight wgate_attn;
        DenseWeight w_ssm_alpha;
        DenseWeight w_ssm_beta;
        DenseWeight w_gdn_stacked;     // [wqkv;] wgate_attn; w_ssm_alpha; w_ssm_beta (gdn_stack_mode), read at M = 1
        GdnStackMode gdn_stack_mode = GdnStackMode::None;
        DenseWeight ssm_out;
        float* ssm_conv1d  = nullptr;
        float* ssm_a       = nullptr;
        float* ssm_dt_bias = nullptr;
        float* ssm_norm    = nullptr;
        float* conv_state  = nullptr;
        float* ssm_state   = nullptr;

        // Verify writes the recurrence to *_alt. Full acceptance swaps the pointers;
        // partial acceptance replays the committed rows from the rp_* inputs.
        float* conv_alt = nullptr;
        float* ssm_alt  = nullptr;
        float* rp_qkv   = nullptr;   // [MAX_DRAFT + 1, conv_dim_loc] verify conv1d input rows
        float* rp_g     = nullptr;   // [MAX_DRAFT + 1, hv_local]
        float* rp_beta  = nullptr;   // [MAX_DRAFT + 1, hv_local]

        // Dense SwiGLU FFN (when !is_moe)
        DenseWeight wgate, wup, wdown;
        DenseWeight wgu;               // Wave-13B: stacked [gate; up] rows [2 * ff_local, n_embd] (fused_gu)
        bool fused_gu = false;

        // MoE FFN (qwen35moe — e.g. Qwen3.6-35B-A3B)
        DenseWeight w_router;
        bool fused_moe_gu = false;
        MoeLayout moe_layout;
        DevWeight w_gate_exps;
        DevWeight w_up_exps;
        DevWeight w_down_exps;
        bool has_shexp = false;
        int shexp_ff_local = 0;
        bool fused_shexp_gu = false;
        DenseWeight w_gate_shexp;
        DenseWeight w_up_shexp;
        DenseWeight w_down_shexp;
        bool shexp_down_lossless_planar = false;
        float* w_gate_inp_shexp = nullptr; // [E] sigmoid scalar gate on shared expert

        // True for a weight inside the stacked GDN allocation: an in-place repack of it would corrupt the other readers.
        bool in_gdn_stack(const DenseWeight* w) const noexcept {
            if (gdn_stack_mode == GdnStackMode::None) return false;
            return w == &w_gdn_stacked || w == &wgate_attn || w == &w_ssm_alpha || w == &w_ssm_beta ||
                   (w == &wqkv && gdn_stack_mode == GdnStackMode::QkvZAlphaBeta);
        }
    };

    struct RankState {
        DevWeight tok_embd;
        DenseWeight lm_head;
        bool uses_quality_dpas = false;
        float* output_norm = nullptr;
        std::vector<LayerShard> layers;

        int32_t* d_tokens = nullptr;
        int32_t* d_argmax = nullptr;
        int32_t* d_mrope_pos = nullptr;   // Wave-15G: [4][prefill_chunk_] M-RoPE positions (attach_vision only)
        sycl::float2* d_mrope_cs_sn = nullptr;
        float* d_x = nullptr;
        float* d_norm = nullptr;
        float* d_rot = nullptr;
        const float* rot_source = nullptr;
        int rot_m = 0;
        int rot_k = 0;
        bool rot_grouped = false;
        std::unordered_map<int, float*> prism_signs;
        std::unordered_set<const uint8_t*> prism_forward;
        float* d_partial = nullptr;       // with P2P: always p2p_partial.cur() (never cache it across an allreduce)
        TpP2pDoubleBuffer p2p_partial;    // Wave-13A: two [MAX_PREFILL_CHUNK, E] phases when tp_p2p_req

        float* d_qfull = nullptr;
        float* d_q = nullptr;
        float* d_qgate = nullptr;
        float* d_k = nullptr;
        float* d_v = nullptr;
        float* d_attn = nullptr;
        b70::GqaSplitKWorkspace gqa_splitk_ws;

        float* d_qkv = nullptr;
        float* d_z = nullptr;
        float* d_alpha_raw = nullptr;
        float* d_beta_raw = nullptr;
        float* d_beta = nullptr;
        float* d_g = nullptr;
        float* d_gdn_q = nullptr;
        float* d_gdn_k = nullptr;
        float* d_gdn_v = nullptr;
        float* d_gdn_out = nullptr;
        float* d_gdn_norm = nullptr;
        uint32_t* qk_arrive = nullptr;   // [H_k], reused on this rank's in-order queue

        float* d_gate = nullptr;
        float* d_up = nullptr;
        float* d_act = nullptr;
        float* d_shexp_out = nullptr;
        float* d_router_logits = nullptr;
        int32_t* d_exp_ids = nullptr;
        float* d_exp_wts = nullptr;
        float* d_moe_act = nullptr;
        IqGrids* iq_grids = nullptr;
        float* d_logits = nullptr;
        // Wave-13B vocab-sharded lm_head (lm_shard): per-rank verify rows + greedy pick (local id, logit) pairs
        float* d_vnorm = nullptr;          // ranks > 0 (rank 0 uses Qwen35Graph::d_vnorm)
        float* d_vlogits = nullptr;        // [MAX_DRAFT + 1, v_local]
        int32_t* d_pick_ids = nullptr;     // [MAX_DRAFT + 1]
        float* d_pick_vals = nullptr;      // [MAX_DRAFT + 1]
    };

    ModelConfig cfg;
    int max_ctx = 8192;
    bool q8_kv = false;
    bool has_moe = false;
    int tp = 1;
    int cur_pos = 0;

    int h_local = 0;
    int kv_local = 0;
    int ff_local = 0;
    int exp_local = 0;
    int shexp_ff_loc_max = 0;
    int H_k = 16;
    int H_v = 32;
    int hv_local = 32;
    int S = 128;
    int qk_dim = 2048;
    int v_dim_loc = 4096;
    int conv_dim_loc = 8192;
    int n_trunk = 0;

    bool planar_on = false;   // Wave-13B B70_QWEN35_PLANAR (default 1)
    bool fuse_gu_on = false;  // Wave-13B B70_QWEN35_FUSE_GU (default 1)
    const bool fuse_p2p_norm_ = env_flag("B70_QWEN35_FUSE_P2P_NORM", false);
    const bool fuse_p2p_add_  = env_flag("B70_QWEN35_FUSE_P2P_ADD", true);
    bool lm_shard = false;    // Wave-13B B70_QWEN35_LM_SHARD (default 1, TP > 1 with an untied output.weight)
    int v_local = 0;          // lm_head rows per rank (vocab_size unless lm_shard)

    const qwen35_dense_dpas::Mode dense_dpas_mode = qwen35_dense_dpas::parse_mode(std::getenv("B70_QWEN35_DENSE_DPAS"));
    const bool dense_dpas_enabled = dense_dpas_mode != qwen35_dense_dpas::Mode::Off;
    const bool trunk_dense_dpas_enabled = dense_dpas_enabled &&
        (!has_moe || cfg.n_embd > 2048 || env_flag("B70_QWEN35_MOE_DENSE_DPAS", false));
    // Every eligible trunk projection takes the XMX layout. B70_QWEN35_MOE_DENSE_DPAS=1 on a small MoE asks for that too.
    const bool dense_dpas_forced = dense_dpas_mode == qwen35_dense_dpas::Mode::Force || (has_moe && cfg.n_embd <= 2048);
    const DenseDpasPlan dense_dpas_prefill_plan = kernel_plan::dense_dpas_plan(MAX_PREFILL_CHUNK);
    bool lm_head_dense_dpas = true;   // auto: raw as soon as one trunk projection stays raw (choose_dense_dpas_head)
    const bool kquant_moe_dpas_enabled =
        !has_moe || cfg.n_embd > 2048 || env_flag("B70_QWEN35_MOE_KQUANT_DPAS", false);
    const bool moe_dpas_enabled = env_flag("B70_QWEN35_MOE_DPAS", true);
    const bool q8p_dpas_enabled = env_flag("B70_Q8P_DPAS_M8", true);
    const bool gdn_zerocopy_verify = env_flag("B70_QWEN35_GDN_ZEROCOPY_VERIFY", true);
    // Wave-16S: B70_QWEN35_GDN_XMX (default 1) runs balanced / speed forward chunks of at least
    // B70_QWEN35_GDN_XMX_MIN_M rows (default 32, Qwen4Graph's threshold; floor 16) through the chunkwise WY XMX
    // GDN recurrence (launch_gdn_xmx_prefill). Lossless keeps the exact sequential launch_gdn_step.
    const bool gdn_xmx_enabled = env_flag("B70_QWEN35_GDN_XMX", true);
    const int gdn_xmx_min_m = std::max(16, env_int("B70_QWEN35_GDN_XMX_MIN_M", 32));
    // Wave-75M3A (see the file header).
    const bool gdn_slm_prefill_enabled = env_flag("B70_QWEN35_GDN_SLM_PREFILL", true);
    const bool stack_gdn_proj_enabled = env_flag("B70_QWEN35_STACK_GDN_PROJ", true);
    const bool planar_lm_head_enabled = env_flag("B70_QWEN35_PLANAR_LM_HEAD", false);
    const bool reuse_xmx_split_enabled = env_flag("B70_QWEN35_REUSE_XMX_SPLIT", true);
    // Wave-75M3B (see the file header).
    const bool dense_pf_team_enabled = env_flag("B70_QWEN35_DENSE_PF_TEAM", true);
    const bool dense_pf_1plane_enabled = env_flag("B70_QWEN35_DENSE_PF_1PLANE", true);
    const bool dense_pf_q6kp_enabled = env_flag("B70_QWEN35_DENSE_PF_Q6KP", true);   // Wave-75M3C
    int prefill_chunk_ = MAX_PREFILL_CHUNK;   // rows per forward_chunk; set once before the scratch, lowered by a drafter
    QualityMode quality_mode = QualityMode::Lossless;
    int gate_ff = 0;          // allocated width of d_gate (may hold stacked gate/up)
    bool wo_layout_pending = false;  // first quality selection, or first inference for direct graph callers
    bool dense_dpas_valid = true;

    bool prism_active = false;
    bool prism_gdn_v_grouped = false;
    int prism_block_size = 0;
    bool prism_inverse_embedding = false;
    std::unordered_set<std::string> prism_weight_names;
    std::unordered_map<int, std::vector<float>> prism_sign_host;

    // The identity of the loaded model for the picture slice cache keys: every byte of every GGUF shard plus the loaded
    // tensor table. The constructor records the shards (canonical path + file identity) and hashes the table;
    // attach_minicpmo_vision hashes the shards after checking file identity before and after hashing, so a text-only load
    // never reads its weights twice and a replaced or modified file is refused.
    struct FileIdentity {
        uint64_t size = 0, dev = 0, ino = 0;
        int64_t mtime_sec = 0, mtime_nsec = 0, ctime_sec = 0, ctime_nsec = 0;
        bool operator==(const FileIdentity&) const noexcept = default;
    };
    struct WeightShard { std::string path; FileIdentity id{}; };
    std::vector<WeightShard> model_weight_shards_;   // the primary file, then GGUFFile::extra_files in order
    ::b70::pckpt::Digest model_tensor_dir_sha256_{};
    ::b70::minicpmo_slice_cache::Digest model_weights_sha256_{};
    bool model_weights_digest_ready_ = false;
    // The session the slice cache holds entries for (`O slice_cache_session <n>`). reset() keeps it, and the cache.
    uint64_t active_slice_cache_session_id_ = 1;

    static bool stat_mapped_file(const MappedFile& mf, FileIdentity& out) noexcept {
        out = {};
#ifdef _WIN32
        BY_HANDLE_FILE_INFORMATION info{};
        if (!mf.hFile || mf.hFile.get() == INVALID_HANDLE_VALUE || !::GetFileInformationByHandle(mf.hFile.get(), &info))
            return false;
        out.size = (uint64_t(info.nFileSizeHigh) << 32) | uint64_t(info.nFileSizeLow);
        out.dev = uint64_t(info.dwVolumeSerialNumber);
        out.ino = (uint64_t(info.nFileIndexHigh) << 32) | uint64_t(info.nFileIndexLow);
        out.mtime_sec = (int64_t(info.ftLastWriteTime.dwHighDateTime) << 32) | int64_t(info.ftLastWriteTime.dwLowDateTime);
        return out.size > 0;
#else
        struct stat st{};
        if (mf.fd < 0 || ::fstat(mf.fd, &st) != 0 || st.st_size <= 0) return false;
        out.size = uint64_t(st.st_size);
        out.dev = uint64_t(st.st_dev);
        out.ino = uint64_t(st.st_ino);
        out.mtime_sec = int64_t(st.st_mtim.tv_sec);
        out.mtime_nsec = int64_t(st.st_mtim.tv_nsec);
        out.ctime_sec = int64_t(st.st_ctim.tv_sec);
        out.ctime_nsec = int64_t(st.st_ctim.tv_nsec);
        return true;
#endif
    }

    // SHA-256 of ["ARCPCKP3/weights" | u32 shard count | pckpt::hash_mapped_file(each shard) | tensor table SHA-256].
    // with_shard(i, use) calls use(const MappedFile&) with shard i.
    template <class WithShard>
    static ::b70::pckpt::Digest hash_weight_shards(uint32_t count, const ::b70::pckpt::Digest& tensor_dir,
                                                   WithShard&& with_shard) {
        ::b70::pckpt::Sha256 sha;
        sha.update("ARCPCKP3/weights", 16);
        ::b70::pckpt::hash_u32(sha, count);
        for (uint32_t i = 0; i < count; ++i)
            with_shard(size_t(i), [&](const MappedFile& mf) {
                std::string err;
                if (!::b70::pckpt::hash_mapped_file(sha, mf, err))
                    throw std::runtime_error("Qwen35Graph: cannot hash the model weights: " + err);
            });
        sha.update(tensor_dir.data(), tensor_dir.size());
        return sha.finish();
    }
    void record_model_weights(const GGUFFile& gguf) {
        uint64_t total_bytes = 0;
        uint32_t shard_count = 0;
        std::string err;
        if (!::b70::pckpt::weights_shard_totals(gguf, total_bytes, shard_count, err))
            throw std::runtime_error("Qwen35Graph: invalid model weight shards: " + err);
        ::b70::pckpt::Sha256 dir;
        ::b70::pckpt::hash_tensor_directory(dir, gguf);
        model_tensor_dir_sha256_ = dir.finish();
        const auto shard = [&](size_t i) -> const MappedFile& { return i == 0 ? gguf.file : *gguf.extra_files[i - 1]; };
        bool on_disk = true;
        model_weight_shards_.clear();
        model_weight_shards_.reserve(shard_count);
        for (size_t i = 0; i < shard_count; ++i) {
            const MappedFile& mf = shard(i);
            std::string path = mf.path;
            if (!path.empty()) {
                std::error_code ec;
                const std::filesystem::path canon = std::filesystem::weakly_canonical(path, ec);
                if (!ec && !canon.empty()) path = canon.string();
            }
            FileIdentity id{};
            const bool have_id = !mf.path.empty() && stat_mapped_file(mf, id);
            model_weight_shards_.push_back({std::move(path), id});
            on_disk = on_disk && have_id;
        }
        if (on_disk) return;
        // A shard without a path or file identity cannot be verified again later: hash the mapped bytes now.
        model_weights_sha256_ = hash_weight_shards(shard_count, model_tensor_dir_sha256_,
                                                   [&](size_t i, auto&& use) { use(shard(i)); });
        model_weights_digest_ready_ = true;
    }
    void ensure_model_weights_digest() {
        if (model_weights_digest_ready_) return;
        if (model_weight_shards_.size() > std::numeric_limits<uint32_t>::max())
            throw std::runtime_error("Qwen35Graph: too many model weight shards");
        model_weights_sha256_ = hash_weight_shards(
            static_cast<uint32_t>(model_weight_shards_.size()), model_tensor_dir_sha256_, [&](size_t i, auto&& use) {
                const WeightShard& s = model_weight_shards_[i];
                const MappedFile mf(s.path);
                FileIdentity before{}, after{};
                if (!stat_mapped_file(mf, before) || !(before == s.id))
                    throw std::runtime_error("Qwen35Graph: the model file changed after it was loaded: " + s.path);
                use(mf);
                if (!stat_mapped_file(mf, after) || !(after == s.id))
                    throw std::runtime_error("Qwen35Graph: the model file changed while hashing: " + s.path);
            });
        model_weights_digest_ready_ = true;
    }

    // ssm_beta_alpha.weight (bartowski MiniCPM-o 5.5), used only when a layer lacks the separate tensors.
    static const TensorInfo* fused_beta_alpha(const GGUFFile& gguf, const std::string& pre) {
        if (gguf.find(pre + "ssm_alpha.weight") && gguf.find(pre + "ssm_beta.weight")) return nullptr;
        return gguf.find(pre + "ssm_beta_alpha.weight");
    }

    void load_prism_metadata(const GGUFFile& gguf) {
        const auto version = gguf.meta_i.find("prism.hadamard.version");
        if (version == gguf.meta_i.end()) return;
        prism_active = true;
        if (version->second != 1) throw std::runtime_error("unsupported prism.hadamard.version");
        if (has_moe) throw std::runtime_error("prism.hadamard is not supported by the dense-only PTQ path for qwen35moe");
        const auto required_i = [&](const char* key) -> int64_t {
            const auto it = gguf.meta_i.find(key);
            if (it == gguf.meta_i.end()) throw std::runtime_error(std::string("missing ") + key);
            return it->second;
        };
        const auto required_s = [&](const char* key) -> const std::string& {
            const auto it = gguf.meta_s.find(key);
            if (it == gguf.meta_s.end()) throw std::runtime_error(std::string("missing ") + key);
            return it->second;
        };
        const int64_t block = required_i("prism.hadamard.block_size");
        if (block <= 0 || block > std::numeric_limits<int>::max() || (block & (block - 1)) != 0)
            throw std::runtime_error("invalid prism.hadamard.block_size");
        prism_block_size = static_cast<int>(block);
        if (required_s("prism.hadamard.transform") != "normalized-sylvester-walsh-hadamard")
            throw std::runtime_error("unsupported prism.hadamard.transform");
        if (required_s("prism.hadamard.axis") != "input-last-dimension")
            throw std::runtime_error("unsupported prism.hadamard.axis");
        const std::string& sign_mode = required_s("prism.hadamard.sign_mode");
        if (sign_mode != "explicit" && sign_mode != "identity")
            throw std::runtime_error("unsupported prism.hadamard.sign_mode");
        const auto names = gguf.meta_sa.find("prism.hadamard.weight_names");
        if (names == gguf.meta_sa.end() || names->second.empty())
            throw std::runtime_error("prism.hadamard.weight_names is empty");
        for (const std::string& name : names->second) {
            if (!prism_weight_names.insert(name).second) throw std::runtime_error("duplicate Prism weight: " + name);
        }
        const auto inverse = gguf.meta_sa.find("prism.hadamard.inverse_weight_names");
        prism_inverse_embedding = inverse != gguf.meta_sa.end() && !inverse->second.empty();
        if (prism_inverse_embedding && (inverse->second.size() != 1 || inverse->second.front() != "token_embd.weight"))
            throw std::runtime_error("only token_embd.weight is a supported Prism inverse table");
        if (sign_mode == "explicit") {
            const auto widths = gguf.meta_ia.find("prism.hadamard.sign_widths");
            const auto values = gguf.meta_ia.find("prism.hadamard.sign_values");
            if (widths == gguf.meta_ia.end() || values == gguf.meta_ia.end() || widths->second.empty())
                throw std::runtime_error("explicit Prism signs require sign_widths and sign_values");
            size_t off = 0;
            for (int64_t w : widths->second) {
                if (w <= 0 || w > std::numeric_limits<int>::max() || w % prism_block_size != 0 || static_cast<uint64_t>(w) > values->second.size() - off)
                    throw std::runtime_error("invalid Prism sign width");
                auto [it, inserted] = prism_sign_host.try_emplace(static_cast<int>(w));
                if (!inserted) throw std::runtime_error("duplicate Prism sign width");
                auto& dst = it->second;
                dst.reserve(static_cast<size_t>(w));
                for (int64_t i = 0; i < w; ++i) {
                    const int64_t v = values->second[off + static_cast<size_t>(i)];
                    if (v != 1 && v != -1) throw std::runtime_error("Prism signs must be +/-1");
                    dst.push_back(static_cast<float>(v));
                }
                off += static_cast<size_t>(w);
            }
            if (off != values->second.size()) throw std::runtime_error("Prism sign_values length mismatch");
        }
        const auto grouped = gguf.meta_i.find("prism.hadamard.gdn_v_grouped");
        prism_gdn_v_grouped = grouped != gguf.meta_i.end() && grouped->second != 0;

        // Validate the actual dense graph's shapes and every transform target before uploading.
        auto unmatched = prism_weight_names;
        auto check = [&](const std::string& name, int width, int rows, bool foldable = false) {
            const auto& t = gguf.require(name);
            if (!q35_match_dims(t, rows ? 2u : 1u) || t.ne[0] != static_cast<uint64_t>(width) ||
                (rows && t.ne[1] != static_cast<uint64_t>(rows)))
                throw std::runtime_error("unexpected Prism tensor dimensions: " + name);
            const bool rotated = (foldable && unmatched.erase(name)) ||
                                 (prism_inverse_embedding && name == "token_embd.weight");
            if (rotated && (width % prism_block_size || (sign_mode == "explicit" && !prism_sign_host.count(width))))
                throw std::runtime_error("missing signs or incompatible Prism transform width: " + name);
        };
        const int qdim = cfg.n_heads * cfg.head_dim;
        const int kvdim = cfg.n_kv_heads * cfg.head_dim;
        check("token_embd.weight", cfg.n_embd, cfg.vocab_size);
        check("output_norm.weight", cfg.n_embd, 0);
        if (gguf.find("output.weight")) check("output.weight", cfg.n_embd, cfg.vocab_size, true);
        for (int l = 0; l < n_trunk; ++l) {
            const std::string pre = "blk." + std::to_string(l) + ".";
            check(pre + "attn_norm.weight", cfg.n_embd, 0);
            check(pre + "post_attention_norm.weight", cfg.n_embd, 0);
            check(pre + "ffn_gate.weight", cfg.n_embd, cfg.n_ff, true);
            check(pre + "ffn_up.weight", cfg.n_embd, cfg.n_ff, true);
            check(pre + "ffn_down.weight", cfg.n_ff, cfg.n_embd, true);
            if (cfg.layer_is_recurrent.at(l)) {
                if (fused_beta_alpha(gguf, pre))
                    throw std::runtime_error("prism.hadamard does not support the fused " + pre + "ssm_beta_alpha.weight");
                check(pre + "attn_qkv.weight", cfg.n_embd, conv_dim_loc, true);
                check(pre + "attn_gate.weight", cfg.n_embd, v_dim_loc, true);
                check(pre + "ssm_out.weight", v_dim_loc, cfg.n_embd, true);
                check(pre + "ssm_alpha.weight", cfg.n_embd, H_v);
                check(pre + "ssm_beta.weight", cfg.n_embd, H_v);
                check(pre + "ssm_conv1d.weight", 4, conv_dim_loc);
                check(pre + "ssm_a", H_v, 0);
                check(pre + "ssm_dt.bias", H_v, 0);
                check(pre + "ssm_norm.weight", S, 0);
            } else {
                check(pre + "attn_q.weight", cfg.n_embd, 2 * qdim, true);
                check(pre + "attn_k.weight", cfg.n_embd, kvdim, true);
                check(pre + "attn_v.weight", cfg.n_embd, kvdim, true);
                check(pre + "attn_output.weight", qdim, cfg.n_embd, true);
                if (gguf.find(pre + "attn_q_norm.weight")) check(pre + "attn_q_norm.weight", cfg.head_dim, 0);
                if (gguf.find(pre + "attn_k_norm.weight")) check(pre + "attn_k_norm.weight", cfg.head_dim, 0);
            }
        }
        if (!unmatched.empty())
            throw std::runtime_error("unsupported Prism forward transform target: " + *unmatched.begin());
    }

    void invalidate_rotation(RankState& rk) const { rk.rot_source = nullptr; }

    const float* rotated_input(sycl::queue& q, RankState& rk, const float* X, int M, int K, bool grouped) const {
        if (!prism_active) return X;
        if (rk.rot_source == X && rk.rot_m == M && rk.rot_k == K && rk.rot_grouped == grouped) return rk.d_rot;
        const auto sign = rk.prism_signs.find(K);
        const float* signs = nullptr;
        if (!prism_sign_host.empty()) {
            if (sign == rk.prism_signs.end()) throw std::runtime_error("missing Prism sign vector for width " + std::to_string(K));
            signs = sign->second;
        }
        const int rep = grouped && prism_gdn_v_grouped ? H_v / H_k : 0;
        const int hd = rep > 1 ? K / H_v : 0;
        const int nk = rep > 1 ? H_k : 0;
        ptq10::launch_fwht(q, X, signs, rk.d_rot, M, K, false, hd, nk, rep, prism_block_size);
        rk.rot_source = X;
        rk.rot_m = M;
        rk.rot_k = K;
        rk.rot_grouped = grouped;
        return rk.d_rot;
    }

    bool q8p_dpas_active() const { return q8p_dpas_enabled && quality_mode != QualityMode::Lossless; }
    bool allow_ptq1_xmx() const {
        return quality_mode != QualityMode::Lossless && (!verify_mode_on() || ptq1::xmx_m8_enabled());
    }

    static const sycl::half* ptq1_xmx_input(sycl::queue& q, const float* X, int M, int K, int N, bool allow_xmx) {
        if (!ptq1::xmx_eligible(allow_xmx, N, K, M) || !q.is_in_order()) return nullptr;
        const size_t padded = static_cast<size_t>(ptq1::xmx_pad_rows(M));
        // All graph inputs (including d_rot) are rank-owned allocations separate from the pool.
        // acquire counts 16-bit elements, including the zero-filled rows loaded by the last M tile.
        sycl::ext::oneapi::bfloat16* packed = nullptr;
        float* unused_sums = nullptr;
        xmx_scratch_pool().acquire(q, padded * static_cast<size_t>(K), 0, packed, unused_sums);
        launch_xmx_split_x<1>(q, X, packed, nullptr, M, static_cast<int>(padded), K);
        return reinterpret_cast<const sycl::half*>(packed);
    }

    // True when launch_gemm() runs this projection through its M > 32 launch_gemm_xmx_dpas<T, 4, 8>, the only call
    // that honours reuse_p. It splits X into the queue's scratch: two bf16 planes of ceil(M / 32) * 32 rows, plus the
    // 32-element sums for a type with a dmin term. Only Q4_K / Q6_K (raw or planar) take that call for every N >= 16.
    static bool writes_wide_xmx_split(const DenseWeight& w, int N, int K, int M, const GemvPlan& plan) noexcept {
        if (w.dense_dpas_repacked || (w.type != GGML_Q4_K && w.type != GGML_Q4_K_P &&
                                      w.type != GGML_Q6_K && w.type != GGML_Q6_K_P)) return false;
        const bool simd_wide = M <= plan.simd_wide_max && ((N <= 256 && K <= 2048) || (K <= 512 && N <= 2048));
        return M > 32 && plan.xmx_prefill && !plan.verify && !simd_wide && N >= 16 && K % 256 == 0;
    }
    // May `next` read the split `prev` left behind? The caller launches them back to back on one in-order queue with
    // the same X, K and M, and nothing in between splits another input. Q6_K writes no sums, so Q4_K after it must split.
    bool can_reuse_xmx_split(const DenseWeight& prev, int prev_n, const DenseWeight& next, int next_n,
                             int K, int M) const {
        if (!reuse_xmx_split_enabled || tp != 1 || prism_active || M <= 32) return false;
        const GemvPlan plan = kernel_plan::gemv_runtime_plan();
        auto sums = [](const DenseWeight& w) { return w.type == GGML_Q4_K || w.type == GGML_Q4_K_P; };
        return writes_wide_xmx_split(prev, prev_n, K, M, plan) && writes_wide_xmx_split(next, next_n, K, M, plan) &&
               (sums(prev) || !sums(next));
    }

    // reuse_p: only with can_reuse_xmx_split() for the launch just before this one.
    void launch_dense_gemm(sycl::queue& q, const DenseWeight& w, const float* X, float* Y,
                           int N, int K, int M, const float* bias = nullptr, bool add_to_y = false,
                           bool reuse_p = false) const {
        if (w.dense_dpas_repacked) {
            // An MTP shortlist is a prefix of whole 16-row bands. Retain the
            // full shard's reduction geometry while writing only N logits.
            if (N > w.N || K != w.K || !dense_kquant_iq4xs_dpas::launch_dense_dpas_m8(
                    q, w.type, w.ptr, X, Y, N, K, M, bias, add_to_y, nullptr, w.N,
                    kernel_plan::dense_dpas_plan(M), ::b70::prof_emit))
                throw std::logic_error("Qwen35: invalid surface or shape for packed dense weight");
            return;
        }
        if (w.type == GGML_Q8_0_P && M <= 8 && q8p_dpas_active() &&
            K == w.K && q8p_dpas::launch_q8p_dpas_m8(q, w.type, w.ptr, X, Y, N, K, M, bias, add_to_y, w.N, ::b70::prof_emit))
            return;
        launch_gemm(q, w.type, w.ptr, X, Y, N, K, M, bias, add_to_y, reuse_p, false, std::nullopt,
                    kernel_plan::gemv_runtime_plan(), drafter_mode_on());
    }

    void launch_prism_gemm(sycl::queue& q, RankState& rk, const DenseWeight& w,
                           const float* X, float* Y, int N, int K, int M,
                           const float* bias = nullptr, bool add_to_y = false, bool gdn_grouped = false,
                           bool reuse_p = false) {
        const float* input = prism_active && rk.prism_forward.count(w.ptr) ? rotated_input(q, rk, X, M, K, gdn_grouped) : X;
        if (ptq10::is_prism_quant(w.type)) {
            const bool allow_xmx = allow_ptq1_xmx();
            const sycl::half* packed = nullptr;
            if (w.type == GGML_PTQ1_0 && allow_xmx && ptq1::shape_ok(w.ptr, input, Y, N, K, M))
                packed = ptq1_xmx_input(q, input, M, K, N, allow_xmx);
            if (!ptq1::try_launch_gemm(q, w.ptr, input, Y, N, K, M, bias, add_to_y, w.type, allow_xmx, packed,
                                       w.ptq_planar.valid() ? &w.ptq_planar : nullptr))
                ptq10::launch_gemm(q, w.ptr, input, Y, N, K, M, bias, add_to_y, w.type);
        }
        else
            launch_dense_gemm(q, w, input, Y, N, K, M, bias, add_to_y, reuse_p);
    }

    // ---- Wave-75M3B: raw Q4_K / Q6_K prefill teams. Wave-75M3C: planar Q6_K_P too.
    bool dense_pf_1plane_active() const noexcept {
        return dense_pf_team_enabled && dense_pf_1plane_enabled && quality_mode != QualityMode::Lossless;
    }
    bool dense_pf_q6kp_active() const noexcept { return dense_pf_team_enabled && dense_pf_q6kp_enabled; }
    bool dense_pf_team_active(int M) const noexcept {
        return dense_pf_team_enabled && tp == 1 && !prism_active && !verify_mode_on() && M >= 32;
    }

    // Whose split of x is in xmx_scratch_pool(). It knows only the address of x, so it lives in one layer half, where x is not
    // rewritten, and any other user of the pool in between has to clear() it. Leaving the scope, also by a throw, drops it.
    struct DensePfSplit {
        const sycl::ext::oneapi::bfloat16* P = nullptr;
        const float *sx = nullptr, *x = nullptr;
        int M = 0, Mpad = 0, K = 0;
        bool one_plane = false, has_sx = false;
        DensePfSplit() = default;
        ~DensePfSplit() { clear(); }
        DensePfSplit(const DensePfSplit&) = delete;
        DensePfSplit& operator=(const DensePfSplit&) = delete;
        void clear() noexcept { P = nullptr, sx = nullptr, x = nullptr, M = Mpad = K = 0, one_plane = has_sx = false; }
        bool holds(const sycl::ext::oneapi::bfloat16* p, const float* sums, const float* src, int rows, int pad, int k,
                   bool one, bool need_sx) const noexcept {
            return p && P == p && x == src && M == rows && Mpad == pad && K == k && one_plane == one &&
                   (!need_sx || (has_sx && sx == sums));
        }
    };
    struct DensePfOut {
        const DenseWeight& w;
        float* y;
        int n;
    };

    // Wave-75M5K: raw Q4_K gate / up and Q4_K or Q6_K down experts, one weight pass per 32 rows of an expert. Same FP16 DPAS
    // sums as launch_moe_ffn_xmx(); SwiGLU rounds differently, so Lossless never comes here. False: nothing was submitted.
    bool moe_expert_major_eligible(const LayerShard& lw, int lo, int hi) const noexcept {
        return quality_mode != QualityMode::Lossless && !lw.fused_moe_gu && lw.w_up_exps.ptr &&
               lw.w_gate_exps.type == GGML_Q4_K && lw.w_up_exps.type == GGML_Q4_K &&
               (lw.w_down_exps.type == GGML_Q4_K || lw.w_down_exps.type == GGML_Q6_K) &&
               cfg.expert_used_count > 0 && cfg.expert_ff_len > 0 && cfg.expert_ff_len % 256 == 0 &&
               cfg.n_embd > 0 && cfg.n_embd % 256 == 0 && hi > lo && hi - lo <= 512;
    }

    bool moe_expert_major_active() const noexcept {
#ifndef B70_XE_LPG
        if (quality_mode == QualityMode::Lossless || !has_moe) return false;
        const GemvPlan gemv = kernel_plan::gemv_runtime_plan();
        if (!gemv.xmx_prefill || !gemv.moe_xmx || gemv.moe_mt != 0 || gemv.verify) return false;
        for (int r = 0; r < tp; ++r) {
            if (!devs[static_cast<size_t>(r)].q.is_in_order()) continue;
            const int lo = r * exp_local, hi = lo + exp_local;
            for (const auto& lw : ranks[static_cast<size_t>(r)].layers) {
                if (lw.moe_layout.down == MoeReader::Raw && moe_expert_major_eligible(lw, lo, hi))
                    return true;
            }
        }
#endif
        return false;
    }

    bool launch_moe_expert_major([[maybe_unused]] sycl::queue& q, [[maybe_unused]] const RankState& rk,
                                 const LayerShard& lw, [[maybe_unused]] float* dst, int M, int lo, int hi,
                                 [[maybe_unused]] bool residual) const {
        namespace pf = qwen35::moe_pf;
        const auto& gu = lw.w_gate_exps;
        const auto& dn = lw.w_down_exps;
        const int top = cfg.expert_used_count, ff = cfg.expert_ff_len, e = cfg.n_embd;
        if (!moe_expert_major_eligible(lw, lo, hi) || M < 32 || !q.is_in_order())
            return false;
#ifndef B70_XE_LPG
        const GemvPlan gemv = kernel_plan::gemv_runtime_plan();
        if (!gemv.xmx_prefill || !gemv.moe_xmx || gemv.moe_mt != 0 || gemv.verify) return false;
        const int64_t pairs = int64_t(M) * top;
        if (pairs > pf::kMoeEmMaxPairs) return false;
        const int total_pairs = int(pairs);

        pf::MoeEmArgs a;
        a.w_down_type = dn.type;
        a.W_gate = gu.ptr, a.W_up = lw.w_up_exps.ptr, a.W_down = dn.ptr;
        a.X = rk.d_norm, a.exp_ids = rk.d_exp_ids, a.exp_wts = rk.d_exp_wts, a.out = dst;
        a.M = M, a.top_k = top, a.FF_exp = ff, a.E = e;
        a.add_to_out = residual;
        a.exp_lo = lo, a.exp_hi = hi;
        a.max_items = pf::moe_em_max_items(total_pairs, hi - lo);
        a.Mpad = pf::moe_em_mpad(total_pairs);

        MoeGroupPlan plan;
        gemv_moe_pool(gemv).acquire(q, a.max_items, total_pairs, size_t(total_pairs) * size_t(e), plan, a.d_work);
        a.d_num_items = plan.d_num_tiles, a.d_item_exp = plan.d_tile_exp;
        a.d_item_start = plan.d_tile_start, a.d_item_len = plan.d_tile_len;
        a.d_sorted_tok = plan.d_sorted_tok, a.d_slot_to_pos = plan.d_slot_to_pos;

        // The pool counts bfloat16 elements, which are as wide as the FP16 ones stored here.
        const size_t pad = size_t(a.Mpad), p_in = pad * size_t(e), p_down = pad * size_t(ff);
        const size_t sx_in = pad * size_t(e / 32), sx_down = dn.type == GGML_Q4_K ? pad * size_t(ff / 32) : 0;
        sycl::ext::oneapi::bfloat16* P = nullptr;
        float* sx = nullptr;
        gemv_xmx_pool(gemv).acquire(q, p_in + p_down, sx_in + sx_down, P, sx);
        a.d_p_in = reinterpret_cast<sycl::half*>(P);
        a.d_p_down = a.d_p_in + p_in;
        a.d_sx_in = sx;
        a.d_sx_down = sx_down ? sx + sx_in : nullptr;
        return pf::try_launch_moe_em_ffn(q, a, ::b70::prof_emit);
#else
        return false;
#endif
    }

    // One team launch for these projections of x, all of one type. False: nothing was submitted, and the caller takes the
    // launches it had before. need_sx: a later Q4_K launch under the same split follows a Q6_K one.
    bool launch_dense_pf_team(sycl::queue& q, DensePfSplit& split, std::initializer_list<DensePfOut> outs, const float* x,
                              int K, int M, bool add_to_y = false, bool need_sx = false) const {
        namespace pf = qwen35::dense_pf;
        if (!dense_pf_team_active(M) || !q.is_in_order() || outs.size() < 1 || outs.size() > 4) return false;
        const GemvPlan gemv = kernel_plan::gemv_runtime_plan();
        if (!gemv.xmx_prefill || gemv.verify) return false;
        const int type = static_cast<int>(outs.begin()->w.type);
        if (type != GGML_Q4_K && type != GGML_Q6_K && !(type == GGML_Q6_K_P && dense_pf_q6kp_active())) return false;
        pf::RawTeamArgs a;
        int i = 0;
        for (const DensePfOut& o : outs) {
            if (!o.w.ptr || static_cast<int>(o.w.type) != type || o.w.dense_dpas_repacked || o.w.K != K || o.w.N != o.n) return false;
            // launch_gemm() gives these to the SIMT kernels, whose FP32 sums have another order (M = 32 only by default).
            if (M <= gemv.simd_wide_max && ((o.n <= 256 && K <= 2048) || (K <= 512 && o.n <= 2048))) return false;
            switch (i++) {
                case 0: a.w0 = o.w.ptr, a.y0 = o.y, a.n0 = o.n; break;
                case 1: a.w1 = o.w.ptr, a.y1 = o.y, a.n1 = o.n; break;
                case 2: a.w2 = o.w.ptr, a.y2 = o.y, a.n2 = o.n; break;
                default: a.w3 = o.w.ptr, a.y3 = o.y, a.n3 = o.n; break;
            }
        }
        pf::DensePrefillTeamPlan plan;
        plan.one_plane = dense_pf_1plane_active();
        const bool sums = need_sx || type == GGML_Q4_K;
        if (K < 256 || K % 256 != 0 || M < plan.min_m) return false;
        a.K = K, a.M = M, a.Mpad = (M + 31) / 32 * 32, a.add_to_y = add_to_y;
        // Validate non-scratch shape/alignment before growing xmx_scratch_pool().
        {
            alignas(64) static constexpr uint8_t kProbeP = 0;
            alignas(16) static constexpr float kProbeSx = 0.0f;
            pf::RawTeamArgs probe = a;
            probe.P = reinterpret_cast<const sycl::ext::oneapi::bfloat16*>(&kProbeP);
            probe.sx = sums ? &kProbeSx : nullptr;
            if (!pf::raw_team_ok(type, probe, plan)) return false;
        }
        sycl::ext::oneapi::bfloat16* P = nullptr;
        float* sx = nullptr;
        const size_t plane = static_cast<size_t>(a.Mpad) * static_cast<size_t>(K);
        xmx_scratch_pool().acquire(q, (plan.one_plane ? 1 : 2) * plane, sums ? plane / 32 : 0, P, sx);
        a.P = P;
        a.sx = sums ? sx : nullptr;
        if (!pf::raw_team_ok(type, a, plan)) return false;
        if (!split.holds(P, sx, x, M, a.Mpad, K, plan.one_plane, sums)) {
            split.clear();
            // launch_xmx_split_x<1> writes FP16. The team needs plane 0 of the BF16 split.
            if (plan.one_plane) pf::launch_hi_plane_split(q, x, P, sums ? sx : nullptr, M, a.Mpad, K, ::b70::prof_emit);
            else                launch_xmx_split_x<2>(q, x, P, sums ? sx : nullptr, M, a.Mpad, K);
            split.P = P, split.sx = sums ? sx : nullptr, split.x = x, split.M = M, split.Mpad = a.Mpad, split.K = K;
            split.one_plane = plan.one_plane, split.has_sx = sums;
        }
        return pf::try_launch_raw_team(q, type, a, plan, ::b70::prof_emit);
    }

    // #336: rotate once for one contiguous group of readers. Never keep a packed
    // pointer across a layer, another input, a queue change or an MTP replay.
    bool launch_ptq1_attention_336(sycl::queue& q, RankState& rk, const LayerShard& lw,
                                    int M, float* qkv_rows) {
        if (!prism_active || tp < 1 || !q.is_in_order() ||
            M <= 0 || M > MAX_PREFILL_CHUNK) return false;
        const int K = cfg.n_embd;
        const int q_dim_loc = h_local * cfg.head_dim;
        const int kv_dim_loc = kv_local * cfg.head_dim;
        const bool rec = lw.is_recurrent;
        const auto& a = rec ? lw.wqkv : lw.wq;
        const auto& b = rec ? lw.wgate_attn : lw.wk;
        const bool rotate = rk.prism_forward.count(a.ptr) != 0;
        const float* X = rotate ? rk.d_rot : rk.d_norm;
        const bool allow = allow_ptq1_xmx();
        const bool xmx = ptq1::xmx_eligible(allow, a.N, K, M);
        // Only the shared XMX pack accepts rank-local shards. Prism heads
        // on those shards must meet the loader's SG16 alignment contract.
        if (tp > 1 && (!xmx || cfg.head_dim <= 0 || cfg.head_dim % 16)) return false;
        if (xmx ? !ptq1::attention_336_xmx_enabled()
                : !(ptq1::attention_336_enabled() || ptq1::planar_attn_enabled())) return false;
        auto surface = [](const auto& w) -> const ptq1::PlanarSurf* {
            if constexpr (requires { w.ptq_planar; })
                if (ptq1::planar_ok(&w.ptq_planar, w.N, w.K)) return &w.ptq_planar;
            return nullptr;
        };
        const bool planar = !xmx && ptq1::planar_attn_enabled() && surface(a) && surface(b) &&
                            (rec || surface(lw.wv));
        if (!xmx && !planar && !ptq1::attention_336_enabled()) return false;
        auto ok = [&](const DenseWeight& w, float* out, int n) {
            return w.type == GGML_PTQ1_0 && !w.dense_dpas_repacked && w.K == K && w.N == n &&
                   (rk.prism_forward.count(w.ptr) != 0) == rotate &&
                   ptq1::shape_ok(w.ptr, X, out, n, K, M) &&
                   ptq1::xmx_eligible(allow, n, K, M) == xmx;
        };
        if (rec) {
            if (!ok(a, qkv_rows, conv_dim_loc) || !ok(b, rk.d_z, v_dim_loc)) return false;
        } else if (!rk.d_q || !rk.d_qgate || cfg.head_dim <= 0 ||
                   !ok(a, rk.d_qfull, 2 * q_dim_loc) ||
                   !ok(b, rk.d_k, kv_dim_loc) || !ok(lw.wv, rk.d_v, kv_dim_loc)) {
            return false;
        }
        // Borrow the rank's idle FFN scratch until
        // the last XMX reader on this in-order queue, bypassing the shared pool.
        const int pad = ptq1::xmx_pad_rows(M);
        if (xmx && (!rk.d_gate || (reinterpret_cast<uintptr_t>(rk.d_gate) & 63u) ||
                    gate_ff <= 0 || size_t(pad) * K > 2u * size_t(MAX_PREFILL_CHUNK) * gate_ff))
            return false;
        if (rotate) X = rotated_input(q, rk, rk.d_norm, M, K, false);
        float* yb = rec ? rk.d_z : rk.d_k;
        if (xmx) {
            auto* buf = reinterpret_cast<sycl::ext::oneapi::bfloat16*>(rk.d_gate);
            launch_xmx_split_x<1>(q, X, buf, nullptr, M, pad, K);
            const auto* p = reinterpret_cast<const sycl::half*>(buf);
            auto project = [&](const DenseWeight& w, float* y) {
                ptq1::launch_xmx(q, w.ptr, p, y, w.N, K, M, nullptr, false, surface(w));
            };
            project(a, rec ? qkv_rows : rk.d_qfull);
            project(b, yb);
            if (!rec) {
                project(lw.wv, rk.d_v);
                launch_split_q_gate(q, rk.d_qfull, rk.d_q, rk.d_qgate, M, h_local, cfg.head_dim);
            }
        } else if (planar) {
            const auto c = rec ? ptq1::PlanarProj336{} : ptq1::PlanarProj336{surface(lw.wv), rk.d_v, kv_dim_loc};
            ptq1::launch_planar_packed_336<false>(q, X, M, K, {surface(a), rec ? qkv_rows : rk.d_q, a.N},
                                                   {surface(b), yb, b.N}, c, rec ? nullptr : rk.d_qgate, cfg.head_dim);
        } else {
            const auto c = rec ? ptq1::Projection336{} : ptq1::Projection336{lw.wv.ptr, rk.d_v, kv_dim_loc};
            ptq1::launch_packed_336<false>(q, X, M, K, {a.ptr, rec ? qkv_rows : rk.d_q, a.N},
                                            {b.ptr, yb, b.N}, c, rec ? nullptr : rk.d_qgate, cfg.head_dim);
        }
        return true;
    }

    // Paired PTQ1 projections share one input (both rotated or both raw). The XMX path
    // uses the rank's prefill-sized gate and up buffers. The lossless tile writes d_act directly.
    bool launch_ptq1_gate_up_swiglu(sycl::queue& q, RankState& rk, const LayerShard& lw, int M) {
        const DenseWeight& wg = lw.wgate;
        const DenseWeight& wu = lw.wup;
        if (wg.type != GGML_PTQ1_0 || wu.type != GGML_PTQ1_0 || !ptq1::fuse_gu_enabled()) return false;
        if (wg.N != ff_local || wu.N != ff_local || wg.K != cfg.n_embd || wu.K != cfg.n_embd) return false;
        const bool rotate = prism_active && rk.prism_forward.count(wg.ptr);
        if (rotate != (prism_active && rk.prism_forward.count(wu.ptr) != 0)) return false;
        const float* input = rotate ? rotated_input(q, rk, rk.d_norm, M, cfg.n_embd, false) : rk.d_norm;
        const bool allow_xmx = allow_ptq1_xmx();
        const sycl::half* packed = nullptr;
        if (allow_xmx && ptq1::shape_ok(wg.ptr, input, rk.d_gate, ff_local, cfg.n_embd, M) &&
            ptq1::shape_ok(wu.ptr, input, rk.d_up, ff_local, cfg.n_embd, M))
            packed = ptq1_xmx_input(q, input, M, cfg.n_embd, ff_local, allow_xmx);
        return ptq1::launch_ptq1_gate_up_swiglu(q, wg.ptr, wu.ptr, input, rk.d_act, ff_local, cfg.n_embd, M,
                                                allow_xmx, packed, rk.d_gate, rk.d_up,
                                                wg.ptq_planar.valid() ? &wg.ptq_planar : nullptr,
                                                wu.ptq_planar.valid() ? &wu.ptq_planar : nullptr);
    }

    std::vector<DeviceContext> devs;
    ::b70::lora::LoraRuntime lora_;   // on devs[0]; destroyed before it
#if defined(B70_HAS_L0_BCS_INTEROP)
    q35_kv::Growth<VmmKvPool> kv_growth_; // destroyed before devs
#endif
    const bool kv_stats_ = env_flag("B70_QWEN35_KV_STATS", false);
    int kv_pairs_ = 0;

    bool paged_kv() const noexcept {
#if defined(B70_HAS_L0_BCS_INTEROP)
        return kv_growth_.active();
#else
        return false;
#endif
    }

    bool recurrent_layer(int l) const {
        if (size_t(l) < cfg.layer_is_recurrent.size()) return cfg.layer_is_recurrent[l];
        if (cfg.full_attn_interval <= 0) throw std::invalid_argument("Qwen35: invalid full attention interval");
        return (l + 1) % cfg.full_attn_interval != 0;
    }

    void init_kv_growth() {
        for (int l = 0; l < n_trunk; ++l) if (!recurrent_layer(l)) ++kv_pairs_;
        // GGUF uses qwen35 for multiple releases. Restrict this arm to the
        // dense 27B geometry. TP4, Q8 and unrelated graphs stay eager.
        if (q8_kv || has_moe || tp > 2 || n_trunk != 64 || kv_pairs_ != 16 ||
            cfg.n_embd != 5120 || cfg.n_heads != 24 || cfg.n_kv_heads != 4 || cfg.head_dim != 256) return;
        const char* env = std::getenv("B70_VMM_KV");
        std::string mode = env && *env ? env : "auto";
        for (char& c : mode) c = char(std::tolower(static_cast<unsigned char>(c)));
        if (mode == "0" || mode == "false" || mode == "off") return;
        const bool force = mode == "1" || mode == "true" || mode == "on";
        if (!force && mode != "auto") {
            std::fprintf(stderr, "[Qwen35] unknown B70_VMM_KV=%s; using eager KV\n", env);
            return;
        }
#if defined(B70_HAS_L0_BCS_INTEROP)
        const size_t row = size_t(kv_local) * cfg.head_dim * sizeof(sycl::half);
        if (!force && size_t(max_ctx) * row * 2 * kv_pairs_ < (64ULL << 20)) return;
        try {
            for (int r = 0; r < tp; ++r) {
                if (!devs[r].dev.has(sycl::aspect::ext_intel_free_memory))
                    throw std::runtime_error("VMM requires ZES_ENABLE_SYSMAN=1");
                kv_growth_.add(r, 2 * kv_pairs_, row, max_ctx, devs[r]);
            }
        } catch (const std::exception& e) {
            kv_growth_.discard_empty_banks();
            if (force) throw;
            std::fprintf(stderr, "[Qwen35] VMM reservation unavailable (%s); using eager KV\n", e.what());
            return;
        }
        std::fprintf(stderr, "[Qwen35] FP16 VMM KV enabled, TP=%d, %d full attention layers\n", tp, kv_pairs_);
#else
        if (force) throw std::runtime_error("Qwen35: Level Zero VMM unavailable");
#endif
    }

    // VMM KV pages of one rank. DeviceContext::total_vram_bytes does not count them.
    size_t kv_physical_bytes([[maybe_unused]] int r) const {
#if defined(B70_HAS_L0_BCS_INTEROP)
        return kv_growth_.physical(r);
#else
        return 0;
#endif
    }

    void log_kv(const char* event) const {
        if (!kv_stats_ || q8_kv) return;
        for (int i = 0; i < tp + int(bool(mtp_)); ++i) {
            const bool draft = i == tp;
            const size_t row = size_t(draft ? cfg.n_kv_heads : kv_local) * cfg.head_dim *
                               sizeof(sycl::half) * 2 * (draft ? 1 : kv_pairs_);
            q35_kv::Usage u{row * max_ctx, row * max_ctx, row * cur_pos, 0};
#if defined(B70_HAS_L0_BCS_INTEROP)
            if (paged_kv()) u = kv_growth_.usage(i, cur_pos);
#endif
            std::fprintf(stderr, "[Qwen35 KV] %s %s rank=%d %s pos=%d reserved=%zu mapped=%zu live=%zu "
                         "retained=%zu physical=%zu\n", event, paged_kv() ? "vmm" : "eager",
                         draft ? 0 : i, draft ? "mtp" : "trunk", cur_pos, u.reserved, u.mapped,
                         u.live, u.retained, u.physical());
        }
    }

    void ensure_kv(int end) {
#if defined(B70_HAS_L0_BCS_INTEROP)
        if (!paged_kv() || end <= kv_growth_.covered()) return;
        const auto t0 = std::chrono::steady_clock::now();
        kv_growth_.ensure(end, [&](int r) {
            const auto& d = devs[r];
            const size_t limit = d.vram_limit();
            return limit - std::min(limit, d.total_vram_bytes);
        });
        if (kv_stats_) {
            const auto dt = std::chrono::steady_clock::now() - t0;
            std::fprintf(stderr, "[Qwen35 KV] end=%d growth_us=%.3f\n", end,
                         std::chrono::duration<double, std::micro>(dt).count());
            log_kv("grow");
        }
#else
        (void)end;
#endif
    }

    q35_kv::DraftPlan draft_plan(int max_new) const {
        return q35_kv::plan(cur_pos, max_ctx, max_new, std::min(mtp_k_, Qwen35Mtp::MAX_DRAFT),
                            mtp_ && dc_ready_ && mtp_h_valid_, mtp_adaptive_, mtp_ewma_acc_, mtp_probe_cd_);
    }

    void prepare_kv_append(size_t rows, int max_new = 0) override {
        if (!paged_kv() || (json_engine_ && json_engine_->stopped())) return;
        const int end = q35_kv::end_position(cur_pos, rows, max_ctx);
        const int k = max_new > 0 ? draft_plan(max_new).k : 0;
        ensure_kv(q35_kv::end_position(end, size_t(k), max_ctx));
    }

    std::vector<RankState> ranks;
    TPAllReduce allreduce;
    bool tp_p2p_req = false;   // Wave-13A: tp > 1 && B70_TP_P2P (default 1): two-phase d_partial allocated
    bool tp_p2p_on = false;    // ... and every card pair mapped (TPAllReduce::init_p2p succeeded)

    // Four taps per channel. Every rank keeps all Q/K channels and its contiguous V slice.
    float* upload_conv1d(const TensorInfo& ti, int r) {
        if (ti.type != GGML_F32 && ti.type != GGML_F16 && ti.type != GGML_BF16)
            throw std::invalid_argument("Qwen35: expected F32/F16/BF16 for " + ti.name);
        const size_t channels = 2u * size_t(qk_dim) + size_t(tp) * v_dim_loc;
        const size_t elem_bytes = ti.type == GGML_F32 ? sizeof(float) : sizeof(uint16_t);
        if (!((q35_match_dims(ti, 2) && ti.ne[0] == 4 && ti.ne[1] == channels) ||
              (q35_match_dims(ti, 1) && ti.ne[0] == 4 * channels)) ||
            ti.nbytes != 4 * channels * elem_bytes || !ti.host_ptr)
            throw std::invalid_argument("Qwen35: invalid conv1d shape or size for " + ti.name);
        auto& dev = devs[r];
        if (tp == 1) return dev.upload_f32(ti);

        const int qk_elems = 4 * (2 * qk_dim), v_elems = 4 * v_dim_loc;
        const size_t v_offset = size_t(qk_elems + r * v_elems) * elem_bytes;
        std::vector<float> buf(qk_elems + v_elems);
        dequant_row(ti.type, ti.host_ptr, buf.data(), qk_elems);
        dequant_row(ti.type, ti.host_ptr + v_offset, buf.data() + qk_elems, v_elems);
        float* dst = dev.alloc_dev<float>(buf.size());
        dev.q.memcpy(dst, buf.data(), buf.size() * sizeof(float));
        dev.q.wait_and_throw();
        return dst;
    }

    // ---- LoRA adapters (--lora, lora.hpp). A bad file or an adapter that does not fit the model is std::invalid_argument,
    // thrown before the trunk weights load.
    static ::b70::lora::LoraAdapterSet requested_lora(const std::string& arch) {
        std::vector<::b70::lora::LoraSpec> specs;
        ::b70::lora::LoraAdapterSet set;
        std::string err = ::b70::lora::specs_from_env(specs);
        if (err.empty()) err = set.load(specs, arch);
        if (!err.empty()) throw std::invalid_argument(err);
        return set;
    }

    // Gives each layer the slots of its projections and uploads the adapters. Needs the sized layers, not their weights.
    // Every adapter tensor has to find its projection: one that does not is an error, never skipped. All of that, and the
    // VRAM limit, is checked against the plan, so a bad adapter never reaches device memory.
    void set_lora(const ::b70::lora::LoraAdapterSet& set, const GGUFFile& gguf) {
        if (set.tensors.empty()) return;
        if (tp != 1) throw std::invalid_argument("Qwen35: --lora needs one card (got TP=" + std::to_string(tp) + ")");
        if (lora_.active() || cur_pos != 0) throw std::logic_error("Qwen35: LoRA adapters are set once, on a fresh graph");
        constexpr int max_m = 512;
        const ::b70::lora::LoraPlan plan = ::b70::lora::plan_adapters(set, max_m);
        std::vector<LayerShard::LoraSlots> ids(static_cast<size_t>(n_trunk));
        std::vector<char> claimed(plan.slots.size(), 0);

        const int E = cfg.n_embd, q_dim = h_local * cfg.head_dim, kv_dim = kv_local * cfg.head_dim;
        for (int l = 0; l < n_trunk; ++l) {
            const std::string pre = "blk." + std::to_string(l) + ".";
            auto claim = [&](const char* name, int in, int out, int& id) {
                const std::string full = pre + name;
                const int slot = plan.find(full);
                if (slot < 0) return;
                const auto& s = plan.slots[static_cast<size_t>(slot)];
                const TensorInfo* base = gguf.find(full);
                if (!base) throw std::invalid_argument("LoRA tensor " + full + " has no base tensor in the model");
                const auto fits = [&](uint64_t k, uint64_t n) { return uint64_t(s.in_dim) == k && uint64_t(s.out_dim) == n; };
                if (!q35_match_dims(*base, 2) || !fits(base->ne[0], base->ne[1]) || !fits(uint64_t(in), uint64_t(out)))
                    throw std::invalid_argument("LoRA tensor " + full + " is " + std::to_string(s.in_dim) + " -> " +
                                                std::to_string(s.out_dim) + ", the model's is " +
                                                std::to_string(base->ne[0]) + " -> " + std::to_string(base->ne[1]));
                claimed[static_cast<size_t>(slot)] = 1;
                id = s.entries > 0 ? slot : -1;
            };
            LayerShard::LoraSlots& at = ids[static_cast<size_t>(l)];
            if (recurrent_layer(l)) {
                if (fused_beta_alpha(gguf, pre))
                    for (const char* name : {"ssm_alpha.weight", "ssm_beta.weight", "ssm_beta_alpha.weight"})
                        if (plan.find(pre + name) >= 0)
                            throw std::invalid_argument("LoRA tensor " + pre + name + " is not supported: the model stores " +
                                                        pre + "ssm_beta_alpha.weight fused");
                claim("attn_qkv.weight", E, conv_dim_loc, at.qkv);
                claim("attn_gate.weight", E, v_dim_loc, at.z);
                claim("ssm_alpha.weight", E, hv_local, at.alpha);
                claim("ssm_beta.weight", E, hv_local, at.beta);
                claim("ssm_out.weight", v_dim_loc, E, at.out);
            } else {
                claim("attn_q.weight", E, 2 * q_dim, at.q);
                claim("attn_k.weight", E, kv_dim, at.k);
                claim("attn_v.weight", E, kv_dim, at.v);
                claim("attn_output.weight", q_dim, E, at.out);
            }
            if (!(has_moe && gguf.find(pre + "ffn_gate_inp.weight"))) {   // routed and shared experts take no adapter
                claim("ffn_gate.weight", E, ff_local, at.gate);
                claim("ffn_up.weight", E, ff_local, at.up);
                claim("ffn_down.weight", ff_local, E, at.down);
            }
        }
        std::string left;
        size_t n_left = 0;
        for (size_t i = 0; i < claimed.size(); ++i)
            if (!claimed[i] && ++n_left <= 4) left += (n_left > 1 ? ", " : "") + plan.slots[i].name;
        if (n_left > 0)
            throw std::invalid_argument("LoRA: " + std::to_string(n_left) + " adapter tensor(s) have no supported " +
                                        cfg.arch + " projection: " + left + (n_left > 4 ? ", ..." : ""));

        auto& dev = devs[0];
        if (!vram_alloc_fits(dev.vram_limit(), dev.total_vram_bytes, plan.device_bytes))
            throw std::runtime_error("Qwen35: the LoRA adapters (" + std::to_string(plan.device_bytes >> 20) +
                                     " MiB) exceed the VRAM limit of card " + std::to_string(dev.card_idx));
        if (std::string err = lora_.init(dev.q, set, max_m); !err.empty()) throw std::runtime_error("Qwen35: " + err);
        lora_.set_prof_hook(::b70::prof_emit);
        dev.total_vram_bytes += lora_.device_bytes();
        for (size_t i = 0; i < claimed.size(); ++i) lora_.mark_claimed(static_cast<int>(i));
        for (size_t l = 0; l < ids.size(); ++l) ranks[0].layers[l].lora_ids = ids[l];
        std::fprintf(stderr, "[Qwen35] LoRA: %zu adapter(s), %zu projections, %.1f MiB on card %d\n", set.archs.size(),
                     lora_.slot_count(), static_cast<double>(lora_.device_bytes()) / (1024.0 * 1024.0), dev.card_idx);
    }

    // Adds a projection's LoRA delta behind its base launch. x is the unrotated, unmodified input of that projection.
    void add_lora(sycl::queue& q, int id, const float* x, float* y, int M, int y_stride = 0, int y_col = 0) const {
        if (id >= 0) lora_.apply(q, id, x, y, M, 0, y_stride, y_col);
    }

    static int shared_expert_ways(int tp, int sff_full, int down_block, bool shard_shexp_on) {
        if (shard_shexp_on) {
            for (int sw = tp; sw >= 2; --sw) {
                if (tp % sw == 0 && sff_full % sw == 0 && (sff_full / sw) % down_block == 0)
                    return sw;
            }
        }
        return 1;
    }

    static int shared_expert_index(int r, int tp, int shexp_ways) {
        const bool spread_ep = tp == 4 && shexp_ways == 2;
        if (spread_ep) return r % 2 == 0 ? r / 2 : -1;
        return r < shexp_ways ? r : -1;
    }

    Qwen35Graph(const GGUFFile& gguf, const std::vector<int>& cards, int ctx_limit, bool use_q8_kv)
        : cfg(gguf.cfg), q8_kv(use_q8_kv), has_moe(cfg.expert_count > 0), tp(static_cast<int>(cards.size())) {
        const bool has_prism = gguf.meta_i.count("prism.hadamard.version") != 0;
        if (has_prism && tp != 1) throw std::runtime_error("prism.hadamard is only supported with TP=1");
        ::b70::lora::LoraAdapterSet lora_set = requested_lora(cfg.arch);
        n_trunk = cfg.n_trunk_layers();
        if (n_trunk <= 0 || n_trunk > cfg.n_layers) throw std::runtime_error("invalid Qwen35 trunk layer count");
        if (cfg.ssm_conv_kernel != 4) {
            throw std::runtime_error("Qwen35Graph requires ssm_conv_kernel == 4 (got " + std::to_string(cfg.ssm_conv_kernel) + ")");
        }
        if (tp != 1 && tp != 2 && tp != 4) {
            throw std::runtime_error("Qwen35Graph supports TP of 1, 2, or 4 (got " + std::to_string(tp) + ")");
        }
        if (ctx_limit > cfg.max_ctx_train)
            std::fprintf(stderr, "[Qwen35] WARN: --ctx %d clamped to model context_length=%d\n", ctx_limit, cfg.max_ctx_train);
        max_ctx = std::min(ctx_limit > 0 ? ctx_limit : 8192, cfg.max_ctx_train);
        if (q8_kv && (cfg.head_dim % 32 != 0)) {
            throw std::runtime_error("Q8 KV cache requires head_dim divisible by 32");
        }

        H_k = cfg.ssm_group_count;
        H_v = cfg.ssm_time_step_rank;
        S   = cfg.ssm_state_size;
        if (H_k <= 0 || H_v <= 0 || S <= 0 || 2 * int64_t(H_k) + H_v > std::numeric_limits<int>::max() / 4 / S)
            throw std::runtime_error("Qwen35: invalid GDN conv1d dimensions");
        qwen35_load::require_launch_dims(cfg, max_ctx, std::max(MAX_PREFILL_CHUNK, PREFILL_CHUNK_LIMIT));
        if (has_prism && (cfg.n_ff <= 0 || H_v % H_k))
            throw std::runtime_error("invalid Prism attention/GDN dimensions");
        if (cfg.n_kv_heads <= 0 || cfg.n_heads <= 0 || cfg.n_heads % cfg.n_kv_heads != 0 ||
            cfg.n_heads % tp != 0 || (cfg.n_kv_heads % tp != 0 && tp % cfg.n_kv_heads != 0) || H_v % tp != 0) {
            throw std::runtime_error("Qwen35 attention/GDN dimensions incompatible with TP=" + std::to_string(tp));
        }
        if (!has_moe && cfg.n_ff % tp != 0) {
            throw std::runtime_error("Qwen35 FFN dimension not divisible by TP=" + std::to_string(tp));
        }
        if (has_moe && cfg.expert_count % tp != 0) {
            throw std::runtime_error("Qwen35MoE expert_count not divisible by TP=" + std::to_string(tp));
        }

        h_local      = cfg.n_heads / tp;
        kv_local     = std::max(1, cfg.n_kv_heads / tp);
        ff_local     = has_moe ? cfg.expert_ff_len : (cfg.n_ff / tp);
        exp_local    = has_moe ? (cfg.expert_count / tp) : 0;
        hv_local     = H_v / tp;
        qk_dim       = H_k * S;
        v_dim_loc    = hv_local * S;
        conv_dim_loc = 2 * qk_dim + v_dim_loc;
        load_prism_metadata(gguf);
        record_model_weights(gguf);
        think_tail_tokens_ = qwen35_hc::scan_gguf_think_tail_tokens(gguf.file.data, gguf.file.size, cfg.vocab_size);
        planar_on  = !has_prism && env_flag("B70_QWEN35_PLANAR", true);
        fuse_gu_on = !has_prism && env_flag("B70_QWEN35_FUSE_GU", true);
        const bool shard_shexp_on = env_flag("B70_QWEN35_SHEXP_SHARD", true);
        const bool fuse_shexp_gu_on = !has_prism && env_flag("B70_QWEN35_FUSE_SHEXP_GU", true);

        auto gpus = enumerate_intel_gpus();
        devs.reserve(tp);
        for (int c : cards) {
            if (c < 0 || c >= static_cast<int>(gpus.size())) {
                throw std::runtime_error("Invalid GPU card index " + std::to_string(c));
            }
            devs.emplace_back(gpus[c], c);
        }
        apply_vram_caps_from_env(devs);   // B70_VRAM_CAP_MIB, by rank order. Before any sizing or allocation.
        ranks.resize(tp);
        if (tp > 1) allreduce.init(tp, static_cast<size_t>(MAX_PREFILL_CHUNK) * cfg.n_embd);

        std::vector<uint8_t> stage(16u * 1024u * 1024u);
        const MappedFile* mf = &gguf.file;

        // Wave-13B: lossless in-place planar repack of a trunk projection (same weights, new layout). Plain decode and
        // MTP verify read the same repacked weight, so VerifyScope keeps plain == MTP. N <= 512 shapes stay raw
        // for the small-N K-parallel GEMV. Load tok_embd and lm_head row-major. A later mode switch can
        // pack an untied head, but must preserve the loader's planar choices for lossless.
        Qwen35RepackScratch<std::vector<DeviceContext>> rp(devs, static_cast<size_t>(tp));
        size_t n_planar = 0, n_planar_raw = 0;
        size_t ptq_packed = 0, ptq_skipped = 0, ptq_bytes = 0;
        size_t ptq_pair_skipped = 0, ptq_split_gu = 0;
        const bool pair_gu_budget = env_flag("B70_PTQ1_PAIR_GU_BUDGET", true);
        // Keep the raw storage and its Prism rotation key for every fallback.
        const size_t ptq_headroom = static_cast<size_t>(std::max(0, env_int("B70_PTQ1_PLANAR_RESERVE_MB", 1536))) << 20;
        auto ptq_remaining = [&](int r) {
            return ptq1_budget_remaining(devs[r].vram_limit(), ptq_headroom, devs[r].total_vram_bytes);
        };
        auto maybe_pack_ptq1_planar = [&](int r, DenseWeight& w) {
            if (!ptq1_planar_eligible(w)) return;
            const size_t needed = ptq1_planar_needed_bytes(w.N, w.K);
            if (!needed || needed > ptq_remaining(r)) {
                ++ptq_skipped;
                return;
            }
            auto& dev = devs[r];
            const size_t trits = ptq1::planar_trit_bytes(w.N, w.K);
            const size_t scales = ptq1::planar_scale_bytes(w.N, w.K);
            w.ptq_planar = {dev.alloc_dev<uint32_t>(trits / sizeof(uint32_t)),
                            dev.alloc_dev<uint32_t>(scales / sizeof(uint32_t)), w.N, w.K};
            ptq1::launch_repack_planar(dev.q, w.ptr, w.ptq_planar, w.N, w.K);
            ++ptq_packed;
            ptq_bytes += trits + scales;
        };
        const bool planar_q4k = env_flag("B70_QWEN35_PLANAR_Q4K", false);  // Wave-13B Card-5 ABBA: raw Q4_K (468/307 GB/s) beats Q4_K_P (317/104 GB/s) on large dense shapes
        const bool planar_q5k = env_flag("B70_QWEN35_PLANAR_Q5K", false);
        auto to_planar = [&](int r, DevWeight& w) {
            if (!planar_on || !w.ptr || w.n_experts != 1 || w.N <= 512) return;
            const uint32_t t0 = w.type;
            const size_t ur = static_cast<size_t>(r);
            if (t0 == GGML_Q8_0) repack_q8_0_dev_weight(devs[r], w, rp.tmp[ur], rp.cap[ur]);
            else if (t0 == GGML_Q6_K || (t0 == GGML_Q4_K && planar_q4k) || (t0 == GGML_Q5_K && planar_q5k))
                repack_kquant_dev_weight(devs[r], w, rp.tmp[ur], rp.cap[ur], true, planar_q5k, planar_q4k);
            else return;
            ++(w.type != t0 ? n_planar : n_planar_raw);
        };

        // Quality is chosen after load. Defer a planar Q6_K projection only if
        // the old loader already had room for it and the idle FFN buffers can
        // reproduce its exact lossless layout at the first mode selection.
        // One that no mode packs goes straight to its lossless layout.
        auto prepare_planar_down = [&](int r, DenseWeight& w, bool allow_dpas) {
            const size_t scratch = 2u * size_t(MAX_PREFILL_CHUNK) * std::max(ff_local, shexp_ff_loc_max) * sizeof(float);
            if (allow_dpas && trunk_dense_dpas_enabled && dense_dpas_shape_ok(w.type, w.N, w.K) &&
                planar_on && devs[r].q.is_in_order() &&
                w.type == GGML_Q6_K && w.N > 512 && is_dense_dpas_eligible(w) &&
                w.nbytes <= rp.cap[r] && w.nbytes <= scratch) {
                wo_layout_pending = true;
                ++n_planar_raw;
                return true;
            }
            to_planar(r, w);
            return w.type == GGML_Q6_K_P;
        };

        auto upload_projection = [&](int r, const TensorInfo& ti, const MappedFile* mapped) {
            DevWeight w = devs[r].upload_weight(ti, stage, mapped);
            if (prism_active && prism_weight_names.count(ti.name)) ranks[r].prism_forward.insert(w.ptr);
            return w;
        };

        auto upload_stacked_gu = [&](int r, const TensorInfo& gate, const TensorInfo& up,
                                     int row0, int rows, bool last_owner) {
            DevWeight w;
            w.type = gate.type;
            w.K = static_cast<int>(gate.ne[0]);
            w.N = 2 * rows;
            w.n_experts = 1;
            w.row_bytes = ggml_row_bytes(w.type, w.K);
            const size_t half = size_t(rows) * w.row_bytes;
            const size_t offset = size_t(row0) * w.row_bytes;
            w.expert_bytes = w.nbytes = 2 * half;
            w.ptr = devs[r].alloc_dev<uint8_t>(w.nbytes);
            devs[r].upload_bytes_staged(w.ptr, gate.host_ptr + offset, half, stage, last_owner ? gate.file_ptr : nullptr);
            devs[r].upload_bytes_staged(w.ptr + half, up.host_ptr + offset, half, stage, last_owner ? up.file_ptr : nullptr);
            return w;
        };

        // One owning allocation for the rows of several same-type tensors; each view gets its own rows of it.
        size_t n_gdn_stacked = 0;
        auto upload_gdn_stack = [&](int r, std::initializer_list<std::pair<const TensorInfo*, DenseWeight*>> parts) {
            DevWeight all;
            all.type = parts.begin()->first->type;
            all.K = cfg.n_embd;
            all.n_experts = 1;
            all.row_bytes = ggml_row_bytes(all.type, all.K);
            for (const auto& part : parts) all.N += static_cast<int>(part.first->ne[1]);
            all.expert_bytes = all.nbytes = static_cast<size_t>(all.N) * all.row_bytes;
            all.ptr = devs[r].alloc_dev<uint8_t>(all.nbytes);
            size_t offset = 0;
            for (const auto& [ti, view] : parts) {
                DevWeight w = all;
                w.N = static_cast<int>(ti->ne[1]);
                w.expert_bytes = w.nbytes = static_cast<size_t>(w.N) * w.row_bytes;
                w.ptr = all.ptr + offset;
                offset += w.nbytes;
                devs[r].upload_bytes_staged(w.ptr, ti->host_ptr, w.nbytes, stage, ti->file_ptr);
                *view = w;
            }
            ++n_gdn_stacked;
            return all;
        };
        // Views need 16-byte aligned row starts; a trunk weight that may be repacked in place must not be a view.
        const bool gdn_stack_on = tp == 1 && !has_prism && !planar_q4k && stack_gdn_proj_enabled;
        auto stackable = [&](const TensorInfo& ti, int rows) {
            const bool repacked = trunk_dense_dpas_enabled && rows > 128 && dense_dpas_shape_ok(ti.type, rows, cfg.n_embd);
            return gdn_stack_on && !repacked && ti.type == GGML_Q4_K && q35_match_dims(ti, 2) && cfg.n_embd % 256 == 0 &&
                   ti.ne[0] == static_cast<uint64_t>(cfg.n_embd) && ti.ne[1] == static_cast<uint64_t>(rows) &&
                   (ggml_row_bytes(ti.type, cfg.n_embd) * static_cast<size_t>(rows)) % 16 == 0;
        };

        const TensorInfo& emb_ti = gguf.require("token_embd.weight");
        if (!ptq10::is_prism_quant(emb_ti.type)) require_embed_lookup_supported(emb_ti.name, emb_ti.type);
        const TensorInfo& out_norm_ti = gguf.require("output_norm.weight");
        using qwen35_load::require_dims;
        require_dims(emb_ti, cfg.n_embd, cfg.vocab_size);
        require_dims(out_norm_ti, cfg.n_embd);
        const TensorInfo* out_w_ti = gguf.find("output.weight");
        // The head kernels read vocab_size rows of n_embd columns and never look at the tensor's own shape.
        if (out_w_ti != nullptr &&
            !(q35_match_dims(*out_w_ti, 2) && cfg.n_embd > 0 && cfg.vocab_size > 0 &&
              out_w_ti->ne[0] == static_cast<uint64_t>(cfg.n_embd) &&
              out_w_ti->ne[1] == static_cast<uint64_t>(cfg.vocab_size)))
            throw std::runtime_error("Qwen35: output.weight has n_dims=" + std::to_string(out_w_ti->n_dims) + " ne=[" +
                                     std::to_string(out_w_ti->ne[0]) + ", " + std::to_string(out_w_ti->ne[1]) +
                                     "], expected n_dims=2 ne=[n_embd=" + std::to_string(cfg.n_embd) +
                                     ", vocab_size=" + std::to_string(cfg.vocab_size) + "]");

        for (int r = 0; r < tp; ++r) {
            const MappedFile* mf_r = (r == tp - 1) ? mf : nullptr;
            ranks[r].tok_embd = devs[r].upload_weight(emb_ti, stage, mf_r);
            ranks[r].layers.resize(n_trunk);
            if (prism_active) {
                for (const auto& [width, host_signs] : prism_sign_host) {
                    float* device_signs = devs[r].alloc_dev<float>(host_signs.size());
                    devs[r].q.memcpy(device_signs, host_signs.data(), host_signs.size() * sizeof(float));
                    devs[r].q.wait_and_throw();
                    ranks[r].prism_signs.emplace(width, device_signs);
                }
            }
        }
        set_lora(lora_set, gguf);
        lora_set = {};   // the host copy
        ::b70::lora::clear_specs_env();   // tells b70_engine that this pack took --lora
        ranks[0].output_norm = devs[0].upload_f32(out_norm_ti);
        // Wave-13B: TP > 1 shards output.weight rows evenly (rank r: rows [r * v_local, (r + 1) * v_local)), halving
        // rank 0's lm_head VRAM and the lm_head / verify GEMV time. Rows are computed by the same GEMV as the whole
        // head (row-local arithmetic), and the greedy merge keeps the lowest global id among equal maxima.
        lm_shard = tp > 1 && out_w_ti && !has_prism && !ptq10::is_prism_quant(out_w_ti->type) &&
                   (cfg.vocab_size % tp) == 0 &&
                   env_flag("B70_QWEN35_LM_SHARD", true);
        v_local = lm_shard ? cfg.vocab_size / tp : cfg.vocab_size;
        if (lm_shard) {
            for (int r = 0; r < tp; ++r) {
                if (r > 0) ranks[r].output_norm = devs[r].upload_f32(out_norm_ti);
                ranks[r].lm_head = devs[r].upload_weight_row_slice(*out_w_ti, r * v_local, v_local, stage, mf);
            }
        } else if (out_w_ti) {
            ranks[0].lm_head = upload_projection(0, *out_w_ti, mf);
        } else {
            ranks[0].lm_head = ranks[0].tok_embd;
        }

        const int q_dim_loc = h_local * cfg.head_dim;
        const int kv_dim_loc = kv_local * cfg.head_dim;
        const int kv_blks_loc = kv_dim_loc / 32;
        const int q_dim_full = cfg.n_heads * cfg.head_dim, kv_dim_full = cfg.n_kv_heads * cfg.head_dim, v_dim_full = H_v * S;
        init_kv_growth();
#if defined(B70_HAS_L0_BCS_INTEROP)
        int kv_slot = 0;
#endif

        for (int l = 0; l < n_trunk; ++l) {
            std::string pre = "blk." + std::to_string(l) + ".";
            const bool is_rec = recurrent_layer(l);

            const TensorInfo& an_ti = gguf.require(pre + "attn_norm.weight");
            const TensorInfo& fn_ti = gguf.require(pre + "post_attention_norm.weight");
            require_dims(an_ti, cfg.n_embd);
            require_dims(fn_ti, cfg.n_embd);

            if (!is_rec) {
                const TensorInfo& wq_ti = gguf.require(pre + "attn_q.weight");
                const TensorInfo& wk_ti = gguf.require(pre + "attn_k.weight");
                const TensorInfo& wv_ti = gguf.require(pre + "attn_v.weight");
                const TensorInfo& wo_ti = gguf.require(pre + "attn_output.weight");
                const TensorInfo* qn_ti = gguf.find(pre + "attn_q_norm.weight");
                const TensorInfo* kn_ti = gguf.find(pre + "attn_k_norm.weight");
                require_dims(wq_ti, cfg.n_embd, 2 * int64_t(q_dim_full));
                require_dims(wk_ti, cfg.n_embd, kv_dim_full);
                require_dims(wv_ti, cfg.n_embd, kv_dim_full);
                require_dims(wo_ti, q_dim_full, cfg.n_embd);
                if (qn_ti) require_dims(*qn_ti, cfg.head_dim);
                if (kn_ti) require_dims(*kn_ti, cfg.head_dim);

                for (int r = 0; r < tp; ++r) {
                    auto& lw = ranks[r].layers[l];
                    const MappedFile* mf_r = (r == tp - 1) ? mf : nullptr;
                    lw.is_recurrent = false;
                    lw.attn_norm = devs[r].upload_f32(an_ti);
                    lw.ffn_norm  = devs[r].upload_f32(fn_ti);

                    if (tp == 1) {
                        lw.wq = upload_projection(r, wq_ti, mf_r);
                        lw.wk = upload_projection(r, wk_ti, mf_r);
                        lw.wv = upload_projection(r, wv_ti, mf_r);
                        lw.wo = upload_projection(r, wo_ti, mf_r);
                    } else {
                        // A TP rank owns contiguous query heads. If TP exceeds the KV head count,
                        // ranks with queries in the same GQA group load the same K/V projection rows.
                        const int first_kv_head = (r * h_local) / (cfg.n_heads / cfg.n_kv_heads);
                        const int kv_row = first_kv_head * cfg.head_dim;
                        lw.wq = devs[r].upload_weight_row_slice(wq_ti, r * 2 * q_dim_loc, 2 * q_dim_loc, stage, mf_r);
                        lw.wk = devs[r].upload_weight_row_slice(wk_ti, kv_row, kv_dim_loc, stage, mf_r);
                        lw.wv = devs[r].upload_weight_row_slice(wv_ti, kv_row, kv_dim_loc, stage, mf_r);
                        lw.wo = devs[r].upload_weight_col_slice(wo_ti, r * q_dim_loc, q_dim_loc, stage, mf_r);
                    }
                    to_planar(r, lw.wq); to_planar(r, lw.wk); to_planar(r, lw.wv);
                    lw.wo_lossless_planar = prepare_planar_down(r, lw.wo, q8p_dpas_enabled);
                    if (qn_ti) lw.q_norm = devs[r].upload_f32(*qn_ti);
                    if (kn_ti) lw.k_norm = devs[r].upload_f32(*kn_ti);

                    size_t kv_elems = static_cast<size_t>(max_ctx) * kv_dim_loc;
#if defined(B70_HAS_L0_BCS_INTEROP)
                    if (paged_kv()) {
                        auto& pool = kv_growth_.pool(r);
                        lw.k_f16 = static_cast<sycl::half*>(pool.slot_ptr(kv_slot));
                        lw.v_f16 = static_cast<sycl::half*>(pool.slot_ptr(kv_slot + 1));
                        continue;
                    }
#endif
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
                }
#if defined(B70_HAS_L0_BCS_INTEROP)
                if (paged_kv()) kv_slot += 2;
#endif
            } else {
                const TensorInfo& wqkv_ti  = gguf.require(pre + "attn_qkv.weight");
                const TensorInfo& wga_ti   = gguf.require(pre + "attn_gate.weight");
                const TensorInfo* wba_ti   = fused_beta_alpha(gguf, pre);
                const TensorInfo* wa_ti    = wba_ti ? nullptr : &gguf.require(pre + "ssm_alpha.weight");
                const TensorInfo* wb_ti    = wba_ti ? nullptr : &gguf.require(pre + "ssm_beta.weight");
                const TensorInfo& wout_ti  = gguf.require(pre + "ssm_out.weight");
                const TensorInfo& conv_ti  = gguf.require(pre + "ssm_conv1d.weight");
                const TensorInfo& sa_ti    = gguf.require(pre + "ssm_a");
                const TensorInfo& dt_ti    = gguf.require(pre + "ssm_dt.bias");
                const TensorInfo& sn_ti    = gguf.require(pre + "ssm_norm.weight");
                require_dims(wqkv_ti, cfg.n_embd, 2 * int64_t(qk_dim) + v_dim_full);
                require_dims(wga_ti, cfg.n_embd, v_dim_full);
                if (!wba_ti) {
                    require_dims(*wa_ti, cfg.n_embd, H_v);
                    require_dims(*wb_ti, cfg.n_embd, H_v);
                }
                require_dims(wout_ti, v_dim_full, cfg.n_embd);
                require_dims(sa_ti, H_v);
                require_dims(dt_ti, H_v);
                require_dims(sn_ti, S);

                size_t qkv_rb = ggml_row_bytes(wqkv_ti.type, wqkv_ti.ne[0]);
                for (int r = 0; r < tp; ++r) {
                    auto& lw = ranks[r].layers[l];
                    const MappedFile* mf_r = (r == tp - 1) ? mf : nullptr;
                    lw.is_recurrent = true;
                    lw.attn_norm = devs[r].upload_f32(an_ti);
                    lw.ffn_norm  = devs[r].upload_f32(fn_ti);
                    lw.ssm_conv1d = upload_conv1d(conv_ti, r);
                    if (wba_ti) {
                        const auto rows = qwen35_load::beta_alpha_rows(*wba_ti, cfg.n_embd, H_v, tp, r);
                        const MappedFile* wba_mf_r = (r == tp - 1) ? (wba_ti->file_ptr ? wba_ti->file_ptr : mf_r) : nullptr;
                        // The last slice alone may release the mapped pages of wba_ti's own shard.
                        lw.w_ssm_beta  = devs[r].upload_weight_row_slice(*wba_ti, rows.beta,  hv_local, stage, nullptr);
                        lw.w_ssm_alpha = devs[r].upload_weight_row_slice(*wba_ti, rows.alpha, hv_local, stage, wba_mf_r);
                    }

                    if (tp == 1) {
                        const bool tail = !wba_ti && stackable(wga_ti, v_dim_loc) && stackable(*wa_ti, hv_local) &&
                                          stackable(*wb_ti, hv_local);
                        if (tail && stackable(wqkv_ti, conv_dim_loc)) {
                            lw.w_gdn_stacked = upload_gdn_stack(r, {{&wqkv_ti, &lw.wqkv}, {&wga_ti, &lw.wgate_attn},
                                                                    {wa_ti, &lw.w_ssm_alpha}, {wb_ti, &lw.w_ssm_beta}});
                            lw.gdn_stack_mode = GdnStackMode::QkvZAlphaBeta;
                        } else if (tail) {
                            lw.wqkv = upload_projection(r, wqkv_ti, mf_r);
                            lw.w_gdn_stacked = upload_gdn_stack(r, {{&wga_ti, &lw.wgate_attn}, {wa_ti, &lw.w_ssm_alpha},
                                                                    {wb_ti, &lw.w_ssm_beta}});
                            lw.gdn_stack_mode = GdnStackMode::ZAlphaBeta;
                        } else {
                            lw.wqkv        = upload_projection(r, wqkv_ti, mf_r);
                            lw.wgate_attn  = upload_projection(r, wga_ti, mf_r);
                            if (!wba_ti) {
                                lw.w_ssm_alpha = devs[r].upload_weight(*wa_ti, stage, mf_r);
                                lw.w_ssm_beta  = devs[r].upload_weight(*wb_ti, stage, mf_r);
                            }
                        }
                        lw.ssm_out     = upload_projection(r, wout_ti, mf_r);
                        lw.ssm_a       = devs[r].upload_f32(sa_ti);
                        lw.ssm_dt_bias = devs[r].upload_f32(dt_ti);
                    } else {
                        DevWeight w;
                        w.type = wqkv_ti.type;
                        w.K = static_cast<int>(wqkv_ti.ne[0]);
                        w.N = conv_dim_loc;
                        w.row_bytes = qkv_rb;
                        w.expert_bytes = qkv_rb * static_cast<size_t>(conv_dim_loc);
                        w.nbytes = w.expert_bytes;
                        w.ptr = devs[r].alloc_dev<uint8_t>(w.nbytes);
                        size_t qk_bytes = qkv_rb * static_cast<size_t>(2 * qk_dim);
                        size_t v_bytes  = qkv_rb * static_cast<size_t>(v_dim_loc);
                        devs[r].upload_bytes_staged(w.ptr, wqkv_ti.host_ptr, qk_bytes, stage, mf_r);
                        const uint8_t* v_src = wqkv_ti.host_ptr + static_cast<size_t>(2 * qk_dim + r * v_dim_loc) * qkv_rb;
                        devs[r].upload_bytes_staged(w.ptr + qk_bytes, v_src, v_bytes, stage, mf_r);
                        lw.wqkv = w;

                        lw.wgate_attn  = devs[r].upload_weight_row_slice(wga_ti, r * v_dim_loc, v_dim_loc, stage, mf_r);
                        if (!wba_ti) {
                            lw.w_ssm_alpha = devs[r].upload_weight_row_slice(*wa_ti, r * hv_local, hv_local, stage, mf_r);
                            lw.w_ssm_beta  = devs[r].upload_weight_row_slice(*wb_ti, r * hv_local, hv_local, stage, mf_r);
                        }
                        lw.ssm_out     = devs[r].upload_weight_col_slice(wout_ti, r * v_dim_loc, v_dim_loc, stage, mf_r);

                        lw.ssm_a       = devs[r].upload_f32(sa_ti, r * hv_local, hv_local);
                        lw.ssm_dt_bias = devs[r].upload_f32(dt_ti, r * hv_local, hv_local);
                    }
                    if (!lw.in_gdn_stack(&lw.wqkv)) to_planar(r, lw.wqkv);
                    if (!lw.in_gdn_stack(&lw.wgate_attn)) to_planar(r, lw.wgate_attn);
                    to_planar(r, lw.ssm_out);
                    lw.ssm_norm   = devs[r].upload_f32(sn_ti);
                    lw.conv_state = devs[r].alloc_dev<float>(static_cast<size_t>(conv_dim_loc) * 3);
                    lw.ssm_state  = devs[r].alloc_dev<float>(static_cast<size_t>(hv_local) * S * S);
                }
            }

            // FFN: either Dense SwiGLU (qwen35) OR Routed MoE + Gated Shared Expert (qwen35moe)
            const TensorInfo* router_ti = gguf.find(pre + "ffn_gate_inp.weight");
            bool layer_moe = (has_moe && router_ti != nullptr);
            if (layer_moe) {
                const TensorInfo* gu_ti  = gguf.find(pre + "ffn_gate_up_exps.weight");
                const TensorInfo* ge_ti  = gu_ti ? nullptr : &gguf.require(pre + "ffn_gate_exps.weight");
                const TensorInfo* ue_ti  = gu_ti ? nullptr : &gguf.require(pre + "ffn_up_exps.weight");
                const TensorInfo& de_ti  = gguf.require(pre + "ffn_down_exps.weight");
                // Both the raw and DPAS readers take split pointers directly.
                // A null up pointer selects [expert][gate; up] in a fused bank.
                if (gu_ti) qwen35_mixed_gu::require_bank(*gu_ti, cfg.n_embd, int64_t(2) * cfg.expert_ff_len, cfg.expert_count);
                else qwen35_mixed_gu::require_gate_up_pair(*ge_ti, *ue_ti, cfg.n_embd, cfg.expert_ff_len, cfg.expert_count, l);
                qwen35_mixed_gu::require_bank(de_ti, cfg.expert_ff_len, cfg.n_embd, cfg.expert_count);
                require_dims(*router_ti, cfg.n_embd, cfg.expert_count);
                const TensorInfo* gs_ti  = gguf.find(pre + "ffn_gate_shexp.weight");
                const TensorInfo* us_ti  = gguf.find(pre + "ffn_up_shexp.weight");
                const TensorInfo* ds_ti  = gguf.find(pre + "ffn_down_shexp.weight");
                const TensorInfo* gis_ti = gguf.find(pre + "ffn_gate_inp_shexp.weight");
                if (gis_ti) require_dims(*gis_ti, cfg.n_embd);
                if ((gs_ti || us_ti || ds_ti) && !(gs_ti && us_ti && ds_ti))
                    throw std::runtime_error("Incomplete Qwen35 shared expert on layer " + std::to_string(l));
                int shexp_ways = 1, sff_loc = 0;
                if (gs_ti) {
                    const uint64_t width = gs_ti->ne[1];
                    if (width == 0 || width > std::numeric_limits<int>::max() / 2 ||
                        !q35_match_dims(*gs_ti, 2) || !q35_match_dims(*us_ti, 2) || !q35_match_dims(*ds_ti, 2) ||
                        gs_ti->ne[0] != uint64_t(cfg.n_embd) || us_ti->ne[0] != gs_ti->ne[0] ||
                        us_ti->ne[1] != width || ds_ti->ne[0] != width || ds_ti->ne[1] != gs_ti->ne[0] ||
                        gs_ti->ne[0] % ggml_block_elems(gs_ti->type) || us_ti->ne[0] % ggml_block_elems(us_ti->type))
                        throw std::runtime_error("Invalid Qwen35 shared expert dimensions on layer " + std::to_string(l));
                    const int sff_full = static_cast<int>(width);
                    shexp_ways = shared_expert_ways(tp, sff_full, ggml_block_elems(ds_ti->type), shard_shexp_on);
                    sff_loc = sff_full / shexp_ways;
                    shexp_ff_loc_max = std::max(shexp_ff_loc_max, sff_loc);
                }

                for (int r = 0; r < tp; ++r) {
                    auto& lw = ranks[r].layers[l];
                    const MappedFile* mf_r = (r == tp - 1) ? mf : nullptr;
                    lw.is_moe = true;
                    lw.w_router = devs[r].upload_weight(*router_ti, stage, mf_r);
                    if (gu_ti) {
                        lw.fused_moe_gu = true;
                        lw.w_gate_exps = (tp == 1)
                            ? devs[r].upload_weight(*gu_ti, stage, mf_r)
                            : devs[r].upload_weight_expert_slice(*gu_ti, r * exp_local, exp_local, stage, mf_r);
                    } else {
                        lw.fused_moe_gu = false;
                        lw.w_gate_exps = (tp == 1)
                            ? devs[r].upload_weight(*ge_ti, stage, mf_r)
                            : devs[r].upload_weight_expert_slice(*ge_ti, r * exp_local, exp_local, stage, mf_r);
                        lw.w_up_exps = (tp == 1)
                            ? devs[r].upload_weight(*ue_ti, stage, mf_r)
                            : devs[r].upload_weight_expert_slice(*ue_ti, r * exp_local, exp_local, stage, mf_r);
                    }
                    lw.w_down_exps = (tp == 1)
                        ? devs[r].upload_weight(de_ti, stage, mf_r)
                        : devs[r].upload_weight_expert_slice(de_ti, r * exp_local, exp_local, stage, mf_r);

                    const int s_idx = shared_expert_index(r, tp, shexp_ways);
                    if (gs_ti && s_idx >= 0) {
                        const int row0 = s_idx * sff_loc;
                        const bool last_owner = s_idx == shexp_ways - 1;
                        lw.has_shexp = true;
                        lw.shexp_ff_local = sff_loc;
                        lw.fused_shexp_gu = fuse_shexp_gu_on && gs_ti->type == us_ti->type &&
                                            !ptq10::is_prism_quant(gs_ti->type);
                        if (lw.fused_shexp_gu) {
                            lw.w_gate_shexp = upload_stacked_gu(r, *gs_ti, *us_ti, row0, sff_loc, last_owner);
                            // Apply the planar threshold to one projection, except stacked Q8_0 (N=1024 > 512 leaves kpar).
                            if (sff_loc > 512 || lw.w_gate_shexp.type == GGML_Q8_0) to_planar(r, lw.w_gate_shexp);
                        } else {
                            lw.w_gate_shexp = devs[r].upload_weight_row_slice(*gs_ti, row0, sff_loc, stage, last_owner ? gs_ti->file_ptr : nullptr);
                            lw.w_up_shexp = devs[r].upload_weight_row_slice(*us_ti, row0, sff_loc, stage, last_owner ? us_ti->file_ptr : nullptr);
                            to_planar(r, lw.w_gate_shexp);
                            to_planar(r, lw.w_up_shexp);
                        }
                        lw.w_down_shexp = shexp_ways == 1
                            ? devs[r].upload_weight(*ds_ti, stage, ds_ti->file_ptr)
                            : devs[r].upload_weight_col_slice(*ds_ti, row0, sff_loc, stage, last_owner ? ds_ti->file_ptr : nullptr);
                        lw.shexp_down_lossless_planar = prepare_planar_down(r, lw.w_down_shexp, true);
                        if (gis_ti) lw.w_gate_inp_shexp = devs[r].upload_f32(*gis_ti);
                    }
                    devs[r].q.wait_and_throw();
                }
            } else {
                const TensorInfo& wg_ti = gguf.require(pre + "ffn_gate.weight");
                const TensorInfo& wu_ti = gguf.require(pre + "ffn_up.weight");
                const TensorInfo& wd_ti = gguf.require(pre + "ffn_down.weight");
                require_dims(wg_ti, cfg.n_embd, int64_t(tp) * ff_local);
                require_dims(wu_ti, cfg.n_embd, int64_t(tp) * ff_local);
                require_dims(wd_ti, int64_t(tp) * ff_local, cfg.n_embd);
                // Wave-13B: [gate; up] stacked into one [2 * ff_local, n_embd] weight -> one GEMV + fused SwiGLU.
                const bool fuse = fuse_gu_on && wg_ti.type == wu_ti.type && wg_ti.ne[0] == wu_ti.ne[0] &&
                                  wg_ti.ne[1] == wu_ti.ne[1] && wg_ti.ne[1] == static_cast<uint64_t>(cfg.n_ff) &&
                                  (wg_ti.type == GGML_Q4_K || wg_ti.type == GGML_Q5_K || wg_ti.type == GGML_Q6_K ||
                                   wg_ti.type == GGML_Q8_0);
                for (int r = 0; r < tp; ++r) {
                    auto& lw = ranks[r].layers[l];
                    const MappedFile* mf_r = (r == tp - 1) ? mf : nullptr;
                    if (fuse) {
                        lw.wgu = upload_stacked_gu(r, wg_ti, wu_ti, r * ff_local, ff_local, r == tp - 1);
                        to_planar(r, lw.wgu);
                        lw.fused_gu = true;
                        lw.wdown = (tp == 1) ? upload_projection(r, wd_ti, mf_r)
                                             : devs[r].upload_weight_col_slice(wd_ti, r * ff_local, ff_local, stage, mf_r);
                    } else if (tp == 1) {
                        lw.wgate = upload_projection(r, wg_ti, mf_r);
                        lw.wup   = upload_projection(r, wu_ti, mf_r);
                        lw.wdown = upload_projection(r, wd_ti, mf_r);
                    } else {
                        lw.wgate = devs[r].upload_weight_row_slice(wg_ti, r * ff_local, ff_local, stage, mf_r);
                        lw.wup   = devs[r].upload_weight_row_slice(wu_ti, r * ff_local, ff_local, stage, mf_r);
                        lw.wdown = devs[r].upload_weight_col_slice(wd_ti, r * ff_local, ff_local, stage, mf_r);
                    }
                    if (!lw.fused_gu) { to_planar(r, lw.wgate); to_planar(r, lw.wup); }
                    to_planar(r, lw.wdown);
                    devs[r].q.wait();
                }
            }
        }

        // Wave-75M3A planar head: the repack needs a temporary as large as the head, beside every weight already loaded.
        // A GGUF with its own nextn block keeps the raw head: the draft shortlist reads a row prefix, and planar has none.
        if (tp == 1 && planar_on && !has_prism && out_w_ti && out_w_ti->type == GGML_Q6_K && planar_lm_head_enabled &&
            cfg.nextn_predict_layers == 0 &&
            planar_lm_head_fits(devs[0].vram_limit(), devs[0].total_vram_bytes, ranks[0].lm_head.nbytes))
            to_planar(0, ranks[0].lm_head);

        for (int r = 0; r < tp; ++r) {
            if (rp.tmp[static_cast<size_t>(r)]) devs[r].q.wait();   // a failed queue ends the load
        }
        rp.release();
        // Rank 0 owns a shard of every shared expert. Fusion is chosen per layer.
        bool any_fused_gu = false, any_fused_shexp_gu = false;
        for (const auto& lw : ranks[0].layers) {
            any_fused_gu |= lw.fused_gu;
            any_fused_shexp_gu |= lw.fused_shexp_gu;
        }
        std::fprintf(stderr, "[Qwen35] Wave-13B trunk: planar=%s (%zu repacked, %zu kept raw) fuse_gu=%s lm_head=%s\n",
                     planar_on ? "on" : "off", n_planar, n_planar_raw, any_fused_gu ? "on" : "off",
                     lm_shard ? "vocab-sharded" : ranks[0].lm_head.type == GGML_Q6_K_P ? "rank 0 planar" : "rank 0");

        choose_dense_dpas_head();

        // A drafter attaches after this constructor and lowers the chunk again (attach_mtp_source).
        if (has_moe && tp == 1 && !has_prism && !mtp_)
            prefill_chunk_ = choose_prefill_chunk(env_int("B70_QWEN35_PREFILL_CHUNK", PREFILL_CHUNK_LIMIT),
                                                  devs[0].vram_limit(), devs[0].total_vram_bytes);
        std::fprintf(stderr, "[Qwen35] Wave-75M3A: gdn_stack=%zu layers, prefill_chunk=%d\n", n_gdn_stacked, prefill_chunk_);

        const int scratch_ff = std::max(ff_local, shexp_ff_loc_max);
        gate_ff = std::max({scratch_ff, any_fused_gu ? 2 * ff_local : 0,
                            any_fused_shexp_gu ? 2 * shexp_ff_loc_max : 0});
        // Wave-13A: the direct GPU P2P allreduce double-buffers d_partial: +prefill_chunk_ * E * 4 B per card
        // (5 MiB at 256 x 5120), and the exported 2-phase buffer holds as much host RAM (10 MiB per card; see
        // TPAllReduce::init_p2p). B70_TP_P2P=0 / --p2p off keeps the single buffer and the host path.
        const size_t partial_elems = static_cast<size_t>(prefill_chunk_) * cfg.n_embd;
        tp_p2p_req = tp > 1 && tp <= TP_MAX_RANKS && tp_p2p_env_enabled() &&
                     std::all_of(devs.begin(), devs.end(), [](const DeviceContext& d) { return d.q.is_in_order(); });
        tp_p2p_on = false;
        const bool fuse_gdn = env_flag("B70_QWEN35_GDN_FUSED", true);
        for (int r = 0; r < tp; ++r) {
            auto& rk = ranks[r];
            if (fuse_gdn && qwen35_gdn::eligible(devs[r].q, S, H_k, hv_local, H_v, r * hv_local, 1)) {
                rk.qk_arrive = devs[r].alloc_dev<uint32_t>(H_k);
                devs[r].q.memset(rk.qk_arrive, 0, static_cast<size_t>(H_k) * sizeof(uint32_t));
            }
            rk.d_tokens    = devs[r].alloc_dev<int32_t>(prefill_chunk_);
            rk.d_x         = devs[r].alloc_dev<float>(static_cast<size_t>(prefill_chunk_) * cfg.n_embd);
            rk.d_norm      = devs[r].alloc_dev<float>(static_cast<size_t>(prefill_chunk_) * cfg.n_embd);
            if (prism_active) {
                const int rot_width = std::max({cfg.n_embd, cfg.n_ff, scratch_ff, qk_dim, v_dim_loc, q_dim_loc, kv_dim_loc});
                rk.d_rot = devs[r].alloc_dev<float>(static_cast<size_t>(prefill_chunk_) * static_cast<size_t>(rot_width));
            }
            if (tp > 1) {
                if (tp_p2p_req) {
                    rk.p2p_partial.bind(devs[r].alloc_dev<float>(2u * partial_elems), partial_elems);
                    rk.d_partial = rk.p2p_partial.cur();
                } else {
                    rk.d_partial = devs[r].alloc_dev<float>(partial_elems);
                }
            }
            rk.d_qfull     = devs[r].alloc_dev<float>(static_cast<size_t>(prefill_chunk_) * 2 * q_dim_loc);
            rk.d_q         = devs[r].alloc_dev<float>(static_cast<size_t>(prefill_chunk_) * q_dim_loc);
            rk.d_qgate     = devs[r].alloc_dev<float>(static_cast<size_t>(prefill_chunk_) * q_dim_loc);
            rk.d_k         = devs[r].alloc_dev<float>(static_cast<size_t>(prefill_chunk_) * kv_dim_loc);
            rk.d_v         = devs[r].alloc_dev<float>(static_cast<size_t>(prefill_chunk_) * kv_dim_loc);
            rk.d_attn      = devs[r].alloc_dev<float>(static_cast<size_t>(prefill_chunk_) * q_dim_loc);
#ifndef B70_XE_LPG
            if (detail::gqa_splitk_supported_hd(cfg.head_dim))
                rk.gqa_splitk_ws.reserve(devs[r].q, gqa_splitk_workspace_floats(8, max_ctx, h_local, cfg.head_dim));
#endif
            rk.d_qkv       = devs[r].alloc_dev<float>(static_cast<size_t>(prefill_chunk_) * conv_dim_loc);
            rk.d_z         = devs[r].alloc_dev<float>(static_cast<size_t>(prefill_chunk_) * v_dim_loc);
            rk.d_alpha_raw = devs[r].alloc_dev<float>(static_cast<size_t>(prefill_chunk_) * hv_local);
            rk.d_beta_raw  = devs[r].alloc_dev<float>(static_cast<size_t>(prefill_chunk_) * hv_local);
            rk.d_beta      = devs[r].alloc_dev<float>(static_cast<size_t>(prefill_chunk_) * hv_local);
            rk.d_g         = devs[r].alloc_dev<float>(static_cast<size_t>(prefill_chunk_) * hv_local);
            rk.d_gdn_q     = devs[r].alloc_dev<float>(static_cast<size_t>(prefill_chunk_) * qk_dim);
            rk.d_gdn_k     = devs[r].alloc_dev<float>(static_cast<size_t>(prefill_chunk_) * qk_dim);
            rk.d_gdn_v     = devs[r].alloc_dev<float>(static_cast<size_t>(prefill_chunk_) * v_dim_loc);
            rk.d_gdn_out   = devs[r].alloc_dev<float>(static_cast<size_t>(prefill_chunk_) * v_dim_loc);
            rk.d_gdn_norm  = devs[r].alloc_dev<float>(static_cast<size_t>(prefill_chunk_) * v_dim_loc);
            rk.d_gate      = devs[r].alloc_dev<float>(static_cast<size_t>(prefill_chunk_) * gate_ff);
            rk.d_up        = devs[r].alloc_dev<float>(static_cast<size_t>(prefill_chunk_) * scratch_ff);
            rk.d_act       = devs[r].alloc_dev<float>(static_cast<size_t>(prefill_chunk_) * scratch_ff);
            if (has_moe) {
                rk.d_router_logits = devs[r].alloc_dev<float>(static_cast<size_t>(prefill_chunk_) * cfg.expert_count);
                rk.d_exp_ids       = devs[r].alloc_dev<int32_t>(static_cast<size_t>(prefill_chunk_) * cfg.expert_used_count);
                rk.d_exp_wts       = devs[r].alloc_dev<float>(static_cast<size_t>(prefill_chunk_) * cfg.expert_used_count);
                rk.d_moe_act       = devs[r].alloc_dev<float>(static_cast<size_t>(prefill_chunk_) * cfg.expert_used_count * cfg.expert_ff_len);
                const bool needs_expert_out = std::any_of(rk.layers.begin(), rk.layers.end(), [&](const LayerShard& lw) {
                    return lw.has_shexp || (tp == 1 && lw.is_moe &&
                        (iq12_moe_dpas::is_iq12_dpas_type(lw.w_gate_exps.type) ||
                         iq12_moe_dpas::is_iq12_dpas_type(lw.w_down_exps.type)));
                });
                if (needs_expert_out) rk.d_shexp_out = devs[r].alloc_dev<float>(partial_elems);
            }
            if (r == 0) {
                rk.d_argmax = devs[0].alloc_dev<int32_t>(1);
                rk.d_logits = devs[0].alloc_dev<float>(static_cast<size_t>(v_local));
            } else if (lm_shard) {
                rk.d_logits = devs[r].alloc_dev<float>(static_cast<size_t>(v_local));
            }
            if (lm_shard) {
                rk.d_pick_ids  = devs[r].alloc_dev<int32_t>(Qwen35Mtp::MAX_DRAFT + 1);
                rk.d_pick_vals = devs[r].alloc_dev<float>(Qwen35Mtp::MAX_DRAFT + 1);
            }
        }
        if (tp_p2p_req) {
            std::array<float*, TP_MAX_RANKS> bufs{};
            for (int r = 0; r < tp; ++r) bufs[static_cast<size_t>(r)] = ranks[r].p2p_partial.buf[0];
            std::string why;
            // FP32 storage only: the BF16 transport is lossy and stays off, so P2P sums are 0-ULP vs the host path.
            tp_p2p_on = allreduce.init_p2p(devs, bufs, partial_elems, &why, /*enable_bf16_storage=*/false);
            if (tp_p2p_on) {
                std::fprintf(stderr,
                             "[Qwen35] TP=%d Direct GPU P2P AllReduce enabled (FP32, Level Zero IPC peer import, 1 barrier, "
                             "double-buffered, %s; export holds %zu MiB host RAM per card; B70_TP_P2P=0 / --p2p off = host path)\n",
                             tp, allreduce.p2p_gpu_barrier_would_run(cfg.n_embd, devs[0].q) ? "GPU mailbox barrier" : "host barrier",
                             (2u * partial_elems * sizeof(float)) >> 20);
            } else {
                std::fprintf(stderr, "[Qwen35] TP=%d Direct GPU P2P AllReduce unavailable (%s): host AVX-512F path\n",
                             tp, why.c_str());
            }
        } else if (tp > 1) {
            std::fprintf(stderr, "[Qwen35] TP=%d host AVX-512F allreduce (direct GPU P2P disabled)\n", tp);
        }
        // Pack PTQ1 planar surfaces after scratch and exchange buffers (with downstream MTP/VMM headroom):
        // trunk layers first, then untied lm_head.
        for (int r = 0; r < tp; ++r) {
            auto& rk = ranks[r];
            for (auto& lw : rk.layers) {
                for (auto* w : {&lw.wq, &lw.wk, &lw.wv, &lw.wo, &lw.wqkv, &lw.wgate_attn,
                                &lw.w_ssm_alpha, &lw.w_ssm_beta, &lw.ssm_out})
                    maybe_pack_ptq1_planar(r, *w);

                // The fused lossless SwiGLU reader needs both planar surfaces or uses both raw weights.
                const bool rot_g = prism_active && rk.prism_forward.count(lw.wgate.ptr);
                const bool rot_u = prism_active && rk.prism_forward.count(lw.wup.ptr);
                const bool pair = ptq1_should_pair_gate_up(
                    pair_gu_budget, lw.is_moe, lw.fused_gu, ptq1::fuse_gu_enabled(), ptq1::planar_xmx_enabled(),
                    ptq1_planar_eligible(lw.wgate), ptq1_planar_eligible(lw.wup), lw.wgate.N, lw.wup.N, ff_local,
                    lw.wgate.K, lw.wup.K, cfg.n_embd, rot_g, rot_u);
                if (pair && !ptq1_pair_fits(ptq1_planar_needed_bytes(lw.wgate.N, lw.wgate.K),
                                            ptq1_planar_needed_bytes(lw.wup.N, lw.wup.K), ptq_remaining(r))) {
                    ptq_skipped += 2;
                    ++ptq_pair_skipped;
                } else {
                    maybe_pack_ptq1_planar(r, lw.wgate);
                    maybe_pack_ptq1_planar(r, lw.wup);
                    if (!pair && !lw.is_moe && !lw.fused_gu && lw.wgate.ptq_planar.valid() != lw.wup.ptq_planar.valid())
                        ++ptq_split_gu;
                }
                for (auto* w : {&lw.wdown, &lw.w_router, &lw.w_gate_shexp, &lw.w_up_shexp, &lw.w_down_shexp})
                    maybe_pack_ptq1_planar(r, *w);
            }
        }
        for (int r = 0; r < tp; ++r)
            if (ranks[r].lm_head.ptr != ranks[r].tok_embd.ptr)
                maybe_pack_ptq1_planar(r, ranks[r].lm_head);
        if (ptq_packed || ptq_skipped) {
            for (auto& dev : devs) dev.q.wait_and_throw();
            std::fprintf(stderr, "[Qwen35] PTQ1 planar: %zu packed (%zu MiB), %zu SKIPPED for VRAM, "
                                 "%zu paired gate/up skips, %zu split gate/up\n",
                         ptq_packed, ptq_bytes >> 20, ptq_skipped, ptq_pair_skipped, ptq_split_gu);
        }
        reset();
        log_kv("load");
    }

    ~Qwen35Graph() override {
        for (auto& d : devs) {
            try { d.q.wait(); } catch (...) {}
        }
        allreduce.release_p2p();   // every queue is drained: no reduce still reads a peer mapping
        release_speech();
        if (prof_on_) {
            prof_prefill_first_.report(stderr);
            prof_prefill_.report(stderr);
            prof_decode_.report(stderr);
        }
    }

    void reset() override {
        last_hidden_valid_ = last_logits_valid_ = false;
        cur_pos = 0;
        last_prefill_had_picture_ = false;
        mrope_.reset();
        canvas_planner_.reset(0);
        for (auto& snapshot : recurrent_snapshots_) snapshot = {};   // the K/V rows below their positions are gone
        mtp_h_valid_ = false;
        reset_mtp_adaptation();
        // Wave-13A: every rank back to P2P phase 0 (identical phases on all ranks, also after a peer abort left them
        // apart). Drain first so no reduce still reads the buffers whose phase is being reset.
        if (tp_p2p_req) {
            for (int r = 0; r < tp; ++r) allreduce.enqueue_p2p_timeout(r, devs[r].q);
            std::exception_ptr first_ex;
            for (auto& d : devs) {
                try { d.q.wait(); } catch (...) { if (!first_ex) first_ex = std::current_exception(); }
            }
            allreduce.reset_p2p_status();
            for (auto& rs : ranks) {
                if (!rs.p2p_partial.bound()) continue;
                rs.p2p_partial.reset();
                rs.d_partial = rs.p2p_partial.cur();
            }
            if (first_ex) std::rethrow_exception(first_ex);
        }
        if (mtp_) mtp_->reset(devs[0].q);   // drafter position 0 pairs tok[0] with h = 0 (Qwen4Graph blk.40 rule)
        for (int r = 0; r < tp; ++r) {
            for (auto& lw : ranks[r].layers) {
                if (lw.is_recurrent) {
                    devs[r].q.memset(lw.conv_state, 0, static_cast<size_t>(conv_dim_loc) * 3 * sizeof(float));
                    devs[r].q.memset(lw.ssm_state,  0, static_cast<size_t>(hv_local) * S * S * sizeof(float));
                }
            }
            if (ranks[r].qk_arrive) {
                devs[r].q.memset(ranks[r].qk_arrive, 0, static_cast<size_t>(H_k) * sizeof(uint32_t));
            }
            devs[r].q.wait_and_throw();
        }
        hc.on_reset();
        last_cut_len_ = 0;
#if defined(B70_HAS_L0_BCS_INTEROP)
        if (paged_kv()) kv_growth_.reset(); // all queues drained above, stable VA survives
#endif
        log_kv("reset");
    }

    // The planar head's repack temporary, plus 512 MiB for the scratch that is allocated after it.
    static constexpr bool planar_lm_head_fits(size_t limit, size_t used, size_t head_bytes) noexcept {
        if (limit <= used) return false;
        const size_t avail = limit - used;
        return head_bytes <= avail && avail - head_bytes >= (size_t{512} << 20);
    }
    // Whole 32-row XMX tiles in [MAX_PREFILL_CHUNK, PREFILL_CHUNK_LIMIT]; the default unless 1 GiB is free for scratch.
    static constexpr int choose_prefill_chunk(int requested, size_t limit, size_t used) noexcept {
        const int rows = std::clamp(requested, MAX_PREFILL_CHUNK, PREFILL_CHUNK_LIMIT) / 32 * 32;
        return limit > used && limit - used >= (size_t{1} << 30) ? rows : MAX_PREFILL_CHUNK;
    }

    static bool is_dense_dpas_eligible(const DevWeight& w) {
        return w.N > 128 && dense_kquant_iq4xs_dpas::is_dense_dpas_eligible(w.type, w.ptr, w.N, w.K) &&
               w.n_experts == 1 && w.row_bytes == ggml_row_bytes(w.type, w.K) &&
               w.nbytes == static_cast<size_t>(w.N) * w.row_bytes;
    }

    bool dense_dpas_shape_ok(uint32_t type, int N, int K) const {
        return dense_dpas_forced || qwen35_dense_dpas::has_prefill_mt(type, K, N, dense_dpas_prefill_plan);
    }

    // A projection whose lossless layout is the planar Q6_K_P and whose quality layout is the packed Q6_K.
    bool switches_planar(const LayerShard& lw, const DenseWeight& w) const {
        return (&w == &lw.wo && q8p_dpas_enabled && lw.wo_lossless_planar) ||
               (&w == &lw.w_down_shexp && lw.shexp_down_lossless_planar);
    }

    // May a quality mode pack this trunk projection? Constant after load, so that packing and unpacking stay symmetric.
    bool packs_dense_dpas(const LayerShard& lw, const DenseWeight& w) const {
        auto ok = [&](const DenseWeight& p) {
            return dense_dpas_shape_ok(p.type == GGML_Q6_K_P ? uint32_t(GGML_Q6_K) : p.type, p.N, p.K);
        };
        // launch_dense_pf_team() projects q and k of one type together, and only if both are raw.
        if ((&w == &lw.wq || &w == &lw.wk) && lw.wq.type == lw.wk.type) return ok(lw.wq) && ok(lw.wk);
        return ok(w);
    }

    static std::array<DenseWeight*, 17> trunk_projections(LayerShard& lw) {
        return {&lw.wq, &lw.wk, &lw.wv, &lw.wo, &lw.wqkv, &lw.wgate_attn,
                &lw.w_ssm_alpha, &lw.w_ssm_beta, &lw.ssm_out, &lw.wgu,
                &lw.wgate, &lw.wup, &lw.wdown, &lw.w_router,
                &lw.w_gate_shexp, &lw.w_up_shexp, &lw.w_down_shexp};
    }

    // The raw trunk was measured with a raw head (B70_QWEN35_DENSE_DPAS=0), the packed trunk with a packed one. Auto keeps
    // to those pairs: one raw projection makes the head raw.
    void choose_dense_dpas_head() {
        if (!trunk_dense_dpas_enabled) return;
        size_t kept = 0, skipped = 0;
        for (auto& rk : ranks) {
            for (auto& lw : rk.layers) {
                for (const auto* w : trunk_projections(lw)) {
                    DevWeight raw = *w;
                    if (switches_planar(lw, *w)) raw.type = GGML_Q6_K;
                    if (!is_dense_dpas_eligible(raw)) continue;
                    ++(!lw.in_gdn_stack(w) && packs_dense_dpas(lw, *w) ? kept : skipped);
                }
            }
        }
        lm_head_dense_dpas = dense_dpas_forced || skipped == 0;
        if (kept + skipped)
            std::fprintf(stderr, "[Qwen35] dense DPAS (%s): %zu trunk projections kept, %zu skipped (raw: no multi-panel "
                                 "prefill), lm_head %s\n",
                         dense_dpas_forced ? "forced" : "auto", kept, skipped, lm_head_dense_dpas ? "kept" : "raw");
    }

    static void set_dense_layout(sycl::queue& q, DenseWeight& w, bool pack) {
        if (pack ? !is_dense_dpas_eligible(w) : !w.dense_dpas_repacked) return;
        const auto fn = pack ? dense_kquant_iq4xs_dpas::repack_dense_to_xmx_gpu_inplace
                             : dense_kquant_iq4xs_dpas::unrepack_dense_from_xmx_gpu_inplace;
        if (!fn(q, w.type, w.ptr, w.N, w.K))
            throw std::runtime_error("Qwen35 dense DPAS weight conversion failed");
        w.dense_dpas_repacked = pack;
    }

    // Restore exactly the four planes the lossless GEMV reads. The other layout
    // is the stock dense Q6_K DPAS permutation. d_gate and d_up are idle at a
    // mode switch. Return true if the rank still needs to drain a staged copy.
    bool set_planar_wo_layout(sycl::queue& q, RankState& rk, DenseWeight& w, bool pack) const {
        const bool from_raw = w.type == GGML_Q6_K && !w.dense_dpas_repacked;
        if ((!from_raw && w.dense_dpas_repacked == pack) || !q.is_in_order()) return false;
        if (from_raw && pack) {
            set_dense_layout(q, w, true);
            return false;
        }
        DevWeight raw = w;
        raw.type = GGML_Q6_K;
        if (!is_dense_dpas_eligible(raw)) return false;
        const size_t gate_bytes = size_t(MAX_PREFILL_CHUNK) * gate_ff * sizeof(float);
        const size_t up_bytes = size_t(MAX_PREFILL_CHUNK) * std::max(ff_local, shexp_ff_loc_max) * sizeof(float);
        if (w.nbytes > gate_bytes + up_bytes) return false;

        const size_t nb = size_t(w.K) / 256;
        const size_t blocks = size_t(w.N) * nb;
        constexpr size_t block_hw = dense_kquant_iq4xs_dpas::block_bytes(GGML_Q6_K) / sizeof(uint16_t);
        const size_t band_hw = 16 * nb * block_hw;
        const size_t gate_hw = gate_bytes / sizeof(uint16_t);
        auto* weights = reinterpret_cast<uint16_t*>(w.ptr);
        auto* gate = reinterpret_cast<uint16_t*>(rk.d_gate);
        auto* up = reinterpret_cast<uint16_t*>(rk.d_up);
        q.parallel_for(sycl::range<1>(blocks * block_hw), [=](sycl::id<1> i) {
            const size_t packed = i[0];
            const size_t raw_hw = packed / band_hw * band_hw +
                dense_kquant_iq4xs_dpas::raw_halfword_for_xmx<GGML_Q6_K>(packed % band_hw, nb);
            const size_t block = raw_hw / block_hw;
            const size_t field = raw_hw % block_hw;
            // Halfwords per block in each global plane: 64 ql, 32 qh, 8 scales, 1 d.
            size_t planar;
            if (field < 64) planar = block * 64 + field;
            else if (field < 96) planar = blocks * 64 + block * 32 + field - 64;
            else if (field < 104) planar = blocks * 96 + block * 8 + field - 96;
            else planar = blocks * 104 + block;
            const size_t dst = pack ? packed : planar;
            const uint16_t value = weights[from_raw ? raw_hw : (pack ? planar : packed)];
            if (dst < gate_hw) gate[dst] = value;
            else up[dst - gate_hw] = value;
        });
        const size_t first = std::min(w.nbytes, gate_bytes);
        q.memcpy(w.ptr, gate, first);
        if (first < w.nbytes) q.memcpy(w.ptr + first, up, w.nbytes - first);
        w.type = pack ? GGML_Q6_K : GGML_Q6_K_P;
        w.dense_dpas_repacked = pack;
        return true;
    }

    void require_valid_weight_layout() {
        if (wo_layout_pending) set_weight_quality_layout(quality_mode);
        else if (!dense_dpas_valid) throw std::runtime_error("Interrupted weight conversion; reload Qwen35");
    }

    static bool mixed_gate_up(const LayerShard& lw) noexcept {
        return lw.is_moe && qwen35_mixed_gu::is_mixed(lw.fused_moe_gu, lw.w_gate_exps.type, lw.w_up_exps.type);
    }

    MoeLayout eligible_moe_layout(int r, const LayerShard& lw) const {
        using Storage = kquant_moe_dpas::KquantMoeStorage;
        const int ff = cfg.expert_ff_len, e = cfg.n_embd, top = cfg.expert_used_count;
        // The FFN borrows the GDN QKV allocation on this rank's in-order queue.
        if (!lw.is_moe || e != Storage::emb || ff > Storage::max_ff ||
            size_t(MAX_PREFILL_CHUNK) * conv_dim_loc * sizeof(float) < sizeof(Storage)) return {};
        const int lo = r * exp_local, hi = lo + exp_local;
        const auto& rk = ranks[r];
        const auto& q = devs[r].q;
        const auto& gate = lw.w_gate_exps;
        const auto& down = lw.w_down_exps;
        const float* dst = tp == 1 ? rk.d_x : rk.d_partial;
        if (mixed_gate_up(lw)) return {};   // every packed reader takes one gate/up type
        if (!lw.fused_moe_gu && !iq3_moe_dpas::aligned16(lw.w_up_exps.ptr)) return {};
        if (kquant_moe_dpas_enabled && kquant_moe_dpas::can_launch_kquant_moe_dpas_m8(
                q, gate.type, down.type, 1, top, e, ff, e, lo, hi, gate.ptr, down.ptr, rk.d_norm, dst))
            return {MoeReader::Kquant, MoeReader::Kquant};

        MoeLayout layout;
        if (iq12_moe_dpas::can_launch_iq12_moe_down_dpas_m8(
                q, down.type, 1, top, e, ff, lo, hi, down.ptr, rk.d_moe_act, dst))
            layout.down = MoeReader::Iq12;
        else if (iq3_moe_dpas::can_launch_iq3_moe_down_dpas_m8(
                q, down.type, 1, top, e, ff, lo, hi, down.ptr, rk.d_moe_act, dst))
            layout.down = MoeReader::Iq3;
        else return {};

        if (iq12_moe_dpas::can_launch_iq12_moe_gateup_dpas_m8(
                q, gate.type, 1, top, e, ff, e, lo, hi, gate.ptr, rk.d_norm, rk.d_moe_act))
            layout.gu = MoeReader::Iq12;
        else if (iq3_moe_dpas::is_iq3_dpas_type(gate.type) &&
                 iq3_moe_dpas::aligned16(gate.ptr) && iq3_moe_dpas::aligned16(rk.d_norm))
            layout.gu = MoeReader::Iq3;
        else if (!(moe_xmx_type_supported(gate.type, e, ff) || gate.type == GGML_F32 ||
                   gate.type == GGML_Q4_0 || gate.type == GGML_IQ4_NL || gate.type == GGML_IQ4_XS))
            return {};
        return layout;
    }

    void release_iq_grids(int r) {
        auto*& grids = ranks[r].iq_grids;
        if (!grids) return;
        auto& d = devs[r];
        const auto allocation = std::find(d.allocs.begin(), d.allocs.end(), grids);
        sycl::free(grids, d.ctx);
        d.allocs.erase(allocation);
        d.total_vram_bytes -= sizeof(IqGrids);
        grids = nullptr;
    }

    void prepare_iq_grids() {
        try {
            for (int r = 0; r < tp; ++r) {
                const auto& layers = ranks[r].layers;
                if (std::none_of(layers.begin(), layers.end(), [&](const LayerShard& lw) {
                        const auto down = eligible_moe_layout(r, lw).down;
                        return down == MoeReader::Iq3 || down == MoeReader::Iq12;
                    })) continue;
                auto& d = devs[r];
                d.allocs.reserve(d.allocs.size() + 1);
                auto* g = ranks[r].iq_grids = d.alloc_dev<IqGrids>(1);
                d.q.memcpy(g->iq3s, iq3_moe_dpas::iq3s_hf.data(), sizeof(g->iq3s));
                d.q.memcpy(g->iq3xxs, iq3_moe_dpas::iq3xxs_hf.data(), sizeof(g->iq3xxs));
                d.q.memcpy(g->iq2s, iq12_moe_dpas::iq2s_hf.data(), sizeof(g->iq2s));
                d.q.memcpy(g->iq2xs, iq12_moe_dpas::iq2xs_hf.data(), sizeof(g->iq2xs));
                d.q.memcpy(g->iq2xxs, iq12_moe_dpas::iq2xxs_hf.data(), sizeof(g->iq2xxs));
                d.q.memcpy(g->iq1m, iq12_moe_dpas::iq1m_hf.data(), sizeof(g->iq1m));
                d.q.wait_and_throw();
            }
        } catch (...) {
            for (int r = 0; r < tp; ++r) {
                try { devs[r].q.wait_and_throw(); } catch (...) {}
                release_iq_grids(r);
            }
            throw;
        }
    }

    static void convert_moe_bank(sycl::queue& q, DevWeight& w, MoeReader reader, bool pack) {
        if (reader == MoeReader::Raw) return;
        auto fn = pack ? kquant_moe_dpas::repack_kquant_to_xmx_gpu_inplace
                       : kquant_moe_dpas::unrepack_kquant_from_xmx_gpu_inplace;
        if (reader == MoeReader::Iq3)
            fn = pack ? iq3_moe_dpas::repack_iq3_to_xmx_gpu_inplace : iq3_moe_dpas::unrepack_iq3_from_xmx_gpu_inplace;
        if (reader == MoeReader::Iq12)
            fn = pack ? iq12_moe_dpas::repack_iq12_to_xmx_gpu_inplace : iq12_moe_dpas::unrepack_iq12_from_xmx_gpu_inplace;
        if (!fn(q, w.type, w.ptr, w.n_experts, w.N, w.K))
            throw std::runtime_error("Qwen35 MoE weight conversion failed");
    }

    void set_weight_quality_layout(QualityMode next) {
        if (!dense_dpas_valid) throw std::runtime_error("Interrupted weight conversion; reload Qwen35");
        const bool pack = next != QualityMode::Lossless;
        const bool use_moe = has_moe && moe_dpas_enabled;
        if (!wo_layout_pending && pack == (quality_mode != QualityMode::Lossless)) return;
        if (use_moe && pack) prepare_iq_grids();

        dense_dpas_valid = false;
        try {
            allreduce.run_parallel([&](int r) {
                auto& rk = ranks[r];
                auto& q = devs[r].q;
                bool staged = false;
                // Raw PTQ1 and planar Q8 can use DPAS without a mode-switch repack.
                auto uses_dpas = [&](const DenseWeight& w) {
                    return w.dense_dpas_repacked || (pack && w.type == GGML_PTQ1_0) || (pack && q8p_dpas_enabled &&
                        q8p_dpas::can_launch_q8p_dpas_m8(q, w.type, w.ptr, rk.d_norm, rk.d_x, w.N, w.K, 1));
                };
                // A tied output head aliases the raw embedding lookup table. A planar one has no XMX form: it stays as loaded.
                static_assert(dense_kquant_iq4xs_dpas::block_bytes(GGML_Q6_K_P) == 0, "is_dense_dpas_eligible skips Q6_K_P");
                if (dense_dpas_enabled && rk.lm_head.ptr != rk.tok_embd.ptr) set_dense_layout(q, rk.lm_head, pack && lm_head_dense_dpas);
                rk.uses_quality_dpas = uses_dpas(rk.lm_head);
                for (auto& lw : rk.layers) {
                    if (use_moe) {
                        const auto layout = pack ? eligible_moe_layout(r, lw) : lw.moe_layout;
                        if (layout.down != MoeReader::Raw) {
                            convert_moe_bank(q, lw.w_gate_exps, layout.gu, pack);
                            if (!lw.fused_moe_gu) convert_moe_bank(q, lw.w_up_exps, layout.gu, pack);
                            convert_moe_bank(q, lw.w_down_exps, layout.down, pack);
                            lw.moe_layout = pack ? layout : MoeLayout{};
                            rk.uses_quality_dpas |= lw.moe_layout.down != MoeReader::Raw;
                        }
                    }
                    // Mixed gate/up experts: Lossless sums down in FP32 (launch_routed_ffn), and hc_key() has to know.
                    rk.uses_quality_dpas |= pack && mixed_gate_up(lw);
                    // Routed expert banks are indexed by the MoE kernel. Only
                    // the router and the shared expert use dense GEMM.
                    for (auto* w : trunk_projections(lw)) {
                        if (!w->ptr) continue;
                        if (trunk_dense_dpas_enabled && !lw.in_gdn_stack(w)) {
                            const bool dpas = pack && packs_dense_dpas(lw, *w);
                            if (switches_planar(lw, *w)) staged |= set_planar_wo_layout(q, rk, *w, dpas);
                            else set_dense_layout(q, *w, dpas);
                        }
                        rk.uses_quality_dpas |= uses_dpas(*w);
                    }
                }
                if (staged) q.wait_and_throw();
            });
        } catch (...) {
            // A partially written allocation has neither known layout. Join all
            // rank queues even if another reports an asynchronous exception.
            for (auto& d : devs) { try { d.q.wait_and_throw(); } catch (...) {} }
            throw;
        }
        if (!pack && use_moe)
            for (int r = 0; r < tp; ++r) release_iq_grids(r);
        wo_layout_pending = false;
        dense_dpas_valid = true;
    }

    bool set_quality_mode(int mode, int /*speed_topk*/, float /*speed_delta*/) override {
        if (cur_pos != 0 || mode < 0 || mode > 2 || (q8_kv && mode == int(QualityMode::Lossless))) return false;
        set_weight_quality_layout(static_cast<QualityMode>(mode));
        quality_mode = static_cast<QualityMode>(mode);
        hc.last_prompt_snapshot_len = 0;
        last_cut_len_ = 0;
        return true;
    }

    int current_pos() const override { return cur_pos; }

    // ---- Wave-10A host prefix cache, per TP rank: full-attention K/V rows [0..pos) (FP16 or Q8_0), then every
    // GDN layer's conv1d window (conv_dim_loc x 3) and SSM state matrix (hv_local x S x S). GDN state is only
    // valid at exactly pos, which the shared full-prefix match guarantees.
    hc_glue::GraphHostCache hc;
    // Snapshot before the think tail of the generation prompt (qwen35_host_cache_policy.hpp).
    qwen35_hc::ThinkTailTokens think_tail_tokens_{};
    size_t last_cut_len_ = 0;   // the cut of the current request, protected from its own later saves; 0: none
    void set_serve_mode(bool serve) override {
        warmup_prefill_kernels();   // the engine's last call of a load: attachments and the --mode weight layout are final
        hc.serve_mode = serve;
        hc.init("Qwen35", 1);
        last_cut_len_ = 0;
    }
    bool supports_host_prefill() const override {
        return hc.active(1) || vision_ || minicpmo_vision_ || minicpmo_audio_;
    }
    PrefillCacheStats last_prefill_stats() const override { return hc.last; }
    // Lossless keeps 256-row chunks so ragged prompt tails (e.g. 257 = 256 + 1) stay bit-exact vs Wave-75M2.
    int max_prefill_chunk() const override {
        return quality_mode == QualityMode::Lossless ? MAX_PREFILL_CHUNK : prefill_chunk_;
    }
    int32_t prefill_tokens(const int32_t* tokens, size_t n, int max_chunk) override {
        last_hidden_valid_ = last_logits_valid_ = false;   // a full host-cache hit evaluates no row
        require_valid_weight_layout();
        set_last_prefill_cancelled(false);
        last_cut_len_ = 0;
        if (!tokens || n == 0) { hc.last = {}; return -1; }
        if (n > static_cast<size_t>(max_ctx - cur_pos))
            throw std::runtime_error("Context limit exceeded (" + std::to_string(max_ctx) + ")");
        bool has_picture = false;
        for (size_t i = 0; i < n; ++i) {
            const int32_t t = tokens[i];
            if (t < 0 || t >= cfg.vocab_size) {
                const auto row = picture_rows.find(t);
                if (row == picture_rows.end()) throw std::out_of_range("Qwen35 invalid prompt token " + std::to_string(t));
                // Check the whole prompt before any earlier chunk can advance the recurrent state.
                require_row_mode(row->second.key, row->second.is_audio);
                has_picture = true;
            }
        }
        prepare_kv_append(n); // admit all chunks, including a possible restored prefix
        // Preserve the eager full-hit policy: one plain step refreshes the drafter h row.
        mtp_h_valid_ = false;
        hc.last = {};
        last_prefill_had_picture_ = has_picture;
        const int chunk_cap = max_prefill_chunk();
        // Host-cache prefixes hold K/V of 1D positions only: Canvas M-RoPE neither restores nor saves one.
        // With a Talker loaded, restored rows would carry no hidden states either.
        if (!has_picture && !canvas_mrope_on_ && !tts_) return qwen35_prefill(tokens, n, max_chunk, chunk_cap);

        hc.invalidate();
        last_cut_len_ = 0;
        const size_t chunk_size = std::clamp(max_chunk, 1, chunk_cap);
        int32_t next_tok = -1;
        size_t off = 0;
        bool cancelled = false;
        while (off < n && !(cancelled = cancel_requested())) {
            const size_t chunk = std::min(chunk_size, n - off);
            next_tok = forward_chunk(tokens + off, static_cast<int>(chunk), off + chunk == n);
            off += chunk;
        }
        hc.last.evaluated = off;
        if (cancelled || cancel_requested()) {   // the second poll: an X during the last chunk
            set_last_prefill_cancelled(true);
            return -1;
        }
        return next_tok;
    }
    void finish_request() override {
        // With a Talker the serve loop never restores a prefix (its rows would have no hidden states): save none either.
        if (!last_prefill_had_picture_ && !canvas_mrope_on_ && !tts_ && hc.active(1)) {
            const size_t prot = last_cut_len_ ? last_cut_len_ : hc.last_prompt_snapshot_len;
            double finish_keep_ms = 0.0;
            const double t0 = now_s();
            if (hc_glue::save_snapshot(*this, /*next_tok=*/-1, prot)) finish_keep_ms = (now_s() - t0) * 1e3;
            hc.report_finish(cur_pos, finish_keep_ms, prot);
        }
        if (spec_stats_ && mtp_ && mtp_req_steps_ > 0) {
            std::fprintf(stderr, "[Qwen35 MTP] request: steps=%lld drafted=%lld accepted=%lld (%.2f%%) tok/step=%.3f\n",
                         mtp_req_steps_, mtp_req_drafted_, mtp_req_accepted_,
                         100.0 * static_cast<double>(mtp_req_accepted_) / static_cast<double>(std::max(1LL, mtp_req_drafted_)),
                         static_cast<double>(mtp_req_tokens_) / static_cast<double>(mtp_req_steps_));
        }
        mtp_req_steps_ = mtp_req_drafted_ = mtp_req_accepted_ = mtp_req_tokens_ = 0;
        reset_mtp_adaptation();
    }
    int hc_wide_slots() const noexcept { return 1; }
    int hc_max_ctx() const noexcept { return max_ctx; }
    HostCacheKey hc_key() const noexcept {
        auto key = hc_glue::make_key(q8_kv);
        const bool uses_dpas = (prism_active && quality_mode != QualityMode::Lossless) ||
            std::any_of(ranks.begin(), ranks.end(), [](const RankState& rk) { return rk.uses_quality_dpas; });
        // Mode-specific projections and non-Lossless ESIMD Split-K affect full-attention K/V as well as recurrent state.
        const bool uses_splitk_esimd = !q8_kv && quality_mode != QualityMode::Lossless &&
            cfg.head_dim == 256 && (h_local % 4 == 0) && kv_local > 0 &&
            ((h_local / kv_local) % 4 == 0) && kernel_plan::gqa_splitk_esimd_enabled();
        key.quality_mode = static_cast<int>(uses_dpas || gdn_xmx_active() || dense_pf_1plane_active() ||
            uses_splitk_esimd || moe_expert_major_active()
            ? QualityMode::Balanced : QualityMode::Lossless);
        // One-plane teams change the bits of a Q6_K_P projection; two-plane teams do not. Bit 2 is above every QualityMode.
        if (dense_pf_1plane_active() && dense_pf_q6kp_active()) key.quality_mode |= 4;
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
        const size_t conv_bytes = static_cast<size_t>(conv_dim_loc) * 3u * sizeof(float);
        const size_t ssm_bytes = static_cast<size_t>(hv_local) * static_cast<size_t>(S) * static_cast<size_t>(S) * sizeof(float);
        for (auto& lw : ranks[static_cast<size_t>(r)].layers) {
            if (lw.is_recurrent) {
                emit(lw.conv_state, conv_bytes, false);
                emit(lw.ssm_state, ssm_bytes, false);
            } else {
                hc_glue::emit_kv(emit, q8_kv, static_cast<size_t>(pos), kv_dim, lw.k_f16, lw.v_f16, lw.k_q8, lw.k_sc,
                                 lw.v_q8, lw.v_sc);
            }
        }
        if (r == 0 && mtp_) {
            // Drafter K/V rows [0, pos) (FP16) and its h row (target row pos-1), so a restored prefix drafts as well
            // as a recomputed one. Only acceptance depends on these; committed tokens never do.
            const size_t mkv = static_cast<size_t>(cfg.n_kv_heads) * static_cast<size_t>(cfg.head_dim);
            hc_glue::emit_kv(emit, false, static_cast<size_t>(pos), mkv, mtp_->k_f16, mtp_->v_f16, nullptr, nullptr,
                             nullptr, nullptr);
            emit(mtp_->d_h, static_cast<size_t>(cfg.n_embd) * sizeof(float), false);
        }
        return off;
    }
    void hc_copy(int r, bool to_dev, void* dev_ptr, uint8_t* host_ptr, size_t bytes, bool vmm) {
        // d_k is ordinary USM scratch and idle during snapshot/restore.
        auto* bounce = reinterpret_cast<uint8_t*>(ranks[r].d_k);
        const size_t cap = size_t(MAX_PREFILL_CHUNK) * kv_local * cfg.head_dim * sizeof(float);
        const bool pending = !to_dev && tp > 1 && allreduce.p2p_gpu_pending[r];
        if (pending) allreduce.enqueue_p2p_timeout(r, devs[r].q);
        hc_glue::copy_slice(devs[r].q, to_dev, dev_ptr, host_ptr, bytes, vmm && paged_kv(), bounce, cap);
        if (!to_dev && tp > 1) {
            try {
                // copy_slice only submits. Drain the pending readback once before checking this rank.
                if (pending) devs[r].q.wait_and_throw();
                allreduce.check_p2p_timeout(r);
            } catch (...) {
                allreduce.p2p_gpu_barrier_enabled = false;
                throw;
            }
        }
    }
    void hc_before_restore(int pos) {
        ensure_kv(q35_kv::end_position(0, size_t(pos), max_ctx));
        cur_pos = 0;
        mtp_h_valid_ = false;
        mrope_.reset();   // a host-cache prefix never holds a picture (picture prompts invalidate the cache)
        for (auto& rk : ranks) invalidate_rotation(rk);
    }
    void hc_after_restore(int pos) { cur_pos = pos; log_kv("restore"); }
    size_t total_vram_bytes() const override {
        size_t s = 0;
        for (const auto& d : devs) s += d.total_vram_bytes;
#if defined(B70_HAS_L0_BCS_INTEROP)
        s += kv_growth_.physical();
#endif
        return s;
    }

    // ---- Qwen35TapInterface (qwen35_tap.hpp). The last row's hidden state is d_norm[0] and its logits are d_logits: the
    // buffers the head reads and writes anyway, valid until the next trunk run.
    size_t tap_hidden_size() const override { return static_cast<size_t>(cfg.n_embd); }
    size_t tap_vocab_size() const override { return static_cast<size_t>(cfg.vocab_size); }
    void set_hidden_state_sink(std::vector<float>* sink) override { hidden_sink_ = sink; }
    bool copy_last_hidden_state(float* out, size_t n) override {
        if (!last_hidden_valid_ || !out || n != tap_hidden_size()) return false;
        tap_read(devs[0].q, ranks[0].d_norm, out, n);
        return true;
    }
    bool copy_last_logits(float* out, size_t n) override {
        if (!last_logits_valid_ || !out || n != tap_vocab_size()) return false;
        const int n_ranks = lm_shard ? tp : 1;
        // Preflight every participating queue so a later rank error throws before earlier shards touch out.
        for (int r = 0; r < n_ranks; ++r) devs[r].q.wait_and_throw();
        const size_t rows = static_cast<size_t>(v_local);   // the whole vocabulary unless lm_shard
        for (int r = 0; r < n_ranks; ++r)
            tap_read(devs[r].q, ranks[r].d_logits, out + static_cast<size_t>(r) * rows, rows);
        return true;
    }
    // Only after token selection returned: it also reports device errors and P2P timeouts, which leave a bad row.
    void publish_tap() noexcept {
        last_hidden_valid_ = true;
        last_logits_valid_ = !logits_selection_active();   // the sampler edits d_logits in place
    }
    // Wait before the copy too: an earlier device error must throw before anything reaches the caller's buffer.
    static void tap_read(sycl::queue& q, const float* src, float* dst, size_t n) {
        q.wait_and_throw();
        q.memcpy(dst, src, n * sizeof(float));
        q.wait_and_throw();
    }
    // All M post-output_norm rows of this chunk. The drafter's resync already left them in d_vnorm. Without a drafter
    // they borrow d_norm ([prefill_chunk_, E]), which is idle between the trunk and the head.
    // With tokens, only the rows of ids in the Talker's text table are copied, packed in order: it reads no other row, so
    // a chunk of picture or audio rows alone costs neither the norm nor a copy.
    void fill_hidden_sink(int M, const int32_t* tokens = nullptr) {
        constexpr int32_t kTtsTextVocab = 248144;   // minicpmo_tts::kTextVocab, tts_text_vocab in b70_engine.cpp
        auto& q0 = devs[0].q;
        auto& r0 = ranks[0];
        const float* rows = d_vnorm;
        const size_t E = static_cast<size_t>(cfg.n_embd);
        const auto wanted = [&](int i) { return !tokens || (tokens[i] >= 0 && tokens[i] < kTtsTextVocab); };
        int kept = 0;
        for (int i = 0; i < M; ++i) kept += wanted(i) ? 1 : 0;
        hidden_sink_->resize(static_cast<size_t>(kept) * E);
        try {
            if (kept == 0) {
                q0.wait_and_throw();
                if (tp > 1) wait_unsharded_argmax(q0);
                return;
            }
            if (!mtp_) {
                launch_rmsnorm(q0, r0.d_x, r0.output_norm, r0.d_norm, M, cfg.n_embd, cfg.rms_eps);
                invalidate_rotation(r0);
                rows = r0.d_norm;
            }
            if (kept == M) {
                tap_read(q0, rows, hidden_sink_->data(), hidden_sink_->size());
            } else {
                q0.wait_and_throw();
                float* out = hidden_sink_->data();
                for (int a = 0, b = 0; a < M; a = b) {
                    for (b = a + 1; b < M && wanted(b) == wanted(a); ++b) {}
                    if (!wanted(a)) continue;
                    const size_t n = static_cast<size_t>(b - a) * E;
                    q0.memcpy(out, rows + static_cast<size_t>(a) * E, n * sizeof(float));
                    out += n;
                }
                q0.wait_and_throw();
            }
            // TP > 1: after a P2P mailbox timeout d_x is not the full sum, and a headless chunk checks it nowhere else.
            if (tp > 1) wait_unsharded_argmax(q0);
        } catch (...) {
            try { q0.wait(); } catch (...) {}
            hidden_sink_->clear();
            throw;
        }
    }

    int32_t forward_chunk(const int32_t* tokens, int M, bool compute_logits) override {
        last_hidden_valid_ = last_logits_valid_ = false;
        if (hidden_sink_) hidden_sink_->clear();
        if (json_engine_ && json_engine_->stopped()) return -1;
        if (M <= 0 || M > prefill_chunk_) throw std::runtime_error("Invalid chunk size");
        if (M > max_ctx - cur_pos) throw std::runtime_error("Context limit exceeded (" + std::to_string(max_ctx) + ")");
        if (hidden_sink_) hidden_sink_->reserve(static_cast<size_t>(M) * static_cast<size_t>(cfg.n_embd));
        prepare_kv_append(static_cast<size_t>(M));   // prefill_append (KP) may outgrow the pages the last F mapped
        ProfStep prof_step(this, M == 1 ? prof_decode_ : prof_prefill_, M);
        const auto pic_clean = run_trunk(tokens, M, false);
        const int pos0 = cur_pos;
        cur_pos += M;
        hc.on_tokens(1, tokens, M);
        mtp_h_valid_ = false;
        if (mtp_) {
            // Keep the drafter's K/V in step with every committed target row: post-output_norm rows of this chunk.
            Qwen35ProfSpan ps(devs[0].q, active_prof_, "mtp_resync");
            launch_rmsnorm(devs[0].q, ranks[0].d_x, ranks[0].output_norm, d_vnorm, M, cfg.n_embd, cfg.rms_eps);
            // Wave-14B: picture rows reach the drafter as token 0 (drafts only; every committed token is verified).
            // Wave-15I: the drafter rotates each row at the target's M-RoPE offset (null = 0: text-only, unchanged).
            const int32_t* row_delta = mtp_rope_delta_rows(M, !pic_clean.empty());
            try {
                mtp_->resync(devs[0].q, ranks[0].tok_embd, pic_clean.empty() ? tokens : pic_clean.data(), d_vnorm, M, pos0,
                             row_delta);
            } catch (...) {
                try { devs[0].q.wait(); } catch (...) {}
                throw;
            }
            mtp_h_valid_ = true;
        }
        log_kv("append");
        // Preserve Qwen35TapInterface::set_hidden_state_sink() all-M-rows contract (qwen35_tap.hpp:106-109 is fenced in Wave 6);
        // fill_hidden_sink(M, tokens) compact TTS filtering remains ready for explicit opt-in once qwen35_tap.hpp is unfenced.
        if (hidden_sink_) fill_hidden_sink(M);
        if (!compute_logits) {
            // One card without a drafter waits for nothing in a text chunk, so the host would queue the whole prompt
            // before a cancel arrives. Keep one chunk in flight while the serve loop can cancel.
            if (cancel_flag_ && tp == 1 && !mtp_) devs[0].q.wait_and_throw();
            return -1;
        }

        auto& q0 = devs[0].q;
        auto& r0 = ranks[0];
        const float* last_x = r0.d_x + static_cast<size_t>(M - 1) * cfg.n_embd;
        Qwen35ProfSpan lm_span(q0, active_prof_, "lm_head");
        if (lm_shard) {
            // Every rank holds the same post-allreduce d_x; each scores its own vocab shard.
            for (int r = 0; r < tp; ++r) {
                auto& rk = ranks[r];
                const float* lx = rk.d_x + static_cast<size_t>(M - 1) * cfg.n_embd;
                launch_rmsnorm(devs[r].q, lx, rk.output_norm, rk.d_norm, 1, cfg.n_embd, cfg.rms_eps);
                invalidate_rotation(rk);
                launch_dense_gemm(devs[r].q, rk.lm_head, rk.d_norm, rk.d_logits, v_local, cfg.n_embd, 1);
            }
            int32_t next_tok = 0;
            if (logits_selection_active()) sample_logits(cur_pos - 1, 1, &next_tok);
            else sharded_argmax(false, 1, &next_tok);
            publish_tap();
            return next_tok;
        }
        launch_rmsnorm(q0, last_x, r0.output_norm, r0.d_norm, 1, cfg.n_embd, cfg.rms_eps);
        invalidate_rotation(r0);
        launch_prism_gemm(q0, r0, r0.lm_head, r0.d_norm, r0.d_logits, cfg.vocab_size, cfg.n_embd, 1);
        int32_t next_tok = 0;
        if (logits_selection_active()) {
            sample_logits(cur_pos - 1, 1, &next_tok);
            publish_tap();
            return next_tok;
        }
        launch_argmax(q0, r0.d_logits, cfg.vocab_size, r0.d_argmax);
        q0.memcpy(&next_tok, r0.d_argmax, sizeof(int32_t));
        wait_unsharded_argmax(q0);
        publish_tap();
        return next_tok;
    }

    void launch_routed_ffn(int r, const LayerShard& lw, float* dst, int M) {
        auto& rk = ranks[r];
        auto& q = devs[r].q;
        const auto& gu = lw.w_gate_exps;
        const auto& dn = lw.w_down_exps;
        const uint8_t* up = lw.fused_moe_gu ? nullptr : lw.w_up_exps.ptr;
        const int top = cfg.expert_used_count, ff = cfg.expert_ff_len, e = cfg.n_embd;
        const int lo = r * exp_local, hi = lo + exp_local;
        const bool residual = tp == 1;
        const auto layout = lw.moe_layout;
        ProfAccum* const prof = leaf_prof(r);
        ProfLeaves leaf{q, prof, {}};
        if (mixed_gate_up(lw)) {
            if (layout.gu != MoeReader::Raw || layout.down != MoeReader::Raw)
                throw std::logic_error("Qwen35 mixed MoE gate/up cannot use a packed reader");
            // The stagewise tail of launch_moe_ffn(), with FP32 down sums where the arithmetic must not change with M.
            GemvPlan plan = kernel_plan::gemv_runtime_plan();
            // launch_moe_down_reduce() tries the Q5_K / Q6_K ESIMD kernel for M <= 8 before it looks at exact_fp32, and that
            // kernel sums in another order.
            if (quality_mode == QualityMode::Lossless) plan.gguf_fast_esimd = false;
            const bool exact_fp32 = quality_mode == QualityMode::Lossless || plan.verify || dn.type == GGML_IQ1_S;
            leaf.next("moe_gu");
            qwen35_mixed_gu::launch_gate_up(q, gu, lw.w_up_exps, rk.d_norm, rk.d_exp_ids, rk.d_moe_act, M, top, ff, e, lo, hi);
            leaf.next("moe_down");
            launch_moe_down_reduce(q, dn.type, dn.ptr, rk.d_moe_act, rk.d_exp_ids, rk.d_exp_wts, dst,
                                   M, top, e, ff, residual, lo, hi, !exact_fp32, plan, exact_fp32);
            return;
        }
        if (layout.down == MoeReader::Raw) {
            leaf.next("moe_gu_down");   // one launcher without events, and some formats run one fused kernel
            if (launch_moe_expert_major(q, rk, lw, dst, M, lo, hi, residual)) return;
            launch_moe_ffn(q, gu.type, dn.type, false, gu.ptr, up, dn.ptr,
                           rk.d_norm, rk.d_exp_ids, rk.d_exp_wts, rk.d_moe_act, dst,
                           M, top, ff, e, residual, lo, hi, 0, std::nullopt, false, kernel_plan::gemv_runtime_plan());
            return;
        }
        if (!moe_dpas_enabled || quality_mode == QualityMode::Lossless)
            throw std::logic_error("Qwen35 packed MoE bank in an incompatible mode");

        using Storage = kquant_moe_dpas::KquantMoeStorage;
        const auto ws = Storage::view(reinterpret_cast<Storage*>(rk.d_qkv));
        const auto* grids = rk.iq_grids;
        if (layout.down != MoeReader::Kquant && !grids)
            throw std::logic_error("Qwen35 packed IQ bank is missing its lookup tables");
        const bool iq12 = layout.gu == MoeReader::Iq12 || layout.down == MoeReader::Iq12;
        // The mixed IQ12 launcher overwrites its output. Preserve the one-card
        // residual in d_x until all routed rows are ready, before shared-expert work.
        float* output = iq12 && residual ? rk.d_shexp_out : dst;
        // The packed launchers return their kernel events: dedup / input pack + gate-up, then down + slot reduce.
        // After a raw gate-up (which has its own span) the dedup belongs to down.
        auto record = [&](const auto& ev, bool with_gu) {
            if (!prof) return;
            if (with_gu) prof->add_sync_pair("moe_gu", ev.pack, ev.gate_up, 0.0, /*count_in_busy=*/true);
            prof->add_sync_pair("moe_down", with_gu ? ev.down : ev.pack, ev.reduce, 0.0, /*count_in_busy=*/true);
        };
        const int chunk = std::min(Storage::rows, dispatch_m(M));
        for (int m = 0; m < M; m += chunk) {
            const int rows = std::min(chunk, M - m);
            const size_t row = size_t(m) * e, pair = size_t(m) * top;
            const float* x = rk.d_norm + row;
            const auto* ids = rk.d_exp_ids + pair;
            const auto* wts = rk.d_exp_wts + pair;
            if (layout.down == MoeReader::Kquant) {
                record(kquant_moe_dpas::launch_kquant_moe_ffn_dpas_m8(
                    q, gu.type, dn.type, gu.ptr, up, dn.ptr, x, ids, wts, output + row,
                    ws, rows, top, e, ff, e, residual, lo, hi, kernel_plan::kquant_down_plan()), true);
                continue;
            }
            const iq3_moe_dpas::MoeIq3ScratchM8 ws3{ws, grids->iq3s, grids->iq3xxs};
            float* raw_act = nullptr;
            if (layout.gu == MoeReader::Raw) {
                raw_act = rk.d_moe_act;
                leaf.next("moe_gu");
                launch_moe_gate_up_act(q, gu.type, false, gu.ptr, up, x, ids, raw_act,
                                       rows, top, ff, e, lo, hi, false, kernel_plan::gemv_runtime_plan());
                leaf.end();
            }
            if (iq12) {
                const iq12_moe_dpas::MoeIq12ScratchM8 ws12{ws, grids->iq2s, grids->iq2xs, grids->iq2xxs, grids->iq1m};
                record(iq12_moe_dpas::launch_iquant_moe_ffn_dpas_m8(
                    q, gu.type, dn.type, gu.ptr, up, dn.ptr, x, raw_act, ids, wts,
                    output + row, ws3, ws12, rows, top, e, ff, lo, hi), !raw_act);
            } else if (raw_act) {
                record(iq3_moe_dpas::launch_iq3_moe_down_dpas_m8_f32(
                    q, dn.type, dn.ptr, raw_act, ids, wts, output + row,
                    ws3, rows, top, e, ff, residual, lo, hi), false);
            } else {
                record(iq3_moe_dpas::launch_iq3_moe_ffn_dpas_m8(
                    q, gu.type, dn.type, gu.ptr, up, dn.ptr, x, ids, wts, output + row,
                    ws3, rows, top, e, ff, e, residual, lo, hi), true);
            }
        }
        if (output != dst) {
            leaf.next("moe_down");
            launch_add_inplace(q, dst, output, size_t(M) * e);
        }
    }

    // The 64-layer trunk on rows [cur_pos, cur_pos + M) (cur_pos is not advanced). dc_gdn (MTP verify only, Wave-13B
    // DC-GDN): each GDN layer advances copies of the conv window and SSM state and retains the conv input,
    // g and beta in rp_*. Full acceptance swaps the state pointers. Partial acceptance replays the committed
    // rows on the pre-verify state.
    std::vector<int32_t> run_trunk(const int32_t* tokens, int M, bool dc_gdn) {
        last_hidden_valid_ = last_logits_valid_ = false;   // d_norm is trunk scratch
        require_valid_weight_layout();
        if (dc_gdn && (!dc_ready_ || M > Qwen35Mtp::MAX_DRAFT + 1)) throw std::runtime_error("Qwen35: bad DC-GDN verify rows");
        const int q_dim_loc = h_local * cfg.head_dim;
        const int kv_dim_loc = kv_local * cfg.head_dim;
        if (!tokens) throw std::invalid_argument("missing Qwen35 input tokens");
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(cfg.head_dim));
        const size_t x_elems = static_cast<size_t>(M) * cfg.n_embd;
        if (tp > 1 && x_elems > static_cast<size_t>(MAX_PREFILL_CHUNK) * cfg.n_embd)
            throw std::runtime_error("Qwen35: allreduce rows exceed the partial buffer");

        std::vector<int32_t> pic_clean;
        // Wave-15G rope positions of these rows. Without a picture since reset() (or B70_QWEN35_MROPE=0) this stays the
        // unchanged 1D launch_rope at cur_pos. Otherwise text rows use launch_rope at cur_pos + delta, and a chunk with
        // picture rows uses the 3D kernel on the planned [4][M] positions. The planner state is committed on return.
        int rope_pos0 = cur_pos;
        bool rope3d = false;
        bool mrope_planned = false;
        q35_vision::MropePlanner mrope_next;
        CanvasCommit canvas_commit;   // publishes the Canvas positions when this function returns normally
        {
            std::vector<PictureSpan> spans;
            const int32_t* lookup = tokens;
            for (int i = 0; i < M; ++i) {
                const int32_t t = tokens[i];
                if (t < 0 || t >= cfg.vocab_size) {
                    if (t < picture_id0) throw std::out_of_range("Qwen35 token outside vocabulary");
                    const auto row = picture_rows.find(t);
                    if (row == picture_rows.end())
                        throw std::out_of_range("Qwen35 picture row " + std::to_string(t) + " is not loaded");
                    if (pic_clean.empty()) {
                        pic_clean.assign(tokens, tokens + M);
                        lookup = pic_clean.data();
                    }
                    // Consecutive IDs up to end_id share this picture's contiguous row allocation.
                    int count = 1;
                    while (i + count < M && count < row->second.end_id - t && tokens[i + count] == t + count) ++count;
                    std::fill_n(pic_clean.data() + i, count, 0);
                    // Audio has no grid: M-RoPE (Qwen3-VL pictures in the same prompt) places its rows like text.
                    spans.push_back({i, count, row->second.data, row->second.is_audio ? nullptr : &row->second.pic,
                                     row->second.key, row->second.is_audio});
                    i += count - 1;
                }
            }
            if (mrope_on_ && (!spans.empty() || !mrope_.idle())) {
                mrope_next = mrope_;
                auto* draft_delta = mtp_ && !spans.empty() ? &mtp_row_delta_ : nullptr;
                if (spans.empty()) {
                    // The validated token scan already proved this chunk is all text.
                    rope_pos0 = mrope_next.plan_text(cur_pos);
                } else {
                    // plan() visits rows in order, so the embedding spans also supply its picture lookup.
                    size_t next_span = 0;
                    auto picture_at = [&](int m) -> const q35_vision::MropePicture* {
                        while (next_span < spans.size() && m >= spans[next_span].row + spans[next_span].count)
                            ++next_span;
                        return next_span < spans.size() && m >= spans[next_span].row ? spans[next_span].pic : nullptr;
                    };
                    rope3d = !mrope_next.plan(cur_pos, M, tokens, picture_at, mrope_host_, rope_pos0, draft_delta);
                }
                mrope_planned = true;
            }
            Qwen35ProfSpan emb_span(devs[0].q, active_prof_, "embed");
            // Direct forward_chunk callers can bypass prefill_tokens.
            for (const auto& span : spans) require_row_mode(span.key, span.is_audio);
            if (canvas_mrope_on_) {
                hc.invalidate();
                last_cut_len_ = 0;
                canvas_commit.next = canvas_planner_;
                size_t next_span = 0;
                auto row_at = [&](int m) -> MiniCpmOCanvasRows::Row {
                    while (next_span < spans.size() && m >= spans[next_span].row + spans[next_span].count) ++next_span;
                    if (next_span == spans.size() || m < spans[next_span].row || spans[next_span].is_audio) return {};
                    const Pic& pic = pics_.at(spans[next_span].key);
                    return {&pic.canvas_spec, pic.first_id};
                };
                rope3d = !canvas_commit.next.plan(M, tokens, is_minicpmo_vision(), row_at, mrope_host_, rope_pos0);
                canvas_commit.live = &canvas_planner_;
            }
            prepare_kv_append(size_t(M)); // direct forward_chunk and verifier, before any layer writes
            try {
                for (int r = 0; r < tp; ++r) {
                    devs[r].q.memcpy(ranks[r].d_tokens, lookup, sizeof(int32_t) * M);
                    if (prism_active) devs[r].q.wait_and_throw();
                    if (ptq10::is_prism_quant(ranks[r].tok_embd.type)) {
                        ptq10::launch_embed_lookup(devs[r].q, ranks[r].tok_embd.ptr, ranks[r].d_tokens,
                                                   ranks[r].d_x, M, cfg.n_embd, cfg.vocab_size, ranks[r].tok_embd.type);
                    } else {
                        auto embed_rows = [&](int t0, int t1) {
                            if (t1 > t0)
                                launch_embed_lookup(devs[r].q, ranks[r].tok_embd.type, ranks[r].tok_embd.ptr,
                                                    ranks[r].d_tokens + t0, ranks[r].d_x + size_t(t0) * cfg.n_embd,
                                                    t1 - t0, cfg.n_embd, 1.0f);
                        };
                        // Picture and audio rows are copied in below: look up the text between them only.
                        int text0 = 0;
                        if (!prism_inverse_embedding)
                            for (const auto& span : spans) {
                                embed_rows(text0, span.row);
                                text0 = span.row + span.count;
                            }
                        embed_rows(text0, M);
                    }
                    if (prism_inverse_embedding) {
                        const float* signs = ranks[r].prism_signs.empty() ? nullptr : ranks[r].prism_signs.at(cfg.n_embd);
                        ptq10::launch_fwht(devs[r].q, ranks[r].d_x, signs, ranks[r].d_x, M, cfg.n_embd, true,
                                           0, 0, 0, prism_block_size);
                    }
                }
                if (!spans.empty()) {
                    last_prefill_had_picture_ = true;
                    hc.invalidate();
                    last_cut_len_ = 0;
                    for (int r = 0; r < tp; ++r) write_registered_picture_rows(r, spans);
                }
                if (rope3d) {
                    if (M > prefill_chunk_ || mrope_host_.size() > size_t(q35_vision::MROPE_AXES) * prefill_chunk_)
                        throw std::invalid_argument("Qwen35: M-RoPE chunk exceeds the prefill chunk");
                    // Ordinary pageable source (a member vector): the wait below runs for every rope3d chunk.
                    for (int r = 0; r < tp; ++r) {
                        if (!ranks[r].d_mrope_pos) throw std::logic_error("Qwen35: M-RoPE position buffer missing");
                        devs[r].q.memcpy(ranks[r].d_mrope_pos, mrope_host_.data(), mrope_host_.size() * sizeof(int32_t));
                        if (ranks[r].d_mrope_cs_sn) build_mrope_trig_table(r, M);
                    }
                }
                if (tp > 1 || !spans.empty() || rope3d) {
                    for (int r = 0; r < tp; ++r) devs[r].q.wait_and_throw();
                }
            } catch (...) {
                for (auto& d : devs) { try { d.q.wait(); } catch (...) {} }
                throw;
            }
        }

        // Attention / GDN half of layer l on rank r: adds into d_x (TP = 1) or writes the rank's partial (TP > 1).
        auto attn_half = [&](int r, int l, bool norm_ready = false) {
            auto& q = devs[r].q;
            auto& rk = ranks[r];
            const auto& lw = rk.layers[l];
            ProfLeaves leaf{q, lw.is_recurrent ? leaf_prof(r) : nullptr, {}};   // full attention: the caller's "attn"

            DensePfSplit split;   // of rk.d_norm, then of the output projection's input; gone before the FFN norm

            leaf.next("gdn_qkv_z");
            invalidate_rotation(rk);
            if (!norm_ready) launch_rmsnorm(q, rk.d_x, lw.attn_norm, rk.d_norm, M, cfg.n_embd, cfg.rms_eps);

            const auto& ad = lw.lora_ids;
            if (!lw.is_recurrent) {
                // The grouped PTQ1 launch writes the split q and its gate: an adapter on attn_q needs the row before the split.
                if (ad.q >= 0 || !launch_ptq1_attention_336(q, rk, lw, M, nullptr)) {
                    const bool qk_team = launch_dense_pf_team(q, split, {{lw.wq, rk.d_qfull, 2 * q_dim_loc}, {lw.wk, rk.d_k, kv_dim_loc}},
                                                              rk.d_norm, cfg.n_embd, M, false, /*need_sx=*/true);
                    if (!qk_team) launch_prism_gemm(q, rk, lw.wq, rk.d_norm, rk.d_qfull, 2 * q_dim_loc, cfg.n_embd, M);
                    add_lora(q, ad.q, rk.d_norm, rk.d_qfull, M);
                    launch_split_q_gate(q, rk.d_qfull, rk.d_q, rk.d_qgate, M, h_local, cfg.head_dim);
                    if (!qk_team) {
                        launch_prism_gemm(q, rk, lw.wk, rk.d_norm, rk.d_k, kv_dim_loc, cfg.n_embd, M, nullptr, false, false,
                                          can_reuse_xmx_split(lw.wq, 2 * q_dim_loc, lw.wk, kv_dim_loc, cfg.n_embd, M));
                        split.clear();
                    }
                    // Only after a wk launch of launch_gemm() may launch_gemm() reuse the split.
                    if (!launch_dense_pf_team(q, split, {{lw.wv, rk.d_v, kv_dim_loc}}, rk.d_norm, cfg.n_embd, M))
                        launch_prism_gemm(q, rk, lw.wv, rk.d_norm, rk.d_v, kv_dim_loc, cfg.n_embd, M, nullptr, false, false,
                                          !qk_team && can_reuse_xmx_split(lw.wk, kv_dim_loc, lw.wv, kv_dim_loc, cfg.n_embd, M));
                    split.clear();
                }
                add_lora(q, ad.k, rk.d_norm, rk.d_k, M);
                add_lora(q, ad.v, rk.d_norm, rk.d_v, M);

                if (lw.q_norm) launch_head_rmsnorm(q, rk.d_q, lw.q_norm, M, h_local,  cfg.head_dim, cfg.rms_eps);
                if (lw.k_norm) launch_head_rmsnorm(q, rk.d_k, lw.k_norm, M, kv_local, cfg.head_dim, cfg.rms_eps);

                if (!rope3d) {
                    launch_rope(q, rk.d_q, M, h_local,  cfg.head_dim, cfg.rope_dim, rope_pos0, cfg.rope_theta, true, nullptr);
                    launch_rope(q, rk.d_k, M, kv_local, cfg.head_dim, cfg.rope_dim, rope_pos0, cfg.rope_theta, true, nullptr);
                } else if (rk.d_mrope_cs_sn) {
                    apply_mrope_table(q, rk.d_q, rk.d_mrope_cs_sn, M, h_local, cfg.head_dim, cfg.rope_dim);
                    apply_mrope_table(q, rk.d_k, rk.d_mrope_cs_sn, M, kv_local, cfg.head_dim, cfg.rope_dim);
                } else {
                    q35_vision::launch_mrope(q, rk.d_q, rk.d_mrope_pos, M, h_local,  cfg.head_dim, cfg.rope_dim, cfg.rope_theta, mrope_layout_);
                    q35_vision::launch_mrope(q, rk.d_k, rk.d_mrope_pos, M, kv_local, cfg.head_dim, cfg.rope_dim, cfg.rope_theta, mrope_layout_);
                }

                if (!q8_kv) {
                    launch_kv_write_f16(q, rk.d_k, rk.d_v, lw.k_f16, lw.v_f16, M, cur_pos, kv_local, cfg.head_dim);
                    auto attn_plan = kernel_plan::ops_dispatch_plan<false>();
                    // ESIMD tree reduction differs from V0 on adversarial cancellation: non-Lossless only.
                    attn_plan.splitk_esimd = (quality_mode != QualityMode::Lossless) &&
                                             kernel_plan::gqa_splitk_esimd_enabled();
                    launch_gqa_attn_impl<false>(q, rk.d_q, lw.k_f16, lw.v_f16, nullptr, nullptr, nullptr, nullptr,
                                                rk.d_attn, M, cur_pos, h_local, kv_local, cfg.head_dim, attn_scale, 0, nullptr, 0, &rk.gqa_splitk_ws,
                                                attn_plan);
                } else {
                    launch_kv_write_q8(q, rk.d_k, rk.d_v, lw.k_q8, lw.k_sc, lw.v_q8, lw.v_sc, M, cur_pos, kv_local, cfg.head_dim);
                    launch_gqa_attn_impl<true>(q, rk.d_q, nullptr, nullptr, lw.k_q8, lw.k_sc, lw.v_q8, lw.v_sc,
                                               rk.d_attn, M, cur_pos, h_local, kv_local, cfg.head_dim, attn_scale, 0, nullptr, 0, &rk.gqa_splitk_ws,
                                               kernel_plan::ops_dispatch_plan<true>());
                }

                launch_mul_sigmoid_gate(q, rk.d_attn, rk.d_qgate, static_cast<size_t>(M) * q_dim_loc);
                if (launch_dense_pf_team(q, split, {{lw.wo, rk.d_x, cfg.n_embd}}, rk.d_attn, q_dim_loc, M, /*add_to_y=*/true)) {}
                else if (tp == 1) launch_prism_gemm(q, rk, lw.wo, rk.d_attn, rk.d_x,       cfg.n_embd, q_dim_loc, M, nullptr, true);
                else              launch_prism_gemm(q, rk, lw.wo, rk.d_attn, rk.d_partial, cfg.n_embd, q_dim_loc, M, nullptr, false);
                add_lora(q, ad.out, rk.d_attn, rk.d_x, M);   // behind base + residual: d_attn is still the input
            } else {
                float* qkv_rows  = dc_gdn ? lw.rp_qkv  : rk.d_qkv;
                float* z_rows = rk.d_z;
                const bool stacked = gdn_stack_ready(lw, M, dc_gdn);
                // [qkv,] gate, alpha and beta in one team. alpha and beta then count as gdn_qkv_z in a profile.
                bool team = false;
                if (!dc_gdn && !stacked && dense_pf_team_active(M)) {
                    const DensePfOut qkv{lw.wqkv, qkv_rows, conv_dim_loc}, z{lw.wgate_attn, rk.d_z, v_dim_loc};
                    const DensePfOut alpha{lw.w_ssm_alpha, rk.d_alpha_raw, hv_local}, beta{lw.w_ssm_beta, rk.d_beta_raw, hv_local};
                    team = launch_dense_pf_team(q, split, {qkv, z, alpha, beta}, rk.d_norm, cfg.n_embd, M);
                    if (!team && launch_dense_pf_team(q, split, {z, alpha, beta}, rk.d_norm, cfg.n_embd, M)) {
                        // qkv of another type (planar Q6_K_P): its own team on the split that is already there.
                        if (!(lw.wqkv.type == GGML_Q6_K_P && launch_dense_pf_team(q, split, {qkv}, rk.d_norm, cfg.n_embd, M)))
                            launch_prism_gemm(q, rk, lw.wqkv, rk.d_norm, qkv_rows, conv_dim_loc, cfg.n_embd, M);
                        team = true;
                    }
                    split.clear();   // launch_gemm() may have used the scratch
                }
                if (team) {
                    // projected above
                } else if (stacked) {
                    // Row-local GEMV arithmetic: every row equals the one its individual weight produces.
                    float* rows = rk.d_qkv;
                    if (lw.gdn_stack_mode == GdnStackMode::QkvZAlphaBeta) {
                        z_rows = rows + conv_dim_loc;
                    } else {
                        launch_prism_gemm(q, rk, lw.wqkv, rk.d_norm, qkv_rows, conv_dim_loc, cfg.n_embd, M);
                        rows = rk.d_z;
                    }
                    launch_dense_gemm(q, lw.w_gdn_stacked, rk.d_norm, rows, lw.w_gdn_stacked.N, cfg.n_embd, M);
                } else if (!launch_ptq1_attention_336(q, rk, lw, M, qkv_rows)) {
                    launch_prism_gemm(q, rk, lw.wqkv,        rk.d_norm, qkv_rows,       conv_dim_loc, cfg.n_embd, M);
                    launch_prism_gemm(q, rk, lw.wgate_attn,  rk.d_norm, rk.d_z,         v_dim_loc,    cfg.n_embd, M, nullptr, false, false,
                                      can_reuse_xmx_split(lw.wqkv, conv_dim_loc, lw.wgate_attn, v_dim_loc, cfg.n_embd, M));
                }
                // Before conv1d and the gated norm. A stacked row is [qkv;] z; alpha; beta with N floats per row. Without a
                // stack or a team, run_gdn() projects alpha and beta and adds their deltas.
                const int row_n = stacked ? lw.w_gdn_stacked.N : 0;
                add_lora(q, ad.qkv, rk.d_norm, qkv_rows, M, lw.gdn_stack_mode == GdnStackMode::QkvZAlphaBeta ? row_n : 0);
                add_lora(q, ad.z, rk.d_norm, z_rows, M, row_n);
                if (stacked) {
                    add_lora(q, ad.alpha, rk.d_norm, z_rows, M, row_n, v_dim_loc);
                    add_lora(q, ad.beta, rk.d_norm, z_rows, M, row_n, v_dim_loc + hv_local);
                } else if (team) {
                    add_lora(q, ad.alpha, rk.d_norm, rk.d_alpha_raw, M);
                    add_lora(q, ad.beta, rk.d_norm, rk.d_beta_raw, M);
                }
                leaf.end();
                if (stacked) run_gdn(r, lw, qkv_rows, M, GdnPass::Forward, true, z_rows, z_rows + v_dim_loc,
                                     z_rows + v_dim_loc + hv_local);
                else if (team) run_gdn(r, lw, qkv_rows, M, GdnPass::Forward, true, rk.d_z, rk.d_alpha_raw, rk.d_beta_raw);
                else         run_gdn(r, lw, qkv_rows, M, dc_gdn ? GdnPass::Verify : GdnPass::Forward);
                leaf.next("gdn_out");
                if (launch_dense_pf_team(q, split, {{lw.ssm_out, rk.d_x, cfg.n_embd}}, rk.d_gdn_norm, v_dim_loc, M, /*add_to_y=*/true)) {}
                else if (tp == 1) launch_prism_gemm(q, rk, lw.ssm_out, rk.d_gdn_norm, rk.d_x,       cfg.n_embd, v_dim_loc, M, nullptr, true, true);
                else              launch_prism_gemm(q, rk, lw.ssm_out, rk.d_gdn_norm, rk.d_partial, cfg.n_embd, v_dim_loc, M, nullptr, false, true);
                add_lora(q, ad.out, rk.d_gdn_norm, rk.d_x, M);
            }
        };

        // FFN half of layer l on rank r (same output rule as attn_half).
        auto ffn_half = [&](int r, int l, bool norm_ready = false) {
            auto& q = devs[r].q;
            auto& rk = ranks[r];
            const auto& lw = rk.layers[l];
            ProfLeaves leaf{q, lw.is_moe ? leaf_prof(r) : nullptr, {}};   // dense: the caller's "ffn"

            leaf.next("moe_router");
            invalidate_rotation(rk);
            if (!norm_ready) launch_rmsnorm(q, rk.d_x, lw.ffn_norm, rk.d_norm, M, cfg.n_embd, cfg.rms_eps);
            if (lw.is_moe) {
                launch_prism_gemm(q, rk, lw.w_router, rk.d_norm, rk.d_router_logits, cfg.expert_count, cfg.n_embd, M);
                leaf.next("moe_route");
                launch_moe_route(q, rk.d_router_logits, M, cfg.expert_count, cfg.expert_used_count,
                                 false, true, nullptr, rk.d_exp_ids, rk.d_exp_wts, kernel_plan::ops_dispatch_plan());
                const float scale = cfg.expert_weights_scale;
                if (scale > 0.0f && scale != 1.0f)
                    launch_scale_inplace(q, rk.d_exp_wts, size_t(M) * cfg.expert_used_count, scale);
                float* dst_moe = (tp == 1) ? rk.d_x : rk.d_partial;
                leaf.end();
                launch_routed_ffn(r, lw, dst_moe, M);

                // The in-order rank queue has consumed any IQ12 residual temporary
                // before shared down reuses d_shexp_out. TP sums the gated partials.
                if (lw.has_shexp) {
                    const int sff = lw.shexp_ff_local;
                    DensePfSplit split;   // new here: the router and launch_routed_ffn() have used the scratch
                    leaf.next("moe_shexp_gu");
                    if (lw.fused_shexp_gu) {
                        if (!launch_dense_pf_team(q, split, {{lw.w_gate_shexp, rk.d_gate, 2 * sff}}, rk.d_norm, cfg.n_embd, M))
                            launch_dense_gemm(q, lw.w_gate_shexp, rk.d_norm, rk.d_gate, 2 * sff, cfg.n_embd, M);
                        launch_swiglu(q, rk.d_gate, nullptr, rk.d_act, M, sff, /*fused_gate_up=*/true);
                    } else {
                        launch_prism_gemm(q, rk, lw.w_gate_shexp, rk.d_norm, rk.d_gate, sff, cfg.n_embd, M);
                        launch_prism_gemm(q, rk, lw.w_up_shexp, rk.d_norm, rk.d_up, sff, cfg.n_embd, M, nullptr, false, false,
                                          can_reuse_xmx_split(lw.w_gate_shexp, sff, lw.w_up_shexp, sff, cfg.n_embd, M));
                        launch_swiglu(q, rk.d_gate, rk.d_up, rk.d_act, M, sff, /*fused_gate_up=*/false);
                    }
                    leaf.next("moe_shexp_down");
                    if (!launch_dense_pf_team(q, split, {{lw.w_down_shexp, rk.d_shexp_out, cfg.n_embd}}, rk.d_act, sff, M))
                        launch_prism_gemm(q, rk, lw.w_down_shexp, rk.d_act, rk.d_shexp_out, cfg.n_embd, sff, M);
                    leaf.next("moe_shexp_gate");
                    if (lw.w_gate_inp_shexp)
                        launch_add_sigmoid_gated_shexp(q, rk.d_norm, lw.w_gate_inp_shexp, rk.d_shexp_out, dst_moe, M, cfg.n_embd);
                    else
                        launch_add_inplace(q, dst_moe, rk.d_shexp_out, x_elems);
                }
            } else if (lw.fused_gu) {
                launch_dense_gemm(q, lw.wgu, rk.d_norm, rk.d_gate, 2 * ff_local, cfg.n_embd, M);
                // One weight, but SwiGLU is its own launch: the deltas go into the two halves of the [gate; up] rows.
                add_lora(q, lw.lora_ids.gate, rk.d_norm, rk.d_gate, M, 2 * ff_local);
                add_lora(q, lw.lora_ids.up, rk.d_norm, rk.d_gate, M, 2 * ff_local, ff_local);
                launch_swiglu(q, rk.d_gate, nullptr, rk.d_act, M, ff_local, /*fused_gate_up=*/true);
                if (tp == 1) launch_dense_gemm(q, lw.wdown, rk.d_act, rk.d_x,       cfg.n_embd, ff_local, M, nullptr, true);
                else         launch_dense_gemm(q, lw.wdown, rk.d_act, rk.d_partial, cfg.n_embd, ff_local, M, nullptr, false);
            } else {
                // The PTQ1 pair applies SwiGLU inside its kernel: an adapter on either projection needs the separate launches.
                if (lw.lora_ids.gate >= 0 || lw.lora_ids.up >= 0 || !launch_ptq1_gate_up_swiglu(q, rk, lw, M)) {
                    launch_prism_gemm(q, rk, lw.wgate, rk.d_norm, rk.d_gate, ff_local, cfg.n_embd, M);
                    launch_prism_gemm(q, rk, lw.wup,   rk.d_norm, rk.d_up,   ff_local, cfg.n_embd, M);
                    add_lora(q, lw.lora_ids.gate, rk.d_norm, rk.d_gate, M);
                    add_lora(q, lw.lora_ids.up, rk.d_norm, rk.d_up, M);
                    launch_swiglu(q, rk.d_gate, rk.d_up, rk.d_act, M, ff_local, false);
                }
                if (tp == 1) launch_prism_gemm(q, rk, lw.wdown, rk.d_act, rk.d_x,       cfg.n_embd, ff_local, M, nullptr, true);
                else         launch_prism_gemm(q, rk, lw.wdown, rk.d_act, rk.d_partial, cfg.n_embd, ff_local, M, nullptr, false);
            }
            if (!lw.is_moe) add_lora(q, lw.lora_ids.down, rk.d_act, rk.d_x, M);
        };

        // Rank r's side of one TP collective: d_x += sum over ranks of d_partial, every element summed in the same
        // pairwise order on both paths (P2P: tp_p2p_tree_sum on the GPU; host: reduce_sum_f32_2 / _4), so the P2P
        // path is 0-ULP against B70_TP_P2P=0. Called by all ranks together inside run_parallel.
        const bool p2p = tp > 1 && tp_p2p_on && x_elems <= allreduce.p2p_cap;
        const bool can_custom_p2p = p2p && (tp == 2 || tp == 4);
        const bool use_fused_norm = can_custom_p2p && fuse_p2p_norm_;
        const bool use_fused_add  = can_custom_p2p && !use_fused_norm && fuse_p2p_add_;
        auto allreduce_rank = [&](int r, const float* next_norm_w) {
            auto& q = devs[r].q;
            auto& rk = ranks[r];
            if (use_fused_norm || use_fused_add) {
                allreduce.allreduce_p2p_rank_custom(
                    r, q, rk.p2p_partial.phase, x_elems, []() noexcept {},
                    [&](const float* const* peers, float*) {
                        if (use_fused_norm && next_norm_w)
                            return launch_qwen35_p2p_add_rmsnorm(q, tp, peers, rk.d_x, next_norm_w, rk.d_norm,
                                                                M, cfg.n_embd, cfg.rms_eps);
                        return launch_qwen35_p2p_add(q, tp, peers, rk.d_x, M, cfg.n_embd);
                    }, nullptr, nullptr, TPAllReduce::DIAG_OTHER, /*allow_bf16=*/false);
                // The next producer still needs the opposite phase while peers finish reading this one.
                rk.p2p_partial.flip();
                rk.d_partial = rk.p2p_partial.cur();
                return;
            }
            if (p2p) {
                float* out = allreduce.allreduce_p2p_rank(r, q, rk.p2p_partial.phase, x_elems, []() noexcept {},
                                                          nullptr, nullptr, TPAllReduce::DIAG_OTHER, /*allow_bf16=*/false);
                rk.p2p_partial.flip();
                rk.d_partial = rk.p2p_partial.cur();
                if (out != rk.d_partial) throw std::logic_error("Qwen35: P2P allreduce output is not the flipped partial buffer");
            } else {
                allreduce.sum_overwrite_rank(r, q, rk.d_partial, x_elems);
            }
            launch_add_inplace(q, rk.d_x, rk.d_partial, x_elems);
        };

        ProfAccum* const pr = active_prof_;
        // GDN and MoE halves record their own gdn_* / moe_* spans: an outer span would count the same time twice.
        auto attn_prof = [&](ProfAccum* a, int l) { return ranks[0].layers[l].is_recurrent ? nullptr : a; };
        auto ffn_prof  = [&](ProfAccum* a, int l) { return ranks[0].layers[l].is_moe ? nullptr : a; };

        if (tp == 1) {
            for (int l = 0; l < n_trunk; ++l) {
                {
                    Qwen35ProfSpan ps(devs[0].q, attn_prof(pr, l), "attn");
                    attn_half(0, l);
                }
                Qwen35ProfSpan ps(devs[0].q, ffn_prof(pr, l), "ffn");
                ffn_half(0, l);
            }
            if (mrope_planned) mrope_ = mrope_next;
            return pic_clean;
        }

        // TP > 1: the whole trunk in ONE run_parallel (2 * n_trunk collectives without a host dispatch each). Verify
        // mode is thread-local, so each worker re-enters the caller's VerifyScope (same kernels as the TP = 1 path).
        const bool verify = ::b70::detail::verify_mode_flag();
        allreduce.run_parallel([&](int r) {
            ::b70::VerifyScope vs(verify);
            ProfAccum* const rpr = (r == 0) ? pr : nullptr;   // ProfAccum is single-threaded: rank 0 records
            auto& q = devs[r].q;
            for (int l = 0; l < n_trunk; ++l) {
                {
                    Qwen35ProfSpan ps(q, attn_prof(rpr, l), "attn");
                    attn_half(r, l, use_fused_norm && l > 0);
                }
                {
                    Qwen35ProfSpan ps(q, rpr, "tp_allreduce");
                    allreduce_rank(r, use_fused_norm ? ranks[r].layers[l].ffn_norm : nullptr);
                }
                {
                    Qwen35ProfSpan ps(q, ffn_prof(rpr, l), "ffn");
                    ffn_half(r, l, use_fused_norm);
                }
                Qwen35ProfSpan ps(q, rpr, "tp_allreduce");
                const float* next_attn_norm = (use_fused_norm && l + 1 < n_trunk)
                    ? ranks[r].layers[l + 1].attn_norm : nullptr;
                allreduce_rank(r, next_attn_norm);
            }
        });
        if (mrope_planned) mrope_ = mrope_next;
        return pic_clean;
    }

    // ---- Wave-12C: official Qwen3.5 / 3.8 nextn MTP drafting (qwen35_mtp.hpp). One sequence. The drafter runs on
    // rank 0 with the target's tok_embd + lm_head (rank 0's vocab shard when lm_shard); verify runs the trunk on
    // up to 1 + k rows under VerifyScope with DC-GDN (Wave-13B, see run_trunk), so rejecting drafts leaves the recurrent
    // state of the last committed row exactly. Full-attention K/V rows past cur_pos are simply stale.
    void attach_mtp(const std::string& path, int k) {
        GGUFFile src(path, GGUFFile::SingleFileOnly{});
        attach_mtp_source(src, path, k);
    }

    void attach_embedded_mtp(const GGUFFile& src, int k) {
        attach_mtp_source(src, src.file.path, k);
    }

    void attach_mtp_source(const GGUFFile& src, const std::string& label, int k) {
        if (k < 0 || k > Qwen35Mtp::MAX_DRAFT)
            throw std::invalid_argument("Qwen35 MTP: draft depth must be 0..4 (got " + std::to_string(k) + ")");
        for (auto& d : devs)
            if (!d.q.is_in_order()) throw std::runtime_error("Qwen35 MTP needs in-order queues");
        Qwen35MtpTargetInfo ti;
        ti.n_embd = cfg.n_embd; ti.n_ff = cfg.n_ff; ti.n_heads = cfg.n_heads; ti.n_kv_heads = cfg.n_kv_heads;
        ti.head_dim = cfg.head_dim; ti.rope_dim = cfg.rope_dim; ti.vocab = cfg.vocab_size; ti.max_ctx = max_ctx;
        ti.n_trunk = n_trunk; ti.rope_theta = cfg.rope_theta; ti.rms_eps = cfg.rms_eps;
        ti.lm_head_type = ranks[0].lm_head.type;
        ti.lm_head_rows = v_local;
        ti.prism_inverse_embedding = prism_inverse_embedding;
        ti.prism_explicit_signs = !prism_sign_host.empty();
        ti.prism_block_size = prism_block_size;
        if (prism_inverse_embedding && ti.prism_explicit_signs) {
            if (!ranks[0].prism_signs.count(cfg.n_embd))
                throw std::invalid_argument("Qwen35 MTP: missing rank 0 Prism signs for inverse token embedding");
            ti.prism_embd_signs = ranks[0].prism_signs.at(cfg.n_embd);
        }
        auto width = [](uint64_t dim) {
            if (dim == 0 || dim > std::numeric_limits<int>::max() / 2)
                throw std::invalid_argument("Qwen35 MTP: invalid routed nextn dimension");
            return static_cast<int>(dim);
        };
        const std::string pre = "blk." + std::to_string(n_trunk) + ".";
        if (const auto* router = src.find(pre + "ffn_gate_inp.weight")) {
            ti.is_moe = true;
            const auto* shared = src.find(pre + "ffn_gate_shexp.weight");
            ti.shexp_ff = shared ? width(shared->ne[1]) : 0;
            if (!src.cfg.arch.empty()) {
                ti.expert_count = src.cfg.expert_count;
                ti.expert_used_count = src.cfg.expert_used_count;
                ti.expert_ff_len = src.cfg.expert_ff_len;
                ti.expert_weights_scale = src.cfg.expert_weights_scale;
            } else {
                // A standalone nextn file has no finalized model config. The banks
                // give its widths; top-k and routing scale may live only on the target.
                ti.expert_count = width(router->ne[1]);
                ti.expert_ff_len = width(src.require(pre + "ffn_down_exps.weight").ne[0]);
                const auto arch = src.meta_s.find("general.architecture");
                const auto prefix = (arch == src.meta_s.end() ? cfg.arch : arch->second) + ".";
                const auto top = src.meta_i.find(prefix + "expert_used_count");
                ti.expert_used_count = top == src.meta_i.end() ? cfg.expert_used_count : width(top->second);
                const auto scale = src.meta_f.find(prefix + "expert_weights_scale");
                ti.expert_weights_scale = scale == src.meta_f.end() ? cfg.expert_weights_scale : static_cast<float>(scale->second);
            }
        } else if (has_moe) {
            const auto& gate = src.require(pre + "ffn_gate.weight");
            if (!q35_match_dims(gate, 2) || !gate.ne[1] || gate.ne[1] > std::numeric_limits<int>::max() / 2)
                throw std::invalid_argument("Qwen35 MTP: invalid dense nextn gate shape");
            ti.n_ff = static_cast<int>(gate.ne[1]);
        }
        std::vector<size_t> prev_allocs(devs.size()), prev_vram(devs.size());
        for (size_t r = 0; r < devs.size(); ++r) {
            prev_allocs[r] = devs[r].allocs.size();
            prev_vram[r] = devs[r].total_vram_bytes;
        }
        const int prev_n_rec = n_rec_;
        const size_t VR = static_cast<size_t>(Qwen35Mtp::MAX_DRAFT + 1);
        std::unique_ptr<Qwen35Mtp> drafter;
        if (paged_kv() && (cur_pos != 0 || mtp_))
            throw std::logic_error("Qwen35 VMM drafter attachment requires a fresh graph");
        try {
            sycl::half *k_va = nullptr, *v_va = nullptr;
#if defined(B70_HAS_L0_BCS_INTEROP)
            if (paged_kv()) {
                // Unsharded even at TP2 and when speculation is temporarily disabled.
                const size_t row = size_t(ti.n_kv_heads) * ti.head_dim * sizeof(sycl::half);
                kv_growth_.add(0, 2, row, max_ctx, devs[0]);
                auto& pool = kv_growth_.pool(tp);
                k_va = static_cast<sycl::half*>(pool.slot_ptr(0));
                v_va = static_cast<sycl::half*>(pool.slot_ptr(1));
            }
#endif
            drafter = std::make_unique<Qwen35Mtp>(devs[0], src, ti, k_va, v_va);
            d_vnorm = devs[0].alloc_dev<float>(static_cast<size_t>(MAX_PREFILL_CHUNK) * cfg.n_embd);
            d_vlogits = devs[0].alloc_dev<float>(VR * static_cast<size_t>(v_local));
            d_vids = devs[0].alloc_dev<int32_t>(Qwen35Mtp::MAX_DRAFT + 1);
            if (lm_shard) {
                for (int r = 0; r < tp; ++r) {
                    auto& rk = ranks[r];
                    rk.d_vnorm = (r == 0) ? d_vnorm : devs[r].alloc_dev<float>(VR * static_cast<size_t>(cfg.n_embd));
                    rk.d_vlogits = (r == 0) ? d_vlogits : devs[r].alloc_dev<float>(VR * static_cast<size_t>(v_local));
                }
            }
            // DC-GDN: one state copy + the verify input rows per GDN layer (replaces k per-row state slabs).
            if (!dc_ready_) n_rec_ = 0;
            for (int r = 0; r < tp && !dc_ready_; ++r) {
                for (auto& lw : ranks[r].layers) {
                    if (!lw.is_recurrent) continue;
                    if (r == 0) ++n_rec_;
                    lw.conv_alt = devs[r].alloc_dev<float>(gdn_conv_elems());
                    lw.ssm_alt  = devs[r].alloc_dev<float>(gdn_ssm_elems());
                    lw.rp_qkv   = devs[r].alloc_dev<float>(VR * static_cast<size_t>(conv_dim_loc));
                    lw.rp_g     = devs[r].alloc_dev<float>(VR * static_cast<size_t>(hv_local));
                    lw.rp_beta  = devs[r].alloc_dev<float>(VR * static_cast<size_t>(hv_local));
                }
            }
            for (auto& d : devs) d.q.wait_and_throw();
            constexpr size_t reserve = size_t{512} << 20;
            for (const auto& d : devs) {
                if (!d.dev.has(sycl::aspect::ext_intel_free_memory) ||
                    d.effective_free_mem(kv_physical_bytes(int(&d - devs.data()))) < reserve)
                    throw std::runtime_error("Qwen35 MTP: less than 512 MiB free on card " + std::to_string(d.card_idx));
            }
        } catch (...) {
            drafter.reset();
#if defined(B70_HAS_L0_BCS_INTEROP)
            if (kv_growth_.count() > size_t(tp)) kv_growth_.undo_add();
#endif
            d_vnorm = nullptr; d_vlogits = nullptr; d_vids = nullptr;
            n_rec_ = prev_n_rec;
            for (size_t r = 0; r < devs.size(); ++r) {
                auto& dr = devs[r];
                try { dr.q.wait(); } catch (...) {}
                ranks[r].d_vnorm = nullptr;
                ranks[r].d_vlogits = nullptr;
                if (!dc_ready_) {
                    for (auto& lw : ranks[r].layers) {
                        lw.conv_alt = nullptr; lw.ssm_alt = nullptr;
                        lw.rp_qkv = nullptr; lw.rp_g = nullptr; lw.rp_beta = nullptr;
                    }
                }
                while (dr.allocs.size() > prev_allocs[r]) {
                    sycl::free(dr.allocs.back(), dr.ctx);
                    dr.allocs.pop_back();
                }
                dr.total_vram_bytes = prev_vram[r];
            }
            throw;
        }
        mtp_ = std::move(drafter);
        prefill_chunk_ = MAX_PREFILL_CHUNK;   // d_vnorm holds this many rows; the trunk scratch may keep more
        log_kv("attach");
        dc_ready_ = true;
        mtp_k_ = k;
        mtp_h_valid_ = false;
        std::fprintf(stderr, "[Qwen35] spec=qwen35-mtp(k=%d) drafter=%s (blk.%d nextn, reuses target tok_embd + lm_head; "
                             "%s; drafter %.0f MiB, DC-GDN %d layers x %.1f MiB per card, VRAM total %.2f GiB)\n",
                     mtp_k_, label.c_str(), n_trunk, mtp_->layout_summary().c_str(),
                     static_cast<double>(mtp_->vram_bytes) / (1024.0 * 1024.0), n_rec_,
                     static_cast<double>(gdn_conv_bytes() + gdn_ssm_bytes() +
                                         VR * (static_cast<size_t>(conv_dim_loc) + 2u * static_cast<size_t>(hv_local)) * sizeof(float)) /
                         (1024.0 * 1024.0),
                     static_cast<double>(total_vram_bytes()) / (1024.0 * 1024.0 * 1024.0));
    }
    // Wave-15I: M-RoPE offset (rope position - sequence index) of the next text row: MropePlanner::delta(), after the
    // picture run that text row would close. 0 without a picture since reset() or with B70_QWEN35_MROPE=0.
    int mtp_text_rope_delta() const {
        if (!mrope_on_ || mrope_.idle()) return 0;
        if (!mrope_.run_open()) return mrope_.delta();
        q35_vision::MropePlanner probe = mrope_;
        std::vector<int32_t> pos;
        int pos0 = 0;
        const int32_t text_id = 0;
        probe.plan(0, 1, &text_id, [](int) -> const q35_vision::MropePicture* { return nullptr; }, pos, pos0);
        return probe.delta();
    }
    // Scalar offsets from the target's planner, including changes between adjacent picture runs.
    // Text-only chunks use one uniform committed offset.
    const int32_t* mtp_rope_delta_rows(int M, bool has_picture) {
        if (!mrope_on_ || (!has_picture && mrope_.delta() == 0)) return nullptr;
        if (!has_picture)
            mtp_row_delta_.assign(static_cast<size_t>(M), mrope_.delta());
        else if (mtp_row_delta_.size() != static_cast<size_t>(M))
            throw std::logic_error("Qwen35: M-RoPE offsets missing for the drafter");
        for (const int32_t d : mtp_row_delta_)
            if (d != 0) return mtp_row_delta_.data();
        return nullptr;
    }

    bool supports_mtp() const override { return mtp_ && mtp_k_ > 0; }
    int mtp_draft_count() const override { return mtp_ ? mtp_k_ : 0; }
    void set_spec_stats(bool on) override { spec_stats_ = on; }
    void reset_mtp_adaptation() {
        mtp_ewma_acc_ = 0.65;
        mtp_probe_cd_ = 0;
    }

    bool set_runtime_option(const std::string& key, int val) override {
        if (key == "mtp_adaptive" && (val == 0 || val == 1)) {
            mtp_adaptive_ = val != 0;
            return true;
        }
        // DC-GDN buffers hold MAX_DRAFT + 1 rows, so any depth 0 .. MAX_DRAFT is valid after attach.
        if ((key == "mtp" || key == "spec") && mtp_ && dc_ready_ && val >= 0 && val <= Qwen35Mtp::MAX_DRAFT) {
            if (mtp_k_ != val) reset_mtp_adaptation();
            mtp_k_ = val;
            return true;
        }
        // A new slice cache session drops the entries of the one before it. Session 0 is never cached.
        if (key == "slice_cache_session" && minicpmo_vision_ && val >= 0) {
            if (uint64_t(val) != active_slice_cache_session_id_) {
                if (active_slice_cache_session_id_ != 0)
                    minicpmo_vision_->invalidate_slice_cache_session(active_slice_cache_session_id_);
                active_slice_cache_session_id_ = uint64_t(val);
            }
            return true;
        }
        if (key == "slice_cache_clear" && minicpmo_vision_ && val == 1) {
            minicpmo_vision_->clear_slice_cache();
            return true;
        }
        return false;
    }

    // Embedded and external nextn both run on rank 0. Even with a sharded target,
    // draft_vocab is clamped to rank 0's prefix, so each draft argmax is complete here.
    void draft_with_graph_head(sycl::queue& q, RankState& rk, int32_t* tokens, int pos, int k, int rope_delta) {
        auto& mtp = *mtp_;
        if (gpu_mtp_) q.fill(d_vids, tokens[0], 1);
        q.memcpy(mtp.d_hin, mtp.d_h, static_cast<size_t>(cfg.n_embd) * sizeof(float));
        for (int i = 0; i < k; ++i) {
            if (!gpu_mtp_) q.fill(mtp.d_tok, tokens[i], 1);
            mtp.lookup_tok_embd(q, rk.tok_embd, 1, gpu_mtp_ ? d_vids + i : mtp.d_tok);
            mtp.run_block(q, mtp.d_hin, 1, pos + i, rope_delta);
            launch_rmsnorm(q, mtp.d_x, mtp.head_norm, mtp.d_hin, 1, cfg.n_embd, cfg.rms_eps);
            // Each draft overwrites d_hin at the same address.
            invalidate_rotation(rk);
            launch_prism_gemm(q, rk, rk.lm_head, mtp.d_hin, mtp.d_logits, mtp.draft_vocab, cfg.n_embd, 1);
            invalidate_rotation(rk);
            launch_argmax(q, mtp.d_logits, mtp.draft_vocab, gpu_mtp_ ? d_vids + i + 1 : mtp.d_argmax);
            if (!gpu_mtp_) {
                q.memcpy(tokens + i + 1, mtp.d_argmax, sizeof(int32_t));
                q.wait_and_throw();
            }
        }
        if (gpu_mtp_) {
            // The in-order queue has consumed every draft ID before verification reuses d_vids.
            q.memcpy(tokens + 1, d_vids + 1, static_cast<size_t>(k) * sizeof(int32_t));
            q.wait_and_throw();
        }
    }

    // One speculative step: cur_tok + k greedy drafts at cur_pos, commit the target's own tokens.
    // Each verify row uses the same position, history and optional JSON mask as serial decode.
    void decode_step_mtp(int32_t cur_tok, int max_new, std::vector<int32_t>& out_tokens, int* out_drafted = nullptr,
                         int* out_accepted = nullptr, const std::vector<int32_t>* stop_ids = nullptr) override {
        require_valid_weight_layout();
        if (out_drafted) *out_drafted = 0;
        if (out_accepted) *out_accepted = 0;
        out_tokens.clear();
        if (max_new <= 0 || (json_engine_ && json_engine_->stopped())) return;
        const int P = cur_pos;
        const auto next = draft_plan(max_new);
        const int k = next.k;
        // The drafter writes k rows before stop truncation. Full acceptance
        // resyncs one more. Never publish the adaptive probe until admission.
        prepare_kv_append(1, max_new);
        mtp_probe_cd_ = next.cooldown;
        if (k == 0) {
            out_tokens.assign(1, forward_chunk(&cur_tok, 1, true));
            if (mtp_) { ++mtp_req_steps_; ++mtp_req_tokens_; }
            return;
        }
        validate_token_ids(&cur_tok, 1, cfg.vocab_size);
        ProfStep prof_step(this, prof_decode_, 1);
        auto& q0 = devs[0].q;
        auto& r0 = ranks[0];
        int32_t toks[Qwen35Mtp::MAX_DRAFT + 1];
        toks[0] = cur_tok;
        // Wave-15I: rows P .. P + k are text, so the drafter rotates them at the target's text offset (0 without a
        // picture since reset: the same launches as before).
        const int mrope_delta = mtp_text_rope_delta();
        {
            Qwen35ProfSpan ps(q0, active_prof_, "mtp_draft");
            if (gpu_mtp_ || prism_active || ptq10::is_prism_quant(r0.lm_head.type) || r0.lm_head.dense_dpas_repacked ||
                (r0.lm_head.type == GGML_Q8_0_P && q8p_dpas_active()))
                draft_with_graph_head(q0, r0, toks, P, k, mrope_delta);
            else
                mtp_->draft(q0, r0.tok_embd, r0.lm_head, cur_tok, P, k, toks + 1, mrope_delta);
        }
        std::optional<JsonVerifyPlan> plan;
        // A stop at toks[j] is predicted by target row j-1. Verify that prediction,
        // but never feed the stop or its speculative suffix into the target.
        const auto is_stop = [&](int32_t id) {
            if (!stop_ids) return id == cfg.eos_id || id == cfg.eot_id;
            return std::find(stop_ids->begin(), stop_ids->end(), id) != stop_ids->end();
        };
        int M = 1;
        while (M <= k && !is_stop(toks[M])) ++M;
        {
            ::b70::VerifyScope vs;
            // Both drafters have written row P. Even a rejected first draft needs
            // target row zero and the usual #261 resync of the committed prefix.
            if (json_active()) {
                plan.emplace(json_verify_plan(toks, M));
                M = plan->rows();
                if (!M) return;
            }
            run_trunk(toks, M, true);
            Qwen35ProfSpan ps(q0, active_prof_, "mtp_verify");   // full vocabulary for every retained row
            if (lm_shard) {
                for (int r = 0; r < tp; ++r) {
                    auto& rk = ranks[r];
                    launch_rmsnorm(devs[r].q, rk.d_x, rk.output_norm, rk.d_vnorm, M, cfg.n_embd, cfg.rms_eps);
                    launch_dense_gemm(devs[r].q, rk.lm_head, rk.d_vnorm, rk.d_vlogits, v_local, cfg.n_embd, M);
                }
            } else {
                launch_rmsnorm(q0, r0.d_x, r0.output_norm, d_vnorm, M, cfg.n_embd, cfg.rms_eps);
                invalidate_rotation(r0);
                launch_prism_gemm(q0, r0, r0.lm_head, d_vnorm, d_vlogits, cfg.vocab_size, cfg.n_embd, M);
                invalidate_rotation(r0);
            }
        }
        Qwen35ProfSpan pick_span(q0, active_prof_, "mtp_verify");
        int32_t tgt[Qwen35Mtp::MAX_DRAFT + 1];
        if (logits_selection_active()) {
            sample_logits(P, M, tgt, toks + 1, plan ? &*plan : nullptr);
        } else if (lm_shard) {
            sharded_argmax(true, M, tgt);
        } else {
            launch_argmax_batched(q0, d_vlogits, M, cfg.vocab_size, d_vids);
            q0.memcpy(tgt, d_vids, sizeof(int32_t) * static_cast<size_t>(M));
            wait_unsharded_argmax(q0);
        }
        pick_span.end();
        int acc = 0;
        while (acc + 1 < M && toks[1 + acc] == tgt[acc]) ++acc;
        if (mtp_adaptive_) {
            if (k == 1 && mtp_ewma_acc_ < 0.25 && acc == 1) {
                mtp_ewma_acc_ = 0.45;
                mtp_probe_cd_ = 0;
            } else {
                const double step_rate = static_cast<double>(acc) / static_cast<double>(k);
                mtp_ewma_acc_ = 0.80 * mtp_ewma_acc_ + 0.20 * step_rate;
            }
        }
        // All matched ancestors are non-stop by construction. Only the final
        // target pick can be a stop, including when it differs from the draft.
        const int commit = acc + 1;
        if (json_active()) {
            for (int j = 0; j < commit; ++j) if (tgt[j] < 0) throw sampler::JsonDeadEnd();
        }
        out_tokens.assign(tgt, tgt + commit);
        {
            // DC-GDN commit. Full accept: the *_alt buffers hold the state after all M rows -> swap pointers (0 bytes).
            // Partial accept: conv_state / ssm_state still hold the pre-verify state -> replay rows [0, commit) with
            // the saved QKV, g and beta rows. Replay needs only the resulting conv and SSM states.
            Qwen35ProfSpan ps(q0, active_prof_, "mtp_gdn_commit");
            for (int r = 0; r < tp; ++r) {
                for (auto& lw : ranks[r].layers) {
                    if (!lw.is_recurrent) continue;
                    if (commit == M) {
                        std::swap(lw.conv_state, lw.conv_alt);
                        std::swap(lw.ssm_state, lw.ssm_alt);
                        continue;
                    }
                    run_gdn(r, lw, lw.rp_qkv, commit, GdnPass::Replay);
                }
            }
        }
        cur_pos = P + commit;
        mtp_h_valid_ = false;
        hc.on_tokens(1, toks, commit);
        // Drafter K/V rows [P + 1, P + commit) from the target's own rows (overwrites the speculative draft rows; row
        // P was already written by draft() from the same (cur_tok, d_h) pair, so it is not recomputed).
        {
            Qwen35ProfSpan ps(q0, active_prof_, "mtp_resync");
            mtp_->resync_after_draft(q0, r0.tok_embd, toks, d_vnorm, commit, P, mrope_delta);
        }
        for (int r = 1; r < tp; ++r) devs[r].q.wait_and_throw();
        mtp_h_valid_ = true;
        log_kv("accept"); // only cur_pos is live, including on rejection
        prof_step.tokens = commit;
        if (out_drafted) *out_drafted = k;
        if (out_accepted) *out_accepted = commit - 1;
        ++mtp_req_steps_;
        mtp_req_drafted_ += k;
        mtp_req_accepted_ += commit - 1;
        mtp_req_tokens_ += commit;
    }

    // ---- Wave-14B pictures (qwen35_vision.hpp): the Qwen3-VL image encoder on rank 0's card. A picture's rows are fed
    // as a fresh contiguous range of ids where the picture goes in the prompt (serve `I`, reply
    // "@@IMG <key> <rows> <first id> <seconds>[ cached]", the Inkling2Graph contract). The rows (projection_dim =
    // n_embd floats each) replace token embeddings on every TP rank. Rank zero keeps recently used images in a
    // device slab. Peers use a pageable shadow, materialized on first use. Wave-15G:
    // picture rows rotate with native 3D M-RoPE (q35_vision::MropePlanner: (t, h, w) = base + grid coordinates, the
    // text after a picture at base + max extent, decode at cur_pos + delta); B70_QWEN35_MROPE=0, or a GGUF without
    // usable rope.dimension_sections, keeps the Phase-1 1D sequential positions. Registered pictures survive reset() and
    // finish_request(). B70_VISION_DEV_MB bounds the device slab. B70_QWEN35_VISION_HOST_MB bounds pageable
    // fallback and peer shadows. Both default to 256 MiB. Reusing a key for different content is refused.
    // Wave-75M4A2: MiniCPM-o 5.5 pictures (a "minicpmo5" projector) and audio (attach_audio, serve `A`) take ids from the
    // same range. Audio rows stay in pageable host memory, and so do the pictures' without a slab. Both rotate at the 1D
    // sequential positions unless set_canvas_mrope(true) turned Canvas M-RoPE on. Audio keys
    // are separate from picture keys, and B70_QWEN35_VISION_HOST_MB bounds the audio rows on their own.
    // Wave-75M5L: on one card MiniCPM-o pictures are encoded straight into a slab (B70_VISION_DEV_MB, default 128, 0 = off).
    static constexpr int32_t picture_id0 = int32_t(1) << 30;
    static constexpr uint32_t picture_span = (uint32_t(1) << 30) - 1;
    size_t parse_host_mb_cap() const {
        size_t cap = picture_host_cap_;
        const char* mb = std::getenv("B70_QWEN35_VISION_HOST_MB");
        if (mb && *mb) {
            char* end = nullptr;
            const long v = std::strtol(mb, &end, 10);
            if (!end || *end != '\0' || v < 16 || v > 65536)
                throw std::invalid_argument("B70_QWEN35_VISION_HOST_MB must be 16..65536");
            cap = size_t(v) << 20;
        }
        return cap;
    }
    void attach_vision(const std::string& mmproj) {
        if (vision_ || minicpmo_vision_) throw std::logic_error("Qwen35Graph: an image encoder is attached already");
        if (prism_active || ptq10::is_prism_quant(ranks[0].tok_embd.type))
            throw std::runtime_error("Qwen35Graph: --vision is not supported with a Prism model");
        const size_t cap = parse_host_mb_cap();
        const bool minicpmo = is_minicpmo_projector(mmproj);
        const int device_mb = env_int("B70_VISION_DEV_MB", minicpmo ? 128 : 256);
        if (device_mb < 0 || device_mb > 65536) throw std::invalid_argument("B70_VISION_DEV_MB must be 0..65536");
        if (minicpmo) {
            attach_minicpmo_vision(mmproj);
            picture_host_cap_ = cap;
            reserve_minicpmo_slab(size_t(device_mb) << 20);
            return;
        }
        // Wave-15G: interleaved M-RoPE (llama.cpp LLAMA_ROPE_TYPE_IMROPE for qwen35 / qwen35moe) from the GGUF's
        // <arch>.rope.dimension_sections; anything unusable falls back to the Phase-1 1D positions.
        q35_vision::MropeLayout lay;
        lay.interleaved = true;
        for (size_t a = 0; a < cfg.rope_sections.size() && a < size_t(q35_vision::MROPE_AXES); ++a)
            lay.s[a] = cfg.rope_sections[a];
        std::string why = cfg.rope_sections.empty() ? std::string("no rope.dimension_sections") : lay.check(cfg.rope_dim);
        for (size_t a = q35_vision::MROPE_AXES; a < cfg.rope_sections.size() && why.empty(); ++a)
            if (cfg.rope_sections[a] != 0) why = "more than 4 sections";
        const bool mrope_req = env_flag("B70_QWEN35_MROPE", true);
        const bool want_mrope = mrope_req && why.empty();
        std::vector<size_t> prev_allocs(devs.size()), prev_vram(devs.size());
        for (size_t r = 0; r < devs.size(); ++r) {
            if (!devs[r].q.is_in_order()) throw std::invalid_argument("Qwen35Graph vision requires in-order queues");
            prev_allocs[r] = devs[r].allocs.size();
            prev_vram[r] = devs[r].total_vram_bytes;
        }
        auto& d = devs[0];
        try {
            vision_ = std::make_unique<q35_vision::Encoder>(mmproj, d, cfg.n_embd);
            if (want_mrope)
                for (int r = 0; r < tp; ++r) {
                    ranks[r].d_mrope_pos = devs[r].alloc_dev<int32_t>(size_t(q35_vision::MROPE_AXES) * prefill_chunk_);
                    if (env_flag("B70_QWEN35_MROPE_TABLE", true))
                        ranks[r].d_mrope_cs_sn = devs[r].alloc_dev<sycl::float2>(size_t(prefill_chunk_) * (cfg.rope_dim / 2));
                }
            if (device_mb && d.dev.has(sycl::aspect::ext_intel_free_memory)) {
                const size_t free = d.effective_free_mem(kv_physical_bytes(0));
                const size_t reserve = size_t(512) << 20;
                const size_t limit = d.vram_limit();
                picture_slab_count_ = std::min({size_t(device_mb) << 20, free - std::min(free, reserve),
                                                limit - std::min(limit, d.total_vram_bytes)}) / sizeof(float);
                if (picture_slab_count_) {
                    // This allocation is optional. Fragmentation can leave less contiguous space than the free total.
                    d.reserve_alloc_slots(1);
                    try {
                        picture_slab_ = sycl::malloc_device<float>(picture_slab_count_, d.q);
                    } catch (const sycl::exception& ex) {
                        if (ex.code() != sycl::errc::memory_allocation) throw;
                    }
                    if (picture_slab_) {
                        d.allocs.push_back(picture_slab_);
                        d.total_vram_bytes += picture_slab_count_ * sizeof(float);
                    } else picture_slab_count_ = 0;
                }
            }
            d.q.wait_and_throw();
            vision_path_ = mmproj;
        } catch (...) {
            vision_.reset();
            picture_slab_ = nullptr;
            picture_slab_count_ = 0;
            for (size_t r = 0; r < devs.size(); ++r) {
                auto& dr = devs[r];
                try { dr.q.wait(); } catch (...) {}
                ranks[r].d_mrope_pos = nullptr;
                ranks[r].d_mrope_cs_sn = nullptr;
                while (dr.allocs.size() > prev_allocs[r]) {
                    sycl::free(dr.allocs.back(), dr.ctx);
                    dr.allocs.pop_back();
                }
                dr.total_vram_bytes = prev_vram[r];
            }
            throw;
        }
        picture_host_cap_ = cap;
        mrope_layout_ = lay;
        mrope_on_ = want_mrope;
        mrope_.reset();
        if (mrope_on_)
            std::fprintf(stderr, "[Qwen35] picture rows: native 3D M-RoPE (%s sections [%d, %d, %d, %d], rope_dim %d; "
                                 "B70_QWEN35_MROPE=0 = Phase-1 1D positions)\n",
                         lay.interleaved ? "interleaved" : "contiguous", lay.s[0], lay.s[1], lay.s[2], lay.s[3], cfg.rope_dim);
        else
            std::fprintf(stderr, "[Qwen35] picture rows: Phase-1 1D positions (%s)\n",
                         mrope_req ? why.c_str() : "B70_QWEN35_MROPE=0");
    }
    void attach_audio(const std::string& gguf_path) {
        if (minicpmo_audio_) throw std::logic_error("Qwen35Graph: an audio encoder is attached already");
        if (prism_active || ptq10::is_prism_quant(ranks[0].tok_embd.type))
            throw std::runtime_error("Qwen35Graph: --audio is not supported with a Prism model");
        const size_t cap = parse_host_mb_cap();
        for (const auto& d : devs)
            if (!d.q.is_in_order()) throw std::invalid_argument("Qwen35Graph audio requires in-order queues");
        auto encoder = std::make_unique<minicpmo_audio::MiniCpmOAudioEncoder>(devs[0], gguf_path);
        require_projection_dim("audio", encoder->proj_dim());
        minicpmo_audio_ = std::move(encoder);
        picture_host_cap_ = cap;
    }
    bool has_vision() const { return bool(vision_ || minicpmo_vision_); }
    bool is_minicpmo_vision() const { return bool(minicpmo_vision_); }
    // Both encoders and the slab are already part of devs[0].total_vram_bytes: these two are for the load report only.
    size_t vision_vram_bytes() const {
        return vision_ ? vision_->device_bytes() + picture_slab_count_ * sizeof(float)
                       : (minicpmo_vision_ ? minicpmo_vision_->vram_bytes() + picture_slab_count_ * sizeof(float) : 0);
    }
    size_t audio_vram_bytes() const { return minicpmo_audio_ ? minicpmo_audio_->vram_bytes() : 0; }
    int max_picture_rows() const {
        constexpr int minicpmo_rows = (minicpmo_vision::MAX_CHUNK_PATCHES / (minicpmo_vision::MERGE * minicpmo_vision::MERGE)) *
                                      (minicpmo_vision::MAX_SLICES + 1);
        return vision_ ? vision_->max_picture_rows() : (minicpmo_vision_ ? minicpmo_rows : 0);
    }
    bool supports_vision() const override { return has_vision(); }
    bool supports_video() const override { return static_cast<bool>(vision_); }   // MiniCPM-o takes still pictures only
    bool supports_audio() const override { return bool(minicpmo_audio_); }
    // Registered picture and audio rows. The wire parser checks registration here; prefill reports a stale mode.
    bool is_picture(int32_t id) const noexcept override { return id >= picture_id0 && picture_rows.count(id) != 0; }
    void add_picture(int key, int w, int h, const std::string& path, std::string& reply) override {
        if (picture_handler_) return picture_handler_(key, w, h, path, reply);
        add_video(key, 1, w, h, path, reply);
    }
    void add_audio(int key, const std::string& wav_path, std::string& reply) override {
        if (!minicpmo_audio_) throw NoAudioError();
        if (key < 0 || uint64_t(key) >= picture_span)
            throw std::invalid_argument("audio key must be 0.." + std::to_string(picture_span - 1));
        constexpr uintmax_t max_bytes = uintmax_t(64) << 20;
        std::error_code ec;
        if (!std::filesystem::is_regular_file(wav_path, ec) || ec)
            throw std::invalid_argument(wav_path + " is not a regular file");
        const uintmax_t bytes = std::filesystem::file_size(wav_path, ec);
        if (ec || bytes == 0 || bytes > max_bytes)
            throw std::invalid_argument(wav_path + " must hold 1 byte to 64 MiB");
        const bool fast = ::b70::vit_fast_fp16_enabled();
        Pic pic;
        // Read & hash once from the immutable buffer (no TOCTOU reopen).
        const auto wav_bytes = q35_vision::read_rgb(wav_path, size_t(bytes), 0, 1, 0, 0, pic.raw_content);
        pic.projector_id = minicpmo_identity(kMiniCpmOAudioId, fast);
        const uint32_t ukey = uint32_t(key);
        const Pic* held = find_host_rows(ukey, pic, /*is_audio=*/true);
        const bool cached = held != nullptr;
        double seconds = 0.0;
        if (!cached) {
            const auto t0 = std::chrono::steady_clock::now();
            auto enc = minicpmo_audio_->encode_wav_bytes(wav_bytes.data(), wav_bytes.size(), fast, false);
            seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            pic.count = enc.n_tokens;
            pic.rows = std::move(enc.embd);
            held = &store_host_rows(ukey, std::move(pic), /*is_audio=*/true);
        }
        char b[160];
        std::snprintf(b, sizeof(b), "@@AUD %d %d %d %.3f%s", key, held->count, held->first_id, seconds,
                      cached ? " cached" : "");
        reply = b;
    }
    void add_video(int key, int n_frames, int w, int h, const std::string& path, std::string& reply) override {
        if (!vision_) throw NoVisionError();
        if (key < 0 || uint64_t(key) >= picture_span)
            throw std::invalid_argument("picture key must be 0.." + std::to_string(picture_span - 1));
        if (n_frames < 1 || n_frames > 128)
            throw std::invalid_argument("video frame count must be 1..128");
        const auto geo = vision_->geometry(w, h);
        Pic pic;
        pic.grid_t = (n_frames + 1) / 2;
        pic.count = pic.grid_t * geo.rows;
        pic.grid_w = geo.gw / vision_->merge_size();
        pic.grid_h = geo.gh / vision_->merge_size();
        if (pic.count != pic.grid_t * pic.grid_h * pic.grid_w)
            throw std::logic_error("Qwen35Graph: picture rows do not match its merged grid");
        const size_t elements = size_t(pic.count) * cfg.n_embd;
        const size_t bytes = elements * sizeof(float);
        if (bytes > picture_host_cap_)
            throw std::invalid_argument("picture rows exceed B70_QWEN35_VISION_HOST_MB");
        // Keep the projector field of read_rgb's geometry footer constant across precision changes.
        const auto rgb = q35_vision::read_rgb(path, size_t(n_frames) * geo.rgb_bytes,
                                              0, n_frames, w, h, pic.raw_content);
        pic.projector_id = vision_->projector_identity();
        const uint32_t ukey = uint32_t(key);
        auto format_reply = [&](const Pic& pic, bool cached) {
            char b[160];
            std::snprintf(b, sizeof(b), "@@IMG %d %d %d %.3f%s", key, pic.count, pic.first_id,
                          cached ? 0.0 : vision_->last_seconds(), cached ? " cached" : "");
            return std::string(b);
        };
        const auto it = pics_.find(ukey);
        Pic* refresh = it == pics_.end() ? nullptr : &it->second;
        if (refresh) {
            if (refresh->raw_content != pic.raw_content)
                throw std::invalid_argument("image-id-collision: key " + std::to_string(key) + " holds another picture");
            if (refresh->projector_id == pic.projector_id) {
                reply = format_reply(*refresh, true);
                refresh->used = ++picture_clock_;
                return;
            }
            if (refresh->count != pic.count)
                throw std::logic_error("Qwen35Graph: picture row count changed on mode switch");
        } else if (int64_t(next_picture_id_) + int64_t(pic.count) > int64_t(std::numeric_limits<int32_t>::max())) {
            throw std::runtime_error("Qwen35Graph: picture ID space exhausted");
        }
        std::vector<Pic*> victims;
        pic.d_rows = refresh ? refresh->d_rows : plan_picture_rows(elements, victims);
        float* encoded = pic.d_rows;
        // Stage occupied slab replacements before touching their owners. A long clip may exceed
        // the encoder's single-plane device scratch, in which case encode_video stages in pic.rows.
        if ((refresh && pic.d_rows) || !victims.empty())
            encoded = pic.count <= vision_->max_picture_rows() ? vision_->device_output_scratch() : nullptr;
        if (vision_->encode_video(rgb.data(), rgb.size(), n_frames, w, h, pic.rows, encoded) != pic.count)
            throw std::logic_error("Qwen35Graph: encoder row count changed");
        pic.first_id = refresh ? refresh->first_id : next_picture_id_;
        auto result = format_reply(pic, false);
        for (auto& dv : devs) dv.q.wait_and_throw();

        if (refresh) {
            // Reuse the registered addresses and byte charge. Discard any stale TP shadow.
            if (refresh->d_rows) {
                devs[0].q.memcpy(refresh->d_rows, encoded ? encoded : pic.rows.data(), bytes);
                devs[0].q.wait_and_throw();
                if (tp > 1) refresh->rows = std::move(pic.rows);
            } else {
                std::memcpy(refresh->rows.data(), pic.rows.data(), bytes);
            }
            refresh->projector_id = pic.projector_id;
            refresh->used = ++picture_clock_;
            reply = std::move(result);
            return;
        }

        // Publish the whole row range or roll back. Eviction and accounting only follow a successful insertion.
        const auto entry = pics_.emplace(ukey, std::move(pic)).first;
        auto& held = entry->second;
        const int32_t end_id = held.first_id + held.count;
        const q35_vision::MropePicture grid{held.first_id, held.grid_t, held.grid_h, held.grid_w};
        const float* base = held.d_rows ? held.d_rows : held.rows.data();
        int32_t id = held.first_id;
        try {
            for (; id < end_id; ++id) {
                const size_t offset = size_t(id - held.first_id) * size_t(cfg.n_embd);
                picture_rows.emplace(id, PictureRow{base + offset, end_id, grid, ukey});
            }
            if (!victims.empty()) {
                // Keep every original slab slice usable while allocations and host copies can still fail.
                // All victims have a shadow before the overwrite. ID publication and trimming follow it.
                for (Pic* old : victims) materialize_picture(*old);
                for (Pic* old : victims) {
                    for (int i = 0; i < old->count; ++i)
                        picture_rows.at(old->first_id + i).data = old->rows.data() + size_t(i) * cfg.n_embd;
                    old->d_rows = nullptr;
                    if (tp == 1) picture_bytes_ += old->rows.size() * sizeof(float);
                }
                devs[0].q.memcpy(held.d_rows, encoded ? encoded : held.rows.data(), bytes);
                devs[0].q.wait_and_throw();
                if (!encoded && tp == 1) std::vector<float>().swap(held.rows);
            }
        } catch (...) {
            // A failed staging copy can have populated shadows without demoting their owners.
            if (tp == 1)
                for (Pic* old : victims)
                    if (old->d_rows) std::vector<float>().swap(old->rows);
            while (id > held.first_id) picture_rows.erase(--id);
            pics_.erase(entry);
            throw;
        }
        held.used = ++picture_clock_;
        next_picture_id_ = end_id;
        // Reserve space for a lazy TP host shadow before the key becomes visible to prefill.
        if (!held.d_rows || tp > 1) picture_bytes_ += bytes;
        trim_picture_host_cache();
        reply = std::move(result);
    }

    // ---- Wave-75M4B2: MiniCPM-o 5.5 speech output (Qwen35TtsInterface). The Talker and token2wav run on rank 0's queue
    // between forwards and keep their own caches, so the text sequence never depends on them. Their device memory is
    // charged to devs[0].total_vram_bytes, as every other allocation on the card.
    void attach_tts(const std::string& path) {
        require_speech_target("--tts");
        if (tts_) throw std::logic_error("Qwen35Graph: a TTS talker is attached already");
        if (cfg.n_embd != minicpmo_tts::kLlmHidden)
            throw std::runtime_error("Qwen35Graph: the MiniCPM-o talker reads hidden rows of " +
                                     std::to_string(minicpmo_tts::kLlmHidden) + " values, the model has n_embd=" +
                                     std::to_string(cfg.n_embd));
        require_speech_vram("--tts", speech_file_bytes(path));
        auto talker = std::make_unique<minicpmo_tts::TtsTalker>();   // frees its memory if anything below throws
        talker->load(devs[0].q, path);
        require_speech_vram("--tts", talker->vram_bytes(), /*allocated=*/true);
        tts_vram_charged_ = talker->vram_bytes();
        devs[0].total_vram_bytes += tts_vram_charged_;
        tts_ = std::move(talker);
    }
    void attach_token2wav(const std::string& dir) {
        require_speech_target("--token2wav");
        if (token2mel_ || vocoder_) throw std::logic_error("Qwen35Graph: token2wav is attached already");
        std::error_code ec;
        const std::filesystem::path root(dir);
        if (!std::filesystem::is_directory(root, ec) || ec) throw std::invalid_argument(dir + " is not a directory");
        size_t file_bytes = 0;
        auto file = [&](const char* name) {
            const std::string path = (root / name).string();
            file_bytes += speech_file_bytes(path);
            return path;
        };
        minicpmo_token2mel::Token2MelPaths paths;
        paths.encoder_gguf = file("encoder.gguf");
        paths.flow_extra_gguf = file("flow_extra.gguf");
        paths.flow_matching_gguf = file("flow_matching.gguf");
        paths.prompt_cache_gguf = file("prompt_cache.gguf");
        const std::string hift = file("causal_hift.gguf");
        require_speech_vram("--token2wav", file_bytes);
        auto mel = std::make_unique<minicpmo_token2mel::Token2Mel>();
        auto vocoder = std::make_unique<minicpmo_vocoder::CausalVocoder>();
        mel->load(devs[0].q, paths);
        vocoder->load(devs[0].q, hift);
        const size_t bytes = mel->vram_bytes() + vocoder->vram_bytes();
        require_speech_vram("--token2wav", bytes, /*allocated=*/true);
        t2w_vram_charged_ = bytes;
        devs[0].total_vram_bytes += bytes;
        token2mel_ = std::move(mel);
        vocoder_ = std::move(vocoder);
        pending_t2w_codes_.clear();
        t2w_final_ = false;
    }
    bool supports_tts() const override { return bool(tts_); }
    bool supports_token2wav() const override { return token2mel_ && vocoder_; }
    size_t tts_vram_bytes() const override { return tts_ ? tts_->vram_bytes() : 0; }
    size_t token2wav_vram_bytes() const override {
        return supports_token2wav() ? token2mel_->vram_bytes() + vocoder_->vram_bytes() : 0;
    }
    void tts_reset(uint32_t seed = 42) override {
        if (tts_) tts_->reset_kv();
        if (supports_token2wav()) token2wav_begin_turn(seed);
    }
    void tts_synthesize_unit(const int32_t* text_ids, const float* thinker_hidden_f32, int n_text, bool end_of_turn,
                             int min_new, int max_new, float temp, float rep_pen, uint32_t seed,
                             std::vector<int32_t>& out_codes) override {
        if (!tts_) throw NoTtsError();
        out_codes.clear();
        if (n_text < 0 || (n_text > 0 && (!text_ids || !thinker_hidden_f32)))
            throw std::invalid_argument("TTS unit: missing text ids or hidden rows");
        for (int i = 0; i < n_text; ++i)
            if (text_ids[i] < 0 || text_ids[i] >= minicpmo_tts::kTextVocab)
                throw std::invalid_argument("TTS unit: text id " + std::to_string(text_ids[i]) + " is outside the talker's table");
        if (max_new < 1 || min_new < 0 || min_new > max_new)
            throw std::invalid_argument("TTS unit: need 0 <= min_new <= max_new and max_new >= 1");
        if (!std::isfinite(temp) || temp < 0.0f) throw std::invalid_argument("TTS unit: temperature must be finite and >= 0");
        if (!std::isfinite(rep_pen) || rep_pen <= 0.0f)
            throw std::invalid_argument("TTS unit: repetition penalty must be finite and > 0");
        minicpmo_tts::TtsGenParams params;
        params.max_new = max_new;
        params.min_new = min_new;
        params.temperature = temp;
        params.repetition_penalty = rep_pen;
        params.repetition_window = 16;
        params.seed = seed;
        // The condition rows stay on the card; same chunks and arithmetic as build_condition + generate_unit.
        tts_->generate_unit_from_tokens(text_ids, thinker_hidden_f32, n_text, end_of_turn, params, out_codes);
    }
    void token2wav_begin_turn(uint32_t seed = 42) override {
        if (!supports_token2wav()) throw NoToken2WavError();
        pending_t2w_codes_.clear();
        t2w_final_ = false;
        token2mel_->begin_turn(seed);
        vocoder_->begin_turn(seed);
    }
    // Upstream's streaming schedule: a window of 28 codes (25 + 3 of lookahead) as soon as it is there, advance by 25,
    // and the final flush takes the rest (at most 27).
    void token2wav_feed_codes(const int32_t* codes, int n_codes, bool is_final, std::vector<float>& out_pcm_24k) override {
        namespace t2m = minicpmo_token2mel;
        if (!supports_token2wav()) throw NoToken2WavError();
        out_pcm_24k.clear();
        if (n_codes < 0 || (n_codes > 0 && !codes)) throw std::invalid_argument("token2wav: missing codes");
        for (int i = 0; i < n_codes; ++i)
            if (codes[i] < 0 || codes[i] >= t2m::kMaxCodeVocab)
                throw std::invalid_argument("token2wav: speech code " + std::to_string(codes[i]) + " is outside [0, " +
                                            std::to_string(t2m::kMaxCodeVocab) + ")");
        if (t2w_final_) {
            if (n_codes == 0) return;
            throw std::invalid_argument("token2wav: the turn is final, begin a new one first");
        }
        if (n_codes > 0) pending_t2w_codes_.insert(pending_t2w_codes_.end(), codes, codes + n_codes);
        std::vector<float> pcm_all, mel, pcm;
        auto window = [&](const int32_t* first, int n, bool last) {
            int frames = 0;
            token2mel_->process_window(first, n, last, mel, frames);
            vocoder_->process_mel(frames > 0 ? mel.data() : nullptr, frames, last, pcm);
            pcm_all.insert(pcm_all.end(), pcm.begin(), pcm.end());
        };
        while (pending_t2w_codes_.size() >= static_cast<size_t>(t2m::kDt)) {
            window(pending_t2w_codes_.data(), t2m::kDt, false);
            pending_t2w_codes_.erase(pending_t2w_codes_.begin(), pending_t2w_codes_.begin() + t2m::kChunkMain);
        }
        if (is_final) {
            const int rest = static_cast<int>(pending_t2w_codes_.size());
            window(rest > 0 ? pending_t2w_codes_.data() : nullptr, rest, true);
            pending_t2w_codes_.clear();
            t2w_final_ = true;
        }
        out_pcm_24k.swap(pcm_all);
    }
    bool tts_write_wav_24k(const std::string& path, const float* pcm, size_t n_samples) const override {
        return minicpmo_vocoder::write_wav_24k_pcm16(path, pcm, n_samples);
    }

    // ---- Wave-75M4B2: duplex rewind (Qwen35DuplexInterface). The GDN layers' conv window and SSM state cannot be cut back
    // to an earlier position, so a snapshot copies both: to the card for the slots that fit there (Wave-75M5L,
    // ensure_vram_snap_pool), else to pageable host memory. Full-attention K/V rows need no copy: the
    // rows below the position stay as they are until reset(), and later rows are overwritten.
    bool supports_duplex() const override { return tp == 1 && !mtp_ && recurrent_layer_count() > 0; }
    size_t recurrent_snapshot_bytes() const override {
        return recurrent_layer_count() * (gdn_conv_bytes() + gdn_ssm_bytes());
    }
    int snapshot_recurrent(int slot_id) override {
        auto& snapshot = checked_snapshot(slot_id);
        ensure_vram_snap_pool();
        const size_t bytes = recurrent_snapshot_bytes();
        RecurrentSnapshot next;
        next.pos = cur_pos;
        next.mrope = mrope_;
        next.canvas_on = canvas_mrope_on_;
        next.canvas = canvas_planner_;
        next.had_picture = last_prefill_had_picture_;
        next.sampling_history = sampling_history;
        if (slot_id < vram_snap_slots_) {
            if (bytes != vram_snap_slot_bytes_) throw std::logic_error("Qwen35: recurrent snapshot size changed");
            next.d_state = vram_snap_pool_ + static_cast<size_t>(slot_id) * vram_snap_slot_bytes_;
            snapshot = {};   // the copy overwrites the old snapshot in place: a failed one leaves the slot empty
            copy_recurrent_state_dev(next.d_state, /*to_device=*/false, /*zero_qk_arrive=*/false);
        } else {
            next.state.resize(bytes);
            copy_recurrent_state(next.state, /*to_device=*/false);
        }
        next.generation = ++snap_gen_seq_;
        next.valid = true;
        snapshot = std::move(next);
        return cur_pos;
    }
    int restore_recurrent_and_rewind(int slot_id) override {
        auto& snapshot = checked_snapshot(slot_id);
        if (!snapshot.valid) throw std::invalid_argument("recurrent snapshot " + std::to_string(slot_id) + " is empty");
        if ((snapshot.d_state ? vram_snap_slot_bytes_ : snapshot.state.size()) != recurrent_snapshot_bytes())
            throw std::logic_error("Qwen35: recurrent snapshot size changed");
        last_hidden_valid_ = last_logits_valid_ = mtp_h_valid_ = false;
        hc.invalidate();   // its token history no longer matches the sequence
        last_cut_len_ = 0;
        auto& rk = ranks[0];
        if (snapshot.d_state) {
            copy_recurrent_state_dev(snapshot.d_state, /*to_device=*/true, /*zero_qk_arrive=*/true);
        } else {
            copy_recurrent_state(snapshot.state, /*to_device=*/true);
            if (rk.qk_arrive) {
                devs[0].q.memset(rk.qk_arrive, 0, static_cast<size_t>(H_k) * sizeof(uint32_t));
                devs[0].q.wait_and_throw();
            }
        }
        invalidate_rotation(rk);
        mrope_ = snapshot.mrope;
        canvas_mrope_on_ = snapshot.canvas_on;
        canvas_planner_ = snapshot.canvas;
        last_prefill_had_picture_ = snapshot.had_picture;
        sampling_history = snapshot.sampling_history;
        cur_pos = snapshot.pos;
        // The next rows overwrite the K/V that a snapshot of a later position relies on.
        for (auto& other : recurrent_snapshots_)
            if (other.pos > cur_pos) other = {};
        log_kv("rewind");
        return cur_pos;
    }
    void drop_recurrent_snapshot(int slot_id) override { checked_snapshot(slot_id) = {}; }

    // ---- Wave-75M4B2: Canvas M-RoPE (MiniCpmOCanvasRows above). Off by default: MiniCPM-o's simplex prompts use 1D
    // positions. A switch applies to the rows fed after it.
    void set_canvas_mrope(bool enable) override {
        if (enable == canvas_mrope_on_) return;
        if (enable) {
            if (!supports_duplex()) throw NoDuplexError();
            if (vision_) throw std::invalid_argument("Canvas M-RoPE is for MiniCPM-o pictures, not for a Qwen3-VL encoder");
            q35_vision::MropeLayout lay;
            lay.interleaved = true;
            for (size_t a = 0; a < cfg.rope_sections.size(); ++a) {
                if (a < size_t(q35_vision::MROPE_AXES)) lay.s[a] = cfg.rope_sections[a];
                else if (cfg.rope_sections[a] != 0) throw std::invalid_argument("Canvas M-RoPE: more than 4 rope sections");
            }
            const std::string why = cfg.rope_sections.empty() ? std::string("no rope.dimension_sections") : lay.check(cfg.rope_dim);
            if (!why.empty()) throw std::invalid_argument("Canvas M-RoPE: " + why);
            auto& rk = ranks[0];
            if (!rk.d_mrope_pos)
                rk.d_mrope_pos = devs[0].alloc_dev<int32_t>(size_t(q35_vision::MROPE_AXES) * prefill_chunk_);
            if (!rk.d_mrope_cs_sn)
                rk.d_mrope_cs_sn = devs[0].alloc_dev<sycl::float2>(size_t(prefill_chunk_) * (cfg.rope_dim / 2));
            mrope_layout_ = lay;
            canvas_planner_.reset(cur_pos);
        }
        hc.invalidate();   // rows of both position schemes must never share one cached prefix
        last_cut_len_ = 0;
        canvas_mrope_on_ = enable;
    }
    bool canvas_mrope_enabled() const override { return canvas_mrope_on_; }
    int canvas_stream_pos() const override { return canvas_mrope_on_ ? canvas_planner_.stream_pos() : cur_pos; }

private:
    // hc_glue::prefill plus one snapshot at the cut before the think tail, which the next turn's prompt still contains.
    // Only for prefill_tokens(), which has already checked the prompt and cleared the per-request state.
    int32_t qwen35_prefill(const int32_t* tokens, size_t n, int max_chunk, int chunk_cap) {
        last_cut_len_ = 0;
        const int cur = current_pos();
        const size_t prev_prompt_len = (cur == 0) ? 0 : hc.last_prompt_snapshot_len;
        // Clears both lengths on a cancel or an exception, so finish_request() never protects a stale cut or prompt.
        struct CutGuard {
            size_t& cut;
            size_t& prompt;
            size_t prompt_len = 0;
            bool commit = false;
            ~CutGuard() {
                if (!commit) cut = 0;
                prompt = commit ? prompt_len : 0;
            }
        } cut_guard{last_cut_len_, hc.last_prompt_snapshot_len};
        const int eff_chunk = std::max(1, std::min(max_chunk, chunk_cap));
        // Note: splitting at derived_cut changes final-chunk M on cold prefill in Lossless mode (same chunk-geometry
        // trade-off as warm restores and Wave #817 lfm3_graph.hpp). Under pure-FP32 (M-dependent accelerators off),
        // split vs unsplit is bit-exact; live Lossless f16 4K verified exact token parity across 4/4 turns.
        const size_t derived_cut =
            (hc.active(1) && cur == 0)
                ? qwen35_hc::derive_think_cut(tokens, n, think_tail_tokens_, hc.cache.min_tokens()) : 0;
        size_t restored = 0;
        int32_t next_tok = -1;
        // A cached greedy next_tok cannot stand in for a sampled or constrained pick: recompute the last row.
        const bool sampling = sampling_active() || json_active();
        const size_t lookup_n = sampling ? n - 1 : n;
        if (hc.active(1) && cur == 0 && lookup_n > 0) {
            if (const HostCacheEntry* hit = hc.cache.find_longest_prefix(hc_key(), tokens, lookup_n, /*touch=*/true,
                                                                         /*allow_exact_without_next=*/sampling)) {
                const double t0 = now_s();
                try {
                    hc_glue::restore_snapshot(*this, *hit);
                } catch (...) {
                    try { reset(); } catch (...) {}
                    throw;
                }
                hc.last.restore_ms = (now_s() - t0) * 1e3;
                restored = hit->tokens.size();
                if (restored == n) {
                    if (cancel_requested()) {
                        set_last_prefill_cancelled(true);
                        hc.last.restored = restored;
                        hc.last.evaluated = 0;
                        return -1;
                    }
                    next_tok = hit->next_tok;
                }
            }
        }
        // Protect the cut only while its entry is still saved: an evicted one falls back to last_prompt_snapshot_len.
        if (derived_cut > 0) {
            if (restored == derived_cut) {
                last_cut_len_ = derived_cut;
            } else if (restored > derived_cut) {
                const HostCacheEntry* cut_hit = hc.cache.find_longest_prefix(
                    hc_key(), tokens, derived_cut, /*touch=*/true, /*allow_exact_without_next=*/true);
                if (cut_hit && cut_hit->tokens.size() == derived_cut) last_cut_len_ = derived_cut;
            }
        }
        cut_guard.prompt_len = (cur == 0) ? restored : prev_prompt_len;
        if (restored < n) {
            struct FutureGuard {
                Qwen35Graph& g;
                ~FutureGuard() { g.set_prefill_future_tokens(0); }
            } guard{*this};
            const size_t cut = (derived_cut > restored) ? derived_cut : 0;   // 0 too when restored from the cut itself
            size_t off = restored;
            bool cancelled = false;
            while (off < n && !(cancelled = cancel_requested())) {
                const size_t step = qwen35_hc::next_prefill_chunk_len(off, n, static_cast<size_t>(eff_chunk), cut);
                const bool is_last = (off + step == n);
                const size_t rem = n - (off + step);
                set_prefill_future_tokens(rem > static_cast<size_t>(std::numeric_limits<int>::max())
                                              ? std::numeric_limits<int>::max() : static_cast<int>(rem));
                next_tok = forward_chunk(tokens + off, static_cast<int>(step), is_last);
                off += step;
                if (cut > 0 && off == cut && hc.active(1) && !cancel_requested() &&
                    static_cast<size_t>(current_pos()) == cut) {
                    const double t0 = now_s();
                    bool cut_already = false;
                    const bool cut_saved =
                        hc_glue::save_snapshot(*this, /*next_tok=*/-1, /*protected_prefix_len=*/0, &cut_already);
                    if (cut_saved) hc.last.keep_ms += (now_s() - t0) * 1e3;
                    if (cut_saved || cut_already) {
                        last_cut_len_ = derived_cut;
                        cut_guard.prompt_len = derived_cut;
                    }
                }
            }
            if (cancelled || cancel_requested()) {   // the second poll: an X during the last chunk
                // Rows [0, current_pos()) stay live on the device. No snapshot: its D2H copy would delay the reply.
                set_last_prefill_cancelled(true);
                hc.last.restored = restored;
                hc.last.evaluated = off - restored;
                return -1;
            }
            // A sampled or constrained pick is never stored (next_tok = -1), as in hc_glue::prefill.
            if (hc.active(1) && static_cast<size_t>(current_pos()) == static_cast<size_t>(cur) + n) {
                const double t0 = now_s();
                bool already_present = false;
                const bool saved =
                    hc_glue::save_snapshot(*this, sampling ? -1 : next_tok, last_cut_len_, &already_present);
                if (saved) hc.last.keep_ms += (now_s() - t0) * 1e3;
                if (saved || already_present) cut_guard.prompt_len = static_cast<size_t>(current_pos());
            }
        }
        if (cancel_requested()) {
            set_last_prefill_cancelled(true);
            hc.last.restored = restored;
            hc.last.evaluated = n - restored;
            return -1;
        }
        hc.last.restored = restored;
        hc.last.evaluated = n - restored;
        cut_guard.commit = true;
        return next_tok;
    }

    void require_speech_target(const char* flag) const {
        if (tp != 1 || mtp_ || !is_qwen35_family_arch(cfg.arch))
            throw std::invalid_argument(std::string("Qwen35Graph: ") + flag +
                                        " needs a qwen35 / qwen35moe family model on one card without a drafter");
        if (!devs[0].q.is_in_order())
            throw std::invalid_argument(std::string("Qwen35Graph: ") + flag + " requires an in-order queue");
    }
    static size_t speech_file_bytes(const std::string& path) {
        std::error_code ec;
        if (!std::filesystem::is_regular_file(path, ec) || ec) throw std::invalid_argument(path + " is not a regular file");
        const uintmax_t bytes = std::filesystem::file_size(path, ec);
        if (ec || bytes == 0) throw std::invalid_argument(path + " is empty or unreadable");
        return static_cast<size_t>(bytes);
    }
    // Before a load, bytes is the size of its files, which the device copy never undercuts. Afterwards (allocated) it is
    // the exact size, no longer part of the free memory.
    void require_speech_vram(const char* flag, size_t bytes, bool allocated = false) const {
        const auto& d = devs[0];
        const size_t paged = kv_physical_bytes(0), limit = d.vram_limit(), used = d.total_vram_bytes + paged;
        bool fits = used <= limit && bytes <= limit - used;
        if (fits && !allocated && d.dev.has(sycl::aspect::ext_intel_free_memory)) {
            const size_t free = d.effective_free_mem(paged), reserve = size_t(512) << 20;
            fits = free >= reserve && bytes <= free - reserve;
        }
        if (!fits)
            throw std::runtime_error(std::string("Qwen35Graph: ") + flag + " needs " + std::to_string(bytes >> 20) +
                                     " MiB on card " + std::to_string(d.card_idx) + " (in use " + std::to_string(used >> 20) +
                                     " MiB, limit " + std::to_string(limit >> 20) + " MiB)");
    }
    void release_speech() noexcept {
        vocoder_.reset();
        token2mel_.reset();
        tts_.reset();
        if (devs.empty()) return;
        auto& used = devs[0].total_vram_bytes;
        used -= std::min(used, tts_vram_charged_ + t2w_vram_charged_);
        tts_vram_charged_ = t2w_vram_charged_ = 0;
    }

    struct RecurrentSnapshot {
        bool valid = false;
        int pos = 0;
        std::vector<uint8_t> state;   // per GDN layer: conv_state, then ssm_state
        uint8_t* d_state = nullptr;   // the same bytes in this slot's part of vram_snap_pool_ (state is then empty)
        uint64_t generation = 0;      // 1, 2, ... in the order the snapshots were taken
        q35_vision::MropePlanner mrope;
        MiniCpmOCanvasRows canvas;
        bool canvas_on = false;
        bool had_picture = false;
        std::vector<int32_t> sampling_history;
    };
    size_t recurrent_layer_count() const {
        const auto& layers = ranks[0].layers;
        return static_cast<size_t>(std::count_if(layers.begin(), layers.end(),
                                                 [](const LayerShard& lw) { return lw.is_recurrent; }));
    }
    RecurrentSnapshot& checked_snapshot(int slot_id) {
        if (!supports_duplex()) throw NoDuplexError();
        if (slot_id < 0 || slot_id >= static_cast<int>(recurrent_snapshots_.size()))
            throw std::invalid_argument("recurrent snapshot slot must be 0.." + std::to_string(recurrent_snapshots_.size() - 1));
        return recurrent_snapshots_[static_cast<size_t>(slot_id)];
    }
    // Queues the copies between the live GDN state and a snapshot's bytes (host or device). to_device writes the live
    // state. The copies are disjoint and the caller waits on the queue, which may discard events.
    void queue_recurrent_copies(uint8_t* at, bool to_device) {
        auto& q = devs[0].q;
        auto copy = [&](float* state, size_t bytes) {
            if (to_device) q.memcpy(state, at, bytes);
            else           q.memcpy(at, state, bytes);
            at += bytes;
        };
        for (auto& lw : ranks[0].layers) {
            if (!lw.is_recurrent) continue;
            copy(lw.conv_state, gdn_conv_bytes());
            copy(lw.ssm_state, gdn_ssm_bytes());
        }
    }
    void copy_recurrent_state(std::vector<uint8_t>& host, bool to_device) {
        auto& q = devs[0].q;
        q.wait_and_throw();
        try {
            queue_recurrent_copies(host.data(), to_device);
            q.wait_and_throw();
        } catch (...) {
            try { q.wait(); } catch (...) {}   // host must outlive every copy
            throw;
        }
    }
    // The pool exists only on an in-order queue: the copies follow the forward that wrote the state, and the one wait
    // also reports that forward's errors before the snapshot counts.
    void copy_recurrent_state_dev(uint8_t* dev_slot, bool to_device, bool zero_qk_arrive) {
        auto& q = devs[0].q;
        auto& rk = ranks[0];
        try {
            queue_recurrent_copies(dev_slot, to_device);
            if (zero_qk_arrive && rk.qk_arrive)
                q.memset(rk.qk_arrive, 0, static_cast<size_t>(H_k) * sizeof(uint32_t));
            q.wait_and_throw();
        } catch (...) {
            try { q.wait(); } catch (...) {}
            throw;
        }
    }
    // Device memory for all four snapshot slots, else for the first two, else none (host snapshots). Tried once, at the
    // first snapshot, so a sequence without SNAP never pays for it. The pool lives as long as the graph.
    void ensure_vram_snap_pool() {
        if (vram_snap_tried_) return;
        vram_snap_tried_ = true;
        auto& d = devs[0];
        const size_t slot_bytes = recurrent_snapshot_bytes();
        if (slot_bytes == 0 || !d.q.is_in_order()) return;
        try {
            if (!d.dev.has(sycl::aspect::ext_intel_free_memory)) return;
            const size_t avail = optional_vram_bytes();
            for (const int n : {static_cast<int>(recurrent_snapshots_.size()), 2}) {
                if (n <= 0 || slot_bytes > std::numeric_limits<size_t>::max() / static_cast<size_t>(n)) continue;
                const size_t bytes = static_cast<size_t>(n) * slot_bytes;
                if (bytes > avail) continue;
                uint8_t* pool = try_alloc_optional<uint8_t>(bytes);
                if (!pool) continue;
                vram_snap_pool_ = pool;
                vram_snap_slot_bytes_ = slot_bytes;
                vram_snap_slots_ = n;
                std::fprintf(stderr, "[Qwen35] Wave-75M5L: VRAM duplex SNAP pool = %d slots (%.2f MiB)\n", n,
                             static_cast<double>(bytes) / (1024.0 * 1024.0));
                return;
            }
        } catch (const std::bad_alloc&) {
            return;
        } catch (const sycl::exception&) {
            return;
        }
    }
    // What an optional allocation on rank 0's card may take: 512 MiB stay free, and the card's limit holds.
    size_t optional_vram_bytes() const {
        const auto& d = devs[0];
        const size_t paged = kv_physical_bytes(0);
        const size_t free = d.effective_free_mem(paged), reserve = size_t(512) << 20;
        const size_t limit = d.vram_limit();
        const size_t used = d.total_vram_bytes + std::min(paged, std::numeric_limits<size_t>::max() - d.total_vram_bytes);
        return std::min(free - std::min(free, reserve), limit - std::min(limit, used));
    }
    // Null when the card has no contiguous room. Otherwise devs[0] owns the memory and is charged for it.
    template <class T>
    T* try_alloc_optional(size_t count) {
        auto& d = devs[0];
        d.reserve_alloc_slots(1);
        T* p = nullptr;
        try {
            p = sycl::malloc_device<T>(count, d.q);
        } catch (const sycl::exception& ex) {
            if (ex.code() != sycl::errc::memory_allocation) throw;
        }
        if (!p) return nullptr;
        d.allocs.push_back(p);
        d.total_vram_bytes += count * sizeof(T);
        return p;
    }
    struct CanvasCommit {
        MiniCpmOCanvasRows next;
        MiniCpmOCanvasRows* live = nullptr;
        const int exceptions = std::uncaught_exceptions();
        ~CanvasCommit() {
            if (live && std::uncaught_exceptions() == exceptions) *live = std::move(next);
        }
    };

    // Row addresses track rank zero's source, either a slab slice or a pageable allocation.
    struct Pic {
        std::vector<float> rows;   // pageable fallback or lazy TP shadow
        float* d_rows = nullptr;   // owned by rank zero's slab
        int32_t first_id = 0;
        int count = 0;
        int grid_t = 1, grid_h = 0, grid_w = 0;   // merged rows in (t, h, w) raster order
        std::string raw_content;
        uint64_t projector_id = 0;
        uint64_t used = 0;
        std::vector<int> chunk_counts;   // MiniCPM-o pictures: rows of the overview, then of each slice
        int max_slice_nums = 9;   // matches minicpmo_vision::MAX_SLICES (literal for isolated struct Pic CI test)
        minicpmo_canvas::CanvasImageSpec canvas_spec;   // MiniCPM-o pictures: their Canvas M-RoPE layout
    };
    // Replaces the Qwen3-VL add_picture path; attach_minicpmo_vision sets it.
    std::function<void(int key, int w, int h, const std::string& path, std::string& reply)> picture_handler_;
    std::unique_ptr<q35_vision::Encoder> vision_;   // device buffers belong to devs[0]
    std::unique_ptr<minicpmo_vision::MiniCpmOVisionEncoder> minicpmo_vision_;   // instead of vision_; charges devs[0]
    static_assert(minicpmo_vision::MAX_SLICES == 9);
    std::unique_ptr<minicpmo_audio::MiniCpmOAudioEncoder> minicpmo_audio_;      // charges devs[0]
    // Speech output. Device memory of devs[0]'s context (devs is declared earlier, destroyed later).
    std::unique_ptr<minicpmo_tts::TtsTalker> tts_;
    std::unique_ptr<minicpmo_token2mel::Token2Mel> token2mel_;
    std::unique_ptr<minicpmo_vocoder::CausalVocoder> vocoder_;
    size_t tts_vram_charged_ = 0, t2w_vram_charged_ = 0;   // their share of devs[0].total_vram_bytes
    std::vector<int32_t> pending_t2w_codes_;               // fed, not yet behind a window's advance
    bool t2w_final_ = false;
    std::array<RecurrentSnapshot, 4> recurrent_snapshots_;   // clearing one never frees its part of the pool
    uint8_t* vram_snap_pool_ = nullptr;   // [vram_snap_slots_][vram_snap_slot_bytes_], owned by devs[0].allocs
    size_t vram_snap_slot_bytes_ = 0;
    int vram_snap_slots_ = 0;             // slots below this one live on the card, the others on the host
    bool vram_snap_tried_ = false;
    uint64_t snap_gen_seq_ = 0;
    bool canvas_mrope_on_ = false;        // set_canvas_mrope; never together with mrope_on_
    MiniCpmOCanvasRows canvas_planner_;   // committed positions of this sequence
    std::string vision_path_;
    std::unordered_map<uint32_t, Pic> pics_;
    std::unordered_map<uint32_t, Pic> auds_;   // audio rows by audio key (d_rows stays null)
    size_t audio_bytes_ = 0;
    // is_audio: key names an auds_ entry, not a pics_ one.
    struct PictureRow { const float* data; int32_t end_id; q35_vision::MropePicture pic; uint32_t key = 0; bool is_audio = false; };
    struct PictureSpan { int row, count; const float* data; const q35_vision::MropePicture* pic; uint32_t key = 0; bool is_audio = false; };
    std::unordered_map<int32_t, PictureRow> picture_rows;
    void require_picture_mode(uint32_t key) const {
        const auto& pic = pics_.at(key);
        if (!vision_ || pic.projector_id != vision_->projector_identity())
            throw std::invalid_argument("picture-mode-stale: re-register image after quality mode change");
    }
    void require_row_mode(uint32_t key, bool is_audio) const {
        const bool fast = ::b70::vit_fast_fp16_enabled();
        if (is_audio) {
            if (!minicpmo_audio_ || auds_.at(key).projector_id != minicpmo_identity(kMiniCpmOAudioId, fast))
                throw std::invalid_argument("audio-mode-stale: re-register audio after quality mode change");
        } else if (minicpmo_vision_) {
            if (pics_.at(key).projector_id !=
                minicpmo_identity(kMiniCpmOVisionId, fast, minicpmo_precision_mode(quality_mode)))
                throw std::invalid_argument("picture-mode-stale: re-register image after quality mode change");
        } else {
            require_picture_mode(key);
        }
    }

    // ---- Wave-75M4A2: MiniCPM-o 5.5 pictures and audio.
    static constexpr uint64_t kMiniCpmOVisionId = 0x4d43504f35564953ull;   // "MCPO5VIS"
    static constexpr uint64_t kMiniCpmOAudioId = 0x4d43504f35415544ull;    // "MCPO5AUD"
    // Picture rows also carry the quality mode (in the top byte, which cannot equal the fast tag). Audio rows do not
    // depend on it and keep the default.
    static constexpr uint64_t minicpmo_identity(
        uint64_t base, bool fast,
        ::b70::minicpmo_slice_cache::PrecisionMode pmode = ::b70::minicpmo_slice_cache::PrecisionMode::Lossless) noexcept {
        return (fast ? ::b70::vit_fast_fp16_identity(base) : base) ^ (uint64_t(pmode) << 56);
    }
    static bool is_minicpmo_projector(const std::string& mmproj) {
        const GGUFFile g(mmproj, GGUFFile::SingleFileOnly{});
        const auto it = g.meta_s.find("clip.projector_type");
        return it != g.meta_s.end() && it->second == "minicpmo5";
    }
    void require_projection_dim(const char* what, int dim) const {
        if (dim != cfg.n_embd)
            throw std::runtime_error(std::string("Qwen35Graph: the MiniCPM-o ") + what + " encoder projects to " +
                                     std::to_string(dim) + " values, the model needs n_embd=" + std::to_string(cfg.n_embd));
    }
    // attach_vision has checked that no encoder is attached and that this is no Prism model.
    void attach_minicpmo_vision(const std::string& mmproj) {
        for (const auto& d : devs)
            if (!d.q.is_in_order()) throw std::invalid_argument("Qwen35Graph vision requires in-order queues");
        auto encoder = std::make_unique<minicpmo_vision::MiniCpmOVisionEncoder>(devs[0], mmproj);
        require_projection_dim("image", encoder->proj_dim());
        ensure_model_weights_digest();
        encoder->set_model_weights_sha256(model_weights_sha256_);
        picture_handler_ = [this](int key, int w, int h, const std::string& path, std::string& reply) {
            add_minicpmo_picture(key, w, h, path, reply);
        };
        vision_path_ = mmproj;
        minicpmo_vision_ = std::move(encoder);
        // MiniCPM-o 5.5 rotates picture rows at 1D sequential positions, whatever rope sections the model's GGUF lists.
        mrope_on_ = false;
        mrope_.reset();
        std::fprintf(stderr, "[Qwen35] picture rows: MiniCPM-o 1D sequential positions\n");
    }
    // Optional, one card only: whole rows, at most bytes, else at most 64 MiB, else none (host rows).
    void reserve_minicpmo_slab(size_t bytes) {
        if (tp != 1 || bytes == 0) return;
        try {
            if (!devs[0].dev.has(sycl::aspect::ext_intel_free_memory)) return;
            const size_t avail = optional_vram_bytes(), row = size_t(cfg.n_embd);
            size_t tried = 0;
            for (const size_t want : {bytes, std::min(bytes, size_t(64) << 20)}) {
                const size_t count = std::min(want, avail) / (row * sizeof(float)) * row;
                if (count == 0 || count == tried) continue;
                tried = count;
                picture_slab_ = try_alloc_optional<float>(count);
                if (!picture_slab_) continue;
                picture_slab_count_ = count;
                std::fprintf(stderr, "[Qwen35] MiniCPM-o picture_slab_: %.2f MiB (%zu rows)\n",
                             static_cast<double>(count * sizeof(float)) / (1024.0 * 1024.0), count / row);
                return;
            }
        } catch (const std::bad_alloc&) {
            picture_slab_ = nullptr;
            picture_slab_count_ = 0;
            return;
        } catch (const sycl::exception&) {
            picture_slab_ = nullptr;
            picture_slab_count_ = 0;
            return;
        }
    }
    // The encoder's chunk grids are in merged tokens already, so omni_llm_grid() returns them unchanged. Slices of one
    // picture share a size. A layout this cannot describe stays invalid and is refused in Canvas mode only.
    static minicpmo_canvas::CanvasImageSpec canvas_spec_of(const minicpmo_vision::EncodedImage& image) {
        minicpmo_canvas::CanvasImageSpec spec;
        if (image.chunks.empty()) return spec;
        const auto grid = [](const minicpmo_vision::EncodedChunk& c) {
            return minicpmo_canvas::omni_llm_grid(c.n_tokens, c.grid_y, c.grid_x);   // (rows, columns)
        };
        const auto& overview = image.chunks[0];
        std::tie(spec.thumb_h, spec.thumb_w) = grid(overview);
        spec.thumb_tokens = overview.n_tokens;
        bool ok = spec.thumb_h > 0;
        if (image.chunks.size() > 1) {
            const auto& slice = image.chunks[1];
            spec.rows = image.grid_y;
            spec.cols = image.grid_x;
            spec.num_slices = static_cast<int>(image.chunks.size()) - 1;
            spec.slice_tokens = slice.n_tokens;
            std::tie(spec.slice_h, spec.slice_w) = grid(slice);
            ok = ok && spec.slice_h > 0 && spec.num_slices == spec.calculated_num_slices() &&
                 std::all_of(image.chunks.begin() + 1, image.chunks.end(), [&](const auto& c) {
                     return c.grid_x == slice.grid_x && c.grid_y == slice.grid_y && c.n_tokens == slice.n_tokens;
                 });
        }
        spec.num_tokens_rows = spec.calculated_num_tokens_rows();
        spec.valid = ok && spec.num_tokens_rows > 0;
        return spec;
    }
    static ::b70::minicpmo_slice_cache::PrecisionMode minicpmo_precision_mode(QualityMode qm) noexcept {
        using ::b70::minicpmo_slice_cache::PrecisionMode;
        switch (qm) {
            case QualityMode::Balanced: return PrecisionMode::Balanced;
            case QualityMode::Speed: return PrecisionMode::Speed;
            case QualityMode::Lossless: break;
        }
        return PrecisionMode::Lossless;
    }
    // The exact slice cache is used only when the request asks for it, and it outlives reset(): its keys name the pixels,
    // the weights and the mode.
    void add_minicpmo_picture(int key, int w, int h, const std::string& path, std::string& reply) {
        // Read the request's settings once: the lookup, the encode and the stored entry must agree on the slice cap.
        const int eff_max_slices = minicpmo_vision::validate_max_slice_nums(::b70::minicpmo_vision_active_max_slices());
        auto* host_timers = ::b70::minicpmo_vision_active_stage_timers();
        const uint64_t sc_session = ::b70::minicpmo_vision_active_slice_cache_session();
        const bool use_slice_cache = ::b70::minicpmo_vision_active_slice_cache() && sc_session != 0;
        auto* sc_telem = ::b70::minicpmo_vision_active_slice_cache_telemetry();
        if (sc_telem) *sc_telem = {};
        constexpr int max_side = minicpmo_vision::MAX_IMAGE_SIDE;
        if (key < 0 || uint64_t(key) >= picture_span)
            throw std::invalid_argument("picture key must be 0.." + std::to_string(picture_span - 1));
        if (w < 1 || h < 1 || w > max_side || h > max_side)
            throw std::invalid_argument("picture sides must be 1.." + std::to_string(max_side));
        constexpr size_t max_rgb_bytes = size_t(256) << 20;
        if (size_t(w) > max_rgb_bytes / 3 || size_t(h) > (max_rgb_bytes / 3) / size_t(w))
            throw std::invalid_argument("picture RGB buffer exceeds 256 MiB host limit");
        const bool fast = ::b70::vit_fast_fp16_enabled();
        const auto pmode = minicpmo_precision_mode(quality_mode);
        Pic pic;
        pic.max_slice_nums = eff_max_slices;
        const auto rgb = q35_vision::read_rgb(path, size_t(w) * size_t(h) * 3, 0, 1, w, h, pic.raw_content,
                                              host_timers ? &host_timers->sha256_rgb_ms : nullptr);
        pic.projector_id = minicpmo_identity(kMiniCpmOVisionId, fast, pmode);
        const uint32_t ukey = uint32_t(key);
        const Pic* held = find_host_rows(ukey, pic, /*is_audio=*/false);
        const bool cached = held != nullptr;
        double seconds = 0.0;
        if (!cached) {
            // A new picture goes straight to the slab when it fits there. A key encoded again after a mode switch keeps
            // its place, so it is staged on the host: a failed encode must not touch its rows.
            const auto existing = pics_.find(ukey);
            size_t need_elems = 0;
            float* dst_slab = nullptr;
            std::vector<Pic*> victims;
            if (existing == pics_.end() && tp == 1 && picture_slab_) {
                const auto plan = minicpmo_vision_->plan_rgb_layout(w, h, eff_max_slices);
                need_elems = size_t(plan.total_tokens) * size_t(cfg.n_embd);
                if (need_elems > 0) dst_slab = plan_picture_rows(need_elems, victims);
            }
            if (dst_slab) demote_slab_pictures(victims);   // before the encoder overwrites their rows
            const auto t0 = std::chrono::steady_clock::now();
            const auto enc = use_slice_cache
                ? minicpmo_vision_->encode_rgb_cached(rgb.data(), w, h, dst_slab, need_elems, fast,
                                                      pmode, sc_session, eff_max_slices, sc_telem, false)
                : dst_slab
                ? minicpmo_vision_->encode_rgb_to_device(rgb.data(), w, h, dst_slab, need_elems, fast, false, eff_max_slices)
                : minicpmo_vision_->encode_rgb(rgb.data(), w, h, fast, false, eff_max_slices);
            seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            size_t total_elems = 0;
            for (const auto& chunk : enc.chunks) total_elems += chunk.embd.size();
            pic.rows.reserve(total_elems);   // 0 for a picture in the slab: its chunks carry no embd
            pic.chunk_counts.reserve(enc.chunks.size());
            for (const auto& chunk : enc.chunks) {
                pic.rows.insert(pic.rows.end(), chunk.embd.begin(), chunk.embd.end());
                pic.chunk_counts.push_back(chunk.n_tokens);
                pic.count += chunk.n_tokens;
            }
            pic.canvas_spec = canvas_spec_of(enc);
            if (dst_slab) {
                if (size_t(pic.count) * size_t(cfg.n_embd) != need_elems)
                    throw std::logic_error("Qwen35Graph: encoder row count does not match its plan");
                pic.d_rows = dst_slab;
                held = &publish_slab_rows(ukey, std::move(pic));
                trim_picture_host_cache();   // skip slab-resident entries; only trim after publication succeeds
            } else if (existing != pics_.end() && existing->second.d_rows) {
                held = &refresh_slab_rows(existing->second, std::move(pic));
            } else {
                held = &store_host_rows(ukey, std::move(pic), /*is_audio=*/false);
            }
        }
        char b[160];
        std::snprintf(b, sizeof(b), "@@IMG %d %d %d %.3f%s chunks=", key, held->count, held->first_id, seconds,
                      cached ? " cached" : "");
        std::string out = b;
        for (size_t i = 0; i < held->chunk_counts.size(); ++i)
            out += (i ? "," : "") + std::to_string(held->chunk_counts[i]);
        // A picture held whole never asked the slice cache, so it reports no slice counts.
        if (use_slice_cache && sc_telem && sc_telem->active && sc_telem->total > 0) {
            std::snprintf(b, sizeof(b), " slice_hits=%d slice_misses=%d slice_total=%d slice_cache_ms=%.4f", sc_telem->hits,
                          sc_telem->misses, sc_telem->total, sc_telem->cache_ms);
            out += b;
        }
        reply = std::move(out);
    }
    // The rows this key holds in want's precision, or nullptr when they must be encoded. As in add_video, a key never
    // changes its content (raw_content also covers the picture's width and height) nor a picture's slice cap.
    const Pic* find_host_rows(uint32_t key, const Pic& want, bool is_audio) {
        auto& store = is_audio ? auds_ : pics_;
        const auto it = store.find(key);
        if (it == store.end()) return nullptr;
        if (it->second.raw_content != want.raw_content)
            throw std::invalid_argument((is_audio ? "audio-id-collision: key " : "image-id-collision: key ") +
                                        std::to_string(key) + (is_audio ? " holds another clip" : " holds another picture"));
        if (!is_audio && it->second.max_slice_nums != want.max_slice_nums)
            throw std::invalid_argument("image-id-collision: key " + std::to_string(key) +
                                        " holds another max_slice_nums (cached " + std::to_string(it->second.max_slice_nums) +
                                        " vs requested " + std::to_string(want.max_slice_nums) + ")");
        if (it->second.projector_id != want.projector_id) return nullptr;
        it->second.used = ++picture_clock_;
        return &it->second;
    }
    // Registers freshly encoded host rows. As in add_video, a key encoded again after a mode switch keeps its ids.
    const Pic& store_host_rows(uint32_t key, Pic&& pic, bool is_audio) {
        auto& store = is_audio ? auds_ : pics_;
        const size_t E = size_t(cfg.n_embd), bytes = pic.rows.size() * sizeof(float);
        if (pic.count < 1 || pic.rows.size() != size_t(pic.count) * E)
            throw std::logic_error("Qwen35Graph: encoder row count does not match its rows");
        if (const auto it = store.find(key); it != store.end()) {
            Pic& held = it->second;
            if (held.count != pic.count || held.chunk_counts != pic.chunk_counts)
                throw std::logic_error("Qwen35Graph: encoded row count changed on mode switch");
            for (auto& dv : devs) dv.q.wait_and_throw();
            std::memcpy(held.rows.data(), pic.rows.data(), bytes);   // the registered addresses stay valid
            held.projector_id = pic.projector_id;
            held.used = ++picture_clock_;
            return held;
        }
        if (bytes > picture_host_cap_)
            throw std::invalid_argument("encoded rows exceed B70_QWEN35_VISION_HOST_MB");
        if (int64_t(next_picture_id_) + int64_t(pic.count) > int64_t(std::numeric_limits<int32_t>::max()))
            throw std::runtime_error("Qwen35Graph: picture ID space exhausted");
        pic.first_id = next_picture_id_;
        const auto entry = store.emplace(key, std::move(pic)).first;
        Pic& held = entry->second;
        const int32_t end_id = held.first_id + held.count;
        const q35_vision::MropePicture grid{held.first_id, 1, 1, held.count};   // unused: these rows rotate at 1D positions
        int32_t id = held.first_id;
        try {
            for (; id < end_id; ++id)
                picture_rows.emplace(id, PictureRow{held.rows.data() + size_t(id - held.first_id) * E, end_id, grid, key,
                                                    is_audio});
        } catch (...) {
            while (id > held.first_id) picture_rows.erase(--id);
            store.erase(entry);
            throw;
        }
        held.used = ++picture_clock_;
        next_picture_id_ = end_id;
        if (is_audio) {
            audio_bytes_ += bytes;
            trim_audio_host_cache();
        } else {
            picture_bytes_ += bytes;
            trim_picture_host_cache();
        }
        return held;   // the newest entry fits the cap, so the trim never evicts it
    }
    // Wave-75M5L, one card. Registers a picture whose rows are in the slab already, at a place plan_picture_rows gave.
    const Pic& publish_slab_rows(uint32_t key, Pic&& pic) {
        if (int64_t(next_picture_id_) + int64_t(pic.count) > int64_t(std::numeric_limits<int32_t>::max()))
            throw std::runtime_error("Qwen35Graph: picture ID space exhausted");
        pic.first_id = next_picture_id_;
        const auto entry = pics_.emplace(key, std::move(pic)).first;
        Pic& held = entry->second;
        const int32_t end_id = held.first_id + held.count;
        const q35_vision::MropePicture grid{held.first_id, 1, 1, held.count};   // unused, as in store_host_rows
        int32_t id = held.first_id;
        try {
            for (; id < end_id; ++id)
                picture_rows.emplace(id, PictureRow{held.d_rows + size_t(id - held.first_id) * size_t(cfg.n_embd), end_id,
                                                    grid, key, /*is_audio=*/false});
        } catch (...) {
            while (id > held.first_id) picture_rows.erase(--id);
            pics_.erase(entry);
            throw;
        }
        held.used = ++picture_clock_;
        next_picture_id_ = end_id;
        return held;
    }
    // New rows (on the host) for a picture that stays at its place in the slab, with its ids.
    const Pic& refresh_slab_rows(Pic& held, Pic&& pic) {
        if (held.count != pic.count || held.chunk_counts != pic.chunk_counts ||
            pic.rows.size() != size_t(held.count) * size_t(cfg.n_embd))
            throw std::logic_error("Qwen35Graph: encoded row count changed on mode switch");
        auto& q = devs[0].q;
        q.wait_and_throw();
        held.projector_id = 0;   // no mode has this one: after a failed copy the rows are refused until encoded again
        try {
            q.memcpy(held.d_rows, pic.rows.data(), pic.rows.size() * sizeof(float));
            q.wait_and_throw();
        } catch (...) {
            try { q.wait(); } catch (...) {}   // pic.rows must outlive the copy
            throw;
        }
        held.projector_id = pic.projector_id;
        held.canvas_spec = pic.canvas_spec;
        held.used = ++picture_clock_;
        return held;
    }
    // Moves pictures from the slab to host rows, all or none. Their slab places are free afterwards. Host-cache trimming
    // is deferred to the caller after publication succeeds so a failed encode cannot evict unrelated registrations.
    void demote_slab_pictures(const std::vector<Pic*>& victims) {
        if (victims.empty()) return;
        try {
            for (Pic* old : victims) materialize_picture(*old);
        } catch (...) {
            for (Pic* old : victims) std::vector<float>().swap(old->rows);
            throw;
        }
        for (Pic* old : victims) {
            for (int i = 0; i < old->count; ++i)
                picture_rows.at(old->first_id + i).data = old->rows.data() + size_t(i) * size_t(cfg.n_embd);
            old->d_rows = nullptr;
            picture_bytes_ += old->rows.size() * sizeof(float);
        }
    }
    int32_t next_picture_id_ = picture_id0;
    bool last_prefill_had_picture_ = false;
    // Wave-15G M-RoPE (attach_vision): layout from the GGUF, the committed planner state of this sequence and the host
    // staging of one chunk's [4][M] positions (ordinary pageable memory).
    bool mrope_on_ = false;
    q35_vision::MropeLayout mrope_layout_;
    q35_vision::MropePlanner mrope_;
    std::vector<int32_t> mrope_host_;
    std::vector<int32_t> mtp_row_delta_;   // Wave-15I: drafter per-row M-RoPE offsets (host; read by the resync call)
    float* picture_slab_ = nullptr;
    size_t picture_slab_count_ = 0;
    size_t picture_bytes_ = 0;
    size_t picture_host_cap_ = size_t(256) << 20;
    uint64_t picture_clock_ = 0;

    struct MropeTrig : q35_vision::detail::Props {
        const int32_t* pos;
        sycl::float2* table;
        int rows, rope_dim;
        float theta;
        q35_vision::MropeLayout layout;

        void operator()(sycl::nd_item<1> it) const {
            const int g = int(it.get_global_linear_id());
            const int half = rope_dim / 2;
            if (g >= rows * half) return;
            const int i = g % half, row = g / half;
            const int axis = q35_vision::mrope_axis(i, layout.s[0], layout.s[1], layout.s[2], layout.s[3], layout.interleaved);
            const float freq = sycl::pow(theta, -2.0f * float(i) / float(rope_dim));
            const float angle = float(pos[axis * rows + row]) * freq;
            table[g] = sycl::float2(sycl::cos(angle), sycl::sin(angle));
        }
    };
    void build_mrope_trig_table(int r, int rows) {
        auto& q = devs[r].q;
        if (!q.is_in_order()) throw std::logic_error("Qwen35 M-RoPE table needs an in-order queue");
        q.parallel_for(q35_vision::detail::flat_range(size_t(rows) * (cfg.rope_dim / 2)),
                       MropeTrig{{}, ranks[r].d_mrope_pos, ranks[r].d_mrope_cs_sn, rows, cfg.rope_dim, cfg.rope_theta, mrope_layout_});
    }

    struct MropeRotate : q35_vision::detail::Props {
        float* x;
        const sycl::float2* table;
        int rows, heads, head_dim, half;
        void operator()(sycl::nd_item<1> it) const {
            const size_t g = it.get_global_linear_id();
            const size_t head = g / half;
            if (head >= size_t(rows) * heads) return;
            const int i = int(g % half);
            const auto cs = table[(head / heads) * half + i];
            float* pair = x + head * head_dim + i;
            const float a = pair[0], b = pair[half];
            pair[0] = a * cs.x() - b * cs.y();
            pair[half] = a * cs.y() + b * cs.x();
        }
    };
    static void apply_mrope_table(sycl::queue& q, float* x, const sycl::float2* table, int rows, int heads,
                                  int head_dim, int rope_dim) {
        if (!q.is_in_order()) throw std::logic_error("Qwen35 M-RoPE rotation needs an in-order queue");
        const int half = rope_dim / 2;
        q.parallel_for(q35_vision::detail::flat_range(size_t(rows) * heads * half),
                       MropeRotate{{}, x, table, rows, heads, head_dim, half});
    }

    void materialize_picture(Pic& pic) {
        if (!pic.rows.empty()) return;
        std::vector<float> shadow(size_t(pic.count) * cfg.n_embd);
        try {
            devs[0].q.memcpy(shadow.data(), pic.d_rows, shadow.size() * sizeof(float));
            devs[0].q.wait_and_throw();
        } catch (...) {
            try { devs[0].q.wait_and_throw(); } catch (...) {}   // shadow must outlive any in-flight copy
            throw;
        }
        pic.rows.swap(shadow);
    }

    void trim_picture_host_cache() {
        while (picture_bytes_ > picture_host_cap_) {
            auto oldest = pics_.end();
            for (auto it = pics_.begin(); it != pics_.end(); ++it) {
                if (it->second.d_rows && tp == 1) continue;
                if (oldest == pics_.end() || it->second.used < oldest->second.used) oldest = it;
            }
            const auto& old = oldest->second;
            for (int i = 0; i < old.count; ++i) picture_rows.erase(old.first_id + i);
            picture_bytes_ -= size_t(old.count) * cfg.n_embd * sizeof(float);
            pics_.erase(oldest);
        }
    }

    void trim_audio_host_cache() {
        while (audio_bytes_ > picture_host_cap_) {
            const auto oldest = std::min_element(auds_.begin(), auds_.end(), [](const auto& a, const auto& b) {
                return a.second.used < b.second.used;
            });
            const Pic& old = oldest->second;
            for (int i = 0; i < old.count; ++i) picture_rows.erase(old.first_id + i);
            audio_bytes_ -= old.rows.size() * sizeof(float);
            auds_.erase(oldest);
        }
    }

    float* plan_picture_rows(size_t elements, std::vector<Pic*>& victims) {
        if (elements > picture_slab_count_) return nullptr;
        std::vector<Pic*> residents;
        for (auto& entry : pics_) if (entry.second.d_rows) residents.push_back(&entry.second);
        std::sort(residents.begin(), residents.end(), [](const Pic* a, const Pic* b) { return a->d_rows < b->d_rows; });
        // Simulate LRU demotion until a contiguous slice fits. The caller commits after successful encoding.
        for (;;) {
            size_t offset = 0;
            for (const Pic* pic : residents) {
                const size_t start = size_t(pic->d_rows - picture_slab_);
                if (start - offset >= elements) return picture_slab_ + offset;
                offset = start + size_t(pic->count) * cfg.n_embd;
            }
            if (picture_slab_count_ - offset >= elements) return picture_slab_ + offset;
            const auto oldest = std::min_element(residents.begin(), residents.end(),
                                                 [](const Pic* a, const Pic* b) { return a->used < b->used; });
            victims.push_back(*oldest);
            residents.erase(oldest);
        }
    }

    void write_registered_picture_rows(int r, std::vector<PictureSpan>& spans) {
        // A chunk can contain images from both tiers. Keep transfer accounting per contiguous run.
        size_t first = 0;
        bool device_run = false;
        for (size_t i = 0; i < spans.size(); ++i) {
            auto& span = spans[i];
            auto& pic = (span.is_audio ? auds_ : pics_).at(span.key);
            if (r == 0) pic.used = ++picture_clock_;
            if (r == 1 && pic.d_rows) {
                // Ranks are visited in order. Switch to the pageable address once for every peer.
                materialize_picture(pic);
                span.data = pic.rows.data() + (span.data - pic.d_rows);
            }
            const bool device = r == 0 && pic.d_rows;
            if (device != device_run) {
                if (first < i) write_picture_rows(r, spans, device_run ? "image_d2d" : "image_h2d", first, i);
                first = i;
                device_run = device;
            }
        }
        write_picture_rows(r, spans, device_run ? "image_d2d" : "image_h2d", first, spans.size());
    }

    void write_picture_rows(int r, const std::vector<PictureSpan>& spans, const char* bucket = "image_h2d",
                            size_t first = 0, size_t end = SIZE_MAX) {
        const size_t E = static_cast<size_t>(cfg.n_embd);
        auto& q = devs[static_cast<size_t>(r)].q;
        for (size_t i = first; i < spans.size() && i < end; ++i) {
            const auto& span = spans[i];
            const size_t bytes = size_t(span.count) * E * sizeof(float);
            auto ev = q.memcpy(ranks[static_cast<size_t>(r)].d_x + size_t(span.row) * E, span.data, bytes);
            if (r == 0 && active_prof_)
                active_prof_->add_event_detail(bucket, ev, static_cast<double>(bytes));
        }
    }
    // ---- Wave-13A B70_PROF=1 buckets (Gemma4Graph-style ProfAccum; nothing is recorded when B70_PROF is unset).
    // Decode rows: embed, attn, ffn (dense layers), tp_allreduce (rank 0's GPU span of each collective: producer skew +
    // barrier + reduce + residual add), lm_head, mtp_draft, mtp_verify, mtp_resync. M > 1 forwards go to prefill.
    // GDN halves: gdn_qkv_z (input norm, QKV and Z), gdn_alpha_beta (unless the fused kernel projects them), gdn_core
    // (fused kernel, or conv1d + L2 norm + gdn_step), gdn_norm (unfused), gdn_out. Together: the former gdn_step row.
    // MoE FFN halves: moe_router (input norm + router), moe_route, moe_gu + moe_down (packed banks) or moe_gu_down (raw
    // banks), moe_shexp_gu, moe_shexp_down, moe_shexp_gate. Together: the former ffn row of these layers.
    // The first M > 1 forward after the load has its own bucket: whatever is still cold stays out of the averages.
    const bool prof_on_ = b70_prof_enabled();
    ProfAccum prof_prefill_first_{"qwen35_prefill_first", prof_on_};
    bool prof_prefill_first_done_ = false;   // set once such a step was collected; one that threw does not count
    ProfAccum prof_prefill_{"qwen35_prefill", prof_on_};
    ProfAccum prof_decode_{"qwen35_decode", prof_on_};
    ProfAccum* active_prof_ = nullptr;   // set for one forward / MTP step; run_trunk and the MTP calls read it
    struct ProfStep {
        Qwen35Graph* g = nullptr;
        ProfAccum* acc = nullptr;
        int tokens = 1;
        std::chrono::steady_clock::time_point t0{};
        int uncaught = 0;
        ProfStep(Qwen35Graph* gg, ProfAccum& a, int toks) : g(gg), tokens(toks) {
            if (!a.on || gg->active_prof_) return;   // a nested forward (MTP fallback) joins the outer step
            if (gg->prefill_warmup_active_) return;  // the load-time warmup is in no bucket
            acc = &a == &gg->prof_prefill_ && !gg->prof_prefill_first_done_ ? &gg->prof_prefill_first_ : &a;
            gg->active_prof_ = acc;
            uncaught = std::uncaught_exceptions();
            t0 = std::chrono::steady_clock::now();
        }
        ~ProfStep() {
            if (!acc) return;
            g->active_prof_ = nullptr;
            if (std::uncaught_exceptions() != uncaught) {
                acc->pending.clear();
                return;
            }
            try {
                for (auto& d : g->devs) d.q.wait();
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                acc->collect(ms, tokens);
                if (acc == &g->prof_prefill_first_) g->prof_prefill_first_done_ = true;
            } catch (...) {
                acc->pending.clear();
            }
        }
        ProfStep(const ProfStep&) = delete;
        ProfStep& operator=(const ProfStep&) = delete;
    };

    // Consecutive spans that split one layer half: each ends where the next begins, so they never overlap.
    // A null acc builds no span (and no sycl::event) at all.
    struct ProfLeaves {
        sycl::queue& q;
        ProfAccum* const acc;
        std::optional<Qwen35ProfSpan> span;
        void next(const char* label) { if (acc) span.emplace(q, acc, label); }
        void end() { span.reset(); }
    };
    // ProfAccum is single-threaded: only rank 0's worker records.
    ProfAccum* leaf_prof(int r) const noexcept { return r == 0 ? active_prof_ : nullptr; }

    // ---- Load-time prefill warmup (B70_PREFILL_WARMUP, default on).
    // The Level Zero runtime loads the device code when a kernel is launched for the first time, whatever its row count,
    // and the launchers choose their kernels by row count. So the rows only have to select the kernels of a long prompt.
    // The last row thresholds on this graph's paths:
    //   M > 32   launch_gemm leaves the SIMT and K-split wide-batch kernels (B70_SIMD_WIDE_MAX) for the prefill XMX ones
    //   M >= 32  GDN XMX, GqaFlashAttn256, the dense prefill teams, the expert-major MoE
    //   M >= 64  raw IQ XMX GEMMs;  M > 64  grouped small-M MoE with an exact FP32 (IQ1_S) bank
    //   M >= 128 MoeRoute256EsimdKernel, the router of a 256-expert model
    // Not covered: GdnXmxChunkPrepGrouped2Kernel (M >= 384), which has the kernel properties of the ordinary chunk prep
    // that runs here, and the growth of the scratch pools to a larger chunk.
    static constexpr int PREFILL_WARMUP_ROWS = 128;
    bool prefill_warmup_done_ = false, prefill_warmup_active_ = false;

    // Not in the constructor: the drafter and the encoders attach after it, and it always leaves the Lossless layout.
    void warmup_prefill_kernels() {
        if (std::exchange(prefill_warmup_done_, true) || !b70::env_flag("B70_PREFILL_WARMUP", true)) return;
        const int rows = std::min({PREFILL_WARMUP_ROWS, max_ctx, max_prefill_chunk()});
        // Only on a fresh graph: reset() below must not end a sequence, and no sampler or tap may see these rows.
        if (rows < 2 || cur_pos != 0 || hidden_sink_ || logits_selection_active()) return;
        // Fail loudly on a broken layout or pre-existing async load error instead of catching it as a warmup warning.
        require_valid_weight_layout();
        for (auto& d : devs) d.q.wait_and_throw();
        const int32_t id = cfg.bos_id >= 0 && cfg.bos_id < cfg.vocab_size ? cfg.bos_id : 0;
        const std::vector<int32_t> tokens(static_cast<size_t>(rows), id);
        const double t0 = now_s();
        bool ok = false;
        prefill_warmup_active_ = true;
        try {
            (void)forward_chunk(tokens.data(), rows, true);
            for (auto& d : devs) d.q.wait_and_throw();
            ok = true;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[Qwen35] WARN: prefill warmup failed (%s); the first prompt will be slower\n", e.what());
        } catch (...) {
            std::fprintf(stderr, "[Qwen35] WARN: prefill warmup failed; the first prompt will be slower\n");
        }
        prefill_warmup_active_ = false;
        if (!ok)   // drain every card and take its late errors here, so that reset() sees only its own
            for (auto& d : devs) { try { d.q.wait_and_throw(); } catch (...) {} }
        // Position 0, zero GDN state, P2P phase 0, no mapped VMM pages, fresh drafter and host cache history; it waits for
        // every queue. Outside the try: if it throws, the state is unknown and the load has to fail.
        reset();
        if (ok)
            std::fprintf(stderr, "[Qwen35] prefill warmup: %d rows, %.1f ms (B70_PREFILL_WARMUP=0 disables)\n", rows,
                         (now_s() - t0) * 1e3);
    }

    enum class GdnPass { Forward, Verify, Replay };

    // One GEMV of w_gdn_stacked replaces the [qkv,] gate, alpha and beta launches of this pass. Its row of N floats is
    // written to d_qkv (QkvZAlphaBeta) or d_z (ZAlphaBeta), which hold prefill_chunk_ rows of the narrower projection.
    bool gdn_stack_ready(const LayerShard& lw, int M, bool dc_gdn) const noexcept {
        if (M != 1 || tp != 1 || dc_gdn || prism_active || lw.gdn_stack_mode == GdnStackMode::None) return false;
        const bool with_qkv = lw.gdn_stack_mode == GdnStackMode::QkvZAlphaBeta;
        const size_t tail = static_cast<size_t>(v_dim_loc) + 2u * static_cast<size_t>(hv_local);
        const size_t need = tail + (with_qkv ? static_cast<size_t>(conv_dim_loc) : 0u);
        const size_t have = static_cast<size_t>(prefill_chunk_) * static_cast<size_t>(with_qkv ? conv_dim_loc : v_dim_loc);
        // The z, alpha and beta sub-rows must stay 16-byte aligned, as separate buffers are.
        return need <= have && conv_dim_loc % 4 == 0 && v_dim_loc % 4 == 0 && hv_local % 4 == 0;
    }

    // alpha_beta_ready: the caller already projected z, alpha and beta (z_ptr, alpha_ptr, beta_ptr).
    void run_gdn(int r, const LayerShard& lw, const float* qkv_rows, int M, GdnPass pass, bool alpha_beta_ready = false,
                 const float* z_ptr = nullptr, const float* alpha_ptr = nullptr, const float* beta_ptr = nullptr) {
        auto& q = devs[r].q;
        auto& rk = ranks[r];
        const bool verify = pass == GdnPass::Verify;
        const bool replay = pass == GdnPass::Replay;
        const int offset = r * hv_local;
        const bool fused = rk.qk_arrive && qwen35_gdn::eligible(q, S, H_k, hv_local, H_v, offset, M);
        const float* z_in     = alpha_beta_ready ? z_ptr     : rk.d_z;
        const float* alpha_in = alpha_beta_ready ? alpha_ptr : rk.d_alpha_raw;
        const float* beta_in  = alpha_beta_ready ? beta_ptr  : rk.d_beta_raw;
        // An adapter on alpha or beta needs their rows in memory, so the fused kernel must not project them itself.
        const bool lora_ab = lw.lora_ids.alpha >= 0 || lw.lora_ids.beta >= 0;
        const bool project = fused && !replay && !alpha_beta_ready && !prism_active && !lora_ab &&
            !lw.w_ssm_alpha.dense_dpas_repacked && !lw.w_ssm_beta.dense_dpas_repacked &&
            qwen35_gdn::can_project(lw.w_ssm_alpha.type, lw.w_ssm_beta.type, hv_local, cfg.n_embd);
        float* g_rows    = pass == GdnPass::Forward ? rk.d_g    : lw.rp_g;
        float* beta_rows = pass == GdnPass::Forward ? rk.d_beta : lw.rp_beta;
        ProfLeaves leaf{q, replay ? nullptr : leaf_prof(r), {}};   // a replay runs inside the mtp_gdn_commit span
        if (!replay && !project && !(alpha_beta_ready && fused)) {   // no launch, no span
            leaf.next("gdn_alpha_beta");
            if (!alpha_beta_ready) {
                launch_prism_gemm(q, rk, lw.w_ssm_alpha, rk.d_norm, rk.d_alpha_raw, hv_local, cfg.n_embd, M);
                launch_prism_gemm(q, rk, lw.w_ssm_beta, rk.d_norm, rk.d_beta_raw, hv_local, cfg.n_embd, M);
                add_lora(q, lw.lora_ids.alpha, rk.d_norm, rk.d_alpha_raw, M);
                add_lora(q, lw.lora_ids.beta, rk.d_norm, rk.d_beta_raw, M);
            }
            if (!fused)
                launch_gdn_beta_g(q, alpha_in, beta_in, lw.ssm_dt_bias, lw.ssm_a, beta_rows, g_rows, M, hv_local);
        }
        float* conv_st = verify ? lw.conv_alt : lw.conv_state;
        float* ssm_st = verify ? lw.ssm_alt : lw.ssm_state;
        const bool separate_input = verify && fused && gdn_zerocopy_verify;
        leaf.next("gdn_core");
        if (verify && !separate_input) {
            q.memcpy(conv_st, lw.conv_state, gdn_conv_bytes());
            q.memcpy(ssm_st, lw.ssm_state, gdn_ssm_bytes());
        }
        if (fused) {
            qwen35_gdn::Args args{};
            args.S = S;
            args.hk = H_k;   // Q/K are replicated across ranks; only V heads are sharded.
            args.hv = hv_local;
            args.hv_total = H_v;
            args.hv_offset = offset;
            args.eps = cfg.rms_eps;
            args.qkv = qkv_rows;
            args.conv_w = lw.ssm_conv1d;
            args.conv_state = conv_st;
            args.ssm_state = ssm_st;
            if (separate_input) {
                args.conv_state_in = lw.conv_state;
                args.ssm_state_in = lw.ssm_state;
            }
            args.qk_arrive = rk.qk_arrive;
            args.qk_arrive_count = static_cast<size_t>(H_k);
            args.alpha = replay ? g_rows : alpha_in;
            args.beta = replay ? beta_rows : beta_in;
            if (project) {
                args.w_alpha = lw.w_ssm_alpha.ptr;
                args.w_beta = lw.w_ssm_beta.ptr;
                args.x = rk.d_norm;
                args.width = cfg.n_embd;
            }
            args.dt_bias = lw.ssm_dt_bias;
            args.ssm_a = lw.ssm_a;
            args.save_g = verify ? g_rows : nullptr;
            args.save_beta = verify ? beta_rows : nullptr;
            args.z = replay ? nullptr : z_in;
            args.norm = replay ? nullptr : lw.ssm_norm;
            args.out = replay ? nullptr : rk.d_gdn_norm;
            qwen35_gdn::launch(q, args, M, replay, ::b70::prof_emit);
            return;
        }
        // Wave-75M5K: one launch with the same FP32 operations in the same order (0-ULP), so Lossless takes it too.
        if (!b70::try_launch_conv1d_silu_split_l2norm_128(
                q, qkv_rows, lw.ssm_conv1d, conv_st, rk.d_gdn_q, rk.d_gdn_k, rk.d_gdn_v,
                M, H_k, hv_local, S, cfg.rms_eps)) {
            launch_conv1d_silu_split(q, qkv_rows, lw.ssm_conv1d, conv_st, rk.d_gdn_q, rk.d_gdn_k, rk.d_gdn_v, M, qk_dim, v_dim_loc);
            launch_head_l2_norm(q, rk.d_gdn_q, M, H_k, S, cfg.rms_eps);
            launch_head_l2_norm(q, rk.d_gdn_k, M, H_k, S, cfg.rms_eps);
        }
        if (pass == GdnPass::Forward && tp == 1 && !gdn_xmx_active() && gdn_slm_prefill_enabled && S == 128 && M >= 16) {
            // GdnPrefillSlm128Kernel: launch_gdn_step's recurrence in the same FP32 order, 16 rows per SLM fill. The
            // ESIMD variant reduces in another order, so never let the plan pick it here.
            auto slm_plan = kernel_plan::ops_dispatch_plan();
            slm_plan.esimd_gdn = false;
            launch_gdn_chunkwise_prefill_128(q, rk.d_gdn_q, rk.d_gdn_k, rk.d_gdn_v, g_rows, beta_rows, ssm_st, rk.d_gdn_out,
                                             M, H_k, hv_local, offset, 0, slm_plan);
        } else if (pass != GdnPass::Forward || !launch_gdn_xmx_prefill(r, g_rows, beta_rows, ssm_st, M))
            launch_gdn_step(q, rk.d_gdn_q, rk.d_gdn_k, rk.d_gdn_v, g_rows, beta_rows, ssm_st, rk.d_gdn_out, M, H_k, hv_local, S, offset);
        if (!replay) {
            leaf.next("gdn_norm");
            launch_gated_rmsnorm_silu(q, rk.d_gdn_out, z_in, lw.ssm_norm, rk.d_gdn_norm, M, hv_local, S, cfg.rms_eps);
        }
    }

    bool gdn_xmx_active() const noexcept {
        return gdn_xmx_enabled && S == 128 && quality_mode != QualityMode::Lossless;
    }

    // Wave-16S: chunkwise WY XMX DPAS GDN recurrence for one forward chunk on rank r, the kernels of
    // Qwen4Graph::run_gdn_prefill_rank_128 (xe2_gdn_xmx.hpp: FP32 chunk prep, fp16 hi/lo split DPAS products with FP32
    // accumulation). Same contract as launch_gdn_step: in-place [hv_local][128 (v)][128 (k)] state, out rows
    // [M][hv_local * 128], and K/Q head (offset + h_v) % H_k (hf_v_per_k = 0). The WY solve and the DPAS products change
    // FP32 rounding, so Lossless, verify scopes, DC-GDN verify / replay and short chunks return false and keep the exact
    // sequential launch_gdn_step; hc_key() files the resulting states under the non-lossless key.
    // Scratch: the prep kernel writes ceil(M / 16) * hv_local records of ITEM_BYTES that the sequential kernel reads.
    // They borrow d_gdn_norm (0 B extra VRAM), a [prefill_chunk_][hv_local * 128] FP32 allocation of its own that
    // nothing in the recurrence reads or writes: on this in-order queue its last reader (the previous GDN layer's
    // ssm_out projection) has finished, and launch_gated_rmsnorm_silu overwrites it only after the sequential kernel.
    bool launch_gdn_xmx_prefill(int r, const float* g_rows, const float* beta_rows, float* state, int M) {
        static_assert(PREFILL_CHUNK_LIMIT <= 4096, "one XMX segment per forward chunk (launch_gdn_xmx_prefill_128 seg)");
        static_assert(MAX_PREFILL_CHUNK % 16 == 0 && gdnx_detail::ITEM_BYTES <= size_t{16} * 128 * sizeof(float),
                      "per-v-head chunk records fit in d_gdn_norm's per-v-head capacity");
        if (!gdn_xmx_active() || M < gdn_xmx_min_m || M > prefill_chunk_ || ::b70::verify_mode_on()) return false;
        auto& q = devs[r].q;
        auto& rk = ranks[r];
        auto a64 = [](const void* p) { return p && (reinterpret_cast<uintptr_t>(p) & 63u) == 0; };
        if (!q.is_in_order() || H_k <= 0 || H_k > 32768 || hv_local <= 0 || hv_local > 32768 ||
            v_dim_loc != hv_local * 128 || qk_dim != H_k * 128 || !g_rows || !beta_rows ||
            !a64(rk.d_gdn_q) || !a64(rk.d_gdn_k) || !a64(rk.d_gdn_v) || !a64(state) || !a64(rk.d_gdn_out) ||
            !a64(rk.d_gdn_norm))
            return false;
        constexpr int prec = GDN_XMX_F16X3;
        const int offset = r * hv_local;
        const float scale = 1.0f / std::sqrt(128.0f);
        auto* scratch = reinterpret_cast<uint8_t*>(rk.d_gdn_norm);
        if (M >= 384 && hv_local == 2 * H_k && offset % H_k == 0) {
            // Two V heads per K/Q head: K K^T and Q K^T once for both (Wave-75M5K). The records are the same. Measured on a
            // B70: 1.10x to 1.16x at M = 512 and 597, but 0.83x to 0.91x up to M = 256.
            launch_gdn_xmx_chunk_prep_g2<prec>(q, rk.d_gdn_q, rk.d_gdn_k, g_rows, beta_rows, scratch, M, H_k, hv_local,
                                               offset, scale);
        } else {
            const int items = ((M + 15) / 16) * hv_local;   // <= 48 * 32768
            const size_t groups = (static_cast<size_t>(items) + 15) / 16;
            prof_emit(q.parallel_for(sycl::nd_range<1>(groups * 16, 16),
                GdnXmxChunkPrepKernel<prec>{rk.d_gdn_q, rk.d_gdn_k, g_rows, beta_rows, scratch, M, H_k, hv_local,
                                            offset, 0, items, scale}));
        }
        auto sequence = [&]<int pairs>() {
            using Seq = GdnXmxSeqKernel<pairs, prec>;
            const size_t threads = static_cast<size_t>(hv_local) * Seq::WPH * Seq::NT;
            prof_emit(q.parallel_for(sycl::nd_range<1>(threads, Seq::NT),
                Seq{rk.d_gdn_q, rk.d_gdn_k, rk.d_gdn_v, scratch, state, state, rk.d_gdn_out, M, H_k, hv_local,
                    offset, 0, scale}));
        };
        switch (gdn_xmx_default_npair(hv_local)) {
            case 16: sequence.template operator()<16>(); break;
            case 8:  sequence.template operator()<8>(); break;
            default: sequence.template operator()<4>(); break;
        }
        return true;
    }

    size_t gdn_conv_elems() const noexcept { return static_cast<size_t>(conv_dim_loc) * 3u; }
    size_t gdn_ssm_elems() const noexcept { return static_cast<size_t>(hv_local) * S * S; }
    size_t gdn_conv_bytes() const noexcept { return gdn_conv_elems() * sizeof(float); }
    size_t gdn_ssm_bytes() const noexcept { return gdn_ssm_elems() * sizeof(float); }

    // Wave-13B lm_shard: rank r's logits shard (plain: d_logits [1, v_local]; verify: d_vlogits [M, v_local]).
    float* shard_logits_ptr(int r, bool verify) const {
        const auto& rk = ranks[static_cast<size_t>(r)];
        return verify ? rk.d_vlogits : rk.d_logits;
    }
    // The verify head uses separate buffers even when pruning leaves just one row.
    void sample_logits(int pos, int M, int32_t* out, const int32_t* drafts = nullptr,
                       const JsonVerifyPlan* plan = nullptr) {
        const bool verify = drafts != nullptr;
        std::vector<sampler::RankLogits> rl;
        if (lm_shard) {
            rl.reserve(static_cast<size_t>(tp));
            for (int r = 0; r < tp; ++r)
                rl.push_back({&devs[r].q, shard_logits_ptr(r, verify), static_cast<uint32_t>(v_local),
                              static_cast<uint32_t>(r * v_local)});
        } else {
            rl.push_back({&devs[0].q, verify ? d_vlogits : ranks[0].d_logits, static_cast<uint32_t>(cfg.vocab_size), 0});
        }
        uint64_t abs_pos[Qwen35Mtp::MAX_DRAFT + 1];
        uint32_t picks[Qwen35Mtp::MAX_DRAFT + 1];
        std::vector<std::vector<int32_t>> hist(static_cast<size_t>(M));
        for (int m = 0; m < M; ++m) {
            abs_pos[m] = static_cast<uint64_t>(pos + m);
            hist[m] = sampling_row_history(drafts, m);
        }
        DrainP2pRanksGuard p2p_drain{this, tp > 1};
        try {
            if (tp > 1)
                for (int r = 0; r < tp; ++r) allreduce.enqueue_p2p_timeout(r, devs[r].q);
            sample_target_rows_tp(rl, M, abs_pos, hist, picks, plan);
            if (!lm_shard) wait_all_ranks_and_verify_p2p(1);
            else           verify_p2p_timeouts();
            p2p_drain.disarm();
            for (int m = 0; m < M; ++m) {
                if (m == 0 && json_active()) sampler::check_masked_token(picks[m]);
                out[m] = picks[m] == sampler::kNoToken ? (json_active() ? -1 : 0) : static_cast<int32_t>(picks[m]);
            }
        } catch (const sampler::JsonDeadEnd&) {
            if (tp > 1) {
                allreduce.barrier.abort();
                p2p_drain.drain_now();
                verify_p2p_timeouts();
            }
            p2p_drain.disarm();
            throw;
        }
    }
    // Greedy over the vocab shards: each rank runs the TP = 1 argmax kernel on its rows (lowest id among equal maxima)
    // and reads that logit back; the host keeps the lowest rank among equal maxima, i.e. the lowest global id, which
    // is the full-vocabulary argmax_batched result. A NaN shard maximum (an all-NaN shard) never wins.
    struct Qwen35LogitGatherKernel {
        const float* L;
        const int32_t* pid;
        float* pval;
        size_t V;
        int B;
        auto get(sycl::ext::oneapi::experimental::properties_tag) const {
            return sycl::ext::oneapi::experimental::properties{
                sycl::ext::intel::experimental::grf_size<128>,
                sycl::ext::oneapi::experimental::sub_group_size<16>};
        }
        void operator()(sycl::nd_item<1> it) const {
            const int b = static_cast<int>(it.get_global_id(0));
            if (b < B) {
                const int32_t idx = pid[b];
                const size_t clamped = (idx >= 0 && static_cast<size_t>(idx) < V) ? static_cast<size_t>(idx) : 0u;
                pval[b] = L[static_cast<size_t>(b) * V + clamped];
            }
        }
    };

    struct DrainP2pRanksGuard {
        Qwen35Graph* g = nullptr;
        bool active = false;
        void drain_now() noexcept {
            if (!active || !g) return;
            for (auto& d : g->devs) {
                try { d.q.wait(); } catch (...) {}
            }
        }
        void disarm() noexcept { active = false; }
        ~DrainP2pRanksGuard() {
            if (!active || !g) return;
            drain_now();
            g->allreduce.reset_p2p_status();
            g->allreduce.p2p_gpu_barrier_enabled = false;
        }
    };

    void verify_p2p_timeouts() {
        if (tp <= 1) return;
        try {
            for (int r = 0; r < tp; ++r) allreduce.check_p2p_timeout(r);
        } catch (...) {
            allreduce.p2p_gpu_barrier_enabled = false;
            throw;
        }
    }

    void wait_all_ranks_and_verify_p2p(int r_start = 0) {
        std::exception_ptr first_ex;
        for (int r = r_start; r < tp; ++r) {
            try { devs[static_cast<size_t>(r)].q.wait_and_throw(); }
            catch (...) { if (!first_ex) first_ex = std::current_exception(); }
        }
        if (first_ex) {
            allreduce.reset_p2p_status();
            allreduce.p2p_gpu_barrier_enabled = false;
            std::rethrow_exception(first_ex);
        }
        verify_p2p_timeouts();
    }

    void wait_unsharded_argmax(sycl::queue& q0) {
        // The caller already queued a copy into its stack. Drain it even if
        // a later timeout-readback submission throws before the first wait.
        DrainP2pRanksGuard p2p_drain{this, tp > 1};
        if (tp > 1)
            for (int r = 0; r < tp; ++r) allreduce.enqueue_p2p_timeout(r, devs[r].q);
        q0.wait_and_throw();
        wait_all_ranks_and_verify_p2p(1);
        p2p_drain.disarm();
    }

    void sharded_argmax(bool verify, int B, int32_t* out) {
        if (B <= 0 || B > Qwen35Mtp::MAX_DRAFT + 1) throw std::runtime_error("Qwen35: bad sharded argmax rows");
        if (v_local <= 0) throw std::runtime_error("Qwen35: invalid sharded vocab size");
        int32_t ids[TP_MAX_RANKS][Qwen35Mtp::MAX_DRAFT + 1];
        float vals[TP_MAX_RANKS][Qwen35Mtp::MAX_DRAFT + 1];
        if (tp > TP_MAX_RANKS) throw std::runtime_error("Qwen35: sharded argmax rank count");
        DrainP2pRanksGuard p2p_drain{this, tp > 1};
        for (int r = 0; r < tp; ++r) {
            auto& q = devs[static_cast<size_t>(r)].q;
            if (!q.is_in_order()) throw std::runtime_error("Qwen35: sharded_argmax requires an in-order SYCL queue");
            auto& rk = ranks[static_cast<size_t>(r)];
            const float* L = shard_logits_ptr(r, verify);
            launch_argmax_batched(q, L, B, v_local, rk.d_pick_ids);
            q.parallel_for(sycl::nd_range<1>(16, 16),
                           Qwen35LogitGatherKernel{L, rk.d_pick_ids, rk.d_pick_vals, static_cast<size_t>(v_local), B});
            q.memcpy(ids[r], rk.d_pick_ids, sizeof(int32_t) * static_cast<size_t>(B));
            q.memcpy(vals[r], rk.d_pick_vals, sizeof(float) * static_cast<size_t>(B));
            allreduce.enqueue_p2p_timeout(r, q);
        }
        wait_all_ranks_and_verify_p2p(0);
        p2p_drain.disarm();
        for (int b = 0; b < B; ++b) {
            int best = 0;
            for (int r = 1; r < tp; ++r) {
                const float v = vals[r][b], bv = vals[best][b];
                if (v > bv || (std::isnan(bv) && !std::isnan(v))) best = r;
            }
            out[b] = ids[best][b] + best * v_local;
        }
    }

    std::unique_ptr<Qwen35Mtp> mtp_;   // device buffers belong to devs[0] (declared earlier, destroyed later)
    int mtp_k_ = 0;
    const bool gpu_mtp_ = env_flag("B70_QWEN35_GPU_MTP", true);
    bool mtp_adaptive_ = env_flag("B70_QWEN35_MTP_ADAPTIVE", true);
    double mtp_ewma_acc_ = 0.65;
    int mtp_probe_cd_ = 0;
    bool mtp_h_valid_ = false;
    bool spec_stats_ = false;
    std::vector<float>* hidden_sink_ = nullptr;   // caller-owned (set_hidden_state_sink)
    bool last_hidden_valid_ = false;   // rank 0 d_norm[0] is the last forward_chunk's post-output_norm row
    bool last_logits_valid_ = false;   // d_logits holds that row's unmodified logits
    float* d_vnorm = nullptr;          // rank 0 [MAX_PREFILL_CHUNK, E] post-output_norm rows
    float* d_vlogits = nullptr;        // rank 0 [MAX_DRAFT + 1, V]
    int32_t* d_vids = nullptr;         // rank 0 [anchor, drafts...], then reused for target picks
    int n_rec_ = 0;                    // GDN layers in the trunk
    bool dc_ready_ = false;            // DC-GDN conv_alt / ssm_alt / rp_* allocated (attach_mtp)
    long long mtp_req_steps_ = 0, mtp_req_drafted_ = 0, mtp_req_accepted_ = 0, mtp_req_tokens_ = 0;
};

} // namespace b70
