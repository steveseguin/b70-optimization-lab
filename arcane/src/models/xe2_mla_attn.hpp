#pragma once
// kernels/attention/xe2_mla_attn.hpp — Unified DeepSeek + GLM Absorbed-Latent MLA & noaux_tc MoE Router for Xe2
// (Arc Pro B70), namespace b70::mla.
//
// Wave-16A Track C (card 5: 95/95 .ze_info pass, grf=128, 0 spills) promoted in Wave-16B Track A with four additions:
//   - launch_mla_rope_kv_write: optional separate Q source layout (q_src_head_stride / q_src_pe_offset), so the
//     rotated q_pe lands straight in the absorbed [M, H, 576] query without a copy kernel;
//   - launch_mla_absorbed_decode: allow_dpas (false = the exact FP32 SIMT part kernel; --mode lossless);
//   - launch_mla_moe_route: llama.cpp's weight normalisation, w / max(sum, clamp) then * scale (clamp 2^-14,
//     llama.cpp build_moe_ffn), instead of w * (scale / (sum + eps));
//   - launch_mla_head_gemv: ONE launch for all H_local per-head absorption GEMVs (q_nope @ W_kb -> q_lat,
//     o_lat @ W_vb -> o_v), F32 or raw Q8_0 weights. Decode and verification retain the FP32 GEMV order.
//   - Wave-16Z: XMX head projections and single-launch causal attention for non-verify prefill.
//   - mla_attn_chunk_rows: the row count per absorbed-attention launch that keeps every row on the split schedule
//     it gets as an M = 1 decode (prefill and decode produce the same bits).
//
// Provides:
//   1. launch_mla_rope_kv_write   : Interleaved YaRN RoPE (neox=false) on Q_pe [M, H_local, qk_rope]
//                                   and K_pe [M, qk_rope], optional fused RMSNorm on c_kv, and
//                                   compressed KV_lat[max_ctx, kv_lora + qk_rope] write (FP16 or Q8_0).
//   2. launch_mla_absorbed_decode : 128-GRF, 0-spill ESIMD Split-K MQA (H_kv=1, D_qk=576 -> D_v=512)
//                                   with shared-KV SLM staging across all H_local heads, causal
//                                   per-row pos+m masking, and 0-bitdiff M=1 vs M=4 row-0 determinism.
//   3. launch_mla_moe_route       : Unified deterministic GPU MoE router supporting:
//                                     - softmax (gating_func=1, DeepSeek-Coder-V2-Lite)
//                                     - sigmoid + exp_probs_b noaux_tc (gating_func=2, GLM-4.7-Flash / DS-V3)
//                                     - softmax_weight (gating_func=3)
//                                     - sqrtsoftplus + exp_probs_b (gating_func=4, Phase-2 DeepSeek-V4.1)

#include "dispatch_m.hpp"
#include "platform.hpp"
#include "prof_hook.hpp"

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <sycl/ext/intel/experimental/esimd/math.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <vector>

namespace b70::mla {

namespace es  = sycl::ext::intel::esimd;
namespace esx = sycl::ext::intel::experimental::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;

// -----------------------------------------------------------------------------
// Common Enums & Configuration Structs
// -----------------------------------------------------------------------------

enum class MlaKvFormat : uint32_t {
    FP16 = 0, // Lossless: [max_ctx, 576] sycl::half (1152 B/token/layer)
    Q8_0 = 1, // Balanced: [max_ctx, 576] int8_t + [max_ctx, 18] sycl::half scales (612 B/token/layer)
};

// Matches llama_expert_gating_func_type
enum class MlaMoeGatingFunc : uint32_t {
    Softmax       = 1,
    Sigmoid       = 2,
    SoftmaxWeight = 3,
    SqrtSoftplus  = 4,
};

struct YarnRopeConfig {
    float theta                 = 10000.0f; // rope.freq_base
    float freq_scale            = 1.0f;     // 1.0f / yarn_factor (e.g. 1/40 for scaled YaRN, 1.0f unscaled)
    float ext_factor            = 0.0f;     // 0.0f = standard/linear scaled, >0 = YaRN ramp (e.g. 1.0f)
    float attn_factor           = 1.0f;     // mscale multiplier applied to cos/sin
    float beta_fast             = 32.0f;
    float beta_slow             = 1.0f;
    int   orig_ctx_len          = 4096;
    bool  yarn_truncate         = true;
    bool  apply_yarn_mscale_log = true;     // if true & ext_factor != 0: mscale *= 1 + 0.1*log(1/freq_scale)
};

namespace detail {

inline float yarn_corr_dim(int n_dims, int n_ctx_orig, float n_rot, float base) noexcept {
    constexpr float kTwoPi = 6.283185307179586476925286766559f;
    return static_cast<float>(n_dims) * std::log(static_cast<float>(n_ctx_orig) / (n_rot * kTwoPi))
           / (2.0f * std::log(base));
}

struct YarnResolvedParams {
    double theta;
    double freq_scale;
    float  ext_factor;
    float  corr_low;
    float  corr_high;
    double mscale;
};

inline YarnResolvedParams resolve_yarn_params(int rope_dim, const YarnRopeConfig& cfg) noexcept {
    YarnResolvedParams p{};
    p.theta      = static_cast<double>(cfg.theta);
    p.freq_scale = static_cast<double>(cfg.freq_scale);
    p.ext_factor = cfg.ext_factor;
    if (cfg.ext_factor != 0.0f) {
        float start = yarn_corr_dim(rope_dim, cfg.orig_ctx_len, cfg.beta_fast, cfg.theta);
        float end   = yarn_corr_dim(rope_dim, cfg.orig_ctx_len, cfg.beta_slow, cfg.theta);
        if (cfg.yarn_truncate) {
            start = std::floor(start);
            end   = std::ceil(end);
        }
        p.corr_low  = std::max(0.0f, start);
        p.corr_high = std::min(static_cast<float>(rope_dim - 1), end);
        double ms   = static_cast<double>(cfg.attn_factor);
        if (cfg.apply_yarn_mscale_log && cfg.freq_scale > 0.0f) {
            ms *= 1.0 + 0.1 * std::log(1.0 / p.freq_scale);
        }
        p.mscale = ms;
    } else {
        p.corr_low  = 0.0f;
        p.corr_high = 0.0f;
        p.mscale    = static_cast<double>(cfg.attn_factor);
    }
    return p;
}

inline int ddt_pos_offset(uint32_t pos_map4, int m) noexcept {
    return static_cast<int>((pos_map4 >> (4 * m)) & 0xFu);
}

// -----------------------------------------------------------------------------
// 1. Interleaved YaRN RoPE + Latent KV Write Kernels (GRF=128, 0 spills)
// -----------------------------------------------------------------------------

// Rotates Q_pe (interleaved pairs, neox=false) and K_pe, optionally RMSNorms c_kv,
// and writes [c_kv_normed (kv_lora_rank), k_pe_rotated (qk_rope)] into KV_lat.
// One subgroup (SG=16) handles 1 token row `m` for K_pe + c_kv, or Q heads are
// rotated in parallel across subgroups. Split into two small zero-spill kernels
// OR one unified kernel with `item` mapping `(m, head_or_kv)`:
//   idx < M * H_local : rotates Q head `h = idx % H_local` of token `m = idx / H_local`
//   idx >= M * H_local: rotates K_pe + writes c_kv/k_pe into KV_lat for token `m = idx - M * H_local`
// Using SG=16 (or SG=32? SG=16 fits Xe2 natively!):
//   - For Q head: 32 pairs (qk_rope=64) = 2 pairs per lane in SG=16!
//   - For KV token: 512 c_kv = 32 elems/lane; 64 k_pe = 2 pairs/lane!
//   - Q8_0 quant32: each lane holds 2 elements of a 32-elem block? Even simpler:
//     for 32-elem block b (0..17): process 2 elements per lane across SG=16 -> exact sg max!
template <MlaKvFormat KV_FMT, bool FUSE_KV_NORM>
struct MlaRopeKvWriteKernel {
    static constexpr int SG = 16;

    const float* Q_src;            // optional separate source; if nullptr, reads from Q_dst
    float*       Q_dst;            // nullable if H_local == 0
    const float* c_kv;             // [M, c_kv_stride] (normed unless FUSE_KV_NORM)
    const float* kv_a_norm_w;      // [kv_lora_rank] if FUSE_KV_NORM
    const float* k_pe;             // [M, k_pe_stride]
    const float* rope_factors;     // optional [qk_rope / 2]
    sycl::half*  kv_lat_f16;       // [max_ctx, kv_stride] if FP16
    int8_t*      kv_lat_q8;        // [max_ctx, kv_stride] if Q8_0
    sycl::half*  kv_lat_sc;        // [max_ctx, sc_stride] if Q8_0
    float*       c_kv_normed_out;  // optional [M, kv_lora_rank]
    float*       k_pe_out;         // optional [M, qk_rope]

    int      M;
    int      H_local;
    int      kv_lora_rank;
    int      qk_rope;
    int      q_head_stride;
    int      q_pe_offset;
    int      c_kv_stride;
    int      k_pe_stride;
    int      kv_stride;
    int      sc_stride;
    int      pos0;
    uint32_t pos_map4;
    float    rms_eps;
    YarnResolvedParams yarn;
    int      q_src_head_stride;    // Q_src layout (== q_head_stride / q_pe_offset when Q_src is nullptr)
    int      q_src_pe_offset;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<SG>
        };
    }

    static inline void quant_block32(const sycl::sub_group& sg, int lane, float x0, float x1,
                                     int8_t* dst, sycl::half* sc_dst) {
        const float a0 = sycl::fabs(x0), a1 = sycl::fabs(x1);
        const float amax = sycl::reduce_over_group(sg, (a1 > a0) ? a1 : a0, sycl::maximum<float>());
        const float d   = amax / 127.0f;
        const float inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
        int q0 = static_cast<int>(sycl::round(x0 * inv));
        int q1 = static_cast<int>(sycl::round(x1 * inv));
        if (q0 > 127) q0 = 127;
        if (q0 < -127) q0 = -127;
        if (q1 > 127) q1 = 127;
        if (q1 < -127) q1 = -127;
        dst[lane]      = static_cast<int8_t>(q0);
        dst[16 + lane] = static_cast<int8_t>(q1);
        if (lane == 0) *sc_dst = static_cast<sycl::half>(d);
    }

    inline void compute_rope_cs(int pos, int pair_idx, float& c_out, float& s_out) const {
        // Compute frequency & angle in FP64 so large pos (e.g. 8192+) preserves >1e-7 precision.
        const double freq_base_exp = -2.0 * static_cast<double>(pair_idx) / static_cast<double>(qk_rope);
        double freq = sycl::pow(yarn.theta, freq_base_exp);
        if (rope_factors != nullptr) {
            const double rf = static_cast<double>(rope_factors[pair_idx]);
            freq = (rf != 0.0) ? (freq / rf) : 0.0;
        }
        const double theta_extrap = static_cast<double>(pos) * freq;
        const double theta_interp = yarn.freq_scale * theta_extrap;
        double angle = theta_interp;
        if (yarn.ext_factor != 0.0f) {
            const float denom = sycl::fmax(0.001f, yarn.corr_high - yarn.corr_low);
            const float y     = (static_cast<float>(pair_idx) - yarn.corr_low) / denom;
            const double ramp_mix = static_cast<double>(1.0f - sycl::fmin(1.0f, sycl::fmax(0.0f, y)))
                                  * static_cast<double>(yarn.ext_factor);
            angle = theta_interp * (1.0 - ramp_mix) + theta_extrap * ramp_mix;
        }
        c_out = static_cast<float>(sycl::cos(angle) * yarn.mscale);
        s_out = static_cast<float>(sycl::sin(angle) * yarn.mscale);
    }

    void operator()(sycl::nd_item<1> it) const {
        auto sg         = it.get_sub_group();
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane  = static_cast<int>(sg.get_local_linear_id());
        const int idx   = static_cast<int>(it.get_group(0)) * 4 + sg_id;

        const int total_q = (Q_dst != nullptr) ? (M * H_local) : 0;
        if (idx >= total_q + M) return;

        const int half_rope = qk_rope / 2;

        if (idx < total_q) {
            const int m = idx / H_local;
            const int h = idx - m * H_local;
            const int rpos = pos0 + ((pos_map4 != 0u) ? ddt_pos_offset(pos_map4, m) : m);
            const size_t head_off = (static_cast<size_t>(m) * H_local + h) * q_head_stride + q_pe_offset;
            const float* src_p = (Q_src != nullptr)
                ? Q_src + (static_cast<size_t>(m) * H_local + h) * q_src_head_stride + q_src_pe_offset
                : Q_dst + head_off;
            float*       dst_p = Q_dst + head_off;

            for (int i = lane; i < half_rope; i += SG) {
                float c, s;
                compute_rope_cs(rpos, i, c, s);
                const float x0 = src_p[2 * i];
                const float x1 = src_p[2 * i + 1];
                dst_p[2 * i]     = x0 * c - x1 * s;
                dst_p[2 * i + 1] = x0 * s + x1 * c;
            }
            return;
        }

        // KV latent write + shared K_pe rotation for token `m`
        const int m    = idx - total_q;
        const int pos  = pos0 + m;
        const int rpos = pos0 + ((pos_map4 != 0u) ? ddt_pos_offset(pos_map4, m) : m);

        const float* c_src = c_kv + static_cast<size_t>(m) * c_kv_stride;
        float inv_rms = 1.0f;
        if constexpr (FUSE_KV_NORM) {
            float ss = 0.0f;
            for (int d = lane; d < kv_lora_rank; d += SG) {
                const float v = c_src[d];
                ss += v * v;
            }
            ss = sycl::reduce_over_group(sg, ss, sycl::plus<float>());
            inv_rms = sycl::rsqrt(ss / static_cast<float>(kv_lora_rank) + rms_eps);
        }

        const size_t kv_row_off = static_cast<size_t>(pos) * kv_stride;
        // 1. Write c_kv_normed (0 .. kv_lora_rank - 1)
        if constexpr (KV_FMT == MlaKvFormat::FP16) {
            sycl::half* dst_f16 = kv_lat_f16 + kv_row_off;
            float*      dst_f32 = c_kv_normed_out ? (c_kv_normed_out + static_cast<size_t>(m) * kv_lora_rank) : nullptr;
            for (int d = lane; d < kv_lora_rank; d += SG) {
                float v = c_src[d];
                if constexpr (FUSE_KV_NORM) {
                    v *= inv_rms * (kv_a_norm_w ? kv_a_norm_w[d] : 1.0f);
                }
                dst_f16[d] = static_cast<sycl::half>(v);
                if (dst_f32 != nullptr) dst_f32[d] = v;
            }
        } else {
            int8_t*     dst_q8  = kv_lat_q8 + kv_row_off;
            sycl::half* dst_sc  = kv_lat_sc + static_cast<size_t>(pos) * sc_stride;
            float*      dst_f32 = c_kv_normed_out ? (c_kv_normed_out + static_cast<size_t>(m) * kv_lora_rank) : nullptr;
            for (int b = 0; b < kv_lora_rank / 32; ++b) {
                const int d0 = b * 32 + lane;
                const int d1 = d0 + 16;
                float v0 = c_src[d0];
                float v1 = c_src[d1];
                if constexpr (FUSE_KV_NORM) {
                    v0 *= inv_rms * (kv_a_norm_w ? kv_a_norm_w[d0] : 1.0f);
                    v1 *= inv_rms * (kv_a_norm_w ? kv_a_norm_w[d1] : 1.0f);
                }
                if (dst_f32 != nullptr) {
                    dst_f32[d0] = v0;
                    dst_f32[d1] = v1;
                }
                quant_block32(sg, lane, v0, v1, dst_q8 + b * 32, dst_sc + b);
            }
        }

        // 2. Rotate K_pe (interleaved pairs) and write to tail [kv_lora_rank .. kv_lora_rank + qk_rope - 1]
        const float* k_src  = k_pe + static_cast<size_t>(m) * k_pe_stride;
        float*       k_f32  = k_pe_out ? (k_pe_out + static_cast<size_t>(m) * qk_rope) : nullptr;
        if constexpr (KV_FMT == MlaKvFormat::FP16) {
            sycl::half* dst_f16 = kv_lat_f16 + kv_row_off + kv_lora_rank;
            for (int i = lane; i < half_rope; i += SG) {
                float c, s;
                compute_rope_cs(rpos, i, c, s);
                const float x0 = k_src[2 * i];
                const float x1 = k_src[2 * i + 1];
                const float y0 = x0 * c - x1 * s;
                const float y1 = x0 * s + x1 * c;
                dst_f16[2 * i]     = static_cast<sycl::half>(y0);
                dst_f16[2 * i + 1] = static_cast<sycl::half>(y1);
                if (k_f32 != nullptr) {
                    k_f32[2 * i]     = y0;
                    k_f32[2 * i + 1] = y1;
                }
            }
        } else {
            int8_t*     dst_q8 = kv_lat_q8 + kv_row_off + kv_lora_rank;
            sycl::half* dst_sc = kv_lat_sc + static_cast<size_t>(pos) * sc_stride + (kv_lora_rank / 32);
            // Process 32 elements = 16 interleaved pairs per block across SG=16!
            // Lane `lane` rotates pair `b * 16 + lane` -> elements (2*lane, 2*lane+1) of block `b`.
            // Gather across sub-group (lane < 8 gets first 16 elements? No, shuffle_xor/select_from_group
            // rearranges (2*lane, 2*lane+1) to (lane, lane+16) or we compute elements directly!).
            for (int b = 0; b < qk_rope / 32; ++b) {
                const int pair_idx = b * 16 + lane;
                float c, s;
                compute_rope_cs(rpos, pair_idx, c, s);
                const float x0 = k_src[2 * pair_idx];
                const float x1 = k_src[2 * pair_idx + 1];
                const float y0 = x0 * c - x1 * s;
                const float y1 = x0 * s + x1 * c;
                if (k_f32 != nullptr) {
                    k_f32[2 * pair_idx]     = y0;
                    k_f32[2 * pair_idx + 1] = y1;
                }
                const float ay0 = sycl::fabs(y0), ay1 = sycl::fabs(y1);
                const float amax = sycl::reduce_over_group(sg, (ay1 > ay0) ? ay1 : ay0, sycl::maximum<float>());
                const float d   = amax / 127.0f;
                const float inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
                int q0 = static_cast<int>(sycl::round(y0 * inv));
                int q1 = static_cast<int>(sycl::round(y1 * inv));
                if (q0 > 127) q0 = 127;
                if (q0 < -127) q0 = -127;
                if (q1 > 127) q1 = 127;
                if (q1 < -127) q1 = -127;
                dst_q8[b * 32 + 2 * lane]     = static_cast<int8_t>(q0);
                dst_q8[b * 32 + 2 * lane + 1] = static_cast<int8_t>(q1);
                if (lane == 0) dst_sc[b] = static_cast<sycl::half>(d);
            }
        }
    }
};

// -----------------------------------------------------------------------------
// 2. Absorbed-Latent MLA Split-K Decode Attention (D_qk=576 -> D_v=512, H_kv=1)
// -----------------------------------------------------------------------------

// Pure M-invariant split block size depending ONLY on row0_len (= pos0 + 1)
// so M=1 and M=4 row-0 execute identical splits and produce 0-bitdiff output.
// Every block size >= 16 is a multiple of BK=16 so each split processes full tiles
// except the final boundary.
inline int mla_split_block_size(int row0_len) noexcept {
    if (row0_len <= 128)  return 16;   // up to 8 splits
    if (row0_len <= 512)  return 16;   // up to 32 splits
    if (row0_len <= 1024) return 32;   // 17..32 splits
    if (row0_len <= 2048) return 64;   // 17..32 splits
    if (row0_len <= 4096) return 128;  // 17..32 splits
    const int blk = (row0_len + 31) / 32;
    return ((blk + 15) / 16) * 16;     // <= 32 splits, multiple of 16
}

class MlaSplitKScratchPool {
    struct Entry {
        sycl::device dev;
        sycl::context ctx;
        sycl::queue queue;
        float* ptr = nullptr;
        size_t cap = 0;
        Entry(sycl::device d, sycl::context c, sycl::queue q)
            : dev(std::move(d)), ctx(std::move(c)), queue(std::move(q)) {}
    };
    std::mutex mu;
    std::vector<std::unique_ptr<Entry>> entries;

public:
    ~MlaSplitKScratchPool() {
        for (auto& e : entries) {
            try { e->queue.wait(); } catch (...) {}
            if (e->ptr) { try { sycl::free(e->ptr, e->ctx); } catch (...) {} }
        }
    }

    float* acquire(sycl::queue& q, size_t floats) {
        constexpr size_t DEFAULT_CAP_FLOATS = 4u * 1024u * 1024u; // 16 MiB/device
        const size_t want = std::max(floats, DEFAULT_CAP_FLOATS);
        const auto dev = q.get_device();
        const auto ctx = q.get_context();
        for (;;) {
            std::optional<sycl::queue> wait_q;
            {
                std::lock_guard<std::mutex> lock(mu);
                Entry* found = nullptr;
                for (auto& e : entries) {
                    if (e->dev == dev && e->ctx == ctx) { found = e.get(); break; }
                }
                if (!found) {
                    entries.push_back(std::make_unique<Entry>(dev, ctx, q));
                    found = entries.back().get();
                }
                if (found->cap >= floats && found->queue == q) return found->ptr;
                if (found->ptr) {
                    wait_q.emplace(found->queue);
                } else {
                    found->queue = q;
                    found->ptr = sycl::malloc_device<float>(want, q);
                    if (!found->ptr) throw std::runtime_error("MlaSplitKScratchPool allocation failed");
                    found->cap = want;
                    return found->ptr;
                }
            }
            if (wait_q.has_value()) {
                wait_q->wait();
                if (*wait_q != q) q.wait();
                std::lock_guard<std::mutex> lock(mu);
                Entry* found = nullptr;
                for (auto& e : entries) {
                    if (e->dev == dev && e->ctx == ctx) { found = e.get(); break; }
                }
                if (!found) continue;
                if (found->cap < floats) {
                    if (found->ptr) {
                        sycl::free(found->ptr, found->ctx);
                        found->ptr = nullptr;
                        found->cap = 0;
                    }
                    found->queue = q;
                    found->ptr = sycl::malloc_device<float>(want, q);
                    if (!found->ptr) throw std::runtime_error("MlaSplitKScratchPool resize failed");
                    found->cap = want;
                    return found->ptr;
                }
                if (found->queue == *wait_q) {
                    found->queue = q;
                    return found->ptr;
                }
            }
        }
    }
};

inline MlaSplitKScratchPool& mla_splitk_scratch_pool() {
    static MlaSplitKScratchPool pool;
    return pool;
}

// ESIMD Split-K Partial Attention Kernel (D_NOPE=512, D_ROPE=64, BK=16 keys/tile):
//   - Workgroup = WG_Q * 16 ESIMD threads (`16` threads across D: 32 NOPE + 4 ROPE dims/thread).
//   - WG_Q = 4 (64 threads) or 5 (80 threads). Each Q-group owns `HEADS_PER_QG` heads x `M_ROWS` rows
//     (`NQ_MAX = M_ROWS * HEADS_PER_QG <= 10`, guaranteed <= 16 so every query gets its own `ds` softmax owner!).
//   - Stages BK=16 keys of KV_lat once from DRAM into SLM:
//       FP16 mode: SLM_NOPE[16][512] sycl::half (16 KB) + SLM_ROPE[16][64] float (4 KB)
//       Q8_0 mode: SLM_NOPE[16][512] float (32 KB) + SLM_ROPE[16][64] float (4 KB)
//   - Exact FP32 Q*K, online softmax, and P*V accumulation. 0 spills, grf_size<128>.
template <MlaKvFormat KV_FMT, int WG_Q, int HEADS_PER_QG, int M_ROWS, bool WRITE_FINAL>
struct MlaAbsorbedDecodePartKernel {
    static constexpr int WG_D        = 16;
    static constexpr int WG_THREADS  = WG_Q * WG_D;
    static constexpr int BK          = 16;
    static constexpr int D_NOPE      = 512;
    static constexpr int D_ROPE      = 64;
    static constexpr int D_TOTAL     = D_NOPE + D_ROPE; // 576
    static constexpr int D_SLICE     = D_NOPE / WG_D;   // 32
    static constexpr int R_SLICE     = D_ROPE / WG_D;   // 4
    static constexpr int NQ_MAX      = M_ROWS * HEADS_PER_QG;
    static_assert(NQ_MAX <= WG_D, "Each Q-group must have at most 16 queries");

    // SLM layout (all 64-byte aligned segments):
    //   SLM_NOPE  : BK * D_NOPE * (FP16 ? 2 : 4)
    //   SLM_ROPE  : BK * D_ROPE * 4
    //   SLM_SCORES: WG_Q * NQ_MAX * WG_D * BK * 4
    //   SLM_P     : WG_Q * NQ_MAX * BK * 4
    //   SLM_ALPHA : WG_Q * NQ_MAX * 4
    static constexpr uint32_t NOPE_ROW_BYTES  = static_cast<uint32_t>(D_NOPE * (KV_FMT == MlaKvFormat::FP16 ? 2 : 4));
    static constexpr uint32_t SLM_NOPE_OFF    = 0u;
    static constexpr uint32_t SLM_NOPE_BYTES  = static_cast<uint32_t>(BK) * NOPE_ROW_BYTES;
    static constexpr uint32_t SLM_ROPE_OFF    = SLM_NOPE_OFF + SLM_NOPE_BYTES;
    static constexpr uint32_t SLM_ROPE_BYTES  = static_cast<uint32_t>(BK * D_ROPE * 4);
    static constexpr uint32_t SLM_SCORE_OFF   = SLM_ROPE_OFF + SLM_ROPE_BYTES;
    static constexpr uint32_t SLM_SCORE_BYTES = static_cast<uint32_t>(WG_Q * NQ_MAX * WG_D * BK * 4);
    static constexpr uint32_t SLM_P_OFF       = SLM_SCORE_OFF + SLM_SCORE_BYTES;
    static constexpr uint32_t SLM_P_BYTES     = static_cast<uint32_t>(WG_Q * NQ_MAX * BK * 4);
    static constexpr uint32_t SLM_ALPHA_OFF   = SLM_P_OFF + SLM_P_BYTES;
    static constexpr uint32_t SLM_ALPHA_BYTES = static_cast<uint32_t>(WG_Q * NQ_MAX * 4);
    static constexpr uint32_t SLM_TOTAL_BYTES = SLM_ALPHA_OFF + SLM_ALPHA_BYTES;
    static_assert(SLM_TOTAL_BYTES <= 131072u, "SLM budget exceeded 128 KiB");

    const float*      Q;          // [M, H_local, D_TOTAL]
    const sycl::half* kv_lat_f16; // [max_ctx, kv_stride]
    const int8_t*     kv_lat_q8;  // [max_ctx, kv_stride]
    const sycl::half* kv_lat_sc;  // [max_ctx, sc_stride]
    float*            part_o;     // [M, H_local, n_splits, D_NOPE] or final out if WRITE_FINAL
    float*            part_ms;    // [M, H_local, n_splits, 2] (unused if WRITE_FINAL)
    int   M;
    int   pos0;
    int   H_local;
    int   n_splits;
    int   block;
    int   kv_stride;
    int   sc_stride;
    float scale;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>
        };
    }

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<SLM_TOTAL_BYTES>();

        const int tid    = static_cast<int>(it.get_local_id(1));
        const int qg     = tid >> 4;
        const int ds     = tid & 15;
        const int sp     = static_cast<int>(it.get_group(0)) % n_splits;
        const int m_blk  = static_cast<int>(it.get_group(0)) / n_splits;
        const int m_base = m_blk * M_ROWS;
        const int m_cnt  = (M - m_base < M_ROWS) ? (M - m_base) : M_ROWS;

        const int k0 = sp * block;
        const int wg_max_end = pos0 + (m_base + m_cnt);
        const int wg_k1 = (wg_max_end < k0 + block) ? wg_max_end : (k0 + block);

        if (k0 >= wg_k1) {
            if constexpr (!WRITE_FINAL) {
                for (int mr = 0; mr < m_cnt; ++mr) {
                    const int m = m_base + mr;
                    for (int hc = 0; hc < HEADS_PER_QG; ++hc) {
                        const int h = qg * HEADS_PER_QG + hc;
                        if (h < H_local) {
                            const size_t part_idx = (static_cast<size_t>(m) * H_local + h) * n_splits + sp;
                            es::simd<float, D_SLICE> zeros = 0.0f;
                            es::block_store<float, D_SLICE>(part_o + part_idx * D_NOPE + ds * D_SLICE, zeros);
                            if (ds == 0) {
                                part_ms[part_idx * 2 + 0] = -1e38f;
                                part_ms[part_idx * 2 + 1] = 0.0f;
                            }
                        }
                    }
                }
            }
            return;
        }

        // Load thread's slice of Q and initialize acc/softmax state for its NQ_MAX queries
        es::simd<float, D_SLICE> q_nope[NQ_MAX];
        es::simd<float, R_SLICE> q_rope[NQ_MAX];
        es::simd<float, D_SLICE> acc[NQ_MAX];
        #pragma unroll
        for (int q_i = 0; q_i < NQ_MAX; ++q_i) {
            const int mr = q_i / HEADS_PER_QG;
            const int hc = q_i - mr * HEADS_PER_QG;
            const int h  = qg * HEADS_PER_QG + hc;
            acc[q_i] = 0.0f;
            if (mr < m_cnt && h < H_local) {
                const float* qp = Q + (static_cast<size_t>(m_base + mr) * H_local + h) * D_TOTAL;
                q_nope[q_i] = es::block_load<float, D_SLICE>(qp + ds * D_SLICE);
                q_rope[q_i] = es::block_load<float, R_SLICE>(qp + D_NOPE + ds * R_SLICE);
            } else {
                q_nope[q_i] = 0.0f;
                q_rope[q_i] = 0.0f;
            }
        }

        float my_m_run = -std::numeric_limits<float>::infinity();
        float my_l_run = 0.0f;
        const int my_mr  = ds / HEADS_PER_QG;
        const int my_hc  = ds - my_mr * HEADS_PER_QG;
        const int my_h   = qg * HEADS_PER_QG + my_hc;
        const int my_end = (ds < NQ_MAX && my_mr < m_cnt && my_h < H_local) ? (pos0 + (m_base + my_mr) + 1) : 0;

        for (int k_base = k0; k_base < wg_k1; k_base += BK) {
            const int n_tile_keys = (wg_k1 - k_base < BK) ? (wg_k1 - k_base) : BK;
            if constexpr (KV_FMT == MlaKvFormat::FP16) {
                if (tid < 64) {
                    const int k_local = tid >> 2;
                    const int k_chunk = tid & 3;
                    const int t = k_base + (k_local < n_tile_keys ? k_local : (n_tile_keys - 1));
                    const uint32_t* src = reinterpret_cast<const uint32_t*>(
                        kv_lat_f16 + static_cast<size_t>(t) * kv_stride + k_chunk * 128);
                    es::simd<uint32_t, 64> v = es::block_load<uint32_t, 64>(src);
                    const uint32_t slm_dst = SLM_NOPE_OFF + static_cast<uint32_t>(k_local) * NOPE_ROW_BYTES
                                           + static_cast<uint32_t>(k_chunk) * 256u;
                    es::slm_block_store<uint32_t, 64>(slm_dst, v);
                }
                if (tid < 16) {
                    const int t = k_base + (tid < n_tile_keys ? tid : (n_tile_keys - 1));
                    const uint32_t* src = reinterpret_cast<const uint32_t*>(
                        kv_lat_f16 + static_cast<size_t>(t) * kv_stride + D_NOPE);
                    es::simd<uint32_t, 32> raw = es::block_load<uint32_t, 32>(src);
                    es::simd<sycl::half, 64> h64 = raw.template bit_cast_view<sycl::half>();
                    es::simd<float, 64> f64(h64);
                    const uint32_t slm_dst = SLM_ROPE_OFF + static_cast<uint32_t>(tid * D_ROPE * 4);
                    es::slm_block_store<float, 64>(slm_dst, f64);
                }
            } else {
                if (tid < 64) {
                    const int k_local = tid >> 2;
                    const int k_chunk = tid & 3;
                    const int t = k_base + (k_local < n_tile_keys ? k_local : (n_tile_keys - 1));
                    const uint32_t* q_src = reinterpret_cast<const uint32_t*>(
                        kv_lat_q8 + static_cast<size_t>(t) * kv_stride + k_chunk * 128);
                    const sycl::half* sc_src = kv_lat_sc + static_cast<size_t>(t) * sc_stride + k_chunk * 4;
                    es::simd<uint32_t, 32> q_raw = es::block_load<uint32_t, 32>(q_src);
                    auto q_i8 = q_raw.template bit_cast_view<int8_t>();
                    es::simd<float, 128> f128;
                    #pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        const float sc = static_cast<float>(sc_src[b]);
                        f128.template select<32, 1>(b * 32) =
                            es::simd<float, 32>(q_i8.template select<32, 1>(b * 32)) * sc;
                    }
                    const uint32_t slm_dst = SLM_NOPE_OFF + static_cast<uint32_t>(k_local) * NOPE_ROW_BYTES
                                           + static_cast<uint32_t>(k_chunk) * 512u;
                    es::slm_block_store<float, 64>(slm_dst + 0u,   f128.template select<64, 1>(0));
                    es::slm_block_store<float, 64>(slm_dst + 256u, f128.template select<64, 1>(64));
                }
                if (tid < 16) {
                    const int t = k_base + (tid < n_tile_keys ? tid : (n_tile_keys - 1));
                    const uint32_t* q_src = reinterpret_cast<const uint32_t*>(
                        kv_lat_q8 + static_cast<size_t>(t) * kv_stride + D_NOPE);
                    const sycl::half* sc_src = kv_lat_sc + static_cast<size_t>(t) * sc_stride + (D_NOPE / 32);
                    es::simd<uint32_t, 16> q_raw = es::block_load<uint32_t, 16>(q_src);
                    auto q_i8 = q_raw.template bit_cast_view<int8_t>();
                    es::simd<float, 64> f64;
                    #pragma unroll
                    for (int b = 0; b < 2; ++b) {
                        const float sc = static_cast<float>(sc_src[b]);
                        f64.template select<32, 1>(b * 32) =
                            es::simd<float, 32>(q_i8.template select<32, 1>(b * 32)) * sc;
                    }
                    const uint32_t slm_dst = SLM_ROPE_OFF + static_cast<uint32_t>(tid * D_ROPE * 4);
                    es::slm_block_store<float, 64>(slm_dst, f64);
                }
            }
            es::barrier();

            // 1. Q.K across n_tile_keys keys -> accumulate into per-query partial scores
            es::simd<float, BK> sc[NQ_MAX];
            #pragma unroll
            for (int q_i = 0; q_i < NQ_MAX; ++q_i) sc[q_i] = 0.0f;

            for (int t = 0; t < n_tile_keys; ++t) {
                es::simd<float, D_SLICE> kn;
                if constexpr (KV_FMT == MlaKvFormat::FP16) {
                    kn = es::simd<float, D_SLICE>(es::slm_block_load<sycl::half, D_SLICE>(
                        SLM_NOPE_OFF + static_cast<uint32_t>(t) * NOPE_ROW_BYTES + static_cast<uint32_t>(ds) * 64u));
                } else {
                    kn = es::slm_block_load<float, D_SLICE>(
                        SLM_NOPE_OFF + static_cast<uint32_t>(t) * NOPE_ROW_BYTES + static_cast<uint32_t>(ds) * 128u);
                }
                const es::simd<float, R_SLICE> kr = es::slm_block_load<float, R_SLICE>(
                    SLM_ROPE_OFF + static_cast<uint32_t>(t * D_ROPE * 4 + ds * R_SLICE * 4));

                #pragma unroll
                for (int q_i = 0; q_i < NQ_MAX; ++q_i) {
                    const es::simd<float, D_SLICE> dn = q_nope[q_i] * kn;
                    const es::simd<float, R_SLICE> dr = q_rope[q_i] * kr;
                    sc[q_i][t] = es::reduce<float>(dn, std::plus<>{}) + es::reduce<float>(dr, std::plus<>{});
                }
            }

            // Store scores to SLM: [qg][q_i][ds][BK]
            #pragma unroll
            for (int q_i = 0; q_i < NQ_MAX; ++q_i) {
                const uint32_t off = SLM_SCORE_OFF
                    + static_cast<uint32_t>(((qg * NQ_MAX + q_i) * WG_D + ds) * BK * 4);
                es::slm_block_store<float, BK>(off, sc[q_i]);
            }
            es::barrier();

            // 2. Softmax owner thread `ds == q_i` reduces across 16 D-slices and updates online state
            if (ds < NQ_MAX && my_end > k_base) {
                const int n_my_keys = (my_end - k_base < n_tile_keys) ? (my_end - k_base) : n_tile_keys;
                es::simd<float, BK> s_vec = 0.0f;
                const uint32_t q_slm_base = SLM_SCORE_OFF + static_cast<uint32_t>((qg * NQ_MAX + ds) * WG_D * BK * 4);
                #pragma unroll
                for (int d_it = 0; d_it < WG_D; ++d_it) {
                    s_vec += es::slm_block_load<float, BK>(q_slm_base + static_cast<uint32_t>(d_it * BK * 4));
                }
                s_vec *= scale;
                const es::simd<int32_t, BK> tidx(0, 1);
                s_vec.merge(-std::numeric_limits<float>::infinity(), tidx >= n_my_keys);

                const float block_max = es::hmax<float>(s_vec);
                const float new_max   = (block_max > my_m_run) ? block_max : my_m_run;
                const float alpha     = (my_l_run > 0.0f)
                    ? ((my_m_run == new_max) ? 1.0f : sycl::exp(my_m_run - new_max))
                    : 0.0f;

                es::simd<float, BK> p_vec = es::exp(s_vec - new_max);
                p_vec.merge(0.0f, tidx >= n_my_keys);
                const float block_sum = es::reduce<float>(p_vec, std::plus<>{});
                my_l_run = my_l_run * alpha + block_sum;
                my_m_run = new_max;

                const uint32_t p_off = SLM_P_OFF + static_cast<uint32_t>((qg * NQ_MAX + ds) * BK * 4);
                es::slm_block_store<float, BK>(p_off, p_vec);
                es::slm_scalar_store<float>(SLM_ALPHA_OFF + static_cast<uint32_t>((qg * NQ_MAX + ds) * 4), alpha);
            }
            es::barrier();

            // 3. P.V update: per-query exact causal key count (preserves M=1 vs M=4 row-0 0-bitdiff!)
            #pragma unroll
            for (int q_i = 0; q_i < NQ_MAX; ++q_i) {
                const int mr = q_i / HEADS_PER_QG;
                const int hc = q_i - mr * HEADS_PER_QG;
                const int h  = qg * HEADS_PER_QG + hc;
                if (mr >= m_cnt || h >= H_local) continue;
                const int q_end = pos0 + (m_base + mr) + 1;
                if (q_end <= k_base) continue;
                const int n_q_keys = (q_end - k_base < n_tile_keys) ? (q_end - k_base) : n_tile_keys;

                const float alpha = es::slm_scalar_load<float>(
                    SLM_ALPHA_OFF + static_cast<uint32_t>((qg * NQ_MAX + q_i) * 4));
                acc[q_i] *= alpha;
                const es::simd<float, BK> p_vec = es::slm_block_load<float, BK>(
                    SLM_P_OFF + static_cast<uint32_t>((qg * NQ_MAX + q_i) * BK * 4));
                for (int t = 0; t < n_q_keys; ++t) {
                    es::simd<float, D_SLICE> vn;
                    if constexpr (KV_FMT == MlaKvFormat::FP16) {
                        vn = es::simd<float, D_SLICE>(es::slm_block_load<sycl::half, D_SLICE>(
                            SLM_NOPE_OFF + static_cast<uint32_t>(t) * NOPE_ROW_BYTES + static_cast<uint32_t>(ds) * 64u));
                    } else {
                        vn = es::slm_block_load<float, D_SLICE>(
                            SLM_NOPE_OFF + static_cast<uint32_t>(t) * NOPE_ROW_BYTES + static_cast<uint32_t>(ds) * 128u);
                    }
                    acc[q_i] = esx::fma(vn, es::simd<float, D_SLICE>(p_vec[t]), acc[q_i]);
                }
            }
            es::barrier();
        }

        // Write outputs
        if constexpr (WRITE_FINAL) {
            // Single-split fast path: normalize in-place and write directly to `out`
            if (ds < NQ_MAX) {
                const float inv_l = (my_l_run > 0.0f) ? (1.0f / my_l_run) : 0.0f;
                es::slm_scalar_store<float>(SLM_ALPHA_OFF + static_cast<uint32_t>((qg * NQ_MAX + ds) * 4), inv_l);
            }
            es::barrier();
            #pragma unroll
            for (int q_i = 0; q_i < NQ_MAX; ++q_i) {
                const int mr = q_i / HEADS_PER_QG;
                const int hc = q_i - mr * HEADS_PER_QG;
                const int h  = qg * HEADS_PER_QG + hc;
                if (mr < m_cnt && h < H_local) {
                    const float inv_l = es::slm_scalar_load<float>(
                        SLM_ALPHA_OFF + static_cast<uint32_t>((qg * NQ_MAX + q_i) * 4));
                    const size_t head_idx = static_cast<size_t>(m_base + mr) * H_local + h;
                    es::block_store<float, D_SLICE>(part_o + head_idx * D_NOPE + ds * D_SLICE, acc[q_i] * inv_l);
                }
            }
        } else {
            #pragma unroll
            for (int q_i = 0; q_i < NQ_MAX; ++q_i) {
                const int mr = q_i / HEADS_PER_QG;
                const int hc = q_i - mr * HEADS_PER_QG;
                const int h  = qg * HEADS_PER_QG + hc;
                if (mr < m_cnt && h < H_local) {
                    const size_t part_idx = (static_cast<size_t>(m_base + mr) * H_local + h) * n_splits + sp;
                    es::block_store<float, D_SLICE>(part_o + part_idx * D_NOPE + ds * D_SLICE, acc[q_i]);
                }
            }
            if (ds < NQ_MAX && my_mr < m_cnt && my_h < H_local) {
                const size_t part_idx = (static_cast<size_t>(m_base + my_mr) * H_local + my_h) * n_splits + sp;
                const bool empty = (k0 >= my_end);
                part_ms[part_idx * 2 + 0] = empty ? -1e38f : my_m_run;
                part_ms[part_idx * 2 + 1] = empty ? 0.0f   : my_l_run;
            }
        }
    }
};

// High-Throughput XMX DPAS Split-K Partial Kernel (D_NOPE=512, D_ROPE=64, BK=16 keys/tile):
//   - Splits D across 8 threads (`ds=0..7`: 4 NOPE tiles = 64 dims/thread, plus ds<4 owns 1 ROPE tile = 16 dims).
//   - Each Q-group `qg` computes 8 query rows (`xmx::dpas<8, 8, float>`), split into `Q_hi + Q_lo` and
//     `P_hi + P_lo` (21+ bits effective mantissa -> min_cos >= 0.99999999 lossless!).
//   - Stages KV_lat[16, 576] ONCE per WG into SLM_K (18 KB) and SLM_V (16 KB) via Xe2 hardware lsc_load_2d.
//   - Q-groups are ordered `[m_local][h_group]` so row 0 in M=4 executes identically to M=1 (0-bitdiff!).
template <MlaKvFormat KV_FMT, int H_GROUPS, int M_ROWS, bool WRITE_FINAL>
struct MlaAbsorbedDecodeDpasPartKernel {
    static constexpr int D_SLICES   = 8;
    static constexpr int RC         = 8;
    static constexpr int BK         = 16;
    static constexpr int D_NOPE     = 512;
    static constexpr int D_ROPE     = 64;
    static constexpr int D_TOTAL    = D_NOPE + D_ROPE; // 576
    static constexpr int WG_Q       = H_GROUPS * M_ROWS;
    static constexpr int WG_THREADS = WG_Q * D_SLICES;
    static_assert(WG_THREADS <= 64, "Xe2 ESIMD max WG size is 64");

    // SLM layout:
    //   SLM_K     : 36 tiles x 512 B = 18,432 B
    //   SLM_V     : 32 tiles x 512 B = 16,384 B
    //   SLM_SCORES: WG_Q x 8 rows x 8 ds x 16 floats = WG_Q * 4,096 B
    //   SLM_P_HI  : WG_Q x 128 halfs = WG_Q * 256 B
    //   SLM_P_LO  : WG_Q x 128 halfs = WG_Q * 256 B
    //   SLM_ALPHA : WG_Q x 8 floats  = WG_Q * 32 B
    static constexpr uint32_t SLM_K_OFF      = 0u;
    static constexpr uint32_t SLM_K_BYTES    = 36u * 512u;
    static constexpr uint32_t SLM_V_OFF      = SLM_K_OFF + SLM_K_BYTES;
    static constexpr uint32_t SLM_V_BYTES    = 32u * 512u;
    static constexpr uint32_t SLM_SCORE_OFF  = SLM_V_OFF + SLM_V_BYTES;
    static constexpr uint32_t SLM_SCORE_BYTES = static_cast<uint32_t>(WG_Q) * 4096u;
    static constexpr uint32_t SLM_PHI_OFF    = SLM_SCORE_OFF + SLM_SCORE_BYTES;
    static constexpr uint32_t SLM_PHI_BYTES  = static_cast<uint32_t>(WG_Q) * 256u;
    static constexpr uint32_t SLM_PLO_OFF    = SLM_PHI_OFF + SLM_PHI_BYTES;
    static constexpr uint32_t SLM_ALPHA_BYTES = static_cast<uint32_t>(WG_Q) * 32u;

    const float*      Q;
    const sycl::half* kv_lat_f16;
    const int8_t*     kv_lat_q8;
    const sycl::half* kv_lat_sc;
    float*            part_o;
    float*            part_ms;
    int   M;
    int   pos0;
    int   H_local;
    int   n_splits;
    int   block;
    int   kv_stride;
    int   sc_stride;
    float scale;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>
        };
    }

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        const int group = static_cast<int>(it.get_group(0));
        run<true>(static_cast<int>(it.get_local_id(1)), group / n_splits, 0, group % n_splits);
    }

    // Decode packs the head groups into the WG and splits K. Prefill puts
    // the head group on the grid and visits the full causal prefix once.
    template <bool EXACT2>
    ESIMD_INLINE void run(int tid, int m_blk, int hg_base, int sp) const SYCL_ESIMD_FUNCTION {
        using hf = sycl::half;
        constexpr uint32_t SLM_ALPHA_OFF = SLM_PLO_OFF + (EXACT2 ? SLM_PHI_BYTES : 0u);
        constexpr uint32_t SLM_TOTAL_BYTES = SLM_ALPHA_OFF + SLM_ALPHA_BYTES;
        static_assert(SLM_TOTAL_BYTES <= 72u * 1024u);
        es::slm_init<SLM_TOTAL_BYTES>();

        const int qg     = tid >> 3;
        const int ds     = tid & 7;
        const int mr     = qg / H_GROUPS;
        const int hg     = hg_base + qg - mr * H_GROUPS;
        const int m_base = m_blk * M_ROWS;
        const int m_cnt  = (M - m_base < M_ROWS) ? (M - m_base) : M_ROWS;

        const int k0 = sp * block;
        const int wg_max_end = pos0 + (m_base + m_cnt);
        const int wg_k1 = (wg_max_end < k0 + block) ? wg_max_end : (k0 + block);

        if (k0 >= wg_k1) {
            if constexpr (!WRITE_FINAL) {
                if (mr < m_cnt) {
                    const int m = m_base + mr;
                    const int h0 = hg * RC;
                    for (int r = 0; r < RC; ++r) {
                        const int h = h0 + r;
                        if (h < H_local) {
                            const size_t part_idx = (static_cast<size_t>(m) * H_local + h) * n_splits + sp;
                            const es::simd<float, 16> z = 0.0f;
                            #pragma unroll
                            for (int dt = 0; dt < 4; ++dt) {
                                es::block_store<float, 16>(part_o + part_idx * D_NOPE + ds * 64 + dt * 16, z);
                            }
                            if (ds == 0) {
                                part_ms[part_idx * 2 + 0] = -1e38f;
                                part_ms[part_idx * 2 + 1] = 0.0f;
                            }
                        }
                    }
                }
            }
            return;
        }

        // Load Q rows [8 x 16] per tile for this Q-group, split into hi + lo FP16
        es::simd<hf, RC * 16> qn_hi[4], qn_lo[4];
        es::simd<hf, RC * 16> qr_hi, qr_lo;
        es::simd<float, RC * 16> acc[4];
        #pragma unroll
        for (int dt = 0; dt < 4; ++dt) acc[dt] = 0.0f;

        if (mr < m_cnt) {
            const int h0 = hg * RC;
            const float* q_m = Q + static_cast<size_t>(m_base + mr) * H_local * D_TOTAL;
            #pragma unroll
            for (int dt = 0; dt < 4; ++dt) {
                const int d = ds * 64 + dt * 16;
                #pragma unroll
                for (int r = 0; r < RC; ++r) {
                    const int h = h0 + r;
                    if (h < H_local) {
                        const es::simd<float, 16> qf = es::block_load<float, 16>(q_m + static_cast<size_t>(h) * D_TOTAL + d);
                        const es::simd<hf, 16> qh(qf);
                        qn_hi[dt].template select<16, 1>(r * 16) = qh;
                        if constexpr (EXACT2)
                            qn_lo[dt].template select<16, 1>(r * 16) = es::simd<hf, 16>(qf - es::simd<float, 16>(qh));
                    } else {
                        qn_hi[dt].template select<16, 1>(r * 16) = hf(0.0f);
                        if constexpr (EXACT2) qn_lo[dt].template select<16, 1>(r * 16) = hf(0.0f);
                    }
                }
            }
            if (ds < 4) {
                const int d = D_NOPE + ds * 16;
                #pragma unroll
                for (int r = 0; r < RC; ++r) {
                    const int h = h0 + r;
                    if (h < H_local) {
                        const es::simd<float, 16> qf = es::block_load<float, 16>(q_m + static_cast<size_t>(h) * D_TOTAL + d);
                        const es::simd<hf, 16> qh(qf);
                        qr_hi.template select<16, 1>(r * 16) = qh;
                        if constexpr (EXACT2)
                            qr_lo.template select<16, 1>(r * 16) = es::simd<hf, 16>(qf - es::simd<float, 16>(qh));
                    } else {
                        qr_hi.template select<16, 1>(r * 16) = hf(0.0f);
                        if constexpr (EXACT2) qr_lo.template select<16, 1>(r * 16) = hf(0.0f);
                    }
                }
            }
        }

        // Thread `ds` in `qg` owns softmax row `r = ds` (8 heads per Q-group -> 1-to-1!)
        const int my_h   = hg * RC + ds;
        const int my_end = (mr < m_cnt && my_h < H_local) ? (pos0 + (m_base + mr) + 1) : 0;
        float my_m_run   = -std::numeric_limits<float>::infinity();
        float my_l_run   = 0.0f;

        const unsigned surf_h = static_cast<unsigned>(wg_k1) - 1u;
        const unsigned pitch_f16 = static_cast<unsigned>(kv_stride * sizeof(hf)) - 1u;
        const unsigned pitch_q8  = static_cast<unsigned>(kv_stride) - 1u;
        const uint32_t* kv_u32   = reinterpret_cast<const uint32_t*>(kv_lat_f16);
        const uint32_t* q8_u32   = reinterpret_cast<const uint32_t*>(kv_lat_q8);
        const es::simd<int32_t, 16> cols(0, 1);

        for (int k_base = k0; k_base < wg_k1; k_base += BK) {
            const int n_tile_keys = (wg_k1 - k_base < BK) ? (wg_k1 - k_base) : BK;

            // 1. Cooperative Stage SLM_K (36 tiles x 512 B = 18 KB)
            for (int tile = tid; tile < 36; tile += WG_THREADS) {
                const int d = tile * 16;
                if constexpr (KV_FMT == MlaKvFormat::FP16) {
                    const es::simd<uint32_t, 128> raw = esx::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(
                        kv_u32, pitch_f16, surf_h, pitch_f16, d >> 1, k_base);
                    es::slm_block_store<uint32_t, 128>(SLM_K_OFF + static_cast<uint32_t>(tile * 512), raw);
                } else {
                    es::simd<uint32_t, 64> w = esx::lsc_load_2d<uint32_t, 4, 16, 1, true, false>(
                        q8_u32, pitch_q8, surf_h, pitch_q8, d >> 2, k_base);
                    const int blk = d >> 5;
                    es::simd<uint32_t, 16> rows(static_cast<uint32_t>(k_base), 1u);
                    rows = es::min(rows, surf_h);
                    es::simd<uint16_t, 16> dh_u = es::gather<uint16_t, 16>(
                        reinterpret_cast<const uint16_t*>(kv_lat_sc + blk), rows * static_cast<uint32_t>(sc_stride * 2));
                    const es::simd<hf, 16> dh = dh_u.template bit_cast_view<hf>();
                    es::simd<hf, 256> b;
                    #pragma unroll
                    for (int g = 0; g < 4; ++g) {
                        const es::simd<uint32_t, 16> u = w.template select<16, 1>(g * 16);
                        b.template select<16, 2>(g * 64 + 0)  = es::simd<hf, 16>(es::simd<int8_t, 16>(u & 0xFFu)) * dh;
                        b.template select<16, 2>(g * 64 + 1)  = es::simd<hf, 16>(es::simd<int8_t, 16>((u >> 8) & 0xFFu)) * dh;
                        b.template select<16, 2>(g * 64 + 32) = es::simd<hf, 16>(es::simd<int8_t, 16>((u >> 16) & 0xFFu)) * dh;
                        b.template select<16, 2>(g * 64 + 33) = es::simd<hf, 16>(es::simd<int8_t, 16>(u >> 24)) * dh;
                    }
                    es::slm_block_store<hf, 256>(SLM_K_OFF + static_cast<uint32_t>(tile * 512), b);
                }
            }
            es::barrier();

            // 2. Q.K^T, with a second DPAS for Q_lo in split precision.
            if (mr < m_cnt) {
                es::simd<float, RC * 16> sc = 0.0f;
                #pragma unroll
                for (int dt = 0; dt < 4; ++dt) {
                    const int tile = ds * 4 + dt;
                    const es::simd<hf, 256> kb = es::slm_block_load<hf, 256>(
                        SLM_K_OFF + static_cast<uint32_t>(tile * 512));
                    sc = xmx::dpas<8, RC, float>(sc, kb, qn_hi[dt]);
                    if constexpr (EXACT2) sc = xmx::dpas<8, RC, float>(sc, kb, qn_lo[dt]);
                }
                if (ds < 4) {
                    const int tile = 32 + ds;
                    const es::simd<hf, 256> kb = es::slm_block_load<hf, 256>(
                        SLM_K_OFF + static_cast<uint32_t>(tile * 512));
                    sc = xmx::dpas<8, RC, float>(sc, kb, qr_hi);
                    if constexpr (EXACT2) sc = xmx::dpas<8, RC, float>(sc, kb, qr_lo);
                }
                #pragma unroll
                for (int r = 0; r < RC; ++r) {
                    const uint32_t off = SLM_SCORE_OFF
                        + static_cast<uint32_t>(((qg * RC + r) * D_SLICES + ds) * 16 * 4);
                    es::slm_block_store<float, 16>(off, sc.template select<16, 1>(r * 16));
                }
            }
            es::barrier();

            // 3. Cooperative Stage SLM_V (32 tiles x 512 B = 16 KB) + Softmax IN PARALLEL!
            for (int tile = tid; tile < 32; tile += WG_THREADS) {
                const int d = tile * 16;
                if constexpr (KV_FMT == MlaKvFormat::FP16) {
                    const es::simd<hf, 256> vb = esx::lsc_load_2d<hf, 16, 16, 1, false, true>(
                        kv_lat_f16, pitch_f16, surf_h, pitch_f16, d, k_base);
                    es::slm_block_store<hf, 256>(SLM_V_OFF + static_cast<uint32_t>(tile * 512), vb);
                } else {
                    es::simd<int8_t, 256> raw = esx::lsc_load_2d<int8_t, 16, 16, 1, false, false>(
                        kv_lat_q8, pitch_q8, surf_h, pitch_q8, d, k_base);
                    const int blk = d >> 5;
                    es::simd<uint32_t, 16> rows(static_cast<uint32_t>(k_base), 1u);
                    rows = es::min(rows, surf_h);
                    es::simd<uint16_t, 16> dh_u = es::gather<uint16_t, 16>(
                        reinterpret_cast<const uint16_t*>(kv_lat_sc + blk), rows * static_cast<uint32_t>(sc_stride * 2));
                    const es::simd<hf, 16> dh = dh_u.template bit_cast_view<hf>();
                    es::simd<hf, 256> b;
                    #pragma unroll
                    for (int p = 0; p < 8; ++p) {
                        const hf d0 = dh[2 * p];
                        const hf d1 = dh[2 * p + 1];
                        b.template select<16, 2>(p * 32) =
                            es::simd<hf, 16>(raw.template select<16, 1>((2 * p) * 16)) * d0;
                        b.template select<16, 2>(p * 32 + 1) =
                            es::simd<hf, 16>(raw.template select<16, 1>((2 * p + 1) * 16)) * d1;
                    }
                    es::slm_block_store<hf, 256>(SLM_V_OFF + static_cast<uint32_t>(tile * 512), b);
                }
            }

            if (mr < m_cnt) {
                es::simd<hf, 16> p_hi_row = hf(0.0f);
                es::simd<hf, 16> p_lo_row = hf(0.0f);
                float alpha = 1.0f;
                if (my_end > k_base) {
                    const int n_my_keys = (my_end - k_base < n_tile_keys) ? (my_end - k_base) : n_tile_keys;
                    es::simd<float, 16> s_vec = 0.0f;
                    const uint32_t s_base = SLM_SCORE_OFF + static_cast<uint32_t>((qg * RC + ds) * D_SLICES * 16 * 4);
                    #pragma unroll
                    for (int d_it = 0; d_it < D_SLICES; ++d_it) {
                        s_vec += es::slm_block_load<float, 16>(s_base + static_cast<uint32_t>(d_it * 16 * 4));
                    }
                    s_vec *= scale;
                    s_vec.merge(-std::numeric_limits<float>::infinity(), cols >= n_my_keys);

                    const float block_max = es::hmax<float>(s_vec);
                    const float new_max   = (block_max > my_m_run) ? block_max : my_m_run;
                    alpha = (my_l_run > 0.0f)
                        ? ((my_m_run == new_max) ? 1.0f : sycl::exp(my_m_run - new_max))
                        : 0.0f;

                    es::simd<float, 16> p_vec = es::exp(s_vec - new_max);
                    p_vec.merge(0.0f, cols >= n_my_keys);
                    my_l_run = my_l_run * alpha + es::reduce<float>(p_vec, std::plus<>{});
                    my_m_run = new_max;

                    p_hi_row = es::simd<hf, 16>(p_vec);
                    if constexpr (EXACT2) p_lo_row = es::simd<hf, 16>(p_vec - es::simd<float, 16>(p_hi_row));
                }
                es::slm_block_store<hf, 16>(SLM_PHI_OFF + static_cast<uint32_t>((qg * RC + ds) * 32), p_hi_row);
                if constexpr (EXACT2)
                    es::slm_block_store<hf, 16>(SLM_PLO_OFF + static_cast<uint32_t>((qg * RC + ds) * 32), p_lo_row);
                es::slm_scalar_store<float>(SLM_ALPHA_OFF + static_cast<uint32_t>((qg * RC + ds) * 4), alpha);
            }
            es::barrier();

            // 4. P.V, with a second DPAS for P_lo in split precision.
            if (mr < m_cnt) {
                const int row_end = pos0 + (m_base + mr) + 1;
                if (row_end > k_base) {
                    const es::simd<float, 8> alphas = es::slm_block_load<float, 8>(
                        SLM_ALPHA_OFF + static_cast<uint32_t>(qg * 32));
                    const es::simd<hf, RC * 16> p_hi = es::slm_block_load<hf, RC * 16>(
                        SLM_PHI_OFF + static_cast<uint32_t>(qg * 256));
                    es::simd<hf, RC * 16> p_lo;
                    if constexpr (EXACT2)
                        p_lo = es::slm_block_load<hf, RC * 16>(SLM_PLO_OFF + static_cast<uint32_t>(qg * 256));

                    #pragma unroll
                    for (int r = 0; r < RC; ++r) {
                        const float a = alphas[r];
                        if (a != 1.0f) {
                            #pragma unroll
                            for (int dt = 0; dt < 4; ++dt) acc[dt].template select<16, 1>(r * 16) *= a;
                        }
                    }

                    #pragma unroll
                    for (int dt = 0; dt < 4; ++dt) {
                        const int tile = ds * 4 + dt;
                        const es::simd<hf, 256> vb = es::slm_block_load<hf, 256>(
                            SLM_V_OFF + static_cast<uint32_t>(tile * 512));
                        acc[dt] = xmx::dpas<8, RC, float>(acc[dt], vb, p_hi);
                        if constexpr (EXACT2) acc[dt] = xmx::dpas<8, RC, float>(acc[dt], vb, p_lo);
                    }
                }
            }
            es::barrier();
        }

        // Write outputs
        if constexpr (WRITE_FINAL) {
            if (mr < m_cnt) {
                const float inv_l = (my_l_run > 0.0f) ? (1.0f / my_l_run) : 0.0f;
                es::slm_scalar_store<float>(SLM_ALPHA_OFF + static_cast<uint32_t>((qg * RC + ds) * 4), inv_l);
            }
            es::barrier();
            if (mr < m_cnt) {
                const es::simd<float, 8> invs = es::slm_block_load<float, 8>(
                    SLM_ALPHA_OFF + static_cast<uint32_t>(qg * 32));
                const int m = m_base + mr;
                const int h0 = hg * RC;
                #pragma unroll
                for (int r = 0; r < RC; ++r) {
                    const int h = h0 + r;
                    if (h < H_local) {
                        const float inv = invs[r];
                        const size_t head_idx = static_cast<size_t>(m) * H_local + h;
                        #pragma unroll
                        for (int dt = 0; dt < 4; ++dt) {
                            es::block_store<float, 16>(
                                part_o + head_idx * D_NOPE + ds * 64 + dt * 16,
                                acc[dt].template select<16, 1>(r * 16) * inv);
                        }
                    }
                }
            }
        } else {
            if (mr < m_cnt) {
                const int m = m_base + mr;
                const int h0 = hg * RC;
                #pragma unroll
                for (int r = 0; r < RC; ++r) {
                    const int h = h0 + r;
                    if (h < H_local) {
                        const size_t part_idx = (static_cast<size_t>(m) * H_local + h) * n_splits + sp;
                        #pragma unroll
                        for (int dt = 0; dt < 4; ++dt) {
                            es::block_store<float, 16>(
                                part_o + part_idx * D_NOPE + ds * 64 + dt * 16,
                                acc[dt].template select<16, 1>(r * 16));
                        }
                    }
                }
                if (my_h < H_local) {
                    const size_t part_idx = (static_cast<size_t>(m) * H_local + my_h) * n_splits + sp;
                    const bool empty = (k0 >= my_end);
                    part_ms[part_idx * 2 + 0] = empty ? -1e38f : my_m_run;
                    part_ms[part_idx * 2 + 1] = empty ? 0.0f   : my_l_run;
                }
            }
        }
    }
};

// Eight D slices per row fill the 64-thread WG at M_BLOCK=8. Two rows per
// thread would keep 104 GRFs live for Q and O alone even in one-pass mode.
template <MlaKvFormat KV_FMT, bool EXACT2, int M_BLOCK>
struct MlaAbsorbedPrefillDpasKernel : MlaAbsorbedDecodeDpasPartKernel<KV_FMT, 1, M_BLOCK, true> {
    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        const int hg = static_cast<int>(it.get_group(1));
        this->template run<EXACT2>(static_cast<int>(it.get_local_id(1)), static_cast<int>(it.get_group(0)), hg, 0);
    }
};

// ESIMD Split-K Merge Kernel (GRF=128, 0 spills):
// 16 ESIMD threads per `(m, h)` head (32 V-dims per thread), deterministic ascending `s` merge.
struct MlaAbsorbedDecodeMergeKernel {
    static constexpr int D_NOPE  = 512;
    static constexpr int WG_D    = 16;
    static constexpr int D_SLICE = D_NOPE / WG_D; // 32

    const float* part_o;
    const float* part_ms;
    float*       out;
    int H_local;
    int n_splits;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>
        };
    }

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        const int ds       = static_cast<int>(it.get_local_id(1));
        const int head_idx = static_cast<int>(it.get_group(0));
        const float* ms    = part_ms + static_cast<size_t>(head_idx) * n_splits * 2;
        const float* parts = part_o  + static_cast<size_t>(head_idx) * n_splits * D_NOPE;

        float g_max = -std::numeric_limits<float>::infinity();
        for (int s = 0; s < n_splits; ++s) {
            const float l_s = ms[s * 2 + 1];
            if (l_s > 0.0f) {
                const float m_s = ms[s * 2 + 0];
                if (m_s > g_max) g_max = m_s;
            }
        }

        float g_sum = 0.0f;
        es::simd<float, D_SLICE> acc = 0.0f;
        for (int s = 0; s < n_splits; ++s) {
            const float l_s = ms[s * 2 + 1];
            if (!(l_s > 0.0f)) continue;
            const float m_s = ms[s * 2 + 0];
            const float w   = (m_s == g_max) ? 1.0f : sycl::exp(m_s - g_max);
            g_sum += l_s * w;
            const es::simd<float, D_SLICE> po =
                es::block_load<float, D_SLICE>(parts + static_cast<size_t>(s) * D_NOPE + ds * D_SLICE);
            acc = esx::fma(po, es::simd<float, D_SLICE>(w), acc);
        }

        const float inv = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
        es::block_store<float, D_SLICE>(out + static_cast<size_t>(head_idx) * D_NOPE + ds * D_SLICE, acc * inv);
    }
};

// -----------------------------------------------------------------------------
// 3. Deterministic GPU MoE Router (softmax / noaux_tc sigmoid / sqrtsoftplus)
// -----------------------------------------------------------------------------

// Fast zero-barrier ESIMD router for E <= 64 (GLM-4.7-Flash, DeepSeek-Coder-V2-Lite):
// 1 ESIMD thread per token, full SIMD64 vector ops, grf_size<128>, 0 spills.
template <MlaMoeGatingFunc GF>
struct MlaMoeRoute64EsimdKernel {
    const float* logits;
    const float* gate_inp_bias;
    const float* exp_probs_b;
    int32_t*     out_ids;
    float*       out_wts;
    int          M, E, K;
    bool         norm_topk;
    float        routed_scaling_factor;
    float        norm_eps;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>
        };
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const int m = static_cast<int>(it.get_global_id(0));
        if (m >= M) return;
        const float* lm = logits + static_cast<size_t>(m) * E;
        const es::simd<int32_t, 64> idx(0, 1);

        es::simd<float, 64> v = -1e38f;
        if (E == 64) {
            v = es::block_load<float, 64>(lm);
            if (gate_inp_bias != nullptr) v += es::block_load<float, 64>(gate_inp_bias);
        } else {
            for (int e = 0; e < E; ++e) {
                v[e] = lm[e] + (gate_inp_bias ? gate_inp_bias[e] : 0.0f);
            }
        }

        es::simd<float, 64> probs = 0.0f;
        if constexpr (GF == MlaMoeGatingFunc::Softmax) {
            v.merge(-std::numeric_limits<float>::infinity(), idx >= E);
            const float gmax = es::hmax<float>(v);
            probs = es::exp(v - gmax);
            probs.merge(0.0f, idx >= E);
            const float gsum = es::reduce<float>(probs, std::plus<>{});
            const float inv  = (gsum > 0.0f) ? (1.0f / gsum) : 0.0f;
            probs *= inv;
        } else if constexpr (GF == MlaMoeGatingFunc::Sigmoid) {
            probs = 1.0f / (1.0f + es::exp(-v));
            probs.merge(0.0f, idx >= E);
        } else if constexpr (GF == MlaMoeGatingFunc::SoftmaxWeight) {
            probs = v;
        } else if constexpr (GF == MlaMoeGatingFunc::SqrtSoftplus) {
            es::simd<float, 64> sp = es::log(1.0f + es::exp(es::min(v, 20.0f)));
            sp.merge(v, v > 20.0f);
            probs = es::sqrt(es::max(sp, 0.0f));
            probs.merge(0.0f, idx >= E);
        }

        es::simd<float, 64> sel = probs;
        if (exp_probs_b != nullptr) {
            if (E == 64) {
                sel += es::block_load<float, 64>(exp_probs_b);
            } else {
                for (int e = 0; e < E; ++e) sel[e] += exp_probs_b[e];
            }
        }
        sel.merge(-std::numeric_limits<float>::infinity(), (idx >= E) | (sel != sel));

        int32_t pick_e[16];
        float   pick_w[16];
        float   wsum = 0.0f;
        for (int k = 0; k < K; ++k) {
            const float gm = es::hmax<float>(sel);
            es::simd<int32_t, 64> cand = 64;
            cand.merge(idx, sel == gm);
            const int32_t we = es::hmin<int32_t>(cand);
            const int32_t safe_we = (we < E) ? we : k;
            sel.merge(-std::numeric_limits<float>::infinity(), idx == safe_we);
            pick_e[k] = safe_we;
            const float wp = probs[safe_we]; // Gather UNBIASED probability!
            pick_w[k] = wp;
            wsum += wp;
        }

        if constexpr (GF == MlaMoeGatingFunc::SoftmaxWeight) {
            float mx = pick_w[0];
            for (int k = 1; k < K; ++k) if (pick_w[k] > mx) mx = pick_w[k];
            float sm = 0.0f;
            for (int k = 0; k < K; ++k) { pick_w[k] = sycl::exp(pick_w[k] - mx); sm += pick_w[k]; }
            const float inv = (sm > 0.0f) ? (1.0f / sm) : 0.0f;
            wsum = 0.0f;
            for (int k = 0; k < K; ++k) { pick_w[k] *= inv; wsum += pick_w[k]; }
        }

        // llama.cpp build_moe_ffn order: w / max(sum, clamp), then * expert_weights_scale.
        const float denom = (wsum > norm_eps) ? wsum : norm_eps;
        int32_t* oid = out_ids + static_cast<size_t>(m) * K;
        float*   owt = out_wts + static_cast<size_t>(m) * K;
        for (int k = 0; k < K; ++k) {
            oid[k] = pick_e[k];
            const float w = norm_topk ? (pick_w[k] / denom) : pick_w[k];
            owt[k] = w * routed_scaling_factor;
        }
    }
};

// General SG=16 MoE router for any E <= 512 (compile-time U_MAX avoids dynamic array spills/PTMB).
template <MlaMoeGatingFunc GF, int U_MAX>
struct MlaMoeRouteSg16Kernel {
    static constexpr int SG = 16;

    const float* logits;
    const float* gate_inp_bias;
    const float* exp_probs_b;
    int32_t*     out_ids;
    float*       out_wts;
    int          M, E, K;
    bool         norm_topk;
    float        routed_scaling_factor;
    float        norm_eps;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<SG>
        };
    }

    void operator()(sycl::nd_item<1> it) const {
        auto sg         = it.get_sub_group();
        const int m     = static_cast<int>(it.get_group(0)) * 4 + static_cast<int>(sg.get_group_linear_id());
        const int lane  = static_cast<int>(sg.get_local_linear_id());
        if (m >= M) return;

        const float* lm = logits + static_cast<size_t>(m) * E;
        float vals[U_MAX];
        float probs[U_MAX];
        float sel[U_MAX];

        float lmax = -std::numeric_limits<float>::infinity();
        #pragma unroll
        for (int u = 0; u < U_MAX; ++u) {
            const int e = lane + u * SG;
            const bool act = (e < E);
            float v = act ? (lm[e] + (gate_inp_bias ? gate_inp_bias[e] : 0.0f)) : -std::numeric_limits<float>::infinity();
            vals[u] = v;
            if (act && v > lmax) lmax = v;
        }

        if constexpr (GF == MlaMoeGatingFunc::Softmax) {
            const float gmax = sycl::reduce_over_group(sg, lmax, sycl::maximum<float>());
            float lsum = 0.0f;
            #pragma unroll
            for (int u = 0; u < U_MAX; ++u) {
                const int e = lane + u * SG;
                const float ex = (e < E) ? sycl::exp(vals[u] - gmax) : 0.0f;
                probs[u] = ex;
                lsum += ex;
            }
            const float gsum = sycl::reduce_over_group(sg, lsum, sycl::plus<float>());
            const float inv  = (gsum > 0.0f) ? (1.0f / gsum) : 0.0f;
            #pragma unroll
            for (int u = 0; u < U_MAX; ++u) probs[u] *= inv;
        } else if constexpr (GF == MlaMoeGatingFunc::Sigmoid) {
            #pragma unroll
            for (int u = 0; u < U_MAX; ++u) {
                const int e = lane + u * SG;
                probs[u] = (e < E) ? (1.0f / (1.0f + sycl::exp(-vals[u]))) : 0.0f;
            }
        } else if constexpr (GF == MlaMoeGatingFunc::SoftmaxWeight) {
            #pragma unroll
            for (int u = 0; u < U_MAX; ++u) probs[u] = vals[u];
        } else if constexpr (GF == MlaMoeGatingFunc::SqrtSoftplus) {
            #pragma unroll
            for (int u = 0; u < U_MAX; ++u) {
                const int e = lane + u * SG;
                if (e < E) {
                    const float x  = vals[u];
                    const float sp = (x > 20.0f) ? x : sycl::log1p(sycl::exp(x));
                    probs[u] = sycl::sqrt(sycl::fmax(sp, 0.0f));
                } else {
                    probs[u] = 0.0f;
                }
            }
        }

        #pragma unroll
        for (int u = 0; u < U_MAX; ++u) {
            const int e = lane + u * SG;
            if (e < E) {
                const float s = probs[u] + (exp_probs_b ? exp_probs_b[e] : 0.0f);
                sel[u] = sycl::isnan(s) ? -std::numeric_limits<float>::infinity() : s;
            } else {
                sel[u] = -std::numeric_limits<float>::infinity();
            }
        }

        uint32_t picked_mask = 0u;
        float wsum = 0.0f;
        int32_t my_id = 0;
        float   my_w  = 0.0f;

        for (int k = 0; k < K; ++k) {
            float best = -std::numeric_limits<float>::infinity();
            int   id   = E;
            #pragma unroll
            for (int u = 0; u < U_MAX; ++u) {
                const int e = lane + u * SG;
                if (e >= E || ((picked_mask >> u) & 1u)) continue;
                if (id == E || sel[u] > best) {
                    best = sel[u];
                    id   = e;
                }
            }
            const float gmax_s = sycl::reduce_over_group(sg, best, sycl::maximum<float>());
            const int   cand   = (id < E && best == gmax_s) ? id : E;
            const int   winner = sycl::reduce_over_group(sg, cand, sycl::minimum<int>());
            const int   safe_w = (winner >= 0 && winner < E) ? winner : k;

            float p_src = probs[0];
            #pragma unroll
            for (int u = 0; u < U_MAX; ++u) {
                if ((safe_w >> 4) == u) p_src = probs[u];
                if (lane + u * SG == safe_w) picked_mask |= (1u << u);
            }
            const float wp = sycl::select_from_group(sg, p_src, static_cast<uint32_t>(safe_w & 15));
            wsum += wp;
            if (lane == k) {
                my_id = safe_w;
                my_w  = wp;
            }
        }

        if constexpr (GF == MlaMoeGatingFunc::SoftmaxWeight) {
            const float active_w = (lane < K) ? my_w : -std::numeric_limits<float>::infinity();
            const float mx = sycl::reduce_over_group(sg, active_w, sycl::maximum<float>());
            const float ex = (lane < K) ? sycl::exp(my_w - mx) : 0.0f;
            const float sm = sycl::reduce_over_group(sg, ex, sycl::plus<float>());
            if (lane < K) my_w = (sm > 0.0f) ? (ex / sm) : 0.0f;
            wsum = sycl::reduce_over_group(sg, (lane < K) ? my_w : 0.0f, sycl::plus<float>());
        }

        if (lane < K) {
            const float denom = sycl::fmax(wsum, norm_eps);   // llama.cpp: w / max(sum, clamp) * scale
            out_ids[static_cast<size_t>(m) * K + lane] = my_id;
            out_wts[static_cast<size_t>(m) * K + lane] = (norm_topk ? (my_w / denom) : my_w) * routed_scaling_factor;
        }
    }
};


// -----------------------------------------------------------------------------
// 4. Batched per-head absorption GEMV (Wave-16B): ONE launch for all H_local heads
// -----------------------------------------------------------------------------

// Y[m, h, n] = sum_k W[h][n][k] * X[m, h, k]   (W row-major per head: [N rows, K cols], F32 or raw GGUF Q8_0).
//   - q_lat = W_kb[h] (N = kv_lora_rank, K = qk_nope) @ q_nope[m, h]
//   - o_v   = W_vb[h] (N = v_head_dim,   K = kv_lora_rank) @ o_lat[m, h]
// One SG16 sub-group owns NB output rows of one head. Lanes split K (Q8_0: elements lane and lane + 16 of every
// 32-element block, F32: k = lane mod 16); each (m, n) dot product is ONE reduce_over_group. Row m's sum depends
// only on K, never on M or on the other rows, so a prefill chunk and an M = 1 decode give the same bits.
// Exact FP32 (Q8_0 dequantises as d * q, exact in FP32). grf_size<128>, 8-row register tile.
template <bool Q8, int NB>
struct MlaHeadGemvKernel {
    static constexpr int SG = 16;
    static constexpr int MT = 8;

    const uint8_t* W;
    const float*   X;
    float*         Y;
    int    M, H, N, K;
    size_t w_row_bytes;
    size_t w_head_bytes;
    int    x_row_stride, x_head_stride;
    int    y_row_stride, y_head_stride;
    int    n_blocks;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<SG>
        };
    }

    void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int sg_per_wg = static_cast<int>(it.get_local_range(0)) / SG;
        const int task = static_cast<int>(it.get_group(0)) * sg_per_wg + static_cast<int>(sg.get_group_linear_id());
        if (task >= H * n_blocks) return;   // uniform per sub-group; no work-group barrier below
        const int h  = task / n_blocks;
        const int n0 = (task - h * n_blocks) * NB;
        const uint8_t* Wh = W + static_cast<size_t>(h) * w_head_bytes;
        const float*   Xh = X + static_cast<size_t>(h) * x_head_stride;
        float*         Yh = Y + static_cast<size_t>(h) * y_head_stride;

        for (int m0 = 0; m0 < M; m0 += MT) {
            const int mt = (M - m0 < MT) ? (M - m0) : MT;
            for (int j = 0; j < NB; ++j) {
                const int n = n0 + j;
                if (n >= N) break;
                const uint8_t* wr = Wh + static_cast<size_t>(n) * w_row_bytes;
                float acc[MT];
                #pragma unroll
                for (int i = 0; i < MT; ++i) acc[i] = 0.0f;
                if constexpr (Q8) {
                    const int nblk = K / 32;
                    for (int b = 0; b < nblk; ++b) {
                        const uint8_t* blk = wr + static_cast<size_t>(b) * 34u;
                        const uint16_t dbits = static_cast<uint16_t>(blk[0]) | static_cast<uint16_t>(blk[1] << 8);
                        const float d  = static_cast<float>(sycl::bit_cast<sycl::half>(dbits));
                        const float w0 = d * static_cast<float>(static_cast<int8_t>(blk[2 + lane]));
                        const float w1 = d * static_cast<float>(static_cast<int8_t>(blk[2 + 16 + lane]));
                        const int k0 = b * 32 + lane;
                        #pragma unroll
                        for (int i = 0; i < MT; ++i) {
                            if (i < mt) {
                                const float* xr = Xh + static_cast<size_t>(m0 + i) * x_row_stride;
                                acc[i] = sycl::fma(w0, xr[k0], acc[i]);
                                acc[i] = sycl::fma(w1, xr[k0 + 16], acc[i]);
                            }
                        }
                    }
                } else {
                    const float* wf = reinterpret_cast<const float*>(wr);
                    for (int k = lane; k < K; k += SG) {
                        const float w = wf[k];
                        #pragma unroll
                        for (int i = 0; i < MT; ++i) {
                            if (i < mt) {
                                const float* xr = Xh + static_cast<size_t>(m0 + i) * x_row_stride;
                                acc[i] = sycl::fma(w, xr[k], acc[i]);
                            }
                        }
                    }
                }
                #pragma unroll
                for (int i = 0; i < MT; ++i) {
                    if (i < mt) {
                        const float s = sycl::reduce_over_group(sg, acc[i], sycl::plus<float>());
                        if (lane == i) Yh[static_cast<size_t>(m0 + i) * y_row_stride + n] = s;
                    }
                }
            }
        }
    }
};

// One head per grid plane. Each thread computes four 8x16 output tiles.
// The WG shares B in DPAS order [N/16][K/2][16][2] for one 32-wide K block.
template <bool Q8, bool EXACT2, int M_WG>
struct MlaHeadGemmXmxKernel {
    static constexpr int WG_N = 2, N_WG = WG_N * 16, BK = 32, MT = 4;
    static constexpr int WG_M = M_WG / (MT * 8), WG_THREADS = WG_N * WG_M;
    static_assert(M_WG == 64 || M_WG == 128);
    static constexpr uint32_t W_BYTES = N_WG * BK * sizeof(sycl::half);
    static constexpr uint32_t SLM_BYTES = W_BYTES + (Q8 ? N_WG * sizeof(float) : (EXACT2 ? W_BYTES : 0));

    const uint8_t* W;
    const float* X;
    float* Y;
    int M, N, K;
    size_t w_row_bytes;
    int x_row_stride, x_head_stride, y_row_stride, y_head_stride;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<1>};
    }

    void operator()(sycl::nd_item<3> it) const SYCL_ESIMD_KERNEL {
        using hf = sycl::half;
        es::slm_init<SLM_BYTES>();
        const int tid = int(it.get_local_id(0));
        const int m0 = int(it.get_group(0)) * M_WG + (tid / WG_N) * MT * 8;
        const int n_base = int(it.get_group(1)) * N_WG;
        const int n0 = n_base + (tid % WG_N) * 16;
        const int h = int(it.get_group(2));
        const uint8_t* bank = W + size_t(h) * N * w_row_bytes;
        const unsigned xp = unsigned(x_row_stride) * 4u - 1u;
        const uint32_t b_off = (tid % WG_N) * (W_BYTES / WG_N);
        es::simd<float, 128> tot_acc[MT];
        #pragma unroll
        for (int mi = 0; mi < MT; ++mi) tot_acc[mi] = 0.0f;

        for (int k = 0; k < K; k += BK) {
            // All threads stage B, even when their own output tile is out of bounds.
            for (int col = tid; col < N_WG; col += WG_THREADS) {
                es::simd<hf, BK> w_hi = hf(0), w_lo = hf(0);
                float scale = 0.0f;
                if (n_base + col < N) {
                    const uint8_t* row = bank + size_t(n_base + col) * w_row_bytes;
                    if constexpr (Q8) {
                        // A GGUF block has only 2-byte alignment. OWord loads
                        // would round down the address of an odd 34-byte block.
                        const auto* blk = reinterpret_cast<const uint16_t*>(row + size_t(k / BK) * 34u);
                        scale = float(sycl::bit_cast<hf>(blk[0]));
                        auto pairs = es::gather<uint16_t, 16>(blk + 1, es::simd<uint32_t, 16>(0u, 2u));
                        const es::simd<int8_t, BK> codes = pairs.template bit_cast_view<int8_t>();
                        w_hi = es::simd<hf, BK>(codes);
                    } else {
                        const float* wf = reinterpret_cast<const float*>(row) + k;
                        constexpr auto a4 = es::properties{es::alignment<4>};
                        es::simd<float, BK> w = 0.0f;
                        w.template select<16, 1>(0) = es::block_load<float, 16>(wf, a4);
                        if (k + 16 < K)
                            w.template select<16, 1>(16) = es::block_load<float, 16>(wf + 16, a4);
                        w_hi = es::simd<hf, BK>(w);
                        if constexpr (EXACT2) w_lo = es::simd<hf, BK>(w - es::simd<float, BK>(w_hi));
                    }
                }
                const uint32_t first = (col / 16 * (BK / 2) * 16 + col % 16) * 4u;
                const es::simd<uint32_t, 16> offsets(first, 16u * 4u);
                es::slm_scatter<uint32_t, 16>(offsets, w_hi.template bit_cast_view<uint32_t>().read());
                if constexpr (Q8)
                    es::slm_scalar_store<float>(W_BYTES + col * 4u, scale);
                else if constexpr (EXACT2)
                    es::slm_scatter<uint32_t, 16>(offsets + W_BYTES, w_lo.template bit_cast_view<uint32_t>().read());
            }
            es::barrier();

            if (m0 < M && n0 < N) {
                es::simd<float, 16> d_w;
                if constexpr (Q8)
                    d_w = es::slm_block_load<float, 16>(W_BYTES + (tid % WG_N) * 64u);
                #pragma unroll
                for (int mi = 0; mi < MT; ++mi) {
                    // One 8-GRF temporary covers both halves of this Q8 block.
                    es::simd<float, 128> sub_acc = 0.0f;
                    if constexpr (!Q8) sub_acc = tot_acc[mi];
                    #pragma unroll
                    for (int kk = 0; kk < BK; kk += 16) {
                        if (!Q8 && k + kk >= K) continue;
                        const auto x = esx::lsc_load_2d<float, 16, 8>(
                            X, xp, M - 1, xp, h * x_head_stride + k + kk, m0 + mi * 8);
                        const es::simd<hf, 128> x_hi(x);
                        const uint32_t off = b_off + kk * 16u * sizeof(hf);
                        const auto b = es::slm_block_load<hf, 256>(off);
                        sub_acc = xmx::dpas<8, 8, float>(sub_acc, b, x_hi);
                        if constexpr (EXACT2) {
                            const es::simd<hf, 128> x_lo(x - es::simd<float, 128>(x_hi));
                            sub_acc = xmx::dpas<8, 8, float>(sub_acc, b, x_lo);
                            if constexpr (!Q8) {
                                const auto lo = es::slm_block_load<hf, 256>(W_BYTES + off);
                                sub_acc = xmx::dpas<8, 8, float>(sub_acc, lo, x_hi);
                                sub_acc = xmx::dpas<8, 8, float>(sub_acc, lo, x_lo);
                            }
                        }
                    }
                    if constexpr (Q8) {
                        #pragma unroll
                        for (int i = 0; i < 8; ++i)
                            tot_acc[mi].template select<16, 1>(i * 16) +=
                                sub_acc.template select<16, 1>(i * 16).read() * d_w;
                    } else {
                        tot_acc[mi] = sub_acc;
                    }
                }
            }
            es::barrier();
        }

        // Clip the 2D surface at the end of this head, including a partial N tile.
        const unsigned yw = unsigned(h * y_head_stride + N) * 4u - 1u;
        const unsigned yp = unsigned(y_row_stride) * 4u - 1u;
        if (n0 < N) {
            #pragma unroll
            for (int mi = 0; mi < MT; ++mi)
                esx::lsc_store_2d<float, 16, 8>(Y, yw, M - 1, yp, h * y_head_stride + n0, m0 + mi * 8, tot_acc[mi]);
        }
    }
};

} // namespace detail

// -----------------------------------------------------------------------------
// Public API
// -----------------------------------------------------------------------------

// 1. Interleaved YaRN RoPE (neox=false) + Latent KV Write (FP16 lossless or Q8_0 balanced).
//    - Rotates tail `qk_rope` dims of each head of `Q` (`[M, H_local, q_head_stride]` at `q_pe_offset`)
//      and shared `k_pe` (`[M, k_pe_stride]`). Pass `Q_dst = nullptr` to write KV only.
//    - Writes `[c_kv_normed (kv_lora_rank), k_pe_rotated (qk_rope)]` at row `pos0 + m` in `KV_lat`.
//    - If `kv_a_norm_w != nullptr`, fuses RMSNorm (`rms_eps`) on `c_kv` into the KV write.
inline bool launch_mla_rope_kv_write(
    sycl::queue&          q,
    const float*          Q_src,            // optional separate source; nullptr => in-place on Q_dst
    float*                Q_dst,            // [M, H_local, q_head_stride], nullable if KV-only
    const float*          c_kv,             // [M, c_kv_stride]
    const float*          k_pe,             // [M, k_pe_stride]
    MlaKvFormat           kv_fmt,
    sycl::half*           kv_lat_f16,       // [max_ctx, kv_stride] when FP16
    int8_t*               kv_lat_q8,        // [max_ctx, kv_stride] when Q8_0
    sycl::half*           kv_lat_sc,        // [max_ctx, sc_stride] when Q8_0
    int                   M,
    int                   H_local,
    int                   kv_lora_rank,     // typically 512
    int                   qk_rope,          // typically 64
    int                   pos0,
    const YarnRopeConfig& yarn_cfg = YarnRopeConfig{},
    int                   q_head_stride    = 0,  // default: kv_lora_rank + qk_rope
    int                   q_pe_offset      = -1, // default: kv_lora_rank
    int                   c_kv_stride      = 0,  // default: kv_lora_rank
    int                   k_pe_stride      = 0,  // default: qk_rope
    int                   kv_stride        = 0,  // default: kv_lora_rank + qk_rope
    int                   sc_stride        = 0,  // default: (kv_lora_rank + qk_rope) / 32
    const float*          kv_a_norm_w      = nullptr,
    float                 rms_eps          = 1e-6f,
    const float*          rope_factors     = nullptr,
    uint32_t              pos_map4         = 0u,
    float*                c_kv_normed_out  = nullptr,
    float*                k_pe_out         = nullptr,
    int                   q_src_head_stride = 0,  // Q_src head stride (default: q_head_stride)
    int                   q_src_pe_offset   = -1, // Q_src q_pe offset (default: q_pe_offset)
    ProfEmitFn            emit              = nullptr   // receives the submitted event (null: no profiling)
) {
    if (!q.is_in_order() || M <= 0 || H_local < 0 || kv_lora_rank <= 0 || (kv_lora_rank % 32) != 0 ||
        qk_rope <= 0 || (qk_rope % 32) != 0 || pos0 < 0 || !c_kv || !k_pe) {
        return false;
    }
    if (pos_map4 != 0u && M > 8) return false;
    if (Q_dst != nullptr && H_local == 0) return false;
    if (kv_fmt == MlaKvFormat::FP16 && kv_lat_f16 == nullptr) return false;
    if (kv_fmt == MlaKvFormat::Q8_0 && (kv_lat_q8 == nullptr || kv_lat_sc == nullptr)) return false;

    const int d_total = kv_lora_rank + qk_rope;
    if (q_head_stride <= 0) q_head_stride = d_total;
    if (q_pe_offset < 0)    q_pe_offset   = kv_lora_rank;
    if (c_kv_stride <= 0)   c_kv_stride   = kv_lora_rank;
    if (k_pe_stride <= 0)   k_pe_stride   = qk_rope;
    if (kv_stride <= 0)     kv_stride     = d_total;
    if (sc_stride <= 0)     sc_stride     = d_total / 32;
    if (q_src_head_stride <= 0) q_src_head_stride = q_head_stride;
    if (q_src_pe_offset < 0)    q_src_pe_offset   = q_pe_offset;

    const auto resolved = detail::resolve_yarn_params(qk_rope, yarn_cfg);
    const int total_sgs = (Q_dst ? M * H_local : 0) + M;
    const size_t wg_sgs = 4u;
    const size_t n_wgs  = static_cast<size_t>((total_sgs + 3) / 4);
    const bool fuse_norm = (kv_a_norm_w != nullptr);

    auto launch = [&]<MlaKvFormat FMT, bool FN>() {
        const sycl::event ev = q.parallel_for(
            sycl::nd_range<1>(n_wgs * wg_sgs * 16u, wg_sgs * 16u),
            detail::MlaRopeKvWriteKernel<FMT, FN>{
                Q_src, Q_dst, c_kv, kv_a_norm_w, k_pe, rope_factors,
                kv_lat_f16, kv_lat_q8, kv_lat_sc, c_kv_normed_out, k_pe_out,
                M, H_local, kv_lora_rank, qk_rope, q_head_stride, q_pe_offset,
                c_kv_stride, k_pe_stride, kv_stride, sc_stride, pos0, pos_map4, rms_eps, resolved,
                q_src_head_stride, q_src_pe_offset});
        if (emit) emit(ev);
    };

    if (kv_fmt == MlaKvFormat::FP16) {
        if (fuse_norm) launch.template operator()<MlaKvFormat::FP16, true>();
        else           launch.template operator()<MlaKvFormat::FP16, false>();
    } else {
        if (fuse_norm) launch.template operator()<MlaKvFormat::Q8_0, true>();
        else           launch.template operator()<MlaKvFormat::Q8_0, false>();
    }
    return true;
}

// 2. Fast Absorbed-Latent MLA Decode Attention (M = 1..8, Split-K MQA D_qk=576 -> D_v=512).
//    - Q: [M, H_local, 576] FP32 (concatenation of absorbed q_nope@W_kb [512] + rotated q_pe [64]).
//    - KV_lat: [max_ctx, 576] FP16 or Q8_0 (shared H_kv=1 across all H_local heads).
//    - out: [M, H_local, 512] FP32 (ready for O_lat @ W_vb).
inline size_t mla_absorbed_decode_scratch_floats(int M, int H_local, int pos0, int kv_lora_rank = 512) noexcept {
    if (M <= 0 || H_local <= 0 || pos0 < 0) return 0;
    const int blk = detail::mla_split_block_size(pos0 + 1);
    const int max_splits = ((pos0 + M) + blk - 1) / blk;
    return static_cast<size_t>(M) * H_local * max_splits * (static_cast<size_t>(kv_lora_rank) + 2u);
}

inline bool launch_mla_absorbed_decode(
    sycl::queue&      q,
    const float*      Q,              // [M, H_local, 576]
    MlaKvFormat       kv_fmt,
    const sycl::half* kv_lat_f16,     // [max_ctx, kv_stride]
    const int8_t*     kv_lat_q8,      // [max_ctx, kv_stride]
    const sycl::half* kv_lat_sc,      // [max_ctx, sc_stride]
    float*            out,            // [M, H_local, 512]
    int               M,
    int               pos0,
    int               H_local,
    int               kv_lora_rank = 512,
    int               qk_rope      = 64,
    float             scale        = 1.0f,
    int               kv_stride    = 576,
    int               sc_stride    = 18,
    float*            scratch_buf  = nullptr,
    size_t            scratch_floats = 0,
    bool              allow_dpas     = true,  // false: exact FP32 SIMT part kernel (--mode lossless)
    ProfEmitFn        emit           = nullptr   // receives each submitted event (part, merge)
) {
    if (!q.is_in_order() || !Q || !out || M < 1 || M > 8 || pos0 < 0 ||
        H_local < 1 || H_local > 20 || kv_lora_rank != 512 || qk_rope != 64 ||
        kv_stride < 576 || (kv_stride % 16) != 0) {
        return false;
    }
    const auto a16 = [](const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u; };
    if (!a16(Q) || !a16(out)) return false;
    if (kv_fmt == MlaKvFormat::FP16) {
        if (!kv_lat_f16 || !a16(kv_lat_f16)) return false;
    } else {
        if (!kv_lat_q8 || !kv_lat_sc || !a16(kv_lat_q8) || sc_stride < 18) return false;
    }

    // Split schedule fixed solely by row0_len = pos0 + 1 -> 0-bitdiff M=1 vs M=4 row-0 determinism!
    const int blk      = detail::mla_split_block_size(pos0 + 1);
    const int max_len  = pos0 + M;
    const int n_splits = (max_len + blk - 1) / blk;

    // Choose (WG_Q, HEADS_PER_QG, M_ROWS) so NQ_MAX <= 10 (fits 128-GRF with 0 spills):
    //   H_local in {20, 16} -> WG_Q=4, HEADS_PER_QG=(H+3)/4 (5 or 4), M_ROWS=(M==1 ? 1 : 2)
    //   H_local in {10, 5}  -> WG_Q=5, HEADS_PER_QG=(H+4)/5 (2 or 1), M_ROWS=(M==1 ? 1 : (M<=4 ? 4 : 8))
    //   H_local in {8, 4}   -> WG_Q=4, HEADS_PER_QG=(H+3)/4 (2 or 1), M_ROWS=(M==1 ? 1 : 4)
    //   Any other H <= 20   -> WG_Q=4 or 5
    const size_t part_o_floats = static_cast<size_t>(M) * H_local * n_splits * 512u;
    const size_t need_floats   = part_o_floats + static_cast<size_t>(M) * H_local * n_splits * 2u;
    float* part_o  = nullptr;
    float* part_ms = nullptr;
    const bool write_final = (n_splits == 1);
    if (write_final) {
        part_o = out;
    } else {
        float* scratch = (scratch_buf != nullptr && scratch_floats >= need_floats)
            ? scratch_buf
            : detail::mla_splitk_scratch_pool().acquire(q, need_floats);
        part_o  = scratch;
        part_ms = scratch + part_o_floats;
    }

    const auto a64 = [](const void* p) { return (reinterpret_cast<uintptr_t>(p) & 63u) == 0u; };
    const bool use_dpas = allow_dpas && a64(Q) && ((kv_fmt == MlaKvFormat::FP16)
        ? (a64(kv_lat_f16) && ((kv_stride * 2) % 64 == 0))
        : (a64(kv_lat_q8)  && (kv_stride % 64 == 0)));

    if (use_dpas) {
        auto dpas_part = [&]<MlaKvFormat FMT, int HG, int MR, bool WF>() {
            const int m_blocks = (M + MR - 1) / MR;
            const size_t n_wgs = static_cast<size_t>(m_blocks) * static_cast<size_t>(n_splits);
            const size_t wg_t  = static_cast<size_t>(HG * MR * 8);
            const sycl::event ev = q.parallel_for(
                sycl::nd_range<2>(sycl::range<2>(n_wgs, wg_t), sycl::range<2>(1u, wg_t)),
                detail::MlaAbsorbedDecodeDpasPartKernel<FMT, HG, MR, WF>{
                    Q, kv_lat_f16, kv_lat_q8, kv_lat_sc, part_o, part_ms,
                    M, pos0, H_local, n_splits, blk, kv_stride, sc_stride, scale});
            if (emit) emit(ev);
        };
        auto dpas_mr = [&]<MlaKvFormat FMT, int HG, int MR>() {
            if (write_final) dpas_part.template operator()<FMT, HG, MR, true>();
            else             dpas_part.template operator()<FMT, HG, MR, false>();
        };
        auto dpas_fmt = [&]<MlaKvFormat FMT>() {
            if (H_local > 16) {
                if (M == 1) dpas_mr.template operator()<FMT, 3, 1>();
                else        dpas_mr.template operator()<FMT, 3, 2>();
            } else if (H_local > 8) {
                if (M == 1) dpas_mr.template operator()<FMT, 2, 1>();
                else        dpas_mr.template operator()<FMT, 2, 4>();
            } else {
                if (M == 1) dpas_mr.template operator()<FMT, 1, 1>();
                else        dpas_mr.template operator()<FMT, 1, 4>();
            }
        };
        if (kv_fmt == MlaKvFormat::FP16) dpas_fmt.template operator()<MlaKvFormat::FP16>();
        else                             dpas_fmt.template operator()<MlaKvFormat::Q8_0>();
    } else {
        auto dispatch_part = [&]<MlaKvFormat FMT, int WG_Q, int HPG, int MR, bool WF>() {
            const int m_blocks = (M + MR - 1) / MR;
            const size_t n_wgs = static_cast<size_t>(m_blocks) * static_cast<size_t>(n_splits);
            const size_t wg_t  = static_cast<size_t>(WG_Q * 16);
            const sycl::event ev = q.parallel_for(
                sycl::nd_range<2>(sycl::range<2>(n_wgs, wg_t), sycl::range<2>(1u, wg_t)),
                detail::MlaAbsorbedDecodePartKernel<FMT, WG_Q, HPG, MR, WF>{
                    Q, kv_lat_f16, kv_lat_q8, kv_lat_sc, part_o, part_ms,
                    M, pos0, H_local, n_splits, blk, kv_stride, sc_stride, scale});
            if (emit) emit(ev);
        };

        auto dispatch_mr = [&]<MlaKvFormat FMT, int WG_Q, int HPG, int MR>() {
            if (write_final) dispatch_part.template operator()<FMT, WG_Q, HPG, MR, true>();
            else             dispatch_part.template operator()<FMT, WG_Q, HPG, MR, false>();
        };

        auto dispatch_fmt = [&]<MlaKvFormat FMT>() {
            if (H_local > 16) {
                if (M == 1) dispatch_mr.template operator()<FMT, 4, 5, 1>();
                else        dispatch_mr.template operator()<FMT, 4, 5, 2>();
            } else if (H_local > 12) {
                if (M == 1) dispatch_mr.template operator()<FMT, 4, 4, 1>();
                else        dispatch_mr.template operator()<FMT, 4, 4, 2>();
            } else if (H_local > 8) {
                if (M == 1) dispatch_mr.template operator()<FMT, 4, 3, 1>();
                else        dispatch_mr.template operator()<FMT, 4, 3, 2>();
            } else if (H_local > 4) {
                if (M == 1) dispatch_mr.template operator()<FMT, 4, 2, 1>();
                else        dispatch_mr.template operator()<FMT, 4, 2, 4>();
            } else {
                if (M == 1) dispatch_mr.template operator()<FMT, 4, 1, 1>();
                else        dispatch_mr.template operator()<FMT, 4, 1, 4>();
            }
        };

        if (kv_fmt == MlaKvFormat::FP16) dispatch_fmt.template operator()<MlaKvFormat::FP16>();
        else                             dispatch_fmt.template operator()<MlaKvFormat::Q8_0>();
    }

    if (!write_final) {
        const size_t total_heads = static_cast<size_t>(M) * static_cast<size_t>(H_local);
        const sycl::event ev = q.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(total_heads, 16u), sycl::range<2>(1u, 16u)),
            detail::MlaAbsorbedDecodeMergeKernel{part_o, part_ms, out, H_local, n_splits});
        if (emit) emit(ev);
    }
    return true;
}

// Route short-suffix / long-prefix Balanced (!exact2) calls to split-KV DPAS when
// unsplit prefill DPAS would under-occupy the GPU compared to splitting across KV tiles.
inline bool mla_prefill_dpas_profitable(
    int M, int pos0, int H_local, bool exact2, int min_wgs_override = 0
) {
    if (M < 16 || H_local <= 0 || pos0 < 0) return false;
    if (exact2) return true;
    const int n_wgs = ((M + 7) / 8) * ((H_local + 7) / 8);
    if (min_wgs_override > 0) return n_wgs >= min_wgs_override;
    if (pos0 < 8192) return true;
    const int min_wgs = (pos0 >= 16384) ? 20 : 12;
    return n_wgs >= min_wgs;
}

// Dense [M, H_local, 576] queries and [M, H_local, 512] output. One
// unsplit prefix per WG, with the last tile clipped to its last causal row.
inline bool launch_mla_absorbed_prefill_dpas(
    sycl::queue& q, const float* Q, MlaKvFormat kv_fmt, const sycl::half* kv_lat_f16,
    const int8_t* kv_lat_q8, const sycl::half* kv_lat_sc, float* out,
    int M, int pos0, int H_local, float scale, bool exact2, ProfEmitFn emit = nullptr
) {
    const auto aligned = [](const void* p) { return p && (reinterpret_cast<uintptr_t>(p) & 63u) == 0u; };
    if (!q.is_in_order() || !aligned(Q) || !aligned(out) || M < 16 || verify_mode_on() ||
        pos0 < 0 || H_local < 1 || H_local > 20) return false;
    if (kv_fmt == MlaKvFormat::FP16 ? !aligned(kv_lat_f16) : (!aligned(kv_lat_q8) || !kv_lat_sc))
        return false;

    auto launch = [&]<MlaKvFormat FMT, bool EXACT2>() {
        constexpr int M_BLOCK = 8;
        using Kernel = detail::MlaAbsorbedPrefillDpasKernel<FMT, EXACT2, M_BLOCK>;
        constexpr size_t wg = Kernel::WG_THREADS;
        const size_t rows = (M + M_BLOCK - 1) / M_BLOCK;
        const size_t groups = (H_local + Kernel::RC - 1) / Kernel::RC;
        const sycl::event ev = q.parallel_for(sycl::nd_range<2>({rows, groups * wg}, {1u, wg}),
            Kernel{{Q, kv_lat_f16, kv_lat_q8, kv_lat_sc, out, nullptr,
                    M, pos0, H_local, 1, pos0 + M, 576, 18, scale}});
        if (emit) emit(ev);
    };
    auto dispatch = [&]<MlaKvFormat FMT>() {
        if (exact2) launch.template operator()<FMT, true>();
        else        launch.template operator()<FMT, false>();
    };
    if (kv_fmt == MlaKvFormat::FP16) dispatch.template operator()<MlaKvFormat::FP16>();
    else                             dispatch.template operator()<MlaKvFormat::Q8_0>();
    return true;
}

// 3. Unified noaux_tc / Softmax / SqrtSoftplus MoE Router.
//    - Outputs (out_ids[M, top_k], out_wts[M, top_k]) directly compatible with launch_moe_ffn / kquant_moe_dpas_m8.
inline bool launch_mla_moe_route(
    sycl::queue&     q,
    const float*     logits,                     // [M, n_experts]
    int              M,
    int              n_experts,                  // <= 512
    int              top_k,                      // <= 16
    MlaMoeGatingFunc gating_func,
    bool             norm_topk,
    float            routed_scaling_factor,      // expert_weights_scale
    int32_t*         out_ids,                    // [M, top_k]
    float*           out_wts,                    // [M, top_k]
    const float*     exp_probs_b     = nullptr,  // [n_experts] selection bias (noaux_tc), weights stay unbiased!
    const float*     gate_inp_bias   = nullptr,  // optional pre-gating logit bias [n_experts]
    float            norm_eps        = 6.103515625e-5f,  // llama.cpp weights_sum clamp (smallest normal F16)
    ProfEmitFn       emit            = nullptr
) {
    if (!q.is_in_order() || !logits || !out_ids || !out_wts ||
        M <= 0 || n_experts <= 0 || n_experts > 512 || top_k <= 0 || top_k > 16 || top_k > n_experts) {
        return false;
    }

    const bool esimd64_ok = (n_experts <= 64) && ((reinterpret_cast<uintptr_t>(logits) & 15u) == 0u || n_experts < 64)
                         && (!exp_probs_b || (reinterpret_cast<uintptr_t>(exp_probs_b) & 15u) == 0u || n_experts < 64)
                         && (!gate_inp_bias || (reinterpret_cast<uintptr_t>(gate_inp_bias) & 15u) == 0u || n_experts < 64);

    auto launch_gf = [&]<MlaMoeGatingFunc GF>() {
        if (esimd64_ok) {
            const size_t wg   = (M >= 16) ? 16u : 1u;
            const size_t glob = ((static_cast<size_t>(M) + wg - 1u) / wg) * wg;
            const sycl::event ev = q.parallel_for(
                sycl::nd_range<1>(glob, wg),
                detail::MlaMoeRoute64EsimdKernel<GF>{
                    logits, gate_inp_bias, exp_probs_b, out_ids, out_wts,
                    M, n_experts, top_k, norm_topk, routed_scaling_factor, norm_eps});
            if (emit) emit(ev);
            return;
        }
        auto launch_sg = [&]<int U_MAX>() {
            constexpr size_t WG_SG = 4u;
            const size_t n_wgs = static_cast<size_t>((M + 3) / 4);
            const sycl::event ev = q.parallel_for(
                sycl::nd_range<1>(n_wgs * WG_SG * 16u, WG_SG * 16u),
                detail::MlaMoeRouteSg16Kernel<GF, U_MAX>{
                    logits, gate_inp_bias, exp_probs_b, out_ids, out_wts,
                    M, n_experts, top_k, norm_topk, routed_scaling_factor, norm_eps});
            if (emit) emit(ev);
        };
        if      (n_experts <= 128) launch_sg.template operator()<8>();
        else if (n_experts <= 256) launch_sg.template operator()<16>();
        else if (n_experts <= 384) launch_sg.template operator()<24>();
        else                       launch_sg.template operator()<32>();
    };

    switch (gating_func) {
        case MlaMoeGatingFunc::Softmax:       launch_gf.template operator()<MlaMoeGatingFunc::Softmax>(); break;
        case MlaMoeGatingFunc::Sigmoid:       launch_gf.template operator()<MlaMoeGatingFunc::Sigmoid>(); break;
        case MlaMoeGatingFunc::SoftmaxWeight: launch_gf.template operator()<MlaMoeGatingFunc::SoftmaxWeight>(); break;
        case MlaMoeGatingFunc::SqrtSoftplus:  launch_gf.template operator()<MlaMoeGatingFunc::SqrtSoftplus>(); break;
        default: return false;
    }
    return true;
}


// 4. Batched per-head projections. Only non-verify prefill can select XMX.
//    W: H_local consecutive per-head matrices [N, K] (F32, or raw GGUF Q8_0 rows when w_q8 with K % 32 == 0).
//    X[m, h, k] at X + m * x_row_stride + h * x_head_stride + k; Y[m, h, n] likewise with y_*.
inline bool launch_mla_head_gemv(
    sycl::queue&   q,
    bool           w_q8,
    const uint8_t* W,
    const float*   X,
    float*         Y,
    int            M,
    int            H_local,
    int            N,
    int            K,
    int            x_row_stride,
    int            x_head_stride,
    int            y_row_stride,
    int            y_head_stride,
    bool           exact2 = true,
    bool           head_gemm_xmx = env_flag("B70_MLA_HEAD_GEMM_XMX", true),
    ProfEmitFn     emit = nullptr
) {
    if (!q.is_in_order() || !W || !X || !Y || M <= 0 || H_local <= 0 || N <= 0 || K <= 0 ||
        (w_q8 && (K % 32) != 0) || (!w_q8 && (reinterpret_cast<uintptr_t>(W) & 3u) != 0u)) {
        return false;
    }
    const size_t row_bytes = w_q8 ? static_cast<size_t>(K / 32) * 34u : static_cast<size_t>(K) * sizeof(float);
    const bool use_head_xmx = M > 8 && !verify_mode_on() && K % 16 == 0 && head_gemm_xmx;
    // The 2D activation surfaces require aligned bases and pitches. Keep
    // the byte-wise GEMV fallback for callers with even less aligned W.
    if (use_head_xmx && (reinterpret_cast<uintptr_t>(W) & 1u) == 0 &&
        ((reinterpret_cast<uintptr_t>(X) | reinterpret_cast<uintptr_t>(Y)) & 63u) == 0 &&
        x_row_stride % 4 == 0 && y_row_stride % 4 == 0) {
        auto gemm = [&]<bool Q8, bool EXACT2, int M_WG>() {
            using Kernel = detail::MlaHeadGemmXmxKernel<Q8, EXACT2, M_WG>;
            constexpr size_t wg = Kernel::WG_THREADS;
            const size_t rows = (M + M_WG - 1) / M_WG;
            const size_t cols = (N + Kernel::N_WG - 1) / Kernel::N_WG;
            const sycl::event ev = q.parallel_for(sycl::nd_range<3>({rows * wg, cols, size_t(H_local)}, {wg, 1u, 1u}),
                Kernel{W, X, Y, M, N, K, row_bytes, x_row_stride, x_head_stride, y_row_stride, y_head_stride});
            if (emit) emit(ev);
        };
        auto tile = [&]<bool Q8, bool EXACT2>() {
            if (M <= 64) gemm.template operator()<Q8, EXACT2, 64>();
            else         gemm.template operator()<Q8, EXACT2, 128>();
        };
        auto dispatch = [&]<bool Q8>() {
            if (exact2) tile.template operator()<Q8, true>();
            else        tile.template operator()<Q8, false>();
        };
        if (w_q8) dispatch.template operator()<true>();
        else      dispatch.template operator()<false>();
        return true;
    }
    constexpr int NB = 4;
    constexpr size_t SG_PER_WG = 4u;
    const int n_blocks = (N + NB - 1) / NB;
    const size_t tasks = static_cast<size_t>(H_local) * static_cast<size_t>(n_blocks);
    const size_t n_wgs = (tasks + SG_PER_WG - 1u) / SG_PER_WG;
    const size_t head_bytes = row_bytes * static_cast<size_t>(N);
    auto launch = [&]<bool Q8>() {
        const sycl::event ev = q.parallel_for(
            sycl::nd_range<1>(n_wgs * SG_PER_WG * 16u, SG_PER_WG * 16u),
            detail::MlaHeadGemvKernel<Q8, NB>{
                W, X, Y, M, H_local, N, K, row_bytes, head_bytes,
                x_row_stride, x_head_stride, y_row_stride, y_head_stride, n_blocks});
        if (emit) emit(ev);
    };
    if (w_q8) launch.template operator()<true>();
    else      launch.template operator()<false>();
    return true;
}

// Rows [pos0, pos0 + n) per launch_mla_absorbed_decode call (n <= min(M, 8)) such that every row shares the split
// block size it gets as an M = 1 decode at its own position. The split schedule is fixed by row 0 of a call; within
// one block size every row's valid splits, tiles and merge match its M = 1 schedule (empty trailing splits merge
// as no-ops), so a prefill chunk reproduces the decode bits row by row.
inline int mla_attn_chunk_rows(int pos0, int M) noexcept {
    const int cap = (M < 8) ? M : 8;
    if (cap <= 1) return cap < 1 ? 0 : 1;
    const int blk0 = detail::mla_split_block_size(pos0 + 1);
    int n = 1;
    while (n < cap && detail::mla_split_block_size(pos0 + n + 1) == blk0) ++n;
    return n;
}

// Upper bound of mla_absorbed_decode_scratch_floats over every pos0 for M <= 8 rows (the split schedule keeps at
// most 32 splits for row 0, plus one for the trailing rows).
inline size_t mla_absorbed_decode_scratch_floats_max(int H_local, int kv_lora_rank = 512) noexcept {
    return static_cast<size_t>(8) * static_cast<size_t>(H_local) * 34u * (static_cast<size_t>(kv_lora_rank) + 2u);
}

} // namespace b70::mla
