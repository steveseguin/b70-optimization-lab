#pragma once
// b70-engine/src/models/qwen4_dflash2.hpp — native Qwen4 DFlash-2 drafter for Xe2 / Arc Pro B70 (Wave-8B).
//
// Drafter: Qwen4-35B-A3B-Dflash2 (DFlash2DraftModel, 81 BF16 tensors, 395,158,784 params), validated fail-closed by
// b70::validate_dflash2_set before anything is uploaded. Geometry (qwen4_dflash2_host.hpp): E=2048, F=6144, 5 causal
// sliding-window (2048) GQA layers (HQ=16, HKV=2, HD=128, NeoX RoPE theta 1e7, plain RMSNorm eps 1e-6) with pre/post
// dynamic grouped conv (k=2, g=16); block B=8 = anchor + 7 <|MASK|> slots; selector rank 256 / top-16 lattice walk.
//
// Exactness boundary: nothing here feeds the target's verify arithmetic. Drafter numerics (Q4_0_P, Q8_0_P or BF16
// weights, FP16 KV ring, Q8_0 codebooks) only move the acceptance length; output identity comes from the target verify under
// VerifyScope (shared/dispatch_m.hpp) and the bit-exact DC-GDN commit in qwen4_graph.hpp.
//
// Multi-card: the drafter trunk is replicated on every rank (no drafter all-reduce, no P2P); only the target LM head
// is vocab-sharded. Each rank returns its slice's top-16 per row, the host merges them exactly (merge_topk16), and
// host workers score independent lattice rows from shared codebooks and rank 0 runs the walk.
//
// Credit: the kernels below are ports of the lab's own Inkling-2 DFlash-2 kernels
// (experiments/own-xpu-runtime/inkling2/src/dflash2.hpp, dflash2_kernels.hpp) to the Qwen4 geometry, with a causal
// block mask added. They live in b70::qdf2 so no Inkling header (and no Inkling device symbol) is pulled in.
//
// Kernel rules: grf_size<128>, SG16, no runtime-indexed private arrays (every register array is indexed by
// compile-time-unrolled loops only), per-row scratch in SLM.

#include "qwen4_dflash2_host.hpp"
#include "qwen4_df2_fast.hpp"
#include "qwen4_df2_wide.hpp"
#include "device.hpp"
#include "gemv_plan_runtime.hpp"
#include "kernel_plan_config.hpp"
#include "safetensors.hpp"
#include "tp_allreduce.hpp"
#include "xe2_df2_attn.hpp"
#include "xe2_dense_kquant_iq4xs_dpas_m8.hpp"
#include "xe2_gemv.hpp"
#include "xe2_ops.hpp"
#include "xe2_q40p_dpas_m8.hpp"

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#if !defined(__SYCL_DEVICE_ONLY__) && (defined(__x86_64__) || defined(_M_X64))
#include <immintrin.h>
// The normal x86 build has a baseline ISA. Compile only the selector for AVX-512F.
#if defined(__AVX512F__) || __has_attribute(target)
#define B70_QDF2_HOST_AVX512 1
#endif
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

namespace b70::qdf2 {

// The target verifies every proposal, including when lossless mode selects the drafter.
inline bool trunk_dpas_m8_enabled(int rows) {
    static const bool enabled = ::b70::env_flag("B70_DF2_DPAS_M8", true);
    return enabled && rows >= 6 && rows <= 8;
}

inline constexpr int QSG = 16;               // sub-group width
inline constexpr int KVS = 2 * KVD;          // 512: fused [k | v] row stride
inline constexpr int GU = 2 * F;             // 12288: fused [gate | up] row stride
inline constexpr int TOPK_AG = 32;           // stage-1 chunks per row
inline constexpr int TOPK_WG = 256;          // 16 SG16s
inline constexpr int SCORE_R_TILE = 128;
inline constexpr int ATTN_RH = 16;           // query rows per attention work-group
inline constexpr int ATTN_NR = B * GQ;       // 64 query rows per kv head
inline constexpr int ATTN_NRH = ATTN_NR / ATTN_RH;
inline constexpr int ATTN_FAST_NCH = 32;     // Wave-8N: max spans per kv head for b70::df2_attn (pO / pM / pL stride)
static_assert(ATTN_FAST_NCH >= ATTN_NCH, "qdf2: fast-attention span buffers must also hold the legacy spans");
static_assert(HD == 128 && ATTN_CH == 8 * QSG && ATTN_NR % ATTN_RH == 0 && R % SCORE_R_TILE == 0, "qdf2: kernel geometry");

#define QDF2_KERNEL_PROPS                                                                     \
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {                        \
        return sycl::ext::oneapi::experimental::properties{                                  \
            sycl::ext::intel::experimental::grf_size<128>,                                    \
            sycl::ext::oneapi::experimental::sub_group_size<QSG>};                           \
    }

// ---- device helpers --------------------------------------------------------------------------------------------

// Per-head RMSNorm over HD=128 (one work-group of HD lanes) + NeoX RoPE (pairs j, j+64) at `pos`.
// slm: HD/QSG partial sums followed by HD normalised values.
inline float head_norm_rope(sycl::nd_item<1> it, float xv, const float* wn, const float* inv_freq, int pos, float eps,
                            float* slm) {
    const auto sg = it.get_sub_group();
    const int dd = static_cast<int>(it.get_local_id(0));
    const int sgi = static_cast<int>(sg.get_group_linear_id());
    const int ln = static_cast<int>(sg.get_local_linear_id());
    const float part = sycl::reduce_over_group(sg, xv * xv, sycl::plus<float>());
    if (ln == 0) slm[sgi] = part;
    sycl::group_barrier(it.get_group());
    float tot = 0.0f;
#pragma unroll
    for (int i = 0; i < HD / QSG; ++i) tot += slm[i];
    const float xn = xv * (1.0f / sycl::sqrt(tot / static_cast<float>(HD) + eps)) * wn[dd];
    slm[HD / QSG + dd] = xn;
    sycl::group_barrier(it.get_group());
    const int j = dd & (HD / 2 - 1);
    const float fr = static_cast<float>(pos) * inv_freq[j];
    const float c = sycl::cos(fr);
    const float sn = sycl::sin(fr);
    const float a = slm[HD / QSG + j];
    const float b = slm[HD / QSG + j + HD / 2];
    return (dd < HD / 2) ? (a * c - b * sn) : (a * sn + b * c);
}

inline Cand sg_select_cand(const sycl::sub_group& sg, const Cand& c, uint32_t lane) noexcept {
    return Cand{sycl::select_from_group(sg, c.val, lane), sycl::select_from_group(sg, c.id, lane)};
}

inline Cand sg_xor_cand(const sycl::sub_group& sg, const Cand& c, uint32_t mask) noexcept {
    return Cand{sycl::permute_group_by_xor(sg, c.val, mask), sycl::permute_group_by_xor(sg, c.id, mask)};
}

// 16-lane bitonic sort in registers under cand_better (ascending = worst first).
inline Cand sg_bitonic_sort16(const sycl::sub_group& sg, Cand cur, int ln, bool ascending) noexcept {
#pragma unroll
    for (int k = 2; k <= TOPK; k <<= 1) {
#pragma unroll
        for (int j = k >> 1; j > 0; j >>= 1) {
            const Cand other = sg_xor_cand(sg, cur, static_cast<uint32_t>(j));
            const int partner = ln ^ j;
            const bool dir_desc = ((ln & k) == 0) ? !ascending : ascending;
            const bool keep_better = (ln < partner) == dir_desc;
            const bool cur_is_better = cand_better(cur, other);
            cur = (keep_better ? cur_is_better : !cur_is_better) ? cur : other;
        }
    }
    return cur;
}

// Bitonic merge of a sorted-descending `acc` with `inc` (unsorted, or already sorted descending).
inline Cand sg_bitonic_merge_top16(const sycl::sub_group& sg, Cand acc, Cand inc, int ln, bool inc_already_desc) noexcept {
    if (inc_already_desc) {
        inc = sg_select_cand(sg, inc, static_cast<uint32_t>(TOPK - 1 - ln));
    } else {
        inc = sg_bitonic_sort16(sg, inc, ln, /*ascending=*/true);
    }
    if (cand_better(inc, acc)) acc = inc;
#pragma unroll
    for (int stride = TOPK >> 1; stride > 0; stride >>= 1) {
        const Cand other = sg_xor_cand(sg, acc, static_cast<uint32_t>(stride));
        const bool hi_lane = (ln & stride) == 0;
        const bool acc_is_better = cand_better(acc, other);
        acc = (hi_lane ? acc_is_better : !acc_is_better) ? acc : other;
    }
    return acc;
}

inline float read_q8_0_dev(const uint8_t* base, int row, int col) noexcept {
    constexpr size_t nblk = static_cast<size_t>(R / GGUF_Q8_BLK);
    const uint8_t* blk = base + (static_cast<size_t>(row) * nblk + static_cast<size_t>(col / GGUF_Q8_BLK)) * GGUF_Q8_BYTES;
    const uint16_t d_bits = static_cast<uint16_t>(static_cast<uint16_t>(blk[0]) | static_cast<uint16_t>(static_cast<uint16_t>(blk[1]) << 8));
    const float d = static_cast<float>(sycl::bit_cast<sycl::half>(d_bits));
    return static_cast<float>(static_cast<int8_t>(blk[2 + (col % GGUF_Q8_BLK)])) * d;
}

// ---- kernels ---------------------------------------------------------------------------------------------------

// Multi-slot batch descriptors passed by the graph for C=2..8 batched DFlash-2 drafting & injection.
struct BatchSlotDesc {
    int slot = 0;
    int P0 = 0;
    int32_t anchor = 0;
    int n = 0;
};

struct BatchInjectDesc {
    int slot = 0;
    int pos0 = 0;
    int row0 = 0;
    int n = 0;
};

inline constexpr int MAX_BATCH_SLOTS = 8;

struct BatchTableArgs {
    int n_act = 0;
    int m_tot = 0;
    int n_tot = 0;
    int32_t anchor[MAX_BATCH_SLOTS]{};
    int32_t p0[MAX_BATCH_SLOTS]{};
    int32_t row_off[MAX_BATCH_SLOTS + 1]{};
    int32_t mask_off[MAX_BATCH_SLOTS + 1]{};
};

struct BatchInjectArgs {
    int n_items = 0;
    int n_inj = 0;
    int32_t slot[MAX_BATCH_SLOTS]{};
    int32_t pos0[MAX_BATCH_SLOTS]{};
    int32_t row0[MAX_BATCH_SLOTS]{};
    int32_t off[MAX_BATCH_SLOTS + 1]{};
};

// Target tap capture: fcat[t][j*E + c] = cur[t][c] for t < M (rk.d_cur right after the attention hc-mix).
struct TapCopyK {
    static constexpr int WG = 256;
    const float* src;
    float* fcat;
    int M;
    int j;
    QDF2_KERNEL_PROPS
    void operator()(sycl::nd_item<1> it) const {
        const size_t idx = it.get_global_id(0);
        if (idx >= static_cast<size_t>(M) * E) return;
        const size_t t = idx / E;
        const size_t c = idx % E;
        fcat[t * FCAT + static_cast<size_t>(j) * E + c] = src[idx];
    }
};

// Context K/V injection: k_norm + NeoX RoPE at p0 + t, FP16 store into the ring slot (p0 + t) & (RING - 1).
struct CtxKvK {
    const float* kv;          // [nc][KVS]
    const float* kn;          // [HD]
    const float* inv_freq;    // [HD/2]
    sycl::half* K;            // [RING][KVD]
    sycl::half* V;            // [RING][KVD]
    int p0;
    float eps;
    sycl::local_accessor<float, 1> slm;   // [HD/QSG + HD]
    QDF2_KERNEL_PROPS
    void operator()(sycl::nd_item<1> it) const {
        const int gi = static_cast<int>(it.get_group(0));
        const int t = gi / HKV;
        const int h = gi % HKV;
        const int dd = static_cast<int>(it.get_local_id(0));
        const float* row = kv + static_cast<size_t>(t) * KVS;
        const float xv = row[h * HD + dd];
        const float vv = row[KVD + h * HD + dd];
        const float ko = head_norm_rope(it, xv, kn, inv_freq, p0 + t, eps, &slm[0]);
        const size_t o = static_cast<size_t>((p0 + t) & (RING - 1)) * KVD + static_cast<size_t>(h * HD + dd);
        K[o] = static_cast<sycl::half>(ko);
        V[o] = static_cast<sycl::half>(vv);
    }
};

// CtxKvK for all NL layers in one launch: kv is [NL][nc][KVS], groups run over layer, row, kv head.
struct CtxKvAllK {
    const float* kv;
    const float *kn0, *kn1, *kn2, *kn3, *kn4;
    const float* inv_freq;
    sycl::half *K0, *K1, *K2, *K3, *K4;
    sycl::half *V0, *V1, *V2, *V3, *V4;
    int nc;
    int p0;
    float eps;
    sycl::local_accessor<float, 1> slm;   // [HD/QSG + HD]
    QDF2_KERNEL_PROPS
    void operator()(sycl::nd_item<1> it) const {
        const int gi = static_cast<int>(it.get_group(0));
        const int l = gi / (nc * HKV);
        const int t = (gi % (nc * HKV)) / HKV;
        const int h = gi % HKV;
        const int dd = static_cast<int>(it.get_local_id(0));
        const float* kn = l == 0 ? kn0 : l == 1 ? kn1 : l == 2 ? kn2 : l == 3 ? kn3 : kn4;
        sycl::half* K = l == 0 ? K0 : l == 1 ? K1 : l == 2 ? K2 : l == 3 ? K3 : K4;
        sycl::half* V = l == 0 ? V0 : l == 1 ? V1 : l == 2 ? V2 : l == 3 ? V3 : V4;
        const float* row = kv + static_cast<size_t>(l * nc + t) * KVS;
        const float xv = row[h * HD + dd];
        const float vv = row[KVD + h * HD + dd];
        const float ko = head_norm_rope(it, xv, kn, inv_freq, p0 + t, eps, &slm[0]);
        const size_t o = static_cast<size_t>((p0 + t) & (RING - 1)) * KVD + static_cast<size_t>(h * HD + dd);
        K[o] = static_cast<sycl::half>(ko);
        V[o] = static_cast<sycl::half>(vv);
    }
};
static_assert(NL == 5, "qdf2: CtxKvAllK carries five layers");

// In-place block Q/K per-head RMSNorm + NeoX RoPE at P0 + slot (grid: rows * (HQ + HKV) groups of HD).
struct QkNormRopeK {
    float* q;                 // [rows][QD]
    float* kv;                // [rows][KVS] (k = cols 0..KVD-1)
    const float* qn;
    const float* kn;
    const float* inv_freq;
    int P0;
    float eps;
    sycl::local_accessor<float, 1> slm;
    QDF2_KERNEL_PROPS
    void operator()(sycl::nd_item<1> it) const {
        const int gi = static_cast<int>(it.get_group(0));
        const int dd = static_cast<int>(it.get_local_id(0));
        const int t = gi / (HQ + HKV);
        const int hh = gi % (HQ + HKV);
        const bool isq = hh < HQ;
        float* p = isq ? (q + static_cast<size_t>(t) * QD + static_cast<size_t>(hh) * HD)
                       : (kv + static_cast<size_t>(t) * KVS + static_cast<size_t>(hh - HQ) * HD);
        const float xv = p[dd];
        const float o = head_norm_rope(it, xv, isq ? qn : kn, inv_freq, P0 + t, eps, &slm[0]);
        p[dd] = o;
    }
};

// Dynamic grouped causal conv along the block (k=2): w = base[side][tap][c] + dyn[t][side][tap][c/G];
// out[t][c] (+)= sum_tap w * hidden[t - tap][c] (zero before slot 0).
struct ConvK {
    static constexpr int WG = 256;
    const float* hidden;      // [rows][E]
    const float* dyn;         // [rows][CPROJ]
    const float* base;        // [2][CONV_K][E]
    float* out;               // [rows][E]
    int rows;
    int side;
    int add;
    QDF2_KERNEL_PROPS
    void operator()(sycl::nd_item<1> it) const {
        const size_t idx = it.get_global_id(0);
        if (idx >= static_cast<size_t>(rows) * E) return;
        const int t = static_cast<int>(idx / E);
        const int c = static_cast<int>(idx % E);
        const int g = c / CONV_G;
        const float* bs = base + static_cast<size_t>(side) * CONV_K * E;
        const float* dr = dyn + static_cast<size_t>(t) * CPROJ + static_cast<size_t>(side) * CONV_K * NGROUPS;
        float acc = 0.0f;
#pragma unroll
        for (int tap = 0; tap < CONV_K; ++tap) {
            const float w = bs[static_cast<size_t>(tap) * E + static_cast<size_t>(c)] + dr[tap * NGROUPS + g];
            const float xv = (t >= tap) ? hidden[static_cast<size_t>(t - tap) * E + static_cast<size_t>(c)] : 0.0f;
            const float term = w * xv;
            acc = (tap == 0) ? term : (acc + term);
        }
        out[idx] = add ? (out[idx] + acc) : acc;
    }
};

// act[t][i] = silu(gu[t][i]) * gu[t][F + i].
struct SiluMulK {
    static constexpr int WG = 256;
    const float* gu;
    float* act;
    int rows;
    QDF2_KERNEL_PROPS
    void operator()(sycl::nd_item<1> it) const {
        const size_t idx = it.get_global_id(0);
        if (idx >= static_cast<size_t>(rows) * F) return;
        const size_t t = idx / F;
        const size_t i = idx % F;
        const float gv = gu[t * GU + i];
        const float uv = gu[t * GU + F + i];
        act[idx] = (gv / (1.0f + sycl::exp(-gv))) * uv;
    }
};

// Causal sliding-window span attention for the B=8 block over the FP16 ring + the block's own K/V.
// Grid: HKV * nch * nrh groups of 128 (nrh row-halves of ATTN_RH query rows). Query row rg = slot * GQ + head.
// Cached key (position kp) is masked for slot when (P0 + slot) - kp >= WIN; block key t' is masked when t' > slot.
struct AttnSpanK {
    static constexpr int G = GQ;
    static constexpr int NR = ATTN_NR;
    static constexpr int RH = ATTN_RH;
    static constexpr int CH = ATTN_CH;
    static constexpr int WG = HD;
    static constexpr int NSG = WG / QSG;
    static_assert(CH == NSG * QSG, "AttnSpanK: chunk geometry");

    const float* q;               // [B][QD] (pre-scaled in kernel)
    const float* kvb;             // [B][KVS] block k | v (k already normed + roped)
    const sycl::half* K;          // ring [RING][KVD]
    const sycl::half* V;
    int P0;
    int lo;
    int nctx;
    int nk;
    int span;
    int nch;
    int nrh;
    float scale;
    float* pO;                    // [HKV][NR][ATTN_NCH][HD]
    float* pM;                    // [HKV][NR][ATTN_NCH]
    float* pL;
    sycl::local_accessor<float, 1> qs;   // [RH * HD]
    sycl::local_accessor<float, 1> ps;   // [RH * CH]
    sycl::local_accessor<float, 1> rs;   // [3 * RH]
    QDF2_KERNEL_PROPS

    void operator()(sycl::nd_item<1> it) const {
        const int gi = static_cast<int>(it.get_group(0));
        const int rh = gi % nrh;
        const int tmp = gi / nrh;
        const int kvh = tmp / nch;
        const int c = tmp % nch;
        const int r_base = rh * RH;
        const int li = static_cast<int>(it.get_local_id(0));
        const auto sg = it.get_sub_group();
        const int sgi = static_cast<int>(sg.get_group_linear_id());
        const int ln = static_cast<int>(sg.get_local_linear_id());

        for (int i = li; i < RH * HD; i += WG) {
            const int r = i / HD;
            const int dd = i % HD;
            const int rg = r_base + r;
            qs[i] = q[static_cast<size_t>(rg / G) * QD + static_cast<size_t>(kvh * G + (rg % G)) * HD + static_cast<size_t>(dd)] * scale;
        }
        if (li < RH) {
            rs[li] = -INFINITY;
            rs[RH + li] = 0.0f;
            rs[2 * RH + li] = 0.0f;
        }

        float acc[RH];
#pragma unroll
        for (int r = 0; r < RH; ++r) acc[r] = 0.0f;

        const int j0 = c * span;
        const int j1 = sycl::min(nk, j0 + span);

        for (int sb = j0; sb < j1; sb += CH) {
            const int nkc = sycl::min(CH, j1 - sb);
            sycl::group_barrier(it.get_group());

            {   // Scores: lane ln of sub-group sgi scores key sb + QSG*sgi + ln against the RH rows.
                const int kk = QSG * sgi + ln;
                const int j = sb + sycl::min(kk, nkc - 1);
                const bool cache = j < nctx;
                const sycl::half* kp = K + static_cast<size_t>((lo + j) & (RING - 1)) * KVD + static_cast<size_t>(kvh * HD);
                const float* kf = kvb + static_cast<size_t>(cache ? 0 : (j - nctx)) * KVS + static_cast<size_t>(kvh * HD);

                float sv[RH];
#pragma unroll
                for (int r = 0; r < RH; ++r) sv[r] = 0.0f;

                for (int d0 = 0; d0 < HD; d0 += QSG) {
                    float kv[QSG];
                    if (cache) {
#pragma unroll
                        for (int w = 0; w < QSG; ++w) kv[w] = static_cast<float>(kp[d0 + w]);
                    } else {
#pragma unroll
                        for (int w = 0; w < QSG; ++w) kv[w] = kf[d0 + w];
                    }
#pragma unroll
                    for (int rb = 0; rb < RH; rb += 8) {
                        float qv[8];
#pragma unroll
                        for (int r = 0; r < 8; ++r) qv[r] = qs[(rb + r) * HD + d0 + ln];
#pragma unroll
                        for (int u = 0; u < QSG; ++u) {
#pragma unroll
                            for (int r = 0; r < 8; ++r) {
                                const float q_val = sycl::select_from_group(sg, qv[r], static_cast<uint32_t>(u));
                                sv[rb + r] = sycl::fma(q_val, kv[u], sv[rb + r]);
                            }
                        }
                    }
                }
                const bool valid_key = (kk < nkc);
                const int64_t j_raw = static_cast<int64_t>(sb) + static_cast<int64_t>(kk);
                const bool is_cached = valid_key && (j_raw < static_cast<int64_t>(nctx));
                const int64_t kp_pos = is_cached ? (static_cast<int64_t>(lo) + j_raw) : 0;
                const int64_t t_blk = (valid_key && !is_cached) ? (j_raw - static_cast<int64_t>(nctx)) : 0;
#pragma unroll
                for (int r = 0; r < RH; ++r) {
                    const int slot = (r_base + r) / G;
                    const bool swa_masked =
                        is_cached && ((static_cast<int64_t>(P0) + static_cast<int64_t>(slot) - kp_pos) >= static_cast<int64_t>(WIN));
                    const bool causal_masked = valid_key && !is_cached && (t_blk > static_cast<int64_t>(slot));
                    ps[r * CH + kk] = (valid_key && !swa_masked && !causal_masked) ? sv[r] : -INFINITY;
                }
            }

            sycl::group_barrier(it.get_group());

            for (int r = sgi; r < RH; r += NSG) {
                float m = -INFINITY;
                for (int i = ln; i < CH; i += QSG) m = sycl::max(m, ps[r * CH + i]);
                m = sycl::reduce_over_group(sg, m, sycl::maximum<float>());
                const float mo = rs[r];
                const float mn = sycl::max(mo, m);
                float su = 0.0f;
                for (int i = ln; i < CH; i += QSG) {
                    const float pv = (mn > -INFINITY) ? sycl::exp(ps[r * CH + i] - mn) : 0.0f;
                    ps[r * CH + i] = pv;
                    su += pv;
                }
                su = sycl::reduce_over_group(sg, su, sycl::plus<float>());
                if (ln == 0) {
                    const float f = (mo > -INFINITY && mn > -INFINITY) ? sycl::exp(mo - mn) : 0.0f;
                    rs[r] = mn;
                    rs[RH + r] = rs[RH + r] * f + su;
                    rs[2 * RH + r] = f;
                }
            }

            sycl::group_barrier(it.get_group());

#pragma unroll
            for (int r = 0; r < RH; ++r) acc[r] *= rs[2 * RH + r];

            for (int k0 = 0; k0 < nkc; k0 += QSG) {
                float pv[RH];
#pragma unroll
                for (int r = 0; r < RH; ++r) pv[r] = ps[r * CH + k0 + ln];
#pragma unroll
                for (int u = 0; u < QSG; ++u) {
                    const int ku = sycl::min(k0 + u, nkc - 1);
                    const int j = sb + ku;
                    const float vv = (j < nctx)
                        ? static_cast<float>(V[static_cast<size_t>((lo + j) & (RING - 1)) * KVD + static_cast<size_t>(kvh * HD + li)])
                        : kvb[static_cast<size_t>(j - nctx) * KVS + static_cast<size_t>(KVD + kvh * HD + li)];
#pragma unroll
                    for (int r = 0; r < RH; ++r) {
                        const float p_val = sycl::select_from_group(sg, pv[r], static_cast<uint32_t>(u));
                        acc[r] = sycl::fma(p_val, vv, acc[r]);
                    }
                }
            }
        }

#pragma unroll
        for (int r = 0; r < RH; ++r) {
            const int rg = r_base + r;
            pO[((static_cast<size_t>(kvh) * NR + static_cast<size_t>(rg)) * ATTN_NCH + static_cast<size_t>(c)) * HD +
               static_cast<size_t>(li)] = acc[r];
        }
        if (li < RH) {
            const int rg = r_base + li;
            const size_t o = (static_cast<size_t>(kvh) * NR + static_cast<size_t>(rg)) * ATTN_NCH + static_cast<size_t>(c);
            pM[o] = rs[li];
            pL[o] = rs[RH + li];
        }
    }
};

// Combine spans per (kv head, query row) into F32 attn[slot][QD] (grid: HKV * rows_cov groups of HD).
struct AttnCombK {
    const float* pO;
    const float* pM;
    const float* pL;
    float* out;
    int nch;
    int rows_cov;
    QDF2_KERNEL_PROPS
    void operator()(sycl::nd_item<1> it) const {
        const int gi = static_cast<int>(it.get_group(0));
        const int kvh = gi / rows_cov;
        const int rg = gi % rows_cov;
        const int dd = static_cast<int>(it.get_local_id(0));
        const size_t base = (static_cast<size_t>(kvh) * ATTN_NR + static_cast<size_t>(rg)) * ATTN_NCH;
        float mx = -INFINITY;
        for (int cc = 0; cc < nch; ++cc) mx = sycl::max(mx, pM[base + static_cast<size_t>(cc)]);
        float su = 0.0f;
        float ov = 0.0f;
        for (int cc = 0; cc < nch; ++cc) {
            const float m = pM[base + static_cast<size_t>(cc)];
            const float f = (m > -INFINITY && mx > -INFINITY) ? sycl::exp(m - mx) : 0.0f;
            su += pL[base + static_cast<size_t>(cc)] * f;
            ov += pO[(base + static_cast<size_t>(cc)) * HD + static_cast<size_t>(dd)] * f;
        }
        out[static_cast<size_t>(rg / GQ) * QD + static_cast<size_t>(kvh * GQ + (rg % GQ)) * HD + static_cast<size_t>(dd)] =
            (su > 0.0f) ? (ov / su) : 0.0f;
    }
};

// ---- Wave-8M fused trunk kernels (B70_DF2_FUSED=1, default) ------------------------------------------------------
// Each one reproduces the bits of the unfused kernel chain it replaces (same expressions, same reduction trees, same
// sub-group widths, -ffp-contract=off). The A/B harness compares B70_DF2_FUSED=0 and =1 bit for bit.

// launch_rmsnorm's SLM tree (WG = 256: ssum[tid] += ssum[tid + st] for st = 128 .. 1) in 2 barriers: the 256 per-thread
// partials go to SLM once, then sub-group 0 lane L holds virtual threads L + 16m (m = 0..15) and runs the levels
// st >= 16 in registers (same pairs) and st = 8 .. 1 with xor shuffles (lane L < st adds lane L + st; IEEE addition is
// commutative, so each pair gives the stored tree's bits). Returns ssum[0] of the stock tree to every lane.
inline float rms_tree256(sycl::nd_item<1> it, float s, float* ssum) {
    const auto sg = it.get_sub_group();
    const int tid = static_cast<int>(it.get_local_id(0));
    const int sgi = static_cast<int>(sg.get_group_linear_id());
    const int ln = static_cast<int>(sg.get_local_linear_id());
    ssum[tid] = s;
    sycl::group_barrier(it.get_group());
    if (sgi == 0) {
        float p[16];
#pragma unroll
        for (int m = 0; m < 16; ++m) p[m] = ssum[ln + 16 * m];
#pragma unroll
        for (int m = 0; m < 8; ++m) p[m] = p[m] + p[m + 8];   // st = 128
#pragma unroll
        for (int m = 0; m < 4; ++m) p[m] = p[m] + p[m + 4];   // st = 64
#pragma unroll
        for (int m = 0; m < 2; ++m) p[m] = p[m] + p[m + 2];   // st = 32
        float v = p[0] + p[1];                                 // st = 16
#pragma unroll
        for (int st = 8; st > 0; st >>= 1) v = v + sycl::permute_group_by_xor(sg, v, static_cast<uint32_t>(st));
        if (ln == 0) ssum[256] = v;
    }
    sycl::group_barrier(it.get_group());
    return ssum[256];
}

// [conv(side 1) + residual], then RMSNorm of the row (replaces ConvK(side 1, add) + launch_rmsnorm, or with
// do_conv = 0 launch_rmsnorm alone). One 256-lane work-group per block row t: x[t][c] += sum_tap w * ao[t - tap][c]
// exactly as ConvK, then out[t - out_row0] = x[t] * (rsqrt(mean(x[t]^2) + eps) * post_scale) * nw with
// launch_rmsnorm's per-thread order (i = tid, tid + 256, ...) and tree (rms_tree256). Rows t < out_row0 update x only.
struct ConvResNormK {
    static constexpr int WG = 256;   // launch_rmsnorm's work-group: same per-thread sums, same tree
    static constexpr int NPER = E / WG;
    static_assert(E % WG == 0, "ConvResNormK: geometry");
    const float* ao;          // [rows][E] conv input
    const float* dyn;         // [rows][CPROJ]
    const float* base;        // [2][CONV_K][E]
    float* x;                 // [rows][E] residual, updated in place (row t by work-group t only)
    const float* nw;          // [E] norm weight
    float* out;               // norm output, row t at out + (t - out_row0) * E
    int out_row0;
    int do_conv;
    float eps;
    float post_scale;         // 1.0f at run time, as launch_rmsnorm's default argument
    sycl::local_accessor<float, 1> ssum;   // [WG + 1]
    QDF2_KERNEL_PROPS
    void operator()(sycl::nd_item<1> it) const {
        const int t = static_cast<int>(it.get_group(0));
        const int tid = static_cast<int>(it.get_local_id(0));
        const float* bs = do_conv ? (base + static_cast<size_t>(1) * CONV_K * E) : nullptr;
        const float* dr = do_conv ? (dyn + static_cast<size_t>(t) * CPROJ + static_cast<size_t>(1) * CONV_K * NGROUPS) : nullptr;
        float* xr = x + static_cast<size_t>(t) * E;
        float xv[NPER];
        float s = 0.0f;
#pragma unroll
        for (int k = 0; k < NPER; ++k) {
            const int c = tid + k * WG;
            float v = xr[c];
            if (do_conv) {
                const int g = c / CONV_G;
                float acc = 0.0f;
#pragma unroll
                for (int tap = 0; tap < CONV_K; ++tap) {
                    const float w = bs[static_cast<size_t>(tap) * E + static_cast<size_t>(c)] + dr[tap * NGROUPS + g];
                    const float hv = (t >= tap) ? ao[static_cast<size_t>(t - tap) * E + static_cast<size_t>(c)] : 0.0f;
                    const float term = w * hv;
                    acc = (tap == 0) ? term : (acc + term);
                }
                v = v + acc;
                xr[c] = v;
            }
            xv[k] = v;
            s += v * v;
        }
        float wv[NPER];   // norm weights loaded before the reduction (one dependent round trip fewer)
#pragma unroll
        for (int k = 0; k < NPER; ++k) wv[k] = nw[tid + k * WG];
        const float tot = rms_tree256(it, s, &ssum[0]);
        if (t < out_row0) return;
        const float inv = sycl::rsqrt(tot / static_cast<float>(E) + eps) * post_scale;
        float* om = out + static_cast<size_t>(t - out_row0) * E;
#pragma unroll
        for (int k = 0; k < NPER; ++k) om[tid + k * WG] = xv[k] * inv * wv[k];
    }
};

// Dynamic-conv kernel projection (Q8_0_P [CPROJ][E]) + conv(side 0) (replaces launch_gemm(cproj) + ConvK(side 0)).
// Work-group g (one per conv group, 8 SG16s) computes the 4 cproj rows (side, tap) of group g for all MC block rows.
// Sub-group s owns GemvKParQ8PKernel<8, MC>'s K slice s for all 4 rows at once (the activation float4s are loaded once
// and shared); every row keeps the stock per-lane mac order, the same sub-group reduction and the same 8-partial
// reduction (+ bias-or-0). Then dyn is written and conv(side 0) runs for the group's 16 channels x MC rows.
// Bit-identical to the stock call only where launch_gemm itself picks GemvKParQ8PKernel<8, M> (cproj_fused_exact).
template <int MC>
struct CprojConvK {
    static constexpr int WG_SG = 8;                  // the stock kernel's WG_SG (K split)
    static constexpr int NJ = 2 * CONV_K;            // (side, tap) rows per conv group
    static constexpr int WG = WG_SG * QSG;           // 128
    static_assert(MC >= 1 && MC <= B && B * CONV_G == WG && NJ <= WG_SG, "CprojConvK: geometry");
    const uint8_t* W;         // planar Q8_0_P: int8 [CPROJ][E], then FP16 scales [CPROJ][E/32]
    const float* hh;          // [MC][E]
    float* dyn;               // [MC][CPROJ]
    const float* base;        // [2][CONV_K][E] (side 0 used)
    float* xc;                // [MC][E]
    const float* bias;        // nullptr at run time (launch_gemm's default), kept as a runtime load like the stock kernel
    sycl::local_accessor<float, 1> s_acc;   // [NJ][MC][WG_SG]
    sycl::local_accessor<float, 1> s_dyn;   // [CONV_K][MC] side-0 taps
    QDF2_KERNEL_PROPS
    void operator()(sycl::nd_item<1> it) const {
        constexpr int N = CPROJ;
        constexpr int K = E;
        constexpr int n_blocks = K / 32;
        const auto sg = it.get_sub_group();
        const int g = static_cast<int>(it.get_group(0));
        const int li = static_cast<int>(it.get_local_id(0));
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int blk_half = lane >> 3;
        const uint16_t* sc = reinterpret_cast<const uint16_t*>(W + static_cast<size_t>(N) * static_cast<size_t>(K));

        float acc[NJ][MC];
#pragma unroll
        for (int jr = 0; jr < NJ; ++jr) {
#pragma unroll
            for (int m = 0; m < MC; ++m) acc[jr][m] = 0.0f;
        }
        const int total_pairs = n_blocks >> 1;
        const int p_per_sg = (total_pairs + WG_SG - 1) / WG_SG;
        const int b_start = (sg_id * p_per_sg) * 2;
        int b_end = b_start + p_per_sg * 2;
        if (b_end > n_blocks) b_end = n_blocks;
        for (int b0 = b_start; b0 < b_end; b0 += 16) {
            const int rem_b = b_end - b0;
            const int lim_b = (rem_b < 16) ? rem_b : 16;
            float d_vec[NJ];
#pragma unroll
            for (int jr = 0; jr < NJ; ++jr) {
                const int row = jr * NGROUPS + g;   // = side * CONV_K * NGROUPS + tap * NGROUPS + g
                d_vec[jr] = (lane < lim_b)
                    ? ::b70::f16_bits_to_f32(sc[static_cast<size_t>(row) * static_cast<size_t>(n_blocks) + static_cast<size_t>(b0 + lane)])
                    : 0.0f;
            }
            for (int bi = 0; bi < lim_b; bi += 2) {
                const int k_off = (b0 + bi) * 32 + lane * 4;
                sycl::float4 xv[MC];
#pragma unroll
                for (int m = 0; m < MC; ++m) {
                    const float* hp = hh + static_cast<size_t>(m) * K + k_off;
                    xv[m] = sycl::float4(hp[0], hp[1], hp[2], hp[3]);
                }
#pragma unroll
                for (int jr = 0; jr < NJ; ++jr) {
                    const int row = jr * NGROUPS + g;
                    const uint8_t* wp = W + static_cast<size_t>(row) * static_cast<size_t>(K) + k_off;
                    const uint32_t q4 = static_cast<uint32_t>(wp[0]) |
                                        (static_cast<uint32_t>(wp[1]) << 8) |
                                        (static_cast<uint32_t>(wp[2]) << 16) |
                                        (static_cast<uint32_t>(wp[3]) << 24);
                    const float d = sycl::select_from_group(sg, d_vec[jr], static_cast<uint32_t>(bi + blk_half));
                    const float w0 = static_cast<float>(static_cast<int8_t>( q4        & 0xFFu));
                    const float w1 = static_cast<float>(static_cast<int8_t>((q4 >>  8) & 0xFFu));
                    const float w2 = static_cast<float>(static_cast<int8_t>((q4 >> 16) & 0xFFu));
                    const float w3 = static_cast<float>(static_cast<int8_t>((q4 >> 24) & 0xFFu));
#pragma unroll
                    for (int m = 0; m < MC; ++m) {
                        const float dot4 = ::b70::mac(::b70::mac(::b70::mac(w0 * xv[m].x(), w1, xv[m].y()), w2, xv[m].z()), w3, xv[m].w());
                        acc[jr][m] = ::b70::mac(acc[jr][m], d, dot4);
                    }
                }
            }
        }
#pragma unroll
        for (int jr = 0; jr < NJ; ++jr) {
#pragma unroll
            for (int m = 0; m < MC; ++m) {
                const float sg_sum = sycl::reduce_over_group(sg, acc[jr][m], sycl::plus<float>());
                if (lane == 0) s_acc[(jr * MC + m) * WG_SG + sg_id] = sg_sum;
            }
        }
        sycl::group_barrier(it.get_group());

        if (sg_id < NJ) {   // sub-group jr finishes row jr exactly as the stock kernel's sub-group 0 does
            const int jr = sg_id;
            const int row = jr * NGROUPS + g;
            const float bv = bias ? bias[row] : 0.0f;
#pragma unroll
            for (int m = 0; m < MC; ++m) {
                const float v = (lane < WG_SG) ? s_acc[(jr * MC + m) * WG_SG + lane] : 0.0f;
                const float tot = sycl::reduce_over_group(sg, v, sycl::plus<float>());
                if (lane == 0) {
                    const float val = tot + bv;
                    dyn[static_cast<size_t>(m) * N + static_cast<size_t>(row)] = val;
                    if (jr < CONV_K) s_dyn[jr * MC + m] = val;
                }
            }
        }
        sycl::group_barrier(it.get_group());

        // conv(side 0) on channels [g * CONV_G, (g + 1) * CONV_G) of rows 0..MC-1 (ConvK's expressions).
        const int t = li / CONV_G;
        if (t < MC) {
            const int c = g * CONV_G + (li % CONV_G);
            float cacc = 0.0f;
#pragma unroll
            for (int tap = 0; tap < CONV_K; ++tap) {
                const float w = base[static_cast<size_t>(tap) * E + static_cast<size_t>(c)] + s_dyn[tap * MC + t];
                const float hv = (t >= tap) ? hh[static_cast<size_t>(t - tap) * E + static_cast<size_t>(c)] : 0.0f;
                const float term = w * hv;
                cacc = (tap == 0) ? term : (cacc + term);
            }
            xc[static_cast<size_t>(t) * E + static_cast<size_t>(c)] = cacc;
        }
    }
};

// AttnSpanK on RH_ query rows per work-group, with AttnCombK folded in when the block needs a single span.
// Each output's arithmetic is RH-independent (a row's scores are fma chains over d, its softmax is one sub-group's
// sweep, its P.V is an fma chain over keys; spans and 128-key chunks are unchanged), so RH_ = 8 doubles the
// work-groups at short context with AttnSpanK's bits. nch == 1: the span is combined in registers with AttnCombK's
// expressions (max from -inf, f = exp(m - mx), su / ov seeded with 0.0f) and written to out; nch > 1: pO / pM / pL
// are written as AttnSpanK does and the host launches AttnCombK over the same rows.
template <int RH_>
struct AttnFusedK {
    static constexpr int G = GQ;
    static constexpr int NR = ATTN_NR;
    static constexpr int RH = RH_;
    static constexpr int CH = ATTN_CH;
    static constexpr int WG = HD;
    static constexpr int NSG = WG / QSG;
    static_assert(CH == NSG * QSG && RH % 8 == 0 && NR % RH == 0 && RH <= WG, "AttnFusedK: chunk geometry");

    const float* q;               // [B][QD] (normed + roped by QkNormRopeK; pre-scaled here)
    const float* kvb;             // [B][KVS] block k | v (k already normed + roped)
    const sycl::half* K;          // ring [RING][KVD]
    const sycl::half* V;
    int P0;
    int lo;
    int nctx;
    int nk;
    int span;
    int nch;
    int nrh;
    float scale;
    float* pO;                    // [HKV][NR][ATTN_NCH][HD]
    float* pM;                    // [HKV][NR][ATTN_NCH]
    float* pL;
    float* out;                   // [B][QD] (nch == 1)
    sycl::local_accessor<float, 1> qs;   // [RH * HD]
    sycl::local_accessor<float, 1> ps;   // [RH * CH]
    sycl::local_accessor<float, 1> rs;   // [3 * RH]
    QDF2_KERNEL_PROPS

    void operator()(sycl::nd_item<1> it) const {
        const int gi = static_cast<int>(it.get_group(0));
        const int rh = gi % nrh;
        const int tmp = gi / nrh;
        const int kvh = tmp / nch;
        const int c = tmp % nch;
        const int r_base = rh * RH;
        const int li = static_cast<int>(it.get_local_id(0));
        const auto sg = it.get_sub_group();
        const int sgi = static_cast<int>(sg.get_group_linear_id());
        const int ln = static_cast<int>(sg.get_local_linear_id());

        for (int i = li; i < RH * HD; i += WG) {
            const int r = i / HD;
            const int dd = i % HD;
            const int rg = r_base + r;
            qs[i] = q[static_cast<size_t>(rg / G) * QD + static_cast<size_t>(kvh * G + (rg % G)) * HD + static_cast<size_t>(dd)] * scale;
        }
        if (li < RH) {
            rs[li] = -INFINITY;
            rs[RH + li] = 0.0f;
            rs[2 * RH + li] = 0.0f;
        }

        float acc[RH];
#pragma unroll
        for (int r = 0; r < RH; ++r) acc[r] = 0.0f;

        const int j0 = c * span;
        const int j1 = sycl::min(nk, j0 + span);

        for (int sb = j0; sb < j1; sb += CH) {
            const int nkc = sycl::min(CH, j1 - sb);
            sycl::group_barrier(it.get_group());

            {   // Scores: lane ln of sub-group sgi scores key sb + QSG*sgi + ln against the RH rows.
                const int kk = QSG * sgi + ln;
                const int j = sb + sycl::min(kk, nkc - 1);
                const bool cache = j < nctx;
                const sycl::half* kp = K + static_cast<size_t>((lo + j) & (RING - 1)) * KVD + static_cast<size_t>(kvh * HD);
                const float* kf = kvb + static_cast<size_t>(cache ? 0 : (j - nctx)) * KVS + static_cast<size_t>(kvh * HD);

                float sv[RH];
#pragma unroll
                for (int r = 0; r < RH; ++r) sv[r] = 0.0f;

                for (int d0 = 0; d0 < HD; d0 += QSG) {
                    float kv[QSG];
                    if (cache) {
#pragma unroll
                        for (int w = 0; w < QSG; ++w) kv[w] = static_cast<float>(kp[d0 + w]);
                    } else {
#pragma unroll
                        for (int w = 0; w < QSG; ++w) kv[w] = kf[d0 + w];
                    }
#pragma unroll
                    for (int rb = 0; rb < RH; rb += 8) {
                        float qv[8];
#pragma unroll
                        for (int r = 0; r < 8; ++r) qv[r] = qs[(rb + r) * HD + d0 + ln];
#pragma unroll
                        for (int u = 0; u < QSG; ++u) {
#pragma unroll
                            for (int r = 0; r < 8; ++r) {
                                const float q_val = sycl::select_from_group(sg, qv[r], static_cast<uint32_t>(u));
                                sv[rb + r] = sycl::fma(q_val, kv[u], sv[rb + r]);
                            }
                        }
                    }
                }
                const bool valid_key = (kk < nkc);
                const int64_t j_raw = static_cast<int64_t>(sb) + static_cast<int64_t>(kk);
                const bool is_cached = valid_key && (j_raw < static_cast<int64_t>(nctx));
                const int64_t kp_pos = is_cached ? (static_cast<int64_t>(lo) + j_raw) : 0;
                const int64_t t_blk = (valid_key && !is_cached) ? (j_raw - static_cast<int64_t>(nctx)) : 0;
#pragma unroll
                for (int r = 0; r < RH; ++r) {
                    const int slot = (r_base + r) / G;
                    const bool swa_masked =
                        is_cached && ((static_cast<int64_t>(P0) + static_cast<int64_t>(slot) - kp_pos) >= static_cast<int64_t>(WIN));
                    const bool causal_masked = valid_key && !is_cached && (t_blk > static_cast<int64_t>(slot));
                    ps[r * CH + kk] = (valid_key && !swa_masked && !causal_masked) ? sv[r] : -INFINITY;
                }
            }

            sycl::group_barrier(it.get_group());

            for (int r = sgi; r < RH; r += NSG) {
                float m = -INFINITY;
                for (int i = ln; i < CH; i += QSG) m = sycl::max(m, ps[r * CH + i]);
                m = sycl::reduce_over_group(sg, m, sycl::maximum<float>());
                const float mo = rs[r];
                const float mn = sycl::max(mo, m);
                float su = 0.0f;
                for (int i = ln; i < CH; i += QSG) {
                    const float pv = (mn > -INFINITY) ? sycl::exp(ps[r * CH + i] - mn) : 0.0f;
                    ps[r * CH + i] = pv;
                    su += pv;
                }
                su = sycl::reduce_over_group(sg, su, sycl::plus<float>());
                if (ln == 0) {
                    const float f = (mo > -INFINITY && mn > -INFINITY) ? sycl::exp(mo - mn) : 0.0f;
                    rs[r] = mn;
                    rs[RH + r] = rs[RH + r] * f + su;
                    rs[2 * RH + r] = f;
                }
            }

            sycl::group_barrier(it.get_group());

#pragma unroll
            for (int r = 0; r < RH; ++r) acc[r] *= rs[2 * RH + r];

            for (int k0 = 0; k0 < nkc; k0 += QSG) {
                float pv[RH];
#pragma unroll
                for (int r = 0; r < RH; ++r) pv[r] = ps[r * CH + k0 + ln];
#pragma unroll
                for (int u = 0; u < QSG; ++u) {
                    const int ku = sycl::min(k0 + u, nkc - 1);
                    const int j = sb + ku;
                    const float vv = (j < nctx)
                        ? static_cast<float>(V[static_cast<size_t>((lo + j) & (RING - 1)) * KVD + static_cast<size_t>(kvh * HD + li)])
                        : kvb[static_cast<size_t>(j - nctx) * KVS + static_cast<size_t>(KVD + kvh * HD + li)];
#pragma unroll
                    for (int r = 0; r < RH; ++r) {
                        const float p_val = sycl::select_from_group(sg, pv[r], static_cast<uint32_t>(u));
                        acc[r] = sycl::fma(p_val, vv, acc[r]);
                    }
                }
            }
        }

        if (nch == 1) {   // AttnCombK over one span, from registers
#pragma unroll
            for (int r = 0; r < RH; ++r) {
                const int rg = r_base + r;
                const float m = rs[r];
                float mx = -INFINITY;
                mx = sycl::max(mx, m);
                float su = 0.0f;
                float ov = 0.0f;
                const float f = (m > -INFINITY && mx > -INFINITY) ? sycl::exp(m - mx) : 0.0f;
                su += rs[RH + r] * f;
                ov += acc[r] * f;
                out[static_cast<size_t>(rg / G) * QD + static_cast<size_t>(kvh * G + (rg % G)) * HD + static_cast<size_t>(li)] =
                    (su > 0.0f) ? (ov / su) : 0.0f;
            }
            return;
        }
#pragma unroll
        for (int r = 0; r < RH; ++r) {
            const int rg = r_base + r;
            pO[((static_cast<size_t>(kvh) * NR + static_cast<size_t>(rg)) * ATTN_NCH + static_cast<size_t>(c)) * HD +
               static_cast<size_t>(li)] = acc[r];
        }
        if (li < RH) {
            const int rg = r_base + li;
            const size_t o = (static_cast<size_t>(kvh) * NR + static_cast<size_t>(rg)) * ATTN_NCH + static_cast<size_t>(c);
            pM[o] = rs[li];
            pL[o] = rs[RH + li];
        }
    }
};

// Top-16 stage 1: each work-group reduces one of TOPK_AG chunks of a logits row to a sorted top-16.
// Columns [0, n1): logits[r * ld + c], global id = id_map ? id_map[c] : v_off + c. Columns [n1, Vs) (Wave-8H
// prefix+tail draft shortlist): logits2[r * ld2 + (c - n1)], global id = id2 + (c - n1). Full head: n1 = Vs.
struct TopKStage1K {
    static constexpr int WG = TOPK_WG;
    static constexpr int NSG = WG / QSG;
    const float* logits;
    const int32_t* id_map;
    int v_off;
    float* scratch_val;
    int32_t* scratch_id;
    int Vs;
    int ld;
    int span;
    const float* logits2;
    int n1;
    int ld2;
    int id2;
    sycl::local_accessor<float, 1> sm_v;
    sycl::local_accessor<int32_t, 1> sm_i;
    QDF2_KERNEL_PROPS
    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int g = static_cast<int>(it.get_group(0));
        const int r = g / TOPK_AG;
        const int a = g % TOPK_AG;
        const int sgi = static_cast<int>(sg.get_group_linear_id());
        const int ln = static_cast<int>(sg.get_local_linear_id());
        const float* row = logits + static_cast<size_t>(r) * static_cast<size_t>(ld);
        const float* row2 = logits2 + static_cast<size_t>(r) * static_cast<size_t>(ld2);
        const int c_lo = a * span;
        const int c_hi = sycl::min(Vs, c_lo + span);

        Cand acc = make_sentinel_cand();
        for (int base_c = c_lo + sgi * QSG; base_c < c_hi; base_c += WG) {
            const int c = base_c + ln;
            Cand inc = make_sentinel_cand();
            if (c < c_hi) {
                inc = (c < n1) ? make_cand(row[c], id_map ? id_map[c] : (v_off + c))
                               : make_cand(row2[c - n1], id2 + (c - n1));
            }
            const Cand thresh = sg_select_cand(sg, acc, static_cast<uint32_t>(TOPK - 1));
            if (sycl::any_of_group(sg, cand_better(inc, thresh))) {
                acc = sg_bitonic_merge_top16(sg, acc, inc, ln, /*inc_already_desc=*/false);
            }
        }
        sm_v[sgi * TOPK + ln] = acc.val;
        sm_i[sgi * TOPK + ln] = acc.id;
        sycl::group_barrier(it.get_group());
        for (int half = NSG / 2; half > 0; half >>= 1) {
            if (sgi < half) {
                const Cand other{sm_v[(sgi + half) * TOPK + ln], sm_i[(sgi + half) * TOPK + ln]};
                acc = sg_bitonic_merge_top16(sg, acc, other, ln, /*inc_already_desc=*/true);
                sm_v[sgi * TOPK + ln] = acc.val;
                sm_i[sgi * TOPK + ln] = acc.id;
            }
            sycl::group_barrier(it.get_group());
        }
        if (sgi == 0) {
            const size_t o = static_cast<size_t>(g) * TOPK + static_cast<size_t>(ln);
            scratch_val[o] = acc.val;
            scratch_id[o] = acc.id;
        }
    }
};

// Top-16 stage 2: merge the TOPK_AG sorted chunk lists of a row -> cands (Cand{val, id}, best first).
struct TopKStage2K {
    static constexpr int WG = TOPK_WG;
    static constexpr int NSG = WG / QSG;
    static_assert(2 * NSG == TOPK_AG, "TopKStage2K: one sub-group merges two chunk lists");
    const float* scratch_val;
    const int32_t* scratch_id;
    Cand* cands;
    sycl::local_accessor<float, 1> sm_v;
    sycl::local_accessor<int32_t, 1> sm_i;
    QDF2_KERNEL_PROPS
    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int r = static_cast<int>(it.get_group(0));
        const int sgi = static_cast<int>(sg.get_group_linear_id());
        const int ln = static_cast<int>(sg.get_local_linear_id());
        const size_t row_off = static_cast<size_t>(r) * TOPK_AG * TOPK;
        const size_t off0 = row_off + static_cast<size_t>(2 * sgi) * TOPK + static_cast<size_t>(ln);
        const size_t off1 = off0 + TOPK;
        Cand acc{scratch_val[off0], scratch_id[off0]};
        const Cand b1{scratch_val[off1], scratch_id[off1]};
        acc = sg_bitonic_merge_top16(sg, acc, b1, ln, /*inc_already_desc=*/true);
        sm_v[sgi * TOPK + ln] = acc.val;
        sm_i[sgi * TOPK + ln] = acc.id;
        sycl::group_barrier(it.get_group());
        for (int half = NSG / 2; half > 0; half >>= 1) {
            if (sgi < half) {
                const Cand other{sm_v[(sgi + half) * TOPK + ln], sm_i[(sgi + half) * TOPK + ln]};
                acc = sg_bitonic_merge_top16(sg, acc, other, ln, /*inc_already_desc=*/true);
                sm_v[sgi * TOPK + ln] = acc.val;
                sm_i[sgi * TOPK + ln] = acc.id;
            }
            sycl::group_barrier(it.get_group());
        }
        if (sgi == 0) {
            cands[static_cast<size_t>(r) * TOPK + static_cast<size_t>(ln)] = acc;
        }
    }
};

// Selector score with GGUF Q8_0 codebooks (one work-group of 16 SG16s per draft step s; sub-group = predecessor,
// lane = successor): score[s][p][k] = cands[s][k].val + sum_r prev[pred_p][r] * gate[s][r] * next[cand_k][r]
// in strict ascending r order (pred of step 0 = anchor). Non-finite or out-of-vocab -> -inf.
struct SelectorScoreK {
    static constexpr int WG = TOPK * QSG;
    const float* gate;
    const Cand* cands;
    const uint8_t* prev_cb;
    const uint8_t* next_cb;
    float* scores;
    int32_t anchor_id;
    sycl::local_accessor<float, 1> pred_s;   // [TOPK][SCORE_R_TILE]
    sycl::local_accessor<float, 1> succ_s;   // [SCORE_R_TILE][TOPK]
    QDF2_KERNEL_PROPS
    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int s = static_cast<int>(it.get_group(0));
        const int li = static_cast<int>(it.get_local_id(0));
        const int p = static_cast<int>(sg.get_group_linear_id());
        const int ln = static_cast<int>(sg.get_local_linear_id());
        const float* gs = gate + static_cast<size_t>(s) * R;
        float acc = 0.0f;
        for (int r0 = 0; r0 < R; r0 += SCORE_R_TILE) {
            for (int idx = li; idx < TOPK * SCORE_R_TILE; idx += WG) {
                const int pp = idx / SCORE_R_TILE;
                const int rr = idx % SCORE_R_TILE;
                const int32_t pid = (s == 0) ? anchor_id : cands[static_cast<size_t>(s - 1) * TOPK + static_cast<size_t>(pp)].id;
                const float pr = (pid >= 0 && pid < VOCAB) ? read_q8_0_dev(prev_cb, pid, r0 + rr) : 0.0f;
                pred_s[pp * SCORE_R_TILE + rr] = pr * gs[r0 + rr];
            }
            for (int idx = li; idx < TOPK * SCORE_R_TILE; idx += WG) {
                const int kk = idx / SCORE_R_TILE;
                const int rr = idx % SCORE_R_TILE;
                const int32_t sid = cands[static_cast<size_t>(s) * TOPK + static_cast<size_t>(kk)].id;
                succ_s[rr * TOPK + kk] = (sid >= 0 && sid < VOCAB) ? read_q8_0_dev(next_cb, sid, r0 + rr) : 0.0f;
            }
            sycl::group_barrier(it.get_group());
            for (int rr = 0; rr < SCORE_R_TILE; ++rr) acc = acc + pred_s[p * SCORE_R_TILE + rr] * succ_s[rr * TOPK + ln];
            sycl::group_barrier(it.get_group());
        }
        const int32_t pred_id = (s == 0) ? anchor_id : cands[static_cast<size_t>(s - 1) * TOPK + static_cast<size_t>(p)].id;
        const Cand succ = cands[static_cast<size_t>(s) * TOPK + static_cast<size_t>(ln)];
        const bool ids_ok = (pred_id >= 0 && pred_id < VOCAB && succ.id >= 0 && succ.id < VOCAB);
        const float u = succ.val;
        float out_val = -INFINITY;
        if (ids_ok && is_finite_f32(u) && is_finite_f32(acc)) {
            const float sum = u + acc;
            out_val = is_finite_f32(sum) ? sum : -INFINITY;
        }
        scores[(static_cast<size_t>(s) * TOPK + static_cast<size_t>(p)) * TOPK + static_cast<size_t>(ln)] = out_val;
    }
};

// Populates device row/mask mapping tables for batched multi-slot DFlash-2 (1 WG of 64 lanes, 0 H2D memcpy).
struct InitBatchTablesK {
    static constexpr int WG = 64;
    BatchTableArgs args;
    int32_t* row_tok;
    int32_t* row_local;
    int32_t* row_p0;
    int32_t* row_mask;
    int32_t* mask_local;
    int32_t* mask_anchor;
    QDF2_KERNEL_PROPS
    void operator()(sycl::nd_item<1> it) const {
        const int t = static_cast<int>(it.get_local_id(0));
        if (t < args.m_tot) {
            int r0 = 0;
            int m0 = 0;
            int32_t anc = 0;
            int32_t p0 = 0;
#pragma unroll
            for (int s = 0; s < MAX_BATCH_SLOTS; ++s) {
                if (s < args.n_act && t >= args.row_off[s] && t < args.row_off[s + 1]) {
                    r0 = args.row_off[s];
                    m0 = args.mask_off[s];
                    anc = args.anchor[s];
                    p0 = args.p0[s];
                }
            }
            const int loc = t - r0;
            row_local[t] = loc;
            row_p0[t] = p0;
            row_tok[t] = (loc == 0) ? anc : MASK_ID;
            row_mask[t] = (loc > 0) ? (m0 + loc - 1) : -1;
        }
        if (t < args.n_tot) {
            int m0 = 0;
            int32_t anc = 0;
#pragma unroll
            for (int s = 0; s < MAX_BATCH_SLOTS; ++s) {
                if (s < args.n_act && t >= args.mask_off[s] && t < args.mask_off[s + 1]) {
                    m0 = args.mask_off[s];
                    anc = args.anchor[s];
                }
            }
            mask_local[t] = t - m0;
            mask_anchor[t] = anc;
        }
    }
};

// Populates device tables for batched multi-slot context K/V injection (1 WG of 64 lanes, 0 H2D memcpy).
struct InitInjectTablesK {
    static constexpr int WG = 64;
    BatchInjectArgs args;
    int32_t* inj_src;
    int32_t* inj_slot;
    int32_t* inj_pos;
    QDF2_KERNEL_PROPS
    void operator()(sycl::nd_item<1> it) const {
        const int t = static_cast<int>(it.get_local_id(0));
        if (t >= args.n_inj) return;
        int off0 = 0;
        int32_t sl = 0;
        int32_t p0 = 0;
        int32_t r0 = 0;
#pragma unroll
        for (int s = 0; s < MAX_BATCH_SLOTS; ++s) {
            if (s < args.n_items && t >= args.off[s] && t < args.off[s + 1]) {
                off0 = args.off[s];
                sl = args.slot[s];
                p0 = args.pos0[s];
                r0 = args.row0[s];
            }
        }
        const int loc = t - off0;
        inj_src[t] = r0 + loc;
        inj_slot[t] = sl;
        inj_pos[t] = p0 + loc;
    }
};

// Compacts non-contiguous committed fcat tap rows into a contiguous tail slice [dst_off, dst_off + n_inj).
struct FcatCompactK {
    static constexpr int WG = 256;
    float* fcat;
    const int32_t* src_rows;
    int dst_off;
    int n_inj;
    QDF2_KERNEL_PROPS
    void operator()(sycl::nd_item<1> it) const {
        const size_t idx = it.get_global_id(0);
        if (idx >= static_cast<size_t>(n_inj) * FCAT) return;
        const int r = static_cast<int>(idx / FCAT);
        const size_t c = idx % FCAT;
        const int sr = src_rows[r];
        fcat[static_cast<size_t>(dst_off + r) * FCAT + c] = fcat[static_cast<size_t>(sr) * FCAT + c];
    }
};

// Batched context K/V injection across multiple slots into per-slot FP16 rings.
struct CtxKvBatchK {
    const float* kv;          // [n_inj][KVS]
    const float* kn;          // [HD]
    const float* inv_freq;    // [HD/2]
    sycl::half* K;            // [num_slots][RING][KVD]
    sycl::half* V;            // [num_slots][RING][KVD]
    const int32_t* inj_slot;  // [n_inj]
    const int32_t* inj_pos;   // [n_inj]
    size_t slot_ring_elems;
    float eps;
    sycl::local_accessor<float, 1> slm;   // [HD/QSG + HD]
    QDF2_KERNEL_PROPS
    void operator()(sycl::nd_item<1> it) const {
        const int gi = static_cast<int>(it.get_group(0));
        const int t = gi / HKV;
        const int h = gi % HKV;
        const int dd = static_cast<int>(it.get_local_id(0));
        const int slot = inj_slot[t];
        const int p = inj_pos[t];
        const float* row = kv + static_cast<size_t>(t) * KVS;
        const float xv = row[h * HD + dd];
        const float vv = row[KVD + h * HD + dd];
        const float ko = head_norm_rope(it, xv, kn, inv_freq, p, eps, &slm[0]);
        const size_t roff = static_cast<size_t>(slot) * slot_ring_elems;
        const size_t o = roff + static_cast<size_t>(p & (RING - 1)) * KVD + static_cast<size_t>(h * HD + dd);
        K[o] = static_cast<sycl::half>(ko);
        V[o] = static_cast<sycl::half>(vv);
    }
};

// Batched in-place Q/K RMSNorm + NeoX RoPE across multiple active slots (0-ULP bit-identical to QkNormRopeK).
struct QkNormRopeBatchK {
    float* q;                 // [m_tot][QD]
    float* kv;                // [m_tot][KVS]
    const float* qn;
    const float* kn;
    const float* inv_freq;
    const int32_t* row_local; // [m_tot]
    const int32_t* row_p0;    // [m_tot]
    float eps;
    sycl::local_accessor<float, 1> slm;
    QDF2_KERNEL_PROPS
    void operator()(sycl::nd_item<1> it) const {
        const int gi = static_cast<int>(it.get_group(0));
        const int dd = static_cast<int>(it.get_local_id(0));
        const int t = gi / (HQ + HKV);
        const int hh = gi % (HQ + HKV);
        const bool isq = hh < HQ;
        float* p = isq ? (q + static_cast<size_t>(t) * QD + static_cast<size_t>(hh) * HD)
                       : (kv + static_cast<size_t>(t) * KVS + static_cast<size_t>(hh - HQ) * HD);
        const float xv = p[dd];
        const int pos = row_p0[t] + row_local[t];
        const float o = head_norm_rope(it, xv, isq ? qn : kn, inv_freq, pos, eps, &slm[0]);
        p[dd] = o;
    }
};

// Batched grouped causal conv across multiple slots (respects per-slot block boundary via row_local).
struct ConvBatchK {
    static constexpr int WG = 256;
    const float* hidden;      // [rows][E]
    const float* dyn;         // [rows][CPROJ]
    const float* base;        // [2][CONV_K][E]
    const int32_t* row_local; // [rows]
    float* out;               // [rows][E]
    int rows;
    int side;
    int add;
    QDF2_KERNEL_PROPS
    void operator()(sycl::nd_item<1> it) const {
        const size_t idx = it.get_global_id(0);
        if (idx >= static_cast<size_t>(rows) * E) return;
        const int t = static_cast<int>(idx / E);
        const int c = static_cast<int>(idx % E);
        const int loc = row_local[t];
        const int g = c / CONV_G;
        const float* bs = base + static_cast<size_t>(side) * CONV_K * E;
        const float* dr = dyn + static_cast<size_t>(t) * CPROJ + static_cast<size_t>(side) * CONV_K * NGROUPS;
        float acc = 0.0f;
#pragma unroll
        for (int tap = 0; tap < CONV_K; ++tap) {
            const float w = bs[static_cast<size_t>(tap) * E + static_cast<size_t>(c)] + dr[tap * NGROUPS + g];
            const float xv = (loc >= tap) ? hidden[static_cast<size_t>(t - tap) * E + static_cast<size_t>(c)] : 0.0f;
            const float term = w * xv;
            acc = (tap == 0) ? term : (acc + term);
        }
        out[idx] = add ? (out[idx] + acc) : acc;
    }
};

// Batched [conv(side 1) + residual] + RMSNorm across multiple slots (0-ULP bit-identical to ConvResNormK).
// When compact_out != 0, anchor rows (row_mask[t] < 0) skip norm write and mask rows pack contiguously into out.
struct ConvResNormBatchK {
    static constexpr int WG = 256;
    static constexpr int NPER = E / WG;
    const float* ao;
    const float* dyn;
    const float* base;
    float* x;
    const float* nw;
    float* out;
    const int32_t* row_local;
    const int32_t* row_mask;
    int compact_out;
    int do_conv;
    float eps;
    float post_scale;
    sycl::local_accessor<float, 1> ssum;
    QDF2_KERNEL_PROPS
    void operator()(sycl::nd_item<1> it) const {
        const int t = static_cast<int>(it.get_group(0));
        const int tid = static_cast<int>(it.get_local_id(0));
        const int loc = do_conv ? row_local[t] : 0;
        const float* bs = do_conv ? (base + static_cast<size_t>(1) * CONV_K * E) : nullptr;
        const float* dr = do_conv ? (dyn + static_cast<size_t>(t) * CPROJ + static_cast<size_t>(1) * CONV_K * NGROUPS) : nullptr;
        float* xr = x + static_cast<size_t>(t) * E;
        float xv[NPER];
        float s = 0.0f;
#pragma unroll
        for (int k = 0; k < NPER; ++k) {
            const int c = tid + k * WG;
            float v = xr[c];
            if (do_conv) {
                const int g = c / CONV_G;
                float acc = 0.0f;
#pragma unroll
                for (int tap = 0; tap < CONV_K; ++tap) {
                    const float w = bs[static_cast<size_t>(tap) * E + static_cast<size_t>(c)] + dr[tap * NGROUPS + g];
                    const float hv = (loc >= tap) ? ao[static_cast<size_t>(t - tap) * E + static_cast<size_t>(c)] : 0.0f;
                    const float term = w * hv;
                    acc = (tap == 0) ? term : (acc + term);
                }
                v = v + acc;
                xr[c] = v;
            }
            xv[k] = v;
            s += v * v;
        }
        float wv[NPER];
#pragma unroll
        for (int k = 0; k < NPER; ++k) wv[k] = nw[tid + k * WG];
        const float tot = rms_tree256(it, s, &ssum[0]);
        const int out_row = compact_out ? row_mask[t] : t;
        if (out_row < 0) return;
        const float inv = sycl::rsqrt(tot / static_cast<float>(E) + eps) * post_scale;
        float* om = out + static_cast<size_t>(out_row) * E;
#pragma unroll
        for (int k = 0; k < NPER; ++k) om[tid + k * WG] = xv[k] * inv * wv[k];
    }
};

// Batched selector score across all n_tot mask rows of multiple active slots (0-ULP bit-identical to SelectorScoreK).
struct SelectorScoreBatchK {
    static constexpr int WG = TOPK * QSG;
    const float* gate;
    const Cand* cands;
    const uint8_t* prev_cb;
    const uint8_t* next_cb;
    float* scores;
    const int32_t* mask_local;
    const int32_t* mask_anchor;
    sycl::local_accessor<float, 1> pred_s;
    sycl::local_accessor<float, 1> succ_s;
    QDF2_KERNEL_PROPS
    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int s = static_cast<int>(it.get_group(0));
        const int li = static_cast<int>(it.get_local_id(0));
        const int p = static_cast<int>(sg.get_group_linear_id());
        const int ln = static_cast<int>(sg.get_local_linear_id());
        const int loc = mask_local[s];
        const int32_t anchor_id = mask_anchor[s];
        const float* gs = gate + static_cast<size_t>(s) * R;
        float acc = 0.0f;
        for (int r0 = 0; r0 < R; r0 += SCORE_R_TILE) {
            for (int idx = li; idx < TOPK * SCORE_R_TILE; idx += WG) {
                const int pp = idx / SCORE_R_TILE;
                const int rr = idx % SCORE_R_TILE;
                const int32_t pid = (loc == 0) ? anchor_id : cands[static_cast<size_t>(s - 1) * TOPK + static_cast<size_t>(pp)].id;
                const float pr = (pid >= 0 && pid < VOCAB) ? read_q8_0_dev(prev_cb, pid, r0 + rr) : 0.0f;
                pred_s[pp * SCORE_R_TILE + rr] = pr * gs[r0 + rr];
            }
            for (int idx = li; idx < TOPK * SCORE_R_TILE; idx += WG) {
                const int kk = idx / SCORE_R_TILE;
                const int rr = idx % SCORE_R_TILE;
                const int32_t sid = cands[static_cast<size_t>(s) * TOPK + static_cast<size_t>(kk)].id;
                succ_s[rr * TOPK + kk] = (sid >= 0 && sid < VOCAB) ? read_q8_0_dev(next_cb, sid, r0 + rr) : 0.0f;
            }
            sycl::group_barrier(it.get_group());
            for (int rr = 0; rr < SCORE_R_TILE; ++rr) acc = acc + pred_s[p * SCORE_R_TILE + rr] * succ_s[rr * TOPK + ln];
            sycl::group_barrier(it.get_group());
        }
        const int32_t pred_id = (loc == 0) ? anchor_id : cands[static_cast<size_t>(s - 1) * TOPK + static_cast<size_t>(p)].id;
        const Cand succ = cands[static_cast<size_t>(s) * TOPK + static_cast<size_t>(ln)];
        const bool ids_ok = (pred_id >= 0 && pred_id < VOCAB && succ.id >= 0 && succ.id < VOCAB);
        const float u = succ.val;
        float out_val = -INFINITY;
        if (ids_ok && is_finite_f32(u) && is_finite_f32(acc)) {
            const float sum = u + acc;
            out_val = is_finite_f32(sum) ? sum : -INFINITY;
        }
        scores[(static_cast<size_t>(s) * TOPK + static_cast<size_t>(p)) * TOPK + static_cast<size_t>(ln)] = out_val;
    }
};

#undef QDF2_KERNEL_PROPS

// 128-GRF 8-row planar Q8_0_P ESIMD GEMV tile (same per-row arithmetic as GemvQ8PEsimdKernel<1..4>).
template <int MC>
struct Q8PBatchEsimdKernel {
    static_assert(MC == 8, "Q8PBatchEsimdKernel: fixed 8-row 128-GRF tile");
    const uint8_t* W;
    const float* X;
    float* Y;
    int N_stride;
    int cnt;
    int K;
    int n_blocks;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>
        };
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        namespace es = sycl::ext::intel::esimd;
        constexpr auto al = es::properties{es::alignment<16>};
        const int row = static_cast<int>(it.get_global_id(0));
        if (row >= cnt) return;

        const uint8_t* qr = W + static_cast<size_t>(row) * static_cast<size_t>(K);
        const uint16_t* dr = reinterpret_cast<const uint16_t*>(W + static_cast<size_t>(N_stride) * static_cast<size_t>(K))
                           + static_cast<size_t>(row) * static_cast<size_t>(n_blocks);

        es::simd<float, 32> acc[MC];
#pragma unroll
        for (int m = 0; m < MC; ++m) acc[m] = 0.0f;

        for (int b0 = 0; b0 < n_blocks; b0 += 8) {
            es::simd<uint16_t, 8> d_u16 = es::block_load<uint16_t, 8>(dr + b0, al);
            const es::simd<float, 8> df = es::simd<sycl::half, 8>(d_u16.bit_cast_view<sycl::half>());
#pragma unroll
            for (int s4 = 0; s4 < 2; ++s4) {
                const int b_base = b0 + s4 * 4;
                es::simd<uint32_t, 32> qw = es::block_load<uint32_t, 32>(
                    reinterpret_cast<const uint32_t*>(qr + static_cast<size_t>(b_base) * 32u), al);
                auto cb = qw.bit_cast_view<int8_t>();
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float dj = df[s4 * 4 + j];
                    const es::simd<float, 32> wfd = es::simd<float, 32>(cb.template select<32, 1>(j * 32)) * dj;
                    const int k_off = (b_base + j) * 32;
#pragma unroll
                    for (int m = 0; m < MC; ++m) {
                        const es::simd<float, 32> xf = es::block_load<float, 32>(X + static_cast<size_t>(m) * K + k_off, al);
                        acc[m] += wfd * xf;
                    }
                }
            }
        }

#pragma unroll
        for (int m = 0; m < MC; ++m) {
            const float tot = es::reduce<float>(acc[m], std::plus<>{}) + 0.0f;
            Y[static_cast<size_t>(m) * static_cast<size_t>(N_stride) + static_cast<size_t>(row)] = tot;
        }
    }
};

// ---- Q4_0_P load-time conversion (pageable host staging only) ---------------------------------------------------

inline void quantize_bf16_rows_to_q40p(
    const uint8_t* src_bf16, int n_rows, int K, int N, int dst_row0, uint8_t* dst_qs, uint16_t* dst_sc
) {
    const int nb = K / 32;
    auto worker = [&](int r0, int r1) {
        for (int r = r0; r < r1; ++r) {
            const int gr = dst_row0 + r;
            const uint8_t* row_p = src_bf16 + static_cast<size_t>(r) * static_cast<size_t>(K) * 2u;
            for (int b = 0; b < nb; ++b) {
                float vals[32];
                float amax = 0.0f;
                const uint8_t* bp = row_p + static_cast<size_t>(b) * 64u;
                for (int i = 0; i < 32; ++i) {
                    const float v = ::b70::bf16_bits_to_f32(::b70::rd_u16(bp + 2 * i));
                    vals[i] = v;
                    amax = std::max(amax, std::fabs(v));
                }
                const float d = amax / 7.0f;
                const float id = d > 0.0f ? 1.0f / d : 0.0f;
                dst_sc[static_cast<size_t>(b) * N + gr] = ::b70::DeviceContext::f32_to_f16_bits_host(d);
                int qv[32];
                for (int i = 0; i < 32; ++i)
                    qv[i] = std::clamp(static_cast<int>(std::lround(vals[i] * id)), -8, 7) + 8;
                for (int h = 0; h < 2; ++h) {
                    for (int sub = 0; sub < 2; ++sub) {
                        for (int j = 0; j < 4; ++j) {
                            const int base = h * 16 + sub * 8 + j;
                            const size_t qi = (static_cast<size_t>((b * 2 + h) * 2 + sub) * N + gr) * 4u + static_cast<size_t>(j);
                            dst_qs[qi] = static_cast<uint8_t>(qv[base] | (qv[base + 4] << 4));
                        }
                    }
                }
            }
        }
    };
    const int n_thr = n_rows >= 512
        ? std::max(1, std::min(8, static_cast<int>(std::thread::hardware_concurrency()))) : 1;
    if (n_thr <= 1) {
        worker(0, n_rows);
        return;
    }
    std::vector<std::thread> ths;
    ths.reserve(static_cast<size_t>(n_thr - 1));
    struct JoinGuard {
        std::vector<std::thread>& v;
        ~JoinGuard() noexcept {
            for (auto& th : v) if (th.joinable()) th.join();
        }
    } join_guard{ths};
    const int chunk = (n_rows + n_thr - 1) / n_thr;
    for (int t = 1; t < n_thr; ++t) {
        const int r0 = t * chunk;
        const int r1 = std::min(n_rows, r0 + chunk);
        if (r0 < r1) ths.emplace_back(worker, r0, r1);
    }
    worker(0, std::min(n_rows, chunk));
}

inline ::b70::DevWeight alloc_q40p_weight(::b70::DeviceContext& d, int N, int K) {
    if (N < 32 || (N % 32) != 0 || K < 256 || (K % 256) != 0)
        throw std::runtime_error("qdf2: Q4_0_P requires N%32=0 and K%256=0");
    ::b70::DevWeight w;
    w.type = ::b70::GGML_Q4_0_P;
    w.N = N;
    w.K = K;
    w.n_experts = 1;
    w.row_bytes = ::b70::ggml_row_bytes(w.type, static_cast<uint64_t>(K));
    w.expert_bytes = w.row_bytes * static_cast<size_t>(N);
    w.nbytes = w.expert_bytes;
    w.ptr = d.alloc_dev<uint8_t>(w.nbytes);
    return w;
}

inline void upload_q40p_part(
    const ::b70::DevWeight& w, const ::b70::SFTensorInfo& ti,
    int src_row0, int dst_row0, int n_rows, std::vector<uint8_t>& stage, const ::b70::MappedFile* mf
) {
    if (ti.shape.size() != 2 || ti.ggml_type != ::b70::GGML_BF16 || ti.shape[1] != w.K ||
        src_row0 < 0 || n_rows <= 0 || src_row0 + n_rows > ti.shape[0] ||
        dst_row0 < 0 || dst_row0 + n_rows > w.N) {
        throw std::runtime_error("qdf2: invalid BF16 Q4_0_P upload extent for " + ti.name);
    }
    if (stage.size() < w.nbytes) stage.resize(w.nbytes);
    const int K = w.K;
    const size_t qplane = static_cast<size_t>(w.N) * static_cast<size_t>(K / 2);
    uint16_t* h_s = reinterpret_cast<uint16_t*>(stage.data() + qplane);
    const uint8_t* src = ti.host_ptr + static_cast<size_t>(src_row0) * static_cast<size_t>(K) * 2u;
    quantize_bf16_rows_to_q40p(src, n_rows, K, w.N, dst_row0, stage.data(), h_s);
    if (mf) mf->release_pages(src, static_cast<size_t>(n_rows) * static_cast<size_t>(K) * 2u);
}

inline ::b70::DevWeight upload_sf_2d_q40p(
    ::b70::DeviceContext& d, const ::b70::SFTensorInfo& ti,
    std::vector<uint8_t>& stage, const ::b70::MappedFile* mf
) {
    if (ti.shape.size() != 2 || ti.ggml_type != ::b70::GGML_BF16)
        throw std::runtime_error("qdf2: expected 2D BF16 tensor for Q4_0_P: " + ti.name);
    auto w = alloc_q40p_weight(d, static_cast<int>(ti.shape[0]), static_cast<int>(ti.shape[1]));
    upload_q40p_part(w, ti, 0, 0, w.N, stage, mf);
    d.q.memcpy(w.ptr, stage.data(), w.nbytes).wait();
    return w;
}

inline ::b70::DevWeight upload_sf_2d_concat_q40p(
    ::b70::DeviceContext& d, const ::b70::SFTensorInfo& ta, const ::b70::SFTensorInfo& tb,
    std::vector<uint8_t>& stage, const ::b70::MappedFile* mfa, const ::b70::MappedFile* mfb
) {
    if (ta.shape.size() != 2 || tb.shape.size() != 2 || ta.ggml_type != ::b70::GGML_BF16 ||
        tb.ggml_type != ::b70::GGML_BF16 || ta.shape[1] != tb.shape[1])
        throw std::runtime_error("qdf2: invalid BF16 Q4_0_P concatenation");
    const int na = static_cast<int>(ta.shape[0]);
    const int nb = static_cast<int>(tb.shape[0]);
    auto w = alloc_q40p_weight(d, na + nb, static_cast<int>(ta.shape[1]));
    upload_q40p_part(w, ta, 0, 0, na, stage, mfa);
    upload_q40p_part(w, tb, 0, na, nb, stage, mfb);
    d.q.memcpy(w.ptr, stage.data(), w.nbytes).wait();
    return w;
}

// ---- drafter ---------------------------------------------------------------------------------------------------

class Qwen4DFlash2 {
public:
    // Target LM-head slice owned by the graph (vocab-sharded per rank; id_map = shortlist local -> global id).
    // Wave-8H: prefix_n > 0 -> score only rows [0, prefix_n) U [tail_start, tail_start + tail_n) of this full head
    // (in place, zero extra VRAM; the graph sets it only after shortlist_supported() accepted the head).
    struct LmSlice {
        const ::b70::DevWeight* w = nullptr;
        int v_cnt = 0;
        int v_off = 0;
        const int32_t* id_map = nullptr;
        int prefix_n = 0;
        int tail_start = 0;
        int tail_n = 0;
        bool dense_dpas_repacked = false;
    };

    struct LayerW {
        float* attn_norm = nullptr;
        float* mlp_norm = nullptr;
        float* q_norm = nullptr;
        float* k_norm = nullptr;
        float* attn_base = nullptr;          // [2][CONV_K][E]
        float* mlp_base = nullptr;
        ::b70::DevWeight attn_cproj;         // [CPROJ][E]
        ::b70::DevWeight mlp_cproj;
        ::b70::DevWeight wq;                 // [QD][E]
        ::b70::DevWeight wkv;                // [KVS][E] (k rows, then v rows)
        ::b70::DevWeight wo;                 // [E][QD]
        ::b70::DevWeight wgu;                // [GU][E] (gate rows, then up rows)
        ::b70::DevWeight wdown;              // [E][F]
        sycl::half* ring_k = nullptr;        // [num_slots][RING][KVD]
        sycl::half* ring_v = nullptr;
    };

    struct RankBufs {
        std::array<LayerW, NL> L{};
        int proposal_slot = -1;              // top-k and selector scratch belong to the most recent forward
        int gate_n = 0;                      // rank 0: >0 when b.gate was precomputed for gate_n rows in forward_topk_rank
        ::b70::DevWeight fc;                 // [E][FCAT]
        float* hidden_norm = nullptr;
        float* final_norm = nullptr;
        float* inv_freq = nullptr;           // [HD/2]
        ::b70::DevWeight sel_hidden;         // rank 0: [R][E]
        uint8_t* cb_prev = nullptr;          // rank 0: GGUF Q8_0 [VOCAB][R]
        uint8_t* cb_next = nullptr;
        float* fcat = nullptr;               // [fcat_rows][FCAT]
        float* hfc = nullptr;                // [fcat_rows][E]
        float* kvc = nullptr;                // [fcat_rows][KVS]
        float* x = nullptr;                  // [B][E]
        float* hh = nullptr;
        float* xc = nullptr;
        float* ao = nullptr;
        float* y = nullptr;
        float* dyn = nullptr;                // [B][CPROJ]
        float* qb = nullptr;                 // [B][QD]
        float* kvb = nullptr;                // [B][KVS]
        float* ah = nullptr;                 // [B][QD]
        float* gu = nullptr;                 // [B][GU]
        float* act = nullptr;                // [B][F]
        float* pO = nullptr;
        float* pM = nullptr;
        float* pL = nullptr;
        float* logits = nullptr;             // [MAX_DRAFT][lm_cap] (or capped batched logits when num_slots > 1)
        int lm_cap = 0;
        size_t logits_floats = 0;
        float* tk_sv = nullptr;              // [cand_rows][TOPK_AG][TOPK]
        int32_t* tk_si = nullptr;
        Cand* cands = nullptr;               // [cand_rows][TOPK] packed {val, id} for 1-transfer D2H/H2D
        size_t cands_bytes_stride = 0;       // rank 0: byte offset from cands to gate
        ::b70::PageAlignedBuffer<uint8_t> h_topk_gate_stage_;  // pageable D2H staging owned by this worker
        float* gate = nullptr;               // rank 0: [cand_rows][R]
        float* scores = nullptr;             // rank 0: [cand_rows][TOPK][TOPK]
        int batch_cap = 0;                   // num_slots * B when num_slots > 1, else 0
        int32_t* batch_toks = nullptr;       // [batch_cap]
        int32_t* batch_row_local = nullptr;  // [batch_cap]
        int32_t* batch_row_p0 = nullptr;     // [batch_cap]
        int32_t* batch_row_mask = nullptr;   // [batch_cap]
        int32_t* batch_mask_local = nullptr; // [num_slots * MAX_DRAFT]
        int32_t* batch_mask_anchor = nullptr;// [num_slots * MAX_DRAFT]
        int32_t* inj_src = nullptr;          // [batch_cap]
        int32_t* inj_slot = nullptr;         // [batch_cap]
        int32_t* inj_pos = nullptr;          // [batch_cap]
    };

    enum class WeightMode { Q4, Q8, BF16 };
    DFlash2Config cfg;
    std::string dir;
    WeightMode weight_mode = WeightMode::Q4;
    int fcat_rows = 0;
    const int num_slots;
    // Wave-8M: fused trunk (ConvResNormK, CprojConvK, AttnFusedK). Bit-identical to the unfused chain;
    // B70_DF2_FUSED=0 restores the 17-launch-per-layer path for A/B parity checks. B70_DF2_ATTN_RH (8 | 16): query
    // rows per fused attention work-group (bits do not depend on it).
    bool fused = ::b70::env_flag("B70_DF2_FUSED", true);
    // Host selector score (B70_DF2_FAST_SELECT=1 default). Rank 0 reads its hoisted gate with
    // the top-16 copy it already waits for, then scores the merged lattice on the host with SelectorScoreK's exact
    // FP32 operation order (no H2D of the merged top-16, no score launch, no score D2H / second wait). Needs a
    // pageable host mirror of both Q8_0 codebooks (2 x 67.5 MB). =0 restores the device score path for A/B.
    bool fast_select_ = false;
    bool df2_fast_ = ::b70::qdf2_fast::enabled();   // Wave-25Z fused launches (B70_QWEN4_DF2_FAST=0 = old dispatch)
    int attn_rh_ = (::b70::env_int("B70_DF2_ATTN_RH", 8) == 16) ? 16 : 8;   // fused-path query rows per attention group
    // Wave-8N: shared fast DFlash-2 attention (shared/xe2_df2_attn.hpp: Q in registers, no Q / running-state SLM,
    // vector K loads, one softmax sub-group per row) on the fused path. B70_DF2_ATTN_FAST:
    //   1 (default) CH = 128 with AttnFusedK's spans: bit-identical to AttnFusedK (0 ULP), 1.7-2.3x per layer.
    //   2           dimension-split CH = 32 (nk <= 128) / 64: 2.1-3.3x per layer, ~1e-6 relative on the attention
    //               output (drafter only: moves acceptance, never the emitted tokens).
    //   0           Wave-8M AttnFusedK<B70_DF2_ATTN_RH> for A/B.
    // Sweeps (mode 2, or mode 1 made inexact): B70_DF2_ATTN_CH (32 | 64 | 128), B70_DF2_ATTN_NCH (span cap 1 .. 32),
    // B70_DF2_ATTN_SPAN (keys per span).
    int attn_fast_ = std::clamp(::b70::env_int("B70_DF2_ATTN_FAST", 1), 0, 2);
    int attn_ch_ = ::b70::env_int("B70_DF2_ATTN_CH", 0);
    int attn_nch_cap_ = std::clamp(::b70::env_int("B70_DF2_ATTN_NCH", ATTN_NCH), 1, ATTN_FAST_NCH);
    int attn_span_ = std::max(0, ::b70::env_int("B70_DF2_ATTN_SPAN", 0));
    std::vector<RankBufs> rb;
    size_t vram_bytes = 0;

    // Loads, validates (fail-closed) and uploads the drafter. Trunk weights are replicated on every rank; codebooks and
    // the selector projection live on rank 0 only. lm_rows[r] = the rank's target LM-head slice width.
    Qwen4DFlash2(const std::string& model_dir, std::vector<::b70::DeviceContext>& devs, int max_fcat_rows,
                 const std::vector<int>& lm_rows, int target_vocab, int target_embd, int num_slots = 1)
        : dir(model_dir), fcat_rows(max_fcat_rows), num_slots(num_slots), devs_(devs) {
        if (num_slots < 1 || num_slots > 8) throw std::invalid_argument("qdf2: num_slots must be 1..8");
        if (devs.empty() || lm_rows.size() != devs.size())
            throw std::invalid_argument("qdf2: device / LM-slice count mismatch");
        for (const auto& d : devs)
            if (!d.q.is_in_order()) throw std::invalid_argument("qdf2: an in-order queue is required on each rank");
        if (max_fcat_rows < B) throw std::invalid_argument("qdf2: tap buffer must hold at least one verify block");
        if (target_embd != E) throw std::runtime_error("qdf2: target hidden size " + std::to_string(target_embd) + " != 2048");
        if (target_vocab <= MASK_ID || target_vocab > VOCAB)
            throw std::runtime_error("qdf2: target vocab " + std::to_string(target_vocab) + " out of supported range (" +
                                     std::to_string(MASK_ID + 1) + ".." + std::to_string(VOCAB) + ")");
        if (!::b70::is_dflash2_dir(model_dir))
            throw std::runtime_error("qdf2: not a DFlash-2 drafter directory (architectures != DFlash2DraftModel): " + model_dir);

        const char* wt = std::getenv("B70_DF2_WEIGHTS");
        if (!wt || !*wt) wt = std::getenv("B70_DF2_WTYPE");  // legacy q8/bf16 control
        const std::string wts = (wt && *wt) ? std::string(wt) : std::string("q4");
        if (wts == "q4" || wts == "Q4") weight_mode = WeightMode::Q4;
        else if (wts == "q8" || wts == "Q8" || wts == "q8_0") weight_mode = WeightMode::Q8;
        else if (wts == "bf16" || wts == "BF16") weight_mode = WeightMode::BF16;
        else throw std::runtime_error("qdf2: B70_DF2_WEIGHTS must be q4, q8 or bf16 (got '" + wts + "')");

        ::b70::SafetensorsSet st(model_dir, ::b70::RawTensorsOnly{});
        cfg = ::b70::validate_dflash2_set(st);

        std::array<float, HD / 2> inv{};
        for (int j = 0; j < HD / 2; ++j) {
            inv[static_cast<size_t>(j)] = static_cast<float>(1.0 / std::pow(cfg.rope_theta, (2.0 * j) / static_cast<double>(HD)));
        }

        const int tp = static_cast<int>(devs.size());
        const int act_rows = (num_slots > 1) ? (num_slots * B) : B;
        const int cand_rows = (num_slots > 1) ? (num_slots * MAX_DRAFT) : MAX_DRAFT;
        h_ids_.assign(static_cast<size_t>(cand_rows) * TOPK, 0);
        h_cands_.assign(static_cast<size_t>(cand_rows) * TOPK, Cand{});
        h_scores_.assign(static_cast<size_t>(cand_rows) * TOPK * TOPK, 0.0f);
        rb.resize(static_cast<size_t>(tp));
        std::vector<uint8_t> stage;
        for (int r = 0; r < tp; ++r) {
            auto& d = devs[static_cast<size_t>(r)];
            auto& b = rb[static_cast<size_t>(r)];
            const size_t vram0 = d.total_vram_bytes;
            const bool release = (r == tp - 1);   // keep page cache warm until the last replica is uploaded
            auto mf = [&](const ::b70::SFTensorInfo& ti) -> const ::b70::MappedFile* { return release ? ti.file_ptr : nullptr; };
            auto up2d = [&](const std::string& name) {
                const auto& ti = st.require(name);
                return d.upload_sf_2d_bf16_or_q8p(ti, weight_mode != WeightMode::BF16, 0, 0, stage, mf(ti));
            };
            auto up2d_big = [&](const std::string& name) {
                const auto& ti = st.require(name);
                if (weight_mode == WeightMode::Q4) return upload_sf_2d_q40p(d, ti, stage, mf(ti));
                return d.upload_sf_2d_bf16_or_q8p(ti, weight_mode == WeightMode::Q8, 0, 0, stage, mf(ti));
            };
            auto up2cat = [&](const std::string& a, const std::string& bname) {
                const auto& ta = st.require(a);
                const auto& tb = st.require(bname);
                return d.upload_sf_2d_concat_bf16_or_q8p(ta, 0, static_cast<int>(ta.shape[0]), tb, 0, static_cast<int>(tb.shape[0]),
                                                         weight_mode != WeightMode::BF16, stage, mf(ta), mf(tb));
            };
            auto up2cat_big = [&](const std::string& a, const std::string& bname) {
                const auto& ta = st.require(a);
                const auto& tb = st.require(bname);
                if (weight_mode == WeightMode::Q4) return upload_sf_2d_concat_q40p(d, ta, tb, stage, mf(ta), mf(tb));
                return d.upload_sf_2d_concat_bf16_or_q8p(ta, 0, static_cast<int>(ta.shape[0]), tb, 0, static_cast<int>(tb.shape[0]),
                                                         weight_mode == WeightMode::Q8, stage, mf(ta), mf(tb));
            };
            auto upf = [&](const std::string& name) { return d.upload_sf_f32(st.require(name)); };

            b.fc = up2d("fc.weight");
            b.hidden_norm = upf("hidden_norm.weight");
            b.final_norm = upf("norm.weight");
            for (int l = 0; l < NL; ++l) {
                const std::string p = "layers." + std::to_string(l) + ".";
                auto& L = b.L[static_cast<size_t>(l)];
                L.attn_norm = upf(p + "input_layernorm.weight");
                L.mlp_norm = upf(p + "post_attention_layernorm.weight");
                L.q_norm = upf(p + "self_attn.q_norm.weight");
                L.k_norm = upf(p + "self_attn.k_norm.weight");
                L.attn_base = upf(p + "attention_conv.base_kernel");
                L.mlp_base = upf(p + "mlp_conv.base_kernel");
                L.attn_cproj = up2d(p + "attention_conv.kernel_projection.weight");
                L.mlp_cproj = up2d(p + "mlp_conv.kernel_projection.weight");
                L.wq = up2d_big(p + "self_attn.q_proj.weight");
                L.wkv = up2cat(p + "self_attn.k_proj.weight", p + "self_attn.v_proj.weight");
                L.wo = up2d_big(p + "self_attn.o_proj.weight");
                L.wgu = up2cat_big(p + "mlp.gate_proj.weight", p + "mlp.up_proj.weight");
                L.wdown = up2d_big(p + "mlp.down_proj.weight");
                const size_t ring_elems = static_cast<size_t>(num_slots) * SLOT_RING_ELEMS;
                L.ring_k = d.alloc_dev<sycl::half>(ring_elems);
                L.ring_v = d.alloc_dev<sycl::half>(ring_elems);
                d.q.memset(L.ring_k, 0, sizeof(sycl::half) * ring_elems);
                d.q.memset(L.ring_v, 0, sizeof(sycl::half) * ring_elems);
            }
            b.inv_freq = d.alloc_dev<float>(HD / 2);
            d.q.memcpy(b.inv_freq, inv.data(), sizeof(float) * inv.size());

            auto zalloc = [&](size_t n) {
                float* p = d.alloc_dev<float>(n);
                d.q.memset(p, 0, n * sizeof(float));
                return p;
            };
            b.fcat = zalloc(static_cast<size_t>(fcat_rows) * FCAT);
            b.hfc = zalloc(static_cast<size_t>(fcat_rows) * E);
            b.kvc = zalloc(static_cast<size_t>(fcat_rows) * KVS);
            b.x = zalloc(static_cast<size_t>(act_rows) * E);
            b.hh = zalloc(static_cast<size_t>(act_rows) * E);
            b.xc = zalloc(static_cast<size_t>(act_rows) * E);
            b.ao = zalloc(static_cast<size_t>(act_rows) * E);
            b.y = zalloc(static_cast<size_t>(act_rows) * E);
            b.dyn = zalloc(static_cast<size_t>(act_rows) * CPROJ);
            b.qb = zalloc(static_cast<size_t>(act_rows) * QD);
            b.kvb = zalloc(static_cast<size_t>(act_rows) * KVS);
            b.ah = zalloc(static_cast<size_t>(act_rows) * QD);
            b.gu = zalloc(static_cast<size_t>(act_rows) * GU);
            b.act = zalloc(static_cast<size_t>(act_rows) * F);
            b.pO = zalloc(static_cast<size_t>(HKV) * ATTN_NR * ATTN_FAST_NCH * HD);   // legacy kernels use stride ATTN_NCH
            b.pM = zalloc(static_cast<size_t>(HKV) * ATTN_NR * ATTN_FAST_NCH);
            b.pL = zalloc(static_cast<size_t>(HKV) * ATTN_NR * ATTN_FAST_NCH);
            b.lm_cap = std::max(1, lm_rows[static_cast<size_t>(r)]);
            constexpr size_t kMaxBatchedLogitsBytes = 32ull * 1024 * 1024;
            const size_t min_logits = static_cast<size_t>(MAX_DRAFT) * static_cast<size_t>(b.lm_cap);
            if (num_slots > 1) {
                const size_t per_row_cap = static_cast<size_t>(b.lm_cap) + ((tp == 1 && b.lm_cap == VOCAB) ? 16384u : 0u);
                const size_t want_logits = static_cast<size_t>(cand_rows) * per_row_cap;
                const size_t cap_logits = kMaxBatchedLogitsBytes / sizeof(float);
                b.logits_floats = std::max(min_logits, std::min(want_logits, cap_logits));
            } else {
                b.logits_floats = min_logits;
            }
            b.logits = zalloc(b.logits_floats);
            b.tk_sv = zalloc(static_cast<size_t>(cand_rows) * TOPK_AG * TOPK);
            b.tk_si = d.alloc_dev<int32_t>(static_cast<size_t>(cand_rows) * TOPK_AG * TOPK);
            static_assert(std::is_trivially_copyable_v<Cand> && sizeof(Cand) == sizeof(float) + sizeof(int32_t),
                          "qdf2::Cand must be a packed 8-byte struct");
            const size_t cand_count = static_cast<size_t>(cand_rows) * TOPK;
            if (r == 0) {
                constexpr size_t alignment = 64;
                b.cands_bytes_stride = (cand_count * sizeof(Cand) + alignment - 1) & ~(alignment - 1);
                const size_t bytes = b.cands_bytes_stride + static_cast<size_t>(cand_rows) * R * sizeof(float);
                // DeviceContext owns the raw allocation. Both views stay within it.
                auto* raw = d.alloc_dev<uint8_t>(bytes + alignment - 1);
                auto* base = raw + ((-reinterpret_cast<uintptr_t>(raw)) & (alignment - 1));
                b.cands = reinterpret_cast<Cand*>(base);
                b.gate = reinterpret_cast<float*>(base + b.cands_bytes_stride);
                d.q.memset(base, 0, bytes);
            } else {
                b.cands = d.alloc_dev<Cand>(cand_count);
                d.q.memset(b.cands, 0, cand_count * sizeof(Cand));
            }
            if (num_slots > 1) {
                b.batch_cap = act_rows;
                b.batch_toks = d.alloc_dev<int32_t>(static_cast<size_t>(act_rows));
                b.batch_row_local = d.alloc_dev<int32_t>(static_cast<size_t>(act_rows));
                b.batch_row_p0 = d.alloc_dev<int32_t>(static_cast<size_t>(act_rows));
                b.batch_row_mask = d.alloc_dev<int32_t>(static_cast<size_t>(act_rows));
                b.batch_mask_local = d.alloc_dev<int32_t>(static_cast<size_t>(cand_rows));
                b.batch_mask_anchor = d.alloc_dev<int32_t>(static_cast<size_t>(cand_rows));
                b.inj_src = d.alloc_dev<int32_t>(static_cast<size_t>(act_rows));
                b.inj_slot = d.alloc_dev<int32_t>(static_cast<size_t>(act_rows));
                b.inj_pos = d.alloc_dev<int32_t>(static_cast<size_t>(act_rows));
            }
            if (r == 0) {
                b.sel_hidden = up2d("candidate_selector.hidden_projection.weight");
                fast_select_ = ::b70::env_flag("B70_DF2_FAST_SELECT", true);
                b.cb_prev = upload_codebook_q8(d, st.require("candidate_selector.predecessor_codebook"),
                                               fast_select_ ? &h_cb_prev_ : nullptr);
                b.cb_next = upload_codebook_q8(d, st.require("candidate_selector.successor_codebook"),
                                               fast_select_ ? &h_cb_next_ : nullptr);
                if (fast_select_) {
                    h_gate_.resize(static_cast<size_t>(cand_rows) * R);
                }
                b.scores = zalloc(static_cast<size_t>(cand_rows) * TOPK * TOPK);
            }
            b.h_topk_gate_stage_.resize(r == 0 && fast_select_ && fused_d2h_
                ? b.cands_bytes_stride + MAX_DRAFT * R * sizeof(float)
                : MAX_DRAFT * TOPK * sizeof(Cand));
            constexpr int warm_rows = 64;
            if (fcat_rows >= warm_rows) {
                inject_rows_rank(r, d.q, 0, 0, warm_rows, nullptr, 0);
                // The in-order queue restores every written byte before initialization returns.
                d.q.memset(b.hfc, 0, warm_rows * E * sizeof(float));
                d.q.memset(b.kvc, 0, warm_rows * KVS * sizeof(float));
                for (const auto& layer : b.L) {
                    d.q.memset(layer.ring_k, 0, warm_rows * KVD * sizeof(sycl::half));
                    d.q.memset(layer.ring_v, 0, warm_rows * KVD * sizeof(sycl::half));
                }
            }
            d.q.wait_and_throw();
            vram_bytes += d.total_vram_bytes - vram0;
        }
        std::vector<uint8_t>().swap(stage);
        std::fprintf(stderr,
                     "[b70_engine] DFlash-2 drafter %s: %zu tensors, %llu params, weights=%s, codebooks=q8_0 (rank 0), "
                     "taps=[%d,%d,%d,%d,%d]+1, tap rows=%d, VRAM=%.2f GiB over %d rank(s)\n",
                     model_dir.c_str(), cfg.n_tensors, static_cast<unsigned long long>(cfg.n_params),
                     weight_mode == WeightMode::Q4 ? "q4_0_p" : (weight_mode == WeightMode::Q8 ? "q8_0_p" : "bf16"),
                     cfg.target_layer_ids[0], cfg.target_layer_ids[1], cfg.target_layer_ids[2],
                     cfg.target_layer_ids[3], cfg.target_layer_ids[4], fcat_rows,
                     static_cast<double>(vram_bytes) / (1024.0 * 1024.0 * 1024.0), tp);
    }

    Qwen4DFlash2(const Qwen4DFlash2&) = delete;
    Qwen4DFlash2& operator=(const Qwen4DFlash2&) = delete;

    void reset_slot(int slot = 0) {
        clear_rings(ring_offset(slot), SLOT_RING_ELEMS, slot);
    }

    void reset() {
        clear_rings(0, static_cast<size_t>(num_slots) * SLOT_RING_ELEMS, -1);
    }

    // Tap slot j (0..4) when trunk layer l reads the hidden state that layer target_layer_ids[j] produced; else -1.
    int tap_for_layer(int l) const noexcept {
        for (int j = 0; j < NTAP; ++j)
            if (cfg.target_layer_ids[static_cast<size_t>(j)] + 1 == l) return j;
        return -1;
    }

    int max_tap_layer() const noexcept { return cfg.target_layer_ids.back() + 1; }

    // Copy the trunk's [M][E] hidden rows (rk.d_cur after the attention hc-mix of layer target+1) into tap slot j.
    void capture_rank(int r, sycl::queue& q, const float* d_cur, int M, int j) {
        if (M <= 0 || M > fcat_rows || j < 0 || j >= NTAP) throw std::out_of_range("qdf2: invalid tap capture");
        auto& b = rb[static_cast<size_t>(r)];
        const size_t total = static_cast<size_t>(M) * E;
        const size_t nwg = (total + TapCopyK::WG - 1) / TapCopyK::WG;
        ::b70::prof_emit(q.parallel_for(sycl::nd_range<1>(nwg * TapCopyK::WG, TapCopyK::WG), TapCopyK{d_cur, b.fcat, M, j}));
    }

    // Context injection for tap rows [row0, row0 + n) at positions pos0 .. pos0 + n - 1:
    // h = RMSNorm(W_fc f; hidden_norm), then per layer k/v = W_kv h, k_norm + RoPE, FP16 ring store.
    // pr (B70_PROF=1, rank 0 only): every launch lands in the "df2_inject" bucket; nullptr = no profiling.
    void inject_rows_rank(int r, sycl::queue& q, int pos0, int row0, int n, ::b70::ProfAccum* pr = nullptr,
                          int slot = 0) {
        const size_t off = ring_offset(slot);
        if (n <= 0) return;
        if (pos0 < 0 || row0 < 0 || row0 + n > fcat_rows) throw std::out_of_range("qdf2: invalid inject range");
        ::b70::ScopedProfSink prof_sink(pr, "df2_inject");
        auto& b = rb[static_cast<size_t>(r)];
        const int c0 = (n > RING) ? (n - RING) : 0;   // only the newest RING positions can still be attended
        const int nc = n - c0;
        const float* f = b.fcat + static_cast<size_t>(row0 + c0) * FCAT;
        if (!try_context_fc(q, b.fc, f, b.hfc, nc)) project_context(q, b.fc, f, b.hfc, nc);
        ::b70::launch_rmsnorm(q, b.hfc, b.hidden_norm, b.hfc, nc, E, cfg.rms_eps);
        if (try_context_kv_fused(q, b, pos0 + c0, nc, off)) return;
        for (int l = 0; l < NL; ++l) {
            auto& L = b.L[static_cast<size_t>(l)];
            project_context(q, L.wkv, b.hfc, b.kvc, nc);
            const float* kvc = b.kvc;
            const float* kn = L.k_norm;
            const float* invf = b.inv_freq;
            sycl::half* rk = L.ring_k + off;
            sycl::half* rv = L.ring_v + off;
            const int p = pos0 + c0;
            const float eps = cfg.rms_eps;
            ::b70::prof_emit(q.submit([&](sycl::handler& h) {
                sycl::local_accessor<float, 1> slm(HD / QSG + HD, h);
                h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(nc) * HKV * HD, HD),
                               CtxKvK{kvc, kn, invf, rk, rv, p, eps, slm});
            }));
        }
    }

    // Batched context injection across multiple active slots (0-ULP bit-identical to per-slot inject_rows_rank).
    void inject_rows_batch_rank(int r, sycl::queue& q, const BatchInjectDesc* items, int n_items, int src_max,
                                ::b70::ProfAccum* pr = nullptr) {
        if (!items || n_items <= 0) return;
        auto& b = rb[static_cast<size_t>(r)];
        if (num_slots == 1 || n_items == 1 || b.batch_cap == 0) {
            for (int j = 0; j < n_items; ++j)
                inject_rows_rank(r, q, items[j].pos0, items[j].row0, items[j].n, pr, items[j].slot);
            return;
        }
        BatchInjectArgs args{};
        std::array<int, MAX_BATCH_SLOTS> ncs{};
        bool contiguous = true;
        int prev_end = -1;
        for (int j = 0; j < n_items; ++j) {
            const auto& it = items[j];
            if (it.n <= 0) continue;
            ring_offset(it.slot);
            if (it.pos0 < 0 || it.row0 < 0 || it.row0 + it.n > fcat_rows)
                throw std::out_of_range("qdf2: invalid batched inject range");
            if (args.n_items >= MAX_BATCH_SLOTS) {
                for (int k = 0; k < n_items; ++k)
                    inject_rows_rank(r, q, items[k].pos0, items[k].row0, items[k].n, pr, items[k].slot);
                return;
            }
            const int c0 = (it.n > RING) ? (it.n - RING) : 0;
            const int nc = it.n - c0;
            const int sr = it.row0 + c0;
            if (args.n_items == 0) contiguous = true;
            else if (sr != prev_end) contiguous = false;
            prev_end = sr + nc;
            const int idx = args.n_items++;
            args.slot[idx] = it.slot;
            args.pos0[idx] = it.pos0 + c0;
            args.row0[idx] = sr;
            args.off[idx] = args.n_inj;
            ncs[idx] = nc;
            args.n_inj += nc;
            args.off[idx + 1] = args.n_inj;
        }
        if (args.n_inj <= 0) return;
        if (args.n_items == 1 || args.n_inj > b.batch_cap || args.n_inj > fcat_rows ||
            (!contiguous && (src_max < 0 || src_max + args.n_inj > fcat_rows))) {
            for (int j = 0; j < n_items; ++j)
                inject_rows_rank(r, q, items[j].pos0, items[j].row0, items[j].n, pr, items[j].slot);
            return;
        }

        ::b70::ScopedProfSink prof_sink(pr, "df2_inject");
        ::b70::prof_emit(q.parallel_for(sycl::nd_range<1>(InitInjectTablesK::WG, InitInjectTablesK::WG),
                                        InitInjectTablesK{args, b.inj_src, b.inj_slot, b.inj_pos}));
        const float* f_in = nullptr;
        if (contiguous) {
            f_in = b.fcat + static_cast<size_t>(args.row0[0]) * FCAT;
        } else {
            const size_t total = static_cast<size_t>(args.n_inj) * FCAT;
            const size_t nwg = (total + FcatCompactK::WG - 1) / FcatCompactK::WG;
            ::b70::prof_emit(q.parallel_for(sycl::nd_range<1>(nwg * FcatCompactK::WG, FcatCompactK::WG),
                                            FcatCompactK{b.fcat, b.inj_src, src_max, args.n_inj}));
            f_in = b.fcat + static_cast<size_t>(src_max) * FCAT;
        }

        project_context_batch(q, b.fc, f_in, b.hfc, ncs.data(), args.n_items);
        ::b70::launch_rmsnorm(q, b.hfc, b.hidden_norm, b.hfc, args.n_inj, E, cfg.rms_eps);
        for (int l = 0; l < NL; ++l) {
            auto& L = b.L[static_cast<size_t>(l)];
            launch_kpar_runs(q, L.wkv, b.hfc, b.kvc, KVS, E, ncs.data(), args.n_items, 7);
            const float* kvc = b.kvc;
            const float* kn = L.k_norm;
            const float* invf = b.inv_freq;
            sycl::half* rk = L.ring_k;
            sycl::half* rv = L.ring_v;
            const int32_t* islot = b.inj_slot;
            const int32_t* ipos = b.inj_pos;
            const float eps = cfg.rms_eps;
            ::b70::prof_emit(q.submit([&](sycl::handler& h) {
                sycl::local_accessor<float, 1> slm(HD / QSG + HD, h);
                h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(args.n_inj) * HKV * HD, HD),
                               CtxKvBatchK{kvc, kn, invf, rk, rv, islot, ipos, SLOT_RING_ELEMS, eps, slm});
            }));
        }
    }

    // Wave-8H: can this rank's full LM head serve the prefix+tail draft shortlist in place (zero extra VRAM)?
    // Row-major GGUF types slice by whole rows through launch_gemm. Planar Q8_0_P (the XeBit4 lane's default head)
    // has no row-major slice, but the stock planar ESIMD GEMV kernels address any 16-row-aligned row range exactly
    // through a row view (q8p_row_view_n), so it is accepted while those kernels serve the drafter
    // (B70_ESIMD_DECODE, B70_DF2_ESIMD_M8). Planar K-quants (*_K_P) and XeBit4 have no exact view: full vocab.
    // why: short reason for the attach line when the answer is no.
    static bool shortlist_supported(const ::b70::DevWeight& w, int v_cnt, const Df2Shortlist& sl, const char** why) {
        const char* dummy = nullptr;
        const char*& reason = why ? *why : dummy;
        reason = nullptr;
        if (!sl.on()) { reason = "off"; return false; }
        if (w.ptr == nullptr || w.K != E || w.N != v_cnt || w.n_experts != 1 || sl.tail_start + sl.tail_n != v_cnt) {
            reason = "head-shape";
            return false;
        }
        bool planar = false;
        switch (w.type) {
            case ::b70::GGML_Q8_0_P:
                planar = true;
                break;
            case ::b70::GGML_Q6_K: case ::b70::GGML_Q8_0: case ::b70::GGML_Q4_K: case ::b70::GGML_Q5_K:
            case ::b70::GGML_Q4_0: case ::b70::GGML_BF16: case ::b70::GGML_F16: case ::b70::GGML_F32:
                break;
            default:
                reason = "head-type";
                return false;
        }
        if (planar) {
            static const bool esimd_on = ::b70::env_flag("B70_ESIMD_DECODE", true) && ::b70::env_flag("B70_DF2_ESIMD_M8", true);
            if (!esimd_on) { reason = "esimd-off"; return false; }
            if ((E % 256) != 0 || (reinterpret_cast<uintptr_t>(w.ptr) & 15u) != 0u) { reason = "q8p-align"; return false; }
        } else if (::b70::ggml_row_bytes(w.type, static_cast<uint64_t>(E)) * static_cast<size_t>(v_cnt) > w.nbytes && w.nbytes > 0) {
            reason = "head-bytes";
            return false;
        }
        Df2ShortlistLayout lay{};
        if (!df2_shortlist_layout(sl, v_cnt, E, planar, MAX_DRAFT, lay)) { reason = "layout"; return false; }
        return true;
    }

    // Enqueue the block forward (rows 0..n: anchor + n mask slots; causal, so rows > n never matter), the target
    // LM head over rows 1..n (full slice, or the Wave-8H prefix+tail shortlist when lm.prefix_n > 0) and this
    // rank's per-row top-16. pr (B70_PROF=1, rank 0 only) splits the GPU work into df2_trunk / df2_lm_head /
    // df2_topk buckets; nullptr = no profiling, no overhead.
    void forward_topk_rank(int r, sycl::queue& q, int P0, int32_t anchor, int n, const ::b70::DevWeight& tok_embd,
                           const LmSlice& lm, ::b70::ProfAccum* pr = nullptr, int slot = 0) {
        const size_t off = ring_offset(slot);
        if (n < 1 || n > MAX_DRAFT) throw std::out_of_range("qdf2: draft length must be 1..7");
        if (P0 < 0 || anchor < 0 || anchor >= VOCAB) throw std::out_of_range("qdf2: invalid anchor / position");
        if (!lm.w || lm.v_cnt <= 0) throw std::invalid_argument("qdf2: missing LM-head slice");
        auto& b = rb[static_cast<size_t>(r)];
        if (lm.v_cnt > b.lm_cap) throw std::out_of_range("qdf2: LM-head slice exceeds the logits buffer");
        b.proposal_slot = slot;
        b.gate_n = 0;
        if (r == 0) h_gate_n_ = 0;
        const int Mb = n + 1;
        const float eps = cfg.rms_eps;

        // Everything up to the final norm is df2_trunk; the LM-head and top-16 blocks below nest their own buckets
        // (ScopedProfSink restores the outer label on scope exit).
        ::b70::ScopedProfSink trunk_sink(pr, "df2_trunk");
        ::b70::InlineTokens8 it8;
        it8.ids[0] = anchor;
        for (int s = 1; s < B; ++s) it8.ids[s] = MASK_ID;
        ::b70::launch_embed_lookup(q, tok_embd.type, tok_embd.ptr, nullptr, b.x, Mb, E, 1.0f, it8);

        const SpanPlan base_plan = plan_spans(P0);
        const int nctx = base_plan.nctx;
        const int lo = base_plan.lo;
        const int nk = nctx + Mb;
        const int span = ATTN_CH * std::max(1, (nk + ATTN_CH * ATTN_NCH - 1) / (ATTN_CH * ATTN_NCH));
        const int nch = (nk + span - 1) / span;
        const int nrh = (Mb * GQ + ATTN_RH - 1) / ATTN_RH;
        const int rows_cov = nrh * ATTN_RH;
        const float scale = 1.0f / std::sqrt(static_cast<float>(HD));
        float* y1 = b.y + E;

        if (fused) {
            // Wave-8M fused trunk, bit-identical to the branch below: first norm (ConvResNormK, no conv), then per
            // layer cproj+conv0 (CprojConvK), Q, K|V, q/k norm + RoPE, AttnFusedK (+ AttnCombK only when the block
            // needs several spans), O, conv1+residual+next norm (ConvResNormK), cproj+conv0, gate|up, SiLU*up, down,
            // conv1+residual+next norm (the last one applies the final norm into y1).
            conv_res_norm(q, nullptr, nullptr, nullptr, b.x, b.L[0].attn_norm, b.hh, Mb, 0, eps, false);
            for (int l = 0; l < NL; ++l) {
                auto& L = b.L[static_cast<size_t>(l)];
                cproj_conv0(q, L.attn_cproj, b.hh, b.dyn, L.attn_base, b.xc, Mb);
                if (!try_qkv_fused(q, L, b, Mb)) {
                    project_trunk(q, L.wq, b.xc, b.qb, Mb);
                    project_trunk_kv(q, L.wkv, b.xc, b.kvb, Mb);
                }
                {
                    float* qb = b.qb;
                    float* kvb = b.kvb;
                    const float* qn = L.q_norm;
                    const float* kn = L.k_norm;
                    const float* invf = b.inv_freq;
                    ::b70::prof_emit(q.submit([&](sycl::handler& h) {
                        sycl::local_accessor<float, 1> slm(HD / QSG + HD, h);
                        h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(Mb) * (HQ + HKV) * HD, HD),
                                       QkNormRopeK{qb, kvb, qn, kn, invf, P0, eps, slm});
                    }));
                }
                if (attn_fast_)         attn_fast(q, b, L, P0, lo, nctx, nk, Mb, scale, slot);
                else if (attn_rh_ == 8) attn_fused<8>(q, b, L, P0, lo, nctx, nk, span, nch, Mb, scale, off);
                else                    attn_fused<ATTN_RH>(q, b, L, P0, lo, nctx, nk, span, nch, Mb, scale, off);
                project_trunk(q, L.wo, b.ah, b.ao, Mb);
                conv_res_norm(q, b.ao, b.dyn, L.attn_base, b.x, L.mlp_norm, b.hh, Mb, 0, eps);

                cproj_conv0(q, L.mlp_cproj, b.hh, b.dyn, L.mlp_base, b.xc, Mb);
                if (!try_gate_up_silu(q, L.wgu, b.xc, b.act, Mb)) {
                    project_trunk(q, L.wgu, b.xc, b.gu, Mb);
                    const size_t total = static_cast<size_t>(Mb) * F;
                    const size_t nwg = (total + SiluMulK::WG - 1) / SiluMulK::WG;
                    ::b70::prof_emit(q.parallel_for(sycl::nd_range<1>(nwg * SiluMulK::WG, SiluMulK::WG), SiluMulK{b.gu, b.act, Mb}));
                }
                project_trunk(q, L.wdown, b.act, b.ao, Mb);
                if (l + 1 < NL) conv_res_norm(q, b.ao, b.dyn, L.mlp_base, b.x, b.L[static_cast<size_t>(l + 1)].attn_norm, b.hh, Mb, 0, eps);
                else            conv_res_norm(q, b.ao, b.dyn, L.mlp_base, b.x, b.final_norm, y1, Mb, 1, eps);
            }
        } else {
            for (int l = 0; l < NL; ++l) {
                auto& L = b.L[static_cast<size_t>(l)];
                // Attention half: norm -> dynamic conv kernel -> conv(side 0) -> Q, K|V -> norm/RoPE -> attention -> O ->
                // conv(side 1) + residual.
                ::b70::launch_rmsnorm(q, b.x, L.attn_norm, b.hh, Mb, E, eps);
                launch_gemm(q, L.attn_cproj.type, L.attn_cproj.ptr, b.hh, b.dyn, CPROJ, E, Mb);
                conv(q, b.hh, b.dyn, L.attn_base, b.xc, Mb, 0, false);
                project_trunk(q, L.wq, b.xc, b.qb, Mb);
                project_trunk_kv(q, L.wkv, b.xc, b.kvb, Mb);
                {
                    float* qb = b.qb;
                    float* kvb = b.kvb;
                    const float* qn = L.q_norm;
                    const float* kn = L.k_norm;
                    const float* invf = b.inv_freq;
                    ::b70::prof_emit(q.submit([&](sycl::handler& h) {
                        sycl::local_accessor<float, 1> slm(HD / QSG + HD, h);
                        h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(Mb) * (HQ + HKV) * HD, HD),
                                       QkNormRopeK{qb, kvb, qn, kn, invf, P0, eps, slm});
                    }));
                }
                {
                    const float* qb = b.qb;
                    const float* kvb = b.kvb;
                    const sycl::half* rk = L.ring_k + off;
                    const sycl::half* rv = L.ring_v + off;
                    float* pO = b.pO;
                    float* pM = b.pM;
                    float* pL = b.pL;
                    const size_t ngroups = static_cast<size_t>(HKV) * static_cast<size_t>(nch) * static_cast<size_t>(nrh);
                    ::b70::prof_emit(q.submit([&](sycl::handler& h) {
                        sycl::local_accessor<float, 1> qs(ATTN_RH * HD, h);
                        sycl::local_accessor<float, 1> ps(ATTN_RH * ATTN_CH, h);
                        sycl::local_accessor<float, 1> rs(3 * ATTN_RH, h);
                        h.parallel_for(sycl::nd_range<1>(ngroups * AttnSpanK::WG, AttnSpanK::WG),
                                       AttnSpanK{qb, kvb, rk, rv, P0, lo, nctx, nk, span, nch, nrh, scale, pO, pM, pL, qs, ps, rs});
                    }));
                    ::b70::prof_emit(q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(HKV) * rows_cov * HD, HD),
                                                    AttnCombK{pO, pM, pL, b.ah, nch, rows_cov}));
                }
                project_trunk(q, L.wo, b.ah, b.ao, Mb);
                conv(q, b.ao, b.dyn, L.attn_base, b.x, Mb, 1, true);

                // MLP half: norm -> dynamic conv kernel -> conv(side 0) -> gate|up -> SiLU*up -> down -> conv(side 1) + residual.
                ::b70::launch_rmsnorm(q, b.x, L.mlp_norm, b.hh, Mb, E, eps);
                launch_gemm(q, L.mlp_cproj.type, L.mlp_cproj.ptr, b.hh, b.dyn, CPROJ, E, Mb);
                conv(q, b.hh, b.dyn, L.mlp_base, b.xc, Mb, 0, false);
                project_trunk(q, L.wgu, b.xc, b.gu, Mb);
                {
                    const size_t total = static_cast<size_t>(Mb) * F;
                    const size_t nwg = (total + SiluMulK::WG - 1) / SiluMulK::WG;
                    ::b70::prof_emit(q.parallel_for(sycl::nd_range<1>(nwg * SiluMulK::WG, SiluMulK::WG), SiluMulK{b.gu, b.act, Mb}));
                }
                project_trunk(q, L.wdown, b.act, b.ao, Mb);
                conv(q, b.ao, b.dyn, L.mlp_base, b.x, Mb, 1, true);
            }

            // Final norm on the mask rows.
            ::b70::launch_rmsnorm(q, b.x + E, b.final_norm, y1, n, E, eps);
        }

        // Hoist rank 0's selector hidden GEMM right after df2_trunk while y1 is hot in L2 so b.gate finishes
        // before read_topk_rank() drains the queue (0-ULP bit-exact: neither y1 nor b.gate changes below).
        if (r == 0) {
            ::b70::ScopedProfSink sel_sink(pr, "df2_select");
            launch_gemm(q, b.sel_hidden.type, b.sel_hidden.ptr, y1, b.gate, R, E, n);
        }

        // Target LM head (this rank's slice, or the Wave-8H prefix+tail shortlist of it) and per-row top-16.

        // Shortlist: prefix rows land at b.logits + lay.pre_off (ld lay.pre_ld), tail rows at b.logits + lay.tail_off
        // (ld lay.tail_ld), all inside the [MAX_DRAFT][lm_cap] buffer. Anything that does not fit (never expected:
        // the graph checked shortlist_supported at attach) falls back to the full head, which is always valid.
        const Df2Shortlist sl{lm.prefix_n, lm.tail_start, lm.tail_n};
        const bool planar = (lm.w->type == ::b70::GGML_Q8_0_P);
        Df2ShortlistLayout lay{};
        const bool use_sl = sl.on() && lm.id_map == nullptr && lm.v_off == 0 &&
                            df2_shortlist_layout(sl, lm.v_cnt, E, planar, n, lay);
        const int rows = use_sl ? sl.rows() : lm.v_cnt;
        {
            const double lm_bytes = (lm.w->nbytes > 0)
                ? static_cast<double>(lm.w->nbytes) * static_cast<double>(rows) / static_cast<double>(lm.v_cnt) : 0.0;
            ::b70::ScopedProfSink lm_sink(pr, "df2_lm_head", lm_bytes);
            project_lm_head(q, lm, use_sl, lay, y1, b.logits, n);
        }
        {
            ::b70::ScopedProfSink tk_sink(pr, "df2_topk");
            const int span_v = 1 + (rows - 1) / TOPK_AG;
            const float* lg = b.logits + (use_sl ? lay.pre_off : size_t{0});
            const int32_t* idm = lm.id_map;
            const int voff = lm.v_off;
            const int vs = rows;
            const int ld1 = use_sl ? lay.pre_ld : lm.v_cnt;
            const int n1 = use_sl ? sl.prefix_n : rows;
            const float* lg2 = use_sl ? (b.logits + lay.tail_off) : lg;   // never read when n1 == vs
            const int ld2 = use_sl ? lay.tail_ld : 0;
            const int id2 = use_sl ? sl.tail_start : 0;
            float* sv = b.tk_sv;
            int32_t* si = b.tk_si;
            Cand* cs = b.cands;
            ::b70::prof_emit(q.submit([&](sycl::handler& h) {
                sycl::local_accessor<float, 1> sm_v(TopKStage1K::NSG * TOPK, h);
                sycl::local_accessor<int32_t, 1> sm_i(TopKStage1K::NSG * TOPK, h);
                h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(n) * TOPK_AG * TopKStage1K::WG, TopKStage1K::WG),
                               TopKStage1K{lg, idm, voff, sv, si, vs, ld1, span_v, lg2, n1, ld2, id2, sm_v, sm_i});
            }));
            ::b70::prof_emit(q.submit([&](sycl::handler& h) {
                sycl::local_accessor<float, 1> sm_v(TopKStage2K::NSG * TOPK, h);
                sycl::local_accessor<int32_t, 1> sm_i(TopKStage2K::NSG * TOPK, h);
                h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(n) * TopKStage2K::WG, TopKStage2K::WG),
                               TopKStage2K{sv, si, cs, sm_v, sm_i});
            }));
        }
        if (r == 0) b.gate_n = n;
    }

    // D2H of this rank's top-16 rows into its pageable stage, then copy the packed rows to the caller.
    void read_topk_rank(int r, sycl::queue& q, int n, Cand* out, ::b70::ProfAccum* pr = nullptr, int slot = 0,
                        const ::b70::TPAllReduce* allreduce = nullptr) {
        if (!out) throw std::invalid_argument("qdf2: null topk output buffer");
        if (n < 1 || n > MAX_DRAFT) throw std::out_of_range("qdf2: topk row count out of range");
        auto& b = rb.at(static_cast<size_t>(r));
        check_proposal_slot(b, slot);
        const size_t cnt = static_cast<size_t>(n) * TOPK;
        ::b70::ScopedProfSink tk_sink(pr, "df2_topk");
        const bool gate_home = (r == 0) && fast_select_ && b.gate_n == n;
        if (gate_home && fused_d2h_) {
            read_topk_and_gate(q, n, out, pr, allreduce);
        } else {
            auto* stage = b.h_topk_gate_stage_.data();
            const size_t cand_bytes = cnt * sizeof(Cand);
            if (gate_home || !read_raw_topk(r, q, stage, b.cands, cand_bytes, pr, allreduce)) {
                ::b70::prof_emit(q.memcpy(stage, b.cands, cand_bytes));
                if (gate_home) ::b70::prof_emit(q.memcpy(h_gate_.data(), b.gate, static_cast<size_t>(n) * R * sizeof(float)));
                q.wait_and_throw();
            }
            std::memcpy(out, stage, cand_bytes);
        }
        if (r == 0) h_gate_n_ = gate_home ? n : 0;
    }

    bool has_fast_host_select(int n) const noexcept { return fast_select_ && h_gate_n_ == n; }

    WalkResult walk_host_selector(const WalkParams& wp) const {
        return walk_lattice(h_ids_.data(), h_scores_.data(), wp);
    }

    // Rank 0: selector gate (if not already hoisted) + bilinear score over the (merged) top-16 lattice, D2H, greedy walk.
    // merged == nullptr: rank 0's own device top-16 is already global (TP=1).
    // pr (B70_PROF=1): the selector GEMM, score kernel and copies land in the "df2_select" bucket.
    WalkResult select_rank0(sycl::queue& q, int n, int32_t anchor, const Cand* merged, const WalkParams& wp,
                            ::b70::ProfAccum* pr = nullptr, int slot = 0, const ::b70::TPAllReduce* allreduce = nullptr) {
        auto& b = rb[0];
        check_proposal_slot(b, slot);
        const size_t cnt = static_cast<size_t>(n) * TOPK;
        ::b70::ScopedProfSink sel_sink(pr, "df2_select");
        if (!merged && fast_select_ && fused_d2h_ && b.gate_n == n) {
            read_topk_and_gate(q, n, h_cands_.data(), pr, allreduce);
            b.gate_n = 0;
            host_selector_scores(n, anchor);
            return walk_host_selector(wp);
        }
        if (merged) {
            std::copy_n(merged, cnt, h_cands_.data());
            if (has_fast_host_select(n) && b.gate_n == n) {
                // Wave-11C: whole score on the host; no device work, no copies, no wait.
                b.gate_n = 0;
                host_selector_scores(n, anchor);
                return walk_host_selector(wp);
            }
            for (size_t i = 0; i < cnt; ++i) h_ids_[i] = merged[i].id;
            ::b70::prof_emit(q.memcpy(b.cands, h_cands_.data(), cnt * sizeof(Cand)));
        }
        const int pre_gate_n = b.gate_n;
        b.gate_n = 0;
        if (pre_gate_n != n) {
            launch_gemm(q, b.sel_hidden.type, b.sel_hidden.ptr, b.y + E, b.gate, R, E, n);
        }
        {
            const float* gt = b.gate;
            const Cand* cs = b.cands;
            const uint8_t* cp = b.cb_prev;
            const uint8_t* cn = b.cb_next;
            float* sc = b.scores;
            ::b70::prof_emit(q.submit([&](sycl::handler& h) {
                sycl::local_accessor<float, 1> pred_s(TOPK * SCORE_R_TILE, h);
                sycl::local_accessor<float, 1> succ_s(SCORE_R_TILE * TOPK, h);
                h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(n) * SelectorScoreK::WG, SelectorScoreK::WG),
                               SelectorScoreK{gt, cs, cp, cn, sc, anchor, pred_s, succ_s});
            }));
        }
        if (!merged) {
            ::b70::prof_emit(q.memcpy(h_cands_.data(), b.cands, cnt * sizeof(Cand)));
        }
        ::b70::prof_emit(q.memcpy(h_scores_.data(), b.scores, static_cast<size_t>(n) * TOPK * TOPK * sizeof(float)));
        q.wait_and_throw();
        if (!merged) {
            for (size_t i = 0; i < cnt; ++i) h_ids_[i] = h_cands_[i].id;
        }
        return walk_lattice(h_ids_.data(), h_scores_.data(), wp);
    }

    // Batched multi-slot DFlash-2 trunk + LM head + per-row top-16 across n_act active slots.
    // wide_dpas (Wave-27A): 9+ total rows may use the shared-weight-tile projections and LM head; Lossless passes false.
    void forward_topk_batch_rank(int r, sycl::queue& q, const BatchSlotDesc* items, int n_act,
                                 const ::b70::DevWeight& tok_embd, const LmSlice* lms,
                                 ::b70::ProfAccum* pr = nullptr, bool wide_dpas = false) {
        if (!items || !lms || n_act < 1 || n_act > num_slots || n_act > MAX_BATCH_SLOTS)
            throw std::invalid_argument("qdf2: invalid batched forward slot count");
        auto& b = rb[static_cast<size_t>(r)];
        if (b.batch_cap == 0) throw std::logic_error("qdf2: batched forward requires num_slots > 1");

        BatchTableArgs args{};
        args.n_act = n_act;
        std::array<int, MAX_BATCH_SLOTS> mbs{};
        std::array<int, MAX_BATCH_SLOTS> ns{};
        std::array<SpanPlan, MAX_BATCH_SLOTS> plans{};
        uint32_t seen_slots = 0u;
        for (int j = 0; j < n_act; ++j) {
            const auto& it = items[j];
            ring_offset(it.slot);
            const uint32_t bit = 1u << static_cast<unsigned>(it.slot);
            if (seen_slots & bit) throw std::invalid_argument("qdf2: duplicate slot in batched forward");
            seen_slots |= bit;
            static_assert(MAX_BATCH_SLOTS * B <= InitBatchTablesK::WG && MAX_BATCH_SLOTS * B <= InitInjectTablesK::WG,
                      "qdf2: batch/inject init table work-group must cover MAX_BATCH_SLOTS * B");
        if (it.n < 1 || it.n > MAX_DRAFT) throw std::out_of_range("qdf2: draft length must be 1..7");
            if (it.P0 < 0 || it.anchor < 0 || it.anchor >= VOCAB) throw std::out_of_range("qdf2: invalid anchor / position");
            if (!lms[j].w || lms[j].v_cnt <= 0 || lms[j].v_cnt > b.lm_cap)
                throw std::invalid_argument("qdf2: invalid LM-head slice in batched forward");
            const int mb = it.n + 1;
            args.anchor[j] = it.anchor;
            args.p0[j] = it.P0;
            args.row_off[j] = args.m_tot;
            args.mask_off[j] = args.n_tot;
            mbs[j] = mb;
            ns[j] = it.n;
            args.m_tot += mb;
            args.n_tot += it.n;
            plans[j] = plan_spans(it.P0);
        }
        args.row_off[n_act] = args.m_tot;
        args.mask_off[n_act] = args.n_tot;
        if (args.m_tot > b.batch_cap) throw std::out_of_range("qdf2: batched trunk rows exceed scratch capacity");

        b.proposal_slot = -2;
        b.gate_n = 0;
        if (r == 0) h_gate_n_ = 0;
        const int m_tot = args.m_tot;
        const int n_tot = args.n_tot;
        const float eps = cfg.rms_eps;
        const float scale = 1.0f / std::sqrt(static_cast<float>(HD));

        ::b70::ScopedProfSink trunk_sink(pr, "df2_trunk");
        ::b70::prof_emit(q.parallel_for(
            sycl::nd_range<1>(InitBatchTablesK::WG, InitBatchTablesK::WG),
            InitBatchTablesK{args, b.batch_toks, b.batch_row_local, b.batch_row_p0, b.batch_row_mask,
                             b.batch_mask_local, b.batch_mask_anchor}));
        ::b70::launch_embed_lookup(q, tok_embd.type, tok_embd.ptr, b.batch_toks, b.x, m_tot, E, 1.0f);

        float* y1 = b.y;
        if (fused) {
            const bool wide = wide_dpas && ::b70::qdf2_wide::enabled() && !::b70::verify_mode_on();
            conv_res_norm_batch(q, nullptr, nullptr, nullptr, b.x, b.L[0].attn_norm, b.hh,
                                b.batch_row_local, b.batch_row_mask, m_tot, false, eps, false);
            for (int l = 0; l < NL; ++l) {
                auto& L = b.L[static_cast<size_t>(l)];
                cproj_conv0_batch(q, L.attn_cproj, b.hh, b.dyn, L.attn_base, b.xc, b.batch_row_local,
                                  mbs.data(), args.row_off, n_act, m_tot);
                project_trunk(q, L.wq, b.xc, b.qb, m_tot, mbs.data(), n_act, wide);
                project_trunk_kv(q, L.wkv, b.xc, b.kvb, m_tot, mbs.data(), n_act);
                {
                    float* qb = b.qb;
                    float* kvb = b.kvb;
                    const float* qn = L.q_norm;
                    const float* kn = L.k_norm;
                    const float* invf = b.inv_freq;
                    const int32_t* rloc = b.batch_row_local;
                    const int32_t* rp0 = b.batch_row_p0;
                    ::b70::prof_emit(q.submit([&](sycl::handler& h) {
                        sycl::local_accessor<float, 1> slm(HD / QSG + HD, h);
                        h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(m_tot) * (HQ + HKV) * HD, HD),
                                       QkNormRopeBatchK{qb, kvb, qn, kn, invf, rloc, rp0, eps, slm});
                    }));
                }
                for (int j = 0; j < n_act; ++j) {
                    const auto& sp = plans[j];
                    const int mb = mbs[j];
                    const int nk = sp.nctx + mb;
                    const int roff = args.row_off[j];
                    if (attn_fast_) {
                        attn_fast(q, b, L, items[j].P0, sp.lo, sp.nctx, nk, mb, scale, items[j].slot, roff);
                    } else {
                        const int span = ATTN_CH * std::max(1, (nk + ATTN_CH * ATTN_NCH - 1) / (ATTN_CH * ATTN_NCH));
                        const int nch = (nk + span - 1) / span;
                        const size_t ring_off = ring_offset(items[j].slot);
                        if (attn_rh_ == 8) attn_fused<8>(q, b, L, items[j].P0, sp.lo, sp.nctx, nk, span, nch, mb, scale, ring_off, roff);
                        else                attn_fused<ATTN_RH>(q, b, L, items[j].P0, sp.lo, sp.nctx, nk, span, nch, mb, scale, ring_off, roff);
                    }
                }
                project_trunk(q, L.wo, b.ah, b.ao, m_tot, mbs.data(), n_act, wide);
                conv_res_norm_batch(q, b.ao, b.dyn, L.attn_base, b.x, L.mlp_norm, b.hh,
                                    b.batch_row_local, b.batch_row_mask, m_tot, false, eps, true);

                cproj_conv0_batch(q, L.mlp_cproj, b.hh, b.dyn, L.mlp_base, b.xc, b.batch_row_local,
                                  mbs.data(), args.row_off, n_act, m_tot);
                if (!wide || L.wgu.type != ::b70::GGML_Q4_0_P ||
                    !::b70::qdf2_wide::launch(q, L.wgu.ptr, b.xc, b.act, L.wgu.N, L.wgu.K, m_tot, true)) {
                    project_trunk(q, L.wgu, b.xc, b.gu, m_tot, mbs.data(), n_act);
                    const size_t total = static_cast<size_t>(m_tot) * F;
                    const size_t nwg = (total + SiluMulK::WG - 1) / SiluMulK::WG;
                    ::b70::prof_emit(q.parallel_for(sycl::nd_range<1>(nwg * SiluMulK::WG, SiluMulK::WG),
                                                    SiluMulK{b.gu, b.act, m_tot}));
                }
                project_trunk(q, L.wdown, b.act, b.ao, m_tot, mbs.data(), n_act, wide);
                if (l + 1 < NL) {
                    conv_res_norm_batch(q, b.ao, b.dyn, L.mlp_base, b.x, b.L[static_cast<size_t>(l + 1)].attn_norm,
                                        b.hh, b.batch_row_local, b.batch_row_mask, m_tot, false, eps, true);
                } else {
                    conv_res_norm_batch(q, b.ao, b.dyn, L.mlp_base, b.x, b.final_norm, y1,
                                        b.batch_row_local, b.batch_row_mask, m_tot, true, eps, true);
                }
            }
        } else {
            for (int l = 0; l < NL; ++l) {
                auto& L = b.L[static_cast<size_t>(l)];
                ::b70::launch_rmsnorm(q, b.x, L.attn_norm, b.hh, m_tot, E, eps);
                launch_kpar_runs(q, L.attn_cproj, b.hh, b.dyn, CPROJ, E, mbs.data(), n_act, 8);
                conv_batch(q, b.hh, b.dyn, L.attn_base, b.xc, b.batch_row_local, m_tot, 0, false);
                project_trunk(q, L.wq, b.xc, b.qb, m_tot, mbs.data(), n_act);
                project_trunk_kv(q, L.wkv, b.xc, b.kvb, m_tot, mbs.data(), n_act);
                {
                    float* qb = b.qb;
                    float* kvb = b.kvb;
                    const float* qn = L.q_norm;
                    const float* kn = L.k_norm;
                    const float* invf = b.inv_freq;
                    const int32_t* rloc = b.batch_row_local;
                    const int32_t* rp0 = b.batch_row_p0;
                    ::b70::prof_emit(q.submit([&](sycl::handler& h) {
                        sycl::local_accessor<float, 1> slm(HD / QSG + HD, h);
                        h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(m_tot) * (HQ + HKV) * HD, HD),
                                       QkNormRopeBatchK{qb, kvb, qn, kn, invf, rloc, rp0, eps, slm});
                    }));
                }
                for (int j = 0; j < n_act; ++j) {
                    const auto& sp = plans[j];
                    const int mb = mbs[j];
                    const int nk = sp.nctx + mb;
                    const int span = ATTN_CH * std::max(1, (nk + ATTN_CH * ATTN_NCH - 1) / (ATTN_CH * ATTN_NCH));
                    const int nch = (nk + span - 1) / span;
                    const int nrh = (mb * GQ + ATTN_RH - 1) / ATTN_RH;
                    const int rows_cov = nrh * ATTN_RH;
                    const int roff = args.row_off[j];
                    const size_t ring_off = ring_offset(items[j].slot);
                    const float* qb = b.qb + static_cast<size_t>(roff) * QD;
                    const float* kvb = b.kvb + static_cast<size_t>(roff) * KVS;
                    const sycl::half* rk = L.ring_k + ring_off;
                    const sycl::half* rv = L.ring_v + ring_off;
                    float* pO = b.pO;
                    float* pM = b.pM;
                    float* pL = b.pL;
                    float* ah = b.ah + static_cast<size_t>(roff) * QD;
                    const size_t ngroups = static_cast<size_t>(HKV) * static_cast<size_t>(nch) * static_cast<size_t>(nrh);
                    ::b70::prof_emit(q.submit([&](sycl::handler& h) {
                        sycl::local_accessor<float, 1> qs(ATTN_RH * HD, h);
                        sycl::local_accessor<float, 1> ps(ATTN_RH * ATTN_CH, h);
                        sycl::local_accessor<float, 1> rs(3 * ATTN_RH, h);
                        h.parallel_for(sycl::nd_range<1>(ngroups * AttnSpanK::WG, AttnSpanK::WG),
                                       AttnSpanK{qb, kvb, rk, rv, items[j].P0, sp.lo, sp.nctx, nk, span, nch, nrh, scale,
                                                 pO, pM, pL, qs, ps, rs});
                    }));
                    ::b70::prof_emit(q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(HKV) * rows_cov * HD, HD),
                                                    AttnCombK{pO, pM, pL, ah, nch, rows_cov}));
                }
                project_trunk(q, L.wo, b.ah, b.ao, m_tot, mbs.data(), n_act);
                conv_batch(q, b.ao, b.dyn, L.attn_base, b.x, b.batch_row_local, m_tot, 1, true);

                ::b70::launch_rmsnorm(q, b.x, L.mlp_norm, b.hh, m_tot, E, eps);
                launch_kpar_runs(q, L.mlp_cproj, b.hh, b.dyn, CPROJ, E, mbs.data(), n_act, 8);
                conv_batch(q, b.hh, b.dyn, L.mlp_base, b.xc, b.batch_row_local, m_tot, 0, false);
                project_trunk(q, L.wgu, b.xc, b.gu, m_tot, mbs.data(), n_act);
                {
                    const size_t total = static_cast<size_t>(m_tot) * F;
                    const size_t nwg = (total + SiluMulK::WG - 1) / SiluMulK::WG;
                    ::b70::prof_emit(q.parallel_for(sycl::nd_range<1>(nwg * SiluMulK::WG, SiluMulK::WG),
                                                    SiluMulK{b.gu, b.act, m_tot}));
                }
                project_trunk(q, L.wdown, b.act, b.ao, m_tot, mbs.data(), n_act);
                conv_batch(q, b.ao, b.dyn, L.mlp_base, b.x, b.batch_row_local, m_tot, 1, true);
            }
            for (int j = 0; j < n_act; ++j) {
                const float* src_x = b.x + static_cast<size_t>(args.row_off[j] + 1) * E;
                float* dst_y = y1 + static_cast<size_t>(args.mask_off[j]) * E;
                ::b70::launch_rmsnorm(q, src_x, b.final_norm, dst_y, ns[j], E, eps);
            }
        }

        if (r == 0) {
            ::b70::ScopedProfSink sel_sink(pr, "df2_select");
            launch_kpar_runs(q, b.sel_hidden, y1, b.gate, R, E, ns.data(), n_act, MAX_DRAFT);
        }

        const bool wide_lm = wide_dpas && ::b70::qdf2_wide::lmhead_enabled() && wide_esimd_enabled() && !::b70::verify_mode_on();
        for (int j0 = 0; j0 < n_act;) {
            int j1 = j0 + 1;
            while (j1 < n_act && same_lm_slice(lms[j0], lms[j1])) ++j1;
            run_lm_head_topk_group(q, b, lms[j0], y1, ns.data(), args.mask_off, j0, j1, pr, wide_lm);
            j0 = j1;
        }
        if (r == 0) b.gate_n = n_tot;
    }

    // D2H of this rank's batched top-16 rows (blocking; single packed Cand transfer for all active slots).
    void read_topk_batch_rank(int r, sycl::queue& q, int n_tot, Cand* out, ::b70::ProfAccum* pr = nullptr) {
        if (!out) throw std::invalid_argument("qdf2: null batched topk output buffer");
        auto& b = rb[static_cast<size_t>(r)];
        if (b.batch_cap == 0 || b.proposal_slot != -2)
            throw std::logic_error("qdf2: proposal scratch does not hold a batched step");
        if (n_tot < 1 || n_tot > num_slots * MAX_DRAFT)
            throw std::out_of_range("qdf2: batched topk row count out of range");
        const size_t cnt = static_cast<size_t>(n_tot) * TOPK;
        ::b70::ScopedProfSink tk_sink(pr, "df2_topk");
        ::b70::prof_emit(q.memcpy(out, b.cands, cnt * sizeof(Cand)));
        q.wait_and_throw();
    }

    // Rank 0: batched selector score + single D2H + per-slot lattice walk across n_act active slots.
    void select_batch_rank0(sycl::queue& q, const BatchSlotDesc* items, int n_act, const Cand* merged,
                            const WalkParams* wps, WalkResult* out_results, ::b70::ProfAccum* pr = nullptr) {
        if (!items || !wps || !out_results || n_act < 1 || n_act > num_slots || n_act > MAX_BATCH_SLOTS)
            throw std::invalid_argument("qdf2: invalid batched select args");
        auto& b = rb[0];
        if (b.batch_cap == 0 || b.proposal_slot != -2)
            throw std::logic_error("qdf2: proposal scratch does not hold a batched step");
        std::array<int, MAX_BATCH_SLOTS> ns{};
        int n_tot = 0;
        for (int j = 0; j < n_act; ++j) {
            if (items[j].n < 1 || items[j].n > MAX_DRAFT || wps[j].n_draft != items[j].n)
                throw std::invalid_argument("qdf2: mismatched batched WalkParams");
            ns[j] = items[j].n;
            n_tot += items[j].n;
        }
        const size_t cnt = static_cast<size_t>(n_tot) * TOPK;
        ::b70::ScopedProfSink sel_sink(pr, "df2_select");
        if (merged) {
            for (size_t i = 0; i < cnt; ++i) {
                h_ids_[i] = merged[i].id;
                h_cands_[i] = merged[i];
            }
            ::b70::prof_emit(q.memcpy(b.cands, h_cands_.data(), cnt * sizeof(Cand)));
        }
        const int pre_gate_n = b.gate_n;
        b.gate_n = 0;
        if (pre_gate_n != n_tot) {
            launch_kpar_runs(q, b.sel_hidden, b.y, b.gate, R, E, ns.data(), n_act, MAX_DRAFT);
        }
        {
            const float* gt = b.gate;
            const Cand* cs = b.cands;
            const uint8_t* cp = b.cb_prev;
            const uint8_t* cn = b.cb_next;
            float* sc = b.scores;
            const int32_t* mloc = b.batch_mask_local;
            const int32_t* manc = b.batch_mask_anchor;
            ::b70::prof_emit(q.submit([&](sycl::handler& h) {
                sycl::local_accessor<float, 1> pred_s(TOPK * SCORE_R_TILE, h);
                sycl::local_accessor<float, 1> succ_s(SCORE_R_TILE * TOPK, h);
                h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(n_tot) * SelectorScoreBatchK::WG,
                                                 SelectorScoreBatchK::WG),
                               SelectorScoreBatchK{gt, cs, cp, cn, sc, mloc, manc, pred_s, succ_s});
            }));
        }
        if (!merged) {
            ::b70::prof_emit(q.memcpy(h_cands_.data(), b.cands, cnt * sizeof(Cand)));
        }
        ::b70::prof_emit(q.memcpy(h_scores_.data(), b.scores, static_cast<size_t>(n_tot) * TOPK * TOPK * sizeof(float)));
        q.wait_and_throw();
        if (!merged) {
            for (size_t i = 0; i < cnt; ++i) h_ids_[i] = h_cands_[i].id;
        }
        for (int j = 0, m_off = 0; j < n_act; ++j) {
            out_results[j] = walk_lattice(h_ids_.data() + static_cast<size_t>(m_off) * TOPK,
                                          h_scores_.data() + static_cast<size_t>(m_off) * TOPK * TOPK, wps[j]);
            m_off += ns[j];
        }
    }

    // Wave-8N fast path: b70::df2_attn::SpanK over the Qwen4 layout (q [B][QD], block k | v in kvb [B][KVS], FP16 ring
    // [RING][KVD], causal block, window WIN), + CombK when the plan needs several spans. Writes b.ah.
    // (Mode 1's plan has AttnFusedK's span count, so CombK runs exactly when AttnFusedK would launch AttnCombK.)
    ::b70::df2_attn::Plan attn_fast_plan(int nk) const {
        if (attn_fast_ == 1 && attn_ch_ == 0 && attn_span_ == 0 && attn_nch_cap_ == ATTN_NCH)
            return ::b70::df2_attn::plan_for(nk, ATTN_NCH, ATTN_CH);   // AttnFusedK's spans: bit-identical
        return ::b70::df2_attn::plan_for(nk, attn_nch_cap_, attn_ch_, attn_span_);
    }
    // Single-chunk CH = 128 spans through qdf2_fast::AttnK (+ the stock CombK when there are several spans).
    bool try_attn_esimd([[maybe_unused]] sycl::queue& q, [[maybe_unused]] ::b70::df2_attn::Geom g,
                        [[maybe_unused]] const ::b70::df2_attn::Plan& plan, [[maybe_unused]] int Mb) const {
#ifndef B70_XE_LPG
        using KT = ::b70::qdf2_fast::AttnK;
        auto aligned = [](const void* p, size_t bytes) { return reinterpret_cast<uintptr_t>(p) % bytes == 0; };
        if (!df2_fast_ || plan.ch != KT::CH || plan.multi || Mb < 1 || Mb > B || !q.is_in_order() || !aligned(g.K, 64) ||
            !aligned(g.V, 64) || !aligned(g.kb, 64) || !aligned(g.q, 16) || !aligned(g.out, 16) || !aligned(g.pO, 16)) return false;
        g.span = plan.span;
        g.nch = plan.nch;
        const size_t groups = static_cast<size_t>(HKV) * static_cast<size_t>(plan.nch) * static_cast<size_t>(Mb);
        ::b70::prof_emit(q.parallel_for(sycl::nd_range<1>(groups * KT::WG, KT::WG),
            KT{g.q, g.kb, g.K, g.V, g.out, g.pO, g.pM, g.pL, g.P0, g.lo, g.nctx, g.nk, plan.nch, Mb, g.nch_ld, g.nr, g.scale}));
        if (plan.nch > 1)
            ::b70::prof_emit(q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(HKV) * static_cast<size_t>(Mb * GQ) * HD, HD),
                                            ::b70::df2_attn::CombK<GQ>{g, Mb * GQ}));
        return true;
#else
        return false;
#endif
    }

    void attn_fast(sycl::queue& q, RankBufs& b, const LayerW& L, int P0, int lo, int nctx, int nk, int Mb, float scale,
                   int slot = 0, int row_off = 0) const {
        const size_t off = ring_offset(slot);
        namespace da = ::b70::df2_attn;
        static_assert(da::HD == HD && QD == HQ * HD && KVS == 2 * KVD && (RING & (RING - 1)) == 0, "qdf2: df2_attn layout");
        da::Geom g;
        g.q = b.qb + static_cast<size_t>(row_off) * QD;
        g.q_ld = QD;
        g.kb = b.kvb + static_cast<size_t>(row_off) * KVS;
        g.vb = g.kb + KVD;
        g.kv_ld = KVS;
        g.K = L.ring_k + off;
        g.V = L.ring_v + off;
        g.kd = KVD;
        g.km = RING - 1;
        g.P0 = P0;
        g.win = WIN;
        g.lo = lo;
        g.nctx = nctx;
        g.nk = nk;
        g.nr = ATTN_NR;
        g.nch_ld = ATTN_FAST_NCH;
        g.scale = scale;
        g.pO = b.pO;
        g.pM = b.pM;
        g.pL = b.pL;
        g.out = b.ah + static_cast<size_t>(row_off) * QD;
        g.out_ld = QD;
        sycl::event es, ec;
        const da::Plan plan = attn_fast_plan(nk);
        if (try_attn_esimd(q, g, plan, Mb)) return;
        const int nl = da::launch<GQ, true>(q, g, plan, HKV, Mb * GQ, &es, &ec);
        ::b70::prof_emit(es);
        if (nl > 1) ::b70::prof_emit(ec);
    }

    // Wave-8N A/B hook: layer `layer`'s block attention on rank r's current qb / kvb (as the last forward left them, so
    // the last layer's inputs) through AttnFusedK<8> (fast = false) or b70::df2_attn with the current plan settings
    // (fast = true; attn_fast_ picks exact (1) or split (2)), into b.ah.
    void attn_layer_ab(int r, sycl::queue& q, int layer, int P0, int n, bool fast, int slot = 0) {
        const size_t off = ring_offset(slot);
        if (n < 1 || n > MAX_DRAFT || layer < 0 || layer >= NL || P0 < 0 || r < 0) throw std::out_of_range("qdf2: attn_layer_ab args");
        auto& b = rb.at(static_cast<size_t>(r));
        const auto& L = b.L[static_cast<size_t>(layer)];
        const int Mb = n + 1;
        const SpanPlan sp = plan_spans(P0);
        const int nk = sp.nctx + Mb;
        const int span = ATTN_CH * std::max(1, (nk + ATTN_CH * ATTN_NCH - 1) / (ATTN_CH * ATTN_NCH));
        const int nch = (nk + span - 1) / span;
        const float scale = 1.0f / std::sqrt(static_cast<float>(HD));
        if (fast) attn_fast(q, b, L, P0, sp.lo, sp.nctx, nk, Mb, scale, slot);
        else      attn_fused<8>(q, b, L, P0, sp.lo, sp.nctx, nk, span, nch, Mb, scale, off);
    }

private:
    static constexpr size_t SLOT_RING_ELEMS = static_cast<size_t>(RING) * KVD;
    std::vector<::b70::DeviceContext>& devs_;

    size_t ring_offset(int slot) const {
        if (slot < 0 || slot >= num_slots) throw std::out_of_range("qdf2: slot outside loaded ring");
        return static_cast<size_t>(slot) * SLOT_RING_ELEMS;
    }

    void check_proposal_slot(const RankBufs& b, int slot) const {
        ring_offset(slot);
        if (num_slots > 1 && b.proposal_slot != slot)
            throw std::logic_error("qdf2: proposal scratch belongs to a different slot");
    }

    // Rank queues also run the draft/verify steps, so a recycled slot is cleared before reuse.
    void clear_rings(size_t off, size_t elems, int slot) {
        for (size_t r = 0; r < rb.size(); ++r) {
            auto& b = rb[r];
            if (slot < 0 || b.proposal_slot == slot || b.proposal_slot < 0) {
                b.proposal_slot = -1;
                b.gate_n = 0;
                if (r == 0) h_gate_n_ = 0;
            }
            for (const auto& layer : b.L) {
                devs_[r].q.memset(layer.ring_k + off, 0, elems * sizeof(sycl::half));
                devs_[r].q.memset(layer.ring_v + off, 0, elems * sizeof(sycl::half));
            }
        }
    }

    std::vector<int32_t> h_ids_;
    std::vector<Cand> h_cands_;
    std::vector<float> h_scores_;
    // Host Q8_0 codebooks and the gate rows read with the top-16.
    std::vector<uint8_t> h_cb_prev_;
    std::vector<uint8_t> h_cb_next_;
    ::b70::PageAlignedBuffer<float> h_gate_;
    const bool fused_d2h_ = ::b70::env_flag("B70_DF2_FUSED_D2H", true);
    int h_gate_n_ = 0;

    bool read_raw_topk(int rank, const sycl::queue& q, void* dst, const void* src, size_t bytes,
                       ::b70::ProfAccum* pr, const ::b70::TPAllReduce* allreduce) const {
        return !pr && allreduce && q == devs_[rank].q && q.is_in_order() &&
               allreduce->raw_l0_d2h_sync(rank, dst, src, bytes);
    }

    void read_topk_and_gate(sycl::queue& q, int n, Cand* out, ::b70::ProfAccum* pr, const ::b70::TPAllReduce* allreduce) {
        auto& b = rb[0];
        auto* stage = b.h_topk_gate_stage_.data();
        const size_t gate_bytes = static_cast<size_t>(n) * R * sizeof(float);
        const size_t bytes = b.cands_bytes_stride + gate_bytes;
        if (!read_raw_topk(0, q, stage, b.cands, bytes, pr, allreduce)) {
            ::b70::prof_emit(q.memcpy(stage, b.cands, bytes));
            q.wait_and_throw();
        }
        std::memcpy(out, stage, static_cast<size_t>(n) * TOPK * sizeof(Cand));
        std::memcpy(h_gate_.data(), stage + b.cands_bytes_stride, gate_bytes);
    }

    static float q8_scale_host(const uint8_t* blk) noexcept {
        const uint16_t bits = static_cast<uint16_t>(blk[0] | (static_cast<uint16_t>(blk[1]) << 8));
        return static_cast<float>(sycl::bit_cast<sycl::half>(bits));
    }

    static float read_q8_0_host(const uint8_t* base, int row, int col) noexcept {
        constexpr size_t nblk = static_cast<size_t>(R / GGUF_Q8_BLK);
        const uint8_t* blk = base + (static_cast<size_t>(row) * nblk + static_cast<size_t>(col / GGUF_Q8_BLK)) * GGUF_Q8_BYTES;
        const float d = q8_scale_host(blk);
        return static_cast<float>(static_cast<int8_t>(blk[2 + (col % GGUF_Q8_BLK)])) * d;
    }

#ifdef B70_QDF2_HOST_AVX512
    static void prefetch_selector_row(const uint8_t* base, int32_t id) noexcept {
        if (id < 0 || id >= VOCAB) return;
        constexpr size_t row_bytes = (R / GGUF_Q8_BLK) * GGUF_Q8_BYTES;
        const auto* row = reinterpret_cast<const char*>(base + static_cast<size_t>(id) * row_bytes);
        for (size_t offset = 0; offset < row_bytes; offset += 64) _mm_prefetch(row + offset, _MM_HINT_T0);
    }

    __attribute__((target("avx512f")))
    static void unpack_selector_row(const uint8_t* base, int32_t id, float (&dst)[R]) noexcept {
        static_assert(GGUF_Q8_BLK == 32 && GGUF_Q8_BYTES == 34 && R % GGUF_Q8_BLK == 0);
        if (id < 0 || id >= VOCAB) {
            std::fill_n(dst, R, 0.0f);
            return;
        }
        const uint8_t* blk = base + static_cast<size_t>(id) * (R / GGUF_Q8_BLK) * GGUF_Q8_BYTES;
        for (int rr = 0; rr < R; rr += GGUF_Q8_BLK, blk += GGUF_Q8_BYTES) {
            const __m512 scale = _mm512_set1_ps(q8_scale_host(blk));
            for (int j = 0; j < GGUF_Q8_BLK; j += 16) {
                const __m128i bytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 2 + j));
                const __m512 quants = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(bytes));
                _mm512_store_ps(dst + rr + j, _mm512_mul_ps(quants, scale));
            }
        }
    }

    __attribute__((target("avx512f")))
#if defined(__GNUC__) && !defined(__clang__)
    __attribute__((optimize("fp-contract=off")))
#endif
    void host_selector_scores_avx512(int begin, int end, int32_t anchor, const Cand* cands) {
#if defined(__clang__)
#pragma clang fp contract(off) reassociate(off)
#endif
        static_assert(TOPK == 16);
        alignas(64) float succ[R][TOPK];
        alignas(64) float pred[R];
        for (int s = begin; s < end; ++s) {
            const Cand* row = cands + static_cast<size_t>(s) * TOPK;
            const float* gs = h_gate_.data() + static_cast<size_t>(s) * R;
            for (int k = 0; k < TOPK; ++k) {
                if (k + 1 < TOPK) prefetch_selector_row(h_cb_next_.data(), row[k + 1].id);
                unpack_selector_row(h_cb_next_.data(), row[k].id, pred);
                for (int rr = 0; rr < R; ++rr) succ[rr][k] = pred[rr];
            }
            float* scores = h_scores_.data() + static_cast<size_t>(s) * TOPK * TOPK;
            const int predecessors = (s == 0) ? 1 : TOPK;
            for (int p = 0; p < predecessors; ++p) {
                const int32_t pid = (s == 0) ? anchor : (row - TOPK)[p].id;
                if (p + 1 < predecessors) prefetch_selector_row(h_cb_prev_.data(), (row - TOPK)[p + 1].id);
                unpack_selector_row(h_cb_prev_.data(), pid, pred);
                for (int rr = 0; rr < R; rr += 16) {
                    const __m512 pv = _mm512_load_ps(pred + rr);
                    _mm512_store_ps(pred + rr, _mm512_mul_ps(pv, _mm512_loadu_ps(gs + rr)));
                }
                // One successor per lane. Each lane accumulates in scalar rr order.
                __m512 vacc = _mm512_setzero_ps();
                for (int rr = 0; rr < R; ++rr) {
                    const __m512 prod = _mm512_mul_ps(_mm512_set1_ps(pred[rr]), _mm512_load_ps(succ[rr]));
                    vacc = _mm512_add_ps(vacc, prod);
                }
                alignas(64) float acc[TOPK];
                _mm512_store_ps(acc, vacc);
                for (int k = 0; k < TOPK; ++k) {
                    const bool ids_ok = pid >= 0 && pid < VOCAB && row[k].id >= 0 && row[k].id < VOCAB;
                    const float u = row[k].val;
                    float v = -std::numeric_limits<float>::infinity();
                    if (ids_ok && is_finite_f32(u) && is_finite_f32(acc[k])) {
                        const float sum = u + acc[k];
                        if (is_finite_f32(sum)) v = sum;
                    }
                    scores[p * TOPK + k] = v;
                }
            }
            // All first-step predecessors are the same anchor, including invalid anchors.
            if (s == 0)
                for (int p = 1; p < TOPK; ++p) std::copy_n(scores, TOPK, scores + p * TOPK);
        }
    }
#endif

    void host_selector_scores(int n, int32_t anchor) {
        host_selector_scores_rows(0, n, anchor, h_cands_.data());
    }

public:
    // Each worker owns [begin,end) output rows. Its input also covers row begin-1 if begin > 0.
    // SelectorScoreK on the host, same FP32 operations in the same order per output (pred = cb_prev * gate rounded
    // first, then acc = acc + pred * succ over r = 0..R-1, then u + acc with the same finiteness rules), so the
    // scores are bit-identical. Contraction and reassociation are pinned off for this function.
    void host_selector_scores_rows(int begin, int end, int32_t anchor, const Cand* cands) {
#if defined(__clang__)
#pragma clang fp contract(off) reassociate(off)
#endif
        for (int i = begin * TOPK; i < end * TOPK; ++i) h_ids_[i] = cands[i].id;
#ifdef B70_QDF2_HOST_AVX512
        static const bool use_avx512 = ::b70::env_flag("B70_DF2_AVX512_SELECT", true);
        if (use_avx512 && __builtin_cpu_supports("avx512f")) {
            host_selector_scores_avx512(begin, end, anchor, cands);
            return;
        }
#undef B70_QDF2_HOST_AVX512
#endif
        const uint8_t* cp = h_cb_prev_.data();
        const uint8_t* cn = h_cb_next_.data();
        alignas(64) float succ[R][TOPK];
        alignas(64) float pred[R];
        for (int s = begin; s < end; ++s) {
            const float* gs = h_gate_.data() + static_cast<size_t>(s) * R;
            const Cand* row = cands + static_cast<size_t>(s) * TOPK;
            for (int k = 0; k < TOPK; ++k) {
                const int32_t sid = row[k].id;
                const bool ok = (sid >= 0 && sid < VOCAB);
                for (int rr = 0; rr < R; ++rr) succ[rr][k] = ok ? read_q8_0_host(cn, sid, rr) : 0.0f;
            }
            for (int p = 0; p < TOPK; ++p) {
                const int32_t pid = (s == 0) ? anchor : (row - TOPK)[p].id;
                const bool pok = (pid >= 0 && pid < VOCAB);
                for (int rr = 0; rr < R; ++rr) {
                    const float pv = pok ? read_q8_0_host(cp, pid, rr) : 0.0f;
                    pred[rr] = pv * gs[rr];
                }
                float acc[TOPK];
                for (int k = 0; k < TOPK; ++k) acc[k] = 0.0f;
                for (int rr = 0; rr < R; ++rr) {
                    const float pv = pred[rr];
                    for (int k = 0; k < TOPK; ++k) {
                        const float prod = pv * succ[rr][k];
                        acc[k] = acc[k] + prod;
                    }
                }
                float* out = h_scores_.data() + (static_cast<size_t>(s) * TOPK + static_cast<size_t>(p)) * TOPK;
                for (int k = 0; k < TOPK; ++k) {
                    const int32_t sid = row[k].id;
                    const bool ids_ok = pok && sid >= 0 && sid < VOCAB;
                    const float u = row[k].val;
                    float v = -std::numeric_limits<float>::infinity();
                    if (ids_ok && is_finite_f32(u) && is_finite_f32(acc[k])) {
                        const float sum = u + acc[k];
                        v = is_finite_f32(sum) ? sum : -std::numeric_limits<float>::infinity();
                    }
                    out[k] = v;
                }
            }
        }
    }

private:
    // Hides ::b70::launch_gemm in this class, so that every launch gets a plan read at that moment. Some callers open a
    // VerifyScope just before the launch, and the graph opens the DrafterScope: a plan must not be kept between calls.
    static void launch_gemm(sycl::queue& q, uint32_t wtype, const uint8_t* W, const float* X, float* Y,
                            int N, int K, int M) {
        ::b70::launch_gemm(q, wtype, W, X, Y, N, K, M, nullptr, false, false, false, std::nullopt,
                           ::b70::kernel_plan::gemv_runtime_plan(), ::b70::drafter_mode_on());
    }

    // Test the full projection before the legacy batched path splits rows by slot.
    void project_trunk(sycl::queue& q, const ::b70::DevWeight& w, const float* x, float* y,
                       int rows, const int* counts = nullptr, int n_items = 0, bool wide = false) const {
        if (wide && w.type == ::b70::GGML_Q4_0_P && ::b70::qdf2_wide::launch(q, w.ptr, x, y, w.N, w.K, rows, false)) return;
        if (w.type == ::b70::GGML_Q4_0_P && trunk_dpas_m8_enabled(rows)) {
            if (auto ev = ::b70::q40p_dpas_m8::launch_q40p(q, w.ptr, x, y, w.N, w.K, rows)) {
                ::b70::prof_emit(std::move(*ev));
                return;
            }
        }
        if (counts) project_draft_batch(q, w.type, w.ptr, x, y, w.N, w.K, counts, n_items, rows);
        else        project_draft(q, w.type, w.ptr, x, y, w.N, w.K, rows);
    }

    // Wave-25Z fused launches (qwen4_df2_fast.hpp). Each returns false when the old launches would not have picked the
    // kernels it reproduces, and the caller then runs those.
    bool try_gate_up_silu([[maybe_unused]] sycl::queue& q, [[maybe_unused]] const ::b70::DevWeight& w,
                          [[maybe_unused]] const float* x, [[maybe_unused]] float* act, [[maybe_unused]] int rows) const {
#ifndef B70_XE_LPG
        namespace dp = ::b70::q40p_dpas_m8;
        if (!df2_fast_ || w.type != ::b70::GGML_Q4_0_P || w.N != GU || w.K != E || !trunk_dpas_m8_enabled(rows) ||
            !dp::can_launch(dp::Format::q40p, q.is_in_order(), w.ptr, x, act, w.N, w.K, rows)) return false;
        const auto* d = reinterpret_cast<const uint16_t*>(w.ptr + static_cast<size_t>(w.N) * static_cast<size_t>(w.K / 2));
        using KT = ::b70::qdf2_fast::GateUpSiluK;
        ::b70::prof_emit(q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(F / 32) * KT::WG, KT::WG),
                                        KT{reinterpret_cast<const uint32_t*>(w.ptr), d, x, act, rows}));
        return true;
#else
        return false;
#endif
    }

    bool try_qkv_fused([[maybe_unused]] sycl::queue& q, [[maybe_unused]] const LayerW& L, [[maybe_unused]] RankBufs& b,
                       [[maybe_unused]] int rows) const {
#ifndef B70_XE_LPG
        namespace dp = ::b70::q40p_dpas_m8;
        const auto &wq = L.wq, &wkv = L.wkv;
        if (!df2_fast_ || wq.type != ::b70::GGML_Q4_0_P || wkv.type != ::b70::GGML_Q8_0_P || wq.N != QD || wq.K != E ||
            wkv.N != KVS || wkv.K != E || !trunk_dpas_m8_enabled(rows) ||
            !dp::can_launch(dp::Format::q40p, q.is_in_order(), wq.ptr, b.xc, b.qb, wq.N, wq.K, rows) ||
            !dp::can_launch(dp::Format::q80p, q.is_in_order(), wkv.ptr, b.xc, b.kvb, wkv.N, wkv.K, rows)) return false;
        using KT = ::b70::qdf2_fast::QkvK;
        const auto* d = reinterpret_cast<const uint16_t*>(wq.ptr + static_cast<size_t>(QD) * static_cast<size_t>(E / 2));
        ::b70::prof_emit(q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(KT::QG + KT::KG) * KT::WG, KT::WG),
                                        KT{reinterpret_cast<const uint32_t*>(wq.ptr), d, wkv.ptr, b.xc, b.qb, b.kvb, rows}));
        return true;
#else
        return false;
#endif
    }

    // fc over 1, 3, 4 or 5 committed rows (the widths that measured >= 1.15x); the arithmetic follows the kernel
    // launch_gemm picks (ESIMD for 2..4 rows, else SIMT).
    bool try_context_fc([[maybe_unused]] sycl::queue& q, [[maybe_unused]] const ::b70::DevWeight& w, [[maybe_unused]] const float* x,
                        [[maybe_unused]] float* y, [[maybe_unused]] int nc) const {
#ifndef B70_XE_LPG
        static const bool esimd_dec = ::b70::env_flag("B70_ESIMD_DECODE", true);
        auto a16 = [](const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u; };
        if (!df2_fast_ || !esimd_dec || nc < 1 || nc == 2 || nc > 5 || w.type != ::b70::GGML_Q8_0_P || w.N != E || w.K != FCAT ||
            w.n_experts != 1 || ::b70::verify_mode_on() || ::b70::drafter_mode_on() || !a16(w.ptr) || !a16(x) || !a16(y)) return false;
        ::b70::with_rows_1to8(nc, [&](auto mt) {
            constexpr int M = decltype(mt)::value;
            if constexpr (M <= 5 && M != 2) {
                constexpr int LN = (M == 3 || M == 4) ? 32 : 16;
                using KT = ::b70::qdf2_fast::FcK<LN, M, 1>;
                ::b70::prof_emit(q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(E / KT::ROWS), KT::WG), KT{w.ptr, x, y}));
            }
        });
        return true;
#else
        return false;
#endif
    }

    // K|V projection + k_norm + RoPE + ring store of 1..7 committed rows for all layers: 2 launches instead of 2 * NL.
    bool try_context_kv_fused([[maybe_unused]] sycl::queue& q, [[maybe_unused]] RankBufs& b, [[maybe_unused]] int p,
                              [[maybe_unused]] int nc, [[maybe_unused]] size_t off) const {
#ifndef B70_XE_LPG
        static const bool esimd_dec = ::b70::env_flag("B70_ESIMD_DECODE", true);
        static const int simd_wide_max = ::b70::env_int("B70_SIMD_WIDE_MAX", 32);
        if (!df2_fast_ || !esimd_dec || !q.is_in_order() || simd_wide_max < 7 || nc < 1 || nc > MAX_DRAFT || fcat_rows < NL * nc ||
            ::b70::verify_mode_on() || (reinterpret_cast<uintptr_t>(b.hfc) & 15u) != 0u) return false;
        for (const auto& L : b.L)
            if (L.wkv.type != ::b70::GGML_Q8_0_P || L.wkv.N != KVS || L.wkv.K != E || L.wkv.n_experts != 1 ||
                (reinterpret_cast<uintptr_t>(L.wkv.ptr) & 15u) != 0u) return false;
        const auto& L = b.L;
        ::b70::with_rows_1to8(nc, [&](auto mt) {
            constexpr int M = decltype(mt)::value;
            if constexpr (M <= MAX_DRAFT) {
                using KT = ::b70::qdf2_fast::CtxKvProjK<M>;
                ::b70::prof_emit(q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(NL * KVS / KT::R) * KT::WG, KT::WG),
                    KT{L[0].wkv.ptr, L[1].wkv.ptr, L[2].wkv.ptr, L[3].wkv.ptr, L[4].wkv.ptr, b.hfc, b.kvc}));
            }
        });
        ::b70::prof_emit(q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> slm(HD / QSG + HD, h);
            h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(NL) * static_cast<size_t>(nc) * HKV * HD, HD),
                CtxKvAllK{b.kvc, L[0].k_norm, L[1].k_norm, L[2].k_norm, L[3].k_norm, L[4].k_norm, b.inv_freq,
                          L[0].ring_k + off, L[1].ring_k + off, L[2].ring_k + off, L[3].ring_k + off, L[4].ring_k + off,
                          L[0].ring_v + off, L[1].ring_v + off, L[2].ring_v + off, L[3].ring_v + off, L[4].ring_v + off,
                          nc, p, cfg.rms_eps, slm});
        }));
        return true;
#else
        return false;
#endif
    }

    // K and V are concatenated into one row-major Q8_0_P matrix in the quantized drafter.
    void project_trunk_kv(sycl::queue& q, const ::b70::DevWeight& w, const float* x, float* y,
                          int rows, const int* counts = nullptr, int n_items = 0) const {
        if (w.type == ::b70::GGML_Q8_0_P && trunk_dpas_m8_enabled(rows)) {
            if (auto ev = ::b70::q40p_dpas_m8::launch_q80p(q, w.ptr, x, y, w.N, w.K, rows)) {
                ::b70::prof_emit(std::move(*ev));
                return;
            }
        }
        if (counts) launch_kpar_runs(q, w, x, y, w.N, w.K, counts, n_items, 8);
        else        launch_gemm(q, w.type, w.ptr, x, y, w.N, w.K, rows);
    }

    // A 5..8-row Q8_0_P/BF16 ESIMD drafter projection selects the large register file.
    // Split only those projections, preserving their row-wise sums. Both tiles have at least
    // two rows (Q8_0_P's M=1 dispatch differs at N=2048). BF16 needs its paired sum on
    // the non-R2 shape, which is exactly the narrow verify-mode ESIMD dispatch.
    void project_draft(sycl::queue& q, uint32_t type, const uint8_t* w, const float* x, float* y,
                       int N, int K, int rows) const {
        static const bool wide_esimd = ::b70::env_flag("B70_ESIMD_DECODE", true) &&
                                       ::b70::env_flag("B70_DF2_ESIMD_M8", true);
        if (num_slots == 1 || rows <= 4 || N < 1024 || !wide_esimd ||
            (type != ::b70::GGML_Q8_0_P && type != ::b70::GGML_BF16)) {
            launch_gemm(q, type, w, x, y, N, K, rows);
            return;
        }
        const int first = (rows + 1) / 2;
        ::b70::VerifyScope paired_bf16(type == ::b70::GGML_BF16);
        launch_gemm(q, type, w, x, y, N, K, first);
        launch_gemm(q, type, w, x + static_cast<size_t>(first) * K, y + static_cast<size_t>(first) * N,
                           N, K, rows - first);
    }

    static bool wide_esimd_enabled() noexcept {
        static const bool on = ::b70::env_flag("B70_ESIMD_DECODE", true) &&
                               ::b70::env_flag("B70_DF2_ESIMD_M8", true);
        return on;
    }

    static void launch_q8p_esimd_chunks(sycl::queue& q, const uint8_t* w, const float* x, float* y,
                                        int N, int K, int rows) {
        const bool can_m8 = wide_esimd_enabled() && ((K % 256) == 0) &&
                            ((reinterpret_cast<uintptr_t>(w) & 15u) == 0u) &&
                            ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u) &&
                            ((reinterpret_cast<uintptr_t>(y) & 15u) == 0u);
        const int n_blocks = K / 32;
        const size_t glob = static_cast<size_t>((N + 15) / 16) * 16u;
        for (int off = 0; off < rows;) {
            const int rem = rows - off;
            int chunk = 0;
            if (N < 4096) {
                if (rem == 1)                chunk = 1;
                else if (rem == 9 && can_m8) chunk = 4;   // leaves 5 -> 3 + 2, avoiding M=1 SIMT fallback
                else if (rem >= 8 && can_m8) chunk = 8;
                else if (rem == 5)           chunk = 3;
                else                         chunk = std::min(4, rem);
            } else {
                chunk = (rem >= 8 && can_m8) ? 8 : std::min(4, rem);
            }
            const float* xp = x + static_cast<size_t>(off) * K;
            float* yp = y + static_cast<size_t>(off) * N;
            if (chunk == 8) {
                ::b70::prof_emit(q.parallel_for(sycl::nd_range<1>(glob, 16),
                                                Q8PBatchEsimdKernel<8>{w, xp, yp, N, N, K, n_blocks}));
            } else {
                launch_gemm(q, ::b70::GGML_Q8_0_P, w, xp, yp, N, K, chunk);
            }
            off += chunk;
        }
    }

    static void launch_bf16_narrow_chunks(sycl::queue& q, const uint8_t* w, const float* x, float* y,
                                          int N, int K, int rows, bool paired) {
        ::b70::VerifyScope paired_bf16(paired);
        for (int off = 0; off < rows;) {
            const int rem = rows - off;
            const int chunk = (rem == 1) ? 1 : ((rem == 5) ? 3 : std::min(4, rem));
            launch_gemm(q, ::b70::GGML_BF16, w, x + static_cast<size_t>(off) * K,
                               y + static_cast<size_t>(off) * N, N, K, chunk);
            off += chunk;
        }
    }

    static void launch_gemm_max_chunk(sycl::queue& q, uint32_t type, const uint8_t* w, const float* x, float* y,
                                      int N, int K, int rows, int max_chunk) {
        for (int off = 0; off < rows;) {
            const int chunk = std::min(max_chunk, rows - off);
            launch_gemm(q, type, w, x + static_cast<size_t>(off) * K,
                               y + static_cast<size_t>(off) * N, N, K, chunk);
            off += chunk;
        }
    }

    // Batched M-invariant drafter projection preserving 0-ULP bit identity across all weight types.
    void project_draft_batch(sycl::queue& q, uint32_t type, const uint8_t* w, const float* x, float* y,
                             int N, int K, const int* counts, int n_items, int total_rows) const {
        if (type == ::b70::GGML_Q4_0_P) {
            if (N < 4096) {
                launch_gemm(q, type, w, x, y, N, K, total_rows);
                return;
            }
            // N >= 4096 (wgu): M=1..6 use KS=4; M=7..8 use KS=8. Group runs with matching KS.
            auto can_sum_7_8 = [](int rem_v) noexcept {
                for (int b = 0; b * 8 <= rem_v; ++b) {
                    if ((rem_v - b * 8) % 7 == 0) return true;
                }
                return false;
            };
            int off = 0;
            for (int j0 = 0; j0 < n_items;) {
                const bool hi = (counts[j0] >= 7);
                int j1 = j0;
                int run_rows = 0;
                while (j1 < n_items && ((counts[j1] >= 7) == hi)) {
                    run_rows += counts[j1++];
                }
                const float* xr = x + static_cast<size_t>(off) * K;
                float* yr = y + static_cast<size_t>(off) * N;
                for (int r_off = 0; r_off < run_rows;) {
                    const int rem = run_rows - r_off;
                    int chunk = 0;
                    if (!hi) {
                        chunk = std::min(6, rem);
                    } else if (rem <= 8) {
                        chunk = rem;
                    } else if (can_sum_7_8(rem - 8)) {
                        chunk = 8;
                    } else if (can_sum_7_8(rem - 7)) {
                        chunk = 7;
                    } else {
                        chunk = std::min(8, rem);
                    }
                    launch_gemm(q, type, w, xr + static_cast<size_t>(r_off) * K,
                                       yr + static_cast<size_t>(r_off) * N, N, K, chunk);
                    r_off += chunk;
                }
                off += run_rows;
                j0 = j1;
            }
            return;
        }
        if (type == ::b70::GGML_Q8_0_P && N >= 1024 && wide_esimd_enabled()) {
            if (N >= 4096 || K <= 1024) {
                launch_q8p_esimd_chunks(q, w, x, y, N, K, total_rows);
                return;
            }
            int off = 0;
            for (int j0 = 0; j0 < n_items;) {
                if (counts[j0] == 1) {
                    project_draft(q, type, w, x + static_cast<size_t>(off) * K,
                                  y + static_cast<size_t>(off) * N, N, K, 1);
                    off += 1;
                    ++j0;
                    continue;
                }
                int j1 = j0;
                int run_rows = 0;
                while (j1 < n_items && counts[j1] >= 2) run_rows += counts[j1++];
                launch_q8p_esimd_chunks(q, w, x + static_cast<size_t>(off) * K,
                                        y + static_cast<size_t>(off) * N, N, K, run_rows);
                off += run_rows;
                j0 = j1;
            }
            return;
        }
        if (type == ::b70::GGML_BF16 && N >= 1024 && wide_esimd_enabled()) {
            if (N >= 4096) {
                launch_gemm_max_chunk(q, type, w, x, y, N, K, total_rows, 4);
                return;
            }
            // Narrow BF16 (N < 4096): M=1 and M=5..8 use 128-K pair arithmetic; M=2..4 use 64-K non-pair.
            int off = 0;
            for (int j0 = 0; j0 < n_items;) {
                const bool pair = (counts[j0] == 1 || counts[j0] >= 5);
                int j1 = j0;
                int run_rows = 0;
                while (j1 < n_items && ((counts[j1] == 1 || counts[j1] >= 5) == pair)) run_rows += counts[j1++];
                launch_bf16_narrow_chunks(q, w, x + static_cast<size_t>(off) * K,
                                          y + static_cast<size_t>(off) * N, N, K, run_rows, pair);
                off += run_rows;
                j0 = j1;
            }
            return;
        }
        if (N <= 512 && K >= 512 &&
            ((type == ::b70::GGML_Q8_0_P && (K % 64) == 0) || type == ::b70::GGML_Q8_0 ||
             type == ::b70::GGML_F32 || type == ::b70::GGML_BF16 || type == ::b70::GGML_F16 ||
             (type == ::b70::GGML_Q5_K && (K % 256) == 0))) {
            launch_kpar_runs_raw(q, type, w, x, y, N, K, counts, n_items, 7);
            return;
        }
        if (type == ::b70::GGML_Q6_K || type == ::b70::GGML_Q8_0 || type == ::b70::GGML_Q4_K ||
            type == ::b70::GGML_Q5_K || type == ::b70::GGML_Q4_0 || type == ::b70::GGML_F16 ||
            type == ::b70::GGML_F32) {
            launch_gemm_max_chunk(q, type, w, x, y, N, K, total_rows, 7);
            return;
        }
        int off = 0;
        for (int j = 0; j < n_items; ++j) {
            project_draft(q, type, w, x + static_cast<size_t>(off) * K, y + static_cast<size_t>(off) * N,
                          N, K, counts[j]);
            off += counts[j];
        }
    }

    static void launch_kpar_runs_raw(sycl::queue& q, uint32_t type, const uint8_t* w, const float* x, float* y,
                                     int N, int K, const int* counts, int n_items, int max_hi_chunk) {
        int off = 0;
        for (int j0 = 0; j0 < n_items;) {
            const bool hi = (counts[j0] >= 5);
            int j1 = j0;
            int run_rows = 0;
            while (j1 < n_items && ((counts[j1] >= 5) == hi)) run_rows += counts[j1++];
            const float* xr = x + static_cast<size_t>(off) * K;
            float* yr = y + static_cast<size_t>(off) * N;
            for (int r_off = 0; r_off < run_rows;) {
                const int rem = run_rows - r_off;
                int chunk = 0;
                if (!hi) {
                    chunk = std::min(4, rem);
                } else if (rem <= max_hi_chunk) {
                    chunk = rem;
                } else if (rem - max_hi_chunk >= 5) {
                    chunk = max_hi_chunk;
                } else {
                    chunk = rem - 5;
                }
                launch_gemm(q, type, w, xr + static_cast<size_t>(r_off) * K,
                                   yr + static_cast<size_t>(r_off) * N, N, K, chunk);
                r_off += chunk;
            }
            off += run_rows;
            j0 = j1;
        }
    }

    static void launch_kpar_runs(sycl::queue& q, const ::b70::DevWeight& w, const float* x, float* y,
                                 int N, int K, const int* counts, int n_items, int max_hi_chunk) {
        if (max_hi_chunk == 8 &&
            !((w.type == ::b70::GGML_Q8_0_P || w.type == ::b70::GGML_BF16) && wide_esimd_enabled())) {
            int off = 0;
            for (int j0 = 0; j0 < n_items;) {
                if (counts[j0] == 8) {
                    launch_gemm(q, w.type, w.ptr, x + static_cast<size_t>(off) * K,
                                       y + static_cast<size_t>(off) * N, N, K, 8);
                    off += 8;
                    ++j0;
                    continue;
                }
                int j1 = j0;
                int run_rows = 0;
                while (j1 < n_items && counts[j1] != 8) run_rows += counts[j1++];
                launch_kpar_runs_raw(q, w.type, w.ptr, x + static_cast<size_t>(off) * K,
                                     y + static_cast<size_t>(off) * N, N, K, counts + j0, j1 - j0, 7);
                off += run_rows;
                j0 = j1;
            }
            return;
        }
        launch_kpar_runs_raw(q, w.type, w.ptr, x, y, N, K, counts, n_items, max_hi_chunk);
    }

    // Batched context fc projection preserving 0-ULP parity with project_context(..., nc <= 8).
    void project_context_batch(sycl::queue& q, const ::b70::DevWeight& w, const float* x, float* y,
                               const int* counts, int n_items) const {
        const bool q8_esimd = (w.type == ::b70::GGML_Q8_0_P) && wide_esimd_enabled() && ((w.K % 256) == 0) &&
                              ((reinterpret_cast<uintptr_t>(w.ptr) & 15u) == 0u) &&
                              ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u);
        int off = 0;
        for (int j0 = 0; j0 < n_items;) {
            if (counts[j0] == 1) {
                project_context(q, w, x + static_cast<size_t>(off) * w.K, y + static_cast<size_t>(off) * w.N, 1);
                off += 1;
                ++j0;
                continue;
            }
            if (q8_esimd && w.N >= 1024) {
                int j1 = j0;
                int run_rows = 0;
                while (j1 < n_items && counts[j1] >= 2) run_rows += counts[j1++];
                launch_q8p_esimd_chunks(q, w.ptr, x + static_cast<size_t>(off) * w.K,
                                        y + static_cast<size_t>(off) * w.N, w.N, w.K, run_rows);
                off += run_rows;
                j0 = j1;
                continue;
            }
            if (w.type == ::b70::GGML_BF16 && w.N >= 1024 && w.N < 4096 && wide_esimd_enabled()) {
                const bool hi = (counts[j0] >= 5);
                int j1 = j0;
                int run_rows = 0;
                while (j1 < n_items && counts[j1] >= 2 && ((counts[j1] >= 5) == hi)) run_rows += counts[j1++];
                launch_bf16_narrow_chunks(q, w.ptr, x + static_cast<size_t>(off) * w.K,
                                          y + static_cast<size_t>(off) * w.N, w.N, w.K, run_rows, hi);
                off += run_rows;
                j0 = j1;
                continue;
            }
            project_context(q, w, x + static_cast<size_t>(off) * w.K, y + static_cast<size_t>(off) * w.N, counts[j0]);
            off += counts[j0];
            ++j0;
        }
    }

#ifndef B70_XE_LPG
    static bool aligned64(const void* p) { return p != nullptr && (reinterpret_cast<uintptr_t>(p) & 63u) == 0u; }

    // Wave-42: FP16 rotation of x [m][w.K] for an XeBit4 head, in the XeBit4 pool. Every pool reader of a verify step has been
    // submitted by now, and the next step rotates its own input. Null when the weight's rotation is not a plain FWHT-128.
    static const sycl::half* rotate_head_input(sycl::queue& q, const ::b70::DevWeight& w, const float* x, int m) {
        const auto meta = ::b70::XeBit4MetaRegistry::instance().get(w.ptr, w.K);
        const int global = meta.had_k_global > 0 ? meta.had_k_global : w.K;
        if (meta.had_block != 128 || meta.had_k_off < 0 || meta.had_k_off % 128 != 0 || global % 64 != 0 ||
            meta.had_k_off > global - w.K) return nullptr;
        auto& pool = ::b70::xebit4_scratch_pool();
        const int8_t* signs = pool.get_signs(q, meta.had_seed, global) + meta.had_k_off;
        const int mpad = ::b70::xebit4_xmx_mpad(m);
        sycl::half* rot = pool.acquire_rot_f16(q, static_cast<size_t>(mpad) * w.K);
        if (!aligned64(rot) || (reinterpret_cast<uintptr_t>(signs) & 3u) != 0u) return nullptr;
        ::b70::qwen4_wvxmx::launch_fwht_pack(q, x, signs, rot, m, mpad, w.K);
        return rot;
    }

    static sycl::half* head_plane(sycl::queue& q, int m) {
        sycl::ext::oneapi::bfloat16* p = nullptr;
        float* unused = nullptr;
        ::b70::xmx_scratch_pool().acquire(q, static_cast<size_t>(m) * E, 0, p, unused);
        return reinterpret_cast<sycl::half*>(p);
    }
#endif

    // A compact head already contains its selected rows. Its id_map is consumed by top-k only.
    // The optional shortlist of a full head instead projects two contiguous row ranges.
    void project_lm_head(sycl::queue& q, const LmSlice& lm, bool use_sl, const Df2ShortlistLayout& lay,
                         const float* x, float* logits, int m, const int* counts = nullptr, int n_items = 0,
                         bool wide_lm = false) const {
        const auto& w = *lm.w;
#ifndef B70_XE_LPG
        // Wave-42: 9 to 64 rows of a full head read the weights once instead of once per 7 or 8 rows. The Q6_K head keeps the bits
        // of the 8-row launches. The XeBit4 head does not, and nor do its candidates have to: the target verifies every draft.
        if (wide_lm && m > 8 && m <= ::b70::qwen4_wvxmx::kMaxRows && !use_sl && E == 2048 && w.K == E && w.N == lm.v_cnt &&
            w.N % 16 == 0 && q.is_in_order() && aligned64(w.ptr) && aligned64(x) && aligned64(logits)) {
            if (w.type == ::b70::GGML_XEBIT4) {
                if (const sycl::half* rot = rotate_head_input(q, w, x, m)) {
                    using W = ::b70::qwen4_wide::xmx_wide::XbW;
                    ::b70::qwen4_wvxmx::launch_xb_dense_verify<2048>(q, {W::of(w.ptr, w.N, w.K), {}, {}}, {logits, nullptr, nullptr}, rot, m);
                    return;
                }
            } else if (lm.dense_dpas_repacked && w.type == ::b70::GGML_Q6_K &&
                       ::b70::qwen4_wvp::launch_head(q, w.ptr, x, head_plane(q, m), logits, w.N, m)) {
                return;
            }
        }
#endif
        auto project_rows = [&](int first, int rows, float* y) {
            // Heads below 4096 rows keep the per-slot grouping of project_draft_batch.
            if (wide_lm && !lm.dense_dpas_repacked && w.type == ::b70::GGML_Q8_0_P && (use_sl || rows >= 4096) &&
                ::b70::qdf2_wide::launch_q8p_rows(q, w.ptr, lm.v_cnt, E, first, rows, x, y, m)) return;
            if (use_sl && !lm.dense_dpas_repacked && w.type == ::b70::GGML_Q8_0_P) {
                launch_q8p_rows(q, w.ptr, lm.v_cnt, E, first, rows, x, y, m, counts != nullptr);
                return;
            }
            // The DPAS conversion permutes within each 16-row band, preserving each band's
            // byte offset. The full-head shortlist has a 64-row prefix alignment and a
            // 32-row tail-start alignment. Check these views before forming the pointer.
            if (lm.dense_dpas_repacked &&
                (w.N != lm.v_cnt || w.K != E || first < 0 || first > w.N || rows <= 0 ||
                 rows > w.N - first || (first % 16) != 0 || (rows % 16) != 0))
                throw std::logic_error("qdf2: invalid dense DPAS LM-head row range");
            const uint8_t* weights = w.ptr;
            if (first != 0)
                weights += static_cast<size_t>(first) * ::b70::ggml_row_bytes(w.type, E);
            if (lm.dense_dpas_repacked) {
                // Keep the full head's K reduction order for both shortlist views.
                if (!::b70::dense_kquant_iq4xs_dpas::launch_dense_dpas_m8(
                        q, w.type, weights, x, y, rows, E, m, nullptr, false, nullptr, w.N,
                        ::b70::kernel_plan::dense_dpas_plan(m), ::b70::prof_emit))
                    throw std::logic_error("qdf2: invalid dense DPAS LM-head launch");
            } else if (counts) {
                project_draft_batch(q, w.type, weights, x, y, rows, E, counts, n_items, m);
            } else {
                project_draft(q, w.type, weights, x, y, rows, E, m);
            }
        };
        if (!use_sl) {
            project_rows(0, lm.v_cnt, logits);
        } else {
            project_rows(0, lm.prefix_n, logits + lay.pre_off);
            if (lm.tail_n > 0) project_rows(lm.tail_start, lm.tail_n, logits + lay.tail_off);
        }
    }

    static bool same_lm_slice(const LmSlice& a, const LmSlice& b) noexcept {
        return a.w == b.w && a.v_cnt == b.v_cnt && a.v_off == b.v_off &&
               a.id_map == b.id_map && a.prefix_n == b.prefix_n &&
               a.tail_start == b.tail_start && a.tail_n == b.tail_n &&
               a.dense_dpas_repacked == b.dense_dpas_repacked;
    }

    void run_lm_head_topk_group(sycl::queue& q, RankBufs& b, const LmSlice& lm, const float* y1_base,
                                const int* ns, const int32_t* mask_off, int j0, int j1,
                                ::b70::ProfAccum* pr, bool wide_lm = false) const {
        const Df2Shortlist sl{lm.prefix_n, lm.tail_start, lm.tail_n};
        const bool planar = (lm.w->type == ::b70::GGML_Q8_0_P);
        Df2ShortlistLayout lay0{};
        bool use_sl = sl.on() && lm.id_map == nullptr && lm.v_off == 0 &&
                      df2_shortlist_layout(sl, lm.v_cnt, E, planar, std::min(MAX_DRAFT, ns[j0]), lay0);
        const int rows = use_sl ? sl.rows() : lm.v_cnt;

        int max_chunk = 1;
        int tv = 0;
        if (!use_sl) {
            max_chunk = std::max(1, static_cast<int>(b.logits_floats / static_cast<size_t>(lm.v_cnt)));
        } else if (!planar) {
            max_chunk = std::max(1, static_cast<int>(b.logits_floats / static_cast<size_t>(rows)));
        } else {
            tv = q8p_row_view_n(lm.v_cnt, E, sl.tail_start);
            if (tv < sl.tail_n || (sl.prefix_n % 32) != 0 || (sl.tail_n % 32) != 0) {
                use_sl = false;
                max_chunk = std::max(1, static_cast<int>(b.logits_floats / static_cast<size_t>(lm.v_cnt)));
            } else if (sl.tail_n == 0) {
                max_chunk = std::max(1, static_cast<int>(b.logits_floats / static_cast<size_t>(lm.v_cnt)));
            } else {
                const size_t fixed = 15u + static_cast<size_t>(sl.tail_n);
                const size_t denom = static_cast<size_t>(lm.v_cnt) + static_cast<size_t>(tv);
                max_chunk = (b.logits_floats > fixed)
                    ? std::max(MAX_DRAFT, static_cast<int>((b.logits_floats - fixed) / denom))
                    : MAX_DRAFT;
            }
        }

        const int eff_rows = use_sl ? sl.rows() : lm.v_cnt;
        for (int jc = j0; jc < j1;) {
            int j_end = jc + 1;
            int cn = ns[jc];
            while (j_end < j1 && cn + ns[j_end] <= max_chunk) {
                cn += ns[j_end++];
            }
            const int m0 = mask_off[jc];
            const float* y_ptr = y1_base + static_cast<size_t>(m0) * E;

            Df2ShortlistLayout lay{};
            if (use_sl) {
                if (!planar) {
                    lay.pre_off = 0;
                    lay.pre_ld = sl.prefix_n;
                    lay.tail_off = static_cast<size_t>(cn) * static_cast<size_t>(sl.prefix_n);
                    lay.tail_ld = std::max(1, sl.tail_n);
                } else if (cn <= MAX_DRAFT) {
                    df2_shortlist_layout(sl, lm.v_cnt, E, true, cn, lay);
                } else {
                    lay.pre_off = 0;
                    lay.pre_ld = lm.v_cnt;
                    lay.tail_off = (static_cast<size_t>(cn) * static_cast<size_t>(lm.v_cnt) + 15u) & ~static_cast<size_t>(15u);
                    lay.tail_ld = std::max(1, tv);
                }
            }

            {
                const double lm_bytes = (lm.w->nbytes > 0)
                    ? static_cast<double>(lm.w->nbytes) * static_cast<double>(eff_rows) / static_cast<double>(lm.v_cnt) : 0.0;
                ::b70::ScopedProfSink lm_sink(pr, "df2_lm_head", lm_bytes);
                project_lm_head(q, lm, use_sl, lay, y_ptr, b.logits, cn, ns + jc, j_end - jc, wide_lm);
            }

            {
                ::b70::ScopedProfSink tk_sink(pr, "df2_topk");
                const int span_v = 1 + (eff_rows - 1) / TOPK_AG;
                const float* lg = b.logits + (use_sl ? lay.pre_off : size_t{0});
                const int32_t* idm = lm.id_map;
                const int voff = lm.v_off;
                const int vs = eff_rows;
                const int ld1 = use_sl ? lay.pre_ld : lm.v_cnt;
                const int n1 = use_sl ? sl.prefix_n : eff_rows;
                const float* lg2 = (use_sl && sl.tail_n > 0) ? (b.logits + lay.tail_off) : lg;
                const int ld2 = use_sl ? lay.tail_ld : 0;
                const int id2 = use_sl ? sl.tail_start : 0;
                float* sv = b.tk_sv;
                int32_t* si = b.tk_si;
                Cand* cs = b.cands + static_cast<size_t>(m0) * TOPK;
                ::b70::prof_emit(q.submit([&](sycl::handler& h) {
                    sycl::local_accessor<float, 1> sm_v(TopKStage1K::NSG * TOPK, h);
                    sycl::local_accessor<int32_t, 1> sm_i(TopKStage1K::NSG * TOPK, h);
                    h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(cn) * TOPK_AG * TopKStage1K::WG, TopKStage1K::WG),
                                   TopKStage1K{lg, idm, voff, sv, si, vs, ld1, span_v, lg2, n1, ld2, id2, sm_v, sm_i});
                }));
                ::b70::prof_emit(q.submit([&](sycl::handler& h) {
                    sycl::local_accessor<float, 1> sm_v(TopKStage2K::NSG * TOPK, h);
                    sycl::local_accessor<int32_t, 1> sm_i(TopKStage2K::NSG * TOPK, h);
                    h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(cn) * TopKStage2K::WG, TopKStage2K::WG),
                                   TopKStage2K{sv, si, cs, sm_v, sm_i});
                }));
            }
            jc = j_end;
        }
    }

    // Accepted prefixes (1..8) already use 128 GRFs outside DrafterScope. For long
    // contiguous prefills the shared XMX dispatcher may use MT=2/4 (256 GRFs).
    // MT=1 keeps the same DPAS dot products. Match its K splits for the two fixed
    // context shapes so the final ascending-order partial sum is also identical.
    void project_context(sycl::queue& q, const ::b70::DevWeight& w, const float* x, float* y, int rows) const {
        static const bool use_xmx = ::b70::env_flag("B70_XMX_PREFILL", true);
        if (num_slots == 1 || rows < 16 || !use_xmx) {
            launch_gemm(q, w.type, w.ptr, x, y, w.N, w.K, rows);
            return;
        }
        const bool kv = w.N == KVS;
        const int splits = rows <= 32 ? (kv ? 8 : 4) : (kv && w.type == ::b70::GGML_BF16 ? 4 : 1);
        const ::b70::GemvPlan plan = ::b70::kernel_plan::gemv_runtime_plan();
        auto run = [&]<uint32_t T>() {
            if (splits > 1)
                ::b70::launch_gemm_xmx_dpas_ksplit<T, 1, 2>(q, w.ptr, x, y, w.N, w.K, rows, splits,
                                                            nullptr, false, false, plan);
            else
                ::b70::launch_gemm_xmx_dpas<T, 1, 4>(q, w.ptr, x, y, w.N, w.K, rows, nullptr, false, false, plan);
        };
        if (w.type == ::b70::GGML_Q8_0_P) run.template operator()<::b70::GGML_Q8_0_P>();
        else                              run.template operator()<::b70::GGML_BF16>();
    }

    // Wave-8H: rows [r0, r0 + cnt) of a planar Q8_0_P [N][K] head for M = 1..7 input rows through the stock planar
    // ESIMD GEMV kernels of shared/xe2_gemv.hpp, picked exactly as launch_gemv_q8p_esimd picks them (R2 for
    // M in {1, 2, 5, 6, 7} and >= 4096 rows, else R1), so these are instantiations the drafter's full-head path
    // already runs: no new device code. The row view (W + r0 * K, N_view = q8p_row_view_n) reproduces both the
    // int8 and the scale addresses; the grid covers exactly cnt rows, which land at Y[m * N_view + i].
    // Preconditions (shortlist_supported + df2_shortlist_layout): r0 % 16 == 0, cnt % 32 == 0, K % 256 == 0,
    // 16-byte aligned W, X and Y.
    template <int MC>
    static void q8p_rows_m(sycl::queue& q, const uint8_t* Wv, const float* X, float* Y, int nv, int K, int cnt) {
        constexpr int WG = 16;   // launch_gemv_q8p_esimd's work-group
        const int n_blocks = K / 32;
        if constexpr (MC <= 2 || MC >= 5) {
            if (cnt >= 4096 && K >= 2048) {
                ::b70::prof_emit(q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(cnt / 2), WG),
                                                ::b70::GemvQ8PR2EsimdKernel<MC>{Wv, X, Y, nullptr, nv, K, n_blocks, false}));
                return;
            }
        }
        ::b70::prof_emit(q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(cnt), WG),
                                        ::b70::GemvQ8PEsimdKernel<MC>{Wv, X, Y, nullptr, nv, K, n_blocks, false}));
    }

    void launch_q8p_rows(sycl::queue& q, const uint8_t* W, int N, int K, int r0, int cnt, const float* X, float* Y,
                         int M, bool allow_wide = false) const {
        if (M < 1 || (!allow_wide && M > MAX_DRAFT))
            throw std::out_of_range("qdf2: planar row view needs 1..7 input rows");
        const int nv = q8p_row_view_n(N, K, r0);
        if (nv < cnt || r0 < 0 || cnt <= 0 || cnt > N - r0 || (cnt % 32) != 0 || (K % 256) != 0)
            throw std::logic_error("qdf2: invalid planar Q8_0_P row view");
        const uint8_t* Wv = W + static_cast<size_t>(r0) * static_cast<size_t>(K);
        const bool can_m8 = allow_wide && wide_esimd_enabled() &&
                            ((reinterpret_cast<uintptr_t>(Wv) & 15u) == 0u) &&
                            ((reinterpret_cast<uintptr_t>(X) & 15u) == 0u) &&
                            ((reinterpret_cast<uintptr_t>(Y) & 15u) == 0u);
        const int n_blocks = K / 32;
        const size_t glob = static_cast<size_t>((cnt + 15) / 16) * 16u;
        for (int row = 0; row < M;) {
            const float* x = X + static_cast<size_t>(row) * K;
            float* y = Y + static_cast<size_t>(row) * nv;   // planar row-view stride, including the prefix/tail gap
            if (can_m8 && (M - row) >= 8) {
                ::b70::prof_emit(q.parallel_for(sycl::nd_range<1>(glob, 16),
                                                Q8PBatchEsimdKernel<8>{Wv, x, y, nv, cnt, K, n_blocks}));
                row += 8;
                continue;
            }
            const int tile = (num_slots > 1 || allow_wide) ? std::min(4, M - row) : M;
            switch (tile) {
                case 1: q8p_rows_m<1>(q, Wv, x, y, nv, K, cnt); break;
                case 2: q8p_rows_m<2>(q, Wv, x, y, nv, K, cnt); break;
                case 3: q8p_rows_m<3>(q, Wv, x, y, nv, K, cnt); break;
                case 4: q8p_rows_m<4>(q, Wv, x, y, nv, K, cnt); break;
                case 5: q8p_rows_m<5>(q, Wv, x, y, nv, K, cnt); break;
                case 6: q8p_rows_m<6>(q, Wv, x, y, nv, K, cnt); break;
                case 7: q8p_rows_m<7>(q, Wv, x, y, nv, K, cnt); break;
            }
            row += tile;
        }
    }

    // Fused-path attention: AttnFusedK<RH> (+ AttnCombK over the same rows when the block needs several spans).
    template <int RHT>
    static void attn_fused(sycl::queue& q, RankBufs& b, const LayerW& L, int P0, int lo, int nctx, int nk, int span, int nch,
                           int Mb, float scale, size_t off, int row_off = 0) {
        const int nrh = (Mb * GQ + RHT - 1) / RHT;
        const int rows_cov = nrh * RHT;
        const float* qb = b.qb + static_cast<size_t>(row_off) * QD;
        const float* kvb = b.kvb + static_cast<size_t>(row_off) * KVS;
        const sycl::half* rk = L.ring_k + off;
        const sycl::half* rv = L.ring_v + off;
        float* pO = b.pO;
        float* pM = b.pM;
        float* pL = b.pL;
        float* ah = b.ah + static_cast<size_t>(row_off) * QD;
        const size_t ngroups = static_cast<size_t>(HKV) * static_cast<size_t>(nch) * static_cast<size_t>(nrh);
        ::b70::prof_emit(q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> qs(RHT * HD, h);
            sycl::local_accessor<float, 1> ps(RHT * ATTN_CH, h);
            sycl::local_accessor<float, 1> rs(3 * RHT, h);
            h.parallel_for(sycl::nd_range<1>(ngroups * AttnFusedK<RHT>::WG, AttnFusedK<RHT>::WG),
                           AttnFusedK<RHT>{qb, kvb, rk, rv, P0, lo, nctx, nk, span, nch, nrh, scale, pO, pM, pL, ah, qs, ps, rs});
        }));
        if (nch > 1)
            ::b70::prof_emit(q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(HKV) * rows_cov * HD, HD),
                                            AttnCombK{pO, pM, pL, ah, nch, rows_cov}));
    }

    // True when launch_gemm(cproj, M = Mb) would run GemvKParQ8PKernel<8, Mb> (the family CprojConvK reproduces):
    // planar Q8_0_P [CPROJ][E] outside VerifyScope, not on launch_gemm's XMX path, inside launch_gemv_kpar, and not
    // on its ESIMD rows (B70_ESIMD_DECODE takes M <= 4 there). Everything else keeps the stock two launches.
    static bool cproj_fused_exact(const ::b70::DevWeight& w, int Mb) {
        if (w.type != ::b70::GGML_Q8_0_P || w.N != CPROJ || w.K != E || w.n_experts != 1 || w.ptr == nullptr) return false;
        if (Mb < 1 || Mb > B || ::b70::verify_mode_on()) return false;
        static const bool use_xmx = ::b70::env_flag("B70_XMX_PREFILL", true);
        static const bool esimd_dec = ::b70::env_flag("B70_ESIMD_DECODE", true);
        static const bool df_m8 = ::b70::env_flag("B70_DF2_ESIMD_M8", true);
        static const int simd_wide_max = ::b70::env_int("B70_SIMD_WIDE_MAX", 32);
        const bool df2_esimd_m8 = df_m8 && esimd_dec && ::b70::drafter_mode_on();
        if (use_xmx && !df2_esimd_m8 && Mb >= 8) return false;
        if (Mb > std::max(7, simd_wide_max)) return false;
        if (esimd_dec && Mb <= 4) return false;
        return true;
    }

    template <int MC>
    static void cproj_conv_m(sycl::queue& q, const uint8_t* W, const float* hh, float* dyn, const float* base, float* xc) {
        ::b70::prof_emit(q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> s_acc(CprojConvK<MC>::NJ * MC * CprojConvK<MC>::WG_SG, h);
            sycl::local_accessor<float, 1> s_dyn(CONV_K * MC, h);
            const float* no_bias = nullptr;
            h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(NGROUPS) * CprojConvK<MC>::WG, CprojConvK<MC>::WG),
                           CprojConvK<MC>{W, hh, dyn, base, xc, no_bias, s_acc, s_dyn});
        }));
    }

    // dyn = cproj(hh), xc = conv(side 0)(hh, dyn): one CprojConvK launch where it is exact, else the stock pair.
    static void cproj_conv0(sycl::queue& q, const ::b70::DevWeight& w, const float* hh, float* dyn, const float* base, float* xc,
                            int Mb) {
        if (cproj_fused_exact(w, Mb)) {
            switch (Mb) {
                case 1: cproj_conv_m<1>(q, w.ptr, hh, dyn, base, xc); return;
                case 2: cproj_conv_m<2>(q, w.ptr, hh, dyn, base, xc); return;
                case 3: cproj_conv_m<3>(q, w.ptr, hh, dyn, base, xc); return;
                case 4: cproj_conv_m<4>(q, w.ptr, hh, dyn, base, xc); return;
                case 5: cproj_conv_m<5>(q, w.ptr, hh, dyn, base, xc); return;
                case 6: cproj_conv_m<6>(q, w.ptr, hh, dyn, base, xc); return;
                case 7: cproj_conv_m<7>(q, w.ptr, hh, dyn, base, xc); return;
                default: cproj_conv_m<8>(q, w.ptr, hh, dyn, base, xc); return;
            }
        }
        launch_gemm(q, w.type, w.ptr, hh, dyn, CPROJ, E, Mb);
        conv(q, hh, dyn, base, xc, Mb, 0, false);
    }

    static void cproj_conv0_batch(sycl::queue& q, const ::b70::DevWeight& w, const float* hh, float* dyn,
                                  const float* base, float* xc, const int32_t* row_local, const int* mbs,
                                  const int32_t* row_off, int n_act, int m_tot) {
        bool any_fused = false;
        for (int j = 0; j < n_act; ++j) {
            if (cproj_fused_exact(w, mbs[j])) {
                any_fused = true;
                break;
            }
        }
        if (!any_fused) {
            launch_kpar_runs(q, w, hh, dyn, CPROJ, E, mbs, n_act, 8);
            conv_batch(q, hh, dyn, base, xc, row_local, m_tot, 0, false);
            return;
        }
        for (int j0 = 0; j0 < n_act;) {
            if (cproj_fused_exact(w, mbs[j0])) {
                const int off = row_off[j0];
                const int mb = mbs[j0];
                cproj_conv0(q, w, hh + static_cast<size_t>(off) * E, dyn + static_cast<size_t>(off) * CPROJ,
                            base, xc + static_cast<size_t>(off) * E, mb);
                ++j0;
                continue;
            }
            int j1 = j0;
            while (j1 < n_act && !cproj_fused_exact(w, mbs[j1])) ++j1;
            const int off = row_off[j0];
            const int run_rows = row_off[j1] - off;
            launch_kpar_runs(q, w, hh + static_cast<size_t>(off) * E, dyn + static_cast<size_t>(off) * CPROJ,
                             CPROJ, E, mbs + j0, j1 - j0, 8);
            conv_batch(q, hh + static_cast<size_t>(off) * E, dyn + static_cast<size_t>(off) * CPROJ, base,
                       xc + static_cast<size_t>(off) * E, row_local + off, run_rows, 0, false);
            j0 = j1;
        }
    }

    // x += conv(side 1)(ao, dyn) (residual), then out = RMSNorm(x; nw) for rows >= out_row0 (one launch).
    // do_conv = false: plain launch_rmsnorm(x -> out) bits (x read only).
    static void conv_res_norm(sycl::queue& q, const float* ao, const float* dyn, const float* base, float* x, const float* nw,
                              float* out, int Mb, int out_row0, float eps, bool do_conv = true) {
        ::b70::prof_emit(q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> ssum(ConvResNormK::WG + 1, h);
            const float post_scale = 1.0f;
            h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(Mb) * ConvResNormK::WG, ConvResNormK::WG),
                           ConvResNormK{ao, dyn, base, x, nw, out, out_row0, do_conv ? 1 : 0, eps, post_scale, ssum});
        }));
    }

    static void conv_res_norm_batch(sycl::queue& q, const float* ao, const float* dyn, const float* base, float* x,
                                    const float* nw, float* out, const int32_t* row_local, const int32_t* row_mask,
                                    int m_tot, bool compact_out, float eps, bool do_conv) {
        ::b70::prof_emit(q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> ssum(ConvResNormBatchK::WG + 1, h);
            const float post_scale = 1.0f;
            h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(m_tot) * ConvResNormBatchK::WG, ConvResNormBatchK::WG),
                           ConvResNormBatchK{ao, dyn, base, x, nw, out, row_local, row_mask, compact_out ? 1 : 0,
                                             do_conv ? 1 : 0, eps, post_scale, ssum});
        }));
    }

    static void conv(sycl::queue& q, const float* hidden, const float* dyn, const float* base, float* out, int rows, int side,
                     bool add) {
        const size_t total = static_cast<size_t>(rows) * E;
        const size_t nwg = (total + ConvK::WG - 1) / ConvK::WG;
        ::b70::prof_emit(q.parallel_for(sycl::nd_range<1>(nwg * ConvK::WG, ConvK::WG),
                                        ConvK{hidden, dyn, base, out, rows, side, add ? 1 : 0}));
    }

    static void conv_batch(sycl::queue& q, const float* hidden, const float* dyn, const float* base, float* out,
                           const int32_t* row_local, int rows, int side, bool add) {
        const size_t total = static_cast<size_t>(rows) * E;
        const size_t nwg = (total + ConvBatchK::WG - 1) / ConvBatchK::WG;
        ::b70::prof_emit(q.parallel_for(sycl::nd_range<1>(nwg * ConvBatchK::WG, ConvBatchK::WG),
                                        ConvBatchK{hidden, dyn, base, row_local, out, rows, side, add ? 1 : 0}));
    }

    // GGUF Q8_0 codebook [VOCAB][R] quantised on the host in bounded chunks (ordinary pageable buffers).
    // host_mirror != nullptr (Wave-11C fast select): also keep the same Q8_0 bytes in pageable host RAM.
    static uint8_t* upload_codebook_q8(::b70::DeviceContext& d, const ::b70::SFTensorInfo& ti,
                                       std::vector<uint8_t>* host_mirror = nullptr) {
        if (ti.shape.size() != 2 || ti.shape[0] != VOCAB || ti.shape[1] != R || ti.ggml_type != ::b70::GGML_BF16)
            throw std::runtime_error("qdf2: unexpected codebook tensor " + ti.name);
        const size_t rbytes = q8_0_row_bytes(R);
        uint8_t* dst = d.alloc_dev<uint8_t>(static_cast<size_t>(VOCAB) * rbytes);
        if (host_mirror) host_mirror->assign(static_cast<size_t>(VOCAB) * rbytes, 0u);
        constexpr int CHUNK = 8192;
        std::vector<uint8_t> host(static_cast<size_t>(CHUNK) * rbytes);
        for (int r0 = 0; r0 < VOCAB; r0 += CHUNK) {
            const int cnt = std::min(CHUNK, VOCAB - r0);
            quantize_bf16_rows_to_q8_0_gguf(ti.host_ptr + static_cast<size_t>(r0) * R * 2u, cnt, R, host.data());
            d.q.memcpy(dst + static_cast<size_t>(r0) * rbytes, host.data(), static_cast<size_t>(cnt) * rbytes);
            if (host_mirror)
                std::memcpy(host_mirror->data() + static_cast<size_t>(r0) * rbytes, host.data(), static_cast<size_t>(cnt) * rbytes);
            d.q.wait_and_throw();
        }
        return dst;
    }
};

} // namespace b70::qdf2
